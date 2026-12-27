//! Pure-safe L2-adaptive tile-batched multi-column complex FFT execution (`exec_batch_split_into`,
//! `exec_batch_split_in_place`, and `batch_workspace_bytes`) with power-of-two-safe `8x8`/`4x4`/`2x2`
//! single-plane gather/scatter, fused `alpha` scaling, inter-plane L1d/L2 skew, and `0`-ULP
//! `Par::Seq == Par::Threads(k)` determinism.

use std::sync::Mutex;

use linearspan_core::{
    Error, MatMut, MatRef, Par, Result, Workspace, WorkspaceFrame, execute_chunks,
};

use crate::plan::{
    FftDirection, FftKind, FftNorm, FftPlan, MAX_WORKERS, norm_scale, resolve_batch_workers,
};
use crate::scale::{
    ScaleMode, check_len, checked_add_bytes, checked_mul_bytes, col_max_abs_finite,
    postscale_and_check_split, scan_finite_batch_split,
};
use crate::simd;
use crate::stockham::{PLANE_SKEW_F64, StockhamPlan};

/// Maximum SIMD strip width for batched column Stockham staging.
const BATCH_STRIP_MAX: usize = 8;

struct SplitIntoTask<'a> {
    c0: usize,
    width: usize,
    out_re: MatMut<'a, f64>,
    out_im: MatMut<'a, f64>,
    wf: WorkspaceFrame<'a>,
}

struct SplitInPlaceTask<'a> {
    re: MatMut<'a, f64>,
    im: MatMut<'a, f64>,
    wf: WorkspaceFrame<'a>,
}

struct StagedSplitTask<'a> {
    c0: usize,
    width: usize,
    sr: &'a mut [f64],
    si: &'a mut [f64],
    wf: WorkspaceFrame<'a>,
}

struct StagedSplitDone<'a> {
    c0: usize,
    width: usize,
    sr: &'a mut [f64],
    si: &'a mut [f64],
}

/// Select the largest portable SIMD strip width `w <= remaining_cols` whose 4-plane AoSoA
/// working set (`32 * w * n` bytes) fits inside the CPUID-derived L2 strip budget.
#[inline]
#[must_use]
fn choose_batch_strip_width(n: usize, remaining_cols: usize) -> Option<usize> {
    let budget = simd::l2_strip_budget_bytes();
    for &w in simd::batch_strip_candidates() {
        if w <= remaining_cols
            && let Some(bytes) = 32_usize.checked_mul(w).and_then(|v| v.checked_mul(n))
            && bytes <= budget
        {
            return Some(w);
        }
    }
    None
}

/// Gather a single `ColMajor` plane (`w` columns starting at `col`) into row-major `(n, w)` `dst`.
#[inline]
fn gather_plane_col_major(
    w: usize,
    data: &[f64],
    cs: usize,
    n: usize,
    col: usize,
    dst: &mut [f64],
) {
    match w {
        8 => {
            let cols: [&[f64]; 8] = core::array::from_fn(|k| {
                let start = (col + k) * cs;
                &data[start..start + n]
            });
            simd::gather_cols_8(cols, dst);
        }
        4 => {
            let cols: [&[f64]; 4] = core::array::from_fn(|k| {
                let start = (col + k) * cs;
                &data[start..start + n]
            });
            simd::gather_cols_4(cols, dst);
        }
        2 => {
            let cols: [&[f64]; 2] = core::array::from_fn(|k| {
                let start = (col + k) * cs;
                &data[start..start + n]
            });
            simd::gather_cols_2(cols, dst);
        }
        _ => {
            for r in 0..n {
                let row_off = r * w;
                for k in 0..w {
                    dst[row_off + k] = data[(col + k) * cs + r];
                }
            }
        }
    }
}

/// Scatter row-major `(n, w)` `src` into a single `ColMajor` destination plane starting at `col`
/// with fused `alpha` scaling (`0`-ULP identical to `scale_in_place` + scatter).
#[inline]
fn scatter_plane_col_major(
    w: usize,
    src: &[f64],
    alpha: f64,
    mut out: MatMut<'_, f64>,
    col: usize,
) -> Result<()> {
    let n = out.nrows();
    match w {
        8 => {
            let sub = out.reborrow_mut().subcols_mut(col, 8)?;
            let (mut left, mut right) = sub.split_at_col_mut(4)?;
            if let (Some([c0, c1, c2, c3]), Some([c4, c5, c6, c7])) = (
                left.col_slices_4_mut(0, 0, n),
                right.col_slices_4_mut(0, 0, n),
            ) {
                let mut cols = [c0, c1, c2, c3, c4, c5, c6, c7];
                simd::scatter_cols_8_scaled(src, alpha, &mut cols);
                return Ok(());
            }
        }
        4 => {
            if let Some(mut cols) = out.col_slices_4_mut(0, col, n) {
                simd::scatter_cols_4_scaled(src, alpha, &mut cols);
                return Ok(());
            }
        }
        2 => {
            let sub = out.reborrow_mut().subcols_mut(col, 2)?;
            let (mut left, mut right) = sub.split_at_col_mut(1)?;
            if let (Some(c0), Some(c1)) =
                (left.col_slice_mut(0, 0, n), right.col_slice_mut(0, 0, n))
            {
                let mut cols = [c0, c1];
                simd::scatter_cols_2_scaled(src, alpha, &mut cols);
                return Ok(());
            }
        }
        _ => {}
    }

    if alpha == 1.0 {
        for r in 0..n {
            let row_off = r * w;
            for off in 0..w {
                out[(r, col + off)] = src[row_off + off];
            }
        }
    } else {
        for r in 0..n {
            let row_off = r * w;
            for off in 0..w {
                out[(r, col + off)] = src[row_off + off] * alpha;
            }
        }
    }
    Ok(())
}

/// Scatter row-major `(n, w)` `(res_re, res_im)` into `(out_re, out_im)` at column `col`,
/// applying `alpha` scaling and swapping planes for `Backward`.
#[allow(
    clippy::too_many_arguments,
    reason = "Scatters a split-complex AoSoA strip into arbitrary ColMajor, RowMajor, or strided MatMut outputs with fused scaling."
)]
fn scatter_strip_out(
    w: usize,
    dir: FftDirection,
    alpha: f64,
    res_re: &mut [f64],
    res_im: &mut [f64],
    mut out_re: MatMut<'_, f64>,
    mut out_im: MatMut<'_, f64>,
    col: usize,
) -> Result<()> {
    let n = out_re.nrows();
    if out_re.is_col_major() && out_im.is_col_major() {
        match dir {
            FftDirection::Forward => {
                scatter_plane_col_major(w, res_re, alpha, out_re, col)?;
                scatter_plane_col_major(w, res_im, alpha, out_im, col)?;
            }
            FftDirection::Backward => {
                scatter_plane_col_major(w, res_im, alpha, out_re, col)?;
                scatter_plane_col_major(w, res_re, alpha, out_im, col)?;
            }
        }
        return Ok(());
    }

    if alpha != 1.0 {
        simd::scale_in_place(res_re, alpha);
        simd::scale_in_place(res_im, alpha);
    }

    if out_re.is_row_major() && out_im.is_row_major() {
        for r in 0..n {
            let src = r * w;
            if let (Some(dr), Some(di)) = (
                out_re.row_slice_mut(r, col, w),
                out_im.row_slice_mut(r, col, w),
            ) {
                if dir == FftDirection::Forward {
                    dr.copy_from_slice(&res_re[src..src + w]);
                    di.copy_from_slice(&res_im[src..src + w]);
                } else {
                    dr.copy_from_slice(&res_im[src..src + w]);
                    di.copy_from_slice(&res_re[src..src + w]);
                }
            } else {
                for off in 0..w {
                    if dir == FftDirection::Forward {
                        out_re[(r, col + off)] = res_re[src + off];
                        out_im[(r, col + off)] = res_im[src + off];
                    } else {
                        out_re[(r, col + off)] = res_im[src + off];
                        out_im[(r, col + off)] = res_re[src + off];
                    }
                }
            }
        }
        return Ok(());
    }

    for r in 0..n {
        let src = r * w;
        for off in 0..w {
            if dir == FftDirection::Forward {
                out_re[(r, col + off)] = res_re[src + off];
                out_im[(r, col + off)] = res_im[src + off];
            } else {
                out_re[(r, col + off)] = res_im[src + off];
                out_im[(r, col + off)] = res_re[src + off];
            }
        }
    }
    Ok(())
}

/// Execute one direct-scale Stockham strip `(col..col + w)` out-of-place using skewed scratch.
#[allow(
    clippy::too_many_arguments,
    reason = "Direct-scale batched Stockham strip executor takes plan, direction, scale, input/output views, strip bounds, and workspace frame."
)]
fn exec_direct_stockham_strip_into(
    splan: &StockhamPlan,
    dir: FftDirection,
    alpha: f64,
    in_re: MatRef<'_, f64>,
    in_im: MatRef<'_, f64>,
    mut out_re: MatMut<'_, f64>,
    mut out_im: MatMut<'_, f64>,
    col: usize,
    w: usize,
    frame: WorkspaceFrame<'_>,
) -> Result<()> {
    let n = splan.len;
    let used = n * w;
    let alloc = used + PLANE_SKEW_F64;
    let (sa_re_raw, frame) = frame.try_alloc::<f64>(alloc)?;
    let (sa_im_raw, frame) = frame.try_alloc::<f64>(alloc)?;
    let (sb_re_raw, frame) = frame.try_alloc::<f64>(alloc)?;
    let (sb_im_raw, _) = frame.try_alloc::<f64>(alloc)?;
    let sa_re = &mut sa_re_raw[..used];
    let sa_im = &mut sa_im_raw[..used];
    let sb_re = &mut sb_re_raw[..used];
    let sb_im = &mut sb_im_raw[..used];

    if let (Some((ir_data, ir_cs)), Some((ii_data, ii_cs))) =
        (in_re.try_strided_col_major(), in_im.try_strided_col_major())
    {
        match dir {
            FftDirection::Forward => {
                gather_plane_col_major(w, ir_data, ir_cs, n, col, sa_re);
                gather_plane_col_major(w, ii_data, ii_cs, n, col, sa_im);
            }
            FftDirection::Backward => {
                gather_plane_col_major(w, ii_data, ii_cs, n, col, sa_re);
                gather_plane_col_major(w, ir_data, ir_cs, n, col, sa_im);
            }
        }
        let in_a = splan.exec_batched_ping_pong(w, sa_re, sa_im, sb_re, sb_im);
        let (res_re, res_im) = if in_a { (sa_re, sa_im) } else { (sb_re, sb_im) };
        return scatter_strip_out(w, dir, alpha, res_re, res_im, out_re, out_im, col);
    }

    if let (Some((ir_data, ir_rs)), Some((ii_data, ii_rs))) =
        (in_re.try_strided_row_major(), in_im.try_strided_row_major())
    {
        if ir_rs == ii_rs && (n <= 1 || ir_rs >= w) {
            let (s0_re, s0_im) = match dir {
                FftDirection::Forward => (&ir_data[col..], &ii_data[col..]),
                FftDirection::Backward => (&ii_data[col..], &ir_data[col..]),
            };
            let out_ncols = out_re.ncols();
            if alpha == 1.0
                && out_re.is_row_major()
                && out_im.is_row_major()
                && let (Some(or_flat), Some(oi_flat)) = (
                    out_re.try_as_row_major_slice_mut(),
                    out_im.try_as_row_major_slice_mut(),
                )
            {
                match dir {
                    FftDirection::Forward => {
                        splan.exec_batched_strided_into(
                            w,
                            s0_re,
                            s0_im,
                            ir_rs,
                            &mut or_flat[col..],
                            &mut oi_flat[col..],
                            out_ncols,
                            w,
                            sa_re,
                            sa_im,
                            sb_re,
                            sb_im,
                        );
                    }
                    FftDirection::Backward => {
                        splan.exec_batched_strided_into(
                            w,
                            s0_re,
                            s0_im,
                            ir_rs,
                            &mut oi_flat[col..],
                            &mut or_flat[col..],
                            out_ncols,
                            w,
                            sa_re,
                            sa_im,
                            sb_re,
                            sb_im,
                        );
                    }
                }
                return Ok(());
            }
            let in_a = splan
                .exec_batched_strided_from(w, s0_re, s0_im, ir_rs, w, sa_re, sa_im, sb_re, sb_im);
            let (res_re, res_im) = if in_a { (sa_re, sa_im) } else { (sb_re, sb_im) };
            return scatter_strip_out(w, dir, alpha, res_re, res_im, out_re, out_im, col);
        }

        for r in 0..n {
            let dst = r * w;
            let sr = &ir_data[r * ir_rs + col..r * ir_rs + col + w];
            let si = &ii_data[r * ii_rs + col..r * ii_rs + col + w];
            if dir == FftDirection::Forward {
                sa_re[dst..dst + w].copy_from_slice(sr);
                sa_im[dst..dst + w].copy_from_slice(si);
            } else {
                sa_re[dst..dst + w].copy_from_slice(si);
                sa_im[dst..dst + w].copy_from_slice(sr);
            }
        }
        let in_a = splan.exec_batched_ping_pong(w, sa_re, sa_im, sb_re, sb_im);
        let (res_re, res_im) = if in_a { (sa_re, sa_im) } else { (sb_re, sb_im) };
        return scatter_strip_out(w, dir, alpha, res_re, res_im, out_re, out_im, col);
    }

    for r in 0..n {
        let dst = r * w;
        for off in 0..w {
            let xr = in_re[(r, col + off)];
            let xi = in_im[(r, col + off)];
            if dir == FftDirection::Forward {
                sa_re[dst + off] = xr;
                sa_im[dst + off] = xi;
            } else {
                sa_re[dst + off] = xi;
                sa_im[dst + off] = xr;
            }
        }
    }
    let in_a = splan.exec_batched_ping_pong(w, sa_re, sa_im, sb_re, sb_im);
    let (res_re, res_im) = if in_a { (sa_re, sa_im) } else { (sb_re, sb_im) };
    scatter_strip_out(w, dir, alpha, res_re, res_im, out_re, out_im, col)
}

/// Execute one direct-scale Stockham strip `(col..col + w)` in-place using skewed scratch.
#[allow(
    clippy::too_many_arguments,
    reason = "Direct-scale batched Stockham in-place strip executor takes plan, direction, scale, mutable views, strip bounds, and workspace frame."
)]
fn exec_direct_stockham_strip_in_place(
    splan: &StockhamPlan,
    dir: FftDirection,
    alpha: f64,
    re: MatMut<'_, f64>,
    im: MatMut<'_, f64>,
    col: usize,
    w: usize,
    frame: WorkspaceFrame<'_>,
) -> Result<()> {
    let n = splan.len;
    let used = n * w;
    let alloc = used + PLANE_SKEW_F64;
    let (sa_re_raw, frame) = frame.try_alloc::<f64>(alloc)?;
    let (sa_im_raw, frame) = frame.try_alloc::<f64>(alloc)?;
    let (sb_re_raw, frame) = frame.try_alloc::<f64>(alloc)?;
    let (sb_im_raw, _) = frame.try_alloc::<f64>(alloc)?;
    let sa_re = &mut sa_re_raw[..used];
    let sa_im = &mut sa_im_raw[..used];
    let sb_re = &mut sb_re_raw[..used];
    let sb_im = &mut sb_im_raw[..used];

    let in_a = if let (Some((ir_data, ir_cs)), Some((ii_data, ii_cs))) = (
        re.as_ref().try_strided_col_major(),
        im.as_ref().try_strided_col_major(),
    ) {
        match dir {
            FftDirection::Forward => {
                gather_plane_col_major(w, ir_data, ir_cs, n, col, sa_re);
                gather_plane_col_major(w, ii_data, ii_cs, n, col, sa_im);
            }
            FftDirection::Backward => {
                gather_plane_col_major(w, ii_data, ii_cs, n, col, sa_re);
                gather_plane_col_major(w, ir_data, ir_cs, n, col, sa_im);
            }
        }
        splan.exec_batched_ping_pong(w, sa_re, sa_im, sb_re, sb_im)
    } else if let (Some((ir_data, ir_rs)), Some((ii_data, ii_rs))) = (
        re.as_ref().try_strided_row_major(),
        im.as_ref().try_strided_row_major(),
    ) {
        if ir_rs == ii_rs && (n <= 1 || ir_rs >= w) {
            let (s0_re, s0_im) = match dir {
                FftDirection::Forward => (&ir_data[col..], &ii_data[col..]),
                FftDirection::Backward => (&ii_data[col..], &ir_data[col..]),
            };
            splan.exec_batched_strided_from(w, s0_re, s0_im, ir_rs, w, sa_re, sa_im, sb_re, sb_im)
        } else {
            for r in 0..n {
                let dst = r * w;
                let sr = &ir_data[r * ir_rs + col..r * ir_rs + col + w];
                let si = &ii_data[r * ii_rs + col..r * ii_rs + col + w];
                if dir == FftDirection::Forward {
                    sa_re[dst..dst + w].copy_from_slice(sr);
                    sa_im[dst..dst + w].copy_from_slice(si);
                } else {
                    sa_re[dst..dst + w].copy_from_slice(si);
                    sa_im[dst..dst + w].copy_from_slice(sr);
                }
            }
            splan.exec_batched_ping_pong(w, sa_re, sa_im, sb_re, sb_im)
        }
    } else {
        let re_ref = re.as_ref();
        let im_ref = im.as_ref();
        for r in 0..n {
            let dst = r * w;
            for off in 0..w {
                let xr = re_ref[(r, col + off)];
                let xi = im_ref[(r, col + off)];
                if dir == FftDirection::Forward {
                    sa_re[dst + off] = xr;
                    sa_im[dst + off] = xi;
                } else {
                    sa_re[dst + off] = xi;
                    sa_im[dst + off] = xr;
                }
            }
        }
        splan.exec_batched_ping_pong(w, sa_re, sa_im, sb_re, sb_im)
    };

    let (res_re, res_im) = if in_a { (sa_re, sa_im) } else { (sb_re, sb_im) };
    scatter_strip_out(w, dir, alpha, res_re, res_im, re, im, col)
}

impl FftPlan {
    /// Skewed 4-plane AoSoA scratch bytes per worker for batched Stockham execution.
    fn stockham_strip_workspace_bytes(&self, ncols: usize) -> Result<usize> {
        if !matches!(self.inner.kind, FftKind::Stockham(_)) || ncols == 0 {
            return Ok(0);
        }
        let strip_w = BATCH_STRIP_MAX.min(ncols);
        let strip_elems = self
            .inner
            .len
            .checked_mul(strip_w)
            .and_then(|v| v.checked_add(PLANE_SKEW_F64))
            .ok_or(Error::AllocationFailed {
                bytes: usize::MAX,
                align: 64,
            })?;
        checked_mul_bytes(Workspace::bytes_for::<f64>(strip_elems)?, 4)
    }

    /// Exact 64-byte aligned workspace byte budget sufficient for batched execution of `ncols`
    /// columns under execution policy `par`.
    ///
    /// Strictly monotone in `self.len()`, `ncols`, and active worker count.
    ///
    /// # Errors
    ///
    /// Returns [`Error::AllocationFailed`] if the byte budget overflows `isize::MAX`.
    pub fn batch_workspace_bytes(&self, ncols: usize, par: Par) -> Result<usize> {
        if ncols == 0 {
            return Ok(0);
        }
        let n = self.inner.len;
        let workers = resolve_batch_workers(n, ncols, par);
        let strip_bytes = self.stockham_strip_workspace_bytes(ncols)?;
        let per_worker = checked_add_bytes(self.workspace_bytes()?, strip_bytes)?;
        if workers <= 1 {
            return Ok(per_worker);
        }
        let chunk_cols = ncols.div_ceil(workers);
        let chunk_elems = n.checked_mul(chunk_cols).ok_or(Error::AllocationFailed {
            bytes: usize::MAX,
            align: 64,
        })?;
        let out_stage = checked_mul_bytes(Workspace::bytes_for::<f64>(chunk_elems)?, 2)?;
        let total_per_worker = checked_add_bytes(per_worker, out_stage)?;
        checked_mul_bytes(total_per_worker, workers)
    }

    /// Pre-validate all extreme-scale columns in a batch so `out` stays 100% untouched on
    /// overflow or total underflow in any column.
    fn precheck_extreme_batch_cols(
        &self,
        dir: FftDirection,
        norm: FftNorm,
        in_re: MatRef<'_, f64>,
        in_im: MatRef<'_, f64>,
        mut frame: WorkspaceFrame<'_>,
    ) -> Result<()> {
        let n = self.inner.len;
        let ncols = in_re.ncols();
        let alpha = norm_scale(dir, norm, n);
        for c in 0..ncols {
            let max_abs = col_max_abs_finite(in_re, c).max(col_max_abs_finite(in_im, c));
            if let ScaleMode::Scaled(exp) = ScaleMode::from_max_abs(max_abs) {
                let child = frame.reborrow();
                let (sr, child) = child.try_alloc::<f64>(n)?;
                let (si, child) = child.try_alloc::<f64>(n)?;
                let (dr, child) = child.try_alloc::<f64>(n)?;
                let (di, rest) = child.try_alloc::<f64>(n)?;
                let shift = -exp;
                for r in 0..n {
                    sr[r] = linearspan_core::norm::scale_by_pow2_exp(in_re[(r, c)], shift);
                    si[r] = linearspan_core::norm::scale_by_pow2_exp(in_im[(r, c)], shift);
                }
                match dir {
                    FftDirection::Forward => self.exec_raw_fwd(sr, si, dr, di, alpha, rest)?,
                    FftDirection::Backward => self.exec_raw_fwd(si, sr, di, dr, alpha, rest)?,
                }
                postscale_and_check_split(dr, di, exp)?;
            }
        }
        Ok(())
    }

    /// Process columns `0..out_re.ncols()` of `(in_re, in_im)` (already sliced to the same
    /// column span) into `(out_re, out_im)` using `frame`.
    #[allow(
        clippy::too_many_arguments,
        reason = "Batched column chunk helper takes split real/imag MatRef inputs, MatMut outputs, direction, norm, fast-path flag, and frame."
    )]
    fn exec_batch_chunk_into(
        &self,
        dir: FftDirection,
        norm: FftNorm,
        in_re: MatRef<'_, f64>,
        in_im: MatRef<'_, f64>,
        mut out_re: MatMut<'_, f64>,
        mut out_im: MatMut<'_, f64>,
        all_cols_direct: bool,
        mut frame: WorkspaceFrame<'_>,
    ) -> Result<()> {
        let n = self.inner.len;
        let ncols = out_re.ncols();
        let alpha = norm_scale(dir, norm, n);

        let mut col = 0_usize;
        if let FftKind::Stockham(ref splan) = self.inner.kind {
            while let Some(w) = choose_batch_strip_width(n, ncols - col) {
                let strip_direct = if all_cols_direct {
                    true
                } else {
                    let mut direct = true;
                    for off in 0..w {
                        let peak = col_max_abs_finite(in_re, col + off)
                            .max(col_max_abs_finite(in_im, col + off));
                        if ScaleMode::from_max_abs(peak) != ScaleMode::Direct {
                            direct = false;
                            break;
                        }
                    }
                    direct
                };
                if strip_direct {
                    exec_direct_stockham_strip_into(
                        splan,
                        dir,
                        alpha,
                        in_re,
                        in_im,
                        out_re.reborrow_mut(),
                        out_im.reborrow_mut(),
                        col,
                        w,
                        frame.reborrow(),
                    )?;
                } else {
                    for off in 0..w {
                        self.exec_single_mat_col_into(
                            dir,
                            norm,
                            in_re,
                            in_im,
                            out_re.reborrow_mut(),
                            out_im.reborrow_mut(),
                            col + off,
                            false,
                            frame.reborrow(),
                        )?;
                    }
                }
                col += w;
            }
        }

        for c in col..ncols {
            self.exec_single_mat_col_into(
                dir,
                norm,
                in_re,
                in_im,
                out_re.reborrow_mut(),
                out_im.reborrow_mut(),
                c,
                all_cols_direct,
                frame.reborrow(),
            )?;
        }
        Ok(())
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "Executes a single validated batch column with arbitrary strided MatRef/MatMut views."
    )]
    fn exec_single_mat_col_into(
        &self,
        dir: FftDirection,
        norm: FftNorm,
        in_re: MatRef<'_, f64>,
        in_im: MatRef<'_, f64>,
        mut out_re: MatMut<'_, f64>,
        mut out_im: MatMut<'_, f64>,
        col: usize,
        known_direct: bool,
        frame: WorkspaceFrame<'_>,
    ) -> Result<()> {
        let n = self.inner.len;
        let max_abs = if known_direct {
            1.0
        } else {
            col_max_abs_finite(in_re, col).max(col_max_abs_finite(in_im, col))
        };
        if let (Some((ir_data, ir_cs)), Some((ii_data, ii_cs))) =
            (in_re.try_strided_col_major(), in_im.try_strided_col_major())
            && out_re.is_col_major()
            && out_im.is_col_major()
            && let (Some(or_col), Some(oi_col)) = (
                out_re.col_slice_mut(0, col, n),
                out_im.col_slice_mut(0, col, n),
            )
        {
            let ir_col = &ir_data[col * ir_cs..col * ir_cs + n];
            let ii_col = &ii_data[col * ii_cs..col * ii_cs + n];
            return self.exec_validated_split_into(
                dir, norm, ir_col, ii_col, or_col, oi_col, max_abs, frame,
            );
        }

        let alpha = norm_scale(dir, norm, n);
        match ScaleMode::from_max_abs(max_abs) {
            ScaleMode::Zero => {
                for r in 0..n {
                    out_re[(r, col)] = 0.0;
                    out_im[(r, col)] = 0.0;
                }
                Ok(())
            }
            ScaleMode::Direct => {
                let (sr, frame) = frame.try_alloc::<f64>(n)?;
                let (si, frame) = frame.try_alloc::<f64>(n)?;
                let (dr, frame) = frame.try_alloc::<f64>(n)?;
                let (di, rest) = frame.try_alloc::<f64>(n)?;
                for r in 0..n {
                    sr[r] = in_re[(r, col)];
                    si[r] = in_im[(r, col)];
                }
                match dir {
                    FftDirection::Forward => self.exec_raw_fwd(sr, si, dr, di, alpha, rest)?,
                    FftDirection::Backward => self.exec_raw_fwd(si, sr, di, dr, alpha, rest)?,
                }
                for r in 0..n {
                    out_re[(r, col)] = dr[r];
                    out_im[(r, col)] = di[r];
                }
                Ok(())
            }
            ScaleMode::Scaled(exp) => {
                let (sr, frame) = frame.try_alloc::<f64>(n)?;
                let (si, frame) = frame.try_alloc::<f64>(n)?;
                let (dr, frame) = frame.try_alloc::<f64>(n)?;
                let (di, rest) = frame.try_alloc::<f64>(n)?;
                let shift = -exp;
                for r in 0..n {
                    sr[r] = linearspan_core::norm::scale_by_pow2_exp(in_re[(r, col)], shift);
                    si[r] = linearspan_core::norm::scale_by_pow2_exp(in_im[(r, col)], shift);
                }
                match dir {
                    FftDirection::Forward => self.exec_raw_fwd(sr, si, dr, di, alpha, rest)?,
                    FftDirection::Backward => self.exec_raw_fwd(si, sr, di, dr, alpha, rest)?,
                }
                postscale_and_check_split(dr, di, exp)?;
                for r in 0..n {
                    out_re[(r, col)] = dr[r];
                    out_im[(r, col)] = di[r];
                }
                Ok(())
            }
        }
    }

    /// Execute a batched out-of-place split-complex FFT independently over every column of
    /// `(in_re, in_im)` into `(out_re, out_im)` under parallelism policy `par`.
    ///
    /// Accepts column-major, row-major, transposed, or arbitrarily strided views with `0`-ULP
    /// `Par::Seq == Par::Threads(k)` determinism and zero heap allocations after `ws` warm-up.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`], [`Error::NonFiniteInput`],
    /// [`Error::NumericalInstability`], or [`Error::AllocationFailed`].
    #[allow(
        clippy::too_many_arguments,
        reason = "Batched split-complex out-of-place FFT takes real/imag MatRef inputs, MatMut outputs, direction, norm, Par, and Workspace."
    )]
    pub fn exec_batch_split_into(
        &self,
        dir: FftDirection,
        norm: FftNorm,
        in_re: MatRef<'_, f64>,
        in_im: MatRef<'_, f64>,
        mut out_re: MatMut<'_, f64>,
        mut out_im: MatMut<'_, f64>,
        par: Par,
        ws: &mut Workspace,
    ) -> Result<()> {
        let n = self.inner.len;
        let ncols = in_re.ncols();
        check_len("in_re.nrows", n, in_re.nrows())?;
        check_len("in_im.nrows", n, in_im.nrows())?;
        check_len("in_im.ncols", ncols, in_im.ncols())?;
        check_len("out_re.nrows", n, out_re.nrows())?;
        check_len("out_re.ncols", ncols, out_re.ncols())?;
        check_len("out_im.nrows", n, out_im.nrows())?;
        check_len("out_im.ncols", ncols, out_im.ncols())?;
        if ncols == 0 {
            return Ok(());
        }
        let summary = scan_finite_batch_split("in_re", "in_im", in_re, in_im)?;

        let bytes = self.batch_workspace_bytes(ncols, par)?;
        let mut frame = ws.try_scope(bytes)?;
        if summary.any_col_scaled {
            self.precheck_extreme_batch_cols(dir, norm, in_re, in_im, frame.reborrow())?;
        }

        let workers = resolve_batch_workers(n, ncols, par);
        if workers <= 1 {
            return self.exec_batch_chunk_into(
                dir,
                norm,
                in_re,
                in_im,
                out_re,
                out_im,
                summary.all_cols_direct,
                frame,
            );
        }

        let base = ncols / workers;
        let rem = ncols % workers;
        let strip_bytes = self.stockham_strip_workspace_bytes(ncols)?;
        let per_worker = checked_add_bytes(self.workspace_bytes()?, strip_bytes)?;

        if out_re.is_col_major() && out_im.is_col_major() {
            let slots: [Mutex<Option<SplitIntoTask<'_>>>; MAX_WORKERS] =
                core::array::from_fn(|_| Mutex::new(None));
            let mut cur_or = out_re;
            let mut cur_oi = out_im;
            let mut cur_frame = frame;
            let mut col_start = 0_usize;
            for (idx, slot) in slots.iter().enumerate().take(workers) {
                let width = base + usize::from(idx < rem);
                let (or_head, or_tail) = cur_or.split_at_col_mut(width)?;
                let (oi_head, oi_tail) = cur_oi.split_at_col_mut(width)?;
                let (wf, rest_frame) = cur_frame.try_split_bytes(per_worker)?;
                cur_or = or_tail;
                cur_oi = oi_tail;
                cur_frame = rest_frame;
                if let Ok(mut guard) = slot.lock() {
                    *guard = Some(SplitIntoTask {
                        c0: col_start,
                        width,
                        out_re: or_head,
                        out_im: oi_head,
                        wf,
                    });
                }
                col_start += width;
            }
            let first_err: Mutex<Option<Error>> = Mutex::new(None);
            execute_chunks(par, workers, 1, |start, end| {
                for slot in &slots[start..end] {
                    let task = slot.lock().ok().and_then(|mut g| g.take());
                    if let Some(t) = task {
                        let res = in_re.subcols(t.c0, t.width).and_then(|ir_sub| {
                            in_im.subcols(t.c0, t.width).and_then(|ii_sub| {
                                self.exec_batch_chunk_into(
                                    dir,
                                    norm,
                                    ir_sub,
                                    ii_sub,
                                    t.out_re,
                                    t.out_im,
                                    summary.all_cols_direct,
                                    t.wf,
                                )
                            })
                        });
                        if let Err(err) = res
                            && let Ok(mut eg) = first_err.lock()
                            && eg.is_none()
                        {
                            *eg = Some(err);
                        }
                    }
                }
            });
            if let Ok(mut eg) = first_err.lock()
                && let Some(err) = eg.take()
            {
                return Err(err);
            }
            return Ok(());
        }

        // Non-col-major output (`RowMajor` or arbitrary strided): stage each worker's column chunk
        // into disjoint `WorkspaceFrame` slices in parallel, then scatter to `out` on join.
        let tasks: [Mutex<Option<StagedSplitTask<'_>>>; MAX_WORKERS] =
            core::array::from_fn(|_| Mutex::new(None));
        let done: [Mutex<Option<StagedSplitDone<'_>>>; MAX_WORKERS] =
            core::array::from_fn(|_| Mutex::new(None));

        let mut cur_frame = frame;
        let mut col_start = 0_usize;
        for (idx, slot) in tasks.iter().enumerate().take(workers) {
            let width = base + usize::from(idx < rem);
            let (sr, rest) = cur_frame.try_alloc::<f64>(n * width)?;
            let (si, rest) = rest.try_alloc::<f64>(n * width)?;
            let (wf, rest) = rest.try_split_bytes(per_worker)?;
            cur_frame = rest;
            if let Ok(mut guard) = slot.lock() {
                *guard = Some(StagedSplitTask {
                    c0: col_start,
                    width,
                    sr,
                    si,
                    wf,
                });
            }
            col_start += width;
        }

        let first_err: Mutex<Option<Error>> = Mutex::new(None);
        execute_chunks(par, workers, 1, |start, end| {
            for (task_slot, done_slot) in tasks[start..end].iter().zip(&done[start..end]) {
                let task = task_slot.lock().ok().and_then(|mut g| g.take());
                if let Some(t) = task {
                    let res = self.exec_staged_chunk_into(
                        dir,
                        norm,
                        in_re,
                        in_im,
                        t.c0,
                        t.width,
                        t.sr,
                        t.si,
                        summary.all_cols_direct,
                        t.wf,
                    );
                    if let Err(err) = res
                        && let Ok(mut eg) = first_err.lock()
                        && eg.is_none()
                    {
                        *eg = Some(err);
                    }
                    if let Ok(mut guard) = done_slot.lock() {
                        *guard = Some(StagedSplitDone {
                            c0: t.c0,
                            width: t.width,
                            sr: t.sr,
                            si: t.si,
                        });
                    }
                }
            }
        });
        if let Ok(mut eg) = first_err.lock()
            && let Some(err) = eg.take()
        {
            return Err(err);
        }
        for slot in done.iter().take(workers) {
            if let Ok(mut guard) = slot.lock()
                && let Some(d) = guard.take()
            {
                for off in 0..d.width {
                    let base_off = off * n;
                    for r in 0..n {
                        out_re[(r, d.c0 + off)] = d.sr[base_off + r];
                        out_im[(r, d.c0 + off)] = d.si[base_off + r];
                    }
                }
            }
        }
        Ok(())
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "Stages a parallel worker column chunk into disjoint col-major buffers."
    )]
    fn exec_staged_chunk_into(
        &self,
        dir: FftDirection,
        norm: FftNorm,
        in_re: MatRef<'_, f64>,
        in_im: MatRef<'_, f64>,
        c0: usize,
        width: usize,
        sr: &mut [f64],
        si: &mut [f64],
        all_cols_direct: bool,
        wf: WorkspaceFrame<'_>,
    ) -> Result<()> {
        let n = self.inner.len;
        let ir_sub = in_re.subcols(c0, width)?;
        let ii_sub = in_im.subcols(c0, width)?;
        let or_mat = MatMut::from_col_major_slice_mut(sr, n, width)?;
        let oi_mat = MatMut::from_col_major_slice_mut(si, n, width)?;
        self.exec_batch_chunk_into(
            dir,
            norm,
            ir_sub,
            ii_sub,
            or_mat,
            oi_mat,
            all_cols_direct,
            wf,
        )
    }

    /// Execute a batched in-place split-complex FFT independently over every column of
    /// `(re, im)` under parallelism policy `par`.
    ///
    /// Leaves `(re, im)` untouched on any error.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`], [`Error::NonFiniteInput`],
    /// [`Error::NumericalInstability`], or [`Error::AllocationFailed`].
    pub fn exec_batch_split_in_place(
        &self,
        dir: FftDirection,
        norm: FftNorm,
        mut re: MatMut<'_, f64>,
        mut im: MatMut<'_, f64>,
        par: Par,
        ws: &mut Workspace,
    ) -> Result<()> {
        let n = self.inner.len;
        let ncols = re.ncols();
        check_len("re.nrows", n, re.nrows())?;
        check_len("im.nrows", n, im.nrows())?;
        check_len("im.ncols", ncols, im.ncols())?;
        if ncols == 0 {
            return Ok(());
        }
        let summary = scan_finite_batch_split("re", "im", re.as_ref(), im.as_ref())?;

        let bytes = self.batch_workspace_bytes(ncols, par)?;
        let mut frame = ws.try_scope(bytes)?;
        if summary.any_col_scaled {
            self.precheck_extreme_batch_cols(
                dir,
                norm,
                re.as_ref(),
                im.as_ref(),
                frame.reborrow(),
            )?;
        }

        let workers = resolve_batch_workers(n, ncols, par);
        if workers <= 1 {
            return self.exec_batch_chunk_in_place(
                dir,
                norm,
                re,
                im,
                summary.all_cols_direct,
                frame,
            );
        }

        let base = ncols / workers;
        let rem = ncols % workers;
        let strip_bytes = self.stockham_strip_workspace_bytes(ncols)?;
        let per_worker = checked_add_bytes(self.workspace_bytes()?, strip_bytes)?;

        if re.is_col_major() && im.is_col_major() {
            let slots: [Mutex<Option<SplitInPlaceTask<'_>>>; MAX_WORKERS] =
                core::array::from_fn(|_| Mutex::new(None));
            let mut cur_r = re;
            let mut cur_i = im;
            let mut cur_frame = frame;
            for (idx, slot) in slots.iter().enumerate().take(workers) {
                let width = base + usize::from(idx < rem);
                let (r_head, r_tail) = cur_r.split_at_col_mut(width)?;
                let (i_head, i_tail) = cur_i.split_at_col_mut(width)?;
                let (wf, rest_frame) = cur_frame.try_split_bytes(per_worker)?;
                cur_r = r_tail;
                cur_i = i_tail;
                cur_frame = rest_frame;
                if let Ok(mut guard) = slot.lock() {
                    *guard = Some(SplitInPlaceTask {
                        re: r_head,
                        im: i_head,
                        wf,
                    });
                }
            }
            let first_err: Mutex<Option<Error>> = Mutex::new(None);
            execute_chunks(par, workers, 1, |start, end| {
                for slot in &slots[start..end] {
                    let task = slot.lock().ok().and_then(|mut g| g.take());
                    if let Some(t) = task
                        && let Err(err) = self.exec_batch_chunk_in_place(
                            dir,
                            norm,
                            t.re,
                            t.im,
                            summary.all_cols_direct,
                            t.wf,
                        )
                        && let Ok(mut eg) = first_err.lock()
                        && eg.is_none()
                    {
                        *eg = Some(err);
                    }
                }
            });
            if let Ok(mut eg) = first_err.lock()
                && let Some(err) = eg.take()
            {
                return Err(err);
            }
            return Ok(());
        }

        // Non-col-major in-place parallel: stage into disjoint col-major buffers, run parallel
        // in-place transforms, and scatter back on join.
        let tasks: [Mutex<Option<StagedSplitTask<'_>>>; MAX_WORKERS] =
            core::array::from_fn(|_| Mutex::new(None));
        let done: [Mutex<Option<StagedSplitDone<'_>>>; MAX_WORKERS] =
            core::array::from_fn(|_| Mutex::new(None));
        let mut cur_frame = frame;
        let mut col_start = 0_usize;
        for (idx, slot) in tasks.iter().enumerate().take(workers) {
            let width = base + usize::from(idx < rem);
            let (sr, rest) = cur_frame.try_alloc::<f64>(n * width)?;
            let (si, rest) = rest.try_alloc::<f64>(n * width)?;
            let (wf, rest) = rest.try_split_bytes(per_worker)?;
            cur_frame = rest;
            for off in 0..width {
                let dst = off * n;
                for r in 0..n {
                    sr[dst + r] = re[(r, col_start + off)];
                    si[dst + r] = im[(r, col_start + off)];
                }
            }
            if let Ok(mut guard) = slot.lock() {
                *guard = Some(StagedSplitTask {
                    c0: col_start,
                    width,
                    sr,
                    si,
                    wf,
                });
            }
            col_start += width;
        }
        let first_err: Mutex<Option<Error>> = Mutex::new(None);
        execute_chunks(par, workers, 1, |start, end| {
            for (task_slot, done_slot) in tasks[start..end].iter().zip(&done[start..end]) {
                let task = task_slot.lock().ok().and_then(|mut g| g.take());
                if let Some(t) = task {
                    let res = self.exec_staged_chunk_in_place(
                        dir,
                        norm,
                        t.width,
                        t.sr,
                        t.si,
                        summary.all_cols_direct,
                        t.wf,
                    );
                    if let Err(err) = res
                        && let Ok(mut eg) = first_err.lock()
                        && eg.is_none()
                    {
                        *eg = Some(err);
                    }
                    if let Ok(mut guard) = done_slot.lock() {
                        *guard = Some(StagedSplitDone {
                            c0: t.c0,
                            width: t.width,
                            sr: t.sr,
                            si: t.si,
                        });
                    }
                }
            }
        });
        if let Ok(mut eg) = first_err.lock()
            && let Some(err) = eg.take()
        {
            return Err(err);
        }
        for slot in done.iter().take(workers) {
            if let Ok(mut guard) = slot.lock()
                && let Some(d) = guard.take()
            {
                for off in 0..d.width {
                    let base_off = off * n;
                    for r in 0..n {
                        re[(r, d.c0 + off)] = d.sr[base_off + r];
                        im[(r, d.c0 + off)] = d.si[base_off + r];
                    }
                }
            }
        }
        Ok(())
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "Stages a parallel worker in-place column chunk into disjoint col-major buffers."
    )]
    fn exec_staged_chunk_in_place(
        &self,
        dir: FftDirection,
        norm: FftNorm,
        width: usize,
        sr: &mut [f64],
        si: &mut [f64],
        all_cols_direct: bool,
        wf: WorkspaceFrame<'_>,
    ) -> Result<()> {
        let n = self.inner.len;
        let r_mat = MatMut::from_col_major_slice_mut(sr, n, width)?;
        let i_mat = MatMut::from_col_major_slice_mut(si, n, width)?;
        self.exec_batch_chunk_in_place(dir, norm, r_mat, i_mat, all_cols_direct, wf)
    }

    fn exec_batch_chunk_in_place(
        &self,
        dir: FftDirection,
        norm: FftNorm,
        mut re: MatMut<'_, f64>,
        mut im: MatMut<'_, f64>,
        all_cols_direct: bool,
        mut frame: WorkspaceFrame<'_>,
    ) -> Result<()> {
        let n = self.inner.len;
        let ncols = re.ncols();
        let alpha = norm_scale(dir, norm, n);

        let mut col = 0_usize;
        if let FftKind::Stockham(ref splan) = self.inner.kind {
            while let Some(w) = choose_batch_strip_width(n, ncols - col) {
                let strip_direct = if all_cols_direct {
                    true
                } else {
                    let mut direct = true;
                    for off in 0..w {
                        let peak = col_max_abs_finite(re.as_ref(), col + off)
                            .max(col_max_abs_finite(im.as_ref(), col + off));
                        if ScaleMode::from_max_abs(peak) != ScaleMode::Direct {
                            direct = false;
                            break;
                        }
                    }
                    direct
                };
                if strip_direct {
                    exec_direct_stockham_strip_in_place(
                        splan,
                        dir,
                        alpha,
                        re.reborrow_mut(),
                        im.reborrow_mut(),
                        col,
                        w,
                        frame.reborrow(),
                    )?;
                } else {
                    for off in 0..w {
                        self.exec_single_mat_col_in_place(
                            dir,
                            norm,
                            re.reborrow_mut(),
                            im.reborrow_mut(),
                            col + off,
                            false,
                            frame.reborrow(),
                        )?;
                    }
                }
                col += w;
            }
        }

        for c in col..ncols {
            self.exec_single_mat_col_in_place(
                dir,
                norm,
                re.reborrow_mut(),
                im.reborrow_mut(),
                c,
                all_cols_direct,
                frame.reborrow(),
            )?;
        }
        Ok(())
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "Executes a single validated batch column in place with arbitrary strided MatMut views."
    )]
    fn exec_single_mat_col_in_place(
        &self,
        dir: FftDirection,
        norm: FftNorm,
        mut re: MatMut<'_, f64>,
        mut im: MatMut<'_, f64>,
        col: usize,
        known_direct: bool,
        frame: WorkspaceFrame<'_>,
    ) -> Result<()> {
        let n = self.inner.len;
        let max_abs = if known_direct {
            1.0
        } else {
            col_max_abs_finite(re.as_ref(), col).max(col_max_abs_finite(im.as_ref(), col))
        };
        if re.is_col_major()
            && im.is_col_major()
            && let (Some(rc), Some(ic)) = (re.col_slice_mut(0, col, n), im.col_slice_mut(0, col, n))
        {
            return self.exec_validated_split_in_place(dir, norm, rc, ic, max_abs, frame);
        }

        let alpha = norm_scale(dir, norm, n);
        match ScaleMode::from_max_abs(max_abs) {
            ScaleMode::Zero => {
                for r in 0..n {
                    re[(r, col)] = 0.0;
                    im[(r, col)] = 0.0;
                }
                Ok(())
            }
            ScaleMode::Direct => {
                let (sr, frame) = frame.try_alloc::<f64>(n)?;
                let (si, frame) = frame.try_alloc::<f64>(n)?;
                let (dr, frame) = frame.try_alloc::<f64>(n)?;
                let (di, rest) = frame.try_alloc::<f64>(n)?;
                for r in 0..n {
                    sr[r] = re[(r, col)];
                    si[r] = im[(r, col)];
                }
                match dir {
                    FftDirection::Forward => self.exec_raw_fwd(sr, si, dr, di, alpha, rest)?,
                    FftDirection::Backward => self.exec_raw_fwd(si, sr, di, dr, alpha, rest)?,
                }
                for r in 0..n {
                    re[(r, col)] = dr[r];
                    im[(r, col)] = di[r];
                }
                Ok(())
            }
            ScaleMode::Scaled(exp) => {
                let (sr, frame) = frame.try_alloc::<f64>(n)?;
                let (si, frame) = frame.try_alloc::<f64>(n)?;
                let (dr, frame) = frame.try_alloc::<f64>(n)?;
                let (di, rest) = frame.try_alloc::<f64>(n)?;
                let shift = -exp;
                for r in 0..n {
                    sr[r] = linearspan_core::norm::scale_by_pow2_exp(re[(r, col)], shift);
                    si[r] = linearspan_core::norm::scale_by_pow2_exp(im[(r, col)], shift);
                }
                match dir {
                    FftDirection::Forward => self.exec_raw_fwd(sr, si, dr, di, alpha, rest)?,
                    FftDirection::Backward => self.exec_raw_fwd(si, sr, di, dr, alpha, rest)?,
                }
                postscale_and_check_split(dr, di, exp)?;
                for r in 0..n {
                    re[(r, col)] = dr[r];
                    im[(r, col)] = di[r];
                }
                Ok(())
            }
        }
    }
}
