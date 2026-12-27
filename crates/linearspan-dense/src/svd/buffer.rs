//! Thin SVD storage and dispatch. All work is oriented tall, including wide inputs.
use linearspan_blas::block_householder_workspace_bytes;
use linearspan_core::{
    Error, Execution, Mat, MatMut, MatRef, Par, Result, Workspace, auto_factor_par,
    validate_finite_mat_named,
};

use super::bidiag::{
    BIDIAG_NB, PanelScratch, accumulate_bidiag_uv, apply_qr_prereduce_q,
    bidiag_1stage_values_frame_bytes, bidiag_1stage_values_with_frame, bidiag_reduce_in_place,
    bidiag_workspace_bytes, blocked_qr_prereduce, qr_prereduce_frame_bytes,
    qr_prereduce_values_only_with_frame, svd_qr_nb,
};
use super::sbr::{
    SVD_SBR_FULL_THRESHOLD, SVD_SBR_VALUES_THRESHOLD, SvdSbrScratch, accumulate_sbr_uv_in_place,
    gb2bd_in_place, ge2gb_frame_bytes, ge2gb_with_frame, svd_wy2_wy1_workspace_bytes,
    values_only_band,
};
use super::{
    SVD_DC_THRESHOLD, ThinSvd, bidiag_svd_dc, bidiag_svd_qr, dc::DcScratch, should_qr_prereduce,
};
use crate::symeig::sbr::SBR_B_LARGE;
use crate::{
    centered_spectrum_shift, ilog2_floor_pos,
    reuse::{resize, resize_mat},
    scale_by_pow2_exp,
    spectral::{WyScratch, merge_bytes, slab_wy},
};

/// Reusable output and scratch for [`ThinSvd::factor_thin_into`].
/// Reuse the buffer across matrices of the same shape, even when their
/// numerical ranks differ. A new factorization replaces both bases.
pub struct ThinSvdBuffer {
    pub(super) factor: ThinSvd,
    scratch: Scratch,
}

impl ThinSvdBuffer {
    /// Creates an empty reusable buffer with no initial heap allocation.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}

impl Default for ThinSvdBuffer {
    fn default() -> Self {
        Self {
            factor: ThinSvd {
                u: Mat::default(),
                v: Mat::default(),
                s: Vec::new(),
                nrows: 0,
                ncols: 0,
            },
            scratch: Scratch::default(),
        }
    }
}

impl core::fmt::Debug for ThinSvdBuffer {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("ThinSvdBuffer").finish_non_exhaustive()
    }
}

#[derive(Default)]
struct Scratch {
    work: Mat<f64>,
    t: Mat<f64>,
    r: Mat<f64>,
    e: Vec<f64>,
    tau_u: Vec<f64>,
    tau_v: Vec<f64>,
    panel: PanelScratch,
    dc: DcScratch,
    wy: WyScratch,
    sbr: SvdSbrScratch,
}

// Every unreduced block has a nonzero superdiagonal minor of order
// size - 1. Its nullity is therefore exactly one if any diagonal is
// zero, and zero otherwise. Check the original matrix only on a drop
// from this rank, including a mode lost before final unscaling.
pub(super) fn bidiagonal_rank(d: &[f64], e: &[f64]) -> usize {
    let mut rank = d.len();
    if d.contains(&0.0) {
        let mut singular = false;
        for (i, &v) in d.iter().enumerate() {
            singular |= v == 0.0;
            if i == e.len() || e[i] == 0.0 {
                rank -= usize::from(singular);
                singular = false;
            }
        }
    }
    rank
}

impl Scratch {
    // Reserve the largest of the sequential phases. The hot path and the zero
    // warmup use the same reduction dimensions and inner parallelism policy.
    fn prepare(&mut self, m: usize, n: usize, par: Par, ws: &mut Workspace) -> Result<Par> {
        if m <= crate::qr_small::SHORT_ROWS {
            // The direct path works in the outputs. Rank and orientation
            // checks after unscaling can each reuse this workspace.
            ws.preallocate(Workspace::bytes_for::<f64>(n * n + n)?)?;
            return Ok(par);
        }
        resize_mat(&mut self.work, m, n)?;
        resize(&mut self.e, n - 1, 0.0)?;
        resize(&mut self.tau_u, n, 0.0)?;
        resize(&mut self.tau_v, n.saturating_sub(2), 0.0)?;
        let mut bytes = 0;
        let (rows, inner) = if should_qr_prereduce(m, n) {
            let nb = svd_qr_nb(n);
            resize_mat(&mut self.t, nb, n)?;
            resize_mat(&mut self.r, n, n)?;
            bytes = block_householder_workspace_bytes(m, nb, n, par)?;
            if slab_wy(n, par) {
                self.wy.prepare(m, n, nb, par)?;
            }
            (
                n,
                match par {
                    Par::Seq | Par::Threads(0 | 1) => Par::Seq,
                    Par::Auto => auto_factor_par(n, n),
                    Par::Threads(t) => Par::Threads(t),
                },
            )
        } else {
            (m, par)
        };
        self.panel.prepare(rows, n)?;
        if n >= SVD_SBR_FULL_THRESHOLD {
            self.sbr.prepare(n, SBR_B_LARGE)?;
            bytes = bytes
                .max(ge2gb_frame_bytes(rows, n, SBR_B_LARGE, inner)?)
                .max(svd_wy2_wy1_workspace_bytes(rows, n, SBR_B_LARGE, inner)?);
        } else {
            bytes = bytes.max(bidiag_workspace_bytes(rows, n, inner)?);
        }
        if n >= SVD_DC_THRESHOLD {
            self.dc.prepare(n, inner)?;
            bytes = bytes.max(merge_bytes(n, n, 2, inner)?);
        }
        if n >= SVD_SBR_FULL_THRESHOLD {
            // Back-transformation uses `ws` directly via `svd_wy2_wy1_workspace_bytes`.
        } else if n >= SVD_DC_THRESHOLD && slab_wy(n, inner) {
            self.wy.prepare(rows, n, BIDIAG_NB, inner)?;
            bytes = bytes.max(Workspace::bytes_for::<f64>(BIDIAG_NB * n)?);
        } else {
            bytes = bytes.max(block_householder_workspace_bytes(
                rows,
                n.min(BIDIAG_NB),
                n,
                inner,
            )?);
            // With a full-width left block U has no trailing GEMM on
            // square inputs, but V still has one row below its n-2 reflectors.
            if n > 2 {
                bytes = bytes.max(block_householder_workspace_bytes(
                    n - 1,
                    (n - 2).min(BIDIAG_NB),
                    if n >= SVD_DC_THRESHOLD { n } else { n - 1 },
                    inner,
                )?);
            }
        }
        // Triangular orientation checks can reuse the larger D&C
        // workspace above the split and need one square basis otherwise.
        if m == n && n < SVD_DC_THRESHOLD {
            bytes = bytes.max(Workspace::bytes_for::<f64>(n * n)?);
        }
        ws.preallocate(bytes)?;
        Ok(inner)
    }

    fn factor(
        &mut self,
        f: &mut ThinSvd,
        original: MatRef<'_, f64>,
        par: Par,
        inner: Par,
        ws: &mut Workspace,
        shift: i32,
    ) -> Result<usize> {
        let (m, n) = self.work.as_ref().shape();
        let (mut u, mut v) = if f.nrows >= f.ncols {
            (f.u.as_mut(), f.v.as_mut())
        } else {
            (f.v.as_mut(), f.u.as_mut())
        };
        let qr = should_qr_prereduce(m, n);
        let work = if qr {
            blocked_qr_prereduce(
                self.work.as_mut(),
                self.t.as_mut(),
                &mut self.tau_u,
                self.r.as_mut(),
                par,
                ws,
            )?;
            &mut self.r
        } else {
            &mut self.work
        };
        let use_sbr = n >= SVD_SBR_FULL_THRESHOLD;
        if use_sbr {
            let needed = ge2gb_frame_bytes(work.nrows(), n, SBR_B_LARGE, inner)?;
            let frame = ws.try_scope(needed)?;
            ge2gb_with_frame(
                work.as_mut(),
                &mut self.sbr.ab,
                Some(&mut self.sbr.t_u_s1),
                Some(&mut self.sbr.t_v_s1),
                SBR_B_LARGE,
                inner,
                frame,
            )?;
            gb2bd_in_place(
                &mut self.sbr.ab,
                n,
                SBR_B_LARGE,
                &mut f.s,
                &mut self.e,
                Some((
                    &mut self.sbr.v2_u_store,
                    &mut self.sbr.v2_v_store,
                    &self.sbr.strip_offsets,
                )),
                inner,
            )?;
        } else {
            bidiag_reduce_in_place(
                work.as_mut(),
                &mut f.s,
                &mut self.e,
                &mut self.tau_u,
                &mut self.tau_v,
                inner,
                ws,
                &mut self.panel,
            )?;
        }
        let mut rank = bidiagonal_rank(&f.s, &self.e);
        let reduced = n >= SVD_DC_THRESHOLD;
        let mut left = u.reborrow_mut().subrows_mut(0, work.nrows())?;
        if reduced {
            let (diag, edge) = self.panel.save_bidiagonal(&f.s, &self.e);
            bidiag_svd_dc(
                &mut f.s,
                &mut self.e,
                left.reborrow_mut(),
                v.reborrow_mut().transpose_mut(),
                inner,
                ws,
                &mut self.dc,
                shift,
            )?;
            // Skip a retry only with an exact structural rank bound.
            // Count resolved modes using the same criterion as rank(None):
            // a positive rounding artifact from a repeated column must
            // not stand in for a lost direction in another block.
            // This test chooses the solver and never truncates its output.
            if rank != 0 && f.s[rank - 1] == 0.0 {
                let tol = super::resolve_opt_rel_tol("tol", None, m, n)?;
                let resolved =
                    f.s.partition_point(|&v| crate::exceeds_rel_threshold(v, tol, f.s[0]));
                if crate::spectral_rank::structural_rank_at_most(original, false, resolved) {
                    rank = resolved;
                } else {
                    f.s.copy_from_slice(diag);
                    self.e.copy_from_slice(edge);
                    left.fill(0.);
                    v.fill(0.);
                    for i in 0..n {
                        left[(i, i)] = 1.;
                        v[(i, i)] = 1.;
                    }
                    bidiag_svd_qr(
                        &mut f.s,
                        &mut self.e,
                        left.reborrow_mut(),
                        v.reborrow_mut().transpose_mut(),
                        shift,
                    )?;
                }
            }
        }
        if use_sbr {
            accumulate_sbr_uv_in_place(
                work.as_mut(),
                SBR_B_LARGE,
                &self.sbr,
                left.reborrow_mut(),
                v.reborrow_mut(),
                inner,
                ws,
            )?;
        } else {
            accumulate_bidiag_uv(
                work.as_mut(),
                &self.tau_u,
                &self.tau_v,
                left.reborrow_mut(),
                v.reborrow_mut(),
                reduced,
                inner,
                ws,
                &mut self.wy,
            )?;
        }
        if !reduced {
            if qr {
                // Keep Givens column rotations on contiguous L1/L2 `self.r` (stride `n`)
                // instead of strided `u[0..n, 0..n]` (stride `m`).
                self.r.as_mut().copy_from(left.as_ref())?;
                bidiag_svd_qr(
                    &mut f.s,
                    &mut self.e,
                    self.r.as_mut(),
                    v.transpose_mut(),
                    shift,
                )?;
                left.copy_from(self.r.as_ref())?;
            } else {
                bidiag_svd_qr(&mut f.s, &mut self.e, left, v.transpose_mut(), shift)?;
            }
        }
        if qr {
            apply_qr_prereduce_q(
                self.work.as_ref(),
                self.t.as_ref(),
                u,
                par,
                ws,
                &mut self.wy,
            )?;
        }
        Ok(rank)
    }
}

// A square lower bidiagonal is already in the target form after
// transposition. That orientation needs no nontrivial Householder
// reflector and preserves the relative scale of every entry. The
// argument does not extend to an arbitrary lower triangle.
pub(super) fn transpose_lower_bidiagonal(a: MatRef<'_, f64>) -> bool {
    let n = a.ncols();
    a.nrows() == n
        && (1..n).any(|i| a[(i, i - 1)] != 0.0)
        && (0..n).all(|j| (0..j).chain(j + 2..n).all(|i| a[(i, j)] == 0.0))
}

// Certify that l2_norm would leave a short column unchanged. Use
// the same rounded squares, with at most d = ceil(m/8) + 2 additions
// along any path. For u = EPSILON/2, a result within (12-d)u of one
// puts the exact sum of those squares within 12.01u. This also proves
// the peak is ordinary, so l2_norm uses the unscaled squares. Its
// compensated sum has error < 0.01u before final rounding. Even with
// rounding of both that sum and its square root, the norm differs
// from one by less than 8u. Non-finite values fail the comparison.
#[inline]
fn unit_column(col: &[f64]) -> bool {
    if col.len() > crate::qr_small::SHORT_ROWS {
        return false;
    }
    let (blocks, rest) = col.as_chunks::<8>();
    let mut lanes = [0.; 8];
    for (a, &x) in lanes.iter_mut().zip(rest) {
        *a = x * x;
    }
    for block in blocks {
        for i in 0..8 {
            lanes[i] += block[i] * block[i];
        }
    }
    let [a, b, c, d, e, f, g, h] = lanes;
    let sum = ((a + b) + (c + d)) + ((e + f) + (g + h));
    let depth = col.len().div_ceil(8) + 2;
    (sum - 1.).abs() <= (12. - depth as f64) * (0.5 * f64::EPSILON)
}

// Long QR sweeps through a cluster of nearly equal values can accumulate
// norm drift on just one basis. Correct only the affected columns. The
// singular values were computed by the scalar chase, independently of
// the vector updates, and must not absorb this drift.
fn restore_unit_columns(q: &mut Mat<f64>) -> Result<()> {
    let m = q.nrows();
    let data = q
        .try_as_col_major_slice_mut()
        .ok_or_else(|| Error::InvalidInput {
            detail: "ThinSvd requires packed output columns".to_owned(),
        })?;
    for col in data.chunks_exact_mut(m) {
        if unit_column(col) {
            continue;
        }
        let norm = linearspan_core::l2_norm(col);
        if norm == 0. || !norm.is_finite() {
            return Err(Error::NumericalInstability {
                detail: "ThinSvd produced an invalid singular vector".to_owned(),
            });
        }
        if (norm - 1.).abs() > 4. * f64::EPSILON {
            let scale = norm.recip();
            for x in col {
                *x *= scale;
            }
        }
    }
    Ok(())
}

impl ThinSvdBuffer {
    pub(super) fn compute(
        &mut self,
        a: MatRef<'_, f64>,
        par: Par,
        ws: &mut Workspace,
        reuse: bool,
    ) -> Result<()> {
        let (m, n) = a.shape();
        if a.is_empty() {
            return Err(Error::InvalidInput {
                detail: format!("ThinSvd::factor_thin: matrix must be non-empty, got {m}x{n}"),
            });
        }
        let direct = m.max(n) <= crate::qr_small::SHORT_ROWS;
        let (ordinary, pre_bounds) = if direct {
            (crate::qr_small::ordinary_design(a)?, None)
        } else if let Some(bounds) = super::scan_finite_and_bounds(a) {
            (false, Some(bounds))
        } else {
            validate_finite_mat_named("a", a)?;
            (false, None)
        };
        let k = m.min(n);
        let f = &mut self.factor;
        resize_mat(&mut f.u, m, k)?;
        resize_mat(&mut f.v, n, k)?;
        resize(&mut f.s, k, 0.0)?;
        f.nrows = m;
        f.ncols = n;
        if m == 1 && n == 1 {
            let val = a[(0, 0)];
            f.u[(0, 0)] = if val < 0.0 { -1.0 } else { 1.0 };
            f.v[(0, 0)] = 1.0;
            f.s[0] = val.abs();
            return Ok(());
        }
        let tall = if m >= n { a } else { a.transpose() };
        // The short QR range screen has already proved finiteness
        // and a zero shift. A nonzero leading entry rules out the
        // all-zero case. Otherwise retain the full magnitude scan.
        let shift = if ordinary && a[(0, 0)] != 0.0 {
            Some(0)
        } else {
            let (smallest, largest) =
                pre_bounds.unwrap_or_else(|| crate::spectral::magnitude_bounds(tall));
            (largest != 0.0).then(|| {
                centered_spectrum_shift(ilog2_floor_pos(smallest), ilog2_floor_pos(largest))
            })
        };
        let Some(shift) = shift else {
            f.u.as_mut().fill(0.0);
            f.v.as_mut().fill(0.0);
            f.s.fill(0.0);
            for i in 0..k {
                f.u[(i, i)] = 1.0;
                f.v[(i, i)] = 1.0;
            }
            if reuse {
                self.scratch.prepare(tall.nrows(), k, par, ws)?;
            }
            return Ok(());
        };
        let dual = transpose_lower_bidiagonal(tall);
        let tall = if dual { tall.transpose() } else { tall };
        let scratch = &mut self.scratch;

        let inner = if direct && !reuse {
            par
        } else {
            scratch.prepare(tall.nrows(), k, par, ws)?
        };
        let (left, right) = if m >= n {
            (&mut f.u, &mut f.v)
        } else {
            (&mut f.v, &mut f.u)
        };
        let target = if direct {
            &mut *left
        } else {
            &mut scratch.work
        };

        let gathered = if m == n && n >= 3 && !dual {
            super::triangular::gather_if_interleaved(a, target.as_mut(), shift, ws)?
        } else {
            None
        };
        let ordered = gathered.is_some();
        let dual = dual || gathered == Some(true);
        if !ordered && shift == 0 {
            if tall.is_row_major() {
                linearspan_blas::blas1::transpose_tile_col_to_row(
                    tall.transpose(),
                    target.as_mut().transpose_mut(),
                )?;
            } else {
                target.as_mut().copy_from(tall)?;
            }
        } else if !ordered {
            for j in 0..k {
                for i in 0..tall.nrows() {
                    target[(i, j)] = scale_by_pow2_exp(tall[(i, j)], shift);
                }
            }
        }
        let rank = if direct {
            let e = &mut [0.; crate::qr_small::SHORT_ROWS][..k - 1];
            // Padded input may have bypassed the packed range check.
            let ordinary =
                ordinary || (shift == 0 && crate::qr_small::ordinary_design(left.as_ref())?);
            super::bidiag::reduce_short(left.as_mut(), right.as_mut(), &mut f.s, e, ordinary)
                .and_then(|complete| {
                    if complete {
                        return Ok(1);
                    }
                    let rank = bidiagonal_rank(&f.s, e);
                    bidiag_svd_qr(
                        &mut f.s,
                        e,
                        left.as_mut(),
                        right.as_mut().transpose_mut(),
                        shift,
                    )?;
                    Ok(rank)
                })
        } else {
            scratch.factor(f, tall, par, inner, ws, shift)
        }
        .map_err(crate::spectral::internal_error)?;
        if dual {
            core::mem::swap(&mut f.u, &mut f.v);
        }
        let structural_zero = super::triangular::refine(a, f, &mut scratch.work, ordered, ws)?;
        let lost_mode = !structural_zero && rank != 0 && f.s[rank - 1] == 0.0;
        if lost_mode && direct {
            crate::spectral_rank::check_unscaled_spectrum(a, false, &f.s, ws)?;
        } else if lost_mode {
            // Reflectors are no longer needed. The tall copy contains at least k² entries.
            let basis =
                scratch
                    .work
                    .try_as_col_major_slice_mut()
                    .ok_or_else(|| Error::InvalidInput {
                        detail: "ThinSvd requires column-major scratch".to_owned(),
                    })?;
            let retained = f.s.iter().filter(|&&v| v != 0.0).count();
            crate::spectral_rank::check_rank(
                a,
                false,
                retained,
                &mut basis[..k * k],
                &mut scratch.tau_u,
            )?;
        }
        if k < SVD_DC_THRESHOLD
            && f.s
                .windows(2)
                .any(|pair| pair[1] > 0. && pair[0] - pair[1] <= f64::EPSILON.sqrt() * pair[0])
        {
            restore_unit_columns(&mut f.u)?;
            restore_unit_columns(&mut f.v)?;
        }
        validate_finite_mat_named("u", f.u.as_ref()).map_err(|_| Error::NumericalInstability {
            detail: "ThinSvd::factor_thin produced non-finite U entries".to_owned(),
        })?;
        validate_finite_mat_named("v", f.v.as_ref()).map_err(|_| Error::NumericalInstability {
            detail: "ThinSvd::factor_thin produced non-finite V entries".to_owned(),
        })?;
        Ok(())
    }
}

#[inline]
#[allow(
    dead_code,
    reason = "Wave 3a values-only path wrapped publicly in Wave 3b."
)]
const fn svd_alloc_overflow() -> Error {
    Error::AllocationFailed {
        bytes: usize::MAX,
        align: 64,
    }
}

/// Check whether a square matrix `a` ($n \times n$, $n \ge 3$) is lower- or upper-triangular with
/// a tiny diagonal entry relative to its peak, requiring isolated-mode certification.
#[allow(
    dead_code,
    reason = "Wave 3a values-only path wrapped publicly in Wave 3b."
)]
fn needs_triangular_values_refine(a: MatRef<'_, f64>) -> bool {
    let n = a.ncols();
    if n < 3 || a.nrows() != n {
        return false;
    }
    let (mut lower, mut upper) = (true, true);
    let (mut low_diag, mut peak) = (f64::INFINITY, 0.0_f64);
    for col in 0..n {
        let d = a[(col, col)].abs();
        low_diag = low_diag.min(d);
        peak = peak.max(d);
        for row in (col + 1)..n {
            let (v_lo, v_hi) = (a[(row, col)], a[(col, row)]);
            lower &= v_hi == 0.0;
            upper &= v_lo == 0.0;
            if !(lower || upper) {
                return false;
            }
            peak = peak.max(v_lo.abs()).max(v_hi.abs());
        }
    }
    let tol = 16.0 * (n as f64) * f64::EPSILON;
    peak > 0.0
        && (low_diag <= f64::EPSILON.sqrt() * peak || low_diag <= f64::MIN_POSITIVE * (1.0 + tol))
}

/// Zero-allocation singular-value computation on the strongly-graded square triangular cold path.
#[cold]
#[allow(
    dead_code,
    reason = "Wave 3a values-only path wrapped publicly in Wave 3b."
)]
fn compute_graded_triangular_values_only(
    a: MatRef<'_, f64>,
    out_s: &mut [f64],
    ws: &mut Workspace,
) -> Result<()> {
    use crate::spectral::internal_error;
    let n = a.nrows();
    if n <= crate::qr_small::SHORT_ROWS {
        let mut short_u = [0.0_f64; crate::qr_small::SHORT_ROWS * crate::qr_small::SHORT_ROWS];
        let mut short_v = [0.0_f64; crate::qr_small::SHORT_ROWS * crate::qr_small::SHORT_ROWS];
        let mut short_w = [0.0_f64; crate::qr_small::SHORT_ROWS * crate::qr_small::SHORT_ROWS];
        let mut short_s = [0.0_f64; crate::qr_small::SHORT_ROWS];
        let mut short_e = [0.0_f64; crate::qr_small::SHORT_ROWS];
        let (smallest, largest) = crate::spectral::magnitude_bounds(a);
        let shift = centered_spectrum_shift(ilog2_floor_pos(smallest), ilog2_floor_pos(largest));
        let dual = transpose_lower_bidiagonal(a);
        let src = if dual { a.transpose() } else { a };

        let mut u_mat = MatMut::from_col_major_slice_mut(&mut short_u[..n * n], n, n)?;
        let mut v_mat = MatMut::from_col_major_slice_mut(&mut short_v[..n * n], n, n)?;
        let gathered = if !dual {
            super::triangular::gather_if_interleaved(a, u_mat.reborrow_mut(), shift, ws)?
        } else {
            None
        };
        let ordered = gathered.is_some();
        let dual = dual || gathered == Some(true);
        if !ordered {
            for j in 0..n {
                for i in 0..n {
                    u_mat[(i, j)] = scale_by_pow2_exp(src[(i, j)], shift);
                }
            }
        }
        let s = &mut short_s[..n];
        let e = &mut short_e[..n - 1];
        let complete =
            super::bidiag::reduce_short(u_mat.reborrow_mut(), v_mat.reborrow_mut(), s, e, false)
                .map_err(internal_error)?;
        let rank = if complete {
            1
        } else {
            let r = bidiagonal_rank(s, e);
            bidiag_svd_qr(
                s,
                e,
                u_mat.reborrow_mut(),
                v_mat.reborrow_mut().transpose_mut(),
                shift,
            )
            .map_err(internal_error)?;
            r
        };
        let structural_zero = refine_graded_triangular_values_in_ws(
            a,
            s,
            u_mat.as_ref(),
            v_mat.as_ref(),
            dual,
            ordered,
            &mut short_w[..n * n],
            ws,
        )?;
        if !structural_zero && rank != 0 && s[rank - 1] == 0.0 {
            crate::spectral_rank::check_unscaled_spectrum(a, false, s, ws)?;
        }
        out_s.copy_from_slice(s);
        return Ok(());
    }

    let lower = if (0..n).all(|c| (c + 1..n).all(|r| a[(c, r)] == 0.0)) {
        a
    } else {
        a.transpose()
    };
    let (smallest, largest) = crate::spectral::magnitude_bounds(lower);
    let shift = centered_spectrum_shift(ilog2_floor_pos(smallest), ilog2_floor_pos(largest));
    let mut structural_nulls = 0_usize;
    let total = svd_values_only_workspace_bytes(n, n, Par::Seq)?;
    let (s_stage, nulls_found, rank_est) = {
        let frame = ws.try_scope(total)?;
        let (work_s, f1) = frame.try_alloc::<f64>(n * n)?;
        let (s_buf, f2) = f1.try_alloc::<f64>(n)?;
        let (e_buf, f3) = f2.try_alloc::<f64>(n)?;
        let (order, f4) = f3.try_alloc::<usize>(n)?;
        for (i, slot) in order.iter_mut().enumerate() {
            *slot = i;
        }
        let mut comp_len = 0_usize;
        let (comp_starts, mut rem_f) = f4.try_alloc::<usize>(n + 1)?;
        let mut start = 0_usize;
        while start < n {
            comp_starts[comp_len] = start;
            comp_len += 1;
            let mut first = start;
            for i in (start + 1)..n {
                if order[i] < order[first] {
                    first = i;
                }
            }
            order.swap(start, first);
            let (mut end, mut next) = (start + 1, start);
            while next < end {
                let row_i = order[next];
                let unvisited = end..n;
                for p in unvisited {
                    let col_j = order[p];
                    if lower[(row_i, col_j)] != 0.0 || lower[(col_j, row_i)] != 0.0 {
                        order.swap(p, end);
                        end += 1;
                    }
                }
                next += 1;
            }
            order[start..end].sort_unstable();
            start = end;
        }
        comp_starts[comp_len] = n;

        let mut total_rank = 0_usize;
        for c_idx in 0..comp_len {
            let (c0, c1) = (comp_starts[c_idx], comp_starts[c_idx + 1]);
            let cn = c1 - c0;
            if cn == 1 {
                let d = lower[(order[c0], order[c0])].abs();
                s_buf[c0] = d;
                if d == 0.0 {
                    structural_nulls += 1;
                } else {
                    total_rank += 1;
                }
                continue;
            }
            let mut min_d = f64::INFINITY;
            for (jj, &src_j) in order[c0..c1].iter().enumerate() {
                min_d = min_d.min(lower[(src_j, src_j)].abs());
                for (ii, &src_i) in order[c0..c1].iter().enumerate() {
                    work_s[jj * cn + ii] = scale_by_pow2_exp(lower[(src_j, src_i)], shift);
                }
            }
            let comp_mat = MatMut::from_col_major_slice_mut(&mut work_s[..cn * cn], cn, cn)?;
            let s_sub = &mut s_buf[c0..c1];
            let e_sub = &mut e_buf[..cn - 1];
            if cn >= SVD_SBR_VALUES_THRESHOLD {
                let b = values_only_band(cn);
                let (ab_sub, sbr_f) = rem_f.reborrow().try_alloc::<f64>(3 * b * cn)?;
                ge2gb_with_frame(comp_mat, ab_sub, None, None, b, Par::Seq, sbr_f)
                    .map_err(internal_error)?;
                gb2bd_in_place(ab_sub, cn, b, s_sub, e_sub, None, Par::Seq)
                    .map_err(internal_error)?;
            } else {
                bidiag_1stage_values_with_frame(comp_mat, s_sub, e_sub, Par::Seq, rem_f.reborrow())
                    .map_err(internal_error)?;
            }
            total_rank += bidiagonal_rank(s_sub, e_sub);
            let empty = MatMut::from_col_major_slice_mut(&mut [], 0, 0)?;
            let empty2 = MatMut::from_col_major_slice_mut(&mut [], 0, 0)?;
            bidiag_svd_qr(s_sub, e_sub, empty, empty2, shift).map_err(internal_error)?;

            if min_d == 0.0 {
                s_sub[cn - 1] = 0.0;
                structural_nulls += 1;
            } else {
                let tol = 16.0 * (cn as f64) * f64::EPSILON;
                let (peak, gap) = (s_sub[0], s_sub[cn - 2]);
                if s_sub[cn - 1] <= f64::EPSILON.sqrt() * peak && gap > tol * peak {
                    let (mut m_acc, mut e_acc) = (1.0_f64, 0_i64);
                    for &idx in &order[c0..c1] {
                        let d_abs = lower[(idx, idx)].abs();
                        let r = ilog2_floor_pos(d_abs);
                        m_acc *= scale_by_pow2_exp(d_abs, -r);
                        e_acc += i64::from(r);
                        let p = ilog2_floor_pos(m_acc);
                        m_acc = scale_by_pow2_exp(m_acc, -p);
                        e_acc += i64::from(p);
                    }
                    for &sv in &s_sub[..cn - 1] {
                        let r = ilog2_floor_pos(sv);
                        m_acc /= scale_by_pow2_exp(sv, -r);
                        e_acc -= i64::from(r);
                        let p = ilog2_floor_pos(m_acc);
                        m_acc = scale_by_pow2_exp(m_acc, -p);
                        e_acc += i64::from(p);
                    }
                    let sigma = super::scale_by_pow2_i64(m_acc, e_acc);
                    let uncertainty = (tol * peak) / gap;
                    if (s_sub[cn - 1] - sigma).abs() > uncertainty * sigma {
                        s_sub[cn - 1] = sigma;
                    }
                }
            }
        }
        s_buf.sort_unstable_by(|x, y| y.total_cmp(x));
        out_s.copy_from_slice(s_buf);
        (out_s[n - 1], structural_nulls, total_rank)
    };

    let tol = 16.0 * (n as f64) * f64::EPSILON;
    if nulls_found == 0 && s_stage <= f64::MIN_POSITIVE * (1.0 + tol) {
        let mut min_j = 0_usize;
        for i in 1..n {
            if lower[(i, i)].abs() < lower[(min_j, min_j)].abs() {
                min_j = i;
            }
        }
        if lower[(min_j, min_j)] != 0.0 && (1..n).all(|i| lower[(i, i - 1)] != 0.0) {
            let isolated = out_s[n - 2] > tol * out_s[0] + 2.0 * f64::MIN_POSITIVE;
            let ticks = super::midpoint::rounded(lower, min_j, s_stage.to_bits(), isolated, ws)?;
            if ticks == 0 {
                return Err(Error::NumericalInstability {
                    detail: "an isolated triangular singular value underflowed".to_owned(),
                });
            }
            out_s[n - 1] = f64::from_bits(ticks);
            out_s.sort_unstable_by(|x, y| y.total_cmp(x));
        }
    }
    let structural_zero =
        nulls_found > 0 && out_s.iter().filter(|&&v| v == 0.0).count() <= nulls_found;
    if !structural_zero && rank_est != 0 && out_s[rank_est - 1] == 0.0 {
        crate::spectral_rank::check_unscaled_spectrum(a, false, out_s, ws)?;
    }
    Ok(())
}

#[allow(
    dead_code,
    clippy::too_many_arguments,
    reason = "Wave 3a short <=64x64 stack-staged triangular singular-value refinement helper."
)]
fn refine_graded_triangular_values_in_ws(
    a: MatRef<'_, f64>,
    s: &mut [f64],
    u_raw: MatRef<'_, f64>,
    v_raw: MatRef<'_, f64>,
    dual: bool,
    ordered: bool,
    orig_buf: &mut [f64],
    ws: &mut Workspace,
) -> Result<bool> {
    let n = s.len();
    let (u_eff, v_eff) = if dual { (v_raw, u_raw) } else { (u_raw, v_raw) };
    let target_a = if ordered {
        let mut order = [0_usize; crate::qr_small::SHORT_ROWS];
        let ord = &mut order[..n];
        for (i, slot) in ord.iter_mut().enumerate() {
            *slot = i;
        }
        let mut start = 0_usize;
        while start < n {
            let mut first = start;
            for i in (start + 1)..n {
                if ord[i] < ord[first] {
                    first = i;
                }
            }
            ord.swap(start, first);
            let (mut end, mut next) = (start + 1, start);
            while next < end {
                let ri = ord[next];
                let unvisited = end..n;
                for p in unvisited {
                    let cj = ord[p];
                    if a[(ri, cj)] != 0.0 || a[(cj, ri)] != 0.0 {
                        ord.swap(p, end);
                        end += 1;
                    }
                }
                next += 1;
            }
            ord[start..end].sort_unstable();
            start = end;
        }
        for (j, &sj) in ord.iter().enumerate() {
            for (i, &si) in ord.iter().enumerate() {
                orig_buf[j * n + i] = a[(si, sj)];
            }
        }
        MatRef::from_col_major_slice(orig_buf, n, n)?
    } else {
        a
    };

    let lower_flag = (0..n).all(|c| (c + 1..n).all(|r| target_a[(c, r)] == 0.0));
    let lower = if lower_flag {
        target_a
    } else {
        target_a.transpose()
    };
    let (mut start, mut end, mut nulls) = (0_usize, 1_usize, 0_usize);
    for i in 0..n {
        if let Some(k) = (end..n).rev().find(|&k| lower[(k, i)] != 0.0) {
            end = k + 1;
        }
        if i + 1 == end {
            nulls += usize::from(refine_short_block_values(
                lower,
                s,
                u_eff,
                v_eff,
                start,
                end,
                !lower_flag,
                ws,
            )?);
            start = end;
            end += 1;
        }
    }
    s.sort_unstable_by(|x, y| y.total_cmp(x));
    Ok(nulls > 0 && s.iter().filter(|&&x| x == 0.0).count() <= nulls)
}

#[allow(
    dead_code,
    clippy::too_many_arguments,
    reason = "Wave 3a short <=64x64 stack-staged triangular component singular-value refinement."
)]
fn refine_short_block_values(
    a: MatRef<'_, f64>,
    s: &mut [f64],
    u: MatRef<'_, f64>,
    v: MatRef<'_, f64>,
    start: usize,
    end: usize,
    transposed: bool,
    ws: &mut Workspace,
) -> Result<bool> {
    use linearspan_core::exact::scaled_triple_sum as exact;
    let n = s.len();
    let mut j = start;
    for i in (start + 1)..end {
        if a[(i, i)].abs() < a[(j, j)].abs() {
            j = i;
        }
    }
    let t = a[(j, j)];
    let blen = end - start;
    if blen == 1 {
        return Ok(t == 0.0);
    }
    let supported =
        |k: usize| blen == n || (start..end).any(|i| u[(i, k)] != 0.0 || v[(i, k)] != 0.0);
    let mut count = 0_usize;
    let (mut peak, mut gap, mut last) = (0.0_f64, 0.0_f64, 0_usize);
    if blen == n {
        (count, peak, gap, last) = (n, s[0], s[n - 2], n - 1);
    } else {
        for (k, &sk) in s.iter().enumerate() {
            if supported(k) {
                count += 1;
                peak = peak.max(sk);
                gap = s[last];
                last = k;
            }
        }
    }
    if count != blen {
        return Ok(t == 0.0);
    }

    let tol_b = 16.0 * (blen as f64) * f64::EPSILON;
    let noise = tol_b * peak;
    let uncertain = s[last] <= f64::EPSILON.sqrt() * peak;
    if uncertain && blen == 3 && gap < peak / 16.0 {
        let mut cols = [0_usize; 3];
        for (slot, k) in cols.iter_mut().zip((0..n).filter(|&k| supported(k))) {
            *slot = k;
        }
        let [first, mid, last_c] = cols;
        let blk = a.submatrix(start, start, 3, 3)?;
        let (d, b, c, tt, h, g) = (
            blk[(0, 0)],
            blk[(1, 0)],
            blk[(2, 0)],
            blk[(1, 1)],
            blk[(2, 1)],
            blk[(2, 2)],
        );
        let prod = |x, y| exact([[x, y, 1.0]]);
        let entries = [
            prod(tt, g)?,
            (0.0, 0),
            (0.0, 0),
            prod(-b, g)?,
            prod(d, g)?,
            (0.0, 0),
            exact([[b, h, 1.0], [-c, tt, 1.0]])?,
            prod(-d, h)?,
            prod(d, tt)?,
        ];
        if let Some(shift) = entries
            .iter()
            .filter_map(|&(m_v, e_v)| (m_v != 0.0).then_some(e_v))
            .max()
        {
            let adj = entries.map(|(m_v, e_v)| scale_by_pow2_exp(m_v, e_v - shift));
            let reduced = [mid, last_c].map(|p| {
                [mid, last_c].map(|q| {
                    let mut val = 0.0_f64;
                    for ii in 0..3 {
                        for jj in 0..3 {
                            let at = if transposed { 3 * jj + ii } else { 3 * ii + jj };
                            val += v[(start + ii, p)] * adj[at] * u[(start + jj, q)];
                        }
                    }
                    val
                })
            });
            let (length, _, _) = super::qr_iter::leading_pair(reduced);
            if length > 0.0 && length.is_finite() {
                let (det, de) = exact([[d, tt, g]])?;
                let m0 = s[first];
                let e0 = ilog2_floor_pos(m0);
                let mut second = scale_by_pow2_exp(length / scale_by_pow2_exp(m0, -e0), shift - e0);
                let mut small = scale_by_pow2_exp(det.abs() / length, de - shift);
                if second.is_finite() && second <= m0 {
                    let near_u = |x: f64| x <= f64::MIN_POSITIVE * (1.0 + 48.0 * f64::EPSILON);
                    if near_u(second) {
                        [small, second] = super::midpoint::pair(blk, [small, second], ws)?;
                        if second == 0.0 || (det != 0.0 && small == 0.0) {
                            return Err(Error::NumericalInstability {
                                detail: "a nonzero cofactor mode underflowed".to_owned(),
                            });
                        }
                    } else if det != 0.0 && near_u(small) {
                        let iso = second > 2.0 * f64::MIN_POSITIVE * (1.0 + 48.0 * f64::EPSILON);
                        let units =
                            super::midpoint::rounded(blk, j - start, small.to_bits(), iso, ws)?;
                        if units == 0 {
                            return Err(Error::NumericalInstability {
                                detail: "an isolated triangular singular value underflowed"
                                    .to_owned(),
                            });
                        }
                        small = f64::from_bits(units);
                    }
                    s[mid] = second;
                    s[last_c] = small;
                    return Ok(t == 0.0);
                }
            }
        } else {
            s[mid] = 0.0;
            s[last_c] = 0.0;
            return Ok(true);
        }
    }

    if blen == 3
        && t != 0.0
        && gap <= f64::MIN_POSITIVE * (1.0 + tol_b)
        && let Some(mid) = (0..last).rev().find(|&i| supported(i))
    {
        let blk = a.submatrix(start, start, 3, 3)?;
        let [small, second] = super::midpoint::pair(blk, [s[last], gap], ws)?;
        if small == 0.0 {
            return Err(Error::NumericalInstability {
                detail: "a triangular singular value underflowed".to_owned(),
            });
        }
        s[mid] = second;
        s[last] = small;
        return Ok(false);
    }

    if t == 0.0 {
        s[last] = 0.0;
        return Ok(true);
    }
    if gap <= noise || !uncertain {
        return Ok(false);
    }
    let coeff = u[(j, last)] * v[(j, last)];
    let projected = t.abs() <= f64::EPSILON * gap && coeff.abs() >= 1.0 / 16.0;
    let mut sigma = if projected {
        (t * coeff).abs()
    } else {
        let (mut m_acc, mut e_acc) = (1.0_f64, 0_i64);
        for ii in start..end {
            let x = a[(ii, ii)].abs();
            let r = ilog2_floor_pos(x);
            m_acc *= scale_by_pow2_exp(x, -r);
            e_acc += i64::from(r);
            let p = ilog2_floor_pos(m_acc);
            m_acc = scale_by_pow2_exp(m_acc, -p);
            e_acc += i64::from(p);
        }
        for (kk, &sk) in s.iter().enumerate().take(last) {
            if supported(kk) {
                let r = ilog2_floor_pos(sk);
                m_acc /= scale_by_pow2_exp(sk, -r);
                e_acc -= i64::from(r);
                let p = ilog2_floor_pos(m_acc);
                m_acc = scale_by_pow2_exp(m_acc, -p);
                e_acc += i64::from(p);
            }
        }
        super::scale_by_pow2_i64(m_acc, e_acc)
    };
    let uncertainty = noise / gap;
    if (s[last] - sigma).abs() <= uncertainty * sigma {
        sigma = s[last];
    }
    if sigma <= (1.0 + uncertainty) * f64::MIN_POSITIVE {
        let blk = a.submatrix(start, start, blen, blen)?;
        let iso = gap > noise + 2.0 * f64::MIN_POSITIVE;
        let units = super::midpoint::rounded(blk, j - start, sigma.to_bits(), iso, ws)?;
        if units == 0 {
            return Err(Error::NumericalInstability {
                detail: "an isolated triangular singular value underflowed".to_owned(),
            });
        }
        sigma = f64::from_bits(units);
    }
    if !sigma.is_finite() || sigma > gap {
        return Err(Error::NumericalInstability {
            detail: "inconsistent isolated triangular singular value".to_owned(),
        });
    }
    s[last] = sigma;
    Ok(false)
}

/// Sufficient 64-byte aligned [`Workspace`] byte capacity for [`svd_values_only_into`] on an
/// `nrows x ncols` matrix under execution policy `par`.
#[allow(
    dead_code,
    reason = "Wave 3a pub(crate) values-only sizing entry point wrapped publicly in Wave 3b."
)]
pub(crate) fn svd_values_only_workspace_bytes<'exec>(
    nrows: usize,
    ncols: usize,
    par: impl Into<Execution<'exec>>,
) -> Result<usize> {
    if nrows == 0 || ncols == 0 {
        return Ok(0);
    }
    let m = nrows.max(ncols);
    let n = nrows.min(ncols);
    if n == 1 && m == 1 {
        return Ok(0);
    }
    par.into().run(|par| {
        let work_bytes =
            Workspace::bytes_for::<f64>(m.checked_mul(n).ok_or_else(svd_alloc_overflow)?)?;
        let s_bytes = Workspace::bytes_for::<f64>(n)?;
        let e_bytes = Workspace::bytes_for::<f64>(n)?;

        let qr_pre = should_qr_prereduce(m, n);
        let (act_m, inner_par, r_bytes, qr_frame) = if qr_pre {
            let inner = match par {
                Par::Seq | Par::Threads(0 | 1) => Par::Seq,
                Par::Auto => auto_factor_par(n, n),
                Par::Threads(t) => Par::Threads(t),
            };
            (
                n,
                inner,
                Workspace::bytes_for::<f64>(n.checked_mul(n).ok_or_else(svd_alloc_overflow)?)?,
                qr_prereduce_frame_bytes(m, n, par)?,
            )
        } else {
            (m, par, 0, 0)
        };

        let reduce_1stage = bidiag_1stage_values_frame_bytes(act_m, n, inner_par)?;
        let reduce_2stage = if n >= SVD_SBR_VALUES_THRESHOLD {
            let b = values_only_band(n);
            let ab_bytes = Workspace::bytes_for::<f64>(
                (3 * b).checked_mul(n).ok_or_else(svd_alloc_overflow)?,
            )?;
            let ge2gb_bytes = ge2gb_frame_bytes(act_m, n, b, inner_par)?;
            ab_bytes
                .checked_add(ge2gb_bytes)
                .ok_or_else(svd_alloc_overflow)?
        } else {
            0
        };

        let rank_bytes = Workspace::bytes_for::<f64>(
            n.checked_mul(n)
                .and_then(|v| v.checked_add(n))
                .ok_or_else(svd_alloc_overflow)?,
        )?;
        let comp_bytes = if m == n && n > crate::qr_small::SHORT_ROWS {
            let b_idx = Workspace::bytes_for::<usize>(n)?;
            let b_starts = Workspace::bytes_for::<usize>(n + 1)?;
            b_idx.checked_add(b_starts).ok_or_else(svd_alloc_overflow)?
        } else {
            0
        };
        let midpoint_bytes = if m == n && n >= 128 {
            let b_i64 = Workspace::bytes_for::<i64>(
                n.checked_mul(2 * 138).ok_or_else(svd_alloc_overflow)?,
            )?;
            s_bytes.checked_add(b_i64).ok_or_else(svd_alloc_overflow)?
        } else if m == n {
            Workspace::bytes_for::<f64>(2 * n)?
        } else {
            0
        };

        let active_reduce = qr_frame
            .max(
                reduce_1stage
                    .checked_add(comp_bytes)
                    .ok_or_else(svd_alloc_overflow)?,
            )
            .max(
                reduce_2stage
                    .checked_add(comp_bytes)
                    .ok_or_else(svd_alloc_overflow)?,
            );
        let normal_path = work_bytes
            .checked_add(s_bytes)
            .and_then(|v| v.checked_add(e_bytes))
            .and_then(|v| v.checked_add(r_bytes))
            .and_then(|v| v.checked_add(active_reduce))
            .ok_or_else(svd_alloc_overflow)?;

        Ok(normal_path.max(rank_bytes).max(midpoint_bytes))
    })
}

/// Compute all $k = \min(m, n)$ singular values of `a` in non-increasing (descending) order into
/// `out_singular_values`, skipping singular-vector accumulation (`WY1`/`WY2`) while activating
/// 2-stage SBR (`ge2gb + gb2bd`) at $k \ge 256$ and performing strictly `0` heap allocations on a
/// warmed [`Workspace`].
///
/// Atomic fail-closed semantics: any error leaves `out_singular_values` completely untouched.
#[allow(
    dead_code,
    reason = "Wave 3a pub(crate) values-only solver entry point wrapped publicly in Wave 3b."
)]
pub(crate) fn svd_values_only_into<'exec>(
    a: MatRef<'_, f64>,
    out_singular_values: &mut [f64],
    par: impl Into<Execution<'exec>>,
    ws: &mut Workspace,
) -> Result<()> {
    let (m, n) = a.shape();
    if a.is_empty() {
        return Err(Error::InvalidInput {
            detail: format!("ThinSvd::singular_values_only: matrix must be non-empty, got {m}x{n}"),
        });
    }
    let k = m.min(n);
    if out_singular_values.len() != k {
        return Err(Error::DimensionMismatch {
            context: "ThinSvd::singular_values_only_into output length".to_owned(),
            expected: k,
            actual: out_singular_values.len(),
        });
    }
    par.into()
        .run(|par| compute_svd_values_only(a, out_singular_values, par, ws, None))
}

#[allow(
    dead_code,
    reason = "Wave 3a values-only path wrapped publicly in Wave 3b."
)]
pub(super) fn compute_svd_values_only(
    a: MatRef<'_, f64>,
    out_singular_values: &mut [f64],
    par: Par,
    ws: &mut Workspace,
    forced_sbr_band: Option<usize>,
) -> Result<()> {
    use crate::spectral::internal_error;
    use linearspan_blas::blas1::transpose_tile_col_to_row;

    let (orig_m, orig_n) = a.shape();
    let direct = orig_m.max(orig_n) <= crate::qr_small::SHORT_ROWS && forced_sbr_band.is_none();
    let ordinary = if direct {
        crate::qr_small::ordinary_design(a)?
    } else {
        validate_finite_mat_named("a", a)?;
        false
    };
    if orig_m == 1 && orig_n == 1 {
        out_singular_values[0] = a[(0, 0)].abs();
        return Ok(());
    }

    let rows = orig_m.max(orig_n);
    let cols = orig_m.min(orig_n);
    let base_needed = svd_values_only_workspace_bytes(orig_m, orig_n, par)?;
    let needed = match forced_sbr_band {
        Some(b) => {
            let b_work = Workspace::bytes_for::<f64>(rows * cols)?;
            let b_vec = Workspace::bytes_for::<f64>(cols)?;
            let b_r = Workspace::bytes_for::<f64>(cols * cols)?;
            let b_ab = Workspace::bytes_for::<f64>(3 * b * cols)?;
            let b_ge2gb = ge2gb_frame_bytes(rows, cols, b, par)?;
            let extra = b_work
                .checked_add(b_vec)
                .and_then(|v| v.checked_add(b_vec))
                .and_then(|v| v.checked_add(b_r))
                .and_then(|v| v.checked_add(b_ab))
                .and_then(|v| v.checked_add(b_ge2gb))
                .ok_or_else(svd_alloc_overflow)?;
            base_needed.max(extra)
        }
        None => base_needed,
    };
    ws.preallocate(needed)?;

    let tall = if orig_m >= orig_n { a } else { a.transpose() };
    let shift = if ordinary && a[(0, 0)] != 0.0 {
        Some(0)
    } else {
        let (smallest, largest) = crate::spectral::magnitude_bounds(tall);
        (largest != 0.0)
            .then(|| centered_spectrum_shift(ilog2_floor_pos(smallest), ilog2_floor_pos(largest)))
    };
    let Some(shift) = shift else {
        out_singular_values.fill(0.0);
        return Ok(());
    };

    if forced_sbr_band.is_none() && needs_triangular_values_refine(a) {
        return compute_graded_triangular_values_only(a, out_singular_values, ws);
    }

    if direct {
        let mut short_u = [0.0_f64; crate::qr_small::SHORT_ROWS * crate::qr_small::SHORT_ROWS];
        let mut short_v = [0.0_f64; crate::qr_small::SHORT_ROWS * crate::qr_small::SHORT_ROWS];
        let mut short_s = [0.0_f64; crate::qr_small::SHORT_ROWS];
        let mut short_e = [0.0_f64; crate::qr_small::SHORT_ROWS];
        let dual = transpose_lower_bidiagonal(tall);
        let src = if dual { tall.transpose() } else { tall };
        let mut u_mat = MatMut::from_col_major_slice_mut(&mut short_u[..rows * cols], rows, cols)?;
        let v_mat = MatMut::from_col_major_slice_mut(&mut short_v[..cols * cols], cols, cols)?;
        if shift == 0 {
            if src.is_row_major() {
                transpose_tile_col_to_row(src.transpose(), u_mat.reborrow_mut().transpose_mut())?;
            } else {
                u_mat.reborrow_mut().copy_from(src)?;
            }
        } else {
            for j in 0..cols {
                for i in 0..rows {
                    u_mat[(i, j)] = scale_by_pow2_exp(src[(i, j)], shift);
                }
            }
        }
        let ordinary =
            ordinary || (shift == 0 && crate::qr_small::ordinary_design(u_mat.as_ref())?);
        let s = &mut short_s[..cols];
        let e = &mut short_e[..cols - 1];
        let complete =
            super::bidiag::reduce_short(u_mat, v_mat, s, e, ordinary).map_err(internal_error)?;
        let rank = if complete {
            1
        } else {
            let r = bidiagonal_rank(s, e);
            let empty_u = MatMut::from_col_major_slice_mut(&mut [], 0, 0)?;
            let empty_vt = MatMut::from_col_major_slice_mut(&mut [], 0, 0)?;
            bidiag_svd_qr(s, e, empty_u, empty_vt, shift).map_err(internal_error)?;
            r
        };
        if rank != 0 && s[rank - 1] == 0.0 {
            crate::spectral_rank::check_unscaled_spectrum(a, false, s, ws)?;
        }
        out_singular_values.copy_from_slice(s);
        return Ok(());
    }

    let dual = transpose_lower_bidiagonal(tall);
    let src = if dual { tall.transpose() } else { tall };
    let qr_pre = should_qr_prereduce(rows, cols);
    let inner_par = if qr_pre {
        match par {
            Par::Seq | Par::Threads(0 | 1) => Par::Seq,
            Par::Auto => auto_factor_par(cols, cols),
            Par::Threads(t) => Par::Threads(t),
        }
    } else {
        par
    };

    let frame = ws.try_scope(needed)?;
    let (work_slice, f1) = frame.try_alloc::<f64>(rows * cols)?;
    let (s_buf, f2) = f1.try_alloc::<f64>(cols)?;
    let (e_buf, mut rest_f) = f2.try_alloc::<f64>(cols)?;

    {
        let mut target = MatMut::from_col_major_slice_mut(work_slice, rows, cols)?;
        if shift == 0 {
            if src.is_row_major() {
                transpose_tile_col_to_row(src.transpose(), target.reborrow_mut().transpose_mut())?;
            } else {
                target.copy_from(src)?;
            }
        } else {
            for j in 0..cols {
                for i in 0..rows {
                    target[(i, j)] = scale_by_pow2_exp(src[(i, j)], shift);
                }
            }
        }
    }

    let e = &mut e_buf[..cols - 1];
    let sbr_band = match forced_sbr_band {
        Some(b) => Some(b),
        None if cols >= SVD_SBR_VALUES_THRESHOLD => Some(values_only_band(cols)),
        None => None,
    };

    if qr_pre {
        let (r_slice, mut after_r) = rest_f.try_alloc::<f64>(cols * cols)?;
        {
            let qr_mat = MatMut::from_col_major_slice_mut(work_slice, rows, cols)?;
            let r_mat = MatMut::from_col_major_slice_mut(r_slice, cols, cols)?;
            qr_prereduce_values_only_with_frame(qr_mat, r_mat, par, after_r.reborrow())
                .map_err(internal_error)?;
        }
        let r_mat = MatMut::from_col_major_slice_mut(r_slice, cols, cols)?;
        if let Some(b) = sbr_band {
            let (ab, sbr_f) = after_r.reborrow().try_alloc::<f64>(3 * b * cols)?;
            ge2gb_with_frame(r_mat, ab, None, None, b, inner_par, sbr_f).map_err(internal_error)?;
            gb2bd_in_place(ab, cols, b, s_buf, e, None, inner_par).map_err(internal_error)?;
        } else {
            bidiag_1stage_values_with_frame(r_mat, s_buf, e, inner_par, after_r.reborrow())
                .map_err(internal_error)?;
        }
    } else {
        let work_mat = MatMut::from_col_major_slice_mut(work_slice, rows, cols)?;
        if let Some(b) = sbr_band {
            let (ab, sbr_f) = rest_f.reborrow().try_alloc::<f64>(3 * b * cols)?;
            ge2gb_with_frame(work_mat, ab, None, None, b, inner_par, sbr_f)
                .map_err(internal_error)?;
            gb2bd_in_place(ab, cols, b, s_buf, e, None, inner_par).map_err(internal_error)?;
        } else {
            bidiag_1stage_values_with_frame(work_mat, s_buf, e, inner_par, rest_f.reborrow())
                .map_err(internal_error)?;
        }
    }

    let rank = bidiagonal_rank(s_buf, e);
    let empty_u = MatMut::from_col_major_slice_mut(&mut [], 0, 0)?;
    let empty_vt = MatMut::from_col_major_slice_mut(&mut [], 0, 0)?;
    bidiag_svd_qr(s_buf, e, empty_u, empty_vt, shift).map_err(internal_error)?;

    if rank != 0 && s_buf[rank - 1] == 0.0 {
        let retained = s_buf.iter().filter(|&&v| v != 0.0).count();
        crate::spectral_rank::check_rank(
            a,
            false,
            retained,
            &mut work_slice[..cols * cols],
            e_buf,
        )?;
    }

    out_singular_values.copy_from_slice(s_buf);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{ThinSvd, ThinSvdBuffer};
    use linearspan_core::{Error, Mat, MatRef, Par, Workspace};

    fn compare(a: MatRef<'_, f64>, par: Par, out: &mut ThinSvdBuffer, ws: &mut Workspace) {
        let expected = ThinSvd::factor_thin_with_par(a, par).unwrap();
        let got = ThinSvd::factor_thin_into(a, par, out, ws).unwrap();
        assert_eq!((got.nrows(), got.ncols()), a.shape());
        for (x, y) in [(got.u(), expected.u()), (got.v(), expected.v())] {
            assert_eq!(x.shape(), y.shape());
            for j in 0..x.ncols() {
                for i in 0..x.nrows() {
                    assert_eq!(x[(i, j)].to_bits(), y[(i, j)].to_bits());
                }
            }
        }
        for (x, y) in got.singular_values().iter().zip(expected.singular_values()) {
            assert_eq!(x.to_bits(), y.to_bits());
        }
    }

    #[test]
    fn short_unit_column_guard_only_skips_unchanged_norms() {
        let mut values = [0.; crate::qr_small::SHORT_ROWS];
        for m in 1..=values.len() {
            let col = &mut values[..m];
            for i in -20..=20 {
                col.fill((1. + f64::from(i) * f64::EPSILON / 2.) / (m as f64).sqrt());
                if super::unit_column(col) {
                    assert!((linearspan_core::l2_norm(col) - 1.).abs() <= 4. * f64::EPSILON);
                }
            }
            col.fill(0.);
            col[m - 1] = 1.;
            assert!(super::unit_column(col));
            for x in [f64::INFINITY, f64::NAN, f64::MAX, f64::from_bits(1)] {
                col[m - 1] = x;
                assert!(!super::unit_column(col));
            }
        }
    }

    #[test]
    fn interleaved_triangles_preserve_rank_and_both_bases() {
        let mut out = ThinSvdBuffer::default();
        let mut ws = Workspace::new();
        let unit = f64::from_bits(1);
        for n in [4, 64, 65, 128] {
            let j = n / 2;
            let mut a = Mat::identity(n, n);
            a[(j, 0)] = 1.;
            a[(n - 1, j)] = 1.;
            a[(1, 1)] = 0.;
            for (pivot, corner, rounded) in [
                (0., 1., Some(0.)),
                (unit, -1., None),
                (unit, 1., Some(unit)),
                (1e-300, 1., Some(5e-301)),
            ] {
                a[(j, j)] = pivot;
                a[(n - 1, 0)] = corner;
                let row = a.to_row_major();
                for x in [a.as_ref(), row.as_ref(), a.as_ref().transpose()] {
                    let result = ThinSvd::factor_thin_into(x, Par::Seq, &mut out, &mut ws);
                    let Some(target) = rounded else {
                        assert!(matches!(result, Err(Error::NumericalInstability { .. })));
                        continue;
                    };
                    let f = result.unwrap();
                    let s = f.singular_values();
                    assert_eq!(s[n - 1], 0.);
                    assert!((s[n - 2] - target).abs() <= 1e-12 * target);
                    assert_eq!(f.rank(Some(0.)).unwrap(), n - 1 - usize::from(pivot == 0.));
                    for &(i, k) in &[(j, 0), (0, j), (n - 1, j), (j, n - 1), (1, 1)] {
                        let got = (0..n)
                            .map(|p| f.u()[(i, p)] * s[p] * f.v()[(k, p)])
                            .sum::<f64>();
                        assert!((got - x[(i, k)]).abs() < 1e-12);
                    }
                }
            }
        }
    }

    #[test]
    fn regrouped_lower_bidiagonal_preserves_the_dual_reduction() {
        // The inverse entry linking the two tiny pivots has magnitude
        // 2^-48/(1e-290)^2, forcing the last mode below half a subnormal.
        let mut a = Mat::identity(97, 97);
        a[(0, 0)] = 1e-290;
        a[(49, 49)] = 1e-290;
        a[(2, 0)] = 0.5;
        for i in 3..97 {
            a[(i, i - 1)] = 0.5;
        }
        for x in [a.as_ref(), a.as_ref().transpose()] {
            assert!(matches!(
                ThinSvd::factor_thin_with_par(x, Par::Seq),
                Err(Error::NumericalInstability { .. })
            ));
        }
    }

    #[test]
    fn short_range_check_keeps_zero_inputs_and_layout_independent_errors() {
        for scale in [
            0.,
            crate::pow2_f64(-201),
            crate::pow2_f64(-200),
            1.,
            crate::pow2_f64(200),
        ] {
            for zero_head in [false, true] {
                let mut a = Mat::from_fn_row_major(7, 11, |i, j| {
                    if zero_head && i == 0 && j == 0 {
                        -0.
                    } else if i == j {
                        -scale
                    } else {
                        0.
                    }
                });
                let mut out = ThinSvdBuffer::default();
                let mut ws = Workspace::new();
                let svd =
                    ThinSvd::factor_thin_into(a.as_ref(), Par::Seq, &mut out, &mut ws).unwrap();
                let rank = if scale == 0. {
                    0
                } else {
                    7 - usize::from(zero_head)
                };
                assert_eq!(svd.rank(Some(0.)).unwrap(), rank);
                assert!(svd.singular_values()[..rank].iter().all(|&x| x == scale));
                if rank == 0 {
                    for basis in [svd.u(), svd.v()] {
                        for j in 0..7 {
                            for i in 0..basis.nrows() {
                                assert_eq!(basis[(i, j)], f64::from(i == j));
                            }
                        }
                    }
                }
                a[(0, 4)] = f64::NAN;
                a[(6, 3)] = f64::NEG_INFINITY;
                let result = ThinSvd::factor_thin_into(a.as_ref(), Par::Seq, &mut out, &mut ws);
                assert!(matches!(
                    result,
                    Err(Error::NonFiniteInput { name, index: 27 }) if name == "a"
                ));
            }
        }
    }

    #[test]
    fn reusable_bases_survive_layout_rank_and_dispatch_changes() {
        let mut out = ThinSvdBuffer::default();
        let tail = crate::svd::bidiag::UNBLOCKED_COLS;
        for (m, n, par) in [
            (1, 1, Par::Seq),
            (8, 8, Par::Seq),
            (32, 32, Par::Threads(2)),
            (38, 61, Par::Auto),
            (64, 1, Par::Seq),
            (2, 64, Par::Seq),
            (64, 11, Par::Seq),
            (65, 11, Par::Seq),
            (tail + 3, tail, Par::Seq),
            (tail + 1, tail + 4, Par::Threads(2)),
            (tail - 1, tail + 2, Par::Seq),
            (204, 128, Par::Seq),
            (128, 205, Par::Threads(2)),
        ] {
            let mut ws = Workspace::new();
            let zero = Mat::zeros(m, n);
            compare(zero.as_ref(), par, &mut out, &mut ws);
            let capacity = ws.capacity_bytes();
            let padded = Mat::from_fn_row_major(m + 2, n + 3, |i, j| {
                (((i * 971 + j * 37 + i * j * 11) % 1009) as f64 - 504.0) / 509.
            });
            let a = padded.as_ref().submatrix(1, 1, m, n).unwrap();
            compare(a, par, &mut out, &mut ws);
            let split = Mat::from_fn(m, n, |i, j| if i == j && i % 3 != 0 { 1.0 } else { 0.0 });
            compare(split.as_ref(), par, &mut out, &mut ws);
            compare(a, par, &mut out, &mut ws);
            compare(zero.as_ref(), par, &mut out, &mut ws);
            assert_eq!(capacity, ws.capacity_bytes());
        }
    }

    #[cfg(feature = "rayon")]
    #[test]
    fn forked_children_reuse_dirty_workspace_and_preserve_both_bases() {
        let n = crate::svd::bidiag::PAR_GEMV_MIN + 5;
        let m = n + 3;
        let par = Par::Threads(3);
        let mut ws = Workspace::new();
        let mut out = ThinSvdBuffer::default();
        ThinSvd::factor_thin_into(Mat::zeros(m, n).as_ref(), par, &mut out, &mut ws).unwrap();
        let bytes = ws.capacity_bytes();
        let dense = Mat::from_fn_row_major(m, n, |i, j| {
            (((i * 971 + j * 37 + i * j * 11) % 1009) as f64 - 504.0) / 509.
        });
        let split = Mat::from_fn(m, n, |i, j| if i == j && i % 3 != 0 { -1.0 } else { 0.0 });
        for a in [&dense, &split, &dense] {
            ws.try_alloc::<f64>(bytes / 8).unwrap().0.fill(f64::NAN);
            let seq = ThinSvd::factor_thin_with_par(a.as_ref(), Par::Seq).unwrap();
            let threaded = ThinSvd::factor_thin_into(a.as_ref(), par, &mut out, &mut ws).unwrap();
            assert_eq!(ws.capacity_bytes(), bytes);
            for (x, y) in [
                (seq.singular_values(), threaded.singular_values()),
                (seq.u().as_storage_slice(), threaded.u().as_storage_slice()),
                (seq.v().as_storage_slice(), threaded.v().as_storage_slice()),
            ] {
                assert_eq!(x.len(), y.len());
                for (&lhs, &rhs) in x.iter().zip(y) {
                    assert_eq!(lhs.to_bits(), rhs.to_bits());
                }
            }
        }
    }

    #[test]
    fn finite_range_failure_does_not_mask_input_errors_or_poison_reuse() {
        // A minimum subnormal rules out scaling the whole matrix down.
        // Exercise short, square, panel and QR pre-reduction paths.
        let tiny = f64::from_bits(1);
        let mut out = ThinSvdBuffer::default();
        let mut ws = Workspace::new();
        for (m, n) in [(2, 2), (65, 65), (145, 145), (65, 34), (34, 65)] {
            let mut a = Mat::zeros(m, n);
            a[(0, 0)] = f64::MAX;
            a[(1, 1)] = tiny;
            // Overflow either the first column norm or the singular
            // value of a finite upper bidiagonal block.
            for pos in [(1, 0), (0, 1)] {
                a[pos] = f64::MAX;
                let par = Par::Threads(2);
                assert!(matches!(
                    ThinSvd::factor_thin_with_par(a.as_ref(), Par::Seq),
                    Err(Error::NumericalInstability { .. })
                ));
                assert!(matches!(
                    ThinSvd::factor_thin_into(a.as_ref(), par, &mut out, &mut ws),
                    Err(Error::NumericalInstability { .. })
                ));
                a[(1, 1)] = f64::INFINITY;
                let err =
                    ThinSvd::factor_thin_into(a.as_ref(), par, &mut out, &mut ws).unwrap_err();
                assert_eq!(
                    err,
                    Error::NonFiniteInput {
                        name: "a".to_owned(),
                        index: m + 1
                    }
                );
                a[(1, 1)] = tiny;
                a[pos] = 0.;
                let good = ThinSvd::factor_thin_into(a.as_ref(), par, &mut out, &mut ws).unwrap();
                assert_eq!(&good.singular_values()[..2], &[f64::MAX, tiny]);
            }
        }
    }

    #[test]
    fn mixed_scale_modes_round_once_and_only_true_loss_fails() {
        let mut out = ThinSvdBuffer::default();
        let mut ws = Workspace::new();
        // sqrt(3) rounds down. Its successor is just above the
        // half-subnormal boundary when the smaller diagonal is one
        // unit, or the 1.5-unit boundary when it is three.
        let ratio = 3_f64.sqrt();
        for n in [2, 65, 128] {
            let mut a = Mat::zeros(n, n);
            for (i, j) in [(0, 1), (1, 0)] {
                for scale in [1.0, 2_f64.powi(1021)] {
                    a[(i, i)] = -scale;
                    for (units, factor, result) in [
                        (1, ratio.next_up(), None),
                        (1, ratio, Some(1)),
                        (3, ratio, Some(2)),
                        (3, ratio.next_up(), Some(1)),
                        (0, ratio.next_up(), Some(0)),
                    ] {
                        a[(0, 1)] = -factor * scale;
                        a[(j, j)] = f64::from_bits(units);
                        let svd =
                            ThinSvd::factor_thin_into(a.as_ref(), Par::Seq, &mut out, &mut ws);
                        match result {
                            None => assert!(matches!(svd, Err(Error::NumericalInstability { .. }))),
                            Some(bits) => {
                                assert_eq!(svd.unwrap().singular_values()[1].to_bits(), bits)
                            }
                        }
                    }
                }
            }
        }
        // In scaled coordinates the smaller root is below the
        // minimum subnormal, but its original magnitude is normal.
        let mut a = Mat::zeros(2, 2);
        a[(0, 0)] = 2_f64.powi(200);
        a[(0, 1)] = 2_f64.powi(1000);
        a[(1, 1)] = 2_f64.powi(-100);
        let svd = ThinSvd::factor_thin_with_par(a.as_ref(), Par::Seq).unwrap();
        assert_eq!(svd.singular_values()[1], 2_f64.powi(-900));
    }

    #[test]
    fn last_binade_checks_both_sides_of_the_overflow_midpoint() {
        let scale = 2_f64.powi(1023);
        // With f = 2^1023, the adjacent binary64 ratios below and
        // above the overflow threshold straddle (MAX + 2^970)/f
        // after taking the larger root. A structural zero must give
        // the same overflow decision as a tiny nonzero second root.
        let ratio = 3_f64.sqrt();
        for h in [0.0, -f64::from_bits(1)] {
            for sign in [-1.0, 1.0] {
                let mut a = Mat::zeros(2, 2);
                a[(0, 0)] = -sign * scale;
                a[(0, 1)] = sign * ratio.next_down() * scale;
                a[(1, 1)] = h;
                let svd = ThinSvd::factor_thin_with_par(a.as_ref(), Par::Seq).unwrap();
                assert_eq!(svd.singular_values(), &[f64::MAX, h.abs()]);
                a[(0, 1)] = sign * ratio * scale;
                assert!(matches!(
                    ThinSvd::factor_thin_with_par(a.as_ref(), Par::Seq),
                    Err(Error::NumericalInstability { .. })
                ));
            }
        }
    }

    #[test]
    fn two_equal_minimum_normals_straddle_the_first_rounding_midpoint() {
        // The roots are sqrt(d²+(u/2)²) ± u/2. The common shift
        // above d is positive even though it is far smaller than u.
        let d = f64::MIN_POSITIVE;
        let u = f64::from_bits(1);
        let a = Mat::from_row_major_slice(&[d, u, 0., d], 2, 2).unwrap();
        let svd = ThinSvd::factor_thin_with_par(a.as_ref(), Par::Seq).unwrap();
        assert_eq!(svd.singular_values(), &[d.next_up(), d]);
    }

    #[test]
    fn merge_zeros_do_not_erase_representable_directions() {
        // Across a single tiny diagonal t, the inverse has a rank-one
        // term with norm approaching 4/(3t) by two geometric series.
        // The remaining diagonal blocks have norm at most 2.
        let mut a = Mat::identity(128, 128);
        for i in 0..127 {
            a[(i, i + 1)] = 0.5;
        }
        let mut out = ThinSvdBuffer::default();
        let mut ws = Workspace::new();
        for t in [1e-30, 1e-150, 1e-290] {
            a[(64, 64)] = t;
            let svd = ThinSvd::factor_thin_into(a.as_ref(), Par::Seq, &mut out, &mut ws).unwrap();
            assert!((svd.singular_values()[127] / t - 0.75).abs() < 1e-13);
            assert_eq!(svd.rank(Some(0.0)).unwrap(), 128);
            assert_eq!(svd.rank(None).unwrap(), 127);
            assert!(svd.condition_number().is_finite());
            let pinv = svd.pinv(Some(0.)).unwrap();
            assert!((pinv[(64, 64)] * t - 1.).abs() < 1e-13);
        }
        // The same direction still survives at the last subnormal.
        a[(64, 64)] = f64::from_bits(1);
        let svd = ThinSvd::factor_thin_into(a.as_ref(), Par::Seq, &mut out, &mut ws).unwrap();
        assert_eq!(svd.singular_values()[127].to_bits(), 1);
    }

    #[test]
    fn duplicate_roundoff_cannot_replace_a_small_independent_mode() {
        // A rank-one block can leave a positive rounding artifact.
        // An independent bidiagonal block has a genuine root near
        // 3t/4, strictly smaller than that possible artifact.
        for sign in [-1., 1.] {
            for transpose in [false, true] {
                let mut a = Mat::identity(128, 128);
                let (x, y) = if transpose { (2., sign) } else { (sign, 2.) };
                a[(0, 1)] = x;
                a[(1, 0)] = y;
                a[(1, 1)] = 2. * sign;
                for i in 2..127 {
                    a[(i, i + 1)] = 0.5;
                }
                let t = 1e-150;
                a[(64, 64)] = t;
                let svd = ThinSvd::factor_thin_with_par(a.as_ref(), Par::Seq).unwrap();
                assert_eq!(svd.rank(None).unwrap(), 126);
                assert!(
                    svd.singular_values()
                        .iter()
                        .any(|&v| (v / t - 0.75).abs() < 1e-13)
                );
            }
        }
    }

    #[test]
    fn lower_bidiagonals_use_the_dual_bases_in_both_layouts() {
        let mut out = ThinSvdBuffer::default();
        let mut ws = Workspace::new();
        for n in [2, 64, 65, 128, 145] {
            let mut a = Mat::identity(n, n);
            assert!(!super::transpose_lower_bidiagonal(a.as_ref()));
            for j in 1..n {
                a[(j, j - 1)] = -0.5;
            }
            a[(n / 2, n / 2)] = 1e-150;
            assert!(super::transpose_lower_bidiagonal(a.as_ref()));
            a[(0, n - 1)] = f64::from_bits(1);
            assert!(!super::transpose_lower_bidiagonal(a.as_ref()));
            a[(0, n - 1)] = -0.;
            if n > 2 {
                a[(n - 1, 0)] = f64::from_bits(1);
                assert!(!super::transpose_lower_bidiagonal(a.as_ref()));
                a[(n - 1, 0)] = 0.;
            }
            let dual = ThinSvd::factor_thin_with_par(a.as_ref().transpose(), Par::Seq).unwrap();
            let row_major = a.as_ref().transpose().to_owned_mat();
            for input in [a.as_ref(), row_major.as_ref().transpose()] {
                let svd = ThinSvd::factor_thin_into(input, Par::Seq, &mut out, &mut ws).unwrap();
                assert_eq!(svd.singular_values(), dual.singular_values());
                assert_eq!(svd.u().as_storage_slice(), dual.v().as_storage_slice());
                assert_eq!(svd.v().as_storage_slice(), dual.u().as_storage_slice());
                assert!(svd.singular_values()[n - 1] > 0.0);
            }
        }
    }

    #[test]
    fn a_second_subdiagonal_keeps_a_tiny_last_column_in_place() {
        let t = 1e-290;
        let mut a = Mat::identity(8, 8);
        for i in 1..8 {
            a[(i, i - 1)] = 0.25;
            if i >= 2 {
                a[(i, i - 2)] = 0.5;
            }
        }
        a[(7, 7)] = t;
        // The last inverse row is q/t. The other seven rows are
        // bounded independently of t.
        let mut q = [0.0_f64; 9];
        q[7] = 1.;
        for i in (0..7).rev() {
            q[i] = -0.25 * q[i + 1] - 0.5 * q[i + 2];
        }
        let svd = ThinSvd::factor_thin_with_par(a.as_ref(), Par::Seq).unwrap();
        let ratio = svd.singular_values()[7] / t;
        assert!((ratio * linearspan_core::l2_norm(&q) - 1.).abs() < 1e-13);
    }

    #[test]
    fn coupled_blocks_detect_modes_lost_during_qr_or_merging() {
        // x = (2,-1,1,-1,...) gives ||A x|| = |last| with ||x||>2.
        // Every diagonal is nonzero exactly when last is nonzero.
        for n in [3, 65, 128] {
            let mut a = Mat::from_fn(n, n, |i, j| f64::from(i == j || i + 1 == j));
            a[(0, 0)] = 2_f64.powi(1020);
            a[(0, 1)] = 2_f64.powi(1021);
            a[(n - 1, n - 1)] = f64::from_bits(1);
            assert!(matches!(
                ThinSvd::factor_thin_with_par(a.as_ref(), Par::Seq),
                Err(Error::NumericalInstability { .. })
            ));
            a[(n - 1, n - 1)] = 0.;
            let svd = ThinSvd::factor_thin_with_par(a.as_ref(), Par::Seq).unwrap();
            assert_eq!(svd.singular_values()[n - 1], 0.);
        }
    }

    #[test]
    fn retry_after_invalid_input_overflow_and_unrepresentable_mode() {
        let mut out = ThinSvdBuffer::new();
        let mut ws = Workspace::new();
        let valid = Mat::identity(2, 3);
        for values in [
            [f64::NAN; 6],
            [f64::MAX; 6],
            [2.0, 1.0, 0.0, 1.0, 1.0, 0.0].map(|x| x * f64::from_bits(1)),
        ] {
            let a = Mat::from_row_major_slice(&values, 2, 3).unwrap();
            let err =
                ThinSvd::factor_thin_into(a.as_ref(), Par::Seq, &mut out, &mut ws).unwrap_err();
            if values[0].is_nan() {
                assert!(matches!(err, Error::NonFiniteInput { .. }));
            } else {
                assert!(matches!(err, Error::NumericalInstability { .. }));
            }
            compare(valid.as_ref(), Par::Seq, &mut out, &mut ws);
        }
    }
}
