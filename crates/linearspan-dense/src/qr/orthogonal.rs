//! Compact-WY orthogonal factor extraction (`q_cols`, `q_cols_into`) and left orthogonal
//! actions (`apply_q_left[_into]`, `apply_q_transpose_left[_into]`) for [`ColPivQr`].

use core::ops::Range;

use linearspan_blas::{
    apply_block_householder_left_in_place, apply_block_householder_transpose_left_in_place,
    block_householder_workspace_bytes,
};
use linearspan_core::{
    Error, Mat, MatMut, MatRef, Par, Result, Workspace, auto_gemm_par, validate_finite_mat_named,
};

use super::unpivoted::{
    APPLY_STACK_ROWS, column_pow2_shift, copy_input, in_fast_apply_window, within_fast_apply_window,
};
use super::{ColPivQr, QR_NB, apply_householder_to_slice};
use crate::{ilog2_floor_pos, scale_by_pow2_exp};

#[inline]
fn colpiv_wy_width(m: usize, p: usize) -> usize {
    let k = m.min(p);
    if k == 0 {
        return 0;
    }
    let cap = if m >= 4_096 && k <= QR_NB {
        8
    } else if k <= 6 * QR_NB {
        QR_NB / 2
    } else {
        QR_NB
    };
    cap.min(k)
}

#[inline]
fn validate_colpiv_q_range(nrows: usize, range: &Range<usize>) -> Result<()> {
    if range.start > range.end {
        return Err(Error::InvalidInput {
            detail: format!(
                "ColPivQr column range start ({}) exceeds end ({})",
                range.start, range.end
            ),
        });
    }
    if range.end > nrows {
        return Err(Error::InvalidInput {
            detail: format!(
                "ColPivQr column range {}..{} exceeds orthogonal factor order {nrows}",
                range.start, range.end
            ),
        });
    }
    Ok(())
}

/// Build `t_out` (`nb x k`, `nb <= QR_NB`) directly from column-major `qr` without borrowing a
/// second [`Workspace`] (used when `t_factors` is not yet cached inside zero-allocation `*_into`
/// methods).
fn populate_compact_wy_col_major_in_place(
    qr: MatRef<'_, f64>,
    taus: &[f64],
    mut t_out: MatMut<'_, f64>,
) -> Result<()> {
    let m = qr.nrows();
    let k = taus.len();
    let nb = t_out.nrows();
    let (v_flat, v_cs) = qr
        .try_strided_col_major()
        .ok_or_else(|| Error::InvalidInput {
            detail: "internal ColPivQr factor is not column-major".to_owned(),
        })?;
    let mut z_stack = [0.0_f64; QR_NB];

    let mut b0 = 0_usize;
    while b0 < k {
        let kb = (k - b0).min(nb);
        let mut t_blk = t_out.reborrow_mut().submatrix_mut(0, b0, kb, kb)?;
        let v_blk = qr.submatrix(b0, b0, m - b0, kb)?;
        let sub_m = m - b0;
        for (j, &tau_j) in taus[b0..b0 + kb].iter().enumerate() {
            for i in (j + 1)..kb {
                t_blk[(i, j)] = 0.0;
            }
            t_blk[(j, j)] = tau_j;
            if j == 0 {
                continue;
            }
            if tau_j == 0.0 {
                for r in 0..j {
                    t_blk[(r, j)] = 0.0;
                }
                continue;
            }
            let z = &mut z_stack[..j];
            for (r, zr) in z.iter_mut().enumerate() {
                *zr = -tau_j * v_flat[(b0 + r) * v_cs + b0 + j];
            }
            let tail_len = sub_m - j - 1;
            if tail_len > 0 {
                let v_bot_left = v_blk.submatrix(j + 1, 0, tail_len, j)?;
                let v_tail = &v_flat[(b0 + j) * v_cs + b0 + j + 1..(b0 + j) * v_cs + m];
                linearspan_blas::blas2::gemv_panel_into(
                    1.0,
                    z,
                    -tau_j,
                    v_bot_left.transpose(),
                    v_tail,
                )?;
            }
            linearspan_blas::blas1::with_fma(
                #[inline(always)]
                || {
                    for r in 0..j {
                        let mut sum = 0.0_f64;
                        for (c, &zc) in z.iter().enumerate().skip(r) {
                            sum = t_blk[(r, c)].mul_add(zc, sum);
                        }
                        t_blk[(r, j)] = sum;
                    }
                },
            );
        }
        b0 += kb;
    }
    Ok(())
}

impl ColPivQr {
    /// Return the 64-byte aligned [`Workspace`] byte budget sufficient for [`Self::q_cols_into`]
    /// on any column range of width up to `ncols`, as well as [`Self::apply_q_left_into`] and
    /// [`Self::apply_q_transpose_left_into`] on any right-hand side with up to `ncols` columns.
    ///
    /// When `ws` is pre-allocated to this capacity, all three `*_into` methods perform strictly
    /// `0` heap allocations even on their first call before compact-WY blocks have been cached.
    ///
    /// # Errors
    ///
    /// Returns [`Error::AllocationFailed`] if the required scratch byte count overflows
    /// addressable allocation limits.
    pub fn q_cols_workspace_bytes(&self, ncols: usize) -> Result<usize> {
        let k = self.taus.len();
        let nb = match self.t_factors.get() {
            Some(t) => t.nrows(),
            None => colpiv_wy_width(self.nrows, self.ncols),
        };
        if ncols == 0 || nb == 0 || k == 0 {
            return Ok(0);
        }
        let mut max_bytes = 0_usize;
        for b0 in (0..k).step_by(nb) {
            let kb = (k - b0).min(nb);
            let bytes = block_householder_workspace_bytes(self.nrows - b0, kb, ncols, Par::Seq)?;
            max_bytes = max_bytes.max(bytes);
        }
        // Reserve room for temporary compact-WY `T` (`nb x k`) when single-panel factors have not
        // yet cached `OnceLock<Mat<f64>>`, keeping first-call `*_into` strictly zero-alloc.
        let uncached_t_bytes = if self.t_factors.get().is_none() {
            Workspace::bytes_for::<f64>(nb.checked_mul(k).ok_or(Error::AllocationFailed {
                bytes: usize::MAX,
                align: 64,
            })?)?
        } else {
            0
        };
        let block_total =
            max_bytes
                .checked_add(uncached_t_bytes)
                .ok_or(Error::AllocationFailed {
                    bytes: usize::MAX,
                    align: 64,
                })?;

        let mut total = block_total;
        if self.nrows > APPLY_STACK_ROWS {
            total = total.max(Workspace::bytes_for::<f64>(self.nrows)?);
        }
        Ok(total)
    }

    /// Extract columns `range` (`start..end`) of the $m \times m$ orthogonal factor $Q$ into a
    /// newly allocated `m x range.len()` matrix without materializing the full $m \times m$ matrix.
    ///
    /// - For un-equilibrated factorizations ([`Self::factor`]), $Q$ satisfies
    ///   $A \Pi = Q_{:, 0..k} R$ where $k = \min(m, p)$, $\Pi$ is [`Self::pivot_order`], and $R$
    ///   is [`Self::r_factor`].
    /// - For column-equilibrated factorizations ([`Self::factor_equilibrated`]), $Q$ satisfies
    ///   $(A D^{-1}) \Pi = Q_{:, 0..k} \tilde{R}$ where $D = \operatorname{diag}(2^{c_j})$ is
    ///   given by [`Self::col_scale_exponents`].
    /// - Common slices include `0..self.rank()` for an orthonormal basis of the numerical column
    ///   space, `0..m.min(p)` for thin $Q$, and `self.rank()..m` for the numerical left nullspace.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidInput`] if `range.start > range.end` or `range.end > self.nrows()`,
    /// or [`Error::AllocationFailed`] if memory allocation fails.
    pub fn q_cols(&self, range: Range<usize>) -> Result<Mat<f64>> {
        validate_colpiv_q_range(self.nrows, &range)?;
        let width = range.end - range.start;
        let mut out = Mat::<f64>::try_zeros(self.nrows, width)?;
        if width == 0 {
            return Ok(out);
        }
        let mut ws = Workspace::new();
        let t = self.wy(&mut ws)?;
        let par = auto_gemm_par(self.nrows, width, t.ncols());
        self.q_cols_with_t(t.as_ref(), range, out.as_mut(), par, &mut ws)?;
        Ok(out)
    }

    /// Extract columns `range` (`start..end`) of the $m \times m$ orthogonal factor $Q$ into `out`
    /// (`m x range.len()`), performing strictly `0` heap allocations when `ws` holds at least
    /// [`Self::q_cols_workspace_bytes`]`(range.len())` bytes (or after warm-up).
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidInput`] if `range.start > range.end` or `range.end > self.nrows()`,
    /// [`Error::DimensionMismatch`] if `out.nrows() != self.nrows()` or
    /// `out.ncols() != range.len()`, or [`Error::AllocationFailed`] if workspace growth fails.
    /// Validation errors leave `out` unmodified.
    pub fn q_cols_into(
        &self,
        range: Range<usize>,
        mut out: MatMut<'_, f64>,
        ws: &mut Workspace,
    ) -> Result<()> {
        validate_colpiv_q_range(self.nrows, &range)?;
        let width = range.end - range.start;
        if out.nrows() != self.nrows {
            return Err(Error::DimensionMismatch {
                context: "ColPivQr::q_cols_into out rows".to_owned(),
                expected: self.nrows,
                actual: out.nrows(),
            });
        }
        if out.ncols() != width {
            return Err(Error::DimensionMismatch {
                context: "ColPivQr::q_cols_into out cols".to_owned(),
                expected: width,
                actual: out.ncols(),
            });
        }
        if width == 0 {
            return Ok(());
        }
        if let Some(t) = self.t_factors.get() {
            return self.q_cols_with_t(t.as_ref(), range, out.reborrow_mut(), Par::Seq, ws);
        }

        // Single-panel uncached `T`: stage `T` inside a temporary slice or directly apply blocks
        // via a sub-workspace / frame without heap allocation when `ws` was pre-sized.
        let k = self.taus.len();
        let nb = colpiv_wy_width(self.nrows, self.ncols);
        if nb == 0 || k == 0 {
            out.fill(0.0);
            for c in 0..width {
                out[(range.start + c, c)] = 1.0;
            }
            return Ok(());
        }
        let mut t_stack = [0.0_f64; QR_NB * QR_NB];
        if nb * k <= t_stack.len() {
            let mut t_mat = MatMut::from_col_major_slice_mut(&mut t_stack[..nb * k], nb, k)?;
            populate_compact_wy_col_major_in_place(
                self.qr.as_ref(),
                &self.taus,
                t_mat.reborrow_mut(),
            )?;
            return self.q_cols_with_t(t_mat.as_ref(), range, out, Par::Seq, ws);
        }
        let t = self.wy(ws)?;
        self.q_cols_with_t(t.as_ref(), range, out, Par::Seq, ws)
    }

    fn q_cols_with_t(
        &self,
        t_factors: MatRef<'_, f64>,
        range: Range<usize>,
        mut out: MatMut<'_, f64>,
        par: Par,
        ws: &mut Workspace,
    ) -> Result<()> {
        let width = range.end - range.start;
        out.fill(0.0);
        for c in 0..width {
            out[(range.start + c, c)] = 1.0;
        }
        let nb = t_factors.nrows();
        let k = t_factors.ncols();
        if nb == 0 || k == 0 {
            return Ok(());
        }
        let m = self.nrows;
        let num_blocks = k.div_ceil(nb);
        for blk_idx in (0..num_blocks).rev() {
            let b0 = blk_idx * nb;
            if range.end <= b0 {
                continue;
            }
            let kb_full = (k - b0).min(nb);
            let kb = kb_full.min(range.end - b0);
            let col_off = b0.saturating_sub(range.start);
            let active_cols = width - col_off;
            let v_blk = self.qr.as_ref().submatrix(b0, b0, m - b0, kb)?;
            let t_blk = t_factors.submatrix(0, b0, kb, kb)?;
            let out_sub = out
                .reborrow_mut()
                .submatrix_mut(b0, col_off, m - b0, active_cols)?;
            apply_block_householder_left_in_place(v_blk, t_blk, out_sub, par, ws)?;
        }
        Ok(())
    }

    /// Multiply `rhs` ($m \times \text{nrhs}$) on the left by the $m \times m$ orthogonal factor
    /// $Q$, returning a newly allocated $m \times \text{nrhs}$ matrix $Q \cdot \text{rhs}$
    /// (LAPACK `dormqr` left no-transpose).
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`] if `rhs.nrows() != self.nrows()`,
    /// [`Error::NonFiniteInput`] if `rhs` contains `NaN` or infinite values,
    /// [`Error::NumericalInstability`] if an extreme-scale result overflows finite `f64` or a
    /// nonzero column underflows to zero, or [`Error::AllocationFailed`] if allocation fails.
    pub fn apply_q_left(&self, rhs: MatRef<'_, f64>) -> Result<Mat<f64>> {
        if rhs.nrows() != self.nrows {
            return Err(Error::DimensionMismatch {
                context: "ColPivQr::apply_q_left rhs rows".to_owned(),
                expected: self.nrows,
                actual: rhs.nrows(),
            });
        }
        if rhs.is_empty() {
            return Mat::<f64>::try_zeros(self.nrows, rhs.ncols());
        }
        let fast = within_fast_apply_window(rhs);
        if !fast {
            validate_finite_mat_named("rhs", rhs)?;
        }
        let mut out = Mat::<f64>::try_zeros(self.nrows, rhs.ncols())?;
        let mut ws = Workspace::new();
        if self.taus.len() <= QR_NB {
            let _ = self.wy(&mut ws)?;
        }
        let par = auto_gemm_par(self.nrows, rhs.ncols(), self.taus.len());
        self.apply_q_into_checked(rhs, out.as_mut(), false, fast, par, &mut ws)?;
        Ok(out)
    }

    /// Multiply `rhs` ($m \times \text{nrhs}$) on the left by $Q$ into `out` (`out <- Q * rhs`,
    /// LAPACK `dormqr` left no-transpose), performing strictly `0` heap allocations when `ws`
    /// holds at least [`Self::q_cols_workspace_bytes`]`(rhs.ncols())` bytes.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`] if `rhs.nrows() != self.nrows()` or
    /// `out.shape() != rhs.shape()`, [`Error::NonFiniteInput`] if `rhs` contains `NaN` or
    /// infinite values, [`Error::NumericalInstability`] if an extreme-scale result overflows
    /// finite `f64` or a nonzero column underflows to zero, or [`Error::AllocationFailed`] if
    /// workspace growth fails. All errors leave `out` unmodified.
    pub fn apply_q_left_into(
        &self,
        rhs: MatRef<'_, f64>,
        out: MatMut<'_, f64>,
        ws: &mut Workspace,
    ) -> Result<()> {
        self.validate_apply_shapes("ColPivQr::apply_q_left_into", rhs, out.as_ref())?;
        if rhs.is_empty() {
            return Ok(());
        }
        let fast = within_fast_apply_window(rhs);
        if !fast {
            validate_finite_mat_named("rhs", rhs)?;
        }
        self.apply_q_into_checked(rhs, out, false, fast, Par::Seq, ws)
    }

    /// Multiply `rhs` ($m \times \text{nrhs}$) on the left by $Q^\top$, returning a newly
    /// allocated $m \times \text{nrhs}$ matrix $Q^\top \cdot \text{rhs}$ (LAPACK `dormqr` left
    /// transpose).
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`] if `rhs.nrows() != self.nrows()`,
    /// [`Error::NonFiniteInput`] if `rhs` contains `NaN` or infinite values,
    /// [`Error::NumericalInstability`] if an extreme-scale result overflows finite `f64` or a
    /// nonzero column underflows to zero, or [`Error::AllocationFailed`] if allocation fails.
    pub fn apply_q_transpose_left(&self, rhs: MatRef<'_, f64>) -> Result<Mat<f64>> {
        if rhs.nrows() != self.nrows {
            return Err(Error::DimensionMismatch {
                context: "ColPivQr::apply_q_transpose_left rhs rows".to_owned(),
                expected: self.nrows,
                actual: rhs.nrows(),
            });
        }
        if rhs.is_empty() {
            return Mat::<f64>::try_zeros(self.nrows, rhs.ncols());
        }
        let fast = within_fast_apply_window(rhs);
        if !fast {
            validate_finite_mat_named("rhs", rhs)?;
        }
        let mut out = Mat::<f64>::try_zeros(self.nrows, rhs.ncols())?;
        let mut ws = Workspace::new();
        if self.taus.len() <= QR_NB {
            let _ = self.wy(&mut ws)?;
        }
        let par = auto_gemm_par(self.nrows, rhs.ncols(), self.taus.len());
        self.apply_q_into_checked(rhs, out.as_mut(), true, fast, par, &mut ws)?;
        Ok(out)
    }

    /// Multiply `rhs` ($m \times \text{nrhs}$) on the left by $Q^\top$ into `out`
    /// (`out <- Q^T * rhs`, LAPACK `dormqr` left transpose), performing strictly `0` heap
    /// allocations when `ws` holds at least [`Self::q_cols_workspace_bytes`]`(rhs.ncols())` bytes.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`] if `rhs.nrows() != self.nrows()` or
    /// `out.shape() != rhs.shape()`, [`Error::NonFiniteInput`] if `rhs` contains `NaN` or
    /// infinite values, [`Error::NumericalInstability`] if an extreme-scale result overflows
    /// finite `f64` or a nonzero column underflows to zero, or [`Error::AllocationFailed`] if
    /// workspace growth fails. All errors leave `out` unmodified.
    pub fn apply_q_transpose_left_into(
        &self,
        rhs: MatRef<'_, f64>,
        out: MatMut<'_, f64>,
        ws: &mut Workspace,
    ) -> Result<()> {
        self.validate_apply_shapes("ColPivQr::apply_q_transpose_left_into", rhs, out.as_ref())?;
        if rhs.is_empty() {
            return Ok(());
        }
        let fast = within_fast_apply_window(rhs);
        if !fast {
            validate_finite_mat_named("rhs", rhs)?;
        }
        self.apply_q_into_checked(rhs, out, true, fast, Par::Seq, ws)
    }

    fn validate_apply_shapes(
        &self,
        ctx: &str,
        rhs: MatRef<'_, f64>,
        out: MatRef<'_, f64>,
    ) -> Result<()> {
        if rhs.nrows() != self.nrows {
            return Err(Error::DimensionMismatch {
                context: format!("{ctx} rhs rows"),
                expected: self.nrows,
                actual: rhs.nrows(),
            });
        }
        if out.nrows() != self.nrows {
            return Err(Error::DimensionMismatch {
                context: format!("{ctx} out rows"),
                expected: self.nrows,
                actual: out.nrows(),
            });
        }
        if out.ncols() != rhs.ncols() {
            return Err(Error::DimensionMismatch {
                context: format!("{ctx} out cols"),
                expected: rhs.ncols(),
                actual: out.ncols(),
            });
        }
        Ok(())
    }

    fn apply_q_into_checked(
        &self,
        rhs: MatRef<'_, f64>,
        mut out: MatMut<'_, f64>,
        transpose: bool,
        fast_window: bool,
        par: Par,
        ws: &mut Workspace,
    ) -> Result<()> {
        let k = self.taus.len();
        if k == 0 || self.taus.iter().all(|&t| t == 0.0) {
            return copy_input(rhs, out);
        }

        if fast_window {
            copy_input(rhs, out.reborrow_mut())?;
            return self.apply_wy_blocks_to_mat(out, transpose, par, ws);
        }

        // Near-boundary scale fallback: preflight all extreme-scale columns before writing `out`
        // so `out` remains completely unmodified if any column overflows or underflows to zero.
        let m = self.nrows;
        let nrhs = rhs.ncols();
        let mut stack_buf = [0.0_f64; APPLY_STACK_ROWS];
        let stage: &mut [f64] = if m <= APPLY_STACK_ROWS {
            &mut stack_buf[..m]
        } else {
            ws.try_alloc::<f64>(m)?.0
        };

        if nrhs == 1 {
            if self.eval_scaled_col(rhs, 0, transpose, stage)? {
                for (i, &val) in stage.iter().enumerate() {
                    out[(i, 0)] = val;
                }
            } else {
                out.fill(0.0);
            }
            return Ok(());
        }

        for c in 0..nrhs {
            let col_fast = (0..m).all(|i| in_fast_apply_window(&rhs[(i, c)]));
            if !col_fast {
                self.eval_scaled_col(rhs, c, transpose, stage)?;
            }
        }
        for c in 0..nrhs {
            if self.eval_scaled_col(rhs, c, transpose, stage)? {
                for (i, &val) in stage.iter().enumerate() {
                    out[(i, c)] = val;
                }
            } else {
                for i in 0..m {
                    out[(i, c)] = 0.0;
                }
            }
        }
        Ok(())
    }

    fn apply_wy_blocks_to_mat(
        &self,
        mut c: MatMut<'_, f64>,
        transpose: bool,
        par: Par,
        ws: &mut Workspace,
    ) -> Result<()> {
        if let Some(t) = self.t_factors.get() {
            return self.apply_with_t(t.as_ref(), c, transpose, par, ws);
        }
        let k = self.taus.len();
        let nb = colpiv_wy_width(self.nrows, self.ncols);
        let mut t_stack = [0.0_f64; QR_NB * QR_NB];
        if nb * k <= t_stack.len() {
            let mut t_mat = MatMut::from_col_major_slice_mut(&mut t_stack[..nb * k], nb, k)?;
            populate_compact_wy_col_major_in_place(
                self.qr.as_ref(),
                &self.taus,
                t_mat.reborrow_mut(),
            )?;
            return self.apply_with_t(t_mat.as_ref(), c.reborrow_mut(), transpose, par, ws);
        }
        let t = self.wy(ws)?;
        self.apply_with_t(t.as_ref(), c, transpose, par, ws)
    }

    fn apply_with_t(
        &self,
        t_factors: MatRef<'_, f64>,
        mut c: MatMut<'_, f64>,
        transpose: bool,
        par: Par,
        ws: &mut Workspace,
    ) -> Result<()> {
        let m = self.nrows;
        let nb = t_factors.nrows();
        let k = t_factors.ncols();
        if nb == 0 || k == 0 {
            return Ok(());
        }
        let num_blocks = k.div_ceil(nb);
        if transpose {
            for blk_idx in 0..num_blocks {
                let b0 = blk_idx * nb;
                let kb = (k - b0).min(nb);
                let v_blk = self.qr.as_ref().submatrix(b0, b0, m - b0, kb)?;
                let t_blk = t_factors.submatrix(0, b0, kb, kb)?;
                let c_sub = c.reborrow_mut().subrows_mut(b0, m - b0)?;
                apply_block_householder_transpose_left_in_place(v_blk, t_blk, c_sub, par, ws)?;
            }
        } else {
            for blk_idx in (0..num_blocks).rev() {
                let b0 = blk_idx * nb;
                let kb = (k - b0).min(nb);
                let v_blk = self.qr.as_ref().submatrix(b0, b0, m - b0, kb)?;
                let t_blk = t_factors.submatrix(0, b0, kb, kb)?;
                let c_sub = c.reborrow_mut().subrows_mut(b0, m - b0)?;
                apply_block_householder_left_in_place(v_blk, t_blk, c_sub, par, ws)?;
            }
        }
        Ok(())
    }

    fn eval_scaled_col(
        &self,
        rhs: MatRef<'_, f64>,
        c: usize,
        transpose: bool,
        stage: &mut [f64],
    ) -> Result<bool> {
        let m = self.nrows;
        let mut min_abs = f64::INFINITY;
        let mut max_abs = 0.0_f64;
        for i in 0..m {
            let av = rhs[(i, c)].abs();
            if av != 0.0 {
                min_abs = min_abs.min(av);
                max_abs = max_abs.max(av);
            }
        }
        if max_abs == 0.0 {
            return Ok(false);
        }
        let shift = column_pow2_shift(ilog2_floor_pos(min_abs), ilog2_floor_pos(max_abs));
        for (i, dst) in stage.iter_mut().enumerate() {
            *dst = scale_by_pow2_exp(rhs[(i, c)], shift);
        }
        self.apply_single_column_reflectors(stage, transpose)?;
        let unscale = shift.saturating_neg();
        let mut any_nonzero = false;
        for slot in stage.iter_mut() {
            let val = scale_by_pow2_exp(*slot, unscale);
            if !val.is_finite() {
                return Err(Error::NumericalInstability {
                    detail: "ColPivQr orthogonal application overflowed finite f64 range"
                        .to_owned(),
                });
            }
            if val != 0.0 {
                any_nonzero = true;
            }
            *slot = val;
        }
        if !any_nonzero {
            return Err(Error::NumericalInstability {
                detail: "ColPivQr orthogonal application underflowed nonzero column to zero"
                    .to_owned(),
            });
        }
        Ok(true)
    }

    fn apply_single_column_reflectors(&self, col: &mut [f64], transpose: bool) -> Result<()> {
        let m = self.nrows;
        let k = self.taus.len();
        let qr_flat = self
            .qr
            .try_as_col_major_slice()
            .ok_or_else(|| Error::InvalidInput {
                detail: "internal ColPivQr matrix is not column-major".to_owned(),
            })?;
        if transpose {
            for (j, &tau) in self.taus.iter().enumerate().take(k) {
                if tau != 0.0 {
                    let v_tail = &qr_flat[j * m + j + 1..(j + 1) * m];
                    apply_householder_to_slice(tau, v_tail, &mut col[j..m])?;
                }
            }
        } else {
            for j in (0..k).rev() {
                let tau = self.taus[j];
                if tau != 0.0 {
                    let v_tail = &qr_flat[j * m + j + 1..(j + 1) * m];
                    apply_householder_to_slice(tau, v_tail, &mut col[j..m])?;
                }
            }
        }
        Ok(())
    }
}
