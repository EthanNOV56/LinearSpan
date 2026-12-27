//! Compact-WY orthogonal factor extraction (`q_cols`, `q_cols_into`) and left orthogonal
//! actions (`apply_q_left[_into]`, `apply_q_transpose_left[_into]`) for [`ColPivQr`].

use core::ops::Range;

use linearspan_blas::{
    apply_block_householder_left_in_place, apply_block_householder_transpose_left_in_place,
    block_householder_workspace_bytes, build_block_householder_t,
};
use linearspan_core::{
    Error, Mat, MatMut, MatRef, Par, Result, Workspace, auto_gemm_par, validate_finite_mat_named,
};

#[cfg(test)]
use super::panel_wy::fast_apply_window_slice;
use super::panel_wy::{
    DIRECT_WY_MAX_NRHS, DirectApplyStatus, apply_block_direct_col_major,
    populate_compact_wy_col_major_in_place, within_fast_apply_window_fast,
};
use super::unpivoted::{APPLY_STACK_ROWS, column_pow2_shift, copy_input, in_fast_apply_window};
use super::{ColPivQr, QR_NB, apply_householder_to_slice};
use crate::{ilog2_floor_pos, scale_by_pow2_exp};

#[inline]
fn colpiv_wy_width(m: usize, p: usize) -> usize {
    let k = m.min(p);
    if k == 0 {
        return 0;
    }
    if k <= QR_NB {
        return k;
    }
    if k <= 6 * QR_NB { QR_NB / 2 } else { QR_NB }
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

impl ColPivQr {
    /// Materialize and cache compact-WY block factors using [`colpiv_wy_width`] (single-block
    /// `nb = k` for single-panel `k <= QR_NB` factors so repeated `q_cols*` and `apply_q*` sweeps
    /// touch the RHS only once).
    fn wy_orthogonal(&self, ws: &mut Workspace) -> Result<&Mat<f64>> {
        if let Some(t) = self.t_factors.get() {
            return Ok(t);
        }
        let k = self.taus.len();
        let nb = colpiv_wy_width(self.nrows, self.ncols);
        let mut t = Mat::try_zeros(nb, k)?;
        if nb > 0 && k > 0 {
            let m = self.nrows;
            let mut b0 = 0_usize;
            while b0 < k {
                let kb = (k - b0).min(nb);
                let v_blk = self.qr.as_ref().submatrix(b0, b0, m - b0, kb)?;
                let t_blk = t.as_mut().submatrix_mut(0, b0, kb, kb)?;
                build_block_householder_t(v_blk, &self.taus[b0..b0 + kb], t_blk, ws)?;
                b0 += kb;
            }
        }
        let _ = self.t_factors.set(t);
        self.t_factors.get().ok_or_else(|| Error::InvalidInput {
            detail: "internal QR block storage is missing".to_owned(),
        })
    }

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
        linearspan_core::arena::with_tls_workspace(|ws| {
            let t = self.wy_orthogonal(ws)?;
            let par = auto_gemm_par(self.nrows, width, t.ncols());
            self.q_cols_with_t(t.as_ref(), range, out.as_mut(), par, ws)
        })?;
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
        let t = self.wy_orthogonal(ws)?;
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
            let mut out_sub = out
                .reborrow_mut()
                .submatrix_mut(b0, col_off, m - b0, active_cols)?;
            if par == Par::Seq
                && active_cols <= DIRECT_WY_MAX_NRHS
                && apply_block_direct_col_major(
                    v_blk,
                    t_blk,
                    None,
                    out_sub.reborrow_mut(),
                    false,
                    false,
                ) == DirectApplyStatus::Applied
            {
                continue;
            }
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
        let fast = within_fast_apply_window_fast(rhs);
        if !fast {
            validate_finite_mat_named("rhs", rhs)?;
        }
        let mut out = Mat::<f64>::try_zeros(self.nrows, rhs.ncols())?;
        linearspan_core::arena::with_tls_workspace(|ws| {
            if self.taus.len() <= QR_NB {
                let _ = self.wy_orthogonal(ws)?;
            }
            let par = auto_gemm_par(self.nrows, rhs.ncols(), self.taus.len());
            self.apply_q_into_checked(rhs, out.as_mut(), false, fast, par, ws)
        })?;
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
        mut out: MatMut<'_, f64>,
        ws: &mut Workspace,
    ) -> Result<()> {
        self.validate_apply_shapes("ColPivQr::apply_q_left_into", rhs, out.as_ref())?;
        if rhs.is_empty() {
            return Ok(());
        }
        if let Some(res) = self.try_apply_single_block_fused(rhs, out.reborrow_mut(), false)? {
            return Ok(res);
        }
        let fast = within_fast_apply_window_fast(rhs);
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
        let fast = within_fast_apply_window_fast(rhs);
        if !fast {
            validate_finite_mat_named("rhs", rhs)?;
        }
        let mut out = Mat::<f64>::try_zeros(self.nrows, rhs.ncols())?;
        linearspan_core::arena::with_tls_workspace(|ws| {
            if self.taus.len() <= QR_NB {
                let _ = self.wy_orthogonal(ws)?;
            }
            let par = auto_gemm_par(self.nrows, rhs.ncols(), self.taus.len());
            self.apply_q_into_checked(rhs, out.as_mut(), true, fast, par, ws)
        })?;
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
        mut out: MatMut<'_, f64>,
        ws: &mut Workspace,
    ) -> Result<()> {
        self.validate_apply_shapes("ColPivQr::apply_q_transpose_left_into", rhs, out.as_ref())?;
        if rhs.is_empty() {
            return Ok(());
        }
        if let Some(res) = self.try_apply_single_block_fused(rhs, out.reborrow_mut(), true)? {
            return Ok(res);
        }
        let fast = within_fast_apply_window_fast(rhs);
        if !fast {
            validate_finite_mat_named("rhs", rhs)?;
        }
        self.apply_q_into_checked(rhs, out, true, fast, Par::Seq, ws)
    }

    /// Fused single-block out-of-place fast path for `apply_q_left_into` /
    /// `apply_q_transpose_left_into`: validates the fast-apply window while `rhs` is hot in L1d
    /// during `V^T * rhs` and writes `out = rhs - V * op(T) * (V^T * rhs)` directly without a
    /// separate copy pass. Returns `Ok(Some(()))` when completed, `Ok(None)` to fall back to the
    /// general path (leaving `out` completely untouched on any out-of-window or non-finite input).
    fn try_apply_single_block_fused(
        &self,
        rhs: MatRef<'_, f64>,
        out: MatMut<'_, f64>,
        transpose: bool,
    ) -> Result<Option<()>> {
        let k = self.taus.len();
        if k == 0 || k > QR_NB || rhs.ncols() > DIRECT_WY_MAX_NRHS {
            return Ok(None);
        }
        let Some(t) = self.t_factors.get() else {
            return Ok(None);
        };
        if t.nrows() < k || self.taus.iter().all(|&tau| tau == 0.0) {
            return Ok(None);
        }
        let v_blk = self.qr.as_ref().submatrix(0, 0, self.nrows, k)?;
        let t_blk = t.as_ref().submatrix(0, 0, k, k)?;
        match apply_block_direct_col_major(v_blk, t_blk, Some(rhs), out, transpose, true) {
            DirectApplyStatus::Applied => Ok(Some(())),
            DirectApplyStatus::UnsupportedLayout | DirectApplyStatus::OutsideFastWindow => Ok(None),
        }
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
            // Single-block out-of-place fast path: fuses `out = rhs - V * op(T) * (V^T * rhs)`
            // without a separate full-matrix copy when `k <= nb` and `nrhs <= 16`.
            if par == Par::Seq
                && rhs.ncols() <= DIRECT_WY_MAX_NRHS
                && let Some(t) = self.t_factors.get()
                && t.nrows() >= k
                && k <= QR_NB
            {
                let v_blk = self.qr.as_ref().submatrix(0, 0, self.nrows, k)?;
                let t_blk = t.as_ref().submatrix(0, 0, k, k)?;
                if apply_block_direct_col_major(
                    v_blk,
                    t_blk,
                    Some(rhs),
                    out.reborrow_mut(),
                    transpose,
                    false,
                ) == DirectApplyStatus::Applied
                {
                    return Ok(());
                }
            }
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
        let t = self.wy_orthogonal(ws)?;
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
                let mut c_sub = c.reborrow_mut().subrows_mut(b0, m - b0)?;
                if par == Par::Seq
                    && c_sub.ncols() <= DIRECT_WY_MAX_NRHS
                    && apply_block_direct_col_major(
                        v_blk,
                        t_blk,
                        None,
                        c_sub.reborrow_mut(),
                        true,
                        false,
                    ) == DirectApplyStatus::Applied
                {
                    continue;
                }
                apply_block_householder_transpose_left_in_place(v_blk, t_blk, c_sub, par, ws)?;
            }
        } else {
            for blk_idx in (0..num_blocks).rev() {
                let b0 = blk_idx * nb;
                let kb = (k - b0).min(nb);
                let v_blk = self.qr.as_ref().submatrix(b0, b0, m - b0, kb)?;
                let t_blk = t_factors.submatrix(0, b0, kb, kb)?;
                let mut c_sub = c.reborrow_mut().subrows_mut(b0, m - b0)?;
                if par == Par::Seq
                    && c_sub.ncols() <= DIRECT_WY_MAX_NRHS
                    && apply_block_direct_col_major(
                        v_blk,
                        t_blk,
                        None,
                        c_sub.reborrow_mut(),
                        false,
                        false,
                    ) == DirectApplyStatus::Applied
                {
                    continue;
                }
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

#[cfg(test)]
mod tests {
    use linearspan_blas::gemm;
    use linearspan_core::{Error, Mat, Par, Workspace, frobenius_norm};

    use super::{
        ColPivQr, QR_NB, colpiv_wy_width, fast_apply_window_slice, in_fast_apply_window,
        within_fast_apply_window_fast,
    };
    use crate::pow2_f64;

    #[test]
    fn fast_window_slice_matches_scalar_predicate_on_all_boundaries() {
        let lo = pow2_f64(-900);
        let hi = pow2_f64(900);
        let samples = [
            0.0,
            -0.0,
            f64::from_bits(1),
            -f64::from_bits(1),
            lo.next_down(),
            -lo.next_down(),
            lo,
            -lo,
            lo.next_up(),
            -lo.next_up(),
            1.0,
            -1.0,
            hi.next_down(),
            -hi.next_down(),
            hi,
            -hi,
            hi.next_up(),
            -hi.next_up(),
            f64::MAX,
            -f64::MAX,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::NAN,
            -f64::NAN,
        ];
        for &x in &samples {
            let expected = in_fast_apply_window(&x);
            assert_eq!(fast_apply_window_slice(&[x]), expected, "scalar {x:?}");
            // Exercise both 8-lane chunked and remainder paths.
            for pos in [0, 3, 7, 8, 10] {
                let mut buf = [1.0_f64; 11];
                buf[pos] = x;
                assert_eq!(
                    fast_apply_window_slice(&buf),
                    expected,
                    "pos={pos} val={x:?}"
                );
            }
        }
        // Strided submatrix check ignores sentinel padding outside view.
        let mut padded = Mat::from_fn(10, 5, |_, _| f64::NAN);
        for j in 1..4 {
            for i in 1..9 {
                padded[(i, j)] = if i == 4 { 0.0 } else { 1.5 };
            }
        }
        let view = padded.as_ref().submatrix(1, 1, 8, 3).unwrap();
        assert!(within_fast_apply_window_fast(view));
        padded[(8, 3)] = hi;
        assert!(!within_fast_apply_window_fast(
            padded.as_ref().submatrix(1, 1, 8, 3).unwrap()
        ));
    }

    #[test]
    fn colpiv_wy_single_block_and_neighboring_widths_accuracy_and_determinism() {
        let widths: &[usize] = if cfg!(miri) {
            &[1, 5, 8, 16, 20]
        } else {
            &[1, 5, 8, 16, 24, 32, 33, 48, 64]
        };
        for &p in widths {
            let m = (p + 37).max(73);
            let a = Mat::from_fn(m, p, |i, j| {
                let v = (((i * 37 + j * 29 + i * j * 3 + 11) % 151) as f64 - 75.0) / 32.0;
                if i == j { v + 4.5 } else { v }
            });
            let qr = ColPivQr::factor_with_par(a.as_ref(), Par::Seq).unwrap();
            let k = m.min(p);
            if k <= QR_NB {
                assert_eq!(colpiv_wy_width(m, p), k);
            }

            // First call on uncached factor uses stack T; verify against cached path.
            let nrhs_list: &[usize] = if cfg!(miri) {
                &[1, 5]
            } else {
                &[1, 2, 3, 4, 5, 8, 13, 16, 17]
            };
            let q_full = qr.q_cols(0..m).unwrap();
            if k <= QR_NB {
                assert_eq!(qr.t_factors.get().unwrap().nrows(), k);
            }

            // Verify AP = QR to <= 1e-12.
            let q_thin = qr.q_cols(0..k).unwrap();
            let qr_prod = gemm(q_thin.as_ref(), qr.r_factor(), Par::Seq).unwrap();
            let perm = qr.pivot_order();
            let mut ap_err_sq = 0.0_f64;
            let mut ap_ref_sq = 0.0_f64;
            for j in 0..p {
                let orig = perm[j];
                for i in 0..m {
                    let d = qr_prod[(i, j)] - a[(i, orig)];
                    ap_err_sq = d.mul_add(d, ap_err_sq);
                    ap_ref_sq = a[(i, orig)].mul_add(a[(i, orig)], ap_ref_sq);
                }
            }
            assert!(
                ap_err_sq.sqrt() <= 1e-12 * ap_ref_sq.sqrt().max(1.0),
                "AP=QR error for {m}x{p}: {:e}",
                ap_err_sq.sqrt()
            );

            for &nrhs in nrhs_list {
                let rhs = Mat::from_fn(m, nrhs, |i, j| {
                    (((i * 19 + j * 13 + 7) % 83) as f64 - 41.0) * 0.125
                });
                let qb_ref = gemm(q_full.as_ref(), rhs.as_ref(), Par::Seq).unwrap();
                let qtb_ref = gemm(q_full.as_ref().transpose(), rhs.as_ref(), Par::Seq).unwrap();
                let rhs_norm = frobenius_norm(rhs.as_ref()).unwrap().max(1.0);

                let mut ws =
                    Workspace::with_capacity_bytes(qr.q_cols_workspace_bytes(nrhs).unwrap())
                        .unwrap();
                let mut qb = Mat::zeros(m, nrhs);
                let mut qtb = Mat::zeros(m, nrhs);
                let mut rt = Mat::zeros(m, nrhs);
                qr.apply_q_left_into(rhs.as_ref(), qb.as_mut(), &mut ws)
                    .unwrap();
                qr.apply_q_transpose_left_into(rhs.as_ref(), qtb.as_mut(), &mut ws)
                    .unwrap();
                qr.apply_q_left_into(qtb.as_ref(), rt.as_mut(), &mut ws)
                    .unwrap();

                let d_q = Mat::from_fn(m, nrhs, |i, j| qb[(i, j)] - qb_ref[(i, j)]);
                let d_qt = Mat::from_fn(m, nrhs, |i, j| qtb[(i, j)] - qtb_ref[(i, j)]);
                let d_rt = Mat::from_fn(m, nrhs, |i, j| rt[(i, j)] - rhs[(i, j)]);
                assert!(
                    frobenius_norm(d_q.as_ref()).unwrap() <= 1e-12 * rhs_norm,
                    "Q*B mismatch p={p} nrhs={nrhs}"
                );
                assert!(
                    frobenius_norm(d_qt.as_ref()).unwrap() <= 1e-12 * rhs_norm,
                    "Q^T*B mismatch p={p} nrhs={nrhs}"
                );
                assert!(
                    frobenius_norm(d_rt.as_ref()).unwrap() <= 1e-12 * rhs_norm,
                    "Q*Q^T*B roundtrip mismatch p={p} nrhs={nrhs}"
                );

                // Bitwise determinism on repeated calls.
                let mut qtb_repeat = Mat::zeros(m, nrhs);
                qr.apply_q_transpose_left_into(rhs.as_ref(), qtb_repeat.as_mut(), &mut ws)
                    .unwrap();
                for j in 0..nrhs {
                    for i in 0..m {
                        assert_eq!(qtb[(i, j)].to_bits(), qtb_repeat[(i, j)].to_bits());
                    }
                }
            }
        }
    }

    #[test]
    fn fused_single_block_preserves_out_untouched_on_late_nan_and_overflow() {
        let (m, p, nrhs) = (160, 12, 6);
        let a = Mat::from_fn(m, p, |i, j| {
            let v = (((i * 23 + j * 11 + 5) % 67) as f64 - 33.0) * 0.1;
            if i == j { v + 3.0 } else { v }
        });
        let qr = ColPivQr::factor_with_par(a.as_ref(), Par::Seq).unwrap();
        let _ = qr.q_cols(0..1).unwrap();
        let mut ws =
            Workspace::with_capacity_bytes(qr.q_cols_workspace_bytes(nrhs).unwrap()).unwrap();
        let sentinel = Mat::from_fn(m, nrhs, |i, j| (1000 + i * nrhs + j) as f64);

        // Place NaN in row < k, row >= k inside 4-col chunk, and row >= k inside remainder col.
        for &(bad_r, bad_c) in &[(3, 1), (p + 25, 2), (m - 1, nrhs - 1)] {
            let mut rhs = Mat::from_fn(m, nrhs, |i, j| ((i + j + 1) % 17) as f64 * 0.25);
            rhs[(bad_r, bad_c)] = f64::NAN;
            let mut out = sentinel.clone();
            assert!(matches!(
                qr.apply_q_transpose_left_into(rhs.as_ref(), out.as_mut(), &mut ws),
                Err(Error::NonFiniteInput { .. })
            ));
            assert_eq!(out, sentinel);
            assert!(matches!(
                qr.apply_q_left_into(rhs.as_ref(), out.as_mut(), &mut ws),
                Err(Error::NonFiniteInput { .. })
            ));
            assert_eq!(out, sentinel);
        }

        // Extreme-scale subnormal / 2^1020 mixed RHS inside fused-eligible shape falls back cleanly.
        let mut ext = Mat::from_fn(m, nrhs, |i, j| ((i + 3 * j + 1) % 19) as f64 * 0.125);
        ext[(p + 10, 5)] = pow2_f64(1020);
        ext[(m - 1, 5)] = f64::from_bits(1);
        let mut tmp = Mat::zeros(m, nrhs);
        let mut rt = Mat::zeros(m, nrhs);
        qr.apply_q_transpose_left_into(ext.as_ref(), tmp.as_mut(), &mut ws)
            .unwrap();
        qr.apply_q_left_into(tmp.as_ref(), rt.as_mut(), &mut ws)
            .unwrap();
        assert!((rt[(p + 10, 5)] - pow2_f64(1020)).abs() <= 1e-13 * pow2_f64(1020));
    }
}
