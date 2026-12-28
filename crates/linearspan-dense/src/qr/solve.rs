//! Basic pivoted least-squares (`solve_ls*`), bitwise-symmetric pivoted Gram inverse (`xtx_pinv*`),
//! $O(m r^2)$ compact-WY leverage diagonal (`hat_diag*`), $R^{-\top}\Pi^\top$, exact bilinear
//! forms, and multi-RHS contrast score projections for [`ColPivQr`].

use linearspan_blas::{
    apply_block_householder_left_in_place, apply_block_householder_transpose_left_in_place, axpy,
    blas1::ordered_dot, trsm_upper_left_in_place, trsm_upper_t_left_in_place, trsv_upper_in_place,
    trsv_upper_t_in_place,
};
use linearspan_core::{
    Col, ColMut, ColRef, Error, ExactAccumulator, Execution, Mat, MatMut, MatRef, Par, Result,
    Workspace, auto_gemm_par, two_prod, validate_finite_mat_named, validate_finite_slice_named,
};

use super::{ColPivQr, apply_householder_to_slice};
use crate::{centered_rhs_shift, ilog2_floor_pos, scale_by_pow2_exp};

/// Multi-RHS column count above which allocating `solve_ls_mat` dispatches to BLAS-3 compact-WY +
/// `trsm` rather than the zero-allocation `Workspace` column kernel.
const BLAS3_SOLVE_MIN_NRHS: usize = 8;

/// Scale `v` by $2^{\text{exp}}$ for an arbitrary `i64` exponent using single-rounded
/// [`scale_by_pow2_exp`], clamping extreme shifts safely without `i32` wraparound.
#[inline]
fn scale_by_pow2_i64(v: f64, exp: i64) -> f64 {
    // A normal multiplier also rounds subnormal results only once.
    if (-1022..=1023).contains(&exp) {
        return v * crate::pow2_f64(exp as i32);
    }
    let clamped = exp.clamp(-3000, 3000) as i32;
    scale_by_pow2_exp(v, clamped)
}

/// Compute a safe power-of-two exponent shift for a vector whose nonzero binary exponents span
/// `[min_exp, max_exp]`, centering moderate-span inputs while preventing subnormal flushing on
/// ultra-wide dynamic ranges (up to the full 2094-bit `f64` span `[2^-1074, 2^1020]`).
#[inline]
fn safe_window_shift(min_exp: i32, max_exp: i32) -> i32 {
    let ideal = centered_rhs_shift(min_exp, max_exp);
    let hi_max = 1000_i64 - i64::from(max_exp);
    let lo_norm = -1022_i64 - i64::from(min_exp);
    if lo_norm <= hi_max {
        i64::from(ideal).clamp(lo_norm, hi_max) as i32
    } else {
        let hi_hard = 1020_i64 - i64::from(max_exp);
        let lo_sub = -1074_i64 - i64::from(min_exp);
        if lo_sub <= hi_hard {
            i64::from(ideal).clamp(lo_sub, hi_hard) as i32
        } else {
            hi_hard.clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32
        }
    }
}

/// Compute a centered power-of-two shift for column `col` of `b` ($m \times \text{nrhs}$).
#[inline]
fn rhs_col_shift(b: MatRef<'_, f64>, col: usize, equilibrated: bool) -> i32 {
    rhs_shift((0..b.nrows()).map(|i| b[(i, col)]), equilibrated).unwrap_or(0)
}

/// A reusable or one-shot QR solve must apply the same reversible scaling
/// to each equilibrated RHS. A zero column needs no projection.
#[inline]
pub(crate) fn rhs_shift(
    mut values: impl Iterator<Item = f64> + Clone,
    equilibrated: bool,
) -> Option<i32> {
    // The exponent is monotone on the positive finite magnitudes.
    let mut lo = f64::INFINITY;
    let mut hi = 0.;
    for value in values.clone() {
        let av = value.abs();
        if av > 0. && av < lo {
            lo = av;
        }
        if av > hi {
            hi = av;
        }
    }
    if hi == 0. {
        return None;
    }
    let min_e = ilog2_floor_pos(lo);
    let max_e = ilog2_floor_pos(hi);
    let shift = safe_window_shift(min_e, max_e);
    // Equilibration can later amplify even one lost subnormal bit into a
    // unit error in x. Check the entire column since the smallest entry
    // may scale exactly while a larger odd significand rounds.
    if equilibrated
        && shift < 0
        && min_e + shift < -1022
        && values.any(|v| scale_by_pow2_exp(scale_by_pow2_exp(v, shift), -shift) != v)
    {
        return Some(0);
    }
    Some(shift)
}

// A normal binary64 power of two gives the same single rounding as
// scale_by_pow2_exp, including when the result becomes subnormal.
#[inline]
pub(crate) fn copy_rhs_slice(src: &[f64], shift: i32, dst: &mut [f64]) {
    if (-1022..=1023).contains(&shift) {
        let factor = crate::pow2_f64(shift);
        for (y, &x) in dst.iter_mut().zip(src) {
            *y = x * factor;
        }
    } else {
        for (y, &x) in dst.iter_mut().zip(src) {
            *y = scale_by_pow2_exp(x, shift);
        }
    }
}

fn copy_scaled_rhs(b: MatRef<'_, f64>, col: usize, shift: i32, dst: &mut [f64]) -> Result<()> {
    if let Some(src) = b.col(col)?.try_as_col_major_slice() {
        copy_rhs_slice(src, shift, dst);
    } else {
        for (i, y) in dst.iter_mut().enumerate() {
            *y = scale_by_pow2_exp(b[(i, col)], shift);
        }
    }
    Ok(())
}

/// Compute a centered power-of-two shift for $D^{-1} v$ where $D = \operatorname{diag}(2^{c_j})$.
#[inline]
fn equilibrated_vec_shift(v: &[f64], col_exps: &[i32]) -> i32 {
    let mut min_e = i32::MAX;
    let mut max_e = i32::MIN;
    for (&val, &ce) in v.iter().zip(col_exps.iter()) {
        let av = val.abs();
        if av > 0.0 {
            let e = ilog2_floor_pos(av).saturating_sub(ce);
            min_e = min_e.min(e);
            max_e = max_e.max(e);
        }
    }
    if max_e == i32::MIN {
        0
    } else {
        safe_window_shift(min_e, max_e)
    }
}

/// Compute a centered power-of-two shift for column `col` of $D^{-1} L$.
#[inline]
fn equilibrated_contrast_col_shift(
    contrasts: MatRef<'_, f64>,
    col: usize,
    col_exps: &[i32],
) -> i32 {
    let mut min_e = i32::MAX;
    let mut max_e = i32::MIN;
    for (row, &ce) in col_exps.iter().enumerate() {
        let av = contrasts[(row, col)].abs();
        if av > 0.0 {
            let e = ilog2_floor_pos(av).saturating_sub(ce);
            min_e = min_e.min(e);
            max_e = max_e.max(e);
        }
    }
    if max_e == i32::MIN {
        0
    } else {
        safe_window_shift(min_e, max_e)
    }
}

impl ColPivQr {
    /// Apply $Q_{0..\text{active}}^\top$ from the left to `c` in place via compact-WY BLAS-3 blocks.
    fn apply_qt_blocks_in_place(
        &self,
        active: usize,
        mut c: MatMut<'_, f64>,
        par: Par,
        ws: &mut Workspace,
    ) -> Result<()> {
        let m = self.nrows;
        let blocks = self.wy(ws)?;
        let mut b0 = 0_usize;
        while b0 < active {
            let kb = (active - b0).min(blocks.nrows());
            let v_blk = self.qr.as_ref().submatrix(b0, b0, m - b0, kb)?;
            let t_blk = blocks.as_ref().submatrix(0, b0, kb, kb)?;
            let c_sub = c.reborrow_mut().subrows_mut(b0, m - b0)?;
            apply_block_householder_transpose_left_in_place(v_blk, t_blk, c_sub, par, ws)?;
            b0 += kb;
        }
        Ok(())
    }

    /// Apply $Q_{0..\text{active}}$ from the left to `c` in place via compact-WY BLAS-3 blocks.
    fn apply_q_blocks_in_place(
        &self,
        active: usize,
        mut c: MatMut<'_, f64>,
        par: Par,
        ws: &mut Workspace,
    ) -> Result<()> {
        if active == 0 {
            return Ok(());
        }
        let m = self.nrows;
        let blocks = self.wy(ws)?;
        let nb = blocks.nrows();
        let num_blocks = active.div_ceil(nb);
        for blk_idx in (0..num_blocks).rev() {
            let b0 = blk_idx * nb;
            let kb = (active - b0).min(nb);
            let v_blk = self.qr.as_ref().submatrix(b0, b0, m - b0, kb)?;
            let t_blk = blocks.as_ref().submatrix(0, b0, kb, kb)?;
            let c_sub = c.reborrow_mut().subrows_mut(b0, m - b0)?;
            apply_block_householder_left_in_place(v_blk, t_blk, c_sub, par, ws)?;
        }
        Ok(())
    }

    /// Solve the least-squares problem $\min_x \|A x - b\|_2$ for a single RHS column.
    ///
    /// When $A$ is rank-deficient ($r < p$), returns the basic pivoted solution where the $p - r$
    /// dependent columns are set to `0.0` (matching LINPACK `dqrdc2` and R `lm.fit`).
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`] if `b.len() != self.nrows()`,
    /// [`Error::NonFiniteInput`] if `b` contains non-finite values, or
    /// [`Error::AllocationFailed`] / [`Error::NumericalInstability`].
    pub fn solve_ls(&self, b: ColRef<'_, f64>) -> Result<Col<f64>> {
        let mut out = Col::<f64>::try_zeros(self.ncols)?;
        let mut ws = Workspace::new();
        self.solve_ls_into(b, out.as_mut(), &mut ws)?;
        Ok(out)
    }

    /// Solve $\min_x \|A x - b\|_2$ into `out` using a reusable [`Workspace`] (`0` heap allocations
    /// after warm-up).
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`], [`Error::NonFiniteInput`],
    /// [`Error::AllocationFailed`], or [`Error::NumericalInstability`].
    pub fn solve_ls_into(
        &self,
        b: ColRef<'_, f64>,
        mut out: ColMut<'_, f64>,
        ws: &mut Workspace,
    ) -> Result<()> {
        if self.nrows <= crate::qr_small::SHORT_ROWS
            && self.design.is_none()
            && self.rank > 0
            && b.len() == self.nrows
            && out.len() == self.ncols
        {
            let b = b.as_slice();
            validate_finite_slice_named("b", b)?;
            let mut tmp = [0.; crate::qr_small::SHORT_ROWS];
            let rhs = &mut tmp[..self.nrows];
            let shift = rhs_shift(b.iter().copied(), self.equilibrated).unwrap_or(0);
            copy_rhs_slice(b, shift, rhs);
            out.as_mut_slice().fill(0.);
            self.solve_scaled_column(rhs)?;
            return self.restore(&rhs[..self.rank], shift, |k, v| out[k] = v);
        }
        self.solve_ls_mat_into(b.as_mat(), out.as_mat_mut(), Par::Seq, ws)
    }

    /// Solve the multi-RHS least-squares problem $\min_X \|A X - B\|_F$.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`] if `b.nrows() != self.nrows()`,
    /// [`Error::NonFiniteInput`] if `b` contains non-finite values, or
    /// [`Error::AllocationFailed`] / [`Error::NumericalInstability`].
    pub fn solve_ls_mat(&self, b: MatRef<'_, f64>) -> Result<Mat<f64>> {
        let m = self.nrows;
        let p = self.ncols;
        let nrhs = b.ncols();
        if b.nrows() != m {
            return Err(Error::DimensionMismatch {
                context: "ColPivQr::solve_ls_mat rhs rows".to_owned(),
                expected: m,
                actual: b.nrows(),
            });
        }
        validate_finite_mat_named("b", b)?;

        let mut out = Mat::<f64>::try_zeros(p, nrhs)?;
        let r = self.rank;
        if nrhs == 0 || r == 0 {
            return Ok(out);
        }

        if matches!(self.design, Some(super::Design::Original(_))) || nrhs < BLAS3_SOLVE_MIN_NRHS {
            let mut ws = Workspace::new();
            self.solve_ls_mat_into_validated(b, out.as_mut(), &mut ws)?;
            return Ok(out);
        }

        // BLAS-3 compact-WY + TRSM fast path for wide multi-RHS solves.
        let mut work_b = Mat::<f64>::try_zeros(m, nrhs)?;
        let packed = work_b
            .try_as_col_major_slice_mut()
            .ok_or_else(|| Error::InvalidInput {
                detail: "internal QR RHS is not column-major".to_owned(),
            })?;
        for (col, dst) in packed.chunks_exact_mut(m).enumerate() {
            let shift = rhs_col_shift(b, col, self.equilibrated);
            copy_scaled_rhs(b, col, shift, dst)?;
        }

        let par = auto_gemm_par(m, nrhs, p);
        let mut ws = Workspace::new();
        let k = m.min(p);
        self.apply_qt_blocks_in_place(k, work_b.as_mut(), par, &mut ws)?;

        let r11 = self.qr.as_ref().submatrix(0, 0, r, r)?;
        trsm_upper_left_in_place(r11, work_b.as_mut().subrows_mut(0, r)?, par, &mut ws)?;

        if self.design.is_some() {
            let len = self.refinement_len()?;
            let frame = ws.try_scope(Workspace::bytes_for::<f64>(len)?)?;
            let (scratch, _) = frame.try_alloc::<f64>(len)?;
            let flat = work_b
                .try_as_col_major_slice_mut()
                .ok_or_else(|| Error::InvalidInput {
                    detail: "internal QR RHS is not column-major".to_owned(),
                })?;
            for (col, rhs) in flat.chunks_exact_mut(m).enumerate() {
                self.refine_column(
                    b,
                    col,
                    rhs_col_shift(b, col, self.equilibrated),
                    rhs,
                    scratch,
                );
            }
        }

        for col in 0..nrhs {
            let shift = rhs_col_shift(b, col, self.equilibrated);
            let mut had_nonzero = false;
            let mut any_nonzero_out = false;
            for j in 0..r {
                let y = work_b[(j, col)];
                if !y.is_finite() {
                    return Err(Error::NumericalInstability {
                        detail: "ColPivQr::solve_ls_mat triangular solve produced non-finite value"
                            .to_owned(),
                    });
                }
                if y != 0.0 {
                    had_nonzero = true;
                }
                let orig_idx = self.col_perm[j];
                let total_shift = -i64::from(self.col_exps[orig_idx]) - i64::from(shift);
                let val = scale_by_pow2_i64(y, total_shift);
                if !val.is_finite() {
                    return Err(Error::NumericalInstability {
                        detail: "ColPivQr::solve_ls_mat overflowed finite f64 range".to_owned(),
                    });
                }
                if val != 0.0 {
                    any_nonzero_out = true;
                }
                out[(orig_idx, col)] = val;
            }
            if had_nonzero && !any_nonzero_out {
                return Err(Error::NumericalInstability {
                    detail: "ColPivQr::solve_ls_mat solution underflowed to zero".to_owned(),
                });
            }
        }

        Ok(out)
    }

    /// Solve $\min_X \|A X - B\|_F$ into `out` using a reusable [`Workspace`] (`0` heap allocations
    /// after warm-up).
    ///
    /// Note: `_par` is currently ignored and columns are solved sequentially.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`], [`Error::NonFiniteInput`],
    /// [`Error::AllocationFailed`], or [`Error::NumericalInstability`].
    pub fn solve_ls_mat_into(
        &self,
        b: MatRef<'_, f64>,
        mut out: MatMut<'_, f64>,
        _par: Par,
        ws: &mut Workspace,
    ) -> Result<()> {
        let m = self.nrows;
        let p = self.ncols;
        let nrhs = b.ncols();
        if b.nrows() != m {
            return Err(Error::DimensionMismatch {
                context: "ColPivQr::solve_ls_mat_into rhs rows".to_owned(),
                expected: m,
                actual: b.nrows(),
            });
        }
        if out.nrows() != p {
            return Err(Error::DimensionMismatch {
                context: "ColPivQr::solve_ls_mat_into out rows".to_owned(),
                expected: p,
                actual: out.nrows(),
            });
        }
        if out.ncols() != nrhs {
            return Err(Error::DimensionMismatch {
                context: "ColPivQr::solve_ls_mat_into out cols".to_owned(),
                expected: nrhs,
                actual: out.ncols(),
            });
        }
        validate_finite_mat_named("b", b)?;
        if nrhs == 0 {
            return Ok(());
        }
        if self.rank == 0 {
            out.fill(0.0);
            return Ok(());
        }
        self.solve_ls_mat_into_validated(b, out, ws)
    }

    pub(super) fn solve_scaled_column(&self, rhs: &mut [f64]) -> Result<()> {
        let m = self.nrows;
        let qr = self
            .qr
            .try_as_col_major_slice()
            .ok_or_else(|| Error::InvalidInput {
                detail: "internal ColPivQr matrix is not column-major".to_owned(),
            })?;
        // Short Householder vectors have unit head and tail norm <= 1
        // up to rounding. This bound leaves ample headroom for at most
        // 64 orthogonal updates. Keep the BLAS dot retry for extreme RHS.
        if m <= crate::qr_small::SHORT_ROWS
            && rhs
                .iter()
                .fold(true, |ok, x| ok & (x.abs() < crate::pow2_f64(900)))
        {
            crate::qr_small::project_packed(qr, self.taus.iter().copied(), rhs)?;
            return crate::qr_small::solve_packed_upper(qr, m, &mut rhs[..self.rank]);
        }
        for (j, &tau) in self.taus.iter().enumerate() {
            if tau != 0.0 {
                let tail = &qr[j * m + j + 1..(j + 1) * m];
                apply_householder_to_slice(tau, tail, &mut rhs[j..])?;
            }
        }
        let r = self.rank;
        trsv_upper_in_place(MatRef::from_strided_slice(qr, r, r, 1, m)?, &mut rhs[..r])
    }

    fn solve_ls_mat_into_validated(
        &self,
        b: MatRef<'_, f64>,
        mut out: MatMut<'_, f64>,
        ws: &mut Workspace,
    ) -> Result<()> {
        let m = self.nrows;
        let r = self.rank;
        if let Some(super::Design::Original(a)) = &self.design {
            let scratch = ws.try_alloc::<f64>(super::wide::scratch_len(r)?)?.0;
            return super::wide::Projection {
                a: a.as_ref(),
                qr: self.qr.as_ref(),
                rank: r,
            }
            .solve(b, out, scratch, &|j| {
                let k = self.col_perm[j];
                (
                    k,
                    crate::scaled::Scaled::new(1., i64::from(self.col_exps[k])),
                )
            });
        }
        // Process columns sequentially so scratch size is independent of nrhs.
        let len = m
            .checked_add(self.refinement_len()?)
            .ok_or(Error::AllocationFailed {
                bytes: usize::MAX,
                align: 64,
            })?;
        let mut short = [0.; crate::qr_small::SHORT_ROWS];
        let work = if len <= short.len() {
            &mut short[..len]
        } else {
            ws.try_alloc::<f64>(len)?.0
        };
        let (rhs_col, scratch) = work.split_at_mut(m);

        out.fill(0.0);
        for col in 0..b.ncols() {
            let shift = rhs_col_shift(b, col, self.equilibrated);
            copy_scaled_rhs(b, col, shift, rhs_col)?;
            self.solve_scaled_column(rhs_col)?;
            if self.design.is_some() {
                self.refine_column(b, col, shift, rhs_col, scratch);
            }
            let sol_prefix = &rhs_col[..r];

            self.restore(sol_prefix, shift, |k, v| out[(k, col)] = v)?;
        }
        Ok(())
    }

    #[inline(always)]
    fn restore(
        &self,
        sol_prefix: &[f64],
        shift: i32,
        mut write: impl FnMut(usize, f64),
    ) -> Result<()> {
        let mut had_nonzero = false;
        let mut any_nonzero_out = false;
        for (j, &y) in sol_prefix.iter().enumerate() {
            if !y.is_finite() {
                return Err(Error::NumericalInstability {
                    detail: "ColPivQr::solve_ls_mat_into produced non-finite value".to_owned(),
                });
            }
            if y != 0.0 {
                had_nonzero = true;
            }
            let orig_idx = self.col_perm[j];
            let total_shift = -i64::from(self.col_exps[orig_idx]) - i64::from(shift);
            let val = scale_by_pow2_i64(y, total_shift);
            if !val.is_finite() {
                return Err(Error::NumericalInstability {
                    detail: "ColPivQr::solve_ls_mat_into overflowed finite f64 range".to_owned(),
                });
            }
            if val != 0.0 {
                any_nonzero_out = true;
            }
            write(orig_idx, val);
        }
        if had_nonzero && !any_nonzero_out {
            return Err(Error::NumericalInstability {
                detail: "ColPivQr::solve_ls_mat_into solution underflowed to zero".to_owned(),
            });
        }
        Ok(())
    }

    /// Compute the pivoted generalized inverse $G = \Pi \operatorname{diag}(R_{11}^{-1} R_{11}^{-\top}, 0) \Pi^\top$
    /// without forming $X^\top X$, guaranteeing exact bitwise symmetry.
    ///
    /// This inverts the Gram matrix of the selected independent columns in the original
    /// units. Rows and columns for dropped variables are zero, consistent with
    /// [`Self::solve_ls`]. In rank-deficient problems this generally differs from
    /// the Moore–Penrose inverse. Use [`crate::ThinSvd`] for minimum-norm solutions.
    ///
    /// # Errors
    ///
    /// Returns [`Error::AllocationFailed`] on allocation failure or
    /// [`Error::NumericalInstability`] if inverting $R_{11}$ overflows `f64::MAX` or underflows
    /// an active independent diagonal entry to `<= 0.0`.
    pub fn xtx_pinv(&self) -> Result<Mat<f64>> {
        let p = self.ncols;
        let mut out = Mat::<f64>::try_zeros(p, p)?;
        let par = auto_gemm_par(self.rank, self.rank, self.rank);
        let mut ws = Workspace::new();
        self.xtx_pinv_into(out.as_mut(), par, &mut ws)?;
        Ok(out)
    }

    /// Compute [`Self::xtx_pinv`] into `out` ($p \times p$) using a reusable [`Workspace`] (`0` heap
    /// allocations after warm-up) via lower-triangular LAUUM multiplication ($Y = \tilde{R}_{11}^{-\top}$,
    /// $\tilde{R}_{11}^{-1} \tilde{R}_{11}^{-\top} = Y^\top Y$ in $\frac{2}{3} r^3$ FLOPs),
    /// guaranteeing exact bitwise symmetry.
    ///
    /// Note: `_par` is currently ignored and the computation executes sequentially.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`] if `out` is not $p \times p$,
    /// [`Error::AllocationFailed`] if workspace growth fails, or [`Error::NumericalInstability`]
    /// on overflow or unrepresentable active-diagonal underflow.
    pub fn xtx_pinv_into(
        &self,
        mut out: MatMut<'_, f64>,
        _par: Par,
        ws: &mut Workspace,
    ) -> Result<()> {
        let p = self.ncols;
        if out.nrows() != p || out.ncols() != p {
            return Err(Error::DimensionMismatch {
                context: "ColPivQr::xtx_pinv_into out shape".to_owned(),
                expected: p,
                actual: if out.nrows() != p {
                    out.nrows()
                } else {
                    out.ncols()
                },
            });
        }
        out.fill(0.0);
        let r = self.rank;
        if r == 0 {
            return Ok(());
        }

        let rr = r.checked_mul(r).ok_or(Error::AllocationFailed {
            bytes: usize::MAX,
            align: 64,
        })?;
        let bytes = Workspace::bytes_for::<f64>(rr)?;
        let frame = ws.try_scope(bytes)?;
        let (y_buf, _) = frame.try_alloc_zeroed::<f64>(rr)?;

        let m = self.nrows;
        let qr_flat = self
            .qr
            .try_as_col_major_slice()
            .ok_or_else(|| Error::InvalidInput {
                detail: "internal ColPivQr matrix is not column-major".to_owned(),
            })?;

        // Solve \tilde{R}_{11}^T Y = I_r on trailing (r - j) x (r - j) triangles so column j of
        // lower-triangular Y holds (R_{11}^{-T})[0..r, j] with Y[0..j, j] == 0.
        for j in 0..r {
            let sub_len = r - j;
            let r_sub = MatRef::from_strided_slice(&qr_flat[j * m + j..], sub_len, sub_len, 1, m)?;
            let col_j = &mut y_buf[j * r + j..(j + 1) * r];
            col_j[0] = 1.0;
            trsv_upper_t_in_place(r_sub, col_j)?;
            if col_j.iter().any(|v| !v.is_finite()) {
                return Err(Error::NumericalInstability {
                    detail: "ColPivQr::xtx_pinv_into overflowed while inverting R11".to_owned(),
                });
            }
        }

        // Compute symmetric LAUUM product (Y^T Y)[i, j] = ordered_dot(Y[i..r, i], Y[i..r, j]) for i >= j,
        // unscale by 2^{-(c_orig_i + c_orig_j)}, and scatter bitwise-symmetrically into `out`.
        for j in 0..r {
            let orig_j = self.col_perm[j];
            let exp_j = i64::from(self.col_exps[orig_j]);
            let y_jj_tail = &y_buf[j * r + j..(j + 1) * r];
            let diag_piv = ordered_dot(y_jj_tail, y_jj_tail)?;
            let diag_val = scale_by_pow2_i64(diag_piv, -2 * exp_j);
            if !diag_val.is_finite() || diag_val <= 0.0 {
                return Err(Error::NumericalInstability {
                    detail: format!(
                        "ColPivQr::xtx_pinv_into active diagonal at column {orig_j} is non-finite or underflowed ({diag_val:.3e})"
                    ),
                });
            }
            out[(orig_j, orig_j)] = diag_val;

            for i in (j + 1)..r {
                let orig_i = self.col_perm[i];
                let exp_i = i64::from(self.col_exps[orig_i]);
                let y_col_i = &y_buf[i * r + i..(i + 1) * r];
                let y_col_j = &y_buf[j * r + i..(j + 1) * r];
                let prod_piv = ordered_dot(y_col_i, y_col_j)?;
                let val = scale_by_pow2_i64(prod_piv, -(exp_i + exp_j));
                if !val.is_finite() {
                    return Err(Error::NumericalInstability {
                        detail: "ColPivQr::xtx_pinv_into off-diagonal overflowed finite f64 range"
                            .to_owned(),
                    });
                }
                out[(orig_i, orig_j)] = val;
                out[(orig_j, orig_i)] = val;
            }
        }
        Ok(())
    }

    /// Compute the leverage diagonal $h_{ii} = \|Q_{i, 0..r}\|_2^2$ directly from the first $r$
    /// columns of thin $Q$ in $O(m r^2)$ BLAS-3 compact-WY time without forming the $m \times m$
    /// hat projection matrix.
    ///
    /// # Errors
    ///
    /// Returns [`Error::AllocationFailed`] on allocation failure or
    /// [`Error::NumericalInstability`] if orthogonal accumulation encounters non-finite values.
    pub fn hat_diag(&self) -> Result<Vec<f64>> {
        let m = self.nrows;
        let r = self.rank;
        let mut h = vec![0.0_f64; m];
        if r == 0 {
            return Ok(h);
        }

        let mut q_r = Mat::<f64>::try_zeros(m, r)?;
        for j in 0..r {
            q_r[(j, j)] = 1.0;
        }
        let par = auto_gemm_par(m, r, r);
        let mut ws = Workspace::new();

        // Backward compact-WY accumulation exploiting zeros in columns `0..b0` below row `b0`.
        let blocks = self.wy(&mut ws)?;
        let nb = blocks.nrows();
        let num_blocks = r.div_ceil(nb);
        for blk_idx in (0..num_blocks).rev() {
            let b0 = blk_idx * nb;
            let kb = (r - b0).min(nb);
            let v_blk = self.qr.as_ref().submatrix(b0, b0, m - b0, kb)?;
            let t_blk = blocks.as_ref().submatrix(0, b0, kb, kb)?;
            let q_sub = q_r.as_mut().submatrix_mut(b0, b0, m - b0, r - b0)?;
            apply_block_householder_left_in_place(v_blk, t_blk, q_sub, par, &mut ws)?;
        }

        for j in 0..r {
            for (i, slot) in h.iter_mut().enumerate() {
                let v = q_r[(i, j)];
                if !v.is_finite() {
                    return Err(Error::NumericalInstability {
                        detail: "ColPivQr::hat_diag encountered non-finite orthogonal basis entry"
                            .to_owned(),
                    });
                }
                *slot = v.mul_add(v, *slot);
            }
        }
        Ok(h)
    }

    /// Compute the leverage diagonal $h_{ii} = \|Q_{i, 0..r}\|_2^2$ into `out` in $O(m r^2)$
    /// compact-WY time using a reusable [`Workspace`] (`0` heap allocations after warm-up).
    ///
    /// Note: `_par` is currently ignored and the computation executes sequentially.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`] if `out.len() != self.nrows()`,
    /// [`Error::AllocationFailed`] if workspace growth fails, or [`Error::NumericalInstability`].
    pub fn hat_diag_into(&self, out: &mut [f64], _par: Par, ws: &mut Workspace) -> Result<()> {
        let m = self.nrows;
        if out.len() != m {
            return Err(Error::DimensionMismatch {
                context: "ColPivQr::hat_diag_into out length".to_owned(),
                expected: m,
                actual: out.len(),
            });
        }
        out.fill(0.0);
        let r = self.rank;
        if r == 0 {
            return Ok(());
        }

        let q_elems = m.checked_mul(r).ok_or(Error::AllocationFailed {
            bytes: usize::MAX,
            align: 64,
        })?;
        let blocks = self.wy(ws)?;
        let nb = blocks.nrows();
        let w_elems = nb.min(r).checked_mul(r).ok_or(Error::AllocationFailed {
            bytes: usize::MAX,
            align: 64,
        })?;
        let bytes = Workspace::bytes_for::<f64>(q_elems)?
            .checked_add(Workspace::bytes_for::<f64>(w_elems)?)
            .ok_or(Error::AllocationFailed {
                bytes: usize::MAX,
                align: 64,
            })?;

        let frame = ws.try_scope(bytes)?;
        let (q_buf, frame) = frame.try_alloc_zeroed::<f64>(q_elems)?;
        let (w_buf, _) = frame.try_alloc::<f64>(w_elems)?;

        for j in 0..r {
            q_buf[j * m + j] = 1.0;
        }

        let qr_flat = self
            .qr
            .try_as_col_major_slice()
            .ok_or_else(|| Error::InvalidInput {
                detail: "internal ColPivQr matrix is not column-major".to_owned(),
            })?;

        // Backward compact-WY block apply inside `q_buf` + `w_buf` with zero heap allocation.
        let num_blocks = r.div_ceil(nb);
        for blk_idx in (0..num_blocks).rev() {
            let b0 = blk_idx * nb;
            let kb = (r - b0).min(nb);
            let n_cols = r - b0;
            let w_slice = &mut w_buf[..kb * n_cols];

            for c_off in 0..n_cols {
                let q_col = &q_buf[(b0 + c_off) * m + b0..(b0 + c_off + 1) * m];
                let w_col = &mut w_slice[c_off * kb..(c_off + 1) * kb];
                for (loc_r, w_slot) in w_col.iter_mut().enumerate() {
                    let v_tail =
                        &qr_flat[(b0 + loc_r) * m + (b0 + loc_r + 1)..(b0 + loc_r + 1) * m];
                    let tail_dot = ordered_dot(v_tail, &q_col[loc_r + 1..])?;
                    *w_slot = q_col[loc_r] + tail_dot;
                }
            }

            // T is upper triangular. Visiting rows in increasing order
            // leaves the remaining input entries intact. Dispatch once per
            // block, preserving the ascending sequence of fused products.
            linearspan_blas::blas1::with_fma(
                #[inline(always)]
                || {
                    for w_col in w_slice.chunks_exact_mut(kb) {
                        for loc_r in 0..kb {
                            let mut sum = 0.0_f64;
                            for p_idx in loc_r..kb {
                                sum = blocks[(loc_r, b0 + p_idx)].mul_add(w_col[p_idx], sum);
                            }
                            w_col[loc_r] = sum;
                        }
                    }
                },
            );

            for c_off in 0..n_cols {
                let q_col = &mut q_buf[(b0 + c_off) * m + b0..(b0 + c_off + 1) * m];
                let w_col = &w_slice[c_off * kb..(c_off + 1) * kb];
                for (loc_r, &w_val) in w_col.iter().enumerate() {
                    if w_val != 0.0 {
                        q_col[loc_r] -= w_val;
                        let v_tail =
                            &qr_flat[(b0 + loc_r) * m + (b0 + loc_r + 1)..(b0 + loc_r + 1) * m];
                        if !v_tail.is_empty() {
                            axpy(-w_val, v_tail, &mut q_col[loc_r + 1..])?;
                        }
                    }
                }
            }
        }

        for q_col in q_buf.chunks_exact(m) {
            for (slot, &v) in out.iter_mut().zip(q_col.iter()) {
                if !v.is_finite() {
                    return Err(Error::NumericalInstability {
                        detail: "ColPivQr::hat_diag_into encountered non-finite basis entry"
                            .to_owned(),
                    });
                }
                *slot = v.mul_add(v, *slot);
            }
        }
        Ok(())
    }

    /// Require full column rank ($r = p$), failing closed with [`Error::SingularMatrix`] when
    /// `self.rank() < self.ncols()`.
    #[inline]
    fn require_full_column_rank(&self, context: &str) -> Result<()> {
        if self.rank < self.ncols {
            return Err(Error::SingularMatrix {
                detail: format!(
                    "{context} requires full column rank {}, got {}",
                    self.ncols, self.rank
                ),
            });
        }
        Ok(())
    }

    /// Compute the $p \times p$ pivoted inverse-transpose factor $M = R^{-\top} \Pi^\top$ for a
    /// full-column-rank design ($r = p$) without forming $X^\top X$ or squaring $\kappa(X)$.
    ///
    /// For every $s \in \mathbb{R}^p$, $\|M s\|_2^2 = s^\top (X^\top X)^{-1} s$.
    ///
    /// # Errors
    ///
    /// Returns [`Error::SingularMatrix`] if `self.rank() < self.ncols()`,
    /// [`Error::AllocationFailed`] on allocation failure, or [`Error::NumericalInstability`] if
    /// inverting $R^\top$ overflows `f64::MAX` or underflows an entire column to zero.
    pub fn r_inv_transpose(&self) -> Result<Mat<f64>> {
        self.require_full_column_rank("ColPivQr::r_inv_transpose")?;
        let p = self.ncols;
        let par = auto_gemm_par(p, p, p);
        let mut u = Mat::<f64>::try_zeros(p, p)?;
        for i in 0..p {
            u[(i, i)] = 1.0;
        }
        let mut ws = Workspace::new();
        let r_pp = self.qr.as_ref().submatrix(0, 0, p, p)?;
        trsm_upper_t_left_in_place(r_pp, u.as_mut(), par, &mut ws)?;

        let mut out = Mat::<f64>::try_zeros(p, p)?;
        for (k, &orig_col) in self.col_perm[..p].iter().enumerate() {
            let shift = -self.col_exps[orig_col];
            let mut any_nonzero = false;
            for i in 0..p {
                let val = scale_by_pow2_exp(u[(i, k)], shift);
                if !val.is_finite() {
                    return Err(Error::NumericalInstability {
                        detail: "ColPivQr::r_inv_transpose overflowed finite f64 range".to_owned(),
                    });
                }
                if val != 0.0 {
                    any_nonzero = true;
                }
                out[(i, orig_col)] = val;
            }
            if !any_nonzero {
                return Err(Error::NumericalInstability {
                    detail: format!(
                        "ColPivQr::r_inv_transpose column {orig_col} underflowed to zero"
                    ),
                });
            }
        }
        Ok(out)
    }

    /// Compute the bilinear form $a^\top (X^\top X)^{-1} b = (R^{-\top} \Pi^\top a)^\top (R^{-\top} \Pi^\top b)$
    /// for a full-column-rank design ($r = p$) without forming $X^\top X$, accumulating inner
    /// products via error-free [`two_prod`] into the 2176-bit [`ExactAccumulator`].
    ///
    /// # Errors
    ///
    /// Returns [`Error::SingularMatrix`] if `self.rank() < self.ncols()`,
    /// [`Error::DimensionMismatch`] if `left.len() != p` or `right.len() != p`,
    /// [`Error::NonFiniteInput`] on non-finite input entries, or [`Error::NumericalInstability`]
    /// on overflow or unrepresentable underflow.
    pub fn solve_xtx_inv_bilinear(&self, left: &[f64], right: &[f64]) -> Result<f64> {
        let mut ws = Workspace::new();
        self.solve_xtx_inv_bilinear_with_ws(left, right, &mut ws)
    }

    /// Zero-allocation [`Workspace`] variant of [`Self::solve_xtx_inv_bilinear`] (`0` heap
    /// allocations after warm-up).
    ///
    /// # Errors
    ///
    /// Same error conditions as [`Self::solve_xtx_inv_bilinear`], plus [`Error::AllocationFailed`]
    /// if workspace growth fails.
    pub fn solve_xtx_inv_bilinear_with_ws(
        &self,
        left: &[f64],
        right: &[f64],
        ws: &mut Workspace,
    ) -> Result<f64> {
        let p = self.ncols;
        if left.len() != p {
            return Err(Error::DimensionMismatch {
                context: "ColPivQr::solve_xtx_inv_bilinear left".to_owned(),
                expected: p,
                actual: left.len(),
            });
        }
        if right.len() != p {
            return Err(Error::DimensionMismatch {
                context: "ColPivQr::solve_xtx_inv_bilinear right".to_owned(),
                expected: p,
                actual: right.len(),
            });
        }
        self.require_full_column_rank("ColPivQr::solve_xtx_inv_bilinear")?;
        validate_finite_slice_named("left", left)?;
        validate_finite_slice_named("right", right)?;

        let left_all_zero = left.iter().all(|&v| v == 0.0);
        let right_all_zero = right.iter().all(|&v| v == 0.0);
        if left_all_zero || right_all_zero {
            return Ok(0.0);
        }

        let shift_l = equilibrated_vec_shift(left, &self.col_exps);
        let shift_r = equilibrated_vec_shift(right, &self.col_exps);

        let two_p = p.checked_mul(2).ok_or(Error::AllocationFailed {
            bytes: usize::MAX,
            align: 64,
        })?;
        let bytes = Workspace::bytes_for::<f64>(two_p)?;
        let frame = ws.try_scope(bytes)?;
        let (buf, _) = frame.try_alloc::<f64>(two_p)?;
        let (u_left, u_right) = buf.split_at_mut(p);

        for (j, &orig_idx) in self.col_perm[..p].iter().enumerate() {
            let ce = i64::from(self.col_exps[orig_idx]);
            u_left[j] = scale_by_pow2_i64(left[orig_idx], -ce + i64::from(shift_l));
            u_right[j] = scale_by_pow2_i64(right[orig_idx], -ce + i64::from(shift_r));
        }

        let m = self.nrows;
        let qr_flat = self
            .qr
            .try_as_col_major_slice()
            .ok_or_else(|| Error::InvalidInput {
                detail: "internal ColPivQr matrix is not column-major".to_owned(),
            })?;
        let r_pp = MatRef::from_strided_slice(qr_flat, p, p, 1, m)?;
        trsv_upper_t_in_place(r_pp, u_left)?;
        trsv_upper_t_in_place(r_pp, u_right)?;

        let mut max_ul = 0.0_f64;
        for &a in u_left.iter() {
            if !a.is_finite() {
                return Err(Error::NumericalInstability {
                    detail: "ColPivQr::solve_xtx_inv_bilinear: R^T solve produced non-finite value"
                        .to_owned(),
                });
            }
            max_ul = max_ul.max(a.abs());
        }
        let mut max_ur = 0.0_f64;
        for &b in u_right.iter() {
            if !b.is_finite() {
                return Err(Error::NumericalInstability {
                    detail: "ColPivQr::solve_xtx_inv_bilinear: R^T solve produced non-finite value"
                        .to_owned(),
                });
            }
            max_ur = max_ur.max(b.abs());
        }
        if max_ul == 0.0 || max_ur == 0.0 {
            return Ok(0.0);
        }

        // Normalize solved vectors by exact powers of two into `< 2.0` so `two_prod(a, b)` can
        // never overflow even on 1000-bit dynamic-range inputs.
        let post_l = -ilog2_floor_pos(max_ul);
        let post_r = -ilog2_floor_pos(max_ur);
        for a in u_left.iter_mut() {
            *a = scale_by_pow2_exp(*a, post_l);
        }
        for b in u_right.iter_mut() {
            *b = scale_by_pow2_exp(*b, post_r);
        }

        let total_unscale_exp =
            -(i64::from(shift_l) + i64::from(post_l) + i64::from(shift_r) + i64::from(post_r));
        let mut acc = ExactAccumulator::new();
        let mut any_nonzero_term = false;
        let mut any_representable_term = false;
        for (&a, &b) in u_left.iter().zip(u_right.iter()) {
            if a == 0.0 || b == 0.0 {
                continue;
            }
            any_nonzero_term = true;
            let (p_hi, p_lo) = two_prod(a, b);
            if !p_hi.is_finite() || !p_lo.is_finite() {
                return Err(Error::NumericalInstability {
                    detail: "ColPivQr::solve_xtx_inv_bilinear intermediate product overflowed"
                        .to_owned(),
                });
            }
            if scale_by_pow2_i64(p_hi, total_unscale_exp) != 0.0 {
                any_representable_term = true;
            }
            acc.add(p_hi);
            acc.add(p_lo);
        }

        if any_nonzero_term && !any_representable_term {
            return Err(Error::NumericalInstability {
                detail:
                    "ColPivQr::solve_xtx_inv_bilinear nonzero product underflowed finite f64 range"
                        .to_owned(),
            });
        }

        let scaled_sum = acc.try_finalize()?;
        let out = scale_by_pow2_i64(scaled_sum, total_unscale_exp);
        if !out.is_finite() || (scaled_sum != 0.0 && out == 0.0) {
            return Err(Error::NumericalInstability {
                detail: "ColPivQr::solve_xtx_inv_bilinear result not representable in finite f64"
                    .to_owned(),
            });
        }
        Ok(out)
    }

    /// Compute the single-column contrast score projection
    /// $z = X (X^\top X)^{-1} v = Q (R^{-\top} \Pi^\top v) \in \mathbb{R}^m$ for a
    /// full-column-rank design ($r = p$) without forming $X^\top X$.
    ///
    /// # Errors
    ///
    /// Returns [`Error::SingularMatrix`] if `self.rank() < self.ncols()`,
    /// [`Error::DimensionMismatch`] if `contrast.len() != self.ncols()`,
    /// [`Error::NonFiniteInput`] if `contrast` has non-finite entries, or
    /// [`Error::AllocationFailed`] / [`Error::NumericalInstability`].
    pub fn solve_x_xtx_inv_contrast(&self, contrast: &[f64]) -> Result<Vec<f64>> {
        let p = self.ncols;
        if contrast.len() != p {
            return Err(Error::DimensionMismatch {
                context: "ColPivQr::solve_x_xtx_inv_contrast contrast".to_owned(),
                expected: p,
                actual: contrast.len(),
            });
        }
        let c_mat = MatRef::from_col_major_slice(contrast, p, 1)?;
        let mut out = vec![0.0_f64; self.nrows];
        let out_mat = MatMut::from_col_major_slice_mut(&mut out, self.nrows, 1)?;
        let mut ws = Workspace::new();
        self.solve_x_xtx_inv_contrasts_with_ws(c_mat, out_mat, Par::Seq, &mut ws)?;
        Ok(out)
    }

    /// Compute multi-RHS contrast score-projection columns
    /// $Z = X (X^\top X)^{-1} L = Q (R^{-\top} \Pi^\top L) \in \mathbb{R}^{m \times k}$ into
    /// `out_z` using a single BLAS-3 triangular solve and compact-WY block Householder apply
    /// without forming $X^\top X$.
    ///
    /// # Errors
    ///
    /// Returns [`Error::SingularMatrix`] if `self.rank() < self.ncols()`,
    /// [`Error::DimensionMismatch`] if `contrasts` or `out_z` has incompatible dimensions,
    /// [`Error::NonFiniteInput`] if `contrasts` has non-finite entries, or
    /// [`Error::AllocationFailed`] / [`Error::NumericalInstability`].
    pub fn solve_x_xtx_inv_contrasts(
        &self,
        contrasts: MatRef<'_, f64>,
        out_z: MatMut<'_, f64>,
    ) -> Result<()> {
        let par = auto_gemm_par(self.nrows, contrasts.ncols(), self.ncols);
        let mut ws = Workspace::new();
        self.solve_x_xtx_inv_contrasts_with_ws(contrasts, out_z, par, &mut ws)
    }

    /// Zero-allocation [`Workspace`] variant of [`Self::solve_x_xtx_inv_contrasts`] (`0` heap
    /// allocations after warm-up).
    ///
    /// # Errors
    ///
    /// Same error conditions as [`Self::solve_x_xtx_inv_contrasts`].
    pub fn solve_x_xtx_inv_contrasts_with_ws<'exec>(
        &self,
        contrasts: MatRef<'_, f64>,
        mut out_z: MatMut<'_, f64>,
        par: impl Into<Execution<'exec>>,
        ws: &mut Workspace,
    ) -> Result<()> {
        let par = par.into();
        let m = self.nrows;
        let p = self.ncols;
        let k = contrasts.ncols();
        if contrasts.nrows() != p {
            return Err(Error::DimensionMismatch {
                context: "ColPivQr::solve_x_xtx_inv_contrasts contrasts rows".to_owned(),
                expected: p,
                actual: contrasts.nrows(),
            });
        }
        if out_z.nrows() != m {
            return Err(Error::DimensionMismatch {
                context: "ColPivQr::solve_x_xtx_inv_contrasts out_z rows".to_owned(),
                expected: m,
                actual: out_z.nrows(),
            });
        }
        if out_z.ncols() != k {
            return Err(Error::DimensionMismatch {
                context: "ColPivQr::solve_x_xtx_inv_contrasts out_z cols".to_owned(),
                expected: k,
                actual: out_z.ncols(),
            });
        }
        self.require_full_column_rank("ColPivQr::solve_x_xtx_inv_contrasts")?;
        validate_finite_mat_named("contrasts", contrasts)?;
        if k == 0 {
            return Ok(());
        }

        // Write pivoted + exponent-centered contrasts directly into top `p` rows of `out_z`,
        // zeroing bottom `m - p` rows (`m >= p` is guaranteed by `rank == p <= min(m, p)`).
        out_z.fill(0.0);
        for col in 0..k {
            let shift = equilibrated_contrast_col_shift(contrasts, col, &self.col_exps);
            for (j, &orig_idx) in self.col_perm[..p].iter().enumerate() {
                let total_exp = -i64::from(self.col_exps[orig_idx]) + i64::from(shift);
                out_z[(j, col)] = scale_by_pow2_i64(contrasts[(orig_idx, col)], total_exp);
            }
        }

        let r_pp = self.qr.as_ref().submatrix(0, 0, p, p)?;
        trsm_upper_t_left_in_place(r_pp, out_z.reborrow_mut().subrows_mut(0, p)?, par, ws)?;

        for col in 0..k {
            for row in 0..p {
                if !out_z[(row, col)].is_finite() {
                    return Err(Error::NumericalInstability {
                        detail: "ColPivQr::solve_x_xtx_inv_contrasts: R^T solve produced non-finite value"
                            .to_owned(),
                    });
                }
            }
        }

        par.run(|par| self.apply_q_blocks_in_place(p, out_z.reborrow_mut(), par, ws))?;

        for col in 0..k {
            let shift = equilibrated_contrast_col_shift(contrasts, col, &self.col_exps);
            let mut had_nonzero = false;
            let mut any_nonzero_out = false;
            for i in 0..m {
                let raw = out_z[(i, col)];
                if !raw.is_finite() {
                    return Err(Error::NumericalInstability {
                        detail: "ColPivQr::solve_x_xtx_inv_contrasts produced non-finite value"
                            .to_owned(),
                    });
                }
                if raw != 0.0 {
                    had_nonzero = true;
                }
                let val = scale_by_pow2_exp(raw, -shift);
                if !val.is_finite() {
                    return Err(Error::NumericalInstability {
                        detail: "ColPivQr::solve_x_xtx_inv_contrasts overflowed finite f64 range"
                            .to_owned(),
                    });
                }
                if val != 0.0 {
                    any_nonzero_out = true;
                }
                out_z[(i, col)] = val;
            }
            if had_nonzero && !any_nonzero_out {
                return Err(Error::NumericalInstability {
                    detail: "ColPivQr::solve_x_xtx_inv_contrasts output column underflowed to zero"
                        .to_owned(),
                });
            }
        }

        Ok(())
    }
}
