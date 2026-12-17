//! Small-batch zero-allocation Householder QR ([`SmallQr`]), thin orthonormal column-space
//! bases ([`orthonormal_basis`]), two-pass weighted Modified Gram-Schmidt projection
//! ([`WeightedMgsBasis`], [`weighted_mgs_project`]), and incremental/mergeable Givens QR
//! ([`GivensQrState`]).
//!
//! All hot-path routines (`SmallQr::solve_ls_into`, `WeightedMgsBasis::project_residual_in_place`,
//! `GivensQrState::push_row`, `GivensQrState::merge_in_place`, and `GivensQrState::solve_ls_into`)
//! perform strictly `0` heap allocations after warm-up and are 100% pure safe Rust.

use linearspan_blas::{
    apply_block_householder_left_in_place, axpy, build_block_householder_t, dot, givens_rotation,
    householder_reflector, trsv_upper_in_place,
};
use linearspan_core::{
    Col, ColMut, ColRef, Error, Mat, MatMut, MatRef, Result, Workspace, auto_gemm_par,
    exact_pow2_scale, l2_norm, validate_finite_mat_named, validate_finite_slice_named,
    validate_non_empty_mat,
};

use crate::{centered_rhs_shift, ilog2_floor_pos, scale_by_pow2_exp};

/// Block size for compact-WY accumulation in [`orthonormal_basis`].
#[cfg(not(miri))]
const WY_NB: usize = 32;
#[cfg(miri)]
const WY_NB: usize = 16;

/// Apply Householder reflector $H = I - \tau v v^\top$ (with $v_0 = 1$, tail stored in `v_tail`)
/// in place to slice `x` (`x.len() == v_tail.len() + 1`) using `dot` and `axpy`.
#[inline]
fn apply_householder_to_slice(tau: f64, v_tail: &[f64], x: &mut [f64]) -> Result<()> {
    if tau == 0.0 || x.is_empty() {
        return Ok(());
    }
    let Some((x0, x_tail)) = x.split_first_mut() else {
        return Ok(());
    };
    let dot_tail = dot(v_tail, x_tail)?;
    let coeff = tau * (*x0 + dot_tail);
    *x0 -= coeff;
    if !x_tail.is_empty() {
        axpy(-coeff, v_tail, x_tail)?;
    }
    Ok(())
}

/// Validate a non-negative finite tolerance parameter.
#[inline]
fn validate_tolerance(name: &str, tol: f64) -> Result<()> {
    if !tol.is_finite() {
        return Err(Error::NonFiniteInput {
            name: name.to_owned(),
            index: 0,
        });
    }
    if tol < 0.0 {
        return Err(Error::InvalidInput {
            detail: format!("`{name}` must be non-negative, got {tol}"),
        });
    }
    Ok(())
}

/// Column-equilibrated small-batch Householder QR solver with strict fail-closed full-rank
/// threshold $|R_{jj}| \le \text{tol} \cdot \max_k |R_{kk}| \cdot \sqrt{m}$.
///
/// Designed for high-frequency rolling/cross-sectional multivariate regressions and linear tree
/// leaves where `SmallQr::solve_ls_into` runs $10^5\text{--}10^6$ solves inside a reusable
/// [`Workspace`] with strictly `0` heap allocations after warm-up.
#[derive(Debug, Clone)]
pub struct SmallQr {
    /// Column-major `m x p` factor storing upper-triangular `R` on/above diagonal and Householder
    /// reflector tails strictly below diagonal.
    qr: Mat<f64>,
    taus: Vec<f64>,
    /// Exact binary pre-scaling exponent `e_j` applied to column `j` before computing `col_scales`.
    col_exps: Vec<i32>,
    /// Unit-scaled column Euclidean norms in `[1.0, sqrt(m)]` after `2^{-e_j}` pre-scaling.
    col_scales: Vec<f64>,
}

impl SmallQr {
    /// Default strict relative rank tolerance (`1e-10`) matching rolling/cross-sectional OLS
    /// callers (`|R[j,j]| <= tol * max_diag * sqrt(m)`).
    pub const DEFAULT_RANK_TOL: f64 = 1e-10;

    /// Factor `a` ($m \times p$, $m \ge p$) using column-equilibrated Householder QR with strict
    /// full-column-rank threshold `|R[j, j]| <= tol * max_diag * sqrt(m)`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidInput`] if `a` is empty or `tol < 0.0`, [`Error::NonFiniteInput`]
    /// if `a` or `tol` has non-finite entries, [`Error::SingularMatrix`] if `m < p`, any column
    /// has zero norm, or any diagonal $|R_{jj}|$ fails the strict rank threshold, or
    /// [`Error::AllocationFailed`] / [`Error::NumericalInstability`] on allocation or overflow.
    pub fn factor(a: MatRef<'_, f64>, tol: f64) -> Result<Self> {
        validate_non_empty_mat(a)?;
        validate_finite_mat_named("a", a)?;
        validate_tolerance("tol", tol)?;

        let m = a.nrows();
        let p = a.ncols();
        if m < p {
            return Err(Error::SingularMatrix {
                detail: format!(
                    "SmallQr requires full column rank (nrows={m} must be >= ncols={p})"
                ),
            });
        }

        let mut qr = Mat::<f64>::try_zeros(m, p)?;
        let mut col_exps = vec![0_i32; p];
        let mut col_scales = vec![0.0_f64; p];
        let mut taus = vec![0.0_f64; p];

        let qr_flat = qr
            .try_as_col_major_slice_mut()
            .ok_or_else(|| Error::InvalidInput {
                detail: "internal SmallQr matrix is not column-major".to_owned(),
            })?;
        for (j, (exp_slot, scale_slot)) in
            col_exps.iter_mut().zip(col_scales.iter_mut()).enumerate()
        {
            let col_j = &mut qr_flat[j * m..(j + 1) * m];
            let mut col_max = 0.0_f64;
            for (i, dst) in col_j.iter_mut().enumerate() {
                let v = a[(i, j)];
                let av = v.abs();
                if av > col_max {
                    col_max = av;
                }
                *dst = v;
            }
            if col_max == 0.0 {
                return Err(Error::SingularMatrix {
                    detail: format!("SmallQr column {j} is identically zero"),
                });
            }
            let col_exp = ilog2_floor_pos(col_max);
            for dst in col_j.iter_mut() {
                *dst = scale_by_pow2_exp(*dst, -col_exp);
            }
            let unit_norm = l2_norm(col_j);
            if !unit_norm.is_finite() || unit_norm == 0.0 {
                return Err(Error::NumericalInstability {
                    detail: format!("SmallQr column {j} unit norm failed ({unit_norm})"),
                });
            }
            for dst in col_j.iter_mut() {
                *dst /= unit_norm;
                if !dst.is_finite() {
                    return Err(Error::NumericalInstability {
                        detail: format!("SmallQr column {j} equilibration overflowed"),
                    });
                }
            }
            *exp_slot = col_exp;
            *scale_slot = unit_norm;
        }

        for (j, tau_slot) in taus.iter_mut().enumerate() {
            let (left, right) = qr_flat.split_at_mut((j + 1) * m);
            let col_j = &mut left[j * m + j..(j + 1) * m];
            let (beta, tau) = householder_reflector(col_j);
            if !beta.is_finite() || !tau.is_finite() {
                return Err(Error::NumericalInstability {
                    detail: format!("SmallQr Householder reflector failed at column {j}"),
                });
            }
            *tau_slot = tau;
            let v_tail = &col_j[1..];
            if tau != 0.0 {
                for rem_col in right.chunks_exact_mut(m) {
                    apply_householder_to_slice(tau, v_tail, &mut rem_col[j..])?;
                }
            }
            col_j[0] = beta;
        }

        Self::check_rank_diag(qr_flat, m, p, tol)?;

        Ok(Self {
            qr,
            taus,
            col_exps,
            col_scales,
        })
    }

    fn check_rank_diag(work_a: &[f64], m: usize, p: usize, tol: f64) -> Result<()> {
        let mut max_diag = 0.0_f64;
        for j in 0..p {
            let d = work_a[j * m + j].abs();
            if !d.is_finite() {
                return Err(Error::NumericalInstability {
                    detail: format!("SmallQr diagonal R[{j}, {j}] is non-finite"),
                });
            }
            if d > max_diag {
                max_diag = d;
            }
        }
        if max_diag <= 0.0 {
            return Err(Error::SingularMatrix {
                detail: "SmallQr factor has identically zero R diagonal".to_owned(),
            });
        }
        let rank_tol = tol * max_diag * (m as f64).sqrt();
        for j in 0..p {
            let d = work_a[j * m + j].abs();
            if d <= rank_tol {
                return Err(Error::SingularMatrix {
                    detail: format!(
                        "SmallQr rank-deficient at column {j}: |R[{j},{j}]| = {d:.3e} <= {rank_tol:.3e}"
                    ),
                });
            }
        }
        Ok(())
    }

    /// Number of rows $m$ of the factored design matrix.
    #[inline]
    #[must_use]
    pub const fn nrows(&self) -> usize {
        self.qr.nrows()
    }

    /// Number of columns $p$ of the factored design matrix.
    #[inline]
    #[must_use]
    pub const fn ncols(&self) -> usize {
        self.qr.ncols()
    }

    /// View of the $p \times p$ column-equilibrated upper-triangular factor $R$.
    #[inline]
    #[must_use]
    pub fn r_factor(&self) -> MatRef<'_, f64> {
        // `self.qr` has `m >= p`, so `subrows(0, p)` is guaranteed in bounds.
        let p = self.qr.ncols();
        match self.qr.as_ref().subrows(0, p) {
            Ok(r) => r,
            Err(_) => self.qr.as_ref(),
        }
    }

    /// Solve $\min_\beta \|A \beta - b\|_2$ using this precomputed factorization.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`], [`Error::NonFiniteInput`],
    /// [`Error::AllocationFailed`], or [`Error::NumericalInstability`].
    pub fn solve_ls(&self, b: ColRef<'_, f64>) -> Result<Col<f64>> {
        let mut out = Col::<f64>::try_zeros(self.ncols())?;
        let mut ws = Workspace::new();
        self.solve_ls_into_from_factor(b, out.as_mut(), &mut ws)?;
        Ok(out)
    }

    /// Solve $\min_\beta \|A \beta - b\|_2$ into `out` from this precomputed factorization using
    /// a reusable [`Workspace`] (`0` heap allocations after warm-up).
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`], [`Error::NonFiniteInput`],
    /// [`Error::AllocationFailed`], or [`Error::NumericalInstability`].
    pub fn solve_ls_into_from_factor(
        &self,
        b: ColRef<'_, f64>,
        mut out: ColMut<'_, f64>,
        ws: &mut Workspace,
    ) -> Result<()> {
        let m = self.nrows();
        let p = self.ncols();
        if b.len() != m {
            return Err(Error::DimensionMismatch {
                context: "SmallQr::solve_ls_into_from_factor rhs length".to_owned(),
                expected: m,
                actual: b.len(),
            });
        }
        if out.len() != p {
            return Err(Error::DimensionMismatch {
                context: "SmallQr::solve_ls_into_from_factor out length".to_owned(),
                expected: p,
                actual: out.len(),
            });
        }
        validate_finite_slice_named("b", b.as_slice())?;

        let b_slice = b.as_slice();
        let mut b_min_exp = i32::MAX;
        let mut b_max_exp = i32::MIN;
        for &bv in b_slice {
            let av = bv.abs();
            if av > 0.0 {
                let e = ilog2_floor_pos(av);
                b_min_exp = b_min_exp.min(e);
                b_max_exp = b_max_exp.max(e);
            }
        }
        if b_max_exp == i32::MIN {
            out.as_mut_slice().fill(0.0);
            return Ok(());
        }
        let rhs_shift = centered_rhs_shift(b_min_exp, b_max_exp);

        let bytes = Workspace::bytes_for::<f64>(m)?;
        let frame = ws.try_scope(bytes)?;
        let (rhs, _) = frame.try_alloc::<f64>(m)?;
        for (dst, &bv) in rhs.iter_mut().zip(b_slice.iter()) {
            *dst = scale_by_pow2_exp(bv, rhs_shift);
        }

        let qr_flat = self
            .qr
            .try_as_col_major_slice()
            .ok_or_else(|| Error::InvalidInput {
                detail: "internal SmallQr matrix is not column-major".to_owned(),
            })?;
        for (j, &tau) in self.taus.iter().enumerate() {
            if tau != 0.0 {
                let v_tail = &qr_flat[j * m + j + 1..(j + 1) * m];
                apply_householder_to_slice(tau, v_tail, &mut rhs[j..])?;
            }
        }

        let r_view = MatRef::from_strided_slice(qr_flat, p, p, 1, m)?;
        let out_slice = out.as_mut_slice();
        out_slice.copy_from_slice(&rhs[..p]);
        trsv_upper_in_place(r_view, out_slice)?;

        let had_nonzero = out_slice.iter().any(|&v| v != 0.0);
        let mut any_nonzero_out = false;
        for ((slot, &sc), &ce) in out_slice
            .iter_mut()
            .zip(self.col_scales.iter())
            .zip(self.col_exps.iter())
        {
            let val = scale_by_pow2_exp(*slot / sc, (-ce).saturating_sub(rhs_shift));
            if !val.is_finite() {
                return Err(Error::NumericalInstability {
                    detail: "SmallQr::solve_ls_into_from_factor produced non-finite solution"
                        .to_owned(),
                });
            }
            if val != 0.0 {
                any_nonzero_out = true;
            }
            *slot = val;
        }
        if had_nonzero && !any_nonzero_out {
            return Err(Error::NumericalInstability {
                detail: "SmallQr::solve_ls_into_from_factor underflowed to zero".to_owned(),
            });
        }
        Ok(())
    }

    /// Factor `a` ($m \times p$, $m \ge p$) and solve $\min_\beta \|A \beta - b\|_2$ into `out`
    /// inside a reusable [`Workspace`] with strictly `0` heap allocations after warm-up.
    ///
    /// Enforces strict column-equilibrated full rank: rejects `|R[j, j]| <= tol * max_diag * sqrt(m)`
    /// with [`Error::SingularMatrix`].
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidInput`], [`Error::DimensionMismatch`], [`Error::NonFiniteInput`],
    /// [`Error::SingularMatrix`], [`Error::AllocationFailed`], or [`Error::NumericalInstability`].
    pub fn solve_ls_into(
        a: MatRef<'_, f64>,
        b: ColRef<'_, f64>,
        tol: f64,
        mut out: ColMut<'_, f64>,
        ws: &mut Workspace,
    ) -> Result<()> {
        Self::solve_ls_mat_into(a, b.as_mat(), tol, out.as_mat_mut(), ws)
    }

    /// Factor `a` ($m \times p$, $m \ge p$) and solve $\min_X \|A X - B\|_F$ into `out` inside a
    /// reusable [`Workspace`] with strictly `0` heap allocations after warm-up.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidInput`], [`Error::DimensionMismatch`], [`Error::NonFiniteInput`],
    /// [`Error::SingularMatrix`], [`Error::AllocationFailed`], or [`Error::NumericalInstability`].
    pub fn solve_ls_mat_into(
        a: MatRef<'_, f64>,
        b: MatRef<'_, f64>,
        tol: f64,
        mut out: MatMut<'_, f64>,
        ws: &mut Workspace,
    ) -> Result<()> {
        validate_non_empty_mat(a)?;
        validate_tolerance("tol", tol)?;
        let m = a.nrows();
        let p = a.ncols();
        let nrhs = b.ncols();
        if b.nrows() != m {
            return Err(Error::DimensionMismatch {
                context: "SmallQr::solve_ls_mat_into rhs rows".to_owned(),
                expected: m,
                actual: b.nrows(),
            });
        }
        if out.nrows() != p {
            return Err(Error::DimensionMismatch {
                context: "SmallQr::solve_ls_mat_into out rows".to_owned(),
                expected: p,
                actual: out.nrows(),
            });
        }
        if out.ncols() != nrhs {
            return Err(Error::DimensionMismatch {
                context: "SmallQr::solve_ls_mat_into out cols".to_owned(),
                expected: nrhs,
                actual: out.ncols(),
            });
        }
        validate_finite_mat_named("a", a)?;
        validate_finite_mat_named("b", b)?;
        if m < p {
            return Err(Error::SingularMatrix {
                detail: format!(
                    "SmallQr requires full column rank (nrows={m} must be >= ncols={p})"
                ),
            });
        }
        if nrhs == 0 {
            return Ok(());
        }

        let a_elems = m.checked_mul(p).ok_or(Error::AllocationFailed {
            bytes: usize::MAX,
            align: 64,
        })?;
        let b_elems = m.checked_mul(nrhs).ok_or(Error::AllocationFailed {
            bytes: usize::MAX,
            align: 64,
        })?;
        let bytes = Workspace::bytes_for::<f64>(a_elems)?
            .checked_add(Workspace::bytes_for::<f64>(b_elems)?)
            .and_then(|s| s.checked_add(Workspace::bytes_for::<f64>(p).ok()?))
            .and_then(|s| s.checked_add(Workspace::bytes_for::<u32>(p).ok()?))
            .and_then(|s| s.checked_add(Workspace::bytes_for::<u32>(nrhs).ok()?))
            .ok_or(Error::AllocationFailed {
                bytes: usize::MAX,
                align: 64,
            })?;

        let frame = ws.try_scope(bytes)?;
        let (work_a, frame) = frame.try_alloc::<f64>(a_elems)?;
        let (work_b, frame) = frame.try_alloc::<f64>(b_elems)?;
        let (scales, frame) = frame.try_alloc::<f64>(p)?;
        let (col_exps_u32, frame) = frame.try_alloc::<u32>(p)?;
        let (rhs_shifts_u32, _) = frame.try_alloc::<u32>(nrhs)?;

        // Copy & exact-pow2 pre-scale + column-equilibrate `a` into column-major `work_a`.
        for (j, (scale_slot, exp_slot)) in
            scales.iter_mut().zip(col_exps_u32.iter_mut()).enumerate()
        {
            let col_j = &mut work_a[j * m..(j + 1) * m];
            let mut col_max = 0.0_f64;
            for (i, dst) in col_j.iter_mut().enumerate() {
                let v = a[(i, j)];
                let av = v.abs();
                if av > col_max {
                    col_max = av;
                }
                *dst = v;
            }
            if col_max == 0.0 {
                return Err(Error::SingularMatrix {
                    detail: format!("SmallQr column {j} is identically zero"),
                });
            }
            let col_exp = ilog2_floor_pos(col_max);
            for dst in col_j.iter_mut() {
                *dst = scale_by_pow2_exp(*dst, -col_exp);
            }
            let unit_norm = l2_norm(col_j);
            if !unit_norm.is_finite() || unit_norm == 0.0 {
                return Err(Error::NumericalInstability {
                    detail: format!("SmallQr column {j} unit norm failed ({unit_norm})"),
                });
            }
            for dst in col_j.iter_mut() {
                *dst /= unit_norm;
                if !dst.is_finite() {
                    return Err(Error::NumericalInstability {
                        detail: format!("SmallQr column {j} equilibration overflowed"),
                    });
                }
            }
            *scale_slot = unit_norm;
            *exp_slot = col_exp as u32;
        }

        // Copy & center-shift each column of `b` into column-major `work_b`.
        for (col, shift_slot) in rhs_shifts_u32.iter_mut().enumerate() {
            let mut b_min_exp = i32::MAX;
            let mut b_max_exp = i32::MIN;
            for i in 0..m {
                let av = b[(i, col)].abs();
                if av > 0.0 {
                    let e = ilog2_floor_pos(av);
                    b_min_exp = b_min_exp.min(e);
                    b_max_exp = b_max_exp.max(e);
                }
            }
            let rhs_shift = if b_max_exp == i32::MIN {
                0
            } else {
                centered_rhs_shift(b_min_exp, b_max_exp)
            };
            *shift_slot = rhs_shift as u32;
            let dst_col = &mut work_b[col * m..(col + 1) * m];
            for (i, dst) in dst_col.iter_mut().enumerate() {
                *dst = scale_by_pow2_exp(b[(i, col)], rhs_shift);
            }
        }

        // Householder QR with fused application to `work_a` trailing columns and `work_b`.
        for j in 0..p {
            let (left, right) = work_a.split_at_mut((j + 1) * m);
            let col_j = &mut left[j * m + j..(j + 1) * m];
            let (beta, tau) = householder_reflector(col_j);
            if !beta.is_finite() || !tau.is_finite() {
                return Err(Error::NumericalInstability {
                    detail: format!("SmallQr Householder reflector failed at column {j}"),
                });
            }
            let v_tail = &col_j[1..];
            if tau != 0.0 {
                for rem_col in right.chunks_exact_mut(m) {
                    apply_householder_to_slice(tau, v_tail, &mut rem_col[j..])?;
                }
                for rhs_col in work_b.chunks_exact_mut(m) {
                    apply_householder_to_slice(tau, v_tail, &mut rhs_col[j..])?;
                }
            }
            col_j[0] = beta;
        }

        Self::check_rank_diag(work_a, m, p, tol)?;

        let r_view = MatRef::from_strided_slice(work_a, p, p, 1, m)?;
        for (col, &shift_u32) in rhs_shifts_u32.iter().enumerate() {
            let rhs_shift = shift_u32 as i32;
            let sol_col = &mut work_b[col * m..col * m + p];
            trsv_upper_in_place(r_view, sol_col)?;
            let had_nonzero = sol_col.iter().any(|&v| v != 0.0);
            let mut any_nonzero_out = false;
            for (j, ((&bs, &sc), &ce_u32)) in sol_col
                .iter()
                .zip(scales.iter())
                .zip(col_exps_u32.iter())
                .enumerate()
            {
                let ce = ce_u32 as i32;
                let val = scale_by_pow2_exp(bs / sc, (-ce).saturating_sub(rhs_shift));
                if !val.is_finite() {
                    return Err(Error::NumericalInstability {
                        detail: "SmallQr::solve_ls_mat_into produced non-finite solution"
                            .to_owned(),
                    });
                }
                if val != 0.0 {
                    any_nonzero_out = true;
                }
                out[(j, col)] = val;
            }
            if had_nonzero && !any_nonzero_out {
                return Err(Error::NumericalInstability {
                    detail: "SmallQr::solve_ls_mat_into underflowed to zero".to_owned(),
                });
            }
        }
        Ok(())
    }
}

/// Compute a thin orthonormal column basis $Q \in \mathbb{R}^{m \times r}$ ($r \le \min(m, n)$)
/// spanning the numerical column space of `a` via column-pivoted Householder QR with compact-WY
/// BLAS-3 basis accumulation.
///
/// Pivoted diagonal entries satisfying $|R_{jj}| \le \text{tol} \cdot |R_{00}|$ are treated as
/// numerically dependent and truncated (returning an $m \times 0$ matrix when `a` is identically
/// zero). Pass `tol = 0.0` to retain all nonzero independent directions.
///
/// Guarantees $\|Q^\top Q - I_r\|_F \le O(r \varepsilon_{\text{mach}})$.
///
/// # Errors
///
/// Returns [`Error::InvalidInput`] if `a` is empty or `tol < 0.0`, [`Error::NonFiniteInput`] if
/// `a` or `tol` contains non-finite values, or [`Error::AllocationFailed`] /
/// [`Error::NumericalInstability`] on allocation or overflow failure.
pub fn orthonormal_basis(a: MatRef<'_, f64>, tol: f64) -> Result<Mat<f64>> {
    validate_non_empty_mat(a)?;
    validate_finite_mat_named("a", a)?;
    validate_tolerance("tol", tol)?;

    let m = a.nrows();
    let n = a.ncols();
    let k = m.min(n);

    // Pre-scale `a` by an exact global power of two (`col(2^shift * A) == col(A)`) so neither
    // near-`f64::MAX` columns (`1e308`) nor deep subnormals (`f64::from_bits(1)`) overflow
    // `l2_norm` or lose Householder dot-product precision.
    let mut max_abs = 0.0_f64;
    for j in 0..n {
        for i in 0..m {
            let av = a[(i, j)].abs();
            if av > max_abs {
                max_abs = av;
            }
        }
    }
    if max_abs == 0.0 {
        return Mat::<f64>::try_zeros(m, 0);
    }
    let global_shift = -ilog2_floor_pos(max_abs);

    let mut qr = Mat::<f64>::try_zeros(m, n)?;
    let qr_flat = qr
        .try_as_col_major_slice_mut()
        .ok_or_else(|| Error::InvalidInput {
            detail: "internal orthonormal_basis matrix is not column-major".to_owned(),
        })?;
    for j in 0..n {
        let col_j = &mut qr_flat[j * m..(j + 1) * m];
        for (i, dst) in col_j.iter_mut().enumerate() {
            *dst = scale_by_pow2_exp(a[(i, j)], global_shift);
        }
    }

    let mut cur_norms = vec![0.0_f64; n];
    let mut orig_norms = vec![0.0_f64; n];
    for j in 0..n {
        let cn = l2_norm(&qr_flat[j * m..(j + 1) * m]);
        if !cn.is_finite() {
            return Err(Error::NumericalInstability {
                detail: format!("orthonormal_basis column {j} norm overflowed"),
            });
        }
        cur_norms[j] = cn;
        orig_norms[j] = cn;
    }

    let mut taus = vec![0.0_f64; k];
    let mut rank = 0_usize;
    let mut r00_abs = 0.0_f64;

    for j in 0..k {
        // Select pivot column with maximum remaining Euclidean norm.
        let mut piv_col = j;
        let mut max_norm = cur_norms[j];
        for (c, &cn) in cur_norms.iter().enumerate().skip(j + 1) {
            if cn > max_norm {
                max_norm = cn;
                piv_col = c;
            }
        }
        if max_norm == 0.0 {
            break;
        }
        if piv_col != j {
            let (left, right) = qr_flat.split_at_mut(piv_col * m);
            let col_j = &mut left[j * m..(j + 1) * m];
            let col_p = &mut right[..m];
            col_j.swap_with_slice(col_p);
            cur_norms.swap(j, piv_col);
            orig_norms.swap(j, piv_col);
        }

        let (left, right) = qr_flat.split_at_mut((j + 1) * m);
        let col_j = &mut left[j * m + j..(j + 1) * m];
        let (beta, tau) = householder_reflector(col_j);
        if !beta.is_finite() || !tau.is_finite() {
            return Err(Error::NumericalInstability {
                detail: format!("orthonormal_basis Householder step failed at column {j}"),
            });
        }

        let diag_abs = beta.abs();
        if j == 0 {
            r00_abs = diag_abs;
        }
        if r00_abs == 0.0 || diag_abs <= tol * r00_abs {
            break;
        }

        taus[j] = tau;
        rank = j + 1;
        let v_tail = &col_j[1..];

        if tau != 0.0 {
            for (offset, rem_col) in right.chunks_exact_mut(m).enumerate() {
                let c = j + 1 + offset;
                apply_householder_to_slice(tau, v_tail, &mut rem_col[j..])?;
                // Downdate column norm with Drmac-Bujanovic cancellation recomputation guard.
                let old_n = cur_norms[c];
                let r_jc = rem_col[j].abs();
                if old_n > 0.0 {
                    let ratio = r_jc / old_n;
                    let downdated_sq = (1.0 - ratio) * (1.0 + ratio);
                    let next_n = if downdated_sq > 0.01 {
                        old_n * downdated_sq.sqrt()
                    } else {
                        let exact = l2_norm(&rem_col[j + 1..]);
                        orig_norms[c] = exact;
                        exact
                    };
                    if next_n < 0.1 * orig_norms[c] {
                        let exact = l2_norm(&rem_col[j + 1..]);
                        cur_norms[c] = exact;
                        orig_norms[c] = exact;
                    } else {
                        cur_norms[c] = next_n;
                    }
                }
            }
        }
        col_j[0] = beta;
    }

    if rank == 0 {
        return Mat::<f64>::try_zeros(m, 0);
    }

    // Accumulate thin Q = H_0 H_1 ... H_{rank-1} [I_rank; 0] backwards using compact-WY blocks.
    let mut q = Mat::<f64>::try_zeros(m, rank)?;
    for i in 0..rank {
        q[(i, i)] = 1.0;
    }

    let par = auto_gemm_par(m, rank, rank);
    let mut t_mat = Mat::<f64>::try_zeros(WY_NB.min(rank), WY_NB.min(rank))?;
    let mut ws = Workspace::new();

    let mut b1 = rank;
    while b1 > 0 {
        let b0 = b1.saturating_sub(WY_NB);
        let kb = b1 - b0;
        let v_blk = qr.as_ref().submatrix(b0, b0, m - b0, kb)?;
        let mut t_blk = t_mat.as_mut().submatrix_mut(0, 0, kb, kb)?;
        build_block_householder_t(v_blk, &taus[b0..b1], t_blk.reborrow_mut(), &mut ws)?;
        let q_sub = q.as_mut().submatrix_mut(b0, b0, m - b0, rank - b0)?;
        apply_block_householder_left_in_place(v_blk, t_blk.as_ref(), q_sub, par, &mut ws)?;
        b1 = b0;
    }

    Ok(q)
}

/// Overflow- and underflow-safe weighted inner product $\sum_i w_i x_i y_i$.
#[inline]
fn weighted_dot(weights: Option<&[f64]>, x: &[f64], y: &[f64]) -> Result<f64> {
    match weights {
        None => dot(x, y),
        Some(w) => {
            let mut sum = 0.0_f64;
            for ((&wi, &xi), &yi) in w.iter().zip(x.iter()).zip(y.iter()) {
                sum = (wi * xi).mul_add(yi, sum);
            }
            Ok(sum)
        }
    }
}

/// Overflow- and underflow-safe weighted Euclidean norm $\sqrt{\sum_i w_i x_i^2}$ for $w_i \ge 0$.
fn weighted_l2_norm(weights: Option<&[f64]>, x: &[f64]) -> f64 {
    match weights {
        None => l2_norm(x),
        Some(w) => {
            let mut max_term = 0.0_f64;
            for (&wi, &xi) in w.iter().zip(x.iter()) {
                if wi > 0.0 && xi != 0.0 {
                    let t = wi.sqrt() * xi.abs();
                    if !t.is_finite() {
                        return f64::INFINITY;
                    }
                    if t > max_term {
                        max_term = t;
                    }
                }
            }
            if max_term == 0.0 {
                return 0.0;
            }
            let scale = exact_pow2_scale(max_term);
            let mut sum = 0.0_f64;
            let mut comp = 0.0_f64;
            for (&wi, &xi) in w.iter().zip(x.iter()) {
                if wi > 0.0 && xi != 0.0 {
                    let s = (wi.sqrt() * xi) / scale;
                    let sq = s * s;
                    let t = sum + sq;
                    if sum >= sq {
                        comp += (sum - t) + sq;
                    } else {
                        comp += (sq - t) + sum;
                    }
                    sum = t;
                }
            }
            (sum + comp).sqrt() * scale
        }
    }
}

/// Reusable two-pass weighted Modified Gram-Schmidt (MGS2) orthonormal basis $Q \in \mathbb{R}^{m \times r}$
/// satisfying $Q^\top W Q = I_r$ ($W = \operatorname{diag}(w)$ or $I_m$).
///
/// Built once from covariate columns and weights, then reused across arbitrarily many target
/// vectors via zero-allocation [`Self::project_residual_in_place`] (e.g., cross-sectional FWL
/// factor neutralization).
#[derive(Debug, Clone)]
pub struct WeightedMgsBasis {
    /// Column-major `m x rank` matrix of $W$-orthonormal basis columns ($Q^\top W Q = I_r$).
    basis: Mat<f64>,
    /// Optional non-negative observation weights (length `m`).
    weights: Option<Vec<f64>>,
    /// Original covariate column count `k`.
    input_ncols: usize,
    /// Indices of linearly independent input columns retained in `basis`.
    kept_columns: Vec<usize>,
}

impl WeightedMgsBasis {
    /// Default relative residual norm cutoff (`1e-9`, corresponding to `norm2 > 1e-18 * orig_norm2`).
    pub const DEFAULT_REL_TOL: f64 = 1e-9;

    /// Build a reusable two-pass weighted MGS basis from covariate matrix `x` ($m \times k$) and
    /// optional non-negative observation weights `weights`.
    ///
    /// Zero or collinear columns (residual $W$-norm $\le \text{rel\_tol} \cdot \text{orig\_norm}$)
    /// are skipped gracefully and excluded from [`Self::kept_columns`].
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidInput`] if `x` is empty, `rel_tol < 0.0`, or any weight is
    /// negative; [`Error::DimensionMismatch`] if `weights.len() != x.nrows()`;
    /// [`Error::NonFiniteInput`] if `x`, `weights`, or `rel_tol` contains non-finite values; or
    /// [`Error::AllocationFailed`] on allocation failure.
    pub fn build(x: MatRef<'_, f64>, weights: Option<&[f64]>, rel_tol: f64) -> Result<Self> {
        validate_non_empty_mat(x)?;
        validate_finite_mat_named("x", x)?;
        validate_tolerance("rel_tol", rel_tol)?;

        let m = x.nrows();
        let k = x.ncols();
        if let Some(w) = weights {
            if w.len() != m {
                return Err(Error::DimensionMismatch {
                    context: "WeightedMgsBasis::build weights length".to_owned(),
                    expected: m,
                    actual: w.len(),
                });
            }
            validate_finite_slice_named("weights", w)?;
            for (idx, &wi) in w.iter().enumerate() {
                if wi < 0.0 {
                    return Err(Error::InvalidInput {
                        detail: format!(
                            "WeightedMgsBasis::build requires non-negative weights, got {wi} at index {idx}"
                        ),
                    });
                }
            }
        }

        let mut cols_q: Vec<Vec<f64>> = Vec::with_capacity(k);
        let mut kept_columns: Vec<usize> = Vec::with_capacity(k);
        let mut v = vec![0.0_f64; m];

        for j in 0..k {
            let mut col_max = 0.0_f64;
            for (i, dst) in v.iter_mut().enumerate() {
                let val = x[(i, j)];
                let av = val.abs();
                if av > col_max {
                    col_max = av;
                }
                *dst = val;
            }
            if col_max == 0.0 {
                continue;
            }
            // Pre-scale candidate column by exact power of two so `1e308` or subnormal columns
            // never overflow/underflow `weighted_l2_norm` (column span is scale-invariant).
            let col_shift = -ilog2_floor_pos(col_max);
            for dst in v.iter_mut() {
                *dst = scale_by_pow2_exp(*dst, col_shift);
            }

            let orig_norm = weighted_l2_norm(weights, &v);
            if !orig_norm.is_finite() {
                return Err(Error::NumericalInstability {
                    detail: format!("WeightedMgsBasis::build column {j} norm became non-finite"),
                });
            }
            if orig_norm == 0.0 {
                continue;
            }

            // Two-pass weighted Modified Gram-Schmidt for machine-precision W-orthogonality.
            for _pass in 0..2 {
                for q_l in &cols_q {
                    let alpha = weighted_dot(weights, q_l, &v)?;
                    if !alpha.is_finite() {
                        return Err(Error::NumericalInstability {
                            detail: format!(
                                "WeightedMgsBasis::build projection coefficient became non-finite on column {j}"
                            ),
                        });
                    }
                    if alpha != 0.0 {
                        axpy(-alpha, q_l, &mut v)?;
                    }
                }
            }

            let res_norm = weighted_l2_norm(weights, &v);
            if !res_norm.is_finite() {
                return Err(Error::NumericalInstability {
                    detail: format!(
                        "WeightedMgsBasis::build residual norm became non-finite on column {j}"
                    ),
                });
            }
            if res_norm == 0.0 || res_norm <= rel_tol * orig_norm {
                continue;
            }

            let mut q_new = vec![0.0_f64; m];
            for (dst, &vi) in q_new.iter_mut().zip(v.iter()) {
                let scaled = vi / res_norm;
                if !scaled.is_finite() {
                    return Err(Error::NumericalInstability {
                        detail: format!(
                            "WeightedMgsBasis::build normalization became non-finite on column {j}"
                        ),
                    });
                }
                *dst = scaled;
            }
            cols_q.push(q_new);
            kept_columns.push(j);
        }

        let rank = cols_q.len();
        let mut basis = Mat::<f64>::try_zeros(m, rank)?;
        if let Some(flat) = basis.try_as_col_major_slice_mut() {
            for (l, q_l) in cols_q.iter().enumerate() {
                flat[l * m..(l + 1) * m].copy_from_slice(q_l);
            }
        }

        Ok(Self {
            basis,
            weights: weights.map(<[f64]>::to_vec),
            input_ncols: k,
            kept_columns,
        })
    }

    /// Number of observations $m$.
    #[inline]
    #[must_use]
    pub const fn nrows(&self) -> usize {
        self.basis.nrows()
    }

    /// Number of input covariate columns $k$.
    #[inline]
    #[must_use]
    pub const fn input_ncols(&self) -> usize {
        self.input_ncols
    }

    /// Number of linearly independent basis vectors $r \le k$ retained.
    #[inline]
    #[must_use]
    pub const fn rank(&self) -> usize {
        self.basis.ncols()
    }

    /// View of the $m \times r$ $W$-orthonormal basis $Q$ ($Q^\top W Q = I_r$).
    #[inline]
    #[must_use]
    pub fn basis(&self) -> MatRef<'_, f64> {
        self.basis.as_ref()
    }

    /// Original indices of the covariate columns retained in [`Self::basis`].
    #[inline]
    #[must_use]
    pub fn kept_columns(&self) -> &[usize] {
        &self.kept_columns
    }

    /// Project `y` in place onto the $W$-orthogonal complement of [`Self::basis`]
    /// ($y \leftarrow y - Q (Q^\top W y)$) via two-pass reorthogonalized projection with strictly
    /// `0` heap allocations.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`] if `y.len() != self.nrows()`,
    /// [`Error::NonFiniteInput`] if `y` contains non-finite values, or
    /// [`Error::NumericalInstability`] if projection overflows to non-finite values.
    pub fn project_residual_in_place(&self, y: &mut [f64]) -> Result<()> {
        let m = self.nrows();
        if y.len() != m {
            return Err(Error::DimensionMismatch {
                context: "WeightedMgsBasis::project_residual_in_place y length".to_owned(),
                expected: m,
                actual: y.len(),
            });
        }
        validate_finite_slice_named("y", y)?;
        let r = self.rank();
        if r == 0 {
            return Ok(());
        }

        let q_flat = self
            .basis
            .try_as_col_major_slice()
            .ok_or_else(|| Error::InvalidInput {
                detail: "internal WeightedMgsBasis is not column-major".to_owned(),
            })?;
        let w = self.weights.as_deref();

        for _pass in 0..2 {
            for l in 0..r {
                let q_l = &q_flat[l * m..(l + 1) * m];
                let alpha = weighted_dot(w, q_l, y)?;
                if !alpha.is_finite() {
                    return Err(Error::NumericalInstability {
                        detail: "WeightedMgsBasis projection coefficient became non-finite"
                            .to_owned(),
                    });
                }
                if alpha != 0.0 {
                    axpy(-alpha, q_l, y)?;
                }
            }
        }
        if y.iter().any(|v| !v.is_finite()) {
            return Err(Error::NumericalInstability {
                detail: "WeightedMgsBasis projection produced non-finite residuals".to_owned(),
            });
        }
        Ok(())
    }

    /// Copy `y` into `out` and project onto the $W$-orthogonal complement with strictly `0` heap
    /// allocations.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`], [`Error::NonFiniteInput`], or
    /// [`Error::NumericalInstability`].
    pub fn project_residual_into(&self, y: &[f64], out: &mut [f64]) -> Result<()> {
        let m = self.nrows();
        if y.len() != m {
            return Err(Error::DimensionMismatch {
                context: "WeightedMgsBasis::project_residual_into y length".to_owned(),
                expected: m,
                actual: y.len(),
            });
        }
        if out.len() != m {
            return Err(Error::DimensionMismatch {
                context: "WeightedMgsBasis::project_residual_into out length".to_owned(),
                expected: m,
                actual: out.len(),
            });
        }
        validate_finite_slice_named("y", y)?;
        out.copy_from_slice(y);
        self.project_residual_in_place(out)
    }

    /// Project `y` onto the $W$-orthogonal complement of [`Self::basis`], returning a newly
    /// allocated 64-byte aligned residual column [`Col<f64>`].
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`], [`Error::NonFiniteInput`],
    /// [`Error::AllocationFailed`], or [`Error::NumericalInstability`].
    pub fn project_residual(&self, y: &[f64]) -> Result<Col<f64>> {
        let mut out = Col::<f64>::try_zeros(self.nrows())?;
        self.project_residual_into(y, out.as_mut_slice())?;
        Ok(out)
    }
}

/// Convenience one-shot two-pass weighted Modified Gram-Schmidt residual projection
/// $e = (I - Q Q^\top W) y$ of `y` orthogonal to the columns of `x` under optional non-negative
/// observation weights `weights`.
///
/// For repeated projections against the same design matrix `x` and weights, prefer constructing
/// [`WeightedMgsBasis::build`] once and calling [`WeightedMgsBasis::project_residual_in_place`].
///
/// # Errors
///
/// Propagates validation or numerical errors from [`WeightedMgsBasis::build`] and
/// [`WeightedMgsBasis::project_residual`].
pub fn weighted_mgs_project(
    x: MatRef<'_, f64>,
    weights: Option<&[f64]>,
    y: &[f64],
    rel_tol: f64,
) -> Result<Col<f64>> {
    let basis = WeightedMgsBasis::build(x, weights, rel_tol)?;
    basis.project_residual(y)
}

/// Incremental Givens-QR least-squares state maintaining a row-major $(p + 1) \times (p + 1)$
/// upper-triangular augmented factor $R_{\text{aug}} = \begin{pmatrix} R & z \\ 0 & \rho \end{pmatrix}$
/// for stacked observations $[X, y]$.
///
/// Supports:
/// - $O(p^2)$ in-place row updates via [`Self::push_row`] and [`Self::push_weighted_row`] with
///   strictly `0` heap allocations;
/// - associative, subtraction-free $\approx \frac{2}{3} p^3$ merging of two upper-triangular
///   states via [`Self::merge_in_place`] / [`Self::merge`] (enabling sliding-window two-stack
///   rolling OLS and parallel chunk reduction);
/// - strictly `0`-allocation triangular back-substitution via [`Self::solve_ls_into`].
#[derive(Debug, Clone)]
pub struct GivensQrState {
    /// Row-major `(p + 1) x (p + 1)` upper-triangular augmented QR factor `[R, z; 0, rho]`.
    r_aug: Vec<f64>,
    /// Reusable length-`(p + 1)` row scratch buffer for zero-allocation `push_row` / `merge_in_place`.
    scratch: Vec<f64>,
    /// Number of predictor columns `p`.
    ncols: usize,
    /// Number of pushed/merged rows.
    n_obs: usize,
}

impl GivensQrState {
    /// Create an empty incremental Givens-QR state for `ncols` predictors ($p \ge 1$).
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidInput`] if `ncols == 0` or `(ncols + 1)^2` overflows `usize`.
    pub fn new(ncols: usize) -> Result<Self> {
        if ncols == 0 {
            return Err(Error::InvalidInput {
                detail: "GivensQrState::new requires ncols >= 1".to_owned(),
            });
        }
        let d = ncols.checked_add(1).ok_or_else(|| Error::InvalidInput {
            detail: format!("GivensQrState ncols ({ncols}) + 1 overflows usize"),
        })?;
        let r_len = d.checked_mul(d).ok_or_else(|| Error::InvalidInput {
            detail: format!("GivensQrState augmented dimension ({d} x {d}) overflows usize"),
        })?;
        Ok(Self {
            r_aug: vec![0.0_f64; r_len],
            scratch: vec![0.0_f64; d],
            ncols,
            n_obs: 0,
        })
    }

    /// Reset the state to zero observations while retaining allocated buffers (`0` allocations).
    #[inline]
    pub fn reset(&mut self) {
        self.r_aug.fill(0.0);
        self.n_obs = 0;
    }

    /// Number of predictor columns $p$.
    #[inline]
    #[must_use]
    pub const fn ncols(&self) -> usize {
        self.ncols
    }

    /// Total number of observation rows absorbed via pushes and merges.
    #[inline]
    #[must_use]
    pub const fn n_obs(&self) -> usize {
        self.n_obs
    }

    /// Zero-copy view of the $p \times p$ upper-triangular factor $R$.
    #[inline]
    #[must_use]
    pub fn r_factor(&self) -> MatRef<'_, f64> {
        let p = self.ncols;
        let d = p + 1;
        match MatRef::from_strided_slice(&self.r_aug, p, p, d, 1) {
            Ok(v) => v,
            Err(_) => MatRef::from_strided_slice(&[], 0, 0, 1, 1)
                .unwrap_or_else(|_| ColRef::from_slice(&[]).as_mat()),
        }
    }

    /// Residual Euclidean norm $|\rho| = \|y - X \hat{\beta}\|_2$ when full-rank.
    #[inline]
    #[must_use]
    pub fn residual_norm(&self) -> f64 {
        let p = self.ncols;
        let d = p + 1;
        self.r_aug[p * d + p].abs()
    }

    /// Residual sum of squares $\text{RSS} = \rho^2 = \|y - X \hat{\beta}\|_2^2$.
    #[inline]
    #[must_use]
    pub fn rss(&self) -> f64 {
        let rho = self.residual_norm();
        rho * rho
    }

    /// Rotate `self.scratch[start_col..d]` into `self.r_aug` in place using overflow-safe Givens
    /// rotations.
    fn rotate_scratch_in_place(&mut self, start_col: usize) {
        let d = self.ncols + 1;
        for k in start_col..d {
            let vk = self.scratch[k];
            if vk == 0.0 {
                continue;
            }
            let row_k = &mut self.r_aug[k * d..(k + 1) * d];
            let (c, s, r_kk) = givens_rotation(row_k[k], vk);
            row_k[k] = r_kk;
            for j in (k + 1)..d {
                let r_kj = row_k[j];
                let vj = self.scratch[j];
                row_k[j] = c.mul_add(r_kj, s * vj);
                self.scratch[j] = c.mul_add(vj, -s * r_kj);
            }
        }
    }

    /// Push a single unweighted observation row `(x_row, y)` into the upper-triangular factor in
    /// $O(p^2)$ time with strictly `0` heap allocations.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`] if `x_row.len() != self.ncols()`, or
    /// [`Error::NonFiniteInput`] if `x_row` or `y` contains non-finite values.
    pub fn push_row(&mut self, x_row: &[f64], y: f64) -> Result<()> {
        let p = self.ncols;
        if x_row.len() != p {
            return Err(Error::DimensionMismatch {
                context: "GivensQrState::push_row x_row length".to_owned(),
                expected: p,
                actual: x_row.len(),
            });
        }
        validate_finite_slice_named("x_row", x_row)?;
        if !y.is_finite() {
            return Err(Error::NonFiniteInput {
                name: "y".to_owned(),
                index: 0,
            });
        }
        self.scratch[..p].copy_from_slice(x_row);
        self.scratch[p] = y;
        self.rotate_scratch_in_place(0);
        self.n_obs += 1;
        Ok(())
    }

    /// Push a single weighted observation row `(sqrt(w) * x_row, sqrt(w) * y)` with $w \ge 0$ in
    /// $O(p^2)$ time with strictly `0` heap allocations.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`] if `x_row.len() != self.ncols()`,
    /// [`Error::InvalidInput`] if `weight < 0.0`, or [`Error::NonFiniteInput`] if `x_row`, `y`,
    /// or `weight` is non-finite.
    pub fn push_weighted_row(&mut self, x_row: &[f64], y: f64, weight: f64) -> Result<()> {
        let p = self.ncols;
        if x_row.len() != p {
            return Err(Error::DimensionMismatch {
                context: "GivensQrState::push_weighted_row x_row length".to_owned(),
                expected: p,
                actual: x_row.len(),
            });
        }
        validate_finite_slice_named("x_row", x_row)?;
        if !y.is_finite() {
            return Err(Error::NonFiniteInput {
                name: "y".to_owned(),
                index: 0,
            });
        }
        if !weight.is_finite() {
            return Err(Error::NonFiniteInput {
                name: "weight".to_owned(),
                index: 0,
            });
        }
        if weight < 0.0 {
            return Err(Error::InvalidInput {
                detail: format!(
                    "GivensQrState::push_weighted_row weight must be >= 0, got {weight}"
                ),
            });
        }
        if weight == 0.0 {
            return Ok(());
        }
        let sw = weight.sqrt();
        for (dst, &xi) in self.scratch[..p].iter_mut().zip(x_row.iter()) {
            let scaled = sw * xi;
            if !scaled.is_finite() {
                return Err(Error::NumericalInstability {
                    detail: "GivensQrState::push_weighted_row scaled x_row overflowed f64"
                        .to_owned(),
                });
            }
            *dst = scaled;
        }
        let sy = sw * y;
        if !sy.is_finite() {
            return Err(Error::NumericalInstability {
                detail: "GivensQrState::push_weighted_row scaled y overflowed f64".to_owned(),
            });
        }
        self.scratch[p] = sy;
        self.rotate_scratch_in_place(0);
        self.n_obs += 1;
        Ok(())
    }

    /// Associatively merge `other`'s upper-triangular augmented factor into `self` in place via
    /// band-aware Givens rotations ($\approx \frac{2}{3} p^3$ flops, strictly `0` heap
    /// allocations).
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`] if `self.ncols() != other.ncols()`.
    pub fn merge_in_place(&mut self, other: &Self) -> Result<()> {
        if self.ncols != other.ncols {
            return Err(Error::DimensionMismatch {
                context: "GivensQrState::merge_in_place ncols".to_owned(),
                expected: self.ncols,
                actual: other.ncols,
            });
        }
        if other.n_obs == 0 {
            return Ok(());
        }
        let d = self.ncols + 1;
        for r in 0..d {
            let row_start = r * d;
            let mut any_nz = false;
            for j in r..d {
                let val = other.r_aug[row_start + j];
                self.scratch[j] = val;
                if val != 0.0 {
                    any_nz = true;
                }
            }
            if any_nz {
                self.rotate_scratch_in_place(r);
            }
        }
        self.n_obs = self.n_obs.saturating_add(other.n_obs);
        Ok(())
    }

    /// Return a new [`GivensQrState`] equal to the associative merge of `self` and `other`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`] if `self.ncols() != other.ncols()`.
    pub fn merge(&self, other: &Self) -> Result<Self> {
        let mut merged = self.clone();
        merged.merge_in_place(other)?;
        Ok(merged)
    }

    /// Solve $R \beta = z$ into `out` with strictly `0` heap allocations.
    ///
    /// Fails closed with [`Error::SingularMatrix`] if fewer than `p` observations have been
    /// absorbed or if any diagonal entry satisfies $|R_{jj}| \le \text{tol} \cdot \max_k |R_{kk}|$.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidInput`] if `tol < 0.0`, [`Error::NonFiniteInput`] if `tol` is
    /// non-finite, [`Error::DimensionMismatch`] if `out.len() != self.ncols()`,
    /// [`Error::SingularMatrix`] if rank-deficient, or [`Error::NumericalInstability`] on
    /// overflow.
    pub fn solve_ls_into(&self, tol: f64, mut out: ColMut<'_, f64>) -> Result<()> {
        validate_tolerance("tol", tol)?;
        let p = self.ncols;
        let d = p + 1;
        if out.len() != p {
            return Err(Error::DimensionMismatch {
                context: "GivensQrState::solve_ls_into out length".to_owned(),
                expected: p,
                actual: out.len(),
            });
        }
        if self.n_obs < p {
            return Err(Error::SingularMatrix {
                detail: format!(
                    "GivensQrState has only {} observation(s), fewer than ncols={p}",
                    self.n_obs
                ),
            });
        }

        let mut max_diag = 0.0_f64;
        for j in 0..p {
            let diag = self.r_aug[j * d + j].abs();
            if !diag.is_finite() {
                return Err(Error::NumericalInstability {
                    detail: format!("GivensQrState diagonal R[{j},{j}] is non-finite"),
                });
            }
            if diag > max_diag {
                max_diag = diag;
            }
        }
        if max_diag <= 0.0 {
            return Err(Error::SingularMatrix {
                detail: "GivensQrState R diagonal is identically zero".to_owned(),
            });
        }
        let thresh = tol * max_diag;
        for j in 0..p {
            let diag = self.r_aug[j * d + j].abs();
            if diag <= thresh {
                return Err(Error::SingularMatrix {
                    detail: format!(
                        "GivensQrState rank-deficient at column {j}: |R[{j},{j}]| = {diag:.3e} <= {thresh:.3e}"
                    ),
                });
            }
        }

        let out_slice = out.as_mut_slice();
        for (i, slot) in out_slice.iter_mut().enumerate() {
            *slot = self.r_aug[i * d + p];
        }
        let had_nonzero_z = out_slice.iter().any(|&v| v != 0.0);
        trsv_upper_in_place(self.r_factor(), out_slice)?;
        if out_slice.iter().any(|v| !v.is_finite()) {
            return Err(Error::NumericalInstability {
                detail: "GivensQrState::solve_ls_into produced non-finite solution".to_owned(),
            });
        }
        if had_nonzero_z && !out_slice.iter().any(|&v| v != 0.0) {
            return Err(Error::NumericalInstability {
                detail: "GivensQrState::solve_ls_into underflowed to zero".to_owned(),
            });
        }
        Ok(())
    }

    /// Solve $R \beta = z$ and return a newly allocated 64-byte aligned [`Col<f64>`].
    ///
    /// # Errors
    ///
    /// Propagates errors from [`Self::solve_ls_into`] or [`Error::AllocationFailed`].
    pub fn solve_ls(&self, tol: f64) -> Result<Col<f64>> {
        let mut out = Col::<f64>::try_zeros(self.ncols)?;
        self.solve_ls_into(tol, out.as_mut())?;
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use linearspan_blas::{gemm, gemv};
    use linearspan_core::{Col, Error, Mat, Par, Workspace, frobenius_norm, l2_norm};

    use super::{
        GivensQrState, SmallQr, WeightedMgsBasis, orthonormal_basis, weighted_mgs_project,
    };

    #[test]
    fn small_qr_recovers_exact_ols_handles_column_scaling_and_rejects_rank_deficiency() {
        let m = 40;
        let p = 5;
        // Columns spanning 12 orders of magnitude to verify column equilibration.
        let col_scales = [1.0, 1e6, 1e-6, 1e3, 1e-3];
        let a = Mat::from_fn(m, p, |i, j| {
            let t = (i as f64 + 1.0) / (m as f64);
            let base = if j == 0 {
                1.0
            } else {
                t.powi(j as i32) + 0.1 * ((i * (j + 2)) as f64).sin()
            };
            base * col_scales[j]
        });
        let beta_true = Col::from_slice(&[2.5, -1.5e-6, 3.2e6, -0.7e-3, 1.1e3]);
        let y_clean = gemv(a.as_ref(), beta_true.as_slice()).unwrap();

        let mut ws = Workspace::new();
        let mut out = Col::<f64>::zeros(p);
        SmallQr::solve_ls_into(
            a.as_ref(),
            y_clean.as_ref(),
            SmallQr::DEFAULT_RANK_TOL,
            out.as_mut(),
            &mut ws,
        )
        .unwrap();

        for j in 0..p {
            let rel = (out[j] - beta_true[j]).abs() / beta_true[j].abs().max(1.0);
            assert!(rel <= 1e-11, "col {j}: rel={rel:.3e}");
        }

        // Owned factor + reusable solve matches one-shot solve_ls_into.
        let qr = SmallQr::factor(a.as_ref(), SmallQr::DEFAULT_RANK_TOL).unwrap();
        let out2 = qr.solve_ls(y_clean.as_ref()).unwrap();
        for j in 0..p {
            assert!((out2[j] - out[j]).abs() <= 1e-13 * out[j].abs().max(1.0));
        }

        // Strict rank-deficiency rejection (col 2 = 2 * col 0 - 3 * col 1).
        let rank_def = Mat::from_fn(12, 3, |i, j| match j {
            0 => 1.0,
            1 => i as f64,
            _ => 2.0 - 3.0 * (i as f64),
        });
        let rhs_12 = Col::from_fn(12, |i| (i as f64) * 0.5);
        let mut out3 = Col::<f64>::zeros(3);
        assert!(matches!(
            SmallQr::solve_ls_into(
                rank_def.as_ref(),
                rhs_12.as_ref(),
                SmallQr::DEFAULT_RANK_TOL,
                out3.as_mut(),
                &mut ws,
            ),
            Err(Error::SingularMatrix { .. })
        ));
    }

    #[test]
    fn orthonormal_basis_produces_orthonormal_columns_and_truncates_rank_deficiency() {
        let m = 50;
        let n = 12;
        let a_full = Mat::from_fn(m, n, |i, j| {
            let t = (i as f64 + 0.5) / (m as f64);
            ((j as f64 + 1.0) * core::f64::consts::PI * t).sin()
                + 0.25 * (((i * (j + 2) + j * j) as f64) * 0.37).cos()
        });
        let q = orthonormal_basis(a_full.as_ref(), 1e-12).unwrap();
        assert_eq!(q.shape(), (m, n));

        // ||Q^T Q - I||_F <= 1e-13.
        let qtq = gemm(q.as_ref().transpose(), q.as_ref(), Par::Seq).unwrap();
        let eye_err = Mat::from_fn(n, n, |i, j| qtq[(i, j)] - if i == j { 1.0 } else { 0.0 });
        assert!(frobenius_norm(eye_err.as_ref()).unwrap() <= 1e-13);

        // ||A - Q (Q^T A)||_F / ||A||_F <= 1e-13.
        let qta = gemm(q.as_ref().transpose(), a_full.as_ref(), Par::Seq).unwrap();
        let proj = gemm(q.as_ref(), qta.as_ref(), Par::Seq).unwrap();
        let span_err = Mat::from_fn(m, n, |i, j| a_full[(i, j)] - proj[(i, j)]);
        assert!(
            frobenius_norm(span_err.as_ref()).unwrap() / frobenius_norm(a_full.as_ref()).unwrap()
                <= 1e-13
        );

        // Rank-3 matrix embedded in 30 x 6 (with 3 collinear columns) returns exactly 3 columns.
        let a_rank3 = Mat::from_fn(30, 6, |i, j| {
            let c0 = 1.0;
            let c1 = (i as f64) * 0.1;
            let c2 = ((i as f64) * 0.3).sin();
            match j {
                0 => c0,
                1 => c1,
                2 => c2,
                3 => 2.0 * c0 - c1,
                4 => c1 + 3.0 * c2,
                _ => 0.0,
            }
        });
        let q3 = orthonormal_basis(a_rank3.as_ref(), 1e-12).unwrap();
        assert_eq!(q3.shape(), (30, 3));
        let q3tq3 = gemm(q3.as_ref().transpose(), q3.as_ref(), Par::Seq).unwrap();
        let err3 = Mat::from_fn(3, 3, |i, j| q3tq3[(i, j)] - if i == j { 1.0 } else { 0.0 });
        assert!(frobenius_norm(err3.as_ref()).unwrap() <= 1e-14);

        // Zero matrix returns m x 0.
        let zeros = Mat::<f64>::zeros(8, 4);
        assert_eq!(
            orthonormal_basis(zeros.as_ref(), 1e-12).unwrap().shape(),
            (8, 0)
        );
    }

    #[test]
    fn weighted_mgs_enforces_weighted_orthogonality_and_idempotence() {
        let m = 35;
        let k = 4;
        // Include an exact collinear 4th column (col 3 = 2*col 0 - col 1).
        let x = Mat::from_fn(m, k, |i, j| {
            let c0 = 1.0;
            let c1 = (i as f64) * 0.2 - 3.0;
            let c2 = ((i as f64) * 0.35).cos();
            match j {
                0 => c0,
                1 => c1,
                2 => c2,
                _ => 2.0 * c0 - c1,
            }
        });
        let weights: Vec<f64> = (0..m).map(|i| 0.5 + ((i % 7) as f64) * 0.4).collect();
        let basis = WeightedMgsBasis::build(
            x.as_ref(),
            Some(&weights),
            WeightedMgsBasis::DEFAULT_REL_TOL,
        )
        .unwrap();
        assert_eq!(basis.rank(), 3);
        assert_eq!(basis.kept_columns(), &[0, 1, 2]);

        // Verify Q^T W Q == I_3 to <= 1e-14.
        let q = basis.basis();
        for a in 0..3 {
            for b in 0..3 {
                let mut dot_w = 0.0_f64;
                for i in 0..m {
                    dot_w += weights[i] * q[(i, a)] * q[(i, b)];
                }
                let expected = if a == b { 1.0 } else { 0.0 };
                assert!((dot_w - expected).abs() <= 1e-14);
            }
        }

        // Weighted projection residuals satisfy X^T W e == 0 and projection is idempotent.
        let y: Vec<f64> = (0..m)
            .map(|i| ((i * 5 + 1) as f64).sin() * 3.0 + 1.5)
            .collect();
        let resid = weighted_mgs_project(
            x.as_ref(),
            Some(&weights),
            &y,
            WeightedMgsBasis::DEFAULT_REL_TOL,
        )
        .unwrap();
        for j in 0..k {
            let mut xw_e = 0.0_f64;
            for i in 0..m {
                xw_e += weights[i] * x[(i, j)] * resid[i];
            }
            assert!(xw_e.abs() <= 1e-12, "col {j}: x^T W e = {xw_e:.3e}");
        }
        let resid2 = basis.project_residual(resid.as_slice()).unwrap();
        for i in 0..m {
            assert!((resid2[i] - resid[i]).abs() <= 1e-14);
        }
    }

    #[test]
    fn givens_qr_push_and_merge_match_batch_qr_to_1e_12() {
        let m = 80;
        let p = 6;
        let a = Mat::from_fn(m, p, |i, j| {
            if j == 0 {
                1.0
            } else {
                let t = ((i as f64) - 40.0) / 40.0;
                t.powi(j as i32) + 0.15 * ((i * (j + 1)) as f64).sin()
            }
        });
        let beta_true = Col::from_slice(&[1.2, -0.8, 0.45, -0.3, 0.2, 0.1]);
        let noise: Vec<f64> = (0..m).map(|i| 0.05 * ((i * 11 + 3) as f64).cos()).collect();
        let y_clean = gemv(a.as_ref(), beta_true.as_slice()).unwrap();
        let y = Col::from_fn(m, |i| y_clean[i] + noise[i]);

        // Batch reference via SmallQr.
        let mut ws = Workspace::new();
        let mut beta_batch = Col::<f64>::zeros(p);
        SmallQr::solve_ls_into(
            a.as_ref(),
            y.as_ref(),
            SmallQr::DEFAULT_RANK_TOL,
            beta_batch.as_mut(),
            &mut ws,
        )
        .unwrap();
        let fitted = gemv(a.as_ref(), beta_batch.as_slice()).unwrap();
        let true_resid: Vec<f64> = (0..m).map(|i| y[i] - fitted[i]).collect();
        let batch_rss = l2_norm(&true_resid).powi(2);

        // 1. Sequential push_row over all m rows.
        let mut seq_state = GivensQrState::new(p).unwrap();
        let mut row = vec![0.0_f64; p];
        for i in 0..m {
            for (j, slot) in row.iter_mut().enumerate() {
                *slot = a[(i, j)];
            }
            seq_state.push_row(&row, y[i]).unwrap();
        }
        assert_eq!(seq_state.n_obs(), m);
        let beta_seq = seq_state.solve_ls(1e-12).unwrap();
        for j in 0..p {
            assert!(
                (beta_seq[j] - beta_batch[j]).abs() <= 1e-12,
                "seq push mismatch at {j}: {} vs {}",
                beta_seq[j],
                beta_batch[j]
            );
        }
        assert!((seq_state.rss() - batch_rss).abs() <= 1e-12);

        // 2. Two-stack split & associative merge across 3 disjoint chunks.
        let mut s1 = GivensQrState::new(p).unwrap();
        let mut s2 = GivensQrState::new(p).unwrap();
        let mut s3 = GivensQrState::new(p).unwrap();
        for i in 0..m {
            for (j, slot) in row.iter_mut().enumerate() {
                *slot = a[(i, j)];
            }
            if i < 23 {
                s1.push_row(&row, y[i]).unwrap();
            } else if i < 57 {
                s2.push_row(&row, y[i]).unwrap();
            } else {
                s3.push_row(&row, y[i]).unwrap();
            }
        }
        let mut merged = s1.merge(&s2).unwrap();
        merged.merge_in_place(&s3).unwrap();
        assert_eq!(merged.n_obs(), m);
        let beta_merged = merged.solve_ls(1e-12).unwrap();
        for j in 0..p {
            assert!(
                (beta_merged[j] - beta_batch[j]).abs() <= 1e-12,
                "merged mismatch at {j}: {} vs {}",
                beta_merged[j],
                beta_batch[j]
            );
        }
        assert!((merged.rss() - batch_rss).abs() <= 1e-12);
    }

    #[test]
    fn qr_small_extreme_scales_subnormals_and_fail_closed_underflow() {
        // 1. Near-f64::MAX well-conditioned rank-2 matrix (`1e308` columns).
        let a_max = Mat::from_row_major_slice(
            &[
                1e308, 0.0, //
                1e308, 1e308, //
                1e308, -1e308, //
                1e308, 0.5e308,
            ],
            4,
            2,
        )
        .unwrap();
        let b_max = Col::from_slice(&[0.5e308, 0.0, 1.0e308, 0.25e308]); // x_true = [0.5, -0.5]
        let mut ws = Workspace::new();
        let mut out_max = Col::<f64>::zeros(2);
        SmallQr::solve_ls_into(
            a_max.as_ref(),
            b_max.as_ref(),
            SmallQr::DEFAULT_RANK_TOL,
            out_max.as_mut(),
            &mut ws,
        )
        .unwrap();
        assert!((out_max[0] - 0.5).abs() <= 1e-14);
        assert!((out_max[1] + 0.5).abs() <= 1e-14);

        let qr_max = SmallQr::factor(a_max.as_ref(), SmallQr::DEFAULT_RANK_TOL).unwrap();
        let out_max2 = qr_max.solve_ls(b_max.as_ref()).unwrap();
        assert!((out_max2[0] - 0.5).abs() <= 1e-14);
        assert!((out_max2[1] + 0.5).abs() <= 1e-14);

        // `orthonormal_basis` handles both `1e308` and deep subnormals (`f64::from_bits(1)`).
        let q_max = orthonormal_basis(a_max.as_ref(), 1e-12).unwrap();
        assert_eq!(q_max.shape(), (4, 2));
        let qtq_max = gemm(q_max.as_ref().transpose(), q_max.as_ref(), Par::Seq).unwrap();
        for i in 0..2 {
            for j in 0..2 {
                let exp = if i == j { 1.0 } else { 0.0 };
                assert!((qtq_max[(i, j)] - exp).abs() <= 1e-14);
            }
        }

        let s = f64::from_bits(1);
        let a_sub = Mat::from_row_major_slice(
            &[
                s,
                0.0, //
                s,
                s, //
                s,
                -s, //
                s,
                2.0 * s,
            ],
            4,
            2,
        )
        .unwrap();
        let q_sub = orthonormal_basis(a_sub.as_ref(), 1e-12).unwrap();
        assert_eq!(q_sub.shape(), (4, 2));
        let qtq_sub = gemm(q_sub.as_ref().transpose(), q_sub.as_ref(), Par::Seq).unwrap();
        for i in 0..2 {
            for j in 0..2 {
                let exp = if i == j { 1.0 } else { 0.0 };
                assert!((qtq_sub[(i, j)] - exp).abs() <= 1e-14);
            }
        }

        // `WeightedMgsBasis` preserves full rank 2 on `1e308` columns (never silently drops).
        let mgs_max =
            WeightedMgsBasis::build(a_max.as_ref(), None, WeightedMgsBasis::DEFAULT_REL_TOL)
                .unwrap();
        assert_eq!(mgs_max.rank(), 2);
        assert_eq!(mgs_max.kept_columns(), &[0, 1]);

        // 2. Unrepresentable underflow fails closed in `SmallQr` (both paths), while genuine
        // zero least-squares (`b` orthogonal to `col(A)`) returns `Ok([0.0, 0.0])`.
        let a_huge = Mat::from_row_major_slice(&[1e300, 0.0, 0.0, 1e300], 2, 2).unwrap();
        let b_tiny = Col::from_slice(&[1e-300, -1e-300]);
        assert!(matches!(
            SmallQr::solve_ls_into(
                a_huge.as_ref(),
                b_tiny.as_ref(),
                SmallQr::DEFAULT_RANK_TOL,
                out_max.as_mut(),
                &mut ws,
            ),
            Err(Error::NumericalInstability { .. })
        ));
        let qr_huge = SmallQr::factor(a_huge.as_ref(), SmallQr::DEFAULT_RANK_TOL).unwrap();
        assert!(matches!(
            qr_huge.solve_ls(b_tiny.as_ref()),
            Err(Error::NumericalInstability { .. })
        ));

        let a_ortho = Mat::from_row_major_slice(&[1.0, 0.0, 0.0, 1.0, 0.0, 0.0], 3, 2).unwrap();
        let b_perp = Col::from_slice(&[0.0, 0.0, 5.0]);
        SmallQr::solve_ls_into(
            a_ortho.as_ref(),
            b_perp.as_ref(),
            SmallQr::DEFAULT_RANK_TOL,
            out_max.as_mut(),
            &mut ws,
        )
        .unwrap();
        assert_eq!(out_max.as_slice(), &[0.0, 0.0]);

        // 3. `GivensQrState::push_weighted_row` overflow fails closed atomically without mutating
        // state, and `solve_ls_into` fails closed on unrepresentable underflow.
        let mut g_ovf = GivensQrState::new(2).unwrap();
        assert!(matches!(
            g_ovf.push_weighted_row(&[1e200, 1.0], 1.0, 1e300),
            Err(Error::NumericalInstability { .. })
        ));
        assert_eq!(g_ovf.n_obs(), 0);

        let mut g_udf = GivensQrState::new(2).unwrap();
        g_udf.push_row(&[1e300, 0.0], 1e-300).unwrap();
        g_udf.push_row(&[0.0, 1e300], -1e-300).unwrap();
        assert!(matches!(
            g_udf.solve_ls(1e-12),
            Err(Error::NumericalInstability { .. })
        ));
    }
}
