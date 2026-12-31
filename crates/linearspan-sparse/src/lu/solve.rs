//! Direct, transposed, and blocked multi-RHS triangular solves for [`SparseLu`],
//! with zero-allocation `Workspace` staging and cold wide-exponent fallback.

use linearspan_blas::blas1::with_fma;
use linearspan_core::arena::with_tls_workspace;
use linearspan_core::norm::{pow2_exponent, scale_by_pow2_exp};
use linearspan_core::{Error, Mat, MatMut, MatRef, Result, Workspace, validate_finite_mat_named};

use crate::equilibration::needs_scaling;
use crate::{filled_vec, validate_finite_slice};

use super::SparseLu;

const SAFE_INTERMEDIATE_LO: f64 = f64::from_bits((1023_u64 - 448) << 52);
const SAFE_INTERMEDIATE_HI: f64 = f64::from_bits((1023_u64 + 448) << 52);

#[inline(always)]
fn in_safe_window(v: f64) -> bool {
    if v == 0.0 {
        return true;
    }
    let a = v.abs();
    (SAFE_INTERMEDIATE_LO..=SAFE_INTERMEDIATE_HI).contains(&a)
}

#[inline(always)]
fn sf_from_f64(v: f64, extra_exp: i64) -> (f64, i64) {
    if v == 0.0 {
        return (0.0, 0);
    }
    let ev = pow2_exponent(v);
    (scale_by_pow2_exp(v, -ev), i64::from(ev) + extra_exp)
}

#[inline(always)]
fn sf_norm(m: f64, e: i64) -> (f64, i64) {
    if m == 0.0 {
        return (0.0, 0);
    }
    let ev = pow2_exponent(m);
    (scale_by_pow2_exp(m, -ev), e + i64::from(ev))
}

#[inline(always)]
fn sf_sub_prod(acc_m: f64, acc_e: i64, coeff: f64, x_m: f64, x_e: i64) -> (f64, i64) {
    if coeff == 0.0 || x_m == 0.0 {
        return (acc_m, acc_e);
    }
    let (cm, ce) = sf_from_f64(coeff, 0);
    let mut pm = -cm * x_m;
    let mut pe = ce + x_e;
    if pm.abs() >= 2.0 {
        pm *= 0.5;
        pe += 1;
    }
    if acc_m == 0.0 {
        return (pm, pe);
    }
    let diff = acc_e - pe;
    if diff > 60 {
        return (acc_m, acc_e);
    }
    if diff < -60 {
        return (pm, pe);
    }
    if diff >= 0 {
        sf_norm(acc_m + scale_by_pow2_exp(pm, -(diff as i32)), acc_e)
    } else {
        sf_norm(pm + scale_by_pow2_exp(acc_m, diff as i32), pe)
    }
}

#[inline(always)]
fn sf_div_f64(m: f64, e: i64, denom: f64) -> (f64, i64) {
    if m == 0.0 {
        return (0.0, 0);
    }
    let (dm, de) = sf_from_f64(denom, 0);
    sf_norm(m / dm, e - de)
}

#[inline(always)]
fn sf_restore(m: f64, e: i64, extra_exp: i64) -> Result<f64> {
    if m == 0.0 {
        return Ok(0.0);
    }
    let total_e = e + extra_exp;
    if total_e > 1023 {
        return Err(Error::NumericalInstability {
            detail: "SparseLu solution component overflowed binary64 range".to_owned(),
        });
    }
    if total_e < -1075 {
        return Ok(0.0_f64.copysign(m));
    }
    let v = scale_by_pow2_exp(m, total_e as i32);
    if !v.is_finite() {
        return Err(Error::NumericalInstability {
            detail: "SparseLu solution component overflowed binary64 range".to_owned(),
        });
    }
    Ok(v)
}

#[inline]
fn col_has_nonzero(rhs: MatRef<'_, f64>, col: usize) -> bool {
    let n = rhs.nrows();
    if let Some((data, cs)) = rhs.try_strided_col_major() {
        return data[col * cs..col * cs + n].iter().any(|&v| v != 0.0);
    }
    for i in 0..n {
        if rhs[(i, col)] != 0.0 {
            return true;
        }
    }
    false
}

#[inline]
fn strip_needs_scaling(rhs: MatRef<'_, f64>, col_off: usize, width: usize) -> bool {
    let n = rhs.nrows();
    if let Some((data, cs)) = rhs.try_strided_col_major() {
        for r in 0..width {
            let start = (col_off + r) * cs;
            if needs_scaling(&data[start..start + n]) {
                return true;
            }
        }
        return false;
    }
    if let Some((data, rs)) = rhs.try_strided_row_major() {
        for i in 0..n {
            let start = i * rs + col_off;
            if needs_scaling(&data[start..start + width]) {
                return true;
            }
        }
        return false;
    }
    const FIRST: u32 = (1023 - 400) as u32;
    for r in 0..width {
        let col = col_off + r;
        for i in 0..n {
            let v = rhs[(i, col)];
            let exp = (v.abs().to_bits() >> 52) as u32;
            if v != 0.0 && exp.wrapping_sub(FIRST) > 800 {
                return true;
            }
        }
    }
    false
}

impl SparseLu {
    #[inline(always)]
    fn row_exp_at(&self, orig: usize) -> i32 {
        if self.scaled { self.row_exps[orig] } else { 0 }
    }

    #[inline(always)]
    fn col_exp_at(&self, orig: usize) -> i32 {
        if self.scaled { self.col_exps[orig] } else { 0 }
    }

    /// Solve $L y = w$ and $U z = y$ in place for a single right-hand side inside `with_fma`.
    #[inline(always)]
    fn solve_lu_in_place(&self, w: &mut [f64]) {
        let n = self.symbolic.inner.n;
        with_fma(
            #[inline(always)]
            || {
                for j in 0..n {
                    let yj = w[j];
                    if yj != 0.0 {
                        let start = self.l_col_ptr[j];
                        let end = self.l_col_ptr[j + 1];
                        for (&i, &lij) in self.l_row_idx[start..end]
                            .iter()
                            .zip(&self.l_values[start..end])
                        {
                            w[i as usize] = (-lij).mul_add(yj, w[i as usize]);
                        }
                    }
                }
                for k in (0..n).rev() {
                    let zk = w[k] / self.u_diag[k];
                    w[k] = zk;
                    if zk != 0.0 {
                        let start = self.u_col_ptr[k];
                        let end = self.u_col_ptr[k + 1];
                        for (&j, &ujk) in self.u_row_idx[start..end]
                            .iter()
                            .zip(&self.u_values[start..end])
                        {
                            w[j as usize] = (-ujk).mul_add(zk, w[j as usize]);
                        }
                    }
                }
            },
        );
    }

    /// Solve $U^\top y = w$ and $L^\top z = y$ in place for a single right-hand side inside `with_fma`.
    #[inline(always)]
    fn solve_lu_t_in_place(&self, w: &mut [f64]) {
        let n = self.symbolic.inner.n;
        with_fma(
            #[inline(always)]
            || {
                for k in 0..n {
                    let mut sum = w[k];
                    let start = self.u_col_ptr[k];
                    let end = self.u_col_ptr[k + 1];
                    for (&j, &ujk) in self.u_row_idx[start..end]
                        .iter()
                        .zip(&self.u_values[start..end])
                    {
                        sum = (-ujk).mul_add(w[j as usize], sum);
                    }
                    w[k] = sum / self.u_diag[k];
                }
                for j in (0..n).rev() {
                    let mut sum = w[j];
                    let start = self.l_col_ptr[j];
                    let end = self.l_col_ptr[j + 1];
                    for (&i, &lij) in self.l_row_idx[start..end]
                        .iter()
                        .zip(&self.l_values[start..end])
                    {
                        sum = (-lij).mul_add(w[i as usize], sum);
                    }
                    w[j] = sum;
                }
            },
        );
    }

    /// Solve $L Y = W$ and $U Z = Y$ in place for a strip of `R` right-hand sides inside `with_fma`.
    #[inline(always)]
    fn solve_lu_strip_in_place<const R: usize>(&self, w: &mut [[f64; R]]) {
        let n = self.symbolic.inner.n;
        with_fma(
            #[inline(always)]
            || {
                for j in 0..n {
                    let yj = w[j];
                    if yj.iter().any(|&v| v != 0.0) {
                        let start = self.l_col_ptr[j];
                        let end = self.l_col_ptr[j + 1];
                        for (&i, &lij) in self.l_row_idx[start..end]
                            .iter()
                            .zip(&self.l_values[start..end])
                        {
                            let dst = &mut w[i as usize];
                            for (d, &y) in dst.iter_mut().zip(&yj) {
                                *d = (-lij).mul_add(y, *d);
                            }
                        }
                    }
                }
                for k in (0..n).rev() {
                    let diag = self.u_diag[k];
                    let mut zk = w[k];
                    for slot in &mut zk {
                        *slot /= diag;
                    }
                    w[k] = zk;
                    if zk.iter().any(|&v| v != 0.0) {
                        let start = self.u_col_ptr[k];
                        let end = self.u_col_ptr[k + 1];
                        for (&j, &ujk) in self.u_row_idx[start..end]
                            .iter()
                            .zip(&self.u_values[start..end])
                        {
                            let dst = &mut w[j as usize];
                            for (d, &z) in dst.iter_mut().zip(&zk) {
                                *d = (-ujk).mul_add(z, *d);
                            }
                        }
                    }
                }
            },
        );
    }

    /// Attempt Tier-B common-shift scaled solve writing restored values in permuted order
    /// into `w`. Returns `Ok(true)` if `w` holds the validated restored solution, or `Ok(false)`
    /// if the caller should fall back to Tier-C wide-exponent arithmetic.
    fn try_solve_common_shift<const TRANSPOSE: bool>(
        &self,
        rhs_at: impl Fn(usize) -> f64,
        w: &mut [f64],
    ) -> bool {
        let col_perm = &self.symbolic.inner.col_perm;
        let in_perm = if TRANSPOSE { col_perm } else { &self.row_perm };
        let out_perm = if TRANSPOSE { &self.row_perm } else { col_perm };

        let mut min_exp = i64::MAX;
        let mut max_exp = i64::MIN;
        for &orig in in_perm {
            let v = rhs_at(orig);
            if v != 0.0 {
                let in_e = if TRANSPOSE {
                    self.col_exp_at(orig)
                } else {
                    self.row_exp_at(orig)
                };
                let eff = i64::from(pow2_exponent(v)) + i64::from(in_e);
                min_exp = min_exp.min(eff);
                max_exp = max_exp.max(eff);
            }
        }
        if max_exp == i64::MIN {
            w.fill(0.0);
            return true;
        }
        if max_exp - min_exp >= 53 {
            return false;
        }

        let shift = -((min_exp + max_exp).div_euclid(2));
        for (dst, &orig) in w.iter_mut().zip(in_perm) {
            let v = rhs_at(orig);
            if v == 0.0 {
                *dst = 0.0;
            } else {
                let in_e = if TRANSPOSE {
                    self.col_exp_at(orig)
                } else {
                    self.row_exp_at(orig)
                };
                let total_in = i64::from(in_e) + shift;
                *dst = scale_by_pow2_exp(v, total_in as i32);
            }
        }

        if TRANSPOSE {
            self.solve_lu_t_in_place(w);
        } else {
            self.solve_lu_in_place(w);
        }

        if !w.iter().all(|&v| in_safe_window(v)) {
            return false;
        }

        let mut any_nonzero = false;
        for (slot, &dest) in w.iter_mut().zip(out_perm) {
            let v = *slot;
            if v == 0.0 {
                continue;
            }
            let out_e = if TRANSPOSE {
                self.row_exp_at(dest)
            } else {
                self.col_exp_at(dest)
            };
            let restore_shift = i64::from(out_e) - shift;
            if restore_shift > 2098 {
                return false;
            }
            let restored = if restore_shift < -2098 {
                0.0_f64.copysign(v)
            } else {
                scale_by_pow2_exp(v, restore_shift as i32)
            };
            if !restored.is_finite() {
                return false;
            }
            *slot = restored;
            if restored != 0.0 {
                any_nonzero = true;
            }
        }
        any_nonzero
    }

    /// Cold Tier-C wide-exponent `(mant, exp)` triangular solve writing validated, restored
    /// values in `out_perm` order into `w_mant` with strictly zero heap allocations.
    #[cold]
    #[inline(never)]
    fn solve_wide_in_workspace<const TRANSPOSE: bool>(
        &self,
        rhs_at: impl Fn(usize) -> f64,
        w_mant: &mut [f64],
        w_exp: &mut [i64],
    ) -> Result<()> {
        let n = self.symbolic.inner.n;
        let col_perm = &self.symbolic.inner.col_perm;
        let in_perm = if TRANSPOSE { col_perm } else { &self.row_perm };
        let out_perm = if TRANSPOSE { &self.row_perm } else { col_perm };

        for k in 0..n {
            let orig = in_perm[k];
            let in_e = if TRANSPOSE {
                self.col_exp_at(orig)
            } else {
                self.row_exp_at(orig)
            };
            let (m, e) = sf_from_f64(rhs_at(orig), i64::from(in_e));
            w_mant[k] = m;
            w_exp[k] = e;
        }

        if TRANSPOSE {
            for k in 0..n {
                let mut sm = w_mant[k];
                let mut se = w_exp[k];
                let start = self.u_col_ptr[k];
                let end = self.u_col_ptr[k + 1];
                for (&j, &ujk) in self.u_row_idx[start..end]
                    .iter()
                    .zip(&self.u_values[start..end])
                {
                    let ji = j as usize;
                    (sm, se) = sf_sub_prod(sm, se, ujk, w_mant[ji], w_exp[ji]);
                }
                let (qm, qe) = sf_div_f64(sm, se, self.u_diag[k]);
                w_mant[k] = qm;
                w_exp[k] = qe;
            }
            for j in (0..n).rev() {
                let mut sm = w_mant[j];
                let mut se = w_exp[j];
                let start = self.l_col_ptr[j];
                let end = self.l_col_ptr[j + 1];
                for (&i, &lij) in self.l_row_idx[start..end]
                    .iter()
                    .zip(&self.l_values[start..end])
                {
                    let ii = i as usize;
                    (sm, se) = sf_sub_prod(sm, se, lij, w_mant[ii], w_exp[ii]);
                }
                w_mant[j] = sm;
                w_exp[j] = se;
            }
        } else {
            for j in 0..n {
                let ym = w_mant[j];
                if ym != 0.0 {
                    let ye = w_exp[j];
                    let start = self.l_col_ptr[j];
                    let end = self.l_col_ptr[j + 1];
                    for (&i, &lij) in self.l_row_idx[start..end]
                        .iter()
                        .zip(&self.l_values[start..end])
                    {
                        let ii = i as usize;
                        let (nm, ne) = sf_sub_prod(w_mant[ii], w_exp[ii], lij, ym, ye);
                        w_mant[ii] = nm;
                        w_exp[ii] = ne;
                    }
                }
            }
            for k in (0..n).rev() {
                let (zm, ze) = sf_div_f64(w_mant[k], w_exp[k], self.u_diag[k]);
                w_mant[k] = zm;
                w_exp[k] = ze;
                if zm != 0.0 {
                    let start = self.u_col_ptr[k];
                    let end = self.u_col_ptr[k + 1];
                    for (&j, &ujk) in self.u_row_idx[start..end]
                        .iter()
                        .zip(&self.u_values[start..end])
                    {
                        let ji = j as usize;
                        let (nm, ne) = sf_sub_prod(w_mant[ji], w_exp[ji], ujk, zm, ze);
                        w_mant[ji] = nm;
                        w_exp[ji] = ne;
                    }
                }
            }
        }

        let mut any_nonzero = false;
        for k in 0..n {
            let dest = out_perm[k];
            let out_e = if TRANSPOSE {
                self.row_exp_at(dest)
            } else {
                self.col_exp_at(dest)
            };
            let v = sf_restore(w_mant[k], w_exp[k], i64::from(out_e))?;
            w_mant[k] = v;
            if v != 0.0 {
                any_nonzero = true;
            }
        }
        if !any_nonzero {
            return Err(Error::NumericalInstability {
                detail: "SparseLu solution underflowed completely to zero for nonzero RHS"
                    .to_owned(),
            });
        }
        Ok(())
    }

    fn solve_single_impl<const TRANSPOSE: bool>(
        &self,
        rhs: &[f64],
        out: &mut [f64],
        ws: &mut Workspace,
    ) -> Result<()> {
        self.ensure_valid()?;
        let n = self.symbolic.inner.n;
        if rhs.len() != n {
            return Err(Error::DimensionMismatch {
                context: "SparseLu right-hand side length".to_owned(),
                expected: n,
                actual: rhs.len(),
            });
        }
        if out.len() != n {
            return Err(Error::DimensionMismatch {
                context: "SparseLu output buffer length".to_owned(),
                expected: n,
                actual: out.len(),
            });
        }
        validate_finite_slice(rhs, "rhs")?;
        if n == 0 {
            return Ok(());
        }
        if rhs.iter().all(|&v| v == 0.0) {
            out.fill(0.0);
            return Ok(());
        }

        let req = self.solve_workspace_bytes()?;
        let frame = ws.try_scope(req)?;
        let (w, frame) = frame.try_alloc::<f64>(n)?;
        let (w_exp, _) = frame.try_alloc::<i64>(n)?;

        let col_perm = &self.symbolic.inner.col_perm;
        let in_perm = if TRANSPOSE { col_perm } else { &self.row_perm };
        let out_perm = if TRANSPOSE { &self.row_perm } else { col_perm };
        let use_scale = self.scaled || needs_scaling(rhs);

        if !use_scale {
            for (dst, &orig) in w.iter_mut().zip(in_perm) {
                *dst = rhs[orig];
            }
            if TRANSPOSE {
                self.solve_lu_t_in_place(w);
            } else {
                self.solve_lu_in_place(w);
            }
            let ok = w.iter().all(|v| v.is_finite()) && w.iter().any(|&v| v != 0.0);
            if !ok {
                self.solve_wide_in_workspace::<TRANSPOSE>(|i| rhs[i], w, w_exp)?;
            }
        } else if !self.try_solve_common_shift::<TRANSPOSE>(|i| rhs[i], w) {
            self.solve_wide_in_workspace::<TRANSPOSE>(|i| rhs[i], w, w_exp)?;
        }

        for (&val, &dest) in w.iter().zip(out_perm) {
            out[dest] = val;
        }
        Ok(())
    }

    /// Solve $A x = b$ for a single right-hand side `rhs`, returning an owned `Vec<f64>`.
    ///
    /// # Errors
    ///
    /// Propagates all validation, allocation, and numerical errors from [`Self::solve_into`].
    pub fn solve(&self, rhs: &[f64]) -> Result<Vec<f64>> {
        self.ensure_valid()?;
        let n = self.dim();
        if rhs.len() != n {
            return Err(Error::DimensionMismatch {
                context: "SparseLu right-hand side length".to_owned(),
                expected: n,
                actual: rhs.len(),
            });
        }
        validate_finite_slice(rhs, "rhs")?;
        let mut out = filled_vec(n, 0.0_f64)?;
        with_tls_workspace(|ws| self.solve_into(rhs, &mut out, ws))?;
        Ok(out)
    }

    /// Solve the transposed system $A^\top x = b$ for a single right-hand side `rhs`,
    /// returning an owned `Vec<f64>`.
    ///
    /// # Errors
    ///
    /// Propagates all validation, allocation, and numerical errors from
    /// [`Self::solve_transpose_into`].
    pub fn solve_transpose(&self, rhs: &[f64]) -> Result<Vec<f64>> {
        self.ensure_valid()?;
        let n = self.dim();
        if rhs.len() != n {
            return Err(Error::DimensionMismatch {
                context: "SparseLu right-hand side length".to_owned(),
                expected: n,
                actual: rhs.len(),
            });
        }
        validate_finite_slice(rhs, "rhs")?;
        let mut out = filled_vec(n, 0.0_f64)?;
        with_tls_workspace(|ws| self.solve_transpose_into(rhs, &mut out, ws))?;
        Ok(out)
    }

    /// Solve $A X = B$ for multiple right-hand sides `rhs` ($n \times k$), returning an owned
    /// column-major [`Mat<f64>`].
    ///
    /// # Errors
    ///
    /// Propagates all validation, allocation, and numerical errors from [`Self::solve_mat_into`].
    pub fn solve_mat(&self, rhs: MatRef<'_, f64>) -> Result<Mat<f64>> {
        self.ensure_valid()?;
        let n = self.dim();
        if rhs.nrows() != n {
            return Err(Error::DimensionMismatch {
                context: "SparseLu::solve_mat right-hand side row count".to_owned(),
                expected: n,
                actual: rhs.nrows(),
            });
        }
        validate_finite_mat_named("rhs", rhs)?;
        let mut out = Mat::try_zeros(n, rhs.ncols())?;
        with_tls_workspace(|ws| self.solve_mat_into(rhs, out.as_mut(), ws))?;
        Ok(out)
    }

    /// Solve $A x = b$ into `out` using `ws`, performing **strictly `0` heap allocations** once
    /// `ws` holds at least [`super::SymbolicSparseLu::solve_workspace_bytes`] bytes.
    ///
    /// Leaves `out` completely unmodified on any validation, overflow, or whole-vector underflow
    /// error.
    ///
    /// # Errors
    ///
    /// Returns:
    /// - [`Error::InvalidInput`] if this factor was invalidated by a failed
    ///   [`Self::refactor_into`],
    /// - [`Error::DimensionMismatch`] if `rhs.len() != self.dim()` or `out.len() != self.dim()`,
    /// - [`Error::NonFiniteInput`] if `rhs` contains `NaN` or infinite values,
    /// - [`Error::AllocationFailed`] if `ws` must grow and allocation fails, or
    /// - [`Error::NumericalInstability`] if solution restoration overflows or underflows
    ///   completely to zero for a nonzero right-hand side.
    pub fn solve_into(&self, rhs: &[f64], out: &mut [f64], ws: &mut Workspace) -> Result<()> {
        self.solve_single_impl::<false>(rhs, out, ws)
    }

    /// Solve $A^\top x = b$ into `out` using `ws`, performing **strictly `0` heap allocations**
    /// once `ws` holds at least [`super::SymbolicSparseLu::solve_workspace_bytes`] bytes.
    ///
    /// Leaves `out` completely unmodified on any validation, overflow, or whole-vector underflow
    /// error.
    ///
    /// # Errors
    ///
    /// Returns:
    /// - [`Error::InvalidInput`] if this factor was invalidated by a failed
    ///   [`Self::refactor_into`],
    /// - [`Error::DimensionMismatch`] if `rhs.len() != self.dim()` or `out.len() != self.dim()`,
    /// - [`Error::NonFiniteInput`] if `rhs` contains `NaN` or infinite values,
    /// - [`Error::AllocationFailed`] if `ws` must grow and allocation fails, or
    /// - [`Error::NumericalInstability`] if solution restoration overflows or underflows
    ///   completely to zero for a nonzero right-hand side.
    pub fn solve_transpose_into(
        &self,
        rhs: &[f64],
        out: &mut [f64],
        ws: &mut Workspace,
    ) -> Result<()> {
        self.solve_single_impl::<true>(rhs, out, ws)
    }

    /// Solve $A X = B$ across arbitrary strided [`MatRef`] / [`MatMut`] layouts into `out` using
    /// `ws`, performing **strictly `0` heap allocations** once `ws` holds at least
    /// [`super::SymbolicSparseLu::solve_mat_workspace_bytes`]`(rhs.ncols())` bytes.
    ///
    /// Stages all columns in `ws` before committing so `out` is left completely unmodified if
    /// any column encounters a validation, overflow, or whole-vector underflow error.
    ///
    /// # Errors
    ///
    /// Returns:
    /// - [`Error::InvalidInput`] if this factor was invalidated by a failed
    ///   [`Self::refactor_into`],
    /// - [`Error::DimensionMismatch`] if `rhs.nrows() != self.dim()`,
    ///   `out.nrows() != self.dim()`, or `out.ncols() != rhs.ncols()`,
    /// - [`Error::NonFiniteInput`] if `rhs` contains `NaN` or infinite values,
    /// - [`Error::AllocationFailed`] if `ws` must grow and allocation fails, or
    /// - [`Error::NumericalInstability`] if any column overflows or underflows completely to zero
    ///   for a nonzero right-hand side.
    pub fn solve_mat_into(
        &self,
        rhs: MatRef<'_, f64>,
        mut out: MatMut<'_, f64>,
        ws: &mut Workspace,
    ) -> Result<()> {
        self.ensure_valid()?;
        let n = self.symbolic.inner.n;
        let nrhs = rhs.ncols();

        if rhs.nrows() != n {
            return Err(Error::DimensionMismatch {
                context: "SparseLu::solve_mat_into right-hand side row count".to_owned(),
                expected: n,
                actual: rhs.nrows(),
            });
        }
        if out.nrows() != n {
            return Err(Error::DimensionMismatch {
                context: "SparseLu::solve_mat_into output row count".to_owned(),
                expected: n,
                actual: out.nrows(),
            });
        }
        if out.ncols() != nrhs {
            return Err(Error::DimensionMismatch {
                context: "SparseLu::solve_mat_into output column count".to_owned(),
                expected: nrhs,
                actual: out.ncols(),
            });
        }
        validate_finite_mat_named("rhs", rhs)?;
        if n == 0 || nrhs == 0 {
            return Ok(());
        }

        let req = self.solve_mat_workspace_bytes(nrhs)?;
        let frame = ws.try_scope(req)?;
        let (w_all, frame) = frame.try_alloc::<f64>(n * nrhs)?;
        let (w_mant, frame) = frame.try_alloc::<f64>(n)?;
        let (w_exp, _) = frame.try_alloc::<i64>(n)?;

        // Stage and validate every column strip inside `w_all` before modifying `out`.
        let mut col_off = 0_usize;
        while nrhs - col_off >= 8 {
            let strip = &mut w_all[col_off * n..(col_off + 8) * n];
            self.solve_rhs_strip::<8>(rhs, col_off, strip, w_mant, w_exp)?;
            col_off += 8;
        }
        if nrhs - col_off >= 4 {
            let strip = &mut w_all[col_off * n..(col_off + 4) * n];
            self.solve_rhs_strip::<4>(rhs, col_off, strip, w_mant, w_exp)?;
            col_off += 4;
        }
        while col_off < nrhs {
            let strip = &mut w_all[col_off * n..(col_off + 1) * n];
            self.solve_rhs_strip::<1>(rhs, col_off, strip, w_mant, w_exp)?;
            col_off += 1;
        }

        // All columns succeeded; commit unpermuted results atomically to `out`.
        let mut commit_off = 0_usize;
        while nrhs - commit_off >= 8 {
            let strip = &w_all[commit_off * n..(commit_off + 8) * n];
            self.commit_rhs_strip::<8>(strip, &mut out, commit_off);
            commit_off += 8;
        }
        if nrhs - commit_off >= 4 {
            let strip = &w_all[commit_off * n..(commit_off + 4) * n];
            self.commit_rhs_strip::<4>(strip, &mut out, commit_off);
            commit_off += 4;
        }
        while commit_off < nrhs {
            let strip = &w_all[commit_off * n..(commit_off + 1) * n];
            self.commit_rhs_strip::<1>(strip, &mut out, commit_off);
            commit_off += 1;
        }
        Ok(())
    }

    fn solve_rhs_strip<const R: usize>(
        &self,
        rhs: MatRef<'_, f64>,
        col_off: usize,
        strip_flat: &mut [f64],
        w_mant: &mut [f64],
        w_exp: &mut [i64],
    ) -> Result<()> {
        let w_strip = strip_flat.as_chunks_mut::<R>().0;
        let use_scale = self.scaled || strip_needs_scaling(rhs, col_off, R);

        if !use_scale {
            self.load_permuted_strip::<R>(rhs, col_off, w_strip);
            self.solve_lu_strip_in_place::<R>(w_strip);

            for r in 0..R {
                let mut all_finite = true;
                let mut any_nonzero = false;
                for row in w_strip.iter() {
                    let v = row[r];
                    all_finite &= v.is_finite();
                    any_nonzero |= v != 0.0;
                }
                if !all_finite || (!any_nonzero && col_has_nonzero(rhs, col_off + r)) {
                    let col = col_off + r;
                    self.solve_wide_in_workspace::<false>(|i| rhs[(i, col)], w_mant, w_exp)?;
                    for (row, &val) in w_strip.iter_mut().zip(w_mant.iter()) {
                        row[r] = val;
                    }
                }
            }
            return Ok(());
        }

        for r in 0..R {
            let col = col_off + r;
            if !col_has_nonzero(rhs, col) {
                for row in w_strip.iter_mut() {
                    row[r] = 0.0;
                }
                continue;
            }
            if !self.try_solve_common_shift::<false>(|i| rhs[(i, col)], w_mant) {
                self.solve_wide_in_workspace::<false>(|i| rhs[(i, col)], w_mant, w_exp)?;
            }
            for (row, &val) in w_strip.iter_mut().zip(w_mant.iter()) {
                row[r] = val;
            }
        }
        Ok(())
    }

    #[inline(always)]
    fn load_permuted_strip<const R: usize>(
        &self,
        rhs: MatRef<'_, f64>,
        col_off: usize,
        w: &mut [[f64; R]],
    ) {
        let n = self.symbolic.inner.n;
        if let Some((data, cs)) = rhs.try_strided_col_major() {
            let cols: [&[f64]; R] =
                core::array::from_fn(|r| &data[(col_off + r) * cs..(col_off + r) * cs + n]);
            for (dst, &orig) in w.iter_mut().zip(&self.row_perm) {
                *dst = core::array::from_fn(|r| cols[r][orig]);
            }
            return;
        }
        if let Some((data, rs)) = rhs.try_strided_row_major() {
            for (dst, &orig) in w.iter_mut().zip(&self.row_perm) {
                let base = orig * rs + col_off;
                dst.copy_from_slice(&data[base..base + R]);
            }
            return;
        }
        for (dst, &orig) in w.iter_mut().zip(&self.row_perm) {
            *dst = core::array::from_fn(|r| rhs[(orig, col_off + r)]);
        }
    }

    #[inline(always)]
    fn commit_rhs_strip<const R: usize>(
        &self,
        strip_flat: &[f64],
        out: &mut MatMut<'_, f64>,
        col_off: usize,
    ) {
        let sym = &*self.symbolic.inner;
        let n = sym.n;
        let w = strip_flat.as_chunks::<R>().0;

        if out.col_stride() == 1 {
            for (k, &orig_j) in sym.col_perm.iter().enumerate() {
                if let Some(row_dst) = out.row_slice_mut(orig_j, col_off, R) {
                    row_dst.copy_from_slice(&w[k]);
                }
            }
            return;
        }
        if out.row_stride() == 1 {
            for (r, ()) in [(); R].into_iter().enumerate() {
                if let Some(col_dst) = out.col_slice_mut(0, col_off + r, n) {
                    for (slot, &k) in col_dst.iter_mut().zip(&sym.col_inv_perm) {
                        *slot = w[k][r];
                    }
                }
            }
            return;
        }
        for (k, &orig_j) in sym.col_perm.iter().enumerate() {
            for (r, &val) in w[k].iter().enumerate() {
                out[(orig_j, col_off + r)] = val;
            }
        }
    }
}
