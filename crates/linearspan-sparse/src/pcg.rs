//! Jacobi-preconditioned Conjugate Gradient (PCG) solver for symmetric positive definite
//! sparse CSC linear systems.

use linearspan_blas::dot;
use linearspan_core::{Error, Result, exact_pow2_scale, l2_norm};

use crate::csc::{CscMat, CscView};
use crate::spmv::spmv_csc_into;
use crate::validate_finite_slice;

const EXTREME_HI: f64 = 1e100;
const EXTREME_LO: f64 = 1e-100;
const POW2_1000: f64 = f64::from_bits(((1023 + 1000) as u64) << 52);
const POW2_NEG_1000: f64 = f64::from_bits(((1023 - 1000) as u64) << 52);

/// Reusable scratch buffers for zero-allocation Jacobi-PCG iterations.
///
/// Pre-sizing with [`PcgScratch::try_with_capacity`] or reusing the same instance across
/// repeated [`solve_spd_cg_into`] calls eliminates heap allocations inside hot loops.
#[derive(Debug, Clone, Default)]
pub struct PcgScratch {
    inv_diag: Vec<f64>,
    r: Vec<f64>,
    z: Vec<f64>,
    p: Vec<f64>,
    ap: Vec<f64>,
}

impl PcgScratch {
    /// Create an empty scratch workspace.
    #[inline]
    #[must_use]
    pub const fn new() -> Self {
        Self {
            inv_diag: Vec::new(),
            r: Vec::new(),
            z: Vec::new(),
            p: Vec::new(),
            ap: Vec::new(),
        }
    }

    /// Create a scratch workspace pre-allocated for linear systems of dimension `n`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::AllocationFailed`] if any buffer cannot hold `n` elements.
    pub fn try_with_capacity(n: usize) -> Result<Self> {
        let mut scratch = Self::new();
        scratch.reserve(n)?;
        Ok(scratch)
    }

    fn reserve(&mut self, n: usize) -> Result<()> {
        for buf in [
            &mut self.inv_diag,
            &mut self.r,
            &mut self.z,
            &mut self.p,
            &mut self.ap,
        ] {
            crate::reserve_len(buf, n)?;
        }
        Ok(())
    }

    fn prepare(&mut self, n: usize) -> Result<()> {
        self.reserve(n)?;
        self.inv_diag.resize(n, 0.0);
        self.r.resize(n, 0.0);
        self.z.resize(n, 0.0);
        self.p.resize(n, 0.0);
        self.ap.resize(n, 0.0);
        Ok(())
    }
}

fn validate_system(a: CscView<'_, f64>, b: &[f64]) -> Result<()> {
    let n = a.nrows();
    if a.ncols() != n {
        return Err(Error::DimensionMismatch {
            context: "PCG matrix must be square".to_owned(),
            expected: n,
            actual: a.ncols(),
        });
    }
    if b.len() != n {
        return Err(Error::DimensionMismatch {
            context: "PCG right-hand side b".to_owned(),
            expected: n,
            actual: b.len(),
        });
    }
    Ok(())
}

/// Solve a symmetric positive definite sparse system `A x = b` using Jacobi-preconditioned
/// Conjugate Gradient with reusable scratch storage.
///
/// Both triangles of the symmetric matrix `A` must be stored in `a`. The slice `x` is used
/// as the initial guess (pass a zero-filled slice for a standard cold start) and overwritten
/// with the converged solution.
///
/// Performs strictly zero heap allocations inside the CG iteration loop (and zero allocations
/// overall once `scratch` has capacity `>= b.len()`).
///
/// Returns the number of CG iterations executed upon achieving true relative residual
/// `||b - A x||_2 <= tol * ||b||_2`.
///
/// # Errors
///
/// Returns:
/// - [`Error::DimensionMismatch`] if `a` is not square or `b.len()` / `x.len()` differ from `a.nrows()`,
/// - [`Error::AllocationFailed`] if scratch storage cannot grow to the system size,
/// - [`Error::InvalidInput`] if `tol` is not finite or `<= 0.0`,
/// - [`Error::NonFiniteInput`] if `b` or `x` contains `NaN` or infinite values,
/// - [`Error::NotPositiveDefinite`] if any diagonal entry is `<= 0.0` (or missing) or if
///   non-positive curvature `p^T A p <= 0.0` is observed,
/// - [`Error::ConvergenceFailure`] if `max_iter` iterations elapse without reaching tolerance, or
/// - [`Error::NumericalInstability`] if intermediate values overflow or underflow to non-finite.
///
/// Upfront validation errors (dimensions, `tol`, finiteness, and diagonal positivity) leave `x`
/// unmodified. On any `Err` returned after scaling or CG iteration begins, the contents of `x`
/// are unspecified (partially updated or power-of-two scaled).
pub fn solve_spd_cg_into(
    a: CscView<'_, f64>,
    b: &[f64],
    x: &mut [f64],
    tol: f64,
    max_iter: usize,
    scratch: &mut PcgScratch,
) -> Result<usize> {
    validate_system(a, b)?;
    let n = a.nrows();
    if x.len() != n {
        return Err(Error::DimensionMismatch {
            context: "PCG solution buffer x".to_owned(),
            expected: n,
            actual: x.len(),
        });
    }
    if !tol.is_finite() || tol <= 0.0 {
        return Err(Error::InvalidInput {
            detail: format!("PCG tolerance must be finite and strictly positive, got {tol}"),
        });
    }
    validate_finite_slice(b, "b")?;
    validate_finite_slice(x, "x")?;

    if n == 0 {
        return Ok(0);
    }

    scratch.prepare(n)?;
    let inv_diag = &mut scratch.inv_diag[..n];
    let r = &mut scratch.r[..n];
    let z = &mut scratch.z[..n];
    let p = &mut scratch.p[..n];
    let ap = &mut scratch.ap[..n];

    // Extract Jacobi preconditioner M^{-1} = diag(A)^{-1} and validate positive diagonal.
    for (j, slot) in inv_diag.iter_mut().enumerate() {
        let d = a.get_or_zero(j, j);
        if !d.is_finite() || d <= 0.0 {
            return Err(Error::NotPositiveDefinite {
                pivot_index: j,
                pivot_value: d,
            });
        }
        let inv = 1.0 / d;
        if !inv.is_finite() {
            return Err(Error::NumericalInstability {
                detail: format!("PCG Jacobi inverse diagonal overflowed at index {j}"),
            });
        }
        *slot = inv;
    }

    let b_norm = l2_norm(b);
    if !b_norm.is_finite() {
        return Err(Error::NumericalInstability {
            detail: "PCG right-hand side norm is non-finite".to_owned(),
        });
    }
    if b_norm == 0.0 {
        x.fill(0.0);
        return Ok(0);
    }

    // Power-of-two scaling prevents dot-product overflow/underflow on extreme-scale RHS vectors
    // while introducing 0 ULP rounding distortion.
    let (scale, inv_scale) = if !(EXTREME_LO..=EXTREME_HI).contains(&b_norm) {
        let s = exact_pow2_scale(b_norm).clamp(POW2_NEG_1000, POW2_1000);
        (s, 1.0 / s)
    } else {
        (1.0, 1.0)
    };

    let mut x_is_zero = true;
    for xi in x.iter_mut() {
        if *xi != 0.0 {
            x_is_zero = false;
            if scale != 1.0 {
                *xi *= inv_scale;
                if !xi.is_finite() {
                    return Err(Error::NumericalInstability {
                        detail: "PCG initial guess overflowed during RHS scaling".to_owned(),
                    });
                }
            }
        }
    }

    let b_norm_scaled = b_norm * inv_scale;
    let tol_abs = tol * b_norm_scaled;

    if x_is_zero {
        for (ri, &bi) in r.iter_mut().zip(b.iter()) {
            *ri = bi * inv_scale;
        }
    } else {
        spmv_csc_into(a, x, ap)?;
        for ((ri, &bi), &api) in r.iter_mut().zip(b.iter()).zip(ap.iter()) {
            *ri = bi * inv_scale - api;
        }
    }

    let mut r_norm = l2_norm(r);
    if !r_norm.is_finite() {
        return Err(Error::NumericalInstability {
            detail: "PCG initial residual norm is non-finite".to_owned(),
        });
    }
    if r_norm <= tol_abs {
        if scale != 1.0 {
            for xi in x.iter_mut() {
                *xi *= scale;
                if !xi.is_finite() {
                    return Err(Error::NumericalInstability {
                        detail: "PCG initial guess overflowed during final unscaling".to_owned(),
                    });
                }
            }
        }
        return Ok(0);
    }

    for ((zi, &inv_d), &ri) in z.iter_mut().zip(inv_diag.iter()).zip(r.iter()) {
        *zi = inv_d * ri;
    }
    p.copy_from_slice(z);
    let mut rz = dot(r, z)?;
    if !rz.is_finite() || rz <= 0.0 {
        return Err(Error::NumericalInstability {
            detail: format!("PCG initial preconditioned inner product r^T z is invalid ({rz:.3e})"),
        });
    }

    for iter in 1..=max_iter {
        spmv_csc_into(a, p, ap)?;
        let pap = dot(p, ap)?;
        if !pap.is_finite() {
            return Err(Error::NumericalInstability {
                detail: format!("PCG curvature p^T A p became non-finite at iteration {iter}"),
            });
        }
        if pap <= 0.0 {
            return Err(Error::NotPositiveDefinite {
                pivot_index: iter - 1,
                pivot_value: pap,
            });
        }

        let alpha = rz / pap;
        if !alpha.is_finite() {
            return Err(Error::NumericalInstability {
                detail: format!("PCG step size alpha became non-finite at iteration {iter}"),
            });
        }

        for (((xi, ri), &pi), &api) in x.iter_mut().zip(r.iter_mut()).zip(p.iter()).zip(ap.iter()) {
            *xi = alpha.mul_add(pi, *xi);
            *ri = (-alpha).mul_add(api, *ri);
        }

        r_norm = l2_norm(r);
        if !r_norm.is_finite() {
            return Err(Error::NumericalInstability {
                detail: format!("PCG residual norm became non-finite at iteration {iter}"),
            });
        }

        if r_norm <= tol_abs {
            // Verify true residual `b - A x` to guard against recursive residual drift.
            spmv_csc_into(a, x, ap)?;
            for ((ri, &bi), &api) in r.iter_mut().zip(b.iter()).zip(ap.iter()) {
                *ri = bi * inv_scale - api;
            }
            r_norm = l2_norm(r);
            if !r_norm.is_finite() {
                return Err(Error::NumericalInstability {
                    detail: format!("PCG true residual norm became non-finite at iteration {iter}"),
                });
            }
            if r_norm <= tol_abs {
                if scale != 1.0 {
                    for xi in x.iter_mut() {
                        *xi *= scale;
                        if !xi.is_finite() {
                            return Err(Error::NumericalInstability {
                                detail: "PCG solution overflowed during final unscaling".to_owned(),
                            });
                        }
                    }
                }
                return Ok(iter);
            }

            // Recursive residual drifted; restart conjugate direction from refreshed true residual.
            for ((zi, &inv_d), &ri) in z.iter_mut().zip(inv_diag.iter()).zip(r.iter()) {
                *zi = inv_d * ri;
            }
            p.copy_from_slice(z);
            rz = dot(r, z)?;
            if !rz.is_finite() || rz <= 0.0 {
                return Err(Error::NumericalInstability {
                    detail: format!(
                        "PCG refreshed preconditioned inner product r^T z is invalid ({rz:.3e})"
                    ),
                });
            }
            continue;
        }

        for ((zi, &inv_d), &ri) in z.iter_mut().zip(inv_diag.iter()).zip(r.iter()) {
            *zi = inv_d * ri;
        }
        let rz_new = dot(r, z)?;
        if !rz_new.is_finite() || rz_new <= 0.0 {
            return Err(Error::NumericalInstability {
                detail: format!(
                    "PCG preconditioned inner product r^T z became invalid ({rz_new:.3e}) at iteration {iter}"
                ),
            });
        }

        let beta = rz_new / rz;
        if !beta.is_finite() {
            return Err(Error::NumericalInstability {
                detail: format!("PCG direction update beta became non-finite at iteration {iter}"),
            });
        }
        for (pi, &zi) in p.iter_mut().zip(z.iter()) {
            *pi = beta.mul_add(*pi, zi);
        }
        rz = rz_new;
    }

    let rel_res = r_norm / b_norm_scaled;
    Err(Error::ConvergenceFailure {
        algorithm: "Jacobi-PCG".to_owned(),
        iterations: max_iter,
        detail: format!("relative residual {rel_res:.3e} exceeded tolerance {tol:.3e}"),
    })
}

impl CscMat {
    /// Solve the symmetric positive definite linear system `self * x = b` via
    /// Jacobi-preconditioned Conjugate Gradient.
    ///
    /// Both triangles of the symmetric matrix must be stored in `self`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::AllocationFailed`] if the solution or scratch buffers cannot be
    /// allocated and propagates all validation, non-SPD, numerical, and convergence errors from
    /// [`solve_spd_cg_into`].
    pub fn solve_spd_cg(&self, b: &[f64], tol: f64, max_iter: usize) -> Result<Vec<f64>> {
        validate_system(self.as_view(), b)?;
        let mut x = crate::filled_vec(self.nrows(), 0.0_f64)?;
        let mut scratch = PcgScratch::new();
        let _ = self.solve_spd_cg_into(b, &mut x, tol, max_iter, &mut scratch)?;
        Ok(x)
    }

    /// Solve `self * x = b` into a caller-supplied buffer `x` using reusable [`PcgScratch`].
    ///
    /// Store both triangles of the symmetric matrix, even if you also use sparse Cholesky.
    /// Uses `x` as the initial guess (zero-fill for a cold start) and returns the number
    /// of iterations executed. Performs strictly zero heap allocations inside the CG loop.
    ///
    /// # Errors
    ///
    /// Propagates all errors from [`solve_spd_cg_into`]. On `Err` returned after scaling or
    /// iteration begins, the contents of `x` are unspecified.
    pub fn solve_spd_cg_into(
        &self,
        b: &[f64],
        x: &mut [f64],
        tol: f64,
        max_iter: usize,
        scratch: &mut PcgScratch,
    ) -> Result<usize> {
        solve_spd_cg_into(self.as_view(), b, x, tol, max_iter, scratch)
    }
}

#[cfg(test)]
mod tests {
    use super::PcgScratch;
    use crate::csc::CscMat;
    use crate::spmv::spmv_csc;
    use linearspan_core::{Error, l2_norm};

    fn tridiag_spd(n: usize, diag: f64, off: f64) -> CscMat {
        let mut triplets = Vec::with_capacity(3 * n);
        for i in 0..n {
            triplets.push((i, i, diag));
            if i + 1 < n {
                triplets.push((i, i + 1, off));
                triplets.push((i + 1, i, off));
            }
        }
        CscMat::from_triplets(n, n, &triplets).unwrap()
    }

    #[test]
    fn pcg_matches_exact_solution_on_spd_grid_and_tridiagonal() {
        let n = 40;
        // 1D Laplacian + heterogeneous diagonal scaling to exercise Jacobi preconditioner
        let mut triplets = Vec::new();
        for i in 0..n {
            let scale = 1.0 + (i as f64) * 5.0;
            triplets.push((i, i, 4.0 * scale));
            if i + 1 < n {
                triplets.push((i, i + 1, -1.0));
                triplets.push((i + 1, i, -1.0));
            }
            if i + 5 < n {
                triplets.push((i, i + 5, -0.25));
                triplets.push((i + 5, i, -0.25));
            }
        }
        let a = CscMat::from_triplets(n, n, &triplets).unwrap();
        let x_true: Vec<f64> = (0..n)
            .map(|i| ((i as f64) * 0.37).sin() + 0.5 * ((i as f64) * 0.13).cos())
            .collect();
        let b = spmv_csc(a.as_view(), &x_true).unwrap();

        let tol = 1e-12;
        let x = a.solve_spd_cg(&b, tol, 500).unwrap();

        let ax = spmv_csc(a.as_view(), &x).unwrap();
        let res: Vec<f64> = b
            .iter()
            .zip(ax.iter())
            .map(|(&bi, &axi)| bi - axi)
            .collect();
        let rel_res = l2_norm(&res) / l2_norm(&b);
        assert!(rel_res <= tol, "relative residual {rel_res:e} > {tol:e}");

        let max_err = x
            .iter()
            .zip(x_true.iter())
            .map(|(&xi, &xt)| (xi - xt).abs())
            .fold(0.0_f64, f64::max);
        assert!(max_err <= 1e-10, "max solution error {max_err:e}");
    }

    #[test]
    fn pcg_reusable_scratch_warm_start_and_zero_rhs() {
        let a = tridiag_spd(20, 4.0, -1.0);
        let x_true: Vec<f64> = (0..20).map(|i| (i as f64) * 0.25 - 2.0).collect();
        let b = spmv_csc(a.as_view(), &x_true).unwrap();

        let mut scratch = PcgScratch::try_with_capacity(20).unwrap();
        let mut x = vec![0.0; 20];
        let iters_cold = a
            .solve_spd_cg_into(&b, &mut x, 1e-13, 200, &mut scratch)
            .unwrap();
        assert!(iters_cold > 0);
        let ptrs_before = (
            scratch.inv_diag.as_ptr(),
            scratch.r.as_ptr(),
            scratch.z.as_ptr(),
            scratch.p.as_ptr(),
            scratch.ap.as_ptr(),
        );
        let caps_before = (
            scratch.inv_diag.capacity(),
            scratch.r.capacity(),
            scratch.z.capacity(),
            scratch.p.capacity(),
            scratch.ap.capacity(),
        );

        // Second cold solve on warm scratch must not reallocate any scratch buffer.
        x.fill(0.0);
        let iters_repeat = a
            .solve_spd_cg_into(&b, &mut x, 1e-13, 200, &mut scratch)
            .unwrap();
        assert_eq!(iters_repeat, iters_cold);
        assert_eq!(
            (
                scratch.inv_diag.as_ptr(),
                scratch.r.as_ptr(),
                scratch.z.as_ptr(),
                scratch.p.as_ptr(),
                scratch.ap.as_ptr(),
            ),
            ptrs_before
        );
        assert_eq!(
            (
                scratch.inv_diag.capacity(),
                scratch.r.capacity(),
                scratch.z.capacity(),
                scratch.p.capacity(),
                scratch.ap.capacity(),
            ),
            caps_before
        );

        // Warm-starting from converged solution must finish in 0 iterations.
        let iters_warm = a
            .solve_spd_cg_into(&b, &mut x, 1e-13, 200, &mut scratch)
            .unwrap();
        assert_eq!(iters_warm, 0);

        // Zero RHS yields exact zero solution in 0 iterations.
        let zero_b = vec![0.0; 20];
        let iters_zero = a
            .solve_spd_cg_into(&zero_b, &mut x, 1e-12, 10, &mut scratch)
            .unwrap();
        assert_eq!(iters_zero, 0);
        assert!(x.iter().all(|&v| v == 0.0));
    }

    #[test]
    fn pcg_handles_extreme_scale_rhs() {
        let a = tridiag_spd(12, 5.0, -1.0);
        for scale in [1e-300, 1e-200, 1e200, 1e300] {
            let x_true: Vec<f64> = (0..12).map(|i| (i as f64 + 1.0) * scale).collect();
            let b = spmv_csc(a.as_view(), &x_true).unwrap();
            let x = a.solve_spd_cg(&b, 1e-12, 200).unwrap();
            let rel_err = x
                .iter()
                .zip(x_true.iter())
                .map(|(&xi, &xt)| ((xi - xt) / xt).abs())
                .fold(0.0_f64, f64::max);
            assert!(
                rel_err <= 1e-10,
                "scale={scale:e}: max relative error {rel_err:e}"
            );
        }
    }

    #[test]
    fn pcg_rejects_non_spd_and_reports_non_convergence() {
        // Zero/missing diagonal
        let missing_diag = CscMat::from_triplets(2, 2, &[(0, 0, 2.0), (0, 1, 0.5)]).unwrap();
        assert!(matches!(
            missing_diag.solve_spd_cg(&[1.0, 1.0], 1e-10, 50),
            Err(Error::NotPositiveDefinite { pivot_index: 1, .. })
        ));

        // Negative diagonal
        let neg_diag = CscMat::from_triplets(2, 2, &[(0, 0, -2.0), (1, 1, 3.0)]).unwrap();
        assert!(matches!(
            neg_diag.solve_spd_cg(&[1.0, 1.0], 1e-10, 50),
            Err(Error::NotPositiveDefinite { pivot_index: 0, .. })
        ));

        // Positive diagonal but indefinite: [[1, 3], [3, 1]] has eigenvalues 4 and -2.
        // For b = [1, -1], initial p = [1, -1] gives p^T A p = -4 < 0.
        let indefinite =
            CscMat::from_triplets(2, 2, &[(0, 0, 1.0), (0, 1, 3.0), (1, 0, 3.0), (1, 1, 1.0)])
                .unwrap();
        assert!(matches!(
            indefinite.solve_spd_cg(&[1.0, -1.0], 1e-10, 50),
            Err(Error::NotPositiveDefinite { .. })
        ));

        // Non-convergence with max_iter = 1 on a 30x30 tridiagonal system
        let a = tridiag_spd(30, 2.01, -1.0);
        let b: Vec<f64> = (0..30).map(|i| (i as f64) + 1.0).collect();
        assert!(matches!(
            a.solve_spd_cg(&b, 1e-14, 1),
            Err(Error::ConvergenceFailure { iterations: 1, .. })
        ));

        // Invalid tolerance and non-finite RHS
        assert!(matches!(
            a.solve_spd_cg(&b, 0.0, 10),
            Err(Error::InvalidInput { .. })
        ));
        let mut bad_b = b;
        bad_b[5] = f64::NAN;
        assert!(matches!(
            a.solve_spd_cg(&bad_b, 1e-10, 10),
            Err(Error::NonFiniteInput { index: 5, .. })
        ));
    }
}
