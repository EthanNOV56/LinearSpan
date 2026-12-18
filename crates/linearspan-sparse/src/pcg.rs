//! Jacobi-preconditioned Conjugate Gradient (PCG) solver for symmetric positive definite
//! sparse CSC linear systems.

use linearspan_blas::dot;
use linearspan_core::{Error, Result, Workspace, exact_pow2_scale, l2_norm};

use crate::csc::{CscMat, CscView};
use crate::spmv::spmv_csc_into;
use crate::validate_finite_slice;

const EXTREME_HI: f64 = 1e100;
const EXTREME_LO: f64 = 1e-100;
const POW2_1000: f64 = f64::from_bits(((1023 + 1000) as u64) << 52);
const POW2_NEG_1000: f64 = f64::from_bits(((1023 - 1000) as u64) << 52);

// Compare the norms in a common scale. A subnormal tolerance product can
// round *up* to the smallest residual and turn a miss into a false success.
fn within_tolerance(residual: f64, rhs: f64, tol: f64) -> bool {
    let limit = tol * rhs;
    if limit < f64::MIN_POSITIVE {
        const UP: f64 = f64::from_bits((1023 + 512) << 52);
        // The scaled RHS norm is between 2^-74 and 1e110. Both sides of
        // this comparison are normal unless the residual is exactly zero.
        residual * UP <= tol * (rhs * UP)
    } else {
        residual <= limit
    }
}

// A converged iterate can round to a different value when it is stored
// in the caller's units. Verify that rounded vector in the scaled system
// so even a residual below the smallest subnormal remains observable.
fn restore_solution(
    a: CscView<'_, f64>,
    b: &[f64],
    x: &mut [f64],
    scale: f64,
    tol: f64,
    roundtrip: &mut [f64],
    residual: &mut [f64],
) -> Result<()> {
    if scale == 1.0 {
        return Ok(());
    }
    let inv_scale = 1.0 / scale;
    let mut rounded = false;
    for (xi, saved) in x.iter_mut().zip(roundtrip.iter_mut()) {
        let value = *xi * scale;
        if !value.is_finite() {
            return Err(Error::NumericalInstability {
                detail: "PCG solution overflowed during final unscaling".to_owned(),
            });
        }
        *saved = value * inv_scale;
        rounded |= *saved != *xi;
        *xi = value;
    }
    if rounded {
        spmv_csc_into(a, roundtrip, residual)?;
        for ((bi, ri), &original) in roundtrip.iter_mut().zip(residual.iter_mut()).zip(b) {
            *bi = original * inv_scale;
            *ri = *bi - *ri;
        }
        let actual = l2_norm(residual);
        if !actual.is_finite() || !within_tolerance(actual, l2_norm(roundtrip), tol) {
            return Err(Error::NumericalInstability {
                detail: "PCG solution lost accuracy when rounded to the original scale".to_owned(),
            });
        }
    }
    Ok(())
}

/// Return the 64-byte aligned [`Workspace`] budget for [`solve_spd_cg_into`]
/// on an `n`-row system. StatOxide can reserve this space once for a batch of
/// sparse regressions. The five vectors occupy independent aligned slices.
///
/// # Errors
///
/// Returns [`Error::AllocationFailed`] if the budget cannot fit in one allocation.
pub fn pcg_workspace_bytes(n: usize) -> Result<usize> {
    Workspace::bytes_for::<f64>(n)?
        .checked_mul(5)
        .filter(|&bytes| bytes <= isize::MAX as usize)
        .ok_or(Error::AllocationFailed {
            bytes: usize::MAX,
            align: 64,
        })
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
/// overall once `scratch` holds [`pcg_workspace_bytes`] for `b.len()` rows).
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
/// - [`Error::NumericalInstability`] if scaling loses input bits, an intermediate
///   overflows, or rounding the solution back to caller units violates the tolerance.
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
    scratch: &mut Workspace,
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

    let frame = scratch.try_scope(pcg_workspace_bytes(n)?)?;
    let (inv_diag, frame) = frame.try_alloc::<f64>(n)?;
    let (r, frame) = frame.try_alloc::<f64>(n)?;
    let (z, frame) = frame.try_alloc::<f64>(n)?;
    let (p, frame) = frame.try_alloc::<f64>(n)?;
    let (ap, _) = frame.try_alloc::<f64>(n)?;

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

    let max_b = b.iter().fold(0.0_f64, |m, bi| m.max(bi.abs()));
    if max_b == 0.0 {
        x.fill(0.0);
        return Ok(0);
    }

    // Scale before taking the norm. Even when all entries are finite, the
    // unscaled norm may overflow or round to a single subnormal quantum.
    let (scale, inv_scale) = if !(EXTREME_LO..=EXTREME_HI).contains(&max_b) {
        let s = exact_pow2_scale(max_b).clamp(POW2_NEG_1000, POW2_1000);
        (s, 1.0 / s)
    } else {
        (1.0, 1.0)
    };

    for (ri, &bi) in r.iter_mut().zip(b) {
        *ri = bi * inv_scale;
        if scale > 1.0 && *ri * scale != bi {
            return Err(Error::NumericalInstability {
                detail: "PCG right-hand side cannot be scaled without losing bits".to_owned(),
            });
        }
    }
    let b_norm_scaled = l2_norm(r);
    let mut x_is_zero = true;
    for xi in x.iter_mut() {
        if *xi != 0.0 {
            x_is_zero = false;
            if scale != 1.0 {
                let original = *xi;
                *xi *= inv_scale;
                if !xi.is_finite() || *xi * scale != original {
                    return Err(Error::NumericalInstability {
                        detail: "PCG initial guess cannot be scaled exactly".to_owned(),
                    });
                }
            }
        }
    }

    if !x_is_zero {
        spmv_csc_into(a, x, ap)?;
        for (ri, &api) in r.iter_mut().zip(ap.iter()) {
            *ri -= api;
        }
    }

    let mut r_norm = if x_is_zero { b_norm_scaled } else { l2_norm(r) };
    if !r_norm.is_finite() {
        return Err(Error::NumericalInstability {
            detail: "PCG initial residual norm is non-finite".to_owned(),
        });
    }
    if within_tolerance(r_norm, b_norm_scaled, tol) {
        restore_solution(a, b, x, scale, tol, z, ap)?;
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

        if within_tolerance(r_norm, b_norm_scaled, tol) {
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
            if within_tolerance(r_norm, b_norm_scaled, tol) {
                restore_solution(a, b, x, scale, tol, z, ap)?;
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
        let mut scratch = Workspace::new();
        let _ = self.solve_spd_cg_into(b, &mut x, tol, max_iter, &mut scratch)?;
        Ok(x)
    }

    /// Solve `self * x = b` into a caller-supplied buffer `x` using reusable [`Workspace`].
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
        scratch: &mut Workspace,
    ) -> Result<usize> {
        solve_spd_cg_into(self.as_view(), b, x, tol, max_iter, scratch)
    }
}

#[cfg(test)]
mod tests {
    use super::pcg_workspace_bytes;
    use crate::csc::CscMat;
    use crate::spmv::spmv_csc;
    use linearspan_core::{Error, Workspace, l2_norm};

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

        let bytes = pcg_workspace_bytes(20).unwrap();
        assert_eq!(bytes, 5 * 192);
        assert_eq!(pcg_workspace_bytes(0), Ok(0));
        let mut scratch = Workspace::with_capacity_bytes(bytes).unwrap();
        // Simulate another solver leaving data in the same arena.
        scratch
            .scope()
            .try_alloc::<f64>(bytes / 8)
            .unwrap()
            .0
            .fill(f64::NAN);
        let mut x = vec![0.0; 20];
        let iters_cold = a
            .solve_spd_cg_into(&b, &mut x, 1e-13, 200, &mut scratch)
            .unwrap();
        assert!(iters_cold > 0);
        let ptr = scratch.scope().try_alloc::<f64>(20).unwrap().0.as_ptr();
        assert_eq!(ptr.align_offset(64), 0);
        assert_eq!(scratch.capacity_bytes(), bytes);

        // Second cold solve on warm scratch must not reallocate any scratch buffer.
        x.fill(0.0);
        let iters_repeat = a
            .solve_spd_cg_into(&b, &mut x, 1e-13, 200, &mut scratch)
            .unwrap();
        assert_eq!(iters_repeat, iters_cold);
        assert_eq!(scratch.capacity_bytes(), bytes);
        assert_eq!(
            scratch.scope().try_alloc::<f64>(20).unwrap().0.as_ptr(),
            ptr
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
    fn pcg_certifies_the_stored_subnormal_solution() {
        let a = CscMat::from_triplets(1, 1, &[(0, 0, 2.0)]).unwrap();
        let mut scratch = Workspace::new();
        for bits in [1, 3, 5] {
            let b = [f64::from_bits(bits)];
            let mut x = [0.0];
            assert!(matches!(
                a.solve_spd_cg_into(&b, &mut x, 1e-12, 2, &mut scratch),
                Err(Error::NumericalInstability { .. })
            ));
        }
        let exact = [f64::from_bits(2)];
        let mut x = [0.0];
        assert_eq!(
            a.solve_spd_cg_into(&exact, &mut x, 1e-12, 2, &mut scratch),
            Ok(1)
        );
        assert_eq!(x[0].to_bits(), 1);
        assert_eq!(
            a.solve_spd_cg_into(&exact, &mut x, 1e-12, 0, &mut scratch),
            Ok(0)
        );

        // A rounded nonzero result is still usable if it meets the requested tolerance.
        let b = [f64::from_bits(3)];
        let rounded = a.solve_spd_cg(&b, 0.34, 2).unwrap();
        assert_eq!(rounded[0].to_bits(), 2);
        assert!(matches!(
            a.solve_spd_cg(&b, 0.33, 2),
            Err(Error::NumericalInstability { .. })
        ));
        // Multiplying by 0.75 would round the threshold up to one quantum.
        let quantum = f64::from_bits(1);
        assert!(!super::within_tolerance(quantum, 0.75, quantum));
        assert!(super::within_tolerance(quantum, 1.0, quantum));
    }

    #[test]
    fn pcg_scales_before_measuring_the_norm_and_checks_mixed_scales() {
        let a = CscMat::from_triplets(2, 2, &[(0, 0, 1.0), (1, 1, 1.0)]).unwrap();
        let b = [f64::MAX, -f64::MAX];
        assert_eq!(a.solve_spd_cg(&b, 1e-12, 2).unwrap(), b);
        let tiny = f64::from_bits(1);
        assert!(matches!(
            a.solve_spd_cg(&[f64::MAX, tiny], 1e-12, 2),
            Err(Error::NumericalInstability { .. })
        ));
        let mut scratch = Workspace::new();
        assert!(matches!(
            a.solve_spd_cg_into(&b, &mut [tiny, 0.0], 1e-12, 2, &mut scratch),
            Err(Error::NumericalInstability { .. })
        ));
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
