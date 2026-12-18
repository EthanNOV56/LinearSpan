//! Jacobi-preconditioned Conjugate Gradient (PCG) solver for symmetric positive definite
//! sparse CSC linear systems.

use linearspan_blas::{
    axpy,
    blas1::{dot_4way, with_fma},
};
use linearspan_core::norm::{pow2_exponent, scale_by_pow2_exp};
use linearspan_core::{Error, Result, Workspace, exact_pow2_scale, l2_norm};

use crate::csc::{CscMat, CscView};
use crate::equilibration::{checked_scale, checked_solution, common_shift};
use crate::spmv::gather_csc;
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

/// Return the 64-byte aligned [`Workspace`] budget for [`solve_spd_cg_into`]
/// on an `n`-row system. Reserve this space once for repeated solves.
/// The five vectors occupy independent aligned slices.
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

// For each successive column j, row i requires the next nonzero in column i
// to be its transpose. Sorted CSC indices let us check both triangles in
// O(n + nnz) time, treating explicitly stored signed zeros as implicit zeros.
fn validate_symmetry(a: CscView<'_, f64>, cursor: &mut [usize]) -> Result<()> {
    let ptr = a.col_ptr();
    cursor.copy_from_slice(&ptr[..a.ncols()]);
    for j in 0..a.ncols() {
        for k in ptr[j]..ptr[j + 1] {
            let v = a.values()[k];
            if v == 0.0 {
                continue;
            }
            let i = a.row_idx()[k];
            let pos = &mut cursor[i];
            while *pos < ptr[i + 1] && a.values()[*pos] == 0.0 {
                *pos += 1;
            }
            if *pos == ptr[i + 1] || a.row_idx()[*pos] != j || a.values()[*pos] != v {
                return Err(Error::InvalidInput {
                    detail: format!("PCG matrix is asymmetric at ({i}, {j})"),
                });
            }
            *pos += 1;
        }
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
/// Successful solves perform zero heap allocations in the CG iteration (and zero allocations
/// overall once `scratch` holds [`pcg_workspace_bytes`] for `b.len()` rows).
///
/// Returns the number of CG iterations executed upon achieving true relative residual
/// `||b - A x||_2 <= tol * ||b||_2`. The acceptance check recomputes the residual in
/// floating point for the stored solution. For extreme diagonals, the iteration uses
/// a power-of-two congruence and the check accumulates both parts of each product
/// before measuring the norm in caller units. This is a normwise test, with no
/// componentwise or forward-error guarantee. Positive definiteness is assumed:
/// curvature checks detect only directions encountered during the solve.
///
/// # Errors
///
/// Returns:
/// - [`Error::DimensionMismatch`] if `a` is not square or `b.len()` / `x.len()` differ from `a.nrows()`,
/// - [`Error::AllocationFailed`] if scratch storage cannot grow to the system size,
/// - [`Error::InvalidInput`] if `tol` is not finite or `<= 0.0`, or the two triangles differ in value,
/// - [`Error::NonFiniteInput`] if `b` or `x` contains `NaN` or infinite values,
/// - [`Error::NotPositiveDefinite`] if any diagonal entry is `<= 0.0` (or missing) or if
///   non-positive curvature `p^T A p <= 0.0` is observed. For a diagonal failure
///   `pivot_index` identifies the row. For a curvature failure it identifies
///   the zero-based iteration and `pivot_value` can be scaled.
/// - [`Error::ConvergenceFailure`] if `max_iter` iterations elapse without reaching tolerance, or
/// - [`Error::NumericalInstability`] if scaling loses input bits, an intermediate
///   overflows, or restoring a component to caller units flushes it to zero or
///   violates the residual tolerance.
///
/// Upfront validation errors (dimensions, `tol`, finiteness, symmetry, and diagonal positivity) leave `x`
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
    let (jacobi, frame) = frame.try_alloc::<f64>(n)?;
    let (r, frame) = frame.try_alloc::<f64>(n)?;
    // Reuse the symmetry cursors as signed exponents encoded in the low
    // 32 bits of each usize. This fits the same budget on 32- and 64-bit hosts.
    let (exps, frame) = frame.try_alloc::<usize>(n)?;
    let (p, frame) = frame.try_alloc::<f64>(n)?;
    let (ap, _) = frame.try_alloc::<f64>(n)?;

    let mut wide = false;
    for (j, slot) in jacobi.iter_mut().enumerate() {
        let d = a.get_or_zero(j, j);
        if !d.is_finite() || d <= 0.0 {
            return Err(Error::NotPositiveDefinite {
                pivot_index: j,
                pivot_value: d,
            });
        }
        *slot = d;
        // Stay on the ordinary inverse-Jacobi path for moderate scales.
        const LIMIT: f64 = (1_u64 << 32) as f64;
        wide |= !(1.0 / LIMIT..=LIMIT).contains(&d);
    }
    validate_symmetry(a, exps)?;
    let max_b = b.iter().fold(0.0_f64, |m, bi| m.max(bi.abs()));
    if max_b == 0.0 {
        x.fill(0.0);
        return Ok(0);
    }

    let mut data = Coordinates {
        a,
        b,
        jacobi,
        exps,
        scale: 1.0,
        inv_scale: 1.0,
        shift: 0,
        norm_shift: 0,
        norm_b: 0.0,
        tol,
        max_iter,
    };
    if wide {
        // C = D A D, Dii = 2^ei with 1 <= Cii < 4.  y = 2^s inv(D) x.
        // Choose s once for both nonzero D b and any warm-start inv(D) x.
        for (d, slot) in data.jacobi.iter_mut().zip(data.exps.iter_mut()) {
            let e = -pow2_exponent(*d).div_euclid(2);
            *slot = e as usize;
            *d = scale_by_pow2_exp(*d, 2 * e);
        }
        data.shift = common_shift(data.exps.iter().enumerate().flat_map(|(i, &bits)| {
            let e = bits as i32;
            [(b[i], e), (x[i], -e)]
        }))?;
        data.norm_shift = 64 - pow2_exponent(max_b);
        for (v, &bi) in ap.iter_mut().zip(b) {
            *v = scale_by_pow2_exp(bi, data.norm_shift);
        }
        data.norm_b = l2_norm(ap);
        for (i, v) in r.iter_mut().enumerate() {
            *v = checked_scale(b[i], data.shift + data.exps[i] as i32)?;
            x[i] = checked_scale(x[i], data.shift - data.exps[i] as i32)?;
        }
        data.iterate::<true>(x, r, p, ap)
    } else {
        for d in data.jacobi.iter_mut() {
            *d = d.recip();
        }
        if !(EXTREME_LO..=EXTREME_HI).contains(&max_b) {
            data.scale = exact_pow2_scale(max_b).clamp(POW2_NEG_1000, POW2_1000);
            data.inv_scale = 1.0 / data.scale;
        }
        for (ri, &bi) in r.iter_mut().zip(b) {
            *ri = bi * data.inv_scale;
            if data.scale > 1.0 && *ri * data.scale != bi {
                return Err(unstable(
                    "PCG right-hand side cannot be scaled without losing bits",
                ));
            }
        }
        data.norm_b = l2_norm(r);
        if data.scale != 1.0 {
            for xi in x.iter_mut() {
                let orig = *xi;
                *xi *= data.inv_scale;
                if !xi.is_finite() || *xi * data.scale != orig {
                    return Err(unstable("PCG initial guess cannot be scaled exactly"));
                }
            }
        }
        data.iterate::<false>(x, r, p, ap)
    }
}

#[cold]
fn unstable(detail: &str) -> Error {
    Error::NumericalInstability {
        detail: detail.to_owned(),
    }
}

// Inner products in working coordinates can exceed f64 even when their ratios do not.
// Both x and y have comparable scale because C has a diagonal in [1, 4), and y is
// either a Jacobi correction or Cx.  A common shift preserves their ratio.
#[derive(Copy, Clone)]
struct Inner(f64, i32);

impl Inner {
    fn of<const EQ: bool>(x: &[f64], y: &[f64]) -> Result<Self> {
        if EQ {
            let m = x.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
            if m > 0.0 {
                let e = pow2_exponent(m);
                let mut s = 0.0_f64;
                let mut c = 0.0;
                for (&u, &v) in x.iter().zip(y) {
                    crate::neumaier_add(
                        &mut s,
                        &mut c,
                        scale_by_pow2_exp(u, -e) * scale_by_pow2_exp(v, -e),
                    );
                }
                return Ok(Self(s + c, 2 * e));
            }
        }
        let inner =
            dot_4way(x, y)?.ok_or_else(|| unstable("PCG working inner product lost range"))?;
        Ok(Self(inner, 0))
    }

    fn positive_rz(self) -> Result<Self> {
        if !self.0.is_finite() || self.0 <= 0.0 {
            return Err(unstable("PCG invalid preconditioned inner product"));
        }
        Ok(self)
    }

    #[inline]
    fn ratio<const EQ: bool>(self, den: Self) -> f64 {
        let q = self.0 / den.0;
        if EQ {
            scale_by_pow2_exp(q, self.1 - den.1)
        } else {
            q
        }
    }
}

// In ordinary coordinates Ap dies after r -= alpha Ap. Write z = D^-1 r
// in its place and compute both rᵀr and rᵀz in one pass. Keep exactly the
// four-lane reduction and separate tail of the BLAS dot kernel. The first
// value only screens for convergence, the second drives the recurrence.
fn update_residual(
    neg_alpha: f64,
    residual: &mut [f64],
    product: &mut [f64],
    inv_diag: &[f64],
) -> (f64, Inner) {
    with_fma(
        #[inline(always)]
        || {
            let mut rr = [0.0; 4];
            let mut rz = [0.0; 4];
            let (rows, r_tail) = residual.as_chunks_mut::<4>();
            let (products, ap_tail) = product.as_chunks_mut::<4>();
            let (weights, d_tail) = inv_diag.as_chunks::<4>();
            for ((r, ap), d) in rows.iter_mut().zip(products).zip(weights) {
                for j in 0..4 {
                    let v = neg_alpha.mul_add(ap[j], r[j]);
                    let z = v * d[j];
                    r[j] = v;
                    ap[j] = z;
                    rr[j] = v.mul_add(v, rr[j]);
                    rz[j] = v.mul_add(z, rz[j]);
                }
            }
            let mut rr_tail = 0.0;
            let mut rz_tail = 0.0;
            for ((r, ap), &d) in r_tail.iter_mut().zip(ap_tail).zip(d_tail) {
                *r = neg_alpha.mul_add(*ap, *r);
                *ap = *r * d;
                rr_tail = r.mul_add(*r, rr_tail);
                rz_tail = r.mul_add(*ap, rz_tail);
            }
            let sum = |v: [f64; 4]| (v[0] + v[1]) + (v[2] + v[3]);
            (sum(rr) + rr_tail, Inner(sum(rz) + rz_tail, 0))
        },
    )
}

struct Coordinates<'a> {
    a: CscView<'a, f64>,
    b: &'a [f64],
    jacobi: &'a mut [f64],
    exps: &'a mut [usize],
    scale: f64,
    inv_scale: f64,
    shift: i32,
    norm_shift: i32,
    norm_b: f64,
    tol: f64,
    max_iter: usize,
}

impl Coordinates<'_> {
    fn mul<const EQ: bool>(&self, x: &[f64], y: &mut [f64]) -> Result<()> {
        if !EQ {
            // Both triangles were checked exactly at entry. Gathering the
            // matching column preserves the order of the former row updates.
            // The next curvature or residual check catches non-finite products.
            gather_csc(self.a, x, y);
            return Ok(());
        }
        validate_finite_slice(x, "PCG working vector")?;
        y.fill(0.0);
        for (j, &xj) in x.iter().enumerate() {
            if xj == 0.0 {
                continue;
            }
            let ej = self.exps[j] as i32;
            if let Some((rows, vals)) = self.a.col_entries(j) {
                for (&i, &v) in rows.iter().zip(vals) {
                    let c = checked_scale(v, ej + self.exps[i] as i32)?;
                    y[i] = c.mul_add(xj, y[i]);
                }
            }
        }
        if y.iter().any(|v| !v.is_finite()) {
            return Err(unstable("PCG equilibrated product overflow"));
        }
        Ok(())
    }

    // r' = 2^s D r.  A transient residual can exceed f64 in caller units,
    // even when the solution is representable. Keep an explicit exponent on
    // both the working vector and its norm until the tolerance comparison.
    fn norm<const EQ: bool>(&self, r: &[f64], work: &mut [f64]) -> Inner {
        if !EQ {
            return Inner(l2_norm(r), 0);
        }
        let mut max_exp = i32::MIN;
        for (&ri, &ei) in r.iter().zip(self.exps.iter()) {
            if !ri.is_finite() {
                return Inner(f64::NAN, 0);
            }
            if ri != 0.0 {
                max_exp = max_exp.max(pow2_exponent(ri.abs()) - ei as i32);
            }
        }
        if max_exp == i32::MIN {
            return Inner(0.0, 0);
        }
        let shift = 64 - max_exp;
        for ((v, &ri), &ei) in work.iter_mut().zip(r).zip(self.exps.iter()) {
            *v = scale_by_pow2_exp(ri, shift - ei as i32);
        }
        Inner(l2_norm(work), self.norm_shift - self.shift - shift)
    }

    #[inline]
    fn converged<const EQ: bool>(&self, norm: Inner) -> bool {
        let tol = if EQ {
            scale_by_pow2_exp(self.tol, -norm.1)
        } else {
            self.tol
        };
        within_tolerance(norm.0, self.norm_b, tol)
    }

    fn true_residual<const EQ: bool>(
        &self,
        x: &[f64],
        r: &mut [f64],
        ap: &mut [f64],
    ) -> Result<Inner> {
        if EQ {
            // SPD inputs store both triangles. Gather a row from its matching
            // column to reuse a single stack accumulator. Retain the low part
            // of each product before subtracting large nearly equal terms.
            use linearspan_core::{ExactAccumulator, two_prod};
            let mut sum = ExactAccumulator::new();
            for (j, (rj, &bj)) in r.iter_mut().zip(self.b).enumerate() {
                let ej = self.exps[j] as i32;
                sum.reset();
                sum.add(scale_by_pow2_exp(bj, self.shift + ej));
                if let Some((rows, vals)) = self.a.col_entries(j) {
                    for (&i, &v) in rows.iter().zip(vals) {
                        let c = checked_scale(v, ej + self.exps[i] as i32)?;
                        let (hi, lo) = two_prod(-c, x[i]);
                        sum.add(hi);
                        sum.add(lo);
                    }
                }
                *rj = sum
                    .finalize_checked()
                    .ok_or_else(|| unstable("PCG checked residual overflowed"))?;
            }
        } else {
            self.mul::<EQ>(x, r)?;
            for (ri, &bi) in r.iter_mut().zip(self.b) {
                *ri = bi * self.inv_scale - *ri;
            }
        }
        Ok(self.norm::<EQ>(r, ap))
    }

    fn restore<const EQ: bool>(
        &self,
        x: &mut [f64],
        p: &mut [f64],
        r: &mut [f64],
        ap: &mut [f64],
    ) -> Result<()> {
        if !EQ && self.scale == 1.0 {
            return Ok(());
        }
        let common = pow2_exponent(self.scale);
        let mut rounded = false;
        for (i, (xi, saved)) in x.iter_mut().zip(p.iter_mut()).enumerate() {
            let k = if EQ {
                self.exps[i] as i32 - self.shift
            } else {
                common
            };
            let value = checked_solution(*xi, k)?;
            let roundtrip = scale_by_pow2_exp(value, -k);
            rounded |= roundtrip != *xi;
            *saved = roundtrip;
            *xi = value;
        }
        if rounded {
            let n = self.true_residual::<EQ>(p, r, ap)?;
            if !n.0.is_finite() || !self.converged::<EQ>(n) {
                return Err(unstable("Stored PCG result fails the requested tolerance"));
            }
        }
        Ok(())
    }

    fn precondition<const EQ: bool>(&self, r: &[f64], z: &mut [f64]) -> Result<Inner> {
        for ((zi, &d), &ri) in z.iter_mut().zip(self.jacobi.iter()).zip(r) {
            *zi = if EQ { ri / d } else { d * ri };
        }
        Inner::of::<EQ>(r, z)?.positive_rz()
    }

    fn iterate<'a, const EQ: bool>(
        &self,
        x: &mut [f64],
        r: &mut [f64],
        mut p: &'a mut [f64],
        mut ap: &'a mut [f64],
    ) -> Result<usize> {
        let mut norm = if x.iter().all(|v| *v == 0.0) {
            Inner(self.norm_b, 0)
        } else {
            self.true_residual::<EQ>(x, r, ap)?
        };
        if !norm.0.is_finite() {
            return Err(unstable("PCG invalid initial residual norm"));
        }
        if self.converged::<EQ>(norm) {
            self.restore::<EQ>(x, p, r, ap)?;
            return Ok(0);
        }
        // A small recursive residual in the equilibrated system is also a
        // reason to recompute it. Only caller-coordinate norms certify success.
        let check_level = if EQ { self.tol * l2_norm(r) } else { 0.0 };
        let mut rz = self.precondition::<EQ>(r, p)?;
        for iter in 1..=self.max_iter {
            self.mul::<EQ>(p, ap)?;
            let pap = Inner::of::<EQ>(p, ap)?;
            if !pap.0.is_finite() {
                return Err(unstable("PCG non-finite curvature"));
            }
            if pap.0 <= 0.0 {
                return Err(Error::NotPositiveDefinite {
                    pivot_index: iter - 1,
                    pivot_value: pap.0,
                });
            }
            let alpha = rz.ratio::<EQ>(pap);
            if !alpha.is_finite() || alpha <= 0.0 {
                return Err(unstable("PCG invalid step"));
            }
            axpy(alpha, p, x)?;
            let mut next = Inner(0.0, 0);
            norm = if EQ {
                axpy(-alpha, ap, r)?;
                self.norm::<true>(r, ap)
            } else {
                let (square, rho) = update_residual(-alpha, r, ap, self.jacobi);
                next = rho;
                // Use the scaled, compensated norm near the stopping boundary
                // and whenever squaring may have lost the residual's scale.
                let estimate = square.sqrt();
                if square.is_normal() && estimate > 2.0 * (self.tol * self.norm_b) {
                    Inner(estimate, 0)
                } else {
                    self.norm::<false>(r, ap)
                }
            };
            if !norm.0.is_finite() {
                return Err(unstable("PCG invalid recursive residual norm"));
            }
            if self.converged::<EQ>(norm)
                || iter == self.max_iter
                || (EQ && l2_norm(r) <= check_level)
            {
                norm = self.true_residual::<EQ>(x, r, ap)?;
                if !norm.0.is_finite() {
                    return Err(unstable("PCG invalid true residual norm"));
                }
                if self.converged::<EQ>(norm) {
                    self.restore::<EQ>(x, p, r, ap)?;
                    return Ok(iter);
                }
                if iter == self.max_iter {
                    break;
                }
                rz = self.precondition::<EQ>(r, p)?;
                continue;
            }
            // A zero preconditioned inner product at exact convergence
            // is valid. Check it only when another step is actually needed.
            if EQ {
                next = self.precondition::<true>(r, ap)?;
            } else {
                next = next.positive_rz()?;
            }
            let beta = next.ratio::<EQ>(rz);
            if !beta.is_finite() {
                return Err(unstable("PCG non-finite direction update"));
            }
            // Ap now holds z. Form p_new = z + beta p and exchange roles.
            axpy(beta, p, ap)?;
            std::mem::swap(&mut p, &mut ap);
            rz = next;
        }
        let rel_res = norm.ratio::<EQ>(Inner(self.norm_b, 0));
        Err(Error::ConvergenceFailure {
            algorithm: "Jacobi-PCG".to_owned(),
            iterations: self.max_iter,
            detail: format!(
                "relative residual {rel_res:.3e} exceeded tolerance {:.3e}",
                self.tol
            ),
        })
    }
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
    /// of iterations executed. Successful solves allocate nothing inside the CG loop.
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
    fn overflowing_product_is_a_working_error_with_finite_inputs() {
        // The finite, indefinite matrix overflows Ap before the first
        // curvature test. The supplied right hand side is valid.
        let a = tridiag_spd(2, 1., f64::MAX);
        assert!(matches!(
            a.solve_spd_cg(&[2., 2.], 1e-12, 8),
            Err(Error::NumericalInstability { .. })
        ));
    }

    #[test]
    fn fused_update_preserves_each_fma_and_blas_reduction() {
        let e = f64::EPSILON;
        let tiny = f64::from_bits(1);
        let inputs = [
            (-1.0, 1.0 - e, 1.0),
            (tiny, -tiny, 2.0),
            (-0.0, -0.0, 1.0),
            (1e90, -1e60, 0.1),
            (-1e-100, 2e-99, 0.75),
            (0.375, 13.25, 2.75),
            (1e-6, -3e-3, 0.125),
        ];
        for n in 0..=67 {
            let mut r = vec![7.0; n + 2];
            let mut ap = vec![11.0; n + 2];
            let mut d = Vec::new();
            let mut reference = Vec::new();
            let mut z = Vec::new();
            let step = 1.0 + e;
            for (i, &(ri, ai, di)) in inputs.iter().cycle().take(n).enumerate() {
                r[i + 1] = ri;
                ap[i + 1] = ai;
                d.push(di);
                let v = step.mul_add(ai, ri);
                reference.push(v);
                z.push(di * v);
            }
            let (square, rho) = super::update_residual(step, &mut r[1..=n], &mut ap[1..=n], &d);
            let bits = |x: &[f64]| x.iter().copied().map(f64::to_bits).collect::<Vec<_>>();
            assert_eq!(bits(&r[1..=n]), bits(&reference));
            assert_eq!(bits(&ap[1..=n]), bits(&z));
            assert_eq!(
                square.to_bits(),
                linearspan_blas::dot(&reference, &reference)
                    .unwrap()
                    .to_bits()
            );
            assert_eq!(
                rho.0.to_bits(),
                linearspan_blas::dot(&reference, &z).unwrap().to_bits()
            );
            assert_eq!((r[0], r[n + 1], ap[0], ap[n + 1]), (7., 7., 11., 11.));
        }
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
