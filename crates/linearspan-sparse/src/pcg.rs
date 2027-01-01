//! Preconditioned Conjugate Gradient (PCG) solvers for symmetric positive definite sparse CSC
//! matrices ([`solve_spd_cg_into`]) and matrix-free linear operators ([`solve_spd_cg_op_into`],
//! [`solve_spd_cg_op_unpreconditioned_into`]).

use linearspan_blas::{
    axpy,
    blas1::{dot_4way, with_fma},
};
use linearspan_core::norm::{pow2_exponent, scale_by_pow2_exp};
use linearspan_core::{Error, Result, Workspace, exact_pow2_scale, l2_norm};

use crate::csc::{CscMat, CscView};
use crate::equilibration::{checked_scale, checked_solution, common_shift};
use crate::spmv::{gather_csc, gather_csc_and_dot};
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

/// Return the 64-byte aligned [`Workspace`] budget for [`solve_spd_cg_op_into`] and
/// [`solve_spd_cg_op_unpreconditioned_into`] on an `n`-dimensional linear system.
///
/// Reserves four disjoint aligned length-`n` vectors (`r`, `z`, `p`, `ap`) so repeated matrix-free
/// solves execute with strictly `0` heap allocations.
///
/// # Errors
///
/// Returns [`Error::AllocationFailed`] if the budget cannot fit in one allocation.
pub fn pcg_op_workspace_bytes(n: usize) -> Result<usize> {
    Workspace::bytes_for::<f64>(n)?
        .checked_mul(4)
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

// Single-pass diagonal extraction and symmetry check.
// Sorted CSC indices let us check both triangles in O(n + nnz) time while
// extracting the diagonal entries and tracking whether equilibration is needed.
// Any missing or non-positive diagonal takes error precedence over asymmetry,
// leaving `x` untouched on failure.
fn validate_diag_and_symmetry(
    a: CscView<'_, f64>,
    jacobi: &mut [f64],
    cursor: &mut [usize],
) -> Result<bool> {
    const LIMIT: f64 = (1_u64 << 32) as f64;
    let n = a.ncols();
    let ptr = a.col_ptr();
    let rows = a.row_idx();
    let vals = a.values();
    cursor.copy_from_slice(&ptr[..n]);

    let mut wide = false;
    let mut asym: Option<(usize, usize)> = None;
    for (j, slot) in jacobi.iter_mut().enumerate() {
        let mut d = 0.0_f64;
        for k in ptr[j]..ptr[j + 1] {
            let i = rows[k];
            let v = vals[k];
            if i == j {
                d = v;
            }
            if v == 0.0 || asym.is_some() {
                continue;
            }
            let pos = &mut cursor[i];
            while *pos < ptr[i + 1] && vals[*pos] == 0.0 {
                *pos += 1;
            }
            if *pos == ptr[i + 1] || rows[*pos] != j || vals[*pos] != v {
                asym = Some((i, j));
            } else {
                *pos += 1;
            }
        }
        if !d.is_finite() || d <= 0.0 {
            return Err(Error::NotPositiveDefinite {
                pivot_index: j,
                pivot_value: d,
            });
        }
        *slot = d;
        wide |= !(1.0 / LIMIT..=LIMIT).contains(&d);
    }
    if let Some((i, j)) = asym {
        return Err(Error::InvalidInput {
            detail: format!("PCG matrix is asymmetric at ({i}, {j})"),
        });
    }
    Ok(wide)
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

    let wide = validate_diag_and_symmetry(a, jacobi, exps)?;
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

    #[cold]
    fn of_scaled(x: &[f64], y: &[f64]) -> Result<Self> {
        if x.iter().any(|v| !v.is_finite()) || y.iter().any(|v| !v.is_finite()) {
            return Err(unstable("PCG working inner product lost range"));
        }
        let max_x = x.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
        let max_y = y.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
        if max_x == 0.0 || max_y == 0.0 {
            return Ok(Self(0.0, 0));
        }
        let ex = pow2_exponent(max_x);
        let ey = pow2_exponent(max_y);
        let mut s = 0.0_f64;
        let mut c = 0.0_f64;
        for (&u, &v) in x.iter().zip(y) {
            crate::neumaier_add(
                &mut s,
                &mut c,
                scale_by_pow2_exp(u, -ex) * scale_by_pow2_exp(v, -ey),
            );
        }
        let exp = ex
            .checked_add(ey)
            .ok_or_else(|| unstable("PCG inner product exponent overflow"))?;
        Ok(Self(s + c, exp))
    }

    fn positive_rz(self) -> Result<Self> {
        if !self.0.is_finite() || self.0 <= 0.0 {
            return Err(unstable("PCG invalid preconditioned inner product"));
        }
        Ok(self)
    }

    #[inline]
    fn ratio<const EQ: bool>(self, den: Self) -> f64 {
        if EQ || self.1 != den.1 {
            let es = pow2_exponent(self.0);
            let ed = pow2_exponent(den.0);
            let q = scale_by_pow2_exp(self.0, -es) / scale_by_pow2_exp(den.0, -ed);
            let exp_diff = (i64::from(self.1) + i64::from(es)) - (i64::from(den.1) + i64::from(ed));
            scale_by_pow2_exp(q, exp_diff.clamp(-3000, 3000) as i32)
        } else {
            self.0 / den.0
        }
    }
}

#[inline(always)]
fn update_x_and_residual_inner(
    alpha: f64,
    neg_alpha: f64,
    direction: &[f64],
    solution: &mut [f64],
    residual: &mut [f64],
    product: &mut [f64],
    inv_diag: &[f64],
) -> (f64, Inner) {
    let mut rr = [0.0; 4];
    let mut rz = [0.0; 4];
    let (ps, p_tail) = direction.as_chunks::<4>();
    let (xs, x_tail) = solution.as_chunks_mut::<4>();
    let (rows, r_tail) = residual.as_chunks_mut::<4>();
    let (products, ap_tail) = product.as_chunks_mut::<4>();
    let (weights, d_tail) = inv_diag.as_chunks::<4>();
    for ((((p, x), r), ap), d) in ps.iter().zip(xs).zip(rows).zip(products).zip(weights) {
        let pv = *p;
        let mut xv = *x;
        let apv = *ap;
        let rv = *r;
        let dv = *d;
        let mut v = [0.0; 4];
        let mut z = [0.0; 4];
        for j in 0..4 {
            xv[j] = alpha.mul_add(pv[j], xv[j]);
            v[j] = neg_alpha.mul_add(apv[j], rv[j]);
            z[j] = v[j] * dv[j];
            rr[j] = v[j].mul_add(v[j], rr[j]);
            rz[j] = v[j].mul_add(z[j], rz[j]);
        }
        *x = xv;
        *r = v;
        *ap = z;
    }
    let mut rr_tail = 0.0;
    let mut rz_tail = 0.0;
    for ((((&p, x), r), ap), &d) in p_tail
        .iter()
        .zip(x_tail)
        .zip(r_tail)
        .zip(ap_tail)
        .zip(d_tail)
    {
        *x = alpha.mul_add(p, *x);
        *r = neg_alpha.mul_add(*ap, *r);
        *ap = *r * d;
        rr_tail = r.mul_add(*r, rr_tail);
        rz_tail = r.mul_add(*ap, rz_tail);
    }
    let sum = |v: [f64; 4]| (v[0] + v[1]) + (v[2] + v[3]);
    (sum(rr) + rr_tail, Inner(sum(rz) + rz_tail, 0))
}

// In ordinary coordinates Ap dies after `r -= alpha Ap`. Fuse `x += alpha p`,
// `r -= alpha Ap`, `z = D^-1 r` (written in place of Ap), `rᵀr`, and `rᵀz`
// into one cache-resident streaming pass. Keep exactly the four-lane reduction
// and separate tail of the BLAS dot kernel. The first value screens for
// convergence; the second drives the recurrence.
fn update_x_and_residual(
    alpha: f64,
    direction: &[f64],
    solution: &mut [f64],
    residual: &mut [f64],
    product: &mut [f64],
    inv_diag: &[f64],
) -> (f64, Inner) {
    let neg_alpha = -alpha;
    with_fma(
        #[inline(always)]
        move || {
            update_x_and_residual_inner(
                alpha, neg_alpha, direction, solution, residual, product, inv_diag,
            )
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
        if !EQ {
            let jacobi: &[f64] = self.jacobi;
            let rz = with_fma(
                #[inline(always)]
                || precondition_ordinary_inner(r, jacobi, z),
            );
            if rz.is_normal() && rz > 0.0 {
                return Ok(Inner(rz, 0));
            }
            return Inner::of_scaled(r, z)?.positive_rz();
        }
        for ((zi, &d), &ri) in z.iter_mut().zip(self.jacobi.iter()).zip(r) {
            *zi = ri / d;
        }
        Inner::of::<true>(r, z)?.positive_rz()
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
            let pap = if EQ {
                self.mul::<true>(p, ap)?;
                Inner::of::<true>(p, ap)?
            } else {
                let raw = gather_csc_and_dot(self.a, p, ap);
                if raw.is_normal() && raw > 0.0 {
                    Inner(raw, 0)
                } else {
                    Inner::of_scaled(p, ap)?
                }
            };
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
            let mut next = Inner(0.0, 0);
            norm = if EQ {
                axpy(alpha, p, x)?;
                axpy(-alpha, ap, r)?;
                self.norm::<true>(r, ap)
            } else {
                let (square, rho) = update_x_and_residual(alpha, p, x, r, ap, self.jacobi);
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
            } else if !next.0.is_normal() || next.0 <= 0.0 {
                next = Inner::of_scaled(r, ap)?.positive_rz()?;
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

/// Dyadic inner product `mant * 2^exp` for matrix-free PCG step and direction ratios.
///
/// Uses the single-pass 4-way FMA reduction in ordinary ranges, exact fixed-point replay on
/// cancelling products within binary64 range, and power-of-two rescaled Neumaier summation when
/// extreme operator magnitudes push `u^T v` beyond `f64::MAX` or below `2^-1074`.
#[derive(Copy, Clone, Debug)]
struct DyadicInner(f64, i32);

impl DyadicInner {
    #[cold]
    fn of_fallback(u: &[f64], v: &[f64]) -> Result<Self> {
        if let Ok(exact) = linearspan_core::exact::sum_triple_products(
            u.iter().zip(v.iter()).map(|(&x, &y)| [x, y, 1.0]),
        ) && (exact == 0.0 || exact.is_normal())
        {
            return Ok(Self(exact, 0));
        }
        let max_u = u.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
        let max_v = v.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
        if max_u == 0.0 || max_v == 0.0 {
            return Ok(Self(0.0, 0));
        }
        let eu = pow2_exponent(max_u);
        let ev = pow2_exponent(max_v);
        let mut s = 0.0_f64;
        let mut c = 0.0_f64;
        for (&ui, &vi) in u.iter().zip(v.iter()) {
            crate::neumaier_add(
                &mut s,
                &mut c,
                scale_by_pow2_exp(ui, -eu) * scale_by_pow2_exp(vi, -ev),
            );
        }
        let exp = eu
            .checked_add(ev)
            .ok_or_else(|| unstable("PCG inner product exponent overflow"))?;
        Ok(Self(s + c, exp))
    }

    fn of(u: &[f64], v: &[f64]) -> Result<Self> {
        if let Some(sum) = dot_4way(u, v)?
            && sum.is_normal()
            && sum > 0.0
        {
            return Ok(Self(sum, 0));
        }
        Self::of_fallback(u, v)
    }

    // Fuse callback output finiteness verification with `dot_4way(u, v)`:
    // Because `u` is already finite and IEEE-754 FMA maps both `0.0 * ±Inf`
    // and `x * NaN` to `NaN` (which is absorbing under `+`), a normal positive
    // `dot_4way` result proves every entry of `v` is finite without an extra scan.
    #[inline]
    fn of_checked_rhs(u: &[f64], v: &[f64], non_finite_msg: &str) -> Result<Self> {
        if let Some(sum) = dot_4way(u, v)?
            && sum.is_normal()
            && sum > 0.0
        {
            return Ok(Self(sum, 0));
        }
        if v.iter().any(|x| !x.is_finite()) {
            return Err(unstable(non_finite_msg));
        }
        Self::of_fallback(u, v)
    }

    #[inline]
    fn as_f64(self) -> f64 {
        scale_by_pow2_exp(self.0, self.1)
    }

    #[inline]
    fn ratio(self, den: Self) -> f64 {
        if self.1 != den.1 {
            let es = pow2_exponent(self.0);
            let ed = pow2_exponent(den.0);
            let q = scale_by_pow2_exp(self.0, -es) / scale_by_pow2_exp(den.0, -ed);
            let exp_diff = (i64::from(self.1) + i64::from(es)) - (i64::from(den.1) + i64::from(ed));
            scale_by_pow2_exp(q, exp_diff.clamp(-3000, 3000) as i32)
        } else {
            self.0 / den.0
        }
    }
}

#[inline(always)]
fn precondition_ordinary_inner(r: &[f64], jacobi: &[f64], z: &mut [f64]) -> f64 {
    let mut acc = [0.0_f64; 4];
    let (rc, rt) = r.as_chunks::<4>();
    let (dc, dt) = jacobi.as_chunks::<4>();
    let (zc, zt) = z.as_chunks_mut::<4>();
    for ((r4, d4), z4) in rc.iter().zip(dc).zip(zc) {
        let rv = *r4;
        let dv = *d4;
        let mut zv = [0.0_f64; 4];
        for j in 0..4 {
            let v = rv[j] * dv[j];
            zv[j] = v;
            acc[j] = rv[j].mul_add(v, acc[j]);
        }
        *z4 = zv;
    }
    let mut tail = 0.0_f64;
    for ((&ri, &di), zi) in rt.iter().zip(dt).zip(zt) {
        let v = ri * di;
        *zi = v;
        tail = ri.mul_add(v, tail);
    }
    ((acc[0] + acc[1]) + (acc[2] + acc[3])) + tail
}

#[inline(always)]
fn update_op_x_and_r_inner(
    alpha: f64,
    neg_alpha: f64,
    p: &[f64],
    x: &mut [f64],
    ap: &[f64],
    r: &mut [f64],
) -> (f64, bool) {
    let mut rr = [0.0_f64; 4];
    let mut x_chk = [0.0_f64; 4];
    let (pc, pt) = p.as_chunks::<4>();
    let (xc, xt) = x.as_chunks_mut::<4>();
    let (apc, apt) = ap.as_chunks::<4>();
    let (rc, rt) = r.as_chunks_mut::<4>();
    for (((p4, x4), ap4), r4) in pc.iter().zip(xc).zip(apc).zip(rc) {
        let pv = *p4;
        let mut xv = *x4;
        let apv = *ap4;
        let mut rv = *r4;
        for j in 0..4 {
            let xnew = alpha.mul_add(pv[j], xv[j]);
            xv[j] = xnew;
            x_chk[j] += xnew * 0.0;
            let rnew = neg_alpha.mul_add(apv[j], rv[j]);
            rv[j] = rnew;
            rr[j] = rnew.mul_add(rnew, rr[j]);
        }
        *x4 = xv;
        *r4 = rv;
    }
    let mut rr_tail = 0.0_f64;
    let mut x_tail = 0.0_f64;
    for (((&pv, xv), &apv), rv) in pt.iter().zip(xt).zip(apt).zip(rt) {
        let xnew = alpha.mul_add(pv, *xv);
        *xv = xnew;
        x_tail += xnew * 0.0;
        let rnew = neg_alpha.mul_add(apv, *rv);
        *rv = rnew;
        rr_tail = rnew.mul_add(rnew, rr_tail);
    }
    let x_finite = ((x_chk[0] + x_chk[1]) + (x_chk[2] + x_chk[3]) + x_tail).is_finite();
    let square = ((rr[0] + rr[1]) + (rr[2] + rr[3])) + rr_tail;
    (square, x_finite)
}

// Single streaming pass for matrix-free PCG: updates `x += alpha * p` (tracking
// finiteness in registers via `x - x`), updates `r -= alpha * ap`, and computes
// the exact 4-lane BLAS dot sum `rᵀr`.
fn update_op_x_and_r(
    alpha: f64,
    p: &[f64],
    x: &mut [f64],
    ap: &[f64],
    r: &mut [f64],
) -> (f64, bool) {
    let neg_alpha = -alpha;
    with_fma(
        #[inline(always)]
        move || update_op_x_and_r_inner(alpha, neg_alpha, p, x, ap, r),
    )
}

#[inline(always)]
fn update_op_direction_unprecond_inner(beta: f64, r: &[f64], p: &mut [f64]) {
    let (rc, rt) = r.as_chunks::<4>();
    let (pc, pt) = p.as_chunks_mut::<4>();
    for (r4, p4) in rc.iter().zip(pc) {
        let rv = *r4;
        let mut pv = *p4;
        for j in 0..4 {
            pv[j] = beta.mul_add(pv[j], rv[j]);
        }
        *p4 = pv;
    }
    for (&rv, pv) in rt.iter().zip(pt) {
        *pv = beta.mul_add(*pv, rv);
    }
}

fn update_op_direction_unprecond(beta: f64, r: &[f64], p: &mut [f64]) {
    with_fma(
        #[inline(always)]
        move || update_op_direction_unprecond_inner(beta, r, p),
    );
}

#[inline]
fn apply_checked_op<F>(
    op: &mut F,
    input: &[f64],
    output: &mut [f64],
    non_finite_msg: &str,
) -> Result<()>
where
    F: FnMut(&[f64], &mut [f64]) -> Result<()>,
{
    op(input, output)?;
    if output.iter().any(|v| !v.is_finite()) {
        return Err(unstable(non_finite_msg));
    }
    Ok(())
}

#[allow(
    clippy::too_many_arguments,
    reason = "Internal zero-allocation helper passes the four disjoint workspace slices and scaling scalars explicitly."
)]
fn restore_op_solution<FA>(
    x: &mut [f64],
    unscaled_x: &mut [f64],
    roundtrip_x: &mut [f64],
    r: &mut [f64],
    ap: &mut [f64],
    b: &[f64],
    scale: f64,
    inv_scale: f64,
    norm_b: f64,
    tol: f64,
    apply_a: &mut FA,
) -> Result<()>
where
    FA: FnMut(&[f64], &mut [f64]) -> Result<()>,
{
    if scale == 1.0 {
        return Ok(());
    }
    let common_exp = pow2_exponent(scale);
    let mut rounded = false;
    for ((&xi_scaled, dst), rt) in x
        .iter()
        .zip(unscaled_x.iter_mut())
        .zip(roundtrip_x.iter_mut())
    {
        let val = checked_solution(xi_scaled, common_exp)?;
        let back = scale_by_pow2_exp(val, -common_exp);
        rounded |= back != xi_scaled;
        *dst = val;
        *rt = back;
    }
    if rounded {
        apply_checked_op(
            apply_a,
            roundtrip_x,
            ap,
            "PCG operator callback produced non-finite output",
        )?;
        for ((ri, &bi), &axi) in r.iter_mut().zip(b.iter()).zip(ap.iter()) {
            *ri = bi * inv_scale - axi;
        }
        let res_norm = l2_norm(r);
        if !res_norm.is_finite() || !within_tolerance(res_norm, norm_b, tol) {
            return Err(unstable("Stored PCG result fails the requested tolerance"));
        }
    }
    x.copy_from_slice(unscaled_x);
    Ok(())
}

/// Solve a symmetric positive definite linear system `A x = b` via matrix-free Preconditioned
/// Conjugate Gradient (PCG) using caller-supplied linear operator and preconditioner closures.
///
/// Both `apply_a(v, av)` (writing `av <- A v`) and `apply_precond(r, z)` (writing `z <- M^-1 r`)
/// must represent symmetric positive definite linear operators of order `n`. The slice `x` serves
/// as the initial guess (zero-fill for a cold start) and is overwritten with the converged
/// solution.
///
/// Performs strictly `0` heap allocations inside the PCG loop when `ws` holds at least
/// [`pcg_op_workspace_bytes`]`(n)` bytes.
///
/// Returns the number of iterations executed upon certifying the true relative residual
/// `||b - A x||_2 <= tol * ||b||_2` (recomputing `b - A x` directly before accepting convergence
/// so recursive residual drift cannot trigger premature termination). When `n == 0`, returns
/// `Ok(0)`; when `b` is identically zero, overwrites `x` with `0.0` and returns `Ok(0)`.
///
/// # Errors
///
/// Returns:
/// - [`Error::DimensionMismatch`] if `b.len() != n` or `x.len() != n`,
/// - [`Error::InvalidInput`] if `tol` is non-finite or `<= 0.0`,
/// - [`Error::NonFiniteInput`] if `b` or `x` contains `NaN` or infinite values,
/// - [`Error::AllocationFailed`] if `ws` cannot grow to [`pcg_op_workspace_bytes`]`(n)`,
/// - Any [`Error`] returned directly by `apply_a` or `apply_precond`,
/// - [`Error::NotPositiveDefinite`] if non-positive operator curvature `p^T A p <= 0.0` or
///   non-positive preconditioner curvature `r^T M^-1 r <= 0.0` is observed (`pivot_index` reports
///   the zero-based iteration index),
/// - [`Error::NumericalInstability`] if a callback writes non-finite values, scaling loses input
///   bits, an intermediate overflows, or restoring `x` to caller units flushes a nonzero component
///   to zero or violates `tol`,
/// - [`Error::ConvergenceFailure`] if `max_iter` iterations elapse without meeting `tol`.
///
/// Upfront validation errors (dimensions, `tol`, and finiteness of `b` and `x`) leave `x`
/// unmodified without invoking callbacks. On any `Err` returned after scaling or iteration begins,
/// the contents of `x` are unspecified.
///
/// # Examples
///
/// ```
/// use linearspan_core::Workspace;
/// use linearspan_sparse::pcg::{pcg_op_workspace_bytes, solve_spd_cg_op_into};
///
/// let mut ws = Workspace::with_capacity_bytes(pcg_op_workspace_bytes(2)?)?;
/// let b = [2.0, 7.0];
/// let mut x = [0.0; 2];
/// let iters = solve_spd_cg_op_into(
///     2,
///     |v, av| {
///         av[0] = 4.0 * v[0] - v[1];
///         av[1] = -v[0] + 4.0 * v[1];
///         Ok(())
///     },
///     |r, z| {
///         z[0] = 0.25 * r[0];
///         z[1] = 0.25 * r[1];
///         Ok(())
///     },
///     &b,
///     &mut x,
///     1e-12,
///     10,
///     &mut ws,
/// )?;
/// assert!(iters <= 2);
/// assert!((x[0] - 1.0).abs() <= 1e-12 && (x[1] - 2.0).abs() <= 1e-12);
/// # Ok::<(), linearspan_core::Error>(())
/// ```
#[allow(
    clippy::too_many_arguments,
    reason = "Matrix-free PCG takes explicit order, operator, preconditioner, RHS, iterate, tolerance, iteration cap, and workspace."
)]
pub fn solve_spd_cg_op_into<FA, FM>(
    n: usize,
    apply_a: FA,
    apply_precond: FM,
    b: &[f64],
    x: &mut [f64],
    tol: f64,
    max_iter: usize,
    ws: &mut Workspace,
) -> Result<usize>
where
    FA: FnMut(&[f64], &mut [f64]) -> Result<()>,
    FM: FnMut(&[f64], &mut [f64]) -> Result<()>,
{
    solve_spd_cg_op_core::<false, FA, FM>(n, apply_a, apply_precond, b, x, tol, max_iter, ws)
}

#[allow(
    clippy::too_many_arguments,
    reason = "Internal matrix-free PCG driver takes explicit order, callbacks, RHS, iterate, tolerance, iteration cap, and workspace."
)]
fn solve_spd_cg_op_core<const UNPRECOND: bool, FA, FM>(
    n: usize,
    mut apply_a: FA,
    mut apply_precond: FM,
    b: &[f64],
    x: &mut [f64],
    tol: f64,
    max_iter: usize,
    ws: &mut Workspace,
) -> Result<usize>
where
    FA: FnMut(&[f64], &mut [f64]) -> Result<()>,
    FM: FnMut(&[f64], &mut [f64]) -> Result<()>,
{
    if b.len() != n {
        return Err(Error::DimensionMismatch {
            context: "matrix-free PCG right-hand side b".to_owned(),
            expected: n,
            actual: b.len(),
        });
    }
    if x.len() != n {
        return Err(Error::DimensionMismatch {
            context: "matrix-free PCG solution buffer x".to_owned(),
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

    let frame = ws.try_scope(pcg_op_workspace_bytes(n)?)?;
    let (r, frame) = frame.try_alloc::<f64>(n)?;
    let (mut z, frame) = frame.try_alloc::<f64>(n)?;
    let (mut p, frame) = frame.try_alloc::<f64>(n)?;
    let (ap, _) = frame.try_alloc::<f64>(n)?;

    let max_b = b.iter().fold(0.0_f64, |m, bi| m.max(bi.abs()));
    if max_b == 0.0 {
        x.fill(0.0);
        return Ok(0);
    }

    const OP_UNIT_LIMIT: f64 = (1_u64 << 32) as f64;
    let cold_start = x.iter().all(|&v| v == 0.0);
    let (scale, inv_scale) = if (1.0 / OP_UNIT_LIMIT..=OP_UNIT_LIMIT).contains(&max_b) {
        (1.0, 1.0)
    } else {
        let s = exact_pow2_scale(max_b).clamp(POW2_NEG_1000, POW2_1000);
        let inv = 1.0 / s;
        let lossless_b = s <= 1.0 || b.iter().all(|&bi| (bi * inv) * s == bi);
        let lossless_x = cold_start
            || x.iter().all(|&xi| {
                let sx = xi * inv;
                sx.is_finite() && sx * s == xi
            });
        if (lossless_b && lossless_x) || !(EXTREME_LO..=EXTREME_HI).contains(&max_b) {
            (s, inv)
        } else {
            (1.0, 1.0)
        }
    };

    for (ri, &bi) in r.iter_mut().zip(b.iter()) {
        *ri = bi * inv_scale;
        if scale > 1.0 && *ri * scale != bi {
            return Err(unstable(
                "PCG right-hand side cannot be scaled without losing bits",
            ));
        }
    }
    let norm_b = l2_norm(r);
    if !norm_b.is_finite() || norm_b <= 0.0 {
        return Err(unstable("PCG scaled right-hand side norm is invalid"));
    }

    if !cold_start && scale != 1.0 {
        for &xi in x.iter() {
            let scaled = xi * inv_scale;
            if !scaled.is_finite() || scaled * scale != xi {
                return Err(unstable("PCG initial guess cannot be scaled exactly"));
            }
        }
        for xi in x.iter_mut() {
            *xi *= inv_scale;
        }
    }

    let mut true_norm = if cold_start {
        norm_b
    } else {
        apply_checked_op(
            &mut apply_a,
            x,
            ap,
            "PCG operator callback produced non-finite output",
        )?;
        for ((ri, &bi), &axi) in r.iter_mut().zip(b.iter()).zip(ap.iter()) {
            *ri = bi * inv_scale - axi;
        }
        l2_norm(r)
    };
    if !true_norm.is_finite() {
        return Err(unstable("PCG invalid initial residual norm"));
    }
    if within_tolerance(true_norm, norm_b, tol) {
        restore_op_solution(
            x,
            z,
            p,
            r,
            ap,
            b,
            scale,
            inv_scale,
            norm_b,
            tol,
            &mut apply_a,
        )?;
        return Ok(0);
    }

    if max_iter == 0 {
        let rel_res = true_norm / norm_b;
        return Err(Error::ConvergenceFailure {
            algorithm: "PCG".to_owned(),
            iterations: 0,
            detail: format!("relative residual {rel_res:.3e} exceeded tolerance {tol:.3e}"),
        });
    }

    let mut rz = if UNPRECOND {
        p.copy_from_slice(r);
        DyadicInner::of(r, r)?
    } else {
        apply_precond(r, z)?;
        let init_rz = DyadicInner::of_checked_rhs(
            r,
            z,
            "PCG preconditioner callback produced non-finite output",
        )?;
        p.copy_from_slice(z);
        init_rz
    };
    if !rz.0.is_finite() || rz.0 <= 0.0 {
        return Err(Error::NotPositiveDefinite {
            pivot_index: 0,
            pivot_value: rz.as_f64(),
        });
    }

    for iter in 1..=max_iter {
        apply_a(p, ap)?;
        let pap =
            DyadicInner::of_checked_rhs(p, ap, "PCG operator callback produced non-finite output")?;
        if !pap.0.is_finite() || pap.0 <= 0.0 {
            return Err(Error::NotPositiveDefinite {
                pivot_index: iter - 1,
                pivot_value: pap.as_f64(),
            });
        }
        let alpha = rz.ratio(pap);
        if !alpha.is_finite() || alpha <= 0.0 {
            return Err(unstable("PCG invalid step"));
        }

        let (square, x_finite) = update_op_x_and_r(alpha, p, x, ap, r);
        if !x_finite {
            return Err(unstable("PCG iterate overflowed finite f64"));
        }
        let estimate = square.sqrt();
        let rec_norm = if square.is_normal() && estimate > 2.0 * (tol * norm_b) {
            estimate
        } else {
            l2_norm(r)
        };
        if !rec_norm.is_finite() {
            return Err(unstable("PCG invalid recursive residual norm"));
        }

        if within_tolerance(rec_norm, norm_b, tol) || iter == max_iter {
            apply_checked_op(
                &mut apply_a,
                x,
                ap,
                "PCG operator callback produced non-finite output",
            )?;
            for ((ri, &bi), &axi) in r.iter_mut().zip(b.iter()).zip(ap.iter()) {
                *ri = bi * inv_scale - axi;
            }
            true_norm = l2_norm(r);
            if !true_norm.is_finite() {
                return Err(unstable("PCG invalid true residual norm"));
            }
            if within_tolerance(true_norm, norm_b, tol) {
                restore_op_solution(
                    x,
                    z,
                    p,
                    r,
                    ap,
                    b,
                    scale,
                    inv_scale,
                    norm_b,
                    tol,
                    &mut apply_a,
                )?;
                return Ok(iter);
            }
            if iter == max_iter {
                break;
            }
            rz = if UNPRECOND {
                p.copy_from_slice(r);
                DyadicInner::of(r, r)?
            } else {
                apply_precond(r, z)?;
                let restart_rz = DyadicInner::of_checked_rhs(
                    r,
                    z,
                    "PCG preconditioner callback produced non-finite output",
                )?;
                p.copy_from_slice(z);
                restart_rz
            };
            if !rz.0.is_finite() || rz.0 <= 0.0 {
                return Err(Error::NotPositiveDefinite {
                    pivot_index: iter,
                    pivot_value: rz.as_f64(),
                });
            }
            continue;
        }

        let next_rz = if UNPRECOND {
            if square.is_normal() {
                DyadicInner(square, 0)
            } else {
                DyadicInner::of(r, r)?
            }
        } else {
            apply_precond(r, z)?;
            DyadicInner::of_checked_rhs(
                r,
                z,
                "PCG preconditioner callback produced non-finite output",
            )?
        };
        if !next_rz.0.is_finite() || next_rz.0 <= 0.0 {
            return Err(Error::NotPositiveDefinite {
                pivot_index: iter,
                pivot_value: next_rz.as_f64(),
            });
        }
        let beta = next_rz.ratio(rz);
        if !beta.is_finite() {
            return Err(unstable("PCG non-finite direction update"));
        }
        if UNPRECOND {
            update_op_direction_unprecond(beta, r, p);
        } else {
            axpy(beta, p, z)?;
            std::mem::swap(&mut p, &mut z);
        }
        rz = next_rz;
    }

    let rel_res = true_norm / norm_b;
    Err(Error::ConvergenceFailure {
        algorithm: "PCG".to_owned(),
        iterations: max_iter,
        detail: format!("relative residual {rel_res:.3e} exceeded tolerance {tol:.3e}"),
    })
}

/// Solve a symmetric positive definite linear system `A x = b` via matrix-free unpreconditioned
/// Conjugate Gradient (`M = I`) using reusable [`Workspace`] scratch.
///
/// Shares the exact inner solver of [`solve_spd_cg_op_into`] with the identity preconditioner,
/// performing strictly `0` heap allocations when `ws` holds at least
/// [`pcg_op_workspace_bytes`]`(n)` bytes.
///
/// # Errors
///
/// Same error conditions as [`solve_spd_cg_op_into`].
pub fn solve_spd_cg_op_unpreconditioned_into<FA>(
    n: usize,
    apply_a: FA,
    b: &[f64],
    x: &mut [f64],
    tol: f64,
    max_iter: usize,
    ws: &mut Workspace,
) -> Result<usize>
where
    FA: FnMut(&[f64], &mut [f64]) -> Result<()>,
{
    solve_spd_cg_op_core::<true, FA, _>(n, apply_a, |_, _| Ok(()), b, x, tol, max_iter, ws)
}

#[cfg(test)]
mod tests {
    use super::{
        pcg_op_workspace_bytes, pcg_workspace_bytes, solve_spd_cg_op_into,
        solve_spd_cg_op_unpreconditioned_into,
    };
    use crate::csc::CscMat;
    use crate::spmv::{spmv_csc, spmv_csc_into};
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
            let mut x = vec![5.0; n + 2];
            let mut r = vec![7.0; n + 2];
            let mut ap = vec![11.0; n + 2];
            let mut p = Vec::new();
            let mut d = Vec::new();
            let mut ref_x = Vec::new();
            let mut reference = Vec::new();
            let mut z = Vec::new();
            let alpha = -(1.0 + e);
            let neg_alpha = -alpha;
            for (i, &(ri, ai, di)) in inputs.iter().cycle().take(n).enumerate() {
                let xi = ri * 0.5 - ai * 0.25;
                let pi = ai + di * 0.125;
                x[i + 1] = xi;
                p.push(pi);
                r[i + 1] = ri;
                ap[i + 1] = ai;
                d.push(di);
                ref_x.push(alpha.mul_add(pi, xi));
                let v = neg_alpha.mul_add(ai, ri);
                reference.push(v);
                z.push(di * v);
            }
            let (square, rho) = super::update_x_and_residual(
                alpha,
                &p,
                &mut x[1..=n],
                &mut r[1..=n],
                &mut ap[1..=n],
                &d,
            );
            let bits = |x: &[f64]| x.iter().copied().map(f64::to_bits).collect::<Vec<_>>();
            assert_eq!(bits(&x[1..=n]), bits(&ref_x));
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
            assert_eq!(
                (x[0], x[n + 1], r[0], r[n + 1], ap[0], ap[n + 1]),
                (5., 5., 7., 7., 11., 11.)
            );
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

    #[test]
    fn matrix_free_pcg_matches_csc_jacobi_pcg_and_unpreconditioned_stencil() {
        let n = 40;
        let mut triplets = Vec::new();
        let mut inv_diag = vec![0.0; n];
        for (i, slot) in inv_diag.iter_mut().enumerate() {
            let d = 4.0 * (1.0 + (i as f64) * 5.0);
            *slot = d.recip();
            triplets.push((i, i, d));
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
        let mut ws_csc = Workspace::with_capacity_bytes(pcg_workspace_bytes(n).unwrap()).unwrap();
        let mut x_csc = vec![0.0; n];
        let iters_csc = a
            .solve_spd_cg_into(&b, &mut x_csc, tol, 500, &mut ws_csc)
            .unwrap();

        let op_bytes = pcg_op_workspace_bytes(n).unwrap();
        let mut ws_op = Workspace::with_capacity_bytes(op_bytes).unwrap();
        // Pre-poison arena with NaNs to verify clean overwrite without allocation growth.
        ws_op
            .scope()
            .try_alloc::<f64>(op_bytes / 8)
            .unwrap()
            .0
            .fill(f64::NAN);

        let mut x_op = vec![0.0; n];
        let view = a.as_view();
        let iters_op = solve_spd_cg_op_into(
            n,
            |p, ap| spmv_csc_into(view, p, ap),
            |r, z| {
                for ((zi, &ri), &di) in z.iter_mut().zip(r.iter()).zip(inv_diag.iter()) {
                    *zi = ri * di;
                }
                Ok(())
            },
            &b,
            &mut x_op,
            tol,
            500,
            &mut ws_op,
        )
        .unwrap();

        assert_eq!(iters_op, iters_csc);
        assert_eq!(ws_op.capacity_bytes(), op_bytes);
        let max_diff = x_op
            .iter()
            .zip(x_csc.iter())
            .map(|(&u, &v)| (u - v).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            max_diff < 1e-13,
            "matrix-free vs CSC PCG max diff {max_diff:e} >= 1e-13"
        );

        // Matrix-free unpreconditioned CG on a 1D discrete Laplacian stencil (never forming CSC)
        // matches `solve_spd_cg_op_into` with identity preconditioner bit-for-bit.
        let stencil = |v: &[f64], av: &mut [f64]| -> linearspan_core::Result<()> {
            for i in 0..v.len() {
                let left = if i > 0 { v[i - 1] } else { 0.0 };
                let right = if i + 1 < v.len() { v[i + 1] } else { 0.0 };
                av[i] = 3.0 * v[i] - left - right;
            }
            Ok(())
        };
        let mut b_sten = vec![0.0; n];
        stencil(&x_true, &mut b_sten).unwrap();

        let mut x_unpre = vec![0.0; n];
        let iters_unpre = solve_spd_cg_op_unpreconditioned_into(
            n,
            stencil,
            &b_sten,
            &mut x_unpre,
            1e-12,
            500,
            &mut ws_op,
        )
        .unwrap();
        assert!(iters_unpre > 0);
        assert_eq!(ws_op.capacity_bytes(), op_bytes);

        let mut x_id = vec![0.0; n];
        let iters_id = solve_spd_cg_op_into(
            n,
            stencil,
            |r, z| {
                z.copy_from_slice(r);
                Ok(())
            },
            &b_sten,
            &mut x_id,
            1e-12,
            500,
            &mut ws_op,
        )
        .unwrap();
        assert_eq!(iters_unpre, iters_id);
        for (&u, &v) in x_unpre.iter().zip(x_id.iter()) {
            assert_eq!(u.to_bits(), v.to_bits());
        }
        let max_sten_err = x_unpre
            .iter()
            .zip(x_true.iter())
            .map(|(&u, &xt)| (u - xt).abs())
            .fold(0.0_f64, f64::max);
        assert!(max_sten_err <= 1e-11);
    }

    #[test]
    fn matrix_free_pcg_warm_start_zero_rhs_empty_and_extreme_scales() {
        assert_eq!(pcg_op_workspace_bytes(0), Ok(0));
        assert!(matches!(
            pcg_op_workspace_bytes(usize::MAX),
            Err(Error::AllocationFailed { .. })
        ));

        let mut ws = Workspace::new();
        // Empty n == 0 succeeds without invoking callbacks.
        let mut called = false;
        let iters_empty = solve_spd_cg_op_unpreconditioned_into(
            0,
            |_, _| {
                called = true;
                Ok(())
            },
            &[],
            &mut [],
            1e-12,
            10,
            &mut ws,
        )
        .unwrap();
        assert_eq!(iters_empty, 0);
        assert!(!called);

        // Zero RHS zeros nonzero initial guess `x` and returns `Ok(0)` without invoking callbacks.
        let mut x_nonzero = [3.5, -2.0, 1.25, -4.0];
        let iters_zero_b = solve_spd_cg_op_unpreconditioned_into(
            4,
            |_, _| {
                called = true;
                Ok(())
            },
            &[0.0; 4],
            &mut x_nonzero,
            1e-12,
            10,
            &mut ws,
        )
        .unwrap();
        assert_eq!(iters_zero_b, 0);
        assert_eq!(x_nonzero, [0.0; 4]);
        assert!(!called);

        // Warm start from nonzero initial guess takes fewer iterations, and already-converged
        // warm start returns `Ok(0)` even with `max_iter == 0`.
        let n = 16;
        let stencil = |v: &[f64], av: &mut [f64]| -> linearspan_core::Result<()> {
            for i in 0..v.len() {
                let left = if i > 0 { v[i - 1] } else { 0.0 };
                let right = if i + 1 < v.len() { v[i + 1] } else { 0.0 };
                av[i] = 4.0 * v[i] - left - right;
            }
            Ok(())
        };
        let x_true: Vec<f64> = (0..n).map(|i| (i + 1) as f64 * 0.5).collect();
        let mut b = vec![0.0; n];
        stencil(&x_true, &mut b).unwrap();

        let mut x_cold = vec![0.0; n];
        let iters_cold =
            solve_spd_cg_op_unpreconditioned_into(n, stencil, &b, &mut x_cold, 1e-12, 100, &mut ws)
                .unwrap();
        assert!(iters_cold >= 3);

        let mut x_warm: Vec<f64> = x_true.iter().map(|&v| v * 0.999).collect();
        let iters_warm =
            solve_spd_cg_op_unpreconditioned_into(n, stencil, &b, &mut x_warm, 1e-4, 100, &mut ws)
                .unwrap();
        assert!(iters_warm < iters_cold);

        let iters_converged =
            solve_spd_cg_op_unpreconditioned_into(n, stencil, &b, &mut x_cold, 1e-12, 0, &mut ws)
                .unwrap();
        assert_eq!(iters_converged, 0);

        // Extreme RHS scales (1e-300..1e300) and extreme operator scale (A = 1e220 * I, testing
        // dyadic inner products when p^T A p exceeds 1e220).
        for scale in [1e-300, 1e-200, 1e200, 1e300] {
            let xt: Vec<f64> = (0..8).map(|i| (i as f64 + 1.0) * scale).collect();
            let mut b_scaled = vec![0.0; 8];
            stencil(&xt, &mut b_scaled).unwrap();
            let mut x_out = vec![0.0; 8];
            solve_spd_cg_op_unpreconditioned_into(
                8, stencil, &b_scaled, &mut x_out, 1e-12, 100, &mut ws,
            )
            .unwrap();
            for (&got, &want) in x_out.iter().zip(xt.iter()) {
                assert!(((got - want) / want).abs() <= 1e-11);
            }
        }

        let mut x_op_scale = [0.0; 2];
        let iters_huge_op = solve_spd_cg_op_unpreconditioned_into(
            2,
            |v, av| {
                av[0] = 1e220 * v[0];
                av[1] = 2e220 * v[1];
                Ok(())
            },
            &[1e90, 4e90],
            &mut x_op_scale,
            1e-12,
            10,
            &mut ws,
        )
        .unwrap();
        assert!(iters_huge_op <= 2);
        assert!((x_op_scale[0] - 1e-130).abs() <= 1e-142);
        assert!((x_op_scale[1] - 2e-130).abs() <= 1e-142);

        let mut x_tiny_op = [0.0; 2];
        let iters_tiny_op = solve_spd_cg_op_unpreconditioned_into(
            2,
            |v, av| {
                av[0] = 1e-220 * v[0];
                av[1] = 2e-220 * v[1];
                Ok(())
            },
            &[1e-90, 4e-90],
            &mut x_tiny_op,
            1e-12,
            10,
            &mut ws,
        )
        .unwrap();
        assert!(iters_tiny_op <= 2);
        assert!((x_tiny_op[0] - 1e130).abs() <= 1e118);
        assert!((x_tiny_op[1] - 2e130).abs() <= 1e118);

        // Subnormal stored-solution certification.
        let sub3 = [f64::from_bits(3)];
        let mut x_sub = [0.0];
        assert_eq!(
            solve_spd_cg_op_unpreconditioned_into(
                1,
                |v, av| {
                    av[0] = 2.0 * v[0];
                    Ok(())
                },
                &sub3,
                &mut x_sub,
                0.34,
                2,
                &mut ws,
            ),
            Ok(1)
        );
        assert_eq!(x_sub[0].to_bits(), 2);
        x_sub = [0.0];
        assert!(matches!(
            solve_spd_cg_op_unpreconditioned_into(
                1,
                |v, av| {
                    av[0] = 2.0 * v[0];
                    Ok(())
                },
                &sub3,
                &mut x_sub,
                0.33,
                2,
                &mut ws,
            ),
            Err(Error::NumericalInstability { .. })
        ));
    }

    #[test]
    fn matrix_free_pcg_fail_closed_indefinite_callbacks_nonfinite_and_max_iter() {
        let mut ws = Workspace::new();

        // 1. Indefinite / non-SPD `apply_a` -> `Error::NotPositiveDefinite`.
        let mut x = [0.0; 2];
        assert!(matches!(
            solve_spd_cg_op_unpreconditioned_into(
                2,
                |p, ap| {
                    ap[0] = -p[0];
                    ap[1] = 2.0 * p[1];
                    Ok(())
                },
                &[1.0, 0.0],
                &mut x,
                1e-10,
                10,
                &mut ws,
            ),
            Err(Error::NotPositiveDefinite { pivot_index: 0, .. })
        ));

        // Positive diagonal but indefinite operator [[1, 3], [3, 1]] on b = [1, -1].
        x = [0.0; 2];
        assert!(matches!(
            solve_spd_cg_op_unpreconditioned_into(
                2,
                |p, ap| {
                    ap[0] = p[0] + 3.0 * p[1];
                    ap[1] = 3.0 * p[0] + p[1];
                    Ok(())
                },
                &[1.0, -1.0],
                &mut x,
                1e-10,
                10,
                &mut ws,
            ),
            Err(Error::NotPositiveDefinite { pivot_index: 0, .. })
        ));

        // Zero operator (`p^T A p == 0.0`) -> `Error::NotPositiveDefinite`.
        x = [0.0; 2];
        assert!(matches!(
            solve_spd_cg_op_unpreconditioned_into(
                2,
                |_, ap| {
                    ap.fill(0.0);
                    Ok(())
                },
                &[1.0, 2.0],
                &mut x,
                1e-10,
                10,
                &mut ws,
            ),
            Err(Error::NotPositiveDefinite { pivot_index: 0, .. })
        ));

        // 2. Indefinite `apply_precond` (`r^T z <= 0`) -> `Error::NotPositiveDefinite`
        // (both at initial step 0 and on step 1).
        x = [0.0; 2];
        assert!(matches!(
            solve_spd_cg_op_into(
                2,
                |p, ap| {
                    ap[0] = 2.0 * p[0];
                    ap[1] = 3.0 * p[1];
                    Ok(())
                },
                |r, z| {
                    z[0] = -r[0];
                    z[1] = r[1];
                    Ok(())
                },
                &[2.0, 1.0],
                &mut x,
                1e-10,
                10,
                &mut ws,
            ),
            Err(Error::NotPositiveDefinite { pivot_index: 0, .. })
        ));

        let mut precond_calls = 0_usize;
        x = [0.0; 2];
        assert!(matches!(
            solve_spd_cg_op_into(
                2,
                |p, ap| {
                    ap[0] = 2.0 * p[0];
                    ap[1] = 5.0 * p[1];
                    Ok(())
                },
                |r, z| {
                    precond_calls += 1;
                    let sign = if precond_calls == 1 { 1.0 } else { -1.0 };
                    z[0] = sign * r[0];
                    z[1] = sign * r[1];
                    Ok(())
                },
                &[1.0, 1.0],
                &mut x,
                1e-12,
                10,
                &mut ws,
            ),
            Err(Error::NotPositiveDefinite { pivot_index: 1, .. })
        ));

        // 3. Callback returning `Err(...)` is propagated directly.
        x = [0.0; 2];
        assert_eq!(
            solve_spd_cg_op_into(
                2,
                |_, _| Err(Error::InvalidInput {
                    detail: "operator failure".to_owned(),
                }),
                |r, z| {
                    z.copy_from_slice(r);
                    Ok(())
                },
                &[1.0, 1.0],
                &mut x,
                1e-10,
                10,
                &mut ws,
            ),
            Err(Error::InvalidInput {
                detail: "operator failure".to_owned(),
            })
        );
        x = [0.0; 2];
        assert_eq!(
            solve_spd_cg_op_into(
                2,
                |p, ap| {
                    ap.copy_from_slice(p);
                    Ok(())
                },
                |_, _| Err(Error::SingularMatrix {
                    detail: "preconditioner singular".to_owned(),
                }),
                &[1.0, 1.0],
                &mut x,
                1e-10,
                10,
                &mut ws,
            ),
            Err(Error::SingularMatrix {
                detail: "preconditioner singular".to_owned(),
            })
        );

        // 4. Callbacks writing `NaN` or `±Inf` (even at a zero input component) fail closed.
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            x = [0.0; 2];
            assert!(matches!(
                solve_spd_cg_op_unpreconditioned_into(
                    2,
                    |p, ap| {
                        ap[0] = p[0];
                        ap[1] = bad;
                        Ok(())
                    },
                    &[1.0, 0.0],
                    &mut x,
                    1e-10,
                    10,
                    &mut ws,
                ),
                Err(Error::NumericalInstability { .. })
            ));

            x = [0.0; 2];
            assert!(matches!(
                solve_spd_cg_op_into(
                    2,
                    |p, ap| {
                        ap.copy_from_slice(p);
                        Ok(())
                    },
                    |r, z| {
                        z[0] = r[0];
                        z[1] = bad;
                        Ok(())
                    },
                    &[1.0, 0.0],
                    &mut x,
                    1e-10,
                    10,
                    &mut ws,
                ),
                Err(Error::NumericalInstability { .. })
            ));
        }

        // 5. `max_iter` exhaustion -> `Error::ConvergenceFailure`.
        let n = 20;
        let b_vec: Vec<f64> = (0..n).map(|i| (i + 1) as f64).collect();
        let mut x_vec = vec![0.0; n];
        assert!(matches!(
            solve_spd_cg_op_unpreconditioned_into(
                n,
                |v, av| {
                    for i in 0..v.len() {
                        let left = if i > 0 { v[i - 1] } else { 0.0 };
                        let right = if i + 1 < v.len() { v[i + 1] } else { 0.0 };
                        av[i] = 2.05 * v[i] - left - right;
                    }
                    Ok(())
                },
                &b_vec,
                &mut x_vec,
                1e-14,
                1,
                &mut ws,
            ),
            Err(Error::ConvergenceFailure { iterations: 1, .. })
        ));
        x_vec.fill(0.0);
        assert!(matches!(
            solve_spd_cg_op_unpreconditioned_into(
                n,
                |v, av| {
                    av.copy_from_slice(v);
                    Ok(())
                },
                &b_vec,
                &mut x_vec,
                1e-14,
                0,
                &mut ws,
            ),
            Err(Error::ConvergenceFailure { iterations: 0, .. })
        ));

        // 6. Upfront validation errors leave `x` untouched without invoking callbacks.
        let mut sentinel_x = [9.0, -9.0];
        assert!(matches!(
            solve_spd_cg_op_unpreconditioned_into(
                2,
                |_, _| unreachable!("callback must not run on dimension mismatch"),
                &[1.0],
                &mut sentinel_x,
                1e-10,
                10,
                &mut ws,
            ),
            Err(Error::DimensionMismatch { .. })
        ));
        assert!(matches!(
            solve_spd_cg_op_unpreconditioned_into(
                2,
                |_, _| unreachable!("callback must not run on dimension mismatch"),
                &[1.0, 2.0],
                &mut sentinel_x[..1],
                1e-10,
                10,
                &mut ws,
            ),
            Err(Error::DimensionMismatch { .. })
        ));
        for bad_tol in [0.0, -1e-8, f64::NAN, f64::INFINITY] {
            assert!(matches!(
                solve_spd_cg_op_unpreconditioned_into(
                    2,
                    |_, _| unreachable!("callback must not run on invalid tol"),
                    &[1.0, 2.0],
                    &mut sentinel_x,
                    bad_tol,
                    10,
                    &mut ws,
                ),
                Err(Error::InvalidInput { .. })
            ));
        }
        assert_eq!(
            solve_spd_cg_op_unpreconditioned_into(
                2,
                |_, _| unreachable!("callback must not run on non-finite b"),
                &[1.0, f64::NAN],
                &mut sentinel_x,
                1e-10,
                10,
                &mut ws,
            ),
            Err(Error::NonFiniteInput {
                name: "b".to_owned(),
                index: 1,
            })
        );
        assert_eq!(sentinel_x, [9.0, -9.0]);

        let mut bad_x = [1.0, f64::NEG_INFINITY];
        assert_eq!(
            solve_spd_cg_op_unpreconditioned_into(
                2,
                |_, _| unreachable!("callback must not run on non-finite x"),
                &[1.0, 2.0],
                &mut bad_x,
                1e-10,
                10,
                &mut ws,
            ),
            Err(Error::NonFiniteInput {
                name: "x".to_owned(),
                index: 1,
            })
        );
    }
}
