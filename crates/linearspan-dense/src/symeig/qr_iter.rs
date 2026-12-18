//! Implicit symmetric tridiagonal QR/QL eigensolver with Wilkinson shift and closed-form $2 \times 2$
//! Rutishauser–Jacobi deflation (`LAPACK dsteqr` / `dlaev2` equivalent).
//!
//! Exposed as [`tridiag_eig_qr`] so Wave 3 Cuppen Divide-and-Conquer (`n >= 128`) can dispatch
//! leaf subproblems (`n < 128`) and run in-repo differential oracle checks directly against this
//! solver.

use linearspan_blas::blas1::with_fma;
use linearspan_blas::{apply_givens_cols, givens_rotation};
use linearspan_core::{Error, MatMut, Result, l2_norm, validate_finite_slice_named};

use crate::{centered_spectrum_shift, ilog2_floor_pos, scale_by_pow2_exp};

// A tridiagonal with no active reflectors or adjacent couplings is a
// direct sum of 1x1 and 2x2 problems in the original coordinates.
// Restore its units before solving it. For example, the small root
// of [MAX, 1; 1, 0] is subnormal even before a downward shift.
pub(super) fn restore_pair_units(shift: i32, d: &mut [f64], e: &mut [f64], taus: &[f64]) -> i32 {
    if shift < 0
        && taus.iter().all(|&tau| tau == 0.0)
        && e.windows(2).all(|v| v[0] == 0.0 || v[1] == 0.0)
    {
        for x in d.iter_mut().chain(e.iter_mut()) {
            *x = scale_by_pow2_exp(*x, -shift);
        }
        0
    } else {
        shift
    }
}

// An input pair after symmetrization has entries on a grid of step
// 2^(min_exp - 53). A nonzero determinant is at least the squared
// step. The larger root is below 2^(max_exp + 2) in magnitude. A
// smaller root below half a subnormal can therefore arise directly
// in the pair solver only if 2*min_exp - max_exp - 108 <= -1075.
// Ask the original matrix for a rank witness before accepting zero.
pub(super) fn needs_rank_witness(min_exp: i32, max_exp: i32, values: &[f64]) -> bool {
    2 * min_exp - max_exp <= -967 && values.contains(&0.0)
}

/// Maximum QR/QL sweeps per eigenvalue before failing closed with [`Error::ConvergenceFailure`].
const MAX_ITERS_PER_EIG: usize = 35;

/// Evaluate (a*d - b*b) / large after cancellation of the smaller
/// Jacobi eigenvalue. Scale both products to a common binary exponent
/// before the compensated difference, without forming a large square.
fn small_sym_root(a: f64, b: f64, d: f64, large: f64) -> f64 {
    let eb = ilog2_floor_pos(b.abs());
    let (ea, ead) = if a == 0.0 || d == 0.0 {
        (0, 2 * eb)
    } else {
        let ea = ilog2_floor_pos(a.abs());
        (ea, ea + ilog2_floor_pos(d.abs()))
    };
    let product_exp = ead.max(2 * eb);
    let (x, y) = if a == 0.0 || d == 0.0 {
        (0.0, 0.0)
    } else {
        (
            scale_by_pow2_exp(a, -ea),
            scale_by_pow2_exp(d, ea - product_exp),
        )
    };
    let left = scale_by_pow2_exp(b, -eb);
    let right = scale_by_pow2_exp(b, eb - product_exp);
    let bb = left * right;
    let det = x.mul_add(y, -bb) - left.mul_add(right, -bb);
    let el = ilog2_floor_pos(large.abs());
    scale_by_pow2_exp(det / scale_by_pow2_exp(large, -el), product_exp - el)
}

// Use the characteristic polynomial to decide whether a root
// rounds past an endpoint. Its sign is exact even at half the
// smallest subnormal or half an ulp beyond the largest finite value.
#[cold]
fn midpoint_sign(a: f64, b: f64, d: f64, x: f64, step: f64) -> Result<f64> {
    // 4 det(A - (x + step/2) I)
    let (p, _) = linearspan_core::exact::scaled_triple_sum([
        [a, d, 4.],
        [-b, b, 4.],
        [-a, x, 4.],
        [-d, x, 4.],
        [x, x, 4.],
        [-a, step, 2.],
        [-d, step, 2.],
        [x, step, 4.],
        [step, step, 1.],
    ])?;
    Ok(p)
}

#[cold]
fn certify_pair_range(a: f64, b: f64, d: f64, l1: &mut f64, l2: &mut f64) -> Result<()> {
    let overflow = || Error::NumericalInstability {
        detail: "tridiagonal eigenvalue overflowed finite f64 range".to_owned(),
    };
    // By the row sum bound an eigenvalue can overflow only when
    // some entry exceeds MAX/2. The sign of the trace selects a
    // root of largest modulus. The midpoint after MAX lies beyond
    // both diagonals, so P <= 0 means that root rounds to infinity.
    let ulp = crate::pow2_f64(971);
    if a.abs().max(b.abs()).max(d.abs()) >= f64::MAX / 2. {
        let sign = if a >= -d { 1. } else { -1. };
        if midpoint_sign(a, b, d, sign * f64::MAX, sign * ulp)? <= 0.0 {
            return Err(overflow());
        }
        for x in [&mut *l1, &mut *l2] {
            if x.is_infinite() {
                // Rounding the rotation alone can push a finite root
                // across the boundary. Certify both sides of its bin.
                let s = x.signum();
                let mut edge = f64::MAX;
                // Bound the search. Accept only a certified bin,
                // even if the initial estimate was off by several ulps.
                for _ in 0..4 {
                    let p = midpoint_sign(a, b, d, s * edge, -s * ulp)?;
                    if edge <= (s * a).max(s * d) || p < 0.0 || (p == 0. && edge.to_bits() & 1 == 0)
                    {
                        *x = s * edge;
                        break;
                    }
                    edge = edge.next_down();
                }
                if !x.is_finite() {
                    return Err(overflow());
                }
            }
        }
    }
    let (small, large) = if l1.abs() < l2.abs() {
        (l1, *l2)
    } else {
        (l2, *l1)
    };
    if small.abs() <= f64::from_bits(1) && large.abs() >= f64::MIN_POSITIVE {
        let (det, _) = linearspan_core::exact::scaled_triple_sum([[a, d, 1.], [-b, b, 1.]])?;
        let step = f64::from_bits(1).copysign(det * large.signum());
        // Both endpoints round to zero on a tie. The rank witness
        // distinguishes a structural zero from a lost eigenvalue.
        let p = midpoint_sign(a, b, d, 0., step)?;
        *small = if det != 0. && p.signum() == det.signum() && p != 0. {
            step
        } else {
            0.
        };
    }
    Ok(())
}

/// Closed-form $2 \times 2$ real symmetric eigensolver (`LAPACK dlaev2` / cancellation-free
/// Rutishauser tangent formula) for $\begin{bmatrix} a & b \\ b & d \end{bmatrix}$.
///
/// Returns `(lam1, lam2, cs, sn)` such that for $R = \begin{bmatrix} cs & -sn \\ sn & cs \end{bmatrix}$,
/// $$R^\top \begin{bmatrix} a & b \\ b & d \end{bmatrix} R = \begin{bmatrix} \lambda_1 & 0 \\ 0 & \lambda_2 \end{bmatrix}, \quad cs^2 + sn^2 = 1.$$
#[inline]
fn solve_sym_2x2(a: f64, b: f64, d: f64) -> (f64, f64, f64, f64) {
    if b == 0.0 {
        return (a, d, 1.0, 0.0);
    }

    if a == d {
        let cs = core::f64::consts::FRAC_1_SQRT_2;
        let sn = if b >= 0.0 { cs } else { -cs };
        let ab = b.abs();
        // sn already carries the sign of b. The first Rayleigh quotient
        // is a + |b| for either sign of the off-diagonal.
        return (a + ab, d - ab, cs, sn);
    }

    // Solve cot(2*theta) = (a - d) / (2 * b) without overflow or cancellation:
    // t = tan(theta) = sgn(tau) / (|tau| + sqrt(1 + tau^2))
    //   = 2 * b / ((a - d) + copysign(hypot(a - d, 2 * b), a - d)).
    // The angle is homogeneous. With an eighth of each entry the
    // denominator is bounded by (1 + sqrt(2)) * MAX / 4. Keep a, b, d
    // at their original scale for the eigenvalues and determinant.
    let (diff, two_b) = if a.abs().max(b.abs()).max(d.abs()) > f64::MAX / 8.0 {
        (0.125 * a - 0.125 * d, 0.25 * b)
    } else {
        (a - d, 2. * b)
    };
    let hyp = l2_norm(&[diff, two_b]);
    let denom = diff + hyp.copysign(diff);
    let t = two_b / denom;
    let inv_sec = 1.0 / l2_norm(&[1.0, t]);
    let cs = inv_sec;
    let sn = t * inv_sec;

    let tb = t * b;
    let lam1 = a + tb;
    let lam2 = d - tb;
    // A Rayleigh subtraction loses three or more bits for a small
    // root below one eighth of its partner. Use the determinant there.
    let tol = 0.125;
    if lam1.abs() < tol * lam2.abs() && lam2.is_finite() {
        (small_sym_root(a, b, d, lam2), lam2, cs, sn)
    } else if lam2.abs() < tol * lam1.abs() && lam1.is_finite() {
        (lam1, small_sym_root(a, b, d, lam1), cs, sn)
    } else {
        (lam1, lam2, cs, sn)
    }
}

/// Compute Wilkinson's eigenvalue shift for a trailing or leading $2 \times 2$ symmetric block
/// $\begin{bmatrix} d_0 & e_0 \\ e_0 & d_1 \end{bmatrix}$ (selecting the eigenvalue closer to
/// `d1` without catastrophic cancellation).
#[inline]
fn wilkinson_shift(d0: f64, e0: f64, d1: f64) -> f64 {
    if e0 == 0.0 {
        return d1;
    }
    let delta = 0.5 * (d0 - d1);
    if delta == 0.0 {
        return d1 - e0.abs();
    }
    let r = l2_norm(&[delta, e0]);
    d1 - e0 * (e0 / (delta + r.copysign(delta)))
}

/// Scale-free overflow- and underflow-proof componentwise relative deflation check used before
/// local subblock equilibration (`|e_i| <= eps * sqrt(|d_i|) * sqrt(|d_{i+1}|)`).
#[inline]
pub(super) fn is_deflated_scale_free(di: f64, ei: f64, di1: f64) -> bool {
    let aei = ei.abs();
    // A relatively small coupling can still push a near-MAX pair
    // past the overflow midpoint. Retain it if the row bound overflows.
    aei == 0.0
        || (aei <= f64::EPSILON * (di.abs().sqrt() * di1.abs().sqrt())
            && (di.abs().max(di1.abs()) + aei).is_finite())
}

/// Componentwise relative deflation check inside an equilibrated active tridiagonal block
/// (`|e_i| <= max(eps * sqrt(|d_i|) * sqrt(|d_{i+1}|), f64::from_bits(1))`).
#[inline]
fn is_deflated_equilibrated(di: f64, ei: f64, di1: f64) -> bool {
    let aei = ei.abs();
    if aei == 0.0 {
        return true;
    }
    // sqrt(a)*sqrt(b) <= max(a,b). Twice the maximum also bounds
    // the rounded product. Skip both roots only for certain non-deflation,
    // keeping the minimum subnormal floor even if eps*max underflows.
    if aei > (2.0 * f64::EPSILON * di.abs().max(di1.abs())).max(f64::from_bits(1)) {
        return false;
    }
    let thr = (f64::EPSILON * (di.abs().sqrt() * di1.abs().sqrt())).max(f64::from_bits(1));
    aei <= thr && (di.abs().max(di1.abs()) + aei).is_finite()
}

/// Execute one implicit symmetric QR bulge-chase step from `l` down to `m` (`m >= l + 2`) with
/// Wilkinson shift taken from the trailing $2 \times 2$ block `(m - 1, m)`.
#[inline(always)]
fn qr_step_top_to_bottom(
    d: &mut [f64],
    e: &mut [f64],
    mut q: MatMut<'_, f64>,
    l: usize,
    m: usize,
    want_q: bool,
) -> Result<()> {
    let mu = wilkinson_shift(d[m - 1], e[m - 1], d[m]);
    let mut x = d[l] - mu;
    let mut z = e[l];

    for i in l..m {
        let (c, s, r) = givens_rotation(x, z);
        if i > l {
            e[i - 1] = r;
        }

        let di = d[i];
        let di1 = d[i + 1];
        let ei = e[i];

        let c2 = c * c;
        let s2 = s * s;
        let two_cs_ei = 2.0 * c * s * ei;

        d[i] = c2 * di + two_cs_ei + s2 * di1;
        d[i + 1] = s2 * di - two_cs_ei + c2 * di1;
        let ei_new = (c2 - s2) * ei - c * s * (di - di1);
        e[i] = ei_new;

        x = ei_new;
        if i + 1 < m {
            z = s * e[i + 1];
            e[i + 1] *= c;
        }

        if want_q {
            apply_givens_cols(q.reborrow_mut(), i, i + 1, c, s)?;
        }
    }
    Ok(())
}

/// Execute one implicit symmetric QL bulge-chase step from `m` up to `l` (`m >= l + 2`) with
/// Wilkinson shift taken from the leading $2 \times 2$ block `(l, l + 1)`.
#[inline(always)]
fn ql_step_bottom_to_top(
    d: &mut [f64],
    e: &mut [f64],
    mut q: MatMut<'_, f64>,
    l: usize,
    m: usize,
    want_q: bool,
) -> Result<()> {
    let mu = wilkinson_shift(d[l + 1], e[l], d[l]);
    let mut x = d[m] - mu;
    let mut z = e[m - 1];

    for i in (l..m).rev() {
        let (c, s, r) = givens_rotation(x, z);
        if i + 1 < m {
            e[i + 1] = r;
        }

        let s_col = -s;
        let di = d[i];
        let di1 = d[i + 1];
        let ei = e[i];

        let c2 = c * c;
        let s2 = s_col * s_col;
        let two_cs_ei = 2.0 * c * s_col * ei;

        d[i] = c2 * di + two_cs_ei + s2 * di1;
        d[i + 1] = s2 * di - two_cs_ei + c2 * di1;
        let ei_new = (c2 - s2) * ei - c * s_col * (di - di1);
        e[i] = ei_new;

        x = ei_new;
        if i > l {
            z = s * e[i - 1];
            e[i - 1] *= c;
        }

        if want_q {
            apply_givens_cols(q.reborrow_mut(), i, i + 1, c, s_col)?;
        }
    }
    Ok(())
}

/// Compute all eigenvalues and (optionally) accumulated eigenvectors of a real symmetric
/// tridiagonal matrix with diagonal `d` (`len == n`) and off-diagonal `e` (`len == n - 1`) via
/// implicit symmetric QR/QL iteration with Wilkinson shifts (`LAPACK dsteqr`-equivalent).
///
/// - When `q` has `q.nrows() > 0`, requires `q.ncols() == n` and right-multiplies `q` by the
///   orthogonal tridiagonal eigenvector matrix $Z$ ($Q \leftarrow Q Z$). Pass an $n \times n$
///   identity matrix to obtain the tridiagonal eigenvectors $Z$ directly, or a `0 x 0` view when
///   only eigenvalues are required.
/// - On return, `d` contains the eigenvalues sorted in **non-decreasing (ascending)** order
///   ($\lambda_0 \le \lambda_1 \le \dots \le \lambda_{n-1}$), `e` is zeroed, and columns of `q`
///   are permuted to match `d`.
///
/// # Errors
///
/// Returns [`Error::DimensionMismatch`] on incompatible lengths/columns,
/// [`Error::NonFiniteInput`] if `d` or `e` contains non-finite values,
/// [`Error::NumericalInstability`] if rescaling produces non-finite eigenvalues, or
/// [`Error::ConvergenceFailure`] if the QR/QL iteration fails to converge within `35 * n` steps.
pub(crate) fn tridiag_eig_qr(d: &mut [f64], e: &mut [f64], mut q: MatMut<'_, f64>) -> Result<()> {
    let n = d.len();
    let want_q = q.nrows() > 0 || q.ncols() > 0;
    if n == 0 {
        if !e.is_empty() {
            return Err(Error::DimensionMismatch {
                context: "tridiag_eig_qr off-diagonal length".to_owned(),
                expected: 0,
                actual: e.len(),
            });
        }
        if want_q {
            return Err(Error::DimensionMismatch {
                context: "tridiag_eig_qr q.ncols".to_owned(),
                expected: 0,
                actual: q.ncols(),
            });
        }
        return Ok(());
    }
    if e.len() != n - 1 {
        return Err(Error::DimensionMismatch {
            context: "tridiag_eig_qr off-diagonal length".to_owned(),
            expected: n - 1,
            actual: e.len(),
        });
    }
    if want_q && q.ncols() != n {
        return Err(Error::DimensionMismatch {
            context: "tridiag_eig_qr q.ncols".to_owned(),
            expected: n,
            actual: q.ncols(),
        });
    }

    validate_finite_slice_named("d", d)?;
    validate_finite_slice_named("e", e)?;

    if n == 1 {
        if d[0] == 0.0 {
            d[0] = 0.0;
        }
        return Ok(());
    }

    let max_total_iters = MAX_ITERS_PER_EIG.saturating_mul(n);
    let mut total_iters = 0_usize;

    let mut l_end = 0_usize;
    while l_end < n {
        if l_end > 0 {
            e[l_end - 1] = 0.0;
        }

        // Locate the maximal unreduced subblock `l..=m` starting at `l = l_end`.
        let l = l_end;
        let mut m = l;
        while m + 1 < n {
            if is_deflated_scale_free(d[m], e[m], d[m + 1]) {
                e[m] = 0.0;
                break;
            }
            m += 1;
        }

        if m == l {
            l_end = l + 1;
            continue;
        }

        // Local exact power-of-two equilibration of isolated subblock `l..=m` so multi-scale
        // block-diagonal or deeply graded matrices never suffer gradual-underflow precision loss.
        let mut anorm = 0.0_f64;
        let mut min_exp = i32::MAX;
        let mut max_exp = i32::MIN;
        for &dv in &d[l..=m] {
            let av = dv.abs();
            if av > 0.0 {
                anorm = anorm.max(av);
                let ex = ilog2_floor_pos(av);
                min_exp = min_exp.min(ex);
                max_exp = max_exp.max(ex);
            }
        }
        for &ev in &e[l..m] {
            let av = ev.abs();
            if av > 0.0 {
                anorm = anorm.max(av);
                let ex = ilog2_floor_pos(av);
                min_exp = min_exp.min(ex);
                max_exp = max_exp.max(ex);
            }
        }
        if anorm == 0.0 {
            for ev in &mut e[l..m] {
                *ev = 0.0;
            }
            l_end = m + 1;
            continue;
        }

        let block_shift = centered_spectrum_shift(min_exp, max_exp);
        // The pair solver scales just the angle. A downward shift of
        // both eigenvalues could lose a representable determinant ratio.
        let block_shift = if m == l + 1 {
            block_shift.max(0)
        } else {
            block_shift
        };
        if block_shift != 0 {
            for dv in &mut d[l..=m] {
                *dv = scale_by_pow2_exp(*dv, block_shift);
            }
            for ev in &mut e[l..m] {
                *ev = scale_by_pow2_exp(*ev, block_shift);
            }
        }

        // Iterate on the active block `l..=m` until all eigenvalues in `l..=m_orig` deflate.
        let m_orig = m;
        let mut cur_l = l;
        while cur_l <= m_orig {
            // Skip already-deflated 1x1 leading entries inside `cur_l..=m_orig`.
            let mut cur_m = cur_l;
            while cur_m < m_orig {
                if is_deflated_equilibrated(d[cur_m], e[cur_m], d[cur_m + 1]) {
                    e[cur_m] = 0.0;
                    break;
                }
                cur_m += 1;
            }

            if cur_m == cur_l {
                cur_l += 1;
                continue;
            }

            // Exact closed-form 2x2 deflation whenever the active subblock has size 2.
            if cur_m == cur_l + 1 {
                let (a, b, c) = (d[cur_l], e[cur_l], d[cur_l + 1]);
                let (mut lam1, mut lam2, cs, sn) = solve_sym_2x2(a, b, c);
                if a.abs().max(b.abs()).max(c.abs()) >= f64::MAX / 2.0
                    || (lam1.abs().min(lam2.abs()) <= f64::from_bits(1) && b != 0.0)
                {
                    certify_pair_range(a, b, c, &mut lam1, &mut lam2)?;
                }
                d[cur_l] = lam1;
                d[cur_l + 1] = lam2;
                e[cur_l] = 0.0;
                if want_q {
                    apply_givens_cols(q.reborrow_mut(), cur_l, cur_l + 1, cs, sn)?;
                }
                cur_l += 2;
                continue;
            }

            if total_iters >= max_total_iters {
                let unconverged = e[cur_l..cur_m]
                    .iter()
                    .fold(0.0_f64, |acc, &v| acc.max(v.abs()));
                return Err(Error::ConvergenceFailure {
                    algorithm: "tridiag_eig_qr".to_owned(),
                    iterations: total_iters,
                    detail: format!(
                        "unconverged tridiagonal subblock [{cur_l}..={cur_m}] (max |e| = {unconverged:.3e})"
                    ),
                });
            }
            total_iters += 1;

            // Choose QR (`cur_l -> cur_m`, shift at `cur_m`) vs QL (`cur_m -> cur_l`, shift at
            // `cur_l`) so the Wilkinson shift always forms at the smaller-magnitude diagonal end.
            with_fma(
                #[inline(always)]
                || {
                    if d[cur_m].abs() <= d[cur_l].abs() {
                        qr_step_top_to_bottom(d, e, q.reborrow_mut(), cur_l, cur_m, want_q)
                    } else {
                        ql_step_bottom_to_top(d, e, q.reborrow_mut(), cur_l, cur_m, want_q)
                    }
                },
            )?;
        }

        if block_shift != 0 {
            for dv in &mut d[l..=m_orig] {
                let unscaled = scale_by_pow2_exp(*dv, -block_shift);
                if !unscaled.is_finite() {
                    return Err(Error::NumericalInstability {
                        detail: "tridiag_eig_qr eigenvalue overflowed during block unscaling"
                            .to_owned(),
                    });
                }
                *dv = unscaled;
            }
        }

        l_end = m_orig + 1;
    }

    sort_eigenpairs_in_place(d, q)
}

/// Canonicalize `-0.0 -> +0.0` and sort eigenvalues `d` ascending while permuting columns of `q`
/// in lockstep (`0` heap allocations).
pub(super) fn sort_eigenpairs_in_place(d: &mut [f64], mut q: MatMut<'_, f64>) -> Result<()> {
    let n = d.len();
    for val in d.iter_mut() {
        // Even when no back-scaling is needed, a finite mixed-scale
        // tridiagonal can have an unrepresentable spectrum.
        if !val.is_finite() {
            return Err(Error::NumericalInstability {
                detail: "tridiagonal solve produced a non-finite eigenvalue".to_owned(),
            });
        }
        if *val == 0.0 {
            *val = 0.0;
        }
    }
    if n <= 1 || d.windows(2).all(|w| w[0] <= w[1]) {
        return Ok(());
    }
    let want_q = q.nrows() > 0;
    let q_rows = q.nrows();
    for i in 0..(n - 1) {
        let mut min_idx = i;
        let mut min_val = d[i];
        for (j, &dj) in d.iter().enumerate().skip(i + 1) {
            if dj < min_val {
                min_val = dj;
                min_idx = j;
            }
        }
        if min_idx != i {
            d.swap(i, min_idx);
            if want_q {
                if q.as_ref().is_col_major() {
                    let (mut left, mut right) = q.reborrow_mut().split_at_col_mut(min_idx)?;
                    if let (Some(dst), Some(src)) = (
                        left.col_slice_mut(0, i, q_rows),
                        right.col_slice_mut(0, 0, q_rows),
                    ) {
                        dst.swap_with_slice(src);
                        continue;
                    }
                }
                for r in 0..q_rows {
                    let tmp = q[(r, i)];
                    q[(r, i)] = q[(r, min_idx)];
                    q[(r, min_idx)] = tmp;
                }
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{scale_by_pow2_exp, solve_sym_2x2, tridiag_eig_qr};

    #[test]
    fn signed_two_by_two_eigenvectors_and_cancellation() {
        use linearspan_core::Mat;
        for off_diagonal in [-1.0, 1.0] {
            let mut q = Mat::from_fn(2, 2, |i, j| if i == j { 1.0 } else { 0.0 });
            let mut d = [1.0, 1.0];
            tridiag_eig_qr(&mut d, &mut [off_diagonal], q.as_mut()).unwrap();
            assert_eq!(d, [0.0, 2.0]);
            let actual = q[(0, 1)] * q[(1, 1)] * d[1];
            assert!((actual - off_diagonal).abs() <= 2.0 * f64::EPSILON);
        }
        for scale in [-512, 0, 512] {
            let unit = scale_by_pow2_exp(1.0, scale);
            let t = crate::pow2_f64(32);
            let (hi, lo, _, _) = solve_sym_2x2((t + 1.0) * unit, t * unit, (t - 1.0) * unit);
            assert_eq!(hi, 2.0 * t * unit);
            assert_eq!(lo, -unit / (2.0 * t));
        }
    }
}
