//! Implicit symmetric tridiagonal QR/QL eigensolver with Wilkinson shift and closed-form $2 \times 2$
//! Rutishauser–Jacobi deflation (`LAPACK dsteqr` / `dlaev2` equivalent).
//!
//! Exposed as [`tridiag_eig_qr`] so Wave 3 Cuppen Divide-and-Conquer (`n >= 128`) can dispatch
//! leaf subproblems (`n < 128`) and run in-repo differential oracle checks directly against this
//! solver.

use linearspan_blas::blas1::with_fma;
use linearspan_blas::givens::apply_givens_pair;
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
fn wilkinson_shift<const WIDE: bool>(d0: f64, e0: f64, d1: f64) -> f64 {
    if e0 == 0.0 {
        return d1;
    }
    // A lossless block shift may leave entries near MAX when a tiny
    // diagonal is also present. Shrink only the ratio, including its
    // denominator, and form the final correction in the original units.
    let (delta, off) = if WIDE && d0.abs().max(d1.abs()).max(e0.abs()) > 0.125 * f64::MAX {
        (0.0625 * d0 - 0.0625 * d1, 0.125 * e0)
    } else {
        (0.5 * (d0 - d1), e0)
    };
    if delta == 0.0 {
        return d1 - e0.abs();
    }
    let r = l2_norm(&[delta, off]);
    d1 - e0 * (off / (delta + r.copysign(delta)))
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

// The first Givens uses only the direction of (head - mu, off).
// Subsequent Givens must keep the actual radius in the tridiagonal.
#[inline(always)]
fn initial_pair<const WIDE: bool>(head: f64, off: f64, mu: f64) -> (f64, f64) {
    let x = head - mu;
    if !WIDE || x.is_finite() {
        (x, off)
    } else {
        (0.5 * head - 0.5 * mu, 0.5 * off)
    }
}

#[inline(always)]
fn rotate_pair(
    a: f64,
    b: f64,
    d: f64,
    c: f64,
    s: f64,
    first: Option<(f64, f64, f64)>,
) -> Result<(f64, f64, f64)> {
    let c2 = c * c;
    let s2 = s * s;
    let twice = 2. * c * s * b;
    // On graded blocks s*s may vanish even while s*(s*a) survives.
    // Form each convex combination before the signed cross term.
    let left = c * (c * a) + s * (s * d) + twice;
    let right = s * (s * a) + c * (c * d) - twice;
    let diff = a - d;
    let cs = c * s;
    let delta = if diff.is_finite() {
        cs * diff
    } else {
        cs * a - cs * d
    };
    let off = if c == 1.
        && let Some((sine, tail, mu)) = first
    {
        // When head - mu rounded to head, use s*(head - mu) = c*b
        // to avoid cancelling the first updated off-diagonal to zero.
        sine * ((tail - mu) - sine * b)
    } else {
        (c2 - s2) * b - delta
    };
    if !(left.is_finite() && right.is_finite() && off.is_finite()) {
        return Err(Error::NumericalInstability {
            detail: "tridiag_eig_qr sweep overflowed".to_owned(),
        });
    }
    Ok((left, off, right))
}

// Two consecutive rotations share the middle column. Hold its first
// result in registers and keep both BLAS rounding points in the same
// order. For QL read the columns in reverse, which reverses the sign
// of each sine. Separate slice arguments let the compiler vectorize
// this loop without speculating about overlapping columns.
//
// Always invoked inside an enclosing `with_fma` region.
#[inline(always)]
fn rotate_three(
    x: &mut [f64],
    y: &mut [f64],
    z: &mut [f64],
    (c, s): (f64, f64),
    (u, v): (f64, f64),
) {
    for ((x, y), z) in x.iter_mut().zip(y).zip(z) {
        let (first, middle) = apply_givens_pair(c, s, *x, *y);
        *x = first;
        (*y, *z) = apply_givens_pair(u, v, middle, *z);
    }
}

/// Apply Givens rotation `(c, s)` to distinct columns `(c0, c1)` of packed column-major
/// `q` (`n` rows) inside an enclosing `with_fma` region, matching `apply_givens_cols` to `0` ULP.
#[inline(always)]
fn rotate_col_pair_in_fma(q: &mut [f64], n: usize, c0: usize, c1: usize, c: f64, s: f64) {
    if n == 0 || (c == 1.0 && s == 0.0) {
        return;
    }
    let (lo, hi) = (c0.min(c1), c0.max(c1));
    let (left, right) = q.split_at_mut(hi * n);
    let a = &mut left[lo * n..(lo + 1) * n];
    let b = &mut right[..n];
    let (col0, col1) = if c0 > c1 { (b, a) } else { (a, b) };
    for (x, y) in col0.iter_mut().zip(col1) {
        (*x, *y) = apply_givens_pair(c, s, *x, *y);
    }
}

#[inline(always)]
fn apply_givens_cols_in_fma(
    mut q: MatMut<'_, f64>,
    c0: usize,
    c1: usize,
    c: f64,
    s: f64,
) -> Result<()> {
    let n = q.nrows();
    let ncols = q.ncols();
    if c0 != c1
        && c0 < ncols
        && c1 < ncols
        && let Some(data) = q.try_as_col_major_slice_mut()
    {
        rotate_col_pair_in_fma(data, n, c0, c1, c, s);
        return Ok(());
    }
    apply_givens_cols(q, c0, c1, c, s)
}

#[inline(always)]
fn rotate_neighbors<const REVERSE: bool>(
    mut q: MatMut<'_, f64>,
    first: usize,
    a: (f64, f64),
    b: (f64, f64),
) -> Result<()> {
    let n = q.nrows();
    let ncols = q.ncols();
    let i = first + usize::from(REVERSE);
    let j = first + usize::from(!REVERSE);
    let sa = if REVERSE { -a.1 } else { a.1 };
    let sb = if REVERSE { -b.1 } else { b.1 };
    if first + 2 < ncols
        && let Some(data) = q.try_as_col_major_slice_mut()
    {
        // The BLAS identity case skips all writes, including signed zeros.
        if a.1 != 0.0 && b.1 != 0.0 {
            let (x, rest) = data[first * n..(first + 3) * n].split_at_mut(n);
            let (y, z) = rest.split_at_mut(n);
            if REVERSE {
                rotate_three(z, y, x, a, b);
            } else {
                rotate_three(x, y, z, a, b);
            }
        } else {
            rotate_col_pair_in_fma(data, n, i, i + 1, a.0, sa);
            rotate_col_pair_in_fma(data, n, j, j + 1, b.0, sb);
        }
        return Ok(());
    }
    apply_givens_cols(q.reborrow_mut(), i, i + 1, a.0, sa)?;
    apply_givens_cols(q, j, j + 1, b.0, sb)
}

/// Execute one implicit symmetric QR bulge-chase step from `l` down to `m` (`m >= l + 2`).
/// The usual Wilkinson shift comes from the trailing $2 \times 2$ block `(m - 1, m)`.
#[inline(always)]
fn qr_step_top_to_bottom<const WIDE: bool>(
    d: &mut [f64],
    e: &mut [f64],
    mut q: MatMut<'_, f64>,
    l: usize,
    m: usize,
    want_q: bool,
    forced: Option<f64>,
) -> Result<()> {
    let mu = if WIDE && let Some(shift) = forced {
        shift
    } else {
        wilkinson_shift::<WIDE>(d[m - 1], e[m - 1], d[m])
    };
    let (mut x, mut z) = initial_pair::<WIDE>(d[l], e[l], mu);

    let mut previous = (0.0, 0.0);
    for i in l..m {
        let (c, s, r) = givens_rotation(x, z);
        if i > l {
            e[i - 1] = r;
        }

        let ei_new = if WIDE {
            let first = if i == l && x == d[l] && mu.abs() < d[l].abs() {
                Some((s, d[i + 1], mu))
            } else {
                None
            };
            let (left, ei_new, right) = rotate_pair(d[i], e[i], d[i + 1], c, s, first)?;
            d[i] = left;
            d[i + 1] = right;
            ei_new
        } else {
            let di = d[i];
            let di1 = d[i + 1];
            let ei = e[i];

            let c2 = c * c;
            let s2 = s * s;
            let two_cs_ei = 2.0 * c * s * ei;

            d[i] = c2 * di + two_cs_ei + s2 * di1;
            d[i + 1] = s2 * di - two_cs_ei + c2 * di1;
            (c2 - s2) * ei - c * s * (di - di1)
        };
        e[i] = ei_new;
        x = ei_new;
        if i + 1 < m {
            z = s * e[i + 1];
            e[i + 1] *= c;
        }

        if want_q {
            let k = i - l;
            if WIDE || q.col_stride() != q.nrows() || k >= (m - l) / 2 * 2 {
                apply_givens_cols_in_fma(q.reborrow_mut(), i, i + 1, c, s)?;
            } else if k.is_multiple_of(2) {
                previous = (c, s);
            } else {
                rotate_neighbors::<false>(q.reborrow_mut(), i - 1, previous, (c, s))?;
            }
        }
    }
    Ok(())
}

/// Execute one implicit symmetric QL bulge-chase step from `m` up to `l` (`m >= l + 2`).
/// The usual Wilkinson shift comes from the leading $2 \times 2$ block `(l, l + 1)`.
#[inline(always)]
fn ql_step_bottom_to_top<const WIDE: bool>(
    d: &mut [f64],
    e: &mut [f64],
    mut q: MatMut<'_, f64>,
    l: usize,
    m: usize,
    want_q: bool,
    forced: Option<f64>,
) -> Result<()> {
    let mu = if WIDE && let Some(shift) = forced {
        shift
    } else {
        wilkinson_shift::<WIDE>(d[l + 1], e[l], d[l])
    };
    let (mut x, mut z) = initial_pair::<WIDE>(d[m], e[m - 1], mu);

    let mut previous = (0.0, 0.0);
    for i in (l..m).rev() {
        let (c, s, r) = givens_rotation(x, z);
        if i + 1 < m {
            e[i + 1] = r;
        }

        let s_col = -s;
        let ei_new = if WIDE {
            let first = if i + 1 == m && x == d[m] && mu.abs() < d[m].abs() {
                Some((s, d[i], mu))
            } else {
                None
            };
            let (left, ei_new, right) = rotate_pair(d[i], e[i], d[i + 1], c, s_col, first)?;
            d[i] = left;
            d[i + 1] = right;
            ei_new
        } else {
            let di = d[i];
            let di1 = d[i + 1];
            let ei = e[i];

            let c2 = c * c;
            let s2 = s_col * s_col;
            let two_cs_ei = 2.0 * c * s_col * ei;

            d[i] = c2 * di + two_cs_ei + s2 * di1;
            d[i + 1] = s2 * di - two_cs_ei + c2 * di1;
            (c2 - s2) * ei - c * s_col * (di - di1)
        };
        e[i] = ei_new;
        x = ei_new;
        if i > l {
            z = s * e[i - 1];
            e[i - 1] *= c;
        }

        if want_q {
            let k = m - 1 - i;
            if WIDE || q.col_stride() != q.nrows() || k >= (m - l) / 2 * 2 {
                apply_givens_cols_in_fma(q.reborrow_mut(), i, i + 1, c, s_col)?;
            } else if k.is_multiple_of(2) {
                previous = (c, s);
            } else {
                rotate_neighbors::<true>(q.reborrow_mut(), i, previous, (c, s))?;
            }
        }
    }
    Ok(())
}

#[cold]
#[inline(never)]
fn graded_step(
    d: &mut [f64],
    e: &mut [f64],
    q: MatMut<'_, f64>,
    l: usize,
    m: usize,
    sweeps: usize,
) -> Result<()> {
    let want_q = q.nrows() != 0 || q.ncols() != 0;
    let down = (d[m].abs() <= d[l].abs()) ^ (sweeps % 16 >= 8);
    // Alternating zero shifts can undo one another when the intervening
    // distant shifts round an entire chase to the identity. After the
    // per-root budget without a split, follow each restart with a shift
    // from the starting pair. In exact arithmetic this first rotation
    // diagonalizes that pair before the next coupling enters the chase.
    let forced = if sweeps > MAX_ITERS_PER_EIG && sweeps % 8 == 1 {
        Some(if down {
            wilkinson_shift::<true>(d[l], e[l], d[l + 1])
        } else {
            wilkinson_shift::<true>(d[m], e[m - 1], d[m - 1])
        })
    } else if sweeps.is_multiple_of(8) {
        Some(0.)
    } else {
        None
    };
    with_fma(
        #[inline(always)]
        || {
            if down {
                qr_step_top_to_bottom::<true>(d, e, q, l, m, want_q, forced)
            } else {
                ql_step_bottom_to_top::<true>(d, e, q, l, m, want_q, forced)
            }
        },
    )
}

// A subnormal multiplied by 2^1022 has magnitude in [2^-52,1).
const SUBNORMAL_SHIFT: i32 = 1022;

// Completed rows before raised.start are already in their original units.
// Combine both shifts before rounding the lifted roots back to subnormals.
#[cold]
fn restore_completed(
    d: &mut [f64],
    block_shift: i32,
    raised: core::ops::Range<usize>,
    end: usize,
) -> Result<()> {
    let rest = raised.end..end;
    for (rows, shift) in [(raised, block_shift + SUBNORMAL_SHIFT), (rest, block_shift)] {
        if shift != 0 {
            for dv in &mut d[rows] {
                let unscaled = scale_by_pow2_exp(*dv, -shift);
                if !unscaled.is_finite() {
                    return Err(Error::NumericalInstability {
                        detail: "tridiag_eig_qr eigenvalue overflowed during block unscaling"
                            .to_owned(),
                    });
                }
                *dv = unscaled;
            }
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
        // Collect the extreme magnitudes in the same pass. Each link
        // that survives deflation is nonzero, so m > l guarantees bounds.
        let mut lo = f64::MAX;
        let mut hi = 0.0_f64;
        while m + 1 < n {
            let (x, z, y) = (d[m], e[m], d[m + 1]);
            if is_deflated_scale_free(x, z, y) {
                e[m] = 0.0;
                break;
            }
            if z.abs() < lo {
                lo = z.abs();
            }
            if z.abs() > hi {
                hi = z.abs();
            }
            if x != 0.0 && x.abs() < lo {
                lo = x.abs();
            }
            if x.abs() > hi {
                hi = x.abs();
            }
            m += 1;
        }
        if m == l {
            l_end = l + 1;
            continue;
        }
        if d[m] != 0.0 && d[m].abs() < lo {
            lo = d[m].abs();
        }
        if d[m].abs() > hi {
            hi = d[m].abs();
        }
        let min_exp = ilog2_floor_pos(lo);
        let max_exp = ilog2_floor_pos(hi);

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
        // Squaring a rotation component of order 2^-512 enters the
        // subnormal range. Keep ordinary sweeps in their original order.
        let mut wide = max_exp - min_exp >= 511;
        // A chase can generate a much smaller coupling than any input.
        // Reuse the budget check to switch stalled ordinary sweeps to the
        // graded restarts after 8*n sweeps. The global 35*n cap stays fixed.
        let mut limit = if wide {
            max_total_iters
        } else {
            n.saturating_mul(8)
        };
        let mut raised = l..l;
        let mut active = (l, m);
        let mut sweeps = 0_usize;
        // Without a scale change the outer scan already found this
        // split, unless the local one-subnormal floor can be active.
        let mut initial_split = if block_shift == 0 && min_exp > -1074 {
            m
        } else {
            l
        };
        while cur_l <= m_orig {
            // Skip already-deflated 1x1 leading entries inside `cur_l..=m_orig`.
            let mut cur_m = cur_l.max(initial_split);
            initial_split = 0;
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

            if total_iters >= limit {
                if total_iters < max_total_iters {
                    wide = true;
                    limit = max_total_iters;
                } else {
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
            }
            total_iters += 1;
            if wide {
                // A distant shift can round the first sine to zero.
                // On every eighth sweep without a split, restart from
                // the opposite direction with a zero shift.
                if active != (cur_l, cur_m) {
                    if cur_l >= raised.end
                        && d[cur_l..=cur_m]
                            .iter()
                            .chain(&e[cur_l..cur_m])
                            .all(|v| v.abs() < f64::MIN_POSITIVE)
                    {
                        // A split can isolate a subnormal tail. Raise it exactly
                        // once, keeping that scale through all descendant splits.
                        restore_completed(d, block_shift, raised, cur_l)?;
                        raised = cur_l..cur_m + 1;
                        for v in d[raised.clone()].iter_mut().chain(&mut e[cur_l..cur_m]) {
                            *v *= crate::pow2_f64(SUBNORMAL_SHIFT);
                        }
                    }
                    active = (cur_l, cur_m);
                    sweeps = 0;
                }
                sweeps += 1;
                graded_step(d, e, q.reborrow_mut(), cur_l, cur_m, sweeps)?;
                continue;
            }

            // Choose QR (`cur_l -> cur_m`, shift at `cur_m`) vs QL (`cur_m -> cur_l`, shift at
            // `cur_l`) so the Wilkinson shift always forms at the smaller-magnitude diagonal end.
            with_fma(
                #[inline(always)]
                || {
                    if d[cur_m].abs() <= d[cur_l].abs() {
                        qr_step_top_to_bottom::<false>(
                            d,
                            e,
                            q.reborrow_mut(),
                            cur_l,
                            cur_m,
                            want_q,
                            None,
                        )
                    } else {
                        ql_step_bottom_to_top::<false>(
                            d,
                            e,
                            q.reborrow_mut(),
                            cur_l,
                            cur_m,
                            want_q,
                            None,
                        )
                    }
                },
            )?;
        }

        if block_shift != 0 || !raised.is_empty() {
            restore_completed(d, block_shift, raised, m_orig + 1)?;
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
    fn adjacent_rotations_match_individual_blas_updates() {
        use linearspan_blas::apply_givens_cols;
        use linearspan_core::Mat;
        let u = f64::from_bits(1);
        let data = [0.0, -0.0, u, -u, 0.7, -0.3, 1e-290, -1e290];
        for n in [1, 3, 4, 7, 8, 15, 16, 31, 32, 33] {
            for backwards in [false, true] {
                for (a, b) in [
                    ((0.6, -0.8), (-0.8, 0.6)),
                    ((1.0, -0.0), (0.0, 1.0)),
                    ((0.0, -1.0), (1.0, 0.0)),
                ] {
                    let mut q = Mat::from_fn(n, 5, |i, j| data[(i + 3 * j) % data.len()]);
                    let mut want = q.clone();
                    if backwards {
                        apply_givens_cols(want.as_mut(), 2, 3, a.0, -a.1).unwrap();
                        apply_givens_cols(want.as_mut(), 1, 2, b.0, -b.1).unwrap();
                        super::with_fma(|| {
                            super::rotate_neighbors::<true>(q.as_mut(), 1, a, b).unwrap();
                        });
                    } else {
                        apply_givens_cols(want.as_mut(), 1, 2, a.0, a.1).unwrap();
                        apply_givens_cols(want.as_mut(), 2, 3, b.0, b.1).unwrap();
                        super::with_fma(|| {
                            super::rotate_neighbors::<false>(q.as_mut(), 1, a, b).unwrap();
                        });
                    }
                    for (&x, &y) in q
                        .as_ref()
                        .as_storage_slice()
                        .iter()
                        .zip(want.as_ref().as_storage_slice())
                    {
                        assert_eq!(x.to_bits(), y.to_bits());
                    }
                }
            }
        }
    }

    #[test]
    fn distant_shift_does_not_stall_a_graded_block() {
        let mut d = [0., f64::from_bits(1), 0.];
        let b = 0.25 * f64::MAX;
        let mut e = [1e-80, b];
        // A shift of order b makes the first sine round to zero.
        // The exact central eigenvalue is zero by the characteristic polynomial.
        tridiag_eig_qr(&mut d, &mut e, linearspan_core::Mat::zeros(0, 0).as_mut()).unwrap();
        assert!((d[0] / b + 1.).abs() < 2e-14 && (d[2] / b - 1.).abs() < 2e-14);
        assert_eq!(d[1], 0.);
    }

    #[test]
    fn ordinary_sweep_can_generate_a_subnormal_rotation() {
        let b = crate::pow2_f64(-500);
        let mut d = [0., 0., 0.6];
        let mut e = [b, 0.8 * b];
        // The initial span is only 500 bits. A chase drives the second
        // link so low that the next sine vanishes before deflation.
        tridiag_eig_qr(&mut d, &mut e, linearspan_core::Mat::zeros(0, 0).as_mut()).unwrap();
        for (actual, expected) in d.into_iter().zip([-b, b, 0.6]) {
            assert!((actual / expected - 1.).abs() < 2e-14);
        }
    }

    #[test]
    fn split_subnormal_chain_keeps_the_parent_scale() {
        let t = f64::from_bits(1);
        let a = 1_048_576. * t;
        for exponent in [984, 1016] {
            let b = crate::pow2_f64(exponent);
            let mut d = [0., 0., 0., 0., 1024. * t, a];
            let mut e = [a, 64. * t, a, 32. * t, b];
            tridiag_eig_qr(&mut d, &mut e, linearspan_core::Mat::zeros(0, 0).as_mut()).unwrap();
            // The small chain gives ±(sqrt(a²+(32t)²) ± 32t). The
            // correction to a is below 0.001t, as is the effect of the
            // bridge to the large pair.
            assert_eq!(
                d,
                [-b, -a - 32. * t, -a + 32. * t, a - 32. * t, a + 32. * t, b]
            );
            assert_eq!(e, [0.; 5]);
        }
    }

    #[test]
    fn graded_sweeps_escape_a_cycle_between_large_endpoints() {
        // The end diagonals isolate a central pair with roots near ±1.
        // A distant shift rounds the first sine at the large end to zero.
        let big = f64::MAX * 0.5;
        let small = f64::MAX * 0.0625;
        for reverse in [false, true] {
            let mut d = [-small, f64::from_bits(1), 0., -big];
            let mut e = [-1., -1., -1e-200];
            if reverse {
                d.reverse();
                e.reverse();
            }
            tridiag_eig_qr(&mut d, &mut e, linearspan_core::Mat::zeros(0, 0).as_mut()).unwrap();
            assert_eq!(e, [0.; 3]);
            for (actual, expected) in d.into_iter().zip([-big, -small, -1., 1.]) {
                assert!((actual / expected - 1.).abs() < 2e-14);
            }
        }
    }

    #[test]
    fn graded_three_by_three_sweeps_preserve_finite_spectra() {
        use linearspan_core::Mat;
        let max = f64::MAX;
        let tiny = f64::from_bits(1);
        for (diag, off) in [
            ([0.625 * max, tiny, -0.5 * max], [0.125 * max; 2]),
            ([0.625 * max, -0.625 * max, tiny], [0.125 * max; 2]),
            ([0.25 * max, tiny, 0.], [1.; 2]),
            ([0.25 * max, tiny, tiny], [0.25 * max, 1.]),
        ] {
            for reverse in [false, true] {
                let mut d = diag;
                let mut e = off;
                if reverse {
                    d.reverse();
                    e.reverse();
                }
                let before = d;
                let links = e;
                let mut q = Mat::from_fn(3, 3, |i, j| if i == j { 1. } else { 0. });
                tridiag_eig_qr(&mut d, &mut e, q.as_mut()).unwrap();
                assert_eq!(e, [0., 0.]);
                for j in 0..3 {
                    for i in 0..3 {
                        let mut aq = before[i] / max * q[(i, j)];
                        if i > 0 {
                            aq += links[i - 1] / max * q[(i - 1, j)];
                        }
                        if i < 2 {
                            aq += links[i] / max * q[(i + 1, j)];
                        }
                        assert!((aq - d[j] / max * q[(i, j)]).abs() < 2e-14);
                    }
                }
                if off[0] == 1. {
                    assert!((d[0] + 1.).abs() < 2e-14 && (d[1] - 1.).abs() < 2e-14);
                } else if off[1] == 1. {
                    assert!((d[1] * (0.25 * max) - 1.).abs() < 2e-14);
                }
            }
        }
    }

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
