//! Certify an extreme two-by-two symmetric-definite pencil from the
//! original entries. The rounded congruence can lose a small eigenvalue
//! or the sign of a nearly singular second pivot.

use super::{GenSymEig, sturm::rounded_root};
use crate::scaled::{Scaled, sum_products};
use linearspan_core::{
    Error, Mat, MatRef, Result,
    exact::{scaled_quadruple_sum, scaled_triple_sum},
};

fn product<const N: usize>(l: [[f64; 2]; N], r: [[f64; 2]; N]) -> impl Iterator<Item = [f64; 4]> {
    l.into_iter()
        .flat_map(move |[x, y]| r.map(|[a, b]| [x, y, a, b]))
}

fn pair_sum<const N: usize>(terms: [[f64; 2]; N]) -> Result<Scaled> {
    let (m, k) = scaled_triple_sum(terms.map(|[x, y]| [x, y, 1.]))?;
    Ok(Scaled::new(m, i64::from(k)))
}

// Remove the common integer factor before rounding a single scale
// shared by both coordinates. Otherwise even a simple direction like
// (a,-a) could have no available fraction bits for the multiplier.
fn primitive([x, y]: [Scaled; 2]) -> [Scaled; 2] {
    let sig = |s: Scaled| (s.mant.abs() * crate::pow2_f64(52)) as u64;
    let (mut a, mut b) = (sig(x), sig(y));
    while b != 0 {
        (a, b) = (b, a % b);
    }
    [x, y].map(|s| Scaled::new(s.mant / (a as f64), s.exp))
}

// With B positive definite, the negative and zero inertia of
// sym(A) - x sym(B) count the roots below x and at x. Use both input
// triangles. No intermediate subtraction or midpoint rounds to f64.
fn pencil_count(
    a: MatRef<'_, f64>,
    b: MatRef<'_, f64>,
    weight: f64,
    x: f64,
    y: f64,
) -> Result<(usize, usize)> {
    // Twice [weight sym(A) - (x+y) sym(B)].
    let entry = |i: usize, j: usize| {
        [
            [a[(i, j)], weight],
            [a[(j, i)], weight],
            [-b[(i, j)], x],
            [-b[(j, i)], x],
            [-b[(i, j)], y],
            [-b[(j, i)], y],
        ]
    };
    let (p, q, r) = (entry(0, 0), entry(0, 1), entry(1, 1));

    let (det, _) = scaled_quadruple_sum(product(p, r).chain(product(q, q.map(|[u, v]| [-u, v]))))?;
    if det < 0. {
        return Ok((1, 0));
    }
    let (trace, _) = scaled_triple_sum(p.into_iter().chain(r).map(|[u, v]| [u, v, 1.]))?;
    let zero = if det > 0. {
        0
    } else if trace == 0. {
        2
    } else {
        1
    };
    Ok((if trace < 0. { 2 - zero } else { 0 }, zero))
}

// Four times the determinant of the symmetric part.
fn determinant(m: MatRef<'_, f64>) -> Result<Scaled> {
    let (x, y, u, v) = (m[(0, 0)], m[(1, 1)], m[(0, 1)], m[(1, 0)]);
    let (det, exp) = scaled_triple_sum([[x, y, 4.], [-u, u, 1.], [-u, v, 2.], [-v, v, 1.]])?;
    Ok(Scaled::new(det, i64::from(exp)))
}

// P_X = 4 det(X), C = 2 ae + 2 bd - z u. The polynomial
// P_B λ² - 2C λ + P_A has C² - P_A P_B = 4 gap². Only the
// signs of C and P_A determine inertia at zero. Approximate roots
// initialize the search; exact midpoint counts decide every bit.
fn certify_pencil(
    a: MatRef<'_, f64>,
    b: MatRef<'_, f64>,
    pb: Scaled,
    gap: Scaled,
    roots: &mut [f64],
) -> Result<()> {
    let pa = determinant(a)?;
    let (z, y, u, r) = (a[(0, 1)], a[(1, 0)], b[(0, 1)], b[(1, 0)]);
    let (c, k) = scaled_triple_sum([
        [a[(0, 0)], b[(1, 1)], 2.],
        [a[(1, 1)], b[(0, 0)], 2.],
        [-z, u, 1.],
        [-z, r, 1.],
        [-y, u, 1.],
        [-y, r, 1.],
    ])?;
    let neg = c < 0.;
    let negative = if pa.mant < 0. {
        1
    } else if neg {
        1 + usize::from(pa.mant > 0.)
    } else {
        0
    };
    let zero = usize::from(pa.mant == 0.) * (1 + usize::from(c == 0.));
    let one = Scaled::from(1.);
    let big = sum_products(
        [
            [Scaled::new(c, i64::from(k)), one, one],
            [Scaled::new(gap.mant.copysign(c), gap.exp + 1), one, one],
        ]
        .into_iter(),
        None,
    );
    if big.mant != 0. {
        roots[usize::from(!neg)] = big.div(pb).restore(0);
        roots[usize::from(neg)] = pa.div(big).restore(0);
    }
    for (i, root) in roots.iter_mut().enumerate() {
        if (negative..negative + zero).contains(&i) {
            *root = 0.;
            continue;
        }
        let sign = if i < negative { -1. } else { 1. };
        *root = rounded_root(i, i < negative, root.abs(), |bits| {
            let x = sign * f64::from_bits(bits);
            if bits == f64::MAX.to_bits() {
                // MAX + 2^970 is halfway to 2^1024.
                pencil_count(a, b, 1., x, sign * crate::pow2_f64(970))
            } else {
                pencil_count(a, b, 2., x, sign * f64::from_bits(bits + 1))
            }
        })?;
        if !root.is_finite() || *root == 0. {
            return Err(Error::NumericalInstability {
                detail: "a symmetric eigenvalue is out of range".to_owned(),
            });
        }
    }
    Ok(())
}

// Compute xᵀ sym(B) y. Accumulate twice the inner product so both
// triangles survive even if one is smaller than an ulp of the other.
fn metric(b: MatRef<'_, f64>, [x, y]: [f64; 2], [z, t]: [f64; 2]) -> Result<Scaled> {
    let (b0, e, u, r) = (b[(0, 0)], b[(1, 1)], b[(0, 1)], b[(1, 0)]);
    let (m, k) = scaled_triple_sum([
        [b0, x, z],
        [b0, x, z],
        [e, y, t],
        [e, y, t],
        [u, x, t],
        [r, x, t],
        [u, y, z],
        [r, y, z],
    ])?;
    Ok(Scaled::new(m, i64::from(k) - 1))
}

fn smaller_magnitude(a: Scaled, b: Scaled) -> bool {
    b.mant != 0. && (a.mant == 0. || (a.exp, a.mant.abs()) < (b.exp, b.mant.abs()))
}

// Every vector is an eigenvector for a repeated root. Use Gauss
// reduction in the B metric to find a short direction before forming
// its B-orthogonal complement. Integral changes of basis avoid large,
// independently rounded coordinate differences. This choice affects only
// the basis: the returned columns must still pass the same metric check.
fn repeated(b: MatRef<'_, f64>) -> Result<[[Scaled; 2]; 2]> {
    // Remove the largest power of four dividing each diagonal,
    // including fractional powers for dyadic inputs. A power-of-two
    // change of units on either axis then leaves this search unchanged.
    let unit = |x: f64| {
        let s = Scaled::from(x);
        let least = s.exp as i32 - 52 + s.mant.to_bits().trailing_zeros().min(52) as i32;
        crate::pow2_f64(-least.div_euclid(2))
    };
    let (d0, d1) = (unit(b[(0, 0)]), unit(b[(1, 1)]));
    let (mut v, mut w) = ([d0, 0.], [0., d1]);
    if smaller_magnitude(metric(b, w, w)?, metric(b, v, v)?) {
        std::mem::swap(&mut v, &mut w);
    }
    let mut len = metric(b, v, v)?;
    // This bounded search improves the basis only. On exit the
    // current vector and its complement still need normalization.
    for _ in 0..64 {
        let k = metric(b, v, w)?.div(len).restore(0).round_ties_even();
        if k == 0. || k.abs() > crate::pow2_f64(53) {
            break;
        }
        let z = [(-k).mul_add(v[0], w[0]), (-k).mul_add(v[1], w[1])];
        if z[0].abs() > d0 * crate::pow2_f64(53) || z[1].abs() > d1 * crate::pow2_f64(53) {
            break;
        }
        let next = metric(b, z, z)?;
        if next.mant <= 0. || !smaller_magnitude(next, len) {
            break;
        }
        w = v;
        v = z;
        len = next;
    }
    let x = metric(b, v, [0., -1.])?;
    let y = metric(b, v, [1., 0.])?;
    Ok([v.map(Scaled::from), [x, y]])
}

// When both roots are exact and distinct, the spectral projector
// adj(A - λB)/(λ_other - λ) = det(B) v vᵀ fixes the direction without
// the extra common eigenvalue gap. Correct the quotient once before
// taking the longer column. This can recover exact integer directions.
fn projector(a: MatRef<'_, f64>, b: MatRef<'_, f64>, root: f64, other: f64) -> Result<[Scaled; 2]> {
    let one = Scaled::from(1.);
    let delta = pair_sum([[other, 1.], [-root, 1.]])?;
    let quotient = |i: usize, j: usize| -> Result<Scaled> {
        let args = [
            [a[(i, j)], 1.],
            [a[(j, i)], 1.],
            [-root, b[(i, j)]],
            [-root, b[(j, i)]],
        ];
        let z = pair_sum(args)?.div(delta);
        let terms = args.map(|[x, y]| [Scaled::from(x), Scaled::from(y), one]);
        let rem = sum_products(
            terms
                .into_iter()
                .chain([[z, Scaled::from(root), one], [z, Scaled::from(-other), one]]),
            None,
        );
        Ok(sum_products(
            [[z, one, one], [rem.div(delta), one, one]].into_iter(),
            None,
        ))
    };
    let (c, f, d) = (quotient(1, 1)?, quotient(0, 1)?, quotient(0, 0)?);
    let f = Scaled::new(-f.mant, f.exp);
    Ok(if smaller_magnitude(c, d) {
        [f, d]
    } else {
        [c, f]
    })
}

// With A = [a, z/2; z/2, d] and B = [b, u/2; u/2, e], let
// Q = b z - a u, R = e z - d u and T = a e - b d. Requiring Ax
// and Bx to be parallel gives Q x0² - 2 T x0 x1 - R x1² = 0.
// Form the two directions without subtracting close eigenvalues or
// subtracting two large terms in a triangular back-transformation.
fn solve_directions(
    a: MatRef<'_, f64>,
    b: MatRef<'_, f64>,
    pb: Scaled,
    roots: &mut [f64],
) -> Result<[[Scaled; 2]; 2]> {
    let (a0, d, z, y) = (a[(0, 0)], a[(1, 1)], a[(0, 1)], a[(1, 0)]);
    let (b0, e, u, r) = (b[(0, 0)], b[(1, 1)], b[(0, 1)], b[(1, 0)]);
    let cross = |x: f64, t: f64| [[t, z], [t, y], [-x, u], [-x, r]];
    let (left, right, center) = (cross(a0, b0), cross(d, e), [[a0, e], [-b0, d]]);
    let (q, rr, t) = (pair_sum(left)?, pair_sum(right)?, pair_sum(center)?);
    let one = Scaled::from(1.);
    let neg = |s: Scaled| Scaled::new(-s.mant, s.exp);
    let gap = if q.mant * rr.mant >= 0. {
        // With no cancellation, keep equal directions equal. For
        // example, sqrt(round(Q²)) can differ from round(Q).
        sum_products([[t, t, one], [q, rr, one]].into_iter(), None).sqrt()
    } else {
        let (m, k) = scaled_quadruple_sum(product(center, center).chain(product(left, right)))?;
        Scaled::new(m, i64::from(k)).sqrt()
    };
    certify_pencil(a, b, pb, gap, roots)?;
    let directions = if q.mant == 0. && t.mant == 0. {
        repeated(b)?
    } else {
        let gap = Scaled::new(gap.mant.copysign(t.mant), gap.exp);
        let h = sum_products([[t, one, one], [gap, one, one]].into_iter(), None);
        let plus = [h, q];
        let minus = [neg(rr), h];
        if t.mant >= 0. {
            [minus, plus]
        } else {
            [plus, minus]
        }
    };
    Ok(directions)
}

// Round one multiplier for both coordinates. A common integer
// factor can be removed before counting the available fraction bits.
// With k trailing zeros, multiplication by any integer up to 2^k
// is exact. With no trailing zero use a power of two.
fn normalize_together(dir: [Scaled; 2], norm: impl Fn([Scaled; 2]) -> Scaled) -> [f64; 2] {
    let [x, y] = primitive(dir);
    let scale = Scaled::from(1.).div(norm([x, y]).sqrt());
    let k = (x.mant.to_bits() | y.mant.to_bits())
        .trailing_zeros()
        .min(52) as i32;
    let bits = (k - 1).max(0);
    let mant = (scale.mant * crate::pow2_f64(bits)).round_ties_even();
    [x, y].map(|z| Scaled::new(z.mant * mant, z.exp + scale.exp - i64::from(bits)).restore(0))
}

fn solve(
    a: MatRef<'_, f64>,
    b: MatRef<'_, f64>,
    pb: Scaled,
    roots: &mut [f64],
    v: &mut Mat<f64>,
) -> Result<()> {
    let (b0, e, u, r) = (b[(0, 0)], b[(1, 1)], b[(0, 1)], b[(1, 0)]);
    let dirs = solve_directions(a, b, pb, roots)?;
    let null = [pair_sum([[-u, 1.], [-r, 1.]])?, Scaled::new(b0, 1)];
    let failure = || Error::NumericalInstability {
        detail: "symmetric eigenbasis lost orthogonality".to_owned(),
    };
    let norm_sq = |[x, y]: [Scaled; 2]| {
        sum_products(
            [
                [Scaled::from(b0), x, x],
                [Scaled::from(u), x, y],
                [Scaled::from(r), x, y],
                [Scaled::from(e), y, y],
            ]
            .into_iter(),
            None,
        )
    };
    let normalize = |v: &mut Mat<f64>, dirs: [[Scaled; 2]; 2]| -> Result<bool> {
        for (j, [x, y]) in dirs.into_iter().enumerate() {
            let square = norm_sq([x, y]);
            if square.mant <= 0. {
                return Err(failure());
            }
            let n = square.sqrt();
            v[(0, j)] = x.div(n).restore(0);
            v[(1, j)] = y.div(n).restore(0);
        }
        if orthogonal(b, v.as_ref())? {
            return Ok(true);
        }
        let original = [[v[(0, 0)], v[(1, 0)]], [v[(0, 1)], v[(1, 1)]]];
        for (j, dir) in dirs.into_iter().enumerate() {
            [v[(0, j)], v[(1, j)]] = normalize_together(dir, norm_sq);
        }
        if orthogonal(b, v.as_ref())? && accurate(a, b, roots, v.as_ref())? {
            return Ok(true);
        }
        for (j, dir) in original.into_iter().enumerate() {
            [v[(0, j)], v[(1, j)]] = dir;
        }
        Ok(false)
    };
    if normalize(v, dirs)? {
        return Ok(());
    }
    if roots[0] != roots[1]
        && pencil_count(a, b, 1., roots[0], 0.)?.1 == 1
        && pencil_count(a, b, 1., roots[1], 0.)?.1 == 1
        && normalize(
            v,
            [
                projector(a, b, roots[0], roots[1])?,
                projector(a, b, roots[1], roots[0])?,
            ],
        )?
    {
        return Ok(());
    }

    // The column with the larger first coordinate suffers more
    // cancellation against B's first row. Try its limiting null
    // direction with one multiplier that keeps this ratio exact.
    let j = usize::from(v[(0, 1)].abs() > v[(0, 0)].abs());
    [v[(0, j)], v[(1, j)]] = normalize_together(null, norm_sq);
    if !orthogonal(b, v.as_ref())? || !accurate(a, b, roots, v.as_ref())? {
        return Err(failure());
    }
    Ok(())
}

// Verify the final components in the original equation, especially
// after replacing a poorly represented direction. A subnormal root
// can incur half a subnormal step in absolute error. Remove only this
// unavoidable quantization allowance from the residual.
fn accurate(
    a: MatRef<'_, f64>,
    b: MatRef<'_, f64>,
    roots: &[f64],
    v: MatRef<'_, f64>,
) -> Result<bool> {
    let diag = |m: MatRef<'_, f64>| Scaled::from(m[(0, 0)].abs().max(m[(1, 1)].abs()));
    let one = Scaled::from(1.);
    let larger = |x: Scaled, y: Scaled| if smaller_magnitude(x, y) { y } else { x };
    let amax = larger(diag(a), metric(a, [1., 0.], [0., 1.])?);
    let bmax = diag(b);
    for j in 0..2 {
        let col = [v[(0, j)], v[(1, j)]];
        let lambda = Scaled::from(roots[j]);
        let scale = larger(
            amax,
            Scaled::new(lambda.mant * bmax.mant, lambda.exp + bmax.exp),
        );
        let length = Scaled::from(col[0].abs().max(col[1].abs()));
        let limit = Scaled::new(
            scale.mant.abs() * length.mant * 1e-12,
            scale.exp + length.exp,
        );
        for axis in [[1., 0.], [0., 1.]] {
            let av = metric(a, col, axis)?;
            let bv = metric(b, col, axis)?;
            let res = sum_products(
                [[av, one, one], [bv, lambda, Scaled::from(-1.)]].into_iter(),
                None,
            );
            let bound = if roots[j].is_subnormal() {
                let half = Scaled::new(bv.mant.abs(), bv.exp - 1075);
                sum_products([[limit, one, one], [half, one, one]].into_iter(), None)
            } else {
                limit
            };
            if smaller_magnitude(bound, res) {
                return Ok(false);
            }
        }
    }
    Ok(true)
}

// Rounding can make two independent directions coincide near a singular
// B. Check the stored vectors in the original metric. Allow for the loss
// of roughly half the precision at condition numbers of order 1/epsilon.
fn orthogonal(b: MatRef<'_, f64>, v: MatRef<'_, f64>) -> Result<bool> {
    if !v.as_storage_slice().iter().all(|v| v.is_finite()) {
        return Ok(false);
    }
    for j in 0..2 {
        for i in 0..=j {
            let col = |k| [v[(0, k)], v[(1, k)]];
            let entry = metric(b, col(i), col(j))?.restore(0);
            if (entry - f64::from(i == j)).abs() > 4. * f64::EPSILON.sqrt() {
                return Ok(false);
            }
        }
    }
    Ok(true)
}

pub(super) fn finish(
    a: MatRef<'_, f64>,
    b: MatRef<'_, f64>,
    trial: Result<GenSymEig>,
) -> Result<GenSymEig> {
    if b[(0, 0)] <= 0. || b[(1, 1)] <= 0. {
        return trial;
    }
    match &trial {
        Ok(eig) => {
            let (x, y) = (eig.eigenvalues[0].abs(), eig.eigenvalues[1].abs());
            let large = x.max(y);
            let small = x.min(y);
            let near = if b[(0, 1)] == -b[(1, 0)] {
                false
            } else {
                super::symmetric_avg(b[(0, 1)], b[(1, 0)]).abs()
                    >= (1. - crate::pow2_f64(-12)) * b[(0, 0)].sqrt() * b[(1, 1)].sqrt()
            };
            if !near
                && large < f64::MAX / 2.
                && small > (4. * f64::MIN_POSITIVE).max(large * crate::pow2_f64(-12))
            {
                return trial;
            }
        }
        Err(Error::NumericalInstability { .. } | Error::NotPositiveDefinite { .. }) => (),
        Err(_) => return trial,
    }
    resolve(a, b, trial)
}

#[cold]
fn resolve(a: MatRef<'_, f64>, b: MatRef<'_, f64>, trial: Result<GenSymEig>) -> Result<GenSymEig> {
    let p = determinant(b)?;
    if p.mant <= 0. {
        return Err(Error::NotPositiveDefinite {
            pivot_index: 1,
            pivot_value: p.div(Scaled::from(b[(0, 0)])).restore(-2),
        });
    }
    let mut pair = if let Ok(pair) = trial {
        pair
    } else {
        let mut eigenvalues = Vec::new();
        crate::reuse::resize(&mut eigenvalues, 2, 0.)?;
        GenSymEig {
            eigenvalues,
            eigenvectors: Mat::try_zeros(2, 2)?,
        }
    };
    solve(a, b, p, &mut pair.eigenvalues, &mut pair.eigenvectors)?;
    Ok(pair)
}

// The off-diagonal is the exact mean of the two triangles. If h is
// rounded before solving, the low part can change the determinant
// near |h| = sqrt(|a*d|), even when both roots are in normal range.
// The other two bounds cover the overflow midpoint (row sum) and
// the zero midpoint (same determinant grid as needs_rank_witness).
pub(super) fn needs_symmetric(a: MatRef<'_, f64>, min_exp: i32, max_exp: i32) -> bool {
    if max_exp >= 1022 || 2 * min_exp - max_exp <= -967 {
        return true;
    }
    let (x, y) = (a[(0, 1)], a[(1, 0)]);
    if x == y || x == -y {
        return false;
    }
    let (p, q) = (a[(0, 0)], a[(1, 1)]);
    if p == 0. || q == 0. || p.is_sign_negative() != q.is_sign_negative() {
        return false;
    }
    // In this exponent window the sum cannot overflow and halving
    // it is exact. A zero residual means there is no lost low part.
    let (sum, low) = linearspan_core::two_sum(x, y);
    if low == 0. {
        return false;
    }
    // Reserve twelve bits of relative headroom for cancellation.
    // Exact inertia determines the number of nonzero roots.
    let g = p.abs().sqrt() * q.abs().sqrt();
    (0.5 * sum.abs() - g).abs() <= crate::pow2_f64(-12) * g
}

// An ordinary pair is a pencil with identity metric and 4 det(B) = 4.
// The caller supplies both outputs, including on this exceptional path.
#[cold]
pub(super) fn symmetric(
    a: MatRef<'_, f64>,
    roots: &mut [f64],
    vectors: &mut Mat<f64>,
) -> Result<()> {
    let b = MatRef::from_col_major_slice(&[1., 0., 0., 1.], 2, 2)?;
    solve(a, b, Scaled::from(4.), roots, vectors)
}

#[cfg(test)]
mod tests {
    use super::*;
    use linearspan_core::Par;

    fn matrix(x: &[f64; 4]) -> MatRef<'_, f64> {
        MatRef::from_row_major_slice(x, 2, 2).unwrap()
    }

    #[test]
    fn certify_tiny_roots_before_rounding_the_congruence() {
        let m = f64::from_bits(1);
        // With A00=MAX, the off-diagonal depresses the small root
        // strictly below A11 / b. Even that tiny shift breaks a tie.
        for (i, b, units) in [
            (1., 2., 0.),
            (1., 3., 0.),
            (4., 6., 1.),
            (5., 2., 2.),
            (6., 4., 1.),
            (7., 2., 3.),
        ] {
            for sign in [-1., 1.] {
                let a = [sign * f64::MAX, m, m, sign * i * m];
                let weight = [b, 0., 0., b];
                for mut data in [a, [a[3], a[1], a[2], a[0]]] {
                    let pair = GenSymEig::factor(matrix(&data), matrix(&weight));
                    if units == 0. {
                        assert!(matches!(pair, Err(Error::NumericalInstability { .. })));
                    } else {
                        let mut expected = [sign * units * m, sign * (f64::MAX / b)];
                        expected.sort_by(f64::total_cmp);
                        assert_eq!(pair.unwrap().eigenvalues(), expected);
                    }
                    data[1] = 0.;
                    data[2] = 0.;
                    // A diagonal input still follows one ordinary division.
                    if i == 6. {
                        assert_eq!(
                            GenSymEig::factor(matrix(&data), matrix(&weight))
                                .unwrap()
                                .eigenvalues()[usize::from(sign < 0.)],
                            sign * 2. * m
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn preserve_hidden_low_parts_and_reject_collapsed_columns() {
        let m = f64::from_bits(1);
        let id = matrix(&[1., 0., 0., 1.]);
        for low in [0., m] {
            let b = [1., 2., low, 1.];
            assert!(matches!(
                GenSymEig::factor(id, matrix(&b)),
                Err(Error::NotPositiveDefinite { pivot_index: 1, .. })
            ));
        }
        // B is SPD. The two finite roots of this indefinite pencil
        // have directions too close to remain independent in binary64.
        let b = [1., 2., -m, 1.];
        assert!(matches!(
            GenSymEig::factor(matrix(&[1., 0., 0., -1.]), matrix(&b)),
            Err(Error::NumericalInstability { .. })
        ));
        let a = [1., 2., 2. * m, 1.];
        assert_eq!(
            GenSymEig::factor(matrix(&a), id).unwrap().eigenvalues(),
            [-m, 2.]
        );

        let b = [1.7, 3.4, -2_f64.powi(-60), 1.7];
        let a = matrix(&[1., 0.125, 0.125, 1.]);
        for weight in [matrix(&b), matrix(&b).transpose()] {
            let f = GenSymEig::factor_with_par(a, weight, Par::Threads(4)).unwrap();
            let q = f.eigenvectors();
            assert_eq!(f.eigenvalues(), [1.125 / 3.4, 0.875 * 2_f64.powi(61)]);
            assert_eq!(q[(0, 0)], q[(1, 0)]);
            assert_eq!(q[(0, 1)], -q[(1, 1)]);
            assert_eq!(q[(0, 1)].abs(), 2_f64.powi(30));
        }
    }

    #[test]
    fn recover_integer_directions_after_changes_of_units() {
        // det U = 1. In the coordinates w = U diag(s,t) v, B becomes
        // the identity, and A is either I or diag(3,-2). Compute the
        // integer coefficients before converting them to binary64.
        let p = (1_i64 << 25) - 1;
        let (q, r) = (p + 1, p - 1);
        for (s, t) in [(1., 1.), (2_f64.powi(-420), 2_f64.powi(415))] {
            let form = |x: i64, y: i64| {
                let f = (x * p * q + y * r * p) as f64 * s * t;
                [
                    (x * p * p + y * r * r) as f64 * s * s,
                    f,
                    f,
                    (x * q * q + y * p * p) as f64 * t * t,
                ]
            };
            let b = form(1, 1);
            for (a, expected) in [(b, [1., 1.]), (form(3, -2), [-2., 3.])] {
                let f = GenSymEig::factor(matrix(&a), matrix(&b)).unwrap();
                let v = f.eigenvectors();
                assert_eq!(f.eigenvalues(), expected);
                let mut w = [[0.; 2]; 2];
                for j in 0..2 {
                    let (x, y) = (s * v[(0, j)], t * v[(1, j)]);
                    w[j] = [p as f64 * x + q as f64 * y, r as f64 * x + p as f64 * y];
                    assert_eq!(w[j][0] * w[j][0] + w[j][1] * w[j][1], 1.);
                }
                assert_eq!(w[0][0] * w[1][0] + w[0][1] * w[1][1], 0.);
                if a != b {
                    assert_eq!([w[0][0], w[1][1]], [0., 0.]);
                }
            }
        }
    }

    #[test]
    fn rounding_a_limiting_direction_preserves_its_companion() {
        let a = matrix(&[1., 0., 0., 1.3]);
        let data = [1., 6., -2_f64.powi(-77), 9.];
        let f = GenSymEig::factor(a, matrix(&data)).unwrap();
        // Here xᵀBy = (x0+3x1)(y0+3y1) - 2^-78 (x0 y1 + x1 y0).
        let v = f.eigenvectors();
        for i in 0..2 {
            for j in 0..2 {
                let (x, y, z, t) = (v[(0, i)], v[(1, i)], v[(0, j)], v[(1, j)]);
                let g = y.mul_add(3., x) * t.mul_add(3., z) - 2_f64.powi(-78) * (x * t + y * z);
                assert!((g - f64::from(i == j)).abs() < 1e-12);
            }
        }
    }
}
