//! Solve using the original design when column scaling reaches the
//! subnormal range. The rounded reflectors alone cannot recover these rows.

use crate::scaled::{Expansion, Scaled, sum_products};
use linearspan_core::{Error, MatMut, MatRef, Result};

const STEPS: usize = 128;
const ZERO_EXP: i64 = i64::MIN / 4;

fn upper(x: Scaled) -> i64 {
    if x.mant == 0. { ZERO_EXP } else { x.exp + 2 }
}

fn ceil_log2(n: usize) -> i64 {
    i64::from(usize::BITS - n.saturating_sub(1).leading_zeros())
}

// For nonzero a, a / 2^v is an odd integer.
fn valuation(a: f64) -> i64 {
    let e = i64::from(linearspan_core::norm::pow2_exponent(a));
    (e - 52).max(-1074) + i64::from(a.to_bits().trailing_zeros().min(52))
}
pub(crate) fn scratch_len(rank: usize) -> Result<usize> {
    if rank <= 2 {
        return Ok(0);
    }
    rank.checked_mul(2 * STEPS + 3)
        .ok_or(Error::AllocationFailed {
            bytes: usize::MAX,
            align: 64,
        })
}

// Use two f64 slots per component so a solve can use the caller's Workspace.
// For a rank-r factor, 8r² <= isize::MAX. Even 128 sweeps of two triangular
// solves cannot push the exponent past the exactly representable integers.
fn get(pair: [f64; 2]) -> Scaled {
    Scaled {
        mant: pair[0],
        exp: pair[1] as i64,
    }
}
fn put(x: Scaled) -> [f64; 2] {
    [x.mant, x.exp as f64]
}

pub(crate) struct Projection<'a> {
    pub(crate) a: MatRef<'a, f64>,
    pub(crate) qr: MatRef<'a, f64>,
    pub(crate) rank: usize,
}

const ONE: Scaled = Scaled { mant: 1., exp: 0 };
fn collapse(history: &[[f64; 2]], rank: usize, j: usize) -> Scaled {
    sum_products(
        history
            .chunks_exact(rank)
            .map(|part| [get(part[j]), ONE, ONE]),
        None,
    )
}

// A normalized f64 estimate can land on an exact midpoint of the
// subnormal lattice. Compare the original sum against that midpoint,
// certifying its side or an exact tie with the same integer bound.
fn restore_edge(
    old: &[[f64; 2]],
    r: usize,
    j: usize,
    x: Scaled,
    volume: i64,
    divisor: i64,
    err: i64,
) -> Option<f64> {
    let value = x.restore(0);
    let sub = (-1075..=-1023).contains(&x.exp);
    let overflow = value.abs() == f64::MAX || x.exp == 1024 && x.mant.abs() == 1.;
    let units = if sub { x.restore(1075).abs() } else { 0. };
    if !overflow && (!sub || units.fract() != 0. || units as u64 & 1 == 0) {
        return Some(value);
    }
    let sign = x.mant.signum();
    let (lo, hi, cut, tail, exp) = if sub {
        let bits = (units as u64) >> 1;
        (
            f64::from_bits(bits),
            f64::from_bits(bits + 1),
            Scaled {
                mant: -x.mant.abs(),
                ..x
            },
            Scaled::ZERO,
            -1075,
        )
    } else {
        (
            f64::MAX,
            f64::INFINITY,
            Scaled::from(-f64::MAX),
            Scaled {
                mant: -1.,
                exp: 970,
            },
            970,
        )
    };
    let delta = sum_products(
        old.chunks_exact(r)
            .map(|p| [get(p[j]), Scaled::from(sign), ONE])
            .chain([[cut, ONE, ONE], [tail, ONE, ONE]]),
        None,
    );
    let base = exp.min(divisor);
    let exact = volume + upper(delta) - base <= -2 && err - base <= -2;
    let result = if exact {
        if lo.to_bits() & 1 == 0 { lo } else { hi }
    } else if delta.mant != 0. && err < delta.exp - 1 {
        if delta.mant > 0. { hi } else { lo }
    } else {
        return None;
    };
    Some(sign * result)
}

// Entries are integer exponents. Store them in the f64 workspace alongside
// the correction history. The first field of each column records a common
// divisor, the second a strict upper bound on its norm before division.
struct Bounds<'a> {
    rows: &'a [f64],
    columns: &'a [[f64; 2]],
    volume: i64,
}

impl Projection<'_> {
    fn bounds<'a>(
        &self,
        rows: &'a mut [f64],
        bounds: &'a mut [[f64; 2]],
        column: &dyn Fn(usize) -> (usize, Scaled),
    ) -> Bounds<'a> {
        let r = self.rank;
        let m = self.a.nrows();
        // For a square solve remove powers of two from rows of A.
        // In least squares only column scaling preserves the objective.
        let square = m == r;
        let mut volume = 0;
        // w_i aligns row peaks. Remove each resulting column's common
        // binary divisor 2^v_j, then remove any remaining whole row powers.
        if square {
            for (i, row) in rows.iter_mut().enumerate() {
                *row = (0..r)
                    .map(|j| self.a[(i, column(j).0)])
                    .filter(|&a| a != 0.)
                    .map(linearspan_core::norm::pow2_exponent)
                    .max()
                    .unwrap_or(0) as f64;
            }
        }
        for (j, slot) in bounds.iter_mut().enumerate() {
            let aj = column(j).0;
            slot[0] = (0..m)
                .filter_map(|i| {
                    let a = self.a[(i, aj)];
                    let row = if square { rows[i] as i64 } else { 0 };
                    (a != 0.).then(|| valuation(a) - row)
                })
                .min()
                .unwrap_or(0) as f64;
        }
        if square {
            for (i, row) in rows.iter_mut().enumerate() {
                *row = (0..r)
                    .filter_map(|j| {
                        let a = self.a[(i, column(j).0)];
                        (a != 0.).then(|| valuation(a) - bounds[j][0] as i64)
                    })
                    .min()
                    .unwrap_or(0) as f64;
            }
        }
        let height = (ceil_log2(m) + 1) / 2 + 1;
        for (j, slot) in bounds.iter_mut().enumerate() {
            let aj = column(j).0;
            let h = (0..m)
                .filter_map(|i| {
                    let a = self.a[(i, aj)];
                    let row = if square { rows[i] as i64 } else { 0 };
                    (a != 0.)
                        .then(|| height + i64::from(linearspan_core::norm::pow2_exponent(a)) - row)
                })
                .max()
                .unwrap_or(0);
            slot[1] = h as f64;
            volume += (h - slot[0] as i64) * if square { 1 } else { 2 };
        }
        Bounds {
            rows,
            columns: bounds,
            volume,
        }
    }

    fn gradient(
        &self,
        b: MatRef<'_, f64>,
        history: &[[f64; 2]],
        correction: &mut [[f64; 2]],
        limits: &Bounds<'_>,
        column: &dyn Fn(usize) -> (usize, Scaled),
    ) -> i64 {
        let (r, m) = (self.rank, self.a.nrows());
        let square = m == r;
        // Form D^-1 P^T A^T (b - A x) directly. Rounding the residual
        // to f64 first can erase its projection, even its sign. Retain
        // earlier corrections separately until the final rounding.
        let old = history;
        let residual = |i: usize, left: Scaled| {
            std::iter::once([left, Scaled::from(b[(i, 0)]), ONE]).chain(
                (0..r)
                    .filter_map(move |k| {
                        let a = self.a[(i, column(k).0)];
                        (a != 0.).then(|| (k, Scaled::from(-a)))
                    })
                    .flat_map(move |(k, a)| old.chunks_exact(r).map(move |x| [left, a, get(x[k])])),
            )
        };
        let mut max_gradient = ZERO_EXP;
        for (j, slot) in correction.iter_mut().enumerate() {
            let (aj, scale) = column(j);
            let gradient = sum_products(
                (0..m)
                    .filter_map(|i| {
                        let a = self.a[(i, aj)];
                        (a != 0.).then(|| (i, Scaled::from(a)))
                    })
                    .flat_map(|(i, left)| residual(i, left)),
                None,
            );
            if !square && gradient.mant != 0. {
                max_gradient = max_gradient.max(upper(gradient) - limits.columns[j][1] as i64);
            }
            *slot = put(gradient.div(scale));
        }
        if square {
            for (i, &row) in limits.rows.iter().enumerate() {
                let rem = sum_products(residual(i, ONE), None);
                if rem.mant != 0. {
                    max_gradient = max_gradient.max(upper(rem) - row as i64);
                }
            }
        }
        max_gradient
    }

    fn solve_correction(
        &self,
        correction: &mut [[f64; 2]],
        column: &dyn Fn(usize) -> (usize, Scaled),
    ) -> i64 {
        let r = self.rank;
        // R^T z = gradient, R y = z. R is only a preconditioner.
        // Neither A^T A nor a common f64 shift for z is needed.
        for j in 0..r {
            let value = sum_products(
                std::iter::once([get(correction[j]), ONE, ONE]).chain(
                    (0..j).map(|k| [Scaled::from(-self.qr[(k, j)]), get(correction[k]), ONE]),
                ),
                None,
            );
            correction[j] = put(value.div(Scaled::from(self.qr[(j, j)])));
        }
        for j in (0..r).rev() {
            let value = sum_products(
                std::iter::once([get(correction[j]), ONE, ONE]).chain(
                    (j + 1..r).map(|k| [Scaled::from(-self.qr[(j, k)]), get(correction[k]), ONE]),
                ),
                None,
            );
            correction[j] = put(value.div(Scaled::from(self.qr[(j, j)])));
        }
        let mut largest = ZERO_EXP;
        for (j, pair) in correction.iter_mut().enumerate() {
            let scale = column(j).1;
            let change = get(*pair).div(scale);
            *pair = put(change);
            if change.mant != 0. {
                largest = largest.max(upper(change) + scale.exp);
            }
        }
        largest
    }

    // Test the entire normal residual. One exactly stationary rounded
    // vector is conclusive even if the norm of the LS residual is large.
    fn stationary(
        &self,
        b: MatRef<'_, f64>,
        x: MatRef<'_, f64>,
        column: &dyn Fn(usize) -> (usize, Scaled),
    ) -> Result<bool> {
        let r = self.rank;
        for j in 0..r {
            let aj = column(j).0;
            let terms = (0..self.a.nrows()).flat_map(|i| {
                let aij = self.a[(i, aj)];
                std::iter::once([aij, b[(i, 0)], 1.]).chain((0..r).map(move |k| {
                    let ak = column(k).0;
                    [-aij, self.a[(i, ak)], x[(ak, 0)]]
                }))
            });
            if linearspan_core::exact::scaled_triple_sum(terms)?.0 != 0. {
                return Ok(false);
            }
        }
        Ok(true)
    }

    #[cold]
    #[inline(never)]
    pub(crate) fn solve(
        &self,
        b: MatRef<'_, f64>,
        mut out: MatMut<'_, f64>,
        scratch: &mut [f64],
        column: &dyn Fn(usize) -> (usize, Scaled),
    ) -> Result<()> {
        let r = self.rank;
        out.fill(0.);
        if r <= 2 {
            return self.direct(b, out, column(0).0, (r == 2).then(|| column(1).0));
        }
        let (rows, scratch) = scratch.split_at_mut(r);
        let (parts, _) = scratch.as_chunks_mut::<2>();
        let (bounds, parts) = parts.split_at_mut(r);
        let m = self.a.nrows();
        let limits = self.bounds(rows, bounds, column);
        let volume = limits.volume;
        let square = m == r;
        for c in 0..b.ncols() {
            let Some(vb) = (0..m)
                .filter(|&i| b[(i, c)] != 0.)
                .map(|i| {
                    let row = if square { limits.rows[i] as i64 } else { 0 };
                    valuation(b[(i, c)]) - row
                })
                .min()
            else {
                continue;
            };
            let mut done = false;
            for pass in 0..STEPS {
                let (history, next) = parts.split_at_mut(pass * r);
                let correction = &mut next[..r];

                let max_gradient = self.gradient(b.col(c)?, history, correction, &limits, column);
                let largest = self.solve_correction(correction, column);
                let solved = &parts[..(pass + 1) * r];
                let mut smallest = i64::MAX / 4;
                let mut in_range = true;
                let mut bounded = true;
                let mut resolved = true;
                for (j, &bounds) in limits.columns.iter().enumerate() {
                    let (aj, scale) = column(j);
                    let old = collapse(&solved[..pass * r], r, j);
                    let x = collapse(solved, r, j);
                    let [v, h] = bounds.map(|n| n as i64);
                    // For integral U_j = A_j / 2^v_j and w = b / 2^vb, let
                    // G = U^T U. Hadamard and Cauchy-Schwarz bound det(G)
                    // by 2^volume and cofactors by 2^(volume-l_j-l_k),
                    // where l_j = h_j-v_j. Apply these to
                    // det(G) z*_j = det(G) z_j + [adj(G) U^T (w-Uz)]_j
                    // using z_j = old_j * 2^(v_j-vb). If both terms have
                    // magnitude below 1/2, the integer numerator is zero.
                    // For square A use the same argument with U instead of G
                    // and row-scaled residuals instead of gradients.
                    let zero = volume - vb + v + upper(old) <= -2
                        && volume - vb - (h - v) + ceil_log2(r) + max_gradient <= -2;
                    if zero {
                        out[(aj, c)] = 0.;
                        continue;
                    }
                    // det >= 1 also bounds the absolute error when it is
                    // cheaper to certify directly in original coordinates.
                    let err_exp = volume - h + ceil_log2(r) + max_gradient;
                    let value = restore_edge(&solved[..pass * r], r, j, x, volume, vb - v, err_exp)
                        .unwrap_or_else(|| {
                            resolved = false;
                            x.restore(0)
                        });
                    bounded &= old.mant != 0. && err_exp < old.exp - 54 && old.restore(0) == value;
                    in_range &= value.is_finite() && value != 0.;
                    smallest = if x.mant == 0. {
                        ZERO_EXP
                    } else {
                        smallest.min(x.exp + scale.exp)
                    };
                    out[(aj, c)] = value;
                }
                // An earlier column's low bits can still change a much smaller
                // coefficient. Compare the largest scaled correction against
                // the smallest active scaled coefficient, with guard bits.
                if resolved && (bounded || largest == ZERO_EXP || smallest > largest + 61) {
                    if !in_range {
                        return Err(range_error());
                    }
                    done = true;
                    break;
                }

                // A rounded, exactly stationary vector is also conclusive.
                // Guess zero for components shrinking sharply. No guess is
                // accepted without checking the entire original gradient.
                for j in 0..r {
                    let aj = column(j).0;
                    if out[(aj, c)] == 0. {
                        out[(aj, c)] = 0.;
                        continue;
                    }
                    let x = collapse(solved, r, j);
                    let step = get(solved[pass * r + j]);
                    if !out[(aj, c)].is_finite() || (step.mant != 0. && x.exp < step.exp - 8) {
                        out[(aj, c)] = 0.;
                    }
                }
                if self.stationary(b.col(c)?, out.as_ref().col(c)?, column)? {
                    done = true;
                    break;
                }
            }
            if !done {
                return Err(Error::NumericalInstability {
                    detail: "equilibrated QR refinement did not converge".to_owned(),
                });
            }
        }
        Ok(())
    }
}

// Cramer's rule for one or two active columns. Each Gram entry remains
// an exact expansion, so subtraction in the determinant loses no bits.
// This takes one pass per dot product and constant stack space.
#[derive(Clone, Copy)]
struct Minor<'a>(&'a [Scaled], &'a [Scaled], &'a [Scaled], &'a [Scaled]);

impl<'a> Minor<'a> {
    fn terms(self, w: Scaled) -> impl Iterator<Item = [Scaled; 3]> + Clone + 'a {
        [
            (self.0, self.1, w),
            (self.2, self.3, Scaled { mant: -w.mant, ..w }),
        ]
        .into_iter()
        .flat_map(|(x, y, w)| {
            x.iter()
                .flat_map(move |&a| y.iter().map(move |&b| [w, a, b]))
        })
    }

    fn value(self) -> Scaled {
        sum_products(self.terms(ONE), None)
    }

    // Both numerator and denominator are rounded for the initial quotient.
    // Compare 2|N| with D(q + adjacent) exactly, even at 2^-1075 and at
    // the overflow midpoint. Equal distances select the even significand.
    fn quotient(self, d: Self, den: Scaled) -> Result<f64> {
        let num = self.value();
        if num.mant == 0. {
            return Ok(0.);
        }
        let sign = num.mant.signum();
        let mut q = num.div(den).restore(0).abs().min(f64::MAX);
        // The initial three roundings cost at most four adjacent steps.
        for _ in 0..6 {
            let diff = sum_products(self.terms(sign.into()).chain(d.terms((-q).into())), None);
            if diff.mant == 0. {
                return Ok(sign * q);
            }
            let up = diff.mant > 0.;
            let next = if up { q.next_up() } else { q.next_down() };
            let neighbor = if next.is_infinite() {
                Scaled {
                    mant: -1.,
                    exp: 1024,
                }
            } else {
                (-next).into()
            };
            let gap = sum_products(
                self.terms((2. * sign).into())
                    .chain(d.terms((-q).into()))
                    .chain(d.terms(neighbor)),
                None,
            );
            if (gap.mant == 0. && q.to_bits() & 1 == 0) || (gap.mant != 0. && (gap.mant > 0.) != up)
            {
                return if q == 0. {
                    Err(range_error())
                } else {
                    Ok(sign * q)
                };
            }
            if next.is_infinite() {
                return Err(range_error());
            }
            q = next;
        }
        Err(Error::NumericalInstability {
            detail: "could not bound the equilibrated QR quotient".to_owned(),
        })
    }
}

fn range_error() -> Error {
    Error::NumericalInstability {
        detail: "equilibrated QR coefficient is outside the f64 range".to_owned(),
    }
}

fn dot(a: MatRef<'_, f64>, b: MatRef<'_, f64>) -> Result<Expansion> {
    Expansion::sum((0..a.nrows()).map(|i| [a[(i, 0)].into(), b[(i, 0)].into(), ONE]))
        .map(|(parts, _)| parts)
}

impl Projection<'_> {
    #[inline(never)]
    fn direct(
        &self,
        b: MatRef<'_, f64>,
        mut out: MatMut<'_, f64>,
        p: usize,
        q: Option<usize>,
    ) -> Result<()> {
        let x = self.a.col(p)?;
        let xx = dot(x, x)?;
        let pair = if let Some(q) = q {
            let y = self.a.col(q)?;
            Some((q, y, dot(x, y)?, dot(y, y)?))
        } else {
            None
        };
        let (xy, yy) = pair
            .as_ref()
            .map_or((&[][..], &[ONE][..]), |(_, _, xy, yy)| {
                (xy.parts(), yy.parts())
            });
        let d = Minor(xx.parts(), yy, xy, xy);
        let den = d.value();
        if den.mant <= 0. {
            return Err(Error::NumericalInstability {
                detail: "selected QR columns have singular Gram matrix".to_owned(),
            });
        }
        for c in 0..b.ncols() {
            let rhs = b.col(c)?;
            let xb = dot(x, rhs)?;
            if let Some((q, y, _, _)) = &pair {
                let yb = dot(*y, rhs)?;
                out[(p, c)] = Minor(xb.parts(), yy, xy, yb.parts()).quotient(d, den)?;
                out[(*q, c)] = Minor(xx.parts(), yb.parts(), xy, xb.parts()).quotient(d, den)?;
            } else {
                out[(p, c)] = Minor(xb.parts(), yy, &[], &[]).quotient(d, den)?;
            }
        }
        Ok(())
    }
}
