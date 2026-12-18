//! Bounded certification for a strongly graded symmetric tridiagonal.
//!
//! A backward stable QR sweep can still turn a tiny isolated eigenvalue
//! into zero. For an original tridiagonal, count roots relative to an
//! exact binary64 midpoint using signs of the leading minors of T - xI.
//! Refine roots hidden by the backward error scale and roots near
//! overflow. Reuse the QR or divide-and-conquer basis and scratch.

use linearspan_core::{Error, MatRef, Result, WorkspaceFrame};

const BITS: usize = 30;
const RADIX: i64 = 1 << BITS;

// In units of 2^-1075 the absolute values of all entries and rounding
// midpoints are below 2^2099. A row of T-xI has norm below 2^2101.
// Hadamard bounds every minor. Allow a sign digit and carry space.
const fn words(n: usize) -> usize {
    (2101 * n).div_ceil(BITS) + 4
}
const FRACTION: u64 = (1 << 52) - 1;

#[derive(Clone, Copy, Default)]
struct Term {
    coeff: i128,
    shift: usize,
}

impl Term {
    // Exact x * 2^1075, or (x + ulp(x)/2) * 2^1075 for x >= 0.
    fn parts(x: f64, midpoint: bool) -> Self {
        let bits = x.abs().to_bits();
        let field = (bits >> 52) as usize;
        let sig = (bits & FRACTION) | (u64::from(field != 0) << 52);
        let mut coeff = i128::from(sig);
        let mut shift = field.max(1);
        if midpoint {
            coeff = 2 * coeff + 1;
            shift -= 1;
        }
        if x < 0. {
            coeff = -coeff;
        }
        Self { coeff, shift }
    }

    fn neg_square(x: f64) -> Self {
        let t = Self::parts(x, false);
        Self {
            coeff: -t.coeff * t.coeff,
            shift: 2 * t.shift,
        }
    }

    // Add coeff * 2^shift * src to dst, without carrying. At most
    // 3 + 3 + 5 coefficient digits contribute to one output digit.
    // Each product has size < 2^59. The sum and carry fit in i64.
    fn add(self, src: &[i64], dst: &mut [i64]) {
        if self.coeff == 0 || src.is_empty() {
            return;
        }
        let mut mag = self.coeff.unsigned_abs();
        let mut j = self.shift / BITS;
        let mut shift = self.shift % BITS;
        let mask = (RADIX - 1) as u128;
        while mag != 0 {
            let limb = (((mag & mask) << shift) & mask) as i64;
            if limb != 0 {
                let m = if self.coeff > 0 { limb } else { -limb };
                for (d, &x) in dst[j..j + src.len()].iter_mut().zip(src) {
                    *d += x * m;
                }
            }
            mag >>= BITS - shift;
            shift = 0;
            j += 1;
        }
    }
}

// Bounds in radix digits of a normalized minor. Preserve the low
// exponent as an offset instead of multiplying through its zero prefix.
#[derive(Clone, Copy, Default)]
struct Span {
    lo: usize,
    hi: usize,
}

impl Span {
    const ONE: Self = Self { lo: 0, hi: 1 };

    fn product(self, t: Term) -> Self {
        if self.hi == 0 || t.coeff == 0 {
            return Self::default();
        }
        let size = 128 - t.coeff.unsigned_abs().leading_zeros() as usize;
        Self {
            lo: self.lo + t.shift / BITS,
            hi: self.hi + (t.shift + size).div_ceil(BITS),
        }
    }
    fn merge(self, r: Self) -> Self {
        if self.hi == 0 {
            r
        } else if r.hi == 0 {
            self
        } else {
            Self {
                lo: self.lo.min(r.lo),
                hi: self.hi.max(r.hi),
            }
        }
    }

    fn add(self, t: Term, src: &[i64], dst: &mut [i64]) {
        t.add(&src[self.lo..self.hi], &mut dst[self.lo..]);
    }
}

struct Sturm<'a, 'b> {
    a: MatRef<'a, f64>,
    scratch: [&'b mut [i64]; 3],
}

impl Sturm<'_, '_> {
    // Numbers of roots below x and exactly at x. Omit vanishing
    // intermediate minors. A zero coupling starts a new sequence.
    fn count(&mut self, x: Term) -> (usize, usize) {
        let [a, b, c] = &mut self.scratch;
        let (mut prev, mut cur, mut temp) = (&mut **a, &mut **b, &mut **c);
        cur[0] = 1;
        let (mut m, mut n) = (Span::default(), Span::ONE);
        let mut changes = 0;
        let mut equal = 0;
        let mut start = 0;
        let mut negative = false;
        for i in 0..self.a.nrows() {
            let diag = Term::parts(self.a[(i, i)], false);
            let link = if i == 0 {
                Term::default()
            } else {
                Term::neg_square(self.a[(i - 1, i)])
            };
            if i != 0 && link.coeff == 0 {
                equal += usize::from(n.hi == 0);
                negative = false;
                cur[0] = 1;
                n = Span::ONE;
                m = Span::default();
                start = i;
            }
            let minus = Term {
                coeff: -x.coeff,
                shift: x.shift,
            };
            let bounds = n
                .product(diag)
                .merge(n.product(minus))
                .merge(m.product(link));
            // Two extra digits cover the carry of up to eleven products.
            let len = (bounds.hi + 2).min(words(i + 1 - start));
            temp[bounds.lo..len].fill(0);
            n.add(diag, cur, temp);
            n.add(minus, cur, temp);
            m.add(link, prev, temp);
            let mut carry = 0;
            let mut used = 0;
            let mut low = bounds.lo;
            // Center the radix digits about zero. The largest nonzero
            // digit determines the sign, even after near cancellation.
            for (j, t) in temp[bounds.lo..len].iter_mut().enumerate() {
                let sum = *t + carry;
                carry = (sum + RADIX / 2) >> BITS;
                *t = sum - carry * RADIX;
                if *t != 0 {
                    used = j + 1 + bounds.lo;
                } else if used == 0 {
                    low += 1;
                }
            }
            debug_assert_eq!(carry, 0);
            if used != 0 {
                let sign = temp[used - 1] < 0;
                changes += usize::from(sign != negative);
                negative = sign;
            }
            (prev, cur, temp) = (cur, temp, prev);
            m = n;
            n = if used == 0 {
                Span::default()
            } else {
                Span { lo: low, hi: used }
            };
        }
        (changes, equal + usize::from(n.hi == 0))
    }

    fn rounded(&mut self, index: usize, negative: bool, estimate: f64) -> Result<f64> {
        rounded_root(index, negative, estimate, |bits| {
            let mut x = Term::parts(f64::from_bits(bits), true);
            if negative {
                x.coeff = -x.coeff;
            }
            Ok(self.count(x))
        })
    }
}

// The callback counts roots strictly below and exactly at the signed
// midpoint following each nonnegative bit pattern in magnitude.
pub(super) fn rounded_root(
    index: usize,
    negative: bool,
    estimate: f64,
    mut counts: impl FnMut(u64) -> Result<(usize, usize)>,
) -> Result<f64> {
    let mut above = |bits| -> Result<bool> {
        let (below, equal) = counts(bits)?;
        Ok(if (below..below + equal).contains(&index) {
            bits & 1 != 0
        } else if negative {
            below > index
        } else {
            below <= index
        })
    };
    let mut lo = 0;
    let mut hi = f64::INFINITY.to_bits();
    let seed = estimate.to_bits().min(hi);
    // Well-scaled estimates usually round to the target or a neighbor.
    // Keep the unrestricted search on the side where the root lies.
    if seed > 0 && !above(seed - 1)? {
        hi = seed - 1;
        if hi > 0 && above(hi - 1)? {
            lo = hi;
        } else if seed > 8 && above(seed - 9)? {
            lo = seed - 8;
        }
    } else if seed < hi && above(seed)? {
        lo = seed + 1;
        if lo < hi && !above(lo)? {
            hi = lo;
        } else if hi - seed > 8 && !above(seed + 8)? {
            hi = seed + 8;
        }
    } else {
        lo = seed;
        hi = seed;
    }
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        if above(mid)? {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    Ok(if negative {
        -f64::from_bits(lo)
    } else {
        f64::from_bits(lo)
    })
}

// A dispatch threshold near the absolute backward error of a sweep.
// Only exact signs decide the final rounding, never this heuristic.
fn cutoff(max_exp: i32) -> f64 {
    crate::scale_by_pow2_exp(1., max_exp - 38).max(f64::MIN_POSITIVE)
}

#[inline(never)]
#[cold]
fn correct(a: MatRef<'_, f64>, values: &mut [f64], max_exp: i32, buf: &mut [i64]) -> Result<()> {
    let n = values.len();
    let (first, rest) = buf.split_at_mut(words(n));
    let (second, third) = rest.split_at_mut(words(n));
    let mut sturm = Sturm {
        a,
        scratch: [first, second, third],
    };
    if max_exp >= 1022 {
        // Ties between MAX and 2^1024 round to infinity.
        let mut limit = Term::parts(f64::MAX, true);
        let (right, _) = sturm.count(limit);
        limit.coeff = -limit.coeff;
        let (left, hit) = sturm.count(limit);
        if right < n || left + hit != 0 {
            return Err(Error::NumericalInstability {
                detail: "a tridiagonal eigenvalue overflowed the finite range".to_owned(),
            });
        }
    }
    let cutoff = cutoff(max_exp);
    let (negative, zero) = sturm.count(Term::default());
    let mut half = Term::parts(0., true);
    let (right, hit) = sturm.count(half);
    half.coeff = -1;
    let (left, _) = sturm.count(half);
    if right + hit > left + zero {
        return Err(Error::NumericalInstability {
            detail: "a tridiagonal eigenvalue underflowed to zero".to_owned(),
        });
    }
    for (j, v) in values.iter_mut().enumerate() {
        if (negative..negative + zero).contains(&j) {
            *v = 0.;
        } else if v.abs() >= f64::MAX - crate::pow2_f64(986)
            || v.abs() <= cutoff
            || (*v < 0.) != (j < negative)
        {
            *v = sturm.rounded(j, j < negative, v.abs())?;
            if !v.is_finite() || *v == 0. {
                return Err(Error::NumericalInstability {
                    detail: "a tridiagonal eigenvalue is out of range".to_owned(),
                });
            }
        }
    }
    if !values.windows(2).all(|v| v[0] <= v[1]) {
        return Err(Error::NumericalInstability {
            detail: "inconsistent tridiagonal root order".to_owned(),
        });
    }
    Ok(())
}

// Up to the D&C threshold the warmed unblocked path has no work
// arena to lend. Keep a bounded stack, sized by order, only on this
// cold path. At larger orders the two n x n merge buffers already
// hold at least 3 * words(n) signed digits, even at n=128.
#[inline(never)]
#[cold]
fn small<const N: usize>(a: MatRef<'_, f64>, values: &mut [f64], max_exp: i32) -> Result<()> {
    correct(a, values, max_exp, &mut [0; N])
}

#[cold]
fn certify(
    a: MatRef<'_, f64>,
    values: &mut [f64],
    max_exp: i32,
    frame: WorkspaceFrame<'_>,
) -> Result<()> {
    match values.len() {
        ..=8 => small::<{ 3 * words(8) }>(a, values, max_exp),
        9..=24 => small::<{ 3 * words(24) }>(a, values, max_exp),
        25..=64 => small::<{ 3 * words(64) }>(a, values, max_exp),
        65..=127 => small::<{ 3 * words(127) }>(a, values, max_exp),
        n => correct(a, values, max_exp, frame.try_alloc::<i64>(3 * words(n))?.0),
    }
}

// Only an original tridiagonal supplies exact coefficients for the
// recurrence. Checking rounded Householder data could invent a lost mode.
fn needs_certificate(a: MatRef<'_, f64>, min_exp: i32, max_exp: i32) -> bool {
    let n = a.nrows();
    if n < 3 {
        return false;
    }
    // For rank r the product of all nonzero roots is an integral
    // multiple of 2^(r*(min_exp-52)), from the characteristic polynomial.
    // Every root has magnitude < 2^(max_exp+3) by the row sum bound.
    // Take r=n to get a conservative lower bound, also for singular T.
    let lower = i64::from(max_exp + 3) - (n as i64) * i64::from(max_exp - min_exp + 55);
    if max_exp < 1022 && lower > -1075 && max_exp - min_exp < 511 {
        return false;
    }
    let mut chain = false;
    for j in 0..n - 1 {
        if a[(j + 1, j)] != a[(j, j + 1)] {
            return false;
        }
        chain |= j > 0 && a[(j, j + 1)] != 0. && a[(j, j - 1)] != 0.;
        if (j + 2..n).any(|i| a[(i, j)] != 0. || a[(j, i)] != 0.) {
            return false;
        }
    }
    chain
}

pub(super) struct Scaling<'a> {
    original: Option<MatRef<'a, f64>>,
    min_exp: i32,
    max_exp: i32,
}

impl<'a> Scaling<'a> {
    pub(super) fn new(a: MatRef<'a, f64>, min_exp: i32, max_exp: i32) -> Self {
        let original = needs_certificate(a, min_exp, max_exp).then_some(a);
        Self {
            original,
            min_exp,
            max_exp,
        }
    }

    // A graded original tridiagonal needs the scale-aware QR sweeps
    // before resolving roots in its original units.
    pub(super) fn use_qr(&self) -> bool {
        self.original.is_some() && (self.max_exp >= 1022 || self.max_exp - self.min_exp >= 511)
    }

    pub(super) fn shift(&self) -> i32 {
        let shift = crate::centered_spectrum_shift(self.min_exp, self.max_exp);
        if self.original.is_some() {
            // Provide headroom for a rotation even when both endpoints of
            // binary64 occur. The original matrix retains every lost bit.
            shift.min(1018 - self.max_exp)
        } else {
            shift
        }
    }

    pub(super) fn restore_pairs(&self, d: &mut [f64], e: &mut [f64], taus: &[f64]) -> i32 {
        if self.original.is_some() {
            self.shift()
        } else {
            super::qr_iter::restore_pair_units(self.shift(), d, e, taus)
        }
    }

    // Return whether an additional rank witness is needed.
    pub(super) fn restore(
        self,
        values: &mut [f64],
        shift: i32,
        frame: WorkspaceFrame<'_>,
    ) -> Result<bool> {
        let mut lost = false;
        if shift != 0 {
            for v in &mut *values {
                let x = crate::scale_by_pow2_exp(*v, -shift);
                if !x.is_finite() && (self.original.is_none() || self.max_exp < 1022 || x.is_nan())
                {
                    return Err(Error::NumericalInstability {
                        detail: "symmetric eigenvalue overflowed finite f64 range".to_owned(),
                    });
                }
                lost |= *v != 0. && x == 0.;
                *v = if x == 0. { 0. } else { x };
            }
        }
        if let Some(a) = self.original
            && (self.max_exp >= 1022 || values.iter().any(|v| v.abs() <= cutoff(self.max_exp)))
        {
            certify(a, values, self.max_exp, frame)?;
            return Ok(false);
        }
        Ok(lost || super::qr_iter::needs_rank_witness(self.min_exp, self.max_exp, values))
    }
}

#[cfg(test)]
mod tests {
    use super::{Sturm, Term, words};
    use linearspan_core::Mat;

    #[test]
    fn sign_changes_skip_zero_minors_and_restart_at_exact_splits() {
        // Two copies of [[1, 1], [1, 1]] and a scalar zero.
        let a = Mat::from_fn(5, 5, |i, j| f64::from((i < 2 && j < 2) || (i > 2 && j > 2)));
        let mut buf = [[0; words(5)]; 3];
        let mut s = Sturm {
            a: a.as_ref(),
            scratch: buf.each_mut().map(|b| b.as_mut_slice()),
        };
        for (x, counts) in [
            (0., (0, 3)),
            (1., (3, 0)),
            (2., (3, 2)),
            (3., (5, 0)),
            (-1., (0, 0)),
        ] {
            assert_eq!(s.count(Term::parts(x, false)), counts);
        }
    }

    #[test]
    fn midpoint_bisection_uses_the_even_endpoint_for_either_sign() {
        for d in [1.0, 1.0_f64.next_up()] {
            let expected = if d == 1.0 { d } else { d.next_up() };
            for sign in [-1., 1.] {
                let a = Mat::from_fn(
                    2,
                    2,
                    |i, j| if i == j { sign * d } else { 0.5 * f64::EPSILON },
                );
                let mut buf = [[0; words(2)]; 3];
                let mut s = Sturm {
                    a: a.as_ref(),
                    scratch: buf.each_mut().map(|b| b.as_mut_slice()),
                };
                for seed in [0., d, f64::INFINITY] {
                    assert_eq!(
                        s.rounded(usize::from(sign > 0.), sign < 0., seed).unwrap(),
                        sign * expected
                    );
                }
            }
        }
    }
}
