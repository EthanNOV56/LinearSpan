//! Exact error-free scalar transformations, double-double arithmetic, and 2176-bit
//! fixed-point superaccumulation for finite IEEE-754 `f64` values.
//!
//! All routines in this module are 100% pure safe Rust with zero external dependencies.

use core::cmp::Ordering;

use crate::error::{Error, Result};

/// Number of 64-bit limbs per sign in [`ExactAccumulator`].
///
/// Every finite IEEE-754 `f64` is an exact integer multiple of $2^{-1074}$ with magnitude
/// strictly below $2^{2098}$ units. Summing up to $2^{64} - 1$ finite terms requires strictly
/// fewer than $2098 + 64 = 2162$ bits; 34 `u64` limbs provide 2176 bits per sign with zero
/// overflow risk across any representable slice length.
const ACC_WORDS: usize = 34;

/// Conservative condition-number ceiling for accepting the fast Neumaier pass directly.
const MAX_FAST_CONDITION: f64 = 1e6;

/// Knuth's error-free floating-point sum `(hi, lo)` satisfying `a + b = hi + lo` exactly in
/// real arithmetic whenever neither `hi` nor intermediate differences overflow or flush subnormals.
#[inline]
#[must_use]
pub fn two_sum(a: f64, b: f64) -> (f64, f64) {
    let hi = a + b;
    let t = hi - a;
    let lo = (a - (hi - t)) + (b - t);
    (hi, lo)
}

/// Error-free floating-point product `(hi, lo)` satisfying `a * b = hi + lo` exactly in real
/// arithmetic via fused multiply-add (`f64::mul_add`) whenever no overflow or subnormal underflow
/// occurs.
#[inline]
#[must_use]
pub fn two_prod(a: f64, b: f64) -> (f64, f64) {
    let hi = a * b;
    let lo = a.mul_add(b, -hi);
    (hi, lo)
}

/// Add two double-double scalars `(a_hi + a_lo) + (b_hi + b_lo)`, returning
/// `((res_hi, res_lo), step_err_bound)` where `step_err_bound` bounds any third-order tail
/// discarded beyond two `f64` limbs.
///
/// # Errors
///
/// Returns [`Error::NumericalInstability`] if any input or intermediate sum is non-finite or
/// overflows `f64::MAX`.
pub fn dd_add_with_err(a_hi: f64, a_lo: f64, b_hi: f64, b_lo: f64) -> Result<((f64, f64), f64)> {
    if !a_hi.is_finite() || !a_lo.is_finite() || !b_hi.is_finite() || !b_lo.is_finite() {
        return Err(Error::NumericalInstability {
            detail: "two-part scalar addition received a non-finite operand".to_owned(),
        });
    }
    let (mut s1, mut s2) = two_sum(a_hi, b_hi);
    if !s1.is_finite() {
        return Err(Error::NumericalInstability {
            detail: "two-part scalar addition overflowed to non-finite value".to_owned(),
        });
    }
    if !s2.is_finite() {
        // Rare boundary near ±f64::MAX where `hi - a` inside `two_sum` overflows by <= 1 ULP.
        // Scaling by an exact power of 2 (0.25) avoids internal overflow with zero mantissa loss.
        let (q1, q2) = two_sum(a_hi * 0.25, b_hi * 0.25);
        s1 = q1 * 4.0;
        s2 = q2 * 4.0;
        if !s1.is_finite() || !s2.is_finite() {
            return Err(Error::NumericalInstability {
                detail: "two-part scalar addition overflowed to non-finite value".to_owned(),
            });
        }
    }
    let (t1, t2) = two_sum(a_lo, b_lo);
    let (c, e1) = two_sum(s2, t1);
    let (hi, lo1) = two_sum(s1, c);
    let (e2, e3) = two_sum(e1, t2);
    let (lo_sum, e4) = two_sum(lo1, e2);
    let (res_hi, res_lo) = two_sum(hi, lo_sum);
    if !res_hi.is_finite() || !res_lo.is_finite() {
        return Err(Error::NumericalInstability {
            detail: "two-part scalar addition overflowed to non-finite value".to_owned(),
        });
    }
    let step_err = e3.abs() + e4.abs();
    if !step_err.is_finite() {
        return Err(Error::NumericalInstability {
            detail: "two-part scalar error bound overflowed".to_owned(),
        });
    }
    if res_hi == 0.0 {
        Ok(((0.0, 0.0), step_err))
    } else {
        Ok(((res_hi, res_lo), step_err))
    }
}

/// Accumulate `x` into `(sum, comp)` using Neumaier's improved Kahan–Babuška rule.
#[inline]
pub(crate) fn neumaier_add(sum: &mut f64, comp: &mut f64, x: f64) {
    let t = *sum + x;
    if sum.abs() >= x.abs() {
        *comp += (*sum - t) + x;
    } else {
        *comp += (x - t) + *sum;
    }
    *sum = t;
}

/// Return `true` when a fast Neumaier pass cannot certify full accuracy and must be
/// re-evaluated with [`ExactAccumulator`].
#[inline]
fn needs_exact_resum(total: f64, abs_sum: f64, count: usize) -> bool {
    if !total.is_finite() || !abs_sum.is_finite() {
        return true;
    }
    if abs_sum == 0.0 {
        return false;
    }
    let abs_total = total.abs();
    if abs_total == 0.0 {
        // Nonzero inputs summed to zero: always verify with the exact superaccumulator so
        // catastrophic cancellation never emits an unconfirmed zero.
        return true;
    }
    let gamma = (count as f64) * f64::EPSILON;
    if gamma >= 0.5 {
        return true;
    }
    // Trigger exact pass whenever condition number exceeds 1e6 OR Ogita–Rump–Oishi
    // second-order error bound is not negligible relative to `|total|`.
    abs_sum >= abs_total * MAX_FAST_CONDITION || (gamma * gamma) * abs_sum >= abs_total * 1e-15
}

/// Non-finite IEEE-754 sticky state for [`ExactAccumulator::add`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum NonFiniteState {
    PosInf,
    NegInf,
    Nan,
}

/// Exact 2176-bit fixed-point binary64 superaccumulator (34 `u64` limbs per sign).
///
/// Covers the entire finite IEEE-754 `f64` exponent range ($2^{-1074}$ through $2^{1023}$)
/// with zero intermediate rounding error and produces a single correctly rounded
/// round-to-nearest-even `f64` upon finalization.
#[derive(Debug, Clone)]
pub struct ExactAccumulator {
    pos: [u64; ACC_WORDS],
    neg: [u64; ACC_WORDS],
    non_finite: Option<NonFiniteState>,
}

impl Default for ExactAccumulator {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl ExactAccumulator {
    /// Creates a zero-initialized exact superaccumulator.
    #[inline]
    #[must_use]
    pub const fn new() -> Self {
        Self {
            pos: [0_u64; ACC_WORDS],
            neg: [0_u64; ACC_WORDS],
            non_finite: None,
        }
    }

    /// Resets the accumulator to exact zero while retaining its stack/struct storage.
    #[inline]
    pub fn reset(&mut self) {
        self.pos.fill(0);
        self.neg.fill(0);
        self.non_finite = None;
    }

    /// Returns `true` if a non-finite (`NaN` or `±Inf`) value has been added.
    #[inline]
    #[must_use]
    pub const fn has_non_finite(&self) -> bool {
        self.non_finite.is_some()
    }

    /// Add one `f64` value with zero rounding error on finite inputs.
    ///
    /// Non-finite inputs (`NaN`, `+Inf`, `-Inf`) are tracked using IEEE-754 sticky rules
    /// (`+Inf + (-Inf) -> NaN`, `NaN + _ -> NaN`) rather than corrupting integer limbs.
    /// Use [`Self::try_add`] to reject non-finite inputs immediately with a typed error.
    #[inline]
    pub fn add(&mut self, x: f64) {
        if !x.is_finite() {
            self.record_non_finite(x);
            return;
        }
        if x == 0.0 {
            return;
        }
        self.add_finite_nonzero(x);
    }

    /// Add one finite `f64` value, returning [`Error::NonFiniteInput`] without modifying `self`
    /// if `x` is `NaN` or infinite.
    ///
    /// # Errors
    ///
    /// Returns [`Error::NonFiniteInput`] if `!x.is_finite()`.
    #[inline]
    pub fn try_add(&mut self, x: f64) -> Result<()> {
        if !x.is_finite() {
            return Err(Error::NonFiniteInput {
                name: "x".to_owned(),
                index: 0,
            });
        }
        if x != 0.0 {
            self.add_finite_nonzero(x);
        }
        Ok(())
    }

    /// Validate that all entries in `values` are finite and accumulate them atomically.
    ///
    /// If any element is non-finite, `self` is left unmodified and [`Error::NonFiniteInput`]
    /// is returned with the earliest offending index.
    ///
    /// # Errors
    ///
    /// Returns [`Error::NonFiniteInput`] if any entry of `values` is `NaN` or infinite.
    pub fn add_slice(&mut self, values: &[f64]) -> Result<()> {
        for (index, &x) in values.iter().enumerate() {
            if !x.is_finite() {
                return Err(Error::NonFiniteInput {
                    name: "values".to_owned(),
                    index,
                });
            }
        }
        for &x in values {
            if x != 0.0 {
                self.add_finite_nonzero(x);
            }
        }
        Ok(())
    }

    #[cold]
    fn record_non_finite(&mut self, x: f64) {
        let next = if x.is_nan() {
            NonFiniteState::Nan
        } else if x.is_sign_positive() {
            match self.non_finite {
                Some(NonFiniteState::NegInf | NonFiniteState::Nan) => NonFiniteState::Nan,
                _ => NonFiniteState::PosInf,
            }
        } else {
            match self.non_finite {
                Some(NonFiniteState::PosInf | NonFiniteState::Nan) => NonFiniteState::Nan,
                _ => NonFiniteState::NegInf,
            }
        };
        self.non_finite = Some(next);
    }

    #[inline]
    fn add_finite_nonzero(&mut self, x: f64) {
        let bits = x.to_bits();
        let is_neg = (bits >> 63) != 0;
        let exp_bits = ((bits >> 52) & 0x7ff) as usize;
        let frac = bits & ((1_u64 << 52) - 1);

        let (sig, shift) = if exp_bits == 0 {
            // Subnormal: value = frac * 2^-1074.
            (frac, 0_usize)
        } else {
            // Normal: value = (2^52 + frac) * 2^(exp_bits - 1 - 1074).
            ((1_u64 << 52) | frac, exp_bits - 1)
        };

        let limbs = if is_neg { &mut self.neg } else { &mut self.pos };
        let w = shift / 64;
        let b = shift % 64;
        let lo = sig << b;
        let hi = if b == 0 { 0 } else { sig >> (64 - b) };

        let (sum0, c0) = limbs[w].overflowing_add(lo);
        limbs[w] = sum0;
        let mut carry = u64::from(c0);

        if hi != 0 || carry != 0 {
            let mut idx = w + 1;
            if idx < ACC_WORDS {
                let (s1, c1) = limbs[idx].overflowing_add(hi);
                let (s2, c2) = s1.overflowing_add(carry);
                limbs[idx] = s2;
                carry = u64::from(c1) + u64::from(c2);
                idx += 1;
                while carry != 0 && idx < ACC_WORDS {
                    let (s, c) = limbs[idx].overflowing_add(carry);
                    limbs[idx] = s;
                    carry = u64::from(c);
                    idx += 1;
                }
            }
        }
    }

    /// Return the single correctly rounded (IEEE-754 round-to-nearest-even) finite `f64` sum,
    /// or `None` if a non-finite input was added or the exact sum overflows `f64::MAX`.
    #[must_use]
    pub fn finalize_checked(&self) -> Option<f64> {
        let val = self.finalize();
        if val.is_finite() { Some(val) } else { None }
    }

    /// Return the single correctly rounded (IEEE-754 round-to-nearest-even) `f64` sum,
    /// returning `±Inf` on exact overflow beyond `f64::MAX` and preserving IEEE-754 non-finite
    /// results if `±Inf` or `NaN` was added via [`Self::add`].
    #[must_use]
    pub fn finalize(&self) -> f64 {
        if let Some(state) = self.non_finite {
            return match state {
                NonFiniteState::PosInf => f64::INFINITY,
                NonFiniteState::NegInf => f64::NEG_INFINITY,
                NonFiniteState::Nan => f64::NAN,
            };
        }

        let mut cmp = Ordering::Equal;
        for w in (0..ACC_WORDS).rev() {
            match self.pos[w].cmp(&self.neg[w]) {
                Ordering::Equal => {}
                ord => {
                    cmp = ord;
                    break;
                }
            }
        }
        let (larger, smaller, sign_bit) = match cmp {
            Ordering::Equal => return 0.0,
            Ordering::Greater => (&self.pos, &self.neg, 0_u64),
            Ordering::Less => (&self.neg, &self.pos, 1_u64 << 63),
        };

        let mut mag = [0_u64; ACC_WORDS];
        let mut borrow = 0_u64;
        for w in 0..ACC_WORDS {
            let (d1, b1) = larger[w].overflowing_sub(smaller[w]);
            let (d2, b2) = d1.overflowing_sub(borrow);
            mag[w] = d2;
            borrow = u64::from(b1) + u64::from(b2);
        }

        // Locate highest nonzero limb and most-significant bit index.
        let mut top = ACC_WORDS;
        for w in (0..ACC_WORDS).rev() {
            if mag[w] != 0 {
                top = w;
                break;
            }
        }
        if top == ACC_WORDS {
            return 0.0;
        }
        let msb = top * 64 + (63 - mag[top].leading_zeros() as usize);

        if msb < 52 {
            // Exact subnormal (all bits lie strictly below bit 52; zero rounding needed).
            return f64::from_bits(sign_bit | mag[0]);
        }

        let shift_right = msb - 52;
        if shift_right >= 2046 {
            // Guaranteed overflow: biased exponent >= 2047 even before rounding.
            return f64::from_bits(sign_bit | (2047_u64 << 52));
        }
        let mut exp_bits = (shift_right + 1) as u64;
        let mut sig53 = extract_bits_53(&mag, shift_right);

        let round_bit = shift_right >= 1 && get_bit(&mag, shift_right - 1);
        let sticky = shift_right >= 2 && has_any_bit_below(&mag, shift_right - 1);
        if round_bit && (sticky || (sig53 & 1) == 1) {
            sig53 += 1;
            if sig53 == (1_u64 << 53) {
                sig53 >>= 1;
                exp_bits += 1;
            }
        }

        if exp_bits >= 2047 {
            return f64::from_bits(sign_bit | (2047_u64 << 52));
        }
        let frac = sig53 & ((1_u64 << 52) - 1);
        f64::from_bits(sign_bit | (exp_bits << 52) | frac)
    }

    /// Return the single correctly rounded finite `f64` sum, or fail closed with
    /// [`Error::NumericalInstability`] if non-finite or overflowing `f64::MAX`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::NumericalInstability`] if the accumulated value is non-finite or
    /// overflows `f64::MAX`.
    pub fn try_finalize(&self) -> Result<f64> {
        self.finalize_checked()
            .ok_or_else(|| Error::NumericalInstability {
                detail: "exact superaccumulator finalized to a non-finite value".to_owned(),
            })
    }
}

#[inline]
fn extract_bits_53(mag: &[u64; ACC_WORDS], shift: usize) -> u64 {
    let w = shift / 64;
    let b = shift % 64;
    let raw = if b <= 11 {
        mag[w] >> b
    } else {
        (mag[w] >> b) | (mag[w + 1] << (64 - b))
    };
    raw & ((1_u64 << 53) - 1)
}

#[inline]
fn get_bit(mag: &[u64; ACC_WORDS], pos: usize) -> bool {
    ((mag[pos / 64] >> (pos % 64)) & 1) != 0
}

#[inline]
fn has_any_bit_below(mag: &[u64; ACC_WORDS], limit: usize) -> bool {
    let w = limit / 64;
    let b = limit % 64;
    if mag[..w].iter().any(|&limb| limb != 0) {
        return true;
    }
    b > 0 && (mag[w] & ((1_u64 << b) - 1)) != 0
}

/// Deterministically sum a finite `f64` slice using a fast Neumaier pass with automatic
/// fallback to the exact 2176-bit [`ExactAccumulator`] under catastrophic cancellation or
/// intermediate overflow.
///
/// # Errors
///
/// Returns [`Error::NonFiniteInput`] if any entry of `values` is `NaN` or infinite (at the
/// earliest offending index), or [`Error::NumericalInstability`] if the exact sum overflows
/// `f64::MAX`.
pub fn neumaier_sum(values: &[f64]) -> Result<f64> {
    let mut sum = 0.0_f64;
    let mut comp = 0.0_f64;
    let mut abs_sum = 0.0_f64;
    for (index, &x) in values.iter().enumerate() {
        if !x.is_finite() {
            return Err(Error::NonFiniteInput {
                name: "values".to_owned(),
                index,
            });
        }
        abs_sum += x.abs();
        neumaier_add(&mut sum, &mut comp, x);
    }
    let total = sum + comp;
    if !needs_exact_resum(total, abs_sum, values.len()) {
        return Ok(total);
    }

    let mut exact = ExactAccumulator::new();
    for &x in values {
        exact.add(x);
    }
    exact
        .finalize_checked()
        .ok_or_else(|| Error::NumericalInstability {
            detail: "compensated sum overflowed to a non-finite value".to_owned(),
        })
}

#[cfg(test)]
mod tests {
    use super::{ExactAccumulator, dd_add_with_err, neumaier_sum, two_prod, two_sum};
    use crate::Error;

    const fn pow2_f64(exp: i32) -> f64 {
        f64::from_bits(((1023 + exp) as u64) << 52)
    }

    #[test]
    fn two_sum_and_two_prod_are_exact() {
        let a = 1.0_f64;
        let b = pow2_f64(-53);
        let (hi, lo) = two_sum(a, b);
        assert_eq!(hi, 1.0);
        assert_eq!(lo, b);

        let c = 1.0 + pow2_f64(-27);
        let d = 1.0 + pow2_f64(-26);
        let (p_hi, p_lo) = two_prod(c, d);
        assert_eq!(p_hi, 1.0 + pow2_f64(-27) + pow2_f64(-26));
        assert_eq!(p_lo, pow2_f64(-53));
    }

    #[test]
    fn dd_add_with_err_handles_cancellation_and_max_boundary() {
        let big = pow2_f64(60);
        let ((hi, lo), err) = dd_add_with_err(big, 1.0, -big, 0.25).unwrap();
        assert_eq!(hi, 1.25);
        assert_eq!(lo, 0.0);
        assert_eq!(err, 0.0);

        // Exact IEEE-754 boundary where `hi = fl(a + b)` is finite (`(2^53 - 2) * 2^971`)
        // yet `t = fl(hi - a) = fl((2^53 - 0.5) * 2^971) = +Inf`, causing raw `two_sum` to emit
        // `lo = NaN`; `dd_add_with_err` must rescale by 0.25/4.0 and recover exact `(hi, -2^970)`.
        let a_boundary = -(pow2_f64(971) + pow2_f64(970));
        let (_, raw_lo) = two_sum(a_boundary, f64::MAX);
        assert!(raw_lo.is_nan());
        let ((b_hi, b_lo), b_err) = dd_add_with_err(a_boundary, 0.0, f64::MAX, 0.0).unwrap();
        assert_eq!(b_hi, f64::from_bits(f64::MAX.to_bits() - 1));
        assert_eq!(b_lo, -pow2_f64(970));
        assert_eq!(b_err, 0.0);

        let half_max = f64::MAX * 0.5;
        let ((sum_hi, sum_lo), _) = dd_add_with_err(half_max, 0.0, half_max, 0.0).unwrap();
        assert!(sum_hi.is_finite());
        assert!(sum_lo.is_finite());
        assert_eq!(sum_hi, f64::MAX);

        // Overflow and non-finite operands fail closed.
        assert!(matches!(
            dd_add_with_err(f64::MAX, 0.0, f64::MAX, 0.0),
            Err(Error::NumericalInstability { .. })
        ));
        assert!(matches!(
            dd_add_with_err(f64::NAN, 0.0, 1.0, 0.0),
            Err(Error::NumericalInstability { .. })
        ));
        assert!(matches!(
            dd_add_with_err(1.0, f64::INFINITY, 1.0, 0.0),
            Err(Error::NumericalInstability { .. })
        ));
    }

    #[test]
    fn exact_accumulator_covers_subnormals_cancellation_and_rne_ties() {
        let min_sub = f64::from_bits(1);

        // Empty and signed zeros.
        let mut acc = ExactAccumulator::new();
        assert_eq!(acc.finalize(), 0.0);
        assert_eq!(acc.finalize_checked(), Some(0.0));
        acc.add(-0.0);
        acc.add(0.0);
        assert_eq!(acc.finalize(), 0.0);

        // Exact subnormal arithmetic and subnormal -> normal boundary carry.
        acc.add(min_sub);
        acc.add(min_sub);
        assert_eq!(acc.finalize(), f64::from_bits(2));

        let max_sub = f64::from_bits((1_u64 << 52) - 1);
        acc.reset();
        acc.add(max_sub);
        acc.add(min_sub);
        assert_eq!(acc.finalize(), f64::MIN_POSITIVE);

        // Subnormal + huge - huge cancellation recovers exact min_sub.
        acc.reset();
        acc.add(f64::MAX);
        acc.add(min_sub);
        acc.add(-f64::MAX);
        assert_eq!(acc.finalize(), min_sub);

        // Exact RNE tie-to-even at 1.0 + 0.5 ULP (even LSB -> stays 1.0).
        let half_ulp_1 = pow2_f64(-53);
        acc.reset();
        acc.add(1.0);
        acc.add(half_ulp_1);
        assert_eq!(acc.finalize(), 1.0);

        // 1.0 + 0.5 ULP + min_sub (sticky bit set -> rounds up to next representable).
        acc.add(min_sub);
        assert_eq!(acc.finalize(), 1.0 + f64::EPSILON);

        // Exact RNE tie-to-even at (1.0 + eps) + 0.5 ULP (odd LSB -> rounds up to 1.0 + 2*eps).
        acc.reset();
        acc.add(1.0 + f64::EPSILON);
        acc.add(half_ulp_1);
        assert_eq!(acc.finalize(), 1.0 + 2.0 * f64::EPSILON);

        // Exact overflow boundary at f64::MAX + half_ulp_max (2^970): tie rounds to even = +Inf.
        let half_ulp_max = pow2_f64(970);
        acc.reset();
        acc.add(f64::MAX);
        acc.add(half_ulp_max);
        assert_eq!(acc.finalize(), f64::INFINITY);
        assert_eq!(acc.finalize_checked(), None);
        assert!(matches!(
            acc.try_finalize(),
            Err(Error::NumericalInstability { .. })
        ));

        // Just strictly below overflow cutoff: f64::MAX + 2^970 - min_sub -> f64::MAX!
        acc.add(-min_sub);
        assert_eq!(acc.finalize(), f64::MAX);
        assert_eq!(acc.finalize_checked(), Some(f64::MAX));

        // Negative overflow produces -Inf.
        acc.reset();
        acc.add(-f64::MAX);
        acc.add(-f64::MAX);
        assert_eq!(acc.finalize(), f64::NEG_INFINITY);
        assert_eq!(acc.finalize_checked(), None);

        // Non-finite IEEE tracking via `add` and fail-closed rejection via `try_add`/`add_slice`.
        acc.reset();
        assert!(matches!(
            acc.try_add(f64::NAN),
            Err(Error::NonFiniteInput { index: 0, .. })
        ));
        assert!(!acc.has_non_finite());
        assert!(matches!(
            acc.add_slice(&[1.0, f64::NEG_INFINITY, 3.0]),
            Err(Error::NonFiniteInput { index: 1, .. })
        ));
        // Failed `add_slice` left accumulator unmodified.
        assert_eq!(acc.finalize(), 0.0);

        acc.add(f64::INFINITY);
        assert_eq!(acc.finalize(), f64::INFINITY);
        assert_eq!(acc.finalize_checked(), None);
        acc.add(f64::NEG_INFINITY);
        assert!(acc.finalize().is_nan());
    }

    #[test]
    fn neumaier_sum_handles_edge_cases_cancellation_and_overflow() {
        assert_eq!(neumaier_sum(&[]).unwrap(), 0.0);
        assert_eq!(neumaier_sum(&[-0.0, 0.0]).unwrap(), 0.0);

        let min_sub = f64::from_bits(1);
        assert_eq!(
            neumaier_sum(&[min_sub, min_sub]).unwrap(),
            f64::from_bits(2)
        );

        // Catastrophic cancellation: [2^60, 1.0, -2^60] -> exact 1.0.
        let big = pow2_f64(60);
        assert_eq!(neumaier_sum(&[big, 1.0, -big]).unwrap(), 1.0);
        assert_eq!(neumaier_sum(&[1e308, min_sub, -1e308]).unwrap(), min_sub);

        // Intermediate overflow with finite exact result.
        assert_eq!(
            neumaier_sum(&[f64::MAX, f64::MAX, -f64::MAX]).unwrap(),
            f64::MAX
        );

        // True overflow returns NumericalInstability.
        assert!(matches!(
            neumaier_sum(&[f64::MAX, f64::MAX]),
            Err(Error::NumericalInstability { .. })
        ));

        // Non-finite inputs return NonFiniteInput at earliest index.
        assert!(matches!(
            neumaier_sum(&[1.0, f64::NAN, f64::INFINITY]),
            Err(Error::NonFiniteInput { index: 1, .. })
        ));
        assert!(matches!(
            neumaier_sum(&[1.0, 2.0, f64::NEG_INFINITY]),
            Err(Error::NonFiniteInput { index: 2, .. })
        ));
    }
}
