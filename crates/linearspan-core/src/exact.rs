//! Error-free scalar transformations, double-double arithmetic and exact
//! fixed-point sums of binary64 values and products of two to four factors.
//!
//! All routines in this module are 100% pure safe Rust with zero external dependencies.

use core::cmp::Ordering;

use crate::error::{Error, Result};

/// Number of 64-bit limbs per sign in [`ExactAccumulator`].
///
/// Every finite IEEE-754 `f64` is an exact integer multiple of $2^{-1074}$ with magnitude
/// strictly below $2^{2098}$ units. Accumulating weighted terms with total `u64` weight
/// $W = \sum_i w_i < 2^{128}$ requires strictly fewer than $2098 + 128 = 2226$ bits; 35 `u64`
/// limbs provide 2240 bits per sign (14 bits of headroom) with zero overflow risk.
const ACC_WORDS: usize = 35;

/// Compile-time hardware FMA availability (`fma` on x86/x86_64 or baseline FP `fmadd` via `neon`
/// on `aarch64`).
const HAS_COMPILE_TIME_HW_FMA: bool = cfg!(any(
    target_feature = "fma",
    all(target_arch = "aarch64", target_feature = "neon"),
));

/// Conservative condition-number ceiling for accepting the fast Neumaier pass directly.
const MAX_FAST_CONDITION: f64 = 1e6;

/// Knuth's error-free floating-point sum `(hi, lo)` satisfying `a + b = hi + lo` exactly in
/// real arithmetic whenever neither `hi` nor intermediate differences overflow or flush subnormals.
#[inline(always)]
#[must_use]
pub fn two_sum(a: f64, b: f64) -> (f64, f64) {
    let hi = a + b;
    let t = hi - a;
    let lo = (a - (hi - t)) + (b - t);
    (hi, lo)
}

/// Dekker's fast error-free floating-point sum `(hi, lo)` satisfying `a + b = hi + lo` exactly
/// in real arithmetic whenever `|a| >= |b|` (or `a == 0.0`) and `hi` does not overflow.
///
/// # Preconditions
///
/// Callers must guarantee `|a| >= |b|` (or `a == 0.0`). Violating this precondition never panics
/// or causes undefined behavior, but `lo` loses the exact rounding error of `a + b`; use
/// [`two_sum`] whenever the relative magnitudes of `a` and `b` are unknown.
#[inline(always)]
#[must_use]
pub fn quick_two_sum(a: f64, b: f64) -> (f64, f64) {
    let hi = a + b;
    let lo = b - (hi - a);
    (hi, lo)
}

/// Error-free floating-point product `(hi, lo)` computed directly via [`f64::mul_add`].
///
/// Marked `#[inline(always)]` so callers inside FMA-enabled dispatch regions (such as
/// `linearspan_blas::with_fma`) inline this primitive across crate boundaries into hardware
/// `vfmadd`/`vfmsub` instructions without falling back to software `libm::fma`. Outside
/// FMA-enabled targets, prefer [`two_prod`] to avoid software `fma` call overhead.
#[inline(always)]
#[must_use]
pub fn two_prod_fma(a: f64, b: f64) -> (f64, f64) {
    let hi = a * b;
    (hi, a.mul_add(b, -hi))
}

/// Error-free floating-point square `(hi, lo)` computed directly via [`f64::mul_add`].
///
/// Marked `#[inline(always)]` so callers inside FMA-enabled dispatch regions (such as
/// `linearspan_blas::with_fma`) or hardware-FMA target builds inline this primitive across
/// crate boundaries into hardware `vfmadd`/`vfmsub` instructions without falling back to
/// software `libm::fma`.
///
/// Exact (`a * a = hi + lo` in real arithmetic) for finite `a` in non-overflowing,
/// non-underflowing range. Outside FMA-enabled targets, prefer [`two_sqr`] to avoid software
/// `fma` call overhead.
#[inline(always)]
#[must_use]
pub fn two_sqr_fma(a: f64) -> (f64, f64) {
    let p = a * a;
    let e = a.mul_add(a, -p);
    (p, e)
}

#[inline(always)]
fn dekker_split(x: f64) -> (f64, f64) {
    const SPLIT: f64 = 134_217_729.0; // 2^27 + 1
    let c = SPLIT * x;
    let hi = c - (c - x);
    let lo = x - hi;
    (hi, lo)
}

#[inline(always)]
fn dekker_two_prod_in_range(a: f64, b: f64) -> (f64, f64) {
    let hi = a * b;
    let (a_hi, a_lo) = dekker_split(a);
    let (b_hi, b_lo) = dekker_split(b);
    let err1 = hi - a_hi * b_hi;
    let err2 = err1 - a_lo * b_hi;
    let err3 = err2 - a_hi * b_lo;
    // Canonicalize exact-zero residual `(-0.0) - (+0.0)` to `+0.0`, matching IEEE-754 RNE
    // `a.mul_add(b, -hi)` where any exact cancellation yields `+0.0`.
    let lo = (a_lo * b_lo - err3) + 0.0;
    (hi, lo)
}

#[inline]
fn normalize_finite_nonzero(mut x: f64) -> (f64, i32) {
    let mut bits = x.to_bits();
    let mut bias_adj = 0_i32;
    if ((bits >> 52) & 0x7ff) == 0 {
        const POW2_54: f64 = f64::from_bits((1023_u64 + 54) << 52);
        x *= POW2_54;
        bits = x.to_bits();
        bias_adj = -54;
    }
    let exp = (((bits >> 52) & 0x7ff) as i32) - 1023 + bias_adj;
    let sign_and_frac = bits & ((1_u64 << 63) | ((1_u64 << 52) - 1));
    let norm = f64::from_bits(sign_and_frac | (1023_u64 << 52));
    (norm, exp)
}

#[cold]
#[inline(never)]
fn two_prod_extreme_cold(a: f64, b: f64) -> (f64, f64) {
    let hi = a * b;
    if !a.is_finite() || !b.is_finite() {
        return (hi, f64::NAN);
    }
    if !hi.is_finite() {
        return (hi, -hi);
    }
    if a == 0.0 || b == 0.0 {
        return (hi, 0.0);
    }
    let (tilde_a, ea) = normalize_finite_nonzero(a);
    let (tilde_b, eb) = normalize_finite_nonzero(b);
    let s = ea + eb;
    let (p_hi, p_lo) = dekker_two_prod_in_range(tilde_a, tilde_b);
    if s >= -1022 {
        let lo = if p_lo == 0.0 {
            0.0
        } else {
            crate::norm::scale_by_pow2_exp(p_lo, s)
        };
        return (hi, lo);
    }
    if hi == 0.0 {
        return (hi, 0.0_f64.copysign(p_hi));
    }
    let rem = (p_hi - crate::norm::scale_by_pow2_exp(hi, -s)) + p_lo;
    let lo = if rem == 0.0 {
        0.0
    } else {
        0.0_f64.copysign(rem)
    };
    (hi, lo)
}

/// Error-free floating-point product `(hi, lo)` satisfying `a * b = hi + lo` exactly in real
/// arithmetic whenever no overflow or subnormal underflow occurs.
///
/// Uses hardware FMA when compiled with FMA support (`fma` on x86/x86_64 or `neon` on `aarch64`),
/// and a Veltkamp–Dekker fast path with exact power-of-two rescaling on portable non-FMA builds,
/// guaranteeing `0`-ULP bitwise parity with hardware [`two_prod_fma`] across all finite,
/// subnormal, and non-finite `f64` inputs without invoking software `libm::fma`.
#[inline(always)]
#[must_use]
pub fn two_prod(a: f64, b: f64) -> (f64, f64) {
    if HAS_COMPILE_TIME_HW_FMA {
        two_prod_fma(a, b)
    } else {
        let ea = ((a.to_bits() >> 52) & 0x7ff) as u32;
        let eb = ((b.to_bits() >> 52) & 0x7ff) as u32;
        if ea.wrapping_sub(28) <= 1990
            && eb.wrapping_sub(28) <= 1990
            && (ea + eb).wrapping_sub(1078) <= 1989
        {
            dekker_two_prod_in_range(a, b)
        } else if (a == 0.0 && eb < 0x7ff) || (b == 0.0 && ea < 0x7ff) {
            (a * b, 0.0)
        } else {
            two_prod_extreme_cold(a, b)
        }
    }
}

/// Branchless error-free floating-point product `(hi, lo)` for ordinary-range finite inputs.
///
/// Uses hardware FMA ([`two_prod_fma`]) when compiled with FMA support (`fma` on x86/x86_64
/// or `neon` on `aarch64`), and invokes the Veltkamp–Dekker fast path directly with zero
/// exponent-extraction branches on portable non-FMA builds.
///
/// Guarantees `0`-ULP bitwise parity (including signed-zero parity on exact cancellation and
/// `±0.0` operands) with [`two_prod`] and [`two_prod_fma`] whenever the preconditions hold.
///
/// # Preconditions
///
/// Callers must guarantee both operands are finite and satisfy
/// `|a|, |b| in [2^-480, 2^480] U {0}` and `|a * b| in [2^-960, 2^960] U {0}` so that neither
/// the Veltkamp split (`(2^27 + 1) * x`) nor the product `a * b` overflows or underflows into
/// subnormal rounding. Violating these preconditions never panics or causes undefined
/// behavior, but may lose accuracy or return non-finite residuals on non-FMA builds; use
/// [`two_prod`] for arbitrary-range or untrusted inputs.
#[inline(always)]
#[must_use]
pub fn two_prod_in_range(a: f64, b: f64) -> (f64, f64) {
    if HAS_COMPILE_TIME_HW_FMA {
        two_prod_fma(a, b)
    } else {
        dekker_two_prod_in_range(a, b)
    }
}

/// Error-free floating-point square `(hi, lo)` satisfying `a * a = hi + lo` exactly in real
/// arithmetic whenever no overflow or subnormal underflow occurs.
///
/// Uses hardware FMA ([`two_sqr_fma`]) when compiled with FMA support (`fma` on x86/x86_64 or
/// `neon` on `aarch64`), and a 10-operation single-split Veltkamp–Dekker fast path with exact
/// power-of-two rescaling on portable non-FMA builds, guaranteeing `0`-ULP bitwise parity with
/// [`two_sqr_fma`] across all `f64` inputs without invoking software `libm::fma`.
#[inline(always)]
#[must_use]
pub fn two_sqr(a: f64) -> (f64, f64) {
    if HAS_COMPILE_TIME_HW_FMA {
        two_sqr_fma(a)
    } else {
        let ea = ((a.to_bits() >> 52) & 0x7ff) as u32;
        if ea.wrapping_sub(539) <= 994 {
            let hi = a * a;
            let (a_hi, a_lo) = dekker_split(a);
            let err1 = hi - a_hi * a_hi;
            let err2 = err1 - (a_hi + a_hi) * a_lo;
            let lo = (a_lo * a_lo - err2) + 0.0;
            (hi, lo)
        } else if a == 0.0 {
            (0.0, 0.0)
        } else {
            two_prod_extreme_cold(a, a)
        }
    }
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

/// Exact 2240-bit fixed-point binary64 superaccumulator (35 `u64` limbs per sign).
///
/// Covers the entire finite IEEE-754 `f64` exponent range ($2^{-1074}$ through $2^{1023}$)
/// with zero intermediate rounding error across arbitrary weighted sums with total `u64` weight
/// below $2^{128}$, and produces a single correctly rounded round-to-nearest-even `f64` upon
/// finalization or exact integer division.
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
    /// is returned with the earliest offending index. For fail-closed atomicity, slices longer
    /// than 32 elements clone `self` onto an $O(1)$ stack staging copy and commit on success;
    /// use [`Self::add_slice_sticky`] for zero-clone single-pass IEEE-754 sticky accumulation
    /// when fail-closed rollback is not required.
    ///
    /// # Errors
    ///
    /// Returns [`Error::NonFiniteInput`] if any entry of `values` is `NaN` or infinite.
    pub fn add_slice(&mut self, values: &[f64]) -> Result<()> {
        if values.len() <= 32 {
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
            return Ok(());
        }
        let mut staging = self.clone();
        for (index, &x) in values.iter().enumerate() {
            if !x.is_finite() {
                return Err(Error::NonFiniteInput {
                    name: "values".to_owned(),
                    index,
                });
            }
            if x != 0.0 {
                staging.add_finite_nonzero(x);
            }
        }
        *self = staging;
        Ok(())
    }

    /// Accumulate all entries in `values` in a single pass using IEEE-754 sticky non-finite
    /// rules (equivalent to calling [`Self::add`] on every element, while short-circuiting as
    /// soon as `NaN` is reached and skipping integer limb updates once `±Inf` is reached).
    pub fn add_slice_sticky(&mut self, values: &[f64]) {
        if self.non_finite == Some(NonFiniteState::Nan) {
            return;
        }
        let tail = if self.non_finite.is_none() {
            let mut non_finite_at = None;
            for (index, &x) in values.iter().enumerate() {
                if !x.is_finite() {
                    self.record_non_finite(x);
                    non_finite_at = Some(index);
                    break;
                }
                if x != 0.0 {
                    self.add_finite_nonzero(x);
                }
            }
            match non_finite_at {
                Some(k) => &values[k + 1..],
                None => return,
            }
        } else {
            values
        };
        if self.non_finite == Some(NonFiniteState::Nan) {
            return;
        }
        for &y in tail {
            if !y.is_finite() {
                self.record_non_finite(y);
                if self.non_finite == Some(NonFiniteState::Nan) {
                    return;
                }
            }
        }
    }

    /// Add `weight` exact copies of finite `x`, returning [`Error::NonFiniteInput`] without
    /// modifying `self` if `x` is `NaN` or infinite (including when `weight == 0`).
    ///
    /// # Errors
    ///
    /// Returns [`Error::NonFiniteInput`] if `!x.is_finite()`.
    #[inline]
    pub fn try_add_weighted_u64(&mut self, x: f64, weight: u64) -> Result<()> {
        if !x.is_finite() {
            return Err(Error::NonFiniteInput {
                name: "x".to_owned(),
                index: 0,
            });
        }
        if weight == 0 || x == 0.0 {
            return Ok(());
        }
        self.add_finite_weighted_nonzero(x, weight);
        Ok(())
    }

    /// Add `weight` exact copies of `x` with zero rounding error on finite inputs.
    ///
    /// Obeys IEEE-754 sticky non-finite semantics: for `weight >= 1` this matches calling
    /// [`Self::add`] `weight` times, while for `weight == 0` a non-finite `x` records `NaN`
    /// (`0 * (±Inf | NaN) = NaN`). Use [`Self::try_add_weighted_u64`] to fail closed instead.
    #[inline]
    pub fn add_weighted_u64(&mut self, x: f64, weight: u64) {
        if !x.is_finite() {
            self.record_non_finite(if weight == 0 { f64::NAN } else { x });
            return;
        }
        if weight == 0 || x == 0.0 || self.non_finite.is_some() {
            return;
        }
        self.add_finite_weighted_nonzero(x, weight);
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
        let (sig, shift) = integer_parts(bits);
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

    #[inline]
    fn add_finite_weighted_nonzero(&mut self, x: f64, weight: u64) {
        let bits = x.to_bits();
        let is_neg = (bits >> 63) != 0;
        let (sig, shift) = integer_parts(bits);
        let prod = u128::from(sig) * u128::from(weight);
        let w = shift / 64;
        let b = shift % 64;
        let (d0, d1, d2) = if b == 0 {
            (prod as u64, (prod >> 64) as u64, 0_u64)
        } else {
            (
                (prod as u64) << b,
                (prod >> (64 - b)) as u64,
                (prod >> (128 - b)) as u64,
            )
        };

        let limbs = if is_neg { &mut self.neg } else { &mut self.pos };
        let (s0, c0) = limbs[w].overflowing_add(d0);
        limbs[w] = s0;
        let mut carry = u64::from(c0);

        let (s1a, c1a) = limbs[w + 1].overflowing_add(d1);
        let (s1b, c1b) = s1a.overflowing_add(carry);
        limbs[w + 1] = s1b;
        carry = u64::from(c1a) + u64::from(c1b);

        let (s2a, c2a) = limbs[w + 2].overflowing_add(d2);
        let (s2b, c2b) = s2a.overflowing_add(carry);
        limbs[w + 2] = s2b;
        carry = u64::from(c2a) + u64::from(c2b);

        let mut idx = w + 3;
        while carry != 0 && idx < ACC_WORDS {
            let (s, c) = limbs[idx].overflowing_add(carry);
            limbs[idx] = s;
            carry = u64::from(c);
            idx += 1;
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

        difference(&self.pos, &self.neg).map_or(0.0, |(mag, sign, msb)| {
            round_binary64(&mag, sign, msb, -1074)
        })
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

    /// Return the single correctly rounded (IEEE-754 round-to-nearest-even) `f64` quotient
    /// `sum / divisor` directly from the exact fixed-point limbs without intermediate rounding.
    ///
    /// Never panics: follows IEEE-754 rules for `divisor == 0` (`0 / 0 -> NaN`,
    /// `±nonzero / 0 -> ±Inf`), preserves sticky non-finite states, rounds overflow to `±Inf`,
    /// and rounds gradual underflow to signed `±0.0`. Use [`Self::try_finalize_div_u128`] for
    /// fail-closed error reporting.
    #[must_use]
    pub fn finalize_div_u128(&self, divisor: u128) -> f64 {
        if let Some(state) = self.non_finite {
            return match state {
                NonFiniteState::PosInf => f64::INFINITY,
                NonFiniteState::NegInf => f64::NEG_INFINITY,
                NonFiniteState::Nan => f64::NAN,
            };
        }
        let Some((mag, sign, msb)) = difference(&self.pos, &self.neg) else {
            return if divisor == 0 { f64::NAN } else { 0.0 };
        };
        if divisor == 0 {
            return f64::from_bits(sign | f64::INFINITY.to_bits());
        }

        let d_lz = divisor.leading_zeros();
        let d_msb = (127 - d_lz) as usize;
        let d_norm = divisor << d_lz;
        let m_top128 = if msb <= 127 {
            ((u128::from(mag[1]) << 64) | u128::from(mag[0])) << (127 - msb)
        } else {
            extract_bits_128(&mag, msb - 127)
        };
        let k = (msb as i32 - d_msb as i32) - i32::from(m_top128 < d_norm);
        let e = k - 1074;
        if e > 1023 {
            return f64::from_bits(sign | f64::INFINITY.to_bits());
        }
        if e < -1075 {
            return f64::from_bits(sign);
        }

        let s_q = (k - 52).max(0) as usize;
        let (n_hi, n_lo, dropped_sticky) = if s_q == 0 {
            let m_lo = u128::from(mag[0]) | (u128::from(mag[1]) << 64);
            let m_hi = mag[2];
            ((m_hi << 1) | ((m_lo >> 127) as u64), m_lo << 1, false)
        } else {
            let (hi, lo) = extract_bits_192(&mag, s_q - 1);
            (hi, lo, s_q >= 2 && has_any_bit_below(&mag, s_q - 1))
        };

        let (q2, r) = if n_hi == 0 {
            ((n_lo / divisor) as u64, n_lo % divisor)
        } else {
            let s = d_lz;
            let (n2, n10) = if s == 0 {
                (n_hi, n_lo)
            } else {
                ((n_hi << s) | ((n_lo >> (128 - s)) as u64), n_lo << s)
            };
            let d_hi = d_norm >> 64;
            let u_hi = (u128::from(n2) << 64) | (n10 >> 64);
            let q_hat = (u_hi / d_hi) as u64;
            let (p2, p10) = mul_u64_u128(q_hat, d_norm);
            if (p2, p10) > (n2, n10) {
                (q_hat - 1, n10.wrapping_sub(p10).wrapping_add(d_norm) >> s)
            } else {
                (q_hat, n10.wrapping_sub(p10) >> s)
            }
        };

        let q = q2 >> 1;
        let halfway = (q2 & 1) != 0;
        let sticky = (r != 0) || dropped_sticky;
        let sig = q + u64::from(halfway && (sticky || (q & 1) != 0));
        let exp = (e + 1022).max(0) as u64;
        f64::from_bits(sign | ((exp << 52) + sig))
    }

    /// Return the single correctly rounded finite `f64` quotient `sum / divisor`, failing
    /// closed on zero divisor, sticky non-finite state, or overflow beyond `f64::MAX`.
    ///
    /// See [`Self::finalize_div_u128`] for the non-erroring IEEE-754 variant (`0 / 0 -> NaN`,
    /// `±nonzero / 0 -> ±Inf`). Callers that require `divisor == 0 -> NaN` unconditionally
    /// (even after nonzero accumulation) should guard `divisor == 0` up front before calling
    /// [`Self::finalize_div_u128`].
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidInput`] if `divisor == 0`, [`Error::NonFiniteInput`] if a
    /// non-finite value was previously accumulated, or [`Error::NumericalInstability`] if the
    /// rounded quotient overflows `f64::MAX`.
    pub fn try_finalize_div_u128(&self, divisor: u128) -> Result<f64> {
        if divisor == 0 {
            return Err(Error::InvalidInput {
                detail: "exact superaccumulator divisor must be nonzero".to_owned(),
            });
        }
        if self.non_finite.is_some() {
            return Err(Error::NonFiniteInput {
                name: "accumulator".to_owned(),
                index: 0,
            });
        }
        let q = self.finalize_div_u128(divisor);
        if q.is_finite() {
            Ok(q)
        } else {
            Err(Error::NumericalInstability {
                detail: "exact superaccumulator quotient overflowed binary64".to_owned(),
            })
        }
    }
}

// |x| = significand * 2^(shift-1074) for a finite binary64 value.
#[inline]
pub(crate) fn integer_parts(bits: u64) -> (u64, usize) {
    let exponent = ((bits >> 52) & 0x7ff) as usize;
    let fraction = bits & ((1_u64 << 52) - 1);
    (
        fraction | (u64::from(exponent != 0) << 52),
        exponent.saturating_sub(1),
    )
}

fn difference<const N: usize>(pos: &[u64; N], neg: &[u64; N]) -> Option<([u64; N], u64, usize)> {
    let (large, small, sign) = match pos.iter().rev().cmp(neg.iter().rev()) {
        Ordering::Equal => return None,
        Ordering::Greater => (pos, neg, 0),
        Ordering::Less => (neg, pos, 1_u64 << 63),
    };
    let mut mag = [0; N];
    let mut borrow = 0_u64;
    let mut msb = 0;
    for i in 0..N {
        let (d, b1) = large[i].overflowing_sub(small[i]);
        let (v, b2) = d.overflowing_sub(borrow);
        mag[i] = v;
        borrow = u64::from(b1 || b2);
        if v != 0 {
            msb = 64 * i + 63 - v.leading_zeros() as usize;
        }
    }
    Some((mag, sign, msb))
}

#[inline]
fn rounded_significand(mag: &[u64], shift: usize) -> u64 {
    let sig = extract_bits_53(mag, shift);
    let halfway = shift > 0 && get_bit(mag, shift - 1);
    let sticky = shift > 1 && has_any_bit_below(mag, shift - 1);
    sig + u64::from(halfway && (sticky || sig & 1 == 1))
}

// One rounding, including at a half-subnormal and at the overflow edge.
// The implicit leading bit in sig contributes one unit to the biased
// exponent. A carry at bit 53 advances that same exponent automatically.
fn round_binary64(mag: &[u64], sign: u64, msb: usize, unit: i32) -> f64 {
    let exponent = msb as i32 + unit;
    if exponent > 1023 {
        return f64::from_bits(sign | f64::INFINITY.to_bits());
    }
    let shift = msb.saturating_sub(52).max((-1074 - unit) as usize);
    let sig = rounded_significand(mag, shift);
    let exp = (exponent + 1022).max(0) as u64;
    f64::from_bits(sign | ((exp << 52) + sig))
}

// A finite triple is an integer multiple of 2^-3222, with magnitude
// strictly below 2^3072. Even 2^64 terms fit in 6358 bits per sign.
const PRODUCT_WORDS: usize = 100;
const PRODUCT_UNIT: i32 = -3 * 1074;

// A fourth factor needs another 2098 bits. Four significands need
// at most 212 bits and 4 * 2098 + 64 = 8456 bits suffice for either sign.
const QUARTIC_WORDS: usize = 133;

type ProductMagnitude<const N: usize> = ([u64; N], u64, usize);

fn product_magnitude<const F: usize, const N: usize>(
    terms: impl IntoIterator<Item = [f64; F]>,
) -> Result<Option<ProductMagnitude<N>>> {
    shifted_magnitude::<F, N, 0>(terms.into_iter().map(|v| (v, 0)))
}

fn shifted_magnitude<const F: usize, const N: usize, const LIMIT: i32>(
    terms: impl IntoIterator<Item = ([f64; F], i32)>,
) -> Result<Option<ProductMagnitude<N>>> {
    // In units of 2^(-1074 F - LIMIT), either sign needs at most
    // F * 2098 + 2 * LIMIT + 64 bits, including all carries.
    const { assert!(N * 64 >= F * 2098 + 2 * LIMIT as usize + 64) };
    let mut pos = [0_u64; N];
    let mut neg = [0_u64; N];
    for (index, (factors, shift)) in terms.into_iter().enumerate() {
        if !factors.iter().all(|x| x.is_finite()) {
            return Err(Error::NonFiniteInput {
                name: match F {
                    2 => "square",
                    3 => "triple product",
                    _ => "quadruple product",
                }
                .to_owned(),
                index,
            });
        }
        if !(-LIMIT..=LIMIT).contains(&shift) {
            return Err(Error::InvalidInput {
                detail: format!("product {index} binary shift {shift} exceeds ±{LIMIT}"),
            });
        }
        if factors.contains(&0.0) {
            continue;
        }
        let (first, mut offset) = integer_parts(factors[0].to_bits());
        offset += (shift + LIMIT) as usize;
        let mut sign = factors[0].to_bits();
        let mut words = [0u64; F];
        words[0] = first;
        for (k, x) in factors.iter().enumerate().skip(1) {
            let (mant, shift) = integer_parts(x.to_bits());
            offset += shift;
            sign ^= x.to_bits();
            // Each step multiplies a limb by a 53-bit integer and adds
            // a carry of at most 53 bits. The sum fits in u128.
            let mut carry = 0;
            for word in &mut words[..k] {
                let v = u128::from(*word) * u128::from(mant) + carry;
                *word = v as u64;
                carry = v >> 64;
            }
            words[k] = carry as u64;
        }
        let limbs = if sign >> 63 != 0 { &mut neg } else { &mut pos };
        let mut dst = offset / 64;
        let mut carry = 0_u128;
        for word in words {
            let sum = (u128::from(word) << (offset % 64)) + u128::from(limbs[dst]) + carry;
            limbs[dst] = sum as u64;
            carry = sum >> 64;
            dst += 1;
        }
        while carry != 0 {
            let sum = u128::from(limbs[dst]) + carry;
            limbs[dst] = sum as u64;
            carry = sum >> 64;
            dst += 1;
        }
    }
    Ok(difference(&pos, &neg))
}

// In units of U², where U is the spacing of the peak, sum the
// integer parts of at most 2^20 squared magnitudes. Each is below 2^106.
#[inline]
fn square_block(values: impl Iterator<Item = f64>, high: usize, common: bool) -> u128 {
    let mut s = 0_u128;
    if common {
        let base = (high as u64) << 52;
        for x in values {
            let m = u128::from(x.abs().to_bits() - base);
            s += m * m;
        }
    } else {
        for x in values {
            let (mantissa, e) = integer_parts(x.to_bits());
            let m = u128::from(mantissa);
            // Shifts of 106 or more discard the entire product.
            s += (m * m) >> (2 * (high - e)).min(127);
        }
    }
    s
}

const SQUARE_BLOCK: usize = 1 << 20;

#[inline(never)]
fn merge_square_blocks(
    mut values: impl Iterator<Item = f64>,
    n: usize,
    high: usize,
    common: bool,
) -> Option<(u128, u32)> {
    let mut extra = 0;
    // The spacing argument below needs n < 2^52.
    if n as u64 >= 1 << 52 {
        return None;
    }
    let mut s = 0_u128;
    for _ in 0..n.div_ceil(SQUARE_BLOCK) {
        let block = square_block(values.by_ref().take(SQUARE_BLOCK), high, common);
        s += block >> (2 * extra);
        if s >= 1 << 125 {
            // Double the unit. Replacing an integer lower bound t
            // with floor(t/4) changes a strict error bound k >= 1
            // to (k+3)/4 <= k. The same holds for each block above.
            s >>= 2;
            extra += 1;
        }
    }
    Some((s, extra))
}

// The true sum in current squared units lies in [s, s + n).
// When the unit is unchanged and all inputs are integer multiples
// of the peak spacing, s is exact.
#[inline]
fn bounded_squares(values: impl Iterator<Item = f64> + Clone, peak: f64) -> Option<f64> {
    let n = values.size_hint().1?;
    if n == 1 {
        return Some(peak);
    }
    let high = integer_parts(peak.to_bits()).1;
    // At the bottom of the range, the absolute bit pattern is the
    // integer significand. A common exponent gives the same shortcut
    // after subtracting the excess exponent bits.
    let common = high == 0
        || values
            .clone()
            .all(|x| (x.abs().to_bits() >> 52) as usize == high + 1);
    // Keep four times the upper bound representable in u128. Once
    // rescaled, s stays in [2^123, 2^125) at every block boundary.
    let (s, extra) = if n <= SQUARE_BLOCK {
        (square_block(values, high, common), 0)
    } else {
        merge_square_blocks(values, n, high, common)?
    };
    let shift = (s.checked_ilog2()? / 2).saturating_sub(52);
    let exponent = high as u64 + u64::from(extra + shift);
    if exponent >= 2046 {
        return Some(f64::INFINITY);
    }

    // Find the floor r of sqrt(s) in output ULPs. Reduce to at
    // most 106 bits and check the estimate with integer arithmetic.
    let cut = 2 * shift;
    let q = s >> cut;
    let guess = u128::from((q as f64).sqrt() as u64);
    let r = guess - u128::from(guess * guess > q);
    if r * r > q || (r + 1) * (r + 1) <= q {
        return None;
    }

    // If high > 0, the peak alone contributed at least 2^104.
    // After any rescaling s >= 2^123. In either case adjacent
    // squared midpoints are farther apart than n, including when
    // rounding carries into the next binade.
    let midpoint = ((2 * r + 1) * (2 * r + 1)) << cut;
    let up = if 4 * s > midpoint {
        true
    } else if common && extra == 0 {
        4 * s == midpoint && r & 1 != 0
    } else if 4 * (s + n as u128) <= midpoint {
        false
    } else {
        return None;
    };
    Some(f64::from_bits((exponent << 52) + r as u64 + u64::from(up)))
}

/// Correctly round the length of finite input with known maximum
/// magnitude `peak > 0`. Resolve ambiguous intervals in absolute units.
pub(crate) fn norm_from_squares(values: impl Iterator<Item = f64> + Clone, peak: f64) -> f64 {
    bounded_squares(values.clone(), peak).unwrap_or_else(|| exact_square_root(values, 1))
}

/// Round sqrt(S) directly, where S counts `copies` of each square in
/// units of 2^-2148. Callers check finiteness and total length first.
/// A scaled floating-point square can lose a decisive low bit even
/// for a norm whose largest component is `f64::MAX`.
#[cold]
pub(crate) fn exact_square_root(values: impl Iterator<Item = f64>, copies: usize) -> f64 {
    // At most 2^64 terms, each below 2^4196 in squared units.
    const WORDS: usize = (2 * 2098_usize + 64).div_ceil(64);
    let squares = values.map(|x| [x, x]);
    let (mut mag, _, mut msb) = match product_magnitude::<2, WORDS>(squares) {
        Ok(Some(sum)) => sum,
        Ok(None) => return 0.,
        Err(_) => return f64::NAN, // Callers have already checked finiteness.
    };
    if copies > 1 {
        // A zero stride repeats each entry equally often. Multiply the
        // complete sum once. Converting the count to f64 could lose bits.
        // A word times a 64-bit count plus the previous carry fits u128.
        let mut carry = 0_u128;
        for (i, word) in mag.iter_mut().enumerate() {
            let acc = u128::from(*word) * copies as u128 + carry;
            *word = acc as u64;
            carry = acc >> 64;
            if *word != 0 {
                msb = i * 64 + 63 - word.leading_zeros() as usize;
            }
        }
    }
    if msb / 2 >= 2098 {
        return f64::INFINITY;
    }
    // One output ULP is 2^shift ticks of 2^-1074. Removing pairs
    // of low bits leaves at most 106 bits in q and preserves the
    // integer part r of the root in ULPs.
    let shift = (msb / 2).saturating_sub(52);
    let cut = 2 * shift;
    let q = u128::from(extract_bits_53(&mag, cut))
        | (u128::from(extract_bits_53(&mag, cut + 53)) << 53);
    let r = q.isqrt();
    // Compare S / 2^cut with (r + 1/2)^2 = r^2 + r + 1/4.
    // Only equality of the integer parts needs the low bits of S.
    let up = match (q - r * r).cmp(&r) {
        Ordering::Greater => true,
        Ordering::Less => false,
        Ordering::Equal => {
            cut >= 2
                && (get_bit(&mag, cut - 1)
                    || (get_bit(&mag, cut - 2) && (r & 1 != 0 || has_any_bit_below(&mag, cut - 2))))
        }
    };
    // The implicit one and any rounding carry contribute directly
    // to the exponent, including at the two ends of the finite range.
    f64::from_bits(((shift as u64) << 52) + r as u64 + u64::from(up))
}

/// Sum `x*y*z` exactly, rounding once to the nearest binary64 value
/// (ties to even). Used by weighted Gram matrices and symmetric quadratic
/// forms when an intermediate product can lose range.
/// Accepts up to `usize::MAX` triples, with no heap allocation on success.
///
/// # Errors
///
/// Returns [`Error::NonFiniteInput`] at the first non-finite triple, or
/// [`Error::NumericalInstability`] when a nonzero sum rounds to zero or
/// the result rounds to infinity. Exact cancellation returns positive zero.
pub fn sum_triple_products(terms: impl IntoIterator<Item = [f64; 3]>) -> Result<f64> {
    checked_product_sum(product_magnitude::<3, PRODUCT_WORDS>(terms)?, PRODUCT_UNIT)
}

/// Sum `x*y*z` exactly, rounding once to the nearest binary64 value
/// (ties to even) with IEEE-754 gradual underflow.
///
/// Matches [`sum_triple_products`] on all finite non-underflowing results,
/// exact cancellations (`Ok(+0.0)`), non-finite inputs ([`Error::NonFiniteInput`]),
/// and genuine overflow beyond `f64::MAX` ([`Error::NumericalInstability`]),
/// while rounding nonzero exact sums with `|sum| <= 2^-1075` to signed `±0.0`
/// instead of returning [`Error::NumericalInstability`].
/// Accepts up to `usize::MAX` triples, with no heap allocation on success.
///
/// # Errors
///
/// Returns [`Error::NonFiniteInput`] at the first non-finite triple, or
/// [`Error::NumericalInstability`] if the rounded sum overflows `f64::MAX`.
pub fn sum_triple_products_gradual(terms: impl IntoIterator<Item = [f64; 3]>) -> Result<f64> {
    let Some((mag, sign, msb)) = product_magnitude::<3, PRODUCT_WORDS>(terms)? else {
        return Ok(0.0);
    };
    let value = round_binary64(&mag, sign, msb, PRODUCT_UNIT);
    if !value.is_finite() {
        return Err(Error::NumericalInstability {
            detail: "sum of triple products overflowed the representable range".to_owned(),
        });
    }
    Ok(value)
}

/// Sum `x*y*z*2^shift` with independent integer shifts in `-3200..=3200`.
/// Products and cancellation are exact, with one final round to nearest
/// binary64, ties to even. Zero cancellation returns positive zero.
/// Uses fixed stack storage and accepts up to `usize::MAX` terms.
///
/// Used by thin SVD when a single scaling would lose a retained mode.
/// The exponent limit covers the entire binary64 range of a dot product
/// divided by a positive singular value.
/// A dot of at most 2^64 terms has exponent in [-2148, 2112] when nonzero.
/// Removing a singular value's exponent extends this to [-3171, 3186].
///
/// # Errors
///
/// Returns [`Error::NonFiniteInput`] for a non-finite factor,
/// [`Error::InvalidInput`] for a shift outside the allowed interval, and
/// [`Error::NumericalInstability`] for a nonzero sum rounding to zero or
/// an unrepresentable result.
pub fn sum_scaled_triple_products(terms: impl IntoIterator<Item = ([f64; 3], i32)>) -> Result<f64> {
    const LIMIT: i32 = 3200;
    const WORDS: usize = (3 * 2098 + 2 * LIMIT as usize + 64).div_ceil(64);
    checked_product_sum(
        shifted_magnitude::<3, WORDS, LIMIT>(terms)?,
        PRODUCT_UNIT - LIMIT,
    )
}

fn checked_product_sum<const N: usize>(
    magnitude: Option<ProductMagnitude<N>>,
    unit: i32,
) -> Result<f64> {
    let Some((mag, sign, msb)) = magnitude else {
        return Ok(0.0);
    };
    let value = round_binary64(&mag, sign, msb, unit);
    if value == 0.0 || !value.is_finite() {
        return Err(Error::NumericalInstability {
            detail: "sum of triple products is outside the representable range".to_owned(),
        });
    }
    Ok(value)
}

/// Sum `x*y*z` exactly and return a rounded mantissa `m` and binary
/// exponent `e` for `m * 2^e`, without limiting the exponent to binary64.
/// The mantissa is zero or has magnitude in `[1, 2)`. This preserves
/// determinant signs and lets callers take a ratio of two sums even
/// if either sum alone would overflow. Accepts up to `usize::MAX` terms.
///
/// # Errors
///
/// Returns [`Error::NonFiniteInput`] at the first non-finite triple.
pub fn scaled_triple_sum(terms: impl IntoIterator<Item = [f64; 3]>) -> Result<(f64, i32)> {
    Ok(scaled_magnitude(
        product_magnitude::<3, PRODUCT_WORDS>(terms)?,
        PRODUCT_UNIT,
    ))
}

/// Sum products of four finite values exactly, returning a rounded
/// mantissa and unbounded binary exponent as in [`scaled_triple_sum`].
/// Rank-one Woodbury updates need the sign and magnitude of a bordered
/// determinant when the leading terms cancel. Accepts up to `usize::MAX`
/// terms with fixed stack space.
///
/// # Errors
///
/// Returns [`Error::NonFiniteInput`] at the first non-finite quadruple.
pub fn scaled_quadruple_sum(terms: impl IntoIterator<Item = [f64; 4]>) -> Result<(f64, i32)> {
    Ok(scaled_magnitude(
        product_magnitude::<4, QUARTIC_WORDS>(terms)?,
        -4 * 1074,
    ))
}

fn scaled_magnitude<const N: usize>(
    magnitude: Option<ProductMagnitude<N>>,
    unit: i32,
) -> (f64, i32) {
    let Some((mag, sign, msb)) = magnitude else {
        return (0.0, 0);
    };
    let mut sig = if msb < 52 {
        mag[0] << (52 - msb)
    } else {
        rounded_significand(&mag, msb - 52)
    };
    let mut exponent = msb as i32 + unit;
    if sig == 1 << 53 {
        sig >>= 1;
        exponent += 1;
    }
    let mantissa = f64::from_bits(sign | (1023 << 52) | (sig & ((1 << 52) - 1)));
    (mantissa, exponent)
}

#[inline]
fn extract_bits_128(mag: &[u64], shift: usize) -> u128 {
    let w = shift / 64;
    let b = shift % 64;
    let lo = u128::from(mag[w]);
    let mid = u128::from(mag[w + 1]);
    if b == 0 {
        lo | (mid << 64)
    } else {
        let hi = u128::from(mag[w + 2]);
        (lo >> b) | (mid << (64 - b)) | (hi << (128 - b))
    }
}

#[inline]
fn extract_bits_192(mag: &[u64], shift: usize) -> (u64, u128) {
    let w = shift / 64;
    let b = shift % 64;
    let w0 = mag.get(w).copied().unwrap_or(0);
    let w1 = mag.get(w + 1).copied().unwrap_or(0);
    let w2 = mag.get(w + 2).copied().unwrap_or(0);
    if b == 0 {
        (w2, u128::from(w0) | (u128::from(w1) << 64))
    } else {
        let w3 = mag.get(w + 3).copied().unwrap_or(0);
        let lo =
            (u128::from(w0) >> b) | (u128::from(w1) << (64 - b)) | (u128::from(w2) << (128 - b));
        let hi = (w2 >> b) | (w3 << (64 - b));
        (hi, lo)
    }
}

#[inline]
fn mul_u64_u128(a: u64, b: u128) -> (u64, u128) {
    let a128 = u128::from(a);
    let b_lo = b & u128::from(u64::MAX);
    let b_hi = b >> 64;
    let p0 = a128 * b_lo;
    let p1 = a128 * b_hi;
    let (lo, carry) = p0.overflowing_add(p1 << 64);
    let hi = ((p1 >> 64) + u128::from(carry)) as u64;
    (hi, lo)
}

#[inline]
fn extract_bits_53(mag: &[u64], shift: usize) -> u64 {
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
fn get_bit(mag: &[u64], pos: usize) -> bool {
    ((mag[pos / 64] >> (pos % 64)) & 1) != 0
}

#[inline]
fn has_any_bit_below(mag: &[u64], limit: usize) -> bool {
    let w = limit / 64;
    let b = limit % 64;
    if mag[..w].iter().any(|&limb| limb != 0) {
        return true;
    }
    b > 0 && (mag[w] & ((1_u64 << b) - 1)) != 0
}

/// Allocation-free compensated first pass for interleaved group sums.
///
/// Keep one state per group, preserving input order. Keep access to the terms
/// until [`finish`](Self::finish) succeeds. Only groups returning `None`
/// need replay through [`ExactAccumulator`]. The slice helper [`neumaier_sum`]
/// uses this same decision and performs its own replay.
///
/// ```
/// use linearspan_core::{ExactAccumulator, NeumaierSum};
/// let terms = [1e100, 1., -1e100];
/// let mut state = NeumaierSum::new();
/// for x in terms { state.add(x)?; }
/// let total = match state.finish() {
///     Some(value) => value,
///     None => {
///         let mut exact = ExactAccumulator::new();
///         exact.add_slice(&terms)?;
///         exact.try_finalize()?
///     }
/// };
/// assert_eq!(total, 1.);
/// # Ok::<(), linearspan_core::Error>(())
/// ```
#[derive(Clone, Copy, Debug, Default)]
pub struct NeumaierSum {
    sum: f64,
    comp: f64,
    abs_sum: f64,
    count: usize,
}

impl NeumaierSum {
    /// Start an empty group with total zero.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            sum: 0.,
            comp: 0.,
            abs_sum: 0.,
            count: 0,
        }
    }

    /// Discard all previous terms and any pending replay request.
    pub fn reset(&mut self) {
        *self = Self::new();
    }

    /// Append one term in constant time. Arithmetic overflow requests
    /// replay at finish, so later finite terms can still cancel it.
    ///
    /// # Errors
    ///
    /// Returns [`Error::NonFiniteInput`] (with `name == "values"` and `index`
    /// set to the zero-based term count in this group) for a non-finite term,
    /// or [`Error::InvalidInput`] if the term count exceeds `usize::MAX`,
    /// leaving the previous state unchanged.
    #[inline]
    pub fn add(&mut self, x: f64) -> Result<()> {
        if !x.is_finite() {
            return Err(Error::NonFiniteInput {
                name: "values".to_owned(),
                index: self.count,
            });
        }
        self.count = self
            .count
            .checked_add(1)
            .ok_or_else(|| Error::InvalidInput {
                detail: "compensated sum term count overflows usize".to_owned(),
            })?;
        self.abs_sum += x.abs();
        neumaier_add(&mut self.sum, &mut self.comp, x);
        Ok(())
    }

    /// Return the finite fast total or `None` to replay **all** terms of
    /// this group through [`ExactAccumulator`]. Takes constant time and
    /// leaves the state intact.
    #[inline]
    #[must_use]
    pub fn finish(&self) -> Option<f64> {
        let total = self.sum + self.comp;
        (!needs_exact_resum(total, self.abs_sum, self.count)).then_some(total)
    }
}

/// Deterministically sum a finite `f64` slice using a fast Neumaier pass with automatic
/// fallback to the exact 2240-bit [`ExactAccumulator`] under catastrophic cancellation or
/// intermediate overflow.
///
/// This routine is a pure-safe scalar compensated / single-rounded primitive whose sequential
/// IEEE-754 addition order and [`ExactAccumulator`] fallback guarantee `0`-ULP bitwise-identical
/// results across all target ISAs (`Scalar == NEON == AVX2 == AVX-512`) and SIMD feature
/// configurations.
///
/// # Errors
///
/// Returns [`Error::NonFiniteInput`] if any entry of `values` is `NaN` or infinite (at the
/// earliest offending index), or [`Error::NumericalInstability`] if the exact sum overflows
/// `f64::MAX`.
pub fn neumaier_sum(values: &[f64]) -> Result<f64> {
    let mut state = NeumaierSum::new();
    for &x in values {
        state.add(x)?;
    }
    if let Some(total) = state.finish() {
        return Ok(total);
    }

    let mut exact = ExactAccumulator::new();
    exact.add_slice_sticky(values);
    exact
        .finalize_checked()
        .ok_or_else(|| Error::NumericalInstability {
            detail: "compensated sum overflowed to a non-finite value".to_owned(),
        })
}

#[cfg(test)]
mod tests {
    use super::{
        ExactAccumulator, dd_add_with_err, neumaier_sum, quick_two_sum, scaled_triple_sum,
        sum_triple_products, two_prod, two_prod_fma, two_prod_in_range, two_sqr, two_sqr_fma,
        two_sum,
    };
    use crate::Error;

    const fn pow2_f64(exp: i32) -> f64 {
        f64::from_bits(((1023 + exp) as u64) << 52)
    }

    #[test]
    fn square_bounds_match_the_full_accumulator_across_binades() {
        let step = if cfg!(miri) { 127 } else { 1 };
        for exp in (1_u64..=2046).step_by(step) {
            let top = f64::from_bits(((exp + 1) << 52) - 1);
            for gap in [0, 1, 52, 53, 63, 64, 2046] {
                let other = f64::from_bits((exp.saturating_sub(gap) << 52) + 1);
                let data = [top, -other, other, -other];
                let expected = super::exact_square_root(data.into_iter(), 1);
                assert_eq!(super::norm_from_squares(data.into_iter(), top), expected);
            }
        }
    }

    #[test]
    #[cfg(not(miri))]
    fn square_bounds_merge_blocks_without_early_rounding() {
        let top = pow2_f64(720).next_down();
        let values = std::iter::repeat_n(top, 1 << 20);
        assert_eq!(
            super::bounded_squares(values.clone(), top),
            Some(top * 1024.)
        );
        let longer = values.chain([f64::from_bits(1)]);
        assert_eq!(super::bounded_squares(longer, top), Some(top * 1024.));

        // The first block alone forces a coarser unit. Its norm h is
        // 1.5 * 2^610, with spacing u = 2^558. Add h*u + u^2/4 so the
        // exact root is the midpoint above h, then perturb just one bit.
        let x = 1.5 * pow2_f64(600);
        let h = 1024. * x;
        let data = std::iter::repeat_n(x, 1 << 20).chain([
            pow2_f64(584),
            pow2_f64(583),
            pow2_f64(583),
            pow2_f64(557),
        ]);
        assert_eq!(super::norm_from_squares(data.clone(), x), h);
        let past = data.chain([f64::from_bits(1)]);
        assert_eq!(super::norm_from_squares(past, x), h.next_up());
    }

    #[test]
    fn quartic_sum_handles_cancellation_across_the_full_exponent_span() {
        let t = f64::from_bits(1);
        let m = f64::MAX;
        assert_eq!(
            super::scaled_quadruple_sum([[m; 4], [t; 4], [m, m, m, -m]]),
            Ok((1.0, -4296))
        );
        assert_eq!(super::scaled_quadruple_sum([[m; 4]; 2]).unwrap().1, 4096);
        assert_eq!(
            super::scaled_quadruple_sum([[0.0, 1.0, 2.0, f64::NAN]]).unwrap_err(),
            crate::Error::NonFiniteInput {
                name: "quadruple product".to_owned(),
                index: 0
            }
        );
    }

    #[test]
    fn shifted_triples_cancel_across_thousands_of_bits_and_round_only_once() {
        use super::sum_scaled_triple_products as sum;
        let tiny = f64::from_bits(1);
        let max = f64::MAX;
        let large = ([max; 3], 3200);
        let negative = ([-max, max, max], 3200);
        let low = ([tiny; 3], -3200);
        let half = ([tiny, 1., 1.], -1);
        assert_eq!(sum([large, negative]).unwrap().to_bits(), 0);
        assert_eq!(sum([large, half, low, negative]).unwrap(), tiny);
        assert_eq!(sum([([tiny, 3., 1.], -1)]).unwrap(), 2. * tiny);
        assert_eq!(sum([([tiny, 1., 1.], 1074)]).unwrap(), 1.);
        assert_eq!(sum([([max, 1., 1.], -1023)]).unwrap(), 2.0 - f64::EPSILON);
        for terms in [[large], [low], [half]] {
            assert!(matches!(
                sum(terms),
                Err(Error::NumericalInstability { .. })
            ));
        }
        for shift in [i32::MIN, -3201, 3201, i32::MAX] {
            assert!(matches!(
                sum([([0.; 3], shift)]),
                Err(Error::InvalidInput { .. })
            ));
        }
        assert!(matches!(
            sum([low, ([1., f64::NAN, 0.], 0)]),
            Err(Error::NonFiniteInput { index: 1, .. })
        ));
    }

    #[test]
    fn exact_triples_preserve_cancellation_over_the_whole_exponent_range() {
        let u = f64::from_bits(1);
        let max = f64::MAX;
        for tail in [u, -u, f64::MIN_POSITIVE, 1.0, -max] {
            let triples = [[max, max, max], [tail, 1.0, 1.0], [max, -max, max]];
            assert_eq!(
                sum_triple_products(triples).unwrap().to_bits(),
                tail.to_bits()
            );
        }
        assert_eq!(scaled_triple_sum([[u, u, -u]]).unwrap(), (-1.0, -3222));
        assert_eq!(
            scaled_triple_sum([[pow2_f64(1023); 3]]).unwrap(),
            (1.0, 3069)
        );
        assert_eq!(
            scaled_triple_sum([[max; 3], [-max, max, max]]).unwrap(),
            (0.0, 0)
        );
        assert_eq!(
            sum_triple_products([[-0.0, 5.0, 3.0]]).unwrap().to_bits(),
            0
        );
        assert_eq!(sum_triple_products([]).unwrap().to_bits(), 0);
        for terms in [[[u, 0.5, 1.0]], [[max, max, -max]]] {
            assert!(matches!(
                sum_triple_products(terms),
                Err(Error::NumericalInstability { .. })
            ));
        }
        for invalid in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let entries = [[0.0; 3], [0.0, invalid, 0.0]];
            assert!(matches!(
                scaled_triple_sum(entries),
                Err(Error::NonFiniteInput { index: 1, .. })
            ));
            assert!(matches!(
                sum_triple_products(entries),
                Err(Error::NonFiniteInput { index: 1, .. })
            ));
        }
    }

    #[test]
    fn exact_triples_round_once_at_midpoints_and_normalize_carries() {
        let u = f64::from_bits(1);
        let eps = f64::EPSILON;
        // Both signs of the smallest possible triple can change a tie.
        for (s, expected, subnormal) in [(-u, 1.0, u), (0.0, 1.0, 2.0 * u), (u, 1.0 + eps, 2.0 * u)]
        {
            assert_eq!(
                sum_triple_products([[1.0; 3], [eps, 0.5, 1.0], [s, u, u]]).unwrap(),
                expected
            );
            assert_eq!(
                sum_triple_products([[u, 1.5, 1.0], [s, u, u]]).unwrap(),
                subnormal
            );
        }
        assert_eq!(
            scaled_triple_sum([[2.0, 1.0, 1.0], [-eps, 0.5, 1.0]]).unwrap(),
            (1.0, 1)
        );
        // (1+e)^3-1-3e-3e^2 leaves the 157th significand bit.
        let residual = [
            [1.0 + eps; 3],
            [-1.0, 1.0, 1.0],
            [-3.0, eps, 1.0],
            [-3.0, eps, eps],
        ];
        assert_eq!(sum_triple_products(residual).unwrap(), pow2_f64(-156));
        let t = pow2_f64(1023);
        let below = [[f64::MAX, 1.0, 1.0], [t, pow2_f64(-53), 1.0], [-u, u, u]];
        assert_eq!(sum_triple_products(below).unwrap(), f64::MAX);
        assert!(sum_triple_products(below[..2].iter().copied()).is_err());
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

    #[test]
    fn exact_accumulator_add_slice_atomic_and_sticky_automaton() {
        let min_sub = f64::from_bits(1);

        // Atomic rollback on both tiny (<= 32) and staging (> 32) slices.
        for len in [5_usize, 64] {
            let mut vals = vec![1.5_f64; len];
            vals[0] = f64::MAX;
            vals[len - 1] = -f64::MAX;

            let mut acc = ExactAccumulator::new();
            acc.add(min_sub);
            acc.add_slice(&vals).unwrap();
            let expected = (len - 2) as f64 * 1.5;
            assert_eq!(acc.finalize(), expected);

            for bad_idx in [0, len / 2, len - 1] {
                let mut bad = vals.clone();
                bad[bad_idx] = if bad_idx % 2 == 0 {
                    f64::NAN
                } else {
                    f64::INFINITY
                };
                let err = acc.add_slice(&bad).unwrap_err();
                assert_eq!(
                    err,
                    Error::NonFiniteInput {
                        name: "values".to_owned(),
                        index: bad_idx,
                    }
                );
                // Prior state must remain strictly untouched after rollback.
                assert_eq!(acc.finalize(), expected);
                assert!(!acc.has_non_finite());
            }
        }

        // Single-pass sticky automaton: None -> PosInf -> Nan, None -> NegInf -> Nan, Nan absorbs.
        let mut sticky = ExactAccumulator::new();
        sticky.add_slice_sticky(&[f64::MAX, min_sub, -f64::MAX]);
        assert_eq!(sticky.finalize(), min_sub);

        sticky.add_slice_sticky(&[1.0, f64::INFINITY, 2.0, 3.0]);
        assert_eq!(sticky.finalize(), f64::INFINITY);
        sticky.add_slice_sticky(&[10.0, 20.0]);
        assert_eq!(sticky.finalize(), f64::INFINITY);
        sticky.add_slice_sticky(&[1.0, f64::NEG_INFINITY, 2.0]);
        assert!(sticky.finalize().is_nan());
        sticky.add_slice_sticky(&[1.0, f64::INFINITY]);
        assert!(sticky.finalize().is_nan());

        // Transition across +Inf and -Inf within a single slice must reach NaN.
        sticky.reset();
        sticky.add_slice_sticky(&[1.0, f64::INFINITY, 2.0, f64::NEG_INFINITY, 3.0]);
        assert!(sticky.finalize().is_nan());

        sticky.reset();
        sticky.add_slice_sticky(&[1.0, f64::NEG_INFINITY, f64::INFINITY]);
        assert!(sticky.finalize().is_nan());

        sticky.reset();
        sticky.add_slice_sticky(&[1.0, f64::NAN, f64::INFINITY]);
        assert!(sticky.finalize().is_nan());
    }

    #[test]
    fn exact_accumulator_weighted_u64_and_35_limb_headroom() {
        let min_sub = f64::from_bits(1);

        // Fail-closed validation even when weight == 0.
        let mut acc = ExactAccumulator::new();
        acc.add(42.0);
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert_eq!(
                acc.try_add_weighted_u64(bad, 0),
                Err(Error::NonFiniteInput {
                    name: "x".to_owned(),
                    index: 0,
                })
            );
            assert_eq!(acc.finalize(), 42.0);
            assert!(!acc.has_non_finite());
        }

        // Sticky semantics: 0 * non_finite -> NaN; w >= 1 matches w-fold add.
        for bad in [f64::INFINITY, f64::NEG_INFINITY, f64::NAN] {
            let mut s = ExactAccumulator::new();
            s.add_weighted_u64(bad, 0);
            assert!(s.finalize().is_nan());
        }
        let mut s = ExactAccumulator::new();
        s.add_weighted_u64(f64::INFINITY, 7);
        assert_eq!(s.finalize(), f64::INFINITY);
        s.add_weighted_u64(1.0, u64::MAX);
        assert_eq!(s.finalize(), f64::INFINITY);
        s.add_weighted_u64(f64::NEG_INFINITY, 1);
        assert!(s.finalize().is_nan());

        // Zero weight and signed zero are exact no-ops.
        acc.reset();
        acc.try_add_weighted_u64(123.5, 0).unwrap();
        acc.try_add_weighted_u64(-0.0, u64::MAX).unwrap();
        acc.add_weighted_u64(0.0, u64::MAX);
        assert_eq!(acc.finalize().to_bits(), 0);

        // Exact shift alignment coverage (b = 0, 1, 11, 12, 61, 63) vs repeated add.
        for (x, w) in [
            (min_sub, 17_u64),
            (pow2_f64(-1010), 19),
            (pow2_f64(-1011), 23),
            (1.0 + f64::EPSILON, 13),
            (-f64::MAX, 5),
            (f64::MAX, 5),
        ] {
            let mut weighted = ExactAccumulator::new();
            weighted.try_add_weighted_u64(x, w).unwrap();
            let mut direct = ExactAccumulator::new();
            for _ in 0..w {
                direct.add(x);
            }
            assert_eq!(weighted.finalize().to_bits(), direct.finalize().to_bits());
        }

        // 35-limb overflow boundary: >= 2^15 terms of (f64::MAX, u64::MAX) exceed 2^2176
        // (overflowing 34 limbs) yet stay exact in 35 limbs with exact division and cancellation.
        let reps: usize = if cfg!(miri) { 64 } else { 20_000 };
        let mut wide = ExactAccumulator::new();
        for _ in 0..reps {
            wide.try_add_weighted_u64(f64::MAX, u64::MAX).unwrap();
        }
        let total_w = (reps as u128) * u128::from(u64::MAX);
        assert_eq!(wide.try_finalize_div_u128(total_w).unwrap(), f64::MAX);
        wide.add(min_sub);
        for _ in 0..reps {
            wide.try_add_weighted_u64(-f64::MAX, u64::MAX).unwrap();
        }
        assert_eq!(wide.finalize(), min_sub);
    }

    #[test]
    fn exact_accumulator_finalize_div_u128_exact_rne_and_wide_divisors() {
        let min_sub = f64::from_bits(1);
        let max_sub = f64::from_bits((1_u64 << 52) - 1);

        // Zero divisor and non-finite fail-closed vs IEEE sticky behavior.
        let mut acc = ExactAccumulator::new();
        assert!(matches!(
            acc.try_finalize_div_u128(0),
            Err(Error::InvalidInput { .. })
        ));
        assert!(acc.finalize_div_u128(0).is_nan());
        assert_eq!(acc.finalize_div_u128(1).to_bits(), 0);
        assert_eq!(acc.try_finalize_div_u128(u128::MAX).unwrap().to_bits(), 0);

        acc.add(1.0);
        assert_eq!(acc.finalize_div_u128(0), f64::INFINITY);
        acc.reset();
        acc.add(-1.0);
        assert_eq!(acc.finalize_div_u128(0), f64::NEG_INFINITY);

        for (bad, expect_inf) in [
            (f64::INFINITY, Some(f64::INFINITY)),
            (f64::NEG_INFINITY, Some(f64::NEG_INFINITY)),
            (f64::NAN, None),
        ] {
            acc.reset();
            acc.add(bad);
            assert!(matches!(
                acc.try_finalize_div_u128(0),
                Err(Error::InvalidInput { .. })
            ));
            assert!(matches!(
                acc.try_finalize_div_u128(5),
                Err(Error::NonFiniteInput { .. })
            ));
            let got = acc.finalize_div_u128(5);
            match expect_inf {
                Some(inf) => assert_eq!(got, inf),
                None => assert!(got.is_nan()),
            }
        }

        // Normal exact RNE midpoints and sticky bits.
        acc.reset();
        acc.add(2.0);
        acc.add(f64::EPSILON);
        assert_eq!(acc.try_finalize_div_u128(2).unwrap(), 1.0);
        acc.add(min_sub);
        assert_eq!(acc.try_finalize_div_u128(2).unwrap(), 1.0 + f64::EPSILON);

        acc.reset();
        acc.add(2.0);
        acc.add(3.0 * f64::EPSILON);
        assert_eq!(
            acc.try_finalize_div_u128(2).unwrap(),
            1.0 + 2.0 * f64::EPSILON
        );

        // Subnormal midpoints, signed gradual underflow, and subnormal -> normal carry.
        acc.reset();
        acc.add(min_sub);
        assert_eq!(acc.try_finalize_div_u128(2).unwrap().to_bits(), 0);
        assert_eq!(acc.try_finalize_div_u128(3).unwrap().to_bits(), 0);

        acc.reset();
        acc.add(-min_sub);
        assert_eq!(
            acc.try_finalize_div_u128(2).unwrap().to_bits(),
            (-0.0_f64).to_bits()
        );
        assert_eq!(
            acc.try_finalize_div_u128(3).unwrap().to_bits(),
            (-0.0_f64).to_bits()
        );

        acc.reset();
        acc.try_add_weighted_u64(min_sub, 3).unwrap();
        assert_eq!(acc.try_finalize_div_u128(2).unwrap(), 2.0 * min_sub);
        assert_eq!(acc.try_finalize_div_u128(5).unwrap(), min_sub);

        acc.reset();
        acc.try_add_weighted_u64(max_sub, 2).unwrap();
        acc.add(min_sub);
        assert_eq!(acc.try_finalize_div_u128(2).unwrap(), f64::MIN_POSITIVE);

        // Overflow boundary at f64::MAX + 0.5 ULP (tie rounds to even = +Inf).
        acc.reset();
        acc.try_add_weighted_u64(f64::MAX, 2).unwrap();
        acc.add(pow2_f64(971));
        assert_eq!(acc.finalize_div_u128(2), f64::INFINITY);
        assert!(matches!(
            acc.try_finalize_div_u128(2),
            Err(Error::NumericalInstability { .. })
        ));
        acc.add(-min_sub);
        assert_eq!(acc.try_finalize_div_u128(2).unwrap(), f64::MAX);

        // Wide u128 divisors (D > 2^74), including q_hat == q2 + 1 decrement path and exact ties.
        acc.reset();
        acc.add(pow2_f64(128));
        let d_qhat_dec = (1_u128 << 127) | u128::from(u64::MAX);
        assert_eq!(acc.try_finalize_div_u128(d_qhat_dec).unwrap(), 2.0);
        acc.add(-1.0);
        assert_eq!(acc.try_finalize_div_u128(u128::MAX).unwrap(), 1.0);

        // Exact tie at 2.0 - 0.5*eps = (2^128 - 2^20) / (2^127 + 2^73) with d_lz == 0.
        let d_tie_127 = (1_u128 << 127) + (1_u128 << 73);
        acc.reset();
        acc.add(pow2_f64(128));
        acc.add(-pow2_f64(20));
        assert_eq!(acc.try_finalize_div_u128(d_tie_127).unwrap(), 2.0);
        acc.add(-min_sub);
        assert_eq!(
            acc.try_finalize_div_u128(d_tie_127).unwrap(),
            2.0 - f64::EPSILON
        );

        // Exact tie with shifted wide divisor (d_lz == 27).
        let d_tie_100 = (1_u128 << 100) + (1_u128 << 46);
        acc.reset();
        acc.add(pow2_f64(101));
        acc.add(-pow2_f64(-7));
        assert_eq!(acc.try_finalize_div_u128(d_tie_100).unwrap(), 2.0);
        acc.add(-min_sub);
        assert_eq!(
            acc.try_finalize_div_u128(d_tie_100).unwrap(),
            2.0 - f64::EPSILON
        );
    }

    #[test]
    fn eft_two_prod_two_sqr_and_quick_two_sum_match_fma_bit_for_bit() {
        let min_sub = f64::from_bits(1);
        let max_sub = f64::from_bits((1_u64 << 52) - 1);
        let values = [
            0.0,
            -0.0,
            1.0,
            -1.0,
            min_sub,
            -min_sub,
            max_sub,
            f64::MIN_POSITIVE,
            -f64::MIN_POSITIVE,
            pow2_f64(-1000),
            -pow2_f64(-1000),
            1.5 * pow2_f64(-538),
            -1.5 * pow2_f64(-538),
            pow2_f64(-538),
            pow2_f64(-537),
            (1.0 + pow2_f64(-27)) * pow2_f64(-500),
            (1.0 + pow2_f64(-26)) * pow2_f64(-500),
            (1.0 + pow2_f64(-27)) * pow2_f64(-485),
            (1.0 + pow2_f64(-27)) * pow2_f64(-484),
            1.0 + pow2_f64(-27),
            -(1.0 + pow2_f64(-26)),
            core::f64::consts::PI,
            (1.0 + pow2_f64(-27)) * pow2_f64(510),
            (1.0 + pow2_f64(-27)) * pow2_f64(511),
            (1.0 + pow2_f64(-27)) * pow2_f64(995),
            (1.0 + pow2_f64(-27)) * pow2_f64(996),
            1e300,
            -1e300,
            1e-300,
            f64::MAX,
            -f64::MAX,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::NAN,
        ];

        let assert_f64_bits_eq = |got: f64, expected: f64| {
            if expected.is_nan() {
                assert!(got.is_nan(), "expected NaN, got {got}");
            } else {
                assert_eq!(
                    got.to_bits(),
                    expected.to_bits(),
                    "mismatch: got {got} ({:#018x}) vs expected {expected} ({:#018x})",
                    got.to_bits(),
                    expected.to_bits()
                );
            }
        };

        for &a in &values {
            let (sq_hi, sq_lo) = two_sqr(a);
            let (ref_hi, ref_lo) = two_prod_fma(a, a);
            assert_f64_bits_eq(sq_hi, ref_hi);
            assert_f64_bits_eq(sq_lo, ref_lo);

            for &b in &values {
                let (p_hi, p_lo) = two_prod(a, b);
                let (f_hi, f_lo) = two_prod_fma(a, b);
                assert_f64_bits_eq(p_hi, f_hi);
                assert_f64_bits_eq(p_lo, f_lo);
            }
        }

        // Signed-zero regression checks: exact cancellations yield +0.0 while negative
        // nonzero underflow yields -0.0, matching hardware `f64::mul_add` bit-for-bit.
        assert_eq!(two_prod(-0.0, 1.0).1.to_bits(), 0);
        assert_eq!(two_prod(1.0, -0.0).1.to_bits(), 0);
        assert_eq!(two_prod(-1.0, 1.0).1.to_bits(), 0);
        assert_eq!(two_prod(-(1.0 + pow2_f64(-26)), 1.0).1.to_bits(), 0);
        assert_eq!(
            two_prod(-pow2_f64(-1000), pow2_f64(-1000)).1.to_bits(),
            (-0.0_f64).to_bits()
        );

        // Verify `quick_two_sum` matches `two_sum` whenever `|a| >= |b|` or `a == 0.0`.
        for (a, b) in [
            (0.0, 1.5),
            (0.0, -min_sub),
            (1.0, pow2_f64(-53)),
            (-1.0, pow2_f64(-53)),
            (1e100, 1e-100),
            (f64::MIN_POSITIVE, min_sub),
            (1.0, -1.0),
        ] {
            let (q_hi, q_lo) = quick_two_sum(a, b);
            let (t_hi, t_lo) = two_sum(a, b);
            assert_eq!(q_hi.to_bits(), t_hi.to_bits());
            assert_eq!(q_lo.to_bits(), t_lo.to_bits());
        }
    }

    #[test]
    fn two_sqr_fma_and_two_prod_in_range_match_oracles_and_exact_accumulator() {
        let min_sub = f64::from_bits(1);
        let max_sub = f64::from_bits((1_u64 << 52) - 1);

        let assert_f64_bits_eq = |got: f64, expected: f64| {
            if expected.is_nan() {
                assert!(got.is_nan(), "expected NaN, got {got}");
            } else {
                assert_eq!(
                    got.to_bits(),
                    expected.to_bits(),
                    "mismatch: got {got} ({:#018x}) vs expected {expected} ({:#018x})",
                    got.to_bits(),
                    expected.to_bits()
                );
            }
        };

        // 1. `two_sqr_fma` matches `two_sqr` and `two_prod_fma(a, a)` bit-for-bit across the full range.
        let sqr_values = [
            0.0,
            -0.0,
            min_sub,
            -min_sub,
            max_sub,
            f64::MIN_POSITIVE,
            pow2_f64(-538),
            pow2_f64(-480),
            -(1.0 + pow2_f64(-27)) * pow2_f64(-480),
            1.0,
            -1.0,
            1.0 + pow2_f64(-27),
            1.0 + pow2_f64(-26) + pow2_f64(-52),
            core::f64::consts::PI,
            -core::f64::consts::E,
            core::f64::consts::SQRT_2,
            (1.0 + pow2_f64(-27)) * pow2_f64(480),
            (1.0 - pow2_f64(-53)) * pow2_f64(480),
            1e300,
            f64::MAX,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::NAN,
        ];
        for &a in &sqr_values {
            let (f_hi, f_lo) = two_sqr_fma(a);
            let (s_hi, s_lo) = two_sqr(a);
            let (p_hi, p_lo) = two_prod_fma(a, a);
            assert_f64_bits_eq(f_hi, s_hi);
            assert_f64_bits_eq(f_lo, s_lo);
            assert_f64_bits_eq(f_hi, p_hi);
            assert_f64_bits_eq(f_lo, p_lo);
        }

        // Exactness of `two_sqr_fma` against `ExactAccumulator` and exact product cancellation.
        for &a in &[
            1.0 + pow2_f64(-27),
            1.0 + pow2_f64(-26) + pow2_f64(-52),
            core::f64::consts::PI,
            -core::f64::consts::E,
            (1.0 + pow2_f64(-27)) * pow2_f64(-480),
            (1.0 - pow2_f64(-53)) * pow2_f64(480),
        ] {
            let (p, e) = two_sqr_fma(a);
            let mut acc = ExactAccumulator::new();
            acc.add(p);
            acc.add(e);
            assert_eq!(acc.finalize().to_bits(), p.to_bits());
            // Exact identity: a * a - p - e == 0 with zero residual across 200+ bits.
            assert_eq!(
                sum_triple_products([[a, a, 1.0], [-p, 1.0, 1.0], [-e, 1.0, 1.0]])
                    .unwrap()
                    .to_bits(),
                0
            );
        }

        // 2. `two_prod_in_range` matches `two_prod` and `two_prod_fma` bit-for-bit across
        //    the documented ordinary range `|a|, |b| in [2^-480, 2^480] U {0}`.
        let in_range_values = [
            0.0,
            -0.0,
            pow2_f64(-480),
            -pow2_f64(-480),
            (1.0 + pow2_f64(-27)) * pow2_f64(-480),
            -(1.0 + pow2_f64(-26) + pow2_f64(-52)) * pow2_f64(-480),
            pow2_f64(-200),
            -1.0,
            1.0,
            1.0 + pow2_f64(-27),
            -(1.0 + pow2_f64(-26)),
            1.0 + pow2_f64(-26) + pow2_f64(-52),
            core::f64::consts::PI,
            -core::f64::consts::E,
            core::f64::consts::SQRT_2,
            pow2_f64(200),
            (1.0 - pow2_f64(-53)) * pow2_f64(480),
            -(1.0 - pow2_f64(-53)) * pow2_f64(480),
            pow2_f64(480),
            -pow2_f64(480),
        ];

        for &a in &in_range_values {
            for &b in &in_range_values {
                let (ir_hi, ir_lo) = two_prod_in_range(a, b);
                let (tp_hi, tp_lo) = two_prod(a, b);
                let (fm_hi, fm_lo) = two_prod_fma(a, b);
                assert_f64_bits_eq(ir_hi, tp_hi);
                assert_f64_bits_eq(ir_lo, tp_lo);
                assert_f64_bits_eq(ir_hi, fm_hi);
                assert_f64_bits_eq(ir_lo, fm_lo);

                // Verify exact real-arithmetic identity `a * b == ir_hi + ir_lo` via exact sum.
                if a != 0.0 && b != 0.0 {
                    assert_eq!(
                        sum_triple_products([[a, b, 1.0], [-ir_hi, 1.0, 1.0], [-ir_lo, 1.0, 1.0]])
                            .unwrap()
                            .to_bits(),
                        0
                    );
                }
            }
        }

        // Explicit signed-zero parity checks matching `two_prod` and IEEE-754 RNE `mul_add`.
        for (a, b) in [
            (0.0, 0.0),
            (-0.0, 0.0),
            (0.0, -0.0),
            (-0.0, -0.0),
            (-0.0, 1.0),
            (1.0, -0.0),
            (-0.0, -1.0),
            (-1.0, 1.0),
            (-(1.0 + pow2_f64(-26)), 1.0),
        ] {
            let (ir_hi, ir_lo) = two_prod_in_range(a, b);
            let (tp_hi, tp_lo) = two_prod(a, b);
            assert_eq!(ir_hi.to_bits(), tp_hi.to_bits());
            assert_eq!(ir_lo.to_bits(), 0);
            assert_eq!(ir_lo.to_bits(), tp_lo.to_bits());
        }
    }

    #[test]
    fn sum_triple_products_gradual_allows_underflow_and_rejects_overflow_and_non_finite() {
        use super::sum_triple_products_gradual as sum_grad;
        let tiny = f64::from_bits(1);
        // Empty and exact cancellation yield +0.0.
        assert_eq!(sum_grad(core::iter::empty()).unwrap().to_bits(), 0);
        assert_eq!(
            sum_grad([[f64::MAX, 2.0, 1.0], [-f64::MAX, 2.0, 1.0]])
                .unwrap()
                .to_bits(),
            0
        );
        // Gradual underflow preserves IEEE-754 sign of ±0.0 (|sum| <= 2^-1075).
        assert_eq!(sum_grad([[tiny, 0.5, 1.0]]).unwrap().to_bits(), 0);
        assert_eq!(
            sum_grad([[-tiny, 0.5, 1.0]]).unwrap().to_bits(),
            (-0.0_f64).to_bits()
        );
        assert_eq!(sum_grad([[1e-200, 1e-200, 1.0]]).unwrap().to_bits(), 0);
        assert_eq!(
            sum_grad([[-1e-200, 1e-200, 1.0]]).unwrap().to_bits(),
            (-0.0_f64).to_bits()
        );
        // Subnormal boundary: 2^-1075 + 2^-3222 rounds up to 2^-1074.
        assert_eq!(
            sum_grad([[tiny, 0.5, 1.0], [tiny, tiny, tiny]]).unwrap(),
            tiny
        );
        // Cancelling overflow + gradual underflow succeeds.
        assert_eq!(
            sum_grad([
                [f64::MAX, 2.0, 1.0],
                [-f64::MAX, 2.0, 1.0],
                [1e-200, 1e-200, 1.0],
            ])
            .unwrap()
            .to_bits(),
            0
        );
        // Genuine overflow still fails closed with NumericalInstability.
        assert!(matches!(
            sum_grad([[f64::MAX, 2.0, 1.0]]),
            Err(Error::NumericalInstability { .. })
        ));
        assert!(matches!(
            sum_grad([[-f64::MAX, 2.0, 1.0]]),
            Err(Error::NumericalInstability { .. })
        ));
        // Non-finite inputs fail closed with NonFiniteInput at first offending index.
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert_eq!(
                sum_grad([[1e-200, 1e-200, 1.0], [0.0, bad, 1.0]]),
                Err(Error::NonFiniteInput {
                    name: "triple product".to_owned(),
                    index: 1,
                })
            );
        }
    }

    #[test]
    fn two_prod_and_two_sqr_signed_zero_inline_parity_with_fma() {
        let zeros = [0.0_f64, -0.0_f64];
        let peers = [
            0.0_f64,
            -0.0,
            f64::from_bits(1),
            -f64::from_bits(1),
            f64::MIN_POSITIVE,
            -f64::MIN_POSITIVE,
            1.0,
            -1.0,
            1.5,
            -1.5,
            f64::MAX,
            -f64::MAX,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::NAN,
        ];
        for &z in &zeros {
            let (sh, sl) = two_sqr(z);
            let (fh, fl) = two_sqr_fma(z);
            assert_eq!(sh.to_bits(), 0);
            assert_eq!(sl.to_bits(), 0);
            assert_eq!(sh.to_bits(), fh.to_bits());
            assert_eq!(sl.to_bits(), fl.to_bits());
            for &p in &peers {
                for &(a, b) in &[(z, p), (p, z)] {
                    let (h, l) = two_prod(a, b);
                    let (fh, fl) = two_prod_fma(a, b);
                    if p.is_finite() {
                        assert_eq!(h.to_bits(), fh.to_bits(), "hi mismatch for ({a:?}, {b:?})");
                        assert_eq!(l.to_bits(), fl.to_bits(), "lo mismatch for ({a:?}, {b:?})");
                        assert_eq!(l.to_bits(), 0, "lo must be +0.0 for ({a:?}, {b:?})");
                    } else {
                        assert!(h.is_nan(), "expected NaN hi for ({a:?}, {b:?})");
                        assert!(l.is_nan(), "expected NaN lo for ({a:?}, {b:?})");
                    }
                }
            }
        }
    }
}
