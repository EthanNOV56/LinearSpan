//! Overflow- and underflow-safe vector and matrix norms, symmetry metrics, and exact power-of-two
//! scale extraction.

use crate::error::{Error, Result};
use crate::exact::{ExactAccumulator, exact_square_root, norm_from_squares, two_prod, two_sum};
use crate::mat::MatRef;
use crate::validate::{
    validate_finite_mat_named, validate_finite_slice_named, validate_square_mat,
};

const fn pow2_f64(exp: i32) -> f64 {
    f64::from_bits(((1023 + exp) as u64) << 52)
}

const HI_THRESH: f64 = pow2_f64(450);
const LO_THRESH: f64 = pow2_f64(-450);
const MANT_MASK: u64 = (1_u64 << 52) - 1;
const MAX_SQ_MID_HI: f64 = 4.0 - pow2_f64(-51);
const MAX_SQ_MID_LO: f64 = pow2_f64(-106);

/// Return the binary exponent of the absolute value of a finite nonzero
/// input, ranging from -1074 to 1023. For zero or a non-finite input,
/// return 0, consistent with the neutral [`exact_pow2_scale`] of 1.
///
/// Dense equilibration and the sparse SPD solvers use these integer
/// exponents to combine row and column scaling before rounding.
#[inline]
#[must_use]
pub const fn pow2_exponent(v: f64) -> i32 {
    let bits = v.abs().to_bits();
    let biased = (bits >> 52) as i32;
    if bits == 0 || biased == 2047 {
        0
    } else if biased > 0 {
        biased - 1023
    } else {
        63 - bits.leading_zeros() as i32 - 1074
    }
}

/// Multiply `v` by `2^exp` with at most one rounding, even on
/// entering the subnormal range. Preserves signed zero and non-finite
/// inputs. Overflow rounds to signed infinity, and underflow can round
/// to signed zero. The solver must check the result against its contract.
///
/// This is the shared scaling primitive for dense and sparse equilibration.
/// Combining exponent shifts before applying them avoids intermediate
/// underflow in a diagonal congruence or a scaled triangular solve.
#[inline]
#[must_use]
pub fn scale_by_pow2_exp(mut v: f64, mut exp: i32) -> f64 {
    if v == 0.0 || !v.is_finite() || exp == 0 {
        return v;
    }
    let mut bits = v.to_bits();
    let sign_bit = bits & (1_u64 << 63);
    if ((bits >> 52) & 0x7ff) == 0 {
        // Normalize subnormal input cleanly before bit-level exponent adjustment.
        v *= pow2_f64(54);
        exp = exp.saturating_sub(54);
        bits = v.to_bits();
    }
    let ev = (((bits >> 52) & 0x7ff) as i32) - 1023;
    let target = i64::from(ev) + i64::from(exp);
    if target > 1023 {
        return f64::INFINITY.copysign(v);
    }
    if target < -1075 {
        return 0.0_f64.copysign(v);
    }
    let frac = bits & ((1_u64 << 52) - 1);
    if target >= -1022 {
        let biased = (target + 1023) as u64;
        f64::from_bits(sign_bit | (biased << 52) | frac)
    } else {
        // `-1075 <= target <= -1023`: assemble at minimum normal exponent (`2^-1022`, zero
        // rounding) and multiply once by `2^(target + 1022)` for single-rounded subnormal output.
        let min_norm = f64::from_bits(sign_bit | (1_u64 << 52) | frac);
        min_norm * pow2_f64((target + 1022) as i32)
    }
}

/// Extract the exact power-of-two scale $2^{\lfloor \log_2 |v| \rfloor}$ for any finite
/// nonzero `f64`, supporting both IEEE-754 normals and subnormals with zero mantissa rounding.
///
/// Returns `1.0` if `v == 0.0` or `!v.is_finite()`.
#[inline]
#[must_use]
pub fn exact_pow2_scale(v: f64) -> f64 {
    let a = v.abs();
    if !a.is_finite() || a == 0.0 {
        return 1.0;
    }
    if a >= f64::MIN_POSITIVE {
        f64::from_bits(a.to_bits() & 0x7ff0_0000_0000_0000)
    } else {
        let bits = a.to_bits();
        let highest_bit = 63 - bits.leading_zeros();
        f64::from_bits(1_u64 << highest_bit)
    }
}

#[inline]
fn neumaier_add_nonneg(sum: &mut f64, comp: &mut f64, sq: f64) {
    let t = *sum + sq;
    // Both inputs are nonnegative. Strict comparisons allow the
    // compiler to use min and max without changing the correction.
    let hi = if *sum > sq { *sum } else { sq };
    let lo = if *sum < sq { *sum } else { sq };
    *comp += (hi - t) + lo;
    *sum = t;
}

// Run four independent compensated chains for ordinary-range values.
// Only use their result if it rounds exactly as the original serial chain.
//
// Let S be the exact sum of the rounded, nonnegative squares. There are
// at most d = n+8 additions along any path, including the final merges.
// For u = EPSILON/2 and gamma = d*u/(1-d*u), the sum of absolute errors
// of the main additions is at most gamma*S. FastTwoSum recovers each of
// those errors exactly, so accumulating the corrections leaves at most
// gamma²*S error before the final rounding, for either order. Subnormal
// sums of binary64 inputs are exact. The ordinary exponent range and
// length limit keep the squared norm normal and away from overflow.
fn striped_squares(values: &[f64]) -> Option<f64> {
    const N: usize = 4;
    if !(128..=4_194_304).contains(&values.len()) {
        return None;
    }
    let (chunks, rest) = values.as_chunks::<N>();
    let mut sums = [0.; N];
    let mut comps = [0.; N];
    for block in chunks {
        for i in 0..N {
            neumaier_add_nonneg(&mut sums[i], &mut comps[i], block[i] * block[i]);
        }
    }
    let mut sum = 0.;
    let mut comp = 0.;
    for i in 0..N {
        neumaier_add_nonneg(&mut sum, &mut comp, sums[i]);
        comp += comps[i];
    }
    for &x in rest {
        neumaier_add_nonneg(&mut sum, &mut comp, x * x);
    }
    // |comp| < sum, so FastTwoSum also gives the exact residual of
    // this final rounding. Since gamma < d*EPSILON and S < 2*sq,
    // twice the error above fits the bound below with extra slack.
    // A possible midpoint crossing replays the serial sum.
    let sq = sum + comp;
    let err = (sum - sq) + comp;
    let eps = (values.len() + 2 * N) as f64 * f64::EPSILON;
    let bound = 8. * eps * eps * sq;
    let margin = (sq.next_up() - sq).min(sq - sq.next_down());
    (err.abs() + bound < 0.5 * margin).then_some(sq)
}

// At ordinary scales even 2^64 squares of values below 2^450
// sum to less than 2^964. At either extreme, square the original
// entries in integer units instead of scaling the smallest ones away.
fn norm_from_slice(values: &[f64], max_abs: f64) -> f64 {
    if max_abs <= LO_THRESH || max_abs >= HI_THRESH {
        return norm_from_squares(values.iter().copied(), max_abs);
    }
    if let Some(squares) = striped_squares(values) {
        return squares.sqrt();
    }
    serial_squares(values).sqrt()
}

fn serial_squares(values: &[f64]) -> f64 {
    let (sum, correction) = serial_parts(values);
    sum + correction
}

// The first square is already rounded. Adding it to zero would
// reproduce the same bits and leave a zero correction.
#[inline]
fn serial_parts(values: &[f64]) -> (f64, f64) {
    let Some((&first, values)) = values.split_first() else {
        return (0., 0.);
    };
    let mut sum = first * first;
    let mut comp = 0.0_f64;
    for &v in values {
        neumaier_add_nonneg(&mut sum, &mut comp, v * v);
    }
    (sum, comp)
}

/// Returns the Euclidean length ($\ell_2$ norm) of a real vector.
///
/// Uses compensated summation at ordinary scales. For finite inputs with
/// maximum magnitude at most $2^{-450}$ or at least $2^{450}$, integer
/// bounds and an exact fallback round the norm once, directly from the
/// original squares. A norm that rounds above `f64::MAX` returns positive
/// infinity.
///
/// This routine is a pure-safe scalar primitive guaranteeing `0`-ULP
/// cross-ISA invariance across all target architectures and SIMD feature
/// configurations: on ordinary scales $(2^{-450}, 2^{450})$ the fast paths
/// certify `0`-ULP bitwise parity with sequential compensated summation,
/// and at extreme scales the norm is rounded once from exact integer
/// squares.
///
/// - An empty slice has length `0.0`.
/// - Any `NaN` component yields `f64::NAN`.
/// - Otherwise, any infinite component yields `f64::INFINITY`.
///
/// # Examples
///
/// The length can be representable even when squaring each component
/// separately would give zero or infinity.
///
/// ```
/// use linearspan_core::l2_norm;
///
/// let u = f64::from_bits(1);
/// assert_eq!(l2_norm(&[3. * u, -4. * u]), 5. * u);
/// let large = 2.0_f64.powi(900);
/// assert_eq!(l2_norm(&[3. * large, 4. * large]), 5. * large);
/// assert!(l2_norm(&[f64::INFINITY, f64::NAN]).is_nan());
/// ```
#[must_use]
pub fn l2_norm(values: &[f64]) -> f64 {
    if values.len() >= 1024
        && let Some(norm) = compact_norm(values)
    {
        return norm;
    }
    dense_norm(values)
}

fn zero_block<const N: usize>(block: &[f64; N]) -> bool {
    // Drop the sign bit after reduction. This skips both signed zeros
    // but keeps subnormals, infinities and every NaN payload.
    block.iter().fold(0_u64, |bits, x| bits | x.to_bits()) << 1 == 0
}

// A zero square changes neither the running sum nor its compensation.
// For long, mostly empty vectors, skip zero blocks and run the same norm
// on the remaining entries in their original order. The striped path
// certifies agreement with serial compensation for either length.
#[inline(never)]
fn compact_norm(values: &[f64]) -> Option<f64> {
    const GROUP: usize = 8;
    const WIDTH: usize = 4 * GROUP;
    let (blocks, tail) = values.as_chunks::<WIDTH>();
    // Bound the speculative work on dense inputs before compacting.
    if !blocks.iter().take(4).any(zero_block) {
        return None;
    }
    let mut active = [0.; 128];
    let mut used = 0;
    let mut collect = |chunk: &[f64]| -> Option<()> {
        for &x in chunk {
            if x != 0.0 {
                *active.get_mut(used)? = x;
                used += 1;
            }
        }
        Some(())
    };
    // Separating collection keeps the outer zero test vectorizable.
    // Recheck smaller groups only within a partly populated block.
    #[inline(never)]
    fn gather(block: &[f64; WIDTH], collect: &mut impl FnMut(&[f64]) -> Option<()>) -> Option<()> {
        for group in block.as_chunks::<GROUP>().0 {
            if !zero_block(group) {
                collect(group)?;
            }
        }
        Some(())
    }
    for block in blocks {
        if !zero_block(block) {
            gather(block, &mut collect)?;
        }
    }
    collect(tail)?;
    Some(dense_norm(&active[..used]))
}

// When the lower bound is known, the uncorrected sum can prove the
// upper bound. Adding nonnegative terms cannot decrease it. Even one
// |x| >= HI_THRESH forces sum >= HI_THRESH^2 or a non-finite result.
// Several smaller squares can also cross the boundary, so check the
// individual inputs before discarding an otherwise valid serial sum.
fn ordinary_short_squares(values: &[f64], lower_known: bool) -> Option<f64> {
    if !lower_known && !values.iter().any(|x| x.abs() > LO_THRESH) {
        return None;
    }
    let (sum, correction) = serial_parts(values);
    (sum < HI_THRESH * HI_THRESH || values.iter().all(|x| x.abs() < HI_THRESH))
        .then_some(sum + correction)
}

const SHORT_BLOCK: usize = 8;

// Accumulate the same two trial sums for both proofs. OR of the raw
// bits gives an upper exponent bound. OR of their wrapping negatives
// complements the AND of their predecessors, giving a lower bound.
// Either signed zero is neutral in the low 63 bits of both ORs.
#[inline(always)]
fn short_trial<const DIRECT: bool>(values: &[f64]) -> (u64, f64) {
    let bits = |x: f64| {
        if DIRECT {
            x.to_bits()
        } else {
            x.to_bits().wrapping_neg()
        }
    };
    let mut sums = [0.; 2];
    let mut masks = [0u64; 2];
    let mut rest = values;
    while let Some((block, tail)) = rest.split_first_chunk::<SHORT_BLOCK>() {
        for i in 0..2 {
            let [a, b, c, d] = [block[i], block[i + 2], block[i + 4], block[i + 6]];
            masks[i] |= (bits(a) | bits(b)) | (bits(c) | bits(d));
            sums[i] += (a * a + b * b) + (c * c + d * d);
        }
        rest = tail;
    }
    if let Some((block, tail)) = rest.split_first_chunk::<4>() {
        for i in 0..2 {
            let [a, b] = [block[i], block[i + 2]];
            masks[i] |= bits(a) | bits(b);
            sums[i] += a * a + b * b;
        }
        rest = tail;
    }
    if let Some((block, tail)) = rest.split_first_chunk::<2>() {
        for i in 0..2 {
            let a = block[i];
            masks[i] |= bits(a);
            sums[i] += a * a;
        }
        rest = tail;
    }
    let mut total = sums[0] + sums[1];
    let mut mask = masks[0] | masks[1];
    if let Some(&x) = rest.first() {
        mask |= bits(x);
        total += x * x;
    }
    (mask, total)
}

// At most 23 coefficient bits leave room for 64 exact squares.
// Enlarging the OR can only increase the exponent and decrease
// the count of common trailing fraction zeros.
#[inline]
fn short_grid_fits(bits: u64, bucket: u64) -> bool {
    let upper = (bits >> 52) & 0x7ff;
    let trailing = u64::from((bits | (1_u64 << 52)).trailing_zeros());
    upper + 30 <= bucket + trailing
}

// Use the trial only if it agrees bit for bit with the compensated
// sum. A failed proof replays that sum or requests the full peak scan.
fn short_squares(mut values: &[f64]) -> Option<f64> {
    const LOW_BITS: u64 = (1 << 26) - 1;
    const SQUARE_LIMIT: u64 = (HI_THRESH * HI_THRESH).to_bits() >> 52;
    if !(SHORT_BLOCK..=64).contains(&values.len()) {
        return None;
    }
    // A leading run of signed zeros contributes neither a square nor a
    // correction. Avoid setting up the trial sum for a zero vector.
    if values[0].to_bits() << 1 == 0 {
        while let Some((block, tail)) = values.split_first_chunk::<SHORT_BLOCK>()
            && zero_block(block)
        {
            values = tail;
        }
        while let Some((&x, tail)) = values.split_first()
            && x.to_bits() << 1 == 0
        {
            values = tail;
        }
        if values.is_empty() {
            return Some(0.);
        }
    }
    // A normal number with fewer than 26 trailing fraction zeros
    // needs at least 28 bits. Its squared integer cannot fit in 53.
    // Most full-precision inputs can go straight to the serial sum.
    if values[0].to_bits() & LOW_BITS != 0 {
        // A leading extreme still needs a true peak search. Skip the
        // speculative range scan when this looks likely.
        let first = values[0].abs().to_bits();
        if !(LO_THRESH.to_bits() + 1..HI_THRESH.to_bits()).contains(&first) {
            return None;
        }
        return ordinary_short_squares(values, true);
    }

    // Let M be the first exponent rounded down to a multiple of 64.
    // With at most 52 trailing zeros we need an offset <= 22.
    // Even at offset zero we still need at least 30 trailing zeros.
    // These cheap checks can rule out the direct proof up front.
    let first = values[0].to_bits();
    let bucket = (first >> 52) & 0x7c0;
    let (mask, total) = if (576..1472).contains(&bucket)
        && (first >> 52) & 63 <= 22
        && first & ((1 << 30) - 1) == 0
    {
        let (union, squares) = short_trial::<true>(values);
        // OR contains the bits of every exponent. With upper <= M+22,
        // its high five bits match M. Every exponent is then in
        // [M, M+22] or at most M-42, since dropping a high bit costs
        // at least 64. The first value supplies a large term. M and
        // M+22 are strictly inside the ordinary range.
        //
        // Large terms in units of 2^(M+trailing-1075) have fewer
        // than 2^(53-trailing+upper-M) <= 2^23 units in magnitude.
        // Their squares and all sums of at most 64 are exact.
        // Each small square is at most T = 2^(2M-2128), while each
        // large square is at least 2^82 T. Any small subtree is at
        // most 64 T and is absorbed. The serial sum starts with a
        // large term, so only small squares enter the correction.
        // Even 64 T cannot reach a midpoint at least 2^(82-54) T away.
        if short_grid_fits(union, bucket) {
            return Some(squares);
        }
        // Reuse the sums. A full-precision term already rules out
        // the lower-bound proof, so avoid rescanning in that case.
        if union & LOW_BITS != 0 {
            // The first term's bucket supplies the lower bound.
            return ordinary_short_squares(values, true);
        }
        let mut mask = 0u64;
        for &x in values {
            mask |= x.to_bits().wrapping_neg();
        }
        (mask, squares)
    } else {
        short_trial::<false>(values)
    };
    let low = (!mask >> 52) & 0x7ff;
    // A high or non-finite trial total cannot certify the range.
    let exponent = total.to_bits() >> 52;
    if low <= LO_THRESH.to_bits() >> 52 || exponent >= SQUARE_LIMIT {
        return ordinary_short_squares(values, false);
    }
    // Each input is an integer multiple of U = 2^(low + zeros - 1075).
    // The first result reaching 2^53 U^2 cannot round below that power
    // of two, nor can nonnegative additions lower it. A strict bound
    // on the rounded total therefore certifies every partial sum.
    let zeros = u64::from((mask | (1_u64 << 52)).trailing_zeros());
    if exponent >= 2 * (low + zeros) - 1074 {
        return Some(serial_squares(values));
    }
    Some(total)
}

fn dense_norm(values: &[f64]) -> f64 {
    if let Some(squares) = short_squares(values) {
        return squares.sqrt();
    }
    general_norm(values)
}

#[inline(never)]
fn general_norm(values: &[f64]) -> f64 {
    let max_abs = inf_norm(values);
    if !max_abs.is_finite() || max_abs == 0.0 {
        return max_abs;
    }

    norm_from_slice(values, max_abs)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum NormState {
    Zero,
    Finite,
    Inf,
    Nan,
}

#[inline]
fn dd_add_quick(a_hi: f64, a_lo: f64, b_hi: f64, b_lo: f64) -> (f64, f64) {
    let (s, e) = two_sum(a_hi, b_hi);
    two_sum(s, e + a_lo + b_lo)
}

#[inline]
fn decompose_abs_nonzero(abs_bits: u64) -> (i32, u64) {
    let biased = (abs_bits >> 52) as i32;
    if biased > 0 {
        (biased - 1023, abs_bits & MANT_MASK)
    } else {
        let norm_bits = (f64::from_bits(abs_bits) * pow2_f64(54)).to_bits();
        (
            ((norm_bits >> 52) as i32) - 1023 - 54,
            norm_bits & MANT_MASK,
        )
    }
}

/// Streaming overflow- and underflow-safe Euclidean ($\ell_2$) norm accumulator.
///
/// Maintains a dynamically scaled 106-bit sum of squares (LAPACK `dlassq` / Blue-style scaling
/// with exact power-of-two binary exponents) in constant space and zero heap allocations.
///
/// - Empty or all-zero streams finalize to `0.0`.
/// - Any `NaN` input yields `f64::NAN` (taking priority over `±Inf`, matching [`l2_norm`]).
/// - Otherwise, any `±Inf` input or finite sum of squares whose root rounds above `f64::MAX`
///   yields `f64::INFINITY`.
///
/// # Examples
///
/// ```
/// use linearspan_core::norm::{L2NormAccumulator, l2_norm};
///
/// let mut acc = L2NormAccumulator::new();
/// acc.add(3e200);
/// acc.add_slice(&[-4e200]);
/// assert_eq!(acc.finish(), l2_norm(&[3e200, -4e200]));
///
/// let u = f64::from_bits(1);
/// let mut sub = L2NormAccumulator::new();
/// sub.add_slice(&[u, u]);
/// assert_eq!(sub.finish(), l2_norm(&[u, u]));
/// ```
#[derive(Debug, Clone, Copy)]
pub struct L2NormAccumulator {
    scale_exp: i32,
    sum_hi: f64,
    sum_lo: f64,
    state: NormState,
}

impl Default for L2NormAccumulator {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl L2NormAccumulator {
    /// Creates a zero-initialized streaming Euclidean norm accumulator.
    #[inline]
    #[must_use]
    pub const fn new() -> Self {
        Self {
            scale_exp: 0,
            sum_hi: 0.0,
            sum_lo: 0.0,
            state: NormState::Zero,
        }
    }

    /// Resets the accumulator to zero.
    #[inline]
    pub fn reset(&mut self) {
        *self = Self::new();
    }

    #[inline]
    fn renormalize(&mut self) {
        while self.sum_hi >= 16.0 {
            self.sum_hi *= 0.0625;
            self.sum_lo *= 0.0625;
            self.scale_exp += 2;
            if self.scale_exp > 1600 {
                self.state = NormState::Inf;
                return;
            }
        }
    }

    #[inline]
    fn push_scaled_sq(&mut self, term_exp: i32, sq_hi: f64, sq_lo: f64) {
        match self.state {
            NormState::Inf | NormState::Nan => return,
            NormState::Zero => {
                self.scale_exp = term_exp;
                self.sum_hi = sq_hi;
                self.sum_lo = sq_lo;
                self.state = NormState::Finite;
            }
            NormState::Finite => {
                if term_exp > self.scale_exp {
                    let delta = term_exp - self.scale_exp;
                    self.scale_exp = term_exp;
                    if delta > 540 {
                        self.sum_hi = sq_hi;
                        self.sum_lo = sq_lo;
                    } else {
                        let shift = -2 * delta;
                        let old_hi = scale_by_pow2_exp(self.sum_hi, shift);
                        let old_lo = scale_by_pow2_exp(self.sum_lo, shift);
                        (self.sum_hi, self.sum_lo) = dd_add_quick(sq_hi, sq_lo, old_hi, old_lo);
                    }
                } else {
                    let delta = self.scale_exp - term_exp;
                    if delta <= 540 {
                        let shift = -2 * delta;
                        let sub_hi = scale_by_pow2_exp(sq_hi, shift);
                        let sub_lo = scale_by_pow2_exp(sq_lo, shift);
                        (self.sum_hi, self.sum_lo) =
                            dd_add_quick(self.sum_hi, self.sum_lo, sub_hi, sub_lo);
                    }
                }
            }
        }
        self.renormalize();
    }

    /// Incorporates a single component `x` into the scaled sum of squares.
    #[inline]
    pub fn add(&mut self, x: f64) {
        if !x.is_finite() {
            if x.is_nan() {
                self.state = NormState::Nan;
            } else if self.state != NormState::Nan {
                self.state = NormState::Inf;
            }
            return;
        }
        if x == 0.0 || matches!(self.state, NormState::Inf | NormState::Nan) {
            return;
        }
        let abs_bits = x.to_bits() & 0x7fff_ffff_ffff_ffff;
        let (ex, frac) = decompose_abs_nonzero(abs_bits);
        if self.state == NormState::Finite && ex <= self.scale_exp {
            let delta = self.scale_exp - ex;
            if delta <= 510 {
                let y = f64::from_bits((((1023 - delta) as u64) << 52) | frac);
                let (sub_hi, sub_lo) = two_prod(y, y);
                (self.sum_hi, self.sum_lo) = dd_add_quick(self.sum_hi, self.sum_lo, sub_hi, sub_lo);
                self.renormalize();
            }
            return;
        }
        let y = f64::from_bits((1023_u64 << 52) | frac);
        let (sq_hi, sq_lo) = two_prod(y, y);
        self.push_scaled_sq(ex, sq_hi, sq_lo);
    }

    /// Incorporates every component of `xs` into the scaled sum of squares.
    pub fn add_slice(&mut self, xs: &[f64]) {
        for &x in xs {
            self.add(x);
        }
    }

    /// Combines `other` into `self` by rescaling the smaller-exponent partial sum of squares.
    pub fn merge(&mut self, other: Self) {
        if self.state == NormState::Nan || other.state == NormState::Nan {
            self.state = NormState::Nan;
            return;
        }
        if self.state == NormState::Inf || other.state == NormState::Inf {
            self.state = NormState::Inf;
            return;
        }
        if other.state == NormState::Zero {
            return;
        }
        if self.state == NormState::Zero {
            *self = other;
            return;
        }
        let self_first = self.scale_exp > other.scale_exp
            || (self.scale_exp == other.scale_exp
                && (self.sum_hi > other.sum_hi
                    || (self.sum_hi == other.sum_hi && self.sum_lo >= other.sum_lo)));
        let (target_exp, a_hi, a_lo, delta, b_hi, b_lo) = if self_first {
            (
                self.scale_exp,
                self.sum_hi,
                self.sum_lo,
                self.scale_exp - other.scale_exp,
                other.sum_hi,
                other.sum_lo,
            )
        } else {
            (
                other.scale_exp,
                other.sum_hi,
                other.sum_lo,
                other.scale_exp - self.scale_exp,
                self.sum_hi,
                self.sum_lo,
            )
        };
        self.scale_exp = target_exp;
        if delta > 540 {
            self.sum_hi = a_hi;
            self.sum_lo = a_lo;
        } else {
            let shift = -2 * delta;
            let b_s_hi = scale_by_pow2_exp(b_hi, shift);
            let b_s_lo = scale_by_pow2_exp(b_lo, shift);
            (self.sum_hi, self.sum_lo) = dd_add_quick(a_hi, a_lo, b_s_hi, b_s_lo);
        }
        self.renormalize();
    }

    /// Returns the accumulated Euclidean norm without modifying `self`.
    #[must_use]
    pub fn finish(&self) -> f64 {
        match self.state {
            NormState::Nan => return f64::NAN,
            NormState::Inf => return f64::INFINITY,
            NormState::Zero => return 0.0,
            NormState::Finite => {}
        }
        let (mut s_hi, mut s_lo) = two_sum(self.sum_hi, self.sum_lo);
        let mut scale_exp = self.scale_exp;
        let es = pow2_exponent(s_hi);
        let half = es.div_euclid(2);
        if half != 0 {
            let shift = -2 * half;
            s_hi = scale_by_pow2_exp(s_hi, shift);
            s_lo = scale_by_pow2_exp(s_lo, shift);
            scale_exp += half;
        }
        if scale_exp > 1023 {
            return f64::INFINITY;
        }
        if scale_exp < -1075 {
            return 0.0;
        }
        let r0 = s_hi.sqrt();
        let (p_hi, p_lo) = two_prod(r0, r0);
        let rem = (s_hi - p_hi) + (s_lo - p_lo);
        let (r_hi, r_lo) = two_sum(r0, rem / (2.0 * r0));
        if scale_exp <= -1023 {
            let k = scale_exp + 1074;
            let est = scale_by_pow2_exp(r_hi, k) + scale_by_pow2_exp(r_lo, k);
            let q = if est <= 0.0 {
                0_u64
            } else {
                est.floor() as u64
            };
            if q >= (1_u64 << 52) {
                return f64::MIN_POSITIVE;
            }
            let r_mid = scale_by_pow2_exp((2 * q + 1) as f64, -1 - k);
            let (m_hi, m_lo) = two_prod(r_mid, r_mid);
            let diff = (s_hi - m_hi) + (s_lo - m_lo);
            let up = diff > 0.0 || (diff == 0.0 && (q & 1) == 1);
            return f64::from_bits(q + u64::from(up));
        }
        if scale_exp == 1023 && s_hi >= 4.0 - 3.0 * pow2_f64(-52) {
            let diff = (s_hi - MAX_SQ_MID_HI) + (s_lo - MAX_SQ_MID_LO);
            return if diff >= 0.0 { f64::INFINITY } else { f64::MAX };
        }
        scale_by_pow2_exp(r_hi, scale_exp)
    }
}

/// Returns the Chebyshev ($\ell_\infty$) norm $\max_i |x_i|$ of a real vector.
///
/// - An empty slice has norm `0.0`.
/// - Any `NaN` component yields `f64::NAN` (never swallowed by maximum reduction).
/// - Otherwise, any infinite component yields `f64::INFINITY`.
///
/// # Examples
///
/// ```
/// use linearspan_core::norm::inf_norm;
///
/// assert_eq!(inf_norm(&[]), 0.0);
/// assert_eq!(inf_norm(&[-3.0, 7.5, -9.25]), 9.25);
/// assert!(inf_norm(&[1.0, f64::NAN, f64::INFINITY]).is_nan());
/// ```
#[must_use]
pub fn inf_norm(values: &[f64]) -> f64 {
    // Independent peak chains keep long scans vectorizable while preserving NaN priority.
    let mut max_abs = 0.0_f64;
    let mut rest = values;
    if values.len() >= 64 {
        let (chunks, tail) = values.as_chunks::<8>();
        let mut peaks = [0.0; 8];
        let mut clean = true;
        for row in chunks {
            for (peak, v) in peaks.iter_mut().zip(row) {
                let av = v.abs();
                clean &= !v.is_nan();
                if av > *peak {
                    *peak = av;
                }
            }
        }
        if !clean {
            return f64::NAN;
        }
        max_abs = peaks.into_iter().fold(0.0, f64::max);
        rest = tail;
    }
    for &v in rest {
        if v.is_nan() {
            return f64::NAN;
        }
        let a = v.abs();
        if a > max_abs {
            max_abs = a;
        }
    }
    max_abs
}

/// Returns the Manhattan ($\ell_1$) norm $\sum_i |x_i|$ of a real vector.
///
/// Uses compensated summation in the common case with an exact fixed-point replay near
/// rounding midpoints or the overflow boundary so finite sums round once. A norm that rounds
/// above `f64::MAX` returns `f64::INFINITY`.
///
/// This routine is a pure-safe scalar primitive guaranteeing `0`-ULP cross-ISA invariance
/// across all target architectures and SIMD feature configurations by rounding finite sums
/// once via [`ExactAccumulator`] whenever the compensated fast path cannot certify midpoint
/// separation.
///
/// - An empty slice has norm `0.0`.
/// - Any `NaN` component yields `f64::NAN`.
/// - Otherwise, any infinite component yields `f64::INFINITY`.
///
/// # Examples
///
/// ```
/// use linearspan_core::norm::l1_norm;
///
/// assert_eq!(l1_norm(&[]), 0.0);
/// assert_eq!(l1_norm(&[3.0, -4.0, -5.5]), 12.5);
/// assert!(l1_norm(&[f64::INFINITY, f64::NAN]).is_nan());
/// ```
#[must_use]
pub fn l1_norm(values: &[f64]) -> f64 {
    let mut sum = 0.0_f64;
    let mut comp = 0.0_f64;
    let mut saw_inf = false;
    for &v in values {
        if v.is_nan() {
            return f64::NAN;
        }
        let av = v.abs();
        if av.is_infinite() {
            saw_inf = true;
        } else if !saw_inf && av != 0.0 {
            neumaier_add_nonneg(&mut sum, &mut comp, av);
        }
    }
    if saw_inf {
        return f64::INFINITY;
    }
    if sum == 0.0 {
        return 0.0;
    }
    let total = sum + comp;
    if total.is_finite() && total > f64::MIN_POSITIVE {
        let err = (sum - total) + comp;
        let eps = (values.len() + 2) as f64 * f64::EPSILON;
        let bound = 8.0 * eps * eps * total;
        let margin = (total.next_up() - total).min(total - total.next_down());
        if err.abs() + bound < 0.5 * margin {
            return total;
        }
    }
    let mut exact = ExactAccumulator::new();
    for &v in values {
        exact.add(v.abs());
    }
    exact.finalize()
}

/// Computes the Euclidean ($\ell_2$) distance $\|a - b\|_2 = \sqrt{\sum_i (a_i - b_i)^2}$
/// between two equal-length vectors without allocating or overflowing intermediate squares.
///
/// # Examples
///
/// ```
/// use linearspan_core::Error;
/// use linearspan_core::norm::l2_diff_norm;
///
/// assert_eq!(l2_diff_norm(&[0.45e308, 0.6e308], &[-0.45e308, -0.6e308])?, 1.5e308);
/// assert!(matches!(
///     l2_diff_norm(&[f64::MAX], &[-f64::MAX]),
///     Err(Error::NumericalInstability { .. })
/// ));
/// # Ok::<(), Error>(())
/// ```
///
/// # Errors
///
/// Returns [`Error::DimensionMismatch`] if `a.len() != b.len()`,
/// [`Error::NonFiniteInput`] at the earliest non-finite entry in `a` then `b`, or
/// [`Error::NumericalInstability`] if $\|a - b\|_2$ rounds above `f64::MAX`.
pub fn l2_diff_norm(a: &[f64], b: &[f64]) -> Result<f64> {
    if a.len() != b.len() {
        return Err(Error::DimensionMismatch {
            context: "l2_diff_norm".to_owned(),
            expected: a.len(),
            actual: b.len(),
        });
    }
    validate_finite_slice_named("a", a)?;
    validate_finite_slice_named("b", b)?;

    let mut acc = L2NormAccumulator::new();
    for (&ai, &bi) in a.iter().zip(b) {
        if ai == bi {
            continue;
        }
        if ai == 0.0 {
            acc.add(bi);
            continue;
        }
        if bi == 0.0 {
            acc.add(ai);
            continue;
        }
        let e_pair = pow2_exponent(ai).max(pow2_exponent(bi));
        let sa = scale_by_pow2_exp(ai, -e_pair);
        let sb = scale_by_pow2_exp(bi, -e_pair);
        let (d_hi, d_lo) = two_sum(sa, -sb);
        let ed = pow2_exponent(d_hi);
        let nd_hi = scale_by_pow2_exp(d_hi, -ed);
        let nd_lo = scale_by_pow2_exp(d_lo, -ed);
        let (p_hi, p_lo) = two_prod(nd_hi, nd_hi);
        let (c_hi, c_lo) = two_prod(2.0 * nd_hi, nd_lo);
        let (s1, e1) = two_sum(p_hi, c_hi);
        let (s2, e2) = two_sum(s1, p_lo + c_lo + e1);
        let (sq_hi, sq_lo) = two_sum(s2, e2 + nd_lo * nd_lo);
        acc.push_scaled_sq(e_pair + ed, sq_hi, sq_lo);
    }
    let norm = acc.finish();
    if !norm.is_finite() {
        return Err(Error::NumericalInstability {
            detail: "l2_diff_norm overflowed f64::MAX".to_owned(),
        });
    }
    Ok(norm)
}

/// Computes the Chebyshev ($\ell_\infty$) distance $\|a - b\|_\infty = \max_i |a_i - b_i|$
/// between two equal-length vectors without allocating.
///
/// # Errors
///
/// Returns [`Error::DimensionMismatch`] if `a.len() != b.len()`,
/// [`Error::NonFiniteInput`] at the earliest non-finite entry in `a` then `b`, or
/// [`Error::NumericalInstability`] if any coordinate difference $|a_i - b_i|$ overflows
/// `f64::MAX`.
pub fn linf_diff_norm(a: &[f64], b: &[f64]) -> Result<f64> {
    if a.len() != b.len() {
        return Err(Error::DimensionMismatch {
            context: "linf_diff_norm".to_owned(),
            expected: a.len(),
            actual: b.len(),
        });
    }
    validate_finite_slice_named("a", a)?;
    validate_finite_slice_named("b", b)?;

    let mut max_diff = 0.0_f64;
    for (&ai, &bi) in a.iter().zip(b) {
        let diff = (ai - bi).abs();
        if !diff.is_finite() {
            return Err(Error::NumericalInstability {
                detail: "linf_diff_norm coordinate difference overflowed f64::MAX".to_owned(),
            });
        }
        if diff > max_diff {
            max_diff = diff;
        }
    }
    Ok(max_diff)
}

/// Computes the diagonally weighted Euclidean norm $\sqrt{\sum_i w_i x_i^2}$ for non-negative
/// weights $w_i \ge 0$.
///
/// Combines the binary exponents of $w_i$ and $x_i$ before multiplying significands so extreme
/// scales (such as $w_i = 10^{-300}$ with $x_i = 10^{300}$) neither overflow nor underflow
/// spuriously.
///
/// # Examples
///
/// ```
/// use linearspan_core::Error;
/// use linearspan_core::norm::weighted_l2_norm;
///
/// let n = weighted_l2_norm(&[3e200, 4e200], &[1.0, 1.0])?;
/// assert!((n - 5e200).abs() <= 5e200 * f64::EPSILON);
/// assert!(matches!(
///     weighted_l2_norm(&[1.0], &[-1.0]),
///     Err(Error::InvalidInput { .. })
/// ));
/// # Ok::<(), Error>(())
/// ```
///
/// # Errors
///
/// Returns [`Error::DimensionMismatch`] if `values.len() != weights.len()`,
/// [`Error::NonFiniteInput`] at the earliest non-finite entry in `values` then `weights`,
/// [`Error::InvalidInput`] if any weight is negative, or [`Error::NumericalInstability`] if a
/// strictly positive weighted sum of squares overflows `f64::MAX` or underflows to `0.0`.
pub fn weighted_l2_norm(values: &[f64], weights: &[f64]) -> Result<f64> {
    if values.len() != weights.len() {
        return Err(Error::DimensionMismatch {
            context: "weighted_l2_norm".to_owned(),
            expected: values.len(),
            actual: weights.len(),
        });
    }
    validate_finite_slice_named("values", values)?;
    validate_finite_slice_named("weights", weights)?;
    for (index, &w) in weights.iter().enumerate() {
        if w < 0.0 {
            return Err(Error::InvalidInput {
                detail: format!(
                    "weighted_l2_norm weight at index {index} must be non-negative, got {w}"
                ),
            });
        }
    }

    let mut acc = L2NormAccumulator::new();
    let mut has_positive_term = false;
    for (&x, &w) in values.iter().zip(weights) {
        if x == 0.0 || w == 0.0 {
            continue;
        }
        has_positive_term = true;
        let (ex, fx) = decompose_abs_nonzero(x.to_bits() & 0x7fff_ffff_ffff_ffff);
        let (ew, fw) = decompose_abs_nonzero(w.to_bits());
        let total_e = ew + 2 * ex;
        let q = total_e.div_euclid(2);
        let p = total_e.rem_euclid(2);
        let mx = f64::from_bits((1023_u64 << 52) | fx);
        let cw = f64::from_bits(((1023 + p) as u64) << 52 | fw);
        let (x2_hi, x2_lo) = two_prod(mx, mx);
        let (p_hi, p_lo) = two_prod(cw, x2_hi);
        let (term_hi, term_lo) = two_sum(p_hi, cw.mul_add(x2_lo, p_lo));
        acc.push_scaled_sq(q, term_hi, term_lo);
    }
    if !has_positive_term {
        return Ok(0.0);
    }
    let norm = acc.finish();
    if norm == 0.0 || !norm.is_finite() {
        return Err(Error::NumericalInstability {
            detail: "weighted_l2_norm is outside the representable nonzero f64 range".to_owned(),
        });
    }
    Ok(norm)
}

fn checked_col_slice_max_abs(col_slice: &[f64]) -> Result<f64> {
    let mut max_abs = 0.0_f64;
    for (index, &v) in col_slice.iter().enumerate() {
        if !v.is_finite() {
            return Err(Error::NonFiniteInput {
                name: "a".to_owned(),
                index,
            });
        }
        let abs_v = v.abs();
        if abs_v > max_abs {
            max_abs = abs_v;
        }
    }
    Ok(max_abs)
}

fn checked_row_slice_max_abs(a: MatRef<'_, f64>, row_slice: &[f64]) -> Result<f64> {
    let mut max_abs = 0.0_f64;
    for &v in row_slice {
        if !v.is_finite() {
            validate_finite_mat_named("a", a)?;
        }
        let abs_v = v.abs();
        if abs_v > max_abs {
            max_abs = abs_v;
        }
    }
    Ok(max_abs)
}

fn strided_mat_peak(a: MatRef<'_, f64>) -> Result<(usize, usize, usize, bool, f64)> {
    // The physical span can be tiny even when the logical shape
    // overflows. Check it before computing indices or visiting entries.
    let len = a
        .nrows()
        .checked_mul(a.ncols())
        .ok_or_else(|| Error::InvalidInput {
            detail: "matrix element count overflows usize".to_owned(),
        })?;
    let nrows = if a.row_stride() == 0 { 1 } else { a.nrows() };
    let ncols = if a.col_stride() == 0 { 1 } else { a.ncols() };
    let col_outer = a.row_stride() <= a.col_stride();

    let mut max_abs = 0.0_f64;
    if let Some((data, stride)) = a.try_strided_col_major() {
        for j in 0..ncols {
            let start = j * stride;
            for (i, &v) in data[start..start + nrows].iter().enumerate() {
                if !v.is_finite() {
                    return Err(Error::NonFiniteInput {
                        name: "a".to_owned(),
                        index: j * a.nrows() + i,
                    });
                }
                let abs_v = v.abs();
                if abs_v > max_abs {
                    max_abs = abs_v;
                }
            }
        }
    } else if let Some((data, stride)) = a.try_strided_row_major() {
        for i in 0..nrows {
            let start = i * stride;
            for &v in &data[start..start + ncols] {
                if !v.is_finite() {
                    validate_finite_mat_named("a", a)?;
                }
                let abs_v = v.abs();
                if abs_v > max_abs {
                    max_abs = abs_v;
                }
            }
        }
    } else if col_outer {
        for j in 0..ncols {
            for i in 0..nrows {
                let v = a[(i, j)];
                if !v.is_finite() {
                    return Err(Error::NonFiniteInput {
                        name: "a".to_owned(),
                        index: j * a.nrows() + i,
                    });
                }
                let abs_v = v.abs();
                if abs_v > max_abs {
                    max_abs = abs_v;
                }
            }
        }
    } else {
        for i in 0..nrows {
            for j in 0..ncols {
                let v = a[(i, j)];
                if !v.is_finite() {
                    validate_finite_mat_named("a", a)?;
                }
                let abs_v = v.abs();
                if abs_v > max_abs {
                    max_abs = abs_v;
                }
            }
        }
    }
    Ok((len, nrows, ncols, col_outer, max_abs))
}

/// Computes the entrywise maximum magnitude $\max_{i,j} |A_{ij}|$ (LAPACK `dlange('M')`)
/// over a contiguous or strided matrix view without allocating.
///
/// An empty matrix (`nrows == 0` or `ncols == 0`) returns `Ok(0.0)`.
///
/// # Errors
///
/// Returns [`Error::InvalidInput`] if `nrows * ncols` overflows `usize`, or
/// [`Error::NonFiniteInput`] at the earliest column-major index if any entry of `a` is `NaN`
/// or infinite.
pub fn mat_max_abs(a: MatRef<'_, f64>) -> Result<f64> {
    if a.is_empty() {
        return Ok(0.0);
    }
    if let Some(col_slice) = a.try_as_col_major_slice() {
        return checked_col_slice_max_abs(col_slice);
    }
    if let Some(row_slice) = a.try_as_row_major_slice() {
        return checked_row_slice_max_abs(a, row_slice);
    }
    let (_, _, _, _, max_abs) = strided_mat_peak(a)?;
    Ok(max_abs)
}

/// Computes the maximum entrywise symmetry discrepancy $\max_{i < j} |A_{ij} - A_{ji}|$ of a
/// square matrix view without allocating.
///
/// An empty `0 × 0` or `1 × 1` finite matrix returns `Ok(0.0)`.
///
/// # Examples
///
/// ```
/// use linearspan_core::{Error, MatRef};
/// use linearspan_core::norm::max_asymmetry;
///
/// let sym = MatRef::from_row_major_slice(&[0.0, f64::MAX, f64::MAX, 0.0], 2, 2)?;
/// assert_eq!(max_asymmetry(sym)?, 0.0);
///
/// let skew = MatRef::from_row_major_slice(&[0.0, f64::MAX, -f64::MAX, 0.0], 2, 2)?;
/// assert!(matches!(
///     max_asymmetry(skew),
///     Err(Error::NumericalInstability { .. })
/// ));
/// # Ok::<(), Error>(())
/// ```
///
/// # Errors
///
/// Returns [`Error::DimensionMismatch`] if `a` is not square, [`Error::InvalidInput`] if
/// `nrows * ncols` overflows `usize`, [`Error::NonFiniteInput`] at the earliest column-major
/// index if any entry (including the diagonal) is `NaN` or infinite, or
/// [`Error::NumericalInstability`] if $|A_{ij} - A_{ji}|$ overflows `f64::MAX`.
pub fn max_asymmetry(a: MatRef<'_, f64>) -> Result<f64> {
    let n = validate_square_mat(a)?;
    if n == 0 {
        return Ok(0.0);
    }
    validate_finite_mat_named("a", a)?;
    if n == 1 || a.row_stride() == a.col_stride() {
        return Ok(0.0);
    }
    let mut max_diff = 0.0_f64;
    for j in 1..n {
        for i in 0..j {
            let diff = (a[(i, j)] - a[(j, i)]).abs();
            if !diff.is_finite() {
                return Err(Error::NumericalInstability {
                    detail: "max_asymmetry entry difference overflowed f64::MAX".to_owned(),
                });
            }
            if diff > max_diff {
                max_diff = diff;
            }
        }
    }
    Ok(max_diff)
}

/// Computes the Frobenius norm $\|A\|_F = \sqrt{\sum_{i,j} A_{ij}^2}$.
///
/// Contiguous and strided views use the same extreme-scale rounding
/// rules as [`l2_norm`], including subnormals and the overflow boundary.
/// A broadcast row or column contributes once per logical occurrence,
/// even though the input is scanned only once along a zero-stride axis.
///
/// # Examples
///
/// A zero row stride repeats the same two entries in each of four rows.
/// Unlike [`l2_norm`], this function reports a non-finite input as an error.
///
/// ```
/// use linearspan_core::{Error, MatRef, frobenius_norm};
///
/// let a = MatRef::from_strided_slice(&[3., 4.], 4, 2, 0, 1)?;
/// assert_eq!(frobenius_norm(a)?, 10.);
/// let b = MatRef::from_strided_slice(&[3., f64::NAN], 4, 2, 0, 1)?;
/// assert!(matches!(
///     frobenius_norm(b),
///     Err(Error::NonFiniteInput { index: 4, .. })
/// ));
/// # Ok::<(), Error>(())
/// ```
///
/// # Errors
///
/// Returns [`Error::InvalidInput`] if the logical element count overflows
/// `usize`, [`Error::NonFiniteInput`] at the earliest column-major index
/// if any entry of `a` is `NaN` or infinite, or [`Error::NumericalInstability`] if the
/// norm rounds above `f64::MAX`.
pub fn frobenius_norm(a: MatRef<'_, f64>) -> Result<f64> {
    if a.is_empty() {
        return Ok(0.0);
    }

    if let Some(col_slice) = a.try_as_col_major_slice() {
        let max_abs = checked_col_slice_max_abs(col_slice)?;
        if max_abs == 0.0 {
            return Ok(0.0);
        }
        return finite_frobenius(norm_from_slice(col_slice, max_abs));
    }

    if let Some(row_slice) = a.try_as_row_major_slice() {
        let max_abs = checked_row_slice_max_abs(a, row_slice)?;
        if max_abs == 0.0 {
            return Ok(0.0);
        }
        return finite_frobenius(norm_from_slice(row_slice, max_abs));
    }

    let (len, nrows, ncols, col_outer, max_abs) = strided_mat_peak(a)?;

    if max_abs == 0.0 {
        return Ok(0.0);
    }

    let stored = nrows * ncols;
    if stored != len || max_abs <= LO_THRESH || max_abs >= HI_THRESH {
        let entries = (0..ncols).flat_map(move |j| (0..nrows).map(move |i| a[(i, j)]));
        let norm = if stored == len {
            norm_from_squares(entries.take(stored), max_abs)
        } else {
            exact_square_root(entries, len / stored)
        };
        return finite_frobenius(norm);
    }

    let mut sum = 0.0_f64;
    let mut comp = 0.0_f64;
    if col_outer {
        for j in 0..ncols {
            for i in 0..nrows {
                let s = a[(i, j)];
                neumaier_add_nonneg(&mut sum, &mut comp, s * s);
            }
        }
    } else {
        for i in 0..nrows {
            for j in 0..ncols {
                let s = a[(i, j)];
                neumaier_add_nonneg(&mut sum, &mut comp, s * s);
            }
        }
    }

    Ok((sum + comp).sqrt())
}

fn finite_frobenius(res: f64) -> Result<f64> {
    if res.is_finite() {
        Ok(res)
    } else {
        Err(Error::NumericalInstability {
            detail: "frobenius_norm overflowed f64::MAX".to_owned(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::{
        L2NormAccumulator, exact_pow2_scale, frobenius_norm, inf_norm, l1_norm, l2_diff_norm,
        l2_norm, linf_diff_norm, mat_max_abs, max_asymmetry, pow2_exponent, pow2_f64,
        scale_by_pow2_exp, weighted_l2_norm,
    };
    use crate::{Error, Mat, MatRef};

    #[test]
    fn pow2_exponent_helpers_cover_subnormals_and_max_range() {
        let min_sub = f64::from_bits(1);
        assert_eq!(pow2_exponent(min_sub), -1074);
        assert_eq!(pow2_exponent(f64::MIN_POSITIVE), -1022);
        assert_eq!(pow2_exponent(1.0), 0);
        assert_eq!(pow2_exponent(3.75), 1);
        assert_eq!(pow2_exponent(f64::MAX), 1023);

        assert_eq!(scale_by_pow2_exp(min_sub, 1074), 1.0);
        assert_eq!(scale_by_pow2_exp(1.0, -1074), min_sub);
        // Exact oracle: biased exponent 2023, significand 1.5. Calling
        // powi to undo the scale would introduce an unrelated rounding.
        assert_eq!(
            scale_by_pow2_exp(1.5, 1000).to_bits(),
            0x7e78_0000_0000_0000
        );
        assert_eq!(scale_by_pow2_exp(f64::MAX, -2097), f64::from_bits(2));
        assert!(scale_by_pow2_exp(1.0, 2000).is_infinite());
        assert_eq!(
            scale_by_pow2_exp(-1.0, -2500).to_bits(),
            (-0.0_f64).to_bits()
        );

        // Single-rounding subnormal entry regression: no double-rounding at target = -1025.
        let v_sr = f64::from_bits(0.5_f64.to_bits() + 11);
        assert_eq!(
            scale_by_pow2_exp(v_sr, -1024).to_bits(),
            0x0002_0000_0000_0001_u64
        );
        // Exact tie-to-even at target = -1075.
        assert_eq!(scale_by_pow2_exp(1.0, -1075), 0.0);
        assert_eq!(
            scale_by_pow2_exp(1.0 + f64::EPSILON, -1075),
            f64::from_bits(1)
        );
    }

    #[test]
    fn exponent_and_scaling_cover_the_full_exponent_range() {
        for v in [-0.0, 0.0, f64::NAN, f64::NEG_INFINITY, f64::INFINITY] {
            assert_eq!(pow2_exponent(v), 0);
            assert_eq!(scale_by_pow2_exp(v, -1).to_bits(), v.to_bits());
        }
        for e in -1074..=1023 {
            let value = scale_by_pow2_exp(-1.0, e);
            assert_eq!(pow2_exponent(value), e);
            assert_eq!(exact_pow2_scale(value), -value);
            assert_eq!(scale_by_pow2_exp(value, -e), -1.0);
        }
        assert_eq!(
            scale_by_pow2_exp(f64::from_bits(1), i32::MAX),
            f64::INFINITY
        );
        assert_eq!(
            scale_by_pow2_exp(-f64::MAX, i32::MIN).to_bits(),
            (-0.0_f64).to_bits()
        );
    }

    #[test]
    fn exact_pow2_scale_normals_and_subnormals() {
        assert_eq!(exact_pow2_scale(0.0), 1.0);
        assert_eq!(exact_pow2_scale(f64::NAN), 1.0);
        assert_eq!(exact_pow2_scale(f64::INFINITY), 1.0);
        assert_eq!(exact_pow2_scale(3.75), 2.0);
        assert_eq!(exact_pow2_scale(-0.75), 0.5);
        let min_sub = f64::from_bits(1);
        assert_eq!(exact_pow2_scale(min_sub), min_sub);
        assert_eq!(exact_pow2_scale(f64::from_bits(3)), f64::from_bits(2));
    }

    #[test]
    fn l2_norm_finite_vectors() {
        assert_eq!(l2_norm(&[]), 0.0);
        assert_eq!(l2_norm(&[-0.0, 0.0]), 0.0);
        assert_eq!(l2_norm(&[-7.0]), 7.0);
        assert_eq!(l2_norm(&[3.0, 4.0, -12.0]), 13.0);
    }

    #[test]
    fn l2_norm_extreme_scales_subnormals_and_exact_max_boundary() {
        for scale in [1e-308, 1e-200, 1e200, 1e307] {
            let norm = l2_norm(&[3.0 * scale, -4.0 * scale]);
            assert!((norm / (5.0 * scale) - 1.0).abs() <= 4.0 * f64::EPSILON);
        }
        let min_sub = f64::from_bits(1);
        assert_eq!(l2_norm(&[min_sub, min_sub]), min_sub);
        assert_eq!(l2_norm(&[min_sub, min_sub, min_sub]), f64::from_bits(2));

        // A borderline sum of two squares rounds to the largest finite value.
        let bx = 1.447_252_578_929_594e308_f64;
        let by = 1.066_377_315_921_873_6e308_f64;
        assert_eq!(l2_norm(&[bx, by]), f64::MAX);

        let b_below = pow2_f64(997);
        let b_above = pow2_f64(998);
        assert_eq!(l2_norm(&[f64::MAX, b_below]), f64::MAX);
        assert!(l2_norm(&[f64::MAX, b_above]).is_infinite());
        assert!(l2_norm(&[1.5e308, 1.5e308]).is_infinite());
    }

    #[test]
    fn subnormal_length_retains_the_term_beyond_the_midpoint() {
        // In units of the minimum subnormal, let h = 2^30.
        // (h+1/2)^2 = h^2 + h + 1/4 lies between these two sums.
        let h = 1_u64 << 30;
        let mut v = [h, 1 << 15, 0].map(f64::from_bits);
        for last in [0, 1] {
            v[2] = -f64::from_bits(last);
            let expected = h + last;
            assert_eq!(l2_norm(&v).to_bits(), expected);
            let storage = [v[0], f64::NAN, v[1], f64::NAN, v[2]];
            let a = MatRef::from_strided_slice(&storage, 3, 1, 2, 5).unwrap();
            for view in [
                a,
                a.transpose(),
                MatRef::from_col_major_slice(&v, 1, 3).unwrap(),
            ] {
                assert_eq!(frobenius_norm(view).unwrap().to_bits(), expected);
            }
        }
    }

    #[test]
    fn large_norm_rounds_a_pythagorean_midpoint_only_once() {
        // 5*k is odd and has 54 bits, so the exact norm is halfway.
        // A nonzero last component breaks the tie even at exponent -1074.
        for k in [(1_u64 << 51) - 3, (1 << 51) - 1] {
            let scale = pow2_f64(970);
            let x = (3 * k) as f64 * scale;
            let y = (4 * k) as f64 * scale;
            let floor = (5 * k) >> 1;
            let lower = floor as f64 * pow2_f64(971);
            let nearest = if floor & 1 == 0 {
                lower
            } else {
                lower.next_up()
            };
            assert_eq!(l2_norm(&[x, -y]), nearest);
            assert_eq!(l2_norm(&[x, -y, f64::from_bits(1)]), lower.next_up());
        }
    }

    #[test]
    fn overflow_rounding_keeps_squares_lost_by_common_scaling() {
        // For M = f64::MAX and T = M + 2^970,
        // T^2 - M^2 = (2^1995 - 2^1942) + 2^1940.
        // Use 3*4^k = 4^(k+1) - 4^k to leave a gap of 2^126.
        let mut values = vec![f64::MAX, pow2_f64(997)];
        for k in (63..970).chain(971..997) {
            values.extend([pow2_f64(k); 3]);
        }
        // The squares of the four final terms would each round
        // to zero after scaling the components by 2^-600.
        values.extend([pow2_f64(62); 3]);
        assert_eq!(l2_norm(&values), f64::MAX);
        values.push(pow2_f64(62));
        assert_eq!(l2_norm(&values), f64::INFINITY);
        values.push(f64::from_bits(1));
        let input = MatRef::from_col_major_slice(&values, values.len(), 1).unwrap();
        assert!(matches!(
            frobenius_norm(input),
            Err(Error::NumericalInstability { .. })
        ));
    }

    #[test]
    fn striped_norm_matches_serial_compensation_even_at_rounding_midpoints() {
        let mut x = [0.; 128];
        x[0] = 1.;
        x[1] = pow2_f64(-27);
        x[2] = pow2_f64(-27);
        assert_eq!(super::striped_squares(&x), None);
        assert_eq!(l2_norm(&x), 1.);
        x[2] = 0.;
        x[1] = pow2_f64(-28);
        assert_eq!(super::striped_squares(&x), Some(1.));
        let mut seed = 0x81234abcu64;
        for len in [127, 128, 129, 130, 131, 257, 8191, 50000] {
            if cfg!(miri) && len > 257 {
                continue;
            }
            for shift in [-449, 0, 448] {
                let mut v = vec![0.; len];
                let mut sum = 0.;
                let mut comp = 0.;
                for (j, x) in v.iter_mut().enumerate() {
                    seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                    let exp = shift - ((seed >> 56) as i32 % (1 + (j % 49) as i32));
                    *x = f64::from_bits(pow2_f64(exp).to_bits() | (seed & ((1 << 52) - 1)));
                    super::neumaier_add_nonneg(&mut sum, &mut comp, *x * *x);
                }
                assert_eq!(l2_norm(&v).to_bits(), (sum + comp).sqrt().to_bits());
                if let Some(sq) = super::striped_squares(&v) {
                    assert_eq!(sq.to_bits(), (sum + comp).to_bits());
                }
            }
        }
    }

    #[test]
    fn exact_squares_keep_both_lanes_and_every_short_tail() {
        // Include powers of two with no stored fraction bits. The
        // implicit one limits the shared shift to 52 places.
        for n in 8..=64 {
            let scale = pow2_f64(-299);
            let mut a = [scale; 64];
            a[n - 1] = -0.0;
            let expected = (n - 1) as f64 * pow2_f64(-598);
            assert_eq!(super::short_squares(&a[..n]), Some(expected));

            let mut sum = 0_u64;
            for (i, slot) in a[..n].iter_mut().enumerate() {
                let digit = (1 << 23) - 1 - i as u64;
                *slot = digit as f64 * if i % 2 == 0 { scale } else { -scale };
                sum += digit * digit;
            }
            let expected = sum as f64 * pow2_f64(-598);
            assert_eq!(super::short_squares(&a[..n]), Some(expected));
            assert_eq!(l2_norm(&a[..n]).to_bits(), expected.sqrt().to_bits());
        }
    }

    #[test]
    fn short_squares_handle_shared_units_and_outliers() {
        const M: u64 = (1 << 23) - 1;
        for n in [8, 9, 15, 16, 17, 31, 32, 63, 64] {
            for shift in [-300, 0, 300] {
                let x = M as f64 * pow2_f64(shift);
                let mut data = [x; 64];
                data[0] = -0.;
                data[n - 1] = -x;
                let input = &data[..n];
                let exact = ((n as u64 - 1) * M * M) as f64 * pow2_f64(2 * shift);
                assert_eq!(super::short_squares(input), Some(exact));
                assert_eq!(l2_norm(input).to_bits(), exact.sqrt().to_bits());
            }
        }
        assert_eq!(super::short_squares(&[-0.; 64]), Some(0.));
        assert!(super::short_squares(&[1.; 7]).is_none());
        assert!(super::short_squares(&[1.; 65]).is_none());
        for x in [
            (M + 2) as f64,
            pow2_f64(-30),
            super::HI_THRESH,
            super::LO_THRESH,
            f64::from_bits(1),
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::NAN,
        ] {
            let mut data = [1.; 17];
            data[16] = x;
            if x.is_finite() && x.abs() < super::HI_THRESH {
                assert_eq!(
                    super::short_squares(&data),
                    Some(super::serial_squares(&data))
                );
            } else {
                assert!(super::short_squares(&data).is_none());
            }
        }
    }

    #[test]
    fn short_grid_checks_exponent_and_fraction_boundaries() {
        for bucket in [576_u64, 1408] {
            let large = f64::from_bits(bucket << 52);
            let upper = bucket + 22;
            // The closest possible missing high bit is 64 for the
            // first bucket and 128 for the second.
            let gap = if bucket == 576 { 64 } else { 128 };
            for (bits, accepted) in [
                (upper << 52, true),
                ((upper - gap) << 52, true),
                ((upper - 64) << 52, bucket == 576),
                (1 << 30, true),
                (1 << 29, false),
                ((bucket + 23) << 52, false),
            ] {
                let mut values = [-f64::from_bits(bits); 64];
                values[0] = large;
                let (union, squares) = super::short_trial::<true>(&values);
                assert_eq!(super::short_grid_fits(union, bucket), accepted);
                let expected = super::serial_squares(&values);
                if accepted {
                    assert_eq!(squares, expected);
                }
                assert_eq!(super::short_squares(&values), Some(expected));
                assert_eq!(l2_norm(&values), expected.sqrt());
            }
        }
        // A grid alone cannot establish that magnitudes are ordinary.
        let mut values = [pow2_f64(449); 8];
        values[7] = pow2_f64(450);
        assert_eq!(super::short_squares(&values), None);
    }

    #[test]
    fn short_norm_absorbs_separated_scales_even_with_serial_corrections() {
        // The largest permitted exponent for a small term, and
        // the smallest large term, in three exponent ranges.
        for biased in [576, 1088, 1344] {
            let large = pow2_f64(biased - 1023);
            let small = -pow2_f64(biased - 1023 - 42);
            for n in 8..=64 {
                let mut values = [small; 64];
                let data = &mut values[..n];
                for position in [0, n / 2, n - 1] {
                    data[position] = large;
                    let expected = large * large;
                    assert_eq!(super::serial_squares(data), expected);
                    assert_eq!(super::short_squares(data), Some(expected));
                    assert_eq!(l2_norm(data), large);
                    data[position] = small;
                }
            }
        }
    }

    #[test]
    fn short_norm_replays_inexact_trial_with_matching_exponents() {
        // Identical exponents alone do not certify the sums. With
        // 25-bit coefficients the two-lane trial misses by one ULP.
        let mut data = [0.; 64];
        let mut exact = 0_u64;
        for (i, x) in data.iter_mut().enumerate() {
            let coefficient = (1_u64 << 25) - 1 - (i % 5) as u64;
            *x = coefficient as f64 * pow2_f64(-23);
            exact += coefficient * coefficient;
        }
        let expected = exact as f64 * pow2_f64(-46);
        assert_ne!(super::short_trial::<true>(&data).1, expected);
        assert_eq!(super::serial_squares(&data), expected);
        assert_eq!(super::short_squares(&data), Some(expected));
        assert_eq!(l2_norm(&data), expected.sqrt());
    }

    #[test]
    fn short_norm_skips_signed_zeros_before_every_tail() {
        for start in 0..64 {
            let mut data = [-0.; 64];
            for (i, slot) in data[start..].iter_mut().enumerate() {
                *slot = if i % 4 == 0 { -1. } else { pow2_f64(-27) };
            }
            for first in [1., 1.0_f64.next_up()] {
                data[start] = first;
                let expected = super::serial_squares(&data);
                assert_eq!(super::short_squares(&data), Some(expected));
                assert_eq!(l2_norm(&data).to_bits(), expected.sqrt().to_bits());
            }
            // The first nonzero value may itself need the exact path.
            data.fill(-0.);
            data[start] = -f64::from_bits(1);
            assert_eq!(l2_norm(&data).to_bits(), 1);
        }
    }

    #[test]
    fn exact_individual_squares_do_not_certify_their_sum() {
        // These integer squares are all exact. A grouped sum would round
        // to ...592 instead of ...588, changing the square root by one ulp.
        let p = (1_u64 << 26) + 1;
        let exact = 4 * p * p + (p + 2) * (p + 2);
        for shift in [-300, 0, 300] {
            let x = [0, p, p, p, p, p + 2, 0, 0].map(|v| v as f64 * pow2_f64(shift));
            let expected = exact as f64 * pow2_f64(2 * shift);
            assert_eq!(super::short_squares(&x), Some(expected));
            assert_eq!(l2_norm(&x).to_bits(), expected.sqrt().to_bits());
        }
    }

    #[test]
    fn a_large_square_sum_can_still_have_an_ordinary_peak() {
        for peak in [super::HI_THRESH.next_down(), 0.75 * super::HI_THRESH] {
            let mut x = [0.; 8];
            x[0] = peak;
            x[7] = -peak;
            let expected = 2. * (peak * peak);
            assert!(expected >= super::HI_THRESH * super::HI_THRESH);
            assert_eq!(super::short_squares(&x), Some(expected));
            assert_eq!(l2_norm(&x).to_bits(), expected.sqrt().to_bits());
        }
    }

    #[test]
    fn short_squares_preserve_serial_rounding_and_peak_boundaries() {
        for n in 8..=64 {
            for k in [0, 1, 2, n / 2, n - 1] {
                let mut x = [-0.; 64];
                x[k] = 1.;
                x[(k + 1) % n] = pow2_f64(-27);
                x[(k + 2) % n] = pow2_f64(-27);
                // A third small square moves the rounded sum past the midpoint.
                x[(k + 3) % n] = pow2_f64(-27);
                assert_eq!(super::short_squares(&x[..n]), Some(1.0_f64.next_up()));
                x[(k + 1) % n] = 2.0_f64.next_up();
                let expected = super::serial_squares(&x[..n]);
                assert_eq!(super::short_squares(&x[..n]), Some(expected));
                assert_eq!(l2_norm(&x[..n]).to_bits(), expected.sqrt().to_bits());
            }
            for peak in [
                super::LO_THRESH,
                super::LO_THRESH.next_up(),
                super::HI_THRESH.next_down(),
                super::HI_THRESH,
                f64::from_bits(1),
                f64::INFINITY,
                f64::NEG_INFINITY,
                f64::NAN,
            ] {
                let mut x = [-0.; 64];
                x[n - 1] = peak;
                if peak > super::LO_THRESH && peak < super::HI_THRESH {
                    assert_eq!(super::short_squares(&x[..n]), Some(peak * peak));
                } else {
                    assert_eq!(super::short_squares(&x[..n]), None);
                }
            }
            let mut x = [-0.; 64];
            // A full-precision leading value proves only the lower
            // bound. A later extreme must invalidate the trial sum.
            x[0] = super::LO_THRESH.next_up();
            x[n - 1] = super::HI_THRESH.next_down();
            assert_eq!(
                super::short_squares(&x[..n]),
                Some(super::serial_squares(&x[..n]))
            );
            for tail in [super::HI_THRESH, f64::MAX, f64::INFINITY, f64::NAN] {
                x[n - 1] = tail;
                assert!(super::short_squares(&x[..n]).is_none());
            }
            x[0] = f64::MAX;
            x[n - 1] = pow2_f64(997);
            assert_eq!(l2_norm(&x[..n]), f64::MAX);
            x[n - 1] = pow2_f64(998);
            assert_eq!(l2_norm(&x[..n]), f64::INFINITY);
            x[0] = f64::NEG_INFINITY;
            x[n - 1] = f64::NAN;
            assert!(l2_norm(&x[..n]).is_nan());
        }
    }

    #[test]
    fn compact_norm_preserves_dense_rounding_overflow_and_nan_priority() {
        let mut values = [-0.; 1027];
        for i in [0, 1, 3, 7, 31, 64, 125, 126, 127, 128, 129] {
            for j in 0..i {
                values[j * 7 + 96] = if j == 0 { 1. } else { pow2_f64(-27) };
            }
            for len in [1024, 1025, 1026, 1027] {
                let v = &values[..len];
                assert_eq!(l2_norm(v).to_bits(), super::dense_norm(v).to_bits());
                assert_eq!(super::compact_norm(v).is_some(), i <= 128);
            }
        }
        assert!(super::compact_norm(&[1.; 1024]).is_none());
        // The first 128 entries fit but the nonzero scalar tail does not.
        values[128 * 7 + 96] = -0.;
        values[1026] = 1.;
        assert!(super::compact_norm(&values).is_none());
        assert_eq!(
            l2_norm(&values).to_bits(),
            super::dense_norm(&values).to_bits()
        );
        for (x, y) in [
            (3., -4.),
            (f64::from_bits(1), -f64::from_bits(1)),
            (f64::MAX, pow2_f64(997)),
            (f64::MAX, pow2_f64(998)),
            (f64::NEG_INFINITY, 0.),
        ] {
            values.fill(-0.);
            values[31] = x;
            values[1026] = y;
            assert_eq!(
                l2_norm(&values).to_bits(),
                super::dense_norm(&values).to_bits()
            );
        }
        values[1026] = f64::NAN;
        assert!(l2_norm(&values).is_nan());
    }

    #[test]
    fn l2_norm_peak_lanes_and_remainder_preserve_scaling_and_nan_priority() {
        for n in 63..=71 {
            let mut x = vec![-0.0; n];
            assert_eq!(l2_norm(&x).to_bits(), 0);
            for k in n - 8..n {
                for scale in [f64::from_bits(1), pow2_f64(990)] {
                    x[0] = -3.0 * scale;
                    x[k] = 4.0 * scale;
                    assert_eq!(l2_norm(&x), 5.0 * scale);
                }
                x[0] = f64::NEG_INFINITY;
                assert_eq!(l2_norm(&x), f64::INFINITY);
                x[k] = f64::NAN;
                assert!(l2_norm(&x).is_nan());
                x[k] = 0.0;
            }
        }
    }

    #[test]
    fn l2_norm_non_finite_components() {
        assert_eq!(l2_norm(&[1.0, f64::NEG_INFINITY]), f64::INFINITY);
        assert!(l2_norm(&[f64::NAN, f64::INFINITY]).is_nan());
        assert!(l2_norm(&[f64::INFINITY, f64::NAN]).is_nan());
    }

    #[test]
    fn broadcast_frobenius_uses_logical_multiplicity_and_index() {
        let invalid = MatRef::from_strided_slice(&[f64::NAN], usize::MAX, 2, 0, 0).unwrap();
        assert!(matches!(
            frobenius_norm(invalid),
            Err(Error::InvalidInput { .. })
        ));
        let n = 1 << (usize::BITS - 2);
        let a = MatRef::from_strided_slice(&[3., f64::NAN, -4.], 2, n, 2, 0).unwrap();
        let expected = 5. * pow2_f64(usize::BITS as i32 / 2 - 1);
        assert_eq!(frobenius_norm(a).unwrap(), expected);
        assert_eq!(frobenius_norm(a.transpose()).unwrap(), expected);
        let bad = MatRef::from_strided_slice(&[3., f64::INFINITY], n, 2, 0, 1).unwrap();
        assert_eq!(
            frobenius_norm(bad),
            Err(Error::NonFiniteInput {
                name: "a".to_owned(),
                index: n
            })
        );
        let huge = MatRef::from_strided_slice(&[f64::MAX], usize::MAX, 1, 0, 0).unwrap();
        assert!(matches!(
            frobenius_norm(huge),
            Err(Error::NumericalInstability { .. })
        ));
    }

    #[test]
    #[cfg(target_pointer_width = "64")]
    fn broadcast_count_keeps_the_low_bit_above_two_to_the_53() {
        let h = 1_usize << 30;
        let tiny = [f64::from_bits(1)];
        for last in [0, 1] {
            let copies = h * h + h + last;
            let a = MatRef::from_strided_slice(&tiny, 1, copies, 0, 0).unwrap();
            assert_eq!(frobenius_norm(a).unwrap().to_bits(), (h + last) as u64);
        }
    }

    #[test]
    fn frobenius_norm_unit_stride_strided_extreme_scales_and_errors() {
        // Empty and zero matrices.
        let empty = MatRef::<f64>::from_col_major_slice(&[], 0, 3).unwrap();
        assert_eq!(frobenius_norm(empty).unwrap(), 0.0);
        let zeros = Mat::<f64>::zeros(3, 3);
        assert_eq!(frobenius_norm(zeros.as_ref()).unwrap(), 0.0);

        // Exact parity across col-major, row-major, and strided submatrix views.
        let cm = Mat::from_fn(2, 3, |i, j| (i * 3 + j + 1) as f64);
        let rm = cm.to_row_major();
        let expected = 91.0_f64.sqrt();
        assert!((frobenius_norm(cm.as_ref()).unwrap() - expected).abs() <= 4.0 * f64::EPSILON);
        assert!((frobenius_norm(rm.as_ref()).unwrap() - expected).abs() <= 4.0 * f64::EPSILON);

        // Strided 2x2 submatrix extracted from a 4x4 padded matrix (both orientations).
        let big = Mat::from_fn(4, 4, |i, j| {
            if (1..3).contains(&i) && (1..3).contains(&j) {
                match (i - 1, j - 1) {
                    (0, 0) => 3.0,
                    (1, 0) => 4.0,
                    (0, 1) => 12.0,
                    _ => 0.0,
                }
            } else {
                // Non-finite outside submatrix must NOT poison submatrix norm.
                f64::NAN
            }
        });
        let sub_cm = big.as_ref().submatrix(1, 1, 2, 2).unwrap();
        assert!((frobenius_norm(sub_cm).unwrap() - 13.0).abs() <= 4.0 * f64::EPSILON);
        let sub_t = sub_cm.transpose();
        assert!((frobenius_norm(sub_t).unwrap() - 13.0).abs() <= 4.0 * f64::EPSILON);

        // Extreme scales (`1e-308`, subnormals, `1e307`, and exact `f64::MAX` boundary).
        let min_sub = f64::from_bits(1);
        let sub_mat = Mat::from_row_major_slice(&[min_sub, min_sub, min_sub, 0.0], 2, 2).unwrap();
        assert_eq!(frobenius_norm(sub_mat.as_ref()).unwrap(), f64::from_bits(2));

        let scale = 1e-308_f64;
        let tiny_mat =
            Mat::from_col_major_slice(&[3.0 * scale, -4.0 * scale, 0.0, 0.0], 2, 2).unwrap();
        let tiny_n = frobenius_norm(tiny_mat.as_ref()).unwrap();
        assert!((tiny_n / (5.0 * scale) - 1.0).abs() <= 4.0 * f64::EPSILON);

        let bx = 1.447_252_578_929_594e308_f64;
        let by = 1.066_377_315_921_873_6e308_f64;
        let mut padded_max = Mat::<f64>::zeros(3, 3);
        padded_max[(1, 1)] = bx;
        padded_max[(2, 2)] = by;
        let strided_max = padded_max.as_ref().submatrix(1, 1, 2, 2).unwrap();
        assert_eq!(frobenius_norm(strided_max).unwrap(), f64::MAX);

        // Genuine overflow fails closed with NumericalInstability.
        let overflow_mat = Mat::from_col_major_slice(&[1.5e308, 1.5e308, 0.0, 0.0], 2, 2).unwrap();
        assert!(matches!(
            frobenius_norm(overflow_mat.as_ref()),
            Err(Error::NumericalInstability { .. })
        ));

        // Non-finite input fails with deterministic column-major linear index regardless of layout.
        let row_bad =
            Mat::from_row_major_slice(&[1.0, f64::NAN, f64::INFINITY, 4.0], 2, 2).unwrap();
        assert_eq!(
            frobenius_norm(row_bad.as_ref()),
            Err(Error::NonFiniteInput {
                name: "a".to_owned(),
                index: 1,
            })
        );

        // Non-unit-stride row-outer view also reports deterministic column-major index on error.
        let strided_buf = [
            1.0,
            0.0,
            f64::NAN,
            0.0,
            0.0,
            0.0,
            f64::INFINITY,
            0.0,
            4.0,
            0.0,
            0.0,
            0.0,
        ];
        let strided_bad = MatRef::from_strided_slice(&strided_buf, 2, 2, 6, 2).unwrap();
        assert_eq!(
            frobenius_norm(strided_bad),
            Err(Error::NonFiniteInput {
                name: "a".to_owned(),
                index: 1,
            })
        );
    }

    #[test]
    fn l2_norm_accumulator_streaming_subnormals_merge_and_non_finite() {
        let mut acc = L2NormAccumulator::default();
        assert_eq!(acc.finish().to_bits(), 0.0_f64.to_bits());
        acc.add(-0.0);
        acc.add(0.0);
        assert_eq!(acc.finish().to_bits(), 0.0_f64.to_bits());

        // Extreme scale streaming: [3e200] + [-4e200] -> exact parity with l2_norm (~5e200).
        acc.reset();
        acc.add(3e200);
        acc.add_slice(&[-4e200]);
        assert_eq!(acc.finish().to_bits(), l2_norm(&[3e200, -4e200]).to_bits());
        assert!((acc.finish() - 5e200).abs() <= 5e200 * f64::EPSILON);

        // Subnormal parity and single-rounded subnormal midpoints.
        let min_sub = f64::from_bits(1);
        acc.reset();
        acc.add(min_sub);
        acc.add(min_sub);
        assert_eq!(
            acc.finish().to_bits(),
            l2_norm(&[min_sub, min_sub]).to_bits()
        );
        acc.add(min_sub);
        assert_eq!(
            acc.finish().to_bits(),
            l2_norm(&[min_sub, min_sub, min_sub]).to_bits()
        );

        for h in [1_u64 << 30, (1_u64 << 30) + 1] {
            for last in [0_u64, 1] {
                let v = [
                    f64::from_bits(h),
                    f64::from_bits(1 << 15),
                    -f64::from_bits(last),
                ];
                let mut sub_acc = L2NormAccumulator::new();
                sub_acc.add_slice(&v);
                assert_eq!(sub_acc.finish().to_bits(), l2_norm(&v).to_bits());
            }
        }
        let max_sub = f64::from_bits((1_u64 << 52) - 1);
        let mut carry_acc = L2NormAccumulator::new();
        carry_acc.add_slice(&[max_sub, f64::from_bits(1 << 26)]);
        assert_eq!(carry_acc.finish(), f64::MIN_POSITIVE);

        // Near-MAX boundaries and repeated MAX renormalization without double-double NaN.
        let bx = 1.447_252_578_929_594e308_f64;
        let by = 1.066_377_315_921_873_6e308_f64;
        let mut max_acc = L2NormAccumulator::new();
        max_acc.add_slice(&[bx, by]);
        assert_eq!(max_acc.finish(), f64::MAX);

        max_acc.reset();
        max_acc.add_slice(&[f64::MAX, pow2_f64(997)]);
        assert_eq!(max_acc.finish(), f64::MAX);
        max_acc.reset();
        max_acc.add_slice(&[f64::MAX, pow2_f64(998)]);
        assert_eq!(max_acc.finish(), f64::INFINITY);

        max_acc.reset();
        for _ in 0..32 {
            max_acc.add(f64::MAX);
        }
        assert_eq!(max_acc.finish(), f64::INFINITY);
        max_acc.add(f64::NAN);
        assert!(max_acc.finish().is_nan());

        // Merge commutativity and associativity across disparate scales.
        let mut a = L2NormAccumulator::new();
        let mut b = L2NormAccumulator::new();
        let mut c = L2NormAccumulator::new();
        a.add_slice(&[1e-300, -2e-300]);
        b.add_slice(&[3.0, -4.0]);
        c.add_slice(&[3e300, 4e300]);

        let mut ab = a;
        ab.merge(b);
        let mut ba = b;
        ba.merge(a);
        assert_eq!(ab.finish().to_bits(), ba.finish().to_bits());

        let mut abc_left = ab;
        abc_left.merge(c);
        let mut bc = b;
        bc.merge(c);
        let mut abc_right = a;
        abc_right.merge(bc);
        assert!((abc_left.finish() - abc_right.finish()).abs() <= abc_left.finish() * f64::EPSILON);

        let mut zero_acc = L2NormAccumulator::new();
        zero_acc.merge(b);
        assert_eq!(zero_acc.finish(), 5.0);
        zero_acc.merge(L2NormAccumulator::new());
        assert_eq!(zero_acc.finish(), 5.0);

        // Self-merge growth saturates cleanly to +Inf without exponent overflow.
        let mut grow = L2NormAccumulator::new();
        grow.add(1e300);
        for _ in 0..80 {
            let copy = grow;
            grow.merge(copy);
        }
        assert_eq!(grow.finish(), f64::INFINITY);

        // NaN > Inf priority across add and merge, plus reset recovery.
        let mut inf_acc = L2NormAccumulator::new();
        inf_acc.add(f64::NEG_INFINITY);
        assert_eq!(inf_acc.finish(), f64::INFINITY);
        let mut nan_acc = L2NormAccumulator::new();
        nan_acc.add(f64::NAN);
        let mut m1 = inf_acc;
        m1.merge(nan_acc);
        assert!(m1.finish().is_nan());
        let mut m2 = nan_acc;
        m2.merge(inf_acc);
        assert!(m2.finish().is_nan());
        m2.reset();
        assert_eq!(m2.finish(), 0.0);
    }

    #[test]
    fn l1_and_inf_norms_cover_empty_lanes_overflow_and_nan_priority() {
        assert_eq!(inf_norm(&[]).to_bits(), 0);
        assert_eq!(inf_norm(&[-0.0, 0.0]).to_bits(), 0);
        assert_eq!(l1_norm(&[]).to_bits(), 0);
        assert_eq!(l1_norm(&[-0.0, 0.0]).to_bits(), 0);

        let min_sub = f64::from_bits(1);
        assert_eq!(inf_norm(&[min_sub, -f64::from_bits(3)]), f64::from_bits(3));
        assert_eq!(l1_norm(&[min_sub, -f64::from_bits(2)]), f64::from_bits(3));

        // Short and >=64 lane-unrolled vectors with NaN priority over ±Inf at any index.
        assert!(inf_norm(&[1.0, f64::NAN, 2.0]).is_nan());
        assert!(l1_norm(&[1.0, f64::NAN, 2.0]).is_nan());
        for len in [5_usize, 64, 65, 131] {
            let mut v = vec![-2.0; len];
            v[len / 2] = -17.5;
            assert_eq!(inf_norm(&v), 17.5);
            assert_eq!(l1_norm(&v), 2.0 * (len - 1) as f64 + 17.5);

            v[0] = f64::NEG_INFINITY;
            assert_eq!(inf_norm(&v), f64::INFINITY);
            assert_eq!(l1_norm(&v), f64::INFINITY);

            v[len - 1] = f64::NAN;
            assert!(inf_norm(&v).is_nan());
            assert!(l1_norm(&v).is_nan());

            v[0] = f64::NAN;
            v[len - 1] = f64::INFINITY;
            assert!(inf_norm(&v).is_nan());
            assert!(l1_norm(&v).is_nan());
        }

        // Single-rounded l1_norm midpoint and f64::MAX overflow boundaries.
        assert_eq!(
            l1_norm(&[1.0, -pow2_f64(-53), -min_sub]),
            1.0 + f64::EPSILON
        );
        assert_eq!(
            l1_norm(&[0.5 * f64::MAX, -0.5 * f64::MAX, -pow2_f64(970).next_down()]),
            f64::MAX
        );
        assert_eq!(l1_norm(&[f64::MAX, -pow2_f64(970)]), f64::INFINITY);
        assert!(l1_norm(&[f64::MAX, f64::MAX, f64::NAN]).is_nan());
    }

    #[test]
    fn l2_and_linf_diff_norms_handle_extreme_scales_subnormals_and_errors() {
        assert_eq!(l2_diff_norm(&[], &[]).unwrap().to_bits(), 0);
        assert_eq!(linf_diff_norm(&[], &[]).unwrap().to_bits(), 0);
        assert_eq!(l2_diff_norm(&[-0.0], &[0.0]).unwrap().to_bits(), 0);
        assert_eq!(linf_diff_norm(&[-0.0], &[0.0]).unwrap().to_bits(), 0);
        assert_eq!(
            l2_diff_norm(&[f64::MAX, -f64::MAX], &[f64::MAX, -f64::MAX]).unwrap(),
            0.0
        );
        assert_eq!(
            linf_diff_norm(&[f64::MAX, -f64::MAX], &[f64::MAX, -f64::MAX]).unwrap(),
            0.0
        );

        // Length mismatch and non-finite ordering (`a` checked before `b`).
        assert!(matches!(
            l2_diff_norm(&[1.0, 2.0], &[1.0]),
            Err(Error::DimensionMismatch {
                expected: 2,
                actual: 1,
                ..
            })
        ));
        assert!(matches!(
            linf_diff_norm(&[1.0], &[1.0, 2.0]),
            Err(Error::DimensionMismatch {
                expected: 1,
                actual: 2,
                ..
            })
        ));
        assert_eq!(
            l2_diff_norm(&[1.0, f64::NAN], &[f64::INFINITY, 2.0]),
            Err(Error::NonFiniteInput {
                name: "a".to_owned(),
                index: 1,
            })
        );
        assert_eq!(
            linf_diff_norm(&[1.0, 2.0], &[3.0, f64::NEG_INFINITY]),
            Err(Error::NonFiniteInput {
                name: "b".to_owned(),
                index: 1,
            })
        );

        // Extreme scales that fit in f64 vs genuine overflow.
        assert_eq!(
            l2_diff_norm(&[0.45e308, 0.6e308], &[-0.45e308, -0.6e308]).unwrap(),
            1.5e308
        );
        assert_eq!(
            linf_diff_norm(&[0.45e308, 0.6e308], &[-0.45e308, -0.6e308]).unwrap(),
            1.2e308
        );
        assert_eq!(
            l2_diff_norm(&[0.75 * f64::MAX], &[-0.2 * f64::MAX]).unwrap(),
            0.95 * f64::MAX
        );
        assert_eq!(
            linf_diff_norm(&[0.75 * f64::MAX], &[-0.2 * f64::MAX]).unwrap(),
            0.95 * f64::MAX
        );

        let min_sub = f64::from_bits(1);
        assert_eq!(
            l2_diff_norm(&[min_sub], &[-min_sub]).unwrap(),
            f64::from_bits(2)
        );
        assert_eq!(
            linf_diff_norm(&[min_sub], &[-min_sub]).unwrap(),
            f64::from_bits(2)
        );
        assert_eq!(l2_diff_norm(&[min_sub], &[0.0]).unwrap(), min_sub);
        assert_eq!(l2_diff_norm(&[0.0], &[-min_sub]).unwrap(), min_sub);
        assert_eq!(
            l2_diff_norm(&[1.0], &[pow2_f64(-53)]).unwrap(),
            1.0 - pow2_f64(-53)
        );
        assert_eq!(
            l2_diff_norm(&[1.0], &[1.0 - pow2_f64(-53)]).unwrap(),
            pow2_f64(-53)
        );

        for (xa, xb) in [
            (f64::MAX, -f64::MAX),
            (1e308, -1e308),
            (f64::MAX, -pow2_f64(970)),
        ] {
            assert!(matches!(
                l2_diff_norm(&[xa], &[xb]),
                Err(Error::NumericalInstability { .. })
            ));
            assert!(matches!(
                linf_diff_norm(&[xa], &[xb]),
                Err(Error::NumericalInstability { .. })
            ));
        }
    }

    #[test]
    fn mat_max_abs_and_max_asymmetry_cover_layouts_subviews_and_extremes() {
        let empty_rect = MatRef::<f64>::from_col_major_slice(&[], 0, 3).unwrap();
        let empty_sq = MatRef::<f64>::from_col_major_slice(&[], 0, 0).unwrap();
        assert_eq!(mat_max_abs(empty_rect).unwrap(), 0.0);
        assert_eq!(max_asymmetry(empty_sq).unwrap(), 0.0);
        assert!(matches!(
            max_asymmetry(empty_rect),
            Err(Error::DimensionMismatch {
                expected: 0,
                actual: 3,
                ..
            })
        ));

        let one_buf = [-42.5];
        let one = MatRef::from_col_major_slice(&one_buf, 1, 1).unwrap();
        assert_eq!(mat_max_abs(one).unwrap(), 42.5);
        assert_eq!(max_asymmetry(one).unwrap(), 0.0);

        // Padded 4x4 matrix containing NaNs outside an inner 2x2 submatrix.
        let padded = Mat::from_fn(4, 4, |i, j| {
            if (1..3).contains(&i) && (1..3).contains(&j) {
                match (i - 1, j - 1) {
                    (0, 0) => -2.0,
                    (0, 1) => 7.0,
                    (1, 0) => -11.5,
                    _ => 4.0,
                }
            } else {
                f64::NAN
            }
        });
        let padded_rm = padded.to_row_major();
        for view in [
            padded.as_ref().submatrix(1, 1, 2, 2).unwrap(),
            padded_rm.as_ref().submatrix(1, 1, 2, 2).unwrap(),
            padded.as_ref().submatrix(1, 1, 2, 2).unwrap().transpose(),
        ] {
            assert_eq!(mat_max_abs(view).unwrap(), 11.5);
            assert_eq!(max_asymmetry(view).unwrap(), 18.5);
        }

        // Symmetric vs skew-symmetric extreme matrices at f64::MAX and subnormals.
        let sym_max_buf = [0.0, f64::MAX, f64::MAX, 0.0];
        let sym_max = MatRef::from_row_major_slice(&sym_max_buf, 2, 2).unwrap();
        assert_eq!(mat_max_abs(sym_max).unwrap(), f64::MAX);
        assert_eq!(max_asymmetry(sym_max).unwrap(), 0.0);

        let asym_ok_buf = [0.0, 0.75 * f64::MAX, -0.2 * f64::MAX, 0.0];
        let asym_ok = MatRef::from_row_major_slice(&asym_ok_buf, 2, 2).unwrap();
        assert_eq!(max_asymmetry(asym_ok).unwrap(), 0.95 * f64::MAX);

        let skew_max_buf = [0.0, f64::MAX, -f64::MAX, 0.0];
        let skew_max = MatRef::from_row_major_slice(&skew_max_buf, 2, 2).unwrap();
        assert!(matches!(
            max_asymmetry(skew_max),
            Err(Error::NumericalInstability { .. })
        ));

        let min_sub = f64::from_bits(1);
        let sub_asym_buf = [1.0, min_sub, -min_sub, 2.0];
        let sub_asym = MatRef::from_col_major_slice(&sub_asym_buf, 2, 2).unwrap();
        assert_eq!(max_asymmetry(sub_asym).unwrap(), f64::from_bits(2));

        // Broadcast overflow and deterministic column-major NonFiniteInput (including diagonal NaN).
        let bcast_val = [1.0];
        let bcast_ovf = MatRef::from_strided_slice(&bcast_val, usize::MAX, 2, 0, 0).unwrap();
        assert!(matches!(
            mat_max_abs(bcast_ovf),
            Err(Error::InvalidInput { .. })
        ));
        let bcast_sq_ovf =
            MatRef::from_strided_slice(&bcast_val, usize::MAX, usize::MAX, 0, 0).unwrap();
        assert!(matches!(
            max_asymmetry(bcast_sq_ovf),
            Err(Error::InvalidInput { .. })
        ));

        let diag_nan_buf = [1.0, 2.0, 2.0, f64::NAN];
        let diag_nan = MatRef::from_row_major_slice(&diag_nan_buf, 2, 2).unwrap();
        assert_eq!(
            max_asymmetry(diag_nan),
            Err(Error::NonFiniteInput {
                name: "a".to_owned(),
                index: 3,
            })
        );

        let row_bad =
            Mat::from_row_major_slice(&[1.0, f64::NAN, f64::INFINITY, 4.0], 2, 2).unwrap();
        let col_bad =
            Mat::from_col_major_slice(&[1.0, f64::INFINITY, f64::NAN, 4.0], 2, 2).unwrap();
        for view in [row_bad.as_ref(), col_bad.as_ref()] {
            assert_eq!(
                mat_max_abs(view),
                Err(Error::NonFiniteInput {
                    name: "a".to_owned(),
                    index: 1,
                })
            );
            assert_eq!(
                max_asymmetry(view),
                Err(Error::NonFiniteInput {
                    name: "a".to_owned(),
                    index: 1,
                })
            );
        }
    }

    #[test]
    fn weighted_l2_norm_handles_cross_scales_subnormals_zero_weights_and_errors() {
        assert_eq!(weighted_l2_norm(&[], &[]).unwrap(), 0.0);

        // Unit weights match l2_norm bit-for-bit across extreme scales and subnormals.
        let got_200 = weighted_l2_norm(&[3e200, 4e200], &[1.0, 1.0]).unwrap();
        assert_eq!(got_200.to_bits(), l2_norm(&[3e200, 4e200]).to_bits());
        assert!((got_200 - 5e200).abs() <= 5e200 * f64::EPSILON);

        let min_sub = f64::from_bits(1);
        assert_eq!(
            weighted_l2_norm(&[min_sub, min_sub], &[1.0, 1.0]).unwrap(),
            min_sub
        );

        // Cross-cancelling extreme exponents (`w = 1e-300, x = 1e300 -> 1e150`, etc.).
        let cross1 = weighted_l2_norm(&[1e300], &[1e-300]).unwrap();
        assert!((cross1 - 1e150).abs() <= 1e150 * 2.0 * f64::EPSILON);
        let cross2 = weighted_l2_norm(&[1e-300], &[1e300]).unwrap();
        assert!((cross2 - 1e-150).abs() <= 1e-150 * 2.0 * f64::EPSILON);
        assert_eq!(weighted_l2_norm(&[pow2_f64(537)], &[min_sub]).unwrap(), 1.0);

        // Odd negative total exponent (`ew + 2*ex = -601 = 2*(-301) + 1`).
        let odd_neg = weighted_l2_norm(&[pow2_f64(-300)], &[0.5]).unwrap();
        let want_odd_neg = 2.0_f64.sqrt() * pow2_f64(-301);
        assert!((odd_neg - want_odd_neg).abs() <= want_odd_neg * f64::EPSILON);

        // Zero weights (`0.0` and `-0.0`) suppress large finite x, but still reject non-finite x.
        assert_eq!(
            weighted_l2_norm(&[f64::MAX, -3.0], &[0.0, 4.0]).unwrap(),
            6.0
        );
        assert_eq!(weighted_l2_norm(&[f64::MAX], &[-0.0]).unwrap(), 0.0);
        for bad_x in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert_eq!(
                weighted_l2_norm(&[bad_x], &[0.0]),
                Err(Error::NonFiniteInput {
                    name: "values".to_owned(),
                    index: 0,
                })
            );
        }

        // Validation errors: length mismatch, non-finite weights, negative weights, overflow/underflow.
        assert!(matches!(
            weighted_l2_norm(&[1.0, 2.0], &[1.0]),
            Err(Error::DimensionMismatch {
                expected: 2,
                actual: 1,
                ..
            })
        ));
        assert_eq!(
            weighted_l2_norm(&[1.0], &[f64::NAN]),
            Err(Error::NonFiniteInput {
                name: "weights".to_owned(),
                index: 0,
            })
        );
        assert_eq!(
            weighted_l2_norm(&[1.0], &[f64::NEG_INFINITY]),
            Err(Error::NonFiniteInput {
                name: "weights".to_owned(),
                index: 0,
            })
        );
        for neg_w in [-1.0, -min_sub] {
            assert!(matches!(
                weighted_l2_norm(&[1.0], &[neg_w]),
                Err(Error::InvalidInput { .. })
            ));
        }
        assert!(matches!(
            weighted_l2_norm(&[f64::MAX], &[4.0]),
            Err(Error::NumericalInstability { .. })
        ));
        assert!(matches!(
            weighted_l2_norm(&[min_sub], &[min_sub]),
            Err(Error::NumericalInstability { .. })
        ));
    }
}
