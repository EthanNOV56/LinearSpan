//! Overflow- and underflow-safe Euclidean/Frobenius norms and exact power-of-two scale extraction.

use crate::error::{Error, Result};
use crate::exact::{exact_square_root, norm_from_squares};
use crate::mat::MatRef;
use crate::validate::validate_finite_mat_named;

const fn pow2_f64(exp: i32) -> f64 {
    f64::from_bits(((1023 + exp) as u64) << 52)
}

const HI_THRESH: f64 = pow2_f64(450);
const LO_THRESH: f64 = pow2_f64(-450);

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
    // Independent peak chains leave the order of every compensated sum unchanged.
    // Keep the serial fallback free of lane setup for short vectors.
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
    if max_abs == 0.0 || max_abs.is_infinite() {
        return max_abs;
    }

    norm_from_slice(values, max_abs)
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
        if max_abs == 0.0 {
            return Ok(0.0);
        }
        return finite_frobenius(norm_from_slice(col_slice, max_abs));
    }

    if let Some(row_slice) = a.try_as_row_major_slice() {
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
        if max_abs == 0.0 {
            return Ok(0.0);
        }
        return finite_frobenius(norm_from_slice(row_slice, max_abs));
    }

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
    if col_outer {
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
        exact_pow2_scale, frobenius_norm, l2_norm, pow2_exponent, pow2_f64, scale_by_pow2_exp,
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
}
