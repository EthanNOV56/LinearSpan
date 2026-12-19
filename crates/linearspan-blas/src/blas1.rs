//! Level-1 BLAS vector kernels (`f64` first-class, widening `f32 -> f64` helpers, and
//! L1d-conflict-free blocked column-to-row tile transpose).

use linearspan_core::{Error, Float, MatMut, MatRef, Result};

use crate::simd::dot_dispatch;

/// Row strip height for blocked column-to-row tile transpose so active destination rows and
/// 4-column source strips stay resident in L1d.
#[cfg(not(miri))]
const TRANSPOSE_ROW_TILE: usize = 64;
#[cfg(miri)]
const TRANSPOSE_ROW_TILE: usize = 16;

/// Internal dispatch for ArborSum widening kernels and StatOxide's sparse products and Jacobi-PCG recurrences.
///
/// Run the safe kernel once. Inlining its `f64::mul_add` calls into a
/// feature-checked body lets portable builds use hardware FMA without
/// requiring target-specific code in solver crates. A closure that fails
/// to inline still computes exactly the same result. Keep dispatch outside
/// the entire loop and use `#[inline(always)]` on small kernel closures.
#[doc(hidden)]
#[inline]
pub fn with_fma<R>(kernel: impl FnOnce() -> R) -> R {
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    {
        crate::simd::with_fma(kernel)
    }
    #[cfg(not(all(feature = "simd", target_arch = "x86_64")))]
    {
        kernel()
    }
}

/// Compute the inner product of two equal-length slices. Two empty slices give zero.
///
/// Below 512 entries, each group of four products updates four independent
/// fused multiply-add (FMA) accumulators. The remaining zero to three terms
/// form a separate FMA sum. The result is `((s0 + s1) + (s2 + s3)) + tail`.
/// A finite result is returned even if cancellation or underflow lost bits.
///
/// At 512 entries and above, each block of at most 512 terms uses 16 FMA
/// chains. A fixed binary tree combines the blocks. The order is independent
/// of slice alignment and SIMD support. Large cancellation triggers an exact
/// retry, including whenever the sum of the absolute products is at least
/// 65,536 times the absolute exact sum. Extreme scales can also trigger it.
///
/// For any length, a non-finite reduction on finite inputs retries exactly.
/// A retry sums the original products and rounds once to binary64.
/// To request a single rounding for every input, pass triples `[x, y, 1.]`
/// to [`sum_triple_products`](linearspan_core::exact::sum_triple_products).
/// The computation takes linear time and constant auxiliary space.
///
/// # Examples
///
/// ```
/// use linearspan_blas::dot;
/// use linearspan_core::{Error, exact::sum_triple_products};
///
/// // The first pair loses the unit before cancellation. The tail adds 3.
/// let big = 2.0_f64.powi(54);
/// let x = [big, 1., -big, 0., 3.];
/// let y = [1.; 5];
/// assert_eq!(dot(&x, &y)?, 3.);
/// let terms = x.into_iter().zip(y).map(|(a, b)| [a, b, 1.]);
/// assert_eq!(sum_triple_products(terms)?, 4.);
///
/// // All three terms are in the tail. The first product overflows, so the
/// // exact retry cancels the first two products and recovers the third.
/// assert_eq!(dot(&[f64::MAX, f64::MAX, 3.], &[2., -2., 1.])?, 3.);
///
/// assert!(matches!(dot(&[1.], &[]), Err(Error::DimensionMismatch { .. })));
/// assert!(matches!(
///     dot(&[1., f64::NAN], &[f64::INFINITY, 2.]),
///     Err(Error::NonFiniteInput { name, index: 1 }) if name == "a"
/// ));
/// # Ok::<(), Error>(())
/// ```
///
/// # Errors
///
/// Returns [`Error::DimensionMismatch`] for unequal lengths,
/// [`Error::NonFiniteInput`] for the first non-finite value in `a` then `b`,
/// or [`Error::NumericalInstability`] if the exact retry overflows or a
/// nonzero retry result rounds to zero.
#[inline(always)]
pub fn dot(a: &[f64], b: &[f64]) -> Result<f64> {
    // When the FMA loop can inline, branch on length alone so the short
    // path checks equality only once, in dot_4way. Portable builds keep
    // the combined guard ahead of runtime dispatch (issue #2).
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx2",
        target_feature = "fma"
    ))]
    if a.len() < DOT_BLOCK {
        return ordered_dot(a, b);
    }
    if a.len() >= DOT_BLOCK && a.len() == b.len() {
        return long_dot(a, b).map_or_else(|| recover_dot(a, b), Ok);
    }
    ordered_dot(a, b)
}

/// Internal reduction for Householder panels, projections, and spectral
/// reconstructions that must match their four-chain reference order.
/// Retry a non-finite sum exactly. Use `dot_4way` to handle lost range
/// in the solver instead.
#[doc(hidden)]
#[inline(always)]
pub fn ordered_dot(a: &[f64], b: &[f64]) -> Result<f64> {
    if let Some(sum) = dot_4way(a, b)? {
        return Ok(sum);
    }
    recover_dot(a, b)
}

// Bound each FMA chain to 32 terms. All block boundaries are relative
// to the start of the slice, independent of its address or SIMD support.
const DOT_BLOCK: usize = 512;
const DOT_LANES: usize = 16;

#[inline(always)]
fn dot_block(a: &[f64], b: &[f64], magnitudes: &mut [f64; DOT_LANES]) -> f64 {
    // Four groups per iteration expose independent loads and FMAs.
    const STRIP: usize = 4 * DOT_LANES;
    let mut sums = [0.; DOT_LANES];
    let (x, rem_x) = a.as_chunks::<STRIP>();
    let (y, rem_y) = b.as_chunks::<STRIP>();
    for (x, y) in x.iter().zip(y) {
        for j in 0..4 {
            for i in 0..DOT_LANES {
                let p = j * DOT_LANES + i;
                sums[i] = x[p].mul_add(y[p], sums[i]);
                magnitudes[i] += (x[p] * y[p]).abs();
            }
        }
    }
    let (x, tail_x) = rem_x.as_chunks::<DOT_LANES>();
    let (y, tail_y) = rem_y.as_chunks::<DOT_LANES>();
    for (x, y) in x.iter().zip(y) {
        for i in 0..DOT_LANES {
            sums[i] = x[i].mul_add(y[i], sums[i]);
            magnitudes[i] += (x[i] * y[i]).abs();
        }
    }
    for (i, (&x, &y)) in tail_x.iter().zip(tail_y).enumerate() {
        sums[i] = x.mul_add(y, sums[i]);
        magnitudes[i] += (x * y).abs();
    }

    reduce_dot_lanes(sums)
}

// A set bit at level i of count represents 2^i adjacent blocks.
struct DotTree {
    levels: [f64; usize::BITS as usize],
    count: usize,
}

impl DotTree {
    #[inline(always)]
    fn new() -> Self {
        Self {
            levels: [0.; usize::BITS as usize],
            count: 0,
        }
    }

    #[inline(always)]
    fn push(&mut self, mut value: f64) {
        let level = self.count.trailing_ones() as usize;
        for &left in &self.levels[..level] {
            value += left;
        }
        self.levels[level] = value;
        self.count += 1;
    }

    // The caller supplies at least one complete block. Merge the
    // shortest remaining interval first, with no padding sums.
    #[inline(always)]
    fn finish(&self) -> f64 {
        let mut n = self.count;
        let mut value = self.levels[n.trailing_zeros() as usize];
        n &= n - 1;
        while n != 0 {
            value += self.levels[n.trailing_zeros() as usize];
            n &= n - 1;
        }
        value
    }
}

#[inline(always)]
fn reduce_dot_lanes(v: [f64; DOT_LANES]) -> f64 {
    let mut lanes = [0.; 4];
    for i in 0..4 {
        lanes[i] = (v[i] + v[i + 4]) + (v[i + 8] + v[i + 12]);
    }
    (lanes[0] + lanes[1]) + (lanes[2] + lanes[3])
}

#[inline(always)]
fn blocked_product(a: &[f64], b: &[f64]) -> (f64, f64) {
    let mut signed = DotTree::new();
    let mut absolute = DotTree::new();

    let (x, tail_x) = a.as_chunks::<DOT_BLOCK>();
    let (y, tail_y) = b.as_chunks::<DOT_BLOCK>();
    for (x, y) in x.iter().zip(y) {
        let mut magnitudes = [0.; DOT_LANES];
        signed.push(dot_block(x, y, &mut magnitudes));
        absolute.push(reduce_dot_lanes(magnitudes));
    }
    if !tail_x.is_empty() {
        let mut magnitudes = [0.; DOT_LANES];
        signed.push(dot_block(tail_x, tail_y, &mut magnitudes));
        absolute.push(reduce_dot_lanes(magnitudes));
    }
    (signed.finish(), absolute.finish())
}

fn long_dot(a: &[f64], b: &[f64]) -> Option<f64> {
    let (sum, magnitude) = with_fma(
        #[inline(always)]
        || blocked_product(a, b),
    );
    // Allow for the rounding in both trees before accepting the sign
    // and scale. Uncertain cases use the exact sum of original products.
    const MIN: f64 = f64::from_bits((1023 - 900) << 52);
    const MAX: f64 = f64::from_bits((1023 + 960) << 52);
    if (MIN..=MAX).contains(&sum.abs()) && magnitude <= 65535.0 * sum.abs() {
        return Some(sum);
    }
    // A zero rounded product can hide underflow. Check the operands
    // themselves before returning zero for disjoint supports.
    if sum == 0.0
        && magnitude == 0.0
        && with_fma(
            #[inline(always)]
            || {
                a.iter()
                    .zip(b)
                    .fold(true, |ok, (&x, &y)| ok & ((x == 0.) | (y == 0.)))
            },
        )
    {
        return Some(0.0);
    }
    None
}

// No later FMA or addition can turn a non-finite operand back into
// a finite result. The ordinary path needs no separate input scan.
#[cold]
fn recover_dot(a: &[f64], b: &[f64]) -> Result<f64> {
    linearspan_core::validate_finite_slice_named("a", a)?;
    linearspan_core::validate_finite_slice_named("b", b)?;
    linearspan_core::exact::sum_triple_products(a.iter().zip(b).map(|(&x, &y)| [x, y, 1.]))
}

/// Internal ordered reduction for the QR rank screen and PCG recurrence.
/// Their inputs have already been validated. Return `None` if the reduction
/// loses range so each solver can reject the step or retry its own way.
#[doc(hidden)]
// Inline both checked wrappers so short products return the SIMD result
// directly to the caller. The exact retry stays out of line.
#[inline(always)]
pub fn dot_4way(a: &[f64], b: &[f64]) -> Result<Option<f64>> {
    if a.len() != b.len() {
        return Err(Error::DimensionMismatch {
            context: "dot product".to_owned(),
            expected: a.len(),
            actual: b.len(),
        });
    }
    let sum = dot_dispatch(a, b);
    Ok(sum.is_finite().then_some(sum))
}

/// Compute the widening Euclidean inner product $\sum_i \mathrm{f64}(a_i)\,\mathrm{f64}(b_i)$
/// of two equal-length `f32` slices using four ordered `f64` accumulators.
/// Each finite product is exact after widening. Separate multiply and add
/// therefore preserve the `mul_add` result for each term.
///
/// # Errors
///
/// Returns [`Error::DimensionMismatch`] if `a.len() != b.len()` or
/// [`Error::NonFiniteInput`] at the first non-finite entry of `a` then `b`.
pub fn dot_f32(a: &[f32], b: &[f32]) -> Result<f64> {
    if a.len() != b.len() {
        return Err(Error::DimensionMismatch {
            context: "dot_f32 product".to_owned(),
            expected: a.len(),
            actual: b.len(),
        });
    }

    let sum = with_fma(
        #[inline(always)]
        || dot_f32_widened(a, b),
    );
    if !sum.is_finite() {
        return invalid_dot_f32(a, b);
    }
    Ok(sum)
}

// A finite nonzero f32 product lies in [2^-298, 2^256), with at most 48 bits
// of precision. Even usize::MAX terms cannot overflow f64. Conversely,
// a non-finite term always reaches the final sum, so scan only on error.
#[cold]
fn invalid_dot_f32(a: &[f32], b: &[f32]) -> Result<f64> {
    for (name, values) in [("a", a), ("b", b)] {
        if let Some(index) = values.iter().position(|v| !v.is_finite()) {
            return Err(Error::NonFiniteInput {
                name: name.to_owned(),
                index,
            });
        }
    }
    Err(Error::NumericalInstability {
        detail: "non-finite widening dot product".to_owned(),
    })
}

#[inline(always)]
fn dot_f32_widened(a: &[f32], b: &[f32]) -> f64 {
    let mut s0 = 0.0_f64;
    let mut s1 = 0.0_f64;
    let mut s2 = 0.0_f64;
    let mut s3 = 0.0_f64;

    let (chunks_a, rem_a) = a.as_chunks::<4>();
    let (chunks_b, rem_b) = b.as_chunks::<4>();

    for (ca, cb) in chunks_a.iter().zip(chunks_b.iter()) {
        s0 += f64::from(ca[0]) * f64::from(cb[0]);
        s1 += f64::from(ca[1]) * f64::from(cb[1]);
        s2 += f64::from(ca[2]) * f64::from(cb[2]);
        s3 += f64::from(ca[3]) * f64::from(cb[3]);
    }

    let mut rem = 0.0_f64;
    for (&x, &y) in rem_a.iter().zip(rem_b.iter()) {
        rem += f64::from(x) * f64::from(y);
    }
    ((s0 + s1) + (s2 + s3)) + rem
}

/// Internal equal-length `y <- alpha * x + y` using 4-way `f64::mul_add`.
///
/// Caller must ensure `x.len() == y.len()`.
#[inline]
pub(crate) fn axpy_slice(alpha: f64, x: &[f64], y: &mut [f64]) {
    if alpha == 0.0 {
        return;
    }
    crate::simd::axpy_dispatch(alpha, x, y);
}

/// Update `y` in place via $y \leftarrow \alpha x + y$ using 4-way `f64::mul_add`.
///
/// When `alpha == 0.0`, returns immediately without reading `x` or modifying `y`
/// (standard BLAS `daxpy` semantics).
///
/// # Errors
///
/// Returns [`Error::DimensionMismatch`] if `x.len() != y.len()`.
pub fn axpy(alpha: f64, x: &[f64], y: &mut [f64]) -> Result<()> {
    if x.len() != y.len() {
        return Err(Error::DimensionMismatch {
            context: "axpy vector length".to_owned(),
            expected: x.len(),
            actual: y.len(),
        });
    }
    axpy_slice(alpha, x, y);
    Ok(())
}

/// Scale `x` in place via $x \leftarrow \alpha x$.
///
/// When `alpha == 1.0`, returns immediately without touching `x`.
#[inline]
pub fn scal(alpha: f64, x: &mut [f64]) {
    if alpha == 1.0 {
        return;
    }
    crate::simd::scal_dispatch(alpha, x);
}

/// Widen every element of `src` from `f32` into `dst` as `f64` (`dst[i] = f64::from(src[i])`).
///
/// # Errors
///
/// Returns [`Error::DimensionMismatch`] if `src.len() != dst.len()`.
pub fn widen_f32_to_f64(src: &[f32], dst: &mut [f64]) -> Result<()> {
    if src.len() != dst.len() {
        return Err(Error::DimensionMismatch {
            context: "widen_f32_to_f64 slice length".to_owned(),
            expected: src.len(),
            actual: dst.len(),
        });
    }
    let (chunks_s, rem_s) = src.as_chunks::<4>();
    let (chunks_d, rem_d) = dst.as_chunks_mut::<4>();
    for (cs, cd) in chunks_s.iter().zip(chunks_d.iter_mut()) {
        cd[0] = f64::from(cs[0]);
        cd[1] = f64::from(cs[1]);
        cd[2] = f64::from(cs[2]);
        cd[3] = f64::from(cs[3]);
    }
    for (&sv, dv) in rem_s.iter().zip(rem_d.iter_mut()) {
        *dv = f64::from(sv);
    }
    Ok(())
}

/// Compute an L1d-conflict-free row stride for a row-major transpose tile of width `ncols`.
///
/// Multiples of 8 (`>= 8`) are padded by `+1` element (`64 -> 65`) so consecutive rows spread
/// across L1d sets and avoid 4 KiB store-forwarding aliasing during column-to-row tile
/// transposes.
#[inline]
#[must_use]
pub const fn l1d_tile_row_stride(ncols: usize) -> usize {
    if ncols >= 8 && (ncols & 7) == 0 {
        ncols + 1
    } else {
        ncols
    }
}

/// Shared blocked 4-column tile layout-transpose engine copying `dst[(r, c)] = convert(src[(r, c)])`.
fn transpose_tile_col_to_row_impl<T: Float, U: Float>(
    src: MatRef<'_, T>,
    mut dst: MatMut<'_, U>,
    context: &str,
    convert: impl Fn(T) -> U + Copy,
) -> Result<()> {
    if src.nrows() != dst.nrows() {
        return Err(Error::DimensionMismatch {
            context: format!("{context} nrows"),
            expected: src.nrows(),
            actual: dst.nrows(),
        });
    }
    if src.ncols() != dst.ncols() {
        return Err(Error::DimensionMismatch {
            context: format!("{context} ncols"),
            expected: src.ncols(),
            actual: dst.ncols(),
        });
    }
    let nrows = src.nrows();
    let ncols = src.ncols();
    if nrows == 0 || ncols == 0 {
        return Ok(());
    }

    if let Some((src_data, ld)) = src.try_strided_col_major()
        && dst.is_row_major()
    {
        return with_fma(
            #[inline(always)]
            || {
                // A tile borrows four output rows once. No inter-row padding is writable.
                let end = nrows / 4 * 4;
                // Limit each pass to 128 source columns, so successive row tiles
                // reuse cache lines even for very wide matrices.
                for start in (0..ncols).step_by(128) {
                    let ncols = (ncols - start).min(128);
                    let src_data = &src_data[start * ld..];
                    for r in (0..end).step_by(4) {
                        let Some(rows) = dst.row_slices_4_mut(r, start, ncols) else {
                            return Err(Error::InvalidInput {
                                detail: "invalid tile row span".into(),
                            });
                        };
                        let d = rows.map(|row| row.as_chunks_mut::<4>());
                        let body = ncols / 4 * 4;
                        for c in (0..body).step_by(4) {
                            let base = r + c * ld;
                            let x0 = &src_data[base..base + 4];
                            let x1 = &src_data[base + ld..base + ld + 4];
                            let x2 = &src_data[base + 2 * ld..base + 2 * ld + 4];
                            let x3 = &src_data[base + 3 * ld..base + 3 * ld + 4];
                            for j in 0..4 {
                                d[j].0[c / 4] = [
                                    convert(x0[j]),
                                    convert(x1[j]),
                                    convert(x2[j]),
                                    convert(x3[j]),
                                ];
                            }
                        }
                        for (t, c) in (body..ncols).enumerate() {
                            let base = r + c * ld;
                            for j in 0..4 {
                                d[j].1[t] = convert(src_data[base + j]);
                            }
                        }
                    }
                }
                for r in end..nrows {
                    for c in 0..ncols {
                        dst[(r, c)] = convert(src_data[r + ld * c]);
                    }
                }
                Ok(())
            },
        );
    }

    // Cache-blocked general strided fallback (handles non-unit-stride or already-row-major views).
    let mut r0 = 0_usize;
    while r0 < nrows {
        let r_end = (r0 + TRANSPOSE_ROW_TILE).min(nrows);
        let mut c0 = 0_usize;
        while c0 < ncols {
            let c_end = (c0 + 8).min(ncols);
            for r in r0..r_end {
                for c in c0..c_end {
                    dst[(r, c)] = convert(src[(r, c)]);
                }
            }
            c0 = c_end;
        }
        r0 = r_end;
    }
    Ok(())
}

/// Convert a `(nrows, ncols)` column-major tile `src` into row-major layout in `dst`
/// (`dst[(r, c)] = src[(r, c)]`) using L1d-friendly 4-column blocked strips.
///
/// Works for both `f32` and `f64`, zero-copy strided column-major subviews (such as
/// `src.subrows(row_start, tile_rows)`), and L1d-conflict-free padded row-major destination
/// views constructed with [`l1d_tile_row_stride`]. Performs zero heap allocations.
///
/// # Errors
///
/// Returns [`Error::DimensionMismatch`] if `src.shape() != dst.shape()`.
pub fn transpose_tile_col_to_row<T: Float>(src: MatRef<'_, T>, dst: MatMut<'_, T>) -> Result<()> {
    transpose_tile_col_to_row_impl(src, dst, "transpose_tile_col_to_row", |v| v)
}

/// Convert a `(nrows, ncols)` column-major tile `src` of `f32` or `f64` into a row-major `f64`
/// tile `dst` (`dst[(r, c)] = src[(r, c)].to_f64()`) in a single fused L1d-friendly 4-column
/// blocked pass.
///
/// Designed for zero-allocation stack/workspace row-tile staging (using
/// [`l1d_tile_row_stride`] on `dst` to prevent L1d set conflicts on multiples of 8).
/// Performs zero heap allocations.
///
/// # Errors
///
/// Returns [`Error::DimensionMismatch`] if `src.shape() != dst.shape()`.
pub fn transpose_tile_col_to_row_widening<T: Float>(
    src: MatRef<'_, T>,
    dst: MatMut<'_, f64>,
) -> Result<()> {
    transpose_tile_col_to_row_impl(
        src,
        dst,
        "transpose_tile_col_to_row_widening",
        Float::to_f64,
    )
}

#[cfg(test)]
mod tests {
    use linearspan_core::{Error, Mat, MatMut, MatRef};

    use super::{
        axpy, dot, dot_f32, l1d_tile_row_stride, scal, transpose_tile_col_to_row,
        transpose_tile_col_to_row_widening, widen_f32_to_f64,
    };

    #[test]
    fn blocked_dot_preserves_lost_units_and_rounds_subnormal_products_once() {
        let mut a = [0.; 513];
        let mut b = [1.; 513];
        a[0] = 2.0_f64.powi(60);
        a[16] = 1.;
        a[32] = -a[0];
        // The first lane loses the unit before cancellation.
        assert_eq!(dot(&a[..511], &b[..511]).unwrap(), 0.);
        assert_eq!(super::ordered_dot(&a, &b).unwrap(), 0.);
        assert_eq!(dot(&a[..512], &b[..512]).unwrap(), 1.);
        assert_eq!(dot(&a, &b).unwrap(), 1.);
        a.fill(0.);
        let tiny = f64::from_bits(1);
        a[0] = tiny;
        b.fill(0.5);
        assert!(matches!(
            dot(&a, &b),
            Err(Error::NumericalInstability { .. })
        ));
        a[512] = tiny;
        assert_eq!(dot(&a, &b).unwrap().to_bits(), 1);
        a[0] = f64::MAX;
        b[0] = 2.;
        assert!(matches!(
            dot(&a, &b),
            Err(Error::NumericalInstability { .. })
        ));
        a[511] = -a[0];
        b[511] = 2.;
        b[512] = 1.;
        assert_eq!(dot(&a, &b).unwrap().to_bits(), 1);
    }

    #[test]
    fn long_dot_checks_cancellation_threshold_zero_support_and_error_order() {
        let mut a = [0.; 512];
        let mut b = [1.; 512];
        for (first, accepted) in [(32768., true), (32768.5, false)] {
            a[0] = first;
            a[4] = 1. - first;
            assert_eq!(super::long_dot(&a, &b).is_some(), accepted);
            assert_eq!(dot(&a, &b).unwrap(), 1.);
        }
        a[0] = 32769.;
        a[4] = -32768.;
        a[16] = 2.0_f64.powi(-40);
        assert_eq!(dot(&a, &b).unwrap(), 1. + a[16]);
        for i in 0..512 {
            a[i] = if i % 2 == 0 { -0. } else { f64::MAX };
            b[i] = if i % 2 == 0 { -1. } else { 0. };
        }
        assert_eq!(super::long_dot(&a, &b).unwrap().to_bits(), 0);
        b[0] = f64::INFINITY;
        a[511] = f64::NAN;
        assert!(matches!(
            dot(&a, &b[..511]),
            Err(Error::DimensionMismatch { .. })
        ));
        assert!(matches!(
            dot(&a, &b), Err(Error::NonFiniteInput {name, index:511}) if name=="a"
        ));
        a[511] = 0.;
        assert!(matches!(
            dot(&a, &b), Err(Error::NonFiniteInput {name, index:0}) if name=="b"
        ));
    }

    #[test]
    fn long_dot_acceptance_window_is_inclusive() {
        for exponent in [-900, 960] {
            let edge = f64::from_bits(((exponent + 1023) as u64) << 52);
            let mut a = [0.; 512];
            a[0] = edge;
            assert_eq!(super::long_dot(&a, &[1.; 512]), Some(edge));
            a[0] = if exponent < 0 {
                edge.next_down()
            } else {
                edge.next_up()
            };
            assert_eq!(super::long_dot(&a, &[1.; 512]), None);
            assert_eq!(dot(&a, &[1.; 512]).unwrap(), a[0]);
        }
        let mut a = [0.; 512];
        a[0] = f64::from_bits(2046 << 52);
        a[1] = -a[0];
        a[2] = 1.;
        // Only the absolute sum overflows.
        assert_eq!(dot(&a, &[1.; 512]).unwrap(), 1.);
    }

    #[cfg(not(miri))]
    #[test]
    fn long_dot_matches_a_recursive_tree_across_block_edges_and_alignments() {
        fn reference(x: &[f64], y: &[f64]) -> f64 {
            if x.len() > 512 {
                let mid = x.len().next_power_of_two() / 2;
                return reference(&x[..mid], &y[..mid]) + reference(&x[mid..], &y[mid..]);
            }
            let mut lanes = [0.; 16];
            for (i, (&a, &b)) in x.iter().zip(y).enumerate() {
                lanes[i % 16] = a.mul_add(b, lanes[i % 16]);
            }
            for step in [4, 8] {
                for i in (0..16).step_by(2 * step) {
                    for j in i..i + 4 {
                        lanes[j] += lanes[j + step];
                    }
                }
            }
            (lanes[0] + lanes[1]) + (lanes[2] + lanes[3])
        }

        for blocks in [1, 2, 3, 4, 7, 8, 15] {
            for tail in 0..=64 {
                let n = blocks * 512 + tail;
                let a: Vec<_> = (0..n).map(|i| (i % 71) as f64 / 23. - 1.).collect();
                let b: Vec<_> = (0..n).map(|i| (i % 19) as f64 / 11. - 0.25).collect();
                let expected = reference(&a, &b).to_bits();
                let (ia, ib) = (tail % 8, (tail / 8) % 8);
                let mut x = vec![f64::NAN; n + 8];
                let mut y = x.clone();
                x[ia..][..n].copy_from_slice(&a);
                y[ib..][..n].copy_from_slice(&b);
                for (x, y) in [(&a[..], &b[..]), (&x[ia..][..n], &y[ib..][..n])] {
                    assert_eq!(dot(x, y).unwrap().to_bits(), expected, "n={n}");
                }
            }
        }
    }

    #[test]
    fn solver_dispatch_is_single_call_and_preserves_fused_rounding() {
        let tiny = f64::from_bits(1);
        let e = f64::EPSILON;
        let triples = [
            (1.0 + e, 1.0 - e, -1.0),
            (tiny, 0.5, tiny),
            (-0.0, 1.0, -0.0),
            (0.0, -1.0, 0.0),
            (f64::MAX, 2.0, -f64::MAX),
            (f64::INFINITY, 0.0, 1.0),
            (f64::NEG_INFINITY, 1.5, 1.0),
            (f64::NAN, 1.0, 0.0),
        ];
        let mut calls = 0;
        let mut out = [13.0; 21];
        for n in 0..20 {
            let seen = super::with_fma(
                #[inline(always)]
                || {
                    calls += 1;
                    for (slot, &(a, b, c)) in out[1..=n].iter_mut().zip(triples.iter().cycle()) {
                        *slot = a.mul_add(b, c);
                    }
                    &out[1..=n]
                },
            );
            for (&actual, &(a, b, c)) in seen.iter().zip(triples.iter().cycle()) {
                let expected = a.mul_add(b, c);
                assert!(
                    actual.to_bits() == expected.to_bits()
                        || (actual.is_nan() && expected.is_nan())
                );
            }
            assert_eq!((out[0], out[n + 1]), (13.0, 13.0));
        }
        assert_eq!(calls, 20);
        assert_eq!(out[1], -e * e);
    }

    #[test]
    fn widening_dot_matches_fused_reference_and_reports_the_first_bad_input() {
        let pattern = [
            f32::MAX,
            -0.0,
            f32::from_bits(1),
            f32::MIN_POSITIVE,
            -f32::MAX,
            f32::from_bits(0x3f7f_ffff),
            1.0,
            -2.0,
            -f32::from_bits(3),
        ];
        for n in 0..=35 {
            let a: Vec<_> = pattern
                .iter()
                .copied()
                .cycle()
                .skip(1)
                .take(n + 1)
                .collect();
            let b: Vec<_> = pattern
                .iter()
                .copied()
                .rev()
                .cycle()
                .skip(2)
                .take(n + 1)
                .collect();
            let (x, y) = (&a[1..], &b[1..]);
            let mut s = [0.0; 5];
            for i in 0..n {
                let lane = if i < n / 4 * 4 { i % 4 } else { 4 };
                s[lane] = f64::from(x[i]).mul_add(f64::from(y[i]), s[lane]);
            }
            let expected = ((s[0] + s[1]) + (s[2] + s[3])) + s[4];
            assert_eq!(dot_f32(x, y).unwrap().to_bits(), expected.to_bits());
        }
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            for k in 0..11 {
                let mut a = [0.0; 11];
                let mut b = [1.0; 11];
                b[k] = bad;
                assert!(
                    matches!(dot_f32(&a,&b), Err(Error::NonFiniteInput{name,index}) if name=="b" && index==k)
                );
                a[10] = bad;
                assert!(
                    matches!(dot_f32(&a,&b), Err(Error::NonFiniteInput{name,index:10}) if name=="a")
                );
            }
        }
    }

    #[test]
    fn padded_tile_respects_exact_storage_spans_at_block_edges() {
        let shapes: &[(usize, usize)] = if cfg!(miri) {
            &[(4, 5), (5, 1), (7, 129)]
        } else {
            &[
                (1, 1),
                (2, 7),
                (4, 4),
                (4, 5),
                (5, 1),
                (63, 127),
                (64, 128),
                (65, 129),
                (67, 261),
            ]
        };
        for &(m, n) in shapes {
            let (ld, stride) = (m + 5, n + 3);
            let src_len = (n - 1) * ld + m;
            let dst_len = (m - 1) * stride + n;
            let mut input = vec![f32::NAN; src_len + 1];
            let mut output = vec![77.0; dst_len + 2];
            let mut expected = output.clone();
            for r in 0..m {
                for c in 0..n {
                    let x = match (r * n + c) % 29 {
                        0 => -0.0,
                        1 => f32::from_bits(0x7fc0_0123),
                        2 => f32::from_bits(1),
                        3 => f32::NEG_INFINITY,
                        4 => f32::INFINITY,
                        _ => (r * n + c) as f32,
                    };
                    input[1 + r + c * ld] = x;
                    expected[1 + r * stride + c] = f64::from(x);
                }
            }
            let src = MatRef::from_strided_slice(&input[1..], m, n, 1, ld).unwrap();
            let dst =
                MatMut::from_strided_slice_mut(&mut output[1..=dst_len], m, n, stride, 1).unwrap();
            transpose_tile_col_to_row_widening(src, dst).unwrap();
            // A floating-point cast may canonicalize a NaN. Copies of
            // the same width must preserve every payload and sign bit.
            for (got, want) in output.iter().zip(expected) {
                assert!(got.to_bits() == want.to_bits() || (got.is_nan() && want.is_nan()));
            }
            let mut copy = vec![77.0_f32; dst_len + 2];
            let dst =
                MatMut::from_strided_slice_mut(&mut copy[1..=dst_len], m, n, stride, 1).unwrap();
            transpose_tile_col_to_row(src, dst).unwrap();
            for (pos, got) in copy.iter().enumerate() {
                let index = pos.saturating_sub(1);
                let (r, c) = (index / stride, index % stride);
                let want = if pos > 0 && r < m && c < n {
                    input[1 + r + c * ld]
                } else {
                    77.0
                };
                assert_eq!(got.to_bits(), want.to_bits());
            }
        }
    }
    #[test]
    fn dot_preserves_four_way_order_across_sixteen_elements() {
        let mut a = [0.0; 16];
        a[0] = 1e16;
        a[8] = -1e16;
        a[12] = 1.0;
        assert_eq!(dot(&a, &[1.0; 16]).unwrap(), 1.0);
    }

    #[test]
    fn dot_preserves_long_cancellation_and_recovers_lost_range() {
        // More accumulators separate the cancelling pair. That can
        // swallow the last unit or overflow before cancellation.
        for (x, y) in [(1e16, 1.0), (f64::MAX, f64::MAX)] {
            let mut a = [0.; 67];
            a[0] = x;
            a[4] = -x;
            a[32] = y;
            assert_eq!(super::dot_4way(&a, &[1.; 67]).unwrap(), Some(y));
            assert_eq!(dot(&a, &[1.; 67]).unwrap(), y);
        }
        let tiny = f64::from_bits(1);
        let a = [f64::MAX, f64::MAX, tiny];
        let b = [2., -2., 1.];
        assert_eq!(super::dot_4way(&a, &b).unwrap(), None);
        assert_eq!(dot(&a, &b).unwrap().to_bits(), 1);
        assert_eq!(dot(&a[..2], &b[..2]).unwrap().to_bits(), 0);
        for rhs in [[2., 1., 0.], [2., -2., 0.5]] {
            assert!(matches!(
                dot(&a, &rhs),
                Err(Error::NumericalInstability { .. })
            ));
        }
    }

    #[test]
    fn dot_rejects_invalid_inputs_in_argument_order() {
        for value in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            for i in 0..11 {
                let mut a = [0.; 11];
                a[i] = value;
                assert_eq!(
                    dot(&a, &[f64::NAN; 11]),
                    Err(Error::NonFiniteInput {
                        name: "a".to_owned(),
                        index: i,
                    })
                );
                assert_eq!(
                    dot(&[0.; 11], &a),
                    Err(Error::NonFiniteInput {
                        name: "b".to_owned(),
                        index: i,
                    })
                );
            }
            assert!(matches!(
                dot(&[value], &[]),
                Err(Error::DimensionMismatch { .. })
            ));
        }
    }

    #[test]
    fn blas1_dot_axpy_scal_and_widen_cover_remainders_and_errors() {
        assert_eq!(dot(&[], &[]).unwrap(), 0.0);
        assert_eq!(dot_f32(&[], &[]).unwrap(), 0.0);

        for len in 0..19 {
            let a64: Vec<f64> = (0..len).map(|i| (i as f64) * 1.25 - 3.0).collect();
            let b64: Vec<f64> = (0..len).map(|i| -0.5 * (i as f64) + 2.0).collect();
            let ref_dot: f64 = a64.iter().zip(&b64).map(|(x, y)| x * y).sum();
            assert!((dot(&a64, &b64).unwrap() - ref_dot).abs() <= 1e-12);

            let a32: Vec<f32> = a64.iter().map(|&v| v as f32).collect();
            let b32: Vec<f32> = b64.iter().map(|&v| v as f32).collect();
            let ref_f32: f64 = a32
                .iter()
                .zip(&b32)
                .map(|(&x, &y)| f64::from(x) * f64::from(y))
                .sum();
            assert!((dot_f32(&a32, &b32).unwrap() - ref_f32).abs() <= 1e-12);

            let mut y = b64.clone();
            axpy(-2.5, &a64, &mut y).unwrap();
            for i in 0..len {
                let expected = (-2.5_f64).mul_add(a64[i], b64[i]);
                assert!((y[i] - expected).abs() <= 1e-13);
            }

            // alpha == 0.0 is a no-op.
            let y_before = y.clone();
            axpy(0.0, &a64, &mut y).unwrap();
            assert_eq!(y, y_before);

            let mut s = a64.clone();
            scal(1.0, &mut s);
            assert_eq!(s, a64);
            scal(-3.0, &mut s);
            for i in 0..len {
                assert_eq!(s[i], a64[i] * -3.0);
            }

            let mut widened = vec![0.0_f64; len];
            widen_f32_to_f64(&a32, &mut widened).unwrap();
            for i in 0..len {
                assert_eq!(widened[i], f64::from(a32[i]));
            }
        }

        // Widening dot_f32 avoids f32 overflow/precision collapse on large magnitudes.
        let big = [1.0e20_f32; 8];
        let wide = dot_f32(&big, &big).unwrap();
        assert!(wide.is_finite());
        assert!((wide / 8.0e40 - 1.0).abs() <= 1e-6);

        assert!(matches!(
            dot(&[1.0, 2.0], &[1.0]),
            Err(Error::DimensionMismatch {
                expected: 2,
                actual: 1,
                ..
            })
        ));
        assert!(matches!(
            dot_f32(&[1.0], &[1.0, 2.0]),
            Err(Error::DimensionMismatch { .. })
        ));
        assert!(matches!(
            axpy(1.0, &[1.0, 2.0], &mut [1.0]),
            Err(Error::DimensionMismatch { .. })
        ));
        assert!(matches!(
            widen_f32_to_f64(&[1.0_f32], &mut [0.0_f64; 2]),
            Err(Error::DimensionMismatch { .. })
        ));
    }

    #[test]
    fn transpose_tile_col_to_row_handles_f32_f64_padded_strides_and_subrows() {
        assert_eq!(l1d_tile_row_stride(0), 0);
        assert_eq!(l1d_tile_row_stride(7), 7);
        assert_eq!(l1d_tile_row_stride(8), 9);
        assert_eq!(l1d_tile_row_stride(15), 15);
        assert_eq!(l1d_tile_row_stride(64), 65);

        // Strided subrows slice of a larger column-major f32 matrix -> padded row-major f64 tile
        // and same-type f32 tile.
        let full_rows = 80;
        for ncols in [1, 3, 4, 7, 8, 13, 16] {
            let full_f32 = Mat::<f32>::from_fn(full_rows, ncols, |r, c| (r * 31 + c + 1) as f32);
            let sub = full_f32.as_ref().subrows(5, 67).unwrap();
            let stride = l1d_tile_row_stride(ncols);

            let mut buf_f32 = vec![-1.0_f32; 67 * stride];
            let dst_f32 =
                MatMut::from_strided_slice_mut(&mut buf_f32, 67, ncols, stride, 1).unwrap();
            transpose_tile_col_to_row(sub, dst_f32).unwrap();
            for r in 0..67 {
                for c in 0..ncols {
                    assert_eq!(buf_f32[r * stride + c], sub[(r, c)]);
                }
            }

            let mut buf_f64 = vec![f64::NAN; 67 * stride];
            let dst_f64 =
                MatMut::from_strided_slice_mut(&mut buf_f64, 67, ncols, stride, 1).unwrap();
            transpose_tile_col_to_row_widening(sub, dst_f64).unwrap();
            for r in 0..67 {
                for c in 0..ncols {
                    assert_eq!(buf_f64[r * stride + c], f64::from(sub[(r, c)]));
                }
            }
        }

        // Packed f64 and general-strided fallback.
        let src_f64 = Mat::<f64>::from_fn(9, 11, |r, c| (r as f64) * 0.5 - (c as f64));
        let mut dst_rm = Mat::<f64>::zeros_row_major(9, 11);
        transpose_tile_col_to_row(src_f64.as_ref(), dst_rm.as_mut()).unwrap();
        assert_eq!(dst_rm.as_ref(), src_f64.as_ref());

        // Transposed input exercises general strided path.
        let mut dst_t = Mat::<f64>::zeros(11, 9);
        transpose_tile_col_to_row(src_f64.as_ref().transpose(), dst_t.as_mut()).unwrap();
        assert_eq!(dst_t.as_ref(), src_f64.as_ref().transpose());

        // Empty and shape mismatches fail cleanly.
        let empty = MatRef::<f64>::from_col_major_slice(&[], 0, 4).unwrap();
        let mut empty_dst = Mat::<f64>::zeros_row_major(0, 4);
        transpose_tile_col_to_row(empty, empty_dst.as_mut()).unwrap();

        let mut bad_rows = Mat::<f64>::zeros_row_major(8, 11);
        assert!(matches!(
            transpose_tile_col_to_row(src_f64.as_ref(), bad_rows.as_mut()),
            Err(Error::DimensionMismatch { .. })
        ));
        let mut bad_cols = Mat::<f64>::zeros_row_major(9, 10);
        assert!(matches!(
            transpose_tile_col_to_row(src_f64.as_ref(), bad_cols.as_mut()),
            Err(Error::DimensionMismatch { .. })
        ));
    }
}
