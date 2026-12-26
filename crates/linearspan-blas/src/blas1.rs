//! Level-1 BLAS vector kernels (`f64` first-class, checked elementwise and weighted operations,
//! widening `f32 -> f64` helpers, and L1d-conflict-free bidirectional blocked tile transpose).

use linearspan_core::{Error, Float, MatMut, MatRef, Result};

use crate::products::ordinary;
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
    crate::simd::with_fma(kernel)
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
    #[cfg(any(
        all(
            target_arch = "x86_64",
            target_feature = "avx2",
            target_feature = "fma"
        ),
        all(target_arch = "aarch64", target_feature = "neon")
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
        && a.iter()
            .zip(b)
            .fold(true, |ok, (&x, &y)| ok & ((x == 0.) | (y == 0.)))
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

/// Compute a compensated inner product of two equal-length `f64` slices.
///
/// Unlike [`dot`], which prioritizes raw throughput via four uncompensated FMA
/// chains on slices shorter than 512 elements, `compensated_dot` preserves
/// low-order product and addition bits across all slice lengths, including
/// short reductions and same-lane cancellations. Empty slices return `Ok(0.0)`.
///
/// The fast pass evaluates a four-lane Ogita–Rump–Oishi `Dot2` transformation:
/// each product `a[i] * b[i]` is split into a rounded head and FMA remainder
/// (`two_prod`), accumulated into lane `i % 4` via Knuth's branchless
/// `two_sum`, and reduced across the four lanes with a fixed two-level
/// `two_sum` merge tree. Within the certified normal window this keeps the
/// pre-rounding compensation error below `2^-7` ULP (faithful `< 1`-ULP
/// rounding). The reduction order is deterministic and bitwise identical
/// across slice alignments and scalar or SIMD builds.
///
/// When cancellation exceeds the certified second-order `Dot2` bound, or when
/// intermediate or final magnitudes leave `[2^-900, 2^960]`, the routine
/// validates `a` then `b` and replays the original products once in fixed-size
/// stack integer storage via
/// [`sum_triple_products`](linearspan_core::exact::sum_triple_products). Both
/// the fast pass and the exact replay perform zero heap allocations on success.
///
/// # Product Overflow and Underflow
///
/// - **Overflow:** An intermediate product or partial sum exceeding `f64::MAX`
///   triggers exact replay rather than failing prematurely. If later finite
///   terms cancel the overflow back into the finite `f64` range (or to exact
///   zero), the single-rounded exact sum is returned; if the exact inner
///   product itself rounds beyond `f64::MAX`, [`Error::NumericalInstability`]
///   is returned.
/// - **Underflow:** Products below `2^-969` (where `two_prod`'s FMA remainder
///   can enter the subnormal grid or flush to zero) and products below
///   `2^-1074` (which individually round to `0.0`) do not fail when other terms
///   keep the exact inner product representable, or when signed nonzero
///   products cancel to exact zero (`Ok(0.0)`). If the mathematical inner
///   product is strictly nonzero yet rounds to `0.0` in binary64, exact replay
///   reports [`Error::NumericalInstability`].
/// - **Non-finite operands:** Every non-finite entry (`NaN` or `±Inf`) in `a`
///   or `b` — including `NaN * 0.0` and `±Inf * 0.0` — fails closed with
///   [`Error::NonFiniteInput`].
///
/// # Examples
///
/// ```
/// use linearspan_blas::blas1::compensated_dot;
/// use linearspan_core::Error;
///
/// // Short cancellation where uncompensated 4-way FMA loses the unit term:
/// assert_eq!(compensated_dot(&[1e20, 1.0, -1e20], &[1.0, 1.0, 1.0])?, 1.0);
///
/// // Same-lane cancellation at stride-4 indices 0, 4, 8:
/// let a = [1e20, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, -1e20];
/// assert_eq!(compensated_dot(&a, &[1.0; 9])?, 1.0);
///
/// // Cancelling overflow recovers the finite remainder; genuine overflow fails closed:
/// assert_eq!(compensated_dot(&[f64::MAX, 3.0, -f64::MAX], &[2.0, 1.0, 2.0])?, 3.0);
/// assert!(matches!(
///     compensated_dot(&[f64::MAX], &[2.0]),
///     Err(Error::NumericalInstability { .. })
/// ));
/// # Ok::<(), Error>(())
/// ```
///
/// # Errors
///
/// Returns [`Error::DimensionMismatch`] if `a.len() != b.len()`,
/// [`Error::NonFiniteInput`] at the earliest non-finite entry in `a` then `b`,
/// or [`Error::NumericalInstability`] if the exact inner product overflows
/// `f64::MAX` or is mathematically nonzero yet underflows to `0.0`.
#[inline]
pub fn compensated_dot(a: &[f64], b: &[f64]) -> Result<f64> {
    if a.len() != b.len() {
        return Err(Error::DimensionMismatch {
            context: "compensated_dot product".to_owned(),
            expected: a.len(),
            actual: b.len(),
        });
    }
    if a.is_empty() {
        return Ok(0.0);
    }
    if let Some(sum) = compensated_dot_fast(a, b) {
        return Ok(sum);
    }
    recover_dot(a, b)
}

/// Compute the weighted inner product $\sum_i w_i x_i y_i$ over three equal-length `f64` slices.
///
/// Weights `w` may be arbitrary finite `f64` scalars (positive, zero, or negative), supporting
/// both non-negative observation weights and indefinite diagonal bilinear forms
/// $x^\top \operatorname{diag}(w) y$. Empty slices return `Ok(0.0)`.
///
/// On ordinary-range inputs ($|x_i|, |y_i|, |w_i| \in \{0\} \cup [2^{-280}, 2^{280})$), a
/// four-lane compensated FMA reduction splits each triple product into a head and error term and
/// merges lanes through a fixed two-level `two_sum` tree, guaranteeing `0`-ULP parity between
/// scalar and SIMD builds. Whenever extreme scales, potential intermediate product underflow or
/// overflow, non-finite operands, or heavy cancellation exceed the certified fast-path bound,
/// the routine validates `x`, `y`, then `w` and replays all triple products once in fixed-size
/// stack storage via [`sum_triple_products`](linearspan_core::exact::sum_triple_products) with
/// zero heap allocations.
///
/// # Examples
///
/// ```
/// use linearspan_blas::blas1::weighted_dot;
///
/// assert_eq!(weighted_dot(&[1e20, 1.0, -1e20], &[1.0, 1.0, 1.0], &[2.0, 3.5, 2.0])?, 3.5);
/// # Ok::<(), linearspan_core::Error>(())
/// ```
///
/// # Errors
///
/// Returns [`Error::DimensionMismatch`] if `x.len() != y.len()` or `x.len() != w.len()`,
/// [`Error::NonFiniteInput`] at the earliest non-finite entry in `x`, `y`, then `w` (including
/// when multiplied by `0.0`), or [`Error::NumericalInstability`] if the exact weighted inner
/// product overflows `f64::MAX` or is mathematically nonzero yet underflows to `0.0`.
#[inline]
pub fn weighted_dot(x: &[f64], y: &[f64], w: &[f64]) -> Result<f64> {
    if x.len() != y.len() {
        return Err(Error::DimensionMismatch {
            context: "weighted_dot y length".to_owned(),
            expected: x.len(),
            actual: y.len(),
        });
    }
    if x.len() != w.len() {
        return Err(Error::DimensionMismatch {
            context: "weighted_dot w length".to_owned(),
            expected: x.len(),
            actual: w.len(),
        });
    }
    if x.is_empty() {
        return Ok(0.0);
    }
    if let Some(sum) = weighted_dot_fast(x, y, w) {
        return Ok(sum);
    }
    recover_weighted_dot(x, y, w)
}

#[inline(always)]
fn dot2_weighted_step(s: &mut f64, c: &mut f64, m: &mut f64, x: f64, y: f64, w: f64) {
    let p1 = x * y;
    let e1 = x.mul_add(y, -p1);
    let p = p1 * w;
    let e2 = p1.mul_add(w, -p);
    let ep = e1.mul_add(w, e2);
    let t = *s + p;
    let v = t - *s;
    let es = (*s - (t - v)) + (p - v);
    *s = t;
    *c += ep + es;
    *m += p.abs();
}

#[inline(always)]
fn dot2_weighted_4way(x: &[f64], y: &[f64], w: &[f64]) -> (f64, f64, bool) {
    let mut s = [0.0_f64; 4];
    let mut c = [0.0_f64; 4];
    let mut m = [0.0_f64; 4];
    let mut all_ord = true;

    let (cx, rx) = x.as_chunks::<4>();
    let (cy, ry) = y.as_chunks::<4>();
    let (cw, rw) = w.as_chunks::<4>();
    for ((xa, ya), wa) in cx.iter().zip(cy).zip(cw) {
        for k in 0..4 {
            all_ord &= ordinary(xa[k]) & ordinary(ya[k]) & ordinary(wa[k]);
            dot2_weighted_step(&mut s[k], &mut c[k], &mut m[k], xa[k], ya[k], wa[k]);
        }
    }
    for (k, ((&xi, &yi), &wi)) in rx.iter().zip(ry).zip(rw).enumerate() {
        all_ord &= ordinary(xi) & ordinary(yi) & ordinary(wi);
        dot2_weighted_step(&mut s[k], &mut c[k], &mut m[k], xi, yi, wi);
    }

    let l01 = merge_dot2((s[0], c[0]), (s[1], c[1]));
    let l23 = merge_dot2((s[2], c[2]), (s[3], c[3]));
    let (sum, comp) = merge_dot2(l01, l23);
    let mag = (m[0] + m[1]) + (m[2] + m[3]);
    (sum + comp, mag, all_ord)
}

fn weighted_dot_fast(x: &[f64], y: &[f64], w: &[f64]) -> Option<f64> {
    let (total, mag, all_ord) =
        crate::simd::try_dot2_weighted_4way_avx2(x, y, w).unwrap_or_else(|| {
            with_fma(
                #[inline(always)]
                || dot2_weighted_4way(x, y, w),
            )
        });
    const MIN: f64 = f64::from_bits((1023 - 900) << 52);
    const MAX: f64 = f64::from_bits((1023 + 960) << 52);
    const COND_SCALE: f64 = f64::from_bits((1023 + 42) << 52);
    let abs_total = total.abs();
    let steps = (x.len() / 4 + 4) as f64;
    if all_ord
        && (MIN..=MAX).contains(&abs_total)
        && steps < 67_108_864.0
        && (steps * steps) * mag <= COND_SCALE * abs_total
    {
        return Some(total);
    }
    // When every operand is `ordinary`, all inputs are finite and any nonzero triple product
    // has magnitude >= 2^-840, so `mag == 0.0` implies every term had an exact zero factor.
    if all_ord && total == 0.0 && mag == 0.0 {
        return Some(0.0);
    }
    None
}

#[cold]
fn recover_weighted_dot(x: &[f64], y: &[f64], w: &[f64]) -> Result<f64> {
    linearspan_core::validate_finite_slice_named("x", x)?;
    linearspan_core::validate_finite_slice_named("y", y)?;
    linearspan_core::validate_finite_slice_named("w", w)?;
    linearspan_core::exact::sum_triple_products(
        x.iter().zip(y).zip(w).map(|((&xi, &yi), &wi)| [xi, yi, wi]),
    )
}

#[inline(always)]
fn dot2_step(s: &mut f64, c: &mut f64, m: &mut f64, x: f64, y: f64) {
    let p = x * y;
    let ep = x.mul_add(y, -p);
    let t = *s + p;
    let v = t - *s;
    let es = (*s - (t - v)) + (p - v);
    *s = t;
    *c += ep + es;
    *m += p.abs();
}

#[inline(always)]
fn merge_dot2(left: (f64, f64), right: (f64, f64)) -> (f64, f64) {
    let s = left.0 + right.0;
    let v = s - left.0;
    let e = (left.0 - (s - v)) + (right.0 - v);
    (s, (left.1 + right.1) + e)
}

#[inline(always)]
fn dot2_4way(a: &[f64], b: &[f64]) -> (f64, f64) {
    let mut s = [0.0_f64; 4];
    let mut c = [0.0_f64; 4];
    let mut m = [0.0_f64; 4];

    let (chunks_a, rem_a) = a.as_chunks::<4>();
    let (chunks_b, rem_b) = b.as_chunks::<4>();
    for (ca, cb) in chunks_a.iter().zip(chunks_b) {
        for k in 0..4 {
            dot2_step(&mut s[k], &mut c[k], &mut m[k], ca[k], cb[k]);
        }
    }
    for (k, (&x, &y)) in rem_a.iter().zip(rem_b).enumerate() {
        dot2_step(&mut s[k], &mut c[k], &mut m[k], x, y);
    }

    let l01 = merge_dot2((s[0], c[0]), (s[1], c[1]));
    let l23 = merge_dot2((s[2], c[2]), (s[3], c[3]));
    let (sum, comp) = merge_dot2(l01, l23);
    let mag = (m[0] + m[1]) + (m[2] + m[3]);
    (sum + comp, mag)
}

fn compensated_dot_fast(a: &[f64], b: &[f64]) -> Option<f64> {
    let (total, mag) = crate::simd::try_dot2_4way_avx2(a, b).unwrap_or_else(|| {
        with_fma(
            #[inline(always)]
            || dot2_4way(a, b),
        )
    });
    // Keep |total| >= 2^-900 so cumulative subnormal two_prod rounding (< n * 2^-1075)
    // stays below 2^-115 * |total|, and cap (n/4 + 4)^2 * mag <= 2^44 * |total| so
    // the second-order Dot2 error stays below 2^-7 ULP before the final rounding.
    const MIN: f64 = f64::from_bits((1023 - 900) << 52);
    const MAX: f64 = f64::from_bits((1023 + 960) << 52);
    const COND_SCALE: f64 = f64::from_bits((1023 + 44) << 52);
    let abs_total = total.abs();
    let steps = (a.len() / 4 + 4) as f64;
    if (MIN..=MAX).contains(&abs_total)
        && steps < 67_108_864.0
        && (steps * steps) * mag <= COND_SCALE * abs_total
    {
        return Some(total);
    }
    if total == 0.0
        && mag == 0.0
        && a.iter()
            .zip(b)
            .fold(true, |ok, (&x, &y)| ok & ((x == 0.0) | (y == 0.0)))
    {
        return Some(0.0);
    }
    None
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
#[inline]
pub fn dot_f32(a: &[f32], b: &[f32]) -> Result<f64> {
    check_len2(a.len(), b.len(), "dot_f32 product")?;

    let sum = crate::simd::try_dot_f32_simd(a, b).unwrap_or_else(|| dot_f32_widened(a, b));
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
#[inline]
pub fn axpy(alpha: f64, x: &[f64], y: &mut [f64]) -> Result<()> {
    check_len2(x.len(), y.len(), "axpy vector length")?;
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

// Exponents strictly below 2046 (|v| < 2^1023, i.e. <= f64::MAX / 2) guarantee finite operands
// whose sum or difference cannot exceed f64::MAX. Exponents strictly below 1534 (|v| < 2^511)
// guarantee finite operands whose pairwise product satisfies |u * v| < 2^1022 <= f64::MAX / 2.
const ADD_SAFE_EXP_LIMIT: u64 = 2046_u64 << 52;
const MUL_SAFE_EXP_LIMIT: u64 = (1023 + 511) << 52;

#[inline(always)]
const fn add_safe(v: f64) -> bool {
    (v.to_bits() & (u64::MAX >> 1)) < ADD_SAFE_EXP_LIMIT
}

#[inline(always)]
const fn mul_safe(v: f64) -> bool {
    (v.to_bits() & (u64::MAX >> 1)) < MUL_SAFE_EXP_LIMIT
}

#[cold]
#[inline(never)]
fn err_dim_mismatch(context: &'static str, expected: usize, actual: usize) -> Error {
    Error::DimensionMismatch {
        context: context.to_owned(),
        expected,
        actual,
    }
}

#[cold]
#[inline(never)]
fn err_non_finite(name: &'static str, index: usize) -> Error {
    Error::NonFiniteInput {
        name: name.to_owned(),
        index,
    }
}

#[cold]
#[inline(never)]
fn err_instability(detail: &'static str) -> Error {
    Error::NumericalInstability {
        detail: detail.to_owned(),
    }
}

#[inline(always)]
fn check_len2(expected: usize, actual: usize, context: &'static str) -> Result<()> {
    if expected != actual {
        return Err(err_dim_mismatch(context, expected, actual));
    }
    Ok(())
}

#[inline(always)]
fn check_len3(
    dst_len: usize,
    a_len: usize,
    b_len: usize,
    in_ctx: &'static str,
    dst_ctx: &'static str,
) -> Result<()> {
    if a_len != b_len {
        return Err(err_dim_mismatch(in_ctx, a_len, b_len));
    }
    if dst_len != a_len {
        return Err(err_dim_mismatch(dst_ctx, a_len, dst_len));
    }
    Ok(())
}

#[cold]
#[inline(never)]
fn preflight_binary(
    a_name: &'static str,
    a: &[f64],
    b_name: &'static str,
    b: &[f64],
    detail: &'static str,
    op: impl Fn(f64, f64) -> f64,
) -> Result<()> {
    linearspan_core::validate_finite_slice_named(a_name, a)?;
    linearspan_core::validate_finite_slice_named(b_name, b)?;
    if !a.iter().zip(b).all(|(&u, &v)| op(u, v).is_finite()) {
        return Err(err_instability(detail));
    }
    Ok(())
}

#[cfg(not(all(feature = "simd", target_arch = "aarch64")))]
#[inline(always)]
fn binary_slices_scalar<const SUB: bool>(dst: &mut [f64], a: &[f64], b: &[f64]) {
    let n = dst.len().min(a.len()).min(b.len());
    let (cd, rd) = dst[..n].as_chunks_mut::<4>();
    let (ca, ra) = a[..n].as_chunks::<4>();
    let (cb, rb) = b[..n].as_chunks::<4>();
    for ((d, x), y) in cd.iter_mut().zip(ca).zip(cb) {
        if SUB {
            d[0] = x[0] - y[0];
            d[1] = x[1] - y[1];
            d[2] = x[2] - y[2];
            d[3] = x[3] - y[3];
        } else {
            d[0] = x[0] + y[0];
            d[1] = x[1] + y[1];
            d[2] = x[2] + y[2];
            d[3] = x[3] + y[3];
        }
    }
    for ((d, &x), &y) in rd.iter_mut().zip(ra).zip(rb) {
        *d = if SUB { x - y } else { x + y };
    }
}

#[cfg(not(all(feature = "simd", target_arch = "aarch64")))]
#[inline(always)]
fn binary_in_place_scalar<const SUB: bool>(dst: &mut [f64], rhs: &[f64]) {
    let n = dst.len().min(rhs.len());
    let (cd, rd) = dst[..n].as_chunks_mut::<4>();
    let (cr, rr) = rhs[..n].as_chunks::<4>();
    for (d, r) in cd.iter_mut().zip(cr) {
        if SUB {
            d[0] -= r[0];
            d[1] -= r[1];
            d[2] -= r[2];
            d[3] -= r[3];
        } else {
            d[0] += r[0];
            d[1] += r[1];
            d[2] += r[2];
            d[3] += r[3];
        }
    }
    for (d, &r) in rd.iter_mut().zip(rr) {
        if SUB {
            *d -= r;
        } else {
            *d += r;
        }
    }
}

#[cfg(not(all(feature = "simd", target_arch = "aarch64")))]
#[inline(always)]
fn scale_slices_scalar(dst: &mut [f64], alpha: f64, x: &[f64]) {
    let n = dst.len().min(x.len());
    let (cd, rd) = dst[..n].as_chunks_mut::<4>();
    let (cx, rx) = x[..n].as_chunks::<4>();
    for (d, vx) in cd.iter_mut().zip(cx) {
        d[0] = alpha * vx[0];
        d[1] = alpha * vx[1];
        d[2] = alpha * vx[2];
        d[3] = alpha * vx[3];
    }
    for (d, &v) in rd.iter_mut().zip(rx) {
        *d = alpha * v;
    }
}

#[cfg(not(all(feature = "simd", target_arch = "aarch64")))]
#[inline(always)]
fn hadamard_slices_scalar(dst: &mut [f64], a: &[f64], b: &[f64]) {
    let n = dst.len().min(a.len()).min(b.len());
    let (cd, rd) = dst[..n].as_chunks_mut::<4>();
    let (ca, ra) = a[..n].as_chunks::<4>();
    let (cb, rb) = b[..n].as_chunks::<4>();
    for ((d, ua), vb) in cd.iter_mut().zip(ca).zip(cb) {
        d[0] = ua[0] * vb[0];
        d[1] = ua[1] * vb[1];
        d[2] = ua[2] * vb[2];
        d[3] = ua[3] * vb[3];
    }
    for ((d, &u), &v) in rd.iter_mut().zip(ra).zip(rb) {
        *d = u * v;
    }
}

#[cold]
#[inline(never)]
fn vec_binary_in_place_slow<const SUB: bool>(dst: &mut [f64], rhs: &[f64]) -> Result<()> {
    let detail = if SUB {
        "vec_sub_in_place entry overflows f64"
    } else {
        "vec_add_in_place entry overflows f64"
    };
    preflight_binary("dst", dst, "rhs", rhs, detail, |d, r| {
        if SUB { d - r } else { d + r }
    })?;
    crate::simd::add_sub_in_place_dispatch::<SUB>(dst, rhs);
    Ok(())
}

#[cold]
#[inline(never)]
fn vec_binary_into_slow<const SUB: bool>(dst: &mut [f64], a: &[f64], b: &[f64]) -> Result<()> {
    let detail = if SUB {
        "vec_sub_into entry overflows f64"
    } else {
        "vec_add_into entry overflows f64"
    };
    preflight_binary(
        "a",
        a,
        "b",
        b,
        detail,
        |u, v| {
            if SUB { u - v } else { u + v }
        },
    )?;
    if SUB {
        crate::simd::sub_slices_dispatch(dst, a, b);
    } else {
        crate::simd::add_slices_dispatch(dst, a, b);
    }
    Ok(())
}

#[cold]
#[inline(never)]
fn scale_into_slow(dst: &mut [f64], alpha: f64, x: &[f64]) -> Result<()> {
    if !alpha.is_finite() {
        return Err(err_non_finite("alpha", 0));
    }
    linearspan_core::validate_finite_slice_named("x", x)?;
    if !x.iter().all(|&v| (alpha * v).is_finite()) {
        return Err(err_instability("scale_into entry overflows f64"));
    }
    crate::simd::scale_slices_dispatch(dst, alpha, x);
    Ok(())
}

#[cold]
#[inline(never)]
fn hadamard_mul_into_slow(dst: &mut [f64], a: &[f64], b: &[f64]) -> Result<()> {
    preflight_binary(
        "a",
        a,
        "b",
        b,
        "hadamard_mul_into entry overflows f64",
        |u, v| u * v,
    )?;
    crate::simd::hadamard_slices_dispatch(dst, a, b);
    Ok(())
}

#[cold]
#[inline(never)]
fn find_first_non_finite_x(x: &[f64]) -> Result<Option<usize>> {
    for (i, &v) in x.iter().enumerate() {
        if !v.is_finite() {
            return Err(err_non_finite("x", i));
        }
    }
    Err(err_non_finite("x", 0))
}

#[cold]
#[inline(never)]
fn xpby_beta_zero(x: &[f64], y: &mut [f64]) -> Result<()> {
    linearspan_core::validate_finite_slice_named("x", x)?;
    y.copy_from_slice(x);
    Ok(())
}

#[cold]
#[inline(never)]
fn xpby_slow(x: &[f64], beta: f64, y: &mut [f64]) -> Result<()> {
    if !beta.is_finite() {
        return Err(err_non_finite("beta", 0));
    }
    preflight_xpby(x, beta, y)?;
    crate::simd::xpby_slices_dispatch(x, beta, y);
    Ok(())
}

#[inline(always)]
fn vec_binary_in_place_impl<const SUB: bool>(
    dst: &mut [f64],
    rhs: &[f64],
    context: &'static str,
) -> Result<()> {
    check_len2(dst.len(), rhs.len(), context)?;
    if let Some(ok) = crate::simd::try_checked_binary_in_place_simd::<SUB>(dst, rhs) {
        return if ok {
            Ok(())
        } else {
            vec_binary_in_place_slow::<SUB>(dst, rhs)
        };
    }
    #[cfg(all(feature = "simd", target_arch = "aarch64"))]
    {
        if !crate::simd::try_slices_exp_lt2_avx2(dst, 2046, rhs, 2046).unwrap_or_else(|| {
            dst.iter()
                .zip(rhs)
                .fold(true, |acc, (&u, &v)| acc & add_safe(u) & add_safe(v))
        }) {
            return vec_binary_in_place_slow::<SUB>(dst, rhs);
        }
        crate::simd::add_sub_in_place_dispatch::<SUB>(dst, rhs);
        Ok(())
    }
    #[cfg(not(all(feature = "simd", target_arch = "aarch64")))]
    {
        let ok = dst
            .iter()
            .zip(rhs)
            .fold(true, |acc, (&u, &v)| acc & add_safe(u) & add_safe(v));
        if !ok {
            return vec_binary_in_place_slow::<SUB>(dst, rhs);
        }
        binary_in_place_scalar::<SUB>(dst, rhs);
        Ok(())
    }
}

#[inline(always)]
fn vec_binary_into_impl<const SUB: bool>(
    dst: &mut [f64],
    a: &[f64],
    b: &[f64],
    in_ctx: &'static str,
    dst_ctx: &'static str,
) -> Result<()> {
    check_len3(dst.len(), a.len(), b.len(), in_ctx, dst_ctx)?;
    if let Some(ok) = crate::simd::try_checked_binary_slices_simd::<SUB>(dst, a, b) {
        return if ok {
            Ok(())
        } else {
            vec_binary_into_slow::<SUB>(dst, a, b)
        };
    }
    #[cfg(all(feature = "simd", target_arch = "aarch64"))]
    {
        if !crate::simd::try_slices_exp_lt2_avx2(a, 2046, b, 2046).unwrap_or_else(|| {
            a.iter()
                .zip(b)
                .fold(true, |acc, (&u, &v)| acc & add_safe(u) & add_safe(v))
        }) {
            return vec_binary_into_slow::<SUB>(dst, a, b);
        }
        if SUB {
            crate::simd::sub_slices_dispatch(dst, a, b);
        } else {
            crate::simd::add_slices_dispatch(dst, a, b);
        }
        Ok(())
    }
    #[cfg(not(all(feature = "simd", target_arch = "aarch64")))]
    {
        let ok = a
            .iter()
            .zip(b)
            .fold(true, |acc, (&u, &v)| acc & add_safe(u) & add_safe(v));
        if !ok {
            return vec_binary_into_slow::<SUB>(dst, a, b);
        }
        binary_slices_scalar::<SUB>(dst, a, b);
        Ok(())
    }
}

/// Add `rhs` into `dst` elementwise in place (`dst[i] += rhs[i]`) using exact IEEE-754 addition.
///
/// Performs pure IEEE-754 addition without FMA contraction so scalar and SIMD builds agree to
/// `0` ULP. All inputs and potential sum overflows are checked before writing so any error leaves
/// `dst` completely unmodified.
///
/// # Errors
///
/// Returns [`Error::DimensionMismatch`] if `dst.len() != rhs.len()`,
/// [`Error::NonFiniteInput`] at the earliest non-finite entry in `dst` then `rhs`,
/// or [`Error::NumericalInstability`] if any `dst[i] + rhs[i]` overflows `f64::MAX`.
#[inline]
pub fn vec_add_in_place(dst: &mut [f64], rhs: &[f64]) -> Result<()> {
    vec_binary_in_place_impl::<false>(dst, rhs, "vec_add_in_place slice length")
}

/// Subtract `rhs` from `dst` elementwise in place (`dst[i] -= rhs[i]`) using exact IEEE-754
/// subtraction.
///
/// Performs pure IEEE-754 subtraction without FMA contraction so scalar and SIMD builds agree to
/// `0` ULP. All inputs and potential difference overflows are checked before writing so any error
/// leaves `dst` completely unmodified.
///
/// # Errors
///
/// Returns [`Error::DimensionMismatch`] if `dst.len() != rhs.len()`,
/// [`Error::NonFiniteInput`] at the earliest non-finite entry in `dst` then `rhs`,
/// or [`Error::NumericalInstability`] if any `dst[i] - rhs[i]` overflows `f64::MAX`.
#[inline]
pub fn vec_sub_in_place(dst: &mut [f64], rhs: &[f64]) -> Result<()> {
    vec_binary_in_place_impl::<true>(dst, rhs, "vec_sub_in_place slice length")
}

/// Write `dst[i] = a[i] + b[i]` using exact IEEE-754 addition without FMA contraction.
///
/// Pre-existing contents of `dst` are ignored on overwrite, and any error leaves `dst`
/// completely unmodified.
///
/// # Errors
///
/// Returns [`Error::DimensionMismatch`] if `a.len() != b.len()` or `dst.len() != a.len()`,
/// [`Error::NonFiniteInput`] at the earliest non-finite entry in `a` then `b`,
/// or [`Error::NumericalInstability`] if any `a[i] + b[i]` overflows `f64::MAX`.
#[inline]
pub fn vec_add_into(dst: &mut [f64], a: &[f64], b: &[f64]) -> Result<()> {
    vec_binary_into_impl::<false>(
        dst,
        a,
        b,
        "vec_add_into input length",
        "vec_add_into destination length",
    )
}

/// Write `dst[i] = a[i] - b[i]` using exact IEEE-754 subtraction without FMA contraction.
///
/// Pre-existing contents of `dst` are ignored on overwrite, and any error leaves `dst`
/// completely unmodified.
///
/// # Errors
///
/// Returns [`Error::DimensionMismatch`] if `a.len() != b.len()` or `dst.len() != a.len()`,
/// [`Error::NonFiniteInput`] at the earliest non-finite entry in `a` then `b`,
/// or [`Error::NumericalInstability`] if any `a[i] - b[i]` overflows `f64::MAX`.
#[inline]
pub fn vec_sub_into(dst: &mut [f64], a: &[f64], b: &[f64]) -> Result<()> {
    vec_binary_into_impl::<true>(
        dst,
        a,
        b,
        "vec_sub_into input length",
        "vec_sub_into destination length",
    )
}

/// Write `dst[i] = alpha * x[i]` with upfront finiteness and overflow validation.
///
/// Pre-existing contents of `dst` are ignored on overwrite, and any error leaves `dst`
/// completely unmodified.
///
/// # Errors
///
/// Returns [`Error::DimensionMismatch`] if `dst.len() != x.len()`,
/// [`Error::NonFiniteInput`] if `alpha` or any entry of `x` is non-finite,
/// or [`Error::NumericalInstability`] if any `alpha * x[i]` overflows `f64::MAX`.
#[inline]
pub fn scale_into(dst: &mut [f64], alpha: f64, x: &[f64]) -> Result<()> {
    check_len2(x.len(), dst.len(), "scale_into slice length")?;
    if !mul_safe(alpha) {
        return scale_into_slow(dst, alpha, x);
    }
    if let Some(ok) = crate::simd::try_scale_checked_simd(dst, alpha, x) {
        return if ok {
            Ok(())
        } else {
            scale_into_slow(dst, alpha, x)
        };
    }
    #[cfg(all(feature = "simd", target_arch = "aarch64"))]
    {
        if !crate::simd::try_slice_exp_lt_avx2(x, 1534)
            .unwrap_or_else(|| x.iter().fold(true, |acc, &v| acc & mul_safe(v)))
        {
            return scale_into_slow(dst, alpha, x);
        }
        crate::simd::scale_slices_dispatch(dst, alpha, x);
        Ok(())
    }
    #[cfg(not(all(feature = "simd", target_arch = "aarch64")))]
    {
        let ok = x.iter().fold(true, |acc, &v| acc & mul_safe(v));
        if !ok {
            return scale_into_slow(dst, alpha, x);
        }
        scale_slices_scalar(dst, alpha, x);
        Ok(())
    }
}

/// Write the elementwise Hadamard product `dst[i] = a[i] * b[i]`.
///
/// Pre-existing contents of `dst` are ignored on overwrite, and any error leaves `dst`
/// completely unmodified.
///
/// # Errors
///
/// Returns [`Error::DimensionMismatch`] if `a.len() != b.len()` or `dst.len() != a.len()`,
/// [`Error::NonFiniteInput`] at the earliest non-finite entry in `a` then `b`,
/// or [`Error::NumericalInstability`] if any `a[i] * b[i]` overflows `f64::MAX`.
#[inline]
pub fn hadamard_mul_into(dst: &mut [f64], a: &[f64], b: &[f64]) -> Result<()> {
    check_len3(
        dst.len(),
        a.len(),
        b.len(),
        "hadamard_mul_into input length",
        "hadamard_mul_into destination length",
    )?;
    if let Some(ok) = crate::simd::try_hadamard_checked_simd(dst, a, b) {
        return if ok {
            Ok(())
        } else {
            hadamard_mul_into_slow(dst, a, b)
        };
    }
    #[cfg(all(feature = "simd", target_arch = "aarch64"))]
    {
        if !crate::simd::try_slices_exp_lt2_avx2(a, 1534, b, 1534).unwrap_or_else(|| {
            a.iter()
                .zip(b)
                .fold(true, |acc, (&u, &v)| acc & mul_safe(u) & mul_safe(v))
        }) {
            return hadamard_mul_into_slow(dst, a, b);
        }
        crate::simd::hadamard_slices_dispatch(dst, a, b);
        Ok(())
    }
    #[cfg(not(all(feature = "simd", target_arch = "aarch64")))]
    {
        let ok = a
            .iter()
            .zip(b)
            .fold(true, |acc, (&u, &v)| acc & mul_safe(u) & mul_safe(v));
        if !ok {
            return hadamard_mul_into_slow(dst, a, b);
        }
        hadamard_slices_scalar(dst, a, b);
        Ok(())
    }
}

/// Return the earliest index maximizing `|x[i]|` (BLAS `idamax`), or `Ok(None)` if `x` is empty.
///
/// Ties in magnitude (`|x[i]| == |x[j]|`) break toward the smallest index.
///
/// # Examples
///
/// ```
/// use linearspan_blas::blas1::argmax_abs;
///
/// assert_eq!(argmax_abs(&[])?, None);
/// assert_eq!(argmax_abs(&[1.0, -4.0, 4.0, -2.0])?, Some(1));
/// # Ok::<(), linearspan_core::Error>(())
/// ```
///
/// # Errors
///
/// Returns [`Error::NonFiniteInput`] at the earliest non-finite entry (`NaN` or `±Inf`) of `x`.
#[inline]
pub fn argmax_abs(x: &[f64]) -> Result<Option<usize>> {
    if x.is_empty() {
        return Ok(None);
    }
    if let Some(res) = crate::simd::try_argmax_abs_simd(x) {
        return res;
    }
    let mut best_idx = 0_usize;
    let mut best_mag = -1_i64;
    for (i, &v) in x.iter().enumerate() {
        let m = (v.to_bits() & (u64::MAX >> 1)) as i64;
        if m > best_mag {
            best_mag = m;
            best_idx = i;
        }
    }
    if best_mag >= 0x7ff0_0000_0000_0000 {
        return find_first_non_finite_x(x);
    }
    Ok(Some(best_idx))
}

/// Update `y` in place via $y \leftarrow x + \beta y$ using fused multiply-add (`beta.mul_add(y[i], x[i])`).
///
/// When `beta == 0.0`, `y` is overwritten directly with `x` after validating `x`, ignoring any
/// pre-existing scratch contents in `y` without multiplying by `0.0`. All errors leave `y`
/// completely unmodified, and scalar and SIMD builds produce `0`-ULP identical results.
///
/// # Examples
///
/// ```
/// use linearspan_blas::blas1::xpby;
///
/// let mut y = [2.0, -4.0, 6.0];
/// xpby(&[1.0, 3.0, -1.0], 0.5, &mut y)?;
/// assert_eq!(y, [2.0, 1.0, 2.0]);
/// # Ok::<(), linearspan_core::Error>(())
/// ```
///
/// # Errors
///
/// Returns [`Error::DimensionMismatch`] if `x.len() != y.len()`,
/// [`Error::NonFiniteInput`] if `beta`, any entry of `x`, or (when `beta != 0.0`) any entry of
/// `y` is non-finite, or [`Error::NumericalInstability`] if any `x[i] + beta * y[i]` overflows
/// `f64::MAX`.
#[inline]
pub fn xpby(x: &[f64], beta: f64, y: &mut [f64]) -> Result<()> {
    check_len2(x.len(), y.len(), "xpby vector length")?;
    if beta == 0.0 {
        return xpby_beta_zero(x, y);
    }
    if !mul_safe(beta) {
        return xpby_slow(x, beta, y);
    }
    if let Some(ok) = crate::simd::try_xpby_checked_simd(x, beta, y) {
        return if ok { Ok(()) } else { xpby_slow(x, beta, y) };
    }
    #[cfg(all(feature = "simd", target_arch = "aarch64"))]
    {
        if !crate::simd::try_slices_exp_lt2_avx2(x, 2046, y, 1534).unwrap_or_else(|| {
            x.iter()
                .zip(y.iter())
                .fold(true, |acc, (&xi, &yi)| acc & add_safe(xi) & mul_safe(yi))
        }) {
            return xpby_slow(x, beta, y);
        }
    }
    #[cfg(not(all(feature = "simd", target_arch = "aarch64")))]
    {
        let ok = x
            .iter()
            .zip(y.iter())
            .fold(true, |acc, (&xi, &yi)| acc & add_safe(xi) & mul_safe(yi));
        if !ok {
            return xpby_slow(x, beta, y);
        }
    }
    crate::simd::xpby_slices_dispatch(x, beta, y);
    Ok(())
}

#[cold]
fn preflight_xpby(x: &[f64], beta: f64, y: &[f64]) -> Result<()> {
    linearspan_core::validate_finite_slice_named("x", x)?;
    linearspan_core::validate_finite_slice_named("y", y)?;
    let ok = with_fma(
        #[inline(always)]
        || {
            x.iter()
                .zip(y.iter())
                .all(|(&xi, &yi)| beta.mul_add(yi, xi).is_finite())
        },
    );
    if !ok {
        return Err(err_instability("xpby entry overflows f64"));
    }
    Ok(())
}

/// Widen every element of `src` from `f32` into `dst` as `f64` (`dst[i] = f64::from(src[i])`).
///
/// # Errors
///
/// Returns [`Error::DimensionMismatch`] if `src.len() != dst.len()`.
#[inline]
pub fn widen_f32_to_f64(src: &[f32], dst: &mut [f64]) -> Result<()> {
    check_len2(src.len(), dst.len(), "widen_f32_to_f64 slice length")?;
    crate::simd::widen_f32_slices_dispatch(src, dst);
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

#[inline]
fn check_tile_shape(
    (src_rows, src_cols): (usize, usize),
    (dst_rows, dst_cols): (usize, usize),
    context: &str,
) -> Result<()> {
    if src_rows != dst_rows {
        return Err(Error::DimensionMismatch {
            context: format!("{context} nrows"),
            expected: src_rows,
            actual: dst_rows,
        });
    }
    if src_cols != dst_cols {
        return Err(Error::DimensionMismatch {
            context: format!("{context} ncols"),
            expected: src_cols,
            actual: dst_cols,
        });
    }
    Ok(())
}

/// Shared blocked 4-column tile layout-transpose engine copying `dst[(r, c)] = convert(src[(r, c)])`.
fn transpose_tile_col_to_row_impl<T: Float, U: Float>(
    src: MatRef<'_, T>,
    mut dst: MatMut<'_, U>,
    context: &str,
    convert: impl Fn(T) -> U + Copy,
) -> Result<()> {
    check_tile_shape(src.shape(), dst.shape(), context)?;
    let nrows = src.nrows();
    let ncols = src.ncols();
    if nrows == 0 || ncols == 0 {
        return Ok(());
    }

    if let Some((src_data, ld)) = src.try_strided_col_major()
        && dst.is_row_major()
    {
        if let Some(res) = crate::simd::try_transpose_col_to_row_simd(
            src_data, ld, nrows, ncols, &mut dst, convert,
        ) {
            return res;
        }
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
        return Ok(());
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

/// Convert a `(nrows, ncols)` row-major tile `src` into column-major layout in `dst`
/// (`dst[(r, c)] = src[(r, c)]`) using L1d-friendly 4-row by 4-column blocked strips.
///
/// Works for both `f32` and `f64`, zero-copy strided row-major subviews, and L1d-padded
/// column-major destination views without modifying inter-column or inter-row padding.
/// Performs zero heap allocations.
///
/// # Errors
///
/// Returns [`Error::DimensionMismatch`] if `src.shape() != dst.shape()`.
pub fn transpose_tile_row_to_col<T: Float>(src: MatRef<'_, T>, dst: MatMut<'_, T>) -> Result<()> {
    check_tile_shape(src.shape(), dst.shape(), "transpose_tile_row_to_col")?;
    transpose_tile_col_to_row_impl(
        src.transpose(),
        dst.transpose_mut(),
        "transpose_tile_row_to_col",
        |v| v,
    )
}

/// Convert a `(nrows, ncols)` row-major tile `src` of `f32` or `f64` into a column-major `f64`
/// tile `dst` (`dst[(r, c)] = src[(r, c)].to_f64()`) in a single fused L1d-friendly blocked pass.
///
/// Designed for zero-allocation stack/workspace column-tile staging without modifying padding
/// outside the active span. Performs zero heap allocations.
///
/// # Errors
///
/// Returns [`Error::DimensionMismatch`] if `src.shape() != dst.shape()`.
pub fn transpose_tile_row_to_col_widening<T: Float>(
    src: MatRef<'_, T>,
    dst: MatMut<'_, f64>,
) -> Result<()> {
    check_tile_shape(
        src.shape(),
        dst.shape(),
        "transpose_tile_row_to_col_widening",
    )?;
    transpose_tile_col_to_row_impl(
        src.transpose(),
        dst.transpose_mut(),
        "transpose_tile_row_to_col_widening",
        Float::to_f64,
    )
}

#[cfg(test)]
mod tests {
    use linearspan_core::{Error, Mat, MatMut, MatRef};

    use super::{
        axpy, compensated_dot, dot, dot_f32, l1d_tile_row_stride, scal, transpose_tile_col_to_row,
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

    const fn pow2(exp: i32) -> f64 {
        f64::from_bits(((1023 + exp) as u64) << 52)
    }

    #[test]
    fn compensated_dot_recovers_short_and_same_lane_cancellation() {
        // Canonical short cancellation across permutations where 4-way FMA loses 1.0.
        assert_eq!(dot(&[1e20, 1.0, -1e20], &[1.0, 1.0, 1.0]).unwrap(), 0.0);
        for perm in [
            [1e20, 1.0, -1e20],
            [1e20, -1e20, 1.0],
            [1.0, 1e20, -1e20],
            [-1e20, 1.0, 1e20],
        ] {
            assert_eq!(compensated_dot(&perm, &[1.0, 1.0, 1.0]).unwrap(), 1.0);
        }

        // Fast-path two_prod low-limb retention without exact replay (condition ~2^37 <= 2^40):
        // (1 + 2^-27)^2 - (1 + 2^-26 - 2^-36) = 2^-36 + 2^-54, where ordinary dot drops 2^-54.
        let p_fast_a = [1.0 + pow2(-27), -(1.0 + pow2(-26) - pow2(-36))];
        let p_fast_b = [1.0 + pow2(-27), 1.0];
        let want_fast = pow2(-36) + pow2(-54);
        assert_eq!(dot(&p_fast_a, &p_fast_b).unwrap(), pow2(-36));
        assert_eq!(
            super::compensated_dot_fast(&p_fast_a, &p_fast_b),
            Some(want_fast)
        );
        assert_eq!(compensated_dot(&p_fast_a, &p_fast_b).unwrap(), want_fast);

        // Beyond 1/u condition (~2^55 > 2^53), raw Dot2 can lose multiple ULPs (e.g. 4 ULPs on
        // [2^80, 2^26, 2^-27 x 8, -2^80]), so the 2^44 guard triggers exact replay:
        let p_a = [1.0 + pow2(-27), -1.0, -pow2(-26)];
        let p_b = [1.0 + pow2(-27), 1.0, 1.0];
        assert_eq!(dot(&p_a, &p_b).unwrap(), 0.0);
        assert_eq!(super::compensated_dot_fast(&p_a, &p_b), None);
        assert_eq!(compensated_dot(&p_a, &p_b).unwrap(), pow2(-54));

        let mut ulp_loss_a = [0.0; 41];
        ulp_loss_a[0] = pow2(80);
        ulp_loss_a[4] = pow2(26);
        for k in 0..8 {
            ulp_loss_a[8 + 4 * k] = pow2(-27);
        }
        ulp_loss_a[40] = -pow2(80);
        assert_eq!(super::compensated_dot_fast(&ulp_loss_a, &[1.0; 41]), None);
        assert_eq!(
            compensated_dot(&ulp_loss_a, &[1.0; 41]).unwrap(),
            pow2(26) + pow2(-24)
        );

        // Multi-tier (> 106-bit) cancellation triggers exact replay and preserves 1.0.
        let multi = [1e40, 1e20, 1.0, -1e40, -1e20];
        assert_eq!(super::compensated_dot_fast(&multi, &[1.0; 5]), None);
        assert_eq!(compensated_dot(&multi, &[1.0; 5]).unwrap(), 1.0);
        let multi_shifted = [1e40, 1e20, 1e5, 1.0, -1e40, -1e20];
        assert_eq!(
            compensated_dot(&multi_shifted, &[1.0; 6]).unwrap(),
            100_001.0
        );

        // Explicit indices 0, 4, 8 in lane 0 plus all 4 lanes and tail lengths 0..17.
        let a_048 = [1e20, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, -1e20];
        assert_eq!(dot(&a_048, &[1.0; 9]).unwrap(), 0.0);
        assert_eq!(compensated_dot(&a_048, &[1.0; 9]).unwrap(), 1.0);

        let fast_big = pow2(30);
        let fast_small = 1.0 + pow2(-25);
        for lane in 0..4 {
            for tail in 0..17 {
                let len = lane + 9 + tail;
                let mut a_fast = vec![0.0; len];
                let b = vec![1.0; len];
                a_fast[lane] = fast_big;
                a_fast[lane + 4] = fast_small;
                a_fast[lane + 8] = -fast_big;
                // Moderate condition (~2^31) finishes directly on the fast Dot2 path.
                assert_eq!(super::compensated_dot_fast(&a_fast, &b), Some(fast_small));
                assert_eq!(compensated_dot(&a_fast, &b).unwrap(), fast_small);

                // Extreme condition (2e20) in the same lane triggers exact replay.
                let mut a_replay = vec![0.0; len];
                a_replay[lane] = 1e20;
                a_replay[lane + 4] = 1.0;
                a_replay[lane + 8] = -1e20;
                assert_eq!(dot(&a_replay, &b).unwrap(), 0.0);
                assert_eq!(compensated_dot(&a_replay, &b).unwrap(), 1.0);

                // Cross-lane cancellation across adjacent lanes and remainders.
                let mut a_cross = vec![0.0; len];
                a_cross[lane] = fast_big;
                a_cross[lane + 1] = fast_small;
                a_cross[lane + 2] = -fast_big;
                assert_eq!(super::compensated_dot_fast(&a_cross, &b), Some(fast_small));
                assert_eq!(compensated_dot(&a_cross, &b).unwrap(), fast_small);
            }
        }
    }

    #[test]
    fn compensated_dot_rejects_mismatched_and_nonfinite_inputs_including_zero_products() {
        assert_eq!(compensated_dot(&[], &[]).unwrap().to_bits(), 0);

        // Disjoint zero supports with signed zeros and huge inactive values finish fast.
        let z_a = [-0.0, 0.0, 1e200, 0.0, -1e200];
        let z_b = [1.0, -1.0, 0.0, -1e200, 0.0];
        assert_eq!(super::compensated_dot_fast(&z_a, &z_b), Some(0.0));
        assert_eq!(compensated_dot(&z_a, &z_b).unwrap().to_bits(), 0);

        // Upfront length check precedes element inspection.
        assert!(matches!(
            compensated_dot(&[1.0], &[]),
            Err(Error::DimensionMismatch {
                expected: 1,
                actual: 0,
                ..
            })
        ));
        assert!(matches!(
            compensated_dot(&[], &[1.0, 2.0]),
            Err(Error::DimensionMismatch {
                expected: 0,
                actual: 2,
                ..
            })
        ));
        assert!(matches!(
            compensated_dot(&[f64::NAN], &[]),
            Err(Error::DimensionMismatch { .. })
        ));

        // NaN * 0.0, Inf * 0.0, and -Inf * 0.0 fail closed in argument order (a before b).
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            for idx in 0..11 {
                let mut a = [0.0; 11];
                let b_zero = [0.0; 11];
                a[idx] = bad;
                assert_eq!(
                    compensated_dot(&a, &b_zero),
                    Err(Error::NonFiniteInput {
                        name: "a".to_owned(),
                        index: idx,
                    })
                );
                assert_eq!(
                    compensated_dot(&b_zero, &a),
                    Err(Error::NonFiniteInput {
                        name: "b".to_owned(),
                        index: idx,
                    })
                );
                // When both slices contain non-finite values, `a` is reported first.
                assert_eq!(
                    compensated_dot(&a, &[f64::NEG_INFINITY; 11]),
                    Err(Error::NonFiniteInput {
                        name: "a".to_owned(),
                        index: idx,
                    })
                );
            }
            assert_eq!(
                compensated_dot(&[1.0, bad], &[1.0, 2.0]),
                Err(Error::NonFiniteInput {
                    name: "a".to_owned(),
                    index: 1,
                })
            );
            assert_eq!(
                compensated_dot(&[1.0, 2.0], &[1.0, bad]),
                Err(Error::NonFiniteInput {
                    name: "b".to_owned(),
                    index: 1,
                })
            );
        }
    }

    #[test]
    fn compensated_dot_handles_overflow_cancelling_overflow_and_subnormal_underflow() {
        let tiny = f64::from_bits(1);

        // Genuine overflow fails closed with NumericalInstability.
        for (a, b) in [
            (&[f64::MAX][..], &[2.0][..]),
            (&[-f64::MAX][..], &[2.0][..]),
            (&[f64::MAX, f64::MAX][..], &[1.0, 1.0][..]),
            (&[f64::MAX, pow2(970)][..], &[1.0, 1.0][..]),
        ] {
            assert!(matches!(
                compensated_dot(a, b),
                Err(Error::NumericalInstability { .. })
            ));
        }

        // Just below the RNE overflow threshold rounds back to f64::MAX.
        assert_eq!(
            compensated_dot(&[f64::MAX, pow2(970), -tiny], &[1.0, 1.0, 1.0]).unwrap(),
            f64::MAX
        );

        // Cancelling intermediate overflows recover finite exact sums.
        assert_eq!(
            compensated_dot(&[1e308, 1e308, -1e308, -1e308], &[10.0; 4])
                .unwrap()
                .to_bits(),
            0
        );
        assert_eq!(
            compensated_dot(
                &[1e308, 1e308, 1.0, -1e308, -1e308],
                &[10.0, 10.0, 1.0, 10.0, 10.0]
            )
            .unwrap(),
            1.0
        );
        assert_eq!(
            compensated_dot(&[f64::MAX, tiny, -f64::MAX], &[2.0, 1.0, 2.0])
                .unwrap()
                .to_bits(),
            1
        );
        assert_eq!(
            compensated_dot(&[f64::MAX, -3.5, f64::MAX], &[f64::MAX, 1.0, -f64::MAX]).unwrap(),
            -3.5
        );

        // Normal factors whose product (< 2^-969) loses its two_prod FMA remainder (2^-1075 -> 0):
        // raw Dot2 gives 0.0, whereas exact replay recovers 2 * 2^-1075 = 2^-1074.
        assert_eq!(
            compensated_dot(&[pow2(-500)], &[pow2(-500)]).unwrap(),
            pow2(-1000)
        );
        let x = (1.0 + pow2(-38)) * pow2(-500);
        let y = (1.0 + pow2(-37)) * pow2(-500);
        let hi = x * y;
        assert_eq!(linearspan_core::two_prod(x, y), (hi, 0.0));
        assert_eq!(
            compensated_dot(&[x, x, -2.0 * hi], &[y, y, 1.0])
                .unwrap()
                .to_bits(),
            1
        );

        // All-positive subnormal products where each two_prod drops 2^-1075 still carry into 2^-1074.
        let sx = (1.0 + pow2(-25)) * pow2(-512);
        let sy = (1.0 + pow2(-26)) * pow2(-512);
        let raw_pair = 2.0 * (sx * sy);
        assert_eq!(
            compensated_dot(&[sx, sx], &[sy, sy]).unwrap().to_bits(),
            raw_pair.to_bits() + 1
        );

        // Two individually zero-rounded products (2^-1075 + 2^-1075) sum to 2^-1074.
        assert_eq!(
            compensated_dot(&[tiny, tiny], &[0.5, 0.5])
                .unwrap()
                .to_bits(),
            1
        );

        // Nonzero exact sum rounding to zero fails closed; exact cancellation and dominant
        // finite sums succeed.
        for (a, b) in [
            (&[pow2(-600)][..], &[pow2(-600)][..]),
            (&[tiny][..], &[0.5][..]),
        ] {
            assert!(matches!(
                compensated_dot(a, b),
                Err(Error::NumericalInstability { .. })
            ));
        }
        assert_eq!(
            compensated_dot(&[pow2(-600), pow2(-600)], &[pow2(-600), -pow2(-600)])
                .unwrap()
                .to_bits(),
            0
        );
        assert_eq!(
            compensated_dot(&[1.0, pow2(-600)], &[1.0, pow2(-600)]).unwrap(),
            1.0
        );
    }

    #[test]
    fn compensated_dot_matches_exact_oracle_and_scalar_lane_order_on_ill_conditioned_vectors() {
        fn next_f64(state: &mut u64) -> f64 {
            *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = *state;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^= z >> 31;
            ((z >> 11) as f64) * pow2(-52) - 1.0
        }

        fn scalar_dot2_ref(a: &[f64], b: &[f64]) -> (f64, f64) {
            let mut s = [0.0; 4];
            let mut c = [0.0; 4];
            let mut m = [0.0; 4];
            for (i, (&x, &y)) in a.iter().zip(b).enumerate() {
                let k = i & 3;
                let (p, ep) = linearspan_core::two_prod(x, y);
                let (t, es) = linearspan_core::two_sum(s[k], p);
                s[k] = t;
                c[k] += ep + es;
                m[k] += p.abs();
            }
            let (s01, e01) = linearspan_core::two_sum(s[0], s[1]);
            let c01 = (c[0] + c[1]) + e01;
            let (s23, e23) = linearspan_core::two_sum(s[2], s[3]);
            let c23 = (c[2] + c[3]) + e23;
            let (st, et) = linearspan_core::two_sum(s01, s23);
            let ct = (c01 + c23) + et;
            (st + ct, (m[0] + m[1]) + (m[2] + m[3]))
        }

        let lengths: &[usize] = if cfg!(miri) {
            &[1, 3, 4, 7, 8, 17]
        } else {
            &[1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 64, 513]
        };
        let trials = if cfg!(miri) { 2 } else { 12 };
        let mut seed = 0x1234_5678_9abc_def0_u64;

        for &n in lengths {
            for scale_exp in [0, 15, 30, 40, 60, 90] {
                for trial in 0..trials {
                    let mut a: Vec<f64> = (0..n).map(|_| next_f64(&mut seed)).collect();
                    let mut b: Vec<f64> = (0..n).map(|_| next_f64(&mut seed)).collect();
                    if n >= 2 && scale_exp > 0 {
                        let big = (1.0 + next_f64(&mut seed).abs()) * pow2(scale_exp);
                        let factor = 0.75 + 0.5 * next_f64(&mut seed).abs();
                        let i0 = trial % n;
                        let i1 = if i0 + 4 < n { i0 + 4 } else { (i0 + 1) % n };
                        a[i0] = big;
                        b[i0] = factor;
                        a[i1] = -big;
                        b[i1] = factor;
                    }

                    // Bitwise 0-ULP parity between with_fma fast kernel and pure-scalar reference.
                    let fast_pair = super::with_fma(
                        #[inline(always)]
                        || super::dot2_4way(&a, &b),
                    );
                    let ref_pair = scalar_dot2_ref(&a, &b);
                    assert_eq!(fast_pair.0.to_bits(), ref_pair.0.to_bits());
                    assert_eq!(fast_pair.1.to_bits(), ref_pair.1.to_bits());

                    let got = compensated_dot(&a, &b).unwrap();
                    let exact = linearspan_core::exact::sum_triple_products(
                        a.iter().zip(&b).map(|(&x, &y)| [x, y, 1.0]),
                    )
                    .unwrap();
                    if exact == 0.0 {
                        assert_eq!(got.to_bits(), 0);
                    } else {
                        assert_eq!(got.is_sign_positive(), exact.is_sign_positive());
                        let ulp_diff = got.to_bits().abs_diff(exact.to_bits());
                        assert!(
                            ulp_diff <= 1,
                            "n={n} exp={scale_exp} got={got:e} exact={exact:e} ulp_diff={ulp_diff}"
                        );
                    }

                    // Alignment invariance across padded buffers with NaN sentinels.
                    let off_a = (trial + 1) % 7;
                    let off_b = (trial + 3) % 7;
                    let mut pad_a = vec![f64::NAN; n + 8];
                    let mut pad_b = vec![f64::NAN; n + 8];
                    pad_a[off_a..off_a + n].copy_from_slice(&a);
                    pad_b[off_b..off_b + n].copy_from_slice(&b);
                    let aligned_got =
                        compensated_dot(&pad_a[off_a..off_a + n], &pad_b[off_b..off_b + n])
                            .unwrap();
                    assert_eq!(aligned_got.to_bits(), got.to_bits());
                }
            }
        }
    }

    #[test]
    fn checked_elementwise_add_sub_scale_hadamard_and_xpby_preserve_ieee_and_fail_closed() {
        use super::{
            hadamard_mul_into, scale_into, vec_add_in_place, vec_add_into, vec_sub_in_place,
            vec_sub_into, xpby,
        };

        let tiny = f64::from_bits(1);
        let half_ulp_1 = pow2(-53);
        let ulp_1 = pow2(-52);

        // Exact IEEE-754 signed-zero, round-to-nearest-even tie, subnormal, and top-octave cases
        // across tail lengths 0..=9 without spurious FMA distortion.
        let a = [
            -0.0,
            0.0,
            1.0,
            1.0 + ulp_1,
            tiny,
            f64::MIN_POSITIVE,
            f64::MAX / 2.0,
            0.5 * f64::MAX,
            -3.25,
        ];
        let b = [
            -0.0,
            -0.0,
            half_ulp_1,
            half_ulp_1,
            tiny,
            -tiny,
            f64::MAX / 2.0,
            -0.5 * f64::MAX,
            1.5,
        ];
        // Also verify MAX + (-MAX) == 0.0 and MAX - (-MAX) -> NumericalInstability (dst untouched).
        let mut cancel_out = [f64::NAN];
        vec_add_into(&mut cancel_out, &[f64::MAX], &[-f64::MAX]).unwrap();
        assert_eq!(cancel_out[0], 0.0);
        let mut ovf_out = [42.0];
        assert!(matches!(
            vec_sub_into(&mut ovf_out, &[f64::MAX], &[-f64::MAX]),
            Err(Error::NumericalInstability { .. })
        ));
        assert_eq!(ovf_out, [42.0]);
        for len in 0..=a.len() {
            // Poison destination with NaN to ensure *_into overwrites without reading old dst.
            let mut add_out = vec![f64::NAN; len];
            let mut sub_out = vec![f64::NAN; len];
            let mut mul_out = vec![f64::NAN; len];
            let mut scl_out = vec![f64::NAN; len];
            vec_add_into(&mut add_out, &a[..len], &b[..len]).unwrap();
            vec_sub_into(&mut sub_out, &a[..len], &b[..len]).unwrap();
            scale_into(&mut scl_out, -0.5, &a[..len]).unwrap();

            let mut add_ip = a[..len].to_vec();
            let mut sub_ip = a[..len].to_vec();
            vec_add_in_place(&mut add_ip, &b[..len]).unwrap();
            vec_sub_in_place(&mut sub_ip, &b[..len]).unwrap();

            for i in 0..len {
                let want_add = a[i] + b[i];
                let want_sub = a[i] - b[i];
                let want_scl = -0.5 * a[i];
                assert_eq!(add_out[i].to_bits(), want_add.to_bits());
                assert_eq!(add_ip[i].to_bits(), want_add.to_bits());
                assert_eq!(sub_out[i].to_bits(), want_sub.to_bits());
                assert_eq!(sub_ip[i].to_bits(), want_sub.to_bits());
                assert_eq!(scl_out[i].to_bits(), want_scl.to_bits());
            }

            // Hadamard product including gradual underflow to 0.0 and cross-scale cancellation.
            let ha: Vec<f64> = (0..len)
                .map(|i| match i % 4 {
                    0 => 1e-200,
                    1 => 1e300,
                    2 => -0.0,
                    _ => (i as f64) + 1.25,
                })
                .collect();
            let hb: Vec<f64> = (0..len)
                .map(|i| match i % 4 {
                    0 => 1e-200,
                    1 => 1e-300,
                    2 => 5.0,
                    _ => -2.5,
                })
                .collect();
            hadamard_mul_into(&mut mul_out, &ha, &hb).unwrap();
            for i in 0..len {
                assert_eq!(mul_out[i].to_bits(), (ha[i] * hb[i]).to_bits());
            }

            // xpby: `beta == 0.0` overwrites poisoned `NaN` destination; `beta != 0.0` matches FMA.
            let mut y_zero = vec![f64::NAN; len];
            xpby(&a[..len], 0.0, &mut y_zero).unwrap();
            for i in 0..len {
                assert_eq!(y_zero[i].to_bits(), a[i].to_bits());
            }

            let mut y_fma = b[..len].to_vec();
            xpby(&a[..len], 0.375, &mut y_fma).unwrap();
            for i in 0..len {
                let want = 0.375_f64.mul_add(b[i], a[i]);
                assert_eq!(y_fma[i].to_bits(), want.to_bits());
            }
        }

        // Fail-closed preservation of `dst`/`y` on DimensionMismatch, NonFiniteInput, and
        // late-index NumericalInstability (overflow at index 4 after 4 valid prefix items!).
        let sentinel = [42.0_f64, -7.5, 0.0, 13.0, 99.0];

        let mut dst = sentinel;
        assert!(matches!(
            vec_add_in_place(&mut dst, &[1.0; 4]),
            Err(Error::DimensionMismatch { .. })
        ));
        assert_eq!(dst, sentinel);

        // 99.0 < 0.5 * ulp(f64::MAX), so 99.0 + f64::MAX rounds back to finite f64::MAX.
        vec_add_in_place(&mut dst, &[1.0, 2.0, 3.0, 4.0, f64::MAX]).unwrap();
        assert_eq!(dst, [43.0, -5.5, 3.0, 17.0, f64::MAX]);

        let mut dst = [1.0, 2.0, 3.0, 4.0, f64::MAX];
        let before = dst;
        assert!(matches!(
            vec_add_in_place(&mut dst, &[10.0, 20.0, 30.0, 40.0, pow2(970)]),
            Err(Error::NumericalInstability { .. })
        ));
        assert_eq!(dst, before);

        let mut dst = [1.0, 2.0, 3.0, 4.0, -f64::MAX];
        let before = dst;
        assert!(matches!(
            vec_sub_in_place(&mut dst, &[10.0, 20.0, 30.0, 40.0, pow2(970)]),
            Err(Error::NumericalInstability { .. })
        ));
        assert_eq!(dst, before);

        let mut dst = sentinel;
        assert!(matches!(
            vec_add_into(
                &mut dst,
                &[1.0, 2.0, 3.0, 4.0, f64::MAX],
                &[1.0, 2.0, 3.0, 4.0, f64::MAX]
            ),
            Err(Error::NumericalInstability { .. })
        ));
        assert_eq!(dst, sentinel);

        assert!(matches!(
            vec_sub_into(
                &mut dst,
                &[1.0, 2.0, 3.0, 4.0, f64::MAX],
                &[1.0, 2.0, 3.0, 4.0, -f64::MAX]
            ),
            Err(Error::NumericalInstability { .. })
        ));
        assert_eq!(dst, sentinel);

        assert!(matches!(
            scale_into(&mut dst, 2.0, &[1.0, 2.0, 3.0, 4.0, f64::MAX]),
            Err(Error::NumericalInstability { .. })
        ));
        assert_eq!(dst, sentinel);

        assert!(matches!(
            scale_into(&mut [], f64::NAN, &[]),
            Err(Error::NonFiniteInput { ref name, index: 0 }) if name == "alpha"
        ));

        assert!(matches!(
            hadamard_mul_into(
                &mut dst,
                &[1.0, 2.0, 3.0, 4.0, 1e200],
                &[1.0, 2.0, 3.0, 4.0, 1e200]
            ),
            Err(Error::NumericalInstability { .. })
        ));
        assert_eq!(dst, sentinel);

        assert!(matches!(
            hadamard_mul_into(
                &mut dst,
                &[1.0, 2.0, 3.0, 0.0, 5.0],
                &[1.0, 2.0, 3.0, f64::NAN, 5.0]
            ),
            Err(Error::NonFiniteInput { ref name, index: 3 }) if name == "b"
        ));
        assert_eq!(dst, sentinel);

        let mut y = sentinel;
        assert!(matches!(
            xpby(&[1.0, 2.0, 3.0, 4.0, f64::MAX], 1e306, &mut y),
            Err(Error::NumericalInstability { .. })
        ));
        assert_eq!(y, sentinel);

        assert!(matches!(
            xpby(&[1.0, 2.0, f64::INFINITY, 4.0, 5.0], 0.0, &mut y),
            Err(Error::NonFiniteInput { ref name, index: 2 }) if name == "x"
        ));
        assert_eq!(y, sentinel);

        assert!(matches!(
            xpby(&[], f64::NEG_INFINITY, &mut []),
            Err(Error::NonFiniteInput { ref name, index: 0 }) if name == "beta"
        ));
    }

    #[test]
    fn argmax_abs_handles_empty_ties_signed_zeros_subnormals_and_non_finite() {
        use super::argmax_abs;

        let tiny = f64::from_bits(1);
        assert_eq!(argmax_abs(&[]).unwrap(), None);
        assert_eq!(argmax_abs(&[-0.0, 0.0, -0.0]).unwrap(), Some(0));
        assert_eq!(argmax_abs(&[0.0, -tiny, tiny]).unwrap(), Some(1));
        assert_eq!(
            argmax_abs(&[1.5, -7.25, 7.25, -7.25, 3.0]).unwrap(),
            Some(1)
        );
        assert_eq!(argmax_abs(&[-f64::MAX, f64::MAX]).unwrap(), Some(0));

        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert_eq!(
                argmax_abs(&[1.0, -9.0, bad, f64::NAN]),
                Err(Error::NonFiniteInput {
                    name: "x".to_owned(),
                    index: 2,
                })
            );
        }
    }

    #[test]
    fn weighted_dot_handles_cancellation_signed_weights_extreme_scales_and_errors() {
        use super::weighted_dot;

        let tiny = f64::from_bits(1);

        // Empty and dimension mismatches.
        assert_eq!(weighted_dot(&[], &[], &[]).unwrap(), 0.0);
        assert!(matches!(
            weighted_dot(&[1.0], &[1.0, 2.0], &[1.0]),
            Err(Error::DimensionMismatch { .. })
        ));
        assert!(matches!(
            weighted_dot(&[1.0, 2.0], &[1.0, 2.0], &[1.0]),
            Err(Error::DimensionMismatch { .. })
        ));

        // Disjoint zero supports on fast path and signed weights.
        assert_eq!(
            weighted_dot(&[0.0, 5.0, -3.0], &[2.0, 0.0, 4.0], &[7.0, -9.0, 0.0])
                .unwrap()
                .to_bits(),
            0
        );
        assert_eq!(
            weighted_dot(&[2.0, 3.0], &[4.0, 5.0], &[1.0, -2.0]).unwrap(),
            8.0 - 30.0
        );

        // Short and stride-4 same-lane cancellation (`[1e20, 1.0, -1e20]` and fast-path `1e10`).
        assert_eq!(
            weighted_dot(&[1e20, 1.0, -1e20], &[1.0, 1.0, 1.0], &[2.5, 3.0, 2.5]).unwrap(),
            3.0
        );
        assert_eq!(
            super::weighted_dot_fast(&[1e10, 1.0, -1e10], &[1.0, 1.0, 1.0], &[2.5, 3.0, 2.5]),
            Some(3.0)
        );
        let x_lane = [1e20, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, -1e20];
        let y_lane = [2.0; 9];
        let w_lane = [-3.0, 1.0, 1.0, 1.0, 0.5, 1.0, 1.0, 1.0, -3.0];
        assert_eq!(weighted_dot(&x_lane, &y_lane, &w_lane).unwrap(), 1.0);

        // Extreme cross-factor scaling where `(x * y)` alone underflows to 0 or loses subnormal
        // mantissa bits before multiplying by `w = 2^1000`, or `(x * y)` overflows before `w`
        // scales it back into finite range!
        assert_eq!(
            weighted_dot(
                &[pow2(-600), 1.0],
                &[pow2(-600), 1.0],
                &[pow2(1000), pow2(-200)]
            )
            .unwrap(),
            pow2(-199)
        );
        let ux = (1.0 + pow2(-30)) * pow2(-500);
        let uy = (1.0 + pow2(-30)) * pow2(-500);
        let exact_scaled =
            linearspan_core::exact::sum_triple_products([[ux, uy, pow2(1000)]]).unwrap();
        assert_eq!(
            weighted_dot(&[ux], &[uy], &[pow2(1000)]).unwrap().to_bits(),
            exact_scaled.to_bits()
        );
        assert_eq!(
            weighted_dot(&[pow2(600)], &[pow2(600)], &[pow2(-1000)]).unwrap(),
            pow2(200)
        );

        // Cancelling overflow vs genuine overflow and underflow-to-zero.
        assert_eq!(
            weighted_dot(
                &[1e200, 1.0, -1e200],
                &[1e200, 2.5, 1e200],
                &[1e200, 2.0, 1e200]
            )
            .unwrap(),
            5.0
        );
        assert!(matches!(
            weighted_dot(&[1e200], &[1e200], &[1.0]),
            Err(Error::NumericalInstability { .. })
        ));
        assert!(matches!(
            weighted_dot(&[tiny], &[0.5], &[1.0]),
            Err(Error::NumericalInstability { .. })
        ));

        // Non-finite inputs masked by 0.0 still fail closed at earliest argument/index.
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert_eq!(
                weighted_dot(&[0.0, bad], &[0.0, 0.0], &[0.0, 0.0]),
                Err(Error::NonFiniteInput {
                    name: "x".to_owned(),
                    index: 1,
                })
            );
            assert_eq!(
                weighted_dot(&[0.0, 0.0], &[0.0, bad], &[0.0, 0.0]),
                Err(Error::NonFiniteInput {
                    name: "y".to_owned(),
                    index: 1,
                })
            );
            assert_eq!(
                weighted_dot(&[0.0, 0.0], &[0.0, 0.0], &[0.0, bad]),
                Err(Error::NonFiniteInput {
                    name: "w".to_owned(),
                    index: 1,
                })
            );
        }
    }

    #[test]
    fn transpose_tile_row_to_col_and_widening_match_strided_padded_and_empty_views() {
        use super::{transpose_tile_row_to_col, transpose_tile_row_to_col_widening};

        let shapes: &[(usize, usize)] = if cfg!(miri) {
            &[(0, 4), (4, 0), (4, 5), (5, 1), (129, 7)]
        } else {
            &[
                (0, 0),
                (0, 5),
                (3, 0),
                (1, 1),
                (2, 7),
                (4, 4),
                (4, 5),
                (5, 1),
                (64, 65),
                (129, 65),
            ]
        };

        for &(m, n) in shapes {
            if m == 0 || n == 0 {
                let src32 = Mat::<f32>::zeros_row_major(m, n);
                let mut dst32 = Mat::<f32>::zeros(m, n);
                let mut dst64 = Mat::<f64>::zeros(m, n);
                transpose_tile_row_to_col(src32.as_ref(), dst32.as_mut()).unwrap();
                transpose_tile_row_to_col_widening(src32.as_ref(), dst64.as_mut()).unwrap();
                continue;
            }
            let src_stride = l1d_tile_row_stride(n) + 2;
            let dst_ld = l1d_tile_row_stride(m) + 3;
            let src_len = (m - 1) * src_stride + n;
            let dst_len = (n - 1) * dst_ld + m;
            let mut input = vec![f32::NAN; src_len + 2];
            let mut out_widen = vec![-55.0_f64; dst_len + 2];
            let mut want_widen = out_widen.clone();
            let mut out_same = vec![-55.0_f32; dst_len + 2];

            for r in 0..m {
                for c in 0..n {
                    let val = match (r * n + c) % 19 {
                        0 => -0.0_f32,
                        1 => f32::from_bits(1),
                        2 => f32::from_bits(0x7fc0_0456),
                        _ => ((r * 31 + c * 7) as f32) * 0.25 - 10.0,
                    };
                    input[1 + r * src_stride + c] = val;
                    want_widen[1 + r + c * dst_ld] = f64::from(val);
                }
            }

            let src = MatRef::from_strided_slice(&input[1..=src_len], m, n, src_stride, 1).unwrap();
            let dst_w =
                MatMut::from_strided_slice_mut(&mut out_widen[1..=dst_len], m, n, 1, dst_ld)
                    .unwrap();
            transpose_tile_row_to_col_widening(src, dst_w).unwrap();
            for (got, want) in out_widen.iter().zip(&want_widen) {
                assert!(got.to_bits() == want.to_bits() || (got.is_nan() && want.is_nan()));
            }

            let dst_s = MatMut::from_strided_slice_mut(&mut out_same[1..=dst_len], m, n, 1, dst_ld)
                .unwrap();
            transpose_tile_row_to_col(src, dst_s).unwrap();
            for (pos, got) in out_same.iter().enumerate() {
                let idx = pos.saturating_sub(1);
                let (c, r) = (idx / dst_ld, idx % dst_ld);
                let want = if pos > 0 && pos <= dst_len && r < m && c < n {
                    input[1 + r * src_stride + c]
                } else {
                    -55.0_f32
                };
                assert_eq!(got.to_bits(), want.to_bits());
            }
        }

        // General non-unit-stride fallback + exact caller dimension mismatch diagnostics.
        let full = Mat::<f64>::from_fn(6, 8, |r, c| (r * 10 + c) as f64);
        let strided_src =
            MatRef::from_strided_slice(full.try_as_col_major_slice().unwrap(), 3, 4, 2, 12)
                .unwrap();
        let mut col_dst = Mat::<f64>::zeros(3, 4);
        transpose_tile_row_to_col(strided_src, col_dst.as_mut()).unwrap();
        for r in 0..3 {
            for c in 0..4 {
                assert_eq!(col_dst[(r, c)], strided_src[(r, c)]);
            }
        }

        let mut bad_rows = Mat::<f64>::zeros(5, 4);
        assert!(matches!(
            transpose_tile_row_to_col(strided_src, bad_rows.as_mut()),
            Err(Error::DimensionMismatch {
                ref context,
                expected: 3,
                actual: 5,
            }) if context == "transpose_tile_row_to_col nrows"
        ));
        let mut bad_cols = Mat::<f64>::zeros(3, 6);
        assert!(matches!(
            transpose_tile_row_to_col_widening(strided_src, bad_cols.as_mut()),
            Err(Error::DimensionMismatch {
                ref context,
                expected: 4,
                actual: 6,
            }) if context == "transpose_tile_row_to_col_widening ncols"
        ));
    }
}
