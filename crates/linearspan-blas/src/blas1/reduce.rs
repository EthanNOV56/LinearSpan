//! Deterministic `Tree-16` and compensated Level-1 BLAS reductions.

use core::sync::atomic::{AtomicU64, Ordering};

use linearspan_core::{Error, Par, Result};

use super::{check_len2, with_fma};
use crate::products::ordinary;
use crate::simd::dot_dispatch;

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
    if a.len() < TREE16_BLOCK {
        return ordered_dot(a, b);
    }
    if a.len() >= TREE16_BLOCK && a.len() == b.len() {
        return long_dot(a, b).map_or_else(|| recover_dot(a, b), Ok);
    }
    ordered_dot(a, b)
}

/// Compute the inner product of two equal-length slices with IEEE-754 gradual underflow.
///
/// Matches [`dot`] across all normal-range, exact-cancellation, non-finite, and overflow
/// inputs, while accepting mathematically nonzero inner products that underflow into the
/// binary64 subnormal range or round to `±0.0` (`|sum| <= 2^-1075`) instead of returning
/// [`Error::NumericalInstability`].
///
/// Below 512 entries, evaluates four ordered FMA lanes (`((s0 + s1) + (s2 + s3)) + rem`) and
/// retries non-finite sums via
/// [`sum_triple_products_gradual`](linearspan_core::exact::sum_triple_products_gradual).
/// At 512 entries and above, evaluates the deterministic `Tree-16` block reduction and
/// certifies provably underflowing inputs (`|a_i|, |b_i| < 2^(exp_lim - 1023)` with
/// `n * 2^(2*exp_lim - 2046) <= 2^-1075`) in a single SIMD pass without invoking exact
/// replay. Performs zero heap allocations on success.
///
/// # Errors
///
/// Returns [`Error::DimensionMismatch`] for unequal lengths,
/// [`Error::NonFiniteInput`] for the first non-finite value in `a` then `b`,
/// or [`Error::NumericalInstability`] if the exact inner product overflows `f64::MAX`.
#[inline(always)]
pub fn dot_gradual(a: &[f64], b: &[f64]) -> Result<f64> {
    #[cfg(any(
        all(
            target_arch = "x86_64",
            target_feature = "avx2",
            target_feature = "fma"
        ),
        all(target_arch = "aarch64", target_feature = "neon")
    ))]
    if a.len() < TREE16_BLOCK {
        return ordered_dot_gradual(a, b);
    }
    if a.len() >= TREE16_BLOCK && a.len() == b.len() {
        return long_dot_gradual(a, b).map_or_else(|| recover_dot_gradual(a, b), Ok);
    }
    ordered_dot_gradual(a, b)
}

#[inline(always)]
fn ordered_dot_gradual(a: &[f64], b: &[f64]) -> Result<f64> {
    if let Some(sum) = dot_4way(a, b)? {
        return Ok(sum);
    }
    recover_dot_gradual(a, b)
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

// Canonical Tree-16 block-reduction topology: B = 512 elements per block,
// L = 16 independent lanes (32 terms per lane per full block). All block
// boundaries are relative to the slice start, independent of slice address
// or SIMD width (`Scalar == NEON == AVX2 == AVX-512` to 0 ULP).
const TREE16_BLOCK: usize = 512;
const TREE16_LANES: usize = 16;
const MAX_SUPER_CHUNKS: usize = 64;

// Left-complete binary tree over block scalars `b_0 .. b_{K-1}`.
// A set bit at level `i` of `count` holds the tree sum of `2^i` adjacent blocks.
// Preserves left-to-right operand order (`left + right`) at every merge node.
pub(crate) struct BlockTree {
    levels: [f64; 64],
    count: usize,
}

impl BlockTree {
    #[inline(always)]
    pub(crate) fn new() -> Self {
        Self {
            levels: [0.0; 64],
            count: 0,
        }
    }

    #[inline(always)]
    #[allow(
        clippy::assign_op_pattern,
        reason = "preserve left-to-right IEEE-754 operand order for NaN payload determinism"
    )]
    pub(crate) fn push(&mut self, mut value: f64) {
        let level = self.count.trailing_ones() as usize;
        for &left in &self.levels[..level] {
            value = left + value;
        }
        self.levels[level] = value;
        self.count += 1;
    }

    // Merge remaining right-to-left power-of-two intervals while keeping
    // `left + right` operand order, with zero padding additions.
    #[inline(always)]
    #[allow(
        clippy::assign_op_pattern,
        reason = "preserve left-to-right IEEE-754 operand order for NaN payload determinism"
    )]
    pub(crate) fn finish(&self) -> f64 {
        let mut n = self.count;
        if n == 0 {
            return 0.0;
        }
        let mut value = self.levels[n.trailing_zeros() as usize];
        n &= n - 1;
        while n != 0 {
            value = self.levels[n.trailing_zeros() as usize] + value;
            n &= n - 1;
        }
        value
    }
}

/// Canonical two-level 16-to-1 lane reduction matching Scalar, NEON, AVX2, and AVX-512 to `0` ULP:
/// `lanes4[k] = (v[k] + v[k + 4]) + (v[k + 8] + v[k + 12])`,
/// `out = (lanes4[0] + lanes4[1]) + (lanes4[2] + lanes4[3])`.
#[inline(always)]
pub(crate) fn reduce_lanes_16(v: [f64; TREE16_LANES]) -> f64 {
    let l0 = (v[0] + v[4]) + (v[8] + v[12]);
    let l1 = (v[1] + v[5]) + (v[9] + v[13]);
    let l2 = (v[2] + v[6]) + (v[10] + v[14]);
    let l3 = (v[3] + v[7]) + (v[11] + v[15]);
    (l0 + l1) + (l2 + l3)
}

/// Zero-overhead short-block `Tree-16` identity for `1 <= m < 16`.
///
/// Each element `x[t]` is mapped to a lane value `u_t = term(x[t])` (never `-0.0`, since every
/// lane starts at `+0.0`). Because `u + (+0.0) == u` is a strict IEEE-754 bitwise identity when
/// `u` is not `-0.0`, unpopulated lanes `t >= m` need not be materialized.
#[inline(always)]
fn reduce_short_16<T: Copy>(x: &[T], mut term: impl FnMut(T) -> f64) -> f64 {
    let m = x.len();
    if m == 1 {
        return term(x[0]);
    }
    if m <= 4 {
        let v0 = term(x[0]);
        let v1 = term(x[1]);
        let v2 = if m > 2 { term(x[2]) } else { 0.0 };
        let v3 = if m > 3 { term(x[3]) } else { 0.0 };
        return (v0 + v1) + (v2 + v3);
    }
    if m <= 8 {
        let mut l = [term(x[0]), term(x[1]), term(x[2]), term(x[3])];
        for (slot, &v) in l.iter_mut().zip(&x[4..]) {
            *slot += term(v);
        }
        return (l[0] + l[1]) + (l[2] + l[3]);
    }
    let mut l01 = [term(x[0]), term(x[1]), term(x[2]), term(x[3])];
    for (slot, &v) in l01.iter_mut().zip(&x[4..8]) {
        *slot += term(v);
    }
    let mut l23 = [0.0_f64; 4];
    let split = m.min(12);
    for (slot, &v) in l23.iter_mut().zip(&x[8..split]) {
        *slot = term(v);
    }
    for (slot, &v) in l23.iter_mut().zip(&x[split..]) {
        *slot += term(v);
    }
    ((l01[0] + l23[0]) + (l01[1] + l23[1])) + ((l01[2] + l23[2]) + (l01[3] + l23[3]))
}

#[inline(always)]
fn slice_block<T>(x: &[T], q: usize) -> &[T] {
    let start = q * TREE16_BLOCK;
    let end = start.saturating_add(TREE16_BLOCK).min(x.len());
    &x[start..end]
}

/// Deterministically fold `num_blocks` block scalars into the canonical `BlockTree`
/// across `par` with strictly `0`-ULP `1T == NT` parity and `0` heap allocations
/// (stack `[AtomicU64; 64]` = 512 B).
///
/// Dyadic super-chunking chooses $G = 2^g$ with $g = \max(0, \lceil \log_2 K \rceil - 6)$,
/// yielding $M = \lceil K / G \rceil \in [1, 64]$ super-chunks whose boundaries align with
/// the top split $P = 2^{\lceil \log_2 K \rceil - 1}$ of the left-complete binary tree.
#[inline(always)]
pub(crate) fn reduce_blocks_par(
    par: Par,
    num_blocks: usize,
    eval_block: impl Fn(usize) -> f64 + Sync,
) -> f64 {
    if num_blocks == 0 {
        return 0.0;
    }
    if matches!(par, Par::Seq | Par::Threads(0 | 1)) || num_blocks == 1 {
        let mut tree = BlockTree::new();
        for q in 0..num_blocks {
            tree.push(eval_block(q));
        }
        return tree.finish();
    }
    let log2_ceil = num_blocks.next_power_of_two().trailing_zeros();
    let super_blocks = 1_usize << log2_ceil.saturating_sub(6);
    let num_chunks = num_blocks.div_ceil(super_blocks);
    let partials = [const { AtomicU64::new(0) }; MAX_SUPER_CHUNKS];
    linearspan_core::execute_chunks(par, num_chunks, 1, |c_start, c_end| {
        for (offset, slot) in partials[c_start..c_end].iter().enumerate() {
            let m = c_start + offset;
            let b_start = m * super_blocks;
            let b_end = b_start.saturating_add(super_blocks).min(num_blocks);
            let mut local = BlockTree::new();
            for q in b_start..b_end {
                local.push(eval_block(q));
            }
            slot.store(local.finish().to_bits(), Ordering::Relaxed);
        }
    });
    let mut top = BlockTree::new();
    for slot in &partials[..num_chunks] {
        top.push(f64::from_bits(slot.load(Ordering::Relaxed)));
    }
    top.finish()
}

/// Variant of `reduce_blocks_par` that also bitwise-ORs a per-block `u64` mask
/// (`or_bits`) across all blocks with `0` heap allocations and `0`-ULP `1T == NT` parity.
#[inline(always)]
pub(crate) fn reduce_blocks_par_with_or(
    par: Par,
    num_blocks: usize,
    eval_block: impl Fn(usize) -> (f64, u64) + Sync,
) -> (f64, u64) {
    if num_blocks == 0 {
        return (0.0, 0);
    }
    if matches!(par, Par::Seq | Par::Threads(0 | 1)) || num_blocks == 1 {
        let mut tree = BlockTree::new();
        let mut or_bits = 0_u64;
        for q in 0..num_blocks {
            let (blk_sum, blk_or) = eval_block(q);
            tree.push(blk_sum);
            or_bits |= blk_or;
        }
        return (tree.finish(), or_bits);
    }
    let log2_ceil = num_blocks.next_power_of_two().trailing_zeros();
    let super_blocks = 1_usize << log2_ceil.saturating_sub(6);
    let num_chunks = num_blocks.div_ceil(super_blocks);
    let partials = [const { AtomicU64::new(0) }; MAX_SUPER_CHUNKS];
    let or_partials = [const { AtomicU64::new(0) }; MAX_SUPER_CHUNKS];
    linearspan_core::execute_chunks(par, num_chunks, 1, |c_start, c_end| {
        for (offset, (sum_slot, or_slot)) in partials[c_start..c_end]
            .iter()
            .zip(&or_partials[c_start..c_end])
            .enumerate()
        {
            let m = c_start + offset;
            let b_start = m * super_blocks;
            let b_end = b_start.saturating_add(super_blocks).min(num_blocks);
            let mut local = BlockTree::new();
            let mut local_or = 0_u64;
            for q in b_start..b_end {
                let (blk_sum, blk_or) = eval_block(q);
                local.push(blk_sum);
                local_or |= blk_or;
            }
            sum_slot.store(local.finish().to_bits(), Ordering::Relaxed);
            or_slot.store(local_or, Ordering::Relaxed);
        }
    });
    let mut top = BlockTree::new();
    let mut total_or = 0_u64;
    for (sum_slot, or_slot) in partials[..num_chunks]
        .iter()
        .zip(&or_partials[..num_chunks])
    {
        top.push(f64::from_bits(sum_slot.load(Ordering::Relaxed)));
        total_or |= or_slot.load(Ordering::Relaxed);
    }
    (top.finish(), total_or)
}

#[inline(always)]
pub(crate) fn dot_block_16(a: &[f64], b: &[f64]) -> (f64, f64) {
    if let Some(pair) = crate::simd::try_dot_block_16_simd(a, b) {
        return pair;
    }
    // Four groups per iteration expose independent loads and FMAs.
    const STRIP: usize = 4 * TREE16_LANES;
    let mut sums = [0.0_f64; TREE16_LANES];
    let mut magnitudes = [0.0_f64; TREE16_LANES];
    let (x, rem_x) = a.as_chunks::<STRIP>();
    let (y, rem_y) = b.as_chunks::<STRIP>();
    for (x, y) in x.iter().zip(y) {
        for j in 0..4 {
            for i in 0..TREE16_LANES {
                let p = j * TREE16_LANES + i;
                sums[i] = x[p].mul_add(y[p], sums[i]);
                magnitudes[i] += (x[p] * y[p]).abs();
            }
        }
    }
    let (x, tail_x) = rem_x.as_chunks::<TREE16_LANES>();
    let (y, tail_y) = rem_y.as_chunks::<TREE16_LANES>();
    for (x, y) in x.iter().zip(y) {
        for i in 0..TREE16_LANES {
            sums[i] = x[i].mul_add(y[i], sums[i]);
            magnitudes[i] += (x[i] * y[i]).abs();
        }
    }
    for (i, (&x, &y)) in tail_x.iter().zip(tail_y).enumerate() {
        sums[i] = x.mul_add(y, sums[i]);
        magnitudes[i] += (x * y).abs();
    }

    (reduce_lanes_16(sums), reduce_lanes_16(magnitudes))
}

#[inline(always)]
fn blocked_product(a: &[f64], b: &[f64]) -> (f64, f64) {
    let mut signed = BlockTree::new();
    let mut absolute = BlockTree::new();

    let (x, tail_x) = a.as_chunks::<TREE16_BLOCK>();
    let (y, tail_y) = b.as_chunks::<TREE16_BLOCK>();
    for (x, y) in x.iter().zip(y) {
        let (s, m) = dot_block_16(x, y);
        signed.push(s);
        absolute.push(m);
    }
    if !tail_x.is_empty() {
        let (s, m) = dot_block_16(tail_x, tail_y);
        signed.push(s);
        absolute.push(m);
    }
    (signed.finish(), absolute.finish())
}

#[inline(always)]
pub(crate) fn sum_block_16(x: &[f64]) -> f64 {
    if x.is_empty() {
        return 0.0;
    }
    if x.len() < TREE16_LANES {
        return reduce_short_16(x, |v| 0.0 + v);
    }
    if let Some(v) = crate::simd::try_sum_block_16_simd(x) {
        return v;
    }
    const STRIP: usize = 4 * TREE16_LANES;
    let mut sums = [0.0_f64; TREE16_LANES];
    let (strips, rem) = x.as_chunks::<STRIP>();
    for strip in strips {
        let (quad, _) = strip.as_chunks::<TREE16_LANES>();
        for chunk in quad {
            for (slot, &v) in sums.iter_mut().zip(chunk) {
                *slot += v;
            }
        }
    }
    let (lanes, tail) = rem.as_chunks::<TREE16_LANES>();
    for chunk in lanes {
        for (slot, &v) in sums.iter_mut().zip(chunk) {
            *slot += v;
        }
    }
    for (slot, &v) in sums.iter_mut().zip(tail) {
        *slot += v;
    }
    reduce_lanes_16(sums)
}

#[inline(always)]
pub(crate) fn asum_block_16(x: &[f64]) -> f64 {
    if x.is_empty() {
        return 0.0;
    }
    if x.len() < TREE16_LANES {
        return reduce_short_16(x, |v| 0.0 + v.abs());
    }
    if let Some(v) = crate::simd::try_asum_block_16_simd(x) {
        return v;
    }
    const STRIP: usize = 4 * TREE16_LANES;
    let mut sums = [0.0_f64; TREE16_LANES];
    let (strips, rem) = x.as_chunks::<STRIP>();
    for strip in strips {
        let (quad, _) = strip.as_chunks::<TREE16_LANES>();
        for chunk in quad {
            for (slot, &v) in sums.iter_mut().zip(chunk) {
                *slot += v.abs();
            }
        }
    }
    let (lanes, tail) = rem.as_chunks::<TREE16_LANES>();
    for chunk in lanes {
        for (slot, &v) in sums.iter_mut().zip(chunk) {
            *slot += v.abs();
        }
    }
    for (slot, &v) in sums.iter_mut().zip(tail) {
        *slot += v.abs();
    }
    reduce_lanes_16(sums)
}

#[inline(always)]
pub(crate) fn nrm2_block_16(x: &[f64]) -> (f64, u64) {
    if x.is_empty() {
        return (0.0, 0);
    }
    let mut or_bits = 0_u64;
    if x.len() < TREE16_LANES {
        let sum = reduce_short_16(x, |v| {
            or_bits |= v.to_bits();
            v.mul_add(v, 0.0)
        });
        return (sum, or_bits);
    }
    if let Some(pair) = crate::simd::try_nrm2_block_16_simd(x) {
        return pair;
    }
    const STRIP: usize = 4 * TREE16_LANES;
    let mut sums = [0.0_f64; TREE16_LANES];
    let (strips, rem) = x.as_chunks::<STRIP>();
    for strip in strips {
        let (quad, _) = strip.as_chunks::<TREE16_LANES>();
        for chunk in quad {
            for (slot, &v) in sums.iter_mut().zip(chunk) {
                or_bits |= v.to_bits();
                *slot = v.mul_add(v, *slot);
            }
        }
    }
    let (lanes, tail) = rem.as_chunks::<TREE16_LANES>();
    for chunk in lanes {
        for (slot, &v) in sums.iter_mut().zip(chunk) {
            or_bits |= v.to_bits();
            *slot = v.mul_add(v, *slot);
        }
    }
    for (slot, &v) in sums.iter_mut().zip(tail) {
        or_bits |= v.to_bits();
        *slot = v.mul_add(v, *slot);
    }
    (reduce_lanes_16(sums), or_bits)
}

#[inline(always)]
pub(crate) fn sum_f32_to_f64_block_16(x: &[f32]) -> f64 {
    if x.is_empty() {
        return 0.0;
    }
    if x.len() < TREE16_LANES {
        return reduce_short_16(x, |v| 0.0 + f64::from(v));
    }
    if let Some(v) = crate::simd::try_sum_f32_to_f64_block_16_simd(x) {
        return v;
    }
    const STRIP: usize = 4 * TREE16_LANES;
    let mut sums = [0.0_f64; TREE16_LANES];
    let (strips, rem) = x.as_chunks::<STRIP>();
    for strip in strips {
        let (quad, _) = strip.as_chunks::<TREE16_LANES>();
        for chunk in quad {
            for (slot, &v) in sums.iter_mut().zip(chunk) {
                *slot += f64::from(v);
            }
        }
    }
    let (lanes, tail) = rem.as_chunks::<TREE16_LANES>();
    for chunk in lanes {
        for (slot, &v) in sums.iter_mut().zip(chunk) {
            *slot += f64::from(v);
        }
    }
    for (slot, &v) in sums.iter_mut().zip(tail) {
        *slot += f64::from(v);
    }
    reduce_lanes_16(sums)
}

#[inline(always)]
pub(crate) fn dot_f32_block_16(a: &[f32], b: &[f32]) -> f64 {
    if let Some(v) = crate::simd::try_dot_f32_block_16_simd(a, b) {
        return v;
    }
    const STRIP: usize = 4 * TREE16_LANES;
    let mut sums = [0.0_f64; TREE16_LANES];
    let (sa, ra) = a.as_chunks::<STRIP>();
    let (sb, rb) = b.as_chunks::<STRIP>();
    for (xa, xb) in sa.iter().zip(sb) {
        let (qa, _) = xa.as_chunks::<TREE16_LANES>();
        let (qb, _) = xb.as_chunks::<TREE16_LANES>();
        for (ca, cb) in qa.iter().zip(qb) {
            for ((slot, &u), &v) in sums.iter_mut().zip(ca).zip(cb) {
                *slot += f64::from(u) * f64::from(v);
            }
        }
    }
    let (la, ta) = ra.as_chunks::<TREE16_LANES>();
    let (lb, tb) = rb.as_chunks::<TREE16_LANES>();
    for (ca, cb) in la.iter().zip(lb) {
        for ((slot, &u), &v) in sums.iter_mut().zip(ca).zip(cb) {
            *slot += f64::from(u) * f64::from(v);
        }
    }
    for ((slot, &u), &v) in sums.iter_mut().zip(ta).zip(tb) {
        *slot += f64::from(u) * f64::from(v);
    }
    reduce_lanes_16(sums)
}

#[inline(always)]
pub(crate) fn sum_tree16(x: &[f64], par: Par) -> f64 {
    reduce_blocks_par(par, x.len().div_ceil(TREE16_BLOCK), |q| {
        sum_block_16(slice_block(x, q))
    })
}

#[inline(always)]
pub(crate) fn asum_tree16(x: &[f64], par: Par) -> f64 {
    reduce_blocks_par(par, x.len().div_ceil(TREE16_BLOCK), |q| {
        asum_block_16(slice_block(x, q))
    })
}

#[inline(always)]
pub(crate) fn nrm2_tree16(x: &[f64], par: Par) -> (f64, u64) {
    if matches!(par, Par::Seq | Par::Threads(0 | 1)) || x.len() <= TREE16_BLOCK {
        return with_fma(
            #[inline(always)]
            || {
                reduce_blocks_par_with_or(Par::Seq, x.len().div_ceil(TREE16_BLOCK), |q| {
                    nrm2_block_16(slice_block(x, q))
                })
            },
        );
    }
    reduce_blocks_par_with_or(par, x.len().div_ceil(TREE16_BLOCK), |q| {
        with_fma(
            #[inline(always)]
            || nrm2_block_16(slice_block(x, q)),
        )
    })
}

#[inline(always)]
pub(crate) fn sum_f32_to_f64_tree16(x: &[f32], par: Par) -> f64 {
    reduce_blocks_par(par, x.len().div_ceil(TREE16_BLOCK), |q| {
        sum_f32_to_f64_block_16(slice_block(x, q))
    })
}

#[inline(always)]
pub(crate) fn dot_f32_tree16(a: &[f32], b: &[f32], par: Par) -> f64 {
    reduce_blocks_par(par, a.len().div_ceil(TREE16_BLOCK), |q| {
        dot_f32_block_16(slice_block(a, q), slice_block(b, q))
    })
}

#[cold]
fn recover_sum(x: &[f64]) -> Result<f64> {
    linearspan_core::validate_finite_slice_named("x", x)?;
    let mut exact = linearspan_core::ExactAccumulator::new();
    for &v in x {
        exact.add(v);
    }
    exact.try_finalize()
}

#[cold]
fn recover_asum(x: &[f64]) -> Result<f64> {
    linearspan_core::validate_finite_slice_named("x", x)?;
    let mut exact = linearspan_core::ExactAccumulator::new();
    for &v in x {
        exact.add(v.abs());
    }
    exact.try_finalize()
}

#[cold]
fn recover_nrm2(x: &[f64]) -> Result<f64> {
    linearspan_core::validate_finite_slice_named("x", x)?;
    let max_abs = linearspan_core::inf_norm(x);
    if max_abs == 0.0 {
        return Ok(0.0);
    }
    let e = linearspan_core::norm::pow2_exponent(max_abs);
    let q_scaled = with_fma(
        #[inline(always)]
        || {
            let mut tree = BlockTree::new();
            let mut buf = [0.0_f64; TREE16_BLOCK];
            for chunk in x.chunks(TREE16_BLOCK) {
                for (dst, &v) in buf[..chunk.len()].iter_mut().zip(chunk) {
                    *dst = linearspan_core::norm::scale_by_pow2_exp(v, -e);
                }
                tree.push(nrm2_block_16(&buf[..chunk.len()]).0);
            }
            tree.finish()
        },
    );
    const MAX_BOUNDARY_Q: f64 = 4.0 - f64::from_bits((1023 - 49) << 52);
    let r = linearspan_core::norm::scale_by_pow2_exp(q_scaled.sqrt(), e);
    if !r.is_finite()
        || (e == 1023 && q_scaled >= MAX_BOUNDARY_Q)
        || r >= f64::from_bits(f64::MAX.to_bits() - 16)
    {
        let exact = linearspan_core::l2_norm(x);
        if exact.is_finite() {
            return Ok(exact);
        }
        return Err(Error::NumericalInstability {
            detail: "nrm2 overflowed f64::MAX".to_owned(),
        });
    }
    Ok(r)
}

#[cold]
fn invalid_sum_f32(x: &[f32]) -> Result<f64> {
    linearspan_core::validate_finite_slice_f32_named("x", x)?;
    Err(Error::NumericalInstability {
        detail: "non-finite widening f32 sum".to_owned(),
    })
}

/// Deterministically sum an `f64` slice using the canonical `Tree-16` (`B = 512`, `L = 16`)
/// fixed block-reduction tree.
///
/// Every block of up to 512 elements accumulates into 16 independent pure IEEE-754 binary64
/// lanes (`+0.0` initializers) merged via a fixed two-level tree, and block scalars combine in
/// a left-complete binary tree independent of slice alignment or SIMD width (`0`-ULP parity
/// across scalar and SIMD builds). Empty or all-zero slices (regardless of `±0.0` signs) return
/// `Ok(+0.0)`.
///
/// If the fast pass produces a non-finite result, inputs are validated for finiteness and
/// finite cancelling overflows are replayed exactly via
/// [`ExactAccumulator`](linearspan_core::ExactAccumulator) with zero heap allocations.
///
/// # Examples
///
/// ```
/// use linearspan_blas::sum;
///
/// assert_eq!(sum(&[])?, 0.0);
/// assert_eq!(sum(&[1.5, -0.5, 2.0])?, 3.0);
/// // Intermediate (+Inf) + (-Inf) triggers zero-alloc ExactAccumulator recovery:
/// assert_eq!(sum(&[f64::MAX, f64::MAX, -f64::MAX, -f64::MAX, 1.0])?, 1.0);
/// # Ok::<(), linearspan_core::Error>(())
/// ```
///
/// # Errors
///
/// Returns [`Error::NonFiniteInput`] at the earliest non-finite entry of `x`, or
/// [`Error::NumericalInstability`] if the exact sum overflows `f64::MAX`.
#[inline]
pub fn sum(x: &[f64]) -> Result<f64> {
    if x.is_empty() {
        return Ok(0.0);
    }
    let total = sum_tree16(x, Par::Seq);
    if !total.is_finite() {
        return recover_sum(x);
    }
    Ok(total)
}

/// Deterministically compute the $\ell_1$ sum $\sum_i |x_i|$ (BLAS `dasum`) using the
/// canonical `Tree-16` (`B = 512`, `L = 16`) fixed block-reduction tree.
///
/// Produces `0`-ULP bitwise-identical results across slice alignments and scalar or SIMD
/// builds, with zero heap allocations. Empty or all-zero slices return `Ok(+0.0)`.
///
/// # Examples
///
/// ```
/// use linearspan_blas::asum;
///
/// assert_eq!(asum(&[])?, 0.0);
/// assert_eq!(asum(&[-1.5, 2.0, -3.5])?, 7.0);
/// # Ok::<(), linearspan_core::Error>(())
/// ```
///
/// # Errors
///
/// Returns [`Error::NonFiniteInput`] at the earliest non-finite entry of `x`, or
/// [`Error::NumericalInstability`] if $\sum_i |x_i|$ overflows `f64::MAX`.
#[inline]
pub fn asum(x: &[f64]) -> Result<f64> {
    if x.is_empty() {
        return Ok(0.0);
    }
    let total = asum_tree16(x, Par::Seq);
    if !total.is_finite() {
        return recover_asum(x);
    }
    Ok(total)
}

/// Deterministically compute the Euclidean norm $\sqrt{\sum_i x_i^2}$ (BLAS `dnrm2`) using
/// the canonical `Tree-16` (`B = 512`, `L = 16`) FMA block-reduction tree.
///
/// On ordinary scales (squared sum $Q \in [2^{-898}, 2^{900})$), returns `Ok(Q.sqrt())` in a
/// single SIMD-friendly FMA pass with `0`-ULP cross-ISA invariance. At extreme scales
/// (subnormals through `f64::MAX`), rescales in 512-element stack chunks by the exact
/// power-of-two peak exponent using the same `Tree-16` FMA kernel, delegating exact
/// `f64::MAX` boundary resolution to [`l2_norm`](linearspan_core::l2_norm) with zero heap
/// allocations.
///
/// # Examples
///
/// ```
/// use linearspan_blas::nrm2;
///
/// assert_eq!(nrm2(&[])?, 0.0);
/// assert_eq!(nrm2(&[3.0, -4.0])?, 5.0);
/// let u = f64::from_bits(1);
/// assert_eq!(nrm2(&[3.0 * u, -4.0 * u])?, 5.0 * u);
/// # Ok::<(), linearspan_core::Error>(())
/// ```
///
/// # Errors
///
/// Returns [`Error::NonFiniteInput`] at the earliest non-finite entry of `x`, or
/// [`Error::NumericalInstability`] if the Euclidean norm rounds above `f64::MAX`.
#[inline]
pub fn nrm2(x: &[f64]) -> Result<f64> {
    if x.is_empty() {
        return Ok(0.0);
    }
    const NRM2_Q_MIN: f64 = f64::from_bits((1023 - 898) << 52);
    const NRM2_Q_MAX: f64 = f64::from_bits((1023 + 900) << 52);
    let (q, or_bits) = nrm2_tree16(x, Par::Seq);
    if (NRM2_Q_MIN..NRM2_Q_MAX).contains(&q) {
        return Ok(q.sqrt());
    }
    if q == 0.0 && (or_bits << 1) == 0 {
        return Ok(0.0);
    }
    recover_nrm2(x)
}

/// Deterministically sum an `f32` slice into `f64` ($\sum_i \mathrm{f64}(x_i)$) using the
/// canonical `Tree-16` (`B = 512`, `L = 16`) fixed block-reduction tree.
///
/// Every finite `f32` (including all subnormals) widens losslessly to `f64`, and no finite
/// `f32` slice of any representable length can overflow binary64. Produces `0`-ULP
/// bitwise-identical results across slice alignments and scalar or SIMD builds with zero heap
/// allocations. Empty or all-zero slices return `Ok(+0.0)`.
///
/// # Examples
///
/// ```
/// use linearspan_blas::sum_f32_to_f64;
///
/// assert_eq!(sum_f32_to_f64(&[])?, 0.0);
/// assert_eq!(sum_f32_to_f64(&[1.25_f32, -0.5, 2.25])?, 3.0);
/// # Ok::<(), linearspan_core::Error>(())
/// ```
///
/// # Errors
///
/// Returns [`Error::NonFiniteInput`] at the earliest non-finite entry of `x`.
#[inline]
pub fn sum_f32_to_f64(x: &[f32]) -> Result<f64> {
    if x.is_empty() {
        return Ok(0.0);
    }
    let total = sum_f32_to_f64_tree16(x, Par::Seq);
    if !total.is_finite() {
        return invalid_sum_f32(x);
    }
    Ok(total)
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

fn long_dot_gradual(a: &[f64], b: &[f64]) -> Option<f64> {
    if a.is_empty() {
        return Some(0.0);
    }
    let (sum, magnitude) = with_fma(
        #[inline(always)]
        || blocked_product(a, b),
    );
    const MIN: f64 = f64::from_bits((1023 - 900) << 52);
    const MAX: f64 = f64::from_bits((1023 + 960) << 52);
    if (MIN..=MAX).contains(&sum.abs()) && magnitude <= 65535.0 * sum.abs() {
        return Some(sum);
    }
    // Fast gradual-zero certification: when sum == 0 && magnitude == 0 (already
    // certifying zero NaN/±Inf terms), verify either |a_i|, |b_i| < 2^(exp_lim - 1023)
    // so |sum| < n * 2^(2*exp_lim - 2046) <= 2^-1075 (0-ULP RNE 0.0), or disjoint supports.
    if sum == 0.0 && magnitude == 0.0 {
        let log2_ceil = a
            .len()
            .checked_next_power_of_two()
            .map_or(usize::BITS, usize::trailing_zeros);
        let exp_lim = 971_u32.saturating_sub(log2_ceil) / 2;
        let provably_underflows = crate::simd::try_slices_exp_lt2_avx2(a, exp_lim, b, exp_lim)
            .unwrap_or_else(|| {
                let lim = u64::from(exp_lim) << 52;
                a.iter().zip(b).fold(true, |ok, (&x, &y)| {
                    ok & ((x.to_bits() & (u64::MAX >> 1)) < lim)
                        & ((y.to_bits() & (u64::MAX >> 1)) < lim)
                })
            });
        if provably_underflows
            || a.iter()
                .zip(b)
                .fold(true, |ok, (&x, &y)| ok & ((x == 0.) | (y == 0.)))
        {
            return Some(sum);
        }
    }
    None
}

#[cold]
fn recover_dot_gradual(a: &[f64], b: &[f64]) -> Result<f64> {
    linearspan_core::validate_finite_slice_named("a", a)?;
    linearspan_core::validate_finite_slice_named("b", b)?;
    linearspan_core::exact::sum_triple_products_gradual(a.iter().zip(b).map(|(&x, &y)| [x, y, 1.]))
}

/// Compute a compensated inner product of two equal-length `f64` slices.
///
/// Unlike [`dot`], which prioritizes raw throughput via four uncompensated FMA
/// chains on slices shorter than 512 elements, `compensated_dot` preserves
/// low-order product and addition bits across all slice lengths, including
/// short reductions and same-lane cancellations. Empty slices return `Ok(0.0)`.
///
/// The fast pass evaluates an Ogita–Rump–Oishi `Dot2` transformation (`4`-lane for `n < 64`,
/// `16`-lane for `n >= 64`): each product `a[i] * b[i]` is split into a rounded head and FMA
/// remainder (`two_prod`), accumulated into lane `i % L` via Knuth's branchless `two_sum`, and
/// reduced across lanes with a fixed binary `two_sum` merge tree. Within the certified normal window this keeps the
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

const DOT2_16WAY_MIN: usize = 64;

#[inline(always)]
fn dot2_16way(a: &[f64], b: &[f64]) -> (f64, f64) {
    let mut s = [0.0_f64; 16];
    let mut c = [0.0_f64; 16];
    let mut m = [0.0_f64; 16];

    let (chunks_a, rem_a) = a.as_chunks::<16>();
    let (chunks_b, rem_b) = b.as_chunks::<16>();
    for (ca, cb) in chunks_a.iter().zip(chunks_b) {
        for k in 0..16 {
            dot2_step(&mut s[k], &mut c[k], &mut m[k], ca[k], cb[k]);
        }
    }
    for (k, (&x, &y)) in rem_a.iter().zip(rem_b).enumerate() {
        dot2_step(&mut s[k], &mut c[k], &mut m[k], x, y);
    }

    let mut s8 = [0.0_f64; 8];
    let mut c8 = [0.0_f64; 8];
    let mut m8 = [0.0_f64; 8];
    for k in 0..8 {
        let (ms, mc) = merge_dot2((s[k], c[k]), (s[k + 8], c[k + 8]));
        s8[k] = ms;
        c8[k] = mc;
        m8[k] = m[k] + m[k + 8];
    }
    let mut s4 = [0.0_f64; 4];
    let mut c4 = [0.0_f64; 4];
    let mut m4 = [0.0_f64; 4];
    for k in 0..4 {
        let (ms, mc) = merge_dot2((s8[k], c8[k]), (s8[k + 4], c8[k + 4]));
        s4[k] = ms;
        c4[k] = mc;
        m4[k] = m8[k] + m8[k + 4];
    }
    let l0 = merge_dot2((s4[0], c4[0]), (s4[2], c4[2]));
    let l1 = merge_dot2((s4[1], c4[1]), (s4[3], c4[3]));
    let (sum, comp) = merge_dot2(l0, l1);
    let mag = (m4[0] + m4[2]) + (m4[1] + m4[3]);
    (sum + comp, mag)
}

#[inline]
fn compensated_dot_fast(a: &[f64], b: &[f64]) -> Option<f64> {
    let (total, mag) = if a.len() >= DOT2_16WAY_MIN {
        crate::simd::try_dot2_16way_simd(a, b).unwrap_or_else(|| {
            with_fma(
                #[inline(always)]
                || dot2_16way(a, b),
            )
        })
    } else {
        crate::simd::try_dot2_4way_avx2(a, b).unwrap_or_else(|| {
            with_fma(
                #[inline(always)]
                || dot2_4way(a, b),
            )
        })
    };
    // Keep |total| >= 2^-900 so cumulative subnormal two_prod rounding (< n * 2^-1075)
    // stays below 2^-115 * |total|, and cap steps^2 * mag <= 2^44 * |total| so
    // the second-order Dot2 error stays below 2^-7 ULP before the final rounding.
    const MIN: f64 = f64::from_bits((1023 - 900) << 52);
    const MAX: f64 = f64::from_bits((1023 + 960) << 52);
    const COND_SCALE: f64 = f64::from_bits((1023 + 44) << 52);
    let abs_total = total.abs();
    let steps = (if a.len() >= DOT2_16WAY_MIN {
        a.len() / 16 + 5
    } else {
        a.len() / 4 + 4
    }) as f64;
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
/// of two equal-length `f32` slices.
///
/// Below 512 entries, uses four ordered `f64` accumulators (`Tree-4`) with a separate remainder
/// sum `((s0 + s1) + (s2 + s3)) + rem`. At 512 entries and above, uses the canonical `Tree-16`
/// (`B = 512`, `L = 16`) fixed block-reduction tree for `0`-ULP cross-ISA and alignment
/// invariance. Each finite `f32` product is exact (at most 48 significant bits) after widening
/// to `f64`, so separate multiply-and-add and `mul_add` agree bit-for-bit.
///
/// # Errors
///
/// Returns [`Error::DimensionMismatch`] if `a.len() != b.len()` or
/// [`Error::NonFiniteInput`] at the first non-finite entry of `a` then `b`.
#[inline]
pub fn dot_f32(a: &[f32], b: &[f32]) -> Result<f64> {
    check_len2(a.len(), b.len(), "dot_f32 product")?;

    let sum = if a.len() >= TREE16_BLOCK {
        dot_f32_tree16(a, b, Par::Seq)
    } else {
        crate::simd::try_dot_f32_simd(a, b).unwrap_or_else(|| dot_f32_widened(a, b))
    };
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

#[cfg(test)]
mod tests {
    use linearspan_core::{Error, Par};

    use super::{
        asum, asum_block_16, asum_tree16, compensated_dot, dot, dot_f32, dot_f32_tree16,
        dot_gradual, nrm2, nrm2_block_16, nrm2_tree16, reduce_blocks_par, reduce_lanes_16, sum,
        sum_block_16, sum_f32_to_f64, sum_f32_to_f64_block_16, sum_f32_to_f64_tree16, sum_tree16,
        weighted_dot,
    };

    const fn pow2(exp: i32) -> f64 {
        f64::from_bits(((1023 + exp) as u64) << 52)
    }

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
    fn weighted_dot_handles_cancellation_signed_weights_extreme_scales_and_errors() {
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

    fn ref_tree16_blocks<T>(x: &[T], eval_leaf: &impl Fn(&[T]) -> f64) -> f64 {
        if x.is_empty() {
            return 0.0;
        }
        let blocks = x.len().div_ceil(512);
        if blocks == 1 {
            return eval_leaf(x);
        }
        let p = blocks.next_power_of_two() / 2;
        let mid = p * 512;
        ref_tree16_blocks(&x[..mid], eval_leaf) + ref_tree16_blocks(&x[mid..], eval_leaf)
    }

    fn ref_leaf_16<T: Copy>(x: &[T], step: impl Fn(f64, T) -> f64) -> f64 {
        let mut s = [0.0_f64; 16];
        for (i, &v) in x.iter().enumerate() {
            s[i % 16] = step(s[i % 16], v);
        }
        reduce_lanes_16(s)
    }

    #[test]
    fn tree16_short_block_identity_matches_full_16_lanes_bitwise() {
        let vals_f64 = [
            -0.0,
            0.0,
            1.0,
            -1.0,
            f64::from_bits(1),
            -f64::from_bits(3),
            f64::MIN_POSITIVE,
            3.25,
            -7.5,
            0.125,
            -0.125,
            1e10,
            -1e10,
            2.5,
            -0.0,
            4.75,
        ];
        let vals_f32 = [
            -0.0_f32,
            0.0,
            1.0,
            -1.0,
            f32::from_bits(1),
            -f32::from_bits(5),
            f32::MIN_POSITIVE,
            3.25,
            -7.5,
            0.125,
            -0.125,
            1e5,
            -1e5,
            2.5,
            -0.0,
            4.75,
        ];
        for m in 0..=16 {
            let s64 = &vals_f64[..m];
            let s32 = &vals_f32[..m];
            assert_eq!(
                sum_block_16(s64).to_bits(),
                ref_leaf_16(s64, |acc, v| acc + v).to_bits(),
                "sum short m={m}"
            );
            assert_eq!(
                asum_block_16(s64).to_bits(),
                ref_leaf_16(s64, |acc, v| acc + v.abs()).to_bits(),
                "asum short m={m}"
            );
            let (q_got, or_got) = nrm2_block_16(s64);
            let q_ref = ref_leaf_16(s64, |acc, v| v.mul_add(v, acc));
            let or_ref = s64.iter().fold(0_u64, |bits, v| bits | v.to_bits());
            assert_eq!(q_got.to_bits(), q_ref.to_bits(), "nrm2 short m={m}");
            assert_eq!(or_got, or_ref, "nrm2 or_bits m={m}");
            assert_eq!(
                sum_f32_to_f64_block_16(s32).to_bits(),
                ref_leaf_16(s32, |acc, v| acc + f64::from(v)).to_bits(),
                "sum_f32 short m={m}"
            );
        }
        // All -0.0 inputs canonically produce +0.0 (`to_bits() == 0`).
        for m in 0..=16 {
            let neg_z64 = vec![-0.0_f64; m];
            let neg_z32 = vec![-0.0_f32; m];
            assert_eq!(sum(&neg_z64).unwrap().to_bits(), 0);
            assert_eq!(asum(&neg_z64).unwrap().to_bits(), 0);
            assert_eq!(nrm2(&neg_z64).unwrap().to_bits(), 0);
            assert_eq!(sum_f32_to_f64(&neg_z32).unwrap().to_bits(), 0);
        }
    }

    #[test]
    fn tree16_reductions_match_recursive_reference_across_lengths_and_alignments() {
        let lengths: &[usize] = if cfg!(miri) {
            &[0, 1, 2, 4, 7, 8, 15, 16, 17, 33, 511, 512, 513]
        } else {
            &[
                0, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129, 511,
                512, 513, 527, 1024, 1029, 2048,
            ]
        };
        let offsets: &[usize] = if cfg!(miri) { &[0, 3] } else { &[0, 1, 3, 7] };
        let max_n = *lengths.last().unwrap() + 8;

        let raw64: Vec<f64> = (0..max_n)
            .map(|i| match i % 13 {
                1 => -0.0,
                2 => 0.0,
                3 => f64::from_bits(1),
                4 => -f64::from_bits(1),
                _ => ((i * 37 + 11) % 97) as f64 / 19.0 - 2.5,
            })
            .collect();
        let raw32_a: Vec<f32> = (0..max_n)
            .map(|i| match i % 11 {
                0 => -0.0_f32,
                1 => f32::from_bits(1),
                2 => -f32::from_bits(3),
                _ => ((i * 29 + 7) % 83) as f32 / 13.0 - 3.0,
            })
            .collect();
        let raw32_b: Vec<f32> = (0..max_n)
            .map(|i| 1.25_f32 - ((i * 19 + 5) % 67) as f32 / 17.0)
            .collect();

        for &n in lengths {
            let x = &raw64[..n];
            let a32 = &raw32_a[..n];
            let b32 = &raw32_b[..n];

            let want_sum = ref_tree16_blocks(x, &|blk| ref_leaf_16(blk, |acc, v| acc + v));
            let want_asum = ref_tree16_blocks(x, &|blk| ref_leaf_16(blk, |acc, v| acc + v.abs()));
            let want_q = ref_tree16_blocks(x, &|blk| ref_leaf_16(blk, |acc, v| v.mul_add(v, acc)));
            let want_nrm2 = want_q.sqrt();
            let want_sf32 =
                ref_tree16_blocks(a32, &|blk| ref_leaf_16(blk, |acc, v| acc + f64::from(v)));

            for &off in offsets {
                let mut pad64 = vec![f64::NAN; n + 8];
                pad64[off..off + n].copy_from_slice(x);
                let sx = &pad64[off..off + n];

                let mut pad32_a = vec![f32::NAN; n + 8];
                let mut pad32_b = vec![f32::NAN; n + 8];
                pad32_a[off..off + n].copy_from_slice(a32);
                pad32_b[off..off + n].copy_from_slice(b32);
                let sa32 = &pad32_a[off..off + n];
                let sb32 = &pad32_b[off..off + n];

                assert_eq!(sum(sx).unwrap().to_bits(), want_sum.to_bits(), "sum n={n}");
                assert_eq!(
                    asum(sx).unwrap().to_bits(),
                    want_asum.to_bits(),
                    "asum n={n}"
                );
                assert_eq!(
                    nrm2(sx).unwrap().to_bits(),
                    want_nrm2.to_bits(),
                    "nrm2 n={n}"
                );
                assert_eq!(
                    sum_f32_to_f64(sa32).unwrap().to_bits(),
                    want_sf32.to_bits(),
                    "sum_f32_to_f64 n={n}"
                );

                if n >= 512 {
                    let pairs: Vec<(f32, f32)> =
                        sa32.iter().copied().zip(sb32.iter().copied()).collect();
                    let want_df32 = ref_tree16_blocks(&pairs, &|blk| {
                        ref_leaf_16(blk, |acc, (u, v)| acc + f64::from(u) * f64::from(v))
                    });
                    assert_eq!(
                        dot_f32(sa32, sb32).unwrap().to_bits(),
                        want_df32.to_bits(),
                        "dot_f32 tree16 n={n}"
                    );
                }
            }
        }
    }

    #[test]
    fn tree16_reductions_handle_extreme_scales_overflow_and_non_finite() {
        let tiny = f64::from_bits(1);

        // sum: finite Tree-16 cancellation stays on the fast path; genuine cancelling
        // intermediate overflow (`+Inf + -Inf = NaN` or `+Inf + -MAX = +Inf`) triggers
        // ExactAccumulator recovery; true overflow fails closed.
        assert_eq!(sum(&[f64::MAX, 1.0, -f64::MAX]).unwrap(), 0.0);
        assert_eq!(
            sum(&[f64::MAX, f64::MAX, -f64::MAX, -f64::MAX, 1.0]).unwrap(),
            1.0
        );
        assert_eq!(
            sum(&[f64::MAX, f64::MAX, -f64::MAX, -f64::MAX, tiny])
                .unwrap()
                .to_bits(),
            1
        );
        assert_eq!(sum(&[f64::MAX, f64::MAX, -f64::MAX]).unwrap(), f64::MAX);
        assert!(matches!(
            sum(&[f64::MAX, f64::MAX]),
            Err(Error::NumericalInstability { .. })
        ));

        // asum: genuine overflow fails closed; subnormals & signed zeros stay exact.
        assert_eq!(asum(&[-tiny, tiny]).unwrap(), f64::from_bits(2));
        assert!(matches!(
            asum(&[f64::MAX, -f64::MAX]),
            Err(Error::NumericalInstability { .. })
        ));

        // nrm2: subnormals, 2^-450 / 2^450 boundaries, 1e-308 / 1e307 scales, f64::MAX boundary.
        assert_eq!(nrm2(&[tiny]).unwrap().to_bits(), 1);
        assert_eq!(nrm2(&[-tiny]).unwrap().to_bits(), 1);
        assert_eq!(nrm2(&[3.0 * tiny, -4.0 * tiny]).unwrap(), 5.0 * tiny);
        assert_eq!(nrm2(&[pow2(-450)]).unwrap(), pow2(-450));
        assert_eq!(nrm2(&[pow2(450)]).unwrap(), pow2(450));
        for scale in [1e-308, 1e-200, 1e200, 1e307] {
            let got = nrm2(&[3.0 * scale, -4.0 * scale]).unwrap();
            assert!((got / (5.0 * scale) - 1.0).abs() <= 4.0 * f64::EPSILON);
        }
        // Borderline f64::MAX Pythagorean rounding resolves via single integer rounding.
        assert_eq!(nrm2(&[f64::MAX, pow2(997)]).unwrap(), f64::MAX);
        assert!(matches!(
            nrm2(&[f64::MAX, pow2(998)]),
            Err(Error::NumericalInstability { .. })
        ));
        assert!(matches!(
            nrm2(&[1.5e308, 1.5e308]),
            Err(Error::NumericalInstability { .. })
        ));
        // Multi-block extreme-scale nrm2 (> 512 elems, stack chunk rescaling).
        let big_len = if cfg!(miri) { 520 } else { 1030 };
        let huge_vec = vec![pow2(600); big_len];
        let tiny_vec = vec![pow2(-600); big_len];
        let expected_huge = (big_len as f64).sqrt() * pow2(600);
        let expected_tiny = (big_len as f64).sqrt() * pow2(-600);
        assert!((nrm2(&huge_vec).unwrap() / expected_huge - 1.0).abs() <= 8.0 * f64::EPSILON);
        assert!((nrm2(&tiny_vec).unwrap() / expected_tiny - 1.0).abs() <= 8.0 * f64::EPSILON);

        // sum_f32_to_f64: f32::MAX and f32 subnormals never overflow or lose precision.
        let max32 = vec![f32::MAX; 600];
        assert_eq!(sum_f32_to_f64(&max32).unwrap(), 600.0 * f64::from(f32::MAX));
        let sub32 = [f32::from_bits(1); 17];
        assert_eq!(
            sum_f32_to_f64(&sub32).unwrap(),
            17.0 * f64::from(f32::from_bits(1))
        );

        // Non-finite fail-closed at earliest index for all four functions.
        for bad64 in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            for idx in [0_usize, 5, 16, 513] {
                let mut v = vec![1.0_f64; idx + 4];
                v[idx] = bad64;
                assert_eq!(
                    sum(&v),
                    Err(Error::NonFiniteInput {
                        name: "x".to_owned(),
                        index: idx,
                    })
                );
                assert_eq!(
                    asum(&v),
                    Err(Error::NonFiniteInput {
                        name: "x".to_owned(),
                        index: idx,
                    })
                );
                assert_eq!(
                    nrm2(&v),
                    Err(Error::NonFiniteInput {
                        name: "x".to_owned(),
                        index: idx,
                    })
                );
            }
        }
        for bad32 in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            for idx in [0_usize, 5, 16, 513] {
                let mut v = vec![1.0_f32; idx + 4];
                v[idx] = bad32;
                assert_eq!(
                    sum_f32_to_f64(&v),
                    Err(Error::NonFiniteInput {
                        name: "x".to_owned(),
                        index: idx,
                    })
                );
            }
        }
    }

    #[test]
    fn dyadic_super_chunk_parallel_reduction_is_bitwise_identical_to_sequential() {
        // Verify BlockTree dyadic super-chunk associativity across all tricky block counts
        // K in [1..=129] (spanning G = 1, 2, 4, M in [1..=64], odd/prime/pow2+-1 counts).
        let block_counts: &[usize] = if cfg!(miri) {
            &[1, 2, 3, 5, 7, 64, 65]
        } else {
            &[
                1, 2, 3, 4, 5, 7, 8, 15, 16, 31, 32, 33, 63, 64, 65, 100, 128, 129,
            ]
        };
        let eval = |q: usize| -> f64 {
            let sign = if q % 3 < 1 { -1.0 } else { 1.0 };
            sign * (1.0 + ((q * 29 + 7) % 101) as f64 / 31.0) * pow2((q % 11) as i32 - 5)
        };
        for &k in block_counts {
            let seq = reduce_blocks_par(Par::Seq, k, eval);
            for par in [
                Par::Auto,
                Par::Threads(1),
                Par::Threads(2),
                Par::Threads(3),
                Par::Threads(4),
                Par::Threads(8),
            ] {
                let got = reduce_blocks_par(par, k, eval);
                assert_eq!(got.to_bits(), seq.to_bits(), "K={k} par={par:?}");
            }
        }

        // End-to-end 1T == NT bitwise equality on Tree-16 slice drivers.
        let n = if cfg!(miri) { 1030 } else { 65 * 512 + 19 };
        let x: Vec<f64> = (0..n)
            .map(|i| ((i * 43 + 13) % 127) as f64 / 29.0 - 2.125)
            .collect();
        let a32: Vec<f32> = (0..n)
            .map(|i| ((i * 31 + 7) % 89) as f32 / 17.0 - 2.5)
            .collect();
        let b32: Vec<f32> = (0..n)
            .map(|i| 1.5_f32 - ((i * 23 + 3) % 71) as f32 / 19.0)
            .collect();

        let s_seq = sum_tree16(&x, Par::Seq);
        let a_seq = asum_tree16(&x, Par::Seq);
        let n_seq = nrm2_tree16(&x, Par::Seq);
        let sf_seq = sum_f32_to_f64_tree16(&a32, Par::Seq);
        let df_seq = dot_f32_tree16(&a32, &b32, Par::Seq);
        for par in [
            Par::Threads(2),
            Par::Threads(3),
            Par::Threads(4),
            Par::Threads(8),
        ] {
            assert_eq!(sum_tree16(&x, par).to_bits(), s_seq.to_bits());
            assert_eq!(asum_tree16(&x, par).to_bits(), a_seq.to_bits());
            let n_par = nrm2_tree16(&x, par);
            assert_eq!(n_par.0.to_bits(), n_seq.0.to_bits());
            assert_eq!(n_par.1, n_seq.1);
            assert_eq!(sum_f32_to_f64_tree16(&a32, par).to_bits(), sf_seq.to_bits());
            assert_eq!(dot_f32_tree16(&a32, &b32, par).to_bits(), df_seq.to_bits());
        }
    }

    #[test]
    fn compensated_dot_16way_is_alignment_invariant_and_within_one_ulp_of_exact() {
        let lens: &[usize] = if cfg!(miri) {
            &[64, 65, 128, 129]
        } else {
            &[64, 65, 127, 128, 257, 513, 4099]
        };
        let max_n = *lens.last().unwrap();
        let raw_a: Vec<f64> = (0..max_n + 8)
            .map(|i| (((i * 37 + 11) % 131) as f64 - 65.0) * 0.125)
            .collect();
        let raw_b: Vec<f64> = (0..max_n + 8)
            .map(|i| (((i * 23 + 17) % 113) as f64 - 56.0) * 0.0625)
            .collect();
        for &n in lens {
            let (a0, b0) = (&raw_a[..n], &raw_b[..n]);
            let ref_scalar = crate::blas1::with_fma(
                #[inline(always)]
                || super::dot2_16way(a0, b0).0,
            );
            let got0 = compensated_dot(a0, b0).unwrap();
            assert_eq!(got0.to_bits(), ref_scalar.to_bits());
            let exact = linearspan_core::exact::sum_triple_products(
                a0.iter().zip(b0).map(|(&x, &y)| [x, y, 1.0]),
            )
            .unwrap();
            let ulp_diff = got0.to_bits().abs_diff(exact.to_bits());
            assert!(
                ulp_diff <= 1,
                "n={n}: got={got0} exact={exact} ulp={ulp_diff}"
            );
            for off in [1_usize, 3, 7] {
                let mut a_off = vec![0.0_f64; n + off];
                let mut b_off = vec![0.0_f64; n + off];
                a_off[off..].copy_from_slice(a0);
                b_off[off..].copy_from_slice(b0);
                assert_eq!(
                    compensated_dot(&a_off[off..], &b_off[off..])
                        .unwrap()
                        .to_bits(),
                    got0.to_bits()
                );
            }
        }
    }

    #[test]
    fn dot_gradual_covers_unit_cancellation_underflow_overflow_and_non_finite() {
        assert_eq!(dot_gradual(&[], &[]).unwrap().to_bits(), 0);
        assert!(matches!(
            dot_gradual(&[1.0], &[]),
            Err(Error::DimensionMismatch { .. })
        ));

        let dims: &[usize] = if cfg!(miri) {
            &[3, 511, 512, 513]
        } else {
            &[3, 511, 512, 513, 1029]
        };
        for &n in dims {
            // Case 1: quasi-orthogonal unit vectors cancelling O(1) terms down to tiny tail.
            let mut u = vec![0.0_f64; n];
            let mut e = vec![0.0_f64; n];
            u[0] = 0.5;
            u[1] = -0.5;
            e[0] = 0.5;
            e[1] = 0.5;
            u[n - 1] = 1e-170;
            e[n - 1] = 1e-170;
            assert_eq!(dot_gradual(&u, &e).unwrap(), 0.0);

            // Case 2: gradual underflow (1e-165 and 1e-200) -> Ok(0.0) across dim cliff.
            for scale in [1e-165_f64, 1e-200] {
                let a = vec![scale; n];
                let b = vec![scale; n];
                assert_eq!(dot_gradual(&a, &b).unwrap(), 0.0);
                // Negative gradual underflow also succeeds with finite zero.
                let neg_a = vec![-scale; n];
                let res = dot_gradual(&neg_a, &b).unwrap();
                assert_eq!(res, 0.0);
            }

            // Subnormal recovery: 2^-537 * 2^-537 = 2^-1074 survives exact replay.
            let mut sa = vec![0.0_f64; n];
            let mut sb = vec![0.0_f64; n];
            sa[0] = pow2(-537);
            sb[0] = pow2(-537);
            assert_eq!(dot_gradual(&sa, &sb).unwrap(), f64::from_bits(1));

            // Case 3a: genuine overflow (1e308 / f64::MAX) fails closed with NumericalInstability.
            let mut ovf_a = vec![0.0_f64; n];
            let mut ovf_b = vec![0.0_f64; n];
            ovf_a[0] = f64::MAX;
            ovf_b[0] = 2.0;
            assert!(matches!(
                dot_gradual(&ovf_a, &ovf_b),
                Err(Error::NumericalInstability { .. })
            ));
            ovf_a[0] = 1e308;
            ovf_b[0] = 10.0;
            assert!(matches!(
                dot_gradual(&ovf_a, &ovf_b),
                Err(Error::NumericalInstability { .. })
            ));

            // Cancelling overflow + gradual underflow recovers Ok(0.0).
            let mut can_a = vec![0.0_f64; n];
            let mut can_b = vec![0.0_f64; n];
            can_a[0] = f64::MAX;
            can_b[0] = 2.0;
            can_a[1] = -f64::MAX;
            can_b[1] = 2.0;
            can_a[n - 1] = 1e-200;
            can_b[n - 1] = 1e-200;
            assert_eq!(dot_gradual(&can_a, &can_b).unwrap(), 0.0);

            // Case 3b: NaN / ±Inf fail closed with NonFiniteInput (a checked before b).
            for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
                let mut ba = vec![1e-200; n];
                let mut bb = vec![1e-200; n];
                ba[n - 1] = bad;
                assert_eq!(
                    dot_gradual(&ba, &bb),
                    Err(Error::NonFiniteInput {
                        name: "a".to_owned(),
                        index: n - 1,
                    })
                );
                ba[n - 1] = 0.0;
                bb[n - 1] = bad;
                assert_eq!(
                    dot_gradual(&ba, &bb),
                    Err(Error::NonFiniteInput {
                        name: "b".to_owned(),
                        index: n - 1,
                    })
                );
            }
        }
    }
}
