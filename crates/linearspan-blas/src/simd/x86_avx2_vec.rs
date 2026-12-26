//! Quarantined `x86_64` AVX2+FMA checked BLAS-1 vector kernels (`vec_{add,sub}_{into,in_place}`,
//! `scale_into`, `hadamard_mul_into`, `xpby`, `widen_f32_to_f64`, `dot_f32`, `argmax_abs`),
//! backward exponent-ceiling pre-scans, fused allocating `mat_{add,sub}` commits, and
//! L1d-blocked `4 x 4` tile-transpose microkernels (`f64 -> f64`, `f32 -> f32`, and fused
//! widening `f32 -> f64`).
//!
//! Every kernel maintains exact `0`-ULP parity with its paired pure-safe scalar reference
//! implementation across arbitrary alignments, tail lengths, subnormals, signed zeros (`±0.0`),
//! `±Inf`, and quiet/signaling `NaN` bit patterns.

#![allow(
    unsafe_code,
    reason = "Quarantined runtime-checked x86_64 AVX2+FMA checked BLAS-1 vector and 4x4 tile-transpose microkernels on bounds-checked slices."
)]

use core::any::TypeId;
use std::arch::x86_64::{
    __m128, __m128i, __m256d, __m256i, _mm_add_sd, _mm_castsi128_ps, _mm_cvtsd_f64, _mm_loadu_ps,
    _mm_loadu_si128, _mm_storeu_si128, _mm_unpackhi_epi32, _mm_unpackhi_epi64, _mm_unpacklo_epi32,
    _mm_unpacklo_epi64, _mm256_add_epi32, _mm256_add_epi64, _mm256_add_pd, _mm256_and_si256,
    _mm256_blendv_epi8, _mm256_castpd_si256, _mm256_castpd256_pd128, _mm256_castsi256_ps,
    _mm256_cmpeq_epi32, _mm256_cmpeq_epi64, _mm256_cmpgt_epi64, _mm256_cvtps_pd,
    _mm256_extractf128_pd, _mm256_fmadd_pd, _mm256_hadd_pd, _mm256_max_epu32, _mm256_min_epu32,
    _mm256_movemask_ps, _mm256_mul_pd, _mm256_or_si256, _mm256_set1_epi32, _mm256_set1_epi64x,
    _mm256_set1_pd, _mm256_setr_epi64x, _mm256_setzero_pd, _mm256_setzero_si256,
    _mm256_storeu_si256, _mm256_sub_pd,
};

use linearspan_core::{Error, Float, MatMut, Result};

use super::stream::transpose4;
use super::x86_avx2::has_avx2_fma;
use super::x86_avx2_direct::{loadu_pd4, storeu_pd4};

/// Non-negative 63-bit magnitude threshold where IEEE-754 binary64 values become non-finite
/// (`±Inf` has magnitude bits `0x7ff0_0000_0000_0000`, `NaN` has `> 0x7ff0_0000_0000_0000`).
const INF_MAG_BITS_I64: i64 = 0x7ff0_0000_0000_0000;

/// Minimum slice length where runtime AVX2 dispatch beats the inline SSE2 fast path on
/// checked `f64` elementwise vector scans and operations (`16` `f64`s = 128 bytes = 2 cache lines).
pub(super) const VEC_AVX2_MIN: usize = 16;

/// Minimum slice length where runtime AVX2 dispatch beats the inline SSE2 fast path on
/// widening `f32` inner products (`32` `f32`s = 128 bytes = 2 cache lines).
const DOT_F32_AVX2_MIN: usize = 32;

/// Minimum slice length where runtime AVX2 dispatch beats the inline SSE2 4-way loop on
/// store-bound single-pass operations (`widen_f32_to_f64`, `scal`: 8 cache lines written).
pub(super) const STREAM_STORE_AVX2_MIN: usize = 64;

/// Minimum slice length for AVX2 integer-magnitude `argmax_abs` (`2 x 16`-wide vector blocks).
const ARGMAX_AVX2_MIN: usize = 32;

/// Return the `0..=3` element prefix needed to 32-byte align `dst` so main-loop 256-bit stores
/// never split across 64-byte cache lines, safely falling back to `0` if alignment is non-8B or
/// indeterminate under Miri.
#[inline(always)]
pub(super) fn align32_peel(dst: &[f64]) -> usize {
    let off = dst.as_ptr().align_offset(32);
    if off < 4 && off <= dst.len() { off } else { 0 }
}

/// Unaligned 128-bit load of `4` contiguous `f32` values from a safe fixed-size reference.
#[inline]
#[target_feature(enable = "avx2,fma")]
fn loadu_ps4(src: &[f32; 4]) -> __m128 {
    let ptr = src.as_ptr();
    // SAFETY: `src` is a live shared reference to `[f32; 4]` (16 initialized bytes), so `ptr`
    // is non-null, carries valid provenance for 16 bytes, and `_mm_loadu_ps` imposes no 16-byte
    // alignment requirement; `avx2` (which implies SSE) is enabled by `#[target_feature]`.
    unsafe { _mm_loadu_ps(ptr) }
}

/// Bit-preserving unaligned 128-bit integer load of `4` contiguous `f32` bit patterns.
#[inline]
#[target_feature(enable = "avx2,fma")]
fn loadu_f32x4_bits(src: &[f32; 4]) -> __m128i {
    let ptr = src.as_ptr().cast::<__m128i>();
    // SAFETY: `src` is a live shared reference to `[f32; 4]` (16 initialized bytes), so `ptr`
    // is non-null, carries valid shared provenance for 16 bytes, and `_mm_loadu_si128` imposes
    // no 16-byte alignment requirement and performs zero floating-point NaN canonicalization.
    unsafe { _mm_loadu_si128(ptr) }
}

/// Bit-preserving unaligned 128-bit integer store of `4` contiguous `f32` bit patterns.
#[inline]
#[target_feature(enable = "avx2,fma")]
fn storeu_f32x4_bits(dst: &mut [f32; 4], vals: __m128i) {
    let ptr = dst.as_mut_ptr().cast::<__m128i>();
    // SAFETY: `dst` is an exclusive mutable reference to `[f32; 4]` (16 writable bytes), so
    // `ptr` is non-null, unaliased, carries valid mutable provenance for 16 bytes, and
    // `_mm_storeu_si128` imposes no 16-byte alignment requirement.
    unsafe { _mm_storeu_si128(ptr, vals) }
}

/// Unaligned 256-bit store of `4` signed 64-bit integers into an exclusive fixed-size reference.
#[inline]
#[target_feature(enable = "avx2,fma")]
fn storeu_i64x4(dst: &mut [i64; 4], vals: __m256i) {
    let ptr = dst.as_mut_ptr().cast::<__m256i>();
    // SAFETY: `dst` is an exclusive mutable reference to `[i64; 4]` (32 writable bytes), so
    // `ptr` is non-null, unaliased, carries valid mutable provenance for 32 bytes, and
    // `_mm256_storeu_si256` imposes no 32-byte alignment requirement; `avx2` is enabled.
    unsafe { _mm256_storeu_si256(ptr, vals) }
}

/// Horizontal pairwise reduction `(lane0 + lane1) + (lane2 + lane3)` matching 4-way scalar order.
#[inline]
#[target_feature(enable = "avx2,fma")]
fn hsum_pd(v: __m256d) -> f64 {
    let pairs = _mm256_hadd_pd(v, v);
    _mm_cvtsd_f64(_mm_add_sd(
        _mm256_castpd256_pd128(pairs),
        _mm256_extractf128_pd::<1>(pairs),
    ))
}

// ============================================================================
// Backward Exponent-Ceiling Pre-Scans & Fused Checked Elementwise Commits
// ============================================================================

/// Double each 32-bit word (`high_u32 << 1` clears the `f64` sign bit 63 in odd `u32` lanes) and
/// track unsigned 32-bit lane maxima. Odd `u32` lanes stay `< (exp_limit << 21)` iff every `f64`
/// has biased exponent strictly `< exp_limit` (`(v.to_bits() & ABS_MASK) < (exp_limit << 52)`).
#[inline]
#[target_feature(enable = "avx2,fma")]
fn accum_max_hi_epu32(acc: __m256i, v: __m256d) -> __m256i {
    let bits = _mm256_castpd_si256(v);
    _mm256_max_epu32(acc, _mm256_add_epi32(bits, bits))
}

/// Register-only odd-lane unsigned 32-bit ceiling check (`acc_u32[2k+1] < (exp_limit << 21)`).
#[inline]
#[target_feature(enable = "avx2,fma")]
fn max_hi_epu32_lt(acc: __m256i, exp_limit: u32) -> bool {
    let thresh = _mm256_set1_epi32((exp_limit << 21) as i32);
    let ge = _mm256_cmpeq_epi32(_mm256_min_epu32(acc, thresh), thresh);
    (_mm256_movemask_ps(_mm256_castsi256_ps(ge)) & 0b1010_1010) == 0
}

/// Backward 16-wide + 4-wide AVX2 exponent-ceiling scan leaving the slice prefix cache-hot.
#[cfg_attr(all(target_feature = "avx2", target_feature = "fma"), inline)]
#[target_feature(enable = "avx2,fma")]
fn slice_exp_lt_avx2_impl(s: &[f64], exp_limit: u32) -> bool {
    let limit_bits = u64::from(exp_limit) << 52;
    let (blocks, tail) = s.as_chunks::<16>();
    let (quads, rem) = tail.as_chunks::<4>();
    for &v in rem.iter().rev() {
        if (v.to_bits() & (u64::MAX >> 1)) >= limit_bits {
            return false;
        }
    }
    let mut m0 = _mm256_setzero_si256();
    let mut m1 = _mm256_setzero_si256();
    let mut m2 = _mm256_setzero_si256();
    let mut m3 = _mm256_setzero_si256();
    for q in quads.iter().rev() {
        m0 = accum_max_hi_epu32(m0, loadu_pd4(q));
    }
    for blk in blocks.iter().rev() {
        let (c, _) = blk.as_chunks::<4>();
        m0 = accum_max_hi_epu32(m0, loadu_pd4(&c[0]));
        m1 = accum_max_hi_epu32(m1, loadu_pd4(&c[1]));
        m2 = accum_max_hi_epu32(m2, loadu_pd4(&c[2]));
        m3 = accum_max_hi_epu32(m3, loadu_pd4(&c[3]));
    }
    let m01 = _mm256_max_epu32(m0, m1);
    let m23 = _mm256_max_epu32(m2, m3);
    max_hi_epu32_lt(_mm256_max_epu32(m01, m23), exp_limit)
}

/// Zipped backward 16-wide + 4-wide AVX2 dual-slice exponent-ceiling scan keeping the leading
/// prefix of BOTH `a` and `b` hot in L1/L2/L3 cache immediately before the forward commit.
#[cfg_attr(all(target_feature = "avx2", target_feature = "fma"), inline)]
#[target_feature(enable = "avx2,fma")]
fn slices_exp_lt2_avx2_impl(a: &[f64], exp_a: u32, b: &[f64], exp_b: u32) -> bool {
    let n = a.len().min(b.len());
    let (a, b) = (&a[..n], &b[..n]);
    let lim_a = u64::from(exp_a) << 52;
    let lim_b = u64::from(exp_b) << 52;
    let (ba, ta) = a.as_chunks::<16>();
    let (bb, tb) = b.as_chunks::<16>();
    let (qa, ra) = ta.as_chunks::<4>();
    let (qb, rb) = tb.as_chunks::<4>();
    for (&va, &vb) in ra.iter().zip(rb.iter()).rev() {
        if (va.to_bits() & (u64::MAX >> 1)) >= lim_a || (vb.to_bits() & (u64::MAX >> 1)) >= lim_b {
            return false;
        }
    }

    if exp_a == exp_b {
        let mut m0 = _mm256_setzero_si256();
        let mut m1 = _mm256_setzero_si256();
        let mut m2 = _mm256_setzero_si256();
        let mut m3 = _mm256_setzero_si256();
        for (va, vb) in qa.iter().zip(qb.iter()).rev() {
            m0 = accum_max_hi_epu32(m0, loadu_pd4(va));
            m1 = accum_max_hi_epu32(m1, loadu_pd4(vb));
        }
        for (ka, kb) in ba.iter().zip(bb.iter()).rev() {
            let (ca, _) = ka.as_chunks::<4>();
            let (cb, _) = kb.as_chunks::<4>();
            m0 = accum_max_hi_epu32(m0, loadu_pd4(&ca[0]));
            m1 = accum_max_hi_epu32(m1, loadu_pd4(&ca[1]));
            m2 = accum_max_hi_epu32(m2, loadu_pd4(&ca[2]));
            m3 = accum_max_hi_epu32(m3, loadu_pd4(&ca[3]));
            m0 = accum_max_hi_epu32(m0, loadu_pd4(&cb[0]));
            m1 = accum_max_hi_epu32(m1, loadu_pd4(&cb[1]));
            m2 = accum_max_hi_epu32(m2, loadu_pd4(&cb[2]));
            m3 = accum_max_hi_epu32(m3, loadu_pd4(&cb[3]));
        }
        let m01 = _mm256_max_epu32(m0, m1);
        let m23 = _mm256_max_epu32(m2, m3);
        return max_hi_epu32_lt(_mm256_max_epu32(m01, m23), exp_a);
    }

    let mut ma0 = _mm256_setzero_si256();
    let mut ma1 = _mm256_setzero_si256();
    let mut mb0 = _mm256_setzero_si256();
    let mut mb1 = _mm256_setzero_si256();
    for (va, vb) in qa.iter().zip(qb.iter()).rev() {
        ma0 = accum_max_hi_epu32(ma0, loadu_pd4(va));
        mb0 = accum_max_hi_epu32(mb0, loadu_pd4(vb));
    }
    for (ka, kb) in ba.iter().zip(bb.iter()).rev() {
        let (ca, _) = ka.as_chunks::<4>();
        let (cb, _) = kb.as_chunks::<4>();
        ma0 = accum_max_hi_epu32(ma0, loadu_pd4(&ca[0]));
        ma1 = accum_max_hi_epu32(ma1, loadu_pd4(&ca[1]));
        ma0 = accum_max_hi_epu32(ma0, loadu_pd4(&ca[2]));
        ma1 = accum_max_hi_epu32(ma1, loadu_pd4(&ca[3]));
        mb0 = accum_max_hi_epu32(mb0, loadu_pd4(&cb[0]));
        mb1 = accum_max_hi_epu32(mb1, loadu_pd4(&cb[1]));
        mb0 = accum_max_hi_epu32(mb0, loadu_pd4(&cb[2]));
        mb1 = accum_max_hi_epu32(mb1, loadu_pd4(&cb[3]));
    }
    max_hi_epu32_lt(_mm256_max_epu32(ma0, ma1), exp_a)
        && max_hi_epu32_lt(_mm256_max_epu32(mb0, mb1), exp_b)
}

#[inline]
pub(crate) fn try_slice_exp_lt_avx2(s: &[f64], exp_limit: u32) -> Option<bool> {
    if s.len() < VEC_AVX2_MIN || !has_avx2_fma() {
        return None;
    }
    // SAFETY: `has_avx2_fma()` verified `avx2` and `fma`; `s` is a valid shared slice.
    Some(unsafe { slice_exp_lt_avx2_impl(s, exp_limit) })
}

#[inline]
pub(crate) fn try_slices_exp_lt2_avx2(
    a: &[f64],
    exp_a: u32,
    b: &[f64],
    exp_b: u32,
) -> Option<bool> {
    if a.len().min(b.len()) < VEC_AVX2_MIN || !has_avx2_fma() {
        return None;
    }
    // SAFETY: `has_avx2_fma()` verified `avx2` and `fma`; `a` and `b` are valid shared slices.
    Some(unsafe { slices_exp_lt2_avx2_impl(a, exp_a, b, exp_b) })
}

#[cfg_attr(all(target_feature = "avx2", target_feature = "fma"), inline)]
#[target_feature(enable = "avx2,fma")]
fn binary_slices_avx2_impl<const SUB: bool>(dst: &mut [f64], a: &[f64], b: &[f64]) {
    let n = dst.len().min(a.len()).min(b.len());
    let (dst, a, b) = (&mut dst[..n], &a[..n], &b[..n]);
    let lead = align32_peel(dst);
    for i in 0..lead {
        dst[i] = if SUB { a[i] - b[i] } else { a[i] + b[i] };
    }
    let (qd, td) = dst[lead..].as_chunks_mut::<16>();
    let (qa, ta) = a[lead..].as_chunks::<16>();
    let (qb, tb) = b[lead..].as_chunks::<16>();

    for ((kd, ka), kb) in qd.iter_mut().zip(qa.iter()).zip(qb.iter()) {
        let (cd, _) = kd.as_chunks_mut::<4>();
        let (ca, _) = ka.as_chunks::<4>();
        let (cb, _) = kb.as_chunks::<4>();
        for k in 0..4 {
            let va = loadu_pd4(&ca[k]);
            let vb = loadu_pd4(&cb[k]);
            let r = if SUB {
                _mm256_sub_pd(va, vb)
            } else {
                _mm256_add_pd(va, vb)
            };
            storeu_pd4(&mut cd[k], r);
        }
    }

    let (vd, rd) = td.as_chunks_mut::<4>();
    let (va, ra) = ta.as_chunks::<4>();
    let (vb, rb) = tb.as_chunks::<4>();
    for ((d, x), y) in vd.iter_mut().zip(va.iter()).zip(vb.iter()) {
        let r = if SUB {
            _mm256_sub_pd(loadu_pd4(x), loadu_pd4(y))
        } else {
            _mm256_add_pd(loadu_pd4(x), loadu_pd4(y))
        };
        storeu_pd4(d, r);
    }

    for ((d, &x), &y) in rd.iter_mut().zip(ra.iter()).zip(rb.iter()) {
        *d = if SUB { x - y } else { x + y };
    }
}

#[cfg_attr(all(target_feature = "avx2", target_feature = "fma"), inline)]
#[target_feature(enable = "avx2,fma")]
fn binary_in_place_avx2_impl<const SUB: bool>(dst: &mut [f64], rhs: &[f64]) {
    let n = dst.len().min(rhs.len());
    let (dst, rhs) = (&mut dst[..n], &rhs[..n]);
    let lead = align32_peel(dst);
    for i in 0..lead {
        if SUB {
            dst[i] -= rhs[i];
        } else {
            dst[i] += rhs[i];
        }
    }
    let (qd, td) = dst[lead..].as_chunks_mut::<16>();
    let (qr, tr) = rhs[lead..].as_chunks::<16>();
    for (kd, kr) in qd.iter_mut().zip(qr.iter()) {
        let (cd, _) = kd.as_chunks_mut::<4>();
        let (cr, _) = kr.as_chunks::<4>();
        for k in 0..4 {
            let vd = loadu_pd4(&cd[k]);
            let vr = loadu_pd4(&cr[k]);
            let r = if SUB {
                _mm256_sub_pd(vd, vr)
            } else {
                _mm256_add_pd(vd, vr)
            };
            storeu_pd4(&mut cd[k], r);
        }
    }
    let (vd, rd) = td.as_chunks_mut::<4>();
    let (vr, rr) = tr.as_chunks::<4>();
    for (d, r) in vd.iter_mut().zip(vr.iter()) {
        let res = if SUB {
            _mm256_sub_pd(loadu_pd4(d), loadu_pd4(r))
        } else {
            _mm256_add_pd(loadu_pd4(d), loadu_pd4(r))
        };
        storeu_pd4(d, res);
    }
    for (d, &r) in rd.iter_mut().zip(rr.iter()) {
        if SUB {
            *d -= r;
        } else {
            *d += r;
        }
    }
}

#[cfg_attr(all(target_feature = "avx2", target_feature = "fma"), inline)]
#[target_feature(enable = "avx2,fma")]
fn checked_binary_slices_avx2_impl<const SUB: bool>(dst: &mut [f64], a: &[f64], b: &[f64]) -> bool {
    if !slices_exp_lt2_avx2_impl(a, 2046, b, 2046) {
        return false;
    }
    binary_slices_avx2_impl::<SUB>(dst, a, b);
    true
}

#[cfg_attr(all(target_feature = "avx2", target_feature = "fma"), inline)]
#[target_feature(enable = "avx2,fma")]
fn checked_binary_in_place_avx2_impl<const SUB: bool>(dst: &mut [f64], rhs: &[f64]) -> bool {
    if !slices_exp_lt2_avx2_impl(dst, 2046, rhs, 2046) {
        return false;
    }
    binary_in_place_avx2_impl::<SUB>(dst, rhs);
    true
}

/// Single-dispatch checked `dst = a ± b`: returns `None` for short slices or non-AVX2 CPUs,
/// `Some(true)` on fast commit, or `Some(false)` (leaving `dst` untouched) if slow preflight is needed.
#[inline]
pub(crate) fn try_checked_binary_slices_avx2<const SUB: bool>(
    dst: &mut [f64],
    a: &[f64],
    b: &[f64],
) -> Option<bool> {
    if dst.len().min(a.len()).min(b.len()) < VEC_AVX2_MIN || !has_avx2_fma() {
        return None;
    }
    // SAFETY: `has_avx2_fma()` verified `avx2` and `fma`; `dst` is exclusive and `a`, `b` are shared.
    Some(unsafe { checked_binary_slices_avx2_impl::<SUB>(dst, a, b) })
}

/// Single-dispatch checked `dst ±= rhs`: returns `None` for short slices or non-AVX2 CPUs,
/// `Some(true)` on fast commit, or `Some(false)` (leaving `dst` untouched) if slow preflight is needed.
#[inline]
pub(crate) fn try_checked_binary_in_place_avx2<const SUB: bool>(
    dst: &mut [f64],
    rhs: &[f64],
) -> Option<bool> {
    if dst.len().min(rhs.len()) < VEC_AVX2_MIN || !has_avx2_fma() {
        return None;
    }
    // SAFETY: `has_avx2_fma()` verified `avx2` and `fma`; `dst` is exclusive and `rhs` is shared.
    Some(unsafe { checked_binary_in_place_avx2_impl::<SUB>(dst, rhs) })
}

/// Pure IEEE-754 (`0`-ULP, zero FMA contraction) dispatched slice addition `dst = a + b`.
#[inline]
pub(crate) fn add_slices_dispatch(dst: &mut [f64], a: &[f64], b: &[f64]) {
    let n = dst.len().min(a.len()).min(b.len());
    if n >= VEC_AVX2_MIN && has_avx2_fma() {
        // SAFETY: `has_avx2_fma()` verified `avx2` and `fma`; `dst` is exclusive and `a`, `b` are shared.
        unsafe { binary_slices_avx2_impl::<false>(&mut dst[..n], &a[..n], &b[..n]) };
        return;
    }
    let (cd, rd) = dst[..n].as_chunks_mut::<4>();
    let (ca, ra) = a[..n].as_chunks::<4>();
    let (cb, rb) = b[..n].as_chunks::<4>();
    for ((d, x), y) in cd.iter_mut().zip(ca).zip(cb) {
        d[0] = x[0] + y[0];
        d[1] = x[1] + y[1];
        d[2] = x[2] + y[2];
        d[3] = x[3] + y[3];
    }
    for ((d, &x), &y) in rd.iter_mut().zip(ra).zip(rb) {
        *d = x + y;
    }
}

/// Pure IEEE-754 (`0`-ULP, zero FMA contraction) dispatched slice subtraction `dst = a - b`.
#[inline]
pub(crate) fn sub_slices_dispatch(dst: &mut [f64], a: &[f64], b: &[f64]) {
    let n = dst.len().min(a.len()).min(b.len());
    if n >= VEC_AVX2_MIN && has_avx2_fma() {
        // SAFETY: `has_avx2_fma()` verified `avx2` and `fma`; `dst` is exclusive and `a`, `b` are shared.
        unsafe { binary_slices_avx2_impl::<true>(&mut dst[..n], &a[..n], &b[..n]) };
        return;
    }
    let (cd, rd) = dst[..n].as_chunks_mut::<4>();
    let (ca, ra) = a[..n].as_chunks::<4>();
    let (cb, rb) = b[..n].as_chunks::<4>();
    for ((d, x), y) in cd.iter_mut().zip(ca).zip(cb) {
        d[0] = x[0] - y[0];
        d[1] = x[1] - y[1];
        d[2] = x[2] - y[2];
        d[3] = x[3] - y[3];
    }
    for ((d, &x), &y) in rd.iter_mut().zip(ra).zip(rb) {
        *d = x - y;
    }
}

/// Pure IEEE-754 (`0`-ULP) dispatched in-place slice addition/subtraction `dst += rhs` / `dst -= rhs`.
#[inline]
pub(crate) fn add_sub_in_place_dispatch<const SUB: bool>(dst: &mut [f64], rhs: &[f64]) {
    let n = dst.len().min(rhs.len());
    if n >= VEC_AVX2_MIN && has_avx2_fma() {
        // SAFETY: `has_avx2_fma()` verified `avx2` and `fma`; `dst` is exclusive and `rhs` is shared.
        unsafe { binary_in_place_avx2_impl::<SUB>(&mut dst[..n], &rhs[..n]) };
        return;
    }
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

/// Single-pass AVX2 compute + output-finiteness certification for allocating `mat_add` / `mat_sub`.
#[cfg_attr(all(target_feature = "avx2", target_feature = "fma"), inline)]
#[target_feature(enable = "avx2,fma")]
fn fused_binary_alloc_avx2_impl<const SUB: bool>(dst: &mut [f64], a: &[f64], b: &[f64]) -> bool {
    let n = dst.len().min(a.len()).min(b.len());
    let (dst, a, b) = (&mut dst[..n], &a[..n], &b[..n]);
    let lead = align32_peel(dst);
    let mut tail_ok = true;
    for i in 0..lead {
        let r = if SUB { a[i] - b[i] } else { a[i] + b[i] };
        tail_ok &= r.is_finite();
        dst[i] = r;
    }
    let (qd, td) = dst[lead..].as_chunks_mut::<16>();
    let (qa, ta) = a[lead..].as_chunks::<16>();
    let (qb, tb) = b[lead..].as_chunks::<16>();
    let mut m0 = _mm256_setzero_si256();
    let mut m1 = _mm256_setzero_si256();

    for ((kd, ka), kb) in qd.iter_mut().zip(qa.iter()).zip(qb.iter()) {
        let (cd, _) = kd.as_chunks_mut::<4>();
        let (ca, _) = ka.as_chunks::<4>();
        let (cb, _) = kb.as_chunks::<4>();
        let r0 = if SUB {
            _mm256_sub_pd(loadu_pd4(&ca[0]), loadu_pd4(&cb[0]))
        } else {
            _mm256_add_pd(loadu_pd4(&ca[0]), loadu_pd4(&cb[0]))
        };
        let r1 = if SUB {
            _mm256_sub_pd(loadu_pd4(&ca[1]), loadu_pd4(&cb[1]))
        } else {
            _mm256_add_pd(loadu_pd4(&ca[1]), loadu_pd4(&cb[1]))
        };
        let r2 = if SUB {
            _mm256_sub_pd(loadu_pd4(&ca[2]), loadu_pd4(&cb[2]))
        } else {
            _mm256_add_pd(loadu_pd4(&ca[2]), loadu_pd4(&cb[2]))
        };
        let r3 = if SUB {
            _mm256_sub_pd(loadu_pd4(&ca[3]), loadu_pd4(&cb[3]))
        } else {
            _mm256_add_pd(loadu_pd4(&ca[3]), loadu_pd4(&cb[3]))
        };
        m0 = accum_max_hi_epu32(m0, r0);
        m1 = accum_max_hi_epu32(m1, r1);
        m0 = accum_max_hi_epu32(m0, r2);
        m1 = accum_max_hi_epu32(m1, r3);
        storeu_pd4(&mut cd[0], r0);
        storeu_pd4(&mut cd[1], r1);
        storeu_pd4(&mut cd[2], r2);
        storeu_pd4(&mut cd[3], r3);
    }

    let (vd, rd) = td.as_chunks_mut::<4>();
    let (va, ra) = ta.as_chunks::<4>();
    let (vb, rb) = tb.as_chunks::<4>();
    for ((d, x), y) in vd.iter_mut().zip(va.iter()).zip(vb.iter()) {
        let r = if SUB {
            _mm256_sub_pd(loadu_pd4(x), loadu_pd4(y))
        } else {
            _mm256_add_pd(loadu_pd4(x), loadu_pd4(y))
        };
        m0 = accum_max_hi_epu32(m0, r);
        storeu_pd4(d, r);
    }
    for ((d, &x), &y) in rd.iter_mut().zip(ra.iter()).zip(rb.iter()) {
        let r = if SUB { x - y } else { x + y };
        tail_ok &= r.is_finite();
        *d = r;
    }

    tail_ok && max_hi_epu32_lt(_mm256_max_epu32(m0, m1), 2047)
}

#[inline]
pub(crate) fn try_fused_binary_alloc_avx2(
    dst: &mut [f64],
    a: &[f64],
    b: &[f64],
    sub: bool,
) -> Option<bool> {
    if dst.len().min(a.len()).min(b.len()) < VEC_AVX2_MIN || !has_avx2_fma() {
        return None;
    }
    if sub {
        // SAFETY: `has_avx2_fma()` verified `avx2` and `fma`; `dst` is exclusive and `a`, `b` are shared.
        Some(unsafe { fused_binary_alloc_avx2_impl::<true>(dst, a, b) })
    } else {
        // SAFETY: `has_avx2_fma()` verified `avx2` and `fma`; `dst` is exclusive and `a`, `b` are shared.
        Some(unsafe { fused_binary_alloc_avx2_impl::<false>(dst, a, b) })
    }
}

#[cfg_attr(all(target_feature = "avx2", target_feature = "fma"), inline)]
#[target_feature(enable = "avx2,fma")]
fn scale_slices_avx2_impl(dst: &mut [f64], alpha: f64, x: &[f64]) {
    let n = dst.len().min(x.len());
    let (dst, x) = (&mut dst[..n], &x[..n]);
    let lead = align32_peel(dst);
    for i in 0..lead {
        dst[i] = alpha * x[i];
    }
    let av = _mm256_set1_pd(alpha);
    let (qd, td) = dst[lead..].as_chunks_mut::<16>();
    let (qx, tx) = x[lead..].as_chunks::<16>();
    for (kd, kx) in qd.iter_mut().zip(qx.iter()) {
        let (cd, _) = kd.as_chunks_mut::<4>();
        let (cx, _) = kx.as_chunks::<4>();
        let r0 = _mm256_mul_pd(av, loadu_pd4(&cx[0]));
        let r1 = _mm256_mul_pd(av, loadu_pd4(&cx[1]));
        let r2 = _mm256_mul_pd(av, loadu_pd4(&cx[2]));
        let r3 = _mm256_mul_pd(av, loadu_pd4(&cx[3]));
        storeu_pd4(&mut cd[0], r0);
        storeu_pd4(&mut cd[1], r1);
        storeu_pd4(&mut cd[2], r2);
        storeu_pd4(&mut cd[3], r3);
    }
    let (vd, rd) = td.as_chunks_mut::<4>();
    let (vx, rx) = tx.as_chunks::<4>();
    for (d, s) in vd.iter_mut().zip(vx.iter()) {
        storeu_pd4(d, _mm256_mul_pd(av, loadu_pd4(s)));
    }
    for (d, &v) in rd.iter_mut().zip(rx.iter()) {
        *d = alpha * v;
    }
}

#[cfg_attr(all(target_feature = "avx2", target_feature = "fma"), inline)]
#[target_feature(enable = "avx2,fma")]
fn scale_checked_avx2_impl(dst: &mut [f64], alpha: f64, x: &[f64]) -> bool {
    if !slice_exp_lt_avx2_impl(x, 1534) {
        return false;
    }
    scale_slices_avx2_impl(dst, alpha, x);
    true
}

/// Single-dispatch checked `dst = alpha * x` (caller verified `mul_safe(alpha)`).
#[inline]
pub(crate) fn try_scale_checked_avx2(dst: &mut [f64], alpha: f64, x: &[f64]) -> Option<bool> {
    if dst.len().min(x.len()) < VEC_AVX2_MIN || !has_avx2_fma() {
        return None;
    }
    // SAFETY: `has_avx2_fma()` verified `avx2` and `fma`; `dst` is exclusive and `x` is shared.
    Some(unsafe { scale_checked_avx2_impl(dst, alpha, x) })
}

/// Pure IEEE-754 (`0`-ULP) dispatched `dst[i] = alpha * x[i]`.
#[inline]
pub(crate) fn scale_slices_avx2(dst: &mut [f64], alpha: f64, x: &[f64]) {
    let n = dst.len().min(x.len());
    if n >= VEC_AVX2_MIN && has_avx2_fma() {
        // SAFETY: `has_avx2_fma()` verified `avx2` and `fma`; `dst` is exclusive and `x` is shared.
        unsafe { scale_slices_avx2_impl(&mut dst[..n], alpha, &x[..n]) };
        return;
    }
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

#[cfg_attr(all(target_feature = "avx2", target_feature = "fma"), inline)]
#[target_feature(enable = "avx2,fma")]
fn hadamard_slices_avx2_impl(dst: &mut [f64], a: &[f64], b: &[f64]) {
    let n = dst.len().min(a.len()).min(b.len());
    let (dst, a, b) = (&mut dst[..n], &a[..n], &b[..n]);
    let lead = align32_peel(dst);
    for i in 0..lead {
        dst[i] = a[i] * b[i];
    }
    let (qd, td) = dst[lead..].as_chunks_mut::<16>();
    let (qa, ta) = a[lead..].as_chunks::<16>();
    let (qb, tb) = b[lead..].as_chunks::<16>();
    for ((kd, ka), kb) in qd.iter_mut().zip(qa.iter()).zip(qb.iter()) {
        let (cd, _) = kd.as_chunks_mut::<4>();
        let (ca, _) = ka.as_chunks::<4>();
        let (cb, _) = kb.as_chunks::<4>();
        let r0 = _mm256_mul_pd(loadu_pd4(&ca[0]), loadu_pd4(&cb[0]));
        let r1 = _mm256_mul_pd(loadu_pd4(&ca[1]), loadu_pd4(&cb[1]));
        let r2 = _mm256_mul_pd(loadu_pd4(&ca[2]), loadu_pd4(&cb[2]));
        let r3 = _mm256_mul_pd(loadu_pd4(&ca[3]), loadu_pd4(&cb[3]));
        storeu_pd4(&mut cd[0], r0);
        storeu_pd4(&mut cd[1], r1);
        storeu_pd4(&mut cd[2], r2);
        storeu_pd4(&mut cd[3], r3);
    }
    let (vd, rd) = td.as_chunks_mut::<4>();
    let (va, ra) = ta.as_chunks::<4>();
    let (vb, rb) = tb.as_chunks::<4>();
    for ((d, x), y) in vd.iter_mut().zip(va.iter()).zip(vb.iter()) {
        storeu_pd4(d, _mm256_mul_pd(loadu_pd4(x), loadu_pd4(y)));
    }
    for ((d, &u), &v) in rd.iter_mut().zip(ra.iter()).zip(rb.iter()) {
        *d = u * v;
    }
}

#[cfg_attr(all(target_feature = "avx2", target_feature = "fma"), inline)]
#[target_feature(enable = "avx2,fma")]
fn hadamard_checked_avx2_impl(dst: &mut [f64], a: &[f64], b: &[f64]) -> bool {
    if !slices_exp_lt2_avx2_impl(a, 1534, b, 1534) {
        return false;
    }
    hadamard_slices_avx2_impl(dst, a, b);
    true
}

/// Single-dispatch checked `dst = a * b`.
#[inline]
pub(crate) fn try_hadamard_checked_avx2(dst: &mut [f64], a: &[f64], b: &[f64]) -> Option<bool> {
    if dst.len().min(a.len()).min(b.len()) < VEC_AVX2_MIN || !has_avx2_fma() {
        return None;
    }
    // SAFETY: `has_avx2_fma()` verified `avx2` and `fma`; `dst` is exclusive and `a`, `b` are shared.
    Some(unsafe { hadamard_checked_avx2_impl(dst, a, b) })
}

/// Pure IEEE-754 (`0`-ULP) dispatched `dst[i] = a[i] * b[i]`.
#[inline]
pub(crate) fn hadamard_slices_avx2(dst: &mut [f64], a: &[f64], b: &[f64]) {
    let n = dst.len().min(a.len()).min(b.len());
    if n >= VEC_AVX2_MIN && has_avx2_fma() {
        // SAFETY: `has_avx2_fma()` verified `avx2` and `fma`; `dst` is exclusive and `a`, `b` are shared.
        unsafe { hadamard_slices_avx2_impl(&mut dst[..n], &a[..n], &b[..n]) };
        return;
    }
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

#[cfg_attr(all(target_feature = "avx2", target_feature = "fma"), inline)]
#[target_feature(enable = "avx2,fma")]
fn xpby_slices_avx2_impl(x: &[f64], beta: f64, y: &mut [f64]) {
    let n = x.len().min(y.len());
    let (x, y) = (&x[..n], &mut y[..n]);
    let lead = align32_peel(y);
    for i in 0..lead {
        y[i] = beta.mul_add(y[i], x[i]);
    }
    let bv = _mm256_set1_pd(beta);
    let (qx, tx) = x[lead..].as_chunks::<16>();
    let (qy, ty) = y[lead..].as_chunks_mut::<16>();
    for (kx, ky) in qx.iter().zip(qy.iter_mut()) {
        let (cx, _) = kx.as_chunks::<4>();
        let (cy, _) = ky.as_chunks_mut::<4>();
        let r0 = _mm256_fmadd_pd(bv, loadu_pd4(&cy[0]), loadu_pd4(&cx[0]));
        let r1 = _mm256_fmadd_pd(bv, loadu_pd4(&cy[1]), loadu_pd4(&cx[1]));
        let r2 = _mm256_fmadd_pd(bv, loadu_pd4(&cy[2]), loadu_pd4(&cx[2]));
        let r3 = _mm256_fmadd_pd(bv, loadu_pd4(&cy[3]), loadu_pd4(&cx[3]));
        storeu_pd4(&mut cy[0], r0);
        storeu_pd4(&mut cy[1], r1);
        storeu_pd4(&mut cy[2], r2);
        storeu_pd4(&mut cy[3], r3);
    }
    let (vx, rx) = tx.as_chunks::<4>();
    let (vy, ry) = ty.as_chunks_mut::<4>();
    for (sx, sy) in vx.iter().zip(vy.iter_mut()) {
        let r = _mm256_fmadd_pd(bv, loadu_pd4(sy), loadu_pd4(sx));
        storeu_pd4(sy, r);
    }
    for (&xi, yi) in rx.iter().zip(ry.iter_mut()) {
        *yi = beta.mul_add(*yi, xi);
    }
}

#[cfg_attr(all(target_feature = "avx2", target_feature = "fma"), inline)]
#[target_feature(enable = "avx2,fma")]
fn xpby_checked_avx2_impl(x: &[f64], beta: f64, y: &mut [f64]) -> bool {
    let n = x.len().min(y.len());
    let (x, y) = (&x[..n], &mut y[..n]);
    if n < 16 {
        const ADD_LIM: u64 = 2046_u64 << 52;
        const MUL_LIM: u64 = 1534_u64 << 52;
        for (&xi, &yi) in x.iter().zip(y.iter()) {
            if (xi.to_bits() & (u64::MAX >> 1)) >= ADD_LIM
                || (yi.to_bits() & (u64::MAX >> 1)) >= MUL_LIM
            {
                return false;
            }
        }
        let bv = _mm256_set1_pd(beta);
        let (vx, rx) = x.as_chunks::<4>();
        let (vy, ry) = y.as_chunks_mut::<4>();
        for (sx, sy) in vx.iter().zip(vy.iter_mut()) {
            storeu_pd4(sy, _mm256_fmadd_pd(bv, loadu_pd4(sy), loadu_pd4(sx)));
        }
        for (&xi, yi) in rx.iter().zip(ry.iter_mut()) {
            *yi = beta.mul_add(*yi, xi);
        }
        return true;
    }
    if !slices_exp_lt2_avx2_impl(x, 2046, y, 1534) {
        return false;
    }
    xpby_slices_avx2_impl(x, beta, y);
    true
}

/// Single-dispatch checked FMA `y = x + beta * y` (keeps hardware FMA across all non-empty
/// lengths while avoiding double dispatch and 16-wide setup on short slices).
#[inline]
pub(crate) fn try_xpby_checked_avx2(x: &[f64], beta: f64, y: &mut [f64]) -> Option<bool> {
    if x.is_empty() {
        return Some(true);
    }
    if !has_avx2_fma() {
        return None;
    }
    // SAFETY: `has_avx2_fma()` verified `avx2` and `fma`; `y` is exclusive and `x` is shared.
    Some(unsafe { xpby_checked_avx2_impl(x, beta, y) })
}

/// FMA (`0`-ULP `beta.mul_add(y[i], x[i])`) dispatched `y[i] = x[i] + beta * y[i]`.
#[inline]
pub(crate) fn xpby_slices_avx2(x: &[f64], beta: f64, y: &mut [f64]) {
    if x.is_empty() {
        return;
    }
    if has_avx2_fma() {
        // SAFETY: `has_avx2_fma()` verified `avx2` and `fma`; `y` is exclusive and `x` is shared.
        unsafe { xpby_slices_avx2_impl(x, beta, y) };
        return;
    }
    for (&xi, yi) in x.iter().zip(y.iter_mut()) {
        *yi = beta.mul_add(*yi, xi);
    }
}

#[cfg_attr(all(target_feature = "avx2", target_feature = "fma"), inline)]
#[target_feature(enable = "avx2,fma")]
fn widen_f32_slices_avx2_impl(src: &[f32], dst: &mut [f64]) {
    let n = src.len().min(dst.len());
    let (src, dst) = (&src[..n], &mut dst[..n]);
    let lead = align32_peel(dst);
    for i in 0..lead {
        dst[i] = f64::from(src[i]);
    }
    let (qs, ts) = src[lead..].as_chunks::<16>();
    let (qd, td) = dst[lead..].as_chunks_mut::<16>();
    for (ks, kd) in qs.iter().zip(qd.iter_mut()) {
        let (cs, _) = ks.as_chunks::<4>();
        let (cd, _) = kd.as_chunks_mut::<4>();
        let r0 = _mm256_cvtps_pd(loadu_ps4(&cs[0]));
        let r1 = _mm256_cvtps_pd(loadu_ps4(&cs[1]));
        let r2 = _mm256_cvtps_pd(loadu_ps4(&cs[2]));
        let r3 = _mm256_cvtps_pd(loadu_ps4(&cs[3]));
        storeu_pd4(&mut cd[0], r0);
        storeu_pd4(&mut cd[1], r1);
        storeu_pd4(&mut cd[2], r2);
        storeu_pd4(&mut cd[3], r3);
    }
    let (vs, rs) = ts.as_chunks::<4>();
    let (vd, rd) = td.as_chunks_mut::<4>();
    for (s, d) in vs.iter().zip(vd.iter_mut()) {
        storeu_pd4(d, _mm256_cvtps_pd(loadu_ps4(s)));
    }
    for (&sv, dv) in rs.iter().zip(rd.iter_mut()) {
        *dv = f64::from(sv);
    }
}

/// Exact IEEE-754 widening conversion `dst[i] = f64::from(src[i])` with short-slice inline SSE2
/// fast path and 32-byte store-aligned AVX2 bulk loop.
#[inline]
pub(crate) fn widen_f32_slices_avx2(src: &[f32], dst: &mut [f64]) {
    let n = src.len().min(dst.len());
    if n >= STREAM_STORE_AVX2_MIN && has_avx2_fma() {
        // SAFETY: `has_avx2_fma()` verified `avx2` and `fma`; `dst` is exclusive and `src` is shared.
        unsafe { widen_f32_slices_avx2_impl(&src[..n], &mut dst[..n]) };
        return;
    }
    let (cs, rs) = src[..n].as_chunks::<4>();
    let (cd, rd) = dst[..n].as_chunks_mut::<4>();
    for (s, d) in cs.iter().zip(cd.iter_mut()) {
        d[0] = f64::from(s[0]);
        d[1] = f64::from(s[1]);
        d[2] = f64::from(s[2]);
        d[3] = f64::from(s[3]);
    }
    for (&sv, dv) in rs.iter().zip(rd.iter_mut()) {
        *dv = f64::from(sv);
    }
}

/// Widening `f32 -> f64` inner product preserving exact 4-lane sequential accumulation order
/// `((s0 + s1) + (s2 + s3)) + rem` (`0`-ULP identical to `blas1::dot_f32_widened`).
#[cfg_attr(all(target_feature = "avx2", target_feature = "fma"), inline)]
#[target_feature(enable = "avx2,fma")]
fn dot_f32_avx2_fma(a: &[f32], b: &[f32]) -> f64 {
    let n = a.len().min(b.len());
    let (a, b) = (&a[..n], &b[..n]);
    let mut acc = _mm256_setzero_pd();
    let (hex_a, tail_a) = a.as_chunks::<16>();
    let (hex_b, tail_b) = b.as_chunks::<16>();
    for (ha, hb) in hex_a.iter().zip(hex_b.iter()) {
        let (ca, _) = ha.as_chunks::<4>();
        let (cb, _) = hb.as_chunks::<4>();
        let p0 = _mm256_mul_pd(
            _mm256_cvtps_pd(loadu_ps4(&ca[0])),
            _mm256_cvtps_pd(loadu_ps4(&cb[0])),
        );
        let p1 = _mm256_mul_pd(
            _mm256_cvtps_pd(loadu_ps4(&ca[1])),
            _mm256_cvtps_pd(loadu_ps4(&cb[1])),
        );
        let p2 = _mm256_mul_pd(
            _mm256_cvtps_pd(loadu_ps4(&ca[2])),
            _mm256_cvtps_pd(loadu_ps4(&cb[2])),
        );
        let p3 = _mm256_mul_pd(
            _mm256_cvtps_pd(loadu_ps4(&ca[3])),
            _mm256_cvtps_pd(loadu_ps4(&cb[3])),
        );
        acc = _mm256_add_pd(acc, p0);
        acc = _mm256_add_pd(acc, p1);
        acc = _mm256_add_pd(acc, p2);
        acc = _mm256_add_pd(acc, p3);
    }
    let (quad_a, rem_a) = tail_a.as_chunks::<4>();
    let (quad_b, rem_b) = tail_b.as_chunks::<4>();
    for (qa, qb) in quad_a.iter().zip(quad_b.iter()) {
        let p = _mm256_mul_pd(
            _mm256_cvtps_pd(loadu_ps4(qa)),
            _mm256_cvtps_pd(loadu_ps4(qb)),
        );
        acc = _mm256_add_pd(acc, p);
    }
    let total = hsum_pd(acc);
    let mut rem = 0.0_f64;
    for (&xv, &yv) in rem_a.iter().zip(rem_b.iter()) {
        rem += f64::from(xv) * f64::from(yv);
    }
    total + rem
}

#[inline]
pub(crate) fn try_dot_f32_avx2(a: &[f32], b: &[f32]) -> Option<f64> {
    if a.len().min(b.len()) < DOT_F32_AVX2_MIN || !has_avx2_fma() {
        return None;
    }
    // SAFETY: `has_avx2_fma()` verified `avx2` and `fma`; `a` and `b` are valid shared slices.
    Some(unsafe { dot_f32_avx2_fma(a, b) })
}

#[cold]
#[inline(never)]
fn find_first_non_finite_error(x: &[f64]) -> Result<Option<usize>> {
    for (i, &v) in x.iter().enumerate() {
        if !v.is_finite() {
            return Err(Error::NonFiniteInput {
                name: "x".to_owned(),
                index: i,
            });
        }
    }
    Err(Error::NonFiniteInput {
        name: "x".to_owned(),
        index: 0,
    })
}

/// Merge two `(magnitude, index)` 4-lane vectors preserving smallest-index tie breaking.
#[inline]
#[target_feature(enable = "avx2,fma")]
fn merge_argmax_pair(ma: __m256i, ia: __m256i, mb: __m256i, ib: __m256i) -> (__m256i, __m256i) {
    let gt = _mm256_cmpgt_epi64(mb, ma);
    let eq = _mm256_cmpeq_epi64(mb, ma);
    let earlier = _mm256_cmpgt_epi64(ia, ib);
    let pick_b = _mm256_or_si256(gt, _mm256_and_si256(eq, earlier));
    (
        _mm256_blendv_epi8(ma, mb, pick_b),
        _mm256_blendv_epi8(ia, ib, pick_b),
    )
}

/// Single-pass spill-free 16-wide integer-magnitude AVX2 `argmax_abs`:
/// masking the sign bit turns every IEEE-754 binary64 value into a non-negative 63-bit integer
/// strictly monotonic with `|x|` on all finite values while mapping every `±Inf` and `NaN` to
/// `>= INF_MAG_BITS_I64`. Sharing one `base` index vector across all four lanes keeps live
/// registers strictly within the 16-YMM register file (zero inner-loop stack spills).
#[cfg_attr(all(target_feature = "avx2", target_feature = "fma"), inline)]
#[target_feature(enable = "avx2,fma")]
fn argmax_abs_avx2_impl(x: &[f64]) -> Result<Option<usize>> {
    if x.is_empty() {
        return Ok(None);
    }
    let abs_mask = _mm256_set1_epi64x(i64::MAX);
    let mut best_mag = -1_i64;
    let mut best_idx = 0_usize;

    let (blocks16, rem16) = x.as_chunks::<16>();
    if !blocks16.is_empty() {
        let neg1 = _mm256_set1_epi64x(-1);
        let step16 = _mm256_set1_epi64x(16);
        let mut bm0 = neg1;
        let mut bm1 = neg1;
        let mut bm2 = neg1;
        let mut bm3 = neg1;
        let mut bi0 = _mm256_setzero_si256();
        let mut bi1 = _mm256_setzero_si256();
        let mut bi2 = _mm256_setzero_si256();
        let mut bi3 = _mm256_setzero_si256();
        let mut base = _mm256_setzero_si256();

        for blk in blocks16 {
            let (c, _) = blk.as_chunks::<4>();
            let m0 = _mm256_and_si256(_mm256_castpd_si256(loadu_pd4(&c[0])), abs_mask);
            let g0 = _mm256_cmpgt_epi64(m0, bm0);
            bm0 = _mm256_blendv_epi8(bm0, m0, g0);
            bi0 = _mm256_blendv_epi8(bi0, base, g0);

            let m1 = _mm256_and_si256(_mm256_castpd_si256(loadu_pd4(&c[1])), abs_mask);
            let g1 = _mm256_cmpgt_epi64(m1, bm1);
            bm1 = _mm256_blendv_epi8(bm1, m1, g1);
            bi1 = _mm256_blendv_epi8(bi1, base, g1);

            let m2 = _mm256_and_si256(_mm256_castpd_si256(loadu_pd4(&c[2])), abs_mask);
            let g2 = _mm256_cmpgt_epi64(m2, bm2);
            bm2 = _mm256_blendv_epi8(bm2, m2, g2);
            bi2 = _mm256_blendv_epi8(bi2, base, g2);

            let m3 = _mm256_and_si256(_mm256_castpd_si256(loadu_pd4(&c[3])), abs_mask);
            let g3 = _mm256_cmpgt_epi64(m3, bm3);
            bm3 = _mm256_blendv_epi8(bm3, m3, g3);
            bi3 = _mm256_blendv_epi8(bi3, base, g3);

            base = _mm256_add_epi64(base, step16);
        }

        bi0 = _mm256_add_epi64(bi0, _mm256_setr_epi64x(0, 1, 2, 3));
        bi1 = _mm256_add_epi64(bi1, _mm256_setr_epi64x(4, 5, 6, 7));
        bi2 = _mm256_add_epi64(bi2, _mm256_setr_epi64x(8, 9, 10, 11));
        bi3 = _mm256_add_epi64(bi3, _mm256_setr_epi64x(12, 13, 14, 15));

        let (m01, i01) = merge_argmax_pair(bm0, bi0, bm1, bi1);
        let (m23, i23) = merge_argmax_pair(bm2, bi2, bm3, bi3);
        let (mut m_all, mut i_all) = merge_argmax_pair(m01, i01, m23, i23);
        let mut offset = blocks16.len() * 16;

        let (blocks4, rem4) = rem16.as_chunks::<4>();
        if !blocks4.is_empty() {
            let mut bm = _mm256_set1_epi64x(-1);
            let base4 = offset as i64;
            let mut bi = _mm256_setr_epi64x(base4, base4 + 1, base4 + 2, base4 + 3);
            let mut idx = bi;
            let step4 = _mm256_set1_epi64x(4);
            for c in blocks4 {
                let m = _mm256_and_si256(_mm256_castpd_si256(loadu_pd4(c)), abs_mask);
                let g = _mm256_cmpgt_epi64(m, bm);
                bm = _mm256_blendv_epi8(bm, m, g);
                bi = _mm256_blendv_epi8(bi, idx, g);
                idx = _mm256_add_epi64(idx, step4);
            }
            (m_all, i_all) = merge_argmax_pair(m_all, i_all, bm, bi);
            offset += blocks4.len() * 4;
        }

        let mut mags = [0_i64; 4];
        let mut idxs = [0_i64; 4];
        storeu_i64x4(&mut mags, m_all);
        storeu_i64x4(&mut idxs, i_all);
        for (&m, &ix) in mags.iter().zip(idxs.iter()) {
            let uix = ix as usize;
            if m > best_mag || (m == best_mag && uix < best_idx) {
                best_mag = m;
                best_idx = uix;
            }
        }
        for (k, &v) in rem4.iter().enumerate() {
            let m = (v.to_bits() & (u64::MAX >> 1)) as i64;
            if m > best_mag {
                best_mag = m;
                best_idx = offset + k;
            }
        }
    } else {
        for (k, &v) in rem16.iter().enumerate() {
            let m = (v.to_bits() & (u64::MAX >> 1)) as i64;
            if m > best_mag {
                best_mag = m;
                best_idx = k;
            }
        }
    }

    if best_mag >= INF_MAG_BITS_I64 {
        return find_first_non_finite_error(x);
    }
    Ok(Some(best_idx))
}

#[inline]
pub(crate) fn try_argmax_abs_avx2(x: &[f64]) -> Option<Result<Option<usize>>> {
    if x.len() < ARGMAX_AVX2_MIN || !has_avx2_fma() {
        return None;
    }
    // SAFETY: `has_avx2_fma()` verified `avx2` and `fma`; `x` is a valid shared slice.
    Some(unsafe { argmax_abs_avx2_impl(x) })
}

/// Bit-preserving in-register `4 x 4` 32-bit transpose (`__m128i` integer shuffles preserve
/// all quiet and signaling `NaN` payload bits without floating-point canonicalization).
#[inline]
#[target_feature(enable = "avx2,fma")]
fn transpose4_u32(c: [__m128i; 4]) -> [__m128i; 4] {
    let t0 = _mm_unpacklo_epi32(c[0], c[1]);
    let t1 = _mm_unpackhi_epi32(c[0], c[1]);
    let t2 = _mm_unpacklo_epi32(c[2], c[3]);
    let t3 = _mm_unpackhi_epi32(c[2], c[3]);
    [
        _mm_unpacklo_epi64(t0, t2),
        _mm_unpackhi_epi64(t0, t2),
        _mm_unpacklo_epi64(t1, t3),
        _mm_unpackhi_epi64(t1, t3),
    ]
}

#[inline]
#[target_feature(enable = "avx2,fma")]
fn transpose_4rows_f64(
    src_strip: &[f64],
    ld: usize,
    r: usize,
    ncols: usize,
    rows: [&mut [f64]; 4],
) {
    let d = rows.map(|row| row.as_chunks_mut::<4>());
    let body = ncols / 4 * 4;
    for c in (0..body).step_by(4) {
        let base = r + c * ld;
        let c0 = loadu_pd4(&src_strip[base..base + 4].as_chunks::<4>().0[0]);
        let c1 = loadu_pd4(&src_strip[base + ld..base + ld + 4].as_chunks::<4>().0[0]);
        let c2 = loadu_pd4(
            &src_strip[base + 2 * ld..base + 2 * ld + 4]
                .as_chunks::<4>()
                .0[0],
        );
        let c3 = loadu_pd4(
            &src_strip[base + 3 * ld..base + 3 * ld + 4]
                .as_chunks::<4>()
                .0[0],
        );
        let tr = transpose4([c0, c1, c2, c3]);
        let blk = c / 4;
        storeu_pd4(&mut d[0].0[blk], tr[0]);
        storeu_pd4(&mut d[1].0[blk], tr[1]);
        storeu_pd4(&mut d[2].0[blk], tr[2]);
        storeu_pd4(&mut d[3].0[blk], tr[3]);
    }
    for (t, c) in (body..ncols).enumerate() {
        let base = r + c * ld;
        for j in 0..4 {
            d[j].1[t] = src_strip[base + j];
        }
    }
}

#[inline]
#[target_feature(enable = "avx2,fma")]
fn transpose_4rows_f32(
    src_strip: &[f32],
    ld: usize,
    r: usize,
    ncols: usize,
    rows: [&mut [f32]; 4],
) {
    let d = rows.map(|row| row.as_chunks_mut::<4>());
    let body = ncols / 4 * 4;
    for c in (0..body).step_by(4) {
        let base = r + c * ld;
        let c0 = loadu_f32x4_bits(&src_strip[base..base + 4].as_chunks::<4>().0[0]);
        let c1 = loadu_f32x4_bits(&src_strip[base + ld..base + ld + 4].as_chunks::<4>().0[0]);
        let c2 = loadu_f32x4_bits(
            &src_strip[base + 2 * ld..base + 2 * ld + 4]
                .as_chunks::<4>()
                .0[0],
        );
        let c3 = loadu_f32x4_bits(
            &src_strip[base + 3 * ld..base + 3 * ld + 4]
                .as_chunks::<4>()
                .0[0],
        );
        let tr = transpose4_u32([c0, c1, c2, c3]);
        let blk = c / 4;
        storeu_f32x4_bits(&mut d[0].0[blk], tr[0]);
        storeu_f32x4_bits(&mut d[1].0[blk], tr[1]);
        storeu_f32x4_bits(&mut d[2].0[blk], tr[2]);
        storeu_f32x4_bits(&mut d[3].0[blk], tr[3]);
    }
    for (t, c) in (body..ncols).enumerate() {
        let base = r + c * ld;
        for j in 0..4 {
            d[j].1[t] = src_strip[base + j];
        }
    }
}

#[inline]
#[target_feature(enable = "avx2,fma")]
fn transpose_4rows_f32_to_f64(
    src_strip: &[f32],
    ld: usize,
    r: usize,
    ncols: usize,
    rows: [&mut [f64]; 4],
) {
    let d = rows.map(|row| row.as_chunks_mut::<4>());
    let body = ncols / 4 * 4;
    for c in (0..body).step_by(4) {
        let base = r + c * ld;
        let c0 = loadu_f32x4_bits(&src_strip[base..base + 4].as_chunks::<4>().0[0]);
        let c1 = loadu_f32x4_bits(&src_strip[base + ld..base + ld + 4].as_chunks::<4>().0[0]);
        let c2 = loadu_f32x4_bits(
            &src_strip[base + 2 * ld..base + 2 * ld + 4]
                .as_chunks::<4>()
                .0[0],
        );
        let c3 = loadu_f32x4_bits(
            &src_strip[base + 3 * ld..base + 3 * ld + 4]
                .as_chunks::<4>()
                .0[0],
        );
        let tr = transpose4_u32([c0, c1, c2, c3]);
        let blk = c / 4;
        storeu_pd4(&mut d[0].0[blk], _mm256_cvtps_pd(_mm_castsi128_ps(tr[0])));
        storeu_pd4(&mut d[1].0[blk], _mm256_cvtps_pd(_mm_castsi128_ps(tr[1])));
        storeu_pd4(&mut d[2].0[blk], _mm256_cvtps_pd(_mm_castsi128_ps(tr[2])));
        storeu_pd4(&mut d[3].0[blk], _mm256_cvtps_pd(_mm_castsi128_ps(tr[3])));
    }
    for (t, c) in (body..ncols).enumerate() {
        let base = r + c * ld;
        for j in 0..4 {
            d[j].1[t] = f64::from(src_strip[base + j]);
        }
    }
}

#[inline]
fn cast_shared_slice<T: 'static, Dst: 'static>(s: &[T]) -> Option<&[Dst]> {
    if TypeId::of::<T>() != TypeId::of::<Dst>() {
        return None;
    }
    let ptr = s.as_ptr().cast::<Dst>();
    let len = s.len();
    // SAFETY: `TypeId::of::<T>() == TypeId::of::<Dst>()` certifies `T` and `Dst` are the exact
    // same concrete `'static` type with identical size, alignment, and validity invariants, and
    // `ptr` preserves `s`'s shared provenance over `len` elements for lifetime `'_`.
    Some(unsafe { std::slice::from_raw_parts(ptr, len) })
}

#[inline]
fn cast_mut_slice<U: 'static, Dst: 'static>(s: &mut [U]) -> Option<&mut [Dst]> {
    if TypeId::of::<U>() != TypeId::of::<Dst>() {
        return None;
    }
    let ptr = s.as_mut_ptr().cast::<Dst>();
    let len = s.len();
    // SAFETY: `TypeId::of::<U>() == TypeId::of::<Dst>()` certifies `U` and `Dst` are the exact
    // same concrete `'static` type with identical size, alignment, and validity invariants, and
    // `ptr` preserves `s`'s exclusive mutable provenance over `len` elements for lifetime `'_`.
    Some(unsafe { std::slice::from_raw_parts_mut(ptr, len) })
}

#[cfg_attr(all(target_feature = "avx2", target_feature = "fma"), inline)]
#[target_feature(enable = "avx2,fma")]
fn transpose_col_to_row_avx2_impl<T: Float, U: Float>(
    src_data: &[T],
    ld: usize,
    nrows: usize,
    ncols: usize,
    dst: &mut MatMut<'_, U>,
    convert: impl Fn(T) -> U + Copy,
) -> Result<()> {
    let end = nrows / 4 * 4;
    for start in (0..ncols).step_by(128) {
        let blk_cols = (ncols - start).min(128);
        let src_strip = &src_data[start * ld..];
        for r in (0..end).step_by(4) {
            let Some(rows) = dst.row_slices_4_mut(r, start, blk_cols) else {
                return Err(Error::InvalidInput {
                    detail: "invalid tile row span".into(),
                });
            };
            let [r0, r1, r2, r3] = rows;
            if let Some(sf64) = cast_shared_slice::<T, f64>(src_strip)
                && let (Some(d0), Some(d1), Some(d2), Some(d3)) = (
                    cast_mut_slice::<U, f64>(r0),
                    cast_mut_slice::<U, f64>(r1),
                    cast_mut_slice::<U, f64>(r2),
                    cast_mut_slice::<U, f64>(r3),
                )
            {
                transpose_4rows_f64(sf64, ld, r, blk_cols, [d0, d1, d2, d3]);
            } else if let Some(sf32) = cast_shared_slice::<T, f32>(src_strip) {
                if let (Some(d0), Some(d1), Some(d2), Some(d3)) = (
                    cast_mut_slice::<U, f32>(r0),
                    cast_mut_slice::<U, f32>(r1),
                    cast_mut_slice::<U, f32>(r2),
                    cast_mut_slice::<U, f32>(r3),
                ) {
                    transpose_4rows_f32(sf32, ld, r, blk_cols, [d0, d1, d2, d3]);
                } else if let (Some(d0), Some(d1), Some(d2), Some(d3)) = (
                    cast_mut_slice::<U, f64>(r0),
                    cast_mut_slice::<U, f64>(r1),
                    cast_mut_slice::<U, f64>(r2),
                    cast_mut_slice::<U, f64>(r3),
                ) {
                    transpose_4rows_f32_to_f64(sf32, ld, r, blk_cols, [d0, d1, d2, d3]);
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
}

/// Dispatched AVX2 L1d-blocked `4 x 4` column-to-row tile transpose for `(f64 -> f64)`,
/// `(f32 -> f32)`, and widening `(f32 -> f64)`.
#[inline]
pub(crate) fn try_transpose_col_to_row_avx2<T: Float, U: Float>(
    src_data: &[T],
    ld: usize,
    nrows: usize,
    ncols: usize,
    dst: &mut MatMut<'_, U>,
    convert: impl Fn(T) -> U + Copy,
) -> Option<Result<()>> {
    if nrows < 4 || ncols < 4 {
        return None;
    }
    let supported = (TypeId::of::<T>() == TypeId::of::<f64>()
        && TypeId::of::<U>() == TypeId::of::<f64>())
        || (TypeId::of::<T>() == TypeId::of::<f32>()
            && (TypeId::of::<U>() == TypeId::of::<f32>()
                || TypeId::of::<U>() == TypeId::of::<f64>()));
    if !supported || !has_avx2_fma() {
        return None;
    }
    // SAFETY: `has_avx2_fma()` verified `avx2` and `fma`; `src_data` and `dst` are validated
    // strided views whose fixed-size 4-element chunks are bounds-checked via `as_chunks[_mut]`.
    Some(unsafe { transpose_col_to_row_avx2_impl(src_data, ld, nrows, ncols, dst, convert) })
}

#[cfg(test)]
mod tests {
    use linearspan_core::{Error, MatMut};

    use super::{
        ARGMAX_AVX2_MIN, DOT_F32_AVX2_MIN, VEC_AVX2_MIN, add_slices_dispatch, dot_f32_avx2_fma,
        fused_binary_alloc_avx2_impl, hadamard_slices_avx2, scale_slices_avx2,
        slice_exp_lt_avx2_impl, slices_exp_lt2_avx2_impl, sub_slices_dispatch, try_argmax_abs_avx2,
        try_checked_binary_in_place_avx2, try_checked_binary_slices_avx2, try_dot_f32_avx2,
        try_fused_binary_alloc_avx2, try_hadamard_checked_avx2, try_scale_checked_avx2,
        try_slice_exp_lt_avx2, try_slices_exp_lt2_avx2, try_transpose_col_to_row_avx2,
        try_xpby_checked_avx2, widen_f32_slices_avx2, xpby_slices_avx2,
    };
    use crate::simd::x86_avx2::has_avx2_fma;

    #[test]
    fn avx2_vec_kernels_match_scalar_zero_ulp_and_preserve_ties_and_nan_payloads() {
        if !has_avx2_fma() {
            return;
        }
        let max_n = if cfg!(miri) { 65 } else { 73 };
        let raw_a: Vec<f64> = (0..max_n + 4).map(|i| (i as f64) * 0.375 - 2.25).collect();
        let raw_b: Vec<f64> = (0..max_n + 4).map(|i| 1.5 - (i as f64) * 0.125).collect();
        let raw_af32: Vec<f32> = (0..max_n + 4).map(|i| (i as f32) * 0.25 - 1.5).collect();
        let raw_bf32: Vec<f32> = (0..max_n + 4).map(|i| 0.75 + (i as f32) * 0.125).collect();

        for off in [0_usize, 1, 2, 3] {
            for n in [0_usize, 1, 3, 4, 7, 15, 16, 17, 31, 32, 33, 63, 64, 65] {
                let a = &raw_a[off..off + n];
                let b = &raw_b[off..off + n];
                let mut dst_buf = vec![f64::NAN; n + 4];
                let dst = &mut dst_buf[off..off + n];

                scale_slices_avx2(dst, -1.75, a);
                for i in 0..n {
                    assert_eq!(dst[i].to_bits(), (-1.75 * a[i]).to_bits());
                }

                hadamard_slices_avx2(dst, a, b);
                for i in 0..n {
                    assert_eq!(dst[i].to_bits(), (a[i] * b[i]).to_bits());
                }

                add_slices_dispatch(dst, a, b);
                for i in 0..n {
                    assert_eq!(dst[i].to_bits(), (a[i] + b[i]).to_bits());
                }

                sub_slices_dispatch(dst, a, b);
                for i in 0..n {
                    assert_eq!(dst[i].to_bits(), (a[i] - b[i]).to_bits());
                }

                let mut y = b.to_vec();
                xpby_slices_avx2(a, -0.625, &mut y);
                for i in 0..n {
                    assert_eq!(y[i].to_bits(), (-0.625_f64).mul_add(b[i], a[i]).to_bits());
                }

                let mut y2 = b.to_vec();
                assert_eq!(try_xpby_checked_avx2(a, -0.625, &mut y2), Some(true));
                assert_eq!(y2, y);

                if n >= VEC_AVX2_MIN {
                    dst.fill(f64::NAN);
                    assert_eq!(
                        try_checked_binary_slices_avx2::<false>(dst, a, b),
                        Some(true)
                    );
                    assert_eq!(try_scale_checked_avx2(dst, -1.75, a), Some(true));
                    assert_eq!(try_hadamard_checked_avx2(dst, a, b), Some(true));
                    let mut ip = a.to_vec();
                    assert_eq!(
                        try_checked_binary_in_place_avx2::<true>(&mut ip, b),
                        Some(true)
                    );
                    for i in 0..n {
                        assert_eq!(ip[i].to_bits(), (a[i] - b[i]).to_bits());
                    }
                } else {
                    assert_eq!(try_checked_binary_slices_avx2::<false>(dst, a, b), None);
                    assert_eq!(try_scale_checked_avx2(dst, -1.75, a), None);
                    assert_eq!(try_hadamard_checked_avx2(dst, a, b), None);
                }

                let af32 = &raw_af32[off..off + n];
                let bf32 = &raw_bf32[off..off + n];
                widen_f32_slices_avx2(af32, dst);
                for i in 0..n {
                    assert_eq!(dst[i].to_bits(), f64::from(af32[i]).to_bits());
                }

                // SAFETY: `has_avx2_fma()` verified above; exercises all tail lengths directly.
                let got_dot = unsafe { dot_f32_avx2_fma(af32, bf32) };
                let mut s = [0.0_f64; 5];
                for i in 0..n {
                    let lane = if i < n / 4 * 4 { i % 4 } else { 4 };
                    s[lane] += f64::from(af32[i]) * f64::from(bf32[i]);
                }
                let want_dot = ((s[0] + s[1]) + (s[2] + s[3])) + s[4];
                assert_eq!(got_dot.to_bits(), want_dot.to_bits());
                if n >= DOT_F32_AVX2_MIN {
                    assert_eq!(
                        try_dot_f32_avx2(af32, bf32).unwrap().to_bits(),
                        want_dot.to_bits()
                    );
                } else {
                    assert_eq!(try_dot_f32_avx2(af32, bf32), None);
                }
            }
        }

        // Register-only exponent-ceiling scans across all tails and exact boundaries.
        let half_max = 0.5 * f64::MAX;
        for len in [1_usize, 3, 4, 15, 16, 17, 31, 32, 33, 47, 65] {
            let mut a = vec![half_max; len];
            let mut b = vec![-0.0; len];
            if len < VEC_AVX2_MIN {
                assert_eq!(try_slice_exp_lt_avx2(&a, 2046), None);
                assert_eq!(try_slices_exp_lt2_avx2(&a, 2046, &b, 2046), None);
            } else {
                assert_eq!(try_slice_exp_lt_avx2(&a, 2046), Some(true));
                assert_eq!(try_slice_exp_lt_avx2(&a, 2045), Some(false));
                assert_eq!(try_slices_exp_lt2_avx2(&a, 2046, &b, 2046), Some(true));
            }
            // SAFETY: `has_avx2_fma()` verified above.
            assert!(unsafe { slice_exp_lt_avx2_impl(&a, 2046) });
            // SAFETY: `has_avx2_fma()` verified above.
            assert!(!unsafe { slice_exp_lt_avx2_impl(&a, 2045) });
            // SAFETY: `has_avx2_fma()` verified above.
            assert!(unsafe { slices_exp_lt2_avx2_impl(&a, 2046, &b, 2046) });

            a[0] = f64::MAX;
            // SAFETY: `has_avx2_fma()` verified above.
            assert!(!unsafe { slice_exp_lt_avx2_impl(&a, 2046) });
            // SAFETY: `has_avx2_fma()` verified above.
            assert!(unsafe { slice_exp_lt_avx2_impl(&a, 2047) });
            a[0] = f64::NAN;
            // SAFETY: `has_avx2_fma()` verified above.
            assert!(!unsafe { slice_exp_lt_avx2_impl(&a, 2047) });
            a[0] = half_max;
            b[len - 1] = f64::INFINITY;
            // SAFETY: `has_avx2_fma()` verified above.
            assert!(!unsafe { slices_exp_lt2_avx2_impl(&a, 2046, &b, 2046) });

            b[len - 1] = -half_max;
            let mut dst = vec![0.0; len];
            // SAFETY: `has_avx2_fma()` verified above.
            assert!(unsafe { fused_binary_alloc_avx2_impl::<false>(&mut dst, &a, &b) });
            // SAFETY: `has_avx2_fma()` verified above.
            assert!(unsafe { fused_binary_alloc_avx2_impl::<true>(&mut dst, &a, &b) });
            b[len - 1] = -f64::MAX;
            // SAFETY: `has_avx2_fma()` verified above.
            assert!(unsafe { fused_binary_alloc_avx2_impl::<false>(&mut dst, &a, &b) });
            // SAFETY: `has_avx2_fma()` verified above.
            assert!(!unsafe { fused_binary_alloc_avx2_impl::<true>(&mut dst, &a, &b) });
            if len >= VEC_AVX2_MIN {
                assert_eq!(
                    try_fused_binary_alloc_avx2(&mut dst, &a, &b, false),
                    Some(true)
                );
                assert_eq!(
                    try_fused_binary_alloc_avx2(&mut dst, &a, &b, true),
                    Some(false)
                );
            } else {
                assert_eq!(try_fused_binary_alloc_avx2(&mut dst, &a, &b, false), None);
            }
        }

        // argmax_abs tie breaking across 16-lane vector boundaries and Inf-before-NaN index order.
        let mut tied = vec![1.0_f64; 39];
        tied[5] = -9.5;
        tied[21] = 9.5;
        tied[34] = -9.5;
        tied[38] = 9.5;
        assert_eq!(try_argmax_abs_avx2(&tied).unwrap().unwrap(), Some(5));
        assert_eq!(try_argmax_abs_avx2(&tied[..ARGMAX_AVX2_MIN - 1]), None);

        let mut inf_then_nan = vec![1.0_f64; 35];
        inf_then_nan[3] = f64::NEG_INFINITY;
        inf_then_nan[22] = f64::NAN;
        assert!(matches!(
            try_argmax_abs_avx2(&inf_then_nan).unwrap(),
            Err(Error::NonFiniteInput { ref name, index: 3 }) if name == "x"
        ));

        // 4x4 f32 tile transpose preserves custom signaling/quiet NaN payloads and padding sentinels.
        let (m, n, ld, rs) = (5_usize, 7_usize, 8_usize, 10_usize);
        let snan = f32::from_bits(0x7f80_0123);
        let mut src = vec![f32::from_bits(0x7fc0_beef); ld * n];
        for c in 0..n {
            for r in 0..m {
                src[r + c * ld] = if (r, c) == (2, 3) {
                    snan
                } else {
                    (r * 10 + c) as f32
                };
            }
        }
        let guard = f32::from_bits(0x7fc0_7777);
        let mut out = vec![guard; (m - 1) * rs + n];
        {
            let mut dst = MatMut::from_strided_slice_mut(&mut out, m, n, rs, 1).unwrap();
            try_transpose_col_to_row_avx2(&src, ld, m, n, &mut dst, |v| v)
                .unwrap()
                .unwrap();
        }
        assert_eq!(out[2 * rs + 3].to_bits(), snan.to_bits());
        assert_eq!(out[n].to_bits(), guard.to_bits());
    }
}
