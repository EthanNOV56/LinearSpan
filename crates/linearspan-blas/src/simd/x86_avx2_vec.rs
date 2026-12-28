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
    __m128, __m128i, __m256d, __m256i, _mm_add_epi32, _mm_add_sd, _mm_castsi128_ps,
    _mm_cmpeq_epi32, _mm_cvtsd_f64, _mm_loadu_ps, _mm_loadu_si128, _mm_max_epu32, _mm_min_epu32,
    _mm_movemask_ps, _mm_set1_epi32, _mm_setzero_si128, _mm_storeu_si128, _mm_unpackhi_epi32,
    _mm_unpackhi_epi64, _mm_unpacklo_epi32, _mm_unpacklo_epi64, _mm256_add_epi32, _mm256_add_epi64,
    _mm256_add_pd, _mm256_and_pd, _mm256_and_si256, _mm256_blendv_epi8, _mm256_castpd_si256,
    _mm256_castpd256_pd128, _mm256_castsi256_pd, _mm256_castsi256_ps, _mm256_cmpeq_epi32,
    _mm256_cmpeq_epi64, _mm256_cmpgt_epi64, _mm256_cvtps_pd, _mm256_extractf128_pd,
    _mm256_fmadd_pd, _mm256_hadd_pd, _mm256_loadu_si256, _mm256_max_epu32, _mm256_min_epu32,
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

#[inline]
fn binary_slices_dispatch<const SUB: bool>(dst: &mut [f64], a: &[f64], b: &[f64]) {
    let n = dst.len().min(a.len()).min(b.len());
    if n >= VEC_AVX2_MIN && has_avx2_fma() {
        // SAFETY: `has_avx2_fma()` verified `avx2` and `fma`; `dst` is exclusive and `a`, `b` are shared.
        unsafe { binary_slices_avx2_impl::<SUB>(&mut dst[..n], &a[..n], &b[..n]) };
        return;
    }
    let ((cd, rd), (ca, ra), (cb, rb)) = (
        dst[..n].as_chunks_mut::<4>(),
        a[..n].as_chunks::<4>(),
        b[..n].as_chunks::<4>(),
    );
    for ((d, x), y) in cd.iter_mut().zip(ca).zip(cb) {
        for k in 0..4 {
            d[k] = if SUB { x[k] - y[k] } else { x[k] + y[k] };
        }
    }
    for ((d, &x), &y) in rd.iter_mut().zip(ra).zip(rb) {
        *d = if SUB { x - y } else { x + y };
    }
}

/// Pure IEEE-754 (`0`-ULP, zero FMA contraction) dispatched slice addition `dst = a + b`.
#[inline]
pub(crate) fn add_slices_dispatch(dst: &mut [f64], a: &[f64], b: &[f64]) {
    binary_slices_dispatch::<false>(dst, a, b);
}

/// Pure IEEE-754 (`0`-ULP, zero FMA contraction) dispatched slice subtraction `dst = a - b`.
#[inline]
pub(crate) fn sub_slices_dispatch(dst: &mut [f64], a: &[f64], b: &[f64]) {
    binary_slices_dispatch::<true>(dst, a, b);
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
        let ((cd, _), (ca, _), (cb, _)) = (
            kd.as_chunks_mut::<4>(),
            ka.as_chunks::<4>(),
            kb.as_chunks::<4>(),
        );
        for k in 0..4 {
            let (va, vb) = (loadu_pd4(&ca[k]), loadu_pd4(&cb[k]));
            let r = if SUB {
                _mm256_sub_pd(va, vb)
            } else {
                _mm256_add_pd(va, vb)
            };
            if k & 1 == 0 {
                m0 = accum_max_hi_epu32(m0, r);
            } else {
                m1 = accum_max_hi_epu32(m1, r);
            }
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
        for (d, s) in kd
            .as_chunks_mut::<4>()
            .0
            .iter_mut()
            .zip(kx.as_chunks::<4>().0)
        {
            storeu_pd4(d, _mm256_mul_pd(av, loadu_pd4(s)));
        }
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
        for ((d, sa), sb) in kd
            .as_chunks_mut::<4>()
            .0
            .iter_mut()
            .zip(ka.as_chunks::<4>().0)
            .zip(kb.as_chunks::<4>().0)
        {
            storeu_pd4(d, _mm256_mul_pd(loadu_pd4(sa), loadu_pd4(sb)));
        }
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
        for (sx, sy) in kx.as_chunks::<4>().0.iter().zip(ky.as_chunks_mut::<4>().0) {
            storeu_pd4(sy, _mm256_fmadd_pd(bv, loadu_pd4(sy), loadu_pd4(sx)));
        }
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
        for (s, d) in ks.as_chunks::<4>().0.iter().zip(kd.as_chunks_mut::<4>().0) {
            storeu_pd4(d, _mm256_cvtps_pd(loadu_ps4(s)));
        }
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
    let ((hex_a, tail_a), (hex_b, tail_b)) = (a.as_chunks::<16>(), b.as_chunks::<16>());
    for (ha, hb) in hex_a.iter().zip(hex_b.iter()) {
        for (qa, qb) in ha.as_chunks::<4>().0.iter().zip(hb.as_chunks::<4>().0) {
            let p = _mm256_mul_pd(
                _mm256_cvtps_pd(loadu_ps4(qa)),
                _mm256_cvtps_pd(loadu_ps4(qb)),
            );
            acc = _mm256_add_pd(acc, p);
        }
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
        let step16 = _mm256_set1_epi64x(16);
        let mut bm = [_mm256_set1_epi64x(-1); 4];
        let mut bi = [_mm256_setzero_si256(); 4];
        let mut base = _mm256_setzero_si256();

        for blk in blocks16 {
            for (k, chunk) in blk.as_chunks::<4>().0.iter().enumerate() {
                let m = _mm256_and_si256(_mm256_castpd_si256(loadu_pd4(chunk)), abs_mask);
                let g = _mm256_cmpgt_epi64(m, bm[k]);
                bm[k] = _mm256_blendv_epi8(bm[k], m, g);
                bi[k] = _mm256_blendv_epi8(bi[k], base, g);
            }
            base = _mm256_add_epi64(base, step16);
        }

        bi[0] = _mm256_add_epi64(bi[0], _mm256_setr_epi64x(0, 1, 2, 3));
        bi[1] = _mm256_add_epi64(bi[1], _mm256_setr_epi64x(4, 5, 6, 7));
        bi[2] = _mm256_add_epi64(bi[2], _mm256_setr_epi64x(8, 9, 10, 11));
        bi[3] = _mm256_add_epi64(bi[3], _mm256_setr_epi64x(12, 13, 14, 15));

        let (m01, i01) = merge_argmax_pair(bm[0], bi[0], bm[1], bi[1]);
        let (m23, i23) = merge_argmax_pair(bm[2], bi[2], bm[3], bi[3]);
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
fn xpose_4x4_f64(c: [&[f64; 4]; 4], d: [&mut [f64; 4]; 4]) {
    let tr = transpose4([
        loadu_pd4(c[0]),
        loadu_pd4(c[1]),
        loadu_pd4(c[2]),
        loadu_pd4(c[3]),
    ]);
    storeu_pd4(d[0], tr[0]);
    storeu_pd4(d[1], tr[1]);
    storeu_pd4(d[2], tr[2]);
    storeu_pd4(d[3], tr[3]);
}

#[inline]
#[target_feature(enable = "avx2,fma")]
fn xpose_4x4_f32(c: [&[f32; 4]; 4], d: [&mut [f32; 4]; 4]) {
    let tr = transpose4_u32([
        loadu_f32x4_bits(c[0]),
        loadu_f32x4_bits(c[1]),
        loadu_f32x4_bits(c[2]),
        loadu_f32x4_bits(c[3]),
    ]);
    storeu_f32x4_bits(d[0], tr[0]);
    storeu_f32x4_bits(d[1], tr[1]);
    storeu_f32x4_bits(d[2], tr[2]);
    storeu_f32x4_bits(d[3], tr[3]);
}

/// Fused AVX2 `4 x 4` `f32 -> f64` widening transpose: loads `f32` columns via `_mm_loadu_ps`,
/// widens in-register via `_mm256_cvtps_pd`, transposes via `unpacklo/hi` + `permute2f128`,
/// and stores contiguous `f64` rows with zero intermediate buffer.
#[inline]
#[target_feature(enable = "avx2,fma")]
fn xpose_4x4_f32_f64(c: [&[f32; 4]; 4], d: [&mut [f64; 4]; 4]) {
    let tr = transpose4([
        _mm256_cvtps_pd(loadu_ps4(c[0])),
        _mm256_cvtps_pd(loadu_ps4(c[1])),
        _mm256_cvtps_pd(loadu_ps4(c[2])),
        _mm256_cvtps_pd(loadu_ps4(c[3])),
    ]);
    storeu_pd4(d[0], tr[0]);
    storeu_pd4(d[1], tr[1]);
    storeu_pd4(d[2], tr[2]);
    storeu_pd4(d[3], tr[3]);
}

super::impl_xpose_strip!(
    transpose_strip_f64,
    "avx2,fma",
    f64,
    f64,
    xpose_4x4_f64,
    core::convert::identity
);
super::impl_xpose_strip!(
    transpose_strip_f32,
    "avx2,fma",
    f32,
    f32,
    xpose_4x4_f32,
    core::convert::identity
);
super::impl_xpose_strip!(
    transpose_strip_f32_f64,
    "avx2,fma",
    f32,
    f64,
    xpose_4x4_f32_f64,
    f64::from
);

#[inline]
pub(super) fn cast_shared_slice<T: 'static, Dst: 'static>(s: &[T]) -> Option<&[Dst]> {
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
pub(super) fn cast_rows_mut<const H: usize, U: 'static, Dst: 'static>(
    rows: [&mut [U]; H],
) -> Option<[&mut [Dst]; H]> {
    if TypeId::of::<U>() != TypeId::of::<Dst>() {
        return None;
    }
    Some(rows.map(|s| {
        let ptr = s.as_mut_ptr().cast::<Dst>();
        let len = s.len();
        // SAFETY: `TypeId::of::<U>() == TypeId::of::<Dst>()` checked above certifies `U` and
        // `Dst` are identical concrete `'static` types with matching layout, and `ptr`
        // preserves `s`'s exclusive mutable provenance over `len` elements for lifetime `'_`.
        unsafe { std::slice::from_raw_parts_mut(ptr, len) }
    }))
}

#[inline]
#[target_feature(enable = "avx2,fma")]
pub(super) fn dispatch_strip_avx2<const H: usize, T: Float, U: Float>(
    kind: u8,
    src_base: &[T],
    ld: usize,
    ncols: usize,
    rows: [&mut [U]; H],
) {
    match kind {
        0 => {
            if let (Some(s), Some(d)) = (
                cast_shared_slice::<T, f64>(src_base),
                cast_rows_mut::<H, U, f64>(rows),
            ) {
                transpose_strip_f64::<H>(s, ld, ncols, d);
            }
        }
        1 => {
            if let (Some(s), Some(d)) = (
                cast_shared_slice::<T, f32>(src_base),
                cast_rows_mut::<H, U, f32>(rows),
            ) {
                transpose_strip_f32::<H>(s, ld, ncols, d);
            }
        }
        _ => {
            if let (Some(s), Some(d)) = (
                cast_shared_slice::<T, f32>(src_base),
                cast_rows_mut::<H, U, f64>(rows),
            ) {
                transpose_strip_f32_f64::<H>(s, ld, ncols, d);
            }
        }
    }
}

#[cfg_attr(all(target_feature = "avx2", target_feature = "fma"), inline)]
#[target_feature(enable = "avx2,fma")]
fn transpose_col_to_row_avx2_impl<T: Float, U: Float>(
    kind: u8,
    src_data: &[T],
    ld: usize,
    (nrows, ncols): (usize, usize),
    dst: &mut MatMut<'_, U>,
    convert: impl Fn(T) -> U + Copy,
) -> Result<()> {
    super::run_tile_strips!(
        src_data,
        ld,
        nrows,
        ncols,
        dst,
        U,
        dispatch_strip_avx2,
        kind
    );
    let rem = nrows & 3;
    if rem > 0 {
        super::copy_rem_rows(src_data, ld, (nrows - rem, rem), ncols, dst, convert)?;
    }
    Ok(())
}

/// Dispatched AVX2 L1d-blocked `4 x 4` column-to-row tile transpose for `(f64 -> f64)`,
/// `(f32 -> f32)`, and fused widening `(f32 -> f64)`.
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
    let kind = super::tile_transpose_kind::<T, U>()?;
    if !has_avx2_fma() {
        return None;
    }
    // SAFETY: `has_avx2_fma()` verified `avx2` and `fma`; `src_data` and `dst` are validated
    // strided views whose fixed-size 4-element chunks are bounds-checked via `as_chunks[_mut]`.
    Some(unsafe {
        transpose_col_to_row_avx2_impl(kind, src_data, ld, (nrows, ncols), dst, convert)
    })
}

#[inline]
#[target_feature(enable = "avx2,fma")]
fn finish_4ymm_16<T>(s: [__m256d; 4], tail: &[T], mut step: impl FnMut(&mut f64, &T)) -> f64 {
    if tail.is_empty() {
        return hsum_pd(_mm256_add_pd(
            _mm256_add_pd(s[0], s[1]),
            _mm256_add_pd(s[2], s[3]),
        ));
    }
    let mut v = [0.0_f64; 16];
    for (dst, &reg) in v.as_chunks_mut::<4>().0.iter_mut().zip(&s) {
        storeu_pd4(dst, reg);
    }
    for (slot, item) in v.iter_mut().zip(tail) {
        step(slot, item);
    }
    let l0 = (v[0] + v[4]) + (v[8] + v[12]);
    let l1 = (v[1] + v[5]) + (v[9] + v[13]);
    let l2 = (v[2] + v[6]) + (v[10] + v[14]);
    let l3 = (v[3] + v[7]) + (v[11] + v[15]);
    (l0 + l1) + (l2 + l3)
}

#[inline]
#[target_feature(enable = "avx2,fma")]
fn dot_block_16_avx2_impl(a: &[f64], b: &[f64]) -> (f64, f64) {
    let (mut s, mut m) = ([_mm256_setzero_pd(); 4], [_mm256_setzero_pd(); 4]);
    let abs = _mm256_castsi256_pd(_mm256_set1_epi64x(i64::MAX));
    let ((ba, ta), (bb, tb)) = (a.as_chunks::<16>(), b.as_chunks::<16>());
    for (xa, xb) in ba.iter().zip(bb) {
        let (ca, cb) = (xa.as_chunks::<4>().0, xb.as_chunks::<4>().0);
        for k in 0..4 {
            let (va, vb) = (loadu_pd4(&ca[k]), loadu_pd4(&cb[k]));
            s[k] = _mm256_fmadd_pd(va, vb, s[k]);
            m[k] = _mm256_add_pd(m[k], _mm256_and_pd(_mm256_mul_pd(va, vb), abs));
        }
    }
    let (mut i, mut j) = (0_usize, 0_usize);
    let sum = finish_4ymm_16(s, ta, |slot, &x| {
        *slot = x.mul_add(tb[i], *slot);
        i += 1;
    });
    let mag = finish_4ymm_16(m, ta, |slot, &x| {
        *slot += (x * tb[j]).abs();
        j += 1;
    });
    (sum, mag)
}

#[inline]
#[target_feature(enable = "avx2,fma")]
fn sum_or_asum_block_16_avx2<const ABS: bool>(x: &[f64]) -> f64 {
    let mut s = [_mm256_setzero_pd(); 4];
    let abs = _mm256_castsi256_pd(_mm256_set1_epi64x(i64::MAX));
    let (blocks, tail) = x.as_chunks::<16>();
    for blk in blocks {
        for (acc, chunk) in s.iter_mut().zip(blk.as_chunks::<4>().0) {
            let v = loadu_pd4(chunk);
            *acc = _mm256_add_pd(*acc, if ABS { _mm256_and_pd(v, abs) } else { v });
        }
    }
    finish_4ymm_16(s, tail, |slot, &v| *slot += if ABS { v.abs() } else { v })
}

#[inline]
#[target_feature(enable = "avx2,fma")]
fn nrm2_block_16_avx2_impl(x: &[f64]) -> (f64, u64) {
    let (mut s, mut o) = ([_mm256_setzero_pd(); 4], [_mm256_setzero_si256(); 2]);
    let (blocks, tail) = x.as_chunks::<16>();
    for blk in blocks {
        for (k, (acc, chunk)) in s.iter_mut().zip(blk.as_chunks::<4>().0).enumerate() {
            let v = loadu_pd4(chunk);
            *acc = _mm256_fmadd_pd(v, v, *acc);
            o[k & 1] = _mm256_or_si256(o[k & 1], _mm256_castpd_si256(v));
        }
    }
    let mut or_lanes = [0_i64; 4];
    storeu_i64x4(&mut or_lanes, _mm256_or_si256(o[0], o[1]));
    let mut or_bits = (or_lanes[0] | or_lanes[1] | or_lanes[2] | or_lanes[3]) as u64;
    let sum = finish_4ymm_16(s, tail, |slot, &v| {
        or_bits |= v.to_bits();
        *slot = v.mul_add(v, *slot);
    });
    (sum, or_bits)
}

#[inline]
#[target_feature(enable = "avx2,fma")]
fn sum_f32_to_f64_block_16_avx2_impl(x: &[f32]) -> f64 {
    let mut s = [_mm256_setzero_pd(); 4];
    let (blocks, tail) = x.as_chunks::<16>();
    for blk in blocks {
        for (acc, chunk) in s.iter_mut().zip(blk.as_chunks::<4>().0) {
            *acc = _mm256_add_pd(*acc, _mm256_cvtps_pd(loadu_ps4(chunk)));
        }
    }
    finish_4ymm_16(s, tail, |slot, &v| *slot += f64::from(v))
}

#[inline]
#[target_feature(enable = "avx2,fma")]
fn dot_f32_block_16_avx2_impl(a: &[f32], b: &[f32]) -> f64 {
    let mut s = [_mm256_setzero_pd(); 4];
    let ((ba, ta), (bb, tb)) = (a.as_chunks::<16>(), b.as_chunks::<16>());
    for (xa, xb) in ba.iter().zip(bb) {
        let (ca, cb) = (xa.as_chunks::<4>().0, xb.as_chunks::<4>().0);
        for ((acc, qa), qb) in s.iter_mut().zip(ca).zip(cb) {
            let (va, vb) = (
                _mm256_cvtps_pd(loadu_ps4(qa)),
                _mm256_cvtps_pd(loadu_ps4(qb)),
            );
            *acc = _mm256_fmadd_pd(va, vb, *acc);
        }
    }
    let mut i = 0_usize;
    finish_4ymm_16(s, ta, |slot, &u| {
        *slot += f64::from(u) * f64::from(tb[i]);
        i += 1;
    })
}

#[inline]
pub(crate) fn dot_block_16_avx2(a: &[f64], b: &[f64]) -> Option<(f64, f64)> {
    let n = a.len().min(b.len());
    if n < VEC_AVX2_MIN || !has_avx2_fma() {
        return None;
    }
    // SAFETY: `has_avx2_fma()` verified `avx2` and `fma`; `a` and `b` are valid shared slices.
    Some(unsafe { dot_block_16_avx2_impl(&a[..n], &b[..n]) })
}

#[inline]
pub(crate) fn sum_block_16_avx2(x: &[f64]) -> Option<f64> {
    if x.len() < VEC_AVX2_MIN || !has_avx2_fma() {
        return None;
    }
    // SAFETY: `has_avx2_fma()` verified `avx2` and `fma`; `x` is a valid shared slice.
    Some(unsafe { sum_or_asum_block_16_avx2::<false>(x) })
}

#[inline]
pub(crate) fn asum_block_16_avx2(x: &[f64]) -> Option<f64> {
    if x.len() < VEC_AVX2_MIN || !has_avx2_fma() {
        return None;
    }
    // SAFETY: `has_avx2_fma()` verified `avx2` and `fma`; `x` is a valid shared slice.
    Some(unsafe { sum_or_asum_block_16_avx2::<true>(x) })
}

#[inline]
pub(crate) fn nrm2_block_16_avx2(x: &[f64]) -> Option<(f64, u64)> {
    if x.len() < VEC_AVX2_MIN || !has_avx2_fma() {
        return None;
    }
    // SAFETY: `has_avx2_fma()` verified `avx2` and `fma`; `x` is a valid shared slice.
    Some(unsafe { nrm2_block_16_avx2_impl(x) })
}

#[inline]
pub(crate) fn sum_f32_to_f64_block_16_avx2(x: &[f32]) -> Option<f64> {
    if x.len() < VEC_AVX2_MIN || !has_avx2_fma() {
        return None;
    }
    // SAFETY: `has_avx2_fma()` verified `avx2` and `fma`; `x` is a valid shared slice.
    Some(unsafe { sum_f32_to_f64_block_16_avx2_impl(x) })
}

#[inline]
pub(crate) fn dot_f32_block_16_avx2(a: &[f32], b: &[f32]) -> Option<f64> {
    let n = a.len().min(b.len());
    if n < VEC_AVX2_MIN || !has_avx2_fma() {
        return None;
    }
    // SAFETY: `has_avx2_fma()` verified `avx2` and `fma`; `a` and `b` are valid shared slices.
    Some(unsafe { dot_f32_block_16_avx2_impl(&a[..n], &b[..n]) })
}

#[cfg_attr(all(target_feature = "avx2", target_feature = "fma"), inline)]
#[target_feature(enable = "avx2,fma")]
fn axpy_f32_to_f64_avx2_impl(alpha: f64, x: &[f32], y: &mut [f64]) -> bool {
    let n = x.len().min(y.len());
    let (x, y) = (&x[..n], &mut y[..n]);
    let ((qx, rx), (qy, ry)) = (x.as_chunks::<4>(), y.as_chunks::<4>());
    for (&xi, &yi) in rx.iter().zip(ry).rev() {
        if (xi.to_bits() << 1) >= 0xff00_0000 || (yi.to_bits() & (u64::MAX >> 1)) >= (2046 << 52) {
            return false;
        }
    }
    let (mut mx, mut my) = ([_mm_setzero_si128(); 2], [_mm256_setzero_si256(); 2]);
    for (idx, (vx, vy)) in qx.iter().zip(qy).rev().enumerate() {
        let bx4 = loadu_f32x4_bits(vx);
        mx[idx & 1] = _mm_max_epu32(mx[idx & 1], _mm_add_epi32(bx4, bx4));
        my[idx & 1] = accum_max_hi_epu32(my[idx & 1], loadu_pd4(vy));
    }
    let thresh = _mm_set1_epi32(0xff00_0000_u32 as i32);
    let ge_x = _mm_cmpeq_epi32(_mm_min_epu32(_mm_max_epu32(mx[0], mx[1]), thresh), thresh);
    if _mm_movemask_ps(_mm_castsi128_ps(ge_x)) != 0
        || !max_hi_epu32_lt(_mm256_max_epu32(my[0], my[1]), 2046)
    {
        return false;
    }
    if alpha == 0.0 {
        return true;
    }
    let lead = align32_peel(y);
    for (yi, &xi) in y[..lead].iter_mut().zip(&x[..lead]) {
        *yi = alpha.mul_add(f64::from(xi), *yi);
    }
    let av = _mm256_set1_pd(alpha);
    let ((cx16, tx), (cy16, ty)) = (x[lead..].as_chunks::<16>(), y[lead..].as_chunks_mut::<16>());
    for (kx, ky) in cx16.iter().zip(cy16) {
        for (sx, sy) in kx.as_chunks::<4>().0.iter().zip(ky.as_chunks_mut::<4>().0) {
            let r = _mm256_fmadd_pd(av, _mm256_cvtps_pd(loadu_ps4(sx)), loadu_pd4(sy));
            storeu_pd4(sy, r);
        }
    }
    let ((vx, rx), (vy, ry)) = (tx.as_chunks::<4>(), ty.as_chunks_mut::<4>());
    for (sx, sy) in vx.iter().zip(vy) {
        storeu_pd4(
            sy,
            _mm256_fmadd_pd(av, _mm256_cvtps_pd(loadu_ps4(sx)), loadu_pd4(sy)),
        );
    }
    for (&xi, yi) in rx.iter().zip(ry) {
        *yi = alpha.mul_add(f64::from(xi), *yi);
    }
    true
}

#[inline]
pub(crate) fn try_axpy_f32_to_f64_avx2(alpha: f64, x: &[f32], y: &mut [f64]) -> Option<bool> {
    if x.len().min(y.len()) < VEC_AVX2_MIN || !has_avx2_fma() {
        return None;
    }
    // SAFETY: `has_avx2_fma()` verified `avx2` and `fma`; `y` is exclusive and `x` is shared.
    Some(unsafe { axpy_f32_to_f64_avx2_impl(alpha, x, y) })
}

#[inline]
#[target_feature(enable = "avx2,fma")]
fn copy_bits_avx2(src: &[f64], dst: &mut [f64], w: usize) {
    let ((s4, sr), (d4, dr)) = (src[..w].as_chunks::<4>(), dst[..w].as_chunks_mut::<4>());
    for (s, d) in s4.iter().zip(d4) {
        // SAFETY: `s` is a live `[f64; 4]` (32B); unaligned integer load; `avx2` active.
        let v = unsafe { _mm256_loadu_si256(s.as_ptr().cast::<__m256i>()) };
        // SAFETY: `d` is an exclusive `[f64; 4]` (32B); unaligned integer store; `avx2` active.
        unsafe { _mm256_storeu_si256(d.as_mut_ptr().cast::<__m256i>(), v) };
    }
    let ((s2, s1), (d2, d1)) = (sr.as_chunks::<2>(), dr.as_chunks_mut::<2>());
    if let (Some(sv), Some(dv)) = (s2.first(), d2.first_mut()) {
        // SAFETY: `sv` is a live `[f64; 2]` (16B); unaligned integer load; SSE2 active.
        let v = unsafe { _mm_loadu_si128(sv.as_ptr().cast::<__m128i>()) };
        // SAFETY: `dv` is an exclusive `[f64; 2]` (16B); unaligned integer store; SSE2 active.
        unsafe { _mm_storeu_si128(dv.as_mut_ptr().cast::<__m128i>(), v) };
    }
    d1.copy_from_slice(s1);
}
#[inline]
#[target_feature(enable = "avx2,fma")]
fn stb_row<const PACK: bool>(src: &[f64], dst: &mut [f64], rm: usize, tb: usize, w: usize) {
    if PACK {
        copy_bits_avx2(&src[rm..], &mut dst[tb..], w);
    } else {
        copy_bits_avx2(&src[tb..], &mut dst[rm..], w);
    }
}
#[target_feature(enable = "avx2,fma")]
fn stb_avx2<const B: usize, const PACK: bool>(
    src: &[f64],
    dst: &mut [f64],
    (n, rs, c0, bl): (usize, usize, usize, usize),
    pad: u64,
) {
    if bl == B {
        let n4 = n & !3;
        for r in (0..n4).step_by(4) {
            for k in 0..4 {
                stb_row::<PACK>(src, dst, (r + k) * rs + c0, (r + k) * B, B);
            }
        }
        for r in n4..n {
            stb_row::<PACK>(src, dst, r * rs + c0, r * B, B);
        }
        return;
    }
    let pv = _mm256_set1_epi64x(pad as i64);
    for r in 0..n {
        if PACK {
            for c in dst[r * B..r * B + B].as_chunks_mut::<4>().0 {
                // SAFETY: `c` is an exclusive `[f64; 4]` (32B); unaligned store; `avx2` active.
                unsafe { _mm256_storeu_si256(c.as_mut_ptr().cast::<__m256i>(), pv) };
            }
        }
        stb_row::<PACK>(src, dst, r * rs + c0, r * B, bl);
    }
}
#[inline]
pub(super) fn try_stb_avx2<const B: usize, const PACK: bool>(
    s: &[f64],
    d: &mut [f64],
    dims: (usize, usize, usize, usize),
    pad: u64,
) -> bool {
    if !has_avx2_fma() {
        return false;
    }
    // SAFETY: `has_avx2_fma()` verified `avx2`; caller validated `B in {4, 8, 16}` and slice spans.
    unsafe { stb_avx2::<B, PACK>(s, d, dims, pad) };
    true
}

#[cfg(test)]
mod tests {
    use linearspan_core::{Error, MatMut};

    use super::{
        ARGMAX_AVX2_MIN, DOT_F32_AVX2_MIN, VEC_AVX2_MIN, add_slices_dispatch, asum_block_16_avx2,
        dot_block_16_avx2, dot_f32_avx2_fma, dot_f32_block_16_avx2, fused_binary_alloc_avx2_impl,
        hadamard_slices_avx2, nrm2_block_16_avx2, scale_slices_avx2, slice_exp_lt_avx2_impl,
        slices_exp_lt2_avx2_impl, sub_slices_dispatch, sum_block_16_avx2,
        sum_f32_to_f64_block_16_avx2, try_argmax_abs_avx2, try_axpy_f32_to_f64_avx2,
        try_checked_binary_in_place_avx2, try_checked_binary_slices_avx2, try_dot_f32_avx2,
        try_fused_binary_alloc_avx2, try_hadamard_checked_avx2, try_scale_checked_avx2,
        try_slice_exp_lt_avx2, try_slices_exp_lt2_avx2, try_transpose_col_to_row_avx2,
        try_xpby_checked_avx2, widen_f32_slices_avx2, xpby_slices_avx2,
    };
    use crate::simd::x86_avx2::has_avx2_fma;

    fn reduce_lanes_16_arr(v: &[f64; 16]) -> f64 {
        let l0 = (v[0] + v[4]) + (v[8] + v[12]);
        let l1 = (v[1] + v[5]) + (v[9] + v[13]);
        let l2 = (v[2] + v[6]) + (v[10] + v[14]);
        let l3 = (v[3] + v[7]) + (v[11] + v[15]);
        (l0 + l1) + (l2 + l3)
    }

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

        // 4x4/8x4/16x4 AVX2 tile transposes: f32 NaN payload preservation + fused f32->f64 widening.
        for &(m, n, ld, rs) in &[
            (5_usize, 7_usize, 8_usize, 10_usize),
            (16, 8, 19, 9),
            (8, 16, 11, 17),
        ] {
            let snan = f32::from_bits(0x7f80_0123);
            let mut src = vec![f32::from_bits(0x7fc0_beef); ld * n];
            for c in 0..n {
                for r in 0..m {
                    src[r + c * ld] = match (r, c) {
                        (2, 3) => snan,
                        (0, 1) => -0.0_f32,
                        (1, 0) => f32::from_bits(1),
                        _ => (r * 10 + c) as f32,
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
            assert_eq!(out[1].to_bits(), (-0.0_f32).to_bits());
            assert_eq!(out[rs].to_bits(), f32::from_bits(1).to_bits());
            assert_eq!(out[n].to_bits(), guard.to_bits());

            let guard64 = f64::from_bits(0x7ff8_0000_0000_7777);
            let mut out_w = vec![guard64; (m - 1) * rs + n];
            {
                let mut dst = MatMut::from_strided_slice_mut(&mut out_w, m, n, rs, 1).unwrap();
                try_transpose_col_to_row_avx2(&src, ld, m, n, &mut dst, f64::from)
                    .unwrap()
                    .unwrap();
            }
            assert!(out_w[2 * rs + 3].is_nan());
            assert_eq!(out_w[1].to_bits(), (-0.0_f64).to_bits());
            assert_eq!(out_w[rs].to_bits(), f64::from(f32::from_bits(1)).to_bits());
            assert_eq!(out_w[n].to_bits(), guard64.to_bits());
        }
    }

    #[test]
    fn avx2_tree16_block_kernels_and_axpy_f32_match_scalar_zero_ulp() {
        if !has_avx2_fma() {
            return;
        }
        let lens: &[usize] = if cfg!(miri) {
            &[15, 16, 17, 31, 32, 33, 49]
        } else {
            &[15, 16, 17, 31, 32, 33, 47, 63, 64, 65, 511, 512]
        };
        let max_n = *lens.last().unwrap() + 4;
        let raw_a: Vec<f64> = (0..max_n)
            .map(|i| match i % 11 {
                0 => -0.0,
                1 => f64::from_bits(1),
                _ => ((i as f64) * 0.375 - 5.125) * 0.5,
            })
            .collect();
        let raw_b: Vec<f64> = (0..max_n)
            .map(|i| match i % 13 {
                0 => -0.0,
                1 => -f64::from_bits(1),
                _ => 3.25 - (i as f64) * 0.125,
            })
            .collect();
        let raw_f32_a: Vec<f32> = (0..max_n)
            .map(|i| match i % 9 {
                0 => -0.0,
                1 => f32::from_bits(1),
                _ => (i as f32) * 0.25 - 4.5,
            })
            .collect();
        let raw_f32_b: Vec<f32> = (0..max_n)
            .map(|i| match i % 7 {
                0 => -0.0,
                1 => f32::MIN_POSITIVE,
                _ => 1.75 - (i as f32) * 0.125,
            })
            .collect();

        for off in 0..4 {
            for &n in lens {
                let (a, b) = (&raw_a[off..off + n], &raw_b[off..off + n]);
                let (fa, fb) = (&raw_f32_a[off..off + n], &raw_f32_b[off..off + n]);
                if n < VEC_AVX2_MIN {
                    assert_eq!(dot_block_16_avx2(a, b), None);
                    assert_eq!(sum_block_16_avx2(a), None);
                    assert_eq!(asum_block_16_avx2(a), None);
                    assert_eq!(nrm2_block_16_avx2(a), None);
                    assert_eq!(sum_f32_to_f64_block_16_avx2(fa), None);
                    assert_eq!(dot_f32_block_16_avx2(fa, fb), None);
                    let mut y = b.to_vec();
                    assert_eq!(try_axpy_f32_to_f64_avx2(1.5, fa, &mut y), None);
                    continue;
                }

                let (mut ds, mut dm, mut ss, mut sa, mut sn, mut s32, mut d32) = (
                    [0.0_f64; 16],
                    [0.0_f64; 16],
                    [0.0_f64; 16],
                    [0.0_f64; 16],
                    [0.0_f64; 16],
                    [0.0_f64; 16],
                    [0.0_f64; 16],
                );
                let mut or_ref = 0_u64;
                for i in 0..n {
                    let l = i % 16;
                    ds[l] = a[i].mul_add(b[i], ds[l]);
                    dm[l] += (a[i] * b[i]).abs();
                    ss[l] += a[i];
                    sa[l] += a[i].abs();
                    sn[l] = a[i].mul_add(a[i], sn[l]);
                    or_ref |= a[i].to_bits();
                    s32[l] += f64::from(fa[i]);
                    d32[l] += f64::from(fa[i]) * f64::from(fb[i]);
                }

                let (gd, gm) = dot_block_16_avx2(a, b).unwrap();
                assert_eq!(gd.to_bits(), reduce_lanes_16_arr(&ds).to_bits());
                assert_eq!(gm.to_bits(), reduce_lanes_16_arr(&dm).to_bits());
                assert_eq!(
                    sum_block_16_avx2(a).unwrap().to_bits(),
                    reduce_lanes_16_arr(&ss).to_bits()
                );
                assert_eq!(
                    asum_block_16_avx2(a).unwrap().to_bits(),
                    reduce_lanes_16_arr(&sa).to_bits()
                );
                let (gn, gor) = nrm2_block_16_avx2(a).unwrap();
                assert_eq!(gn.to_bits(), reduce_lanes_16_arr(&sn).to_bits());
                assert_eq!(gor, or_ref);
                assert_eq!(
                    sum_f32_to_f64_block_16_avx2(fa).unwrap().to_bits(),
                    reduce_lanes_16_arr(&s32).to_bits()
                );
                assert_eq!(
                    dot_f32_block_16_avx2(fa, fb).unwrap().to_bits(),
                    reduce_lanes_16_arr(&d32).to_bits()
                );

                // Fused FMA widening axpy (77-bit product precision + 32B peeling + fail-closed scan).
                let alpha = 1.0 + f64::EPSILON;
                let mut y_got = b.to_vec();
                assert_eq!(try_axpy_f32_to_f64_avx2(alpha, fa, &mut y_got), Some(true));
                for i in 0..n {
                    let want = alpha.mul_add(f64::from(fa[i]), b[i]);
                    assert_eq!(y_got[i].to_bits(), want.to_bits());
                }

                let mut y_zero = b.to_vec();
                assert_eq!(try_axpy_f32_to_f64_avx2(0.0, fa, &mut y_zero), Some(true));
                for i in 0..n {
                    assert_eq!(y_zero[i].to_bits(), b[i].to_bits());
                }
            }
        }

        // Fail-closed rollback: non-finite f32 in x or >= 2^1023 in y must leave y untouched.
        let mut x_bad = vec![1.0_f32; 35];
        x_bad[34] = f32::NAN;
        let y_orig: Vec<f64> = (0..35).map(|i| i as f64 + 0.5).collect();
        let mut y_buf = y_orig.clone();
        assert_eq!(
            try_axpy_f32_to_f64_avx2(2.0, &x_bad, &mut y_buf),
            Some(false)
        );
        assert_eq!(y_buf, y_orig);

        let x_ok = vec![1.0_f32; 35];
        let mut y_big = y_orig.clone();
        y_big[19] = f64::MAX;
        let y_big_orig = y_big.clone();
        assert_eq!(
            try_axpy_f32_to_f64_avx2(2.0, &x_ok, &mut y_big),
            Some(false)
        );
        assert_eq!(y_big, y_big_orig);
    }

    #[test]
    fn avx2_stb_pack_unpack_preserves_special_bits_across_widths() {
        if !has_avx2_fma() {
            return;
        }
        fn check<const B: usize>() {
            let pad_bits = 0x7ff0_0000_0000_0123_u64;
            let guard = f64::from_bits(0xfff8_0000_dead_beef);
            for nrows in [1_usize, 3, 4, 7] {
                let rs = B + 3;
                for b_len in 1..=B {
                    let c0 = 1;
                    let rm_len = (nrows - 1) * rs + c0 + b_len;
                    let mut src = vec![guard; rm_len];
                    for r in 0..nrows {
                        for c in 0..b_len {
                            src[r * rs + c0 + c] = match (r * 7 + c) % 5 {
                                0 => -0.0,
                                1 => f64::from_bits(0x7ff0_0000_0000_0042),
                                2 => f64::from_bits(1),
                                _ => (r * 16 + c) as f64 + 0.5,
                            };
                        }
                    }
                    let mut tile = vec![guard; nrows * B];
                    assert!(super::try_stb_avx2::<B, true>(
                        &src,
                        &mut tile,
                        (nrows, rs, c0, b_len),
                        pad_bits
                    ));
                    for r in 0..nrows {
                        for c in 0..b_len {
                            assert_eq!(tile[r * B + c].to_bits(), src[r * rs + c0 + c].to_bits());
                        }
                        for c in b_len..B {
                            assert_eq!(tile[r * B + c].to_bits(), pad_bits);
                        }
                    }
                    let mut dst = vec![guard; rm_len];
                    assert!(super::try_stb_avx2::<B, false>(
                        &tile,
                        &mut dst,
                        (nrows, rs, c0, b_len),
                        0
                    ));
                    for (g, w) in dst.iter().zip(&src) {
                        assert_eq!(g.to_bits(), w.to_bits());
                    }
                }
            }
        }
        check::<4>();
        check::<8>();
        check::<16>();
    }
}
