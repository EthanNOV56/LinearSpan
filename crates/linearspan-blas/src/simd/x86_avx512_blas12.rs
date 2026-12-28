//! Quarantined `x86_64` AVX-512 (`avx512f + avx512dq + avx512vl + fma`, no `avx512bw`) Level-1
//! and Level-2 BLAS kernels: `Tree-16` `0`-ULP reductions, checked/unchecked vector ops,
//! widening `f32 -> f64` operations, `8 x 8` tile transposes, and `gemv`/`symv_lower`/`ger`.
//!
//! Every kernel maintains `0`-ULP bitwise parity with its paired scalar and AVX2 reference across
//! arbitrary alignments, tail lengths, subnormals, signed zeros (`±0.0`), extreme scales, `±Inf`,
//! and quiet/signaling `NaN` payloads.

#![allow(
    unsafe_code,
    reason = "AVX-512 Level-1/2 SIMD kernels verified via scalar oracles and Miri"
)]

use std::arch::x86_64::{
    __m256, __m256d, __m256i, __m512d, __m512i, _mm_add_sd, _mm_cvtsd_f64, _mm256_add_pd,
    _mm256_castpd256_pd128, _mm256_castsi256_ps, _mm256_extractf128_pd, _mm256_fmadd_pd,
    _mm256_hadd_pd, _mm256_loadu_pd, _mm256_loadu_ps, _mm256_loadu_si256, _mm256_or_si256,
    _mm256_permute2x128_si256, _mm256_set1_epi64x, _mm256_set1_pd, _mm256_setzero_pd,
    _mm256_setzero_si256, _mm256_storeu_pd, _mm256_storeu_si256, _mm256_testz_si256,
    _mm256_unpackhi_epi32, _mm256_unpackhi_epi64, _mm256_unpacklo_epi32, _mm256_unpacklo_epi64,
    _mm512_add_epi32, _mm512_add_epi64, _mm512_add_pd, _mm512_and_pd, _mm512_and_si512,
    _mm512_castpd_si512, _mm512_castpd256_pd512, _mm512_castpd512_pd256, _mm512_castps_si512,
    _mm512_castsi512_pd, _mm512_castsi512_si256, _mm512_cmpeq_epi32_mask, _mm512_cmpeq_epi64_mask,
    _mm512_cmpgt_epi64_mask, _mm512_cvtps_pd, _mm512_extractf64x4_pd, _mm512_extracti64x4_epi64,
    _mm512_fmadd_pd, _mm512_insertf64x4, _mm512_loadu_pd, _mm512_loadu_ps, _mm512_mask_blend_epi64,
    _mm512_max_epu32, _mm512_min_epu32, _mm512_mul_pd, _mm512_or_si512, _mm512_set_epi64,
    _mm512_set1_epi32, _mm512_set1_epi64, _mm512_set1_pd, _mm512_setzero_pd, _mm512_setzero_si512,
    _mm512_shuffle_f64x2, _mm512_storeu_pd, _mm512_sub_pd, _mm512_unpackhi_pd, _mm512_unpacklo_pd,
};

use linearspan_core::{Error, Float, MatMut, MatRef, Result};

use super::x86_avx2_vec::{cast_rows_mut, cast_shared_slice, dispatch_strip_avx2};
use crate::products::{END, FIRST, ordinary};

const INF_MAG_BITS_I64: i64 = 0x7ff0_0000_0000_0000;
const OP_ADD: u8 = 0;
const OP_SUB: u8 = 1;
const OP_MUL: u8 = 2;

/// Portable analytical 512-bit Level-1 crossover for `f64` slices (`1 KiB = 16` cache lines).
pub(super) const ZMM_BLAS1_F64_MIN: usize = 128;
/// Portable analytical 512-bit Level-1 crossover for `f32` widening slices (`1 KiB` `f32` input).
pub(super) const ZMM_BLAS1_F32_MIN: usize = 256;
/// Portable analytical 512-bit Level-2 minimum element area (`m * n >= 512`, i.e. `4 KiB`).
pub(super) const ZMM_BLAS2_ELEMS_MIN: usize = 512;
/// Portable analytical 512-bit Level-2 minimum unit-stride vector length (`>= 32` `f64` = 4 ZMMs).
pub(super) const ZMM_BLAS2_UNIT_MIN: usize = 32;

pub(super) use super::x86_avx512::has_avx512;

#[inline(always)]
fn mag_ge(v: f64, lim: u64) -> bool {
    (v.to_bits() & (u64::MAX >> 1)) >= lim
}

#[inline(always)]
fn align64_peel(dst: &[f64]) -> usize {
    let off = dst.as_ptr().align_offset(64);
    if off < 8 && off <= dst.len() { off } else { 0 }
}

// --- Single-op safe-framed loads, stores, and horizontal reductions ---

#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,fma")]
pub(super) fn loadu_pd8(src: &[f64; 8]) -> __m512d {
    // SAFETY: `src` is a live shared `[f64; 8]` (64B provenance); unaligned load; `avx512f` active.
    unsafe { _mm512_loadu_pd(src.as_ptr()) }
}
#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,fma")]
pub(super) fn storeu_pd8(dst: &mut [f64; 8], vals: __m512d) {
    // SAFETY: `dst` is an exclusive `[f64; 8]` (64B provenance); unaligned store; `avx512f` active.
    unsafe { _mm512_storeu_pd(dst.as_mut_ptr(), vals) }
}
#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,fma")]
fn loadu_pd4(src: &[f64; 4]) -> __m256d {
    // SAFETY: `src` is a live shared `[f64; 4]` (32B provenance); unaligned load; AVX implied.
    unsafe { _mm256_loadu_pd(src.as_ptr()) }
}
#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,fma")]
fn storeu_pd4(dst: &mut [f64; 4], vals: __m256d) {
    // SAFETY: `dst` is an exclusive `[f64; 4]` (32B provenance); unaligned store; AVX implied.
    unsafe { _mm256_storeu_pd(dst.as_mut_ptr(), vals) }
}
#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,fma")]
fn loadu_ps8(src: &[f32; 8]) -> __m256 {
    // SAFETY: `src` is a live shared `[f32; 8]` (32B provenance); unaligned load; AVX implied.
    unsafe { _mm256_loadu_ps(src.as_ptr()) }
}
#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,fma")]
fn loadu_f32x8_bits(src: &[f32; 8]) -> __m256i {
    // SAFETY: `src` is a live shared `[f32; 8]` (32B provenance); unaligned bit-preserving load.
    unsafe { _mm256_loadu_si256(src.as_ptr().cast::<__m256i>()) }
}
#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,fma")]
fn storeu_i64x4(dst: &mut [i64; 4], vals: __m256i) {
    // SAFETY: `dst` is an exclusive `[i64; 4]` (32B provenance); unaligned integer store.
    unsafe { _mm256_storeu_si256(dst.as_mut_ptr().cast::<__m256i>(), vals) }
}

#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,fma")]
fn hsum_pd4(v: __m256d) -> f64 {
    let p = _mm256_hadd_pd(v, v);
    let lo = _mm256_castpd256_pd128(p);
    _mm_cvtsd_f64(_mm_add_sd(lo, _mm256_extractf128_pd::<1>(p)))
}

#[inline(always)]
fn reduce_lanes_16_scalar(v: [f64; 16]) -> f64 {
    let l = |k: usize| (v[k] + v[k + 4]) + (v[k + 8] + v[k + 12]);
    (l(0) + l(1)) + (l(2) + l(3))
}

#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,fma")]
fn finish_zmm2_16<F: FnOnce(&mut [f64; 16])>(z: (__m512d, __m512d), empty: bool, tail: F) -> f64 {
    if empty {
        let y01 = _mm256_add_pd(
            _mm512_castpd512_pd256(z.0),
            _mm512_extractf64x4_pd::<1>(z.0),
        );
        let y23 = _mm256_add_pd(
            _mm512_castpd512_pd256(z.1),
            _mm512_extractf64x4_pd::<1>(z.1),
        );
        return hsum_pd4(_mm256_add_pd(y01, y23));
    }
    let mut sv = [0.0_f64; 16];
    let ch = sv.as_chunks_mut::<8>().0;
    storeu_pd8(&mut ch[0], z.0);
    storeu_pd8(&mut ch[1], z.1);
    tail(&mut sv);
    reduce_lanes_16_scalar(sv)
}

// --- AVX-512 `Tree-16` 0-ULP block reductions (`Scalar == NEON == AVX2 == AVX-512`) ---

#[target_feature(enable = "avx512f,avx512dq,avx512vl,fma")]
fn dot_block_16_avx512_impl(a: &[f64], b: &[f64]) -> (f64, f64) {
    let n = a.len().min(b.len());
    let abs_mask = _mm512_castsi512_pd(_mm512_set1_epi64(i64::MAX));
    let (mut s0, mut s1) = (_mm512_setzero_pd(), _mm512_setzero_pd());
    let (mut m0, mut m1) = (_mm512_setzero_pd(), _mm512_setzero_pd());
    let ((a16, ra), (b16, rb)) = (a[..n].as_chunks::<16>(), b[..n].as_chunks::<16>());
    for (ka, kb) in a16.iter().zip(b16) {
        let (ca, cb) = (ka.as_chunks::<8>().0, kb.as_chunks::<8>().0);
        let (xa0, xb0) = (loadu_pd8(&ca[0]), loadu_pd8(&cb[0]));
        s0 = _mm512_fmadd_pd(xa0, xb0, s0);
        m0 = _mm512_add_pd(m0, _mm512_and_pd(_mm512_mul_pd(xa0, xb0), abs_mask));
        let (xa1, xb1) = (loadu_pd8(&ca[1]), loadu_pd8(&cb[1]));
        s1 = _mm512_fmadd_pd(xa1, xb1, s1);
        m1 = _mm512_add_pd(m1, _mm512_and_pd(_mm512_mul_pd(xa1, xb1), abs_mask));
    }
    let sd = finish_zmm2_16((s0, s1), ra.is_empty(), |sv| {
        for (i, (&x, &y)) in ra.iter().zip(rb).enumerate() {
            sv[i] = x.mul_add(y, sv[i]);
        }
    });
    let sm = finish_zmm2_16((m0, m1), ra.is_empty(), |mv| {
        for (i, (&x, &y)) in ra.iter().zip(rb).enumerate() {
            mv[i] += (x * y).abs();
        }
    });
    (sd, sm)
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl,fma")]
fn sum_block_16_avx512_impl<const ABS: bool>(x: &[f64]) -> f64 {
    let abs_mask = _mm512_castsi512_pd(_mm512_set1_epi64(i64::MAX));
    let (mut s0, mut s1) = (_mm512_setzero_pd(), _mm512_setzero_pd());
    let (b16, rem) = x.as_chunks::<16>();
    for blk in b16 {
        let c = blk.as_chunks::<8>().0;
        let (mut v0, mut v1) = (loadu_pd8(&c[0]), loadu_pd8(&c[1]));
        if ABS {
            (v0, v1) = (_mm512_and_pd(v0, abs_mask), _mm512_and_pd(v1, abs_mask));
        }
        (s0, s1) = (_mm512_add_pd(s0, v0), _mm512_add_pd(s1, v1));
    }
    finish_zmm2_16((s0, s1), rem.is_empty(), |sv| {
        for (i, &v) in rem.iter().enumerate() {
            sv[i] += if ABS { v.abs() } else { v };
        }
    })
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl,fma")]
fn nrm2_block_16_avx512_impl(x: &[f64]) -> (f64, u64) {
    let (mut s0, mut s1) = (_mm512_setzero_pd(), _mm512_setzero_pd());
    let (mut o0, mut o1) = (_mm512_setzero_si512(), _mm512_setzero_si512());
    let (b16, rem) = x.as_chunks::<16>();
    for blk in b16 {
        let c = blk.as_chunks::<8>().0;
        let (v0, v1) = (loadu_pd8(&c[0]), loadu_pd8(&c[1]));
        (s0, s1) = (_mm512_fmadd_pd(v0, v0, s0), _mm512_fmadd_pd(v1, v1, s1));
        o0 = _mm512_or_si512(o0, _mm512_castpd_si512(v0));
        o1 = _mm512_or_si512(o1, _mm512_castpd_si512(v1));
    }
    let m = _mm512_or_si512(o0, o1);
    let mut lanes = [0_i64; 4];
    let lo_hi = _mm256_or_si256(_mm512_castsi512_si256(m), _mm512_extracti64x4_epi64::<1>(m));
    storeu_i64x4(&mut lanes, lo_hi);
    let mut or_bits = (lanes[0] | lanes[1] | lanes[2] | lanes[3]) as u64;
    let sum = finish_zmm2_16((s0, s1), rem.is_empty(), |sv| {
        for (i, &v) in rem.iter().enumerate() {
            sv[i] = v.mul_add(v, sv[i]);
            or_bits |= v.to_bits();
        }
    });
    (sum, or_bits)
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl,fma")]
fn dot_f32_block_16_avx512_impl(a: &[f32], b: &[f32]) -> f64 {
    let n = a.len().min(b.len());
    let (mut s0, mut s1) = (_mm512_setzero_pd(), _mm512_setzero_pd());
    let ((a16, ra), (b16, rb)) = (a[..n].as_chunks::<16>(), b[..n].as_chunks::<16>());
    for (ka, kb) in a16.iter().zip(b16) {
        let (ca, cb) = (ka.as_chunks::<8>().0, kb.as_chunks::<8>().0);
        let x0 = _mm512_cvtps_pd(loadu_ps8(&ca[0]));
        let y0 = _mm512_cvtps_pd(loadu_ps8(&cb[0]));
        let x1 = _mm512_cvtps_pd(loadu_ps8(&ca[1]));
        let y1 = _mm512_cvtps_pd(loadu_ps8(&cb[1]));
        (s0, s1) = (_mm512_fmadd_pd(x0, y0, s0), _mm512_fmadd_pd(x1, y1, s1));
    }
    finish_zmm2_16((s0, s1), ra.is_empty(), |sv| {
        for (i, (&x, &y)) in ra.iter().zip(rb).enumerate() {
            sv[i] = f64::from(x).mul_add(f64::from(y), sv[i]);
        }
    })
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl,fma")]
fn sum_f32_to_f64_block_16_avx512_impl(x: &[f32]) -> f64 {
    let (mut s0, mut s1) = (_mm512_setzero_pd(), _mm512_setzero_pd());
    let (b16, rem) = x.as_chunks::<16>();
    for blk in b16 {
        let c = blk.as_chunks::<8>().0;
        s0 = _mm512_add_pd(s0, _mm512_cvtps_pd(loadu_ps8(&c[0])));
        s1 = _mm512_add_pd(s1, _mm512_cvtps_pd(loadu_ps8(&c[1])));
    }
    finish_zmm2_16((s0, s1), rem.is_empty(), |sv| {
        for (i, &v) in rem.iter().enumerate() {
            sv[i] += f64::from(v);
        }
    })
}

#[inline]
pub(super) fn dot_block_16_avx512(a: &[f64], b: &[f64]) -> Option<(f64, f64)> {
    if !has_avx512() {
        return None;
    }
    // SAFETY: `has_avx512()` verified `avx512f,avx512dq,avx512vl,fma`; shared slices are valid.
    Some(unsafe { dot_block_16_avx512_impl(a, b) })
}
#[inline]
pub(super) fn sum_block_16_avx512(x: &[f64]) -> Option<f64> {
    if !has_avx512() {
        return None;
    }
    // SAFETY: `has_avx512()` verified `avx512f,avx512dq,avx512vl,fma`; `x` is a valid shared slice.
    Some(unsafe { sum_block_16_avx512_impl::<false>(x) })
}
#[inline]
pub(super) fn asum_block_16_avx512(x: &[f64]) -> Option<f64> {
    if !has_avx512() {
        return None;
    }
    // SAFETY: `has_avx512()` verified `avx512f,avx512dq,avx512vl,fma`; `x` is a valid shared slice.
    Some(unsafe { sum_block_16_avx512_impl::<true>(x) })
}
#[inline]
pub(super) fn nrm2_block_16_avx512(x: &[f64]) -> Option<(f64, u64)> {
    if !has_avx512() {
        return None;
    }
    // SAFETY: `has_avx512()` verified `avx512f,avx512dq,avx512vl,fma`; `x` is a valid shared slice.
    Some(unsafe { nrm2_block_16_avx512_impl(x) })
}
#[inline]
pub(super) fn dot_f32_block_16_avx512(a: &[f32], b: &[f32]) -> Option<f64> {
    if !has_avx512() {
        return None;
    }
    // SAFETY: `has_avx512()` verified `avx512f,avx512dq,avx512vl,fma`; shared slices are valid.
    Some(unsafe { dot_f32_block_16_avx512_impl(a, b) })
}
#[inline]
pub(super) fn sum_f32_to_f64_block_16_avx512(x: &[f32]) -> Option<f64> {
    if !has_avx512() {
        return None;
    }
    // SAFETY: `has_avx512()` verified `avx512f,avx512dq,avx512vl,fma`; `x` is a valid shared slice.
    Some(unsafe { sum_f32_to_f64_block_16_avx512_impl(x) })
}

// --- Backward exponent-ceiling, finiteness, and ordinary-range scans ---

#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,fma")]
fn accum_max_hi_epu32_zmm(acc: __m512i, v: __m512d) -> __m512i {
    let bits = _mm512_castpd_si512(v);
    _mm512_max_epu32(acc, _mm512_add_epi32(bits, bits))
}

#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,fma")]
fn max_hi_epu32_lt_zmm(acc: __m512i, exp_limit: u32) -> bool {
    let thresh = _mm512_set1_epi32((exp_limit << 21) as i32);
    (_mm512_cmpeq_epi32_mask(_mm512_min_epu32(acc, thresh), thresh) & 0xAAAA) == 0
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl,fma")]
fn slice_exp_lt_avx512_impl(s: &[f64], exp_limit: u32) -> bool {
    if exp_limit > 2047 {
        return true;
    }
    let (lim, (v8, rem)) = (u64::from(exp_limit) << 52, s.as_chunks::<8>());
    if rem.iter().rev().any(|&v| mag_ge(v, lim)) {
        return false;
    }
    let mut m = _mm512_setzero_si512();
    for q in v8.iter().rev() {
        m = accum_max_hi_epu32_zmm(m, loadu_pd8(q));
    }
    max_hi_epu32_lt_zmm(m, exp_limit)
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl,fma")]
fn slices_exp_lt2_avx512_impl(a: &[f64], exp_a: u32, b: &[f64], exp_b: u32) -> bool {
    let n = a.len().min(b.len());
    let (la, lb) = (
        u64::from(exp_a.min(2048)) << 52,
        u64::from(exp_b.min(2048)) << 52,
    );
    let ((ba, ra), (bb, rb)) = (a[..n].as_chunks::<8>(), b[..n].as_chunks::<8>());
    if ra
        .iter()
        .zip(rb)
        .rev()
        .any(|(&xa, &xb)| mag_ge(xa, la) || mag_ge(xb, lb))
    {
        return false;
    }
    let (mut ma, mut mb) = (_mm512_setzero_si512(), _mm512_setzero_si512());
    for (qa, qb) in ba.iter().zip(bb).rev() {
        ma = accum_max_hi_epu32_zmm(ma, loadu_pd8(qa));
        mb = accum_max_hi_epu32_zmm(mb, loadu_pd8(qb));
    }
    (exp_a > 2047 || max_hi_epu32_lt_zmm(ma, exp_a))
        && (exp_b > 2047 || max_hi_epu32_lt_zmm(mb, exp_b))
}

#[inline(never)]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,fma")]
fn full_range_check_avx512(values: &[f64]) -> bool {
    let abs_m = _mm512_set1_epi64(i64::MAX);
    let end_m1 = _mm512_set1_epi64((END - 1) as i64);
    let (first, zero) = (_mm512_set1_epi64(FIRST as i64), _mm512_setzero_si512());
    let (mut bad, (vecs, tail)) = (0_u8, values.as_chunks::<8>());
    for c in vecs {
        let mag = _mm512_and_si512(_mm512_castpd_si512(loadu_pd8(c)), abs_m);
        let hi = _mm512_cmpgt_epi64_mask(mag, end_m1);
        let lo = _mm512_cmpgt_epi64_mask(first, mag) & _mm512_cmpgt_epi64_mask(mag, zero);
        bad |= hi | lo;
    }
    bad == 0 && tail.iter().all(|&v| ordinary(v))
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl,fma")]
fn ordinary_slice_avx512_impl(s: &[f64]) -> bool {
    let neg767 = _mm512_set1_epi64(-(767 << 52));
    let (mut f0, mut f1) = (_mm512_setzero_si512(), _mm512_setzero_si512());
    let (b16, tail) = s.as_chunks::<16>();
    if !tail.iter().all(|&v| ordinary(v)) {
        return false;
    }
    for blk in b16 {
        let c = blk.as_chunks::<8>().0;
        let a0 = _mm512_add_epi64(_mm512_castpd_si512(loadu_pd8(&c[0])), neg767);
        let a1 = _mm512_add_epi64(_mm512_castpd_si512(loadu_pd8(&c[1])), neg767);
        (f0, f1) = (_mm512_or_si512(f0, a0), _mm512_or_si512(f1, a1));
    }
    let masked = _mm512_and_si512(_mm512_or_si512(f0, f1), _mm512_set1_epi64(0x600 << 52));
    _mm512_cmpeq_epi64_mask(masked, _mm512_setzero_si512()) == 0xFF || full_range_check_avx512(s)
}

#[inline]
pub(super) fn try_slice_exp_lt_avx512(s: &[f64], exp_limit: u32) -> Option<bool> {
    if s.len() < ZMM_BLAS1_F64_MIN || !has_avx512() {
        return None;
    }
    // SAFETY: `has_avx512()` verified `avx512f,avx512dq,avx512vl,fma`; `s` is a valid shared slice.
    Some(unsafe { slice_exp_lt_avx512_impl(s, exp_limit) })
}
#[inline]
pub(super) fn try_slices_exp_lt2_avx512(a: &[f64], ea: u32, b: &[f64], eb: u32) -> Option<bool> {
    if a.len().min(b.len()) < ZMM_BLAS1_F64_MIN || !has_avx512() {
        return None;
    }
    // SAFETY: `has_avx512()` verified `avx512f,avx512dq,avx512vl,fma`; shared slices are valid.
    Some(unsafe { slices_exp_lt2_avx512_impl(a, ea, b, eb) })
}
#[inline]
pub(super) fn try_all_finite_avx512(s: &[f64]) -> Option<bool> {
    try_slice_exp_lt_avx512(s, 2047)
}
#[inline]
pub(super) fn try_ordinary_slice_avx512(s: &[f64]) -> Option<bool> {
    if s.len() < ZMM_BLAS1_F64_MIN || !has_avx512() {
        return None;
    }
    // SAFETY: `has_avx512()` verified `avx512f,avx512dq,avx512vl,fma`; `s` is a valid shared slice.
    Some(unsafe { ordinary_slice_avx512_impl(s) })
}

// --- AVX-512 Level-1 vector operations (`ZMM_BLAS1_F64_MIN = 128`, `F32 = 256`) ---

macro_rules! zmm_peel_2 {
    ($dst:expr, $src:expr, |$sd:ident, $ss:ident| $sc:expr, |$vd:ident, $vs:ident| $vc:expr) => {{
        let n = $dst.len().min($src.len());
        let (dst, src) = (&mut $dst[..n], &$src[..n]);
        let lead = align64_peel(dst);
        for ($sd, &$ss) in dst[..lead].iter_mut().zip(&src[..lead]) {
            *$sd = $sc;
        }
        let (vd, rd) = dst[lead..].as_chunks_mut::<8>();
        let (vs, rs) = src[lead..].as_chunks::<8>();
        for ($vd, $vs) in vd.iter_mut().zip(vs) {
            let res = $vc;
            storeu_pd8($vd, res);
        }
        for ($sd, &$ss) in rd.iter_mut().zip(rs) {
            *$sd = $sc;
        }
    }};
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl,fma")]
fn axpy_avx512_fma(alpha: f64, x: &[f64], y: &mut [f64]) {
    if alpha != 0.0 {
        let av = _mm512_set1_pd(alpha);
        zmm_peel_2!(y, x, |d, s| alpha.mul_add(s, *d), |d, s| {
            _mm512_fmadd_pd(av, loadu_pd8(s), loadu_pd8(d))
        });
    }
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl,fma")]
fn axpy_f32_to_f64_avx512_impl(alpha: f64, x: &[f32], y: &mut [f64]) -> bool {
    if mag_ge(alpha, 1917_u64 << 52) {
        return false;
    }
    let n = x.len().min(y.len());
    let ((bx, tx), (by, ty)) = (x[..n].as_chunks::<16>(), y[..n].as_chunks::<16>());
    let bad =
        |(&vx, &vy): (&f32, &f64)| (vx.to_bits() << 1) >= 0xff00_0000 || mag_ge(vy, 2046 << 52);
    if tx.iter().zip(ty).rev().any(bad) {
        return false;
    }
    let (mut mx, mut my) = (_mm512_setzero_si512(), _mm512_setzero_si512());
    for (kx, ky) in bx.iter().zip(by).rev() {
        // SAFETY: `kx` is a live shared `[f32; 16]` (64B provenance); `avx512f` active.
        let bx0 = _mm512_castps_si512(unsafe { _mm512_loadu_ps(kx.as_ptr()) });
        mx = _mm512_max_epu32(mx, _mm512_add_epi32(bx0, bx0));
        let cy = ky.as_chunks::<8>().0;
        my = accum_max_hi_epu32_zmm(my, loadu_pd8(&cy[0]));
        my = accum_max_hi_epu32_zmm(my, loadu_pd8(&cy[1]));
    }
    let tf32 = _mm512_set1_epi32(0xff00_0000_u32 as i32);
    if _mm512_cmpeq_epi32_mask(_mm512_min_epu32(mx, tf32), tf32) != 0
        || !max_hi_epu32_lt_zmm(my, 2046)
    {
        return false;
    }
    if alpha != 0.0 {
        let av = _mm512_set1_pd(alpha);
        zmm_peel_2!(y, x, |d, s| alpha.mul_add(f64::from(s), *d), |d, s| {
            _mm512_fmadd_pd(av, _mm512_cvtps_pd(loadu_ps8(s)), loadu_pd8(d))
        });
    }
    true
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl,fma")]
fn scal_avx512_fma(alpha: f64, x: &mut [f64]) {
    if alpha == 1.0 {
        return;
    }
    let lead = align64_peel(x);
    for v in &mut x[..lead] {
        *v *= alpha;
    }
    let av = _mm512_set1_pd(alpha);
    let (vecs, rem) = x[lead..].as_chunks_mut::<8>();
    for v in vecs {
        let r = _mm512_mul_pd(av, loadu_pd8(v));
        storeu_pd8(v, r);
    }
    for v in rem {
        *v *= alpha;
    }
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl,fma")]
fn xpby_checked_avx512_impl(x: &[f64], beta: f64, y: &mut [f64]) -> bool {
    if mag_ge(beta, 1534_u64 << 52) || !slices_exp_lt2_avx512_impl(x, 2046, y, 1534) {
        return false;
    }
    let bv = _mm512_set1_pd(beta);
    zmm_peel_2!(y, x, |d, s| beta.mul_add(*d, s), |d, s| _mm512_fmadd_pd(
        bv,
        loadu_pd8(d),
        loadu_pd8(s)
    ));
    true
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl,fma")]
fn ternary_checked_avx512_impl<const OP: u8>(dst: &mut [f64], a: &[f64], b: &[f64]) -> bool {
    let lim = if OP == OP_MUL { 1534 } else { 2046 };
    if !slices_exp_lt2_avx512_impl(a, lim, b, lim) {
        return false;
    }
    let n = dst.len().min(a.len()).min(b.len());
    let (dst, a, b) = (&mut dst[..n], &a[..n], &b[..n]);
    let lead = align64_peel(dst);
    let sop = |x: f64, y: f64| match OP {
        OP_SUB => x - y,
        OP_MUL => x * y,
        _ => x + y,
    };
    for ((d, &x), &y) in dst[..lead].iter_mut().zip(&a[..lead]).zip(&b[..lead]) {
        *d = sop(x, y);
    }
    let (vd, rd) = dst[lead..].as_chunks_mut::<8>();
    let ((va, ra), (vb, rb)) = (a[lead..].as_chunks::<8>(), b[lead..].as_chunks::<8>());
    for ((d, x), y) in vd.iter_mut().zip(va).zip(vb) {
        let (lx, ly) = (loadu_pd8(x), loadu_pd8(y));
        let r = match OP {
            OP_SUB => _mm512_sub_pd(lx, ly),
            OP_MUL => _mm512_mul_pd(lx, ly),
            _ => _mm512_add_pd(lx, ly),
        };
        storeu_pd8(d, r);
    }
    for ((d, &x), &y) in rd.iter_mut().zip(ra).zip(rb) {
        *d = sop(x, y);
    }
    true
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl,fma")]
fn binary_in_place_checked_avx512_impl<const SUB: bool>(dst: &mut [f64], rhs: &[f64]) -> bool {
    if !slices_exp_lt2_avx512_impl(dst, 2046, rhs, 2046) {
        return false;
    }
    zmm_peel_2!(
        dst,
        rhs,
        |d, s| if SUB { *d - s } else { *d + s },
        |d, s| {
            let (ld, ls) = (loadu_pd8(d), loadu_pd8(s));
            if SUB {
                _mm512_sub_pd(ld, ls)
            } else {
                _mm512_add_pd(ld, ls)
            }
        }
    );
    true
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl,fma")]
fn scale_checked_avx512_impl(dst: &mut [f64], alpha: f64, x: &[f64]) -> bool {
    if mag_ge(alpha, 1534_u64 << 52) || !slice_exp_lt_avx512_impl(x, 1534) {
        return false;
    }
    let av = _mm512_set1_pd(alpha);
    zmm_peel_2!(dst, x, |_d, s| alpha * s, |_d, s| _mm512_mul_pd(
        av,
        loadu_pd8(s)
    ));
    true
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl,fma")]
fn widen_f32_to_f64_avx512_impl(src: &[f32], dst: &mut [f64]) {
    zmm_peel_2!(dst, src, |_d, s| f64::from(s), |_d, s| _mm512_cvtps_pd(
        loadu_ps8(s)
    ));
}

#[cold]
#[inline(never)]
fn find_first_non_finite_error(x: &[f64]) -> Result<Option<usize>> {
    Err(Error::NonFiniteInput {
        name: "x".to_owned(),
        index: x.iter().position(|v| !v.is_finite()).unwrap_or(0),
    })
}

#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,fma")]
fn merge_argmax_pair_zmm(ma: __m512i, ia: __m512i, mb: __m512i, ib: __m512i) -> (__m512i, __m512i) {
    let pick_b = _mm512_cmpgt_epi64_mask(mb, ma)
        | (_mm512_cmpeq_epi64_mask(mb, ma) & _mm512_cmpgt_epi64_mask(ia, ib));
    (
        _mm512_mask_blend_epi64(pick_b, ma, mb),
        _mm512_mask_blend_epi64(pick_b, ia, ib),
    )
}

#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,fma")]
fn spill_i64x8(v: __m512i) -> [i64; 8] {
    let mut out = [0_i64; 8];
    let c = out.as_chunks_mut::<4>().0;
    storeu_i64x4(&mut c[0], _mm512_castsi512_si256(v));
    storeu_i64x4(&mut c[1], _mm512_extracti64x4_epi64::<1>(v));
    out
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl,fma")]
fn argmax_abs_avx512_impl(x: &[f64]) -> Result<Option<usize>> {
    if x.is_empty() {
        return Ok(None);
    }
    let (abs_mask, neg1) = (_mm512_set1_epi64(i64::MAX), _mm512_set1_epi64(-1));
    let (mut best_mag, mut best_idx) = (-1_i64, 0_usize);
    let (blocks32, rem32) = x.as_chunks::<32>();
    if !blocks32.is_empty() {
        let (step32, mut base) = (_mm512_set1_epi64(32), _mm512_setzero_si512());
        let (mut bm, mut bi) = ([neg1; 4], [_mm512_setzero_si512(); 4]);
        for blk in blocks32 {
            for (k, c) in blk.as_chunks::<8>().0.iter().enumerate() {
                let m = _mm512_and_si512(_mm512_castpd_si512(loadu_pd8(c)), abs_mask);
                let g = _mm512_cmpgt_epi64_mask(m, bm[k]);
                bm[k] = _mm512_mask_blend_epi64(g, bm[k], m);
                bi[k] = _mm512_mask_blend_epi64(g, bi[k], base);
            }
            base = _mm512_add_epi64(base, step32);
        }
        let lanes07 = _mm512_set_epi64(7, 6, 5, 4, 3, 2, 1, 0);
        for (k, bik) in bi.iter_mut().enumerate() {
            let off = _mm512_add_epi64(lanes07, _mm512_set1_epi64((k * 8) as i64));
            *bik = _mm512_add_epi64(*bik, off);
        }
        let (m01, i01) = merge_argmax_pair_zmm(bm[0], bi[0], bm[1], bi[1]);
        let (m23, i23) = merge_argmax_pair_zmm(bm[2], bi[2], bm[3], bi[3]);
        let (m_all, i_all) = merge_argmax_pair_zmm(m01, i01, m23, i23);
        for (m, ix) in spill_i64x8(m_all).into_iter().zip(spill_i64x8(i_all)) {
            let uix = ix as usize;
            if m > best_mag || (m == best_mag && uix < best_idx) {
                (best_mag, best_idx) = (m, uix);
            }
        }
    }
    let offset = blocks32.len() * 32;
    for (k, &v) in rem32.iter().enumerate() {
        let m = (v.to_bits() & (u64::MAX >> 1)) as i64;
        if m > best_mag {
            (best_mag, best_idx) = (m, offset + k);
        }
    }
    if best_mag >= INF_MAG_BITS_I64 {
        return find_first_non_finite_error(x);
    }
    Ok(Some(best_idx))
}

#[inline]
pub(super) fn try_axpy_avx512(alpha: f64, x: &[f64], y: &mut [f64]) -> bool {
    if x.len().min(y.len()) < ZMM_BLAS1_F64_MIN || !has_avx512() {
        return false;
    }
    // SAFETY: `has_avx512()` verified `avx512f,avx512dq,avx512vl,fma`; `y` exclusive, `x` shared.
    unsafe { axpy_avx512_fma(alpha, x, y) };
    true
}
#[inline]
pub(super) fn try_axpy_f32_to_f64_avx512(alpha: f64, x: &[f32], y: &mut [f64]) -> Option<bool> {
    if x.len().min(y.len()) < ZMM_BLAS1_F32_MIN || !has_avx512() {
        return None;
    }
    // SAFETY: `has_avx512()` verified `avx512f,avx512dq,avx512vl,fma`; `y` exclusive, `x` shared.
    Some(unsafe { axpy_f32_to_f64_avx512_impl(alpha, x, y) })
}
#[inline]
pub(super) fn try_scal_avx512(alpha: f64, x: &mut [f64]) -> bool {
    if x.len() < ZMM_BLAS1_F64_MIN || !has_avx512() {
        return false;
    }
    // SAFETY: `has_avx512()` verified `avx512f,avx512dq,avx512vl,fma`; `x` is exclusive.
    unsafe { scal_avx512_fma(alpha, x) };
    true
}
#[inline]
pub(super) fn try_xpby_checked_avx512(x: &[f64], beta: f64, y: &mut [f64]) -> Option<bool> {
    if x.len().min(y.len()) < ZMM_BLAS1_F64_MIN || !has_avx512() {
        return None;
    }
    // SAFETY: `has_avx512()` verified `avx512f,avx512dq,avx512vl,fma`; `y` exclusive, `x` shared.
    Some(unsafe { xpby_checked_avx512_impl(x, beta, y) })
}
#[inline]
pub(super) fn try_add_checked_avx512(dst: &mut [f64], a: &[f64], b: &[f64]) -> Option<bool> {
    if dst.len().min(a.len()).min(b.len()) < ZMM_BLAS1_F64_MIN || !has_avx512() {
        return None;
    }
    // SAFETY: `has_avx512()` verified `avx512f,avx512dq,avx512vl,fma`; `dst` exclusive.
    Some(unsafe { ternary_checked_avx512_impl::<OP_ADD>(dst, a, b) })
}
#[inline]
pub(super) fn try_sub_checked_avx512(dst: &mut [f64], a: &[f64], b: &[f64]) -> Option<bool> {
    if dst.len().min(a.len()).min(b.len()) < ZMM_BLAS1_F64_MIN || !has_avx512() {
        return None;
    }
    // SAFETY: `has_avx512()` verified `avx512f,avx512dq,avx512vl,fma`; `dst` exclusive.
    Some(unsafe { ternary_checked_avx512_impl::<OP_SUB>(dst, a, b) })
}
#[inline]
pub(super) fn try_checked_binary_in_place_avx512<const SUB: bool>(
    dst: &mut [f64],
    rhs: &[f64],
) -> Option<bool> {
    if dst.len().min(rhs.len()) < ZMM_BLAS1_F64_MIN || !has_avx512() {
        return None;
    }
    // SAFETY: `has_avx512()` verified `avx512f,avx512dq,avx512vl,fma`; `dst` exclusive, `rhs` shared.
    Some(unsafe { binary_in_place_checked_avx512_impl::<SUB>(dst, rhs) })
}
#[inline]
pub(super) fn try_scale_checked_avx512(dst: &mut [f64], alpha: f64, x: &[f64]) -> Option<bool> {
    if dst.len().min(x.len()) < ZMM_BLAS1_F64_MIN || !has_avx512() {
        return None;
    }
    // SAFETY: `has_avx512()` verified `avx512f,avx512dq,avx512vl,fma`; `dst` exclusive, `x` shared.
    Some(unsafe { scale_checked_avx512_impl(dst, alpha, x) })
}
#[inline]
pub(super) fn try_hadamard_checked_avx512(dst: &mut [f64], a: &[f64], b: &[f64]) -> Option<bool> {
    if dst.len().min(a.len()).min(b.len()) < ZMM_BLAS1_F64_MIN || !has_avx512() {
        return None;
    }
    // SAFETY: `has_avx512()` verified `avx512f,avx512dq,avx512vl,fma`; `dst` exclusive.
    Some(unsafe { ternary_checked_avx512_impl::<OP_MUL>(dst, a, b) })
}
#[inline]
pub(super) fn try_widen_f32_to_f64_avx512(src: &[f32], dst: &mut [f64]) -> bool {
    if src.len().min(dst.len()) < ZMM_BLAS1_F32_MIN || !has_avx512() {
        return false;
    }
    // SAFETY: `has_avx512()` verified `avx512f,avx512dq,avx512vl,fma`; `dst` exclusive, `src` shared.
    unsafe { widen_f32_to_f64_avx512_impl(src, dst) };
    true
}
#[inline]
pub(super) fn try_argmax_abs_avx512(x: &[f64]) -> Option<Result<Option<usize>>> {
    if x.len() < ZMM_BLAS1_F64_MIN || !has_avx512() {
        return None;
    }
    // SAFETY: `has_avx512()` verified `avx512f,avx512dq,avx512vl,fma`; `x` is a valid shared slice.
    Some(unsafe { argmax_abs_avx512_impl(x) })
}

// --- In-register 8 x 8 micro-tile transposes (`f64`, `f32`, fused `f32 -> f64`) ---

/// Bit-preserving in-register `8 x 8` transpose of eight `__m512d` columns into eight rows.
#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,fma")]
pub(super) fn transpose8_f64(c: [__m512d; 8]) -> [__m512d; 8] {
    let z = _mm512_setzero_pd();
    let (mut t, mut u, mut r) = ([z; 8], [z; 8], [z; 8]);
    for k in 0..4 {
        t[2 * k] = _mm512_unpacklo_pd(c[2 * k], c[2 * k + 1]);
        t[2 * k + 1] = _mm512_unpackhi_pd(c[2 * k], c[2 * k + 1]);
    }
    for k in 0..4 {
        let idx = (k & 2) * 2 + (k & 1);
        let (a, b) = (t[idx], t[idx + 2]);
        u[idx] = _mm512_shuffle_f64x2::<0x88>(a, b);
        u[idx + 2] = _mm512_shuffle_f64x2::<0xDD>(a, b);
    }
    for k in 0..4 {
        r[k] = _mm512_shuffle_f64x2::<0x88>(u[k], u[k + 4]);
        r[k + 4] = _mm512_shuffle_f64x2::<0xDD>(u[k], u[k + 4]);
    }
    r
}

#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,fma")]
fn transpose8_u32(c: [__m256i; 8]) -> [__m256i; 8] {
    let z = _mm256_setzero_si256();
    let (mut t, mut u, mut r) = ([z; 8], [z; 8], [z; 8]);
    for k in 0..4 {
        t[2 * k] = _mm256_unpacklo_epi32(c[2 * k], c[2 * k + 1]);
        t[2 * k + 1] = _mm256_unpackhi_epi32(c[2 * k], c[2 * k + 1]);
    }
    for k in 0..4 {
        let idx = (k & 2) * 2 + (k & 1);
        let (a, b) = (t[idx], t[idx + 2]);
        u[2 * k] = _mm256_unpacklo_epi64(a, b);
        u[2 * k + 1] = _mm256_unpackhi_epi64(a, b);
    }
    for k in 0..4 {
        r[k] = _mm256_permute2x128_si256::<0x20>(u[k], u[k + 4]);
        r[k + 4] = _mm256_permute2x128_si256::<0x31>(u[k], u[k + 4]);
    }
    r
}

macro_rules! tr8_rows {
    (f64, $s:expr, $ld:expr, $r:expr, $nc:expr, $d:expr) => {
        tr8_rows!(@go $s, $ld, $r, $nc, $d, _mm512_setzero_pd(), loadu_pd8, transpose8_f64, |o, v| storeu_pd8(o, v), |v| v)
    };
    (f32, $s:expr, $ld:expr, $r:expr, $nc:expr, $d:expr) => {
        tr8_rows!(@go $s, $ld, $r, $nc, $d, _mm256_setzero_si256(), loadu_f32x8_bits, transpose8_u32, |o, v| {
            // SAFETY: `o` is an exclusive `[f32; 8]` (32B provenance); unaligned store.
            unsafe { _mm256_storeu_si256(o.as_mut_ptr().cast::<__m256i>(), v) }
        }, |v| v)
    };
    (widen, $s:expr, $ld:expr, $r:expr, $nc:expr, $d:expr) => {
        tr8_rows!(@go $s, $ld, $r, $nc, $d, _mm256_setzero_si256(), loadu_f32x8_bits, transpose8_u32, |o, v| storeu_pd8(o, _mm512_cvtps_pd(_mm256_castsi256_ps(v))), f64::from)
    };
    (@go $s:expr, $ld:expr, $r:expr, $nc:expr, $d:expr, $z:expr, $ld8:ident, $tr:ident, |$o:ident, $tv:ident| $st:expr, $cv:expr) => {{
        let (mut d, body) = ($d.map(|row| row.as_chunks_mut::<8>()), $nc / 8 * 8);
        for c in (0..body).step_by(8) {
            let base = $r + c * $ld;
            let win = &$s[base..base + 7 * $ld + 8];
            let mut cols = [$z; 8];
            for (k, slot) in cols.iter_mut().enumerate() {
                let p = k * $ld;
                *slot = $ld8(&win[p..p + 8].as_chunks::<8>().0[0]);
            }
            for (dj, $tv) in d.iter_mut().zip($tr(cols)) {
                let $o = &mut dj.0[c / 8];
                $st;
            }
        }
        for (t, c) in (body..$nc).enumerate() {
            for (j, dj) in d.iter_mut().enumerate() {
                dj.1[t] = $cv($s[$r + c * $ld + j]);
            }
        }
    }};
}

#[cold]
#[inline(never)]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,fma")]
fn transpose_col_to_row_tail_avx512<T: Float, U: Float>(
    kind: u8,
    strip: &[T],
    ld: usize,
    (end, nrows, start, nc): (usize, usize, usize, usize),
    dst: &mut MatMut<'_, U>,
    convert: impl Fn(T) -> U + Copy,
) -> Result<()> {
    let has_tail4 = nrows - end >= 4;
    let rem_start = if has_tail4 { end + 4 } else { end };
    let rem = nrows - rem_start;
    if has_tail4 {
        let rows4 = dst
            .row_slices_4_mut(end, start, nc)
            .ok_or_else(super::err_tile_row_span)?;
        dispatch_strip_avx2::<4, T, U>(kind, &strip[end..], ld, nc, rows4);
    }
    if rem > 0 {
        let mut sub = dst.reborrow_mut().subcols_mut(start, nc)?;
        super::copy_rem_rows(strip, ld, (rem_start, rem), nc, &mut sub, convert)?;
    }
    Ok(())
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl,fma")]
fn transpose_col_to_row_avx512_impl<T: Float, U: Float>(
    src_data: &[T],
    ld: usize,
    dims: (usize, usize),
    dst: &mut MatMut<'_, U>,
    convert: impl Fn(T) -> U + Copy,
) -> Result<()> {
    let Some(kind) = super::tile_transpose_kind::<T, U>() else {
        return Ok(());
    };
    let ((nrows, ncols), end) = (dims, dims.0 / 8 * 8);
    for start in (0..ncols).step_by(128) {
        let (nc, strip) = ((ncols - start).min(128), &src_data[start * ld..]);
        for r in (0..end).step_by(8) {
            let rows = dst
                .row_slices_8_mut(r, start, nc)
                .ok_or_else(super::err_tile_row_span)?;
            match kind {
                0 => {
                    if let (Some(s), Some(d)) = (
                        cast_shared_slice::<T, f64>(strip),
                        cast_rows_mut::<8, U, f64>(rows),
                    ) {
                        tr8_rows!(f64, s, ld, r, nc, d);
                    }
                }
                1 => {
                    if let (Some(s), Some(d)) = (
                        cast_shared_slice::<T, f32>(strip),
                        cast_rows_mut::<8, U, f32>(rows),
                    ) {
                        tr8_rows!(f32, s, ld, r, nc, d);
                    }
                }
                _ => {
                    if let (Some(s), Some(d)) = (
                        cast_shared_slice::<T, f32>(strip),
                        cast_rows_mut::<8, U, f64>(rows),
                    ) {
                        tr8_rows!(widen, s, ld, r, nc, d);
                    }
                }
            }
        }
        if end < nrows {
            transpose_col_to_row_tail_avx512(
                kind,
                strip,
                ld,
                (end, nrows, start, nc),
                dst,
                convert,
            )?;
        }
    }
    Ok(())
}

/// Dispatched AVX-512 L1d-blocked `8 x 8` column-to-row tile transpose (`f64`, `f32`, `f32 -> f64`).
#[inline]
pub(super) fn try_transpose_col_to_row_avx512<T: Float, U: Float>(
    src_data: &[T],
    ld: usize,
    nrows: usize,
    ncols: usize,
    dst: &mut MatMut<'_, U>,
    convert: impl Fn(T) -> U + Copy,
) -> Option<Result<()>> {
    if nrows < 8 || ncols < 8 || !has_avx512() {
        return None;
    }
    let min_elems = if super::x86_avx512::cpuid_has_heavy_avx512_license() {
        ZMM_BLAS1_F64_MIN
    } else {
        64
    };
    if nrows.saturating_mul(ncols) < min_elems {
        return None;
    }
    super::tile_transpose_kind::<T, U>()?;
    // SAFETY: `has_avx512()` verified `avx512f,avx512dq,avx512vl,fma`; slices are bounds-checked.
    Some(unsafe { transpose_col_to_row_avx512_impl(src_data, ld, (nrows, ncols), dst, convert) })
}

// --- AVX-512 Level-2 BLAS (`m * n >= 512 && unit_stride_len >= 32`, 0-ULP order) ---

#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,fma")]
fn scale_or_zero_y(beta: f64, y: &mut [f64]) {
    if beta == 0.0 {
        y.fill(0.0);
    } else if beta != 1.0 {
        scal_avx512_fma(beta, y);
    }
}

#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,fma")]
fn commit_scalar_y(slot: &mut f64, dot: f64, alpha: f64, beta: f64) {
    *slot = if beta == 0.0 {
        alpha * dot
    } else if beta == 1.0 {
        alpha.mul_add(dot, *slot)
    } else {
        alpha.mul_add(dot, beta * *slot)
    };
}

#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,fma")]
fn splat4_pd8(s: [f64; 4]) -> [__m512d; 4] {
    [
        _mm512_set1_pd(s[0]),
        _mm512_set1_pd(s[1]),
        _mm512_set1_pd(s[2]),
        _mm512_set1_pd(s[3]),
    ]
}

#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,fma")]
fn dot_4way_avx512(a: &[f64], b: &[f64]) -> f64 {
    let n = a.len().min(b.len());
    let ((a4, ra), (b4, rb)) = (a[..n].as_chunks::<4>(), b[..n].as_chunks::<4>());
    let mut acc = _mm256_setzero_pd();
    for (va, vb) in a4.iter().zip(b4) {
        acc = _mm256_fmadd_pd(loadu_pd4(va), loadu_pd4(vb), acc);
    }
    let mut rem = 0.0_f64;
    for (&x, &y) in ra.iter().zip(rb) {
        rem = x.mul_add(y, rem);
    }
    hsum_pd4(acc) + rem
}

#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,fma")]
fn gemv_row_p<const P: usize>(ab: (f64, f64), y: &mut [f64], m: (&[f64], usize, usize), x: &[f64]) {
    let ((alpha, beta), (a_data, lda, i0), n) = (ab, m, x.len());
    let rows: [(&[f64], &[f64]); P] = std::array::from_fn(|p| {
        let (r0, r1) = ((i0 + 2 * p) * lda, (i0 + 2 * p + 1) * lda);
        (&a_data[r0..r0 + n], &a_data[r1..r1 + n])
    });
    let mut acc = [_mm512_setzero_pd(); P];
    let (x4, x_tail) = x.as_chunks::<4>();
    let r4 = rows.map(|(e, o)| (e.as_chunks::<4>().0, o.as_chunks::<4>().0));
    for (step, xc) in x4.iter().enumerate() {
        let x256 = loadu_pd4(xc);
        let xv = _mm512_insertf64x4::<1>(_mm512_castpd256_pd512(x256), x256);
        for (ap, rp) in acc.iter_mut().zip(&r4) {
            let e = _mm512_castpd256_pd512(loadu_pd4(&rp.0[step]));
            let pair = _mm512_insertf64x4::<1>(e, loadu_pd4(&rp.1[step]));
            *ap = _mm512_fmadd_pd(pair, xv, *ap);
        }
    }
    let full = x4.len() * 4;
    for (p, &ap) in acc.iter().enumerate() {
        let (mut t0, mut t1) = (0.0_f64, 0.0_f64);
        for (k, &xv) in x_tail.iter().enumerate() {
            t0 = rows[p].0[full + k].mul_add(xv, t0);
            t1 = rows[p].1[full + k].mul_add(xv, t1);
        }
        let d0 = hsum_pd4(_mm512_castpd512_pd256(ap)) + t0;
        let d1 = hsum_pd4(_mm512_extractf64x4_pd::<1>(ap)) + t1;
        commit_scalar_y(&mut y[2 * p], d0, alpha, beta);
        commit_scalar_y(&mut y[2 * p + 1], d1, alpha, beta);
    }
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl,fma")]
fn gemv_row_avx512_fma(ab: (f64, f64), y: &mut [f64], mat: (&[f64], usize), x: &[f64]) {
    let ((alpha, beta), (a_data, lda), n) = (ab, mat, x.len());
    if n == 0 || alpha == 0.0 {
        scale_or_zero_y(beta, y);
        return;
    }
    let mut i = 0_usize;
    while i + 8 <= y.len() {
        gemv_row_p::<4>(ab, &mut y[i..i + 8], (a_data, lda, i), x);
        i += 8;
    }
    if i + 4 <= y.len() {
        gemv_row_p::<2>(ab, &mut y[i..i + 4], (a_data, lda, i), x);
        i += 4;
    }
    for (r, yr) in y.iter_mut().enumerate().skip(i) {
        let d = dot_4way_avx512(&a_data[r * lda..r * lda + n], x);
        commit_scalar_y(yr, d, alpha, beta);
    }
}

#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,fma")]
fn axpy4_cols_avx512_fma(y: &mut [f64], cols: [&[f64]; 4], ax: [f64; 4]) {
    let v_ax = splat4_pd8(ax);
    let (y8, y_rem) = y.as_chunks_mut::<8>();
    let [c0, c1, c2, c3] = cols.map(|c| c.as_chunks::<8>());
    for (step, yd) in y8.iter_mut().enumerate() {
        let mut yv = loadu_pd8(yd);
        yv = _mm512_fmadd_pd(v_ax[0], loadu_pd8(&c0.0[step]), yv);
        yv = _mm512_fmadd_pd(v_ax[1], loadu_pd8(&c1.0[step]), yv);
        yv = _mm512_fmadd_pd(v_ax[2], loadu_pd8(&c2.0[step]), yv);
        yv = _mm512_fmadd_pd(v_ax[3], loadu_pd8(&c3.0[step]), yv);
        storeu_pd8(yd, yv);
    }
    for (i, yv) in y_rem.iter_mut().enumerate() {
        let acc = ax[2].mul_add(c2.1[i], ax[1].mul_add(c1.1[i], ax[0].mul_add(c0.1[i], *yv)));
        *yv = ax[3].mul_add(c3.1[i], acc);
    }
}

#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,fma")]
fn gemv_col_s<const V: usize>(ab: (f64, f64), y: &mut [f64], m: (&[f64], usize, usize), x: &[f64]) {
    let ((alpha, beta), (a_data, lda, i0)) = (ab, m);
    let (v_part, s_part) = y.split_at_mut(8 * V);
    let y_vecs = v_part.as_chunks_mut::<8>().0;
    let (mut acc, mut tail_buf) = ([_mm512_setzero_pd(); V], [0.0_f64; 7]);
    let tail = &mut tail_buf[..s_part.len()];
    if beta != 0.0 {
        let bv = _mm512_set1_pd(beta);
        for (a, yv) in acc.iter_mut().zip(y_vecs.iter()) {
            let v = loadu_pd8(yv);
            *a = if beta == 1.0 { v } else { _mm512_mul_pd(bv, v) };
        }
        for (t, &s) in tail.iter_mut().zip(s_part.iter()) {
            *t = if beta == 1.0 { s } else { beta * s };
        }
    }
    for (j, &xj) in x.iter().enumerate() {
        let axj = alpha * xj;
        if axj != 0.0 {
            let (b, av) = (j * lda + i0, _mm512_set1_pd(axj));
            let c8 = a_data[b..b + 8 * V].as_chunks::<8>().0;
            for (a, c) in acc.iter_mut().zip(c8) {
                *a = _mm512_fmadd_pd(av, loadu_pd8(c), *a);
            }
            let ct = &a_data[b + 8 * V..b + 8 * V + s_part.len()];
            for (t, &c) in tail.iter_mut().zip(ct) {
                *t = axj.mul_add(c, *t);
            }
        }
    }
    for (yv, a) in y_vecs.iter_mut().zip(acc) {
        storeu_pd8(yv, a);
    }
    s_part.copy_from_slice(tail);
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl,fma")]
fn gemv_col_avx512_fma(ab: (f64, f64), y: &mut [f64], mat: (&[f64], usize), m: usize, x: &[f64]) {
    let ((alpha, beta), (a_data, lda)) = (ab, mat);
    if alpha == 0.0 || x.is_empty() || m == 0 {
        scale_or_zero_y(beta, y);
        return;
    }
    if m <= 128 && lda <= 128 {
        let (y16, y_rem) = y[..m].as_chunks_mut::<16>();
        for (blk, strip) in y16.iter_mut().enumerate() {
            gemv_col_s::<2>(ab, strip, (a_data, lda, blk * 16), x);
        }
        if y_rem.len() >= 8 {
            gemv_col_s::<1>(ab, y_rem, (a_data, lda, y16.len() * 16), x);
        } else if !y_rem.is_empty() {
            gemv_col_s::<0>(ab, y_rem, (a_data, lda, y16.len() * 16), x);
        }
        return;
    }
    scale_or_zero_y(beta, y);
    let (n, mut j) = (x.len(), 0_usize);
    while j + 4 <= n {
        let ax = std::array::from_fn(|d| alpha * x[j + d]);
        let cols = std::array::from_fn(|d| &a_data[(j + d) * lda..(j + d) * lda + m]);
        if ax.iter().all(|&v| v != 0.0) {
            axpy4_cols_avx512_fma(y, cols, ax);
        } else {
            for (axk, ck) in ax.into_iter().zip(cols) {
                axpy_avx512_fma(axk, ck, y);
            }
        }
        j += 4;
    }
    for (k, &xk) in x[j..].iter().enumerate() {
        axpy_avx512_fma(alpha * xk, &a_data[(j + k) * lda..(j + k) * lda + m], y);
    }
}

#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,fma")]
fn fused_dot_axpy_1col_avx512(ax: f64, col: &[f64], x_tail: &[f64], y_tail: &mut [f64]) -> f64 {
    if ax == 0.0 {
        return dot_4way_avx512(col, x_tail);
    }
    let (ax_v, ax_v4, mut dot0) = (_mm512_set1_pd(ax), _mm256_set1_pd(ax), _mm256_setzero_pd());
    let ((c8, ct), (x8, xt)) = (col.as_chunks::<8>(), x_tail.as_chunks::<8>());
    let (y8, yt) = y_tail.as_chunks_mut::<8>();
    for ((cv, xv), yv) in c8.iter().zip(x8).zip(y8) {
        let (av, xvec) = (loadu_pd8(cv), loadu_pd8(xv));
        let r = _mm512_fmadd_pd(ax_v, av, loadu_pd8(yv));
        storeu_pd8(yv, r);
        let (al, xl) = (_mm512_castpd512_pd256(av), _mm512_castpd512_pd256(xvec));
        let (ah, xh) = (
            _mm512_extractf64x4_pd::<1>(av),
            _mm512_extractf64x4_pd::<1>(xvec),
        );
        dot0 = _mm256_fmadd_pd(ah, xh, _mm256_fmadd_pd(al, xl, dot0));
    }
    let ((c4, cr), (x4, xr)) = (ct.as_chunks::<4>(), xt.as_chunks::<4>());
    let (y4, yr) = yt.as_chunks_mut::<4>();
    for ((cv, xv), yv) in c4.iter().zip(x4).zip(y4) {
        let av = loadu_pd4(cv);
        let r = _mm256_fmadd_pd(ax_v4, av, loadu_pd4(yv));
        storeu_pd4(yv, r);
        dot0 = _mm256_fmadd_pd(av, loadu_pd4(xv), dot0);
    }
    let mut sum = 0.0_f64;
    for ((&av, &xv), yv) in cr.iter().zip(xr).zip(yr) {
        *yv = ax.mul_add(av, *yv);
        sum = av.mul_add(xv, sum);
    }
    hsum_pd4(dot0) + sum
}

#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,fma")]
fn finish_symv_dot<const C: usize>(acc: __m256d, a: &[f64; 4], x: &[f64; 4]) -> f64 {
    let mut lanes = [0.0_f64; 4];
    storeu_pd4(&mut lanes, acc);
    for i in 0..=C {
        lanes[i] = a[i].mul_add(x[i], lanes[i]);
    }
    let mut rem = 0.0_f64;
    for i in C + 1..4 {
        rem = a[i].mul_add(x[i], rem);
    }
    ((lanes[(C + 1) % 4] + lanes[(C + 2) % 4]) + (lanes[(C + 3) % 4] + lanes[C])) + rem
}

#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,fma")]
fn symv_lower_four_avx512(alpha: f64, y: &mut [f64], cols: [&[f64]; 4], x: &[f64], ax: [f64; 4]) {
    let (len, mid_end) = (x.len(), (x.len() / 4 - 1) * 4);
    let mut seed = [[0.0_f64; 4]; 4];
    for c in 0..4 {
        for i in c..4 {
            y[i] = ax[c].mul_add(cols[c][i], y[i]);
            if i > c {
                seed[c][i] = cols[c][i].mul_add(x[i], 0.0);
            }
        }
    }
    let [s0, s1, s2, _] = seed;
    let mut d = [
        loadu_pd4(&s0),
        loadu_pd4(&s1),
        loadu_pd4(&s2),
        _mm256_setzero_pd(),
    ];
    let s8 = splat4_pd8(ax);
    let (y8, y_rem4) = y[4..mid_end].as_chunks_mut::<8>();
    let (x8, x_rem4) = x[4..mid_end].as_chunks::<8>();
    let [c0, c1, c2, c3] = cols.map(|c| c[4..mid_end].as_chunks::<8>());
    for (step, yd) in y8.iter_mut().enumerate() {
        let xv = loadu_pd8(&x8[step]);
        let (x_lo, x_hi) = (_mm512_castpd512_pd256(xv), _mm512_extractf64x4_pd::<1>(xv));
        let mut yv = loadu_pd8(yd);
        let cs = [&c0.0[step], &c1.0[step], &c2.0[step], &c3.0[step]];
        for (k, ck) in cs.into_iter().enumerate() {
            let av = loadu_pd8(ck);
            yv = _mm512_fmadd_pd(s8[k], av, yv);
            let lo = _mm256_fmadd_pd(_mm512_castpd512_pd256(av), x_lo, d[k]);
            d[k] = _mm256_fmadd_pd(_mm512_extractf64x4_pd::<1>(av), x_hi, lo);
        }
        storeu_pd8(yd, yv);
    }
    if let Some(y_m4) = y_rem4.first_chunk_mut::<4>() {
        let (x_lo, mut y_lo) = (loadu_pd4(&x_rem4.as_chunks::<4>().0[0]), loadu_pd4(y_m4));
        for (k, rem_c) in [c0.1, c1.1, c2.1, c3.1].into_iter().enumerate() {
            let a_lo = loadu_pd4(&rem_c.as_chunks::<4>().0[0]);
            y_lo = _mm256_fmadd_pd(_mm256_set1_pd(ax[k]), a_lo, y_lo);
            d[k] = _mm256_fmadd_pd(a_lo, x_lo, d[k]);
        }
        storeu_pd4(y_m4, y_lo);
    }
    let y_last = &mut y[mid_end..len].as_chunks_mut::<4>().0[0];
    let x_last = &x[mid_end..len].as_chunks::<4>().0[0];
    let cl = cols.map(|c| &c[mid_end..len].as_chunks::<4>().0[0]);
    let mut yv = loadu_pd4(y_last);
    for (k, ck) in cl.iter().enumerate() {
        yv = _mm256_fmadd_pd(_mm256_set1_pd(ax[k]), loadu_pd4(ck), yv);
    }
    storeu_pd4(y_last, yv);
    y[0] = alpha.mul_add(finish_symv_dot::<0>(d[0], cl[0], x_last), y[0]);
    y[1] = alpha.mul_add(finish_symv_dot::<1>(d[1], cl[1], x_last), y[1]);
    y[2] = alpha.mul_add(finish_symv_dot::<2>(d[2], cl[2], x_last), y[2]);
    y[3] = alpha.mul_add(finish_symv_dot::<3>(d[3], cl[3], x_last), y[3]);
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl,fma")]
fn symv_col_avx512(ab: (f64, f64), y: &mut [f64], mat: (&[f64], usize), x: &[f64], cols: usize) {
    let ((alpha, beta), (a_data, lda), n) = (ab, mat, x.len());
    scale_or_zero_y(beta, y);
    if alpha == 0.0 || n == 0 {
        return;
    }
    let mut j = 0_usize;
    while j < cols {
        if cols - j >= 4 && n - j >= 64 && (n - j).is_multiple_of(4) {
            let ax = std::array::from_fn(|k| alpha * x[j + k]);
            if ax.iter().all(|&v| v != 0.0) {
                let c = std::array::from_fn(|k| &a_data[(j + k) * lda + j..(j + k) * lda + n]);
                symv_lower_four_avx512(alpha, &mut y[j..], c, &x[j..], ax);
                j += 4;
                continue;
            }
        }
        let (col, axj) = (&a_data[j * lda..j * lda + n], alpha * x[j]);
        y[j] = axj.mul_add(col[j], y[j]);
        if j + 1 < n {
            let (y_head, y_tail) = y.split_at_mut(j + 1);
            let d = fused_dot_axpy_1col_avx512(axj, &col[j + 1..n], &x[j + 1..n], y_tail);
            y_head[j] = alpha.mul_add(d, y_head[j]);
        }
        j += 1;
    }
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl,fma")]
fn symv_lower_row_avx512_fma(ab: (f64, f64), y: &mut [f64], mat: (&[f64], usize), x: &[f64]) {
    let ((alpha, beta), (a_data, lda), n) = (ab, mat, x.len());
    scale_or_zero_y(beta, y);
    if alpha == 0.0 || n == 0 {
        return;
    }
    for i in 0..n {
        let (row, xi, axi) = (&a_data[i * lda..i * lda + i + 1], x[i], alpha * x[i]);
        let dot_pre = fused_dot_axpy_1col_avx512(axi, &row[..i], &x[..i], &mut y[..i]);
        y[i] = alpha.mul_add(row[i].mul_add(xi, dot_pre), y[i]);
    }
}

#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,fma")]
fn ger4_slices_avx512_fma(vec: &[f64], cols: [&mut [f64]; 4], s: [f64; 4]) {
    let (vs, (v8, v_r)) = (splat4_pd8(s), vec.as_chunks::<8>());
    let [c0, c1, c2, c3] = cols.map(|c| c.as_chunks_mut::<8>());
    for (step, vv) in v8.iter().enumerate() {
        let xv = loadu_pd8(vv);
        let ds = [
            &mut c0.0[step],
            &mut c1.0[step],
            &mut c2.0[step],
            &mut c3.0[step],
        ];
        for (k, d) in ds.into_iter().enumerate() {
            let r = _mm512_fmadd_pd(vs[k], xv, loadu_pd8(d));
            storeu_pd8(d, r);
        }
    }
    for (p, &xv) in v_r.iter().enumerate() {
        (c0.1[p], c1.1[p]) = (s[0].mul_add(xv, c0.1[p]), s[1].mul_add(xv, c1.1[p]));
        (c2.1[p], c3.1[p]) = (s[2].mul_add(xv, c2.1[p]), s[3].mul_add(xv, c3.1[p]));
    }
}

#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,fma")]
fn ger_one(a: &mut MatMut<'_, f64>, sp: (bool, usize, usize), c: f64, v: &[f64]) -> bool {
    if c == 0.0 {
        return true;
    }
    let (col, i, u) = sp;
    let sl = if col {
        a.col_slice_mut(0, i, u)
    } else {
        a.row_slice_mut(i, 0, u)
    };
    let Some(sl) = sl else { return false };
    axpy_avx512_fma(c, v, sl);
    true
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl,fma")]
fn ger_avx512_fma(alpha: f64, x: &[f64], y: &[f64], a: &mut MatMut<'_, f64>) -> bool {
    let (m, n) = (a.nrows(), a.ncols());
    if m == 0 || n == 0 || alpha == 0.0 {
        return true;
    }
    let is_col = a.is_col_major() && (a.row_stride() == 1 || m == 1);
    if !is_col && !(a.is_row_major() && (a.col_stride() == 1 || n == 1)) {
        return false;
    }
    let (unit, outer, vec, coeffs) = if is_col { (m, n, x, y) } else { (n, m, y, x) };
    if unit < ZMM_BLAS2_UNIT_MIN {
        return false;
    }
    let mut k = 0_usize;
    while k + 4 <= outer {
        let s = std::array::from_fn(|d| alpha * coeffs[k + d]);
        let quad = if !s.iter().all(|&v| v != 0.0) {
            None
        } else if is_col {
            a.col_slices_4_mut(0, k, unit)
        } else {
            a.row_slices_4_mut(k, 0, unit)
        };
        if let Some(slices) = quad {
            ger4_slices_avx512_fma(vec, slices, s);
        } else {
            for (d, &sd) in s.iter().enumerate() {
                if !ger_one(a, (is_col, k + d, unit), sd, vec) {
                    return false;
                }
            }
        }
        k += 4;
    }
    for (off, &coeff) in coeffs[k..outer].iter().enumerate() {
        if !ger_one(a, (is_col, k + off, unit), alpha * coeff, vec) {
            return false;
        }
    }
    true
}

#[inline]
pub(crate) fn try_gemv_avx512(
    beta: f64,
    y: &mut [f64],
    alpha: f64,
    a: MatRef<'_, f64>,
    x: &[f64],
) -> bool {
    let (m, n) = (a.nrows(), a.ncols());
    if !has_avx512() || y.len() != m || x.len() != n || m.saturating_mul(n) < ZMM_BLAS2_ELEMS_MIN {
        return false;
    }
    if n >= ZMM_BLAS2_UNIT_MIN
        && let Some(mat) = a.try_strided_row_major()
    {
        // SAFETY: `has_avx512()` verified `avx512f,avx512dq,avx512vl,fma`; validated slices.
        unsafe { gemv_row_avx512_fma((alpha, beta), y, mat, x) };
        return true;
    }
    if m >= ZMM_BLAS2_UNIT_MIN
        && let Some(mat) = a.try_strided_col_major()
    {
        // SAFETY: `has_avx512()` verified `avx512f,avx512dq,avx512vl,fma`; validated slices.
        unsafe { gemv_col_avx512_fma((alpha, beta), y, mat, m, x) };
        return true;
    }
    false
}

#[inline]
pub(crate) fn try_symv_lower_avx512(
    beta: f64,
    y: &mut [f64],
    alpha: f64,
    a: MatRef<'_, f64>,
    x: &[f64],
) -> bool {
    let (n, cols) = (a.nrows(), a.ncols());
    let ok = has_avx512() && y.len() == n && x.len() == n && n >= ZMM_BLAS2_UNIT_MIN;
    if !ok || n.saturating_mul(cols) < ZMM_BLAS2_ELEMS_MIN {
        return false;
    }
    if let Some(mat) = a.try_strided_col_major() {
        // SAFETY: `has_avx512()` verified `avx512f,avx512dq,avx512vl,fma`; validated slices.
        unsafe { symv_col_avx512((alpha, beta), y, mat, x, cols) };
        return true;
    }
    if cols == n
        && let Some(mat) = a.try_strided_row_major()
    {
        // SAFETY: `has_avx512()` verified `avx512f,avx512dq,avx512vl,fma`; validated slices.
        unsafe { symv_lower_row_avx512_fma((alpha, beta), y, mat, x) };
        return true;
    }
    false
}

#[inline]
pub(crate) fn try_ger_avx512(alpha: f64, x: &[f64], y: &[f64], a: &mut MatMut<'_, f64>) -> bool {
    let (m, n) = (a.nrows(), a.ncols());
    if !has_avx512() || x.len() != m || y.len() != n || m.saturating_mul(n) < ZMM_BLAS2_ELEMS_MIN {
        return false;
    }
    // SAFETY: `has_avx512()` verified `avx512f,avx512dq,avx512vl,fma`; validated mutable view.
    unsafe { ger_avx512_fma(alpha, x, y, a) }
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl,fma")]
fn ordinary_lower_tri_avx512_impl(a: MatRef<'_, f64>) -> Option<bool> {
    let (n, neg767, mut flag) = (
        a.nrows(),
        _mm512_set1_epi64(-(767_i64 << 52)),
        _mm512_setzero_si512(),
    );
    let mut scan = |seg: &[f64]| {
        let (b8, tail) = seg.as_chunks::<8>();
        for c in b8 {
            flag = _mm512_or_si512(
                flag,
                _mm512_add_epi64(_mm512_castpd_si512(loadu_pd8(c)), neg767),
            );
        }
        tail.iter().all(|&v| ordinary(v))
    };
    let (data, stride, col_major) = if let Some((d, s)) = a.try_strided_col_major() {
        (d, s, true)
    } else if let Some((d, s)) = a.try_strided_row_major() {
        (d, s, false)
    } else {
        return None;
    };
    let seg_at = |k: usize| {
        if col_major {
            &data[k * stride + k..k * stride + n]
        } else {
            &data[k * stride..k * stride + k + 1]
        }
    };
    if !(0..n).all(|k| scan(seg_at(k))) {
        return Some(false);
    }
    let lo_hi = _mm256_or_si256(
        _mm512_castsi512_si256(flag),
        _mm512_extracti64x4_epi64::<1>(flag),
    );
    Some(
        _mm256_testz_si256(lo_hi, _mm256_set1_epi64x(0x600_i64 << 52)) != 0
            || (0..n).all(|k| seg_at(k).iter().all(|&v| ordinary(v))),
    )
}

#[inline]
pub(super) fn try_ordinary_lower_tri_avx512(a: MatRef<'_, f64>) -> Option<bool> {
    if a.is_empty() || a.nrows() != a.ncols() || !has_avx512() {
        return None;
    }
    // SAFETY: `has_avx512()` verified `avx512f,avx512dq,avx512vl,fma`; strictly reads `i >= j`.
    unsafe { ordinary_lower_tri_avx512_impl(a) }
}

#[cfg(test)]
mod tests {
    use linearspan_core::{Error, Mat, MatMut};

    use super::{
        OP_ADD, OP_MUL, OP_SUB, ZMM_BLAS1_F32_MIN, ZMM_BLAS1_F64_MIN, ZMM_BLAS2_ELEMS_MIN,
        ZMM_BLAS2_UNIT_MIN, argmax_abs_avx512_impl, asum_block_16_avx512, axpy_avx512_fma,
        axpy_f32_to_f64_avx512_impl, binary_in_place_checked_avx512_impl, dot_block_16_avx512,
        dot_f32_block_16_avx512, has_avx512, nrm2_block_16_avx512, ordinary_slice_avx512_impl,
        reduce_lanes_16_scalar, scal_avx512_fma, scale_checked_avx512_impl,
        slice_exp_lt_avx512_impl, slices_exp_lt2_avx512_impl, sum_block_16_avx512,
        sum_f32_to_f64_block_16_avx512, ternary_checked_avx512_impl, try_add_checked_avx512,
        try_all_finite_avx512, try_argmax_abs_avx512, try_axpy_avx512, try_axpy_f32_to_f64_avx512,
        try_checked_binary_in_place_avx512, try_gemv_avx512, try_ger_avx512,
        try_hadamard_checked_avx512, try_ordinary_slice_avx512, try_scal_avx512,
        try_scale_checked_avx512, try_slice_exp_lt_avx512, try_slices_exp_lt2_avx512,
        try_sub_checked_avx512, try_symv_lower_avx512, try_transpose_col_to_row_avx512,
        try_widen_f32_to_f64_avx512, try_xpby_checked_avx512, widen_f32_to_f64_avx512_impl,
        xpby_checked_avx512_impl,
    };
    use crate::products::ordinary;
    use crate::simd::{axpy_scalar_4way, dot_scalar_4way, scal_scalar_4way};

    const fn pow2(exp: i32) -> f64 {
        f64::from_bits(((1023 + exp) as u64) << 52)
    }

    fn test_lengths() -> &'static [usize] {
        if cfg!(miri) {
            &[0, 1, 7, 8, 15, 16, 17, 31, 32, 33, 65, 128, 129, 256, 257]
        } else {
            &[
                0, 1, 2, 3, 4, 7, 8, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129, 255, 256,
                257, 511, 512, 513, 527, 1024,
            ]
        }
    }

    fn assert_bits_eq(got: f64, want: f64, ctx: &str) {
        assert!(
            got.to_bits() == want.to_bits() || (got.is_nan() && want.is_nan()),
            "{ctx}: got={got:?} ({:#018x}), want={want:?} ({:#018x})",
            got.to_bits(),
            want.to_bits()
        );
    }

    #[test]
    fn tree16_block_reductions_match_scalar_zero_ulp_across_lengths_offsets_and_specials() {
        if !has_avx512() {
            return;
        }
        let lens = test_lengths();
        let max_n = *lens.last().unwrap();
        let raw_a: Vec<f64> = (0..max_n + 8)
            .map(|i| ((i * 19 + 5) % 97) as f64 * 0.125 - 6.0)
            .collect();
        let raw_b: Vec<f64> = (0..max_n + 8)
            .map(|i| ((i * 13 + 7) % 89) as f64 * 0.0625 - 2.75)
            .collect();
        let raw_af32: Vec<f32> = (0..max_n + 8)
            .map(|i| ((i * 11 + 3) % 67) as f32 * 0.25 - 8.25)
            .collect();
        let raw_bf32: Vec<f32> = (0..max_n + 8)
            .map(|i| ((i * 23 + 1) % 71) as f32 * 0.125 - 4.125)
            .collect();

        let offsets: &[usize] = if cfg!(miri) {
            &[0, 3, 7]
        } else {
            &[0, 1, 2, 3, 4, 5, 6, 7]
        };
        for &off in offsets {
            for &n in lens {
                let a = &raw_a[off..off + n];
                let b = &raw_b[off..off + n];
                let af = &raw_af32[off..off + n];
                let bf = &raw_bf32[off..off + n];

                let mut s_dot = [0.0_f64; 16];
                let mut m_dot = [0.0_f64; 16];
                let mut s_sum = [0.0_f64; 16];
                let mut s_asum = [0.0_f64; 16];
                let mut s_nrm2 = [0.0_f64; 16];
                let mut or_ref = 0_u64;
                let mut s_df32 = [0.0_f64; 16];
                let mut s_sf32 = [0.0_f64; 16];
                for i in 0..n {
                    let l = i % 16;
                    s_dot[l] = a[i].mul_add(b[i], s_dot[l]);
                    m_dot[l] += (a[i] * b[i]).abs();
                    s_sum[l] += a[i];
                    s_asum[l] += a[i].abs();
                    s_nrm2[l] = a[i].mul_add(a[i], s_nrm2[l]);
                    or_ref |= a[i].to_bits();
                    s_df32[l] = f64::from(af[i]).mul_add(f64::from(bf[i]), s_df32[l]);
                    s_sf32[l] += f64::from(af[i]);
                }

                let (gd, gm) = dot_block_16_avx512(a, b).unwrap();
                assert_eq!(gd.to_bits(), reduce_lanes_16_scalar(s_dot).to_bits());
                assert_eq!(gm.to_bits(), reduce_lanes_16_scalar(m_dot).to_bits());
                assert_eq!(
                    sum_block_16_avx512(a).unwrap().to_bits(),
                    reduce_lanes_16_scalar(s_sum).to_bits()
                );
                assert_eq!(
                    asum_block_16_avx512(a).unwrap().to_bits(),
                    reduce_lanes_16_scalar(s_asum).to_bits()
                );
                let (gn, gor) = nrm2_block_16_avx512(a).unwrap();
                assert_eq!(gn.to_bits(), reduce_lanes_16_scalar(s_nrm2).to_bits());
                assert_eq!(gor, or_ref);
                assert_eq!(
                    dot_f32_block_16_avx512(af, bf).unwrap().to_bits(),
                    reduce_lanes_16_scalar(s_df32).to_bits()
                );
                assert_eq!(
                    sum_f32_to_f64_block_16_avx512(af).unwrap().to_bits(),
                    reduce_lanes_16_scalar(s_sf32).to_bits()
                );
            }
        }

        // IEEE-754 specials: ±0.0, subnormals, 2^-450, 2^450, ±Inf, quiet NaN payloads.
        let qnan = f64::from_bits(0x7ff8_0000_0000_0421);
        let qnan32 = f32::from_bits(0x7fc0_0123);
        let all_neg_zero = [-0.0_f64; 37];
        assert_eq!(sum_block_16_avx512(&all_neg_zero).unwrap().to_bits(), 0);
        assert_eq!(asum_block_16_avx512(&all_neg_zero).unwrap().to_bits(), 0);
        assert_eq!(nrm2_block_16_avx512(&all_neg_zero).unwrap().0.to_bits(), 0);
        assert_eq!(nrm2_block_16_avx512(&all_neg_zero).unwrap().1 << 1, 0);

        let specials = [
            -0.0,
            0.0,
            f64::from_bits(1),
            -f64::from_bits(3),
            pow2(-450),
            -pow2(-450),
            pow2(450),
            -pow2(450),
            1.5,
            -2.25,
        ];
        let x_sp: Vec<f64> = specials.iter().copied().cycle().take(51).collect();
        let y_sp: Vec<f64> = specials.iter().copied().rev().cycle().take(51).collect();
        let mut s_nrm = [0.0_f64; 16];
        let mut or_sp = 0_u64;
        for (i, &v) in x_sp.iter().enumerate() {
            s_nrm[i % 16] = v.mul_add(v, s_nrm[i % 16]);
            or_sp |= v.to_bits();
        }
        let (gn, gor) = nrm2_block_16_avx512(&x_sp).unwrap();
        assert_eq!(gn.to_bits(), reduce_lanes_16_scalar(s_nrm).to_bits());
        assert_eq!(gor, or_sp);
        let (gd, gm) = dot_block_16_avx512(&x_sp, &y_sp).unwrap();
        assert!(gd.is_finite() && gm.is_finite());

        let mut bad = vec![1.0_f64; 35];
        bad[19] = f64::INFINITY;
        assert_eq!(sum_block_16_avx512(&bad).unwrap(), f64::INFINITY);
        bad[19] = qnan;
        assert!(sum_block_16_avx512(&bad).unwrap().is_nan());

        let sp32 = [
            -0.0_f32,
            0.0_f32,
            f32::from_bits(1),
            -f32::from_bits(3),
            f32::MAX,
            -f32::MAX,
        ];
        let af_sp: Vec<f32> = sp32.iter().copied().cycle().take(39).collect();
        let bf_sp: Vec<f32> = sp32.iter().copied().rev().cycle().take(39).collect();
        let mut s32 = [0.0_f64; 16];
        let mut d32 = [0.0_f64; 16];
        for (i, (&u, &v)) in af_sp.iter().zip(&bf_sp).enumerate() {
            s32[i % 16] += f64::from(u);
            d32[i % 16] += f64::from(u) * f64::from(v);
        }
        assert_eq!(
            sum_f32_to_f64_block_16_avx512(&af_sp).unwrap().to_bits(),
            reduce_lanes_16_scalar(s32).to_bits()
        );
        assert_eq!(
            dot_f32_block_16_avx512(&af_sp, &bf_sp).unwrap().to_bits(),
            reduce_lanes_16_scalar(d32).to_bits()
        );
        let mut bad32 = vec![1.0_f32; 35];
        bad32[17] = qnan32;
        assert!(sum_f32_to_f64_block_16_avx512(&bad32).unwrap().is_nan());
    }

    #[test]
    fn blas1_vector_ops_scans_and_fail_closed_match_scalar_zero_ulp() {
        if !has_avx512() {
            return;
        }
        let lens = test_lengths();
        let max_n = *lens.last().unwrap();
        let raw_a: Vec<f64> = (0..max_n + 8).map(|i| (i as f64) * 0.375 - 5.25).collect();
        let raw_b: Vec<f64> = (0..max_n + 8).map(|i| 3.5 - (i as f64) * 0.125).collect();
        let raw_f32: Vec<f32> = (0..max_n + 8).map(|i| (i as f32) * 0.25 - 4.5).collect();

        let offsets: &[usize] = if cfg!(miri) {
            &[0, 3, 7]
        } else {
            &[0, 1, 2, 3, 4, 5, 6, 7]
        };
        for &off in offsets {
            for &n in lens {
                let a = &raw_a[off..off + n];
                let b = &raw_b[off..off + n];
                let af = &raw_f32[off..off + n];
                let mut dst_buf = vec![f64::NAN; n + 8];
                let dst = &mut dst_buf[off..off + n];

                let mut y_axpy = b.to_vec();
                let mut y_ref = b.to_vec();
                // SAFETY: `has_avx512()` verified above.
                unsafe { axpy_avx512_fma(-1.75, a, &mut y_axpy) };
                axpy_scalar_4way(-1.75, a, &mut y_ref);
                for i in 0..n {
                    assert_eq!(y_axpy[i].to_bits(), y_ref[i].to_bits());
                }

                // SAFETY: `has_avx512()` verified above.
                unsafe { scal_avx512_fma(2.25, &mut y_axpy) };
                scal_scalar_4way(2.25, &mut y_ref);
                for i in 0..n {
                    assert_eq!(y_axpy[i].to_bits(), y_ref[i].to_bits());
                }

                // SAFETY: `has_avx512()` verified above.
                assert!(unsafe { ternary_checked_avx512_impl::<OP_ADD>(dst, a, b) });
                for i in 0..n {
                    assert_eq!(dst[i].to_bits(), (a[i] + b[i]).to_bits());
                }
                // SAFETY: `has_avx512()` verified above.
                assert!(unsafe { ternary_checked_avx512_impl::<OP_SUB>(dst, a, b) });
                for i in 0..n {
                    assert_eq!(dst[i].to_bits(), (a[i] - b[i]).to_bits());
                }
                // SAFETY: `has_avx512()` verified above.
                assert!(unsafe { ternary_checked_avx512_impl::<OP_MUL>(dst, a, b) });
                for i in 0..n {
                    assert_eq!(dst[i].to_bits(), (a[i] * b[i]).to_bits());
                }

                let mut ip = a.to_vec();
                // SAFETY: `has_avx512()` verified above.
                assert!(unsafe { binary_in_place_checked_avx512_impl::<false>(&mut ip, b) });
                for i in 0..n {
                    assert_eq!(ip[i].to_bits(), (a[i] + b[i]).to_bits());
                }
                // SAFETY: `has_avx512()` verified above.
                assert!(unsafe { binary_in_place_checked_avx512_impl::<true>(&mut ip, b) });
                for i in 0..n {
                    assert_eq!(ip[i].to_bits(), ((a[i] + b[i]) - b[i]).to_bits());
                }

                // SAFETY: `has_avx512()` verified above.
                assert!(unsafe { scale_checked_avx512_impl(dst, -1.625, a) });
                for i in 0..n {
                    assert_eq!(dst[i].to_bits(), (-1.625 * a[i]).to_bits());
                }

                let mut yp = b.to_vec();
                // SAFETY: `has_avx512()` verified above.
                assert!(unsafe { xpby_checked_avx512_impl(a, -0.625, &mut yp) });
                for i in 0..n {
                    assert_eq!(yp[i].to_bits(), (-0.625_f64).mul_add(b[i], a[i]).to_bits());
                }

                let mut yf = b.to_vec();
                // SAFETY: `has_avx512()` verified above.
                assert!(unsafe { axpy_f32_to_f64_avx512_impl(1.375, af, &mut yf) });
                for i in 0..n {
                    assert_eq!(
                        yf[i].to_bits(),
                        1.375_f64.mul_add(f64::from(af[i]), b[i]).to_bits()
                    );
                }

                // SAFETY: `has_avx512()` verified above.
                unsafe { widen_f32_to_f64_avx512_impl(af, dst) };
                for i in 0..n {
                    assert_eq!(dst[i].to_bits(), f64::from(af[i]).to_bits());
                }

                let mut y_t = b.to_vec();
                assert_eq!(try_axpy_avx512(-1.75, a, &mut y_t), n >= ZMM_BLAS1_F64_MIN);
                assert_eq!(try_scal_avx512(2.25, &mut y_t), n >= ZMM_BLAS1_F64_MIN);
                assert_eq!(
                    try_add_checked_avx512(dst, a, b),
                    (n >= ZMM_BLAS1_F64_MIN).then_some(true)
                );
                assert_eq!(
                    try_sub_checked_avx512(dst, a, b),
                    (n >= ZMM_BLAS1_F64_MIN).then_some(true)
                );
                assert_eq!(
                    try_checked_binary_in_place_avx512::<false>(&mut y_t, a),
                    (n >= ZMM_BLAS1_F64_MIN).then_some(true)
                );
                assert_eq!(
                    try_scale_checked_avx512(dst, -1.625, a),
                    (n >= ZMM_BLAS1_F64_MIN).then_some(true)
                );
                assert_eq!(
                    try_hadamard_checked_avx512(dst, a, b),
                    (n >= ZMM_BLAS1_F64_MIN).then_some(true)
                );
                let mut yp2 = b.to_vec();
                assert_eq!(
                    try_xpby_checked_avx512(a, -0.625, &mut yp2),
                    (n >= ZMM_BLAS1_F64_MIN).then_some(true)
                );
                let mut yf2 = b.to_vec();
                assert_eq!(
                    try_axpy_f32_to_f64_avx512(1.375, af, &mut yf2),
                    (n >= ZMM_BLAS1_F32_MIN).then_some(true)
                );
                assert_eq!(try_widen_f32_to_f64_avx512(af, dst), n >= ZMM_BLAS1_F32_MIN);
            }
        }

        // Fail-closed rollback (destination bitwise untouched) on overflow / Inf / NaN.
        let sentinel = f64::from_bits(0x7ff8_0000_0000_0555);
        let n_big = ZMM_BLAS1_F32_MIN + 7;
        let mut a = vec![1.0_f64; n_big];
        let mut b = vec![2.0_f64; n_big];
        let mut af = vec![1.5_f32; n_big];
        let mut dst = vec![sentinel; n_big];
        a[n_big - 1] = f64::MAX;
        assert_eq!(try_add_checked_avx512(&mut dst, &a, &b), Some(false));
        assert!(dst.iter().all(|v| v.to_bits() == sentinel.to_bits()));
        assert_eq!(try_sub_checked_avx512(&mut dst, &a, &b), Some(false));
        assert!(dst.iter().all(|v| v.to_bits() == sentinel.to_bits()));
        assert_eq!(try_scale_checked_avx512(&mut dst, 2.0, &a), Some(false));
        assert!(dst.iter().all(|v| v.to_bits() == sentinel.to_bits()));
        assert_eq!(try_hadamard_checked_avx512(&mut dst, &a, &b), Some(false));
        assert!(dst.iter().all(|v| v.to_bits() == sentinel.to_bits()));
        let saved_b = b.clone();
        assert_eq!(try_xpby_checked_avx512(&a, 2.0, &mut b), Some(false));
        assert_eq!(b, saved_b);

        af[n_big - 5] = f32::INFINITY;
        assert_eq!(try_axpy_f32_to_f64_avx512(1.5, &af, &mut b), Some(false));
        assert_eq!(b, saved_b);
        af[n_big - 5] = 1.0;
        b[3] = f64::MAX;
        let saved_b2 = b.clone();
        assert_eq!(try_axpy_f32_to_f64_avx512(1.5, &af, &mut b), Some(false));
        assert_eq!(b, saved_b2);
        b[3] = 2.0;
        assert_eq!(
            try_axpy_f32_to_f64_avx512(pow2(900), &af, &mut b),
            Some(false)
        );

        for &len in &[1_usize, 7, 8, 31, 32, 33, 127, 128, 129, 257] {
            let mut s = vec![0.5 * f64::MAX; len];
            // SAFETY: `has_avx512()` verified above.
            assert!(unsafe { slice_exp_lt_avx512_impl(&s, 2046) });
            // SAFETY: `has_avx512()` verified above.
            assert!(!unsafe { slice_exp_lt_avx512_impl(&s, 2045) });
            assert_eq!(
                try_slice_exp_lt_avx512(&s, 2046),
                (len >= ZMM_BLAS1_F64_MIN).then_some(true)
            );
            assert_eq!(
                try_all_finite_avx512(&s),
                (len >= ZMM_BLAS1_F64_MIN).then_some(true)
            );
            s[len - 1] = f64::from_bits(0x7ff0_0000_0000_0001);
            // SAFETY: `has_avx512()` verified above.
            assert!(!unsafe { slice_exp_lt_avx512_impl(&s, 2047) });
            let z = vec![-0.0_f64; len];
            // SAFETY: `has_avx512()` verified above.
            assert!(!unsafe { slices_exp_lt2_avx512_impl(&s, 2047, &z, 2046) });
            s[len - 1] = -0.0;
            assert_eq!(
                try_slices_exp_lt2_avx512(&s, 2046, &z, 2046),
                (len >= ZMM_BLAS1_F64_MIN).then_some(true)
            );

            let mut ord = vec![1.5_f64; len];
            ord[0] = -0.0;
            if len > 2 {
                ord[len / 2] = pow2(-279);
                ord[len - 1] = pow2(279);
            }
            // SAFETY: `has_avx512()` verified above.
            let got_ord = unsafe { ordinary_slice_avx512_impl(&ord) };
            assert_eq!(got_ord, ord.iter().all(|&v| ordinary(v)));
            assert_eq!(
                try_ordinary_slice_avx512(&ord),
                (len >= ZMM_BLAS1_F64_MIN).then_some(true)
            );
            ord[len - 1] = pow2(280);
            // SAFETY: `has_avx512()` verified above.
            assert!(!unsafe { ordinary_slice_avx512_impl(&ord) });
            ord[len - 1] = f64::from_bits(1);
            // SAFETY: `has_avx512()` verified above.
            assert!(!unsafe { ordinary_slice_avx512_impl(&ord) });
        }

        let mut tied = vec![1.0_f64; 167];
        tied[7] = -12.5;
        tied[39] = 12.5;
        tied[103] = -12.5;
        tied[166] = 12.5;
        assert_eq!(try_argmax_abs_avx512(&tied).unwrap().unwrap(), Some(7));
        assert_eq!(try_argmax_abs_avx512(&tied[..ZMM_BLAS1_F64_MIN - 1]), None);
        // SAFETY: `has_avx512()` verified above.
        let got_tied = unsafe { argmax_abs_avx512_impl(&tied[..39]) }.unwrap();
        assert_eq!(got_tied, Some(7));

        let mut bad_x = vec![1.0_f64; 140];
        bad_x[5] = f64::NEG_INFINITY;
        bad_x[101] = f64::NAN;
        assert!(matches!(
            try_argmax_abs_avx512(&bad_x).unwrap(),
            Err(Error::NonFiniteInput { ref name, index: 5 }) if name == "x"
        ));
    }

    #[test]
    fn transpose8_f64_f32_and_widening_preserve_payloads_and_guards() {
        if !has_avx512() {
            return;
        }
        let shapes: &[(usize, usize)] = if cfg!(miri) {
            &[(11, 13), (12, 12), (15, 11)]
        } else {
            &[
                (8, 16),
                (9, 15),
                (12, 20),
                (15, 137),
                (16, 17),
                (19, 131),
                (63, 16),
            ]
        };
        for &(m, n) in shapes {
            let (ld, rs) = (m + 3, n + 5);
            let snan32 = f32::from_bits(0x7f80_0123);
            let qnan64 = f64::from_bits(0x7ff8_0000_0000_0777);
            let guard32 = f32::from_bits(0x7fc0_5555);
            let guard64 = f64::from_bits(0x7ff8_0000_0000_0888);

            let mut src64 = vec![f64::NAN; (n - 1) * ld + m];
            let mut src32 = vec![f32::NAN; (n - 1) * ld + m];
            for c in 0..n {
                for r in 0..m {
                    src64[r + c * ld] = if (r, c) == (3, 5) || (r, c) == (m - 1, n - 1) {
                        qnan64
                    } else if (r + c).is_multiple_of(11) {
                        -0.0
                    } else {
                        (r * 13 + c) as f64 - 7.5
                    };
                    src32[r + c * ld] = if (r, c) == (3, 5) || (r, c) == (m - 1, n - 1) {
                        snan32
                    } else if (r + c).is_multiple_of(11) {
                        -0.0
                    } else {
                        (r * 7 + c) as f32 - 3.25
                    };
                }
            }

            let mut out64 = vec![guard64; (m - 1) * rs + n];
            {
                let mut dst = MatMut::from_strided_slice_mut(&mut out64, m, n, rs, 1).unwrap();
                try_transpose_col_to_row_avx512(&src64, ld, m, n, &mut dst, |v| v)
                    .unwrap()
                    .unwrap();
            }
            for r in 0..m {
                for c in 0..n {
                    assert_eq!(out64[r * rs + c].to_bits(), src64[r + c * ld].to_bits());
                }
                if r + 1 < m {
                    assert_eq!(out64[r * rs + n].to_bits(), guard64.to_bits());
                }
            }

            let mut out32 = vec![guard32; (m - 1) * rs + n];
            {
                let mut dst = MatMut::from_strided_slice_mut(&mut out32, m, n, rs, 1).unwrap();
                try_transpose_col_to_row_avx512(&src32, ld, m, n, &mut dst, |v| v)
                    .unwrap()
                    .unwrap();
            }
            for r in 0..m {
                for c in 0..n {
                    assert_eq!(out32[r * rs + c].to_bits(), src32[r + c * ld].to_bits());
                }
                if r + 1 < m {
                    assert_eq!(out32[r * rs + n].to_bits(), guard32.to_bits());
                }
            }

            let mut out_w = vec![guard64; (m - 1) * rs + n];
            {
                let mut dst = MatMut::from_strided_slice_mut(&mut out_w, m, n, rs, 1).unwrap();
                try_transpose_col_to_row_avx512(&src32, ld, m, n, &mut dst, f64::from)
                    .unwrap()
                    .unwrap();
            }
            for r in 0..m {
                for c in 0..n {
                    assert_bits_eq(out_w[r * rs + c], f64::from(src32[r + c * ld]), "widen tr");
                }
                if r + 1 < m {
                    assert_eq!(out_w[r * rs + n].to_bits(), guard64.to_bits());
                }
            }
        }
    }

    #[test]
    fn transpose_avx512_zmm_gate_and_pow2_stride_tails_match_scalar() {
        if !has_avx512() {
            return;
        }
        let guard32 = f32::from_bits(0x7fc0_5555);
        let guard64 = f64::from_bits(0x7ff8_0000_0000_0888);

        // Heavy-P2 CPUs keep the 128-element ZMM gate; zero-downclock AVX-512 CPUs unlock
        // single 8x8 ZMM tiles (>= 64 elements). Both paths match scalar to 0 ULP.
        let expect_avx512 = !super::super::x86_avx512::cpuid_has_heavy_avx512_license();
        let small_shapes: &[(usize, usize)] = if cfg!(miri) {
            &[(8, 8), (8, 12)]
        } else {
            &[(8, 8), (8, 12), (8, 15)]
        };
        for &(m, n) in small_shapes {
            let (ld, rs) = (m + 3, n + 5);
            let mut src64 = vec![f64::NAN; (n - 1) * ld + m];
            let mut src32 = vec![f32::NAN; (n - 1) * ld + m];
            for c in 0..n {
                for r in 0..m {
                    src64[r + c * ld] = (r * 17 + c) as f64 * 0.25 - 4.0;
                    src32[r + c * ld] = (r * 11 + c) as f32 * 0.5 - 2.25;
                }
            }

            let mut out64 = vec![guard64; (m - 1) * rs + n];
            {
                let mut dst = MatMut::from_strided_slice_mut(&mut out64, m, n, rs, 1).unwrap();
                let res = try_transpose_col_to_row_avx512(&src64, ld, m, n, &mut dst, |v| v);
                if expect_avx512 {
                    res.unwrap().unwrap();
                } else {
                    assert!(res.is_none());
                    crate::simd::try_transpose_col_to_row_simd(&src64, ld, m, n, &mut dst, |v| v)
                        .unwrap()
                        .unwrap();
                }
            }
            for r in 0..m {
                for c in 0..n {
                    assert_eq!(out64[r * rs + c].to_bits(), src64[r + c * ld].to_bits());
                }
                if r + 1 < m {
                    assert_eq!(out64[r * rs + n].to_bits(), guard64.to_bits());
                }
            }

            let mut out32 = vec![guard32; (m - 1) * rs + n];
            {
                let mut dst = MatMut::from_strided_slice_mut(&mut out32, m, n, rs, 1).unwrap();
                let res = try_transpose_col_to_row_avx512(&src32, ld, m, n, &mut dst, |v| v);
                if expect_avx512 {
                    res.unwrap().unwrap();
                } else {
                    assert!(res.is_none());
                    crate::simd::try_transpose_col_to_row_simd(&src32, ld, m, n, &mut dst, |v| v)
                        .unwrap()
                        .unwrap();
                }
            }
            for r in 0..m {
                for c in 0..n {
                    assert_eq!(out32[r * rs + c].to_bits(), src32[r + c * ld].to_bits());
                }
                if r + 1 < m {
                    assert_eq!(out32[r * rs + n].to_bits(), guard32.to_bits());
                }
            }

            let mut out_w = vec![guard64; (m - 1) * rs + n];
            {
                let mut dst = MatMut::from_strided_slice_mut(&mut out_w, m, n, rs, 1).unwrap();
                let res = try_transpose_col_to_row_avx512(&src32, ld, m, n, &mut dst, f64::from);
                if expect_avx512 {
                    res.unwrap().unwrap();
                } else {
                    assert!(res.is_none());
                    crate::simd::try_transpose_col_to_row_simd(
                        &src32,
                        ld,
                        m,
                        n,
                        &mut dst,
                        f64::from,
                    )
                    .unwrap()
                    .unwrap();
                }
            }
            for r in 0..m {
                for c in 0..n {
                    assert_bits_eq(
                        out_w[r * rs + c],
                        f64::from(src32[r + c * ld]),
                        "small widen",
                    );
                }
                if r + 1 < m {
                    assert_eq!(out_w[r * rs + n].to_bits(), guard64.to_bits());
                }
            }
        }

        // Power-of-two column stride ld = 65536 (64 under Miri) with tail rows {12, 13, 15}.
        let ld = if cfg!(miri) { 64 } else { 65_536 };
        let ncols = if cfg!(miri) { 13 } else { 17 };
        let rs = ncols + 3;
        let qnan64 = f64::from_bits(0x7ff8_0000_0000_0911);
        let snan32 = f32::from_bits(0x7f80_0456);
        for nrows in [12_usize, 13, 15] {
            let len = (ncols - 1) * ld + nrows;
            let mut src64 = vec![f64::NAN; len];
            let mut src32 = vec![f32::NAN; len];
            for c in 0..ncols {
                for r in 0..nrows {
                    src64[r + c * ld] = if (r, c) == (nrows - 1, ncols - 1) {
                        qnan64
                    } else if (r + c).is_multiple_of(9) {
                        f64::from_bits(1)
                    } else {
                        (r * 23 + c * 5) as f64 * 0.125 - 6.5
                    };
                    src32[r + c * ld] = if (r, c) == (nrows - 1, ncols - 1) {
                        snan32
                    } else if (r + c).is_multiple_of(9) {
                        f32::from_bits(1)
                    } else {
                        (r * 13 + c * 3) as f32 * 0.25 - 3.75
                    };
                }
            }

            let mut out64 = vec![guard64; (nrows - 1) * rs + ncols];
            {
                let mut dst =
                    MatMut::from_strided_slice_mut(&mut out64, nrows, ncols, rs, 1).unwrap();
                try_transpose_col_to_row_avx512(&src64, ld, nrows, ncols, &mut dst, |v| v)
                    .unwrap()
                    .unwrap();
            }
            for r in 0..nrows {
                for c in 0..ncols {
                    assert_eq!(out64[r * rs + c].to_bits(), src64[r + c * ld].to_bits());
                }
                if r + 1 < nrows {
                    assert_eq!(out64[r * rs + ncols].to_bits(), guard64.to_bits());
                }
            }

            let mut out32 = vec![guard32; (nrows - 1) * rs + ncols];
            {
                let mut dst =
                    MatMut::from_strided_slice_mut(&mut out32, nrows, ncols, rs, 1).unwrap();
                try_transpose_col_to_row_avx512(&src32, ld, nrows, ncols, &mut dst, |v| v)
                    .unwrap()
                    .unwrap();
            }
            for r in 0..nrows {
                for c in 0..ncols {
                    assert_eq!(out32[r * rs + c].to_bits(), src32[r + c * ld].to_bits());
                }
                if r + 1 < nrows {
                    assert_eq!(out32[r * rs + ncols].to_bits(), guard32.to_bits());
                }
            }

            let mut out_w = vec![guard64; (nrows - 1) * rs + ncols];
            {
                let mut dst =
                    MatMut::from_strided_slice_mut(&mut out_w, nrows, ncols, rs, 1).unwrap();
                try_transpose_col_to_row_avx512(&src32, ld, nrows, ncols, &mut dst, f64::from)
                    .unwrap()
                    .unwrap();
            }
            for r in 0..nrows {
                for c in 0..ncols {
                    assert_bits_eq(
                        out_w[r * rs + c],
                        f64::from(src32[r + c * ld]),
                        "pow2 widen",
                    );
                }
                if r + 1 < nrows {
                    assert_eq!(out_w[r * rs + ncols].to_bits(), guard64.to_bits());
                }
            }
        }
    }

    #[test]
    fn blas2_gemv_symv_and_ger_match_scalar_zero_ulp_across_layouts_and_crossovers() {
        if !has_avx512() {
            return;
        }
        let small = Mat::from_fn(15, 31, |i, j| (i + j) as f64);
        let mut y_small = vec![0.0_f64; 15];
        let x_small = vec![1.0_f64; 31];
        assert!(!try_gemv_avx512(
            0.0,
            &mut y_small,
            1.0,
            small.as_ref(),
            &x_small
        ));
        let mut small_mut = small.clone();
        assert!(!try_ger_avx512(
            1.0,
            &y_small,
            &x_small,
            &mut small_mut.as_mut()
        ));
        let sym_small = Mat::from_fn(31, 31, |i, j| (i + j) as f64);
        assert!(!try_symv_lower_avx512(
            0.0,
            &mut [0.0; 31],
            1.0,
            sym_small.as_ref(),
            &[1.0; 31]
        ));

        let shapes: &[(usize, usize)] = if cfg!(miri) {
            &[(32, 33), (17, 35)]
        } else {
            &[(16, 32), (17, 35), (32, 32), (33, 37), (65, 41), (131, 33)]
        };
        for &(m, n) in shapes {
            let a_pad = Mat::from_fn(m + 3, n + 2, |i, j| {
                ((i * 17 + j * 13 + 3) % 61) as f64 * 0.125 - 3.5
            });
            let a_rm_pad = a_pad.to_row_major();
            let a_cm = a_pad.as_ref().submatrix(1, 1, m, n).unwrap();
            let a_rm = a_rm_pad.as_ref().submatrix(1, 1, m, n).unwrap();

            let mut x: Vec<f64> = (0..n)
                .map(|j| ((j * 11 + 5) % 43) as f64 * 0.125 - 2.0)
                .collect();
            x[1] = 0.0;
            x[n - 2] = -0.0;

            for beta in [-0.0, 1.0, -0.625] {
                let alpha = -1.375;
                let y0: Vec<f64> = (0..m)
                    .map(|i| {
                        if beta == 0.0 {
                            f64::NAN
                        } else {
                            (i as f64) * 0.25 - 1.0
                        }
                    })
                    .collect();

                if m * n >= ZMM_BLAS2_ELEMS_MIN && n >= ZMM_BLAS2_UNIT_MIN {
                    let mut got = y0.clone();
                    assert!(try_gemv_avx512(beta, &mut got, alpha, a_rm, &x));
                    for i in 0..m {
                        let row = a_rm.row(i).unwrap().try_as_row_major_slice().unwrap();
                        let d = dot_scalar_4way(row, &x);
                        let want = if beta == 0.0 {
                            alpha * d
                        } else if beta == 1.0 {
                            alpha.mul_add(d, y0[i])
                        } else {
                            alpha.mul_add(d, beta * y0[i])
                        };
                        assert_bits_eq(got[i], want, "gemv_rm");
                    }
                }

                if m * n >= ZMM_BLAS2_ELEMS_MIN && m >= ZMM_BLAS2_UNIT_MIN {
                    let mut got = y0.clone();
                    assert!(try_gemv_avx512(beta, &mut got, alpha, a_cm, &x));
                    let mut want = if beta == 0.0 {
                        vec![0.0; m]
                    } else if beta == 1.0 {
                        y0.clone()
                    } else {
                        y0.iter().map(|&v| beta * v).collect()
                    };
                    for (j, &xj) in x.iter().enumerate() {
                        let axj = alpha * xj;
                        if axj != 0.0 {
                            let col = a_cm.col(j).unwrap().try_as_col_major_slice().unwrap();
                            axpy_scalar_4way(axj, col, &mut want);
                        }
                    }
                    for i in 0..m {
                        assert_bits_eq(got[i], want[i], "gemv_cm");
                    }
                }
            }

            let gx: Vec<f64> = (0..m).map(|i| (i as f64) * 0.375 - 1.5).collect();
            let gy = x.clone();
            if m * n >= ZMM_BLAS2_ELEMS_MIN && m >= ZMM_BLAS2_UNIT_MIN {
                let mut cm_work = a_pad.clone();
                {
                    let mut sub = cm_work.as_mut().submatrix_mut(1, 1, m, n).unwrap();
                    assert!(try_ger_avx512(-0.625, &gx, &gy, &mut sub));
                }
                for i in 0..m {
                    for j in 0..n {
                        let ayj = -0.625 * gy[j];
                        let want = if ayj != 0.0 {
                            ayj.mul_add(gx[i], a_pad[(i + 1, j + 1)])
                        } else {
                            a_pad[(i + 1, j + 1)]
                        };
                        assert_eq!(cm_work[(i + 1, j + 1)].to_bits(), want.to_bits());
                    }
                }
            }
            if m * n >= ZMM_BLAS2_ELEMS_MIN && n >= ZMM_BLAS2_UNIT_MIN {
                let mut rm_work = a_rm_pad.clone();
                {
                    let mut sub = rm_work.as_mut().submatrix_mut(1, 1, m, n).unwrap();
                    assert!(try_ger_avx512(-0.625, &gx, &gy, &mut sub));
                }
                for i in 0..m {
                    for j in 0..n {
                        let axi = -0.625 * gx[i];
                        let want = if axi != 0.0 {
                            axi.mul_add(gy[j], a_rm_pad[(i + 1, j + 1)])
                        } else {
                            a_rm_pad[(i + 1, j + 1)]
                        };
                        assert_eq!(rm_work[(i + 1, j + 1)].to_bits(), want.to_bits());
                    }
                }
            }
        }

        let sym_sizes: &[usize] = if cfg!(miri) {
            &[33, 65]
        } else {
            &[32, 33, 64, 65, 67, 75]
        };
        for &n in sym_sizes {
            let sym_pad = Mat::from_fn(n + 3, n, |r, c| {
                if r <= c {
                    f64::NAN
                } else {
                    ((r * 29 + c * 43) % 109) as f64 / 53.0 - 1.0
                }
            });
            let sym_rm_pad = sym_pad.to_row_major();
            let sym_cm = sym_pad.as_ref().subrows(1, n).unwrap();
            let sym_rm = sym_rm_pad.as_ref().subrows(1, n).unwrap();
            let mut sx: Vec<f64> = (0..n)
                .map(|i| ((i * 19 + 7) % 83) as f64 / 41.0 - 0.5)
                .collect();
            sx[3] = 0.0;
            sx[n - 2] = -0.0;
            sx[n - 3] = f64::from_bits(1);

            let (alpha, beta) = (0.875, -0.375);
            let sy0: Vec<f64> = (0..n).map(|i| (i as f64) * 0.125 - 1.5).collect();

            let mut want_cm: Vec<f64> = sy0.iter().map(|&v| beta * v).collect();
            for j in 0..n {
                let col = sym_cm.col(j).unwrap().try_as_col_major_slice().unwrap();
                let coeff = alpha * sx[j];
                want_cm[j] = coeff.mul_add(col[j], want_cm[j]);
                if j + 1 < n {
                    if coeff != 0.0 {
                        axpy_scalar_4way(coeff, &col[j + 1..], &mut want_cm[j + 1..]);
                    }
                    want_cm[j] =
                        alpha.mul_add(dot_scalar_4way(&col[j + 1..], &sx[j + 1..]), want_cm[j]);
                }
            }
            let mut got_cm = sy0.clone();
            assert!(try_symv_lower_avx512(beta, &mut got_cm, alpha, sym_cm, &sx));
            for i in 0..n {
                assert_bits_eq(got_cm[i], want_cm[i], "symv_cm");
            }

            let mut want_rm: Vec<f64> = sy0.iter().map(|&v| beta * v).collect();
            for i in 0..n {
                let row = sym_rm.row(i).unwrap().try_as_row_major_slice().unwrap();
                let (xi, axi) = (sx[i], alpha * sx[i]);
                let dot_pre = if i > 0 {
                    if axi != 0.0 {
                        axpy_scalar_4way(axi, &row[..i], &mut want_rm[..i]);
                    }
                    dot_scalar_4way(&row[..i], &sx[..i])
                } else {
                    0.0
                };
                want_rm[i] = alpha.mul_add(row[i].mul_add(xi, dot_pre), want_rm[i]);
            }
            let mut got_rm = sy0.clone();
            assert!(try_symv_lower_avx512(beta, &mut got_rm, alpha, sym_rm, &sx));
            for i in 0..n {
                assert_bits_eq(got_rm[i], want_rm[i], "symv_rm");
            }
        }
    }

    #[test]
    fn ordinary_lower_tri_avx512_ignores_strict_upper_and_detects_bad_lower() {
        if !has_avx512() {
            return;
        }
        for &n in &[1_usize, 7, 8, 9, 17, 33] {
            let mut cm = Mat::from_fn(n, n, |i, j| {
                if i < j {
                    f64::NAN
                } else if (i + j) % 7 == 0 {
                    -0.0
                } else {
                    1.0 + ((i + j) % 11) as f64 * 0.125
                }
            });
            let mut rm = cm.to_row_major();
            assert_eq!(
                super::try_ordinary_lower_tri_avx512(cm.as_ref()),
                Some(true)
            );
            assert_eq!(
                super::try_ordinary_lower_tri_avx512(rm.as_ref()),
                Some(true)
            );
            cm[(n - 1, 0)] = f64::from_bits(1);
            rm[(n - 1, 0)] = f64::INFINITY;
            assert_eq!(
                super::try_ordinary_lower_tri_avx512(cm.as_ref()),
                Some(false)
            );
            assert_eq!(
                super::try_ordinary_lower_tri_avx512(rm.as_ref()),
                Some(false)
            );
        }
    }
}
