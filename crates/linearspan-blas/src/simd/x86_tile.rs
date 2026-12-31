//! Quarantined `x86_64` AVX-512 (`16 x 16` ZMM `f32`, `8 x 8` ZMM `f64`, fused `f32 -> f64`)
//! and AVX2 (`8 x 8` YMM / `4 x 4` XMM `f32`, `4 x 4` YMM `f64` & `f32 -> f64`) bit-preserving
//! strided tile-transpose microkernels with narrow-dimension zero-masked loads and unmasked
//! power-of-two width-decomposed stores.
//!
//! All same-width `f32 -> f32` and `f64 -> f64` paths preserve every IEEE-754 bit pattern
//! (`±0.0`, subnormals, `±Inf`, quiet and signaling `NaN` payloads) bit-for-bit without
//! touching padding columns outside `0..ncols`.

#![allow(
    unsafe_code,
    reason = "Runtime-checked x86_64 AVX-512 (16x16 f32, 8x8 f64, fused f32->f64) and AVX2 (8x8/4x4) bit-preserving strided tile-transpose microkernels with narrow-tile zero-masked loads and unmasked width-decomposed stores"
)]

use core::any::TypeId;
use std::arch::x86_64::{
    __m128, __m128i, __m256, __m256d, __m256i, __m512d, __m512i, _mm_castpd_si128,
    _mm_cvtsi128_si32, _mm_cvtsi128_si64, _mm_extract_epi32, _mm_loadu_ps, _mm_storeu_si128,
    _mm_unpackhi_epi32, _mm_unpackhi_epi64, _mm_unpacklo_epi32, _mm_unpacklo_epi64,
    _mm256_castpd256_pd128, _mm256_castsi256_pd, _mm256_castsi256_ps, _mm256_castsi256_si128,
    _mm256_cvtps_pd, _mm256_extractf128_pd, _mm256_extracti128_si256, _mm256_loadu_pd,
    _mm256_loadu_si256, _mm256_permute2x128_si256, _mm256_setzero_si256, _mm256_storeu_pd,
    _mm256_storeu_si256, _mm256_unpackhi_epi32, _mm256_unpackhi_epi64, _mm256_unpacklo_epi32,
    _mm256_unpacklo_epi64, _mm512_castpd_si512, _mm512_castpd256_pd512, _mm512_castpd512_pd256,
    _mm512_castsi512_si256, _mm512_extractf64x4_pd, _mm512_extracti64x4_epi64, _mm512_loadu_epi32,
    _mm512_loadu_pd, _mm512_setzero_pd, _mm512_setzero_si512, _mm512_shuffle_f64x2,
    _mm512_shuffle_i32x4, _mm512_storeu_epi32, _mm512_storeu_pd, _mm512_unpackhi_epi32,
    _mm512_unpackhi_epi64, _mm512_unpackhi_pd, _mm512_unpacklo_epi32, _mm512_unpacklo_epi64,
    _mm512_unpacklo_pd,
};
#[cfg(not(miri))]
use std::arch::x86_64::{
    __mmask8, __mmask16, _mm512_cvtps_pd, _mm512_maskz_loadu_epi32, _mm512_maskz_loadu_pd,
};
#[cfg(miri)]
use std::arch::x86_64::{_mm256_castps256_ps128, _mm256_extractf128_ps, _mm512_insertf64x4};

use linearspan_core::Float;

use super::stream::transpose4;
use super::x86_avx2::has_avx2_fma;
use super::x86_avx2_direct::{loadu_pd4, storeu_pd2, storeu_pd4};
use super::x86_avx2_vec::{loadu_f32x4_bits, loadu_ps4};
use super::x86_avx512::avx512_caps;
use super::x86_avx512_blas12::{ZMM_BLAS1_F64_MIN, loadu_pd8, storeu_pd8};

#[inline(always)]
fn f32_id(v: f32) -> f32 {
    f32::from_bits(v.to_bits())
}

#[inline(always)]
fn f64_id(v: f64) -> f64 {
    f64::from_bits(v.to_bits())
}

#[inline(always)]
fn check_2d_spans(
    src_len: usize,
    ld: usize,
    (nrows, ncols): (usize, usize),
    dst_len: usize,
    dst_rs: usize,
) -> bool {
    ld >= nrows
        && dst_rs >= ncols
        && (ncols - 1)
            .checked_mul(ld)
            .and_then(|b| b.checked_add(nrows))
            .is_some_and(|min_s| min_s <= src_len)
        && (nrows - 1)
            .checked_mul(dst_rs)
            .and_then(|b| b.checked_add(ncols))
            .is_some_and(|min_d| min_d <= dst_len)
}

#[inline(always)]
fn cast_slice<T: 'static, Dst: 'static>(s: &[T]) -> Option<&[Dst]> {
    if TypeId::of::<T>() != TypeId::of::<Dst>() {
        return None;
    }
    let len = s.len();
    let ptr = s.as_ptr().cast::<Dst>();
    // SAFETY: `TypeId::of::<T>() == TypeId::of::<Dst>()` certifies identical concrete `'static`
    // type layout and validity; `ptr` preserves `s`'s shared provenance over `len` elements.
    Some(unsafe { std::slice::from_raw_parts(ptr, len) })
}

#[inline(always)]
fn cast_slice_mut<U: 'static, Dst: 'static>(s: &mut [U]) -> Option<&mut [Dst]> {
    if TypeId::of::<U>() != TypeId::of::<Dst>() {
        return None;
    }
    let len = s.len();
    let ptr = s.as_mut_ptr().cast::<Dst>();
    // SAFETY: `TypeId::of::<U>() == TypeId::of::<Dst>()` certifies identical concrete `'static`
    // type layout and validity; `len` was read before `as_mut_ptr()` so `ptr`'s `Unique`
    // provenance over `len` elements remains uninvalidated for lifetime `'_`.
    Some(unsafe { std::slice::from_raw_parts_mut(ptr, len) })
}

// ============================================================================
// Single-Op Load, Raw-Pointer Leaf, Zero-Masked Load, Conversion & Store Helpers
// ============================================================================

#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,fma")]
fn cast_y256_to_z512(v: __m256i) -> __m512i {
    _mm512_castpd_si512(_mm512_castpd256_pd512(_mm256_castsi256_pd(v)))
}

#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,fma")]
fn loadu_f32x16_bits(src: &[f32; 16]) -> __m512i {
    let ptr = src.as_ptr().cast::<i32>();
    // SAFETY: `src` is a live shared `[f32; 16]` (64B); unaligned load; `avx512f` enabled.
    unsafe { _mm512_loadu_epi32(ptr) }
}

#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,fma")]
fn storeu_f32x16_bits(dst: &mut [f32; 16], vals: __m512i) {
    let ptr = dst.as_mut_ptr().cast::<i32>();
    // SAFETY: `dst` is an exclusive `[f32; 16]` (64B); unaligned store; `avx512f` enabled.
    unsafe { _mm512_storeu_epi32(ptr, vals) }
}

#[inline]
#[target_feature(enable = "avx2")]
fn loadu_f32x8_bits(src: &[f32; 8]) -> __m256i {
    let ptr = src.as_ptr().cast::<__m256i>();
    // SAFETY: `src` is a live shared `[f32; 8]` (32B); unaligned load; `avx2` enabled.
    unsafe { _mm256_loadu_si256(ptr) }
}

#[inline]
#[target_feature(enable = "avx2")]
fn storeu_f32x8_bits(dst: &mut [f32; 8], vals: __m256i) {
    let ptr = dst.as_mut_ptr().cast::<__m256i>();
    // SAFETY: `dst` is an exclusive `[f32; 8]` (32B); unaligned store; `avx2` enabled.
    unsafe { _mm256_storeu_si256(ptr, vals) }
}

#[inline]
#[target_feature(enable = "avx2")]
fn storeu_f32x4_bits(dst: &mut [f32; 4], vals: __m128i) {
    let ptr = dst.as_mut_ptr().cast::<__m128i>();
    // SAFETY: `dst` is an exclusive `[f32; 4]` (16B); unaligned store; SSE2 enabled.
    unsafe { _mm_storeu_si128(ptr, vals) }
}

macro_rules! def_ptr_leaf {
    (load $name:ident, $feat:literal, $ty:ty => $ret:ty, cast $cast:ty, $intr:ident) => {
        #[inline]
        #[target_feature(enable = $feat)]
        unsafe fn $name(base: *const $ty, off: usize) -> $ret {
            // SAFETY: Caller proved `off + lanes <= src.len()` within `base`'s live allocation.
            let ptr = unsafe { base.add(off) }.cast::<$cast>();
            // SAFETY: `ptr` has valid shared provenance for the full unaligned vector load.
            unsafe { $intr(ptr) }
        }
    };
    (load $name:ident, $feat:literal, $ty:ty => $ret:ty, $intr:ident) => {
        #[inline]
        #[target_feature(enable = $feat)]
        unsafe fn $name(base: *const $ty, off: usize) -> $ret {
            // SAFETY: Caller proved `off + lanes <= src.len()` within `base`'s live allocation.
            let ptr = unsafe { base.add(off) };
            // SAFETY: `ptr` has valid shared provenance for the full unaligned vector load.
            unsafe { $intr(ptr) }
        }
    };
    (store $name:ident, $feat:literal, $ty:ty, $val:ty, cast $cast:ty, $intr:ident) => {
        #[inline]
        #[target_feature(enable = $feat)]
        unsafe fn $name(base: *mut $ty, off: usize, vals: $val) {
            // SAFETY: Caller proved `off + lanes <= dst.len()` within `base`'s exclusive allocation.
            let ptr = unsafe { base.add(off) }.cast::<$cast>();
            // SAFETY: `ptr` is unaliased with valid mutable provenance for the unaligned store.
            unsafe { $intr(ptr, vals) };
        }
    };
    (store $name:ident, $feat:literal, $ty:ty, $val:ty, $intr:ident) => {
        #[inline]
        #[target_feature(enable = $feat)]
        unsafe fn $name(base: *mut $ty, off: usize, vals: $val) {
            // SAFETY: Caller proved `off + lanes <= dst.len()` within `base`'s exclusive allocation.
            let ptr = unsafe { base.add(off) };
            // SAFETY: `ptr` is unaliased with valid mutable provenance for the unaligned store.
            unsafe { $intr(ptr, vals) };
        }
    };
}

def_ptr_leaf!(load loadu_f32x16_at, "avx512f,avx512dq,avx512vl,fma", f32 => __m512i, cast i32, _mm512_loadu_epi32);
def_ptr_leaf!(store storeu_f32x16_at, "avx512f,avx512dq,avx512vl,fma", f32, __m512i, cast i32, _mm512_storeu_epi32);
def_ptr_leaf!(load loadu_pd8_at, "avx512f,avx512dq,avx512vl,fma", f64 => __m512d, _mm512_loadu_pd);
def_ptr_leaf!(store storeu_pd8_at, "avx512f,avx512dq,avx512vl,fma", f64, __m512d, _mm512_storeu_pd);
def_ptr_leaf!(load loadu_f32x8_at, "avx2", f32 => __m256i, cast __m256i, _mm256_loadu_si256);
def_ptr_leaf!(store storeu_f32x8_at, "avx2", f32, __m256i, cast __m256i, _mm256_storeu_si256);
def_ptr_leaf!(load loadu_pd4_at, "avx2,fma", f64 => __m256d, _mm256_loadu_pd);
def_ptr_leaf!(store storeu_pd4_at, "avx2,fma", f64, __m256d, _mm256_storeu_pd);
def_ptr_leaf!(load loadu_ps4_at, "avx2,fma", f32 => __m128, _mm_loadu_ps);

#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,fma")]
unsafe fn maskz_loadu_f32x16_at(base: *const f32, off: usize, len: usize) -> __m512i {
    debug_assert!((1..=16).contains(&len));
    #[cfg(not(miri))]
    {
        let k = ((1_u32 << len) - 1) as __mmask16;
        // SAFETY: Caller proved `off + len <= src.len()` within `base`'s live shared allocation.
        let ptr = unsafe { base.add(off) }.cast::<i32>();
        // SAFETY: `1 <= len <= 16` and `k` enables strictly lanes `0..len` with fault suppression.
        unsafe { _mm512_maskz_loadu_epi32(k, ptr) }
    }
    #[cfg(miri)]
    {
        let mut buf = [0.0_f32; 16];
        let mut i = 0_usize;
        while i < len {
            // SAFETY: Caller proved `off + len <= src.len()` within `base`'s live shared allocation.
            let ptr = unsafe { base.add(off + i) };
            // SAFETY: `ptr` points to an initialized `f32` within `base`'s shared provenance.
            buf[i] = f32_id(unsafe { *ptr });
            i += 1;
        }
        loadu_f32x16_bits(&buf)
    }
}

#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,fma")]
fn maskz_loadu_f32x16_bits(src: &[f32]) -> __m512i {
    let (ptr, len) = (src.as_ptr(), src.len());
    // SAFETY: `src` has valid shared provenance for `0..len`.
    unsafe { maskz_loadu_f32x16_at(ptr, 0, len) }
}

#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,fma")]
unsafe fn maskz_loadu_f64x8_at(base: *const f64, off: usize, len: usize) -> __m512d {
    debug_assert!((1..=8).contains(&len));
    #[cfg(not(miri))]
    {
        let k = ((1_u16 << len) - 1) as __mmask8;
        // SAFETY: Caller proved `off + len <= src.len()` within `base`'s live shared allocation.
        let ptr = unsafe { base.add(off) };
        // SAFETY: `1 <= len <= 8` and `k` enables strictly lanes `0..len` with fault suppression.
        unsafe { _mm512_maskz_loadu_pd(k, ptr) }
    }
    #[cfg(miri)]
    {
        let mut buf = [0.0_f64; 8];
        let mut i = 0_usize;
        while i < len {
            // SAFETY: Caller proved `off + len <= src.len()` within `base`'s live shared allocation.
            let ptr = unsafe { base.add(off + i) };
            // SAFETY: `ptr` points to an initialized `f64` within `base`'s shared provenance.
            buf[i] = f64_id(unsafe { *ptr });
            i += 1;
        }
        loadu_pd8(&buf)
    }
}

#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,fma")]
fn maskz_loadu_f64x8(src: &[f64]) -> __m512d {
    let (ptr, len) = (src.as_ptr(), src.len());
    // SAFETY: `src` has valid shared provenance for `0..len`.
    unsafe { maskz_loadu_f64x8_at(ptr, 0, len) }
}

#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,fma")]
fn cvt_ps8_to_pd8(v: __m256) -> __m512d {
    #[cfg(not(miri))]
    {
        _mm512_cvtps_pd(v)
    }
    #[cfg(miri)]
    {
        let lo = _mm256_cvtps_pd(_mm256_castps256_ps128(v));
        let hi = _mm256_cvtps_pd(_mm256_extractf128_ps::<1>(v));
        _mm512_insertf64x4::<1>(_mm512_castpd256_pd512(lo), hi)
    }
}

#[inline]
#[target_feature(enable = "avx2")]
fn storeu_f32_prefix_8(dst: &mut [f32], cur256: __m256i) {
    let rem = dst.len();
    debug_assert!(rem <= 7);
    if rem == 0 {
        return;
    }
    let (tail, cur128) = if rem >= 4 {
        let (head4, rest) = dst.split_at_mut(4);
        let ptr = head4.as_mut_ptr().cast::<__m128i>();
        let lo128 = _mm256_castsi256_si128(cur256);
        // SAFETY: `head4` is an exclusive `&mut [f32]` of length 4 (16B); unaligned store.
        unsafe { _mm_storeu_si128(ptr, lo128) };
        (rest, _mm256_extracti128_si256::<1>(cur256))
    } else {
        (dst, _mm256_castsi256_si128(cur256))
    };
    match tail.len() {
        1 => tail[0] = f32::from_bits(_mm_cvtsi128_si32(cur128) as u32),
        2 => {
            let q0 = _mm_cvtsi128_si64(cur128) as u64;
            tail[0] = f32::from_bits(q0 as u32);
            tail[1] = f32::from_bits((q0 >> 32) as u32);
        }
        3 => {
            let q0 = _mm_cvtsi128_si64(cur128) as u64;
            tail[0] = f32::from_bits(q0 as u32);
            tail[1] = f32::from_bits((q0 >> 32) as u32);
            tail[2] = f32::from_bits(_mm_extract_epi32::<2>(cur128) as u32);
        }
        _ => {}
    }
}

#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,fma")]
fn storeu_f32_prefix_16(dst: &mut [f32], vals: __m512i) {
    let rem = dst.len();
    debug_assert!((1..=15).contains(&rem));
    let lo256 = _mm512_castsi512_si256(vals);
    if rem >= 8 {
        let (head8, rest) = dst.split_at_mut(8);
        storeu_f32x8_bits(&mut head8.as_chunks_mut::<8>().0[0], lo256);
        storeu_f32_prefix_8(rest, _mm512_extracti64x4_epi64::<1>(vals));
    } else {
        storeu_f32_prefix_8(dst, lo256);
    }
}

#[inline]
#[target_feature(enable = "avx2,fma")]
fn storeu_f64_prefix_4(dst: &mut [f64], cur256: __m256d) {
    let rem = dst.len();
    debug_assert!(rem <= 3);
    if rem == 0 {
        return;
    }
    let (tail, cur128) = if rem >= 2 {
        let (head2, rest) = dst.split_at_mut(2);
        storeu_pd2(
            &mut head2.as_chunks_mut::<2>().0[0],
            _mm256_castpd256_pd128(cur256),
        );
        (rest, _mm256_extractf128_pd::<1>(cur256))
    } else {
        (dst, _mm256_castpd256_pd128(cur256))
    };
    if let [slot] = tail {
        *slot = f64::from_bits(_mm_cvtsi128_si64(_mm_castpd_si128(cur128)) as u64);
    }
}

#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,fma")]
fn storeu_f64_prefix_8(dst: &mut [f64], vals: __m512d) {
    let rem = dst.len();
    debug_assert!((1..=7).contains(&rem));
    let lo256 = _mm512_castpd512_pd256(vals);
    if rem >= 4 {
        let (head4, rest) = dst.split_at_mut(4);
        storeu_pd4(&mut head4.as_chunks_mut::<4>().0[0], lo256);
        storeu_f64_prefix_4(rest, _mm512_extractf64x4_pd::<1>(vals));
    } else {
        storeu_f64_prefix_4(dst, lo256);
    }
}

// ============================================================================
// Zero-Boundary EVEX / AVX2 In-Register Bit-Exact Transpose Macros
// ============================================================================

macro_rules! eval_with_idx {
    ($idx:ident, $val:expr, $body:expr) => {{
        let $idx: usize = $val;
        $body
    }};
}

macro_rules! emit_row {
    ($j:ident = $jv:expr, $rv:ident : $ty:ty = $val:expr => $store:expr) => {{
        let $j: usize = $jv;
        let $rv: $ty = $val;
        $store;
    }};
}

/// 4-column staged 4-stage `16 x 16` 32-bit EVEX transpose emitting 4 output rows per sub-row
/// group (`<= 17` live volatile ZMMs, zero `[__m512i; 16]` stack arrays, zero XMM spills).
macro_rules! transpose16_u32 {
    (|$k:ident| $load:expr, |$j:ident, $row_v:ident| $store:expr) => {{
        let (u0, u1, u2, u3) = transpose16_u32!(@group $k, 0, $load);
        let (u4, u5, u6, u7) = transpose16_u32!(@group $k, 4, $load);
        let (u8, u9, u10, u11) = transpose16_u32!(@group $k, 8, $load);
        let (u12, u13, u14, u15) = transpose16_u32!(@group $k, 12, $load);
        transpose16_u32!(@finish 0, u0, u4, u8, u12, $j, $row_v, $store);
        transpose16_u32!(@finish 1, u1, u5, u9, u13, $j, $row_v, $store);
        transpose16_u32!(@finish 2, u2, u6, u10, u14, $j, $row_v, $store);
        transpose16_u32!(@finish 3, u3, u7, u11, u15, $j, $row_v, $store);
    }};
    (@group $k:ident, $base:expr, $load:expr) => {{
        let c0 = eval_with_idx!($k, $base, $load);
        let c1 = eval_with_idx!($k, $base + 1, $load);
        let c2 = eval_with_idx!($k, $base + 2, $load);
        let c3 = eval_with_idx!($k, $base + 3, $load);
        let (t0, t1) = (_mm512_unpacklo_epi32(c0, c1), _mm512_unpackhi_epi32(c0, c1));
        let (t2, t3) = (_mm512_unpacklo_epi32(c2, c3), _mm512_unpackhi_epi32(c2, c3));
        (
            _mm512_unpacklo_epi64(t0, t2),
            _mm512_unpackhi_epi64(t0, t2),
            _mm512_unpacklo_epi64(t1, t3),
            _mm512_unpackhi_epi64(t1, t3),
        )
    }};
    (@finish $m:expr, $x0:expr, $x1:expr, $x2:expr, $x3:expr, $j:ident, $rv:ident, $store:expr) => {{
        let (v0, v1) = (_mm512_shuffle_i32x4::<0x88>($x0, $x1), _mm512_shuffle_i32x4::<0xDD>($x0, $x1));
        let (v2, v3) = (_mm512_shuffle_i32x4::<0x88>($x2, $x3), _mm512_shuffle_i32x4::<0xDD>($x2, $x3));
        emit_row!($j = $m, $rv: __m512i = _mm512_shuffle_i32x4::<0x88>(v0, v2) => $store);
        emit_row!($j = $m + 4, $rv: __m512i = _mm512_shuffle_i32x4::<0x88>(v1, v3) => $store);
        emit_row!($j = $m + 8, $rv: __m512i = _mm512_shuffle_i32x4::<0xDD>(v0, v2) => $store);
        emit_row!($j = $m + 12, $rv: __m512i = _mm512_shuffle_i32x4::<0xDD>(v1, v3) => $store);
    }};
}

/// Pure 512-bit EVEX `16 x 8` 32-bit transpose emitting 16 `__m256i` rows (`40` EVEX shuffles,
/// `10` peak live volatile ZMMs, zero VEX `vperm2i128`, zero callee-saved XMM spills).
macro_rules! transpose16x8_u32_zmm {
    (|$k:ident| $load:expr, |$j:ident, $row_y:ident| $store:expr) => {{
        let (u0, u1, u2, u3) = transpose16_u32!(@group $k, 0, $load);
        let (u4, u5, u6, u7) = transpose16_u32!(@group $k, 4, $load);
        transpose16x8_u32_zmm!(@emit 0, u0, u4, $j, $row_y, $store);
        transpose16x8_u32_zmm!(@emit 1, u1, u5, $j, $row_y, $store);
        transpose16x8_u32_zmm!(@emit 2, u2, u6, $j, $row_y, $store);
        transpose16x8_u32_zmm!(@emit 3, u3, u7, $j, $row_y, $store);
    }};
    (@emit $m:expr, $a:expr, $b:expr, $j:ident, $ry:ident, $store:expr) => {{
        let p = _mm512_shuffle_i32x4::<0x44>($a, $b);
        let p = _mm512_shuffle_i32x4::<0xD8>(p, p);
        emit_row!($j = $m, $ry: __m256i = _mm512_castsi512_si256(p) => $store);
        emit_row!($j = $m + 4, $ry: __m256i = _mm512_extracti64x4_epi64::<1>(p) => $store);
        let q = _mm512_shuffle_i32x4::<0xEE>($a, $b);
        let q = _mm512_shuffle_i32x4::<0xD8>(q, q);
        emit_row!($j = $m + 8, $ry: __m256i = _mm512_castsi512_si256(q) => $store);
        emit_row!($j = $m + 12, $ry: __m256i = _mm512_extracti64x4_epi64::<1>(q) => $store);
    }};
}

/// Inline `4 + 4` staged bit-preserving `8 x 8` `f64` EVEX transpose (`12` volatile ZMMs peak,
/// zero `[__m512d; 8]` stack materialization, zero callee-saved XMM spills).
macro_rules! transpose8_f64 {
    (|$k:ident| $load:expr, |$j:ident, $rv:ident| $store:expr) => {{
        let (u0, u1, u2, u3) = transpose8_f64!(@half $k, 0, $load);
        let (u4, u5, u6, u7) = transpose8_f64!(@half $k, 4, $load);
        emit_row!($j = 0, $rv: __m512d = _mm512_shuffle_f64x2::<0x88>(u0, u4) => $store);
        emit_row!($j = 1, $rv: __m512d = _mm512_shuffle_f64x2::<0x88>(u2, u6) => $store);
        emit_row!($j = 2, $rv: __m512d = _mm512_shuffle_f64x2::<0xDD>(u0, u4) => $store);
        emit_row!($j = 3, $rv: __m512d = _mm512_shuffle_f64x2::<0xDD>(u2, u6) => $store);
        emit_row!($j = 4, $rv: __m512d = _mm512_shuffle_f64x2::<0x88>(u1, u5) => $store);
        emit_row!($j = 5, $rv: __m512d = _mm512_shuffle_f64x2::<0x88>(u3, u7) => $store);
        emit_row!($j = 6, $rv: __m512d = _mm512_shuffle_f64x2::<0xDD>(u1, u5) => $store);
        emit_row!($j = 7, $rv: __m512d = _mm512_shuffle_f64x2::<0xDD>(u3, u7) => $store);
    }};
    (@half $k:ident, $base:expr, $load:expr) => {{
        let v0 = eval_with_idx!($k, $base, $load);
        let v1 = eval_with_idx!($k, $base + 1, $load);
        let v2 = eval_with_idx!($k, $base + 2, $load);
        let v3 = eval_with_idx!($k, $base + 3, $load);
        let (t0, t1) = (_mm512_unpacklo_pd(v0, v1), _mm512_unpackhi_pd(v0, v1));
        let (t2, t3) = (_mm512_unpacklo_pd(v2, v3), _mm512_unpackhi_pd(v2, v3));
        (
            _mm512_shuffle_f64x2::<0x44>(t0, t2),
            _mm512_shuffle_f64x2::<0xEE>(t0, t2),
            _mm512_shuffle_f64x2::<0x44>(t1, t3),
            _mm512_shuffle_f64x2::<0xEE>(t1, t3),
        )
    }};
}

/// Inline 3-stage `8 x 8` 32-bit AVX2 transpose (`<= 12` live YMMs, AVX2 kernel only).
macro_rules! transpose8_u32 {
    (|$k:ident| $load:expr, |$j:ident, $rv:ident| $store:expr) => {{
        let (u0, u1, u2, u3) = transpose8_u32!(@half $k, 0, $load);
        let (u4, u5, u6, u7) = transpose8_u32!(@half $k, 4, $load);
        emit_row!($j = 0, $rv: __m256i = _mm256_permute2x128_si256::<0x20>(u0, u4) => $store);
        emit_row!($j = 1, $rv: __m256i = _mm256_permute2x128_si256::<0x20>(u1, u5) => $store);
        emit_row!($j = 2, $rv: __m256i = _mm256_permute2x128_si256::<0x20>(u2, u6) => $store);
        emit_row!($j = 3, $rv: __m256i = _mm256_permute2x128_si256::<0x20>(u3, u7) => $store);
        emit_row!($j = 4, $rv: __m256i = _mm256_permute2x128_si256::<0x31>(u0, u4) => $store);
        emit_row!($j = 5, $rv: __m256i = _mm256_permute2x128_si256::<0x31>(u1, u5) => $store);
        emit_row!($j = 6, $rv: __m256i = _mm256_permute2x128_si256::<0x31>(u2, u6) => $store);
        emit_row!($j = 7, $rv: __m256i = _mm256_permute2x128_si256::<0x31>(u3, u7) => $store);
    }};
    (@half $k:ident, $base:expr, $load:expr) => {{
        let a = eval_with_idx!($k, $base, $load);
        let b = eval_with_idx!($k, $base + 1, $load);
        let d = eval_with_idx!($k, $base + 2, $load);
        let e = eval_with_idx!($k, $base + 3, $load);
        let (t0, t1) = (_mm256_unpacklo_epi32(a, b), _mm256_unpackhi_epi32(a, b));
        let (t2, t3) = (_mm256_unpacklo_epi32(d, e), _mm256_unpackhi_epi32(d, e));
        (
            _mm256_unpacklo_epi64(t0, t2),
            _mm256_unpackhi_epi64(t0, t2),
            _mm256_unpacklo_epi64(t1, t3),
            _mm256_unpackhi_epi64(t1, t3),
        )
    }};
}

/// Bit-preserving `4 x 4` 32-bit in-register transpose (`__m128i`).
#[inline]
#[target_feature(enable = "avx2")]
fn transpose4_u32(c: [__m128i; 4]) -> [__m128i; 4] {
    let (t0, t1) = (
        _mm_unpacklo_epi32(c[0], c[1]),
        _mm_unpackhi_epi32(c[0], c[1]),
    );
    let (t2, t3) = (
        _mm_unpacklo_epi32(c[2], c[3]),
        _mm_unpackhi_epi32(c[2], c[3]),
    );
    [
        _mm_unpacklo_epi64(t0, t2),
        _mm_unpackhi_epi64(t0, t2),
        _mm_unpacklo_epi64(t1, t3),
        _mm_unpackhi_epi64(t1, t3),
    ]
}

// ============================================================================
// Shared 1D Strided Gather/Scatter, Scalar Tail & While-Loop Tiling Helpers
// ============================================================================

#[inline(always)]
fn gather_1d<T: Copy, U>(src: &[T], ld: usize, dst: &mut [U], conv: impl Fn(T) -> U + Copy) {
    let (chunks, rem) = dst.as_chunks_mut::<4>();
    for (blk, out) in chunks.iter_mut().enumerate() {
        let c = blk * 4;
        out[0] = conv(src[c * ld]);
        out[1] = conv(src[(c + 1) * ld]);
        out[2] = conv(src[(c + 2) * ld]);
        out[3] = conv(src[(c + 3) * ld]);
    }
    let base = chunks.len() * 4;
    for (k, slot) in rem.iter_mut().enumerate() {
        *slot = conv(src[(base + k) * ld]);
    }
}

#[inline(always)]
fn scatter_1d<T: Copy, U>(src: &[T], dst: &mut [U], dst_rs: usize, conv: impl Fn(T) -> U + Copy) {
    let (chunks, rem) = src.as_chunks::<4>();
    for (blk, vals) in chunks.iter().enumerate() {
        let r = blk * 4;
        dst[r * dst_rs] = conv(vals[0]);
        dst[(r + 1) * dst_rs] = conv(vals[1]);
        dst[(r + 2) * dst_rs] = conv(vals[2]);
        dst[(r + 3) * dst_rs] = conv(vals[3]);
    }
    let base = chunks.len() * 4;
    for (k, &val) in rem.iter().enumerate() {
        dst[(base + k) * dst_rs] = conv(val);
    }
}

#[inline(always)]
fn copy_tail_rows<T: Copy, U>(
    src: &[T],
    ld: usize,
    (r0, rem): (usize, usize),
    (c0, c_end): (usize, usize),
    dst: &mut [U],
    dst_rs: usize,
    conv: impl Fn(T) -> U + Copy,
) {
    for c in c0..c_end {
        let col = &src[r0 + c * ld..r0 + c * ld + rem];
        for (j, &val) in col.iter().enumerate() {
            dst[(r0 + j) * dst_rs + c] = conv(val);
        }
    }
}

macro_rules! prologue_1d_and_check {
    ($src:expr, $ld:expr, $nrows:expr, $ncols:expr, $dst:expr, $dst_rs:expr, $copy1d:ident, $conv:expr) => {
        if $nrows == 0 || $ncols == 0 {
            return;
        }
        if $nrows == 1 {
            if $ld == 1 {
                $copy1d(&$src[..$ncols], &mut $dst[..$ncols]);
            } else {
                gather_1d($src, $ld, &mut $dst[..$ncols], $conv);
            }
            return;
        }
        if $ncols == 1 {
            if $dst_rs == 1 {
                $copy1d(&$src[..$nrows], &mut $dst[..$nrows]);
            } else {
                scatter_1d(&$src[..$nrows], $dst, $dst_rs, $conv);
            }
            return;
        }
        if !check_2d_spans($src.len(), $ld, ($nrows, $ncols), $dst.len(), $dst_rs) {
            return;
        }
    };
}

macro_rules! for_each_tile {
    ($r_lim:expr, $c_lim:expr, $mr:expr, $mc:expr, $dtlb:expr, ($cp_d:expr, $rb_d:expr), $cp_s:expr, |$r:ident, $c:ident| $body:expr) => {
        if $r_lim > 0 && $c_lim > 0 {
            if $dtlb {
                let mut c_panel = 0_usize;
                while c_panel < $c_lim {
                    let c_end = (c_panel + $cp_d).min($c_lim);
                    let mut r_blk = 0_usize;
                    while r_blk < $r_lim {
                        let r_end = (r_blk + $rb_d).min($r_lim);
                        let mut $c = c_panel;
                        while $c < c_end {
                            let mut $r = r_blk;
                            while $r < r_end {
                                $body;
                                $r += $mr;
                            }
                            $c += $mc;
                        }
                        r_blk += $rb_d;
                    }
                    c_panel += $cp_d;
                }
            } else {
                let mut c_panel = 0_usize;
                while c_panel < $c_lim {
                    let c_end = (c_panel + $cp_s).min($c_lim);
                    let mut $r = 0_usize;
                    while $r < $r_lim {
                        let mut $c = c_panel;
                        while $c < c_end {
                            $body;
                            $c += $mc;
                        }
                        $r += $mr;
                    }
                    c_panel += $cp_s;
                }
            }
        }
    };
}

// ============================================================================
// AVX-512 Kernels (`f32 -> f32`, `f64 -> f64`, `f32 -> f64` widening, NO `#[cold]`)
// ============================================================================

#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,fma")]
fn copy_1d_f32_avx512(src: &[f32], dst: &mut [f32]) {
    let ((s16, s_rem), (d16, d_rem)) = (src.as_chunks::<16>(), dst.as_chunks_mut::<16>());
    for (s, d) in s16.iter().zip(d16.iter_mut()) {
        storeu_f32x16_bits(d, loadu_f32x16_bits(s));
    }
    if !s_rem.is_empty() {
        storeu_f32_prefix_16(d_rem, maskz_loadu_f32x16_bits(s_rem));
    }
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl,fma")]
fn transpose_f32_avx512(
    src: &[f32],
    ld: usize,
    (nrows, ncols): (usize, usize),
    dst: &mut [f32],
    dst_rs: usize,
) {
    prologue_1d_and_check!(
        src,
        ld,
        nrows,
        ncols,
        dst,
        dst_rs,
        copy_1d_f32_avx512,
        f32_id
    );
    let (r16, c16) = ((nrows / 16) * 16, (ncols / 16) * 16);
    let (r_rem, c_rem) = (nrows - r16, ncols - c16);

    // Regime 1: Full 16 x 16 ZMM interior (inline EVEX macro, 0 calls, 0 XMM spills).
    {
        let (src_ptr, dst_ptr) = (src.as_ptr(), dst.as_mut_ptr());
        for_each_tile!(
            r16,
            c16,
            16,
            16,
            ld >= 1024 && dst_rs < 1024,
            (64, 64),
            128,
            |r, c| {
                let (s_base, d_base) = (r + c * ld, r * dst_rs + c);
                transpose16_u32!(
                    |k| {
                        // SAFETY: `check_2d_spans` proved `(c + k) * ld + r + 16 <= src.len()`.
                        unsafe { loadu_f32x16_at(src_ptr, s_base + k * ld) }
                    },
                    |j, row_v| {
                        // SAFETY: `check_2d_spans` proved `(r + j) * dst_rs + c + 16 <= dst.len()`.
                        unsafe { storeu_f32x16_at(dst_ptr, d_base + j * dst_rs, row_v) };
                    }
                );
            }
        );
    }

    // Regime 2: Narrow-column strip (c_rem in 1..=15) across full 16-row strips.
    if r16 > 0 && c_rem > 0 {
        if c_rem == 8 {
            let (src_ptr, dst_ptr) = (src.as_ptr(), dst.as_mut_ptr());
            let mut r = 0_usize;
            while r < r16 {
                let (s_base, d_base) = (r + c16 * ld, r * dst_rs + c16);
                transpose16x8_u32_zmm!(
                    |k| {
                        // SAFETY: `check_2d_spans` proved `(c16 + k) * ld + r + 16 <= src.len()`.
                        unsafe { loadu_f32x16_at(src_ptr, s_base + k * ld) }
                    },
                    |j, row_y| {
                        // SAFETY: `check_2d_spans` proved `(r + j) * dst_rs + c16 + 8 <= dst.len()`.
                        unsafe { storeu_f32x8_at(dst_ptr, d_base + j * dst_rs, row_y) };
                    }
                );
                r += 16;
            }
        } else if c_rem < 8 {
            let src_ptr = src.as_ptr();
            let mut r = 0_usize;
            while r < r16 {
                let (s_base, d_base) = (r + c16 * ld, r * dst_rs + c16);
                transpose16x8_u32_zmm!(
                    |k| if k < c_rem {
                        // SAFETY: `check_2d_spans` proved `(c16 + k) * ld + r + 16 <= src.len()`.
                        unsafe { loadu_f32x16_at(src_ptr, s_base + k * ld) }
                    } else {
                        _mm512_setzero_si512()
                    },
                    |j, row_y| {
                        let d_off = d_base + j * dst_rs;
                        storeu_f32_prefix_8(&mut dst[d_off..d_off + c_rem], row_y);
                    }
                );
                r += 16;
            }
        } else {
            let src_ptr = src.as_ptr();
            let mut r = 0_usize;
            while r < r16 {
                let (s_base, d_base) = (r + c16 * ld, r * dst_rs + c16);
                transpose16_u32!(
                    |k| if k < c_rem {
                        // SAFETY: `check_2d_spans` proved `(c16 + k) * ld + r + 16 <= src.len()`.
                        unsafe { loadu_f32x16_at(src_ptr, s_base + k * ld) }
                    } else {
                        _mm512_setzero_si512()
                    },
                    |j, row_v| {
                        let d_off = d_base + j * dst_rs;
                        storeu_f32_prefix_16(&mut dst[d_off..d_off + c_rem], row_v);
                    }
                );
                r += 16;
            }
        }
    }

    // Regime 3: Mid-row tail (r_rem in 9..=15), inline EVEX (zero stack `[__m512i; 16]`).
    if r_rem >= 9 {
        {
            let (src_ptr, dst_ptr) = (src.as_ptr(), dst.as_mut_ptr());
            let mut c = 0_usize;
            while c < c16 {
                let (s_base, d_base) = (r16 + c * ld, r16 * dst_rs + c);
                transpose16_u32!(
                    |k| {
                        // SAFETY: `check_2d_spans` proved `(c + k) * ld + r16 + r_rem <= src.len()`.
                        unsafe { maskz_loadu_f32x16_at(src_ptr, s_base + k * ld, r_rem) }
                    },
                    |j, row_v| if j < r_rem {
                        // SAFETY: `check_2d_spans` proved `(r16 + j) * dst_rs + c + 16 <= dst.len()`.
                        unsafe { storeu_f32x16_at(dst_ptr, d_base + j * dst_rs, row_v) };
                    }
                );
                c += 16;
            }
        }
        if c_rem > 0 {
            let src_ptr = src.as_ptr();
            let (s_base, d_base) = (r16 + c16 * ld, r16 * dst_rs + c16);
            transpose16_u32!(
                |k| if k < c_rem {
                    // SAFETY: `check_2d_spans` proved `(c16 + k) * ld + r16 + r_rem <= src.len()`.
                    unsafe { maskz_loadu_f32x16_at(src_ptr, s_base + k * ld, r_rem) }
                } else {
                    _mm512_setzero_si512()
                },
                |j, row_v| if j < r_rem {
                    let d_off = d_base + j * dst_rs;
                    storeu_f32_prefix_16(&mut dst[d_off..d_off + c_rem], row_v);
                }
            );
        }
        return;
    }

    // Regime 4: Narrow-row tail (r_rem in 1..=8), inline EVEX (zero VEX `vperm2i128` spills).
    if r_rem > 0 {
        let (c8, c8_rem) = ((ncols / 8) * 8, ncols & 7);
        {
            let (src_ptr, dst_ptr) = (src.as_ptr(), dst.as_mut_ptr());
            let mut c = 0_usize;
            while c < c8 {
                let (s_base, d_base) = (r16 + c * ld, r16 * dst_rs + c);
                transpose16x8_u32_zmm!(
                    |k| if r_rem == 8 {
                        // SAFETY: `check_2d_spans` proved `(c + k) * ld + r16 + 8 <= src.len()`.
                        cast_y256_to_z512(unsafe { loadu_f32x8_at(src_ptr, s_base + k * ld) })
                    } else {
                        // SAFETY: `check_2d_spans` proved `(c + k) * ld + r16 + r_rem <= src.len()`.
                        unsafe { maskz_loadu_f32x16_at(src_ptr, s_base + k * ld, r_rem) }
                    },
                    |j, row_y| if j < 8 && j < r_rem {
                        // SAFETY: `check_2d_spans` proved `(r16 + j) * dst_rs + c + 8 <= dst.len()`.
                        unsafe { storeu_f32x8_at(dst_ptr, d_base + j * dst_rs, row_y) };
                    }
                );
                c += 8;
            }
        }
        if c8_rem > 0 {
            if r_rem * c8_rem > 16 {
                let src_ptr = src.as_ptr();
                let (s_base, d_base) = (r16 + c8 * ld, r16 * dst_rs + c8);
                transpose16x8_u32_zmm!(
                    |k| if k < c8_rem {
                        if r_rem == 8 {
                            // SAFETY: `check_2d_spans` proved `(c8 + k) * ld + r16 + 8 <= src.len()`.
                            cast_y256_to_z512(unsafe { loadu_f32x8_at(src_ptr, s_base + k * ld) })
                        } else {
                            // SAFETY: `check_2d_spans` proved `(c8 + k) * ld + r16 + r_rem <= src.len()`.
                            unsafe { maskz_loadu_f32x16_at(src_ptr, s_base + k * ld, r_rem) }
                        }
                    } else {
                        _mm512_setzero_si512()
                    },
                    |j, row_y| if j < 8 && j < r_rem {
                        let d_off = d_base + j * dst_rs;
                        storeu_f32_prefix_8(&mut dst[d_off..d_off + c8_rem], row_y);
                    }
                );
            } else {
                copy_tail_rows(src, ld, (r16, r_rem), (c8, ncols), dst, dst_rs, f32_id);
            }
        }
    }
}

#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,fma")]
fn copy_1d_f64_avx512(src: &[f64], dst: &mut [f64]) {
    let ((s8, s_rem), (d8, d_rem)) = (src.as_chunks::<8>(), dst.as_chunks_mut::<8>());
    for (s, d) in s8.iter().zip(d8.iter_mut()) {
        storeu_pd8(d, loadu_pd8(s));
    }
    if !s_rem.is_empty() {
        storeu_f64_prefix_8(d_rem, maskz_loadu_f64x8(s_rem));
    }
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl,fma")]
fn transpose_f64_avx512(
    src: &[f64],
    ld: usize,
    (nrows, ncols): (usize, usize),
    dst: &mut [f64],
    dst_rs: usize,
) {
    prologue_1d_and_check!(
        src,
        ld,
        nrows,
        ncols,
        dst,
        dst_rs,
        copy_1d_f64_avx512,
        f64_id
    );
    let (r8, c8) = ((nrows / 8) * 8, (ncols / 8) * 8);
    let (r_rem, c_rem) = (nrows - r8, ncols - c8);

    {
        let (src_ptr, dst_ptr) = (src.as_ptr(), dst.as_mut_ptr());
        for_each_tile!(
            r8,
            c8,
            8,
            8,
            ld >= 512 && dst_rs < 512,
            (32, 32),
            128,
            |r, c| {
                let (s_base, d_base) = (r + c * ld, r * dst_rs + c);
                transpose8_f64!(
                    |k| {
                        // SAFETY: `check_2d_spans` proved `(c + k) * ld + r + 8 <= src.len()`.
                        unsafe { loadu_pd8_at(src_ptr, s_base + k * ld) }
                    },
                    |j, row_v| {
                        // SAFETY: `check_2d_spans` proved `(r + j) * dst_rs + c + 8 <= dst.len()`.
                        unsafe { storeu_pd8_at(dst_ptr, d_base + j * dst_rs, row_v) };
                    }
                );
            }
        );
    }

    if r8 > 0 && c_rem > 0 {
        let src_ptr = src.as_ptr();
        let mut r = 0_usize;
        while r < r8 {
            let (s_base, d_base) = (r + c8 * ld, r * dst_rs + c8);
            transpose8_f64!(
                |k| if k < c_rem {
                    // SAFETY: `check_2d_spans` proved `(c8 + k) * ld + r + 8 <= src.len()`.
                    unsafe { loadu_pd8_at(src_ptr, s_base + k * ld) }
                } else {
                    _mm512_setzero_pd()
                },
                |j, row_v| {
                    let d_off = d_base + j * dst_rs;
                    storeu_f64_prefix_8(&mut dst[d_off..d_off + c_rem], row_v);
                }
            );
            r += 8;
        }
    }

    if r_rem > 0 {
        {
            let (src_ptr, dst_ptr) = (src.as_ptr(), dst.as_mut_ptr());
            let mut c = 0_usize;
            while c < c8 {
                let (s_base, d_base) = (r8 + c * ld, r8 * dst_rs + c);
                transpose8_f64!(
                    |k| {
                        // SAFETY: `check_2d_spans` proved `(c + k) * ld + r8 + r_rem <= src.len()`.
                        unsafe { maskz_loadu_f64x8_at(src_ptr, s_base + k * ld, r_rem) }
                    },
                    |j, row_v| if j < r_rem {
                        // SAFETY: `check_2d_spans` proved `(r8 + j) * dst_rs + c + 8 <= dst.len()`.
                        unsafe { storeu_pd8_at(dst_ptr, d_base + j * dst_rs, row_v) };
                    }
                );
                c += 8;
            }
        }
        if c_rem > 0 {
            if r_rem * c_rem > 8 {
                let src_ptr = src.as_ptr();
                let (s_base, d_base) = (r8 + c8 * ld, r8 * dst_rs + c8);
                transpose8_f64!(
                    |k| if k < c_rem {
                        // SAFETY: `check_2d_spans` proved `(c8 + k) * ld + r8 + r_rem <= src.len()`.
                        unsafe { maskz_loadu_f64x8_at(src_ptr, s_base + k * ld, r_rem) }
                    } else {
                        _mm512_setzero_pd()
                    },
                    |j, row_v| if j < r_rem {
                        let d_off = d_base + j * dst_rs;
                        storeu_f64_prefix_8(&mut dst[d_off..d_off + c_rem], row_v);
                    }
                );
            } else {
                copy_tail_rows(src, ld, (r8, r_rem), (c8, ncols), dst, dst_rs, f64_id);
            }
        }
    }
}

#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,fma")]
fn copy_1d_widen_avx512(src: &[f32], dst: &mut [f64]) {
    let ((s8, s_rem), (d8, d_rem)) = (src.as_chunks::<8>(), dst.as_chunks_mut::<8>());
    for (s, d) in s8.iter().zip(d8.iter_mut()) {
        storeu_pd8(d, cvt_ps8_to_pd8(_mm256_castsi256_ps(loadu_f32x8_bits(s))));
    }
    for (&sv, dv) in s_rem.iter().zip(d_rem.iter_mut()) {
        *dv = f64::from(sv);
    }
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl,fma")]
fn transpose_widen_avx512(
    src: &[f32],
    ld: usize,
    (nrows, ncols): (usize, usize),
    dst: &mut [f64],
    dst_rs: usize,
) {
    prologue_1d_and_check!(
        src,
        ld,
        nrows,
        ncols,
        dst,
        dst_rs,
        copy_1d_widen_avx512,
        f64::from
    );
    let (r16, r8, c8) = ((nrows / 16) * 16, (nrows / 8) * 8, (ncols / 8) * 8);
    let (r_rem, c_rem) = (nrows - r8, ncols - c8);

    // Full 16 x 8 EVEX ZMM strips + remaining 8-row EVEX ZMM strip (zero VEX spills).
    {
        let (src_ptr, dst_ptr) = (src.as_ptr(), dst.as_mut_ptr());
        for_each_tile!(
            r16,
            c8,
            16,
            8,
            ld >= 1024 && dst_rs < 512,
            (32, 64),
            64,
            |r, c| {
                let (s_base, d_base) = (r + c * ld, r * dst_rs + c);
                transpose16x8_u32_zmm!(
                    |k| {
                        // SAFETY: `check_2d_spans` proved `(c + k) * ld + r + 16 <= src.len()`.
                        unsafe { loadu_f32x16_at(src_ptr, s_base + k * ld) }
                    },
                    |j, row_y| {
                        let w = cvt_ps8_to_pd8(_mm256_castsi256_ps(row_y));
                        // SAFETY: `check_2d_spans` proved `(r + j) * dst_rs + c + 8 <= dst.len()`.
                        unsafe { storeu_pd8_at(dst_ptr, d_base + j * dst_rs, w) };
                    }
                );
            }
        );
        if r16 < r8 && c8 > 0 {
            let mut c = 0_usize;
            while c < c8 {
                let (s_base, d_base) = (r16 + c * ld, r16 * dst_rs + c);
                transpose8_f64!(
                    |k| {
                        // SAFETY: `check_2d_spans` proved `(c + k) * ld + r16 + 8 <= src.len()`.
                        let col = unsafe { loadu_f32x8_at(src_ptr, s_base + k * ld) };
                        cvt_ps8_to_pd8(_mm256_castsi256_ps(col))
                    },
                    |j, row_v| {
                        // SAFETY: `check_2d_spans` proved `(r16 + j) * dst_rs + c + 8 <= dst.len()`.
                        unsafe { storeu_pd8_at(dst_ptr, d_base + j * dst_rs, row_v) };
                    }
                );
                c += 8;
            }
        }
    }

    if r8 > 0 && c_rem > 0 {
        let src_ptr = src.as_ptr();
        let mut r = 0_usize;
        while r < r16 {
            let (s_base, d_base) = (r + c8 * ld, r * dst_rs + c8);
            transpose16x8_u32_zmm!(
                |k| if k < c_rem {
                    // SAFETY: `check_2d_spans` proved `(c8 + k) * ld + r + 16 <= src.len()`.
                    unsafe { loadu_f32x16_at(src_ptr, s_base + k * ld) }
                } else {
                    _mm512_setzero_si512()
                },
                |j, row_y| {
                    let d_off = d_base + j * dst_rs;
                    storeu_f64_prefix_8(
                        &mut dst[d_off..d_off + c_rem],
                        cvt_ps8_to_pd8(_mm256_castsi256_ps(row_y)),
                    );
                }
            );
            r += 16;
        }
        if r16 < r8 {
            let (s_base, d_base) = (r16 + c8 * ld, r16 * dst_rs + c8);
            transpose8_f64!(
                |k| if k < c_rem {
                    // SAFETY: `check_2d_spans` proved `(c8 + k) * ld + r16 + 8 <= src.len()`.
                    let col = unsafe { loadu_f32x8_at(src_ptr, s_base + k * ld) };
                    cvt_ps8_to_pd8(_mm256_castsi256_ps(col))
                } else {
                    _mm512_setzero_pd()
                },
                |j, row_v| {
                    let d_off = d_base + j * dst_rs;
                    storeu_f64_prefix_8(&mut dst[d_off..d_off + c_rem], row_v);
                }
            );
        }
    }

    if r_rem > 0 {
        {
            let (src_ptr, dst_ptr) = (src.as_ptr(), dst.as_mut_ptr());
            let mut c = 0_usize;
            while c < c8 {
                let (s_base, d_base) = (r8 + c * ld, r8 * dst_rs + c);
                transpose8_f64!(
                    |k| {
                        // SAFETY: `check_2d_spans` proved `(c + k) * ld + r8 + r_rem <= src.len()`.
                        let col = unsafe { maskz_loadu_f32x16_at(src_ptr, s_base + k * ld, r_rem) };
                        cvt_ps8_to_pd8(_mm256_castsi256_ps(_mm512_castsi512_si256(col)))
                    },
                    |j, row_v| if j < r_rem {
                        // SAFETY: `check_2d_spans` proved `(r8 + j) * dst_rs + c + 8 <= dst.len()`.
                        unsafe { storeu_pd8_at(dst_ptr, d_base + j * dst_rs, row_v) };
                    }
                );
                c += 8;
            }
        }
        if c_rem > 0 {
            if r_rem * c_rem > 8 {
                let src_ptr = src.as_ptr();
                let (s_base, d_base) = (r8 + c8 * ld, r8 * dst_rs + c8);
                transpose8_f64!(
                    |k| if k < c_rem {
                        // SAFETY: `check_2d_spans` proved `(c8 + k) * ld + r8 + r_rem <= src.len()`.
                        let col = unsafe { maskz_loadu_f32x16_at(src_ptr, s_base + k * ld, r_rem) };
                        cvt_ps8_to_pd8(_mm256_castsi256_ps(_mm512_castsi512_si256(col)))
                    } else {
                        _mm512_setzero_pd()
                    },
                    |j, row_v| if j < r_rem {
                        let d_off = d_base + j * dst_rs;
                        storeu_f64_prefix_8(&mut dst[d_off..d_off + c_rem], row_v);
                    }
                );
            } else {
                copy_tail_rows(src, ld, (r8, r_rem), (c8, ncols), dst, dst_rs, f64::from);
            }
        }
    }
}

// ============================================================================
// Hoisted AVX2 Kernels (`8x8`/`4x4` `f32`, `4x4` `f64`, `4x4` `f32 -> f64`)
// ============================================================================

#[inline]
#[target_feature(enable = "avx2,fma")]
fn copy_1d_f32_avx2(src: &[f32], dst: &mut [f32]) {
    let ((s8, s_rem), (d8, d_rem)) = (src.as_chunks::<8>(), dst.as_chunks_mut::<8>());
    for (s, d) in s8.iter().zip(d8.iter_mut()) {
        storeu_f32x8_bits(d, loadu_f32x8_bits(s));
    }
    let ((s4, st), (d4, dt)) = (s_rem.as_chunks::<4>(), d_rem.as_chunks_mut::<4>());
    if let ([sv], [dv]) = (s4, d4) {
        storeu_f32x4_bits(dv, loadu_f32x4_bits(sv));
    }
    for (&sv, dv) in st.iter().zip(dt.iter_mut()) {
        *dv = f32_id(sv);
    }
}

#[target_feature(enable = "avx2,fma")]
fn transpose_f32_avx2(
    src: &[f32],
    ld: usize,
    (nrows, ncols): (usize, usize),
    dst: &mut [f32],
    dst_rs: usize,
) {
    prologue_1d_and_check!(src, ld, nrows, ncols, dst, dst_rs, copy_1d_f32_avx2, f32_id);
    let (r8, c8) = ((nrows / 8) * 8, (ncols / 8) * 8);
    let c_rem = ncols - c8;

    {
        let (src_ptr, dst_ptr) = (src.as_ptr(), dst.as_mut_ptr());
        for_each_tile!(
            r8,
            c8,
            8,
            8,
            ld >= 1024 && dst_rs < 1024,
            (32, 64),
            128,
            |r, c| {
                let (s_base, d_base) = (r + c * ld, r * dst_rs + c);
                transpose8_u32!(
                    |k| {
                        // SAFETY: `check_2d_spans` proved `(c + k) * ld + r + 8 <= src.len()`.
                        unsafe { loadu_f32x8_at(src_ptr, s_base + k * ld) }
                    },
                    |j, row_v| {
                        // SAFETY: `check_2d_spans` proved `(r + j) * dst_rs + c + 8 <= dst.len()`.
                        unsafe { storeu_f32x8_at(dst_ptr, d_base + j * dst_rs, row_v) };
                    }
                );
            }
        );
    }

    if r8 > 0 && c_rem > 0 {
        let src_ptr = src.as_ptr();
        let mut r = 0_usize;
        while r < r8 {
            let (s_base, d_base) = (r + c8 * ld, r * dst_rs + c8);
            transpose8_u32!(
                |k| if k < c_rem {
                    // SAFETY: `check_2d_spans` proved `(c8 + k) * ld + r + 8 <= src.len()`.
                    unsafe { loadu_f32x8_at(src_ptr, s_base + k * ld) }
                } else {
                    _mm256_setzero_si256()
                },
                |j, row_v| {
                    let d_off = d_base + j * dst_rs;
                    storeu_f32_prefix_8(&mut dst[d_off..d_off + c_rem], row_v);
                }
            );
            r += 8;
        }
    }

    let mut r_done = r8;
    if nrows - r_done >= 4 {
        let c4 = (ncols / 4) * 4;
        let mut c = 0_usize;
        while c < c4 {
            let cols: [__m128i; 4] = std::array::from_fn(|k| {
                let off = r_done + (c + k) * ld;
                loadu_f32x4_bits(&src[off..off + 4].as_chunks::<4>().0[0])
            });
            for (j, &row_v) in transpose4_u32(cols).iter().enumerate() {
                let d_off = (r_done + j) * dst_rs + c;
                storeu_f32x4_bits(&mut dst[d_off..d_off + 4].as_chunks_mut::<4>().0[0], row_v);
            }
            c += 4;
        }
        if c4 < ncols {
            copy_tail_rows(src, ld, (r_done, 4), (c4, ncols), dst, dst_rs, f32_id);
        }
        r_done += 4;
    }

    let r_tail = nrows - r_done;
    if r_tail > 0 {
        copy_tail_rows(src, ld, (r_done, r_tail), (0, ncols), dst, dst_rs, f32_id);
    }
}

#[inline]
#[target_feature(enable = "avx2,fma")]
fn copy_1d_f64_avx2(src: &[f64], dst: &mut [f64]) {
    let ((s4, s_rem), (d4, d_rem)) = (src.as_chunks::<4>(), dst.as_chunks_mut::<4>());
    for (s, d) in s4.iter().zip(d4.iter_mut()) {
        storeu_pd4(d, loadu_pd4(s));
    }
    for (&sv, dv) in s_rem.iter().zip(d_rem.iter_mut()) {
        *dv = f64_id(sv);
    }
}

#[inline]
#[target_feature(enable = "avx2,fma")]
fn copy_1d_widen_avx2(src: &[f32], dst: &mut [f64]) {
    let ((s4, s_rem), (d4, d_rem)) = (src.as_chunks::<4>(), dst.as_chunks_mut::<4>());
    for (s, d) in s4.iter().zip(d4.iter_mut()) {
        storeu_pd4(d, _mm256_cvtps_pd(loadu_ps4(s)));
    }
    for (&sv, dv) in s_rem.iter().zip(d_rem.iter_mut()) {
        *dv = f64::from(sv);
    }
}

macro_rules! impl_4x4_avx2_f64_out {
    ($fn_name:ident, $src_ty:ty, $copy1d:ident, $conv:expr, $dtlb_ld:expr, |$sp:ident, $off:ident| $load4:expr) => {
        #[target_feature(enable = "avx2,fma")]
        fn $fn_name(
            src: &[$src_ty],
            ld: usize,
            (nrows, ncols): (usize, usize),
            dst: &mut [f64],
            dst_rs: usize,
        ) {
            prologue_1d_and_check!(src, ld, nrows, ncols, dst, dst_rs, $copy1d, $conv);
            let (r4, c4) = ((nrows / 4) * 4, (ncols / 4) * 4);
            {
                let ($sp, dst_ptr) = (src.as_ptr(), dst.as_mut_ptr());
                for_each_tile!(
                    r4,
                    c4,
                    4,
                    4,
                    ld >= $dtlb_ld && dst_rs < 512,
                    (32, 32),
                    128,
                    |r, c| {
                        let (s_base, d_base) = (r + c * ld, r * dst_rs + c);
                        let c0 = eval_with_idx!($off, s_base, $load4);
                        let c1 = eval_with_idx!($off, s_base + ld, $load4);
                        let c2 = eval_with_idx!($off, s_base + 2 * ld, $load4);
                        let c3 = eval_with_idx!($off, s_base + 3 * ld, $load4);
                        let [r0, r1, r2, r3] = transpose4([c0, c1, c2, c3]);
                        // SAFETY: `check_2d_spans` proved `r * dst_rs + c + 4 <= dst.len()`.
                        unsafe { storeu_pd4_at(dst_ptr, d_base, r0) };
                        // SAFETY: `check_2d_spans` proved `(r + 1) * dst_rs + c + 4 <= dst.len()`.
                        unsafe { storeu_pd4_at(dst_ptr, d_base + dst_rs, r1) };
                        // SAFETY: `check_2d_spans` proved `(r + 2) * dst_rs + c + 4 <= dst.len()`.
                        unsafe { storeu_pd4_at(dst_ptr, d_base + 2 * dst_rs, r2) };
                        // SAFETY: `check_2d_spans` proved `(r + 3) * dst_rs + c + 4 <= dst.len()`.
                        unsafe { storeu_pd4_at(dst_ptr, d_base + 3 * dst_rs, r3) };
                    }
                );
            }
            if r4 > 0 && c4 < ncols {
                let mut r = 0_usize;
                while r < r4 {
                    copy_tail_rows(src, ld, (r, 4), (c4, ncols), dst, dst_rs, $conv);
                    r += 4;
                }
            }
            let r_rem = nrows - r4;
            if r_rem > 0 {
                copy_tail_rows(src, ld, (r4, r_rem), (0, ncols), dst, dst_rs, $conv);
            }
        }
    };
}

impl_4x4_avx2_f64_out!(
    transpose_f64_avx2,
    f64,
    copy_1d_f64_avx2,
    f64_id,
    512,
    |src_ptr, off| {
        // SAFETY: `check_2d_spans` proved `off + 4 <= src.len()`.
        unsafe { loadu_pd4_at(src_ptr, off) }
    }
);

impl_4x4_avx2_f64_out!(
    transpose_widen_avx2,
    f32,
    copy_1d_widen_avx2,
    f64::from,
    1024,
    |src_ptr, off| {
        // SAFETY: `check_2d_spans` proved `off + 4 <= src.len()`.
        _mm256_cvtps_pd(unsafe { loadu_ps4_at(src_ptr, off) })
    }
);

// ============================================================================
// Single-AtomicU8 Hoisted Dispatch Entry Point
// ============================================================================

#[inline(always)]
pub(super) fn try_transpose_col_to_row_x86<T: Float, U: Float>(
    src_data: &[T],
    ld: usize,
    dims: (usize, usize),
    dst_data: &mut [U],
    dst_rs: usize,
) -> bool {
    if dims.0 == 0 || dims.1 == 0 {
        return true;
    }
    if dims.0 >= 2
        && dims.1 >= 2
        && !check_2d_spans(src_data.len(), ld, dims, dst_data.len(), dst_rs)
    {
        return false;
    }
    let caps = avx512_caps();
    let min_zmm = if caps == 3 { ZMM_BLAS1_F64_MIN } else { 64 };
    let use_zmm = caps >= 2 && dims.0.saturating_mul(dims.1) >= min_zmm;

    macro_rules! dispatch_pair {
        ($src_ty:ty, $dst_ty:ty, $f512:ident, $f2:ident) => {
            if TypeId::of::<T>() == TypeId::of::<$src_ty>()
                && TypeId::of::<U>() == TypeId::of::<$dst_ty>()
            {
                let (Some(src), Some(dst)) = (
                    cast_slice::<T, $src_ty>(src_data),
                    cast_slice_mut::<U, $dst_ty>(dst_data),
                ) else {
                    return false;
                };
                if use_zmm {
                    // SAFETY: `caps >= 2` certified `avx512f,avx512dq,avx512vl,fma` at runtime.
                    unsafe { $f512(src, ld, dims, dst, dst_rs) };
                    return true;
                }
                if has_avx2_fma() {
                    // SAFETY: `has_avx2_fma()` certified `avx2,fma` at runtime.
                    unsafe { $f2(src, ld, dims, dst, dst_rs) };
                    return true;
                }
                return false;
            }
        };
    }

    dispatch_pair!(f32, f32, transpose_f32_avx512, transpose_f32_avx2);
    dispatch_pair!(f64, f64, transpose_f64_avx512, transpose_f64_avx2);
    dispatch_pair!(f32, f64, transpose_widen_avx512, transpose_widen_avx2);
    false
}

#[cfg(test)]
mod tests {
    use linearspan_core::{Mat, MatMut, MatRef};

    use super::{
        avx512_caps, has_avx2_fma, transpose_f32_avx2, transpose_f32_avx512, transpose_f64_avx2,
        transpose_f64_avx512, transpose_widen_avx2, transpose_widen_avx512,
        try_transpose_col_to_row_x86,
    };
    use crate::{
        l1d_tile_row_stride, transpose_tile_col_to_row, transpose_tile_col_to_row_widening,
        transpose_tile_row_to_col, transpose_tile_row_to_col_widening,
    };

    const CANARY_F32_BITS: u32 = 0xDEAD_BEEF;
    const CANARY_F64_BITS: u64 = 0xFFF8_0000_DEAD_BEEF;

    fn special_f32_12(idx: usize) -> f32 {
        match idx % 13 {
            0 => 0.0_f32,
            1 => -0.0_f32,
            2 => f32::from_bits(0x0000_0001),
            3 => f32::from_bits(0x8000_0001),
            4 => f32::from_bits(0x007F_FFFF),
            5 => f32::MAX,
            6 => f32::INFINITY,
            7 => f32::NEG_INFINITY,
            8 => f32::from_bits(0x7FC0_0123),
            9 => f32::from_bits(0xFFC0_7654),
            10 => f32::from_bits(0x7F80_0123),
            11 => f32::from_bits(0xFF80_0456),
            _ => (idx as f32) * 0.375 - 11.25,
        }
    }

    fn special_f64_12(idx: usize) -> f64 {
        match idx % 13 {
            0 => 0.0_f64,
            1 => -0.0_f64,
            2 => f64::from_bits(0x0000_0000_0000_0001),
            3 => f64::from_bits(0x8000_0000_0000_0001),
            4 => f64::from_bits(0x000F_FFFF_FFFF_FFFF),
            5 => f64::MAX,
            6 => f64::INFINITY,
            7 => f64::NEG_INFINITY,
            8 => f64::from_bits(0x7FF8_0000_0000_0123),
            9 => f64::from_bits(0xFFF8_0000_0000_7654),
            10 => f64::from_bits(0x7FF0_0000_0000_0123),
            11 => f64::from_bits(0xFFF0_0000_0000_0456),
            _ => (idx as f64) * 0.375 - 11.25,
        }
    }

    fn assert_f32_buf_and_canaries(
        buf: &[f32],
        src: &[f32],
        ld: usize,
        (m, n): (usize, usize),
        rs: usize,
        ctx: &str,
    ) {
        let span = if m == 0 || n == 0 {
            0
        } else {
            (m - 1) * rs + n
        };
        assert_eq!(buf[0].to_bits(), CANARY_F32_BITS, "{ctx}: prefix canary");
        assert_eq!(
            buf[1 + span].to_bits(),
            CANARY_F32_BITS,
            "{ctx}: suffix canary"
        );
        if m == 0 || n == 0 {
            return;
        }
        for r in 0..m {
            for c in 0..n {
                assert_eq!(
                    buf[1 + r * rs + c].to_bits(),
                    src[r + c * ld].to_bits(),
                    "{ctx}: mismatch at ({r}, {c}) for shape ({m}, {n}) ld={ld} rs={rs}"
                );
            }
            if r + 1 < m {
                for c in n..rs {
                    assert_eq!(
                        buf[1 + r * rs + c].to_bits(),
                        CANARY_F32_BITS,
                        "{ctx}: padding canary overwritten at ({r}, {c}) for ({m}, {n}) rs={rs}"
                    );
                }
            }
        }
    }

    fn assert_f64_buf_and_canaries(
        buf: &[f64],
        src: &[f64],
        ld: usize,
        (m, n): (usize, usize),
        rs: usize,
        ctx: &str,
    ) {
        let span = if m == 0 || n == 0 {
            0
        } else {
            (m - 1) * rs + n
        };
        assert_eq!(buf[0].to_bits(), CANARY_F64_BITS, "{ctx}: prefix canary");
        assert_eq!(
            buf[1 + span].to_bits(),
            CANARY_F64_BITS,
            "{ctx}: suffix canary"
        );
        if m == 0 || n == 0 {
            return;
        }
        for r in 0..m {
            for c in 0..n {
                assert_eq!(
                    buf[1 + r * rs + c].to_bits(),
                    src[r + c * ld].to_bits(),
                    "{ctx}: mismatch at ({r}, {c}) for shape ({m}, {n}) ld={ld} rs={rs}"
                );
            }
            if r + 1 < m {
                for c in n..rs {
                    assert_eq!(
                        buf[1 + r * rs + c].to_bits(),
                        CANARY_F64_BITS,
                        "{ctx}: padding canary overwritten at ({r}, {c}) for ({m}, {n}) rs={rs}"
                    );
                }
            }
        }
    }

    fn assert_widen_buf_and_canaries(
        buf: &[f64],
        src: &[f32],
        ld: usize,
        (m, n): (usize, usize),
        rs: usize,
        ctx: &str,
    ) {
        let span = if m == 0 || n == 0 {
            0
        } else {
            (m - 1) * rs + n
        };
        assert_eq!(buf[0].to_bits(), CANARY_F64_BITS, "{ctx}: prefix canary");
        assert_eq!(
            buf[1 + span].to_bits(),
            CANARY_F64_BITS,
            "{ctx}: suffix canary"
        );
        if m == 0 || n == 0 {
            return;
        }
        for r in 0..m {
            for c in 0..n {
                let got = buf[1 + r * rs + c];
                let want = f64::from(src[r + c * ld]);
                assert!(
                    got.to_bits() == want.to_bits() || (got.is_nan() && want.is_nan()),
                    "{ctx}: widen mismatch at ({r}, {c}) for ({m}, {n}) ld={ld} rs={rs}"
                );
            }
            if r + 1 < m {
                for c in n..rs {
                    assert_eq!(
                        buf[1 + r * rs + c].to_bits(),
                        CANARY_F64_BITS,
                        "{ctx}: widen padding canary overwritten at ({r}, {c}) for ({m}, {n})"
                    );
                }
            }
        }
    }

    #[test]
    fn exhaustive_regimes_avx512_and_avx2_direct_and_public_parity() {
        let has_512 = avx512_caps() >= 2;
        let has_2 = has_avx2_fma();
        if !has_512 && !has_2 {
            return;
        }
        let dims: &[usize] = if cfg!(miri) {
            &[0, 1, 3, 4, 7, 8, 9, 12, 15, 16, 17, 32, 33]
        } else {
            &[
                0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 20, 30, 32, 33, 48,
                63, 64, 65,
            ]
        };
        let canary32 = f32::from_bits(CANARY_F32_BITS);
        let canary64 = f64::from_bits(CANARY_F64_BITS);

        for &m in dims {
            for &n in dims {
                if cfg!(miri) && m > 17 && n > 17 && m != n {
                    continue;
                }
                let ld_packed = m.max(1);
                let ld_pad = m + 3;
                let rs_l1d = l1d_tile_row_stride(n);
                let rs_extra = rs_l1d + 3;

                let stride_pairs: &[(usize, usize)] = if m <= 1 || n <= 1 {
                    &[(ld_packed, rs_l1d), (ld_pad, rs_extra)]
                } else {
                    &[(ld_pad, rs_l1d), (ld_packed, rs_extra)]
                };

                for &(ld, rs) in stride_pairs {
                    let src_span = if m == 0 || n == 0 {
                        0
                    } else {
                        (n - 1) * ld + m
                    };
                    let dst_span = if m == 0 || n == 0 {
                        0
                    } else {
                        (m - 1) * rs + n
                    };

                    let mut src32 = vec![canary32; src_span];
                    let mut src64 = vec![canary64; src_span];
                    for c in 0..n {
                        for r in 0..m {
                            src32[r + c * ld] = special_f32_12(r * 31 + c * 17 + m + n);
                            src64[r + c * ld] = special_f64_12(r * 37 + c * 19 + m + n);
                        }
                    }

                    if has_512 {
                        let mut out32 = vec![canary32; dst_span + 2];
                        // SAFETY: `avx512_caps() >= 2` verified above; spans are in-bounds.
                        unsafe {
                            transpose_f32_avx512(
                                &src32,
                                ld,
                                (m, n),
                                &mut out32[1..1 + dst_span],
                                rs,
                            );
                        }
                        assert_f32_buf_and_canaries(&out32, &src32, ld, (m, n), rs, "f32_avx512");

                        let mut out64 = vec![canary64; dst_span + 2];
                        // SAFETY: `avx512_caps() >= 2` verified above; spans are in-bounds.
                        unsafe {
                            transpose_f64_avx512(
                                &src64,
                                ld,
                                (m, n),
                                &mut out64[1..1 + dst_span],
                                rs,
                            );
                        }
                        assert_f64_buf_and_canaries(&out64, &src64, ld, (m, n), rs, "f64_avx512");

                        let mut out_w = vec![canary64; dst_span + 2];
                        // SAFETY: `avx512_caps() >= 2` verified above; spans are in-bounds.
                        unsafe {
                            transpose_widen_avx512(
                                &src32,
                                ld,
                                (m, n),
                                &mut out_w[1..1 + dst_span],
                                rs,
                            );
                        }
                        assert_widen_buf_and_canaries(
                            &out_w,
                            &src32,
                            ld,
                            (m, n),
                            rs,
                            "widen_avx512",
                        );
                    }

                    if has_2 {
                        let mut out32 = vec![canary32; dst_span + 2];
                        // SAFETY: `has_avx2_fma()` verified above; spans are in-bounds.
                        unsafe {
                            transpose_f32_avx2(&src32, ld, (m, n), &mut out32[1..1 + dst_span], rs);
                        }
                        assert_f32_buf_and_canaries(&out32, &src32, ld, (m, n), rs, "f32_avx2");

                        let mut out64 = vec![canary64; dst_span + 2];
                        // SAFETY: `has_avx2_fma()` verified above; spans are in-bounds.
                        unsafe {
                            transpose_f64_avx2(&src64, ld, (m, n), &mut out64[1..1 + dst_span], rs);
                        }
                        assert_f64_buf_and_canaries(&out64, &src64, ld, (m, n), rs, "f64_avx2");

                        let mut out_w = vec![canary64; dst_span + 2];
                        // SAFETY: `has_avx2_fma()` verified above; spans are in-bounds.
                        unsafe {
                            transpose_widen_avx2(
                                &src32,
                                ld,
                                (m, n),
                                &mut out_w[1..1 + dst_span],
                                rs,
                            );
                        }
                        assert_widen_buf_and_canaries(&out_w, &src32, ld, (m, n), rs, "widen_avx2");
                    }

                    let ld_view = ld.max(m).max(1);
                    let rs_view = rs.max(1);
                    let src32_view = MatRef::from_strided_slice(&src32, m, n, 1, ld_view).unwrap();
                    let mut pub_rm32 = vec![canary32; dst_span + 2];
                    let dst_rm32 = MatMut::from_strided_slice_mut(
                        &mut pub_rm32[1..1 + dst_span],
                        m,
                        n,
                        rs_view,
                        1,
                    )
                    .unwrap();
                    transpose_tile_col_to_row(src32_view, dst_rm32).unwrap();
                    assert_f32_buf_and_canaries(&pub_rm32, &src32, ld, (m, n), rs, "pub_cm_rm32");

                    let mut pub_w = vec![canary64; dst_span + 2];
                    let dst_w = MatMut::from_strided_slice_mut(
                        &mut pub_w[1..1 + dst_span],
                        m,
                        n,
                        rs_view,
                        1,
                    )
                    .unwrap();
                    transpose_tile_col_to_row_widening(src32_view, dst_w).unwrap();
                    assert_widen_buf_and_canaries(&pub_w, &src32, ld, (m, n), rs, "pub_cm_rm_w");

                    let rm32_view =
                        MatRef::from_strided_slice(&pub_rm32[1..1 + dst_span], m, n, rs_view, 1)
                            .unwrap();
                    let mut pub_cm32 = vec![canary32; src_span + 2];
                    let dst_cm32 = MatMut::from_strided_slice_mut(
                        &mut pub_cm32[1..1 + src_span],
                        m,
                        n,
                        1,
                        ld_view,
                    )
                    .unwrap();
                    transpose_tile_row_to_col(rm32_view, dst_cm32).unwrap();
                    assert_eq!(pub_cm32[0].to_bits(), CANARY_F32_BITS);
                    assert_eq!(pub_cm32[1 + src_span].to_bits(), CANARY_F32_BITS);
                    for c in 0..n {
                        for r in 0..m {
                            assert_eq!(
                                pub_cm32[1 + r + c * ld].to_bits(),
                                src32[r + c * ld].to_bits()
                            );
                        }
                    }

                    let mut pub_cm_w = vec![canary64; src_span + 2];
                    let dst_cm_w = MatMut::from_strided_slice_mut(
                        &mut pub_cm_w[1..1 + src_span],
                        m,
                        n,
                        1,
                        ld_view,
                    )
                    .unwrap();
                    transpose_tile_row_to_col_widening(rm32_view, dst_cm_w).unwrap();
                    assert_eq!(pub_cm_w[0].to_bits(), CANARY_F64_BITS);
                    assert_eq!(pub_cm_w[1 + src_span].to_bits(), CANARY_F64_BITS);
                    for c in 0..n {
                        for r in 0..m {
                            let got = pub_cm_w[1 + r + c * ld];
                            let want = f64::from(src32[r + c * ld]);
                            assert!(
                                got.to_bits() == want.to_bits() || (got.is_nan() && want.is_nan())
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn large_pow2_vs_odd_ld_dtlb_blocked_paths_and_subrows() {
        let has_512 = avx512_caps() >= 2;
        let has_2 = has_avx2_fma();
        if !has_512 && !has_2 {
            return;
        }
        let strides: &[usize] = if cfg!(miri) {
            &[1024, 1025]
        } else {
            &[65_536, 65_537]
        };
        let shapes: &[(usize, usize)] = if cfg!(miri) {
            &[(17, 19), (32, 7), (32, 32)]
        } else {
            &[(17, 19), (64, 7), (64, 16), (64, 32), (64, 33), (64, 64)]
        };
        let canary32 = f32::from_bits(CANARY_F32_BITS);
        let canary64 = f64::from_bits(CANARY_F64_BITS);

        for &ld in strides {
            for &(m, n) in shapes {
                let src_span = (n - 1) * ld + m;
                let rs = l1d_tile_row_stride(n);
                let dst_span = (m - 1) * rs + n;
                let mut src32 = vec![canary32; src_span];
                let mut src64 = vec![canary64; src_span];
                for c in 0..n {
                    for r in 0..m {
                        src32[r + c * ld] = special_f32_12(r * 23 + c * 11);
                        src64[r + c * ld] = special_f64_12(r * 29 + c * 13);
                    }
                }

                let mut out32 = vec![canary32; dst_span + 2];
                assert!(try_transpose_col_to_row_x86(
                    &src32,
                    ld,
                    (m, n),
                    &mut out32[1..1 + dst_span],
                    rs,
                ));
                assert_f32_buf_and_canaries(&out32, &src32, ld, (m, n), rs, "large_ld_f32");

                let mut out64 = vec![canary64; dst_span + 2];
                assert!(try_transpose_col_to_row_x86(
                    &src64,
                    ld,
                    (m, n),
                    &mut out64[1..1 + dst_span],
                    rs,
                ));
                assert_f64_buf_and_canaries(&out64, &src64, ld, (m, n), rs, "large_ld_f64");

                let mut out_w = vec![canary64; dst_span + 2];
                assert!(try_transpose_col_to_row_x86(
                    &src32,
                    ld,
                    (m, n),
                    &mut out_w[1..1 + dst_span],
                    rs,
                ));
                assert_widen_buf_and_canaries(&out_w, &src32, ld, (m, n), rs, "large_ld_widen");

                let rm32 =
                    MatRef::from_strided_slice(&out32[1..1 + dst_span], m, n, rs, 1).unwrap();
                let mut rt32 = vec![canary32; src_span + 2];
                let dst_cm =
                    MatMut::from_strided_slice_mut(&mut rt32[1..1 + src_span], m, n, 1, ld)
                        .unwrap();
                transpose_tile_row_to_col(rm32, dst_cm).unwrap();
                assert_eq!(rt32[0].to_bits(), CANARY_F32_BITS);
                assert_eq!(rt32[1 + src_span].to_bits(), CANARY_F32_BITS);
                for c in 0..n {
                    for r in 0..m {
                        assert_eq!(rt32[1 + r + c * ld].to_bits(), src32[r + c * ld].to_bits());
                    }
                }
            }
        }

        let h = if cfg!(miri) { 17 } else { 64 };
        let full = Mat::<f32>::from_fn(h + 9, 33, |r, c| special_f32_12(r * 13 + c * 7));
        let sub = full.as_ref().subrows(5, h).unwrap();
        let rs = l1d_tile_row_stride(33);
        let span = (h - 1) * rs + 33;
        let mut out = vec![canary32; span + 2];
        let dst = MatMut::from_strided_slice_mut(&mut out[1..1 + span], h, 33, rs, 1).unwrap();
        transpose_tile_col_to_row(sub, dst).unwrap();
        assert_eq!(out[0].to_bits(), CANARY_F32_BITS);
        assert_eq!(out[1 + span].to_bits(), CANARY_F32_BITS);
        for r in 0..h {
            for c in 0..33 {
                assert_eq!(out[1 + r * rs + c].to_bits(), sub[(r, c)].to_bits());
            }
        }
    }

    #[test]
    fn heavy_license_gate_and_small_tile_dispatch_preserve_zero_ulp_parity() {
        let caps = avx512_caps();
        if caps < 2 && !has_avx2_fma() {
            return;
        }
        let heavy = super::super::x86_avx512::cpuid_has_heavy_avx512_license();
        assert_eq!(heavy, caps == 3);

        let canary32 = f32::from_bits(CANARY_F32_BITS);
        let canary64 = f64::from_bits(CANARY_F64_BITS);
        for &(m, n) in &[
            (4_usize, 4_usize),
            (8, 8),
            (64, 1),
            (1, 64),
            (64, 2),
            (8, 15),
        ] {
            let ld = m + 2;
            let rs = l1d_tile_row_stride(n) + 1;
            let src_span = (n - 1) * ld + m;
            let dst_span = (m - 1) * rs + n;
            let mut src32 = vec![canary32; src_span];
            let mut src64 = vec![canary64; src_span];
            for c in 0..n {
                for r in 0..m {
                    src32[r + c * ld] = special_f32_12(r * 19 + c * 5);
                    src64[r + c * ld] = special_f64_12(r * 23 + c * 7);
                }
            }

            let mut out32 = vec![canary32; dst_span + 2];
            assert!(try_transpose_col_to_row_x86(
                &src32,
                ld,
                (m, n),
                &mut out32[1..1 + dst_span],
                rs,
            ));
            assert_f32_buf_and_canaries(&out32, &src32, ld, (m, n), rs, "gate_f32");

            let mut out64 = vec![canary64; dst_span + 2];
            assert!(try_transpose_col_to_row_x86(
                &src64,
                ld,
                (m, n),
                &mut out64[1..1 + dst_span],
                rs,
            ));
            assert_f64_buf_and_canaries(&out64, &src64, ld, (m, n), rs, "gate_f64");

            let mut out_w = vec![canary64; dst_span + 2];
            assert!(try_transpose_col_to_row_x86(
                &src32,
                ld,
                (m, n),
                &mut out_w[1..1 + dst_span],
                rs,
            ));
            assert_widen_buf_and_canaries(&out_w, &src32, ld, (m, n), rs, "gate_widen");
        }
    }
}
