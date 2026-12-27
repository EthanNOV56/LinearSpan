//! Quarantined `x86_64` AVX2+FMA (`4 x f64` / `8 x f32`) `SimdFloat` backend and
//! strict-provenance slice drivers.
//!
//! Every lane primitive is `#[inline(always)]` and invoked strictly from inside
//! `#[target_feature(enable = "avx2,fma")]` drivers gated by `has_avx2_fma()`. Main loops
//! unroll `2 x LANES` over safe `as_chunks` / `as_chunks_mut` slices, followed by a single
//! `LANES` step and a hardware-FMA scalar tail (`0` past-the-end reads/writes).

#![allow(
    unsafe_code,
    reason = "Quarantined runtime-checked x86_64 AVX2+FMA SimdFloat backend and strict-provenance slice drivers."
)]
#![allow(
    unused_unsafe,
    reason = "AVX2+FMA intrinsics are safe when compiled with -C target-feature=+avx2,+fma (e.g. miri-avx2) but require unsafe inside trait methods on baseline builds."
)]

use std::arch::x86_64::{
    __m256, __m256d, __m256i, _CMP_EQ_OQ, _CMP_GT_OQ, _CMP_LT_OQ, _CMP_UNORD_Q, _mm256_add_epi32,
    _mm256_add_epi64, _mm256_add_pd, _mm256_add_ps, _mm256_and_pd, _mm256_and_ps, _mm256_and_si256,
    _mm256_blendv_pd, _mm256_blendv_ps, _mm256_castpd_si256, _mm256_castps_si256,
    _mm256_castsi256_pd, _mm256_castsi256_ps, _mm256_cmp_pd, _mm256_cmp_ps, _mm256_cvtepi32_ps,
    _mm256_div_pd, _mm256_div_ps, _mm256_fmadd_pd, _mm256_fmadd_ps, _mm256_fnmadd_pd,
    _mm256_fnmadd_ps, _mm256_loadu_pd, _mm256_loadu_ps, _mm256_mul_pd, _mm256_mul_ps, _mm256_or_pd,
    _mm256_or_ps, _mm256_set1_epi32, _mm256_set1_epi64x, _mm256_set1_pd, _mm256_set1_ps,
    _mm256_slli_epi32, _mm256_slli_epi64, _mm256_sqrt_pd, _mm256_sqrt_ps, _mm256_srli_epi32,
    _mm256_srli_epi64, _mm256_storeu_pd, _mm256_storeu_ps, _mm256_sub_epi32, _mm256_sub_epi64,
    _mm256_sub_pd, _mm256_sub_ps, _mm256_xor_pd, _mm256_xor_ps,
};

use super::scalar::{self, ScalarF32, ScalarF64};
use super::{SimdFloat, UnaryF32Op, UnaryF64Op};

/// Runtime check for `x86_64` AVX2 + FMA support.
#[inline]
#[must_use]
pub(crate) fn has_avx2_fma() -> bool {
    std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
}

/// `4 x f64` AVX2+FMA vector lane wrapper.
#[derive(Clone, Copy)]
#[repr(transparent)]
pub(super) struct Avx2F64(__m256d);

impl Avx2F64 {
    #[inline(always)]
    pub(super) fn from_raw(v: __m256d) -> Self {
        Self(v)
    }

    #[inline(always)]
    pub(super) fn into_raw(self) -> __m256d {
        self.0
    }
}

/// `8 x f32` AVX2+FMA vector lane wrapper.
#[derive(Clone, Copy)]
#[repr(transparent)]
pub(super) struct Avx2F32(__m256);

impl Avx2F32 {
    #[inline(always)]
    pub(super) fn from_raw(v: __m256) -> Self {
        Self(v)
    }

    #[inline(always)]
    pub(super) fn into_raw(self) -> __m256 {
        self.0
    }
}

impl SimdFloat for Avx2F64 {
    type Scalar = f64;
    type ScalarBits = u64;
    type Bits = __m256i;
    type Mask = __m256d;
    const LANES: usize = 4;

    #[inline(always)]
    fn splat(v: f64) -> Self {
        // SAFETY: Only invoked inside `#[target_feature(enable = "avx2,fma")]` drivers; register-only.
        Self(unsafe { _mm256_set1_pd(v) })
    }

    #[inline(always)]
    fn splat_bits(v: u64) -> __m256i {
        // SAFETY: Only invoked inside `#[target_feature(enable = "avx2,fma")]` drivers; register-only.
        unsafe { _mm256_set1_epi64x(v as i64) }
    }

    #[inline(always)]
    fn add(self, rhs: Self) -> Self {
        // SAFETY: Only invoked inside `#[target_feature(enable = "avx2,fma")]` drivers; register-only.
        Self(unsafe { _mm256_add_pd(self.0, rhs.0) })
    }

    #[inline(always)]
    fn sub(self, rhs: Self) -> Self {
        // SAFETY: Only invoked inside `#[target_feature(enable = "avx2,fma")]` drivers; register-only.
        Self(unsafe { _mm256_sub_pd(self.0, rhs.0) })
    }

    #[inline(always)]
    fn mul(self, rhs: Self) -> Self {
        // SAFETY: Only invoked inside `#[target_feature(enable = "avx2,fma")]` drivers; register-only.
        Self(unsafe { _mm256_mul_pd(self.0, rhs.0) })
    }

    #[inline(always)]
    fn div(self, rhs: Self) -> Self {
        // SAFETY: Only invoked inside `#[target_feature(enable = "avx2,fma")]` drivers; register-only.
        Self(unsafe { _mm256_div_pd(self.0, rhs.0) })
    }

    #[inline(always)]
    fn sqrt(self) -> Self {
        // SAFETY: Only invoked inside `#[target_feature(enable = "avx2,fma")]` drivers; register-only.
        Self(unsafe { _mm256_sqrt_pd(self.0) })
    }

    #[inline(always)]
    fn neg(self) -> Self {
        let sign = Self::splat(-0.0).0;
        // SAFETY: Only invoked inside `#[target_feature(enable = "avx2,fma")]` drivers; register-only.
        Self(unsafe { _mm256_xor_pd(self.0, sign) })
    }

    #[inline(always)]
    fn abs(self) -> Self {
        let mask = Self::from_bits(Self::splat_bits(u64::MAX >> 1)).0;
        // SAFETY: Only invoked inside `#[target_feature(enable = "avx2,fma")]` drivers; register-only.
        Self(unsafe { _mm256_and_pd(self.0, mask) })
    }

    #[inline(always)]
    fn fmadd(self, b: Self, c: Self) -> Self {
        // SAFETY: Only invoked inside `#[target_feature(enable = "avx2,fma")]` drivers; register-only.
        Self(unsafe { _mm256_fmadd_pd(self.0, b.0, c.0) })
    }

    #[inline(always)]
    fn fnmadd(self, b: Self, c: Self) -> Self {
        // SAFETY: Only invoked inside `#[target_feature(enable = "avx2,fma")]` drivers; register-only.
        Self(unsafe { _mm256_fnmadd_pd(self.0, b.0, c.0) })
    }

    #[inline(always)]
    fn to_bits(self) -> __m256i {
        // SAFETY: Only invoked inside `#[target_feature(enable = "avx2,fma")]` drivers; register-only.
        unsafe { _mm256_castpd_si256(self.0) }
    }

    #[inline(always)]
    fn from_bits(bits: __m256i) -> Self {
        // SAFETY: Only invoked inside `#[target_feature(enable = "avx2,fma")]` drivers; register-only.
        Self(unsafe { _mm256_castsi256_pd(bits) })
    }

    #[inline(always)]
    fn from_small_int(k: __m256i) -> Self {
        // Magic bias 1.5 * 2^52 (`0x4338_0000_0000_0000`) converts signed two's-complement
        // 64-bit lanes with `|k| <= 2^51` exactly in 2 ops with zero cross-lane permutes.
        const MAGIC_BITS: u64 = 0x4338_0000_0000_0000;
        let biased = Self::bits_add(k, Self::splat_bits(MAGIC_BITS));
        Self::from_bits(biased).sub(Self::splat(f64::from_bits(MAGIC_BITS)))
    }

    #[inline(always)]
    fn bits_add(a: __m256i, b: __m256i) -> __m256i {
        // SAFETY: Only invoked inside `#[target_feature(enable = "avx2,fma")]` drivers; register-only.
        unsafe { _mm256_add_epi64(a, b) }
    }

    #[inline(always)]
    fn bits_sub(a: __m256i, b: __m256i) -> __m256i {
        // SAFETY: Only invoked inside `#[target_feature(enable = "avx2,fma")]` drivers; register-only.
        unsafe { _mm256_sub_epi64(a, b) }
    }

    #[inline(always)]
    fn bits_and(a: __m256i, b: __m256i) -> __m256i {
        // SAFETY: Only invoked inside `#[target_feature(enable = "avx2,fma")]` drivers; register-only.
        unsafe { _mm256_and_si256(a, b) }
    }

    #[inline(always)]
    fn bits_shr_u1(a: __m256i) -> __m256i {
        // SAFETY: Only invoked inside `#[target_feature(enable = "avx2,fma")]` drivers; register-only.
        unsafe { _mm256_srli_epi64::<1>(a) }
    }

    #[inline(always)]
    fn bits_shl_mant(a: __m256i) -> __m256i {
        // SAFETY: Only invoked inside `#[target_feature(enable = "avx2,fma")]` drivers; register-only.
        unsafe { _mm256_slli_epi64::<52>(a) }
    }

    #[inline(always)]
    fn bits_shr_u_mant(a: __m256i) -> __m256i {
        // SAFETY: Only invoked inside `#[target_feature(enable = "avx2,fma")]` drivers; register-only.
        unsafe { _mm256_srli_epi64::<52>(a) }
    }

    #[inline(always)]
    fn cmp_eq(self, rhs: Self) -> __m256d {
        // SAFETY: Only invoked inside `#[target_feature(enable = "avx2,fma")]` drivers; register-only.
        unsafe { _mm256_cmp_pd::<_CMP_EQ_OQ>(self.0, rhs.0) }
    }

    #[inline(always)]
    fn cmp_lt(self, rhs: Self) -> __m256d {
        // SAFETY: Only invoked inside `#[target_feature(enable = "avx2,fma")]` drivers; register-only.
        unsafe { _mm256_cmp_pd::<_CMP_LT_OQ>(self.0, rhs.0) }
    }

    #[inline(always)]
    fn cmp_gt(self, rhs: Self) -> __m256d {
        // SAFETY: Only invoked inside `#[target_feature(enable = "avx2,fma")]` drivers; register-only.
        unsafe { _mm256_cmp_pd::<_CMP_GT_OQ>(self.0, rhs.0) }
    }

    #[inline(always)]
    fn is_nan(self) -> __m256d {
        // SAFETY: Only invoked inside `#[target_feature(enable = "avx2,fma")]` drivers; register-only.
        unsafe { _mm256_cmp_pd::<_CMP_UNORD_Q>(self.0, self.0) }
    }

    #[inline(always)]
    fn mask_or(a: __m256d, b: __m256d) -> __m256d {
        // SAFETY: Only invoked inside `#[target_feature(enable = "avx2,fma")]` drivers; register-only.
        unsafe { _mm256_or_pd(a, b) }
    }

    #[inline(always)]
    fn select(mask: __m256d, if_true: Self, if_false: Self) -> Self {
        // SAFETY: Only invoked inside `#[target_feature(enable = "avx2,fma")]` drivers; register-only.
        Self(unsafe { _mm256_blendv_pd(if_false.0, if_true.0, mask) })
    }

    #[inline(always)]
    fn select_bits(mask: __m256d, if_true: __m256i, if_false: __m256i) -> __m256i {
        Self::select(mask, Self::from_bits(if_true), Self::from_bits(if_false)).to_bits()
    }
}

impl SimdFloat for Avx2F32 {
    type Scalar = f32;
    type ScalarBits = u32;
    type Bits = __m256i;
    type Mask = __m256;
    const LANES: usize = 8;

    #[inline(always)]
    fn splat(v: f32) -> Self {
        // SAFETY: Only invoked inside `#[target_feature(enable = "avx2,fma")]` drivers; register-only.
        Self(unsafe { _mm256_set1_ps(v) })
    }

    #[inline(always)]
    fn splat_bits(v: u32) -> __m256i {
        // SAFETY: Only invoked inside `#[target_feature(enable = "avx2,fma")]` drivers; register-only.
        unsafe { _mm256_set1_epi32(v as i32) }
    }

    #[inline(always)]
    fn add(self, rhs: Self) -> Self {
        // SAFETY: Only invoked inside `#[target_feature(enable = "avx2,fma")]` drivers; register-only.
        Self(unsafe { _mm256_add_ps(self.0, rhs.0) })
    }

    #[inline(always)]
    fn sub(self, rhs: Self) -> Self {
        // SAFETY: Only invoked inside `#[target_feature(enable = "avx2,fma")]` drivers; register-only.
        Self(unsafe { _mm256_sub_ps(self.0, rhs.0) })
    }

    #[inline(always)]
    fn mul(self, rhs: Self) -> Self {
        // SAFETY: Only invoked inside `#[target_feature(enable = "avx2,fma")]` drivers; register-only.
        Self(unsafe { _mm256_mul_ps(self.0, rhs.0) })
    }

    #[inline(always)]
    fn div(self, rhs: Self) -> Self {
        // SAFETY: Only invoked inside `#[target_feature(enable = "avx2,fma")]` drivers; register-only.
        Self(unsafe { _mm256_div_ps(self.0, rhs.0) })
    }

    #[inline(always)]
    fn sqrt(self) -> Self {
        // SAFETY: Only invoked inside `#[target_feature(enable = "avx2,fma")]` drivers; register-only.
        Self(unsafe { _mm256_sqrt_ps(self.0) })
    }

    #[inline(always)]
    fn neg(self) -> Self {
        let sign = Self::splat(-0.0).0;
        // SAFETY: Only invoked inside `#[target_feature(enable = "avx2,fma")]` drivers; register-only.
        Self(unsafe { _mm256_xor_ps(self.0, sign) })
    }

    #[inline(always)]
    fn abs(self) -> Self {
        let mask = Self::from_bits(Self::splat_bits(u32::MAX >> 1)).0;
        // SAFETY: Only invoked inside `#[target_feature(enable = "avx2,fma")]` drivers; register-only.
        Self(unsafe { _mm256_and_ps(self.0, mask) })
    }

    #[inline(always)]
    fn fmadd(self, b: Self, c: Self) -> Self {
        // SAFETY: Only invoked inside `#[target_feature(enable = "avx2,fma")]` drivers; register-only.
        Self(unsafe { _mm256_fmadd_ps(self.0, b.0, c.0) })
    }

    #[inline(always)]
    fn fnmadd(self, b: Self, c: Self) -> Self {
        // SAFETY: Only invoked inside `#[target_feature(enable = "avx2,fma")]` drivers; register-only.
        Self(unsafe { _mm256_fnmadd_ps(self.0, b.0, c.0) })
    }

    #[inline(always)]
    fn to_bits(self) -> __m256i {
        // SAFETY: Only invoked inside `#[target_feature(enable = "avx2,fma")]` drivers; register-only.
        unsafe { _mm256_castps_si256(self.0) }
    }

    #[inline(always)]
    fn from_bits(bits: __m256i) -> Self {
        // SAFETY: Only invoked inside `#[target_feature(enable = "avx2,fma")]` drivers; register-only.
        Self(unsafe { _mm256_castsi256_ps(bits) })
    }

    #[inline(always)]
    fn from_small_int(k: __m256i) -> Self {
        // SAFETY: Only invoked inside `#[target_feature(enable = "avx2,fma")]` drivers; register-only.
        Self(unsafe { _mm256_cvtepi32_ps(k) })
    }

    #[inline(always)]
    fn bits_add(a: __m256i, b: __m256i) -> __m256i {
        // SAFETY: Only invoked inside `#[target_feature(enable = "avx2,fma")]` drivers; register-only.
        unsafe { _mm256_add_epi32(a, b) }
    }

    #[inline(always)]
    fn bits_sub(a: __m256i, b: __m256i) -> __m256i {
        // SAFETY: Only invoked inside `#[target_feature(enable = "avx2,fma")]` drivers; register-only.
        unsafe { _mm256_sub_epi32(a, b) }
    }

    #[inline(always)]
    fn bits_and(a: __m256i, b: __m256i) -> __m256i {
        // SAFETY: Only invoked inside `#[target_feature(enable = "avx2,fma")]` drivers; register-only.
        unsafe { _mm256_and_si256(a, b) }
    }

    #[inline(always)]
    fn bits_shr_u1(a: __m256i) -> __m256i {
        // SAFETY: Only invoked inside `#[target_feature(enable = "avx2,fma")]` drivers; register-only.
        unsafe { _mm256_srli_epi32::<1>(a) }
    }

    #[inline(always)]
    fn bits_shl_mant(a: __m256i) -> __m256i {
        // SAFETY: Only invoked inside `#[target_feature(enable = "avx2,fma")]` drivers; register-only.
        unsafe { _mm256_slli_epi32::<23>(a) }
    }

    #[inline(always)]
    fn bits_shr_u_mant(a: __m256i) -> __m256i {
        // SAFETY: Only invoked inside `#[target_feature(enable = "avx2,fma")]` drivers; register-only.
        unsafe { _mm256_srli_epi32::<23>(a) }
    }

    #[inline(always)]
    fn cmp_eq(self, rhs: Self) -> __m256 {
        // SAFETY: Only invoked inside `#[target_feature(enable = "avx2,fma")]` drivers; register-only.
        unsafe { _mm256_cmp_ps::<_CMP_EQ_OQ>(self.0, rhs.0) }
    }

    #[inline(always)]
    fn cmp_lt(self, rhs: Self) -> __m256 {
        // SAFETY: Only invoked inside `#[target_feature(enable = "avx2,fma")]` drivers; register-only.
        unsafe { _mm256_cmp_ps::<_CMP_LT_OQ>(self.0, rhs.0) }
    }

    #[inline(always)]
    fn cmp_gt(self, rhs: Self) -> __m256 {
        // SAFETY: Only invoked inside `#[target_feature(enable = "avx2,fma")]` drivers; register-only.
        unsafe { _mm256_cmp_ps::<_CMP_GT_OQ>(self.0, rhs.0) }
    }

    #[inline(always)]
    fn is_nan(self) -> __m256 {
        // SAFETY: Only invoked inside `#[target_feature(enable = "avx2,fma")]` drivers; register-only.
        unsafe { _mm256_cmp_ps::<_CMP_UNORD_Q>(self.0, self.0) }
    }

    #[inline(always)]
    fn mask_or(a: __m256, b: __m256) -> __m256 {
        // SAFETY: Only invoked inside `#[target_feature(enable = "avx2,fma")]` drivers; register-only.
        unsafe { _mm256_or_ps(a, b) }
    }

    #[inline(always)]
    fn select(mask: __m256, if_true: Self, if_false: Self) -> Self {
        // SAFETY: Only invoked inside `#[target_feature(enable = "avx2,fma")]` drivers; register-only.
        Self(unsafe { _mm256_blendv_ps(if_false.0, if_true.0, mask) })
    }

    #[inline(always)]
    fn select_bits(mask: __m256, if_true: __m256i, if_false: __m256i) -> __m256i {
        Self::select(mask, Self::from_bits(if_true), Self::from_bits(if_false)).to_bits()
    }
}

#[inline]
#[target_feature(enable = "avx2,fma")]
fn loadu_pd4(src: &[f64; 4]) -> __m256d {
    let ptr = src.as_ptr();
    // SAFETY: `src` is a live shared `[f64; 4]` (32 initialized bytes with valid provenance);
    // `_mm256_loadu_pd` requires no 32-byte alignment and `avx2` is enabled.
    unsafe { _mm256_loadu_pd(ptr) }
}

#[inline]
#[target_feature(enable = "avx2,fma")]
fn storeu_pd4(dst: &mut [f64; 4], vals: __m256d) {
    let ptr = dst.as_mut_ptr();
    // SAFETY: `dst` is an exclusive mutable `[f64; 4]` (32 writable bytes, unaliased);
    // `_mm256_storeu_pd` requires no 32-byte alignment and `avx2` is enabled.
    unsafe { _mm256_storeu_pd(ptr, vals) }
}

#[inline]
#[target_feature(enable = "avx2,fma")]
fn loadu_ps8(src: &[f32; 8]) -> __m256 {
    let ptr = src.as_ptr();
    // SAFETY: `src` is a live shared `[f32; 8]` (32 initialized bytes with valid provenance);
    // `_mm256_loadu_ps` requires no 32-byte alignment and `avx2` is enabled.
    unsafe { _mm256_loadu_ps(ptr) }
}

#[inline]
#[target_feature(enable = "avx2,fma")]
fn storeu_ps8(dst: &mut [f32; 8], vals: __m256) {
    let ptr = dst.as_mut_ptr();
    // SAFETY: `dst` is an exclusive mutable `[f32; 8]` (32 writable bytes, unaliased);
    // `_mm256_storeu_ps` requires no 32-byte alignment and `avx2` is enabled.
    unsafe { _mm256_storeu_ps(ptr, vals) }
}

#[target_feature(enable = "avx2,fma")]
fn map_f64_into_impl<Op: UnaryF64Op>(src: &[f64], dst: &mut [f64], op: Op) {
    let (s8, s_tail) = src.as_chunks::<8>();
    let (d8, d_tail) = dst.as_chunks_mut::<8>();
    for (sb, db) in s8.iter().zip(d8) {
        let sc = sb.as_chunks::<4>().0;
        let dc = db.as_chunks_mut::<4>().0;
        let v0 = Avx2F64(loadu_pd4(&sc[0]));
        let v1 = Avx2F64(loadu_pd4(&sc[1]));
        let r0 = op.eval(v0);
        let r1 = op.eval(v1);
        storeu_pd4(&mut dc[0], r0.0);
        storeu_pd4(&mut dc[1], r1.0);
    }
    let (s4, s_rem) = s_tail.as_chunks::<4>();
    let (d4, d_rem) = d_tail.as_chunks_mut::<4>();
    for (sc, dc) in s4.iter().zip(d4) {
        let r = op.eval(Avx2F64(loadu_pd4(sc)));
        storeu_pd4(dc, r.0);
    }
    for (&x, y) in s_rem.iter().zip(d_rem) {
        *y = op.eval(ScalarF64(x)).0;
    }
}

#[target_feature(enable = "avx2,fma")]
fn map_f64_in_place_impl<Op: UnaryF64Op>(buf: &mut [f64], op: Op) {
    let (b8, tail) = buf.as_chunks_mut::<8>();
    for blk in b8 {
        let c = blk.as_chunks_mut::<4>().0;
        let v0 = Avx2F64(loadu_pd4(&c[0]));
        let v1 = Avx2F64(loadu_pd4(&c[1]));
        let r0 = op.eval(v0);
        let r1 = op.eval(v1);
        storeu_pd4(&mut c[0], r0.0);
        storeu_pd4(&mut c[1], r1.0);
    }
    let (b4, rem) = tail.as_chunks_mut::<4>();
    for c in b4 {
        let r = op.eval(Avx2F64(loadu_pd4(c)));
        storeu_pd4(c, r.0);
    }
    for x in rem {
        *x = op.eval(ScalarF64(*x)).0;
    }
}

#[target_feature(enable = "avx2,fma")]
fn map_f32_into_impl<Op: UnaryF32Op>(src: &[f32], dst: &mut [f32], op: Op) {
    let (s16, s_tail) = src.as_chunks::<16>();
    let (d16, d_tail) = dst.as_chunks_mut::<16>();
    for (sb, db) in s16.iter().zip(d16) {
        let sc = sb.as_chunks::<8>().0;
        let dc = db.as_chunks_mut::<8>().0;
        let v0 = Avx2F32(loadu_ps8(&sc[0]));
        let v1 = Avx2F32(loadu_ps8(&sc[1]));
        let r0 = op.eval(v0);
        let r1 = op.eval(v1);
        storeu_ps8(&mut dc[0], r0.0);
        storeu_ps8(&mut dc[1], r1.0);
    }
    let (s8, s_rem) = s_tail.as_chunks::<8>();
    let (d8, d_rem) = d_tail.as_chunks_mut::<8>();
    for (sc, dc) in s8.iter().zip(d8) {
        let r = op.eval(Avx2F32(loadu_ps8(sc)));
        storeu_ps8(dc, r.0);
    }
    for (&x, y) in s_rem.iter().zip(d_rem) {
        *y = op.eval(ScalarF32(x)).0;
    }
}

#[target_feature(enable = "avx2,fma")]
fn map_f32_in_place_impl<Op: UnaryF32Op>(buf: &mut [f32], op: Op) {
    let (b16, tail) = buf.as_chunks_mut::<16>();
    for blk in b16 {
        let c = blk.as_chunks_mut::<8>().0;
        let v0 = Avx2F32(loadu_ps8(&c[0]));
        let v1 = Avx2F32(loadu_ps8(&c[1]));
        let r0 = op.eval(v0);
        let r1 = op.eval(v1);
        storeu_ps8(&mut c[0], r0.0);
        storeu_ps8(&mut c[1], r1.0);
    }
    let (b8, rem) = tail.as_chunks_mut::<8>();
    for c in b8 {
        let r = op.eval(Avx2F32(loadu_ps8(c)));
        storeu_ps8(c, r.0);
    }
    for x in rem {
        *x = op.eval(ScalarF32(*x)).0;
    }
}

/// Evaluate `op` from `src` into `dst` using AVX2+FMA (or scalar fallback if unavailable).
#[inline]
pub(crate) fn map_f64_into<Op: UnaryF64Op>(src: &[f64], dst: &mut [f64], op: Op) {
    if !has_avx2_fma() {
        scalar::map_f64_into(src, dst, op);
        return;
    }
    // SAFETY: `has_avx2_fma()` verified runtime AVX2+FMA support; slices are bounds-safe.
    unsafe { map_f64_into_impl(src, dst, op) };
}

/// Evaluate `op` in place on `buf` using AVX2+FMA (or scalar fallback if unavailable).
#[inline]
pub(crate) fn map_f64_in_place<Op: UnaryF64Op>(buf: &mut [f64], op: Op) {
    if !has_avx2_fma() {
        scalar::map_f64_in_place(buf, op);
        return;
    }
    // SAFETY: `has_avx2_fma()` verified runtime AVX2+FMA support; slice is bounds-safe.
    unsafe { map_f64_in_place_impl(buf, op) };
}

/// Evaluate `op` from `src` into `dst` using AVX2+FMA (or scalar fallback if unavailable).
#[inline]
pub(crate) fn map_f32_into<Op: UnaryF32Op>(src: &[f32], dst: &mut [f32], op: Op) {
    if !has_avx2_fma() {
        scalar::map_f32_into(src, dst, op);
        return;
    }
    // SAFETY: `has_avx2_fma()` verified runtime AVX2+FMA support; slices are bounds-safe.
    unsafe { map_f32_into_impl(src, dst, op) };
}

/// Evaluate `op` in place on `buf` using AVX2+FMA (or scalar fallback if unavailable).
#[inline]
pub(crate) fn map_f32_in_place<Op: UnaryF32Op>(buf: &mut [f32], op: Op) {
    if !has_avx2_fma() {
        scalar::map_f32_in_place(buf, op);
        return;
    }
    // SAFETY: `has_avx2_fma()` verified runtime AVX2+FMA support; slice is bounds-safe.
    unsafe { map_f32_in_place_impl(buf, op) };
}
