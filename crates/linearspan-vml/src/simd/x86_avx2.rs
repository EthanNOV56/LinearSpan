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
    __m128, __m128i, __m256, __m256d, __m256i, _CMP_EQ_OQ, _CMP_GT_OQ, _CMP_LT_OQ, _CMP_UNORD_Q,
    _mm_extract_epi32, _mm_extract_epi64, _mm_loadu_pd, _mm_loadu_ps, _mm_movehl_ps, _mm_movelh_ps,
    _mm_unpackhi_ps, _mm_unpacklo_ps, _mm256_add_epi32, _mm256_add_epi64, _mm256_add_pd,
    _mm256_add_ps, _mm256_and_pd, _mm256_and_ps, _mm256_and_si256, _mm256_blendv_pd,
    _mm256_blendv_ps, _mm256_castpd_si256, _mm256_castpd128_pd256, _mm256_castps_si256,
    _mm256_castps128_ps256, _mm256_castsi256_pd, _mm256_castsi256_ps, _mm256_castsi256_si128,
    _mm256_cmp_pd, _mm256_cmp_ps, _mm256_cvtepi32_ps, _mm256_div_pd, _mm256_div_ps,
    _mm256_extracti128_si256, _mm256_fmadd_pd, _mm256_fmadd_ps, _mm256_fnmadd_pd, _mm256_fnmadd_ps,
    _mm256_insertf128_pd, _mm256_insertf128_ps, _mm256_loadu_pd, _mm256_loadu_ps,
    _mm256_movemask_pd, _mm256_movemask_ps, _mm256_mul_pd, _mm256_mul_ps, _mm256_or_pd,
    _mm256_or_ps, _mm256_permute2f128_pd, _mm256_permutevar8x32_ps, _mm256_set1_epi32,
    _mm256_set1_epi64x, _mm256_set1_pd, _mm256_set1_ps, _mm256_slli_epi32, _mm256_slli_epi64,
    _mm256_sqrt_pd, _mm256_sqrt_ps, _mm256_srli_epi32, _mm256_srli_epi64, _mm256_storeu_pd,
    _mm256_storeu_ps, _mm256_sub_epi32, _mm256_sub_epi64, _mm256_sub_pd, _mm256_sub_ps,
    _mm256_unpackhi_pd, _mm256_unpacklo_pd, _mm256_xor_pd, _mm256_xor_ps, _mm256_xor_si256,
};

use super::scalar;
use super::{
    BinaryF32Op, BinaryF64Op, Exp16Table, Ln16Table, Ln64Table, SimdFloat, UnaryDualF32Op,
    UnaryDualF64Op, UnaryF32Op, UnaryF64Op,
};

/// Hardware-FMA 1-lane `f64` helper for `x86_64` AVX2/AVX-512 scalar tails (`0` OS-`libm` calls).
#[inline]
#[target_feature(enable = "fma")]
fn x86_hw_fma_f64(a: f64, b: f64, c: f64) -> f64 {
    a.mul_add(b, c)
}

/// Hardware-FMA 1-lane `f32` helper for `x86_64` AVX2/AVX-512 scalar tails (`0` OS-`libm` calls).
#[inline]
#[target_feature(enable = "fma")]
fn x86_hw_fma_f32(a: f32, b: f32, c: f32) -> f32 {
    a.mul_add(b, c)
}

/// Hardware-FMA 1-lane `f64` wrapper invoked exclusively inside `#[target_feature(enable = "...,fma")]` drivers.
#[derive(Clone, Copy)]
#[repr(transparent)]
pub(super) struct X86ScalarF64(pub(super) f64);

/// Hardware-FMA 1-lane `f32` wrapper invoked exclusively inside `#[target_feature(enable = "...,fma")]` drivers.
#[derive(Clone, Copy)]
#[repr(transparent)]
pub(super) struct X86ScalarF32(pub(super) f32);

scalar::impl_scalar_f64_simd!(X86ScalarF64, |a, b, c| {
    // SAFETY: Only invoked inside `#[target_feature(enable = "...,fma")]` drivers; register-only.
    unsafe { x86_hw_fma_f64(a, b, c) }
});

scalar::impl_scalar_f32_simd!(X86ScalarF32, |a, b, c| {
    // SAFETY: Only invoked inside `#[target_feature(enable = "...,fma")]` drivers; register-only.
    unsafe { x86_hw_fma_f32(a, b, c) }
});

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
    const HAS_32_REGS: bool = false;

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
    fn bits_xor(a: __m256i, b: __m256i) -> __m256i {
        // SAFETY: Only invoked inside `#[target_feature(enable = "avx2,fma")]` drivers; register-only.
        unsafe { _mm256_xor_si256(a, b) }
    }

    #[inline(always)]
    fn bits_shr_u1(a: __m256i) -> __m256i {
        // SAFETY: Only invoked inside `#[target_feature(enable = "avx2,fma")]` drivers; register-only.
        unsafe { _mm256_srli_epi64::<1>(a) }
    }

    #[inline(always)]
    fn bits_shr_u4(a: __m256i) -> __m256i {
        // SAFETY: Only invoked inside `#[target_feature(enable = "avx2,fma")]` drivers; register-only.
        unsafe { _mm256_srli_epi64::<4>(a) }
    }

    #[inline(always)]
    fn bits_shr_u_ln_idx(a: __m256i) -> __m256i {
        // SAFETY: Only invoked inside `#[target_feature(enable = "avx2,fma")]` drivers; register-only.
        unsafe { _mm256_srli_epi64::<48>(a) }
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

    #[inline(always)]
    fn any_mask(mask: __m256d) -> bool {
        // SAFETY: Only invoked inside `#[target_feature(enable = "avx2,fma")]` drivers; register-only.
        let bits = unsafe { _mm256_movemask_pd(mask) };
        bits != 0
    }

    #[inline(always)]
    fn patch_special(
        mask: __m256d,
        fast_out: Self,
        x: Self,
        y: Self,
        f: fn(f64, f64) -> f64,
    ) -> Self {
        // SAFETY: Only invoked inside `#[target_feature(enable = "avx2,fma")]` drivers.
        Self(unsafe { patch_special_avx2_f64(mask, fast_out.0, x.0, y.0, f) })
    }

    #[inline(always)]
    fn lookup_exp_16(table: &Exp16Table<f64>, idx: __m256i) -> (Self, Self) {
        // SAFETY: Only invoked inside `#[target_feature(enable = "avx2,fma")]` drivers; register-only.
        let lo = unsafe { _mm256_castsi256_si128(idx) };
        // SAFETY: Only invoked inside `#[target_feature(enable = "avx2,fma")]` drivers; register-only.
        let hi = unsafe { _mm256_extracti128_si256::<1>(idx) };
        // SAFETY: Only invoked inside `#[target_feature(enable = "avx2,fma")]` drivers; register-only.
        let i0 = (unsafe { _mm_extract_epi64::<0>(lo) } as usize) & 15;
        // SAFETY: Only invoked inside `#[target_feature(enable = "avx2,fma")]` drivers; register-only.
        let i1 = (unsafe { _mm_extract_epi64::<1>(lo) } as usize) & 15;
        // SAFETY: Only invoked inside `#[target_feature(enable = "avx2,fma")]` drivers; register-only.
        let i2 = (unsafe { _mm_extract_epi64::<0>(hi) } as usize) & 15;
        // SAFETY: Only invoked inside `#[target_feature(enable = "avx2,fma")]` drivers; register-only.
        let i3 = (unsafe { _mm_extract_epi64::<1>(hi) } as usize) & 15;

        let p0_ptr = table.aos[i0].as_ptr();
        let p1_ptr = table.aos[i1].as_ptr();
        let p2_ptr = table.aos[i2].as_ptr();
        let p3_ptr = table.aos[i3].as_ptr();
        // SAFETY: `table.aos[i0]` is a live `[f64; 2]` (16 bytes); `_mm_loadu_pd` requires no alignment.
        let p0 = unsafe { _mm_loadu_pd(p0_ptr) };
        // SAFETY: `table.aos[i1]` is a live `[f64; 2]` (16 bytes); `_mm_loadu_pd` requires no alignment.
        let p1 = unsafe { _mm_loadu_pd(p1_ptr) };
        // SAFETY: `table.aos[i2]` is a live `[f64; 2]` (16 bytes); `_mm_loadu_pd` requires no alignment.
        let p2 = unsafe { _mm_loadu_pd(p2_ptr) };
        // SAFETY: `table.aos[i3]` is a live `[f64; 2]` (16 bytes); `_mm_loadu_pd` requires no alignment.
        let p3 = unsafe { _mm_loadu_pd(p3_ptr) };

        // SAFETY: Only invoked inside `#[target_feature(enable = "avx2,fma")]` drivers; register-only.
        let w0 = unsafe { _mm256_castpd128_pd256(p0) };
        // SAFETY: Only invoked inside `#[target_feature(enable = "avx2,fma")]` drivers; register-only.
        let v02 = unsafe { _mm256_insertf128_pd::<1>(w0, p2) };
        // SAFETY: Only invoked inside `#[target_feature(enable = "avx2,fma")]` drivers; register-only.
        let w1 = unsafe { _mm256_castpd128_pd256(p1) };
        // SAFETY: Only invoked inside `#[target_feature(enable = "avx2,fma")]` drivers; register-only.
        let v13 = unsafe { _mm256_insertf128_pd::<1>(w1, p3) };

        // SAFETY: Only invoked inside `#[target_feature(enable = "avx2,fma")]` drivers; register-only.
        let t_hi = unsafe { _mm256_unpacklo_pd(v02, v13) };
        // SAFETY: Only invoked inside `#[target_feature(enable = "avx2,fma")]` drivers; register-only.
        let t_lo = unsafe { _mm256_unpackhi_pd(v02, v13) };
        (Self(t_hi), Self(t_lo))
    }

    #[inline(always)]
    fn lookup_ln(table: &Ln16Table, idx: __m256i) -> (Self, Self, Self) {
        let (inv_c, ln_hi, ln_lo) = lookup_ln_16_f64_x4(table, idx);
        (Self(inv_c), Self(ln_hi), Self(ln_lo))
    }
}

impl SimdFloat for Avx2F32 {
    type Scalar = f32;
    type ScalarBits = u32;
    type Bits = __m256i;
    type Mask = __m256;
    const LANES: usize = 8;
    const HAS_32_REGS: bool = false;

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
    fn bits_xor(a: __m256i, b: __m256i) -> __m256i {
        // SAFETY: Only invoked inside `#[target_feature(enable = "avx2,fma")]` drivers; register-only.
        unsafe { _mm256_xor_si256(a, b) }
    }

    #[inline(always)]
    fn bits_shr_u1(a: __m256i) -> __m256i {
        // SAFETY: Only invoked inside `#[target_feature(enable = "avx2,fma")]` drivers; register-only.
        unsafe { _mm256_srli_epi32::<1>(a) }
    }

    #[inline(always)]
    fn bits_shr_u4(a: __m256i) -> __m256i {
        // SAFETY: Only invoked inside `#[target_feature(enable = "avx2,fma")]` drivers; register-only.
        unsafe { _mm256_srli_epi32::<4>(a) }
    }

    #[inline(always)]
    fn bits_shr_u_ln_idx(a: __m256i) -> __m256i {
        // SAFETY: Only invoked inside `#[target_feature(enable = "avx2,fma")]` drivers; register-only.
        unsafe { _mm256_srli_epi32::<17>(a) }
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

    #[inline(always)]
    fn any_mask(mask: __m256) -> bool {
        // SAFETY: Only invoked inside `#[target_feature(enable = "avx2,fma")]` drivers; register-only.
        let bits = unsafe { _mm256_movemask_ps(mask) };
        bits != 0
    }

    #[inline(always)]
    fn patch_special(
        mask: __m256,
        fast_out: Self,
        x: Self,
        y: Self,
        f: fn(f32, f32) -> f32,
    ) -> Self {
        // SAFETY: Only invoked inside `#[target_feature(enable = "avx2,fma")]` drivers.
        Self(unsafe { patch_special_avx2_f32(mask, fast_out.0, x.0, y.0, f) })
    }

    #[inline(always)]
    fn lookup_exp_16(table: &Exp16Table<f32>, idx: __m256i) -> (Self, Self) {
        let hi_chunks = table.hi.as_chunks::<8>().0;
        let lo_chunks = table.lo.as_chunks::<8>().0;
        let p_hi0 = hi_chunks[0].as_ptr();
        let p_hi1 = hi_chunks[1].as_ptr();
        let p_lo0 = lo_chunks[0].as_ptr();
        let p_lo1 = lo_chunks[1].as_ptr();
        // SAFETY: `hi_chunks[0]` is a live `[f32; 8]` (32 bytes); `_mm256_loadu_ps` requires no alignment.
        let hi0 = unsafe { _mm256_loadu_ps(p_hi0) };
        // SAFETY: `hi_chunks[1]` is a live `[f32; 8]` (32 bytes); `_mm256_loadu_ps` requires no alignment.
        let hi1 = unsafe { _mm256_loadu_ps(p_hi1) };
        // SAFETY: `lo_chunks[0]` is a live `[f32; 8]` (32 bytes); `_mm256_loadu_ps` requires no alignment.
        let lo0 = unsafe { _mm256_loadu_ps(p_lo0) };
        // SAFETY: `lo_chunks[1]` is a live `[f32; 8]` (32 bytes); `_mm256_loadu_ps` requires no alignment.
        let lo1 = unsafe { _mm256_loadu_ps(p_lo1) };

        // Shift bit 3 of `idx` (`0..15`) into the sign bit to select low (`0..7`) vs high (`8..15`) half.
        // SAFETY: Only invoked inside `#[target_feature(enable = "avx2,fma")]` drivers; register-only.
        let hi_bits = unsafe { _mm256_slli_epi32::<28>(idx) };
        // SAFETY: Only invoked inside `#[target_feature(enable = "avx2,fma")]` drivers; register-only.
        let hi_mask = unsafe { _mm256_castsi256_ps(hi_bits) };
        // SAFETY: Only invoked inside `#[target_feature(enable = "avx2,fma")]` drivers; register-only.
        let h0 = unsafe { _mm256_permutevar8x32_ps(hi0, idx) };
        // SAFETY: Only invoked inside `#[target_feature(enable = "avx2,fma")]` drivers; register-only.
        let h1 = unsafe { _mm256_permutevar8x32_ps(hi1, idx) };
        // SAFETY: Only invoked inside `#[target_feature(enable = "avx2,fma")]` drivers; register-only.
        let t_hi = unsafe { _mm256_blendv_ps(h0, h1, hi_mask) };
        // SAFETY: Only invoked inside `#[target_feature(enable = "avx2,fma")]` drivers; register-only.
        let l0 = unsafe { _mm256_permutevar8x32_ps(lo0, idx) };
        // SAFETY: Only invoked inside `#[target_feature(enable = "avx2,fma")]` drivers; register-only.
        let l1 = unsafe { _mm256_permutevar8x32_ps(lo1, idx) };
        // SAFETY: Only invoked inside `#[target_feature(enable = "avx2,fma")]` drivers; register-only.
        let t_lo = unsafe { _mm256_blendv_ps(l0, l1, hi_mask) };
        (Self(t_hi), Self(t_lo))
    }

    #[inline(always)]
    fn lookup_ln(table: &Ln64Table, idx: __m256i) -> (Self, Self, Self) {
        // SAFETY: Only invoked inside `#[target_feature(enable = "avx2,fma")]` drivers; register-only.
        let idx_lo = unsafe { _mm256_castsi256_si128(idx) };
        // SAFETY: Only invoked inside `#[target_feature(enable = "avx2,fma")]` drivers; register-only.
        let idx_hi = unsafe { _mm256_extracti128_si256::<1>(idx) };
        let (a_lo, b_lo, c_lo) = lookup_ln_64_f32_x4(table, idx_lo);
        let (a_hi, b_hi, c_hi) = lookup_ln_64_f32_x4(table, idx_hi);

        // SAFETY: Only invoked inside `#[target_feature(enable = "avx2,fma")]` drivers; register-only.
        let a_base = unsafe { _mm256_castps128_ps256(a_lo) };
        // SAFETY: Only invoked inside `#[target_feature(enable = "avx2,fma")]` drivers; register-only.
        let inv_c = unsafe { _mm256_insertf128_ps::<1>(a_base, a_hi) };
        // SAFETY: Only invoked inside `#[target_feature(enable = "avx2,fma")]` drivers; register-only.
        let b_base = unsafe { _mm256_castps128_ps256(b_lo) };
        // SAFETY: Only invoked inside `#[target_feature(enable = "avx2,fma")]` drivers; register-only.
        let ln_hi = unsafe { _mm256_insertf128_ps::<1>(b_base, b_hi) };
        // SAFETY: Only invoked inside `#[target_feature(enable = "avx2,fma")]` drivers; register-only.
        let c_base = unsafe { _mm256_castps128_ps256(c_lo) };
        // SAFETY: Only invoked inside `#[target_feature(enable = "avx2,fma")]` drivers; register-only.
        let ln_lo = unsafe { _mm256_insertf128_ps::<1>(c_base, c_hi) };
        (Self(inv_c), Self(ln_hi), Self(ln_lo))
    }
}

/// 4-lane `f64` 16-entry AoS table gather + 4x3 register transpose (`1` 32-byte load per lane,
/// `0` hardware `vgather*` instructions).
#[inline(always)]
fn lookup_ln_16_f64_x4(table: &Ln16Table, idx: __m256i) -> (__m256d, __m256d, __m256d) {
    // SAFETY: Only invoked inside AVX2/AVX-512 drivers; register-only.
    let lo = unsafe { _mm256_castsi256_si128(idx) };
    // SAFETY: Only invoked inside AVX2/AVX-512 drivers; register-only.
    let hi = unsafe { _mm256_extracti128_si256::<1>(idx) };
    // SAFETY: Only invoked inside AVX2/AVX-512 drivers; register-only.
    let i0 = (unsafe { _mm_extract_epi64::<0>(lo) } as usize) & 15;
    // SAFETY: Only invoked inside AVX2/AVX-512 drivers; register-only.
    let i1 = (unsafe { _mm_extract_epi64::<1>(lo) } as usize) & 15;
    // SAFETY: Only invoked inside AVX2/AVX-512 drivers; register-only.
    let i2 = (unsafe { _mm_extract_epi64::<0>(hi) } as usize) & 15;
    // SAFETY: Only invoked inside AVX2/AVX-512 drivers; register-only.
    let i3 = (unsafe { _mm_extract_epi64::<1>(hi) } as usize) & 15;

    let p0 = table.aos[i0].as_ptr();
    let p1 = table.aos[i1].as_ptr();
    let p2 = table.aos[i2].as_ptr();
    let p3 = table.aos[i3].as_ptr();
    // SAFETY: `table.aos[i0]` is a live `[f64; 4]` (32 bytes); `_mm256_loadu_pd` requires no alignment.
    let r0 = unsafe { _mm256_loadu_pd(p0) };
    // SAFETY: `table.aos[i1]` is a live `[f64; 4]` (32 bytes); `_mm256_loadu_pd` requires no alignment.
    let r1 = unsafe { _mm256_loadu_pd(p1) };
    // SAFETY: `table.aos[i2]` is a live `[f64; 4]` (32 bytes); `_mm256_loadu_pd` requires no alignment.
    let r2 = unsafe { _mm256_loadu_pd(p2) };
    // SAFETY: `table.aos[i3]` is a live `[f64; 4]` (32 bytes); `_mm256_loadu_pd` requires no alignment.
    let r3 = unsafe { _mm256_loadu_pd(p3) };

    // SAFETY: Only invoked inside AVX2/AVX-512 drivers; register-only.
    let t0 = unsafe { _mm256_unpacklo_pd(r0, r1) };
    // SAFETY: Only invoked inside AVX2/AVX-512 drivers; register-only.
    let t1 = unsafe { _mm256_unpackhi_pd(r0, r1) };
    // SAFETY: Only invoked inside AVX2/AVX-512 drivers; register-only.
    let t2 = unsafe { _mm256_unpacklo_pd(r2, r3) };
    // SAFETY: Only invoked inside AVX2/AVX-512 drivers; register-only.
    let t3 = unsafe { _mm256_unpackhi_pd(r2, r3) };

    // SAFETY: Only invoked inside AVX2/AVX-512 drivers; register-only.
    let inv_c = unsafe { _mm256_permute2f128_pd::<0x20>(t0, t2) };
    // SAFETY: Only invoked inside AVX2/AVX-512 drivers; register-only.
    let ln_hi = unsafe { _mm256_permute2f128_pd::<0x20>(t1, t3) };
    // SAFETY: Only invoked inside AVX2/AVX-512 drivers; register-only.
    let ln_lo = unsafe { _mm256_permute2f128_pd::<0x31>(t0, t2) };
    (inv_c, ln_hi, ln_lo)
}

#[inline(always)]
fn lookup_ln_64_f32_x4(table: &Ln64Table, idx: __m128i) -> (__m128, __m128, __m128) {
    // SAFETY: Only invoked inside AVX2/AVX-512 drivers; register-only.
    let i0 = (unsafe { _mm_extract_epi32::<0>(idx) } as usize) & 63;
    // SAFETY: Only invoked inside AVX2/AVX-512 drivers; register-only.
    let i1 = (unsafe { _mm_extract_epi32::<1>(idx) } as usize) & 63;
    // SAFETY: Only invoked inside AVX2/AVX-512 drivers; register-only.
    let i2 = (unsafe { _mm_extract_epi32::<2>(idx) } as usize) & 63;
    // SAFETY: Only invoked inside AVX2/AVX-512 drivers; register-only.
    let i3 = (unsafe { _mm_extract_epi32::<3>(idx) } as usize) & 63;

    let p0 = table.aos[i0].as_ptr();
    let p1 = table.aos[i1].as_ptr();
    let p2 = table.aos[i2].as_ptr();
    let p3 = table.aos[i3].as_ptr();
    // SAFETY: `table.aos[i0]` is a live `[f32; 4]` (16 bytes); `_mm_loadu_ps` requires no alignment.
    let r0 = unsafe { _mm_loadu_ps(p0) };
    // SAFETY: `table.aos[i1]` is a live `[f32; 4]` (16 bytes); `_mm_loadu_ps` requires no alignment.
    let r1 = unsafe { _mm_loadu_ps(p1) };
    // SAFETY: `table.aos[i2]` is a live `[f32; 4]` (16 bytes); `_mm_loadu_ps` requires no alignment.
    let r2 = unsafe { _mm_loadu_ps(p2) };
    // SAFETY: `table.aos[i3]` is a live `[f32; 4]` (16 bytes); `_mm_loadu_ps` requires no alignment.
    let r3 = unsafe { _mm_loadu_ps(p3) };

    // SAFETY: Only invoked inside AVX2/AVX-512 drivers; register-only.
    let t0 = unsafe { _mm_unpacklo_ps(r0, r1) };
    // SAFETY: Only invoked inside AVX2/AVX-512 drivers; register-only.
    let t1 = unsafe { _mm_unpackhi_ps(r0, r1) };
    // SAFETY: Only invoked inside AVX2/AVX-512 drivers; register-only.
    let t2 = unsafe { _mm_unpacklo_ps(r2, r3) };
    // SAFETY: Only invoked inside AVX2/AVX-512 drivers; register-only.
    let t3 = unsafe { _mm_unpackhi_ps(r2, r3) };

    // SAFETY: Only invoked inside AVX2/AVX-512 drivers; register-only.
    let inv_c = unsafe { _mm_movelh_ps(t0, t2) };
    // SAFETY: Only invoked inside AVX2/AVX-512 drivers; register-only.
    let ln_hi = unsafe { _mm_movehl_ps(t2, t0) };
    // SAFETY: Only invoked inside AVX2/AVX-512 drivers; register-only.
    let ln_lo = unsafe { _mm_movelh_ps(t1, t3) };
    (inv_c, ln_hi, ln_lo)
}

#[inline(always)]
fn loadu_pd4(src: &[f64; 4]) -> __m256d {
    let ptr = src.as_ptr();
    // SAFETY: `src` is a live shared `[f64; 4]` (32 initialized bytes with valid provenance);
    // `_mm256_loadu_pd` requires no 32-byte alignment and is only invoked inside AVX2+FMA drivers.
    unsafe { _mm256_loadu_pd(ptr) }
}

#[inline(always)]
fn storeu_pd4(dst: &mut [f64; 4], vals: __m256d) {
    let ptr = dst.as_mut_ptr();
    // SAFETY: `dst` is an exclusive mutable `[f64; 4]` (32 writable bytes, unaliased);
    // `_mm256_storeu_pd` requires no 32-byte alignment and is only invoked inside AVX2+FMA drivers.
    unsafe { _mm256_storeu_pd(ptr, vals) }
}

#[inline(always)]
fn loadu_ps8(src: &[f32; 8]) -> __m256 {
    let ptr = src.as_ptr();
    // SAFETY: `src` is a live shared `[f32; 8]` (32 initialized bytes with valid provenance);
    // `_mm256_loadu_ps` requires no 32-byte alignment and is only invoked inside AVX2+FMA drivers.
    unsafe { _mm256_loadu_ps(ptr) }
}

#[inline(always)]
fn storeu_ps8(dst: &mut [f32; 8], vals: __m256) {
    let ptr = dst.as_mut_ptr();
    // SAFETY: `dst` is an exclusive mutable `[f32; 8]` (32 writable bytes, unaliased);
    // `_mm256_storeu_ps` requires no 32-byte alignment and is only invoked inside AVX2+FMA drivers.
    unsafe { _mm256_storeu_ps(ptr, vals) }
}

#[cold]
#[inline(never)]
#[target_feature(enable = "avx2,fma")]
fn patch_special_avx2_f64(
    mask: __m256d,
    fast_out: __m256d,
    x: __m256d,
    y: __m256d,
    f: fn(f64, f64) -> f64,
) -> __m256d {
    // SAFETY: `target_feature(enable = "avx2,fma")` is active; register-only.
    let mut bits = unsafe { _mm256_movemask_pd(mask) } as u32;
    let mut out = [0.0_f64; 4];
    let mut xa = [0.0_f64; 4];
    let mut ya = [0.0_f64; 4];
    storeu_pd4(&mut out, fast_out);
    storeu_pd4(&mut xa, x);
    storeu_pd4(&mut ya, y);
    while bits != 0 {
        let i = bits.trailing_zeros() as usize;
        out[i] = f(xa[i], ya[i]);
        bits &= bits - 1;
    }
    loadu_pd4(&out)
}

#[cold]
#[inline(never)]
#[target_feature(enable = "avx2,fma")]
fn patch_special_avx2_f32(
    mask: __m256,
    fast_out: __m256,
    x: __m256,
    y: __m256,
    f: fn(f32, f32) -> f32,
) -> __m256 {
    // SAFETY: `target_feature(enable = "avx2,fma")` is active; register-only.
    let mut bits = unsafe { _mm256_movemask_ps(mask) } as u32;
    let mut out = [0.0_f32; 8];
    let mut xa = [0.0_f32; 8];
    let mut ya = [0.0_f32; 8];
    storeu_ps8(&mut out, fast_out);
    storeu_ps8(&mut xa, x);
    storeu_ps8(&mut ya, y);
    while bits != 0 {
        let i = bits.trailing_zeros() as usize;
        out[i] = f(xa[i], ya[i]);
        bits &= bits - 1;
    }
    loadu_ps8(&out)
}

#[target_feature(enable = "avx2,fma")]
fn map_f64_into_impl<Op: UnaryF64Op>(src: &[f64], dst: &mut [f64], op: Op) {
    let (s_rem, d_rem) = if Op::UNROLL_4X {
        let (s16, s_t) = src.as_chunks::<16>();
        let (d16, d_t) = dst.as_chunks_mut::<16>();
        for (sb, db) in s16.iter().zip(d16) {
            let sc = sb.as_chunks::<4>().0;
            let dc = db.as_chunks_mut::<4>().0;
            let v0 = Avx2F64(loadu_pd4(&sc[0]));
            let v1 = Avx2F64(loadu_pd4(&sc[1]));
            let v2 = Avx2F64(loadu_pd4(&sc[2]));
            let v3 = Avx2F64(loadu_pd4(&sc[3]));
            let r0 = op.eval(v0);
            let r1 = op.eval(v1);
            let r2 = op.eval(v2);
            let r3 = op.eval(v3);
            storeu_pd4(&mut dc[0], r0.0);
            storeu_pd4(&mut dc[1], r1.0);
            storeu_pd4(&mut dc[2], r2.0);
            storeu_pd4(&mut dc[3], r3.0);
        }
        (s_t, d_t)
    } else {
        (src, dst)
    };
    let (s8, s_tail) = s_rem.as_chunks::<8>();
    let (d8, d_tail) = d_rem.as_chunks_mut::<8>();
    if Op::UNROLL_4X {
        if let ([sb], [db]) = (s8, d8) {
            let sc = sb.as_chunks::<4>().0;
            let dc = db.as_chunks_mut::<4>().0;
            let v0 = Avx2F64(loadu_pd4(&sc[0]));
            let v1 = Avx2F64(loadu_pd4(&sc[1]));
            let (r0, r1) = op.eval_pair(v0, v1);
            storeu_pd4(&mut dc[0], r0.0);
            storeu_pd4(&mut dc[1], r1.0);
        }
    } else {
        for (sb, db) in s8.iter().zip(d8) {
            let sc = sb.as_chunks::<4>().0;
            let dc = db.as_chunks_mut::<4>().0;
            let v0 = Avx2F64(loadu_pd4(&sc[0]));
            let v1 = Avx2F64(loadu_pd4(&sc[1]));
            let (r0, r1) = op.eval_pair(v0, v1);
            storeu_pd4(&mut dc[0], r0.0);
            storeu_pd4(&mut dc[1], r1.0);
        }
    }
    let (s4, s_final) = s_tail.as_chunks::<4>();
    let (d4, d_final) = d_tail.as_chunks_mut::<4>();
    if let ([sc], [dc]) = (s4, d4) {
        let r = op.eval(Avx2F64(loadu_pd4(sc)));
        storeu_pd4(dc, r.0);
    }
    for (&x, y) in s_final.iter().zip(d_final) {
        *y = op.eval(X86ScalarF64(x)).0;
    }
}

#[target_feature(enable = "avx2,fma")]
fn map_f64_in_place_impl<Op: UnaryF64Op>(buf: &mut [f64], op: Op) {
    let rem = if Op::UNROLL_4X {
        let (b16, t) = buf.as_chunks_mut::<16>();
        for blk in b16 {
            let c = blk.as_chunks_mut::<4>().0;
            let v0 = Avx2F64(loadu_pd4(&c[0]));
            let v1 = Avx2F64(loadu_pd4(&c[1]));
            let v2 = Avx2F64(loadu_pd4(&c[2]));
            let v3 = Avx2F64(loadu_pd4(&c[3]));
            let r0 = op.eval(v0);
            let r1 = op.eval(v1);
            let r2 = op.eval(v2);
            let r3 = op.eval(v3);
            storeu_pd4(&mut c[0], r0.0);
            storeu_pd4(&mut c[1], r1.0);
            storeu_pd4(&mut c[2], r2.0);
            storeu_pd4(&mut c[3], r3.0);
        }
        t
    } else {
        buf
    };
    let (b8, tail) = rem.as_chunks_mut::<8>();
    if Op::UNROLL_4X {
        if let [blk] = b8 {
            let c = blk.as_chunks_mut::<4>().0;
            let v0 = Avx2F64(loadu_pd4(&c[0]));
            let v1 = Avx2F64(loadu_pd4(&c[1]));
            let (r0, r1) = op.eval_pair(v0, v1);
            storeu_pd4(&mut c[0], r0.0);
            storeu_pd4(&mut c[1], r1.0);
        }
    } else {
        for blk in b8 {
            let c = blk.as_chunks_mut::<4>().0;
            let v0 = Avx2F64(loadu_pd4(&c[0]));
            let v1 = Avx2F64(loadu_pd4(&c[1]));
            let (r0, r1) = op.eval_pair(v0, v1);
            storeu_pd4(&mut c[0], r0.0);
            storeu_pd4(&mut c[1], r1.0);
        }
    }
    let (b4, final_rem) = tail.as_chunks_mut::<4>();
    if let [c] = b4 {
        let r = op.eval(Avx2F64(loadu_pd4(c)));
        storeu_pd4(c, r.0);
    }
    for x in final_rem {
        *x = op.eval(X86ScalarF64(*x)).0;
    }
}

#[target_feature(enable = "avx2,fma")]
fn map_f32_into_impl<Op: UnaryF32Op>(src: &[f32], dst: &mut [f32], op: Op) {
    let (s_rem, d_rem) = if Op::UNROLL_4X {
        let (s32, s_t) = src.as_chunks::<32>();
        let (d32, d_t) = dst.as_chunks_mut::<32>();
        for (sb, db) in s32.iter().zip(d32) {
            let sc = sb.as_chunks::<8>().0;
            let dc = db.as_chunks_mut::<8>().0;
            let v0 = Avx2F32(loadu_ps8(&sc[0]));
            let v1 = Avx2F32(loadu_ps8(&sc[1]));
            let v2 = Avx2F32(loadu_ps8(&sc[2]));
            let v3 = Avx2F32(loadu_ps8(&sc[3]));
            let r0 = op.eval(v0);
            let r1 = op.eval(v1);
            let r2 = op.eval(v2);
            let r3 = op.eval(v3);
            storeu_ps8(&mut dc[0], r0.0);
            storeu_ps8(&mut dc[1], r1.0);
            storeu_ps8(&mut dc[2], r2.0);
            storeu_ps8(&mut dc[3], r3.0);
        }
        (s_t, d_t)
    } else {
        (src, dst)
    };
    let (s16, s_tail) = s_rem.as_chunks::<16>();
    let (d16, d_tail) = d_rem.as_chunks_mut::<16>();
    if Op::UNROLL_4X {
        if let ([sb], [db]) = (s16, d16) {
            let sc = sb.as_chunks::<8>().0;
            let dc = db.as_chunks_mut::<8>().0;
            let v0 = Avx2F32(loadu_ps8(&sc[0]));
            let v1 = Avx2F32(loadu_ps8(&sc[1]));
            let (r0, r1) = op.eval_pair(v0, v1);
            storeu_ps8(&mut dc[0], r0.0);
            storeu_ps8(&mut dc[1], r1.0);
        }
    } else {
        for (sb, db) in s16.iter().zip(d16) {
            let sc = sb.as_chunks::<8>().0;
            let dc = db.as_chunks_mut::<8>().0;
            let v0 = Avx2F32(loadu_ps8(&sc[0]));
            let v1 = Avx2F32(loadu_ps8(&sc[1]));
            let (r0, r1) = op.eval_pair(v0, v1);
            storeu_ps8(&mut dc[0], r0.0);
            storeu_ps8(&mut dc[1], r1.0);
        }
    }
    let (s8, s_final) = s_tail.as_chunks::<8>();
    let (d8, d_final) = d_tail.as_chunks_mut::<8>();
    if let ([sc], [dc]) = (s8, d8) {
        let r = op.eval(Avx2F32(loadu_ps8(sc)));
        storeu_ps8(dc, r.0);
    }
    for (&x, y) in s_final.iter().zip(d_final) {
        *y = op.eval(X86ScalarF32(x)).0;
    }
}

#[target_feature(enable = "avx2,fma")]
fn map_f32_in_place_impl<Op: UnaryF32Op>(buf: &mut [f32], op: Op) {
    let rem = if Op::UNROLL_4X {
        let (b32, t) = buf.as_chunks_mut::<32>();
        for blk in b32 {
            let c = blk.as_chunks_mut::<8>().0;
            let v0 = Avx2F32(loadu_ps8(&c[0]));
            let v1 = Avx2F32(loadu_ps8(&c[1]));
            let v2 = Avx2F32(loadu_ps8(&c[2]));
            let v3 = Avx2F32(loadu_ps8(&c[3]));
            let r0 = op.eval(v0);
            let r1 = op.eval(v1);
            let r2 = op.eval(v2);
            let r3 = op.eval(v3);
            storeu_ps8(&mut c[0], r0.0);
            storeu_ps8(&mut c[1], r1.0);
            storeu_ps8(&mut c[2], r2.0);
            storeu_ps8(&mut c[3], r3.0);
        }
        t
    } else {
        buf
    };
    let (b16, tail) = rem.as_chunks_mut::<16>();
    if Op::UNROLL_4X {
        if let [blk] = b16 {
            let c = blk.as_chunks_mut::<8>().0;
            let v0 = Avx2F32(loadu_ps8(&c[0]));
            let v1 = Avx2F32(loadu_ps8(&c[1]));
            let (r0, r1) = op.eval_pair(v0, v1);
            storeu_ps8(&mut c[0], r0.0);
            storeu_ps8(&mut c[1], r1.0);
        }
    } else {
        for blk in b16 {
            let c = blk.as_chunks_mut::<8>().0;
            let v0 = Avx2F32(loadu_ps8(&c[0]));
            let v1 = Avx2F32(loadu_ps8(&c[1]));
            let (r0, r1) = op.eval_pair(v0, v1);
            storeu_ps8(&mut c[0], r0.0);
            storeu_ps8(&mut c[1], r1.0);
        }
    }
    let (b8, final_rem) = tail.as_chunks_mut::<8>();
    if let [c] = b8 {
        let r = op.eval(Avx2F32(loadu_ps8(c)));
        storeu_ps8(c, r.0);
    }
    for x in final_rem {
        *x = op.eval(X86ScalarF32(*x)).0;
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

#[target_feature(enable = "avx2,fma")]
fn map_binary_f64_into_impl<Op: BinaryF64Op>(base: &[f64], exp: &[f64], dst: &mut [f64], op: Op) {
    let (b8, b_tail) = base.as_chunks::<8>();
    let (e8, e_tail) = exp.as_chunks::<8>();
    let (d8, d_tail) = dst.as_chunks_mut::<8>();
    for ((bb, eb), db) in b8.iter().zip(e8).zip(d8) {
        let bc = bb.as_chunks::<4>().0;
        let ec = eb.as_chunks::<4>().0;
        let dc = db.as_chunks_mut::<4>().0;
        let (r0, r1) = op.eval_pair(
            Avx2F64(loadu_pd4(&bc[0])),
            Avx2F64(loadu_pd4(&ec[0])),
            Avx2F64(loadu_pd4(&bc[1])),
            Avx2F64(loadu_pd4(&ec[1])),
        );
        storeu_pd4(&mut dc[0], r0.0);
        storeu_pd4(&mut dc[1], r1.0);
    }
    let (b4, b_final) = b_tail.as_chunks::<4>();
    let (e4, e_final) = e_tail.as_chunks::<4>();
    let (d4, d_final) = d_tail.as_chunks_mut::<4>();
    if let ([bc], [ec], [dc]) = (b4, e4, d4) {
        let r = op.eval(Avx2F64(loadu_pd4(bc)), Avx2F64(loadu_pd4(ec)));
        storeu_pd4(dc, r.0);
    }
    for ((&x, &y), z) in b_final.iter().zip(e_final).zip(d_final) {
        *z = op.eval(X86ScalarF64(x), X86ScalarF64(y)).0;
    }
}

#[target_feature(enable = "avx2,fma")]
fn map_binary_f64_in_place_impl<Op: BinaryF64Op>(base: &mut [f64], exp: &[f64], op: Op) {
    let (b8, b_tail) = base.as_chunks_mut::<8>();
    let (e8, e_tail) = exp.as_chunks::<8>();
    for (bb, eb) in b8.iter_mut().zip(e8) {
        let bc = bb.as_chunks_mut::<4>().0;
        let ec = eb.as_chunks::<4>().0;
        let (r0, r1) = op.eval_pair(
            Avx2F64(loadu_pd4(&bc[0])),
            Avx2F64(loadu_pd4(&ec[0])),
            Avx2F64(loadu_pd4(&bc[1])),
            Avx2F64(loadu_pd4(&ec[1])),
        );
        storeu_pd4(&mut bc[0], r0.0);
        storeu_pd4(&mut bc[1], r1.0);
    }
    let (b4, b_final) = b_tail.as_chunks_mut::<4>();
    let (e4, e_final) = e_tail.as_chunks::<4>();
    if let ([bc], [ec]) = (b4, e4) {
        let r = op.eval(Avx2F64(loadu_pd4(bc)), Avx2F64(loadu_pd4(ec)));
        storeu_pd4(bc, r.0);
    }
    for (x, &y) in b_final.iter_mut().zip(e_final) {
        *x = op.eval(X86ScalarF64(*x), X86ScalarF64(y)).0;
    }
}

#[target_feature(enable = "avx2,fma")]
fn map_binary_f32_into_impl<Op: BinaryF32Op>(base: &[f32], exp: &[f32], dst: &mut [f32], op: Op) {
    let (b16, b_tail) = base.as_chunks::<16>();
    let (e16, e_tail) = exp.as_chunks::<16>();
    let (d16, d_tail) = dst.as_chunks_mut::<16>();
    for ((bb, eb), db) in b16.iter().zip(e16).zip(d16) {
        let bc = bb.as_chunks::<8>().0;
        let ec = eb.as_chunks::<8>().0;
        let dc = db.as_chunks_mut::<8>().0;
        let (r0, r1) = op.eval_pair(
            Avx2F32(loadu_ps8(&bc[0])),
            Avx2F32(loadu_ps8(&ec[0])),
            Avx2F32(loadu_ps8(&bc[1])),
            Avx2F32(loadu_ps8(&ec[1])),
        );
        storeu_ps8(&mut dc[0], r0.0);
        storeu_ps8(&mut dc[1], r1.0);
    }
    let (b8, b_final) = b_tail.as_chunks::<8>();
    let (e8, e_final) = e_tail.as_chunks::<8>();
    let (d8, d_final) = d_tail.as_chunks_mut::<8>();
    if let ([bc], [ec], [dc]) = (b8, e8, d8) {
        let r = op.eval(Avx2F32(loadu_ps8(bc)), Avx2F32(loadu_ps8(ec)));
        storeu_ps8(dc, r.0);
    }
    for ((&x, &y), z) in b_final.iter().zip(e_final).zip(d_final) {
        *z = op.eval(X86ScalarF32(x), X86ScalarF32(y)).0;
    }
}

#[target_feature(enable = "avx2,fma")]
fn map_binary_f32_in_place_impl<Op: BinaryF32Op>(base: &mut [f32], exp: &[f32], op: Op) {
    let (b16, b_tail) = base.as_chunks_mut::<16>();
    let (e16, e_tail) = exp.as_chunks::<16>();
    for (bb, eb) in b16.iter_mut().zip(e16) {
        let bc = bb.as_chunks_mut::<8>().0;
        let ec = eb.as_chunks::<8>().0;
        let (r0, r1) = op.eval_pair(
            Avx2F32(loadu_ps8(&bc[0])),
            Avx2F32(loadu_ps8(&ec[0])),
            Avx2F32(loadu_ps8(&bc[1])),
            Avx2F32(loadu_ps8(&ec[1])),
        );
        storeu_ps8(&mut bc[0], r0.0);
        storeu_ps8(&mut bc[1], r1.0);
    }
    let (b8, b_final) = b_tail.as_chunks_mut::<8>();
    let (e8, e_final) = e_tail.as_chunks::<8>();
    if let ([bc], [ec]) = (b8, e8) {
        let r = op.eval(Avx2F32(loadu_ps8(bc)), Avx2F32(loadu_ps8(ec)));
        storeu_ps8(bc, r.0);
    }
    for (x, &y) in b_final.iter_mut().zip(e_final) {
        *x = op.eval(X86ScalarF32(*x), X86ScalarF32(y)).0;
    }
}

#[cold]
#[inline(never)]
fn map_binary_f64_into_fallback<Op: BinaryF64Op>(
    base: &[f64],
    exp: &[f64],
    dst: &mut [f64],
    op: Op,
) {
    scalar::map_binary_f64_into(base, exp, dst, op);
}

#[cold]
#[inline(never)]
fn map_binary_f64_in_place_fallback<Op: BinaryF64Op>(base: &mut [f64], exp: &[f64], op: Op) {
    scalar::map_binary_f64_in_place(base, exp, op);
}

#[cold]
#[inline(never)]
fn map_binary_f32_into_fallback<Op: BinaryF32Op>(
    base: &[f32],
    exp: &[f32],
    dst: &mut [f32],
    op: Op,
) {
    scalar::map_binary_f32_into(base, exp, dst, op);
}

#[cold]
#[inline(never)]
fn map_binary_f32_in_place_fallback<Op: BinaryF32Op>(base: &mut [f32], exp: &[f32], op: Op) {
    scalar::map_binary_f32_in_place(base, exp, op);
}

/// Evaluate binary `op` from `(base, exp)` into `dst` using AVX2+FMA (or scalar fallback).
#[inline]
pub(crate) fn map_binary_f64_into<Op: BinaryF64Op>(
    base: &[f64],
    exp: &[f64],
    dst: &mut [f64],
    op: Op,
) {
    if !has_avx2_fma() {
        map_binary_f64_into_fallback(base, exp, dst, op);
        return;
    }
    // SAFETY: `has_avx2_fma()` verified runtime AVX2+FMA support; slices are bounds-safe.
    unsafe { map_binary_f64_into_impl(base, exp, dst, op) };
}

/// Evaluate binary `op` in place on `base` with `exp` using AVX2+FMA (or scalar fallback).
#[inline]
pub(crate) fn map_binary_f64_in_place<Op: BinaryF64Op>(base: &mut [f64], exp: &[f64], op: Op) {
    if !has_avx2_fma() {
        map_binary_f64_in_place_fallback(base, exp, op);
        return;
    }
    // SAFETY: `has_avx2_fma()` verified runtime AVX2+FMA support; slices are bounds-safe.
    unsafe { map_binary_f64_in_place_impl(base, exp, op) };
}

/// Evaluate binary `op` from `(base, exp)` into `dst` using AVX2+FMA (or scalar fallback).
#[inline]
pub(crate) fn map_binary_f32_into<Op: BinaryF32Op>(
    base: &[f32],
    exp: &[f32],
    dst: &mut [f32],
    op: Op,
) {
    if !has_avx2_fma() {
        map_binary_f32_into_fallback(base, exp, dst, op);
        return;
    }
    // SAFETY: `has_avx2_fma()` verified runtime AVX2+FMA support; slices are bounds-safe.
    unsafe { map_binary_f32_into_impl(base, exp, dst, op) };
}

/// Evaluate binary `op` in place on `base` with `exp` using AVX2+FMA (or scalar fallback).
#[inline]
pub(crate) fn map_binary_f32_in_place<Op: BinaryF32Op>(base: &mut [f32], exp: &[f32], op: Op) {
    if !has_avx2_fma() {
        map_binary_f32_in_place_fallback(base, exp, op);
        return;
    }
    // SAFETY: `has_avx2_fma()` verified runtime AVX2+FMA support; slices are bounds-safe.
    unsafe { map_binary_f32_in_place_impl(base, exp, op) };
}

#[target_feature(enable = "avx2,fma")]
fn map_dual_f64_into_impl<Op: UnaryDualF64Op>(
    src: &[f64],
    dst0: &mut [f64],
    dst1: &mut [f64],
    op: Op,
) {
    let (s8, s_tail) = src.as_chunks::<8>();
    let (a8, a_tail) = dst0.as_chunks_mut::<8>();
    let (b8, b_tail) = dst1.as_chunks_mut::<8>();
    for ((sb, ab), bb) in s8.iter().zip(a8).zip(b8) {
        let sc = sb.as_chunks::<4>().0;
        let ac = ab.as_chunks_mut::<4>().0;
        let bc = bb.as_chunks_mut::<4>().0;
        let ((r0a, r0b), (r1a, r1b)) =
            op.eval_pair(Avx2F64(loadu_pd4(&sc[0])), Avx2F64(loadu_pd4(&sc[1])));
        storeu_pd4(&mut ac[0], r0a.0);
        storeu_pd4(&mut bc[0], r0b.0);
        storeu_pd4(&mut ac[1], r1a.0);
        storeu_pd4(&mut bc[1], r1b.0);
    }
    let (s4, s_final) = s_tail.as_chunks::<4>();
    let (a4, a_final) = a_tail.as_chunks_mut::<4>();
    let (b4, b_final) = b_tail.as_chunks_mut::<4>();
    if let ([sc], [ac], [bc]) = (s4, a4, b4) {
        let (ra, rb) = op.eval(Avx2F64(loadu_pd4(sc)));
        storeu_pd4(ac, ra.0);
        storeu_pd4(bc, rb.0);
    }
    for ((&x, ya), yb) in s_final.iter().zip(a_final).zip(b_final) {
        let (ra, rb) = op.eval(X86ScalarF64(x));
        *ya = ra.0;
        *yb = rb.0;
    }
}

#[target_feature(enable = "avx2,fma")]
fn map_dual_f32_into_impl<Op: UnaryDualF32Op>(
    src: &[f32],
    dst0: &mut [f32],
    dst1: &mut [f32],
    op: Op,
) {
    let (s16, s_tail) = src.as_chunks::<16>();
    let (a16, a_tail) = dst0.as_chunks_mut::<16>();
    let (b16, b_tail) = dst1.as_chunks_mut::<16>();
    for ((sb, ab), bb) in s16.iter().zip(a16).zip(b16) {
        let sc = sb.as_chunks::<8>().0;
        let ac = ab.as_chunks_mut::<8>().0;
        let bc = bb.as_chunks_mut::<8>().0;
        let ((r0a, r0b), (r1a, r1b)) =
            op.eval_pair(Avx2F32(loadu_ps8(&sc[0])), Avx2F32(loadu_ps8(&sc[1])));
        storeu_ps8(&mut ac[0], r0a.0);
        storeu_ps8(&mut bc[0], r0b.0);
        storeu_ps8(&mut ac[1], r1a.0);
        storeu_ps8(&mut bc[1], r1b.0);
    }
    let (s8, s_final) = s_tail.as_chunks::<8>();
    let (a8, a_final) = a_tail.as_chunks_mut::<8>();
    let (b8, b_final) = b_tail.as_chunks_mut::<8>();
    if let ([sc], [ac], [bc]) = (s8, a8, b8) {
        let (ra, rb) = op.eval(Avx2F32(loadu_ps8(sc)));
        storeu_ps8(ac, ra.0);
        storeu_ps8(bc, rb.0);
    }
    for ((&x, ya), yb) in s_final.iter().zip(a_final).zip(b_final) {
        let (ra, rb) = op.eval(X86ScalarF32(x));
        *ya = ra.0;
        *yb = rb.0;
    }
}

#[cold]
#[inline(never)]
fn map_dual_f64_into_fallback<Op: UnaryDualF64Op>(
    src: &[f64],
    dst0: &mut [f64],
    dst1: &mut [f64],
    op: Op,
) {
    scalar::map_dual_f64_into(src, dst0, dst1, op);
}

#[cold]
#[inline(never)]
fn map_dual_f32_into_fallback<Op: UnaryDualF32Op>(
    src: &[f32],
    dst0: &mut [f32],
    dst1: &mut [f32],
    op: Op,
) {
    scalar::map_dual_f32_into(src, dst0, dst1, op);
}

/// Evaluate dual-output `op` from `src` into `(dst0, dst1)` using AVX2+FMA (or scalar fallback).
#[inline]
pub(crate) fn map_dual_f64_into<Op: UnaryDualF64Op>(
    src: &[f64],
    dst0: &mut [f64],
    dst1: &mut [f64],
    op: Op,
) {
    if !has_avx2_fma() {
        map_dual_f64_into_fallback(src, dst0, dst1, op);
        return;
    }
    // SAFETY: `has_avx2_fma()` verified runtime AVX2+FMA support; slices are bounds-safe.
    unsafe { map_dual_f64_into_impl(src, dst0, dst1, op) };
}

/// Evaluate dual-output `op` from `src` into `(dst0, dst1)` using AVX2+FMA (or scalar fallback).
#[inline]
pub(crate) fn map_dual_f32_into<Op: UnaryDualF32Op>(
    src: &[f32],
    dst0: &mut [f32],
    dst1: &mut [f32],
    op: Op,
) {
    if !has_avx2_fma() {
        map_dual_f32_into_fallback(src, dst0, dst1, op);
        return;
    }
    // SAFETY: `has_avx2_fma()` verified runtime AVX2+FMA support; slices are bounds-safe.
    unsafe { map_dual_f32_into_impl(src, dst0, dst1, op) };
}
