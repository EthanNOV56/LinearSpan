//! Quarantined `x86_64` AVX-512 (`avx512f + avx512dq + avx512vl + fma`, `8 x f64` / `16 x f32`)
//! `SimdFloat` backend, Intel `0x55` heavy-license CPUID detection, and strict-provenance slice
//! drivers.
//!
//! Uses exclusively Miri-supported AVX-512 intrinsics (zero `_mm512_permutexvar_*` or masked
//! widening shims). Tails peel a single 256-bit `Avx2` vector (`4 x f64` / `8 x f32`) followed
//! by hardware-FMA `Scalar` elements inside the same `#[target_feature]` driver (`0` past-the-end
//! reads/writes).

#![allow(
    unsafe_code,
    reason = "Quarantined runtime-checked x86_64 AVX-512 SimdFloat backend, CPUID heavy-license detection, and strict-provenance slice drivers."
)]
#![allow(
    unused_unsafe,
    reason = "AVX-512 intrinsics and __cpuid are safe when statically enabled (e.g. miri-avx512 or post-1.89) but require unsafe on baseline/MSRV 1.89 builds."
)]

use std::arch::x86_64::{
    __m256, __m256d, __m512, __m512d, __m512i, __mmask8, __mmask16, _CMP_EQ_OQ, _CMP_GT_OQ,
    _CMP_LT_OQ, _CMP_UNORD_Q, _mm256_loadu_pd, _mm256_loadu_ps, _mm256_storeu_pd, _mm256_storeu_ps,
    _mm512_add_epi32, _mm512_add_epi64, _mm512_add_pd, _mm512_add_ps, _mm512_and_pd, _mm512_and_ps,
    _mm512_and_si512, _mm512_castpd_si512, _mm512_castps_si512, _mm512_castsi512_pd,
    _mm512_castsi512_ps, _mm512_cmpgt_epi32_mask, _mm512_div_pd, _mm512_div_ps, _mm512_fmadd_pd,
    _mm512_fmadd_ps, _mm512_fnmadd_pd, _mm512_fnmadd_ps, _mm512_loadu_pd, _mm512_loadu_ps,
    _mm512_mask_blend_epi32, _mm512_mask_blend_epi64, _mm512_mask_blend_pd, _mm512_mask_blend_ps,
    _mm512_mul_pd, _mm512_mul_ps, _mm512_permutex2var_epi32, _mm512_permutex2var_epi64,
    _mm512_set1_epi32, _mm512_set1_epi64, _mm512_set1_pd, _mm512_set1_ps, _mm512_slli_epi32,
    _mm512_slli_epi64, _mm512_sqrt_pd, _mm512_sqrt_ps, _mm512_srli_epi32, _mm512_srli_epi64,
    _mm512_storeu_pd, _mm512_storeu_ps, _mm512_sub_epi32, _mm512_sub_epi64, _mm512_sub_pd,
    _mm512_sub_ps, _mm512_xor_pd, _mm512_xor_ps, _mm512_xor_si512,
};
#[cfg(miri)]
use std::arch::x86_64::{
    _mm256_cmp_pd, _mm256_cmp_ps, _mm256_movemask_pd, _mm256_movemask_ps, _mm512_castpd512_pd256,
    _mm512_castps512_ps256, _mm512_extractf32x8_ps, _mm512_extractf64x4_pd,
};
#[cfg(not(miri))]
use std::arch::x86_64::{_mm512_cmp_pd_mask, _mm512_cmp_ps_mask};

use super::scalar;
use super::x86_avx2::{Avx2F32, Avx2F64, X86ScalarF32, X86ScalarF64};
use super::{
    BinaryF32Op, BinaryF64Op, Exp16Table, Ln16Table, Ln64Table, SimdFloat, UnaryDualF32Op,
    UnaryDualF64Op, UnaryF32Op, UnaryF64Op,
};

/// Runtime check for `x86_64` AVX-512 Foundation + DQ + VL + AVX2 + FMA support.
#[inline]
#[must_use]
pub(crate) fn has_avx512() -> bool {
    std::arch::is_x86_feature_detected!("avx512f")
        && std::arch::is_x86_feature_detected!("avx512dq")
        && std::arch::is_x86_feature_detected!("avx512vl")
        && std::arch::is_x86_feature_detected!("avx2")
        && std::arch::is_x86_feature_detected!("fma")
}

/// Portable CPUID check for Intel Skylake-SP / Cascade Lake / Cooper Lake
/// (`GenuineIntel && family == 6 && model == 0x55`) carrying a heavy 512-bit P2 frequency license.
#[inline]
#[must_use]
pub(super) fn cpuid_has_heavy_avx512_license() -> bool {
    if cfg!(any(miri, target_env = "sgx")) {
        return false;
    }
    // SAFETY: `x86_64` guarantees CPUID support and Miri/SGX are excluded above; register-only.
    let i = unsafe { std::arch::x86_64::__cpuid(0) };
    if i.eax < 1 || [i.ebx, i.edx, i.ecx].map(u32::to_le_bytes) != [*b"Genu", *b"ineI", *b"ntel"] {
        return false;
    }
    // SAFETY: `i.eax >= 1` verified CPUID leaf 1 exists on this `x86_64` CPU; register-only.
    let sig = unsafe { std::arch::x86_64::__cpuid(1) }.eax;
    let bf = (sig >> 8) & 15;
    let ef = (sig >> 20) & 255;
    let bm = (sig >> 4) & 15;
    let em = (sig >> 16) & 15;
    let fam = if bf == 0x0f { bf + ef } else { bf };
    let model = if bf == 6 || bf == 0x0f {
        (em << 4) | bm
    } else {
        bm
    };
    fam == 6 && model == 0x55
}

/// `8 x f64` AVX-512 vector lane wrapper.
#[derive(Clone, Copy)]
#[repr(transparent)]
pub(super) struct Avx512F64(__m512d);

/// `16 x f32` AVX-512 vector lane wrapper.
#[derive(Clone, Copy)]
#[repr(transparent)]
pub(super) struct Avx512F32(__m512);

/// Native 1-cycle `vcmppd` on hardware; Miri-compatible 2x256b split under `cfg(miri)`.
#[inline(always)]
fn cmp_pd_mask<const OP: i32>(a: __m512d, b: __m512d) -> __mmask8 {
    #[cfg(not(miri))]
    {
        // SAFETY: Only invoked inside `#[target_feature(enable = "avx512f,...")]` drivers.
        unsafe { _mm512_cmp_pd_mask::<OP>(a, b) }
    }
    #[cfg(miri)]
    {
        // SAFETY: Only invoked inside `#[target_feature(enable = "avx512f,...,avx2")]` drivers.
        let a_lo = unsafe { _mm512_castpd512_pd256(a) };
        // SAFETY: Only invoked inside `#[target_feature(enable = "avx512f,...,avx2")]` drivers.
        let b_lo = unsafe { _mm512_castpd512_pd256(b) };
        // SAFETY: Only invoked inside `#[target_feature(enable = "avx512f,...,avx2")]` drivers.
        let a_hi = unsafe { _mm512_extractf64x4_pd::<1>(a) };
        // SAFETY: Only invoked inside `#[target_feature(enable = "avx512f,...,avx2")]` drivers.
        let b_hi = unsafe { _mm512_extractf64x4_pd::<1>(b) };
        // SAFETY: Only invoked inside `#[target_feature(enable = "avx512f,...,avx2")]` drivers.
        let cmp_lo = unsafe { _mm256_cmp_pd::<OP>(a_lo, b_lo) };
        // SAFETY: Only invoked inside `#[target_feature(enable = "avx512f,...,avx2")]` drivers.
        let cmp_hi = unsafe { _mm256_cmp_pd::<OP>(a_hi, b_hi) };
        // SAFETY: Only invoked inside `#[target_feature(enable = "avx512f,...,avx2")]` drivers.
        let m_lo = unsafe { _mm256_movemask_pd(cmp_lo) } as u8;
        // SAFETY: Only invoked inside `#[target_feature(enable = "avx512f,...,avx2")]` drivers.
        let m_hi = unsafe { _mm256_movemask_pd(cmp_hi) } as u8;
        (m_hi << 4) | m_lo
    }
}

/// Native 1-cycle `vcmpps` on hardware; Miri-compatible 2x256b split under `cfg(miri)`.
#[inline(always)]
fn cmp_ps_mask<const OP: i32>(a: __m512, b: __m512) -> __mmask16 {
    #[cfg(not(miri))]
    {
        // SAFETY: Only invoked inside `#[target_feature(enable = "avx512f,...")]` drivers.
        unsafe { _mm512_cmp_ps_mask::<OP>(a, b) }
    }
    #[cfg(miri)]
    {
        // SAFETY: Only invoked inside `#[target_feature(enable = "avx512f,...,avx2")]` drivers.
        let a_lo = unsafe { _mm512_castps512_ps256(a) };
        // SAFETY: Only invoked inside `#[target_feature(enable = "avx512f,...,avx2")]` drivers.
        let b_lo = unsafe { _mm512_castps512_ps256(b) };
        // SAFETY: Only invoked inside `#[target_feature(enable = "avx512f,...,avx2")]` drivers.
        let a_hi = unsafe { _mm512_extractf32x8_ps::<1>(a) };
        // SAFETY: Only invoked inside `#[target_feature(enable = "avx512f,...,avx2")]` drivers.
        let b_hi = unsafe { _mm512_extractf32x8_ps::<1>(b) };
        // SAFETY: Only invoked inside `#[target_feature(enable = "avx512f,...,avx2")]` drivers.
        let cmp_lo = unsafe { _mm256_cmp_ps::<OP>(a_lo, b_lo) };
        // SAFETY: Only invoked inside `#[target_feature(enable = "avx512f,...,avx2")]` drivers.
        let cmp_hi = unsafe { _mm256_cmp_ps::<OP>(a_hi, b_hi) };
        // SAFETY: Only invoked inside `#[target_feature(enable = "avx512f,...,avx2")]` drivers.
        let m_lo = unsafe { _mm256_movemask_ps(cmp_lo) } as u16;
        // SAFETY: Only invoked inside `#[target_feature(enable = "avx512f,...,avx2")]` drivers.
        let m_hi = unsafe { _mm256_movemask_ps(cmp_hi) } as u16;
        (m_hi << 8) | m_lo
    }
}

#[inline(always)]
fn lookup_ln_16_col_f64(col: &[f64; 16], idx: __m512i) -> Avx512F64 {
    let chunks = col.as_chunks::<8>().0;
    let p0 = chunks[0].as_ptr();
    let p1 = chunks[1].as_ptr();
    // SAFETY: `chunks[0]` is a live `[f64; 8]` (64 bytes); `_mm512_loadu_pd` requires no alignment.
    let v0 = unsafe { _mm512_loadu_pd(p0) };
    // SAFETY: `chunks[1]` is a live `[f64; 8]` (64 bytes); `_mm512_loadu_pd` requires no alignment.
    let v1 = unsafe { _mm512_loadu_pd(p1) };
    let b0 = Avx512F64(v0).to_bits();
    let b1 = Avx512F64(v1).to_bits();
    // SAFETY: Only invoked inside `#[target_feature(enable = "avx512f,...")]` drivers; register-only.
    let out = unsafe { _mm512_permutex2var_epi64(b0, idx, b1) };
    Avx512F64::from_bits(out)
}

#[inline(always)]
fn lookup_ln_64_col_f32(col: &[f32; 64], idx: __m512i, hi_half: __mmask16) -> Avx512F32 {
    let chunks = col.as_chunks::<16>().0;
    let p0 = chunks[0].as_ptr();
    let p1 = chunks[1].as_ptr();
    let p2 = chunks[2].as_ptr();
    let p3 = chunks[3].as_ptr();
    // SAFETY: `chunks[0]` is a live `[f32; 16]` (64 bytes); `_mm512_loadu_ps` requires no alignment.
    let v0 = unsafe { _mm512_loadu_ps(p0) };
    // SAFETY: `chunks[1]` is a live `[f32; 16]` (64 bytes); `_mm512_loadu_ps` requires no alignment.
    let v1 = unsafe { _mm512_loadu_ps(p1) };
    // SAFETY: `chunks[2]` is a live `[f32; 16]` (64 bytes); `_mm512_loadu_ps` requires no alignment.
    let v2 = unsafe { _mm512_loadu_ps(p2) };
    // SAFETY: `chunks[3]` is a live `[f32; 16]` (64 bytes); `_mm512_loadu_ps` requires no alignment.
    let v3 = unsafe { _mm512_loadu_ps(p3) };

    let b0 = Avx512F32(v0).to_bits();
    let b1 = Avx512F32(v1).to_bits();
    let b2 = Avx512F32(v2).to_bits();
    let b3 = Avx512F32(v3).to_bits();
    // SAFETY: Only invoked inside `#[target_feature(enable = "avx512f,...")]` drivers; register-only.
    let lo_bits = unsafe { _mm512_permutex2var_epi32(b0, idx, b1) };
    // SAFETY: Only invoked inside `#[target_feature(enable = "avx512f,...")]` drivers; register-only.
    let hi_bits = unsafe { _mm512_permutex2var_epi32(b2, idx, b3) };
    Avx512F32::select(
        hi_half,
        Avx512F32::from_bits(hi_bits),
        Avx512F32::from_bits(lo_bits),
    )
}

impl SimdFloat for Avx512F64 {
    type Scalar = f64;
    type ScalarBits = u64;
    type Bits = __m512i;
    type Mask = __mmask8;
    const LANES: usize = 8;
    const HAS_32_REGS: bool = true;

    #[inline(always)]
    fn splat(v: f64) -> Self {
        // SAFETY: Only invoked inside `#[target_feature(enable = "avx512f,...")]` drivers.
        Self(unsafe { _mm512_set1_pd(v) })
    }

    #[inline(always)]
    fn splat_bits(v: u64) -> __m512i {
        // SAFETY: Only invoked inside `#[target_feature(enable = "avx512f,...")]` drivers.
        unsafe { _mm512_set1_epi64(v as i64) }
    }

    #[inline(always)]
    fn add(self, rhs: Self) -> Self {
        // SAFETY: Only invoked inside `#[target_feature(enable = "avx512f,...")]` drivers.
        Self(unsafe { _mm512_add_pd(self.0, rhs.0) })
    }

    #[inline(always)]
    fn sub(self, rhs: Self) -> Self {
        // SAFETY: Only invoked inside `#[target_feature(enable = "avx512f,...")]` drivers.
        Self(unsafe { _mm512_sub_pd(self.0, rhs.0) })
    }

    #[inline(always)]
    fn mul(self, rhs: Self) -> Self {
        // SAFETY: Only invoked inside `#[target_feature(enable = "avx512f,...")]` drivers.
        Self(unsafe { _mm512_mul_pd(self.0, rhs.0) })
    }

    #[inline(always)]
    fn div(self, rhs: Self) -> Self {
        // SAFETY: Only invoked inside `#[target_feature(enable = "avx512f,...")]` drivers.
        Self(unsafe { _mm512_div_pd(self.0, rhs.0) })
    }

    #[inline(always)]
    fn sqrt(self) -> Self {
        // SAFETY: Only invoked inside `#[target_feature(enable = "avx512f,...")]` drivers.
        Self(unsafe { _mm512_sqrt_pd(self.0) })
    }

    #[inline(always)]
    fn neg(self) -> Self {
        let sign = Self::splat(-0.0).0;
        // SAFETY: Only invoked inside `#[target_feature(enable = "avx512f,avx512dq,...")]` drivers.
        Self(unsafe { _mm512_xor_pd(self.0, sign) })
    }

    #[inline(always)]
    fn abs(self) -> Self {
        let mask = Self::from_bits(Self::splat_bits(u64::MAX >> 1)).0;
        // SAFETY: Only invoked inside `#[target_feature(enable = "avx512f,avx512dq,...")]` drivers.
        Self(unsafe { _mm512_and_pd(self.0, mask) })
    }

    #[inline(always)]
    fn fmadd(self, b: Self, c: Self) -> Self {
        // SAFETY: Only invoked inside `#[target_feature(enable = "avx512f,...,fma")]` drivers.
        Self(unsafe { _mm512_fmadd_pd(self.0, b.0, c.0) })
    }

    #[inline(always)]
    fn fnmadd(self, b: Self, c: Self) -> Self {
        // SAFETY: Only invoked inside `#[target_feature(enable = "avx512f,...,fma")]` drivers.
        Self(unsafe { _mm512_fnmadd_pd(self.0, b.0, c.0) })
    }

    #[inline(always)]
    fn to_bits(self) -> __m512i {
        // SAFETY: Only invoked inside `#[target_feature(enable = "avx512f,...")]` drivers.
        unsafe { _mm512_castpd_si512(self.0) }
    }

    #[inline(always)]
    fn from_bits(bits: __m512i) -> Self {
        // SAFETY: Only invoked inside `#[target_feature(enable = "avx512f,...")]` drivers.
        Self(unsafe { _mm512_castsi512_pd(bits) })
    }

    #[inline(always)]
    fn from_small_int(k: __m512i) -> Self {
        // Magic bias 1.5 * 2^52 (`0x4338_0000_0000_0000`) produces bitwise identical output to
        // `_mm512_cvtepi64_pd` for all `|k| <= 2^51` using only Miri-clean add/cast/sub ops.
        const MAGIC_BITS: u64 = 0x4338_0000_0000_0000;
        let biased = Self::bits_add(k, Self::splat_bits(MAGIC_BITS));
        Self::from_bits(biased).sub(Self::splat(f64::from_bits(MAGIC_BITS)))
    }

    #[inline(always)]
    fn bits_add(a: __m512i, b: __m512i) -> __m512i {
        // SAFETY: Only invoked inside `#[target_feature(enable = "avx512f,...")]` drivers.
        unsafe { _mm512_add_epi64(a, b) }
    }

    #[inline(always)]
    fn bits_sub(a: __m512i, b: __m512i) -> __m512i {
        // SAFETY: Only invoked inside `#[target_feature(enable = "avx512f,...")]` drivers.
        unsafe { _mm512_sub_epi64(a, b) }
    }

    #[inline(always)]
    fn bits_and(a: __m512i, b: __m512i) -> __m512i {
        // SAFETY: Only invoked inside `#[target_feature(enable = "avx512f,...")]` drivers.
        unsafe { _mm512_and_si512(a, b) }
    }

    #[inline(always)]
    fn bits_xor(a: __m512i, b: __m512i) -> __m512i {
        // SAFETY: Only invoked inside `#[target_feature(enable = "avx512f,...")]` drivers.
        unsafe { _mm512_xor_si512(a, b) }
    }

    #[inline(always)]
    fn bits_shr_u1(a: __m512i) -> __m512i {
        // SAFETY: Only invoked inside `#[target_feature(enable = "avx512f,...")]` drivers.
        unsafe { _mm512_srli_epi64::<1>(a) }
    }

    #[inline(always)]
    fn bits_shr_u4(a: __m512i) -> __m512i {
        // SAFETY: Only invoked inside `#[target_feature(enable = "avx512f,...")]` drivers.
        unsafe { _mm512_srli_epi64::<4>(a) }
    }

    #[inline(always)]
    fn bits_shr_u_ln_idx(a: __m512i) -> __m512i {
        // SAFETY: Only invoked inside `#[target_feature(enable = "avx512f,...")]` drivers.
        unsafe { _mm512_srli_epi64::<48>(a) }
    }

    #[inline(always)]
    fn bits_shl_mant(a: __m512i) -> __m512i {
        // SAFETY: Only invoked inside `#[target_feature(enable = "avx512f,...")]` drivers.
        unsafe { _mm512_slli_epi64::<52>(a) }
    }

    #[inline(always)]
    fn bits_shr_u_mant(a: __m512i) -> __m512i {
        // SAFETY: Only invoked inside `#[target_feature(enable = "avx512f,...")]` drivers.
        unsafe { _mm512_srli_epi64::<52>(a) }
    }

    #[inline(always)]
    fn cmp_eq(self, rhs: Self) -> __mmask8 {
        cmp_pd_mask::<_CMP_EQ_OQ>(self.0, rhs.0)
    }

    #[inline(always)]
    fn cmp_lt(self, rhs: Self) -> __mmask8 {
        cmp_pd_mask::<_CMP_LT_OQ>(self.0, rhs.0)
    }

    #[inline(always)]
    fn cmp_gt(self, rhs: Self) -> __mmask8 {
        cmp_pd_mask::<_CMP_GT_OQ>(self.0, rhs.0)
    }

    #[inline(always)]
    fn is_nan(self) -> __mmask8 {
        cmp_pd_mask::<_CMP_UNORD_Q>(self.0, self.0)
    }

    #[inline(always)]
    fn mask_or(a: __mmask8, b: __mmask8) -> __mmask8 {
        a | b
    }

    #[inline(always)]
    fn select(mask: __mmask8, if_true: Self, if_false: Self) -> Self {
        // SAFETY: Only invoked inside `#[target_feature(enable = "avx512f,...")]` drivers.
        Self(unsafe { _mm512_mask_blend_pd(mask, if_false.0, if_true.0) })
    }

    #[inline(always)]
    fn select_bits(mask: __mmask8, if_true: __m512i, if_false: __m512i) -> __m512i {
        // SAFETY: Only invoked inside `#[target_feature(enable = "avx512f,...")]` drivers.
        unsafe { _mm512_mask_blend_epi64(mask, if_false, if_true) }
    }

    #[inline(always)]
    fn any_mask(mask: __mmask8) -> bool {
        mask != 0
    }

    #[inline(always)]
    fn patch_special(
        mask: __mmask8,
        fast_out: Self,
        x: Self,
        y: Self,
        f: fn(f64, f64) -> f64,
    ) -> Self {
        // SAFETY: Only invoked inside `#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]` drivers.
        Self(unsafe { patch_special_avx512_f64(mask, fast_out.0, x.0, y.0, f) })
    }

    #[inline(always)]
    fn lookup_exp_16(table: &Exp16Table<f64>, idx: __m512i) -> (Self, Self) {
        let hi_chunks = table.hi.as_chunks::<8>().0;
        let lo_chunks = table.lo.as_chunks::<8>().0;
        let p_hi0 = hi_chunks[0].as_ptr();
        let p_hi1 = hi_chunks[1].as_ptr();
        let p_lo0 = lo_chunks[0].as_ptr();
        let p_lo1 = lo_chunks[1].as_ptr();
        // SAFETY: `hi_chunks[0]` is a live `[f64; 8]` (64 bytes); `_mm512_loadu_pd` requires no alignment.
        let hi0_pd = unsafe { _mm512_loadu_pd(p_hi0) };
        // SAFETY: `hi_chunks[1]` is a live `[f64; 8]` (64 bytes); `_mm512_loadu_pd` requires no alignment.
        let hi1_pd = unsafe { _mm512_loadu_pd(p_hi1) };
        // SAFETY: `lo_chunks[0]` is a live `[f64; 8]` (64 bytes); `_mm512_loadu_pd` requires no alignment.
        let lo0_pd = unsafe { _mm512_loadu_pd(p_lo0) };
        // SAFETY: `lo_chunks[1]` is a live `[f64; 8]` (64 bytes); `_mm512_loadu_pd` requires no alignment.
        let lo1_pd = unsafe { _mm512_loadu_pd(p_lo1) };

        let hi0 = Self(hi0_pd).to_bits();
        let hi1 = Self(hi1_pd).to_bits();
        let lo0 = Self(lo0_pd).to_bits();
        let lo1 = Self(lo1_pd).to_bits();
        // SAFETY: Only invoked inside `#[target_feature(enable = "avx512f,...")]` drivers; register-only.
        let t_hi = unsafe { _mm512_permutex2var_epi64(hi0, idx, hi1) };
        // SAFETY: Only invoked inside `#[target_feature(enable = "avx512f,...")]` drivers; register-only.
        let t_lo = unsafe { _mm512_permutex2var_epi64(lo0, idx, lo1) };
        (Self::from_bits(t_hi), Self::from_bits(t_lo))
    }

    #[inline(always)]
    fn lookup_ln(table: &Ln16Table, idx: __m512i) -> (Self, Self, Self) {
        (
            lookup_ln_16_col_f64(&table.inv_c, idx),
            lookup_ln_16_col_f64(&table.ln_hi, idx),
            lookup_ln_16_col_f64(&table.ln_lo, idx),
        )
    }
}

impl SimdFloat for Avx512F32 {
    type Scalar = f32;
    type ScalarBits = u32;
    type Bits = __m512i;
    type Mask = __mmask16;
    const LANES: usize = 16;
    const HAS_32_REGS: bool = true;

    #[inline(always)]
    fn splat(v: f32) -> Self {
        // SAFETY: Only invoked inside `#[target_feature(enable = "avx512f,...")]` drivers.
        Self(unsafe { _mm512_set1_ps(v) })
    }

    #[inline(always)]
    fn splat_bits(v: u32) -> __m512i {
        // SAFETY: Only invoked inside `#[target_feature(enable = "avx512f,...")]` drivers.
        unsafe { _mm512_set1_epi32(v as i32) }
    }

    #[inline(always)]
    fn add(self, rhs: Self) -> Self {
        // SAFETY: Only invoked inside `#[target_feature(enable = "avx512f,...")]` drivers.
        Self(unsafe { _mm512_add_ps(self.0, rhs.0) })
    }

    #[inline(always)]
    fn sub(self, rhs: Self) -> Self {
        // SAFETY: Only invoked inside `#[target_feature(enable = "avx512f,...")]` drivers.
        Self(unsafe { _mm512_sub_ps(self.0, rhs.0) })
    }

    #[inline(always)]
    fn mul(self, rhs: Self) -> Self {
        // SAFETY: Only invoked inside `#[target_feature(enable = "avx512f,...")]` drivers.
        Self(unsafe { _mm512_mul_ps(self.0, rhs.0) })
    }

    #[inline(always)]
    fn div(self, rhs: Self) -> Self {
        // SAFETY: Only invoked inside `#[target_feature(enable = "avx512f,...")]` drivers.
        Self(unsafe { _mm512_div_ps(self.0, rhs.0) })
    }

    #[inline(always)]
    fn sqrt(self) -> Self {
        // SAFETY: Only invoked inside `#[target_feature(enable = "avx512f,...")]` drivers.
        Self(unsafe { _mm512_sqrt_ps(self.0) })
    }

    #[inline(always)]
    fn neg(self) -> Self {
        let sign = Self::splat(-0.0).0;
        // SAFETY: Only invoked inside `#[target_feature(enable = "avx512f,avx512dq,...")]` drivers.
        Self(unsafe { _mm512_xor_ps(self.0, sign) })
    }

    #[inline(always)]
    fn abs(self) -> Self {
        let mask = Self::from_bits(Self::splat_bits(u32::MAX >> 1)).0;
        // SAFETY: Only invoked inside `#[target_feature(enable = "avx512f,avx512dq,...")]` drivers.
        Self(unsafe { _mm512_and_ps(self.0, mask) })
    }

    #[inline(always)]
    fn fmadd(self, b: Self, c: Self) -> Self {
        // SAFETY: Only invoked inside `#[target_feature(enable = "avx512f,...,fma")]` drivers.
        Self(unsafe { _mm512_fmadd_ps(self.0, b.0, c.0) })
    }

    #[inline(always)]
    fn fnmadd(self, b: Self, c: Self) -> Self {
        // SAFETY: Only invoked inside `#[target_feature(enable = "avx512f,...,fma")]` drivers.
        Self(unsafe { _mm512_fnmadd_ps(self.0, b.0, c.0) })
    }

    #[inline(always)]
    fn to_bits(self) -> __m512i {
        // SAFETY: Only invoked inside `#[target_feature(enable = "avx512f,...")]` drivers.
        unsafe { _mm512_castps_si512(self.0) }
    }

    #[inline(always)]
    fn from_bits(bits: __m512i) -> Self {
        // SAFETY: Only invoked inside `#[target_feature(enable = "avx512f,...")]` drivers.
        Self(unsafe { _mm512_castsi512_ps(bits) })
    }

    #[inline(always)]
    fn from_small_int(k: __m512i) -> Self {
        // Magic bias 1.5 * 2^23 (`0x4b40_0000`) converts signed two's-complement 32-bit lanes
        // with `|k| <= 2^22` exactly using only Miri-clean add/cast/sub ops.
        const MAGIC_BITS: u32 = 0x4b40_0000;
        let biased = Self::bits_add(k, Self::splat_bits(MAGIC_BITS));
        Self::from_bits(biased).sub(Self::splat(f32::from_bits(MAGIC_BITS)))
    }

    #[inline(always)]
    fn bits_add(a: __m512i, b: __m512i) -> __m512i {
        // SAFETY: Only invoked inside `#[target_feature(enable = "avx512f,...")]` drivers.
        unsafe { _mm512_add_epi32(a, b) }
    }

    #[inline(always)]
    fn bits_sub(a: __m512i, b: __m512i) -> __m512i {
        // SAFETY: Only invoked inside `#[target_feature(enable = "avx512f,...")]` drivers.
        unsafe { _mm512_sub_epi32(a, b) }
    }

    #[inline(always)]
    fn bits_and(a: __m512i, b: __m512i) -> __m512i {
        // SAFETY: Only invoked inside `#[target_feature(enable = "avx512f,...")]` drivers.
        unsafe { _mm512_and_si512(a, b) }
    }

    #[inline(always)]
    fn bits_xor(a: __m512i, b: __m512i) -> __m512i {
        // SAFETY: Only invoked inside `#[target_feature(enable = "avx512f,...")]` drivers.
        unsafe { _mm512_xor_si512(a, b) }
    }

    #[inline(always)]
    fn bits_shr_u1(a: __m512i) -> __m512i {
        // SAFETY: Only invoked inside `#[target_feature(enable = "avx512f,...")]` drivers.
        unsafe { _mm512_srli_epi32::<1>(a) }
    }

    #[inline(always)]
    fn bits_shr_u4(a: __m512i) -> __m512i {
        // SAFETY: Only invoked inside `#[target_feature(enable = "avx512f,...")]` drivers.
        unsafe { _mm512_srli_epi32::<4>(a) }
    }

    #[inline(always)]
    fn bits_shr_u_ln_idx(a: __m512i) -> __m512i {
        // SAFETY: Only invoked inside `#[target_feature(enable = "avx512f,...")]` drivers.
        unsafe { _mm512_srli_epi32::<17>(a) }
    }

    #[inline(always)]
    fn bits_shl_mant(a: __m512i) -> __m512i {
        // SAFETY: Only invoked inside `#[target_feature(enable = "avx512f,...")]` drivers.
        unsafe { _mm512_slli_epi32::<23>(a) }
    }

    #[inline(always)]
    fn bits_shr_u_mant(a: __m512i) -> __m512i {
        // SAFETY: Only invoked inside `#[target_feature(enable = "avx512f,...")]` drivers.
        unsafe { _mm512_srli_epi32::<23>(a) }
    }

    #[inline(always)]
    fn cmp_eq(self, rhs: Self) -> __mmask16 {
        cmp_ps_mask::<_CMP_EQ_OQ>(self.0, rhs.0)
    }

    #[inline(always)]
    fn cmp_lt(self, rhs: Self) -> __mmask16 {
        cmp_ps_mask::<_CMP_LT_OQ>(self.0, rhs.0)
    }

    #[inline(always)]
    fn cmp_gt(self, rhs: Self) -> __mmask16 {
        cmp_ps_mask::<_CMP_GT_OQ>(self.0, rhs.0)
    }

    #[inline(always)]
    fn is_nan(self) -> __mmask16 {
        cmp_ps_mask::<_CMP_UNORD_Q>(self.0, self.0)
    }

    #[inline(always)]
    fn mask_or(a: __mmask16, b: __mmask16) -> __mmask16 {
        a | b
    }

    #[inline(always)]
    fn select(mask: __mmask16, if_true: Self, if_false: Self) -> Self {
        // SAFETY: Only invoked inside `#[target_feature(enable = "avx512f,...")]` drivers.
        Self(unsafe { _mm512_mask_blend_ps(mask, if_false.0, if_true.0) })
    }

    #[inline(always)]
    fn select_bits(mask: __mmask16, if_true: __m512i, if_false: __m512i) -> __m512i {
        // SAFETY: Only invoked inside `#[target_feature(enable = "avx512f,...")]` drivers.
        unsafe { _mm512_mask_blend_epi32(mask, if_false, if_true) }
    }

    #[inline(always)]
    fn any_mask(mask: __mmask16) -> bool {
        mask != 0
    }

    #[inline(always)]
    fn patch_special(
        mask: __mmask16,
        fast_out: Self,
        x: Self,
        y: Self,
        f: fn(f32, f32) -> f32,
    ) -> Self {
        // SAFETY: Only invoked inside `#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]` drivers.
        Self(unsafe { patch_special_avx512_f32(mask, fast_out.0, x.0, y.0, f) })
    }

    #[inline(always)]
    fn lookup_exp_16(table: &Exp16Table<f32>, idx: __m512i) -> (Self, Self) {
        let p_hi = table.hi.as_ptr();
        let p_lo = table.lo.as_ptr();
        // SAFETY: `table.hi` is a live `[f32; 16]` (64 bytes); `_mm512_loadu_ps` requires no alignment.
        let hi_ps = unsafe { _mm512_loadu_ps(p_hi) };
        // SAFETY: `table.lo` is a live `[f32; 16]` (64 bytes); `_mm512_loadu_ps` requires no alignment.
        let lo_ps = unsafe { _mm512_loadu_ps(p_lo) };
        let hi = Self(hi_ps).to_bits();
        let lo = Self(lo_ps).to_bits();
        // SAFETY: Only invoked inside `#[target_feature(enable = "avx512f,...")]` drivers; register-only.
        let t_hi = unsafe { _mm512_permutex2var_epi32(hi, idx, hi) };
        // SAFETY: Only invoked inside `#[target_feature(enable = "avx512f,...")]` drivers; register-only.
        let t_lo = unsafe { _mm512_permutex2var_epi32(lo, idx, lo) };
        (Self::from_bits(t_hi), Self::from_bits(t_lo))
    }

    #[inline(always)]
    fn lookup_ln(table: &Ln64Table, idx: __m512i) -> (Self, Self, Self) {
        let thresh = Self::splat_bits(31);
        // SAFETY: Only invoked inside `#[target_feature(enable = "avx512f,...")]` drivers; register-only.
        let hi_half = unsafe { _mm512_cmpgt_epi32_mask(idx, thresh) };
        let inv_c = lookup_ln_64_col_f32(&table.inv_c, idx, hi_half);
        let ln_hi = lookup_ln_64_col_f32(&table.ln_hi, idx, hi_half);
        let ln_lo = lookup_ln_64_col_f32(&table.ln_lo, idx, hi_half);
        (inv_c, ln_hi, ln_lo)
    }
}

#[inline(always)]
fn loadu_pd8(src: &[f64; 8]) -> __m512d {
    let ptr = src.as_ptr();
    // SAFETY: `src` is a live shared `[f64; 8]` (64 initialized bytes with valid provenance);
    // `_mm512_loadu_pd` requires no 64-byte alignment and is only invoked inside AVX-512F drivers.
    unsafe { _mm512_loadu_pd(ptr) }
}

#[inline(always)]
fn storeu_pd8(dst: &mut [f64; 8], vals: __m512d) {
    let ptr = dst.as_mut_ptr();
    // SAFETY: `dst` is an exclusive mutable `[f64; 8]` (64 writable bytes, unaliased);
    // `_mm512_storeu_pd` requires no 64-byte alignment and is only invoked inside AVX-512F drivers.
    unsafe { _mm512_storeu_pd(ptr, vals) }
}

#[inline(always)]
fn loadu_pd4(src: &[f64; 4]) -> __m256d {
    let ptr = src.as_ptr();
    // SAFETY: `src` is a live shared `[f64; 4]` (32 initialized bytes with valid provenance);
    // `_mm256_loadu_pd` requires no 32-byte alignment and is only invoked inside AVX-512/AVX2 drivers.
    unsafe { _mm256_loadu_pd(ptr) }
}

#[inline(always)]
fn storeu_pd4(dst: &mut [f64; 4], vals: __m256d) {
    let ptr = dst.as_mut_ptr();
    // SAFETY: `dst` is an exclusive mutable `[f64; 4]` (32 writable bytes, unaliased);
    // `_mm256_storeu_pd` requires no 32-byte alignment and is only invoked inside AVX-512/AVX2 drivers.
    unsafe { _mm256_storeu_pd(ptr, vals) }
}

#[inline(always)]
fn loadu_ps16(src: &[f32; 16]) -> __m512 {
    let ptr = src.as_ptr();
    // SAFETY: `src` is a live shared `[f32; 16]` (64 initialized bytes with valid provenance);
    // `_mm512_loadu_ps` requires no 64-byte alignment and is only invoked inside AVX-512F drivers.
    unsafe { _mm512_loadu_ps(ptr) }
}

#[inline(always)]
fn storeu_ps16(dst: &mut [f32; 16], vals: __m512) {
    let ptr = dst.as_mut_ptr();
    // SAFETY: `dst` is an exclusive mutable `[f32; 16]` (64 writable bytes, unaliased);
    // `_mm512_storeu_ps` requires no 64-byte alignment and is only invoked inside AVX-512F drivers.
    unsafe { _mm512_storeu_ps(ptr, vals) }
}

#[inline(always)]
fn loadu_ps8(src: &[f32; 8]) -> __m256 {
    let ptr = src.as_ptr();
    // SAFETY: `src` is a live shared `[f32; 8]` (32 initialized bytes with valid provenance);
    // `_mm256_loadu_ps` requires no 32-byte alignment and is only invoked inside AVX-512/AVX2 drivers.
    unsafe { _mm256_loadu_ps(ptr) }
}

#[inline(always)]
fn storeu_ps8(dst: &mut [f32; 8], vals: __m256) {
    let ptr = dst.as_mut_ptr();
    // SAFETY: `dst` is an exclusive mutable `[f32; 8]` (32 writable bytes, unaliased);
    // `_mm256_storeu_ps` requires no 32-byte alignment and is only invoked inside AVX-512/AVX2 drivers.
    unsafe { _mm256_storeu_ps(ptr, vals) }
}

#[cold]
#[inline(never)]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
fn patch_special_avx512_f64(
    mask: __mmask8,
    fast_out: __m512d,
    x: __m512d,
    y: __m512d,
    f: fn(f64, f64) -> f64,
) -> __m512d {
    let mut bits = u32::from(mask);
    let mut out = [0.0_f64; 8];
    let mut xa = [0.0_f64; 8];
    let mut ya = [0.0_f64; 8];
    storeu_pd8(&mut out, fast_out);
    storeu_pd8(&mut xa, x);
    storeu_pd8(&mut ya, y);
    while bits != 0 {
        let i = bits.trailing_zeros() as usize;
        out[i] = f(xa[i], ya[i]);
        bits &= bits - 1;
    }
    loadu_pd8(&out)
}

#[cold]
#[inline(never)]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
fn patch_special_avx512_f32(
    mask: __mmask16,
    fast_out: __m512,
    x: __m512,
    y: __m512,
    f: fn(f32, f32) -> f32,
) -> __m512 {
    let mut bits = u32::from(mask);
    let mut out = [0.0_f32; 16];
    let mut xa = [0.0_f32; 16];
    let mut ya = [0.0_f32; 16];
    storeu_ps16(&mut out, fast_out);
    storeu_ps16(&mut xa, x);
    storeu_ps16(&mut ya, y);
    while bits != 0 {
        let i = bits.trailing_zeros() as usize;
        out[i] = f(xa[i], ya[i]);
        bits &= bits - 1;
    }
    loadu_ps16(&out)
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
fn map_f64_into_impl<Op: UnaryF64Op>(src: &[f64], dst: &mut [f64], op: Op) {
    let (s_rem, d_rem) = if Op::UNROLL_4X {
        let (s32, s_t) = src.as_chunks::<32>();
        let (d32, d_t) = dst.as_chunks_mut::<32>();
        for (sb, db) in s32.iter().zip(d32) {
            let sc = sb.as_chunks::<8>().0;
            let dc = db.as_chunks_mut::<8>().0;
            let v0 = Avx512F64(loadu_pd8(&sc[0]));
            let v1 = Avx512F64(loadu_pd8(&sc[1]));
            let v2 = Avx512F64(loadu_pd8(&sc[2]));
            let v3 = Avx512F64(loadu_pd8(&sc[3]));
            let r0 = op.eval(v0);
            let r1 = op.eval(v1);
            let r2 = op.eval(v2);
            let r3 = op.eval(v3);
            storeu_pd8(&mut dc[0], r0.0);
            storeu_pd8(&mut dc[1], r1.0);
            storeu_pd8(&mut dc[2], r2.0);
            storeu_pd8(&mut dc[3], r3.0);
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
            let v0 = Avx512F64(loadu_pd8(&sc[0]));
            let v1 = Avx512F64(loadu_pd8(&sc[1]));
            let (r0, r1) = op.eval_pair(v0, v1);
            storeu_pd8(&mut dc[0], r0.0);
            storeu_pd8(&mut dc[1], r1.0);
        }
    } else {
        for (sb, db) in s16.iter().zip(d16) {
            let sc = sb.as_chunks::<8>().0;
            let dc = db.as_chunks_mut::<8>().0;
            let v0 = Avx512F64(loadu_pd8(&sc[0]));
            let v1 = Avx512F64(loadu_pd8(&sc[1]));
            let (r0, r1) = op.eval_pair(v0, v1);
            storeu_pd8(&mut dc[0], r0.0);
            storeu_pd8(&mut dc[1], r1.0);
        }
    }
    let (s8, s_tail4) = s_tail.as_chunks::<8>();
    let (d8, d_tail4) = d_tail.as_chunks_mut::<8>();
    if let ([sc], [dc]) = (s8, d8) {
        let r = op.eval(Avx512F64(loadu_pd8(sc)));
        storeu_pd8(dc, r.0);
    }
    let (s4, s_final) = s_tail4.as_chunks::<4>();
    let (d4, d_final) = d_tail4.as_chunks_mut::<4>();
    if let ([sc], [dc]) = (s4, d4) {
        let r = op.eval(Avx2F64::from_raw(loadu_pd4(sc)));
        storeu_pd4(dc, r.into_raw());
    }
    for (&x, y) in s_final.iter().zip(d_final) {
        *y = op.eval(X86ScalarF64(x)).0;
    }
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
fn map_f64_in_place_impl<Op: UnaryF64Op>(buf: &mut [f64], op: Op) {
    let rem = if Op::UNROLL_4X {
        let (b32, t) = buf.as_chunks_mut::<32>();
        for blk in b32 {
            let c = blk.as_chunks_mut::<8>().0;
            let v0 = Avx512F64(loadu_pd8(&c[0]));
            let v1 = Avx512F64(loadu_pd8(&c[1]));
            let v2 = Avx512F64(loadu_pd8(&c[2]));
            let v3 = Avx512F64(loadu_pd8(&c[3]));
            let r0 = op.eval(v0);
            let r1 = op.eval(v1);
            let r2 = op.eval(v2);
            let r3 = op.eval(v3);
            storeu_pd8(&mut c[0], r0.0);
            storeu_pd8(&mut c[1], r1.0);
            storeu_pd8(&mut c[2], r2.0);
            storeu_pd8(&mut c[3], r3.0);
        }
        t
    } else {
        buf
    };
    let (b16, tail) = rem.as_chunks_mut::<16>();
    if Op::UNROLL_4X {
        if let [blk] = b16 {
            let c = blk.as_chunks_mut::<8>().0;
            let v0 = Avx512F64(loadu_pd8(&c[0]));
            let v1 = Avx512F64(loadu_pd8(&c[1]));
            let (r0, r1) = op.eval_pair(v0, v1);
            storeu_pd8(&mut c[0], r0.0);
            storeu_pd8(&mut c[1], r1.0);
        }
    } else {
        for blk in b16 {
            let c = blk.as_chunks_mut::<8>().0;
            let v0 = Avx512F64(loadu_pd8(&c[0]));
            let v1 = Avx512F64(loadu_pd8(&c[1]));
            let (r0, r1) = op.eval_pair(v0, v1);
            storeu_pd8(&mut c[0], r0.0);
            storeu_pd8(&mut c[1], r1.0);
        }
    }
    let (b8, tail4) = tail.as_chunks_mut::<8>();
    if let [c] = b8 {
        let r = op.eval(Avx512F64(loadu_pd8(c)));
        storeu_pd8(c, r.0);
    }
    let (b4, final_rem) = tail4.as_chunks_mut::<4>();
    if let [c] = b4 {
        let r = op.eval(Avx2F64::from_raw(loadu_pd4(c)));
        storeu_pd4(c, r.into_raw());
    }
    for x in final_rem {
        *x = op.eval(X86ScalarF64(*x)).0;
    }
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
fn map_f32_into_impl<Op: UnaryF32Op>(src: &[f32], dst: &mut [f32], op: Op) {
    let (s_rem, d_rem) = if Op::UNROLL_4X {
        let (s64, s_t) = src.as_chunks::<64>();
        let (d64, d_t) = dst.as_chunks_mut::<64>();
        for (sb, db) in s64.iter().zip(d64) {
            let sc = sb.as_chunks::<16>().0;
            let dc = db.as_chunks_mut::<16>().0;
            let v0 = Avx512F32(loadu_ps16(&sc[0]));
            let v1 = Avx512F32(loadu_ps16(&sc[1]));
            let v2 = Avx512F32(loadu_ps16(&sc[2]));
            let v3 = Avx512F32(loadu_ps16(&sc[3]));
            let r0 = op.eval(v0);
            let r1 = op.eval(v1);
            let r2 = op.eval(v2);
            let r3 = op.eval(v3);
            storeu_ps16(&mut dc[0], r0.0);
            storeu_ps16(&mut dc[1], r1.0);
            storeu_ps16(&mut dc[2], r2.0);
            storeu_ps16(&mut dc[3], r3.0);
        }
        (s_t, d_t)
    } else {
        (src, dst)
    };
    let (s32, s_tail) = s_rem.as_chunks::<32>();
    let (d32, d_tail) = d_rem.as_chunks_mut::<32>();
    if Op::UNROLL_4X {
        if let ([sb], [db]) = (s32, d32) {
            let sc = sb.as_chunks::<16>().0;
            let dc = db.as_chunks_mut::<16>().0;
            let v0 = Avx512F32(loadu_ps16(&sc[0]));
            let v1 = Avx512F32(loadu_ps16(&sc[1]));
            let (r0, r1) = op.eval_pair(v0, v1);
            storeu_ps16(&mut dc[0], r0.0);
            storeu_ps16(&mut dc[1], r1.0);
        }
    } else {
        for (sb, db) in s32.iter().zip(d32) {
            let sc = sb.as_chunks::<16>().0;
            let dc = db.as_chunks_mut::<16>().0;
            let v0 = Avx512F32(loadu_ps16(&sc[0]));
            let v1 = Avx512F32(loadu_ps16(&sc[1]));
            let (r0, r1) = op.eval_pair(v0, v1);
            storeu_ps16(&mut dc[0], r0.0);
            storeu_ps16(&mut dc[1], r1.0);
        }
    }
    let (s16, s_tail8) = s_tail.as_chunks::<16>();
    let (d16, d_tail8) = d_tail.as_chunks_mut::<16>();
    if let ([sc], [dc]) = (s16, d16) {
        let r = op.eval(Avx512F32(loadu_ps16(sc)));
        storeu_ps16(dc, r.0);
    }
    let (s8, s_final) = s_tail8.as_chunks::<8>();
    let (d8, d_final) = d_tail8.as_chunks_mut::<8>();
    if let ([sc], [dc]) = (s8, d8) {
        let r = op.eval(Avx2F32::from_raw(loadu_ps8(sc)));
        storeu_ps8(dc, r.into_raw());
    }
    for (&x, y) in s_final.iter().zip(d_final) {
        *y = op.eval(X86ScalarF32(x)).0;
    }
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
fn map_f32_in_place_impl<Op: UnaryF32Op>(buf: &mut [f32], op: Op) {
    let rem = if Op::UNROLL_4X {
        let (b64, t) = buf.as_chunks_mut::<64>();
        for blk in b64 {
            let c = blk.as_chunks_mut::<16>().0;
            let v0 = Avx512F32(loadu_ps16(&c[0]));
            let v1 = Avx512F32(loadu_ps16(&c[1]));
            let v2 = Avx512F32(loadu_ps16(&c[2]));
            let v3 = Avx512F32(loadu_ps16(&c[3]));
            let r0 = op.eval(v0);
            let r1 = op.eval(v1);
            let r2 = op.eval(v2);
            let r3 = op.eval(v3);
            storeu_ps16(&mut c[0], r0.0);
            storeu_ps16(&mut c[1], r1.0);
            storeu_ps16(&mut c[2], r2.0);
            storeu_ps16(&mut c[3], r3.0);
        }
        t
    } else {
        buf
    };
    let (b32, tail) = rem.as_chunks_mut::<32>();
    if Op::UNROLL_4X {
        if let [blk] = b32 {
            let c = blk.as_chunks_mut::<16>().0;
            let v0 = Avx512F32(loadu_ps16(&c[0]));
            let v1 = Avx512F32(loadu_ps16(&c[1]));
            let (r0, r1) = op.eval_pair(v0, v1);
            storeu_ps16(&mut c[0], r0.0);
            storeu_ps16(&mut c[1], r1.0);
        }
    } else {
        for blk in b32 {
            let c = blk.as_chunks_mut::<16>().0;
            let v0 = Avx512F32(loadu_ps16(&c[0]));
            let v1 = Avx512F32(loadu_ps16(&c[1]));
            let (r0, r1) = op.eval_pair(v0, v1);
            storeu_ps16(&mut c[0], r0.0);
            storeu_ps16(&mut c[1], r1.0);
        }
    }
    let (b16, tail8) = tail.as_chunks_mut::<16>();
    if let [c] = b16 {
        let r = op.eval(Avx512F32(loadu_ps16(c)));
        storeu_ps16(c, r.0);
    }
    let (b8, final_rem) = tail8.as_chunks_mut::<8>();
    if let [c] = b8 {
        let r = op.eval(Avx2F32::from_raw(loadu_ps8(c)));
        storeu_ps8(c, r.into_raw());
    }
    for x in final_rem {
        *x = op.eval(X86ScalarF32(*x)).0;
    }
}

/// Evaluate `op` from `src` into `dst` using AVX-512 (or scalar fallback if unavailable).
#[inline]
pub(crate) fn map_f64_into<Op: UnaryF64Op>(src: &[f64], dst: &mut [f64], op: Op) {
    if !has_avx512() {
        scalar::map_f64_into(src, dst, op);
        return;
    }
    // SAFETY: `has_avx512()` verified runtime AVX-512F/DQ/VL + AVX2 + FMA support.
    unsafe { map_f64_into_impl(src, dst, op) };
}

/// Evaluate `op` in place on `buf` using AVX-512 (or scalar fallback if unavailable).
#[inline]
pub(crate) fn map_f64_in_place<Op: UnaryF64Op>(buf: &mut [f64], op: Op) {
    if !has_avx512() {
        scalar::map_f64_in_place(buf, op);
        return;
    }
    // SAFETY: `has_avx512()` verified runtime AVX-512F/DQ/VL + AVX2 + FMA support.
    unsafe { map_f64_in_place_impl(buf, op) };
}

/// Evaluate `op` from `src` into `dst` using AVX-512 (or scalar fallback if unavailable).
#[inline]
pub(crate) fn map_f32_into<Op: UnaryF32Op>(src: &[f32], dst: &mut [f32], op: Op) {
    if !has_avx512() {
        scalar::map_f32_into(src, dst, op);
        return;
    }
    // SAFETY: `has_avx512()` verified runtime AVX-512F/DQ/VL + AVX2 + FMA support.
    unsafe { map_f32_into_impl(src, dst, op) };
}

/// Evaluate `op` in place on `buf` using AVX-512 (or scalar fallback if unavailable).
#[inline]
pub(crate) fn map_f32_in_place<Op: UnaryF32Op>(buf: &mut [f32], op: Op) {
    if !has_avx512() {
        scalar::map_f32_in_place(buf, op);
        return;
    }
    // SAFETY: `has_avx512()` verified runtime AVX-512F/DQ/VL + AVX2 + FMA support.
    unsafe { map_f32_in_place_impl(buf, op) };
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
fn map_binary_f64_into_impl<Op: BinaryF64Op>(base: &[f64], exp: &[f64], dst: &mut [f64], op: Op) {
    let (b16, b_tail) = base.as_chunks::<16>();
    let (e16, e_tail) = exp.as_chunks::<16>();
    let (d16, d_tail) = dst.as_chunks_mut::<16>();
    for ((bb, eb), db) in b16.iter().zip(e16).zip(d16) {
        let bc = bb.as_chunks::<8>().0;
        let ec = eb.as_chunks::<8>().0;
        let dc = db.as_chunks_mut::<8>().0;
        let (r0, r1) = op.eval_pair(
            Avx512F64(loadu_pd8(&bc[0])),
            Avx512F64(loadu_pd8(&ec[0])),
            Avx512F64(loadu_pd8(&bc[1])),
            Avx512F64(loadu_pd8(&ec[1])),
        );
        storeu_pd8(&mut dc[0], r0.0);
        storeu_pd8(&mut dc[1], r1.0);
    }
    let (b8, b_tail4) = b_tail.as_chunks::<8>();
    let (e8, e_tail4) = e_tail.as_chunks::<8>();
    let (d8, d_tail4) = d_tail.as_chunks_mut::<8>();
    if let ([bc], [ec], [dc]) = (b8, e8, d8) {
        let r = op.eval(Avx512F64(loadu_pd8(bc)), Avx512F64(loadu_pd8(ec)));
        storeu_pd8(dc, r.0);
    }
    let (b4, b_final) = b_tail4.as_chunks::<4>();
    let (e4, e_final) = e_tail4.as_chunks::<4>();
    let (d4, d_final) = d_tail4.as_chunks_mut::<4>();
    if let ([bc], [ec], [dc]) = (b4, e4, d4) {
        let r = op.eval(
            Avx2F64::from_raw(loadu_pd4(bc)),
            Avx2F64::from_raw(loadu_pd4(ec)),
        );
        storeu_pd4(dc, r.into_raw());
    }
    for ((&x, &y), z) in b_final.iter().zip(e_final).zip(d_final) {
        *z = op.eval(X86ScalarF64(x), X86ScalarF64(y)).0;
    }
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
fn map_binary_f64_in_place_impl<Op: BinaryF64Op>(base: &mut [f64], exp: &[f64], op: Op) {
    let (b16, b_tail) = base.as_chunks_mut::<16>();
    let (e16, e_tail) = exp.as_chunks::<16>();
    for (bb, eb) in b16.iter_mut().zip(e16) {
        let bc = bb.as_chunks_mut::<8>().0;
        let ec = eb.as_chunks::<8>().0;
        let (r0, r1) = op.eval_pair(
            Avx512F64(loadu_pd8(&bc[0])),
            Avx512F64(loadu_pd8(&ec[0])),
            Avx512F64(loadu_pd8(&bc[1])),
            Avx512F64(loadu_pd8(&ec[1])),
        );
        storeu_pd8(&mut bc[0], r0.0);
        storeu_pd8(&mut bc[1], r1.0);
    }
    let (b8, b_tail4) = b_tail.as_chunks_mut::<8>();
    let (e8, e_tail4) = e_tail.as_chunks::<8>();
    if let ([bc], [ec]) = (b8, e8) {
        let r = op.eval(Avx512F64(loadu_pd8(bc)), Avx512F64(loadu_pd8(ec)));
        storeu_pd8(bc, r.0);
    }
    let (b4, b_final) = b_tail4.as_chunks_mut::<4>();
    let (e4, e_final) = e_tail4.as_chunks::<4>();
    if let ([bc], [ec]) = (b4, e4) {
        let r = op.eval(
            Avx2F64::from_raw(loadu_pd4(bc)),
            Avx2F64::from_raw(loadu_pd4(ec)),
        );
        storeu_pd4(bc, r.into_raw());
    }
    for (x, &y) in b_final.iter_mut().zip(e_final) {
        *x = op.eval(X86ScalarF64(*x), X86ScalarF64(y)).0;
    }
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
fn map_binary_f32_into_impl<Op: BinaryF32Op>(base: &[f32], exp: &[f32], dst: &mut [f32], op: Op) {
    let (b32, b_tail) = base.as_chunks::<32>();
    let (e32, e_tail) = exp.as_chunks::<32>();
    let (d32, d_tail) = dst.as_chunks_mut::<32>();
    for ((bb, eb), db) in b32.iter().zip(e32).zip(d32) {
        let bc = bb.as_chunks::<16>().0;
        let ec = eb.as_chunks::<16>().0;
        let dc = db.as_chunks_mut::<16>().0;
        let (r0, r1) = op.eval_pair(
            Avx512F32(loadu_ps16(&bc[0])),
            Avx512F32(loadu_ps16(&ec[0])),
            Avx512F32(loadu_ps16(&bc[1])),
            Avx512F32(loadu_ps16(&ec[1])),
        );
        storeu_ps16(&mut dc[0], r0.0);
        storeu_ps16(&mut dc[1], r1.0);
    }
    let (b16, b_tail8) = b_tail.as_chunks::<16>();
    let (e16, e_tail8) = e_tail.as_chunks::<16>();
    let (d16, d_tail8) = d_tail.as_chunks_mut::<16>();
    if let ([bc], [ec], [dc]) = (b16, e16, d16) {
        let r = op.eval(Avx512F32(loadu_ps16(bc)), Avx512F32(loadu_ps16(ec)));
        storeu_ps16(dc, r.0);
    }
    let (b8, b_final) = b_tail8.as_chunks::<8>();
    let (e8, e_final) = e_tail8.as_chunks::<8>();
    let (d8, d_final) = d_tail8.as_chunks_mut::<8>();
    if let ([bc], [ec], [dc]) = (b8, e8, d8) {
        let r = op.eval(
            Avx2F32::from_raw(loadu_ps8(bc)),
            Avx2F32::from_raw(loadu_ps8(ec)),
        );
        storeu_ps8(dc, r.into_raw());
    }
    for ((&x, &y), z) in b_final.iter().zip(e_final).zip(d_final) {
        *z = op.eval(X86ScalarF32(x), X86ScalarF32(y)).0;
    }
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
fn map_binary_f32_in_place_impl<Op: BinaryF32Op>(base: &mut [f32], exp: &[f32], op: Op) {
    let (b32, b_tail) = base.as_chunks_mut::<32>();
    let (e32, e_tail) = exp.as_chunks::<32>();
    for (bb, eb) in b32.iter_mut().zip(e32) {
        let bc = bb.as_chunks_mut::<16>().0;
        let ec = eb.as_chunks::<16>().0;
        let (r0, r1) = op.eval_pair(
            Avx512F32(loadu_ps16(&bc[0])),
            Avx512F32(loadu_ps16(&ec[0])),
            Avx512F32(loadu_ps16(&bc[1])),
            Avx512F32(loadu_ps16(&ec[1])),
        );
        storeu_ps16(&mut bc[0], r0.0);
        storeu_ps16(&mut bc[1], r1.0);
    }
    let (b16, b_tail8) = b_tail.as_chunks_mut::<16>();
    let (e16, e_tail8) = e_tail.as_chunks::<16>();
    if let ([bc], [ec]) = (b16, e16) {
        let r = op.eval(Avx512F32(loadu_ps16(bc)), Avx512F32(loadu_ps16(ec)));
        storeu_ps16(bc, r.0);
    }
    let (b8, b_final) = b_tail8.as_chunks_mut::<8>();
    let (e8, e_final) = e_tail8.as_chunks::<8>();
    if let ([bc], [ec]) = (b8, e8) {
        let r = op.eval(
            Avx2F32::from_raw(loadu_ps8(bc)),
            Avx2F32::from_raw(loadu_ps8(ec)),
        );
        storeu_ps8(bc, r.into_raw());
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

/// Evaluate binary `op` from `(base, exp)` into `dst` using AVX-512 (or scalar fallback).
#[inline]
pub(crate) fn map_binary_f64_into<Op: BinaryF64Op>(
    base: &[f64],
    exp: &[f64],
    dst: &mut [f64],
    op: Op,
) {
    if !has_avx512() {
        map_binary_f64_into_fallback(base, exp, dst, op);
        return;
    }
    // SAFETY: `has_avx512()` verified runtime AVX-512F/DQ/VL + AVX2 + FMA support.
    unsafe { map_binary_f64_into_impl(base, exp, dst, op) };
}

/// Evaluate binary `op` in place on `base` with `exp` using AVX-512 (or scalar fallback).
#[inline]
pub(crate) fn map_binary_f64_in_place<Op: BinaryF64Op>(base: &mut [f64], exp: &[f64], op: Op) {
    if !has_avx512() {
        map_binary_f64_in_place_fallback(base, exp, op);
        return;
    }
    // SAFETY: `has_avx512()` verified runtime AVX-512F/DQ/VL + AVX2 + FMA support.
    unsafe { map_binary_f64_in_place_impl(base, exp, op) };
}

/// Evaluate binary `op` from `(base, exp)` into `dst` using AVX-512 (or scalar fallback).
#[inline]
pub(crate) fn map_binary_f32_into<Op: BinaryF32Op>(
    base: &[f32],
    exp: &[f32],
    dst: &mut [f32],
    op: Op,
) {
    if !has_avx512() {
        map_binary_f32_into_fallback(base, exp, dst, op);
        return;
    }
    // SAFETY: `has_avx512()` verified runtime AVX-512F/DQ/VL + AVX2 + FMA support.
    unsafe { map_binary_f32_into_impl(base, exp, dst, op) };
}

/// Evaluate binary `op` in place on `base` with `exp` using AVX-512 (or scalar fallback).
#[inline]
pub(crate) fn map_binary_f32_in_place<Op: BinaryF32Op>(base: &mut [f32], exp: &[f32], op: Op) {
    if !has_avx512() {
        map_binary_f32_in_place_fallback(base, exp, op);
        return;
    }
    // SAFETY: `has_avx512()` verified runtime AVX-512F/DQ/VL + AVX2 + FMA support.
    unsafe { map_binary_f32_in_place_impl(base, exp, op) };
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
fn map_dual_f64_into_impl<O: UnaryDualF64Op>(s: &[f64], a: &mut [f64], b: &mut [f64], op: O) {
    let (s16, s_tail) = s.as_chunks::<16>();
    let (a16, a_tail) = a.as_chunks_mut::<16>();
    let (b16, b_tail) = b.as_chunks_mut::<16>();
    for ((sb, ab), bb) in s16.iter().zip(a16).zip(b16) {
        let sc = sb.as_chunks::<8>().0;
        let ac = ab.as_chunks_mut::<8>().0;
        let bc = bb.as_chunks_mut::<8>().0;
        let ((r0a, r0b), (r1a, r1b)) =
            op.eval_pair(Avx512F64(loadu_pd8(&sc[0])), Avx512F64(loadu_pd8(&sc[1])));
        storeu_pd8(&mut ac[0], r0a.0);
        storeu_pd8(&mut bc[0], r0b.0);
        storeu_pd8(&mut ac[1], r1a.0);
        storeu_pd8(&mut bc[1], r1b.0);
    }
    let (s8, s_tail4) = s_tail.as_chunks::<8>();
    let (a8, a_tail4) = a_tail.as_chunks_mut::<8>();
    let (b8, b_tail4) = b_tail.as_chunks_mut::<8>();
    if let ([sc], [ac], [bc]) = (s8, a8, b8) {
        let (ra, rb) = op.eval(Avx512F64(loadu_pd8(sc)));
        storeu_pd8(ac, ra.0);
        storeu_pd8(bc, rb.0);
    }
    let (s4, s_final) = s_tail4.as_chunks::<4>();
    let (a4, a_final) = a_tail4.as_chunks_mut::<4>();
    let (b4, b_final) = b_tail4.as_chunks_mut::<4>();
    if let ([sc], [ac], [bc]) = (s4, a4, b4) {
        let (ra, rb) = op.eval(Avx2F64::from_raw(loadu_pd4(sc)));
        storeu_pd4(ac, ra.into_raw());
        storeu_pd4(bc, rb.into_raw());
    }
    for ((&x, ya), yb) in s_final.iter().zip(a_final).zip(b_final) {
        let (ra, rb) = op.eval(X86ScalarF64(x));
        (*ya, *yb) = (ra.0, rb.0);
    }
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
fn map_dual_f32_into_impl<O: UnaryDualF32Op>(s: &[f32], a: &mut [f32], b: &mut [f32], op: O) {
    let (s32, s_tail) = s.as_chunks::<32>();
    let (a32, a_tail) = a.as_chunks_mut::<32>();
    let (b32, b_tail) = b.as_chunks_mut::<32>();
    for ((sb, ab), bb) in s32.iter().zip(a32).zip(b32) {
        let sc = sb.as_chunks::<16>().0;
        let ac = ab.as_chunks_mut::<16>().0;
        let bc = bb.as_chunks_mut::<16>().0;
        let ((r0a, r0b), (r1a, r1b)) =
            op.eval_pair(Avx512F32(loadu_ps16(&sc[0])), Avx512F32(loadu_ps16(&sc[1])));
        storeu_ps16(&mut ac[0], r0a.0);
        storeu_ps16(&mut bc[0], r0b.0);
        storeu_ps16(&mut ac[1], r1a.0);
        storeu_ps16(&mut bc[1], r1b.0);
    }
    let (s16, s_tail8) = s_tail.as_chunks::<16>();
    let (a16, a_tail8) = a_tail.as_chunks_mut::<16>();
    let (b16, b_tail8) = b_tail.as_chunks_mut::<16>();
    if let ([sc], [ac], [bc]) = (s16, a16, b16) {
        let (ra, rb) = op.eval(Avx512F32(loadu_ps16(sc)));
        storeu_ps16(ac, ra.0);
        storeu_ps16(bc, rb.0);
    }
    let (s8, s_final) = s_tail8.as_chunks::<8>();
    let (a8, a_final) = a_tail8.as_chunks_mut::<8>();
    let (b8, b_final) = b_tail8.as_chunks_mut::<8>();
    if let ([sc], [ac], [bc]) = (s8, a8, b8) {
        let (ra, rb) = op.eval(Avx2F32::from_raw(loadu_ps8(sc)));
        storeu_ps8(ac, ra.into_raw());
        storeu_ps8(bc, rb.into_raw());
    }
    for ((&x, ya), yb) in s_final.iter().zip(a_final).zip(b_final) {
        let (ra, rb) = op.eval(X86ScalarF32(x));
        (*ya, *yb) = (ra.0, rb.0);
    }
}

#[cold]
#[inline(never)]
fn map_dual_f64_into_fallback<O: UnaryDualF64Op>(s: &[f64], a: &mut [f64], b: &mut [f64], op: O) {
    scalar::map_dual_f64_into(s, a, b, op);
}

#[cold]
#[inline(never)]
fn map_dual_f32_into_fallback<O: UnaryDualF32Op>(s: &[f32], a: &mut [f32], b: &mut [f32], op: O) {
    scalar::map_dual_f32_into(s, a, b, op);
}

/// Evaluate dual-output `op` from `s` into `(a, b)` using AVX-512 (or scalar fallback).
#[inline]
pub(crate) fn map_dual_f64_into<O: UnaryDualF64Op>(s: &[f64], a: &mut [f64], b: &mut [f64], op: O) {
    if has_avx512() {
        // SAFETY: `has_avx512()` verified runtime AVX-512F/DQ/VL + AVX2 + FMA support.
        unsafe { map_dual_f64_into_impl(s, a, b, op) };
    } else {
        map_dual_f64_into_fallback(s, a, b, op);
    }
}

/// Evaluate dual-output `op` from `s` into `(a, b)` using AVX-512 (or scalar fallback).
#[inline]
pub(crate) fn map_dual_f32_into<O: UnaryDualF32Op>(s: &[f32], a: &mut [f32], b: &mut [f32], op: O) {
    if has_avx512() {
        // SAFETY: `has_avx512()` verified runtime AVX-512F/DQ/VL + AVX2 + FMA support.
        unsafe { map_dual_f32_into_impl(s, a, b, op) };
    } else {
        map_dual_f32_into_fallback(s, a, b, op);
    }
}
