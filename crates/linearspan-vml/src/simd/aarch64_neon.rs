//! Quarantined `aarch64` NEON (`2 x f64` / `4 x f32`) `SimdFloat` backend and
//! strict-provenance slice drivers.
//!
//! Every lane primitive is `#[inline(always)]` and invoked strictly from inside
//! `#[target_feature(enable = "neon")]` drivers gated by `has_neon()`. Main loops unroll
//! `2 x LANES` over safe `as_chunks` / `as_chunks_mut` slices, followed by a single `LANES`
//! step and a hardware-FMA scalar tail (`0` past-the-end reads/writes).

#![allow(
    unsafe_code,
    reason = "Quarantined runtime-checked aarch64 NEON SimdFloat backend and strict-provenance slice drivers."
)]
#![allow(
    unused_unsafe,
    reason = "NEON intrinsics are safe on default aarch64 targets with static neon enabled but require unsafe when built with -neon."
)]

use core::arch::aarch64::{
    float32x4_t, float64x2_t, uint32x4_t, uint64x2_t, vabsq_f32, vabsq_f64, vaddq_f32, vaddq_f64,
    vaddq_u32, vaddq_u64, vandq_u32, vandq_u64, vbslq_f32, vbslq_f64, vbslq_u32, vbslq_u64,
    vceqq_f32, vceqq_f64, vcgtq_f32, vcgtq_f64, vcltq_f32, vcltq_f64, vcombine_f32, vcvtq_f32_s32,
    vcvtq_f64_s64, vdivq_f32, vdivq_f64, vdupq_n_f32, vdupq_n_f64, vdupq_n_u32, vdupq_n_u64,
    veorq_u32, veorq_u64, vfmaq_f32, vfmaq_f64, vfmsq_f32, vfmsq_f64, vgetq_lane_u32,
    vgetq_lane_u64, vld1_f32, vld1q_f32, vld1q_f64, vmulq_f32, vmulq_f64, vmvnq_u32, vnegq_f32,
    vnegq_f64, vorrq_u32, vorrq_u64, vreinterpretq_f32_u32, vreinterpretq_f64_u64,
    vreinterpretq_s32_u32, vreinterpretq_s64_u64, vreinterpretq_u32_f32, vreinterpretq_u32_u64,
    vreinterpretq_u64_f64, vreinterpretq_u64_u32, vshlq_n_u32, vshlq_n_u64, vshrq_n_u32,
    vshrq_n_u64, vsqrtq_f32, vsqrtq_f64, vst1q_f32, vst1q_f64, vsubq_f32, vsubq_f64, vsubq_u32,
    vsubq_u64, vtrn1q_f64, vtrn2q_f64, vuzp1q_f32, vuzp2q_f32,
};

use super::scalar::{self, ScalarF32, ScalarF64};
use super::{
    BinaryF32Op, BinaryF64Op, Exp16Table, Ln16Table, Ln64Table, SimdFloat, UnaryDualF32Op,
    UnaryDualF64Op, UnaryF32Op, UnaryF64Op,
};

/// Runtime/compile-time check for `aarch64` NEON (`ASIMD`) support.
#[inline]
#[must_use]
pub(crate) fn has_neon() -> bool {
    cfg!(target_feature = "neon")
        || (!cfg!(miri) && std::arch::is_aarch64_feature_detected!("neon"))
}

/// `2 x f64` NEON vector lane wrapper.
#[derive(Clone, Copy)]
#[repr(transparent)]
struct NeonF64(float64x2_t);

/// `4 x f32` NEON vector lane wrapper.
#[derive(Clone, Copy)]
#[repr(transparent)]
struct NeonF32(float32x4_t);

impl SimdFloat for NeonF64 {
    type Scalar = f64;
    type ScalarBits = u64;
    type Bits = uint64x2_t;
    type Mask = uint64x2_t;
    const LANES: usize = 2;
    const HAS_32_REGS: bool = true;

    #[inline(always)]
    fn splat(v: f64) -> Self {
        // SAFETY: Only invoked inside `#[target_feature(enable = "neon")]` drivers; register-only.
        Self(unsafe { vdupq_n_f64(v) })
    }

    #[inline(always)]
    fn splat_bits(v: u64) -> uint64x2_t {
        // SAFETY: Only invoked inside `#[target_feature(enable = "neon")]` drivers; register-only.
        unsafe { vdupq_n_u64(v) }
    }

    #[inline(always)]
    fn add(self, rhs: Self) -> Self {
        // SAFETY: Only invoked inside `#[target_feature(enable = "neon")]` drivers; register-only.
        Self(unsafe { vaddq_f64(self.0, rhs.0) })
    }

    #[inline(always)]
    fn sub(self, rhs: Self) -> Self {
        // SAFETY: Only invoked inside `#[target_feature(enable = "neon")]` drivers; register-only.
        Self(unsafe { vsubq_f64(self.0, rhs.0) })
    }

    #[inline(always)]
    fn mul(self, rhs: Self) -> Self {
        // SAFETY: Only invoked inside `#[target_feature(enable = "neon")]` drivers; register-only.
        Self(unsafe { vmulq_f64(self.0, rhs.0) })
    }

    #[inline(always)]
    fn div(self, rhs: Self) -> Self {
        // SAFETY: Only invoked inside `#[target_feature(enable = "neon")]` drivers; register-only.
        Self(unsafe { vdivq_f64(self.0, rhs.0) })
    }

    #[inline(always)]
    fn sqrt(self) -> Self {
        // SAFETY: Only invoked inside `#[target_feature(enable = "neon")]` drivers; register-only.
        Self(unsafe { vsqrtq_f64(self.0) })
    }

    #[inline(always)]
    fn neg(self) -> Self {
        // SAFETY: Only invoked inside `#[target_feature(enable = "neon")]` drivers; register-only.
        Self(unsafe { vnegq_f64(self.0) })
    }

    #[inline(always)]
    fn abs(self) -> Self {
        // SAFETY: Only invoked inside `#[target_feature(enable = "neon")]` drivers; register-only.
        Self(unsafe { vabsq_f64(self.0) })
    }

    #[inline(always)]
    fn fmadd(self, b: Self, c: Self) -> Self {
        // SAFETY: Only invoked inside `#[target_feature(enable = "neon")]` drivers; register-only.
        // Note NEON argument order: `vfmaq_f64(acc, lhs, rhs) = acc + lhs * rhs`.
        Self(unsafe { vfmaq_f64(c.0, self.0, b.0) })
    }

    #[inline(always)]
    fn fnmadd(self, b: Self, c: Self) -> Self {
        // SAFETY: Only invoked inside `#[target_feature(enable = "neon")]` drivers; register-only.
        // Note NEON argument order: `vfmsq_f64(acc, lhs, rhs) = acc - lhs * rhs`.
        Self(unsafe { vfmsq_f64(c.0, self.0, b.0) })
    }

    #[inline(always)]
    fn to_bits(self) -> uint64x2_t {
        // SAFETY: Only invoked inside `#[target_feature(enable = "neon")]` drivers; register-only.
        unsafe { vreinterpretq_u64_f64(self.0) }
    }

    #[inline(always)]
    fn from_bits(bits: uint64x2_t) -> Self {
        // SAFETY: Only invoked inside `#[target_feature(enable = "neon")]` drivers; register-only.
        Self(unsafe { vreinterpretq_f64_u64(bits) })
    }

    #[inline(always)]
    fn from_small_int(k: uint64x2_t) -> Self {
        // SAFETY: Only invoked inside `#[target_feature(enable = "neon")]` drivers; register-only.
        let signed = unsafe { vreinterpretq_s64_u64(k) };
        // SAFETY: Only invoked inside `#[target_feature(enable = "neon")]` drivers; register-only.
        Self(unsafe { vcvtq_f64_s64(signed) })
    }

    #[inline(always)]
    fn bits_add(a: uint64x2_t, b: uint64x2_t) -> uint64x2_t {
        // SAFETY: Only invoked inside `#[target_feature(enable = "neon")]` drivers; register-only.
        unsafe { vaddq_u64(a, b) }
    }

    #[inline(always)]
    fn bits_sub(a: uint64x2_t, b: uint64x2_t) -> uint64x2_t {
        // SAFETY: Only invoked inside `#[target_feature(enable = "neon")]` drivers; register-only.
        unsafe { vsubq_u64(a, b) }
    }

    #[inline(always)]
    fn bits_and(a: uint64x2_t, b: uint64x2_t) -> uint64x2_t {
        // SAFETY: Only invoked inside `#[target_feature(enable = "neon")]` drivers; register-only.
        unsafe { vandq_u64(a, b) }
    }

    #[inline(always)]
    fn bits_xor(a: uint64x2_t, b: uint64x2_t) -> uint64x2_t {
        // SAFETY: Only invoked inside `#[target_feature(enable = "neon")]` drivers; register-only.
        unsafe { veorq_u64(a, b) }
    }

    #[inline(always)]
    fn bits_shr_u1(a: uint64x2_t) -> uint64x2_t {
        // SAFETY: Only invoked inside `#[target_feature(enable = "neon")]` drivers; register-only.
        unsafe { vshrq_n_u64::<1>(a) }
    }

    #[inline(always)]
    fn bits_shr_u4(a: uint64x2_t) -> uint64x2_t {
        // SAFETY: Only invoked inside `#[target_feature(enable = "neon")]` drivers; register-only.
        unsafe { vshrq_n_u64::<4>(a) }
    }

    #[inline(always)]
    fn bits_shr_u_ln_idx(a: uint64x2_t) -> uint64x2_t {
        // SAFETY: Only invoked inside `#[target_feature(enable = "neon")]` drivers; register-only.
        unsafe { vshrq_n_u64::<48>(a) }
    }

    #[inline(always)]
    fn bits_shl_mant(a: uint64x2_t) -> uint64x2_t {
        // SAFETY: Only invoked inside `#[target_feature(enable = "neon")]` drivers; register-only.
        unsafe { vshlq_n_u64::<52>(a) }
    }

    #[inline(always)]
    fn bits_shr_u_mant(a: uint64x2_t) -> uint64x2_t {
        // SAFETY: Only invoked inside `#[target_feature(enable = "neon")]` drivers; register-only.
        unsafe { vshrq_n_u64::<52>(a) }
    }

    #[inline(always)]
    fn cmp_eq(self, rhs: Self) -> uint64x2_t {
        // SAFETY: Only invoked inside `#[target_feature(enable = "neon")]` drivers; register-only.
        unsafe { vceqq_f64(self.0, rhs.0) }
    }

    #[inline(always)]
    fn cmp_lt(self, rhs: Self) -> uint64x2_t {
        // SAFETY: Only invoked inside `#[target_feature(enable = "neon")]` drivers; register-only.
        unsafe { vcltq_f64(self.0, rhs.0) }
    }

    #[inline(always)]
    fn cmp_gt(self, rhs: Self) -> uint64x2_t {
        // SAFETY: Only invoked inside `#[target_feature(enable = "neon")]` drivers; register-only.
        unsafe { vcgtq_f64(self.0, rhs.0) }
    }

    #[inline(always)]
    fn is_nan(self) -> uint64x2_t {
        // NEON lacks `vmvnq_u64`; bitwise-invert the self-equality mask via `u32` lanes.
        let eq = self.cmp_eq(self);
        // SAFETY: Only invoked inside `#[target_feature(enable = "neon")]` drivers; register-only.
        let eq32 = unsafe { vreinterpretq_u32_u64(eq) };
        // SAFETY: Only invoked inside `#[target_feature(enable = "neon")]` drivers; register-only.
        let inv32 = unsafe { vmvnq_u32(eq32) };
        // SAFETY: Only invoked inside `#[target_feature(enable = "neon")]` drivers; register-only.
        unsafe { vreinterpretq_u64_u32(inv32) }
    }

    #[inline(always)]
    fn mask_or(a: uint64x2_t, b: uint64x2_t) -> uint64x2_t {
        // SAFETY: Only invoked inside `#[target_feature(enable = "neon")]` drivers; register-only.
        unsafe { vorrq_u64(a, b) }
    }

    #[inline(always)]
    fn select(mask: uint64x2_t, if_true: Self, if_false: Self) -> Self {
        // SAFETY: Only invoked inside `#[target_feature(enable = "neon")]` drivers; register-only.
        Self(unsafe { vbslq_f64(mask, if_true.0, if_false.0) })
    }

    #[inline(always)]
    fn select_bits(mask: uint64x2_t, if_true: uint64x2_t, if_false: uint64x2_t) -> uint64x2_t {
        // SAFETY: Only invoked inside `#[target_feature(enable = "neon")]` drivers; register-only.
        unsafe { vbslq_u64(mask, if_true, if_false) }
    }

    #[inline(always)]
    fn any_mask(mask: uint64x2_t) -> bool {
        // SAFETY: Only invoked inside `#[target_feature(enable = "neon")]` drivers; register-only.
        let l0 = unsafe { vgetq_lane_u64::<0>(mask) };
        // SAFETY: Only invoked inside `#[target_feature(enable = "neon")]` drivers; register-only.
        let l1 = unsafe { vgetq_lane_u64::<1>(mask) };
        (l0 | l1) != 0
    }

    #[inline(always)]
    fn patch_special(
        mask: uint64x2_t,
        fast_out: Self,
        x: Self,
        y: Self,
        f: fn(f64, f64) -> f64,
    ) -> Self {
        // SAFETY: Only invoked inside `#[target_feature(enable = "neon")]` drivers.
        Self(unsafe { patch_special_neon_f64(mask, fast_out.0, x.0, y.0, f) })
    }

    #[inline(always)]
    fn lookup_exp_16(table: &Exp16Table<f64>, idx: uint64x2_t) -> (Self, Self) {
        // SAFETY: Only invoked inside `#[target_feature(enable = "neon")]` drivers; register-only.
        let i0 = (unsafe { vgetq_lane_u64::<0>(idx) } as usize) & 15;
        // SAFETY: Only invoked inside `#[target_feature(enable = "neon")]` drivers; register-only.
        let i1 = (unsafe { vgetq_lane_u64::<1>(idx) } as usize) & 15;
        let p0_ptr = table.aos[i0].as_ptr();
        let p1_ptr = table.aos[i1].as_ptr();
        // SAFETY: `table.aos[i0]` is a live `[f64; 2]` (16 bytes); `vld1q_f64` requires no alignment.
        let p0 = unsafe { vld1q_f64(p0_ptr) };
        // SAFETY: `table.aos[i1]` is a live `[f64; 2]` (16 bytes); `vld1q_f64` requires no alignment.
        let p1 = unsafe { vld1q_f64(p1_ptr) };
        // SAFETY: Only invoked inside `#[target_feature(enable = "neon")]` drivers; register-only.
        let t_hi = unsafe { vtrn1q_f64(p0, p1) };
        // SAFETY: Only invoked inside `#[target_feature(enable = "neon")]` drivers; register-only.
        let t_lo = unsafe { vtrn2q_f64(p0, p1) };
        (Self(t_hi), Self(t_lo))
    }

    #[inline(always)]
    fn lookup_ln(table: &Ln16Table, idx: uint64x2_t) -> (Self, Self, Self) {
        // SAFETY: Only invoked inside `#[target_feature(enable = "neon")]` drivers; register-only.
        let i0 = (unsafe { vgetq_lane_u64::<0>(idx) } as usize) & 15;
        // SAFETY: Only invoked inside `#[target_feature(enable = "neon")]` drivers; register-only.
        let i1 = (unsafe { vgetq_lane_u64::<1>(idx) } as usize) & 15;
        let r0 = table.aos[i0].as_chunks::<2>().0;
        let r1 = table.aos[i1].as_chunks::<2>().0;
        let ab0_ptr = r0[0].as_ptr();
        let cd0_ptr = r0[1].as_ptr();
        let ab1_ptr = r1[0].as_ptr();
        let cd1_ptr = r1[1].as_ptr();
        // SAFETY: `r0[0]` is a live `[f64; 2]` (16 bytes); `vld1q_f64` requires no alignment.
        let ab0 = unsafe { vld1q_f64(ab0_ptr) };
        // SAFETY: `r0[1]` is a live `[f64; 2]` (16 bytes); `vld1q_f64` requires no alignment.
        let cd0 = unsafe { vld1q_f64(cd0_ptr) };
        // SAFETY: `r1[0]` is a live `[f64; 2]` (16 bytes); `vld1q_f64` requires no alignment.
        let ab1 = unsafe { vld1q_f64(ab1_ptr) };
        // SAFETY: `r1[1]` is a live `[f64; 2]` (16 bytes); `vld1q_f64` requires no alignment.
        let cd1 = unsafe { vld1q_f64(cd1_ptr) };
        // SAFETY: Only invoked inside `#[target_feature(enable = "neon")]` drivers; register-only.
        let inv_c = unsafe { vtrn1q_f64(ab0, ab1) };
        // SAFETY: Only invoked inside `#[target_feature(enable = "neon")]` drivers; register-only.
        let ln_hi = unsafe { vtrn2q_f64(ab0, ab1) };
        // SAFETY: Only invoked inside `#[target_feature(enable = "neon")]` drivers; register-only.
        let ln_lo = unsafe { vtrn1q_f64(cd0, cd1) };
        (Self(inv_c), Self(ln_hi), Self(ln_lo))
    }
}

impl SimdFloat for NeonF32 {
    type Scalar = f32;
    type ScalarBits = u32;
    type Bits = uint32x4_t;
    type Mask = uint32x4_t;
    const LANES: usize = 4;
    const HAS_32_REGS: bool = true;

    #[inline(always)]
    fn splat(v: f32) -> Self {
        // SAFETY: Only invoked inside `#[target_feature(enable = "neon")]` drivers; register-only.
        Self(unsafe { vdupq_n_f32(v) })
    }

    #[inline(always)]
    fn splat_bits(v: u32) -> uint32x4_t {
        // SAFETY: Only invoked inside `#[target_feature(enable = "neon")]` drivers; register-only.
        unsafe { vdupq_n_u32(v) }
    }

    #[inline(always)]
    fn add(self, rhs: Self) -> Self {
        // SAFETY: Only invoked inside `#[target_feature(enable = "neon")]` drivers; register-only.
        Self(unsafe { vaddq_f32(self.0, rhs.0) })
    }

    #[inline(always)]
    fn sub(self, rhs: Self) -> Self {
        // SAFETY: Only invoked inside `#[target_feature(enable = "neon")]` drivers; register-only.
        Self(unsafe { vsubq_f32(self.0, rhs.0) })
    }

    #[inline(always)]
    fn mul(self, rhs: Self) -> Self {
        // SAFETY: Only invoked inside `#[target_feature(enable = "neon")]` drivers; register-only.
        Self(unsafe { vmulq_f32(self.0, rhs.0) })
    }

    #[inline(always)]
    fn div(self, rhs: Self) -> Self {
        // SAFETY: Only invoked inside `#[target_feature(enable = "neon")]` drivers; register-only.
        Self(unsafe { vdivq_f32(self.0, rhs.0) })
    }

    #[inline(always)]
    fn sqrt(self) -> Self {
        // SAFETY: Only invoked inside `#[target_feature(enable = "neon")]` drivers; register-only.
        Self(unsafe { vsqrtq_f32(self.0) })
    }

    #[inline(always)]
    fn neg(self) -> Self {
        // SAFETY: Only invoked inside `#[target_feature(enable = "neon")]` drivers; register-only.
        Self(unsafe { vnegq_f32(self.0) })
    }

    #[inline(always)]
    fn abs(self) -> Self {
        // SAFETY: Only invoked inside `#[target_feature(enable = "neon")]` drivers; register-only.
        Self(unsafe { vabsq_f32(self.0) })
    }

    #[inline(always)]
    fn fmadd(self, b: Self, c: Self) -> Self {
        // SAFETY: Only invoked inside `#[target_feature(enable = "neon")]` drivers; register-only.
        Self(unsafe { vfmaq_f32(c.0, self.0, b.0) })
    }

    #[inline(always)]
    fn fnmadd(self, b: Self, c: Self) -> Self {
        // SAFETY: Only invoked inside `#[target_feature(enable = "neon")]` drivers; register-only.
        Self(unsafe { vfmsq_f32(c.0, self.0, b.0) })
    }

    #[inline(always)]
    fn to_bits(self) -> uint32x4_t {
        // SAFETY: Only invoked inside `#[target_feature(enable = "neon")]` drivers; register-only.
        unsafe { vreinterpretq_u32_f32(self.0) }
    }

    #[inline(always)]
    fn from_bits(bits: uint32x4_t) -> Self {
        // SAFETY: Only invoked inside `#[target_feature(enable = "neon")]` drivers; register-only.
        Self(unsafe { vreinterpretq_f32_u32(bits) })
    }

    #[inline(always)]
    fn from_small_int(k: uint32x4_t) -> Self {
        // SAFETY: Only invoked inside `#[target_feature(enable = "neon")]` drivers; register-only.
        let signed = unsafe { vreinterpretq_s32_u32(k) };
        // SAFETY: Only invoked inside `#[target_feature(enable = "neon")]` drivers; register-only.
        Self(unsafe { vcvtq_f32_s32(signed) })
    }

    #[inline(always)]
    fn bits_add(a: uint32x4_t, b: uint32x4_t) -> uint32x4_t {
        // SAFETY: Only invoked inside `#[target_feature(enable = "neon")]` drivers; register-only.
        unsafe { vaddq_u32(a, b) }
    }

    #[inline(always)]
    fn bits_sub(a: uint32x4_t, b: uint32x4_t) -> uint32x4_t {
        // SAFETY: Only invoked inside `#[target_feature(enable = "neon")]` drivers; register-only.
        unsafe { vsubq_u32(a, b) }
    }

    #[inline(always)]
    fn bits_and(a: uint32x4_t, b: uint32x4_t) -> uint32x4_t {
        // SAFETY: Only invoked inside `#[target_feature(enable = "neon")]` drivers; register-only.
        unsafe { vandq_u32(a, b) }
    }

    #[inline(always)]
    fn bits_xor(a: uint32x4_t, b: uint32x4_t) -> uint32x4_t {
        // SAFETY: Only invoked inside `#[target_feature(enable = "neon")]` drivers; register-only.
        unsafe { veorq_u32(a, b) }
    }

    #[inline(always)]
    fn bits_shr_u1(a: uint32x4_t) -> uint32x4_t {
        // SAFETY: Only invoked inside `#[target_feature(enable = "neon")]` drivers; register-only.
        unsafe { vshrq_n_u32::<1>(a) }
    }

    #[inline(always)]
    fn bits_shr_u4(a: uint32x4_t) -> uint32x4_t {
        // SAFETY: Only invoked inside `#[target_feature(enable = "neon")]` drivers; register-only.
        unsafe { vshrq_n_u32::<4>(a) }
    }

    #[inline(always)]
    fn bits_shr_u_ln_idx(a: uint32x4_t) -> uint32x4_t {
        // SAFETY: Only invoked inside `#[target_feature(enable = "neon")]` drivers; register-only.
        unsafe { vshrq_n_u32::<17>(a) }
    }

    #[inline(always)]
    fn bits_shl_mant(a: uint32x4_t) -> uint32x4_t {
        // SAFETY: Only invoked inside `#[target_feature(enable = "neon")]` drivers; register-only.
        unsafe { vshlq_n_u32::<23>(a) }
    }

    #[inline(always)]
    fn bits_shr_u_mant(a: uint32x4_t) -> uint32x4_t {
        // SAFETY: Only invoked inside `#[target_feature(enable = "neon")]` drivers; register-only.
        unsafe { vshrq_n_u32::<23>(a) }
    }

    #[inline(always)]
    fn cmp_eq(self, rhs: Self) -> uint32x4_t {
        // SAFETY: Only invoked inside `#[target_feature(enable = "neon")]` drivers; register-only.
        unsafe { vceqq_f32(self.0, rhs.0) }
    }

    #[inline(always)]
    fn cmp_lt(self, rhs: Self) -> uint32x4_t {
        // SAFETY: Only invoked inside `#[target_feature(enable = "neon")]` drivers; register-only.
        unsafe { vcltq_f32(self.0, rhs.0) }
    }

    #[inline(always)]
    fn cmp_gt(self, rhs: Self) -> uint32x4_t {
        // SAFETY: Only invoked inside `#[target_feature(enable = "neon")]` drivers; register-only.
        unsafe { vcgtq_f32(self.0, rhs.0) }
    }

    #[inline(always)]
    fn is_nan(self) -> uint32x4_t {
        let eq = self.cmp_eq(self);
        // SAFETY: Only invoked inside `#[target_feature(enable = "neon")]` drivers; register-only.
        unsafe { vmvnq_u32(eq) }
    }

    #[inline(always)]
    fn mask_or(a: uint32x4_t, b: uint32x4_t) -> uint32x4_t {
        // SAFETY: Only invoked inside `#[target_feature(enable = "neon")]` drivers; register-only.
        unsafe { vorrq_u32(a, b) }
    }

    #[inline(always)]
    fn select(mask: uint32x4_t, if_true: Self, if_false: Self) -> Self {
        // SAFETY: Only invoked inside `#[target_feature(enable = "neon")]` drivers; register-only.
        Self(unsafe { vbslq_f32(mask, if_true.0, if_false.0) })
    }

    #[inline(always)]
    fn select_bits(mask: uint32x4_t, if_true: uint32x4_t, if_false: uint32x4_t) -> uint32x4_t {
        // SAFETY: Only invoked inside `#[target_feature(enable = "neon")]` drivers; register-only.
        unsafe { vbslq_u32(mask, if_true, if_false) }
    }

    #[inline(always)]
    fn any_mask(mask: uint32x4_t) -> bool {
        // SAFETY: Only invoked inside `#[target_feature(enable = "neon")]` drivers; register-only.
        let m64 = unsafe { vreinterpretq_u64_u32(mask) };
        // SAFETY: Only invoked inside `#[target_feature(enable = "neon")]` drivers; register-only.
        let l0 = unsafe { vgetq_lane_u64::<0>(m64) };
        // SAFETY: Only invoked inside `#[target_feature(enable = "neon")]` drivers; register-only.
        let l1 = unsafe { vgetq_lane_u64::<1>(m64) };
        (l0 | l1) != 0
    }

    #[inline(always)]
    fn patch_special(
        mask: uint32x4_t,
        fast_out: Self,
        x: Self,
        y: Self,
        f: fn(f32, f32) -> f32,
    ) -> Self {
        // SAFETY: Only invoked inside `#[target_feature(enable = "neon")]` drivers.
        Self(unsafe { patch_special_neon_f32(mask, fast_out.0, x.0, y.0, f) })
    }

    #[inline(always)]
    fn lookup_exp_16(table: &Exp16Table<f32>, idx: uint32x4_t) -> (Self, Self) {
        // SAFETY: Only invoked inside `#[target_feature(enable = "neon")]` drivers; register-only.
        let i0 = (unsafe { vgetq_lane_u32::<0>(idx) } as usize) & 15;
        // SAFETY: Only invoked inside `#[target_feature(enable = "neon")]` drivers; register-only.
        let i1 = (unsafe { vgetq_lane_u32::<1>(idx) } as usize) & 15;
        // SAFETY: Only invoked inside `#[target_feature(enable = "neon")]` drivers; register-only.
        let i2 = (unsafe { vgetq_lane_u32::<2>(idx) } as usize) & 15;
        // SAFETY: Only invoked inside `#[target_feature(enable = "neon")]` drivers; register-only.
        let i3 = (unsafe { vgetq_lane_u32::<3>(idx) } as usize) & 15;
        let p0_ptr = table.aos[i0].as_ptr();
        let p1_ptr = table.aos[i1].as_ptr();
        let p2_ptr = table.aos[i2].as_ptr();
        let p3_ptr = table.aos[i3].as_ptr();
        // SAFETY: `table.aos[i0]` is a live `[f32; 2]` (8 bytes); `vld1_f32` requires no alignment.
        let p0 = unsafe { vld1_f32(p0_ptr) };
        // SAFETY: `table.aos[i1]` is a live `[f32; 2]` (8 bytes); `vld1_f32` requires no alignment.
        let p1 = unsafe { vld1_f32(p1_ptr) };
        // SAFETY: `table.aos[i2]` is a live `[f32; 2]` (8 bytes); `vld1_f32` requires no alignment.
        let p2 = unsafe { vld1_f32(p2_ptr) };
        // SAFETY: `table.aos[i3]` is a live `[f32; 2]` (8 bytes); `vld1_f32` requires no alignment.
        let p3 = unsafe { vld1_f32(p3_ptr) };
        // SAFETY: Only invoked inside `#[target_feature(enable = "neon")]` drivers; register-only.
        let q01 = unsafe { vcombine_f32(p0, p1) };
        // SAFETY: Only invoked inside `#[target_feature(enable = "neon")]` drivers; register-only.
        let q23 = unsafe { vcombine_f32(p2, p3) };
        // SAFETY: Only invoked inside `#[target_feature(enable = "neon")]` drivers; register-only.
        let t_hi = unsafe { vuzp1q_f32(q01, q23) };
        // SAFETY: Only invoked inside `#[target_feature(enable = "neon")]` drivers; register-only.
        let t_lo = unsafe { vuzp2q_f32(q01, q23) };
        (Self(t_hi), Self(t_lo))
    }

    #[inline(always)]
    fn lookup_ln(table: &Ln64Table, idx: uint32x4_t) -> (Self, Self, Self) {
        // SAFETY: Only invoked inside `#[target_feature(enable = "neon")]` drivers; register-only.
        let i0 = (unsafe { vgetq_lane_u32::<0>(idx) } as usize) & 63;
        // SAFETY: Only invoked inside `#[target_feature(enable = "neon")]` drivers; register-only.
        let i1 = (unsafe { vgetq_lane_u32::<1>(idx) } as usize) & 63;
        // SAFETY: Only invoked inside `#[target_feature(enable = "neon")]` drivers; register-only.
        let i2 = (unsafe { vgetq_lane_u32::<2>(idx) } as usize) & 63;
        // SAFETY: Only invoked inside `#[target_feature(enable = "neon")]` drivers; register-only.
        let i3 = (unsafe { vgetq_lane_u32::<3>(idx) } as usize) & 63;
        let p0 = table.aos[i0].as_ptr();
        let p1 = table.aos[i1].as_ptr();
        let p2 = table.aos[i2].as_ptr();
        let p3 = table.aos[i3].as_ptr();
        // SAFETY: `table.aos[i0]` is a live `[f32; 4]` (16 bytes); `vld1q_f32` requires no alignment.
        let r0 = unsafe { vld1q_f32(p0) };
        // SAFETY: `table.aos[i1]` is a live `[f32; 4]` (16 bytes); `vld1q_f32` requires no alignment.
        let r1 = unsafe { vld1q_f32(p1) };
        // SAFETY: `table.aos[i2]` is a live `[f32; 4]` (16 bytes); `vld1q_f32` requires no alignment.
        let r2 = unsafe { vld1q_f32(p2) };
        // SAFETY: `table.aos[i3]` is a live `[f32; 4]` (16 bytes); `vld1q_f32` requires no alignment.
        let r3 = unsafe { vld1q_f32(p3) };

        // SAFETY: Only invoked inside `#[target_feature(enable = "neon")]` drivers; register-only.
        let u0 = unsafe { vuzp1q_f32(r0, r1) };
        // SAFETY: Only invoked inside `#[target_feature(enable = "neon")]` drivers; register-only.
        let u1 = unsafe { vuzp2q_f32(r0, r1) };
        // SAFETY: Only invoked inside `#[target_feature(enable = "neon")]` drivers; register-only.
        let u2 = unsafe { vuzp1q_f32(r2, r3) };
        // SAFETY: Only invoked inside `#[target_feature(enable = "neon")]` drivers; register-only.
        let u3 = unsafe { vuzp2q_f32(r2, r3) };
        // SAFETY: Only invoked inside `#[target_feature(enable = "neon")]` drivers; register-only.
        let inv_c = unsafe { vuzp1q_f32(u0, u2) };
        // SAFETY: Only invoked inside `#[target_feature(enable = "neon")]` drivers; register-only.
        let ln_hi = unsafe { vuzp1q_f32(u1, u3) };
        // SAFETY: Only invoked inside `#[target_feature(enable = "neon")]` drivers; register-only.
        let ln_lo = unsafe { vuzp2q_f32(u0, u2) };
        (Self(inv_c), Self(ln_hi), Self(ln_lo))
    }
}

#[inline(always)]
fn loadu_f64x2(src: &[f64; 2]) -> float64x2_t {
    let ptr = src.as_ptr();
    // SAFETY: `src` is a live shared `[f64; 2]` (16 initialized bytes with valid provenance);
    // `vld1q_f64` imposes no 16-byte alignment requirement and is only invoked inside NEON drivers.
    unsafe { vld1q_f64(ptr) }
}

#[inline(always)]
fn storeu_f64x2(dst: &mut [f64; 2], vals: float64x2_t) {
    let ptr = dst.as_mut_ptr();
    // SAFETY: `dst` is an exclusive mutable `[f64; 2]` (16 writable bytes, unaliased);
    // `vst1q_f64` imposes no 16-byte alignment requirement and is only invoked inside NEON drivers.
    unsafe { vst1q_f64(ptr, vals) }
}

#[inline(always)]
fn loadu_f32x4(src: &[f32; 4]) -> float32x4_t {
    let ptr = src.as_ptr();
    // SAFETY: `src` is a live shared `[f32; 4]` (16 initialized bytes with valid provenance);
    // `vld1q_f32` imposes no 16-byte alignment requirement and is only invoked inside NEON drivers.
    unsafe { vld1q_f32(ptr) }
}

#[inline(always)]
fn storeu_f32x4(dst: &mut [f32; 4], vals: float32x4_t) {
    let ptr = dst.as_mut_ptr();
    // SAFETY: `dst` is an exclusive mutable `[f32; 4]` (16 writable bytes, unaliased);
    // `vst1q_f32` imposes no 16-byte alignment requirement and is only invoked inside NEON drivers.
    unsafe { vst1q_f32(ptr, vals) }
}

#[cold]
#[inline(never)]
#[target_feature(enable = "neon")]
fn patch_special_neon_f64(
    mask: uint64x2_t,
    fast_out: float64x2_t,
    x: float64x2_t,
    y: float64x2_t,
    f: fn(f64, f64) -> f64,
) -> float64x2_t {
    let mut out = [0.0_f64; 2];
    let mut xa = [0.0_f64; 2];
    let mut ya = [0.0_f64; 2];
    storeu_f64x2(&mut out, fast_out);
    storeu_f64x2(&mut xa, x);
    storeu_f64x2(&mut ya, y);
    // SAFETY: `target_feature(enable = "neon")` is active; register-only.
    let m0 = unsafe { vgetq_lane_u64::<0>(mask) };
    if m0 != 0 {
        out[0] = f(xa[0], ya[0]);
    }
    // SAFETY: `target_feature(enable = "neon")` is active; register-only.
    let m1 = unsafe { vgetq_lane_u64::<1>(mask) };
    if m1 != 0 {
        out[1] = f(xa[1], ya[1]);
    }
    loadu_f64x2(&out)
}

#[cold]
#[inline(never)]
#[target_feature(enable = "neon")]
fn patch_special_neon_f32(
    mask: uint32x4_t,
    fast_out: float32x4_t,
    x: float32x4_t,
    y: float32x4_t,
    f: fn(f32, f32) -> f32,
) -> float32x4_t {
    let mut out = [0.0_f32; 4];
    let mut xa = [0.0_f32; 4];
    let mut ya = [0.0_f32; 4];
    storeu_f32x4(&mut out, fast_out);
    storeu_f32x4(&mut xa, x);
    storeu_f32x4(&mut ya, y);
    // SAFETY: `target_feature(enable = "neon")` is active; register-only.
    let m0 = unsafe { vgetq_lane_u32::<0>(mask) };
    if m0 != 0 {
        out[0] = f(xa[0], ya[0]);
    }
    // SAFETY: `target_feature(enable = "neon")` is active; register-only.
    let m1 = unsafe { vgetq_lane_u32::<1>(mask) };
    if m1 != 0 {
        out[1] = f(xa[1], ya[1]);
    }
    // SAFETY: `target_feature(enable = "neon")` is active; register-only.
    let m2 = unsafe { vgetq_lane_u32::<2>(mask) };
    if m2 != 0 {
        out[2] = f(xa[2], ya[2]);
    }
    // SAFETY: `target_feature(enable = "neon")` is active; register-only.
    let m3 = unsafe { vgetq_lane_u32::<3>(mask) };
    if m3 != 0 {
        out[3] = f(xa[3], ya[3]);
    }
    loadu_f32x4(&out)
}

#[target_feature(enable = "neon")]
fn map_f64_into_impl<Op: UnaryF64Op>(src: &[f64], dst: &mut [f64], op: Op) {
    let (s_rem, d_rem) = if Op::UNROLL_4X {
        let (s8, s_t) = src.as_chunks::<8>();
        let (d8, d_t) = dst.as_chunks_mut::<8>();
        for (sb, db) in s8.iter().zip(d8) {
            let sc = sb.as_chunks::<2>().0;
            let dc = db.as_chunks_mut::<2>().0;
            let v0 = NeonF64(loadu_f64x2(&sc[0]));
            let v1 = NeonF64(loadu_f64x2(&sc[1]));
            let v2 = NeonF64(loadu_f64x2(&sc[2]));
            let v3 = NeonF64(loadu_f64x2(&sc[3]));
            let r0 = op.eval(v0);
            let r1 = op.eval(v1);
            let r2 = op.eval(v2);
            let r3 = op.eval(v3);
            storeu_f64x2(&mut dc[0], r0.0);
            storeu_f64x2(&mut dc[1], r1.0);
            storeu_f64x2(&mut dc[2], r2.0);
            storeu_f64x2(&mut dc[3], r3.0);
        }
        (s_t, d_t)
    } else {
        (src, dst)
    };
    let (s4, s_tail) = s_rem.as_chunks::<4>();
    let (d4, d_tail) = d_rem.as_chunks_mut::<4>();
    if Op::UNROLL_4X {
        if let ([sb], [db]) = (s4, d4) {
            let sc = sb.as_chunks::<2>().0;
            let dc = db.as_chunks_mut::<2>().0;
            let v0 = NeonF64(loadu_f64x2(&sc[0]));
            let v1 = NeonF64(loadu_f64x2(&sc[1]));
            let (r0, r1) = op.eval_pair(v0, v1);
            storeu_f64x2(&mut dc[0], r0.0);
            storeu_f64x2(&mut dc[1], r1.0);
        }
    } else {
        for (sb, db) in s4.iter().zip(d4) {
            let sc = sb.as_chunks::<2>().0;
            let dc = db.as_chunks_mut::<2>().0;
            let v0 = NeonF64(loadu_f64x2(&sc[0]));
            let v1 = NeonF64(loadu_f64x2(&sc[1]));
            let (r0, r1) = op.eval_pair(v0, v1);
            storeu_f64x2(&mut dc[0], r0.0);
            storeu_f64x2(&mut dc[1], r1.0);
        }
    }
    let (s2, s_final) = s_tail.as_chunks::<2>();
    let (d2, d_final) = d_tail.as_chunks_mut::<2>();
    if let ([sc], [dc]) = (s2, d2) {
        let r = op.eval(NeonF64(loadu_f64x2(sc)));
        storeu_f64x2(dc, r.0);
    }
    for (&x, y) in s_final.iter().zip(d_final) {
        *y = op.eval(ScalarF64(x)).0;
    }
}

#[target_feature(enable = "neon")]
fn map_f64_in_place_impl<Op: UnaryF64Op>(buf: &mut [f64], op: Op) {
    let rem = if Op::UNROLL_4X {
        let (b8, t) = buf.as_chunks_mut::<8>();
        for blk in b8 {
            let c = blk.as_chunks_mut::<2>().0;
            let v0 = NeonF64(loadu_f64x2(&c[0]));
            let v1 = NeonF64(loadu_f64x2(&c[1]));
            let v2 = NeonF64(loadu_f64x2(&c[2]));
            let v3 = NeonF64(loadu_f64x2(&c[3]));
            let r0 = op.eval(v0);
            let r1 = op.eval(v1);
            let r2 = op.eval(v2);
            let r3 = op.eval(v3);
            storeu_f64x2(&mut c[0], r0.0);
            storeu_f64x2(&mut c[1], r1.0);
            storeu_f64x2(&mut c[2], r2.0);
            storeu_f64x2(&mut c[3], r3.0);
        }
        t
    } else {
        buf
    };
    let (b4, tail) = rem.as_chunks_mut::<4>();
    if Op::UNROLL_4X {
        if let [blk] = b4 {
            let c = blk.as_chunks_mut::<2>().0;
            let v0 = NeonF64(loadu_f64x2(&c[0]));
            let v1 = NeonF64(loadu_f64x2(&c[1]));
            let (r0, r1) = op.eval_pair(v0, v1);
            storeu_f64x2(&mut c[0], r0.0);
            storeu_f64x2(&mut c[1], r1.0);
        }
    } else {
        for blk in b4 {
            let c = blk.as_chunks_mut::<2>().0;
            let v0 = NeonF64(loadu_f64x2(&c[0]));
            let v1 = NeonF64(loadu_f64x2(&c[1]));
            let (r0, r1) = op.eval_pair(v0, v1);
            storeu_f64x2(&mut c[0], r0.0);
            storeu_f64x2(&mut c[1], r1.0);
        }
    }
    let (b2, final_rem) = tail.as_chunks_mut::<2>();
    if let [c] = b2 {
        let r = op.eval(NeonF64(loadu_f64x2(c)));
        storeu_f64x2(c, r.0);
    }
    for x in final_rem {
        *x = op.eval(ScalarF64(*x)).0;
    }
}

#[target_feature(enable = "neon")]
fn map_f32_into_impl<Op: UnaryF32Op>(src: &[f32], dst: &mut [f32], op: Op) {
    let (s_rem, d_rem) = if Op::UNROLL_4X {
        let (s16, s_t) = src.as_chunks::<16>();
        let (d16, d_t) = dst.as_chunks_mut::<16>();
        for (sb, db) in s16.iter().zip(d16) {
            let sc = sb.as_chunks::<4>().0;
            let dc = db.as_chunks_mut::<4>().0;
            let v0 = NeonF32(loadu_f32x4(&sc[0]));
            let v1 = NeonF32(loadu_f32x4(&sc[1]));
            let v2 = NeonF32(loadu_f32x4(&sc[2]));
            let v3 = NeonF32(loadu_f32x4(&sc[3]));
            let r0 = op.eval(v0);
            let r1 = op.eval(v1);
            let r2 = op.eval(v2);
            let r3 = op.eval(v3);
            storeu_f32x4(&mut dc[0], r0.0);
            storeu_f32x4(&mut dc[1], r1.0);
            storeu_f32x4(&mut dc[2], r2.0);
            storeu_f32x4(&mut dc[3], r3.0);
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
            let v0 = NeonF32(loadu_f32x4(&sc[0]));
            let v1 = NeonF32(loadu_f32x4(&sc[1]));
            let (r0, r1) = op.eval_pair(v0, v1);
            storeu_f32x4(&mut dc[0], r0.0);
            storeu_f32x4(&mut dc[1], r1.0);
        }
    } else {
        for (sb, db) in s8.iter().zip(d8) {
            let sc = sb.as_chunks::<4>().0;
            let dc = db.as_chunks_mut::<4>().0;
            let v0 = NeonF32(loadu_f32x4(&sc[0]));
            let v1 = NeonF32(loadu_f32x4(&sc[1]));
            let (r0, r1) = op.eval_pair(v0, v1);
            storeu_f32x4(&mut dc[0], r0.0);
            storeu_f32x4(&mut dc[1], r1.0);
        }
    }
    let (s4, s_final) = s_tail.as_chunks::<4>();
    let (d4, d_final) = d_tail.as_chunks_mut::<4>();
    if let ([sc], [dc]) = (s4, d4) {
        let r = op.eval(NeonF32(loadu_f32x4(sc)));
        storeu_f32x4(dc, r.0);
    }
    for (&x, y) in s_final.iter().zip(d_final) {
        *y = op.eval(ScalarF32(x)).0;
    }
}

#[target_feature(enable = "neon")]
fn map_f32_in_place_impl<Op: UnaryF32Op>(buf: &mut [f32], op: Op) {
    let rem = if Op::UNROLL_4X {
        let (b16, t) = buf.as_chunks_mut::<16>();
        for blk in b16 {
            let c = blk.as_chunks_mut::<4>().0;
            let v0 = NeonF32(loadu_f32x4(&c[0]));
            let v1 = NeonF32(loadu_f32x4(&c[1]));
            let v2 = NeonF32(loadu_f32x4(&c[2]));
            let v3 = NeonF32(loadu_f32x4(&c[3]));
            let r0 = op.eval(v0);
            let r1 = op.eval(v1);
            let r2 = op.eval(v2);
            let r3 = op.eval(v3);
            storeu_f32x4(&mut c[0], r0.0);
            storeu_f32x4(&mut c[1], r1.0);
            storeu_f32x4(&mut c[2], r2.0);
            storeu_f32x4(&mut c[3], r3.0);
        }
        t
    } else {
        buf
    };
    let (b8, tail) = rem.as_chunks_mut::<8>();
    if Op::UNROLL_4X {
        if let [blk] = b8 {
            let c = blk.as_chunks_mut::<4>().0;
            let v0 = NeonF32(loadu_f32x4(&c[0]));
            let v1 = NeonF32(loadu_f32x4(&c[1]));
            let (r0, r1) = op.eval_pair(v0, v1);
            storeu_f32x4(&mut c[0], r0.0);
            storeu_f32x4(&mut c[1], r1.0);
        }
    } else {
        for blk in b8 {
            let c = blk.as_chunks_mut::<4>().0;
            let v0 = NeonF32(loadu_f32x4(&c[0]));
            let v1 = NeonF32(loadu_f32x4(&c[1]));
            let (r0, r1) = op.eval_pair(v0, v1);
            storeu_f32x4(&mut c[0], r0.0);
            storeu_f32x4(&mut c[1], r1.0);
        }
    }
    let (b4, final_rem) = tail.as_chunks_mut::<4>();
    if let [c] = b4 {
        let r = op.eval(NeonF32(loadu_f32x4(c)));
        storeu_f32x4(c, r.0);
    }
    for x in final_rem {
        *x = op.eval(ScalarF32(*x)).0;
    }
}

/// Evaluate `op` from `src` into `dst` using NEON (or scalar fallback if unavailable).
#[inline]
pub(crate) fn map_f64_into<Op: UnaryF64Op>(src: &[f64], dst: &mut [f64], op: Op) {
    if !has_neon() {
        scalar::map_f64_into(src, dst, op);
        return;
    }
    // SAFETY: `has_neon()` verified NEON support; slices are bounds-safe.
    unsafe { map_f64_into_impl(src, dst, op) };
}

/// Evaluate `op` in place on `buf` using NEON (or scalar fallback if unavailable).
#[inline]
pub(crate) fn map_f64_in_place<Op: UnaryF64Op>(buf: &mut [f64], op: Op) {
    if !has_neon() {
        scalar::map_f64_in_place(buf, op);
        return;
    }
    // SAFETY: `has_neon()` verified NEON support; slice is bounds-safe.
    unsafe { map_f64_in_place_impl(buf, op) };
}

/// Evaluate `op` from `src` into `dst` using NEON (or scalar fallback if unavailable).
#[inline]
pub(crate) fn map_f32_into<Op: UnaryF32Op>(src: &[f32], dst: &mut [f32], op: Op) {
    if !has_neon() {
        scalar::map_f32_into(src, dst, op);
        return;
    }
    // SAFETY: `has_neon()` verified NEON support; slices are bounds-safe.
    unsafe { map_f32_into_impl(src, dst, op) };
}

/// Evaluate `op` in place on `buf` using NEON (or scalar fallback if unavailable).
#[inline]
pub(crate) fn map_f32_in_place<Op: UnaryF32Op>(buf: &mut [f32], op: Op) {
    if !has_neon() {
        scalar::map_f32_in_place(buf, op);
        return;
    }
    // SAFETY: `has_neon()` verified NEON support; slice is bounds-safe.
    unsafe { map_f32_in_place_impl(buf, op) };
}

#[target_feature(enable = "neon")]
fn map_binary_f64_into_impl<Op: BinaryF64Op>(base: &[f64], exp: &[f64], dst: &mut [f64], op: Op) {
    let (b4, b_tail) = base.as_chunks::<4>();
    let (e4, e_tail) = exp.as_chunks::<4>();
    let (d4, d_tail) = dst.as_chunks_mut::<4>();
    for ((bb, eb), db) in b4.iter().zip(e4).zip(d4) {
        let bc = bb.as_chunks::<2>().0;
        let ec = eb.as_chunks::<2>().0;
        let dc = db.as_chunks_mut::<2>().0;
        let (r0, r1) = op.eval_pair(
            NeonF64(loadu_f64x2(&bc[0])),
            NeonF64(loadu_f64x2(&ec[0])),
            NeonF64(loadu_f64x2(&bc[1])),
            NeonF64(loadu_f64x2(&ec[1])),
        );
        storeu_f64x2(&mut dc[0], r0.0);
        storeu_f64x2(&mut dc[1], r1.0);
    }
    let (b2, b_final) = b_tail.as_chunks::<2>();
    let (e2, e_final) = e_tail.as_chunks::<2>();
    let (d2, d_final) = d_tail.as_chunks_mut::<2>();
    if let ([bc], [ec], [dc]) = (b2, e2, d2) {
        let r = op.eval(NeonF64(loadu_f64x2(bc)), NeonF64(loadu_f64x2(ec)));
        storeu_f64x2(dc, r.0);
    }
    for ((&x, &y), z) in b_final.iter().zip(e_final).zip(d_final) {
        *z = op.eval(ScalarF64(x), ScalarF64(y)).0;
    }
}

#[target_feature(enable = "neon")]
fn map_binary_f64_in_place_impl<Op: BinaryF64Op>(base: &mut [f64], exp: &[f64], op: Op) {
    let (b4, b_tail) = base.as_chunks_mut::<4>();
    let (e4, e_tail) = exp.as_chunks::<4>();
    for (bb, eb) in b4.iter_mut().zip(e4) {
        let bc = bb.as_chunks_mut::<2>().0;
        let ec = eb.as_chunks::<2>().0;
        let (r0, r1) = op.eval_pair(
            NeonF64(loadu_f64x2(&bc[0])),
            NeonF64(loadu_f64x2(&ec[0])),
            NeonF64(loadu_f64x2(&bc[1])),
            NeonF64(loadu_f64x2(&ec[1])),
        );
        storeu_f64x2(&mut bc[0], r0.0);
        storeu_f64x2(&mut bc[1], r1.0);
    }
    let (b2, b_final) = b_tail.as_chunks_mut::<2>();
    let (e2, e_final) = e_tail.as_chunks::<2>();
    if let ([bc], [ec]) = (b2, e2) {
        let r = op.eval(NeonF64(loadu_f64x2(bc)), NeonF64(loadu_f64x2(ec)));
        storeu_f64x2(bc, r.0);
    }
    for (x, &y) in b_final.iter_mut().zip(e_final) {
        *x = op.eval(ScalarF64(*x), ScalarF64(y)).0;
    }
}

#[target_feature(enable = "neon")]
fn map_binary_f32_into_impl<Op: BinaryF32Op>(base: &[f32], exp: &[f32], dst: &mut [f32], op: Op) {
    let (b8, b_tail) = base.as_chunks::<8>();
    let (e8, e_tail) = exp.as_chunks::<8>();
    let (d8, d_tail) = dst.as_chunks_mut::<8>();
    for ((bb, eb), db) in b8.iter().zip(e8).zip(d8) {
        let bc = bb.as_chunks::<4>().0;
        let ec = eb.as_chunks::<4>().0;
        let dc = db.as_chunks_mut::<4>().0;
        let (r0, r1) = op.eval_pair(
            NeonF32(loadu_f32x4(&bc[0])),
            NeonF32(loadu_f32x4(&ec[0])),
            NeonF32(loadu_f32x4(&bc[1])),
            NeonF32(loadu_f32x4(&ec[1])),
        );
        storeu_f32x4(&mut dc[0], r0.0);
        storeu_f32x4(&mut dc[1], r1.0);
    }
    let (b4, b_final) = b_tail.as_chunks::<4>();
    let (e4, e_final) = e_tail.as_chunks::<4>();
    let (d4, d_final) = d_tail.as_chunks_mut::<4>();
    if let ([bc], [ec], [dc]) = (b4, e4, d4) {
        let r = op.eval(NeonF32(loadu_f32x4(bc)), NeonF32(loadu_f32x4(ec)));
        storeu_f32x4(dc, r.0);
    }
    for ((&x, &y), z) in b_final.iter().zip(e_final).zip(d_final) {
        *z = op.eval(ScalarF32(x), ScalarF32(y)).0;
    }
}

#[target_feature(enable = "neon")]
fn map_binary_f32_in_place_impl<Op: BinaryF32Op>(base: &mut [f32], exp: &[f32], op: Op) {
    let (b8, b_tail) = base.as_chunks_mut::<8>();
    let (e8, e_tail) = exp.as_chunks::<8>();
    for (bb, eb) in b8.iter_mut().zip(e8) {
        let bc = bb.as_chunks_mut::<4>().0;
        let ec = eb.as_chunks::<4>().0;
        let (r0, r1) = op.eval_pair(
            NeonF32(loadu_f32x4(&bc[0])),
            NeonF32(loadu_f32x4(&ec[0])),
            NeonF32(loadu_f32x4(&bc[1])),
            NeonF32(loadu_f32x4(&ec[1])),
        );
        storeu_f32x4(&mut bc[0], r0.0);
        storeu_f32x4(&mut bc[1], r1.0);
    }
    let (b4, b_final) = b_tail.as_chunks_mut::<4>();
    let (e4, e_final) = e_tail.as_chunks::<4>();
    if let ([bc], [ec]) = (b4, e4) {
        let r = op.eval(NeonF32(loadu_f32x4(bc)), NeonF32(loadu_f32x4(ec)));
        storeu_f32x4(bc, r.0);
    }
    for (x, &y) in b_final.iter_mut().zip(e_final) {
        *x = op.eval(ScalarF32(*x), ScalarF32(y)).0;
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

/// Evaluate binary `op` from `(base, exp)` into `dst` using NEON (or scalar fallback).
#[inline]
pub(crate) fn map_binary_f64_into<Op: BinaryF64Op>(
    base: &[f64],
    exp: &[f64],
    dst: &mut [f64],
    op: Op,
) {
    if !has_neon() {
        map_binary_f64_into_fallback(base, exp, dst, op);
        return;
    }
    // SAFETY: `has_neon()` verified NEON support; slices are bounds-safe.
    unsafe { map_binary_f64_into_impl(base, exp, dst, op) };
}

/// Evaluate binary `op` in place on `base` with `exp` using NEON (or scalar fallback).
#[inline]
pub(crate) fn map_binary_f64_in_place<Op: BinaryF64Op>(base: &mut [f64], exp: &[f64], op: Op) {
    if !has_neon() {
        map_binary_f64_in_place_fallback(base, exp, op);
        return;
    }
    // SAFETY: `has_neon()` verified NEON support; slices are bounds-safe.
    unsafe { map_binary_f64_in_place_impl(base, exp, op) };
}

/// Evaluate binary `op` from `(base, exp)` into `dst` using NEON (or scalar fallback).
#[inline]
pub(crate) fn map_binary_f32_into<Op: BinaryF32Op>(
    base: &[f32],
    exp: &[f32],
    dst: &mut [f32],
    op: Op,
) {
    if !has_neon() {
        map_binary_f32_into_fallback(base, exp, dst, op);
        return;
    }
    // SAFETY: `has_neon()` verified NEON support; slices are bounds-safe.
    unsafe { map_binary_f32_into_impl(base, exp, dst, op) };
}

/// Evaluate binary `op` in place on `base` with `exp` using NEON (or scalar fallback).
#[inline]
pub(crate) fn map_binary_f32_in_place<Op: BinaryF32Op>(base: &mut [f32], exp: &[f32], op: Op) {
    if !has_neon() {
        map_binary_f32_in_place_fallback(base, exp, op);
        return;
    }
    // SAFETY: `has_neon()` verified NEON support; slices are bounds-safe.
    unsafe { map_binary_f32_in_place_impl(base, exp, op) };
}

#[target_feature(enable = "neon")]
fn map_dual_f64_into_impl<Op: UnaryDualF64Op>(
    src: &[f64],
    dst0: &mut [f64],
    dst1: &mut [f64],
    op: Op,
) {
    let (s4, s_tail) = src.as_chunks::<4>();
    let (a4, a_tail) = dst0.as_chunks_mut::<4>();
    let (b4, b_tail) = dst1.as_chunks_mut::<4>();
    for ((sb, ab), bb) in s4.iter().zip(a4).zip(b4) {
        let sc = sb.as_chunks::<2>().0;
        let ac = ab.as_chunks_mut::<2>().0;
        let bc = bb.as_chunks_mut::<2>().0;
        let ((r0a, r0b), (r1a, r1b)) =
            op.eval_pair(NeonF64(loadu_f64x2(&sc[0])), NeonF64(loadu_f64x2(&sc[1])));
        storeu_f64x2(&mut ac[0], r0a.0);
        storeu_f64x2(&mut bc[0], r0b.0);
        storeu_f64x2(&mut ac[1], r1a.0);
        storeu_f64x2(&mut bc[1], r1b.0);
    }
    let (s2, s_final) = s_tail.as_chunks::<2>();
    let (a2, a_final) = a_tail.as_chunks_mut::<2>();
    let (b2, b_final) = b_tail.as_chunks_mut::<2>();
    if let ([sc], [ac], [bc]) = (s2, a2, b2) {
        let (ra, rb) = op.eval(NeonF64(loadu_f64x2(sc)));
        storeu_f64x2(ac, ra.0);
        storeu_f64x2(bc, rb.0);
    }
    for ((&x, ya), yb) in s_final.iter().zip(a_final).zip(b_final) {
        let (ra, rb) = op.eval(ScalarF64(x));
        *ya = ra.0;
        *yb = rb.0;
    }
}

#[target_feature(enable = "neon")]
fn map_dual_f32_into_impl<Op: UnaryDualF32Op>(
    src: &[f32],
    dst0: &mut [f32],
    dst1: &mut [f32],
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
            op.eval_pair(NeonF32(loadu_f32x4(&sc[0])), NeonF32(loadu_f32x4(&sc[1])));
        storeu_f32x4(&mut ac[0], r0a.0);
        storeu_f32x4(&mut bc[0], r0b.0);
        storeu_f32x4(&mut ac[1], r1a.0);
        storeu_f32x4(&mut bc[1], r1b.0);
    }
    let (s4, s_final) = s_tail.as_chunks::<4>();
    let (a4, a_final) = a_tail.as_chunks_mut::<4>();
    let (b4, b_final) = b_tail.as_chunks_mut::<4>();
    if let ([sc], [ac], [bc]) = (s4, a4, b4) {
        let (ra, rb) = op.eval(NeonF32(loadu_f32x4(sc)));
        storeu_f32x4(ac, ra.0);
        storeu_f32x4(bc, rb.0);
    }
    for ((&x, ya), yb) in s_final.iter().zip(a_final).zip(b_final) {
        let (ra, rb) = op.eval(ScalarF32(x));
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

/// Evaluate dual-output `op` from `src` into `(dst0, dst1)` using NEON (or scalar fallback).
#[inline]
pub(crate) fn map_dual_f64_into<Op: UnaryDualF64Op>(
    src: &[f64],
    dst0: &mut [f64],
    dst1: &mut [f64],
    op: Op,
) {
    if !has_neon() {
        map_dual_f64_into_fallback(src, dst0, dst1, op);
        return;
    }
    // SAFETY: `has_neon()` verified NEON support; slices are bounds-safe.
    unsafe { map_dual_f64_into_impl(src, dst0, dst1, op) };
}

/// Evaluate dual-output `op` from `src` into `(dst0, dst1)` using NEON (or scalar fallback).
#[inline]
pub(crate) fn map_dual_f32_into<Op: UnaryDualF32Op>(
    src: &[f32],
    dst0: &mut [f32],
    dst1: &mut [f32],
    op: Op,
) {
    if !has_neon() {
        map_dual_f32_into_fallback(src, dst0, dst1, op);
        return;
    }
    // SAFETY: `has_neon()` verified NEON support; slices are bounds-safe.
    unsafe { map_dual_f32_into_impl(src, dst0, dst1, op) };
}
