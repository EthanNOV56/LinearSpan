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
    vceqq_f32, vceqq_f64, vcgtq_f32, vcgtq_f64, vcltq_f32, vcltq_f64, vcvtq_f32_s32, vcvtq_f64_s64,
    vdivq_f32, vdivq_f64, vdupq_n_f32, vdupq_n_f64, vdupq_n_u32, vdupq_n_u64, vfmaq_f32, vfmaq_f64,
    vfmsq_f32, vfmsq_f64, vld1q_f32, vld1q_f64, vmulq_f32, vmulq_f64, vmvnq_u32, vnegq_f32,
    vnegq_f64, vorrq_u32, vorrq_u64, vreinterpretq_f32_u32, vreinterpretq_f64_u64,
    vreinterpretq_s32_u32, vreinterpretq_s64_u64, vreinterpretq_u32_f32, vreinterpretq_u32_u64,
    vreinterpretq_u64_f64, vreinterpretq_u64_u32, vshlq_n_u32, vshlq_n_u64, vshrq_n_u32,
    vshrq_n_u64, vsqrtq_f32, vsqrtq_f64, vst1q_f32, vst1q_f64, vsubq_f32, vsubq_f64, vsubq_u32,
    vsubq_u64,
};

use super::scalar::{self, ScalarF32, ScalarF64};
use super::{SimdFloat, UnaryF32Op, UnaryF64Op};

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
    fn bits_shr_u1(a: uint64x2_t) -> uint64x2_t {
        // SAFETY: Only invoked inside `#[target_feature(enable = "neon")]` drivers; register-only.
        unsafe { vshrq_n_u64::<1>(a) }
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
}

impl SimdFloat for NeonF32 {
    type Scalar = f32;
    type ScalarBits = u32;
    type Bits = uint32x4_t;
    type Mask = uint32x4_t;
    const LANES: usize = 4;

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
    fn bits_shr_u1(a: uint32x4_t) -> uint32x4_t {
        // SAFETY: Only invoked inside `#[target_feature(enable = "neon")]` drivers; register-only.
        unsafe { vshrq_n_u32::<1>(a) }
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
}

#[inline]
#[target_feature(enable = "neon")]
fn loadu_f64x2(src: &[f64; 2]) -> float64x2_t {
    let ptr = src.as_ptr();
    // SAFETY: `src` is a live shared `[f64; 2]` (16 initialized bytes with valid provenance);
    // `vld1q_f64` imposes no 16-byte alignment requirement and `neon` is enabled.
    unsafe { vld1q_f64(ptr) }
}

#[inline]
#[target_feature(enable = "neon")]
fn storeu_f64x2(dst: &mut [f64; 2], vals: float64x2_t) {
    let ptr = dst.as_mut_ptr();
    // SAFETY: `dst` is an exclusive mutable `[f64; 2]` (16 writable bytes, unaliased);
    // `vst1q_f64` imposes no 16-byte alignment requirement and `neon` is enabled.
    unsafe { vst1q_f64(ptr, vals) }
}

#[inline]
#[target_feature(enable = "neon")]
fn loadu_f32x4(src: &[f32; 4]) -> float32x4_t {
    let ptr = src.as_ptr();
    // SAFETY: `src` is a live shared `[f32; 4]` (16 initialized bytes with valid provenance);
    // `vld1q_f32` imposes no 16-byte alignment requirement and `neon` is enabled.
    unsafe { vld1q_f32(ptr) }
}

#[inline]
#[target_feature(enable = "neon")]
fn storeu_f32x4(dst: &mut [f32; 4], vals: float32x4_t) {
    let ptr = dst.as_mut_ptr();
    // SAFETY: `dst` is an exclusive mutable `[f32; 4]` (16 writable bytes, unaliased);
    // `vst1q_f32` imposes no 16-byte alignment requirement and `neon` is enabled.
    unsafe { vst1q_f32(ptr, vals) }
}

#[target_feature(enable = "neon")]
fn map_f64_into_impl<Op: UnaryF64Op>(src: &[f64], dst: &mut [f64], op: Op) {
    let (s4, s_tail) = src.as_chunks::<4>();
    let (d4, d_tail) = dst.as_chunks_mut::<4>();
    for (sb, db) in s4.iter().zip(d4) {
        let sc = sb.as_chunks::<2>().0;
        let dc = db.as_chunks_mut::<2>().0;
        let v0 = NeonF64(loadu_f64x2(&sc[0]));
        let v1 = NeonF64(loadu_f64x2(&sc[1]));
        let r0 = op.eval(v0);
        let r1 = op.eval(v1);
        storeu_f64x2(&mut dc[0], r0.0);
        storeu_f64x2(&mut dc[1], r1.0);
    }
    let (s2, s_rem) = s_tail.as_chunks::<2>();
    let (d2, d_rem) = d_tail.as_chunks_mut::<2>();
    for (sc, dc) in s2.iter().zip(d2) {
        let r = op.eval(NeonF64(loadu_f64x2(sc)));
        storeu_f64x2(dc, r.0);
    }
    for (&x, y) in s_rem.iter().zip(d_rem) {
        *y = op.eval(ScalarF64(x)).0;
    }
}

#[target_feature(enable = "neon")]
fn map_f64_in_place_impl<Op: UnaryF64Op>(buf: &mut [f64], op: Op) {
    let (b4, tail) = buf.as_chunks_mut::<4>();
    for blk in b4 {
        let c = blk.as_chunks_mut::<2>().0;
        let v0 = NeonF64(loadu_f64x2(&c[0]));
        let v1 = NeonF64(loadu_f64x2(&c[1]));
        let r0 = op.eval(v0);
        let r1 = op.eval(v1);
        storeu_f64x2(&mut c[0], r0.0);
        storeu_f64x2(&mut c[1], r1.0);
    }
    let (b2, rem) = tail.as_chunks_mut::<2>();
    for c in b2 {
        let r = op.eval(NeonF64(loadu_f64x2(c)));
        storeu_f64x2(c, r.0);
    }
    for x in rem {
        *x = op.eval(ScalarF64(*x)).0;
    }
}

#[target_feature(enable = "neon")]
fn map_f32_into_impl<Op: UnaryF32Op>(src: &[f32], dst: &mut [f32], op: Op) {
    let (s8, s_tail) = src.as_chunks::<8>();
    let (d8, d_tail) = dst.as_chunks_mut::<8>();
    for (sb, db) in s8.iter().zip(d8) {
        let sc = sb.as_chunks::<4>().0;
        let dc = db.as_chunks_mut::<4>().0;
        let v0 = NeonF32(loadu_f32x4(&sc[0]));
        let v1 = NeonF32(loadu_f32x4(&sc[1]));
        let r0 = op.eval(v0);
        let r1 = op.eval(v1);
        storeu_f32x4(&mut dc[0], r0.0);
        storeu_f32x4(&mut dc[1], r1.0);
    }
    let (s4, s_rem) = s_tail.as_chunks::<4>();
    let (d4, d_rem) = d_tail.as_chunks_mut::<4>();
    for (sc, dc) in s4.iter().zip(d4) {
        let r = op.eval(NeonF32(loadu_f32x4(sc)));
        storeu_f32x4(dc, r.0);
    }
    for (&x, y) in s_rem.iter().zip(d_rem) {
        *y = op.eval(ScalarF32(x)).0;
    }
}

#[target_feature(enable = "neon")]
fn map_f32_in_place_impl<Op: UnaryF32Op>(buf: &mut [f32], op: Op) {
    let (b8, tail) = buf.as_chunks_mut::<8>();
    for blk in b8 {
        let c = blk.as_chunks_mut::<4>().0;
        let v0 = NeonF32(loadu_f32x4(&c[0]));
        let v1 = NeonF32(loadu_f32x4(&c[1]));
        let r0 = op.eval(v0);
        let r1 = op.eval(v1);
        storeu_f32x4(&mut c[0], r0.0);
        storeu_f32x4(&mut c[1], r1.0);
    }
    let (b4, rem) = tail.as_chunks_mut::<4>();
    for c in b4 {
        let r = op.eval(NeonF32(loadu_f32x4(c)));
        storeu_f32x4(c, r.0);
    }
    for x in rem {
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
