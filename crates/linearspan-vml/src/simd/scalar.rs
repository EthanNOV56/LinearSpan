//! 100% pure-safe scalar `SimdFloat` reference backend (`f64::mul_add` / `f32::mul_add`).
//!
//! Serves three roles simultaneously:
//! 1. Pure-safe fallback when compiled with `--no-default-features` or on non-SIMD targets.
//! 2. Inlined hardware-FMA tail evaluator inside `x86_avx2`, `x86_avx512`, and `aarch64_neon`
//!    `#[target_feature]` drivers (`0` past-the-end reads/writes, `0`-ULP lane identity).
//! 3. `0`-ULP bitwise differential oracle against all SIMD backends.

use super::{SimdFloat, UnaryF32Op, UnaryF64Op};

/// Pure-safe 1-lane `f64` vector wrapper.
#[derive(Clone, Copy)]
#[repr(transparent)]
pub(crate) struct ScalarF64(pub(crate) f64);

/// Pure-safe 1-lane `f32` vector wrapper.
#[derive(Clone, Copy)]
#[repr(transparent)]
pub(crate) struct ScalarF32(pub(crate) f32);

impl SimdFloat for ScalarF64 {
    type Scalar = f64;
    type ScalarBits = u64;
    type Bits = u64;
    type Mask = bool;
    const LANES: usize = 1;

    #[inline(always)]
    fn splat(v: f64) -> Self {
        Self(v)
    }

    #[inline(always)]
    fn splat_bits(v: u64) -> u64 {
        v
    }

    #[inline(always)]
    fn add(self, rhs: Self) -> Self {
        Self(self.0 + rhs.0)
    }

    #[inline(always)]
    fn sub(self, rhs: Self) -> Self {
        Self(self.0 - rhs.0)
    }

    #[inline(always)]
    fn mul(self, rhs: Self) -> Self {
        Self(self.0 * rhs.0)
    }

    #[inline(always)]
    fn div(self, rhs: Self) -> Self {
        Self(self.0 / rhs.0)
    }

    #[inline(always)]
    fn sqrt(self) -> Self {
        Self(self.0.sqrt())
    }

    #[inline(always)]
    fn neg(self) -> Self {
        Self(-self.0)
    }

    #[inline(always)]
    fn abs(self) -> Self {
        Self(self.0.abs())
    }

    #[inline(always)]
    fn fmadd(self, b: Self, c: Self) -> Self {
        Self(self.0.mul_add(b.0, c.0))
    }

    #[inline(always)]
    fn fnmadd(self, b: Self, c: Self) -> Self {
        Self((-self.0).mul_add(b.0, c.0))
    }

    #[inline(always)]
    fn to_bits(self) -> u64 {
        self.0.to_bits()
    }

    #[inline(always)]
    fn from_bits(bits: u64) -> Self {
        Self(f64::from_bits(bits))
    }

    #[inline(always)]
    fn from_small_int(k: u64) -> Self {
        Self((k as i64) as f64)
    }

    #[inline(always)]
    fn bits_add(a: u64, b: u64) -> u64 {
        a.wrapping_add(b)
    }

    #[inline(always)]
    fn bits_sub(a: u64, b: u64) -> u64 {
        a.wrapping_sub(b)
    }

    #[inline(always)]
    fn bits_and(a: u64, b: u64) -> u64 {
        a & b
    }

    #[inline(always)]
    fn bits_shr_u1(a: u64) -> u64 {
        a >> 1
    }

    #[inline(always)]
    fn bits_shl_mant(a: u64) -> u64 {
        a << 52
    }

    #[inline(always)]
    fn bits_shr_u_mant(a: u64) -> u64 {
        a >> 52
    }

    #[inline(always)]
    fn cmp_eq(self, rhs: Self) -> bool {
        self.0 == rhs.0
    }

    #[inline(always)]
    fn cmp_lt(self, rhs: Self) -> bool {
        self.0 < rhs.0
    }

    #[inline(always)]
    fn cmp_gt(self, rhs: Self) -> bool {
        self.0 > rhs.0
    }

    #[inline(always)]
    fn is_nan(self) -> bool {
        self.0.is_nan()
    }

    #[inline(always)]
    fn mask_or(a: bool, b: bool) -> bool {
        a || b
    }

    #[inline(always)]
    fn select(mask: bool, if_true: Self, if_false: Self) -> Self {
        if mask { if_true } else { if_false }
    }

    #[inline(always)]
    fn select_bits(mask: bool, if_true: u64, if_false: u64) -> u64 {
        if mask { if_true } else { if_false }
    }
}

impl SimdFloat for ScalarF32 {
    type Scalar = f32;
    type ScalarBits = u32;
    type Bits = u32;
    type Mask = bool;
    const LANES: usize = 1;

    #[inline(always)]
    fn splat(v: f32) -> Self {
        Self(v)
    }

    #[inline(always)]
    fn splat_bits(v: u32) -> u32 {
        v
    }

    #[inline(always)]
    fn add(self, rhs: Self) -> Self {
        Self(self.0 + rhs.0)
    }

    #[inline(always)]
    fn sub(self, rhs: Self) -> Self {
        Self(self.0 - rhs.0)
    }

    #[inline(always)]
    fn mul(self, rhs: Self) -> Self {
        Self(self.0 * rhs.0)
    }

    #[inline(always)]
    fn div(self, rhs: Self) -> Self {
        Self(self.0 / rhs.0)
    }

    #[inline(always)]
    fn sqrt(self) -> Self {
        Self(self.0.sqrt())
    }

    #[inline(always)]
    fn neg(self) -> Self {
        Self(-self.0)
    }

    #[inline(always)]
    fn abs(self) -> Self {
        Self(self.0.abs())
    }

    #[inline(always)]
    fn fmadd(self, b: Self, c: Self) -> Self {
        Self(self.0.mul_add(b.0, c.0))
    }

    #[inline(always)]
    fn fnmadd(self, b: Self, c: Self) -> Self {
        Self((-self.0).mul_add(b.0, c.0))
    }

    #[inline(always)]
    fn to_bits(self) -> u32 {
        self.0.to_bits()
    }

    #[inline(always)]
    fn from_bits(bits: u32) -> Self {
        Self(f32::from_bits(bits))
    }

    #[inline(always)]
    fn from_small_int(k: u32) -> Self {
        Self((k as i32) as f32)
    }

    #[inline(always)]
    fn bits_add(a: u32, b: u32) -> u32 {
        a.wrapping_add(b)
    }

    #[inline(always)]
    fn bits_sub(a: u32, b: u32) -> u32 {
        a.wrapping_sub(b)
    }

    #[inline(always)]
    fn bits_and(a: u32, b: u32) -> u32 {
        a & b
    }

    #[inline(always)]
    fn bits_shr_u1(a: u32) -> u32 {
        a >> 1
    }

    #[inline(always)]
    fn bits_shl_mant(a: u32) -> u32 {
        a << 23
    }

    #[inline(always)]
    fn bits_shr_u_mant(a: u32) -> u32 {
        a >> 23
    }

    #[inline(always)]
    fn cmp_eq(self, rhs: Self) -> bool {
        self.0 == rhs.0
    }

    #[inline(always)]
    fn cmp_lt(self, rhs: Self) -> bool {
        self.0 < rhs.0
    }

    #[inline(always)]
    fn cmp_gt(self, rhs: Self) -> bool {
        self.0 > rhs.0
    }

    #[inline(always)]
    fn is_nan(self) -> bool {
        self.0.is_nan()
    }

    #[inline(always)]
    fn mask_or(a: bool, b: bool) -> bool {
        a || b
    }

    #[inline(always)]
    fn select(mask: bool, if_true: Self, if_false: Self) -> Self {
        if mask { if_true } else { if_false }
    }

    #[inline(always)]
    fn select_bits(mask: bool, if_true: u32, if_false: u32) -> u32 {
        if mask { if_true } else { if_false }
    }
}

/// Evaluate `op` elementwise from `src` into `dst` using the pure-safe `ScalarF64` backend.
#[inline]
pub(crate) fn map_f64_into<Op: UnaryF64Op>(src: &[f64], dst: &mut [f64], op: Op) {
    if src.len() < ScalarF64::LANES {
        return;
    }
    for (&x, y) in src.iter().zip(dst) {
        *y = op.eval(ScalarF64(x)).0;
    }
}

/// Evaluate `op` elementwise in place on `buf` using the pure-safe `ScalarF64` backend.
#[inline]
pub(crate) fn map_f64_in_place<Op: UnaryF64Op>(buf: &mut [f64], op: Op) {
    if buf.len() < ScalarF64::LANES {
        return;
    }
    for x in buf {
        *x = op.eval(ScalarF64(*x)).0;
    }
}

/// Evaluate `op` elementwise from `src` into `dst` using the pure-safe `ScalarF32` backend.
#[inline]
pub(crate) fn map_f32_into<Op: UnaryF32Op>(src: &[f32], dst: &mut [f32], op: Op) {
    if src.len() < ScalarF32::LANES {
        return;
    }
    for (&x, y) in src.iter().zip(dst) {
        *y = op.eval(ScalarF32(x)).0;
    }
}

/// Evaluate `op` elementwise in place on `buf` using the pure-safe `ScalarF32` backend.
#[inline]
pub(crate) fn map_f32_in_place<Op: UnaryF32Op>(buf: &mut [f32], op: Op) {
    if buf.len() < ScalarF32::LANES {
        return;
    }
    for x in buf {
        *x = op.eval(ScalarF32(*x)).0;
    }
}
