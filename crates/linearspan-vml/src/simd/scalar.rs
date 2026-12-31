//! 100% pure-safe scalar `SimdFloat` reference backend (`f64::mul_add` / `f32::mul_add`).
//!
//! Serves three roles simultaneously:
//! 1. Pure-safe fallback when compiled with `--no-default-features` or on non-SIMD targets.
//! 2. Inlined hardware-FMA tail evaluator inside `x86_avx2`, `x86_avx512`, and `aarch64_neon`
//!    `#[target_feature]` drivers (`0` past-the-end reads/writes, `0`-ULP lane identity).
//! 3. `0`-ULP bitwise differential oracle against all SIMD backends.

use super::{
    BinaryF32Op, BinaryF64Op, Exp16Table, Ln16Table, Ln64Table, SimdFloat, UnaryDualF32Op,
    UnaryDualF64Op, UnaryF32Op, UnaryF64Op,
};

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
    const HAS_32_REGS: bool = false;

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
    fn bits_xor(a: u64, b: u64) -> u64 {
        a ^ b
    }

    #[inline(always)]
    fn bits_shr_u1(a: u64) -> u64 {
        a >> 1
    }

    #[inline(always)]
    fn bits_shr_u4(a: u64) -> u64 {
        a >> 4
    }

    #[inline(always)]
    fn bits_shr_u_ln_idx(a: u64) -> u64 {
        a >> 48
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

    #[inline(always)]
    fn any_mask(mask: bool) -> bool {
        mask
    }

    #[inline(always)]
    fn patch_special(mask: bool, fast_out: Self, x: Self, y: Self, f: fn(f64, f64) -> f64) -> Self {
        if mask { Self(f(x.0, y.0)) } else { fast_out }
    }

    #[inline(always)]
    fn lookup_exp_16(table: &Exp16Table<f64>, idx: u64) -> (Self, Self) {
        let [hi, lo] = table.aos[(idx as usize) & 15];
        (Self(hi), Self(lo))
    }

    #[inline(always)]
    fn lookup_ln(table: &Ln16Table, idx: u64) -> (Self, Self, Self) {
        let [inv_c, ln_hi, ln_lo, _] = table.aos[(idx as usize) & 15];
        (Self(inv_c), Self(ln_hi), Self(ln_lo))
    }
}

impl SimdFloat for ScalarF32 {
    type Scalar = f32;
    type ScalarBits = u32;
    type Bits = u32;
    type Mask = bool;
    const LANES: usize = 1;
    const HAS_32_REGS: bool = false;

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
    fn bits_xor(a: u32, b: u32) -> u32 {
        a ^ b
    }

    #[inline(always)]
    fn bits_shr_u1(a: u32) -> u32 {
        a >> 1
    }

    #[inline(always)]
    fn bits_shr_u4(a: u32) -> u32 {
        a >> 4
    }

    #[inline(always)]
    fn bits_shr_u_ln_idx(a: u32) -> u32 {
        a >> 17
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

    #[inline(always)]
    fn any_mask(mask: bool) -> bool {
        mask
    }

    #[inline(always)]
    fn patch_special(mask: bool, fast_out: Self, x: Self, y: Self, f: fn(f32, f32) -> f32) -> Self {
        if mask { Self(f(x.0, y.0)) } else { fast_out }
    }

    #[inline(always)]
    fn lookup_exp_16(table: &Exp16Table<f32>, idx: u32) -> (Self, Self) {
        let [hi, lo] = table.aos[(idx as usize) & 15];
        (Self(hi), Self(lo))
    }

    #[inline(always)]
    fn lookup_ln(table: &Ln64Table, idx: u32) -> (Self, Self, Self) {
        let [inv_c, ln_hi, ln_lo, _] = table.aos[(idx as usize) & 63];
        (Self(inv_c), Self(ln_hi), Self(ln_lo))
    }
}

/// Evaluate `op` elementwise from `src` into `dst` using the pure-safe `ScalarF64` backend.
#[inline]
pub(crate) fn map_f64_into<Op: UnaryF64Op>(src: &[f64], dst: &mut [f64], op: Op) {
    if src.len() < ScalarF64::LANES {
        return;
    }
    let (s_rem, d_rem) = if Op::UNROLL_4X {
        let (s4, st) = src.as_chunks::<4>();
        let (d4, dt) = dst.as_chunks_mut::<4>();
        for (sc, dc) in s4.iter().zip(d4) {
            let (r0, r1) = op.eval_pair(ScalarF64(sc[0]), ScalarF64(sc[1]));
            let (r2, r3) = op.eval_pair(ScalarF64(sc[2]), ScalarF64(sc[3]));
            dc[0] = r0.0;
            dc[1] = r1.0;
            dc[2] = r2.0;
            dc[3] = r3.0;
        }
        (st, dt)
    } else {
        (src, dst)
    };
    let (s2, s_tail) = s_rem.as_chunks::<2>();
    let (d2, d_tail) = d_rem.as_chunks_mut::<2>();
    for (sc, dc) in s2.iter().zip(d2) {
        let (r0, r1) = op.eval_pair(ScalarF64(sc[0]), ScalarF64(sc[1]));
        dc[0] = r0.0;
        dc[1] = r1.0;
    }
    if let ([x], [y]) = (s_tail, d_tail) {
        *y = op.eval(ScalarF64(*x)).0;
    }
}

/// Evaluate `op` elementwise in place on `buf` using the pure-safe `ScalarF64` backend.
#[inline]
pub(crate) fn map_f64_in_place<Op: UnaryF64Op>(buf: &mut [f64], op: Op) {
    if buf.len() < ScalarF64::LANES {
        return;
    }
    let rem = if Op::UNROLL_4X {
        let (b4, t) = buf.as_chunks_mut::<4>();
        for c in b4 {
            let (r0, r1) = op.eval_pair(ScalarF64(c[0]), ScalarF64(c[1]));
            let (r2, r3) = op.eval_pair(ScalarF64(c[2]), ScalarF64(c[3]));
            c[0] = r0.0;
            c[1] = r1.0;
            c[2] = r2.0;
            c[3] = r3.0;
        }
        t
    } else {
        buf
    };
    let (b2, tail) = rem.as_chunks_mut::<2>();
    for c in b2 {
        let (r0, r1) = op.eval_pair(ScalarF64(c[0]), ScalarF64(c[1]));
        c[0] = r0.0;
        c[1] = r1.0;
    }
    if let [x] = tail {
        *x = op.eval(ScalarF64(*x)).0;
    }
}

/// Evaluate `op` elementwise from `src` into `dst` using the pure-safe `ScalarF32` backend.
#[inline]
pub(crate) fn map_f32_into<Op: UnaryF32Op>(src: &[f32], dst: &mut [f32], op: Op) {
    if src.len() < ScalarF32::LANES {
        return;
    }
    let (s_rem, d_rem) = if Op::UNROLL_4X {
        let (s4, st) = src.as_chunks::<4>();
        let (d4, dt) = dst.as_chunks_mut::<4>();
        for (sc, dc) in s4.iter().zip(d4) {
            let (r0, r1) = op.eval_pair(ScalarF32(sc[0]), ScalarF32(sc[1]));
            let (r2, r3) = op.eval_pair(ScalarF32(sc[2]), ScalarF32(sc[3]));
            dc[0] = r0.0;
            dc[1] = r1.0;
            dc[2] = r2.0;
            dc[3] = r3.0;
        }
        (st, dt)
    } else {
        (src, dst)
    };
    let (s2, s_tail) = s_rem.as_chunks::<2>();
    let (d2, d_tail) = d_rem.as_chunks_mut::<2>();
    for (sc, dc) in s2.iter().zip(d2) {
        let (r0, r1) = op.eval_pair(ScalarF32(sc[0]), ScalarF32(sc[1]));
        dc[0] = r0.0;
        dc[1] = r1.0;
    }
    if let ([x], [y]) = (s_tail, d_tail) {
        *y = op.eval(ScalarF32(*x)).0;
    }
}

/// Evaluate `op` elementwise in place on `buf` using the pure-safe `ScalarF32` backend.
#[inline]
pub(crate) fn map_f32_in_place<Op: UnaryF32Op>(buf: &mut [f32], op: Op) {
    if buf.len() < ScalarF32::LANES {
        return;
    }
    let rem = if Op::UNROLL_4X {
        let (b4, t) = buf.as_chunks_mut::<4>();
        for c in b4 {
            let (r0, r1) = op.eval_pair(ScalarF32(c[0]), ScalarF32(c[1]));
            let (r2, r3) = op.eval_pair(ScalarF32(c[2]), ScalarF32(c[3]));
            c[0] = r0.0;
            c[1] = r1.0;
            c[2] = r2.0;
            c[3] = r3.0;
        }
        t
    } else {
        buf
    };
    let (b2, tail) = rem.as_chunks_mut::<2>();
    for c in b2 {
        let (r0, r1) = op.eval_pair(ScalarF32(c[0]), ScalarF32(c[1]));
        c[0] = r0.0;
        c[1] = r1.0;
    }
    if let [x] = tail {
        *x = op.eval(ScalarF32(*x)).0;
    }
}

/// Evaluate binary `op` elementwise from `(base, exp)` into `dst` using `ScalarF64`.
#[inline]
pub(crate) fn map_binary_f64_into<Op: BinaryF64Op>(
    base: &[f64],
    exp: &[f64],
    dst: &mut [f64],
    op: Op,
) {
    let (b2, b_tail) = base.as_chunks::<2>();
    let (e2, e_tail) = exp.as_chunks::<2>();
    let (d2, d_tail) = dst.as_chunks_mut::<2>();
    for ((bc, ec), dc) in b2.iter().zip(e2).zip(d2) {
        let (r0, r1) = op.eval_pair(
            ScalarF64(bc[0]),
            ScalarF64(ec[0]),
            ScalarF64(bc[1]),
            ScalarF64(ec[1]),
        );
        dc[0] = r0.0;
        dc[1] = r1.0;
    }
    if let ([x], [y], [z]) = (b_tail, e_tail, d_tail) {
        *z = op.eval(ScalarF64(*x), ScalarF64(*y)).0;
    }
}

/// Evaluate binary `op` elementwise in place on `base` with `exp` using `ScalarF64`.
#[inline]
pub(crate) fn map_binary_f64_in_place<Op: BinaryF64Op>(base: &mut [f64], exp: &[f64], op: Op) {
    let (b2, b_tail) = base.as_chunks_mut::<2>();
    let (e2, e_tail) = exp.as_chunks::<2>();
    for (bc, ec) in b2.iter_mut().zip(e2) {
        let (r0, r1) = op.eval_pair(
            ScalarF64(bc[0]),
            ScalarF64(ec[0]),
            ScalarF64(bc[1]),
            ScalarF64(ec[1]),
        );
        bc[0] = r0.0;
        bc[1] = r1.0;
    }
    if let ([x], [y]) = (b_tail, e_tail) {
        *x = op.eval(ScalarF64(*x), ScalarF64(*y)).0;
    }
}

/// Evaluate binary `op` elementwise from `(base, exp)` into `dst` using `ScalarF32`.
#[inline]
pub(crate) fn map_binary_f32_into<Op: BinaryF32Op>(
    base: &[f32],
    exp: &[f32],
    dst: &mut [f32],
    op: Op,
) {
    let (b2, b_tail) = base.as_chunks::<2>();
    let (e2, e_tail) = exp.as_chunks::<2>();
    let (d2, d_tail) = dst.as_chunks_mut::<2>();
    for ((bc, ec), dc) in b2.iter().zip(e2).zip(d2) {
        let (r0, r1) = op.eval_pair(
            ScalarF32(bc[0]),
            ScalarF32(ec[0]),
            ScalarF32(bc[1]),
            ScalarF32(ec[1]),
        );
        dc[0] = r0.0;
        dc[1] = r1.0;
    }
    if let ([x], [y], [z]) = (b_tail, e_tail, d_tail) {
        *z = op.eval(ScalarF32(*x), ScalarF32(*y)).0;
    }
}

/// Evaluate binary `op` elementwise in place on `base` with `exp` using `ScalarF32`.
#[inline]
pub(crate) fn map_binary_f32_in_place<Op: BinaryF32Op>(base: &mut [f32], exp: &[f32], op: Op) {
    let (b2, b_tail) = base.as_chunks_mut::<2>();
    let (e2, e_tail) = exp.as_chunks::<2>();
    for (bc, ec) in b2.iter_mut().zip(e2) {
        let (r0, r1) = op.eval_pair(
            ScalarF32(bc[0]),
            ScalarF32(ec[0]),
            ScalarF32(bc[1]),
            ScalarF32(ec[1]),
        );
        bc[0] = r0.0;
        bc[1] = r1.0;
    }
    if let ([x], [y]) = (b_tail, e_tail) {
        *x = op.eval(ScalarF32(*x), ScalarF32(*y)).0;
    }
}

/// Evaluate dual-output `op` elementwise from `src` into `(dst0, dst1)` using `ScalarF64`.
#[inline]
pub(crate) fn map_dual_f64_into<Op: UnaryDualF64Op>(
    src: &[f64],
    dst0: &mut [f64],
    dst1: &mut [f64],
    op: Op,
) {
    let (s2, s_tail) = src.as_chunks::<2>();
    let (a2, a_tail) = dst0.as_chunks_mut::<2>();
    let (b2, b_tail) = dst1.as_chunks_mut::<2>();
    for ((sc, ac), bc) in s2.iter().zip(a2).zip(b2) {
        let ((r0a, r0b), (r1a, r1b)) = op.eval_pair(ScalarF64(sc[0]), ScalarF64(sc[1]));
        ac[0] = r0a.0;
        bc[0] = r0b.0;
        ac[1] = r1a.0;
        bc[1] = r1b.0;
    }
    if let ([x], [ya], [yb]) = (s_tail, a_tail, b_tail) {
        let (ra, rb) = op.eval(ScalarF64(*x));
        *ya = ra.0;
        *yb = rb.0;
    }
}

/// Evaluate dual-output `op` elementwise from `src` into `(dst0, dst1)` using `ScalarF32`.
#[inline]
pub(crate) fn map_dual_f32_into<Op: UnaryDualF32Op>(
    src: &[f32],
    dst0: &mut [f32],
    dst1: &mut [f32],
    op: Op,
) {
    let (s2, s_tail) = src.as_chunks::<2>();
    let (a2, a_tail) = dst0.as_chunks_mut::<2>();
    let (b2, b_tail) = dst1.as_chunks_mut::<2>();
    for ((sc, ac), bc) in s2.iter().zip(a2).zip(b2) {
        let ((r0a, r0b), (r1a, r1b)) = op.eval_pair(ScalarF32(sc[0]), ScalarF32(sc[1]));
        ac[0] = r0a.0;
        bc[0] = r0b.0;
        ac[1] = r1a.0;
        bc[1] = r1b.0;
    }
    if let ([x], [ya], [yb]) = (s_tail, a_tail, b_tail) {
        let (ra, rb) = op.eval(ScalarF32(*x));
        *ya = ra.0;
        *yb = rb.0;
    }
}
