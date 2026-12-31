//! 100% pure-safe scalar `SimdFloat` reference backend with zero-OS-`libm` IEEE-754 RNE FMA.
//!
//! Serves three roles simultaneously:
//! 1. Pure-safe fallback when compiled with `--no-default-features` or on non-SIMD targets,
//!    using exact single-rounding pure-Rust software FMA (`soft_fma_f64` / `soft_fma_f32`) when
//!    hardware FMA is not statically enabled (emitting `0` OS-`libm` `fma`/`fmaf` calls).
//! 2. Shared `impl_scalar_f{64,32}_simd!` macro backing `x86_avx2::X86ScalarF{64,32}` hardware-FMA
//!    scalar tails (`0` past-the-end reads/writes, `0`-ULP lane identity).
//! 3. `0`-ULP bitwise differential oracle against all SIMD backends.

use super::{
    BinaryF32Op, BinaryF64Op, SimdFloat, UnaryDualF32Op, UnaryDualF64Op, UnaryF32Op, UnaryF64Op,
};

/// Unpack a non-zero finite `f64` bit pattern into normalized `(sign, unbiased_lsb_exp, mant)`
/// with `mant in [2^52, 2^53)`.
#[cfg(any(
    test,
    not(any(
        target_feature = "fma",
        all(target_arch = "aarch64", target_feature = "neon")
    ))
))]
#[inline(always)]
fn unpack_nonzero_f64(u: u64) -> (u64, i32, u64) {
    let (sign, er, fr) = (
        u >> 63,
        ((u >> 52) & 0x7ff) as i32,
        u & 0x000f_ffff_ffff_ffff,
    );
    if er == 0 {
        let lz = fr.leading_zeros() as i32 - 11;
        (sign, 1 - 1023 - 52 - lz, fr << (lz as u32))
    } else {
        (sign, er - 1023 - 52, (1_u64 << 52) | fr)
    }
}

/// Pure-Rust IEEE-754-2019 single-rounding RNE `f64` fused multiply-add (`0` OS-`libm` calls).
///
/// Marked `#[inline(never)]` so cold scalar fallback drivers share a single compact helper body.
#[cfg(any(
    test,
    not(any(
        target_feature = "fma",
        all(target_arch = "aarch64", target_feature = "neon")
    ))
))]
#[inline(never)]
fn soft_fma_f64(a: f64, b: f64, c: f64) -> f64 {
    if a.is_nan() || b.is_nan() || c.is_nan() || !a.is_finite() || !b.is_finite() {
        return (a * b) + c;
    }
    if !c.is_finite() {
        return c;
    }
    if a == 0.0 || b == 0.0 {
        return (a * b) + c;
    }
    if c == 0.0 {
        return a * b;
    }

    let (sa, ea, ma) = unpack_nonzero_f64(a.to_bits());
    let (sb, eb, mb) = unpack_nonzero_f64(b.to_bits());
    let (sc, ec, mc) = unpack_nonzero_f64(c.to_bits());

    let ps = sa ^ sb;
    let mut pe = ea + eb;
    let mut pm = u128::from(ma) * u128::from(mb);
    if (pm >> 105) == 0 {
        pm <<= 1;
        pe -= 1;
    }
    // Preserve two exact guard/round bits below bit 2 so differences with `diff <= 2` are exact.
    let (pm, pe) = (pm << 2, pe - 2);
    let (cm, ce) = (u128::from(mc) << 55, ec - 55);

    let (s1, e1, m1, s2, e2, m2) = if pe > ce || (pe == ce && pm >= cm) {
        (ps, pe, pm, sc, ce, cm)
    } else {
        (sc, ce, cm, ps, pe, pm)
    };

    let diff = (e1 - e2) as u32;
    let m2s = if diff == 0 {
        m2
    } else if diff < 128 {
        (m2 >> diff) | u128::from((m2 & ((1_u128 << diff) - 1)) != 0)
    } else {
        1_u128
    };

    let m = if s1 == s2 {
        m1 + m2s
    } else if m1 == m2s {
        return 0.0;
    } else {
        m1 - m2s
    };

    let msb = 127 - (m.leading_zeros() as i32);
    let mut unbiased = e1 + msb;
    if unbiased > 1023 {
        return f64::from_bits((s1 << 63) | (0x7ff_u64 << 52));
    }
    if unbiased < -1022 {
        let shift = -1074 - e1;
        let q = if shift <= 0 {
            (m << ((-shift) as u32)) as u64
        } else if shift >= 128 {
            return f64::from_bits(s1 << 63);
        } else {
            let sh = shift as u32;
            let mut q = (m >> sh) as u64;
            let rem = m & ((1_u128 << sh) - 1);
            let half = 1_u128 << (sh - 1);
            q += u64::from(rem > half || (rem == half && (q & 1) != 0));
            q
        };
        return f64::from_bits((s1 << 63) | q);
    }

    let shift = msb - 52;
    let mut q = if shift <= 0 {
        (m << ((-shift) as u32)) as u64
    } else {
        let sh = shift as u32;
        let mut q = (m >> sh) as u64;
        let rem = m & ((1_u128 << sh) - 1);
        let half = 1_u128 << (sh - 1);
        q += u64::from(rem > half || (rem == half && (q & 1) != 0));
        if q == (1_u64 << 53) {
            q >>= 1;
            unbiased += 1;
            if unbiased > 1023 {
                return f64::from_bits((s1 << 63) | (0x7ff_u64 << 52));
            }
        }
        q
    };
    q &= 0x000f_ffff_ffff_ffff;
    f64::from_bits((s1 << 63) | (((unbiased + 1023) as u64) << 52) | q)
}

/// Pure-Rust IEEE-754-2019 single-rounding RNE `f32` fused multiply-add (`0` OS-`libm` calls).
///
/// Uses exact `f64` product + Knuth `TwoSum` + Boldo–Melquiond round-to-odd.
#[cfg(any(
    test,
    not(any(
        target_feature = "fma",
        all(target_arch = "aarch64", target_feature = "neon")
    ))
))]
#[inline]
fn soft_fma_f32(a: f32, b: f32, c: f32) -> f32 {
    if a.is_nan() || b.is_nan() || c.is_nan() || !a.is_finite() || !b.is_finite() {
        return (a * b) + c;
    }
    if !c.is_finite() {
        return c;
    }
    let p = f64::from(a) * f64::from(b);
    let c64 = f64::from(c);
    let mut s = p + c64;
    let v = s - p;
    let err = (p - (s - v)) + (c64 - v);
    let mut sb = s.to_bits();
    if err != 0.0 && (sb & 1) == 0 {
        sb = if (err > 0.0) == (s > 0.0) {
            sb + 1
        } else {
            sb - 1
        };
        s = f64::from_bits(sb);
    }
    s as f32
}

#[inline(always)]
fn scalar_fma_f64(a: f64, b: f64, c: f64) -> f64 {
    #[cfg(any(
        target_feature = "fma",
        all(target_arch = "aarch64", target_feature = "neon")
    ))]
    {
        a.mul_add(b, c)
    }
    #[cfg(not(any(
        target_feature = "fma",
        all(target_arch = "aarch64", target_feature = "neon")
    )))]
    {
        soft_fma_f64(a, b, c)
    }
}

#[inline(always)]
fn scalar_fma_f32(a: f32, b: f32, c: f32) -> f32 {
    #[cfg(any(
        target_feature = "fma",
        all(target_arch = "aarch64", target_feature = "neon")
    ))]
    {
        a.mul_add(b, c)
    }
    #[cfg(not(any(
        target_feature = "fma",
        all(target_arch = "aarch64", target_feature = "neon")
    )))]
    {
        soft_fma_f32(a, b, c)
    }
}

/// Pure-safe 1-lane `f64` vector wrapper.
#[derive(Clone, Copy)]
#[repr(transparent)]
pub(crate) struct ScalarF64(pub(crate) f64);

/// Pure-safe 1-lane `f32` vector wrapper.
#[derive(Clone, Copy)]
#[repr(transparent)]
pub(crate) struct ScalarF32(pub(crate) f32);

macro_rules! impl_scalar_f64_simd {
    ($ty:ident, |$a:ident, $b:ident, $c:ident| $fma_expr:expr) => {
        impl $crate::simd::SimdFloat for $ty {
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
                let ($a, $b, $c) = (self.0, b.0, c.0);
                Self($fma_expr)
            }

            #[inline(always)]
            fn fnmadd(self, b: Self, c: Self) -> Self {
                let ($a, $b, $c) = (-self.0, b.0, c.0);
                Self($fma_expr)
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
            fn patch_special(
                mask: bool,
                fast_out: Self,
                x: Self,
                y: Self,
                f: fn(f64, f64) -> f64,
            ) -> Self {
                if mask { Self(f(x.0, y.0)) } else { fast_out }
            }

            #[inline(always)]
            fn lookup_exp_16(table: &$crate::simd::Exp16Table<f64>, idx: u64) -> (Self, Self) {
                let [hi, lo] = table.aos[(idx as usize) & 15];
                (Self(hi), Self(lo))
            }

            #[inline(always)]
            fn lookup_ln(table: &$crate::simd::Ln16Table, idx: u64) -> (Self, Self, Self) {
                let [inv_c, ln_hi, ln_lo, _] = table.aos[(idx as usize) & 15];
                (Self(inv_c), Self(ln_hi), Self(ln_lo))
            }
        }
    };
}

macro_rules! impl_scalar_f32_simd {
    ($ty:ident, |$a:ident, $b:ident, $c:ident| $fma_expr:expr) => {
        impl $crate::simd::SimdFloat for $ty {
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
                let ($a, $b, $c) = (self.0, b.0, c.0);
                Self($fma_expr)
            }

            #[inline(always)]
            fn fnmadd(self, b: Self, c: Self) -> Self {
                let ($a, $b, $c) = (-self.0, b.0, c.0);
                Self($fma_expr)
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
            fn patch_special(
                mask: bool,
                fast_out: Self,
                x: Self,
                y: Self,
                f: fn(f32, f32) -> f32,
            ) -> Self {
                if mask { Self(f(x.0, y.0)) } else { fast_out }
            }

            #[inline(always)]
            fn lookup_exp_16(table: &$crate::simd::Exp16Table<f32>, idx: u32) -> (Self, Self) {
                let [hi, lo] = table.aos[(idx as usize) & 15];
                (Self(hi), Self(lo))
            }

            #[inline(always)]
            fn lookup_ln(table: &$crate::simd::Ln64Table, idx: u32) -> (Self, Self, Self) {
                let [inv_c, ln_hi, ln_lo, _] = table.aos[(idx as usize) & 63];
                (Self(inv_c), Self(ln_hi), Self(ln_lo))
            }
        }
    };
}

#[cfg(all(feature = "simd", target_arch = "x86_64"))]
pub(super) use impl_scalar_f32_simd;
#[cfg(all(feature = "simd", target_arch = "x86_64"))]
pub(super) use impl_scalar_f64_simd;

impl_scalar_f64_simd!(ScalarF64, |a, b, c| scalar_fma_f64(a, b, c));
impl_scalar_f32_simd!(ScalarF32, |a, b, c| scalar_fma_f32(a, b, c));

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

#[cfg(test)]
mod tests {
    use super::{soft_fma_f32, soft_fma_f64};

    fn assert_f64_exact(a: f64, b: f64, c: f64) {
        let got = soft_fma_f64(a, b, c);
        let expected = a.mul_add(b, c);
        if expected.is_nan() {
            assert!(
                got.is_nan(),
                "soft_fma_f64({a:e}, {b:e}, {c:e}): expected NaN, got {got:?}"
            );
            #[cfg(not(miri))]
            assert_ne!(
                got.to_bits() & (1_u64 << 51),
                0,
                "soft_fma_f64({a:e}, {b:e}, {c:e}) must return quiet NaN"
            );
        } else {
            assert_eq!(
                got.to_bits(),
                expected.to_bits(),
                "soft_fma_f64(0x{:016x}, 0x{:016x}, 0x{:016x}): got 0x{:016x} ({got:?}) != expected 0x{:016x} ({expected:?})",
                a.to_bits(),
                b.to_bits(),
                c.to_bits(),
                got.to_bits(),
                expected.to_bits()
            );
        }
    }

    fn assert_f32_exact(a: f32, b: f32, c: f32) {
        let got = soft_fma_f32(a, b, c);
        let expected = a.mul_add(b, c);
        if expected.is_nan() {
            assert!(
                got.is_nan(),
                "soft_fma_f32({a:e}, {b:e}, {c:e}): expected NaN, got {got:?}"
            );
            #[cfg(not(miri))]
            assert_ne!(
                got.to_bits() & (1_u32 << 22),
                0,
                "soft_fma_f32({a:e}, {b:e}, {c:e}) must return quiet NaN"
            );
        } else {
            assert_eq!(
                got.to_bits(),
                expected.to_bits(),
                "soft_fma_f32(0x{:08x}, 0x{:08x}, 0x{:08x}): got 0x{:08x} ({got:?}) != expected 0x{:08x} ({expected:?})",
                a.to_bits(),
                b.to_bits(),
                c.to_bits(),
                got.to_bits(),
                expected.to_bits()
            );
        }
    }

    fn next_u64(state: &mut u64) -> u64 {
        let mut x = *state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        *state = x;
        x
    }

    #[test]
    fn soft_fma_f64_edge_cases_and_ties() {
        let specials: [f64; 18] = [
            0.0,
            -0.0,
            f64::from_bits(1),
            -f64::from_bits(1),
            f64::from_bits(0x000f_ffff_ffff_ffff),
            f64::MIN_POSITIVE,
            -f64::MIN_POSITIVE,
            1.0,
            -1.0,
            1.0 + f64::EPSILON,
            1.0 - f64::EPSILON * 0.5,
            1e155,
            -1e155,
            f64::MAX,
            -f64::MAX,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::from_bits(0x7ff0_0000_0000_0001), // sNaN
        ];
        // Focused cross-product of special IEEE-754 values (full on native, bounded on Miri).
        let stride = if cfg!(miri) { 3 } else { 1 };
        for &a in specials.iter().step_by(stride) {
            for &b in specials.iter().step_by(stride) {
                for &c in specials.iter().step_by(stride) {
                    assert_f64_exact(a, b, c);
                }
            }
        }
        // Explicit qNaN + sNaN + finite*finite + Inf (product overflow must NOT poison Inf).
        assert_f64_exact(f64::MAX, -f64::MAX, f64::INFINITY);
        assert_f64_exact(f64::MAX, f64::MAX, f64::NEG_INFINITY);
        assert_f64_exact(f64::from_bits(0x7ff8_0000_0000_0042), 1.0, 2.0);
        assert_f64_exact(1.0, f64::from_bits(0x7ff0_0000_0000_0001), 2.0);
        assert_f64_exact(1.0, 2.0, f64::from_bits(0x7ff0_0000_0000_0001));

        // Exact cancellations, EFT two-prod residuals, halfway ties, subnormal-to-normal carry.
        let tricky: [(f64, f64, f64); 12] = [
            (
                1.0 + f64::EPSILON,
                1.0 + f64::EPSILON,
                -(1.0 + 2.0 * f64::EPSILON),
            ),
            (1.0 + f64::EPSILON, 1.0 - f64::EPSILON, -1.0),
            (
                f64::from_bits(0x000f_ffff_ffff_ffff),
                1.0,
                f64::from_bits(1),
            ),
            (
                f64::from_bits(0x000f_ffff_ffff_ffff),
                1.0,
                f64::from_bits(0x0000_0000_0000_0001),
            ),
            (1e-200, -1e-200, 0.0),
            (1e-200, -1e-200, -0.0),
            (f64::MAX, 2.0, -f64::MAX),
            (
                f64::from_bits(0x7fef_ffff_ffff_ffff),
                1.0,
                f64::from_bits(0x7ca0_0000_0000_0000),
            ),
            (1.0, f64::from_bits(0x3ca0_0000_0000_0000), 1.0), // exact tie at 1.0 + 0.5 ULP (even)
            (
                1.0 + f64::EPSILON,
                1.0,
                f64::from_bits(0x3ca0_0000_0000_0000),
            ), // exact tie (odd -> up)
            (
                f64::from_bits(0x3ff0_0000_0000_0001),
                f64::from_bits(0x3ff0_0000_0000_0001),
                -1.0,
            ),
            (
                f64::from_bits(0x0010_0000_0000_0000),
                0.5,
                f64::from_bits(1),
            ),
        ];
        for (a, b, c) in tricky {
            assert_f64_exact(a, b, c);
        }

        let trials = if cfg!(miri) { 64 } else { 8_192 };
        let mut rng = 0x0005_7f64_a1b2_c3d4_u64;
        for _ in 0..trials {
            let a = f64::from_bits(next_u64(&mut rng));
            let b = f64::from_bits(next_u64(&mut rng));
            let c = f64::from_bits(next_u64(&mut rng));
            assert_f64_exact(a, b, c);
        }
    }

    #[test]
    fn soft_fma_f32_edge_cases_and_ties() {
        let specials: [f32; 18] = [
            0.0,
            -0.0,
            f32::from_bits(1),
            -f32::from_bits(1),
            f32::from_bits(0x007f_ffff),
            f32::MIN_POSITIVE,
            -f32::MIN_POSITIVE,
            1.0,
            -1.0,
            1.0 + f32::EPSILON,
            1.0 - f32::EPSILON * 0.5,
            1e20,
            -1e20,
            f32::MAX,
            -f32::MAX,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::from_bits(0x7f80_0001), // sNaN
        ];
        let stride = if cfg!(miri) { 3 } else { 1 };
        for &a in specials.iter().step_by(stride) {
            for &b in specials.iter().step_by(stride) {
                for &c in specials.iter().step_by(stride) {
                    assert_f32_exact(a, b, c);
                }
            }
        }
        assert_f32_exact(f32::MAX, -f32::MAX, f32::INFINITY);
        assert_f32_exact(f32::MAX, f32::MAX, f32::NEG_INFINITY);
        assert_f32_exact(f32::from_bits(0x7fc0_0042), 1.0, 2.0);
        assert_f32_exact(1.0, f32::from_bits(0x7f80_0001), 2.0);
        assert_f32_exact(1.0, 2.0, f32::from_bits(0x7f80_0001));

        // Double-rounding traps (Boldo-Melquiond round-to-odd certification).
        let tricky: [(f32, f32, f32); 10] = [
            (
                1.0 + f32::EPSILON,
                1.0 + f32::EPSILON,
                -(1.0 + 2.0 * f32::EPSILON),
            ),
            (
                f32::from_bits(0x3f80_0001),
                f32::from_bits(0x3f80_0001),
                f32::from_bits(0x3300_0000),
            ),
            (f32::from_bits(0x007f_ffff), 1.0, f32::from_bits(1)),
            (f32::from_bits(0x0080_0000), 0.5, f32::from_bits(1)),
            (1e-25, -1e-25, 0.0),
            (1e-25, -1e-25, -0.0),
            (f32::MAX, 2.0, -f32::MAX),
            (1.0, f32::from_bits(0x3380_0000), 1.0),
            (1.0 + f32::EPSILON, 1.0, f32::from_bits(0x3380_0000)),
            (
                f32::from_bits(0x4b00_0001),
                f32::from_bits(0x3f80_0001),
                -f32::from_bits(0x4b00_0001),
            ),
        ];
        for (a, b, c) in tricky {
            assert_f32_exact(a, b, c);
        }

        let trials = if cfg!(miri) { 64 } else { 8_192 };
        let mut rng = 0x0005_7f32_dead_beef_u64;
        for _ in 0..trials {
            let r0 = next_u64(&mut rng);
            let r1 = next_u64(&mut rng);
            let a = f32::from_bits(r0 as u32);
            let b = f32::from_bits((r0 >> 32) as u32);
            let c = f32::from_bits(r1 as u32);
            assert_f32_exact(a, b, c);
        }
    }
}
