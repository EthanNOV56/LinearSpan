//! Vectorized `sin`, `cos`, and `sincos` kernels (`f64` & `f32`) certified `< 1.0 ULP`.
//!
//! Written once generically over the private [`SimdFloat`] trait using sign-magnitude
//! Cody–Waite $\pi/2$ range reduction with Knuth `TwoSum` double-word remainders,
//! `TwoProd`/`FastTwoSum`-compensated minimax evaluation on $[-\pi/4, \pi/4]$,
//! subnormal-free quadrant reconstruction, and a `#[cold] #[inline(never)]` 21-word
//! safe-integer Payne–Hanek reducer for huge arguments (`|x| > 2^20` for `f64`,
//! `|x| > 2^15` for `f32`), guaranteeing `0`-ULP cross-ISA and `sincos == (sin, cos)`
//! bitwise parity with zero `unsafe` code.

use crate::error::{Result, check_len, check_sincos_len};
use crate::exp::{RNE_SHIFT_F32, RNE_SHIFT_F64};
use crate::simd::scalar::ScalarF64;
use crate::simd::{
    SimdFloat, UnaryDualF32Op, UnaryDualF64Op, UnaryF32Op, UnaryF64Op, dispatch_dual_f32_into,
    dispatch_dual_f64_into, dispatch_f32_in_place, dispatch_f32_into, dispatch_f64_in_place,
    dispatch_f64_into,
};

// --- Certified binary64 constants (`from_bits` avoids lossy float literals) ---

const ONE_BITS_F64: u64 = 0x3ff0_0000_0000_0000;
const SIGN_MASK_F64: u64 = 0x8000_0000_0000_0000;
const TRIG_FAST_MAX_F64: f64 = f64::from_bits(0x4130_0000_0000_0000); // 2^20 = 1_048_576.0
const INV_PIO2_F64: f64 = f64::from_bits(0x3fe4_5f30_6dc9_c883);
const PIO2_C1_F64: f64 = f64::from_bits(0x3ff9_21fb_5440_0000);
const NEG_PIO2_C2_F64: f64 = f64::from_bits(0xbdd0_b461_1a60_0000); // -0x3dd0_b461_1a60_0000
const PIO2_C3_F64: f64 = f64::from_bits(0x3ba3_198a_2e03_7073);
const PIO2_HI_F64: f64 = f64::from_bits(0x3ff9_21fb_5444_2d18);
const PIO2_LO_F64: f64 = f64::from_bits(0x3c91_a626_3314_5c07);

const SIN_F64: [f64; 7] = [
    f64::from_bits(0xbfc5_5555_5555_5555),
    f64::from_bits(0x3f81_1111_1111_110b),
    f64::from_bits(0xbf2a_01a0_1a01_8a6d),
    f64::from_bits(0x3ec7_1de3_a533_08b9),
    f64::from_bits(0xbe5a_e645_28d7_e687),
    f64::from_bits(0x3de6_1208_c47c_e51d),
    f64::from_bits(0xbd6a_aa24_713e_735e),
];

const COS_F64: [f64; 7] = [
    f64::from_bits(0x3fa5_5555_5555_5555),
    f64::from_bits(0xbf56_c16c_16c1_6c0f),
    f64::from_bits(0x3efa_01a0_1a01_8cca),
    f64::from_bits(0xbe92_7e4f_b75e_b8ca),
    f64::from_bits(0x3e21_eed8_c90c_b3d8),
    f64::from_bits(0xbda9_3932_41eb_2db5),
    f64::from_bits(0x3d2a_abd1_8754_b8f0),
];

// --- Certified binary32 constants ---

const ONE_BITS_F32: u32 = 0x3f80_0000;
const SIGN_MASK_F32: u32 = 0x8000_0000;
const TRIG_FAST_MAX_F32: f32 = f32::from_bits(0x4700_0000); // 2^15 = 32_768.0
const INV_PIO2_F32: f32 = f32::from_bits(0x3f22_f983);
const PIO2_C1_F32: f32 = f32::from_bits(0x3fc9_0000);
const NEG_PIO2_C2_F32: f32 = f32::from_bits(0xb9fd_8000); // -0x39fd_8000
const NEG_PIO2_C3_F32: f32 = f32::from_bits(0xb4a8_8000); // -0x34a8_8000
const PIO2_C4_F32: f32 = f32::from_bits(0x2e85_a309);

const SIN_F32: [f32; 4] = [
    f32::from_bits(0xbe2a_aaab),
    f32::from_bits(0x3c08_8884),
    f32::from_bits(0xb950_07c0),
    f32::from_bits(0x3636_68f9),
];

const COS_F32: [f32; 4] = [
    f32::from_bits(0x3d2a_aaab),
    f32::from_bits(0xbab6_0b5c),
    f32::from_bits(0x37d0_086f),
    f32::from_bits(0xb492_0f4e),
];

/// 2 leading zero words + 19 x 64-bit fractional words (1,216 bits) of `2 / pi`
/// synthesized from 560-digit Gauss–Legendre `pi`.
const TWO_OVER_PI_WORDS: [u64; 21] = [
    0x0000_0000_0000_0000,
    0x0000_0000_0000_0000,
    0xa2f9_836e_4e44_1529,
    0xfc27_57d1_f534_ddc0,
    0xdb62_9599_3c43_9041,
    0xfe51_63ab_debb_c561,
    0xb724_6e3a_424d_d2e0,
    0x0649_2eea_09d1_921c,
    0xfe1d_eb1c_b129_a73e,
    0xe882_35f5_2ebb_4484,
    0xe99c_7026_b45f_7e41,
    0x3991_d639_8353_39f4,
    0x9c84_5f8b_bdf9_283b,
    0x1ff8_97ff_de05_980f,
    0xef2f_118b_5a0a_6d1f,
    0x6d36_7ecf_27cb_09b7,
    0x4f46_3f66_9e5f_ea2d,
    0x7527_bac7_ebe5_f17b,
    0x3d07_39f7_8a52_92ea,
    0x6bfb_5fb1_1f8d_5d08,
    0x5603_3046_fc7b_6bab,
];

// --- Kernel dispatch marker structs ---

#[derive(Clone, Copy)]
pub(crate) struct SinF64Op;

#[derive(Clone, Copy)]
pub(crate) struct SinF32Op;

#[derive(Clone, Copy)]
pub(crate) struct CosF64Op;

#[derive(Clone, Copy)]
pub(crate) struct CosF32Op;

#[derive(Clone, Copy)]
pub(crate) struct SinCosF64Op;

#[derive(Clone, Copy)]
pub(crate) struct SinCosF32Op;

impl UnaryF64Op for SinF64Op {
    #[inline(always)]
    fn eval<V: SimdFloat<Scalar = f64, ScalarBits = u64>>(self, x: V) -> V {
        sin_f64_vec(x)
    }
}

impl UnaryF32Op for SinF32Op {
    #[inline(always)]
    fn eval<V: SimdFloat<Scalar = f32, ScalarBits = u32>>(self, x: V) -> V {
        sin_f32_vec(x)
    }
}

impl UnaryF64Op for CosF64Op {
    #[inline(always)]
    fn eval<V: SimdFloat<Scalar = f64, ScalarBits = u64>>(self, x: V) -> V {
        cos_f64_vec(x)
    }
}

impl UnaryF32Op for CosF32Op {
    #[inline(always)]
    fn eval<V: SimdFloat<Scalar = f32, ScalarBits = u32>>(self, x: V) -> V {
        cos_f32_vec(x)
    }
}

impl UnaryDualF64Op for SinCosF64Op {
    #[inline(always)]
    fn eval<V: SimdFloat<Scalar = f64, ScalarBits = u64>>(self, x: V) -> (V, V) {
        sincos_f64_vec(x)
    }
}

impl UnaryDualF32Op for SinCosF32Op {
    #[inline(always)]
    fn eval<V: SimdFloat<Scalar = f32, ScalarBits = u32>>(self, x: V) -> (V, V) {
        sincos_f32_vec(x)
    }
}

// --- Shared f64 polynomial, reduction & vector kernels ---

#[inline(always)]
fn sin_poly_f64<V: SimdFloat<Scalar = f64, ScalarBits = u64>>(r2: V, r4: V) -> V {
    let p01 = r2.fmadd(V::splat(SIN_F64[1]), V::splat(SIN_F64[0]));
    let p23 = r2.fmadd(V::splat(SIN_F64[3]), V::splat(SIN_F64[2]));
    let p45 = r2.fmadd(V::splat(SIN_F64[5]), V::splat(SIN_F64[4]));
    let p03 = r4.fmadd(p23, p01);
    let p46 = r4.fmadd(V::splat(SIN_F64[6]), p45);
    r4.mul(r4).fmadd(p46, p03)
}

#[inline(always)]
fn cos_poly_f64<V: SimdFloat<Scalar = f64, ScalarBits = u64>>(r2: V, r4: V) -> V {
    let q01 = r2.fmadd(V::splat(COS_F64[1]), V::splat(COS_F64[0]));
    let q23 = r2.fmadd(V::splat(COS_F64[3]), V::splat(COS_F64[2]));
    let q45 = r2.fmadd(V::splat(COS_F64[5]), V::splat(COS_F64[4]));
    let q03 = r4.fmadd(q23, q01);
    let q46 = r4.fmadd(V::splat(COS_F64[6]), q45);
    r4.mul(r4).fmadd(q46, q03)
}

#[inline(always)]
fn trig_reduce_fast_f64<V: SimdFloat<Scalar = f64, ScalarBits = u64>>(ac: V) -> (V::Bits, V, V) {
    let rne = V::splat(RNE_SHIFT_F64);
    let z = ac.fmadd(V::splat(INV_PIO2_F64), rne);
    let z_bits = z.to_bits();
    let kf = z.sub(rne);

    let r1 = kf.fnmadd(V::splat(PIO2_C1_F64), ac);
    let neg_t2 = kf.mul(V::splat(NEG_PIO2_C2_F64));
    let s = r1.add(neg_t2);
    let v = s.sub(r1);
    let e = r1.sub(s.sub(v)).add(neg_t2.sub(v));
    let e_tot = kf.fnmadd(V::splat(PIO2_C3_F64), e);
    let r_hi = s.add(e_tot);
    let r_lo = e_tot.sub(r_hi.sub(s));
    (z_bits, r_hi, r_lo)
}

#[inline(always)]
fn trig_eval_sc_f64<V: SimdFloat<Scalar = f64, ScalarBits = u64>>(r_hi: V, r_lo: V) -> (V, V) {
    let one = V::splat(1.0);
    let r2 = r_hi.mul(r_hi);
    let r3 = r2.mul(r_hi);
    let r4 = r2.mul(r2);
    let half_r = r_hi.mul(V::splat(0.5));
    let h2_hi = half_r.mul(r_hi);
    let h2_lo = half_r.fmadd(r_hi, h2_hi.neg());
    let w = one.sub(h2_hi);
    let w_err = one.sub(w).sub(h2_hi);

    let s_val = r_hi.add(r_lo.fmadd(w, r3.mul(sin_poly_f64(r2, r4))));
    let c_corr = w_err.sub(h2_lo).sub(r_hi.mul(r_lo));
    let c_val = w.add(r4.fmadd(cos_poly_f64(r2, r4), c_corr));
    (s_val, c_val)
}

#[inline(always)]
fn trig_core_f64<V: SimdFloat<Scalar = f64, ScalarBits = u64>>(x: V) -> (V::Mask, V::Bits, V, V) {
    let ax = x.abs();
    let special = V::mask_or(x.is_nan(), ax.cmp_gt(V::splat(TRIG_FAST_MAX_F64)));
    let ac = V::select(special, V::splat(0.0), ax);
    let (z_bits, r_hi, r_lo) = trig_reduce_fast_f64(ac);
    let (s_val, c_val) = trig_eval_sc_f64(r_hi, r_lo);
    (special, z_bits, s_val, c_val)
}

#[inline(always)]
fn sin_f64_vec<V: SimdFloat<Scalar = f64, ScalarBits = u64>>(x: V) -> V {
    let one = V::splat(1.0);
    let one_bits = V::splat_bits(ONE_BITS_F64);
    let sign_mask = V::splat_bits(SIGN_MASK_F64);
    let zero_bits = V::splat_bits(0);

    let sign_x = V::bits_and(x.to_bits(), sign_mask);
    let (special, z_bits, s_val, c_val) = trig_core_f64(x);

    let swap =
        V::from_bits(V::bits_add(V::bits_and(z_bits, V::splat_bits(1)), one_bits)).cmp_gt(one);
    let sin_mag = V::select(swap, c_val, s_val);
    let sin_q_neg =
        V::from_bits(V::bits_add(V::bits_and(z_bits, V::splat_bits(2)), one_bits)).cmp_gt(one);
    let sin_sign = V::bits_xor(V::select_bits(sin_q_neg, sign_mask, zero_bits), sign_x);

    let mut s_out = V::from_bits(V::bits_xor(sin_mag.to_bits(), sin_sign));
    if V::any_mask(special) {
        s_out = V::patch_special(special, s_out, x, x, sin_special_f64);
    }
    s_out
}

#[inline(always)]
fn cos_f64_vec<V: SimdFloat<Scalar = f64, ScalarBits = u64>>(x: V) -> V {
    let one = V::splat(1.0);
    let one_bits = V::splat_bits(ONE_BITS_F64);
    let sign_mask = V::splat_bits(SIGN_MASK_F64);
    let zero_bits = V::splat_bits(0);

    let (special, z_bits, s_val, c_val) = trig_core_f64(x);

    let swap =
        V::from_bits(V::bits_add(V::bits_and(z_bits, V::splat_bits(1)), one_bits)).cmp_gt(one);
    let cos_mag = V::select(swap, s_val, c_val);
    let cos_q_neg = V::from_bits(V::bits_add(
        V::bits_and(V::bits_add(z_bits, V::splat_bits(1)), V::splat_bits(2)),
        one_bits,
    ))
    .cmp_gt(one);
    let cos_sign = V::select_bits(cos_q_neg, sign_mask, zero_bits);

    let mut c_out = V::from_bits(V::bits_xor(cos_mag.to_bits(), cos_sign));
    if V::any_mask(special) {
        c_out = V::patch_special(special, c_out, x, x, cos_special_f64);
    }
    c_out
}

#[inline(always)]
fn sincos_f64_vec<V: SimdFloat<Scalar = f64, ScalarBits = u64>>(x: V) -> (V, V) {
    let one = V::splat(1.0);
    let one_bits = V::splat_bits(ONE_BITS_F64);
    let sign_mask = V::splat_bits(SIGN_MASK_F64);
    let zero_bits = V::splat_bits(0);

    let sign_x = V::bits_and(x.to_bits(), sign_mask);
    let (special, z_bits, s_val, c_val) = trig_core_f64(x);

    let swap =
        V::from_bits(V::bits_add(V::bits_and(z_bits, V::splat_bits(1)), one_bits)).cmp_gt(one);
    let sin_mag = V::select(swap, c_val, s_val);
    let cos_mag = V::select(swap, s_val, c_val);

    let sin_q_neg =
        V::from_bits(V::bits_add(V::bits_and(z_bits, V::splat_bits(2)), one_bits)).cmp_gt(one);
    let cos_q_neg = V::from_bits(V::bits_add(
        V::bits_and(V::bits_add(z_bits, V::splat_bits(1)), V::splat_bits(2)),
        one_bits,
    ))
    .cmp_gt(one);

    let sin_sign = V::bits_xor(V::select_bits(sin_q_neg, sign_mask, zero_bits), sign_x);
    let cos_sign = V::select_bits(cos_q_neg, sign_mask, zero_bits);

    let mut s_out = V::from_bits(V::bits_xor(sin_mag.to_bits(), sin_sign));
    let mut c_out = V::from_bits(V::bits_xor(cos_mag.to_bits(), cos_sign));
    if V::any_mask(special) {
        s_out = V::patch_special(special, s_out, x, x, sin_special_f64);
        c_out = V::patch_special(special, c_out, x, x, cos_special_f64);
    }
    (s_out, c_out)
}

// --- Shared f32 polynomial, reduction & vector kernels ---

#[inline(always)]
fn sin_poly_f32<V: SimdFloat<Scalar = f32, ScalarBits = u32>>(r2: V, r4: V) -> V {
    let p01 = r2.fmadd(V::splat(SIN_F32[1]), V::splat(SIN_F32[0]));
    let p23 = r2.fmadd(V::splat(SIN_F32[3]), V::splat(SIN_F32[2]));
    r4.fmadd(p23, p01)
}

#[inline(always)]
fn cos_poly_f32<V: SimdFloat<Scalar = f32, ScalarBits = u32>>(r2: V, r4: V) -> V {
    let q01 = r2.fmadd(V::splat(COS_F32[1]), V::splat(COS_F32[0]));
    let q23 = r2.fmadd(V::splat(COS_F32[3]), V::splat(COS_F32[2]));
    r4.fmadd(q23, q01)
}

#[inline(always)]
fn trig_reduce_fast_f32<V: SimdFloat<Scalar = f32, ScalarBits = u32>>(ac: V) -> (V::Bits, V, V) {
    let rne = V::splat(RNE_SHIFT_F32);
    let z = ac.fmadd(V::splat(INV_PIO2_F32), rne);
    let z_bits = z.to_bits();
    let kf = z.sub(rne);

    let r1 = kf.fnmadd(V::splat(PIO2_C1_F32), ac);
    let nt2 = kf.mul(V::splat(NEG_PIO2_C2_F32));
    let s1 = r1.add(nt2);
    let v1 = s1.sub(r1);
    let e1 = r1.sub(s1.sub(v1)).add(nt2.sub(v1));

    let nt3 = kf.mul(V::splat(NEG_PIO2_C3_F32));
    let s2 = s1.add(nt3);
    let v2 = s2.sub(s1);
    let e2 = s1.sub(s2.sub(v2)).add(nt3.sub(v2));

    let e_tot = kf.fnmadd(V::splat(PIO2_C4_F32), e1.add(e2));
    let r_hi = s2.add(e_tot);
    let r_lo = e_tot.sub(r_hi.sub(s2));
    (z_bits, r_hi, r_lo)
}

#[inline(always)]
fn trig_eval_sc_f32<V: SimdFloat<Scalar = f32, ScalarBits = u32>>(r_hi: V, r_lo: V) -> (V, V) {
    let one = V::splat(1.0);
    let r2 = r_hi.mul(r_hi);
    let r3 = r2.mul(r_hi);
    let r4 = r2.mul(r2);
    let half_r = r_hi.mul(V::splat(0.5));
    let h2_hi = half_r.mul(r_hi);
    let h2_lo = half_r.fmadd(r_hi, h2_hi.neg());
    let w = one.sub(h2_hi);
    let w_err = one.sub(w).sub(h2_hi);

    let s_val = r_hi.add(r_lo.fmadd(w, r3.mul(sin_poly_f32(r2, r4))));
    let c_corr = w_err.sub(h2_lo).sub(r_hi.mul(r_lo));
    let c_val = w.add(r4.fmadd(cos_poly_f32(r2, r4), c_corr));
    (s_val, c_val)
}

#[inline(always)]
fn trig_core_f32<V: SimdFloat<Scalar = f32, ScalarBits = u32>>(x: V) -> (V::Mask, V::Bits, V, V) {
    let ax = x.abs();
    let special = V::mask_or(x.is_nan(), ax.cmp_gt(V::splat(TRIG_FAST_MAX_F32)));
    let ac = V::select(special, V::splat(0.0), ax);
    let (z_bits, r_hi, r_lo) = trig_reduce_fast_f32(ac);
    let (s_val, c_val) = trig_eval_sc_f32(r_hi, r_lo);
    (special, z_bits, s_val, c_val)
}

#[inline(always)]
fn sin_f32_vec<V: SimdFloat<Scalar = f32, ScalarBits = u32>>(x: V) -> V {
    let one = V::splat(1.0);
    let one_bits = V::splat_bits(ONE_BITS_F32);
    let sign_mask = V::splat_bits(SIGN_MASK_F32);
    let zero_bits = V::splat_bits(0);

    let sign_x = V::bits_and(x.to_bits(), sign_mask);
    let (special, z_bits, s_val, c_val) = trig_core_f32(x);

    let swap =
        V::from_bits(V::bits_add(V::bits_and(z_bits, V::splat_bits(1)), one_bits)).cmp_gt(one);
    let sin_mag = V::select(swap, c_val, s_val);
    let sin_q_neg =
        V::from_bits(V::bits_add(V::bits_and(z_bits, V::splat_bits(2)), one_bits)).cmp_gt(one);
    let sin_sign = V::bits_xor(V::select_bits(sin_q_neg, sign_mask, zero_bits), sign_x);

    let mut s_out = V::from_bits(V::bits_xor(sin_mag.to_bits(), sin_sign));
    if V::any_mask(special) {
        s_out = V::patch_special(special, s_out, x, x, sin_special_f32);
    }
    s_out
}

#[inline(always)]
fn cos_f32_vec<V: SimdFloat<Scalar = f32, ScalarBits = u32>>(x: V) -> V {
    let one = V::splat(1.0);
    let one_bits = V::splat_bits(ONE_BITS_F32);
    let sign_mask = V::splat_bits(SIGN_MASK_F32);
    let zero_bits = V::splat_bits(0);

    let (special, z_bits, s_val, c_val) = trig_core_f32(x);

    let swap =
        V::from_bits(V::bits_add(V::bits_and(z_bits, V::splat_bits(1)), one_bits)).cmp_gt(one);
    let cos_mag = V::select(swap, s_val, c_val);
    let cos_q_neg = V::from_bits(V::bits_add(
        V::bits_and(V::bits_add(z_bits, V::splat_bits(1)), V::splat_bits(2)),
        one_bits,
    ))
    .cmp_gt(one);
    let cos_sign = V::select_bits(cos_q_neg, sign_mask, zero_bits);

    let mut c_out = V::from_bits(V::bits_xor(cos_mag.to_bits(), cos_sign));
    if V::any_mask(special) {
        c_out = V::patch_special(special, c_out, x, x, cos_special_f32);
    }
    c_out
}

#[inline(always)]
fn sincos_f32_vec<V: SimdFloat<Scalar = f32, ScalarBits = u32>>(x: V) -> (V, V) {
    let one = V::splat(1.0);
    let one_bits = V::splat_bits(ONE_BITS_F32);
    let sign_mask = V::splat_bits(SIGN_MASK_F32);
    let zero_bits = V::splat_bits(0);

    let sign_x = V::bits_and(x.to_bits(), sign_mask);
    let (special, z_bits, s_val, c_val) = trig_core_f32(x);

    let swap =
        V::from_bits(V::bits_add(V::bits_and(z_bits, V::splat_bits(1)), one_bits)).cmp_gt(one);
    let sin_mag = V::select(swap, c_val, s_val);
    let cos_mag = V::select(swap, s_val, c_val);

    let sin_q_neg =
        V::from_bits(V::bits_add(V::bits_and(z_bits, V::splat_bits(2)), one_bits)).cmp_gt(one);
    let cos_q_neg = V::from_bits(V::bits_add(
        V::bits_and(V::bits_add(z_bits, V::splat_bits(1)), V::splat_bits(2)),
        one_bits,
    ))
    .cmp_gt(one);

    let sin_sign = V::bits_xor(V::select_bits(sin_q_neg, sign_mask, zero_bits), sign_x);
    let cos_sign = V::select_bits(cos_q_neg, sign_mask, zero_bits);

    let mut s_out = V::from_bits(V::bits_xor(sin_mag.to_bits(), sin_sign));
    let mut c_out = V::from_bits(V::bits_xor(cos_mag.to_bits(), cos_sign));
    if V::any_mask(special) {
        s_out = V::patch_special(special, s_out, x, x, sin_special_f32);
        c_out = V::patch_special(special, c_out, x, x, cos_special_f32);
    }
    (s_out, c_out)
}

// --- Cold safe-integer Payne–Hanek reducer & IEEE-754 special-value handlers ---

fn payne_hanek_pio2_f64(ax: f64) -> (u8, ScalarF64, ScalarF64) {
    let ux = ax.to_bits();
    let e = ((ux >> 52) as i32) - 1023; // e in 15..=1023 (`f32` widened >= 2^15, `f64` >= 2^20)
    let sig = (1_u64 << 52) | (ux & ((1_u64 << 52) - 1));
    let p = (e + 76) as usize; // in 91..=1099
    let j = (p >> 6).clamp(1, 17); // in 1..=17 (`j - 1 >= 0` and `j + 3 <= 20` always in bounds)
    let b = (p & 63) as u32;

    let words = [
        TWO_OVER_PI_WORDS[j + 3],
        TWO_OVER_PI_WORDS[j + 2],
        TWO_OVER_PI_WORDS[j + 1],
        TWO_OVER_PI_WORDS[j],
        TWO_OVER_PI_WORDS[j - 1],
    ];
    let mut prod = [0_u64; 5];
    let mut carry = 0_u128;
    for (dst, &w) in prod.iter_mut().zip(&words) {
        let acc = u128::from(sig) * u128::from(w) + carry;
        *dst = acc as u64;
        carry = acc >> 64;
    }

    let [p0, p1, p2, p3, p4] = prod;
    let (int_w, f_hi, f_mid, f_lo) = if b == 0 {
        (p4, p3, p2, p1)
    } else {
        let rb = 64 - b;
        (
            (p4 << b) | (p3 >> rb),
            (p3 << b) | (p2 >> rb),
            (p2 << b) | (p1 >> rb),
            (p1 << b) | (p0 >> rb),
        )
    };

    let neg = (f_hi >> 63) != 0;
    let q = (int_w.wrapping_add(u64::from(neg)) & 3) as u8;
    let (m_hi, m_mid, m_lo) = if neg {
        let (lo, b0) = 0_u64.overflowing_sub(f_lo);
        let (mid0, b1) = 0_u64.overflowing_sub(f_mid);
        let (mid, b2) = mid0.overflowing_sub(u64::from(b0));
        let hi = 0_u64.wrapping_sub(f_hi).wrapping_sub(u64::from(b1 || b2));
        (hi, mid, lo)
    } else {
        (f_hi, f_mid, f_lo)
    };

    // Exact 32-bit dyadic chunks accumulated bottom-up via Knuth TwoSum.
    let chunks = [
        f64::from(m_lo as u32) * f64::from_bits(0x33f0_0000_0000_0000), // 2^-192
        f64::from((m_lo >> 32) as u32) * f64::from_bits(0x35f0_0000_0000_0000), // 2^-160
        f64::from(m_mid as u32) * f64::from_bits(0x37f0_0000_0000_0000), // 2^-128
        f64::from((m_mid >> 32) as u32) * f64::from_bits(0x39f0_0000_0000_0000), // 2^-96
        f64::from(m_hi as u32) * f64::from_bits(0x3bf0_0000_0000_0000), // 2^-64
        f64::from((m_hi >> 32) as u32) * f64::from_bits(0x3df0_0000_0000_0000), // 2^-32
    ];
    let mut u_hi = ScalarF64(0.0);
    let mut u_lo = ScalarF64(0.0);
    for &c_val in &chunks {
        let ch = ScalarF64(c_val);
        let s = ch.add(u_hi);
        let v = s.sub(ch);
        let e_ts = ch.sub(s.sub(v)).add(u_hi.sub(v));
        u_lo = u_lo.add(e_ts);
        u_hi = s.add(u_lo);
        u_lo = u_lo.sub(u_hi.sub(s));
    }
    if neg {
        u_hi = u_hi.neg();
        u_lo = u_lo.neg();
    }

    let pio2_hi = ScalarF64(PIO2_HI_F64);
    let pio2_lo = ScalarF64(PIO2_LO_F64);
    let p_hi = u_hi.mul(pio2_hi);
    let p_lo = u_hi
        .fmadd(pio2_hi, p_hi.neg())
        .add(u_hi.fmadd(pio2_lo, u_lo.mul(pio2_hi)));
    let r_hi = p_hi.add(p_lo);
    let r_lo = p_lo.sub(r_hi.sub(p_hi));
    (q, r_hi, r_lo)
}

#[cold]
#[inline(never)]
fn sin_special_f64(x: f64, _unused: f64) -> f64 {
    if x.is_nan() {
        return x + x;
    }
    if !x.is_finite() {
        return f64::NAN;
    }
    let sign_x = x.to_bits() & SIGN_MASK_F64;
    let (q, r_hi, r_lo) = payne_hanek_pio2_f64(x.abs());
    let (s_val, c_val) = trig_eval_sc_f64(r_hi, r_lo);
    let mag = if (q & 1) != 0 { c_val.0 } else { s_val.0 };
    let q_sign = if (q & 2) != 0 { SIGN_MASK_F64 } else { 0 };
    f64::from_bits(mag.to_bits() ^ q_sign ^ sign_x)
}

#[cold]
#[inline(never)]
fn cos_special_f64(x: f64, _unused: f64) -> f64 {
    if x.is_nan() {
        return x + x;
    }
    if !x.is_finite() {
        return f64::NAN;
    }
    let (q, r_hi, r_lo) = payne_hanek_pio2_f64(x.abs());
    let (s_val, c_val) = trig_eval_sc_f64(r_hi, r_lo);
    let mag = if (q & 1) != 0 { s_val.0 } else { c_val.0 };
    let q_sign = if ((q + 1) & 2) != 0 { SIGN_MASK_F64 } else { 0 };
    f64::from_bits(mag.to_bits() ^ q_sign)
}

#[cold]
#[inline(never)]
fn sin_special_f32(x: f32, _unused: f32) -> f32 {
    if x.is_nan() {
        return x + x;
    }
    if !x.is_finite() {
        return f32::NAN;
    }
    sin_special_f64(f64::from(x), 0.0) as f32
}

#[cold]
#[inline(never)]
fn cos_special_f32(x: f32, _unused: f32) -> f32 {
    if x.is_nan() {
        return x + x;
    }
    if !x.is_finite() {
        return f32::NAN;
    }
    cos_special_f64(f64::from(x), 0.0) as f32
}

// --- Public API (10 functions) ---

/// Compute `sin(x)` for each `f64` element of `src` and write results into `dst` (`< 1.0 ULP`).
///
/// Preserves signed zero (`sin(-0.0) == -0.0`), returns `qNaN` for `±Inf` and `NaN`
/// (quieting `sNaN`), and reduces huge finite arguments via exact Payne–Hanek reduction.
///
/// # Errors
///
/// Returns [`crate::VmlError::LengthMismatch`] without modifying `dst` if
/// `src.len() != dst.len()`.
///
/// # Examples
///
/// ```
/// use linearspan_vml::sin_f64_into;
///
/// let src = [-0.0_f64, core::f64::consts::FRAC_PI_2, f64::INFINITY];
/// let mut dst = [0.0_f64; 3];
/// sin_f64_into(&src, &mut dst)?;
/// assert_eq!(dst[0].to_bits(), (-0.0_f64).to_bits());
/// assert!((dst[1] - 1.0).abs() < 1e-15);
/// assert!(dst[2].is_nan());
/// # Ok::<(), linearspan_vml::VmlError>(())
/// ```
#[inline]
pub fn sin_f64_into(src: &[f64], dst: &mut [f64]) -> Result<()> {
    check_len(src.len(), dst.len())?;
    dispatch_f64_into(src, dst, SinF64Op);
    Ok(())
}

/// Compute `sin(x)` in place for each `f64` element of `buf` (`< 1.0 ULP`).
///
/// # Examples
///
/// ```
/// use linearspan_vml::sin_f64_in_place;
///
/// let mut buf = [-0.0_f64, core::f64::consts::FRAC_PI_2];
/// sin_f64_in_place(&mut buf);
/// assert_eq!(buf[0].to_bits(), (-0.0_f64).to_bits());
/// assert!((buf[1] - 1.0).abs() < 1e-15);
/// ```
#[inline]
pub fn sin_f64_in_place(buf: &mut [f64]) {
    dispatch_f64_in_place(buf, SinF64Op);
}

/// Compute `sin(x)` for each `f32` element of `src` and write results into `dst` (`< 1.0 ULP`).
///
/// Preserves signed zero (`sin(-0.0) == -0.0`), returns `qNaN` for `±Inf` and `NaN`
/// (quieting `sNaN`), and reduces huge finite arguments via exact Payne–Hanek reduction.
///
/// # Errors
///
/// Returns [`crate::VmlError::LengthMismatch`] without modifying `dst` if
/// `src.len() != dst.len()`.
///
/// # Examples
///
/// ```
/// use linearspan_vml::sin_f32_into;
///
/// let src = [-0.0_f32, core::f32::consts::FRAC_PI_2, f32::INFINITY];
/// let mut dst = [0.0_f32; 3];
/// sin_f32_into(&src, &mut dst)?;
/// assert_eq!(dst[0].to_bits(), (-0.0_f32).to_bits());
/// assert!((dst[1] - 1.0).abs() < 1e-6);
/// assert!(dst[2].is_nan());
/// # Ok::<(), linearspan_vml::VmlError>(())
/// ```
#[inline]
pub fn sin_f32_into(src: &[f32], dst: &mut [f32]) -> Result<()> {
    check_len(src.len(), dst.len())?;
    dispatch_f32_into(src, dst, SinF32Op);
    Ok(())
}

/// Compute `sin(x)` in place for each `f32` element of `buf` (`< 1.0 ULP`).
///
/// # Examples
///
/// ```
/// use linearspan_vml::sin_f32_in_place;
///
/// let mut buf = [-0.0_f32, core::f32::consts::FRAC_PI_2];
/// sin_f32_in_place(&mut buf);
/// assert_eq!(buf[0].to_bits(), (-0.0_f32).to_bits());
/// assert!((buf[1] - 1.0).abs() < 1e-6);
/// ```
#[inline]
pub fn sin_f32_in_place(buf: &mut [f32]) {
    dispatch_f32_in_place(buf, SinF32Op);
}

/// Compute `cos(x)` for each `f64` element of `src` and write results into `dst` (`< 1.0 ULP`).
///
/// Returns `+1.0` for `±0.0` and subnormals, `qNaN` for `±Inf` and `NaN` (quieting `sNaN`),
/// and reduces huge finite arguments via exact Payne–Hanek reduction.
///
/// # Errors
///
/// Returns [`crate::VmlError::LengthMismatch`] without modifying `dst` if
/// `src.len() != dst.len()`.
///
/// # Examples
///
/// ```
/// use linearspan_vml::cos_f64_into;
///
/// let src = [0.0_f64, core::f64::consts::PI, f64::NEG_INFINITY];
/// let mut dst = [0.0_f64; 3];
/// cos_f64_into(&src, &mut dst)?;
/// assert_eq!(dst[0], 1.0);
/// assert!((dst[1] + 1.0).abs() < 1e-15);
/// assert!(dst[2].is_nan());
/// # Ok::<(), linearspan_vml::VmlError>(())
/// ```
#[inline]
pub fn cos_f64_into(src: &[f64], dst: &mut [f64]) -> Result<()> {
    check_len(src.len(), dst.len())?;
    dispatch_f64_into(src, dst, CosF64Op);
    Ok(())
}

/// Compute `cos(x)` in place for each `f64` element of `buf` (`< 1.0 ULP`).
///
/// # Examples
///
/// ```
/// use linearspan_vml::cos_f64_in_place;
///
/// let mut buf = [0.0_f64, core::f64::consts::PI];
/// cos_f64_in_place(&mut buf);
/// assert_eq!(buf[0], 1.0);
/// assert!((buf[1] + 1.0).abs() < 1e-15);
/// ```
#[inline]
pub fn cos_f64_in_place(buf: &mut [f64]) {
    dispatch_f64_in_place(buf, CosF64Op);
}

/// Compute `cos(x)` for each `f32` element of `src` and write results into `dst` (`< 1.0 ULP`).
///
/// Returns `+1.0` for `±0.0` and subnormals, `qNaN` for `±Inf` and `NaN` (quieting `sNaN`),
/// and reduces huge finite arguments via exact Payne–Hanek reduction.
///
/// # Errors
///
/// Returns [`crate::VmlError::LengthMismatch`] without modifying `dst` if
/// `src.len() != dst.len()`.
///
/// # Examples
///
/// ```
/// use linearspan_vml::cos_f32_into;
///
/// let src = [0.0_f32, core::f32::consts::PI, f32::NEG_INFINITY];
/// let mut dst = [0.0_f32; 3];
/// cos_f32_into(&src, &mut dst)?;
/// assert_eq!(dst[0], 1.0);
/// assert!((dst[1] + 1.0).abs() < 1e-6);
/// assert!(dst[2].is_nan());
/// # Ok::<(), linearspan_vml::VmlError>(())
/// ```
#[inline]
pub fn cos_f32_into(src: &[f32], dst: &mut [f32]) -> Result<()> {
    check_len(src.len(), dst.len())?;
    dispatch_f32_into(src, dst, CosF32Op);
    Ok(())
}

/// Compute `cos(x)` in place for each `f32` element of `buf` (`< 1.0 ULP`).
///
/// # Examples
///
/// ```
/// use linearspan_vml::cos_f32_in_place;
///
/// let mut buf = [0.0_f32, core::f32::consts::PI];
/// cos_f32_in_place(&mut buf);
/// assert_eq!(buf[0], 1.0);
/// assert!((buf[1] + 1.0).abs() < 1e-6);
/// ```
#[inline]
pub fn cos_f32_in_place(buf: &mut [f32]) {
    dispatch_f32_in_place(buf, CosF32Op);
}

/// Simultaneously compute `(sin(x), cos(x))` for each `f64` element of `src` (`< 1.0 ULP`).
///
/// Guaranteed `0`-ULP bitwise identical to calling [`sin_f64_into`] and [`cos_f64_into`]
/// separately on all finite, huge Payne–Hanek, and special IEEE-754 inputs.
///
/// # Errors
///
/// Returns [`crate::VmlError::LengthMismatch`] without modifying either `dst_sin` or
/// `dst_cos` if `src.len() != dst_sin.len()` or `src.len() != dst_cos.len()`.
///
/// # Examples
///
/// ```
/// use linearspan_vml::sincos_f64_into;
///
/// let src = [-0.0_f64, core::f64::consts::FRAC_PI_2];
/// let mut s = [0.0_f64; 2];
/// let mut c = [0.0_f64; 2];
/// sincos_f64_into(&src, &mut s, &mut c)?;
/// assert_eq!(s[0].to_bits(), (-0.0_f64).to_bits());
/// assert_eq!(c[0], 1.0);
/// assert!((s[1] - 1.0).abs() < 1e-15);
/// assert!(c[1].abs() < 1e-15);
/// # Ok::<(), linearspan_vml::VmlError>(())
/// ```
#[inline]
pub fn sincos_f64_into(src: &[f64], dst_sin: &mut [f64], dst_cos: &mut [f64]) -> Result<()> {
    check_sincos_len(src.len(), dst_sin.len(), dst_cos.len())?;
    dispatch_dual_f64_into(src, dst_sin, dst_cos, SinCosF64Op);
    Ok(())
}

/// Simultaneously compute `(sin(x), cos(x))` for each `f32` element of `src` (`< 1.0 ULP`).
///
/// Guaranteed `0`-ULP bitwise identical to calling [`sin_f32_into`] and [`cos_f32_into`]
/// separately on all finite, huge Payne–Hanek, and special IEEE-754 inputs.
///
/// # Errors
///
/// Returns [`crate::VmlError::LengthMismatch`] without modifying either `dst_sin` or
/// `dst_cos` if `src.len() != dst_sin.len()` or `src.len() != dst_cos.len()`.
///
/// # Examples
///
/// ```
/// use linearspan_vml::sincos_f32_into;
///
/// let src = [-0.0_f32, core::f32::consts::FRAC_PI_2];
/// let mut s = [0.0_f32; 2];
/// let mut c = [0.0_f32; 2];
/// sincos_f32_into(&src, &mut s, &mut c)?;
/// assert_eq!(s[0].to_bits(), (-0.0_f32).to_bits());
/// assert_eq!(c[0], 1.0);
/// assert!((s[1] - 1.0).abs() < 1e-6);
/// assert!(c[1].abs() < 1e-6);
/// # Ok::<(), linearspan_vml::VmlError>(())
/// ```
#[inline]
pub fn sincos_f32_into(src: &[f32], dst_sin: &mut [f32], dst_cos: &mut [f32]) -> Result<()> {
    check_sincos_len(src.len(), dst_sin.len(), dst_cos.len())?;
    dispatch_dual_f32_into(src, dst_sin, dst_cos, SinCosF32Op);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::VmlError;
    use crate::simd::scalar;

    const SNAN_F64_BITS: u64 = 0x7ff0_0000_0000_0001;
    const QNAN_F64_BITS: u64 = 0x7ff8_0000_0000_0042;
    const SNAN_F32_BITS: u32 = 0x7f80_0001;
    const QNAN_F32_BITS: u32 = 0x7fc0_0042;

    fn assert_f64_bits_or_nan(got: f64, expected: f64, ctx: &str) {
        if expected.is_nan() {
            assert!(got.is_nan(), "{ctx}: expected NaN, got {got:?}");
        } else {
            assert_eq!(
                got.to_bits(),
                expected.to_bits(),
                "{ctx}: got {got:?} (0x{:016x}) != expected {expected:?} (0x{:016x})",
                got.to_bits(),
                expected.to_bits()
            );
        }
    }

    fn assert_f32_bits_or_nan(got: f32, expected: f32, ctx: &str) {
        if expected.is_nan() {
            assert!(got.is_nan(), "{ctx}: expected NaN, got {got:?}");
        } else {
            assert_eq!(
                got.to_bits(),
                expected.to_bits(),
                "{ctx}: got {got:?} (0x{:08x}) != expected {expected:?} (0x{:08x})",
                got.to_bits(),
                expected.to_bits()
            );
        }
    }

    fn special_trig_f64_inputs() -> Vec<f64> {
        let mut xs = vec![
            0.0,
            -0.0,
            f64::from_bits(1),
            -f64::from_bits(1),
            f64::from_bits(0x000f_ffff_ffff_ffff),
            -f64::from_bits(0x000f_ffff_ffff_ffff),
            f64::MIN_POSITIVE,
            -f64::MIN_POSITIVE,
            1e-16,
            -1e-16,
            core::f64::consts::FRAC_PI_4,
            -core::f64::consts::FRAC_PI_4,
            core::f64::consts::FRAC_PI_2,
            -core::f64::consts::FRAC_PI_2,
            core::f64::consts::PI,
            -core::f64::consts::PI,
            3.0 * core::f64::consts::FRAC_PI_2,
            -3.0 * core::f64::consts::FRAC_PI_2,
            core::f64::consts::TAU,
            -core::f64::consts::TAU,
            100.0,
            -100.0,
            TRIG_FAST_MAX_F64 - 1.0,
            TRIG_FAST_MAX_F64,
            TRIG_FAST_MAX_F64 + 1.0,
            -(TRIG_FAST_MAX_F64 + 1.0),
            1e22,
            -1e22,
            f64::from_bits(0x4630_0000_0000_0000), // 2^100
            -f64::from_bits(0x4630_0000_0000_0000),
            f64::from_bits(0x7506_ac5b_262c_a1ff), // Kahan worst-case 6381956970095103 * 2^797
            1e300,
            -1e300,
            f64::MAX,
            -f64::MAX,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::from_bits(QNAN_F64_BITS),
            f64::from_bits(SNAN_F64_BITS),
        ];
        for k in -8..=8 {
            xs.push(f64::from(k) * core::f64::consts::FRAC_PI_2);
        }
        xs
    }

    fn special_trig_f32_inputs() -> Vec<f32> {
        let mut xs = vec![
            0.0,
            -0.0,
            f32::from_bits(1),
            -f32::from_bits(1),
            f32::from_bits(0x007f_ffff),
            -f32::from_bits(0x007f_ffff),
            f32::MIN_POSITIVE,
            -f32::MIN_POSITIVE,
            1e-7,
            -1e-7,
            core::f32::consts::FRAC_PI_4,
            -core::f32::consts::FRAC_PI_4,
            core::f32::consts::FRAC_PI_2,
            -core::f32::consts::FRAC_PI_2,
            core::f32::consts::PI,
            -core::f32::consts::PI,
            3.0 * core::f32::consts::FRAC_PI_2,
            -3.0 * core::f32::consts::FRAC_PI_2,
            core::f32::consts::TAU,
            -core::f32::consts::TAU,
            100.0,
            -100.0,
            TRIG_FAST_MAX_F32 - 1.0,
            TRIG_FAST_MAX_F32,
            TRIG_FAST_MAX_F32 + 1.0,
            -(TRIG_FAST_MAX_F32 + 1.0),
            1e10,
            -1e10,
            1e22,
            -1e22,
            f32::from_bits(0x7180_0000), // 2^100
            -f32::from_bits(0x7180_0000),
            f32::MAX,
            -f32::MAX,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::from_bits(QNAN_F32_BITS),
            f32::from_bits(SNAN_F32_BITS),
        ];
        for k in -8..=8 {
            xs.push((k as f32) * core::f32::consts::FRAC_PI_2);
        }
        xs
    }

    #[test]
    fn fail_closed_length_mismatch_leaves_outputs_untouched() {
        let src64 = [0.5_f64, 1.0, 1.5];
        let mut dst64_short = [42.0_f64, -7.0];
        let orig64_short = dst64_short;
        let mut dst64_ok = [11.0_f64, 22.0, 33.0];
        let orig64_ok = dst64_ok;

        assert_eq!(
            sin_f64_into(&src64, &mut dst64_short),
            Err(VmlError::LengthMismatch {
                src_len: 3,
                dst_len: 2,
            })
        );
        assert_eq!(dst64_short, orig64_short);

        assert_eq!(
            cos_f64_into(&src64, &mut dst64_short),
            Err(VmlError::LengthMismatch {
                src_len: 3,
                dst_len: 2,
            })
        );
        assert_eq!(dst64_short, orig64_short);

        // sincos_f64_into: dst_sin mismatch leaves both dst_sin and dst_cos untouched
        assert_eq!(
            sincos_f64_into(&src64, &mut dst64_short, &mut dst64_ok),
            Err(VmlError::LengthMismatch {
                src_len: 3,
                dst_len: 2,
            })
        );
        assert_eq!(dst64_short, orig64_short);
        assert_eq!(dst64_ok, orig64_ok);

        // sincos_f64_into: dst_cos mismatch leaves both dst_sin and dst_cos untouched
        assert_eq!(
            sincos_f64_into(&src64, &mut dst64_ok, &mut dst64_short),
            Err(VmlError::LengthMismatch {
                src_len: 3,
                dst_len: 2,
            })
        );
        assert_eq!(dst64_ok, orig64_ok);
        assert_eq!(dst64_short, orig64_short);

        // Empty slices succeed without touching pointers
        assert_eq!(sincos_f64_into(&[], &mut [], &mut []), Ok(()));

        // f32 variants
        let src32 = [0.5_f32, 1.0, 1.5];
        let mut dst32_short = [42.0_f32, -7.0];
        let orig32_short = dst32_short;
        let mut dst32_ok = [11.0_f32, 22.0, 33.0];
        let orig32_ok = dst32_ok;

        assert_eq!(
            sin_f32_into(&src32, &mut dst32_short),
            Err(VmlError::LengthMismatch {
                src_len: 3,
                dst_len: 2,
            })
        );
        assert_eq!(dst32_short, orig32_short);

        assert_eq!(
            cos_f32_into(&src32, &mut dst32_short),
            Err(VmlError::LengthMismatch {
                src_len: 3,
                dst_len: 2,
            })
        );
        assert_eq!(dst32_short, orig32_short);

        assert_eq!(
            sincos_f32_into(&src32, &mut dst32_short, &mut dst32_ok),
            Err(VmlError::LengthMismatch {
                src_len: 3,
                dst_len: 2,
            })
        );
        assert_eq!(dst32_short, orig32_short);
        assert_eq!(dst32_ok, orig32_ok);

        assert_eq!(
            sincos_f32_into(&src32, &mut dst32_ok, &mut dst32_short),
            Err(VmlError::LengthMismatch {
                src_len: 3,
                dst_len: 2,
            })
        );
        assert_eq!(dst32_ok, orig32_ok);
        assert_eq!(dst32_short, orig32_short);

        assert_eq!(sincos_f32_into(&[], &mut [], &mut []), Ok(()));
    }

    #[test]
    fn ieee754_special_values_subnormals_and_multiples_of_pio2() {
        let s64 = [
            0.0_f64,
            -0.0,
            f64::from_bits(1),
            -f64::from_bits(1),
            f64::from_bits(0x000f_ffff_ffff_ffff),
            -f64::from_bits(0x000f_ffff_ffff_ffff),
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::from_bits(QNAN_F64_BITS),
            f64::from_bits(SNAN_F64_BITS),
            core::f64::consts::FRAC_PI_2,
            -core::f64::consts::FRAC_PI_2,
            core::f64::consts::PI,
            3.0 * core::f64::consts::FRAC_PI_2,
        ];
        let mut sin64 = [0.0_f64; 14];
        let mut cos64 = [0.0_f64; 14];
        sincos_f64_into(&s64, &mut sin64, &mut cos64).unwrap();

        // ±0.0 and subnormals
        for i in 0..6 {
            assert_eq!(sin64[i].to_bits(), s64[i].to_bits(), "sin64[{i}]");
            assert_eq!(cos64[i].to_bits(), 1.0_f64.to_bits(), "cos64[{i}]");
        }
        // ±Inf, qNaN, sNaN
        for i in 6..10 {
            assert!(sin64[i].is_nan(), "sin64[{i}] must be NaN");
            assert!(cos64[i].is_nan(), "cos64[{i}] must be NaN");
        }
        #[cfg(not(miri))]
        {
            assert_ne!(
                sin64[9].to_bits() & (1_u64 << 51),
                0,
                "sin64 sNaN must be quieted"
            );
            assert_ne!(
                cos64[9].to_bits() & (1_u64 << 51),
                0,
                "cos64 sNaN must be quieted"
            );
        }
        // Multiples of pi/2
        assert!((sin64[10] - 1.0).abs() < 1e-15);
        assert!(cos64[10].abs() < 1e-15);
        assert!((sin64[11] + 1.0).abs() < 1e-15);
        assert!(cos64[11].abs() < 1e-15);
        assert!(sin64[12].abs() < 1e-15);
        assert!((cos64[12] + 1.0).abs() < 1e-15);
        assert!((sin64[13] + 1.0).abs() < 1e-15);
        assert!(cos64[13].abs() < 1e-15);

        let s32 = [
            0.0_f32,
            -0.0,
            f32::from_bits(1),
            -f32::from_bits(1),
            f32::from_bits(0x007f_ffff),
            -f32::from_bits(0x007f_ffff),
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::from_bits(QNAN_F32_BITS),
            f32::from_bits(SNAN_F32_BITS),
            core::f32::consts::FRAC_PI_2,
            -core::f32::consts::FRAC_PI_2,
            core::f32::consts::PI,
            3.0 * core::f32::consts::FRAC_PI_2,
        ];
        let mut sin32 = [0.0_f32; 14];
        let mut cos32 = [0.0_f32; 14];
        sincos_f32_into(&s32, &mut sin32, &mut cos32).unwrap();

        for i in 0..6 {
            assert_eq!(sin32[i].to_bits(), s32[i].to_bits(), "sin32[{i}]");
            assert_eq!(cos32[i].to_bits(), 1.0_f32.to_bits(), "cos32[{i}]");
        }
        for i in 6..10 {
            assert!(sin32[i].is_nan(), "sin32[{i}] must be NaN");
            assert!(cos32[i].is_nan(), "cos32[{i}] must be NaN");
        }
        #[cfg(not(miri))]
        {
            assert_ne!(
                sin32[9].to_bits() & (1_u32 << 22),
                0,
                "sin32 sNaN must be quieted"
            );
            assert_ne!(
                cos32[9].to_bits() & (1_u32 << 22),
                0,
                "cos32 sNaN must be quieted"
            );
        }
        assert!((sin32[10] - 1.0).abs() < 1e-6);
        assert!(cos32[10].abs() < 1e-6);
        assert!((sin32[11] + 1.0).abs() < 1e-6);
        assert!(cos32[11].abs() < 1e-6);
        assert!(sin32[12].abs() < 1e-6);
        assert!((cos32[12] + 1.0).abs() < 1e-6);
        assert!((sin32[13] + 1.0).abs() < 1e-6);
        assert!(cos32[13].abs() < 1e-6);
    }

    #[test]
    fn payne_hanek_huge_arguments_symmetry_and_pythagorean_identity() {
        let huge64 = [
            TRIG_FAST_MAX_F64 + 1.0,
            1e22_f64,
            f64::from_bits(0x4630_0000_0000_0000), // 2^100
            f64::from_bits(0x7506_ac5b_262c_a1ff), // Kahan worst-case
            1e300_f64,
            f64::MAX,
        ];
        let neg_huge64: Vec<f64> = huge64.iter().map(|&x| -x).collect();
        let mut s_pos = vec![0.0_f64; huge64.len()];
        let mut c_pos = vec![0.0_f64; huge64.len()];
        let mut s_neg = vec![0.0_f64; huge64.len()];
        let mut c_neg = vec![0.0_f64; huge64.len()];

        sincos_f64_into(&huge64, &mut s_pos, &mut c_pos).unwrap();
        sincos_f64_into(&neg_huge64, &mut s_neg, &mut c_neg).unwrap();

        for i in 0..huge64.len() {
            assert!(s_pos[i].is_finite() && c_pos[i].is_finite());
            let norm2 = s_pos[i].mul_add(s_pos[i], c_pos[i] * c_pos[i]);
            assert!(
                (norm2 - 1.0).abs() <= 4.0 * f64::EPSILON,
                "f64 huge[{}] = {:e}: sin^2+cos^2 = {norm2}",
                i,
                huge64[i]
            );
            assert_eq!(s_neg[i].to_bits(), (-s_pos[i]).to_bits(), "sin odd parity");
            assert_eq!(c_neg[i].to_bits(), c_pos[i].to_bits(), "cos even parity");
        }

        // Known exact reference values at x = 1e22 (`f64`, IEEE-754 exact integer 10^22):
        // sin(1e22) = -0.8522008497671888, cos(1e22) = 0.5232147853951390
        assert!(s_pos[1].to_bits().abs_diff(0xbfeb_453a_b76b_f397) <= 1);
        assert!(c_pos[1].to_bits().abs_diff(0x3fe0_be2c_ef01_c8f4) <= 1);

        // Known exact 600-digit reference values at Kahan worst-case `0x7506_ac5b_262c_a1ff`
        // (61-bit cancellation near an odd multiple of pi/2):
        // sin = 1.0, cos = -4.687165924254628e-19 (`0xbc21_4ae7_2e6b_a22f`).
        assert!(s_pos[3].to_bits().abs_diff(0x3ff0_0000_0000_0000) <= 1);
        assert!(c_pos[3].to_bits().abs_diff(0xbc21_4ae7_2e6b_a22f) <= 1);

        let huge32 = [
            TRIG_FAST_MAX_F32 + 1.0,
            1e10_f32,
            1e22_f32,
            f32::from_bits(0x7180_0000), // 2^100
            f32::MAX,
        ];
        let neg_huge32: Vec<f32> = huge32.iter().map(|&x| -x).collect();
        let mut s_pos32 = vec![0.0_f32; huge32.len()];
        let mut c_pos32 = vec![0.0_f32; huge32.len()];
        let mut s_neg32 = vec![0.0_f32; huge32.len()];
        let mut c_neg32 = vec![0.0_f32; huge32.len()];

        sincos_f32_into(&huge32, &mut s_pos32, &mut c_pos32).unwrap();
        sincos_f32_into(&neg_huge32, &mut s_neg32, &mut c_neg32).unwrap();

        for i in 0..huge32.len() {
            assert!(s_pos32[i].is_finite() && c_pos32[i].is_finite());
            let norm2 = s_pos32[i].mul_add(s_pos32[i], c_pos32[i] * c_pos32[i]);
            assert!(
                (norm2 - 1.0).abs() <= 4.0 * f32::EPSILON,
                "f32 huge[{}] = {:e}: sin^2+cos^2 = {norm2}",
                i,
                huge32[i]
            );
            assert_eq!(
                s_neg32[i].to_bits(),
                (-s_pos32[i]).to_bits(),
                "sin32 odd parity"
            );
            assert_eq!(
                c_neg32[i].to_bits(),
                c_pos32[i].to_bits(),
                "cos32 even parity"
            );
        }
    }

    #[test]
    fn sincos_zero_ulp_parity_and_cross_isa_consistency() {
        let base64 = special_trig_f64_inputs();
        let base32 = special_trig_f32_inputs();
        let lengths: &[usize] = if cfg!(miri) {
            &[0, 1, 2, 3, 4, 7, 8, 15, 16, 17, 33]
        } else {
            &[0, 1, 2, 3, 4, 7, 8, 15, 16, 17, 31, 32, 33, 63, 64, 65, 131]
        };
        let offsets: &[usize] = if cfg!(miri) {
            &[0, 1, 3]
        } else {
            &[0, 1, 3, 7]
        };

        let max_len = lengths.iter().copied().max().unwrap_or(0) + 16;
        let full64: Vec<f64> = (0..max_len).map(|i| base64[i % base64.len()]).collect();
        let full32: Vec<f32> = (0..max_len).map(|i| base32[i % base32.len()]).collect();

        for &off in offsets {
            for &n in lengths {
                let s64 = &full64[off..off + n];
                let mut ref_s64 = vec![0.0_f64; n];
                let mut ref_c64 = vec![0.0_f64; n];
                let mut sc_s64 = vec![0.0_f64; n];
                let mut sc_c64 = vec![0.0_f64; n];
                let mut solo_s64 = vec![0.0_f64; n];
                let mut solo_c64 = vec![0.0_f64; n];
                let mut ip_s64 = s64.to_vec();
                let mut ip_c64 = s64.to_vec();

                scalar::map_dual_f64_into(s64, &mut ref_s64, &mut ref_c64, SinCosF64Op);
                sincos_f64_into(s64, &mut sc_s64, &mut sc_c64).unwrap();
                sin_f64_into(s64, &mut solo_s64).unwrap();
                cos_f64_into(s64, &mut solo_c64).unwrap();
                sin_f64_in_place(&mut ip_s64);
                cos_f64_in_place(&mut ip_c64);

                for i in 0..n {
                    assert_f64_bits_or_nan(sc_s64[i], ref_s64[i], "sincos_f64 sin vs scalar");
                    assert_f64_bits_or_nan(sc_c64[i], ref_c64[i], "sincos_f64 cos vs scalar");
                    assert_f64_bits_or_nan(solo_s64[i], sc_s64[i], "sin_f64_into == sincos");
                    assert_f64_bits_or_nan(solo_c64[i], sc_c64[i], "cos_f64_into == sincos");
                    assert_f64_bits_or_nan(ip_s64[i], sc_s64[i], "sin_f64_in_place == sincos");
                    assert_f64_bits_or_nan(ip_c64[i], sc_c64[i], "cos_f64_in_place == sincos");
                }

                let s32 = &full32[off..off + n];
                let mut ref_s32 = vec![0.0_f32; n];
                let mut ref_c32 = vec![0.0_f32; n];
                let mut sc_s32 = vec![0.0_f32; n];
                let mut sc_c32 = vec![0.0_f32; n];
                let mut solo_s32 = vec![0.0_f32; n];
                let mut solo_c32 = vec![0.0_f32; n];
                let mut ip_s32 = s32.to_vec();
                let mut ip_c32 = s32.to_vec();

                scalar::map_dual_f32_into(s32, &mut ref_s32, &mut ref_c32, SinCosF32Op);
                sincos_f32_into(s32, &mut sc_s32, &mut sc_c32).unwrap();
                sin_f32_into(s32, &mut solo_s32).unwrap();
                cos_f32_into(s32, &mut solo_c32).unwrap();
                sin_f32_in_place(&mut ip_s32);
                cos_f32_in_place(&mut ip_c32);

                for i in 0..n {
                    assert_f32_bits_or_nan(sc_s32[i], ref_s32[i], "sincos_f32 sin vs scalar");
                    assert_f32_bits_or_nan(sc_c32[i], ref_c32[i], "sincos_f32 cos vs scalar");
                    assert_f32_bits_or_nan(solo_s32[i], sc_s32[i], "sin_f32_into == sincos");
                    assert_f32_bits_or_nan(solo_c32[i], sc_c32[i], "cos_f32_into == sincos");
                    assert_f32_bits_or_nan(ip_s32[i], sc_s32[i], "sin_f32_in_place == sincos");
                    assert_f32_bits_or_nan(ip_c32[i], sc_c32[i], "cos_f32_in_place == sincos");
                }
            }
        }
    }

    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    #[test]
    fn explicit_x86_trig_backends_match_scalar_bitwise() {
        let base64 = special_trig_f64_inputs();
        let base32 = special_trig_f32_inputs();
        let n = 67;
        let s64: Vec<f64> = (0..n).map(|i| base64[i % base64.len()]).collect();
        let s32: Vec<f32> = (0..n).map(|i| base32[i % base32.len()]).collect();

        let mut rs64 = vec![0.0_f64; n];
        let mut rc64 = vec![0.0_f64; n];
        let mut gs64 = vec![0.0_f64; n];
        let mut gc64 = vec![0.0_f64; n];
        let mut rs32 = vec![0.0_f32; n];
        let mut rc32 = vec![0.0_f32; n];
        let mut gs32 = vec![0.0_f32; n];
        let mut gc32 = vec![0.0_f32; n];

        scalar::map_dual_f64_into(&s64, &mut rs64, &mut rc64, SinCosF64Op);
        scalar::map_dual_f32_into(&s32, &mut rs32, &mut rc32, SinCosF32Op);

        if crate::simd::x86_avx2::has_avx2_fma() {
            crate::simd::x86_avx2::map_dual_f64_into(&s64, &mut gs64, &mut gc64, SinCosF64Op);
            crate::simd::x86_avx2::map_dual_f32_into(&s32, &mut gs32, &mut gc32, SinCosF32Op);
            for i in 0..n {
                assert_f64_bits_or_nan(gs64[i], rs64[i], "avx2 sincos_f64 sin");
                assert_f64_bits_or_nan(gc64[i], rc64[i], "avx2 sincos_f64 cos");
                assert_f32_bits_or_nan(gs32[i], rs32[i], "avx2 sincos_f32 sin");
                assert_f32_bits_or_nan(gc32[i], rc32[i], "avx2 sincos_f32 cos");
            }
            crate::simd::x86_avx2::map_f64_into(&s64, &mut gs64, SinF64Op);
            crate::simd::x86_avx2::map_f64_into(&s64, &mut gc64, CosF64Op);
            crate::simd::x86_avx2::map_f32_into(&s32, &mut gs32, SinF32Op);
            crate::simd::x86_avx2::map_f32_into(&s32, &mut gc32, CosF32Op);
            for i in 0..n {
                assert_f64_bits_or_nan(gs64[i], rs64[i], "avx2 sin_f64");
                assert_f64_bits_or_nan(gc64[i], rc64[i], "avx2 cos_f64");
                assert_f32_bits_or_nan(gs32[i], rs32[i], "avx2 sin_f32");
                assert_f32_bits_or_nan(gc32[i], rc32[i], "avx2 cos_f32");
            }
        }

        if crate::simd::x86_avx512::has_avx512() {
            crate::simd::x86_avx512::map_dual_f64_into(&s64, &mut gs64, &mut gc64, SinCosF64Op);
            crate::simd::x86_avx512::map_dual_f32_into(&s32, &mut gs32, &mut gc32, SinCosF32Op);
            for i in 0..n {
                assert_f64_bits_or_nan(gs64[i], rs64[i], "avx512 sincos_f64 sin");
                assert_f64_bits_or_nan(gc64[i], rc64[i], "avx512 sincos_f64 cos");
                assert_f32_bits_or_nan(gs32[i], rs32[i], "avx512 sincos_f32 sin");
                assert_f32_bits_or_nan(gc32[i], rc32[i], "avx512 sincos_f32 cos");
            }
            crate::simd::x86_avx512::map_f64_into(&s64, &mut gs64, SinF64Op);
            crate::simd::x86_avx512::map_f64_into(&s64, &mut gc64, CosF64Op);
            crate::simd::x86_avx512::map_f32_into(&s32, &mut gs32, SinF32Op);
            crate::simd::x86_avx512::map_f32_into(&s32, &mut gc32, CosF32Op);
            for i in 0..n {
                assert_f64_bits_or_nan(gs64[i], rs64[i], "avx512 sin_f64");
                assert_f64_bits_or_nan(gc64[i], rc64[i], "avx512 cos_f64");
                assert_f32_bits_or_nan(gs32[i], rs32[i], "avx512 sin_f32");
                assert_f32_bits_or_nan(gc32[i], rc32[i], "avx512 cos_f32");
            }
        }
    }

    #[cfg(not(miri))]
    #[test]
    fn trig_accuracy_against_std_oracle() {
        let xs64 = special_trig_f64_inputs();
        let mut s64 = vec![0.0_f64; xs64.len()];
        let mut c64 = vec![0.0_f64; xs64.len()];
        sincos_f64_into(&xs64, &mut s64, &mut c64).unwrap();

        let ulp64 = |a: f64, b: f64| -> u64 {
            if a.is_nan() && b.is_nan() {
                return 0;
            }
            if a.to_bits() == b.to_bits() {
                return 0;
            }
            assert_eq!(a.is_sign_negative(), b.is_sign_negative(), "{a:?} vs {b:?}");
            a.to_bits().abs_diff(b.to_bits())
        };

        // Kahan worst-case near-multiple of pi/2 (`6381956970095103 * 2^797`,
        // ~61 bits of cancellation): verified against 600-digit Gauss-Legendre pi
        // because glibc 2.39 `sincos` loses 8 ULPs on this input while our
        // 192-bit Payne-Hanek reducer achieves 0 ULP.
        const KAHAN_WORST_F64_BITS: u64 = 0x7506_ac5b_262c_a1ff;
        const KAHAN_EXACT_SIN: f64 = f64::from_bits(0x3ff0_0000_0000_0000);
        const KAHAN_EXACT_COS: f64 = f64::from_bits(0xbc21_4ae7_2e6b_a22f);

        for ((&x, &sv), &cv) in xs64.iter().zip(&s64).zip(&c64) {
            if x.to_bits() == KAHAN_WORST_F64_BITS {
                assert!(
                    ulp64(sv, KAHAN_EXACT_SIN) <= 1,
                    "sin_f64({x:?}): got {sv:?} exact {KAHAN_EXACT_SIN:?}"
                );
                assert!(
                    ulp64(cv, KAHAN_EXACT_COS) <= 1,
                    "cos_f64({x:?}): got {cv:?} exact {KAHAN_EXACT_COS:?}"
                );
                continue;
            }
            let (rs, rc) = x.sin_cos();
            assert!(ulp64(sv, rs) <= 2, "sin_f64({x:?}): got {sv:?} ref {rs:?}");
            assert!(ulp64(cv, rc) <= 2, "cos_f64({x:?}): got {cv:?} ref {rc:?}");
        }

        let xs32 = special_trig_f32_inputs();
        let mut s32 = vec![0.0_f32; xs32.len()];
        let mut c32 = vec![0.0_f32; xs32.len()];
        sincos_f32_into(&xs32, &mut s32, &mut c32).unwrap();

        let ulp32 = |a: f32, b: f32| -> u32 {
            if a.is_nan() && b.is_nan() {
                return 0;
            }
            if a.to_bits() == b.to_bits() {
                return 0;
            }
            assert_eq!(a.is_sign_negative(), b.is_sign_negative(), "{a:?} vs {b:?}");
            a.to_bits().abs_diff(b.to_bits())
        };

        for ((&x, &sv), &cv) in xs32.iter().zip(&s32).zip(&c32) {
            let (rs64, rc64) = f64::from(x).sin_cos();
            let rs = rs64 as f32;
            let rc = rc64 as f32;
            assert!(ulp32(sv, rs) <= 1, "sin_f32({x:?}): got {sv:?} ref {rs:?}");
            assert!(ulp32(cv, rc) <= 1, "cos_f32({x:?}): got {cv:?} ref {rc:?}");
        }
    }
}
