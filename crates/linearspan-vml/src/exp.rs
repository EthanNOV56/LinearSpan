//! Vectorized `exp` and `expm1` kernels (`f64` & `f32`) certified `< 1.0 ULP`.
//!
//! Written once generically over the private [`SimdFloat`] trait using a 16-entry Tang
//! $2^{j/16} = T_{\mathrm{hi}}[j] + T_{\mathrm{lo}}[j]$ in-register split table, exact
//! Cody–Waite $\ln(2)/16$ range reduction, shared degree-7 (`f64`) / degree-4 (`f32`) minimax
//! polynomials, unsigned-shift two-factor $2^k$ split scaling, and 2-stream lockstep
//! `eval_pair` scheduling on 32-register ISAs (`0`-ULP cross-ISA bitwise parity).

use crate::error::{Result, check_len};
use crate::simd::{
    Exp16Table, SimdFloat, UnaryF32Op, UnaryF64Op, dispatch_f32_in_place, dispatch_f32_into,
    dispatch_f64_in_place, dispatch_f64_into,
};

// --- Certified binary64 constants (`from_bits` avoids lossy float literals) ---

const EXP_F64_MAX: f64 = f64::from_bits(0x4086_2e42_fefa_39ef);
const EXP_F64_MIN: f64 = f64::from_bits(0xc087_4910_d52d_3051);
const EXPM1_F64_SAT: f64 = f64::from_bits(0xc042_b708_8723_20e1);
const INV_LN2_16_F64: f64 = f64::from_bits(0x4037_1547_652b_82fe);
const LN2_16_HI_F64: f64 = f64::from_bits(0x3fa6_2e42_fefa_0000);
const NEG_LN2_16_LO_F64: f64 = f64::from_bits(0xbd3c_f79a_bc9e_3b3a);
pub(crate) const RNE_SHIFT_F64_BITS: u64 = 0x4338_0000_0000_0000;
pub(crate) const RNE_SHIFT_F64: f64 = f64::from_bits(RNE_SHIFT_F64_BITS);
const BIAS_F64: u64 = 1023;

const EC3_F64: f64 = f64::from_bits(0x3fc5_5555_5555_5559);
const EC4_F64: f64 = f64::from_bits(0x3fa5_5555_554a_d4f0);
const EC5_F64: f64 = f64::from_bits(0x3f81_1111_1108_fa87);
const EC6_F64: f64 = f64::from_bits(0x3f56_c181_f3b4_facb);
const EC7_F64: f64 = f64::from_bits(0x3f2a_01b8_8a1a_2f1b);

pub(crate) static EXP2_16_F64: Exp16Table<f64> = Exp16Table::<f64>::from_bits([
    (0x3ff0_0000_0000_0000, 0x0000_0000_0000_0000),
    (0x3ff0_b558_6cf9_890f, 0x3c98_a62e_4adc_610b),
    (0x3ff1_72b8_3c7d_517b, 0xbc81_9041_b9d7_8a76),
    (0x3ff2_387a_6e75_6238, 0x3c99_b07e_b6c7_0573),
    (0x3ff3_06fe_0a31_b715, 0x3c86_f46a_d231_82e4),
    (0x3ff3_dea6_4c12_3422, 0x3c8a_da09_11f0_9ebc),
    (0x3ff4_bfda_d536_2a27, 0x3c7d_4397_afec_42e2),
    (0x3ff5_ab07_dd48_5429, 0x3c96_324c_0546_47ad),
    (0x3ff6_a09e_667f_3bcd, 0xbc9b_dd34_13b2_6456),
    (0x3ff7_a114_73eb_0187, 0xbc84_1577_ee04_992f),
    (0x3ff8_ace5_422a_a0db, 0x3c96_e9f1_5686_4b27),
    (0x3ff9_c491_82a3_f090, 0x3c7c_7c46_b071_f2be),
    (0x3ffa_e89f_995a_d3ad, 0x3c97_a1cd_345d_cc81),
    (0x3ffc_199b_dd85_529c, 0x3c81_1065_8950_48dd),
    (0x3ffd_5818_dcfb_a487, 0x3c82_ed02_d75b_3707),
    (0x3ffe_a4af_a2a4_90da, 0xbc9e_9c23_179c_2893),
]);

// --- Certified binary32 constants ---

const EXP_F32_MAX: f32 = f32::from_bits(0x42b1_7217);
const EXP_F32_MIN: f32 = f32::from_bits(0xc2cf_f1b4);
const EXPM1_F32_SAT: f32 = f32::from_bits(0xc18a_a122);
const INV_LN2_16_F32: f32 = f32::from_bits(0x41b8_aa3b);
const LN2_16_HI_F32: f32 = f32::from_bits(0x3d31_7000);
const NEG_LN2_16_LO_F32: f32 = f32::from_bits(0xb605_fdf4);
pub(crate) const RNE_SHIFT_F32_BITS: u32 = 0x4b40_0000;
pub(crate) const RNE_SHIFT_F32: f32 = f32::from_bits(RNE_SHIFT_F32_BITS);
const BIAS_F32: u32 = 127;

const EC3_F32: f32 = f32::from_bits(0x3e2a_ab84);
const EC4_F32: f32 = f32::from_bits(0x3d2a_ab5a);

pub(crate) static EXP2_16_F32: Exp16Table<f32> = Exp16Table::<f32>::from_bits([
    (0x3f80_0000, 0x0000_0000),
    (0x3f85_aac3, 0x334f_9891),
    (0x3f8b_95c2, 0xb260_aba1),
    (0x3f91_c3d3, 0x3367_5624),
    (0x3f98_37f0, 0x3323_1b71),
    (0x3f9e_f532, 0x3341_2342),
    (0x3fa5_fed7, 0xb32c_9d5e),
    (0x3fad_583f, 0xb22d_eaf6),
    (0x3fb5_04f3, 0x32cf_e77a),
    (0x3fbd_08a4, 0xb341_4fe8),
    (0x3fc5_672a, 0x320a_a837),
    (0x3fce_248c, 0x3228_fc24),
    (0x3fd7_44fd, 0xb2d4_a58a),
    (0x3fe0_ccdf, 0xb21e_ab59),
    (0x3fea_c0c7, 0xb241_16de),
    (0x3ff5_257d, 0x3229_2436),
]);

#[derive(Clone, Copy)]
pub(crate) struct ExpF64Op;

#[derive(Clone, Copy)]
pub(crate) struct ExpF32Op;

#[derive(Clone, Copy)]
pub(crate) struct Expm1F64Op;

#[derive(Clone, Copy)]
pub(crate) struct Expm1F32Op;

impl UnaryF64Op for ExpF64Op {
    #[inline(always)]
    fn eval<V: SimdFloat<Scalar = f64, ScalarBits = u64>>(self, x: V) -> V {
        exp_f64_vec(x)
    }

    #[inline(always)]
    fn eval_pair<V: SimdFloat<Scalar = f64, ScalarBits = u64>>(self, x0: V, x1: V) -> (V, V) {
        if V::HAS_32_REGS {
            exp_f64_pair(x0, x1)
        } else {
            (exp_f64_vec(x0), exp_f64_vec(x1))
        }
    }
}

impl UnaryF32Op for ExpF32Op {
    #[inline(always)]
    fn eval<V: SimdFloat<Scalar = f32, ScalarBits = u32>>(self, x: V) -> V {
        exp_f32_vec(x)
    }

    #[inline(always)]
    fn eval_pair<V: SimdFloat<Scalar = f32, ScalarBits = u32>>(self, x0: V, x1: V) -> (V, V) {
        if V::HAS_32_REGS {
            exp_f32_pair(x0, x1)
        } else {
            (exp_f32_vec(x0), exp_f32_vec(x1))
        }
    }
}

impl UnaryF64Op for Expm1F64Op {
    #[inline(always)]
    fn eval<V: SimdFloat<Scalar = f64, ScalarBits = u64>>(self, x: V) -> V {
        expm1_f64_vec(x)
    }

    #[inline(always)]
    fn eval_pair<V: SimdFloat<Scalar = f64, ScalarBits = u64>>(self, x0: V, x1: V) -> (V, V) {
        if V::HAS_32_REGS {
            expm1_f64_pair(x0, x1)
        } else {
            (expm1_f64_vec(x0), expm1_f64_vec(x1))
        }
    }
}

impl UnaryF32Op for Expm1F32Op {
    #[inline(always)]
    fn eval<V: SimdFloat<Scalar = f32, ScalarBits = u32>>(self, x: V) -> V {
        expm1_f32_vec(x)
    }

    #[inline(always)]
    fn eval_pair<V: SimdFloat<Scalar = f32, ScalarBits = u32>>(self, x0: V, x1: V) -> (V, V) {
        if V::HAS_32_REGS {
            expm1_f32_pair(x0, x1)
        } else {
            (expm1_f32_vec(x0), expm1_f32_vec(x1))
        }
    }
}

#[inline(always)]
pub(crate) fn exp_poly_f64<V: SimdFloat<Scalar = f64, ScalarBits = u64>>(r: V, r2: V) -> V {
    let r4 = r2.mul(r2);
    r.fmadd(
        r4.fmadd(
            V::splat(EC7_F64),
            r2.fmadd(
                r.fmadd(V::splat(EC6_F64), V::splat(EC5_F64)),
                r.fmadd(V::splat(EC4_F64), V::splat(EC3_F64)),
            ),
        ),
        V::splat(0.5),
    )
}

#[inline(always)]
pub(crate) fn exp_poly_f32<V: SimdFloat<Scalar = f32, ScalarBits = u32>>(r: V) -> V {
    r.fmadd(r.fmadd(V::splat(EC4_F32), V::splat(EC3_F32)), V::splat(0.5))
}

#[inline(always)]
pub(crate) fn scale_pow2_f64<V: SimdFloat<Scalar = f64, ScalarBits = u64>>(
    y: V,
    k_shl4: V::Bits,
) -> V {
    let sum_b = V::bits_shr_u4(V::bits_add(k_shl4, V::splat_bits(32 * BIAS_F64)));
    let b1 = V::bits_shr_u1(sum_b);
    let b2 = V::bits_sub(sum_b, b1);
    let scale1 = V::from_bits(V::bits_shl_mant(b1));
    let scale2 = V::from_bits(V::bits_shl_mant(b2));
    y.mul(scale1).mul(scale2)
}

#[inline(always)]
pub(crate) fn scale_pow2_f32<V: SimdFloat<Scalar = f32, ScalarBits = u32>>(
    y: V,
    k_shl4: V::Bits,
) -> V {
    let sum_b = V::bits_shr_u4(V::bits_add(k_shl4, V::splat_bits(32 * BIAS_F32)));
    let b1 = V::bits_shr_u1(sum_b);
    let b2 = V::bits_sub(sum_b, b1);
    let scale1 = V::from_bits(V::bits_shl_mant(b1));
    let scale2 = V::from_bits(V::bits_shl_mant(b2));
    y.mul(scale1).mul(scale2)
}

#[inline(always)]
fn exp_f64_vec<V: SimdFloat<Scalar = f64, ScalarBits = u64>>(x: V) -> V {
    let zero = V::splat(0.0);
    let nan = x.is_nan();
    let over = x.cmp_gt(V::splat(EXP_F64_MAX));
    let under = x.cmp_lt(V::splat(EXP_F64_MIN));
    let special = V::mask_or(nan, V::mask_or(over, under));
    let xc = V::select(special, zero, x);

    let rne = V::splat(RNE_SHIFT_F64);
    let z = xc.fmadd(V::splat(INV_LN2_16_F64), rne);
    let n_bits = V::bits_sub(z.to_bits(), V::splat_bits(RNE_SHIFT_F64_BITS));
    let nf = z.sub(rne);
    let j = V::bits_and(n_bits, V::splat_bits(15));
    let k_shl4 = V::bits_sub(n_bits, j);

    let r_hi = nf.fnmadd(V::splat(LN2_16_HI_F64), xc);
    let r_lo = nf.mul(V::splat(NEG_LN2_16_LO_F64));
    let r = r_hi.add(r_lo);
    let (t_hi, t_lo) = V::lookup_exp_16(&EXP2_16_F64, j);

    let r2 = r.mul(r);
    let p = exp_poly_f64(r, r2);
    let q = r_hi.add(r2.fmadd(p, r_lo));
    let y = t_hi.add(t_hi.fmadd(q, t_lo));
    let scaled = scale_pow2_f64(y, k_shl4);

    V::select(
        nan,
        x.add(x),
        V::select(
            over,
            V::splat(f64::INFINITY),
            V::select(under, zero, scaled),
        ),
    )
}

#[inline(always)]
fn exp_f64_pair<V: SimdFloat<Scalar = f64, ScalarBits = u64>>(x0: V, x1: V) -> (V, V) {
    let zero = V::splat(0.0);
    let max = V::splat(EXP_F64_MAX);
    let min = V::splat(EXP_F64_MIN);
    let nan0 = x0.is_nan();
    let nan1 = x1.is_nan();
    let over0 = x0.cmp_gt(max);
    let over1 = x1.cmp_gt(max);
    let under0 = x0.cmp_lt(min);
    let under1 = x1.cmp_lt(min);
    let xc0 = V::select(V::mask_or(nan0, V::mask_or(over0, under0)), zero, x0);
    let xc1 = V::select(V::mask_or(nan1, V::mask_or(over1, under1)), zero, x1);

    let rne = V::splat(RNE_SHIFT_F64);
    let inv = V::splat(INV_LN2_16_F64);
    let rne_bits = V::splat_bits(RNE_SHIFT_F64_BITS);
    let mask15 = V::splat_bits(15);
    let z0 = xc0.fmadd(inv, rne);
    let z1 = xc1.fmadd(inv, rne);
    let n0 = V::bits_sub(z0.to_bits(), rne_bits);
    let n1 = V::bits_sub(z1.to_bits(), rne_bits);
    let nf0 = z0.sub(rne);
    let nf1 = z1.sub(rne);
    let j0 = V::bits_and(n0, mask15);
    let j1 = V::bits_and(n1, mask15);
    let k_shl4_0 = V::bits_sub(n0, j0);
    let k_shl4_1 = V::bits_sub(n1, j1);

    let ln_hi = V::splat(LN2_16_HI_F64);
    let neg_ln_lo = V::splat(NEG_LN2_16_LO_F64);
    let r_hi0 = nf0.fnmadd(ln_hi, xc0);
    let r_hi1 = nf1.fnmadd(ln_hi, xc1);
    let r_lo0 = nf0.mul(neg_ln_lo);
    let r_lo1 = nf1.mul(neg_ln_lo);
    let r0 = r_hi0.add(r_lo0);
    let r1 = r_hi1.add(r_lo1);
    let (t_hi0, t_lo0) = V::lookup_exp_16(&EXP2_16_F64, j0);
    let (t_hi1, t_lo1) = V::lookup_exp_16(&EXP2_16_F64, j1);

    let r2_0 = r0.mul(r0);
    let r2_1 = r1.mul(r1);
    let r4_0 = r2_0.mul(r2_0);
    let r4_1 = r2_1.mul(r2_1);
    let p43_0 = r0.fmadd(V::splat(EC4_F64), V::splat(EC3_F64));
    let p43_1 = r1.fmadd(V::splat(EC4_F64), V::splat(EC3_F64));
    let p65_0 = r0.fmadd(V::splat(EC6_F64), V::splat(EC5_F64));
    let p65_1 = r1.fmadd(V::splat(EC6_F64), V::splat(EC5_F64));
    let p36_0 = r2_0.fmadd(p65_0, p43_0);
    let p36_1 = r2_1.fmadd(p65_1, p43_1);
    let p37_0 = r4_0.fmadd(V::splat(EC7_F64), p36_0);
    let p37_1 = r4_1.fmadd(V::splat(EC7_F64), p36_1);
    let half = V::splat(0.5);
    let p0 = r0.fmadd(p37_0, half);
    let p1 = r1.fmadd(p37_1, half);

    let q0 = r_hi0.add(r2_0.fmadd(p0, r_lo0));
    let q1 = r_hi1.add(r2_1.fmadd(p1, r_lo1));
    let y0 = t_hi0.add(t_hi0.fmadd(q0, t_lo0));
    let y1 = t_hi1.add(t_hi1.fmadd(q1, t_lo1));
    let scaled0 = scale_pow2_f64(y0, k_shl4_0);
    let scaled1 = scale_pow2_f64(y1, k_shl4_1);

    let inf = V::splat(f64::INFINITY);
    let out0 = V::select(
        nan0,
        x0.add(x0),
        V::select(over0, inf, V::select(under0, zero, scaled0)),
    );
    let out1 = V::select(
        nan1,
        x1.add(x1),
        V::select(over1, inf, V::select(under1, zero, scaled1)),
    );
    (out0, out1)
}

#[inline(always)]
fn exp_f32_vec<V: SimdFloat<Scalar = f32, ScalarBits = u32>>(x: V) -> V {
    let zero = V::splat(0.0);
    let nan = x.is_nan();
    let over = x.cmp_gt(V::splat(EXP_F32_MAX));
    let under = x.cmp_lt(V::splat(EXP_F32_MIN));
    let special = V::mask_or(nan, V::mask_or(over, under));
    let xc = V::select(special, zero, x);

    let rne = V::splat(RNE_SHIFT_F32);
    let z = xc.fmadd(V::splat(INV_LN2_16_F32), rne);
    let n_bits = V::bits_sub(z.to_bits(), V::splat_bits(RNE_SHIFT_F32_BITS));
    let nf = z.sub(rne);
    let j = V::bits_and(n_bits, V::splat_bits(15));
    let k_shl4 = V::bits_sub(n_bits, j);

    let r_hi = nf.fnmadd(V::splat(LN2_16_HI_F32), xc);
    let r_lo = nf.mul(V::splat(NEG_LN2_16_LO_F32));
    let r = r_hi.add(r_lo);
    let (t_hi, t_lo) = V::lookup_exp_16(&EXP2_16_F32, j);

    let r2 = r.mul(r);
    let p = exp_poly_f32(r);
    let q = r_hi.add(r2.fmadd(p, r_lo));
    let y = t_hi.add(t_hi.fmadd(q, t_lo));
    let scaled = scale_pow2_f32(y, k_shl4);

    V::select(
        nan,
        x.add(x),
        V::select(
            over,
            V::splat(f32::INFINITY),
            V::select(under, zero, scaled),
        ),
    )
}

#[inline(always)]
fn exp_f32_pair<V: SimdFloat<Scalar = f32, ScalarBits = u32>>(x0: V, x1: V) -> (V, V) {
    let zero = V::splat(0.0);
    let max = V::splat(EXP_F32_MAX);
    let min = V::splat(EXP_F32_MIN);
    let nan0 = x0.is_nan();
    let nan1 = x1.is_nan();
    let over0 = x0.cmp_gt(max);
    let over1 = x1.cmp_gt(max);
    let under0 = x0.cmp_lt(min);
    let under1 = x1.cmp_lt(min);
    let xc0 = V::select(V::mask_or(nan0, V::mask_or(over0, under0)), zero, x0);
    let xc1 = V::select(V::mask_or(nan1, V::mask_or(over1, under1)), zero, x1);

    let rne = V::splat(RNE_SHIFT_F32);
    let inv = V::splat(INV_LN2_16_F32);
    let rne_bits = V::splat_bits(RNE_SHIFT_F32_BITS);
    let mask15 = V::splat_bits(15);
    let z0 = xc0.fmadd(inv, rne);
    let z1 = xc1.fmadd(inv, rne);
    let n0 = V::bits_sub(z0.to_bits(), rne_bits);
    let n1 = V::bits_sub(z1.to_bits(), rne_bits);
    let nf0 = z0.sub(rne);
    let nf1 = z1.sub(rne);
    let j0 = V::bits_and(n0, mask15);
    let j1 = V::bits_and(n1, mask15);
    let k_shl4_0 = V::bits_sub(n0, j0);
    let k_shl4_1 = V::bits_sub(n1, j1);

    let ln_hi = V::splat(LN2_16_HI_F32);
    let neg_ln_lo = V::splat(NEG_LN2_16_LO_F32);
    let r_hi0 = nf0.fnmadd(ln_hi, xc0);
    let r_hi1 = nf1.fnmadd(ln_hi, xc1);
    let r_lo0 = nf0.mul(neg_ln_lo);
    let r_lo1 = nf1.mul(neg_ln_lo);
    let r0 = r_hi0.add(r_lo0);
    let r1 = r_hi1.add(r_lo1);
    let (t_hi0, t_lo0) = V::lookup_exp_16(&EXP2_16_F32, j0);
    let (t_hi1, t_lo1) = V::lookup_exp_16(&EXP2_16_F32, j1);

    let r2_0 = r0.mul(r0);
    let r2_1 = r1.mul(r1);
    let p43_0 = r0.fmadd(V::splat(EC4_F32), V::splat(EC3_F32));
    let p43_1 = r1.fmadd(V::splat(EC4_F32), V::splat(EC3_F32));
    let half = V::splat(0.5);
    let p0 = r0.fmadd(p43_0, half);
    let p1 = r1.fmadd(p43_1, half);

    let q0 = r_hi0.add(r2_0.fmadd(p0, r_lo0));
    let q1 = r_hi1.add(r2_1.fmadd(p1, r_lo1));
    let y0 = t_hi0.add(t_hi0.fmadd(q0, t_lo0));
    let y1 = t_hi1.add(t_hi1.fmadd(q1, t_lo1));
    let scaled0 = scale_pow2_f32(y0, k_shl4_0);
    let scaled1 = scale_pow2_f32(y1, k_shl4_1);

    let inf = V::splat(f32::INFINITY);
    let out0 = V::select(
        nan0,
        x0.add(x0),
        V::select(over0, inf, V::select(under0, zero, scaled0)),
    );
    let out1 = V::select(
        nan1,
        x1.add(x1),
        V::select(over1, inf, V::select(under1, zero, scaled1)),
    );
    (out0, out1)
}

#[inline(always)]
fn expm1_f64_vec<V: SimdFloat<Scalar = f64, ScalarBits = u64>>(x: V) -> V {
    let zero = V::splat(0.0);
    let one = V::splat(1.0);
    let zero_or_nan = V::mask_or(x.cmp_eq(zero), x.is_nan());
    let over = x.cmp_gt(V::splat(EXP_F64_MAX));
    let under = x.cmp_lt(V::splat(EXPM1_F64_SAT));
    let special = V::mask_or(zero_or_nan, V::mask_or(over, under));
    let xc = V::select(special, zero, x);

    let rne = V::splat(RNE_SHIFT_F64);
    let z = xc.fmadd(V::splat(INV_LN2_16_F64), rne);
    let n_bits = V::bits_sub(z.to_bits(), V::splat_bits(RNE_SHIFT_F64_BITS));
    let nf = z.sub(rne);
    let j = V::bits_and(n_bits, V::splat_bits(15));
    let k_shl4 = V::bits_sub(n_bits, j);

    let r_hi = nf.fnmadd(V::splat(LN2_16_HI_F64), xc);
    let r_lo = nf.mul(V::splat(NEG_LN2_16_LO_F64));
    let r = r_hi.add(r_lo);
    let (t_hi, t_lo) = V::lookup_exp_16(&EXP2_16_F64, j);

    // For `nf > 1024.0` (`k > 64`), `2^-k <= 2^-65 < 2^-12 ULP` of `t_hi`, so zeroing `neg_exp`
    // yields `t = +0.0` cleanly without underflowing `16 * BIAS - k_shl4`.
    let neg_exp = V::select_bits(
        nf.cmp_gt(V::splat(1024.0)),
        V::splat_bits(0),
        V::bits_shr_u4(V::bits_sub(V::splat_bits(16 * BIAS_F64), k_shl4)),
    );
    let t = V::from_bits(V::bits_shl_mant(neg_exp));
    let a = t_hi.sub(t);
    let da = V::select(t.cmp_gt(t_hi), t_hi.sub(a.add(t)), t_hi.sub(a).sub(t));
    let lin_hi = t_hi.mul(r_hi);
    let lin_lo = t_hi.fmadd(r_hi, lin_hi.neg());
    let s = a.add(lin_hi);
    let e1 = lin_hi.sub(s.sub(a));

    let r2 = r.mul(r);
    let p = exp_poly_f64(r, r2);
    let y = s.add(t_hi.fmadd(
        r2.fmadd(p, r_lo),
        t_lo.fmadd(one.add(r), e1.add(da).add(lin_lo)),
    ));
    let scaled = scale_pow2_f64(y, k_shl4);

    V::select(
        zero_or_nan,
        x.add(x),
        V::select(
            over,
            V::splat(f64::INFINITY),
            V::select(under, V::splat(-1.0), scaled),
        ),
    )
}

#[inline(always)]
fn expm1_f64_pair<V: SimdFloat<Scalar = f64, ScalarBits = u64>>(x0: V, x1: V) -> (V, V) {
    let zero = V::splat(0.0);
    let one = V::splat(1.0);
    let max = V::splat(EXP_F64_MAX);
    let sat = V::splat(EXPM1_F64_SAT);
    let zn0 = V::mask_or(x0.cmp_eq(zero), x0.is_nan());
    let zn1 = V::mask_or(x1.cmp_eq(zero), x1.is_nan());
    let over0 = x0.cmp_gt(max);
    let over1 = x1.cmp_gt(max);
    let under0 = x0.cmp_lt(sat);
    let under1 = x1.cmp_lt(sat);
    let xc0 = V::select(V::mask_or(zn0, V::mask_or(over0, under0)), zero, x0);
    let xc1 = V::select(V::mask_or(zn1, V::mask_or(over1, under1)), zero, x1);

    let rne = V::splat(RNE_SHIFT_F64);
    let inv = V::splat(INV_LN2_16_F64);
    let rne_bits = V::splat_bits(RNE_SHIFT_F64_BITS);
    let mask15 = V::splat_bits(15);
    let z0 = xc0.fmadd(inv, rne);
    let z1 = xc1.fmadd(inv, rne);
    let n0 = V::bits_sub(z0.to_bits(), rne_bits);
    let n1 = V::bits_sub(z1.to_bits(), rne_bits);
    let nf0 = z0.sub(rne);
    let nf1 = z1.sub(rne);
    let j0 = V::bits_and(n0, mask15);
    let j1 = V::bits_and(n1, mask15);
    let k_shl4_0 = V::bits_sub(n0, j0);
    let k_shl4_1 = V::bits_sub(n1, j1);

    let ln_hi = V::splat(LN2_16_HI_F64);
    let neg_ln_lo = V::splat(NEG_LN2_16_LO_F64);
    let r_hi0 = nf0.fnmadd(ln_hi, xc0);
    let r_hi1 = nf1.fnmadd(ln_hi, xc1);
    let r_lo0 = nf0.mul(neg_ln_lo);
    let r_lo1 = nf1.mul(neg_ln_lo);
    let r0 = r_hi0.add(r_lo0);
    let r1 = r_hi1.add(r_lo1);
    let (t_hi0, t_lo0) = V::lookup_exp_16(&EXP2_16_F64, j0);
    let (t_hi1, t_lo1) = V::lookup_exp_16(&EXP2_16_F64, j1);

    let bias16 = V::splat_bits(16 * BIAS_F64);
    let zero_bits = V::splat_bits(0);
    let lim = V::splat(1024.0);
    let neg_exp0 = V::select_bits(
        nf0.cmp_gt(lim),
        zero_bits,
        V::bits_shr_u4(V::bits_sub(bias16, k_shl4_0)),
    );
    let neg_exp1 = V::select_bits(
        nf1.cmp_gt(lim),
        zero_bits,
        V::bits_shr_u4(V::bits_sub(bias16, k_shl4_1)),
    );
    let t0 = V::from_bits(V::bits_shl_mant(neg_exp0));
    let t1 = V::from_bits(V::bits_shl_mant(neg_exp1));
    let a0 = t_hi0.sub(t0);
    let a1 = t_hi1.sub(t1);
    let da0 = V::select(
        t0.cmp_gt(t_hi0),
        t_hi0.sub(a0.add(t0)),
        t_hi0.sub(a0).sub(t0),
    );
    let da1 = V::select(
        t1.cmp_gt(t_hi1),
        t_hi1.sub(a1.add(t1)),
        t_hi1.sub(a1).sub(t1),
    );
    let lin_hi0 = t_hi0.mul(r_hi0);
    let lin_hi1 = t_hi1.mul(r_hi1);
    let lin_lo0 = t_hi0.fmadd(r_hi0, lin_hi0.neg());
    let lin_lo1 = t_hi1.fmadd(r_hi1, lin_hi1.neg());
    let s0 = a0.add(lin_hi0);
    let s1 = a1.add(lin_hi1);
    let e1_0 = lin_hi0.sub(s0.sub(a0));
    let e1_1 = lin_hi1.sub(s1.sub(a1));

    let r2_0 = r0.mul(r0);
    let r2_1 = r1.mul(r1);
    let r4_0 = r2_0.mul(r2_0);
    let r4_1 = r2_1.mul(r2_1);
    let p43_0 = r0.fmadd(V::splat(EC4_F64), V::splat(EC3_F64));
    let p43_1 = r1.fmadd(V::splat(EC4_F64), V::splat(EC3_F64));
    let p65_0 = r0.fmadd(V::splat(EC6_F64), V::splat(EC5_F64));
    let p65_1 = r1.fmadd(V::splat(EC6_F64), V::splat(EC5_F64));
    let p36_0 = r2_0.fmadd(p65_0, p43_0);
    let p36_1 = r2_1.fmadd(p65_1, p43_1);
    let p37_0 = r4_0.fmadd(V::splat(EC7_F64), p36_0);
    let p37_1 = r4_1.fmadd(V::splat(EC7_F64), p36_1);
    let half = V::splat(0.5);
    let p0 = r0.fmadd(p37_0, half);
    let p1 = r1.fmadd(p37_1, half);

    let y0 = s0.add(t_hi0.fmadd(
        r2_0.fmadd(p0, r_lo0),
        t_lo0.fmadd(one.add(r0), e1_0.add(da0).add(lin_lo0)),
    ));
    let y1 = s1.add(t_hi1.fmadd(
        r2_1.fmadd(p1, r_lo1),
        t_lo1.fmadd(one.add(r1), e1_1.add(da1).add(lin_lo1)),
    ));
    let scaled0 = scale_pow2_f64(y0, k_shl4_0);
    let scaled1 = scale_pow2_f64(y1, k_shl4_1);

    let inf = V::splat(f64::INFINITY);
    let neg_one = V::splat(-1.0);
    let out0 = V::select(
        zn0,
        x0.add(x0),
        V::select(over0, inf, V::select(under0, neg_one, scaled0)),
    );
    let out1 = V::select(
        zn1,
        x1.add(x1),
        V::select(over1, inf, V::select(under1, neg_one, scaled1)),
    );
    (out0, out1)
}

#[inline(always)]
fn expm1_f32_vec<V: SimdFloat<Scalar = f32, ScalarBits = u32>>(x: V) -> V {
    let zero = V::splat(0.0);
    let one = V::splat(1.0);
    let zero_or_nan = V::mask_or(x.cmp_eq(zero), x.is_nan());
    let over = x.cmp_gt(V::splat(EXP_F32_MAX));
    let under = x.cmp_lt(V::splat(EXPM1_F32_SAT));
    let special = V::mask_or(zero_or_nan, V::mask_or(over, under));
    let xc = V::select(special, zero, x);

    let rne = V::splat(RNE_SHIFT_F32);
    let z = xc.fmadd(V::splat(INV_LN2_16_F32), rne);
    let n_bits = V::bits_sub(z.to_bits(), V::splat_bits(RNE_SHIFT_F32_BITS));
    let nf = z.sub(rne);
    let j = V::bits_and(n_bits, V::splat_bits(15));
    let k_shl4 = V::bits_sub(n_bits, j);

    let r_hi = nf.fnmadd(V::splat(LN2_16_HI_F32), xc);
    let r_lo = nf.mul(V::splat(NEG_LN2_16_LO_F32));
    let r = r_hi.add(r_lo);
    let (t_hi, t_lo) = V::lookup_exp_16(&EXP2_16_F32, j);

    let neg_exp = V::select_bits(
        nf.cmp_gt(V::splat(512.0)),
        V::splat_bits(0),
        V::bits_shr_u4(V::bits_sub(V::splat_bits(16 * BIAS_F32), k_shl4)),
    );
    let t = V::from_bits(V::bits_shl_mant(neg_exp));
    let a = t_hi.sub(t);
    let da = V::select(t.cmp_gt(t_hi), t_hi.sub(a.add(t)), t_hi.sub(a).sub(t));
    let lin_hi = t_hi.mul(r_hi);
    let lin_lo = t_hi.fmadd(r_hi, lin_hi.neg());
    let s = a.add(lin_hi);
    let e1 = lin_hi.sub(s.sub(a));

    let r2 = r.mul(r);
    let p = exp_poly_f32(r);
    let y = s.add(t_hi.fmadd(
        r2.fmadd(p, r_lo),
        t_lo.fmadd(one.add(r), e1.add(da).add(lin_lo)),
    ));
    let scaled = scale_pow2_f32(y, k_shl4);

    V::select(
        zero_or_nan,
        x.add(x),
        V::select(
            over,
            V::splat(f32::INFINITY),
            V::select(under, V::splat(-1.0), scaled),
        ),
    )
}

#[inline(always)]
fn expm1_f32_pair<V: SimdFloat<Scalar = f32, ScalarBits = u32>>(x0: V, x1: V) -> (V, V) {
    let zero = V::splat(0.0);
    let one = V::splat(1.0);
    let max = V::splat(EXP_F32_MAX);
    let sat = V::splat(EXPM1_F32_SAT);
    let zn0 = V::mask_or(x0.cmp_eq(zero), x0.is_nan());
    let zn1 = V::mask_or(x1.cmp_eq(zero), x1.is_nan());
    let over0 = x0.cmp_gt(max);
    let over1 = x1.cmp_gt(max);
    let under0 = x0.cmp_lt(sat);
    let under1 = x1.cmp_lt(sat);
    let xc0 = V::select(V::mask_or(zn0, V::mask_or(over0, under0)), zero, x0);
    let xc1 = V::select(V::mask_or(zn1, V::mask_or(over1, under1)), zero, x1);

    let rne = V::splat(RNE_SHIFT_F32);
    let inv = V::splat(INV_LN2_16_F32);
    let rne_bits = V::splat_bits(RNE_SHIFT_F32_BITS);
    let mask15 = V::splat_bits(15);
    let z0 = xc0.fmadd(inv, rne);
    let z1 = xc1.fmadd(inv, rne);
    let n0 = V::bits_sub(z0.to_bits(), rne_bits);
    let n1 = V::bits_sub(z1.to_bits(), rne_bits);
    let nf0 = z0.sub(rne);
    let nf1 = z1.sub(rne);
    let j0 = V::bits_and(n0, mask15);
    let j1 = V::bits_and(n1, mask15);
    let k_shl4_0 = V::bits_sub(n0, j0);
    let k_shl4_1 = V::bits_sub(n1, j1);

    let ln_hi = V::splat(LN2_16_HI_F32);
    let neg_ln_lo = V::splat(NEG_LN2_16_LO_F32);
    let r_hi0 = nf0.fnmadd(ln_hi, xc0);
    let r_hi1 = nf1.fnmadd(ln_hi, xc1);
    let r_lo0 = nf0.mul(neg_ln_lo);
    let r_lo1 = nf1.mul(neg_ln_lo);
    let r0 = r_hi0.add(r_lo0);
    let r1 = r_hi1.add(r_lo1);
    let (t_hi0, t_lo0) = V::lookup_exp_16(&EXP2_16_F32, j0);
    let (t_hi1, t_lo1) = V::lookup_exp_16(&EXP2_16_F32, j1);

    let bias16 = V::splat_bits(16 * BIAS_F32);
    let zero_bits = V::splat_bits(0);
    let lim = V::splat(512.0);
    let neg_exp0 = V::select_bits(
        nf0.cmp_gt(lim),
        zero_bits,
        V::bits_shr_u4(V::bits_sub(bias16, k_shl4_0)),
    );
    let neg_exp1 = V::select_bits(
        nf1.cmp_gt(lim),
        zero_bits,
        V::bits_shr_u4(V::bits_sub(bias16, k_shl4_1)),
    );
    let t0 = V::from_bits(V::bits_shl_mant(neg_exp0));
    let t1 = V::from_bits(V::bits_shl_mant(neg_exp1));
    let a0 = t_hi0.sub(t0);
    let a1 = t_hi1.sub(t1);
    let da0 = V::select(
        t0.cmp_gt(t_hi0),
        t_hi0.sub(a0.add(t0)),
        t_hi0.sub(a0).sub(t0),
    );
    let da1 = V::select(
        t1.cmp_gt(t_hi1),
        t_hi1.sub(a1.add(t1)),
        t_hi1.sub(a1).sub(t1),
    );
    let lin_hi0 = t_hi0.mul(r_hi0);
    let lin_hi1 = t_hi1.mul(r_hi1);
    let lin_lo0 = t_hi0.fmadd(r_hi0, lin_hi0.neg());
    let lin_lo1 = t_hi1.fmadd(r_hi1, lin_hi1.neg());
    let s0 = a0.add(lin_hi0);
    let s1 = a1.add(lin_hi1);
    let e1_0 = lin_hi0.sub(s0.sub(a0));
    let e1_1 = lin_hi1.sub(s1.sub(a1));

    let r2_0 = r0.mul(r0);
    let r2_1 = r1.mul(r1);
    let p43_0 = r0.fmadd(V::splat(EC4_F32), V::splat(EC3_F32));
    let p43_1 = r1.fmadd(V::splat(EC4_F32), V::splat(EC3_F32));
    let half = V::splat(0.5);
    let p0 = r0.fmadd(p43_0, half);
    let p1 = r1.fmadd(p43_1, half);

    let y0 = s0.add(t_hi0.fmadd(
        r2_0.fmadd(p0, r_lo0),
        t_lo0.fmadd(one.add(r0), e1_0.add(da0).add(lin_lo0)),
    ));
    let y1 = s1.add(t_hi1.fmadd(
        r2_1.fmadd(p1, r_lo1),
        t_lo1.fmadd(one.add(r1), e1_1.add(da1).add(lin_lo1)),
    ));
    let scaled0 = scale_pow2_f32(y0, k_shl4_0);
    let scaled1 = scale_pow2_f32(y1, k_shl4_1);

    let inf = V::splat(f32::INFINITY);
    let neg_one = V::splat(-1.0);
    let out0 = V::select(
        zn0,
        x0.add(x0),
        V::select(over0, inf, V::select(under0, neg_one, scaled0)),
    );
    let out1 = V::select(
        zn1,
        x1.add(x1),
        V::select(over1, inf, V::select(under1, neg_one, scaled1)),
    );
    (out0, out1)
}

/// Compute `e^x` for each `f64` element of `src` and write results into `dst` (`< 1.0 ULP`).
///
/// # Errors
///
/// Returns [`crate::VmlError::LengthMismatch`] without modifying `dst` if
/// `src.len() != dst.len()`.
///
/// # Examples
///
/// ```
/// use linearspan_vml::exp_f64_into;
///
/// let src = [0.0_f64, 1.0, f64::NEG_INFINITY];
/// let mut dst = [0.0_f64; 3];
/// exp_f64_into(&src, &mut dst)?;
/// assert_eq!(dst[0], 1.0);
/// assert!((dst[1] - core::f64::consts::E).abs() < 1e-15);
/// assert_eq!(dst[2], 0.0);
/// # Ok::<(), linearspan_vml::VmlError>(())
/// ```
#[inline]
pub fn exp_f64_into(src: &[f64], dst: &mut [f64]) -> Result<()> {
    check_len(src.len(), dst.len())?;
    dispatch_f64_into(src, dst, ExpF64Op);
    Ok(())
}

/// Compute `e^x` in place for each `f64` element of `buf` (`< 1.0 ULP`).
///
/// # Examples
///
/// ```
/// use linearspan_vml::exp_f64_in_place;
///
/// let mut buf = [0.0_f64, 1.0];
/// exp_f64_in_place(&mut buf);
/// assert_eq!(buf[0], 1.0);
/// assert!((buf[1] - core::f64::consts::E).abs() < 1e-15);
/// ```
#[inline]
pub fn exp_f64_in_place(buf: &mut [f64]) {
    dispatch_f64_in_place(buf, ExpF64Op);
}

/// Compute `e^x` for each `f32` element of `src` and write results into `dst` (`< 1.0 ULP`).
///
/// # Errors
///
/// Returns [`crate::VmlError::LengthMismatch`] without modifying `dst` if
/// `src.len() != dst.len()`.
///
/// # Examples
///
/// ```
/// use linearspan_vml::exp_f32_into;
///
/// let src = [0.0_f32, 1.0, f32::NEG_INFINITY];
/// let mut dst = [0.0_f32; 3];
/// exp_f32_into(&src, &mut dst)?;
/// assert_eq!(dst[0], 1.0);
/// assert!((dst[1] - core::f32::consts::E).abs() < 1e-6);
/// assert_eq!(dst[2], 0.0);
/// # Ok::<(), linearspan_vml::VmlError>(())
/// ```
#[inline]
pub fn exp_f32_into(src: &[f32], dst: &mut [f32]) -> Result<()> {
    check_len(src.len(), dst.len())?;
    dispatch_f32_into(src, dst, ExpF32Op);
    Ok(())
}

/// Compute `e^x` in place for each `f32` element of `buf` (`< 1.0 ULP`).
///
/// # Examples
///
/// ```
/// use linearspan_vml::exp_f32_in_place;
///
/// let mut buf = [0.0_f32, 1.0];
/// exp_f32_in_place(&mut buf);
/// assert_eq!(buf[0], 1.0);
/// assert!((buf[1] - core::f32::consts::E).abs() < 1e-6);
/// ```
#[inline]
pub fn exp_f32_in_place(buf: &mut [f32]) {
    dispatch_f32_in_place(buf, ExpF32Op);
}

/// Compute `e^x - 1` for each `f64` element of `src` and write results into `dst` (`< 1.0 ULP`).
///
/// Preserves `-0.0` bitwise (`expm1(-0.0) == -0.0`) and avoids catastrophic cancellation
/// near `0.0`.
///
/// # Errors
///
/// Returns [`crate::VmlError::LengthMismatch`] without modifying `dst` if
/// `src.len() != dst.len()`.
///
/// # Examples
///
/// ```
/// use linearspan_vml::expm1_f64_into;
///
/// let src = [-0.0_f64, 1e-16, f64::NEG_INFINITY];
/// let mut dst = [0.0_f64; 3];
/// expm1_f64_into(&src, &mut dst)?;
/// assert_eq!(dst[0].to_bits(), (-0.0_f64).to_bits());
/// assert!((dst[1] - 1e-16).abs() < 1e-31);
/// assert_eq!(dst[2], -1.0);
/// # Ok::<(), linearspan_vml::VmlError>(())
/// ```
#[inline]
pub fn expm1_f64_into(src: &[f64], dst: &mut [f64]) -> Result<()> {
    check_len(src.len(), dst.len())?;
    dispatch_f64_into(src, dst, Expm1F64Op);
    Ok(())
}

/// Compute `e^x - 1` in place for each `f64` element of `buf` (`< 1.0 ULP`).
///
/// # Examples
///
/// ```
/// use linearspan_vml::expm1_f64_in_place;
///
/// let mut buf = [-0.0_f64, 1e-16];
/// expm1_f64_in_place(&mut buf);
/// assert_eq!(buf[0].to_bits(), (-0.0_f64).to_bits());
/// assert!((buf[1] - 1e-16).abs() < 1e-31);
/// ```
#[inline]
pub fn expm1_f64_in_place(buf: &mut [f64]) {
    dispatch_f64_in_place(buf, Expm1F64Op);
}

/// Compute `e^x - 1` for each `f32` element of `src` and write results into `dst` (`< 1.0 ULP`).
///
/// Preserves `-0.0` bitwise (`expm1(-0.0) == -0.0`) and avoids catastrophic cancellation
/// near `0.0`.
///
/// # Errors
///
/// Returns [`crate::VmlError::LengthMismatch`] without modifying `dst` if
/// `src.len() != dst.len()`.
///
/// # Examples
///
/// ```
/// use linearspan_vml::expm1_f32_into;
///
/// let src = [-0.0_f32, 1e-7, f32::NEG_INFINITY];
/// let mut dst = [0.0_f32; 3];
/// expm1_f32_into(&src, &mut dst)?;
/// assert_eq!(dst[0].to_bits(), (-0.0_f32).to_bits());
/// assert!((dst[1] - 1e-7).abs() < 1e-13);
/// assert_eq!(dst[2], -1.0);
/// # Ok::<(), linearspan_vml::VmlError>(())
/// ```
#[inline]
pub fn expm1_f32_into(src: &[f32], dst: &mut [f32]) -> Result<()> {
    check_len(src.len(), dst.len())?;
    dispatch_f32_into(src, dst, Expm1F32Op);
    Ok(())
}

/// Compute `e^x - 1` in place for each `f32` element of `buf` (`< 1.0 ULP`).
///
/// # Examples
///
/// ```
/// use linearspan_vml::expm1_f32_in_place;
///
/// let mut buf = [-0.0_f32, 1e-7];
/// expm1_f32_in_place(&mut buf);
/// assert_eq!(buf[0].to_bits(), (-0.0_f32).to_bits());
/// assert!((buf[1] - 1e-7).abs() < 1e-13);
/// ```
#[inline]
pub fn expm1_f32_in_place(buf: &mut [f32]) {
    dispatch_f32_in_place(buf, Expm1F32Op);
}
