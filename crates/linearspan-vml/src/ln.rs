//! Vectorized `ln` and `log1p` kernels (`f64` & `f32`) certified `< 1.0 ULP`.
//!
//! Uses division-free Tang rounded-index dyadic-reciprocal tables — 16-entry in-register
//! `LN_16_F64` (`f64`, degree-10 depth-3 Estrin minimax polynomial) and 64-entry `LN_TABLE_F32`
//! (`f32`, degree-4 minimax polynomial) — with bit-exact FMA argument reduction
//! $r = m \cdot \mathrm{inv\_c}[i] - 1$, division-free Dekker compensation for `log1p`, and
//! spill-free 2-stream lockstep `eval_pair` scheduling on 32-register ISAs (`0`-ULP cross-ISA
//! bitwise parity).

use crate::error::{Result, check_len};
use crate::simd::{
    Ln16Table, Ln64Table, SimdFloat, UnaryF32Op, UnaryF64Op, dispatch_f32_in_place,
    dispatch_f32_into, dispatch_f64_in_place, dispatch_f64_into,
};

// --- Certified binary64 constants ---

const LN2_HI_F64: f64 = f64::from_bits(0x3fe6_2e42_fefa_2000);
const LN2_LO_F64: f64 = f64::from_bits(0x3d69_ef35_793c_7673);
const MIN_POSITIVE_F64: f64 = f64::from_bits(0x0010_0000_0000_0000);
const TWO_POW_54_F64: f64 = f64::from_bits(0x4350_0000_0000_0000);
const TWO_POW_53_F64: f64 = f64::from_bits(0x4340_0000_0000_0000);
const BIAS_F64: u64 = 1023;
const BIAS_SUB_F64: u64 = 1077;
const HALF_BIN_F64: u64 = 1_u64 << 47;
const ONE_BITS_F64: u64 = BIAS_F64 << 52;
const LN_IDX_MASK_F64: u64 = 0x0f;

const LC3_F64: f64 = f64::from_bits(0x3fd5_5555_5555_54e3);
const LC4_F64: f64 = f64::from_bits(0xbfcf_ffff_ffff_d77c);
const LC5_F64: f64 = f64::from_bits(0x3fc9_9999_99bc_8a32);
const LC6_F64: f64 = f64::from_bits(0xbfc5_5555_58cc_50cf);
const LC7_F64: f64 = f64::from_bits(0x3fc2_4922_f767_12e0);
const LC8_F64: f64 = f64::from_bits(0xbfbf_ffd1_fc49_86d3);
const LC9_F64: f64 = f64::from_bits(0x3fbc_8083_8378_6cf2);
const LC10_F64: f64 = f64::from_bits(0xbfb9_fcf0_3f7b_e84b);

static LN_16_F64: Ln16Table = Ln16Table::from_bits([
    (
        0x3ff0_0000_0000_0000,
        0x0000_0000_0000_0000,
        0x0000_0000_0000_0000,
    ),
    (
        0x3fee_0000_0000_0000,
        0x3fb0_8598_b59e_2000,
        0x3d3a_0688_a3fd_9bf5,
    ),
    (
        0x3fec_8000_0000_0000,
        0x3fbd_a727_6384_4000,
        0x3d1a_8940_1fa7_1733,
    ),
    (
        0x3feb_0000_0000_0000,
        0x3fc5_bf40_6b54_2000,
        0x3d4d_b1fb_8292_ecfd,
    ),
    (
        0x3fe9_8000_0000_0000,
        0x3fcd_1037_f265_4000,
        0x3d4e_7b58_18a4_9092,
    ),
    (
        0x3fe8_8000_0000_0000,
        0x3fd1_178e_8227_e000,
        0x3d31_ef78_ce2d_07f2,
    ),
    (
        0x3fe7_0000_0000_0000,
        0x3fd5_22ae_0738_a000,
        0x3d2e_be70_8164_c759,
    ),
    (
        0x3fe6_0000_0000_0000,
        0x3fd7_fafa_3bd8_0000,
        0x3d55_1bed_e6fd_b533,
    ),
    (
        0x3fe5_8000_0000_0000,
        0x3fd9_73a3_4313_4000,
        0x3d56_adce_c5af_d261,
    ),
    (
        0x3fe4_8000_0000_0000,
        0x3fdc_7ff9_c745_4000,
        0x3d54_c924_47d5_b6ca,
    ),
    (
        0x3fe3_8000_0000_0000,
        0x3fdf_b358_af7a_4000,
        0x3d41_085f_a3c1_6493,
    ),
    (
        0x3fe3_0000_0000_0000,
        0x3fe0_ae76_e2d0_4000,
        0x3d64_fa43_5c43_f3f1,
    ),
    (
        0x3fe2_8000_0000_0000,
        0x3fe1_88ee_40f2_2000,
        0x3d6c_a662_77c5_5a33,
    ),
    (
        0x3fe1_8000_0000_0000,
        0x3fe3_5028_ad9d_8000,
        0x3d59_0b83_f952_7e6b,
    ),
    (
        0x3fe1_0000_0000_0000,
        0x3fe4_3d9f_f2f9_2000,
        0x3d3e_267b_0b7e_fae1,
    ),
    (
        0x3fe0_8000_0000_0000,
        0x3fe5_322e_2686_6000,
        0x3d68_5733_1174_95d5,
    ),
]);

// --- Certified binary32 constants ---

const LN2_HI_F32: f32 = f32::from_bits(0x3f31_7200);
const LN2_LO_F32: f32 = f32::from_bits(0x35bf_be8e);
const MIN_POSITIVE_F32: f32 = f32::from_bits(0x0080_0000);
const TWO_POW_24_F32: f32 = f32::from_bits(0x4b80_0000);
const BIAS_F32: u32 = 127;
const BIAS_SUB_F32: u32 = 151;
const HALF_BIN_F32: u32 = 1_u32 << 16;
const ONE_BITS_F32: u32 = BIAS_F32 << 23;
const LN_IDX_MASK_F32: u32 = 0x3f;

const LC3_F32: f32 = f32::from_bits(0x3eaa_ad02);
const LC4_F32: f32 = f32::from_bits(0xbe80_0253);

static LN_TABLE_F32: Ln64Table = Ln64Table::from_bits([
    (0x3f80_0000, 0x0000_0000, 0x0000_0000),
    (0x3f7c_0000, 0x3c81_0000, 0x35ac_b127),
    (0x3f78_0000, 0x3d02_1000, 0xb6a2_7619),
    (0x3f74_0000, 0x3d44_a000, 0x36aa_14a0),
    (0x3f71_0000, 0x3d77_5000, 0x35c7_001b),
    (0x3f6e_0000, 0x3d95_5000, 0x3494_88e3),
    (0x3f6a_0000, 0x3db8_0800, 0xb633_d455),
    (0x3f66_0000, 0x3ddb_5800, 0xb65d_c94b),
    (0x3f64_0000, 0x3ded_3800, 0x361d_8e11),
    (0x3f60_0000, 0x3e08_bc00, 0x35e8_227e),
    (0x3f5e_0000, 0x3e11_ec00, 0xb5ed_5b64),
    (0x3f5a_0000, 0x3e24_8800, 0x36f6_0ccf),
    (0x3f58_0000, 0x3e2d_fc00, 0xb6fe_52af),
    (0x3f55_0000, 0x3e3c_4c00, 0x35d8_5445),
    (0x3f52_0000, 0x3e4a_d400, 0xb694_8c24),
    (0x3f50_0000, 0x3e54_a000, 0xb616_1ba9),
    (0x3f4d_0000, 0x3e63_8000, 0xb507_21fe),
    (0x3f4a_0000, 0x3e72_9800, 0x35ef_fe71),
    (0x3f48_0000, 0x3e7c_c800, 0x3663_659e),
    (0x3f46_0000, 0x3e83_8a00, 0xb5f3_f655),
    (0x3f43_0000, 0x3e8b_5a00, 0x36e6_5d68),
    (0x3f41_0000, 0x3e90_a200, 0x35ad_a1d7),
    (0x3f3e_0000, 0x3e98_a800, 0xb661_e2ca),
    (0x3f3c_0000, 0x3e9e_1200, 0x3693_b99a),
    (0x3f3a_0000, 0x3ea3_8c00, 0x365c_271c),
    (0x3f38_0000, 0x3ea9_1600, 0xb68f_c63b),
    (0x3f36_0000, 0x3eae_ae00, 0xb508_29a8),
    (0x3f34_0000, 0x3eb4_5600, 0x3603_e9c7),
    (0x3f32_0000, 0x3eba_0e00, 0x36c3_b634),
    (0x3f30_0000, 0x3ebf_d800, 0xb5b8_84fd),
    (0x3f2e_0000, 0x3ec5_b200, 0xb5ca_ee9a),
    (0x3f2c_0000, 0x3ecb_9e00, 0xb6e5_e765),
    (0x3f2b_0000, 0x3ece_9a00, 0xb6a0_af51),
    (0x3f29_0000, 0x3ed4_a000, 0xb696_1ba9),
    (0x3f27_0000, 0x3eda_b800, 0xb5bf_773b),
    (0x3f26_0000, 0x3edd_cc00, 0xb6f7_23f9),
    (0x3f24_0000, 0x3ee4_0000, 0xb5c7_1755),
    (0x3f22_0000, 0x3eea_4800, 0x3511_b7bf),
    (0x3f21_0000, 0x3eed_7400, 0xb62b_7b37),
    (0x3f1f_0000, 0x3ef3_da00, 0x3530_f76b),
    (0x3f1e_0000, 0x3ef7_1600, 0xb6f5_4a5f),
    (0x3f1c_0000, 0x3efd_9a00, 0x36c5_7bd2),
    (0x3f1b_0000, 0x3f00_7300, 0xb623_49bf),
    (0x3f19_0000, 0x3f03_c600, 0xb4fa_cc3b),
    (0x3f18_0000, 0x3f05_7400, 0xb691_d2fb),
    (0x3f16_0000, 0x3f08_d800, 0xb67b_8715),
    (0x3f15_0000, 0x3f0a_8e00, 0x35fd_bca6),
    (0x3f14_0000, 0x3f0c_4700, 0x36e4_0f24),
    (0x3f12_0000, 0x3f0f_c300, 0x35d7_f186),
    (0x3f11_0000, 0x3f11_8600, 0xb6f2_7414),
    (0x3f10_0000, 0x3f13_4b00, 0x3584_4d37),
    (0x3f0e_0000, 0x3f16_e000, 0xb6aa_84f2),
    (0x3f0d_0000, 0x3f18_af00, 0xb637_797f),
    (0x3f0c_0000, 0x3f1a_8100, 0x368a_d9d9),
    (0x3f0b_0000, 0x3f1c_5700, 0x3585_c65e),
    (0x3f0a_0000, 0x3f1e_3000, 0x3680_c36c),
    (0x3f09_0000, 0x3f20_0d00, 0xb5f7_b68d),
    (0x3f07_0000, 0x3f23_d100, 0xb6ad_8176),
    (0x3f06_0000, 0x3f25_b800, 0xb5a4_1a3d),
    (0x3f05_0000, 0x3f27_a300, 0xb62f_94b6),
    (0x3f04_0000, 0x3f29_9100, 0x36e2_6868),
    (0x3f03_0000, 0x3f2b_8400, 0xb63b_288e),
    (0x3f02_0000, 0x3f2d_7a00, 0x3438_6c94),
    (0x3f01_0000, 0x3f2f_7400, 0x35aa_8906),
]);

#[derive(Clone, Copy)]
pub(crate) struct LnF64Op;

#[derive(Clone, Copy)]
pub(crate) struct LnF32Op;

#[derive(Clone, Copy)]
pub(crate) struct Log1pF64Op;

#[derive(Clone, Copy)]
pub(crate) struct Log1pF32Op;

impl UnaryF64Op for LnF64Op {
    #[inline(always)]
    fn eval<V: SimdFloat<Scalar = f64, ScalarBits = u64>>(self, x: V) -> V {
        ln_f64_vec(x)
    }

    #[inline(always)]
    fn eval_pair<V: SimdFloat<Scalar = f64, ScalarBits = u64>>(self, x0: V, x1: V) -> (V, V) {
        if V::HAS_32_REGS {
            ln_f64_pair(x0, x1)
        } else {
            (ln_f64_vec(x0), ln_f64_vec(x1))
        }
    }
}

impl UnaryF32Op for LnF32Op {
    #[inline(always)]
    fn eval<V: SimdFloat<Scalar = f32, ScalarBits = u32>>(self, x: V) -> V {
        ln_f32_vec(x)
    }

    #[inline(always)]
    fn eval_pair<V: SimdFloat<Scalar = f32, ScalarBits = u32>>(self, x0: V, x1: V) -> (V, V) {
        if V::HAS_32_REGS {
            ln_f32_pair(x0, x1)
        } else {
            (ln_f32_vec(x0), ln_f32_vec(x1))
        }
    }
}

impl UnaryF64Op for Log1pF64Op {
    #[inline(always)]
    fn eval<V: SimdFloat<Scalar = f64, ScalarBits = u64>>(self, x: V) -> V {
        log1p_f64_vec(x)
    }

    #[inline(always)]
    fn eval_pair<V: SimdFloat<Scalar = f64, ScalarBits = u64>>(self, x0: V, x1: V) -> (V, V) {
        if V::HAS_32_REGS {
            log1p_f64_pair(x0, x1)
        } else {
            (log1p_f64_vec(x0), log1p_f64_vec(x1))
        }
    }
}

impl UnaryF32Op for Log1pF32Op {
    #[inline(always)]
    fn eval<V: SimdFloat<Scalar = f32, ScalarBits = u32>>(self, x: V) -> V {
        log1p_f32_vec(x)
    }
}

#[inline(always)]
fn ln_poly_f64<V: SimdFloat<Scalar = f64, ScalarBits = u64>>(u: V, u2: V) -> V {
    let u4 = u2.mul(u2);
    let p36 = u2.fmadd(
        u.fmadd(V::splat(LC6_F64), V::splat(LC5_F64)),
        u.fmadd(V::splat(LC4_F64), V::splat(LC3_F64)),
    );
    let p710 = u2.fmadd(
        u.fmadd(V::splat(LC10_F64), V::splat(LC9_F64)),
        u.fmadd(V::splat(LC8_F64), V::splat(LC7_F64)),
    );
    u4.fmadd(p710, p36)
}

#[inline(always)]
fn ln_poly_f32<V: SimdFloat<Scalar = f32, ScalarBits = u32>>(u: V) -> V {
    u.fmadd(V::splat(LC4_F32), V::splat(LC3_F32))
}

#[inline(always)]
fn ln_f64_vec<V: SimdFloat<Scalar = f64, ScalarBits = u64>>(x: V) -> V {
    let zero = V::splat(0.0);
    let one = V::splat(1.0);
    let neg_one = V::splat(-1.0);
    let neg_half = V::splat(-0.5);
    let pos_inf = V::splat(f64::INFINITY);

    let is_zero = x.cmp_eq(zero);
    let is_neg = x.cmp_lt(zero);
    let is_inf = x.cmp_eq(pos_inf);
    let nan = x.is_nan();
    let special = V::mask_or(V::mask_or(nan, is_zero), V::mask_or(is_neg, is_inf));
    let xs = V::select(special, one, x);

    // Exact subnormal normalization (`xs < 2^-1022` scaled by `2^54`).
    let is_sub = xs.cmp_lt(V::splat(MIN_POSITIVE_F64));
    let wn = V::select(is_sub, xs.mul(V::splat(TWO_POW_54_F64)), xs);
    let bias = V::select_bits(is_sub, V::splat_bits(BIAS_SUB_F64), V::splat_bits(BIAS_F64));

    let ux = wn.to_bits();
    let ux_rnd = V::bits_add(ux, V::splat_bits(HALF_BIN_F64));
    let exp_rnd = V::bits_shr_u_mant(ux_rnd);
    let k_bits = V::bits_sub(exp_rnd, bias);
    let kf = V::from_small_int(k_bits);
    let m = V::from_bits(V::bits_add(
        V::bits_sub(ux, V::bits_shl_mant(exp_rnd)),
        V::splat_bits(ONE_BITS_F64),
    ));
    let idx = V::bits_and(V::bits_shr_u_ln_idx(ux_rnd), V::splat_bits(LN_IDX_MASK_F64));
    let (inv_c, ln_c_hi, ln_c_lo) = V::lookup_ln(&LN_16_F64, idx);

    let u = m.fmadd(inv_c, neg_one);
    let h = kf.fmadd(V::splat(LN2_HI_F64), ln_c_hi);
    let hi = h.add(u);
    let lo = u.sub(hi.sub(h));

    let u2 = u.mul(u);
    let u3 = u2.mul(u);
    let p = ln_poly_f64(u, u2);
    let corr = kf.fmadd(V::splat(LN2_LO_F64), ln_c_lo).add(lo);
    let y = hi.add(neg_half.mul(u).fmadd(u, u3.fmadd(p, corr)));

    V::select(
        nan,
        x.add(x),
        V::select(
            is_neg,
            V::splat(f64::NAN),
            V::select(
                is_zero,
                V::splat(f64::NEG_INFINITY),
                V::select(is_inf, pos_inf, y),
            ),
        ),
    )
}

#[inline(always)]
fn ln_f64_pair<V: SimdFloat<Scalar = f64, ScalarBits = u64>>(x0: V, x1: V) -> (V, V) {
    let zero = V::splat(0.0);
    let one = V::splat(1.0);
    let neg_one = V::splat(-1.0);
    let neg_half = V::splat(-0.5);
    let pos_inf = V::splat(f64::INFINITY);

    let is_zero0 = x0.cmp_eq(zero);
    let is_zero1 = x1.cmp_eq(zero);
    let is_neg0 = x0.cmp_lt(zero);
    let is_neg1 = x1.cmp_lt(zero);
    let is_inf0 = x0.cmp_eq(pos_inf);
    let is_inf1 = x1.cmp_eq(pos_inf);
    let nan0 = x0.is_nan();
    let nan1 = x1.is_nan();
    let xs0 = V::select(
        V::mask_or(V::mask_or(nan0, is_zero0), V::mask_or(is_neg0, is_inf0)),
        one,
        x0,
    );
    let xs1 = V::select(
        V::mask_or(V::mask_or(nan1, is_zero1), V::mask_or(is_neg1, is_inf1)),
        one,
        x1,
    );

    let min_pos = V::splat(MIN_POSITIVE_F64);
    let scale_sub = V::splat(TWO_POW_54_F64);
    let bias_sub = V::splat_bits(BIAS_SUB_F64);
    let bias_norm = V::splat_bits(BIAS_F64);
    let is_sub0 = xs0.cmp_lt(min_pos);
    let is_sub1 = xs1.cmp_lt(min_pos);
    let wn0 = V::select(is_sub0, xs0.mul(scale_sub), xs0);
    let wn1 = V::select(is_sub1, xs1.mul(scale_sub), xs1);
    let bias0 = V::select_bits(is_sub0, bias_sub, bias_norm);
    let bias1 = V::select_bits(is_sub1, bias_sub, bias_norm);

    let half_bin = V::splat_bits(HALF_BIN_F64);
    let one_bits = V::splat_bits(ONE_BITS_F64);
    let idx_mask = V::splat_bits(LN_IDX_MASK_F64);
    let ux0 = wn0.to_bits();
    let ux1 = wn1.to_bits();
    let ux_rnd0 = V::bits_add(ux0, half_bin);
    let ux_rnd1 = V::bits_add(ux1, half_bin);
    let exp_rnd0 = V::bits_shr_u_mant(ux_rnd0);
    let exp_rnd1 = V::bits_shr_u_mant(ux_rnd1);
    let kf0 = V::from_small_int(V::bits_sub(exp_rnd0, bias0));
    let kf1 = V::from_small_int(V::bits_sub(exp_rnd1, bias1));
    let m0 = V::from_bits(V::bits_add(
        V::bits_sub(ux0, V::bits_shl_mant(exp_rnd0)),
        one_bits,
    ));
    let m1 = V::from_bits(V::bits_add(
        V::bits_sub(ux1, V::bits_shl_mant(exp_rnd1)),
        one_bits,
    ));
    let idx0 = V::bits_and(V::bits_shr_u_ln_idx(ux_rnd0), idx_mask);
    let idx1 = V::bits_and(V::bits_shr_u_ln_idx(ux_rnd1), idx_mask);
    let (inv_c0, ln_c_hi0, ln_c_lo0) = V::lookup_ln(&LN_16_F64, idx0);
    let (inv_c1, ln_c_hi1, ln_c_lo1) = V::lookup_ln(&LN_16_F64, idx1);

    let ln2_hi = V::splat(LN2_HI_F64);
    let ln2_lo = V::splat(LN2_LO_F64);
    let u0 = m0.fmadd(inv_c0, neg_one);
    let u1 = m1.fmadd(inv_c1, neg_one);
    let h0 = kf0.fmadd(ln2_hi, ln_c_hi0);
    let h1 = kf1.fmadd(ln2_hi, ln_c_hi1);
    let hi0 = h0.add(u0);
    let hi1 = h1.add(u1);
    let lo0 = u0.sub(hi0.sub(h0));
    let lo1 = u1.sub(hi1.sub(h1));
    let corr0 = kf0.fmadd(ln2_lo, ln_c_lo0).add(lo0);
    let corr1 = kf1.fmadd(ln2_lo, ln_c_lo1).add(lo1);

    let u2_0 = u0.mul(u0);
    let u2_1 = u1.mul(u1);
    let p43_0 = u0.fmadd(V::splat(LC4_F64), V::splat(LC3_F64));
    let p43_1 = u1.fmadd(V::splat(LC4_F64), V::splat(LC3_F64));
    let p65_0 = u0.fmadd(V::splat(LC6_F64), V::splat(LC5_F64));
    let p65_1 = u1.fmadd(V::splat(LC6_F64), V::splat(LC5_F64));
    let p36_0 = u2_0.fmadd(p65_0, p43_0);
    let p36_1 = u2_1.fmadd(p65_1, p43_1);
    let p87_0 = u0.fmadd(V::splat(LC8_F64), V::splat(LC7_F64));
    let p87_1 = u1.fmadd(V::splat(LC8_F64), V::splat(LC7_F64));
    let p109_0 = u0.fmadd(V::splat(LC10_F64), V::splat(LC9_F64));
    let p109_1 = u1.fmadd(V::splat(LC10_F64), V::splat(LC9_F64));
    let p710_0 = u2_0.fmadd(p109_0, p87_0);
    let p710_1 = u2_1.fmadd(p109_1, p87_1);
    let u4_0 = u2_0.mul(u2_0);
    let u4_1 = u2_1.mul(u2_1);
    let p0 = u4_0.fmadd(p710_0, p36_0);
    let p1 = u4_1.fmadd(p710_1, p36_1);

    let u3_0 = u2_0.mul(u0);
    let u3_1 = u2_1.mul(u1);
    let y0 = hi0.add(neg_half.mul(u0).fmadd(u0, u3_0.fmadd(p0, corr0)));
    let y1 = hi1.add(neg_half.mul(u1).fmadd(u1, u3_1.fmadd(p1, corr1)));

    let qnan = V::splat(f64::NAN);
    let neg_inf = V::splat(f64::NEG_INFINITY);
    let out0 = V::select(
        nan0,
        x0.add(x0),
        V::select(
            is_neg0,
            qnan,
            V::select(is_zero0, neg_inf, V::select(is_inf0, pos_inf, y0)),
        ),
    );
    let out1 = V::select(
        nan1,
        x1.add(x1),
        V::select(
            is_neg1,
            qnan,
            V::select(is_zero1, neg_inf, V::select(is_inf1, pos_inf, y1)),
        ),
    );
    (out0, out1)
}

#[inline(always)]
fn ln_f32_vec<V: SimdFloat<Scalar = f32, ScalarBits = u32>>(x: V) -> V {
    let zero = V::splat(0.0);
    let one = V::splat(1.0);
    let neg_one = V::splat(-1.0);
    let neg_half = V::splat(-0.5);
    let pos_inf = V::splat(f32::INFINITY);

    let is_zero = x.cmp_eq(zero);
    let is_neg = x.cmp_lt(zero);
    let is_inf = x.cmp_eq(pos_inf);
    let nan = x.is_nan();
    let special = V::mask_or(V::mask_or(nan, is_zero), V::mask_or(is_neg, is_inf));
    let xs = V::select(special, one, x);

    let is_sub = xs.cmp_lt(V::splat(MIN_POSITIVE_F32));
    let wn = V::select(is_sub, xs.mul(V::splat(TWO_POW_24_F32)), xs);
    let bias = V::select_bits(is_sub, V::splat_bits(BIAS_SUB_F32), V::splat_bits(BIAS_F32));

    let ux = wn.to_bits();
    let ux_rnd = V::bits_add(ux, V::splat_bits(HALF_BIN_F32));
    let exp_rnd = V::bits_shr_u_mant(ux_rnd);
    let k_bits = V::bits_sub(exp_rnd, bias);
    let kf = V::from_small_int(k_bits);
    let m = V::from_bits(V::bits_add(
        V::bits_sub(ux, V::bits_shl_mant(exp_rnd)),
        V::splat_bits(ONE_BITS_F32),
    ));
    let idx = V::bits_and(V::bits_shr_u_ln_idx(ux_rnd), V::splat_bits(LN_IDX_MASK_F32));
    let (inv_c, ln_c_hi, ln_c_lo) = V::lookup_ln(&LN_TABLE_F32, idx);

    let u = m.fmadd(inv_c, neg_one);
    let h = kf.fmadd(V::splat(LN2_HI_F32), ln_c_hi);
    let hi = h.add(u);
    let lo = u.sub(hi.sub(h));

    let u2 = u.mul(u);
    let u3 = u2.mul(u);
    let p = ln_poly_f32(u);
    let corr = kf.fmadd(V::splat(LN2_LO_F32), ln_c_lo).add(lo);
    let y = hi.add(neg_half.mul(u).fmadd(u, u3.fmadd(p, corr)));

    V::select(
        nan,
        x.add(x),
        V::select(
            is_neg,
            V::splat(f32::NAN),
            V::select(
                is_zero,
                V::splat(f32::NEG_INFINITY),
                V::select(is_inf, pos_inf, y),
            ),
        ),
    )
}

#[inline(always)]
fn ln_f32_pair<V: SimdFloat<Scalar = f32, ScalarBits = u32>>(x0: V, x1: V) -> (V, V) {
    let zero = V::splat(0.0);
    let one = V::splat(1.0);
    let neg_one = V::splat(-1.0);
    let neg_half = V::splat(-0.5);
    let pos_inf = V::splat(f32::INFINITY);

    let is_zero0 = x0.cmp_eq(zero);
    let is_zero1 = x1.cmp_eq(zero);
    let is_neg0 = x0.cmp_lt(zero);
    let is_neg1 = x1.cmp_lt(zero);
    let is_inf0 = x0.cmp_eq(pos_inf);
    let is_inf1 = x1.cmp_eq(pos_inf);
    let nan0 = x0.is_nan();
    let nan1 = x1.is_nan();
    let xs0 = V::select(
        V::mask_or(V::mask_or(nan0, is_zero0), V::mask_or(is_neg0, is_inf0)),
        one,
        x0,
    );
    let xs1 = V::select(
        V::mask_or(V::mask_or(nan1, is_zero1), V::mask_or(is_neg1, is_inf1)),
        one,
        x1,
    );

    let min_pos = V::splat(MIN_POSITIVE_F32);
    let scale_sub = V::splat(TWO_POW_24_F32);
    let bias_sub = V::splat_bits(BIAS_SUB_F32);
    let bias_norm = V::splat_bits(BIAS_F32);
    let is_sub0 = xs0.cmp_lt(min_pos);
    let is_sub1 = xs1.cmp_lt(min_pos);
    let wn0 = V::select(is_sub0, xs0.mul(scale_sub), xs0);
    let wn1 = V::select(is_sub1, xs1.mul(scale_sub), xs1);
    let bias0 = V::select_bits(is_sub0, bias_sub, bias_norm);
    let bias1 = V::select_bits(is_sub1, bias_sub, bias_norm);

    let half_bin = V::splat_bits(HALF_BIN_F32);
    let one_bits = V::splat_bits(ONE_BITS_F32);
    let idx_mask = V::splat_bits(LN_IDX_MASK_F32);
    let ux0 = wn0.to_bits();
    let ux1 = wn1.to_bits();
    let ux_rnd0 = V::bits_add(ux0, half_bin);
    let ux_rnd1 = V::bits_add(ux1, half_bin);
    let exp_rnd0 = V::bits_shr_u_mant(ux_rnd0);
    let exp_rnd1 = V::bits_shr_u_mant(ux_rnd1);
    let kf0 = V::from_small_int(V::bits_sub(exp_rnd0, bias0));
    let kf1 = V::from_small_int(V::bits_sub(exp_rnd1, bias1));
    let m0 = V::from_bits(V::bits_add(
        V::bits_sub(ux0, V::bits_shl_mant(exp_rnd0)),
        one_bits,
    ));
    let m1 = V::from_bits(V::bits_add(
        V::bits_sub(ux1, V::bits_shl_mant(exp_rnd1)),
        one_bits,
    ));
    let idx0 = V::bits_and(V::bits_shr_u_ln_idx(ux_rnd0), idx_mask);
    let idx1 = V::bits_and(V::bits_shr_u_ln_idx(ux_rnd1), idx_mask);
    let (inv_c0, ln_c_hi0, ln_c_lo0) = V::lookup_ln(&LN_TABLE_F32, idx0);
    let (inv_c1, ln_c_hi1, ln_c_lo1) = V::lookup_ln(&LN_TABLE_F32, idx1);

    let ln2_hi = V::splat(LN2_HI_F32);
    let ln2_lo = V::splat(LN2_LO_F32);
    let u0 = m0.fmadd(inv_c0, neg_one);
    let u1 = m1.fmadd(inv_c1, neg_one);
    let h0 = kf0.fmadd(ln2_hi, ln_c_hi0);
    let h1 = kf1.fmadd(ln2_hi, ln_c_hi1);
    let hi0 = h0.add(u0);
    let hi1 = h1.add(u1);
    let lo0 = u0.sub(hi0.sub(h0));
    let lo1 = u1.sub(hi1.sub(h1));

    let u2_0 = u0.mul(u0);
    let u2_1 = u1.mul(u1);
    let u3_0 = u2_0.mul(u0);
    let u3_1 = u2_1.mul(u1);
    let p0 = u0.fmadd(V::splat(LC4_F32), V::splat(LC3_F32));
    let p1 = u1.fmadd(V::splat(LC4_F32), V::splat(LC3_F32));

    let corr0 = kf0.fmadd(ln2_lo, ln_c_lo0).add(lo0);
    let corr1 = kf1.fmadd(ln2_lo, ln_c_lo1).add(lo1);
    let y0 = hi0.add(neg_half.mul(u0).fmadd(u0, u3_0.fmadd(p0, corr0)));
    let y1 = hi1.add(neg_half.mul(u1).fmadd(u1, u3_1.fmadd(p1, corr1)));

    let qnan = V::splat(f32::NAN);
    let neg_inf = V::splat(f32::NEG_INFINITY);
    let out0 = V::select(
        nan0,
        x0.add(x0),
        V::select(
            is_neg0,
            qnan,
            V::select(is_zero0, neg_inf, V::select(is_inf0, pos_inf, y0)),
        ),
    );
    let out1 = V::select(
        nan1,
        x1.add(x1),
        V::select(
            is_neg1,
            qnan,
            V::select(is_zero1, neg_inf, V::select(is_inf1, pos_inf, y1)),
        ),
    );
    (out0, out1)
}

#[inline(always)]
fn log1p_f64_vec<V: SimdFloat<Scalar = f64, ScalarBits = u64>>(x: V) -> V {
    let zero = V::splat(0.0);
    let one = V::splat(1.0);
    let neg_one = V::splat(-1.0);
    let neg_half = V::splat(-0.5);
    let pos_inf = V::splat(f64::INFINITY);

    let zero_or_nan = V::mask_or(x.cmp_eq(zero), x.is_nan());
    let is_m1 = x.cmp_eq(neg_one);
    let is_lt_m1 = x.cmp_lt(neg_one);
    let is_inf = x.cmp_eq(pos_inf);
    let special = V::mask_or(V::mask_or(zero_or_nan, is_m1), V::mask_or(is_lt_m1, is_inf));
    let xs = V::select(special, zero, x);

    // Exact two-regime Dekker compensation `w + c == 1 + xs` for `|xs| < 2^53`.
    // For all `xs > -1.0`, `w = 1 + xs >= 2^-53` is strictly normal.
    let w = one.add(xs);
    let abs_x = xs.abs();
    let need_c = abs_x.cmp_lt(V::splat(TWO_POW_53_F64));
    let c_raw = V::select(abs_x.cmp_lt(one), one.sub(w).add(xs), xs.sub(w).add(one));
    let c = V::select(need_c, c_raw, zero);

    let ux = w.to_bits();
    let ux_rnd = V::bits_add(ux, V::splat_bits(HALF_BIN_F64));
    let exp_rnd = V::bits_shr_u_mant(ux_rnd);
    let k_bits = V::bits_sub(exp_rnd, V::splat_bits(BIAS_F64));
    let kf = V::from_small_int(k_bits);
    let m = V::from_bits(V::bits_add(
        V::bits_sub(ux, V::bits_shl_mant(exp_rnd)),
        V::splat_bits(ONE_BITS_F64),
    ));
    let idx = V::bits_and(V::bits_shr_u_ln_idx(ux_rnd), V::splat_bits(LN_IDX_MASK_F64));
    let (inv_c, ln_c_hi, ln_c_lo) = V::lookup_ln(&LN_16_F64, idx);

    let inv_2k_exp = V::select_bits(
        need_c,
        V::bits_sub(V::splat_bits(BIAS_F64), k_bits),
        V::splat_bits(BIAS_F64),
    );
    let inv_2k = V::from_bits(V::bits_shl_mant(inv_2k_exp));
    let r = m.fmadd(inv_c, neg_one);
    let dr = c.mul(inv_2k).mul(inv_c);
    let u = r.add(dr);
    let e_r = V::select(r.abs().cmp_gt(dr.abs()), r.sub(u).add(dr), dr.sub(u).add(r));

    let h = kf.fmadd(V::splat(LN2_HI_F64), ln_c_hi);
    let hi = h.add(u);
    let lo = u.sub(hi.sub(h));

    let u2 = u.mul(u);
    let u3 = u2.mul(u);
    let p = ln_poly_f64(u, u2);
    let corr = kf.fmadd(V::splat(LN2_LO_F64), ln_c_lo).add(e_r).add(lo);
    let y = hi.add(neg_half.mul(u).fmadd(u, u3.fmadd(p, corr)));

    V::select(
        zero_or_nan,
        x.add(x),
        V::select(
            is_lt_m1,
            V::splat(f64::NAN),
            V::select(
                is_m1,
                V::splat(f64::NEG_INFINITY),
                V::select(is_inf, pos_inf, y),
            ),
        ),
    )
}

#[inline(always)]
fn log1p_f64_pair<V: SimdFloat<Scalar = f64, ScalarBits = u64>>(x0: V, x1: V) -> (V, V) {
    let zero = V::splat(0.0);
    let one = V::splat(1.0);
    let neg_one = V::splat(-1.0);
    let neg_half = V::splat(-0.5);
    let pos_inf = V::splat(f64::INFINITY);

    let zn0 = V::mask_or(x0.cmp_eq(zero), x0.is_nan());
    let zn1 = V::mask_or(x1.cmp_eq(zero), x1.is_nan());
    let is_m1_0 = x0.cmp_eq(neg_one);
    let is_m1_1 = x1.cmp_eq(neg_one);
    let is_lt_m1_0 = x0.cmp_lt(neg_one);
    let is_lt_m1_1 = x1.cmp_lt(neg_one);
    let is_inf0 = x0.cmp_eq(pos_inf);
    let is_inf1 = x1.cmp_eq(pos_inf);
    let xs0 = V::select(
        V::mask_or(V::mask_or(zn0, is_m1_0), V::mask_or(is_lt_m1_0, is_inf0)),
        zero,
        x0,
    );
    let xs1 = V::select(
        V::mask_or(V::mask_or(zn1, is_m1_1), V::mask_or(is_lt_m1_1, is_inf1)),
        zero,
        x1,
    );

    let two53 = V::splat(TWO_POW_53_F64);
    let w0 = one.add(xs0);
    let w1 = one.add(xs1);
    let abs_x0 = xs0.abs();
    let abs_x1 = xs1.abs();
    let need_c0 = abs_x0.cmp_lt(two53);
    let need_c1 = abs_x1.cmp_lt(two53);
    let c_raw0 = V::select(
        abs_x0.cmp_lt(one),
        one.sub(w0).add(xs0),
        xs0.sub(w0).add(one),
    );
    let c_raw1 = V::select(
        abs_x1.cmp_lt(one),
        one.sub(w1).add(xs1),
        xs1.sub(w1).add(one),
    );
    let c0 = V::select(need_c0, c_raw0, zero);
    let c1 = V::select(need_c1, c_raw1, zero);

    let bias = V::splat_bits(BIAS_F64);
    let half_bin = V::splat_bits(HALF_BIN_F64);
    let one_bits = V::splat_bits(ONE_BITS_F64);
    let idx_mask = V::splat_bits(LN_IDX_MASK_F64);
    let ux0 = w0.to_bits();
    let ux1 = w1.to_bits();
    let ux_rnd0 = V::bits_add(ux0, half_bin);
    let ux_rnd1 = V::bits_add(ux1, half_bin);
    let exp_rnd0 = V::bits_shr_u_mant(ux_rnd0);
    let exp_rnd1 = V::bits_shr_u_mant(ux_rnd1);
    let k_bits0 = V::bits_sub(exp_rnd0, bias);
    let k_bits1 = V::bits_sub(exp_rnd1, bias);
    let kf0 = V::from_small_int(k_bits0);
    let kf1 = V::from_small_int(k_bits1);
    let m0 = V::from_bits(V::bits_add(
        V::bits_sub(ux0, V::bits_shl_mant(exp_rnd0)),
        one_bits,
    ));
    let m1 = V::from_bits(V::bits_add(
        V::bits_sub(ux1, V::bits_shl_mant(exp_rnd1)),
        one_bits,
    ));
    let idx0 = V::bits_and(V::bits_shr_u_ln_idx(ux_rnd0), idx_mask);
    let idx1 = V::bits_and(V::bits_shr_u_ln_idx(ux_rnd1), idx_mask);
    let (inv_c0, ln_c_hi0, ln_c_lo0) = V::lookup_ln(&LN_16_F64, idx0);
    let (inv_c1, ln_c_hi1, ln_c_lo1) = V::lookup_ln(&LN_16_F64, idx1);

    let inv_2k_0 = V::from_bits(V::bits_shl_mant(V::select_bits(
        need_c0,
        V::bits_sub(bias, k_bits0),
        bias,
    )));
    let inv_2k_1 = V::from_bits(V::bits_shl_mant(V::select_bits(
        need_c1,
        V::bits_sub(bias, k_bits1),
        bias,
    )));
    let r0 = m0.fmadd(inv_c0, neg_one);
    let r1 = m1.fmadd(inv_c1, neg_one);
    let dr0 = c0.mul(inv_2k_0).mul(inv_c0);
    let dr1 = c1.mul(inv_2k_1).mul(inv_c1);
    let u0 = r0.add(dr0);
    let u1 = r1.add(dr1);
    let e_r0 = V::select(
        r0.abs().cmp_gt(dr0.abs()),
        r0.sub(u0).add(dr0),
        dr0.sub(u0).add(r0),
    );
    let e_r1 = V::select(
        r1.abs().cmp_gt(dr1.abs()),
        r1.sub(u1).add(dr1),
        dr1.sub(u1).add(r1),
    );

    let ln2_hi = V::splat(LN2_HI_F64);
    let ln2_lo = V::splat(LN2_LO_F64);
    let h0 = kf0.fmadd(ln2_hi, ln_c_hi0);
    let h1 = kf1.fmadd(ln2_hi, ln_c_hi1);
    let hi0 = h0.add(u0);
    let hi1 = h1.add(u1);
    let lo0 = u0.sub(hi0.sub(h0));
    let lo1 = u1.sub(hi1.sub(h1));
    let corr0 = kf0.fmadd(ln2_lo, ln_c_lo0).add(e_r0).add(lo0);
    let corr1 = kf1.fmadd(ln2_lo, ln_c_lo1).add(e_r1).add(lo1);

    let u2_0 = u0.mul(u0);
    let u2_1 = u1.mul(u1);
    let p43_0 = u0.fmadd(V::splat(LC4_F64), V::splat(LC3_F64));
    let p43_1 = u1.fmadd(V::splat(LC4_F64), V::splat(LC3_F64));
    let p65_0 = u0.fmadd(V::splat(LC6_F64), V::splat(LC5_F64));
    let p65_1 = u1.fmadd(V::splat(LC6_F64), V::splat(LC5_F64));
    let p36_0 = u2_0.fmadd(p65_0, p43_0);
    let p36_1 = u2_1.fmadd(p65_1, p43_1);
    let p87_0 = u0.fmadd(V::splat(LC8_F64), V::splat(LC7_F64));
    let p87_1 = u1.fmadd(V::splat(LC8_F64), V::splat(LC7_F64));
    let p109_0 = u0.fmadd(V::splat(LC10_F64), V::splat(LC9_F64));
    let p109_1 = u1.fmadd(V::splat(LC10_F64), V::splat(LC9_F64));
    let p710_0 = u2_0.fmadd(p109_0, p87_0);
    let p710_1 = u2_1.fmadd(p109_1, p87_1);
    let u4_0 = u2_0.mul(u2_0);
    let u4_1 = u2_1.mul(u2_1);
    let p0 = u4_0.fmadd(p710_0, p36_0);
    let p1 = u4_1.fmadd(p710_1, p36_1);

    let u3_0 = u2_0.mul(u0);
    let u3_1 = u2_1.mul(u1);
    let y0 = hi0.add(neg_half.mul(u0).fmadd(u0, u3_0.fmadd(p0, corr0)));
    let y1 = hi1.add(neg_half.mul(u1).fmadd(u1, u3_1.fmadd(p1, corr1)));

    let qnan = V::splat(f64::NAN);
    let neg_inf = V::splat(f64::NEG_INFINITY);
    let out0 = V::select(
        zn0,
        x0.add(x0),
        V::select(
            is_lt_m1_0,
            qnan,
            V::select(is_m1_0, neg_inf, V::select(is_inf0, pos_inf, y0)),
        ),
    );
    let out1 = V::select(
        zn1,
        x1.add(x1),
        V::select(
            is_lt_m1_1,
            qnan,
            V::select(is_m1_1, neg_inf, V::select(is_inf1, pos_inf, y1)),
        ),
    );
    (out0, out1)
}

#[inline(always)]
fn log1p_f32_vec<V: SimdFloat<Scalar = f32, ScalarBits = u32>>(x: V) -> V {
    let zero = V::splat(0.0);
    let one = V::splat(1.0);
    let neg_one = V::splat(-1.0);
    let neg_half = V::splat(-0.5);
    let pos_inf = V::splat(f32::INFINITY);

    let zero_or_nan = V::mask_or(x.cmp_eq(zero), x.is_nan());
    let is_m1 = x.cmp_eq(neg_one);
    let is_lt_m1 = x.cmp_lt(neg_one);
    let is_inf = x.cmp_eq(pos_inf);
    let special = V::mask_or(V::mask_or(zero_or_nan, is_m1), V::mask_or(is_lt_m1, is_inf));
    let xs = V::select(special, zero, x);

    let w = one.add(xs);
    let abs_x = xs.abs();
    let need_c = abs_x.cmp_lt(V::splat(TWO_POW_24_F32));
    let c_raw = V::select(abs_x.cmp_lt(one), one.sub(w).add(xs), xs.sub(w).add(one));
    let c = V::select(need_c, c_raw, zero);

    let ux = w.to_bits();
    let ux_rnd = V::bits_add(ux, V::splat_bits(HALF_BIN_F32));
    let exp_rnd = V::bits_shr_u_mant(ux_rnd);
    let k_bits = V::bits_sub(exp_rnd, V::splat_bits(BIAS_F32));
    let kf = V::from_small_int(k_bits);
    let m = V::from_bits(V::bits_add(
        V::bits_sub(ux, V::bits_shl_mant(exp_rnd)),
        V::splat_bits(ONE_BITS_F32),
    ));
    let idx = V::bits_and(V::bits_shr_u_ln_idx(ux_rnd), V::splat_bits(LN_IDX_MASK_F32));
    let (inv_c, ln_c_hi, ln_c_lo) = V::lookup_ln(&LN_TABLE_F32, idx);

    let inv_2k_exp = V::select_bits(
        need_c,
        V::bits_sub(V::splat_bits(BIAS_F32), k_bits),
        V::splat_bits(BIAS_F32),
    );
    let inv_2k = V::from_bits(V::bits_shl_mant(inv_2k_exp));
    let r = m.fmadd(inv_c, neg_one);
    let dr = c.mul(inv_2k).mul(inv_c);
    let u = r.add(dr);
    let e_r = V::select(r.abs().cmp_gt(dr.abs()), r.sub(u).add(dr), dr.sub(u).add(r));

    let h = kf.fmadd(V::splat(LN2_HI_F32), ln_c_hi);
    let hi = h.add(u);
    let lo = u.sub(hi.sub(h));

    let u2 = u.mul(u);
    let u3 = u2.mul(u);
    let p = ln_poly_f32(u);
    let corr = kf.fmadd(V::splat(LN2_LO_F32), ln_c_lo).add(e_r).add(lo);
    let y = hi.add(neg_half.mul(u).fmadd(u, u3.fmadd(p, corr)));

    V::select(
        zero_or_nan,
        x.add(x),
        V::select(
            is_lt_m1,
            V::splat(f32::NAN),
            V::select(
                is_m1,
                V::splat(f32::NEG_INFINITY),
                V::select(is_inf, pos_inf, y),
            ),
        ),
    )
}

/// Compute `ln(x)` for each `f64` element of `src` and write results into `dst` (`< 1.0 ULP`).
///
/// # Errors
///
/// Returns [`crate::VmlError::LengthMismatch`] without modifying `dst` if
/// `src.len() != dst.len()`.
///
/// # Examples
///
/// ```
/// use linearspan_vml::ln_f64_into;
///
/// let src = [1.0_f64, core::f64::consts::E, 0.0, -1.0];
/// let mut dst = [0.0_f64; 4];
/// ln_f64_into(&src, &mut dst)?;
/// assert_eq!(dst[0], 0.0);
/// assert!((dst[1] - 1.0).abs() < 1e-15);
/// assert_eq!(dst[2], f64::NEG_INFINITY);
/// assert!(dst[3].is_nan());
/// # Ok::<(), linearspan_vml::VmlError>(())
/// ```
#[inline]
pub fn ln_f64_into(src: &[f64], dst: &mut [f64]) -> Result<()> {
    check_len(src.len(), dst.len())?;
    dispatch_f64_into(src, dst, LnF64Op);
    Ok(())
}

/// Compute `ln(x)` in place for each `f64` element of `buf` (`< 1.0 ULP`).
///
/// # Examples
///
/// ```
/// use linearspan_vml::ln_f64_in_place;
///
/// let mut buf = [1.0_f64, core::f64::consts::E];
/// ln_f64_in_place(&mut buf);
/// assert_eq!(buf[0], 0.0);
/// assert!((buf[1] - 1.0).abs() < 1e-15);
/// ```
#[inline]
pub fn ln_f64_in_place(buf: &mut [f64]) {
    dispatch_f64_in_place(buf, LnF64Op);
}

/// Compute `ln(x)` for each `f32` element of `src` and write results into `dst` (`< 1.0 ULP`).
///
/// # Errors
///
/// Returns [`crate::VmlError::LengthMismatch`] without modifying `dst` if
/// `src.len() != dst.len()`.
///
/// # Examples
///
/// ```
/// use linearspan_vml::ln_f32_into;
///
/// let src = [1.0_f32, core::f32::consts::E, 0.0, -1.0];
/// let mut dst = [0.0_f32; 4];
/// ln_f32_into(&src, &mut dst)?;
/// assert_eq!(dst[0], 0.0);
/// assert!((dst[1] - 1.0).abs() < 1e-6);
/// assert_eq!(dst[2], f32::NEG_INFINITY);
/// assert!(dst[3].is_nan());
/// # Ok::<(), linearspan_vml::VmlError>(())
/// ```
#[inline]
pub fn ln_f32_into(src: &[f32], dst: &mut [f32]) -> Result<()> {
    check_len(src.len(), dst.len())?;
    dispatch_f32_into(src, dst, LnF32Op);
    Ok(())
}

/// Compute `ln(x)` in place for each `f32` element of `buf` (`< 1.0 ULP`).
///
/// # Examples
///
/// ```
/// use linearspan_vml::ln_f32_in_place;
///
/// let mut buf = [1.0_f32, core::f32::consts::E];
/// ln_f32_in_place(&mut buf);
/// assert_eq!(buf[0], 0.0);
/// assert!((buf[1] - 1.0).abs() < 1e-6);
/// ```
#[inline]
pub fn ln_f32_in_place(buf: &mut [f32]) {
    dispatch_f32_in_place(buf, LnF32Op);
}

/// Compute `ln(1 + x)` for each `f64` element of `src` and write results into `dst` (`< 1.0 ULP`).
///
/// Preserves `-0.0` bitwise (`log1p(-0.0) == -0.0`) and avoids catastrophic cancellation
/// for small `|x|`.
///
/// # Errors
///
/// Returns [`crate::VmlError::LengthMismatch`] without modifying `dst` if
/// `src.len() != dst.len()`.
///
/// # Examples
///
/// ```
/// use linearspan_vml::log1p_f64_into;
///
/// let src = [-0.0_f64, 1e-16, -1.0, -2.0];
/// let mut dst = [0.0_f64; 4];
/// log1p_f64_into(&src, &mut dst)?;
/// assert_eq!(dst[0].to_bits(), (-0.0_f64).to_bits());
/// assert!((dst[1] - 1e-16).abs() < 1e-31);
/// assert_eq!(dst[2], f64::NEG_INFINITY);
/// assert!(dst[3].is_nan());
/// # Ok::<(), linearspan_vml::VmlError>(())
/// ```
#[inline]
pub fn log1p_f64_into(src: &[f64], dst: &mut [f64]) -> Result<()> {
    check_len(src.len(), dst.len())?;
    dispatch_f64_into(src, dst, Log1pF64Op);
    Ok(())
}

/// Compute `ln(1 + x)` in place for each `f64` element of `buf` (`< 1.0 ULP`).
///
/// # Examples
///
/// ```
/// use linearspan_vml::log1p_f64_in_place;
///
/// let mut buf = [-0.0_f64, 1e-16];
/// log1p_f64_in_place(&mut buf);
/// assert_eq!(buf[0].to_bits(), (-0.0_f64).to_bits());
/// assert!((buf[1] - 1e-16).abs() < 1e-31);
/// ```
#[inline]
pub fn log1p_f64_in_place(buf: &mut [f64]) {
    dispatch_f64_in_place(buf, Log1pF64Op);
}

/// Compute `ln(1 + x)` for each `f32` element of `src` and write results into `dst` (`< 1.0 ULP`).
///
/// Preserves `-0.0` bitwise (`log1p(-0.0) == -0.0`) and avoids catastrophic cancellation
/// for small `|x|`.
///
/// # Errors
///
/// Returns [`crate::VmlError::LengthMismatch`] without modifying `dst` if
/// `src.len() != dst.len()`.
///
/// # Examples
///
/// ```
/// use linearspan_vml::log1p_f32_into;
///
/// let src = [-0.0_f32, 1e-7, -1.0, -2.0];
/// let mut dst = [0.0_f32; 4];
/// log1p_f32_into(&src, &mut dst)?;
/// assert_eq!(dst[0].to_bits(), (-0.0_f32).to_bits());
/// assert!((dst[1] - 1e-7).abs() < 1e-13);
/// assert_eq!(dst[2], f32::NEG_INFINITY);
/// assert!(dst[3].is_nan());
/// # Ok::<(), linearspan_vml::VmlError>(())
/// ```
#[inline]
pub fn log1p_f32_into(src: &[f32], dst: &mut [f32]) -> Result<()> {
    check_len(src.len(), dst.len())?;
    dispatch_f32_into(src, dst, Log1pF32Op);
    Ok(())
}

/// Compute `ln(1 + x)` in place for each `f32` element of `buf` (`< 1.0 ULP`).
///
/// # Examples
///
/// ```
/// use linearspan_vml::log1p_f32_in_place;
///
/// let mut buf = [-0.0_f32, 1e-7];
/// log1p_f32_in_place(&mut buf);
/// assert_eq!(buf[0].to_bits(), (-0.0_f32).to_bits());
/// assert!((buf[1] - 1e-7).abs() < 1e-13);
/// ```
#[inline]
pub fn log1p_f32_in_place(buf: &mut [f32]) {
    dispatch_f32_in_place(buf, Log1pF32Op);
}
