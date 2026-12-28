//! Vectorized `pow` and `pow_scalar` kernels (`f64` & `f32`) certified `< 1.0 ULP`.
//!
//! Computes $x^y = 2^{y \cdot \log_2(x)}$ with extended-precision base-2 logarithm tables
//! (`LOG2_16_F64` / `LOG2_64_F32`), exact 1-FMA argument reduction, exact 1-ADD exponent
//! accumulation, `FastTwoSum`-normalized `(l_hi, l_lo)` double-double products, shared
//! `EXP2_16_{F64,F32}` Tang $2^{j/16}$ tables, and a cold `#[inline(never)]` IEEE-754-2019
//! special-value + single-rounding subnormal handler (`0`-ULP cross-ISA and Tier-1/Tier-2
//! bitwise parity, zero `unsafe` code).

use crate::error::{Result, check_binary_len, check_len};
use crate::exp::{
    EXP2_16_F32, EXP2_16_F64, RNE_SHIFT_F32, RNE_SHIFT_F32_BITS, RNE_SHIFT_F64, RNE_SHIFT_F64_BITS,
    exp_poly_f32, exp_poly_f64, scale_pow2_f32, scale_pow2_f64,
};
use crate::simd::scalar::{ScalarF32, ScalarF64};
use crate::simd::{
    BinaryF32Op, BinaryF64Op, Ln16Table, Ln64Table, SimdFloat, UnaryF32Op, UnaryF64Op,
    dispatch_binary_f32_in_place, dispatch_binary_f32_into, dispatch_binary_f64_in_place,
    dispatch_binary_f64_into, dispatch_f32_in_place, dispatch_f32_into, dispatch_f64_in_place,
    dispatch_f64_into,
};

// --- Certified binary64 constants (`from_bits` avoids lossy float literals) ---

const MIN_POSITIVE_F64: f64 = f64::from_bits(0x0010_0000_0000_0000);
const TWO_POW_54_F64: f64 = f64::from_bits(0x4350_0000_0000_0000);
const BIAS_F64: u64 = 1023;
const BIAS_SUB_F64: u64 = 1077;
const HALF_BIN_F64: u64 = 1_u64 << 47;
const ONE_BITS_F64: u64 = BIAS_F64 << 52;
const LN_IDX_MASK_F64: u64 = 0x0f;

const LOG2E_HI_F64: f64 = f64::from_bits(0x3ff7_1547_652b_82fe);
const LOG2E_LO_F64: f64 = f64::from_bits(0x3c77_77d0_ffda_0d24);
const NEG_HALF_LOG2E_HI_F64: f64 = f64::from_bits(0xbfe7_1547_652b_82fe);
const NEG_HALF_LOG2E_LO_F64: f64 = f64::from_bits(0xbc67_77d0_ffda_0d24);
const THIRD_LOG2E_HI_F64: f64 = f64::from_bits(0x3fde_c709_dc3a_03fd);
const THIRD_LOG2E_LO_F64: f64 = f64::from_bits(0x3c7d_27f0_5548_af0c);
const LN2_FULL_HI_F64: f64 = f64::from_bits(0x3fe6_2e42_fefa_39ef);
const LN2_FULL_LO_F64: f64 = f64::from_bits(0x3c7a_bc9e_3b39_803f);
const Y_SAFE_MAX_F64: f64 = f64::from_bits(0x43f0_0000_0000_0000); // 2^64

const POW_F64_OVER: f64 = 1026.0;
const POW_F64_SUB: f64 = -1021.0;
const POW_F64_UNDER: f64 = -1076.0;
const POW_F64_SUB_NF: f64 = -16352.0;

const L2C4_F64: f64 = f64::from_bits(0xbfd7_1547_652b_82fe);
const L2C5_F64: f64 = f64::from_bits(0x3fd2_776c_50ef_9ba8);
const L2C6_F64: f64 = f64::from_bits(0xbfce_c709_dc39_dc50);
const L2C7_F64: f64 = f64::from_bits(0x3fca_6176_2a9b_bffd);
const L2C8_F64: f64 = f64::from_bits(0xbfc7_1547_68a5_ecc9);
const L2C9_F64: f64 = f64::from_bits(0x3fc4_84af_877d_3bf6);
const L2C10_F64: f64 = f64::from_bits(0xbfc2_7753_a857_ebf4);
const L2C11_F64: f64 = f64::from_bits(0x3fc0_d22a_9978_b9c0);
const L2C12_F64: f64 = f64::from_bits(0xbfbf_381c_4717_d3fb);

static LOG2_16_F64: Ln16Table = Ln16Table::from_bits([
    (
        0x3ff0_0000_0000_0000,
        0x0000_0000_0000_0000,
        0x0000_0000_0000_0000,
    ),
    (
        0x3fee_0000_0000_0000,
        0x3fb7_d604_96cf_c000,
        0xbd12_ce63_12eb_b81d,
    ),
    (
        0x3fec_8000_0000_0000,
        0x3fc5_63dc_29ff_a000,
        0x3d39_6419_0e41_bca7,
    ),
    (
        0x3feb_0000_0000_0000,
        0x3fcf_5fd8_a906_4000,
        0xbd0c_b6f7_0109_b0f1,
    ),
    (
        0x3fe9_8000_0000_0000,
        0x3fd4_f6fb_b2ce_c000,
        0x3d36_61e3_93a1_6b95,
    ),
    (
        0x3fe8_8000_0000_0000,
        0x3fd8_a898_0abf_c000,
        0xbd26_6ccc_ab24_0e90,
    ),
    (
        0x3fe7_0000_0000_0000,
        0x3fde_7df5_fe53_9000,
        0xbd35_32c4_12ba_94db,
    ),
    (
        0x3fe6_0000_0000_0000,
        0x3fe1_4c56_0fe6_8800,
        0x3d37_c407_0507_99bf,
    ),
    (
        0x3fe5_8000_0000_0000,
        0x3fe2_5c0a_0463_c000,
        0xbd25_0520_a377_c7ec,
    ),
    (
        0x3fe4_8000_0000_0000,
        0x3fe4_8eef_1931_7800,
        0x3d29_0d43_956f_a5d8,
    ),
    (
        0x3fe3_8000_0000_0000,
        0x3fe6_ddfc_2a79_0000,
        0xbd3c_e609_16e5_2e91,
    ),
    (
        0x3fe3_0000_0000_0000,
        0x3fe8_10fa_51bf_6800,
        0xbd30_1447_51b3_314f,
    ),
    (
        0x3fe2_8000_0000_0000,
        0x3fe9_4c28_7492_c800,
        0xbd39_27df_c23d_9780,
    ),
    (
        0x3fe1_8000_0000_0000,
        0x3feb_dce9_dcc9_6000,
        0x3d28_71a7_610e_40bd,
    ),
    (
        0x3fe1_0000_0000_0000,
        0x3fed_3381_20a6_e000,
        0xbd33_167c_cc53_8261,
    ),
    (
        0x3fe0_8000_0000_0000,
        0x3fee_9452_c8a7_1000,
        0x3cf3_c676_4fc8_7b4a,
    ),
]);

// --- Certified binary32 constants ---

const MIN_POSITIVE_F32: f32 = f32::from_bits(0x0080_0000);
const TWO_POW_24_F32: f32 = f32::from_bits(0x4b80_0000);
const BIAS_F32: u32 = 127;
const BIAS_SUB_F32: u32 = 151;
const HALF_BIN_F32: u32 = 1_u32 << 16;
const ONE_BITS_F32: u32 = BIAS_F32 << 23;
const LN_IDX_MASK_F32: u32 = 0x3f;

const LOG2E_HI_F32: f32 = f32::from_bits(0x3fb8_aa3b);
const LOG2E_LO_F32: f32 = f32::from_bits(0x32a5_7060);
const NEG_HALF_LOG2E_HI_F32: f32 = f32::from_bits(0xbf38_aa3b);
const NEG_HALF_LOG2E_LO_F32: f32 = f32::from_bits(0xb225_7060);
const LN2_FULL_HI_F32: f32 = f32::from_bits(0x3f31_7218);
const LN2_FULL_LO_F32: f32 = f32::from_bits(0xb102_e308);
const Y_SAFE_MAX_F32: f32 = f32::from_bits(0x4f80_0000); // 2^32

const POW_F32_OVER: f32 = 130.0;
const POW_F32_SUB: f32 = -125.0;
const POW_F32_UNDER: f32 = -151.0;
const POW_F32_SUB_NF: f32 = -2016.0;

const L2C3_F32: f32 = f32::from_bits(0x3ef6_384f);
const L2C4_F32: f32 = f32::from_bits(0xbeb8_aa3a);
const L2C5_F32: f32 = f32::from_bits(0x3e93_bd5b);
const L2C6_F32: f32 = f32::from_bits(0xbe77_4b5d);

static LOG2_64_F32: Ln64Table = Ln64Table::from_bits([
    (0x3f80_0000, 0x0000_0000, 0x0000_0000),
    (0x3f7c_0000, 0x3cba_2000, 0xb48b_cf06),
    (0x3f78_0000, 0x3d3b_a000, 0xb656_6c4d),
    (0x3f74_0000, 0x3d8d_d800, 0x364a_9801),
    (0x3f71_0000, 0x3db2_6800, 0xb5ec_9fcc),
    (0x3f6e_0000, 0x3dd7_6800, 0x3664_6ada),
    (0x3f6a_0000, 0x3e04_c000, 0xb663_98d0),
    (0x3f66_0000, 0x3e1e_3800, 0xb513_5e64),
    (0x3f64_0000, 0x3e2b_2000, 0xb68f_5801),
    (0x3f60_0000, 0x3e45_4400, 0x3640_55fe),
    (0x3f5e_0000, 0x3e52_8400, 0x3625_aa69),
    (0x3f5a_0000, 0x3e6d_6000, 0x368b_4f91),
    (0x3f58_0000, 0x3e7b_0000, 0xb69d_5be7),
    (0x3f55_0000, 0x3e87_d400, 0x3590_0896),
    (0x3f52_0000, 0x3e92_4e00, 0x3652_b13d),
    (0x3f50_0000, 0x3e99_6000, 0xb48e_4789),
    (0x3f4d_0000, 0x3ea4_1c00, 0xb6d0_cb51),
    (0x3f4a_0000, 0x3eae_fe00, 0x36e7_8f75),
    (0x3f48_0000, 0x3eb6_5800, 0x3676_865d),
    (0x3f46_0000, 0x3ebd_c400, 0x36f8_1679),
    (0x3f43_0000, 0x3ec9_0c00, 0x3212_4dd4),
    (0x3f41_0000, 0x3ed0_aa00, 0xb687_5eb4),
    (0x3f3e_0000, 0x3edc_3c00, 0xb56a_1394),
    (0x3f3c_0000, 0x3ee4_0c00, 0x36ee_16a3),
    (0x3f3a_0000, 0x3eeb_f400, 0xb69f_aa1e),
    (0x3f38_0000, 0x3ef3_f000, 0xb620_1ac7),
    (0x3f36_0000, 0x3efc_0200, 0x362e_8d0d),
    (0x3f34_0000, 0x3f02_1600, 0xb5ad_1961),
    (0x3f32_0000, 0x3f06_3600, 0x36aa_f0c5),
    (0x3f30_0000, 0x3f0a_6300, 0xb69f_0197),
    (0x3f2e_0000, 0x3f0e_9b00, 0x3682_96b5),
    (0x3f2c_0000, 0x3f12_e000, 0x36a0_463c),
    (0x3f2b_0000, 0x3f15_0800, 0xb6c3_cbf9),
    (0x3f29_0000, 0x3f19_6000, 0xb50e_4789),
    (0x3f27_0000, 0x3f1d_c600, 0xb6e3_9706),
    (0x3f26_0000, 0x3f1f_fd00, 0x36d4_e74f),
    (0x3f24_0000, 0x3f24_7700, 0x36f1_9318),
    (0x3f22_0000, 0x3f29_0000, 0xb6d1_cfdf),
    (0x3f21_0000, 0x3f2b_4900, 0x3500_ecda),
    (0x3f1f_0000, 0x3f2f_e700, 0xb5c7_6361),
    (0x3f1e_0000, 0x3f32_3b00, 0x36d9_8ada),
    (0x3f1c_0000, 0x3f36_f000, 0xb5f5_61c1),
    (0x3f1b_0000, 0x3f39_5000, 0xb5b6_523e),
    (0x3f19_0000, 0x3f3e_1c00, 0xb62d_bb03),
    (0x3f18_0000, 0x3f40_8800, 0xb635_c813),
    (0x3f16_0000, 0x3f45_6c00, 0x360d_9e6d),
    (0x3f15_0000, 0x3f47_e500, 0xb6db_3765),
    (0x3f14_0000, 0x3f4a_6100, 0x3687_492c),
    (0x3f12_0000, 0x3f4f_6800, 0xb6af_40bc),
    (0x3f11_0000, 0x3f51_f100, 0x36f4_ac44),
    (0x3f10_0000, 0x3f54_8000, 0xb651_cfdf),
    (0x3f0e_0000, 0x3f59_aa00, 0x3630_ec3b),
    (0x3f0d_0000, 0x3f5c_4600, 0x36b9_a2ab),
    (0x3f0c_0000, 0x3f5e_e700, 0x369d_cc96),
    (0x3f0b_0000, 0x3f61_8d00, 0x359f_7403),
    (0x3f0a_0000, 0x3f64_3800, 0xb684_815b),
    (0x3f09_0000, 0x3f66_e700, 0x36bd_2374),
    (0x3f07_0000, 0x3f6c_5600, 0xb63f_74a0),
    (0x3f06_0000, 0x3f6f_1500, 0xb662_7e8a),
    (0x3f05_0000, 0x3f71_d900, 0x3428_deab),
    (0x3f04_0000, 0x3f74_a300, 0xb6d3_758f),
    (0x3f03_0000, 0x3f77_7200, 0xb6d1_d513),
    (0x3f02_0000, 0x3f7a_4600, 0x35d2_f47a),
    (0x3f01_0000, 0x3f7d_2000, 0x3657_a488),
]);

// --- Kernel dispatch marker structs ---

#[derive(Clone, Copy)]
pub(crate) struct PowF64Op;

#[derive(Clone, Copy)]
pub(crate) struct PowF32Op;

#[derive(Clone, Copy)]
pub(crate) struct PowScalarF64Op {
    pub(crate) exp: f64,
}

#[derive(Clone, Copy)]
pub(crate) struct PowScalarF32Op {
    pub(crate) exp: f32,
}

#[derive(Clone, Copy)]
struct PowOneF64Op;

#[derive(Clone, Copy)]
struct PowTwoF64Op;

#[derive(Clone, Copy)]
struct PowOneF32Op;

#[derive(Clone, Copy)]
struct PowTwoF32Op;

impl BinaryF64Op for PowF64Op {
    #[inline(always)]
    fn eval<V: SimdFloat<Scalar = f64, ScalarBits = u64>>(self, x: V, y: V) -> V {
        pow_f64_vec(x, y)
    }

    #[inline(always)]
    fn eval_pair<V: SimdFloat<Scalar = f64, ScalarBits = u64>>(
        self,
        x0: V,
        y0: V,
        x1: V,
        y1: V,
    ) -> (V, V) {
        if V::HAS_32_REGS {
            pow_f64_pair(x0, y0, x1, y1)
        } else {
            (pow_f64_vec(x0, y0), pow_f64_vec(x1, y1))
        }
    }
}

impl BinaryF32Op for PowF32Op {
    #[inline(always)]
    fn eval<V: SimdFloat<Scalar = f32, ScalarBits = u32>>(self, x: V, y: V) -> V {
        pow_f32_vec(x, y)
    }

    #[inline(always)]
    fn eval_pair<V: SimdFloat<Scalar = f32, ScalarBits = u32>>(
        self,
        x0: V,
        y0: V,
        x1: V,
        y1: V,
    ) -> (V, V) {
        if V::HAS_32_REGS {
            pow_f32_pair(x0, y0, x1, y1)
        } else {
            (pow_f32_vec(x0, y0), pow_f32_vec(x1, y1))
        }
    }
}

impl UnaryF64Op for PowScalarF64Op {
    #[inline(always)]
    fn eval<V: SimdFloat<Scalar = f64, ScalarBits = u64>>(self, x: V) -> V {
        pow_f64_vec(x, V::splat(self.exp))
    }

    #[inline(always)]
    fn eval_pair<V: SimdFloat<Scalar = f64, ScalarBits = u64>>(self, x0: V, x1: V) -> (V, V) {
        let y = V::splat(self.exp);
        if V::HAS_32_REGS {
            pow_f64_pair(x0, y, x1, y)
        } else {
            (pow_f64_vec(x0, y), pow_f64_vec(x1, y))
        }
    }
}

impl UnaryF32Op for PowScalarF32Op {
    #[inline(always)]
    fn eval<V: SimdFloat<Scalar = f32, ScalarBits = u32>>(self, x: V) -> V {
        pow_f32_vec(x, V::splat(self.exp))
    }

    #[inline(always)]
    fn eval_pair<V: SimdFloat<Scalar = f32, ScalarBits = u32>>(self, x0: V, x1: V) -> (V, V) {
        let y = V::splat(self.exp);
        if V::HAS_32_REGS {
            pow_f32_pair(x0, y, x1, y)
        } else {
            (pow_f32_vec(x0, y), pow_f32_vec(x1, y))
        }
    }
}

impl UnaryF64Op for PowOneF64Op {
    const UNROLL_4X: bool = true;

    #[inline(always)]
    fn eval<V: SimdFloat<Scalar = f64, ScalarBits = u64>>(self, x: V) -> V {
        x.mul(V::splat(1.0))
    }
}

impl UnaryF64Op for PowTwoF64Op {
    const UNROLL_4X: bool = true;

    #[inline(always)]
    fn eval<V: SimdFloat<Scalar = f64, ScalarBits = u64>>(self, x: V) -> V {
        x.mul(x)
    }
}

impl UnaryF32Op for PowOneF32Op {
    const UNROLL_4X: bool = true;

    #[inline(always)]
    fn eval<V: SimdFloat<Scalar = f32, ScalarBits = u32>>(self, x: V) -> V {
        x.mul(V::splat(1.0))
    }
}

impl UnaryF32Op for PowTwoF32Op {
    const UNROLL_4X: bool = true;

    #[inline(always)]
    fn eval<V: SimdFloat<Scalar = f32, ScalarBits = u32>>(self, x: V) -> V {
        x.mul(x)
    }
}

// --- Pure-Rust bitwise integer-parity classifier (`0` libm FFI, 100% Miri-native) ---

#[derive(Clone, Copy, PartialEq, Eq)]
enum IntParity {
    None,
    Odd,
    Even,
}

#[inline]
fn classify_int_f64(y: f64) -> IntParity {
    let uy = y.abs().to_bits();
    let exp = ((uy >> 52) as i32) - 1023;
    if exp < 0 {
        return IntParity::None;
    }
    if exp >= 53 {
        return IntParity::Even;
    }
    let shift = (52 - exp) as u32;
    let sig = (1_u64 << 52) | (uy & ((1_u64 << 52) - 1));
    let frac_mask = (1_u64 << shift) - 1;
    if (sig & frac_mask) != 0 {
        IntParity::None
    } else if ((sig >> shift) & 1) != 0 {
        IntParity::Odd
    } else {
        IntParity::Even
    }
}

#[inline]
fn classify_int_f32(y: f32) -> IntParity {
    let uy = y.abs().to_bits();
    let exp = ((uy >> 23) as i32) - 127;
    if exp < 0 {
        return IntParity::None;
    }
    if exp >= 24 {
        return IntParity::Even;
    }
    let shift = (23 - exp) as u32;
    let sig = (1_u32 << 23) | (uy & ((1_u32 << 23) - 1));
    let frac_mask = (1_u32 << shift) - 1;
    if (sig & frac_mask) != 0 {
        IntParity::None
    } else if ((sig >> shift) & 1) != 0 {
        IntParity::Odd
    } else {
        IntParity::Even
    }
}

// --- Shared core log2 & exp2 building blocks (mechanical 0-ULP SIMD/scalar parity) ---

#[inline(always)]
fn pow_log2_f64<V: SimdFloat<Scalar = f64, ScalarBits = u64>>(
    m: V,
    kf: V,
    inv_c: V,
    log2_c_hi: V,
    log2_c_lo: V,
) -> (V, V) {
    let u = m.fmadd(inv_c, V::splat(-1.0));
    let h = kf.add(log2_c_hi);

    let c1_hi = V::splat(LOG2E_HI_F64);
    let c2_hi = V::splat(NEG_HALF_LOG2E_HI_F64);
    let c3_hi = V::splat(THIRD_LOG2E_HI_F64);

    let t1_hi = u.mul(c1_hi);
    let t1_lo = u.fmadd(V::splat(LOG2E_LO_F64), u.fmadd(c1_hi, t1_hi.neg()));

    let u2_hi = u.mul(u);
    let u2_lo = u.fmadd(u, u2_hi.neg());
    let t2_hi = u2_hi.mul(c2_hi);
    let t2_lo = u2_hi.fmadd(
        V::splat(NEG_HALF_LOG2E_LO_F64),
        u2_lo.fmadd(c2_hi, u2_hi.fmadd(c2_hi, t2_hi.neg())),
    );

    let u3 = u2_hi.mul(u);
    let t3_hi = u3.mul(c3_hi);
    let t3_lo = u3.fmadd(V::splat(THIRD_LOG2E_LO_F64), u3.fmadd(c3_hi, t3_hi.neg()));

    let u4 = u2_hi.mul(u2_hi);
    let p45 = u.fmadd(V::splat(L2C5_F64), V::splat(L2C4_F64));
    let p67 = u.fmadd(V::splat(L2C7_F64), V::splat(L2C6_F64));
    let p89 = u.fmadd(V::splat(L2C9_F64), V::splat(L2C8_F64));
    let p1011 = u.fmadd(V::splat(L2C11_F64), V::splat(L2C10_F64));
    let p47 = u2_hi.fmadd(p67, p45);
    let p811 = u2_hi.fmadd(p1011, p89);
    let p812 = u4.fmadd(V::splat(L2C12_F64), p811);
    let tail = u4.mul(u4.fmadd(p812, p47));

    // Exact FastTwoSum chain: |t1_hi| >= |t2_hi| >= |t3_hi|, and h == 0 or |h| > |s123|.
    let s12 = t1_hi.add(t2_hi);
    let e12 = t2_hi.sub(s12.sub(t1_hi));
    let s123 = s12.add(t3_hi);
    let e3 = t3_hi.sub(s123.sub(s12));
    let hi0 = h.add(s123);
    let eh = s123.sub(hi0.sub(h));
    let lo0 = eh
        .add(e12)
        .add(e3.add(t1_lo))
        .add(t2_lo.add(t3_lo).add(tail.add(log2_c_lo)));
    let l_hi = hi0.add(lo0);
    let l_lo = lo0.sub(l_hi.sub(hi0));
    (l_hi, l_lo)
}

#[inline(always)]
fn pow_exp2_reduce_f64<V: SimdFloat<Scalar = f64, ScalarBits = u64>>(
    p_hi: V,
    p_lo: V,
    zc: V,
) -> (V, V, V, V::Bits) {
    let rne = V::splat(RNE_SHIFT_F64);
    let q = zc.fmadd(V::splat(16.0), rne);
    let n_bits = V::bits_sub(q.to_bits(), V::splat_bits(RNE_SHIFT_F64_BITS));
    let nf = q.sub(rne);
    let j = V::bits_and(n_bits, V::splat_bits(15));
    let k_shl4 = V::bits_sub(n_bits, j);

    let d_hi = nf.fnmadd(V::splat(0.0625), p_hi);
    let d = d_hi.add(p_lo);
    let d_rem = p_lo.sub(d.sub(d_hi));
    let ln2_hi = V::splat(LN2_FULL_HI_F64);
    let r_hi = d.mul(ln2_hi);
    let r_lo = d
        .fmadd(ln2_hi, r_hi.neg())
        .add(d.fmadd(V::splat(LN2_FULL_LO_F64), d_rem.mul(ln2_hi)));

    let (t_hi, t_lo) = V::lookup_exp_16(&EXP2_16_F64, j);
    let r2 = r_hi.mul(r_hi);
    let p = exp_poly_f64(r_hi, r2);
    let q_exp = r_hi.add(r2.fmadd(p, r_lo));
    let d_mant = t_hi.fmadd(q_exp, t_lo);
    (t_hi, d_mant, nf, k_shl4)
}

#[inline(always)]
fn pow_log2_f32<V: SimdFloat<Scalar = f32, ScalarBits = u32>>(
    m: V,
    kf: V,
    inv_c: V,
    log2_c_hi: V,
    log2_c_lo: V,
) -> (V, V) {
    let u = m.fmadd(inv_c, V::splat(-1.0));
    let h = kf.add(log2_c_hi);

    let c1_hi = V::splat(LOG2E_HI_F32);
    let c2_hi = V::splat(NEG_HALF_LOG2E_HI_F32);

    let t1_hi = u.mul(c1_hi);
    let t1_lo = u.fmadd(V::splat(LOG2E_LO_F32), u.fmadd(c1_hi, t1_hi.neg()));

    let u2_hi = u.mul(u);
    let u2_lo = u.fmadd(u, u2_hi.neg());
    let t2_hi = u2_hi.mul(c2_hi);
    let t2_lo = u2_hi.fmadd(
        V::splat(NEG_HALF_LOG2E_LO_F32),
        u2_lo.fmadd(c2_hi, u2_hi.fmadd(c2_hi, t2_hi.neg())),
    );

    let u3 = u2_hi.mul(u);
    let p34 = u.fmadd(V::splat(L2C4_F32), V::splat(L2C3_F32));
    let p56 = u.fmadd(V::splat(L2C6_F32), V::splat(L2C5_F32));
    let tail = u3.mul(u2_hi.fmadd(p56, p34));

    let s12 = t1_hi.add(t2_hi);
    let e12 = t2_hi.sub(s12.sub(t1_hi));
    let hi0 = h.add(s12);
    let eh = s12.sub(hi0.sub(h));
    let hi1 = hi0.add(tail);
    let et = tail.sub(hi1.sub(hi0));
    let lo_sum = eh.add(e12).add(et.add(t1_lo)).add(t2_lo.add(log2_c_lo));
    let l_hi = hi1.add(lo_sum);
    let l_lo = lo_sum.sub(l_hi.sub(hi1));
    (l_hi, l_lo)
}

#[inline(always)]
fn pow_exp2_reduce_f32<V: SimdFloat<Scalar = f32, ScalarBits = u32>>(
    p_hi: V,
    p_lo: V,
    zc: V,
) -> (V, V, V, V::Bits) {
    let rne = V::splat(RNE_SHIFT_F32);
    let q = zc.fmadd(V::splat(16.0), rne);
    let n_bits = V::bits_sub(q.to_bits(), V::splat_bits(RNE_SHIFT_F32_BITS));
    let nf = q.sub(rne);
    let j = V::bits_and(n_bits, V::splat_bits(15));
    let k_shl4 = V::bits_sub(n_bits, j);

    let d_hi = nf.fnmadd(V::splat(0.0625), p_hi);
    let d = d_hi.add(p_lo);
    let d_rem = p_lo.sub(d.sub(d_hi));
    let ln2_hi = V::splat(LN2_FULL_HI_F32);
    let r_hi = d.mul(ln2_hi);
    let r_lo = d
        .fmadd(ln2_hi, r_hi.neg())
        .add(d.fmadd(V::splat(LN2_FULL_LO_F32), d_rem.mul(ln2_hi)));

    let (t_hi, t_lo) = V::lookup_exp_16(&EXP2_16_F32, j);
    let r2 = r_hi.mul(r_hi);
    let p = exp_poly_f32(r_hi);
    let q_exp = r_hi.add(r2.fmadd(p, r_lo));
    let d_mant = t_hi.fmadd(q_exp, t_lo);
    (t_hi, d_mant, nf, k_shl4)
}

// --- Cold IEEE-754-2019 special-value + single-rounding subnormal handlers ---

#[inline]
fn pow_pos_scalar_f64(x: f64, y: f64) -> f64 {
    if x == 1.0 {
        return 1.0;
    }
    if y.abs() > Y_SAFE_MAX_F64 {
        return if (x > 1.0) == (y > 0.0) {
            f64::INFINITY
        } else {
            0.0
        };
    }

    let is_sub = x < MIN_POSITIVE_F64;
    let wn = if is_sub { x * TWO_POW_54_F64 } else { x };
    let bias = if is_sub { BIAS_SUB_F64 } else { BIAS_F64 };

    let ux = wn.to_bits();
    let ux_rnd = ux.wrapping_add(HALF_BIN_F64);
    let exp_rnd = ux_rnd >> 52;
    let k_bits = exp_rnd.wrapping_sub(bias);
    let kf = ScalarF64::from_small_int(k_bits);
    let m = ScalarF64(f64::from_bits(
        ux.wrapping_sub(exp_rnd << 52).wrapping_add(ONE_BITS_F64),
    ));
    let idx = (ux_rnd >> 48) & LN_IDX_MASK_F64;
    let (inv_c, log2_c_hi, log2_c_lo) = ScalarF64::lookup_ln(&LOG2_16_F64, idx);

    let (l_hi, l_lo) = pow_log2_f64(m, kf, inv_c, log2_c_hi, log2_c_lo);
    let ys = ScalarF64(y);
    let p_hi = ys.mul(l_hi);
    let p_lo = ys.fmadd(l_lo, ys.fmadd(l_hi, p_hi.neg()));
    let z_sum = p_hi.add(p_lo);

    if z_sum.0 > POW_F64_OVER {
        return f64::INFINITY;
    }
    if z_sum.0 < POW_F64_UNDER {
        return 0.0;
    }

    let (t_hi, d_mant, nf, k_shl4) = pow_exp2_reduce_f64(p_hi, p_lo, z_sum);
    if nf.0 <= POW_F64_SUB_NF {
        let k_int = (k_shl4 as i64) >> 4;
        if k_int < -1076 {
            return 0.0;
        }
        let s_sub = f64::from_bits(((k_int + 1022 + 1023) as u64) << 52);
        let ts = t_hi.0 * s_sub;
        let dm = d_mant.0 * s_sub;
        if ts + dm < 1.0 {
            let a = 1.0 + ts;
            let da = ts - (a - 1.0);
            ((a + (da + dm)) - 1.0) * MIN_POSITIVE_F64
        } else {
            (ts + dm) * MIN_POSITIVE_F64
        }
    } else {
        scale_pow2_f64(t_hi.add(d_mant), k_shl4).0
    }
}

#[cold]
#[inline(never)]
fn pow_special_f64(x: f64, y: f64) -> f64 {
    if y == 0.0 {
        return 1.0;
    }
    if x == 1.0 {
        return 1.0;
    }
    if x.is_nan() || y.is_nan() {
        return (x + x) + (y + y);
    }
    if y == 1.0 {
        return x;
    }
    if y == 2.0 {
        return x * x;
    }
    if !y.is_finite() {
        let ax = x.abs();
        if ax == 1.0 {
            return 1.0;
        }
        return if (ax > 1.0) == (y > 0.0) {
            f64::INFINITY
        } else {
            0.0
        };
    }
    let parity = classify_int_f64(y);
    let odd_neg = x.is_sign_negative() && matches!(parity, IntParity::Odd);
    if x == 0.0 {
        return if y > 0.0 {
            if odd_neg { -0.0 } else { 0.0 }
        } else if odd_neg {
            f64::NEG_INFINITY
        } else {
            f64::INFINITY
        };
    }
    if !x.is_finite() {
        return if y > 0.0 {
            if odd_neg {
                f64::NEG_INFINITY
            } else {
                f64::INFINITY
            }
        } else if odd_neg {
            -0.0
        } else {
            0.0
        };
    }
    if x < 0.0 {
        return match parity {
            IntParity::None => f64::NAN,
            IntParity::Even => pow_pos_scalar_f64(x.abs(), y),
            IntParity::Odd => -pow_pos_scalar_f64(x.abs(), y),
        };
    }
    pow_pos_scalar_f64(x, y)
}

#[inline]
fn pow_pos_scalar_f32(x: f32, y: f32) -> f32 {
    if x == 1.0 {
        return 1.0;
    }
    if y.abs() > Y_SAFE_MAX_F32 {
        return if (x > 1.0) == (y > 0.0) {
            f32::INFINITY
        } else {
            0.0
        };
    }

    let is_sub = x < MIN_POSITIVE_F32;
    let wn = if is_sub { x * TWO_POW_24_F32 } else { x };
    let bias = if is_sub { BIAS_SUB_F32 } else { BIAS_F32 };

    let ux = wn.to_bits();
    let ux_rnd = ux.wrapping_add(HALF_BIN_F32);
    let exp_rnd = ux_rnd >> 23;
    let k_bits = exp_rnd.wrapping_sub(bias);
    let kf = ScalarF32::from_small_int(k_bits);
    let m = ScalarF32(f32::from_bits(
        ux.wrapping_sub(exp_rnd << 23).wrapping_add(ONE_BITS_F32),
    ));
    let idx = (ux_rnd >> 17) & LN_IDX_MASK_F32;
    let (inv_c, log2_c_hi, log2_c_lo) = ScalarF32::lookup_ln(&LOG2_64_F32, idx);

    let (l_hi, l_lo) = pow_log2_f32(m, kf, inv_c, log2_c_hi, log2_c_lo);
    let ys = ScalarF32(y);
    let p_hi = ys.mul(l_hi);
    let p_lo = ys.fmadd(l_lo, ys.fmadd(l_hi, p_hi.neg()));
    let z_sum = p_hi.add(p_lo);

    if z_sum.0 > POW_F32_OVER {
        return f32::INFINITY;
    }
    if z_sum.0 < POW_F32_UNDER {
        return 0.0;
    }

    let (t_hi, d_mant, nf, k_shl4) = pow_exp2_reduce_f32(p_hi, p_lo, z_sum);
    if nf.0 <= POW_F32_SUB_NF {
        let k_int = (k_shl4 as i32) >> 4;
        if k_int < -151 {
            return 0.0;
        }
        let s_sub = f32::from_bits(((k_int + 126 + 127) as u32) << 23);
        let ts = t_hi.0 * s_sub;
        let dm = d_mant.0 * s_sub;
        if ts + dm < 1.0 {
            let a = 1.0 + ts;
            let da = ts - (a - 1.0);
            ((a + (da + dm)) - 1.0) * MIN_POSITIVE_F32
        } else {
            (ts + dm) * MIN_POSITIVE_F32
        }
    } else {
        scale_pow2_f32(t_hi.add(d_mant), k_shl4).0
    }
}

#[cold]
#[inline(never)]
fn pow_special_f32(x: f32, y: f32) -> f32 {
    if y == 0.0 {
        return 1.0;
    }
    if x == 1.0 {
        return 1.0;
    }
    if x.is_nan() || y.is_nan() {
        return (x + x) + (y + y);
    }
    if y == 1.0 {
        return x;
    }
    if y == 2.0 {
        return x * x;
    }
    if !y.is_finite() {
        let ax = x.abs();
        if ax == 1.0 {
            return 1.0;
        }
        return if (ax > 1.0) == (y > 0.0) {
            f32::INFINITY
        } else {
            0.0
        };
    }
    let parity = classify_int_f32(y);
    let odd_neg = x.is_sign_negative() && matches!(parity, IntParity::Odd);
    if x == 0.0 {
        return if y > 0.0 {
            if odd_neg { -0.0 } else { 0.0 }
        } else if odd_neg {
            f32::NEG_INFINITY
        } else {
            f32::INFINITY
        };
    }
    if !x.is_finite() {
        return if y > 0.0 {
            if odd_neg {
                f32::NEG_INFINITY
            } else {
                f32::INFINITY
            }
        } else if odd_neg {
            -0.0
        } else {
            0.0
        };
    }
    if x < 0.0 {
        return match parity {
            IntParity::None => f32::NAN,
            IntParity::Even => pow_pos_scalar_f32(x.abs(), y),
            IntParity::Odd => -pow_pos_scalar_f32(x.abs(), y),
        };
    }
    pow_pos_scalar_f32(x, y)
}

// --- Vectorized single-stream & 2-stream lockstep kernels ---

#[inline(always)]
fn pow_f64_vec<V: SimdFloat<Scalar = f64, ScalarBits = u64>>(x: V, y: V) -> V {
    let zero = V::splat(0.0);
    let one = V::splat(1.0);
    let two = V::splat(2.0);

    let special_in = V::mask_or(
        V::mask_or(x.is_nan(), y.is_nan()),
        V::mask_or(
            V::mask_or(
                x.cmp_lt(V::splat(MIN_POSITIVE_F64)),
                x.cmp_gt(V::splat(f64::MAX)),
            ),
            y.abs().cmp_gt(V::splat(Y_SAFE_MAX_F64)),
        ),
    );
    let xs = V::select(special_in, one, x);
    let ys = V::select(special_in, zero, y);

    let ux = xs.to_bits();
    let ux_rnd = V::bits_add(ux, V::splat_bits(HALF_BIN_F64));
    let exp_rnd = V::bits_shr_u_mant(ux_rnd);
    let k_bits = V::bits_sub(exp_rnd, V::splat_bits(BIAS_F64));
    let kf = V::from_small_int(k_bits);
    let m = V::from_bits(V::bits_add(
        V::bits_sub(ux, V::bits_shl_mant(exp_rnd)),
        V::splat_bits(ONE_BITS_F64),
    ));
    let idx = V::bits_and(V::bits_shr_u_ln_idx(ux_rnd), V::splat_bits(LN_IDX_MASK_F64));
    let (inv_c, log2_c_hi, log2_c_lo) = V::lookup_ln(&LOG2_16_F64, idx);

    let (l_hi, l_lo) = pow_log2_f64(m, kf, inv_c, log2_c_hi, log2_c_lo);
    let p_hi_raw = ys.mul(l_hi);
    let p_lo_raw = ys.fmadd(l_lo, ys.fmadd(l_hi, p_hi_raw.neg()));
    let z_sum = p_hi_raw.add(p_lo_raw);

    let over = z_sum.cmp_gt(V::splat(POW_F64_OVER));
    let sub_or_under = z_sum.cmp_lt(V::splat(POW_F64_SUB));
    let out_of_range = V::mask_or(over, sub_or_under);
    let p_hi = V::select(out_of_range, zero, p_hi_raw);
    let p_lo = V::select(out_of_range, zero, p_lo_raw);
    let zc = V::select(out_of_range, zero, z_sum);

    let (t_hi, d_mant, _nf, k_shl4) = pow_exp2_reduce_f64(p_hi, p_lo, zc);
    let scaled = V::select(
        over,
        V::splat(f64::INFINITY),
        scale_pow2_f64(t_hi.add(d_mant), k_shl4),
    );
    let out = V::select(
        y.cmp_eq(zero),
        one,
        V::select(y.cmp_eq(one), x, V::select(y.cmp_eq(two), x.mul(x), scaled)),
    );

    let special = V::mask_or(special_in, sub_or_under);
    if V::any_mask(special) {
        V::patch_special(special, out, x, y, pow_special_f64)
    } else {
        out
    }
}

#[inline(always)]
fn pow_f64_pair<V: SimdFloat<Scalar = f64, ScalarBits = u64>>(
    x0: V,
    y0: V,
    x1: V,
    y1: V,
) -> (V, V) {
    let zero = V::splat(0.0);
    let one = V::splat(1.0);
    let two = V::splat(2.0);
    let min_pos = V::splat(MIN_POSITIVE_F64);
    let max_fin = V::splat(f64::MAX);
    let y_safe = V::splat(Y_SAFE_MAX_F64);

    let special_in0 = V::mask_or(
        V::mask_or(x0.is_nan(), y0.is_nan()),
        V::mask_or(
            V::mask_or(x0.cmp_lt(min_pos), x0.cmp_gt(max_fin)),
            y0.abs().cmp_gt(y_safe),
        ),
    );
    let special_in1 = V::mask_or(
        V::mask_or(x1.is_nan(), y1.is_nan()),
        V::mask_or(
            V::mask_or(x1.cmp_lt(min_pos), x1.cmp_gt(max_fin)),
            y1.abs().cmp_gt(y_safe),
        ),
    );
    let xs0 = V::select(special_in0, one, x0);
    let xs1 = V::select(special_in1, one, x1);
    let ys0 = V::select(special_in0, zero, y0);
    let ys1 = V::select(special_in1, zero, y1);

    let half_bin = V::splat_bits(HALF_BIN_F64);
    let bias = V::splat_bits(BIAS_F64);
    let one_bits = V::splat_bits(ONE_BITS_F64);
    let idx_mask = V::splat_bits(LN_IDX_MASK_F64);
    let ux0 = xs0.to_bits();
    let ux1 = xs1.to_bits();
    let ux_rnd0 = V::bits_add(ux0, half_bin);
    let ux_rnd1 = V::bits_add(ux1, half_bin);
    let exp_rnd0 = V::bits_shr_u_mant(ux_rnd0);
    let exp_rnd1 = V::bits_shr_u_mant(ux_rnd1);
    let kf0 = V::from_small_int(V::bits_sub(exp_rnd0, bias));
    let kf1 = V::from_small_int(V::bits_sub(exp_rnd1, bias));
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
    let (inv_c0, l2hi0, l2lo0) = V::lookup_ln(&LOG2_16_F64, idx0);
    let (inv_c1, l2hi1, l2lo1) = V::lookup_ln(&LOG2_16_F64, idx1);

    let (l_hi0, l_lo0) = pow_log2_f64(m0, kf0, inv_c0, l2hi0, l2lo0);
    let (l_hi1, l_lo1) = pow_log2_f64(m1, kf1, inv_c1, l2hi1, l2lo1);

    let p_hi_raw0 = ys0.mul(l_hi0);
    let p_hi_raw1 = ys1.mul(l_hi1);
    let p_lo_raw0 = ys0.fmadd(l_lo0, ys0.fmadd(l_hi0, p_hi_raw0.neg()));
    let p_lo_raw1 = ys1.fmadd(l_lo1, ys1.fmadd(l_hi1, p_hi_raw1.neg()));
    let z_sum0 = p_hi_raw0.add(p_lo_raw0);
    let z_sum1 = p_hi_raw1.add(p_lo_raw1);

    let over_lim = V::splat(POW_F64_OVER);
    let sub_lim = V::splat(POW_F64_SUB);
    let over0 = z_sum0.cmp_gt(over_lim);
    let over1 = z_sum1.cmp_gt(over_lim);
    let sub_or_under0 = z_sum0.cmp_lt(sub_lim);
    let sub_or_under1 = z_sum1.cmp_lt(sub_lim);
    let oor0 = V::mask_or(over0, sub_or_under0);
    let oor1 = V::mask_or(over1, sub_or_under1);
    let p_hi0 = V::select(oor0, zero, p_hi_raw0);
    let p_hi1 = V::select(oor1, zero, p_hi_raw1);
    let p_lo0 = V::select(oor0, zero, p_lo_raw0);
    let p_lo1 = V::select(oor1, zero, p_lo_raw1);
    let zc0 = V::select(oor0, zero, z_sum0);
    let zc1 = V::select(oor1, zero, z_sum1);

    let (t_hi0, d_mant0, _nf0, k_shl4_0) = pow_exp2_reduce_f64(p_hi0, p_lo0, zc0);
    let (t_hi1, d_mant1, _nf1, k_shl4_1) = pow_exp2_reduce_f64(p_hi1, p_lo1, zc1);

    let inf = V::splat(f64::INFINITY);
    let scaled0 = V::select(over0, inf, scale_pow2_f64(t_hi0.add(d_mant0), k_shl4_0));
    let scaled1 = V::select(over1, inf, scale_pow2_f64(t_hi1.add(d_mant1), k_shl4_1));
    let mut out0 = V::select(
        y0.cmp_eq(zero),
        one,
        V::select(
            y0.cmp_eq(one),
            x0,
            V::select(y0.cmp_eq(two), x0.mul(x0), scaled0),
        ),
    );
    let mut out1 = V::select(
        y1.cmp_eq(zero),
        one,
        V::select(
            y1.cmp_eq(one),
            x1,
            V::select(y1.cmp_eq(two), x1.mul(x1), scaled1),
        ),
    );

    let special0 = V::mask_or(special_in0, sub_or_under0);
    let special1 = V::mask_or(special_in1, sub_or_under1);
    if V::any_mask(V::mask_or(special0, special1)) {
        if V::any_mask(special0) {
            out0 = V::patch_special(special0, out0, x0, y0, pow_special_f64);
        }
        if V::any_mask(special1) {
            out1 = V::patch_special(special1, out1, x1, y1, pow_special_f64);
        }
    }
    (out0, out1)
}

#[inline(always)]
fn pow_f32_vec<V: SimdFloat<Scalar = f32, ScalarBits = u32>>(x: V, y: V) -> V {
    let zero = V::splat(0.0);
    let one = V::splat(1.0);
    let two = V::splat(2.0);

    let special_in = V::mask_or(
        V::mask_or(x.is_nan(), y.is_nan()),
        V::mask_or(
            V::mask_or(
                x.cmp_lt(V::splat(MIN_POSITIVE_F32)),
                x.cmp_gt(V::splat(f32::MAX)),
            ),
            y.abs().cmp_gt(V::splat(Y_SAFE_MAX_F32)),
        ),
    );
    let xs = V::select(special_in, one, x);
    let ys = V::select(special_in, zero, y);

    let ux = xs.to_bits();
    let ux_rnd = V::bits_add(ux, V::splat_bits(HALF_BIN_F32));
    let exp_rnd = V::bits_shr_u_mant(ux_rnd);
    let k_bits = V::bits_sub(exp_rnd, V::splat_bits(BIAS_F32));
    let kf = V::from_small_int(k_bits);
    let m = V::from_bits(V::bits_add(
        V::bits_sub(ux, V::bits_shl_mant(exp_rnd)),
        V::splat_bits(ONE_BITS_F32),
    ));
    let idx = V::bits_and(V::bits_shr_u_ln_idx(ux_rnd), V::splat_bits(LN_IDX_MASK_F32));
    let (inv_c, log2_c_hi, log2_c_lo) = V::lookup_ln(&LOG2_64_F32, idx);

    let (l_hi, l_lo) = pow_log2_f32(m, kf, inv_c, log2_c_hi, log2_c_lo);
    let p_hi_raw = ys.mul(l_hi);
    let p_lo_raw = ys.fmadd(l_lo, ys.fmadd(l_hi, p_hi_raw.neg()));
    let z_sum = p_hi_raw.add(p_lo_raw);

    let over = z_sum.cmp_gt(V::splat(POW_F32_OVER));
    let sub_or_under = z_sum.cmp_lt(V::splat(POW_F32_SUB));
    let out_of_range = V::mask_or(over, sub_or_under);
    let p_hi = V::select(out_of_range, zero, p_hi_raw);
    let p_lo = V::select(out_of_range, zero, p_lo_raw);
    let zc = V::select(out_of_range, zero, z_sum);

    let (t_hi, d_mant, _nf, k_shl4) = pow_exp2_reduce_f32(p_hi, p_lo, zc);
    let scaled = V::select(
        over,
        V::splat(f32::INFINITY),
        scale_pow2_f32(t_hi.add(d_mant), k_shl4),
    );
    let out = V::select(
        y.cmp_eq(zero),
        one,
        V::select(y.cmp_eq(one), x, V::select(y.cmp_eq(two), x.mul(x), scaled)),
    );

    let special = V::mask_or(special_in, sub_or_under);
    if V::any_mask(special) {
        V::patch_special(special, out, x, y, pow_special_f32)
    } else {
        out
    }
}

#[inline(always)]
fn pow_f32_pair<V: SimdFloat<Scalar = f32, ScalarBits = u32>>(
    x0: V,
    y0: V,
    x1: V,
    y1: V,
) -> (V, V) {
    let zero = V::splat(0.0);
    let one = V::splat(1.0);
    let two = V::splat(2.0);
    let min_pos = V::splat(MIN_POSITIVE_F32);
    let max_fin = V::splat(f32::MAX);
    let y_safe = V::splat(Y_SAFE_MAX_F32);

    let special_in0 = V::mask_or(
        V::mask_or(x0.is_nan(), y0.is_nan()),
        V::mask_or(
            V::mask_or(x0.cmp_lt(min_pos), x0.cmp_gt(max_fin)),
            y0.abs().cmp_gt(y_safe),
        ),
    );
    let special_in1 = V::mask_or(
        V::mask_or(x1.is_nan(), y1.is_nan()),
        V::mask_or(
            V::mask_or(x1.cmp_lt(min_pos), x1.cmp_gt(max_fin)),
            y1.abs().cmp_gt(y_safe),
        ),
    );
    let xs0 = V::select(special_in0, one, x0);
    let xs1 = V::select(special_in1, one, x1);
    let ys0 = V::select(special_in0, zero, y0);
    let ys1 = V::select(special_in1, zero, y1);

    let half_bin = V::splat_bits(HALF_BIN_F32);
    let bias = V::splat_bits(BIAS_F32);
    let one_bits = V::splat_bits(ONE_BITS_F32);
    let idx_mask = V::splat_bits(LN_IDX_MASK_F32);
    let ux0 = xs0.to_bits();
    let ux1 = xs1.to_bits();
    let ux_rnd0 = V::bits_add(ux0, half_bin);
    let ux_rnd1 = V::bits_add(ux1, half_bin);
    let exp_rnd0 = V::bits_shr_u_mant(ux_rnd0);
    let exp_rnd1 = V::bits_shr_u_mant(ux_rnd1);
    let kf0 = V::from_small_int(V::bits_sub(exp_rnd0, bias));
    let kf1 = V::from_small_int(V::bits_sub(exp_rnd1, bias));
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
    let (inv_c0, l2hi0, l2lo0) = V::lookup_ln(&LOG2_64_F32, idx0);
    let (inv_c1, l2hi1, l2lo1) = V::lookup_ln(&LOG2_64_F32, idx1);

    let (l_hi0, l_lo0) = pow_log2_f32(m0, kf0, inv_c0, l2hi0, l2lo0);
    let (l_hi1, l_lo1) = pow_log2_f32(m1, kf1, inv_c1, l2hi1, l2lo1);

    let p_hi_raw0 = ys0.mul(l_hi0);
    let p_hi_raw1 = ys1.mul(l_hi1);
    let p_lo_raw0 = ys0.fmadd(l_lo0, ys0.fmadd(l_hi0, p_hi_raw0.neg()));
    let p_lo_raw1 = ys1.fmadd(l_lo1, ys1.fmadd(l_hi1, p_hi_raw1.neg()));
    let z_sum0 = p_hi_raw0.add(p_lo_raw0);
    let z_sum1 = p_hi_raw1.add(p_lo_raw1);

    let over_lim = V::splat(POW_F32_OVER);
    let sub_lim = V::splat(POW_F32_SUB);
    let over0 = z_sum0.cmp_gt(over_lim);
    let over1 = z_sum1.cmp_gt(over_lim);
    let sub_or_under0 = z_sum0.cmp_lt(sub_lim);
    let sub_or_under1 = z_sum1.cmp_lt(sub_lim);
    let oor0 = V::mask_or(over0, sub_or_under0);
    let oor1 = V::mask_or(over1, sub_or_under1);
    let p_hi0 = V::select(oor0, zero, p_hi_raw0);
    let p_hi1 = V::select(oor1, zero, p_hi_raw1);
    let p_lo0 = V::select(oor0, zero, p_lo_raw0);
    let p_lo1 = V::select(oor1, zero, p_lo_raw1);
    let zc0 = V::select(oor0, zero, z_sum0);
    let zc1 = V::select(oor1, zero, z_sum1);

    let (t_hi0, d_mant0, _nf0, k_shl4_0) = pow_exp2_reduce_f32(p_hi0, p_lo0, zc0);
    let (t_hi1, d_mant1, _nf1, k_shl4_1) = pow_exp2_reduce_f32(p_hi1, p_lo1, zc1);

    let inf = V::splat(f32::INFINITY);
    let scaled0 = V::select(over0, inf, scale_pow2_f32(t_hi0.add(d_mant0), k_shl4_0));
    let scaled1 = V::select(over1, inf, scale_pow2_f32(t_hi1.add(d_mant1), k_shl4_1));
    let mut out0 = V::select(
        y0.cmp_eq(zero),
        one,
        V::select(
            y0.cmp_eq(one),
            x0,
            V::select(y0.cmp_eq(two), x0.mul(x0), scaled0),
        ),
    );
    let mut out1 = V::select(
        y1.cmp_eq(zero),
        one,
        V::select(
            y1.cmp_eq(one),
            x1,
            V::select(y1.cmp_eq(two), x1.mul(x1), scaled1),
        ),
    );

    let special0 = V::mask_or(special_in0, sub_or_under0);
    let special1 = V::mask_or(special_in1, sub_or_under1);
    if V::any_mask(V::mask_or(special0, special1)) {
        if V::any_mask(special0) {
            out0 = V::patch_special(special0, out0, x0, y0, pow_special_f32);
        }
        if V::any_mask(special1) {
            out1 = V::patch_special(special1, out1, x1, y1, pow_special_f32);
        }
    }
    (out0, out1)
}

// --- Public API (8 functions) ---

/// Compute `base[i]^exp[i]` for each `f64` element and write results into `dst` (`< 1.0 ULP`).
///
/// Exact (`0.0 ULP`) for `exp[i]` in `{±0.0, 1.0, 2.0}` and compliant with IEEE-754-2019
/// `pow` across signed zeros, infinities, negative bases with integer/non-integer exponents,
/// subnormals, and `NaN`s.
///
/// # Errors
///
/// Returns [`crate::VmlError::LengthMismatch`] without modifying `dst` if
/// `base.len() != dst.len()` or `exp.len() != dst.len()`.
///
/// # Examples
///
/// ```
/// use linearspan_vml::pow_f64_into;
///
/// let base = [2.0_f64, -3.0, 1.0];
/// let exp = [3.0_f64, 2.0, f64::NAN];
/// let mut dst = [0.0_f64; 3];
/// pow_f64_into(&base, &exp, &mut dst)?;
/// assert!((dst[0] - 8.0).abs() < 1e-14);
/// assert_eq!(dst[1], 9.0);
/// assert_eq!(dst[2], 1.0);
/// # Ok::<(), linearspan_vml::VmlError>(())
/// ```
#[inline]
pub fn pow_f64_into(base: &[f64], exp: &[f64], dst: &mut [f64]) -> Result<()> {
    check_binary_len(base.len(), exp.len(), dst.len())?;
    dispatch_binary_f64_into(base, exp, dst, PowF64Op);
    Ok(())
}

/// Compute `base[i]^exp[i]` in place for each `f64` element (`< 1.0 ULP`).
///
/// # Errors
///
/// Returns [`crate::VmlError::LengthMismatch`] without modifying `base` if
/// `exp.len() != base.len()`.
///
/// # Examples
///
/// ```
/// use linearspan_vml::pow_f64_in_place;
///
/// let mut base = [2.0_f64, 4.0];
/// let exp = [3.0_f64, 0.5];
/// pow_f64_in_place(&mut base, &exp)?;
/// assert!((base[0] - 8.0).abs() < 1e-14);
/// assert!((base[1] - 2.0).abs() < 1e-14);
/// # Ok::<(), linearspan_vml::VmlError>(())
/// ```
#[inline]
pub fn pow_f64_in_place(base: &mut [f64], exp: &[f64]) -> Result<()> {
    check_len(exp.len(), base.len())?;
    dispatch_binary_f64_in_place(base, exp, PowF64Op);
    Ok(())
}

/// Compute `base[i]^exp[i]` for each `f32` element and write results into `dst` (`< 1.0 ULP`).
///
/// Exact (`0.0 ULP`) for `exp[i]` in `{±0.0, 1.0, 2.0}` and compliant with IEEE-754-2019
/// `pow` across signed zeros, infinities, negative bases with integer/non-integer exponents,
/// subnormals, and `NaN`s.
///
/// # Errors
///
/// Returns [`crate::VmlError::LengthMismatch`] without modifying `dst` if
/// `base.len() != dst.len()` or `exp.len() != dst.len()`.
///
/// # Examples
///
/// ```
/// use linearspan_vml::pow_f32_into;
///
/// let base = [2.0_f32, -3.0, 1.0];
/// let exp = [3.0_f32, 2.0, f32::NAN];
/// let mut dst = [0.0_f32; 3];
/// pow_f32_into(&base, &exp, &mut dst)?;
/// assert!((dst[0] - 8.0).abs() < 1e-6);
/// assert_eq!(dst[1], 9.0);
/// assert_eq!(dst[2], 1.0);
/// # Ok::<(), linearspan_vml::VmlError>(())
/// ```
#[inline]
pub fn pow_f32_into(base: &[f32], exp: &[f32], dst: &mut [f32]) -> Result<()> {
    check_binary_len(base.len(), exp.len(), dst.len())?;
    dispatch_binary_f32_into(base, exp, dst, PowF32Op);
    Ok(())
}

/// Compute `base[i]^exp[i]` in place for each `f32` element (`< 1.0 ULP`).
///
/// # Errors
///
/// Returns [`crate::VmlError::LengthMismatch`] without modifying `base` if
/// `exp.len() != base.len()`.
///
/// # Examples
///
/// ```
/// use linearspan_vml::pow_f32_in_place;
///
/// let mut base = [2.0_f32, 4.0];
/// let exp = [3.0_f32, 0.5];
/// pow_f32_in_place(&mut base, &exp)?;
/// assert!((base[0] - 8.0).abs() < 1e-6);
/// assert!((base[1] - 2.0).abs() < 1e-6);
/// # Ok::<(), linearspan_vml::VmlError>(())
/// ```
#[inline]
pub fn pow_f32_in_place(base: &mut [f32], exp: &[f32]) -> Result<()> {
    check_len(exp.len(), base.len())?;
    dispatch_binary_f32_in_place(base, exp, PowF32Op);
    Ok(())
}

/// Compute `base[i]^exp` for a broadcast `f64` exponent and write results into `dst` (`< 1.0 ULP`).
///
/// Guaranteed `0`-ULP bitwise identical to [`pow_f64_into`] with `&[exp; base.len()]` across
/// all `2^64` values of `exp`, with dedicated memory-bandwidth kernels for `exp` in `{±0.0, 1.0, 2.0}`.
///
/// # Errors
///
/// Returns [`crate::VmlError::LengthMismatch`] without modifying `dst` if
/// `base.len() != dst.len()`.
///
/// # Examples
///
/// ```
/// use linearspan_vml::pow_scalar_f64_into;
///
/// let base = [2.0_f64, -3.0, 4.0];
/// let mut dst = [0.0_f64; 3];
/// pow_scalar_f64_into(&base, 2.0, &mut dst)?;
/// assert_eq!(dst, [4.0, 9.0, 16.0]);
/// # Ok::<(), linearspan_vml::VmlError>(())
/// ```
#[inline]
pub fn pow_scalar_f64_into(base: &[f64], exp: f64, dst: &mut [f64]) -> Result<()> {
    check_len(base.len(), dst.len())?;
    if exp == 0.0 {
        dst.fill(1.0);
    } else if exp == 1.0 {
        dispatch_f64_into(base, dst, PowOneF64Op);
    } else if exp == 2.0 {
        dispatch_f64_into(base, dst, PowTwoF64Op);
    } else {
        dispatch_f64_into(base, dst, PowScalarF64Op { exp });
    }
    Ok(())
}

/// Compute `base[i]^exp` in place for a broadcast `f64` exponent (`< 1.0 ULP`).
///
/// Guaranteed `0`-ULP bitwise identical to [`pow_f64_in_place`] with `&[exp; base.len()]`.
///
/// # Examples
///
/// ```
/// use linearspan_vml::pow_scalar_f64_in_place;
///
/// let mut base = [2.0_f64, -3.0, 4.0];
/// pow_scalar_f64_in_place(&mut base, 2.0);
/// assert_eq!(base, [4.0, 9.0, 16.0]);
/// ```
#[inline]
pub fn pow_scalar_f64_in_place(base: &mut [f64], exp: f64) {
    if exp == 0.0 {
        base.fill(1.0);
    } else if exp == 1.0 {
        dispatch_f64_in_place(base, PowOneF64Op);
    } else if exp == 2.0 {
        dispatch_f64_in_place(base, PowTwoF64Op);
    } else {
        dispatch_f64_in_place(base, PowScalarF64Op { exp });
    }
}

/// Compute `base[i]^exp` for a broadcast `f32` exponent and write results into `dst` (`< 1.0 ULP`).
///
/// Guaranteed `0`-ULP bitwise identical to [`pow_f32_into`] with `&[exp; base.len()]` across
/// all `2^32` values of `exp`, with dedicated memory-bandwidth kernels for `exp` in `{±0.0, 1.0, 2.0}`.
///
/// # Errors
///
/// Returns [`crate::VmlError::LengthMismatch`] without modifying `dst` if
/// `base.len() != dst.len()`.
///
/// # Examples
///
/// ```
/// use linearspan_vml::pow_scalar_f32_into;
///
/// let base = [2.0_f32, -3.0, 4.0];
/// let mut dst = [0.0_f32; 3];
/// pow_scalar_f32_into(&base, 2.0, &mut dst)?;
/// assert_eq!(dst, [4.0, 9.0, 16.0]);
/// # Ok::<(), linearspan_vml::VmlError>(())
/// ```
#[inline]
pub fn pow_scalar_f32_into(base: &[f32], exp: f32, dst: &mut [f32]) -> Result<()> {
    check_len(base.len(), dst.len())?;
    if exp == 0.0 {
        dst.fill(1.0);
    } else if exp == 1.0 {
        dispatch_f32_into(base, dst, PowOneF32Op);
    } else if exp == 2.0 {
        dispatch_f32_into(base, dst, PowTwoF32Op);
    } else {
        dispatch_f32_into(base, dst, PowScalarF32Op { exp });
    }
    Ok(())
}

/// Compute `base[i]^exp` in place for a broadcast `f32` exponent (`< 1.0 ULP`).
///
/// Guaranteed `0`-ULP bitwise identical to [`pow_f32_in_place`] with `&[exp; base.len()]`.
///
/// # Examples
///
/// ```
/// use linearspan_vml::pow_scalar_f32_in_place;
///
/// let mut base = [2.0_f32, -3.0, 4.0];
/// pow_scalar_f32_in_place(&mut base, 2.0);
/// assert_eq!(base, [4.0, 9.0, 16.0]);
/// ```
#[inline]
pub fn pow_scalar_f32_in_place(base: &mut [f32], exp: f32) {
    if exp == 0.0 {
        base.fill(1.0);
    } else if exp == 1.0 {
        dispatch_f32_in_place(base, PowOneF32Op);
    } else if exp == 2.0 {
        dispatch_f32_in_place(base, PowTwoF32Op);
    } else {
        dispatch_f32_in_place(base, PowScalarF32Op { exp });
    }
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

    /// 38 representative corner values producing a 1,444-pair IEEE-754-2019 matrix.
    fn corner_f64_values() -> [f64; 38] {
        [
            0.0,
            -0.0,
            f64::from_bits(1),
            -f64::from_bits(1),
            f64::from_bits(0x000f_ffff_ffff_ffff),
            -f64::from_bits(0x000f_ffff_ffff_ffff),
            f64::MIN_POSITIVE,
            -f64::MIN_POSITIVE,
            0.25,
            -0.25,
            0.5,
            -0.5,
            1.0 - f64::EPSILON * 0.5,
            -(1.0 - f64::EPSILON * 0.5),
            1.0,
            -1.0,
            1.0 + f64::EPSILON,
            -(1.0 + f64::EPSILON),
            1.5,
            -1.5,
            2.0,
            -2.0,
            3.0,
            -3.0,
            4.0,
            -4.0,
            1022.0,
            -1022.0,
            1074.0,
            -1074.0,
            f64::from_bits(0x433f_ffff_ffff_ffff), // 2^53 - 1 (odd int)
            f64::from_bits(0x4340_0000_0000_0000), // 2^53 (even int)
            1e30,
            -1e30,
            f64::MAX,
            -f64::MAX,
            f64::INFINITY,
            f64::NEG_INFINITY,
        ]
    }

    /// 38 representative `f32` corner values producing a 1,444-pair IEEE-754-2019 matrix.
    fn corner_f32_values() -> [f32; 38] {
        [
            0.0,
            -0.0,
            f32::from_bits(1),
            -f32::from_bits(1),
            f32::from_bits(0x007f_ffff),
            -f32::from_bits(0x007f_ffff),
            f32::MIN_POSITIVE,
            -f32::MIN_POSITIVE,
            0.25,
            -0.25,
            0.5,
            -0.5,
            f32::from_bits(0x3f7f_ffff),
            -f32::from_bits(0x3f7f_ffff),
            1.0,
            -1.0,
            f32::from_bits(0x3f80_0001),
            -f32::from_bits(0x3f80_0001),
            1.5,
            -1.5,
            2.0,
            -2.0,
            3.0,
            -3.0,
            4.0,
            -4.0,
            126.0,
            -126.0,
            149.0,
            -149.0,
            f32::from_bits(0x4b7f_ffff), // 2^24 - 1 (odd int)
            f32::from_bits(0x4b80_0000), // 2^24 (even int)
            1e15,
            -1e15,
            f32::MAX,
            -f32::MAX,
            f32::INFINITY,
            f32::NEG_INFINITY,
        ]
    }

    #[test]
    fn length_mismatch_is_atomic_for_all_pow_apis() {
        let base64 = [2.0_f64, 3.0, 4.0];
        let exp64_ok = [1.0_f64, 2.0, 3.0];
        let exp64_bad = [1.0_f64, 2.0];
        let mut dst64 = [99.0_f64, -88.0];
        let orig64 = dst64;

        // base.len() != dst.len()
        assert_eq!(
            pow_f64_into(&base64, &exp64_ok, &mut dst64),
            Err(VmlError::LengthMismatch {
                src_len: 3,
                dst_len: 2,
            })
        );
        assert_eq!(dst64, orig64);

        // exp.len() != dst.len() while base.len() == dst.len()
        let mut dst64_3 = [7.0_f64, 8.0, 9.0];
        let orig64_3 = dst64_3;
        assert_eq!(
            pow_f64_into(&base64, &exp64_bad, &mut dst64_3),
            Err(VmlError::LengthMismatch {
                src_len: 2,
                dst_len: 3,
            })
        );
        assert_eq!(dst64_3, orig64_3);

        // in-place mismatch leaves base untouched
        let mut ip64 = base64;
        assert_eq!(
            pow_f64_in_place(&mut ip64, &exp64_bad),
            Err(VmlError::LengthMismatch {
                src_len: 2,
                dst_len: 3,
            })
        );
        assert_eq!(ip64, base64);

        // pow_scalar_f64_into mismatch (including exp == 0.0 fast fill!)
        for exp in [0.0_f64, 1.0, 2.0, 0.5] {
            assert_eq!(
                pow_scalar_f64_into(&base64, exp, &mut dst64),
                Err(VmlError::LengthMismatch {
                    src_len: 3,
                    dst_len: 2,
                })
            );
            assert_eq!(dst64, orig64);
        }

        // f32 variants
        let base32 = [2.0_f32, 3.0, 4.0];
        let exp32_ok = [1.0_f32, 2.0, 3.0];
        let exp32_bad = [1.0_f32, 2.0];
        let mut dst32 = [99.0_f32, -88.0];
        let orig32 = dst32;
        assert_eq!(
            pow_f32_into(&base32, &exp32_ok, &mut dst32),
            Err(VmlError::LengthMismatch {
                src_len: 3,
                dst_len: 2,
            })
        );
        assert_eq!(dst32, orig32);

        let mut dst32_3 = [7.0_f32, 8.0, 9.0];
        let orig32_3 = dst32_3;
        assert_eq!(
            pow_f32_into(&base32, &exp32_bad, &mut dst32_3),
            Err(VmlError::LengthMismatch {
                src_len: 2,
                dst_len: 3,
            })
        );
        assert_eq!(dst32_3, orig32_3);

        let mut ip32 = base32;
        assert_eq!(
            pow_f32_in_place(&mut ip32, &exp32_bad),
            Err(VmlError::LengthMismatch {
                src_len: 2,
                dst_len: 3,
            })
        );
        assert_eq!(ip32, base32);

        for exp in [0.0_f32, 1.0, 2.0, 0.5] {
            assert_eq!(
                pow_scalar_f32_into(&base32, exp, &mut dst32),
                Err(VmlError::LengthMismatch {
                    src_len: 3,
                    dst_len: 2,
                })
            );
            assert_eq!(dst32, orig32);
        }
    }

    #[test]
    fn ieee754_1444_pair_special_matrix_and_nan_rules() {
        let c64 = corner_f64_values();
        let mut xs64 = Vec::with_capacity(c64.len() * c64.len());
        let mut ys64 = Vec::with_capacity(c64.len() * c64.len());
        for &x in &c64 {
            for &y in &c64 {
                xs64.push(x);
                ys64.push(y);
            }
        }
        assert_eq!(xs64.len(), 1444);
        let mut got64 = vec![0.0_f64; xs64.len()];
        pow_f64_into(&xs64, &ys64, &mut got64).unwrap();

        for (&x, (&y, &g)) in xs64.iter().zip(ys64.iter().zip(&got64)) {
            if y == 0.0 || x == 1.0 {
                assert_eq!(g.to_bits(), 1.0_f64.to_bits(), "pow({x:?}, {y:?})");
            } else if y == 1.0 {
                assert_eq!(g.to_bits(), x.to_bits(), "pow({x:?}, 1.0)");
            } else if y == 2.0 {
                assert_eq!(g.to_bits(), (x * x).to_bits(), "pow({x:?}, 2.0)");
            } else if !y.is_finite() {
                let exp_val = if x.abs() == 1.0 {
                    1.0
                } else if (x.abs() > 1.0) == (y > 0.0) {
                    f64::INFINITY
                } else {
                    0.0
                };
                assert_eq!(g.to_bits(), exp_val.to_bits(), "pow({x:?}, {y:?})");
            } else if x == 0.0 {
                let odd_neg = x.is_sign_negative() && matches!(classify_int_f64(y), IntParity::Odd);
                let exp_val = if y > 0.0 {
                    if odd_neg { -0.0 } else { 0.0 }
                } else if odd_neg {
                    f64::NEG_INFINITY
                } else {
                    f64::INFINITY
                };
                assert_eq!(g.to_bits(), exp_val.to_bits(), "pow({x:?}, {y:?})");
            } else if !x.is_finite() {
                let odd_neg = x.is_sign_negative() && matches!(classify_int_f64(y), IntParity::Odd);
                let exp_val = if y > 0.0 {
                    if odd_neg {
                        f64::NEG_INFINITY
                    } else {
                        f64::INFINITY
                    }
                } else if odd_neg {
                    -0.0
                } else {
                    0.0
                };
                assert_eq!(g.to_bits(), exp_val.to_bits(), "pow({x:?}, {y:?})");
            } else if x < 0.0 {
                match classify_int_f64(y) {
                    IntParity::None => assert!(g.is_nan(), "pow({x:?}, {y:?}) = {g:?}"),
                    IntParity::Odd => assert!(
                        g.is_sign_negative(),
                        "pow({x:?}, {y:?}) odd negative base must have negative sign, got {g:?}"
                    ),
                    IntParity::Even => assert!(
                        g.is_sign_positive(),
                        "pow({x:?}, {y:?}) even negative base must have positive sign, got {g:?}"
                    ),
                }
            }
        }

        // Direct IEEE-754-2019 NaN checks (explicitly testing (1.0, NaN) and (NaN, ±0.0) -> +1.0,
        // NOT platform UCRT powf on sNaN).
        let qnan64 = f64::from_bits(QNAN_F64_BITS);
        let snan64 = f64::from_bits(SNAN_F64_BITS);
        let nan_x64 = [
            1.0, 1.0, qnan64, snan64, qnan64, snan64, -1.0, 2.0, qnan64, snan64,
        ];
        let nan_y64 = [
            qnan64, snan64, 0.0, 0.0, -0.0, -0.0, qnan64, snan64, 1.0, 2.0,
        ];
        let mut nan_out64 = [0.0_f64; 10];
        pow_f64_into(&nan_x64, &nan_y64, &mut nan_out64).unwrap();
        for &v in &nan_out64[..6] {
            assert_eq!(v.to_bits(), 1.0_f64.to_bits());
        }
        for &v in &nan_out64[6..] {
            assert!(v.is_nan(), "expected NaN, got {v:?}");
        }

        // Repeat 1,444-pair matrix & NaN checks for f32.
        let c32 = corner_f32_values();
        let mut xs32 = Vec::with_capacity(c32.len() * c32.len());
        let mut ys32 = Vec::with_capacity(c32.len() * c32.len());
        for &x in &c32 {
            for &y in &c32 {
                xs32.push(x);
                ys32.push(y);
            }
        }
        assert_eq!(xs32.len(), 1444);
        let mut got32 = vec![0.0_f32; xs32.len()];
        pow_f32_into(&xs32, &ys32, &mut got32).unwrap();

        for (&x, (&y, &g)) in xs32.iter().zip(ys32.iter().zip(&got32)) {
            if y == 0.0 || x == 1.0 {
                assert_eq!(g.to_bits(), 1.0_f32.to_bits(), "pow_f32({x:?}, {y:?})");
            } else if y == 1.0 {
                assert_eq!(g.to_bits(), x.to_bits(), "pow_f32({x:?}, 1.0)");
            } else if y == 2.0 {
                assert_eq!(g.to_bits(), (x * x).to_bits(), "pow_f32({x:?}, 2.0)");
            } else if !y.is_finite() {
                let exp_val = if x.abs() == 1.0 {
                    1.0
                } else if (x.abs() > 1.0) == (y > 0.0) {
                    f32::INFINITY
                } else {
                    0.0
                };
                assert_eq!(g.to_bits(), exp_val.to_bits(), "pow_f32({x:?}, {y:?})");
            } else if x < 0.0 && x.is_finite() {
                match classify_int_f32(y) {
                    IntParity::None => assert!(g.is_nan(), "pow_f32({x:?}, {y:?}) = {g:?}"),
                    IntParity::Odd => assert!(g.is_sign_negative()),
                    IntParity::Even => assert!(g.is_sign_positive()),
                }
            }
        }

        let qnan32 = f32::from_bits(QNAN_F32_BITS);
        let snan32 = f32::from_bits(SNAN_F32_BITS);
        let nan_x32 = [
            1.0, 1.0, qnan32, snan32, qnan32, snan32, -1.0, 2.0, qnan32, snan32,
        ];
        let nan_y32 = [
            qnan32, snan32, 0.0, 0.0, -0.0, -0.0, qnan32, snan32, 1.0, 2.0,
        ];
        let mut nan_out32 = [0.0_f32; 10];
        pow_f32_into(&nan_x32, &nan_y32, &mut nan_out32).unwrap();
        for &v in &nan_out32[..6] {
            assert_eq!(v.to_bits(), 1.0_f32.to_bits());
        }
        for &v in &nan_out32[6..] {
            assert!(v.is_nan(), "expected NaN, got {v:?}");
        }
    }

    #[test]
    fn tier1_equals_tier2_zero_ulp_and_exact_exponents() {
        let mut base64 = corner_f64_values().to_vec();
        base64.push(f64::from_bits(QNAN_F64_BITS));
        base64.push(f64::from_bits(SNAN_F64_BITS));
        // Add normal values to exercise full SIMD lanes + tails.
        for i in 1..=35 {
            base64.push(1.0 + (i as f64) * 0.03125);
        }
        let n = base64.len();
        let exps64 = [
            0.0_f64,
            -0.0,
            1.0,
            2.0,
            -1.0,
            0.5,
            1.5,
            -2.3,
            3.0,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::from_bits(QNAN_F64_BITS),
            f64::from_bits(SNAN_F64_BITS),
        ];

        let mut tier1 = vec![0.0_f64; n];
        let mut tier2 = vec![0.0_f64; n];
        let mut tier2_ip = vec![0.0_f64; n];
        for &e in &exps64 {
            let exp_vec = vec![e; n];
            pow_f64_into(&base64, &exp_vec, &mut tier1).unwrap();
            pow_scalar_f64_into(&base64, e, &mut tier2).unwrap();
            tier2_ip.copy_from_slice(&base64);
            pow_scalar_f64_in_place(&mut tier2_ip, e);
            for i in 0..n {
                assert_f64_bits_or_nan(tier2[i], tier1[i], "f64 tier2_into == tier1");
                assert_f64_bits_or_nan(tier2_ip[i], tier1[i], "f64 tier2_ip == tier1");
            }
        }

        let mut base32 = corner_f32_values().to_vec();
        base32.push(f32::from_bits(QNAN_F32_BITS));
        base32.push(f32::from_bits(SNAN_F32_BITS));
        for i in 1..=35 {
            base32.push(1.0 + (i as f32) * 0.03125);
        }
        let n32 = base32.len();
        let exps32 = [
            0.0_f32,
            -0.0,
            1.0,
            2.0,
            -1.0,
            0.5,
            1.5,
            -2.3,
            3.0,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::from_bits(QNAN_F32_BITS),
            f32::from_bits(SNAN_F32_BITS),
        ];

        let mut t1_32 = vec![0.0_f32; n32];
        let mut t2_32 = vec![0.0_f32; n32];
        let mut t2_ip32 = vec![0.0_f32; n32];
        for &e in &exps32 {
            let exp_vec = vec![e; n32];
            pow_f32_into(&base32, &exp_vec, &mut t1_32).unwrap();
            pow_scalar_f32_into(&base32, e, &mut t2_32).unwrap();
            t2_ip32.copy_from_slice(&base32);
            pow_scalar_f32_in_place(&mut t2_ip32, e);
            for i in 0..n32 {
                assert_f32_bits_or_nan(t2_32[i], t1_32[i], "f32 tier2_into == tier1");
                assert_f32_bits_or_nan(t2_ip32[i], t1_32[i], "f32 tier2_ip == tier1");
            }
        }
    }

    #[test]
    fn cross_isa_zero_ulp_parity_lengths_0_to_131() {
        let c64 = corner_f64_values();
        let c32 = corner_f32_values();
        let lengths: Vec<usize> = if cfg!(miri) {
            vec![0, 1, 2, 3, 4, 7, 8, 15, 16, 17, 31, 32, 33, 64, 67]
        } else {
            (0..=131).collect()
        };

        let max_len = lengths.iter().copied().max().unwrap_or(0);
        let base64: Vec<f64> = (0..max_len).map(|i| c64[(i * 7) % c64.len()]).collect();
        let exp64: Vec<f64> = (0..max_len)
            .map(|i| c64[(i * 11 + 3) % c64.len()])
            .collect();
        let base32: Vec<f32> = (0..max_len).map(|i| c32[(i * 7) % c32.len()]).collect();
        let exp32: Vec<f32> = (0..max_len)
            .map(|i| c32[(i * 11 + 3) % c32.len()])
            .collect();

        for &n in &lengths {
            let b64 = &base64[..n];
            let e64 = &exp64[..n];
            let mut ref64 = vec![0.0_f64; n];
            let mut got64 = vec![0.0_f64; n];
            let mut ip64 = b64.to_vec();

            scalar::map_binary_f64_into(b64, e64, &mut ref64, PowF64Op);
            pow_f64_into(b64, e64, &mut got64).unwrap();
            pow_f64_in_place(&mut ip64, e64).unwrap();
            for i in 0..n {
                assert_f64_bits_or_nan(got64[i], ref64[i], "pow_f64_into vs scalar");
                assert_f64_bits_or_nan(ip64[i], ref64[i], "pow_f64_in_place vs scalar");
            }

            let b32 = &base32[..n];
            let e32 = &exp32[..n];
            let mut ref32 = vec![0.0_f32; n];
            let mut got32 = vec![0.0_f32; n];
            let mut ip32 = b32.to_vec();

            scalar::map_binary_f32_into(b32, e32, &mut ref32, PowF32Op);
            pow_f32_into(b32, e32, &mut got32).unwrap();
            pow_f32_in_place(&mut ip32, e32).unwrap();
            for i in 0..n {
                assert_f32_bits_or_nan(got32[i], ref32[i], "pow_f32_into vs scalar");
                assert_f32_bits_or_nan(ip32[i], ref32[i], "pow_f32_in_place vs scalar");
            }
        }
    }

    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    #[test]
    fn explicit_x86_pow_backends_match_scalar_bitwise() {
        let c64 = corner_f64_values();
        let c32 = corner_f32_values();
        let n = 67;
        let b64: Vec<f64> = (0..n).map(|i| c64[(i * 5) % c64.len()]).collect();
        let e64: Vec<f64> = (0..n).map(|i| c64[(i * 13 + 1) % c64.len()]).collect();
        let b32: Vec<f32> = (0..n).map(|i| c32[(i * 5) % c32.len()]).collect();
        let e32: Vec<f32> = (0..n).map(|i| c32[(i * 13 + 1) % c32.len()]).collect();

        let mut r64 = vec![0.0_f64; n];
        let mut g64 = vec![0.0_f64; n];
        let mut ip64 = vec![0.0_f64; n];
        let mut r32 = vec![0.0_f32; n];
        let mut g32 = vec![0.0_f32; n];
        let mut ip32 = vec![0.0_f32; n];

        scalar::map_binary_f64_into(&b64, &e64, &mut r64, PowF64Op);
        scalar::map_binary_f32_into(&b32, &e32, &mut r32, PowF32Op);

        if crate::simd::x86_avx2::has_avx2_fma() {
            crate::simd::x86_avx2::map_binary_f64_into(&b64, &e64, &mut g64, PowF64Op);
            ip64.copy_from_slice(&b64);
            crate::simd::x86_avx2::map_binary_f64_in_place(&mut ip64, &e64, PowF64Op);
            crate::simd::x86_avx2::map_binary_f32_into(&b32, &e32, &mut g32, PowF32Op);
            ip32.copy_from_slice(&b32);
            crate::simd::x86_avx2::map_binary_f32_in_place(&mut ip32, &e32, PowF32Op);
            for i in 0..n {
                assert_f64_bits_or_nan(g64[i], r64[i], "avx2 pow_f64 into");
                assert_f64_bits_or_nan(ip64[i], r64[i], "avx2 pow_f64 in_place");
                assert_f32_bits_or_nan(g32[i], r32[i], "avx2 pow_f32 into");
                assert_f32_bits_or_nan(ip32[i], r32[i], "avx2 pow_f32 in_place");
            }
        }

        if crate::simd::x86_avx512::has_avx512() {
            crate::simd::x86_avx512::map_binary_f64_into(&b64, &e64, &mut g64, PowF64Op);
            ip64.copy_from_slice(&b64);
            crate::simd::x86_avx512::map_binary_f64_in_place(&mut ip64, &e64, PowF64Op);
            crate::simd::x86_avx512::map_binary_f32_into(&b32, &e32, &mut g32, PowF32Op);
            ip32.copy_from_slice(&b32);
            crate::simd::x86_avx512::map_binary_f32_in_place(&mut ip32, &e32, PowF32Op);
            for i in 0..n {
                assert_f64_bits_or_nan(g64[i], r64[i], "avx512 pow_f64 into");
                assert_f64_bits_or_nan(ip64[i], r64[i], "avx512 pow_f64 in_place");
                assert_f32_bits_or_nan(g32[i], r32[i], "avx512 pow_f32 into");
                assert_f32_bits_or_nan(ip32[i], r32[i], "avx512 pow_f32 in_place");
            }
        }
    }

    #[cfg(not(miri))]
    #[test]
    fn subnormal_inputs_outputs_and_signed_overflow_underflow() {
        // Subnormal inputs & outputs
        let b64 = [
            f64::from_bits(1),
            f64::from_bits(1),
            2.0,
            2.0,
            2.0,
            -2.0,
            -2.0,
            -1e200,
            -1e200,
            -1e200,
            -1e200,
            -1.0,
            -1.0,
            f64::MAX,
        ];
        let e64 = [
            0.5, -0.5, -1022.0, -1073.5, -1074.0, -1073.0, -1074.0, 3.0, 4.0, -3.0, -4.0, 1e30,
            -1e30, -1.0,
        ];
        let mut d64 = [0.0_f64; 14];
        pow_f64_into(&b64, &e64, &mut d64).unwrap();

        assert_eq!(d64[0].to_bits(), 2.0_f64.powi(-537).to_bits());
        assert_eq!(d64[1].to_bits(), 2.0_f64.powi(537).to_bits());
        assert_eq!(d64[2].to_bits(), f64::MIN_POSITIVE.to_bits());
        assert!(d64[3].to_bits().abs_diff(2.0_f64.powf(-1073.5).to_bits()) <= 1);
        assert_eq!(d64[4].to_bits(), 1);
        assert_eq!(d64[5].to_bits(), (-f64::from_bits(2)).to_bits());
        assert_eq!(d64[6].to_bits(), 1);
        assert_eq!(d64[7], f64::NEG_INFINITY);
        assert_eq!(d64[8], f64::INFINITY);
        assert_eq!(d64[9].to_bits(), (-0.0_f64).to_bits());
        assert_eq!(d64[10].to_bits(), 0.0_f64.to_bits());
        assert_eq!(d64[11].to_bits(), 1.0_f64.to_bits());
        assert_eq!(d64[12].to_bits(), 1.0_f64.to_bits());
        assert!(d64[13].to_bits().abs_diff((1.0 / f64::MAX).to_bits()) <= 1);

        // f32 subnormal inputs/outputs & signed overflow/underflow
        let b32 = [
            f32::from_bits(1),
            2.0_f32,
            2.0,
            -1e20,
            -1e20,
            -1e20,
            -1e20,
            -1.0,
            f32::MAX,
        ];
        let e32 = [0.5_f32, -126.0, -149.0, 3.0, 4.0, -3.0, -4.0, 1e15, -1.0];
        let mut d32 = [0.0_f32; 9];
        pow_f32_into(&b32, &e32, &mut d32).unwrap();
        assert!(
            d32[0]
                .to_bits()
                .abs_diff((f64::from(b32[0]).powf(0.5) as f32).to_bits())
                <= 1
        );
        assert_eq!(d32[1].to_bits(), f32::MIN_POSITIVE.to_bits());
        assert_eq!(d32[2].to_bits(), 1);
        assert_eq!(d32[3], f32::NEG_INFINITY);
        assert_eq!(d32[4], f32::INFINITY);
        assert_eq!(d32[5].to_bits(), (-0.0_f32).to_bits());
        assert_eq!(d32[6].to_bits(), 0.0_f32.to_bits());
        assert_eq!(d32[7].to_bits(), 1.0_f32.to_bits());
        assert!(d32[8].to_bits().abs_diff((1.0_f32 / f32::MAX).to_bits()) <= 1);
    }
}
