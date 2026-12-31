//! Vectorized complementary error function `erfc` kernels (`f64` & `f32`) certified `< 1.0 ULP`.
//!
//! Evaluates $\operatorname{erfc}(x) = 1 - \operatorname{erf}(x) = \frac{2}{\sqrt{\pi}}
//! \int_x^\infty e^{-t^2}\,dt$:
//! - Small band ($|x| \le \frac{15}{32} = 0.46875$): reuses `erf_small_dd` with
//!   `FastTwoSum(1.0, -erf_hi)` (zero binade drop since $|\operatorname{erf}(x)| < 0.5$).
//! - Tail band ($0.46875 < |x| \le 26.5$ for `f64` / $9.125$ for `f32`): exact `TwoSqr` +
//!   normalized double-double Tang $e^{-a^2}$, 1-division Sterbenz-exact Möbius transform
//!   $t = 1 / (a + 2)$ over a 4-segment (`f64`) / 2-segment (`f32`) polynomial, separate
//!   `scale_pow2` on `(mh, ml)`, and `FastTwoSum(2.0, -erfc_hi)` for negative inputs.
//! - Large saturation ($x < -\text{NEG\_SAT} \to 2.0$, $x > \text{ZERO\_GT} \to +0.0$,
//!   including `±Inf`): 100% branchless in-vector (`0` cold calls).
//! - Narrow subnormal transition strip ($x \in (26.5, 27.226]$ `f64`, $(9.125, 10.054]$ `f32`):
//!   `#[cold] #[inline(never)]` single-rounding subnormal reconstruction via `V::patch_special`.

use crate::erf::{
    ERF_SMALL_MAX_F32, ERF_SMALL_MAX_F64, ERFC_TAIL_C0_HI_F32, ERFC_TAIL_C0_LO_F32,
    ERFC_TAIL_C1_HI_F32, ERFC_TAIL_C1_LO_F32, ERFC_TAIL_CREM_F32, ERFC_TAIL_TC_F32,
    erf_small_dd_f32, erf_small_dd_f64, erfc_tail_dd_f32, eval_erfc_dd_mant, exp_neg_sq_dd_f32,
    exp_neg_sq_dd_f64, mobius_inv_ap2_dd_f32, mobius_inv_ap2_dd_f64,
};
use crate::error::{Result, check_len};
use crate::exp::{scale_pow2_f32, scale_pow2_f64};
use crate::simd::scalar::{ScalarF32, ScalarF64};
use crate::simd::{
    SimdFloat, UnaryF32Op, UnaryF64Op, dispatch_f32_in_place, dispatch_f32_into,
    dispatch_f64_in_place, dispatch_f64_into,
};

// --- Certified cutoffs & 4-segment binary64 tail (`from_bits` avoids lossy float literals) ---

const MIN_POSITIVE_F64: f64 = f64::from_bits(0x0010_0000_0000_0000);
const MIN_POSITIVE_F32: f32 = f32::from_bits(0x0080_0000);

const ERFC_F64_NEG_SAT_GT: f64 = f64::from_bits(0x4017_744f_8f74_e94a);
const ERFC_F32_NEG_SAT_GT: f32 = f32::from_bits(0x4075_47ca);

const ERFC_F64_SUB_FAST_MAX: f64 = f64::from_bits(0x403a_8000_0000_0000); // 26.5
const ERFC_F64_ZERO_GT: f64 = f64::from_bits(0x403b_39dc_41e4_8bfc);
const ERFC_F32_SUB_FAST_MAX: f32 = f32::from_bits(0x4112_0000); // 9.125
const ERFC_F32_ZERO_GT: f32 = f32::from_bits(0x4120_ddfb);

const ERFC_TAIL_S1_F64: f64 = f64::from_bits(0x3ff6_0000_0000_0000); // 1.375
const ERFC_TAIL_S2_F64: f64 = f64::from_bits(0x4006_0000_0000_0000); // 2.75
const ERFC_TAIL_S3_F64: f64 = f64::from_bits(0x401a_0000_0000_0000); // 6.5

const ERFC_TAIL_TC_F64: [f64; 4] = [
    f64::from_bits(0x3fd6_0000_0000_0000),
    f64::from_bits(0x3fd0_0000_0000_0000),
    f64::from_bits(0x3fc4_0000_0000_0000),
    f64::from_bits(0x3fb0_0000_0000_0000),
];
const ERFC_TAIL_C0_HI_F64: [f64; 4] = [
    f64::from_bits(0x3ff5_1ed3_dc1a_c86e),
    f64::from_bits(0x3ff0_5867_1b52_c776),
    f64::from_bits(0x3fe9_a106_de52_a9d2),
    f64::from_bits(0x3fe4_94bb_2ce2_924f),
];
const ERFC_TAIL_C0_LO_F64: [f64; 4] = [
    f64::from_bits(0xbc46_8263_5805_801b),
    f64::from_bits(0xbc73_5780_3fa5_a457),
    f64::from_bits(0xbc85_4b14_e4ab_223e),
    f64::from_bits(0x3c85_115a_c004_56fd),
];
const ERFC_TAIL_C1_HI_F64: [f64; 4] = [
    f64::from_bits(0x400d_0709_b5be_6977),
    f64::from_bits(0x4005_fd38_6754_eff9),
    f64::from_bits(0x3fff_ca1e_ab06_813f),
    f64::from_bits(0x3ff6_92b6_5ea1_e7ef),
];
const ERFC_TAIL_C1_LO_F64: [f64; 4] = [
    f64::from_bits(0xbc9b_e19a_b74d_92c6),
    f64::from_bits(0xbca6_25d7_1b6e_aed4),
    f64::from_bits(0x3c7e_10a3_7c28_6beb),
    f64::from_bits(0x3c9d_a307_c8ad_fdf8),
];
const ERFC_TAIL_CREM_F64: [[f64; 11]; 4] = [
    [
        f64::from_bits(0x4013_318e_6d35_2364),
        f64::from_bits(0xbfb6_58c9_2def_0203),
        f64::from_bits(0xc01b_1c21_73bf_b4da),
        f64::from_bits(0x3ff2_55ce_a9d1_0725),
        f64::from_bits(0x4028_65f1_dd27_b9ba),
        f64::from_bits(0xc026_c75a_d338_35fa),
        f64::from_bits(0xc030_11e8_a950_0ba2),
        f64::from_bits(0x4046_b853_e236_0cb2),
        f64::from_bits(0xc034_4e71_12b3_aa47),
        f64::from_bits(0xc056_0ace_1311_8e28),
        f64::from_bits(0x4066_dbef_85dc_943b),
    ],
    [
        f64::from_bits(0x4011_e2de_ea6b_1164),
        f64::from_bits(0x4002_a88e_6107_dfe6),
        f64::from_bits(0xc016_06e4_1550_b0bd),
        f64::from_bits(0xc01a_89ea_ffe4_7a04),
        f64::from_bits(0x4029_517b_acc7_266a),
        f64::from_bits(0x402b_6fc1_0bf1_69e9),
        f64::from_bits(0xc045_ba37_616c_0628),
        f64::from_bits(0xc022_0af6_8677_8bfc),
        f64::from_bits(0x4062_e913_209a_04c2),
        f64::from_bits(0xc061_3652_c7b4_0d3f),
        f64::from_bits(0xc074_2205_3d4e_5889),
    ],
    [
        f64::from_bits(0x400c_bbc6_aaf6_fb51),
        f64::from_bits(0x400d_44b3_27c4_086f),
        f64::from_bits(0xbff5_3b99_fd17_532b),
        f64::from_bits(0xc023_33d2_2781_cdd7),
        f64::from_bits(0xc00e_851c_90cd_7cef),
        f64::from_bits(0x403c_0bb1_8df0_c813),
        f64::from_bits(0x4035_0f7a_c7ec_a8a1),
        f64::from_bits(0xc05b_1289_1dc1_0de2),
        f64::from_bits(0xc051_c622_2ce9_21bb),
        f64::from_bits(0x4080_1521_48db_b607),
        f64::from_bits(0xc064_5bf9_12f0_14dd),
    ],
    [
        f64::from_bits(0x4004_829f_8477_e084),
        f64::from_bits(0x400b_7fa4_59a8_4d35),
        f64::from_bits(0x4000_6fa2_697c_bf76),
        f64::from_bits(0xc010_2293_e7b3_978b),
        f64::from_bits(0xc028_3e75_996c_24b4),
        f64::from_bits(0xc014_104c_6e8a_bdda),
        f64::from_bits(0x4043_7112_32b0_d3bc),
        f64::from_bits(0x4051_dc55_4e07_12e1),
        f64::from_bits(0xc059_d995_bd1f_d2ed),
        f64::from_bits(0xc080_0145_dbd9_b59a),
        f64::from_bits(0x4084_7451_a25c_f1b5),
    ],
];

#[derive(Clone, Copy)]
pub(crate) struct ErfcF64Op;

#[derive(Clone, Copy)]
pub(crate) struct ErfcF32Op;

impl UnaryF64Op for ErfcF64Op {
    #[inline(always)]
    fn eval<V: SimdFloat<Scalar = f64, ScalarBits = u64>>(self, x: V) -> V {
        erfc_f64_vec(x)
    }
}

impl UnaryF32Op for ErfcF32Op {
    #[inline(always)]
    fn eval<V: SimdFloat<Scalar = f32, ScalarBits = u32>>(self, x: V) -> V {
        erfc_f32_vec(x)
    }
}

// --- Cold single-rounding subnormal-tail handlers ---

#[cold]
#[inline(never)]
fn erfc_subnormal_f64(x: f64, _unused: f64) -> f64 {
    if x > ERFC_F64_ZERO_GT {
        return 0.0;
    }
    let xs = ScalarF64(x);
    let (eh, el, k_shl4) = exp_neg_sq_dd_f64(xs);
    let (t_hi, t_lo) = mobius_inv_ap2_dd_f64(xs);
    let crem = ERFC_TAIL_CREM_F64[3].map(ScalarF64);
    let (mh, ml) = eval_erfc_dd_mant(
        eh,
        el,
        t_hi,
        t_lo,
        ScalarF64(ERFC_TAIL_TC_F64[3]),
        ScalarF64(ERFC_TAIL_C0_HI_F64[3]),
        ScalarF64(ERFC_TAIL_C0_LO_F64[3]),
        ScalarF64(ERFC_TAIL_C1_HI_F64[3]),
        ScalarF64(ERFC_TAIL_C1_LO_F64[3]),
        crem,
    );
    let k_int = (k_shl4 as i64) >> 4;
    if k_int <= -1022 {
        if k_int < -1076 {
            return 0.0;
        }
        let s_sub = f64::from_bits(((k_int + 1022 + 1023) as u64) << 52);
        let ts = mh.0 * s_sub;
        let dm = ml.0 * s_sub;
        if ts + dm < 1.0 {
            let a1 = 1.0 + ts;
            let da = ts - (a1 - 1.0);
            ((a1 + (da + dm)) - 1.0) * MIN_POSITIVE_F64
        } else {
            (ts + dm) * MIN_POSITIVE_F64
        }
    } else {
        scale_pow2_f64(mh.add(ml), k_shl4).0
    }
}

#[cold]
#[inline(never)]
fn erfc_subnormal_f32(x: f32, _unused: f32) -> f32 {
    if x > ERFC_F32_ZERO_GT {
        return 0.0;
    }
    let xs = ScalarF32(x);
    let (eh, el, k_shl4) = exp_neg_sq_dd_f32(xs);
    let (t_hi, t_lo) = mobius_inv_ap2_dd_f32(xs);
    let crem = ERFC_TAIL_CREM_F32[1].map(ScalarF32);
    let (mh, ml) = eval_erfc_dd_mant(
        eh,
        el,
        t_hi,
        t_lo,
        ScalarF32(ERFC_TAIL_TC_F32[1]),
        ScalarF32(ERFC_TAIL_C0_HI_F32[1]),
        ScalarF32(ERFC_TAIL_C0_LO_F32[1]),
        ScalarF32(ERFC_TAIL_C1_HI_F32[1]),
        ScalarF32(ERFC_TAIL_C1_LO_F32[1]),
        crem,
    );
    let k_int = (k_shl4 as i32) >> 4;
    if k_int <= -126 {
        if k_int < -151 {
            return 0.0;
        }
        let s_sub = f32::from_bits(((k_int + 126 + 127) as u32) << 23);
        let ts = mh.0 * s_sub;
        let dm = ml.0 * s_sub;
        if ts + dm < 1.0 {
            let a1 = 1.0 + ts;
            let da = ts - (a1 - 1.0);
            ((a1 + (da + dm)) - 1.0) * MIN_POSITIVE_F32
        } else {
            (ts + dm) * MIN_POSITIVE_F32
        }
    } else {
        scale_pow2_f32(mh.add(ml), k_shl4).0
    }
}

// --- Vectorized `erfc` kernels ---

#[inline(always)]
fn erfc_f64_vec<V: SimdFloat<Scalar = f64, ScalarBits = u64>>(x: V) -> V {
    let zero = V::splat(0.0);
    let one = V::splat(1.0);
    let two = V::splat(2.0);

    let nan = x.is_nan();
    let a = x.abs();
    let is_neg = x.cmp_lt(zero);
    let neg_sat = x.cmp_lt(V::splat(-ERFC_F64_NEG_SAT_GT));
    let pos_zero = x.cmp_gt(V::splat(ERFC_F64_ZERO_GT));
    // Trigger cold subnormal patch strictly on `26.5 < x <= ERFC_F64_ZERO_GT`.
    let sub_patch = V::select(pos_zero, zero, x).cmp_gt(V::splat(ERFC_F64_SUB_FAST_MAX));
    let is_tail = a.cmp_gt(V::splat(ERF_SMALL_MAX_F64));

    // Small path: |x| <= 0.46875 -> 1 - erf(x) via FastTwoSum(1.0, -erf_hi)
    let xs_s = V::select(V::mask_or(nan, is_tail), zero, x);
    let (erf_hi, erf_lo) = erf_small_dd_f64(xs_s);
    let w = one.sub(erf_hi);
    let w_err = one.sub(w).sub(erf_hi);
    let y_small = w.add(w_err.sub(erf_lo));

    // Tail path: 0.46875 < |x| <= 26.5 (positive) or <= ERFC_F64_NEG_SAT_GT (negative)
    let special_tail = V::mask_or(V::mask_or(nan, neg_sat), V::mask_or(pos_zero, sub_patch));
    let at = V::select(is_tail, V::select(special_tail, one, a), one);

    let m_hi = at.cmp_gt(V::splat(ERFC_TAIL_S2_F64));
    let m_01 = at.cmp_gt(V::splat(ERFC_TAIL_S1_F64));
    let m_23 = at.cmp_gt(V::splat(ERFC_TAIL_S3_F64));
    macro_rules! sel4 {
        ($arr:ident) => {
            V::select(
                m_hi,
                V::select(m_23, V::splat($arr[3]), V::splat($arr[2])),
                V::select(m_01, V::splat($arr[1]), V::splat($arr[0])),
            )
        };
        ($mat:ident, $k:expr) => {
            V::select(
                m_hi,
                V::select(m_23, V::splat($mat[3][$k]), V::splat($mat[2][$k])),
                V::select(m_01, V::splat($mat[1][$k]), V::splat($mat[0][$k])),
            )
        };
    }

    let (eh, el, k_shl4) = exp_neg_sq_dd_f64(at);
    let (t_hi, t_lo) = mobius_inv_ap2_dd_f64(at);
    let crem = [
        sel4!(ERFC_TAIL_CREM_F64, 0),
        sel4!(ERFC_TAIL_CREM_F64, 1),
        sel4!(ERFC_TAIL_CREM_F64, 2),
        sel4!(ERFC_TAIL_CREM_F64, 3),
        sel4!(ERFC_TAIL_CREM_F64, 4),
        sel4!(ERFC_TAIL_CREM_F64, 5),
        sel4!(ERFC_TAIL_CREM_F64, 6),
        sel4!(ERFC_TAIL_CREM_F64, 7),
        sel4!(ERFC_TAIL_CREM_F64, 8),
        sel4!(ERFC_TAIL_CREM_F64, 9),
        sel4!(ERFC_TAIL_CREM_F64, 10),
    ];
    let (mh, ml) = eval_erfc_dd_mant(
        eh,
        el,
        t_hi,
        t_lo,
        sel4!(ERFC_TAIL_TC_F64),
        sel4!(ERFC_TAIL_C0_HI_F64),
        sel4!(ERFC_TAIL_C0_LO_F64),
        sel4!(ERFC_TAIL_C1_HI_F64),
        sel4!(ERFC_TAIL_C1_LO_F64),
        crem,
    );
    let erfc_hi = scale_pow2_f64(mh, k_shl4);
    let erfc_lo = scale_pow2_f64(ml, k_shl4);
    let w_n = two.sub(erfc_hi);
    let w_n_err = two.sub(w_n).sub(erfc_hi);
    let y_neg = w_n.add(w_n_err.sub(erfc_lo));
    let y_pos = erfc_hi.add(erfc_lo);
    let y_tail = V::select(is_neg, y_neg, y_pos);

    let mut out = V::select(
        nan,
        x.add(x),
        V::select(
            neg_sat,
            two,
            V::select(pos_zero, zero, V::select(is_tail, y_tail, y_small)),
        ),
    );
    if V::any_mask(sub_patch) {
        out = V::patch_special(sub_patch, out, x, x, erfc_subnormal_f64);
    }
    out
}

#[inline(always)]
fn erfc_f32_vec<V: SimdFloat<Scalar = f32, ScalarBits = u32>>(x: V) -> V {
    let zero = V::splat(0.0);
    let one = V::splat(1.0);
    let two = V::splat(2.0);

    let nan = x.is_nan();
    let a = x.abs();
    let is_neg = x.cmp_lt(zero);
    let neg_sat = x.cmp_lt(V::splat(-ERFC_F32_NEG_SAT_GT));
    let pos_zero = x.cmp_gt(V::splat(ERFC_F32_ZERO_GT));
    // Trigger cold subnormal patch strictly on `9.125 < x <= ERFC_F32_ZERO_GT`.
    let sub_patch = V::select(pos_zero, zero, x).cmp_gt(V::splat(ERFC_F32_SUB_FAST_MAX));
    let is_tail = a.cmp_gt(V::splat(ERF_SMALL_MAX_F32));

    let xs_s = V::select(V::mask_or(nan, is_tail), zero, x);
    let (erf_hi, erf_lo) = erf_small_dd_f32(xs_s);
    let w = one.sub(erf_hi);
    let w_err = one.sub(w).sub(erf_hi);
    let y_small = w.add(w_err.sub(erf_lo));

    let special_tail = V::mask_or(V::mask_or(nan, neg_sat), V::mask_or(pos_zero, sub_patch));
    let at = V::select(is_tail, V::select(special_tail, one, a), one);
    let (erfc_hi, erfc_lo) = erfc_tail_dd_f32(at);
    let w_n = two.sub(erfc_hi);
    let w_n_err = two.sub(w_n).sub(erfc_hi);
    let y_neg = w_n.add(w_n_err.sub(erfc_lo));
    let y_pos = erfc_hi.add(erfc_lo);
    let y_tail = V::select(is_neg, y_neg, y_pos);

    let mut out = V::select(
        nan,
        x.add(x),
        V::select(
            neg_sat,
            two,
            V::select(pos_zero, zero, V::select(is_tail, y_tail, y_small)),
        ),
    );
    if V::any_mask(sub_patch) {
        out = V::patch_special(sub_patch, out, x, x, erfc_subnormal_f32);
    }
    out
}

/// Compute `erfc(x)` for each `f64` element of `src` and write results into `dst` (`< 1.0 ULP`).
///
/// Preserves IEEE-754-2019 / C99 Annex F special values: `erfc(±0.0) == 1.0`,
/// `erfc(+Inf) == +0.0`, `erfc(-Inf) == 2.0`, subnormal inputs satisfy `erfc(x) == 1.0`
/// (`0.0 ULP`), subnormal outputs on `(26.5, 27.226]` round accurately (`< 1.0 ULP`), and
/// `NaN` inputs propagate as quiet `NaN`.
///
/// # Errors
///
/// Returns [`crate::VmlError::LengthMismatch`] without modifying `dst` if
/// `src.len() != dst.len()`.
///
/// # Examples
///
/// ```
/// use linearspan_vml::erfc_f64_into;
///
/// let src = [-0.0_f64, 0.0, 1.0, f64::INFINITY, f64::NEG_INFINITY];
/// let mut dst = [0.0_f64; 5];
/// erfc_f64_into(&src, &mut dst)?;
/// assert_eq!(dst[0], 1.0);
/// assert_eq!(dst[1], 1.0);
/// assert!((dst[2] - 0.157299207050285).abs() < 1e-14);
/// assert_eq!(dst[3].to_bits(), 0.0_f64.to_bits());
/// assert_eq!(dst[4], 2.0);
/// # Ok::<(), linearspan_vml::VmlError>(())
/// ```
#[inline]
pub fn erfc_f64_into(src: &[f64], dst: &mut [f64]) -> Result<()> {
    check_len(src.len(), dst.len())?;
    dispatch_f64_into(src, dst, ErfcF64Op);
    Ok(())
}

/// Compute `erfc(x)` in place for each `f64` element of `buf` (`< 1.0 ULP`).
///
/// # Examples
///
/// ```
/// use linearspan_vml::erfc_f64_in_place;
///
/// let mut buf = [0.0_f64, f64::NEG_INFINITY, f64::INFINITY];
/// erfc_f64_in_place(&mut buf);
/// assert_eq!(buf, [1.0, 2.0, 0.0]);
/// ```
#[inline]
pub fn erfc_f64_in_place(buf: &mut [f64]) {
    dispatch_f64_in_place(buf, ErfcF64Op);
}

/// Compute `erfc(x)` for each `f32` element of `src` and write results into `dst` (`< 1.0 ULP`).
///
/// Preserves IEEE-754-2019 / C99 Annex F special values: `erfc(±0.0) == 1.0`,
/// `erfc(+Inf) == +0.0`, `erfc(-Inf) == 2.0`, subnormal inputs satisfy `erfc(x) == 1.0`
/// (`0.0 ULP`), subnormal outputs on `(9.125, 10.054]` round accurately (`< 1.0 ULP`), and
/// `NaN` inputs propagate as quiet `NaN`.
///
/// # Errors
///
/// Returns [`crate::VmlError::LengthMismatch`] without modifying `dst` if
/// `src.len() != dst.len()`.
///
/// # Examples
///
/// ```
/// use linearspan_vml::erfc_f32_into;
///
/// let src = [-0.0_f32, 0.0, 1.0, f32::INFINITY, f32::NEG_INFINITY];
/// let mut dst = [0.0_f32; 5];
/// erfc_f32_into(&src, &mut dst)?;
/// assert_eq!(dst[0], 1.0);
/// assert_eq!(dst[1], 1.0);
/// assert!((dst[2] - 0.1572992).abs() < 1e-6);
/// assert_eq!(dst[3].to_bits(), 0.0_f32.to_bits());
/// assert_eq!(dst[4], 2.0);
/// # Ok::<(), linearspan_vml::VmlError>(())
/// ```
#[inline]
pub fn erfc_f32_into(src: &[f32], dst: &mut [f32]) -> Result<()> {
    check_len(src.len(), dst.len())?;
    dispatch_f32_into(src, dst, ErfcF32Op);
    Ok(())
}

/// Compute `erfc(x)` in place for each `f32` element of `buf` (`< 1.0 ULP`).
///
/// # Examples
///
/// ```
/// use linearspan_vml::erfc_f32_in_place;
///
/// let mut buf = [0.0_f32, f32::NEG_INFINITY, f32::INFINITY];
/// erfc_f32_in_place(&mut buf);
/// assert_eq!(buf, [1.0, 2.0, 0.0]);
/// ```
#[inline]
pub fn erfc_f32_in_place(buf: &mut [f32]) {
    dispatch_f32_in_place(buf, ErfcF32Op);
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

    fn test_inputs_f64() -> Vec<f64> {
        vec![
            0.0,
            -0.0,
            f64::from_bits(1),
            -f64::from_bits(1),
            f64::from_bits(0x000f_ffff_ffff_ffff),
            -f64::from_bits(0x000f_ffff_ffff_ffff),
            f64::MIN_POSITIVE,
            -f64::MIN_POSITIVE,
            f64::from_bits(ERF_SMALL_MAX_F64.to_bits() - 1),
            ERF_SMALL_MAX_F64,
            f64::from_bits(ERF_SMALL_MAX_F64.to_bits() + 1),
            -ERF_SMALL_MAX_F64,
            0.5,
            -0.5,
            1.0,
            -1.0,
            ERFC_TAIL_S1_F64,
            f64::from_bits(ERFC_TAIL_S1_F64.to_bits() + 1),
            -ERFC_TAIL_S1_F64,
            2.0,
            -2.0,
            ERFC_TAIL_S2_F64,
            f64::from_bits(ERFC_TAIL_S2_F64.to_bits() + 1),
            -ERFC_TAIL_S2_F64,
            -ERFC_F64_NEG_SAT_GT,
            -f64::from_bits(ERFC_F64_NEG_SAT_GT.to_bits() + 1),
            ERFC_TAIL_S3_F64,
            f64::from_bits(ERFC_TAIL_S3_F64.to_bits() + 1),
            15.0,
            ERFC_F64_SUB_FAST_MAX,
            f64::from_bits(ERFC_F64_SUB_FAST_MAX.to_bits() + 1),
            26.6,
            27.0,
            27.2,
            ERFC_F64_ZERO_GT,
            f64::from_bits(ERFC_F64_ZERO_GT.to_bits() + 1),
            30.0,
            -30.0,
            f64::MAX,
            -f64::MAX,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::from_bits(QNAN_F64_BITS),
            f64::from_bits(SNAN_F64_BITS),
        ]
    }

    fn test_inputs_f32() -> Vec<f32> {
        vec![
            0.0,
            -0.0,
            f32::from_bits(1),
            -f32::from_bits(1),
            f32::from_bits(0x007f_ffff),
            -f32::from_bits(0x007f_ffff),
            f32::MIN_POSITIVE,
            -f32::MIN_POSITIVE,
            f32::from_bits(ERF_SMALL_MAX_F32.to_bits() - 1),
            ERF_SMALL_MAX_F32,
            f32::from_bits(ERF_SMALL_MAX_F32.to_bits() + 1),
            -ERF_SMALL_MAX_F32,
            0.5,
            -0.5,
            1.0,
            -1.0,
            2.25,
            f32::from_bits(2.25_f32.to_bits() + 1),
            -2.25,
            -ERFC_F32_NEG_SAT_GT,
            -f32::from_bits(ERFC_F32_NEG_SAT_GT.to_bits() + 1),
            5.0,
            ERFC_F32_SUB_FAST_MAX,
            f32::from_bits(ERFC_F32_SUB_FAST_MAX.to_bits() + 1),
            9.3,
            9.6,
            10.0,
            ERFC_F32_ZERO_GT,
            f32::from_bits(ERFC_F32_ZERO_GT.to_bits() + 1),
            12.0,
            -12.0,
            f32::MAX,
            -f32::MAX,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::from_bits(QNAN_F32_BITS),
            f32::from_bits(SNAN_F32_BITS),
        ]
    }

    #[test]
    fn length_mismatch_and_empty_slices() {
        let mut empty64: [f64; 0] = [];
        assert_eq!(erfc_f64_into(&[], &mut empty64), Ok(()));
        erfc_f64_in_place(&mut empty64);

        let mut empty32: [f32; 0] = [];
        assert_eq!(erfc_f32_into(&[], &mut empty32), Ok(()));
        erfc_f32_in_place(&mut empty32);

        let mut dst64 = [5.0_f64, -2.0];
        let orig64 = dst64;
        assert_eq!(
            erfc_f64_into(&[1.0, 2.0, 3.0], &mut dst64),
            Err(VmlError::LengthMismatch {
                src_len: 3,
                dst_len: 2,
            })
        );
        assert_eq!(dst64, orig64);

        let mut dst32 = [5.0_f32, -2.0, 8.0];
        let orig32 = dst32;
        assert_eq!(
            erfc_f32_into(&[1.0, 2.0], &mut dst32),
            Err(VmlError::LengthMismatch {
                src_len: 2,
                dst_len: 3,
            })
        );
        assert_eq!(dst32, orig32);
    }

    #[test]
    fn special_values_subnormals_and_saturation() {
        let s64 = [
            0.0_f64,
            -0.0,
            f64::from_bits(1),
            -f64::from_bits(1),
            f64::from_bits(0x000f_ffff_ffff_ffff),
            -f64::from_bits(0x000f_ffff_ffff_ffff),
            0.5,
            1.0,
            2.0,
            -ERFC_F64_NEG_SAT_GT,
            -f64::from_bits(ERFC_F64_NEG_SAT_GT.to_bits() + 1),
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::from_bits(QNAN_F64_BITS),
            f64::from_bits(SNAN_F64_BITS),
        ];
        let mut d64 = [0.0_f64; 15];
        erfc_f64_into(&s64, &mut d64).unwrap();

        for (i, &y) in d64.iter().enumerate().take(6) {
            assert_eq!(y.to_bits(), 1.0_f64.to_bits(), "idx={i}");
        }
        assert!((d64[6] - 0.4795001221869535).abs() < 1e-15);
        assert!((d64[7] - 0.15729920705028513).abs() < 1e-15);
        assert!((d64[8] - 0.004677734981047266).abs() < 1e-17);
        assert!(d64[9] < 2.0 && d64[9] > 2.0 - 4.0 * f64::EPSILON);
        assert_eq!(d64[10].to_bits(), 2.0_f64.to_bits());
        assert_eq!(d64[11].to_bits(), 0.0_f64.to_bits());
        assert_eq!(d64[12].to_bits(), 2.0_f64.to_bits());
        assert!(d64[13].is_nan());
        assert!(d64[14].is_nan());
        #[cfg(not(miri))]
        assert_ne!(d64[14].to_bits() & (1_u64 << 51), 0, "sNaN must be quieted");

        let s32 = [
            0.0_f32,
            -0.0,
            f32::from_bits(1),
            -f32::from_bits(1),
            f32::from_bits(0x007f_ffff),
            -f32::from_bits(0x007f_ffff),
            0.5,
            1.0,
            2.0,
            -ERFC_F32_NEG_SAT_GT,
            -f32::from_bits(ERFC_F32_NEG_SAT_GT.to_bits() + 1),
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::from_bits(QNAN_F32_BITS),
            f32::from_bits(SNAN_F32_BITS),
        ];
        let mut d32 = [0.0_f32; 15];
        erfc_f32_into(&s32, &mut d32).unwrap();

        for (i, &y) in d32.iter().enumerate().take(6) {
            assert_eq!(y.to_bits(), 1.0_f32.to_bits(), "idx={i}");
        }
        assert!((d32[6] - 0.4795001).abs() < 1e-6);
        assert!((d32[7] - 0.1572992).abs() < 1e-6);
        assert!((d32[8] - 0.004677735).abs() < 1e-8);
        assert!(d32[9] < 2.0 && d32[9] > 2.0 - 4.0 * f32::EPSILON);
        assert_eq!(d32[10].to_bits(), 2.0_f32.to_bits());
        assert_eq!(d32[11].to_bits(), 0.0_f32.to_bits());
        assert_eq!(d32[12].to_bits(), 2.0_f32.to_bits());
        assert!(d32[13].is_nan());
        assert!(d32[14].is_nan());
        #[cfg(not(miri))]
        assert_ne!(d32[14].to_bits() & (1_u32 << 22), 0, "sNaN must be quieted");
    }

    #[test]
    fn subnormal_tails_f64_and_f32() {
        // f64 subnormal transition strip (26.5, 27.226017111108362]
        let tail64 = [
            ERFC_F64_SUB_FAST_MAX,
            26.55,
            26.6,
            26.75,
            26.9,
            27.0,
            27.15,
            27.2,
            ERFC_F64_ZERO_GT,
            f64::from_bits(ERFC_F64_ZERO_GT.to_bits() + 1),
        ];
        let mut out64 = [0.0_f64; 10];
        erfc_f64_into(&tail64, &mut out64).unwrap();
        assert!(out64[0].is_normal() && out64[0] > 0.0);
        for &y in &out64[2..=8] {
            assert!(y.is_subnormal() && y > 0.0, "expected subnormal, got {y:?}");
        }
        assert_eq!(out64[8].to_bits(), 1, "last nonzero erfc_f64 is 5e-324");
        assert_eq!(out64[9].to_bits(), 0, "first underflowed erfc_f64 is +0.0");
        for w in out64.windows(2) {
            assert!(w[0] > w[1], "erfc_f64 tail must be strictly decreasing");
        }

        // f32 subnormal transition strip (9.125, 10.05419445]
        let tail32 = [
            ERFC_F32_SUB_FAST_MAX,
            9.2,
            9.35,
            9.5,
            9.7,
            9.85,
            9.95,
            ERFC_F32_ZERO_GT,
            f32::from_bits(ERFC_F32_ZERO_GT.to_bits() + 1),
        ];
        let mut out32 = [0.0_f32; 9];
        erfc_f32_into(&tail32, &mut out32).unwrap();
        assert!(out32[0].is_normal() && out32[0] > 0.0);
        for &y in &out32[1..=7] {
            assert!(y.is_subnormal() && y > 0.0, "expected subnormal, got {y:?}");
        }
        assert_eq!(out32[7].to_bits(), 1, "last nonzero erfc_f32 is 1.4e-45");
        assert_eq!(out32[8].to_bits(), 0, "first underflowed erfc_f32 is +0.0");
        for w in out32.windows(2) {
            assert!(w[0] > w[1], "erfc_f32 tail must be strictly decreasing");
        }
    }

    #[test]
    fn reflection_symmetry_erfc_neg_x_eq_2_minus_erfc_x() {
        let xs64 = [
            0.0_f64,
            1e-12,
            0.25,
            ERF_SMALL_MAX_F64,
            f64::from_bits(ERF_SMALL_MAX_F64.to_bits() + 1),
            0.75,
            1.375,
            2.0,
            2.75,
            4.5,
            ERFC_F64_NEG_SAT_GT,
            6.5,
            26.6,
            f64::INFINITY,
        ];
        let neg64: Vec<f64> = xs64.iter().map(|&x| -x).collect();
        let mut yp64 = vec![0.0_f64; xs64.len()];
        let mut yn64 = vec![0.0_f64; xs64.len()];
        erfc_f64_into(&xs64, &mut yp64).unwrap();
        erfc_f64_into(&neg64, &mut yn64).unwrap();
        for i in 0..xs64.len() {
            let expected = 2.0 - yp64[i];
            assert!(
                yn64[i].to_bits().abs_diff(expected.to_bits()) <= 1,
                "erfc_f64(-x) vs 2 - erfc_f64(x) at x={:?}: got {:?} vs {:?}",
                xs64[i],
                yn64[i],
                expected
            );
        }

        let xs32 = [
            0.0_f32,
            1e-6,
            0.25,
            ERF_SMALL_MAX_F32,
            f32::from_bits(ERF_SMALL_MAX_F32.to_bits() + 1),
            0.75,
            1.5,
            2.25,
            3.5,
            ERFC_F32_NEG_SAT_GT,
            5.0,
            9.5,
            f32::INFINITY,
        ];
        let neg32: Vec<f32> = xs32.iter().map(|&x| -x).collect();
        let mut yp32 = vec![0.0_f32; xs32.len()];
        let mut yn32 = vec![0.0_f32; xs32.len()];
        erfc_f32_into(&xs32, &mut yp32).unwrap();
        erfc_f32_into(&neg32, &mut yn32).unwrap();
        for i in 0..xs32.len() {
            let expected = 2.0_f32 - yp32[i];
            assert!(
                yn32[i].to_bits().abs_diff(expected.to_bits()) <= 1,
                "erfc_f32(-x) vs 2 - erfc_f32(x) at x={:?}: got {:?} vs {:?}",
                xs32[i],
                yn32[i],
                expected
            );
        }
    }

    #[test]
    fn cross_isa_zero_ulp_parity() {
        let base64 = test_inputs_f64();
        let base32 = test_inputs_f32();
        let lengths: &[usize] = if cfg!(miri) {
            &[0, 1, 2, 3, 4, 7, 8, 15, 16, 17, 33]
        } else {
            &[0, 1, 2, 3, 4, 7, 8, 15, 16, 17, 31, 32, 33, 64, 67]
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
                let mut ref64 = vec![0.0_f64; n];
                let mut got64 = vec![0.0_f64; n];
                let mut ip64 = s64.to_vec();
                scalar::map_f64_into(s64, &mut ref64, ErfcF64Op);
                erfc_f64_into(s64, &mut got64).unwrap();
                erfc_f64_in_place(&mut ip64);
                for i in 0..n {
                    assert_f64_bits_or_nan(got64[i], ref64[i], "erfc_f64_into");
                    assert_f64_bits_or_nan(ip64[i], ref64[i], "erfc_f64_in_place");
                }

                let s32 = &full32[off..off + n];
                let mut ref32 = vec![0.0_f32; n];
                let mut got32 = vec![0.0_f32; n];
                let mut ip32 = s32.to_vec();
                scalar::map_f32_into(s32, &mut ref32, ErfcF32Op);
                erfc_f32_into(s32, &mut got32).unwrap();
                erfc_f32_in_place(&mut ip32);
                for i in 0..n {
                    assert_f32_bits_or_nan(got32[i], ref32[i], "erfc_f32_into");
                    assert_f32_bits_or_nan(ip32[i], ref32[i], "erfc_f32_in_place");
                }
            }
        }
    }

    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    #[test]
    fn explicit_x86_backends_match_scalar_bitwise() {
        let base64 = test_inputs_f64();
        let base32 = test_inputs_f32();
        let n = 67;
        let s64: Vec<f64> = (0..n).map(|i| base64[i % base64.len()]).collect();
        let s32: Vec<f32> = (0..n).map(|i| base32[i % base32.len()]).collect();

        let mut r64 = vec![0.0_f64; n];
        let mut g64 = vec![0.0_f64; n];
        let mut ip64 = vec![0.0_f64; n];
        let mut r32 = vec![0.0_f32; n];
        let mut g32 = vec![0.0_f32; n];
        let mut ip32 = vec![0.0_f32; n];

        scalar::map_f64_into(&s64, &mut r64, ErfcF64Op);
        scalar::map_f32_into(&s32, &mut r32, ErfcF32Op);

        if crate::simd::x86_avx2::has_avx2_fma() {
            crate::simd::x86_avx2::map_f64_into(&s64, &mut g64, ErfcF64Op);
            ip64.copy_from_slice(&s64);
            crate::simd::x86_avx2::map_f64_in_place(&mut ip64, ErfcF64Op);
            crate::simd::x86_avx2::map_f32_into(&s32, &mut g32, ErfcF32Op);
            ip32.copy_from_slice(&s32);
            crate::simd::x86_avx2::map_f32_in_place(&mut ip32, ErfcF32Op);
            for i in 0..n {
                assert_f64_bits_or_nan(g64[i], r64[i], "avx2 erfc_f64 into");
                assert_f64_bits_or_nan(ip64[i], r64[i], "avx2 erfc_f64 in_place");
                assert_f32_bits_or_nan(g32[i], r32[i], "avx2 erfc_f32 into");
                assert_f32_bits_or_nan(ip32[i], r32[i], "avx2 erfc_f32 in_place");
            }
        }

        if crate::simd::x86_avx512::has_avx512() {
            crate::simd::x86_avx512::map_f64_into(&s64, &mut g64, ErfcF64Op);
            ip64.copy_from_slice(&s64);
            crate::simd::x86_avx512::map_f64_in_place(&mut ip64, ErfcF64Op);
            crate::simd::x86_avx512::map_f32_into(&s32, &mut g32, ErfcF32Op);
            ip32.copy_from_slice(&s32);
            crate::simd::x86_avx512::map_f32_in_place(&mut ip32, ErfcF32Op);
            for i in 0..n {
                assert_f64_bits_or_nan(g64[i], r64[i], "avx512 erfc_f64 into");
                assert_f64_bits_or_nan(ip64[i], r64[i], "avx512 erfc_f64 in_place");
                assert_f32_bits_or_nan(g32[i], r32[i], "avx512 erfc_f32 into");
                assert_f32_bits_or_nan(ip32[i], r32[i], "avx512 erfc_f32 in_place");
            }
        }
    }
}
