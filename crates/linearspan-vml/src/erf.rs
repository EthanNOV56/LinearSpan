//! Vectorized error function `erf` kernels (`f64` & `f32`) certified `< 1.0 ULP`, plus shared
//! `pub(crate)` double-double building blocks reused by [`crate::erfc`].
//!
//! Evaluates $\operatorname{erf}(x) = \frac{2}{\sqrt{\pi}} \int_0^x e^{-t^2}\,dt$ 100%
//! branchlessly in-register (`0` cold calls):
//! - Small band ($|x| \le \frac{15}{32} = 0.46875$): `TwoSqr` + double-double split of
//!   $\frac{2}{\sqrt{\pi}}$ and $-\frac{2}{3\sqrt{\pi}}$, returning a 106-bit (`f64`) / 48-bit
//!   (`f32`) pair and rounding subnormals as $\frac{2}{\sqrt{\pi}} x$ (`< 0.75 ULP`).
//! - Tail band ($0.46875 < |x| \le \text{SAT}$): exact `TwoSqr` + normalized double-double
//!   Tang $e^{-a^2}$, 1-division Sterbenz-exact Möbius transform $t = 1 / (a + 2)$ over a
//!   2-segment polynomial, separate `scale_pow2` on `(mh, ml)`, and `FastTwoSum(1.0, -erfc_hi)`.
//! - Saturation ($|x| > \text{SAT}$, including `±Inf`): exact `±1.0` with sign restored via
//!   bitwise XOR; `qNaN`/`sNaN` quieted via `x + x`.

use crate::error::{Result, check_len};
use crate::exp::{
    EXP2_16_F32, EXP2_16_F64, RNE_SHIFT_F32, RNE_SHIFT_F32_BITS, RNE_SHIFT_F64, RNE_SHIFT_F64_BITS,
    exp_poly_f32, exp_poly_f64, scale_pow2_f32, scale_pow2_f64,
};
use crate::simd::{
    SimdFloat, UnaryF32Op, UnaryF64Op, dispatch_f32_in_place, dispatch_f32_into,
    dispatch_f64_in_place, dispatch_f64_into,
};

// --- Shared reduction & small-band constants (`from_bits` avoids lossy float literals) ---

const SIGN_MASK_F64: u64 = 0x8000_0000_0000_0000;
const SIGN_MASK_F32: u32 = 0x8000_0000;

const INV_LN2_16_F64: f64 = f64::from_bits(0x4037_1547_652b_82fe);
const LN2_16_HI_F64: f64 = f64::from_bits(0x3fa6_2e42_fefa_0000);
const NEG_LN2_16_LO_F64: f64 = f64::from_bits(0xbd3c_f79a_bc9e_3b3a);

const INV_LN2_16_F32: f32 = f32::from_bits(0x41b8_aa3b);
const LN2_16_HI_F32: f32 = f32::from_bits(0x3d31_7000);
const NEG_LN2_16_LO_F32: f32 = f32::from_bits(0xb605_fdf4);

pub(crate) const ERF_SMALL_MAX_F64: f64 = f64::from_bits(0x3fde_0000_0000_0000); // 0.46875
pub(crate) const ERF_SMALL_MAX_F32: f32 = f32::from_bits(0x3ef0_0000); // 0.46875

const C0_HI_F64: f64 = f64::from_bits(0x3ff2_0dd7_5042_9b6d);
const C0_LO_F64: f64 = f64::from_bits(0x3c71_ae3a_914f_ed80);
const ERF_SMALL_C3_HI_F64: f64 = f64::from_bits(0xbfd8_1274_6b03_79da);
const ERF_SMALL_C3_LO_F64: f64 = f64::from_bits(0xbc67_7bdd_2db0_5c72);
const ERF_SMALL_CREM_F64: [f64; 7] = [
    f64::from_bits(0x3fbc_e2f2_1a04_0f01),
    f64::from_bits(0xbf9b_82ce_3111_d967),
    f64::from_bits(0x3f75_65bc_c843_6ac4),
    f64::from_bits(0xbf4c_02d7_9b6d_559b),
    f64::from_bits(0x3f1f_994c_be43_4240),
    f64::from_bits(0xbeef_2c34_da47_2f98),
    f64::from_bits(0x3eb9_0e59_9c77_8778),
];

const C0_HI_F32: f32 = f32::from_bits(0x3f90_6ebb);
const C0_LO_F32: f32 = f32::from_bits(0xb37b_d649);
const ERF_SMALL_C3_HI_F32: f32 = f32::from_bits(0xbec0_939f);
const ERF_SMALL_C3_LO_F32: f32 = f32::from_bits(0x309e_23db);
const ERF_SMALL_CREM_F32: [f32; 3] = [
    f32::from_bits(0x3de7_148b),
    f32::from_bits(0xbcdb_6f98),
    f32::from_bits(0x3b9c_de2d),
];

const ERF_F64_SAT_GT: f64 = f64::from_bits(0x4017_afb4_8dc9_6626);
const ERF_F32_SAT_GT: f32 = f32::from_bits(0x407a_d444);

// --- erf_f64 2-segment Sterbenz-exact tail ([0.46875, 2.0] tc=0.3125, (2.0, 5.9216] tc=0.1875) ---

const ERF_TAIL_SPLIT_F64: f64 = f64::from_bits(0x4000_0000_0000_0000); // 2.0
const ERF_TAIL_TC_F64: [f64; 2] = [
    f64::from_bits(0x3fd4_0000_0000_0000),
    f64::from_bits(0x3fc8_0000_0000_0000),
];
const ERF_TAIL_C0_HI_F64: [f64; 2] = [
    f64::from_bits(0x3ff3_6190_cd34_65ed),
    f64::from_bits(0x3feb_bb4b_72bf_870b),
];
const ERF_TAIL_C0_LO_F64: [f64; 2] = [
    f64::from_bits(0x3c76_ee5f_576e_d330),
    f64::from_bits(0x3c79_c8b8_b795_1ea7),
];
const ERF_TAIL_C1_HI_F64: [f64; 2] = [
    f64::from_bits(0x400a_a205_44af_2b80),
    f64::from_bits(0x4001_c652_14e6_4441),
];
const ERF_TAIL_C1_LO_F64: [f64; 2] = [
    f64::from_bits(0xbc91_0c18_e059_2e91),
    f64::from_bits(0xbcab_a263_a3f3_b8b9),
];
const ERF_TAIL_CREM_F64: [[f64; 11]; 2] = [
    [
        f64::from_bits(0x4013_1119_5792_6166),
        f64::from_bits(0x3fe8_6cd9_0ac0_681a),
        f64::from_bits(0xc01b_1150_ab2b_9861),
        f64::from_bits(0xbff5_7882_7193_203f),
        f64::from_bits(0x402c_438d_9ea0_de28),
        f64::from_bits(0xc016_edb3_229a_4124),
        f64::from_bits(0xc03d_3565_e8d6_d83f),
        f64::from_bits(0x4046_e008_9f6d_11ef),
        f64::from_bits(0x4036_8d5e_44cd_260f),
        f64::from_bits(0xc064_1cb9_6be7_2ec1),
        f64::from_bits(0x4068_02f2_20da_0ee6),
    ],
    [
        f64::from_bits(0x400f_6437_62c5_c52d),
        f64::from_bits(0x400b_2e27_37fc_99d4),
        f64::from_bits(0xc006_d142_bf0d_fd29),
        f64::from_bits(0xc023_6ffa_2e46_d6fc),
        f64::from_bits(0x4004_e347_724c_a570),
        f64::from_bits(0x403d_66ce_b057_15b8),
        f64::from_bits(0xc023_fe4c_5a1d_7503),
        f64::from_bits(0xc05a_0b68_09c2_306e),
        f64::from_bits(0x4057_3b8b_af62_fecb),
        f64::from_bits(0x4076_887b_c37f_a578),
        f64::from_bits(0xc087_b947_be1f_91d5),
    ],
];

// --- Shared f32 2-segment Sterbenz-exact tail ([0.46875, 2.25] tc=0.3125, (2.25, 10.06] tc=0.125) ---

const ERFC_TAIL_SPLIT_F32: f32 = f32::from_bits(0x4010_0000); // 2.25
pub(crate) const ERFC_TAIL_TC_F32: [f32; 2] =
    [f32::from_bits(0x3ea0_0000), f32::from_bits(0x3e00_0000)];
pub(crate) const ERFC_TAIL_C0_HI_F32: [f32; 2] =
    [f32::from_bits(0x3f9b_0c86), f32::from_bits(0x3f3e_01a4)];
pub(crate) const ERFC_TAIL_C0_LO_F32: [f32; 2] =
    [f32::from_bits(0x3353_5ec5), f32::from_bits(0x3211_a943)];
pub(crate) const ERFC_TAIL_C1_HI_F32: [f32; 2] =
    [f32::from_bits(0x4055_102a), f32::from_bits(0x3fe2_f83d)];
pub(crate) const ERFC_TAIL_C1_LO_F32: [f32; 2] =
    [f32::from_bits(0x3307_b308), f32::from_bits(0x3268_79ee)];
pub(crate) const ERFC_TAIL_CREM_F32: [[f32; 7]; 2] = [
    [
        f32::from_bits(0x4098_88ca),
        f32::from_bits(0x3f43_6730),
        f32::from_bits(0xc0d8_898a),
        f32::from_bits(0xbfac_2d58),
        f32::from_bits(0x4161_92f4),
        f32::from_bits(0xc0a2_bdd8),
        f32::from_bits(0xc1d1_8539),
    ],
    [
        f32::from_bits(0x404f_9a1e),
        f32::from_bits(0x406e_f820),
        f32::from_bits(0x3db6_f2e8),
        f32::from_bits(0xc105_e2fb),
        f32::from_bits(0xc112_3611),
        f32::from_bits(0x41b1_74b1),
        f32::from_bits(0x4190_bf5c),
    ],
];

#[derive(Clone, Copy)]
pub(crate) struct ErfF64Op;

#[derive(Clone, Copy)]
pub(crate) struct ErfF32Op;

impl UnaryF64Op for ErfF64Op {
    #[inline(always)]
    fn eval<V: SimdFloat<Scalar = f64, ScalarBits = u64>>(self, x: V) -> V {
        erf_f64_vec(x)
    }
}

impl UnaryF32Op for ErfF32Op {
    #[inline(always)]
    fn eval<V: SimdFloat<Scalar = f32, ScalarBits = u32>>(self, x: V) -> V {
        erf_f32_vec(x)
    }
}

// --- Shared pub(crate) building blocks used by both `erf` and `erfc` ---

#[inline(always)]
pub(crate) fn erf_small_dd_f64<V: SimdFloat<Scalar = f64, ScalarBits = u64>>(x: V) -> (V, V) {
    let u_hi = x.mul(x);
    let u_lo = x.fmadd(x, u_hi.neg());
    let u2 = u_hi.mul(u_hi);
    let u4 = u2.mul(u2);
    let p01 = u_hi.fmadd(
        V::splat(ERF_SMALL_CREM_F64[1]),
        V::splat(ERF_SMALL_CREM_F64[0]),
    );
    let p23 = u_hi.fmadd(
        V::splat(ERF_SMALL_CREM_F64[3]),
        V::splat(ERF_SMALL_CREM_F64[2]),
    );
    let p45 = u_hi.fmadd(
        V::splat(ERF_SMALL_CREM_F64[5]),
        V::splat(ERF_SMALL_CREM_F64[4]),
    );
    let p_rem = u4.fmadd(
        u2.fmadd(V::splat(ERF_SMALL_CREM_F64[6]), p45),
        u2.fmadd(p23, p01),
    );

    let c0_hi = V::splat(C0_HI_F64);
    let lin_hi = x.mul(c0_hi);
    let lin_lo = x.fmadd(V::splat(C0_LO_F64), x.fmadd(c0_hi, lin_hi.neg()));

    let c3_hi = V::splat(ERF_SMALL_C3_HI_F64);
    let x_u_hi = x.mul(u_hi);
    let x_u_lo = x.fmadd(u_hi, x_u_hi.neg());
    let cub_hi = x_u_hi.mul(c3_hi);
    let cub_lo = x_u_hi.fmadd(c3_hi, cub_hi.neg()).add(x_u_hi.fmadd(
        u_hi.fmadd(p_rem, V::splat(ERF_SMALL_C3_LO_F64)),
        x_u_lo.add(x.mul(u_lo)).mul(c3_hi),
    ));

    // |lin_hi| >= |cub_hi| unconditionally on |x| <= 0.46875.
    let s_hi = lin_hi.add(cub_hi);
    let e_s = cub_hi.sub(s_hi.sub(lin_hi));
    let s_lo = e_s.add(lin_lo.add(cub_lo));
    let erf_hi = s_hi.add(s_lo);
    let erf_lo = s_lo.sub(erf_hi.sub(s_hi));
    (erf_hi, erf_lo)
}

#[inline(always)]
pub(crate) fn erf_small_dd_f32<V: SimdFloat<Scalar = f32, ScalarBits = u32>>(x: V) -> (V, V) {
    let u_hi = x.mul(x);
    let u_lo = x.fmadd(x, u_hi.neg());
    let p_rem = u_hi.fmadd(
        u_hi.fmadd(
            V::splat(ERF_SMALL_CREM_F32[2]),
            V::splat(ERF_SMALL_CREM_F32[1]),
        ),
        V::splat(ERF_SMALL_CREM_F32[0]),
    );

    let c0_hi = V::splat(C0_HI_F32);
    let lin_hi = x.mul(c0_hi);
    let lin_lo = x.fmadd(V::splat(C0_LO_F32), x.fmadd(c0_hi, lin_hi.neg()));

    let c3_hi = V::splat(ERF_SMALL_C3_HI_F32);
    let x_u_hi = x.mul(u_hi);
    let x_u_lo = x.fmadd(u_hi, x_u_hi.neg());
    let cub_hi = x_u_hi.mul(c3_hi);
    let cub_lo = x_u_hi.fmadd(c3_hi, cub_hi.neg()).add(x_u_hi.fmadd(
        u_hi.fmadd(p_rem, V::splat(ERF_SMALL_C3_LO_F32)),
        x_u_lo.add(x.mul(u_lo)).mul(c3_hi),
    ));

    let s_hi = lin_hi.add(cub_hi);
    let e_s = cub_hi.sub(s_hi.sub(lin_hi));
    let s_lo = e_s.add(lin_lo.add(cub_lo));
    let erf_hi = s_hi.add(s_lo);
    let erf_lo = s_lo.sub(erf_hi.sub(s_hi));
    (erf_hi, erf_lo)
}

#[inline(always)]
pub(crate) fn exp_neg_sq_dd_f64<V: SimdFloat<Scalar = f64, ScalarBits = u64>>(
    a: V,
) -> (V, V, V::Bits) {
    let s_hi = a.mul(a);
    let s_lo = a.fmadd(a, s_hi.neg());
    let neg_s_hi = s_hi.neg();

    let rne = V::splat(RNE_SHIFT_F64);
    let z = neg_s_hi.fmadd(V::splat(INV_LN2_16_F64), rne);
    let n_bits = V::bits_sub(z.to_bits(), V::splat_bits(RNE_SHIFT_F64_BITS));
    let nf = z.sub(rne);
    let j = V::bits_and(n_bits, V::splat_bits(15));
    let k_shl4 = V::bits_sub(n_bits, j);

    let r_hi0 = nf.fnmadd(V::splat(LN2_16_HI_F64), neg_s_hi);
    let r_lo0 = nf.fmadd(V::splat(NEG_LN2_16_LO_F64), s_lo.neg());
    let r_hi = r_hi0.add(r_lo0);
    let v_r = r_hi.sub(r_hi0);
    let r_lo = r_hi0.sub(r_hi.sub(v_r)).add(r_lo0.sub(v_r));

    let (t_hi, t_lo) = V::lookup_exp_16(&EXP2_16_F64, j);
    let r2 = r_hi.mul(r_hi);
    let q_e = r_hi.add(r2.fmadd(exp_poly_f64(r_hi, r2), r_lo));
    let d_mant = t_hi.fmadd(q_e, t_lo);
    let eh = t_hi.add(d_mant);
    let el = d_mant.sub(eh.sub(t_hi));
    (eh, el, k_shl4)
}

#[inline(always)]
pub(crate) fn exp_neg_sq_dd_f32<V: SimdFloat<Scalar = f32, ScalarBits = u32>>(
    a: V,
) -> (V, V, V::Bits) {
    let s_hi = a.mul(a);
    let s_lo = a.fmadd(a, s_hi.neg());
    let neg_s_hi = s_hi.neg();

    let rne = V::splat(RNE_SHIFT_F32);
    let z = neg_s_hi.fmadd(V::splat(INV_LN2_16_F32), rne);
    let n_bits = V::bits_sub(z.to_bits(), V::splat_bits(RNE_SHIFT_F32_BITS));
    let nf = z.sub(rne);
    let j = V::bits_and(n_bits, V::splat_bits(15));
    let k_shl4 = V::bits_sub(n_bits, j);

    let r_hi0 = nf.fnmadd(V::splat(LN2_16_HI_F32), neg_s_hi);
    let r_lo0 = nf.fmadd(V::splat(NEG_LN2_16_LO_F32), s_lo.neg());
    let r_hi = r_hi0.add(r_lo0);
    let v_r = r_hi.sub(r_hi0);
    let r_lo = r_hi0.sub(r_hi.sub(v_r)).add(r_lo0.sub(v_r));

    let (t_hi, t_lo) = V::lookup_exp_16(&EXP2_16_F32, j);
    let r2 = r_hi.mul(r_hi);
    let q_e = r_hi.add(r2.fmadd(exp_poly_f32(r_hi), r_lo));
    let d_mant = t_hi.fmadd(q_e, t_lo);
    let eh = t_hi.add(d_mant);
    let el = d_mant.sub(eh.sub(t_hi));
    (eh, el, k_shl4)
}

#[inline(always)]
pub(crate) fn mobius_inv_ap2_dd_f64<V: SimdFloat<Scalar = f64, ScalarBits = u64>>(a: V) -> (V, V) {
    let one = V::splat(1.0);
    let two = V::splat(2.0);
    let ap2 = a.add(two);
    let v_a = ap2.sub(a);
    let ap2_lo = a.sub(ap2.sub(v_a)).add(two.sub(v_a));
    let t_hi = one.div(ap2);
    let t_rem = t_hi.fnmadd(ap2, one).sub(t_hi.mul(ap2_lo));
    (t_hi, t_hi.mul(t_rem))
}

#[inline(always)]
pub(crate) fn mobius_inv_ap2_dd_f32<V: SimdFloat<Scalar = f32, ScalarBits = u32>>(a: V) -> (V, V) {
    let one = V::splat(1.0);
    let two = V::splat(2.0);
    let ap2 = a.add(two);
    let v_a = ap2.sub(a);
    let ap2_lo = a.sub(ap2.sub(v_a)).add(two.sub(v_a));
    let t_hi = one.div(ap2);
    let t_rem = t_hi.fnmadd(ap2, one).sub(t_hi.mul(ap2_lo));
    (t_hi, t_hi.mul(t_rem))
}

#[inline(always)]
#[allow(
    clippy::too_many_arguments,
    reason = "Internal inlined double-double polynomial evaluator"
)]
pub(crate) fn eval_erfc_dd_mant<V: SimdFloat, const N: usize>(
    eh: V,
    el: V,
    t_hi: V,
    t_lo: V,
    tc: V,
    c0_hi: V,
    c0_lo: V,
    c1_hi: V,
    c1_lo: V,
    crem: [V; N],
) -> (V, V) {
    let s_hi = t_hi.sub(tc); // Sterbenz-exact on every segment
    let mut acc = crem[N - 1];
    let mut idx = N - 1;
    while idx > 0 {
        idx -= 1;
        acc = acc.fmadd(s_hi, crem[idx]);
    }
    let s2 = s_hi.mul(s_hi);
    let lin_hi = s_hi.mul(c1_hi);
    let lin_lo = s_hi
        .fmadd(c1_hi, lin_hi.neg())
        .add(s_hi.fmadd(c1_lo, t_lo.mul(c1_hi)));
    let p0 = c0_hi.add(lin_hi);
    let e_p0 = lin_hi.sub(p0.sub(c0_hi));
    let p_lo0 = e_p0.add(c0_lo).add(s2.fmadd(acc, lin_lo));
    let p_hi = p0.add(p_lo0);
    let p_lo = p_lo0.sub(p_hi.sub(p0));

    let gh = t_hi.mul(p_hi);
    let gl = t_hi
        .fmadd(p_hi, gh.neg())
        .add(t_hi.fmadd(p_lo, t_lo.mul(p_hi)));
    let mh = eh.mul(gh);
    let ml = eh.fmadd(gh, mh.neg()).add(eh.fmadd(gl, el.mul(gh)));
    (mh, ml)
}

#[inline(always)]
pub(crate) fn erfc_tail_dd_f32<V: SimdFloat<Scalar = f32, ScalarBits = u32>>(at: V) -> (V, V) {
    let seg1 = at.cmp_gt(V::splat(ERFC_TAIL_SPLIT_F32));
    macro_rules! sel2 {
        ($arr:ident) => {
            V::select(seg1, V::splat($arr[1]), V::splat($arr[0]))
        };
        ($mat:ident, $k:expr) => {
            V::select(seg1, V::splat($mat[1][$k]), V::splat($mat[0][$k]))
        };
    }
    let (eh, el, k_shl4) = exp_neg_sq_dd_f32(at);
    let (t_hi, t_lo) = mobius_inv_ap2_dd_f32(at);
    let crem = [
        sel2!(ERFC_TAIL_CREM_F32, 0),
        sel2!(ERFC_TAIL_CREM_F32, 1),
        sel2!(ERFC_TAIL_CREM_F32, 2),
        sel2!(ERFC_TAIL_CREM_F32, 3),
        sel2!(ERFC_TAIL_CREM_F32, 4),
        sel2!(ERFC_TAIL_CREM_F32, 5),
        sel2!(ERFC_TAIL_CREM_F32, 6),
    ];
    let (mh, ml) = eval_erfc_dd_mant(
        eh,
        el,
        t_hi,
        t_lo,
        sel2!(ERFC_TAIL_TC_F32),
        sel2!(ERFC_TAIL_C0_HI_F32),
        sel2!(ERFC_TAIL_C0_LO_F32),
        sel2!(ERFC_TAIL_C1_HI_F32),
        sel2!(ERFC_TAIL_C1_LO_F32),
        crem,
    );
    (scale_pow2_f32(mh, k_shl4), scale_pow2_f32(ml, k_shl4))
}

// --- Vectorized `erf` kernels ---

#[inline(always)]
fn erf_f64_vec<V: SimdFloat<Scalar = f64, ScalarBits = u64>>(x: V) -> V {
    let zero = V::splat(0.0);
    let one = V::splat(1.0);

    let nan = x.is_nan();
    let sign_x = V::bits_and(x.to_bits(), V::splat_bits(SIGN_MASK_F64));
    let a = x.abs();
    let sat = a.cmp_gt(V::splat(ERF_F64_SAT_GT));
    let is_tail = a.cmp_gt(V::splat(ERF_SMALL_MAX_F64));

    // Small path: a <= 0.46875
    let as_s = V::select(V::mask_or(nan, is_tail), zero, a);
    let (eh_s, el_s) = erf_small_dd_f64(as_s);
    let y_small = eh_s.add(el_s);

    // Tail path: 0.46875 < a <= ERF_F64_SAT_GT
    let at = V::select(is_tail, V::select(V::mask_or(nan, sat), one, a), one);
    let seg1 = at.cmp_gt(V::splat(ERF_TAIL_SPLIT_F64));
    macro_rules! sel2 {
        ($arr:ident) => {
            V::select(seg1, V::splat($arr[1]), V::splat($arr[0]))
        };
        ($mat:ident, $k:expr) => {
            V::select(seg1, V::splat($mat[1][$k]), V::splat($mat[0][$k]))
        };
    }
    let (eh, el, k_shl4) = exp_neg_sq_dd_f64(at);
    let (t_hi, t_lo) = mobius_inv_ap2_dd_f64(at);
    let crem = [
        sel2!(ERF_TAIL_CREM_F64, 0),
        sel2!(ERF_TAIL_CREM_F64, 1),
        sel2!(ERF_TAIL_CREM_F64, 2),
        sel2!(ERF_TAIL_CREM_F64, 3),
        sel2!(ERF_TAIL_CREM_F64, 4),
        sel2!(ERF_TAIL_CREM_F64, 5),
        sel2!(ERF_TAIL_CREM_F64, 6),
        sel2!(ERF_TAIL_CREM_F64, 7),
        sel2!(ERF_TAIL_CREM_F64, 8),
        sel2!(ERF_TAIL_CREM_F64, 9),
        sel2!(ERF_TAIL_CREM_F64, 10),
    ];
    let (mh, ml) = eval_erfc_dd_mant(
        eh,
        el,
        t_hi,
        t_lo,
        sel2!(ERF_TAIL_TC_F64),
        sel2!(ERF_TAIL_C0_HI_F64),
        sel2!(ERF_TAIL_C0_LO_F64),
        sel2!(ERF_TAIL_C1_HI_F64),
        sel2!(ERF_TAIL_C1_LO_F64),
        crem,
    );
    let erfc_hi = scale_pow2_f64(mh, k_shl4);
    let erfc_lo = scale_pow2_f64(ml, k_shl4);
    let w_t = one.sub(erfc_hi);
    let w_t_err = one.sub(w_t).sub(erfc_hi);
    let y_tail = w_t.add(w_t_err.sub(erfc_lo));

    let y_mag = V::select(sat, one, V::select(is_tail, y_tail, y_small));
    let y_signed = V::from_bits(V::bits_xor(y_mag.to_bits(), sign_x));
    V::select(nan, x.add(x), y_signed)
}

#[inline(always)]
fn erf_f32_vec<V: SimdFloat<Scalar = f32, ScalarBits = u32>>(x: V) -> V {
    let zero = V::splat(0.0);
    let one = V::splat(1.0);

    let nan = x.is_nan();
    let sign_x = V::bits_and(x.to_bits(), V::splat_bits(SIGN_MASK_F32));
    let a = x.abs();
    let sat = a.cmp_gt(V::splat(ERF_F32_SAT_GT));
    let is_tail = a.cmp_gt(V::splat(ERF_SMALL_MAX_F32));

    let as_s = V::select(V::mask_or(nan, is_tail), zero, a);
    let (eh_s, el_s) = erf_small_dd_f32(as_s);
    let y_small = eh_s.add(el_s);

    let at = V::select(is_tail, V::select(V::mask_or(nan, sat), one, a), one);
    let (erfc_hi, erfc_lo) = erfc_tail_dd_f32(at);
    let w_t = one.sub(erfc_hi);
    let w_t_err = one.sub(w_t).sub(erfc_hi);
    let y_tail = w_t.add(w_t_err.sub(erfc_lo));

    let y_mag = V::select(sat, one, V::select(is_tail, y_tail, y_small));
    let y_signed = V::from_bits(V::bits_xor(y_mag.to_bits(), sign_x));
    V::select(nan, x.add(x), y_signed)
}

/// Compute `erf(x)` for each `f64` element of `src` and write results into `dst` (`< 1.0 ULP`).
///
/// Preserves IEEE-754-2019 / C99 Annex F special values: `erf(±0.0) == ±0.0`,
/// `erf(±Inf) == ±1.0`, subnormal inputs round `(2 / sqrt(pi)) * x` (`< 0.75 ULP`), and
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
/// use linearspan_vml::erf_f64_into;
///
/// let src = [-0.0_f64, 0.0, 1.0, f64::INFINITY, f64::NEG_INFINITY];
/// let mut dst = [0.0_f64; 5];
/// erf_f64_into(&src, &mut dst)?;
/// assert_eq!(dst[0].to_bits(), (-0.0_f64).to_bits());
/// assert_eq!(dst[1].to_bits(), 0.0_f64.to_bits());
/// assert!((dst[2] - 0.842700792949715).abs() < 1e-14);
/// assert_eq!(dst[3], 1.0);
/// assert_eq!(dst[4], -1.0);
/// # Ok::<(), linearspan_vml::VmlError>(())
/// ```
#[inline]
pub fn erf_f64_into(src: &[f64], dst: &mut [f64]) -> Result<()> {
    check_len(src.len(), dst.len())?;
    dispatch_f64_into(src, dst, ErfF64Op);
    Ok(())
}

/// Compute `erf(x)` in place for each `f64` element of `buf` (`< 1.0 ULP`).
///
/// # Examples
///
/// ```
/// use linearspan_vml::erf_f64_in_place;
///
/// let mut buf = [-0.0_f64, f64::INFINITY];
/// erf_f64_in_place(&mut buf);
/// assert_eq!(buf[0].to_bits(), (-0.0_f64).to_bits());
/// assert_eq!(buf[1], 1.0);
/// ```
#[inline]
pub fn erf_f64_in_place(buf: &mut [f64]) {
    dispatch_f64_in_place(buf, ErfF64Op);
}

/// Compute `erf(x)` for each `f32` element of `src` and write results into `dst` (`< 1.0 ULP`).
///
/// Preserves IEEE-754-2019 / C99 Annex F special values: `erf(±0.0) == ±0.0`,
/// `erf(±Inf) == ±1.0`, subnormal inputs round `(2 / sqrt(pi)) * x` (`< 0.75 ULP`), and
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
/// use linearspan_vml::erf_f32_into;
///
/// let src = [-0.0_f32, 0.0, 1.0, f32::INFINITY, f32::NEG_INFINITY];
/// let mut dst = [0.0_f32; 5];
/// erf_f32_into(&src, &mut dst)?;
/// assert_eq!(dst[0].to_bits(), (-0.0_f32).to_bits());
/// assert_eq!(dst[1].to_bits(), 0.0_f32.to_bits());
/// assert!((dst[2] - 0.8427008).abs() < 1e-6);
/// assert_eq!(dst[3], 1.0);
/// assert_eq!(dst[4], -1.0);
/// # Ok::<(), linearspan_vml::VmlError>(())
/// ```
#[inline]
pub fn erf_f32_into(src: &[f32], dst: &mut [f32]) -> Result<()> {
    check_len(src.len(), dst.len())?;
    dispatch_f32_into(src, dst, ErfF32Op);
    Ok(())
}

/// Compute `erf(x)` in place for each `f32` element of `buf` (`< 1.0 ULP`).
///
/// # Examples
///
/// ```
/// use linearspan_vml::erf_f32_in_place;
///
/// let mut buf = [-0.0_f32, f32::NEG_INFINITY];
/// erf_f32_in_place(&mut buf);
/// assert_eq!(buf[0].to_bits(), (-0.0_f32).to_bits());
/// assert_eq!(buf[1], -1.0);
/// ```
#[inline]
pub fn erf_f32_in_place(buf: &mut [f32]) {
    dispatch_f32_in_place(buf, ErfF32Op);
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
            f64::from_bits(10),
            -f64::from_bits(10),
            f64::from_bits(0x000f_ffff_ffff_ffff),
            -f64::from_bits(0x000f_ffff_ffff_ffff),
            f64::MIN_POSITIVE,
            -f64::MIN_POSITIVE,
            1e-12,
            -1e-12,
            f64::from_bits(ERF_SMALL_MAX_F64.to_bits() - 1),
            ERF_SMALL_MAX_F64,
            f64::from_bits(ERF_SMALL_MAX_F64.to_bits() + 1),
            -ERF_SMALL_MAX_F64,
            0.5,
            -0.5,
            1.0,
            -1.0,
            f64::from_bits(ERF_TAIL_SPLIT_F64.to_bits() - 1),
            ERF_TAIL_SPLIT_F64,
            f64::from_bits(ERF_TAIL_SPLIT_F64.to_bits() + 1),
            -ERF_TAIL_SPLIT_F64,
            3.0,
            -3.0,
            f64::from_bits(ERF_F64_SAT_GT.to_bits() - 1),
            ERF_F64_SAT_GT,
            f64::from_bits(ERF_F64_SAT_GT.to_bits() + 1),
            -ERF_F64_SAT_GT,
            -f64::from_bits(ERF_F64_SAT_GT.to_bits() + 1),
            20.0,
            -20.0,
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
            f32::from_bits(10),
            -f32::from_bits(10),
            f32::from_bits(0x007f_ffff),
            -f32::from_bits(0x007f_ffff),
            f32::MIN_POSITIVE,
            -f32::MIN_POSITIVE,
            1e-6,
            -1e-6,
            f32::from_bits(ERF_SMALL_MAX_F32.to_bits() - 1),
            ERF_SMALL_MAX_F32,
            f32::from_bits(ERF_SMALL_MAX_F32.to_bits() + 1),
            -ERF_SMALL_MAX_F32,
            0.5,
            -0.5,
            1.0,
            -1.0,
            f32::from_bits(ERFC_TAIL_SPLIT_F32.to_bits() - 1),
            ERFC_TAIL_SPLIT_F32,
            f32::from_bits(ERFC_TAIL_SPLIT_F32.to_bits() + 1),
            -ERFC_TAIL_SPLIT_F32,
            3.0,
            -3.0,
            f32::from_bits(ERF_F32_SAT_GT.to_bits() - 1),
            ERF_F32_SAT_GT,
            f32::from_bits(ERF_F32_SAT_GT.to_bits() + 1),
            -ERF_F32_SAT_GT,
            -f32::from_bits(ERF_F32_SAT_GT.to_bits() + 1),
            10.0,
            -10.0,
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
        assert_eq!(erf_f64_into(&[], &mut empty64), Ok(()));
        erf_f64_in_place(&mut empty64);

        let mut empty32: [f32; 0] = [];
        assert_eq!(erf_f32_into(&[], &mut empty32), Ok(()));
        erf_f32_in_place(&mut empty32);

        let mut dst64 = [9.0_f64, -1.0];
        let orig64 = dst64;
        assert_eq!(
            erf_f64_into(&[1.0, 2.0, 3.0], &mut dst64),
            Err(VmlError::LengthMismatch {
                src_len: 3,
                dst_len: 2,
            })
        );
        assert_eq!(dst64, orig64);

        let mut dst32 = [9.0_f32, -1.0, 4.0];
        let orig32 = dst32;
        assert_eq!(
            erf_f32_into(&[1.0, 2.0], &mut dst32),
            Err(VmlError::LengthMismatch {
                src_len: 2,
                dst_len: 3,
            })
        );
        assert_eq!(dst32, orig32);
    }

    #[test]
    fn special_values_subnormals_knots_and_saturation() {
        let sub64 = f64::from_bits(100);
        let s64 = [
            0.0_f64,
            -0.0,
            f64::from_bits(1),
            -f64::from_bits(1),
            sub64,
            -sub64,
            0.5,
            1.0,
            2.0,
            ERF_F64_SAT_GT,
            f64::from_bits(ERF_F64_SAT_GT.to_bits() + 1),
            -ERF_F64_SAT_GT,
            -f64::from_bits(ERF_F64_SAT_GT.to_bits() + 1),
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::from_bits(QNAN_F64_BITS),
            f64::from_bits(SNAN_F64_BITS),
        ];
        let mut d64 = [0.0_f64; 17];
        erf_f64_into(&s64, &mut d64).unwrap();

        assert_eq!(d64[0].to_bits(), 0.0_f64.to_bits());
        assert_eq!(d64[1].to_bits(), (-0.0_f64).to_bits());
        // Subnormal erf(x) rounds (2 / sqrt(pi)) * x, not x.
        assert_eq!(d64[2].to_bits(), (f64::from_bits(1) * C0_HI_F64).to_bits());
        assert_eq!(d64[3].to_bits(), (-d64[2]).to_bits());
        assert_eq!(d64[4].to_bits(), (sub64 * C0_HI_F64).to_bits());
        assert_eq!(d64[5].to_bits(), (-d64[4]).to_bits());
        assert!((d64[6] - 0.5204998778130465).abs() < 1e-15);
        assert!((d64[7] - 0.8427007929497149).abs() < 1e-15);
        assert!((d64[8] - 0.9953222650189527).abs() < 1e-15);
        assert!(d64[9] < 1.0 && d64[9] > 1.0 - 4.0 * f64::EPSILON);
        assert_eq!(d64[10].to_bits(), 1.0_f64.to_bits());
        assert!(d64[11] > -1.0 && d64[11] < -1.0 + 4.0 * f64::EPSILON);
        assert_eq!(d64[12].to_bits(), (-1.0_f64).to_bits());
        assert_eq!(d64[13].to_bits(), 1.0_f64.to_bits());
        assert_eq!(d64[14].to_bits(), (-1.0_f64).to_bits());
        assert!(d64[15].is_nan());
        assert!(d64[16].is_nan());
        #[cfg(not(miri))]
        assert_ne!(d64[16].to_bits() & (1_u64 << 51), 0, "sNaN must be quieted");

        let sub32 = f32::from_bits(100);
        let s32 = [
            0.0_f32,
            -0.0,
            f32::from_bits(1),
            -f32::from_bits(1),
            sub32,
            -sub32,
            0.5,
            1.0,
            2.0,
            ERF_F32_SAT_GT,
            f32::from_bits(ERF_F32_SAT_GT.to_bits() + 1),
            -ERF_F32_SAT_GT,
            -f32::from_bits(ERF_F32_SAT_GT.to_bits() + 1),
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::from_bits(QNAN_F32_BITS),
            f32::from_bits(SNAN_F32_BITS),
        ];
        let mut d32 = [0.0_f32; 17];
        erf_f32_into(&s32, &mut d32).unwrap();

        assert_eq!(d32[0].to_bits(), 0.0_f32.to_bits());
        assert_eq!(d32[1].to_bits(), (-0.0_f32).to_bits());
        assert_eq!(d32[2].to_bits(), (f32::from_bits(1) * C0_HI_F32).to_bits());
        assert_eq!(d32[3].to_bits(), (-d32[2]).to_bits());
        assert_eq!(d32[4].to_bits(), (sub32 * C0_HI_F32).to_bits());
        assert_eq!(d32[5].to_bits(), (-d32[4]).to_bits());
        assert!((d32[6] - 0.5204999).abs() < 1e-6);
        assert!((d32[7] - 0.8427008).abs() < 1e-6);
        assert!((d32[8] - 0.9953223).abs() < 1e-6);
        assert!(d32[9] < 1.0 && d32[9] > 1.0 - 4.0 * f32::EPSILON);
        assert_eq!(d32[10].to_bits(), 1.0_f32.to_bits());
        assert!(d32[11] > -1.0 && d32[11] < -1.0 + 4.0 * f32::EPSILON);
        assert_eq!(d32[12].to_bits(), (-1.0_f32).to_bits());
        assert_eq!(d32[13].to_bits(), 1.0_f32.to_bits());
        assert_eq!(d32[14].to_bits(), (-1.0_f32).to_bits());
        assert!(d32[15].is_nan());
        assert!(d32[16].is_nan());
        #[cfg(not(miri))]
        assert_ne!(d32[16].to_bits() & (1_u32 << 22), 0, "sNaN must be quieted");
    }

    #[test]
    fn odd_symmetry_bitwise() {
        let pos64: Vec<f64> = test_inputs_f64()
            .into_iter()
            .filter(|x| !x.is_nan())
            .collect();
        let neg64: Vec<f64> = pos64.iter().map(|&x| -x).collect();
        let mut yp64 = vec![0.0_f64; pos64.len()];
        let mut yn64 = vec![0.0_f64; neg64.len()];
        erf_f64_into(&pos64, &mut yp64).unwrap();
        erf_f64_into(&neg64, &mut yn64).unwrap();
        for i in 0..pos64.len() {
            assert_eq!(
                yn64[i].to_bits(),
                (-yp64[i]).to_bits(),
                "erf_f64(-x) != -erf_f64(x) at x = {:?}",
                pos64[i]
            );
        }

        let pos32: Vec<f32> = test_inputs_f32()
            .into_iter()
            .filter(|x| !x.is_nan())
            .collect();
        let neg32: Vec<f32> = pos32.iter().map(|&x| -x).collect();
        let mut yp32 = vec![0.0_f32; pos32.len()];
        let mut yn32 = vec![0.0_f32; neg32.len()];
        erf_f32_into(&pos32, &mut yp32).unwrap();
        erf_f32_into(&neg32, &mut yn32).unwrap();
        for i in 0..pos32.len() {
            assert_eq!(
                yn32[i].to_bits(),
                (-yp32[i]).to_bits(),
                "erf_f32(-x) != -erf_f32(x) at x = {:?}",
                pos32[i]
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
                scalar::map_f64_into(s64, &mut ref64, ErfF64Op);
                erf_f64_into(s64, &mut got64).unwrap();
                erf_f64_in_place(&mut ip64);
                for i in 0..n {
                    assert_f64_bits_or_nan(got64[i], ref64[i], "erf_f64_into");
                    assert_f64_bits_or_nan(ip64[i], ref64[i], "erf_f64_in_place");
                }

                let s32 = &full32[off..off + n];
                let mut ref32 = vec![0.0_f32; n];
                let mut got32 = vec![0.0_f32; n];
                let mut ip32 = s32.to_vec();
                scalar::map_f32_into(s32, &mut ref32, ErfF32Op);
                erf_f32_into(s32, &mut got32).unwrap();
                erf_f32_in_place(&mut ip32);
                for i in 0..n {
                    assert_f32_bits_or_nan(got32[i], ref32[i], "erf_f32_into");
                    assert_f32_bits_or_nan(ip32[i], ref32[i], "erf_f32_in_place");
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

        scalar::map_f64_into(&s64, &mut r64, ErfF64Op);
        scalar::map_f32_into(&s32, &mut r32, ErfF32Op);

        if crate::simd::x86_avx2::has_avx2_fma() {
            crate::simd::x86_avx2::map_f64_into(&s64, &mut g64, ErfF64Op);
            ip64.copy_from_slice(&s64);
            crate::simd::x86_avx2::map_f64_in_place(&mut ip64, ErfF64Op);
            crate::simd::x86_avx2::map_f32_into(&s32, &mut g32, ErfF32Op);
            ip32.copy_from_slice(&s32);
            crate::simd::x86_avx2::map_f32_in_place(&mut ip32, ErfF32Op);
            for i in 0..n {
                assert_f64_bits_or_nan(g64[i], r64[i], "avx2 erf_f64 into");
                assert_f64_bits_or_nan(ip64[i], r64[i], "avx2 erf_f64 in_place");
                assert_f32_bits_or_nan(g32[i], r32[i], "avx2 erf_f32 into");
                assert_f32_bits_or_nan(ip32[i], r32[i], "avx2 erf_f32 in_place");
            }
        }

        if crate::simd::x86_avx512::has_avx512() {
            crate::simd::x86_avx512::map_f64_into(&s64, &mut g64, ErfF64Op);
            ip64.copy_from_slice(&s64);
            crate::simd::x86_avx512::map_f64_in_place(&mut ip64, ErfF64Op);
            crate::simd::x86_avx512::map_f32_into(&s32, &mut g32, ErfF32Op);
            ip32.copy_from_slice(&s32);
            crate::simd::x86_avx512::map_f32_in_place(&mut ip32, ErfF32Op);
            for i in 0..n {
                assert_f64_bits_or_nan(g64[i], r64[i], "avx512 erf_f64 into");
                assert_f64_bits_or_nan(ip64[i], r64[i], "avx512 erf_f64 in_place");
                assert_f32_bits_or_nan(g32[i], r32[i], "avx512 erf_f32 into");
                assert_f32_bits_or_nan(ip32[i], r32[i], "avx512 erf_f32 in_place");
            }
        }
    }
}
