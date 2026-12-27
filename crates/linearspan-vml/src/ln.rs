//! Vectorized `ln` and `log1p` kernels (`f64` & `f32`) certified `< 1.0 ULP`.
//!
//! Uses a zero-table unsigned-shift exponent/mantissa reduction onto
//! $m \in [\frac{\sqrt{2}}{2}, \sqrt{2})$, an FMA-compensated `artanh` argument
//! $2u + \delta u_2 = \frac{2(m-1)}{m+1}$ accurate to $105$ (`f64`) / $47$ (`f32`) bits,
//! an odd Estrin minimax polynomial in $s = u^2$, and exact two-regime Dekker compensation
//! with a giant-$|x|$ guard for `log1p`.

use crate::error::{Result, check_len};
use crate::simd::{
    SimdFloat, UnaryF32Op, UnaryF64Op, dispatch_f32_in_place, dispatch_f32_into,
    dispatch_f64_in_place, dispatch_f64_into,
};

// --- Certified binary64 constants ---

const LN2_HI_F64: f64 = f64::from_bits(0x3fe6_2e42_fefa_2000);
const LN2_LO_F64: f64 = f64::from_bits(0x3d69_ef35_793c_7673);
const MIN_POSITIVE_F64: f64 = f64::from_bits(0x0010_0000_0000_0000);
const TWO_POW_54_F64: f64 = f64::from_bits(0x4350_0000_0000_0000);
const TWO_POW_53_F64: f64 = f64::from_bits(0x4340_0000_0000_0000);
const BIAS_F64: u64 = 1023;
const BIAS_SUB_F64: u64 = 1077;
const SQRT2_HALF_U64: u64 = 0x3fe6_a09e_667f_3bcd;
const ADJ_U64: u64 = 0x0009_5f61_9980_c433;
const MANT_MASK_U64: u64 = 0x000f_ffff_ffff_ffff;

const L1_F64: f64 = f64::from_bits(0x3fd5_5555_5555_5555);
const L2_F64: f64 = f64::from_bits(0x3fc9_9999_9999_998e);
const L3_F64: f64 = f64::from_bits(0x3fc2_4924_9249_399d);
const L4_F64: f64 = f64::from_bits(0x3fbc_71c7_1c4c_1413);
const L5_F64: f64 = f64::from_bits(0x3fb7_45d1_8773_74b2);
const L6_F64: f64 = f64::from_bits(0x3fb3_b135_3fd3_fe57);
const L7_F64: f64 = f64::from_bits(0x3fb1_1228_ea52_2b19);
const L8_F64: f64 = f64::from_bits(0x3fad_df30_2569_b3b4);
const L9_F64: f64 = f64::from_bits(0x3fae_ce79_740f_b997);

// --- Certified binary32 constants ---

const LN2_HI_F32: f32 = f32::from_bits(0x3f31_7200);
const LN2_LO_F32: f32 = f32::from_bits(0x35bf_be8e);
const MIN_POSITIVE_F32: f32 = f32::from_bits(0x0080_0000);
const TWO_POW_24_F32: f32 = f32::from_bits(0x4b80_0000);
const BIAS_F32: u32 = 127;
const BIAS_SUB_F32: u32 = 151;
const SQRT2_HALF_U32: u32 = 0x3f35_04f3;
const ADJ_U32: u32 = 0x004a_fb0d;
const MANT_MASK_U32: u32 = 0x007f_ffff;

const L32_1: f32 = f32::from_bits(0x3eaa_aaaa);
const L32_2: f32 = f32::from_bits(0x3e4c_cd3d);
const L32_3: f32 = f32::from_bits(0x3e12_1c79);
const L32_4: f32 = f32::from_bits(0x3df1_796a);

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
}

impl UnaryF32Op for LnF32Op {
    #[inline(always)]
    fn eval<V: SimdFloat<Scalar = f32, ScalarBits = u32>>(self, x: V) -> V {
        ln_f32_vec(x)
    }
}

impl UnaryF64Op for Log1pF64Op {
    #[inline(always)]
    fn eval<V: SimdFloat<Scalar = f64, ScalarBits = u64>>(self, x: V) -> V {
        log1p_f64_vec(x)
    }
}

impl UnaryF32Op for Log1pF32Op {
    #[inline(always)]
    fn eval<V: SimdFloat<Scalar = f32, ScalarBits = u32>>(self, x: V) -> V {
        log1p_f32_vec(x)
    }
}

#[inline(always)]
fn ln_poly_f64<V: SimdFloat<Scalar = f64, ScalarBits = u64>>(s: V) -> V {
    let s2 = s.mul(s);
    let s4 = s2.mul(s2);
    let s8 = s4.mul(s4);
    let p12 = s.fmadd(V::splat(L2_F64), V::splat(L1_F64));
    let p34 = s.fmadd(V::splat(L4_F64), V::splat(L3_F64));
    let p56 = s.fmadd(V::splat(L6_F64), V::splat(L5_F64));
    let p78 = s.fmadd(V::splat(L8_F64), V::splat(L7_F64));
    let p14 = s2.fmadd(p34, p12);
    let p58 = s2.fmadd(p78, p56);
    s8.fmadd(V::splat(L9_F64), s4.fmadd(p58, p14))
}

#[inline(always)]
fn ln_poly_f32<V: SimdFloat<Scalar = f32, ScalarBits = u32>>(s: V) -> V {
    let s2 = s.mul(s);
    let p12 = s.fmadd(V::splat(L32_2), V::splat(L32_1));
    let p34 = s.fmadd(V::splat(L32_4), V::splat(L32_3));
    s2.fmadd(p34, p12)
}

#[inline(always)]
fn ln_f64_vec<V: SimdFloat<Scalar = f64, ScalarBits = u64>>(x: V) -> V {
    let zero = V::splat(0.0);
    let one = V::splat(1.0);
    let two = V::splat(2.0);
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

    let ux_adj = V::bits_add(wn.to_bits(), V::splat_bits(ADJ_U64));
    let k_bits = V::bits_sub(V::bits_shr_u_mant(ux_adj), bias);
    let m = V::from_bits(V::bits_add(
        V::bits_and(ux_adj, V::splat_bits(MANT_MASK_U64)),
        V::splat_bits(SQRT2_HALF_U64),
    ));
    let kf = V::from_small_int(k_bits);

    // 105-bit FMA-compensated `artanh` argument `2u + du2 = 2f / (2 + f)`.
    let f = m.sub(one);
    let d = two.add(f);
    let e_d = f.sub(d.sub(two));
    let u = f.div(d);
    let rho = u.fnmadd(d, f).sub(u.mul(e_d));
    let du2 = one.sub(u).mul(rho);

    let s = u.mul(u);
    let p = ln_poly_f64(s);

    let u2 = two.mul(u);
    let k_hi = kf.mul(V::splat(LN2_HI_F64));
    let hi = k_hi.add(u2);
    let lo = u2.sub(hi.sub(k_hi));
    let y = hi.add(lo.add(u2.mul(s).fmadd(p, du2.add(kf.mul(V::splat(LN2_LO_F64))))));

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
fn ln_f32_vec<V: SimdFloat<Scalar = f32, ScalarBits = u32>>(x: V) -> V {
    let zero = V::splat(0.0);
    let one = V::splat(1.0);
    let two = V::splat(2.0);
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

    let ux_adj = V::bits_add(wn.to_bits(), V::splat_bits(ADJ_U32));
    let k_bits = V::bits_sub(V::bits_shr_u_mant(ux_adj), bias);
    let m = V::from_bits(V::bits_add(
        V::bits_and(ux_adj, V::splat_bits(MANT_MASK_U32)),
        V::splat_bits(SQRT2_HALF_U32),
    ));
    let kf = V::from_small_int(k_bits);

    let f = m.sub(one);
    let d = two.add(f);
    let e_d = f.sub(d.sub(two));
    let u = f.div(d);
    let rho = u.fnmadd(d, f).sub(u.mul(e_d));
    let du2 = one.sub(u).mul(rho);

    let s = u.mul(u);
    let p = ln_poly_f32(s);

    let u2 = two.mul(u);
    let k_hi = kf.mul(V::splat(LN2_HI_F32));
    let hi = k_hi.add(u2);
    let lo = u2.sub(hi.sub(k_hi));
    let y = hi.add(lo.add(u2.mul(s).fmadd(p, du2.add(kf.mul(V::splat(LN2_LO_F32))))));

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
fn log1p_f64_vec<V: SimdFloat<Scalar = f64, ScalarBits = u64>>(x: V) -> V {
    let zero = V::splat(0.0);
    let one = V::splat(1.0);
    let neg_one = V::splat(-1.0);
    let two = V::splat(2.0);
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

    let ux_adj = V::bits_add(w.to_bits(), V::splat_bits(ADJ_U64));
    let k_bits = V::bits_sub(V::bits_shr_u_mant(ux_adj), V::splat_bits(BIAS_F64));
    let m = V::from_bits(V::bits_add(
        V::bits_and(ux_adj, V::splat_bits(MANT_MASK_U64)),
        V::splat_bits(SQRT2_HALF_U64),
    ));
    let kf = V::from_small_int(k_bits);

    // Second-order Taylor correction `ln(1 + c / (2^k m)) ~ cm - 0.5 * cm^2`.
    let neg_k = V::select_bits(
        need_c,
        V::bits_sub(V::splat_bits(0), k_bits),
        V::splat_bits(0),
    );
    let inv_2k = V::from_bits(V::bits_shl_mant(V::bits_add(
        V::splat_bits(BIAS_F64),
        neg_k,
    )));
    let cm = c.mul(inv_2k).div(m);
    let cm_corr = V::splat(-0.5).mul(cm).fmadd(cm, cm);

    let f = m.sub(one);
    let d = two.add(f);
    let e_d = f.sub(d.sub(two));
    let u = f.div(d);
    let rho = u.fnmadd(d, f).sub(u.mul(e_d));
    let du2 = one.sub(u).mul(rho);

    let s = u.mul(u);
    let p = ln_poly_f64(s);

    let u2 = two.mul(u);
    let k_hi = kf.mul(V::splat(LN2_HI_F64));
    let hi = k_hi.add(u2);
    let lo = u2.sub(hi.sub(k_hi));
    let corr = du2.add(cm_corr).add(kf.mul(V::splat(LN2_LO_F64)));
    let y = hi.add(lo.add(u2.mul(s).fmadd(p, corr)));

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
fn log1p_f32_vec<V: SimdFloat<Scalar = f32, ScalarBits = u32>>(x: V) -> V {
    let zero = V::splat(0.0);
    let one = V::splat(1.0);
    let neg_one = V::splat(-1.0);
    let two = V::splat(2.0);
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

    let ux_adj = V::bits_add(w.to_bits(), V::splat_bits(ADJ_U32));
    let k_bits = V::bits_sub(V::bits_shr_u_mant(ux_adj), V::splat_bits(BIAS_F32));
    let m = V::from_bits(V::bits_add(
        V::bits_and(ux_adj, V::splat_bits(MANT_MASK_U32)),
        V::splat_bits(SQRT2_HALF_U32),
    ));
    let kf = V::from_small_int(k_bits);

    let neg_k = V::select_bits(
        need_c,
        V::bits_sub(V::splat_bits(0), k_bits),
        V::splat_bits(0),
    );
    let inv_2k = V::from_bits(V::bits_shl_mant(V::bits_add(
        V::splat_bits(BIAS_F32),
        neg_k,
    )));
    let cm = c.mul(inv_2k).div(m);
    let cm_corr = V::splat(-0.5).mul(cm).fmadd(cm, cm);

    let f = m.sub(one);
    let d = two.add(f);
    let e_d = f.sub(d.sub(two));
    let u = f.div(d);
    let rho = u.fnmadd(d, f).sub(u.mul(e_d));
    let du2 = one.sub(u).mul(rho);

    let s = u.mul(u);
    let p = ln_poly_f32(s);

    let u2 = two.mul(u);
    let k_hi = kf.mul(V::splat(LN2_HI_F32));
    let hi = k_hi.add(u2);
    let lo = u2.sub(hi.sub(k_hi));
    let corr = du2.add(cm_corr).add(kf.mul(V::splat(LN2_LO_F32)));
    let y = hi.add(lo.add(u2.mul(s).fmadd(p, corr)));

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
