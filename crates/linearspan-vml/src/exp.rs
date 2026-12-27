//! Vectorized `exp` and `expm1` kernels (`f64` & `f32`) certified `< 1.0 ULP`.
//!
//! Written once generically over the private [`SimdFloat`] trait using exact Cody–Waite
//! range reduction, Estrin minimax polynomials, `FastTwoSum` error compensation, and
//! unsigned-shift two-factor $2^k$ split scaling (handling gradual-underflow subnormals and
//! near-overflow exponents branchlessly across all ISAs with `0`-ULP bitwise parity).

use crate::error::{Result, check_len};
use crate::simd::{
    SimdFloat, UnaryF32Op, UnaryF64Op, dispatch_f32_in_place, dispatch_f32_into,
    dispatch_f64_in_place, dispatch_f64_into,
};

// --- Certified binary64 constants (`from_bits` avoids lossy float literals) ---

const EXP_F64_MAX: f64 = f64::from_bits(0x4086_2e42_fefa_39ef);
const EXP_F64_MIN: f64 = f64::from_bits(0xc087_4910_d52d_3051);
const EXPM1_F64_SAT: f64 = f64::from_bits(0xc042_b708_8723_20e1);
const INV_LN2_F64: f64 = f64::from_bits(0x3ff7_1547_652b_82fe);
const LN2_HI_F64: f64 = f64::from_bits(0x3fe6_2e42_fefa_2000);
const LN2_LO_F64: f64 = f64::from_bits(0x3d69_ef35_793c_7673);
const RNE_SHIFT_F64_BITS: u64 = 0x4338_0000_0000_0000;
const RNE_SHIFT_F64: f64 = f64::from_bits(RNE_SHIFT_F64_BITS);
const BIAS_F64: u64 = 1023;

const EC2_F64: f64 = f64::from_bits(0x3fe0_0000_0000_000a);
const EC3_F64: f64 = f64::from_bits(0x3fc5_5555_5555_54fa);
const EC4_F64: f64 = f64::from_bits(0x3fa5_5555_5555_088c);
const EC5_F64: f64 = f64::from_bits(0x3f81_1111_1112_7b9b);
const EC6_F64: f64 = f64::from_bits(0x3f56_c16c_1842_66be);
const EC7_F64: f64 = f64::from_bits(0x3f2a_01a0_12a6_9d02);
const EC8_F64: f64 = f64::from_bits(0x3efa_0199_a16e_5228);
const EC9_F64: f64 = f64::from_bits(0x3ec7_1df2_53a0_4c44);
const EC10_F64: f64 = f64::from_bits(0x3e92_8ad6_89fa_d7fa);
const EC11_F64: f64 = f64::from_bits(0x3e5a_d7f7_b175_464d);

const M3_F64: f64 = f64::from_bits(0x3fc5_5555_5555_5556);
const M4_F64: f64 = f64::from_bits(0x3fa5_5555_5555_5556);
const M5_F64: f64 = f64::from_bits(0x3f81_1111_1111_0d4e);
const M6_F64: f64 = f64::from_bits(0x3f56_c16c_16c1_5d10);
const M7_F64: f64 = f64::from_bits(0x3f2a_01a0_1a25_b2a9);
const M8_F64: f64 = f64::from_bits(0x3efa_01a0_1a91_b15b);
const M9_F64: f64 = f64::from_bits(0x3ec7_1de3_0e8a_3d51);
const M10_F64: f64 = f64::from_bits(0x3e92_7e4d_5cdc_355e);
const M11_F64: f64 = f64::from_bits(0x3e5a_e880_e42c_78f7);
const M12_F64: f64 = f64::from_bits(0x3e21_f7c8_b5b0_ab47);
const M13_F64: f64 = f64::from_bits(0x3de2_f0c2_9f1a_b676);

// --- Certified binary32 constants ---

const EXP_F32_MAX: f32 = f32::from_bits(0x42b1_7217);
const EXP_F32_MIN: f32 = f32::from_bits(0xc2cf_f1b4);
const EXPM1_F32_SAT: f32 = f32::from_bits(0xc18a_a122);
const INV_LN2_F32: f32 = f32::from_bits(0x3fb8_aa3b);
const LN2_HI_F32: f32 = f32::from_bits(0x3f31_7200);
const LN2_LO_F32: f32 = f32::from_bits(0x35bf_be8e);
const RNE_SHIFT_F32_BITS: u32 = 0x4b40_0000;
const RNE_SHIFT_F32: f32 = f32::from_bits(RNE_SHIFT_F32_BITS);
const BIAS_F32: u32 = 127;

const C32_2: f32 = f32::from_bits(0x3f00_0000);
const C32_3: f32 = f32::from_bits(0x3e2a_aa9e);
const C32_4: f32 = f32::from_bits(0x3d2a_aa79);
const C32_5: f32 = f32::from_bits(0x3c08_9b55);
const C32_6: f32 = f32::from_bits(0x3ab6_a041);
const C32_7: f32 = f32::from_bits(0x3936_1876);

const M32_3: f32 = f32::from_bits(0x3e2a_aaab);
const M32_4: f32 = f32::from_bits(0x3d2a_aaab);
const M32_5: f32 = f32::from_bits(0x3c08_885c);
const M32_6: f32 = f32::from_bits(0x3ab6_0b02);
const M32_7: f32 = f32::from_bits(0x3950_b269);
const M32_8: f32 = f32::from_bits(0x37d0_f57a);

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
}

impl UnaryF32Op for ExpF32Op {
    #[inline(always)]
    fn eval<V: SimdFloat<Scalar = f32, ScalarBits = u32>>(self, x: V) -> V {
        exp_f32_vec(x)
    }
}

impl UnaryF64Op for Expm1F64Op {
    #[inline(always)]
    fn eval<V: SimdFloat<Scalar = f64, ScalarBits = u64>>(self, x: V) -> V {
        expm1_f64_vec(x)
    }
}

impl UnaryF32Op for Expm1F32Op {
    #[inline(always)]
    fn eval<V: SimdFloat<Scalar = f32, ScalarBits = u32>>(self, x: V) -> V {
        expm1_f32_vec(x)
    }
}

#[inline(always)]
fn exp_f64_vec<V: SimdFloat<Scalar = f64, ScalarBits = u64>>(x: V) -> V {
    let zero = V::splat(0.0);
    let one = V::splat(1.0);
    let nan = x.is_nan();
    let over = x.cmp_gt(V::splat(EXP_F64_MAX));
    let under = x.cmp_lt(V::splat(EXP_F64_MIN));
    let special = V::mask_or(nan, V::mask_or(over, under));
    let xc = V::select(special, zero, x);

    let rne = V::splat(RNE_SHIFT_F64);
    let z = xc.fmadd(V::splat(INV_LN2_F64), rne);
    let k = V::bits_sub(z.to_bits(), V::splat_bits(RNE_SHIFT_F64_BITS));
    let kf = z.sub(rne);

    let r_hi = kf.fnmadd(V::splat(LN2_HI_F64), xc);
    let r_lo = kf.neg().mul(V::splat(LN2_LO_F64));
    let r = r_hi.add(r_lo);

    let s = one.add(r_hi);
    let e = r_hi.sub(s.sub(one));

    let r2 = r.mul(r);
    let r4 = r2.mul(r2);
    let r8 = r4.mul(r4);
    let p23 = r.fmadd(V::splat(EC3_F64), V::splat(EC2_F64));
    let p45 = r.fmadd(V::splat(EC5_F64), V::splat(EC4_F64));
    let p67 = r.fmadd(V::splat(EC7_F64), V::splat(EC6_F64));
    let p89 = r.fmadd(V::splat(EC9_F64), V::splat(EC8_F64));
    let p1011 = r.fmadd(V::splat(EC11_F64), V::splat(EC10_F64));
    let p25 = r2.fmadd(p45, p23);
    let p69 = r2.fmadd(p89, p67);
    let p = r8.fmadd(p1011, r4.fmadd(p69, p25));

    let y = s.add(r2.fmadd(p, e.add(r_lo)));

    // Two-factor split scaling `2^k = 2^(b1 - BIAS) * 2^(b2 - BIAS)` with unsigned shift.
    let sum_b = V::bits_add(k, V::splat_bits(2 * BIAS_F64));
    let b1 = V::bits_shr_u1(sum_b);
    let b2 = V::bits_sub(sum_b, b1);
    let scale1 = V::from_bits(V::bits_shl_mant(b1));
    let scale2 = V::from_bits(V::bits_shl_mant(b2));
    let scaled = y.mul(scale1).mul(scale2);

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
fn exp_f32_vec<V: SimdFloat<Scalar = f32, ScalarBits = u32>>(x: V) -> V {
    let zero = V::splat(0.0);
    let one = V::splat(1.0);
    let nan = x.is_nan();
    let over = x.cmp_gt(V::splat(EXP_F32_MAX));
    let under = x.cmp_lt(V::splat(EXP_F32_MIN));
    let special = V::mask_or(nan, V::mask_or(over, under));
    let xc = V::select(special, zero, x);

    let rne = V::splat(RNE_SHIFT_F32);
    let z = xc.fmadd(V::splat(INV_LN2_F32), rne);
    let k = V::bits_sub(z.to_bits(), V::splat_bits(RNE_SHIFT_F32_BITS));
    let kf = z.sub(rne);

    let r_hi = kf.fnmadd(V::splat(LN2_HI_F32), xc);
    let r_lo = kf.neg().mul(V::splat(LN2_LO_F32));
    let r = r_hi.add(r_lo);

    let s = one.add(r_hi);
    let e = r_hi.sub(s.sub(one));

    let r2 = r.mul(r);
    let r4 = r2.mul(r2);
    let p23 = r.fmadd(V::splat(C32_3), V::splat(C32_2));
    let p45 = r.fmadd(V::splat(C32_5), V::splat(C32_4));
    let p67 = r.fmadd(V::splat(C32_7), V::splat(C32_6));
    let p = r4.fmadd(p67, r2.fmadd(p45, p23));

    let y = s.add(r2.fmadd(p, e.add(r_lo)));

    let sum_b = V::bits_add(k, V::splat_bits(2 * BIAS_F32));
    let b1 = V::bits_shr_u1(sum_b);
    let b2 = V::bits_sub(sum_b, b1);
    let scale1 = V::from_bits(V::bits_shl_mant(b1));
    let scale2 = V::from_bits(V::bits_shl_mant(b2));
    let scaled = y.mul(scale1).mul(scale2);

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
fn expm1_f64_vec<V: SimdFloat<Scalar = f64, ScalarBits = u64>>(x: V) -> V {
    let zero = V::splat(0.0);
    let one = V::splat(1.0);
    let half = V::splat(0.5);
    let zero_or_nan = V::mask_or(x.cmp_eq(zero), x.is_nan());
    let over = x.cmp_gt(V::splat(EXP_F64_MAX));
    let under = x.cmp_lt(V::splat(EXPM1_F64_SAT));
    let special = V::mask_or(zero_or_nan, V::mask_or(over, under));
    let xc = V::select(special, zero, x);

    let rne = V::splat(RNE_SHIFT_F64);
    let z = xc.fmadd(V::splat(INV_LN2_F64), rne);
    let k = V::bits_sub(z.to_bits(), V::splat_bits(RNE_SHIFT_F64_BITS));
    let kf = z.sub(rne);

    let r_hi = kf.fnmadd(V::splat(LN2_HI_F64), xc);
    let r_lo = kf.neg().mul(V::splat(LN2_LO_F64));
    let r = r_hi.add(r_lo);

    // For `k > 64`, `2^-k <= 2^-65 < 2^-12 ULP` of `1.0`; zeroing the biased exponent
    // yields `t = +0.0` cleanly without underflowing `BIAS - k` near `k = 1024`.
    let k_large = kf.cmp_gt(V::splat(64.0));
    let neg_exp = V::select_bits(
        k_large,
        V::splat_bits(0),
        V::bits_sub(V::splat_bits(BIAS_F64), k),
    );
    let t = V::from_bits(V::bits_shl_mant(neg_exp));
    let a = one.sub(t);
    let da = V::select(t.cmp_gt(one), t.neg().sub(a).add(one), one.sub(a).sub(t));

    let hr = half.mul(r_hi);
    let q_hi = hr.mul(r_hi);
    let q_lo = r_lo.fmadd(half.fmadd(r_lo, r_hi), hr.fmadd(r_hi, q_hi.neg()));

    let r2 = r.mul(r);
    let r3 = r2.mul(r);
    let r4 = r2.mul(r2);
    let r8 = r4.mul(r4);
    let p34 = r.fmadd(V::splat(M4_F64), V::splat(M3_F64));
    let p56 = r.fmadd(V::splat(M6_F64), V::splat(M5_F64));
    let p78 = r.fmadd(V::splat(M8_F64), V::splat(M7_F64));
    let p910 = r.fmadd(V::splat(M10_F64), V::splat(M9_F64));
    let p1112 = r.fmadd(V::splat(M12_F64), V::splat(M11_F64));
    let p1113 = r2.fmadd(V::splat(M13_F64), p1112);
    let p36 = r2.fmadd(p56, p34);
    let p710 = r2.fmadd(p910, p78);
    let p = r8.fmadd(p1113, r4.fmadd(p710, p36));

    // Both FastTwoSums are exact for every `k`: either `a == 0` (`k == 0`) or `|a| >= 0.5 > |r_hi|`,
    // and `|s| >= |q_hi|` holds both near `0` and for all `k != 0`.
    let s = a.add(r_hi);
    let e1 = r_hi.sub(s.sub(a));
    let u = s.add(q_hi);
    let e2 = q_hi.sub(u.sub(s));
    let corr = e1.add(e2).add(da.add(r_lo).add(q_lo));
    let y = u.add(r3.fmadd(p, corr));

    let sum_b = V::bits_add(k, V::splat_bits(2 * BIAS_F64));
    let b1 = V::bits_shr_u1(sum_b);
    let b2 = V::bits_sub(sum_b, b1);
    let scale1 = V::from_bits(V::bits_shl_mant(b1));
    let scale2 = V::from_bits(V::bits_shl_mant(b2));
    let scaled = y.mul(scale1).mul(scale2);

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
fn expm1_f32_vec<V: SimdFloat<Scalar = f32, ScalarBits = u32>>(x: V) -> V {
    let zero = V::splat(0.0);
    let one = V::splat(1.0);
    let half = V::splat(0.5);
    let zero_or_nan = V::mask_or(x.cmp_eq(zero), x.is_nan());
    let over = x.cmp_gt(V::splat(EXP_F32_MAX));
    let under = x.cmp_lt(V::splat(EXPM1_F32_SAT));
    let special = V::mask_or(zero_or_nan, V::mask_or(over, under));
    let xc = V::select(special, zero, x);

    let rne = V::splat(RNE_SHIFT_F32);
    let z = xc.fmadd(V::splat(INV_LN2_F32), rne);
    let k = V::bits_sub(z.to_bits(), V::splat_bits(RNE_SHIFT_F32_BITS));
    let kf = z.sub(rne);

    let r_hi = kf.fnmadd(V::splat(LN2_HI_F32), xc);
    let r_lo = kf.neg().mul(V::splat(LN2_LO_F32));
    let r = r_hi.add(r_lo);

    let k_large = kf.cmp_gt(V::splat(32.0));
    let neg_exp = V::select_bits(
        k_large,
        V::splat_bits(0),
        V::bits_sub(V::splat_bits(BIAS_F32), k),
    );
    let t = V::from_bits(V::bits_shl_mant(neg_exp));
    let a = one.sub(t);
    let da = V::select(t.cmp_gt(one), t.neg().sub(a).add(one), one.sub(a).sub(t));

    let hr = half.mul(r_hi);
    let q_hi = hr.mul(r_hi);
    let q_lo = r_lo.fmadd(half.fmadd(r_lo, r_hi), hr.fmadd(r_hi, q_hi.neg()));

    let r2 = r.mul(r);
    let r3 = r2.mul(r);
    let r4 = r2.mul(r2);
    let p34 = r.fmadd(V::splat(M32_4), V::splat(M32_3));
    let p56 = r.fmadd(V::splat(M32_6), V::splat(M32_5));
    let p78 = r.fmadd(V::splat(M32_8), V::splat(M32_7));
    let p = r4.fmadd(p78, r2.fmadd(p56, p34));

    let s = a.add(r_hi);
    let e1 = r_hi.sub(s.sub(a));
    let u = s.add(q_hi);
    let e2 = q_hi.sub(u.sub(s));
    let corr = e1.add(e2).add(da.add(r_lo).add(q_lo));
    let y = u.add(r3.fmadd(p, corr));

    let sum_b = V::bits_add(k, V::splat_bits(2 * BIAS_F32));
    let b1 = V::bits_shr_u1(sum_b);
    let b2 = V::bits_sub(sum_b, b1);
    let scale1 = V::from_bits(V::bits_shl_mant(b1));
    let scale2 = V::from_bits(V::bits_shl_mant(b2));
    let scaled = y.mul(scale1).mul(scale2);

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
