//! Vectorized hyperbolic tangent `tanh` kernels (`f64` & `f32`) certified `< 1.0 ULP`.
//!
//! Evaluates $\tanh(x)$ 100% branchlessly in-register across all IEEE-754 inputs (`0` cold
//! calls):
//! - Small band ($|x| < 0.25$): odd Estrin minimax polynomial $a + a^3 P(a^2)$, preserving
//!   `±0.0` and all subnormals at `0.0 ULP`.
//! - Medium band ($0.25 \le |x| \le \text{SAT}$): Tang 16-entry $2^{j/16}$ exponential
//!   $e^{2a}$ normalized via `FastTwoSum` before power-of-two scaling, followed by exact
//!   `FastTwoSum(e_hi, 1.0)`, single-division FMA residual $2 / (e^{2a} + 1)$, and
//!   `FastTwoSum(1.0, -q_hi)`.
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

// --- Certified binary64 constants (`from_bits` avoids lossy float literals) ---

const SIGN_MASK_F64: u64 = 0x8000_0000_0000_0000;
const INV_LN2_16_F64: f64 = f64::from_bits(0x4037_1547_652b_82fe);
const LN2_16_HI_F64: f64 = f64::from_bits(0x3fa6_2e42_fefa_0000);
const NEG_LN2_16_LO_F64: f64 = f64::from_bits(0xbd3c_f79a_bc9e_3b3a);
const TANH_F64_SAT_GT: f64 = f64::from_bits(0x4033_0fc1_931f_09c9);
const TANH_F64_SMALL_MAX: f64 = f64::from_bits(0x3fd0_0000_0000_0000); // 0.25

const TANH_F64: [f64; 7] = [
    f64::from_bits(0xbfd5_5555_5555_54f5),
    f64::from_bits(0x3fc1_1111_110f_dee6),
    f64::from_bits(0xbfab_a1ba_190b_839a),
    f64::from_bits(0x3f96_64f3_3439_2d8e),
    f64::from_bits(0xbf82_2685_cf78_db71),
    f64::from_bits(0x3f6d_50d7_d3ca_cd66),
    f64::from_bits(0xbf55_988c_1cf7_0097),
];

// --- Certified binary32 constants ---

const SIGN_MASK_F32: u32 = 0x8000_0000;
const INV_LN2_16_F32: f32 = f32::from_bits(0x41b8_aa3b);
const LN2_16_HI_F32: f32 = f32::from_bits(0x3d31_7000);
const NEG_LN2_16_LO_F32: f32 = f32::from_bits(0xb605_fdf4);
const TANH_F32_SAT_GT: f32 = f32::from_bits(0x4110_2cb3);
const TANH_F32_SMALL_MAX: f32 = f32::from_bits(0x3e80_0000); // 0.25

const TANH_F32: [f32; 4] = [
    f32::from_bits(0xbeaa_aaaa),
    f32::from_bits(0x3e08_882c),
    f32::from_bits(0xbd5c_c755),
    f32::from_bits(0x3ca8_8792),
];

#[derive(Clone, Copy)]
pub(crate) struct TanhF64Op;

#[derive(Clone, Copy)]
pub(crate) struct TanhF32Op;

impl UnaryF64Op for TanhF64Op {
    #[inline(always)]
    fn eval<V: SimdFloat<Scalar = f64, ScalarBits = u64>>(self, x: V) -> V {
        tanh_f64_vec(x)
    }
}

impl UnaryF32Op for TanhF32Op {
    #[inline(always)]
    fn eval<V: SimdFloat<Scalar = f32, ScalarBits = u32>>(self, x: V) -> V {
        tanh_f32_vec(x)
    }
}

#[inline(always)]
fn tanh_f64_vec<V: SimdFloat<Scalar = f64, ScalarBits = u64>>(x: V) -> V {
    let zero = V::splat(0.0);
    let half = V::splat(0.5);
    let one = V::splat(1.0);
    let two = V::splat(2.0);

    let nan = x.is_nan();
    let sign_x = V::bits_and(x.to_bits(), V::splat_bits(SIGN_MASK_F64));
    let a = x.abs();
    let sat = a.cmp_gt(V::splat(TANH_F64_SAT_GT));
    let is_small = a.cmp_lt(V::splat(TANH_F64_SMALL_MAX));
    let ac = V::select(V::mask_or(nan, sat), zero, a);

    // Small band: a + a^3 * P(a^2)
    let u = ac.mul(ac);
    let u2 = u.mul(u);
    let u4 = u2.mul(u2);
    let p01 = u.fmadd(V::splat(TANH_F64[1]), V::splat(TANH_F64[0]));
    let p23 = u.fmadd(V::splat(TANH_F64[3]), V::splat(TANH_F64[2]));
    let p45 = u.fmadd(V::splat(TANH_F64[5]), V::splat(TANH_F64[4]));
    let p_small = u4.fmadd(u2.fmadd(V::splat(TANH_F64[6]), p45), u2.fmadd(p23, p01));
    let y_small = u.mul(ac).fmadd(p_small, ac);

    // Medium band: 1 - 2 / (exp(2 * a) + 1)
    let two_a = ac.mul(two);
    let rne = V::splat(RNE_SHIFT_F64);
    let z = two_a.fmadd(V::splat(INV_LN2_16_F64), rne);
    let n_bits = V::bits_sub(z.to_bits(), V::splat_bits(RNE_SHIFT_F64_BITS));
    let nf = z.sub(rne);
    let j = V::bits_and(n_bits, V::splat_bits(15));
    let k_shl4 = V::bits_sub(n_bits, j);

    let r_hi = nf.fnmadd(V::splat(LN2_16_HI_F64), two_a);
    let r_lo = nf.mul(V::splat(NEG_LN2_16_LO_F64));
    let r = r_hi.add(r_lo);
    let (t_hi, t_lo) = V::lookup_exp_16(&EXP2_16_F64, j);
    let r2 = r.mul(r);
    let q_e = r_hi.add(r2.fmadd(exp_poly_f64(r, r2), r_lo));
    let d_mant = t_hi.fmadd(q_e, t_lo);
    // Normalize `(eh_m, el_m) = FastTwoSum(t_hi, d_mant)` before scaling by `2^k`.
    let eh_m = t_hi.add(d_mant);
    let el_m = d_mant.sub(eh_m.sub(t_hi));
    let e_hi = scale_pow2_f64(eh_m, k_shl4);
    let e_lo = scale_pow2_f64(el_m, k_shl4);

    // For a >= 0.25, e_hi >= exp(0.5) > 1.0, so FastTwoSum(e_hi, 1.0) is exact.
    let d_hi = e_hi.add(one);
    let d_lo = one.sub(d_hi.sub(e_hi)).add(e_lo);
    let q_hi = two.div(d_hi);
    let q_rem = q_hi.fnmadd(d_hi, two).sub(q_hi.mul(d_lo));
    let q_lo = half.mul(q_hi).mul(q_rem);
    let w = one.sub(q_hi);
    let w_err = one.sub(w).sub(q_hi);
    let y_med = w.add(w_err.sub(q_lo));

    let y_mag = V::select(sat, one, V::select(is_small, y_small, y_med));
    let y_signed = V::from_bits(V::bits_xor(y_mag.to_bits(), sign_x));
    V::select(nan, x.add(x), y_signed)
}

#[inline(always)]
fn tanh_f32_vec<V: SimdFloat<Scalar = f32, ScalarBits = u32>>(x: V) -> V {
    let zero = V::splat(0.0);
    let half = V::splat(0.5);
    let one = V::splat(1.0);
    let two = V::splat(2.0);

    let nan = x.is_nan();
    let sign_x = V::bits_and(x.to_bits(), V::splat_bits(SIGN_MASK_F32));
    let a = x.abs();
    let sat = a.cmp_gt(V::splat(TANH_F32_SAT_GT));
    let is_small = a.cmp_lt(V::splat(TANH_F32_SMALL_MAX));
    let ac = V::select(V::mask_or(nan, sat), zero, a);

    // Small band: a + a^3 * P(a^2)
    let u = ac.mul(ac);
    let u2 = u.mul(u);
    let p01 = u.fmadd(V::splat(TANH_F32[1]), V::splat(TANH_F32[0]));
    let p23 = u.fmadd(V::splat(TANH_F32[3]), V::splat(TANH_F32[2]));
    let p_small = u2.fmadd(p23, p01);
    let y_small = u.mul(ac).fmadd(p_small, ac);

    // Medium band: 1 - 2 / (exp(2 * a) + 1)
    let two_a = ac.mul(two);
    let rne = V::splat(RNE_SHIFT_F32);
    let z = two_a.fmadd(V::splat(INV_LN2_16_F32), rne);
    let n_bits = V::bits_sub(z.to_bits(), V::splat_bits(RNE_SHIFT_F32_BITS));
    let nf = z.sub(rne);
    let j = V::bits_and(n_bits, V::splat_bits(15));
    let k_shl4 = V::bits_sub(n_bits, j);

    let r_hi = nf.fnmadd(V::splat(LN2_16_HI_F32), two_a);
    let r_lo = nf.mul(V::splat(NEG_LN2_16_LO_F32));
    let r = r_hi.add(r_lo);
    let (t_hi, t_lo) = V::lookup_exp_16(&EXP2_16_F32, j);
    let r2 = r.mul(r);
    let q_e = r_hi.add(r2.fmadd(exp_poly_f32(r), r_lo));
    let d_mant = t_hi.fmadd(q_e, t_lo);
    let eh_m = t_hi.add(d_mant);
    let el_m = d_mant.sub(eh_m.sub(t_hi));
    let e_hi = scale_pow2_f32(eh_m, k_shl4);
    let e_lo = scale_pow2_f32(el_m, k_shl4);

    let d_hi = e_hi.add(one);
    let d_lo = one.sub(d_hi.sub(e_hi)).add(e_lo);
    let q_hi = two.div(d_hi);
    let q_rem = q_hi.fnmadd(d_hi, two).sub(q_hi.mul(d_lo));
    let q_lo = half.mul(q_hi).mul(q_rem);
    let w = one.sub(q_hi);
    let w_err = one.sub(w).sub(q_hi);
    let y_med = w.add(w_err.sub(q_lo));

    let y_mag = V::select(sat, one, V::select(is_small, y_small, y_med));
    let y_signed = V::from_bits(V::bits_xor(y_mag.to_bits(), sign_x));
    V::select(nan, x.add(x), y_signed)
}

/// Compute `tanh(x)` for each `f64` element of `src` and write results into `dst` (`< 1.0 ULP`).
///
/// Preserves IEEE-754-2019 special values: `tanh(±0.0) == ±0.0`, `tanh(±Inf) == ±1.0`,
/// subnormal inputs satisfy `tanh(x) == x` (`0.0 ULP`), and `NaN` inputs propagate as quiet `NaN`.
///
/// # Errors
///
/// Returns [`crate::VmlError::LengthMismatch`] without modifying `dst` if
/// `src.len() != dst.len()`.
///
/// # Examples
///
/// ```
/// use linearspan_vml::tanh_f64_into;
///
/// let src = [-0.0_f64, 0.0, 1.0, f64::INFINITY, f64::NEG_INFINITY];
/// let mut dst = [0.0_f64; 5];
/// tanh_f64_into(&src, &mut dst)?;
/// assert_eq!(dst[0].to_bits(), (-0.0_f64).to_bits());
/// assert_eq!(dst[1].to_bits(), 0.0_f64.to_bits());
/// assert!((dst[2] - 1.0_f64.tanh()).abs() < 1e-15);
/// assert_eq!(dst[3], 1.0);
/// assert_eq!(dst[4], -1.0);
/// # Ok::<(), linearspan_vml::VmlError>(())
/// ```
#[inline]
pub fn tanh_f64_into(src: &[f64], dst: &mut [f64]) -> Result<()> {
    check_len(src.len(), dst.len())?;
    dispatch_f64_into(src, dst, TanhF64Op);
    Ok(())
}

/// Compute `tanh(x)` in place for each `f64` element of `buf` (`< 1.0 ULP`).
///
/// # Examples
///
/// ```
/// use linearspan_vml::tanh_f64_in_place;
///
/// let mut buf = [-0.0_f64, f64::INFINITY];
/// tanh_f64_in_place(&mut buf);
/// assert_eq!(buf[0].to_bits(), (-0.0_f64).to_bits());
/// assert_eq!(buf[1], 1.0);
/// ```
#[inline]
pub fn tanh_f64_in_place(buf: &mut [f64]) {
    dispatch_f64_in_place(buf, TanhF64Op);
}

/// Compute `tanh(x)` for each `f32` element of `src` and write results into `dst` (`< 1.0 ULP`).
///
/// Preserves IEEE-754-2019 special values: `tanh(±0.0) == ±0.0`, `tanh(±Inf) == ±1.0`,
/// subnormal inputs satisfy `tanh(x) == x` (`0.0 ULP`), and `NaN` inputs propagate as quiet `NaN`.
///
/// # Errors
///
/// Returns [`crate::VmlError::LengthMismatch`] without modifying `dst` if
/// `src.len() != dst.len()`.
///
/// # Examples
///
/// ```
/// use linearspan_vml::tanh_f32_into;
///
/// let src = [-0.0_f32, 0.0, 1.0, f32::INFINITY, f32::NEG_INFINITY];
/// let mut dst = [0.0_f32; 5];
/// tanh_f32_into(&src, &mut dst)?;
/// assert_eq!(dst[0].to_bits(), (-0.0_f32).to_bits());
/// assert_eq!(dst[1].to_bits(), 0.0_f32.to_bits());
/// assert!((dst[2] - 1.0_f32.tanh()).abs() < 1e-6);
/// assert_eq!(dst[3], 1.0);
/// assert_eq!(dst[4], -1.0);
/// # Ok::<(), linearspan_vml::VmlError>(())
/// ```
#[inline]
pub fn tanh_f32_into(src: &[f32], dst: &mut [f32]) -> Result<()> {
    check_len(src.len(), dst.len())?;
    dispatch_f32_into(src, dst, TanhF32Op);
    Ok(())
}

/// Compute `tanh(x)` in place for each `f32` element of `buf` (`< 1.0 ULP`).
///
/// # Examples
///
/// ```
/// use linearspan_vml::tanh_f32_in_place;
///
/// let mut buf = [-0.0_f32, f32::NEG_INFINITY];
/// tanh_f32_in_place(&mut buf);
/// assert_eq!(buf[0].to_bits(), (-0.0_f32).to_bits());
/// assert_eq!(buf[1], -1.0);
/// ```
#[inline]
pub fn tanh_f32_in_place(buf: &mut [f32]) {
    dispatch_f32_in_place(buf, TanhF32Op);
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
            1e-12,
            -1e-12,
            f64::from_bits(TANH_F64_SMALL_MAX.to_bits() - 1),
            TANH_F64_SMALL_MAX,
            f64::from_bits(TANH_F64_SMALL_MAX.to_bits() + 1),
            -TANH_F64_SMALL_MAX,
            0.5,
            -0.5,
            1.0,
            -1.0,
            2.5,
            -2.5,
            10.0,
            -10.0,
            f64::from_bits(TANH_F64_SAT_GT.to_bits() - 1),
            TANH_F64_SAT_GT,
            f64::from_bits(TANH_F64_SAT_GT.to_bits() + 1),
            -TANH_F64_SAT_GT,
            -f64::from_bits(TANH_F64_SAT_GT.to_bits() + 1),
            100.0,
            -100.0,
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
            1e-6,
            -1e-6,
            f32::from_bits(TANH_F32_SMALL_MAX.to_bits() - 1),
            TANH_F32_SMALL_MAX,
            f32::from_bits(TANH_F32_SMALL_MAX.to_bits() + 1),
            -TANH_F32_SMALL_MAX,
            0.5,
            -0.5,
            1.0,
            -1.0,
            2.5,
            -2.5,
            5.0,
            -5.0,
            f32::from_bits(TANH_F32_SAT_GT.to_bits() - 1),
            TANH_F32_SAT_GT,
            f32::from_bits(TANH_F32_SAT_GT.to_bits() + 1),
            -TANH_F32_SAT_GT,
            -f32::from_bits(TANH_F32_SAT_GT.to_bits() + 1),
            50.0,
            -50.0,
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
        assert_eq!(tanh_f64_into(&[], &mut empty64), Ok(()));
        tanh_f64_in_place(&mut empty64);

        let mut empty32: [f32; 0] = [];
        assert_eq!(tanh_f32_into(&[], &mut empty32), Ok(()));
        tanh_f32_in_place(&mut empty32);

        let mut dst64 = [7.0_f64, -3.0];
        let orig64 = dst64;
        assert_eq!(
            tanh_f64_into(&[1.0, 2.0, 3.0], &mut dst64),
            Err(VmlError::LengthMismatch {
                src_len: 3,
                dst_len: 2,
            })
        );
        assert_eq!(dst64, orig64);

        let mut dst32 = [7.0_f32, -3.0, 5.0];
        let orig32 = dst32;
        assert_eq!(
            tanh_f32_into(&[1.0, 2.0], &mut dst32),
            Err(VmlError::LengthMismatch {
                src_len: 2,
                dst_len: 3,
            })
        );
        assert_eq!(dst32, orig32);
    }

    #[test]
    fn special_values_subnormals_knots_and_saturation() {
        let s64 = [
            0.0_f64,
            -0.0,
            f64::from_bits(1),
            -f64::from_bits(1),
            f64::from_bits(0x000f_ffff_ffff_ffff),
            -f64::from_bits(0x000f_ffff_ffff_ffff),
            TANH_F64_SAT_GT,
            f64::from_bits(TANH_F64_SAT_GT.to_bits() + 1),
            -TANH_F64_SAT_GT,
            -f64::from_bits(TANH_F64_SAT_GT.to_bits() + 1),
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::from_bits(QNAN_F64_BITS),
            f64::from_bits(SNAN_F64_BITS),
        ];
        let mut d64 = [0.0_f64; 14];
        tanh_f64_into(&s64, &mut d64).unwrap();

        assert_eq!(d64[0].to_bits(), 0.0_f64.to_bits());
        assert_eq!(d64[1].to_bits(), (-0.0_f64).to_bits());
        assert_eq!(d64[2].to_bits(), s64[2].to_bits());
        assert_eq!(d64[3].to_bits(), s64[3].to_bits());
        assert_eq!(d64[4].to_bits(), s64[4].to_bits());
        assert_eq!(d64[5].to_bits(), s64[5].to_bits());
        assert_eq!(d64[6].to_bits(), 0x3fef_ffff_ffff_ffff);
        assert_eq!(d64[7].to_bits(), 1.0_f64.to_bits());
        assert_eq!(d64[8].to_bits(), 0xbfef_ffff_ffff_ffff);
        assert_eq!(d64[9].to_bits(), (-1.0_f64).to_bits());
        assert_eq!(d64[10].to_bits(), 1.0_f64.to_bits());
        assert_eq!(d64[11].to_bits(), (-1.0_f64).to_bits());
        assert!(d64[12].is_nan());
        assert!(d64[13].is_nan());
        #[cfg(not(miri))]
        assert_ne!(d64[13].to_bits() & (1_u64 << 51), 0, "sNaN must be quieted");

        let s32 = [
            0.0_f32,
            -0.0,
            f32::from_bits(1),
            -f32::from_bits(1),
            f32::from_bits(0x007f_ffff),
            -f32::from_bits(0x007f_ffff),
            TANH_F32_SAT_GT,
            f32::from_bits(TANH_F32_SAT_GT.to_bits() + 1),
            -TANH_F32_SAT_GT,
            -f32::from_bits(TANH_F32_SAT_GT.to_bits() + 1),
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::from_bits(QNAN_F32_BITS),
            f32::from_bits(SNAN_F32_BITS),
        ];
        let mut d32 = [0.0_f32; 14];
        tanh_f32_into(&s32, &mut d32).unwrap();

        assert_eq!(d32[0].to_bits(), 0.0_f32.to_bits());
        assert_eq!(d32[1].to_bits(), (-0.0_f32).to_bits());
        assert_eq!(d32[2].to_bits(), s32[2].to_bits());
        assert_eq!(d32[3].to_bits(), s32[3].to_bits());
        assert_eq!(d32[4].to_bits(), s32[4].to_bits());
        assert_eq!(d32[5].to_bits(), s32[5].to_bits());
        assert_eq!(d32[6].to_bits(), 0x3f7f_ffff);
        assert_eq!(d32[7].to_bits(), 1.0_f32.to_bits());
        assert_eq!(d32[8].to_bits(), 0xbf7f_ffff);
        assert_eq!(d32[9].to_bits(), (-1.0_f32).to_bits());
        assert_eq!(d32[10].to_bits(), 1.0_f32.to_bits());
        assert_eq!(d32[11].to_bits(), (-1.0_f32).to_bits());
        assert!(d32[12].is_nan());
        assert!(d32[13].is_nan());
        #[cfg(not(miri))]
        assert_ne!(d32[13].to_bits() & (1_u32 << 22), 0, "sNaN must be quieted");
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
        tanh_f64_into(&pos64, &mut yp64).unwrap();
        tanh_f64_into(&neg64, &mut yn64).unwrap();
        for i in 0..pos64.len() {
            assert_eq!(
                yn64[i].to_bits(),
                (-yp64[i]).to_bits(),
                "tanh_f64(-x) != -tanh_f64(x) at x = {:?}",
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
        tanh_f32_into(&pos32, &mut yp32).unwrap();
        tanh_f32_into(&neg32, &mut yn32).unwrap();
        for i in 0..pos32.len() {
            assert_eq!(
                yn32[i].to_bits(),
                (-yp32[i]).to_bits(),
                "tanh_f32(-x) != -tanh_f32(x) at x = {:?}",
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
                scalar::map_f64_into(s64, &mut ref64, TanhF64Op);
                tanh_f64_into(s64, &mut got64).unwrap();
                tanh_f64_in_place(&mut ip64);
                for i in 0..n {
                    assert_f64_bits_or_nan(got64[i], ref64[i], "tanh_f64_into");
                    assert_f64_bits_or_nan(ip64[i], ref64[i], "tanh_f64_in_place");
                }

                let s32 = &full32[off..off + n];
                let mut ref32 = vec![0.0_f32; n];
                let mut got32 = vec![0.0_f32; n];
                let mut ip32 = s32.to_vec();
                scalar::map_f32_into(s32, &mut ref32, TanhF32Op);
                tanh_f32_into(s32, &mut got32).unwrap();
                tanh_f32_in_place(&mut ip32);
                for i in 0..n {
                    assert_f32_bits_or_nan(got32[i], ref32[i], "tanh_f32_into");
                    assert_f32_bits_or_nan(ip32[i], ref32[i], "tanh_f32_in_place");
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

        scalar::map_f64_into(&s64, &mut r64, TanhF64Op);
        scalar::map_f32_into(&s32, &mut r32, TanhF32Op);

        if crate::simd::x86_avx2::has_avx2_fma() {
            crate::simd::x86_avx2::map_f64_into(&s64, &mut g64, TanhF64Op);
            ip64.copy_from_slice(&s64);
            crate::simd::x86_avx2::map_f64_in_place(&mut ip64, TanhF64Op);
            crate::simd::x86_avx2::map_f32_into(&s32, &mut g32, TanhF32Op);
            ip32.copy_from_slice(&s32);
            crate::simd::x86_avx2::map_f32_in_place(&mut ip32, TanhF32Op);
            for i in 0..n {
                assert_f64_bits_or_nan(g64[i], r64[i], "avx2 tanh_f64 into");
                assert_f64_bits_or_nan(ip64[i], r64[i], "avx2 tanh_f64 in_place");
                assert_f32_bits_or_nan(g32[i], r32[i], "avx2 tanh_f32 into");
                assert_f32_bits_or_nan(ip32[i], r32[i], "avx2 tanh_f32 in_place");
            }
        }

        if crate::simd::x86_avx512::has_avx512() {
            crate::simd::x86_avx512::map_f64_into(&s64, &mut g64, TanhF64Op);
            ip64.copy_from_slice(&s64);
            crate::simd::x86_avx512::map_f64_in_place(&mut ip64, TanhF64Op);
            crate::simd::x86_avx512::map_f32_into(&s32, &mut g32, TanhF32Op);
            ip32.copy_from_slice(&s32);
            crate::simd::x86_avx512::map_f32_in_place(&mut ip32, TanhF32Op);
            for i in 0..n {
                assert_f64_bits_or_nan(g64[i], r64[i], "avx512 tanh_f64 into");
                assert_f64_bits_or_nan(ip64[i], r64[i], "avx512 tanh_f64 in_place");
                assert_f32_bits_or_nan(g32[i], r32[i], "avx512 tanh_f32 into");
                assert_f32_bits_or_nan(ip32[i], r32[i], "avx512 tanh_f32 in_place");
            }
        }
    }

    #[cfg(not(miri))]
    #[test]
    fn accuracy_against_std_oracle() {
        let mut xs64 = test_inputs_f64();
        for k in -40..=40 {
            xs64.push(f64::from(k) * 0.125);
        }
        let mut d64 = vec![0.0_f64; xs64.len()];
        tanh_f64_into(&xs64, &mut d64).unwrap();
        for (&x, &y) in xs64.iter().zip(&d64) {
            let r = x.tanh();
            if r.is_nan() {
                assert!(y.is_nan());
            } else {
                assert_eq!(y.is_sign_negative(), r.is_sign_negative(), "x={x:?}");
                assert!(
                    y.to_bits().abs_diff(r.to_bits()) <= 2,
                    "tanh_f64({x:?}): got {y:?} ref {r:?}"
                );
            }
        }

        let mut xs32 = test_inputs_f32();
        for k in -40..=40 {
            xs32.push(k as f32 * 0.125);
        }
        let mut d32 = vec![0.0_f32; xs32.len()];
        tanh_f32_into(&xs32, &mut d32).unwrap();
        for (&x, &y) in xs32.iter().zip(&d32) {
            let r = f64::from(x).tanh() as f32;
            if r.is_nan() {
                assert!(y.is_nan());
            } else {
                assert_eq!(y.is_sign_negative(), r.is_sign_negative(), "x={x:?}");
                assert!(
                    y.to_bits().abs_diff(r.to_bits()) <= 1,
                    "tanh_f32({x:?}): got {y:?} ref {r:?}"
                );
            }
        }
    }
}
