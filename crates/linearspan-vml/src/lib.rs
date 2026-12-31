#![doc = include_str!("../README.md")]
#![deny(unsafe_code)]
#![cfg_attr(
    not(test),
    deny(
        unreachable_pub,
        unused_crate_dependencies,
        clippy::expect_used,
        clippy::unwrap_used,
        clippy::print_stdout,
        clippy::print_stderr,
        clippy::unused_self,
        clippy::allow_attributes_without_reason,
    )
)]

mod erf;
mod erfc;
mod error;
mod exp;
mod ln;
mod pow;
mod powi;
mod simd;
mod sqrt;
mod tanh;
mod trig;

pub use erf::{erf_f32_in_place, erf_f32_into, erf_f64_in_place, erf_f64_into};
pub use erfc::{erfc_f32_in_place, erfc_f32_into, erfc_f64_in_place, erfc_f64_into};
pub use error::{Result, VmlError};
pub use exp::{
    exp_f32_in_place, exp_f32_into, exp_f64_in_place, exp_f64_into, expm1_f32_in_place,
    expm1_f32_into, expm1_f64_in_place, expm1_f64_into,
};
pub use ln::{
    ln_f32_in_place, ln_f32_into, ln_f64_in_place, ln_f64_into, log1p_f32_in_place, log1p_f32_into,
    log1p_f64_in_place, log1p_f64_into,
};
pub use pow::{
    pow_f32_in_place, pow_f32_into, pow_f64_in_place, pow_f64_into, pow_scalar_f32_in_place,
    pow_scalar_f32_into, pow_scalar_f64_in_place, pow_scalar_f64_into,
};
pub use powi::{
    powi_f32, powi_f64, powi_scalar_f32_in_place, powi_scalar_f32_into, powi_scalar_f64_in_place,
    powi_scalar_f64_into,
};
pub use sqrt::{sqrt_f32_in_place, sqrt_f32_into, sqrt_f64_in_place, sqrt_f64_into};
pub use tanh::{tanh_f32_in_place, tanh_f32_into, tanh_f64_in_place, tanh_f64_into};
pub use trig::{
    cos_f32_in_place, cos_f32_into, cos_f64_in_place, cos_f64_into, sin_f32_in_place, sin_f32_into,
    sin_f64_in_place, sin_f64_into, sincos_f32_into, sincos_f64_into,
};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::erf::{ErfF32Op, ErfF64Op};
    use crate::erfc::{ErfcF32Op, ErfcF64Op};
    use crate::exp::{ExpF32Op, ExpF64Op, Expm1F32Op, Expm1F64Op};
    use crate::ln::{LnF32Op, LnF64Op, Log1pF32Op, Log1pF64Op};
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    use crate::powi::{
        PowiFourF32Op, PowiFourF64Op, PowiNegF32Op, PowiNegF64Op, PowiNegOneF32Op, PowiNegOneF64Op,
        PowiNegTwoF32Op, PowiNegTwoF64Op, PowiOneF32Op, PowiOneF64Op, PowiPosF32Op, PowiPosF64Op,
        PowiThreeF32Op, PowiThreeF64Op, PowiTwoF32Op, PowiTwoF64Op,
    };
    use crate::simd::scalar;
    use crate::sqrt::{SqrtF32Op, SqrtF64Op};
    use crate::tanh::{TanhF32Op, TanhF64Op};
    use crate::trig::{CosF32Op, CosF64Op, SinCosF32Op, SinCosF64Op, SinF32Op, SinF64Op};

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

    fn special_f64_inputs() -> Vec<f64> {
        vec![
            0.0,
            -0.0,
            f64::from_bits(1),
            -f64::from_bits(1),
            f64::from_bits(0x000f_ffff_ffff_ffff),
            f64::MIN_POSITIVE,
            -f64::MIN_POSITIVE,
            1e-16,
            -1e-16,
            0.25,
            -0.25,
            0.5 * core::f64::consts::LN_2,
            -0.5 * core::f64::consts::LN_2,
            0.46875,
            -0.46875,
            0.5,
            -0.5,
            f64::from_bits(0x3fe6_a09e_667f_3bcc),
            f64::from_bits(0x3fe6_a09e_667f_3bcd),
            1.0,
            -1.0,
            1.0 + f64::EPSILON,
            1.0 - f64::EPSILON,
            f64::from_bits(0x3ff6_a09e_667f_3bcc),
            f64::from_bits(0x3ff6_a09e_667f_3bcd),
            core::f64::consts::FRAC_PI_2,
            -core::f64::consts::FRAC_PI_2,
            2.0,
            -2.0,
            core::f64::consts::PI,
            -core::f64::consts::PI,
            6.0,
            -6.0,
            f64::from_bits(0x4033_0fc1_931f_09c9),
            f64::from_bits(0xc033_0fc1_931f_09ca),
            26.55,
            27.1,
            27.5,
            f64::from_bits(0xc042_b708_8723_20e1),
            f64::from_bits(0xc042_b708_8723_20e2),
            f64::from_bits(0xc086_232b_dd7a_bcd2),
            f64::from_bits(0xc087_4910_d52d_3051),
            f64::from_bits(0xc087_4910_d52d_3052),
            f64::from_bits(0x4086_2e42_fefa_39ef),
            f64::from_bits(0x4086_2e42_fefa_39f0),
            1_048_576.0,
            -1_048_577.0,
            f64::from_bits(0x4340_0000_0000_0000),
            1e22,
            -1e22,
            f64::MAX,
            -f64::MAX,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::from_bits(QNAN_F64_BITS),
            f64::from_bits(SNAN_F64_BITS),
        ]
    }

    fn special_f32_inputs() -> Vec<f32> {
        vec![
            0.0,
            -0.0,
            f32::from_bits(1),
            -f32::from_bits(1),
            f32::from_bits(0x007f_ffff),
            f32::MIN_POSITIVE,
            -f32::MIN_POSITIVE,
            1e-7,
            -1e-7,
            0.25,
            -0.25,
            0.5 * core::f32::consts::LN_2,
            -0.5 * core::f32::consts::LN_2,
            0.46875,
            -0.46875,
            0.5,
            -0.5,
            f32::from_bits(0x3f35_04f2),
            f32::from_bits(0x3f35_04f3),
            1.0,
            -1.0,
            f32::from_bits(0x3f80_0001),
            f32::from_bits(0x3f7f_ffff),
            f32::from_bits(0x3fb5_04f3),
            core::f32::consts::FRAC_PI_2,
            -core::f32::consts::FRAC_PI_2,
            2.0,
            -2.0,
            core::f32::consts::PI,
            -core::f32::consts::PI,
            4.0,
            -4.0,
            f32::from_bits(0x4110_2cb3),
            f32::from_bits(0xc110_2cb4),
            9.25,
            9.9,
            10.5,
            f32::from_bits(0xc18a_a122),
            f32::from_bits(0xc18a_a123),
            f32::from_bits(0xc2ae_ac50),
            f32::from_bits(0xc2cf_f1b4),
            f32::from_bits(0xc2cf_f1b5),
            f32::from_bits(0x42b1_7217),
            f32::from_bits(0x42b1_7218),
            32_768.0,
            -32_769.0,
            f32::from_bits(0x4b80_0000),
            1e12,
            -1e12,
            f32::MAX,
            -f32::MAX,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::from_bits(QNAN_F32_BITS),
            f32::from_bits(SNAN_F32_BITS),
        ]
    }

    #[test]
    fn length_mismatch_leaves_dst_untouched() {
        type UnaryF64 = fn(&[f64], &mut [f64]) -> Result<()>;
        type UnaryF32 = fn(&[f32], &mut [f32]) -> Result<()>;

        let src64 = [1.0_f64, 2.0, 3.0];
        let mut dst64 = [42.0_f64, -7.0];
        let orig64 = dst64;

        let fns64: [UnaryF64; 10] = [
            exp_f64_into,
            expm1_f64_into,
            ln_f64_into,
            log1p_f64_into,
            sqrt_f64_into,
            sin_f64_into,
            cos_f64_into,
            tanh_f64_into,
            erf_f64_into,
            erfc_f64_into,
        ];
        for f in fns64 {
            let err = f(&src64, &mut dst64).unwrap_err();
            assert_eq!(
                err,
                VmlError::LengthMismatch {
                    src_len: 3,
                    dst_len: 2,
                }
            );
            assert!(err.to_string().contains('3'));
            assert!(err.to_string().contains('2'));
            assert_eq!(dst64, orig64);
        }

        let mut sc_sin64_ok = [11.0_f64, 12.0, 13.0];
        let mut sc_cos64_ok = [21.0_f64, 22.0, 23.0];
        let mut sc_short64 = [31.0_f64, 32.0];
        let mut sc_long64 = [41.0_f64, 42.0, 43.0, 44.0];
        assert_eq!(
            sincos_f64_into(&src64, &mut sc_short64, &mut sc_cos64_ok),
            Err(VmlError::LengthMismatch {
                src_len: 3,
                dst_len: 2,
            })
        );
        assert_eq!(sc_short64, [31.0, 32.0]);
        assert_eq!(sc_cos64_ok, [21.0, 22.0, 23.0]);
        assert_eq!(
            sincos_f64_into(&src64, &mut sc_sin64_ok, &mut sc_short64),
            Err(VmlError::LengthMismatch {
                src_len: 3,
                dst_len: 2,
            })
        );
        assert_eq!(sc_sin64_ok, [11.0, 12.0, 13.0]);
        assert_eq!(sc_short64, [31.0, 32.0]);
        assert_eq!(
            sincos_f64_into(&src64, &mut sc_short64, &mut sc_long64),
            Err(VmlError::LengthMismatch {
                src_len: 3,
                dst_len: 2,
            })
        );
        assert_eq!(sc_short64, [31.0, 32.0]);
        assert_eq!(sc_long64, [41.0, 42.0, 43.0, 44.0]);

        let src32 = [1.0_f32, 2.0];
        let mut dst32 = [9.0_f32, 8.0, 7.0];
        let orig32 = dst32;
        let fns32: [UnaryF32; 10] = [
            exp_f32_into,
            expm1_f32_into,
            ln_f32_into,
            log1p_f32_into,
            sqrt_f32_into,
            sin_f32_into,
            cos_f32_into,
            tanh_f32_into,
            erf_f32_into,
            erfc_f32_into,
        ];
        for f in fns32 {
            let err = f(&src32, &mut dst32).unwrap_err();
            assert_eq!(
                err,
                VmlError::LengthMismatch {
                    src_len: 2,
                    dst_len: 3,
                }
            );
            assert_eq!(dst32, orig32);
        }

        let mut sc_sin32_ok = [1.0_f32, 2.0];
        let mut sc_cos32_ok = [3.0_f32, 4.0];
        let mut sc_long32 = [5.0_f32, 6.0, 7.0];
        let mut sc_short32 = [8.0_f32];
        assert_eq!(
            sincos_f32_into(&src32, &mut sc_long32, &mut sc_cos32_ok),
            Err(VmlError::LengthMismatch {
                src_len: 2,
                dst_len: 3,
            })
        );
        assert_eq!(sc_long32, [5.0, 6.0, 7.0]);
        assert_eq!(sc_cos32_ok, [3.0, 4.0]);
        assert_eq!(
            sincos_f32_into(&src32, &mut sc_sin32_ok, &mut sc_long32),
            Err(VmlError::LengthMismatch {
                src_len: 2,
                dst_len: 3,
            })
        );
        assert_eq!(sc_sin32_ok, [1.0, 2.0]);
        assert_eq!(sc_long32, [5.0, 6.0, 7.0]);
        assert_eq!(
            sincos_f32_into(&src32, &mut sc_short32, &mut sc_long32),
            Err(VmlError::LengthMismatch {
                src_len: 2,
                dst_len: 1,
            })
        );
        assert_eq!(sc_short32, [8.0]);
        assert_eq!(sc_long32, [5.0, 6.0, 7.0]);
    }

    #[test]
    fn ieee754_special_values_f64_and_f32() {
        let s64 = [
            0.0_f64,
            -0.0,
            1.0,
            -1.0,
            -2.0,
            f64::NEG_INFINITY,
            f64::INFINITY,
            f64::from_bits(QNAN_F64_BITS),
            f64::from_bits(SNAN_F64_BITS),
            f64::from_bits(1),
            -f64::from_bits(1),
        ];
        let mut d = [0.0_f64; 11];
        let mut d_alt = [0.0_f64; 11];

        exp_f64_into(&s64, &mut d).unwrap();
        assert_eq!(d[0].to_bits(), 1.0_f64.to_bits());
        assert_eq!(d[1].to_bits(), 1.0_f64.to_bits());
        assert_eq!(d[5].to_bits(), 0.0_f64.to_bits());
        assert_eq!(d[6], f64::INFINITY);
        assert!(d[7].is_nan());
        assert!(d[8].is_nan());
        // Miri intentionally fuzzes NaN payload bits (incl. quiet bit 51) per Rust RFC 3514.
        #[cfg(not(miri))]
        assert_ne!(d[8].to_bits() & (1_u64 << 51), 0, "sNaN must be quieted");

        expm1_f64_into(&s64, &mut d).unwrap();
        assert_eq!(d[0].to_bits(), 0.0_f64.to_bits());
        assert_eq!(d[1].to_bits(), (-0.0_f64).to_bits());
        assert_eq!(d[5], -1.0);
        assert_eq!(d[6], f64::INFINITY);
        assert!(d[7].is_nan());
        assert!(d[8].is_nan());

        ln_f64_into(&s64, &mut d).unwrap();
        assert_eq!(d[0], f64::NEG_INFINITY);
        assert_eq!(d[1], f64::NEG_INFINITY);
        assert_eq!(d[2].to_bits(), 0.0_f64.to_bits());
        assert!(d[3].is_nan());
        assert!(d[4].is_nan());
        assert!(d[5].is_nan());
        assert_eq!(d[6], f64::INFINITY);
        assert!(d[7].is_nan());
        assert!(d[8].is_nan());

        log1p_f64_into(&s64, &mut d).unwrap();
        assert_eq!(d[0].to_bits(), 0.0_f64.to_bits());
        assert_eq!(d[1].to_bits(), (-0.0_f64).to_bits());
        assert_eq!(d[3], f64::NEG_INFINITY);
        assert!(d[4].is_nan());
        assert!(d[5].is_nan());
        assert_eq!(d[6], f64::INFINITY);
        assert!(d[7].is_nan());
        assert!(d[8].is_nan());

        sqrt_f64_into(&s64, &mut d).unwrap();
        assert_eq!(d[0].to_bits(), 0.0_f64.to_bits());
        assert_eq!(d[1].to_bits(), (-0.0_f64).to_bits());
        assert_eq!(d[2], 1.0);
        assert!(d[3].is_nan());
        assert!(d[5].is_nan());
        assert_eq!(d[6], f64::INFINITY);
        assert!(d[7].is_nan());
        assert!(d[8].is_nan());

        sin_f64_into(&s64, &mut d).unwrap();
        assert_eq!(d[0].to_bits(), 0.0_f64.to_bits());
        assert_eq!(d[1].to_bits(), (-0.0_f64).to_bits());
        assert!(d[5].is_nan());
        assert!(d[6].is_nan());
        assert!(d[7].is_nan());
        assert!(d[8].is_nan());
        #[cfg(not(miri))]
        assert_ne!(d[8].to_bits() & (1_u64 << 51), 0, "sin sNaN quiet");
        assert_eq!(d[9].to_bits(), s64[9].to_bits());
        assert_eq!(d[10].to_bits(), s64[10].to_bits());

        cos_f64_into(&s64, &mut d_alt).unwrap();
        assert_eq!(d_alt[0].to_bits(), 1.0_f64.to_bits());
        assert_eq!(d_alt[1].to_bits(), 1.0_f64.to_bits());
        assert!(d_alt[5].is_nan());
        assert!(d_alt[6].is_nan());
        assert!(d_alt[7].is_nan());
        assert!(d_alt[8].is_nan());
        #[cfg(not(miri))]
        assert_ne!(d_alt[8].to_bits() & (1_u64 << 51), 0, "cos sNaN quiet");
        assert_eq!(d_alt[9].to_bits(), 1.0_f64.to_bits());
        assert_eq!(d_alt[10].to_bits(), 1.0_f64.to_bits());

        let mut sc_s64 = [0.0_f64; 11];
        let mut sc_c64 = [0.0_f64; 11];
        sincos_f64_into(&s64, &mut sc_s64, &mut sc_c64).unwrap();
        for i in 0..s64.len() {
            assert_f64_bits_or_nan(sc_s64[i], d[i], "sincos_f64 sin");
            assert_f64_bits_or_nan(sc_c64[i], d_alt[i], "sincos_f64 cos");
        }

        tanh_f64_into(&s64, &mut d).unwrap();
        assert_eq!(d[0].to_bits(), 0.0_f64.to_bits());
        assert_eq!(d[1].to_bits(), (-0.0_f64).to_bits());
        assert_eq!(d[5].to_bits(), (-1.0_f64).to_bits());
        assert_eq!(d[6].to_bits(), 1.0_f64.to_bits());
        assert!(d[7].is_nan());
        assert!(d[8].is_nan());
        #[cfg(not(miri))]
        assert_ne!(d[8].to_bits() & (1_u64 << 51), 0, "tanh sNaN quiet");
        assert_eq!(d[9].to_bits(), s64[9].to_bits());
        assert_eq!(d[10].to_bits(), s64[10].to_bits());

        erf_f64_into(&s64, &mut d).unwrap();
        assert_eq!(d[0].to_bits(), 0.0_f64.to_bits());
        assert_eq!(d[1].to_bits(), (-0.0_f64).to_bits());
        assert_eq!(d[5].to_bits(), (-1.0_f64).to_bits());
        assert_eq!(d[6].to_bits(), 1.0_f64.to_bits());
        assert!(d[7].is_nan());
        assert!(d[8].is_nan());
        #[cfg(not(miri))]
        assert_ne!(d[8].to_bits() & (1_u64 << 51), 0, "erf sNaN quiet");
        assert_eq!(d[9].to_bits(), f64::from_bits(1).to_bits());
        assert_eq!(d[10].to_bits(), (-f64::from_bits(1)).to_bits());

        erfc_f64_into(&s64, &mut d).unwrap();
        assert_eq!(d[0].to_bits(), 1.0_f64.to_bits());
        assert_eq!(d[1].to_bits(), 1.0_f64.to_bits());
        assert_eq!(d[5].to_bits(), 2.0_f64.to_bits());
        assert_eq!(d[6].to_bits(), 0.0_f64.to_bits());
        assert!(d[7].is_nan());
        assert!(d[8].is_nan());
        #[cfg(not(miri))]
        assert_ne!(d[8].to_bits() & (1_u64 << 51), 0, "erfc sNaN quiet");
        assert_eq!(d[9].to_bits(), 1.0_f64.to_bits());
        assert_eq!(d[10].to_bits(), 1.0_f64.to_bits());

        let s32 = [
            0.0_f32,
            -0.0,
            1.0,
            -1.0,
            -2.0,
            f32::NEG_INFINITY,
            f32::INFINITY,
            f32::from_bits(QNAN_F32_BITS),
            f32::from_bits(SNAN_F32_BITS),
            f32::from_bits(1),
            -f32::from_bits(1),
        ];
        let mut d32 = [0.0_f32; 11];
        let mut d32_alt = [0.0_f32; 11];

        exp_f32_into(&s32, &mut d32).unwrap();
        assert_eq!(d32[0].to_bits(), 1.0_f32.to_bits());
        assert_eq!(d32[1].to_bits(), 1.0_f32.to_bits());
        assert_eq!(d32[5].to_bits(), 0.0_f32.to_bits());
        assert_eq!(d32[6], f32::INFINITY);
        assert!(d32[7].is_nan());
        assert!(d32[8].is_nan());
        // Miri intentionally fuzzes NaN payload bits (incl. quiet bit 22) per Rust RFC 3514.
        #[cfg(not(miri))]
        assert_ne!(d32[8].to_bits() & (1_u32 << 22), 0, "sNaN must be quieted");

        expm1_f32_into(&s32, &mut d32).unwrap();
        assert_eq!(d32[0].to_bits(), 0.0_f32.to_bits());
        assert_eq!(d32[1].to_bits(), (-0.0_f32).to_bits());
        assert_eq!(d32[5], -1.0);
        assert_eq!(d32[6], f32::INFINITY);
        assert!(d32[7].is_nan());
        assert!(d32[8].is_nan());

        ln_f32_into(&s32, &mut d32).unwrap();
        assert_eq!(d32[0], f32::NEG_INFINITY);
        assert_eq!(d32[1], f32::NEG_INFINITY);
        assert_eq!(d32[2].to_bits(), 0.0_f32.to_bits());
        assert!(d32[3].is_nan());
        assert!(d32[5].is_nan());
        assert_eq!(d32[6], f32::INFINITY);
        assert!(d32[7].is_nan());
        assert!(d32[8].is_nan());

        log1p_f32_into(&s32, &mut d32).unwrap();
        assert_eq!(d32[0].to_bits(), 0.0_f32.to_bits());
        assert_eq!(d32[1].to_bits(), (-0.0_f32).to_bits());
        assert_eq!(d32[3], f32::NEG_INFINITY);
        assert!(d32[4].is_nan());
        assert!(d32[5].is_nan());
        assert_eq!(d32[6], f32::INFINITY);
        assert!(d32[7].is_nan());
        assert!(d32[8].is_nan());

        sqrt_f32_into(&s32, &mut d32).unwrap();
        assert_eq!(d32[0].to_bits(), 0.0_f32.to_bits());
        assert_eq!(d32[1].to_bits(), (-0.0_f32).to_bits());
        assert_eq!(d32[2], 1.0);
        assert!(d32[3].is_nan());
        assert!(d32[5].is_nan());
        assert_eq!(d32[6], f32::INFINITY);
        assert!(d32[7].is_nan());
        assert!(d32[8].is_nan());

        sin_f32_into(&s32, &mut d32).unwrap();
        assert_eq!(d32[0].to_bits(), 0.0_f32.to_bits());
        assert_eq!(d32[1].to_bits(), (-0.0_f32).to_bits());
        assert!(d32[5].is_nan());
        assert!(d32[6].is_nan());
        assert!(d32[7].is_nan());
        assert!(d32[8].is_nan());
        #[cfg(not(miri))]
        assert_ne!(d32[8].to_bits() & (1_u32 << 22), 0, "sin32 sNaN quiet");
        assert_eq!(d32[9].to_bits(), s32[9].to_bits());
        assert_eq!(d32[10].to_bits(), s32[10].to_bits());

        cos_f32_into(&s32, &mut d32_alt).unwrap();
        assert_eq!(d32_alt[0].to_bits(), 1.0_f32.to_bits());
        assert_eq!(d32_alt[1].to_bits(), 1.0_f32.to_bits());
        assert!(d32_alt[5].is_nan());
        assert!(d32_alt[6].is_nan());
        assert!(d32_alt[7].is_nan());
        assert!(d32_alt[8].is_nan());
        #[cfg(not(miri))]
        assert_ne!(d32_alt[8].to_bits() & (1_u32 << 22), 0, "cos32 sNaN quiet");
        assert_eq!(d32_alt[9].to_bits(), 1.0_f32.to_bits());
        assert_eq!(d32_alt[10].to_bits(), 1.0_f32.to_bits());

        let mut sc_s32 = [0.0_f32; 11];
        let mut sc_c32 = [0.0_f32; 11];
        sincos_f32_into(&s32, &mut sc_s32, &mut sc_c32).unwrap();
        for i in 0..s32.len() {
            assert_f32_bits_or_nan(sc_s32[i], d32[i], "sincos_f32 sin");
            assert_f32_bits_or_nan(sc_c32[i], d32_alt[i], "sincos_f32 cos");
        }

        tanh_f32_into(&s32, &mut d32).unwrap();
        assert_eq!(d32[0].to_bits(), 0.0_f32.to_bits());
        assert_eq!(d32[1].to_bits(), (-0.0_f32).to_bits());
        assert_eq!(d32[5].to_bits(), (-1.0_f32).to_bits());
        assert_eq!(d32[6].to_bits(), 1.0_f32.to_bits());
        assert!(d32[7].is_nan());
        assert!(d32[8].is_nan());
        #[cfg(not(miri))]
        assert_ne!(d32[8].to_bits() & (1_u32 << 22), 0, "tanh32 sNaN quiet");
        assert_eq!(d32[9].to_bits(), s32[9].to_bits());
        assert_eq!(d32[10].to_bits(), s32[10].to_bits());

        erf_f32_into(&s32, &mut d32).unwrap();
        assert_eq!(d32[0].to_bits(), 0.0_f32.to_bits());
        assert_eq!(d32[1].to_bits(), (-0.0_f32).to_bits());
        assert_eq!(d32[5].to_bits(), (-1.0_f32).to_bits());
        assert_eq!(d32[6].to_bits(), 1.0_f32.to_bits());
        assert!(d32[7].is_nan());
        assert!(d32[8].is_nan());
        #[cfg(not(miri))]
        assert_ne!(d32[8].to_bits() & (1_u32 << 22), 0, "erf32 sNaN quiet");
        assert_eq!(d32[9].to_bits(), f32::from_bits(1).to_bits());
        assert_eq!(d32[10].to_bits(), (-f32::from_bits(1)).to_bits());

        erfc_f32_into(&s32, &mut d32).unwrap();
        assert_eq!(d32[0].to_bits(), 1.0_f32.to_bits());
        assert_eq!(d32[1].to_bits(), 1.0_f32.to_bits());
        assert_eq!(d32[5].to_bits(), 2.0_f32.to_bits());
        assert_eq!(d32[6].to_bits(), 0.0_f32.to_bits());
        assert!(d32[7].is_nan());
        assert!(d32[8].is_nan());
        #[cfg(not(miri))]
        assert_ne!(d32[8].to_bits() & (1_u32 << 22), 0, "erfc32 sNaN quiet");
        assert_eq!(d32[9].to_bits(), 1.0_f32.to_bits());
        assert_eq!(d32[10].to_bits(), 1.0_f32.to_bits());
    }

    #[test]
    fn cross_isa_zero_ulp_parity_all_lengths_and_alignments() {
        let base64 = special_f64_inputs();
        let base32 = special_f32_inputs();
        let lengths: &[usize] = if cfg!(miri) {
            &[0, 1, 2, 3, 4, 7, 8, 15, 16, 17, 33]
        } else {
            &[0, 1, 2, 3, 4, 7, 8, 15, 16, 17, 31, 32, 33, 63, 64, 65, 513]
        };
        let offsets: &[usize] = if cfg!(miri) {
            &[0, 1, 3]
        } else {
            &[0, 1, 2, 3, 7, 15]
        };

        let max_len = lengths.iter().copied().max().unwrap_or(0) + 16;
        let full64: Vec<f64> = (0..max_len).map(|i| base64[i % base64.len()]).collect();
        let full32: Vec<f32> = (0..max_len).map(|i| base32[i % base32.len()]).collect();

        for &off in offsets {
            for &n in lengths {
                let s64 = &full64[off..off + n];
                let mut ref64 = vec![0.0_f64; n];
                let mut ref64_b = vec![0.0_f64; n];
                let mut got64 = vec![0.0_f64; n];
                let mut got64_b = vec![0.0_f64; n];
                let mut ip64 = vec![0.0_f64; n];

                macro_rules! check_unary_f64 {
                    ($op:expr, $into:ident, $ip:ident, $name:literal) => {
                        scalar::map_f64_into(s64, &mut ref64, $op);
                        $into(s64, &mut got64).unwrap();
                        ip64.copy_from_slice(s64);
                        $ip(&mut ip64);
                        for i in 0..n {
                            assert_f64_bits_or_nan(got64[i], ref64[i], concat!($name, "_into"));
                            assert_f64_bits_or_nan(ip64[i], ref64[i], concat!($name, "_in_place"));
                        }
                    };
                }

                check_unary_f64!(ExpF64Op, exp_f64_into, exp_f64_in_place, "exp_f64");
                check_unary_f64!(Expm1F64Op, expm1_f64_into, expm1_f64_in_place, "expm1_f64");
                check_unary_f64!(LnF64Op, ln_f64_into, ln_f64_in_place, "ln_f64");
                check_unary_f64!(Log1pF64Op, log1p_f64_into, log1p_f64_in_place, "log1p_f64");
                check_unary_f64!(SqrtF64Op, sqrt_f64_into, sqrt_f64_in_place, "sqrt_f64");
                check_unary_f64!(SinF64Op, sin_f64_into, sin_f64_in_place, "sin_f64");
                check_unary_f64!(CosF64Op, cos_f64_into, cos_f64_in_place, "cos_f64");
                check_unary_f64!(TanhF64Op, tanh_f64_into, tanh_f64_in_place, "tanh_f64");
                check_unary_f64!(ErfF64Op, erf_f64_into, erf_f64_in_place, "erf_f64");
                check_unary_f64!(ErfcF64Op, erfc_f64_into, erfc_f64_in_place, "erfc_f64");

                scalar::map_dual_f64_into(s64, &mut ref64, &mut ref64_b, SinCosF64Op);
                sincos_f64_into(s64, &mut got64, &mut got64_b).unwrap();
                let mut sep_s64 = vec![0.0_f64; n];
                let mut sep_c64 = vec![0.0_f64; n];
                sin_f64_into(s64, &mut sep_s64).unwrap();
                cos_f64_into(s64, &mut sep_c64).unwrap();
                for i in 0..n {
                    assert_f64_bits_or_nan(got64[i], ref64[i], "sincos_f64_into sin");
                    assert_f64_bits_or_nan(got64_b[i], ref64_b[i], "sincos_f64_into cos");
                    assert_f64_bits_or_nan(got64[i], sep_s64[i], "sincos_f64 == sin_f64");
                    assert_f64_bits_or_nan(got64_b[i], sep_c64[i], "sincos_f64 == cos_f64");
                }

                let s32 = &full32[off..off + n];
                let mut ref32 = vec![0.0_f32; n];
                let mut ref32_b = vec![0.0_f32; n];
                let mut got32 = vec![0.0_f32; n];
                let mut got32_b = vec![0.0_f32; n];
                let mut ip32 = vec![0.0_f32; n];

                macro_rules! check_unary_f32 {
                    ($op:expr, $into:ident, $ip:ident, $name:literal) => {
                        scalar::map_f32_into(s32, &mut ref32, $op);
                        $into(s32, &mut got32).unwrap();
                        ip32.copy_from_slice(s32);
                        $ip(&mut ip32);
                        for i in 0..n {
                            assert_f32_bits_or_nan(got32[i], ref32[i], concat!($name, "_into"));
                            assert_f32_bits_or_nan(ip32[i], ref32[i], concat!($name, "_in_place"));
                        }
                    };
                }

                check_unary_f32!(ExpF32Op, exp_f32_into, exp_f32_in_place, "exp_f32");
                check_unary_f32!(Expm1F32Op, expm1_f32_into, expm1_f32_in_place, "expm1_f32");
                check_unary_f32!(LnF32Op, ln_f32_into, ln_f32_in_place, "ln_f32");
                check_unary_f32!(Log1pF32Op, log1p_f32_into, log1p_f32_in_place, "log1p_f32");
                check_unary_f32!(SqrtF32Op, sqrt_f32_into, sqrt_f32_in_place, "sqrt_f32");
                check_unary_f32!(SinF32Op, sin_f32_into, sin_f32_in_place, "sin_f32");
                check_unary_f32!(CosF32Op, cos_f32_into, cos_f32_in_place, "cos_f32");
                check_unary_f32!(TanhF32Op, tanh_f32_into, tanh_f32_in_place, "tanh_f32");
                check_unary_f32!(ErfF32Op, erf_f32_into, erf_f32_in_place, "erf_f32");
                check_unary_f32!(ErfcF32Op, erfc_f32_into, erfc_f32_in_place, "erfc_f32");

                scalar::map_dual_f32_into(s32, &mut ref32, &mut ref32_b, SinCosF32Op);
                sincos_f32_into(s32, &mut got32, &mut got32_b).unwrap();
                let mut sep_s32 = vec![0.0_f32; n];
                let mut sep_c32 = vec![0.0_f32; n];
                sin_f32_into(s32, &mut sep_s32).unwrap();
                cos_f32_into(s32, &mut sep_c32).unwrap();
                for i in 0..n {
                    assert_f32_bits_or_nan(got32[i], ref32[i], "sincos_f32_into sin");
                    assert_f32_bits_or_nan(got32_b[i], ref32_b[i], "sincos_f32_into cos");
                    assert_f32_bits_or_nan(got32[i], sep_s32[i], "sincos_f32 == sin_f32");
                    assert_f32_bits_or_nan(got32_b[i], sep_c32[i], "sincos_f32 == cos_f32");
                }
            }
        }
    }

    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    #[test]
    fn explicit_x86_backends_match_scalar_bitwise() {
        let base64 = special_f64_inputs();
        let base32 = special_f32_inputs();
        let n = 67;
        let s64: Vec<f64> = (0..n).map(|i| base64[i % base64.len()]).collect();
        let s32: Vec<f32> = (0..n).map(|i| base32[i % base32.len()]).collect();

        let mut r64 = vec![0.0_f64; n];
        let mut r64_b = vec![0.0_f64; n];
        let mut g64 = vec![0.0_f64; n];
        let mut g64_b = vec![0.0_f64; n];
        let mut ip64 = vec![0.0_f64; n];
        let mut r32 = vec![0.0_f32; n];
        let mut r32_b = vec![0.0_f32; n];
        let mut g32 = vec![0.0_f32; n];
        let mut g32_b = vec![0.0_f32; n];
        let mut ip32 = vec![0.0_f32; n];

        macro_rules! check_avx2_f64 {
            ($op:expr, $name:literal) => {
                scalar::map_f64_into(&s64, &mut r64, $op);
                crate::simd::x86_avx2::map_f64_into(&s64, &mut g64, $op);
                ip64.copy_from_slice(&s64);
                crate::simd::x86_avx2::map_f64_in_place(&mut ip64, $op);
                for i in 0..n {
                    assert_f64_bits_or_nan(g64[i], r64[i], concat!("avx2 ", $name, " into"));
                    assert_f64_bits_or_nan(ip64[i], r64[i], concat!("avx2 ", $name, " in_place"));
                }
            };
        }

        macro_rules! check_avx2_f32 {
            ($op:expr, $name:literal) => {
                scalar::map_f32_into(&s32, &mut r32, $op);
                crate::simd::x86_avx2::map_f32_into(&s32, &mut g32, $op);
                ip32.copy_from_slice(&s32);
                crate::simd::x86_avx2::map_f32_in_place(&mut ip32, $op);
                for i in 0..n {
                    assert_f32_bits_or_nan(g32[i], r32[i], concat!("avx2 ", $name, " into"));
                    assert_f32_bits_or_nan(ip32[i], r32[i], concat!("avx2 ", $name, " in_place"));
                }
            };
        }

        macro_rules! check_avx512_f64 {
            ($op:expr, $name:literal) => {
                scalar::map_f64_into(&s64, &mut r64, $op);
                crate::simd::x86_avx512::map_f64_into(&s64, &mut g64, $op);
                ip64.copy_from_slice(&s64);
                crate::simd::x86_avx512::map_f64_in_place(&mut ip64, $op);
                for i in 0..n {
                    assert_f64_bits_or_nan(g64[i], r64[i], concat!("avx512 ", $name, " into"));
                    assert_f64_bits_or_nan(ip64[i], r64[i], concat!("avx512 ", $name, " in_place"));
                }
            };
        }

        macro_rules! check_avx512_f32 {
            ($op:expr, $name:literal) => {
                scalar::map_f32_into(&s32, &mut r32, $op);
                crate::simd::x86_avx512::map_f32_into(&s32, &mut g32, $op);
                ip32.copy_from_slice(&s32);
                crate::simd::x86_avx512::map_f32_in_place(&mut ip32, $op);
                for i in 0..n {
                    assert_f32_bits_or_nan(g32[i], r32[i], concat!("avx512 ", $name, " into"));
                    assert_f32_bits_or_nan(ip32[i], r32[i], concat!("avx512 ", $name, " in_place"));
                }
            };
        }

        if crate::simd::x86_avx2::has_avx2_fma() {
            check_avx2_f64!(ExpF64Op, "exp_f64");
            check_avx2_f64!(Expm1F64Op, "expm1_f64");
            check_avx2_f64!(LnF64Op, "ln_f64");
            check_avx2_f64!(Log1pF64Op, "log1p_f64");
            check_avx2_f64!(SqrtF64Op, "sqrt_f64");
            check_avx2_f64!(SinF64Op, "sin_f64");
            check_avx2_f64!(CosF64Op, "cos_f64");
            check_avx2_f64!(TanhF64Op, "tanh_f64");
            check_avx2_f64!(ErfF64Op, "erf_f64");
            check_avx2_f64!(ErfcF64Op, "erfc_f64");
            check_avx2_f64!(PowiOneF64Op, "powi_1_f64");
            check_avx2_f64!(PowiNegOneF64Op, "powi_m1_f64");
            check_avx2_f64!(PowiTwoF64Op, "powi_2_f64");
            check_avx2_f64!(PowiNegTwoF64Op, "powi_m2_f64");
            check_avx2_f64!(PowiThreeF64Op, "powi_3_f64");
            check_avx2_f64!(PowiFourF64Op, "powi_4_f64");
            check_avx2_f64!(PowiPosF64Op { n: 17 }, "powi_17_f64");
            check_avx2_f64!(PowiNegF64Op { n: 17 }, "powi_m17_f64");
            check_avx2_f64!(
                PowiNegF64Op {
                    n: i32::MIN.unsigned_abs()
                },
                "powi_min_f64"
            );
            scalar::map_dual_f64_into(&s64, &mut r64, &mut r64_b, SinCosF64Op);
            crate::simd::x86_avx2::map_dual_f64_into(&s64, &mut g64, &mut g64_b, SinCosF64Op);
            for i in 0..n {
                assert_f64_bits_or_nan(g64[i], r64[i], "avx2 sincos_f64 sin");
                assert_f64_bits_or_nan(g64_b[i], r64_b[i], "avx2 sincos_f64 cos");
            }

            check_avx2_f32!(ExpF32Op, "exp_f32");
            check_avx2_f32!(Expm1F32Op, "expm1_f32");
            check_avx2_f32!(LnF32Op, "ln_f32");
            check_avx2_f32!(Log1pF32Op, "log1p_f32");
            check_avx2_f32!(SqrtF32Op, "sqrt_f32");
            check_avx2_f32!(SinF32Op, "sin_f32");
            check_avx2_f32!(CosF32Op, "cos_f32");
            check_avx2_f32!(TanhF32Op, "tanh_f32");
            check_avx2_f32!(ErfF32Op, "erf_f32");
            check_avx2_f32!(ErfcF32Op, "erfc_f32");
            check_avx2_f32!(PowiOneF32Op, "powi_1_f32");
            check_avx2_f32!(PowiNegOneF32Op, "powi_m1_f32");
            check_avx2_f32!(PowiTwoF32Op, "powi_2_f32");
            check_avx2_f32!(PowiNegTwoF32Op, "powi_m2_f32");
            check_avx2_f32!(PowiThreeF32Op, "powi_3_f32");
            check_avx2_f32!(PowiFourF32Op, "powi_4_f32");
            check_avx2_f32!(PowiPosF32Op { n: 17 }, "powi_17_f32");
            check_avx2_f32!(PowiNegF32Op { n: 17 }, "powi_m17_f32");
            check_avx2_f32!(
                PowiNegF32Op {
                    n: i32::MIN.unsigned_abs()
                },
                "powi_min_f32"
            );
            scalar::map_dual_f32_into(&s32, &mut r32, &mut r32_b, SinCosF32Op);
            crate::simd::x86_avx2::map_dual_f32_into(&s32, &mut g32, &mut g32_b, SinCosF32Op);
            for i in 0..n {
                assert_f32_bits_or_nan(g32[i], r32[i], "avx2 sincos_f32 sin");
                assert_f32_bits_or_nan(g32_b[i], r32_b[i], "avx2 sincos_f32 cos");
            }
        }

        if crate::simd::x86_avx512::has_avx512() {
            check_avx512_f64!(ExpF64Op, "exp_f64");
            check_avx512_f64!(Expm1F64Op, "expm1_f64");
            check_avx512_f64!(LnF64Op, "ln_f64");
            check_avx512_f64!(Log1pF64Op, "log1p_f64");
            check_avx512_f64!(SqrtF64Op, "sqrt_f64");
            check_avx512_f64!(SinF64Op, "sin_f64");
            check_avx512_f64!(CosF64Op, "cos_f64");
            check_avx512_f64!(TanhF64Op, "tanh_f64");
            check_avx512_f64!(ErfF64Op, "erf_f64");
            check_avx512_f64!(ErfcF64Op, "erfc_f64");
            check_avx512_f64!(PowiOneF64Op, "powi_1_f64");
            check_avx512_f64!(PowiNegOneF64Op, "powi_m1_f64");
            check_avx512_f64!(PowiTwoF64Op, "powi_2_f64");
            check_avx512_f64!(PowiNegTwoF64Op, "powi_m2_f64");
            check_avx512_f64!(PowiThreeF64Op, "powi_3_f64");
            check_avx512_f64!(PowiFourF64Op, "powi_4_f64");
            check_avx512_f64!(PowiPosF64Op { n: 17 }, "powi_17_f64");
            check_avx512_f64!(PowiNegF64Op { n: 17 }, "powi_m17_f64");
            check_avx512_f64!(
                PowiNegF64Op {
                    n: i32::MIN.unsigned_abs()
                },
                "powi_min_f64"
            );
            scalar::map_dual_f64_into(&s64, &mut r64, &mut r64_b, SinCosF64Op);
            crate::simd::x86_avx512::map_dual_f64_into(&s64, &mut g64, &mut g64_b, SinCosF64Op);
            for i in 0..n {
                assert_f64_bits_or_nan(g64[i], r64[i], "avx512 sincos_f64 sin");
                assert_f64_bits_or_nan(g64_b[i], r64_b[i], "avx512 sincos_f64 cos");
            }

            check_avx512_f32!(ExpF32Op, "exp_f32");
            check_avx512_f32!(Expm1F32Op, "expm1_f32");
            check_avx512_f32!(LnF32Op, "ln_f32");
            check_avx512_f32!(Log1pF32Op, "log1p_f32");
            check_avx512_f32!(SqrtF32Op, "sqrt_f32");
            check_avx512_f32!(SinF32Op, "sin_f32");
            check_avx512_f32!(CosF32Op, "cos_f32");
            check_avx512_f32!(TanhF32Op, "tanh_f32");
            check_avx512_f32!(ErfF32Op, "erf_f32");
            check_avx512_f32!(ErfcF32Op, "erfc_f32");
            check_avx512_f32!(PowiOneF32Op, "powi_1_f32");
            check_avx512_f32!(PowiNegOneF32Op, "powi_m1_f32");
            check_avx512_f32!(PowiTwoF32Op, "powi_2_f32");
            check_avx512_f32!(PowiNegTwoF32Op, "powi_m2_f32");
            check_avx512_f32!(PowiThreeF32Op, "powi_3_f32");
            check_avx512_f32!(PowiFourF32Op, "powi_4_f32");
            check_avx512_f32!(PowiPosF32Op { n: 17 }, "powi_17_f32");
            check_avx512_f32!(PowiNegF32Op { n: 17 }, "powi_m17_f32");
            check_avx512_f32!(
                PowiNegF32Op {
                    n: i32::MIN.unsigned_abs()
                },
                "powi_min_f32"
            );
            scalar::map_dual_f32_into(&s32, &mut r32, &mut r32_b, SinCosF32Op);
            crate::simd::x86_avx512::map_dual_f32_into(&s32, &mut g32, &mut g32_b, SinCosF32Op);
            for i in 0..n {
                assert_f32_bits_or_nan(g32[i], r32[i], "avx512 sincos_f32 sin");
                assert_f32_bits_or_nan(g32_b[i], r32_b[i], "avx512 sincos_f32 cos");
            }
        }
    }

    #[test]
    fn algebraic_roundtrip_identities() {
        let xs64 = [-10.0_f64, -1.0, -1e-8, 0.0, 1e-8, 0.5, 1.0, 10.0, 50.0];
        let neg_xs64: Vec<f64> = xs64.iter().map(|&x| -x).collect();
        let mut tmp64 = [0.0_f64; 9];
        let mut back64 = [0.0_f64; 9];

        exp_f64_into(&xs64, &mut tmp64).unwrap();
        ln_f64_into(&tmp64, &mut back64).unwrap();
        for (&x, &y) in xs64.iter().zip(&back64) {
            assert!((x - y).abs() <= 1e-13 * (1.0 + x.abs()), "{x} -> {y}");
        }

        expm1_f64_into(&xs64, &mut tmp64).unwrap();
        log1p_f64_into(&tmp64, &mut back64).unwrap();
        for (&x, &y) in xs64.iter().zip(&back64) {
            assert!((x - y).abs() <= 1e-13 * (1.0 + x.abs()), "{x} -> {y}");
        }

        let sq64: Vec<f64> = xs64.iter().map(|&x| x * x).collect();
        sqrt_f64_into(&sq64, &mut back64).unwrap();
        for (&x, &y) in xs64.iter().zip(&back64) {
            assert_eq!(y.to_bits(), x.abs().to_bits());
        }

        sincos_f64_into(&xs64, &mut tmp64, &mut back64).unwrap();
        for ((&x, &s), &c) in xs64.iter().zip(&tmp64).zip(&back64) {
            assert!(
                (s * s + c * c - 1.0).abs() <= 2e-15,
                "sin^2+cos^2({x}): {s}^2 + {c}^2"
            );
        }

        let mut neg_s = [0.0_f64; 9];
        let mut neg_c = [0.0_f64; 9];
        sincos_f64_into(&neg_xs64, &mut neg_s, &mut neg_c).unwrap();
        for i in 0..xs64.len() {
            assert_eq!(neg_s[i].to_bits(), (-tmp64[i]).to_bits());
            assert_eq!(neg_c[i].to_bits(), back64[i].to_bits());
        }

        tanh_f64_into(&xs64, &mut tmp64).unwrap();
        tanh_f64_into(&neg_xs64, &mut back64).unwrap();
        for i in 0..xs64.len() {
            assert_eq!(back64[i].to_bits(), (-tmp64[i]).to_bits());
        }

        erf_f64_into(&xs64, &mut tmp64).unwrap();
        erfc_f64_into(&xs64, &mut back64).unwrap();
        for ((&x, &e), &ec) in xs64.iter().zip(&tmp64).zip(&back64) {
            assert!((e + ec - 1.0).abs() <= 2e-15, "erf+erfc({x}): {e} + {ec}");
        }
        erf_f64_into(&neg_xs64, &mut back64).unwrap();
        for i in 0..xs64.len() {
            assert_eq!(back64[i].to_bits(), (-tmp64[i]).to_bits());
        }
    }

    #[cfg(not(miri))]
    #[test]
    fn f64_accuracy_against_std_oracle() {
        let mut xs = special_f64_inputs();
        for k in -20..=20 {
            let v = f64::from(k) * core::f64::consts::LN_2;
            xs.push(v);
            xs.push(v + 0.5 * core::f64::consts::LN_2);
            xs.push(v - 0.5 * core::f64::consts::LN_2);
        }
        let n = xs.len();
        let mut dst = vec![0.0_f64; n];
        let mut dst_b = vec![0.0_f64; n];

        let ulp_diff = |a: f64, b: f64| -> u64 {
            if a.is_nan() && b.is_nan() {
                return 0;
            }
            if a.to_bits() == b.to_bits() {
                return 0;
            }
            assert_eq!(a.is_sign_negative(), b.is_sign_negative(), "{a:?} vs {b:?}");
            a.to_bits().abs_diff(b.to_bits())
        };

        exp_f64_into(&xs, &mut dst).unwrap();
        for (&x, &y) in xs.iter().zip(&dst) {
            let r = x.exp();
            assert!(ulp_diff(y, r) <= 2, "exp({x:?}): got {y:?} ref {r:?}");
        }

        expm1_f64_into(&xs, &mut dst).unwrap();
        for (&x, &y) in xs.iter().zip(&dst) {
            let r = x.exp_m1();
            assert!(ulp_diff(y, r) <= 2, "expm1({x:?}): got {y:?} ref {r:?}");
        }

        ln_f64_into(&xs, &mut dst).unwrap();
        for (&x, &y) in xs.iter().zip(&dst) {
            let r = x.ln();
            assert!(ulp_diff(y, r) <= 2, "ln({x:?}): got {y:?} ref {r:?}");
        }

        log1p_f64_into(&xs, &mut dst).unwrap();
        for (&x, &y) in xs.iter().zip(&dst) {
            let r = x.ln_1p();
            assert!(ulp_diff(y, r) <= 2, "log1p({x:?}): got {y:?} ref {r:?}");
        }

        sqrt_f64_into(&xs, &mut dst).unwrap();
        for (&x, &y) in xs.iter().zip(&dst) {
            let r = x.sqrt();
            assert_eq!(ulp_diff(y, r), 0, "sqrt({x:?}): got {y:?} ref {r:?}");
        }

        sin_f64_into(&xs, &mut dst).unwrap();
        for (&x, &y) in xs.iter().zip(&dst) {
            let r = x.sin();
            assert!(ulp_diff(y, r) <= 2, "sin({x:?}): got {y:?} ref {r:?}");
        }

        cos_f64_into(&xs, &mut dst_b).unwrap();
        for (&x, &y) in xs.iter().zip(&dst_b) {
            let r = x.cos();
            assert!(ulp_diff(y, r) <= 2, "cos({x:?}): got {y:?} ref {r:?}");
        }

        let mut sc_s = vec![0.0_f64; n];
        let mut sc_c = vec![0.0_f64; n];
        sincos_f64_into(&xs, &mut sc_s, &mut sc_c).unwrap();
        for i in 0..n {
            assert_f64_bits_or_nan(sc_s[i], dst[i], "oracle sincos_f64 sin");
            assert_f64_bits_or_nan(sc_c[i], dst_b[i], "oracle sincos_f64 cos");
        }

        tanh_f64_into(&xs, &mut dst).unwrap();
        for (&x, &y) in xs.iter().zip(&dst) {
            let r = x.tanh();
            assert!(ulp_diff(y, r) <= 2, "tanh({x:?}): got {y:?} ref {r:?}");
        }
    }
}
