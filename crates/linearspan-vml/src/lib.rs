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

mod error;
mod exp;
mod ln;
mod pow;
mod simd;
mod sqrt;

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
pub use sqrt::{sqrt_f32_in_place, sqrt_f32_into, sqrt_f64_in_place, sqrt_f64_into};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::exp::{ExpF32Op, ExpF64Op, Expm1F32Op, Expm1F64Op};
    use crate::ln::{LnF32Op, LnF64Op, Log1pF32Op, Log1pF64Op};
    use crate::simd::scalar;
    use crate::sqrt::{SqrtF32Op, SqrtF64Op};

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
            0.5 * core::f64::consts::LN_2,
            -0.5 * core::f64::consts::LN_2,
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
            2.0,
            -2.0,
            f64::from_bits(0xc042_b708_8723_20e1),
            f64::from_bits(0xc042_b708_8723_20e2),
            f64::from_bits(0xc086_232b_dd7a_bcd2),
            f64::from_bits(0xc087_4910_d52d_3051),
            f64::from_bits(0xc087_4910_d52d_3052),
            f64::from_bits(0x4086_2e42_fefa_39ef),
            f64::from_bits(0x4086_2e42_fefa_39f0),
            f64::from_bits(0x4340_0000_0000_0000),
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
            0.5 * core::f32::consts::LN_2,
            -0.5 * core::f32::consts::LN_2,
            0.5,
            -0.5,
            f32::from_bits(0x3f35_04f2),
            f32::from_bits(0x3f35_04f3),
            1.0,
            -1.0,
            f32::from_bits(0x3f80_0001),
            f32::from_bits(0x3f7f_ffff),
            f32::from_bits(0x3fb5_04f3),
            2.0,
            -2.0,
            f32::from_bits(0xc18a_a122),
            f32::from_bits(0xc18a_a123),
            f32::from_bits(0xc2ae_ac50),
            f32::from_bits(0xc2cf_f1b4),
            f32::from_bits(0xc2cf_f1b5),
            f32::from_bits(0x42b1_7217),
            f32::from_bits(0x42b1_7218),
            f32::from_bits(0x4b80_0000),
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

        let fns64: [UnaryF64; 5] = [
            exp_f64_into,
            expm1_f64_into,
            ln_f64_into,
            log1p_f64_into,
            sqrt_f64_into,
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

        let src32 = [1.0_f32, 2.0];
        let mut dst32 = [9.0_f32, 8.0, 7.0];
        let orig32 = dst32;
        let fns32: [UnaryF32; 5] = [
            exp_f32_into,
            expm1_f32_into,
            ln_f32_into,
            log1p_f32_into,
            sqrt_f32_into,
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
        ];
        let mut d = [0.0_f64; 9];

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
        ];
        let mut d32 = [0.0_f32; 9];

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
    }

    #[test]
    fn cross_isa_zero_ulp_parity_all_lengths_and_alignments() {
        let base64 = special_f64_inputs();
        let base32 = special_f32_inputs();
        let lengths: &[usize] = if cfg!(miri) {
            &[0, 1, 2, 3, 4, 7, 8, 15, 16, 17, 31, 32, 33, 35]
        } else {
            &[0, 1, 2, 3, 4, 7, 8, 15, 16, 17, 31, 32, 33, 63, 64, 65, 513]
        };
        let offsets: &[usize] = if cfg!(miri) {
            &[0, 1, 3, 7]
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
                let mut got64 = vec![0.0_f64; n];
                let mut ip64 = s64.to_vec();

                scalar::map_f64_into(s64, &mut ref64, ExpF64Op);
                exp_f64_into(s64, &mut got64).unwrap();
                exp_f64_in_place(&mut ip64);
                for i in 0..n {
                    assert_f64_bits_or_nan(got64[i], ref64[i], "exp_f64_into");
                    assert_f64_bits_or_nan(ip64[i], ref64[i], "exp_f64_in_place");
                }

                ip64.copy_from_slice(s64);
                scalar::map_f64_into(s64, &mut ref64, Expm1F64Op);
                expm1_f64_into(s64, &mut got64).unwrap();
                expm1_f64_in_place(&mut ip64);
                for i in 0..n {
                    assert_f64_bits_or_nan(got64[i], ref64[i], "expm1_f64_into");
                    assert_f64_bits_or_nan(ip64[i], ref64[i], "expm1_f64_in_place");
                }

                ip64.copy_from_slice(s64);
                scalar::map_f64_into(s64, &mut ref64, LnF64Op);
                ln_f64_into(s64, &mut got64).unwrap();
                ln_f64_in_place(&mut ip64);
                for i in 0..n {
                    assert_f64_bits_or_nan(got64[i], ref64[i], "ln_f64_into");
                    assert_f64_bits_or_nan(ip64[i], ref64[i], "ln_f64_in_place");
                }

                ip64.copy_from_slice(s64);
                scalar::map_f64_into(s64, &mut ref64, Log1pF64Op);
                log1p_f64_into(s64, &mut got64).unwrap();
                log1p_f64_in_place(&mut ip64);
                for i in 0..n {
                    assert_f64_bits_or_nan(got64[i], ref64[i], "log1p_f64_into");
                    assert_f64_bits_or_nan(ip64[i], ref64[i], "log1p_f64_in_place");
                }

                ip64.copy_from_slice(s64);
                scalar::map_f64_into(s64, &mut ref64, SqrtF64Op);
                sqrt_f64_into(s64, &mut got64).unwrap();
                sqrt_f64_in_place(&mut ip64);
                for i in 0..n {
                    assert_f64_bits_or_nan(got64[i], ref64[i], "sqrt_f64_into");
                    assert_f64_bits_or_nan(ip64[i], ref64[i], "sqrt_f64_in_place");
                }

                let s32 = &full32[off..off + n];
                let mut ref32 = vec![0.0_f32; n];
                let mut got32 = vec![0.0_f32; n];
                let mut ip32 = s32.to_vec();

                scalar::map_f32_into(s32, &mut ref32, ExpF32Op);
                exp_f32_into(s32, &mut got32).unwrap();
                exp_f32_in_place(&mut ip32);
                for i in 0..n {
                    assert_f32_bits_or_nan(got32[i], ref32[i], "exp_f32_into");
                    assert_f32_bits_or_nan(ip32[i], ref32[i], "exp_f32_in_place");
                }

                ip32.copy_from_slice(s32);
                scalar::map_f32_into(s32, &mut ref32, Expm1F32Op);
                expm1_f32_into(s32, &mut got32).unwrap();
                expm1_f32_in_place(&mut ip32);
                for i in 0..n {
                    assert_f32_bits_or_nan(got32[i], ref32[i], "expm1_f32_into");
                    assert_f32_bits_or_nan(ip32[i], ref32[i], "expm1_f32_in_place");
                }

                ip32.copy_from_slice(s32);
                scalar::map_f32_into(s32, &mut ref32, LnF32Op);
                ln_f32_into(s32, &mut got32).unwrap();
                ln_f32_in_place(&mut ip32);
                for i in 0..n {
                    assert_f32_bits_or_nan(got32[i], ref32[i], "ln_f32_into");
                    assert_f32_bits_or_nan(ip32[i], ref32[i], "ln_f32_in_place");
                }

                ip32.copy_from_slice(s32);
                scalar::map_f32_into(s32, &mut ref32, Log1pF32Op);
                log1p_f32_into(s32, &mut got32).unwrap();
                log1p_f32_in_place(&mut ip32);
                for i in 0..n {
                    assert_f32_bits_or_nan(got32[i], ref32[i], "log1p_f32_into");
                    assert_f32_bits_or_nan(ip32[i], ref32[i], "log1p_f32_in_place");
                }

                ip32.copy_from_slice(s32);
                scalar::map_f32_into(s32, &mut ref32, SqrtF32Op);
                sqrt_f32_into(s32, &mut got32).unwrap();
                sqrt_f32_in_place(&mut ip32);
                for i in 0..n {
                    assert_f32_bits_or_nan(got32[i], ref32[i], "sqrt_f32_into");
                    assert_f32_bits_or_nan(ip32[i], ref32[i], "sqrt_f32_in_place");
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
        let mut g64 = vec![0.0_f64; n];
        let mut ip64 = vec![0.0_f64; n];
        let mut r32 = vec![0.0_f32; n];
        let mut g32 = vec![0.0_f32; n];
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
            check_avx2_f32!(ExpF32Op, "exp_f32");
            check_avx2_f32!(Expm1F32Op, "expm1_f32");
            check_avx2_f32!(LnF32Op, "ln_f32");
            check_avx2_f32!(Log1pF32Op, "log1p_f32");
            check_avx2_f32!(SqrtF32Op, "sqrt_f32");
        }

        if crate::simd::x86_avx512::has_avx512() {
            check_avx512_f64!(ExpF64Op, "exp_f64");
            check_avx512_f64!(Expm1F64Op, "expm1_f64");
            check_avx512_f64!(LnF64Op, "ln_f64");
            check_avx512_f64!(Log1pF64Op, "log1p_f64");
            check_avx512_f64!(SqrtF64Op, "sqrt_f64");
            check_avx512_f32!(ExpF32Op, "exp_f32");
            check_avx512_f32!(Expm1F32Op, "expm1_f32");
            check_avx512_f32!(LnF32Op, "ln_f32");
            check_avx512_f32!(Log1pF32Op, "log1p_f32");
            check_avx512_f32!(SqrtF32Op, "sqrt_f32");
        }
    }

    #[test]
    fn algebraic_roundtrip_identities() {
        let xs64 = [-10.0_f64, -1.0, -1e-8, 0.0, 1e-8, 0.5, 1.0, 10.0, 50.0];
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
    }
}
