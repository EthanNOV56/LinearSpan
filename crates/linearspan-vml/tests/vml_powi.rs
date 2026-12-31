//! Comprehensive IEEE-754 edge-case, extreme-scale negative-exponent rescue,
//! unaligned slice tail, and `0`-ULP SIMD-vs-scalar parity tests for `powi*`.

#![forbid(unsafe_code)]

use linearspan_vml::{
    VmlError, powi_f32, powi_f64, powi_scalar_f32_in_place, powi_scalar_f32_into,
    powi_scalar_f64_in_place, powi_scalar_f64_into,
};

const QNAN_F64: f64 = f64::from_bits(0x7ff8_0000_0000_0042);
const SNAN_F64: f64 = f64::from_bits(0x7ff0_0000_0000_0001);
const QNAN_F32: f32 = f32::from_bits(0x7fc0_0042);
const SNAN_F32: f32 = f32::from_bits(0x7f80_0001);

const TEST_EXPS: [i32; 16] = [
    i32::MIN,
    -1000,
    -17,
    -4,
    -3,
    -2,
    -1,
    0,
    1,
    2,
    3,
    4,
    5,
    17,
    1000,
    i32::MAX,
];

fn assert_f64_bits_or_nan(got: f64, expected: f64, ctx: &str) {
    if expected.is_nan() {
        assert!(got.is_nan(), "{ctx}: expected NaN, got {got:?}");
        #[cfg(not(miri))]
        assert_ne!(
            got.to_bits() & (1_u64 << 51),
            0,
            "{ctx}: expected quiet NaN"
        );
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
        #[cfg(not(miri))]
        assert_ne!(
            got.to_bits() & (1_u32 << 22),
            0,
            "{ctx}: expected quiet NaN"
        );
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

fn special_f64_bases() -> [f64; 26] {
    [
        0.0,
        -0.0,
        f64::from_bits(1),
        -f64::from_bits(1),
        f64::from_bits(0x000f_ffff_ffff_ffff),
        f64::MIN_POSITIVE,
        -f64::MIN_POSITIVE,
        1e-200,
        -1e-200,
        1e-160,
        -1e-160,
        1e-154,
        f64::from_bits(0x1ff0_0000_0000_0001), // (1 + 2^-52) * 2^-512
        0.5,
        -0.5,
        1.0,
        -1.0,
        1.5,
        -1.5,
        2.0,
        -2.0,
        1e155,
        1e200,
        f64::INFINITY,
        f64::NEG_INFINITY,
        QNAN_F64,
    ]
}

fn special_f32_bases() -> [f32; 26] {
    [
        0.0,
        -0.0,
        f32::from_bits(1),
        -f32::from_bits(1),
        f32::from_bits(0x007f_ffff),
        f32::MIN_POSITIVE,
        -f32::MIN_POSITIVE,
        1e-25,
        -1e-25,
        1e-20,
        -1e-20,
        1e-19,
        f32::from_bits(0x1f80_0001), // (1 + 2^-23) * 2^-64
        0.5,
        -0.5,
        1.0,
        -1.0,
        1.5,
        -1.5,
        2.0,
        -2.0,
        1e20,
        1e25,
        f32::INFINITY,
        f32::NEG_INFINITY,
        QNAN_F32,
    ]
}

#[test]
fn powi_special_values_and_exponents_f64() {
    let all_bases = [
        0.0_f64,
        -0.0,
        f64::from_bits(1),
        -f64::from_bits(1),
        1.0,
        -1.0,
        f64::MAX,
        -f64::MAX,
        f64::INFINITY,
        f64::NEG_INFINITY,
        QNAN_F64,
        SNAN_F64,
    ];

    // exp == 0 always returns +1.0 (even for +-0.0, +-Inf, qNaN, sNaN).
    for &x in &all_bases {
        assert_eq!(powi_f64(x, 0).to_bits(), 1.0_f64.to_bits());
    }

    // exp == 1 preserves exact bits for non-sNaN and quiets sNaN.
    for &x in &all_bases {
        let g = powi_f64(x, 1);
        if x.is_nan() {
            assert_f64_bits_or_nan(g, f64::NAN, "powi_f64(NaN, 1)");
        } else {
            assert_eq!(g.to_bits(), x.to_bits());
        }
    }

    for &exp in &TEST_EXPS {
        if exp == 0 {
            continue;
        }
        let odd = (exp.unsigned_abs() & 1) == 1;
        assert_eq!(powi_f64(1.0, exp).to_bits(), 1.0_f64.to_bits());
        assert_eq!(
            powi_f64(-1.0, exp).to_bits(),
            if odd { -1.0_f64 } else { 1.0_f64 }.to_bits()
        );
        if exp > 0 {
            assert_eq!(powi_f64(0.0, exp).to_bits(), 0.0_f64.to_bits());
            assert_eq!(
                powi_f64(-0.0, exp).to_bits(),
                if odd { -0.0_f64 } else { 0.0_f64 }.to_bits()
            );
            assert_eq!(powi_f64(f64::INFINITY, exp), f64::INFINITY);
            assert_eq!(
                powi_f64(f64::NEG_INFINITY, exp),
                if odd {
                    f64::NEG_INFINITY
                } else {
                    f64::INFINITY
                }
            );
        } else {
            assert_eq!(powi_f64(0.0, exp), f64::INFINITY);
            assert_eq!(
                powi_f64(-0.0, exp),
                if odd {
                    f64::NEG_INFINITY
                } else {
                    f64::INFINITY
                }
            );
            assert_eq!(powi_f64(f64::INFINITY, exp).to_bits(), 0.0_f64.to_bits());
            assert_eq!(
                powi_f64(f64::NEG_INFINITY, exp).to_bits(),
                if odd { -0.0_f64 } else { 0.0_f64 }.to_bits()
            );
        }
        assert_f64_bits_or_nan(powi_f64(QNAN_F64, exp), f64::NAN, "qNaN");
        assert_f64_bits_or_nan(powi_f64(SNAN_F64, exp), f64::NAN, "sNaN");
    }
}

#[test]
fn powi_special_values_and_exponents_f32() {
    let all_bases = [
        0.0_f32,
        -0.0,
        f32::from_bits(1),
        -f32::from_bits(1),
        1.0,
        -1.0,
        f32::MAX,
        -f32::MAX,
        f32::INFINITY,
        f32::NEG_INFINITY,
        QNAN_F32,
        SNAN_F32,
    ];

    for &x in &all_bases {
        assert_eq!(powi_f32(x, 0).to_bits(), 1.0_f32.to_bits());
    }

    for &x in &all_bases {
        let g = powi_f32(x, 1);
        if x.is_nan() {
            assert_f32_bits_or_nan(g, f32::NAN, "powi_f32(NaN, 1)");
        } else {
            assert_eq!(g.to_bits(), x.to_bits());
        }
    }

    for &exp in &TEST_EXPS {
        if exp == 0 {
            continue;
        }
        let odd = (exp.unsigned_abs() & 1) == 1;
        assert_eq!(powi_f32(1.0, exp).to_bits(), 1.0_f32.to_bits());
        assert_eq!(
            powi_f32(-1.0, exp).to_bits(),
            if odd { -1.0_f32 } else { 1.0_f32 }.to_bits()
        );
        if exp > 0 {
            assert_eq!(powi_f32(0.0, exp).to_bits(), 0.0_f32.to_bits());
            assert_eq!(
                powi_f32(-0.0, exp).to_bits(),
                if odd { -0.0_f32 } else { 0.0_f32 }.to_bits()
            );
            assert_eq!(powi_f32(f32::INFINITY, exp), f32::INFINITY);
            assert_eq!(
                powi_f32(f32::NEG_INFINITY, exp),
                if odd {
                    f32::NEG_INFINITY
                } else {
                    f32::INFINITY
                }
            );
        } else {
            assert_eq!(powi_f32(0.0, exp), f32::INFINITY);
            assert_eq!(
                powi_f32(-0.0, exp),
                if odd {
                    f32::NEG_INFINITY
                } else {
                    f32::INFINITY
                }
            );
            assert_eq!(powi_f32(f32::INFINITY, exp).to_bits(), 0.0_f32.to_bits());
            assert_eq!(
                powi_f32(f32::NEG_INFINITY, exp).to_bits(),
                if odd { -0.0_f32 } else { 0.0_f32 }.to_bits()
            );
        }
        assert_f32_bits_or_nan(powi_f32(QNAN_F32, exp), f32::NAN, "qNaN f32");
        assert_f32_bits_or_nan(powi_f32(SNAN_F32, exp), f32::NAN, "sNaN f32");
    }
}

#[test]
fn powi_extreme_scale_negative_exponent_rescue() {
    // Subnormal exact powers rescued where naive `1 / x^n` spuriously underflows to 0.0.
    assert_eq!(powi_f64(2.0, -1074).to_bits(), 0x0000_0000_0000_0001);
    assert_eq!(powi_f64(-2.0, -1073).to_bits(), 0x8000_0000_0000_0002);
    assert_eq!(powi_f64(-2.0, i32::MIN + 1).to_bits(), (-0.0_f64).to_bits());
    assert_eq!(powi_f64(-2.0, i32::MIN).to_bits(), 0.0_f64.to_bits());
    assert_eq!(powi_f32(2.0, -149).to_bits(), 0x0000_0001);
    assert_eq!(powi_f32(-2.0, -149).to_bits(), 0x8000_0001);

    // Extreme negative-square rescue cases:
    // 1. Subnormal intermediate `x * x` rescued to exact finite normal (vs naive +Inf).
    let tiny64 = f64::from_bits(0x1ff0_0000_0000_0001); // (1 + 2^-52) * 2^-512
    assert_eq!(powi_f64(tiny64, -2).to_bits(), 0x7fef_ffff_ffff_fffc);
    let tiny32 = f32::from_bits(0x1f80_0001); // (1 + 2^-23) * 2^-64
    assert_eq!(powi_f32(tiny32, -2).to_bits(), 0x7f7f_fffc);

    // 2. Overflowing `x * x` rescued to accurate non-zero subnormal (vs naive +0.0).
    let big64 = f64::from_bits(0x5ff8_0000_0000_0000); // 1.5 * 2^512
    let r_big64 = powi_f64(big64, -2);
    assert!(r_big64 > 0.0 && r_big64 < f64::MIN_POSITIVE);
    let r_155 = powi_f64(1e155, -2);
    assert!(r_155 > 0.0 && r_155 < f64::MIN_POSITIVE);
    let big32 = f32::from_bits(0x5fc0_0000); // 1.5 * 2^64
    let r_big32 = powi_f32(big32, -2);
    assert!(r_big32 > 0.0 && r_big32 < f32::MIN_POSITIVE);

    // 3. Genuine overflow and underflow at extreme scales (`1e-200`, `1e-160`, `1e200`).
    assert_eq!(powi_f64(1e-200, -2), f64::INFINITY);
    assert_eq!(powi_f64(1e-160, -2), f64::INFINITY);
    assert_eq!(powi_f64(1e200, -2).to_bits(), 0.0_f64.to_bits());
    assert_eq!(powi_f64(-1e200, -3).to_bits(), (-0.0_f64).to_bits());
    let r_154 = powi_f64(1e-154, -2);
    assert!(r_154.is_finite() && (r_154 - 1e308).abs() / 1e308 < 1e-14);
}

#[test]
fn powi_slice_zero_ulp_parity_all_tails_and_alignments() {
    let base64 = special_f64_bases();
    let base32 = special_f32_bases();
    let lengths: Vec<usize> = if cfg!(miri) {
        vec![0, 1, 2, 3, 4, 7, 8, 15, 16, 17, 33]
    } else {
        (0..=67).collect()
    };
    let offsets: &[usize] = if cfg!(miri) {
        &[0, 1, 3]
    } else {
        &[0, 1, 2, 3, 7]
    };

    let total = 67 + 8;
    let mut full64 = Vec::with_capacity(total);
    let mut full32 = Vec::with_capacity(total);
    for i in 0..total {
        full64.push(if i == 11 {
            SNAN_F64
        } else {
            base64[i % base64.len()]
        });
        full32.push(if i == 11 {
            SNAN_F32
        } else {
            base32[i % base32.len()]
        });
    }

    for &exp in &TEST_EXPS {
        for &off in offsets {
            for &n in &lengths {
                let s64 = &full64[off..off + n];
                let mut dst64 = vec![0.0_f64; n];
                let mut ip64 = s64.to_vec();
                assert_eq!(powi_scalar_f64_into(s64, exp, &mut dst64), Ok(()));
                powi_scalar_f64_in_place(&mut ip64, exp);
                for i in 0..n {
                    let expected = powi_f64(s64[i], exp);
                    assert_f64_bits_or_nan(dst64[i], expected, "powi_scalar_f64_into");
                    assert_f64_bits_or_nan(ip64[i], expected, "powi_scalar_f64_in_place");
                }

                let s32 = &full32[off..off + n];
                let mut dst32 = vec![0.0_f32; n];
                let mut ip32 = s32.to_vec();
                assert_eq!(powi_scalar_f32_into(s32, exp, &mut dst32), Ok(()));
                powi_scalar_f32_in_place(&mut ip32, exp);
                for i in 0..n {
                    let expected = powi_f32(s32[i], exp);
                    assert_f32_bits_or_nan(dst32[i], expected, "powi_scalar_f32_into");
                    assert_f32_bits_or_nan(ip32[i], expected, "powi_scalar_f32_in_place");
                }
            }
        }
    }
}

#[test]
fn powi_length_mismatch_fails_closed() {
    let base64 = [1.0_f64, 2.0, 3.0];
    let mut dst64 = [42.0_f64, -7.0];
    let orig64 = dst64;
    for exp in [-2, 0, 1, 2, 5] {
        assert_eq!(
            powi_scalar_f64_into(&base64, exp, &mut dst64),
            Err(VmlError::LengthMismatch {
                src_len: 3,
                dst_len: 2,
            })
        );
        assert_eq!(dst64, orig64);
    }

    let base32 = [1.0_f32, 2.0];
    let mut dst32 = [9.0_f32, 8.0, 7.0];
    let orig32 = dst32;
    for exp in [-2, 0, 1, 2, 5] {
        assert_eq!(
            powi_scalar_f32_into(&base32, exp, &mut dst32),
            Err(VmlError::LengthMismatch {
                src_len: 2,
                dst_len: 3,
            })
        );
        assert_eq!(dst32, orig32);
    }
}
