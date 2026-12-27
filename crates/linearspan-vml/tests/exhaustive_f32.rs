//! Exhaustive (`4,294,967,296` bit patterns in `--release`) and dense/boundary (in debug & Miri)
//! `f32` ULP oracle verification against `f64` (`29` guard bits for `24`-bit `f32`).
//!
//! Verifies all five Phase-1 `f32` functions (`exp`, `expm1`, `ln`, `log1p`, `sqrt`):
//! - `exp`, `expm1`, `ln`, `log1p`: strictly `< 1.0 ULP` across every finite input.
//! - `sqrt`: exact `0.0 ULP` bitwise parity with `(f64::from(x).sqrt() as f32)`.
//! - Exact IEEE-754 special-value, signed-zero (`-0.0`), overflow/underflow transition,
//!   and `NaN` propagation behavior.

use linearspan_vml::{exp_f32_into, expm1_f32_into, ln_f32_into, log1p_f32_into, sqrt_f32_into};

#[cfg(not(miri))]
const CHUNK: usize = 4096;
#[cfg(not(miri))]
const EXP_F32_MAX: f32 = f32::from_bits(0x42b1_7217);
#[cfg(not(miri))]
const EXP_F32_MIN: f32 = f32::from_bits(0xc2cf_f1b4);
#[cfg(not(miri))]
const EXPM1_F32_SAT: f32 = f32::from_bits(0xc18a_a122);

#[cfg(not(miri))]
#[inline]
fn ulp_f32_vs_f64(got: f32, ref64: f64) -> f64 {
    if !got.is_finite() {
        return f64::INFINITY;
    }
    if ref64 == 0.0 {
        return if got == 0.0 { 0.0 } else { f64::INFINITY };
    }
    let abs_ref = ref64.abs();
    let ulp = if abs_ref < f64::from(f32::MIN_POSITIVE) {
        // Binary32 subnormal spacing is `2^-149`.
        f64::from_bits(0x36a0_0000_0000_0000)
    } else {
        let exp_bits = abs_ref.to_bits() & 0x7ff0_0000_0000_0000;
        f64::from_bits(exp_bits - (23_u64 << 52))
    };
    (f64::from(got) - ref64).abs() / ulp
}

#[cfg(not(miri))]
fn verify_chunk(src: &[f32], dst: &mut [f32]) {
    let n = src.len();

    assert_eq!(exp_f32_into(src, &mut dst[..n]), Ok(()));
    for (&x, &y) in src.iter().zip(&dst[..n]) {
        if x.is_nan() {
            assert!(y.is_nan(), "exp_f32(NaN 0x{:08x}) = {y:?}", x.to_bits());
        } else if x > EXP_F32_MAX {
            assert_eq!(y, f32::INFINITY, "exp_f32({x:?}) overflow");
        } else if x < EXP_F32_MIN {
            assert_eq!(y.to_bits(), 0, "exp_f32({x:?}) underflow");
        } else {
            let ref64 = f64::from(x).exp();
            let ulp = ulp_f32_vs_f64(y, ref64);
            assert!(
                ulp < 1.0,
                "exp_f32(0x{:08x} = {x:?}): got {y:?}, ref64 {ref64:?}, ulp {ulp}",
                x.to_bits()
            );
        }
    }

    assert_eq!(expm1_f32_into(src, &mut dst[..n]), Ok(()));
    for (&x, &y) in src.iter().zip(&dst[..n]) {
        if x.is_nan() {
            assert!(y.is_nan(), "expm1_f32(NaN 0x{:08x}) = {y:?}", x.to_bits());
        } else if x == 0.0 {
            assert_eq!(y.to_bits(), x.to_bits(), "expm1_f32(±0.0) sign");
        } else if x > EXP_F32_MAX {
            assert_eq!(y, f32::INFINITY, "expm1_f32({x:?}) overflow");
        } else if x < EXPM1_F32_SAT {
            assert_eq!(y, -1.0_f32, "expm1_f32({x:?}) saturation");
        } else {
            let ref64 = f64::from(x).exp_m1();
            let ulp = ulp_f32_vs_f64(y, ref64);
            assert!(
                ulp < 1.0,
                "expm1_f32(0x{:08x} = {x:?}): got {y:?}, ref64 {ref64:?}, ulp {ulp}",
                x.to_bits()
            );
        }
    }

    assert_eq!(ln_f32_into(src, &mut dst[..n]), Ok(()));
    for (&x, &y) in src.iter().zip(&dst[..n]) {
        if x.is_nan() || x < 0.0 {
            assert!(y.is_nan(), "ln_f32({x:?}) expected NaN, got {y:?}");
        } else if x == 0.0 {
            assert_eq!(y, f32::NEG_INFINITY, "ln_f32(±0.0)");
        } else if x == f32::INFINITY {
            assert_eq!(y, f32::INFINITY, "ln_f32(+Inf)");
        } else if x == 1.0 {
            assert_eq!(y.to_bits(), 0, "ln_f32(1.0) must be +0.0");
        } else {
            let ref64 = f64::from(x).ln();
            let ulp = ulp_f32_vs_f64(y, ref64);
            assert!(
                ulp < 1.0,
                "ln_f32(0x{:08x} = {x:?}): got {y:?}, ref64 {ref64:?}, ulp {ulp}",
                x.to_bits()
            );
        }
    }

    assert_eq!(log1p_f32_into(src, &mut dst[..n]), Ok(()));
    for (&x, &y) in src.iter().zip(&dst[..n]) {
        if x.is_nan() || x < -1.0 {
            assert!(y.is_nan(), "log1p_f32({x:?}) expected NaN, got {y:?}");
        } else if x == -1.0 {
            assert_eq!(y, f32::NEG_INFINITY, "log1p_f32(-1.0)");
        } else if x == 0.0 {
            assert_eq!(y.to_bits(), x.to_bits(), "log1p_f32(±0.0) sign");
        } else if x == f32::INFINITY {
            assert_eq!(y, f32::INFINITY, "log1p_f32(+Inf)");
        } else {
            let ref64 = f64::from(x).ln_1p();
            let ulp = ulp_f32_vs_f64(y, ref64);
            assert!(
                ulp < 1.0,
                "log1p_f32(0x{:08x} = {x:?}): got {y:?}, ref64 {ref64:?}, ulp {ulp}",
                x.to_bits()
            );
        }
    }

    assert_eq!(sqrt_f32_into(src, &mut dst[..n]), Ok(()));
    for (&x, &y) in src.iter().zip(&dst[..n]) {
        if x.is_nan() || x < 0.0 {
            assert!(y.is_nan(), "sqrt_f32({x:?}) expected NaN, got {y:?}");
        } else {
            let expected = f64::from(x).sqrt() as f32;
            assert_eq!(
                y.to_bits(),
                expected.to_bits(),
                "sqrt_f32(0x{:08x} = {x:?}) must be 0.0 ULP exact",
                x.to_bits()
            );
        }
    }
}

#[cfg(all(not(miri), not(debug_assertions)))]
#[test]
fn exhaustive_all_4_billion_f32_bit_patterns() {
    let mut src = vec![0.0_f32; CHUNK];
    let mut dst = vec![0.0_f32; CHUNK];
    let total_chunks: u64 = (1_u64 << 32) / (CHUNK as u64);

    for chunk_idx in 0..total_chunks {
        let base = (chunk_idx * (CHUNK as u64)) as u32;
        for (i, slot) in src.iter_mut().enumerate() {
            *slot = f32::from_bits(base + (i as u32));
        }
        verify_chunk(&src, &mut dst);
    }
}

#[cfg(any(miri, debug_assertions))]
#[test]
fn f32_boundary_neighborhoods_and_strided_sweep() {
    let anchors: &[u32] = &[
        0x0000_0000, // +0.0 & smallest positive subnormals
        0x0080_0000, // MIN_POSITIVE
        0x3f35_04f3, // sqrt(2)/2
        0x3f80_0000, // 1.0
        0x3fb5_04f3, // sqrt(2)
        0x42b1_7217, // EXP_F32_MAX
        0x4b80_0000, // 2^24 (log1p giant-x guard)
        0x7f7f_ffff, // f32::MAX / +Inf / NaN boundary
        0x8000_0000, // -0.0 & negative subnormals
        0xbf80_0000, // -1.0 (log1p pole)
        0xc18a_a122, // EXPM1_F32_SAT
        0xc2ae_ac50, // exp subnormal onset
        0xc2cf_f1b4, // EXP_F32_MIN
        0xff80_0000, // -Inf / -NaN boundary
    ];

    let radius: u32 = if cfg!(miri) { 8 } else { 256 };
    let mut samples = Vec::new();
    for &anchor in anchors {
        let lo = anchor.saturating_sub(radius);
        let hi = anchor.saturating_add(radius);
        for bits in lo..=hi {
            samples.push(f32::from_bits(bits));
        }
    }

    // Strided sweep across the entire 32-bit IEEE-754 space (excluding Miri where FFI expm1/log1p
    // in `f64::exp_m1` / `f64::ln_1p` is avoided).
    #[cfg(not(miri))]
    {
        let stride: u64 = 4099;
        let mut bits: u64 = 0;
        while bits <= u64::from(u32::MAX) {
            samples.push(f32::from_bits(bits as u32));
            bits += stride;
        }
        let mut dst = vec![0.0_f32; CHUNK];
        for chunk in samples.chunks(CHUNK) {
            verify_chunk(chunk, &mut dst);
        }
    }

    #[cfg(miri)]
    {
        let mut dst = vec![0.0_f32; samples.len()];
        assert_eq!(exp_f32_into(&samples, &mut dst), Ok(()));
        assert_eq!(expm1_f32_into(&samples, &mut dst), Ok(()));
        assert_eq!(ln_f32_into(&samples, &mut dst), Ok(()));
        assert_eq!(log1p_f32_into(&samples, &mut dst), Ok(()));
        assert_eq!(sqrt_f32_into(&samples, &mut dst), Ok(()));
    }
}
