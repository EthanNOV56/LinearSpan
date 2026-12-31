//! Exhaustive (`4,294,967,296` bit patterns in `--release`) and dense/boundary (in debug & Miri)
//! `f32` ULP oracle verification against `f64` (`29` guard bits for `24`-bit `f32`).
//!
//! Verifies all Phase-1 and Phase-3 unary/dual `f32` functions (`exp`, `expm1`, `ln`, `log1p`,
//! `sqrt`, `sin`, `cos`, `sincos`, `tanh`, `erf`, `erfc`) plus strided/boundary `pow`:
//! - `exp`, `expm1`, `ln`, `log1p`, `sin`, `cos`, `sincos`, `tanh`, `erf`, `erfc`: strictly
//!   `< 1.0 ULP` across every finite input.
//! - `sincos`: exact `0`-ULP bitwise parity with `(sin_f32_into, cos_f32_into)`.
//! - `sqrt`: exact `0.0 ULP` bitwise parity with `(f64::from(x).sqrt() as f32)`.
//! - Exact IEEE-754 special-value, signed-zero (`-0.0`), overflow/underflow/subnormal transition,
//!   and `NaN` propagation behavior.

use linearspan_vml::{
    cos_f32_into, erf_f32_into, erfc_f32_into, exp_f32_into, expm1_f32_into, ln_f32_into,
    log1p_f32_into, pow_f32_into, pow_scalar_f32_into, sin_f32_into, sincos_f32_into,
    sqrt_f32_into, tanh_f32_into,
};
#[cfg(not(miri))]
use linearspan_vml::{erf_f64_into, erfc_f64_into};

#[cfg(not(miri))]
const CHUNK: usize = 4096;
#[cfg(not(miri))]
const EXP_F32_MAX: f32 = f32::from_bits(0x42b1_7217);
#[cfg(not(miri))]
const EXP_F32_MIN: f32 = f32::from_bits(0xc2cf_f1b4);
#[cfg(not(miri))]
const EXPM1_F32_SAT: f32 = f32::from_bits(0xc18a_a122);
#[cfg(not(miri))]
const TANH_F32_SAT_GT: f32 = f32::from_bits(0x4110_2cb3);
#[cfg(not(miri))]
const ERF_F32_SAT_GT: f32 = f32::from_bits(0x407a_d444);
#[cfg(not(miri))]
const ERFC_F32_NEG_SAT_GT: f32 = f32::from_bits(0x4075_47ca);
#[cfg(not(miri))]
const ERFC_F32_ZERO_GT: f32 = f32::from_bits(0x4120_ddfb);

#[cfg(not(miri))]
struct VerifyScratch {
    dst: Vec<f32>,
    dst_b: Vec<f32>,
    sc_s: Vec<f32>,
    sc_c: Vec<f32>,
    src64: Vec<f64>,
    ref64: Vec<f64>,
}

#[cfg(not(miri))]
impl VerifyScratch {
    fn new(len: usize) -> Self {
        Self {
            dst: vec![0.0_f32; len],
            dst_b: vec![0.0_f32; len],
            sc_s: vec![0.0_f32; len],
            sc_c: vec![0.0_f32; len],
            src64: vec![0.0_f64; len],
            ref64: vec![0.0_f64; len],
        }
    }
}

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
fn verify_chunk(src: &[f32], scratch: &mut VerifyScratch) {
    let n = src.len();
    let dst = &mut scratch.dst[..n];

    assert_eq!(exp_f32_into(src, dst), Ok(()));
    for (&x, &y) in src.iter().zip(dst.iter()) {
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

    assert_eq!(expm1_f32_into(src, dst), Ok(()));
    for (&x, &y) in src.iter().zip(dst.iter()) {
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

    assert_eq!(ln_f32_into(src, dst), Ok(()));
    for (&x, &y) in src.iter().zip(dst.iter()) {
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

    assert_eq!(log1p_f32_into(src, dst), Ok(()));
    for (&x, &y) in src.iter().zip(dst.iter()) {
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

    assert_eq!(sqrt_f32_into(src, dst), Ok(()));
    for (&x, &y) in src.iter().zip(dst.iter()) {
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

    let dst_cos = &mut scratch.dst_b[..n];
    let sc_s = &mut scratch.sc_s[..n];
    let sc_c = &mut scratch.sc_c[..n];
    assert_eq!(sin_f32_into(src, dst), Ok(()));
    assert_eq!(cos_f32_into(src, dst_cos), Ok(()));
    assert_eq!(sincos_f32_into(src, sc_s, sc_c), Ok(()));
    for i in 0..n {
        let x = src[i];
        let s = dst[i];
        let c = dst_cos[i];
        if s.is_nan() {
            assert!(sc_s[i].is_nan(), "sincos_f32 sin NaN mismatch on {x:?}");
        } else {
            assert_eq!(
                sc_s[i].to_bits(),
                s.to_bits(),
                "sincos_f32 sin != sin_f32 on 0x{:08x}",
                x.to_bits()
            );
        }
        if c.is_nan() {
            assert!(sc_c[i].is_nan(), "sincos_f32 cos NaN mismatch on {x:?}");
        } else {
            assert_eq!(
                sc_c[i].to_bits(),
                c.to_bits(),
                "sincos_f32 cos != cos_f32 on 0x{:08x}",
                x.to_bits()
            );
        }

        if !x.is_finite() {
            assert!(s.is_nan(), "sin_f32({x:?}) expected NaN, got {s:?}");
            assert!(c.is_nan(), "cos_f32({x:?}) expected NaN, got {c:?}");
        } else if x == 0.0 {
            assert_eq!(s.to_bits(), x.to_bits(), "sin_f32(±0.0) sign");
            assert_eq!(c.to_bits(), 1.0_f32.to_bits(), "cos_f32(±0.0)");
        } else {
            let (ref_s, ref_c) = f64::from(x).sin_cos();
            let ulp_s = ulp_f32_vs_f64(s, ref_s);
            let ulp_c = ulp_f32_vs_f64(c, ref_c);
            assert!(
                ulp_s < 1.0,
                "sin_f32(0x{:08x} = {x:?}): got {s:?}, ref64 {ref_s:?}, ulp {ulp_s}",
                x.to_bits()
            );
            assert!(
                ulp_c < 1.0,
                "cos_f32(0x{:08x} = {x:?}): got {c:?}, ref64 {ref_c:?}, ulp {ulp_c}",
                x.to_bits()
            );
        }
    }

    assert_eq!(tanh_f32_into(src, dst), Ok(()));
    for (&x, &y) in src.iter().zip(dst.iter()) {
        if x.is_nan() {
            assert!(y.is_nan(), "tanh_f32(NaN 0x{:08x}) = {y:?}", x.to_bits());
        } else if x == 0.0 {
            assert_eq!(y.to_bits(), x.to_bits(), "tanh_f32(±0.0) sign");
        } else if x.abs() > TANH_F32_SAT_GT {
            assert_eq!(
                y.to_bits(),
                1.0_f32.copysign(x).to_bits(),
                "tanh_f32({x:?}) saturation"
            );
        } else {
            let ref64 = f64::from(x).tanh();
            let ulp = ulp_f32_vs_f64(y, ref64);
            assert!(
                ulp < 1.0,
                "tanh_f32(0x{:08x} = {x:?}): got {y:?}, ref64 {ref64:?}, ulp {ulp}",
                x.to_bits()
            );
        }
    }

    // Rust 1.89 MSRV `std` has no `f64::erf`/`f64::erfc`; use our 53-bit `f64` kernels
    // (certified `< 0.74` `f64`-ULP against 540-digit Decimal & SciPy) as the `ref64` oracle.
    let src64 = &mut scratch.src64[..n];
    let ref64 = &mut scratch.ref64[..n];
    let needs_erf_oracle = src
        .iter()
        .any(|&x| x.is_finite() && x != 0.0 && x.abs() <= ERF_F32_SAT_GT);
    let needs_erfc_oracle = src.iter().any(|&x| {
        x.is_finite() && x != 0.0 && (-ERFC_F32_NEG_SAT_GT..=ERFC_F32_ZERO_GT).contains(&x)
    });
    if needs_erf_oracle || needs_erfc_oracle {
        for (dst64, &x) in src64.iter_mut().zip(src.iter()) {
            *dst64 = f64::from(x);
        }
    }

    assert_eq!(erf_f32_into(src, dst), Ok(()));
    if needs_erf_oracle {
        assert_eq!(erf_f64_into(src64, ref64), Ok(()));
    }
    for i in 0..n {
        let x = src[i];
        let y = dst[i];
        if x.is_nan() {
            assert!(y.is_nan(), "erf_f32(NaN 0x{:08x}) = {y:?}", x.to_bits());
        } else if x == 0.0 {
            assert_eq!(y.to_bits(), x.to_bits(), "erf_f32(±0.0) sign");
        } else if x.abs() > ERF_F32_SAT_GT {
            assert_eq!(
                y.to_bits(),
                1.0_f32.copysign(x).to_bits(),
                "erf_f32({x:?}) saturation"
            );
        } else {
            let ulp = ulp_f32_vs_f64(y, ref64[i]);
            assert!(
                ulp < 1.0,
                "erf_f32(0x{:08x} = {x:?}): got {y:?}, ref64 {:?}, ulp {ulp}",
                x.to_bits(),
                ref64[i]
            );
        }
    }

    assert_eq!(erfc_f32_into(src, dst), Ok(()));
    if needs_erfc_oracle {
        assert_eq!(erfc_f64_into(src64, ref64), Ok(()));
    }
    for i in 0..n {
        let x = src[i];
        let y = dst[i];
        if x.is_nan() {
            assert!(y.is_nan(), "erfc_f32(NaN 0x{:08x}) = {y:?}", x.to_bits());
        } else if x == 0.0 {
            assert_eq!(y.to_bits(), 1.0_f32.to_bits(), "erfc_f32(±0.0)");
        } else if x < -ERFC_F32_NEG_SAT_GT {
            assert_eq!(y.to_bits(), 2.0_f32.to_bits(), "erfc_f32({x:?}) neg sat");
        } else if x > ERFC_F32_ZERO_GT {
            assert_eq!(y.to_bits(), 0, "erfc_f32({x:?}) underflow to +0.0");
        } else {
            let ulp = ulp_f32_vs_f64(y, ref64[i]);
            assert!(
                ulp < 1.0,
                "erfc_f32(0x{:08x} = {x:?}): got {y:?}, ref64 {:?}, ulp {ulp}",
                x.to_bits(),
                ref64[i]
            );
        }
    }
}

#[cfg(all(not(miri), not(debug_assertions)))]
#[test]
fn exhaustive_all_4_billion_f32_bit_patterns() {
    let total_chunks: u64 = (1_u64 << 32) / (CHUNK as u64);
    let threads = std::thread::available_parallelism()
        .map(usize::from)
        .unwrap_or(1)
        .min(16);
    let chunks_per_thread = total_chunks.div_ceil(threads as u64);

    std::thread::scope(|scope| {
        for tid in 0..threads {
            let start = (tid as u64) * chunks_per_thread;
            let end = (start + chunks_per_thread).min(total_chunks);
            if start >= end {
                break;
            }
            scope.spawn(move || {
                let mut src = vec![0.0_f32; CHUNK];
                let mut scratch = VerifyScratch::new(CHUNK);
                for chunk_idx in start..end {
                    let base = (chunk_idx * (CHUNK as u64)) as u32;
                    for (i, slot) in src.iter_mut().enumerate() {
                        *slot = f32::from_bits(base + (i as u32));
                    }
                    verify_chunk(&src, &mut scratch);
                }
            });
        }
    });
}

#[cfg(any(miri, debug_assertions))]
#[test]
fn f32_boundary_neighborhoods_and_strided_sweep() {
    let anchors: &[u32] = &[
        0x0000_0000, // +0.0 & smallest positive subnormals
        0x0080_0000, // MIN_POSITIVE
        0x3e80_0000, // 0.25 (tanh small-band cutoff)
        0x3ef0_0000, // 0.46875 (erf/erfc small-band cutoff)
        0x3f35_04f3, // sqrt(2)/2
        0x3f80_0000, // 1.0
        0x3fb5_04f3, // sqrt(2)
        0x3fc9_0fdb, // pi/2
        0x4010_0000, // 2.25 (erf/erfc tail split)
        0x4049_0fdb, // pi
        0x4075_47ca, // ERFC_F32_NEG_SAT_GT magnitude
        0x407a_d444, // ERF_F32_SAT_GT
        0x4110_2cb3, // TANH_F32_SAT_GT
        0x4112_0000, // 9.125 (erfc subnormal-tail onset)
        0x4120_ddfb, // ERFC_F32_ZERO_GT (erfc subnormal underflow)
        0x42b1_7217, // EXP_F32_MAX
        0x4700_0000, // 32_768.0 (trig fast / Payne-Hanek boundary)
        0x4b80_0000, // 2^24 (log1p giant-x guard)
        0x7f7f_ffff, // f32::MAX / +Inf / NaN boundary
        0x8000_0000, // -0.0 & negative subnormals
        0xbf80_0000, // -1.0 (log1p pole)
        0xc075_47ca, // -ERFC_F32_NEG_SAT_GT
        0xc07a_d444, // -ERF_F32_SAT_GT
        0xc110_2cb3, // -TANH_F32_SAT_GT
        0xc18a_a122, // EXPM1_F32_SAT
        0xc2ae_ac50, // exp subnormal onset
        0xc2cf_f1b4, // EXP_F32_MIN
        0xff80_0000, // -Inf / -NaN boundary
    ];

    let radius: u32 = if cfg!(miri) { 4 } else { 256 };
    let mut samples = Vec::new();
    for &anchor in anchors {
        let lo = anchor.saturating_sub(radius);
        let hi = anchor.saturating_add(radius);
        for bits in lo..=hi {
            samples.push(f32::from_bits(bits));
        }
    }

    // Strided sweep across the entire 32-bit IEEE-754 space (excluding Miri where FFI libm
    // calls in `f64::exp_m1` / `f64::ln_1p` / `f64::sin_cos` / `f64::tanh` are avoided).
    #[cfg(not(miri))]
    {
        let stride: u64 = 4099;
        let mut bits: u64 = 0;
        while bits <= u64::from(u32::MAX) {
            samples.push(f32::from_bits(bits as u32));
            bits += stride;
        }
        let mut scratch = VerifyScratch::new(CHUNK);
        for chunk in samples.chunks(CHUNK) {
            verify_chunk(chunk, &mut scratch);
        }
    }

    #[cfg(miri)]
    {
        let mut dst = vec![0.0_f32; samples.len()];
        let mut dst_cos = vec![0.0_f32; samples.len()];
        let mut sc_s = vec![0.0_f32; samples.len()];
        let mut sc_c = vec![0.0_f32; samples.len()];
        assert_eq!(exp_f32_into(&samples, &mut dst), Ok(()));
        assert_eq!(expm1_f32_into(&samples, &mut dst), Ok(()));
        assert_eq!(ln_f32_into(&samples, &mut dst), Ok(()));
        assert_eq!(log1p_f32_into(&samples, &mut dst), Ok(()));
        assert_eq!(sqrt_f32_into(&samples, &mut dst), Ok(()));
        assert_eq!(sin_f32_into(&samples, &mut dst), Ok(()));
        assert_eq!(cos_f32_into(&samples, &mut dst_cos), Ok(()));
        assert_eq!(sincos_f32_into(&samples, &mut sc_s, &mut sc_c), Ok(()));
        for i in 0..samples.len() {
            if dst[i].is_nan() {
                assert!(sc_s[i].is_nan());
            } else {
                assert_eq!(sc_s[i].to_bits(), dst[i].to_bits());
            }
            if dst_cos[i].is_nan() {
                assert!(sc_c[i].is_nan());
            } else {
                assert_eq!(sc_c[i].to_bits(), dst_cos[i].to_bits());
            }
        }
        assert_eq!(tanh_f32_into(&samples, &mut dst), Ok(()));
        assert_eq!(erf_f32_into(&samples, &mut dst), Ok(()));
        assert_eq!(erfc_f32_into(&samples, &mut dst), Ok(()));
    }
}

#[test]
fn pow_f32_strided_and_boundary_oracle_under_one_ulp() {
    let exponents: &[f32] = &[
        0.0, -0.0, 1.0, 2.0, -1.0, 0.5, -0.5, 1.5, -2.3, 3.0, -3.0, 0.125, 10.0, -10.0, 127.0,
        -127.0,
    ];

    let anchors: &[u32] = &[
        0x0000_0000, // +0.0 & smallest positive subnormals
        0x0080_0000, // MIN_POSITIVE
        0x3f00_0000, // 0.5
        0x3f80_0000, // 1.0
        0x4000_0000, // 2.0
        0x7f7f_ffff, // f32::MAX / +Inf / NaN boundary
        0x8000_0000, // -0.0
        0xbf80_0000, // -1.0
        0xc000_0000, // -2.0
    ];

    let radius: u32 = if cfg!(miri) { 2 } else { 64 };
    let mut bases = Vec::new();
    for &anchor in anchors {
        let lo = anchor.saturating_sub(radius);
        let hi = anchor.saturating_add(radius);
        for bits in lo..=hi {
            bases.push(f32::from_bits(bits));
        }
    }

    #[cfg(not(miri))]
    {
        // Strided sweep across positive and negative binary32 bit patterns (brisk in release & debug).
        let stride: u64 = if cfg!(debug_assertions) {
            262_147
        } else {
            65_537
        };
        let mut bits: u64 = 0;
        while bits <= u64::from(u32::MAX) {
            bases.push(f32::from_bits(bits as u32));
            bits += stride;
        }
    }

    let n = bases.len();
    let mut tier1 = vec![0.0_f32; n];
    let mut tier2 = vec![0.0_f32; n];

    for &e in exponents {
        let exp_slice = vec![e; n];
        assert_eq!(pow_f32_into(&bases, &exp_slice, &mut tier1), Ok(()));
        assert_eq!(pow_scalar_f32_into(&bases, e, &mut tier2), Ok(()));

        for ((&x, &g1), &g2) in bases.iter().zip(&tier1).zip(&tier2) {
            // Tier-1 == Tier-2 mechanical 0-ULP identity.
            if g1.is_nan() {
                assert!(g2.is_nan(), "pow_f32({x:?}, {e:?}) tier2 mismatch");
            } else {
                assert_eq!(
                    g1.to_bits(),
                    g2.to_bits(),
                    "pow_f32({x:?}, {e:?}) tier1!=tier2: 0x{:08x} vs 0x{:08x}",
                    g1.to_bits(),
                    g2.to_bits()
                );
            }

            #[cfg(not(miri))]
            {
                if e == 0.0 || x == 1.0 {
                    assert_eq!(g1.to_bits(), 1.0_f32.to_bits());
                } else if x.is_nan() {
                    assert!(g1.is_nan());
                } else if e == 1.0 {
                    assert_eq!(g1.to_bits(), x.to_bits());
                } else if e == 2.0 {
                    assert_eq!(g1.to_bits(), (x * x).to_bits());
                } else if x.is_finite() && x > 0.0 {
                    let ref64 = f64::from(x).powf(f64::from(e));
                    let f32_overflow_thresh = f64::from_bits(0x47ef_ffff_f000_0000); // (2 - 2^-24) * 2^127
                    let f32_max_ulp = f64::from_bits(0x4670_0000_0000_0000); // 2^104
                    let f32_half_min_sub = f64::from_bits(0x3690_0000_0000_0000); // 2^-150
                    if ref64 >= f32_overflow_thresh + f32_max_ulp {
                        assert_eq!(g1, f32::INFINITY, "pow_f32({x:?}, {e:?}) overflow");
                    } else if ref64 >= f32_overflow_thresh - f32_max_ulp {
                        assert!(
                            g1 == f32::INFINITY || g1 == f32::MAX,
                            "pow_f32({x:?}, {e:?}) near overflow: got {g1:?}, ref64 {ref64:?}"
                        );
                    } else if ref64 < f32_half_min_sub * 0.5 {
                        assert_eq!(g1.to_bits(), 0, "pow_f32({x:?}, {e:?}) underflow");
                    } else {
                        let ulp = ulp_f32_vs_f64(g1, ref64);
                        assert!(
                            ulp < 1.0,
                            "pow_f32(0x{:08x}={x:?}, 0x{:08x}={e:?}): got {g1:?}, ref64 {ref64:?}, ulp {ulp}",
                            x.to_bits(),
                            e.to_bits()
                        );
                    }
                }
            }
        }
    }
}
