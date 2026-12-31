//! Paired VML benchmarks (`--bench-vml` / `--bench-vml-tsv`) comparing all 56 public
//! `linearspan-vml` functions (`{exp, expm1, ln, log1p, sqrt, pow, pow_scalar, powi_scalar, sin,
//! cos, sincos, tanh, erf, erfc}` x `{f64, f32}` x `{into, in_place}`, `sincos` `into`-only, plus
//! scalar `powi_f64`/`powi_f32`) against Rust scalar `std` (`libm`) and a pure-Rust Sun `fdlibm`
//! scalar `erf`/`erfc` baseline across `n in {16, 64, 256, 257, 4096, 100_000}` with out-of-timer
//! validation and canonical 17-column TSV telemetry.

#![allow(
    clippy::print_stdout,
    reason = "CLI benchmark harness emits human-readable timing tables and TSV rows to stdout"
)]

use std::hint::black_box;

use linearspan_vml::{
    cos_f32_in_place, cos_f32_into, cos_f64_in_place, cos_f64_into, erf_f32_in_place, erf_f32_into,
    erf_f64_in_place, erf_f64_into, erfc_f32_in_place, erfc_f32_into, erfc_f64_in_place,
    erfc_f64_into, exp_f32_in_place, exp_f32_into, exp_f64_in_place, exp_f64_into,
    expm1_f32_in_place, expm1_f32_into, expm1_f64_in_place, expm1_f64_into, ln_f32_in_place,
    ln_f32_into, ln_f64_in_place, ln_f64_into, log1p_f32_in_place, log1p_f32_into,
    log1p_f64_in_place, log1p_f64_into, pow_f32_in_place, pow_f32_into, pow_f64_in_place,
    pow_f64_into, pow_scalar_f32_in_place, pow_scalar_f32_into, pow_scalar_f64_in_place,
    pow_scalar_f64_into, powi_f32, powi_f64, powi_scalar_f32_in_place, powi_scalar_f32_into,
    powi_scalar_f64_in_place, powi_scalar_f64_into, sin_f32_in_place, sin_f32_into,
    sin_f64_in_place, sin_f64_into, sincos_f32_into, sincos_f64_into, sqrt_f32_in_place,
    sqrt_f32_into, sqrt_f64_in_place, sqrt_f64_into, tanh_f32_in_place, tanh_f32_into,
    tanh_f64_in_place, tanh_f64_into,
};

use crate::bench::fmt_time;
use crate::timing::{Timing, pair};

const VML_LENGTHS: &[usize] = &[16, 64, 256, 257, 4096, 100_000];

const VML_TSV_HEADER: &str = concat!(
    "suite\tregime\tthreads_requested\tworkload\tcomparable\tls_median_ns\tls_min_ns\t",
    "baseline_median_ns\tbaseline_min_ns\tbaseline\trole\tbaseline_version\tvalidation\t",
    "warmup_samples\tinner_iters\tls_elapsed_ns\tbaseline_elapsed_ns"
);

#[derive(Clone, Copy)]
struct VmlReporter {
    tsv: bool,
}

impl VmlReporter {
    fn section(self, title: &str) {
        if self.tsv {
            return;
        }
        println!("\n=== {title} ===");
        println!(
            "{:<48} | {:<35} | {:<35} | {:>7} | Baseline",
            "Workload", "linearspan med (min) Gelem/s", "std-libm med (min) Gelem/s", "ref/ls"
        );
        println!("{}", "-".repeat(148));
    }

    fn row(self, label: &str, ls: &Timing, other: &Timing, n: usize, baseline: &str) {
        if self.tsv {
            println!(
                "vml\t11\t1\t{label}\ttrue\t{}\t{}\t{}\t{}\t{baseline}\trequired\t1\tpass\t{}\t{}\t{}\t{}",
                ls.median_ns,
                ls.min_ns,
                other.median_ns,
                other.min_ns,
                other.warmups,
                other.inner,
                ls.raw(),
                other.raw(),
            );
            return;
        }
        let gelem = |t: &Timing| format!("{:6.2} Ge/s", (n as f64) / t.median_ns);
        println!(
            "{:<48} | {:>10} ({:>10}) {:>11} | {:>10} ({:>10}) {:>11} | {:>6.2}x | {baseline}",
            label,
            fmt_time(ls.median_ns),
            fmt_time(ls.min_ns),
            gelem(ls),
            fmt_time(other.median_ns),
            fmt_time(other.min_ns),
            gelem(other),
            other.median_ns / ls.median_ns,
        );
    }
}

// ---------------------------------------------------------------------------
// Pure-Rust scalar Sun fdlibm (`s_erf.c` / `sf_erf.c`) `erf` & `erfc` baseline
// (Rust 1.89 `std` lacks `f64::erf`/`erfc`; zero C FFI, cross-checked in `scipy/vml_ext.rs`).
// ---------------------------------------------------------------------------

const FD_ERX_64: f64 = f64::from_bits(0x3feb_0ac1_6000_0000);
const FD_EFX_64: f64 = f64::from_bits(0x3fc0_6eba_8214_db69);
const FD_EFX8_64: f64 = f64::from_bits(0x3ff0_6eba_8214_db69);
const FD_SPLIT_64: f64 = f64::from_bits(0x4006_db6d_b6db_6db7); // 20.0 / 7.0
const FD_TINY28_64: f64 = f64::from_bits(0x3e30_0000_0000_0000); // 2^-28
const FD_TINY56_64: f64 = f64::from_bits(0x3c70_0000_0000_0000); // 2^-56
const FD_LN2_128_HI_64: f64 = f64::from_bits(0x4056_2e00_0000_0000);
const FD_LN2_128_LO_64: f64 = f64::from_bits(0x3f70_bfbe_8e7b_cd5e);
const FD_POW2_NEG128_64: f64 = f64::from_bits(0x37f0_0000_0000_0000);
const FD_PP_64: [u64; 5] = [
    0x3fc0_6eba_8214_db68,
    0xbfd4_cd7d_691c_b913,
    0xbf9d_2a51_dbd7_194f,
    0xbf77_a291_2366_68e4,
    0xbef8_ead6_1200_16ac,
];
const FD_QQ_64: [u64; 5] = [
    0x3fd9_7779_cdda_dc09,
    0x3fb0_a54c_5536_ceba,
    0x3f74_d022_c4d3_6b0f,
    0x3f21_5dc9_221c_1a10,
    0xbed0_9c43_42a2_6120,
];
const FD_PA_64: [u64; 7] = [
    0xbf63_59b8_bef7_7538,
    0x3fda_8d00_ad92_b34d,
    0xbfd7_d240_fbb8_c3f1,
    0x3fd4_5fca_8051_20e4,
    0xbfbc_6398_3d3e_28ec,
    0x3fa2_2a36_5997_95eb,
    0xbf61_bf38_0a96_073f,
];
const FD_QA_64: [u64; 6] = [
    0x3fbb_3e66_18ee_e323,
    0x3fe1_4af0_92eb_6f33,
    0x3fb2_635c_d99f_e9a7,
    0x3fc0_2660_e763_351f,
    0x3f8b_edc2_6b51_dd1c,
    0x3f88_8b54_5735_151d,
];
const FD_RA_64: [u64; 8] = [
    0xbf84_3412_600d_6435,
    0xbfe6_3416_e4ba_7360,
    0xc025_1e04_41b0_e726,
    0xc04f_300a_e4cb_a38d,
    0xc064_4cb1_8428_2266,
    0xc067_135c_ebcc_abb2,
    0xc054_5265_57e4_d2f2,
    0xc023_a0ef_c69a_c25c,
];
const FD_SA_64: [u64; 8] = [
    0x4033_a6b9_bd70_7687,
    0x4061_350c_526a_e721,
    0x407b_290d_d58a_1a71,
    0x4084_2b19_21ec_2868,
    0x407a_d021_5770_0314,
    0x405b_28a3_ee48_ae2c,
    0x401a_47ef_8e48_4a93,
    0xbfae_eff2_ee74_9a62,
];
const FD_RB_64: [u64; 7] = [
    0xbf84_3412_39e8_6f4a,
    0xbfe9_93ba_70c2_85de,
    0xc031_c209_555f_995a,
    0xc064_145d_43c5_ed98,
    0xc083_ec88_1375_f228,
    0xc090_0461_6a2e_5992,
    0xc07e_384e_9bdc_383f,
];
const FD_SB_64: [u64; 7] = [
    0x403e_568b_261d_5190,
    0x4074_5cae_221b_9f0a,
    0x4098_02eb_189d_5118,
    0x40a8_ffb7_688c_246a,
    0x40a3_f219_cedf_3be6,
    0x407d_a874_e79f_e763,
    0xc036_70e2_4271_2d62,
];

const FD_ERX_32: f32 = f32::from_bits(0x3f58_560b);
const FD_EFX_32: f32 = f32::from_bits(0x3e03_75d4);
const FD_EFX8_32: f32 = f32::from_bits(0x3f83_75d4);
const FD_SPLIT_32: f32 = f32::from_bits(0x4036_db6e);
const FD_TINY14_32: f32 = f32::from_bits(0x3880_0000); // 2^-14
const FD_TINY28_32: f32 = f32::from_bits(0x3180_0000); // 2^-28
const FD_LN2_32_HI_32: f32 = f32::from_bits(0x41b1_4000);
const FD_LN2_32_LO_32: f32 = f32::from_bits(0x3cc8_5fdf);
const FD_POW2_NEG32_32: f32 = f32::from_bits(0x2f80_0000);
const FD_PP_32: [u32; 5] = [
    0x3e03_75d4,
    0xbea6_6beb,
    0xbce9_528f,
    0xbbbd_1489,
    0xb7c7_56b1,
];
const FD_QQ_32: [u32; 5] = [
    0x3ecb_bbce,
    0x3d85_2a63,
    0x3ba6_8116,
    0x390a_ee49,
    0xb684_e21a,
];
const FD_PA_32: [u32; 7] = [
    0xbb1a_cdc6,
    0x3ed4_6805,
    0xbebe_9208,
    0x3ea2_fe54,
    0xbde3_1cc2,
    0x3d11_51b3,
    0xbb0d_f9c0,
];
const FD_QA_32: [u32; 6] = [
    0x3dd9_f331,
    0x3f0a_5785,
    0x3d93_1ae7,
    0x3e01_3307,
    0x3c5f_6e13,
    0x3c44_5aa3,
];
const FD_RA_32: [u32; 8] = [
    0xbc21_a093,
    0xbf31_a0b7,
    0xc128_f022,
    0xc279_8057,
    0xc322_658c,
    0xc338_9ae7,
    0xc2a2_932b,
    0xc11d_077e,
];
const FD_SA_32: [u32; 8] = [
    0x419d_35ce,
    0x4309_a863,
    0x43d9_486f,
    0x4421_58c9,
    0x43d6_810b,
    0x42d9_451f,
    0x40d2_3f7c,
    0xbd77_7f97,
];
const FD_RB_32: [u32; 7] = [
    0xbc21_a092,
    0xbf4c_9dd4,
    0xc18e_104b,
    0xc320_a2ea,
    0xc41f_6441,
    0xc480_230b,
    0xc3f1_c275,
];
const FD_SB_32: [u32; 7] = [
    0x41f2_b459,
    0x43a2_e571,
    0x44c0_1759,
    0x4547_fdbb,
    0x451f_90ce,
    0x43ed_43a7,
    0xc1b3_8712,
];

#[inline]
fn horner_f64(x: f64, c: &[u64]) -> f64 {
    let mut acc = 0.0_f64;
    for &bits in c.iter().rev() {
        acc = acc * x + f64::from_bits(bits);
    }
    acc
}

#[inline]
fn horner_f32(x: f32, c: &[u32]) -> f32 {
    let mut acc = 0.0_f32;
    for &bits in c.iter().rev() {
        acc = acc * x + f32::from_bits(bits);
    }
    acc
}

#[inline]
fn fdlibm_tail_f64(ax: f64) -> f64 {
    let s = 1.0 / (ax * ax);
    let (r, q) = if ax < FD_SPLIT_64 {
        (horner_f64(s, &FD_RA_64), 1.0 + s * horner_f64(s, &FD_SA_64))
    } else {
        (horner_f64(s, &FD_RB_64), 1.0 + s * horner_f64(s, &FD_SB_64))
    };
    let z = f64::from_bits(ax.to_bits() & 0xffff_ffff_0000_0000);
    if ax > 26.0 {
        let y = ((-z * z - 0.5625) + FD_LN2_128_HI_64).exp()
            * ((z - ax) * (z + ax) + FD_LN2_128_LO_64 + r / q).exp();
        (y / ax) * FD_POW2_NEG128_64
    } else {
        let y = (-z * z - 0.5625).exp() * ((z - ax) * (z + ax) + r / q).exp();
        y / ax
    }
}

#[inline]
fn fdlibm_tail_f32(ax: f32) -> f32 {
    let s = 1.0_f32 / (ax * ax);
    let (r, q) = if ax < FD_SPLIT_32 {
        (
            horner_f32(s, &FD_RA_32),
            1.0_f32 + s * horner_f32(s, &FD_SA_32),
        )
    } else {
        (
            horner_f32(s, &FD_RB_32),
            1.0_f32 + s * horner_f32(s, &FD_SB_32),
        )
    };
    let z = f32::from_bits(ax.to_bits() & 0xffff_c000);
    if ax > 8.5_f32 {
        let y = ((-z * z - 0.5625_f32) + FD_LN2_32_HI_32).exp()
            * ((z - ax) * (z + ax) + FD_LN2_32_LO_32 + r / q).exp();
        (y / ax) * FD_POW2_NEG32_32
    } else {
        let y = (-z * z - 0.5625_f32).exp() * ((z - ax) * (z + ax) + r / q).exp();
        y / ax
    }
}

/// Pure-Rust scalar Sun `fdlibm` (`s_erf.c`) `erf(f64)` baseline.
pub(crate) fn scalar_ref_erf_f64(x: f64) -> f64 {
    if x.is_nan() {
        return x + x;
    }
    let ax = x.abs();
    if ax < 0.84375 {
        if ax < FD_TINY28_64 {
            if ax < FD_TINY56_64 {
                return 0.125 * (8.0 * x + FD_EFX8_64 * x);
            }
            return x + FD_EFX_64 * x;
        }
        let z = x * x;
        let r = horner_f64(z, &FD_PP_64);
        let s = 1.0 + z * horner_f64(z, &FD_QQ_64);
        return x + x * (r / s);
    }
    if ax < 1.25 {
        let s = ax - 1.0;
        let p = horner_f64(s, &FD_PA_64);
        let q = 1.0 + s * horner_f64(s, &FD_QA_64);
        return if x.is_sign_positive() {
            FD_ERX_64 + p / q
        } else {
            -FD_ERX_64 - p / q
        };
    }
    if ax >= 6.0 {
        return if x.is_sign_positive() { 1.0 } else { -1.0 };
    }
    let t = fdlibm_tail_f64(ax);
    if x.is_sign_positive() {
        1.0 - t
    } else {
        t - 1.0
    }
}

/// Pure-Rust scalar Sun `fdlibm` (`s_erf.c`) `erfc(f64)` baseline.
pub(crate) fn scalar_ref_erfc_f64(x: f64) -> f64 {
    if x.is_nan() {
        return x + x;
    }
    let ax = x.abs();
    if ax < 0.84375 {
        if ax < FD_TINY56_64 {
            return 1.0 - x;
        }
        let z = x * x;
        let r = horner_f64(z, &FD_PP_64);
        let s = 1.0 + z * horner_f64(z, &FD_QQ_64);
        let y = r / s;
        if x < 0.25 {
            return 1.0 - (x + x * y);
        }
        return 0.5 - (x * y + (x - 0.5));
    }
    if ax < 1.25 {
        let s = ax - 1.0;
        let p = horner_f64(s, &FD_PA_64);
        let q = 1.0 + s * horner_f64(s, &FD_QA_64);
        return if x.is_sign_positive() {
            (1.0 - FD_ERX_64) - p / q
        } else {
            1.0 + (FD_ERX_64 + p / q)
        };
    }
    if ax < 28.0 {
        if x < -6.0 {
            return 2.0;
        }
        let t = fdlibm_tail_f64(ax);
        return if x.is_sign_positive() { t } else { 2.0 - t };
    }
    if x.is_sign_positive() { 0.0 } else { 2.0 }
}

/// Pure-Rust scalar Sun `fdlibm` (`sf_erf.c`) `erf(f32)` baseline.
pub(crate) fn scalar_ref_erf_f32(x: f32) -> f32 {
    if x.is_nan() {
        return x + x;
    }
    let ax = x.abs();
    if ax < 0.84375_f32 {
        if ax < FD_TINY14_32 {
            if ax < FD_TINY28_32 {
                return 0.125_f32 * (8.0_f32 * x + FD_EFX8_32 * x);
            }
            return x + FD_EFX_32 * x;
        }
        let z = x * x;
        let r = horner_f32(z, &FD_PP_32);
        let s = 1.0_f32 + z * horner_f32(z, &FD_QQ_32);
        return x + x * (r / s);
    }
    if ax < 1.25_f32 {
        let s = ax - 1.0_f32;
        let p = horner_f32(s, &FD_PA_32);
        let q = 1.0_f32 + s * horner_f32(s, &FD_QA_32);
        return if x.is_sign_positive() {
            FD_ERX_32 + p / q
        } else {
            -FD_ERX_32 - p / q
        };
    }
    if ax >= 6.0_f32 {
        return if x.is_sign_positive() {
            1.0_f32
        } else {
            -1.0_f32
        };
    }
    let t = fdlibm_tail_f32(ax);
    if x.is_sign_positive() {
        1.0_f32 - t
    } else {
        t - 1.0_f32
    }
}

/// Pure-Rust scalar Sun `fdlibm` (`sf_erf.c`) `erfc(f32)` baseline.
pub(crate) fn scalar_ref_erfc_f32(x: f32) -> f32 {
    if x.is_nan() {
        return x + x;
    }
    let ax = x.abs();
    if ax < 0.84375_f32 {
        if ax < FD_TINY28_32 {
            return 1.0_f32 - x;
        }
        let z = x * x;
        let r = horner_f32(z, &FD_PP_32);
        let s = 1.0_f32 + z * horner_f32(z, &FD_QQ_32);
        let y = r / s;
        if x < 0.25_f32 {
            return 1.0_f32 - (x + x * y);
        }
        return 0.5_f32 - (x * y + (x - 0.5_f32));
    }
    if ax < 1.25_f32 {
        let s = ax - 1.0_f32;
        let p = horner_f32(s, &FD_PA_32);
        let q = 1.0_f32 + s * horner_f32(s, &FD_QA_32);
        return if x.is_sign_positive() {
            (1.0_f32 - FD_ERX_32) - p / q
        } else {
            1.0_f32 + (FD_ERX_32 + p / q)
        };
    }
    if ax < 10.5_f32 {
        if x < -6.0_f32 {
            return 2.0_f32;
        }
        let t = fdlibm_tail_f32(ax);
        return if x.is_sign_positive() { t } else { 2.0_f32 - t };
    }
    if x.is_sign_positive() {
        0.0_f32
    } else {
        2.0_f32
    }
}

fn inner_iters_for(n: usize) -> usize {
    match n {
        0..=64 => 256,
        65..=512 => 64,
        513..=8192 => 8,
        _ => 1,
    }
}

fn validate_f64(
    label: &str,
    src: &[f64],
    got: &[f64],
    ref_fn: fn(f64) -> f64,
    max_ulp: u64,
) -> Result<(), String> {
    for (i, (&x, &y)) in src.iter().zip(got.iter()).enumerate() {
        let r = ref_fn(x);
        if y.to_bits() == r.to_bits() || (y.is_nan() && r.is_nan()) {
            continue;
        }
        if !y.is_finite() || !r.is_finite() || y.is_sign_negative() != r.is_sign_negative() {
            return Err(format!("{label}[{i}]({x:?}): got={y:?} ref={r:?}"));
        }
        let ulp = y.to_bits().abs_diff(r.to_bits());
        if ulp > max_ulp {
            return Err(format!(
                "{label}[{i}]({x:?}): ulp={ulp} > {max_ulp} (got={y:?} ref={r:?})"
            ));
        }
    }
    Ok(())
}

fn validate_f32(
    label: &str,
    src: &[f32],
    got: &[f32],
    ref_f64_fn: fn(f64) -> f64,
    exact_zero_ulp: bool,
) -> Result<(), String> {
    for (i, (&x, &y)) in src.iter().zip(got.iter()).enumerate() {
        let exact = ref_f64_fn(f64::from(x));
        let rounded = exact as f32;
        if y.to_bits() == rounded.to_bits() || (y.is_nan() && exact.is_nan()) {
            continue;
        }
        if exact_zero_ulp || !y.is_finite() || !exact.is_finite() {
            return Err(format!(
                "{label}[{i}]({x:?}): got={y:?} exact={exact:?} rounded={rounded:?}"
            ));
        }
        let abs_e = exact.abs();
        let ulp = if abs_e < f64::from(f32::MIN_POSITIVE) {
            f64::from(f32::from_bits(1))
        } else {
            let exp = ((abs_e.to_bits() >> 52) as i32) - 1023;
            2.0_f64.powi(exp - 23)
        };
        let err = (f64::from(y) - exact).abs() / ulp;
        if err >= 1.0 {
            return Err(format!(
                "{label}[{i}]({x:?}): f32 ulp={err:.4} >= 1.0 (got={y:?} exact={exact:?})"
            ));
        }
    }
    Ok(())
}

fn gen_f64_fixture(op: &str, n: usize) -> Vec<f64> {
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let t = (i as f64) / ((n - 1).max(1) as f64);
        let v = match op {
            "exp" | "expm1" => -20.0 + 40.0 * t,
            "ln" | "sqrt" => 2.0_f64.powf(-16.0 + 32.0 * t),
            "sin" | "cos" | "sincos" => -12.0 + 24.0 * t,
            "tanh" => -8.0 + 16.0 * t,
            "erf" => -5.0 + 10.0 * t,
            "erfc" => -4.0 + 14.0 * t,
            _ => -0.9 + 20.0 * t,
        };
        out.push(v);
    }
    out
}

fn gen_f32_fixture(op: &str, n: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let t = (i as f32) / ((n - 1).max(1) as f32);
        let v = match op {
            "exp" | "expm1" => -20.0 + 40.0 * t,
            "ln" | "sqrt" => 2.0_f32.powf(-16.0 + 32.0 * t),
            "sin" | "cos" | "sincos" => -12.0 + 24.0 * t,
            "tanh" => -6.0 + 12.0 * t,
            "erf" => -3.5 + 7.0 * t,
            "erfc" => -3.0 + 11.0 * t,
            _ => -0.9 + 20.0 * t,
        };
        out.push(v);
    }
    out
}

fn bench_f64_op(
    rep: VmlReporter,
    op: &str,
    into_fn: fn(&[f64], &mut [f64]) -> linearspan_vml::Result<()>,
    in_place_fn: fn(&mut [f64]),
    ref_fn: fn(f64) -> f64,
    max_ulp: u64,
    baseline: &str,
) -> Result<(), String> {
    for &n in VML_LENGTHS {
        let src = gen_f64_fixture(op, n);
        let mut dst_ls = vec![0.0_f64; n];
        let mut dst_ref = vec![0.0_f64; n];
        into_fn(&src, &mut dst_ls).map_err(|e| format!("{op}_f64_into: {e}"))?;
        validate_f64(
            &format!("{op}_f64_into n={n}"),
            &src,
            &dst_ls,
            ref_fn,
            max_ulp,
        )?;

        let inner = inner_iters_for(n);
        let (t_ls, t_ref) = pair(
            2,
            8,
            inner,
            || {
                into_fn(black_box(&src), &mut dst_ls).map_err(|e| e.to_string())?;
                black_box(&dst_ls);
                Ok(())
            },
            || {
                for (&x, y) in black_box(&src).iter().zip(dst_ref.iter_mut()) {
                    *y = ref_fn(x);
                }
                black_box(&dst_ref);
                Ok(())
            },
        )?;
        rep.row(&format!("{op}_f64_into n={n}"), &t_ls, &t_ref, n, baseline);

        let mut ip_ls = src.clone();
        in_place_fn(&mut ip_ls);
        validate_f64(
            &format!("{op}_f64_in_place n={n}"),
            &src,
            &ip_ls,
            ref_fn,
            max_ulp,
        )?;
        let mut ip_ref = src.clone();
        let (t_ls_ip, t_ref_ip) = pair(
            2,
            8,
            inner,
            || {
                ip_ls.copy_from_slice(black_box(&src));
                in_place_fn(&mut ip_ls);
                black_box(&ip_ls);
                Ok(())
            },
            || {
                ip_ref.copy_from_slice(black_box(&src));
                for y in &mut ip_ref {
                    *y = ref_fn(*y);
                }
                black_box(&ip_ref);
                Ok(())
            },
        )?;
        rep.row(
            &format!("{op}_f64_in_place n={n}"),
            &t_ls_ip,
            &t_ref_ip,
            n,
            baseline,
        );
    }
    Ok(())
}

struct F32OpSpec {
    op: &'static str,
    into_fn: fn(&[f32], &mut [f32]) -> linearspan_vml::Result<()>,
    in_place_fn: fn(&mut [f32]),
    ref_f32_fn: fn(f32) -> f32,
    ref_f64_fn: fn(f64) -> f64,
    exact_zero_ulp: bool,
    baseline: &'static str,
}

fn bench_f32_op(rep: VmlReporter, spec: F32OpSpec) -> Result<(), String> {
    let op = spec.op;
    for &n in VML_LENGTHS {
        let src = gen_f32_fixture(op, n);
        let mut dst_ls = vec![0.0_f32; n];
        let mut dst_ref = vec![0.0_f32; n];
        (spec.into_fn)(&src, &mut dst_ls).map_err(|e| format!("{op}_f32_into: {e}"))?;
        validate_f32(
            &format!("{op}_f32_into n={n}"),
            &src,
            &dst_ls,
            spec.ref_f64_fn,
            spec.exact_zero_ulp,
        )?;

        let inner = inner_iters_for(n);
        let (t_ls, t_ref) = pair(
            2,
            8,
            inner,
            || {
                (spec.into_fn)(black_box(&src), &mut dst_ls).map_err(|e| e.to_string())?;
                black_box(&dst_ls);
                Ok(())
            },
            || {
                for (&x, y) in black_box(&src).iter().zip(dst_ref.iter_mut()) {
                    *y = (spec.ref_f32_fn)(x);
                }
                black_box(&dst_ref);
                Ok(())
            },
        )?;
        rep.row(
            &format!("{op}_f32_into n={n}"),
            &t_ls,
            &t_ref,
            n,
            spec.baseline,
        );

        let mut ip_ls = src.clone();
        (spec.in_place_fn)(&mut ip_ls);
        validate_f32(
            &format!("{op}_f32_in_place n={n}"),
            &src,
            &ip_ls,
            spec.ref_f64_fn,
            spec.exact_zero_ulp,
        )?;
        let mut ip_ref = src.clone();
        let (t_ls_ip, t_ref_ip) = pair(
            2,
            8,
            inner,
            || {
                ip_ls.copy_from_slice(black_box(&src));
                (spec.in_place_fn)(&mut ip_ls);
                black_box(&ip_ls);
                Ok(())
            },
            || {
                ip_ref.copy_from_slice(black_box(&src));
                for y in &mut ip_ref {
                    *y = (spec.ref_f32_fn)(*y);
                }
                black_box(&ip_ref);
                Ok(())
            },
        )?;
        rep.row(
            &format!("{op}_f32_in_place n={n}"),
            &t_ls_ip,
            &t_ref_ip,
            n,
            spec.baseline,
        );
    }
    Ok(())
}

fn bench_sincos_f64(rep: VmlReporter) -> Result<(), String> {
    for &n in VML_LENGTHS {
        let src = gen_f64_fixture("sincos", n);
        let mut dst_s = vec![0.0_f64; n];
        let mut dst_c = vec![0.0_f64; n];
        let mut ref_s = vec![0.0_f64; n];
        let mut ref_c = vec![0.0_f64; n];
        sincos_f64_into(&src, &mut dst_s, &mut dst_c)
            .map_err(|e| format!("sincos_f64_into: {e}"))?;
        validate_f64(
            &format!("sincos_f64_into sin n={n}"),
            &src,
            &dst_s,
            f64::sin,
            3,
        )?;
        validate_f64(
            &format!("sincos_f64_into cos n={n}"),
            &src,
            &dst_c,
            f64::cos,
            3,
        )?;
        sin_f64_into(&src, &mut ref_s).map_err(|e| format!("sin_f64_into: {e}"))?;
        cos_f64_into(&src, &mut ref_c).map_err(|e| format!("cos_f64_into: {e}"))?;
        for i in 0..n {
            if dst_s[i].to_bits() != ref_s[i].to_bits() || dst_c[i].to_bits() != ref_c[i].to_bits()
            {
                return Err(format!(
                    "sincos_f64_into n={n}: bitwise parity mismatch vs sin/cos at {i}"
                ));
            }
        }

        let inner = inner_iters_for(n);
        let (t_ls, t_ref) = pair(
            2,
            8,
            inner,
            || {
                sincos_f64_into(black_box(&src), &mut dst_s, &mut dst_c)
                    .map_err(|e| e.to_string())?;
                black_box((&dst_s, &dst_c));
                Ok(())
            },
            || {
                for ((&x, ys), yc) in black_box(&src)
                    .iter()
                    .zip(ref_s.iter_mut())
                    .zip(ref_c.iter_mut())
                {
                    let (s, c) = x.sin_cos();
                    *ys = s;
                    *yc = c;
                }
                black_box((&ref_s, &ref_c));
                Ok(())
            },
        )?;
        rep.row(
            &format!("sincos_f64_into n={n}"),
            &t_ls,
            &t_ref,
            n,
            "std-libm",
        );
    }
    Ok(())
}

fn bench_sincos_f32(rep: VmlReporter) -> Result<(), String> {
    for &n in VML_LENGTHS {
        let src = gen_f32_fixture("sincos", n);
        let mut dst_s = vec![0.0_f32; n];
        let mut dst_c = vec![0.0_f32; n];
        let mut ref_s = vec![0.0_f32; n];
        let mut ref_c = vec![0.0_f32; n];
        sincos_f32_into(&src, &mut dst_s, &mut dst_c)
            .map_err(|e| format!("sincos_f32_into: {e}"))?;
        validate_f32(
            &format!("sincos_f32_into sin n={n}"),
            &src,
            &dst_s,
            f64::sin,
            false,
        )?;
        validate_f32(
            &format!("sincos_f32_into cos n={n}"),
            &src,
            &dst_c,
            f64::cos,
            false,
        )?;
        sin_f32_into(&src, &mut ref_s).map_err(|e| format!("sin_f32_into: {e}"))?;
        cos_f32_into(&src, &mut ref_c).map_err(|e| format!("cos_f32_into: {e}"))?;
        for i in 0..n {
            if dst_s[i].to_bits() != ref_s[i].to_bits() || dst_c[i].to_bits() != ref_c[i].to_bits()
            {
                return Err(format!(
                    "sincos_f32_into n={n}: bitwise parity mismatch vs sin/cos at {i}"
                ));
            }
        }

        let inner = inner_iters_for(n);
        let (t_ls, t_ref) = pair(
            2,
            8,
            inner,
            || {
                sincos_f32_into(black_box(&src), &mut dst_s, &mut dst_c)
                    .map_err(|e| e.to_string())?;
                black_box((&dst_s, &dst_c));
                Ok(())
            },
            || {
                for ((&x, ys), yc) in black_box(&src)
                    .iter()
                    .zip(ref_s.iter_mut())
                    .zip(ref_c.iter_mut())
                {
                    let (s, c) = x.sin_cos();
                    *ys = s;
                    *yc = c;
                }
                black_box((&ref_s, &ref_c));
                Ok(())
            },
        )?;
        rep.row(
            &format!("sincos_f32_into n={n}"),
            &t_ls,
            &t_ref,
            n,
            "std-libm",
        );
    }
    Ok(())
}

fn validate_pow_f64(
    label: &str,
    base: &[f64],
    exp: &[f64],
    got: &[f64],
    max_ulp: u64,
) -> Result<(), String> {
    for (i, ((&x, &e), &y)) in base.iter().zip(exp.iter()).zip(got.iter()).enumerate() {
        let r = x.powf(e);
        if y.to_bits() == r.to_bits() || (y.is_nan() && r.is_nan()) {
            continue;
        }
        if !y.is_finite() || !r.is_finite() || y.is_sign_negative() != r.is_sign_negative() {
            return Err(format!("{label}[{i}]({x:?},{e:?}): got={y:?} ref={r:?}"));
        }
        let ulp = y.to_bits().abs_diff(r.to_bits());
        if ulp > max_ulp {
            return Err(format!(
                "{label}[{i}]({x:?},{e:?}): ulp={ulp} > {max_ulp} (got={y:?} ref={r:?})"
            ));
        }
    }
    Ok(())
}

fn validate_pow_f32(label: &str, base: &[f32], exp: &[f32], got: &[f32]) -> Result<(), String> {
    for (i, ((&x, &e), &y)) in base.iter().zip(exp.iter()).zip(got.iter()).enumerate() {
        let exact = f64::from(x).powf(f64::from(e));
        let rounded = exact as f32;
        if y.to_bits() == rounded.to_bits() || (y.is_nan() && exact.is_nan()) {
            continue;
        }
        if !y.is_finite() || !exact.is_finite() {
            return Err(format!(
                "{label}[{i}]({x:?},{e:?}): got={y:?} exact={exact:?} rounded={rounded:?}"
            ));
        }
        let abs_e = exact.abs();
        let ulp = if abs_e < f64::from(f32::MIN_POSITIVE) {
            f64::from(f32::from_bits(1))
        } else {
            let exp_b = ((abs_e.to_bits() >> 52) as i32) - 1023;
            2.0_f64.powi(exp_b - 23)
        };
        let err = (f64::from(y) - exact).abs() / ulp;
        if err >= 1.0 {
            return Err(format!(
                "{label}[{i}]({x:?},{e:?}): f32 ulp={err:.4} >= 1.0 (got={y:?} exact={exact:?})"
            ));
        }
    }
    Ok(())
}

fn gen_pow_f64_fixture(n: usize) -> (Vec<f64>, Vec<f64>) {
    let mut base = Vec::with_capacity(n);
    let mut exp = Vec::with_capacity(n);
    for i in 0..n {
        let t = (i as f64) / ((n - 1).max(1) as f64);
        base.push(2.0_f64.powf(-8.0 + 16.0 * t));
        exp.push(-3.5 + 7.0 * ((i * 7 % n.max(1)) as f64) / (n.max(1) as f64));
    }
    (base, exp)
}

fn gen_pow_f32_fixture(n: usize) -> (Vec<f32>, Vec<f32>) {
    let (b64, e64) = gen_pow_f64_fixture(n);
    (
        b64.into_iter().map(|v| v as f32).collect(),
        e64.into_iter().map(|v| v as f32).collect(),
    )
}

fn bench_pow_f64(rep: VmlReporter) -> Result<(), String> {
    let s_exp = 1.375_f64;
    for &n in VML_LENGTHS {
        let (base, exp) = gen_pow_f64_fixture(n);
        let s_vec = vec![s_exp; n];
        let mut dst_ls = vec![0.0_f64; n];
        let mut dst_ref = vec![0.0_f64; n];
        let inner = inner_iters_for(n);

        pow_f64_into(&base, &exp, &mut dst_ls).map_err(|e| format!("pow_f64_into: {e}"))?;
        validate_pow_f64(&format!("pow_f64_into n={n}"), &base, &exp, &dst_ls, 3)?;
        let (t_ls, t_ref) = pair(
            2,
            8,
            inner,
            || {
                pow_f64_into(black_box(&base), black_box(&exp), &mut dst_ls)
                    .map_err(|e| e.to_string())?;
                black_box(&dst_ls);
                Ok(())
            },
            || {
                for ((&x, &e), y) in black_box(&base)
                    .iter()
                    .zip(black_box(&exp))
                    .zip(dst_ref.iter_mut())
                {
                    *y = x.powf(e);
                }
                black_box(&dst_ref);
                Ok(())
            },
        )?;
        rep.row(&format!("pow_f64_into n={n}"), &t_ls, &t_ref, n, "std-libm");

        let mut ip_ls = base.clone();
        pow_f64_in_place(&mut ip_ls, &exp).map_err(|e| format!("pow_f64_in_place: {e}"))?;
        validate_pow_f64(&format!("pow_f64_in_place n={n}"), &base, &exp, &ip_ls, 3)?;
        let mut ip_ref = base.clone();
        let (t_ls_ip, t_ref_ip) = pair(
            2,
            8,
            inner,
            || {
                ip_ls.copy_from_slice(black_box(&base));
                pow_f64_in_place(&mut ip_ls, black_box(&exp)).map_err(|e| e.to_string())?;
                black_box(&ip_ls);
                Ok(())
            },
            || {
                ip_ref.copy_from_slice(black_box(&base));
                for (y, &e) in ip_ref.iter_mut().zip(black_box(&exp)) {
                    *y = y.powf(e);
                }
                black_box(&ip_ref);
                Ok(())
            },
        )?;
        rep.row(
            &format!("pow_f64_in_place n={n}"),
            &t_ls_ip,
            &t_ref_ip,
            n,
            "std-libm",
        );

        pow_scalar_f64_into(&base, s_exp, &mut dst_ls)
            .map_err(|e| format!("pow_scalar_f64_into: {e}"))?;
        validate_pow_f64(
            &format!("pow_scalar_f64_into n={n}"),
            &base,
            &s_vec,
            &dst_ls,
            3,
        )?;
        let (t_ls_s, t_ref_s) = pair(
            2,
            8,
            inner,
            || {
                pow_scalar_f64_into(black_box(&base), black_box(s_exp), &mut dst_ls)
                    .map_err(|e| e.to_string())?;
                black_box(&dst_ls);
                Ok(())
            },
            || {
                for (&x, y) in black_box(&base).iter().zip(dst_ref.iter_mut()) {
                    *y = x.powf(black_box(s_exp));
                }
                black_box(&dst_ref);
                Ok(())
            },
        )?;
        rep.row(
            &format!("pow_scalar_f64_into n={n}"),
            &t_ls_s,
            &t_ref_s,
            n,
            "std-libm",
        );

        ip_ls.copy_from_slice(&base);
        pow_scalar_f64_in_place(&mut ip_ls, s_exp);
        validate_pow_f64(
            &format!("pow_scalar_f64_in_place n={n}"),
            &base,
            &s_vec,
            &ip_ls,
            3,
        )?;
        let (t_ls_sip, t_ref_sip) = pair(
            2,
            8,
            inner,
            || {
                ip_ls.copy_from_slice(black_box(&base));
                pow_scalar_f64_in_place(&mut ip_ls, black_box(s_exp));
                black_box(&ip_ls);
                Ok(())
            },
            || {
                ip_ref.copy_from_slice(black_box(&base));
                for y in &mut ip_ref {
                    *y = y.powf(black_box(s_exp));
                }
                black_box(&ip_ref);
                Ok(())
            },
        )?;
        rep.row(
            &format!("pow_scalar_f64_in_place n={n}"),
            &t_ls_sip,
            &t_ref_sip,
            n,
            "std-libm",
        );
    }
    Ok(())
}

fn bench_pow_f32(rep: VmlReporter) -> Result<(), String> {
    let s_exp = 1.375_f32;
    for &n in VML_LENGTHS {
        let (base, exp) = gen_pow_f32_fixture(n);
        let s_vec = vec![s_exp; n];
        let mut dst_ls = vec![0.0_f32; n];
        let mut dst_ref = vec![0.0_f32; n];
        let inner = inner_iters_for(n);

        pow_f32_into(&base, &exp, &mut dst_ls).map_err(|e| format!("pow_f32_into: {e}"))?;
        validate_pow_f32(&format!("pow_f32_into n={n}"), &base, &exp, &dst_ls)?;
        let (t_ls, t_ref) = pair(
            2,
            8,
            inner,
            || {
                pow_f32_into(black_box(&base), black_box(&exp), &mut dst_ls)
                    .map_err(|e| e.to_string())?;
                black_box(&dst_ls);
                Ok(())
            },
            || {
                for ((&x, &e), y) in black_box(&base)
                    .iter()
                    .zip(black_box(&exp))
                    .zip(dst_ref.iter_mut())
                {
                    *y = x.powf(e);
                }
                black_box(&dst_ref);
                Ok(())
            },
        )?;
        rep.row(&format!("pow_f32_into n={n}"), &t_ls, &t_ref, n, "std-libm");

        let mut ip_ls = base.clone();
        pow_f32_in_place(&mut ip_ls, &exp).map_err(|e| format!("pow_f32_in_place: {e}"))?;
        validate_pow_f32(&format!("pow_f32_in_place n={n}"), &base, &exp, &ip_ls)?;
        let mut ip_ref = base.clone();
        let (t_ls_ip, t_ref_ip) = pair(
            2,
            8,
            inner,
            || {
                ip_ls.copy_from_slice(black_box(&base));
                pow_f32_in_place(&mut ip_ls, black_box(&exp)).map_err(|e| e.to_string())?;
                black_box(&ip_ls);
                Ok(())
            },
            || {
                ip_ref.copy_from_slice(black_box(&base));
                for (y, &e) in ip_ref.iter_mut().zip(black_box(&exp)) {
                    *y = y.powf(e);
                }
                black_box(&ip_ref);
                Ok(())
            },
        )?;
        rep.row(
            &format!("pow_f32_in_place n={n}"),
            &t_ls_ip,
            &t_ref_ip,
            n,
            "std-libm",
        );

        pow_scalar_f32_into(&base, s_exp, &mut dst_ls)
            .map_err(|e| format!("pow_scalar_f32_into: {e}"))?;
        validate_pow_f32(
            &format!("pow_scalar_f32_into n={n}"),
            &base,
            &s_vec,
            &dst_ls,
        )?;
        let (t_ls_s, t_ref_s) = pair(
            2,
            8,
            inner,
            || {
                pow_scalar_f32_into(black_box(&base), black_box(s_exp), &mut dst_ls)
                    .map_err(|e| e.to_string())?;
                black_box(&dst_ls);
                Ok(())
            },
            || {
                for (&x, y) in black_box(&base).iter().zip(dst_ref.iter_mut()) {
                    *y = x.powf(black_box(s_exp));
                }
                black_box(&dst_ref);
                Ok(())
            },
        )?;
        rep.row(
            &format!("pow_scalar_f32_into n={n}"),
            &t_ls_s,
            &t_ref_s,
            n,
            "std-libm",
        );

        ip_ls.copy_from_slice(&base);
        pow_scalar_f32_in_place(&mut ip_ls, s_exp);
        validate_pow_f32(
            &format!("pow_scalar_f32_in_place n={n}"),
            &base,
            &s_vec,
            &ip_ls,
        )?;
        let (t_ls_sip, t_ref_sip) = pair(
            2,
            8,
            inner,
            || {
                ip_ls.copy_from_slice(black_box(&base));
                pow_scalar_f32_in_place(&mut ip_ls, black_box(s_exp));
                black_box(&ip_ls);
                Ok(())
            },
            || {
                ip_ref.copy_from_slice(black_box(&base));
                for y in &mut ip_ref {
                    *y = y.powf(black_box(s_exp));
                }
                black_box(&ip_ref);
                Ok(())
            },
        )?;
        rep.row(
            &format!("pow_scalar_f32_in_place n={n}"),
            &t_ls_sip,
            &t_ref_sip,
            n,
            "std-libm",
        );
    }
    Ok(())
}

pub(crate) fn run(tsv: bool) -> Result<(), String> {
    if tsv {
        println!("{VML_TSV_HEADER}");
    } else {
        println!("Reference median divided by LinearSpan median. Ratios over 1 favor LinearSpan.");
    }
    let rep = VmlReporter { tsv };

    macro_rules! b64 {
        ($op:literal, $into:ident, $ip:ident, $r:path) => {
            bench_f64_op(rep, $op, $into, $ip, $r, 3, "std-libm")?;
        };
        ($op:literal, $into:ident, $ip:ident, $r:path, $u:literal, $b:literal) => {
            bench_f64_op(rep, $op, $into, $ip, $r, $u, $b)?;
        };
    }
    macro_rules! b32 {
        ($op:literal, $into:ident, $ip:ident, $r32:path, $r64:path) => {
            bench_f32_op(
                rep,
                F32OpSpec {
                    op: $op,
                    into_fn: $into,
                    in_place_fn: $ip,
                    ref_f32_fn: $r32,
                    ref_f64_fn: $r64,
                    exact_zero_ulp: false,
                    baseline: "std-libm",
                },
            )?;
        };
        ($op:literal, $into:ident, $ip:ident, $r32:path, $r64:path, $z:literal, $b:literal) => {
            bench_f32_op(
                rep,
                F32OpSpec {
                    op: $op,
                    into_fn: $into,
                    in_place_fn: $ip,
                    ref_f32_fn: $r32,
                    ref_f64_fn: $r64,
                    exact_zero_ulp: $z,
                    baseline: $b,
                },
            )?;
        };
    }

    // Compare against platform `std-libm` (and pure-Rust Sun `fdlibm` for `erf`/`erfc`) with a
    // 3-ULP sanity bound (`0` for `sqrt`), because host C runtime `libm` implementations (e.g.
    // Windows UCRT `expm1`, `fdlibm` `erfc`) can deviate by > 1.5 ULP. Authoritative `< 1.0 ULP`
    // certification is enforced by `--scipy` (110/540-digit Decimal) and `exhaustive_f32`.
    rep.section("Wave 6 (#43): linearspan-vml f64 vs Rust std libm");
    b64!("exp", exp_f64_into, exp_f64_in_place, f64::exp);
    b64!("expm1", expm1_f64_into, expm1_f64_in_place, f64::exp_m1);
    b64!("ln", ln_f64_into, ln_f64_in_place, f64::ln);
    b64!("log1p", log1p_f64_into, log1p_f64_in_place, f64::ln_1p);
    b64!(
        "sqrt",
        sqrt_f64_into,
        sqrt_f64_in_place,
        f64::sqrt,
        0,
        "std-libm"
    );
    bench_pow_f64(rep)?;

    rep.section("Wave 6 (#43): linearspan-vml f32 vs Rust std libm");
    b32!("exp", exp_f32_into, exp_f32_in_place, f32::exp, f64::exp);
    b32!(
        "expm1",
        expm1_f32_into,
        expm1_f32_in_place,
        f32::exp_m1,
        f64::exp_m1
    );
    b32!("ln", ln_f32_into, ln_f32_in_place, f32::ln, f64::ln);
    b32!(
        "log1p",
        log1p_f32_into,
        log1p_f32_in_place,
        f32::ln_1p,
        f64::ln_1p
    );
    b32!(
        "sqrt",
        sqrt_f32_into,
        sqrt_f32_in_place,
        f32::sqrt,
        f64::sqrt,
        true,
        "std-libm"
    );
    bench_pow_f32(rep)?;

    rep.section("Issue #57: linearspan-vml f64 (trig/tanh vs std-libm, erf/erfc vs fdlibm-scalar)");
    b64!("sin", sin_f64_into, sin_f64_in_place, f64::sin);
    b64!("cos", cos_f64_into, cos_f64_in_place, f64::cos);
    b64!("tanh", tanh_f64_into, tanh_f64_in_place, f64::tanh);
    b64!(
        "erf",
        erf_f64_into,
        erf_f64_in_place,
        scalar_ref_erf_f64,
        3,
        "fdlibm-scalar"
    );
    b64!(
        "erfc",
        erfc_f64_into,
        erfc_f64_in_place,
        scalar_ref_erfc_f64,
        3,
        "fdlibm-scalar"
    );
    bench_sincos_f64(rep)?;

    rep.section("Issue #57: linearspan-vml f32 (trig/tanh vs std-libm, erf/erfc vs fdlibm-scalar)");
    b32!("sin", sin_f32_into, sin_f32_in_place, f32::sin, f64::sin);
    b32!("cos", cos_f32_into, cos_f32_in_place, f32::cos, f64::cos);
    b32!(
        "tanh",
        tanh_f32_into,
        tanh_f32_in_place,
        f32::tanh,
        f64::tanh
    );
    b32!(
        "erf",
        erf_f32_into,
        erf_f32_in_place,
        scalar_ref_erf_f32,
        scalar_ref_erf_f64,
        false,
        "fdlibm-scalar"
    );
    b32!(
        "erfc",
        erfc_f32_into,
        erfc_f32_in_place,
        scalar_ref_erfc_f32,
        scalar_ref_erfc_f64,
        false,
        "fdlibm-scalar"
    );
    bench_sincos_f32(rep)?;

    rep.section("Issue #57: linearspan-vml pure-Rust powi (f64 & f32 vs std powi)");
    bench_powi(rep)?;

    Ok(())
}

fn bench_powi(rep: VmlReporter) -> Result<(), String> {
    if powi_f64(2.0, -1074).to_bits() != 1_u64 || powi_f32(2.0, -149).to_bits() != 1_u32 {
        return Err("powi extreme-scale subnormal rescue smoke check failed".into());
    }
    let lengths: &[usize] = &[257, 4096, 100_000];
    let exps: &[i32] = &[-2, 2, 3, 5, 17, -17];
    for &exp in exps {
        let ulp_lim = u64::from(exp.unsigned_abs()).max(1);
        for &n in lengths {
            let base64: Vec<f64> = (0..n)
                .map(|i| {
                    let s = if (i & 1) == 0 { 1.0 } else { -1.0 };
                    s * (0.5 + 1.5 * (i as f64) / ((n - 1).max(1) as f64))
                })
                .collect();
            let base32: Vec<f32> = base64.iter().map(|&v| v as f32).collect();
            let mut d64 = vec![0.0_f64; n];
            let mut r64 = vec![0.0_f64; n];
            let mut ip64 = base64.clone();
            let mut d32 = vec![0.0_f32; n];
            let mut r32 = vec![0.0_f32; n];
            let mut ip32 = base32.clone();
            let inner = inner_iters_for(n);

            powi_scalar_f64_into(&base64, exp, &mut d64).map_err(|e| e.to_string())?;
            powi_scalar_f64_in_place(&mut ip64, exp);
            powi_scalar_f32_into(&base32, exp, &mut d32).map_err(|e| e.to_string())?;
            powi_scalar_f32_in_place(&mut ip32, exp);
            for i in 0..n {
                if d64[i].to_bits() != ip64[i].to_bits()
                    || d64[i].to_bits() != powi_f64(base64[i], exp).to_bits()
                    || d64[i].to_bits().abs_diff(base64[i].powi(exp).to_bits()) > ulp_lim
                {
                    return Err(format!("powi_f64(exp={exp}, n={n})[{i}] validation failed"));
                }
                if d32[i].to_bits() != ip32[i].to_bits()
                    || d32[i].to_bits() != powi_f32(base32[i], exp).to_bits()
                    || u64::from(d32[i].to_bits().abs_diff(base32[i].powi(exp).to_bits()))
                        > ulp_lim + 1
                {
                    return Err(format!("powi_f32(exp={exp}, n={n})[{i}] validation failed"));
                }
            }

            let (t_ls64, t_ref64) = pair(
                2,
                8,
                inner,
                || {
                    powi_scalar_f64_into(black_box(&base64), black_box(exp), &mut d64)
                        .map_err(|e| e.to_string())?;
                    black_box(&d64);
                    Ok(())
                },
                || {
                    for (&x, y) in black_box(&base64).iter().zip(r64.iter_mut()) {
                        *y = x.powi(black_box(exp));
                    }
                    black_box(&r64);
                    Ok(())
                },
            )?;
            rep.row(
                &format!("powi_scalar_f64_into exp={exp} n={n}"),
                &t_ls64,
                &t_ref64,
                n,
                "std-powi",
            );

            let (t_ls32, t_ref32) = pair(
                2,
                8,
                inner,
                || {
                    powi_scalar_f32_into(black_box(&base32), black_box(exp), &mut d32)
                        .map_err(|e| e.to_string())?;
                    black_box(&d32);
                    Ok(())
                },
                || {
                    for (&x, y) in black_box(&base32).iter().zip(r32.iter_mut()) {
                        *y = x.powi(black_box(exp));
                    }
                    black_box(&r32);
                    Ok(())
                },
            )?;
            rep.row(
                &format!("powi_scalar_f32_into exp={exp} n={n}"),
                &t_ls32,
                &t_ref32,
                n,
                "std-powi",
            );
        }
    }
    Ok(())
}
