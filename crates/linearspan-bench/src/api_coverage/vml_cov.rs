//! Oracle and benchmark coverage for all 56 `linearspan-vml` public functions.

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

use crate::bench::Baseline;
use crate::timing::pair;
use crate::vml_bench::{
    scalar_ref_erf_f32, scalar_ref_erf_f64, scalar_ref_erfc_f32, scalar_ref_erfc_f64,
};

use super::CovRunner;

fn ulp_f64_vs_ref(got: f64, reference: f64) -> Result<u64, String> {
    if got.is_nan() && reference.is_nan() {
        return Ok(0);
    }
    if got.to_bits() == reference.to_bits() {
        return Ok(0);
    }
    if got.is_sign_negative() != reference.is_sign_negative() {
        return Err(format!("sign mismatch: got={got:?} ref={reference:?}"));
    }
    if !got.is_finite() || !reference.is_finite() {
        return Err(format!(
            "finiteness mismatch: got={got:?} ref={reference:?}"
        ));
    }
    Ok(got.to_bits().abs_diff(reference.to_bits()))
}

fn ulp_f32_vs_f64_oracle(got: f32, exact: f64) -> Result<f64, String> {
    if got.is_nan() && exact.is_nan() {
        return Ok(0.0);
    }
    let rounded = exact as f32;
    if got.to_bits() == rounded.to_bits() {
        return Ok(0.0);
    }
    if !exact.is_finite() || !got.is_finite() {
        return Err(format!(
            "f32 special mismatch: got={got:?} exact={exact:?} rounded={rounded:?}"
        ));
    }
    let abs_e = exact.abs();
    let ulp = if abs_e < f64::from(f32::MIN_POSITIVE) {
        f64::from(f32::from_bits(1))
    } else {
        let exp = ((abs_e.to_bits() >> 52) as i32) - 1023;
        2.0_f64.powi(exp - 23)
    };
    Ok((f64::from(got) - exact).abs() / ulp)
}

fn build_f64_inputs(n: usize) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let mut exp_in = Vec::with_capacity(n);
    let mut pos_in = Vec::with_capacity(n);
    let mut log1p_in = Vec::with_capacity(n);
    for i in 0..n {
        let t = (i as f64) / ((n - 1).max(1) as f64);
        exp_in.push(-40.0 + 80.0 * t);
        pos_in.push(2.0_f64.powf(-30.0 + 60.0 * t));
        log1p_in.push(-0.95 + 25.0 * t);
    }
    (exp_in, pos_in, log1p_in)
}

fn build_f32_inputs(n: usize) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let mut exp_in = Vec::with_capacity(n);
    let mut pos_in = Vec::with_capacity(n);
    let mut log1p_in = Vec::with_capacity(n);
    for i in 0..n {
        let t = (i as f32) / ((n - 1).max(1) as f32);
        exp_in.push(-30.0 + 60.0 * t);
        pos_in.push(2.0_f32.powf(-20.0 + 40.0 * t));
        log1p_in.push(-0.95 + 25.0 * t);
    }
    (exp_in, pos_in, log1p_in)
}

fn check_f64_pair(
    name: &str,
    src: &[f64],
    into_fn: fn(&[f64], &mut [f64]) -> linearspan_vml::Result<()>,
    in_place_fn: fn(&mut [f64]),
    ref_fn: fn(f64) -> f64,
    max_ulp_limit: u64,
) -> Result<u64, String> {
    let mut dst = vec![0.0_f64; src.len()];
    let mut ip = src.to_vec();
    into_fn(src, &mut dst).map_err(|e| format!("{name}_into: {e}"))?;
    in_place_fn(&mut ip);
    let mut max_ulp = 0_u64;
    for (i, ((&x, &d), &p)) in src.iter().zip(dst.iter()).zip(ip.iter()).enumerate() {
        if d.to_bits() != p.to_bits() && !(d.is_nan() && p.is_nan()) {
            return Err(format!("{name}: into vs in_place bit mismatch at {i}"));
        }
        let u = ulp_f64_vs_ref(d, ref_fn(x))?;
        if u > max_ulp_limit {
            return Err(format!("{name}({x:?}): ULP diff {u} > {max_ulp_limit}"));
        }
        max_ulp = max_ulp.max(u);
    }
    Ok(max_ulp)
}

fn check_f32_pair(
    name: &str,
    src: &[f32],
    into_fn: fn(&[f32], &mut [f32]) -> linearspan_vml::Result<()>,
    in_place_fn: fn(&mut [f32]),
    ref_f64_fn: fn(f64) -> f64,
    max_ulp_limit: f64,
) -> Result<f64, String> {
    let mut dst = vec![0.0_f32; src.len()];
    let mut ip = src.to_vec();
    into_fn(src, &mut dst).map_err(|e| format!("{name}_into: {e}"))?;
    in_place_fn(&mut ip);
    let mut max_ulp = 0.0_f64;
    for (i, ((&x, &d), &p)) in src.iter().zip(dst.iter()).zip(ip.iter()).enumerate() {
        if d.to_bits() != p.to_bits() && !(d.is_nan() && p.is_nan()) {
            return Err(format!("{name}: into vs in_place bit mismatch at {i}"));
        }
        let u = ulp_f32_vs_f64_oracle(d, ref_f64_fn(f64::from(x)))?;
        if u > max_ulp_limit {
            return Err(format!("{name}({x:?}): ULP err {u:.4} > {max_ulp_limit}"));
        }
        max_ulp = max_ulp.max(u);
    }
    Ok(max_ulp)
}

pub(crate) fn run(runner: &mut CovRunner) -> Result<(), String> {
    let n = 257;
    let (exp64, pos64, log1p64) = build_f64_inputs(n);
    let (exp32, pos32, log1p32) = build_f32_inputs(n);
    let pow_y64: Vec<f64> = (0..n)
        .map(|i| -4.5 + 9.0 * (i as f64) / ((n - 1).max(1) as f64))
        .collect();
    let pow_y32: Vec<f32> = pow_y64.iter().map(|&v| v as f32).collect();
    let pow_s64 = 1.375_f64;
    let pow_s32 = 1.375_f32;
    let pow_sv64 = vec![pow_s64; n];
    let pow_sv32 = vec![pow_s32; n];

    // 1. Live differential oracles over all 28 public VML functions.
    let u_exp64 = check_f64_pair(
        "exp_f64",
        &exp64,
        exp_f64_into,
        exp_f64_in_place,
        f64::exp,
        1,
    )?;
    let u_expm164 = check_f64_pair(
        "expm1_f64",
        &exp64,
        expm1_f64_into,
        expm1_f64_in_place,
        f64::exp_m1,
        1,
    )?;
    let u_ln64 = check_f64_pair("ln_f64", &pos64, ln_f64_into, ln_f64_in_place, f64::ln, 1)?;
    let u_log1p64 = check_f64_pair(
        "log1p_f64",
        &log1p64,
        log1p_f64_into,
        log1p_f64_in_place,
        f64::ln_1p,
        1,
    )?;
    let u_sqrt64 = check_f64_pair(
        "sqrt_f64",
        &pos64,
        sqrt_f64_into,
        sqrt_f64_in_place,
        f64::sqrt,
        0,
    )?;

    // pow_f64_{into,in_place} & pow_scalar_f64_{into,in_place}
    let mut p_dst64 = vec![0.0_f64; n];
    let mut p_ip64 = pos64.clone();
    pow_f64_into(&pos64, &pow_y64, &mut p_dst64).map_err(|e| format!("pow_f64_into: {e}"))?;
    pow_f64_in_place(&mut p_ip64, &pow_y64).map_err(|e| format!("pow_f64_in_place: {e}"))?;
    let mut u_pow64 = 0_u64;
    for i in 0..n {
        if p_dst64[i].to_bits() != p_ip64[i].to_bits() {
            return Err(format!("pow_f64: into vs in_place bit mismatch at {i}"));
        }
        let u = ulp_f64_vs_ref(p_dst64[i], pos64[i].powf(pow_y64[i]))?;
        if u > 2 {
            return Err(format!("pow_f64[{i}]: ULP diff {u} > 2"));
        }
        u_pow64 = u_pow64.max(u);
    }
    let mut ps_dst64 = vec![0.0_f64; n];
    let mut ps_ip64 = pos64.clone();
    let mut ps_vec64 = vec![0.0_f64; n];
    pow_scalar_f64_into(&pos64, pow_s64, &mut ps_dst64)
        .map_err(|e| format!("pow_scalar_f64_into: {e}"))?;
    pow_scalar_f64_in_place(&mut ps_ip64, pow_s64);
    pow_f64_into(&pos64, &pow_sv64, &mut ps_vec64).map_err(|e| e.to_string())?;
    for i in 0..n {
        if ps_dst64[i].to_bits() != ps_ip64[i].to_bits()
            || ps_dst64[i].to_bits() != ps_vec64[i].to_bits()
        {
            return Err(format!("pow_scalar_f64: bitwise parity mismatch at {i}"));
        }
        u_pow64 = u_pow64.max(ulp_f64_vs_ref(ps_dst64[i], pos64[i].powf(pow_s64))?);
    }

    let max_u64 = u_exp64
        .max(u_expm164)
        .max(u_ln64)
        .max(u_log1p64)
        .max(u_sqrt64)
        .max(u_pow64);

    let u_exp32 = check_f32_pair(
        "exp_f32",
        &exp32,
        exp_f32_into,
        exp_f32_in_place,
        f64::exp,
        0.999_999,
    )?;
    let u_expm132 = check_f32_pair(
        "expm1_f32",
        &exp32,
        expm1_f32_into,
        expm1_f32_in_place,
        f64::exp_m1,
        0.999_999,
    )?;
    let u_ln32 = check_f32_pair(
        "ln_f32",
        &pos32,
        ln_f32_into,
        ln_f32_in_place,
        f64::ln,
        0.999_999,
    )?;
    let u_log1p32 = check_f32_pair(
        "log1p_f32",
        &log1p32,
        log1p_f32_into,
        log1p_f32_in_place,
        f64::ln_1p,
        0.999_999,
    )?;
    let u_sqrt32 = check_f32_pair(
        "sqrt_f32",
        &pos32,
        sqrt_f32_into,
        sqrt_f32_in_place,
        f64::sqrt,
        0.0,
    )?;

    // pow_f32_{into,in_place} & pow_scalar_f32_{into,in_place}
    let mut p_dst32 = vec![0.0_f32; n];
    let mut p_ip32 = pos32.clone();
    pow_f32_into(&pos32, &pow_y32, &mut p_dst32).map_err(|e| format!("pow_f32_into: {e}"))?;
    pow_f32_in_place(&mut p_ip32, &pow_y32).map_err(|e| format!("pow_f32_in_place: {e}"))?;
    let mut u_pow32 = 0.0_f64;
    for i in 0..n {
        if p_dst32[i].to_bits() != p_ip32[i].to_bits() {
            return Err(format!("pow_f32: into vs in_place bit mismatch at {i}"));
        }
        let exact = f64::from(pos32[i]).powf(f64::from(pow_y32[i]));
        let u = ulp_f32_vs_f64_oracle(p_dst32[i], exact)?;
        if u >= 1.0 {
            return Err(format!("pow_f32[{i}]: ULP err {u:.4} >= 1.0"));
        }
        u_pow32 = u_pow32.max(u);
    }
    let mut ps_dst32 = vec![0.0_f32; n];
    let mut ps_ip32 = pos32.clone();
    let mut ps_vec32 = vec![0.0_f32; n];
    pow_scalar_f32_into(&pos32, pow_s32, &mut ps_dst32)
        .map_err(|e| format!("pow_scalar_f32_into: {e}"))?;
    pow_scalar_f32_in_place(&mut ps_ip32, pow_s32);
    pow_f32_into(&pos32, &pow_sv32, &mut ps_vec32).map_err(|e| e.to_string())?;
    for i in 0..n {
        if ps_dst32[i].to_bits() != ps_ip32[i].to_bits()
            || ps_dst32[i].to_bits() != ps_vec32[i].to_bits()
        {
            return Err(format!("pow_scalar_f32: bitwise parity mismatch at {i}"));
        }
        let exact = f64::from(pos32[i]).powf(f64::from(pow_s32));
        u_pow32 = u_pow32.max(ulp_f32_vs_f64_oracle(ps_dst32[i], exact)?);
    }

    let max_u32 = u_exp32
        .max(u_expm132)
        .max(u_ln32)
        .max(u_log1p32)
        .max(u_sqrt32)
        .max(u_pow32);

    runner.record_oracle(
        "VML Phase-1/2 28 f64/f32 ops (ULP oracle)",
        format!(
            "f64_max_ulp={max_u64} (sqrt={u_sqrt64}, pow={u_pow64}), f32_max_ulp={max_u32:.3} (sqrt={u_sqrt32:.1}, pow={u_pow32:.3})"
        ),
        max_u32.max(max_u64 as f64),
        2.0,
        u_sqrt64 == 0 && u_sqrt32 == 0.0 && u_pow32 < 1.0,
    );

    // 2. Live differential oracles over all 22 Issue #57 Phase-3 VML functions.
    let trig64: Vec<f64> = (0..n)
        .map(|i| -12.0 + 24.0 * (i as f64) / ((n - 1).max(1) as f64))
        .collect();
    let tanh64: Vec<f64> = (0..n)
        .map(|i| -12.0 + 24.0 * (i as f64) / ((n - 1).max(1) as f64))
        .collect();
    let erf64: Vec<f64> = (0..n)
        .map(|i| -5.5 + 11.0 * (i as f64) / ((n - 1).max(1) as f64))
        .collect();
    let erfc64: Vec<f64> = (0..n)
        .map(|i| -5.0 + 17.0 * (i as f64) / ((n - 1).max(1) as f64))
        .collect();
    let trig32: Vec<f32> = trig64.iter().map(|&v| v as f32).collect();
    let tanh32: Vec<f32> = (0..n)
        .map(|i| -8.5_f32 + 17.0_f32 * (i as f32) / ((n - 1).max(1) as f32))
        .collect();
    let erf32: Vec<f32> = (0..n)
        .map(|i| -3.8_f32 + 7.6_f32 * (i as f32) / ((n - 1).max(1) as f32))
        .collect();
    let erfc32: Vec<f32> = (0..n)
        .map(|i| -3.5_f32 + 12.0_f32 * (i as f32) / ((n - 1).max(1) as f32))
        .collect();

    let u_sin64 = check_f64_pair(
        "sin_f64",
        &trig64,
        sin_f64_into,
        sin_f64_in_place,
        f64::sin,
        2,
    )?;
    let u_cos64 = check_f64_pair(
        "cos_f64",
        &trig64,
        cos_f64_into,
        cos_f64_in_place,
        f64::cos,
        2,
    )?;
    let u_tanh64 = check_f64_pair(
        "tanh_f64",
        &tanh64,
        tanh_f64_into,
        tanh_f64_in_place,
        f64::tanh,
        2,
    )?;
    let u_erf64 = check_f64_pair(
        "erf_f64",
        &erf64,
        erf_f64_into,
        erf_f64_in_place,
        scalar_ref_erf_f64,
        2,
    )?;
    let u_erfc64 = check_f64_pair(
        "erfc_f64",
        &erfc64,
        erfc_f64_into,
        erfc_f64_in_place,
        scalar_ref_erfc_f64,
        3,
    )?;

    let mut sc_s64 = vec![0.0_f64; n];
    let mut sc_c64 = vec![0.0_f64; n];
    let mut sep_s64 = vec![0.0_f64; n];
    let mut sep_c64 = vec![0.0_f64; n];
    sincos_f64_into(&trig64, &mut sc_s64, &mut sc_c64)
        .map_err(|e| format!("sincos_f64_into: {e}"))?;
    sin_f64_into(&trig64, &mut sep_s64).map_err(|e| format!("sin_f64_into: {e}"))?;
    cos_f64_into(&trig64, &mut sep_c64).map_err(|e| format!("cos_f64_into: {e}"))?;
    let mut u_sincos64 = 0_u64;
    for i in 0..n {
        if sc_s64[i].to_bits() != sep_s64[i].to_bits()
            || sc_c64[i].to_bits() != sep_c64[i].to_bits()
        {
            return Err(format!("sincos_f64: bitwise parity mismatch at {i}"));
        }
        let (rs, rc) = trig64[i].sin_cos();
        u_sincos64 = u_sincos64
            .max(ulp_f64_vs_ref(sc_s64[i], rs)?)
            .max(ulp_f64_vs_ref(sc_c64[i], rc)?);
    }

    let u_sin32 = check_f32_pair(
        "sin_f32",
        &trig32,
        sin_f32_into,
        sin_f32_in_place,
        f64::sin,
        0.999_999,
    )?;
    let u_cos32 = check_f32_pair(
        "cos_f32",
        &trig32,
        cos_f32_into,
        cos_f32_in_place,
        f64::cos,
        0.999_999,
    )?;
    let u_tanh32 = check_f32_pair(
        "tanh_f32",
        &tanh32,
        tanh_f32_into,
        tanh_f32_in_place,
        f64::tanh,
        0.999_999,
    )?;
    let u_erf32 = check_f32_pair(
        "erf_f32",
        &erf32,
        erf_f32_into,
        erf_f32_in_place,
        scalar_ref_erf_f64,
        0.999_999,
    )?;
    let u_erfc32 = check_f32_pair(
        "erfc_f32",
        &erfc32,
        erfc_f32_into,
        erfc_f32_in_place,
        scalar_ref_erfc_f64,
        0.999_999,
    )?;

    let mut sc_s32 = vec![0.0_f32; n];
    let mut sc_c32 = vec![0.0_f32; n];
    let mut sep_s32 = vec![0.0_f32; n];
    let mut sep_c32 = vec![0.0_f32; n];
    sincos_f32_into(&trig32, &mut sc_s32, &mut sc_c32)
        .map_err(|e| format!("sincos_f32_into: {e}"))?;
    sin_f32_into(&trig32, &mut sep_s32).map_err(|e| format!("sin_f32_into: {e}"))?;
    cos_f32_into(&trig32, &mut sep_c32).map_err(|e| format!("cos_f32_into: {e}"))?;
    let mut u_sincos32 = 0.0_f64;
    for i in 0..n {
        if sc_s32[i].to_bits() != sep_s32[i].to_bits()
            || sc_c32[i].to_bits() != sep_c32[i].to_bits()
        {
            return Err(format!("sincos_f32: bitwise parity mismatch at {i}"));
        }
        let (rs, rc) = f64::from(trig32[i]).sin_cos();
        u_sincos32 = u_sincos32
            .max(ulp_f32_vs_f64_oracle(sc_s32[i], rs)?)
            .max(ulp_f32_vs_f64_oracle(sc_c32[i], rc)?);
    }

    let max_ext64 = u_sin64
        .max(u_cos64)
        .max(u_sincos64)
        .max(u_tanh64)
        .max(u_erf64)
        .max(u_erfc64);
    let max_ext32 = u_sin32
        .max(u_cos32)
        .max(u_sincos32)
        .max(u_tanh32)
        .max(u_erf32)
        .max(u_erfc32);

    runner.record_oracle(
        "VML Phase-3 22 f64/f32 ops (ULP oracle)",
        format!(
            "f64_max_ulp={max_ext64} (sin={u_sin64}, cos={u_cos64}, tanh={u_tanh64}, erf={u_erf64}, erfc={u_erfc64}), f32_max_ulp={max_ext32:.3}"
        ),
        max_ext32.max(max_ext64 as f64),
        3.0,
        max_ext32 < 1.0 && u_sincos64 <= 2,
    );

    // 3. Live differential oracle over all 6 pure-Rust `powi*` functions.
    let powi_in64: Vec<f64> = (0..n)
        .map(|i| {
            let s = if (i & 1) == 0 { 1.0 } else { -1.0 };
            s * (0.25 + 3.5 * (i as f64) / ((n - 1).max(1) as f64))
        })
        .collect();
    let powi_in32: Vec<f32> = powi_in64.iter().map(|&v| v as f32).collect();
    let mut pi_dst64 = vec![0.0_f64; n];
    let mut pi_ip64 = vec![0.0_f64; n];
    let mut pi_dst32 = vec![0.0_f32; n];
    let mut pi_ip32 = vec![0.0_f32; n];
    let mut max_pi64 = 0_u64;
    let mut max_pi32 = 0.0_f64;
    for exp in [i32::MIN, -17, -4, -3, -2, -1, 0, 1, 2, 3, 4, 17] {
        powi_scalar_f64_into(&powi_in64, exp, &mut pi_dst64)
            .map_err(|e| format!("powi_scalar_f64_into({exp}): {e}"))?;
        pi_ip64.copy_from_slice(&powi_in64);
        powi_scalar_f64_in_place(&mut pi_ip64, exp);
        powi_scalar_f32_into(&powi_in32, exp, &mut pi_dst32)
            .map_err(|e| format!("powi_scalar_f32_into({exp}): {e}"))?;
        pi_ip32.copy_from_slice(&powi_in32);
        powi_scalar_f32_in_place(&mut pi_ip32, exp);
        for i in 0..n {
            let s64 = powi_f64(powi_in64[i], exp);
            if pi_dst64[i].to_bits() != s64.to_bits() || pi_ip64[i].to_bits() != s64.to_bits() {
                return Err(format!("powi_f64(exp={exp})[{i}]: bitwise parity mismatch"));
            }
            let s32 = powi_f32(powi_in32[i], exp);
            if pi_dst32[i].to_bits() != s32.to_bits() || pi_ip32[i].to_bits() != s32.to_bits() {
                return Err(format!("powi_f32(exp={exp})[{i}]: bitwise parity mismatch"));
            }
            if exp != i32::MIN {
                let u64_err = ulp_f64_vs_ref(pi_dst64[i], powi_in64[i].powi(exp))?;
                let lim64 = u64::from(exp.unsigned_abs()).max(1);
                if u64_err > lim64 {
                    return Err(format!("powi_f64(exp={exp})[{i}]: ULP {u64_err} > {lim64}"));
                }
                max_pi64 = max_pi64.max(u64_err);

                let u32_err =
                    ulp_f32_vs_f64_oracle(pi_dst32[i], f64::from(powi_in32[i]).powi(exp))?;
                let lim32 = f64::from(exp.unsigned_abs()).max(1.0) + 0.5;
                if u32_err > lim32 {
                    return Err(format!(
                        "powi_f32(exp={exp})[{i}]: ULP {u32_err:.3} > {lim32}"
                    ));
                }
                max_pi32 = max_pi32.max(u32_err);
            }
        }
    }
    let rescue_ok = powi_f64(2.0, -1074).to_bits() == 1_u64
        && powi_f64(f64::from_bits(0x1ff0_0000_0000_0001), -2).to_bits() == 0x7fef_ffff_ffff_fffc
        && powi_f32(2.0, -149).to_bits() == 1_u32
        && powi_f32(f32::from_bits(0x1f80_0001), -2).to_bits() == 0x7f7f_fffc;
    runner.record_oracle(
        "VML powi 6 f64/f32 ops (ULP + rescue oracle)",
        format!("f64_max_ulp={max_pi64}, f32_max_ulp={max_pi32:.3}, rescue={rescue_ok}"),
        max_pi32.max(max_pi64 as f64),
        17.5,
        rescue_ok,
    );

    if runner.bench_enabled() {
        let mut d64 = vec![0.0_f64; n];
        let mut ip64 = vec![0.0_f64; n];
        let mut ref64 = vec![0.0_f64; n];

        let (t_ls, t_ref) = pair(
            1,
            6,
            8,
            || {
                exp_f64_into(black_box(&exp64), &mut d64).map_err(|e| e.to_string())?;
                ip64.copy_from_slice(&exp64);
                exp_f64_in_place(&mut ip64);
                expm1_f64_into(black_box(&exp64), &mut d64).map_err(|e| e.to_string())?;
                ip64.copy_from_slice(&exp64);
                expm1_f64_in_place(&mut ip64);
                ln_f64_into(black_box(&pos64), &mut d64).map_err(|e| e.to_string())?;
                ip64.copy_from_slice(&pos64);
                ln_f64_in_place(&mut ip64);
                log1p_f64_into(black_box(&log1p64), &mut d64).map_err(|e| e.to_string())?;
                ip64.copy_from_slice(&log1p64);
                log1p_f64_in_place(&mut ip64);
                sqrt_f64_into(black_box(&pos64), &mut d64).map_err(|e| e.to_string())?;
                ip64.copy_from_slice(&pos64);
                sqrt_f64_in_place(&mut ip64);
                pow_f64_into(black_box(&pos64), black_box(&pow_y64), &mut d64)
                    .map_err(|e| e.to_string())?;
                ip64.copy_from_slice(&pos64);
                pow_f64_in_place(&mut ip64, black_box(&pow_y64)).map_err(|e| e.to_string())?;
                pow_scalar_f64_into(black_box(&pos64), black_box(pow_s64), &mut d64)
                    .map_err(|e| e.to_string())?;
                ip64.copy_from_slice(&pos64);
                pow_scalar_f64_in_place(&mut ip64, black_box(pow_s64));
                black_box((&d64, &ip64));
                Ok(())
            },
            || {
                for (&x, y) in black_box(&exp64).iter().zip(ref64.iter_mut()) {
                    *y = x.exp();
                }
                for (&x, y) in black_box(&exp64).iter().zip(ref64.iter_mut()) {
                    *y = x.exp_m1();
                }
                for (&x, y) in black_box(&pos64).iter().zip(ref64.iter_mut()) {
                    *y = x.ln();
                }
                for (&x, y) in black_box(&log1p64).iter().zip(ref64.iter_mut()) {
                    *y = x.ln_1p();
                }
                for (&x, y) in black_box(&pos64).iter().zip(ref64.iter_mut()) {
                    *y = x.sqrt();
                }
                for ((&x, &e), y) in black_box(&pos64)
                    .iter()
                    .zip(black_box(&pow_y64))
                    .zip(ref64.iter_mut())
                {
                    *y = x.powf(e);
                }
                for (&x, y) in black_box(&pos64).iter().zip(ref64.iter_mut()) {
                    *y = x.powf(black_box(pow_s64));
                }
                black_box(&ref64);
                Ok(())
            },
        )?;
        runner.record_bench(
            "vml all 14 f64 ops (into+in_place) n=257",
            t_ls,
            t_ref,
            Baseline::StdLibm,
        );

        let mut d32 = vec![0.0_f32; n];
        let mut ip32 = vec![0.0_f32; n];
        let mut ref32 = vec![0.0_f32; n];
        let (t_ls, t_ref) = pair(
            1,
            6,
            8,
            || {
                exp_f32_into(black_box(&exp32), &mut d32).map_err(|e| e.to_string())?;
                ip32.copy_from_slice(&exp32);
                exp_f32_in_place(&mut ip32);
                expm1_f32_into(black_box(&exp32), &mut d32).map_err(|e| e.to_string())?;
                ip32.copy_from_slice(&exp32);
                expm1_f32_in_place(&mut ip32);
                ln_f32_into(black_box(&pos32), &mut d32).map_err(|e| e.to_string())?;
                ip32.copy_from_slice(&pos32);
                ln_f32_in_place(&mut ip32);
                log1p_f32_into(black_box(&log1p32), &mut d32).map_err(|e| e.to_string())?;
                ip32.copy_from_slice(&log1p32);
                log1p_f32_in_place(&mut ip32);
                sqrt_f32_into(black_box(&pos32), &mut d32).map_err(|e| e.to_string())?;
                ip32.copy_from_slice(&pos32);
                sqrt_f32_in_place(&mut ip32);
                pow_f32_into(black_box(&pos32), black_box(&pow_y32), &mut d32)
                    .map_err(|e| e.to_string())?;
                ip32.copy_from_slice(&pos32);
                pow_f32_in_place(&mut ip32, black_box(&pow_y32)).map_err(|e| e.to_string())?;
                pow_scalar_f32_into(black_box(&pos32), black_box(pow_s32), &mut d32)
                    .map_err(|e| e.to_string())?;
                ip32.copy_from_slice(&pos32);
                pow_scalar_f32_in_place(&mut ip32, black_box(pow_s32));
                black_box((&d32, &ip32));
                Ok(())
            },
            || {
                for (&x, y) in black_box(&exp32).iter().zip(ref32.iter_mut()) {
                    *y = x.exp();
                }
                for (&x, y) in black_box(&exp32).iter().zip(ref32.iter_mut()) {
                    *y = x.exp_m1();
                }
                for (&x, y) in black_box(&pos32).iter().zip(ref32.iter_mut()) {
                    *y = x.ln();
                }
                for (&x, y) in black_box(&log1p32).iter().zip(ref32.iter_mut()) {
                    *y = x.ln_1p();
                }
                for (&x, y) in black_box(&pos32).iter().zip(ref32.iter_mut()) {
                    *y = x.sqrt();
                }
                for ((&x, &e), y) in black_box(&pos32)
                    .iter()
                    .zip(black_box(&pow_y32))
                    .zip(ref32.iter_mut())
                {
                    *y = x.powf(e);
                }
                for (&x, y) in black_box(&pos32).iter().zip(ref32.iter_mut()) {
                    *y = x.powf(black_box(pow_s32));
                }
                black_box(&ref32);
                Ok(())
            },
        )?;
        runner.record_bench(
            "vml all 14 f32 ops (into+in_place) n=257",
            t_ls,
            t_ref,
            Baseline::StdLibm,
        );

        let mut d64_b = vec![0.0_f64; n];
        let mut ref64_b = vec![0.0_f64; n];
        let (t_ls, t_ref) = pair(
            1,
            6,
            8,
            || {
                sin_f64_into(black_box(&trig64), &mut d64).map_err(|e| e.to_string())?;
                ip64.copy_from_slice(&trig64);
                sin_f64_in_place(&mut ip64);
                cos_f64_into(black_box(&trig64), &mut d64).map_err(|e| e.to_string())?;
                ip64.copy_from_slice(&trig64);
                cos_f64_in_place(&mut ip64);
                sincos_f64_into(black_box(&trig64), &mut d64, &mut d64_b)
                    .map_err(|e| e.to_string())?;
                tanh_f64_into(black_box(&tanh64), &mut d64).map_err(|e| e.to_string())?;
                ip64.copy_from_slice(&tanh64);
                tanh_f64_in_place(&mut ip64);
                erf_f64_into(black_box(&erf64), &mut d64).map_err(|e| e.to_string())?;
                ip64.copy_from_slice(&erf64);
                erf_f64_in_place(&mut ip64);
                erfc_f64_into(black_box(&erfc64), &mut d64).map_err(|e| e.to_string())?;
                ip64.copy_from_slice(&erfc64);
                erfc_f64_in_place(&mut ip64);
                black_box((&d64, &d64_b, &ip64));
                Ok(())
            },
            || {
                for (&x, y) in black_box(&trig64).iter().zip(ref64.iter_mut()) {
                    *y = x.sin();
                }
                for (&x, y) in black_box(&trig64).iter().zip(ref64.iter_mut()) {
                    *y = x.cos();
                }
                for ((&x, ys), yc) in black_box(&trig64)
                    .iter()
                    .zip(ref64.iter_mut())
                    .zip(ref64_b.iter_mut())
                {
                    let (s, c) = x.sin_cos();
                    *ys = s;
                    *yc = c;
                }
                for (&x, y) in black_box(&tanh64).iter().zip(ref64.iter_mut()) {
                    *y = x.tanh();
                }
                for (&x, y) in black_box(&erf64).iter().zip(ref64.iter_mut()) {
                    *y = scalar_ref_erf_f64(x);
                }
                for (&x, y) in black_box(&erfc64).iter().zip(ref64.iter_mut()) {
                    *y = scalar_ref_erfc_f64(x);
                }
                black_box((&ref64, &ref64_b));
                Ok(())
            },
        )?;
        runner.record_bench(
            "vml phase-3 11 f64 ops (trig/tanh/erf/erfc) n=257",
            t_ls,
            t_ref,
            Baseline::StdLibm,
        );

        let mut d32_b = vec![0.0_f32; n];
        let mut ref32_b = vec![0.0_f32; n];
        let (t_ls, t_ref) = pair(
            1,
            6,
            8,
            || {
                sin_f32_into(black_box(&trig32), &mut d32).map_err(|e| e.to_string())?;
                ip32.copy_from_slice(&trig32);
                sin_f32_in_place(&mut ip32);
                cos_f32_into(black_box(&trig32), &mut d32).map_err(|e| e.to_string())?;
                ip32.copy_from_slice(&trig32);
                cos_f32_in_place(&mut ip32);
                sincos_f32_into(black_box(&trig32), &mut d32, &mut d32_b)
                    .map_err(|e| e.to_string())?;
                tanh_f32_into(black_box(&tanh32), &mut d32).map_err(|e| e.to_string())?;
                ip32.copy_from_slice(&tanh32);
                tanh_f32_in_place(&mut ip32);
                erf_f32_into(black_box(&erf32), &mut d32).map_err(|e| e.to_string())?;
                ip32.copy_from_slice(&erf32);
                erf_f32_in_place(&mut ip32);
                erfc_f32_into(black_box(&erfc32), &mut d32).map_err(|e| e.to_string())?;
                ip32.copy_from_slice(&erfc32);
                erfc_f32_in_place(&mut ip32);
                black_box((&d32, &d32_b, &ip32));
                Ok(())
            },
            || {
                for (&x, y) in black_box(&trig32).iter().zip(ref32.iter_mut()) {
                    *y = x.sin();
                }
                for (&x, y) in black_box(&trig32).iter().zip(ref32.iter_mut()) {
                    *y = x.cos();
                }
                for ((&x, ys), yc) in black_box(&trig32)
                    .iter()
                    .zip(ref32.iter_mut())
                    .zip(ref32_b.iter_mut())
                {
                    let (s, c) = x.sin_cos();
                    *ys = s;
                    *yc = c;
                }
                for (&x, y) in black_box(&tanh32).iter().zip(ref32.iter_mut()) {
                    *y = x.tanh();
                }
                for (&x, y) in black_box(&erf32).iter().zip(ref32.iter_mut()) {
                    *y = scalar_ref_erf_f32(x);
                }
                for (&x, y) in black_box(&erfc32).iter().zip(ref32.iter_mut()) {
                    *y = scalar_ref_erfc_f32(x);
                }
                black_box((&ref32, &ref32_b));
                Ok(())
            },
        )?;
        runner.record_bench(
            "vml phase-3 11 f32 ops (trig/tanh/erf/erfc) n=257",
            t_ls,
            t_ref,
            Baseline::StdLibm,
        );

        let (t_ls, t_ref) = pair(
            1,
            6,
            16,
            || {
                let mut acc64 = 0.0_f64;
                let mut acc32 = 0.0_f32;
                for &exp in &[-2_i32, 3, 17, -17] {
                    powi_scalar_f64_into(black_box(&powi_in64), black_box(exp), &mut d64)
                        .map_err(|e| e.to_string())?;
                    ip64.copy_from_slice(&powi_in64);
                    powi_scalar_f64_in_place(&mut ip64, black_box(exp));
                    acc64 += powi_f64(black_box(powi_in64[0]), black_box(exp));

                    powi_scalar_f32_into(black_box(&powi_in32), black_box(exp), &mut d32)
                        .map_err(|e| e.to_string())?;
                    ip32.copy_from_slice(&powi_in32);
                    powi_scalar_f32_in_place(&mut ip32, black_box(exp));
                    acc32 += powi_f32(black_box(powi_in32[0]), black_box(exp));
                }
                black_box((&d64, &ip64, &d32, &ip32, acc64, acc32));
                Ok(())
            },
            || {
                let mut acc64 = 0.0_f64;
                let mut acc32 = 0.0_f32;
                for &exp in &[-2_i32, 3, 17, -17] {
                    for (&x, y) in black_box(&powi_in64).iter().zip(ref64.iter_mut()) {
                        *y = x.powi(black_box(exp));
                    }
                    acc64 += black_box(powi_in64[0]).powi(black_box(exp));
                    for (&x, y) in black_box(&powi_in32).iter().zip(ref32.iter_mut()) {
                        *y = x.powi(black_box(exp));
                    }
                    acc32 += black_box(powi_in32[0]).powi(black_box(exp));
                }
                black_box((&ref64, &ref32, acc64, acc32));
                Ok(())
            },
        )?;
        runner.record_bench(
            "vml powi all 6 f64/f32 ops n=257",
            t_ls,
            t_ref,
            Baseline::StdLibm,
        );
    }

    Ok(())
}
