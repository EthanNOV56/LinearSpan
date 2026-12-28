//! Oracle and benchmark coverage for all 28 `linearspan-vml` public functions.

use std::hint::black_box;

use linearspan_vml::{
    exp_f32_in_place, exp_f32_into, exp_f64_in_place, exp_f64_into, expm1_f32_in_place,
    expm1_f32_into, expm1_f64_in_place, expm1_f64_into, ln_f32_in_place, ln_f32_into,
    ln_f64_in_place, ln_f64_into, log1p_f32_in_place, log1p_f32_into, log1p_f64_in_place,
    log1p_f64_into, pow_f32_in_place, pow_f32_into, pow_f64_in_place, pow_f64_into,
    pow_scalar_f32_in_place, pow_scalar_f32_into, pow_scalar_f64_in_place, pow_scalar_f64_into,
    sqrt_f32_in_place, sqrt_f32_into, sqrt_f64_in_place, sqrt_f64_into,
};

use crate::bench::Baseline;
use crate::timing::pair;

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
        "VML all 28 f64/f32 ops (ULP oracle)",
        format!(
            "f64_max_ulp={max_u64} (sqrt={u_sqrt64}, pow={u_pow64}), f32_max_ulp={max_u32:.3} (sqrt={u_sqrt32:.1}, pow={u_pow32:.3})"
        ),
        max_u32.max(max_u64 as f64),
        2.0,
        u_sqrt64 == 0 && u_sqrt32 == 0.0 && u_pow32 < 1.0,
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
    }

    Ok(())
}
