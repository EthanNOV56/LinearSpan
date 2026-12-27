//! Oracle and benchmark coverage for all 20 `linearspan-vml` public functions.

use std::hint::black_box;

use linearspan_vml::{
    exp_f32_in_place, exp_f32_into, exp_f64_in_place, exp_f64_into, expm1_f32_in_place,
    expm1_f32_into, expm1_f64_in_place, expm1_f64_into, ln_f32_in_place, ln_f32_into,
    ln_f64_in_place, ln_f64_into, log1p_f32_in_place, log1p_f32_into, log1p_f64_in_place,
    log1p_f64_into, sqrt_f32_in_place, sqrt_f32_into, sqrt_f64_in_place, sqrt_f64_into,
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

    // 1. Live differential oracles over all 20 public VML functions.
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
    let max_u64 = u_exp64
        .max(u_expm164)
        .max(u_ln64)
        .max(u_log1p64)
        .max(u_sqrt64);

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
    let max_u32 = u_exp32
        .max(u_expm132)
        .max(u_ln32)
        .max(u_log1p32)
        .max(u_sqrt32);

    runner.record_oracle(
        "VML all 20 f64/f32 ops (ULP oracle)",
        format!(
            "f64_max_ulp={max_u64} (sqrt={u_sqrt64}), f32_max_ulp={max_u32:.3} (sqrt={u_sqrt32:.1})"
        ),
        max_u32.max(max_u64 as f64),
        1.0,
        u_sqrt64 == 0 && u_sqrt32 == 0.0,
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
                black_box(&ref64);
                Ok(())
            },
        )?;
        runner.record_bench(
            "vml all 10 f64 ops (into+in_place) n=257",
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
                black_box(&ref32);
                Ok(())
            },
        )?;
        runner.record_bench(
            "vml all 10 f32 ops (into+in_place) n=257",
            t_ls,
            t_ref,
            Baseline::StdLibm,
        );
    }

    Ok(())
}
