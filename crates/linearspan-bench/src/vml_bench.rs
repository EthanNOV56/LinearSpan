//! Wave 6 & Wave 8 paired VML benchmarks (`--bench-vml` / `--bench-vml-tsv`) comparing all 28
//! public `linearspan-vml` functions (`{exp, expm1, ln, log1p, sqrt, pow, pow_scalar}` x
//! `{f64, f32}` x `{into, in_place}`) against Rust scalar `std` (`libm`) across
//! `n in {16, 64, 256, 257, 4096, 100_000}` with out-of-timer `< 1.0 ULP` validation and
//! canonical 17-column TSV telemetry.

#![allow(
    clippy::print_stdout,
    reason = "CLI benchmark harness emits human-readable timing tables and TSV rows to stdout"
)]

use std::hint::black_box;

use linearspan_vml::{
    exp_f32_in_place, exp_f32_into, exp_f64_in_place, exp_f64_into, expm1_f32_in_place,
    expm1_f32_into, expm1_f64_in_place, expm1_f64_into, ln_f32_in_place, ln_f32_into,
    ln_f64_in_place, ln_f64_into, log1p_f32_in_place, log1p_f32_into, log1p_f64_in_place,
    log1p_f64_into, pow_f32_in_place, pow_f32_into, pow_f64_in_place, pow_f64_into,
    pow_scalar_f32_in_place, pow_scalar_f32_into, pow_scalar_f64_in_place, pow_scalar_f64_into,
    sqrt_f32_in_place, sqrt_f32_into, sqrt_f64_in_place, sqrt_f64_into,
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

    fn row(self, label: &str, ls: &Timing, other: &Timing, n: usize) {
        if self.tsv {
            println!(
                "vml\t11\t1\t{label}\ttrue\t{}\t{}\t{}\t{}\tstd-libm\trequired\t1\tpass\t{}\t{}\t{}\t{}",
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
            "{:<48} | {:>10} ({:>10}) {:>11} | {:>10} ({:>10}) {:>11} | {:>6.2}x | std-libm",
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
        rep.row(&format!("{op}_f64_into n={n}"), &t_ls, &t_ref, n);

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
        rep.row(&format!("{op}_f64_in_place n={n}"), &t_ls_ip, &t_ref_ip, n);
    }
    Ok(())
}

fn bench_f32_op(
    rep: VmlReporter,
    op: &str,
    into_fn: fn(&[f32], &mut [f32]) -> linearspan_vml::Result<()>,
    in_place_fn: fn(&mut [f32]),
    ref_f32_fn: fn(f32) -> f32,
    ref_f64_fn: fn(f64) -> f64,
    exact_zero_ulp: bool,
) -> Result<(), String> {
    for &n in VML_LENGTHS {
        let src = gen_f32_fixture(op, n);
        let mut dst_ls = vec![0.0_f32; n];
        let mut dst_ref = vec![0.0_f32; n];
        into_fn(&src, &mut dst_ls).map_err(|e| format!("{op}_f32_into: {e}"))?;
        validate_f32(
            &format!("{op}_f32_into n={n}"),
            &src,
            &dst_ls,
            ref_f64_fn,
            exact_zero_ulp,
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
                    *y = ref_f32_fn(x);
                }
                black_box(&dst_ref);
                Ok(())
            },
        )?;
        rep.row(&format!("{op}_f32_into n={n}"), &t_ls, &t_ref, n);

        let mut ip_ls = src.clone();
        in_place_fn(&mut ip_ls);
        validate_f32(
            &format!("{op}_f32_in_place n={n}"),
            &src,
            &ip_ls,
            ref_f64_fn,
            exact_zero_ulp,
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
                    *y = ref_f32_fn(*y);
                }
                black_box(&ip_ref);
                Ok(())
            },
        )?;
        rep.row(&format!("{op}_f32_in_place n={n}"), &t_ls_ip, &t_ref_ip, n);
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
        rep.row(&format!("pow_f64_into n={n}"), &t_ls, &t_ref, n);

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
        rep.row(&format!("pow_f64_in_place n={n}"), &t_ls_ip, &t_ref_ip, n);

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
        rep.row(&format!("pow_scalar_f64_into n={n}"), &t_ls_s, &t_ref_s, n);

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
        rep.row(&format!("pow_f32_into n={n}"), &t_ls, &t_ref, n);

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
        rep.row(&format!("pow_f32_in_place n={n}"), &t_ls_ip, &t_ref_ip, n);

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
        rep.row(&format!("pow_scalar_f32_into n={n}"), &t_ls_s, &t_ref_s, n);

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

    // Compare against platform `std-libm` with a 3-ULP sanity bound (`0` for `sqrt`), because
    // host C runtime `libm` implementations (e.g. Windows UCRT `expm1`) can deviate by > 1.5 ULP.
    // Authoritative `< 1.0 ULP` certification is enforced by `--scipy` (110-digit Decimal) and
    // `linearspan-vml --release --test exhaustive_f32`.
    rep.section("Wave 6 (#43): linearspan-vml f64 vs Rust std libm");
    bench_f64_op(rep, "exp", exp_f64_into, exp_f64_in_place, f64::exp, 3)?;
    bench_f64_op(
        rep,
        "expm1",
        expm1_f64_into,
        expm1_f64_in_place,
        f64::exp_m1,
        3,
    )?;
    bench_f64_op(rep, "ln", ln_f64_into, ln_f64_in_place, f64::ln, 3)?;
    bench_f64_op(
        rep,
        "log1p",
        log1p_f64_into,
        log1p_f64_in_place,
        f64::ln_1p,
        3,
    )?;
    bench_f64_op(rep, "sqrt", sqrt_f64_into, sqrt_f64_in_place, f64::sqrt, 0)?;
    bench_pow_f64(rep)?;

    rep.section("Wave 6 (#43): linearspan-vml f32 vs Rust std libm");
    bench_f32_op(
        rep,
        "exp",
        exp_f32_into,
        exp_f32_in_place,
        f32::exp,
        f64::exp,
        false,
    )?;
    bench_f32_op(
        rep,
        "expm1",
        expm1_f32_into,
        expm1_f32_in_place,
        f32::exp_m1,
        f64::exp_m1,
        false,
    )?;
    bench_f32_op(
        rep,
        "ln",
        ln_f32_into,
        ln_f32_in_place,
        f32::ln,
        f64::ln,
        false,
    )?;
    bench_f32_op(
        rep,
        "log1p",
        log1p_f32_into,
        log1p_f32_in_place,
        f32::ln_1p,
        f64::ln_1p,
        false,
    )?;
    bench_f32_op(
        rep,
        "sqrt",
        sqrt_f32_into,
        sqrt_f32_in_place,
        f32::sqrt,
        f64::sqrt,
        true,
    )?;
    bench_pow_f32(rep)?;

    Ok(())
}
