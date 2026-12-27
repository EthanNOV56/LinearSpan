//! Wave 5 paired FFT, RFFT, and DCT-II/III benchmarks (`--bench-fft` / `--bench-fft-tsv`)
//! with out-of-timer `<= 1e-13` validation and canonical 17-column TSV telemetry.
//!
//! Workloads:
//! - 1D complex FFT (`FftPlan::exec_split_into`): power-of-2 (`64, 256, 1024, 4096, 65536`),
//!   mixed-radix (`120, 1000`), and prime (`97, 997`).
//! - 1D RFFT / IRFFT (`RfftPlan::rfft_split_into`, `irfft_split_into`): `256, 1024, 4096`.
//! - 1D DCT-II / IDCT-II (`DctPlan::dct2_into`, `idct2_into`): `256, 1024, 4096`.
//! - Batched 1T (`Par::Seq`) and 4T (`Par::Threads(4)`): `1024 x 64` and `4096 x 32`.

#![allow(
    clippy::print_stdout,
    reason = "CLI benchmark harness emits human-readable timing tables and TSV rows to stdout"
)]

use std::hint::black_box;

use linearspan::{Mat, Par, Workspace};
use linearspan_fft::{DctNorm, DctPlan, FftDirection, FftNorm, FftPlan, RfftPlan};

use crate::bench::fmt_time;
use crate::timing::{Timing, pair};

const FFT_TOL: f64 = 1e-13;

const FFT_TSV_HEADER: &str = concat!(
    "suite\tregime\tthreads_requested\tworkload\tcomparable\tls_median_ns\tls_min_ns\t",
    "baseline_median_ns\tbaseline_min_ns\tbaseline\trole\tbaseline_version\tvalidation\t",
    "warmup_samples\tinner_iters\tls_elapsed_ns\tbaseline_elapsed_ns"
);

#[derive(Clone, Copy)]
struct FftReporter {
    tsv: bool,
    threads: usize,
}

impl FftReporter {
    fn section(self, title: &str) {
        if self.tsv {
            return;
        }
        println!("\n=== {title} ===");
        println!(
            "{:<52} | {:<35} | {:<35} | {:>7} | Baseline",
            "Workload", "linearspan med (min) GF/s", "baseline med (min) GF/s", "ref/ls"
        );
        println!("{}", "-".repeat(152));
    }

    fn row(
        self,
        label: &str,
        ls: &Timing,
        other: &Timing,
        flops: Option<f64>,
        base_id: &str,
        base_ver: &str,
    ) {
        if self.tsv {
            println!(
                "fft\t10\t{}\t{label}\ttrue\t{}\t{}\t{}\t{}\t{base_id}\trequired\t{base_ver}\tpass\t{}\t{}\t{}\t{}",
                self.threads,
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
        let rate = |t: &Timing| {
            flops.map_or_else(
                || "          -".to_owned(),
                |fl| format!("{:6.2} GF/s", fl / t.median_ns),
            )
        };
        println!(
            "{:<52} | {:>10} ({:>10}) {:>11} | {:>10} ({:>10}) {:>11} | {:>6.2}x | {base_id} {base_ver}",
            label,
            fmt_time(ls.median_ns),
            fmt_time(ls.min_ns),
            rate(ls),
            fmt_time(other.median_ns),
            fmt_time(other.min_ns),
            rate(other),
            other.median_ns / ls.median_ns,
        );
    }
}

/// Independent pure-Rust scalar Cooley-Tukey radix-2 FFT reference (in-place, bit-reversed).
fn scalar_radix2_fft(re: &mut [f64], im: &mut [f64], inverse: bool) {
    let n = re.len();
    debug_assert!(n.is_power_of_two());
    let mut j = 0_usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }
    let sign = if inverse { 1.0 } else { -1.0 };
    let mut len = 2_usize;
    while len <= n {
        let half = len >> 1;
        let ang = sign * core::f64::consts::TAU / (len as f64);
        let (w_step_i, w_step_r) = ang.sin_cos();
        let mut start = 0_usize;
        while start < n {
            let mut wr = 1.0_f64;
            let mut wi = 0.0_f64;
            for k in 0..half {
                // Periodically re-anchor twiddle recurrence to prevent phase drift at large N.
                if k > 0 && (k & 31) == 0 {
                    let (s, c) = ((k as f64) * ang).sin_cos();
                    wr = c;
                    wi = s;
                }
                let u_idx = start + k;
                let v_idx = u_idx + half;
                let vr = re[v_idx];
                let vi = im[v_idx];
                let tr = wr * vr - wi * vi;
                let ti = wr * vi + wi * vr;
                let ur = re[u_idx];
                let ui = im[u_idx];
                re[u_idx] = ur + tr;
                im[u_idx] = ui + ti;
                re[v_idx] = ur - tr;
                im[v_idx] = ui - ti;
                let next_wr = wr * w_step_r - wi * w_step_i;
                wi = wr * w_step_i + wi * w_step_r;
                wr = next_wr;
            }
            start += len;
        }
        len <<= 1;
    }
    if inverse {
        let inv_n = 1.0 / (n as f64);
        for v in re.iter_mut() {
            *v *= inv_n;
        }
        for v in im.iter_mut() {
            *v *= inv_n;
        }
    }
}

/// Independent pure-Rust scalar Bluestein chirp-Z FFT over `scalar_radix2_fft` for arbitrary `n`.
struct ScalarBluesteinRef {
    n: usize,
    m: usize,
    chirp_re: Vec<f64>,
    chirp_im: Vec<f64>,
    b_fft_re: Vec<f64>,
    b_fft_im: Vec<f64>,
}

impl ScalarBluesteinRef {
    fn new(n: usize) -> Self {
        let m = (2 * n - 1).next_power_of_two();
        let mut chirp_re = vec![0.0_f64; n];
        let mut chirp_im = vec![0.0_f64; n];
        for k in 0..n {
            let kk = ((k as u128) * (k as u128)) % ((2 * n) as u128);
            let ang = -core::f64::consts::PI * (kk as f64) / (n as f64);
            let (s, c) = ang.sin_cos();
            chirp_re[k] = c;
            chirp_im[k] = s;
        }
        let mut b_fft_re = vec![0.0_f64; m];
        let mut b_fft_im = vec![0.0_f64; m];
        b_fft_re[0] = chirp_re[0];
        b_fft_im[0] = -chirp_im[0];
        for k in 1..n {
            b_fft_re[k] = chirp_re[k];
            b_fft_im[k] = -chirp_im[k];
            b_fft_re[m - k] = chirp_re[k];
            b_fft_im[m - k] = -chirp_im[k];
        }
        scalar_radix2_fft(&mut b_fft_re, &mut b_fft_im, false);
        Self {
            n,
            m,
            chirp_re,
            chirp_im,
            b_fft_re,
            b_fft_im,
        }
    }

    fn exec_fwd(
        &self,
        in_re: &[f64],
        in_im: &[f64],
        out_re: &mut [f64],
        out_im: &mut [f64],
        buf_re: &mut [f64],
        buf_im: &mut [f64],
    ) {
        buf_re.fill(0.0);
        buf_im.fill(0.0);
        for k in 0..self.n {
            let xr = in_re[k];
            let xi = in_im[k];
            let cr = self.chirp_re[k];
            let ci = self.chirp_im[k];
            buf_re[k] = xr * cr - xi * ci;
            buf_im[k] = xr * ci + xi * cr;
        }
        scalar_radix2_fft(buf_re, buf_im, false);
        for k in 0..self.m {
            let ar = buf_re[k];
            let ai = buf_im[k];
            let br = self.b_fft_re[k];
            let bi = self.b_fft_im[k];
            buf_re[k] = ar * br - ai * bi;
            buf_im[k] = ar * bi + ai * br;
        }
        scalar_radix2_fft(buf_re, buf_im, true);
        for k in 0..self.n {
            let yr = buf_re[k];
            let yi = buf_im[k];
            let cr = self.chirp_re[k];
            let ci = self.chirp_im[k];
            out_re[k] = yr * cr - yi * ci;
            out_im[k] = yr * ci + yi * cr;
        }
    }
}

fn rel_l2_split(ar: &[f64], ai: &[f64], br: &[f64], bi: &[f64]) -> f64 {
    let mut num = 0.0_f64;
    let mut den = 0.0_f64;
    for (((&xr, &xi), &yr), &yi) in ar.iter().zip(ai.iter()).zip(br.iter()).zip(bi.iter()) {
        let dr = xr - yr;
        let di = xi - yi;
        num += dr * dr + di * di;
        den += yr * yr + yi * yi;
    }
    (num / den.max(1e-300)).sqrt()
}

fn rel_l2_real(a: &[f64], b: &[f64]) -> f64 {
    let mut num = 0.0_f64;
    let mut den = 0.0_f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let d = x - y;
        num += d * d;
        den += y * y;
    }
    (num / den.max(1e-300)).sqrt()
}

fn check_fft_err(label: &str, err: f64) -> Result<(), String> {
    if err.is_finite() && err <= FFT_TOL {
        Ok(())
    } else {
        Err(format!("{label}: rel_l2 {err:.3e} > tol {FFT_TOL:.0e}"))
    }
}

fn gen_signal(n: usize, seed: usize) -> (Vec<f64>, Vec<f64>) {
    let re: Vec<f64> = (0..n)
        .map(|i| (((i * 19 + seed * 7 + 5) % 97) as f64) * 0.037 - 1.75)
        .collect();
    let im: Vec<f64> = (0..n)
        .map(|i| (((i * 11 + seed * 13 + 3) % 89) as f64) * 0.041 - 1.80)
        .collect();
    (re, im)
}

fn bench_1d_complex(rep: FftReporter) -> Result<(), String> {
    rep.section("Wave 5 (#45): 1D Complex FFT (power-of-2, mixed-radix, prime)");
    let mut ws = Workspace::new();

    for &(n, inner, kind) in &[
        (64_usize, 64_usize, "pow2"),
        (256, 32, "pow2"),
        (1024, 8, "pow2"),
        (4096, 4, "pow2"),
        (65536, 1, "pow2"),
        (120, 16, "mixed"),
        (1000, 4, "mixed"),
        (97, 16, "prime"),
        (997, 4, "prime"),
    ] {
        let plan = FftPlan::new(n).map_err(|e| e.to_string())?;
        let (in_re, in_im) = gen_signal(n, n);
        let mut ls_re = vec![0.0_f64; n];
        let mut ls_im = vec![0.0_f64; n];
        let mut ref_re = vec![0.0_f64; n];
        let mut ref_im = vec![0.0_f64; n];
        let flops = 5.0 * (n as f64) * (n as f64).log2();

        plan.exec_split_into(
            FftDirection::Forward,
            FftNorm::Backward,
            &in_re,
            &in_im,
            &mut ls_re,
            &mut ls_im,
            &mut ws,
        )
        .map_err(|e| e.to_string())?;

        if n.is_power_of_two() {
            ref_re.copy_from_slice(&in_re);
            ref_im.copy_from_slice(&in_im);
            scalar_radix2_fft(&mut ref_re, &mut ref_im, false);
            check_fft_err(
                &format!("fft_1d {kind} n={n}"),
                rel_l2_split(&ls_re, &ls_im, &ref_re, &ref_im),
            )?;

            let (t_ls, t_ref) = pair(
                2,
                8,
                inner,
                || {
                    plan.exec_split_into(
                        FftDirection::Forward,
                        FftNorm::Backward,
                        black_box(&in_re),
                        black_box(&in_im),
                        &mut ls_re,
                        &mut ls_im,
                        &mut ws,
                    )
                    .map_err(|e| e.to_string())?;
                    black_box((&ls_re, &ls_im));
                    Ok(())
                },
                || {
                    ref_re.copy_from_slice(black_box(&in_re));
                    ref_im.copy_from_slice(black_box(&in_im));
                    scalar_radix2_fft(&mut ref_re, &mut ref_im, false);
                    black_box((&ref_re, &ref_im));
                    Ok(())
                },
            )?;
            rep.row(
                &format!("FFT 1D {kind} n={n}"),
                &t_ls,
                &t_ref,
                Some(flops),
                "scalar-radix2-ref",
                "1",
            );
        } else {
            let bref = ScalarBluesteinRef::new(n);
            let mut b_re = vec![0.0_f64; bref.m];
            let mut b_im = vec![0.0_f64; bref.m];
            bref.exec_fwd(
                &in_re,
                &in_im,
                &mut ref_re,
                &mut ref_im,
                &mut b_re,
                &mut b_im,
            );
            check_fft_err(
                &format!("fft_1d {kind} n={n}"),
                rel_l2_split(&ls_re, &ls_im, &ref_re, &ref_im),
            )?;

            let (t_ls, t_ref) = pair(
                2,
                8,
                inner,
                || {
                    plan.exec_split_into(
                        FftDirection::Forward,
                        FftNorm::Backward,
                        black_box(&in_re),
                        black_box(&in_im),
                        &mut ls_re,
                        &mut ls_im,
                        &mut ws,
                    )
                    .map_err(|e| e.to_string())?;
                    black_box((&ls_re, &ls_im));
                    Ok(())
                },
                || {
                    bref.exec_fwd(
                        black_box(&in_re),
                        black_box(&in_im),
                        &mut ref_re,
                        &mut ref_im,
                        &mut b_re,
                        &mut b_im,
                    );
                    black_box((&ref_re, &ref_im));
                    Ok(())
                },
            )?;
            rep.row(
                &format!("FFT 1D {kind} n={n}"),
                &t_ls,
                &t_ref,
                Some(flops),
                "scalar-bluestein-ref",
                "1",
            );
        }
    }
    Ok(())
}

fn bench_1d_rfft_and_dct(rep: FftReporter) -> Result<(), String> {
    rep.section("Wave 5 (#45): 1D RFFT / IRFFT & DCT-II / IDCT-II");
    let mut ws = Workspace::new();

    for &(n, inner) in &[(256_usize, 32_usize), (1024, 12), (4096, 4)] {
        let rplan = RfftPlan::new(n).map_err(|e| e.to_string())?;
        let dplan = DctPlan::new(n).map_err(|e| e.to_string())?;
        let clen = rplan.complex_len();
        let (x, _) = gen_signal(n, 700 + n);

        // RFFT vs scalar full radix-2 FFT on real input (first n/2+1 bins).
        let mut ls_re = vec![0.0_f64; clen];
        let mut ls_im = vec![0.0_f64; clen];
        let mut ref_re = x.clone();
        let mut ref_im = vec![0.0_f64; n];
        rplan
            .rfft_split_into(FftNorm::Backward, &x, &mut ls_re, &mut ls_im, &mut ws)
            .map_err(|e| e.to_string())?;
        scalar_radix2_fft(&mut ref_re, &mut ref_im, false);
        check_fft_err(
            &format!("rfft n={n}"),
            rel_l2_split(&ls_re, &ls_im, &ref_re[..clen], &ref_im[..clen]),
        )?;

        let mut rt = vec![0.0_f64; n];
        rplan
            .irfft_split_into(FftNorm::Backward, &ls_re, &ls_im, &mut rt, &mut ws)
            .map_err(|e| e.to_string())?;
        check_fft_err(&format!("irfft roundtrip n={n}"), rel_l2_real(&rt, &x))?;

        let rfft_flops = 2.5 * (n as f64) * (n as f64).log2();
        let (t_ls, t_ref) = pair(
            2,
            8,
            inner,
            || {
                rplan
                    .rfft_split_into(
                        FftNorm::Backward,
                        black_box(&x),
                        &mut ls_re,
                        &mut ls_im,
                        &mut ws,
                    )
                    .map_err(|e| e.to_string())?;
                black_box((&ls_re, &ls_im));
                Ok(())
            },
            || {
                ref_re.copy_from_slice(black_box(&x));
                ref_im.fill(0.0);
                scalar_radix2_fft(&mut ref_re, &mut ref_im, false);
                black_box((&ref_re, &ref_im));
                Ok(())
            },
        )?;
        rep.row(
            &format!("RFFT 1D n={n}"),
            &t_ls,
            &t_ref,
            Some(rfft_flops),
            "scalar-radix2-full",
            "1",
        );

        let (t_ls_i, t_ref_i) = pair(
            2,
            8,
            inner,
            || {
                rplan
                    .irfft_split_into(
                        FftNorm::Backward,
                        black_box(&ls_re),
                        black_box(&ls_im),
                        &mut rt,
                        &mut ws,
                    )
                    .map_err(|e| e.to_string())?;
                black_box(&rt);
                Ok(())
            },
            || {
                ref_re[..clen].copy_from_slice(black_box(&ls_re));
                ref_im[..clen].copy_from_slice(black_box(&ls_im));
                for k in 1..(n / 2) {
                    ref_re[n - k] = ref_re[k];
                    ref_im[n - k] = -ref_im[k];
                }
                scalar_radix2_fft(&mut ref_re, &mut ref_im, true);
                black_box(&ref_re);
                Ok(())
            },
        )?;
        rep.row(
            &format!("IRFFT 1D n={n}"),
            &t_ls_i,
            &t_ref_i,
            Some(rfft_flops),
            "scalar-radix2-full",
            "1",
        );

        // DCT-II / IDCT-II vs scalar 2N-FFT reflection reference.
        let mut y_dct = vec![0.0_f64; n];
        let mut y_idct = vec![0.0_f64; n];
        dplan
            .dct2_into(DctNorm::Ortho, &x, &mut y_dct, &mut ws)
            .map_err(|e| e.to_string())?;
        dplan
            .idct2_into(DctNorm::Ortho, &y_dct, &mut y_idct, &mut ws)
            .map_err(|e| e.to_string())?;
        check_fft_err(
            &format!("dct2/idct2 roundtrip n={n}"),
            rel_l2_real(&y_idct, &x),
        )?;

        let mut sym_re = vec![0.0_f64; 2 * n];
        let mut sym_im = vec![0.0_f64; 2 * n];
        let mut cos_tw = vec![0.0_f64; n];
        let mut sin_tw = vec![0.0_f64; n];
        for k in 0..n {
            let ang = -core::f64::consts::PI * (k as f64) / ((2 * n) as f64);
            let (s, c) = ang.sin_cos();
            cos_tw[k] = c;
            sin_tw[k] = s;
        }
        let s0 = (0.25 / (n as f64)).sqrt();
        let sk = (0.5 / (n as f64)).sqrt();
        let mut ref_dct = vec![0.0_f64; n];
        let eval_ref_dct2 = |inp: &[f64], sre: &mut [f64], sim: &mut [f64], out: &mut [f64]| {
            for j in 0..n {
                sre[j] = inp[j];
                sre[2 * n - 1 - j] = inp[j];
            }
            sim.fill(0.0);
            scalar_radix2_fft(sre, sim, false);
            for k in 0..n {
                let scale = if k == 0 { s0 } else { sk };
                out[k] = scale * (sre[k] * cos_tw[k] - sim[k] * sin_tw[k]);
            }
        };
        eval_ref_dct2(&x, &mut sym_re, &mut sym_im, &mut ref_dct);
        check_fft_err(&format!("dct2 ortho n={n}"), rel_l2_real(&y_dct, &ref_dct))?;

        let (t_ls_d, t_ref_d) = pair(
            2,
            8,
            inner,
            || {
                dplan
                    .dct2_into(DctNorm::Ortho, black_box(&x), &mut y_dct, &mut ws)
                    .map_err(|e| e.to_string())?;
                black_box(&y_dct);
                Ok(())
            },
            || {
                eval_ref_dct2(black_box(&x), &mut sym_re, &mut sym_im, &mut ref_dct);
                black_box(&ref_dct);
                Ok(())
            },
        )?;
        rep.row(
            &format!("DCT-II (Ortho) 1D n={n}"),
            &t_ls_d,
            &t_ref_d,
            Some(rfft_flops),
            "scalar-2n-fft-ref",
            "1",
        );
    }
    Ok(())
}

fn bench_batched(tsv: bool) -> Result<(), String> {
    let rep_1t = FftReporter { tsv, threads: 1 };
    let rep_4t = FftReporter { tsv, threads: 4 };
    rep_1t.section("Wave 5 (#45): Batched Complex FFT (1T & 4T: 1024x64, 4096x32)");

    for &(n, ncols, inner) in &[(1024_usize, 64_usize, 2_usize), (4096, 32, 1)] {
        let plan = FftPlan::new(n).map_err(|e| e.to_string())?;
        let in_re = Mat::from_fn(n, ncols, |r, c| ((r * 7 + c * 11) % 97) as f64 * 0.03 - 1.4);
        let in_im = Mat::from_fn(n, ncols, |r, c| ((r * 5 + c * 13) % 89) as f64 * 0.03 - 1.3);
        let mut out_1t_re = Mat::zeros(n, ncols);
        let mut out_1t_im = Mat::zeros(n, ncols);
        let mut out_4t_re = Mat::zeros(n, ncols);
        let mut out_4t_im = Mat::zeros(n, ncols);
        let mut ws_1t = Workspace::new();
        let mut ws_4t = Workspace::new();

        plan.exec_batch_split_into(
            FftDirection::Forward,
            FftNorm::Backward,
            in_re.as_ref(),
            in_im.as_ref(),
            out_1t_re.as_mut(),
            out_1t_im.as_mut(),
            Par::Seq,
            &mut ws_1t,
        )
        .map_err(|e| e.to_string())?;
        plan.exec_batch_split_into(
            FftDirection::Forward,
            FftNorm::Backward,
            in_re.as_ref(),
            in_im.as_ref(),
            out_4t_re.as_mut(),
            out_4t_im.as_mut(),
            Par::Threads(4),
            &mut ws_4t,
        )
        .map_err(|e| e.to_string())?;
        if !crate::oracles::check_bitwise_eq_mat(out_1t_re.as_ref(), out_4t_re.as_ref())
            || !crate::oracles::check_bitwise_eq_mat(out_1t_im.as_ref(), out_4t_im.as_ref())
        {
            return Err(format!("FFT batch 1T vs 4T mismatch at {n}x{ncols}"));
        }

        // Validate column 0 against independent scalar radix-2 reference.
        let mut ref_re: Vec<f64> = (0..n).map(|r| in_re[(r, 0)]).collect();
        let mut ref_im: Vec<f64> = (0..n).map(|r| in_im[(r, 0)]).collect();
        scalar_radix2_fft(&mut ref_re, &mut ref_im, false);
        let got0_re: Vec<f64> = (0..n).map(|r| out_1t_re[(r, 0)]).collect();
        let got0_im: Vec<f64> = (0..n).map(|r| out_1t_im[(r, 0)]).collect();
        check_fft_err(
            &format!("fft_batch {n}x{ncols}"),
            rel_l2_split(&got0_re, &got0_im, &ref_re, &ref_im),
        )?;

        let flops = 5.0 * (ncols as f64) * (n as f64) * (n as f64).log2();
        let mut ref_all_re = vec![0.0_f64; n];
        let mut ref_all_im = vec![0.0_f64; n];

        let (t_1t, t_ref) = pair(
            2,
            6,
            inner,
            || {
                plan.exec_batch_split_into(
                    FftDirection::Forward,
                    FftNorm::Backward,
                    in_re.as_ref(),
                    in_im.as_ref(),
                    out_1t_re.as_mut(),
                    out_1t_im.as_mut(),
                    Par::Seq,
                    &mut ws_1t,
                )
                .map_err(|e| e.to_string())?;
                black_box((&out_1t_re, &out_1t_im));
                Ok(())
            },
            || {
                for c in 0..ncols {
                    for r in 0..n {
                        ref_all_re[r] = in_re[(r, c)];
                        ref_all_im[r] = in_im[(r, c)];
                    }
                    scalar_radix2_fft(&mut ref_all_re, &mut ref_all_im, false);
                    black_box((&ref_all_re, &ref_all_im));
                }
                Ok(())
            },
        )?;
        rep_1t.row(
            &format!("FFT batch {n}x{ncols} (1T)"),
            &t_1t,
            &t_ref,
            Some(flops),
            "scalar-radix2-ref",
            "1",
        );

        let (t_4t, t_1t_cmp) = pair(
            2,
            6,
            inner,
            || {
                plan.exec_batch_split_into(
                    FftDirection::Forward,
                    FftNorm::Backward,
                    in_re.as_ref(),
                    in_im.as_ref(),
                    out_4t_re.as_mut(),
                    out_4t_im.as_mut(),
                    Par::Threads(4),
                    &mut ws_4t,
                )
                .map_err(|e| e.to_string())?;
                black_box((&out_4t_re, &out_4t_im));
                Ok(())
            },
            || {
                plan.exec_batch_split_into(
                    FftDirection::Forward,
                    FftNorm::Backward,
                    in_re.as_ref(),
                    in_im.as_ref(),
                    out_1t_re.as_mut(),
                    out_1t_im.as_mut(),
                    Par::Seq,
                    &mut ws_1t,
                )
                .map_err(|e| e.to_string())?;
                black_box((&out_1t_re, &out_1t_im));
                Ok(())
            },
        )?;
        rep_4t.row(
            &format!("FFT batch {n}x{ncols} (4T vs 1T)"),
            &t_4t,
            &t_1t_cmp,
            Some(flops),
            "linearspan-fft-1t",
            env!("CARGO_PKG_VERSION"),
        );
    }
    Ok(())
}

pub(crate) fn run(tsv: bool) -> Result<(), String> {
    if tsv {
        println!("{FFT_TSV_HEADER}");
    } else {
        println!("Reference median divided by LinearSpan median. Ratios over 1 favor LinearSpan.");
    }
    let rep = FftReporter { tsv, threads: 1 };
    bench_1d_complex(rep)?;
    bench_1d_rfft_and_dct(rep)?;
    bench_batched(tsv)
}
