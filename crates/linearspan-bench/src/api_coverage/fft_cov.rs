//! Oracle and benchmark coverage for all `linearspan-fft` public numerical APIs.

use std::hint::black_box;

use linearspan::{Complex64, Mat, Par, Workspace};
use linearspan_fft::{
    DctNorm, DctPlan, FftDirection, FftNorm, FftPlan, RfftPlan, dct2, dct3, fft, idct2, ifft,
    irfft, next_smooth_len, rfft,
};

use crate::bench::Baseline;
use crate::timing::pair;

use super::{CovRunner, check_tol};

const FFT_TOL: f64 = 1e-13;

fn direct_dft(x: &[Complex64], sign: f64) -> Vec<Complex64> {
    let n = x.len();
    let tau_over_n = sign * core::f64::consts::TAU / (n as f64);
    let mut out = vec![Complex64::new(0.0, 0.0); n];
    for (k, slot) in out.iter_mut().enumerate() {
        let mut rr = 0.0_f64;
        let mut ri = 0.0_f64;
        for (j, &xj) in x.iter().enumerate() {
            let angle = tau_over_n * ((k * j) % n) as f64;
            let (s, c) = angle.sin_cos();
            rr = xj.re.mul_add(c, rr - xj.im * s);
            ri = xj.re.mul_add(s, ri + xj.im * c);
        }
        *slot = Complex64::new(rr, ri);
    }
    out
}

fn direct_dct2(x: &[f64], norm: DctNorm) -> Vec<f64> {
    let n = x.len();
    let mut out = vec![0.0_f64; n];
    let pi_over_n = core::f64::consts::PI / (n as f64);
    for (k, slot) in out.iter_mut().enumerate() {
        let mut acc = 0.0_f64;
        for (j, &xj) in x.iter().enumerate() {
            let angle = pi_over_n * (k as f64) * (j as f64 + 0.5);
            acc = xj.mul_add(angle.cos(), acc);
        }
        let mut val = 2.0 * acc;
        if norm == DctNorm::Ortho {
            let scale = if k == 0 {
                (0.25 / (n as f64)).sqrt()
            } else {
                (0.5 / (n as f64)).sqrt()
            };
            val *= scale;
        }
        *slot = val;
    }
    out
}

fn direct_dct3(x: &[f64], norm: DctNorm) -> Vec<f64> {
    let n = x.len();
    let mut out = vec![0.0_f64; n];
    let pi_over_n = core::f64::consts::PI / (n as f64);
    let s0 = if norm == DctNorm::Ortho {
        (1.0 / (n as f64)).sqrt()
    } else {
        1.0
    };
    let sk = if norm == DctNorm::Ortho {
        (2.0 / (n as f64)).sqrt()
    } else {
        2.0
    };
    for (j, slot) in out.iter_mut().enumerate() {
        let mut acc = s0 * x[0];
        for (k, &xk) in x.iter().enumerate().skip(1) {
            let angle = pi_over_n * (k as f64) * (j as f64 + 0.5);
            acc = (sk * xk).mul_add(angle.cos(), acc);
        }
        *slot = acc;
    }
    out
}

fn rel_l2_complex(a: &[Complex64], b: &[Complex64]) -> f64 {
    let mut num = 0.0_f64;
    let mut den = 0.0_f64;
    for (x, y) in a.iter().zip(b.iter()) {
        let dr = x.re - y.re;
        let di = x.im - y.im;
        num += dr * dr + di * di;
        den += y.re * y.re + y.im * y.im;
    }
    (num / den.max(1e-300)).sqrt()
}

fn rel_l2_split(ar: &[f64], ai: &[f64], b: &[Complex64]) -> f64 {
    let mut num = 0.0_f64;
    let mut den = 0.0_f64;
    for ((&r, &im), y) in ar.iter().zip(ai.iter()).zip(b.iter()) {
        let dr = r - y.re;
        let di = im - y.im;
        num += dr * dr + di * di;
        den += y.re * y.re + y.im * y.im;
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

fn is_235_smooth(mut n: usize) -> bool {
    for p in [2_usize, 3, 5] {
        while n > 0 && n.is_multiple_of(p) {
            n /= p;
        }
    }
    n == 1
}

fn run_complex_fft(runner: &mut CovRunner) -> Result<(), String> {
    let mut ws = Workspace::new();
    let mut max_err = 0.0_f64;

    // 1. next_smooth_len exactness across boundary lengths.
    let mut smooth_ok = true;
    for min_len in [1_usize, 2, 7, 13, 17, 31, 65, 97, 129, 997] {
        let got = next_smooth_len(min_len).map_err(|e| e.to_string())?;
        let mut want = min_len;
        while !is_235_smooth(want) {
            want += 1;
        }
        if got != want {
            smooth_ok = false;
        }
    }

    // 2. Complex 1D & batched FFT across power-of-2, smooth, odd-smooth, and prime lengths.
    for &n in &[15_usize, 16, 17, 24] {
        let plan = FftPlan::new(n).map_err(|e| e.to_string())?;
        let x: Vec<Complex64> = (0..n)
            .map(|i| {
                Complex64::new(
                    ((i * 19 + 5) % 31) as f64 * 0.13 - 1.7,
                    ((i * 11 + 3) % 29) as f64 * 0.11 - 1.2,
                )
            })
            .collect();
        let ref_fwd = direct_dft(&x, -1.0);

        let got_fft = fft(&x).map_err(|e| e.to_string())?;
        max_err = max_err.max(rel_l2_complex(&got_fft, &ref_fwd));
        let got_ifft = ifft(&got_fft).map_err(|e| e.to_string())?;
        max_err = max_err.max(rel_l2_complex(&got_ifft, &x));

        let mut out_c = vec![Complex64::default(); n];
        plan.exec_into(
            FftDirection::Forward,
            FftNorm::Backward,
            &x,
            &mut out_c,
            &mut ws,
        )
        .map_err(|e| e.to_string())?;
        max_err = max_err.max(rel_l2_complex(&out_c, &ref_fwd));

        let mut ip_c = x.clone();
        plan.exec_in_place(FftDirection::Forward, FftNorm::Backward, &mut ip_c, &mut ws)
            .map_err(|e| e.to_string())?;
        max_err = max_err.max(rel_l2_complex(&ip_c, &ref_fwd));

        let xr: Vec<f64> = x.iter().map(|c| c.re).collect();
        let xi: Vec<f64> = x.iter().map(|c| c.im).collect();
        let mut or = vec![0.0_f64; n];
        let mut oi = vec![0.0_f64; n];
        plan.exec_split_into(
            FftDirection::Forward,
            FftNorm::Backward,
            &xr,
            &xi,
            &mut or,
            &mut oi,
            &mut ws,
        )
        .map_err(|e| e.to_string())?;
        max_err = max_err.max(rel_l2_split(&or, &oi, &ref_fwd));

        let mut sr = xr.clone();
        let mut si = xi.clone();
        plan.exec_split_in_place(
            FftDirection::Forward,
            FftNorm::Backward,
            &mut sr,
            &mut si,
            &mut ws,
        )
        .map_err(|e| e.to_string())?;
        max_err = max_err.max(rel_l2_split(&sr, &si, &ref_fwd));

        let ncols = 5;
        let in_re = Mat::from_fn(n, ncols, |r, c| xr[r] * (c as f64 + 1.0));
        let in_im = Mat::from_fn(n, ncols, |r, c| xi[r] * (c as f64 + 1.0));
        let mut out_re = Mat::zeros(n, ncols);
        let mut out_im = Mat::zeros(n, ncols);
        plan.exec_batch_split_into(
            FftDirection::Forward,
            FftNorm::Backward,
            in_re.as_ref(),
            in_im.as_ref(),
            out_re.as_mut(),
            out_im.as_mut(),
            Par::Seq,
            &mut ws,
        )
        .map_err(|e| e.to_string())?;
        let mut ip_re = in_re.to_row_major();
        let mut ip_im = in_im.to_row_major();
        plan.exec_batch_split_in_place(
            FftDirection::Forward,
            FftNorm::Backward,
            ip_re.as_mut(),
            ip_im.as_mut(),
            Par::Threads(2),
            &mut ws,
        )
        .map_err(|e| e.to_string())?;

        for c in 0..ncols {
            let scale = c as f64 + 1.0;
            let expected_col: Vec<Complex64> = ref_fwd
                .iter()
                .map(|z| Complex64::new(z.re * scale, z.im * scale))
                .collect();
            let got_r: Vec<f64> = (0..n).map(|r| out_re[(r, c)]).collect();
            let got_i: Vec<f64> = (0..n).map(|r| out_im[(r, c)]).collect();
            let ip_r: Vec<f64> = (0..n).map(|r| ip_re[(r, c)]).collect();
            let ip_i: Vec<f64> = (0..n).map(|r| ip_im[(r, c)]).collect();
            max_err = max_err.max(rel_l2_split(&got_r, &got_i, &expected_col));
            max_err = max_err.max(rel_l2_split(&ip_r, &ip_i, &expected_col));
        }
    }

    check_tol("FFT complex coverage", max_err, FFT_TOL)?;
    runner.record_oracle(
        "FFT complex 1D/batched & next_smooth_len",
        format!("max_rel_l2={max_err:.2e}, smooth_ok={smooth_ok}"),
        max_err,
        FFT_TOL,
        smooth_ok,
    );

    if runner.bench_enabled() {
        let n = 64;
        let ncols = 8;
        let plan = FftPlan::new(n).map_err(|e| e.to_string())?;
        let x: Vec<Complex64> = (0..n)
            .map(|i| Complex64::new((i as f64) * 0.13 - 2.0, -((i % 7) as f64) * 0.19))
            .collect();
        let xr: Vec<f64> = x.iter().map(|c| c.re).collect();
        let xi: Vec<f64> = x.iter().map(|c| c.im).collect();
        let mut out_c = vec![Complex64::default(); n];
        let mut ip_c = x.clone();
        let mut or = vec![0.0_f64; n];
        let mut oi = vec![0.0_f64; n];
        let mut sr = xr.clone();
        let mut si = xi.clone();
        let in_re = Mat::from_fn(n, ncols, |r, c| xr[r] + (c as f64) * 0.05);
        let in_im = Mat::from_fn(n, ncols, |r, c| xi[r] - (c as f64) * 0.03);
        let mut out_re = Mat::zeros(n, ncols);
        let mut out_im = Mat::zeros(n, ncols);
        let mut ip_re = in_re.clone();
        let mut ip_im = in_im.clone();
        let mut bws = Workspace::new();

        let (t_ls, t_ref) = pair(
            1,
            6,
            4,
            || {
                let s = next_smooth_len(black_box(97)).map_err(|e| e.to_string())?;
                let f1 = fft(black_box(&x)).map_err(|e| e.to_string())?;
                let f2 = ifft(black_box(&f1)).map_err(|e| e.to_string())?;
                plan.exec_into(
                    FftDirection::Forward,
                    FftNorm::Backward,
                    black_box(&x),
                    &mut out_c,
                    &mut bws,
                )
                .map_err(|e| e.to_string())?;
                ip_c.copy_from_slice(&x);
                plan.exec_in_place(
                    FftDirection::Forward,
                    FftNorm::Backward,
                    &mut ip_c,
                    &mut bws,
                )
                .map_err(|e| e.to_string())?;
                plan.exec_split_into(
                    FftDirection::Forward,
                    FftNorm::Backward,
                    black_box(&xr),
                    black_box(&xi),
                    &mut or,
                    &mut oi,
                    &mut bws,
                )
                .map_err(|e| e.to_string())?;
                sr.copy_from_slice(&xr);
                si.copy_from_slice(&xi);
                plan.exec_split_in_place(
                    FftDirection::Forward,
                    FftNorm::Backward,
                    &mut sr,
                    &mut si,
                    &mut bws,
                )
                .map_err(|e| e.to_string())?;
                plan.exec_batch_split_into(
                    FftDirection::Forward,
                    FftNorm::Backward,
                    in_re.as_ref(),
                    in_im.as_ref(),
                    out_re.as_mut(),
                    out_im.as_mut(),
                    Par::Seq,
                    &mut bws,
                )
                .map_err(|e| e.to_string())?;
                ip_re
                    .as_mut()
                    .copy_from(in_re.as_ref())
                    .map_err(|e| e.to_string())?;
                ip_im
                    .as_mut()
                    .copy_from(in_im.as_ref())
                    .map_err(|e| e.to_string())?;
                plan.exec_batch_split_in_place(
                    FftDirection::Forward,
                    FftNorm::Backward,
                    ip_re.as_mut(),
                    ip_im.as_mut(),
                    Par::Seq,
                    &mut bws,
                )
                .map_err(|e| e.to_string())?;
                black_box((s, f2, &out_c, &ip_c, &or, &oi, &sr, &si, &out_re, &ip_re));
                Ok(())
            },
            || {
                let d = direct_dft(black_box(&x), -1.0);
                black_box(d);
                Ok(())
            },
        )?;
        runner.record_bench(
            "fft complex 1D+batched all APIs n=64",
            t_ls,
            t_ref,
            Baseline::ScalarFft,
        );
    }
    Ok(())
}

fn run_real_fft_and_dct(runner: &mut CovRunner) -> Result<(), String> {
    let mut ws = Workspace::new();
    let mut max_rfft_err = 0.0_f64;
    let mut max_dct_err = 0.0_f64;

    for &n in &[15_usize, 16, 17, 24] {
        let rplan = RfftPlan::new(n).map_err(|e| e.to_string())?;
        let dplan = DctPlan::new(n).map_err(|e| e.to_string())?;
        let clen = rplan.complex_len();
        let x: Vec<f64> = (0..n)
            .map(|i| ((i * 13 + 7) % 23) as f64 * 0.17 - 1.3)
            .collect();
        let xc: Vec<Complex64> = x.iter().map(|&v| Complex64::new(v, 0.0)).collect();
        let ref_full = direct_dft(&xc, -1.0);
        let ref_half = &ref_full[..clen];

        // RFFT / IRFFT free fns & 1D plan methods.
        let spec = rfft(&x).map_err(|e| e.to_string())?;
        max_rfft_err = max_rfft_err.max(rel_l2_complex(&spec, ref_half));
        let back = irfft(&spec, n).map_err(|e| e.to_string())?;
        max_rfft_err = max_rfft_err.max(rel_l2_real(&back, &x));

        let mut sp_c = vec![Complex64::default(); clen];
        rplan
            .rfft_into(FftNorm::Backward, &x, &mut sp_c, &mut ws)
            .map_err(|e| e.to_string())?;
        max_rfft_err = max_rfft_err.max(rel_l2_complex(&sp_c, ref_half));

        let mut rt_c = vec![0.0_f64; n];
        rplan
            .irfft_into(FftNorm::Backward, &sp_c, &mut rt_c, &mut ws)
            .map_err(|e| e.to_string())?;
        max_rfft_err = max_rfft_err.max(rel_l2_real(&rt_c, &x));

        let mut sr = vec![0.0_f64; clen];
        let mut si = vec![0.0_f64; clen];
        rplan
            .rfft_split_into(FftNorm::Backward, &x, &mut sr, &mut si, &mut ws)
            .map_err(|e| e.to_string())?;
        max_rfft_err = max_rfft_err.max(rel_l2_split(&sr, &si, ref_half));

        let mut rt_s = vec![0.0_f64; n];
        rplan
            .irfft_split_into(FftNorm::Backward, &sr, &si, &mut rt_s, &mut ws)
            .map_err(|e| e.to_string())?;
        max_rfft_err = max_rfft_err.max(rel_l2_real(&rt_s, &x));

        // Batched RFFT / IRFFT.
        let ncols = 5;
        let x_mat = Mat::from_fn(n, ncols, |r, c| x[r] * (c as f64 + 1.0));
        let mut br = Mat::zeros(clen, ncols);
        let mut bi = Mat::zeros(clen, ncols);
        let mut bout = Mat::zeros_row_major(n, ncols);
        rplan
            .rfft_batch_split_into(
                FftNorm::Backward,
                x_mat.as_ref(),
                br.as_mut(),
                bi.as_mut(),
                Par::Seq,
                &mut ws,
            )
            .map_err(|e| e.to_string())?;
        rplan
            .irfft_batch_split_into(
                FftNorm::Backward,
                br.as_ref(),
                bi.as_ref(),
                bout.as_mut(),
                Par::Threads(2),
                &mut ws,
            )
            .map_err(|e| e.to_string())?;
        for c in 0..ncols {
            let col_got: Vec<f64> = (0..n).map(|r| bout[(r, c)]).collect();
            let col_want: Vec<f64> = (0..n).map(|r| x_mat[(r, c)]).collect();
            max_rfft_err = max_rfft_err.max(rel_l2_real(&col_got, &col_want));
        }

        // DCT-II / DCT-III / IDCT-II free fns, 1D plan methods, and batched methods.
        for norm in [DctNorm::Backward, DctNorm::Ortho] {
            let ref2 = direct_dct2(&x, norm);
            let ref3 = direct_dct3(&x, norm);
            let y2 = dct2(&x, norm).map_err(|e| e.to_string())?;
            let y3 = dct3(&x, norm).map_err(|e| e.to_string())?;
            let yi = idct2(&y2, norm).map_err(|e| e.to_string())?;
            max_dct_err = max_dct_err
                .max(rel_l2_real(&y2, &ref2))
                .max(rel_l2_real(&y3, &ref3))
                .max(rel_l2_real(&yi, &x));

            let mut out2 = vec![0.0_f64; n];
            let mut out3 = vec![0.0_f64; n];
            let mut outi = vec![0.0_f64; n];
            dplan
                .dct2_into(norm, &x, &mut out2, &mut ws)
                .map_err(|e| e.to_string())?;
            dplan
                .dct3_into(norm, &x, &mut out3, &mut ws)
                .map_err(|e| e.to_string())?;
            dplan
                .idct2_into(norm, &out2, &mut outi, &mut ws)
                .map_err(|e| e.to_string())?;
            max_dct_err = max_dct_err
                .max(rel_l2_real(&out2, &ref2))
                .max(rel_l2_real(&out3, &ref3))
                .max(rel_l2_real(&outi, &x));

            let mut ip2 = x.clone();
            let mut ip3 = x.clone();
            dplan
                .dct2_in_place(norm, &mut ip2, &mut ws)
                .map_err(|e| e.to_string())?;
            dplan
                .dct3_in_place(norm, &mut ip3, &mut ws)
                .map_err(|e| e.to_string())?;
            max_dct_err = max_dct_err
                .max(rel_l2_real(&ip2, &ref2))
                .max(rel_l2_real(&ip3, &ref3));

            let mut b2 = Mat::zeros(n, ncols);
            let mut b3 = Mat::zeros(n, ncols);
            let mut bi_dct = Mat::zeros(n, ncols);
            let mut bip = x_mat.clone();
            dplan
                .dct2_batch_into(norm, x_mat.as_ref(), b2.as_mut(), Par::Seq, &mut ws)
                .map_err(|e| e.to_string())?;
            dplan
                .dct2_batch_in_place(norm, bip.as_mut(), Par::Threads(2), &mut ws)
                .map_err(|e| e.to_string())?;
            dplan
                .dct3_batch_into(norm, x_mat.as_ref(), b3.as_mut(), Par::Seq, &mut ws)
                .map_err(|e| e.to_string())?;
            dplan
                .idct2_batch_into(norm, b2.as_ref(), bi_dct.as_mut(), Par::Seq, &mut ws)
                .map_err(|e| e.to_string())?;
            for c in 0..ncols {
                let scale = c as f64 + 1.0;
                let w2: Vec<f64> = ref2.iter().map(|&v| v * scale).collect();
                let w3: Vec<f64> = ref3.iter().map(|&v| v * scale).collect();
                let g2: Vec<f64> = (0..n).map(|r| b2[(r, c)]).collect();
                let gp: Vec<f64> = (0..n).map(|r| bip[(r, c)]).collect();
                let g3: Vec<f64> = (0..n).map(|r| b3[(r, c)]).collect();
                let gi: Vec<f64> = (0..n).map(|r| bi_dct[(r, c)]).collect();
                let orig: Vec<f64> = (0..n).map(|r| x_mat[(r, c)]).collect();
                max_dct_err = max_dct_err
                    .max(rel_l2_real(&g2, &w2))
                    .max(rel_l2_real(&gp, &w2))
                    .max(rel_l2_real(&g3, &w3))
                    .max(rel_l2_real(&gi, &orig));
            }
        }
    }

    check_tol("RFFT/IRFFT coverage", max_rfft_err, FFT_TOL)?;
    check_tol("DCT-II/III/IDCT-II coverage", max_dct_err, FFT_TOL)?;
    runner.record_oracle(
        "FFT RFFT/IRFFT & DCT-II/III/IDCT-II",
        format!("rfft_err={max_rfft_err:.2e}, dct_err={max_dct_err:.2e}"),
        max_rfft_err.max(max_dct_err),
        FFT_TOL,
        true,
    );

    if runner.bench_enabled() {
        let n = 64;
        let ncols = 8;
        let rplan = RfftPlan::new(n).map_err(|e| e.to_string())?;
        let dplan = DctPlan::new(n).map_err(|e| e.to_string())?;
        let clen = rplan.complex_len();
        let x: Vec<f64> = (0..n).map(|i| (i as f64) * 0.13 - 2.0).collect();
        let mut sp_c = vec![Complex64::default(); clen];
        let mut sr = vec![0.0_f64; clen];
        let mut si = vec![0.0_f64; clen];
        let mut rt = vec![0.0_f64; n];
        let x_mat = Mat::from_fn(n, ncols, |r, c| x[r] + (c as f64) * 0.05);
        let mut br = Mat::zeros(clen, ncols);
        let mut bi = Mat::zeros(clen, ncols);
        let mut bout = Mat::zeros(n, ncols);
        let mut bws = Workspace::new();

        let (t_ls, t_ref) = pair(
            1,
            6,
            4,
            || {
                let s1 = rfft(black_box(&x)).map_err(|e| e.to_string())?;
                let r1 = irfft(black_box(&s1), n).map_err(|e| e.to_string())?;
                rplan
                    .rfft_into(FftNorm::Backward, black_box(&x), &mut sp_c, &mut bws)
                    .map_err(|e| e.to_string())?;
                rplan
                    .irfft_into(FftNorm::Backward, &sp_c, &mut rt, &mut bws)
                    .map_err(|e| e.to_string())?;
                rplan
                    .rfft_split_into(FftNorm::Backward, black_box(&x), &mut sr, &mut si, &mut bws)
                    .map_err(|e| e.to_string())?;
                rplan
                    .irfft_split_into(FftNorm::Backward, &sr, &si, &mut rt, &mut bws)
                    .map_err(|e| e.to_string())?;
                rplan
                    .rfft_batch_split_into(
                        FftNorm::Backward,
                        x_mat.as_ref(),
                        br.as_mut(),
                        bi.as_mut(),
                        Par::Seq,
                        &mut bws,
                    )
                    .map_err(|e| e.to_string())?;
                rplan
                    .irfft_batch_split_into(
                        FftNorm::Backward,
                        br.as_ref(),
                        bi.as_ref(),
                        bout.as_mut(),
                        Par::Seq,
                        &mut bws,
                    )
                    .map_err(|e| e.to_string())?;
                black_box((r1, &rt, &bout));
                Ok(())
            },
            || {
                let xc: Vec<Complex64> = black_box(&x)
                    .iter()
                    .map(|&v| Complex64::new(v, 0.0))
                    .collect();
                let d = direct_dft(&xc, -1.0);
                black_box(d);
                Ok(())
            },
        )?;
        runner.record_bench(
            "fft RFFT/IRFFT 1D+batched all APIs n=64",
            t_ls,
            t_ref,
            Baseline::ScalarFft,
        );

        let mut d_out = vec![0.0_f64; n];
        let mut d_ip = x.clone();
        let mut db_out = Mat::zeros(n, ncols);
        let mut db_ip = x_mat.clone();
        let (t_ls, t_ref) = pair(
            1,
            6,
            4,
            || {
                let a = dct2(black_box(&x), DctNorm::Ortho).map_err(|e| e.to_string())?;
                let b = dct3(black_box(&a), DctNorm::Ortho).map_err(|e| e.to_string())?;
                let c = idct2(black_box(&a), DctNorm::Ortho).map_err(|e| e.to_string())?;
                dplan
                    .dct2_into(DctNorm::Ortho, black_box(&x), &mut d_out, &mut bws)
                    .map_err(|e| e.to_string())?;
                d_ip.copy_from_slice(&x);
                dplan
                    .dct2_in_place(DctNorm::Ortho, &mut d_ip, &mut bws)
                    .map_err(|e| e.to_string())?;
                dplan
                    .dct3_into(DctNorm::Ortho, &d_out, &mut d_ip, &mut bws)
                    .map_err(|e| e.to_string())?;
                dplan
                    .dct3_in_place(DctNorm::Ortho, &mut d_ip, &mut bws)
                    .map_err(|e| e.to_string())?;
                dplan
                    .idct2_into(DctNorm::Ortho, &d_out, &mut d_ip, &mut bws)
                    .map_err(|e| e.to_string())?;
                dplan
                    .dct2_batch_into(
                        DctNorm::Ortho,
                        x_mat.as_ref(),
                        db_out.as_mut(),
                        Par::Seq,
                        &mut bws,
                    )
                    .map_err(|e| e.to_string())?;
                db_ip
                    .as_mut()
                    .copy_from(x_mat.as_ref())
                    .map_err(|e| e.to_string())?;
                dplan
                    .dct2_batch_in_place(DctNorm::Ortho, db_ip.as_mut(), Par::Seq, &mut bws)
                    .map_err(|e| e.to_string())?;
                dplan
                    .dct3_batch_into(
                        DctNorm::Ortho,
                        db_out.as_ref(),
                        db_ip.as_mut(),
                        Par::Seq,
                        &mut bws,
                    )
                    .map_err(|e| e.to_string())?;
                dplan
                    .idct2_batch_into(
                        DctNorm::Ortho,
                        db_out.as_ref(),
                        db_ip.as_mut(),
                        Par::Seq,
                        &mut bws,
                    )
                    .map_err(|e| e.to_string())?;
                black_box((b, c, &d_out, &d_ip, &db_out, &db_ip));
                Ok(())
            },
            || {
                let r = direct_dct2(black_box(&x), DctNorm::Ortho);
                black_box(r);
                Ok(())
            },
        )?;
        runner.record_bench(
            "fft DCT-II/III/IDCT 1D+batched all APIs n=64",
            t_ls,
            t_ref,
            Baseline::ScalarFft,
        );
    }
    Ok(())
}

pub(crate) fn run(runner: &mut CovRunner) -> Result<(), String> {
    run_complex_fft(runner)?;
    run_real_fft_and_dct(runner)
}
