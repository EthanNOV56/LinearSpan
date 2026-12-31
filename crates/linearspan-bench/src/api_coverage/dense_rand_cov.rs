//! Oracle and benchmark coverage for [`RandomizedSvd`] and [`RandomizedSymEig`]
//! public numerical methods (`factor`, `factor_with_par`, `factor_with_omega`,
//! `factor_into`).

use std::hint::black_box;

use faer::Side;
use linearspan::{
    Mat, MatRef, Par, RandomizedSvd, RandomizedSvdBuffer, RandomizedSymEig, RandomizedSymEigBuffer,
    SymEig, ThinSvd, UnpivotedQr, Workspace, blas, frobenius_norm,
};

use crate::bench::Baseline;
use crate::data::{gen_dense, gen_symmetric, ls_to_faer, ortho_err, rel_vec_diff};
use crate::oracles::{check_bitwise_eq_mat, check_bitwise_eq_slice};
use crate::timing::pair;

use super::{CovRunner, DENSE_TOL, check_tol};

fn build_low_rank_rect(
    m: usize,
    n: usize,
    sigmas: &[f64],
    noise_scale: f64,
    seed: u64,
) -> Result<Mat<f64>, String> {
    let k = sigmas.len();
    let u_raw = gen_dense(m, k, seed);
    let v_raw = gen_dense(n, k, seed + 1);
    let u_q = UnpivotedQr::factor(u_raw.as_ref())
        .and_then(|qr| qr.q_cols(0..k))
        .map_err(|e| format!("low-rank rect U QR: {e}"))?;
    let v_q = UnpivotedQr::factor(v_raw.as_ref())
        .and_then(|qr| qr.q_cols(0..k))
        .map_err(|e| format!("low-rank rect V QR: {e}"))?;
    let us = Mat::from_fn(m, k, |i, j| u_q[(i, j)] * sigmas[j]);
    let mut a = blas::gemm(us.as_ref(), v_q.as_ref().transpose(), Par::Seq)
        .map_err(|e| format!("low-rank rect gemm: {e}"))?;
    if noise_scale > 0.0 {
        let noise = gen_dense(m, n, seed + 2);
        for j in 0..n {
            for i in 0..m {
                a[(i, j)] += noise_scale * noise[(i, j)];
            }
        }
    }
    Ok(a)
}

fn build_low_rank_sym(
    n: usize,
    evals: &[f64],
    noise_scale: f64,
    seed: u64,
) -> Result<Mat<f64>, String> {
    let k = evals.len();
    let q_raw = gen_dense(n, k, seed);
    let q = UnpivotedQr::factor(q_raw.as_ref())
        .and_then(|qr| qr.q_cols(0..k))
        .map_err(|e| format!("low-rank sym QR: {e}"))?;
    let qd = Mat::from_fn(n, k, |i, j| q[(i, j)] * evals[j]);
    let mut a = blas::gemm(qd.as_ref(), q.as_ref().transpose(), Par::Seq)
        .map_err(|e| format!("low-rank sym gemm: {e}"))?;
    if noise_scale > 0.0 {
        let noise = gen_symmetric(n, seed + 1);
        for j in 0..n {
            for i in 0..n {
                a[(i, j)] += noise_scale * noise[(i, j)];
            }
        }
    }
    for j in 0..n {
        for i in (j + 1)..n {
            let avg = 0.5 * (a[(i, j)] + a[(j, i)]);
            a[(i, j)] = avg;
            a[(j, i)] = avg;
        }
    }
    Ok(a)
}

fn svd_recon_frob_err(a: MatRef<'_, f64>, svd: &RandomizedSvd) -> Result<f64, String> {
    let (m, k) = svd.u().shape();
    let us = Mat::from_fn(m, k, |i, j| svd.u()[(i, j)] * svd.singular_values()[j]);
    let approx = blas::gemm(us.as_ref(), svd.v().transpose(), Par::Seq)
        .map_err(|e| format!("svd recon gemm: {e}"))?;
    let diff = Mat::from_fn(a.nrows(), a.ncols(), |i, j| a[(i, j)] - approx[(i, j)]);
    frobenius_norm(diff.as_ref()).map_err(|e| format!("svd recon norm: {e}"))
}

fn symeig_ritz_rel_err(a: MatRef<'_, f64>, eig: &RandomizedSymEig) -> Result<f64, String> {
    let av = blas::gemm(a, eig.eigenvectors(), Par::Seq)
        .map_err(|e| format!("symeig ritz gemm: {e}"))?;
    let (n, k) = eig.eigenvectors().shape();
    let diff = Mat::from_fn(n, k, |i, j| {
        av[(i, j)] - eig.eigenvalues()[j] * eig.eigenvectors()[(i, j)]
    });
    let num = frobenius_norm(diff.as_ref()).map_err(|e| format!("ritz num: {e}"))?;
    let den = frobenius_norm(a).map_err(|e| format!("ritz den: {e}"))?;
    Ok(num / den.max(1e-300))
}

fn top_abs_eigenvalues(evals: &[f64], rank: usize) -> Vec<f64> {
    let mut sorted = evals.to_vec();
    sorted.sort_by(|x, y| y.abs().total_cmp(&x.abs()).then_with(|| y.total_cmp(x)));
    sorted.truncate(rank);
    sorted
}

fn run_randomized_svd_cov(runner: &mut CovRunner) -> Result<(), String> {
    // 1. Live differential oracle covering factor, factor_with_par, factor_with_omega, factor_into
    //    (tall 160x64 + wide 48x120) against ThinSvd and faer 0.23.2 thin_svd.
    let (m, n, rank, oversampling, n_power_iters, seed) = (160, 64, 12, 10, 2, 7501_u64);
    let sigmas: Vec<f64> = (0..rank).map(|j| 12.0 * 0.72_f64.powi(j as i32)).collect();
    let a = build_low_rank_rect(m, n, &sigmas, 1e-8, 7510)?;
    let omega = gen_dense(n, rank + oversampling, 7515);

    let a_f = ls_to_faer(a.as_ref());
    let svd_f = a_f
        .thin_svd()
        .map_err(|e| format!("faer thin_svd: {e:?}"))?;
    let s_f_all: Vec<f64> = (0..n).map(|i| svd_f.S().column_vector()[i]).collect();
    let s_f_top = &s_f_all[..rank];
    let opt_tail: f64 = s_f_all[rank..].iter().map(|&s| s * s).sum::<f64>().sqrt();
    let norm_a = frobenius_norm(a.as_ref()).map_err(|e| e.to_string())?;

    let thin_ls = ThinSvd::factor_thin_with_par(a.as_ref(), Par::Seq).map_err(|e| e.to_string())?;
    let mut rsvd_buf = RandomizedSvdBuffer::new();
    let mut ws = Workspace::new();

    let r_auto = RandomizedSvd::factor(a.as_ref(), rank, oversampling, n_power_iters, seed)
        .map_err(|e| e.to_string())?;
    let r_seq = RandomizedSvd::factor_with_par(
        a.as_ref(),
        rank,
        oversampling,
        n_power_iters,
        seed,
        Par::Seq,
    )
    .map_err(|e| e.to_string())?;
    let r_4t = RandomizedSvd::factor_with_par(
        a.as_ref(),
        rank,
        oversampling,
        n_power_iters,
        seed,
        Par::Threads(4),
    )
    .map_err(|e| e.to_string())?;
    let r_omega =
        RandomizedSvd::factor_with_omega(a.as_ref(), omega.as_ref(), rank, n_power_iters, Par::Seq)
            .map_err(|e| e.to_string())?;
    let r_into = RandomizedSvd::factor_into(
        a.as_ref(),
        rank,
        oversampling,
        n_power_iters,
        seed,
        Par::Seq,
        &mut rsvd_buf,
        &mut ws,
    )
    .map_err(|e| e.to_string())?;

    let det_ok = check_bitwise_eq_slice(r_seq.singular_values(), r_4t.singular_values())
        && check_bitwise_eq_mat(r_seq.u(), r_4t.u())
        && check_bitwise_eq_mat(r_seq.v(), r_4t.v())
        && check_bitwise_eq_slice(r_seq.singular_values(), r_into.singular_values())
        && check_bitwise_eq_mat(r_seq.u(), r_into.u())
        && check_bitwise_eq_mat(r_seq.v(), r_into.v());

    let mut max_sv_err = rel_vec_diff(&thin_ls.singular_values()[..rank], s_f_top);
    let mut max_ortho = 0.0_f64;
    let mut tail_ok = true;
    for res in [&r_auto, &r_seq, &r_omega, r_into] {
        max_sv_err = max_sv_err.max(rel_vec_diff(res.singular_values(), s_f_top));
        max_ortho = max_ortho.max(ortho_err(res.u())?).max(ortho_err(res.v())?);
        let recon = svd_recon_frob_err(a.as_ref(), res)?;
        tail_ok &= recon <= 1.05 * opt_tail + DENSE_TOL * norm_a;
    }

    // Wide matrix transpose-duality check (48 x 120, rank 8).
    let wide_sigmas: Vec<f64> = (0..8).map(|j| 10.0 * 0.7_f64.powi(j)).collect();
    let wide = build_low_rank_rect(48, 120, &wide_sigmas, 1e-8, 7520)?;
    let wide_f = ls_to_faer(wide.as_ref())
        .thin_svd()
        .map_err(|e| format!("faer wide thin_svd: {e:?}"))?;
    let wide_s_ref: Vec<f64> = (0..8).map(|i| wide_f.S().column_vector()[i]).collect();
    let r_wide = RandomizedSvd::factor_with_par(wide.as_ref(), 8, 8, 2, 7525, Par::Seq)
        .map_err(|e| e.to_string())?;
    max_sv_err = max_sv_err.max(rel_vec_diff(r_wide.singular_values(), &wide_s_ref));
    max_ortho = max_ortho
        .max(ortho_err(r_wide.u())?)
        .max(ortho_err(r_wide.v())?);

    let max_err = max_sv_err.max(max_ortho);
    check_tol("RandomizedSvd all methods", max_err, DENSE_TOL)?;
    runner.record_oracle(
        "Dense RandomizedSvd all methods",
        format!("sv={max_sv_err:.2e}, ortho={max_ortho:.2e}, tail={tail_ok}, det={det_ok}"),
        max_err,
        DENSE_TOL,
        tail_ok && det_ok,
    );

    if runner.bench_enabled() {
        // 1a. All 4 RandomizedSvd entry points (160x64, rank=12) vs idiomatic faer thin_svd.
        let (t_all, t_all_f) = pair(
            1,
            6,
            2,
            || {
                let s1 = RandomizedSvd::factor(
                    black_box(a.as_ref()),
                    rank,
                    oversampling,
                    n_power_iters,
                    seed,
                )
                .map_err(|e| e.to_string())?;
                let s2 = RandomizedSvd::factor_with_par(
                    black_box(a.as_ref()),
                    rank,
                    oversampling,
                    n_power_iters,
                    seed,
                    Par::Seq,
                )
                .map_err(|e| e.to_string())?;
                let s3 = RandomizedSvd::factor_with_omega(
                    black_box(a.as_ref()),
                    black_box(omega.as_ref()),
                    rank,
                    n_power_iters,
                    Par::Seq,
                )
                .map_err(|e| e.to_string())?;
                let s4 = RandomizedSvd::factor_into(
                    black_box(a.as_ref()),
                    rank,
                    oversampling,
                    n_power_iters,
                    seed,
                    Par::Seq,
                    &mut rsvd_buf,
                    &mut ws,
                )
                .map_err(|e| e.to_string())?;
                black_box((s1, s2, s3, s4.singular_values()));
                Ok(())
            },
            || {
                let f = black_box(&a_f)
                    .thin_svd()
                    .map_err(|e| format!("faer svd: {e:?}"))?;
                black_box(f);
                Ok(())
            },
        )?;
        runner.record_bench(
            "dense RandomizedSvd all methods 160x64 k=12",
            t_all,
            t_all_f,
            Baseline::Faer,
        );

        // 1b. Large rectangular workload: 1000x200, rank=16, oversampling=10, n_power_iters=2
        //     paired against idiomatic faer 0.23.2 thin_svd AND full ThinSvd.
        let (bm, bn, bk, bo, bq) = (1000, 200, 16, 10, 2);
        let big_sigmas: Vec<f64> = (0..24).map(|j| 20.0 * 0.78_f64.powi(j)).collect();
        let big_a = build_low_rank_rect(bm, bn, &big_sigmas, 1e-4, 7530)?;
        let big_a_f = ls_to_faer(big_a.as_ref());
        let mut big_buf = RandomizedSvdBuffer::new();
        let mut big_ws = Workspace::new();

        // Warm buffers before timing.
        let _ = RandomizedSvd::factor_into(
            big_a.as_ref(),
            bk,
            bo,
            bq,
            7535,
            Par::Seq,
            &mut big_buf,
            &mut big_ws,
        )
        .map_err(|e| e.to_string())?;

        let (t_ls, t_f) = pair(
            1,
            4,
            1,
            || {
                let res = RandomizedSvd::factor_into(
                    black_box(big_a.as_ref()),
                    bk,
                    bo,
                    bq,
                    7535,
                    Par::Seq,
                    &mut big_buf,
                    &mut big_ws,
                )
                .map_err(|e| e.to_string())?;
                black_box(res.singular_values());
                Ok(())
            },
            || {
                let f = black_box(&big_a_f)
                    .thin_svd()
                    .map_err(|e| format!("faer big svd: {e:?}"))?;
                black_box(f);
                Ok(())
            },
        )?;

        // Out-of-timer validation of the 1000x200 benchmark output vs faer & ThinSvd.
        let big_ls = RandomizedSvd::factor_into(
            big_a.as_ref(),
            bk,
            bo,
            bq,
            7535,
            Par::Seq,
            &mut big_buf,
            &mut big_ws,
        )
        .map_err(|e| e.to_string())?;
        let big_f_ref = big_a_f
            .thin_svd()
            .map_err(|e| format!("faer big svd check: {e:?}"))?;
        let big_s_ref: Vec<f64> = (0..bn).map(|i| big_f_ref.S().column_vector()[i]).collect();
        let big_opt_tail: f64 = big_s_ref[bk..].iter().map(|&s| s * s).sum::<f64>().sqrt();
        let big_norm = frobenius_norm(big_a.as_ref()).map_err(|e| e.to_string())?;
        let big_recon = svd_recon_frob_err(big_a.as_ref(), big_ls)?;
        if ortho_err(big_ls.u())? > 1e-13
            || ortho_err(big_ls.v())? > 1e-13
            || big_recon > 1.05 * big_opt_tail + DENSE_TOL * big_norm
        {
            return Err(format!(
                "RandomizedSvd 1000x200 validation failed: recon={big_recon:.3e}, opt={big_opt_tail:.3e}"
            ));
        }

        runner.record_bench(
            "dense RandomizedSvd::factor_into 1000x200 k=16",
            t_ls,
            t_f,
            Baseline::Faer,
        );

        // Paired sanity timing against full LinearSpan ThinSvd on identical 1000x200 input.
        let (t_rand, t_full) = pair(
            1,
            2,
            1,
            || {
                let res = RandomizedSvd::factor_with_par(
                    black_box(big_a.as_ref()),
                    bk,
                    bo,
                    bq,
                    7535,
                    Par::Seq,
                )
                .map_err(|e| e.to_string())?;
                black_box(res);
                Ok(())
            },
            || {
                let full = ThinSvd::factor_thin_with_par(black_box(big_a.as_ref()), Par::Seq)
                    .map_err(|e| e.to_string())?;
                black_box(full);
                Ok(())
            },
        )?;
        black_box((t_rand.median_ns, t_full.median_ns));
    }

    Ok(())
}

fn run_randomized_symeig_cov(runner: &mut CovRunner) -> Result<(), String> {
    // 1. Live differential oracle covering factor, factor_with_par, factor_with_omega, factor_into
    //    on symmetric indefinite spectrum (128x128, rank 10) + exact tie-break check vs SymEig & faer.
    let (n, rank, oversampling, n_power_iters, seed) = (128, 10, 10, 2, 7601_u64);
    let signal_evals = [14.0, -11.5, 9.0, -7.25, 5.5, -4.0, 2.75, -1.8, 1.1, -0.6];
    let a = build_low_rank_sym(n, &signal_evals, 1e-8, 7610)?;
    let omega = gen_dense(n, rank + oversampling, 7615);

    let a_f = ls_to_faer(a.as_ref());
    let eig_f = a_f
        .self_adjoint_eigen(Side::Lower)
        .map_err(|e| format!("faer symeig: {e:?}"))?;
    let ev_f_all: Vec<f64> = (0..n).map(|i| eig_f.S().column_vector()[i]).collect();
    let ev_f_top = top_abs_eigenvalues(&ev_f_all, rank);

    let full_ls = SymEig::factor_with_par(a.as_ref(), Par::Seq).map_err(|e| e.to_string())?;
    let ev_ls_top = top_abs_eigenvalues(full_ls.eigenvalues(), rank);

    let mut reig_buf = RandomizedSymEigBuffer::new();
    let mut ws = Workspace::new();

    let e_auto = RandomizedSymEig::factor(a.as_ref(), rank, oversampling, n_power_iters, seed)
        .map_err(|e| e.to_string())?;
    let e_seq = RandomizedSymEig::factor_with_par(
        a.as_ref(),
        rank,
        oversampling,
        n_power_iters,
        seed,
        Par::Seq,
    )
    .map_err(|e| e.to_string())?;
    let e_4t = RandomizedSymEig::factor_with_par(
        a.as_ref(),
        rank,
        oversampling,
        n_power_iters,
        seed,
        Par::Threads(4),
    )
    .map_err(|e| e.to_string())?;
    let e_omega = RandomizedSymEig::factor_with_omega(
        a.as_ref(),
        omega.as_ref(),
        rank,
        n_power_iters,
        Par::Seq,
    )
    .map_err(|e| e.to_string())?;
    let e_into = RandomizedSymEig::factor_into(
        a.as_ref(),
        rank,
        oversampling,
        n_power_iters,
        seed,
        Par::Seq,
        &mut reig_buf,
        &mut ws,
    )
    .map_err(|e| e.to_string())?;

    let det_ok = check_bitwise_eq_slice(e_seq.eigenvalues(), e_4t.eigenvalues())
        && check_bitwise_eq_mat(e_seq.eigenvectors(), e_4t.eigenvectors())
        && check_bitwise_eq_slice(e_seq.eigenvalues(), e_into.eigenvalues())
        && check_bitwise_eq_mat(e_seq.eigenvectors(), e_into.eigenvectors());

    let mut max_ev_err = rel_vec_diff(&ev_ls_top, &ev_f_top);
    let mut max_ortho = 0.0_f64;
    let mut max_ritz = 0.0_f64;
    for res in [&e_auto, &e_seq, &e_omega, e_into] {
        max_ev_err = max_ev_err.max(rel_vec_diff(res.eigenvalues(), &ev_f_top));
        max_ortho = max_ortho.max(ortho_err(res.eigenvectors())?);
        max_ritz = max_ritz.max(symeig_ritz_rel_err(a.as_ref(), res)?);
    }

    // Exact +lambda / -lambda tie-break check on exact diagonal.
    let mut diag_tie = Mat::<f64>::zeros(12, 12);
    diag_tie[(0, 0)] = -5.0;
    diag_tie[(1, 1)] = 5.0;
    diag_tie[(2, 2)] = -9.0;
    diag_tie[(3, 3)] = 12.0;
    let e_tie = RandomizedSymEig::factor_with_par(diag_tie.as_ref(), 4, 8, 0, 1, Par::Seq)
        .map_err(|e| e.to_string())?;
    let tie_ok = check_bitwise_eq_slice(e_tie.eigenvalues(), &[12.0, -9.0, 5.0, -5.0]);

    let max_err = max_ev_err.max(max_ortho).max(max_ritz);
    check_tol("RandomizedSymEig all methods", max_err, DENSE_TOL)?;
    runner.record_oracle(
        "Dense RandomizedSymEig all methods",
        format!(
            "ev={max_ev_err:.2e}, ritz={max_ritz:.2e}, ortho={max_ortho:.2e}, tie={tie_ok}, det={det_ok}"
        ),
        max_err,
        DENSE_TOL,
        tie_ok && det_ok,
    );

    if runner.bench_enabled() {
        // 2a. All 4 RandomizedSymEig entry points (128x128, rank=10) vs idiomatic faer EVD.
        let (t_all, t_all_f) = pair(
            1,
            6,
            2,
            || {
                let e1 = RandomizedSymEig::factor(
                    black_box(a.as_ref()),
                    rank,
                    oversampling,
                    n_power_iters,
                    seed,
                )
                .map_err(|e| e.to_string())?;
                let e2 = RandomizedSymEig::factor_with_par(
                    black_box(a.as_ref()),
                    rank,
                    oversampling,
                    n_power_iters,
                    seed,
                    Par::Seq,
                )
                .map_err(|e| e.to_string())?;
                let e3 = RandomizedSymEig::factor_with_omega(
                    black_box(a.as_ref()),
                    black_box(omega.as_ref()),
                    rank,
                    n_power_iters,
                    Par::Seq,
                )
                .map_err(|e| e.to_string())?;
                let e4 = RandomizedSymEig::factor_into(
                    black_box(a.as_ref()),
                    rank,
                    oversampling,
                    n_power_iters,
                    seed,
                    Par::Seq,
                    &mut reig_buf,
                    &mut ws,
                )
                .map_err(|e| e.to_string())?;
                black_box((e1, e2, e3, e4.eigenvalues()));
                Ok(())
            },
            || {
                let f = black_box(&a_f)
                    .self_adjoint_eigen(Side::Lower)
                    .map_err(|e| format!("faer evd: {e:?}"))?;
                black_box(f);
                Ok(())
            },
        )?;
        runner.record_bench(
            "dense RandomizedSymEig all methods 128x128 k=10",
            t_all,
            t_all_f,
            Baseline::Faer,
        );

        // 2b. Large symmetric workload: 1000x1000, rank=16, oversampling=10, n_power_iters=2
        //     paired against idiomatic faer 0.23.2 self_adjoint_eigen AND full SymEig.
        let (bn, bk, bo, bq) = (1000, 16, 10, 2);
        let big_evals: Vec<f64> = (0_usize..24)
            .map(|j| {
                let sign = if j.is_multiple_of(2) { 1.0 } else { -1.0 };
                sign * 25.0 * 0.78_f64.powi(j as i32)
            })
            .collect();
        let big_a = build_low_rank_sym(bn, &big_evals, 1e-4, 7630)?;
        let big_a_f = ls_to_faer(big_a.as_ref());
        let mut big_buf = RandomizedSymEigBuffer::new();
        let mut big_ws = Workspace::new();

        // Warm buffers before timing.
        let _ = RandomizedSymEig::factor_into(
            big_a.as_ref(),
            bk,
            bo,
            bq,
            7635,
            Par::Seq,
            &mut big_buf,
            &mut big_ws,
        )
        .map_err(|e| e.to_string())?;

        let (t_ls, t_f) = pair(
            1,
            4,
            1,
            || {
                let res = RandomizedSymEig::factor_into(
                    black_box(big_a.as_ref()),
                    bk,
                    bo,
                    bq,
                    7635,
                    Par::Seq,
                    &mut big_buf,
                    &mut big_ws,
                )
                .map_err(|e| e.to_string())?;
                black_box(res.eigenvalues());
                Ok(())
            },
            || {
                let f = black_box(&big_a_f)
                    .self_adjoint_eigen(Side::Lower)
                    .map_err(|e| format!("faer big evd: {e:?}"))?;
                black_box(f);
                Ok(())
            },
        )?;

        // Out-of-timer validation of the 1000x1000 benchmark output vs faer.
        let big_ls = RandomizedSymEig::factor_into(
            big_a.as_ref(),
            bk,
            bo,
            bq,
            7635,
            Par::Seq,
            &mut big_buf,
            &mut big_ws,
        )
        .map_err(|e| e.to_string())?;
        let big_f_ref = big_a_f
            .self_adjoint_eigen(Side::Lower)
            .map_err(|e| format!("faer big evd check: {e:?}"))?;
        let big_ev_all: Vec<f64> = (0..bn).map(|i| big_f_ref.S().column_vector()[i]).collect();
        let big_ev_top = top_abs_eigenvalues(&big_ev_all, bk);
        let big_ev_err = rel_vec_diff(big_ls.eigenvalues(), &big_ev_top);
        let big_ritz = symeig_ritz_rel_err(big_a.as_ref(), big_ls)?;
        if ortho_err(big_ls.eigenvectors())? > 1e-13 || big_ev_err > 1e-5 || big_ritz > 1e-4 {
            return Err(format!(
                "RandomizedSymEig 1000x1000 validation failed: ev={big_ev_err:.3e}, ritz={big_ritz:.3e}"
            ));
        }

        runner.record_bench(
            "dense RandomizedSymEig::factor_into 1000x1000 k=16",
            t_ls,
            t_f,
            Baseline::Faer,
        );

        // Paired sanity timing against full LinearSpan SymEig on identical 1000x1000 input.
        let (t_rand, t_full) = pair(
            1,
            2,
            1,
            || {
                let res = RandomizedSymEig::factor_with_par(
                    black_box(big_a.as_ref()),
                    bk,
                    bo,
                    bq,
                    7635,
                    Par::Seq,
                )
                .map_err(|e| e.to_string())?;
                black_box(res);
                Ok(())
            },
            || {
                let full = SymEig::factor_with_par(black_box(big_a.as_ref()), Par::Seq)
                    .map_err(|e| e.to_string())?;
                black_box(full);
                Ok(())
            },
        )?;
        black_box((t_rand.median_ns, t_full.median_ns));
    }

    Ok(())
}

pub(crate) fn run(runner: &mut CovRunner) -> Result<(), String> {
    run_randomized_svd_cov(runner)?;
    run_randomized_symeig_cov(runner)
}
