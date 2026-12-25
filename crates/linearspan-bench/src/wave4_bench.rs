//! Wave 4 paired benchmarks (`--bench-wave4` / `--bench-wave4-tsv`) with out-of-timer numerical
//! validation and canonical 17-column TSV telemetry (`# key=value` provenance header emitted by
//! `main.rs`).
//!
//! Wave 4a (`#35` — `LowRankWoodbury`):
//! - Factorization + solve + `log_det` of $H = D + \alpha B^\top B$ and $H = D + U M U^\top$ at
//!   `(N = 2000, r = 32)` and `(N = 5000, r = 64)` vs:
//!   1. Dense `faer 0.23.2` Cholesky (`N x N` `llt(Side::Lower)`), quantifying the $O(N r^2)$ vs
//!      $O(N^3 / 3)$ algorithmic speedup without $N \times N$ materialization.
//!   2. Idiomatic `faer 0.23.2` direct capacitance Woodbury ($S = I_r + V D^{-1} V^\top$ via
//!      `faer::linalg::matmul::matmul` + `S.llt(Side::Lower)` + `faer` matmul/solve) across both
//!      factorization (`1T` and `4T`), 16 repeated single-RHS `solve_in_place` calls, and BLAS-3
//!      multi-RHS `solve_mat_into` (`k = 16`).

#![allow(
    clippy::print_stdout,
    reason = "CLI benchmark harness emits human-readable timing tables and TSV rows to stdout"
)]

use std::hint::black_box;

use faer::linalg::matmul::{self as faer_matmul};
use faer::linalg::solvers::Solve;
use faer::{Accum, Side};
use linearspan::{LowRankWoodbury, Mat, Par, Workspace, blas};

use crate::bench::{Baseline, fmt_time};
use crate::data::{
    col_to_faer_mat, gen_col, gen_dense, gen_spd, ls_to_faer, rel_frob_diff_ls_vs_faer,
    rel_vec_diff,
};
use crate::timing::{Timing, pair};

const DENSE_TOL: f64 = 1e-11;

const WAVE4_TSV_HEADER: &str = concat!(
    "suite\tregime\tthreads_requested\tworkload\tcomparable\tls_median_ns\tls_min_ns\t",
    "baseline_median_ns\tbaseline_min_ns\tbaseline\trole\tbaseline_version\tvalidation\t",
    "warmup_samples\tinner_iters\tls_elapsed_ns\tbaseline_elapsed_ns"
);

#[derive(Clone, Copy)]
struct Wave4Reporter {
    tsv: bool,
    regime: u8,
    threads: usize,
}

impl Wave4Reporter {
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

    fn row(self, label: &str, ls: &Timing, other: &Timing, flops: Option<f64>, baseline: Baseline) {
        let (base_id, base_ver) = match baseline {
            Baseline::Faer => ("faer", "0.23.2"),
            Baseline::PentaLdl => ("penta-ldl-proxy", "1"),
            Baseline::GridPcg => ("jacobi-pcg-proxy", "1"),
            Baseline::Amd => ("amd+strict", "0.2.2"),
        };
        if self.tsv {
            println!(
                "wave4\t{}\t{}\t{label}\ttrue\t{}\t{}\t{}\t{}\t{base_id}\trequired\t{base_ver}\tpass\t{}\t{}\t{}\t{}",
                self.regime,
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

/// Idiomatic `faer 0.23.2` direct capacitance Woodbury reference for $H = D + \alpha B^\top B$.
struct FaerCapacitanceWoodbury {
    alpha: f64,
    inv_diag: Vec<f64>,
    w_mat: faer::Mat<f64>,
    llt_s: faer::linalg::solvers::Llt<f64>,
    log_det: f64,
}

impl FaerCapacitanceWoodbury {
    fn factor_low_rank_plus_diag(
        alpha: f64,
        b: faer::MatRef<'_, f64>,
        diag: &[f64],
        par: faer::Par,
    ) -> Result<Self, String> {
        let r = b.nrows();
        let n = b.ncols();
        let mut inv_diag = Vec::with_capacity(n);
        let mut log_d = 0.0_f64;
        for &di in diag {
            inv_diag.push(1.0 / di);
            log_d += di.ln();
        }
        let w_mat = faer::Mat::from_fn(n, r, |i, k| inv_diag[i] * b[(k, i)]);
        let mut s_mat = faer::Mat::<f64>::zeros(r, r);
        faer_matmul::matmul(&mut s_mat, Accum::Replace, b, &w_mat, alpha, par);
        for k in 0..r {
            s_mat[(k, k)] += 1.0;
        }
        let llt_s = s_mat
            .llt(Side::Lower)
            .map_err(|e| format!("faer capacitance llt: {e:?}"))?;
        let log_s: f64 = (0..r).map(|k| 2.0 * llt_s.L()[(k, k)].ln()).sum();
        Ok(Self {
            alpha,
            inv_diag,
            w_mat,
            llt_s,
            log_det: log_d + log_s,
        })
    }

    fn factor_general(
        diag: &[f64],
        u: faer::MatRef<'_, f64>,
        m: faer::MatRef<'_, f64>,
        par: faer::Par,
    ) -> Result<Self, String> {
        let n = u.nrows();
        let r = u.ncols();
        let llt_m = m
            .llt(Side::Lower)
            .map_err(|e| format!("faer M llt: {e:?}"))?;
        let mut vt = faer::Mat::<f64>::zeros(n, r);
        faer_matmul::matmul(&mut vt, Accum::Replace, u, llt_m.L(), 1.0, par);
        let mut inv_diag = Vec::with_capacity(n);
        let mut log_d = 0.0_f64;
        for &di in diag {
            inv_diag.push(1.0 / di);
            log_d += di.ln();
        }
        let w_mat = faer::Mat::from_fn(n, r, |i, k| inv_diag[i] * vt[(i, k)]);
        let mut s_mat = faer::Mat::<f64>::zeros(r, r);
        faer_matmul::matmul(&mut s_mat, Accum::Replace, vt.transpose(), &w_mat, 1.0, par);
        for k in 0..r {
            s_mat[(k, k)] += 1.0;
        }
        let llt_s = s_mat
            .llt(Side::Lower)
            .map_err(|e| format!("faer general capacitance llt: {e:?}"))?;
        let log_s: f64 = (0..r).map(|k| 2.0 * llt_s.L()[(k, k)].ln()).sum();
        Ok(Self {
            alpha: 1.0,
            inv_diag,
            w_mat,
            llt_s,
            log_det: log_d + log_s,
        })
    }

    fn solve_in_place(&self, y: &mut faer::Mat<f64>, t_scratch: &mut faer::Mat<f64>) {
        faer_matmul::matmul(
            t_scratch.as_mut(),
            Accum::Replace,
            self.w_mat.transpose(),
            y.as_ref(),
            1.0,
            faer::Par::Seq,
        );
        self.llt_s.solve_in_place(t_scratch.as_mut());
        for (i, &inv_d) in self.inv_diag.iter().enumerate() {
            y[(i, 0)] *= inv_d;
        }
        faer_matmul::matmul(
            y.as_mut(),
            Accum::Add,
            &self.w_mat,
            t_scratch.as_ref(),
            -self.alpha,
            faer::Par::Seq,
        );
    }

    fn solve_mat_into(
        &self,
        rhs: faer::MatRef<'_, f64>,
        out: &mut faer::Mat<f64>,
        t_scratch: &mut faer::Mat<f64>,
    ) {
        let (n, ncols) = (rhs.nrows(), rhs.ncols());
        faer_matmul::matmul(
            t_scratch.as_mut(),
            Accum::Replace,
            self.w_mat.transpose(),
            rhs,
            1.0,
            faer::Par::Seq,
        );
        self.llt_s.solve_in_place(t_scratch.as_mut());
        for j in 0..ncols {
            for (i, &inv_d) in self.inv_diag.iter().enumerate().take(n) {
                out[(i, j)] = inv_d * rhs[(i, j)];
            }
        }
        faer_matmul::matmul(
            out.as_mut(),
            Accum::Add,
            &self.w_mat,
            t_scratch.as_ref(),
            -self.alpha,
            faer::Par::Seq,
        );
    }
}

fn warm_up() -> Result<(), String> {
    let n = 256;
    let r = 16;
    let diag: Vec<f64> = (0..n).map(|i| 1.0 + 0.05 * (i % 17) as f64).collect();
    let b = gen_dense(r, n, 4001);
    let b_f = ls_to_faer(b.as_ref());
    let rhs = gen_col(n, 4002);
    let mut rhs_work = rhs.as_slice().to_vec();
    let mut y_f = col_to_faer_mat(rhs.as_slice());
    let mut t_f = faer::Mat::<f64>::zeros(r, 1);
    let mut ws = Workspace::new();
    for _ in 0..8 {
        let wb =
            LowRankWoodbury::factor_low_rank_plus_diag_with_par(1.5, b.as_ref(), &diag, Par::Seq)
                .map_err(|e| e.to_string())?;
        rhs_work.copy_from_slice(rhs.as_slice());
        wb.solve_in_place(&mut rhs_work, &mut ws)
            .map_err(|e| e.to_string())?;
        black_box(&rhs_work);

        let fb = FaerCapacitanceWoodbury::factor_low_rank_plus_diag(
            1.5,
            b_f.as_ref(),
            &diag,
            faer::Par::Seq,
        )?;
        for i in 0..n {
            y_f[(i, 0)] = rhs[i];
        }
        fb.solve_in_place(&mut y_f, &mut t_f);
        black_box(&y_f);
    }
    Ok(())
}

fn check_scalar_parity(label: &str, got: f64, want: f64) -> Result<(), String> {
    let err = (got - want).abs() / want.abs().max(1.0);
    if err.is_finite() && err <= DENSE_TOL {
        Ok(())
    } else {
        Err(format!(
            "{label} scalar mismatch: got={got} want={want} rel={err:e}"
        ))
    }
}

fn bench_woodbury_vs_dense_faer_cholesky(rep: Wave4Reporter) -> Result<(), String> {
    rep.section("Wave 4a (#35): LowRankWoodbury vs Dense faer N x N Cholesky (Seq, 1T)");

    for &(n, r, samples) in &[(2000_usize, 32_usize, 4_usize), (5000, 64, 2)] {
        let alpha = 1.6_f64;
        let scale = 1.0 / (n as f64).sqrt();
        let diag: Vec<f64> = (0..n)
            .map(|i| 0.75 + 0.05 * ((i * 7) % 31) as f64)
            .collect();
        let raw_b = gen_dense(r, n, 4300 + n as u64);
        let b = Mat::from_fn(r, n, |i, j| raw_b[(i, j)] * scale);
        let rhs = gen_col(n, 4400 + n as u64);
        let rhs_f = col_to_faer_mat(rhs.as_slice());

        // Materialize dense H out-of-timer so the dense Cholesky baseline measures pure N x N LLT + solve.
        let mut h_dense = blas::gemm(b.as_ref().transpose(), b.as_ref(), Par::Threads(4))
            .map_err(|e| e.to_string())?;
        blas::mat_scal_in_place(alpha, h_dense.as_mut()).map_err(|e| e.to_string())?;
        for (i, &di) in diag.iter().enumerate() {
            h_dense[(i, i)] += di;
        }
        let h_faer = ls_to_faer(h_dense.as_ref());

        // Out-of-timer exactness verification (solution + Matrix Determinant Lemma log_det).
        let wb_check =
            LowRankWoodbury::factor_low_rank_plus_diag_with_par(alpha, b.as_ref(), &diag, Par::Seq)
                .map_err(|e| e.to_string())?;
        let x_ls = wb_check.solve(rhs.as_slice()).map_err(|e| e.to_string())?;
        let llt_dense = h_faer
            .llt(Side::Lower)
            .map_err(|e| format!("dense faer llt N={n}: {e:?}"))?;
        let x_dense_mat = llt_dense.solve(&rhs_f);
        let x_dense: Vec<f64> = (0..n).map(|i| x_dense_mat[(i, 0)]).collect();
        let ld_dense: f64 = (0..n).map(|i| 2.0 * llt_dense.L()[(i, i)].ln()).sum();
        let sol_err = rel_vec_diff(x_ls.as_slice(), &x_dense);
        if !sol_err.is_finite() || sol_err > DENSE_TOL {
            return Err(format!(
                "Woodbury vs dense Cholesky N={n} r={r} sol_err={sol_err:e}"
            ));
        }
        check_scalar_parity(
            &format!("Woodbury log_det N={n} r={r}"),
            wb_check.log_det(),
            ld_dense,
        )?;

        let (t_ls, t_f) = pair(
            1,
            samples,
            1,
            || {
                let wb = LowRankWoodbury::factor_low_rank_plus_diag_with_par(
                    alpha,
                    b.as_ref(),
                    &diag,
                    Par::Seq,
                )
                .map_err(|e| e.to_string())?;
                let x = wb.solve(rhs.as_slice()).map_err(|e| e.to_string())?;
                black_box((wb.log_det(), x));
                Ok(())
            },
            || {
                let f = h_faer.llt(Side::Lower).map_err(|e| format!("{e:?}"))?;
                let x = f.solve(&rhs_f);
                black_box(x);
                Ok(())
            },
        )?;
        rep.row(
            &format!("Woodbury factor+solve N={n} r={r} vs dense LLT"),
            &t_ls,
            &t_f,
            None,
            Baseline::Faer,
        );
    }
    Ok(())
}

fn bench_woodbury_vs_faer_capacitance(tsv: bool) -> Result<(), String> {
    const K_RHS: usize = 16;
    const REPEAT_SOLVES: usize = 16;

    for &(par_ls, par_f, threads, tag) in &[
        (Par::Seq, faer::Par::Seq, 1_usize, "1T"),
        (Par::Threads(4), faer::Par::rayon(4), 4_usize, "4T"),
    ] {
        faer::set_global_parallelism(par_f);
        let rep = Wave4Reporter {
            tsv,
            regime: 8,
            threads: par_f.degree(),
        };
        rep.section(&format!(
            "Wave 4a (#35): LowRankWoodbury vs Direct faer Capacitance Woodbury ({tag})"
        ));

        for &(n, r, samples) in &[(2000_usize, 32_usize, 6_usize), (5000, 64, 4)] {
            let alpha = 1.6_f64;
            let scale = 1.0 / (n as f64).sqrt();
            let diag: Vec<f64> = (0..n)
                .map(|i| 0.75 + 0.05 * ((i * 7) % 31) as f64)
                .collect();
            let raw_b = gen_dense(r, n, 4500 + n as u64);
            let b = Mat::from_fn(r, n, |i, j| raw_b[(i, j)] * scale);
            let b_f = ls_to_faer(b.as_ref());

            let raw_u = gen_dense(n, r, 4600 + n as u64);
            let u = Mat::from_fn(n, r, |i, j| raw_u[(i, j)] * scale);
            let m_spd = gen_spd(r, 4700 + r as u64);
            let u_f = ls_to_faer(u.as_ref());
            let m_f = ls_to_faer(m_spd.as_ref());

            // 1. Factor D + alpha * B^T * B
            let wb_lr = LowRankWoodbury::factor_low_rank_plus_diag_with_par(
                alpha,
                b.as_ref(),
                &diag,
                par_ls,
            )
            .map_err(|e| e.to_string())?;
            let fb_lr = FaerCapacitanceWoodbury::factor_low_rank_plus_diag(
                alpha,
                b_f.as_ref(),
                &diag,
                par_f,
            )?;
            check_scalar_parity(
                &format!("factor_low_rank_plus_diag log_det N={n} r={r}"),
                wb_lr.log_det(),
                fb_lr.log_det,
            )?;

            let factor_lr_flops = (n * r * (r + 1) + (r * r * r) / 3) as f64;
            let (t_ls_flr, t_f_flr) = pair(
                1,
                samples,
                1,
                || {
                    let f = LowRankWoodbury::factor_low_rank_plus_diag_with_par(
                        alpha,
                        b.as_ref(),
                        &diag,
                        par_ls,
                    )
                    .map_err(|e| e.to_string())?;
                    black_box(&f);
                    Ok(())
                },
                || {
                    let f = FaerCapacitanceWoodbury::factor_low_rank_plus_diag(
                        alpha,
                        b_f.as_ref(),
                        &diag,
                        par_f,
                    )?;
                    black_box(&f);
                    Ok(())
                },
            )?;
            rep.row(
                &format!("Woodbury factor(D+aB'B) N={n} r={r} ({tag})"),
                &t_ls_flr,
                &t_f_flr,
                Some(factor_lr_flops),
                Baseline::Faer,
            );

            // 2. Factor D + U * M * U^T
            let wb_gen =
                LowRankWoodbury::factor_general_with_par(&diag, u.as_ref(), m_spd.as_ref(), par_ls)
                    .map_err(|e| e.to_string())?;
            let fb_gen =
                FaerCapacitanceWoodbury::factor_general(&diag, u_f.as_ref(), m_f.as_ref(), par_f)?;
            check_scalar_parity(
                &format!("factor_general log_det N={n} r={r}"),
                wb_gen.log_det(),
                fb_gen.log_det,
            )?;

            let factor_gen_flops = (2 * n * r * r + n * r * (r + 1) + 2 * (r * r * r) / 3) as f64;
            let (t_ls_fgen, t_f_fgen) = pair(
                1,
                samples,
                1,
                || {
                    let f = LowRankWoodbury::factor_general_with_par(
                        &diag,
                        u.as_ref(),
                        m_spd.as_ref(),
                        par_ls,
                    )
                    .map_err(|e| e.to_string())?;
                    black_box(&f);
                    Ok(())
                },
                || {
                    let f = FaerCapacitanceWoodbury::factor_general(
                        &diag,
                        u_f.as_ref(),
                        m_f.as_ref(),
                        par_f,
                    )?;
                    black_box(&f);
                    Ok(())
                },
            )?;
            rep.row(
                &format!("Woodbury factor(D+UMU') N={n} r={r} ({tag})"),
                &t_ls_fgen,
                &t_f_fgen,
                Some(factor_gen_flops),
                Baseline::Faer,
            );

            // Repeated single-RHS & multi-RHS solves run sequentially (`1T` section only to avoid duplication).
            if threads == 1 {
                let rhs_vec = gen_col(n, 4800 + n as u64);
                let rhs_mat = gen_dense(n, K_RHS, 4900 + n as u64);
                let rhs_mat_f = ls_to_faer(rhs_mat.as_ref());

                let mut ws_vec = Workspace::with_capacity_bytes(wb_lr.workspace_bytes())
                    .map_err(|e| e.to_string())?;
                let mut x_ip = rhs_vec.as_slice().to_vec();
                let mut y_f = col_to_faer_mat(rhs_vec.as_slice());
                let mut t1_f = faer::Mat::<f64>::zeros(r, 1);

                wb_lr
                    .solve_in_place(&mut x_ip, &mut ws_vec)
                    .map_err(|e| e.to_string())?;
                fb_lr.solve_in_place(&mut y_f, &mut t1_f);
                let y_f_vec: Vec<f64> = (0..n).map(|i| y_f[(i, 0)]).collect();
                let vec_err = rel_vec_diff(&x_ip, &y_f_vec);
                if !vec_err.is_finite() || vec_err > DENSE_TOL {
                    return Err(format!("solve_in_place parity N={n} r={r}: {vec_err:e}"));
                }

                let solve_16_flops = (REPEAT_SOLVES * (4 * n * r + 2 * r * r + n)) as f64;
                let (t_ls_s16, t_f_s16) = pair(
                    1,
                    samples,
                    1,
                    || {
                        for _ in 0..REPEAT_SOLVES {
                            x_ip.copy_from_slice(rhs_vec.as_slice());
                            wb_lr
                                .solve_in_place(&mut x_ip, &mut ws_vec)
                                .map_err(|e| e.to_string())?;
                            black_box(&x_ip);
                        }
                        Ok(())
                    },
                    || {
                        for _ in 0..REPEAT_SOLVES {
                            for i in 0..n {
                                y_f[(i, 0)] = rhs_vec[i];
                            }
                            fb_lr.solve_in_place(&mut y_f, &mut t1_f);
                            black_box(&y_f);
                        }
                        Ok(())
                    },
                )?;
                rep.row(
                    &format!("Woodbury 16x solve_in_place N={n} r={r}"),
                    &t_ls_s16,
                    &t_f_s16,
                    Some(solve_16_flops),
                    Baseline::Faer,
                );

                let mut ws_mat = Workspace::with_capacity_bytes(
                    wb_gen
                        .solve_mat_workspace_bytes(K_RHS)
                        .map_err(|e| e.to_string())?,
                )
                .map_err(|e| e.to_string())?;
                let mut out_ls = Mat::<f64>::zeros(n, K_RHS);
                let mut out_f = faer::Mat::<f64>::zeros(n, K_RHS);
                let mut tk_f = faer::Mat::<f64>::zeros(r, K_RHS);

                wb_gen
                    .solve_mat_into(rhs_mat.as_ref(), out_ls.as_mut(), &mut ws_mat)
                    .map_err(|e| e.to_string())?;
                fb_gen.solve_mat_into(rhs_mat_f.as_ref(), &mut out_f, &mut tk_f);
                let mat_err = rel_frob_diff_ls_vs_faer(out_ls.as_ref(), out_f.as_ref());
                if !mat_err.is_finite() || mat_err > DENSE_TOL {
                    return Err(format!("solve_mat_into parity N={n} r={r}: {mat_err:e}"));
                }

                let solve_mat_flops = (K_RHS * (4 * n * r + 2 * r * r + n)) as f64;
                let (t_ls_sm, t_f_sm) = pair(
                    1,
                    samples,
                    2,
                    || {
                        wb_gen
                            .solve_mat_into(rhs_mat.as_ref(), out_ls.as_mut(), &mut ws_mat)
                            .map_err(|e| e.to_string())?;
                        black_box(&out_ls);
                        Ok(())
                    },
                    || {
                        fb_gen.solve_mat_into(rhs_mat_f.as_ref(), &mut out_f, &mut tk_f);
                        black_box(&out_f);
                        Ok(())
                    },
                )?;
                rep.row(
                    &format!("Woodbury solve_mat_into N={n} r={r} k={K_RHS}"),
                    &t_ls_sm,
                    &t_f_sm,
                    Some(solve_mat_flops),
                    Baseline::Faer,
                );
            }
        }
    }
    Ok(())
}

pub(crate) fn run(tsv: bool) -> Result<(), String> {
    warm_up()?;
    faer::set_global_parallelism(faer::Par::Seq);
    if tsv {
        println!("{WAVE4_TSV_HEADER}");
    } else {
        println!("Reference median divided by LinearSpan median. Ratios over 1 favor LinearSpan.");
    }
    let rep = Wave4Reporter {
        tsv,
        regime: 8,
        threads: 1,
    };
    bench_woodbury_vs_dense_faer_cholesky(rep)?;
    bench_woodbury_vs_faer_capacitance(tsv)
}
