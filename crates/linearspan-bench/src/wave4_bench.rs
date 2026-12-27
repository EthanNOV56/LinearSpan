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
//!
//! Wave 4b (`#36` — `WeightedOrthogonalProjector` + `IndicatorSubspace`):
//! - Build + projection onto $(\operatorname{span}(E) + \operatorname{span}(X))^{\perp_W}$ at
//!   `(m = 2000, B = 100, k = 10)` and `(m = 5000, B = 200, k = 12)` vs:
//!   1. Dense expanded `faer 0.23.2` Householder QR on pre-materialized
//!      $W^{1/2}[E, X] \in \mathbb{R}^{m \times (B + k)}$, quantifying the $O(m k^2)$ vs
//!      $O(m (B + k)^2)$ algorithmic speedup without $m \times (B + k)$ materialization.
//!   2. Idiomatic `faer 0.23.2` partitioned projector (weighted block-average removal +
//!      `faer` thin QR `compute_thin_Q()` + `faer::linalg::matmul::matmul` projection) across
//!      `build`, 16 repeated single-RHS `project_in_place` calls, and BLAS-3 multi-RHS
//!      `project_mat_into` (`ncols = 16`).

#![allow(
    clippy::print_stdout,
    reason = "CLI benchmark harness emits human-readable timing tables and TSV rows to stdout"
)]

use std::hint::black_box;

use faer::linalg::matmul::{self as faer_matmul};
use faer::linalg::solvers::{Solve, SolveLstsq};
use faer::{Accum, Side};
use linearspan::{
    IndicatorSubspace, LowRankWoodbury, Mat, Par, WeightedOrthogonalProjector, Workspace, blas,
    two_prod, two_prod_fma, two_sqr, two_sum,
};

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
        self.row_with_ref(label, ls, other, flops, base_id, base_ver);
    }

    fn row_with_ref(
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

    let block_ids: Vec<usize> = (0..n).map(|i| i % 16).collect();
    let weights: Vec<f64> = (0..n).map(|i| 0.5 + 0.1 * (i % 13) as f64).collect();
    let x_proj = gen_dense(n, 8, 4003);
    let x_proj_f = ls_to_faer(x_proj.as_ref());
    for _ in 0..8 {
        let proj = WeightedOrthogonalProjector::build(
            n,
            IndicatorSubspace::Partition {
                block_ids: &block_ids,
                num_blocks: 16,
            },
            Some(&weights),
            x_proj.as_ref(),
            None,
        )
        .map_err(|e| e.to_string())?;
        rhs_work.copy_from_slice(rhs.as_slice());
        proj.project_in_place(&mut rhs_work, &mut ws)
            .map_err(|e| e.to_string())?;
        black_box(&rhs_work);

        let fp = FaerPartitionedProjector::build(&block_ids, 16, &weights, x_proj_f.as_ref());
        for i in 0..n {
            y_f[(i, 0)] = rhs[i];
        }
        fp.project_in_place(&mut y_f, &mut t_f, &mut [0.0; 16]);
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
    bench_woodbury_vs_faer_capacitance(tsv)?;
    faer::set_global_parallelism(faer::Par::Seq);
    bench_projector_vs_dense_expanded_faer_qr(rep)?;
    bench_projector_vs_faer_partitioned_qr(rep)?;
    bench_projector_wave4_micro(rep)?;
    bench_stb_pack_unpack(rep)?;
    bench_eft_lanes_and_two_prod(rep)
}

/// Idiomatic `faer 0.23.2` partitioned orthogonal complement projector: removes weighted block
/// averages in $O(m)$, factors $W^{1/2} \tilde{X} = \tilde{Q} R$ via `faer` Householder QR
/// (`compute_thin_Q`), and projects via pre-scaled $Q = W^{-1/2} \tilde{Q}$ and
/// $Q_W = W^{1/2} \tilde{Q}$ using `faer::linalg::matmul::matmul`.
struct FaerPartitionedProjector {
    block_ids: Vec<usize>,
    weights: Vec<f64>,
    inv_block_w: Vec<f64>,
    q_mat: faer::Mat<f64>,
    qw_mat: faer::Mat<f64>,
}

impl FaerPartitionedProjector {
    fn build(
        block_ids: &[usize],
        num_blocks: usize,
        weights: &[f64],
        x: faer::MatRef<'_, f64>,
    ) -> Self {
        let (m, k) = (x.nrows(), x.ncols());
        let mut block_w = vec![0.0_f64; num_blocks];
        for (&b, &wi) in block_ids.iter().zip(weights) {
            block_w[b] += wi;
        }
        let inv_block_w: Vec<f64> = block_w
            .into_iter()
            .map(|s| if s > 0.0 { 1.0 / s } else { 0.0 })
            .collect();

        let mut sw = Vec::with_capacity(m);
        let mut inv_sw = Vec::with_capacity(m);
        for &wi in weights {
            let r = wi.sqrt();
            sw.push(r);
            inv_sw.push(1.0 / r);
        }

        let mut wx_tilde = faer::Mat::<f64>::zeros(m, k);
        let mut sums = vec![0.0_f64; num_blocks];
        for j in 0..k {
            sums.fill(0.0);
            for i in 0..m {
                sums[block_ids[i]] += weights[i] * x[(i, j)];
            }
            for (s, &iw) in sums.iter_mut().zip(&inv_block_w) {
                *s *= iw;
            }
            for i in 0..m {
                wx_tilde[(i, j)] = sw[i] * (x[(i, j)] - sums[block_ids[i]]);
            }
        }

        let q_tilde = wx_tilde.qr().compute_thin_Q();
        let q_mat = faer::Mat::from_fn(m, k, |i, j| inv_sw[i] * q_tilde[(i, j)]);
        let qw_mat = faer::Mat::from_fn(m, k, |i, j| sw[i] * q_tilde[(i, j)]);
        Self {
            block_ids: block_ids.to_vec(),
            weights: weights.to_vec(),
            inv_block_w,
            q_mat,
            qw_mat,
        }
    }

    fn apply_blocks_col(&self, y: &mut faer::Mat<f64>, col: usize, sums: &mut [f64]) {
        sums.fill(0.0);
        for (i, (&b, &wi)) in self.block_ids.iter().zip(&self.weights).enumerate() {
            sums[b] += wi * y[(i, col)];
        }
        for (s, &iw) in sums.iter_mut().zip(&self.inv_block_w) {
            *s *= iw;
        }
        for (i, &b) in self.block_ids.iter().enumerate() {
            y[(i, col)] -= sums[b];
        }
    }

    fn project_in_place(
        &self,
        y: &mut faer::Mat<f64>,
        coeff_scratch: &mut faer::Mat<f64>,
        block_sums: &mut [f64],
    ) {
        let r = self.q_mat.ncols();
        for _ in 0..2 {
            self.apply_blocks_col(y, 0, block_sums);
            faer_matmul::matmul(
                coeff_scratch.as_mut().subrows_mut(0, r),
                Accum::Replace,
                self.qw_mat.transpose(),
                y.as_ref(),
                1.0,
                faer::Par::Seq,
            );
            faer_matmul::matmul(
                y.as_mut(),
                Accum::Add,
                &self.q_mat,
                coeff_scratch.as_ref().subrows(0, r),
                -1.0,
                faer::Par::Seq,
            );
        }
    }

    fn project_mat_into(
        &self,
        y: faer::MatRef<'_, f64>,
        out: &mut faer::Mat<f64>,
        coeff_scratch: &mut faer::Mat<f64>,
        block_sums: &mut [f64],
    ) {
        out.copy_from(y);
        for _ in 0..2 {
            for j in 0..out.ncols() {
                self.apply_blocks_col(out, j, block_sums);
            }
            faer_matmul::matmul(
                coeff_scratch.as_mut(),
                Accum::Replace,
                self.qw_mat.transpose(),
                out.as_ref(),
                1.0,
                faer::Par::Seq,
            );
            faer_matmul::matmul(
                out.as_mut(),
                Accum::Add,
                &self.q_mat,
                coeff_scratch.as_ref(),
                -1.0,
                faer::Par::Seq,
            );
        }
    }
}

fn bench_projector_vs_dense_expanded_faer_qr(rep: Wave4Reporter) -> Result<(), String> {
    rep.section(
        "Wave 4b (#36): WeightedOrthogonalProjector vs Dense Expanded [E, X] faer QR (Seq, 1T)",
    );

    for &(m, num_blocks, k, samples) in &[
        (2000_usize, 100_usize, 10_usize, 4_usize),
        (5000, 200, 12, 4),
    ] {
        let block_ids: Vec<usize> = (0..m).map(|i| (i * 13 + 7) % num_blocks).collect();
        let weights: Vec<f64> = (0..m)
            .map(|i| 0.5 + 0.05 * ((i * 11 + 3) % 29) as f64)
            .collect();
        let sw: Vec<f64> = weights.iter().map(|&w| w.sqrt()).collect();
        let inv_sw: Vec<f64> = sw.iter().map(|&s| 1.0 / s).collect();

        let x = gen_dense(m, k, 5100 + m as u64);
        let y = gen_col(m, 5200 + m as u64);

        // Pre-materialize W^{1/2}[E, X] and W^{1/2} y out-of-timer so the dense QR baseline
        // measures pure (m x (B + k)) factorization + least-squares residual recovery.
        let p_exp = num_blocks + k;
        let sw_ex = faer::Mat::from_fn(m, p_exp, |i, j| {
            if j < num_blocks {
                if block_ids[i] == j { sw[i] } else { 0.0 }
            } else {
                sw[i] * x[(i, j - num_blocks)]
            }
        });
        let sw_y = faer::Mat::from_fn(m, 1, |i, _| sw[i] * y[i]);

        let proj_check = WeightedOrthogonalProjector::build(
            m,
            IndicatorSubspace::Partition {
                block_ids: &block_ids,
                num_blocks,
            },
            Some(&weights),
            x.as_ref(),
            None,
        )
        .map_err(|e| e.to_string())?;
        let y_ls = proj_check
            .project(y.as_slice())
            .map_err(|e| e.to_string())?;

        let qr_f = sw_ex.qr();
        let fit_f = &sw_ex * qr_f.solve_lstsq(&sw_y);
        let y_ref: Vec<f64> = (0..m)
            .map(|i| (sw_y[(i, 0)] - fit_f[(i, 0)]) * inv_sw[i])
            .collect();
        let err = rel_vec_diff(y_ls.as_slice(), &y_ref);
        if !err.is_finite() || err > DENSE_TOL {
            return Err(format!(
                "Projector vs dense expanded faer QR m={m} B={num_blocks} k={k} err={err:e}"
            ));
        }

        let mut fit_work = faer::Mat::<f64>::zeros(m, 1);
        let mut res_work = vec![0.0_f64; m];
        let (t_ls, t_f) = pair(
            1,
            samples,
            1,
            || {
                let p = WeightedOrthogonalProjector::build(
                    m,
                    IndicatorSubspace::Partition {
                        block_ids: &block_ids,
                        num_blocks,
                    },
                    Some(&weights),
                    x.as_ref(),
                    None,
                )
                .map_err(|e| e.to_string())?;
                let yp = p.project(y.as_slice()).map_err(|e| e.to_string())?;
                black_box(yp);
                Ok(())
            },
            || {
                let q = sw_ex.qr();
                let beta = q.solve_lstsq(&sw_y);
                faer_matmul::matmul(
                    fit_work.as_mut(),
                    Accum::Replace,
                    sw_ex.as_ref(),
                    beta.as_ref(),
                    1.0,
                    faer::Par::Seq,
                );
                for i in 0..m {
                    res_work[i] = (sw_y[(i, 0)] - fit_work[(i, 0)]) * inv_sw[i];
                }
                black_box(&res_work);
                Ok(())
            },
        )?;
        rep.row(
            &format!("WOrthProj build+project m={m} B={num_blocks} k={k} vs [E,X] QR"),
            &t_ls,
            &t_f,
            None,
            Baseline::Faer,
        );
    }
    Ok(())
}

fn bench_projector_vs_faer_partitioned_qr(rep: Wave4Reporter) -> Result<(), String> {
    const K_RHS: usize = 16;
    const REPEAT_PROJS: usize = 16;

    rep.section(
        "Wave 4b (#36): WeightedOrthogonalProjector vs Direct faer Partitioned QR Projector (1T)",
    );

    for &(m, num_blocks, k, samples) in &[
        (2000_usize, 100_usize, 10_usize, 6_usize),
        (5000, 200, 12, 6),
    ] {
        let block_ids: Vec<usize> = (0..m).map(|i| (i * 13 + 7) % num_blocks).collect();
        let weights: Vec<f64> = (0..m)
            .map(|i| 0.5 + 0.05 * ((i * 11 + 3) % 29) as f64)
            .collect();
        let x = gen_dense(m, k, 5300 + m as u64);
        let x_f = ls_to_faer(x.as_ref());
        let y_vec = gen_col(m, 5400 + m as u64);
        let y_mat = gen_dense(m, K_RHS, 5500 + m as u64);
        let y_mat_f = ls_to_faer(y_mat.as_ref());

        // 1. Precomputation `build`
        let proj = WeightedOrthogonalProjector::build(
            m,
            IndicatorSubspace::Partition {
                block_ids: &block_ids,
                num_blocks,
            },
            Some(&weights),
            x.as_ref(),
            None,
        )
        .map_err(|e| e.to_string())?;
        let fp = FaerPartitionedProjector::build(&block_ids, num_blocks, &weights, x_f.as_ref());

        let build_flops = (4 * m * k * k + 6 * m * k) as f64;
        let (t_ls_b, t_f_b) = pair(
            1,
            samples,
            1,
            || {
                let p = WeightedOrthogonalProjector::build(
                    m,
                    IndicatorSubspace::Partition {
                        block_ids: &block_ids,
                        num_blocks,
                    },
                    Some(&weights),
                    x.as_ref(),
                    None,
                )
                .map_err(|e| e.to_string())?;
                black_box(&p);
                Ok(())
            },
            || {
                let p =
                    FaerPartitionedProjector::build(&block_ids, num_blocks, &weights, x_f.as_ref());
                black_box(&p);
                Ok(())
            },
        )?;
        rep.row(
            &format!("WOrthProj build m={m} B={num_blocks} k={k}"),
            &t_ls_b,
            &t_f_b,
            Some(build_flops),
            Baseline::Faer,
        );

        // 2. 16x repeated single-RHS `project_in_place`
        let mut ws_vec =
            Workspace::with_capacity_bytes(proj.workspace_bytes()).map_err(|e| e.to_string())?;
        let mut y_ip = y_vec.as_slice().to_vec();
        let mut y_f = col_to_faer_mat(y_vec.as_slice());
        let mut c1_f = faer::Mat::<f64>::zeros(k, 1);
        let mut bsums = vec![0.0_f64; num_blocks];

        proj.project_in_place(&mut y_ip, &mut ws_vec)
            .map_err(|e| e.to_string())?;
        fp.project_in_place(&mut y_f, &mut c1_f, &mut bsums);
        let y_f_vec: Vec<f64> = (0..m).map(|i| y_f[(i, 0)]).collect();
        let vec_err = rel_vec_diff(&y_ip, &y_f_vec);
        if !vec_err.is_finite() || vec_err > DENSE_TOL {
            return Err(format!(
                "WOrthProj project_in_place parity m={m} B={num_blocks} k={k}: {vec_err:e}"
            ));
        }

        let proj_16_flops = (REPEAT_PROJS * (8 * m * k + 3 * m)) as f64;
        let (t_ls_p16, t_f_p16) = pair(
            1,
            samples,
            1,
            || {
                for _ in 0..REPEAT_PROJS {
                    y_ip.copy_from_slice(y_vec.as_slice());
                    proj.project_in_place(&mut y_ip, &mut ws_vec)
                        .map_err(|e| e.to_string())?;
                    black_box(&y_ip);
                }
                Ok(())
            },
            || {
                for _ in 0..REPEAT_PROJS {
                    for i in 0..m {
                        y_f[(i, 0)] = y_vec[i];
                    }
                    fp.project_in_place(&mut y_f, &mut c1_f, &mut bsums);
                    black_box(&y_f);
                }
                Ok(())
            },
        )?;
        rep.row(
            &format!("WOrthProj 16x project_in_place m={m} B={num_blocks} k={k}"),
            &t_ls_p16,
            &t_f_p16,
            Some(proj_16_flops),
            Baseline::Faer,
        );

        // 3. BLAS-3 multi-RHS `project_mat_into` (`ncols = 16`)
        let mut ws_mat = Workspace::with_capacity_bytes(
            proj.project_mat_workspace_bytes(K_RHS)
                .map_err(|e| e.to_string())?,
        )
        .map_err(|e| e.to_string())?;
        let mut out_ls = Mat::<f64>::zeros(m, K_RHS);
        let mut out_f = faer::Mat::<f64>::zeros(m, K_RHS);
        let mut ck_f = faer::Mat::<f64>::zeros(k, K_RHS);

        proj.project_mat_into(y_mat.as_ref(), out_ls.as_mut(), &mut ws_mat)
            .map_err(|e| e.to_string())?;
        fp.project_mat_into(y_mat_f.as_ref(), &mut out_f, &mut ck_f, &mut bsums);
        let mat_err = rel_frob_diff_ls_vs_faer(out_ls.as_ref(), out_f.as_ref());
        if !mat_err.is_finite() || mat_err > DENSE_TOL {
            return Err(format!(
                "WOrthProj project_mat_into parity m={m} B={num_blocks} k={k}: {mat_err:e}"
            ));
        }

        let proj_mat_flops = (K_RHS * (8 * m * k + 3 * m)) as f64;
        let (t_ls_pm, t_f_pm) = pair(
            1,
            samples,
            2,
            || {
                proj.project_mat_into(y_mat.as_ref(), out_ls.as_mut(), &mut ws_mat)
                    .map_err(|e| e.to_string())?;
                black_box(&out_ls);
                Ok(())
            },
            || {
                fp.project_mat_into(y_mat_f.as_ref(), &mut out_f, &mut ck_f, &mut bsums);
                black_box(&out_f);
                Ok(())
            },
        )?;
        rep.row(
            &format!("WOrthProj project_mat_into m={m} B={num_blocks} k={k} rhs={K_RHS}"),
            &t_ls_pm,
            &t_f_pm,
            Some(proj_mat_flops),
            Baseline::Faer,
        );
    }
    Ok(())
}

fn bench_projector_wave4_micro(rep: Wave4Reporter) -> Result<(), String> {
    const K_RHS: usize = 16;

    rep.section(
        "Wave 4 (#46): WOrthProj::build_into + Frame Apply (m in {512,2000}, k in {1,4,8}, CM/RM)",
    );

    for &(m, num_blocks, k, inner) in &[
        (512_usize, 32_usize, 1_usize, 32_usize),
        (512, 32, 4, 16),
        (2000, 100, 8, 4),
    ] {
        let block_ids: Vec<usize> = (0..m).map(|i| (i * 13 + 7) % num_blocks).collect();
        let weights: Vec<f64> = (0..m)
            .map(|i| 0.5 + 0.05 * ((i * 11 + 3) % 29) as f64)
            .collect();
        let x_cm = gen_dense(m, k, 5600 + (m + k) as u64);
        let x_rm = x_cm.to_row_major();
        let x_f = ls_to_faer(x_cm.as_ref());
        let y_vec = gen_col(m, 5700 + (m + k) as u64);
        let y_mat = gen_dense(m, K_RHS, 5800 + (m + k) as u64);
        let y_mat_f = ls_to_faer(y_mat.as_ref());

        let total_bytes = WeightedOrthogonalProjector::build_workspace_bytes(m, num_blocks, k)
            .map_err(|e| e.to_string())?
            + WeightedOrthogonalProjector::mat_project_workspace_bytes(m, k, K_RHS)
                .map_err(|e| e.to_string())?
            + WeightedOrthogonalProjector::project_workspace_bytes(k).map_err(|e| e.to_string())?;
        let mut ws = Workspace::with_capacity_bytes(total_bytes).map_err(|e| e.to_string())?;
        let mut y_ip = y_vec.as_slice().to_vec();
        let mut out_ls = Mat::<f64>::zeros(m, K_RHS);

        let mut y_f = col_to_faer_mat(y_vec.as_slice());
        let mut c1_f = faer::Mat::<f64>::zeros(k, 1);
        let mut out_f = faer::Mat::<f64>::zeros(m, K_RHS);
        let mut ck_f = faer::Mat::<f64>::zeros(k, K_RHS);
        let mut bsums = vec![0.0_f64; num_blocks];

        let fp_ref =
            FaerPartitionedProjector::build(&block_ids, num_blocks, &weights, x_f.as_ref());
        fp_ref.project_in_place(&mut y_f, &mut c1_f, &mut bsums);
        let y_f_vec: Vec<f64> = (0..m).map(|i| y_f[(i, 0)]).collect();
        fp_ref.project_mat_into(y_mat_f.as_ref(), &mut out_f, &mut ck_f, &mut bsums);

        let ind = IndicatorSubspace::Partition {
            block_ids: &block_ids,
            num_blocks,
        };
        for &(layout_tag, x_ref) in &[("CM", x_cm.as_ref()), ("RM", x_rm.as_ref())] {
            // Out-of-timer parity verification for build_into + single-RHS & multi-RHS frame apply.
            {
                let (view, mut rem) = WeightedOrthogonalProjector::build_into(
                    m,
                    ind,
                    Some(&weights),
                    x_ref,
                    None,
                    ws.scope(),
                )
                .map_err(|e| e.to_string())?;
                y_ip.copy_from_slice(y_vec.as_slice());
                view.project_in_place_with_frame(&mut y_ip, rem.reborrow())
                    .map_err(|e| e.to_string())?;
                view.project_mat_into_with_frame(y_mat.as_ref(), out_ls.as_mut(), rem.reborrow())
                    .map_err(|e| e.to_string())?;
            }
            let e1 = rel_vec_diff(&y_ip, &y_f_vec);
            let em = rel_frob_diff_ls_vs_faer(out_ls.as_ref(), out_f.as_ref());
            if !e1.is_finite() || e1 > DENSE_TOL || !em.is_finite() || em > DENSE_TOL {
                return Err(format!(
                    "WOrthProj build_into {layout_tag} m={m} k={k} parity e1={e1:e} em={em:e}"
                ));
            }

            let (t_ls1, t_f1) = pair(
                1,
                6,
                inner,
                || {
                    let (view, mut rem) = WeightedOrthogonalProjector::build_into(
                        m,
                        ind,
                        Some(&weights),
                        x_ref,
                        None,
                        ws.scope(),
                    )
                    .map_err(|e| e.to_string())?;
                    y_ip.copy_from_slice(y_vec.as_slice());
                    view.project_in_place_with_frame(&mut y_ip, rem.reborrow())
                        .map_err(|e| e.to_string())?;
                    black_box(&y_ip);
                    Ok(())
                },
                || {
                    let fp = FaerPartitionedProjector::build(
                        &block_ids,
                        num_blocks,
                        &weights,
                        x_f.as_ref(),
                    );
                    for i in 0..m {
                        y_f[(i, 0)] = y_vec[i];
                    }
                    fp.project_in_place(&mut y_f, &mut c1_f, &mut bsums);
                    black_box(&y_f);
                    Ok(())
                },
            )?;
            rep.row(
                &format!("WOrthProj build_into+1rhs {layout_tag} m={m} k={k}"),
                &t_ls1,
                &t_f1,
                None,
                Baseline::Faer,
            );

            let (t_lsm, t_fm) = pair(
                1,
                6,
                inner.max(2) / 2,
                || {
                    let (view, mut rem) = WeightedOrthogonalProjector::build_into(
                        m,
                        ind,
                        Some(&weights),
                        x_ref,
                        None,
                        ws.scope(),
                    )
                    .map_err(|e| e.to_string())?;
                    view.project_mat_into_with_frame(
                        y_mat.as_ref(),
                        out_ls.as_mut(),
                        rem.reborrow(),
                    )
                    .map_err(|e| e.to_string())?;
                    black_box(&out_ls);
                    Ok(())
                },
                || {
                    let fp = FaerPartitionedProjector::build(
                        &block_ids,
                        num_blocks,
                        &weights,
                        x_f.as_ref(),
                    );
                    fp.project_mat_into(y_mat_f.as_ref(), &mut out_f, &mut ck_f, &mut bsums);
                    black_box(&out_f);
                    Ok(())
                },
            )?;
            rep.row(
                &format!("WOrthProj build_into+{K_RHS}rhs {layout_tag} m={m} k={k}"),
                &t_lsm,
                &t_fm,
                None,
                Baseline::Faer,
            );
        }
    }
    Ok(())
}

fn scalar_dd_add(hi: &mut [f64], lo: &mut [f64], x: &[f64]) {
    for ((h, l), &xi) in hi.iter_mut().zip(lo.iter_mut()).zip(x) {
        let (s, e) = two_sum(*h, xi);
        (*h, *l) = two_sum(s, *l + e);
    }
}

fn scalar_dd_add_sq(hi: &mut [f64], lo: &mut [f64], qhi: &mut [f64], qlo: &mut [f64], x: &[f64]) {
    for ((((h, l), qh), ql), &xi) in hi
        .iter_mut()
        .zip(lo.iter_mut())
        .zip(qhi.iter_mut())
        .zip(qlo.iter_mut())
        .zip(x)
    {
        let (s, e) = two_sum(*h, xi);
        (*h, *l) = two_sum(s, *l + e);
        let p_hi = xi * xi;
        let p_lo = xi.mul_add(xi, -p_hi);
        let (qs, qe) = two_sum(*qh, p_hi);
        (*qh, *ql) = two_sum(qs, (qe + p_lo) + *ql);
    }
}

fn slices_bitwise_eq(a: &[f64], b: &[f64]) -> bool {
    a.iter().zip(b).all(|(u, v)| u.to_bits() == v.to_bits())
}

fn bench_stb_one<const B: usize>(rep: Wave4Reporter) -> Result<(), String> {
    let (nrows, stride, c0) = (2048_usize, 64_usize, 8_usize);
    let pad = 0xdead_beef_cafe_babe_u64;
    let src: Vec<f64> = (0..nrows * stride)
        .map(|i| (i as f64) * 0.25 - 1024.0)
        .collect();
    let mut tile_ls = vec![0.0_f64; nrows * B];
    let mut tile_ref = vec![0.0_f64; nrows * B];
    let mut dst_ls = vec![0.0_f64; nrows * stride];
    let mut dst_ref = vec![0.0_f64; nrows * stride];

    blas::pack_row_major_to_stb_tile::<B>(&src, nrows, stride, c0, B, pad, &mut tile_ls)
        .map_err(|e| e.to_string())?;
    blas::unpack_stb_tile_to_row_major::<B>(&tile_ls, nrows, &mut dst_ls, stride, c0, B)
        .map_err(|e| e.to_string())?;
    for r in 0..nrows {
        let (s_off, t_off) = (r * stride + c0, r * B);
        tile_ref[t_off..t_off + B].copy_from_slice(&src[s_off..s_off + B]);
        dst_ref[s_off..s_off + B].copy_from_slice(&tile_ref[t_off..t_off + B]);
    }
    if !slices_bitwise_eq(&tile_ls, &tile_ref) || !slices_bitwise_eq(&dst_ls, &dst_ref) {
        return Err(format!("STb<{B}> pack/unpack bit-exact mismatch"));
    }

    let (t_ls, t_ref) = pair(
        1,
        6,
        64,
        || {
            blas::pack_row_major_to_stb_tile::<B>(&src, nrows, stride, c0, B, pad, &mut tile_ls)
                .map_err(|e| e.to_string())?;
            blas::unpack_stb_tile_to_row_major::<B>(&tile_ls, nrows, &mut dst_ls, stride, c0, B)
                .map_err(|e| e.to_string())?;
            black_box(&dst_ls);
            Ok(())
        },
        || {
            for r in 0..nrows {
                let (s_off, t_off) = (r * stride + c0, r * B);
                tile_ref[t_off..t_off + B].copy_from_slice(&src[s_off..s_off + B]);
            }
            for r in 0..nrows {
                let (s_off, t_off) = (r * stride + c0, r * B);
                dst_ref[s_off..s_off + B].copy_from_slice(&tile_ref[t_off..t_off + B]);
            }
            black_box(&dst_ref);
            Ok(())
        },
    )?;
    rep.row_with_ref(
        &format!("STb<{B}> pack+unpack nrows={nrows} stride={stride}"),
        &t_ls,
        &t_ref,
        None,
        "scalar-ref",
        "1",
    );
    Ok(())
}

fn bench_stb_pack_unpack(rep: Wave4Reporter) -> Result<(), String> {
    rep.section("Wave 4 (#46): Bit-Preserving RowMajor <-> STb Pack/Unpack (B in {4, 8, 16})");
    bench_stb_one::<4>(rep)?;
    bench_stb_one::<8>(rep)?;
    bench_stb_one::<16>(rep)
}

fn bench_eft_lanes_and_two_prod(rep: Wave4Reporter) -> Result<(), String> {
    rep.section("Wave 4 (#44/#46): SIMD DD EFT Lanes & Portable Non-FMA two_prod/two_sqr");

    let n = 4096_usize;
    let x = gen_col(n, 5901);
    let y = gen_col(n, 5902);
    let (xs, ys) = (x.as_slice(), y.as_slice());

    let (mut hi_ls, mut lo_ls) = (vec![0.0_f64; n], vec![0.0_f64; n]);
    let (mut hi_ref, mut lo_ref) = (vec![0.0_f64; n], vec![0.0_f64; n]);
    blas::dd_add_lanes_in_place(&mut hi_ls, &mut lo_ls, xs).map_err(|e| e.to_string())?;
    scalar_dd_add(&mut hi_ref, &mut lo_ref, xs);
    if !slices_bitwise_eq(&hi_ls, &hi_ref) || !slices_bitwise_eq(&lo_ls, &lo_ref) {
        return Err("dd_add_lanes_in_place 0-ULP mismatch".to_owned());
    }
    let (t_ls, t_ref) = pair(
        1,
        6,
        64,
        || {
            hi_ls.fill(0.0);
            lo_ls.fill(0.0);
            blas::dd_add_lanes_in_place(&mut hi_ls, &mut lo_ls, xs).map_err(|e| e.to_string())?;
            black_box((&hi_ls, &lo_ls));
            Ok(())
        },
        || {
            hi_ref.fill(0.0);
            lo_ref.fill(0.0);
            scalar_dd_add(&mut hi_ref, &mut lo_ref, xs);
            black_box((&hi_ref, &lo_ref));
            Ok(())
        },
    )?;
    rep.row_with_ref(
        &format!("dd_add_lanes_in_place n={n}"),
        &t_ls,
        &t_ref,
        None,
        "scalar-ref",
        "1",
    );

    let (mut qhi_ls, mut qlo_ls) = (vec![0.0_f64; n], vec![0.0_f64; n]);
    let (mut qhi_ref, mut qlo_ref) = (vec![0.0_f64; n], vec![0.0_f64; n]);
    hi_ls.fill(0.0);
    lo_ls.fill(0.0);
    hi_ref.fill(0.0);
    lo_ref.fill(0.0);
    blas::dd_add_sq_lanes_in_place(&mut hi_ls, &mut lo_ls, &mut qhi_ls, &mut qlo_ls, xs)
        .map_err(|e| e.to_string())?;
    scalar_dd_add_sq(&mut hi_ref, &mut lo_ref, &mut qhi_ref, &mut qlo_ref, xs);
    if !slices_bitwise_eq(&qhi_ls, &qhi_ref) || !slices_bitwise_eq(&qlo_ls, &qlo_ref) {
        return Err("dd_add_sq_lanes_in_place 0-ULP mismatch".to_owned());
    }
    let (t_ls, t_ref) = pair(
        1,
        6,
        64,
        || {
            hi_ls.fill(0.0);
            lo_ls.fill(0.0);
            qhi_ls.fill(0.0);
            qlo_ls.fill(0.0);
            blas::dd_add_sq_lanes_in_place(&mut hi_ls, &mut lo_ls, &mut qhi_ls, &mut qlo_ls, xs)
                .map_err(|e| e.to_string())?;
            black_box((&hi_ls, &qhi_ls));
            Ok(())
        },
        || {
            hi_ref.fill(0.0);
            lo_ref.fill(0.0);
            qhi_ref.fill(0.0);
            qlo_ref.fill(0.0);
            scalar_dd_add_sq(&mut hi_ref, &mut lo_ref, &mut qhi_ref, &mut qlo_ref, xs);
            black_box((&hi_ref, &qhi_ref));
            Ok(())
        },
    )?;
    rep.row_with_ref(
        &format!("dd_add_sq_lanes_in_place n={n}"),
        &t_ls,
        &t_ref,
        None,
        "scalar-ref",
        "1",
    );

    let m_tp = 2048_usize;
    let (xtp, ytp) = (&xs[..m_tp], &ys[..m_tp]);
    for (&a, &b) in xtp.iter().zip(ytp) {
        let ((p0, e0), (p1, e1)) = (two_prod(a, b), two_prod_fma(a, b));
        let ((s0, se0), (s1, se1)) = (two_sqr(a), two_prod_fma(a, a));
        if p0.to_bits() != p1.to_bits()
            || e0.to_bits() != e1.to_bits()
            || s0.to_bits() != s1.to_bits()
            || se0.to_bits() != se1.to_bits()
        {
            return Err("two_prod/two_sqr vs two_prod_fma 0-ULP mismatch".to_owned());
        }
    }
    let (t_ls, t_ref) = pair(
        1,
        6,
        64,
        || {
            let mut acc = 0.0_f64;
            for (&a, &b) in xtp.iter().zip(ytp) {
                let (p, pe) = two_prod(a, b);
                let (s, se) = two_sqr(a);
                acc += (p + pe) + (s + se);
            }
            black_box(acc);
            Ok(())
        },
        || {
            let mut acc = 0.0_f64;
            for (&a, &b) in xtp.iter().zip(ytp) {
                let (p, pe) = two_prod_fma(a, b);
                let (s, se) = two_prod_fma(a, a);
                acc += (p + pe) + (s + se);
            }
            black_box(acc);
            Ok(())
        },
    )?;
    rep.row_with_ref(
        &format!("two_prod+two_sqr non-FMA vs unhoisted FMA n={m_tp}"),
        &t_ls,
        &t_ref,
        None,
        "scalar-ref",
        "1",
    );
    Ok(())
}
