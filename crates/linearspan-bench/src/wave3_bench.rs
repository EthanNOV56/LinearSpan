//! Wave 3 paired benchmarks (`--bench-wave3` / `--bench-wave3-tsv`) with out-of-timer numerical
//! validation and canonical 17-column TSV telemetry (`# key=value` provenance header emitted by
//! `main.rs`).
//!
//! Wave 3a groups:
//! - Blocked triangular-output `gemmt_lower_into[_with_frame]` and `gemmt_upper_into[_with_frame]`
//!   vs `faer 0.23.2` triangular and full `matmul` (`N = 128, 256, 512`), verifying ~50% FLOP
//!   savings and strict unread-triangle `NaN` isolation.
//! - Column-contiguous AVX2+FMA symmetric-lower EFT `compensated_symv_lower_into` (`N = 128, 512`)
//!   vs `faer 0.23.2` symmetric matvec with poisoned strict-upper `NaN` isolation.
//!
//! Wave 3b groups:
//! - `#25`: 4T/8T parallel look-ahead Cholesky & LU (`N = 512, 1024, 2048`) vs `faer 0.23.2`.
//! - `#26`: 3D Poisson sparse Cholesky (`10^3 = 1,000`, `16^3 = 4,096`, `24^3 = 13,824`) vs `faer`.
//! - `#27`: 2-stage SBR values-only `SymEig::eigenvalues_only` (`N = 512, 1024, 2048`) and
//!   `ThinSvd::singular_values_only` (`N = 256, 512, 1024, 2048`) vs `faer` values-only and
//!   full-factor baselines (`1T` and `4T`).

#![allow(
    clippy::print_stdout,
    reason = "CLI benchmark harness emits human-readable timing tables and TSV rows to stdout"
)]

use std::hint::black_box;

use faer::linalg::matmul::triangular::{self as faer_tri, BlockStructure};
use faer::linalg::matmul::{self as faer_matmul};
use faer::linalg::solvers::Solve;
use faer::{Accum, Side};
use linearspan::{
    Cholesky, ExactAccumulator, Lu, Mat, MatRef, Par, SparseCholesky, SymEig, ThinSvd, Workspace,
    blas, two_prod,
};

use crate::bench::{Baseline, fmt_time};
use crate::data::{
    build_grid_laplacian_3d, col_to_faer_mat, gen_col, gen_dense, gen_invertible, gen_spd,
    gen_symmetric, ls_to_faer, rel_vec_diff,
};
use crate::grid_reference;
use crate::timing::{Timing, pair};
use crate::timing_checks;

const DENSE_TOL: f64 = 1e-12;

const WAVE3_TSV_HEADER: &str = concat!(
    "suite\tregime\tthreads_requested\tworkload\tcomparable\tls_median_ns\tls_min_ns\t",
    "baseline_median_ns\tbaseline_min_ns\tbaseline\trole\tbaseline_version\tvalidation\t",
    "warmup_samples\tinner_iters\tls_elapsed_ns\tbaseline_elapsed_ns"
);

#[derive(Clone, Copy)]
pub(crate) struct Wave3Reporter {
    pub(crate) tsv: bool,
    pub(crate) regime: u8,
    pub(crate) threads: usize,
}

impl Wave3Reporter {
    pub(crate) fn section(self, title: &str) {
        if self.tsv {
            return;
        }
        println!("\n=== {title} ===");
        println!(
            "{:<48} | {:<35} | {:<35} | {:>7} | Baseline",
            "Workload", "linearspan med (min) GF/s", "baseline med (min) GF/s", "ref/ls"
        );
        println!("{}", "-".repeat(148));
    }

    pub(crate) fn row(
        self,
        label: &str,
        ls: &Timing,
        other: &Timing,
        flops: Option<f64>,
        baseline: Baseline,
    ) {
        let (base_id, base_ver) = match baseline {
            Baseline::Faer => ("faer", "0.23.2"),
            Baseline::PentaLdl => ("penta-ldl-proxy", "1"),
            Baseline::GridPcg => ("jacobi-pcg-proxy", "1"),
            Baseline::Amd => ("amd+strict", "0.2.2"),
        };
        if self.tsv {
            println!(
                "wave3\t{}\t{}\t{label}\ttrue\t{}\t{}\t{}\t{}\t{base_id}\trequired\t{base_ver}\tpass\t{}\t{}\t{}\t{}",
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
            "{:<48} | {:>10} ({:>10}) {:>11} | {:>10} ({:>10}) {:>11} | {:>6.2}x | {base_id} {base_ver}",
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

fn warm_up() -> Result<(), String> {
    let a = gen_dense(128, 128, 31);
    let b = gen_dense(128, 128, 32);
    let a_f = ls_to_faer(a.as_ref());
    let b_f = ls_to_faer(b.as_ref());
    let mut c = Mat::<f64>::zeros(128, 128);
    let mut c_f = faer::Mat::<f64>::zeros(128, 128);
    let mut ws = Workspace::new();
    for _ in 0..8 {
        blas::gemmt_lower_into(
            0.0,
            c.as_mut(),
            1.0,
            a.as_ref(),
            b.as_ref(),
            Par::Seq,
            &mut ws,
        )
        .map_err(|e| format!("warmup gemmt: {e}"))?;
        black_box(&c);
        faer_tri::matmul(
            &mut c_f,
            BlockStructure::TriangularLower,
            Accum::Replace,
            &a_f,
            BlockStructure::Rectangular,
            &b_f,
            BlockStructure::Rectangular,
            1.0,
            faer::Par::Seq,
        );
        black_box(&c_f);
    }
    Ok(())
}

fn check_triangle_vs_faer(
    label: &str,
    ls: MatRef<'_, f64>,
    rf: faer::MatRef<'_, f64>,
    lower: bool,
    sentinel_bits: u64,
) -> Result<(), String> {
    let n = ls.nrows();
    let mut err2 = 0.0_f64;
    let mut norm2 = 0.0_f64;
    for j in 0..n {
        for i in 0..n {
            let active = if lower { i >= j } else { i <= j };
            if active {
                let d = ls[(i, j)] - rf[(i, j)];
                err2 += d * d;
                norm2 += rf[(i, j)] * rf[(i, j)];
            } else if ls[(i, j)].to_bits() != sentinel_bits {
                return Err(format!(
                    "{label} clobbered unread strict opposite triangle at ({i}, {j})"
                ));
            }
        }
    }
    let rel = if norm2 > 0.0 {
        (err2 / norm2).sqrt()
    } else {
        err2.sqrt()
    };
    if rel.is_finite() && rel <= DENSE_TOL {
        Ok(())
    } else {
        Err(format!("{label} triangle diff vs faer: {rel:e}"))
    }
}

fn bench_gemmt(rep: Wave3Reporter) -> Result<(), String> {
    rep.section("Wave 3a: Blocked Triangular-Output GEMMT (Seq, 1T)");
    let sentinel = f64::from_bits(f64::NAN.to_bits() | 0x3a3a);

    for &(n, samples, inner) in &[(128_usize, 8_usize, 4_usize), (256, 6, 2), (512, 6, 1)] {
        let a = gen_dense(n, n, 3100 + n as u64);
        let b = gen_dense(n, n, 3200 + n as u64);
        let a_f = ls_to_faer(a.as_ref());
        let b_f = ls_to_faer(b.as_ref());

        let tri_flops = (n * (n + 1) * n) as f64;
        let bytes = blas::gemmt_workspace_bytes(n, n, Par::Seq).map_err(|e| e.to_string())?;
        let mut ws = Workspace::with_capacity_bytes(bytes).map_err(|e| e.to_string())?;
        let mut frame_ws = Workspace::with_capacity_bytes(bytes).map_err(|e| e.to_string())?;

        let mut c_lo = Mat::from_fn(n, n, |_, _| sentinel);
        let mut c_lo_f = faer::Mat::<f64>::zeros(n, n);
        let (t_ls, t_f) = pair(
            1,
            samples,
            inner,
            || {
                blas::gemmt_lower_into(
                    0.0,
                    c_lo.as_mut(),
                    1.0,
                    a.as_ref(),
                    b.as_ref(),
                    Par::Seq,
                    &mut ws,
                )
                .map_err(|e| e.to_string())?;
                black_box(&c_lo);
                Ok(())
            },
            || {
                faer_tri::matmul(
                    &mut c_lo_f,
                    BlockStructure::TriangularLower,
                    Accum::Replace,
                    &a_f,
                    BlockStructure::Rectangular,
                    &b_f,
                    BlockStructure::Rectangular,
                    1.0,
                    faer::Par::Seq,
                );
                black_box(&c_lo_f);
                Ok(())
            },
        )?;
        check_triangle_vs_faer(
            "gemmt_lower_into",
            c_lo.as_ref(),
            c_lo_f.as_ref(),
            true,
            sentinel.to_bits(),
        )?;
        rep.row(
            &format!("gemmt_lower N={n} vs faer_tri"),
            &t_ls,
            &t_f,
            Some(tri_flops),
            Baseline::Faer,
        );

        let mut c_up = Mat::from_fn(n, n, |_, _| sentinel);
        let mut c_up_f = faer::Mat::<f64>::zeros(n, n);
        let (t_ls_u, t_f_u) = pair(
            1,
            samples,
            inner,
            || {
                blas::gemmt_upper_into(
                    0.0,
                    c_up.as_mut(),
                    1.0,
                    a.as_ref(),
                    b.as_ref(),
                    Par::Seq,
                    &mut ws,
                )
                .map_err(|e| e.to_string())?;
                black_box(&c_up);
                Ok(())
            },
            || {
                faer_tri::matmul(
                    &mut c_up_f,
                    BlockStructure::TriangularUpper,
                    Accum::Replace,
                    &a_f,
                    BlockStructure::Rectangular,
                    &b_f,
                    BlockStructure::Rectangular,
                    1.0,
                    faer::Par::Seq,
                );
                black_box(&c_up_f);
                Ok(())
            },
        )?;
        check_triangle_vs_faer(
            "gemmt_upper_into",
            c_up.as_ref(),
            c_up_f.as_ref(),
            false,
            sentinel.to_bits(),
        )?;
        rep.row(
            &format!("gemmt_upper N={n} vs faer_tri"),
            &t_ls_u,
            &t_f_u,
            Some(tri_flops),
            Baseline::Faer,
        );

        // Frame entry points vs full rectangular GEMM (~2x FLOP savings check) and transposed A^T * B.
        let mut c_lo_fr = Mat::from_fn(n, n, |_, _| sentinel);
        let mut c_full_f = faer::Mat::<f64>::zeros(n, n);
        let (t_ls_fr, t_f_full) = pair(
            1,
            samples,
            inner,
            || {
                blas::gemmt_lower_into_with_frame(
                    0.0,
                    c_lo_fr.as_mut(),
                    1.0,
                    a.as_ref(),
                    b.as_ref(),
                    Par::Seq,
                    frame_ws.scope(),
                )
                .map_err(|e| e.to_string())?;
                black_box(&c_lo_fr);
                Ok(())
            },
            || {
                faer_matmul::matmul(
                    &mut c_full_f,
                    Accum::Replace,
                    &a_f,
                    &b_f,
                    1.0,
                    faer::Par::Seq,
                );
                black_box(&c_full_f);
                Ok(())
            },
        )?;
        check_triangle_vs_faer(
            "gemmt_lower_into_with_frame",
            c_lo_fr.as_ref(),
            c_full_f.as_ref(),
            true,
            sentinel.to_bits(),
        )?;
        rep.row(
            &format!("gemmt_lower_frame N={n} vs full gemm"),
            &t_ls_fr,
            &t_f_full,
            Some(tri_flops),
            Baseline::Faer,
        );

        let mut c_up_fr = Mat::from_fn(n, n, |_, _| sentinel);
        let mut c_up_atb = faer::Mat::<f64>::zeros(n, n);
        let (t_ls_ufr, t_f_ufr) = pair(
            1,
            samples,
            inner,
            || {
                blas::gemmt_upper_into_with_frame(
                    0.0,
                    c_up_fr.as_mut(),
                    1.0,
                    a.as_ref().transpose(),
                    b.as_ref(),
                    Par::Seq,
                    frame_ws.scope(),
                )
                .map_err(|e| e.to_string())?;
                black_box(&c_up_fr);
                Ok(())
            },
            || {
                faer_tri::matmul(
                    &mut c_up_atb,
                    BlockStructure::TriangularUpper,
                    Accum::Replace,
                    a_f.transpose(),
                    BlockStructure::Rectangular,
                    &b_f,
                    BlockStructure::Rectangular,
                    1.0,
                    faer::Par::Seq,
                );
                black_box(&c_up_atb);
                Ok(())
            },
        )?;
        check_triangle_vs_faer(
            "gemmt_upper_into_with_frame(A^T B)",
            c_up_fr.as_ref(),
            c_up_atb.as_ref(),
            false,
            sentinel.to_bits(),
        )?;
        rep.row(
            &format!("gemmt_upper_frame(A^T B) N={n} vs faer_tri"),
            &t_ls_ufr,
            &t_f_ufr,
            Some(tri_flops),
            Baseline::Faer,
        );
    }
    Ok(())
}

fn bench_compensated_symv_lower(rep: Wave3Reporter) -> Result<(), String> {
    rep.section("Wave 3a: Column-Contiguous AVX2+FMA Symmetric-Lower EFT (Seq, 1T)");
    let sentinel = f64::from_bits(f64::NAN.to_bits() | 0x5c5c);

    for &(n, samples, inner) in &[(128_usize, 8_usize, 16_usize), (512, 8, 2)] {
        let sym_full = gen_symmetric(n, 3500 + n as u64);
        let mut sym_lower = sym_full.clone();
        for j in 0..n {
            for i in 0..j {
                sym_lower[(i, j)] = sentinel;
            }
        }
        let x = gen_col(n, 3600 + n as u64);
        let sym_f = ls_to_faer(sym_full.as_ref());
        let x_f = col_to_faer_mat(x.as_slice());

        let mut y_ls = vec![0.0_f64; n];
        let mut y_f = faer::Mat::<f64>::zeros(n, 1);
        let (t_ls, t_f) = pair(
            1,
            samples,
            inner,
            || {
                blas::compensated_symv_lower_into(
                    0.0,
                    &mut y_ls,
                    1.0,
                    sym_lower.as_ref(),
                    x.as_slice(),
                )
                .map_err(|e| e.to_string())?;
                black_box(&y_ls);
                Ok(())
            },
            || {
                faer_matmul::matmul(&mut y_f, Accum::Replace, &sym_f, &x_f, 1.0, faer::Par::Seq);
                black_box(&y_f);
                Ok(())
            },
        )?;

        let ref_vec: Vec<f64> = (0..n).map(|i| y_f[(i, 0)]).collect();
        let err = rel_vec_diff(&y_ls, &ref_vec);
        if !err.is_finite() || err > DENSE_TOL {
            return Err(format!("compensated_symv_lower N={n} err={err:e}"));
        }
        let mut exact_vec = Vec::with_capacity(n);
        for i in 0..n {
            let mut acc = ExactAccumulator::new();
            for j in 0..n {
                let (hi, lo) = two_prod(sym_full[(i, j)], x[j]);
                acc.add(hi);
                acc.add(lo);
            }
            exact_vec.push(acc.try_finalize().map_err(|e| e.to_string())?);
        }
        let exact_err = rel_vec_diff(&y_ls, &exact_vec);
        if !exact_err.is_finite() || exact_err > 1e-14 {
            return Err(format!(
                "compensated_symv_lower N={n} exact_err={exact_err:e}"
            ));
        }
        rep.row(
            &format!("compensated_symv_lower N={n} (EFT vs uncomp)"),
            &t_ls,
            &t_f,
            Some((2 * n * n) as f64),
            Baseline::Faer,
        );
    }
    Ok(())
}

fn bench_wave3_parallel_chol_lu(tsv: bool) -> Result<(), String> {
    for &(par_ls, par_f, threads) in &[
        (Par::Threads(4), faer::Par::rayon(4), 4_usize),
        (Par::Threads(8), faer::Par::rayon(8), 8_usize),
    ] {
        faer::set_global_parallelism(par_f);
        let rep = Wave3Reporter {
            tsv,
            regime: 7,
            threads: par_f.degree(),
        };
        rep.section(&format!(
            "Wave 3b (#25): Parallel Look-Ahead Cholesky & LU ({threads}T requested)"
        ));

        for &(n, samples) in &[(512_usize, 6_usize), (1024, 4), (2048, 4)] {
            let spd = gen_spd(n, 3700 + n as u64);
            let spd_f = ls_to_faer(spd.as_ref());
            let (t_ls, t_f) = pair(
                1,
                samples,
                1,
                || {
                    let f = Cholesky::factor_with_par(spd.as_ref(), par_ls)
                        .map_err(|e| e.to_string())?;
                    black_box(&f);
                    Ok(())
                },
                || {
                    let f = spd_f.llt(Side::Lower).map_err(|e| format!("{e:?}"))?;
                    black_box(&f);
                    Ok(())
                },
            )?;
            timing_checks::cholesky(spd.as_ref(), &spd_f, par_ls)?;
            rep.row(
                &format!("Cholesky N={n} ({threads}T)"),
                &t_ls,
                &t_f,
                Some((n * n * n) as f64 / 3.0),
                Baseline::Faer,
            );

            let inv = gen_invertible(n, 3800 + n as u64);
            let inv_f = ls_to_faer(inv.as_ref());
            let (t_ls_lu, t_f_lu) = pair(
                1,
                samples,
                1,
                || {
                    let f = Lu::factor_with_par(inv.as_ref(), par_ls).map_err(|e| e.to_string())?;
                    black_box(&f);
                    Ok(())
                },
                || {
                    let f = inv_f.partial_piv_lu();
                    black_box(&f);
                    Ok(())
                },
            )?;
            timing_checks::lu(inv.as_ref(), &inv_f, par_ls)?;
            rep.row(
                &format!("LU N={n} ({threads}T)"),
                &t_ls_lu,
                &t_f_lu,
                Some(2.0 * (n * n * n) as f64 / 3.0),
                Baseline::Faer,
            );
        }
    }
    Ok(())
}

fn bench_wave3_sparse_3d_poisson(tsv: bool) -> Result<(), String> {
    faer::set_global_parallelism(faer::Par::Seq);
    let rep = Wave3Reporter {
        tsv,
        regime: 7,
        threads: 1,
    };
    rep.section("Wave 3b (#26): 3D Poisson Sparse Cholesky (Seq, 1T)");

    for &(side, samples) in &[(10_usize, 6_usize), (16, 4), (24, 2)] {
        let n = side * side * side;
        let (csc, faer_csc) = build_grid_laplacian_3d(side, 0.01)?;
        let rhs = gen_col(n, 3900 + side as u64);
        let b = rhs.as_slice();
        let bf = col_to_faer_mat(b);

        let ls_sol = SparseCholesky::factor(&csc)
            .and_then(|f| f.solve(b))
            .map_err(|e| e.to_string())?;
        let faer_sol_mat = faer_csc
            .sp_cholesky(Side::Lower)
            .map_err(|e| format!("faer 3D sp_cholesky: {e:?}"))?
            .solve(&bf);
        let faer_sol: Vec<f64> = (0..n).map(|i| faer_sol_mat[(i, 0)]).collect();
        grid_reference::check_residual(csc.as_view(), b, &ls_sol, 1e-12)?;
        grid_reference::check_residual(csc.as_view(), b, &faer_sol, 1e-12)?;

        let (t_ls, t_f) = pair(
            1,
            samples,
            1,
            || {
                let x = SparseCholesky::factor(&csc)
                    .and_then(|f| f.solve(b))
                    .map_err(|e| e.to_string())?;
                black_box(&x);
                Ok(())
            },
            || {
                let f = faer_csc
                    .sp_cholesky(Side::Lower)
                    .map_err(|e| format!("{e:?}"))?;
                let x = f.solve(&bf);
                black_box(&x);
                Ok(())
            },
        )?;
        rep.row(
            &format!("3D Poisson {side}x{side}x{side} N={n} SparseChol+solve"),
            &t_ls,
            &t_f,
            None,
            Baseline::Faer,
        );
    }
    Ok(())
}

fn check_values_parity(label: &str, ls: &[f64], rf: &[f64]) -> Result<(), String> {
    let err = rel_vec_diff(ls, rf);
    if err.is_finite() && err <= DENSE_TOL {
        Ok(())
    } else {
        Err(format!("{label} values diff vs faer: {err:e}"))
    }
}

fn bench_wave3_sbr_values_only(tsv: bool) -> Result<(), String> {
    for &(par_ls, par_f, tag) in &[
        (Par::Seq, faer::Par::Seq, "1T"),
        (Par::Threads(4), faer::Par::rayon(4), "4T"),
    ] {
        faer::set_global_parallelism(par_f);
        let rep = Wave3Reporter {
            tsv,
            regime: 7,
            threads: par_f.degree(),
        };
        rep.section(&format!(
            "Wave 3b (#27): 2-Stage SBR Values-Only SymEig & ThinSvd ({tag})"
        ));

        // SymEig::eigenvalues_only (N = 512, 1024, 2048) vs faer values-only & full-factor.
        for &(n, samples) in &[(512_usize, 4_usize), (1024, 4), (2048, 2)] {
            let sym = gen_symmetric(n, 4100 + n as u64);
            let sym_f = ls_to_faer(sym.as_ref());

            let ev_ls = SymEig::eigenvalues_only_with_par(sym.as_ref(), par_ls)
                .map_err(|e| e.to_string())?;
            let ev_f = sym_f
                .self_adjoint_eigenvalues(Side::Lower)
                .map_err(|e| format!("faer self_adjoint_eigenvalues: {e:?}"))?;
            check_values_parity(&format!("SymEig::eigenvalues_only N={n}"), &ev_ls, &ev_f)?;

            let (t_ls, t_f_vo) = pair(
                1,
                samples,
                1,
                || {
                    let ev = SymEig::eigenvalues_only_with_par(sym.as_ref(), par_ls)
                        .map_err(|e| e.to_string())?;
                    black_box(&ev);
                    Ok(())
                },
                || {
                    let ev = sym_f
                        .self_adjoint_eigenvalues(Side::Lower)
                        .map_err(|e| format!("{e:?}"))?;
                    black_box(&ev);
                    Ok(())
                },
            )?;
            rep.row(
                &format!("SymEig vals-only N={n} vs faer vals ({tag})"),
                &t_ls,
                &t_f_vo,
                None,
                Baseline::Faer,
            );

            let (t_ls_vs_full, t_f_full) = pair(
                1,
                samples,
                1,
                || {
                    let ev = SymEig::eigenvalues_only_with_par(sym.as_ref(), par_ls)
                        .map_err(|e| e.to_string())?;
                    black_box(&ev);
                    Ok(())
                },
                || {
                    let eig = sym_f
                        .self_adjoint_eigen(Side::Lower)
                        .map_err(|e| format!("{e:?}"))?;
                    black_box(&eig);
                    Ok(())
                },
            )?;
            rep.row(
                &format!("SymEig vals-only N={n} vs faer full ({tag})"),
                &t_ls_vs_full,
                &t_f_full,
                None,
                Baseline::Faer,
            );
        }

        // ThinSvd::singular_values_only (N = 256, 512, 1024, 2048) vs faer values-only & full-factor.
        for &(n, samples) in &[(256_usize, 4_usize), (512, 4), (1024, 2), (2048, 2)] {
            let a = gen_dense(n, n, 4200 + n as u64);
            let a_f = ls_to_faer(a.as_ref());

            let sv_ls = ThinSvd::singular_values_only_with_par(a.as_ref(), par_ls)
                .map_err(|e| e.to_string())?;
            let sv_f = a_f
                .singular_values()
                .map_err(|e| format!("faer singular_values: {e:?}"))?;
            check_values_parity(
                &format!("ThinSvd::singular_values_only N={n}"),
                &sv_ls,
                &sv_f,
            )?;

            let (t_ls, t_f_vo) = pair(
                1,
                samples,
                1,
                || {
                    let sv = ThinSvd::singular_values_only_with_par(a.as_ref(), par_ls)
                        .map_err(|e| e.to_string())?;
                    black_box(&sv);
                    Ok(())
                },
                || {
                    let sv = a_f.singular_values().map_err(|e| format!("{e:?}"))?;
                    black_box(&sv);
                    Ok(())
                },
            )?;
            rep.row(
                &format!("ThinSvd vals-only N={n} vs faer vals ({tag})"),
                &t_ls,
                &t_f_vo,
                None,
                Baseline::Faer,
            );

            let (t_ls_vs_full, t_f_full) = pair(
                1,
                samples,
                1,
                || {
                    let sv = ThinSvd::singular_values_only_with_par(a.as_ref(), par_ls)
                        .map_err(|e| e.to_string())?;
                    black_box(&sv);
                    Ok(())
                },
                || {
                    let svd = a_f.thin_svd().map_err(|e| format!("{e:?}"))?;
                    black_box(&svd);
                    Ok(())
                },
            )?;
            rep.row(
                &format!("ThinSvd vals-only N={n} vs faer full ({tag})"),
                &t_ls_vs_full,
                &t_f_full,
                None,
                Baseline::Faer,
            );
        }
    }
    Ok(())
}

pub(crate) fn run(tsv: bool) -> Result<(), String> {
    warm_up()?;
    faer::set_global_parallelism(faer::Par::Seq);
    if tsv {
        println!("{WAVE3_TSV_HEADER}");
    } else {
        println!("Reference median divided by LinearSpan median. Ratios over 1 favor LinearSpan.");
    }
    let rep = Wave3Reporter {
        tsv,
        regime: 7,
        threads: 1,
    };
    bench_gemmt(rep)?;
    bench_compensated_symv_lower(rep)?;
    bench_wave3_parallel_chol_lu(tsv)?;
    bench_wave3_sparse_3d_poisson(tsv)?;
    bench_wave3_sbr_values_only(tsv)
}
