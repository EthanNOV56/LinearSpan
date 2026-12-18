//! 4-regime `--release` benchmark suite comparing `linearspan` against `faer 0.23`.
//!
//! Regimes:
//! 1. Small-batch (`8x8`, `16x16`, `32x32` Cholesky, `SmallQr`, GEMM/SYRK)
//! 2. Tall-skinny & row-major native (`50,000x20` Gram/weighted-Gram/QR, `252x1000` row-major SYRK)
//! 3. Medium-large dense (`N = 128, 256, 512, 1024`, both `Par::Seq` and `Par::Threads(4)`)
//! 4. Sparse & banded (`n = 100,000, b = 2` HP filter + Takahashi trace; `50x50` 2D grid Laplacian)

#![allow(
    clippy::print_stdout,
    reason = "CLI benchmark harness prints human-readable timing tables to stdout"
)]

use std::hint::black_box;
use std::time::Instant;

use faer::dyn_stack::{MemBuffer, MemStack};
use faer::linalg::cholesky::llt::factor as faer_llt;
use faer::linalg::matmul::triangular::{self as faer_tri, BlockStructure};
use faer::linalg::matmul::{self as faer_matmul};
use faer::linalg::qr::no_pivoting::factor as faer_qr_factor;
use faer::linalg::qr::no_pivoting::solve as faer_qr_solve;
use faer::linalg::solvers::{Solve, SolveLstsq};
use faer::{Accum, Side};
use linearspan::{
    BandedCholesky, Cholesky, Col, ColPivQr, Lu, Mat, Par, SmallQr, SparseCholesky, SymEig,
    ThinSvd, Workspace, amd_order_csc, banded_spd_trace_ainv_b_with_workspace, blas,
    solve_spd_cg_into,
};

use crate::data::{
    build_grid_laplacian_2d, build_hp_filter_bands, build_hp_filter_faer_sparse, col_to_faer_mat,
    gen_col, gen_dense, gen_dense_row_major, gen_invertible, gen_spd, gen_symmetric, ls_to_faer,
};

#[derive(Clone, Copy)]
pub(crate) struct Timing {
    pub(crate) median_ns: f64,
    pub(crate) min_ns: f64,
}

pub(crate) fn measure<F: FnMut() -> Result<(), String>>(
    warmup: usize,
    samples: usize,
    inner_iters: usize,
    mut f: F,
) -> Result<Timing, String> {
    for _ in 0..warmup {
        for _ in 0..inner_iters {
            f()?;
        }
    }
    let mut vals = Vec::with_capacity(samples);
    for _ in 0..samples {
        let t0 = Instant::now();
        for _ in 0..inner_iters {
            f()?;
        }
        let dt = t0.elapsed().as_nanos() as f64 / (inner_iters as f64);
        vals.push(dt);
    }
    vals.sort_by(|a, b| a.total_cmp(b));
    let median_ns = vals[vals.len() / 2];
    let min_ns = vals[0];
    Ok(Timing { median_ns, min_ns })
}

fn fmt_time(ns: f64) -> String {
    if ns < 1_000.0 {
        format!("{ns:7.1} ns")
    } else if ns < 1_000_000.0 {
        format!("{:7.2} us", ns / 1_000.0)
    } else if ns < 1_000_000_000.0 {
        format!("{:7.2} ms", ns / 1_000_000.0)
    } else {
        format!("{:7.3}  s", ns / 1_000_000_000.0)
    }
}

#[derive(Clone, Copy)]
struct Table {
    tsv_suite: Option<&'static str>,
    regime: u8,
    threads: usize,
}

impl Table {
    fn tsv_row(self, suite: &str, label: &str, ls: Option<Timing>, faer: Option<Timing>) {
        let times = |t: Option<Timing>| {
            t.map_or_else(
                || "\t".to_owned(),
                |t| format!("{}\t{}", t.median_ns, t.min_ns),
            )
        };
        println!(
            "{suite}\t{}\t{}\t{label}\t{}\t{}\t{}",
            self.regime,
            self.threads,
            ls.is_some() && faer.is_some(),
            times(ls),
            times(faer)
        );
    }

    fn row(self, label: &str, ls: Timing, faer_t: Option<Timing>, flops: Option<f64>) {
        if let Some(suite) = self.tsv_suite {
            return self.tsv_row(suite, label, Some(ls), faer_t);
        }
        let ls_gflops = flops
            .map(|fl| format!("{:6.2} GF/s", fl / ls.median_ns))
            .unwrap_or_else(|| "          -".to_owned());
        if let Some(ft) = faer_t {
            let ratio = ft.median_ns / ls.median_ns;
            let f_gflops = flops
                .map(|fl| format!("{:6.2} GF/s", fl / ft.median_ns))
                .unwrap_or_else(|| "          -".to_owned());
            println!(
                "{:<38} | {:>10} ({:>10}) {:>11} | {:>10} ({:>10}) {:>11} | {:>6.2}x",
                label,
                fmt_time(ls.median_ns),
                fmt_time(ls.min_ns),
                ls_gflops,
                fmt_time(ft.median_ns),
                fmt_time(ft.min_ns),
                f_gflops,
                ratio
            );
        } else {
            println!(
                "{:<38} | {:>10} ({:>10}) {:>11} | {:>33} |       -",
                label,
                fmt_time(ls.median_ns),
                fmt_time(ls.min_ns),
                ls_gflops,
                "-"
            );
        }
    }

    fn faer_only(self, label: &str, timing: Timing) {
        if let Some(suite) = self.tsv_suite {
            return self.tsv_row(suite, label, None, Some(timing));
        }
        println!(
            "{:<38} | {:>35} | {:>10} ({:>10}) {:>11} |       -",
            label,
            "-",
            fmt_time(timing.median_ns),
            fmt_time(timing.min_ns),
            "-"
        );
    }

    fn header(self, title: &str) {
        if self.tsv_suite.is_some() {
            return;
        }
        println!("\n=== {title} ===");
        println!(
            "{:<38} | {:<34} | {:<34} | {:>7}",
            "Workload", "linearspan med (min) GFLOP/s", "faer 0.23 med (min) GFLOP/s", "faer/ls"
        );
        println!("{}", "-".repeat(122));
    }
}

fn bench_regime_1_small_batch(table: Table) -> Result<(), String> {
    table.header("Regime 1: Small-Batch (Seq, owned or warmed buffers)");
    faer::set_global_parallelism(faer::Par::Seq);

    // 1a. Small Cholesky (8, 16, 32) — both in-place zero-alloc and allocating high-level API.
    for &(n, inner) in &[(8usize, 400usize), (16, 150), (32, 40)] {
        let a_src = gen_spd(n, 100 + n as u64);
        let a_f_src = ls_to_faer(a_src.as_ref());

        // Zero-alloc in-place Cholesky
        let mut work_ls = a_src.clone();
        let mut ws = Workspace::new();
        let t_ls = measure(2, 9, inner, || {
            work_ls
                .as_mut()
                .copy_from(a_src.as_ref())
                .map_err(|e| format!("{e}"))?;
            Cholesky::factor_in_place(work_ls.as_mut(), Par::Seq, &mut ws)
                .map_err(|e| format!("{e}"))?;
            black_box(&work_ls);
            Ok(())
        })?;

        let mut work_f = a_f_src.clone();
        let mut mem = MemBuffer::new(faer_llt::cholesky_in_place_scratch::<f64>(
            n,
            faer::Par::Seq,
            faer::Spec::default(),
        ));
        let t_f = measure(2, 9, inner, || {
            work_f.copy_from(&a_f_src);
            faer_llt::cholesky_in_place(
                work_f.as_mut(),
                Default::default(),
                faer::Par::Seq,
                MemStack::new(&mut mem),
                faer::Spec::default(),
            )
            .map_err(|e| format!("{e:?}"))?;
            black_box(&work_f);
            Ok(())
        })?;
        let flops = (n * n * n) as f64 / 3.0;
        table.row(
            &format!("Cholesky in-place {n}x{n} (reuse)"),
            t_ls,
            Some(t_f),
            Some(flops),
        );

        // High-level allocating Cholesky::factor vs Mat::llt
        let t_ls_hi = measure(2, 7, inner, || {
            let f =
                Cholesky::factor_with_par(a_src.as_ref(), Par::Seq).map_err(|e| format!("{e}"))?;
            black_box(&f);
            Ok(())
        })?;
        let t_f_hi = measure(2, 7, inner, || {
            let f = a_f_src.llt(Side::Lower).map_err(|e| format!("{e:?}"))?;
            black_box(&f);
            Ok(())
        })?;
        table.row(
            &format!("Cholesky factor {n}x{n} (owned)"),
            t_ls_hi,
            Some(t_f_hi),
            Some(flops),
        );
    }

    // 1b. SmallQr (20x5 and 32x16) — zero-alloc solve_ls_into vs faer in-place QR+solve & Mat::qr.
    for &(m, p, inner) in &[(20usize, 5usize, 300usize), (32, 16, 80)] {
        let x = gen_dense(m, p, 150 + m as u64);
        let y = gen_col(m, 151 + p as u64);
        let mut out = Col::<f64>::zeros(p);
        let mut ws = Workspace::new();
        let t_ls = measure(2, 9, inner, || {
            SmallQr::solve_ls_into(x.as_ref(), y.as_ref(), 1.0e-12, out.as_mut(), &mut ws)
                .map_err(|e| format!("{e}"))?;
            black_box(&out);
            Ok(())
        })?;

        let x_f = ls_to_faer(x.as_ref());
        let y_f = col_to_faer_mat(y.as_slice());
        let bs = faer_qr_factor::recommended_block_size::<f64>(m, p);
        let mut qr_buf = x_f.clone();
        let mut coeff = faer::Mat::<f64>::zeros(bs, p);
        let mut rhs_buf = y_f.clone();
        let req_fac = faer_qr_factor::qr_in_place_scratch::<f64>(
            m,
            p,
            bs,
            faer::Par::Seq,
            faer::Spec::default(),
        );
        let req_sol =
            faer_qr_solve::solve_lstsq_in_place_scratch::<f64>(m, p, bs, 1, faer::Par::Seq);
        let mut mem = MemBuffer::new(req_fac.or(req_sol));
        let t_f = measure(2, 9, inner, || {
            qr_buf.copy_from(&x_f);
            rhs_buf.copy_from(&y_f);
            faer_qr_factor::qr_in_place(
                qr_buf.as_mut(),
                coeff.as_mut(),
                faer::Par::Seq,
                MemStack::new(&mut mem),
                faer::Spec::default(),
            );
            let r_view = qr_buf.as_ref().subrows(0, p);
            faer_qr_solve::solve_lstsq_in_place(
                qr_buf.as_ref(),
                coeff.as_ref(),
                r_view,
                rhs_buf.as_mut(),
                faer::Par::Seq,
                MemStack::new(&mut mem),
            );
            black_box(&rhs_buf);
            Ok(())
        })?;
        // Check the actual in-place solutions outside the timed loops.
        for j in 0..p {
            let expected = rhs_buf[(j, 0)];
            if !out[j].is_finite()
                || !expected.is_finite()
                || (out[j] - expected).abs() > 1e-12 * (1.0 + expected.abs())
            {
                return Err(format!("SmallQr {m}x{p} solution mismatch at {j}"));
            }
        }
        table.row(
            &format!("SmallQr factor+solve {m}x{p} (reuse)"),
            t_ls,
            Some(t_f),
            None,
        );

        let t_ls_hi = measure(2, 7, inner, || {
            let sol = SmallQr::factor(x.as_ref(), 1.0e-12)
                .and_then(|qr| qr.solve_ls(y.as_ref()))
                .map_err(|e| format!("{e}"))?;
            black_box(&sol);
            Ok(())
        })?;
        let t_f_hi = measure(2, 7, inner, || {
            let sol = x_f.qr().solve_lstsq(&y_f);
            black_box(&sol);
            Ok(())
        })?;
        table.row(
            &format!("SmallQr factor+solve {m}x{p} (owned)"),
            t_ls_hi,
            Some(t_f_hi),
            None,
        );
    }

    // 1c. Small GEMM & SYRK (8, 16, 32)
    for &(n, inner) in &[(8usize, 600usize), (16, 200), (32, 60)] {
        let a = gen_dense(n, n, 200 + n as u64);
        let b = gen_dense(n, n, 201 + n as u64);
        let mut c = Mat::<f64>::zeros(n, n);
        let mut ws = Workspace::new();
        let t_ls_gemm = measure(2, 9, inner, || {
            blas::gemm_into(
                0.0,
                c.as_mut(),
                1.0,
                a.as_ref(),
                b.as_ref(),
                Par::Seq,
                &mut ws,
            )
            .map_err(|e| format!("{e}"))?;
            black_box(&c);
            Ok(())
        })?;
        let a_f = ls_to_faer(a.as_ref());
        let b_f = ls_to_faer(b.as_ref());
        let mut c_f = faer::Mat::<f64>::zeros(n, n);
        let t_f_gemm = measure(2, 9, inner, || {
            faer_matmul::matmul(&mut c_f, Accum::Replace, &a_f, &b_f, 1.0, faer::Par::Seq);
            black_box(&c_f);
            Ok(())
        })?;
        let gemm_flops = 2.0 * (n * n * n) as f64;
        table.row(
            &format!("GEMM {n}x{n} (reuse)"),
            t_ls_gemm,
            Some(t_f_gemm),
            Some(gemm_flops),
        );

        let t_ls_syrk = measure(2, 9, inner, || {
            blas::syrk_into(0.0, c.as_mut(), 1.0, a.as_ref(), Par::Seq, &mut ws)
                .map_err(|e| format!("{e}"))?;
            black_box(&c);
            Ok(())
        })?;
        let t_f_syrk = measure(2, 9, inner, || {
            faer_tri::matmul(
                &mut c_f,
                BlockStructure::TriangularLower,
                Accum::Replace,
                &a_f,
                BlockStructure::Rectangular,
                a_f.transpose(),
                BlockStructure::Rectangular,
                1.0,
                faer::Par::Seq,
            );
            for j in 0..n {
                for i in (j + 1)..n {
                    c_f[(j, i)] = c_f[(i, j)];
                }
            }
            black_box(&c_f);
            Ok(())
        })?;
        let syrk_flops = (n * n * n) as f64;
        table.row(
            &format!("SYRK {n}x{n} (reuse, full sym)"),
            t_ls_syrk,
            Some(t_f_syrk),
            Some(syrk_flops),
        );
    }
    Ok(())
}

fn bench_regime_2_tall_skinny_and_row_major(mut table: Table) -> Result<(), String> {
    table.header("Regime 2: Tall-Skinny (50,000x20) & Native Row-Major SYRK (252x1000)");

    let m = 50_000;
    let p = 20;
    let x = gen_dense(m, p, 301);
    let w = gen_col(m, 302);
    let x_f = ls_to_faer(x.as_ref());

    for &(par_ls, par_f, tag) in &[
        (Par::Seq, faer::Par::Seq, "Seq"),
        (Par::Threads(4), faer::Par::rayon(4), "4T requested"),
    ] {
        table.threads = par_f.degree();
        faer::set_global_parallelism(par_f);
        let mut g_ls = Mat::<f64>::zeros(p, p);
        let mut g_f = faer::Mat::<f64>::zeros(p, p);
        let mut ws = Workspace::new();
        let gram_flops = (m * p * p) as f64;

        // gram_xtx
        let t_ls = measure(2, 7, 3, || {
            blas::gram_xtx_into(g_ls.as_mut(), x.as_ref(), par_ls, &mut ws)
                .map_err(|e| format!("{e}"))?;
            black_box(&g_ls);
            Ok(())
        })?;
        let t_f = measure(2, 7, 3, || {
            faer_tri::matmul(
                &mut g_f,
                BlockStructure::TriangularLower,
                Accum::Replace,
                x_f.transpose(),
                BlockStructure::Rectangular,
                &x_f,
                BlockStructure::Rectangular,
                1.0,
                par_f,
            );
            for j in 0..p {
                for i in (j + 1)..p {
                    g_f[(j, i)] = g_f[(i, j)];
                }
            }
            black_box(&g_f);
            Ok(())
        })?;
        table.row(
            &format!("gram_xtx 50kx20 ({tag})"),
            t_ls,
            Some(t_f),
            Some(gram_flops),
        );

        // gram_xtwx fused vs faer materialized WX + X^T(WX)
        let t_ls_w = measure(2, 7, 3, || {
            blas::gram_xtwx_into(g_ls.as_mut(), x.as_ref(), w.as_slice(), par_ls, &mut ws)
                .map_err(|e| format!("{e}"))?;
            black_box(&g_ls);
            Ok(())
        })?;
        let mut wx_f = faer::Mat::<f64>::zeros(m, p);
        let t_f_w = measure(2, 7, 3, || {
            for j in 0..p {
                for i in 0..m {
                    wx_f[(i, j)] = w[i] * x_f[(i, j)];
                }
            }
            faer_tri::matmul(
                &mut g_f,
                BlockStructure::TriangularLower,
                Accum::Replace,
                x_f.transpose(),
                BlockStructure::Rectangular,
                &wx_f,
                BlockStructure::Rectangular,
                1.0,
                par_f,
            );
            for j in 0..p {
                for i in (j + 1)..p {
                    g_f[(j, i)] = g_f[(i, j)];
                }
            }
            black_box(&g_f);
            Ok(())
        })?;
        table.row(
            &format!("gram_xtwx 50kx20 fused ({tag})"),
            t_ls_w,
            Some(t_f_w),
            Some(gram_flops),
        );

        // 50,000 x 20 ColPivQr vs faer col_piv_qr and faer qr
        let qr_flops = 2.0 * (m * p * p) as f64 - (2.0 / 3.0) * (p * p * p) as f64;
        let t_ls_qr = measure(1, 5, 1, || {
            let qr = ColPivQr::factor_with_par(x.as_ref(), par_ls).map_err(|e| format!("{e}"))?;
            black_box(&qr);
            Ok(())
        })?;
        let t_f_cpqr = measure(1, 5, 1, || {
            let qr = x_f.col_piv_qr();
            black_box(&qr);
            Ok(())
        })?;
        let t_f_qr = measure(1, 5, 1, || {
            let qr = x_f.qr();
            black_box(&qr);
            Ok(())
        })?;
        table.row(
            &format!("ColPivQr 50kx20 vs faer cpqr ({tag})"),
            t_ls_qr,
            Some(t_f_cpqr),
            Some(qr_flops),
        );
        table.faer_only(&format!("Unpivoted QR 50kx20 ({tag})"), t_f_qr);

        // 252 x 1000 native row-major SYRK (A A^T)
        let r_m = 252;
        let r_k = 1_000;
        let a_rm = gen_dense_row_major(r_m, r_k, 310);
        let mut c_rm = Mat::<f64>::zeros_row_major(r_m, r_m);
        let rm_slice = a_rm
            .try_as_row_major_slice()
            .ok_or_else(|| "expected contiguous row-major slice".to_owned())?;
        let a_f_rm = faer::MatRef::from_row_major_slice(rm_slice, r_m, r_k);
        let mut c_f_rm_buf = vec![0.0_f64; r_m * r_m];

        let t_ls_rm = measure(2, 7, 2, || {
            blas::syrk_into(0.0, c_rm.as_mut(), 1.0, a_rm.as_ref(), par_ls, &mut ws)
                .map_err(|e| format!("{e}"))?;
            black_box(&c_rm);
            Ok(())
        })?;
        let t_f_rm = measure(2, 7, 2, || {
            let mut c_view = faer::MatMut::from_row_major_slice_mut(&mut c_f_rm_buf, r_m, r_m);
            faer_tri::matmul(
                c_view.as_mut(),
                BlockStructure::TriangularLower,
                Accum::Replace,
                a_f_rm,
                BlockStructure::Rectangular,
                a_f_rm.transpose(),
                BlockStructure::Rectangular,
                1.0,
                par_f,
            );
            for j in 0..r_m {
                for i in (j + 1)..r_m {
                    c_view[(j, i)] = c_view[(i, j)];
                }
            }
            black_box(&c_view);
            Ok(())
        })?;
        let syrk_rm_flops = (r_m * r_m * r_k) as f64;
        table.row(
            &format!("SYRK 252x1000 row-major ({tag})"),
            t_ls_rm,
            Some(t_f_rm),
            Some(syrk_rm_flops),
        );
    }
    Ok(())
}

fn bench_regime_3_medium_large_dense(mut table: Table) -> Result<(), String> {
    for &(par_ls, par_f, tag) in &[
        (Par::Seq, faer::Par::Seq, "Par::Seq (1T)"),
        (Par::Threads(4), faer::Par::rayon(4), "4T requested"),
    ] {
        table.threads = par_f.degree();
        table.header(&format!("Regime 3: Medium-Large Dense — {tag}"));
        faer::set_global_parallelism(par_f);

        for &n in &[128usize, 256, 512, 1024] {
            let a = gen_dense(n, n, 400 + n as u64);
            let b = gen_dense(n, n, 401 + n as u64);
            let spd = gen_spd(n, 402 + n as u64);
            let inv_m = gen_invertible(n, 403 + n as u64);
            let sym = gen_symmetric(n, 404 + n as u64);

            let a_f = ls_to_faer(a.as_ref());
            let b_f = ls_to_faer(b.as_ref());
            let spd_f = ls_to_faer(spd.as_ref());
            let inv_f = ls_to_faer(inv_m.as_ref());
            let sym_f = ls_to_faer(sym.as_ref());

            let (samples_fast, inner_fast, samples_slow) = match n {
                128 => (7, 3, 5),
                256 => (5, 1, 5),
                512 => (5, 1, 3),
                _ => (3, 1, 3),
            };

            // GEMM
            let mut c_ls = Mat::<f64>::zeros(n, n);
            let mut ws = Workspace::new();
            let mut c_f = faer::Mat::<f64>::zeros(n, n);
            let t_ls = measure(1, samples_fast, inner_fast, || {
                blas::gemm_into(
                    0.0,
                    c_ls.as_mut(),
                    1.0,
                    a.as_ref(),
                    b.as_ref(),
                    par_ls,
                    &mut ws,
                )
                .map_err(|e| format!("{e}"))?;
                black_box(&c_ls);
                Ok(())
            })?;
            let t_f = measure(1, samples_fast, inner_fast, || {
                faer_matmul::matmul(&mut c_f, Accum::Replace, &a_f, &b_f, 1.0, par_f);
                black_box(&c_f);
                Ok(())
            })?;
            table.row(
                &format!("GEMM N={n}"),
                t_ls,
                Some(t_f),
                Some(2.0 * (n * n * n) as f64),
            );

            // Cholesky
            let t_ls = measure(1, samples_fast, inner_fast, || {
                let f =
                    Cholesky::factor_with_par(spd.as_ref(), par_ls).map_err(|e| format!("{e}"))?;
                black_box(&f);
                Ok(())
            })?;
            let t_f = measure(1, samples_fast, inner_fast, || {
                let f = spd_f.llt(Side::Lower).map_err(|e| format!("{e:?}"))?;
                black_box(&f);
                Ok(())
            })?;
            table.row(
                &format!("Cholesky N={n}"),
                t_ls,
                Some(t_f),
                Some((n * n * n) as f64 / 3.0),
            );

            // LU
            let t_ls = measure(1, samples_fast, inner_fast, || {
                let f = Lu::factor_with_par(inv_m.as_ref(), par_ls).map_err(|e| format!("{e}"))?;
                black_box(&f);
                Ok(())
            })?;
            let t_f = measure(1, samples_fast, inner_fast, || {
                let f = inv_f.partial_piv_lu();
                black_box(&f);
                Ok(())
            })?;
            table.row(
                &format!("LU N={n}"),
                t_ls,
                Some(t_f),
                Some(2.0 * (n * n * n) as f64 / 3.0),
            );

            // ColPivQr (compare against both faer col_piv_qr and unpivoted qr)
            let qr_flops = (4.0 / 3.0) * (n * n * n) as f64;
            let t_ls_qr = measure(1, samples_slow, 1, || {
                let f =
                    ColPivQr::factor_with_par(a.as_ref(), par_ls).map_err(|e| format!("{e}"))?;
                black_box(&f);
                Ok(())
            })?;
            let t_f_cpqr = measure(1, samples_slow, 1, || {
                let f = a_f.col_piv_qr();
                black_box(&f);
                Ok(())
            })?;
            let t_f_qr = measure(1, samples_slow, 1, || {
                let f = a_f.qr();
                black_box(&f);
                Ok(())
            })?;
            table.row(
                &format!("ColPivQr N={n} vs faer cpqr"),
                t_ls_qr,
                Some(t_f_cpqr),
                Some(qr_flops),
            );
            table.faer_only(&format!("Unpivoted QR N={n}"), t_f_qr);

            // SymEig (Cuppen D&C for n >= 128)
            let t_ls_ev = measure(1, samples_slow, 1, || {
                let e =
                    SymEig::factor_with_par(sym.as_ref(), par_ls).map_err(|e| format!("{e}"))?;
                black_box(&e);
                Ok(())
            })?;
            let t_f_ev = measure(1, samples_slow, 1, || {
                let e = sym_f
                    .self_adjoint_eigen(Side::Lower)
                    .map_err(|e| format!("{e:?}"))?;
                black_box(&e);
                Ok(())
            })?;
            table.row(&format!("SymEig N={n}"), t_ls_ev, Some(t_f_ev), None);

            // ThinSvd (Bidiagonal D&C for n >= 128)
            let t_ls_svd = measure(1, samples_slow, 1, || {
                let s = ThinSvd::factor_thin_with_par(a.as_ref(), par_ls)
                    .map_err(|e| format!("{e}"))?;
                black_box(&s);
                Ok(())
            })?;
            let t_f_svd = measure(1, samples_slow, 1, || {
                let s = a_f.thin_svd().map_err(|e| format!("{e:?}"))?;
                black_box(&s);
                Ok(())
            })?;
            table.row(&format!("ThinSvd N={n}"), t_ls_svd, Some(t_f_svd), None);
        }
    }
    Ok(())
}

fn bench_regime_4_sparse_and_banded(table: Table) -> Result<(), String> {
    table.header("Regime 4: Sparse & Banded SPD (Par::Seq)");
    faer::set_global_parallelism(faer::Par::Seq);

    // 4a. HP filter n = 100,000, b = 2 (pentadiagonal SPD): BandedCholesky + solve + Takahashi trace
    let n_hp = 100_000;
    let lambda = 1600.0;
    let (d0, d1, d2) = build_hp_filter_bands(n_hp, lambda);
    let rhs_hp = gen_col(n_hp, 900);
    let rhs_hp_f = col_to_faer_mat(rhs_hp.as_slice());
    let hp_faer_sp = build_hp_filter_faer_sparse(n_hp, lambda)?;

    let t_ls_hp_fac = measure(1, 7, 1, || {
        let bc = BandedCholesky::factor(&[&d0, &d1, &d2]).map_err(|e| format!("{e}"))?;
        let x_hp_out = bc.solve(rhs_hp.as_slice()).map_err(|e| format!("{e}"))?;
        black_box(&x_hp_out);
        Ok(())
    })?;
    let t_f_hp_sp = measure(1, 7, 1, || {
        let chol = hp_faer_sp
            .sp_cholesky(Side::Lower)
            .map_err(|e| format!("{e:?}"))?;
        let sol = chol.solve(&rhs_hp_f);
        black_box(&sol);
        Ok(())
    })?;
    table.row("HP n=100k b=2 BandedChol+solve", t_ls_hp_fac, None, None);
    table.faer_only("HP n=100k CSC SparseChol+solve", t_f_hp_sp);

    let bc_hp = BandedCholesky::factor(&[&d0, &d1, &d2]).map_err(|e| format!("{e}"))?;
    let ones = vec![1.0_f64; n_hp];
    let z1 = vec![0.0_f64; n_hp - 1];
    let z2 = vec![0.0_f64; n_hp - 2];
    let mut scratch = Workspace::new();
    let t_ls_taka = measure(1, 7, 1, || {
        let tr = banded_spd_trace_ainv_b_with_workspace(&bc_hp, &[&ones, &z1, &z2], &mut scratch)
            .map_err(|e| format!("{e}"))?;
        black_box(tr);
        Ok(())
    })?;
    table.row(
        "HP n=100k b=2 Takahashi trace(A^-1) (reuse)",
        t_ls_taka,
        None,
        None,
    );

    // 4b. 50x50 2D grid Laplacian (n = 2,500, diag_shift = 0.01): AMD + SparseCholesky & PCG vs faer sp_cholesky
    let grid = 50;
    let n_grid = grid * grid;
    let (csc_ls, csc_f) = build_grid_laplacian_2d(grid, 0.01)?;
    let rhs_g = gen_col(n_grid, 950);
    let rhs_g_f = col_to_faer_mat(rhs_g.as_slice());

    let t_ls_amd = measure(1, 7, 1, || {
        let ord = amd_order_csc(csc_ls.as_view()).map_err(|e| format!("{e}"))?;
        black_box(&ord);
        Ok(())
    })?;
    table.row("2D Grid 50x50 AMD ordering only", t_ls_amd, None, None);

    let t_ls_spchol = measure(1, 7, 1, || {
        let chol = SparseCholesky::factor(&csc_ls).map_err(|e| format!("{e}"))?;
        let sol = chol.solve(rhs_g.as_slice()).map_err(|e| format!("{e}"))?;
        black_box(&sol);
        Ok(())
    })?;
    let t_f_spchol = measure(1, 7, 1, || {
        let chol = csc_f
            .sp_cholesky(Side::Lower)
            .map_err(|e| format!("{e:?}"))?;
        let sol = chol.solve(&rhs_g_f);
        black_box(&sol);
        Ok(())
    })?;
    table.row(
        "2D Grid 50x50 SparseChol+solve",
        t_ls_spchol,
        Some(t_f_spchol),
        None,
    );

    // Solve-only comparison (reusing pre-factored SparseCholesky vs faer Llt)
    let chol_ls = SparseCholesky::factor(&csc_ls).map_err(|e| format!("{e}"))?;
    let chol_f = csc_f
        .sp_cholesky(Side::Lower)
        .map_err(|e| format!("{e:?}"))?;
    let mut sol_ls = vec![0.0_f64; n_grid];
    let mut work_ls = vec![0.0_f64; n_grid];
    let t_ls_solve = measure(2, 9, 20, || {
        chol_ls
            .solve_into(rhs_g.as_slice(), &mut sol_ls, &mut work_ls)
            .map_err(|e| format!("{e}"))?;
        black_box(&sol_ls);
        Ok(())
    })?;
    let mut sol = rhs_g_f.clone();
    let t_f_solve = measure(2, 9, 20, || {
        sol.copy_from(&rhs_g_f);
        chol_f.solve_in_place(&mut sol);
        black_box(&sol);
        Ok(())
    })?;
    table.row(
        "2D Grid 50x50 SparseChol solve only",
        t_ls_solve,
        Some(t_f_solve),
        None,
    );

    // Jacobi-PCG (reuse warm scratch) on 50x50 grid
    let mut x_pcg = vec![0.0_f64; n_grid];
    let mut last_iters = 0usize;
    let t_ls_pcg = measure(1, 7, 1, || {
        x_pcg.fill(0.0);
        last_iters = solve_spd_cg_into(
            csc_ls.as_view(),
            rhs_g.as_slice(),
            &mut x_pcg,
            1.0e-10,
            2_000,
            &mut scratch,
        )
        .map_err(|e| format!("{e}"))?;
        black_box(&x_pcg);
        Ok(())
    })?;
    table.row(
        &format!("2D Grid 50x50 Jacobi-PCG ({last_iters} it)"),
        t_ls_pcg,
        None,
        None,
    );

    if table.tsv_suite.is_none() {
        println!(
            "  [Grid 50x50 stats: n={n_grid}, nnz(A)={}, nnz(L_ls)={}]",
            csc_ls.nnz(),
            chol_ls.nnz_l()
        );
    }
    Ok(())
}

pub(crate) fn run_suite(small_only: bool, tsv: bool) -> Result<(), String> {
    // Brief frequency warm-up so CPU turbo state settles before Regime 1 nanosecond timings.
    let w_a = gen_dense(128, 128, 1);
    let w_b = gen_dense(128, 128, 2);
    let mut w_c = Mat::<f64>::zeros(128, 128);
    let mut w_ws = Workspace::new();
    for _ in 0..40 {
        blas::gemm_into(
            0.0,
            w_c.as_mut(),
            1.0,
            w_a.as_ref(),
            w_b.as_ref(),
            Par::Seq,
            &mut w_ws,
        )
        .map_err(|e| format!("warmup gemm: {e}"))?;
    }
    black_box(&w_c);

    let table = Table {
        tsv_suite: tsv.then_some(if small_only { "small" } else { "full" }),
        regime: 1,
        threads: 1,
    };
    if tsv {
        println!(
            "suite\tregime\tthreads_requested\tworkload\tcomparable\tls_median_ns\tls_min_ns\tfaer_median_ns\tfaer_min_ns"
        );
    } else {
        println!(
            "LinearSpan vs faer 0.23 Benchmark Suite (ratios = faer_time / linearspan_time; >1.00x = linearspan faster)"
        );
    }
    bench_regime_1_small_batch(table)?;
    if small_only {
        return Ok(());
    }
    let pool_size = faer::Par::rayon(0).degree();
    if !tsv {
        println!(
            "Parallel tags show requested threads, not measured utilization. Shared Rayon pool size = {pool_size}."
        );
    }
    bench_regime_2_tall_skinny_and_row_major(Table { regime: 2, ..table })?;
    bench_regime_3_medium_large_dense(Table { regime: 3, ..table })?;
    bench_regime_4_sparse_and_banded(Table { regime: 4, ..table })
}
