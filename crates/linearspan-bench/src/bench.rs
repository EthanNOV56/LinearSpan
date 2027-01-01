//! Four-regime `--release` benchmark suite comparing `linearspan` against `faer 0.23`, AMD and independent Rust references.
//!
//! Regimes:
//! 1. Small-batch Cholesky, `SmallQr`, GEMM/SYRK and SymEig
//! 2. Tall-skinny & row-major native (`50,000x20` Gram/weighted-Gram/QR, `252x1000` row-major SYRK)
//! 3. Medium-large dense (`N = 128, 256, 512, 1024`, both `Par::Seq` and `Par::Threads(4)`)
//! 4. Sparse and banded HP filter, Takahashi traces and grid Laplacian

#![allow(
    clippy::print_stdout,
    reason = "CLI benchmark harness prints human-readable timing tables to stdout"
)]

use std::hint::black_box;

use crate::data::{
    col_to_faer_mat, gen_col, gen_dense, gen_dense_row_major, gen_invertible, gen_spd,
    gen_symmetric, ls_to_faer,
};
use crate::{
    qr_cases::QrCase,
    timing::{Timing, pair},
    timing_checks,
};
use faer::dyn_stack::{MemBuffer, MemStack};
use faer::linalg::cholesky::llt::factor as faer_llt;
use faer::linalg::matmul::triangular::{self as faer_tri, BlockStructure};
use faer::linalg::matmul::{self as faer_matmul};
use faer::linalg::solvers::SolveLstsq;
use faer::{Accum, Side};
use linearspan::{
    Cholesky, Col, ColPivQr, Lu, Mat, Par, SmallQr, SymEig, ThinSvd, UnpivotedQr, Workspace, blas,
};

pub(crate) fn fmt_time(ns: f64) -> String {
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
pub(crate) enum Baseline {
    Faer,
    PentaLdl,
    GridPcg,
    Amd,
    ScalarFft,
    StdLibm,
    SelfRef,
}

impl Baseline {
    pub(crate) fn id(self) -> (&'static str, &'static str) {
        match self {
            Self::Faer => ("faer", "0.23.2"),
            Self::PentaLdl => ("penta-ldl-proxy", "1"),
            Self::GridPcg => ("jacobi-pcg-proxy", "1"),
            Self::Amd => ("amd+strict", "0.2.2"),
            Self::ScalarFft => ("scalar-fft-ref", "1"),
            Self::StdLibm => ("std-libm", "1"),
            Self::SelfRef => ("linearspan-ref", "0.1.6"),
        }
    }
}

#[derive(Clone, Copy)]
pub(crate) struct Table {
    pub(crate) tsv_suite: Option<&'static str>,
    regime: u8,
    threads: usize,
}

const HEADER: &str = concat!(
    "suite\tregime\tthreads_requested\tworkload\tcomparable\tls_median_ns\tls_min_ns\t",
    "baseline_median_ns\tbaseline_min_ns\tbaseline\trole\tbaseline_version\tvalidation\t",
    "warmup_samples\tinner_iters\tls_elapsed_ns\tbaseline_elapsed_ns"
);

impl Table {
    fn tsv_row(
        self,
        suite: &str,
        label: &str,
        ls: Option<&Timing>,
        other: &Timing,
        reference: Baseline,
    ) {
        let (id, version) = reference.id();
        let (times, raw, role) = match ls {
            Some(t) => (
                format!("{}\t{}", t.median_ns, t.min_ns),
                t.raw(),
                "required",
            ),
            None => ("\t".to_owned(), String::new(), "observation"),
        };
        println!(
            "{suite}\t{}\t{}\t{label}\t{}\t{times}\t{}\t{}\t{id}\t{role}\t{version}\tpass\t{}\t{}\t{raw}\t{}",
            self.regime,
            self.threads,
            ls.is_some(),
            other.median_ns,
            other.min_ns,
            other.warmups,
            other.inner,
            other.raw(),
        );
    }

    pub(crate) fn row(self, label: &str, ls: Timing, other: Timing, flops: Option<f64>) {
        self.comparison(label, ls, other, flops, Baseline::Faer);
    }

    pub(crate) fn comparison(
        self,
        label: &str,
        ls: Timing,
        other: Timing,
        flops: Option<f64>,
        baseline: Baseline,
    ) {
        if let Some(suite) = self.tsv_suite {
            return self.tsv_row(suite, label, Some(&ls), &other, baseline);
        }
        let rate = |t: &Timing| {
            flops.map_or_else(
                || "          -".to_string(),
                |fl| format!("{:6.2} GF/s", fl / t.median_ns),
            )
        };
        println!(
            "{:<48} | {:>10} ({:>10}) {:>11} | {:>10} ({:>10}) {:>11} | {:>6.2}x | {} {}",
            label,
            fmt_time(ls.median_ns),
            fmt_time(ls.min_ns),
            rate(&ls),
            fmt_time(other.median_ns),
            fmt_time(other.min_ns),
            rate(&other),
            other.median_ns / ls.median_ns,
            baseline.id().0,
            baseline.id().1,
        );
    }

    pub(crate) fn faer_only(self, label: &str, timing: Timing) {
        if let Some(suite) = self.tsv_suite {
            return self.tsv_row(suite, label, None, &timing, Baseline::Faer);
        }
        println!(
            "{:<48} | {:>35} | {:>10} ({:>10}) {:>11} |       - | faer 0.23.2",
            label,
            "-",
            fmt_time(timing.median_ns),
            fmt_time(timing.min_ns),
            "-"
        );
    }

    pub(crate) fn header(self, title: &str) {
        if self.tsv_suite.is_some() {
            return;
        }
        println!("\n=== {title} ===");
        println!(
            "{:<48} | {:<35} | {:<35} | {:>7} | Reference",
            "Workload", "linearspan med (min) GFLOP/s", "reference med (min) GFLOP/s", "ref/ls"
        );
        println!("{}", "-".repeat(152));
    }
}

fn measure_qr(
    table: Table,
    base: &Mat<f64>,
    par: Par,
    tag: &str,
    samples: usize,
    flops: f64,
) -> Result<(), String> {
    let (m, p) = base.shape();
    let shape = if m == p {
        format!("N={p}")
    } else {
        "50kx20".to_owned()
    };
    let suffix = if m == p {
        String::new()
    } else {
        format!(" ({tag})")
    };
    for kind in QrCase::ALL {
        let (a, f) = kind.prepare(base, par)?;
        let (ls, other) = pair(
            1,
            samples,
            1,
            || {
                let qr = ColPivQr::factor_with_par(a.as_ref(), par).map_err(|e| e.to_string())?;
                black_box(&qr);
                Ok(())
            },
            || {
                if kind == QrCase::Ordered {
                    black_box(f.qr());
                } else {
                    black_box(f.col_piv_qr());
                }
                Ok(())
            },
        )?;
        let label = match kind {
            QrCase::Adaptive => format!("ColPivQr {shape} vs faer cpqr{suffix}"),
            QrCase::Forced => format!("Forced CPQR {shape} rank p-1{suffix}"),
            QrCase::LateDependency => format!("Late CPQR {shape} rank p-1{suffix}"),
            QrCase::Ordered => format!("Ordered QR {shape} full rank{suffix}"),
        };
        table.row(&label, ls, other, (!kind.deficient()).then_some(flops));
        if kind == QrCase::Adaptive {
            // Pair LinearSpan UnpivotedQr directly against faer's unpivoted QR
            // on the unmodified full-rank design.
            let (ls_uqr, f_uqr) = pair(
                1,
                samples,
                1,
                || {
                    let qr =
                        UnpivotedQr::factor_with_par(a.as_ref(), par).map_err(|e| e.to_string())?;
                    black_box(&qr);
                    Ok(())
                },
                || {
                    black_box(f.qr());
                    Ok(())
                },
            )?;
            table.row(
                &format!("Unpivoted QR {shape}{suffix}"),
                ls_uqr,
                f_uqr,
                Some(flops),
            );
        }
    }
    Ok(())
}

fn bench_regime_1_small_batch(table: Table) -> Result<(), String> {
    table.header("Regime 1: Small-Batch (Seq, owned or warmed buffers)");
    faer::set_global_parallelism(faer::Par::Seq);

    // The dense suite already covers the owned 128x128 factorization.
    for &(n, inner) in &[(8usize, 400usize), (16, 150), (32, 40), (128, 4)] {
        let a_src = gen_spd(n, 100 + n as u64);
        let a_f_src = ls_to_faer(a_src.as_ref());

        // Zero-alloc in-place Cholesky
        let mut work_ls = a_src.clone();
        let mut ws = Workspace::new();

        let mut work_f = a_f_src.clone();
        let mut mem = MemBuffer::new(faer_llt::cholesky_in_place_scratch::<f64>(
            n,
            faer::Par::Seq,
            faer::Spec::default(),
        ));
        let (t_ls, t_f) = pair(
            2,
            10,
            inner,
            || {
                work_ls
                    .as_mut()
                    .copy_from(a_src.as_ref())
                    .map_err(|e| format!("{e}"))?;
                Cholesky::factor_in_place(work_ls.as_mut(), Par::Seq, &mut ws)
                    .map_err(|e| format!("{e}"))?;
                black_box(&work_ls);
                Ok(())
            },
            || {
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
            },
        )?;
        timing_checks::cholesky_in_place(a_src.as_ref(), work_ls.as_ref(), work_f.as_ref())?;
        let flops = (n * n * n) as f64 / 3.0;
        table.row(
            &format!("Cholesky in-place {n}x{n} (reuse)"),
            t_ls,
            t_f,
            Some(flops),
        );

        if n == 128 {
            continue;
        }
        // High-level allocating Cholesky::factor vs Mat::llt

        let (t_ls_hi, t_f_hi) = pair(
            2,
            8,
            inner,
            || {
                let f = Cholesky::factor_with_par(a_src.as_ref(), Par::Seq)
                    .map_err(|e| format!("{e}"))?;
                black_box(&f);
                Ok(())
            },
            || {
                let f = a_f_src.llt(Side::Lower).map_err(|e| format!("{e:?}"))?;
                black_box(&f);
                Ok(())
            },
        )?;
        timing_checks::cholesky(a_src.as_ref(), &a_f_src, Par::Seq)?;
        table.row(
            &format!("Cholesky factor {n}x{n} (owned)"),
            t_ls_hi,
            t_f_hi,
            Some(flops),
        );
    }

    // 1b. SmallQr (20x5 and 32x16) — zero-alloc solve_ls_into vs faer in-place QR+solve & Mat::qr.
    for &(m, p, inner) in &[(20usize, 5usize, 300usize), (32, 16, 80)] {
        let x = gen_dense(m, p, 150 + m as u64);
        let y = gen_col(m, 151 + p as u64);
        let mut out = Col::<f64>::zeros(p);
        let mut ws = Workspace::new();

        let x_f = ls_to_faer(x.as_ref());
        let y_f = col_to_faer_mat(y.as_slice());
        let mut other = crate::batch_qr::FaerQr::new(m, p);
        let (t_ls, t_f) = pair(
            2,
            10,
            inner,
            || {
                SmallQr::solve_ls_into(x.as_ref(), y.as_ref(), 1.0e-12, out.as_mut(), &mut ws)
                    .map_err(|e| format!("{e}"))?;
                black_box(&out);
                Ok(())
            },
            || {
                other.solve(x_f.as_ref(), y_f.as_ref());
                black_box(other.rhs());
                Ok(())
            },
        )?;
        timing_checks::small_qr(x.as_ref(), &y, &x_f, &y_f, out.as_slice(), other.rhs())?;
        table.row(
            &format!("SmallQr factor+solve {m}x{p} (reuse)"),
            t_ls,
            t_f,
            None,
        );

        let (t_ls_hi, t_f_hi) = pair(
            2,
            8,
            inner,
            || {
                let sol = SmallQr::factor(x.as_ref(), 1.0e-12)
                    .and_then(|qr| qr.solve_ls(y.as_ref()))
                    .map_err(|e| format!("{e}"))?;
                black_box(&sol);
                Ok(())
            },
            || {
                let sol = x_f.qr().solve_lstsq(&y_f);
                black_box(&sol);
                Ok(())
            },
        )?;
        table.row(
            &format!("SmallQr factor+solve {m}x{p} (owned)"),
            t_ls_hi,
            t_f_hi,
            None,
        );
    }

    crate::batch_qr::run(table)?;
    measure_symeig(table, 32, Par::Seq, 10)?;

    // 1c. Small GEMM & SYRK (8, 16, 32)
    for &(n, inner) in &[(8usize, 600usize), (16, 200), (32, 60)] {
        let a = gen_dense(n, n, 200 + n as u64);
        let b = gen_dense(n, n, 201 + n as u64);
        let mut c = Mat::<f64>::zeros(n, n);
        let mut ws = Workspace::new();

        let a_f = ls_to_faer(a.as_ref());
        let b_f = ls_to_faer(b.as_ref());
        let mut c_f = faer::Mat::<f64>::zeros(n, n);
        let (t_ls_gemm, t_f_gemm) = pair(
            2,
            10,
            inner,
            || {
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
            },
            || {
                faer_matmul::matmul(&mut c_f, Accum::Replace, &a_f, &b_f, 1.0, faer::Par::Seq);
                black_box(&c_f);
                Ok(())
            },
        )?;
        timing_checks::product("GEMM", c.as_ref(), c_f.as_ref(), false)?;
        let gemm_flops = 2.0 * (n * n * n) as f64;
        table.row(
            &format!("GEMM {n}x{n} (reuse)"),
            t_ls_gemm,
            t_f_gemm,
            Some(gemm_flops),
        );

        let (t_ls_syrk, t_f_syrk) = pair(
            2,
            10,
            inner,
            || {
                blas::syrk_into(0.0, c.as_mut(), 1.0, a.as_ref(), Par::Seq, &mut ws)
                    .map_err(|e| format!("{e}"))?;
                black_box(&c);
                Ok(())
            },
            || {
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
            },
        )?;
        timing_checks::product("SYRK", c.as_ref(), c_f.as_ref(), true)?;
        let syrk_flops = (n * n * n) as f64;
        table.row(
            &format!("SYRK {n}x{n} (reuse, full sym)"),
            t_ls_syrk,
            t_f_syrk,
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

        let (t_ls, t_f) = pair(
            2,
            8,
            3,
            || {
                blas::gram_xtx_into(g_ls.as_mut(), x.as_ref(), par_ls, &mut ws)
                    .map_err(|e| format!("{e}"))?;
                black_box(&g_ls);
                Ok(())
            },
            || {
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
            },
        )?;
        timing_checks::product("X^T X", g_ls.as_ref(), g_f.as_ref(), true)?;
        table.row(
            &format!("gram_xtx 50kx20 ({tag})"),
            t_ls,
            t_f,
            Some(gram_flops),
        );

        // gram_xtwx fused vs faer materialized WX + X^T(WX)

        let mut wx_f = faer::Mat::<f64>::zeros(m, p);
        let (t_ls_w, t_f_w) = pair(
            2,
            8,
            3,
            || {
                blas::gram_xtwx_into(g_ls.as_mut(), x.as_ref(), w.as_slice(), par_ls, &mut ws)
                    .map_err(|e| format!("{e}"))?;
                black_box(&g_ls);
                Ok(())
            },
            || {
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
            },
        )?;
        timing_checks::product("X^T W X", g_ls.as_ref(), g_f.as_ref(), true)?;
        table.row(
            &format!("gram_xtwx 50kx20 fused ({tag})"),
            t_ls_w,
            t_f_w,
            Some(gram_flops),
        );

        // Adaptive, pivoted and original-order designs have distinct rows.
        let qr_flops = 2.0 * (m * p * p) as f64 - (2.0 / 3.0) * (p * p * p) as f64;
        measure_qr(table, &x, par_ls, tag, 6, qr_flops)?;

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

        let (t_ls_rm, t_f_rm) = pair(
            2,
            8,
            2,
            || {
                blas::syrk_into(0.0, c_rm.as_mut(), 1.0, a_rm.as_ref(), par_ls, &mut ws)
                    .map_err(|e| format!("{e}"))?;
                black_box(&c_rm);
                Ok(())
            },
            || {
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
            },
        )?;
        timing_checks::product(
            "A A^T",
            c_rm.as_ref(),
            faer::MatRef::from_row_major_slice(&c_f_rm_buf, r_m, r_m),
            true,
        )?;
        let syrk_rm_flops = (r_m * r_m * r_k) as f64;
        table.row(
            &format!("SYRK 252x1000 row-major ({tag})"),
            t_ls_rm,
            t_f_rm,
            Some(syrk_rm_flops),
        );

        // Also form the matrix of column inner products with an added
        // diagonal. The row product above has a different output shape.
        let diag: Vec<_> = (0..r_k).map(|j| (1 + j % 23) as f64 * 1e-4).collect();
        let scale = 1.0 / (r_m - 1) as f64;
        let mut shifted = Mat::<f64>::zeros_row_major(r_k, r_k);
        let mut other = vec![0.; r_k * r_k];
        let (left, right) = pair(
            2,
            8,
            1,
            || {
                blas::syrk_plus_diag_into(
                    shifted.as_mut(),
                    &diag,
                    scale,
                    a_rm.as_ref(),
                    par_ls,
                    &mut ws,
                )
                .map_err(|e| e.to_string())?;
                black_box(&shifted);
                Ok(())
            },
            || {
                let mut out = faer::MatMut::from_row_major_slice_mut(&mut other, r_k, r_k);
                faer_tri::matmul(
                    out.as_mut(),
                    BlockStructure::TriangularLower,
                    Accum::Replace,
                    a_f_rm.transpose(),
                    BlockStructure::Rectangular,
                    a_f_rm,
                    BlockStructure::Rectangular,
                    scale,
                    par_f,
                );
                for j in 0..r_k {
                    out[(j, j)] += diag[j];
                    for i in j + 1..r_k {
                        out[(j, i)] = out[(i, j)];
                    }
                }
                black_box(&out);
                Ok(())
            },
        )?;
        let reference = faer::MatRef::from_row_major_slice(&other, r_k, r_k);
        timing_checks::product("diag + scale B^T B", shifted.as_ref(), reference, true)?;
        for j in 0..r_k {
            for i in [j, (j + 37) % r_k] {
                let sum = (0..r_m)
                    .rev()
                    .map(|k| a_rm[(k, i)] * a_rm[(k, j)])
                    .sum::<f64>();
                let expected = scale * sum + if i == j { diag[j] } else { 0. };
                for observed in [shifted[(i, j)], reference[(i, j)]] {
                    if !observed.is_finite()
                        || (observed - expected).abs() > 1e-13 * (1. + expected.abs())
                    {
                        return Err(format!("diagonal update mismatch at ({i}, {j})"));
                    }
                }
            }
        }
        table.row(
            &format!("SYRK diag + scaled BtB 252x1000 row-major ({tag})"),
            left,
            right,
            Some((r_k * r_k * r_m) as f64),
        );
    }
    Ok(())
}

fn measure_symeig(table: Table, n: usize, par_ls: Par, samples_slow: usize) -> Result<(), String> {
    let sym = gen_symmetric(n, 404 + n as u64);
    let sym_f = ls_to_faer(sym.as_ref());
    let (t_ls_ev, t_f_ev) = pair(
        1,
        samples_slow,
        1,
        || {
            let e = SymEig::factor_with_par(sym.as_ref(), par_ls).map_err(|e| format!("{e}"))?;
            black_box(&e);
            Ok(())
        },
        || {
            let e = sym_f
                .self_adjoint_eigen(Side::Lower)
                .map_err(|e| format!("{e:?}"))?;
            black_box(&e);
            Ok(())
        },
    )?;
    timing_checks::symeig(sym.as_ref(), &sym_f, par_ls)?;
    table.row(&format!("SymEig N={n}"), t_ls_ev, t_f_ev, None);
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

            let a_f = ls_to_faer(a.as_ref());
            let b_f = ls_to_faer(b.as_ref());
            let spd_f = ls_to_faer(spd.as_ref());
            let inv_f = ls_to_faer(inv_m.as_ref());

            let (samples_fast, inner_fast, samples_slow) = match n {
                128 => (8, 3, 6),
                256 => (6, 1, 6),
                512 => (6, 1, 4),
                _ => (4, 1, 4),
            };

            // GEMM
            let mut c_ls = Mat::<f64>::zeros(n, n);
            let mut ws = Workspace::new();
            let mut c_f = faer::Mat::<f64>::zeros(n, n);

            let (t_ls, t_f) = pair(
                1,
                samples_fast,
                inner_fast,
                || {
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
                },
                || {
                    faer_matmul::matmul(&mut c_f, Accum::Replace, &a_f, &b_f, 1.0, par_f);
                    black_box(&c_f);
                    Ok(())
                },
            )?;
            timing_checks::product("GEMM", c_ls.as_ref(), c_f.as_ref(), false)?;
            table.row(
                &format!("GEMM N={n}"),
                t_ls,
                t_f,
                Some(2.0 * (n * n * n) as f64),
            );

            // Cholesky

            let (t_ls, t_f) = pair(
                1,
                samples_fast,
                inner_fast,
                || {
                    let f = Cholesky::factor_with_par(spd.as_ref(), par_ls)
                        .map_err(|e| format!("{e}"))?;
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
            table.row(
                &format!("Cholesky N={n}"),
                t_ls,
                t_f,
                Some((n * n * n) as f64 / 3.0),
            );

            // LU

            let (t_ls, t_f) = pair(
                1,
                samples_fast,
                inner_fast,
                || {
                    let f =
                        Lu::factor_with_par(inv_m.as_ref(), par_ls).map_err(|e| format!("{e}"))?;
                    black_box(&f);
                    Ok(())
                },
                || {
                    let f = inv_f.partial_piv_lu();
                    black_box(&f);
                    Ok(())
                },
            )?;
            timing_checks::lu(inv_m.as_ref(), &inv_f, par_ls)?;
            table.row(
                &format!("LU N={n}"),
                t_ls,
                t_f,
                Some(2.0 * (n * n * n) as f64 / 3.0),
            );

            // Include the rank screen and any pivoted restart in the timed call.
            let qr_flops = (4.0 / 3.0) * (n * n * n) as f64;
            measure_qr(table, &a, par_ls, tag, samples_slow, qr_flops)?;

            measure_symeig(table, n, par_ls, samples_slow)?;

            // ThinSvd (Bidiagonal D&C for n >= 128)

            let (t_ls_svd, t_f_svd) = pair(
                1,
                samples_slow,
                1,
                || {
                    let s = ThinSvd::factor_thin_with_par(a.as_ref(), par_ls)
                        .map_err(|e| format!("{e}"))?;
                    black_box(&s);
                    Ok(())
                },
                || {
                    let s = a_f.thin_svd().map_err(|e| format!("{e:?}"))?;
                    black_box(&s);
                    Ok(())
                },
            )?;
            timing_checks::thin_svd(a.as_ref(), &a_f, par_ls)?;
            table.row(&format!("ThinSvd N={n}"), t_ls_svd, t_f_svd, None);
        }
    }
    Ok(())
}

// Alternate the first library in each round before the small-batch timings.
fn warm_up_gemm() -> Result<(), String> {
    let a = gen_dense(128, 128, 1);
    let b = gen_dense(128, 128, 2);
    let a_f = ls_to_faer(a.as_ref());
    let b_f = ls_to_faer(b.as_ref());
    let mut c = Mat::<f64>::zeros(128, 128);
    let mut c_f = faer::Mat::<f64>::zeros(128, 128);
    let mut ws = Workspace::new();
    let mut ls = || {
        blas::gemm_into(
            0.0,
            c.as_mut(),
            1.0,
            a.as_ref(),
            b.as_ref(),
            Par::Seq,
            &mut ws,
        )
        .map_err(|e| format!("warmup gemm: {e}"))?;
        black_box(&c);
        Ok::<(), String>(())
    };
    let mut reference = || {
        faer_matmul::matmul(&mut c_f, Accum::Replace, &a_f, &b_f, 1.0, faer::Par::Seq);
        black_box(&c_f);
    };
    for _ in 0..10 {
        ls()?;
        reference();
        reference();
        ls()?;
    }
    Ok(())
}

pub(crate) fn run_suite(small_only: bool, tsv: bool) -> Result<(), String> {
    warm_up_gemm()?;

    let table = Table {
        tsv_suite: tsv.then_some(if small_only { "small" } else { "full" }),
        regime: 1,
        threads: 1,
    };
    if tsv {
        println!("{HEADER}");
    } else {
        println!("Reference median divided by LinearSpan median. Ratios over 1 favor LinearSpan.");
    }
    bench_regime_1_small_batch(table)?;
    if small_only {
        // Replay the sequential dense N=128 case without counting it twice in full.
        return measure_symeig(Table { regime: 3, ..table }, 128, Par::Seq, 6);
    }
    let pool_size = faer::Par::rayon(0).degree();
    if !tsv {
        println!(
            "Parallel tags show requested threads, not measured utilization. Shared Rayon pool size = {pool_size}."
        );
    }
    bench_regime_2_tall_skinny_and_row_major(Table { regime: 2, ..table })?;
    bench_regime_3_medium_large_dense(Table { regime: 3, ..table })?;
    crate::sparse_bench::run(Table { regime: 4, ..table })?;
    crate::v014_bench::run(Table { regime: 5, ..table })
}

pub(crate) fn run_v014(tsv: bool) -> Result<(), String> {
    warm_up_gemm()?;
    let table = Table {
        tsv_suite: tsv.then_some("v014"),
        regime: 5,
        threads: 1,
    };
    if tsv {
        println!("{HEADER}");
    } else {
        println!("Reference median divided by LinearSpan median. Ratios over 1 favor LinearSpan.");
    }
    crate::v014_bench::run(table)
}

pub(crate) fn run_coverage(tsv: bool) -> Result<(), String> {
    warm_up_gemm()?;
    let table = Table {
        tsv_suite: tsv.then_some("coverage"),
        regime: 6,
        threads: 1,
    };
    if tsv {
        println!("{HEADER}");
    } else {
        println!("Reference median divided by LinearSpan median. Ratios over 1 favor LinearSpan.");
    }
    crate::api_coverage::run_benchmarks(table)
}
