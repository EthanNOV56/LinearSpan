//! High-signal sweep benchmark regimes with `GFLOP/s` telemetry:
//! 1. Tiny & tile-boundary crossover sweep (`N in {4, 8, 12, 16, 17, 24, 31, 32, 33, 48, 63, 64, 65}`)
//! 2. All-8 `(A, B, C)` C/F layout triples (`N in {64, 256}`) & rectangular aspect ratios
//! 3. 3D 7-pt Poisson sparse benchmark (`n in {10, 16}`) & 6-stage breakdown (`ordering`,
//!    `symbolic`, `numeric`, `solve(1)`, `solve(K=16)`, `nnz(L)`)

#![allow(
    clippy::print_stdout,
    reason = "CLI sweep harness writes timing tables and TSV rows to stdout"
)]

use std::hint::black_box;

use faer::dyn_stack::{MemBuffer, MemStack};
use faer::linalg::cholesky::llt::factor as faer_llt;
use faer::linalg::matmul::{self as faer_matmul};
use faer::linalg::solvers::Solve;
use faer::sparse::linalg::cholesky::{SymmetricOrdering, factorize_symbolic_cholesky};
use faer::{Accum, Side};
use linearspan::{
    Cholesky, ColPivQr, Float, Mat, MatMut, MatRef, Par, SparseCholesky, ThinSvd, UnpivotedQr,
    Workspace, amd_order_csc, blas, strict_lnz_for_order,
};

use crate::bench::fmt_time;
use crate::data::{
    build_grid_laplacian_3d, col_to_faer_mat, gen_col, gen_dense, gen_dense_row_major, gen_spd,
    ls_to_faer,
};
use crate::grid_reference as grid;
use crate::timing::{Timing, pair};
use crate::timing_checks;

const SWEEP_HEADER: &str = concat!(
    "suite\tsweep\tworkload\tls_median_ns\tls_min_ns\tls_gflops\t",
    "baseline_median_ns\tbaseline_min_ns\tbaseline_gflops\tflops\tbaseline\tvalidation\tnotes"
);

#[derive(Clone, Copy)]
struct SweepReporter {
    tsv: bool,
    smoke: bool,
}

struct SweepRow<'a> {
    sweep: &'a str,
    label: &'a str,
    ls: &'a Timing,
    other: &'a Timing,
    flops: Option<f64>,
    baseline: &'a str,
    notes: &'a str,
}

impl SweepReporter {
    fn section(self, title: &str) {
        if self.tsv {
            return;
        }
        println!("\n=== {title} ===");
        println!(
            "{:<48} | {:<35} | {:<35} | {:>7} | Notes",
            "Workload", "linearspan med (min) GFLOP/s", "baseline med (min) GFLOP/s", "ref/ls"
        );
        println!("{}", "-".repeat(156));
    }

    fn row(self, row: SweepRow<'_>) {
        let SweepRow {
            sweep,
            label,
            ls,
            other,
            flops,
            baseline,
            notes,
        } = row;
        if self.tsv {
            let suite = if self.smoke { "sweeps-smoke" } else { "sweeps" };
            let (ls_gf, other_gf, fl_str) = match flops {
                Some(fl) => (
                    format!("{:.4}", fl / ls.median_ns),
                    format!("{:.4}", fl / other.median_ns),
                    format!("{fl:.0}"),
                ),
                None => (String::new(), String::new(), String::new()),
            };
            println!(
                "{suite}\t{sweep}\t{label}\t{}\t{}\t{ls_gf}\t{}\t{}\t{other_gf}\t{fl_str}\t{baseline}\tpass\t{notes}",
                ls.median_ns, ls.min_ns, other.median_ns, other.min_ns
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
            "{:<48} | {:>10} ({:>10}) {:>11} | {:>10} ({:>10}) {:>11} | {:>6.2}x | {}",
            label,
            fmt_time(ls.median_ns),
            fmt_time(ls.min_ns),
            rate(ls),
            fmt_time(other.median_ns),
            fmt_time(other.min_ns),
            rate(other),
            other.median_ns / ls.median_ns,
            if notes.is_empty() { baseline } else { notes },
        );
    }
}

fn check_qr_gram(
    label: &str,
    a: &Mat<f64>,
    r_ls: linearspan::MatRef<'_, f64>,
    r_f: faer::MatRef<'_, f64>,
    perm_ls: &[usize],
    perm_f: &[usize],
) -> Result<(), String> {
    let (_m, n) = a.shape();
    let k = r_ls.nrows();
    if r_ls.ncols() != n || r_f.shape() != (k, n) || perm_ls.len() != n || perm_f.len() != n {
        return Err(format!("{label}: invalid QR factor shape"));
    }
    let a_f = ls_to_faer(a.as_ref());
    let gram = a_f.transpose() * &a_f;
    let r_ls_f = ls_to_faer(r_ls);
    for (tag, r, perm) in [
        ("LinearSpan", r_ls_f.as_ref(), perm_ls),
        ("faer", r_f, perm_f),
    ] {
        let prod = r.transpose() * r;
        let mut err = 0.0_f64;
        let mut norm = 0.0_f64;
        for j in 0..n {
            for i in 0..n {
                if i < k && i > j && r[(i, j)] != 0.0 {
                    return Err(format!("{label} {tag}: nonzero lower R at ({i},{j})"));
                }
                let expected = gram[(perm[i], perm[j])];
                let d = prod[(i, j)] - expected;
                err += d * d;
                norm += expected * expected;
            }
        }
        let rel = (err / norm).sqrt();
        if !rel.is_finite() || rel > 1e-12 {
            return Err(format!("{label} {tag}: Gram residual {rel:e} > 1e-12"));
        }
    }
    Ok(())
}

fn sweep_tiny_and_boundaries(rep: SweepReporter) -> Result<(), String> {
    rep.section("Sweep 1: Tiny & Tile-Boundary Crossover (1T, reuse, GFLOP/s)");
    faer::set_global_parallelism(faer::Par::Seq);

    let sizes: &[usize] = if rep.smoke {
        &[4, 16, 17, 32, 33, 64, 65]
    } else {
        &[4, 8, 12, 16, 17, 24, 31, 32, 33, 48, 63, 64, 65]
    };

    for &n in sizes {
        let inner_gemm = if rep.smoke {
            (256 / n).max(2)
        } else if n <= 8 {
            800
        } else if n <= 17 {
            250
        } else if n <= 33 {
            60
        } else {
            16
        };
        let samples = if rep.smoke { 4 } else { 8 };

        let a = gen_dense(n, n, 700 + n as u64);
        let b = gen_dense(n, n, 701 + n as u64);
        let a_f = ls_to_faer(a.as_ref());
        let b_f = ls_to_faer(b.as_ref());
        let mut c_ls = Mat::<f64>::zeros(n, n);
        let mut c_f = faer::Mat::<f64>::zeros(n, n);
        let mut ws = Workspace::new();

        let (t_ls, t_f) = pair(
            1,
            samples,
            inner_gemm,
            || {
                blas::gemm_into(
                    0.0,
                    c_ls.as_mut(),
                    1.0,
                    a.as_ref(),
                    b.as_ref(),
                    Par::Seq,
                    &mut ws,
                )
                .map_err(|e| e.to_string())?;
                black_box(&c_ls);
                Ok(())
            },
            || {
                faer_matmul::matmul(&mut c_f, Accum::Replace, &a_f, &b_f, 1.0, faer::Par::Seq);
                black_box(&c_f);
                Ok(())
            },
        )?;
        timing_checks::product("Sweep GEMM", c_ls.as_ref(), c_f.as_ref(), false)?;
        rep.row(SweepRow {
            sweep: "tiny-boundary",
            label: &format!("GEMM N={n} (1T, reuse)"),
            ls: &t_ls,
            other: &t_f,
            flops: Some(2.0 * (n * n * n) as f64),
            baseline: "faer 0.23.2",
            notes: "",
        });

        let spd = gen_spd(n, 702 + n as u64);
        let spd_f = ls_to_faer(spd.as_ref());
        let mut work_ls = spd.clone();
        let mut work_f = spd_f.clone();
        let mut mem = MemBuffer::new(faer_llt::cholesky_in_place_scratch::<f64>(
            n,
            faer::Par::Seq,
            faer::Spec::default(),
        ));
        let (t_ls, t_f) = pair(
            1,
            samples,
            inner_gemm,
            || {
                work_ls
                    .as_mut()
                    .copy_from(spd.as_ref())
                    .map_err(|e| e.to_string())?;
                Cholesky::factor_in_place(work_ls.as_mut(), Par::Seq, &mut ws)
                    .map_err(|e| e.to_string())?;
                black_box(&work_ls);
                Ok(())
            },
            || {
                work_f.copy_from(&spd_f);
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
        timing_checks::cholesky_in_place(spd.as_ref(), work_ls.as_ref(), work_f.as_ref())?;
        rep.row(SweepRow {
            sweep: "tiny-boundary",
            label: &format!("Cholesky in-place N={n} (1T, reuse)"),
            ls: &t_ls,
            other: &t_f,
            flops: Some((n * n * n) as f64 / 3.0),
            baseline: "faer 0.23.2",
            notes: "",
        });
    }
    Ok(())
}

fn layout_char(row_major: bool) -> char {
    if row_major { 'C' } else { 'F' }
}

fn sweep_layouts_and_aspect_ratios(rep: SweepReporter) -> Result<(), String> {
    rep.section("Sweep 2: All-8 (A,B,C) GEMM Layouts & Rectangular Aspect Ratios (1T)");
    faer::set_global_parallelism(faer::Par::Seq);

    let layout_sizes: &[usize] = if rep.smoke { &[64] } else { &[64, 256] };
    for &n in layout_sizes {
        let samples = if rep.smoke { 4 } else { 6 };
        let inner = if n == 64 {
            if rep.smoke { 4 } else { 20 }
        } else {
            2
        };
        let flops = 2.0 * (n * n * n) as f64;
        let mut ws = Workspace::new();

        for a_rm in [true, false] {
            let a = if a_rm {
                gen_dense_row_major(n, n, 720 + n as u64)
            } else {
                gen_dense(n, n, 720 + n as u64)
            };
            let a_slice = if a_rm {
                a.try_as_row_major_slice()
                    .ok_or("expected row-major slice for A")?
            } else {
                a.try_as_col_major_slice()
                    .ok_or("expected col-major slice for A")?
            };
            let a_f = if a_rm {
                faer::MatRef::from_row_major_slice(a_slice, n, n)
            } else {
                faer::MatRef::from_column_major_slice(a_slice, n, n)
            };

            for b_rm in [true, false] {
                let b = if b_rm {
                    gen_dense_row_major(n, n, 721 + n as u64)
                } else {
                    gen_dense(n, n, 721 + n as u64)
                };
                let b_slice = if b_rm {
                    b.try_as_row_major_slice()
                        .ok_or("expected row-major slice for B")?
                } else {
                    b.try_as_col_major_slice()
                        .ok_or("expected col-major slice for B")?
                };
                let b_f = if b_rm {
                    faer::MatRef::from_row_major_slice(b_slice, n, n)
                } else {
                    faer::MatRef::from_column_major_slice(b_slice, n, n)
                };

                for c_rm in [true, false] {
                    let mut c_ls = if c_rm {
                        Mat::<f64>::zeros_row_major(n, n)
                    } else {
                        Mat::<f64>::zeros(n, n)
                    };
                    let mut c_f_buf = vec![0.0_f64; n * n];
                    let tag = format!(
                        "{}{}{}",
                        layout_char(a_rm),
                        layout_char(b_rm),
                        layout_char(c_rm)
                    );

                    let (t_ls, t_f) = pair(
                        1,
                        samples,
                        inner,
                        || {
                            blas::gemm_into(
                                0.0,
                                c_ls.as_mut(),
                                1.0,
                                a.as_ref(),
                                b.as_ref(),
                                Par::Seq,
                                &mut ws,
                            )
                            .map_err(|e| e.to_string())?;
                            black_box(&c_ls);
                            Ok(())
                        },
                        || {
                            let mut c_view = if c_rm {
                                faer::MatMut::from_row_major_slice_mut(&mut c_f_buf, n, n)
                            } else {
                                faer::MatMut::from_column_major_slice_mut(&mut c_f_buf, n, n)
                            };
                            faer_matmul::matmul(
                                c_view.as_mut(),
                                Accum::Replace,
                                a_f,
                                b_f,
                                1.0,
                                faer::Par::Seq,
                            );
                            black_box(&c_view);
                            Ok(())
                        },
                    )?;
                    let c_ref = if c_rm {
                        faer::MatRef::from_row_major_slice(&c_f_buf, n, n)
                    } else {
                        faer::MatRef::from_column_major_slice(&c_f_buf, n, n)
                    };
                    timing_checks::product(&format!("GEMM {tag}"), c_ls.as_ref(), c_ref, false)?;
                    rep.row(SweepRow {
                        sweep: "layout-triple",
                        label: &format!("GEMM {tag} N={n} (reuse)"),
                        ls: &t_ls,
                        other: &t_f,
                        flops: Some(flops),
                        baseline: "faer 0.23.2",
                        notes: "",
                    });
                }
            }
        }
    }

    // Rectangular aspect ratios: tall-skinny (10k x 16, 4096 x 32) & short-wide (100 x 500)
    let tall_shapes: &[(usize, usize)] = if rep.smoke {
        &[(1_024, 16), (512, 32)]
    } else {
        &[(10_000, 16), (4_096, 32)]
    };
    let samples = if rep.smoke { 4 } else { 6 };

    for &(m, p) in tall_shapes {
        let a = gen_dense(m, p, 740 + m as u64 + p as u64);
        let a_f = ls_to_faer(a.as_ref());
        let id: Vec<usize> = (0..p).collect();
        let qr_flops = 2.0 * (m * p * p) as f64 - (2.0 / 3.0) * (p * p * p) as f64;

        let (t_ls, t_f) = pair(
            1,
            samples,
            1,
            || {
                let qr = UnpivotedQr::factor_with_par(a.as_ref(), Par::Seq)
                    .map_err(|e| e.to_string())?;
                black_box(&qr);
                Ok(())
            },
            || {
                black_box(a_f.qr());
                Ok(())
            },
        )?;
        let uqr = UnpivotedQr::factor_with_par(a.as_ref(), Par::Seq).map_err(|e| e.to_string())?;
        check_qr_gram(
            &format!("UnpivotedQr {m}x{p}"),
            &a,
            uqr.r_factor(),
            a_f.qr().thin_R(),
            &id,
            &id,
        )?;
        rep.row(SweepRow {
            sweep: "aspect-ratio",
            label: &format!("UnpivotedQr {m}x{p}"),
            ls: &t_ls,
            other: &t_f,
            flops: Some(qr_flops),
            baseline: "faer 0.23.2",
            notes: "",
        });

        let (t_ls, t_f) = pair(
            1,
            samples,
            1,
            || {
                let qr =
                    ColPivQr::factor_with_par(a.as_ref(), Par::Seq).map_err(|e| e.to_string())?;
                black_box(&qr);
                Ok(())
            },
            || {
                black_box(a_f.col_piv_qr());
                Ok(())
            },
        )?;
        let cpqr = ColPivQr::factor_with_par(a.as_ref(), Par::Seq).map_err(|e| e.to_string())?;
        let f_cpqr = a_f.col_piv_qr();
        let f_perm = f_cpqr.P().arrays().0.to_vec();
        check_qr_gram(
            &format!("ColPivQr {m}x{p}"),
            &a,
            cpqr.r_factor(),
            f_cpqr.thin_R(),
            cpqr.pivot_order(),
            &f_perm,
        )?;
        rep.row(SweepRow {
            sweep: "aspect-ratio",
            label: &format!("ColPivQr {m}x{p}"),
            ls: &t_ls,
            other: &t_f,
            flops: Some(qr_flops),
            baseline: "faer 0.23.2",
            notes: "",
        });

        let (t_ls, t_f) = pair(
            1,
            samples,
            1,
            || {
                let svd = ThinSvd::factor_thin_with_par(a.as_ref(), Par::Seq)
                    .map_err(|e| e.to_string())?;
                black_box(&svd);
                Ok(())
            },
            || {
                let svd = a_f.thin_svd().map_err(|e| format!("{e:?}"))?;
                black_box(&svd);
                Ok(())
            },
        )?;
        timing_checks::thin_svd(a.as_ref(), &a_f, Par::Seq)?;
        rep.row(SweepRow {
            sweep: "aspect-ratio",
            label: &format!("ThinSvd {m}x{p}"),
            ls: &t_ls,
            other: &t_f,
            flops: None,
            baseline: "faer 0.23.2",
            notes: "",
        });

        let b = gen_dense(p, p, 745 + p as u64);
        let b_f = ls_to_faer(b.as_ref());
        let mut c_ls = Mat::<f64>::zeros(m, p);
        let mut c_f = faer::Mat::<f64>::zeros(m, p);
        let mut ws = Workspace::new();
        let (t_ls, t_f) = pair(
            1,
            samples,
            2,
            || {
                blas::gemm_into(
                    0.0,
                    c_ls.as_mut(),
                    1.0,
                    a.as_ref(),
                    b.as_ref(),
                    Par::Seq,
                    &mut ws,
                )
                .map_err(|e| e.to_string())?;
                black_box(&c_ls);
                Ok(())
            },
            || {
                faer_matmul::matmul(&mut c_f, Accum::Replace, &a_f, &b_f, 1.0, faer::Par::Seq);
                black_box(&c_f);
                Ok(())
            },
        )?;
        timing_checks::product(
            &format!("GEMM {m}x{p}x{p}"),
            c_ls.as_ref(),
            c_f.as_ref(),
            false,
        )?;
        rep.row(SweepRow {
            sweep: "aspect-ratio",
            label: &format!("GEMM ({m}x{p})*({p}x{p}) (reuse)"),
            ls: &t_ls,
            other: &t_f,
            flops: Some(2.0 * (m * p * p) as f64),
            baseline: "faer 0.23.2",
            notes: "",
        });
    }

    // Short-wide (100 x 500)
    {
        let (m, n) = (100usize, 500usize);
        let a = gen_dense(m, n, 760);
        let a_f = ls_to_faer(a.as_ref());
        let id: Vec<usize> = (0..n).collect();
        let qr_flops = 2.0 * (n * m * m) as f64 - (2.0 / 3.0) * (m * m * m) as f64;

        let (t_ls, t_f) = pair(
            1,
            samples,
            1,
            || {
                let qr = UnpivotedQr::factor_with_par(a.as_ref(), Par::Seq)
                    .map_err(|e| e.to_string())?;
                black_box(&qr);
                Ok(())
            },
            || {
                black_box(a_f.qr());
                Ok(())
            },
        )?;
        let uqr = UnpivotedQr::factor_with_par(a.as_ref(), Par::Seq).map_err(|e| e.to_string())?;
        check_qr_gram(
            "UnpivotedQr 100x500",
            &a,
            uqr.r_factor(),
            a_f.qr().thin_R(),
            &id,
            &id,
        )?;
        rep.row(SweepRow {
            sweep: "aspect-ratio",
            label: "UnpivotedQr 100x500",
            ls: &t_ls,
            other: &t_f,
            flops: Some(qr_flops),
            baseline: "faer 0.23.2",
            notes: "",
        });

        let (t_ls, t_f) = pair(
            1,
            samples,
            1,
            || {
                let svd = ThinSvd::factor_thin_with_par(a.as_ref(), Par::Seq)
                    .map_err(|e| e.to_string())?;
                black_box(&svd);
                Ok(())
            },
            || {
                let svd = a_f.thin_svd().map_err(|e| format!("{e:?}"))?;
                black_box(&svd);
                Ok(())
            },
        )?;
        timing_checks::thin_svd(a.as_ref(), &a_f, Par::Seq)?;
        rep.row(SweepRow {
            sweep: "aspect-ratio",
            label: "ThinSvd 100x500",
            ls: &t_ls,
            other: &t_f,
            flops: None,
            baseline: "faer 0.23.2",
            notes: "",
        });

        let b = gen_dense(n, m, 761);
        let b_f = ls_to_faer(b.as_ref());
        let mut c_ls = Mat::<f64>::zeros(m, m);
        let mut c_f = faer::Mat::<f64>::zeros(m, m);
        let mut ws = Workspace::new();
        let (t_ls, t_f) = pair(
            1,
            samples,
            2,
            || {
                blas::gemm_into(
                    0.0,
                    c_ls.as_mut(),
                    1.0,
                    a.as_ref(),
                    b.as_ref(),
                    Par::Seq,
                    &mut ws,
                )
                .map_err(|e| e.to_string())?;
                black_box(&c_ls);
                Ok(())
            },
            || {
                faer_matmul::matmul(&mut c_f, Accum::Replace, &a_f, &b_f, 1.0, faer::Par::Seq);
                black_box(&c_f);
                Ok(())
            },
        )?;
        timing_checks::product("GEMM 100x500x100", c_ls.as_ref(), c_f.as_ref(), false)?;
        rep.row(SweepRow {
            sweep: "aspect-ratio",
            label: "GEMM (100x500)*(500x100) (reuse)",
            ls: &t_ls,
            other: &t_f,
            flops: Some(2.0 * (m * n * m) as f64),
            baseline: "faer 0.23.2",
            notes: "",
        });
    }

    Ok(())
}

fn sweep_3d_poisson_sparse(rep: SweepReporter) -> Result<(), String> {
    rep.section("Sweep 3: 3D 7-pt Poisson Sparse Benchmark & 6-Stage Breakdown (1T)");
    faer::set_global_parallelism(faer::Par::Seq);

    let sides: &[usize] = if rep.smoke { &[10] } else { &[10, 16] };
    let samples = if rep.smoke { 4 } else { 6 };

    for &side in sides {
        let (csc_ls, csc_f) = build_grid_laplacian_3d(side, 0.01)?;
        let a = csc_ls.as_view();
        let n = a.ncols();
        let rhs1 = gen_col(n, 780 + side as u64);
        let b1 = rhs1.as_slice();
        let bf1 = col_to_faer_mat(b1);

        // Stage 1: ordering
        let ord = amd_order_csc(a).map_err(|e| e.to_string())?;
        let strict_ls = ord
            .estimated_lnz()
            .checked_sub(n)
            .ok_or("invalid 3D grid diagonal count")?;
        let natural = grid::check_fill(a, ord.perm(), ord.inv_perm(), strict_ls)?;
        let (ref_p, ref_ip, strict_ref) = grid::amd_with_fill(a)?;
        if grid::check_fill(a, &ref_p, &ref_ip, strict_ref)? != natural {
            return Err("inconsistent 3D natural fill".into());
        }
        let (t_ls, t_ref) = pair(
            1,
            samples,
            1,
            || {
                black_box(amd_order_csc(a).map_err(|e| e.to_string())?);
                Ok(())
            },
            || {
                black_box(grid::amd_with_fill(a)?);
                Ok(())
            },
        )?;
        rep.row(SweepRow {
            sweep: "poisson3d",
            label: &format!("3D Poisson n={side} (N={n}) [1/6 ordering]"),
            ls: &t_ls,
            other: &t_ref,
            flops: None,
            baseline: "amd+strict 0.2.2",
            notes: &format!("strict_ls={strict_ls};strict_amd={strict_ref};natural={natural}"),
        });

        // Stage 2: symbolic (LinearSpan strict_lnz_for_order vs faer factorize_symbolic_cholesky)
        let sym_f = factorize_symbolic_cholesky(
            csc_f.symbolic(),
            Side::Lower,
            SymmetricOrdering::Amd,
            Default::default(),
        )
        .map_err(|e| format!("faer 3D symbolic: {e:?}"))?;
        let (t_ls, t_f) = pair(
            1,
            samples,
            1,
            || {
                let lnz = strict_lnz_for_order(n, a.col_ptr(), a.row_idx(), ord.perm())
                    .map_err(|e| e.to_string())?;
                black_box(lnz);
                Ok(())
            },
            || {
                let s = factorize_symbolic_cholesky(
                    csc_f.symbolic(),
                    Side::Lower,
                    SymmetricOrdering::Amd,
                    Default::default(),
                )
                .map_err(|e| format!("{e:?}"))?;
                black_box(&s);
                Ok(())
            },
        )?;
        rep.row(SweepRow {
            sweep: "poisson3d",
            label: &format!("3D Poisson n={side} (N={n}) [2/6 symbolic]"),
            ls: &t_ls,
            other: &t_f,
            flops: None,
            baseline: "faer 0.23.2",
            notes: &format!("nnz_l_ls={};nnz_l_faer={}", strict_ls + n, sym_f.len_val()),
        });

        // Stage 3: numeric / full factor
        // LinearSpan's public SparseCholesky::factor runs ordering+symbolic+numeric together.
        // Report paired full-factor vs faer sp_cholesky AND faer numeric-only transparently.
        let chol = SparseCholesky::factor(&csc_ls).map_err(|e| e.to_string())?;
        let chol_f = csc_f
            .sp_cholesky(Side::Lower)
            .map_err(|e| format!("faer 3D sp_cholesky: {e:?}"))?;
        let ls_nnz = chol.nnz_l();
        let faer_nnz = sym_f.len_val();
        grid::check_residual(a, b1, &chol.solve(b1).map_err(|e| e.to_string())?, 1e-12)?;
        let xf_vec: Vec<f64> = {
            let s = chol_f.solve(&bf1);
            (0..n).map(|i| s[(i, 0)]).collect()
        };
        grid::check_residual(a, b1, &xf_vec, 1e-12)?;

        let (t_ls, t_f) = pair(
            1,
            samples,
            1,
            || {
                let f = SparseCholesky::factor(&csc_ls).map_err(|e| e.to_string())?;
                black_box(&f);
                Ok(())
            },
            || {
                let f = csc_f
                    .sp_cholesky(Side::Lower)
                    .map_err(|e| format!("{e:?}"))?;
                black_box(&f);
                Ok(())
            },
        )?;
        let nnz_note = format!("nnz_l_ls={ls_nnz};nnz_l_faer={faer_nnz}");
        rep.row(SweepRow {
            sweep: "poisson3d",
            label: &format!("3D Poisson n={side} (N={n}) [3/6 factor]"),
            ls: &t_ls,
            other: &t_f,
            flops: None,
            baseline: "faer 0.23.2",
            notes: &nnz_note,
        });

        let mut chol_refac = chol.clone();
        let mut ws_chol = Workspace::with_capacity_bytes(
            chol_refac
                .refactor_workspace_bytes()
                .map_err(|e| e.to_string())?,
        )
        .map_err(|e| e.to_string())?;
        let mut l_vals = vec![0.0_f64; faer_nnz];
        let mut mem = MemBuffer::new(
            sym_f.factorize_numeric_llt_scratch::<f64>(faer::Par::Seq, Default::default()),
        );
        let (t_ls_num, t_f_num) = pair(
            1,
            samples,
            1,
            || {
                chol_refac
                    .refactor_into(a, &mut ws_chol)
                    .map_err(|e| e.to_string())?;
                black_box(&chol_refac);
                Ok(())
            },
            || {
                let llt = sym_f
                    .factorize_numeric_llt(
                        &mut l_vals,
                        csc_f.as_ref(),
                        Side::Lower,
                        Default::default(),
                        faer::Par::Seq,
                        MemStack::new(&mut mem),
                        Default::default(),
                    )
                    .map_err(|e| format!("{e:?}"))?;
                black_box(&llt);
                Ok(())
            },
        )?;
        grid::check_residual(
            a,
            b1,
            &chol_refac.solve(b1).map_err(|e| e.to_string())?,
            1e-12,
        )?;
        rep.row(SweepRow {
            sweep: "poisson3d",
            label: &format!("3D Poisson n={side} (N={n}) [3b/6 numeric-only]"),
            ls: &t_ls_num,
            other: &t_f_num,
            flops: None,
            baseline: "faer 0.23.2",
            notes: &nnz_note,
        });

        // Stage 4: solve(1)
        let mut x1 = vec![0.0_f64; n];
        let mut work = vec![0.0_f64; n];
        let mut xf1 = bf1.clone();
        let inner_s1 = if side == 10 { 20 } else { 4 };
        let (t_ls, t_f) = pair(
            1,
            samples,
            inner_s1,
            || {
                chol.solve_into(b1, &mut x1, &mut work)
                    .map_err(|e| e.to_string())?;
                black_box(&x1);
                Ok(())
            },
            || {
                xf1.copy_from(&bf1);
                chol_f.solve_in_place(&mut xf1);
                black_box(&xf1);
                Ok(())
            },
        )?;
        grid::check_residual(a, b1, &x1, 1e-12)?;
        let xf1_vec: Vec<f64> = (0..n).map(|i| xf1[(i, 0)]).collect();
        grid::check_residual(a, b1, &xf1_vec, 1e-12)?;
        rep.row(SweepRow {
            sweep: "poisson3d",
            label: &format!("3D Poisson n={side} (N={n}) [4/6 solve(1)]"),
            ls: &t_ls,
            other: &t_f,
            flops: Some((4 * ls_nnz) as f64),
            baseline: "faer 0.23.2",
            notes: &nnz_note,
        });

        // Stage 5: solve(K=16)
        let k_rhs = 16usize;
        let rhs_cols: Vec<Vec<f64>> = (0..k_rhs)
            .map(|k| {
                gen_col(n, 790 + side as u64 * 32 + k as u64)
                    .as_slice()
                    .to_vec()
            })
            .collect();
        let b16_ls = Mat::from_fn(n, k_rhs, |i, j| rhs_cols[j][i]);
        let bf16 = faer::Mat::from_fn(n, k_rhs, |i, j| rhs_cols[j][i]);
        let mut x16_ls = Mat::zeros(n, k_rhs);
        let mut ws_solve16 = Workspace::with_capacity_bytes(
            chol.solve_mat_workspace_bytes(k_rhs)
                .map_err(|e| e.to_string())?,
        )
        .map_err(|e| e.to_string())?;
        let mut xf16 = bf16.clone();
        let inner_s16 = if side == 10 { 4 } else { 1 };
        let (t_ls, t_f) = pair(
            1,
            samples,
            inner_s16,
            || {
                chol.solve_mat_into(b16_ls.as_ref(), x16_ls.as_mut(), &mut ws_solve16)
                    .map_err(|e| e.to_string())?;
                black_box(&x16_ls);
                Ok(())
            },
            || {
                xf16.copy_from(&bf16);
                chol_f.solve_in_place(&mut xf16);
                black_box(&xf16);
                Ok(())
            },
        )?;
        for (k, rhs) in rhs_cols.iter().enumerate() {
            let sol_ls: Vec<f64> = (0..n).map(|i| x16_ls[(i, k)]).collect();
            grid::check_residual(a, rhs, &sol_ls, 1e-12)?;
            let col_f: Vec<f64> = (0..n).map(|i| xf16[(i, k)]).collect();
            grid::check_residual(a, rhs, &col_f, 1e-12)?;
        }
        rep.row(SweepRow {
            sweep: "poisson3d",
            label: &format!("3D Poisson n={side} (N={n}) [5/6 solve(K=16)]"),
            ls: &t_ls,
            other: &t_f,
            flops: Some((4 * ls_nnz * k_rhs) as f64),
            baseline: "faer 0.23.2",
            notes: &nnz_note,
        });

        // Stage 6: nnz(L) summary line
        if !rep.tsv {
            println!(
                "  [6/6 nnz(L)] 3D Poisson n={side} (N={n}, nnz(A)={}): LinearSpan nnz(L)={ls_nnz} (strict={strict_ls}), faer nnz(L)={faer_nnz}, natural strict={natural}",
                csc_ls.nnz()
            );
        }
    }
    Ok(())
}

fn check_bits_eq(label: &str, ls: &[f64], other: &[f64]) -> Result<(), String> {
    if ls.len() != other.len() {
        return Err(format!("{label}: length mismatch"));
    }
    for (i, (&a, &b)) in ls.iter().zip(other).enumerate() {
        if a.to_bits() != b.to_bits() {
            return Err(format!("{label}: 0-ULP mismatch at {i}: {a} vs {b}"));
        }
    }
    Ok(())
}

#[allow(
    clippy::assign_op_pattern,
    reason = "preserve left-then-right tree reduction order"
)]
fn ref_dot_f32(a: &[f32], b: &[f32]) -> f64 {
    if a.len() < 512 {
        let mut s = [0.0_f64; 4];
        let (ca, ra) = a.as_chunks::<4>();
        let (cb, rb) = b.as_chunks::<4>();
        for (x, y) in ca.iter().zip(cb) {
            s[0] += f64::from(x[0]) * f64::from(y[0]);
            s[1] += f64::from(x[1]) * f64::from(y[1]);
            s[2] += f64::from(x[2]) * f64::from(y[2]);
            s[3] += f64::from(x[3]) * f64::from(y[3]);
        }
        let mut rem = 0.0_f64;
        for (&x, &y) in ra.iter().zip(rb) {
            rem += f64::from(x) * f64::from(y);
        }
        return ((s[0] + s[1]) + (s[2] + s[3])) + rem;
    }
    let mut levels = [0.0_f64; usize::BITS as usize];
    let mut count = 0_usize;
    for (ba, bb) in a.chunks(512).zip(b.chunks(512)) {
        let mut s = [0.0_f64; 16];
        let (ca, ra) = ba.as_chunks::<16>();
        let (cb, rb) = bb.as_chunks::<16>();
        for (x, y) in ca.iter().zip(cb) {
            for i in 0..16 {
                s[i] += f64::from(x[i]) * f64::from(y[i]);
            }
        }
        for (i, (&x, &y)) in ra.iter().zip(rb).enumerate() {
            s[i] += f64::from(x) * f64::from(y);
        }
        let l0 = (s[0] + s[4]) + (s[8] + s[12]);
        let l1 = (s[1] + s[5]) + (s[9] + s[13]);
        let l2 = (s[2] + s[6]) + (s[10] + s[14]);
        let l3 = (s[3] + s[7]) + (s[11] + s[15]);
        let mut val = (l0 + l1) + (l2 + l3);
        let lvl = count.trailing_ones() as usize;
        for &left in &levels[..lvl] {
            val = left + val;
        }
        levels[lvl] = val;
        count += 1;
    }
    let mut rem = count;
    let mut out = levels[rem.trailing_zeros() as usize];
    rem &= rem - 1;
    while rem != 0 {
        out = levels[rem.trailing_zeros() as usize] + out;
        rem &= rem - 1;
    }
    out
}

fn ref_argmax_abs(x: &[f64]) -> Option<usize> {
    if x.is_empty() {
        return None;
    }
    let mut best_idx = 0_usize;
    let mut best_abs = -1.0_f64;
    for (i, &v) in x.iter().enumerate() {
        let a = v.abs();
        if a > best_abs {
            best_abs = a;
            best_idx = i;
        }
    }
    Some(best_idx)
}

fn sweep_short_blas1(rep: SweepReporter) -> Result<(), String> {
    rep.section("Sweep 4: Short-Slice BLAS-1 Dispatch & Crossover (1T, 0-ULP)");
    faer::set_global_parallelism(faer::Par::Seq);

    let sizes: &[usize] = if rep.smoke {
        &[3, 16, 64]
    } else {
        &[3, 7, 16, 32, 64, 2048]
    };

    for &n in sizes {
        let samples = if rep.smoke { 4 } else { 8 };
        let inner = if rep.smoke {
            if n <= 64 { 20_000 } else { 2_000 }
        } else if n <= 64 {
            100_000
        } else {
            10_000
        };

        let a_col = gen_col(n, 810 + n as u64);
        let b_col = gen_col(n, 820 + n as u64);
        let a = a_col.as_slice();
        let b = b_col.as_slice();
        let a_tiny: Vec<f64> = a.iter().map(|&v| v * 1e-6).collect();
        let af32: Vec<f32> = a.iter().map(|&v| v as f32).collect();
        let bf32: Vec<f32> = b.iter().map(|&v| v as f32).collect();

        let a_f = faer::Col::from_fn(n, |i| a[i]);
        let b_f = faer::Col::from_fn(n, |i| b[i]);
        let a_tiny_f = faer::Col::from_fn(n, |i| a_tiny[i]);
        let mut dst_ls = vec![0.0_f64; n];
        let mut dst_f = faer::Col::<f64>::zeros(n);

        // 1. vec_add_into
        let (t_ls, t_ref) = pair(
            1,
            samples,
            inner,
            || {
                blas::vec_add_into(black_box(&mut dst_ls), black_box(a), black_box(b))
                    .map_err(|e| e.to_string())?;
                black_box(&dst_ls);
                Ok(())
            },
            || {
                faer::zip!(&mut dst_f, &a_f, &b_f).for_each(|faer::unzip!(d, x, y)| *d = *x + *y);
                black_box(&dst_f);
                Ok(())
            },
        )?;
        let ref_slice: Vec<f64> = (0..n).map(|i| dst_f[i]).collect();
        check_bits_eq("short-blas1 vec_add_into", &dst_ls, &ref_slice)?;
        rep.row(SweepRow {
            sweep: "short-blas1",
            label: &format!("vec_add_into N={n}"),
            ls: &t_ls,
            other: &t_ref,
            flops: Some(n as f64),
            baseline: "faer 0.23.2",
            notes: "",
        });

        // 2. vec_add_in_place
        let mut y_ls = b.to_vec();
        let mut y_f = b_f.clone();
        let (t_ls, t_ref) = pair(
            1,
            samples,
            inner,
            || {
                blas::vec_add_in_place(black_box(&mut y_ls), black_box(&a_tiny))
                    .map_err(|e| e.to_string())?;
                black_box(&y_ls);
                Ok(())
            },
            || {
                faer::zip!(&mut y_f, &a_tiny_f).for_each(|faer::unzip!(y, x)| *y += *x);
                black_box(&y_f);
                Ok(())
            },
        )?;
        let mut chk_ls = b.to_vec();
        let mut chk_f = b_f.clone();
        blas::vec_add_in_place(&mut chk_ls, a).map_err(|e| e.to_string())?;
        faer::zip!(&mut chk_f, &a_f).for_each(|faer::unzip!(y, x)| *y += *x);
        let ref_slice: Vec<f64> = (0..n).map(|i| chk_f[i]).collect();
        check_bits_eq("short-blas1 vec_add_in_place", &chk_ls, &ref_slice)?;
        rep.row(SweepRow {
            sweep: "short-blas1",
            label: &format!("vec_add_in_place N={n}"),
            ls: &t_ls,
            other: &t_ref,
            flops: Some(n as f64),
            baseline: "faer 0.23.2",
            notes: "",
        });

        // 3. scale_into
        let alpha = -1.375_f64;
        let (t_ls, t_ref) = pair(
            1,
            samples,
            inner,
            || {
                blas::scale_into(black_box(&mut dst_ls), black_box(alpha), black_box(a))
                    .map_err(|e| e.to_string())?;
                black_box(&dst_ls);
                Ok(())
            },
            || {
                let s = black_box(alpha);
                faer::zip!(&mut dst_f, &a_f).for_each(|faer::unzip!(d, x)| *d = s * *x);
                black_box(&dst_f);
                Ok(())
            },
        )?;
        let ref_slice: Vec<f64> = (0..n).map(|i| dst_f[i]).collect();
        check_bits_eq("short-blas1 scale_into", &dst_ls, &ref_slice)?;
        rep.row(SweepRow {
            sweep: "short-blas1",
            label: &format!("scale_into N={n}"),
            ls: &t_ls,
            other: &t_ref,
            flops: Some(n as f64),
            baseline: "faer 0.23.2",
            notes: "",
        });

        // 4. hadamard_mul_into
        let (t_ls, t_ref) = pair(
            1,
            samples,
            inner,
            || {
                blas::hadamard_mul_into(black_box(&mut dst_ls), black_box(a), black_box(b))
                    .map_err(|e| e.to_string())?;
                black_box(&dst_ls);
                Ok(())
            },
            || {
                faer::zip!(&mut dst_f, &a_f, &b_f).for_each(|faer::unzip!(d, x, y)| *d = *x * *y);
                black_box(&dst_f);
                Ok(())
            },
        )?;
        let ref_slice: Vec<f64> = (0..n).map(|i| dst_f[i]).collect();
        check_bits_eq("short-blas1 hadamard_mul_into", &dst_ls, &ref_slice)?;
        rep.row(SweepRow {
            sweep: "short-blas1",
            label: &format!("hadamard_mul_into N={n}"),
            ls: &t_ls,
            other: &t_ref,
            flops: Some(n as f64),
            baseline: "faer 0.23.2",
            notes: "",
        });

        // 5. xpby
        let beta = 0.5_f64;
        y_ls.copy_from_slice(b);
        y_f.copy_from(&b_f);
        let (t_ls, t_ref) = pair(
            1,
            samples,
            inner,
            || {
                blas::xpby(black_box(a), black_box(beta), black_box(&mut y_ls))
                    .map_err(|e| e.to_string())?;
                black_box(&y_ls);
                Ok(())
            },
            || {
                let s = black_box(beta);
                faer::zip!(&mut y_f, &a_f).for_each(|faer::unzip!(y, x)| *y = s.mul_add(*y, *x));
                black_box(&y_f);
                Ok(())
            },
        )?;
        let mut chk_ls = b.to_vec();
        let mut chk_f = b_f.clone();
        blas::xpby(a, beta, &mut chk_ls).map_err(|e| e.to_string())?;
        faer::zip!(&mut chk_f, &a_f).for_each(|faer::unzip!(y, x)| *y = beta.mul_add(*y, *x));
        let ref_slice: Vec<f64> = (0..n).map(|i| chk_f[i]).collect();
        check_bits_eq("short-blas1 xpby", &chk_ls, &ref_slice)?;
        rep.row(SweepRow {
            sweep: "short-blas1",
            label: &format!("xpby N={n}"),
            ls: &t_ls,
            other: &t_ref,
            flops: Some((2 * n) as f64),
            baseline: "faer 0.23.2",
            notes: "",
        });

        // 6. widen_f32_to_f64
        let mut dst_ref = vec![0.0_f64; n];
        let (t_ls, t_ref) = pair(
            1,
            samples,
            inner,
            || {
                blas::widen_f32_to_f64(black_box(&af32), black_box(&mut dst_ls))
                    .map_err(|e| e.to_string())?;
                black_box(&dst_ls);
                Ok(())
            },
            || {
                for (d, &s) in black_box(&mut dst_ref).iter_mut().zip(black_box(&af32)) {
                    *d = f64::from(s);
                }
                black_box(&dst_ref);
                Ok(())
            },
        )?;
        check_bits_eq("short-blas1 widen_f32_to_f64", &dst_ls, &dst_ref)?;
        rep.row(SweepRow {
            sweep: "short-blas1",
            label: &format!("widen_f32_to_f64 N={n}"),
            ls: &t_ls,
            other: &t_ref,
            flops: Some(n as f64),
            baseline: "slice baseline",
            notes: "",
        });

        // 7. dot_f32
        let mut ls_dot = 0.0_f64;
        let mut ref_dot = 0.0_f64;
        let (t_ls, t_ref) = pair(
            1,
            samples,
            inner,
            || {
                ls_dot = black_box(
                    blas::dot_f32(black_box(&af32), black_box(&bf32)).map_err(|e| e.to_string())?,
                );
                Ok(())
            },
            || {
                ref_dot = black_box(ref_dot_f32(black_box(&af32), black_box(&bf32)));
                Ok(())
            },
        )?;
        if ls_dot.to_bits() != ref_dot.to_bits() {
            return Err(format!(
                "short-blas1 dot_f32 N={n}: 0-ULP mismatch {ls_dot} vs {ref_dot}"
            ));
        }
        rep.row(SweepRow {
            sweep: "short-blas1",
            label: &format!("dot_f32 N={n}"),
            ls: &t_ls,
            other: &t_ref,
            flops: Some((2 * n) as f64),
            baseline: "slice baseline",
            notes: "",
        });

        // 8. argmax_abs
        let mut ls_idx = None;
        let mut ref_idx = None;
        let (t_ls, t_ref) = pair(
            1,
            samples,
            inner,
            || {
                ls_idx = black_box(blas::argmax_abs(black_box(a)).map_err(|e| e.to_string())?);
                Ok(())
            },
            || {
                ref_idx = black_box(ref_argmax_abs(black_box(a)));
                Ok(())
            },
        )?;
        if ls_idx != ref_idx {
            return Err(format!(
                "short-blas1 argmax_abs N={n}: mismatch {ls_idx:?} vs {ref_idx:?}"
            ));
        }
        rep.row(SweepRow {
            sweep: "short-blas1",
            label: &format!("argmax_abs N={n}"),
            ls: &t_ls,
            other: &t_ref,
            flops: Some(n as f64),
            baseline: "slice baseline",
            notes: "",
        });
    }
    Ok(())
}

fn bench_pow2_tile_pair<T: Float>(
    rep: SweepReporter,
    label: &str,
    (m, n, panel_rows, samples, inner): (usize, usize, usize, usize, usize),
    (tbl_pow2, ld_pow2): (&[T], usize),
    (tbl_odd, ld_odd): (&[T], usize),
    op: impl Fn(MatRef<'_, T>, MatMut<'_, f64>) -> linearspan::Result<()>,
) -> Result<(), String> {
    let rs = blas::l1d_tile_row_stride(n);
    let (mut dst_pow2, mut dst_odd) = (vec![0.0_f64; m * rs], vec![0.0_f64; m * rs]);
    let (t_pow2, t_odd) = pair(
        1,
        samples,
        inner,
        || {
            for r0 in (0..panel_rows).step_by(m) {
                let s = MatRef::from_strided_slice(black_box(&tbl_pow2[r0..]), m, n, 1, ld_pow2)
                    .map_err(|e| e.to_string())?;
                let d = MatMut::from_strided_slice_mut(black_box(&mut dst_pow2), m, n, rs, 1)
                    .map_err(|e| e.to_string())?;
                op(s, d).map_err(|e| e.to_string())?;
            }
            black_box(&dst_pow2);
            Ok(())
        },
        || {
            for r0 in (0..panel_rows).step_by(m) {
                let s = MatRef::from_strided_slice(black_box(&tbl_odd[r0..]), m, n, 1, ld_odd)
                    .map_err(|e| e.to_string())?;
                let d = MatMut::from_strided_slice_mut(black_box(&mut dst_odd), m, n, rs, 1)
                    .map_err(|e| e.to_string())?;
                op(s, d).map_err(|e| e.to_string())?;
            }
            black_box(&dst_odd);
            Ok(())
        },
    )?;
    check_bits_eq(label, &dst_pow2, &dst_odd)?;
    rep.row(SweepRow {
        sweep: "tile-transpose",
        label,
        ls: &t_pow2,
        other: &t_odd,
        flops: None,
        baseline: "ld=65537",
        notes: &format!("pow2/odd={:.3}x", t_pow2.median_ns / t_odd.median_ns),
    });
    Ok(())
}

fn bench_tile_vs_scalar<T: Float>(
    rep: SweepReporter,
    label: &str,
    (m, n, samples, inner): (usize, usize, usize, usize),
    (src, s_rs, s_cs): (&[T], usize, usize),
    (d_rs, d_cs, d_len): (usize, usize, usize),
    op: impl Fn(MatRef<'_, T>, MatMut<'_, f64>) -> linearspan::Result<()>,
) -> Result<(), String> {
    let (mut dst_ls, mut dst_ref) = (vec![0.0_f64; d_len], vec![0.0_f64; d_len]);
    let (t_ls, t_ref) = pair(
        1,
        samples,
        inner,
        || {
            let s = MatRef::from_strided_slice(black_box(src), m, n, s_rs, s_cs)
                .map_err(|e| e.to_string())?;
            let d = MatMut::from_strided_slice_mut(black_box(&mut dst_ls), m, n, d_rs, d_cs)
                .map_err(|e| e.to_string())?;
            op(s, d).map_err(|e| e.to_string())?;
            black_box(&dst_ls);
            Ok(())
        },
        || {
            let (s, d) = (black_box(src), black_box(&mut dst_ref));
            for r in 0..m {
                for c in 0..n {
                    d[r * d_rs + c * d_cs] = s[r * s_rs + c * s_cs].to_f64();
                }
            }
            black_box(d);
            Ok(())
        },
    )?;
    check_bits_eq(label, &dst_ls, &dst_ref)?;
    rep.row(SweepRow {
        sweep: "tile-transpose",
        label,
        ls: &t_ls,
        other: &t_ref,
        flops: None,
        baseline: "scalar loop",
        notes: "",
    });
    Ok(())
}

fn sweep_micro_tile_transpose(rep: SweepReporter) -> Result<(), String> {
    rep.section("Sweep 5: Micro-Tile Transposes & Pow2 Stride Resilience (1T, 0-ULP)");
    faer::set_global_parallelism(faer::Par::Seq);

    let shapes: &[(usize, usize)] = if rep.smoke {
        &[(8, 8), (16, 8), (8, 32)]
    } else {
        &[(8, 8), (16, 8), (8, 32), (64, 64)]
    };
    let samples = if rep.smoke { 4 } else { 8 };

    for &(m, n) in shapes {
        let inner = if rep.smoke {
            if m * n <= 256 { 4_000 } else { 500 }
        } else if m * n <= 256 {
            25_000
        } else {
            2_500
        };
        let rs = blas::l1d_tile_row_stride(n);
        let src64_mat = gen_dense(m, n, 850 + (m * 31 + n) as u64);
        let src64 = src64_mat
            .try_as_col_major_slice()
            .ok_or("expected packed col-major f64")?;
        let src32: Vec<f32> = src64.iter().map(|&v| v as f32).collect();

        bench_tile_vs_scalar(
            rep,
            &format!("transpose_tile_col_to_row f64 {m}x{n}"),
            (m, n, samples, inner),
            (src64, 1, m),
            (rs, 1, m * rs),
            blas::transpose_tile_col_to_row,
        )?;
        bench_tile_vs_scalar(
            rep,
            &format!("transpose_tile_col_to_row_widen {m}x{n}"),
            (m, n, samples, inner),
            (&src32, 1, m),
            (rs, 1, m * rs),
            blas::transpose_tile_col_to_row_widening,
        )?;
        bench_tile_vs_scalar(
            rep,
            &format!("transpose_tile_row_to_col_widen {m}x{n}"),
            (m, n, samples, inner),
            (&src32, n, 1),
            (1, m, m * n),
            blas::transpose_tile_row_to_col_widening,
        )?;
    }

    let pow2_shapes: &[(usize, usize)] = if rep.smoke {
        &[(8, 32)]
    } else {
        &[(16, 8), (8, 32)]
    };
    let (ld_pow2, ld_odd, max_cols) = (65_536_usize, 65_537_usize, 32_usize);
    let panel_rows = if rep.smoke { 128_usize } else { 512_usize };
    let (mut t64_p, mut t64_o) = (
        vec![0.0_f64; ld_pow2 * max_cols],
        vec![0.0_f64; ld_odd * max_cols],
    );
    let (mut t32_p, mut t32_o) = (
        vec![0.0_f32; ld_pow2 * max_cols],
        vec![0.0_f32; ld_odd * max_cols],
    );
    for c in 0..max_cols {
        for r in 0..panel_rows {
            let v = ((r * 13 + c * 7) as f64) * 0.125 - 3.0;
            (t64_p[r + c * ld_pow2], t64_o[r + c * ld_odd]) = (v, v);
            (t32_p[r + c * ld_pow2], t32_o[r + c * ld_odd]) = (v as f32, v as f32);
        }
    }
    let inner_p = if rep.smoke { 40 } else { 150 };
    for &(m, n) in pow2_shapes {
        bench_pow2_tile_pair(
            rep,
            &format!("col_to_row f64 {m}x{n} ld=65536 vs 65537"),
            (m, n, panel_rows, samples, inner_p),
            (&t64_p, ld_pow2),
            (&t64_o, ld_odd),
            blas::transpose_tile_col_to_row,
        )?;
        bench_pow2_tile_pair(
            rep,
            &format!("col_to_row_widen {m}x{n} ld=65536 vs 65537"),
            (m, n, panel_rows, samples, inner_p),
            (&t32_p, ld_pow2),
            (&t32_o, ld_odd),
            blas::transpose_tile_col_to_row_widening,
        )?;
    }
    Ok(())
}

pub(crate) fn run(tsv: bool, smoke: bool) -> Result<(), String> {
    let rep = SweepReporter { tsv, smoke };
    if tsv {
        println!("{SWEEP_HEADER}");
    } else {
        println!(
            "LinearSpan High-Signal Sweeps (median, min, GFLOP/s, ref/ls ratio > 1 favors LinearSpan)"
        );
    }
    sweep_tiny_and_boundaries(rep)?;
    sweep_layouts_and_aspect_ratios(rep)?;
    sweep_3d_poisson_sparse(rep)?;
    sweep_short_blas1(rep)?;
    sweep_micro_tile_transpose(rep)
}
