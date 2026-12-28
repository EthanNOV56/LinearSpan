//! Wave 8 (`#51`) pre-validated matrix handle benchmarks (`--bench-validated` /
//! `--bench-validated-tsv`) comparing `ValidatedMatRef::{gemv_into, gram_xtwx_into}` against
//! top-level `blas::{gemv_into, gram_xtwx_into}` on identical pre-validated inputs across L2
//! and L3/DRAM shapes in both `ColMajor` and `RowMajor` layouts, with out-of-timer `0`-ULP
//! bitwise validation and canonical 17-column TSV telemetry.

#![allow(
    clippy::print_stdout,
    reason = "CLI benchmark harness emits human-readable timing tables and TSV rows to stdout"
)]

use std::hint::black_box;

use linearspan::{Mat, Par, ValidatedMatRef, Workspace, blas};

use crate::bench::fmt_time;
use crate::data::{gen_col, gen_dense, gen_dense_row_major};
use crate::timing::{Timing, pair};

const VALIDATED_TSV_HEADER: &str = concat!(
    "suite\tregime\tthreads_requested\tworkload\tcomparable\tls_median_ns\tls_min_ns\t",
    "baseline_median_ns\tbaseline_min_ns\tbaseline\trole\tbaseline_version\tvalidation\t",
    "warmup_samples\tinner_iters\tls_elapsed_ns\tbaseline_elapsed_ns"
);

#[derive(Clone, Copy)]
struct ValidatedReporter {
    tsv: bool,
}

impl ValidatedReporter {
    fn section(self, title: &str) {
        if self.tsv {
            return;
        }
        println!("\n=== {title} ===");
        println!(
            "{:<54} | {:<35} | {:<35} | {:>7} | Baseline",
            "Workload", "validated med (min) GF/s", "unvalidated med (min) GF/s", "raw/val"
        );
        println!("{}", "-".repeat(158));
    }

    fn row(self, label: &str, val_t: &Timing, raw_t: &Timing, flops: f64) {
        if self.tsv {
            println!(
                "validated\t12\t1\t{label}\ttrue\t{}\t{}\t{}\t{}\tlinearspan-unvalidated\trequired\t{}\tpass\t{}\t{}\t{}\t{}",
                val_t.median_ns,
                val_t.min_ns,
                raw_t.median_ns,
                raw_t.min_ns,
                env!("CARGO_PKG_VERSION"),
                raw_t.warmups,
                raw_t.inner,
                val_t.raw(),
                raw_t.raw(),
            );
            return;
        }
        let gflops = |t: &Timing| format!("{:6.2} GF/s", flops / t.median_ns);
        println!(
            "{:<54} | {:>10} ({:>10}) {:>11} | {:>10} ({:>10}) {:>11} | {:>6.2}x | linearspan-unvalidated",
            label,
            fmt_time(val_t.median_ns),
            fmt_time(val_t.min_ns),
            gflops(val_t),
            fmt_time(raw_t.median_ns),
            fmt_time(raw_t.min_ns),
            gflops(raw_t),
            raw_t.median_ns / val_t.median_ns,
        );
    }
}

fn check_bits_vec(label: &str, got: &[f64], want: &[f64]) -> Result<(), String> {
    if got.len() != want.len() {
        return Err(format!("{label}: length mismatch"));
    }
    for (i, (&a, &b)) in got.iter().zip(want).enumerate() {
        if a.to_bits() != b.to_bits() {
            return Err(format!("{label}[{i}]: bit mismatch ({a:?} vs {b:?})"));
        }
    }
    Ok(())
}

fn check_bits_mat(label: &str, got: &Mat<f64>, want: &Mat<f64>) -> Result<(), String> {
    if got.shape() != want.shape() {
        return Err(format!("{label}: shape mismatch"));
    }
    for j in 0..got.ncols() {
        for i in 0..got.nrows() {
            if got[(i, j)].to_bits() != want[(i, j)].to_bits() {
                return Err(format!(
                    "{label}[({i},{j})]: bit mismatch ({:?} vs {:?})",
                    got[(i, j)],
                    want[(i, j)]
                ));
            }
        }
    }
    Ok(())
}

fn bench_gemv_repeated(
    rep: ValidatedReporter,
    m: usize,
    n: usize,
    row_major: bool,
    inner: usize,
    seed: u64,
) -> Result<(), String> {
    const REPS: usize = 100;
    let layout = if row_major { "RowMajor" } else { "ColMajor" };
    let mat = if row_major {
        gen_dense_row_major(m, n, seed)
    } else {
        gen_dense(m, n, seed)
    };
    let a_val = ValidatedMatRef::new(mat.as_ref()).map_err(|e| e.to_string())?;
    let x = gen_col(n, seed + 1);
    let xs = x.as_slice();
    let mut y_val = vec![0.0_f64; m];
    let mut y_raw = vec![0.0_f64; m];

    a_val
        .gemv_into(0.0, &mut y_val, 1.0, xs)
        .map_err(|e| e.to_string())?;
    blas::gemv_into(0.0, &mut y_raw, 1.0, mat.as_ref(), xs).map_err(|e| e.to_string())?;
    check_bits_vec(&format!("gemv {m}x{n} {layout}"), &y_val, &y_raw)?;

    let (t_val, t_raw) = pair(
        2,
        8,
        inner,
        || {
            for _ in 0..REPS {
                a_val
                    .gemv_into(0.0, &mut y_val, 1.0, black_box(xs))
                    .map_err(|e| e.to_string())?;
            }
            black_box(&y_val);
            Ok(())
        },
        || {
            for _ in 0..REPS {
                blas::gemv_into(0.0, &mut y_raw, 1.0, black_box(mat.as_ref()), black_box(xs))
                    .map_err(|e| e.to_string())?;
            }
            black_box(&y_raw);
            Ok(())
        },
    )?;
    let flops = 2.0 * (m as f64) * (n as f64) * (REPS as f64);
    rep.row(
        &format!("gemv_into x{REPS} {m}x{n} ({layout})"),
        &t_val,
        &t_raw,
        flops,
    );
    Ok(())
}

fn bench_gram_xtwx(
    rep: ValidatedReporter,
    m: usize,
    n: usize,
    row_major: bool,
    seed: u64,
) -> Result<(), String> {
    let layout = if row_major { "RowMajor" } else { "ColMajor" };
    let mat = if row_major {
        gen_dense_row_major(m, n, seed)
    } else {
        gen_dense(m, n, seed)
    };
    let a_val = ValidatedMatRef::new(mat.as_ref()).map_err(|e| e.to_string())?;
    let weights: Vec<f64> = (0..m)
        .map(|i| 0.5 + 0.05 * ((i * 11 + 3) % 23) as f64)
        .collect();
    let mut g_val = Mat::zeros(n, n);
    let mut g_raw = Mat::zeros(n, n);
    let mut ws_val = Workspace::new();
    let mut ws_raw = Workspace::new();

    a_val
        .gram_xtwx_into(g_val.as_mut(), &weights, Par::Seq, &mut ws_val)
        .map_err(|e| e.to_string())?;
    blas::gram_xtwx_into(
        g_raw.as_mut(),
        mat.as_ref(),
        &weights,
        Par::Seq,
        &mut ws_raw,
    )
    .map_err(|e| e.to_string())?;
    check_bits_mat(&format!("gram_xtwx {m}x{n} {layout}"), &g_val, &g_raw)?;

    let (t_val, t_raw) = pair(
        2,
        8,
        1,
        || {
            a_val
                .gram_xtwx_into(g_val.as_mut(), black_box(&weights), Par::Seq, &mut ws_val)
                .map_err(|e| e.to_string())?;
            black_box(&g_val);
            Ok(())
        },
        || {
            blas::gram_xtwx_into(
                g_raw.as_mut(),
                black_box(mat.as_ref()),
                black_box(&weights),
                Par::Seq,
                &mut ws_raw,
            )
            .map_err(|e| e.to_string())?;
            black_box(&g_raw);
            Ok(())
        },
    )?;
    let flops = 2.0 * (m as f64) * (n as f64) * (n as f64);
    rep.row(
        &format!("gram_xtwx_into {m}x{n} ({layout})"),
        &t_val,
        &t_raw,
        flops,
    );
    Ok(())
}

pub(crate) fn run(tsv: bool) -> Result<(), String> {
    if tsv {
        println!("{VALIDATED_TSV_HEADER}");
    } else {
        println!(
            "Unvalidated median divided by ValidatedMatRef median. Ratios over 1 favor ValidatedMatRef."
        );
    }
    let rep = ValidatedReporter { tsv };

    rep.section("Wave 8 (#51): ValidatedMatRef::gemv_into vs blas::gemv_into (100x repeated)");
    for (m, n, inner, seed) in [
        (256_usize, 256_usize, 4_usize, 8101_u64),
        (2048, 512, 1, 8111),
        (50_000, 20, 1, 8121),
    ] {
        bench_gemv_repeated(rep, m, n, false, inner, seed)?;
        bench_gemv_repeated(rep, m, n, true, inner, seed + 5)?;
    }

    rep.section("Wave 8 (#51): ValidatedMatRef::gram_xtwx_into vs blas::gram_xtwx_into");
    bench_gram_xtwx(rep, 50_000, 20, false, 8131)?;
    bench_gram_xtwx(rep, 50_000, 20, true, 8136)?;

    Ok(())
}
