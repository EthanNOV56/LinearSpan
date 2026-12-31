//! Benchmark and differential oracle CLI harness for LinearSpan.
//!
//! Usage:
//! - `cargo run --release -p linearspan-bench` (or `--smoke`): quick smoke check (< 1s)
//! - `cargo run --release -p linearspan-bench -- --oracles`: full NIST StRD, `faer 0.23` and AMD oracle suite
//! - `cargo run --release -p linearspan-bench -- --scipy`: independent NumPy/SciPy oracles
//! - `cargo run --release -p linearspan-bench -- --bench-small`: small-batch timings only
//! - `cargo run --release -p linearspan-bench -- --bench`: full four-regime `--release` benchmark suite
//! - `--bench-tsv` / `--bench-small-tsv`: validated timings with per-sample nanoseconds
//! - `--provenance-json`: print OSS-clean runtime hardware and git provenance as JSON
//! - `cargo run --release -p linearspan-bench -- --all`: run both `--oracles` and `--bench`

#![forbid(unsafe_code)]

mod api_coverage;
mod batch_qr;
mod bench;
mod data;
mod ecosystem;
mod fft_bench;
mod grid_reference;
mod hp_reference;
mod icache_bench;
mod micro;
mod nist;
mod oracles;
mod ordering;
mod pipeline_bench;
mod provenance;
mod qr_cases;
mod scipy;
mod sparse_bench;
mod sweeps;
mod timing;
mod timing_checks;
mod v014_bench;
mod validated_bench;
mod vml_bench;
mod wave3_bench;
mod wave4_bench;

use std::env;
use std::process::ExitCode;

#[allow(
    clippy::print_stdout,
    clippy::print_stderr,
    reason = "CLI benchmark harness writes human-readable diagnostics to stdout/stderr"
)]
fn run_smoke() -> Result<bool, String> {
    println!("=== LinearSpan Smoke Check ===");
    let a = [3.0_f64, -4.0];
    let b = [4.0_f64, 3.0];
    let norm = linearspan::l2_norm(&a);
    let dp = linearspan::blas::dot(&a, &b).map_err(|e| format!("dot failed: {e}"))?;
    let sanity_ok = norm == 5.0 && dp == 0.0;
    let status = if sanity_ok { "PASS" } else { "FAIL" };
    println!("  [{status}] Core/BLAS sanity: l2_norm={norm}, dot={dp}");
    let nist_ok = nist::run_nist_smoke()?;
    let faer_ok = oracles::run_faer_smoke()?;
    Ok(sanity_ok && nist_ok && faer_ok)
}

#[allow(
    clippy::print_stdout,
    clippy::print_stderr,
    reason = "CLI benchmark harness writes human-readable diagnostics to stdout/stderr"
)]
fn run_oracles() -> Result<bool, String> {
    let nist_reports = nist::run_nist_suite()?;
    let faer_reports = oracles::run_faer_oracle_suite()?;
    let cov_reports = api_coverage::run_oracles()?;
    let ordering_checked = ordering::verify()?;
    let nist_pass = nist_reports.iter().filter(|r| r.passed).count();
    let faer_pass = faer_reports.iter().filter(|r| r.passed).count();
    let cov_pass = cov_reports.iter().filter(|r| r.passed).count();
    println!("=== Full Public Numerical API Differential Oracles ===");
    for r in &cov_reports {
        println!(
            "{:<42} {:>6}  {} (max={:.2e}, tol={:.0e})",
            r.name,
            if r.passed { "PASS" } else { "FAIL" },
            r.metric,
            r.max_err,
            r.tol
        );
    }
    let all_ok = nist_pass == nist_reports.len()
        && faer_pass == faer_reports.len()
        && cov_pass == cov_reports.len();
    println!(
        "\nOracle Summary: NIST StRD {nist_pass}/{}, faer 0.23 differential {faer_pass}/{}, API coverage {cov_pass}/{}, AMD 0.2.2 {ordering_checked} patterns -> {}",
        nist_reports.len(),
        faer_reports.len(),
        cov_reports.len(),
        if all_ok { "ALL PASS" } else { "FAILED" }
    );
    Ok(all_ok)
}

#[allow(
    clippy::print_stdout,
    clippy::print_stderr,
    reason = "CLI benchmark harness writes human-readable diagnostics to stdout/stderr"
)]
fn print_usage() {
    println!(
        "Usage: linearspan-bench [--smoke | --oracles | --scipy | --bench[-tsv] | --bench-small[-tsv] | --bench-v014[-tsv] | --bench-wave3[-tsv] | --bench-wave4[-tsv] | --bench-pipelines[-tsv] | --bench-icache[-tsv] | --bench-validated[-tsv] | --bench-fft[-tsv] | --bench-vml[-tsv] | --bench-micro[-tsv] | --bench-coverage[-tsv] | --sweeps[-tsv|-smoke] | --provenance-json | --all | --help]"
    );
    println!("  (default / --smoke) : Fast core + NIST + faer smoke verification");
    println!(
        "  --oracles           : Full 6-dataset NIST StRD + 13 faer 0.23 checks + AMD symbolic fill"
    );
    println!(
        "  --scipy             : Independent differential checks (python3 with NumPy and SciPy)"
    );
    println!("  --bench-small       : Small-batch timing comparison vs faer 0.23");
    println!("  --bench             : Full timings with faer, AMD and native references");
    println!(
        "  --bench-tsv / --bench-small-tsv : Paired timings, reference versions and raw samples"
    );
    println!("  --bench-v014[-tsv]  : Regime 5 extended v0.1.4 BLAS/dense/sparse benchmarks");
    println!("  --bench-wave3[-tsv] : Wave 3 triangular GEMMT & symmetric-lower EFT benchmarks");
    println!("  --bench-wave4[-tsv] : Wave 4 reusable Cholesky Woodbury benchmarks");
    println!(
        "  --bench-pipelines[-tsv] : Wave 6b pure-LA multi-operator composition pipeline benchmarks"
    );
    println!(
        "  --bench-icache[-tsv]    : Issue #53 interleaved 5-kernel cold-iCache benchmark (Regime 10)"
    );
    println!(
        "  --bench-validated[-tsv] : Wave 8 (#51) ValidatedMatRef repeated gemv/gram_xtwx benchmarks"
    );
    println!("  --bench-fft[-tsv]   : Wave 5 FFT, RFFT, and DCT-II/III paired benchmarks");
    println!("  --bench-vml[-tsv]   : Wave 6 VML (exp, expm1, ln, log1p, sqrt) paired benchmarks");
    println!(
        "  --bench-micro[-tsv] : Issues #59/#60/#61 finite-validation, short BLAS-1 & tile-transpose micro-benchmarks"
    );
    println!(
        "  --sweeps[-tsv|-smoke] : Tiny/boundary, all-8 layout, rectangular & 3D Poisson sweeps (GFLOP/s)"
    );
    println!("  --provenance-json   : Print OSS-clean runtime hardware & git provenance JSON");
    println!("  --all               : Run --oracles followed by --bench");
}

#[allow(
    clippy::print_stdout,
    clippy::print_stderr,
    reason = "CLI benchmark harness writes human-readable diagnostics to stdout/stderr"
)]
fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.len() > 1 {
        eprintln!("Select one mode per invocation.");
        print_usage();
        return ExitCode::FAILURE;
    }
    let mode = args.first().map(String::as_str).unwrap_or("--smoke");

    // Fail before the first timing or TSV header, including when the
    // Python driver was given a renamed development binary.
    if cfg!(debug_assertions)
        && matches!(
            mode,
            "--bench"
                | "--bench-tsv"
                | "--bench-small"
                | "--bench-small-tsv"
                | "--bench-v014"
                | "--bench-v014-tsv"
                | "--bench-wave3"
                | "--bench-wave3-tsv"
                | "--bench-wave4"
                | "--bench-wave4-tsv"
                | "--bench-pipelines"
                | "--bench-pipelines-tsv"
                | "--bench-icache"
                | "--bench-icache-tsv"
                | "--bench-validated"
                | "--bench-validated-tsv"
                | "--bench-fft"
                | "--bench-fft-tsv"
                | "--bench-vml"
                | "--bench-vml-tsv"
                | "--bench-micro"
                | "--bench-micro-tsv"
                | "--bench-coverage"
                | "--bench-coverage-tsv"
                | "--sweeps"
                | "--sweeps-tsv"
                | "--sweeps-smoke"
                | "--ecosystem-worker"
                | "--all"
        )
    {
        eprintln!(
            "Timing disabled with debug assertions. Build with cargo build --release -p linearspan-bench."
        );
        return ExitCode::FAILURE;
    }

    let outcome = match mode {
        "--help" | "-h" => {
            print_usage();
            Ok(true)
        }
        "--provenance-json" => {
            println!("{}", provenance::Provenance::collect().to_json());
            Ok(true)
        }
        "--smoke" => run_smoke(),
        "--oracles" => {
            provenance::Provenance::collect().print_comment_header();
            run_oracles()
        }
        "--scipy" => {
            provenance::Provenance::collect().print_comment_header();
            scipy::run()
        }
        "--ecosystem-worker" => ecosystem::worker().map(|()| true),
        "--bench-small" | "--bench-small-tsv" => {
            let tsv = mode.ends_with("-tsv");
            if tsv {
                provenance::Provenance::collect().print_comment_header();
            }
            bench::run_suite(true, tsv).map(|()| true)
        }
        "--bench" | "--bench-tsv" => {
            let tsv = mode.ends_with("-tsv");
            if tsv {
                provenance::Provenance::collect().print_comment_header();
            }
            bench::run_suite(false, tsv).map(|()| true)
        }
        "--bench-v014" | "--bench-v014-tsv" => {
            let tsv = mode.ends_with("-tsv");
            if tsv {
                provenance::Provenance::collect().print_comment_header();
            }
            bench::run_v014(tsv).map(|()| true)
        }
        "--bench-wave3" | "--bench-wave3-tsv" => {
            let tsv = mode.ends_with("-tsv");
            if tsv {
                provenance::Provenance::collect().print_comment_header();
            }
            wave3_bench::run(tsv).map(|()| true)
        }
        "--bench-wave4" | "--bench-wave4-tsv" => {
            let tsv = mode.ends_with("-tsv");
            if tsv {
                provenance::Provenance::collect().print_comment_header();
            }
            wave4_bench::run(tsv).map(|()| true)
        }
        "--bench-pipelines" | "--bench-pipelines-tsv" => {
            let tsv = mode.ends_with("-tsv");
            if tsv {
                provenance::Provenance::collect().print_comment_header();
            }
            pipeline_bench::run(tsv).map(|()| true)
        }
        "--bench-icache" | "--bench-icache-tsv" => {
            let tsv = mode.ends_with("-tsv");
            if tsv {
                provenance::Provenance::collect().print_comment_header();
            }
            icache_bench::run(tsv).map(|()| true)
        }
        "--bench-validated" | "--bench-validated-tsv" => {
            let tsv = mode.ends_with("-tsv");
            if tsv {
                provenance::Provenance::collect().print_comment_header();
            }
            validated_bench::run(tsv).map(|()| true)
        }
        "--bench-fft" | "--bench-fft-tsv" => {
            let tsv = mode.ends_with("-tsv");
            if tsv {
                provenance::Provenance::collect().print_comment_header();
            }
            fft_bench::run(tsv).map(|()| true)
        }
        "--bench-vml" | "--bench-vml-tsv" => {
            let tsv = mode.ends_with("-tsv");
            if tsv {
                provenance::Provenance::collect().print_comment_header();
            }
            vml_bench::run(tsv).map(|()| true)
        }
        "--bench-micro" | "--bench-micro-tsv" => {
            let tsv = mode.ends_with("-tsv");
            if tsv {
                provenance::Provenance::collect().print_comment_header();
            }
            micro::run(tsv).map(|()| true)
        }
        "--bench-coverage" | "--bench-coverage-tsv" => {
            let tsv = mode.ends_with("-tsv");
            if tsv {
                provenance::Provenance::collect().print_comment_header();
            }
            bench::run_coverage(tsv).map(|()| true)
        }
        "--sweeps" | "--sweeps-tsv" => {
            let tsv = mode.ends_with("-tsv");
            if tsv {
                provenance::Provenance::collect().print_comment_header();
            }
            sweeps::run(tsv, false).map(|()| true)
        }
        "--sweeps-smoke" => sweeps::run(false, true).map(|()| true),
        "--all" => {
            provenance::Provenance::collect().print_comment_header();
            match run_oracles() {
                Ok(true) => bench::run_suite(false, false).map(|()| true),
                Ok(false) => Ok(false),
                Err(err) => Err(err),
            }
        }
        other => {
            eprintln!("Unknown argument: {other}");
            print_usage();
            return ExitCode::FAILURE;
        }
    };

    match outcome {
        Ok(true) => ExitCode::SUCCESS,
        Ok(false) => {
            eprintln!("linearspan-bench: one or more verification checks failed");
            ExitCode::FAILURE
        }
        Err(err) => {
            eprintln!("linearspan-bench error: {err}");
            ExitCode::FAILURE
        }
    }
}
