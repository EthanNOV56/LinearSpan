//! Paired micro-benchmark suite (`--bench-micro` / `--bench-micro-tsv`, 1T)
//! covering `#59` finite-slice validation, `#60` short-slice BLAS-1 (`len <= 32`),
//! and `#61` strided matrix tile transposes (`f32`, `f64`, widening) with
//! out-of-timer validation and canonical 17-column TSV telemetry.

#![forbid(unsafe_code)]
#![allow(
    clippy::print_stdout,
    reason = "CLI micro-benchmark harness prints banners and TSV headers to stdout"
)]

mod short_blas1;
mod tile;
mod validate;

const MICRO_TSV_HEADER: &str = concat!(
    "suite\tregime\tthreads_requested\tworkload\tcomparable\tls_median_ns\tls_min_ns\t",
    "baseline_median_ns\tbaseline_min_ns\tbaseline\trole\tbaseline_version\tvalidation\t",
    "warmup_samples\tinner_iters\tls_elapsed_ns\tbaseline_elapsed_ns"
);

pub(crate) fn run(tsv: bool) -> Result<(), String> {
    if tsv {
        println!("{MICRO_TSV_HEADER}");
    } else {
        println!(
            "LinearSpan Micro-Benchmark Suite (#59 finite validation, #60 short BLAS-1, #61 tile transpose; 1T)"
        );
    }
    validate::run(tsv)?;
    short_blas1::run(tsv)?;
    tile::run(tsv)
}
