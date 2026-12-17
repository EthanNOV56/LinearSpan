//! Benchmark and differential oracle CLI harness for LinearSpan.

#![forbid(unsafe_code)]

use std::process::ExitCode;

#[allow(
    clippy::print_stdout,
    clippy::print_stderr,
    reason = "CLI benchmark harness writes human-readable diagnostics to stdout/stderr"
)]
fn main() -> ExitCode {
    let a = [3.0_f64, -4.0];
    let b = [4.0_f64, 3.0];
    let norm = linearspan::l2_norm(&a);
    match linearspan::blas::dot(&a, &b) {
        Ok(dp) => {
            println!("linearspan-bench smoke: l2_norm={norm}, dot={dp}");
            ExitCode::SUCCESS
        }
        Err(err) => {
            eprintln!("linearspan-bench error: {err}");
            ExitCode::FAILURE
        }
    }
}
