//! Full public numerical API differential oracle and paired benchmark suite.
//!
//! Closes every remaining oracle and benchmark gap across `linearspan-core`,
//! `linearspan-blas`, `linearspan-dense`, and `linearspan-sparse` with
//! independent references (`faer 0.23`, `amd 0.2.2`, and exact/analytic
//! references) and out-of-timer validation.

mod blas_cov;
mod core_cov;
mod dense_factor_cov;
mod dense_projector_cov;
mod dense_qr_spec_cov;
mod dense_rand_cov;
mod fft_cov;
mod sparse_cov;
mod vml_cov;

use crate::bench::{Baseline, Table};
use crate::oracles::OracleResult;
use crate::timing::Timing;
use linearspan::MatRef;

pub(crate) const DENSE_TOL: f64 = 1e-12;
pub(crate) const BANDED_TOL: f64 = 1e-11;
pub(crate) const PCG_TOL: f64 = 1e-10;

pub(crate) struct CovRunner {
    pub(crate) table: Option<Table>,
    pub(crate) reports: Vec<OracleResult>,
}

impl CovRunner {
    fn new(table: Option<Table>) -> Self {
        Self {
            table,
            reports: Vec::new(),
        }
    }

    pub(crate) fn record_oracle(
        &mut self,
        name: &'static str,
        metric: String,
        max_err: f64,
        tol: f64,
        extra_ok: bool,
    ) {
        let passed = max_err.is_finite() && max_err <= tol && extra_ok;
        self.reports.push(OracleResult {
            name,
            metric,
            max_err,
            tol,
            passed,
        });
    }

    pub(crate) fn record_bench(&self, label: &str, ls: Timing, other: Timing, baseline: Baseline) {
        if let Some(table) = self.table {
            table.comparison(label, ls, other, None, baseline);
        }
    }

    pub(crate) fn bench_enabled(&self) -> bool {
        self.table.is_some()
    }
}

pub(crate) fn check_tol(label: &str, err: f64, tol: f64) -> Result<(), String> {
    if err.is_finite() && err <= tol {
        Ok(())
    } else {
        Err(format!("{label}: error {err:.3e} > tol {tol:.0e}"))
    }
}

pub(crate) fn check_sym(label: &str, m: MatRef<'_, f64>) -> Result<(), String> {
    if m.nrows() != m.ncols() {
        return Err(format!("{label}: expected square matrix"));
    }
    for j in 0..m.ncols() {
        for i in (j + 1)..m.nrows() {
            if m[(i, j)].to_bits() != m[(j, i)].to_bits() {
                return Err(format!("{label}: not bitwise symmetric at ({i},{j})"));
            }
        }
    }
    Ok(())
}

pub(crate) fn rel_scalar(actual: f64, expected: f64) -> f64 {
    if !actual.is_finite() || !expected.is_finite() {
        return f64::INFINITY;
    }
    let scale = expected.abs().max(1.0);
    (actual - expected).abs() / scale
}

pub(crate) fn col_from_faer(m: &faer::Mat<f64>) -> Vec<f64> {
    (0..m.nrows()).map(|i| m[(i, 0)]).collect()
}

pub(crate) fn run_oracles() -> Result<Vec<OracleResult>, String> {
    faer::set_global_parallelism(faer::Par::Seq);
    let mut runner = CovRunner::new(None);
    core_cov::run(&mut runner)?;
    blas_cov::run(&mut runner)?;
    dense_factor_cov::run(&mut runner)?;
    dense_projector_cov::run(&mut runner)?;
    dense_qr_spec_cov::run(&mut runner)?;
    dense_rand_cov::run(&mut runner)?;
    sparse_cov::run(&mut runner)?;
    fft_cov::run(&mut runner)?;
    vml_cov::run(&mut runner)?;
    Ok(runner.reports)
}

pub(crate) fn run_benchmarks(table: Table) -> Result<(), String> {
    table.header("Regime 6: Full Public Numerical API Coverage Benchmarks (Seq)");
    faer::set_global_parallelism(faer::Par::Seq);
    let mut runner = CovRunner::new(Some(table));
    core_cov::run(&mut runner)?;
    blas_cov::run(&mut runner)?;
    dense_factor_cov::run(&mut runner)?;
    dense_projector_cov::run(&mut runner)?;
    dense_qr_spec_cov::run(&mut runner)?;
    dense_rand_cov::run(&mut runner)?;
    sparse_cov::run(&mut runner)?;
    fft_cov::run(&mut runner)?;
    vml_cov::run(&mut runner)?;
    let failed = runner.reports.iter().filter(|r| !r.passed).count();
    if failed > 0 {
        return Err(format!(
            "api-coverage benchmark validation failed ({failed} oracle checks failed)"
        ));
    }
    Ok(())
}
