//! Layer-2 safe pure-Rust sparse CSC/CSR, AMD fill-reducing ordering, simplicial sparse
//! Cholesky, Jacobi-PCG, and banded SPD solvers for LinearSpan.
//!
//! `linearspan-sparse` permanently enforces `#![forbid(unsafe_code)]` and is an independent
//! sibling of `linearspan-dense`. See `docs/developer/specifications/sparse.md` for the
//! Caller-First MVP specification covering relative-offset CSR/CSC views, SpMV/SpMM,
//! Jacobi-PCG, AMD ordering, simplicial sparse Cholesky, banded SPD Cholesky, and
//! Takahashi banded inverse trace.

#![forbid(unsafe_code)]
#![cfg_attr(
    not(test),
    deny(
        unreachable_pub,
        unused_crate_dependencies,
        clippy::expect_used,
        clippy::unwrap_used,
        clippy::print_stdout,
        clippy::print_stderr,
        clippy::unused_self,
        clippy::allow_attributes_without_reason,
    )
)]

pub mod banded;
pub mod csc;
pub mod csr;
pub mod pcg;
pub mod spmv;

pub use banded::{BandedCholesky, banded_spd_trace_ainv_b, solve_banded_spd};
pub use csc::{CscMat, CscView};
pub use csr::{CsrMat, CsrView};
pub use pcg::{PcgScratch, solve_spd_cg_into};
pub use spmv::{
    spmm_csr_into, spmv_csc, spmv_csc_into, spmv_csr, spmv_csr_into, spmv_t_csc_into,
    spmv_t_csr_into,
};

pub(crate) fn validate_finite_slice(values: &[f64], name: &str) -> linearspan_core::Result<()> {
    for (index, &val) in values.iter().enumerate() {
        if !val.is_finite() {
            return Err(linearspan_core::Error::NonFiniteInput {
                name: name.to_owned(),
                index,
            });
        }
    }
    Ok(())
}
