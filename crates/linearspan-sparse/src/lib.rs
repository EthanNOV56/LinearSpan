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
