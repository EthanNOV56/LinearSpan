//! Layer-2 safe pure-Rust dense matrix decompositions, eigensolvers, and matrix equations
//! for LinearSpan.
//!
//! `linearspan-dense` permanently enforces `#![forbid(unsafe_code)]` and is an independent
//! sibling of `linearspan-sparse`. See `docs/developer/specifications/dense.md` for the
//! Caller-First MVP specification covering Cholesky, LU, Blocked/ColPiv/Small/Givens QR,
//! Thin & Divide-and-Conquer SVD, Symmetric & Generalized Symmetric-Definite EVD, Real Schur
//! nonsymmetric eigenvalues, and discrete Lyapunov/Sylvester/Woodbury/Kronecker solvers.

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
