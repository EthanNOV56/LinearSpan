//! Unified pure-Rust numerical linear algebra facade for LinearSpan.
//!
//! `linearspan` permanently enforces `#![forbid(unsafe_code)]` and re-exports the layered
//! workspace crates (`linearspan-core`, `linearspan-blas`, and feature-gated
//! `linearspan-dense` / `linearspan-sparse`).
//!
//! ```rust
//! use linearspan::l2_norm;
//!
//! assert_eq!(l2_norm(&[3.0, -4.0]), 5.0);
//! assert!(l2_norm(&[3e200, 4e200]).is_finite());
//! ```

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

pub use linearspan_blas as blas;
pub use linearspan_core as core;
#[cfg(feature = "dense")]
pub use linearspan_dense as dense;
#[cfg(feature = "sparse")]
pub use linearspan_sparse as sparse;

pub use linearspan_core::{
    Complex64, Error, Float, Layout, Par, Result, exact_pow2_scale, l2_norm,
};
