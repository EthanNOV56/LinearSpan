//! Layer-0 foundational types, errors, layout/parallelism contracts, and exact scalar numerics
//! for LinearSpan.
//!
//! `linearspan-core` has zero external dependencies by default and enforces `#![deny(unsafe_code)]`,
//! confining any future low-level alignment/arena `unsafe` strictly to explicitly allowlisted
//! modules audited by `tools/policy.toml` and Miri.

#![deny(unsafe_code)]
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

pub mod arena;
pub mod error;
pub mod layout;
pub mod norm;
pub mod par;
pub mod scalar;

pub use arena::{AlignedVec, Workspace};
pub use error::{Error, Result};
pub use layout::Layout;
pub use norm::{exact_pow2_scale, l2_norm};
pub use par::Par;
pub use scalar::{Complex64, Float};
