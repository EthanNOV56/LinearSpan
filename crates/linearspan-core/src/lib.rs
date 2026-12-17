//! Layer-0 foundational types, zero-copy strided views, dual-layout owned matrices,
//! 64-byte aligned bump scratch arenas, parallelism policies, and exact scalar numerics
//! for LinearSpan.
//!
//! `linearspan-core` has zero mandatory external dependencies by default (`rayon` and `serde`
//! are strictly optional and off by default) and enforces `#![deny(unsafe_code)]`, confining
//! low-level alignment/arena `unsafe` strictly to explicitly allowlisted modules audited by
//! `tools/policy.toml` and Miri.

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
pub mod exact;
pub mod layout;
pub mod mat;
pub mod norm;
pub mod par;
pub mod scalar;
pub mod validate;
pub mod vec;

pub use arena::{AlignedVec, Workspace, WorkspaceFrame, WorkspaceScalar, Zeroable};
pub use error::{Error, Result};
pub use exact::{ExactAccumulator, dd_add_with_err, neumaier_sum, two_prod, two_sum};
pub use layout::Layout;
pub use mat::{Mat, MatMut, MatRef};
pub use norm::{exact_pow2_scale, frobenius_norm, l2_norm};
pub use par::{
    Par, ParallelExecutor, SeqExecutor, auto_factor_par, auto_gemm_par, execute_chunks,
    in_outer_rayon_worker,
};
pub use scalar::{Complex64, Float};
pub use validate::{
    check_slice_shape, validate_finite_mat, validate_finite_mat_named, validate_finite_slice,
    validate_finite_slice_named, validate_non_empty_mat, validate_square_mat,
};
pub use vec::{Col, ColMut, ColRef};
