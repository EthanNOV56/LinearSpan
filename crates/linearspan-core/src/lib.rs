#![doc = include_str!("../README.md")]
//!
//! ## Additional core primitives
//!
//! - **Aligned buffers:** [`AlignedVec::try_resize_with`] and [`AlignedVec::try_shrink_to_fit`]
//!   support fallible closure-initialized growth and capacity reclamation while preserving
//!   alignment and provenance.
//! - **Zero-copy matrix and CSR view helpers:** [`MatRef::rows_iter`] and [`MatRef::cols_iter`]
//!   yield [`RowIter`] / [`ColIter`] over arbitrary strided views; [`CsrStorage`] provides
//!   `const fn` [`CsrStorage::base_offset`] / [`CsrStorage::row_range`], binary-search
//!   [`CsrStorage::get`], and [`CsrStorage::to_dense_row_major_f64_into`].
//! - **Norms and validation:** [`L2NormAccumulator`], [`l1_norm`], [`inf_norm`],
//!   [`l2_diff_norm`], [`linf_diff_norm`], [`weighted_l2_norm`], [`mat_max_abs`],
//!   [`max_asymmetry`], and [`validate_finite_slice_f32`] / [`validate_finite_slice_f32_named`].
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
pub mod csr;
pub mod error;
pub mod exact;
pub mod layout;
pub mod mat;
#[doc(hidden)]
pub mod minor;
pub mod norm;
pub mod par;
pub mod scalar;
pub mod validate;
pub mod vec;

pub use arena::{AlignedVec, Workspace, WorkspaceFrame, WorkspaceScalar, Zeroable};
pub use csr::CsrStorage;
pub use error::{Error, Result};
pub use exact::{
    ExactAccumulator, NeumaierSum, dd_add_with_err, neumaier_sum, quick_two_sum, two_prod,
    two_prod_fma, two_prod_in_range, two_sqr, two_sqr_fma, two_sum,
};
pub use layout::Layout;
pub use mat::{ColIter, Mat, MatMut, MatRef, RowIter};
pub use norm::{
    L2NormAccumulator, exact_pow2_scale, frobenius_norm, inf_norm, l1_norm, l2_diff_norm, l2_norm,
    linf_diff_norm, mat_max_abs, max_asymmetry, weighted_l2_norm,
};
pub use par::{
    Execution, Par, ParallelExecutor, SeqExecutor, auto_factor_par, auto_gemm_par, execute_chunks,
    in_outer_rayon_worker,
};
pub use scalar::{Complex64, Float};
pub use validate::{
    check_slice_shape, validate_finite_mat, validate_finite_mat_named, validate_finite_slice,
    validate_finite_slice_f32, validate_finite_slice_f32_named, validate_finite_slice_named,
    validate_non_empty_mat, validate_square_mat,
};
pub use vec::{Col, ColMut, ColRef};
