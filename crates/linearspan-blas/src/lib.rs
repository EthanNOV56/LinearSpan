//! Layer-1 BLAS-1/2/3, compact-WY Householder, overflow-safe Givens kernels, and
//! quarantined SIMD microkernel dispatch for LinearSpan.
//!
//! `linearspan-blas` enforces `#![deny(unsafe_code)]` at the crate root. Any SIMD microkernel
//! `unsafe` must live exclusively in allowlisted modules under `src/simd/` audited by
//! `tools/policy.toml`, paired with a 100% safe scalar oracle and verified under Miri.
//! Disabling the default `simd` feature compiles a 100% pure-safe scalar build.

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

pub mod blas1;
pub mod blas2;
pub mod blas3;
pub mod givens;
pub mod householder;
mod simd;

pub use blas1::{
    axpy, dot, dot_f32, l1d_tile_row_stride, scal, transpose_tile_col_to_row,
    transpose_tile_col_to_row_widening, widen_f32_to_f64,
};
pub use blas2::{
    gemv, gemv_into, gemv_t, gemv_t_into, ger_into, quad_form, symv_into, trsv_lower_in_place,
    trsv_lower_t_in_place, trsv_unit_lower_in_place, trsv_upper_in_place, trsv_upper_t_in_place,
};
pub use blas3::{
    gemm, gemm_into, gram_xtwx_into, gram_xtx_into, symmetrize_in_place, syrk_into,
    syrk_plus_diag_into, trace, trsm_lower_left_in_place, trsm_lower_t_left_in_place,
    trsm_lower_t_right_in_place, trsm_unit_lower_left_in_place, trsm_upper_left_in_place,
    trsm_upper_right_in_place, trsm_upper_t_left_in_place,
};
pub use givens::{apply_givens_cols, apply_givens_rows, givens_rotation};
pub use householder::{
    apply_block_householder_left_in_place, apply_block_householder_transpose_left_in_place,
    build_block_householder_t, householder_reflector,
};
