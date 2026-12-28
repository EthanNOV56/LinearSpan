#![doc = include_str!("../README.md")]
//!
//! ## Additional BLAS operations
//!
//! - **Checked vector ops, runtime FMA/SIMD dispatch, deterministic `Tree-16` reductions, SIMD
//!   EFT lanes, gradual-underflow inner products, and widening `f32 -> f64` ops:**
//!   [`with_fma`], [`with_simd`], [`dd_add_lanes_in_place`], [`dd_add_sq_lanes_in_place`],
//!   [`dot_gradual`], [`sum`], [`asum`], [`nrm2`], [`sum_f32_to_f64`], [`axpy_f32_to_f64`],
//!   [`vec_add_in_place`], [`vec_sub_in_place`], [`vec_add_into`], [`vec_sub_into`],
//!   [`scale_into`], [`hadamard_mul_into`], [`argmax_abs`], [`xpby`], [`compensated_dot`], and
//!   [`weighted_dot`].
//! - **Blocked tile transposes & `RowMajor <-> STb` pack/unpack:** [`transpose_tile_col_to_row`],
//!   [`transpose_tile_col_to_row_widening`], [`transpose_tile_row_to_col`],
//!   [`transpose_tile_row_to_col_widening`], [`pack_row_major_to_stb_tile`], and
//!   [`unpack_stb_tile_to_row_major`].
//! - **Checked matrix ops and triangle mirroring:** [`mat_add`], [`mat_add_into`], [`mat_sub`],
//!   [`mat_sub_into`], [`mat_axpy_in_place`], [`mat_scal_in_place`],
//!   [`mirror_lower_to_upper_in_place`], [`mirror_upper_to_lower_in_place`], and
//!   [`frobenius_inner`].
//! - **Pre-validated matrix handles, gradual-underflow GEMV, symmetric rank updates, triangular
//!   products, and matrix-free operators:** [`ValidatedMat`], [`ValidatedMatRef`], [`GemmRhs`],
//!   [`gemv_gradual_into`], [`gemv_t_gradual_into`], [`syr_into`], [`syr2_into`],
//!   [`trmv_lower_in_place`], [`trmv_lower_t_in_place`], [`compensated_gemv_into`],
//!   [`compensated_gemv_t_into`], [`compensated_symv_lower_into`], [`gemmt_lower_into`],
//!   [`gemmt_upper_into`], blocked lower `trmm_*`, and [`LowRankPlusDiag`].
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
pub mod low_rank;
pub mod mat_ops;
mod products;
mod simd;
pub mod validated;

pub use blas1::{
    argmax_abs, asum, axpy, axpy_f32_to_f64, compensated_dot, dd_add_lanes_in_place,
    dd_add_sq_lanes_in_place, dot, dot_f32, dot_gradual, hadamard_mul_into, l1d_tile_row_stride,
    nrm2, pack_row_major_to_stb_tile, scal, scale_into, sum, sum_f32_to_f64,
    transpose_tile_col_to_row, transpose_tile_col_to_row_widening, transpose_tile_row_to_col,
    transpose_tile_row_to_col_widening, unpack_stb_tile_to_row_major, vec_add_in_place,
    vec_add_into, vec_sub_in_place, vec_sub_into, weighted_dot, widen_f32_to_f64, with_fma,
    with_simd, xpby,
};
#[doc(hidden)]
pub use blas2::compensated_sym_lower_residual_eft;
pub use blas2::{
    compensated_gemv_into, compensated_gemv_t_into, compensated_symv_lower_into, gemv,
    gemv_gradual_into, gemv_into, gemv_t, gemv_t_gradual_into, gemv_t_into, ger_into, quad_form,
    symv_into, syr_into, syr2_into, trmv_lower_in_place, trmv_lower_t_in_place,
    trsv_lower_in_place, trsv_lower_t_in_place, trsv_unit_lower_in_place, trsv_upper_in_place,
    trsv_upper_t_in_place,
};
pub use blas3::{
    gemm, gemm_into, gemmt_lower_into, gemmt_lower_into_with_frame, gemmt_upper_into,
    gemmt_upper_into_with_frame, gemmt_workspace_bytes, gram_xtwx_into, gram_xtx_into,
    gram_xtx_into_with_frame, gram_xtx_workspace_bytes, symmetrize_in_place, syrk_into,
    syrk_plus_diag_into, trace, trmm_lower_left_in_place, trmm_lower_left_into,
    trmm_lower_lower_in_place, trmm_lower_lower_into, trmm_lower_t_right_in_place,
    trmm_lower_t_right_into, trmm_workspace_bytes, trsm_lower_left_in_place,
    trsm_lower_t_left_in_place, trsm_lower_t_right_in_place, trsm_unit_lower_left_in_place,
    trsm_upper_left_in_place, trsm_upper_right_in_place, trsm_upper_t_left_in_place,
};
pub use givens::{apply_givens_cols, apply_givens_rows, givens_rotation};
pub use householder::{
    apply_block_householder_left_in_place, apply_block_householder_transpose_left_in_place,
    block_householder_workspace_bytes, build_block_householder_t, householder_reflector,
};
pub use low_rank::LowRankPlusDiag;
pub use mat_ops::{
    frobenius_inner, mat_add, mat_add_into, mat_axpy_in_place, mat_scal_in_place, mat_sub,
    mat_sub_into, mirror_lower_to_upper_in_place, mirror_upper_to_lower_in_place,
};
pub use validated::{GemmRhs, ValidatedMat, ValidatedMatRef};
