//! Level-3 BLAS matrix-matrix kernels (`gemm`, `syrk`, `gram_xtx`, `syrk_plus_diag`, fused
//! zero-copy `gram_xtwx`, all-direction blocked `trsm`, `symmetrize_in_place`, and exact
//! compensated `trace`).

mod gemm;
mod lower;
mod trsm;

pub(crate) use lower::scale_or_zero_symmetric;
pub use lower::{syr2k_lower_into, syrk_lower_into};

pub use gemm::{
    gemm, gemm_into, gram_xtwx_into, gram_xtx_into, symmetrize_in_place, syrk_into,
    syrk_plus_diag_into, trace,
};
pub(crate) use gemm::{
    gemm_scalar_into, gemm_scalar_into_with_frame, gemm_workspace_bytes, gram_xtwx_scalar_into,
    syr2k_lower_scalar_into, syrk_lower_scalar_into, syrk_scalar_into,
};
pub use trsm::{
    trsm_lower_left_in_place, trsm_lower_t_left_in_place, trsm_lower_t_right_in_place,
    trsm_unit_lower_left_in_place, trsm_upper_left_in_place, trsm_upper_right_in_place,
    trsm_upper_t_left_in_place,
};
