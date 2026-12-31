//! Pure Rust linear algebra for dense, sparse and banded systems.
//!
//! Use [`MatRef`] to borrow existing data and [`Mat`] to own a matrix.
//! [`core`] and [`blas`] are always available. The default features also
//! provide `dense` and `sparse` solvers and enable `simd` dispatch.
//! Enable `rayon` for parallel execution across GEMM, GEMMT, SYRK, weighted Gram,
//! `Cholesky`, `Lu`, `ColPivQr`, `UnpivotedQr`, `SymEig`, `ThinSvd`,
//! `GenSymEig`, `RandomizedSvd`, `RandomizedSymEig`, `solve_discrete_lyapunov_into`,
//! and `Mat::try_from_fn_with_par`, or `serde` for `Mat<f64>` serialization.
//!
//! Dense products and solvers use `f64`. Dense and sparse views accept
//! `f32` or `f64` entries. Sparse products can multiply an `f32` matrix
//! by an `f64` vector directly. CSR accepts a nonzero pointer base.
//! CSC column pointers start at zero.
//!
//! # Examples
//!
//! ## Core vocabulary, exact summation, and reusable scratch
//!
//! ```rust
//! use linearspan::{ExactAccumulator, Mat, MatRef, Par, Workspace, blas, l2_norm};
//!
//! assert_eq!(l2_norm(&[3.0, -4.0]), 5.0);
//! assert!(l2_norm(&[3e200, 4e200]).is_finite());
//!
//! let mut acc = ExactAccumulator::new();
//! acc.add_slice(&[1.0e100, 1.0, -1.0e100])?;
//! assert_eq!(acc.try_finalize()?, 1.0);
//!
//! let a = MatRef::from_row_major_slice(&[2., 1., 1., 2.], 2, 2)?;
//! let mut c = Mat::try_zeros(2, 2)?;
//! let mut ws = Workspace::new();
//! blas::gemm_into(0.0, c.as_mut(), 1.0, a, a, Par::Seq, &mut ws)?;
//! assert!((c[(0, 0)] - 5.0).abs() <= 1e-14);
//! # Ok::<(), linearspan::Error>(())
//! ```
//!
//! ## Dense decompositions (`dense` feature)
//!
//! ```rust
//! # #[cfg(feature = "dense")]
//! # fn main() -> linearspan::Result<()> {
//! use linearspan::{Cholesky, ColPivQr, ColRef, MatRef, SymEig};
//!
//! // Cholesky uses the lower triangle. Fill both triangles for SymEig below.
//! let spd = MatRef::from_col_major_slice(&[4.0, 2.0, 2.0, 3.0], 2, 2)?;
//! let rhs = ColRef::from_slice(&[6.0, 5.0]);
//! let x = Cholesky::factor(spd)?.solve(rhs)?;
//! assert!((x[0] - 1.0).abs() <= 1e-14);
//! assert!((x[1] - 1.0).abs() <= 1e-14);
//!
//! // Least-squares via column-pivoted QR.
//! let design = MatRef::from_col_major_slice(&[1.0, 1.0, 1.0, 0.0, 1.0, 2.0], 3, 2)?;
//! let y = ColRef::from_slice(&[1.0, 3.0, 5.0]);
//! let beta = ColPivQr::factor_equilibrated(design)?.solve_ls(y)?;
//! assert!((beta[0] - 1.0).abs() <= 1e-13);
//! assert!((beta[1] - 2.0).abs() <= 1e-13);
//!
//! // Symmetric eigendecomposition and values-only spectrum.
//! let eig = SymEig::factor(spd)?;
//! assert_eq!(eig.eigenvalues().len(), 2);
//! assert!(eig.eigenvalues()[0] > 0.0);
//! let evals = SymEig::eigenvalues_only(spd)?;
//! assert_eq!(evals.len(), 2);
//! # Ok(())
//! # }
//! # #[cfg(not(feature = "dense"))]
//! # fn main() {}
//! ```
//!
//! ## Sparse and banded SPD solvers (`sparse` feature)
//!
//! ```rust
//! # #[cfg(feature = "sparse")]
//! # fn main() -> linearspan::Result<()> {
//! use linearspan::{BandedCholesky, CscMat, SparseCholesky, banded_spd_trace_ainv_b};
//!
//! // Tridiagonal SPD system via banded Cholesky + Takahashi trace.
//! let diag = [4.0, 4.0, 4.0, 4.0];
//! let sub = [-1.0, -1.0, -1.0];
//! let rhs = [3.0, 2.0, 2.0, 3.0];
//! let banded = BandedCholesky::factor(&[&diag, &sub])?;
//! let sol = banded.solve(&rhs)?;
//! for &v in &sol {
//!     assert!((v - 1.0).abs() <= 1e-13);
//! }
//! let ones = [1.0; 4];
//! let zeros = [0.0; 3];
//! let tr_inv = banded_spd_trace_ainv_b(&banded, &[&ones, &zeros])?;
//! assert!(tr_inv > 1.0);
//!
//! // Sparse Cholesky reads only the lower triangle. PCG needs both triangles.
//! let csc = CscMat::from_triplets(
//!     3,
//!     3,
//!     &[
//!         (0, 0, 4.0),
//!         (1, 0, -1.0),
//!         (1, 1, 4.0),
//!         (2, 1, -1.0),
//!         (2, 2, 4.0),
//!     ],
//! )?;
//! let sp_chol = SparseCholesky::factor(&csc)?;
//! let sp_sol = sp_chol.solve(&[3.0, 2.0, 3.0])?;
//! for &v in &sp_sol {
//!     assert!((v - 1.0).abs() <= 1e-13);
//! }
//! # Ok(())
//! # }
//! # #[cfg(not(feature = "sparse"))]
//! # fn main() {}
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
#[cfg(feature = "fft")]
pub use linearspan_fft as fft;
#[cfg(feature = "sparse")]
pub use linearspan_sparse as sparse;
#[cfg(feature = "vml")]
pub use linearspan_vml as vml;

pub use linearspan_blas::{
    GemmRhs, LowRankPlusDiag, ValidatedMat, ValidatedMatRef, dd_add_lanes_in_place,
    dd_add_sq_lanes_in_place, dot_gradual, gemv_gradual_into, gemv_t_gradual_into,
    gram_xtx_into_with_frame, gram_xtx_workspace_bytes, pack_row_major_to_stb_tile,
    unpack_stb_tile_to_row_major, with_fma, with_simd,
};

pub use linearspan_core::{
    AlignedVec, Col, ColIter, ColMut, ColRef, Complex64, CsrStorage, Error, ExactAccumulator,
    Execution, Float, L2NormAccumulator, Layout, Mat, MatMut, MatRef, NeumaierSum, Par,
    ParallelExecutor, Result, RowIter, SeqExecutor, Workspace, WorkspaceFrame, WorkspaceScalar,
    Zeroable, dd_add_with_err, exact_pow2_scale, frobenius_norm, inf_norm, l1_norm, l2_diff_norm,
    l2_norm, linf_diff_norm, mat_max_abs, max_asymmetry, neumaier_sum, quick_two_sum, two_prod,
    two_prod_fma, two_prod_in_range, two_sqr, two_sqr_fma, two_sum, validate_finite_slice_f32,
    validate_finite_slice_f32_named, weighted_l2_norm,
};

#[cfg(feature = "dense")]
pub use linearspan_dense::{
    CertifiedMgs2Projector, Cholesky, CholeskyJitterPolicy, ColPivQr, ColPivQrBuffer,
    EquilibratedCholesky, EquilibratedLu, GenSymEig, GivensQrState, IndicatorSubspace,
    LowRankWoodbury, Lu, Mgs2ColStatus, RandomizedSvd, RandomizedSvdBuffer, RandomizedSymEig,
    RandomizedSymEigBuffer, RealSchur, SmallQr, SymEig, SymEigBuffer, ThinSvd, ThinSvdBuffer,
    UnpivotedQr, UnpivotedQrBuffer, WeightedMgsBasis, WeightedOrthogonalProjector,
    WeightedOrthogonalProjectorView, cholesky_packed_lower_in_place,
    cholesky_rank1_downdate_in_place, cholesky_rank1_update_in_place,
    cholesky_rank1_workspace_bytes, durbin_toeplitz_into, durbin_toeplitz_workspace_bytes,
    givens_qr_merge_in_place, givens_qr_update_row_in_place, khatri_rao, khatri_rao_into,
    kronecker, kronecker_into, merge_triangular_qr, merge_triangular_qr_into, orthonormal_basis,
    packed_lower_len, real_eigenvalues, scale_upper_col_pow2_in_place, solve_discrete_lyapunov,
    solve_discrete_lyapunov_into, solve_discrete_sylvester, solve_symmetric_toeplitz,
    solve_symmetric_toeplitz_into, symmetric_toeplitz_workspace_bytes,
    triangular_qr_merge_workspace_bytes, triangular_qr_panel_workspace_bytes,
    trsv_packed_lower_in_place, trsv_packed_lower_t_in_place, update_triangular_qr_panel_in_place,
    weighted_mgs_project, woodbury_update,
};

#[cfg(feature = "sparse")]
pub use linearspan_sparse::{
    AmdOrder, BandedCholesky, ColamdOrder, CscMat, CscView, CsrMat, CsrView, SparseCholesky,
    SparseLu, SparseSelInv, SymbolicSparseCholesky, SymbolicSparseLu, amd_order, amd_order_csc,
    amd_order_csc_with_dense_factor, amd_order_with_dense_factor, banded_spd_trace_ainv_b,
    banded_spd_trace_ainv_b_with_workspace, colamd_order, colamd_order_csc, pcg_op_workspace_bytes,
    pcg_workspace_bytes, solve_banded_spd, solve_spd_cg_into, solve_spd_cg_op_into,
    solve_spd_cg_op_unpreconditioned_into, sparse_spd_trace_ainv_b,
    sparse_spd_trace_ainv_b_with_workspace, spmm_csr_into, spmm_csr_view_into, spmv_csc,
    spmv_csc_into, spmv_csr, spmv_csr_into, spmv_t_csc_into, spmv_t_csr_into, strict_lnz_for_order,
};

#[cfg(feature = "vml")]
pub use linearspan_vml::{
    pow_f32_in_place, pow_f32_into, pow_f64_in_place, pow_f64_into, pow_scalar_f32_in_place,
    pow_scalar_f32_into, pow_scalar_f64_in_place, pow_scalar_f64_into,
};
