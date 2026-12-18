//! Pure Rust linear algebra for dense, sparse and banded systems.
//!
//! Use [`MatRef`] to borrow existing data and [`Mat`] to own a matrix.
//! [`core`] and [`blas`] are always available. The default features also
//! provide `dense` and `sparse` solvers and enable `simd` dispatch.
//! Enable `rayon` for parallel GEMM or `serde` for `Mat<f64>` serialization.
//!
//! Matrix products and solvers use `f64`. Both `f32` and `f64` work with
//! dense views and sparse views. CSR accepts a nonzero pointer base.
//! CSC column pointers start at zero.
//!
//! # Examples
//!
//! ## Core vocabulary, exact summation, and reusable scratch
//!
//! ```rust
//! use linearspan::{ExactAccumulator, Mat, Par, Workspace, blas, l2_norm};
//!
//! assert_eq!(l2_norm(&[3.0, -4.0]), 5.0);
//! assert!(l2_norm(&[3e200, 4e200]).is_finite());
//!
//! let mut acc = ExactAccumulator::new();
//! acc.add(1.0e100);
//! acc.add(1.0);
//! acc.add(-1.0e100);
//! assert_eq!(acc.finalize(), 1.0);
//!
//! let a = Mat::from_fn(2, 2, |i, j| if i == j { 2.0 } else { 1.0 });
//! let mut c = Mat::zeros(2, 2);
//! let mut ws = Workspace::new();
//! blas::gemm_into(0.0, c.as_mut(), 1.0, a.as_ref(), a.as_ref(), Par::Seq, &mut ws)?;
//! assert!((c[(0, 0)] - 5.0).abs() <= 1e-14);
//! # Ok::<(), linearspan::Error>(())
//! ```
//!
//! ## Dense decompositions (`dense` feature)
//!
//! ```rust
//! # #[cfg(feature = "dense")]
//! # fn main() -> linearspan::Result<()> {
//! use linearspan::{Cholesky, Col, ColPivQr, Mat, SymEig};
//!
//! // SPD linear solve via Cholesky.
//! let spd = Mat::from_col_major_slice(&[4.0, 2.0, 2.0, 3.0], 2, 2)?;
//! let rhs = Col::from_slice(&[6.0, 5.0]);
//! let x = Cholesky::factor(spd.as_ref())?.solve(rhs.as_ref())?;
//! assert!((x[0] - 1.0).abs() <= 1e-14);
//! assert!((x[1] - 1.0).abs() <= 1e-14);
//!
//! // Least-squares via column-pivoted QR.
//! let design = Mat::from_col_major_slice(&[1.0, 1.0, 1.0, 0.0, 1.0, 2.0], 3, 2)?;
//! let y = Col::from_slice(&[1.0, 3.0, 5.0]);
//! let beta = ColPivQr::factor_equilibrated(design.as_ref())?.solve_ls(y.as_ref())?;
//! assert!((beta[0] - 1.0).abs() <= 1e-13);
//! assert!((beta[1] - 2.0).abs() <= 1e-13);
//!
//! // Symmetric eigendecomposition.
//! let eig = SymEig::factor(spd.as_ref())?;
//! assert_eq!(eig.eigenvalues().len(), 2);
//! assert!(eig.eigenvalues()[0] > 0.0);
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
//! // General sparse SPD solve via AMD + simplicial sparse Cholesky.
//! let csc = CscMat::from_triplets(
//!     3,
//!     3,
//!     &[
//!         (0, 0, 4.0),
//!         (1, 0, -1.0),
//!         (0, 1, -1.0),
//!         (1, 1, 4.0),
//!         (2, 1, -1.0),
//!         (1, 2, -1.0),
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
#[cfg(feature = "sparse")]
pub use linearspan_sparse as sparse;

pub use linearspan_core::{
    AlignedVec, Col, ColMut, ColRef, Complex64, CsrStorage, Error, ExactAccumulator, Execution,
    Float, Layout, Mat, MatMut, MatRef, Par, ParallelExecutor, Result, SeqExecutor, Workspace,
    WorkspaceFrame, WorkspaceScalar, Zeroable, dd_add_with_err, exact_pow2_scale, frobenius_norm,
    l2_norm, neumaier_sum, two_prod, two_sum,
};

#[cfg(feature = "dense")]
pub use linearspan_dense::{
    Cholesky, CholeskyJitterPolicy, ColPivQr, ColPivQrBuffer, EquilibratedCholesky, EquilibratedLu,
    GenSymEig, GivensQrState, Lu, RealSchur, SmallQr, SymEig, SymEigBuffer, ThinSvd, ThinSvdBuffer,
    WeightedMgsBasis, real_eigenvalues,
};

#[cfg(feature = "sparse")]
pub use linearspan_sparse::{
    AmdOrder, BandedCholesky, CscMat, CscView, CsrMat, CsrView, SparseCholesky, amd_order,
    amd_order_csc, banded_spd_trace_ainv_b, banded_spd_trace_ainv_b_with_workspace,
    pcg_workspace_bytes, solve_banded_spd, solve_spd_cg_into, strict_lnz_for_order,
};
