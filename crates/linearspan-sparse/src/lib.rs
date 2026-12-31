#![doc = include_str!("../README.md")]
//!
//! ## Additional sparse operations
//!
//! - **Zero-copy ownership transfer:** [`CscMat::into_parts`] decomposes an owned CSC
//!   matrix into `(nrows, ncols, col_ptr, row_idx, values)` in `O(1)` without copying.
//! - **Configurable AMD dense-row threshold:** [`amd_order_with_dense_factor`] and
//!   [`amd_order_csc_with_dense_factor`] expose the dense-vertex deferral factor
//!   (default `10.0`, `f64::INFINITY` to disable deferral).
//! - **Matrix-free SPD conjugate gradients:** [`solve_spd_cg_op_into`] and
//!   [`solve_spd_cg_op_unpreconditioned_into`] solve symmetric positive definite systems
//!   from operator and optional preconditioner callbacks using a reusable [`linearspan_core::Workspace`]
//!   sized by [`pcg_op_workspace_bytes`].
//! - **Three-phase sparse Cholesky, blocked multi-RHS solves, and selected inversion:**
//!   [`SymbolicSparseCholesky`] separates fill-reducing symbolic analysis from zero-allocation
//!   numeric refactorization ([`SparseCholesky::factor_with_symbolic`],
//!   [`SparseCholesky::refactor_into`]), cache-line blocked multi-RHS triangular solves
//!   ([`SparseCholesky::solve_mat`], [`SparseCholesky::solve_mat_into`]), and general sparse
//!   Takahashi selected inversion ([`SparseSelInv`], [`SparseCholesky::selected_inverse`],
//!   [`SparseCholesky::selected_inverse_into`], [`SparseCholesky::inverse_diag`],
//!   [`SparseCholesky::inverse_diag_into`], [`sparse_spd_trace_ainv_b`], and
//!   [`sparse_spd_trace_ainv_b_with_workspace`]).
//! - **Column approximate minimum-degree ordering and nonsymmetric sparse LU factorization:**
//!   [`ColamdOrder`], [`colamd_order`], and [`colamd_order_csc`] compute fill-reducing column
//!   permutations; [`SymbolicSparseLu`] and [`SparseLu`] separate symbolic pattern analysis from
//!   left-looking threshold-pivoted $P D_r A D_c Q = L U$ factorization, zero-allocation numeric
//!   refactorization ([`SparseLu::factor_with_symbolic`], [`SparseLu::refactor_into`]), direct,
//!   transposed, and multi-RHS solves ([`SparseLu::solve`], [`SparseLu::solve_transpose`],
//!   [`SparseLu::solve_mat`], [`SparseLu::solve_into`], [`SparseLu::solve_transpose_into`],
//!   [`SparseLu::solve_mat_into`]), and exact-compensated log-determinant evaluation
//!   ([`SparseLu::log_abs_det`], [`SparseLu::det_sign`]).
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

pub mod amd;
pub mod banded;
pub mod cholesky;
pub mod colamd;
pub mod csc;
pub mod csr;
mod equilibration;
pub mod lu;
pub mod pcg;
pub mod spmv;

pub use amd::{
    AmdOrder, amd_order, amd_order_csc, amd_order_csc_with_dense_factor,
    amd_order_with_dense_factor, strict_lnz_for_order,
};
pub use banded::{
    BandedCholesky, banded_spd_trace_ainv_b, banded_spd_trace_ainv_b_with_workspace,
    solve_banded_spd,
};
pub use cholesky::{
    SparseCholesky, SparseSelInv, SymbolicSparseCholesky, sparse_spd_trace_ainv_b,
    sparse_spd_trace_ainv_b_with_workspace,
};
pub use colamd::{ColamdOrder, colamd_order, colamd_order_csc};
pub use csc::{CscMat, CscView};
pub use csr::{CsrMat, CsrView};
pub use lu::{SparseLu, SymbolicSparseLu};
pub use pcg::{
    pcg_op_workspace_bytes, pcg_workspace_bytes, solve_spd_cg_into, solve_spd_cg_op_into,
    solve_spd_cg_op_unpreconditioned_into,
};
pub use spmv::{
    spmm_csr_into, spmm_csr_view_into, spmv_csc, spmv_csc_into, spmv_csr, spmv_csr_into,
    spmv_t_csc_into, spmv_t_csr_into,
};

// A sparse matrix can have an arbitrarily large uncompressed dimension.
// Even if the element count fits usize, its byte size may exceed isize::MAX.
fn reserve_len<T>(buf: &mut Vec<T>, len: usize) -> linearspan_core::Result<()> {
    if len > buf.capacity() {
        buf.try_reserve_exact(len - buf.len()).map_err(|_| {
            linearspan_core::Error::AllocationFailed {
                bytes: len.saturating_mul(size_of::<T>()),
                align: align_of::<T>(),
            }
        })?;
    }
    Ok(())
}

fn filled_vec<T: Copy>(len: usize, value: T) -> linearspan_core::Result<Vec<T>> {
    let mut buf = Vec::new();
    reserve_len(&mut buf, len)?;
    buf.resize(len, value);
    Ok(buf)
}

pub(crate) fn validate_finite_slice(values: &[f64], name: &str) -> linearspan_core::Result<()> {
    linearspan_core::validate_finite_slice_named(name, values)
}

/// Neumaier compensated accumulation step (`sum + comp`).
#[inline]
pub(crate) fn neumaier_add(sum: &mut f64, comp: &mut f64, term: f64) {
    let t = *sum + term;
    if sum.abs() >= term.abs() {
        *comp += (*sum - t) + term;
    } else {
        *comp += (term - t) + *sum;
    }
    *sum = t;
}

#[cfg(test)]
mod tests {
    use super::{CscMat, CsrMat, pcg_workspace_bytes, spmv_csc};
    use linearspan_core::Error;

    #[test]
    fn oversized_sparse_buffers_return_allocation_errors() {
        let n = usize::MAX - 1;
        assert!(matches!(
            CsrMat::<f64>::zeros(n, 1),
            Err(Error::AllocationFailed { .. })
        ));
        assert!(matches!(
            CscMat::zeros(1, n),
            Err(Error::AllocationFailed { .. })
        ));
        assert!(matches!(
            CscMat::from_triplets(1, n, &[(0, 0, 1.0)]),
            Err(Error::AllocationFailed { .. })
        ));
        assert!(matches!(
            pcg_workspace_bytes(n),
            Err(Error::AllocationFailed { .. })
        ));
    }

    #[test]
    #[allow(
        clippy::expect_used,
        reason = "a single empty CSC column has two offsets"
    )]
    fn tall_csc_checks_dense_output_size_and_solver_shape() {
        let a = CscMat::zeros(usize::MAX, 1).expect("valid empty column");
        for result in [
            a.to_dense_row_major(),
            a.to_dense_col_major(),
            spmv_csc(a.as_view(), &[1.0]),
        ] {
            assert!(matches!(result, Err(Error::AllocationFailed { .. })));
        }
        assert!(matches!(
            a.solve_spd_cg(&[], 1e-8, 1),
            Err(Error::DimensionMismatch { .. })
        ));
    }
}
