# linearspan-sparse

Solve sparse and banded linear systems in pure Rust. This crate provides CSR
and CSC storage, sparse matrix products, AMD ordering, sparse and banded
Cholesky factorizations, Jacobi-preconditioned conjugate gradient (PCG), and
the Takahashi trace for banded systems.

The example targets 0.1. For a source checkout, point each
dependency at the matching directory under `crates/`.

```toml
[dependencies]
linearspan-sparse = "0.1"
linearspan-core = "0.1"
```

The default `simd` feature enables runtime dispatch in the BLAS kernels.
Use `default-features = false` for scalar kernels. If you already use the
`linearspan` crate with its `sparse` feature, import from `linearspan::sparse`.

## Solve a symmetric positive definite system

For repeated right-hand sides, factor once and reuse the Cholesky factor.
For PCG, reuse the scratch buffers and pass the initial guess in `x`.
Cholesky reads only the lower triangle, while PCG multiplies by the matrix
as stored and needs **both triangles**.

```rust
use linearspan_core::{Result, Workspace};
use linearspan_sparse::{CscMat, SparseCholesky, pcg_workspace_bytes};

fn main() -> Result<()> {
    let a = CscMat::from_triplets(2, 2, &[
        (0, 0, 4.0), (0, 1, -1.0),
        (1, 0, -1.0), (1, 1, 3.0),
    ])?;
    let b = [2.0, 5.0];

    let factor = SparseCholesky::factor(&a)?;
    let direct = factor.solve(&b)?;
    assert!((direct[0] - 1.0).abs() < 1e-12);
    assert!((direct[1] - 2.0).abs() < 1e-12);

    let mut scratch = Workspace::with_capacity_bytes(pcg_workspace_bytes(b.len())?)?;
    let mut x = [0.0; 2];
    a.solve_spd_cg_into(&b, &mut x, 1e-12, 10, &mut scratch)?;
    for (actual, expected) in x.iter().zip(direct) {
        assert!((actual - expected).abs() < 1e-11);
    }
    Ok(())
}
```

The same `Workspace` can also serve dense solvers and
`banded_spd_trace_ainv_b_with_workspace`. Use `Workspace::new()` for automatic
growth on the first call. For PCG, a solution rounded back to subnormal
values must still meet the requested relative residual tolerance.

## Three-phase refactorization and multi-RHS solves

`SparseCholesky` automatically selects between a relaxed supernodal path for
wider elimination fronts and a Gershgorin-certified simplicial path for sparse
fronts. When solving a sequence of SPD matrices sharing the same sparsity
pattern, analyze the pattern once with `SymbolicSparseCholesky::analyze`,
update numerical values in place with `refactor_into`, solve multiple
right-hand sides together with `solve_mat_into`, and preallocate a reusable
Takahashi selected inverse with `SparseSelInv::from_symbolic` (iteration-0
zero-allocation `selected_inverse_into`) using a shared `Workspace`.

```rust
use linearspan_core::{Mat, MatRef, Result, Workspace};
use linearspan_sparse::{CscMat, SparseCholesky, SparseSelInv, SymbolicSparseCholesky};

fn main() -> Result<()> {
    let a1 = CscMat::from_triplets(2, 2, &[(0, 0, 4.0), (1, 0, -1.0), (1, 1, 3.0)])?;
    let a2 = CscMat::from_triplets(2, 2, &[(0, 0, 5.0), (1, 0, -1.0), (1, 1, 4.0)])?;

    let sym = SymbolicSparseCholesky::analyze(a1.as_view())?;
    let mut ws = Workspace::new();
    let mut factor = SparseCholesky::factor_with_symbolic(&sym, a1.as_view(), &mut ws)?;

    // Update numeric entries in place on the same sparsity pattern.
    factor.refactor_into(a2.as_view(), &mut ws)?;

    // Solve two right-hand sides as columns of a dense matrix.
    let rhs = MatRef::from_col_major_slice(&[4.0, 3.0, 9.0, 2.0], 2, 2)?;
    let mut out = Mat::try_zeros(2, 2)?;
    factor.solve_mat_into(rhs, out.as_mut(), &mut ws)?;
    assert!((out[(0, 0)] - 1.0).abs() < 1e-12 && (out[(1, 0)] - 1.0).abs() < 1e-12);
    assert!((out[(0, 1)] - 2.0).abs() < 1e-12 && (out[(1, 1)] - 1.0).abs() < 1e-12);

    // Preallocate selected inverse from symbolic analysis for iteration-0 zero-alloc updates.
    let mut sel_inv = SparseSelInv::from_symbolic(&sym)?;
    factor.selected_inverse_into(&mut sel_inv, &mut ws)?;
    assert!(sel_inv.get(0, 0).is_some_and(|v| (v - 4.0 / 19.0).abs() < 1e-12));
    Ok(())
}
```

## Borrow sparse data

`CscView::new` requires a zero-based column pointer array and strictly
increasing `usize` row indices within each column. `CsrView::new` accepts
a nonzero first row pointer and strictly increasing `u32` column indices
within each row. This lets you borrow a row range without renumbering its
pointers or copying the values. Both `CsrView` and `CsrMat` require finite
values. Use `linearspan_core::CsrStorage` for raw datasets with missing values.

```rust
use linearspan_core::Result;
use linearspan_sparse::{CsrView, spmv_csr};

fn main() -> Result<()> {
    let rows = CsrView::new(2, 3, &[7, 9, 10], &[0, 2, 1], &[1.0_f32, 2.0, 3.0])?;
    let last = rows.slice_rows(1..2)?;
    assert_eq!(spmv_csr(last, &[2.0, 4.0, 6.0])?, vec![12.0]);
    Ok(())
}
```

The sparse values above are `f32`. The dense input and result use `f64`.
For multi-output scoring, `spmm_csr_view_into` multiplies a CSR view by
a dense `MatRef<f64>` into a `MatMut<f64>`. Both dense views can use
independent strides and padding. Use `spmm_csr_into` for packed row-major
slices. Both calls validate input values before writing output.

## Count fill for a given ordering

The number of entries in a triangular factor depends on the elimination
order. Use `strict_lnz_for_order` with the actual solver permutation. Store
the original vertex eliminated at step `k` in `perm[k]`. For a star with
three leaves, eliminating the center first joins every pair of leaves.

```rust
use linearspan_sparse::strict_lnz_for_order;

fn main() -> linearspan_core::Result<()> {
    let ptr = [0, 0, 1, 2, 3];
    let rows = [0, 0, 0];
    assert_eq!(strict_lnz_for_order(4, &ptr, &rows, &[0, 1, 2, 3])?, 6);
    assert_eq!(strict_lnz_for_order(4, &ptr, &rows, &[1, 2, 3, 0])?, 3);
    Ok(())
}
```

For LinearSpan's own `amd_order`, `estimated_lnz()` includes the diagonal,
so subtract the dimension for a strict count. Solver memory also includes
the matrix, indices, permutations, work buffers and any separate diagonal.

Requires Rust 1.89 or later. Licensed under MIT or Apache-2.0 at your option.
