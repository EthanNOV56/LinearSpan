# linearspan-sparse

Solve sparse and banded linear systems in pure Rust. This crate provides CSR
and CSC storage, sparse matrix products, AMD ordering, sparse and banded
Cholesky factorizations, Jacobi-preconditioned conjugate gradient (PCG), and
the Takahashi trace for banded systems.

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
use linearspan_core::Workspace;
use linearspan_sparse::{CscMat, SparseCholesky, pcg_workspace_bytes};

fn main() -> Result<(), Box<dyn std::error::Error>> {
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

## Borrow sparse data

`CscView::new` requires a zero-based column pointer array and strictly
increasing `usize` row indices within each column. `CsrView::new` accepts
a nonzero first row pointer and strictly increasing `u32` column indices
within each row. This lets you borrow a row range without renumbering its
pointers or copying the values. Both `CsrView` and `CsrMat` require finite
values. Use `linearspan_core::CsrStorage` for raw datasets with missing values.

```rust
use linearspan_sparse::{CsrView, spmv_csr};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let rows = CsrView::new(2, 3, &[7, 9, 10], &[0, 2, 1], &[1.0, 2.0, 3.0])?;
    let last = rows.slice_rows(1..2)?;
    assert_eq!(spmv_csr(last, &[2.0, 4.0, 6.0])?, vec![12.0]);
    Ok(())
}
```

For multi-output scoring, `spmm_csr_view_into` multiplies a CSR view by
a dense `MatRef<f64>` into a `MatMut<f64>`. Both dense views can use
independent strides and padding. Use `spmm_csr_into` for packed row-major
slices. Both calls validate input values before writing output.

Licensed under MIT or Apache-2.0.
