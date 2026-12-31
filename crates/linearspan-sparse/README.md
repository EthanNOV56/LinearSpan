# linearspan-sparse

Solve sparse and banded linear systems in pure Rust. This crate provides CSR
and CSC storage, sparse matrix products, AMD and COLAMD fill-reducing
orderings, sparse and banded Cholesky factorizations, nonsymmetric sparse LU
factorization (`SparseLu`), Jacobi-preconditioned conjugate gradient (PCG), and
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

## Nonsymmetric sparse LU factorization and COLAMD ordering

For general nonsymmetric square CSC matrices, `colamd_order` and
`colamd_order_csc` compute fill-reducing column permutations (`ColamdOrder`)
over the bipartite quotient graph without forming `A^T A`. `SymbolicSparseLu`
caches the column permutation, column elimination tree, and sparsity pattern
for repeated factorizations, while `SparseLu` computes a pure-safe
**supernodal left-looking panel LU** factorization `P D_r A D_c Q = L U`
(panel width 32, relaxed supernodes with `linearspan-blas` BLAS-3 `GEMM`
updates, SoA panel workspace, `ORDINARY_L21_FLAG` exact-GEMM range guard with
gradual-underflow fallback, targeted Eisenstat–Liu symmetric pruning,
threshold partial pivoting with default `pivot_tol = 0.1` and strict partial
pivoting at `1.0`, automatic power-of-two binary equilibration on extreme
scales, exact-compensated `log_abs_det()` and `det_sign()`, and zero-allocation
`4×4` register-tiled supernodal `solve_into`, `solve_transpose_into`, and
`solve_mat_into`, with an automatic `O(n)`-workspace 1-column simplicial
fallback for tiny or strictly low-degree chain matrices).

When refactoring a valid unscaled supernodal factor on the same CSC sparsity
pattern, `refactor_into` first attempts a fail-closed `SamePattern_SameRowPerm`
in-place static-pivot fast path (reusing the existing supernode layout and row
permutation with zero DFS and zero extra workspace bytes), automatically
bailing out to dynamic supernodal panel LU on any missing fill,
threshold-pivot violation, or numerical instability. Upfront dimension,
`pivot_tol`, pattern-mismatch, or workspace-allocation errors preserve the
prior valid factorization; if numeric elimination fails (e.g.
`Error::SingularMatrix`), the factor is marked invalid (`log_abs_det()`
returns `NaN`, `det_sign()` returns `0`, and subsequent solves fail closed
with `Error::InvalidInput`) until a later `refactor_into` succeeds.

```rust
use linearspan_core::{Result, Workspace};
use linearspan_sparse::{CscMat, SparseLu, SymbolicSparseLu, colamd_order_csc};

fn main() -> Result<()> {
    let a1 = CscMat::from_triplets(2, 2, &[
        (0, 0, 2.0), (0, 1, 3.0),
        (1, 0, 1.0), (1, 1, 4.0),
    ])?;
    let a2 = CscMat::from_triplets(2, 2, &[
        (0, 0, 3.0), (0, 1, 1.0),
        (1, 0, 2.0), (1, 1, 5.0),
    ])?;

    let order = colamd_order_csc(a1.as_view())?;
    assert_eq!(order.len(), 2);

    let sym = SymbolicSparseLu::analyze(&a1)?;
    let mut ws = Workspace::with_capacity_bytes(
        sym.factor_workspace_bytes()?.max(sym.solve_workspace_bytes()?),
    )?;
    let mut lu = SparseLu::factor_with_symbolic(&sym, a1.as_view(), 0.1, &mut ws)?;
    assert_eq!(lu.det_sign(), 1);
    assert!((lu.log_abs_det() - 5.0_f64.ln()).abs() < 1e-13);

    // Refactor in place on the same CSC sparsity pattern.
    lu.refactor_into(a2.as_view(), 0.1, &mut ws)?;
    assert_eq!(lu.det_sign(), 1);
    assert!((lu.log_abs_det() - 13.0_f64.ln()).abs() < 1e-13);

    let mut x = [0.0; 2];
    lu.solve_into(&[5.0, 12.0], &mut x, &mut ws)?;
    assert!((x[0] - 1.0).abs() < 1e-12 && (x[1] - 2.0).abs() < 1e-12);

    let mut xt = [0.0; 2];
    lu.solve_transpose_into(&[7.0, 11.0], &mut xt, &mut ws)?;
    assert!((xt[0] - 1.0).abs() < 1e-12 && (xt[1] - 2.0).abs() < 1e-12);
    Ok(())
}
```

Requires Rust 1.89 or later. Licensed under MIT or Apache-2.0 at your option.
