# Layouts and reuse

[User guide](README.md) · [Choose a solver](README.md#choose-a-solver)

## Borrow a matrix with padding

Strides count elements. An entry `(i, j)` starts at `i × row_stride +
j × col_stride`. For a packed m × n matrix the strides are `(n, 1)` in
row-major order and `(1, m)` in column-major order. Transposing a view
swaps the dimensions and strides without copying.

This buffer stores two rows of three values with a gap between them.
Compute the two-by-two matrix `AAᵀ` directly from the padded input.

```rust
use linearspan::{Mat, MatRef, Par, Result, Workspace, blas};

fn main() -> Result<()> {
    let data = [1., 2., 3., f64::NAN, 4., 5., 6.];
    let a = MatRef::from_strided_slice(&data, 2, 3, 4, 1)?;
    let mut out = Mat::try_zeros(2, 2)?;
    let mut ws = Workspace::new();
    blas::gemm_into(0., out.as_mut(), 1., a, a.transpose(), Par::Seq, &mut ws)?;
    assert_eq!(out[(0, 0)], 14.);
    assert_eq!(out[(0, 1)], 32.);
    assert_eq!(out[(1, 1)], 77.);
    Ok(())
}
```

The NaN is padding. `as_storage_slice()` includes that gap. To require
packed storage, use `try_as_row_major_slice()` or `try_as_col_major_slice()`.
Mutable strided views also reject overlapping logical entries.

### Choose ownership

| You have | Use | What happens to storage |
| --- | --- | --- |
| A borrowed slice | `MatRef::from_row_major_slice` or `from_col_major_slice` | Borrows the exact shape. |
| An owned `Vec` | `Mat::from_row_major_vec` or `from_col_major_vec` | Adopts its buffer and alignment. |
| A slice you want to copy | `Mat::from_row_major_slice` or `from_col_major_slice` | Copies into aligned storage in the specified order. |
| One contiguous vector | `ColRef::from_slice` or `ColMut::from_slice_mut` | Borrows a column for a solve. |

The dense products and solvers above take `f64`. For `f32` input,
`blas::dot_f32` returns `f64` and `blas::widen_f32_to_f64` converts into a
provided slice.

## Reuse storage

`gemm_into(beta, C, alpha, A, B, …)` computes `C ← beta C + alpha AB`
(and `gemmt_lower_into` / `gemmt_upper_into` update only the requested
triangle of a square `C`). Use `beta = 0` to overwrite C or `beta = 1`
to add to it. Keep the output and `Workspace` across calls. `Workspace`
provides 64-byte-aligned scratch for all `WorkspaceScalar` types (`u8`,
`u16`, `u32`, `u64`, `i32`, `i64`, `usize`, `f32`, and `f64`) and can be
shared across sequential dense, BLAS, and sparse operations. Larger
problems or a new thread budget can require more scratch space.

Owned convenience entry points (`Cholesky::factor`, `Lu::factor`, etc.)
internally draw from a bounded per-thread TLS `Workspace` pool (capped at
16 MiB per thread). For zero-allocation hot loops and multi-operator
pipelines, see [Multi-operator composition](composition.md).

For a fixed matrix and changing right-hand sides, keep the factor too.
The following example solves two systems with a single Cholesky factor
and one output array. It requires `dense`.

```rust
use linearspan::{Cholesky, MatRef, Result};

fn main() -> Result<()> {
    let a = MatRef::from_row_major_slice(&[4., 2., 2., 3.], 2, 2)?;
    let factor = Cholesky::factor(a)?;
    let mut out = [0.; 2];
    for (b, expected) in [([6., 5.], [1., 1.]), ([4., 2.], [1., 0.])] {
        factor.solve_into(b.as_slice().into(), out.as_mut_slice().into())?;
        for i in 0..2 {
            assert!((out[i] - expected[i]).abs() < 1e-13);
        }
    }
    Ok(())
}
```

Use `Par::Seq` inside an external parallel loop. To submit repeated
parallel work from one thread, enable `rayon` and use
[`Par::with_batch`](../../crates/linearspan-blas/README.md#repeat-products-in-one-batch).
Pass its scoped token to the calls that accept it.

## Sparse inputs

- **CSC for SPD solves.** `SparseCholesky` reads only the lower triangle.
  Jacobi-PCG requires both triangles. For example, a lower-only CSC
  representation of the matrix above needs the entries (0,0), (1,0) and
  (1,1). For PCG also store (0,1) with the same value as (1,0).
  To check a residual with `sparse::spmv_csc`, supply the full matrix.
  See [both solves on the same matrix](../../crates/linearspan-sparse/README.md#solve-a-symmetric-positive-definite-system).
- **Banded SPD.** Supply the main diagonal first and then each lower
  diagonal in turn. The compact bands of the same matrix are
  `[4., 3.]` and `[2.]`.
- **CSR for rows.** `CsrView` accepts row pointers with a nonzero starting
  offset. `CscView` requires column pointers starting at zero. Use
  `CsrStorage` to preserve missing-value markers. Resolve non-finite entries
  before constructing a numerical [CSR view](../../crates/linearspan-sparse/README.md#borrow-sparse-data).
