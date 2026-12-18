<h1 align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/brand/dark/logo.svg">
    <img src="assets/brand/light/logo.svg" width="460" alt="LinearSpan">
  </picture>
</h1>

<p align="center"><em>A basis you can count on.</em></p>

LinearSpan is a pure Rust linear algebra library for dense, sparse and banded
systems. Borrow row-major or column-major buffers, multiply matrices and solve
systems through the `linearspan` crate. Requires Rust 1.88 or later.

[User guide](docs/user-guide/README.md) · [Documentation](docs/README.md) · [Developer guide](docs/developer/README.md)

**Pre-release.** The examples below use a local checkout. See the
[0.1.0 criteria](docs/developer/release-readiness.md) for current status.

## Solve a linear system

To use a local checkout, adjust the dependency path below relative to your
application’s `Cargo.toml`.

```toml
[dependencies]
linearspan = { path = "crates/linearspan" }
```

For a symmetric positive definite (SPD) matrix, use Cholesky. This example solves
`4x + 2y = 6` and `2x + 3y = 5`. Keep the factor to solve for new right-hand sides.

```rust
use linearspan::{Cholesky, ColRef, MatRef, Result};

fn main() -> Result<()> {
    let a = MatRef::from_row_major_slice(&[4.0, 2.0, 2.0, 3.0], 2, 2)?;
    let b = ColRef::from_slice(&[6.0, 5.0]);
    let factor = Cholesky::factor(a)?;
    let x = factor.solve(b)?;
    assert!((x[0] - 1.0).abs() < 1e-14);
    assert!((x[1] - 1.0).abs() < 1e-14);
    Ok(())
}
```

## Borrow a matrix

A row-major buffer stores consecutive rows. For consecutive columns use
`MatRef::from_col_major_slice`. Selecting columns and transposing the view
leave the original buffer in place.

```rust
use linearspan::{MatRef, Result};

fn main() -> Result<()> {
    let data = [1.0_f32, 2.0, 3.0, 4.0, 5.0, 6.0];
    let a = MatRef::from_row_major_slice(&data, 2, 3)?;
    let last_two = a.subcols(1, 2)?;
    assert_eq!(last_two[(1, 0)], 5.0);
    assert_eq!(last_two.transpose()[(0, 1)], 5.0);
    Ok(())
}
```

## Choose an API

The examples in individual crates use direct dependencies. With the
single `linearspan` dependency above, use `linearspan::core`,
`linearspan::blas`, `linearspan::dense` and `linearspan::sparse`
where those examples use `linearspan_core`, `linearspan_blas`,
`linearspan_dense` and `linearspan_sparse`.

| Task | Start with |
| --- | --- |
| Multiply dense matrices | `blas::gemm` for an owned result or `blas::gemm_into` for reusable output and scratch |
| Solve a general nonsingular square system | `Lu::factor`, then `solve` |
| Fit a full-column-rank least-squares model | `ColPivQr::factor_equilibrated`, then `solve_ls` |
| Fit dependent columns | [Basic QR or minimum-norm SVD](docs/user-guide/least-squares.md) |
| Refit a changing design | [Reusable QR, SVD and eigenvalue buffers](crates/linearspan-dense/README.md#refit-a-changing-design) |
| Count symbolic fill for an external elimination order | [`strict_lnz_for_order`](crates/linearspan-sparse/README.md#count-fill-for-a-given-ordering) |
| Compute singular values or symmetric eigenvalues | `ThinSvd` or `SymEig` |
| Solve a sparse SPD system | [Lower CSC for `SparseCholesky` or full CSC for `solve_spd_cg_into`](docs/user-guide/storage.md#sparse-inputs) |
| Solve an SPD system stored by diagonals | `BandedCholesky` |

Dense products and solvers use `f64`. For `f32` data, `blas::dot_f32`
returns `f64` and `blas::widen_f32_to_f64` converts a slice. Dense storage
and CSR/CSC views accept either precision. Sparse products can read `f32`
matrix entries directly and use `f64` for the dense inputs and outputs.
CSR accepts a nonzero first row pointer. CSC column pointers start at zero.

## Cargo features

The defaults are `dense`, `sparse` and `simd`. They require no third-party crates
or native BLAS libraries. With `default-features = false`, core types and scalar
BLAS remain available. Add `features = ["dense", "sparse"]` to keep both solver
families with scalar BLAS. Ensure other dependencies do not enable `simd`.

| Feature | What it enables |
| --- | --- |
| `dense` | Dense factorizations, eigensolvers and matrix equations |
| `sparse` | CSR and CSC matrices, iterative and direct solvers, banded Cholesky |
| `simd` | Runtime dispatch for supported x86-64 AVX2/FMA kernels with scalar fallback |
| `rayon` | Optional Rayon execution for supported operations such as parallel GEMM |
| `serde` | Optional serialization of finite `Mat<f64>` values as `(rows, columns, row_major_data)` |

For repeated products and dense factorizations, pass the token from
[`Par::with_batch`](crates/linearspan-blas/README.md#repeat-products-in-one-batch)
to the workspace-taking calls. This lets a parallel loop enter Rayon once.
Use `Par::Seq` when a caller already parallelizes over panels or dates.

## Documentation

The [documentation index](docs/README.md) gives separate paths for using,
evaluating and contributing to LinearSpan.

- **Using the library** — [choose a solver](docs/user-guide/README.md#choose-a-solver), [borrow buffers and reuse storage](docs/user-guide/storage.md) or [interpret an error](docs/user-guide/README.md#when-a-solve-fails).
- **Checking results** — read the [numerical derivations](docs/developer/architecture/numerics.md) and [benchmark results](docs/developer/verification/benchmarks.md).
- **Contributing** — start with the [developer guide](docs/developer/README.md) for architecture, crate contracts and verification. The [roadmap](docs/developer/roadmap.md) covers work after 0.1.0.

[Report a problem](docs/user-guide/README.md#report-a-problem) with a reproducible calculation.

## License

Licensed under either of [Apache License, Version 2.0](LICENSE-APACHE) or
[MIT license](LICENSE-MIT) at your option.
