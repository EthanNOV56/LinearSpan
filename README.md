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
use linearspan::{Cholesky, Col, MatRef, Result};

fn main() -> Result<()> {
    let a = MatRef::from_row_major_slice(&[4.0, 2.0, 2.0, 3.0], 2, 2)?;
    let b = Col::from_slice(&[6.0, 5.0]);
    let factor = Cholesky::factor(a)?;
    let x = factor.solve(b.as_ref())?;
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

| Task | Start with |
| --- | --- |
| Multiply dense matrices | `blas::gemm` for an owned result or `blas::gemm_into` for reusable output and scratch |
| Solve a general nonsingular square system | `Lu::factor`, then `solve` |
| Fit a full-column-rank least-squares model | `ColPivQr::factor_equilibrated`, then `solve_ls` |
| Refit a changing design | [Reusable QR, SVD and eigenvalue buffers](crates/linearspan-dense/README.md#refit-a-changing-design) |
| Count symbolic fill for an external elimination order | [`strict_lnz_for_order`](crates/linearspan-sparse/README.md#count-fill-for-a-given-order) |
| Compute singular values or symmetric eigenvalues | `ThinSvd` or `SymEig` |
| Solve a sparse SPD system | `SparseCholesky` for CSC input or `solve_spd_cg_into` for iterative solution |
| Solve an SPD system stored by diagonals | `BandedCholesky` |

Dense storage and CSR/CSC views support `f32` and `f64`. Matrix multiplication
and solvers use `f64`. For single-precision input, `blas::dot_f32` returns
`f64` and `blas::widen_f32_to_f64` converts a slice. Only CSR accepts offsets
relative to the first pointer. CSC column pointers must start at zero.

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

- [Numerical decisions, derivations and counterexamples](docs/NUMERICS.md)
- [Architecture and memory model](docs/ARCHITECTURE.md)
- [Measured performance and numerical accuracy](docs/benchmarks.md)
- [Linear algebra regressions from faer, ndarray, nalgebra, NumPy and SciPy](docs/developer/upstream-regressions.md)
- [Release criteria and caller coverage](docs/developer/release-readiness.md)
- [Core types](crates/linearspan-core/README.md) and [BLAS kernels](crates/linearspan-blas/README.md)
- [Dense solvers](crates/linearspan-dense/README.md) and [sparse solvers](crates/linearspan-sparse/README.md)

## Verification

```bash
just check      # fmt, clippy (-D warnings), policy guard, cargo-deny, rustdoc, cargo check
just msrv       # verify Rust 1.88 MSRV across all publishable crates
just test       # workspace unit, integration, and doc tests
just miri       # Miri strict-provenance checks on L0/L1 crates
just miri-avx2  # Miri strict-provenance + AVX2+FMA checks on L1 SIMD kernels
just bench --oracles    # NIST StRD and faer differential checks
just bench --scipy      # independent comparisons via python3 with NumPy and SciPy
just bench --bench-small  # single-thread small matrix timings
just bench-ecosystem --smoke  # quick four-library integration check, requires NumPy
just bench-ecosystem --scipy  # dense, banded, sparse and matrix equation timings
```

## License

Licensed under either of [Apache License, Version 2.0](LICENSE-APACHE) or
[MIT license](LICENSE-MIT) at your option.
