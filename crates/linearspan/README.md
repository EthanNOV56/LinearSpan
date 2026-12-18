# LinearSpan

Use `linearspan` to access the matrix types, BLAS kernels and solvers through
one dependency. The dependency below targets the 0.1 release. Before
publication, use the path to `crates/linearspan` in a local checkout.

```toml
[dependencies]
linearspan = "0.1"
```

For a symmetric positive definite matrix, factor once and call `solve`
for each right-hand side.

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

## Choose a solver

The solvers take `f64` inputs. For a nonsingular square system use `Lu`
when you cannot assume symmetry and positive definiteness.

- For least squares, `ColPivQr` selects independent columns and sets
  dependent coefficients to zero. Use `ThinSvd` when you want the
  smallest Euclidean norm among solutions at the chosen rank.
- For sparse symmetric positive definite systems, store the lower triangle
  in `CscMat` for `SparseCholesky`. Supply the full symmetric matrix for
  `CscMat::solve_spd_cg_into`.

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

Requires Rust 1.88 or later. Licensed under MIT or Apache-2.0 at your option.
