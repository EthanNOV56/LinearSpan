# LinearSpan

Use `linearspan` to access the matrix types, BLAS kernels and solvers through
one dependency. The example targets 0.1. For a source checkout, use a
path dependency pointing to `crates/linearspan`.

```toml
[dependencies]
linearspan = "0.1"
```

For a symmetric positive definite matrix, factor once and call `solve`
for each right-hand side.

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

## Choose a solver

The solvers take `f64` inputs. For a nonsingular square system use `Lu`
when you cannot assume symmetry and positive definiteness.

- For least squares, `ColPivQr` selects independent columns and sets
  dependent coefficients to zero. Use `ThinSvd` when you want the
  smallest Euclidean norm among solutions at the chosen rank.
- For diagonal-plus-low-rank SPD systems (`D + α BᵀB` or `D + U M Uᵀ`),
  use `LowRankWoodbury` (`factor_low_rank_plus_diag` / `factor_general`,
  `solve*`, `log_det`).
- For weighted orthogonal complement projections onto
  `(E + span(X))⊥_W`, use `WeightedOrthogonalProjector` with
  `IndicatorSubspace`.
- For spectra without eigenvectors or singular vectors, call
  `SymEig::eigenvalues_only*` or `ThinSvd::singular_values_only*`. Use
  `GenSymEig` for `Av = λBv` and `blas::gemmt_lower_into` /
  `gemmt_upper_into` for triangular-output products.
- For sparse symmetric positive definite systems, store the lower triangle
  in `CscMat` for `SparseCholesky` (with `SymbolicSparseCholesky`,
  `refactor_into`, and blocked `solve_mat_into`). Supply the full symmetric
  matrix for `CscMat::solve_spd_cg_into`.
- Share one reusable `Workspace` across sequential `*_into` / `*_in_place`
  operations for zero-allocation hot loops, and pass `Par::Seq` inside
  outer-parallel loops.

## Cargo features

The defaults are `dense`, `sparse` and `simd`. They require no third-party crates,
no `build.rs`, and no native BLAS libraries, with `#![forbid(unsafe_code)]` across
the solver and facade crates. With `default-features = false`, core types and
scalar BLAS remain available. Add `features = ["dense", "sparse"]` to keep both
solver families with scalar BLAS. Ensure other dependencies do not enable `simd`.

| Feature | What it enables |
| --- | --- |
| `dense` | Dense factorizations, eigensolvers, structured projectors, Woodbury and matrix equations |
| `sparse` | CSR and CSC matrices, iterative and direct solvers, banded Cholesky |
| `simd` | Runtime dispatch for `x86_64` AVX2/FMA and `aarch64` NEON kernels with pure-safe scalar fallback |
| `rayon` | Optional Rayon execution for supported operations such as parallel GEMM and factorizations |
| `serde` | Optional serialization of finite `Mat<f64>` values as `(rows, columns, row_major_data)` |

Requires Rust 1.88 or later. Licensed under MIT or Apache-2.0 at your option.
