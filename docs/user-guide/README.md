# User guide

[Documentation](../README.md) · [Layouts and reuse](storage.md) · [Multi-operator composition](composition.md) · [Least squares](least-squares.md)

Use the `linearspan` crate with Rust 1.88 or later. Start with
[installation and a first solve](../../README.md#solve-a-linear-system)
or browse the [API reference](https://docs.rs/linearspan/latest/linearspan/).
The default build includes dense and sparse solvers and
runtime SIMD dispatch. It needs no native BLAS installation. See the
[feature table](../../README.md#cargo-features) to select a smaller build.

## Choose a solver

Start with the mathematical property you can guarantee. For a linear
system `Ax = b`, factor A once and solve for each b. Use `solve_mat` on a
dense factor when several right-hand sides are available as columns.

| What you know | Start with | Check before interpreting the answer |
| --- | --- | --- |
| A is square and nonsingular | `Lu::factor` | Use `log_abs_det` for the determinant sign and logarithmic magnitude. |
| A is symmetric positive definite (SPD) | `Cholesky::factor` | Supply the lower triangle. A nonpositive pivot fails. |
| A is square with widely varying row or column scales | `EquilibratedLu` or `EquilibratedCholesky` | Choose by the same matrix assumptions. Solve with the original right-hand side. |
| A is diagonal-plus-low-rank SPD (`D + α BᵀB` or `D + U M Uᵀ`) | `LowRankWoodbury::factor_low_rank_plus_diag` or `factor_general` | Factors in `O(N r² + r³)` without forming `N × N`; exposes `log_det()` and `solve_mat_into`. |
| You need a weighted orthogonal complement projection onto `(E + span(X))⊥_W` | `WeightedOrthogonalProjector::build` with `IndicatorSubspace` | Projects vectors (`project_in_place`) or matrices (`project_mat_into`) without materializing `[E, X]`. |
| You want a least-squares solution and independent columns | `ColPivQr::factor_equilibrated` | Inspect `rank` and `independent_columns`. Dependent coefficients are zero. |
| The minimum-norm solution matters | `ThinSvd::factor_thin`, then `solve_ls` | Set the relative cutoff once for rank and solve. See [dependent columns](least-squares.md). |
| You need only eigenvalues or singular values | `SymEig::eigenvalues_only*` or `ThinSvd::singular_values_only*` | Skips basis accumulation when eigenvectors or singular vectors are unneeded. |
| A is sparse and SPD | `SparseCholesky` or `CscMat::solve_spd_cg_into` | Choose [lower or full CSC](storage.md#sparse-inputs). Reuse symbolic analysis with `SymbolicSparseCholesky`, `refactor_into`, and `solve_mat_into`. |
| A is SPD with a narrow band | `BandedCholesky::factor` | Supply the main diagonal followed by lower bands. Keep the factor for more solves. |

For eigenvalues of a real symmetric matrix use `SymEig`. For `Av = λBv`
with symmetric A and SPD B use `GenSymEig` (blocked triangular reductions).
Fill **both triangles** of each input. These solvers average each off-diagonal
pair. For example, the lower triangle of `[[4, 0], [2, 3]]` gives Cholesky an
off-diagonal value of 2. The symmetric eigensolvers see (2 + 0) / 2 = 1.

For a general real square matrix,
`real_eigenvalues` returns complex roots. The columns of `RealSchur::z`
form an orthogonal Schur basis and need not be individual eigenvectors.

## Check a result

For nonzero b, compute `‖Ax − b‖₂ / ‖b‖₂` with the original matrix and
right-hand side. Use an absolute residual for a zero right-hand side.
A small residual can coexist with large errors in x when A is ill-conditioned.
For least squares check [stationarity](least-squares.md#check-the-fit) instead.

For a dense Cholesky solve with only the lower triangle filled, use
`blas::symv_into` for the residual. It reads the same triangle as the
factorization. A general matrix product uses every entry.

```rust
use linearspan::{Cholesky, ColRef, MatRef, Result, blas, l2_norm};

fn main() -> Result<()> {
    let a = MatRef::from_row_major_slice(&[4., 0., 2., 3.], 2, 2)?;
    let b = [6., 5.];
    let x = Cholesky::factor(a)?.solve(ColRef::from_slice(&b))?;
    let mut residual = b;
    blas::symv_into(-1., &mut residual, 1., a, x.as_slice())?;
    assert!(l2_norm(&residual) / l2_norm(&b) < 1e-13);
    Ok(())
}
```

## When subtracting a fitted trend

An HP filter computes the cycle by subtracting the fitted trend from
the observations. Small errors in the trend can dominate this difference.
Keep the original bands and use `solve_refined_into` for those solves.
Reuse the factor, output and workspace across series with the same matrix.

```rust
use linearspan::{BandedCholesky, Result, Workspace};

fn main() -> Result<()> {
    let bands: &[&[f64]] = &[
        &[14401., 72001., 86401., 72001., 14401.],
        &[-28800., -57600., -57600., -28800.],
        &[14400.; 3],
    ];
    let factor = BandedCholesky::factor(bands)?;
    let mut trend = [0.; 5];
    let mut ws = Workspace::new();
    factor.solve_refined_into(bands, &[10.; 5], &mut trend, &mut ws)?;
    assert_eq!(trend, [10.; 5]);
    Ok(())
}
```

## When a solve fails

Match the [error variant](../../crates/linearspan-core/src/error.rs) to
decide what to inspect. A failed in-place call may have modified its buffer.
Keep a copy if you will need to retry with the original input.

| Error | Inspect |
| --- | --- |
| `InvalidInput` or `DimensionMismatch` | Dimensions, strides, element counts, nonempty requirements and tolerance. PCG requires matching entries in both triangles. |
| `NonFiniteInput` | The named input and its zero-based index. Dense matrix validation uses `column × nrows + row` even for row-major data. CSR and CSC views count from the start of their values slice. |
| `SingularMatrix` | Whether your problem permits a rank-deficient solution. If so, specify which [least-squares solution](least-squares.md) you need. |
| `NotPositiveDefinite` | Check the stored triangle and the SPD assumption. Cholesky reports a failed pivot. PCG can flag a diagonal entry or a step with nonpositive curvature. |
| `ConvergenceFailure` | The algorithm, iteration count and residual. For iterative solves inspect conditioning and the requested tolerance. |
| `NumericalInstability` | Units and representable range. Check whether scaling or a different basis is justified. |
| `AllocationFailed` | Requested dimensions and storage. Reuse a [workspace](storage.md#reuse-storage) across calls. |

## Report a problem

If a calculation fails, [open an issue](https://github.com/EthanNOV56/LinearSpan/issues)
with the smallest Rust example that reproduces it. Include the LinearSpan
version, features, matrix dimensions and layout, expected result and actual
output or error. For accuracy problems, include the residual and tolerance.
For performance problems, include your CPU, build profile, thread count and
timing method. Use synthetic inputs if your data are private.
