# User guide

[Documentation](../README.md) · [Layouts and reuse](storage.md) · [Least squares](least-squares.md)

Use the `linearspan` crate with Rust 1.88 or later. See the
[local dependency and first solve](../../README.md#solve-a-linear-system)
for a checkout. The default build includes dense and sparse solvers and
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
| Columns may differ greatly in magnitude | `EquilibratedLu` or `EquilibratedCholesky` | Choose by the same matrix assumptions. Solve with the original right-hand side. |
| You want a least-squares fit and independent columns | `ColPivQr::factor_equilibrated` | Inspect `rank` and `independent_columns`. Dependent coefficients are zero. |
| The minimum-norm solution matters | `ThinSvd::factor_thin`, then `solve_ls` | Set the relative cutoff once for rank and solve. See [dependent columns](least-squares.md). |
| A is sparse and SPD | `SparseCholesky` or `CscMat::solve_spd_cg_into` | Choose [lower or full CSC](storage.md#sparse-inputs) before building the matrix. |
| A is SPD with a narrow band | `BandedCholesky::factor` | Supply the main diagonal followed by lower bands. Keep the factor for more solves. |

For eigenvalues of a real symmetric matrix use `SymEig`. For `Av = λBv`
with symmetric A and SPD B use `GenSymEig`. For a general real square matrix,
`real_eigenvalues` returns complex roots. The columns of `RealSchur::z`
form an orthogonal Schur basis and need not be individual eigenvectors.

## Check a result

For nonzero b, compute `‖Ax − b‖₂ / ‖b‖₂` with the original matrix and
right-hand side. Use an absolute residual for a zero right-hand side.
A small residual can coexist with large errors in x when A is ill-conditioned.
For least squares check [stationarity](least-squares.md#check-the-fit) instead.

## When a solve fails

Match the [error variant](../../crates/linearspan-core/src/error.rs) to
decide what to inspect. A failed in-place call may have modified its buffer.
Keep a copy if you will need to retry with the original input.

| Error | Inspect |
| --- | --- |
| `InvalidInput` or `DimensionMismatch` | Dimensions, strides, element counts, nonempty requirements and tolerance. |
| `NonFiniteInput` | The reported argument and offset. Resolve missing observations before arithmetic. |
| `SingularMatrix` | Whether your problem permits a rank-deficient solution. If so, specify which [least-squares solution](least-squares.md) you need. |
| `NotPositiveDefinite` | The reported pivot, the stored triangle and the SPD assumption. Adding a diagonal term changes the problem. |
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
