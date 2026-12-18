# Least squares with dependent columns

[User guide](README.md) · Requires the `dense` feature

If two columns are identical, the fitted response depends only on the sum of
their coefficients. A solver can fit the data well and still return different
coefficients from another solver. Choose what you want the coefficients to mean.

- **Keep independent columns.** `ColPivQr` returns a basic solution. It sets
  dropped coordinates to zero and reports the retained original indices.
- **Minimize coefficient length.** `ThinSvd` returns the minimum Euclidean
  norm solution at the chosen rank cutoff. For identical columns it splits
  their contribution equally.

## Fit the same data both ways

Let both columns be `[1, 2, 3]`. The observations `[3, 2, 7]` contain
the signal `[2, 4, 6]` and noise `[1, −2, 1]` orthogonal to the columns.
The optimum coefficient sum is two.

```rust
use linearspan::{ColPivQr, ColRef, MatRef, Result, ThinSvd};

fn main() -> Result<()> {
    let a = MatRef::from_row_major_slice(&[1., 1., 2., 2., 3., 3.], 3, 2)?;
    let b = ColRef::from_slice(&[3., 2., 7.]);

    let qr = ColPivQr::factor_equilibrated(a)?;
    let basic = qr.solve_ls(b)?;
    assert_eq!(qr.rank(), 1);
    let kept = qr.independent_columns()[0];
    assert!((basic[kept] - 2.).abs() < 1e-13);
    assert_eq!(basic[1 - kept], 0.);

    let svd = ThinSvd::factor_thin(a)?;
    let cutoff = None;
    let shortest = svd.solve_ls(b, cutoff)?;
    assert_eq!(svd.rank(cutoff)?, 1);
    for &value in shortest.as_slice() {
        assert!((value - 1.).abs() < 1e-13);
    }
    Ok(())
}
```

A tied pivot can select either column. Use `independent_columns()` to
interpret the result. If you need a unique coefficient vector, check
`qr.rank() == a.ncols()`. A wide matrix can have `qr.is_full_rank() == true`
and still have more columns than independent equations.

Equilibrated QR estimates rank from the diagonal of R after scaling the
columns. SVD uses the singular values of the supplied matrix. The two
estimates can differ for nearly dependent or unevenly scaled columns.

For the SVD, `None` uses a relative tolerance of
`max(rows, columns) × f64::EPSILON`. Only singular values strictly above
that fraction of the largest singular value contribute. An explicit
`Some(tol)` should reflect the resolution of your inputs. Scaling columns
can change the minimum-norm solution in the original variables.

## Check the fit

For an ordinary least-squares solution, the residual `r = b − Ax` should
be orthogonal to the columns of A. In the example, `Aᵀr = 0` and
`‖r‖₂² = 6`. For a truncated solution, check orthogonality against the
retained subspace. A minimum-norm solution must also be orthogonal to the
discarded right singular directions.

When only b changes, reuse the factor and call `solve_ls` again. For many
responses, use `solve_ls_mat` with one response per column. When A changes
too, [reuse factor buffers](../../crates/linearspan-dense/README.md#refit-a-changing-design).
For a full-rank design with noisy observations and near dependencies, see
[residual refinement](../../crates/linearspan-dense/README.md#fit-nearly-dependent-columns-with-noisy-observations).

To form a Moore–Penrose pseudoinverse of A use `ThinSvd::pinv`. The QR
method `xtx_pinv` works on the Gram matrix of the retained columns and
places zeros in dropped coordinates. See [the derivation](../developer/architecture/numerics.md#what-does-xtx_pinv-return).
