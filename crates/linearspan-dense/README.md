# linearspan-dense

Choose `Cholesky` for symmetric positive definite systems, `Lu` for general
nonsingular square systems and `ColPivQr` for least squares. These solvers
work with `f64`. Add `linearspan-core` alongside `linearspan-dense` for the
matrix and column types.

Fit a line through the points (0, 1), (1, 3) and (2, 5). The first column
represents the intercept and the second holds the predictor.

```toml
[dependencies]
linearspan-dense = "0.1"
linearspan-core = "0.1"
```

```rust
use linearspan_core::{Col, MatRef, Result};
use linearspan_dense::ColPivQr;

fn main() -> Result<()> {
    let design = MatRef::from_col_major_slice(&[1.0, 1.0, 1.0, 0.0, 1.0, 2.0], 3, 2)?;
    let y = Col::from_slice(&[1.0, 3.0, 5.0]);
    let qr = ColPivQr::factor_equilibrated(design)?;
    let beta = qr.solve_ls(y.as_ref())?;
    assert!((beta[0] - 1.0).abs() < 1e-13);
    assert!((beta[1] - 2.0).abs() < 1e-13);
    Ok(())
}
```

For spectral analysis use `ThinSvd`, `SymEig`, `GenSymEig` or `RealSchur`.
The `matrix_eq` module includes discrete Lyapunov and Sylvester solvers.
The default `simd` and optional `rayon` features forward to BLAS.

Requires Rust 1.88 or later. Licensed under MIT or Apache-2.0 at your option.
