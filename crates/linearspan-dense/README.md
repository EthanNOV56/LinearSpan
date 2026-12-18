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

## Refit a changing design

When only the response changes, reuse the same factor. When the design
changes at each step, retain the output buffer and the workspace instead.
The example fits two consecutive three-point windows.

```rust
use linearspan_core::{Col, Mat, Par, Result, Workspace};
use linearspan_dense::{ColPivQr, ColPivQrBuffer};

fn main() -> Result<()> {
    let design = Mat::from_fn(4, 2, |i, j| if j == 0 { 1.0 } else { i as f64 });
    let y = [1.0, 3.0, 5.0, 10.0];
    let mut storage = ColPivQrBuffer::default();
    let mut scratch = Workspace::new();
    let mut beta = Col::zeros(2);
    for (start, slope) in [2.0, 3.5].into_iter().enumerate() {
        let block = design.as_ref().subrows(start, 3)?;
        let rhs = linearspan_core::ColRef::from_slice(&y[start..start + 3]);
        let qr = ColPivQr::factor_equilibrated_into(
            block, None, Par::Seq, &mut storage, &mut scratch,
        )?;
        qr.solve_ls_into(rhs, beta.as_mut(), &mut scratch)?;
        assert!((beta[1] - slope).abs() < 1e-13);
    }
    Ok(())
}
```

Use `factor_into` when the caller already scales columns. Pass `Some(tol)`
for an explicit relative rank threshold. The same ownership pattern applies
to `SymEig::factor_into` with `SymEigBuffer` and `ThinSvd::factor_thin_into`
with `ThinSvdBuffer`. A result borrows its buffer, leaving the workspace free.
Clone the factor to retain it across the next window. Failed calls expose
no partial factor and the next call may reuse both buffers.

After warming each operation at a fixed shape, serial calls reuse heap
storage, including when a zero input is followed by a dense matrix.
Changing shape or parallelism can grow storage. A parallel runtime may
also allocate when accepting work from an external thread.

For a series of parallel fits, enter `Par::with_batch` once. Pass its
token to `ColPivQr::factor_into`, `ColPivQr::factor_equilibrated_into`,
`SymEig::factor_into`, `ThinSvd::factor_thin_into`, `Lu::factor_in_place`
or `Cholesky::factor_in_place` in the loop. The token supports repeated
calls with the same partition budget. Use `Par::Seq` for fits inside
an existing outer parallel loop.

For spectral analysis use `ThinSvd`, `SymEig`, `GenSymEig` or `RealSchur`.
The `matrix_eq` module includes discrete Lyapunov and Sylvester solvers.
The default `simd` and optional `rayon` features forward to BLAS.

Requires Rust 1.88 or later. Licensed under MIT or Apache-2.0 at your option.
