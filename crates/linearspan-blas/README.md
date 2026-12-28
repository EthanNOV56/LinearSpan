# linearspan-blas

Use `gemm` for a new matrix or `gemm_into` to compute
`C = beta * C + alpha * A * B` in a caller-provided matrix. This example
multiplies a matrix by its transpose. Add `linearspan-core` alongside
`linearspan-blas` for the input types and workspace.

The example targets 0.1. For a source checkout, point each
dependency at the matching directory under `crates/`.

```toml
[dependencies]
linearspan-blas = "0.1"
linearspan-core = "0.1"
```

```rust
use linearspan_blas::gemm_into;
use linearspan_core::{Mat, MatRef, Par, Result, Workspace};

fn main() -> Result<()> {
    let a = MatRef::from_row_major_slice(&[1.0, 2.0, 3.0, 4.0], 2, 2)?;
    let mut c = Mat::try_zeros(2, 2)?;
    let mut ws = Workspace::new();
    gemm_into(0.0, c.as_mut(), 1.0, a, a.transpose(), Par::Seq, &mut ws)?;
    assert_eq!(c[(0, 1)], 11.0);
    Ok(())
}
```

Matrix kernels use `f64`. For `f32` vectors use `dot_f32`, `sum_f32_to_f64`,
`axpy_f32_to_f64`, or `widen_f32_to_f64`. The default `simd` feature enables
runtime dispatch for `x86_64` AVX-512 (`avx512f+dq+vl+fma`) and AVX2+FMA and
`aarch64` NEON kernels with a pure-safe scalar fallback. Disable default
features for scalar kernels only.
To enable parallel execution across supported BLAS-3 kernels (such as
GEMM, GEMMT, SYRK, and weighted Gram), add `features = ["rayon"]` to the
`linearspan-blas` dependency.

In-place accumulation kernels (`gemv_into`, `gemv_t_into`, `symv_into`,
`gemm_into`, `gemmt_lower_into`, `gemmt_upper_into`, `syrk_into`) place
`(beta, dst, alpha, ...)` first, matching the `dst = beta * dst + alpha * op(...)`
form. Recursive Level-3 triangular kernels (`trsm_*_in_place` and `trmm_*`)
exploit blocked GEMM updates on larger panels. Rank-1 outer updates
(`ger_into(alpha, x, y, a)`) and BLAS-1 helpers (`axpy`, `widen_f32_to_f64`,
`transpose_tile_col_to_row`) place the destination last.

## Triangular-output products (`gemmt`)

When only one triangle of a square product `C = beta * C + alpha * A * B` is
needed, `gemmt_lower_into` and `gemmt_upper_into` skip the opposite strict
triangle completely (~50% fewer FLOPs than full `gemm`) without reading its
entries.

```rust
use linearspan_blas::gemmt_lower_into;
use linearspan_core::{Mat, MatRef, Par, Result, Workspace};

fn main() -> Result<()> {
    let a = MatRef::from_row_major_slice(&[1.0, 2.0, 3.0, 4.0], 2, 2)?;
    let mut c = Mat::try_zeros(2, 2)?;
    c[(0, 1)] = f64::NAN; // Unread strict upper entry is preserved untouched.
    let mut ws = Workspace::new();
    gemmt_lower_into(0.0, c.as_mut(), 1.0, a, a.transpose(), Par::Seq, &mut ws)?;
    assert_eq!(c[(0, 0)], 5.0);
    assert_eq!(c[(1, 0)], 11.0);
    assert_eq!(c[(1, 1)], 25.0);
    assert!(c[(0, 1)].is_nan());
    Ok(())
}
```

## Pre-validated matrices, gradual underflow, and runtime SIMD dispatch

When an immutable matrix is reused across many `gemv` / `gemv_t` / `gram_xtwx`
/ `gemm` calls, wrap it once in `ValidatedMatRef` or `ValidatedMat` (or
`GemmRhs`) to validate finiteness and classify its magnitude range upfront with
`0`-ULP parity. For workloads that accept IEEE-754 gradual underflow, use
`dot_gradual`, `gemv_gradual_into`, and `gemv_t_gradual_into`. Use `with_fma`
or `with_simd` to run custom numeric closures under runtime-detected hardware
FMA/SIMD features.

```rust
use linearspan_blas::{ValidatedMatRef, dot_gradual, with_simd};
use linearspan_core::{MatRef, Result};

fn main() -> Result<()> {
    let a = MatRef::from_row_major_slice(&[1.0, 2.0, 3.0, 4.0], 2, 2)?;
    let valid_a = ValidatedMatRef::new(a)?;
    let mut y = [0.0; 2];
    valid_a.gemv_into(0.0, &mut y, 1.0, &[1.0, 1.0])?;
    assert_eq!(y, [3.0, 7.0]);

    valid_a.gemv_gradual_into(0.0, &mut y, 1.0, &[1e-300, 1e-300])?;
    assert!((y[0] - 3e-300).abs() <= 1e-314);
    assert_eq!(dot_gradual(&[1e-200, 2.0], &[1e-200, 3.0])?, 6.0);

    let sum = with_simd(|| [1.0_f64, 2.0, 3.0].into_iter().sum::<f64>());
    assert_eq!(sum, 6.0);
    Ok(())
}
```

## Repeat products in one batch

When a calling thread submits many parallel kernels, the runtime can
allocate queue storage even after the matrix workspace is warm.
`Par::with_batch` enters the pool once and supplies a token for the
duration of the loop. Use that token both for sizing and for execution.

```rust
use linearspan_blas::blas3::{gemm_into_with_frame, gemm_workspace_bytes};
use linearspan_core::{Mat, Par, Result, Workspace};

fn main() -> Result<()> {
    let a = Mat::from_fn(128, 128, |i, j| if i == j { 2.0 } else { 0.0 });
    let mut c = Mat::zeros(128, 128);
    Par::Threads(4).with_batch(|batch| -> Result<()> {
        let bytes = gemm_workspace_bytes(128, 128, 128, batch)?;
        let mut ws = Workspace::with_capacity_bytes(bytes)?;
        for scale in [0.5, 1.0, 2.0] {
            gemm_into_with_frame(
                0.0, c.as_mut(), scale, a.as_ref(), a.as_ref(), batch, ws.scope(),
            )?;
            assert_eq!(c[(0, 0)], scale * 4.0);
        }
        Ok(())
    })
}
```

The token is copyable within this closure and cannot cross threads.
Without `rayon`, or when called from another Rayon worker, the batch
runs sequentially. Initial pool entry, larger shapes, changed budgets
and error reporting can allocate. The allocation tests cover successful
warmed calls at a fixed shape and budget.

Requires Rust 1.89 or later. Licensed under MIT or Apache-2.0 at your option.
