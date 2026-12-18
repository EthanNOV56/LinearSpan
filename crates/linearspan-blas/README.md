# linearspan-blas

Use `gemm` for a new matrix or `gemm_into` to compute
`C = beta * C + alpha * A * B` in a caller-provided matrix. This example
multiplies a matrix by its transpose. Add `linearspan-core` alongside
`linearspan-blas` for the input types and workspace.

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

Matrix kernels use `f64`. For `f32` vectors use `dot_f32` or
`widen_f32_to_f64`. The default `simd` feature enables runtime dispatch
on supported processors. Disable default features for scalar kernels.
The optional `rayon` feature enables parallel GEMM.

Requires Rust 1.88 or later. Licensed under MIT or Apache-2.0 at your option.
