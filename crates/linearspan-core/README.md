# linearspan-core

Borrow a matrix with `MatRef`, modify it through `MatMut` or own it with `Mat`.
All three support `f32` and `f64`. A submatrix keeps the parent strides, so
the selected elements can have gaps in physical storage.

The example targets 0.1. For a source checkout, use a
path dependency pointing to `crates/linearspan-core`.

```toml
[dependencies]
linearspan-core = "0.1"
```

```rust
use linearspan_core::{MatRef, Result};

fn main() -> Result<()> {
    let data = [1.0_f32, 2.0, 3.0, 4.0, 5.0, 6.0];
    let a = MatRef::from_row_major_slice(&data, 2, 3)?;
    let last_two = a.subcols(1, 2)?;
    assert_eq!(last_two[(1, 0)], 5.0);
    assert_eq!(last_two.transpose()[(0, 1)], 5.0);
    Ok(())
}
```

Use `Mat::from_row_major_vec` or `Mat::from_col_major_vec` to adopt an existing
allocation. The corresponding `Mat` slice constructors copy the data.
`Workspace` supplies reusable scratch storage for BLAS and solver calls.

`CsrStorage` borrows CSR datasets and checks the row pointers and column
indices. Nested row slices retain the original pointer offsets and preserve
all value bits, including NaN payloads, infinities and signed zeros.

The default feature set is empty. Enable `serde` for finite `Mat<f64>`
serialization or `rayon` for parallel chunk execution.

Use `Par::with_batch` when one thread submits many operations. Its
`Execution` token can be passed to `execute_chunks` or a workspace-backed
BLAS or dense kernel. Ordinary `Par` arguments keep the nesting guard.
A batch started inside a Rayon worker stays sequential.

Requires Rust 1.88 or later. Licensed under MIT or Apache-2.0 at your option.
