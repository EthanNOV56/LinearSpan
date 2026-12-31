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
allocation (`Mat::try_from_elem_row_major` and `Mat::try_from_elem_row_major_vec`
fill row-major storage fallibly). The corresponding `Mat` slice constructors
copy the data.

## Exact summation and error-free transformations

`ExactAccumulator` (35 limbs, 2,240 bits/sign) provides exact summation with
`add_slice`, `add_weighted_u64`, and single-RNE `u128` division
`finalize_div_u128`. Error-free transformations (`two_sum`, `quick_two_sum`,
`two_prod`, `two_prod_fma`, `two_prod_in_range`, `two_sqr`, `two_sqr_fma`) and
`exact::sum_triple_products_gradual` avoid software `fma@PLT` calls on portable
builds while matching IEEE-754 FMA bit-for-bit.

```rust
use linearspan_core::{
    Result, exact::sum_triple_products_gradual, two_prod_in_range, two_sqr_fma,
};

fn main() -> Result<()> {
    let x = 1.0 + 2.0_f64.powi(-27);
    let (p, e) = two_prod_in_range(x, x);
    assert!(p > 1.0 && e > 0.0);
    let (sq, sq_err) = two_sqr_fma(3.0);
    assert_eq!((sq, sq_err), (9.0, 0.0));
    let s = sum_triple_products_gradual([[1.0, 2.0, 3.0], [4.0, 5.0, -1.0]])?;
    assert_eq!(s, -14.0);
    Ok(())
}
```

## Reusable `Workspace` scratch

`Workspace` supplies 64-byte-aligned bump scratch storage for BLAS and solver
calls. A single `Workspace` can be shared across sequential operations—its
high-water mark grows once during warm-up and subsequent fixed-shape iterations
perform zero heap allocations. `WorkspaceScalar` supports `u8`, `u16`, `u32`,
`u64`, `i32`, `i64`, `usize`, `f32`, `f64`, and `Complex64` slices from the
same arena.

```rust
use linearspan_core::{Result, Workspace};

fn main() -> Result<()> {
    let mut ws = Workspace::with_capacity_bytes(1024)?;
    {
        let frame = ws.scope();
        let (flags, frame) = frame.try_alloc_zeroed::<u8>(8)?;
        let (idx, frame) = frame.try_alloc_zeroed::<u32>(4)?;
        let (vals, _frame) = frame.try_alloc_zeroed::<f64>(4)?;
        flags[0] = 1;
        idx[0] = 7;
        vals[0] = 3.5;
        assert_eq!((flags[0], idx[0], vals[0]), (1, 7, 3.5));
    }
    // Dropping the scope reclaims the bump pointer for the next operation.
    let (next, _) = ws.scope().try_alloc_zeroed::<i64>(4)?;
    assert_eq!(next, &[0, 0, 0, 0]);
    Ok(())
}
```

Convenience owned entry points in higher crates share a bounded per-thread
thread-local `Workspace` pool (capped at 16 MiB per thread) to avoid repeated
heap churn without unbounded scratch retention. Prefer explicit `*_into` /
`*_in_place` calls with a caller-owned `Workspace` inside performance-critical
loops.

`CsrStorage` borrows CSR datasets and checks the row pointers and column
indices. Nested row slices retain the original pointer offsets and preserve
all value bits, including NaN payloads, infinities and signed zeros.

## Finite slice and matrix validation

`validate_finite_slice`, `validate_finite_slice_named`,
`validate_finite_slice_f32`, `validate_finite_slice_f32_named`,
`validate_finite_mat`, and `validate_finite_mat_named` verify that every
element is finite (`!is_nan() && !is_infinite()`) with zero heap allocations
on clean inputs.

With the default `simd` feature enabled, long scans use runtime-dispatched
4-ISA ascending block-wise integer-bit validation (`x86_64` AVX-512, `x86_64`
AVX2, `aarch64` NEON, and a pure-safe scalar fallback). Because every backend
inspects raw IEEE-754 integer bit patterns without floating-point operations,
signaling `NaN` payloads never raise floating-point exceptions. Any non-finite
input stops at the first failing block and reports `Error::NonFiniteInput` at
the exact earliest index (and for matrices, the deterministic earliest
column-major linear offset `col * nrows + row` independent of physical layout
or stride padding).

## Feature flags

`simd` is enabled by default (`default = ["simd"]`, `simd = []`, zero external
dependencies). Disable default features (`--no-default-features`) to compile
the 100% pure-safe scalar validation fallback. Optional external-dependency
features are off by default: enable `serde` for finite `Mat<f64>`
serialization or `rayon` for parallel chunk execution.

Use `Par::with_batch` when one thread submits many operations. Its
`Execution` token can be passed to `execute_chunks` or a workspace-backed
BLAS or dense kernel. Ordinary `Par` arguments keep the nesting guard.
A batch started inside a Rayon worker stays sequential.

Requires Rust 1.89 or later. Licensed under MIT or Apache-2.0 at your option.
