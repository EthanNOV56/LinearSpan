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
`axpy_f32_to_f64`, or `widen_f32_to_f64`. The default `simd` feature forwards
to `linearspan-core/simd` and enables runtime dispatch for `x86_64` AVX-512
(`avx512f+dq+vl+fma`), `x86_64` AVX2+FMA, and `aarch64` NEON kernels with a
pure-safe scalar fallback. Disable default features (`--no-default-features`)
for pure-safe scalar kernels only.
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

## Short-slice BLAS-1 fast-paths

Short vector operations use register-width inline fast-paths and low-overhead
SIMD dispatch while maintaining `0`-ULP scalar/SIMD parity and atomic
fail-closed rollback:

- **`axpy`:** `alpha == ±0.0` is an immediate no-op without reading `x` or
  modifying `y`. For `1 <= len <= 15`, `alpha == ±1.0` runs a zero-dispatch
  inline `0`-ULP vector update (`+=` / `-=`), and general `alpha != ±1.0`
  uses inline hardware FMA on compile-time FMA / `aarch64` NEON targets or
  runtime-dispatched sub-YMM XMM (`1..=3`, no `vzeroupper`) and dual-pipe YMM
  (`4..=15`) short-FMA kernels on portable `x86_64`; longer slices (`>= 16`)
  use alignment-peeled AVX2 (`16..=127`) and AVX-512 (`>= 128`). For tight
  loops over general `alpha` (or `beta` in `xpby`), wrap the outer loop in
  `with_fma(#[inline(always)] || { ... })` so the FMA microkernel inlines
  directly into the hoisted FMA frame.
- **Checked elementwise operations & `xpby`:** `vec_add_into`, `vec_sub_into`,
  `vec_add_in_place`, `vec_sub_in_place`, `scale_into`, and
  `hadamard_mul_into` use register-direct inline staging for `len <= 4`
  (zero external `memcpy`, zero `vzeroupper`) and dispatch `len >= 5` directly
  to register-direct AVX2 / alignment-peeled AVX-512 without stack staging;
  `xpby` uses `1..=3` XMM FMA (`0` `vzeroupper`) and register-direct
  AVX2/AVX-512 above. Every checked operation leaves the destination bitwise
  untouched on any dimension, non-finite, or overflow error.
- **`widen_f32_to_f64`:** Uses inline branchless widening for `len <= 4` and
  enters AVX2 at `len >= 8` (AVX-512 at `len >= 256`).
- **Reductions:** `Tree-16` block reductions (`dot`, `dot_gradual`, `sum`,
  `asum`, `nrm2`, `dot_f32`, `sum_f32_to_f64`) retain their existing SIMD
  cutoffs (`VEC_AVX2_MIN = 16`) unchanged.

## Strided tile transposes

`transpose_tile_col_to_row`, `transpose_tile_row_to_col`,
`transpose_tile_col_to_row_widening`, and `transpose_tile_row_to_col_widening`
transpose strided `f32` and `f64` tiles (with optional `f32 -> f64` widening)
through a single upfront layout and 2D span validation plus capability
dispatch:

- **Bit-preserving SIMD & narrow-dimension handling:** On `x86_64` AVX-512,
  inline zero-boundary EVEX kernels perform `16 × 16` ZMM integer-bit `f32`
  transposes, `8 × 8` ZMM `f64` transposes, and fused `16 × 8` / `8 × 8`
  `f32 -> f64` widening without out-of-line tile helper spills, with narrow
  row/column strips handled via fault-suppressing zero-masked loads (`1..=8`
  and `9..=15`) and unmasked `8 + 4 + 2 + 1` prefix stores so destination
  padding columns are never touched and every IEEE-754 bit pattern (`-0.0`,
  subnormals, `±Inf`, quiet and signaling `NaN` payloads) is preserved
  verbatim. `4 KiB`-page blocking keeps active pages bounded on large
  power-of-two leading dimensions.
- **Multi-ISA fallback:** Hoisted `8 × 8` / `4 × 4` AVX2, `aarch64` NEON, and
  pure-safe hoisted scalar fallbacks provide identical bit-exact results.
- **L1d bank-rotation stride:** Use `l1d_tile_row_stride(ncols)` (`32 -> 33`,
  `64 -> 65`) when allocating row-major destination tiles to avoid L1d cache
  set aliasing across consecutive rows.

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
