# linearspan-vml

Zero-dependency pure-Rust SIMD vector math library for LinearSpan, providing
contiguous slice kernels for `exp`, `expm1`, `ln`, `log1p`, `sqrt`, `pow`, and
`pow_scalar` over `f64` and `f32`.

## Quick start

```toml
[dependencies]
linearspan-vml = "0.1"
```

```rust
use linearspan_vml::{
    Result, exp_f64_into, ln_f64_in_place, pow_f64_into, pow_scalar_f64_in_place,
};

fn main() -> Result<()> {
    let src = [0.0_f64, 1.0, -1.0, 2.0];
    let mut dst = [0.0_f64; 4];
    exp_f64_into(&src, &mut dst)?;
    ln_f64_in_place(&mut dst);
    for (&x, &y) in src.iter().zip(&dst) {
        assert!((x - y).abs() < 1e-14);
    }

    let bases = [2.0_f64, 3.0, 4.0, 9.0];
    let exps = [3.0_f64, 2.0, 0.5, 0.5];
    let mut out = [0.0_f64; 4];
    pow_f64_into(&bases, &exps, &mut out)?;
    assert!((out[0] - 8.0).abs() < 1e-14 && (out[2] - 2.0).abs() < 1e-14);
    pow_scalar_f64_in_place(&mut out, 0.5);
    assert!((out[1] - 3.0).abs() < 1e-14);
    Ok(())
}
```

## API surface (Phases 1–2, 28 functions)

All 28 public functions follow a uniform zero-allocation slice contract
(`CountingAllocator == 0`):

- Out-of-place (`*_into`): validates slice lengths before writing any byte of
  `dst`, returning `VmlError::LengthMismatch` on mismatch.
- In-place (`*_in_place`): transforms `buf` lane by lane (`pow_{f64,f32}_in_place`
  validates `exp.len() == base.len()` first).

Supported operations for both `f64` and `f32`:

| Operation | Out-of-place | In-place | Accuracy |
| :--- | :--- | :--- | :--- |
| $e^x$ | `exp_{f64,f32}_into` | `exp_{f64,f32}_in_place` | `< 1.0 ULP` |
| $e^x - 1$ | `expm1_{f64,f32}_into` | `expm1_{f64,f32}_in_place` | `< 1.0 ULP` |
| $\ln(x)$ | `ln_{f64,f32}_into` | `ln_{f64,f32}_in_place` | `< 1.0 ULP` |
| $\ln(1 + x)$ | `log1p_{f64,f32}_into` | `log1p_{f64,f32}_in_place` | `< 1.0 ULP` |
| $\sqrt{x}$ | `sqrt_{f64,f32}_into` | `sqrt_{f64,f32}_in_place` | `0.0 ULP` (IEEE-754 exact) |
| $x^y$ | `pow_{f64,f32}_into` | `pow_{f64,f32}_in_place` | `< 1.0 ULP` |
| $x^p$ (scalar $p$) | `pow_scalar_{f64,f32}_into` | `pow_scalar_{f64,f32}_in_place` | `< 1.0 ULP` |

## Guarantees

- **Zero dependencies:** No workspace or external crate dependencies, and no
  `build.rs`.
- **Pure lane-independent IEEE-754 semantics:** Poles, out-of-domain negatives,
  overflows, gradual-underflow subnormals, signed zeros (`-0.0`), `±Inf`, and
  `NaN` evaluate per lane without scanning or rolling back sibling lanes.
- **Cross-ISA `0`-ULP bitwise parity:** `Scalar == NEON == AVX2+FMA == AVX-512`
  produce bitwise identical outputs across arbitrary slice lengths and
  alignments.
- **Pure-safe scalar fallback:** Building with `--no-default-features` disables
  the `simd` feature and compiles zero `unsafe` code.

Requires Rust 1.89 or later. Licensed under MIT or Apache-2.0 at your option.
