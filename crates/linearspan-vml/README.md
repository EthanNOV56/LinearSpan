# linearspan-vml

Zero-dependency pure-Rust SIMD vector math library for LinearSpan, providing
zero-OS-`libm` kernels for `exp`, `expm1`, `ln`, `log1p`, `sqrt`, `pow`,
`pow_scalar`, `powi`, `powi_scalar`, `sin`, `cos`, `sincos`, `tanh`, `erf`,
and `erfc` over `f64` and `f32`.

## Quick start

```toml
[dependencies]
linearspan-vml = "0.1"
```

```rust
use linearspan_vml::{
    Result, erf_f64_into, erfc_f64_into, exp_f64_into, ln_f64_in_place, pow_f64_into,
    pow_scalar_f64_in_place, powi_f64, powi_scalar_f64_into, sincos_f64_into, tanh_f64_in_place,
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

    assert_eq!(powi_f64(2.0, -3), 0.125);
    let mut sq = [0.0_f64; 4];
    powi_scalar_f64_into(&bases, 2, &mut sq)?;
    assert_eq!(sq, [4.0, 9.0, 16.0, 81.0]);

    let angles = [0.0_f64, core::f64::consts::FRAC_PI_2, -1.0, 2.0];
    let mut s = [0.0_f64; 4];
    let mut c = [0.0_f64; 4];
    sincos_f64_into(&angles, &mut s, &mut c)?;
    for (&sv, &cv) in s.iter().zip(&c) {
        assert!((sv * sv + cv * cv - 1.0).abs() < 1e-15);
    }

    let mut th = src;
    tanh_f64_in_place(&mut th);
    assert!(th[0] == 0.0 && (th[1] + th[2]).abs() < 1e-15);

    let mut e = [0.0_f64; 4];
    let mut ec = [0.0_f64; 4];
    erf_f64_into(&src, &mut e)?;
    erfc_f64_into(&src, &mut ec)?;
    for (&ev, &ecv) in e.iter().zip(&ec) {
        assert!((ev + ecv - 1.0).abs() < 1e-15);
    }
    Ok(())
}
```

## API surface (Phases 1–3 + `powi*`, 56 functions)

All 56 public functions follow a uniform zero-allocation contract
(`CountingAllocator == 0`):

- Out-of-place (`*_into`): validates slice lengths before writing any byte of
  any destination (`sincos_{f64,f32}_into` validates both `dst_sin` and
  `dst_cos`), returning `VmlError::LengthMismatch` on mismatch.
- In-place (`*_in_place`): transforms `buf` lane by lane (`pow_{f64,f32}_in_place`
  validates `exp.len() == base.len()` first).
- Scalar integer power (`powi_f64`, `powi_f32`) and broadcast-exponent slice
  kernels (`powi_scalar_{f64,f32}_{into,in_place}`): handle all signed 32-bit
  exponents including `i32::MIN` via `exp.unsigned_abs()` with branchless
  extreme-scale negative-exponent rescue.

Supported operations for both `f64` and `f32`:

| Operation | Out-of-place / scalar | In-place | Accuracy contract |
| :--- | :--- | :--- | :--- |
| $e^x$ | `exp_{f64,f32}_into` | `exp_{f64,f32}_in_place` | `< 1.0 ULP` |
| $e^x - 1$ | `expm1_{f64,f32}_into` | `expm1_{f64,f32}_in_place` | `< 1.0 ULP` |
| $\ln(x)$ | `ln_{f64,f32}_into` | `ln_{f64,f32}_in_place` | `< 1.0 ULP` |
| $\ln(1 + x)$ | `log1p_{f64,f32}_into` | `log1p_{f64,f32}_in_place` | `< 1.0 ULP` |
| $\sqrt{x}$ | `sqrt_{f64,f32}_into` | `sqrt_{f64,f32}_in_place` | `0.0 ULP` (IEEE-754 exact) |
| $x^y$ | `pow_{f64,f32}_into` | `pow_{f64,f32}_in_place` | `< 1.0 ULP` |
| $x^p$ (scalar $p$) | `pow_scalar_{f64,f32}_into` | `pow_scalar_{f64,f32}_in_place` | `< 1.0 ULP` |
| $x^n$ (scalar `i32` $n$) | `powi_{f64,f32}` | — | `0.0 ULP` (`n ∈ {0,1}`), `<= 0.5 ULP` (`n ∈ {-1,2}`), `O(\|n\|)` ULPs |
| $x^n$ (broadcast `i32` $n$) | `powi_scalar_{f64,f32}_into` | `powi_scalar_{f64,f32}_in_place` | `0.0 ULP` (`n ∈ {0,1}`), `<= 0.5 ULP` (`n ∈ {-1,2}`), `O(\|n\|)` ULPs |
| $\sin(x)$ | `sin_{f64,f32}_into` | `sin_{f64,f32}_in_place` | `< 1.0 ULP` |
| $\cos(x)$ | `cos_{f64,f32}_into` | `cos_{f64,f32}_in_place` | `< 1.0 ULP` |
| $(\sin x, \cos x)$ | `sincos_{f64,f32}_into` | — | `< 1.0 ULP` (`0`-ULP `== (sin, cos)`) |
| $\tanh(x)$ | `tanh_{f64,f32}_into` | `tanh_{f64,f32}_in_place` | `< 1.0 ULP` |
| $\operatorname{erf}(x)$ | `erf_{f64,f32}_into` | `erf_{f64,f32}_in_place` | `< 1.0 ULP` |
| $\operatorname{erfc}(x)$ | `erfc_{f64,f32}_into` | `erfc_{f64,f32}_in_place` | `< 1.0 ULP` |

## Guarantees

- **Zero dependencies and zero OS-`libm` calls:** No workspace or external
  crate dependencies, no `build.rs`, and zero calls to OS `libm`, UCRT, glibc,
  or `compiler_builtins` math symbols (`0` `fma`, `fmaf`, `exp*`, `log*`,
  `pow*`, `sin*`, `cos*`, `tanh*`, `erf*`, `erfc*`, `__powi*`). Portable
  non-static-FMA scalar and cold paths execute pure-Rust IEEE-754
  single-rounding `soft_fma_f64` / `soft_fma_f32`, while `x86_64` AVX2/AVX-512
  scalar tails dispatch through hardware-FMA `X86ScalarF{64,32}`. Enforced
  mechanically by `check_policy.py` (`vml-no-libm`) and binary symbol auditing
  (`tools/policy/check_vml_no_libm.py`).
- **Full-range numerical accuracy:** Targets strictly `< 1.0 ULP` across all
  finite `f64` and `f32` inputs for transcendental and floating-point power
  kernels (`0.0 ULP` for `sqrt`), using Payne–Hanek multi-word $2/\pi$
  reduction for huge trigonometric arguments (`|x| > 2^20` for `f64`,
  `|x| > 2^15` for `f32`) and exact `TwoSqr` double-double $e^{-x^2}$
  evaluation with single-rounding subnormal tail reconstruction for `erfc`.
  `powi*` uses specialized low-exponent operators, trailing-zero-peeled binary
  squaring, and branchless extreme-scale negative-exponent rescue (use
  `pow_scalar_*` when `< 1.0 ULP` is required for large `|exp|`).
- **Pure lane-independent IEEE-754 semantics:** Poles, out-of-domain negatives,
  overflows, gradual-underflow subnormals, signed zeros (`-0.0`), `±Inf`, and
  `NaN` (with `sNaN` quieted) evaluate per lane without scanning or rolling back
  sibling lanes.
- **Cross-ISA & cross-OS `0`-ULP bitwise parity:** `Scalar == NEON == AVX2+FMA
  == AVX-512` and `Linux == Windows` (as well as `sincos_{f64,f32}_into` vs.
  standalone `sin`/`cos` and `powi_f{64,32}` vs. `powi_scalar_*`) produce
  bitwise identical outputs across arbitrary slice lengths and alignments.
- **Pure-safe scalar fallback:** Building with `--no-default-features` disables
  the `simd` feature and compiles zero `unsafe` code.

Requires Rust 1.89 or later. Licensed under MIT or Apache-2.0 at your option.
