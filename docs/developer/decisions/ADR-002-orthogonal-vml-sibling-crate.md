# ADR-002: Orthogonal Zero-Dependency `linearspan-vml` Sibling Crate

- **Status:** Accepted (Phase 1: 2026-12-27; Phase 2 `pow*` expansion: 2026-12-28; Phase 3 trig/`tanh`/`erf`/`erfc` expansion: 2026-12-31; Phase 3 follow-up zero-OS-`libm` certification & `powi*`: 2026-12-31)
- **Date:** 2026-12-27 (updated 2026-12-31)
- **Deciders:** LinearSpan Architecture Review
- **Related:** [ADR-001](ADR-001-four-layer-pure-rust-architecture.md)

## Context

Downstream scientific computing ecosystems (`arborsum`, `statoxide`, and `alfa.rs`) evaluate
contiguous elementwise floating-point transcendental kernels inside tight numerical loops:

1. `arborsum` evaluates 64- to 512-element gradient-boosted tree histogram and leaf updates
   under a zero-heavy-dependency, zero-allocation (`CountingAllocator == 0`), Miri-verified
   core contract.
2. `statoxide` evaluates generalized linear model (GLM) inverse-link and log-likelihood
   vectors (`exp`, `expm1`, `ln`, `log1p`, `sqrt`) across thousands of observations.
3. `alfa.rs` applies contiguous elementwise factor transforms over `f64` and `f32` slices.

System `libm` scalar loops (`x.exp()`, `x.ln()`, etc.) cannot auto-vectorize across ISA lanes
and incur call overhead per element, while pulling third-party SIMD math or C/Fortran VML
libraries violates LinearSpan's pure-Rust, zero-`build.rs`, zero-external-dependency core
invariants ([ADR-001](ADR-001-four-layer-pure-rust-architecture.md)).

## Decisions

1. **Orthogonal zero-dependency L0 sibling crate (`crates/linearspan-vml`):**
   - `linearspan-vml` sits at tier `core` (rank `0`) as an independent sibling of
     `linearspan-core` with **zero workspace dependencies and zero external dependencies**
     (`[dependencies]` is empty in [`Cargo.toml`](../../../crates/linearspan-vml/Cargo.toml)).
   - Pure Rust, Rust `edition = "2024"`, `rust-version = "1.89"`, `MIT OR Apache-2.0`,
     zero `build.rs`.
   - Crate root [`src/lib.rs`](../../../crates/linearspan-vml/src/lib.rs) enforces
     `#![deny(unsafe_code)]` plus all eight workspace strict ratchet lints.
   - Features: `default = ["simd"]`, `simd = []`. Disabling default features
     (`--no-default-features`) compiles a 100% pure-safe scalar fallback with zero `unsafe`
     blocks compiled.
2. **Opt-in umbrella re-export (`vml` feature OFF by default):**
   - The `linearspan` facade keeps its default feature set unchanged
     (`default = ["dense", "sparse", "simd"]`).
   - Consumers opt in via `vml = ["dep:linearspan-vml"]`, exposed strictly under the
     `linearspan::vml` namespace with zero root-namespace pollution.
   - Downstream crates such as `arborsum` may also depend on `linearspan-vml` directly
     without pulling any linear algebra crate.
3. **Standalone error type (`VmlError`, zero `thiserror`):**
   - `VmlError::LengthMismatch { src_len: usize, dst_len: usize }` and
     `pub type Result<T> = core::result::Result<T, VmlError>` with `Display` and
     `std::error::Error`.
   - `*_into` functions validate `src.len() == dst.len()` before writing any byte of `dst`.
4. **Strictly closed, explicitly reviewed elementary math whitelist (56 functions across Phases 1–3 + `powi*`):**
   - **Phase 1 (20 unary functions):** `exp`, `expm1`, `ln`, `log1p`, `sqrt` across `f64` and `f32`, each in zero-allocation `*_into(src: &[T], dst: &mut [T]) -> Result<()>` and `*_in_place(buf: &mut [T])` forms.
   - **Phase 2 (`#52b`, 8 power functions, approved 2026-12-28):**
     - Binary slice power: `pow_f64_into`, `pow_f64_in_place`, `pow_f32_into`, `pow_f32_in_place` (`x[i].powf(y[i])`, checking both operand lengths against `dst` before mutating any byte).
     - Broadcast scalar exponent: `pow_scalar_f64_into`, `pow_scalar_f64_in_place`, `pow_scalar_f32_into`, `pow_scalar_f32_in_place` (`x[i].powf(exp)`).
     - Certified accuracy & measured Phase-2 verification (`9da817d`): `pow_f64` `0.5297 ULP` and `pow_f32` `0.5272 ULP` against 110-digit Python `Decimal` (`0`-ULP bitwise parity across `Scalar == NEON == AVX2+FMA == AVX-512` and between `pow_*` and `pow_scalar_*`); `3.66×–4.74×` vs `std::powf` across `n = 16..100k` (`pow_f64` `3.66×–3.96×`, `pow_scalar_f64` `3.84×–4.25×`, `pow_f32` `2.75×–4.28×`, `pow_scalar_f32` `3.21×–4.74×`), `0` external/workspace dependencies, `CountingAllocator == 0`, 100% IEEE-754-2019 `pow` special-value compliance, and `10/10` strict-provenance Miri PASS across `x64`, `avx2`, and `avx512`.
   - **Phase 3 (`#57`, 22 trigonometric, hyperbolic, and error-function kernels, approved 2026-12-31):**
     - Trigonometric (`trig.rs`, 10 functions): `sin_{f64,f32}_{into,in_place}`, `cos_{f64,f32}_{into,in_place}`, and dual-output `sincos_{f64,f32}_into(src, dst_sin, dst_cos) -> Result<()>` (validating both `dst_sin.len() == src.len()` and `dst_cos.len() == src.len()` before writing any byte; using Cody–Waite reduction on the vector fast path and a cold multi-word Payne–Hanek reducer for huge arguments `|x| > 2^20` (`f64`) / `|x| > 2^15` (`f32`)).
     - Hyperbolic (`tanh.rs`, 4 functions): `tanh_{f64,f32}_{into,in_place}`.
     - Error functions (`erf.rs`, `erfc.rs`, 8 functions): `erf_{f64,f32}_{into,in_place}` and `erfc_{f64,f32}_{into,in_place}` (using exact FMA `TwoSqr` double-double $e^{-x^2}$ evaluation and single-rounding subnormal tail reconstruction for `erfc`).
     - Exposed strictly under `linearspan_vml::*` and opt-in `linearspan::vml::*` (`vml` feature OFF by default) with zero root-namespace pollution on `linearspan::*`.
     - Zero-caller `exp2` and `log2` remain explicitly **deferred** under caller-first discipline (`AGENTS.md` §1.1).
   - **Phase 3 follow-up (`#57`, 6 pure-Rust integer-exponent power functions & zero-OS-`libm` certification, approved 2026-12-31):**
     - Integer-exponent power (`powi.rs`, 100% safe Rust, `0` new `unsafe` files): scalar `powi_f64`, `powi_f32` and broadcast-exponent slice kernels `powi_scalar_f64_into`, `powi_scalar_f64_in_place`, `powi_scalar_f32_into`, `powi_scalar_f32_in_place`.
     - Uses `exp.unsigned_abs()` (safe for `i32::MIN`), specialized operators for `exp ∈ {-2, -1, 0, 1, 2, 3, 4}` (`exp == 0` fills `+1.0` for all inputs including `±0.0`, `±Inf`, and `NaN`), trailing-zero-peeled binary squaring for general `exp >= 5`, and branchless two-path extreme-scale negative-exponent rescue (`1.0 / pow_pos(x, n)` fast path rescued via `(1.0 / x)^n` when `|r| < MIN_POSITIVE || |r| > MAX`) to avoid spurious `0.0` underflow and subnormal precision loss on large/tiny bases.
     - Uses exclusively IEEE-754 basic operations (`mul`, `div`, `abs`, comparisons, select), guaranteeing `0`-ULP cross-ISA (`Scalar == NEON == AVX2+FMA == AVX-512`) and cross-OS (`Linux == Windows`) bitwise determinism.
   - **Accuracy contract:** strictly `< 1.0 ULP` across all finite inputs for `exp`, `expm1`, `ln`, `log1p`, `pow`/`pow_scalar`, `sin`, `cos`, `sincos`, `tanh`, `erf`, and `erfc` (with `0`-ULP bitwise parity across `Scalar == NEON == AVX2+FMA == AVX-512` and between `sincos` and standalone `(sin, cos)`), exact `0.0 ULP` (IEEE-754 hardware square root) for `sqrt`, and Higham binary-squaring bounds for `powi*` (`0.0 ULP` for `exp ∈ {0, 1}`, `<= 0.5 ULP` for `exp ∈ {-1, 2}`, `O(|exp|)` ULPs for general integer exponents; callers needing `< 1.0 ULP` for large `|exp|` use `pow_scalar_*`).
5. **Permanent scope fence against ML and statistical combinators:**
   - Consistent with [ADR-001](ADR-001-four-layer-pure-rust-architecture.md) §8, domain,
     statistical, and ML wrappers (`pnorm`, `norm_cdf`, `erfinv`, `probit`, `sigmoid`,
     `silu`, `gelu`, `softplus`, `softmax_rows`, `huber`, `logsumexp`, `entropy`,
     `logistic_loss`) are **permanently forbidden** in `linearspan-vml`.
   - Downstream ecosystems compose domain logic atop these raw IEEE-754 / C99 `<math.h>`
     primitives, while matrix functions (`expm`, `logm`) remain in `linearspan-dense`.
6. **Pure lane-independent IEEE-754-2019 semantics:**
   - After slice-length validation in `*_into`, evaluation never scans ahead or rolls back
     sibling lanes.
   - Poles (`ln(±0.0) = -Inf`, `log1p(-1.0) = -Inf`), out-of-domain negatives (`qNaN`),
     overflows (`+Inf`), gradual-underflow subnormals, signed zeros (`expm1(-0.0) = -0.0`,
     `log1p(-0.0) = -0.0`, `sqrt(-0.0) = -0.0`, `sin(-0.0) = -0.0`, `tanh(-0.0) = -0.0`,
     `erf(-0.0) = -0.0`), `±Inf` (`sin/cos(±Inf) = qNaN`, `tanh/erf(±Inf) = ±1.0`,
     `erfc(+Inf) = +0.0`, `erfc(-Inf) = 2.0`), and `NaN` (with `sNaN` quieted via
     `x + x`) evaluate branchlessly per lane.
7. **Quarantined `unsafe`, thin private `SimdFloat` trait, and `0`-ULP cross-ISA parity:**
   - Mathematical kernels (`exp.rs`, `ln.rs`, `sqrt.rs`, `pow.rs`, `powi.rs`, `trig.rs`, `tanh.rs`,
     `erf.rs`, `erfc.rs`) are 100% safe Rust written once over a private
     `pub(crate) trait SimdFloat` (never exposed in the public API). Phase 3 and `powi*` add
     zero new `unsafe` files, extending only the private `SimdFloat` trait with `div` and
     `bits_xor` plus dual-output `UnaryDualF{64,32}Op` slice drivers in the three existing
     allowlisted backends.
   - `unsafe` remains strictly quarantined to three files registered in
     [`tools/policy/policy.toml`](../../../tools/policy/policy.toml)
     `[unsafe_audit.allowed_files]`:
     - `crates/linearspan-vml/src/simd/x86_avx2.rs` (`4×f64` / `8×f32` AVX2+FMA)
     - `crates/linearspan-vml/src/simd/x86_avx512.rs` (`8×f64` / `16×f32`
       `avx512f+avx512dq+avx512vl+fma`, including Intel `0x55` heavy-license gating)
     - `crates/linearspan-vml/src/simd/aarch64_neon.rs` (`2×f64` / `4×f32` NEON)
   - Every SIMD backend performs zero past-the-end reads or writes (`-Zmiri-strict-provenance`),
     uses only Miri-supported intrinsics, and produces `0`-ULP bitwise identical outputs across
     `Scalar == NEON == AVX2+FMA == AVX-512`.
8. **Zero-OS-`libm` invariant and mechanical enforcement:**
   - `linearspan-vml` emits zero calls to OS `libm`, UCRT, glibc, or `compiler_builtins` math
     routines (`0` `fma`, `fmaf`, `exp*`, `log*`, `pow*`, `sin*`, `cos*`, `tanh*`, `erf*`,
     `erfc*`, `sqrt*`, `__powi*`). Hardware `sqrtsd`/`sqrtss`/`fsqrt` is emitted directly for
     `sqrt`.
   - On portable non-static-FMA builds (`x86_64` SSE2 baseline, `--no-default-features`, cold
     special-value handlers), [`src/simd/scalar.rs`](../../../crates/linearspan-vml/src/simd/scalar.rs)
     implements 100% safe IEEE-754-2019 single-rounding `soft_fma_f64` (`u128` 108-bit
     significand + sticky-bit RNE, `#[inline(never)]`) and `soft_fma_f32` (exact `f64` product
     + Knuth `TwoSum` + Boldo–Melquiond round-to-odd), achieving `0.0-ULP` parity with hardware
     FMA without importing `fma`/`fmaf`. On `x86_64` AVX2 and AVX-512 scalar tails,
     `X86ScalarF{64,32}` in [`src/simd/x86_avx2.rs`](../../../crates/linearspan-vml/src/simd/x86_avx2.rs)
     executes `#[target_feature(enable = "fma")]` `x86_hw_fma_f{64,32}` so hardware
     `vfmadd213sd`/`ss` is emitted in both debug and release builds.
   - Enforced mechanically by two gates:
     - Static source check `vml-no-libm` in [`tools/policy/check_policy.py`](../../../tools/policy/check_policy.py)
       (forbidding `extern "C"/"system"`, OS-`libm` float methods, and unquarantined `.mul_add(`
       inside `crates/linearspan-vml/src/`).
     - Binary symbol and callgraph auditor [`tools/policy/check_vml_no_libm.py`](../../../tools/policy/check_vml_no_libm.py)
       (verifying COFF/ELF `.rlib` archives, PE64+PDB binaries, and ELF64 binaries carry zero
       forbidden OS-`libm` symbols reachable from `linearspan_vml`).

## Alternatives Considered

- **Placing VML inside `linearspan-blas` or `linearspan-core`:** Rejected because consumers
  needing vectorized elementary math without matrix/BLAS vocabulary would pay unnecessary
  compile surface, and mixing transcendental kernels into `linearspan-core` would expand its
  `unsafe` audit boundary beyond aligned memory allocation.
- **Exposing a public SIMD vector trait:** Rejected because vector register types and ISA
  dispatch are implementation details; keeping `SimdFloat` private preserves semver freedom
  and zero-cost monomorphization inside `#[target_feature]` drivers.
- **Shipping fused ML/GLM kernels (`sigmoid`, `softmax`, `logsumexp`):** Rejected to enforce
  a clean separation between universal IEEE-754 math primitives and domain-specific ML or
  statistical estimators.

## Consequences

- `linearspan-vml` can be adopted standalone with zero dependencies or via `linearspan` with
  `features = ["vml"]`.
- Every public function is held to the same zero-allocation (`CountingAllocator == 0`),
  `0`-ULP cross-ISA bitwise parity, `< 1.0 ULP` accuracy (`0.0 ULP` for `sqrt`), and
  strict-provenance Miri (`miri`, `miri-avx2`, `miri-avx512`) release gates.
- Future VML phases (if proposed) must extend the whitelist through explicit architectural
  review while preserving the permanent ban on ML/stats combinators.
