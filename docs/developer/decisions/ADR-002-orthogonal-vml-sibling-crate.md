# ADR-002: Orthogonal Zero-Dependency `linearspan-vml` Sibling Crate

- **Status:** Accepted
- **Date:** 2026-12-27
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
4. **Strictly closed Phase-1 API whitelist (20 functions):**
   - Five elementary operations: `exp`, `expm1`, `ln`, `log1p`, `sqrt`.
   - Two precisions: `f64`, `f32`.
   - Two zero-allocation slice modes: `*_into(src: &[T], dst: &mut [T]) -> Result<()>` and
     `*_in_place(buf: &mut [T])`.
   - Certified accuracy: strictly `< 1.0 ULP` across all finite inputs for `exp`, `expm1`,
     `ln`, `log1p`, and exact `0.0 ULP` (IEEE-754 hardware square root) for `sqrt`.
5. **Permanent scope fence against ML and statistical combinators:**
   - Consistent with [ADR-001](ADR-001-four-layer-pure-rust-architecture.md) §8, ML
     activations (`sigmoid`, `silu`, `gelu`, `softplus`, `softmax_rows`) and statistical
     reductions (`logsumexp`, `entropy`, `logistic_loss`) are **permanently forbidden** in
     `linearspan-vml`.
   - Downstream ecosystems compose domain logic atop these raw IEEE-754 primitives, while
     matrix functions (`expm`, `logm`) remain in `linearspan-dense`.
6. **Pure lane-independent IEEE-754-2019 semantics:**
   - After slice-length validation in `*_into`, evaluation never scans ahead or rolls back
     sibling lanes.
   - Poles (`ln(±0.0) = -Inf`, `log1p(-1.0) = -Inf`), out-of-domain negatives (`qNaN`),
     overflows (`+Inf`), gradual-underflow subnormals, signed zeros (`expm1(-0.0) = -0.0`,
     `log1p(-0.0) = -0.0`, `sqrt(-0.0) = -0.0`), `±Inf`, and `NaN` (with `sNaN` quieted via
     `x + x`) evaluate branchlessly per lane.
7. **Quarantined `unsafe`, thin private `SimdFloat` trait, and `0`-ULP cross-ISA parity:**
   - Mathematical kernels are written once over a private `pub(crate) trait SimdFloat`
     (never exposed in the public API).
   - `unsafe` is strictly quarantined to three files registered in
     [`tools/policy/policy.toml`](../../../tools/policy/policy.toml)
     `[unsafe_audit.allowed_files]`:
     - `crates/linearspan-vml/src/simd/x86_avx2.rs` (`4×f64` / `8×f32` AVX2+FMA)
     - `crates/linearspan-vml/src/simd/x86_avx512.rs` (`8×f64` / `16×f32`
       `avx512f+avx512dq+avx512vl+fma`, including Intel `0x55` heavy-license gating)
     - `crates/linearspan-vml/src/simd/aarch64_neon.rs` (`2×f64` / `4×f32` NEON)
   - Every SIMD backend performs zero past-the-end reads or writes (`-Zmiri-strict-provenance`),
     uses only Miri-supported intrinsics, and produces `0`-ULP bitwise identical outputs across
     `Scalar == NEON == AVX2+FMA == AVX-512`.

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
- Every public function is guaranteed zero-allocation (`CountingAllocator == 0`),
  `0`-ULP bitwise identical across ISAs, `< 1.0 ULP` accurate (`0.0 ULP` for `sqrt`), and
  verified under strict-provenance Miri (`miri`, `miri-avx2`, `miri-avx512`).
- Future VML phases (if proposed) must extend the whitelist through explicit architectural
  review while preserving the permanent ban on ML/stats combinators.
