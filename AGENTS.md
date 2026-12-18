# AGENTS.md — LinearSpan Engineering & Swarm Guidelines

This document defines the architectural invariants, numerical standards, `unsafe`/SIMD
discipline, Swarm routing protocol, resource budgets, and verification gates for
**LinearSpan** (`linearspan`).

> **Scope separation:** This file governs engineering workflow and AI-agent/Swarm execution.
> Architecture, ADRs, and Caller-First crate specifications live under
> [architecture overview](docs/developer/architecture/overview.md) and `docs/developer/`.

---

## 1. Engineering Decision Principles

Prioritize **correctness, numerical accuracy, CPU performance, then composability**, in that order.

1. **Caller-first design:** Every newly added `pub` type, method, or kernel must cite at least one concrete production caller across our three MVP downstream ecosystems (`arborsum`, `statoxide`, `alfa.rs`) or an explicit specification contract in `docs/developer/specifications/`. Never ship speculative zero-caller abstractions.
2. **Replace, don't append (zero-legacy):** Never leave parallel legacy code paths, dead shims, `legacy` modules, or uncalled helpers behind after a refactor.
3. **Strict honesty:** Never claim an unbuilt crate, unverified oracle parity, unexecuted Miri check, or unmeasured benchmark as complete. Always distinguish measured numbers from targets.
4. **Explicit fail-closed semantics:** Reject invalid dimensions, `usize` overflows, non-finite inputs (`NaN`/`±Inf`), non-SPD pivots, singular/rank-deficient matrices, and non-convergence with typed [`Error`](crates/linearspan-core/src/error.rs) variants. Never panic or silently clamp/regularize.

---

## 2. Workspace Architecture & Supply-Chain Invariants

Mechanically enforced by [tools/policy.toml](tools/policy.toml),
[tools/check_policy.py](tools/check_policy.py), and [deny.toml](deny.toml):

- **4-layer acyclic DAG:**
  - **L0 (`core`)**: `linearspan-core` — zero workspace dependencies, zero mandatory external dependencies.
  - **L1 (`blas`)**: `linearspan-blas` — depends only on `linearspan-core`.
  - **L2 (`solver`)**: `linearspan-dense` and `linearspan-sparse` — mutually **independent siblings** (never depend on each other), depend only on L0/L1.
  - **L3 (`facade`)**: `linearspan` (publishable umbrella) and `linearspan-bench` (`publish = false`, excluded from `default-members`).
- **Pure Rust, zero `build.rs`, zero C/Fortran FFI:** All 6 crates forbid `build.rs`. Publishable crates permanently forbid `faer`, `nalgebra`, `ndarray`, `ndarray-linalg`, `blas-src`, `lapack-src`, `openblas-src`, `num-complex`, `statrs`, and `thiserror`. Benchmark baselines (`faer`, `ndarray`, `criterion`) are permitted strictly inside `linearspan-bench`.
- **Optional features default OFF for external deps:** `rayon` and `serde` must remain optional and **off by default** so `arborsum` and lean Rust consumers pay zero external dependencies. `simd` is enabled by default and disabling it must compile a 100% pure-safe scalar fallback.
- **Edition, MSRV & License:** Rust `edition = "2024"`, `resolver = "3"`, `rust-version = "1.88"`, `MIT OR Apache-2.0`. Never use post-1.88 `std` APIs in production crates (mechanically verified by `just msrv`).
- **Structural hygiene:** Zero `mod.rs`, zero `#[path = ...]`, zero production `pub use *`, zero single-file subdirectories, and every production source file strictly bounded to `<= 1,550` LOC.

---

## 3. Unsafe, SIMD & Zero-Allocation Discipline

1. **Mechanical quarantine:**
   - `linearspan-dense`, `linearspan-sparse`, `linearspan`, and `linearspan-bench` enforce `#![forbid(unsafe_code)]` permanently.
   - `linearspan-core` and `linearspan-blas` enforce `#![deny(unsafe_code)]` at crate root. Scoped `#[allow(unsafe_code, reason = "...")]` is permitted **only** in files explicitly registered in `[unsafe_audit.allowed_files]` inside [tools/policy.toml](tools/policy.toml) (e.g., 64B aligned buffer/arena in `core` and SIMD microkernels in `blas`).
2. **Strict `unsafe` proofs:** Every `unsafe` block and `unsafe fn` must satisfy `unsafe_op_in_unsafe_fn = "deny"`, `undocumented_unsafe_blocks = "deny"`, and `multiple_unsafe_ops_per_block = "deny"`, with an explicit `// SAFETY:` proof covering alignment, aliasing, bounds, and target-feature preconditions.
3. **Scalar oracle parity:** Every SIMD microkernel must pair with a 100% safe scalar reference implementation tested differentially across tail lengths, unaligned strides, extreme scales, and special IEEE-754 values (`±0.0`, subnormals, `±Inf`, `NaN`). Pure add/sub/norm kernels target `0`-ULP parity; FMA microkernels verify against `f64::mul_add` scalar oracles.
4. **Miri gate:** Every change to an allowlisted `unsafe` file must pass both `just miri` (`-Zmiri-strict-provenance`) and `just miri-avx2` (`-C target-feature=+avx2,+fma`).
5. **Zero-allocation hot loops:** All BLAS-2/3 and decomposition hot paths must provide `*_into` / `*_in_place` entry points accepting a reusable 64B-aligned `Workspace`, verified to perform strictly `0` heap allocations per iteration under a `CountingAllocator` integration test.

---

## 4. Numerical Rigor, Determinism & Oracle Parity

1. **Extreme-scale robustness:** `l2_norm`, `exact_pow2_scale`, SVD, SymEig, and equilibrated solvers must handle the full finite `f64` range (`1e-308` subnormals to `1e308`) via exact power-of-two scaling with zero mantissa distortion, failing explicitly on genuine overflow or unrepresentable underflow.
2. **Bitwise symmetry:** Symmetric outputs (`syrk`, `gram_xtx`, `gram_xtwx`, `xtx_pinv`, `Cholesky::inverse`, `nearest_psd`, `sqrt_psd`, symmetric Lyapunov) must satisfy `out[(i, j)] == out[(j, i)]` bitwise.
3. **Determinism contract:** `Par::Seq` is strictly deterministic. Parallel reductions (`Par::Auto` / `Par::Threads` / pluggable `Executor`) must use fixed block-reduction trees so deterministic mode yields `0`-ULP identical results across `1T == NT`.
4. **Authoritative oracles:** Every solver must be verified against independent reference implementations (NumPy/SciPy LAPACK, NIST StRD `Longley`/`Filip`/`Wampler`/`Norris`/`Pontius`, and `faer 0.23` in `linearspan-bench`), with relative residual / accuracy `<= 1e-12 * kappa(A)` on dense decompositions, `<= 1e-11` on banded SPD, and `<= 1e-10` on sparse PCG.

---

## 5. Swarm Delegation & Model Routing Protocol

Execution follows the staged vertical plan in
[docs/developer/swarm-mvp-plan.md](docs/developer/swarm-mvp-plan.md):

1. **Model routing discipline:**
   - **`carbon-high` (hard numerical/algorithmic work & adversarial math audits):**
     - BLIS L1/L2/L3 packing + `x86_64` AVX2+FMA register-tiled GEMM/SYRK/TRSM microkernels (`linearspan-blas`)
     - Blocked Householder QR, Column-Pivoted rank-revealing QR, TSQR, and extreme-scale equilibration (`linearspan-dense`)
     - Cuppen Divide-and-Conquer SymEig + Gu–Eisenstat orthogonal eigenvector reconstruction (`linearspan-dense`)
     - Divide-and-Conquer Bidiagonal SVD (`linearspan-dense`)
     - Householder Hessenberg + Francis implicit double-shift Real Schur eigensolver (`linearspan-dense`)
     - AMD fill-reducing ordering + simplicial sparse Cholesky (`linearspan-sparse`)
     - Adversarial numerical audits (cancellation, subnormals, ill-conditioned NIST StRD, Miri UB review)
   - **`inherit` (standard engineering, views, BLAS-1/2, foundational solvers, benches, downstream wiring):**
     - `linearspan-core` (views, dual-layout `Mat`, `AlignedVec`/`Workspace`, `ExactAccumulator`, `serde`, `rayon`/`Executor`)
     - `linearspan-blas` scalar references, BLAS-1/2, `symmetrize`, Householder/Givens helpers
     - `linearspan-dense` Cholesky, LU, Wave-1 QR/SVD/SymEig plumbing, GenSymEig, matrix equations (Lyapunov/Sylvester/Woodbury/Kron/Khatri-Rao)
     - `linearspan-sparse` CSR/CSC views & owned containers, SpMV/SpMM, Jacobi-PCG, banded SPD Cholesky, Takahashi trace
     - `linearspan` umbrella re-exports, `linearspan-bench`, Python/SciPy/NIST oracle suite, and downstream migrations (`arborsum`, `statoxide`, `alfa.rs`)
2. **Disjoint ownership:** Never assign two concurrent workers to edit the same file or crate manifest. Partition along crate/module boundaries (`core` vs `blas` vs `dense` vs `sparse` vs `bench`).
3. **Coordinator pre-commit audit:** Before merging any wave, verify zero 0-caller `pub` symbols, zero duplicated math across crates, sequential workspace verification (`just ci`), and clean OSS hygiene.

---

## 6. Build Budget & Verification Gates

- **Serialize Cargo invocations:** Never run concurrent `cargo` commands against the same `target/` directory. Respect `CARGO_BUILD_JOBS=4` (configured in `.cargo/config.toml` and [justfile](justfile)).
- **OSS-clean red line:** Never commit absolute local paths, personal emails, credentials, `.env` files, or local `[patch]` / `path` overrides into downstream `main` branches. During local downstream verification, use dedicated migration branches and switch to published `linearspan-* 0.1.0` crates.io dependencies before merging.
- **Required commands (run sequentially via [justfile](justfile)):**

```bash
just check        # fmt + clippy (-D warnings) + policy + cargo-deny + doc-check + cargo check
just lint-no-simd # verify pure-safe scalar fallback build (`--no-default-features --features dense,sparse`)
just msrv         # cargo +1.88 check --all-targets
just test         # workspace unit, integration, and doc tests
just miri         # Miri strict-provenance on L0/L1
just miri-avx2    # Miri strict-provenance + AVX2+FMA on L1 SIMD
just ci           # check + msrv + test
```
