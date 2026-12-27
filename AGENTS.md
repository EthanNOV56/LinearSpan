# LinearSpan engineering guidelines

Use these rules for implementation, review and verification. See the
[architecture overview](docs/developer/architecture/overview.md) for crate
boundaries and the [developer guide](docs/developer/README.md) for caller
contracts and test procedures.

---

## 1. Engineering Decision Principles

Prioritize **correctness, numerical accuracy, CPU performance, then composability**, in that order.

1. **Caller-first design:** Every newly added `pub` type, method, or kernel must cite at least one concrete production caller across our three MVP downstream ecosystems (`arborsum`, `statoxide`, `alfa.rs`) or an explicit specification contract in `docs/developer/specifications/`. Never ship speculative zero-caller abstractions.
2. **Replace, don't append (zero-legacy):** Never leave parallel legacy code paths, dead shims, `legacy` modules, or uncalled helpers behind after a refactor.
3. **Strict honesty:** Never claim an unbuilt crate, unverified oracle parity, unexecuted Miri check, or unmeasured benchmark as complete. Always distinguish measured numbers from targets.
4. **Explicit fail-closed semantics:** Reject invalid dimensions, `usize` overflows, non-finite inputs (`NaN`/`±Inf`), non-SPD pivots, singular/rank-deficient matrices, and non-convergence with typed [`Error`](crates/linearspan-core/src/error.rs) variants. Never panic or silently clamp/regularize.
5. **Keep regression tests for every bug fix.** Preserve a minimal reproducer
   in the test suite. Verify the failure on the old code and the fix on the
   new code whenever possible. Check affected callers and neighboring cases
   for correctness and performance regressions. For performance bugs, keep
   a runnable benchmark and compare before and after on identical inputs,
   build flags and hardware. Report any regressions or unverified cases.
6. **No local-machine performance hacking.** Performance gains must come from
   portable algorithmic, cache-hierarchy, SIMD-dispatch, or zero-allocation
   improvements—never from overfitting the local developer machine or gaming
   comparisons:
   - Never add `-C target-cpu=native` or host-specific target features to
     workspace profiles, `.cargo/config.toml`, or publishable crates; keep
     runtime ISA detection and portable fallback builds intact.
   - Never hardcode one machine's cache sizes, core topology, turbo window, or
     magic dispatch cutoffs tuned to benchmark-suite matrix orders (`N = 128`,
     `256`, `512`, `1024`, `50000x20`, etc.) or fixed RNG seeds. Cache blocking
     must derive from portable bounds or runtime cache discovery (e.g. CPUID)
     and hold across neighboring/odd sizes (`N-1`, `N+1`, general aspect ratios
     and strides).
   - Never handicap rival baselines or distort timing harnesses: use each
     rival's idiomatic, competitive API (cross-checked against upstream
     implementations), enforce identical inputs/tolerances/symmetric warmups/
     out-of-timer validation, and never drop outlier samples, weaken checks, or
     cherry-pick fixtures to manufacture wins.

---

## 2. Workspace Architecture & Supply-Chain Invariants

Mechanically enforced by [tools/policy/policy.toml](tools/policy/policy.toml),
[tools/policy/check_policy.py](tools/policy/check_policy.py), and [deny.toml](deny.toml):

- **4-layer acyclic DAG:**
  - **L0 (`core`)**: `linearspan-core` — zero workspace dependencies, zero mandatory external dependencies.
  - **L1 (`blas`)**: `linearspan-blas` — depends only on `linearspan-core`.
  - **L2 (`solver`)**: `linearspan-dense` and `linearspan-sparse` — mutually **independent siblings** (never depend on each other), depend only on L0/L1.
  - **L3 (`facade`)**: `linearspan` (publishable umbrella) and `linearspan-bench` (`publish = false`, excluded from `default-members`).
- **Pure Rust.** All six crates forbid `build.rs`. Keep C and Fortran
  interfaces out of LinearSpan. The five publishable crates permanently
  forbid `faer`, `nalgebra`, `ndarray`, `ndarray-linalg`, `blas-src`,
  `lapack-src`, `openblas-src`, `lapack-sys`, `lax`, `num-complex`,
  `statrs` and `thiserror`. Only the private `linearspan-bench` crate may
  depend on benchmark libraries, including the optional
  [ndarray-linalg adapter](docs/developer/verification/benchmarks.md#native-benchmark-suites).
- **Optional features default OFF for external deps:** `rayon` and `serde` must remain optional and **off by default** so `arborsum` and lean Rust consumers pay zero external dependencies. `simd` is enabled by default and disabling it must compile a 100% pure-safe scalar fallback.
- **Edition, MSRV & License:** Rust `edition = "2024"`, `resolver = "3"`, `rust-version = "1.89"`, `MIT OR Apache-2.0`. Never use post-1.89 `std` APIs in production crates (mechanically verified by `just msrv`).
- **Structural hygiene:** Zero `mod.rs`, zero `#[path = ...]`, zero production `pub use *`, zero single-file subdirectories, and every production source file strictly bounded to `<= 1,550` LOC.

---

## 3. Unsafe, SIMD & Zero-Allocation Discipline

1. **Mechanical quarantine:**
   - `linearspan-dense`, `linearspan-sparse`, `linearspan`, and `linearspan-bench` enforce `#![forbid(unsafe_code)]` permanently.
   - `linearspan-core` and `linearspan-blas` enforce `#![deny(unsafe_code)]` at crate root. Scoped `#[allow(unsafe_code, reason = "...")]` is permitted **only** in files explicitly registered in `[unsafe_audit.allowed_files]` inside [tools/policy/policy.toml](tools/policy/policy.toml) (e.g., 64B aligned buffer/arena in `core` and SIMD microkernels in `blas`).
2. **Strict `unsafe` proofs:** Every `unsafe` block and `unsafe fn` must satisfy `unsafe_op_in_unsafe_fn = "deny"`, `undocumented_unsafe_blocks = "deny"`, and `multiple_unsafe_ops_per_block = "deny"`, with an explicit `// SAFETY:` proof covering alignment, aliasing, bounds, and target-feature preconditions.
3. **Scalar oracle parity:** Every SIMD microkernel must pair with a 100% safe scalar reference implementation tested differentially across tail lengths, unaligned strides, extreme scales, and special IEEE-754 values (`±0.0`, subnormals, `±Inf`, `NaN`). Pure add/sub/norm kernels target `0`-ULP parity; FMA microkernels verify against `f64::mul_add` scalar oracles.
4. **Miri gate:** Every change to an allowlisted `unsafe` file must pass both `just miri` (`-Zmiri-strict-provenance`) and `just miri-avx2` (`-C target-feature=+avx2,+fma`).
5. **Zero-allocation hot loops:** All BLAS-2/3 and decomposition hot paths must provide `*_into` / `*_in_place` entry points accepting a reusable 64B-aligned `Workspace`, verified to perform strictly `0` heap allocations per iteration under a `CountingAllocator` integration test.

---

## 4. Numerical Rigor, Determinism & Oracle Parity

1. **Extreme-scale robustness:** `l2_norm`, `exact_pow2_scale`, SVD, SymEig, and equilibrated solvers must handle the full finite `f64` range (`1e-308` subnormals to `1e308`) via exact power-of-two scaling with zero mantissa distortion, failing explicitly on genuine overflow or unrepresentable underflow.
2. **Bitwise symmetry:** Symmetric outputs (`syrk`, `gram_xtx`, `gram_xtwx`, `xtx_pinv`, `Cholesky::inverse`, `nearest_psd`, `sqrt_psd`, symmetric Lyapunov) must satisfy `out[(i, j)] == out[(j, i)]` bitwise.
3. **Determinism contract:** `Par::Seq` is strictly deterministic. Parallel reductions (`Par::Auto` / `Par::Threads` / pluggable `Executor`) must use fixed block-reduction trees so deterministic mode yields `0`-ULP identical results across `1T == NT`.
4. **Authoritative oracles & mechanical coverage gate:** Every solver must be verified against independent reference implementations (NumPy/SciPy LAPACK, NIST StRD `Longley`/`Filip`/`Wampler`/`Norris`/`Pontius`, and `faer 0.23` in `linearspan-bench`), with relative residual / accuracy `<= 1e-12 * kappa(A)` on dense decompositions, `<= 1e-11` on banded SPD, and `<= 1e-10` on sparse PCG. Public numerical API coverage against live oracles and benchmarks is mechanically ratcheted by `[api_coverage]` in [tools/policy/policy.toml](tools/policy/policy.toml) via `just policy`: newly added public numerical APIs must ship with live oracle and benchmark coverage rather than expanding tracked gap lists.

---

## 5. Work ownership and integration

1. **Partition work by crate or module.** Assign each file and manifest to
   one writer at a time. Coordinate dependent changes across layers and
   verify them in dependency order.
2. **Review numerical changes.** Check derivations, rounding bounds and
   fallback conditions in work on packed kernels, pivoting, scaling,
   spectral reconstruction and sparse ordering. Include independent
   references and adversarial inputs covering cancellation, subnormals
   and ill-conditioning. Apply the safety and Miri rules in section 3.
3. **Audit before committing.** The coordinator checks for public symbols
   without a caller or specification, duplicated math across crates and
   repository hygiene. Run `just ci` sequentially before integration.
   Use the [release criteria](docs/developer/release-readiness.md) to
   decide what ships. Application maintainers own downstream integration
   and migration.

---

## 6. Build Budget & Verification Gates

- **Serialize Cargo invocations:** Never run concurrent `cargo` commands against the same `target/` directory. Respect `CARGO_BUILD_JOBS=4` (configured in `.cargo/config.toml` and [justfile](justfile)).
- **Repository hygiene.** Keep absolute local paths, personal emails,
  credentials, `.env` files and local dependency overrides out of commits.
  Use the declared workspace and registry dependencies.
- **Required commands (run sequentially via [justfile](justfile)):**

```bash
just check        # fmt + clippy (-D warnings) + policy + cargo-deny + doc-check + cargo check
just lint-no-simd # verify pure-safe scalar fallback build (`--no-default-features --features dense,sparse`)
just msrv         # cargo +1.89 check --all-targets
just test         # workspace unit, integration, and doc tests
just miri         # Miri strict-provenance on L0/L1
just miri-avx2    # Miri strict-provenance + AVX2+FMA on L1 SIMD
just miri-avx512  # Miri strict-provenance + AVX-512+FMA on L1 SIMD
just ci           # check + msrv + test
```
