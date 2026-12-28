# Developer guide

[Documentation](../README.md) · [User guide](../user-guide/README.md) · [Changelog](../../CHANGELOG.md)

## Change the implementation

Read the [architecture](architecture/overview.md) for dependency direction, layout
and execution policy. [ADR-001](decisions/ADR-001-four-layer-pure-rust-architecture.md)
records the core four-layer design, [ADR-002](decisions/ADR-002-orthogonal-vml-sibling-crate.md)
governs `linearspan-vml`, and [ADR-003](decisions/ADR-003-pure-rust-fft-sibling-crate.md)
governs `linearspan-fft`. Use the [release criteria](release-readiness.md)
for the current scope.

| Working on | Contract | Code and examples |
| --- | --- | --- |
| Views, numerical primitives or scratch | [Core](specifications/core.md) | [linearspan-core](../../crates/linearspan-core/README.md) |
| Zero-dep SIMD transcendentals (`exp`/`ln`/`sqrt`/`pow`) | [ADR-002](decisions/ADR-002-orthogonal-vml-sibling-crate.md) | [linearspan-vml](../../crates/linearspan-vml/README.md) |
| Products, triangular solves or SIMD | [BLAS](specifications/blas.md) | [linearspan-blas](../../crates/linearspan-blas/README.md) |
| Pure-Rust PocketFFT-style FFT, RFFT and DCT | [ADR-003](decisions/ADR-003-pure-rust-fft-sibling-crate.md) | [linearspan-fft](../../crates/linearspan-fft/README.md) |
| Dense factors, spectra or equations | [Dense](specifications/dense.md) | [linearspan-dense](../../crates/linearspan-dense/README.md) |
| Compressed matrices, ordering or banded solves | [Sparse](specifications/sparse.md) | [linearspan-sparse](../../crates/linearspan-sparse/README.md) |
| Imports and feature selection | [Facade](../../crates/linearspan/src/lib.rs) | [Public API tests](../../crates/linearspan/tests/public_api.rs) |

Start a numerical change with a failing property or measured workload.
Keep test inputs independent of the implementation. Check the
[numerical reasoning](architecture/numerics.md) for error bounds, counterexamples and
cases that distinguish two mathematically different answers.

## Verify a change

Run the commands from the repository root, one at a time. The workspace
uses Rust 2024, MSRV 1.89 and four build jobs. [The recipes](../../justfile)
show the exact toolchains and flags.

The [GitHub Actions workflow](../../.github/workflows/ci.yml) runs on pull
requests, pushes to `main` and manual dispatch. One Linux runner runs
`just ci` with NumPy and SciPy installed, then lints and tests the scalar
build. On pull requests it checks the diff against the first parent of
the merge commit. When AVX2 and FMA are available, it also checks the
[short dot product regression](verification/benchmarks.md#short-dot-product-regression)
in release mode with SIMD on and off. A separate Linux runner runs
`just miri` followed by `just miri-avx2` with nightly Rust, Miri and `rust-src`.

The [tools directory](../../tools/) is for maintainers. Use `just policy` to
check the workspace and `just publish-check` to inspect the crates. The
remaining Python code runs or validates comparisons, indexes upstream tests
and tests the tools themselves. No published crate requires Python.

| Change | Local checks |
| --- | --- |
| Every change | `just ci` runs formatting, Clippy, policy, dependency audit, rustdoc, build, MSRV and tests. |
| Features or dispatch | `just lint-no-simd`, `cargo test --no-default-features --features dense,sparse` and `cargo test --workspace --all-features` |
| Audited low-level files | `just miri`, `just miri-avx2`, and `just miri-avx512` with nightly Miri. Check the [allowlist](../../tools/policy/policy.toml) first. |
| Scratch or allocation behavior | Run the affected crate's `zero_alloc_*` integration test. Warm the operation at the measured shape and thread budget. |
| Package contents | `just publish-check` lists and compiles all seven publishable packages against a fresh local registry, then compares the license texts in each archive with the workspace copies. It saves verified `.crate` files under Cargo’s `target/package/` directory. |

## Evaluate accuracy and speed

- `just bench --oracles` checks NIST fits, faer comparisons and symbolic fill.
- `just bench --scipy` checks numerical outputs using NumPy, SciPy and
  independent rational or analytic references.
- `just bench --bench-small` times small Rust kernels.
  `just bench-ecosystem --smoke` checks the Rust and NumPy benchmark
  adapters. `just bench-ecosystem --scipy` times the separate solver suite.
  For the [native benchmark suites](verification/benchmarks.md#native-benchmark-suites),
  run `just bench-ndarray-linalg` or `just bench-eigen`.
  Use [compare_benchmarks.py](../../tools/bench/compare_benchmarks.py) to score
  repeated runs as described in the [measurement protocol](verification/benchmarks.md).
- [Upstream regressions](verification/upstream-regressions.md) records where a test
  property came from and how to reproduce the static inventory.

## Decide what ships

Use the [0.1.0 checklist](release-readiness.md) for current numerical contracts,
numerical thresholds, timing evidence and packaging. File new mathematical
capabilities in the [post-0.1.0 roadmap](roadmap.md). An item there
does not enlarge the first release.
