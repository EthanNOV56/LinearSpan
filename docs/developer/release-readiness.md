# LinearSpan 0.1.0 release criteria

[Developer guide](README.md) · [Measurements](verification/benchmarks.md) · [Later work](roadmap.md)

**Release pending.** LinearSpan must verify its numerical contracts, beat the
reference implementations on the required workloads and pass the build and
packaging checks below. The [benchmark report](verification/benchmarks.md)
records timing gaps and a failed comparison. Rerun the current suite on the
release revision before claiming a speedup.

Application maintainers test their integrations independently. If a library
operation fails or runs slowly, please [open an issue](https://github.com/EthanNOV56/LinearSpan/issues) with a minimal
example, the expected and observed results, version and enabled features.

## Scope of 0.1.0

Fix correctness, performance, API and documentation issues in the existing
linear algebra operations. The [roadmap](roadmap.md) tracks new capabilities
after 0.1.0. The [public API tests](../../crates/linearspan/tests/public_api.rs)
exercise these contracts through the facade.

| Specification | What to verify |
| --- | --- |
| [Core](specifications/core.md) | Check storage ownership, strided views, CSR slices with nonzero offsets, serialization, accurate sums, scaling and scratch reuse. |
| [BLAS](specifications/blas.md) | Check widening and tile conversion, vector and matrix products, triangular solves and symmetric updates across layouts and transposes. Preserve padding. |
| [Dense](specifications/dense.md) | Check equilibrated solves, QR rank decisions, weighted projections, minimum-norm fits, spectra, matrix equations and factor reuse. |
| [Sparse](specifications/sparse.md) | Check finite CSR and CSC arithmetic, duplicate triplets, symbolic fill for each permutation, direct and iterative solves, compact and padded bands and selected inverse traces. |

## Performance decision

Use the [case list](../../tools/benchmark_cases.tsv) and
[measurement protocol](verification/benchmarks.md#reproducing-the-current-suite).
The main suite measures 109 pairs against faer, six against independent
ordering and solver references, and 11 one-sided observations. The small
suite measures 20 pairs against faer on each core type. A required pair
wins only if both results validate and the unrounded
`baseline median / LinearSpan median` exceeds **1 in every run**.
Ties, losses, missing data and failed validation remain open. One-sided
observations carry no verdict. Track the higher targets separately.

Check [all scheduled rivals](verification/benchmarks.md#comparing-all-scheduled-rivals)
on the release revision. This report covers 271 pairs across 77 workloads.
Each workload must pass against every scheduled implementation for that
input and thread count. Keep a comparison open if either implementation
fails validation. Report the main and ecosystem results separately because
their workloads overlap. Identify operations without comparative timings
and limit performance claims to measured inputs.

| Regime | Comparisons and performance targets |
| --- | --- |
| Small batches | Target 1.5–3× against faer 0.23 for 10,000 distinct 20 × 5 QR solves, 32 × 16 QR, Cholesky and SymEig at orders 32 and 128. Target 2–5× for direct small BLAS-3 kernels. |
| Tall and row-major | Target 1.1–2× for 50,000 × 20 Gram, weighted Gram and QR, and 252 × 1,000 row-major SYRK. Measure `AAᵀ` and `diag(d) + BᵀB / 251` separately. Fused weighted Gram must [use less scratch](verification/benchmarks.md#weighted-gram-memory) than materializing `WX`. |
| Dense | Beat faer 0.23 on GEMM, Cholesky, LU, pivoted QR, SymEig and thin SVD at orders 128, 256, 512 and 1,024. Aim for at least 105% of faer throughput on large matrices. Measure ordered QR separately. |
| Sparse and banded | On a 50 × 50 grid compare Cholesky factor-and-solve and retained solves with faer, ordering plus symbolic fill with AMD 0.2.2, and Jacobi-PCG with an independent iteration. Compare fresh and retained solves and both Takahashi traces on a 100,000-row bandwidth-2 system with pentadiagonal LDLᵀ. |

Match inputs, layouts, outputs, accuracy, thread budgets and allocation
policies. Include required conversions and validate outside the timer.
Separate owned and warmed calls. Repeat sequential and four-thread runs
where supported. Record revision, hardware, build flags, features, baseline
versions, seeds, observed parallelism, sample counts, medians, variability,
allocations and peak memory. Profile misses and rerun.

## Verification and release

Run the [workspace checks](../../justfile) sequentially with four build jobs.
Use Python 3 with NumPy and SciPy for independent numerical checks.
Testing the entire workspace with `--all-features` includes the benchmark
crate's optional solver adapter and needs system OpenBLAS development
files. The five publishable crates have no such requirement.

```sh
just ci
just lint-no-simd
cargo test -p linearspan-blas --no-default-features
cargo test --workspace --all-features
RUSTDOCFLAGS="-D warnings" cargo doc --workspace --all-features --no-deps
just miri
just miri-avx2
just bench --oracles
just bench --scipy
just bench --bench
just publish-check
```

- **Numerical accuracy.** Check each solver against independent references
  including faer and [SciPy](../../tools/scipy_oracles.py). Require relative
  errors or residuals ≤ `1e-12 × κ(A)` for dense decompositions, ≤ `1e-12`
  for direct sparse solves, ≤ `1e-10` for PCG and ≤ `1e-11` for banded SPD.
  Compare clustered and repeated spectra with QR and LAPACK. Require
  absolute Frobenius orthogonality errors and relative reconstruction
  errors ≤ `1e-13`.
- **Regression accuracy.** Target 10–12 certified digits on the six
  [NIST designs](../../crates/linearspan-bench/src/nist.rs). One-pass
  thresholds allow fewer digits on Filip and Wampler1. Require 12 digits
  for refined fits against exact rational solutions of the binary64 inputs.
  The exact fit to Filip's rounded powers reaches 7.63 certificate digits.
  Report it alongside the [centered fit](architecture/numerics.md#recovering-the-coefficients-of-the-original-polynomial),
  which must recover 12 certified digits for all 11 original coefficients
  and the residual standard deviation in the centered basis.
- **Contracts.** Check typed errors for invalid shapes, overflow, non-finite
  numerical inputs, invalid pivots and non-convergence. Test subnormals and
  extreme finite scales, scalar and SIMD parity across tails and strides,
  bitwise symmetry and deterministic results across thread counts.
- **Storage reuse.** Require zero allocations per warmed iteration in the
  four `zero_alloc_*` suites. Test factorization separately from reuse.
  Exercise `ColPivQrBuffer`, `ThinSvdBuffer` and `SymEigBuffer` with
  `Par::Seq` and a warmed `Par::with_batch`. Preallocate a `Workspace`
  for PCG and Takahashi traces.
- **Build.** Verify Rust 1.88 and isolated default, scalar,
  dense-only, sparse-only, Rayon and Serde builds. Preserve the
  [pure Rust dependency boundaries](architecture/overview.md) and keep
  comparison libraries in `linearspan-bench`.
- **Public API.** Review every public signature against the Rust API
  Guidelines. Check names, argument order, borrowing matrices and
  columns as views or slices, `#[must_use]`, error messages in `Debug` and
  `Display`, and explicit facade re-exports. Remove public items without
  a production caller or a specification.
- **Rustdoc.** Review crate, module and public item documentation across
  the five publishable crates. Cover arguments, errors, safety where
  applicable, complexity, numerical guarantees, determinism and
  allocations. Run the examples as doctests in `just ci` and build
  all-feature documentation with warnings denied.
- **Release materials.** Check the root and crate READMEs, feature guide,
  changelog, both licenses, benchmark and NIST/SciPy accuracy tables,
  and repository hygiene. Verify each package's description, keywords,
  categories, repository and documentation links.
- **Packaging.** Inspect the contents and builds of all five archives
  with `just publish-check`. Dry-run publication in dependency order.
  Once all checks pass, publish
  `linearspan-core`, `linearspan-blas`, `linearspan-dense`,
  `linearspan-sparse` and `linearspan` in that order. Keep
  `linearspan-bench` private.
