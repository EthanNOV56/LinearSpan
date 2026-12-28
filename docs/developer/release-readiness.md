# LinearSpan 0.1.0 release criteria

[Developer guide](README.md) · [Measurements](verification/benchmarks.md) · [Later work](roadmap.md)

The [0.1.0 measurements](verification/benchmarks.md) cover the library
and benchmark sources at `3b5149c`. All required timing pairs met
the release limit. The [roadmap](roadmap.md#after-010) tracks the
remaining gaps against individual drivers.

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

**0.1.0 limit.** Each required pair passes the timing check when both
outputs validate and the LinearSpan median time is **at most 1.5 times**
the baseline median in every run. Equality at 1.5 passes. A **win** means
LinearSpan took strictly less time in every run. Report wins, other
passing pairs, overruns and invalid results separately. Use the
[0.1.0 timing check](verification/benchmarks.md#checking-the-010-timing-limit)
on the unrounded times. Keep the scheduled inputs, drivers, sample plans and
accuracy limits. Check the documented rounding order for each reduction
and require bitwise determinism across thread counts.

**Main and small suites.** Use the [full case list](../../tools/bench/benchmark_cases.tsv)
and [strict comparison](verification/benchmarks.md#reproducing-the-current-suite)
to report wins. Apply the 0.1.0 limit to all 115 main pairs (109
against faer and six against independent references) in three runs and
all 20 small pairs in five runs on each core type. The 11 one-sided
observations carry no verdict.

**Ecosystem suites.** Run [all scheduled rivals](verification/benchmarks.md#comparing-all-scheduled-rivals)
on the release revision. Apply the 0.1.0 limit to all 28 workloads in the
six operations below in three runs. This covers 98 pairs across the four
[schedules](../../tools/bench/ecosystem_plan.py), including every driver for
each input and thread count. At `3b5149c` one-thread comparisons used
CPU 2 on both sides and four-thread comparisons used CPUs 0–3.
The last column reports the largest LinearSpan time divided by
baseline time across all pairs and runs for that operation.

| Operation | Workloads | Pairs | Strict wins | Worst time ratio |
| --- | ---: | ---: | ---: | ---: |
| Dot product (`dot`) | 2 | 8 | 6 | 1.0495× |
| L2 norm (`norm`) | 2 | 8 | 6 | 1.3203× |
| GEMM (`gemm`) | 10 | 32 | 30 | 1.0123× |
| LU factorization and solve (`solve`) | 9 | 29 | 28 | 1.0276× |
| Least squares (`lstsq`) | 4 | 18 | 18 | 0.8211× |
| Reused Cholesky solve (`cholrhs`) | 1 | 3 | 3 | 0.8621× |

Of the 98 required ecosystem pairs, 91 won every run and
7 others met the release limit. At `0eb1776`, five pairs exceeded
1.5× on the 4,099-element dot, the 17-element norm and GEMM of order 8.
The earlier run allowed CPU migration on one thread. See the
[scheduling diagnostic](verification/benchmarks.md#scheduling-diagnostic)
for a repeat under that policy on the new code.

Report all 98 workloads and 314 pairs across the four ecosystem suites
separately from the overlapping main suite (expanded from the original
`3b5149c` `0.1.0` set of 77 workloads and 271 pairs). Record outstanding
timing gaps and invalid baselines in the [roadmap](roadmap.md#after-010).
For the non-required follow-up workloads only the timing requirement is
deferred. Missing data or any LinearSpan validation failure blocks release.
An invalid pair has no speed ratio. Limit claims to measured inputs.

On the `0.1.5` formal release refresh at `2e254fc` (see the
[Wave 6 snapshot](verification/benchmarks.md#post-014-wave-6-2e254fc-formal-release-refresh--snapshot)),
`--release-0-1 --all-rivals` passed with **zero overruns across all 314
pairs**: `105/105` required ecosystem pairs met the 1.5× limit (`92` strict
wins, `13` within 1.5×, `0` over, `0` invalid) and `208/209` valid follow-up
pairs met the 1.5× limit (`207` strict wins, `1` within 1.5×, `0` over, `1`
baseline-only failure in `nalgebra 0.34.2 ThinSvd 1024x1024` seed
`345195328`), achieving **`299/314` strict wins across all 8 rival stacks**
(including clean sweeps of **Eigen `35/35`**, **CHOLMOD `1/1`**, and
**`ndarray-linalg` `21/21`**, plus **`66/70`** against NumPy and **`50/51`**
against SciPy), **`85/98`** all-rivals workload wins, and `0` LinearSpan
validation failures. The 5-run small suite passed on both P-core (`20/20`
wins) and E-core (`19/20` wins, `1` within 1.5×), all `22/22` `wave4`
Woodbury/projector benchmarks and all `7/7` multi-operator `pipelines`
composition benchmarks beat their baselines (`1.92 MiB` 4T burst `VmHWM`
delta under the shared `<= 16 MiB` TLS `Workspace` pool), live API coverage
reached `347/347` (`0` gaps), SciPy/Analytic oracles passed `91/91` and
`25/25`, Miri passed across `x86_64`, `tls_workspace_pool`, AVX2+FMA, and
cross-arch `aarch64` NEON (`edf9e322`), and `just publish-check` passed for
all five publishable crates.

The following are longer-term performance targets.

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
files. The seven publishable crates have no such requirement.

```sh
just ci
just lint-no-simd
cargo test -p linearspan-blas --no-default-features
cargo test --workspace --all-features
RUSTDOCFLAGS="-D warnings" cargo doc --workspace --all-features --no-deps
just miri
just miri-avx2
just miri-avx512
just bench --oracles
just bench --scipy
just bench --bench
just publish-check
```

- **Numerical accuracy.** Check each solver against independent references
  including faer and [SciPy](../../tools/oracles/scipy_oracles.py). Require relative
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
  `zero_alloc_*` suites (`zero_alloc_arena`, `zero_alloc_vml`,
  `zero_alloc_blas`, `zero_alloc_fft`, `zero_alloc_dense`, and
  `zero_alloc_sparse`). Test factorization separately from reuse.
  Exercise `ColPivQrBuffer`, `ThinSvdBuffer` and `SymEigBuffer` with
  `Par::Seq` and a warmed `Par::with_batch`. Preallocate a `Workspace`
  for PCG and Takahashi traces.
- **Build.** Verify Rust 1.89 and isolated default, scalar,
  dense-only, sparse-only, Rayon and Serde builds. Preserve the
  [pure Rust dependency boundaries](architecture/overview.md) and keep
  comparison libraries in `linearspan-bench`.
- **Public API.** Review every public signature against the Rust API
  Guidelines. Check names, argument order, borrowing matrices and
  columns as views or slices, `#[must_use]`, error messages in `Debug` and
  `Display`, and explicit facade re-exports. Remove public items without
  a production caller or a specification.
- **Rustdoc.** Review crate, module and public item documentation across
  all seven publishable crates. Cover arguments, errors, safety where
  applicable, complexity, numerical guarantees, determinism and
  allocations. Run the examples as doctests in `just ci` and build
  all-feature documentation with warnings denied.
- **Release materials.** Check the root and crate READMEs, feature guide,
  changelog, both licenses, benchmark and NIST/SciPy accuracy tables,
  and repository hygiene. Verify each package's description, keywords,
  categories, repository and documentation links.
- **Packaging.** Inspect the contents and builds of all seven archives
  with `just publish-check`. Dry-run publication in dependency order.
  Once all checks pass, publish
  `linearspan-core`, `linearspan-vml`, `linearspan-blas`,
  `linearspan-fft`, `linearspan-dense`, `linearspan-sparse`, and
  `linearspan` in that order. Keep `linearspan-bench` private.
