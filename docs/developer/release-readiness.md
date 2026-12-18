# LinearSpan 0.1.0 release criteria

[Developer guide](README.md) · [Measurements](verification/benchmarks.md) · [Later work](roadmap.md)

**Release pending.** LinearSpan must verify all three caller contracts, beat
the implementations they use today and pass the repository checks below.
Run acceptance tests and benchmarks here. Each consumer schedules migration and
application CI separately. This replaces the downstream prerequisites in
[ADR-001](decisions/ADR-001-four-layer-pure-rust-architecture.md) and Waves 5–8.

## Scope of 0.1.0

Keep the first release focused on the caller contracts below. Fix incorrect
results, performance gaps and API or documentation issues within that scope.
Evaluate new functionality from other libraries in the
[post-0.1.0 roadmap](roadmap.md). Additional comparative tests can
strengthen evidence for an existing requirement. Neither the inventory
size nor universal coverage of every comparison library is a release target.

## Caller coverage

Use the [core](specifications/core.md), [BLAS](specifications/blas.md),
[dense](specifications/dense.md) and [sparse](specifications/sparse.md)
specifications. The middle column identifies code and tests to inspect.
The [public API integration tests](../../crates/linearspan/tests/caller_contracts.rs)
exercise representative calculations for each caller. For each row, record
passing tests on the release revision and measurements for its hot paths.

### ArborSum (`arborsum`)

| Caller need | Evidence in LinearSpan | Acceptance work |
| --- | --- | --- |
| Dataset views and arena reuse | Core `mat/view.rs`, `arena/aligned_vec.rs`, `zero_alloc_arena` | Check strided `MatRef::as_storage_slice` bounds, interior gaps, empty and split views. Verify `AlignedVec::pop` transfers ownership once, including zero-sized values, and preserves capacity and alignment. |
| Sparse datasets with missing values | [Core CSR contract](specifications/core.md), sparse `csr.rs` slicing and rejection tests | Preserve `f32`/`f64` NaN and ±Inf bits through nested `CsrStorage` row slices with a nonzero base. Verify borrowed pointers, empty rows, implicit zeros and first-error rejection at the numerical `CsrView` boundary. |
| Tree prediction and SHAP routing | BLAS `blas1.rs` tile, widening and dot tests, `zero_alloc_blas` | Compare both tile conversions with the existing blocked loops on padded, unaligned and tail tiles. Check missing values, untouched padding, widened dot products and scratch reuse. |
| Custom pool | Core `par.rs` | Run core and BLAS with zero external dependencies, Rayon and Serde off. Exercise `ParallelExecutor` with inner `Par::Seq`. Kernels taking `Par` have no executor parameter. |
| Linear leaves and multi-output scoring | Dense `qr_small.rs` and `cholesky.rs`, sparse `spmv.rs` | Exercise finite inputs for leaf QR, Cholesky and CSR products. Compare packed `spmm_csr_into` and strided `spmm_csr_view_into` results. Check untouched padding and zero allocations. |

### StatOxide (`so-linalg` and its consumers)

| Caller need | Evidence in LinearSpan | Acceptance work |
| --- | --- | --- |
| Matrix, vector and NumPy buffers, serialization, group arithmetic | Core `mat/owned.rs`, `vec.rs`, `validate.rs`, `exact.rs`, `norm.rs` | Check packed and strided layouts, zero-copy vector adoption, finite `(rows, cols, row_major_data)` round trips, first invalid offset, cancellation and exact scaling. Keep HDFE, grouping and error translation in the application. |
| Regression and panel products | BLAS `blas2.rs`, `blas3/`, `zero_alloc_blas` | Compare GEMV/GEMM transpose combinations, GER, quadratic forms, triangular solves including transposes, symmetric Gram and fused weighted Gram with the current loops and faer. Measure peak scratch against materialized `WX`. |
| Least squares, inference and rolling fits | Dense `qr.rs`, `qr/solve.rs`, `qr_small.rs`, `zero_alloc_dense` | Exercise the fast path and forced pivoting. Check rank, tolerance, independent columns, zero dependent coefficients, `xtx_pinv`, leverage, inverse-transpose, bilinear and multi-contrast results. Compare Givens push and merge with batch fits. |
| Linear systems, PCA, multivariate and time-series spectra | Dense `cholesky.rs`, `lu.rs`, `svd.rs`, `symeig.rs`, `schur.rs` | Check equilibrated multi-RHS solves, inverse, determinant sign and log magnitude, thin bases, minimum-norm SVD, PSD functions, generalized eigenvectors and complex companion spectra. Time factorization and reuse separately. Test `ColPivQrBuffer`, `ThinSvdBuffer` and `SymEigBuffer` across rank and layout changes under the counting allocator. |
| State-space and distribution calculations | Dense `matrix_eq.rs` residual and fallback tests | Compare discrete Lyapunov and Sylvester solves, Woodbury updates, Kronecker and Khatri–Rao products with independent references. Include unstable inputs and the small Sylvester fallback. |
| Sparse regression | Sparse `csc.rs`, `cholesky.rs`, `pcg.rs`, `zero_alloc_sparse` | Verify duplicate triplets and transpose products. Use lower storage for direct solves and full symmetric input for PCG. Check true residuals, nonpositive curvature and iteration limits. Check the residual after unscaling and verify `pcg_workspace_bytes` under the counting allocator. |
| HP filtering and splines | Sparse `banded.rs` large HP and dense inverse tests | Verify compact and padded bands. Compare Takahashi traces with dense references at bandwidths 1, 2, 3 and 5 and with the existing pentadiagonal routine at bandwidth 2. |

### alfa.rs

| Caller need | Evidence in LinearSpan | Acceptance work |
| --- | --- | --- |
| Risk covariance, attribution, spectral projection and style portfolios | BLAS `syrk_plus_diag_into`, `gemv_into`, `quad_form`, dense `SymEig` and `ThinSvd` tests | Compare native row-major `diag + scale × BᵀB`, low-rank products and both PSD certificate and clipping paths with the existing risk kernels. Check symmetry, extreme scales, spectral ranks and explicit zero truncation. |
| Portfolio risk budgeting and strategy Gram statistics | `Cholesky::factor_in_place`, `solve_with_factor_into`, BLAS Gram tests | Time complete Newton linear steps with reused buffers and compare Gram updates with current accumulations. Test non-SPD failures and deterministic reductions. |
| Expression regressions and neutralization | Dense `SmallQr`, `WeightedMgsBasis` and `weighted_mgs_project` | Compare row-major panels with the existing small QR and two-pass weighted MGS. Check the rank cutoff, retained columns, weighted orthogonality and repeated projection. Include 100,000–1,000,000 solves per panel. |
| Book controls before KKT allocation | Sparse `amd.rs` and independent [graph elimination tests](../../crates/linearspan-sparse/tests/amd_symbolic.rs) | `strict_lnz_for_order` counts the permutation supplied by the caller. [Four upper KKT fixtures](../../crates/linearspan-bench/src/kkt.rs) exercise `amd 0.2.2` with the QDLDL threshold, fill, dense rows and strict CSC payload limits. **Open.** Verify [the full solver memory budget](specifications/sparse.md) for the assembled pattern, including work buffers, any preprocessing, and peak allocations. Keep Clarabel as the conic solver. |

## Performance decision

Start with [the release harness](../../crates/linearspan-bench/src/bench.rs).
It times paired faer, AMD and local reference cases and labels one-sided
observations separately. See the [measurement protocol](verification/benchmarks.md). Keep third-party comparisons in `linearspan-bench`. For handwritten kernels,
use versioned, equivalent local baselines with documented provenance. Compare
the same inputs, layouts, outputs, accuracy, validation, thread budgets and
allocation policies. Verify outputs outside timing. Split owned and warmed
calls, and include any required conversions in end-to-end timings.

| Workload | Required comparison |
| --- | --- |
| Small batches | Retain the 1.5–3× target against faer 0.23 and current caller routines. Include 10,000 solves at 20×5, 32×16 QR, and Cholesky and SymEig at 32 and 128. Target 2–5× for direct small BLAS-3 kernels. |
| Tall and row-major | Target 1.1–2× on 50,000×20 Gram, weighted Gram and QR, and 252×1,000 row-major SYRK. Measure `AAᵀ` and the caller's `BᵀB` plus diagonal separately. Require less memory than materializing `WX`. |
| Dense | Beat faer 0.23 on GEMM, Cholesky, LU, pivoted QR, SymEig and thin SVD at 128, 256, 512 and 1,024. Aim for 105% or more of faer throughput on large matrices. Separate unpivoted QR from pivoted QR. |
| Sparse and banded | Compare 50×50 grid factor-and-solve and reused solves with faer. Check AMD ordering plus symbolic fill and compare Jacobi-PCG, the 100,000-row bandwidth-2 HP solve and both Takahashi traces against their local references. Establish equivalence to caller workloads separately. A general CSC solve cannot establish a banded or iterative speedup. |

Use unrounded `baseline median / LinearSpan median` per workload. A speedup
requires a ratio **greater than 1**. Track the higher engineering targets
separately. Missing, tied or inconclusive comparisons stay open. Repeat sequential and four-thread cases
where supported. Profile shortfalls and rerun. Record
revision, hardware, compiler flags, features, seeds, actual parallel execution,
sample counts, medians, variability, allocation counts and peak memory in the
[benchmark report](verification/benchmarks.md). Requested threads alone cannot prove scaling.

## Verification and release

1. **Accuracy.** Run `just bench --oracles` for NIST and faer. Run
   `just bench --scipy` with NumPy and SciPy available to `python3`.
   The [SciPy suite](../../tools/scipy_oracles.py) covers dense, spectral,
   matrix equation, banded and sparse cases. Extend coverage for any remaining
   solvers without independent references. Require dense relative
   error ≤ `1e-12 × κ(A)`, sparse direct ≤ `1e-12`, PCG ≤ `1e-10` and banded
   ≤ `1e-11`. Compare clustered and repeated spectra against QR and LAPACK with
   orthogonality and relative reconstruction errors ≤ `1e-13`. Check all six
   [NIST datasets](../../crates/linearspan-bench/src/nist.rs) against the
   10–12 digit target. The one-pass Filip and Wampler1 thresholds allow fewer
   digits. The optional refined fit also checks all six exact binary64
   problems against rational oracles with a 12-digit minimum. On Filip the
   exact optimum of the rounded powers reaches only 7.63 certificate digits.
   [Centering before forming powers](architecture/numerics.md#recovering-the-coefficients-of-the-original-polynomial)
   is tested separately. Require 12 certified digits for all 11 coefficients
   returned to the original variable and for the residual standard deviation
   computed in the centered basis. Keep the raw-design result visible.
2. **Contracts.** Check typed errors for invalid shapes, overflow, non-finite
   numerical inputs, invalid pivots and non-convergence. Test subnormals through
   extreme finite scales, scalar and SIMD parity over tails and strides, bitwise
   symmetry and identical results at one and multiple threads. Extend the four
   `zero_alloc_*` suites to require **zero allocations per warmed iteration**
   for each hot path. Test factorization separately from reuse. Exercise `ColPivQrBuffer`,
   `ThinSvdBuffer` and `SymEigBuffer` under both `Par::Seq` and a warmed
   `Par::with_batch`. Check PCG and Takahashi trace with a preallocated
   `Workspace`.
3. **Repository checks.** Run the following sequentially with four build jobs.
   Verify isolated default, scalar, dense-only, sparse-only, Rayon and Serde
   builds as well. Review `--bench` rows against the targets above.

   ```sh
   just ci
   just lint-no-simd
   cargo test -p linearspan-blas --no-default-features
   cargo test --workspace --all-features
   RUSTDOCFLAGS="-D warnings" cargo doc --workspace --all-features --no-deps
   just miri
   just miri-avx2
   just bench --bench
   just publish-check
   ```

4. **Packaging.** Audit public callers, names, conversions, error messages,
   re-exports, rustdoc contracts and runnable examples. Review READMEs, features,
   changelog, licenses, accuracy tables, registry metadata and repository hygiene.
   `just publish-check` lists contents, packages all five crates and builds
   the unpacked sources. Dry-run publication in dependency order.
   Once all checks pass, release
   `linearspan-core`, `linearspan-blas`, `linearspan-dense`,
   `linearspan-sparse` and `linearspan` in that order. Keep `linearspan-bench` private.
