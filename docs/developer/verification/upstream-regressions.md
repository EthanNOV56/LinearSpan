# Upstream regression provenance

[Developer guide](../README.md) · [Benchmark protocol](benchmarks.md#current-comparison-protocol) · [Roadmap](../roadmap.md)

`crates/linearspan/tests/upstream_regressions.rs` exercises the public Rust API. The cases were derived from mathematical properties in the installed source distributions below. All inputs and reference calculations are independent. No upstream code, fixtures, runtime dependencies or random generators are required. Paths are relative to the unpacked crate or Python distribution. Line numbers identify the inspected versions.

## Inventory of linear algebra tests

The [inventory tool](../../../tools/bench/upstream_linalg.py) reads directories
named `linalg` in the first five checkouts. The dedicated ndarray-linalg
repository uses `ndarray-linalg/{src,tests}` and `lax/src`. Its examples,
benchmarks and build outputs stay outside the count. Store all six checkouts
under an ignored source root, then regenerate the index from the workspace root.

```sh
python3 -B tools/bench/upstream_linalg.py --root target/oss --out target/upstream-linalg
```

| Checkout | Source revision | Files with tests | Templates | Unique |
| --- | --- | ---: | ---: | ---: |
| faer-rs | `0ecd846` | 59 | 139 | 139 |
| nalgebra | `3142794` | 33 | 190 | 190 |
| ndarray | `53df84a` | 1 | 11 | 11 |
| numpy | `df5ad65` | 3 | 133 | 133 |
| scipy | `dcd1437` | 47 | 1,654 | 1,648 |
| ndarray-linalg | `19232cc` | 34 | 198 | 196 |
| **Total** | | **177** | **2,325** | **2,317** |

`all.csv` preserves every origin, `unique.csv` lists one representative per
SHA-256 group and `summary.json` records revisions and the Python version.
The index contains no upstream source. Use clean checkouts and the same
Python version to compare fingerprints. The counts above used Python 3.14.
Benchmark versions and the original four regression sources below come
from separate pinned releases.

This is a static count. It excludes doctests, nested Python helpers,
placeholder bodies and SciPy's ignored Cython examples. The scanner retains
test parameters, decorators, assertions and data literals. It removes names
of test functions, formatting and comments. It does not expand macros,
parameter sets, inherited methods or feature combinations. Semantically
similar tests in different languages can have different hashes. A shared
body may exercise multiple operations through class fixtures. For example,
the same bad vector length checks in SciPy's `test_fblas.py` cover AXPY,
copy and swap. Keep each operation when deriving a regression. Select cases
for their mathematical content and Rust caller contracts. The index also
contains wrapper, backend and expected-failure checks.

The first five sources contributed 2,121 unique templates. The sixth
includes 41 templates whose names are assembled by `paste::item!`.
In `ndarray-linalg/tests/arnoldi.rs`, the real and complex pairs each
invoke the same routine with the same arguments despite different test
names. Review the body before attributing an algorithm to a test.

In SciPy the dense directory has 1,286 distinct templates. The sparse
directory has 363. Both include the same zero-matrix exponential test.
Their union has 1,648. Tests outside the named directories, including
matrix operations defined in array modules, are outside these counts.

The [roadmap](../roadmap.md) groups future work by mathematical operation
across test suites and APIs. It also identifies selected sparse operations
outside these directories. Those examples do not change the inventory.

## faer 0.23.2

| Source and test | LinearSpan case and mathematical check | Benchmark suitability |
| --- | --- | --- |
| `src/linalg/reductions/norm_l2.rs:198` • `test_norm_l2` | `faer_norm_tracks_exact_binary_scales_across_vector_tails` checks a real slice in place of a matrix reduction. One or four disjoint Pythagorean pairs give norms of 5 or 10 times the scale, including the least positive subnormal. | Sweep lengths around SIMD boundaries with initialized slices outside the timer. |
| `src/linalg/svd/mod.rs:890` • `test_special` | `faer_rank_one_thin_svd_reconstructs_tall_and_wide` uses a signed outer product in both orientations. Check rank, leading value and scaled reconstruction without relying on singular vector signs. Only real thin factors are requested. | Time tall and wide reductions separately. Label rank-one inputs as degenerate since deflation changes cost. |

## ndarray 0.17.2

Both cases originate in `src/linalg/impl_linalg.rs`. The upstream tests classify BLAS layout eligibility. Here the public view and its transpose also feed a real f64 Gram product. With zero-based indices and nine columns, summing (i+k)(j+k) gives 9ij + 36(i+j) + 204. NaN padding exposes accidental reads in the reduction.

| Source test | LinearSpan case and layout | Benchmark suitability |
| --- | --- | --- |
| Line 1028 • `blas_row_major_2d_skip_rows_ok` | `ndarray_skipped_rows_keep_a_blas_leading_dimension` preserves unit inner stride with a doubled row pitch. | Compare padded and contiguous input with the same logical entries. |
| Line 1037 • `blas_row_major_2d_skip_columns_fail` | `ndarray_skipped_columns_require_general_strides` checks that skipping every other column loses row-major eligibility while the general product remains valid. | Compare packing cost with the unit-stride case using a reused workspace. |

## nalgebra 0.34.2

Both properties come from `tests/linalg/cholesky.rs`. Replace randomized positive-definite inputs with A = 2I + 11ᵀ, where 1 denotes the all-ones vector. This gives independent elementwise references for real dynamic matrices.

| Source test | LinearSpan case and mathematical check | Benchmark suitability |
| --- | --- | --- |
| Line 51 • `cholesky_solve` | `nalgebra_cholesky_solves_multiple_centered_rhs` constructs five right-hand sides from a centered ramp plus column offsets. The ramp has eigenvalue 2 and the constant mode has eigenvalue n+2. This exercises the matrix solve. | Reuse a factor and vary the number of right-hand sides. |
| Line 80 • `cholesky_inverse` | `nalgebra_cholesky_inverse_is_symmetric_and_matches_closed_form` checks every inverse entry against the Sherman–Morrison formula and requires bitwise symmetry. | Measure inversion separately from factorization. |

## NumPy 2.5.5

All three tests come from `numpy/linalg/tests/test_linalg.py`. The Rust cases use two-dimensional real matrices. NumPy also supports stacked arrays and additional input ranks.

| Source test | LinearSpan case and mathematical check | Benchmark suitability |
| --- | --- | --- |
| Line 1716 • `TestMatrixRank.test_matrix_rank` | `numpy_zero_and_partial_rank_follow_a_rectangular_diagonal` checks zero, partial and full column rank on a shifted diagonal through SVD and pivoted QR. | Keep as a correctness gate. |
| Line 1755 • `test_reduced_rank` | `numpy_rank_drops_once_per_independent_column_relation` starts with orthogonal Walsh columns, replaces up to two with independent combinations of retained columns and checks both numerical ranks. | Sweep controlled rank loss and compare the two factorizations separately. |
| Line 1741 • `TestMatrixRank.test_symmetric_rank` | `numpy_symmetric_rank_uses_a_strict_relative_cutoff` converts the absolute threshold idea to the relative ratio used by SVD and PSD pseudoinversion. Check the cutoff and both adjacent floats. SVD can report the rank even when retaining a mode would overflow its reciprocal. PSD pseudoinversion must return a typed error in that case. | Keep as a correctness gate. |

## SciPy 2.1.0.dev0

The cases in `crates/linearspan/tests/scipy_regressions.rs` draw on SciPy commit `dcd143708cd1229024e659dad3e2f6449e9f20d9`. Paths are relative to the checkout root. Each case uses independently constructed real inputs and a mathematical reference.

| Source and test | LinearSpan case and mathematical check | Benchmark suitability |
| --- | --- | --- |
| `scipy/linalg/tests/test_decomp.py:1079` • `TestEigh.test_field_view_strides` | `scipy_strided_eigh_recovers_path_modes` uses element strides 41 and 3 with NaN padding. Check the Dirichlet path spectrum and normalized sine modes up to sign. | Compare strided and contiguous views of the same matrix across sizes. |
| `scipy/linalg/tests/test_decomp.py:1233` • `TestEigh.test_various_drivers_generalized` | `scipy_generalized_eigh_preserves_repeated_null_space` checks the type 1 pencil with A = e₀e₀ᵀ and B = I + 11ᵀ. Verify the sole nonzero root n/(n+1), the eigenvector equations and B-orthonormality across the repeated zero modes. | Keep as a correctness gate for rank deficiency. |
| `scipy/linalg/tests/test_solvers.py:147` • `TestSolveLyapunov.test_cases` | `scipy_discrete_lyapunov_follows_a_nilpotent_shift` checks the exact finite sum for a stable shift with transient growth. Each term moves the forcing down and right and multiplies it by four. Also check bitwise symmetry for symmetric forcing. | Keep as a correctness gate since the powers vanish exactly. |
| `scipy/linalg/tests/test_solvers.py:920` • `TestSolveSylvester.test_singular_warns` | `scipy_discrete_sylvester_rejects_resonance_for_both_rhs_classes` adapts continuous resonance to the discrete equation X − AXB = C. A reciprocal eigenvalue pair makes one output entry identically zero. Require a singularity error for both inconsistent and nonunique systems. | Error path only. |
| `scipy/linalg/tests/test_basic.py:307` • `TestSolveHBanded.test_02_lower` | `scipy_pentadiagonal_solve_separates_low_and_high_frequencies` reuses one lower-band factor for the lowest and highest sine modes of the squared Dirichlet second difference. | Time solves separately from factorization and track conditioning as size grows. |
| `scipy/sparse/linalg/_dsolve/tests/test_linsolve.py:580` • `TestSplu.test_splu_perm` | `scipy_sparse_permutation_restores_disconnected_paths` adapts the permutation check to symmetric sparse Cholesky. Verify inverse permutation and every scaled inverse column using the piecewise linear Green function of each relabeled path. | Time ordering, factorization and individual solves separately. Keep the full inverse check outside timing. |

## ndarray-linalg 0.18.1

These [public API regressions](../../../crates/linearspan/tests/upstream_regressions.rs)
use closed forms. They run without a LAPACK installation. Source paths
are relative to `ndarray-linalg/tests` at revision `19232cc`.

| Source | Property under test |
| --- | --- |
| `det.rs:106`, `cholesky.rs:139`, `eigh.rs:81` | `ndarray_linalg_signed_determinant_and_principal_root` uses a five-entry sign vector u. The spectrum of 4I + uuᵀ is 9, 4, 4, 4, 4 and its principal root is 2I + uuᵀ/5. Check the root and log determinant across power-of-two scales, then row permutation parity for LU. |
| `least_squares_nrhs.rs:75,147` | `ndarray_linalg_full_rank_multi_rhs_across_layouts` uses first differences and their transpose. For each layout of the matrix and responses, check the known residual of the tall fit and the zero-mean minimum-norm solution of the wide system. |

## Solution spaces and spectral projectors

[These tests](../../../crates/linearspan/tests/spectral_regressions.rs) use the
five-source inventory revisions. Each fixture has an analytic reference.

| Upstream test origins | LinearSpan check |
| --- | --- |
| NumPy `numpy/linalg/tests/test_linalg.py:1096` and SciPy `scipy/linalg/tests/test_basic.py:2474` | `deficient_multi_rhs_separates_basic_and_minimum_norm_solutions` uses two column dependencies and known orthogonal noise. QR and SVD agree on fitted values and squared residuals 0, 12 and 3. QR drops coordinates and SVD returns the minimum-norm solution. |
| SciPy `scipy/linalg/tests/test_basic.py:2760` and faer `faer/src/linalg/evd/mod.rs:1482` | `signed_and_positive_part_inverses_follow_distinct_spectral_sums` rotates the spectrum (2, −2, 8, 0) with a Walsh basis. Verify all four Penrose identities for the signed matrix and its positive part separately. |
| faer `faer/src/linalg/evd/tridiag_evd.rs:795` and `faer/src/linalg/svd/bidiag_svd.rs:1847` | `weakly_joined_paths_preserve_pair_projectors_across_solver_crossover` couples two path Laplacians at strengths 0, 2ε and 2⁻²⁰. At orders 32 and 128, check paired eigenvalues, whole two-mode projectors and both SVD bases. The absolute Frobenius orthogonality error and relative reconstruction error must each stay within 1e-13. |

## Sparse factor reconstruction

The [sparse Cholesky test](../../../crates/linearspan-sparse/src/cholesky.rs)
`scaled_gram_reconstructs_with_symbolic_fill_after_cancellation` combines the
Gram-plus-identity property from nalgebra-sparse
`nalgebra-sparse/tests/unit_tests/cholesky.rs:12–37` and the lower-storage
AMD case from faer `faer/src/sparse/linalg/amd.rs:1026`. The six-column
design has a signed bipartite graph. Power-of-two scalings and a permutation
that differs from its inverse exercise both coordinate transformations.
An independent graph elimination checks every factor column, including
a fill entry whose numerical updates cancel exactly. The numeric check
reconstructs `P D A D Pᵀ = L Lᵀ`.

## Timed counterparts

[The ecosystem schedule](../../../tools/bench/ecosystem_plan.py) rebuilds the following
properties independently. Inputs and expected results are checked outside
timing. A measured batch invokes a numeric operation only.

| Source property | Workload | Extra check |
| --- | --- | --- |
| faer norms | Lengths 17 and 4,099 with four signed 3–4–5 pairs | Norm equals ten times a power of two within tolerance |
| faer rank one | 27 × 6 and 6 × 27 thin SVD | Both bases are orthonormal, rank is one and the leading value is √162 |
| ndarray strides | The same 4,099 × 17 Gram design packed, with skipped rows, and with skipped columns | Identical logical entries, retained padding in the input packet and a symmetric output |
| nalgebra SPD system | Five responses and a separate inverse using a retained 35 × 35 Cholesky factor | Constant and centered modes, Sherman–Morrison inverse and identity residual |
| NumPy rank loss | Thin SVD of 32 × 9 Walsh designs with zero, one and two dependent columns | Ranks 9, 8 and 7 |
| NumPy rank cutoff | Symmetric spectrum with eight copies of a four-value block | Strict threshold at 2⁻²⁸ and both adjacent floats |

A test may take microseconds to run while spending most of that time
building inputs or checking results. Test runner durations are never
used as throughput measurements.

## Post-0.1.4 coverage and verification upgrade

Commits `962a8e4` and `5934e73` upgraded the upstream inventory scanner,
added six standalone adversarial/boundary verification suites, wired all
12 `v0.1.4` differential oracle families, and tightened local CI gates.

### Extended upstream scanner (`tools/bench/upstream_linalg.py`)

The [inventory tool](../../../tools/bench/upstream_linalg.py) now supports
`--scope linalg|extended` (default `extended`) and optional
`--extra-repos` (`sprs`, `kryst`, `scikit-sparse`, `pyamg`):

- `--scope linalg` reproduces the narrow six-source `"linalg"` directory
  baseline above (`ndarray-linalg` retains its explicit
  `ndarray-linalg/{src,tests}` and `lax/src` allowlist).
- `--scope extended` closes the `"linalg" in rel.parts` blind spot via
  per-repo directory and file allowlists (`EXTENDED_DIRS`,
  `EXTENDED_FILES`): `faer-rs` (`operator`, `sparse`, `mat`, `col`,
  `row`, `diag`, `perm`, `stats`), `nalgebra` (`nalgebra-sparse`,
  `nalgebra-lapack`, `src/sparse`, `tests/{sparse,core}`), `ndarray`
  (`crates/{blas-tests,blas-mock-tests,numeric-tests}`), `scipy`
  (`scipy/sparse/{tests,csgraph/tests}`), and `numpy`
  (`test_einsum.py`, `test_twodim_base.py`, `test_shape_base.py`).
- Python tests decorated with `@pytest.mark.parametrize` are tagged with
  `macro = "parametrize"` in the generated CSV index so parametrized
  templates are distinguishable from plain functions.
- Scanner behavior and CLI flags are unit-tested in
  [`tools/tests/test_upstream_linalg.py`](../../../tools/tests/test_upstream_linalg.py)
  (part of the `unittest` suite under `tools/tests/`).

```sh
# Extended 6-repo scan plus optional sparse/iterative repositories
python3 -B tools/bench/upstream_linalg.py --scope extended --extra-repos sprs kryst scikit-sparse pyamg \
    --root target/oss --out target/upstream-linalg
```

### Expanded verification suites and CI gates (`962a8e4`, `5934e73`)

| Suite / gate | Scope and verified properties |
| --- | --- |
| [`lapack_matgen.rs`](../../../crates/linearspan/tests/lapack_matgen.rs) | Pure-Rust LAPACK `MATGEN` (`latms`, `latmr`, `latme`, `dlatb4`) and normalized residual / orthogonality ratio checks (`dget01`–`03`, `dpot01`, `dpbt01`, `dget07`, `dqrt01`/`11`/`16`, `dsyt21`, `dget51`–`52`, `dbdt01`, `dhst01`) sweeping dense and banded solvers across SIMD/D&C boundary sizes `[1, 2, 7, 8, 9, 16, 17, 32, 33, 64, 65, 127, 128, 129]` and rectangular shapes. |
| [`boundary_matrix.rs`](../../../crates/linearspan/tests/boundary_matrix.rs) | Empty/degenerate dimensions (`0×0`, `0×n`, `m×0`, `1×1`, `1×n`, `n×1`), rank-0 matrices, defective Jordan blocks in `RealSchur`, signed-zero hygiene, and non-finite input destination atomicity (including the `5934e73` `ger_into` / `symv_into` finite-validation regression tests). |
| [`serde_hygiene.rs`](../../../crates/linearspan-core/tests/serde_hygiene.rs) | Canonical `Mat<f64>` serde round-trips and fail-closed deserialization rejection of malformed wire payloads using an in-memory test serializer/deserializer with zero extra dev-dependencies. |
| [`salt_and_strides.rs`](../../../crates/linearspan-blas/tests/salt_and_strides.rs) | BLIS-style `NaN`/`±Inf` output salting across `(alpha, beta)` combinations and C/F layouts, unread-triangle poisoning on `trsv`/`trsm`/`trmm`, and padded `MatMut` sentinel preservation (`codeberg_305`). |
| [`workspace_poison.rs`](../../../crates/linearspan-dense/tests/workspace_poison.rs) | `[0x00, 0x3F, 0xFF]` byte-pattern `Workspace` poisoning (`codeberg_326`) and padded `MatMut` sentinel preservation across dense `*_into` and `*_in_place` entry points. |
| [`spmv_adversarial.rs`](../../../crates/linearspan-sparse/tests/spmv_adversarial.rs) | 9-family `f32`/`f64` CSR/CSC SpMV and SpMM salt stress, canonicalization and malformed-pointer rejection, `CsrStorage::slice_rows` with nonzero offsets, 52-node clique/bridge AMD (`gh_258`-class), graded and disconnected `SparseCholesky`, unread-triangle/padded `BandedCholesky`, and adversarial matrix-free/CSC PCG cases. |
| [`zero_alloc_blas.rs`](../../../crates/linearspan-blas/tests/zero_alloc_blas.rs) & [`zero_alloc_dense.rs`](../../../crates/linearspan-dense/tests/zero_alloc_dense.rs) | Expanded `CountingAllocator` zero-allocation checks (`SmallQr`, `WeightedMgsBasis`) and systematic `0`-ULP `1T == NT` parallel determinism assertions (`ColPivQr` pivoted fallback, `UnpivotedQr`, `GenSymEig`, `solve_discrete_lyapunov_into`, `Mat::try_from_fn_with_par`). |
| [`upstream_regressions.rs`](../../../crates/linearspan/tests/upstream_regressions.rs) | 12 new closed-form/analytic `v0.1.4` cases (`LowRankPlusDiag`, lower `trmm`, `compensated_dot`/`compensated_gemv`, `UnpivotedQr`, packed Cholesky/TRSV, Toeplitz/Durbin KMS inverse, `row_quad_form_inv_into`, refined Cholesky on Hilbert, `nearest_psd_with_rel_floor`, `WeightedMgsBasis`, `ColPivQr` OLS helpers, and matrix-free PCG). |
| [`scipy.rs`](../../../crates/linearspan-bench/src/scipy.rs) & [`scipy_oracles.py`](../../../tools/oracles/scipy_oracles.py) | Wired all 12 `v0.1.4` differential oracle families (10 SciPy + 2 exact `Fraction` rational checks for compensated BLAS and iterative refinement), expanding `linearspan-bench --scipy` from `37/37 + 19/19` to **60/60 NumPy/SciPy + 24/24 analytic/exact** (unit-tested in [`test_scipy_oracles.py`](../../../tools/tests/test_scipy_oracles.py)). |
| Hardened [`justfile`](../../../justfile) CI gates | `just ci` now runs `just test-no-simd` (runtime pure-safe scalar fallback tests) and `just test-serde` (`linearspan-core --features serde`); `just miri` now executes `linearspan-core --lib --test zero_alloc_arena` alongside `linearspan-blas --lib` under `-Zmiri-strict-provenance` (paired with `just miri-avx2` and `5934e73` Miri-safe packing helper gating). |
