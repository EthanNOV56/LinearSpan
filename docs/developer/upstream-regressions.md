# Upstream regression provenance

`crates/linearspan/tests/upstream_regressions.rs` exercises the public Rust API. The cases were derived from mathematical properties in the installed source distributions below. All inputs and reference calculations are independent. No upstream code, fixtures, runtime dependencies or random generators are required. Paths are relative to the unpacked crate or Python distribution. Line numbers identify the inspected versions.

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

These benchmark suggestions describe candidate workloads only. For a comparison, generate the same logical data, match factor outputs and threading, and separate setup and validation from timing. Unit test completion times are unsuitable for throughput claims.
