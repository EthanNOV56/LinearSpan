# LinearSpan roadmap

[Documentation](../README.md) · [Developer guide](README.md) · [0.1.0 criteria](release-readiness.md)

## Scope

[0.1.0](release-readiness.md) covers the existing linear algebra
operations. Focus next on reproducible performance gaps and the
mathematical contracts below. Application maintainers test their own
integrations.

## After 0.1.0

The 0.1.0 [ecosystem recheck](verification/benchmarks.md#external-comparisons)
at `3b5149c` left 8 of 271 pairs without a win in every run. Across
the first series, its scheduling diagnostic and the recheck, 19
pairs need follow-up. All three series used the same executables.
The main and small suites had no timing misses.

Each entry shows the largest LinearSpan time divided by the baseline
time across three paired runs. **Win** means the ratio was below one
every time. **Invalid** means the baseline failed numerical validation.
The first series and recheck used CPU 2 for one thread. The diagnostic
allowed the scheduler to choose within CPUs 0–3. All four-thread jobs
used CPUs 0–3. `F` is column-major and `C` is row-major.

| Workload | Threads | Baseline | First | Diagnostic | Recheck | Recheck wins |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| Dot n=4099 | 1 | faer | Win | 1.1099× | 1.0161× | 1 / 3 |
| Dot n=1000000 | 1 | numpy | 1.0251× | 1.0253× | 1.0495× | 0 / 3 |
| GEMM 8x8 F (reuse) | 1 | faer | Win | 1.4267× | Win | 3 / 3 |
| GEMM 32x32 F (reuse) | 1 | ndarray | Win | 1.0510× | Win | 3 / 3 |
| GEMM 256x256 F (reuse) | 1 | faer | 1.0042× | Win | 1.0123× | 1 / 3 |
| LU factor+solve 32x32 F (owned) | 1 | faer | Win | 1.1416× | Win | 3 / 3 |
| LU factor+solve 128x128 F (owned) | 1 | numpy | Win | 1.0482× | Win | 3 / 3 |
| SymEig 32x32 F (owned) | 1 | nalgebra | Win | 1.0226× | Win | 3 / 3 |
| ThinSvd 1024x1024 F (owned) | 1 | nalgebra | Invalid | Invalid | Invalid | — |
| L2 norm n=17 (tiny pairs) | 1 | ndarray | 1.0070× | 1.0968× | 1.0550× | 1 / 3 |
| L2 norm n=17 (tiny pairs) | 1 | nalgebra | 1.3040× | 4.6567× | 1.3203× | 0 / 3 |
| L2 norm n=4099 (large pairs) | 1 | nalgebra | Win | 1.4460× | Win | 3 / 3 |
| ThinSvd 32x9 F (owned) [Walsh loss 1] | 1 | nalgebra | Win | 1.0418× | Win | 3 / 3 |
| GEMM 256x256 F (reuse) | 4 | faer | 1.0979× | Win | Win | 3 / 3 |
| GEMM 512x512 F (reuse) | 4 | faer | Win | Win | 1.0009× | 2 / 3 |
| GEMM 1024x1024 F (reuse) | 4 | numpy | Win | 1.0140× | Win | 3 / 3 |
| LU factor+solve 256x256 F (owned) | 4 | numpy | 1.0212× | Win | Win | 3 / 3 |
| LU factor+solve 512x512 F (owned) | 4 | ndarray-linalg | 6.2409× | Win | Win | 3 / 3 |
| LU factor+solve 1024x1024 F (owned) | 4 | numpy | Win | Win | 1.0276× | 2 / 3 |

Investigate the [four-thread LU timing outlier](verification/benchmarks.md#first-run-and-recheck)
at order 512 against ndarray-linalg. Measure the
[17-element norm against nalgebra](verification/benchmarks.md#scheduling-diagnostic)
when a one-thread job can move among cores. Recheck close timings across
independent processes and machines. Preserve the existing validation and
allocation contracts.

For the nalgebra thin SVD at order 1,024, investigate reconstruction
and orthogonality on the saved seed before comparing speed. The
baseline failed validation in all three series.

### Tracked architectural issues

| Issue | Scope |
| --- | --- |
| [#24](https://github.com/EthanNOV56/LinearSpan/issues/24) | AVX-512 and `aarch64` NEON SIMD microkernel backends preserving scalar parity and `0`-ULP `1T == NT` determinism. |
| [#25](https://github.com/EthanNOV56/LinearSpan/issues/25) | 4T+ Cholesky and LU look-ahead tile DAG scheduling. |
| [#26](https://github.com/EthanNOV56/LinearSpan/issues/26) | Relaxed supernodal BLAS-3 sparse Cholesky factorization. |
| [#27](https://github.com/EthanNOV56/LinearSpan/issues/27) | 2-stage Successive Band Reduction (SBR) for values-only and DRAM-bound ($N \ge 4096$) `SymEig` and `ThinSvd`. |

## Linear algebra backlog

| Suggested order | Goals | Starting point |
| --- | ---: | --- |
| [Existing kernels](#extend-existing-kernels) | 12 | Reuse views, layout checks and BLAS kernels. |
| [Dense factors](#reuse-dense-factorizations) | 11 | Extend a factor before adding another decomposition. |
| [Structured systems](#structured-systems-and-spectra) | 8 | Reuse diagonal storage, reductions and Schur forms. |
| [Sparse storage and direct solves](#sparse-storage-and-direct-solves) | 11 | Separate fixed sparsity from changing numeric values. |
| [Matrix-free solvers](#matrix-free-solvers) | 6 | Share operator actions and convergence checks. |
| [Functions and decompositions](#matrix-functions-and-advanced-decompositions) | 6 | Build on the preceding factors and operators. |

## How to read the backlog

Start with operations that extend existing factors, views
and workspaces. Add a public API only with a concrete caller or an accepted
[specification](specifications/dense.md). Each item needs an
independent numerical check before timing.

The [six-source inventory](verification/upstream-regressions.md#inventory-of-linear-algebra-tests)
records 2,317 distinct source templates. Here the unit is a mathematical
contract. Merge names with the same inputs, outputs and failure modes, keep
materially different contracts separate, and carry over useful edge cases.
For example, ndarray `dot` can mean an inner product, a matrix-vector product
or a matrix product. NumPy `slogdet` already maps to `Lu::log_abs_det`.
SciPy `solve_banded` also accepts nonsymmetric bands, beyond the SPD case in
`BandedCholesky`.

The examples identify source tests or API names in the six checkouts.
Search `all.csv` by name and suite to locate indexed tests. Additional sparse
examples come from faer `faer/src/{operator,sparse}`, nalgebra
`nalgebra-sparse/tests/unit_tests` and SciPy `scipy/sparse/tests` outside
the counted directories. The 54 rows are selected goals. They include
both missing capabilities and extensions of existing ones. The scope includes vectors,
matrices, linear operators and systems. Array framework behavior, backend
bindings, application models and unrelated numerical domains stay outside it.

## Extend existing kernels

| Goal | Current boundary and next step | Acceptance example | Upstream evidence |
| --- | --- | --- | --- |
| Strided vectors | `MatRef` has unsigned strides. `ColRef` and BLAS vector inputs use contiguous slices. Support increments and reversed traversal where a caller needs them. | Compare dot, AXPY and GEMV with packed copies. Leave padding untouched and reject aliasing or overflow. | SciPy `BaseAxpy.test_x_and_y_stride`, `BaseGemv.test_x_stride_transpose`, ndarray `blas_col_major_2d_skip_rows_fail` |
| Three-vector cross product | Complement inner and outer products with the alternating product of two vectors of length three. | Verify antisymmetry, orthogonality and the scalar triple product against a determinant. | NumPy `test_cross`, nalgebra `cross` |
| Diagonals and permutations | Extend square `trace` to offset diagonal views, rectangular sums, diagonal scaling and permutation actions. | Check transpose flips the offset. Compare the action to explicit products and invert the permutation. | NumPy `test_diagonal`, `test_trace`, faer `test_diag_mul`, `test_perm_mul` |
| Matrix structure checks | Add bandwidth and symmetry queries without changing input values. Keep exact and tolerance-based tests distinct. | Check rectangular matrices with an entry in the final row, zero matrices and discrepancies confined to one triangle. | SciPy `test_bandwidth_rect_last_row`, `test_issymmetric_approximate_results` |
| Matrix linear combinations | Extend vector `axpy` to scaled sums of strided matrices. | Check a transposed operand, shape errors and disjoint subviews without a temporary matrix. | ndarray `scaled_add`, faer `test_matrix_add`, `test_matrix_sub` |
| Norms and conditioning | Add vector and induced 1 and ∞ norms, spectral and nuclear norms, row and column normalization and condition estimates using a factor. | Recover rows and columns from their norms and normalized values. Distinguish reciprocal 1-norm conditioning from SVD conditioning. Check zero and extreme scales. | faer `test_norm_l1`, NumPy `_TestNorm2D.test_matrix_2x2`, `TestCond.test_basic_nonsvd`, ndarray-linalg `n_columns`, `rcond_hilbert` |
| Structured BLAS | Extend the public BLAS surface to symmetric rank-two updates, SYR2K, SYMM, triangular multiplication and products on packed or banded storage. Reuse internal kernels. | Compare both triangle choices with general products. Poison unused entries and verify unit diagonals are implicit. | SciPy `TestBLAS3Syr2k.test_syr2k`, `TestTRMM.test_side`, `TestFBLAS2Simple.test_gbmv` |
| Matrix chains | Choose the parenthesization of three or more products. Include vector endpoints and reusable output. | Check the chosen cost against exhaustive small trees and results against independent multiplication. Bound scratch size. | NumPy `multi_dot`, `TestMultiDot.test_dynamic_programming_logic` |
| Integer powers | Reuse GEMM for exponentiation by squaring and a factor for negative powers. | Check zero, negative and large exponents, nonsquare input and singular inverses. | NumPy `TestMatrixPower.test_exceptions_not_invertible`, nalgebra `pow_static_square_4x4` |
| Batches of independent systems | Multiple right-hand sides share a factor. Add a path for batches where each matrix changes. | Compare each result with a scalar call and identify the failing matrix. Test zero batches and reused scratch. | SciPy `test_shapes_solve_like`, `TestBatch.test_qr` |
| Single precision | Extend `f32` storage, widening and `dot_f32` to native dense products and solves with explicit accumulation precision. | Bound backward error against a higher-precision reference across underflow, cancellation and tails. Benchmark conversions separately. | ndarray `general_mat_mul`, nalgebra `gemm`, SciPy `TestFBLAS3Simple.test_gemm` |
| Complex arithmetic | `Complex64` represents eigenvalues. Add complex vectors and matrices, conjugate products and adjoints before Hermitian and unitary decompositions. | Distinguish transpose from adjoint with imaginary inputs. Check conjugate symmetry, real diagonal and unitary reconstruction. | nalgebra `dotc`, SciPy `TestFBLAS1Simple.test_dotc`, `TestSyHe.test_herk` |

## Reuse dense factorizations

Start with retained factors and the [existing solver contracts](specifications/dense.md).
Use reconstruction and backward error in the original units. For nonunique
factors, compare the induced action or invariant subspace.

| Goal | Current boundary and next step | Acceptance example | Upstream evidence |
| --- | --- | --- | --- |
| LU variants | Extend square partial pivoting to rectangular LU, complete pivoting and transpose solves from a retained factor. | Verify `PAQ = LU` on tall and wide inputs. Undo both permutations in solves. | nalgebra `full_piv_lu_static_3_5`, SciPy `TestLUFactor.test_hrectangular` |
| Symmetric indefinite solves | Add pivoted LDLᵀ with 1×1 and 2×2 diagonal blocks alongside SPD Cholesky. | Factor an invertible matrix with zero diagonal, verify inertia, reconstruction and singular-block errors. | faer `cholesky/bunch_kaufman`, SciPy `test_permutations` |
| Pivoted Cholesky | Reveal rank on PSD inputs without adding jitter. | Reconstruct the permuted low-rank matrix. Distinguish a zero mode from a negative pivot. | SciPy `test_pstrf`, faer `cholesky/llt_pivoting` |
| Cholesky updates | Update or downdate factors, insert or remove rows and matching columns. `woodbury_update` operates on an inverse. | Compare with fresh factors. Exercise a downdate that loses definiteness. | nalgebra `cholesky_rank_one_update`, `cholesky_insert_column` |
| Orthogonal QR actions | `ColPivQr` exposes the triangular factor, pivots and solves. Apply Q and Qᵀ directly and support thin or complete bases. | Check `AP = QR` and apply both directions to multiple columns without materializing full Q. | SciPy `qr_multiply`, `TestQR.test_simple_left_pivoting` |
| QR edits | Extend row appends in `GivensQrState` to row and column edits and low-rank changes. Define how a dependent incoming column affects the basis and stored coefficients. | Compare against refactorization across rank changes and tall-to-wide transitions. | SciPy `BaseQRupdate.test_tall_rank_p`, `BaseQRdelete.test_sqr_1_row`, ndarray-linalg `qr_over_real` |
| Spectral output choices | Add values-only and selected spectrum paths to `ThinSvd` and `SymEig`. Allow one or both SVD bases, thin or full. | Check subset endpoints through repeated values. Measure scratch and work avoided when vectors are omitted. | NumPy `TestSVD.test_svdvals`, SciPy `test_gesvdx_subset_by_index`, `TestEigh.test_value_subsets`, ndarray-linalg `svd`, `svddc` |
| Signed symmetric inverse and rank | Offer absolute plus relative cutoffs. Preserve negative modes for an indefinite symmetric pseudoinverse. Keep the positive-only PSD operation. | Check modes on either side of the cutoff, all four Penrose identities and mirrored output. | SciPy `TestPinvSymmetric.test_nonpositive`, `TestPinv.test_atol_rtol` |
| Subspaces | Extend `orthonormal_basis` to rank-aware range and null space bases and principal angles. | Verify `AN ≈ 0`, nullity `n − rank(A)`, projector invariance and nearly coincident subspaces. | SciPy `TestNullSpace.test_null_space`, `test_subspace_angles` |
| Constrained least squares | Add RQ and trapezoidal RZ transformations for equality-constrained solves. | Check `Bx = d`, stationarity in the null space of B, joint rank and inconsistent constraints. | SciPy `TestRQ.test_random_trap_economic`, `test_tzrzf`, `test_gglse` |
| Polar factors and orthogonal alignment | Build both polar orientations and the orthogonal Procrustes solution from SVD. | Reconstruct rectangular inputs. Check orthogonality and the optimum trace even when the optimizer is nonunique. | SciPy `polar`, `test_orthogonal_procrustes_exact_example` |

## Structured systems and spectra

| Goal | Current boundary and next step | Acceptance example | Upstream evidence |
| --- | --- | --- | --- |
| Banded solves | Extend lower SPD bands to upper input and block solves. Add pivoted general band and tridiagonal factors. | Compare compact and dense solves including a zero leading diagonal. Verify transpose solves, conditioning, determinant signs and refinement. | SciPy `TestSolveBanded.test_tridiag_real`, `test_gttrf_gttrs`, `test_pbcon`, ndarray-linalg `det_tridiagonal_f64` |
| Toeplitz and circulant actions | Multiply and solve from defining rows and columns. | Check nonsymmetric and rectangular products against explicit indexing. Distinguish a failed recurrence from a singular matrix. | SciPy `TestMatmulToeplitz.test_real`, `TestSolveCirculant.test_singular` |
| Reductions and balancing | Make the needed internal Hessenberg, tridiagonal and bidiagonal transformations reusable. Keep similarity scaling separate from orthogonal reduction. | Undo balancing, check structural zeros and reconstruct the original operand. | faer `test_hessenberg_real`, SciPy `TestMatrix_Balance.test_perm_and_scaling` |
| Structured symmetric spectra | Accept compact bands and tridiagonals. Extend `GenSymEig` beyond `Av = λBv` with SPD B. | Check `ABv = λv` and `BAv = λv` in the B and inverse-B inner products respectively. Compare compact and dense spectra. | SciPy `TestEigTridiagonal.test_eigh_tridiagonal`, `TestEigh.test_various_drivers_generalized` |
| General eigenvectors | `RealSchur` provides Schur vectors and roots. Add left and right eigenvectors and ordered real Schur blocks. | Verify both residuals, keep conjugate pairs together and handle defective inputs without assuming a full eigenbasis. | faer `test_eigen_real`, SciPy `TestSchur.test_sort` |
| General matrix pencils | Add ordered generalized Schur (QZ) and deflating subspaces for pairs outside the SPD case. | Check `QᵀAZ = S`, `QᵀBZ = T` and `βAv = αBv`. Distinguish infinite from indeterminate eigenvalues. | faer `test_geigen_real`, SciPy `TestOrdQZ.test_lhp` |
| Continuous matrix equations | Add Sylvester `AX + XB = C` and Lyapunov `AX + XAᵀ = Q` alongside the discrete equations. | Check scaled solves in original units, rectangular X, symmetry and resonance errors. | SciPy `TestSolveSylvester.test_trsyl_scale`, `TestSolveLyapunov.test_continuous_trsyl_scale` |
| Discrete matrix equations | Replace the bounded Kronecker fallback for larger uniquely solvable noncontractive Sylvester systems. Preserve the stable Lyapunov entry point. | Check `X − AXB = C` beyond the direct size limit, with reciprocal eigenvalue pairs as negative controls. | SciPy `TestSolveLyapunov.test_discrete_mixed_dtypes`, LinearSpan [discrete equations](../../crates/linearspan-dense/src/matrix_eq.rs) |

## Sparse storage and direct solves

First reuse the [existing CSC and CSR contracts](specifications/sparse.md).
For fixed sparsity patterns, measure symbolic work, numeric refactorization
and repeated solves separately.

| Goal | Current boundary and next step | Acceptance example | Upstream evidence |
| --- | --- | --- | --- |
| Conversions and transpose | Extend CSC triplet assembly and dense export to CSR, CSC and coordinate round trips, transpose and explicit pruning. | Preserve duplicate accumulation order, explicit zeros and the base offset of sliced CSR. Check double transpose. | nalgebra-sparse `convert_csr_csc_roundtrip`, SciPy `test_sum_duplicates` |
| Structural operations | Extract triangles and diagonals, compute bandwidth and apply symmetric permutations to one stored triangle. | Recombine the triangles and diagonal. Invert a permutation and test the convention for stored zeros. | SciPy `test_is_sptriangular_and_spbandwidth`, faer `test_permute_self_adjoint` |
| Structured assembly | Build sparse diagonals, blocks and Kronecker products or sums without dense intermediates. | Check empty blocks, overflow and rectangular grid spectra from sums of path eigenvalues. | SciPy `test_block_creation`, `test_kronsum` |
| Sparse arithmetic | Add scaled sums, entrywise products and sparse-by-sparse multiplication with reusable patterns. | Verify union and intersection patterns and `(AB)x = A(Bx)` through cancellation and empty rows. | nalgebra-sparse `spadd_csr_prealloc_test`, faer `test_sp_matmul` |
| Mixed matrix products | Extend CSR times dense to CSC, dense left operands, transpose variants and scaled accumulation. | Check every column against matrix-vector products and preserve padding. | nalgebra-sparse `spmm_csc_dense_agrees_with_dense_result` |
| Sparse norm estimates | Extend the dense norm work to implicit zeros and matrix-free estimation. | Check exact row and column sums and lower bounds against small explicit norms. Include witness vectors. | SciPy `onenormest`, `test_spectral_norm_sparse` |
| Reusable sparse Cholesky | Reuse symbolic analysis when values change, support upper input and solve multiple columns together. | Compare with fresh factors. Reject a changed pattern and validate all permutations. | faer `test_solver_llt`, nalgebra-sparse `CscCholesky::refactor` |
| Sparse triangular solves | Solve with a supplied triangle independently of Cholesky. | Check direct, transposed and unit diagonal cases. Reject missing nonunit pivots. | SciPy `spsolve_triangular`, nalgebra-sparse `csc_solve_lower_triangular_transpose` |
| General sparse LU | Add unsymmetric ordering, reusable pivoted LU and incomplete LU preconditioning. | Verify `PAQ = LU` for complete factors and both solve directions. Measure fill and true residuals for incomplete factors. | SciPy `test_splu_perm`, `test_spilu_smoketest`, faer `test_solver_lu_simplicial` |
| Sparse indefinite factors | Apply LDLᵀ to sparse indefinite systems with stable block pivots. | Check permutation, fill, 2×2 pivots and singular-block failure. | faer `test_solver_ldlt`, `test_solver_bk` |
| Sparse QR | Support direct least squares without forming dense normal equations. | Verify symbolic fill, permuted reconstruction and `Aᵀ(AX − B) ≈ 0` with empty or dependent columns. | faer `test_symbolic_qr`, `test_solver_qr_edge_case` |

## Matrix-free solvers

Begin with forward, transpose and block actions. Add algorithms where the
matrix structure warrants them. Recompute residuals using the original
operator and distinguish breakdown from convergence and iteration limits.

| Goal | Current boundary and next step | Acceptance example | Upstream evidence |
| --- | --- | --- | --- |
| Implicit operators | Compose products and sums and expose the adjoint where available. | Check the inner-product identity and fail explicitly if an algorithm needs an unavailable action. | SciPy `LinearOperator`, `test_adjoint_conjugate` |
| Preconditioned iteration | Generalize CSC Jacobi-PCG to operators and supplied preconditioners. Add MINRES for shifted symmetric indefinite systems. | Compare explicit and implicit shifts. Check warm starts, zero RHS, true residuals and invalid preconditioners. | SciPy `test_asymmetric_preconditioner_fail`, faer `test_cg_breakdown` |
| Nonsymmetric systems | Support stabilized short recurrences and restarted GMRES before recycling subspaces across solves. | Check breakdown, Arnoldi orthogonality, restart budgets and left versus right preconditioning. | faer `test_bicgstab`, SciPy `test_arnoldi`, `test_outer_v` |
| Iterative least squares | Use paired actions in LSQR and LSMR on rectangular systems. | Check residuals and normal residuals including damping. Test minimum norm for compatible wide systems from zero. | SciPy `testNormar`, `test_calc_var`, faer `lsmr` |
| Partial eigenpairs | Compute selected standard and generalized eigenpairs, including shift-invert and constrained block methods. | Check both conjugate roots and invariant subspaces through clusters. Exclude two known modes and recover the next one. | SciPy `eigs`, `eigsh`, `test_MikotaPair`, faer `test_arnoldi_real`, ndarray-linalg `test_eigsolver_constrained` |
| Partial singular triplets | Find singular values at either end of the spectrum with both vector sets. | Verify `Av ≈ σu` and `Aᵀu ≈ σv`, orthogonality and repeated subspaces for tall and wide operators. | SciPy `svds`, `test_small_sigma_sparse`, `test_thin_hilbert`, ndarray-linalg `test_truncated_svd` |

## Matrix functions and advanced decompositions

These goals depend on reliable scaled solves, basis transforms or ordered
Schur blocks. Reuse those building blocks across explicit and implicit inputs.

| Goal | Current boundary and next step | Acceptance example | Upstream evidence |
| --- | --- | --- | --- |
| Exponential and sensitivity | Compute the dense matrix exponential, its Fréchet derivative and conditioning. | Check nilpotent series, close triangular diagonals and derivatives against a block exponential. | nalgebra `exp_dynamic`, SciPy `TestExpmFrechet.test_expm_frechet` |
| Function actions | Compute `exp(A)B` or `f(A)B` without forming the dense function of a large sparse operator. | Compare a finite shift series and repeated time steps. Check early Krylov termination on invariant subspaces. | SciPy `test_sparse_expm_multiply_interval`, `test_funm_multiply_krylov_breakdown` |
| Schur-based functions | Extend PSD roots to general square roots, logarithms, fractional powers and the matrix sign. | Check `X² = A`, `exp(log A) = A` and `sign(A)² = I` on valid domains. Test Jordan blocks and branch cuts. | SciPy `TestSignM.test_defective2`, `TestSqrtM.test_sylvester_scale` |
| Riccati equations | Use ordered Schur or QZ for continuous and discrete algebraic Riccati equations. | Check the original residual, symmetry and stability of the selected solution. Reject inseparable pencils. | SciPy `test_solve_generalized_continuous_are`, `test_solve_generalized_discrete_are` |
| Cosine–sine decomposition | Decompose a partitioned orthogonal or unitary matrix. | Reconstruct all four blocks for unequal partitions and verify `C² + S² = I`. | SciPy `test_cossin` |
| Interpolative and approximate low rank | Extend column selection to interpolation and low-rank SVD, with optional reproducible subspace sketches. | Recover the skeleton columns exactly. Measure error against prescribed spectra at fixed rank and target tolerance. | SciPy `test_real_id_fixed_precision`, `test_sketch_preserves_vector_norm` |

## Regression work on supported operations

These checks require no new public operations. See the
[spectral regressions](../../crates/linearspan/tests/spectral_regressions.rs)
and the [sparse reconstruction test](verification/upstream-regressions.md#sparse-factor-reconstruction).

- Compare fitted values and normal residuals from pivoted QR and SVD on
  the same deficient design with several right-hand sides. Check dropped
  coordinates for QR and null-space orthogonality for SVD.
- Compare `ThinSvd::pinv` with the signed spectral sum on a rotated singular
  matrix. Check `SymEig::psd_pinv_with_rank` against its positive part.
- Track whole spectral projectors around repeated values, exact zero modes
  and weak coupling across the divide-and-conquer threshold.
- Exercise AMD and sparse Cholesky on permuted and scaled sparse Gram
  matrices plus identity. Check fill for the actual permutation and
  reconstruct the scaled matrix from the factor.

Record derived fixtures and the properties they verify in
[upstream regressions](verification/upstream-regressions.md). Promote a case to
the [benchmark suite](verification/benchmarks.md) only when both sides perform comparable
work and a reliable check can run outside the timer.
