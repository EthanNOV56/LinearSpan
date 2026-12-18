# Changelog

## Unreleased

### Numerical behavior

- `dot` uses a [fixed block reduction](docs/developer/architecture/numerics.md#when-a-long-dot-product-needs-an-exact-sum)
  from 512 entries onward. The last bits can change. Large cancellation
  triggers an exact retry, and a nonzero retry result too small to
  represent returns `NumericalInstability`. Ordered solver reductions
  retain their previous arithmetic.
- Scalar and SIMD `gemm_into` round at the same depth boundaries.
  This preserves terms previously lost to cancellation on scalar builds
  and keeps the existing workspace budget.
- `l2_norm` and `frobenius_norm` round directly from the original
  squares at [extreme scales](docs/developer/architecture/numerics.md#rounding-norms-at-extreme-scales).
  This preserves subnormal lengths and distinguishes a finite maximum
  from a norm that rounds to infinity. The Frobenius norm counts
  broadcast rows and columns without traversing each copy.
- Equilibrated LU and Cholesky preserve a separate exponent for each
  component when triangular solves risk losing range. This also protects
  inverse entries that become representable only after unscaling.
  Factorization rejects matrix scaling that would discard input bits.
- `SmallQr` preserves mixed-scale responses during equilibration and
  rounds each restored coefficient at its final scale. A computed
  nonzero coefficient that would round to zero now returns
  `NumericalInstability` even when other coefficients remain nonzero.
- Thin SVD recovers small singular values and their directions in
  [triangular blocks](docs/developer/architecture/numerics.md#recovering-small-singular-values-of-a-triangular-block).
  It distinguishes exact zeros from underflow at disputed rounding
  boundaries and checks short outer products for exact rank one.
- Bidiagonal SVD preserves rounding residuals when reconstructing vectors
  and corrects column length drift after clustered QR sweeps. The SciPy
  suite checks both bases on a dense cluster of 1,024 singular values.
- Dense, sparse and banded Cholesky inspect sensitive pivots and the
  rest of each corrected column using original matrix minors. The
  [numerical guide](docs/developer/architecture/numerics.md) describes the screening heuristic
  and the bounded fallback for large components.
- Real Schur retains coupled pairs across changes of scale. Request
  `real_eigenvalues` when only the roots are needed. A representable
  spectrum can require an unrepresentable orthogonal standard block.
- Gram and symmetric quadratic forms handle extreme products and signed
  cancellation before rounding. Diagonal Lyapunov and Sylvester equations
  retain small denominators. Woodbury updates protect small inverse rows
  and columns from subtraction loss.
- Weighted MGS accounts for positive and zero weights when scaling extreme
  inputs. A representable direction can survive even if the largest entry
  belongs to a zero-weight observation. Large multi-column bases keep
  scratch for extreme projections, which serialize on the same basis.
- Symmetric eigenvectors retain their eigenvalue pairing for negative
  off-diagonals. Spectral solvers check for a lost nonzero direction
  when unscaling would round a computed mode to zero.
- `GenSymEig` preserves [half-subnormal averages](docs/developer/architecture/numerics.md#averaging-before-a-generalized-eigensolve)
  through equilibration. When both symmetric parts are diagonal, each
  eigenvalue is a single division. A nonzero root that rounds to zero
  returns `NumericalInstability`. Both symmetric eigensolvers now check
  [sensitive two-by-two problems](docs/developer/architecture/numerics.md#certifying-two-symmetric-eigenvalues)
  against the original entries before discarding a tiny root.
- Sparse and banded SPD solves use per-coordinate binary scaling.
  PCG checks symmetry and the true residual in the original units.

- QR updates trailing column norms even when the reflector is the identity.
  A column separation check guards the unpivoted path on ill-conditioned
  triangular designs. See [numerical decisions](docs/developer/architecture/numerics.md).
- Lyapunov symmetry testing preserves small asymmetric right-hand sides.
  Jacobi-PCG verifies the returned solution when unscaling rounds it.
- Equilibrated, full-column-rank QR can apply one residual correction to
  nearly consistent systems when it decreases the residual norm.
  If column scaling reaches the smallest normal number or below, both
  equilibrated QR solvers use the original columns for least squares.
  An owned factor can retain one additional copy of the design.
- Thin SVD reserves scratch for both sets of reflectors during a zero
  matrix warm-up. A later dense input of the same shape can reuse it.
- Equilibrated QR checks that shrinking a right-hand side preserves
  subnormal bits. This prevents silent errors when one column of right-hand
  sides spans the smallest subnormal through the largest binary exponent.
- Bidiagonal SVD handles a clustered spectrum that previously exhausted
  the iteration budget. The convergence tolerance is unchanged.
- AVX2 arithmetic is checked against scalar references with the same
  operation order. Different algorithms can use different reduction trees. Disable default features for scalar builds.

### API

- `ThinSvd::solve_ls_refined_into` can improve a full-column-rank fit
  using the original design. Each accepted step reduces the squared
  residual. Rank-deficient and wide designs keep the minimum-norm fit.
- `ColMut::from` borrows a mutable slice. `CsrView::try_from` checks a
  borrowed `CsrStorage` for non-finite values before arithmetic.
- `Par::with_batch` enters Rayon once for repeated BLAS products
  and dense factorizations. Pass the scoped `Execution` token where
  the signature takes `impl Into<Execution>`. Existing `Par::Seq`,
  `Par::Threads(n)` and `Par::Auto` arguments still work. Use
  `Par::default()` if a bare `Default::default()` becomes ambiguous.
- `syrk_lower_workspace_bytes` and `syrk_lower_into_with_frame` let
  Cholesky retain its pivot scratch across lower-triangle updates.

- `ColPivQrBuffer`, `ThinSvdBuffer` and `SymEigBuffer` retain decomposition
  storage across changes in rank. Each returned factor borrows only its
  output buffer. `block_householder_workspace_bytes` sizes BLAS scratch.
- `strict_lnz_for_order` counts strict symbolic fill for a caller-supplied
  permutation. `Par::partition_budget` reports the partition limit used by
  `execute_chunks` in the current context.

- `CsrStorage` validates offsets, lengths and column order while preserving
  dataset markers. `CsrView` and `CsrMat` require finite values for arithmetic.
  `spmm_csr_view_into` accepts independent input and output strides.
- `MatRef::as_storage_slice` exposes the physical span of a view, including
  interior gaps. `AlignedVec::pop` transfers ownership of the final element.
- **Pre-release API change.** Pass a shared `Workspace` to `solve_spd_cg_into`
  in place of `PcgScratch`. For preallocation use
  `Workspace::with_capacity_bytes(pcg_workspace_bytes(n)?)?`.
  The same arena can serve `banded_spd_trace_ainv_b_with_workspace`.
  Sparse output buffers report capacity overflow as a typed error.

### Performance and verification

- Misaligned GEMM overwrites eligible for streaming use the same
  workspace on both core types of a hybrid CPU. A worker moving to a
  different core could previously need extra packing space.
- Short vector norms use the final exponent of a sum of squares to
  certify exact additions. Other ordinary inputs retain serial
  compensation, with fewer passes over the vector.
- Parallel AVX2 symmetric overwrites that fit in one depth block can
  share a packed input panel. Workers take disjoint column strips, then
  copy the computed triangle without changing the reduction order.
- `SmallQr` packs the design and responses together and applies each
  reflector once across the trailing columns. Short columns share
  compensated passes for scaling. Short QR trials can certify column
  separation with a single scan. The rank cutoff is unchanged.
- Narrow row-major Gram products can use a direct AVX2 kernel without
  packing. It preserves the order of the fused multiply-adds and panel sums.
- The [user guide](docs/user-guide/README.md) explains solver choice,
  rank-deficient fits, sparse triangles and storage reuse. The
  [developer guide](docs/developer/README.md) covers verification and release.
- `just bench-ecosystem` compares with faer, ndarray, nalgebra and NumPy.
  Use `--scipy` for a separate solver comparison. Optional
  `just bench-ndarray-linalg` and `just bench-eigen` runs add OpenBLAS,
  Eigen and CHOLMOD comparisons to the unpublished benchmark runner. See the
  [benchmark report](docs/developer/verification/benchmarks.md) for validation failures and timings.
- Tall QR panels share a transposed matrix-vector product across four
  columns. Unpivoted trials replay the input only when needed.
- The Python oracle stream includes analytic roots, small inverse entries,
  diagonal Sylvester equations and extreme-scale matrix products. The
  benchmark comparator checks repeated runs against a workload manifest.
- AVX2 Gram kernels for contiguous observations use four-lane dot products
  and fixed reduction partitions. Changing the worker count preserves bits.
- `just bench --scipy` separates input rounding and solver error on Filip.
  `just bench --oracles` checks strict symbolic counts against explicit
  elimination on permutations from AMD 0.2.2.

- Compact WY updates process multiple right-hand sides together and use two
  temporary panel buffers. The Lyapunov solver reuses GEMM scratch.
- Sparse Cholesky shares row indices across groups of up to four columns.
  Rounding can change in the last few bits. Sensitive pivots trigger a
  second pass with fused updates.
- Direct AVX2/FMA matrix products keep an 8-by-4 output tile in registers.
  Selected single-panel products validate both factors through disjoint
  output tiles before writing to the destination. A misaligned column can
  use one tile for its first and last rows, leaving the interior aligned
  without copying the whole panel. Column-major Cholesky factors a tall
  panel in one pass.
- Blocked LU stages the solved panel and updates the entire trailing matrix
  with one GEMM. Successive pivots can share a pass over later columns.
  Column-major triangular solves update four columns together.
  `blas3::gemm_workspace_bytes` and `blas3::gemm_into_with_frame` let a
  caller reserve GEMM scratch beside a live panel.
- The benchmark CLI separates owned and reusable operations. Run
  `just bench --oracles` for NIST and faer and `just bench --scipy` for
  independent NumPy and SciPy checks.
- Export unrounded median and minimum times with `--bench-tsv` or
  `--bench-small-tsv`. Paired timings balance which implementation runs
  first. The comparison tool counts failed numerical checks in the
  required total and omits their speed ratios.
- See [measurements](docs/developer/verification/benchmarks.md) and
  [release criteria](docs/developer/release-readiness.md) for open work.
