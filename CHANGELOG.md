# Changelog

## 0.1.5 — 2026-12-26

### Core (`linearspan-core`)

- Added a shared bounded (`<= 16 MiB`) thread-local `Workspace` pool in
  `linearspan_core::arena::tls` (`with_tls_workspace`) with re-entrancy
  fallback and panic-safe RAII return, consolidating owned-solver scratch
  pools across `linearspan-dense` and `linearspan-sparse` and cutting
  worst-case per-thread TLS scratch retention from `128 MiB` to `40 MiB`
  (verified under Miri `-Zmiri-strict-provenance`).
- Extended `WorkspaceScalar` coverage across `u8`, `u16`, `u64`, and `i32`
  alongside `f64`, `f32`, `i64`, `usize`, and `u32` while preserving strict
  provenance and 64-byte scratch alignment (#33).

### BLAS (`linearspan-blas`)

- Generalized BLIS `(MR, NR)` panel packing and added a complete `aarch64`
  NEON L1/L2/L3 backend (verified under cross-arch Miri) alongside AVX2
  BLAS-1 and `4×4` tile-transpose SIMD kernels under MSRV `1.88` (#24).
  (`x86_64` AVX-512 microkernels remain deferred pending a future workspace
  MSRV `1.89+` bump.)
- Added recursive Level-3 `trsm` / `trmm` with register-tiled FMA microkernels
  (`1.85×–8.74×` speedups across `N=128..512`, #30).
- Added AVX2 GEMM small/remainder microkernels (`N=12, 31, 33, 63, 65` and
  mixed C/F layout triples), FMA error-free transformations (`compensated_dot`
  `2.95×` faster), and streaming `mat_add_into` / `mat_axpy_in_place`
  (`1.50×–2.82×` faster).
- Added native 5-loop BLIS triangular-output `gemmt` macro-kernels with
  register-resident AVX2/NEON diagonal lane writeback, zero-spill outlined
  strip drivers, and a portable 4-KiB/way VIPT L1d set-aliasing guard
  (`gemmt_lower[_frame]`, `gemmt_upper[_frame]`; `1.61×–1.88×` faster than
  full GEMM, `0.91×–0.99×` vs `faer_tri`, `0`-ULP transpose-triangle duality,
  strict opposite-triangle `NaN` isolation), plus 15-YMM spill-free small
  `GEMM` (`N=12` `1.53×` faster -> `1.22×` vs `faer`), direct strided
  `trsm`/`trmm` leaf microkernels (`trmm_lower_left` `1.09×–1.12×` faster),
  AVX2 symmetric-lower compensated EFT residual kernels
  (`compensated_symv_lower`), finite input validation in `ger_into` /
  `symv_into`, and an `aarch64` NEON `1×1×K` single-chain FMA rounding fix.
- Added an `aarch64` CI verification job and a 10-test `simd_parity` matrix
  covering tail lengths `0..=65`, unaligned/strided views, extreme scales,
  and special IEEE-754 values (#28).

### Dense solvers (`linearspan-dense`)

- Added reusable factored $r \times r$ Cholesky Woodbury solver
  `LowRankWoodbury` (`factor_low_rank_plus_diag[_with_par]`,
  `factor_general[_with_par]`, zero-alloc BLAS-3 `solve_in_place` /
  `solve_mat_into` with L1d-blocked `8×{6,4,2,1}` `with_fma` microkernels,
  Level-3 `trsm_llt`, single-pass fused output scaling, and a 4T fused L2
  sample-block capacitance pipeline `CAP_GRAM_SAMPLE_KC = 256`, exact Matrix
  Determinant Lemma `log_det`, dual-regime capacitance + split compact-WY QR
  stabilization up to $\kappa(D) \le 10^8$; `300×–678×` faster than dense
  Cholesky and **`22/22` wins** vs direct `faer` across 1T and 4T, including
  `1.34×–4.69×` 4T speedups reaching `1.51×–2.16×` vs `faer`, #35).
- Added reusable weighted orthogonal complement projector `IndicatorSubspace`
  and `WeightedOrthogonalProjector` (`build`, zero-alloc `project_in_place` /
  `project_mat_into` with 4-column L1d-resident `CompactPartition` 106-bit
  block projection, zero-packing `128`-row `with_fma` panels, Kahan–Parlett
  adaptive re-orthogonalization + block polish, and extreme-scale fallback;
  `13.5×–29.8×` faster than expanded dense QR and `1.26×–1.81×` faster than
  partitioned `faer` QR across all 8 benchmark rows, #36).
- Added blocked lower-triangle LAPACK `dsygst` congruence and zero-equilibration
  two-matrix fast path for `GenSymEig` (eliminating glibc `brk` trim faults
  via strict-upper $U_B$ staging; `1.17×–1.19×` faster than SciPy `eigh-gen`,
  `1.29×–1.85×` vs Eigen, and `1.61×–1.68×` vs `faer`).
- Scaled `SymEig` across 1T and 4T via bounded (`<= 48 MiB`) thread-local
  scratch reuse on owned calls, contiguous AVX2 8-slab `dlatrd` merges,
  parallel `build_vu_blk` for `DirectLeft`, halved Cuppen `q_storage` + 4-lane
  `vdivpd` secular slabs, lock-free 64-row Stage-1 SBR strips + native
  `gemmt_lower`, and $O(n^2)$ 2-row boundary Cuppen D&C (`SymEig 512 4T`
  `1.56×` faster than SciPy `scipy-evd` / `1.64×` vs NumPy / `2.36×` vs `faer`;
  `SymEig 128/256/1024 4T` `1.10×–1.62×` vs NumPy; `SymEig vals-only`
  `1.25×–2.71×` faster than `faer` values-only across `512..2048` 1T & 4T).
- Optimized `ColPivQr` orthogonal actions (`apply_q_left`, `apply_q_transpose_left`,
  `q_cols`) with single-block compact-WY caching and L1-blocked direct narrow-RHS
  updates (`1.85×` speedup on `2048×32×8`, flipping `0.60× -> 1.06×` vs `faer`).
- Accelerated `RealSchur` across `64..512` via `with_fma` `dlaexc_swap` +
  106-bit ordinary `solve_2x2`, $W^* = 6 B_{\max} = 96$ single-pack `dlaqr5`
  GEMMs, row-major compact-WY `dgehrd`/`dorghr` with $\operatorname{diag}(I_k, Q_{22})$
  skipping, and lazy regime-exact workspace sizing (`RealSchur 256` `1.39×`
  faster -> `1.16×` vs SciPy `dgees` / `1.86×` vs `faer` / `4.99×` vs Eigen;
  `RealSchur 64` `1.41×` faster -> `1.35×` vs Eigen / `1.70×` vs SciPy / `5.08×`
  vs `faer`).
- Added 2-stage Successive Band Reduction (SBR) core and public values-only
  fast paths (`SymEig::eigenvalues[_with_par,_into]`,
  `ThinSvd::singular_values[_with_par,_into]`; `1.39×–3.11×` faster than
  `faer` values-only and `2.49×–4.80×` faster than full `ThinSvd` at 1T, #27).
- Added deterministic look-ahead and cooperative panel DAG scheduling for
  dense `Cholesky` and `LU`, plus bounded (`<= 10 MiB`) `PooledLuMat`
  workspace reuse, shared `with_tls_workspace`, and wide-panel blocking
  (`outer_lu_nb = 96` for `n >= 768`; `LU 256 4T` `1.66×` faster -> `3.78×`
  vs `faer` and `1.14×` faster vs NumPy; `LU 512 4T` `4.91×` vs `faer` and
  `4.94×` vs Eigen; `LU 1024 4T` `3.54×` vs `faer` and `1.30×` vs NumPy;
  `LU 1024 1T` flipped to a 3-run win vs NumPy, #25).
- Wired `Cholesky::solve_refined_into` onto the AVX2 symmetric-lower EFT
  residual kernel (`10.03×–12.61×` speedup at `N=128, 512`).
- Added deterministic fixed-tree TSQR (`UnpivotedQr` `4T` `6.65×` vs `faer`
  at `50,000×20`, `0`-ULP `1T == 2T == 4T`), blocked `*tpqrt` triangular QR
  merge/panel updates (`merge_triangular_qr`, `update_triangular_qr_panel`),
  and zero-allocation compact-WY `ColPivQr` orthogonal actions (#31).
- Added blocked Hessenberg reduction, multishift Francis QR with aggressive
  early deflation (`RealSchur` `10.36×–14.15×` speedup at `N=64, 256`), and
  values-only real eigenvalue extraction (#32).
- Improved deterministic 4T `SymEig` / row-major scaling and BLAS-3 D&C
  `nearest_psd` (`2.38×` faster at `N=256`, #34), and vectorized
  Levinson–Durbin symmetric Toeplitz solves with certified cancellation
  fallback (`18×–52×` faster vs `scipy-toeplitz*`).

### Sparse solvers (`linearspan-sparse`)

- Accelerated 2D and small/medium 3D sparse Cholesky with compact `u32` AMD
  ordering, unified bottom-up symbolic analysis (`analyze_into_buffers`), and
  a 4-column `[f64; 4]` simplicial panel Cholesky kernel (`simplicial.rs`)
  with bounded TLS scratch consolidation (`Grid 50×50` direct SPD `1.65×–1.66×`
  faster, flipping to **`1.41×` vs Eigen `35/35`**, **`1.50×` vs CHOLMOD
  `1/1`**, **`3.57×` vs SciPy SuperLU**, and **`1.44×` vs `faer`**; 3D
  Poisson `10^3` numeric-only `1.74×` faster -> `2.99×` vs `faer`, full solve
  `1.34×` faster -> `1.92×` vs `faer`).
- Added relaxed supernodal BLAS-3 sparse Cholesky factorization with zero-copy
  in-place `L_21` assembly, `SUPER_NB = 48` / `CONTRIB_STRIP_NB = 72` panel
  blocking, and compressed subface runs (`1.29×` faster than `faer` on
  3D Poisson `16^3` factor, and `37.46 ms` = `1.03×` vs `faer` on 3D
  Poisson `24^3`, #26).
- Added 3-phase `SparseCholesky` (`analyze` / `refactor_into` / `solve`),
  blocked multi-RHS `solve_mat` (`2.8×–3.1×` faster on `K=16`), and
  Takahashi selected inverse (`SelInv`, #29).
- Vectorized CSR `spmm_csr` (`W=16` register-striped, `2.27×–2.61×` faster),
  fused `spmv_csr` finiteness checks, and vectorized Krylov PCG updates.

### Verification, benchmarks & tooling

- Enforced 100% live oracle and benchmark coverage across all `347` public
  numerical APIs via `[api_coverage]` in `tools/check_policy.py` (`0` gaps).
- Added OSS-clean runtime provenance headers, snapshot archiving
  (`tools/provenance.py`), cross-commit `--diff` scoring
  (`tools/compare_benchmarks.py`), expanded SciPy/Analytic oracles
  (`91/91` + `25/25`), the `--bench-wave3-tsv` / `--bench-wave4-tsv` suites,
  and the multi-operator composition benchmark suite with `VmHWM` telemetry
  (`--bench-pipelines[-tsv]`: `1.47×–2.45×` vs `faer`, `3.60×` 4T scaling,
  `1.92 MiB` 4T burst `VmHWM` delta; archived in
  `docs/developer/verification/snapshots/2026-12-26_2e254fca682f_x86_64/`).

- Added `tools/README.md`, aligned `justfile` verification and benchmark
  recipes (`test-tools`, `provenance-check`, `bench-wave4`, `bench-pipelines`),
  and refreshed the root/crate READMEs and `docs/user-guide/` (including
  `docs/user-guide/composition.md`) with honest `v0.1.5` verification summaries.

See [Post-0.1.4 Wave 6 formal release refresh](docs/developer/verification/benchmarks.md#post-014-wave-6-2e254fc-formal-release-refresh--snapshot)
for verified measurements and archived snapshots.

## 0.1.4 — 2026-12-20

### BLAS (`linearspan-blas`)

- Optimized checked AVX2+FMA `gemv_into` and `gemv_t_into`: replaced zero-initialized
  stack staging with `MaybeUninit` (avoiding 8 KiB stack zeroing per call), moved AVX2
  input range validation before staging, combined 8-row and 4-row multi-row flagging,
  and added a single-pass checked column-major AVX2 fast path while preserving
  fail-closed non-destructive output semantics.
- Fused single-`KC` GEMM input range validation into AVX2 panel packing inside
  `overwrite_full_rows` (leaving `C` untouched on non-ordinary inputs while keeping
  multi-`KC` and multi-threaded hot loops unchanged).
- Derived BLIS cache-blocking `MC` (`[64, 128]`, multiple of 16) and `NC` (`[384, 1536]`,
  multiple of 6) at runtime from architectural CPUID per-thread L2 and shared L3 cache
  capacities, while keeping reduction depth `KC = 256` fixed for `0`-ULP cross-machine
  and `1T == NT` determinism.

### Dense solvers (`linearspan-dense`)

- Optimized 1-stage `ThinSvd` Golub–Kahan bidiagonalization (`dgebrd` / `dlabrd`) and
  spectral back-transforms: 4-way fixed column-partitioned `dlabrd_x_product` with
  overlapped projections preserving `0`-ULP `1T == NT` determinism, depth-64 fused
  trailing GEMM updates, in-place cache-tiled `V_B` transpose, slabbed QR-prereduced `Q`
  back-transform, and `WorkspaceFrame` panel buffer staging eliminating owned `128 KiB+`
  `mmap` churn.
- Tuned bidiagonalization dispatch thresholds (`UNBLOCKED_COLS = 128`, `PAR_GEMV_MIN = 256`)
  and kept `SymEig` `PARALLEL_SYMV_MIN = 384` with a strict `>` batch guard to avoid
  multi-thread barrier contention at order 256.

See [0.1.4 improvements](docs/developer/verification/benchmarks.md#014-improvements-on-2026-12-20)
for verified before/after timings and numerical checks.

## 0.1.3 — 2026-12-20

### Core (`linearspan-core`)

- Added fallible `AlignedVec::try_resize_with` and `AlignedVec::try_shrink_to_fit`
  preserving alignment, strict provenance, and unwind safety (#16).
- Made `MatRef::{try_as_col_major_slice, try_as_row_major_slice, try_strided_col_major,
  try_strided_row_major}` and `CsrStorage::base_offset` `const fn`; added `MatRef::rows_iter` /
  `cols_iter` (`RowIter`, `ColIter`), `CsrStorage::{is_empty, row_range, get,
  to_dense_row_major_f64_into}`, and `validate_finite_slice_f32` /
  `validate_finite_slice_f32_named` (#16).
- Added streaming `L2NormAccumulator` (LAPACK `dlassq`-style scaled double-double sum of
  squares with associative `merge`), total `inf_norm` and `l1_norm`, and fail-closed
  `l2_diff_norm`, `linf_diff_norm`, `weighted_l2_norm`, `mat_max_abs`, and
  `max_asymmetry` (#19, #17).
- Hardened `Mat::zeros` / `zeros_row_major` dimension-overflow panics with explicit
  checked multiplication and `# Panics` documentation; hid internal `MatMut` microkernel
  slice helpers and `CsrBuffers` from public docs.

### BLAS (`linearspan-blas`)

- Added zero-allocation `compensated_dot` (4-lane Ogita–Rump–Oishi `Dot2` with exact
  cancellation/overflow/subnormal replay) (#12).
- Added blocked lower-triangular matrix products `trmm_lower_left_{into,in_place}`,
  `trmm_lower_t_right_{into,in_place}`, `trmm_lower_lower_{into,in_place}`, and
  `trmm_workspace_bytes`, strictly ignoring poisoned strict-upper entries (#13).
- Added matrix-free symmetric `LowRankPlusDiag` (`alpha * B^T * B + diag(d)`) with
  zero-allocation `matvec_into`, `matvec`, `quad_form_with_workspace`, and `quad_form`
  (#14).
- Added checked zero-allocation BLAS-1 helpers (`vec_add_{in_place,into}`,
  `vec_sub_{in_place,into}`, `scale_into`, `hadamard_mul_into`, `argmax_abs`, `xpby`,
  `weighted_dot`) and reverse-orientation blocked tile transposes
  `transpose_tile_row_to_col[_widening]` (#17, #20).
- Added checked matrix elementwise ops (`mat_add[_into]`, `mat_sub[_into]`,
  `mat_axpy_in_place`, `mat_scal_in_place`), triangle mirroring
  (`mirror_lower_to_upper_in_place`, `mirror_upper_to_lower_in_place`), `frobenius_inner`,
  bitwise-symmetric `syr_into` / `syr2_into`, in-place `trmv_lower[_t]_in_place`, and
  `compensated_gemv[_t]_into` (#20).

### Dense solvers (`linearspan-dense`)

- Added unpivoted blocked Householder QR (`UnpivotedQr`, `UnpivotedQrBuffer`) with
  arbitrary column-range extraction `q_cols` / `q_cols_into` and orthogonal actions
  `apply_q_left_in_place` / `apply_q_transpose_left_in_place` without materializing
  full `Q` (#8).
- Added caller-owned upper-triangular Givens QR primitives
  `givens_qr_update_row_in_place`, `givens_qr_merge_in_place`, and
  `scale_upper_col_pow2_in_place`, plus `GivensQrState::{augmented_factor, rhs_projection}`
  (#9).
- Added zero-allocation row-packed lower Cholesky and triangular solves
  (`packed_lower_len`, `cholesky_packed_lower_in_place`, `trsv_packed_lower_in_place`,
  `trsv_packed_lower_t_in_place`) (#10).
- Added single-triangle solves on `EquilibratedCholesky` (`solve_lower*`,
  `solve_upper_t*`) without materializing `L` (#11).
- Added `SymEig::condition_number` (true symmetric 2-norm condition number matching
  `ThinSvd::condition_number`), `WeightedMgsBasis::build_full_rank`, and relative-floor
  PSD projection `SymEig::nearest_psd_with_rel_floor[_in_place]` (#14, #18).
- Added dense SPD iterative refinement `Cholesky::solve_refined_into` and
  `EquilibratedCholesky::solve_refined_into` (with `solve_refined_workspace_bytes`), plus
  panel-streamed `Cholesky::row_quad_form_inv_into` (with
  `row_quad_form_inv_workspace_bytes`) (#21).
- Added $O(n^2)$ SPD symmetric Toeplitz and Levinson–Durbin solvers
  `solve_symmetric_toeplitz[_into]`, `durbin_toeplitz_into`, and workspace sizing helpers
  (#22).
- Added `new()` constructors on `ColPivQrBuffer`, `ThinSvdBuffer`, and `SymEigBuffer`,
  plus `ColPivQr::factor_equilibrated_with_par`.

### Sparse solvers (`linearspan-sparse`)

- Added `CscMat::from_symmetric_block_2x2_upper` for symmetric 2×2 block upper-triangle
  CSC assembly (#14) and zero-copy `CscMat::into_parts` (#18).
- Added configurable dense-vertex threshold AMD ordering
  `amd_order_with_dense_factor` and `amd_order_csc_with_dense_factor` (#18).
- Added matrix-free SPD conjugate gradients `solve_spd_cg_op_into`,
  `solve_spd_cg_op_unpreconditioned_into`, and `pcg_op_workspace_bytes` (#23).

### Facade, packaging & documentation

- Re-exported all new v0.1.3 public items plus previously omitted `matrix_eq`, `spmv`,
  `orthonormal_basis`, and `weighted_mgs_project` helpers at the `linearspan` crate root.
- Configured `[package.metadata.docs.rs]` (`all-features = true` and per-crate KaTeX
  `--html-in-header`), `homepage`, and explicit `readme` across all five publishable
  crates.

## 0.1.2 — 2026-12-19

- [GEMM and tensor products](https://github.com/EthanNOV56/LinearSpan/issues/3)
  report `Error::NumericalInstability` for results outside the binary64
  range. GEMM retries extreme inputs with exact accumulation, so
  overflowing terms that cancel can still yield a finite result.
- [Interleaved sums](https://github.com/EthanNOV56/LinearSpan/issues/4)
  can use `NeumaierSum` per group. A `None` result from `finish()` requests
  replay of that group's terms through `ExactAccumulator`.
- [LU factors](https://github.com/EthanNOV56/LinearSpan/issues/5) cache
  the exact sum of pivot logarithms and determinant sign on first use.
- [Banded Cholesky](https://github.com/EthanNOV56/LinearSpan/issues/6)
  offers optional `solve_refined_into` with the original bands and
  reusable scratch. Existing solves keep their cost and rounding order.
  Pentadiagonal pivot checks now use the two adjacent factor entries.
- [Small GEMM](https://github.com/EthanNOV56/LinearSpan/issues/7) uses
  direct checked kernels for compact square overwrites of orders 1–3.
  In [local measurements](docs/developer/verification/benchmarks.md#kernel-latency-in-012),
  reused calls took 61–80% less time at these orders. With the additional
  range checks, order 8 took 17% longer. The LU cache also adds 24 bytes
  per factor on the measured target and makes the first read 7% slower.

## 0.1.1 — 2026-12-19

- [AlignedVec::try_resize](https://github.com/EthanNOV56/LinearSpan/issues/1)
  fills new entries with a caller-supplied value, retains capacity on shrink
  and leaves the vector unchanged if buffer allocation fails.
- [Short f64 dot products](https://github.com/EthanNOV56/LinearSpan/issues/2)
  can inline the SIMD kernel across crates when the build targets AVX2 and
  FMA. Portable builds keep runtime dispatch and the same summation order.
- [GitHub Actions](.github/workflows/ci.yml) runs the workspace checks,
  scalar tests, short dot regression on supported CPUs and both Miri suites.

## 0.1.0 — 2026-12-19

### Upgrading from 0.0.1

The entry point remains `linearspan::l2_norm(&[f64]) -> f64`. Empty
slices return zero. NaN takes precedence over infinity. Finite inputs
can give different last bits. The norm now uses compensated summation
and [direct rounding at extreme scales](docs/developer/architecture/numerics.md#rounding-norms-at-extreme-scales)
in place of repeated `hypot` calls.

LinearSpan requires Rust 1.88 or later. The default build includes
dense and sparse solvers and runtime SIMD dispatch. Disable default
features for the scalar core and BLAS. Enable solver features independently
as needed. Rayon and Serde are opt-in. See [Cargo features](README.md#cargo-features).

### What you can do

- Borrow row-major, column-major and strided matrices with `MatRef` and
  `MatMut`. Use `Mat` and `Col` for owned storage. Keep a `Workspace` and
  reuse output buffers for repeated [matrix operations](docs/user-guide/storage.md).
- Multiply matrices and vectors, build symmetric Gram matrices, apply
  triangular solves and work with Householder reflectors through `linearspan::blas`.
- [Choose a solver](docs/user-guide/README.md#choose-a-solver) for
  square systems, least squares, symmetric eigenproblems, real Schur
  form and matrix equations. Cholesky, LU, pivoted QR and thin SVD
  factors can serve multiple right-hand sides.
- For [rank-deficient least squares](docs/user-guide/least-squares.md),
  choose the required solution convention. `ThinSvd` returns a
  minimum-norm solution for the retained singular directions. Its
  optional refinement uses the original design and accepts only steps
  that reduce the squared residual.
- Work with CSR and CSC storage, sparse Cholesky, Jacobi-preconditioned
  conjugate gradients, banded SPD solves and Takahashi traces.
  [Sparse input conventions](docs/user-guide/storage.md#sparse-inputs)
  describe when both triangles are required.
- Reuse `ColPivQrBuffer`, `ThinSvdBuffer` and `SymEigBuffer`. Use
  `Par::with_batch` to enter a Rayon pool once for repeated calls.

### Numerical behavior

- The public `dot` uses a [fixed reduction tree](docs/developer/architecture/numerics.md#when-a-long-dot-product-needs-an-exact-sum)
  for 512 or more terms and retries severe cancellation exactly. Ordered
  solver reductions keep their own arithmetic. Scalar and SIMD matrix
  products round at the same depth boundaries.
- `gemv_into` and `gemv_t_into` check active inputs before committing
  results. An exact zero in the input vector masks the corresponding
  matrix terms. An intermediate product that rounds to zero does not
  mask an active term. Range errors leave the destination unchanged.
- Equilibrated LU and Cholesky and [thin SVD solves](docs/developer/architecture/numerics.md#how-a-nonzero-scale-can-still-lose-a-mode)
  preserve separate exponents when a common scale could erase a
  component. The SVD solve also checks for cancellation in both projections.
- Sensitive Cholesky pivots, tiny singular values and clustered spectra
  have dedicated checks. See the [numerical guide](docs/developer/architecture/numerics.md)
  for their assumptions, limits and regression cases.

### Verification

The [measurement report](docs/developer/verification/benchmarks.md)
separates numerical validation, strict timing wins and the 0.1.0
performance limit. It covers Rust, NumPy, SciPy, Eigen and CHOLMOD
comparisons in the private benchmark runner. The [roadmap](docs/developer/roadmap.md#after-010)
lists remaining gaps.

## 0.0.1 — 2026-12-17

- Introduced the Euclidean norm of a real vector with `l2_norm`.
