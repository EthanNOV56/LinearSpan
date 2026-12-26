# Specification: `linearspan-blas` (Layer 1)

- **Layer:** L1 (depends strictly on `linearspan-core`, `no_build_rs`)
- **Safety:** `#![deny(unsafe_code)]` at crate root; scoped `#[allow(unsafe_code, reason = "...")]` permitted **only** in explicitly allowlisted SIMD microkernel files under `src/simd/` registered in `tools/policy/policy.toml`.
- **Features:** `default = ["simd"]`; `simd` enables runtime-dispatched `x86_64` AVX2+FMA microkernels (`is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma")`). Disabling `simd` compiles a 100% pure-safe scalar build. Optional `rayon` forwards to `linearspan-core/rayon`.

---

## 1. Caller-First API Surface

### 1.1 BLAS-1 (`f64` first-class; `f32` + widening helpers for `arborsum`)
- `dot(a: &[f64], b: &[f64]) -> Result<f64>`, `compensated_dot(a: &[f64], b: &[f64]) -> Result<f64>`, and `dot_f32(a: &[f32], b: &[f32]) -> Result<f64>` (widening `f32 -> f64` accumulation)
  - `dot` uses four independent FMA chains, a pairwise merge and a separate scalar tail for fewer than 512 terms. Longer inputs use [a fixed tree of 512-term blocks](../architecture/numerics.md#when-a-long-dot-product-needs-an-exact-sum), independent of alignment. The long path retries severe cancellation and uncertain scales exactly. At every length a non-finite reduction checks `a` then `b` for invalid inputs and retries finite products with a single final rounding. An unrepresentable retry is a numerical error.
  - `compensated_dot` evaluates a 4-lane Ogita–Rump–Oishi `Dot2` reduction (`two_prod` + `two_sum`) with zero heap allocations and 0-ULP scalar/SIMD parity, certifying magnitude and condition bounds before returning and replaying through exact product accumulation on severe cancellation, subnormal-product underflow, or intermediate overflow (rejecting `NaN * 0` / `±Inf * 0` as `Error::NonFiniteInput` and genuine overflow or unrepresentable nonzero underflow as `Error::NumericalInstability`).
  - The internal `blas1::ordered_dot` keeps the four-chain order and exact non-finite retry for QR reflectors, projections, Gram inverses, symmetric tridiagonalization and spectral reconstructions.
  - The internal `blas1::dot_4way` contract serves the QR rank screen and Jacobi-PCG recurrence. It reports lost range as `None` so each caller can follow its own failure or fallback rule without allocating on a discarded trial.
- `axpy(alpha: f64, x: &[f64], y: &mut [f64]) -> Result<()>`
- `scal(alpha: f64, x: &mut [f64])`
- Checked zero-alloc vector operations (`vec_add_in_place`, `vec_sub_in_place`, `vec_add_into`, `vec_sub_into`, `scale_into`, `hadamard_mul_into`, `argmax_abs`, `xpby`, and `weighted_dot`): validate matching lengths, finite inputs, and overflow before mutating outputs (`dst`/`y` remain bitwise unchanged on error); `argmax_abs` implements BLAS `idamax` (`Ok(None)` on empty); `xpby(x, beta, y)` computes $y \leftarrow x + \beta y$ via `with_fma`; `weighted_dot(x, y, w)` computes $\sum_i w_i x_i y_i$ for general finite weights via 4-lane compensated FMA with exact `sum_triple_products` fallback.
- `widen_f32_to_f64(src: &[f32], dst: &mut [f64]) -> Result<()>`
- `transpose_tile_col_to_row`, `transpose_tile_col_to_row_widening`, `transpose_tile_row_to_col`, and `transpose_tile_row_to_col_widening` (blocked L1d-conflict-free tile transposes in both directions with optional `f32 -> f64` widening).

### 1.2 BLAS-2 (`f64`, layout-aware unit-stride row/col dispatch, `*_into` zero-alloc)
- `gemv_into(beta, y, alpha, a, x)` and `gemv_t_into(beta, y, alpha, a, x)` (plus allocating `gemv`, `gemv_t`) — eliminates 6× duplicated `mat_vec_mul` / `mat_t_vec_mul` in `statoxide` & `alfa.rs`
  - Validate the shape, logical size and finite coefficients before modifying `y`. Zero `alpha` ignores the product. Zero `beta` ignores the old output. Only an exact zero of `x` masks its corresponding matrix terms. A rounded `alpha * x[j]` may underflow while the full product is representable. Report non-finite matrix entries by column-major index in the original input, even for the transpose.
  - Preserve the layout's FMA order for ordinary rows. For products outside the safe exponent window, retry the whole affected output using exact triple products including the old output term. Reject an out-of-range retry with `NumericalInstability`. Preflight those rows before writing any result.
  - `compensated_gemv_into(beta, y, alpha, a, x)` and `compensated_gemv_t_into(beta, y, alpha, a, x)` evaluate $y \leftarrow \beta y + \alpha A x$ and $y \leftarrow \beta y + \alpha A^\top x$ with zero heap allocations using a 4-lane compensated 3-factor `Dot2` pass (folding $\beta y_i$ before final rounding) and two-pass exact `sum_triple_products` fallback preserving `y` bitwise on error.
  - The internal `blas2::gemv_panel_into` takes the already oriented view for QR, SVD, SymEig, LU, Cholesky and compact Householder updates. It checks the shape and keeps the ordered kernel for solver intermediates. The calling solver validates its inputs and controls the range of the completed operation. For instance, a tiny reflector tail may round to zero before the solver adds the head. The [SVD solve](../architecture/numerics.md#how-a-nonzero-scale-can-still-lose-a-mode) protects projections that can grow after scaling.
- `symv_into(beta, y, alpha, a_sym, x)` and `quad_form(v, m)` ($v^\top M v$) — `alfars-risk/src/attribution.rs`, `alfars-book/src/erc.rs`, `so-reg`, `so-panel`, `so-tsa`
  - The internal `blas2::symv_lower_panel_into(y, panel, x)` supports SymEig tridiagonalization in `linearspan-dense`. It overwrites y with both symmetric contributions from the first k lower columns of an n × n matrix. The panel must be column-major with n rows and k ≤ n columns. Each dot includes the full column tail. SymEig combines the panel outputs in fixed column order for every worker count.
- `ger_into(alpha, x, y, a)` (rank-1 outer product update) — `so-linalg/src/view.rs`
- `syr_into(beta, a, alpha, x)` ($A \leftarrow \beta A + \alpha x x^\top$) and `syr2_into(beta, a, alpha, x, y)` ($A \leftarrow \beta A + \alpha(x y^\top + y x^\top)$): evaluate each lower entry once and mirror exact bits to the upper triangle (`a[(i, j)].to_bits() == a[(j, i)].to_bits()`), with two-pass exact fallback preserving `a` on error.
- `trmv_lower_in_place(l, x)` ($x \leftarrow L x$) and `trmv_lower_t_in_place(l, x)` ($x \leftarrow L^\top x$): zero-alloc in-place lower triangular matrix-vector products strictly ignoring the strict upper triangle of `l`, with exact fallback preserving `x` on error.
- `trsv_lower_in_place`, `trsv_unit_lower_in_place`, `trsv_lower_t_in_place` ($L^\top x = b$), `trsv_upper_in_place`, `trsv_upper_t_in_place` ($R^\top x = b$) — fixes missing `L^T` and `R^T` solves in `so-multivar`, `so-tsa`, `so-reg`

### 1.2b Checked Elementwise Matrix Operations & Triangle Mirroring (`mat_ops.rs`)
- `mat_add[_into]`, `mat_sub[_into]`, `mat_axpy_in_place(alpha, x, y)`, and `mat_scal_in_place(alpha, a)`: zero-alloc across arbitrary strided layouts with upfront dimension, finiteness (canonical column-major index), and overflow preflight leaving destinations bitwise unchanged on error.
- `mirror_lower_to_upper_in_place(a)` and `mirror_upper_to_lower_in_place(a)`: validate only the source triangle and copy exact bit patterns (`to_bits()`) to the opposite triangle, strictly ignoring non-finite entries in the overwritten strict triangle.
- `frobenius_inner(a, b) -> Result<f64>`: computes $\operatorname{tr}(A^\top B) = \sum_{i,j} A_{ij} B_{ij}$ with 0-ULP layout invariance via compensated `Dot2` + midpoint certification and zero-alloc `sum_triple_products` exact fallback.

### 1.3 BLAS-3 (`f64`, BLIS-packed AVX2+FMA microkernels + zero-alloc `Workspace`)
- `gemm_into(beta, c, alpha, a, b, par, ws)` supporting arbitrary `MatRef` transposes ($A B$, $A^\top B$, $A B^\top$, $A^\top B^\top$) natively without copying row-major inputs — eliminates 6× duplicated `mat_mul*` loops in `statoxide` & `alfa.rs`
- `blas3::syrk_lower_into` updates the Cholesky Schur complement with `βC + αAAᵀ`. SymEig uses `blas3::syr2k_lower_into` for `βC + α(ABᵀ + BAᵀ)` during blocked tridiagonalization. Both require square C and matching n×k factors, preserve the strict upper triangle, and ignore old C when β is zero. Before writing, both reject logical size overflow and non-finite coefficients or active entries with column-major matrix indices, skipping factor reads when α is zero.
- `syrk_into` / `gram_xtx_into` ($X^\top X$ and $X X^\top$, bitwise symmetrized) and `syrk_plus_diag_into` (`diag + scale * B^T B` native row-major 4-row-strip / BLIS SYRK) — replaces hand-rolled SYRK in `alfars-risk/src/cov/dense.rs` & `spectral.rs`
- `gram_xtwx_into` accumulates $X^\top \operatorname{diag}(w) X$ without materializing $WX$. For contiguous samples, the AVX2 tall Gram path reduces fixed sample blocks into eight partial triangles and combines them in index order. Slots are independent of the thread budget. The direct row-major `syrk_into` path owns strips of output rows. Measure these [workloads](../verification/benchmarks.md) separately.
- `trsm_lower_left_in_place`, `trsm_unit_lower_left_in_place`, `trsm_lower_t_left_in_place`, `trsm_upper_left_in_place`, `trsm_upper_t_left_in_place` (and right-side variants needed for blocked LU/Cholesky/QR)
- Blocked lower-triangular products (`trmm_lower_left_into`, `trmm_lower_left_in_place`, `trmm_lower_t_right_into`, `trmm_lower_t_right_in_place`, `trmm_lower_lower_into`, `trmm_lower_lower_in_place`, sized by `trmm_workspace_bytes`): compute $L Z$, $Z L^\top$, and $L_1 L_2$ with `TRMM_NB` blocking and BLIS panel GEMM, strictly ignoring the strict upper triangle ($i < j$) of every lower factor, zeroing the strict upper triangle of $L_1 L_2$, recovering extreme-scale cancellation via exact triple-product fallback without mutating the destination on error, and performing zero heap allocations with pre-sized `Workspace`.
- Matrix-free symmetric low-rank-plus-diagonal operator (`low_rank::LowRankPlusDiag`, representing $\alpha B^\top B + \operatorname{diag}(d)$ with scalar or vector diagonal): `matvec_into` / `matvec` and `quad_form_with_workspace` / `quad_form` in $O(T N)$ time and $O(T)$ scratch (`workspace_bytes()`), with exact fixed-point cancellation and extreme-scale fallback and fail-closed `NumericalInstability` without mutating outputs.
- `blas3::trsm_llt_left_in_place` is the internal paired solve used by [`Cholesky::solve_mat_into`](../../../crates/linearspan-dense/src/cholesky.rs). Solve $LL^\top X=B$ in the RHS buffer. Check the shape and all pivots before writing. A zero or non-finite pivot returns `Error::SingularMatrix`. Keep the arithmetic order of the two triangular solves, including signed zeros and the four-way transpose dot. The dense caller checks the RHS and rejects non-finite solutions.
- `symmetrize_in_place(m: MatMut<'_, f64>)` and `trace(m: MatRef<'_, f64>) -> Result<f64>`

### 1.4 Orthogonal Transform Primitives (shared by `linearspan-dense` QR/SVD/EVD/Schur)
- `householder_reflector(x: &mut [f64]) -> (f64, f64)` (overflow/underflow-safe via `l2_norm` / `exact_pow2_scale`, returning `(beta, tau)`)
- `block_householder_workspace_bytes(m, k, n, par)` sizes scratch for the build and left application of an `m × k` reflector panel to `n` columns. Both phases reuse one arena, including strided reflector tails.
- `build_block_householder_t(v: MatRef<'_, f64>, taus: &[f64], t_out: MatMut<'_, f64>, ws)` (compact WY representation $Q = I - V T V^\top$)
- `apply_block_householder_left_in_place` and `apply_block_householder_transpose_left_in_place` (BLAS-3 GEMM/TRMM panel apply for `ColPivQr`, `hat_diag`, and multi-RHS contrast projections)
- `givens_rotation(a: f64, b: f64) -> (f64, f64, f64)` (`(c, s, r)` overflow-safe LAPACK `dlartg`-equivalent) and `apply_givens_rows` / `apply_givens_cols`
- [`givens::apply_givens_pair(c, s, x, y)`](../../../crates/linearspan-blas/src/givens.rs) evaluates both scalar components for [incremental QR](../../../crates/linearspan-dense/src/qr_small.rs) and [paired rotations in SymEig](../../../crates/linearspan-dense/src/symeig/qr_iter.rs). Round each sine product first, then fuse the cosine product and addition. The matrix routines skip identity rotations to preserve signed zeros.

---

## 2. AVX2 and FMA dispatch

[Dispatch](../../../crates/linearspan-blas/src/simd.rs) checks CPU features at
runtime. Unsupported targets and builds without `simd` use scalar routines.

- The [packed kernels](../../../crates/linearspan-blas/src/simd/packing.rs)
  use 8 × 6 register tiles with a fixed reduction depth `KC = 256` and
  cache-derived panel bounds `MC ∈ [64, 128]` (multiple of 16, targeting
  ~50% of per-thread L2 and the L1 data TLB working set) and
  `NC ∈ [384, 1536]` (multiple of 6, targeting ~25% of shared L3),
  queried once per process from architectural x86-64 CPUID cache leaves
  (portable fallback `MC = 128`, `NC = 1020`). Miri uses smaller panels
  (`MC = 16`, `NC = 24`) to exercise the same boundaries.
  Keeping `KC` fixed means scalar and SIMD GEMM, `Par::Seq`, and
  multi-threaded runs start a new FMA chain at the same depth
  boundaries (every 256 terms in production) with 0-ULP output parity
  across machines. Each panel contributes once to the output. The scalar
  path fits that depth into its existing scratch by packing fewer rows
  and columns or reading the views directly when even two strips would
  exceed the budget.
- Small GEMM uses direct registers or stack panels for work up to 4,096
  multiply-adds or any dimension up to 16. For symmetric updates the
  corresponding small tests use the work volume and the output dimension.
  Other [direct kernels](../../../crates/linearspan-blas/src/simd/x86_avx2_direct.rs)
  also depend on shape, strides and scalar coefficients.
  For checked GEMM, inspect every active input before writing. Compact
  square overwrites of orders 1–3 bypass packing. At order 1 check the
  rounded product directly. At larger orders the ordinary kernels accept
  zeros and magnitudes in [2⁻²⁸⁰, 2²⁸⁰). An AVX2 scan first checks a
  narrower exponent window, then checks zeros and boundary values with
  the full predicate. For wider finite inputs sum the exact triples
  including the old output term when beta is nonzero. Reject overflow
  and nonzero results rounding to zero before any write. Ignore the
  previous output when beta is zero.
- For a single depth panel the [streaming kernel](../../../crates/linearspan-blas/src/simd/stream.rs)
  checks both compact factors before processing 8 × 6 tiles.
  When a column of the left factor starts `h` elements before a
  32-byte boundary, one block joins its first `h` and last `8 − h`
  rows. The interior blocks start on aligned addresses. Each row keeps
  its original FMA order and returns to its original output position.
- An overwrite with `alpha = 1` and `beta = 0` can use 16 × 3 strips for
  unit-stride columns. Misaligned panels may be packed for reuse. The
  [overwrite path](../../../crates/linearspan-blas/src/simd/x86_avx2.rs)
  preserves the reduction order across panel boundaries. For single-`KC`
  sequential overwrites whose `A` panel fits the workspace budget,
  `overwrite_full_rows` can validate `B` and fuse the ordinary-range check
  into AVX2 `A`-strip packing before the first write to `C`, returning
  without modifying `C` on any non-ordinary entry; multi-`KC` and
  multi-threaded overwrites keep upfront input validation and parallel
  packing. Workers processing direct or packed panels may choose 8 × 6
  or 16 × 3 using the
  [Intel hybrid core type](https://www.intel.com/content/www/us/en/developer/articles/guide/12th-gen-intel-core-processor-gamedev-guide.html).
  For a serial overwrite with an aligned left operand, the same hint
  can select separate input validation or the checked stream. When
  packing could change the scratch requirement of a misaligned input,
  all core types try the checked stream. Both tile shapes keep the same
  FMA order and panel boundaries. Migration between core types changes
  neither output bits nor the required workspace for these kernels.
  This hint never enables an instruction set or changes thread affinity.
- Row-major [GEMV](../../../crates/linearspan-blas/src/simd/x86_avx2_blas12.rs)
  interleaves up to eight rows (and four-row remainders). Aligning long
  rows rotates then restores the four independent FMA lanes before the
  final sum. Public calls validate `x` and `y` up front and stage up to
  1,024 outputs in `MaybeUninit` stack storage without zero-initializing
  unused lanes. During the matrix loads, subtracting the biased exponent
  of $2^{-256}$ from each encoding leaves exponent bits 9 and 10 clear
  exactly for magnitudes in $[2^{-256},2^{256})$. Combine the flags by
  bitwise OR across 8-row and 4-row tiles. Check the remaining entries
  separately, including the peeled ends. A zero can fail this
  conservative test. Keep completed rows private and check flagged rows
  with the ordinary range scan before copying to `y`. Column-major
  checked AVX2 GEMV runs a single-pass column accumulation into staged
  storage with the same deferred commit to `y`. A genuine exception
  returns to the validator on the original view without mutating `y`.

These are implementation choices. Check the [performance targets](../release-readiness.md)
on the caller's layouts and sizes before making speed claims.

## 3. Verification Requirements

1. **Scalar oracle parity:** Every AVX2+FMA kernel tested against its pure-safe `f64::mul_add` scalar reference across dimensions `0..67` (all `MR`/`NR` remainders), row-major / col-major / transposed / strided views, and extreme magnitudes (`1e-200`, `1e200`, subnormals).
2. **Miri gates:** `just miri` and `just miri-avx2` pass cleanly on all `unsafe` microkernel code (small-to-medium test dimensions exercising packing, full tiles, and remainder edge panels).
3. Run `just lint-no-simd` and `cargo test -p linearspan-blas --no-default-features` for the scalar build.
4. **Zero-alloc:** `CountingAllocator` tests verify `0` heap allocations for `gemm_into`, `syrk_into`, `gram_xtwx_into`, `trsm_*`, and `apply_block_householder_*` with a warmed `Workspace`.
