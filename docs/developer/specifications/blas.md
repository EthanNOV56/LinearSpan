# Specification: `linearspan-blas` (Layer 1)

- **Layer:** L1 (depends strictly on `linearspan-core`, `no_build_rs`)
- **Safety:** `#![deny(unsafe_code)]` at crate root; scoped `#[allow(unsafe_code, reason = "...")]` permitted **only** in explicitly allowlisted SIMD microkernel files under `src/simd/` registered in `tools/policy/policy.toml`.
- **Features:** `default = ["simd"]`; `simd` forwards to `linearspan-core/simd` and enables runtime-dispatched `x86_64` AVX-512 (`avx512f+dq+vl+fma`), `x86_64` AVX2+FMA, and `aarch64` NEON microkernels. Disabling `simd` (`--no-default-features`) compiles a 100% pure-safe scalar build. Optional `rayon` forwards to `linearspan-core/rayon`.

---

## 1. Caller-First API Surface

### 1.1 BLAS-1 (`f64` first-class; `f32` + widening helpers for `arborsum`)
- `dot(a: &[f64], b: &[f64]) -> Result<f64>`, `compensated_dot(a: &[f64], b: &[f64]) -> Result<f64>`, and `dot_f32(a: &[f32], b: &[f32]) -> Result<f64>` (widening `f32 -> f64` accumulation)
  - `dot` uses four independent FMA chains, a pairwise merge and a separate scalar tail for fewer than 512 terms. Longer inputs use [a fixed tree of 512-term blocks](../architecture/numerics.md#when-a-long-dot-product-needs-an-exact-sum), independent of alignment. The long path retries severe cancellation and uncertain scales exactly. At every length a non-finite reduction checks `a` then `b` for invalid inputs and retries finite products with a single final rounding. An unrepresentable retry is a numerical error.
  - `compensated_dot` evaluates a 4-lane Ogita–Rump–Oishi `Dot2` reduction (`two_prod` + `two_sum`) with zero heap allocations and 0-ULP scalar/SIMD parity, certifying magnitude and condition bounds before returning and replaying through exact product accumulation on severe cancellation, subnormal-product underflow, or intermediate overflow (rejecting `NaN * 0` / `±Inf * 0` as `Error::NonFiniteInput` and genuine overflow or unrepresentable nonzero underflow as `Error::NumericalInstability`).
  - The internal `blas1::ordered_dot` keeps the four-chain order and exact non-finite retry for QR reflectors, projections, Gram inverses, symmetric tridiagonalization and spectral reconstructions.
  - The internal `blas1::dot_4way` contract serves the QR rank screen and Jacobi-PCG recurrence. It reports lost range as `None` so each caller can follow its own failure or fallback rule without allocating on a discarded trial.
- `axpy(alpha: f64, x: &[f64], y: &mut [f64]) -> Result<()>` (standard BLAS `alpha == ±0.0` no-op; short-slice `len <= 15` zero-dispatch `0`-ULP inline path for `alpha == ±1.0`, inline hardware FMA on compile-time FMA / `aarch64` NEON targets, and portable `x86_64` sub-YMM XMM `1..=3` + dual-pipe YMM `4..=15` short-FMA kernels with `with_fma` inlining; 32B-peeled AVX2 `16..=127` and 64B-peeled AVX-512 `>= 128`)
- `scal(alpha: f64, x: &mut [f64])`
- Checked zero-alloc vector operations (`vec_add_in_place`, `vec_sub_in_place`, `vec_add_into`, `vec_sub_into`, `scale_into`, `hadamard_mul_into`, `argmax_abs`, `xpby`, and `weighted_dot`): validate matching lengths, finite inputs, and overflow before mutating outputs (`dst`/`y` remain bitwise unchanged on error) with register-direct `len <= 4` inline fast-paths (`[0.0; 4]` + `commit_short4`), non-`sret` `*_fast -> bool` dispatch to register-direct AVX2 (`>= 5`) / AVX-512 (`>= 128`), and cold-outlined scalar fallbacks; `argmax_abs` implements BLAS `idamax` (`Ok(None)` on empty); `xpby(x, beta, y)` computes $y \leftarrow x + \beta y$ with `1..=3` XMM FMA (`0` `vzeroupper`), register-direct AVX2/AVX-512 dispatch, and `with_fma` fusion; `weighted_dot(x, y, w)` computes $\sum_i w_i x_i y_i$ for general finite weights via 4-lane compensated FMA with exact `sum_triple_products` fallback.
- `widen_f32_to_f64(src: &[f32], dst: &mut [f64]) -> Result<()>` (inline branchless chunk widening for `len <= 4`, dispatching to AVX2 at `len >= 8` and AVX-512 at `len >= 256`)
- `transpose_tile_col_to_row`, `transpose_tile_col_to_row_widening`, `transpose_tile_row_to_col`, `transpose_tile_row_to_col_widening`, and `l1d_tile_row_stride` (hoisted single-validation bit-preserving bidirectional strided tile transposes with optional `f32 -> f64` widening and L1d bank-rotation stride padding).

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

## 2. SIMD dispatch, short BLAS-1 fast-paths, and tile transposes

[Dispatch](../../../crates/linearspan-blas/src/simd.rs) checks CPU features at
runtime. Unsupported targets and builds without `simd` use scalar routines.

### Short-slice BLAS-1 fast-paths & alignment-peeled pre-scans

[`blas1.rs`](../../../crates/linearspan-blas/src/blas1.rs) pairs architectural
register-width inline fast-paths with non-`sret` SIMD dispatch across nine
BLAS-1 kernels, preserving `0`-ULP parity, atomic fail-closed rollback, and
lean `.text` footprints:

- **`axpy` (`SHORT_AXPY_MAX = 16`, `SHORT_FMA_MAX = 15`):**
  - `alpha == ±0.0` (tested in integer magnitude bits without FP `NaN`
    unordered-parity branches) returns immediately without reading `x` or
    mutating `y`, preserving `-0.0` and ignoring non-finite `x` per BLAS
    `daxpy`.
  - For `1 <= len <= 15` and `alpha == ±1.0`, executes a zero-dispatch inline
    `0`-ULP vector update (`axpy_unit_short`, 4-way chunked + `2 + 1` tail)
    without `#[target_feature]` calls or `vzeroupper`, matching
    `fma(±1.0, x, y)` bit-for-bit across all IEEE-754 numeric values,
    signed-zero pairs, subnormals, cancellations, and `±Inf`.
  - For `1 <= len <= 15` and general `alpha != ±1.0, 0.0`, compile-time FMA
    and `aarch64` NEON targets execute inline 4-way `f64::mul_add`
    (`axpy_fma_short`). Portable `x86_64` builds dispatch to
    [`simd/x86_avx512_eft.rs`](../../../crates/linearspan-blas/src/simd/x86_avx512_eft.rs)
    (`try_axpy_short_avx2_fma`, `SHORT_FMA_MAX = 15`): sub-YMM lengths `1..=3`
    run strictly 128-bit XMM FMA (`axpy_short_xmm_fma_impl`) with zero YMM
    touches and zero `vzeroupper`; lengths `4..=15` run dual-pipe YMM
    `8 + 4 + 2 + 1` FMA (`axpy_short_avx2_fma_impl`). Lengths `16..=127` route
    to 32B-peeled AVX2 (`axpy_avx2_fma` in
    [`simd/x86_avx2_blas12.rs`](../../../crates/linearspan-blas/src/simd/x86_avx2_blas12.rs)),
    and `>= 128` to 64B-peeled AVX-512.
  - **`with_fma` / `with_simd` cross-crate inlining guidance:** Because `pub fn
    axpy` remains plain `#[inline]` (keeping large solver callers lean) while
    `axpy_short_*_fma_impl`, `xpby_short_xmm_fma_impl`, and `axpy_avx2_fma`
    carry plain `#[inline]` alongside `#[target_feature]`, LLVM declines
    inlining them into baseline SSE2 callers, but wrapping tight loops over
    general `alpha` / `beta` in `with_fma(#[inline(always)] || { ... })` (or
    `with_simd`) allows LLVM to inline the FMA microkernel directly into the
    hoisted target-feature frame without per-call transitions or per-call
    `vzeroupper`.
- **Checked elementwise vector operations (`vec_add_into`, `vec_sub_into`,
  `vec_add_in_place`, `vec_sub_in_place`, `scale_into`, `hadamard_mul_into`):**
  - For `len <= SHORT_REG_MAX` (`SHORT_REG_MAX = 4`), results are staged in a
    register-resident `[0.0_f64; 4]` array and committed via loop-free
    `commit_short4` (zero stack zero-init overhead, zero external `memcpy`,
    zero `vzeroupper`), gated by a branchless integer finiteness accumulator
    (`finite_bad_bit`).
  - For `len >= 5`, public entry points call non-`sret` `*_fast -> bool`
    dispatchers that route directly to register-direct AVX2
    (`ELEMWISE_AVX2_MIN = 5`, `5..=127`, no staging buffer) or AVX-512
    (`>= 128`), with the non-SIMD scalar fallback outlined into
    `#[cfg_attr(all(feature = "simd", target_arch = "x86_64"), cold)]
    #[inline(never)]` helpers. Avoiding `Result<(), Error>` `sret` and
    outlining the cold scalar fallback keeps public entry points small enough
    to inline cleanly and eliminates callee-saved XMM register spills on the
    SIMD hot path.
  - Any non-finite input or overflow leaves `dst` bitwise untouched and
    transfers to the `#[cold] #[inline(never)]` `*_slow` preflight path to
    enforce exact error precedence (`DimensionMismatch` -> scalar
    `alpha`/`beta` -> earliest index in slice 1 -> earliest index in slice 2
    -> `NumericalInstability`).
- **`widen_f32_to_f64`:** Uses inline branchless chunk widening for
  `len <= SHORT_REG_MAX` (`0..=4`) and dispatches longer slices directly to
  `widen_f32_slices_dispatch`, entering AVX2 at `WIDEN_F32_AVX2_MIN = 8` and
  AVX-512 at `>= 256`.
- **`xpby(x, beta, y)`:** `beta == 0.0` uses register-direct `[0.0_f64; 4]`
  staging (`len <= 4`) or SIMD-validated copy above; nonzero `beta` uses
  strictly 128-bit XMM FMA for `1..=3` (`SHORT_XPBY_XMM_MAX = 3` in
  `try_xpby_short_avx2_fma`, zero `vzeroupper`) or inline `f64::mul_add` on
  compile-time FMA / `aarch64` NEON targets, and zero-staging `xpby_fast ->
  bool` dispatch into register-direct AVX2 (`>= 5`, plus `4` via checked
  dispatch) / AVX-512 (`>= 128`) with identical atomic fail-closed rollback.
- **Independent alignment-peeled exponent pre-scans & unchanged reduction
  cutoffs:**
  - In [`simd/x86_avx512_blas12.rs`](../../../crates/linearspan-blas/src/simd/x86_avx512_blas12.rs),
    `slice_exp_lt_avx512_impl` and `slices_exp_lt2_avx512_impl` exploit
    idempotence of unsigned 32-bit max (`first_chunk::<8>()` +
    `last_chunk::<8>()`) with independent per-slice `align64_peel` and dual
    ZMM accumulators scanning backward in lockstep, eliminating 64-byte
    cache-line-split ZMM pre-scan loads even when `a % 64 != b % 64`.
    [`simd/x86_avx2_vec.rs`](../../../crates/linearspan-blas/src/simd/x86_avx2_vec.rs)
    uses matching `#[inline]` overlapping-boundary `align32_peel` pre-scans
    for `n >= 16`.
  - `VEC_AVX2_MIN = 16` in
    [`simd/x86_avx2_vec.rs`](../../../crates/linearspan-blas/src/simd/x86_avx2_vec.rs)
    remains unchanged so `Tree-16` block reductions (`dot`, `dot_gradual`,
    `sum`, `asum`, `nrm2`, `dot_f32`, `sum_f32_to_f64`), `axpy_f32_to_f64`,
    and matrix exponent-ceiling pre-scans keep their existing SIMD crossover.

### Strided tile-transpose engine (`simd/x86_tile.rs`)

Bidirectional strided tile transposes (`transpose_tile_col_to_row`,
`transpose_tile_row_to_col`, `transpose_tile_col_to_row_widening`, and
`transpose_tile_row_to_col_widening`) route through
[`blas1/transpose.rs`](../../../crates/linearspan-blas/src/blas1/transpose.rs)
and [`simd.rs`](../../../crates/linearspan-blas/src/simd.rs) to the dedicated
quarantined module
[`simd/x86_tile.rs`](../../../crates/linearspan-blas/src/simd/x86_tile.rs)
(registered in [`tools/policy/policy.toml`](../../../tools/policy/policy.toml)):

- **Hoisted single-validation dispatch & single entry span check:** Shape and
  strided layout invariants are checked once up front via
  `MatRef::try_strided_col_major`, `MatMut::try_strided_row_major_mut`, and
  the fail-closed 2D footprint guard `check_2d_spans` (`ld >= nrows && dst_rs
  >= ncols` plus checked `(ncols - 1) * ld + nrows <= src.len()` and
  `(nrows - 1) * dst_rs + ncols <= dst.len()`), passing `(src_data, ld, dims,
  dst_data, dst_rs)` directly into the kernel without per-strip subview splits
  or per-tile bounds checks. Single-op raw-pointer load/store leaves (strictly
  one `unsafe` op per block with scoped pointer borrows for Miri strict
  provenance) use factored `s_base`/`d_base` offsets. On `x86_64`, a single
  relaxed `AtomicU8` read (`avx512_caps()`) gates AVX-512 at `>= 64` elements
  on standard AVX-512 hosts and `>= 128` elements on Intel `family 6, model
  0x55` heavy-license CPUs, falling back to hoisted AVX2 below threshold or on
  AVX2-only hosts.
- **Zero-boundary EVEX inline macros (`16 × 16` `f32`, `8 × 8` `f64`, fused
  `f32 -> f64`):** Rather than out-of-line tile helper functions (which on
  Windows x64 trigger callee-saved `xmm6..xmm15` spills, stack-argument
  marshaling, and per-tile `vzeroupper`), all AVX-512 tile transposes expand
  inline via zero-boundary EVEX macros with `while` induction loops in
  `for_each_tile!`:
  - `transpose16_u32!`: 4-stage `__m512i` integer unpack/shuffle for `16 × 16`
    `f32` tiles, emitting 4 rows per sub-row group immediately to stay within
    volatile ZMM registers (`<= 17` live ZMMs, zero `[__m512i; 16]` stack
    arrays) while preserving every IEEE-754 bit pattern (`-0.0`, subnormals,
    `±Inf`, quiet and signaling `NaN` payloads).
  - `transpose16x8_u32_zmm!`: pure 512-bit EVEX transpose (`10` live ZMMs,
    zero VEX-only `vperm2i128` spills) handling `16 × 8` `f32 -> f64`
    widening (`cvt_ps8_to_pd8`) as well as `f32` narrow-column (`c_rem <= 8`)
    and narrow-row (`r_rem <= 8`) strips.
  - `transpose8_f64!`: inline EVEX `8 × 8` ZMM transpose (`12` live ZMMs)
    used for `f64` tiles and `8`-row widening strips.
- **Narrow dimensions & unmasked `8 + 4 + 2 + 1` prefix stores (no `< 8`
  bailout, no `#[cold]` tails):**
  - Degenerate `nrows == 1` and `ncols == 1` tiles use dedicated 1D streaming
    copy / strided gather / scatter fast-paths.
  - Narrow-column strips (`c_rem ∈ 1..=15`) load full `16`-row (`64 B`) ZMM
    columns (`transpose16x8_u32_zmm!` for `c_rem <= 8`, `transpose16_u32!` for
    `9..=15`).
  - Narrow and mid row tails use fault-suppressing zero-masked integer loads
    (`_mm512_maskz_loadu_epi32` for `f32` `r_rem ∈ 1..=8` via
    `transpose16x8_u32_zmm!` and `r_rem ∈ 9..=15` via `transpose16_u32!`, and
    `_mm512_maskz_loadu_pd` for `f64`, with strict-provenance safe staging
    under Miri).
  - Partial row widths (`1..=15`) are written exclusively with unmasked
    power-of-two width-decomposed stores (`8 + 4 + 2 + 1` via
    `storeu_f32_prefix_16` / `storeu_f32_prefix_8`), avoiding masked-store
    store-to-load forwarding stalls while guaranteeing zero reads or writes
    outside `0..ncols`.
- **`4 KiB`-page blocking:** Interior `while` loops switch to page-aware
  tiling when source stride reaches a `4 KiB` page while destination stride
  remains compact (`ld >= 1024 && dst_rs < 1024` for `f32`, `ld >= 512 &&
  dst_rs < 512` for `f64`, and `ld >= 1024 && dst_rs < 512` for `f32 -> f64`),
  bounding active DTLB entries and hardware prefetch streams on large
  power-of-two leading dimensions.
- **AVX2, `aarch64` NEON & pure-safe scalar fallback:** Hoisted `x86_64` AVX2
  provides inline `transpose8_u32!` (`8 × 8` YMM) and `4 × 4` XMM `f32` plus
  `4 × 4` YMM `f64` and `f32 -> f64` widening; `aarch64` uses NEON `4 × 4`
  kernels in
  [`simd/aarch64_neon_blas12.rs`](../../../crates/linearspan-blas/src/simd/aarch64_neon_blas12.rs);
  builds without `simd` or on other targets run the hoisted pure-safe scalar
  transpose (`transpose_col_to_row_scalar`, 4-column micro-strips with
  power-of-two stride caps).
- **Preserved `l1d_tile_row_stride` bank-rotation padding:**
  `l1d_tile_row_stride(ncols)` pads multiples of `8` (`>= 8`) by `+1` element
  (`32 -> 33`, `64 -> 65`) so consecutive rows rotate across L1d banks and
  avoid `4 KiB` aliasing without any padding-column overwrites.

### BLAS-2 and BLAS-3 microkernels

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

1. **Scalar oracle parity:** Every AVX-512, AVX2+FMA, and NEON kernel is tested against its pure-safe `f64::mul_add` / bit-exact scalar reference across dimensions `0..67` (all `MR`/`NR` remainders and narrow tile dimensions `1..=15`), row-major / col-major / transposed / strided views (including power-of-two vs odd large strides and canary-guarded padding columns), and extreme magnitudes (`1e-200`, `1e200`, subnormals, signed zeros, `qNaN`/`sNaN` payloads). Short-slice BLAS-1 parity across `0..=67` (including crossover edges `4/5`, `7/8`, `15/16`, and `31/32/33`), `with_fma`/`with_simd` invocation modes, and atomic fail-closed rollback are permanently gated by `tests/short_blas1.rs`.
2. **Miri gates:** `just miri`, `just miri-avx2`, and `just miri-avx512` pass cleanly with `-Zmiri-strict-provenance` across all `unsafe` microkernel code (including packing, full tiles, remainder edge panels, short-FMA microkernels in `x86_avx512_eft`, alignment-peeled pre-scans in `x86_avx2_vec` and `x86_avx512_blas12`, and `x86_tile` across `f32`, `f64`, and `f32 -> f64` widening).
3. Run `just lint-no-simd`, `just test-no-simd`, and `cargo test -p linearspan-blas --no-default-features` for the pure-safe scalar build.
4. **Zero-alloc:** `CountingAllocator` tests (`zero_alloc_blas`) verify `0` heap allocations for `gemm_into`, `syrk_into`, `gram_xtwx_into`, `trsm_*`, `apply_block_householder_*`, and strided `f32` `transpose_tile_col_to_row` / `transpose_tile_row_to_col` calls with a warmed `Workspace` or caller-owned buffer.
