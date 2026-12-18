# Specification: `linearspan-blas` (Layer 1)

- **Layer:** L1 (depends strictly on `linearspan-core`, `no_build_rs`)
- **Safety:** `#![deny(unsafe_code)]` at crate root; scoped `#[allow(unsafe_code, reason = "...")]` permitted **only** in explicitly allowlisted SIMD microkernel files under `src/simd/` registered in `tools/policy.toml`.
- **Features:** `default = ["simd"]`; `simd` enables runtime-dispatched `x86_64` AVX2+FMA microkernels (`is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma")`). Disabling `simd` compiles a 100% pure-safe scalar build. Optional `rayon` forwards to `linearspan-core/rayon`.

---

## 1. Caller-First API Surface

### 1.1 BLAS-1 (`f64` first-class; `f32` + widening helpers for `arborsum`)
- `dot(a: &[f64], b: &[f64]) -> Result<f64>` and `dot_f32(a: &[f32], b: &[f32]) -> Result<f64>` (widening `f32 -> f64` accumulation)
- `axpy(alpha: f64, x: &[f64], y: &mut [f64]) -> Result<()>`
- `scal(alpha: f64, x: &mut [f64])`
- `widen_f32_to_f64(src: &[f32], dst: &mut [f64]) -> Result<()>`
- `transpose_tile_col_to_row` (blocked L1d-conflict-free tile transpose unifying `arborsum-core/src/tree/predict.rs` and `arborsum-shap/src/routing.rs`)

### 1.2 BLAS-2 (`f64`, layout-aware unit-stride row/col dispatch, `*_into` zero-alloc)
- `gemv_into(beta, y, alpha, a, x)` and `gemv_t_into(beta, y, alpha, a, x)` (plus allocating `gemv`, `gemv_t`) — eliminates 6× duplicated `mat_vec_mul` / `mat_t_vec_mul` in `so-dev` & `alfa.rs`
- `symv_into(beta, y, alpha, a_sym, x)` and `quad_form(v, m)` ($v^\top M v$) — `alfars-risk/src/attribution.rs`, `alfars-book/src/erc.rs`, `so-reg`, `so-panel`, `so-tsa`
- `ger_into(alpha, x, y, a)` (rank-1 outer product update) — `so-linalg/src/view.rs`
- `trsv_lower_in_place`, `trsv_unit_lower_in_place`, `trsv_lower_t_in_place` ($L^\top x = b$), `trsv_upper_in_place`, `trsv_upper_t_in_place` ($R^\top x = b$) — fixes missing `L^T` and `R^T` solves in `so-multivar`, `so-tsa`, `so-reg`

### 1.3 BLAS-3 (`f64`, BLIS-packed AVX2+FMA microkernels + zero-alloc `Workspace`)
- `gemm_into(beta, c, alpha, a, b, par, ws)` supporting arbitrary `MatRef` transposes ($A B$, $A^\top B$, $A B^\top$, $A^\top B^\top$) natively without copying row-major inputs — eliminates 6× duplicated `mat_mul*` loops in `so-dev` & `alfa.rs`
- `blas3::syrk_lower_into` updates the Cholesky Schur complement with `βC + αAAᵀ`. SymEig uses `blas3::syr2k_lower_into` for `βC + α(ABᵀ + BAᵀ)` during blocked tridiagonalization. Both require square C and matching n×k factors, preserve the strict upper triangle, and ignore old C when β is zero. Before writing, both reject logical size overflow and non-finite coefficients or active entries with column-major matrix indices, skipping factor reads when α is zero.
- `syrk_into` / `gram_xtx_into` ($X^\top X$ and $X X^\top$, bitwise symmetrized) and `syrk_plus_diag_into` (`diag + scale * B^T B` native row-major 4-row-strip / BLIS SYRK) — replaces hand-rolled SYRK in `alfars-risk/src/cov/dense.rs` & `spectral.rs`
- `gram_xtwx_into` accumulates $X^\top \operatorname{diag}(w) X$ without materializing $WX$. For contiguous samples, the AVX2 tall Gram path reduces fixed sample blocks into eight partial triangles and combines them in index order. Slots are independent of the thread budget. The direct row-major `syrk_into` path owns strips of output rows. Measure these [workloads](../../benchmarks.md) separately.
- `trsm_lower_left_in_place`, `trsm_unit_lower_left_in_place`, `trsm_lower_t_left_in_place`, `trsm_upper_left_in_place`, `trsm_upper_t_left_in_place` (and right-side variants needed for blocked LU/Cholesky/QR)
- `symmetrize_in_place(m: MatMut<'_, f64>)` and `trace(m: MatRef<'_, f64>) -> Result<f64>`

### 1.4 Orthogonal Transform Primitives (shared by `linearspan-dense` QR/SVD/EVD/Schur)
- `householder_reflector(x: &mut [f64]) -> (f64, f64)` (overflow/underflow-safe via `l2_norm` / `exact_pow2_scale`, returning `(beta, tau)`)
- `block_householder_workspace_bytes(m, k, n, par)` sizes scratch for the build and left application of an `m × k` reflector panel to `n` columns. Both phases reuse one arena, including strided reflector tails.
- `build_block_householder_t(v: MatRef<'_, f64>, taus: &[f64], t_out: MatMut<'_, f64>, ws)` (compact WY representation $Q = I - V T V^\top$)
- `apply_block_householder_left_in_place` and `apply_block_householder_transpose_left_in_place` (BLAS-3 GEMM/TRMM panel apply for `ColPivQrSolver`, `hat_diag`, and multi-RHS contrast projections)
- `givens_rotation(a: f64, b: f64) -> (f64, f64, f64)` (`(c, s, r)` overflow-safe LAPACK `dlartg`-equivalent) and `apply_givens_rows` / `apply_givens_cols`

---

## 2. BLIS / AVX2+FMA Microkernel Design (`carbon-high` Ownership)

- **Microkernel geometry (`x86_64` AVX2+FMA, 16 YMM registers):**
  - `MR = 8` (2 YMM vectors per column), `NR = 6` -> `12` YMM accumulator registers (`2 × 6`) + `2` for streaming `A` panel + `2` for broadcasting `B` panel (`16/16` YMM utilization, zero spills).
  - Cache-blocking parameters tuned for modern x86 L1d/L2/L3 (e.g., `MC = 96..128`, `KC = 256`, `NC = 1024..2048`), packed into `Workspace` 64B-aligned scratch panels (zero heap allocs after first call).
- **Small-matrix fast path:** For `m * n * k <= 4096` (or `min(m, n, k) <= 16`), bypass L2/L3 packing and run register-blocked direct microkernels to beat `faer` by 2×–5× on small batches (`alfars-expr`, `alfars-book`, `so-tsa`, `arborsum` leaves).
- **Dispatch slots:** Clean `simd::dispatch` module so future `aarch64` NEON (`MR = 8, NR = 4` / `MR = 4, NR = 8`) and `x86_64` AVX-512 (`MR = 16, NR = 8`) drop in without touching BLAS-2/3 callers.

---

## 3. Verification Requirements

1. **Scalar oracle parity:** Every AVX2+FMA kernel tested against its pure-safe `f64::mul_add` scalar reference across dimensions `0..67` (all `MR`/`NR` remainders), row-major / col-major / transposed / strided views, and extreme magnitudes (`1e-200`, `1e200`, subnormals).
2. **Miri gates:** `just miri` and `just miri-avx2` pass cleanly on all `unsafe` microkernel code (small-to-medium test dimensions exercising packing, full tiles, and remainder edge panels).
3. **Pure-safe build:** `just lint-no-simd` and `cargo test -p linearspan-blas --no-default-features` pass 100%.
4. **Zero-alloc:** `CountingAllocator` tests verify `0` heap allocations for `gemm_into`, `syrk_into`, `gram_xtwx_into`, `trsm_*`, and `apply_block_householder_*` with a warmed `Workspace`.
