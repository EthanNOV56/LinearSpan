# LinearSpan MVP Swarm Execution Plan

> **Release scope update (2026-12-18).** The [0.1.0 release criteria](release-readiness.md)
> supersede the publication prerequisites in Waves 5–8 below. Verify caller coverage,
> performance, numerical accuracy, API quality, documentation and packaging in LinearSpan.
> Downstream migrations and their CI are independently scheduled after release.

This document is the executable dispatch blueprint for transitioning LinearSpan into
`/swarm` development. It partitions MVP delivery into **8 vertical waves (Wave 0 – Wave 7)**
with explicit **`inherit` vs. `carbon-high`** model routing, disjoint crate/file ownership,
and mechanical verification gates.

---

## 1. Model Routing & Ownership Rules

- **`carbon-high` (hard numerical/algorithmic derivation, SIMD microkernels & adversarial audits):**
  - BLIS L1/L2/L3 packing + `x86_64` AVX2+FMA GEMM/SYRK/TRSM microkernels (`linearspan-blas`)
  - Column-pivoted rank-revealing QR + Drmač norm downdate + extreme-scale equilibration (`linearspan-dense`)
  - Cuppen Divide-and-Conquer SymEig + Gu–Eisenstat orthogonal reconstruction (`linearspan-dense`)
  - Divide-and-Conquer Bidiagonal SVD (`linearspan-dense`)
  - Householder Hessenberg + Francis double-shift Real Schur (`linearspan-dense`)
  - AMD fill-reducing ordering + simplicial sparse Cholesky (`linearspan-sparse`)
  - Adversarial numerical audits & Miri UB sign-off
- **`inherit` (core containers/views, BLAS-1/2, scalar references, foundational solvers, benches, oracles, downstream migrations):**
  - `linearspan-core` implementation
  - `linearspan-blas` scalar references, BLAS-1/2, Householder/Givens helpers
  - `linearspan-dense` Cholesky, LU, Wave-1 QR/SVD/SymEig plumbing, GenSymEig, matrix equations
  - `linearspan-sparse` CSR/CSC views & owned containers, SpMV/SpMM, Jacobi-PCG, Banded SPD + Takahashi trace
  - `linearspan` umbrella re-exports, `linearspan-bench`, Python/SciPy/NIST oracle harness
  - Downstream repository migrations (`arborsum`, `statoxide`, `alfa.rs`)
- **Disjoint ownership rule:** Never assign two concurrent workers to the same crate or manifest. Never run concurrent `cargo` builds against the same `target/` directory unless workers use `workspace: "share"` (isolated working copy).

---

## 2. Staged Wave Breakdown

### Wave 0 — Core Foundation (`linearspan-core`)
- **Workers:**
  - `core-views` (`inherit`): `mat.rs` (`MatRef`, `MatMut`, dual-layout `Mat`), `vec.rs` (`ColRef`, `ColMut`, `Col`), `validate.rs`, `exact.rs` (`two_sum`, `dd_add_with_err`, `neumaier_sum`, 2176-bit `ExactAccumulator`), optional `serde` & `rayon` (`ParallelExecutor`, outer-Rayon guard, FLOP thresholds).
  - `core-arena` (`carbon-high` or `inherit` + `carbon-high` Miri audit): `arena/aligned_vec.rs` (registered in `tools/policy.toml [unsafe_audit.allowed_files]`) and `arena/workspace.rs` (64B-aligned zero-alloc bump `Workspace`).
- **Exit Gate:** `just ci`, `just miri`, `CountingAllocator == 0` arena test, `serde` + `rayon` feature matrix checks (`--no-default-features`, `--all-features`).

### Wave 1 — BLAS-1/2/3 & Quarantined AVX2+FMA Microkernels (`linearspan-blas`)
- **Workers (sequential or disjoint submodules):**
  - `blas-scalar` (`inherit`): Complete pure-safe scalar reference BLAS-1/2/3 (`dot`, `dot_f32`, `axpy`, `scal`, `widen_f32_to_f64`, `transpose_tile_col_to_row`, `gemv`, `symv`, `quad_form`, `ger`, all-direction `trsv`/`trsm`, `gemm`, `syrk`, `syrk_plus_diag`, fused `gram_xtwx`, `symmetrize`, `trace`), plus `householder.rs` and `givens.rs`.
  - `blas-simd` (`carbon-high`): BLIS L1/L2/L3 packing + `x86_64` AVX2+FMA `8×6` GEMM / SYRK / fused `gram_xtwx` / TRSM / small-matrix direct microkernels (`src/simd/x86_avx2.rs` registered in `tools/policy.toml`), runtime dispatch, `mul_add` scalar differential parity across remainders `0..67`.
- **Exit Gate:** `just ci`, `just lint-no-simd`, `just miri`, `just miri-avx2`, `CountingAllocator == 0` on `gemm_into`/`syrk_into`/`gram_xtwx_into`.

### Wave 2 — L2 Siblings in Parallel: Dense Wave 1 (`linearspan-dense`) ∥ Sparse Complete (`linearspan-sparse`)
Because `linearspan-dense` and `linearspan-sparse` are independent L2 siblings, they execute in **full parallel**!
- **Branch A (`linearspan-dense` — Wave 1 correctness baseline):**
  - `dense-basic` (`inherit`): `cholesky.rs` (`Cholesky`, `EquilibratedCholesky`, `solve_upper_t`), `lu.rs` (`Lu`, `EquilibratedLu`, `slogdet`), `matrix_eq.rs` (`kronecker`, `khatri_rao`, `solve_discrete_lyapunov`, `solve_discrete_sylvester`, `woodbury_update`), `qr_small.rs` (`SmallQr`, `orthonormal_basis`, `weighted_mgs_project`, `GivensQrState`).
  - `dense-qr-eig` (`carbon-high`): `qr.rs` (`ColPivQr` blocked fast-path + Drmač norm-downdate pivoted QR, `hat_diag`, `xtx_pinv`, `r_inv_transpose`, multi-RHS contrast projection), Wave-1 `symeig.rs` (equilibrated blocked tridiagonalization + Wilkinson implicit QR + SPD fast-path `nearest_psd` + `GenSymEig`), Wave-1 `svd.rs` (equilibrated tall-skinny QR-preconditioned bidiagonalization + Demmel–Kahan zero-shift QR), and `schur.rs` (Householder Hessenberg + Francis double-shift Real Schur).
- **Branch B (`linearspan-sparse` — Complete MVP):**
  - `sparse-basic` (`inherit`): `csr.rs` (relative-`indptr` `CsrView`/`CsrMat`), `csc.rs` (`CscView`/`CscMat`), `spmv.rs` (`spmv`/`spmm`), `pcg.rs` (zero-alloc Jacobi-PCG), `banded.rs` (`solve_banded_spd`, `BandedCholesky`, Takahashi `banded_spd_trace_ainv_b`).
  - `sparse-direct` (`carbon-high`): `amd.rs` (Amestoy–Davis–Duff AMD ordering + exact elimination-tree column counts) and `cholesky.rs` (up-looking simplicial sparse Cholesky).
- **Exit Gate:** `just ci` (`#![forbid(unsafe_code)]` verified on both L2 crates), SciPy/LAPACK & NIST StRD oracle tests pass across all dense & sparse solvers.

### Wave 3 — High-Performance Divide-and-Conquer Upgrade (`linearspan-dense`, `carbon-high`)
- **Workers:**
  - `dc-symeig` (`carbon-high`): Cuppen Divide-and-Conquer tridiagonal eigensolver (`dlaed4` secular root-finder, deflation, Gu–Eisenstat Löwner orthogonal reconstruction) gated at `n >= 128`, differentially tested against Wave-1 Wilkinson QR and SciPy `eigh`.
  - `dc-svd` (`carbon-high`): Divide-and-Conquer bidiagonal SVD (`dlasd4` secular equation, deflation, orthogonal singular vectors) gated at `min(m, n) >= 128`, differentially tested against Wave-1 Golub–Kahan QR and SciPy `svd`.
- **Exit Gate:** Clustered/repeated-eigenvalue adversarial suite passes (`||U^T U - I||_F <= 1e-13`, `||A - U S V^T||_F / ||A||_F <= 1e-13`), zero regression on NIST StRD & extreme scales (`1e-300..1e200`).

### Wave 4 — Umbrella Facade, Benchmark & External Oracle Harness (`linearspan` + `linearspan-bench`)
- **Workers:**
  - `facade-oracle` (`inherit`): Wire clean explicit re-exports in `crates/linearspan/src/lib.rs`, build comprehensive SciPy/LAPACK + NIST StRD oracle suite, and populate `linearspan-bench` comparing against `faer 0.23` across all four workload regimes:
    1. Small-batch zero-alloc (`20×5` QR × 10k, `32×32` & `128×128` Cholesky/SymEig) — target **1.5×–3× faster** than `so-linalg`/`faer`, `0` allocs;
    2. Tall-skinny & row-major native (`50,000×20` `gram_xtx`/`gram_xtwx`/QR, `252×1000` row-major SYRK) — target **1.1×–2× faster** than `so-linalg`/`faer`;
    3. Medium-large dense (`N = 512..1024` GEMM, Cholesky, LU, QR, D&C SymEig, D&C SVD) — target **85%–105%+ of `faer 0.23`**;
    4. Sparse & banded (`n = 100,000, b = 2` HP filter, 2D Laplacian AMD+Cholesky & PCG).
  - `perf-audit` (`carbon-high`): Investigate any hot-path shortfall with `perf stat` / flamegraphs and tune BLIS blocking/microkernels or D&C thresholds until targets are met.
- **Exit Gate:** Measured `--release` benchmark report recorded in `docs/`, `just ci`, `just miri`, `just miri-avx2`, `just publish-check`.

### Wave 5 — Downstream Migration A: `arborsum` (Dedicated Branch `feat/linearspan`)
- **Worker:** `migrate-arborsum` (`inherit`)
- **Scope:** Adopt `linearspan-core` (+ `linearspan-blas` with `default-features = true`, `rayon` OFF, `serde` OFF) inside `arborsum-core`:
  - Unify `RowMajorView`/`ColMajorView`/`CsrView`, `AlignedVec`, blocked tile transpose (`predict.rs` & `routing.rs` deduplication), and small-vector ops; keep zero external transitive deps, MSRV `1.88`, `CountingAllocator == 0`, `1T == NT` determinism, and Miri gates intact.
- **Exit Gate:** `arborsum` `just ci`, `just msrv`, `just miri`, `just miri-avx2`, and `zero_alloc*` suites all pass.

### Wave 6 — Downstream Migration B: `statoxide` / `so-dev` (Dedicated Branch `feat/linearspan`)
- **Worker:** `migrate-statoxide` (`inherit`, `carbon-high` audit on numerical edge cases)
- **Scope:**
  - Replace `faer` with `linearspan` (enabling `rayon` & `serde` features) exclusively inside `so-linalg`; update `tools/policy.toml` (`linearspan = ["so-linalg"]`, remove `faer`).
  - Keep `HdfeSpec`, `group_sum_*`, `accurate_mean*`, and `SoError` adapter in `so-linalg` (delegating `ExactAccumulator`/`two_sum`/`neumaier_sum`/`l2_norm` to `linearspan-core`).
  - Deduplicate handwritten domain linalg across `so-*`: `mat_mul*`, `mat_vec_mul*`, `solve_upper_from_lower_t`, `exact_pow2_scale` (15 files), `EquilibratedCholesky`/`Qr`/`Lu`, `GenSymEig`, `real_matrix_eigenvalues` (`so-tsa`), `banded_pentadiag_trace_ainv_b` (`so-reg`), and `serde_mat` (6+ crates).
- **Exit Gate:** Zero `faer` in `so-dev/Cargo.lock`; `so-dev` `just check`, `just test-rust`, `just test-py`, and all 607 live Python/R/NIST `just oracle` tests pass.

### Wave 7 — Downstream Migration C: `alfa.rs` (Dedicated Branch `feat/linearspan`) & `0.1.0` Release
- **Worker:** `migrate-alfars` (`inherit`)
- **Scope:**
  - Migrate `alfars-risk` (native row-major SYRK, equilibrated `SymEig` with Cholesky SPD fast path, thin `SVD`, `LowRankCovariance` GEMV), `alfars-book` (`erc.rs` zero-alloc `Cholesky`, `controls.rs` fill-bound using `linearspan-sparse::amd` dropping external `amd`), `alfars-strat` (`GramStats` + `so-*`), and `alfars-expr` (`SmallQr` + `weighted_mgs_project`, optionally replacing `ndarray::Array2` container with row-major `Mat<f64>`). Keep `clarabel` conic IPM solver.
- **Exit Gate:**
  - Zero transitive `faer` in `alfa.rs/Cargo.lock`; `alfa.rs` `just check`, `just test`, and `py-alfars` oracle suites (`1e-12` cov/NAV, `1e-9` style/QP, `audit_truncation tol=0.0`, `1T == 4T`) all pass.

### Wave 8 — Pre-Release API Ergonomics, Docs & crates.io/GitHub Polish Gate
- **Worker:** `docs-api-polish` (`inherit`, audited by `verifier`)
- **Scope (mandatory before any GitHub push or `0.1.0` crates.io publish):**
  - **API ergonomics pass (informed by all 3 downstream migrations):** Audit every `pub` signature against Rust API Guidelines — consistent naming & argument order, ergonomic view conversions (`Mat` -> `MatRef`/`MatMut`, `Col` -> `&[T]`), `#[must_use]`, `Debug`/`Display` quality on `Error` variants, clean `linearspan` umbrella re-exports/prelude, removal of any friction or zero-caller `pub` symbols exposed during Waves 5–7.
  - **Rustdoc & runnable doctests:** Complete crate-level, module-level, and public-item documentation (`# Arguments`, `# Errors`, `# Examples`, `# Safety`, complexity, numerical guarantees, determinism/alloc contracts) across all 5 publishable crates, verified with `RUSTDOCFLAGS="-D warnings" cargo doc --all-features --no-deps` and `cargo test --doc`.
  - **GitHub & crates.io presentation:** Polish root `README.md`, per-crate `README.md`, `CHANGELOG.md`, `LICENSE-MIT` / `LICENSE-APACHE`, measured benchmark & NIST/SciPy accuracy tables, feature-flag guide, and `Cargo.toml` packaging metadata (`description`, `keywords`, `categories`, `repository`, `documentation`).
  - **Release dry-run & closeout:**
    - Full `just ci`, `just lint-no-simd`, `just miri`, `just miri-avx2`, `just publish-check` (topological dry-run for all 5 publishable crates), and OSS-clean audit.
    - Publish `linearspan-core`, `linearspan-blas`, `linearspan-dense`, `linearspan-sparse`, `linearspan` `0.1.0` to crates.io in topological order.
    - Switch all three downstream migration branches from temporary local overrides to published `0.1.0` crates.io dependencies (`deny.toml` clean, OSS-clean) and verify final green CI on all four repositories.
