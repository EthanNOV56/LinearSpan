# LinearSpan Architecture Overview

This document describes the architecture, memory model, execution contracts, and ecosystem
boundaries of **LinearSpan** (`linearspan`), designed to serve as the unified pure-Rust linear
algebra foundation for `arborsum`, `statoxide` (`so-dev`), and `alfa.rs`, as well as general
numerical Rust applications.

For the rationale behind every architectural choice, see
[ADR-001](developer/decisions/ADR-001-four-layer-pure-rust-architecture.md).

---

## 1. Four-Layer Acyclic Topology

```mermaid
flowchart TD
    CORE["L0: linearspan-core\n(Errors, Float/Complex64, Layout, Par,\nMat/MatRef/MatMut, AlignedVec/Workspace,\nExactAccumulator, l2_norm, exact_pow2_scale)"]
    BLAS["L1: linearspan-blas\n(BLAS-1/2/3, SYRK, TRSM, Householder/Givens,\nSafe Scalar Oracles + Quarantined AVX2/FMA)"]
    DENSE["L2: linearspan-dense\n(#![forbid(unsafe_code)]\nCholesky, LU, QR, SVD, SymEig, GenSymEig,\nReal Schur, Lyapunov/Sylvester/Woodbury/Kron)"]
    SPARSE["L2: linearspan-sparse\n(#![forbid(unsafe_code)]\nCSR/CSC, SpMV/SpMM, Jacobi-PCG,\nAMD, Sparse Cholesky, Banded SPD + Takahashi)"]
    FACADE["L3: linearspan\n(#![forbid(unsafe_code)] Umbrella Facade)"]
    BENCH["L3 Dev: linearspan-bench\n(publish = false; vs faer/SciPy/NIST)"]

    CORE --> BLAS
    CORE --> DENSE
    BLAS --> DENSE
    CORE --> SPARSE
    BLAS --> SPARSE
    CORE --> FACADE
    BLAS --> FACADE
    DENSE --> FACADE
    SPARSE --> FACADE
    FACADE --> BENCH
```

### Invariants Locked in `tools/policy.toml`

1. **Monotonic acyclicity:** Dependencies flow strictly downward (`L3 -> L2 -> L1 -> L0`).
2. **Independent L2 siblings:** `linearspan-dense` and `linearspan-sparse` never depend on each other, enabling clean Swarm parallel development and minimal feature-gated builds.
3. **Zero external compute engines:** Publishable crates never depend on `faer`, `nalgebra`, `ndarray`, `blas-src`, `lapack-src`, `openblas-src`, or `num-complex`.
4. **`unsafe` quarantine:** `linearspan-dense`, `linearspan-sparse`, `linearspan`, and `linearspan-bench` permanently enforce `#![forbid(unsafe_code)]`. Only explicitly allowlisted low-level files in `linearspan-core` (64B aligned storage) and `linearspan-blas` (SIMD microkernels) may contain `unsafe`.

---

## 2. Data Model & Dual-Layout Memory Architecture

### 2.1 Zero-Copy Strided Views (`MatRef<'a, T>` / `MatMut<'a, T>`)

Downstream workloads span both storage conventions:
- `statoxide` (and companion `r-statoxide`) predominantly operate on column-major matrices and zero-copy R/Arrow buffers, plus row-major NumPy inputs.
- `alfa.rs` operates 99% on flat row-major `&[f64]` / `Vec<f64>` covariance, low-rank factor `(K, N)`, and market panel `(T, N)` buffers.
- `arborsum` requires zero-copy borrowing of contiguous row-major, strided column-major (`col_stride >= nrows` with `row_offset`), and relative-offset CSR views over `f32` and `f64`.

To unify all three without type-level layout monomorphization bloat:
- `MatRef<'a, T: Float>` and `MatMut<'a, T: Float>` carry `(ptr/slice, nrows, ncols, row_stride, col_stride)` and implement `Send + Sync` (for `MatRef`; `Send` for `MatMut` when `T: Send`).
- Transposes (`.transpose()`), submatrices (`.submatrix(...)`, `.subrows(...)`, `.subcols(...)`), rows, and columns are strictly $O(1)$ zero-copy stride re-interpretations.
- Every BLAS/decomposition kernel checks `row_stride == 1` vs `col_stride == 1` once at entry ($O(1)$ dispatch) and routes directly to unit-stride SIMD paths, eliminating `mat_from_row_major` / `mat_to_row_major` transpose-copy churn.

### 2.2 Dual-Layout Owned `Mat<T: Float>`

- Single non-layout-generic type `Mat<T>` supporting both `Layout::ColMajor` (default, 64B-aligned padded stride for optimal LAPACK-style factorizations) and `Layout::RowMajor` (supports $O(1)$ zero-copy adoption `from_row_major_vec` and extraction `into_vec` for `alfa.rs`, NumPy, and `alfars-expr` panels).
- Optional `serde` feature (default OFF) serializes/deserializes `Mat<f64>` with shape and finite validation, eliminating duplicated `serde_mat` adapters across `statoxide`.

### 2.3 Scalar Type Scope

- Views and owned containers parameterize over a sealed `Float` trait (`f64` and `f32`).
- MVP BLAS-3 and decompositions treat `f64` as first-class; `f32` receives zero-copy views, exact widening (`f32 -> f64`), and BLAS-1/2 primitives in MVP.
- Real nonsymmetric eigendecomposition (Real Schur / Francis QR) returns zero-dependency `Complex64 { re, im }` pairs without introducing `num-complex` or complex matrix generics.

---

## 3. Execution, Determinism & Zero-Allocation Contracts

### 3.1 Parallelism (`Par` + Optional `rayon` + Pluggable `Executor`)

- `Par::Seq` is the default, zero-overhead, strictly deterministic execution mode.
- Optional `rayon` feature (**off by default**) powers `Par::Auto` and `Par::Threads(n)` with:
  - Automatic outer-Rayon detection (`rayon::current_thread_index().is_some()`) forcing `Par::Seq` to prevent nested pool oversubscription.
  - `u128`-overflow-safe FLOP thresholds (`auto_gemm_par`, `auto_factor_par`).
- A minimal pluggable `ParallelExecutor` hook lets `arborsum` bridge its custom L3-coherent spin-then-park `ThreadPool` without depending on `rayon`.
- All parallel reductions use fixed block-tree ordering to preserve `0`-ULP `1T == NT` determinism.

### 3.2 Dual-Layer Zero-Allocation API

Every non-trivial BLAS-2/3 and decomposition routine exposes:
1. **Ergonomic allocating API:** e.g., `Cholesky::factor(a)?`, `chol.solve(b)?`, `gemm(a, b)?`.
2. **Zero-allocation reusable `Workspace` API:** e.g., `Cholesky::factor_in_place(a_mut, &mut ws)?`, `chol.solve_into(b, out, &mut ws)?`, `gemm_into(c_mut, a, b, &mut ws)?`. `Workspace` is a 64B-aligned linear bump arena that grows once to high-water mark and performs strictly `0` heap allocations inside hot loops (verified via `CountingAllocator` tests).

---

## 4. Ecosystem Responsibility Boundary

| Capability Class | Owner | Rationale |
| :--- | :--- | :--- |
| Views, dual-layout `Mat`, `AlignedVec`/`Workspace`, `ExactAccumulator`, `two_sum`, `neumaier_sum`, `l2_norm`, `exact_pow2_scale` | `linearspan-core` | Shared foundational primitives across all 3 downstream repos |
| BLAS-1/2/3, layout-aware SYRK/Gram, all-direction TRSV/TRSM (`L`/`L^T`/`U`/`U^T`), Householder/Givens, AVX2+FMA microkernels | `linearspan-blas` | Eliminates duplicated naive loops across `so-dev` & `alfa.rs` |
| Cholesky, LU, Blocked/ColPiv/Small/Givens QR, Wave-1 QR + Wave-2 Cuppen D&C SVD/SymEig, GenSymEig, Real Schur, Lyapunov/Sylvester/Woodbury/Kron/Khatri-Rao | `linearspan-dense` | Pure mathematical linear algebra replacing `faer` & handwritten solvers |
| Relative-offset CSR/CSC, SpMV/SpMM, Jacobi-PCG, AMD ordering, Simplicial Sparse Cholesky, Banded SPD + Takahashi trace | `linearspan-sparse` | Replaces `faer::sparse`, unifies `arborsum` CSR & `alfars-book` AMD checks |
| HDFE fixed-effects absorption, `group_sum_rows`, `accurate_mean`, `SoError` mapping | `so-linalg` (`statoxide`) | Statistical/econometric domain semantics built atop `linearspan` |
| Conic IPM QP solver (`clarabel`), box-simplex projection, Barra/Ledoit-Wolf risk models | `alfars-book` / `alfars-risk` (`alfa.rs`) | Financial optimization & risk domain logic built atop `linearspan` |
| Quantized histogram tables, GBDT/Forest/SHAP engines, custom L3 `ThreadPool` | `arborsum` | Tree-ensemble domain logic built atop `linearspan-core` / `linearspan-blas` |

---

## 5. Detailed Specifications

- [Core Crate Specification (`linearspan-core`)](developer/specifications/core.md)
- [BLAS & SIMD Specification (`linearspan-blas`)](developer/specifications/blas.md)
- [Dense Solver Specification (`linearspan-dense`)](developer/specifications/dense.md)
- [Sparse & Banded Specification (`linearspan-sparse`)](developer/specifications/sparse.md)
- [MVP Swarm Execution Plan](developer/swarm-mvp-plan.md)
