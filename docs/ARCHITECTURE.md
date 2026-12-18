# LinearSpan Architecture Overview

This document describes the architecture, memory model, execution contracts, and ecosystem
boundaries of **LinearSpan** (`linearspan`), designed to serve as the unified pure-Rust linear
algebra foundation for `arborsum`, `statoxide` (`so-dev`), and `alfa.rs`, as well as general
numerical Rust applications.

For the rationale behind the layer boundaries, see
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
    BENCH["L3 Dev: linearspan-bench\n(unpublished, external comparisons)"]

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

Arrows point from a dependency to its consumer. The facade enables the two solver crates independently.

### Workspace invariants

1. **Monotonic acyclicity:** Dependencies flow strictly downward (`L3 -> L2 -> L1 -> L0`).
2. **Independent L2 siblings:** `linearspan-dense` and `linearspan-sparse` never depend on each other, so applications can select either solver independently.
3. **Zero external compute engines:** Publishable crates never depend on `faer`, `nalgebra`, `ndarray`, `blas-src`, `lapack-src`, `openblas-src`, or `num-complex`.
4. **`unsafe` quarantine:** `linearspan-dense`, `linearspan-sparse`, `linearspan`, and `linearspan-bench` permanently enforce `#![forbid(unsafe_code)]`. Only explicitly allowlisted low-level files in `linearspan-core` (64B aligned storage) and `linearspan-blas` (SIMD microkernels) may contain `unsafe`.

---

## 2. Data Model & Dual-Layout Memory Architecture

### 2.1 Zero-Copy Strided Views (`MatRef<'a, T>` / `MatMut<'a, T>`)

A view holds a borrowed slice, its dimensions and two strides in elements.
Element `(i, j)` is at offset `i * row_stride + j * col_stride`. For a packed
row-major matrix these strides are `(ncols, 1)`. For packed column-major
storage they are `(1, nrows)`.

Use `MatRef::from_strided_slice` for a buffer with gaps between rows or columns.
The constructor checks the accessible span. `MatMut::from_strided_slice_mut`
also checks that distinct elements cannot alias. Transposition and slicing
change only view metadata. A unit stride on one axis does not guarantee a
contiguous matrix. For example, selecting the middle columns of a row-major
matrix leaves gaps between rows. Kernels can still pack panels into scratch.

### 2.2 Dual-layout owned matrices

`Mat<T>` stores exactly `nrows * ncols` contiguous elements without padding.
`Mat::try_zeros` defaults to column-major storage. Use
`Mat::try_zeros_row_major` for row-major output. Both allocate a 64-byte
aligned buffer. Individual rows, columns and subviews can begin at other
alignments.

| Constructor | Ownership and alignment | `into_vec()` |
| --- | --- | --- |
| `from_row_major_slice`, `from_col_major_slice` | Copies into aligned storage in the specified order | Copies in storage order |
| `from_row_major_vec`, `from_col_major_vec` | Adopts the original allocation with its existing alignment | Returns the original buffer |

Optional `serde` support for `Mat<f64>` encodes `(nrows, ncols, row_major_data)`
regardless of physical layout. Both directions validate finiteness and
deserialization also checks that the shape matches the data length.

### 2.3 Scalar types and sparse layouts

- The sealed `Float` trait supports `f32` and `f64`. Both work with dense
  matrices, CSR storage and CSC views. Owned `CscMat` uses `f64`.
- CSR row pointers are relative to `indptr[0]`, so a row range can retain
  its original pointer values. CSC requires `col_ptr[0] == 0`.
- Dense matrix multiplication and solvers use `f64`. BLAS provides
  `dot_f32` with an `f64` result and `widen_f32_to_f64` for conversion.
  Real nonsymmetric eigenvalues use `Complex64 { re, im }`.

---

## 3. Execution and storage reuse

### 3.1 Parallelism

`Par::Seq` is the default policy. Without the optional `rayon` feature,
`execute_chunks` runs sequentially. With Rayon enabled, GEMM can partition
independent output regions. `Par::Auto` considers workload size and
`Par::Threads(n)` requests a chunk budget within the existing pool.
Budgets of zero or one run sequentially. Inside a Rayon worker,
`execute_chunks` also stays sequential to avoid nested parallelism.

`ParallelExecutor` defines a separate callback interface for partitioning
a range. Applications can implement it and invoke `par_for_each_chunk`
directly. BLAS and solver entry points that accept `Par` do not accept
a custom executor. When scheduling independent solves externally, use
`Par::Seq` for the inner kernels.

### 3.2 Choosing output and scratch storage

| Operation | Owned result | Caller-provided storage |
| --- | --- | --- |
| Matrix product | `blas::gemm(a, b, par)?` | `blas::gemm_into(0.0, c, 1.0, a, b, par, &mut ws)?` |
| SPD factorization | `Cholesky::factor(a)?` | `Cholesky::factor_in_place(a_mut, par, &mut ws)?` |
| Solve with an owned factor | `chol.solve(b)?` | `chol.solve_into(b, out)?` |

GEMM writes `beta * C + alpha * A * B` into a mutable matrix view.
In-place Cholesky reads the lower triangle, replaces it with the factor
and clears the strict upper triangle on success. It returns `()`. Use
`Cholesky::solve_with_factor_into` to solve with that stored factor.

A `Workspace` owns 64-byte aligned scratch memory. It can grow when an
operation needs more space. Reuse it across calls with similar shapes.
The `_into` suffix identifies a caller-provided destination. Allocation
behavior depends on the routine and available scratch capacity.

---

## 4. Ecosystem Responsibility Boundary

The table maps intended applications to the code that provides each capability.
Each application manages its own adoption. LinearSpan verifies the numerical
and performance contracts [in this workspace](developer/release-readiness.md).

| Capability Class | Owner | Rationale |
| :--- | :--- | :--- |
| Views, dual-layout `Mat`, `AlignedVec`/`Workspace`, `ExactAccumulator`, `two_sum`, `neumaier_sum`, `l2_norm`, `exact_pow2_scale` | `linearspan-core` | Shared foundational primitives across all 3 downstream repos |
| BLAS-1/2/3, layout-aware SYRK/Gram, triangular solves (`L`/`L^T`/`U`/`U^T`), Householder/Givens, AVX2+FMA microkernels | `linearspan-blas` | Eliminates duplicated naive loops across `so-dev` & `alfa.rs` |
| Cholesky, LU, column-pivoted/small/Givens QR, ThinSvd, SymEig, GenSymEig, Real Schur, Lyapunov/Sylvester/Woodbury/Kron/Khatri-Rao | `linearspan-dense` | Pure mathematical linear algebra replacing `faer` & handwritten solvers |
| Relative-offset CSR, zero-based CSC, SpMV/SpMM, Jacobi-PCG, AMD ordering, simplicial sparse Cholesky, banded SPD + Takahashi trace | `linearspan-sparse` | Finite sparse arithmetic and symbolic fill counts for the selected permutation. A different solver ordering requires its own memory bound. |
| HDFE fixed-effects absorption, `group_sum_rows`, `accurate_mean`, `SoError` mapping | `so-linalg` (`statoxide`) | Statistical/econometric domain semantics built atop `linearspan` |
| Conic IPM QP solver (`clarabel`), box-simplex projection, Barra/Ledoit-Wolf risk models | `alfars-book` / `alfars-risk` (`alfa.rs`) | Financial optimization & risk domain logic built atop `linearspan` |
| Quantized histogram tables, GBDT/Forest/SHAP engines, custom L3 `ThreadPool` | `arborsum` | Tree-ensemble domain logic built atop `linearspan-core` / `linearspan-blas` |

---

## 5. Detailed Specifications

- [Core Crate Specification (`linearspan-core`)](developer/specifications/core.md)
- [BLAS & SIMD Specification (`linearspan-blas`)](developer/specifications/blas.md)
- [Dense Solver Specification (`linearspan-dense`)](developer/specifications/dense.md)
- [Sparse & Banded Specification (`linearspan-sparse`)](developer/specifications/sparse.md)
