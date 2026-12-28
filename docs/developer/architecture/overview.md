# Workspace architecture

[Developer guide](../README.md) · [Numerical decisions](numerics.md) · [Verification](../verification/benchmarks.md)

Use this overview to decide which crate owns a change, which data layouts
it must accept and how it should reuse memory. For the rationale behind
the layer boundaries, see
[ADR-001](../decisions/ADR-001-four-layer-pure-rust-architecture.md),
[ADR-002](../decisions/ADR-002-orthogonal-vml-sibling-crate.md)
(`linearspan-vml`), and
[ADR-003](../decisions/ADR-003-pure-rust-fft-sibling-crate.md)
(`linearspan-fft`).

---

## 1. Four-Layer Acyclic Topology

```mermaid
flowchart TD
    CORE["L0: linearspan-core\n(Errors, Float/Complex64, Layout, Par,\nMat/MatRef/MatMut, AlignedVec/Workspace,\nExactAccumulator, l2_norm, exact_pow2_scale)"]
    VML["L0 Sibling: linearspan-vml\n(Zero-dep < 1.0 ULP SIMD exp/expm1/ln/log1p/sqrt/pow,\nopt-in vml feature)"]
    BLAS["L1: linearspan-blas\n(BLAS-1/2/3, SYRK, GEMMT, TRSM, Householder/Givens,\nSafe Scalar Oracles + Quarantined AVX-512/AVX2/NEON)"]
    FFT["L1 Sibling: linearspan-fft\n(Pure-Rust PocketFFT Stockham/Bluestein/Bailey,\nFFT/RFFT/DCT-II/III, opt-in fft feature)"]
    DENSE["L2: linearspan-dense\n(#![forbid(unsafe_code)]\nCholesky, LU, QR, SVD, SymEig, GenSymEig,\nReal Schur, Lyapunov/Sylvester/Woodbury/Projector)"]
    SPARSE["L2: linearspan-sparse\n(#![forbid(unsafe_code)]\nCSR/CSC, SpMV/SpMM, Jacobi-PCG,\nAMD, Sparse Cholesky, SelInv, Banded SPD)"]
    FACADE["L3: linearspan\n(#![forbid(unsafe_code)] Umbrella Facade)"]
    BENCH["L3 Dev: linearspan-bench\n(unpublished, external comparisons)"]

    CORE --> BLAS
    CORE --> FFT
    CORE --> DENSE
    BLAS --> DENSE
    CORE --> SPARSE
    BLAS --> SPARSE
    CORE --> FACADE
    VML -.-> FACADE
    BLAS --> FACADE
    FFT -.-> FACADE
    DENSE --> FACADE
    SPARSE --> FACADE
    FACADE --> BENCH
```

Arrows point from a dependency to its consumer (dashed arrows indicate
default-OFF opt-in features on the umbrella crate). The facade enables
the solver, FFT, and VML crates independently.

### Workspace invariants

1. **Monotonic acyclicity:** Dependencies flow strictly downward (`L3 -> L2 -> L1 -> L0`).
2. **Independent siblings:** `linearspan-core` and `linearspan-vml` (L0), `linearspan-blas` and `linearspan-fft` (L1), and `linearspan-dense` and `linearspan-sparse` (L2) never depend on their siblings, so applications can select each capability independently.
3. **Zero external compute engines.** All seven publishable crates use no third-party linear algebra, FFT, or math backend. [Policy](../../../tools/policy/policy.toml) excludes comparison libraries from their direct and transitive dependencies.
4. **`unsafe` quarantine.** `linearspan-dense`, `linearspan-sparse`, `linearspan`, and `linearspan-bench` permanently enforce `#![forbid(unsafe_code)]`. Only explicitly allowlisted low-level files in `linearspan-core` (64B aligned storage), `linearspan-vml`, `linearspan-blas`, and `linearspan-fft` (SIMD microkernels) may contain `unsafe`.

Only the unpublished benchmark crate can select the optional
`ndarray-linalg` backend. Its OpenBLAS build tools use `option-ext`
and `webpki-roots`. [cargo-deny](../../../deny.toml) allows the two
licenses for specific package versions. [The policy check](../../../tools/policy/check_policy.py)
rejects those packages anywhere in the publishable graph, including build,
development and platform-specific dependencies with all features enabled.
Review these exceptions when versions change. Eigen and CHOLMOD run in a
[separate executable](../verification/benchmarks.md#native-benchmark-suites).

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

## 4. Responsibilities of the library and its callers

LinearSpan owns storage, numerical validation, factorizations and kernels.
Applications decide how to interpret missing data, select a rank tolerance,
schedule their own work and translate library errors. Model fitting, solver
memory admission and application-specific constraints belong to those
applications. Validate integration in the consuming project. The
[release checks](../release-readiness.md) cover the library.

## 5. Detailed Specifications

- [Core Crate Specification (`linearspan-core`)](../specifications/core.md)
- [BLAS & SIMD Specification (`linearspan-blas`)](../specifications/blas.md)
- [Dense Solver Specification (`linearspan-dense`)](../specifications/dense.md)
- [Sparse & Banded Specification (`linearspan-sparse`)](../specifications/sparse.md)
