# Specification: `linearspan-sparse` (Layer 2 — Independent Sibling)

- **Layer:** L2 (depends strictly on `linearspan-core` and `linearspan-blas`; independent of `linearspan-dense`; `no_build_rs`).
- **Safety:** Permanently **`#![forbid(unsafe_code)]`**.

---

## 1. Caller-First API Surface

### 1.1 Relative-Offset CSR & CSC Views and Owned Containers (`csr.rs`, `csc.rs`)
- **`CsrView<'a, T: Float>` & `CsrMat<T: Float>`:**
  - `indptr: &[usize]` interpreted **relative to `indptr[0]`**, enabling $O(1)$ zero-copy `slice_rows(row_range)` directly matching `arborsum-core/src/dataset/views.rs::CsrView`!
  - Strictly increasing `indices: &[u32]` (or `usize` adapter), `values: &[T]`, implicit `0.0`, binary-search `get` / `get_or_zero`.
- **`CscView<'a, T: Float>` & `CscMat<f64>`:**
  - `CscMat::from_triplets(nrows, ncols, triplets: &[(usize, usize, f64)])` with deterministic duplicate summing, upfront bounds & finite validation.
  - Accessors: `nrows`, `ncols`, `nnz`, `get`, `col_ptr`, `row_idx`, `values`, `to_dense`.
  - Direct replacement for `so-linalg/src/sparse.rs::SparseCsc` (eliminating `faer::sparse`).

### 1.2 Sparse Matrix Products (`spmv.rs`)
- `spmv_into` / `spmv` ($y = A x$) and `spmv_t_into` ($y = A^\top x$) for both `CsrView`/`CsrMat` and `CscView`/`CscMat`.
- `spmm_into` ($C = A B$ for dense `MatRef`/`MatMut`) supporting future `arborsum` `gblinear` / multi-output CSR scoring.

### 1.3 Iterative Sparse SPD Solver (`pcg.rs`)
- `solve_spd_cg` / `solve_spd_cg_into` (Jacobi-preconditioned Conjugate Gradient over `CscView`/`CscMat`, zero heap allocation inside iteration loop via `Workspace`, relative residual stopping $\|b - Ax\|_2 \le \text{tol} \cdot \|b\|_2$, non-positive curvature $p^\top A p \le 0$ detection returning `Error::NotPositiveDefinite`).
- Replaces `so-linalg/src/sparse.rs::SparseCsc::solve_spd_cg`.

### 1.4 AMD Fill-Reducing Ordering (`amd.rs`, `carbon-high`)
- Pure-Rust Approximate Minimum Degree (Amestoy–Davis–Duff 1996/2004) ordering over symmetric sparsity patterns:
  - `amd_order(n: usize, col_ptr: &[usize], row_idx: &[usize]) -> Result<AmdOrder>` returning permutation `perm`, inverse permutation `inv_perm`, and symbolic fill estimate `estimated_lnz` (exact elimination-tree column counts via Gilbert–Ng–Peyton / Davis CSparse `ereach`!).
- **Dual concrete callers:**
  1. Fill-reducing ordering for `SimplicialCholesky` (replaces `faer::sparse` AMD),
  2. Pre-allocation KKT fill-bound verification in `alfars-book/src/controls.rs` (eliminates external `amd = "=0.2.2"` dependency!).

### 1.5 Simplicial Sparse Cholesky (`cholesky.rs`, `carbon-high`)
- Left-looking / up-looking simplicial sparse $P A P^\top = L L^\top$ (Davis *Direct Methods for Sparse Linear Systems*):
  - Symbolic phase: elimination tree (`etree`), exact column counts (`counts`), symbolic `L` pattern.
  - Numeric phase: up-looking sparse triangular solve (`spsolve` via topological DFS reach) computing columns of $L$ into pre-allocated CSC storage, rejecting non-positive pivots with `Error::NotPositiveDefinite`.
  - Reusable factor (`SparseCholesky::factor` -> `solve` / `solve_into` / `log_det`), accessing strictly the lower triangle (`row >= col`).
- Replaces `so-linalg/src/sparse.rs::SparseCsc::solve_spd_cholesky` (eliminating `faer/sparse-linalg`).

### 1.6 Banded SPD Cholesky & Takahashi Inverse Trace (`banded.rs`)
- `solve_banded_spd(lower_bands: &[&[f64]], b: &[f64]) -> Result<Vec<f64>>` (plus `BandedCholesky` reusable factor & `*_into` zero-alloc variant):
  - Exact $O(n b^2)$ time and $O(n b)$ memory accepting both compact (`n - k`) and SciPy/LAPACK padded (`n`) lower bands.
  - Replaces `so-linalg/src/sparse.rs::solve_banded_spd` (HP filter $n = 100{,}000, b = 2$ in `so-tsa`, Reinsch smoothing splines in `so-reg`).
- `banded_spd_trace_ainv_b(factor: &BandedCholesky, b_lower_bands: &[&[f64]]) -> Result<f64>`:
  - Takahashi (1973) exact $O(n b^2)$ banded inverse recursion computing diagonal and band entries of $A^{-1}$ and $\operatorname{tr}(A^{-1} B)$ without forming $A^{-1}$.
  - Replaces handwritten `banded_pentadiag_trace_ainv_b` in `so-reg/src/nonparametric.rs`.

---

## 2. Verification & Accuracy Gates

- `SparseCholesky` and `solve_spd_cg` verified against dense `Cholesky` and SciPy (`scipy.sparse.linalg.spsolve` / CHOLMOD reference) on banded, 2D-grid Laplacian, block-arrow, and random diagonally-dominant SPD sparse graphs (`<= 1e-12` direct, `<= 1e-10` PCG).
- `amd_order` fill-in (`nnz(L)`) verified strictly better than natural ordering on 2D grid Laplacians and arrow graphs, and consistent with `alfars-book` KKT fill bounds.
- `solve_banded_spd` and `banded_spd_trace_ainv_b` verified against exact dense `Cholesky::inverse` on $b \in \{1, 2, 3, 5\}$ (`<= 1e-11`), plus $n = 100{,}000$ HP-filter scale test.
- `CsrView::slice_rows` zero-copy relative-`indptr` invariants verified identically to `arborsum-core`.
