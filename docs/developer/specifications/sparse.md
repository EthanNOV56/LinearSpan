# Specification: `linearspan-sparse` (Layer 2 — Independent Sibling)

- **Layer:** L2 (depends strictly on `linearspan-core` and `linearspan-blas`; independent of `linearspan-dense`; `no_build_rs`).
- **Safety:** Permanently **`#![forbid(unsafe_code)]`**.

---

## 1. Caller-First API Surface

### 1.1 Relative-Offset CSR & CSC Views and Owned Containers (`csr.rs`, `csc.rs`)
- **`CsrView<'a, T: Float>` & `CsrMat<T: Float>`:**
  - Reuse [`CsrStorage`](core.md) for structural validation and O(1) row slices with relative `indptr: &[usize]` and strictly increasing per-row `indices: &[u32]`.
  - Numerical views and owned matrices must also reject `NaN` and `±Inf` with `Error::NonFiniteInput` at the first offending value offset. Only validated finite inputs may enter sparse products. ArborSum dataset code can retain non-finite payloads in core storage.
  - `CsrView::try_from(storage)` checks only the values in an ArborSum batch. It must preserve the three borrowed buffers and their row-pointer base. Errors report the first invalid offset relative to the batch.
  - `get` uses binary search for explicit entries. `get_or_zero` supplies implicit zeros.
- **`CscView<'a, T: Float>` & `CscMat<f64>`:**
  - `CscMat::from_triplets(nrows, ncols, triplets: &[(usize, usize, f64)])` with deterministic duplicate summing, upfront bounds & finite validation.
  - Expose `nrows`, `ncols`, `nnz`, `get`, `col_ptr`, `row_idx`, `values`, `to_dense_col_major` and `to_dense_row_major`. CSC column pointers start at zero.
  - Direct replacement for `so-linalg/src/sparse.rs::SparseCsc` (eliminating `faer::sparse`).

### 1.2 Sparse Matrix Products (`spmv.rs`)
- `spmv_csr` and `spmv_csc` compute $y = A x$ from views. Use their `_into` variants for reusable outputs and `spmv_t_csr_into` or `spmv_t_csc_into` for $y = A^\top x$.
- For multi-output scoring in `arborsum`, `spmm_csr_view_into` computes $C = A B$ with independent dense `MatRef`/`MatMut` layouts. `spmm_csr_into` accepts packed row-major slices. Both reject invalid input before writing and allocate no memory on success.

### 1.3 Iterative Sparse SPD Solver (`pcg.rs`)
- `CscMat::solve_spd_cg` and `solve_spd_cg_into` use Jacobi-preconditioned Conjugate Gradient with both triangles stored. Require zero heap allocations inside the iteration loop, true relative residual stopping $\|b - Ax\|_2 \le \text{tol} \cdot \|b\|_2$ and `Error::NotPositiveDefinite` for $p^\top A p \le 0$. Use a shared `Workspace`, optionally sized by `pcg_workspace_bytes(n)`. If unscaling rounds the result, verify the residual of that stored result before reporting convergence.
- Replaces `so-linalg/src/sparse.rs::SparseCsc::solve_spd_cg`.

### 1.4 AMD Fill-Reducing Ordering (`amd.rs`, `carbon-high`)
- Pure-Rust Approximate Minimum Degree (Amestoy–Davis–Duff 1996/2004) ordering over symmetric sparsity patterns:
  - `amd_order(n: usize, col_ptr: &[usize], row_idx: &[usize]) -> Result<AmdOrder>` returning permutation `perm`, inverse permutation `inv_perm`, and symbolic fill estimate `estimated_lnz` (exact elimination-tree column counts via Gilbert–Ng–Peyton / Davis CSparse `ereach`!).
- **Fill and memory accounting.** `AmdOrder::estimated_lnz()` counts symbolic
  entries **including the diagonal** for the returned permutation. Public
  `amd_order` symmetrizes the supplied pattern. `SparseCholesky` derives its
  pattern from the lower triangle. Compare counts on equivalent graphs.
- `strict_lnz_for_order(n, col_ptr, row_idx, perm)` counts the strict triangle
  for a specified permutation, where `perm[k]` is the original vertex
  eliminated at step `k`. It validates the bijection and the CSC pattern.
  Run `just bench --bench-kkt` to compare with AMD 0.2.2 using a dense
  threshold multiplier of 1.5. [The fixtures](../../../crates/linearspan-bench/src/kkt.rs)
  simulate fill explicitly and report strict CSC payload bytes.
- **KKT memory admission in `alfars-book/src/controls.rs`.** A count for one
  permutation cannot bound fill for a different permutation. Before using
  this API for admission, reproduce the ordering actually used by Clarabel
  on the same assembled pattern, with matching settings, index widths and
  diagonal conventions. Verify the count against that ordering's symbolic
  factor and account for all required buffers with checked byte arithmetic.
  Reject overflow or unverifiable bounds. A low fill count on a synthetic
  graph alone cannot establish compatibility with `amd = "=0.2.2"`.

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
  - `banded_spd_trace_ainv_b_with_workspace` reuses a square ring buffer of width one plus the larger bandwidth.
  - Replaces handwritten `banded_pentadiag_trace_ainv_b` in `so-reg/src/nonparametric.rs`.

---

## 2. Verification & Accuracy Gates

- `SparseCholesky` and `solve_spd_cg` verified against dense `Cholesky` and SciPy (`scipy.sparse.linalg.spsolve` / CHOLMOD reference) on banded, 2D-grid Laplacian, block-arrow, and random diagonally-dominant SPD sparse graphs (`<= 1e-12` direct, `<= 1e-10` PCG).
- `amd_order` fill-in (`nnz(L)`) must beat natural ordering on 2D grid Laplacians and arrow graphs. Separately test Clarabel ordering and symbolic counts on KKT fixtures, including ties, dense rows and budget boundaries. Any underestimate blocks release.
- `solve_banded_spd` and `banded_spd_trace_ainv_b` verified against exact dense `Cholesky::inverse` on $b \in \{1, 2, 3, 5\}$ (`<= 1e-11`), plus $n = 100{,}000$ HP-filter scale test.
- Verify `CsrView::slice_rows` preserves the core relative-offset invariants and the numerical constructor rejects the same non-finite payloads that core storage accepts.
