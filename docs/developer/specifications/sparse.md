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
- **`CscView<'a, T: Float>` & `CscMat` (owned `f64`):**
  - `CscMat::from_triplets(nrows, ncols, triplets: &[(usize, usize, f64)])` with deterministic duplicate summing, upfront bounds & finite validation.
  - `CscMat::from_symmetric_block_2x2_upper(a_upper: CscView<'_, f64>, b: CscView<'_, f64>, c_upper: Option<CscView<'_, f64>>) -> Result<Self>` builds the upper-triangular $(n + m) \times (n + m)$ CSC block matrix `[[A_upper, B^T], [0, C_upper]]` of the symmetric `2 × 2` block matrix `[[A, B^T], [B, C]]` (`c_upper = None` represents a zero lower-right block), preserving finite numeric values from all blocks with strictly increasing duplicate-free row indices in every column. Fails closed on non-square `a_upper`, `b.ncols() != n`, mismatched `c_upper` shape, lower-triangular entries in `a_upper` or `c_upper` (`row > col`), non-finite values, and `usize` dimension/nnz overflow, while supporting empty blocks, `n == 0`, `m == 0`, and zero-nnz columns. Directly feeds `amd_order_csc` and `strict_lnz_for_order` with identical permutations and fill-in counts to full symmetric triplet assembly (caller contract for `alfars-book/src/controls.rs`).
  - Expose `nrows`, `ncols`, `nnz`, `get`, `col_ptr`, `row_idx`, `values`, `into_parts` (O(1) zero-copy ownership transfer returning `(nrows, ncols, col_ptr, row_idx, values)` matching `CscMat::new`), `to_dense_col_major` and `to_dense_row_major`. CSC column pointers start at zero.
  - Target caller contract for `so-linalg/src/sparse.rs::SparseCsc`.

### 1.2 Sparse Matrix Products (`spmv.rs`)
- `spmv_csr` and `spmv_csc` compute $y = A x$ from views. Use their `_into` variants for reusable outputs and `spmv_t_csr_into` or `spmv_t_csc_into` for $y = A^\top x$.
- For multi-output scoring in `arborsum`, `spmm_csr_view_into` computes $C = A B$ with independent dense `MatRef`/`MatMut` layouts. `spmm_csr_into` accepts packed row-major slices. Both reject invalid input before writing and allocate no memory on success.

### 1.3 Iterative Sparse SPD Solver (`pcg.rs`)
- `CscMat::solve_spd_cg` and `solve_spd_cg_into` use Jacobi-preconditioned Conjugate Gradient with both triangles stored. Require zero heap allocations inside the iteration loop, true relative residual stopping $\|b - Ax\|_2 \le \text{tol} \cdot \|b\|_2$ and `Error::NotPositiveDefinite` for $p^\top A p \le 0$. Use a shared `Workspace`, optionally sized by `pcg_workspace_bytes(n)`. If unscaling rounds the result, verify the residual of that stored result before reporting convergence.
- Matrix-free SPD Conjugate Gradient (`solve_spd_cg_op_into` and `solve_spd_cg_op_unpreconditioned_into`, sized by `pcg_op_workspace_bytes(n)`): accept `apply_a` and optional `apply_precond` callbacks (`FnMut(&[f64], &mut [f64]) -> Result<()>`), perform zero heap allocations in the iteration loop with pre-sized `Workspace`, propagate callback errors and reject non-finite callback outputs (`Error::NumericalInstability`), fail closed with `Error::NotPositiveDefinite` on non-positive operator ($p^\top A p \le 0$) or preconditioner ($r^\top M^{-1} r \le 0$) curvature, verify the true residual $b - A x$ before declaring convergence, and support power-of-two RHS/guess scaling across extreme scales.
- Target caller contract for `so-linalg/src/sparse.rs::SparseCsc::solve_spd_cg`.

### 1.4 AMD Fill-Reducing Ordering (`amd.rs`)
- Pure-Rust Approximate Minimum Degree (Amestoy–Davis–Duff 1996/2004) ordering over symmetric sparsity patterns:
  - `amd_order(n: usize, col_ptr: &[usize], row_idx: &[usize]) -> Result<AmdOrder>` and `amd_order_csc(a: CscView<'_, f64>) -> Result<AmdOrder>` return permutation `perm`, inverse permutation `inv_perm`, and symbolic fill estimate `estimated_lnz` (exact elimination-tree column counts via Gilbert–Ng–Peyton / Davis CSparse `ereach`!).
  - `amd_order_with_dense_factor(n, col_ptr, row_idx, dense_factor)` and `amd_order_csc_with_dense_factor(a, dense_factor)` expose the dense-vertex deferral factor $\alpha$ with threshold $\tau_{\text{dense}} = \min(n, \max(16, \lfloor \alpha \sqrt{n} \rfloor))$ (`dense_factor == 10.0` matches `amd_order` / `amd_order_csc` bitwise; `f64::INFINITY` sets $\tau_{\text{dense}} = n$ to disable deferral; rejects `NaN` with `Error::NonFiniteInput` and `< 0.0` with `Error::InvalidInput`).
- **Fill and memory accounting.** `AmdOrder::estimated_lnz()` counts symbolic
  entries **including the diagonal** for the returned permutation. Public
  `amd_order` symmetrizes the supplied pattern. `SparseCholesky` derives its
  pattern from the lower triangle. Compare counts on equivalent graphs.
- `strict_lnz_for_order(n, col_ptr, row_idx, perm)` counts the strict triangle
  for a specified permutation, where `perm[k]` is the original vertex
  eliminated at step `k`. It validates the bijection and the CSC pattern.
  Run `just bench --oracles` to compare permutations from AMD 0.2.2
  with [explicit elimination](../../../crates/linearspan-bench/src/ordering.rs).
  Each column adds one entry per remaining neighbor. Elimination joins
  those neighbors into a clique. Keep the inverse permutation as a separate
  input because its fill can differ.
- A symbolic count determines the payload of the factor's strict triangle.
  [The storage formula](../architecture/numerics.md#symbolic-fill-belongs-to-an-ordering)
  excludes work arrays, the diagonal and permutations. A consuming solver
  manages its own memory limit.

### 1.5 Simplicial Sparse Cholesky (`cholesky.rs`)
- Up-looking simplicial sparse $P D A D P^\top = L L^\top$ with diagonal binary equilibration $D$ (Davis *Direct Methods for Sparse Linear Systems*):
  - Symbolic phase: elimination tree (`etree`), exact column counts (`counts`), symbolic `L` pattern.
  - Numeric phase: up-looking sparse triangular solve (`spsolve` via topological DFS reach) computing columns of $L$ into pre-allocated CSC storage, rejecting non-positive pivots with `Error::NotPositiveDefinite`.
  - Consecutive columns of an exact supernode share row-index suffixes. Every column retains its own CSC values, including any structural entries that evaluate to zero.
  - [`CscMat::solve_spd_cholesky`](../../../crates/linearspan-sparse/src/csc.rs) provides a one-shot solve for owned matrices.
  - Reusable factor (`SparseCholesky::factor` -> `solve` / `solve_into` / `log_det`), accessing strictly the lower triangle (`row >= col`).
- Target caller contract for `so-linalg/src/sparse.rs::SparseCsc::solve_spd_cholesky`.

### 1.6 Banded SPD Cholesky & Takahashi Inverse Trace (`banded.rs`)
- `solve_banded_spd(lower_bands: &[&[f64]], b: &[f64]) -> Result<Vec<f64>>` (plus `BandedCholesky` reusable factor & `*_into` zero-alloc variant):
  - Exact $O(n b^2)$ time and $O(n b)$ memory accepting both compact (`n - k`) and SciPy/LAPACK padded (`n`) lower bands.
  - Replaces `so-linalg/src/sparse.rs::solve_banded_spd` (HP filter $n = 100{,}000, b = 2$ in `so-tsa`, Reinsch smoothing splines in `so-reg`).
- `BandedCholesky::solve_refined_into(lower_bands, b, out, ws)` reuses a
  factor for StatOxide's HP filter. Pass the original active bands in
  compact or padded form. The caller ensures they match the factor.
  Compute the residual with compensated products and sums, using exact
  accumulation for wide exponents. Reuse two scratch vectors of length n.
  Stop on zero residual or when the infinity norm of the correction is
  at most one machine epsilon times the updated solution norm. Return
  `Error::ConvergenceFailure` after four unsuccessful corrections.
  `solve_into` and `solve_banded_spd` retain the unrefined path.
- `banded_spd_trace_ainv_b(factor: &BandedCholesky, b_lower_bands: &[&[f64]]) -> Result<f64>`:
  - Takahashi (1973) exact $O(n b^2)$ banded inverse recursion computing diagonal and band entries of $A^{-1}$ and $\operatorname{tr}(A^{-1} B)$ without forming $A^{-1}$.
  - `banded_spd_trace_ainv_b_with_workspace` reuses a square ring buffer of width one plus the larger bandwidth.
  - Replaces handwritten `banded_pentadiag_trace_ainv_b` in `so-reg/src/nonparametric.rs`.

---

## 2. Verification & Accuracy Gates

- Compare [sparse Cholesky](../../../crates/linearspan-sparse/src/cholesky.rs) with a dense reference on banded, grid, block-arrow and random SPD matrices. Check [Jacobi-PCG](../../../crates/linearspan-sparse/src/pcg.rs) against known solutions on grids and tridiagonal systems.
- For the [10 × 10 shifted grid](../../../crates/linearspan-bench/src/scipy.rs), check both the solution against [SciPy `spsolve`](../../../tools/oracles/scipy_oracles.py) and the relative residual. Require at most `1e-12` for the direct solve and `1e-10` for PCG. The [50 × 50 grid benchmark](../verification/benchmarks.md#native-benchmark-suites) separately compares the direct solve with Eigen and CHOLMOD.
- `amd_order` fill-in (`nnz(L)`) must beat natural ordering on 2D grid Laplacians and arrow graphs. Check prescribed permutations against explicit elimination on bipartite graphs, including degree ties and dense rows.
- Verify `CscMat::from_symmetric_block_2x2_upper` preserves finite numeric entries in `[[A_upper, B^T], [0, C_upper]]` for both `c_upper = None` and `c_upper = Some(...)`, produces identical `amd_order_csc` and `strict_lnz_for_order` results to manual full symmetric triplet assembly across saddle-point and coupled 2×2 block graphs, and fails closed on dimension mismatches, lower-triangular entries in `a_upper`/`c_upper`, non-finite values, and `usize` overflows.
- Check [banded solves and Takahashi traces](../../../crates/linearspan-sparse/src/banded.rs) against dense Cholesky solves and an explicit inverse at bandwidths 1, 2, 3 and 5 with tolerance `1e-11`. Check the residual and preservation of a linear trend for a 100,000-row bandwidth-2 system.
- Verify `CsrView::slice_rows` preserves the core relative-offset invariants and the numerical constructor rejects the same non-finite payloads that core storage accepts.
