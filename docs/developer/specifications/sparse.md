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

### 1.7 Column Approximate Minimum Degree Ordering (`colamd.rs`)
- Pure-Rust Column Approximate Minimum Degree (Davis–Gilbert–Larimore–Ng, ACM TOMS Algorithm 836) fill-reducing column ordering for general $m \times n$ sparse CSC matrices:
  - `colamd_order(nrows, ncols, col_ptr, row_idx) -> Result<ColamdOrder>` and `colamd_order_csc<T: Float>(a: CscView<'_, T>) -> Result<ColamdOrder>` return `ColamdOrder` exposing `perm(&self) -> &[usize]`, `inv_perm(&self) -> &[usize]`, `len(&self) -> usize`, and `is_empty(&self) -> bool`, with $(A Q)_{:, k} = A_{:, \text{perm}[k]}$ and `inv_perm[perm[k]] == k`.
  - Operates directly on the bipartite row-clique quotient graph without materializing $A^\top A$, defers dense rows and columns, places empty (`nnz == 0`) columns last, and applies iterative (zero-recursion) column elimination-tree postordering.
  - `colamd_order` deterministically canonicalizes duplicate or unsorted row indices within columns and fails closed on overflow, dimension mismatch, invalid `col_ptr`, out-of-bounds `row_idx`, allocation failure, or `u32::MAX - 1` index-bound overflow.

### 1.8 Nonsymmetric Sparse LU Factorization (`lu.rs`, `lu/{symbolic,factor,panel,panel_bmod,static_refactor,solve}.rs`)
- **Reusable Symbolic Pattern & Column Ordering (`SymbolicSparseLu`):**
  - `SymbolicSparseLu::analyze(a: &CscMat)`, `analyze_view(a: CscView<'_, f64>)` (via `colamd_order_csc`), and `analyze_with_order(a: CscView<'_, f64>, col_perm: &[usize])` (validating bijection and preserving `col_perm` verbatim). `Arc`-backed $O(1)$ `Clone`; accepts empty $0 \times 0$ square CSC matrices.
  - Precomputes the exact column elimination tree of $(A Q)^\top (A Q)$ in $O(\operatorname{nnz}(A))$ via virtual path compression together with a portable structural gate selecting the supernodal panel engine ($n \ge 32$ and not a strictly low-degree chain with $\operatorname{nnz}(A) \le 3n$ and max column degree $\le 3$) versus the $O(n)$-workspace 1-column simplicial fallback.
  - Metadata and workspace sizing: `dim()`, `col_perm()`, `col_inv_perm()`, `nnz_a()`, `factor_workspace_bytes()`, `solve_workspace_bytes()`, `solve_mat_workspace_bytes(ncols)`.
- **Supernodal Left-Looking Panel Numeric Factorization (`SparseLu`):**
  - Pure-safe (`#![forbid(unsafe_code)]`) **supernodal left-looking panel LU** computing $P D_r A D_c Q = L U$ (unit lower-triangular $L$, upper-triangular $U$ with nonzero pivots $U_{kk}$). Uses panel width `W = 32` columns, relaxed supernodes (up to width `64`, stored as contiguous column-major dense supernode panels `M_s`), an SoA L1d-resident slot-packed panel workspace, `linearspan-blas` BLAS-3 `GEMM` updates (`gemm_into_with_frame`) guarded by per-supernode `ORDINARY_L21_FLAG` ($|v| \in [2^{-280}, 2^{280})$ exact-GEMM range certification with gradual-underflow fallback outside that range), 4-column SoA Schur updates, iterative DFS reachability (zero recursion), and targeted Eisenstat–Liu symmetric structural pruning. For tiny ($n < 32$) or strictly low-degree chain patterns, dispatches to the $O(n)$-workspace 1-column simplicial Gilbert–Peierls path.
  - Entry points: `SparseLu::factor(a: &CscMat)` / `factor_view(a: CscView<'_, f64>)` (default threshold partial-pivoting parameter $\tau = 0.1$), `factor_with_pivot_threshold(a: &CscMat, pivot_tol: f64)` ($\tau \in (0, 1]$, preferring the unpivoted original diagonal when $|x[i_{\text{diag}}]| \ge \tau \max_i |x[i]|$ and enforcing strict partial pivoting at $\tau = 1.0$), `factor_with_symbolic(symbolic, a, pivot_tol, ws)`, and `refactor_into(&mut self, a, pivot_tol, ws)`.
  - **Fail-closed `SamePattern_SameRowPerm` static-pivot `refactor_into` fast path:** When refactoring a valid unscaled supernodal `SparseLu` on the identical CSC sparsity pattern, `refactor_into` first attempts an in-place static-pivot supernodal refactorization reusing the existing supernode layout and row permutation with zero DFS, zero amalgamation, zero pruning, and zero extra workspace bytes. Every write is guarded by a 32-bit per-slot structural mask (`slot_allowed_mask`) and `pivot_tol`; any missing fill, threshold-pivot violation, overflow, or global singularity bails out atomically to dynamic supernodal panel LU.
  - Enforces a global numerical singularity check $\min_i |U_{ii}| > n \varepsilon_{\text{mach}} \max_i |U_{ii}|$ (`Error::SingularMatrix`).
  - **Binary equilibration:** When all nonzero values lie in $[2^{-400}, 2^{400}]$, scaling is skipped with zero overhead; outside that window, two-pass power-of-two row/column Ruiz equilibration ($D_r, D_c$) scales entries reversibly (failing closed with `Error::NumericalInstability` if scaling would discard bits or overflow).
  - **Exact-compensated determinant queries:** `log_abs_det(&self) -> f64` accumulates $\sum_k \ln |U_{kk}|$ in `ExactAccumulator` and removes the exact $\ln 2 \sum_i (r_i + c_i)$ equilibration contribution (returning `0.0` for `dim == 0` and `f64::NAN` if invalidated); `det_sign(&self) -> i8` combines row permutation parity, column permutation parity, and $\prod_k \operatorname{sign}(U_{kk})$ (`+1` for `dim == 0`, `0` if invalidated).
  - **Preservation vs. invalidation contract in `refactor_into`:** Upfront validation (`DimensionMismatch`, invalid `pivot_tol`, CSC pattern mismatch `InvalidInput`) and workspace checkout failure (`AllocationFailed`) return immediately before mutating `self`, preserving the previous valid factorization. Once numeric elimination begins, failure (`SingularMatrix`, `NumericalInstability`, or dynamic buffer `AllocationFailed`) leaves `self` marked invalid (`log_abs_det() -> NaN`, `det_sign() -> 0`, and all subsequent solve calls fail closed with `Error::InvalidInput`) until a later `refactor_into` succeeds.
  - **Zero-allocation supernodal solves & metadata:** `4×4` register-tiled supernodal direct, transposed, and blocked multi-RHS triangular solves (`solve`, `solve_transpose`, `solve_mat`, and zero-allocation `solve_into`, `solve_transpose_into`, `solve_mat_into` — strictly `0` heap allocations on pre-sized `Workspace`, with cold wide-exponent solve fallback and atomic output preservation on error). Additional queries: `refactor_workspace_bytes`, `solve_workspace_bytes`, `solve_mat_workspace_bytes`, `dim`, `nnz_l`, `nnz_u`, `row_perm`, `col_perm`, `symbolic`.

---

## 2. Verification & Accuracy Gates

- Compare [sparse Cholesky](../../../crates/linearspan-sparse/src/cholesky.rs) with a dense reference on banded, grid, block-arrow and random SPD matrices. Check [Jacobi-PCG](../../../crates/linearspan-sparse/src/pcg.rs) against known solutions on grids and tridiagonal systems.
- For the [10 × 10 shifted grid](../../../crates/linearspan-bench/src/scipy.rs), check both the solution against [SciPy `spsolve`](../../../tools/oracles/scipy_oracles.py) and the relative residual. Require at most `1e-12` for the direct solve and `1e-10` for PCG. The [50 × 50 grid benchmark](../verification/benchmarks.md#native-benchmark-suites) separately compares the direct solve with Eigen and CHOLMOD.
- `amd_order` fill-in (`nnz(L)`) must beat natural ordering on 2D grid Laplacians and arrow graphs. Check prescribed permutations against explicit elimination on bipartite graphs, including degree ties and dense rows.
- Verify `CscMat::from_symmetric_block_2x2_upper` preserves finite numeric entries in `[[A_upper, B^T], [0, C_upper]]` for both `c_upper = None` and `c_upper = Some(...)`, produces identical `amd_order_csc` and `strict_lnz_for_order` results to manual full symmetric triplet assembly across saddle-point and coupled 2×2 block graphs, and fails closed on dimension mismatches, lower-triangular entries in `a_upper`/`c_upper`, non-finite values, and `usize` overflows.
- Check [banded solves and Takahashi traces](../../../crates/linearspan-sparse/src/banded.rs) against dense Cholesky solves and an explicit inverse at bandwidths 1, 2, 3 and 5 with tolerance `1e-11`. Check the residual and preservation of a linear trend for a 100,000-row bandwidth-2 system.
- Verify `CsrView::slice_rows` preserves the core relative-offset invariants and the numerical constructor rejects the same non-finite payloads that core storage accepts.
- Verify `ColamdOrder` bijection and fill reduction on general rectangular and nonsymmetric square CSC patterns, and verify `SparseLu` against SciPy `scipy.sparse.linalg.splu`, `numpy.linalg.slogdet`, and dense `Lu` across general nonsymmetric, zero-diagonal, extreme-scale ($10^{\pm 200}$), and singular inputs (relative solve residual `<= 1e-12`, `log_abs_det` agreement `<= 1e-12`, exact `det_sign` match, `refactor_into` preservation/invalidation and static-pivot bail-out semantics, and `CountingAllocator == 0` on `solve*_into` as well as warm `refactor_into` across both static-pivot hits and dynamic pivot-flip bail-outs).
