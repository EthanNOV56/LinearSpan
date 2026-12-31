# Specification: `linearspan-dense` (Layer 2 — Independent Sibling)

- **Layer:** L2 (depends strictly on `linearspan-core` and `linearspan-blas`; independent of `linearspan-sparse`; `no_build_rs`).
- **Safety:** Permanently **`#![forbid(unsafe_code)]`**.
- **Design contract:** All solvers validate non-empty shapes and finite entries up front, return typed `Error` diagnostics, provide both ergonomic allocating methods and zero-alloc `Workspace` / `*_into` / `*_in_place` methods, and preserve exact bitwise symmetry on symmetric outputs.

---

## 1. Core Decompositions & Solvers

### 1.1 Cholesky (`cholesky.rs`) — SPD $A = L L^\top$
- Read the lower triangle. The parallel path checks and copies disjoint column ranges, solves independent strips below each diagonal block and checks completed panels in column order. Use tiled updates for compact factors and blocked triangular solves with symmetric rank updates on larger inputs. The owned factor allocates its output. Use `factor_in_place` and a warmed workspace for repeated calls.
- Near the end of a parallel update, a worker may factor the next diagonal block privately while others update trailing columns. After the diagonal succeeds, workers can solve disjoint groups of rows. Each row completes the same rank update before the triangular solve. An inconclusive diagonal trial leaves the panel unchanged for the column-wise restart.
- **Operations:**
  - `Cholesky::factor(a)` / `factor_with_par(a, par)` / `factor_in_place(a_mut, par, ws)`
  - `solve(b)` / `solve_mat(b)` / `solve_into(...)`
  - `solve_lower(b)` / `solve_lower_mat(b)` ($L X = B$)
  - `solve_upper_t(b)` / `solve_upper_t_mat(b)` ($L^\top X = B$ — eliminates handwritten loops in `so-multivar` & `so-tsa`)
  - `inverse()` (bitwise-symmetrized), `log_det()` ($2 \sum \ln L_{ii}$), `lower_factor()`
  - `EquilibratedCholesky::factor(a)` forms $C = D A D$ with powers of two. Only an explicit jitter policy may change the system to $C + \delta I$. Single-triangle solves `solve_lower*` ($L X = B$ via $L_C X = D B$) and `solve_upper_t*` ($L^\top X = B$ via $L_C^\top Y = B, \, X = D Y$) operate directly on the equilibrated factor without materializing $L$, with zero-allocation `*_into` entry points and exact diagonal/wide scaling.
  - Iterative refinement (`Cholesky::solve_refined_into`, `EquilibratedCholesky::solve_refined_into`, sized by `solve_refined_workspace_bytes`): refines an SPD solve against `original_a` (reading only the lower triangle $i \ge j$) using compensated/exact residual $r = b - A x$ for up to 4 monotonic steps with zero heap allocations and atomic error preservation.
  - Panel-streamed inverse quadratic forms (`Cholesky::row_quad_form_inv_into`, sized by `row_quad_form_inv_workspace_bytes`): evaluates $\operatorname{diag}(A M^{-1} A^\top)_i = \|L^{-1} a_i\|_2^2$ across bounded row panels in $O(n)$ scratch space (independent of row count $m$) with zero heap allocations.
  - Row-packed lower-triangular Cholesky and triangular solves (`packed_lower_len`, `cholesky_packed_lower_in_place`, `trsv_packed_lower_in_place`, `trsv_packed_lower_t_in_place`; LAPACK `dpptrf`/`dtpsv`) operate strictly in place with zero heap allocations on compact lower storage of length $n(n+1)/2$.
  - `Cholesky::rank1_update_in_place(&mut self, x, alpha, ws)` / `Cholesky::rank1_downdate_in_place(&mut self, x, alpha, ws)` and standalone `cholesky_rank1_update_in_place(l, x, alpha, ws)` / `cholesky_rank1_downdate_in_place(l, x, alpha, ws)` (sized by `cholesky_rank1_workspace_bytes(n)`): compute $L' L'^\top = L L^\top \pm \alpha x x^\top$ ($\alpha \ge 0$) in place, reading and mutating strictly the lower triangle ($i \ge j$) while leaving the strict upper triangle ($i < j$) unread and untouched, preserving $L'_{ii} > 0$, matching bitwise (`0`-ULP) across `ColMajor`, `RowMajor`, and general strided views, rescaling extreme exponents by exact powers of two, and performing strictly `0` heap allocations on a pre-sized or warmed `Workspace`. The downdate uses a two-phase backward-Givens algorithm that certifies $1 - \|L^{-1}\sqrt{\alpha} x\|_2^2 > 0$ before writing to `l`, failing closed with `Error::NotPositiveDefinite` and `0` mutated bytes whenever $L L^\top - \alpha x x^\top$ is not strictly positive definite (and leaving `l` untouched on every validation, overflow, or allocation error).
- **Callers:** 14 `so-*` crates, `alfars-risk/src/spectral.rs` (SPD fast path), `alfars-book/src/erc.rs` (Spinu Newton), future `arborsum` linear leaves.

### 1.2 Partial-Pivoting LU (`lu.rs`) — $P A = L U$
- For an owned factor of a compact column-major input, the copy may use a [predicted row permutation](../architecture/numerics.md#when-can-lu-predict-a-row-permutation). Every computed pivot must be finite, nonzero and uniquely maximal in magnitude. A disputed pivot or non-finite update restarts from the original input. In-place calls always select pivots in the current row order.
- During a single-worker trial with predicted rows, a group of columns may wait until it is needed. Apply previous panels in increasing order and preserve the original solve and update order for each entry. Ordinary partial pivoting updates the whole trailing matrix before replaying the next swaps.
- Once a column slab is updated, its owner may start the next panel. Record global pivot indices and replay swaps outside the panel only after all current updates succeed. Any current update error takes precedence over a later panel error.
- Blocked LU uses partial row pivoting (`trsm` + `gemm`), the singularity threshold $\min |U_{ii}| \le n \varepsilon_{\text{mach}} \max |U_{ii}|$, exact permutation cycle parity and optional power-of-two row and column equilibration (`EquilibratedLu`).
- The first `Lu::log_abs_det` call combines permutation parity, pivot
  signs and the exact sum of the rounded pivot logarithms. Concurrent
  and subsequent reads share the immutable result. Factorization alone
  evaluates no logarithms.
- **Operations:** `factor`, `factor_with_par`, `factor_in_place`, `solve`, `solve_mat`, `solve_into`, `inverse`, `det`, `log_abs_det` (`(sign, log_abs)` matching `numpy.linalg.slogdet`).
- **Callers:** 10 `so-*` crates, `solve_discrete_sylvester` fallback, `woodbury_update`, `so-tsa`, `so-panel`.

Both equilibrated solvers reject matrix scaling that discards input bits.
They solve and invert in [scaled coordinates](../architecture/numerics.md#when-does-a-common-exponent-suffice-for-a-solve)
and restore the original units before checking the result. An overflow or
a nonzero right-hand side whose whole solution rounds to zero returns
`Error::NumericalInstability`. Individual entries may round to zero.

### 1.3 Rank-Revealing, Blocked, Small-Batch & Incremental QR (`qr.rs`)
- **Blocked + Column-Pivoted QR (`ColPivQr`):**
  - A single panel stores the reflectors needed for a vector solve. Build the compact-WY blocks on the first operation that needs them. Concurrent readers share the installed blocks. On buffer reuse, refresh these blocks from the new reflectors even if the numerical rank changes.
  - Attempts blocked BLAS-3 unpivoted QR (compact WY Householder) when $m \ge p$ and requires all $|R_{ii}|$ to be finite and $\min |R_{ii}| > \max(10^{-8}, 10 \tau_{\text{rel}}) \max |R_{ii}|$. At positive tolerance also check the [inverse row-norm bound](../architecture/numerics.md). If either test fails, run full column-pivoted QR ($A \Pi = Q R$) with column-norm downdating + exact recomputation on cancellation (Drmač–Bujanović guard).
  - Operations: `rank()`, `is_full_rank()`, `tolerance()`, `pivot_order()`, `independent_columns()`, `solve_ls` / `solve_ls_mat` (LINPACK `dqrdc2` / R `lm.fit` basic pivoted solution with dependent cols = `0.0`), `xtx_pinv` ($\Pi \operatorname{diag}(R_{11}^{-1} R_{11}^{-\top}, 0) \Pi^\top$ without forming $X^\top X$, a basic generalized inverse with dependent coordinates zeroed), `hat_diag` ($O(mr^2)$ via block Householder apply), `r_inv_transpose` ($R^{-\top}\Pi^\top$), `solve_xtx_inv_bilinear` (Neumaier-summed), `solve_x_xtx_inv_contrast`, `solve_x_xtx_inv_contrasts` (multi-RHS into `MatMut`).
  - Optional power-of-two column equilibration (`factor_equilibrated`, `factor_equilibrated_with_par`) eliminating 5× duplicated wrappers in `statoxide`.
- **Unpivoted Blocked Householder QR (`UnpivotedQr`, `UnpivotedQrBuffer`):**
  - LAPACK `dgeqrf`/`dorgqr`/`dormqr` preserving input column order (no column pivoting) and full $m \times m$ orthogonal $Q$ action across tall, square, wide, and rank-deficient matrices with exact power-of-two per-column scaling.
  - Operations: `factor`, `factor_with_par`, `factor_into`, `r_factor`, `r_diag_abs`, `q_cols`, `q_cols_into` (extracts any column slice `range: Range<usize>` without materializing full $m \times m$ $Q$), `q_cols_workspace_bytes`, `apply_q_left_in_place`, and `apply_q_transpose_left_in_place`.
- **Small-Batch Zero-Alloc Householder QR (`SmallQr`):**
  - Dedicated zero-heap-allocation column-equilibrated Householder QR with strict fail-closed rank threshold (`|R[j,j]| <= tol * max_diag * sqrt(n)`) directly targeting `alfars-expr/src/numerics/qr.rs` ($10^5\text{--}10^6$ solves/panel) and `arborsum` linear leaves.
- Both equilibrated QR solvers [project the original columns](../architecture/numerics.md#when-column-scaling-erases-an-equation) if a nonzero entry reaches the smallest normal number or below. The numerical rank and active columns still come from the scaled factor. A solve that cannot resolve an exponent or converge returns `Error::NumericalInstability`.
- StatOxide rolling fits use `ColPivQr::factor_into` with an explicit tolerance on already scaled windows. Use `factor_equilibrated_into` for raw designs. Both accept `ColPivQrBuffer` and a separate workspace that can be used for the solve immediately.
- **Thin Orthonormal Basis & Two-Pass Weighted MGS (`orthonormal_basis`, `WeightedMgsBasis`, `weighted_mgs_project`):**
  - `WeightedMgsBasis::build` skips dependent/zero-norm columns; `WeightedMgsBasis::build_full_rank` shares the exact same ordinary/wide MGS2 factorization and fails closed with `Error::SingularMatrix` on the first zero-norm or numerically dependent column (including zero-weight degeneracy and `active < ncols`).
  - A zero row weight removes that row's contribution to the inner product. Its fitted value is still evaluated. Use exponent-aware products when raw scaling could destroy a retained direction. Large multi-column bases reserve one mantissa and exponent per row for extreme projections.
- **Incremental & Caller-Owned Upper-Triangular Givens QR (`GivensQrState`, `givens_qr_update_row_in_place`, `givens_qr_merge_in_place`, `scale_upper_col_pow2_in_place`):**
  - Zero-allocation $O(k^2)$ upper-triangular row update, associative triangular merge (ignoring strict lower entries of inputs and zeroing strict lower entries of output), and exact power-of-two upper-column scaling with atomic overflow/subnormal-loss rollback on caller-owned `MatMut`/`MatRef` buffers.
  - `GivensQrState` delegates to these primitives and exposes zero-copy `augmented_factor()` and `rhs_projection()` views.

### 1.4 Thin & Divide-and-Conquer SVD (`svd.rs`) — $A = U \Sigma V^\top$
- **Extreme-scale equilibration.** Choose a common power of two with enough headroom for the largest entry while preserving every significand. A span covering both ends of binary64 can require a zero shift. Rescaled singular values must be finite. When a shared scale cannot protect the input and both projections, use [separate exponents](../architecture/numerics.md#how-a-nonzero-scale-can-still-lose-a-mode) for the projected components and round each output sum directly to binary64. On the shared path, recompute rows at risk of severe cancellation with an exact product sum.
- **Dispatch by reduced order**
  - For $\max(m,n)\le 64$, a [certified outer product](../architecture/numerics.md#certifying-a-short-outer-product) gets one positive singular value and two complete thin bases. Otherwise store the left and right Householder vectors in the output bases during bidiagonalization. Expand the bases in reverse reflector order, then apply implicit bidiagonal QR.
  - At extreme scales [round the terminal pair in the input units](../architecture/numerics.md#rounding-the-final-bidiagonal-pair). Reject a nonzero mode lost to underflow, and allow exact null directions. A non-finite intermediate from a finite design is a numerical failure.
  - On square lower bidiagonal inputs, transpose to upper bidiagonal form and exchange the two bases. Diagonal matrices keep their original orientation.
  - Check [isolated triangular modes](../architecture/numerics.md#recovering-small-singular-values-of-a-triangular-block) in the input coordinates. For a disputed root at the subnormal boundary, distinguish an exact zero, a representable value and a positive value that rounds to zero. A default rank tolerance must never set a reported singular value to zero.
  - For larger inputs with aspect ratios of at least 1.6, reduce the tall orientation by QR first and back-transform $Q$ in bounded column slabs. Use blocked Householder bidiagonalization (`dgebrd` / `dlabrd` with `WorkspaceFrame`-staged panel buffers, depth-64 fused trailing GEMM updates, 4-way fixed column-partitioned parallel `dlabrd` products with overlapped projections preserving `0`-ULP `1T == NT`, an unblocked tail of 128 columns, and in-place cache-tiled $V_B$ transpose) with implicit bidiagonal QR for $\min(m,n)<128$.
  - At $\min(m,n)\ge 128$, use divide and conquer with deflation and a secular equation at each merge.
- `ThinSvd::factor_thin_into` and `ThinSvdBuffer` retain both bases and the work arrays across changes of numerical rank on the same shape, including transposed and QR-reduced designs.
- **Values-only singular spectrum (`ThinSvd::singular_values_only*`):**
  - Entry points: `singular_values_only(a)`, `singular_values_only_with_par(a, par)`, `singular_values_only_into(a, out, ws)`, `singular_values_only_into_with_par(a, out, par, ws)`, and `singular_values_only_workspace_bytes(nrows, ncols, par)`.
  - Skips left and right singular-vector accumulation (`WY1`/`WY2`), activates two-stage Successive Band Reduction (`ge2gb` + `gb2bd`) for $\min(m, n) \ge 256$ (after rectangular QR pre-reduction when $\max(m, n) \ge 1.6 \min(m, n)$), preserves exact power-of-two equilibration, isolated triangular mode certification, and `0`-ULP `1T == NT` determinism, leaves `out` untouched on error, and performs strictly `0` heap allocations on a pre-sized or warmed `Workspace`.
  - Pure linear-algebra caller contract: spectral 2-norm ($\|A\|_2 = \sigma_0$), spectral condition estimation ($\kappa_2(A) = \sigma_0 / \sigma_{k-1}$), numerical rank thresholding, and singular-value scree diagnostics without paying $O(m k^2 + n k^2)$ singular-vector back-transformation costs.
- **Operations:** `factor_thin`, `factor_thin_with_par`, `factor_thin_into`, `singular_values_only`, `singular_values_only_with_par`, `singular_values_only_into`, `singular_values_only_into_with_par`, `singular_values_only_workspace_bytes`, `u()`, `v()`, `singular_values()` (non-increasing $\ge 0$), `rank(tol)`, `condition_number()`, `solve_ls(b, tol)` (min-$\ell_2$-norm), `pinv(tol)` (Moore–Penrose).
- StatOxide regressions with noisy, nearly dependent predictors may opt into
  `ThinSvd::solve_ls_refined_into(a, b, tol, out, par, buf, ws)`. Factor the
  same original design used to check the residual. For an $m \times n$ design
  and $k$ responses, `b` and `out` have shapes $(m,k)$ and $(n,k)$. Start
  with the minimum-norm solution. Retain it for wide matrices or when either
  the caller's or the default tolerance discards any column direction.
  For full column rank, try at most four corrections per response using
  $V\Sigma^{-2}V^\top A^\top (b-Ax)$, without materializing a Gram matrix.
  Use the actual rounded candidate and accept only a decrease in the squared
  residual above the rounding uncertainty. If the correction cannot be
  evaluated safely, keep the last accepted answer. Initial factorization and
  solve errors remain errors. The factor buffer and workspace are reusable
  across different ranks at fixed shape. This operation does not promise
  accurate coefficients when perturbations in the input dominate.
- **Callers:** 12 `so-*` crates, `alfars-risk/src/styles/pure_portfolios.rs`.

### 1.5 Symmetric & Generalized Symmetric-Definite EVD (`symeig.rs`)
- Validate both triangles in logical column-major order. Choose a shared binary scaling window from the minimum nonzero and maximum magnitudes. Form the symmetric part $\frac{1}{2}(A+A^\top)$ and return eigenvalues in ascending order.
- Parallel reduction partitions the lower triangle into four fixed column groups. Projections onto prior reflector columns can run alongside the symmetric product. Merge the contributions in the same order for every thread count.
- **Dispatch by reduced order**
  - Reduce the symmetric matrix to tridiagonal form with Householder reflectors. Below order 128 use implicit symmetric QR with Wilkinson shifts.
  - From order 128, normally use Cuppen divide and conquer with deflation and Gu–Eisenstat eigenvector reconstruction.
  - Keep strongly graded tridiagonal inputs on QR. After deflation, a subblock of subnormal entries can be scaled up independently. Combine shifts before restoring units and enforce a total limit of $35n$ sweeps.
  - For original symmetric tridiagonals, [count roots at rounding boundaries](../architecture/numerics.md#counting-tridiagonal-roots-at-rounding-boundaries) when a nonzero mode may have been lost or a root may overflow. Preserve exact null directions. Report numerical failures separately from non-finite user input.
  - For [two-by-two inputs](../architecture/numerics.md#certifying-two-symmetric-eigenvalues), keep both triangles when averaging could hide a small mode or change rounding at zero or overflow.
- `SymEig::factor_into` with `SymEigBuffer` reuses the tridiagonalization scratch and all divide-and-conquer merge vectors. The output and workspace have independent lifetimes. On failure neither this buffer nor the QR and SVD buffers expose partial results.
- **Values-only symmetric spectrum (`SymEig::eigenvalues_only*`):**
  - Entry points: `eigenvalues_only(a)`, `eigenvalues_only_with_par(a, par)`, `eigenvalues_only_into(a, out, ws)`, `eigenvalues_only_into_with_par(a, out, par, ws)`, and `eigenvalues_only_workspace_bytes(n, par)`.
  - Computes all $n$ eigenvalues of $\frac{1}{2}(A + A^\top)$ in non-decreasing order while skipping eigenvector accumulation (`WY1`/`WY2`), activating two-stage Successive Band Reduction (`sy2sb` + `sb2st`) for $n \ge 512$ (dimension-only crossover, `0`-ULP `1T == NT` deterministic), preserving exact power-of-two scaling, $2 \times 2$ hidden-low-part certification, Sturm leading-minor boundary certification, and atomic error preservation with strictly `0` heap allocations on a pre-sized or warmed `Workspace`.
  - Pure linear-algebra caller contract: spectral radius / 2-norm ($\max_i |\lambda_i|$), symmetric spectral condition number ($\max_i |\lambda_i| / \min_i |\lambda_i|$), positive-definiteness / inertia screening, numerical rank, and eigenvalue scree / entropy diagnostics when eigenvectors are not required.
- **Spectral utilities:**
  - `nearest_psd(min_eig)` with fast $O(n^3/6)$ Gershgorin + Cholesky SPD certificate shortcut (replaces `alfars-risk/src/spectral.rs::project_psd_in_place`!), and relative-floor spectral projection `nearest_psd_with_rel_floor(a, abs_floor, rel_floor)` / `nearest_psd_with_rel_floor_in_place(a_mut, abs_floor, rel_floor, ws)` lifting modes to $\tau = \max(\text{abs\_floor},\, \text{rel\_floor} \cdot \max(\lambda_{\max}, 0))$ with exact bitwise symmetry and atomic error preservation,
  - `sqrt_psd()` ($A^{1/2}$), `inv_sqrt_psd(tol)` ($A^{-1/2}$ / $(I - H_{gg})^{+1/2}$), `psd_pinv_with_rank(tol)`, `condition_number()` (true symmetric 2-norm $\kappa_2(A) = \max_i |\lambda_i| / \min_i |\lambda_i|$ via exact dyadic scaling, matching `ThinSvd::condition_number` on all symmetric matrices including indefinite invertible inputs, returning `f64::INFINITY` iff singular or ratio overflows), `effective_rank()` (Roy–Vetterli entropy), and `participation_ratio()`. `SymEigBuffer::new()` constructs an empty reusable buffer.
- **Generalized Symmetric-Definite EVD (`GenSymEig::factor(a, b)` for $A v = \lambda B v$, $B \succ 0$):**
  - Use both triangles of each matrix and [combine averaging with equilibration](../architecture/numerics.md#averaging-before-a-generalized-eigensolve). If both symmetric parts are diagonal, check every pivot of $B$ and divide the corresponding entries once.
  - For difficult two-by-two problems, check the pivot and root rounding against the original entries. If the stored columns lose independence in the $B$ inner product, return `Error::NumericalInstability`.
  - For the general reduction, factor $D B D=L L^\top$ with diagonal powers of two. Reduce $M=L^{-1}(D A D)L^{-\top}$ using two lower solves on one buffer. Given `SymEig` vectors $U$ for $M$, return $V=D L^{-\top} U$. Use the requested worker budget throughout. Applications include Johansen VECM, MANOVA, LDA and LIML.

### 1.6 Real Nonsymmetric Eigenvalues & Real Schur Form (`schur.rs`)
- **Algorithm:** Exact power-of-two balancing/scaling + Householder reduction to Upper Hessenberg + Francis implicit double-shift QR iteration with Wilkinson exceptional shifts, producing quasi-upper-triangular Real Schur $A = Z T Z^\top$ and `Vec<Complex64>` eigenvalues.
- **Callers:** Replaces 250-line handwritten `real_matrix_eigenvalues` in `so-tsa/src/utils.rs` (VAR companion stability checks).

### 1.7 Matrix Equations & Products (`matrix_eq.rs`)
- `kronecker(a, b)` ($A \otimes B$) and `khatri_rao(a, b)` ($A \odot B$)
  check the smallest nonzero and largest magnitudes of paired factors
  before writing. Khatri–Rao pairs entries only within matching columns.
  Reject products rounding to infinity or nonzero products rounding to zero.
- Smith doubling allows decaying internal powers to round to zero. An
  overflowing iteration triggers the Sylvester fallback or a Lyapunov
  convergence error.
- `solve_discrete_lyapunov(a, q)` ($X = A X A^\top + Q$, Smith quadratic doubling, reusable output and scratch via `solve_discrete_lyapunov_into`, bitwise-symmetrized for symmetric $Q$)
- `solve_discrete_sylvester(a, b, c)` ($X - A X B = C$, norm-balanced Smith doubling with Kronecker LU fallback for $mn \le 512$)
- `woodbury_update(a_inv, u, c_inv, v)` ($(A + U C V)^{-1}$)
- **Callers:** `so-linalg/src/matrix_eq.rs`, `so-tsa/src/{statespace,arima,var}.rs`, `so-dist/src/multivariate.rs`, `so-py/src/linalg.rs`.

### 1.8 SPD Symmetric Toeplitz & Levinson–Durbin Solvers (`toeplitz.rs`)
- `solve_symmetric_toeplitz` / `solve_symmetric_toeplitz_into` (sized by `symmetric_toeplitz_workspace_bytes`) solve $T x = b$ for symmetric positive definite Toeplitz matrices $T_{ij} = \text{first\_col}[|i - j|]$ in $O(n^2)$ time and $O(n)$ scratch space.
- `durbin_toeplitz_into` (sized by `durbin_toeplitz_workspace_bytes`) solves $T_p x = [r_1, \dots, r_p]^\top$ in $O(p^2)$ time, optionally writes the $p$ reflection scalars $k_1, \dots, k_p$, and returns the positive Schur complement residual $e_p = r_0 \prod_{m=1}^p (1 - k_m^2)$.
- Both routines use exact power-of-two scaling, compensated reflection/Levinson inner products, full leading-order SPD certification (`Error::NotPositiveDefinite`), atomic output preservation on error, and strictly zero heap allocations on pre-sized `Workspace`.

### 1.9 Reusable Factored Low-Rank-Plus-Diagonal Woodbury Solver (`woodbury.rs`)
- `LowRankWoodbury` factors structured $N \times N$ symmetric positive-definite matrices in $O(N r^2 + r^3)$ time and $O(N r + r^2)$ storage without materializing the dense $N \times N$ operator:
  - `factor_low_rank_plus_diag` / `factor_low_rank_plus_diag_with_par` for $H = D + \alpha B^\top B$ ($d_i > 0$, $\alpha \ge 0$, $B \in \mathbb{R}^{r \times N}$).
  - `factor_general` / `factor_general_with_par` for $H = D + U M U^\top$ ($d_i > 0$, $U \in \mathbb{R}^{N \times r}$, $M \in \mathbb{R}^{r \times r}$ SPD), reducing $M = L_M L_M^\top$ via `Cholesky` and forming $V = L_M^\top U^\top \in \mathbb{R}^{r \times N}$ without inverting $M$ so $H = D + V^\top V$ and $S = I_r + V D^{-1} V^\top \succeq I_r$.
- **Dual-regime accuracy and throughput:**
  - On well-scaled diagonals ($\kappa(D) \le 1024$ and $\max_k S_{kk} \le 1024$ in ordinary binary64 range), builds $S = I_r + \alpha B D^{-1} B^\top$ directly via fused BLAS-3 `gram_xtwx_into` (avoiding explicit $V D^{-1/2}$ square-root rounding and temporary $N \times r$ allocation), factors $S = L_S L_S^\top$, and solves $H x = y$ in $O(N r + r^2)$ time via $W = D^{-1} B^\top$.
  - On high-contrast diagonals ($\kappa(D)$ up to $10^8$) or extreme scales, swaps the $\min(r, N)$ smallest diagonal entries into the leading Householder pivot positions and factors the $(N + r) \times r$ augmented matrix $[D_P^{-1/2} V_P^\top; I_r] = Q R$ ($Q = I - Y T Y^\top$), recovering $x = D^{-1/2} e_{\text{top}}$ from the orthogonal least-squares residual without $O(\kappa(D))$ capacitance subtraction cancellation.
- **Matrix Determinant Lemma & zero-allocation solves:**
  - `log_det()` evaluates $\ln \det(H) = \sum_{i=0}^{N-1} \ln d_i + \ln \det(S)$ in a single 2176-bit `ExactAccumulator` (never adding a redundant $+\ln\det(M)$, since $\det(M)$ is absorbed into $V = L_M^\top U^\top$).
  - `solve`, `solve_in_place` (sized by `workspace_bytes()`, $O(r)$ scratch), `solve_mat`, and `solve_mat_into` (sized by `solve_mat_workspace_bytes(ncols)`, $O(r \cdot \text{ncols})$ scratch) perform strictly `0` heap allocations on pre-sized `Workspace` buffers, handle $N = 0$, $r = 0$, $\alpha = 0$, $r > N$, and rank-deficient $B$/$U$ cleanly, and fail closed on non-finite inputs, shape mismatches, $\alpha < 0$, $d_i \le 0$, or non-SPD $M$.

### 1.10 Reusable Weighted Orthogonal Complement Projector (`projector.rs`)
- `WeightedOrthogonalProjector` and `IndicatorSubspace` precompute an $O(m r)$ operator projecting onto $(\mathcal{E} + \operatorname{span}(X))^{\perp_W}$ under the diagonal inner product $\langle u, v \rangle_W = \sum_{i=0}^{m-1} w_i u_i v_i$ ($w_i > 0$, or $W = I_m$ when `weights == None`) in $O(m k^2)$ time without materializing or factoring the expanded $m \times (B + k)$ matrix $[E, X]$:
  - `IndicatorSubspace::None` ($\mathcal{E} = \{0\}$, $B_{\text{active}} = 0$), `IndicatorSubspace::Constant` ($\mathcal{E} = \operatorname{span}(\mathbf{1}_m)$), and `IndicatorSubspace::Partition { block_ids, num_blocks }` ($\mathcal{E} = \operatorname{span}(E)$ for $E \in \{0, 1\}^{m \times B}$, excluding empty blocks from `indicator_rank()` and mapping singleton blocks directly to exact `0.0`).
  - **Step A (Weighted block-indicator orthogonal projection):** Losslessly centers weight exponents by a power of two, accumulates each multi-row block's weight sum $S_b = \sum_{i : g_i = b} w_i$ in 2176-bit `ExactAccumulator` rounded to 106-bit double-double `(s_hi, s_lo)`, and removes weighted block averages via a single-pass 106-bit compensated `Dot2` (`two_prod` + `two_sum`) quotient (avoiding the rank-one double-rounding drift that a second unnormalized block pass would inject onto small coordinates).
  - **Step B (Two-pass weighted Modified Gram-Schmidt with collinearity drop):** Orthonormalizes projected columns $\tilde{x}_1, \dots, \tilde{x}_k$ via two-pass MGS with per-pass block-indicator re-projection, dropping columns satisfying $\|q_j\|_W^2 \le \tau \|\tilde{x}_j\|_W^2$ (default $\tau = 10^{-18}$) or $\|\tilde{x}_j\|_W^2 == 0$, and capping $r \le m - B_{\text{active}}$.
  - **Zero-allocation single- and multi-RHS projection:** `project`, `project_in_place` (sized by `workspace_bytes()`, $O(r)$ scratch), `project_mat`, and `project_mat_into` (sized by `project_mat_workspace_bytes(ncols)`, BLAS-3 `gemm` over pre-weighted $Q_W = \hat{W} Q$) apply two-pass joint complement projection with strictly `0` heap allocations on pre-sized `Workspace` buffers, handle extreme scales (`1e-308..1e308`), empty dimensions, and zero complement dimension (`complement_dim() == 0`), and validate shape, finiteness, positive weights, and partition bounds atomically before mutating outputs.

### 1.11 Randomized Truncated SVD & Symmetric Subspace Iteration (`randomized.rs`)
- **Truncated Randomized SVD (`RandomizedSvd`, `RandomizedSvdBuffer`):**
  - Approximates the leading `rank` ($1 \le k \le \min(m, n)$) singular triplets $A \approx U \Sigma V^\top$ of an $m \times n$ real matrix via QR-stabilized randomized subspace iteration with sketch width $\ell = \min(\text{rank} + \text{oversampling}, \min(m, n))$ and `n_power_iters` alternating $A$ / $A^\top$ QR-stabilized steps (`UnpivotedQr`), followed by an exact small `ThinSvd` on the projected $\ell \times n$ factor.
  - Entry points: `RandomizedSvd::factor(a, rank, oversampling, n_power_iters, seed)`, `factor_with_par(a, rank, oversampling, n_power_iters, seed, par)`, `factor_with_omega(a, omega, rank, n_power_iters, par)` (for caller-supplied $\Omega \in \mathbb{R}^{n \times \ell}$ with $\ell \ge \text{rank}$), and `factor_into(a, rank, oversampling, n_power_iters, seed, par, out, ws)`. Accessors: `u()`, `v()`, `singular_values()` (non-increasing $\ge 0$), `rank()`, `nrows()`, `ncols()`.
  - When $\ell = \min(m, n)$ (or `omega.ncols() >= min(m, n)`), delegates directly to exact `ThinSvd` and truncates to the leading `rank` singular triplets.
- **Truncated Randomized Symmetric EVD (`RandomizedSymEig`, `RandomizedSymEigBuffer`):**
  - Approximates the `rank` ($1 \le k \le n$) largest-magnitude eigenpairs of the symmetric part $A_{\text{sym}} = \frac{1}{2}(A + A^\top)$ via QR-stabilized symmetric subspace iteration and bitwise-symmetric Rayleigh–Ritz projection $B = \frac{1}{2}(Q^\top A_{\text{sym}} Q + (Q^\top A_{\text{sym}} Q)^\top)$ factored with `SymEig`.
  - Eigenvalues are ordered by non-increasing magnitude ($|\lambda_0| \ge |\lambda_1| \ge \dots \ge |\lambda_{k-1}|$), with deterministic tie-breaking placing $+\lambda$ before $-\lambda$ when $|\lambda_i| = |\lambda_j|$.
  - Entry points: `RandomizedSymEig::factor(a, rank, oversampling, n_power_iters, seed)`, `factor_with_par(a, rank, oversampling, n_power_iters, seed, par)`, `factor_with_omega(a, omega, rank, n_power_iters, par)` (for caller-supplied $\Omega \in \mathbb{R}^{n \times \ell}$ with $\ell \ge \text{rank}$), and `factor_into(a, rank, oversampling, n_power_iters, seed, par, out, ws)`. Accessors: `eigenvalues()`, `eigenvectors()` ($V^\top V = I_k$), `rank()`, `dim()`.
  - When $\ell = n$ (or `omega.ncols() >= n`), delegates directly to exact `SymEig` and retains the top `rank` largest-magnitude eigenpairs.
- **Deterministic PRNG, extreme-scale equilibration, and zero-allocation reuse:**
  - Seeded test matrices $\Omega$ are generated by a stateless counter-based `Philox4x32-10` PRNG paired with a pure IEEE-754 antithetic midpoint mapping and Wichura Algorithm AS 241 rational inverse-CDF transform (zero external crates, zero platform `libm`), yielding `0`-ULP bitwise identical sketches and factorizations across `Par::Seq`, `Par::Auto`, and `Par::Threads(k)`.
  - Extreme-scale inputs ($10^{-308} \dots 10^{308}$) use exact power-of-two exponent equilibration with fixed-height strip-streamed GEMM (no $m \times n$ scaled copy allocation). Zero and rank-deficient inputs produce orthonormal bases with trailing `0.0` singular values or eigenvalues.
  - `RandomizedSvd::factor_into` / `RandomizedSymEig::factor_into` with `RandomizedSvdBuffer` / `RandomizedSymEigBuffer` and `Workspace` perform strictly `0` heap allocations (`CountingAllocator == 0`) after warm-up at fixed `(shape, rank, oversampling, n_power_iters, par)` (including zero-matrix warm-up; pass a `Par::with_batch` execution token for zero-allocation parallel loops).

---

## 2. Verification & Accuracy Gates

- Relative backward/forward residual `<= 1e-12 * kappa(A)` vs. SciPy/LAPACK (`scipy.linalg` factorizations and `solve_discrete_lyapunov`, plus an independent vectorized linear solve for discrete Sylvester).
- Check the six [NIST designs](../release-readiness.md#verification-and-release). For Filip report the rounded powers, the rational solution of that matrix and the original coefficients recovered after centering separately.
- Extreme-scale tests across `1e-300..1e200` and subnormals (`f64::from_bits(1)`), rank-0 / exact-zero-column / all-identical / ill-conditioned Hilbert & Lauchli matrices.
- Compare divide-and-conquer SymEig and SVD against QR and SciPy/LAPACK. On clustered spectra check absolute Frobenius orthogonality error and relative reconstruction error within $10^{-13}$. Use [invariant subspaces](../../../crates/linearspan/tests/spectral_regressions.rs) when vectors are nonunique.
- Verify Cholesky rank-1 updates and downdates against fresh `Cholesky::factor` (relative Frobenius error `<= 1e-12`), strict upper-triangle immutability, `0`-ULP layout parity, `CountingAllocator == 0`, and zero-mutation `Error::NotPositiveDefinite` rejection on non-SPD downdates.
- Verify `RandomizedSvd` and `RandomizedSymEig` against exact `ThinSvd`/`SymEig` and SciPy/LAPACK for orthonormality ($\|U^\top U - I_k\|_F, \|V^\top V - I_k\|_F \le 10^{-13}$), low-rank reconstruction and spectral decay accuracy, `0`-ULP `1T == NT` determinism, extreme scales, and `CountingAllocator == 0` reuse.
