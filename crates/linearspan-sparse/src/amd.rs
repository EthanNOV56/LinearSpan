//! Pure-Rust Approximate Minimum Degree (Amestoy–Davis–Duff 1996/2004) fill-reducing
//! ordering and exact symbolic Cholesky elimination-tree analysis.
//!
//! # Algorithm Overview
//!
//! 1. **Linear-time pattern symmetrization**: Forms the simple undirected graph of
//!    $\text{pattern}(A + A^\top) \setminus \text{diag}$ via a two-pass canonical
//!    bucket transpose, stripping diagonal and duplicate entries so lower-only,
//!    upper-only, and full symmetric CSC patterns produce identical orderings.
//! 2. **Quotient-graph AMD** (Amestoy, Davis & Duff, *SIAM J. Matrix Anal. Appl.*
//!    17(4):886–905, 1996; ACM TOMS Algorithm 837, 2004):
//!    - Dense-vertex deferral ($\tau_{\text{dense}} = \max(16, 10 \lfloor \sqrt{n} \rfloor)$)
//!      so star/arrow and KKT coupling rows are ordered last without creating premature
//!      giant cliques.
//!    - Element absorption ($\mathcal{E}_p \to p$) and aggressive absorption
//!      ($|\mathcal{L}_e \setminus \mathcal{L}_p| = 0$).
//!    - Approximate external degree upper bounds $\bar{d}_i$ computed in a single
//!      element-weight pass.
//!    - Supervariable detection and merging via order-independent 64-bit hash buckets.
//! 3. **Exact symbolic Cholesky analysis** (Liu 1990; Gilbert, Ng & Peyton 1994;
//!    Davis *Direct Methods for Sparse Linear Systems*, Ch. 4):
//!    - Elimination tree (`etree`) via virtual path compression.
//!    - Iterative topological DFS postordering (`postorder_etree`) preserving exact
//!      fill-in while making every elimination subtree contiguous.
//!    - Exact column nonzero counts (`col_counts`, excluding the diagonal) in
//!      almost-linear $O(n + \text{nnz}(A) \, \alpha(n))$ time without materializing $L$.

use linearspan_core::{Error, Result};

use crate::csc::CscView;

/// Sentinel index representing no parent / empty list head.
pub(crate) const NONE: usize = usize::MAX;

/// Pattern extraction mode for shared symbolic analysis.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PatternMode {
    /// Symmetrize `A + A^T`, reading both upper and lower triangles (`row != col`).
    SymmetrizeBoth,
    /// Read strictly the lower triangle (`row > col` for off-diagonal graph), ignoring
    /// any entries in the strict upper triangle (`row < col`).
    LowerOnly,
}

/// Shared symbolic Cholesky factorization metadata for $P A P^\top = L L^\top$.
#[derive(Debug, Clone)]
pub(crate) struct SymbolicCholesky {
    /// Postordered fill-reducing permutation (`perm[k]` = original index eliminated at step `k`).
    pub(crate) perm: Vec<usize>,
    /// Inverse permutation (`inv_perm[orig] = k`, satisfying `inv_perm[perm[k]] == k`).
    pub(crate) inv_perm: Vec<usize>,
    /// Postordered elimination tree of $P A P^\top$ (`parent[k] > k` or `NONE` for roots).
    pub(crate) parent: Vec<usize>,
    /// CSC column pointers of $L$ (length `n + 1`, `l_col_ptr[n] == nnz(L)`).
    pub(crate) l_col_ptr: Vec<usize>,
}

/// Fill-reducing symmetric permutation computed by Approximate Minimum Degree (AMD).
///
/// For an $n \times n$ symmetric matrix $A$, permuting rows and columns by [`perm`](Self::perm)
/// forms `C = P A P^T` with `(P A P^T)_{k, m} = A_{perm[k], perm[m]}` and
/// inverse mapping `inv_perm[perm[k]] == k`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AmdOrder {
    perm: Vec<usize>,
    inv_perm: Vec<usize>,
    estimated_lnz: usize,
}

impl AmdOrder {
    /// Fill-reducing elimination order of length `n` (`perm[k]` is the original row/column
    /// index eliminated at pivot step `k`, so `(P A P^T)_{k, m} = A_{perm[k], perm[m]}`).
    #[inline]
    #[must_use]
    pub fn perm(&self) -> &[usize] {
        &self.perm
    }

    /// Inverse permutation of length `n` mapping original index `i` to its permuted pivot
    /// position `k = inv_perm[i]` (`inv_perm[perm[k]] == k`).
    #[inline]
    #[must_use]
    pub fn inv_perm(&self) -> &[usize] {
        &self.inv_perm
    }

    /// Exact number of nonzeros in the lower-triangular Cholesky factor $L$ of $P A P^\top$
    /// **including the $n$ diagonal entries** (assuming no exact numerical cancellation).
    ///
    /// Note: The strictly lower-triangular off-diagonal nonzero count is
    /// `self.estimated_lnz() - self.len()`, bounded above by `n * (n - 1) / 2`.
    #[inline]
    #[must_use]
    pub const fn estimated_lnz(&self) -> usize {
        self.estimated_lnz
    }

    /// Matrix dimension `n`.
    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        self.perm.len()
    }

    /// Returns `true` if `n == 0`.
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.perm.is_empty()
    }
}

/// Compute an Approximate Minimum Degree (AMD) fill-reducing ordering and exact symbolic
/// Cholesky nonzero count for an $n \times n$ CSC sparsity pattern `(col_ptr, row_idx)`.
///
/// The input pattern is symmetrized as $\text{pattern}(A + A^\top) \setminus \text{diag}$,
/// stripping diagonal entries and duplicate off-diagonal entries so lower-triangular,
/// upper-triangular, and full symmetric CSC patterns yield identical orderings.
///
/// # Errors
///
/// Returns:
/// - [`Error::InvalidInput`] if `n + 1` overflows, `col_ptr[0] != 0`, `col_ptr` is not
///   monotonically non-decreasing, or any row index in `row_idx` is `>= n`,
/// - [`Error::DimensionMismatch`] if `col_ptr.len() != n + 1` or `row_idx.len() != col_ptr[n]`, or
/// - [`Error::NumericalInstability`] if the symbolic factor nonzero count overflows `usize`.
pub fn amd_order(n: usize, col_ptr: &[usize], row_idx: &[usize]) -> Result<AmdOrder> {
    let sym = symbolic_analysis(n, col_ptr, row_idx, PatternMode::SymmetrizeBoth)?;
    let estimated_lnz = sym.l_col_ptr.get(n).copied().unwrap_or(0);
    Ok(AmdOrder {
        perm: sym.perm,
        inv_perm: sym.inv_perm,
        estimated_lnz,
    })
}

/// Compute an Approximate Minimum Degree (AMD) fill-reducing ordering from a validated
/// square [`CscView`].
///
/// # Errors
///
/// Returns [`Error::DimensionMismatch`] if `a` is not square, or propagates any symbolic
/// overflow error from [`amd_order`].
pub fn amd_order_csc(a: CscView<'_, f64>) -> Result<AmdOrder> {
    if a.nrows() != a.ncols() {
        return Err(Error::DimensionMismatch {
            context: "amd_order_csc matrix must be square".to_owned(),
            expected: a.nrows(),
            actual: a.ncols(),
        });
    }
    amd_order(a.nrows(), a.col_ptr(), a.row_idx())
}

/// Count exact symbolic strict-lower entries of L for a fixed elimination order.
///
/// `perm[k]` is the original variable eliminated at step `k`. As in [`amd_order`],
/// either triangle contributes edges, duplicates count once and diagonals are ignored.
/// For QDLDL admission in `alfars-book/src/controls.rs` (`docs/developer/specifications/sparse.md` §1.4), supply
/// the solver's actual KKT pattern and permutation. Other orders can have more fill.
///
/// # Errors
///
/// Returns [`Error::DimensionMismatch`] for inconsistent CSC or permutation lengths,
/// [`Error::InvalidInput`] for invalid CSC offsets, dimension overflow, out-of-range
/// indices or repeated permutation entries, and [`Error::NumericalInstability`] for
/// invalid or overflowing symbolic counts.
pub fn strict_lnz_for_order(
    n: usize,
    col_ptr: &[usize],
    row_idx: &[usize],
    perm: &[usize],
) -> Result<usize> {
    validate_csc_pattern(n, col_ptr, row_idx)?;
    let mut inv = inverse_order(n, perm)?;
    let (ptr, rows, _) = upper_pattern(n, col_ptr, row_idx, PatternMode::SymmetrizeBoth);
    let (_, counts) = postordered_counts(&ptr, &rows, &mut inv)?;
    counts.into_iter().try_fold(0, add_count)
}

fn inverse_order(n: usize, perm: &[usize]) -> Result<Vec<usize>> {
    if perm.len() != n {
        return Err(Error::DimensionMismatch {
            context: "elimination order length".to_owned(),
            expected: n,
            actual: perm.len(),
        });
    }
    let mut inv = vec![NONE; n];
    for (k, &orig) in perm.iter().enumerate() {
        if orig >= n || inv[orig] != NONE {
            return Err(Error::InvalidInput {
                detail: format!("out-of-range or repeated index perm[{k}] = {orig} for n={n}"),
            });
        }
        inv[orig] = k;
    }
    Ok(inv)
}

fn add_count(total: usize, count: usize) -> Result<usize> {
    total
        .checked_add(count)
        .ok_or_else(|| Error::NumericalInstability {
            detail: "symbolic factor nnz(L) overflowed usize".to_owned(),
        })
}

/// Run full AMD ordering, elimination tree construction, DFS postordering, and exact
/// column-count symbolic analysis using the specified [`PatternMode`].
pub(crate) fn symbolic_analysis(
    n: usize,
    col_ptr: &[usize],
    row_idx: &[usize],
    mode: PatternMode,
) -> Result<SymbolicCholesky> {
    validate_csc_pattern(n, col_ptr, row_idx)?;

    let (ptr, rows, degrees) = upper_pattern(n, col_ptr, row_idx, mode);
    let (adj_ptr, adj_idx) = symmetric_adjacency(&ptr, &rows, &degrees);
    let mut perm = run_amd_quotient_graph(n, &adj_ptr, &adj_idx);
    let mut inv_perm = inverse_order(n, &perm)?;
    let (parent, counts) = postordered_counts(&ptr, &rows, &mut inv_perm)?;
    for (orig, &k) in inv_perm.iter().enumerate() {
        perm[k] = orig;
    }

    let mut l_col_ptr = Vec::with_capacity(n + 1);
    let mut total = 0;
    l_col_ptr.push(total);
    for count in counts {
        total = add_count(total, count + 1)?;
        l_col_ptr.push(total);
    }
    Ok(SymbolicCholesky {
        perm,
        inv_perm,
        parent,
        l_col_ptr,
    })
}

/// A DFS postorder only reorders independent subtrees, preserving total fill.
/// Compose it into the inverse order and return the relabeled tree and strict counts.
fn postordered_counts(
    u_col_ptr: &[usize],
    u_row_idx: &[usize],
    inv_perm: &mut [usize],
) -> Result<(Vec<usize>, Vec<usize>)> {
    let n = inv_perm.len();
    let (ptr, rows) = permute_edges_triangle(n, u_col_ptr, u_row_idx, inv_perm, true);
    let raw_parent = etree(n, &ptr, &rows);
    let post = postorder_etree(&raw_parent);
    let mut inv_post = vec![0_usize; n];
    for (new_k, &raw_u) in post.iter().enumerate() {
        inv_post[raw_u] = new_k;
    }
    for k in inv_perm.iter_mut() {
        *k = inv_post[*k];
    }

    // Relabel elimination tree under topological postordering `post`.
    let mut parent = vec![NONE; n];
    for (raw_u, &raw_p) in raw_parent.iter().enumerate() {
        if raw_p != NONE {
            parent[inv_post[raw_u]] = inv_post[raw_p];
        }
    }

    let (ptr, rows) = permute_edges_triangle(n, u_col_ptr, u_row_idx, inv_perm, false);
    let counts = col_counts(n, &ptr, &rows, &parent)?;
    Ok((parent, counts))
}

/// Validate structural CSC pattern invariants (`col_ptr` length/monotonicity and `row_idx` bounds).
fn validate_csc_pattern(n: usize, col_ptr: &[usize], row_idx: &[usize]) -> Result<()> {
    let expected_ptr_len = n.checked_add(1).ok_or_else(|| Error::InvalidInput {
        detail: "CSC dimension n overflows usize when adding 1".to_owned(),
    })?;
    if col_ptr.len() != expected_ptr_len {
        return Err(Error::DimensionMismatch {
            context: "CSC col_ptr length".to_owned(),
            expected: expected_ptr_len,
            actual: col_ptr.len(),
        });
    }
    let first = *col_ptr.first().ok_or_else(|| Error::InvalidInput {
        detail: "CSC col_ptr cannot be empty".to_owned(),
    })?;
    if first != 0 {
        return Err(Error::InvalidInput {
            detail: format!("CSC col_ptr[0] must be 0, got {first}"),
        });
    }
    for col in 0..n {
        let cur = col_ptr[col];
        let next = col_ptr[col + 1];
        if next < cur {
            return Err(Error::InvalidInput {
                detail: format!(
                    "CSC col_ptr is not non-decreasing at column {col}: {cur} > {next}"
                ),
            });
        }
    }
    let nnz = col_ptr[n];
    if row_idx.len() != nnz {
        return Err(Error::DimensionMismatch {
            context: "CSC row_idx length".to_owned(),
            expected: nnz,
            actual: row_idx.len(),
        });
    }
    for (pos, &row) in row_idx.iter().enumerate() {
        if row >= n {
            return Err(Error::InvalidInput {
                detail: format!(
                    "CSC row index {row} at offset {pos} out of bounds for dimension n={n}"
                ),
            });
        }
    }
    Ok(())
}

/// Build deduplicated, sorted strict-upper CSC `(u_col_ptr, u_row_idx)` and vertex
/// degrees in strictly $O(n + \text{nnz})$ time.
///
/// Because canonical pairs `(u, v) = (min(r, c), max(r, c))` are bucketed by `u` and scanned
/// in increasing order `u = 0..n`, every column `v` of `U` receives unique `u < v` in strictly
/// increasing order regardless of whether the input was lower-only, upper-only, full symmetric,
/// unsorted, or contained duplicate entries.
fn upper_pattern(
    n: usize,
    col_ptr: &[usize],
    row_idx: &[usize],
    mode: PatternMode,
) -> (Vec<usize>, Vec<usize>, Vec<usize>) {
    // Pass 1: Bucket raw canonical pairs (u < v) by `u`.
    let mut bucket_counts = vec![0_usize; n];
    for col in 0..n {
        for &row in &row_idx[col_ptr[col]..col_ptr[col + 1]] {
            if row == col {
                continue;
            }
            if mode == PatternMode::LowerOnly && row < col {
                continue;
            }
            let u = row.min(col);
            bucket_counts[u] += 1;
        }
    }

    let mut bucket_ptr = vec![0_usize; n + 1];
    for i in 0..n {
        bucket_ptr[i + 1] = bucket_ptr[i] + bucket_counts[i];
    }
    let mut raw_v = vec![0_usize; bucket_ptr[n]];
    let mut write_cursor = bucket_ptr[..n].to_vec();
    for col in 0..n {
        for &row in &row_idx[col_ptr[col]..col_ptr[col + 1]] {
            if row == col {
                continue;
            }
            if mode == PatternMode::LowerOnly && row < col {
                continue;
            }
            let u = row.min(col);
            let v = row.max(col);
            let pos = write_cursor[u];
            raw_v[pos] = v;
            write_cursor[u] = pos + 1;
        }
    }

    // Pass 2: Deduplicate (u, v) via stamp array while counting degrees for `U` and `G`.
    let mut stamp = vec![0_usize; n];
    let mut u_counts = vec![0_usize; n];
    let mut deg = vec![0_usize; n];
    for u in 0..n {
        let tag = u + 1;
        for &v in &raw_v[bucket_ptr[u]..bucket_ptr[u + 1]] {
            if stamp[v] != tag {
                stamp[v] = tag;
                u_counts[v] += 1;
                deg[u] += 1;
                deg[v] += 1;
            }
        }
    }

    let mut u_col_ptr = vec![0_usize; n + 1];
    for v in 0..n {
        u_col_ptr[v + 1] = u_col_ptr[v] + u_counts[v];
    }
    let mut u_row_idx = vec![0_usize; u_col_ptr[n]];
    let mut u_write = u_col_ptr[..n].to_vec();

    stamp.fill(0);
    for u in 0..n {
        let tag = u + 1;
        for &v in &raw_v[bucket_ptr[u]..bucket_ptr[u + 1]] {
            if stamp[v] != tag {
                stamp[v] = tag;
                let pos = u_write[v];
                u_row_idx[pos] = u;
                u_write[v] = pos + 1;
            }
        }
    }

    (u_col_ptr, u_row_idx, deg)
}

fn symmetric_adjacency(
    u_col_ptr: &[usize],
    u_row_idx: &[usize],
    deg: &[usize],
) -> (Vec<usize>, Vec<usize>) {
    let n = deg.len();
    // Pass 3: Materialize sorted symmetric adjacency `G = U + U^T` from sorted `U`.
    let mut adj_ptr = vec![0_usize; n + 1];
    for i in 0..n {
        adj_ptr[i + 1] = adj_ptr[i] + deg[i];
    }
    let mut adj_idx = vec![0_usize; adj_ptr[n]];
    let mut adj_write = adj_ptr[..n].to_vec();

    // First copy neighbors `< v` into `adj[v]` (already sorted in `U`).
    for v in 0..n {
        let slice = &u_row_idx[u_col_ptr[v]..u_col_ptr[v + 1]];
        let dst = adj_write[v];
        adj_idx[dst..(dst + slice.len())].copy_from_slice(slice);
        adj_write[v] = dst + slice.len();
    }
    // Next scatter `v` into `adj[u]` for `v = 0..n` (appends neighbors `> u` in increasing order).
    for v in 0..n {
        for &u in &u_row_idx[u_col_ptr[v]..u_col_ptr[v + 1]] {
            let pos = adj_write[u];
            adj_idx[pos] = v;
            adj_write[u] = pos + 1;
        }
    }

    (adj_ptr, adj_idx)
}

/// Permute undirected edges stored in strict-upper CSC `(u_col_ptr, u_row_idx)` into either
/// the strict-upper (`upper = true`, column `hi` stores `lo < hi`) or strict-lower
/// (`upper = false`, column `lo` stores `hi > lo`) CSC of $P A P^\top$.
fn permute_edges_triangle(
    n: usize,
    u_col_ptr: &[usize],
    u_row_idx: &[usize],
    inv_perm: &[usize],
    upper: bool,
) -> (Vec<usize>, Vec<usize>) {
    let mut counts = vec![0_usize; n];
    for orig_v in 0..n {
        let pv = inv_perm[orig_v];
        for &orig_u in &u_row_idx[u_col_ptr[orig_v]..u_col_ptr[orig_v + 1]] {
            let pu = inv_perm[orig_u];
            let col = if upper { pu.max(pv) } else { pu.min(pv) };
            counts[col] += 1;
        }
    }
    let mut ptr = vec![0_usize; n + 1];
    for k in 0..n {
        ptr[k + 1] = ptr[k] + counts[k];
    }
    let mut idx = vec![0_usize; ptr[n]];
    let mut write = ptr[..n].to_vec();
    for orig_v in 0..n {
        let pv = inv_perm[orig_v];
        for &orig_u in &u_row_idx[u_col_ptr[orig_v]..u_col_ptr[orig_v + 1]] {
            let pu = inv_perm[orig_u];
            let (col, row) = if upper {
                (pu.max(pv), pu.min(pv))
            } else {
                (pu.min(pv), pu.max(pv))
            };
            let pos = write[col];
            idx[pos] = row;
            write[col] = pos + 1;
        }
    }
    (ptr, idx)
}

/// Compute the exact elimination tree of a symmetric $n \times n$ matrix from its
/// strict-upper CSC pattern (`upper_row_idx` in column `k` contains `i < k`).
///
/// Implements Liu's virtual path-compression algorithm (`cs_etree`, Davis 2006 §4.2).
/// Returns `parent` of length `n` where `parent[j] > j`, or `NONE` if `j` is a root.
pub(crate) fn etree(n: usize, upper_col_ptr: &[usize], upper_row_idx: &[usize]) -> Vec<usize> {
    let mut parent = vec![NONE; n];
    let mut ancestor = vec![NONE; n];

    for k in 0..n {
        for &i in &upper_row_idx[upper_col_ptr[k]..upper_col_ptr[k + 1]] {
            let mut r = i;
            while r != NONE && r < k {
                let next_r = ancestor[r];
                ancestor[r] = k;
                if next_r == NONE {
                    parent[r] = k;
                    break;
                }
                r = next_r;
            }
        }
    }
    parent
}

/// Compute an iterative topological DFS postordering of an elimination forest `parent`.
///
/// Children and roots are visited in increasing index order so an already-postordered
/// elimination forest produces the identity `[0, 1, ..., n - 1]`. Uses an explicit heap
/// stack so deep path trees cannot overflow the call stack.
pub(crate) fn postorder_etree(parent: &[usize]) -> Vec<usize> {
    let n = parent.len();
    if n == 0 {
        return Vec::new();
    }

    let mut head_child = vec![NONE; n];
    let mut sibling = vec![NONE; n];
    let mut first_root = NONE;
    let mut root_next = vec![NONE; n];

    // Iterate downwards so singly linked child/root lists stay sorted in ascending order.
    for j in (0..n).rev() {
        let p = parent[j];
        if p == NONE {
            root_next[j] = first_root;
            first_root = j;
        } else {
            sibling[j] = head_child[p];
            head_child[p] = j;
        }
    }

    let mut post = Vec::with_capacity(n);
    let mut stack = Vec::with_capacity(n);
    let mut root = first_root;
    while root != NONE {
        stack.push(root);
        while let Some(&v) = stack.last() {
            let c = head_child[v];
            if c != NONE {
                head_child[v] = sibling[c];
                stack.push(c);
            } else {
                stack.pop();
                post.push(v);
            }
        }
        root = root_next[root];
    }
    post
}

/// Compute exact symbolic Cholesky column nonzero counts (excluding the diagonal) for a
/// postordered symmetric $n \times n$ matrix given its strict-lower CSC pattern
/// (`lower_row_idx` in column `j` contains unique `i > j`) and postordered `parent`.
///
/// Implements Gilbert–Ng–Peyton (1994) / Davis CSparse `cs_counts` (Davis 2006 §4.6).
fn col_counts(
    n: usize,
    lower_col_ptr: &[usize],
    lower_row_idx: &[usize],
    parent: &[usize],
) -> Result<Vec<usize>> {
    // Smallest descendant `first[j]` in postordered elimination tree `T`:
    // subtree(j) occupies the contiguous interval `[first[j]..=j]`.
    let mut first = vec![NONE; n];
    for k in 0..n {
        let mut j = k;
        while j != NONE && first[j] == NONE {
            first[j] = k;
            j = parent[j];
        }
    }

    let mut maxfirst = vec![NONE; n];
    let mut prevleaf = vec![NONE; n];
    let mut ancestor: Vec<usize> = (0..n).collect();
    let mut delta = vec![0_isize; n];

    for j in 0..n {
        let fj = first[j];
        for &i in &lower_row_idx[lower_col_ptr[j]..lower_col_ptr[j + 1]] {
            if i <= j {
                continue;
            }
            // Check whether `j` is a new leaf of row subtree `T_i`.
            if maxfirst[i] == NONE {
                maxfirst[i] = fj;
                prevleaf[i] = j;
                delta[j] += 1;
                delta[i] -= 1;
            } else if fj > maxfirst[i] {
                maxfirst[i] = fj;
                let jprev = prevleaf[i];
                prevleaf[i] = j;
                let lca = union_find_root(jprev, &mut ancestor);
                delta[j] += 1;
                delta[lca] -= 1;
            }
        }
        if parent[j] != NONE {
            ancestor[j] = parent[j];
        }
    }

    // Accumulate subtree weights bottom-up along postordered `parent`.
    for j in 0..n {
        let p = parent[j];
        if p != NONE {
            delta[p] += delta[j];
        }
    }

    delta
        .into_iter()
        .map(|count| {
            usize::try_from(count).map_err(|_| Error::NumericalInstability {
                detail: "negative symbolic factor column count".to_owned(),
            })
        })
        .collect()
}

/// Disjoint-set `find` with iterative path halving for Tarjan LCA queries in [`col_counts`].
#[inline]
fn union_find_root(mut u: usize, ancestor: &mut [usize]) -> usize {
    let mut root = u;
    while ancestor[root] != root {
        root = ancestor[root];
    }
    while u != root {
        let next = ancestor[u];
        ancestor[u] = root;
        u = next;
    }
    root
}

// ---------------------------------------------------------------------------
// Quotient-Graph Approximate Minimum Degree (Amestoy, Davis & Duff 1996/2004)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum NodeState {
    /// Active principal supervariable in the quotient graph.
    Supervar,
    /// Eliminated pivot currently acting as an unabsorbed clique element.
    Element,
    /// Absorbed element (or initially isolated / dense vertex excluded from active graph).
    Absorbed,
    /// Non-principal supervariable merged into an indistinguishable principal supervariable.
    Merged,
}

/// SplitMix64 finalizer used for order-independent 64-bit supervariable set hashing.
#[inline]
const fn mix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

/// Advance a `u32` stamp counter, clearing `marks` on wrap-around so overflow is impossible.
#[inline]
fn next_stamp(tag: &mut u32, marks: &mut [u32]) -> u32 {
    if *tag == u32::MAX {
        marks.fill(0);
        *tag = 1;
    } else {
        *tag += 1;
    }
    *tag
}

/// Degree-bucket doubly linked list for $O(1)$ minimum-degree pivot selection and updates.
struct DegreeBuckets {
    head: Vec<usize>,
    prev: Vec<usize>,
    next: Vec<usize>,
    in_bucket: Vec<bool>,
    min_deg: usize,
}

impl DegreeBuckets {
    fn new(n: usize) -> Self {
        Self {
            head: vec![NONE; n],
            prev: vec![NONE; n],
            next: vec![NONE; n],
            in_bucket: vec![false; n],
            min_deg: 0,
        }
    }

    #[inline]
    fn insert(&mut self, v: usize, d: usize) {
        let bucket = d.min(self.head.len().saturating_sub(1));
        let old_head = self.head[bucket];
        self.prev[v] = NONE;
        self.next[v] = old_head;
        if old_head != NONE {
            self.prev[old_head] = v;
        }
        self.head[bucket] = v;
        self.in_bucket[v] = true;
        if bucket < self.min_deg {
            self.min_deg = bucket;
        }
    }

    #[inline]
    fn remove(&mut self, v: usize, d: usize) {
        if !self.in_bucket[v] {
            return;
        }
        let bucket = d.min(self.head.len().saturating_sub(1));
        let p = self.prev[v];
        let nx = self.next[v];
        if p == NONE {
            self.head[bucket] = nx;
        } else {
            self.next[p] = nx;
        }
        if nx != NONE {
            self.prev[nx] = p;
        }
        self.prev[v] = NONE;
        self.next[v] = NONE;
        self.in_bucket[v] = false;
    }

    #[inline]
    fn pop_min(&mut self) -> Option<usize> {
        let n = self.head.len();
        while self.min_deg < n && self.head[self.min_deg] == NONE {
            self.min_deg += 1;
        }
        if self.min_deg >= n {
            // Defensive fallback scan in case min_deg overshot.
            self.min_deg = 0;
            while self.min_deg < n && self.head[self.min_deg] == NONE {
                self.min_deg += 1;
            }
            if self.min_deg >= n {
                return None;
            }
        }
        let v = self.head[self.min_deg];
        let d = self.min_deg;
        self.remove(v, d);
        Some(v)
    }
}

/// Garbage-collect dead fragments from quotient-graph workspace `iw` using double-buffer copy.
fn compact_iw(
    n: usize,
    state: &[NodeState],
    pstart: &mut [usize],
    plen: &[usize],
    cap: &mut [usize],
    iw: &mut Vec<usize>,
    iw_scratch: &mut Vec<usize>,
) -> usize {
    if iw_scratch.len() < iw.len() {
        iw_scratch.resize(iw.len(), 0);
    }
    let mut write_pos = 0_usize;
    for v in 0..n {
        if matches!(state[v], NodeState::Supervar | NodeState::Element) {
            let len = plen[v];
            if len > 0 {
                let src = pstart[v];
                iw_scratch[write_pos..(write_pos + len)].copy_from_slice(&iw[src..(src + len)]);
                pstart[v] = write_pos;
                cap[v] = len;
                write_pos += len;
            } else {
                pstart[v] = 0;
                cap[v] = 0;
            }
        } else {
            pstart[v] = 0;
            cap[v] = 0;
        }
    }
    core::mem::swap(iw, iw_scratch);
    write_pos
}

/// Ensure workspace `iw` has at least `needed` contiguous free slots at `iw_free`,
/// compacting garbage first and growing `iw` only if still insufficient.
#[inline]
#[allow(
    clippy::too_many_arguments,
    reason = "internal quotient-graph workspace state arrays"
)]
fn reserve_iw_segment(
    needed: usize,
    iw_free: &mut usize,
    n: usize,
    state: &[NodeState],
    pstart: &mut [usize],
    plen: &[usize],
    cap: &mut [usize],
    iw: &mut Vec<usize>,
    iw_scratch: &mut Vec<usize>,
) -> usize {
    if *iw_free + needed > iw.len() {
        *iw_free = compact_iw(n, state, pstart, plen, cap, iw, iw_scratch);
        if *iw_free + needed > iw.len() {
            let new_len = (*iw_free + needed).max(iw.len() + (iw.len() / 2) + n + 16);
            iw.resize(new_len, 0);
        }
    }
    let start = *iw_free;
    *iw_free += needed;
    start
}

/// Test exact equality of `(E_i, A_i)` and `(E_j, A_j)` for supervariables `i, j` in `L_p`
/// having identical `(elen, plen, hash64)`.
#[inline]
#[allow(
    clippy::too_many_arguments,
    reason = "internal quotient-graph adjacency comparison"
)]
fn are_supervars_indistinguishable(
    i: usize,
    j: usize,
    pstart: &[usize],
    elen: &[usize],
    plen: &[usize],
    iw: &[usize],
    mark: &mut [u32],
    mark_tag: &mut u32,
) -> bool {
    let ei = elen[i];
    let pi = plen[i];
    let bi = pstart[i];
    let bj = pstart[j];

    if ei > 0 {
        let tag_e = next_stamp(mark_tag, mark);
        for &e in &iw[bi..(bi + ei)] {
            mark[e] = tag_e;
        }
        for &e in &iw[bj..(bj + ei)] {
            if mark[e] != tag_e {
                return false;
            }
        }
    }

    if pi > ei {
        let tag_v = next_stamp(mark_tag, mark);
        for &v in &iw[(bi + ei)..(bi + pi)] {
            mark[v] = tag_v;
        }
        for &v in &iw[(bj + ei)..(bj + pi)] {
            if mark[v] != tag_v {
                return false;
            }
        }
    }

    true
}

/// Run Amestoy–Davis–Duff quotient-graph AMD on clean symmetric adjacency `(adj_ptr, adj_idx)`.
///
/// Returns `raw_perm` of length `n` containing each index `0..n` once in AMD elimination order.
fn run_amd_quotient_graph(n: usize, adj_ptr: &[usize], adj_idx: &[usize]) -> Vec<usize> {
    if n <= 1 {
        return (0..n).collect();
    }

    // SuiteSparse AMD dense-vertex threshold: max(16, 10 * floor(sqrt(n))).
    let dense_threshold = 16_usize.max(10_usize.saturating_mul(n.isqrt()));
    let mut is_dense = vec![false; n];
    let mut dense_nodes = Vec::new();
    for v in 0..n {
        if adj_ptr[v + 1] - adj_ptr[v] > dense_threshold {
            is_dense[v] = true;
            dense_nodes.push(v);
        }
    }

    let total_edges = adj_ptr[n];
    let init_iw_cap = total_edges + (total_edges / 5) + (2 * n) + 16;
    let mut iw = vec![0_usize; init_iw_cap];
    let mut iw_scratch: Vec<usize> = Vec::new();
    let mut iw_free = 0_usize;

    let mut state = vec![NodeState::Absorbed; n];
    let mut pstart = vec![0_usize; n];
    let mut elen = vec![0_usize; n];
    let mut plen = vec![0_usize; n];
    let mut cap = vec![0_usize; n];
    let mut nv = vec![0_usize; n];
    let mut deg = vec![0_usize; n];
    let mut elem_mass = vec![0_usize; n];

    // Singly linked member list per active supervariable (head is always `i` itself)
    // for O(1) supervariable merging.
    let mut member_tail: Vec<usize> = (0..n).collect();
    let mut member_next = vec![NONE; n];

    let mut buckets = DegreeBuckets::new(n);
    let mut raw_perm = Vec::with_capacity(n);
    let mut n_active = 0_usize;

    // Populate initial quotient graph with non-dense edges; eliminate degree-0 vertices upfront.
    for v in 0..n {
        if is_dense[v] {
            continue;
        }
        let start = iw_free;
        for &u in &adj_idx[adj_ptr[v]..adj_ptr[v + 1]] {
            if !is_dense[u] {
                iw[iw_free] = u;
                iw_free += 1;
            }
        }
        let d = iw_free - start;
        if d == 0 {
            // Isolated in the non-dense subgraph: eliminate immediately with zero fill.
            raw_perm.push(v);
        } else {
            state[v] = NodeState::Supervar;
            pstart[v] = start;
            elen[v] = 0;
            plen[v] = d;
            cap[v] = d;
            nv[v] = 1;
            deg[v] = d;
            buckets.insert(v, d);
            n_active += 1;
        }
    }

    let mut mark = vec![0_u32; n];
    let mut mark_tag = 0_u32;
    let mut e_stamp = vec![0_u32; n];
    let mut e_tag = 0_u32;
    let mut e_rem_mass = vec![0_usize; n];

    let mut hash_head = vec![NONE; n];
    let mut hash_next = vec![NONE; n];
    let mut hash64 = vec![0_u64; n];
    let mut touched_buckets = Vec::with_capacity(64);
    let mut lp = Vec::with_capacity(64);

    let mut nel = 0_usize;
    while nel < n_active {
        let Some(p) = buckets.pop_min() else {
            break;
        };
        if state[p] != NodeState::Supervar {
            continue;
        }

        // 1. Eliminate principal supervariable `p` (emitting all merged original members).
        let nv_p = nv[p];
        let mut cur_member = p;
        while cur_member != NONE {
            raw_perm.push(cur_member);
            cur_member = member_next[cur_member];
        }
        nel += nv_p;
        nv[p] = 0;
        state[p] = NodeState::Element;

        // 2. Form reach `L_p = (A_p U_{e in E_p} L_e) \ {p}` and absorb all `e in E_p`.
        lp.clear();
        let p_tag = next_stamp(&mut mark_tag, &mut mark);
        mark[p] = p_tag;

        let p_base = pstart[p];
        let p_elen = elen[p];
        let p_plen = plen[p];

        for idx in p_base..(p_base + p_elen) {
            let e = iw[idx];
            if state[e] != NodeState::Element {
                continue;
            }
            let e_base = pstart[e];
            let e_len = plen[e];
            for &j in &iw[e_base..(e_base + e_len)] {
                if state[j] == NodeState::Supervar && mark[j] != p_tag {
                    mark[j] = p_tag;
                    lp.push(j);
                }
            }
            // Element absorption: L_e \subseteq L_p, so `e` is absorbed into `p`.
            state[e] = NodeState::Absorbed;
            plen[e] = 0;
            elen[e] = 0;
        }

        for &j in &iw[(p_base + p_elen)..(p_base + p_plen)] {
            if state[j] == NodeState::Supervar && mark[j] != p_tag {
                mark[j] = p_tag;
                lp.push(j);
            }
        }

        plen[p] = 0;
        elen[p] = 0;

        if lp.is_empty() {
            state[p] = NodeState::Absorbed;
            continue;
        }

        // Remove all `i in L_p` from their old degree buckets and compute total mass `|L_p|`.
        let mut lp_mass = 0_usize;
        for &i in &lp {
            buckets.remove(i, deg[i]);
            lp_mass += nv[i];
        }

        // 3. Prune dead elements and covered variables from each `i in L_p`,
        //    computing `e_rem_mass[e] = |L_e \ L_p|` for every surviving adjacent element.
        let cur_e_tag = next_stamp(&mut e_tag, &mut e_stamp);
        for &i in &lp {
            let base = pstart[i];
            let old_ei = elen[i];
            let old_pi = plen[i];
            let nvi = nv[i];

            let mut w_e = 0_usize;
            for idx in base..(base + old_ei) {
                let e = iw[idx];
                if state[e] == NodeState::Element {
                    iw[base + w_e] = e;
                    w_e += 1;
                    if e_stamp[e] != cur_e_tag {
                        e_stamp[e] = cur_e_tag;
                        e_rem_mass[e] = elem_mass[e];
                    }
                    e_rem_mass[e] = e_rem_mass[e].saturating_sub(nvi);
                }
            }

            let mut w_v = w_e;
            for idx in (base + old_ei)..(base + old_pi) {
                let v = iw[idx];
                if state[v] == NodeState::Supervar && mark[v] != p_tag {
                    iw[base + w_v] = v;
                    w_v += 1;
                }
            }

            elen[i] = w_e;
            plen[i] = w_v;
        }

        // 4. Aggressive element absorption (`|L_e \ L_p| == 0`), ADD96 approximate external
        //    degree update, and order-independent 64-bit hash bucket insertion.
        let rem_active = n_active.saturating_sub(nel);
        for &i in &lp {
            let base = pstart[i];
            let cur_ei = elen[i];
            let cur_pi = plen[i];
            let nvi = nv[i];
            let lp_minus_i = lp_mass.saturating_sub(nvi);

            let mut w_e = 0_usize;
            let mut ext_deg = lp_minus_i;
            let mut h = 0_u64;

            for idx in base..(base + cur_ei) {
                let e = iw[idx];
                if state[e] == NodeState::Element {
                    let rem = e_rem_mass[e];
                    if rem == 0 {
                        // Aggressive absorption: L_e \subseteq L_p.
                        state[e] = NodeState::Absorbed;
                        plen[e] = 0;
                    } else {
                        iw[base + w_e] = e;
                        w_e += 1;
                        ext_deg = ext_deg.saturating_add(rem);
                        h = h.wrapping_add(mix64(e as u64));
                    }
                }
            }

            let mut w_v = w_e;
            for idx in (base + cur_ei)..(base + cur_pi) {
                let v = iw[idx];
                iw[base + w_v] = v;
                w_v += 1;
                ext_deg = ext_deg.saturating_add(nv[v]);
                h = h.wrapping_add(mix64((v + n) as u64));
            }

            elen[i] = w_e;
            plen[i] = w_v;

            let max_deg = rem_active.saturating_sub(nvi);
            let prev_bound = deg[i].saturating_sub(nv_p).saturating_add(lp_minus_i);
            deg[i] = ext_deg.min(prev_bound).min(max_deg);

            hash64[i] = h;
            let bucket = (h as usize) % n;
            if hash_head[bucket] == NONE {
                touched_buckets.push(bucket);
            }
            hash_next[i] = hash_head[bucket];
            hash_head[bucket] = i;
        }

        // 5. Supervariable detection and merging inside touched hash buckets.
        for &bucket in &touched_buckets {
            let mut i = hash_head[bucket];
            hash_head[bucket] = NONE;
            while i != NONE {
                let next_i = hash_next[i];
                if state[i] == NodeState::Supervar {
                    let mut prev_j = i;
                    let mut j = next_i;
                    while j != NONE {
                        let next_j = hash_next[j];
                        if state[j] == NodeState::Supervar
                            && elen[i] == elen[j]
                            && plen[i] == plen[j]
                            && hash64[i] == hash64[j]
                            && are_supervars_indistinguishable(
                                i,
                                j,
                                &pstart,
                                &elen,
                                &plen,
                                &iw,
                                &mut mark,
                                &mut mark_tag,
                            )
                        {
                            // Merge indistinguishable supervariable `j` into principal `i`.
                            let i_tail = member_tail[i];
                            member_next[i_tail] = j;
                            member_tail[i] = member_tail[j];

                            let nvj = nv[j];
                            nv[i] += nvj;
                            deg[i] = deg[i].saturating_sub(nvj);

                            nv[j] = 0;
                            state[j] = NodeState::Merged;
                            plen[j] = 0;
                            elen[j] = 0;
                            hash_next[prev_j] = next_j;
                        } else {
                            prev_j = j;
                        }
                        j = next_j;
                    }
                }
                i = next_i;
            }
        }
        touched_buckets.clear();

        // 6. Finalize surviving `L_p`, append element `p` to each `i in L_p`, and re-bucket.
        lp.retain(|&i| state[i] == NodeState::Supervar);

        if lp.len() <= 1 {
            // A singleton clique adds zero external edges; absorb `p` immediately.
            state[p] = NodeState::Absorbed;
            plen[p] = 0;
            if let Some(&only) = lp.first() {
                buckets.insert(only, deg[only]);
            }
            continue;
        }

        for &i in &lp {
            let pi = plen[i];
            if pi == cap[i] {
                let new_cap = (pi + 1).max(pi + (pi / 2));
                let new_start = reserve_iw_segment(
                    new_cap,
                    &mut iw_free,
                    n,
                    &state,
                    &mut pstart,
                    &plen,
                    &mut cap,
                    &mut iw,
                    &mut iw_scratch,
                );
                let old_start = pstart[i];
                if pi > 0 {
                    iw.copy_within(old_start..(old_start + pi), new_start);
                }
                pstart[i] = new_start;
                cap[i] = new_cap;
            }
            let base = pstart[i];
            let ei = elen[i];
            if pi > ei {
                iw[base + pi] = iw[base + ei];
            }
            iw[base + ei] = p;
            elen[i] = ei + 1;
            plen[i] = pi + 1;

            buckets.insert(i, deg[i]);
        }

        let lp_len = lp.len();
        let p_new_start = reserve_iw_segment(
            lp_len,
            &mut iw_free,
            n,
            &state,
            &mut pstart,
            &plen,
            &mut cap,
            &mut iw,
            &mut iw_scratch,
        );
        iw[p_new_start..(p_new_start + lp_len)].copy_from_slice(&lp);
        pstart[p] = p_new_start;
        plen[p] = lp_len;
        elen[p] = 0;
        cap[p] = lp_len;
        elem_mass[p] = lp_mass;
    }

    // Defensive sweep in case any active supervariable remained unpopped.
    for (v, st) in state.iter_mut().enumerate() {
        if *st == NodeState::Supervar {
            let mut cur_member = v;
            while cur_member != NONE {
                raw_perm.push(cur_member);
                cur_member = member_next[cur_member];
            }
            *st = NodeState::Absorbed;
        }
    }

    // Order deferred dense vertices last.
    raw_perm.extend_from_slice(&dense_nodes);
    raw_perm
}

#[cfg(test)]
mod tests {
    use super::{AmdOrder, amd_order, amd_order_csc, strict_lnz_for_order};
    use crate::csc::CscMat;
    use linearspan_core::Error;

    fn assert_valid_permutation(order: &AmdOrder, n: usize) {
        assert_eq!(order.len(), n);
        assert_eq!(order.is_empty(), n == 0);
        assert_eq!(order.perm().len(), n);
        assert_eq!(order.inv_perm().len(), n);
        let mut seen = vec![false; n];
        for (k, &orig) in order.perm().iter().enumerate() {
            assert!(orig < n, "perm[{k}] = {orig} out of bounds for n={n}");
            assert!(!seen[orig], "duplicate index {orig} in perm");
            seen[orig] = true;
            assert_eq!(order.inv_perm()[orig], k);
        }
    }

    /// Build 2D `gx x gy` 5-point Dirichlet grid Laplacian CSC (full symmetric).
    fn build_grid_laplacian(gx: usize, gy: usize) -> CscMat {
        let n = gx * gy;
        let mut triplets = Vec::with_capacity(5 * n);
        for y in 0..gy {
            for x in 0..gx {
                let u = y * gx + x;
                triplets.push((u, u, 4.5));
                if x + 1 < gx {
                    let v = y * gx + (x + 1);
                    triplets.push((u, v, -1.0));
                    triplets.push((v, u, -1.0));
                }
                if y + 1 < gy {
                    let v = (y + 1) * gx + x;
                    triplets.push((u, v, -1.0));
                    triplets.push((v, u, -1.0));
                }
            }
        }
        CscMat::from_triplets(n, n, &triplets).unwrap()
    }

    #[test]
    fn amd_empty_and_singleton_and_disconnected_graphs() {
        let empty = amd_order(0, &[0], &[]).unwrap();
        assert_valid_permutation(&empty, 0);
        assert_eq!(empty.estimated_lnz(), 0);

        let single = amd_order(1, &[0, 1], &[0]).unwrap();
        assert_valid_permutation(&single, 1);
        assert_eq!(single.perm(), &[0]);
        assert_eq!(single.estimated_lnz(), 1);

        // Disconnected graph: isolated vertices {0, 3}, edge {1, 4}, triangle {2, 5, 6}
        let n = 7;
        let triplets = [
            (0, 0, 2.0),
            (3, 3, 2.0),
            (1, 1, 4.0),
            (4, 4, 4.0),
            (1, 4, -1.0),
            (4, 1, -1.0),
            (2, 2, 5.0),
            (5, 5, 5.0),
            (6, 6, 5.0),
            (2, 5, -1.0),
            (5, 2, -1.0),
            (5, 6, -1.0),
            (6, 5, -1.0),
            (2, 6, -1.0),
            (6, 2, -1.0),
        ];
        let mat = CscMat::from_triplets(n, n, &triplets).unwrap();
        let ord = amd_order_csc(mat.as_view()).unwrap();
        assert_valid_permutation(&ord, n);
        // Exact fill: 7 diagonals + 1 edge {1,4} + 3 triangle edges {2,5,6} = 11
        assert_eq!(ord.estimated_lnz(), 11);
    }

    #[test]
    fn amd_2d_grid_laplacians_strictly_beat_natural_ordering() {
        for (gx, gy) in [(10, 10), (20, 20)] {
            let mat = build_grid_laplacian(gx, gy);
            let n = mat.nrows();
            let ord = amd_order_csc(mat.as_view()).unwrap();
            assert_valid_permutation(&ord, n);

            let natural: Vec<usize> = (0..n).collect();
            let natural_lnz =
                n + strict_lnz_for_order(n, mat.col_ptr(), mat.row_idx(), &natural).unwrap();

            assert!(
                ord.estimated_lnz() < natural_lnz,
                "{gx}x{gy} grid: AMD lnz={} was not strictly less than natural lnz={natural_lnz}",
                ord.estimated_lnz()
            );
            // Verify AMD achieves substantial fill reduction (> 30% fewer nonzeros on 20x20).
            if gx == 20 {
                assert!(
                    ord.estimated_lnz() * 100 < natural_lnz * 70,
                    "20x20 grid: expected >30% fill reduction, got AMD={} vs natural={natural_lnz}",
                    ord.estimated_lnz()
                );
            }
        }
    }

    #[test]
    fn amd_star_arrow_graph_orders_hub_last_with_zero_fill() {
        // Test both below dense threshold (n = 25) and above dense threshold (n = 500).
        for n in [25_usize, 500_usize] {
            let mut triplets = Vec::with_capacity(3 * n);
            triplets.push((0, 0, (n as f64) + 5.0));
            for i in 1..n {
                triplets.push((i, i, 3.0));
                triplets.push((0, i, -0.5));
                triplets.push((i, 0, -0.5));
            }
            let mat = CscMat::from_triplets(n, n, &triplets).unwrap();
            let ord = amd_order_csc(mat.as_view()).unwrap();
            assert_valid_permutation(&ord, n);

            // Zero fill-in: n diagonals + (n - 1) hub edges = 2n - 1
            // (whereas natural ordering with hub 0 first creates a dense clique: n*(n+1)/2).
            assert_eq!(ord.estimated_lnz(), 2 * n - 1);
            // Below dense_threshold (n=25), after n-2 leaves are eliminated only a symmetric
            // 2-node edge {0, last_leaf} remains (both degree 1), so hub 0 is at >= n - 2;
            // above dense_threshold (n=500), dense-row deferral places hub 0 strictly at n - 1.
            assert!(
                ord.inv_perm()[0] >= n - 2,
                "hub 0 eliminated too early at {} for n={n}",
                ord.inv_perm()[0]
            );
            if n >= 500 {
                assert_eq!(
                    ord.perm()[n - 1],
                    0,
                    "dense hub 0 should be ordered strictly last for n={n}"
                );
            }

            let natural: Vec<usize> = (0..n).collect();
            let natural_lnz =
                n + strict_lnz_for_order(n, mat.col_ptr(), mat.row_idx(), &natural).unwrap();
            assert_eq!(natural_lnz, n * (n + 1) / 2);
        }
    }

    #[test]
    fn amd_block_arrow_kkt_pattern_bounds_fill_cleanly() {
        // Portfolio optimization KKT block-arrow pattern:
        // 120 primal variables (diagonal block) coupled to 12 global factor/budget constraints
        // at the front (indices 0..12), so natural ordering would densify all 120 variables!
        let n_global = 12_usize;
        let n_assets = 120_usize;
        let dim = n_global + n_assets;

        let mut triplets = Vec::new();
        for i in 0..dim {
            triplets.push((i, i, 10.0));
        }
        for g in 0..n_global {
            for a in 0..n_assets {
                let col = n_global + a;
                // Dense factor rows (g < 8) + sector-sparse rows (g >= 8)
                if g < 8 || (a % 4 == g - 8) {
                    triplets.push((g, col, 0.2));
                    triplets.push((col, g, 0.2));
                }
            }
        }
        let mat = CscMat::from_triplets(dim, dim, &triplets).unwrap();
        let ord = amd_order_csc(mat.as_view()).unwrap();
        assert_valid_permutation(&ord, dim);

        let natural: Vec<usize> = (0..dim).collect();
        let natural_lnz =
            dim + strict_lnz_for_order(dim, mat.col_ptr(), mat.row_idx(), &natural).unwrap();

        // Natural ordering creates a dense 120x120 clique (> 7,000 nonzeros),
        // whereas AMD orders the 120 diagonal variables before the coupling constraints (< 1,500 nonzeros).
        assert!(natural_lnz > 7_000, "natural_lnz={natural_lnz}");
        assert!(
            ord.estimated_lnz() < 1_500,
            "KKT AMD fill too high: {}",
            ord.estimated_lnz()
        );
    }

    #[test]
    fn amd_lower_only_upper_only_and_full_symmetric_are_identical() {
        let full = build_grid_laplacian(7, 6);
        let n = full.nrows();

        let mut lower_triplets = Vec::new();
        let mut upper_triplets = Vec::new();
        for col in 0..n {
            if let Some((rows, vals)) = full.col_entries(col) {
                for (&row, &val) in rows.iter().zip(vals.iter()) {
                    if row > col {
                        // Strict lower only (no diagonal!) to also verify diagonal stripping.
                        lower_triplets.push((row, col, val));
                    }
                    if row <= col {
                        // Upper + diagonal (matching alfa.rs KKT preflight convention).
                        upper_triplets.push((row, col, val));
                    }
                }
            }
        }

        let lower = CscMat::from_triplets(n, n, &lower_triplets).unwrap();
        let upper = CscMat::from_triplets(n, n, &upper_triplets).unwrap();

        let ord_full = amd_order_csc(full.as_view()).unwrap();
        let ord_lower = amd_order_csc(lower.as_view()).unwrap();
        let ord_upper = amd_order_csc(upper.as_view()).unwrap();

        assert_eq!(ord_full, ord_lower);
        assert_eq!(ord_full, ord_upper);
    }

    #[test]
    fn symbolic_count_overflow_fails_closed() {
        assert!(matches!(
            super::add_count(usize::MAX, 1),
            Err(Error::NumericalInstability { .. })
        ));
    }

    #[test]
    fn amd_rejects_invalid_csc_patterns() {
        assert!(matches!(
            amd_order(2, &[0, 0], &[]),
            Err(Error::DimensionMismatch {
                expected: 3,
                actual: 2,
                ..
            })
        ));
        assert!(matches!(
            amd_order(2, &[1, 1, 1], &[]),
            Err(Error::InvalidInput { .. })
        ));
        assert!(matches!(
            amd_order(2, &[0, 2, 1], &[0, 1]),
            Err(Error::InvalidInput { .. })
        ));
        assert!(matches!(
            amd_order(2, &[0, 1, 2], &[0]),
            Err(Error::DimensionMismatch {
                expected: 2,
                actual: 1,
                ..
            })
        ));
        assert!(matches!(
            amd_order(2, &[0, 1, 2], &[0, 2]),
            Err(Error::InvalidInput { .. })
        ));
        let rect = CscMat::zeros(2, 3).unwrap();
        assert!(matches!(
            amd_order_csc(rect.as_view()),
            Err(Error::DimensionMismatch { .. })
        ));
    }
}
