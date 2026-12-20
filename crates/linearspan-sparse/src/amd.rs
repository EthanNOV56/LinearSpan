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
//!    - Configurable dense-vertex deferral
//!      ($\tau_{\text{dense}} = \min(n, \max(16, \lfloor \alpha \sqrt{n} \rfloor))$, default
//!      $\alpha = 10.0$) so star/arrow and high-degree saddle-point coupling rows are ordered last
//!      without creating premature giant cliques.
//!    - Element absorption ($\mathcal{E}_p \to p$) and aggressive absorption
//!      ($|\mathcal{L}_e \setminus \mathcal{L}_p| = 0$).
//!    - Approximate external degree upper bounds $\bar{d}_i$ computed in a single
//!      element-weight pass.
//!    - Supervariable detection and merging via order-independent 64-bit hash buckets.
//! 3. **Exact symbolic Cholesky analysis** (Liu 1990; Gilbert, Ng & Peyton 1994;
//!    Davis *Direct Methods for Sparse Linear Systems*, Ch. 4):
//!    - Elimination tree from the earliest neighbor in each exact reach, or
//!      by virtual path compression for deferred dense vertices and fixed orders.
//!    - Iterative topological DFS postordering (`postorder_etree`) preserving exact
//!      fill-in while making every elimination subtree contiguous.
//!    - The exact reach of an eliminated supervariable gives the strict
//!      column counts. For deferred dense vertices and arbitrary fixed orders,
//!      Gilbert–Ng–Peyton counts on the original graph avoid materializing $L$.
//!      Approximate degree bounds are only used for selecting pivots.

use linearspan_core::{Error, Result};

use crate::csc::CscView;

/// Sentinel index representing no parent / empty list head.
pub(crate) const NONE: usize = usize::MAX;

/// Default SuiteSparse `AMD_DENSE` multiplier ($\alpha = 10.0$).
const DEFAULT_AMD_DENSE_FACTOR: f64 = 10.0;

/// Minimum SuiteSparse `AMD_DENSE` off-diagonal degree threshold (`16`).
const MIN_AMD_DENSE_THRESHOLD: usize = 16;

/// Validate `dense_factor` and compute the SuiteSparse `AMD_DENSE` off-diagonal degree threshold
/// $\tau_{\text{dense}} = \min(n, \max(16, \lfloor \alpha \sqrt{n} \rfloor))$ (or `n` when
/// $\alpha = +\infty$, disabling dense-vertex deferral).
#[inline]
fn resolve_dense_threshold(n: usize, dense_factor: f64) -> Result<usize> {
    if dense_factor.is_nan() {
        return Err(Error::NonFiniteInput {
            name: "dense_factor".to_owned(),
            index: 0,
        });
    }
    if dense_factor < 0.0 {
        return Err(Error::InvalidInput {
            detail: format!("AMD dense_factor must be non-negative (or +inf), got {dense_factor}"),
        });
    }
    if !dense_factor.is_finite() {
        return Ok(n);
    }
    let scaled = (dense_factor * (n as f64).sqrt()).floor();
    if !scaled.is_finite() || scaled >= n as f64 {
        return Ok(n);
    }
    Ok((scaled as usize).max(MIN_AMD_DENSE_THRESHOLD).min(n))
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
/// Cholesky nonzero count for an $n \times n$ CSC sparsity pattern `(col_ptr, row_idx)` using the
/// default dense-vertex multiplier (`dense_factor = 10.0`).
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
/// - [`Error::DimensionMismatch`] if `col_ptr.len() != n + 1` or `row_idx.len() != col_ptr[n]`,
/// - [`Error::AllocationFailed`] if scratch allocation fails, or
/// - [`Error::NumericalInstability`] if the symbolic factor nonzero count overflows `usize`.
pub fn amd_order(n: usize, col_ptr: &[usize], row_idx: &[usize]) -> Result<AmdOrder> {
    amd_order_with_dense_factor(n, col_ptr, row_idx, DEFAULT_AMD_DENSE_FACTOR)
}

/// Compute an Approximate Minimum Degree (AMD) fill-reducing ordering and exact symbolic
/// Cholesky nonzero count for an $n \times n$ CSC sparsity pattern `(col_ptr, row_idx)` with a
/// configurable SuiteSparse `AMD_DENSE` dense-vertex threshold multiplier `dense_factor`
/// ($\alpha \ge 0$).
///
/// Vertices whose strict off-diagonal degree in $\text{pattern}(A + A^\top) \setminus \text{diag}$
/// strictly exceeds
///
/// $$\tau_{\text{dense}} = \min\!\left(n,\, \max\!\left(16,\, \lfloor \alpha \sqrt{n} \rfloor\right)\right)$$
///
/// are removed from the quotient graph and ordered after all sparse vertices:
/// - `dense_factor == 10.0`: matches [`amd_order`] identically.
/// - `dense_factor == 0.0` (including `-0.0`): sets $\tau_{\text{dense}} = \min(n, 16)$, deferring
///   every vertex with off-diagonal degree $> 16$.
/// - `dense_factor == f64::INFINITY` (or any finite $\alpha$ with $\lfloor \alpha \sqrt{n} \rfloor \ge n$):
///   sets $\tau_{\text{dense}} = n$, disabling dense-vertex deferral completely (since every
///   vertex in a simple $n$-vertex graph has off-diagonal degree at most $n - 1$).
///
/// # Errors
///
/// Returns [`Error::NonFiniteInput`] if `dense_factor` is `NaN`, [`Error::InvalidInput`] if
/// `dense_factor < 0.0` (including `-f64::INFINITY`) or the CSC pattern is malformed,
/// [`Error::DimensionMismatch`] if `col_ptr` or `row_idx` lengths mismatch,
/// [`Error::AllocationFailed`] if scratch allocation fails, or [`Error::NumericalInstability`] if
/// the symbolic factor nonzero count overflows `usize`.
pub fn amd_order_with_dense_factor(
    n: usize,
    col_ptr: &[usize],
    row_idx: &[usize],
    dense_factor: f64,
) -> Result<AmdOrder> {
    validate_csc_pattern(n, col_ptr, row_idx)?;
    let dense_threshold = resolve_dense_threshold(n, dense_factor)?;
    let (ptr, rows) = canonical_graph(n, col_ptr, row_idx)?;
    order_graph(&ptr, &rows, dense_threshold)
}

fn order_graph(ptr: &[usize], rows: &[usize], dense_threshold: usize) -> Result<AmdOrder> {
    let n = ptr.len() - 1;
    let sym = symbolic_analysis(ptr, rows, dense_threshold)?;
    let estimated_lnz = sym.l_col_ptr[n];
    Ok(AmdOrder {
        perm: sym.perm,
        inv_perm: sym.inv_perm,
        estimated_lnz,
    })
}

/// Compute an Approximate Minimum Degree (AMD) fill-reducing ordering from a validated
/// square [`CscView`] using the default dense-vertex multiplier (`dense_factor = 10.0`).
///
/// # Errors
///
/// Returns [`Error::DimensionMismatch`] if `a` is not square, or propagates any allocation or
/// symbolic overflow error from [`amd_order`].
pub fn amd_order_csc(a: CscView<'_, f64>) -> Result<AmdOrder> {
    amd_order_csc_with_dense_factor(a, DEFAULT_AMD_DENSE_FACTOR)
}

/// Compute an Approximate Minimum Degree (AMD) fill-reducing ordering from a validated square
/// [`CscView`] using a configurable SuiteSparse `AMD_DENSE` dense-vertex threshold multiplier
/// `dense_factor` ($\alpha \ge 0$).
///
/// Uses the same threshold formula
/// $\tau_{\text{dense}} = \min(n, \max(16, \lfloor \alpha \sqrt{n} \rfloor))$ (with
/// $\tau_{\text{dense}} = n$ when `dense_factor == f64::INFINITY`) as
/// [`amd_order_with_dense_factor`].
///
/// # Errors
///
/// Returns [`Error::DimensionMismatch`] if `a` is not square, [`Error::NonFiniteInput`] if
/// `dense_factor` is `NaN`, [`Error::InvalidInput`] if `dense_factor < 0.0` (including
/// `-f64::INFINITY`), [`Error::AllocationFailed`] if scratch allocation fails, or
/// [`Error::NumericalInstability`] if the symbolic factor nonzero count overflows `usize`.
pub fn amd_order_csc_with_dense_factor(a: CscView<'_, f64>, dense_factor: f64) -> Result<AmdOrder> {
    if a.nrows() != a.ncols() {
        return Err(Error::DimensionMismatch {
            context: "amd_order_csc matrix must be square".to_owned(),
            expected: a.nrows(),
            actual: a.ncols(),
        });
    }
    let dense_threshold = resolve_dense_threshold(a.nrows(), dense_factor)?;
    let (ptr, rows) = if let Some(graph) = full_pattern(a) {
        graph
    } else {
        canonical_graph(a.nrows(), a.col_ptr(), a.row_idx())?
    };
    order_graph(&ptr, &rows, dense_threshold)
}

/// Count exact symbolic strict-lower entries of L for a fixed elimination order.
///
/// `perm[k]` is the original variable eliminated at step `k`. As in [`amd_order`],
/// either triangle contributes edges, duplicates count once and diagonals are ignored.
/// For sparse factorization memory admission checks, supply the solver's actual
/// sparsity pattern and permutation. Other orders can have more fill.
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
    let mut inv = inverse_order(n, perm, Vec::new())?;
    let (ptr, rows) = canonical_graph(n, col_ptr, row_idx)?;
    let mut perm = perm.to_vec();
    let raw = etree(&ptr, &rows, &perm, &inv);
    let parent = postorder_etree(&raw, &mut perm, &mut inv);
    let counts = col_counts(&ptr, &rows, &perm, &inv, &parent)?;
    counts.into_iter().try_fold(0, add_count)
}

fn inverse_order(n: usize, perm: &[usize], mut inv: Vec<usize>) -> Result<Vec<usize>> {
    if perm.len() != n {
        return Err(Error::DimensionMismatch {
            context: "elimination order length".to_owned(),
            expected: n,
            actual: perm.len(),
        });
    }
    inv.clear();
    inv.resize(n, NONE);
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

/// Check both directions simultaneously in sorted, duplicate-free columns.
/// Cursor i consumes the strict upper entries in column i while visiting
/// their transposes. An unconsumed upper entry or a missing mirror needs
/// canonical symmetrization instead.
fn full_pattern(a: CscView<'_, f64>) -> Option<(Vec<usize>, Vec<usize>)> {
    let ptr = a.col_ptr();
    let rows = a.row_idx();
    let n = a.ncols();
    let mut next = ptr[..n].to_vec();
    let mut out = Vec::with_capacity(rows.len());
    let mut starts = Vec::with_capacity(n + 1);
    for j in 0..n {
        starts.push(out.len());
        let mid = next[j];
        let tail = &rows[mid..ptr[j + 1]];
        if tail.first().is_some_and(|&i| i < j) {
            return None;
        }
        let lower = &tail[usize::from(tail.first() == Some(&j))..];
        for &i in &rows[ptr[j]..mid] {
            out.push(i);
        }
        for &i in lower {
            let pos = next[i];
            if pos == ptr[i + 1] || rows[pos] != j {
                return None;
            }
            next[i] += 1;
            out.push(i);
        }
    }
    starts.push(out.len());
    Some((starts, out))
}

/// The factorization has validated the diagonal in each sorted column.
pub(crate) fn lower_symbolic(a: CscView<'_, f64>, diagonal: &[usize]) -> Result<SymbolicCholesky> {
    let dense_threshold = resolve_dense_threshold(a.ncols(), DEFAULT_AMD_DENSE_FACTOR)?;
    let (ptr, rows) = symmetric_adjacency(a.ncols(), |j| {
        &a.row_idx()[diagonal[j] + 1..a.col_ptr()[j + 1]]
    })?;
    symbolic_analysis(&ptr, &rows, dense_threshold)
}

fn symbolic_analysis(
    ptr: &[usize],
    rows: &[usize],
    dense_threshold: usize,
) -> Result<SymbolicCholesky> {
    let n = ptr.len() - 1;
    let QuotientOrder {
        mut perm,
        mut inv_perm,
        parent_by_vertex,
        exact,
    } = run_amd_quotient_graph(n, ptr, rows, dense_threshold)?;
    let parent = postorder_etree(&parent_by_vertex, &mut perm, &mut inv_perm);

    // A deferred dense vertex is missing from the quotient graph. Count on
    // the original graph in that case, just as for a caller-supplied order.
    let mut l_col_ptr = Vec::with_capacity(n + 1);
    let mut total = 0;
    l_col_ptr.push(total);
    // DFS postorder swaps only independent subtrees, preserving each
    // original vertex's later neighbors and hence its column length.
    if let Some(degree) = exact {
        for &i in &perm {
            total = add_count(total, degree[i] + 1)?;
            l_col_ptr.push(total);
        }
    } else {
        for count in col_counts(ptr, rows, &perm, &inv_perm, &parent)? {
            total = add_count(total, count + 1)?;
            l_col_ptr.push(total);
        }
    }
    Ok(SymbolicCholesky {
        perm,
        inv_perm,
        parent,
        l_col_ptr,
    })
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

/// Build sorted symmetric adjacency via a deduplicated strict-upper CSC
/// triangle in $O(n + \text{nnz})$ time.
///
/// Because canonical pairs `(u, v) = (min(r, c), max(r, c))` are bucketed by `u` and scanned
/// in increasing order `u = 0..n`, every column `v` of `U` receives unique `u < v` in strictly
/// increasing order regardless of whether the input was lower-only, upper-only, full symmetric,
/// unsorted, or contained duplicate entries.
fn canonical_graph(
    n: usize,
    col_ptr: &[usize],
    row_idx: &[usize],
) -> Result<(Vec<usize>, Vec<usize>)> {
    // Pass 1: Bucket raw canonical pairs (u < v) by `u`.
    let mut bucket_counts = vec![0_usize; n];
    for col in 0..n {
        for &row in &row_idx[col_ptr[col]..col_ptr[col + 1]] {
            if row == col {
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
    let mut write_cursor = bucket_counts;
    write_cursor.copy_from_slice(&bucket_ptr[..n]);
    for col in 0..n {
        for &row in &row_idx[col_ptr[col]..col_ptr[col + 1]] {
            if row == col {
                continue;
            }
            let u = row.min(col);
            let v = row.max(col);
            let pos = write_cursor[u];
            raw_v[pos] = v;
            write_cursor[u] = pos + 1;
        }
    }

    // Pass 2: Deduplicate (u, v) while counting upper column lengths.
    let mut stamp = write_cursor;
    stamp.fill(0);
    let mut u_counts = vec![0_usize; n];
    for u in 0..n {
        let tag = u + 1;
        for &v in &raw_v[bucket_ptr[u]..bucket_ptr[u + 1]] {
            if stamp[v] != tag {
                stamp[v] = tag;
                u_counts[v] += 1;
            }
        }
    }

    let mut u_col_ptr = vec![0_usize; n + 1];
    for v in 0..n {
        u_col_ptr[v + 1] = u_col_ptr[v] + u_counts[v];
    }
    let mut u_row_idx = vec![0_usize; u_col_ptr[n]];
    let mut u_write = u_counts;
    u_write.copy_from_slice(&u_col_ptr[..n]);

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

    symmetric_adjacency(n, |j| &u_row_idx[u_col_ptr[j]..u_col_ptr[j + 1]])
}

// Either strict triangle suffices. Visiting columns in order inserts the
// transposed entries on the correct side of each sorted source column.
fn symmetric_adjacency<'a>(
    n: usize,
    column: impl Fn(usize) -> &'a [usize],
) -> Result<(Vec<usize>, Vec<usize>)> {
    let mut ptr = vec![0; n + 1];
    for j in 0..n {
        let rows = column(j);
        ptr[j + 1] += rows.len();
        for &i in rows {
            ptr[i + 1] += 1;
        }
    }
    for j in 0..n {
        ptr[j + 1] += ptr[j];
    }
    let mut idx = crate::filled_vec(ptr[n], 0)?;
    let mut write = ptr[..n].to_vec();
    for j in 0..n {
        let rows = column(j);
        let pos = write[j];
        idx[pos..pos + rows.len()].copy_from_slice(rows);
        write[j] += rows.len();
        for &i in rows {
            idx[write[i]] = j;
            write[i] += 1;
        }
    }
    Ok((ptr, idx))
}

/// Liu's virtual path compression on the permuted strict upper triangle.
/// Read the original symmetric adjacency directly in elimination order.
/// Return parent links in original vertex IDs, as for the quotient graph.
fn etree(ptr: &[usize], rows: &[usize], perm: &[usize], inv: &[usize]) -> Vec<usize> {
    let n = perm.len();
    let mut parent = vec![NONE; n];
    let mut ancestor = vec![NONE; n];
    for (k, &v) in perm.iter().enumerate() {
        for &i in &rows[ptr[v]..ptr[v + 1]] {
            let mut r = inv[i];
            while r < k {
                let next = ancestor[r];
                ancestor[r] = k;
                if next == NONE {
                    parent[perm[r]] = v;
                    break;
                }
                r = next;
            }
        }
    }
    parent
}

/// Assign each subtree a contiguous interval in DFS postorder. Parents
/// follow their children in `perm`, so walking it forward accumulates subtree
/// sizes and the reverse scan assigns child intervals from right to left.
/// This visits roots and siblings in increasing index order without a stack.
fn postorder_etree(raw: &[usize], perm: &mut [usize], inv: &mut [usize]) -> Vec<usize> {
    let n = perm.len();
    let mut size = vec![1_usize; n + 1];
    for &j in perm.iter() {
        let p = raw[j];
        if p != NONE {
            size[p] += size[j];
        }
    }
    // On entry j still holds its size, while its parent holds the first
    // position beyond the remaining child intervals.
    let mut end = size;
    end[n] = n; // virtual parent of all roots
    let mut parent = vec![NONE; n];
    for &j in perm.iter().rev() {
        let p = raw[j].min(n);
        let k = end[p] - 1;
        end[p] -= end[j];
        end[j] = k;
        if p != n {
            parent[k] = inv[p];
        }
        inv[j] = k;
    }
    for (orig, &k) in inv.iter().enumerate() {
        perm[k] = orig;
    }
    parent
}

/// Count strict entries from the postordered lower triangle. Visiting
/// original columns through `perm` avoids assembling a permuted graph.
///
/// Implements Gilbert–Ng–Peyton (1994) / Davis CSparse `cs_counts` (Davis 2006 §4.6).
fn col_counts(
    ptr: &[usize],
    rows: &[usize],
    perm: &[usize],
    inv: &[usize],
    parent: &[usize],
) -> Result<Vec<usize>> {
    let n = perm.len();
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
        let v = perm[j];
        for &u in &rows[ptr[v]..ptr[v + 1]] {
            let i = inv[u];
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

// Keep adjacency, active weight, degree key and its bucket links together.
// A principal vertex has nonzero weight. When it becomes a clique element
// its weight is zero and its row lists surviving neighbors. Merged vertices
// and absorbed elements have no live entries. A retired element awaiting
// its parent keeps the clique length in `elements`, the last eliminated
// member in `prev` and a link to the next pending element in `next`.
#[derive(Clone, Copy, Default)]
struct Row {
    start: usize,
    len: usize,
    elements: usize,
    weight: usize,
    degree: usize,
    // A clique element is never in a degree bucket. After elimination
    // these slots hold the pivot stamp, total mass and external mass.
    reached: usize,
    prev: usize,
    next: usize,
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
    min_deg: usize,
}

impl DegreeBuckets {
    fn new(n: usize) -> Self {
        Self {
            head: vec![NONE; n],
            min_deg: 0,
        }
    }

    #[inline]
    fn insert(&mut self, rows: &mut [Row], v: usize) {
        let bucket = rows[v].degree;
        let old_head = self.head[bucket];
        rows[v].prev = NONE;
        rows[v].next = old_head;
        if old_head != NONE {
            rows[old_head].prev = v;
        }
        self.head[bucket] = v;
        self.min_deg = self.min_deg.min(bucket);
    }

    #[inline]
    fn remove(&mut self, rows: &mut [Row], v: usize) {
        let Row {
            prev, next, degree, ..
        } = rows[v];
        if prev == NONE {
            self.head[degree] = next;
        } else {
            rows[prev].next = next;
        }
        if next != NONE {
            rows[next].prev = prev;
        }
    }

    #[inline]
    fn pop_min(&mut self, rows: &mut [Row]) -> Option<usize> {
        while self.min_deg < self.head.len() && self.head[self.min_deg] == NONE {
            self.min_deg += 1;
        }
        let &v = self.head.get(self.min_deg)?;
        self.remove(rows, v);
        Some(v)
    }
}

/// Each pivot replaces its own row and its incident elements by a subset
/// of their union. Each survivor gives up at least one slot for the new
/// element. An aggressively absorbed element was outside this union, so
/// retaining its row cannot exceed the original adjacency length.
#[cold]
fn compact_iw(rows: &mut [Row], iw: &mut Vec<usize>, scratch: &mut Vec<usize>) -> Result<()> {
    scratch.clear();
    crate::reserve_len(scratch, iw.capacity())?;
    for row in rows {
        let start = scratch.len();
        // Only a pending parent has zero live length but a saved clique.
        let len = row.len.max(row.elements);
        if len != 0 {
            scratch.extend_from_slice(&iw[row.start..row.start + len]);
        }
        row.start = start;
    }
    core::mem::swap(iw, scratch);
    Ok(())
}

/// The elements of a row are appended in elimination order. The remaining
/// adjacent vertices may be rotated, so compare those as unordered sets.
#[inline]
fn indistinguishable(a: &Row, b: &Row, iw: &[usize], mark: &mut [u32], mark_tag: &mut u32) -> bool {
    if a.len != b.len || a.elements != b.elements {
        return false;
    }
    let (ae, av) = iw[a.start..a.start + a.len].split_at(a.elements);
    let (be, bv) = iw[b.start..b.start + b.len].split_at(b.elements);
    if ae != be {
        return false;
    }
    if av.len() <= 1 {
        return av == bv;
    }
    let tag = next_stamp(mark_tag, mark);
    for &v in av {
        mark[v] = tag;
    }
    bv.iter().all(|&v| mark[v] == tag)
}

// A reached vertex leaves its degree bucket until its external degree
// has been recomputed. Charge its weight to each incident element once.
#[inline(always)]
fn visit(
    rows: &mut [Row],
    iw: &[usize],
    buckets: &mut DegreeBuckets,
    lp: &mut Vec<usize>,
    lp_mass: &mut usize,
    p: usize,
    j: usize,
) {
    if rows[j].weight != 0 && rows[j].reached != p {
        rows[j].reached = p;
        *lp_mass += rows[j].weight;
        buckets.remove(rows, j);
        let row = rows[j];
        for &e in &iw[row.start..row.start + row.elements] {
            if rows[e].len != 0 {
                let Row {
                    reached,
                    prev: mass,
                    next: external,
                    ..
                } = &mut rows[e];
                if *reached != p {
                    *reached = p;
                    *external = *mass;
                }
                *external -= row.weight;
            }
        }
        lp.push(j);
    }
}

struct QuotientOrder {
    perm: Vec<usize>,
    inv_perm: Vec<usize>,
    // Before postordering both endpoints are original vertex IDs.
    parent_by_vertex: Vec<usize>,
    exact: Option<Vec<usize>>,
}

/// Run Amestoy–Davis–Duff quotient-graph AMD on clean symmetric adjacency `(adj_ptr, adj_idx)`.
///
/// Also recover the elimination tree and exact strict column counts when
/// every vertex participates in the quotient graph.
fn run_amd_quotient_graph(
    n: usize,
    adj_ptr: &[usize],
    adj_idx: &[usize],
    dense_threshold: usize,
) -> Result<QuotientOrder> {
    if adj_idx.is_empty() {
        return Ok(QuotientOrder {
            perm: (0..n).collect(),
            inv_perm: (0..n).collect(),
            parent_by_vertex: vec![NONE; n],
            exact: Some(vec![0; n]),
        });
    }

    let mut is_dense = vec![false; n];
    let mut dense_nodes = Vec::new();
    for v in 0..n {
        if adj_ptr[v + 1] - adj_ptr[v] > dense_threshold {
            is_dense[v] = true;
            dense_nodes.push(v);
        }
    }

    // Allocate the two permutation buffers before the transient graph.
    // Reuse the member-list tails for the inverse once all groups retire.
    let mut raw_perm = Vec::with_capacity(n);
    let mut member_tail: Vec<usize> = (0..n).collect();
    let total_edges = adj_ptr[n];
    let init_iw_cap = total_edges + (total_edges / 5) + (2 * n) + 16;
    let mut iw = Vec::new();
    crate::reserve_len(&mut iw, init_iw_cap)?;
    if dense_nodes.is_empty() {
        iw.extend_from_slice(adj_idx);
    }
    let mut iw_scratch = Vec::new();
    let mut rows = crate::filled_vec(n, Row::default())?;

    // A merged group forms a clique eliminated in list order. Each member
    // except the last therefore has its successor as its tree parent.
    let mut member_next = vec![NONE; n];
    let mut pending = NONE;

    let mut buckets = DegreeBuckets::new(n);
    let mut n_active = 0_usize;

    // Populate initial quotient graph with non-dense edges; eliminate degree-0 vertices upfront.
    for v in 0..n {
        if is_dense[v] {
            continue;
        }
        let (start, d) = if dense_nodes.is_empty() {
            (adj_ptr[v], adj_ptr[v + 1] - adj_ptr[v])
        } else {
            let start = iw.len();
            for &u in &adj_idx[adj_ptr[v]..adj_ptr[v + 1]] {
                if !is_dense[u] {
                    iw.push(u);
                }
            }
            (start, iw.len() - start)
        };
        if d == 0 {
            // Isolated in the non-dense subgraph: eliminate immediately with zero fill.
            raw_perm.push(v);
        } else {
            rows[v] = Row {
                start,
                len: d,
                elements: 0,
                weight: 1,
                degree: d,
                reached: NONE,
                prev: NONE,
                next: NONE,
            };
            buckets.insert(&mut rows, v);
            n_active += 1;
        }
    }

    let mut mark = vec![0_u32; n];
    let mut mark_tag = 0_u32;
    // Only the current pivot's reach enters the table. Keep fewer
    // heads than vertices and compare each colliding pair exactly.
    let hash_mask = n.div_ceil(4).next_power_of_two() - 1;
    let mut hash_head = crate::filled_vec(hash_mask + 1, (0, 0))?;
    // A live vertex and an element cannot have the same ID. Reuse
    // one key per original ID across every update and both roles.
    let mut keys = Vec::new();
    crate::reserve_len(&mut keys, n)?;
    keys.extend((0..n as u64).map(mix64));
    let mut lp = Vec::with_capacity(n);

    let mut nel = 0_usize;
    while nel < n_active {
        let p = buckets
            .pop_min(&mut rows)
            .ok_or_else(|| Error::NumericalInstability {
                detail: "AMD lost an active principal vertex".to_owned(),
            })?;

        let Row {
            start,
            len,
            elements: ne,
            weight: nv_p,
            ..
        } = rows[p];
        nel += nv_p;
        rows[p].weight = 0;
        rows[p].len = 0;
        rows[p].elements = 0;

        // Form the exact reach and absorb incident elements. Keep the
        // largest released segment for possible reuse by the new clique.
        lp.clear();
        let mut lp_mass = 0_usize;
        let mut released = (len, start);
        for &e in &iw[start..start + ne] {
            let row = rows[e];
            if row.len > released.0 {
                released = (row.len, row.start);
            }
            if row.len != 0 {
                for &j in &iw[row.start..row.start + row.len] {
                    visit(&mut rows, &iw, &mut buckets, &mut lp, &mut lp_mass, p, j);
                }
                rows[e].len = 0;
                // The first pivot incident to this clique is the first
                // later neighbor of its final member.
                member_next[member_tail[e]] = p;
            }
        }
        for &j in &iw[start + ne..start + len] {
            visit(&mut rows, &iw, &mut buckets, &mut lp, &mut lp_mass, p, j);
        }

        // L_p is the exact later neighborhood in the active graph. An
        // absorbed element is covered by the new clique, and merging only
        // combines members with identical external sets. A successive member
        // sees that whole union and the remaining members of its own clique.
        // Save these strict counts in the retired degree slots.
        let mut member = p;
        let mut count = lp_mass + nv_p;
        while member != NONE {
            raw_perm.push(member);
            count -= 1;
            rows[member].degree = count;
            member = member_next[member];
        }

        if lp.is_empty() {
            continue;
        }

        // Update approximate external degrees after aggressive absorption.
        let rem_active = n_active - nel;
        // Visit in reverse reach order. The last member of a class is its
        // principal and indistinguishable members are appended in reverse
        // order, exactly as with head insertion into a separate bucket list.
        // Write only principal vertices into the processed suffix. It
        // cannot overtake q since each iteration emits at most one vertex.
        let mut first_live = lp.len();
        for q in (0..lp.len()).rev() {
            let i = lp[q];
            let Row {
                start: base,
                elements: cur_ei,
                len: cur_pi,
                weight: nvi,
                ..
            } = rows[i];
            let lp_minus_i = lp_mass - nvi;
            let indices = &mut iw[base..base + cur_pi];

            let mut w_e = 0_usize;
            let mut ext_deg = lp_minus_i;
            let mut h = 0_u64;

            for idx in 0..cur_ei {
                let e = indices[idx];
                if rows[e].len != 0 {
                    let rem = rows[e].next; // external mass
                    if rem == 0 {
                        // Aggressive absorption: L_e \subseteq L_p, but p is
                        // outside L_e. Retire the element and save its clique
                        // until we know which member is eliminated first.
                        rows[e].elements = rows[e].len;
                        rows[e].len = 0;
                        rows[e].next = pending;
                        rows[e].prev = member_tail[e];
                        pending = e;
                    } else {
                        indices[w_e] = e;
                        w_e += 1;
                        ext_deg = ext_deg.saturating_add(rem);
                        h = h.wrapping_add(keys[e]);
                    }
                }
            }

            let mut w_v = w_e;
            for idx in cur_ei..cur_pi {
                let v = indices[idx];
                if rows[v].weight == 0 || rows[v].reached == p {
                    continue;
                }
                indices[w_v] = v;
                w_v += 1;
                ext_deg = ext_deg.saturating_add(rows[v].weight);
                h = h.wrapping_add(keys[v]);
            }

            rows[i].elements = w_e;
            rows[i].len = w_v;

            let max_deg = rem_active - nvi;
            let prev_bound = rows[i].degree.saturating_sub(nv_p) + lp_minus_i;
            rows[i].degree = ext_deg.min(prev_bound).min(max_deg);

            // The bucket holds only already-processed principal rows.
            // Tags allow lazy clearing without scanning a touched-bucket list.
            let bucket = h as usize & hash_mask;
            let (pivot, head) = hash_head[bucket];
            let mut j = if pivot == p + 1 { head } else { NONE };
            // Reuse the degree link while this vertex is out of its bucket.
            rows[i].next = j;
            while j != NONE {
                if indistinguishable(&rows[i], &rows[j], &iw, &mut mark, &mut mark_tag) {
                    member_next[member_tail[j]] = i;
                    member_tail[j] = member_tail[i];
                    rows[j].weight += nvi;
                    rows[j].degree = rows[j].degree.saturating_sub(nvi);
                    rows[i].weight = 0;
                    rows[i].len = 0;
                    rows[i].elements = 0;
                    break;
                }
                j = rows[j].next;
            }
            if j == NONE {
                hash_head[bucket] = (p + 1, i);
                first_live -= 1;
                lp[first_live] = i;
            }
        }

        // Compacting into the suffix preserves the original insertion order.
        let survivors = &lp[first_live..];
        if survivors.len() <= 1 {
            // A singleton clique adds zero external edges.
            if let Some(&only) = survivors.first() {
                member_next[member_tail[p]] = only;
                buckets.insert(&mut rows, only);
            }
            continue;
        }

        for &i in survivors {
            // Replacing p or an incident absorbed element releases at least
            // one slot in each surviving quotient row, including after GC.
            let row = &mut rows[i];
            let edge = row.start + row.elements;
            if row.len > row.elements {
                iw[row.start + row.len] = iw[edge];
            }
            iw[edge] = p;
            row.elements += 1;
            row.len += 1;
            buckets.insert(&mut rows, i);
        }

        let pos = if survivors.len() <= released.0 {
            iw[released.1..released.1 + survivors.len()].copy_from_slice(survivors);
            released.1
        } else {
            if iw.capacity() - iw.len() < survivors.len() {
                compact_iw(&mut rows, &mut iw, &mut iw_scratch)?;
            }
            let pos = iw.len();
            iw.extend_from_slice(survivors);
            pos
        };
        rows[p].start = pos;
        rows[p].len = survivors.len();
        rows[p].prev = lp_mass;
        rows[p].reached = NONE; // initialize external mass lazily at the next visit
    }

    // Order deferred dense vertices last.
    raw_perm.extend_from_slice(&dense_nodes);
    let inv_perm = inverse_order(n, &raw_perm, member_tail)?;
    let (parent_by_vertex, exact) = if dense_nodes.is_empty() {
        // Merges append to a surviving principal, so the earliest
        // candidate is still one of the saved IDs, even after later merges.
        while pending != NONE {
            let row = rows[pending];
            let clique = &iw[row.start..row.start + row.elements];
            let last_member = row.prev;
            member_next[last_member] = clique
                .iter()
                .copied()
                .min_by_key(|&v| inv_perm[v])
                .ok_or_else(|| Error::NumericalInstability {
                    detail: "AMD lost a pending clique".to_owned(),
                })?;
            pending = row.next;
        }
        (
            member_next,
            Some(rows.into_iter().map(|r| r.degree).collect()),
        )
    } else {
        (etree(adj_ptr, adj_idx, &raw_perm, &inv_perm), None)
    };
    Ok(QuotientOrder {
        perm: raw_perm,
        inv_perm,
        parent_by_vertex,
        exact,
    })
}

#[cfg(test)]
mod tests {
    use super::{
        AmdOrder, DEFAULT_AMD_DENSE_FACTOR, amd_order, amd_order_csc,
        amd_order_csc_with_dense_factor, amd_order_with_dense_factor, resolve_dense_threshold,
        strict_lnz_for_order,
    };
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
    fn amd_block_arrow_reduces_clique_fill() {
        // Symmetric block-arrow graph of a saddle-point system.
        // Eliminating the 12 leading vertices first connects all 120 leaves.
        let n_global = 12_usize;
        let n_leaves = 120_usize;
        let dim = n_global + n_leaves;

        let mut triplets = Vec::new();
        for i in 0..dim {
            triplets.push((i, i, 10.0));
        }
        for g in 0..n_global {
            for a in 0..n_leaves {
                let col = n_global + a;
                // Eight dense rows followed by four disjoint supports.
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
            "Block-arrow fill too high: {}",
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
                        // Store the upper triangle and the full diagonal.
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
    fn exact_reaches_match_tree_counts_after_merges() {
        // An initial clique collapses to one principal vertex after its
        // first pivot. Use per-column checks as equal totals alone would
        // miss a wrong count assigned to a merged member.
        for matrix in [
            CscMat::from_triplets(
                8,
                8,
                &(0..8)
                    .flat_map(|j| (0..8).map(move |i| (i, j, 1.0)))
                    .collect::<Vec<_>>(),
            )
            .unwrap(),
            build_grid_laplacian(13, 17),
            build_grid_laplacian(1, 257),
        ] {
            let (ptr, rows) = super::full_pattern(matrix.as_view()).unwrap();
            let thresh = resolve_dense_threshold(matrix.nrows(), DEFAULT_AMD_DENSE_FACTOR).unwrap();
            let sym = super::symbolic_analysis(&ptr, &rows, thresh).unwrap();
            let counts =
                super::col_counts(&ptr, &rows, &sym.perm, &sym.inv_perm, &sym.parent).unwrap();
            for (column, expected) in sym.l_col_ptr.windows(2).zip(counts) {
                assert_eq!(column[1] - column[0], expected + 1);
            }
        }
    }

    #[test]
    fn quotient_tree_preserves_pending_cliques_across_compaction() {
        // This irregular pattern triggers aggressive absorption before the
        // first compaction. Check every link before DFS can reorder siblings.
        let n = 192;
        let ptr: Vec<_> = (0..=n).map(|j| 2 * j).collect();
        let mut state = 37_u64;
        let rows: Vec<_> = (0..2 * n)
            .map(|_| {
                state = state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1);
                (state >> 32) as usize % n
            })
            .collect();
        let (ptr, rows) = super::canonical_graph(n, &ptr, &rows).unwrap();
        let thresh = resolve_dense_threshold(n, DEFAULT_AMD_DENSE_FACTOR).unwrap();
        let order = super::run_amd_quotient_graph(n, &ptr, &rows, thresh).unwrap();
        assert!(order.exact.is_some());
        assert_eq!(
            order.parent_by_vertex,
            super::etree(&ptr, &rows, &order.perm, &order.inv_perm)
        );
    }

    #[test]
    fn canonical_csc_does_not_assume_structural_symmetry() {
        // Both triangles contain two entries, but none is mirrored.
        let directed =
            CscMat::new(4, 4, vec![0, 1, 2, 3, 4], vec![1, 3, 0, 2], vec![1.; 4]).unwrap();
        let full = build_grid_laplacian(2, 2);
        assert_eq!(
            amd_order_csc(directed.as_view()).unwrap(),
            amd_order_csc(full.as_view()).unwrap()
        );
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
        assert!(matches!(
            amd_order_csc_with_dense_factor(rect.as_view(), 10.0),
            Err(Error::DimensionMismatch { .. })
        ));
    }

    #[test]
    fn amd_dense_factor_threshold_formula_parity_shift_and_validation() {
        // 1. Threshold formula boundaries across small, square, large, and usize::MAX dimensions.
        for factor in [0.0, -0.0, 1.0, 10.0, 15.0, 1e300, f64::MAX, f64::INFINITY] {
            assert_eq!(resolve_dense_threshold(0, factor).unwrap(), 0);
            assert_eq!(resolve_dense_threshold(10, factor).unwrap(), 10);
        }
        assert_eq!(resolve_dense_threshold(100, 0.0).unwrap(), 16);
        assert_eq!(resolve_dense_threshold(100, -0.0).unwrap(), 16);
        assert_eq!(resolve_dense_threshold(100, 1.0).unwrap(), 16);
        assert_eq!(resolve_dense_threshold(100, 2.5).unwrap(), 25);
        assert_eq!(resolve_dense_threshold(100, 10.0).unwrap(), 100);
        assert_eq!(resolve_dense_threshold(400, 0.0).unwrap(), 16);
        assert_eq!(resolve_dense_threshold(400, 1.0).unwrap(), 20);
        assert_eq!(resolve_dense_threshold(400, 10.0).unwrap(), 200);
        assert_eq!(resolve_dense_threshold(400, 15.0).unwrap(), 300);
        assert_eq!(resolve_dense_threshold(400, 1e300).unwrap(), 400);
        assert_eq!(resolve_dense_threshold(400, f64::MAX).unwrap(), 400);
        assert_eq!(resolve_dense_threshold(400, f64::INFINITY).unwrap(), 400);
        assert_eq!(resolve_dense_threshold(usize::MAX, 0.0).unwrap(), 16);
        assert_eq!(
            resolve_dense_threshold(usize::MAX, 1e300).unwrap(),
            usize::MAX
        );
        assert_eq!(
            resolve_dense_threshold(usize::MAX, f64::MAX).unwrap(),
            usize::MAX
        );
        assert_eq!(
            resolve_dense_threshold(usize::MAX, f64::INFINITY).unwrap(),
            usize::MAX
        );

        // 2. Exact bitwise parity for dense_factor == 10.0 (and -0.0 == +0.0) across graphs.
        let empty_csc = CscMat::zeros(0, 0).unwrap();
        let grid = build_grid_laplacian(12, 12);
        for mat in [&empty_csc, &grid] {
            let n = mat.nrows();
            let base_raw = amd_order(n, mat.col_ptr(), mat.row_idx()).unwrap();
            let base_csc = amd_order_csc(mat.as_view()).unwrap();
            assert_eq!(base_raw, base_csc);
            assert_eq!(
                amd_order_with_dense_factor(n, mat.col_ptr(), mat.row_idx(), 10.0).unwrap(),
                base_raw
            );
            assert_eq!(
                amd_order_csc_with_dense_factor(mat.as_view(), 10.0).unwrap(),
                base_csc
            );
            let ord_pos_zero =
                amd_order_with_dense_factor(n, mat.col_ptr(), mat.row_idx(), 0.0).unwrap();
            let ord_neg_zero =
                amd_order_with_dense_factor(n, mat.col_ptr(), mat.row_idx(), -0.0).unwrap();
            assert_eq!(ord_pos_zero, ord_neg_zero);
            assert_eq!(
                amd_order_csc_with_dense_factor(mat.as_view(), -0.0).unwrap(),
                ord_pos_zero
            );
        }

        // 3. Observable dense-deferral shift at n = 144 (sqrt(144) = 12):
        //    - Star hub 0 connected to leaves 1..=125 (degree 125).
        //    - Independent K_18 clique on 126..144 (each vertex degree 17).
        //    At dense_factor = 10.0 (tau = 120 < 125), hub 0 is deferred after K_18 (`perm[143] == 0`);
        //    at dense_factor = 15.0 (tau = 180 >= 125) and +Inf (tau = 144), hub 0 stays in the
        //    quotient graph and is eliminated with its star before K_18 (`inv_perm[0] <= 125`).
        let n = 144_usize;
        let mut triplets = Vec::new();
        for i in 0..n {
            triplets.push((i, i, 20.0));
        }
        for leaf in 1..=125 {
            triplets.push((0, leaf, -0.1));
            triplets.push((leaf, 0, -0.1));
        }
        for j in 126..n {
            for i in (j + 1)..n {
                triplets.push((i, j, -0.1));
                triplets.push((j, i, -0.1));
            }
        }
        let hub_and_clique = CscMat::from_triplets(n, n, &triplets).unwrap();
        let ord_10 = amd_order_csc_with_dense_factor(hub_and_clique.as_view(), 10.0).unwrap();
        let ord_15 = amd_order_csc_with_dense_factor(hub_and_clique.as_view(), 15.0).unwrap();
        let ord_inf =
            amd_order_csc_with_dense_factor(hub_and_clique.as_view(), f64::INFINITY).unwrap();
        let ord_0 = amd_order_csc_with_dense_factor(hub_and_clique.as_view(), 0.0).unwrap();

        for ord in [&ord_0, &ord_10, &ord_15, &ord_inf] {
            assert_valid_permutation(ord, n);
            let exact_lnz = n + strict_lnz_for_order(
                n,
                hub_and_clique.col_ptr(),
                hub_and_clique.row_idx(),
                ord.perm(),
            )
            .unwrap();
            assert_eq!(ord.estimated_lnz(), exact_lnz);
        }
        assert_eq!(ord_10, amd_order_csc(hub_and_clique.as_view()).unwrap());
        assert_eq!(ord_10.perm()[n - 1], 0);
        assert!(ord_15.inv_perm()[0] <= 125);
        assert_eq!(ord_15, ord_inf);
        assert_ne!(ord_10, ord_15);

        // 4. Fail-closed validation on NaN and negative dense_factor (including 0x0 and non-empty).
        for mat in [&empty_csc, &hub_and_clique] {
            let dim = mat.nrows();
            assert!(matches!(
                amd_order_with_dense_factor(dim, mat.col_ptr(), mat.row_idx(), f64::NAN),
                Err(Error::NonFiniteInput { name, index: 0 }) if name == "dense_factor"
            ));
            assert!(matches!(
                amd_order_csc_with_dense_factor(mat.as_view(), f64::NAN),
                Err(Error::NonFiniteInput { name, index: 0 }) if name == "dense_factor"
            ));
            for neg in [-1.0, -1e-300, -f64::from_bits(1), f64::NEG_INFINITY] {
                assert!(matches!(
                    amd_order_with_dense_factor(dim, mat.col_ptr(), mat.row_idx(), neg),
                    Err(Error::InvalidInput { .. })
                ));
                assert!(matches!(
                    amd_order_csc_with_dense_factor(mat.as_view(), neg),
                    Err(Error::InvalidInput { .. })
                ));
            }
        }
    }
}
