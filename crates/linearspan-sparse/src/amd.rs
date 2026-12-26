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

/// Compact 32-bit sentinel index inside the quotient-graph AMD solver (`n < u32::MAX`).
const NONE32: u32 = u32::MAX;

/// Maximum retained thread-local AMD working-set capacity (`4 MiB`).
const MAX_AMD_SCRATCH_BYTES: usize = 4 * 1024 * 1024;

/// Default SuiteSparse `AMD_DENSE` multiplier ($\alpha = 10.0$).
pub(crate) const DEFAULT_AMD_DENSE_FACTOR: f64 = 10.0;

/// Minimum SuiteSparse `AMD_DENSE` off-diagonal degree threshold (`16`).
const MIN_AMD_DENSE_THRESHOLD: usize = 16;

/// Validate `dense_factor` and compute the SuiteSparse `AMD_DENSE` off-diagonal degree threshold
/// $\tau_{\text{dense}} = \min(n, \max(16, \lfloor \alpha \sqrt{n} \rfloor))$ (or `n` when
/// $\alpha = +\infty$, disabling dense-vertex deferral).
#[inline]
pub(crate) fn resolve_dense_threshold(n: usize, dense_factor: f64) -> Result<usize> {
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
    if let Some(res) = try_order_full_pattern(a, dense_threshold) {
        return res;
    }
    let (ptr, rows) = canonical_graph(a.nrows(), a.col_ptr(), a.row_idx())?;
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

#[inline]
fn ensure_u32_dim(n: usize) -> Result<()> {
    if n >= NONE32 as usize {
        return Err(Error::NumericalInstability {
            detail: "AMD matrix dimension exceeded u32::MAX - 1".to_owned(),
        });
    }
    Ok(())
}

fn add_count(total: usize, count: usize) -> Result<usize> {
    total
        .checked_add(count)
        .ok_or_else(|| Error::NumericalInstability {
            detail: "symbolic factor nnz(L) overflowed usize".to_owned(),
        })
}

/// Fast zero-copy path for symmetric, sorted, duplicate-free [`CscView`] patterns without dense
/// deferred vertices: streams strict off-diagonal edges directly into `scratch.iw`.
fn try_order_full_pattern(a: CscView<'_, f64>, dense_threshold: usize) -> Option<Result<AmdOrder>> {
    let ptr = a.col_ptr();
    let rows = a.row_idx();
    let n = a.ncols();
    if n >= NONE32 as usize {
        return None;
    }
    let init_iw_cap = rows.len() + (rows.len() / 5) + (2 * n) + 16;
    if init_iw_cap >= NONE32 as usize {
        return None;
    }
    with_amd_scratch(|scratch| {
        scratch.write_ptr.clear();
        scratch.write_ptr.extend_from_slice(&ptr[..n]);
        scratch.adj_ptr.clear();
        crate::reserve_len(&mut scratch.adj_ptr, n + 1)?;
        scratch.iw.clear();
        crate::reserve_len(&mut scratch.iw, init_iw_cap)?;
        for j in 0..n {
            let start_iw = scratch.iw.len();
            scratch.adj_ptr.push(start_iw);
            let mid = scratch.write_ptr[j];
            let tail = &rows[mid..ptr[j + 1]];
            if tail.first().is_some_and(|&i| i < j) {
                return Ok(None);
            }
            let lower = &tail[usize::from(tail.first() == Some(&j))..];
            if (mid - ptr[j]) + lower.len() > dense_threshold {
                return Ok(None);
            }
            for &i in &rows[ptr[j]..mid] {
                scratch.iw.push(i as u32);
            }
            for &i in lower {
                let pos = scratch.write_ptr[i];
                if pos == ptr[i + 1] || rows[pos] != j {
                    return Ok(None);
                }
                scratch.write_ptr[i] = pos + 1;
                scratch.iw.push(i as u32);
            }
        }
        scratch.adj_ptr.push(scratch.iw.len());
        let sym = symbolic_analysis_from_preloaded_iw(n, dense_threshold, scratch)?;
        let estimated_lnz = sym.l_col_ptr[n];
        Ok(Some(AmdOrder {
            perm: sym.perm,
            inv_perm: sym.inv_perm,
            estimated_lnz,
        }))
    })
    .transpose()
}

#[inline]
fn scatter_sym_adj<'a>(
    n: usize,
    adj_ptr: &[usize],
    write_ptr: &mut Vec<usize>,
    dst: &mut [u32],
    strict_lower: &impl Fn(usize) -> &'a [u32],
) {
    write_ptr.clear();
    write_ptr.extend_from_slice(&adj_ptr[..n]);
    for j in 0..n {
        let rows = strict_lower(j);
        let pos = write_ptr[j];
        dst[pos..pos + rows.len()].copy_from_slice(rows);
        write_ptr[j] = pos + rows.len();
        let j32 = j as u32;
        for &i in rows {
            let wi = &mut write_ptr[i as usize];
            dst[*wi] = j32;
            *wi += 1;
        }
    }
}

/// Build symbolic Cholesky metadata from validated per-column strict-lower row lists (`row > col`).
pub(crate) fn lower_symbolic_with_dense_factor<'a>(
    n: usize,
    strict_lower: impl Fn(usize) -> &'a [u32],
    dense_threshold: usize,
) -> Result<SymbolicCholesky> {
    ensure_u32_dim(n)?;
    with_amd_scratch(|scratch| {
        scratch.adj_ptr.clear();
        scratch.adj_ptr.resize(n + 1, 0);
        for j in 0..n {
            let rows = strict_lower(j);
            scratch.adj_ptr[j + 1] += rows.len();
            for &i in rows {
                scratch.adj_ptr[(i as usize) + 1] += 1;
            }
        }
        let mut has_dense = false;
        for j in 0..n {
            let deg = scratch.adj_ptr[j + 1];
            has_dense |= deg > dense_threshold;
            scratch.adj_ptr[j + 1] = scratch.adj_ptr[j] + deg;
        }
        let total_edges = scratch.adj_ptr[n];
        if total_edges == 0 {
            let mut l_col_ptr = Vec::with_capacity(n + 1);
            l_col_ptr.extend(0..=n);
            return Ok(SymbolicCholesky {
                perm: (0..n).collect(),
                inv_perm: (0..n).collect(),
                parent: vec![NONE; n],
                l_col_ptr,
            });
        }
        if !has_dense {
            let init_iw_cap = total_edges + (total_edges / 5) + (2 * n) + 16;
            if init_iw_cap >= NONE32 as usize {
                return Err(Error::NumericalInstability {
                    detail: "AMD quotient-graph workspace exceeded u32::MAX".to_owned(),
                });
            }
            scratch.iw.clear();
            crate::reserve_len(&mut scratch.iw, init_iw_cap)?;
            scratch.iw.resize(total_edges, 0);
            scatter_sym_adj(
                n,
                &scratch.adj_ptr,
                &mut scratch.write_ptr,
                &mut scratch.iw[..total_edges],
                &strict_lower,
            );
            return symbolic_analysis_from_preloaded_iw(n, dense_threshold, scratch);
        }

        let mut idx = crate::filled_vec(total_edges, 0_u32)?;
        scatter_sym_adj(
            n,
            &scratch.adj_ptr,
            &mut scratch.write_ptr,
            &mut idx,
            &strict_lower,
        );
        let ptr = scratch.adj_ptr.clone();
        symbolic_analysis_with_scratch(&ptr, &idx, dense_threshold, scratch)
    })
}

fn order_graph(ptr: &[usize], rows: &[u32], dense_threshold: usize) -> Result<AmdOrder> {
    let n = ptr.len() - 1;
    let sym = symbolic_analysis(ptr, rows, dense_threshold)?;
    let estimated_lnz = sym.l_col_ptr[n];
    Ok(AmdOrder {
        perm: sym.perm,
        inv_perm: sym.inv_perm,
        estimated_lnz,
    })
}

fn symbolic_analysis(
    ptr: &[usize],
    rows: &[u32],
    dense_threshold: usize,
) -> Result<SymbolicCholesky> {
    with_amd_scratch(|scratch| symbolic_analysis_with_scratch(ptr, rows, dense_threshold, scratch))
}

fn symbolic_analysis_with_scratch(
    ptr: &[usize],
    rows: &[u32],
    dense_threshold: usize,
    scratch: &mut AmdScratch,
) -> Result<SymbolicCholesky> {
    let n = ptr.len() - 1;
    let QuotientOrder {
        mut perm,
        mut inv_perm,
        parent_by_vertex,
        exact,
    } = run_amd_quotient_graph_with_scratch(n, ptr, rows, dense_threshold, false, scratch)?;
    finish_symbolic_cholesky(
        n,
        Some((ptr, rows)),
        &mut perm,
        &mut inv_perm,
        &parent_by_vertex,
        exact.as_deref(),
        scratch,
    )
}

fn symbolic_analysis_from_preloaded_iw(
    n: usize,
    dense_threshold: usize,
    scratch: &mut AmdScratch,
) -> Result<SymbolicCholesky> {
    let QuotientOrder {
        mut perm,
        mut inv_perm,
        parent_by_vertex,
        exact,
    } = run_amd_quotient_graph_preloaded(n, dense_threshold, scratch)?;
    finish_symbolic_cholesky(
        n,
        None,
        &mut perm,
        &mut inv_perm,
        &parent_by_vertex,
        exact.as_deref(),
        scratch,
    )
}

fn finish_symbolic_cholesky(
    n: usize,
    graph: Option<(&[usize], &[u32])>,
    perm: &mut Vec<usize>,
    inv_perm: &mut Vec<usize>,
    parent_by_vertex: &[usize],
    exact: Option<&[u32]>,
    scratch: &mut AmdScratch,
) -> Result<SymbolicCholesky> {
    let parent =
        postorder_etree_with_scratch(parent_by_vertex, perm, inv_perm, &mut scratch.write_ptr);

    let mut l_col_ptr = Vec::with_capacity(n + 1);
    let mut total = 0;
    l_col_ptr.push(total);
    if let Some(degree) = exact {
        for &i in perm.iter() {
            total = add_count(total, (degree[i] as usize) + 1)?;
            l_col_ptr.push(total);
        }
    } else if let Some((ptr, rows)) = graph {
        for count in col_counts(ptr, rows, perm, inv_perm, &parent)? {
            total = add_count(total, count + 1)?;
            l_col_ptr.push(total);
        }
    }
    Ok(SymbolicCholesky {
        perm: core::mem::take(perm),
        inv_perm: core::mem::take(inv_perm),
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
) -> Result<(Vec<usize>, Vec<u32>)> {
    ensure_u32_dim(n)?;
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
    let mut raw_v = vec![0_u32; bucket_ptr[n]];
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
            raw_v[pos] = v as u32;
            write_cursor[u] = pos + 1;
        }
    }

    // Pass 2: Deduplicate (u, v) while counting upper column lengths.
    let mut stamp = write_cursor;
    stamp.fill(0);
    let mut u_counts = vec![0_usize; n];
    for u in 0..n {
        let tag = u + 1;
        for &v_u32 in &raw_v[bucket_ptr[u]..bucket_ptr[u + 1]] {
            let v = v_u32 as usize;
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
    let mut u_row_idx = vec![0_u32; u_col_ptr[n]];
    let mut u_write = u_counts;
    u_write.copy_from_slice(&u_col_ptr[..n]);

    stamp.fill(0);
    for u in 0..n {
        let tag = u + 1;
        let u32_id = u as u32;
        for &v_u32 in &raw_v[bucket_ptr[u]..bucket_ptr[u + 1]] {
            let v = v_u32 as usize;
            if stamp[v] != tag {
                stamp[v] = tag;
                let pos = u_write[v];
                u_row_idx[pos] = u32_id;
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
    column: impl Fn(usize) -> &'a [u32],
) -> Result<(Vec<usize>, Vec<u32>)> {
    let mut ptr = vec![0; n + 1];
    for j in 0..n {
        let rows = column(j);
        ptr[j + 1] += rows.len();
        for &i in rows {
            ptr[(i as usize) + 1] += 1;
        }
    }
    for j in 0..n {
        ptr[j + 1] += ptr[j];
    }
    let mut idx = crate::filled_vec(ptr[n], 0_u32)?;
    let mut write = ptr[..n].to_vec();
    for j in 0..n {
        let rows = column(j);
        let pos = write[j];
        idx[pos..pos + rows.len()].copy_from_slice(rows);
        write[j] += rows.len();
        let j32 = j as u32;
        for &i in rows {
            let iu = i as usize;
            idx[write[iu]] = j32;
            write[iu] += 1;
        }
    }
    Ok((ptr, idx))
}

/// Liu's virtual path compression on the permuted strict upper triangle.
/// Read the original symmetric adjacency directly in elimination order.
/// Return parent links in original vertex IDs, as for the quotient graph.
fn etree(ptr: &[usize], rows: &[u32], perm: &[usize], inv: &[usize]) -> Vec<usize> {
    let n = perm.len();
    let mut parent = vec![NONE; n];
    let mut ancestor = vec![NONE; n];
    for (k, &v) in perm.iter().enumerate() {
        for &i in &rows[ptr[v]..ptr[v + 1]] {
            let mut r = inv[i as usize];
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
    let mut scratch = Vec::new();
    postorder_etree_with_scratch(raw, perm, inv, &mut scratch)
}

fn postorder_etree_with_scratch(
    raw: &[usize],
    perm: &mut [usize],
    inv: &mut [usize],
    end: &mut Vec<usize>,
) -> Vec<usize> {
    let n = perm.len();
    end.clear();
    end.resize(n + 1, 1_usize);
    for &j in perm.iter() {
        let p = raw[j];
        if p != NONE {
            end[p] += end[j];
        }
    }
    // On entry j still holds its size, while its parent holds the first
    // position beyond the remaining child intervals.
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
    rows: &[u32],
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
            let i = inv[u as usize];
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
// Compact `u32` fields (`32` bytes = 2 rows per cache line) halve L1/L2 cache
// traffic and working-set footprint during quotient-graph elimination.
#[derive(Clone, Copy, Default)]
struct Row {
    start: u32,
    len: u32,
    elements: u32,
    weight: u32,
    degree: u32,
    // A clique element is never in a degree bucket. After elimination
    // these slots hold the pivot stamp, total mass and external mass.
    reached: u32,
    prev: u32,
    next: u32,
}

#[derive(Default)]
struct AmdScratch {
    adj_ptr: Vec<usize>,
    write_ptr: Vec<usize>,
    iw: Vec<u32>,
    iw_scratch: Vec<u32>,
    rows: Vec<Row>,
    bucket_head: Vec<u32>,
    member_next: Vec<u32>,
    member_tail: Vec<u32>,
    lp: Vec<u32>,
    mark: Vec<u32>,
    mark_tag: u32,
    hash_head: Vec<(u32, u32)>,
    hash_tag: u32,
    degrees_out: Vec<u32>,
}

impl AmdScratch {
    fn capacity_bytes(&self) -> usize {
        (self.adj_ptr.capacity() + self.write_ptr.capacity()) * size_of::<usize>()
            + (self.iw.capacity()
                + self.iw_scratch.capacity()
                + self.bucket_head.capacity()
                + self.member_next.capacity()
                + self.member_tail.capacity()
                + self.lp.capacity()
                + self.mark.capacity()
                + self.degrees_out.capacity())
                * size_of::<u32>()
            + self.rows.capacity() * size_of::<Row>()
            + self.hash_head.capacity() * size_of::<(u32, u32)>()
    }
}

fn with_amd_scratch<R>(f: impl FnOnce(&mut AmdScratch) -> Result<R>) -> Result<R> {
    std::thread_local! {
        static CACHE: core::cell::RefCell<AmdScratch> =
            core::cell::RefCell::new(AmdScratch::default());
    }
    struct Trim<'a>(&'a mut AmdScratch);
    impl Drop for Trim<'_> {
        fn drop(&mut self) {
            if self.0.capacity_bytes() > MAX_AMD_SCRATCH_BYTES {
                *self.0 = AmdScratch::default();
            }
        }
    }
    CACHE.with(|cell| {
        if let Ok(mut guard) = cell.try_borrow_mut() {
            let clean = Trim(&mut guard);
            f(clean.0)
        } else {
            let mut tmp = AmdScratch::default();
            f(&mut tmp)
        }
    })
}

/// Fast 32-bit multiplicative avalanche hash for order-independent supervariable set hashing.
/// Exact set equality is verified by [`indistinguishable`], so supervariable merges are exact.
#[inline(always)]
const fn hash_id(x: u32) -> u32 {
    let h = x.wrapping_mul(0x9E37_79B9);
    h ^ (h >> 16)
}

/// Advance a `u32` stamp counter, clearing the full `marks` buffer on wrap-around.
#[inline(always)]
fn next_stamp(tag: &mut u32, marks: &mut [u32]) -> u32 {
    if *tag == u32::MAX {
        marks.fill(0);
        *tag = 1;
    } else {
        *tag += 1;
    }
    *tag
}

/// Advance a `u32` hash-epoch counter, clearing the full `table` on wrap-around.
#[inline(always)]
fn next_hash_epoch(tag: &mut u32, table: &mut [(u32, u32)]) -> u32 {
    if *tag == u32::MAX {
        table.fill((0, 0));
        *tag = 1;
    } else {
        *tag += 1;
    }
    *tag
}

/// Degree-bucket doubly linked list for $O(1)$ minimum-degree pivot selection and updates.
struct DegreeBuckets<'a> {
    head: &'a mut [u32],
    min_deg: usize,
}

impl<'a> DegreeBuckets<'a> {
    fn new(head: &'a mut [u32]) -> Self {
        head.fill(NONE32);
        Self { head, min_deg: 0 }
    }

    #[inline(always)]
    fn insert(&mut self, rows: &mut [Row], v: u32) {
        let vu = v as usize;
        let bucket = rows[vu].degree as usize;
        let old_head = self.head[bucket];
        rows[vu].prev = NONE32;
        rows[vu].next = old_head;
        if old_head != NONE32 {
            rows[old_head as usize].prev = v;
        }
        self.head[bucket] = v;
        self.min_deg = self.min_deg.min(bucket);
    }

    #[inline(always)]
    fn remove(&mut self, rows: &mut [Row], v: u32) {
        let Row {
            prev, next, degree, ..
        } = rows[v as usize];
        if prev == NONE32 {
            self.head[degree as usize] = next;
        } else {
            rows[prev as usize].next = next;
        }
        if next != NONE32 {
            rows[next as usize].prev = prev;
        }
    }

    #[inline(always)]
    fn pop_min(&mut self, rows: &mut [Row]) -> Option<u32> {
        while self.min_deg < self.head.len() && self.head[self.min_deg] == NONE32 {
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
fn compact_iw(rows: &mut [Row], iw: &mut Vec<u32>, scratch: &mut Vec<u32>) -> Result<()> {
    scratch.clear();
    crate::reserve_len(scratch, iw.capacity())?;
    for row in rows {
        let start = scratch.len() as u32;
        // Only a pending parent has zero live length but a saved clique.
        let len = row.len.max(row.elements) as usize;
        if len != 0 {
            let rs = row.start as usize;
            scratch.extend_from_slice(&iw[rs..rs + len]);
        }
        row.start = start;
    }
    core::mem::swap(iw, scratch);
    Ok(())
}

/// The elements of a row are appended in elimination order. The remaining
/// adjacent vertices may be rotated, so compare those as unordered sets.
#[inline(always)]
fn indistinguishable(a: &Row, b: &Row, iw: &[u32], mark: &mut [u32], mark_tag: &mut u32) -> bool {
    if a.len != b.len || a.elements != b.elements {
        return false;
    }
    let a_start = a.start as usize;
    let b_start = b.start as usize;
    let len = a.len as usize;
    let ne = a.elements as usize;
    let (ae, av) = iw[a_start..a_start + len].split_at(ne);
    let (be, bv) = iw[b_start..b_start + len].split_at(ne);
    if ae != be {
        return false;
    }
    match av.len() {
        0 => true,
        1 => av[0] == bv[0],
        2 => (av[0] == bv[0] && av[1] == bv[1]) || (av[0] == bv[1] && av[1] == bv[0]),
        _ => {
            let tag = next_stamp(mark_tag, mark);
            for &v in av {
                mark[v as usize] = tag;
            }
            bv.iter().all(|&v| mark[v as usize] == tag)
        }
    }
}

// A reached vertex leaves its degree bucket until its external degree
// has been recomputed. Charge its weight to each incident element once.
#[inline(always)]
fn visit(
    rows: &mut [Row],
    iw: &[u32],
    buckets: &mut DegreeBuckets<'_>,
    lp: &mut Vec<u32>,
    lp_mass: &mut u32,
    p: u32,
    j: u32,
) {
    let ju = j as usize;
    let row = rows[ju];
    if row.weight != 0 && row.reached != p {
        rows[ju].reached = p;
        *lp_mass += row.weight;
        buckets.remove(rows, j);
        let rs = row.start as usize;
        let ne = row.elements as usize;
        for &e in &iw[rs..rs + ne] {
            let erow = &mut rows[e as usize];
            if erow.len != 0 {
                if erow.reached != p {
                    erow.reached = p;
                    erow.next = erow.prev;
                }
                erow.next -= row.weight;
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
    exact: Option<Vec<u32>>,
}

fn run_amd_quotient_graph_preloaded(
    n: usize,
    dense_threshold: usize,
    scratch: &mut AmdScratch,
) -> Result<QuotientOrder> {
    let adj_ptr = core::mem::take(&mut scratch.adj_ptr);
    let res = run_amd_quotient_graph_with_scratch(n, &adj_ptr, &[], dense_threshold, true, scratch);
    scratch.adj_ptr = adj_ptr;
    res
}

/// Run Amestoy–Davis–Duff quotient-graph AMD on clean symmetric adjacency `(adj_ptr, adj_idx)`.
///
/// Also recover the elimination tree and exact strict column counts when
/// every vertex participates in the quotient graph.
fn run_amd_quotient_graph_with_scratch(
    n: usize,
    adj_ptr: &[usize],
    adj_idx: &[u32],
    dense_threshold: usize,
    iw_preloaded: bool,
    scratch: &mut AmdScratch,
) -> Result<QuotientOrder> {
    ensure_u32_dim(n)?;
    let total_edges = adj_ptr[n];
    if total_edges == 0 {
        return Ok(QuotientOrder {
            perm: (0..n).collect(),
            inv_perm: (0..n).collect(),
            parent_by_vertex: vec![NONE; n],
            exact: Some(vec![0; n]),
        });
    }

    let has_dense = !iw_preloaded && (0..n).any(|v| adj_ptr[v + 1] - adj_ptr[v] > dense_threshold);
    let mut is_dense = Vec::new();
    let mut dense_nodes = Vec::new();
    if has_dense {
        is_dense.resize(n, false);
        for v in 0..n {
            if adj_ptr[v + 1] - adj_ptr[v] > dense_threshold {
                is_dense[v] = true;
                dense_nodes.push(v);
            }
        }
    }

    let mut raw_perm = Vec::with_capacity(n);
    scratch.member_tail.clear();
    crate::reserve_len(&mut scratch.member_tail, n)?;
    scratch.member_tail.extend(0..n as u32);

    if !iw_preloaded {
        let init_iw_cap = total_edges + (total_edges / 5) + (2 * n) + 16;
        if init_iw_cap >= NONE32 as usize {
            return Err(Error::NumericalInstability {
                detail: "AMD quotient-graph workspace exceeded u32::MAX".to_owned(),
            });
        }
        scratch.iw.clear();
        crate::reserve_len(&mut scratch.iw, init_iw_cap)?;
        if !has_dense {
            scratch.iw.extend_from_slice(adj_idx);
        }
    }

    scratch.rows.clear();
    crate::reserve_len(&mut scratch.rows, n)?;
    scratch.rows.resize(n, Row::default());

    scratch.member_next.clear();
    crate::reserve_len(&mut scratch.member_next, n)?;
    scratch.member_next.resize(n, NONE32);
    let mut pending = NONE32;

    scratch.bucket_head.clear();
    crate::reserve_len(&mut scratch.bucket_head, n)?;
    scratch.bucket_head.resize(n, NONE32);
    let mut buckets = DegreeBuckets::new(&mut scratch.bucket_head[..n]);
    let mut n_active = 0_u32;

    if !has_dense {
        for v in 0..n {
            let start = adj_ptr[v];
            let d = adj_ptr[v + 1] - start;
            if d == 0 {
                raw_perm.push(v);
            } else {
                scratch.rows[v] = Row {
                    start: start as u32,
                    len: d as u32,
                    elements: 0,
                    weight: 1,
                    degree: d as u32,
                    reached: NONE32,
                    prev: NONE32,
                    next: NONE32,
                };
                buckets.insert(&mut scratch.rows, v as u32);
                n_active += 1;
            }
        }
    } else {
        for v in 0..n {
            if is_dense[v] {
                continue;
            }
            let start = scratch.iw.len();
            for &u in &adj_idx[adj_ptr[v]..adj_ptr[v + 1]] {
                if !is_dense[u as usize] {
                    scratch.iw.push(u);
                }
            }
            let d = scratch.iw.len() - start;
            if d == 0 {
                raw_perm.push(v);
            } else {
                scratch.rows[v] = Row {
                    start: start as u32,
                    len: d as u32,
                    elements: 0,
                    weight: 1,
                    degree: d as u32,
                    reached: NONE32,
                    prev: NONE32,
                    next: NONE32,
                };
                buckets.insert(&mut scratch.rows, v as u32);
                n_active += 1;
            }
        }
    }

    if scratch.mark.len() < n {
        crate::reserve_len(&mut scratch.mark, n)?;
        scratch.mark.resize(n, 0);
    }
    let hash_len = n.div_ceil(4).next_power_of_two();
    let hash_mask = hash_len - 1;
    if scratch.hash_head.len() < hash_len {
        crate::reserve_len(&mut scratch.hash_head, hash_len)?;
        scratch.hash_head.resize(hash_len, (0, 0));
    }
    scratch.lp.clear();
    crate::reserve_len(&mut scratch.lp, n)?;

    let AmdScratch {
        iw,
        iw_scratch,
        rows,
        member_next,
        member_tail,
        lp,
        mark,
        mark_tag,
        hash_head,
        hash_tag,
        ..
    } = scratch;

    let mut nel = 0_u32;
    while nel < n_active {
        let p = buckets
            .pop_min(rows)
            .ok_or_else(|| Error::NumericalInstability {
                detail: "AMD lost an active principal vertex".to_owned(),
            })?;
        let pu = p as usize;

        let Row {
            start,
            len,
            elements: ne,
            weight: nv_p,
            ..
        } = rows[pu];
        nel += nv_p;
        rows[pu].weight = 0;
        rows[pu].len = 0;
        rows[pu].elements = 0;

        let start_u = start as usize;
        let ne_u = ne as usize;
        let len_u = len as usize;

        // Form the exact reach and absorb incident elements. Keep the
        // largest released segment for possible reuse by the new clique.
        lp.clear();
        let mut lp_mass = 0_u32;
        let mut released = (len_u, start_u);
        for &e in &iw[start_u..start_u + ne_u] {
            let eu = e as usize;
            let row = rows[eu];
            let rlen = row.len as usize;
            let rstart = row.start as usize;
            if rlen > released.0 {
                released = (rlen, rstart);
            }
            if rlen != 0 {
                for &j in &iw[rstart..rstart + rlen] {
                    visit(rows, iw, &mut buckets, lp, &mut lp_mass, p, j);
                }
                rows[eu].len = 0;
                // The first pivot incident to this clique is the first
                // later neighbor of its final member.
                member_next[member_tail[eu] as usize] = p;
            }
        }
        for &j in &iw[start_u + ne_u..start_u + len_u] {
            visit(rows, iw, &mut buckets, lp, &mut lp_mass, p, j);
        }

        let mut member = p;
        let mut count = lp_mass + nv_p;
        while member != NONE32 {
            let mu = member as usize;
            raw_perm.push(mu);
            count -= 1;
            rows[mu].degree = count;
            member = member_next[mu];
        }

        if lp.is_empty() {
            continue;
        }

        let rem_active = n_active - nel;
        let h_epoch = next_hash_epoch(hash_tag, hash_head);
        let mut first_live = lp.len();
        for q in (0..lp.len()).rev() {
            let i = lp[q];
            let iu = i as usize;
            let Row {
                start: base,
                elements: cur_ei,
                len: cur_pi,
                weight: nvi,
                ..
            } = rows[iu];
            let lp_minus_i = lp_mass - nvi;
            let base_u = base as usize;
            let ei_u = cur_ei as usize;
            let pi_u = cur_pi as usize;
            let indices = &mut iw[base_u..base_u + pi_u];

            let mut w_e = 0_usize;
            let mut ext_deg = lp_minus_i;
            let mut h = 0_u32;

            for idx in 0..ei_u {
                let e = indices[idx];
                let eu = e as usize;
                if rows[eu].len != 0 {
                    let rem = rows[eu].next; // external mass
                    if rem == 0 {
                        rows[eu].elements = rows[eu].len;
                        rows[eu].len = 0;
                        rows[eu].next = pending;
                        rows[eu].prev = member_tail[eu];
                        pending = e;
                    } else {
                        indices[w_e] = e;
                        w_e += 1;
                        ext_deg = ext_deg.saturating_add(rem);
                        h = h.wrapping_add(hash_id(e));
                    }
                }
            }

            let mut w_v = w_e;
            for idx in ei_u..pi_u {
                let v = indices[idx];
                let r_v = rows[v as usize];
                if r_v.weight == 0 || r_v.reached == p {
                    continue;
                }
                indices[w_v] = v;
                w_v += 1;
                ext_deg = ext_deg.saturating_add(r_v.weight);
                h = h.wrapping_add(hash_id(v));
            }

            rows[iu].elements = w_e as u32;
            rows[iu].len = w_v as u32;

            let max_deg = rem_active - nvi;
            let prev_bound = rows[iu].degree.saturating_sub(nv_p) + lp_minus_i;
            rows[iu].degree = ext_deg.min(prev_bound).min(max_deg);

            let bucket = h as usize & hash_mask;
            let (epoch, head) = hash_head[bucket];
            let mut j = if epoch == h_epoch { head } else { NONE32 };
            rows[iu].next = j;
            while j != NONE32 {
                let ju = j as usize;
                if indistinguishable(&rows[iu], &rows[ju], iw, mark, mark_tag) {
                    member_next[member_tail[ju] as usize] = i;
                    member_tail[ju] = member_tail[iu];
                    rows[ju].weight += nvi;
                    rows[ju].degree = rows[ju].degree.saturating_sub(nvi);
                    rows[iu].weight = 0;
                    rows[iu].len = 0;
                    rows[iu].elements = 0;
                    break;
                }
                j = rows[ju].next;
            }
            if j == NONE32 {
                hash_head[bucket] = (h_epoch, i);
                first_live -= 1;
                lp[first_live] = i;
            }
        }

        let survivors = &lp[first_live..];
        if survivors.len() <= 1 {
            if let Some(&only) = survivors.first() {
                member_next[member_tail[pu] as usize] = only;
                buckets.insert(rows, only);
            }
            continue;
        }

        for &i in survivors {
            let row = &mut rows[i as usize];
            let r_start = row.start as usize;
            let r_el = row.elements as usize;
            let r_len = row.len as usize;
            let edge = r_start + r_el;
            if r_len > r_el {
                iw[r_start + r_len] = iw[edge];
            }
            iw[edge] = p;
            row.elements += 1;
            row.len += 1;
            buckets.insert(rows, i);
        }

        let pos = if survivors.len() <= released.0 {
            iw[released.1..released.1 + survivors.len()].copy_from_slice(survivors);
            released.1
        } else {
            if iw.capacity() - iw.len() < survivors.len() {
                compact_iw(rows, iw, iw_scratch)?;
            }
            let pos = iw.len();
            iw.extend_from_slice(survivors);
            pos
        };
        rows[pu].start = pos as u32;
        rows[pu].len = survivors.len() as u32;
        rows[pu].prev = lp_mass;
        rows[pu].reached = NONE32;
    }

    raw_perm.extend_from_slice(&dense_nodes);
    let inv_perm = inverse_order(n, &raw_perm, Vec::with_capacity(n))?;
    let (parent_by_vertex, exact) = if dense_nodes.is_empty() {
        while pending != NONE32 {
            let row = rows[pending as usize];
            let rs = row.start as usize;
            let clique = &iw[rs..rs + (row.elements as usize)];
            let last_member = row.prev as usize;
            let earliest = clique
                .iter()
                .copied()
                .min_by_key(|&v| inv_perm[v as usize])
                .ok_or_else(|| Error::NumericalInstability {
                    detail: "AMD lost a pending clique".to_owned(),
                })?;
            member_next[last_member] = earliest;
            pending = row.next;
        }
        let parent_vec: Vec<usize> = member_next[..n]
            .iter()
            .map(|&p| if p == NONE32 { NONE } else { p as usize })
            .collect();
        scratch.degrees_out.clear();
        crate::reserve_len(&mut scratch.degrees_out, n)?;
        scratch
            .degrees_out
            .extend(scratch.rows[..n].iter().map(|r| r.degree));
        (parent_vec, Some(core::mem::take(&mut scratch.degrees_out)))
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
        AmdOrder, DEFAULT_AMD_DENSE_FACTOR, NONE32, QuotientOrder, amd_order, amd_order_csc,
        amd_order_csc_with_dense_factor, amd_order_with_dense_factor, resolve_dense_threshold,
        run_amd_quotient_graph_with_scratch, strict_lnz_for_order, with_amd_scratch,
    };
    use crate::csc::{CscMat, CscView};
    use linearspan_core::{Error, Result};

    fn full_pattern(a: CscView<'_, f64>) -> Option<(Vec<usize>, Vec<u32>)> {
        let ptr = a.col_ptr();
        let rows = a.row_idx();
        let n = a.ncols();
        if n >= NONE32 as usize {
            return None;
        }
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
                out.push(i as u32);
            }
            for &i in lower {
                let pos = next[i];
                if pos == ptr[i + 1] || rows[pos] != j {
                    return None;
                }
                next[i] += 1;
                out.push(i as u32);
            }
        }
        starts.push(out.len());
        Some((starts, out))
    }

    fn run_amd_quotient_graph(
        n: usize,
        adj_ptr: &[usize],
        adj_idx: &[u32],
        dense_threshold: usize,
    ) -> Result<QuotientOrder> {
        with_amd_scratch(|scratch| {
            run_amd_quotient_graph_with_scratch(
                n,
                adj_ptr,
                adj_idx,
                dense_threshold,
                false,
                scratch,
            )
        })
    }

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
            let (ptr, rows) = full_pattern(matrix.as_view()).unwrap();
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
        let order = run_amd_quotient_graph(n, &ptr, &rows, thresh).unwrap();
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

    #[test]
    fn amd_tls_scratch_fits_4_mib_for_2d_50x50_and_3d_24_cubed_and_trims_oversize() {
        let g2d = build_grid_laplacian(50, 50);
        let _ = amd_order_csc(g2d.as_view()).unwrap();
        let bytes_2d = with_amd_scratch(|s| Ok(s.capacity_bytes())).unwrap();
        assert!(
            (1..=super::MAX_AMD_SCRATCH_BYTES).contains(&bytes_2d),
            "2D 50x50 AmdScratch={bytes_2d} exceeded 4 MiB"
        );

        let d = 24_usize;
        let n = d * d * d;
        let mut triplets = Vec::with_capacity(7 * n);
        for z in 0..d {
            for y in 0..d {
                for x in 0..d {
                    let u = (z * d + y) * d + x;
                    triplets.push((u, u, 6.5));
                    if x + 1 < d {
                        let v = u + 1;
                        triplets.push((u, v, -1.0));
                        triplets.push((v, u, -1.0));
                    }
                    if y + 1 < d {
                        let v = u + d;
                        triplets.push((u, v, -1.0));
                        triplets.push((v, u, -1.0));
                    }
                    if z + 1 < d {
                        let v = u + d * d;
                        triplets.push((u, v, -1.0));
                        triplets.push((v, u, -1.0));
                    }
                }
            }
        }
        let g3d = CscMat::from_triplets(n, n, &triplets).unwrap();
        let _ = amd_order_csc(g3d.as_view()).unwrap();
        let bytes_3d = with_amd_scratch(|s| Ok(s.capacity_bytes())).unwrap();
        assert!(
            (1..=super::MAX_AMD_SCRATCH_BYTES).contains(&bytes_3d),
            "3D 24^3 AmdScratch={bytes_3d} exceeded 4 MiB"
        );

        // Oversize scratch (> 4 MiB) is trimmed back to 0 on Drop.
        with_amd_scratch(|s| {
            s.iw.reserve_exact(super::MAX_AMD_SCRATCH_BYTES / 4 + 64);
            Ok(())
        })
        .unwrap();
        let after_trim = with_amd_scratch(|s| Ok(s.capacity_bytes())).unwrap();
        assert_eq!(after_trim, 0);
    }
}
