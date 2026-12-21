//! Reusable symbolic analysis ([`SymbolicSparseCholesky`]) for up-looking sparse Cholesky
//! factorization ($P D A D P^\top = L L^\top$).

use std::sync::Arc;

use crate::amd::{
    DEFAULT_AMD_DENSE_FACTOR, NONE, SymbolicCholesky, lower_symbolic_with_dense_factor,
    resolve_dense_threshold,
};
use crate::csc::CscView;
use crate::{filled_vec, reserve_len};
use linearspan_core::{Error, Result, Workspace};

#[derive(Debug, PartialEq, Eq)]
pub(crate) struct SymbolicInner {
    pub(crate) n: usize,
    pub(crate) perm: Vec<usize>,
    pub(crate) inv_perm: Vec<usize>,
    pub(crate) parent: Vec<usize>,
    pub(crate) l_col_ptr: Vec<usize>,
    pub(crate) row_starts: Vec<usize>,
    pub(crate) l_row_idx: Vec<usize>,
    pub(crate) base_widths: Vec<u8>,
    pub(crate) panels: Vec<usize>,
    pub(crate) row_panel_ptr: Vec<usize>,
    pub(crate) row_panels: Vec<usize>,
    pub(crate) lower_col_ptr: Vec<usize>,
    pub(crate) lower_row_idx: Vec<usize>,
    pub(crate) c_col_ptr: Vec<usize>,
    pub(crate) c_row_idx: Vec<usize>,
    pub(crate) c_map: Vec<usize>,
}

/// Reusable symbolic analysis for sparse Cholesky factorization ($P D A D P^\top = L L^\top$).
///
/// Precomputes the Approximate Minimum Degree (AMD) fill-reducing permutation, postordered
/// elimination tree, exact supernode panel boundaries, compressed factor row indices,
/// topological row-panel elimination schedule, and permuted lower-to-upper scatter map from
/// strictly the lower triangle (`row >= col`) of a square [`CscView`].
///
/// Cloning `SymbolicSparseCholesky` is $O(1)$ (`Arc`-backed) with zero buffer copies, so one
/// symbolic factor can be shared freely across repeated [`super::SparseCholesky::factor_with_symbolic`]
/// and [`super::SparseCholesky::refactor_into`] calls.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SymbolicSparseCholesky {
    pub(crate) inner: Arc<SymbolicInner>,
}

impl SymbolicSparseCholesky {
    /// Analyze the lower-triangle (`row >= col`) sparsity pattern of a square [`CscView`] using
    /// the default SuiteSparse `AMD_DENSE` threshold multiplier (`dense_factor = 10.0`).
    ///
    /// Numeric values in `pattern` are ignored beyond [`CscView`] finiteness validation, so
    /// structural pattern matrices (including zero or indefinite values on the target sparsity
    /// pattern) are accepted.
    ///
    /// # Errors
    ///
    /// Propagates dimension, allocation, or symbolic nonzero overflow errors from
    /// [`Self::analyze_with_dense_factor`].
    #[inline]
    pub fn analyze(pattern: CscView<'_, f64>) -> Result<Self> {
        Self::analyze_with_dense_factor(pattern, DEFAULT_AMD_DENSE_FACTOR)
    }

    /// Analyze the lower-triangle (`row >= col`) sparsity pattern of a square [`CscView`] with a
    /// configurable AMD dense-vertex deferral multiplier `dense_factor` ($\alpha \ge 0$, or
    /// `f64::INFINITY` to disable dense-vertex deferral).
    ///
    /// # Errors
    ///
    /// Returns:
    /// - [`Error::DimensionMismatch`] if `pattern` is not square,
    /// - [`Error::NonFiniteInput`] if `dense_factor` is `NaN`,
    /// - [`Error::InvalidInput`] if `dense_factor < 0.0`,
    /// - [`Error::AllocationFailed`] if symbolic buffer allocation fails, or
    /// - [`Error::NumericalInstability`] if symbolic factor nonzero counts overflow `usize`.
    pub fn analyze_with_dense_factor(pattern: CscView<'_, f64>, dense_factor: f64) -> Result<Self> {
        let n = pattern.nrows();
        if pattern.ncols() != n {
            return Err(Error::DimensionMismatch {
                context: "SymbolicSparseCholesky matrix must be square".to_owned(),
                expected: n,
                actual: pattern.ncols(),
            });
        }
        if n > (usize::MAX >> 2) {
            return Err(Error::AllocationFailed {
                bytes: usize::MAX,
                align: align_of::<usize>(),
            });
        }
        let dense_threshold = resolve_dense_threshold(n, dense_factor)?;

        let col_ptr = pattern.col_ptr();
        let row_idx = pattern.row_idx();

        let mut lower_col_ptr = filled_vec(n + 1, 0_usize)?;
        let mut lower_starts = filled_vec(n, 0_usize)?;
        let mut lower_nnz = 0_usize;
        for col in 0..n {
            let start = col_ptr[col];
            let end = col_ptr[col + 1];
            let rows = &row_idx[start..end];
            let off = if rows.first() == Some(&col) {
                0
            } else {
                rows.partition_point(|&r| r < col)
            };
            let lower_start = start + off;
            lower_starts[col] = lower_start;
            lower_nnz = lower_nnz.checked_add(end - lower_start).ok_or_else(|| {
                Error::NumericalInstability {
                    detail: "lower-triangle nnz overflowed usize".to_owned(),
                }
            })?;
            lower_col_ptr[col + 1] = lower_nnz;
        }

        let mut lower_row_idx = filled_vec(lower_nnz, 0_usize)?;
        for col in 0..n {
            let src = &row_idx[lower_starts[col]..col_ptr[col + 1]];
            let dst = &mut lower_row_idx[lower_col_ptr[col]..lower_col_ptr[col + 1]];
            dst.copy_from_slice(src);
        }

        let SymbolicCholesky {
            perm,
            inv_perm,
            parent,
            l_col_ptr,
        } = lower_symbolic_with_dense_factor(
            n,
            |col| {
                let rows = &lower_row_idx[lower_col_ptr[col]..lower_col_ptr[col + 1]];
                &rows[usize::from(rows.first() == Some(&col))..]
            },
            dense_threshold,
        )?;

        // Precompute the permuted upper-triangle CSC structure of C = P D A D P^T and direct
        // value-scatter indices `c_map`, matching one-shot `build_permuted_upper_csc` identically.
        let mut counts = lower_starts;
        counts.fill(0);
        for orig_col in 0..n {
            let pcol = inv_perm[orig_col];
            for &orig_row in &lower_row_idx[lower_col_ptr[orig_col]..lower_col_ptr[orig_col + 1]] {
                let prow = inv_perm[orig_row];
                counts[prow.max(pcol)] += 1;
            }
        }

        let mut c_col_ptr = filled_vec(n + 1, 0_usize)?;
        for k in 0..n {
            c_col_ptr[k + 1] = c_col_ptr[k] + counts[k];
        }
        let mut c_row_idx = filled_vec(lower_nnz, 0_usize)?;
        let mut c_map = filled_vec(lower_nnz, 0_usize)?;
        let mut write = counts;
        write.copy_from_slice(&c_col_ptr[..n]);

        for orig_col in 0..n {
            let pcol = inv_perm[orig_col];
            let start = lower_col_ptr[orig_col];
            let end = lower_col_ptr[orig_col + 1];
            for (idx, &orig_row) in lower_row_idx[start..end].iter().enumerate() {
                let prow = inv_perm[orig_row];
                let lo = prow.min(pcol);
                let hi = prow.max(pcol);
                let pos = write[hi];
                c_row_idx[pos] = lo;
                c_map[start + idx] = pos;
                write[hi] = pos + 1;
            }
        }

        // Exact supernode widths (capped at 4 columns per register panel) and shared suffix starts.
        let mut base_widths = filled_vec(n, 1_u8)?;
        for j in (0..n.saturating_sub(1)).rev() {
            if parent[j] == j + 1
                && l_col_ptr[j + 1] - l_col_ptr[j] == (l_col_ptr[j + 2] - l_col_ptr[j + 1]) + 1
            {
                base_widths[j] = (base_widths[j + 1] + 1).min(4);
            }
        }

        let mut row_starts = Vec::new();
        reserve_len(&mut row_starts, n)?;
        let mut unique = 0_usize;
        for (&width, col) in base_widths.iter().zip(l_col_ptr.windows(2)) {
            row_starts.push(unique);
            unique += if width > 1 { 1 } else { col[1] - col[0] };
        }

        let mut l_row_idx = filled_vec(unique, 0_usize)?;
        let mut col_write = write;
        col_write.copy_from_slice(&l_col_ptr[..n]);
        let mut visited = filled_vec(n, 0_usize)?;
        let mut reach_stack = filled_vec(n, 0_usize)?;
        let strict_lnz = l_col_ptr[n].saturating_sub(n);
        let mut row_panel_ptr = filled_vec(n + 1, 0_usize)?;
        let mut row_panels = Vec::new();
        reserve_len(&mut row_panels, strict_lnz)?;

        for k in 0..n {
            let tag = k + 1;
            visited[k] = tag;
            let mut top = n;
            for &i in &c_row_idx[c_col_ptr[k]..c_col_ptr[k + 1]] {
                if i != k {
                    let mut path_len = 0_usize;
                    let mut r = i;
                    while r != NONE && visited[r] != tag {
                        reach_stack[path_len] = r;
                        path_len += 1;
                        visited[r] = tag;
                        r = parent[r];
                    }
                    top -= path_len;
                    reach_stack.copy_within(..path_len, top);
                }
            }
            let mut reach = &reach_stack[top..];
            while let Some(&j) = reach.first() {
                let width = usize::from(base_widths[j]).min(reach.len());
                let used = match width {
                    4 if reach[1] == j + 1 && reach[2] == j + 2 && reach[3] == j + 3 => 4,
                    3 if reach[1] == j + 1 && reach[2] == j + 2 => 3,
                    2 if reach[1] == j + 1 => 2,
                    _ => 1,
                };
                row_panels.push((j << 2) | (used - 1));
                for offset in 0..used {
                    let col = j + offset;
                    let pos = col_write[col];
                    l_row_idx[row_starts[col] + (pos - l_col_ptr[col])] = k;
                    col_write[col] = pos + 1;
                }
                reach = &reach[used..];
            }
            row_panel_ptr[k + 1] = row_panels.len();
            let k_pos = col_write[k];
            l_row_idx[row_starts[k] + (k_pos - l_col_ptr[k])] = k;
            col_write[k] = k_pos + 1;
        }
        row_panels.shrink_to_fit();

        for (j, &written) in col_write.iter().enumerate() {
            if written != l_col_ptr[j + 1] {
                return Err(Error::NumericalInstability {
                    detail: format!(
                        "symbolic Cholesky column count mismatch at column {j}: expected {}, wrote {}",
                        l_col_ptr[j + 1] - l_col_ptr[j],
                        written - l_col_ptr[j]
                    ),
                });
            }
        }

        let mut panels = Vec::new();
        reserve_len(&mut panels, n + 1)?;
        let mut first = 0_usize;
        while first < n {
            panels.push(first);
            first += usize::from(base_widths[first]);
        }
        panels.push(n);

        Ok(Self {
            inner: Arc::new(SymbolicInner {
                n,
                perm,
                inv_perm,
                parent,
                l_col_ptr,
                row_starts,
                l_row_idx,
                base_widths,
                panels,
                row_panel_ptr,
                row_panels,
                lower_col_ptr,
                lower_row_idx,
                c_col_ptr,
                c_row_idx,
                c_map,
            }),
        })
    }

    /// Exact [`Workspace`] byte capacity required for zero-allocation numeric factorization
    /// in [`super::SparseCholesky::factor_with_symbolic`] and
    /// [`super::SparseCholesky::refactor_into`].
    ///
    /// # Errors
    ///
    /// Returns [`Error::AllocationFailed`] if the workspace byte sum overflows `isize::MAX`.
    pub fn factor_workspace_bytes(&self) -> Result<usize> {
        let n = self.inner.n;
        let lower_nnz = self.inner.lower_row_idx.len();
        let b_cvals = Workspace::bytes_for::<f64>(lower_nnz)?;
        let b_x = Workspace::bytes_for::<f64>(n)?;
        let b_usize = Workspace::bytes_for::<usize>(n)?;
        let b_exps = Workspace::bytes_for::<u32>(n)?;
        b_cvals
            .checked_add(b_x)
            .and_then(|s| s.checked_add(b_usize))
            .and_then(|s| s.checked_add(b_exps))
            .ok_or(Error::AllocationFailed {
                bytes: usize::MAX,
                align: 64,
            })
    }

    /// Matrix dimension `n`.
    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        self.inner.n
    }

    /// Returns `true` if `n == 0`.
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.inner.n == 0
    }

    /// Exact number of stored nonzeros in the lower-triangular Cholesky factor $L$
    /// (including the $n$ diagonal entries).
    #[inline]
    #[must_use]
    pub fn nnz_l(&self) -> usize {
        self.inner.l_col_ptr[self.inner.n]
    }

    /// Fill-reducing permutation of length `n` (`(P A P^T)_{k, m} = A_{perm[k], perm[m]}`).
    #[inline]
    #[must_use]
    pub fn perm(&self) -> &[usize] {
        &self.inner.perm
    }

    /// Inverse permutation of length `n` (`inv_perm[perm[k]] == k`).
    #[inline]
    #[must_use]
    pub fn inv_perm(&self) -> &[usize] {
        &self.inner.inv_perm
    }

    /// CSC column pointers of $L$ (length `n + 1`, with `col_ptr()[n] == nnz_l()`).
    #[inline]
    #[must_use]
    pub fn col_ptr(&self) -> &[usize] {
        &self.inner.l_col_ptr
    }

    /// Postordered elimination tree of $P A P^\top$ (`parent()[k] > k`, or `usize::MAX` for roots).
    #[inline]
    #[must_use]
    pub fn parent(&self) -> &[usize] {
        &self.inner.parent
    }
}
