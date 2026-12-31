//! Reusable symbolic pattern analysis, column elimination tree, and fill-reducing
//! column ordering ([`SymbolicSparseLu`]) for nonsymmetric sparse $L U$ factorization.

use std::sync::Arc;

use linearspan_blas::blas3::gemm_workspace_bytes;
use linearspan_core::{Error, Par, Result, Workspace};

use crate::csc::{CscMat, CscView};
use crate::{filled_vec, reserve_len};

use super::panel::{MAX_SUP_W, PANEL_W};

/// Sentinel `u32` index denoting an absent slot, root parent, or unmapped row.
pub(crate) const NONE32: u32 = u32::MAX;

/// Checked 64-byte aligned workspace byte addition failing closed on `isize::MAX` overflow.
#[inline]
pub(crate) fn add_ws_bytes(a: usize, b: usize) -> Result<usize> {
    a.checked_add(b)
        .filter(|&s| s <= isize::MAX as usize)
        .ok_or(Error::AllocationFailed {
            bytes: usize::MAX,
            align: 64,
        })
}

/// Compute the exact cycle parity (`+1` for even, `-1` for odd) of a validated
/// bijection `perm` on `0..perm.len()` in $O(n)$ using caller-supplied `visited`
/// scratch of length `>= perm.len()`.
pub(crate) fn perm_cycle_parity_u32(perm: &[usize], visited: &mut [u32]) -> i8 {
    let n = perm.len();
    visited[..n].fill(0);
    let mut cycles = 0_usize;
    for start in 0..n {
        if visited[start] != 0 {
            continue;
        }
        cycles += 1;
        let mut cur = start;
        while visited[cur] == 0 {
            visited[cur] = 1;
            cur = perm[cur];
        }
    }
    if (n - cycles).is_multiple_of(2) {
        1
    } else {
        -1
    }
}

fn clone_slice_fallible<T: Copy>(src: &[T]) -> Result<Vec<T>> {
    let mut dst = Vec::new();
    reserve_len(&mut dst, src.len())?;
    dst.extend_from_slice(src);
    Ok(dst)
}

/// Compute the exact column elimination tree of $(A Q)^\top (A Q)$ in permuted column
/// coordinates `0..n` via virtual path compression, together with the portable symbolic
/// gate selecting the supernodal panel engine vs the 1-column simplicial kernel.
fn compute_col_etree_and_gate(
    n: usize,
    col_perm: &[usize],
    a_col_ptr: &[usize],
    a_row_idx: &[u32],
    ancestor: &mut [u32],
) -> Result<(Vec<u32>, bool)> {
    let mut etree_parent = filled_vec(n, NONE32)?;
    ancestor[..n].fill(NONE32);
    let mut prev_in_row = filled_vec(n, NONE32)?;

    let mut max_col_nnz = 0_usize;
    for (k, &orig_c) in col_perm.iter().enumerate() {
        let k32 = k as u32;
        let start = a_col_ptr[orig_c];
        let end = a_col_ptr[orig_c + 1];
        max_col_nnz = max_col_nnz.max(end - start);
        for &orig_r_u32 in &a_row_idx[start..end] {
            let orig_r = orig_r_u32 as usize;
            let j0 = prev_in_row[orig_r];
            if j0 != NONE32 {
                let mut curr = j0 as usize;
                while curr < k {
                    let nxt = ancestor[curr];
                    ancestor[curr] = k32;
                    if nxt == NONE32 {
                        etree_parent[curr] = k32;
                        break;
                    }
                    curr = nxt as usize;
                }
            }
            prev_in_row[orig_r] = k32;
        }
    }

    let nnz_a = a_row_idx.len();
    // Portable structural gate: tiny dimensions (< 32) and strictly low-degree chains
    // (diagonal, permutation, bidiagonal, tridiagonal: nnz(A) <= 3n and max col deg <= 3)
    // have zero BLAS-3 supernodes and run the O(n)-workspace 1-column simplicial kernel.
    // All 2D/3D grids, directed k-NN, FEM, circuit/hub, and general sparse matrices
    // activate the Supernodal Panel BLAS-3 engine.
    let use_supernodal = n >= 32 && !(nnz_a <= n.saturating_mul(3) && max_col_nnz <= 3);
    Ok((etree_parent, use_supernodal))
}

#[derive(Debug, PartialEq, Eq)]
pub(crate) struct SymbolicLuInner {
    pub(crate) n: usize,
    pub(crate) col_perm: Vec<usize>,
    pub(crate) col_inv_perm: Vec<usize>,
    pub(crate) col_parity: i8,
    pub(crate) a_col_ptr: Vec<usize>,
    pub(crate) a_row_idx: Vec<u32>,
    /// Column elimination tree of `(A Q)^T (A Q)` in permuted column coordinates `0..n`
    /// (`NONE32` for roots). Precomputed once in `O(nnz(A))` via virtual path compression.
    pub(crate) etree_parent: Vec<u32>,
    /// Portable symbolic gate selecting Supernodal Panel LU vs 1-column Simplicial LU.
    pub(crate) use_supernodal: bool,
}

/// Reusable column-ordering and CSC sparsity-pattern analysis for nonsymmetric sparse $L U$
/// factorization ($P D_r A D_c Q = L U$).
///
/// Precomputes and caches the fill-reducing column permutation $Q$ (and its exact cycle parity),
/// the column elimination tree of $(A Q)^\top (A Q)$, and the validated square CSC sparsity
/// pattern of $A$ so repeated factorizations on matrices sharing the same sparsity structure
/// skip column ordering and validate pattern equality in a single sequential scan.
///
/// Cloning `SymbolicSparseLu` is $O(1)$ (`Arc`-backed) with zero buffer copies.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SymbolicSparseLu {
    pub(crate) inner: Arc<SymbolicLuInner>,
}

impl SymbolicSparseLu {
    /// Analyze the sparsity pattern of a square owned [`CscMat`] using [`crate::colamd_order_csc`].
    ///
    /// Numeric values in `a` do not affect the symbolic analysis (including explicit `0.0` or
    /// singular numeric payloads on the target sparsity pattern).
    ///
    /// # Errors
    ///
    /// Propagates all errors from [`Self::analyze_view`].
    #[inline]
    pub fn analyze(a: &CscMat) -> Result<Self> {
        Self::analyze_view(a.as_view())
    }

    /// Analyze the sparsity pattern of a square [`CscView`] using [`crate::colamd_order_csc`].
    ///
    /// # Errors
    ///
    /// Returns:
    /// - [`Error::DimensionMismatch`] if `a` is not square (`a.nrows() != a.ncols()`),
    /// - [`Error::AllocationFailed`] if symbolic buffer allocation fails, or
    /// - [`Error::NumericalInstability`] if `a.nrows()` or `a.nnz()` exceeds `u32::MAX - 1`.
    pub fn analyze_view(a: CscView<'_, f64>) -> Result<Self> {
        let n = a.nrows();
        if a.ncols() != n {
            return Err(Error::DimensionMismatch {
                context: "SymbolicSparseLu matrix must be square".to_owned(),
                expected: n,
                actual: a.ncols(),
            });
        }
        Self::check_u32_bounds(n, a.nnz())?;
        if n == 0 {
            return Self::empty();
        }
        let order = crate::colamd::colamd_order_csc(a)?;
        let col_perm = clone_slice_fallible(order.perm())?;
        let col_inv_perm = clone_slice_fallible(order.inv_perm())?;
        Self::build_inner(a, col_perm, col_inv_perm)
    }

    /// Analyze the sparsity pattern of a square [`CscView`] using a caller-supplied column
    /// permutation `col_perm` (`(A Q)_{:, k} = A_{:, col_perm[k]}`).
    ///
    /// Validates that `col_perm` is a bijection on `0..a.ncols()` and preserves `col_perm`
    /// verbatim without postordering.
    ///
    /// # Errors
    ///
    /// Returns:
    /// - [`Error::DimensionMismatch`] if `a` is not square or `col_perm.len() != a.ncols()`,
    /// - [`Error::InvalidInput`] if `col_perm` contains an out-of-bounds (`>= n`) or duplicate index,
    /// - [`Error::AllocationFailed`] if symbolic buffer allocation fails, or
    /// - [`Error::NumericalInstability`] if `a.nrows()` or `a.nnz()` exceeds `u32::MAX - 1`.
    pub fn analyze_with_order(a: CscView<'_, f64>, col_perm: &[usize]) -> Result<Self> {
        let n = a.nrows();
        if a.ncols() != n {
            return Err(Error::DimensionMismatch {
                context: "SymbolicSparseLu matrix must be square".to_owned(),
                expected: n,
                actual: a.ncols(),
            });
        }
        if col_perm.len() != n {
            return Err(Error::DimensionMismatch {
                context: "SymbolicSparseLu column permutation length".to_owned(),
                expected: n,
                actual: col_perm.len(),
            });
        }
        Self::check_u32_bounds(n, a.nnz())?;
        if n == 0 {
            return Self::empty();
        }

        let mut col_inv_perm = filled_vec(n, usize::MAX)?;
        for (k, &orig) in col_perm.iter().enumerate() {
            if orig >= n {
                return Err(Error::InvalidInput {
                    detail: format!(
                        "SymbolicSparseLu col_perm[{k}] = {orig} out of bounds for dim={n}"
                    ),
                });
            }
            if col_inv_perm[orig] != usize::MAX {
                return Err(Error::InvalidInput {
                    detail: format!("SymbolicSparseLu duplicate column index {orig} in col_perm"),
                });
            }
            col_inv_perm[orig] = k;
        }

        let perm_owned = clone_slice_fallible(col_perm)?;
        Self::build_inner(a, perm_owned, col_inv_perm)
    }

    fn check_u32_bounds(n: usize, nnz: usize) -> Result<()> {
        if n >= u32::MAX as usize {
            return Err(Error::NumericalInstability {
                detail: format!("SymbolicSparseLu dimension {n} exceeds u32::MAX - 1"),
            });
        }
        if nnz >= u32::MAX as usize {
            return Err(Error::NumericalInstability {
                detail: format!("SymbolicSparseLu nonzero count {nnz} exceeds u32::MAX - 1"),
            });
        }
        Ok(())
    }

    fn empty() -> Result<Self> {
        Ok(Self {
            inner: Arc::new(SymbolicLuInner {
                n: 0,
                col_perm: Vec::new(),
                col_inv_perm: Vec::new(),
                col_parity: 1,
                a_col_ptr: filled_vec(1, 0_usize)?,
                a_row_idx: Vec::new(),
                etree_parent: Vec::new(),
                use_supernodal: false,
            }),
        })
    }

    fn build_inner(
        a: CscView<'_, f64>,
        col_perm: Vec<usize>,
        col_inv_perm: Vec<usize>,
    ) -> Result<Self> {
        let n = a.nrows();
        let mut visited = filled_vec(n, 0_u32)?;
        let col_parity = perm_cycle_parity_u32(&col_perm, &mut visited);

        let a_col_ptr = clone_slice_fallible(a.col_ptr())?;
        let mut a_row_idx = Vec::new();
        reserve_len(&mut a_row_idx, a.row_idx().len())?;
        a_row_idx.extend(a.row_idx().iter().map(|&r| r as u32));

        let (etree_parent, use_supernodal) =
            compute_col_etree_and_gate(n, &col_perm, &a_col_ptr, &a_row_idx, &mut visited)?;

        Ok(Self {
            inner: Arc::new(SymbolicLuInner {
                n,
                col_perm,
                col_inv_perm,
                col_parity,
                a_col_ptr,
                a_row_idx,
                etree_parent,
                use_supernodal,
            }),
        })
    }

    /// Validate that `a`'s CSC sparsity pattern (`col_ptr` and `row_idx`) matches `self`.
    pub(crate) fn matches_pattern(&self, a: CscView<'_, f64>) -> Result<()> {
        let sym = &*self.inner;
        let got_ptr = a.col_ptr();
        if got_ptr != sym.a_col_ptr.as_slice() {
            let mismatch_col = got_ptr
                .iter()
                .zip(&sym.a_col_ptr)
                .position(|(g, e)| g != e)
                .unwrap_or(sym.n);
            return Err(Error::InvalidInput {
                detail: format!(
                    "SparseLu CSC sparsity pattern col_ptr mismatch near column {mismatch_col}"
                ),
            });
        }
        let got_rows = a.row_idx();
        if got_rows.len() != sym.a_row_idx.len()
            || !got_rows
                .iter()
                .zip(&sym.a_row_idx)
                .all(|(&g, &e)| g == e as usize)
        {
            return Err(Error::InvalidInput {
                detail: "SparseLu CSC sparsity pattern row_idx mismatch".to_owned(),
            });
        }
        Ok(())
    }

    /// Matrix dimension `n` (`nrows == ncols`).
    #[inline]
    #[must_use]
    pub fn dim(&self) -> usize {
        self.inner.n
    }

    /// Column permutation of length `n` (`(A Q)_{:, k} = A_{:, col_perm[k]}`).
    #[inline]
    #[must_use]
    pub fn col_perm(&self) -> &[usize] {
        &self.inner.col_perm
    }

    /// Inverse column permutation of length `n` (`col_inv_perm[col_perm[k]] == k`).
    #[inline]
    #[must_use]
    pub fn col_inv_perm(&self) -> &[usize] {
        &self.inner.col_inv_perm
    }

    /// Number of explicitly stored entries in the analyzed CSC sparsity pattern of $A$.
    #[inline]
    #[must_use]
    pub fn nnz_a(&self) -> usize {
        self.inner.a_row_idx.len()
    }

    /// Exact 64-byte aligned [`Workspace`] byte capacity required for zero-allocation workspace
    /// checkouts inside [`super::SparseLu::factor_with_symbolic`] and
    /// [`super::SparseLu::refactor_into`].
    ///
    /// # Errors
    ///
    /// Returns [`Error::AllocationFailed`] if the aligned byte sum overflows `isize::MAX`.
    pub fn factor_workspace_bytes(&self) -> Result<usize> {
        let n = self.inner.n;
        if n == 0 {
            return Ok(0);
        }
        if !self.inner.use_supernodal {
            let b_x = Workspace::bytes_for::<f64>(n)?;
            let b_prune = Workspace::bytes_for::<usize>(n)?;
            let b_u32 = Workspace::bytes_for::<u32>(n)?;
            let b_i32 = Workspace::bytes_for::<i32>(n)?;

            let mut total = add_ws_bytes(b_x, b_prune)?;
            for _ in 0..7 {
                total = add_ws_bytes(total, b_u32)?;
            }
            total = add_ws_bytes(total, b_i32)?;
            return add_ws_bytes(total, b_i32);
        }

        let wn = n.checked_mul(PANEL_W).ok_or(Error::AllocationFailed {
            bytes: usize::MAX,
            align: 64,
        })?;
        let b_panel_f64 = Workspace::bytes_for::<f64>(wn)?;
        let b_useg_f64 = Workspace::bytes_for::<f64>(MAX_SUP_W * PANEL_W)?;
        let b_panel_u32 = Workspace::bytes_for::<u32>(wn)?;
        let b_usize_n = Workspace::bytes_for::<usize>(n)?;
        let b_u32_n = Workspace::bytes_for::<u32>(n)?;
        let b_i32_n = Workspace::bytes_for::<i32>(n)?;
        let b_u8_n = Workspace::bytes_for::<u8>(n)?;
        let b_gemm = gemm_workspace_bytes(n, PANEL_W, MAX_SUP_W, Par::Seq)?;

        let mut total = 0_usize;
        for _ in 0..3 {
            total = add_ws_bytes(total, b_panel_f64)?;
        }
        total = add_ws_bytes(total, b_useg_f64)?;
        total = add_ws_bytes(total, b_panel_u32)?;
        total = add_ws_bytes(total, b_usize_n)?;
        for _ in 0..13 {
            total = add_ws_bytes(total, b_u32_n)?;
        }
        for _ in 0..2 {
            total = add_ws_bytes(total, b_i32_n)?;
        }
        total = add_ws_bytes(total, b_u8_n)?;
        add_ws_bytes(total, b_gemm)
    }

    /// Exact 64-byte aligned [`Workspace`] byte capacity required for zero-allocation
    /// [`super::SparseLu::solve_into`] and [`super::SparseLu::solve_transpose_into`].
    ///
    /// # Errors
    ///
    /// Returns [`Error::AllocationFailed`] if the aligned byte sum overflows `isize::MAX`.
    pub fn solve_workspace_bytes(&self) -> Result<usize> {
        let n = self.inner.n;
        if n == 0 {
            return Ok(0);
        }
        let b_w = Workspace::bytes_for::<f64>(n)?;
        let b_exp = Workspace::bytes_for::<i64>(n)?;
        add_ws_bytes(b_w, b_exp)
    }

    /// Exact 64-byte aligned [`Workspace`] byte capacity required for zero-allocation
    /// [`super::SparseLu::solve_mat_into`] with `ncols` right-hand-side columns.
    ///
    /// # Errors
    ///
    /// Returns [`Error::AllocationFailed`] if `self.dim() * ncols` or the aligned byte sum
    /// overflows `isize::MAX`.
    pub fn solve_mat_workspace_bytes(&self, ncols: usize) -> Result<usize> {
        let n = self.inner.n;
        if n == 0 || ncols == 0 {
            return Ok(0);
        }
        let total = n.checked_mul(ncols).ok_or(Error::AllocationFailed {
            bytes: usize::MAX,
            align: 64,
        })?;
        let b_all = Workspace::bytes_for::<f64>(total)?;
        let b_mant = Workspace::bytes_for::<f64>(n)?;
        let b_exp = Workspace::bytes_for::<i64>(n)?;
        let sum = add_ws_bytes(b_all, b_mant)?;
        add_ws_bytes(sum, b_exp)
    }
}
