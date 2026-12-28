//! General sparse Takahashi–Fagan–Chin (1973) / Erisman–Tinney (1975) selected inversion
//! (`SelInv`) and exact sparse inverse trace $\operatorname{tr}(A^{-1} B)$ for [`SparseCholesky`].
//!
//! # Mathematical Formulation
//!
//! Given $P D A D P^\top = L L^\top$, let $Z = (L L^\top)^{-1}$. Writing $L = \tilde{L} \operatorname{diag}(L)$
//! with unit lower-triangular $\tilde{L}$, the Takahashi identity
//!
//! $$Z \tilde{L} = \tilde{L}^{-\top} \operatorname{diag}(L)^{-2}$$
//!
//! implies that in reverse elimination order $j = n - 1, \dots, 0$, every strict-lower entry
//! $Z_{i, j}$ ($i \in \mathcal{N}_j$) and diagonal entry $Z_{j, j}$ depends exclusively on entries
//! of $Z$ within the clique $\mathcal{N}_j \times \mathcal{N}_j \subseteq \operatorname{pattern}(L + L^\top)$:
//!
//! $$Z_{\mathcal{N}_j, j} = -\frac{1}{L_{j, j}} Z_{\mathcal{N}_j, \mathcal{N}_j} L_{\mathcal{N}_j, j}, \qquad
//!   Z_{j, j} = \frac{1}{L_{j, j}} \left(\frac{1}{L_{j, j}} - L_{\mathcal{N}_j, j}^\top Z_{\mathcal{N}_j, j}\right).$$
//!
//! Consecutive columns in an exact supernode panel $B = [j, \dots, j + W - 1]$ ($W \le 4$) share
//! the same off-diagonal clique $R = \mathcal{N}_{j + W - 1}$, so $Y = Z_{R, R} L_{R, B}$ is
//! evaluated in a single register-blocked symmetric pass before solving the $W \times W$ panel
//! block $Z_{R, B} L_{B, B} = -Y$ and $Z_{B, B}$. Original coordinates are restored via
//! $(A^{-1})_{u, v} = 2^{e_u + e_v} Z_{\text{inv\_perm}[u],\, \text{inv\_perm}[v]}$ with exact
//! bitwise symmetry $(A^{-1})_{u, v} == (A^{-1})_{v, u}$.

use std::sync::Arc;

use crate::csc::{CscMat, CscView};
use crate::equilibration::checked_solution;
use crate::{filled_vec, neumaier_add};
use linearspan_blas::blas1::with_fma;
use linearspan_core::norm::{pow2_exponent, scale_by_pow2_exp};
use linearspan_core::{Error, Result, Workspace, WorkspaceFrame};

use super::{SparseCholesky, SymbolicSparseCholesky};

#[inline]
fn scale_offdiag(value: f64, shift: i32) -> Result<f64> {
    let out = scale_by_pow2_exp(value, shift);
    if !out.is_finite() {
        return Err(Error::NumericalInstability {
            detail: "sparse selected inverse off-diagonal entry overflowed".to_owned(),
        });
    }
    Ok(if out == 0.0 { 0.0 } else { out })
}

#[inline]
fn trace_term(z: f64, b: f64, shift: i32, is_diag: bool) -> Result<f64> {
    if z == 0.0 || b == 0.0 {
        return Ok(0.0);
    }
    let product = z * b;
    let (val, exp) = if product.is_normal() {
        (product, shift)
    } else {
        let ez = pow2_exponent(z);
        let eb = pow2_exponent(b);
        (
            scale_by_pow2_exp(z, -ez) * scale_by_pow2_exp(b, -eb),
            shift + ez + eb,
        )
    };
    if is_diag {
        checked_solution(val, exp)
    } else {
        scale_offdiag(val, exp)
    }
}

/// Reusable symmetric sparse selected inverse $A^{-1}$ restricted to the filled Cholesky
/// sparsity pattern $\operatorname{pattern}(P^\top (L + L^\top) P)$ in original coordinates.
///
/// Stores both upper and lower triangles in canonical CSC layout (`col_ptr`, strictly increasing
/// `row_idx`, and `values` of length `2 * nnz(L) - n`) with exact bitwise symmetry
/// `self.get(i, j) == self.get(j, i)`. Preallocate from symbolic analysis via
/// [`Self::from_symbolic`] (or from an existing factor via [`SparseCholesky::selected_inverse`]);
/// repeated updates via [`SparseCholesky::selected_inverse_into`] overwrite `values` in place with
/// **zero heap allocations**.
#[derive(Debug, Clone)]
pub struct SparseSelInv {
    symbolic: SymbolicSparseCholesky,
    col_ptr: Vec<usize>,
    row_idx: Vec<usize>,
    values: Vec<f64>,
    // For each entry `idx in 0..nnz(L)` of permuted lower-triangular `Z`, stores the exact pair
    // of destination offsets `(pos_uv, pos_vu)` in `self.values` (`pos_uv == pos_vu` on diagonal).
    scatter_map: Vec<(usize, usize)>,
}

impl PartialEq for SparseSelInv {
    fn eq(&self, other: &Self) -> bool {
        self.symbolic.inner.n == other.symbolic.inner.n
            && self.col_ptr == other.col_ptr
            && self.row_idx == other.row_idx
            && self.values == other.values
    }
}

impl SparseSelInv {
    /// Preallocate a reusable [`SparseSelInv`] buffer matching the filled Cholesky sparsity
    /// pattern $\operatorname{pattern}(P^\top (L + L^\top) P)$ of `symbolic`, without requiring
    /// a numeric [`SparseCholesky`] factor beforehand.
    ///
    /// All stored values are initialized to `+0.0` in canonical sorted CSC layout with exact
    /// bitwise symmetry (`n == 0` yields `col_ptr = [0]` and empty `row_idx`/`values`), so
    /// [`Self::as_view`], [`Self::into_csc`], and [`Self::get`] are valid immediately. Pairing
    /// `SparseSelInv::from_symbolic(&sym)` with [`SparseCholesky::factor_with_symbolic`] and a
    /// pre-sized [`Workspace`] enables strictly zero-allocation
    /// [`SparseCholesky::selected_inverse_into`] starting at iteration 0.
    ///
    /// # Errors
    ///
    /// Returns:
    /// - [`Error::AllocationFailed`] if CSC or scatter-map buffer allocation fails, or
    /// - [`Error::NumericalInstability`] if the symmetric nonzero count `2 * nnz(L) - n`
    ///   overflows `usize`.
    pub fn from_symbolic(symbolic: &SymbolicSparseCholesky) -> Result<Self> {
        let sym = &*symbolic.inner;
        let n = sym.n;
        let nnz_l = sym.l_col_ptr[n];
        if n == 0 {
            return Ok(Self {
                symbolic: symbolic.clone(),
                col_ptr: filled_vec(1, 0)?,
                row_idx: Vec::new(),
                values: Vec::new(),
                scatter_map: Vec::new(),
            });
        }
        let sym_nnz = nnz_l
            .checked_mul(2)
            .and_then(|two| two.checked_sub(n))
            .ok_or_else(|| Error::NumericalInstability {
                detail: "selected inverse symmetric nnz overflowed usize".to_owned(),
            })?;

        // Two-pass bucket transpose by original row `u = 0..n` constructs canonical sorted CSC
        // columns in strictly O(n + nnz(L)) time while recording direct `scatter_map` positions.
        let mut row_counts = filled_vec(n, 0_usize)?;
        for lo in 0..n {
            let u_lo = sym.perm[lo];
            row_counts[u_lo] += 1; // diagonal (u_lo, u_lo)
            let r_start = sym.row_starts[lo];
            let len = sym.l_col_ptr[lo + 1] - sym.l_col_ptr[lo];
            for &hi in &sym.l_row_idx[r_start + 1..r_start + len] {
                let u_hi = sym.perm[hi as usize];
                row_counts[u_lo] += 1;
                row_counts[u_hi] += 1;
            }
        }

        let mut col_ptr = filled_vec(n + 1, 0_usize)?;
        for u in 0..n {
            col_ptr[u + 1] = col_ptr[u] + row_counts[u];
        }

        // Bucket items: `(target_col, z_idx, is_second_slot)`.
        let mut bucket_col = filled_vec(sym_nnz, 0_usize)?;
        let mut bucket_z = filled_vec(sym_nnz, 0_usize)?;
        let mut bucket_slot = filled_vec(sym_nnz, 0_u8)?;
        let mut cursor = row_counts;
        cursor.copy_from_slice(&col_ptr[..n]);

        for lo in 0..n {
            let u_lo = sym.perm[lo];
            let base = sym.l_col_ptr[lo];
            let r_start = sym.row_starts[lo];
            let len = sym.l_col_ptr[lo + 1] - base;

            // Diagonal
            let p_diag = cursor[u_lo];
            bucket_col[p_diag] = u_lo;
            bucket_z[p_diag] = base;
            bucket_slot[p_diag] = 2; // both slots equal
            cursor[u_lo] = p_diag + 1;

            for (off, &hi) in sym.l_row_idx[r_start + 1..r_start + len].iter().enumerate() {
                let u_hi = sym.perm[hi as usize];
                let z_idx = base + 1 + off;

                // Entry at row = u_hi, col = u_lo
                let p1 = cursor[u_hi];
                bucket_col[p1] = u_lo;
                bucket_z[p1] = z_idx;
                bucket_slot[p1] = 0;
                cursor[u_hi] = p1 + 1;

                // Mirror entry at row = u_lo, col = u_hi
                let p2 = cursor[u_lo];
                bucket_col[p2] = u_hi;
                bucket_z[p2] = z_idx;
                bucket_slot[p2] = 1;
                cursor[u_lo] = p2 + 1;
            }
        }

        let mut row_idx = filled_vec(sym_nnz, 0_usize)?;
        let values = filled_vec(sym_nnz, 0.0_f64)?;
        let mut scatter_map = filled_vec(nnz_l, (0_usize, 0_usize))?;
        cursor.copy_from_slice(&col_ptr[..n]);

        for u in 0..n {
            for bpos in col_ptr[u]..col_ptr[u + 1] {
                let v = bucket_col[bpos];
                let z_idx = bucket_z[bpos];
                let slot = bucket_slot[bpos];
                let dst = cursor[v];
                row_idx[dst] = u;
                match slot {
                    0 => scatter_map[z_idx].0 = dst,
                    1 => scatter_map[z_idx].1 = dst,
                    _ => scatter_map[z_idx] = (dst, dst),
                }
                cursor[v] = dst + 1;
            }
        }

        Ok(Self {
            symbolic: symbolic.clone(),
            col_ptr,
            row_idx,
            values,
            scatter_map,
        })
    }

    /// Number of rows (`n`).
    #[inline]
    #[must_use]
    pub fn nrows(&self) -> usize {
        self.symbolic.inner.n
    }

    /// Number of columns (`n`).
    #[inline]
    #[must_use]
    pub fn ncols(&self) -> usize {
        self.symbolic.inner.n
    }

    /// Matrix dimension (`n`).
    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        self.symbolic.inner.n
    }

    /// Returns `true` if `n == 0`.
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.symbolic.inner.n == 0
    }

    /// Total number of stored symmetric entries (`2 * nnz(L) - n`, or `0` when `n == 0`).
    #[inline]
    #[must_use]
    pub fn nnz(&self) -> usize {
        self.values.len()
    }

    /// Canonical CSC column pointers (length `n + 1`).
    #[inline]
    #[must_use]
    pub fn col_ptr(&self) -> &[usize] {
        &self.col_ptr
    }

    /// Canonical strictly-increasing CSC row indices (length `nnz()`).
    #[inline]
    #[must_use]
    pub fn row_idx(&self) -> &[usize] {
        &self.row_idx
    }

    /// Stored inverse values $(A^{-1})_{i, j}$ on $\operatorname{pattern}(P^\top (L + L^\top) P)$.
    #[inline]
    #[must_use]
    pub fn values(&self) -> &[f64] {
        &self.values
    }

    /// Borrow `(row_indices, values)` for column `col`, or `None` if `col >= ncols()`.
    #[inline]
    #[must_use]
    pub fn col_entries(&self, col: usize) -> Option<(&[usize], &[f64])> {
        if col >= self.nrows() {
            return None;
        }
        let start = self.col_ptr[col];
        let end = self.col_ptr[col + 1];
        Some((&self.row_idx[start..end], &self.values[start..end]))
    }

    /// Look up $(A^{-1})_{\text{row}, \text{col}}$ if `(row, col)` lies in the filled Cholesky
    /// sparsity pattern $\operatorname{pattern}(P^\top (L + L^\top) P)$, returning `None` outside
    /// that pattern or out of bounds.
    ///
    /// Note that `None` outside the filled pattern does **not** imply $(A^{-1})_{\text{row}, \text{col}} = 0$.
    #[inline]
    #[must_use]
    pub fn get(&self, row: usize, col: usize) -> Option<f64> {
        let (rows, vals) = self.col_entries(col)?;
        let pos = rows.binary_search(&row).ok()?;
        vals.get(pos).copied()
    }

    /// Borrow this selected inverse as a validated zero-copy [`CscView`].
    ///
    /// # Errors
    ///
    /// Propagates any [`CscView::new`] validation error.
    #[inline]
    pub fn as_view(&self) -> Result<CscView<'_, f64>> {
        let n = self.nrows();
        CscView::new(n, n, &self.col_ptr, &self.row_idx, &self.values)
    }

    /// Convert this selected inverse into an owned symmetric [`CscMat`] without copying buffers.
    ///
    /// # Errors
    ///
    /// Propagates any [`CscMat::new`] validation error.
    #[inline]
    pub fn into_csc(self) -> Result<CscMat> {
        let n = self.nrows();
        CscMat::new(n, n, self.col_ptr, self.row_idx, self.values)
    }
}

impl SparseCholesky {
    /// Exact [`Workspace`] byte capacity required for zero-allocation
    /// [`Self::selected_inverse_into`], [`Self::inverse_diag_into`], and
    /// [`sparse_spd_trace_ainv_b_with_workspace`].
    ///
    /// # Errors
    ///
    /// Returns [`Error::AllocationFailed`] if the aligned workspace byte budget overflows `isize::MAX`.
    pub fn selinv_workspace_bytes(&self) -> Result<usize> {
        let n = self.len();
        let nnz_l = self.nnz_l();
        let b_z = Workspace::bytes_for::<f64>(nnz_l)?;
        let b_y =
            Workspace::bytes_for::<f64>(n.checked_mul(4).ok_or(Error::AllocationFailed {
                bytes: usize::MAX,
                align: 64,
            })?)?;
        let b_restored = Workspace::bytes_for::<f64>(nnz_l)?;
        let tail = b_y.max(b_restored);
        b_z.checked_add(tail).ok_or(Error::AllocationFailed {
            bytes: usize::MAX,
            align: 64,
        })
    }

    /// Compute exact entries of $A^{-1}$ on the symmetric filled Cholesky pattern
    /// $\operatorname{pattern}(P^\top (L + L^\top) P)$ via reverse-order sparse Takahashi
    /// selected inversion in $O(\mathrm{flops}(L))$ time.
    ///
    /// Every entry satisfies exact bitwise symmetry `selinv.get(i, j) == selinv.get(j, i)`.
    ///
    /// # Errors
    ///
    /// Propagates validation, allocation, or numerical overflow/underflow errors from
    /// [`Self::selected_inverse_into`].
    pub fn selected_inverse(&self) -> Result<SparseSelInv> {
        self.ensure_valid()?;
        let mut out = SparseSelInv::from_symbolic(&self.symbolic)?;
        let mut ws = Workspace::new();
        self.selected_inverse_into(&mut out, &mut ws)?;
        Ok(out)
    }

    /// Recompute exact entries of $A^{-1}$ on $\operatorname{pattern}(P^\top (L + L^\top) P)$ into
    /// a preallocated [`SparseSelInv`] (constructed via [`SparseSelInv::from_symbolic`] or
    /// [`Self::selected_inverse`]) using `ws`, performing **strictly zero heap allocations** once
    /// `ws` holds at least [`Self::selinv_workspace_bytes`] bytes.
    ///
    /// Off-diagonal fill entries whose magnitude decays below the subnormal `f64` threshold flush
    /// cleanly to `+0.0`. `out` is left completely unmodified if pattern validation fails, any
    /// diagonal entry underflows or becomes non-positive, or any entry overflows.
    ///
    /// # Errors
    ///
    /// Returns:
    /// - [`Error::InvalidInput`] if `self` was invalidated or `out` has an incompatible symbolic
    ///   factor or sparsity pattern,
    /// - [`Error::DimensionMismatch`] if `out.len() != self.len()`,
    /// - [`Error::AllocationFailed`] if `ws` must grow and allocation fails, or
    /// - [`Error::NumericalInstability`] if a Takahashi recursion or unscaled entry overflows, or
    ///   any diagonal entry underflows or becomes non-positive.
    pub fn selected_inverse_into(&self, out: &mut SparseSelInv, ws: &mut Workspace) -> Result<()> {
        self.ensure_valid()?;
        let sym = &*self.symbolic.inner;
        let n = sym.n;
        if out.nrows() != n {
            return Err(Error::DimensionMismatch {
                context: "SparseCholesky::selected_inverse_into output dimension".to_owned(),
                expected: n,
                actual: out.nrows(),
            });
        }
        let same_symbolic =
            Arc::ptr_eq(&self.symbolic.inner, &out.symbolic.inner) || *sym == *out.symbolic.inner;
        if !same_symbolic {
            return Err(Error::InvalidInput {
                detail:
                    "SparseCholesky::selected_inverse_into output SparseSelInv has an incompatible symbolic factor or sparsity pattern"
                        .to_owned(),
            });
        }
        if n == 0 {
            return Ok(());
        }

        let nnz_l = self.nnz_l();
        let req = self.selinv_workspace_bytes()?;
        let frame = ws.try_scope(req)?;
        let (z_values, mut rest) = frame.try_alloc::<f64>(nnz_l)?;

        self.compute_z_into(z_values, rest.reborrow())?;

        // `compute_z_into` already certified every diagonal (`z_kk.is_finite() && z_kk > 0.0`)
        // and off-diagonal (`is_finite()`) entry, so the unscaled scatter is infallible and can
        // write `out.values` directly without staging or a nested per-column loop.
        if !self.scaled {
            for (&(p1, p2), &z) in out.scatter_map.iter().zip(z_values.iter()) {
                let val = z + 0.0;
                out.values[p1] = val;
                out.values[p2] = val;
            }
            return Ok(());
        }

        // Validate and stage all unscaled entries before mutating `out.values`.
        let (restored, _) = rest.try_alloc::<f64>(nnz_l)?;
        for lo in 0..n {
            let u_lo = sym.perm[lo];
            let e_lo = self.exp_at(u_lo);
            let base = sym.l_col_ptr[lo];
            let d_val = checked_solution(z_values[base], 2 * e_lo)?;
            if !d_val.is_finite() || d_val <= 0.0 {
                return Err(Error::NumericalInstability {
                    detail: format!(
                        "sparse selected inverse diagonal entry ({u_lo}, {u_lo}) is non-positive or non-finite"
                    ),
                });
            }
            restored[base] = d_val;

            let r_start = sym.row_starts[lo];
            let len = sym.l_col_ptr[lo + 1] - base;
            for (off, &hi) in sym.l_row_idx[r_start + 1..r_start + len].iter().enumerate() {
                let u_hi = sym.perm[hi as usize];
                let idx = base + 1 + off;
                restored[idx] = scale_offdiag(z_values[idx], e_lo + self.exp_at(u_hi))?;
            }
        }

        for (&(p1, p2), &val) in out.scatter_map.iter().zip(restored.iter()) {
            out.values[p1] = val;
            out.values[p2] = val;
        }
        Ok(())
    }

    /// Compute the exact diagonal $\operatorname{diag}(A^{-1})$ in original coordinates via
    /// sparse Takahashi selected inversion without forming dense $A^{-1}$.
    ///
    /// # Errors
    ///
    /// Propagates validation, allocation, or numerical errors from [`Self::inverse_diag_into`].
    pub fn inverse_diag(&self) -> Result<Vec<f64>> {
        self.ensure_valid()?;
        let mut diag = filled_vec(self.len(), 0.0)?;
        let mut ws = Workspace::new();
        self.inverse_diag_into(&mut diag, &mut ws)?;
        Ok(diag)
    }

    /// Compute the exact diagonal $\operatorname{diag}(A^{-1})$ in original coordinates into
    /// `diag_out` using `ws`, performing **strictly zero heap allocations** once `ws` holds at
    /// least [`Self::selinv_workspace_bytes`] bytes.
    ///
    /// `diag_out` is left completely unmodified on any dimension or overflow/underflow error.
    ///
    /// # Errors
    ///
    /// Returns:
    /// - [`Error::InvalidInput`] if `self` was invalidated by a failed [`Self::refactor_into`],
    /// - [`Error::DimensionMismatch`] if `diag_out.len() != self.len()`,
    /// - [`Error::AllocationFailed`] if `ws` must grow and allocation fails, or
    /// - [`Error::NumericalInstability`] if a Takahashi recursion or diagonal entry overflows/underflows.
    pub fn inverse_diag_into(&self, diag_out: &mut [f64], ws: &mut Workspace) -> Result<()> {
        self.ensure_valid()?;
        let sym = &*self.symbolic.inner;
        let n = sym.n;
        if diag_out.len() != n {
            return Err(Error::DimensionMismatch {
                context: "SparseCholesky::inverse_diag_into output slice length".to_owned(),
                expected: n,
                actual: diag_out.len(),
            });
        }
        if n == 0 {
            return Ok(());
        }

        let nnz_l = self.nnz_l();
        let b_z = Workspace::bytes_for::<f64>(nnz_l)?;
        let b_y =
            Workspace::bytes_for::<f64>(n.checked_mul(4).ok_or(Error::AllocationFailed {
                bytes: usize::MAX,
                align: 64,
            })?)?;
        let req = b_z.checked_add(b_y).ok_or(Error::AllocationFailed {
            bytes: usize::MAX,
            align: 64,
        })?;
        let frame = ws.try_scope(req)?;
        let (z_values, mut rest) = frame.try_alloc::<f64>(nnz_l)?;

        self.compute_z_into(z_values, rest.reborrow())?;

        if !self.scaled {
            for (k, &orig) in sym.perm.iter().enumerate() {
                diag_out[orig] = z_values[sym.l_col_ptr[k]];
            }
            return Ok(());
        }

        let (staged, _) = rest.try_alloc::<f64>(n)?;
        for (k, slot) in staged.iter_mut().enumerate() {
            let z_kk = z_values[sym.l_col_ptr[k]];
            let orig = sym.perm[k];
            let d_val = checked_solution(z_kk, 2 * self.exp_at(orig))?;
            if !d_val.is_finite() || d_val <= 0.0 {
                return Err(Error::NumericalInstability {
                    detail: format!(
                        "sparse inverse diagonal entry ({orig}, {orig}) is non-positive or non-finite"
                    ),
                });
            }
            *slot = d_val;
        }
        for (k, &orig) in sym.perm.iter().enumerate() {
            diag_out[orig] = staged[k];
        }
        Ok(())
    }

    pub(crate) fn compute_z_into(
        &self,
        z_values: &mut [f64],
        frame: WorkspaceFrame<'_>,
    ) -> Result<()> {
        let sym = &*self.symbolic.inner;
        let n = sym.n;
        if n == 0 {
            return Ok(());
        }
        let (y_flat, _) = frame.try_alloc::<f64>(4 * n)?;
        with_fma(
            #[inline(always)]
            || {
                if self.fused {
                    for j in (0..n).rev() {
                        self.selinv_panel::<1>(j, z_values, y_flat)?;
                    }
                } else {
                    for bounds in sym.panels.windows(2).rev() {
                        let j = bounds[0];
                        match bounds[1] - j {
                            4 => self.selinv_panel::<4>(j, z_values, y_flat),
                            3 => self.selinv_panel::<3>(j, z_values, y_flat),
                            2 => self.selinv_panel::<2>(j, z_values, y_flat),
                            _ => self.selinv_panel::<1>(j, z_values, y_flat),
                        }?;
                    }
                }
                Ok(())
            },
        )
    }

    #[inline(always)]
    fn selinv_panel<const W: usize>(
        &self,
        j: usize,
        z_values: &mut [f64],
        y_flat: &mut [f64],
    ) -> Result<()> {
        let sym = &*self.symbolic.inner;
        let panel_end_ptr = sym.l_col_ptr[j + W];
        let (z_panel_area, z_after) = z_values.split_at_mut(panel_end_ptr);

        let rows = &self.col_rows(j)[W..];
        let d = rows.len();

        let mut l_cols = [&[][..]; W];
        let mut l_tails = [&[][..]; W];
        for k in 0..W {
            let start = sym.l_col_ptr[j + k];
            let col = &self.l_values[start..start + (W - k) + d];
            l_cols[k] = col;
            l_tails[k] = &col[W - k..];
        }

        let y_buf = &mut y_flat.as_chunks_mut::<W>().0[..d];
        y_buf.fill([0.0_f64; W]);

        // Step 1: Accumulate Y = Z_{R, R} * L_{R, B} exploiting symmetry of Z_{R, R} and
        // chordal supernode contiguity (`len_c == d - b`).
        for b in 0..d {
            let c = rows[b] as usize;
            let m = d - b;
            let z_c_start = sym.l_col_ptr[c] - panel_end_ptr;
            let z_c_end = sym.l_col_ptr[c + 1] - panel_end_ptr;
            let z_c = &z_after[z_c_start..z_c_end];
            let len_c = z_c.len();

            let l_b: [f64; W] = std::array::from_fn(|k| l_tails[k][b]);
            let z_bb = z_c[0];
            let mut acc_b = y_buf[b];
            for k in 0..W {
                acc_b[k] = z_bb.mul_add(l_b[k], acc_b[k]);
            }
            if m == 1 {
                y_buf[b] = acc_b;
                continue;
            }

            if len_c == m {
                // Exact clique contiguity: zero row-index reads.
                for (offset, &z_ab) in z_c[1..m].iter().enumerate() {
                    let a = b + 1 + offset;
                    let ya = &mut y_buf[a];
                    for k in 0..W {
                        acc_b[k] = z_ab.mul_add(l_tails[k][a], acc_b[k]);
                        ya[k] = z_ab.mul_add(l_b[k], ya[k]);
                    }
                }
            } else {
                let rows_c = &self.col_rows(c)[1..];
                let z_c_off = &z_c[1..];
                if len_c <= 2 * m + 8 {
                    let mut pos = 0_usize;
                    for a in (b + 1)..d {
                        let target = rows[a];
                        while pos < rows_c.len() && rows_c[pos] < target {
                            pos += 1;
                        }
                        if rows_c.get(pos) != Some(&target) {
                            return Err(Error::NumericalInstability {
                                detail: format!(
                                    "missing chordal clique entry ({target}, {c}) in SelInv"
                                ),
                            });
                        }
                        let z_ab = z_c_off[pos];
                        pos += 1;
                        let ya = &mut y_buf[a];
                        for k in 0..W {
                            acc_b[k] = z_ab.mul_add(l_tails[k][a], acc_b[k]);
                            ya[k] = z_ab.mul_add(l_b[k], ya[k]);
                        }
                    }
                } else {
                    let mut rem_rows = rows_c;
                    let mut rem_vals = z_c_off;
                    for a in (b + 1)..d {
                        let target = rows[a];
                        let step = rem_rows.partition_point(|&r| r < target);
                        if rem_rows.get(step) != Some(&target) {
                            return Err(Error::NumericalInstability {
                                detail: format!(
                                    "missing chordal clique entry ({target}, {c}) in SelInv"
                                ),
                            });
                        }
                        let z_ab = rem_vals[step];
                        rem_rows = &rem_rows[step + 1..];
                        rem_vals = &rem_vals[step + 1..];
                        let ya = &mut y_buf[a];
                        for k in 0..W {
                            acc_b[k] = z_ab.mul_add(l_tails[k][a], acc_b[k]);
                            ya[k] = z_ab.mul_add(l_b[k], ya[k]);
                        }
                    }
                }
            }
            y_buf[b] = acc_b;
        }

        // Step 2 & Step 3: Solve Z_{R, B} L_{B, B} = -Y and Z_{B, B} from right to left (k = W-1..=0).
        let panel_base = sym.l_col_ptr[j];
        let z_panel = &mut z_panel_area[panel_base..panel_end_ptr];

        let mut rel_starts = [0_usize; W];
        for k in 0..W {
            rel_starts[k] = sym.l_col_ptr[j + k] - panel_base;
        }

        for k in (0..W).rev() {
            let inv_diag = 1.0 / l_cols[k][0];
            if !(inv_diag.is_finite() && inv_diag > 0.0) {
                return Err(Error::NumericalInstability {
                    detail: format!(
                        "sparse Takahashi reciprocal pivot out of range at column {}",
                        j + k
                    ),
                });
            }
            let tail_k_start = rel_starts[k] + (W - k);

            // Off-diagonal tail Z_{R, j+k}:
            for a in 0..d {
                let mut acc = y_buf[a][k];
                for m in (k + 1)..W {
                    let l_mk = l_cols[k][m - k];
                    let z_rm = z_panel[rel_starts[m] + (W - m) + a];
                    acc = l_mk.mul_add(z_rm, acc);
                }
                let z_rk = -acc * inv_diag;
                if !z_rk.is_finite() {
                    return Err(Error::NumericalInstability {
                        detail: format!(
                            "sparse Takahashi recursion produced out-of-range entry Z[{}, {}]",
                            rows[a],
                            j + k
                        ),
                    });
                }
                z_panel[tail_k_start + a] = z_rk;
            }

            // Intra-panel strict-lower entries Z_{j+p, j+k} for k < p < W:
            for p in (k + 1)..W {
                let tail_p_start = rel_starts[p] + (W - p);
                let mut acc = 0.0_f64;
                for a in 0..d {
                    acc = z_panel[tail_p_start + a].mul_add(l_tails[k][a], acc);
                }
                for m in (k + 1)..W {
                    let l_mk = l_cols[k][m - k];
                    let z_pm = if p >= m {
                        z_panel[rel_starts[m] + (p - m)]
                    } else {
                        z_panel[rel_starts[p] + (m - p)]
                    };
                    acc = l_mk.mul_add(z_pm, acc);
                }
                let z_pk = -acc * inv_diag;
                if !z_pk.is_finite() {
                    return Err(Error::NumericalInstability {
                        detail: format!(
                            "sparse Takahashi recursion produced out-of-range entry Z[{}, {}]",
                            j + p,
                            j + k
                        ),
                    });
                }
                z_panel[rel_starts[k] + (p - k)] = z_pk;
            }

            // Diagonal entry Z_{j+k, j+k}:
            let mut diag_acc = 0.0_f64;
            for m in (k + 1)..W {
                let l_mk = l_cols[k][m - k];
                let z_mk = z_panel[rel_starts[k] + (m - k)];
                diag_acc = l_mk.mul_add(z_mk, diag_acc);
            }
            for a in 0..d {
                diag_acc = z_panel[tail_k_start + a].mul_add(l_tails[k][a], diag_acc);
            }
            let z_kk = (inv_diag - diag_acc) * inv_diag;
            if !z_kk.is_finite() || z_kk <= 0.0 {
                return Err(Error::NumericalInstability {
                    detail: format!(
                        "sparse Takahashi recursion produced invalid diagonal Z[{0}, {0}]",
                        j + k
                    ),
                });
            }
            z_panel[rel_starts[k]] = z_kk;
        }

        Ok(())
    }
}

/// Compute the exact trace $\operatorname{tr}(A^{-1} B)$ for a factored sparse SPD matrix
/// $A$ and a symmetric matrix $B$ whose lower-triangle (`row >= col`) sparsity pattern lies
/// within the filled Cholesky pattern $\operatorname{pattern}(P^\top (L + L^\top) P)$.
///
/// Follows the same lower-triangle convention as [`SparseCholesky::factor_view`]: strict upper
/// entries (`row < col`) of `b` are ignored, so full symmetric and lower-triangular CSC matrices
/// produce bitwise identical traces without materializing dense $A^{-1}$.
///
/// # Errors
///
/// Propagates all errors from [`sparse_spd_trace_ainv_b_with_workspace`].
pub fn sparse_spd_trace_ainv_b(factor: &SparseCholesky, b: CscView<'_, f64>) -> Result<f64> {
    sparse_spd_trace_ainv_b_with_workspace(factor, b, &mut Workspace::new())
}

/// Compute [`sparse_spd_trace_ainv_b`] using reusable scratch [`Workspace`] `ws`, performing
/// **strictly zero heap allocations** once `ws` holds at least
/// [`SparseCholesky::selinv_workspace_bytes`] bytes.
///
/// Validation of `b`'s dimensions and lower-triangle sparsity-pattern containment precedes
/// workspace growth. Binary equilibration shifts of $A^{-1}$ and $B$ are combined per term
/// without materializing unscaled $A^{-1}$, so extreme-scale products such as
/// $\operatorname{tr}(A^{-1} A) = n$ remain finite even when $A^{-1}$ alone would overflow `f64`.
/// Off-diagonal products whose magnitude decays below the subnormal `f64` threshold flush cleanly
/// to `0.0`, while diagonal trace underflow or any overflow fails closed.
///
/// # Errors
///
/// Returns:
/// - [`Error::InvalidInput`] if `factor` was invalidated or `b` contains a lower-triangle entry
///   (`row >= col`) outside $\operatorname{pattern}(P^\top (L + L^\top) P)$,
/// - [`Error::DimensionMismatch`] if `b` is not `n × n` matching `factor.len()`,
/// - [`Error::AllocationFailed`] if `ws` must grow and allocation fails, or
/// - [`Error::NumericalInstability`] if a Takahashi recursion or trace term overflows, or a
///   diagonal trace term underflows.
pub fn sparse_spd_trace_ainv_b_with_workspace(
    factor: &SparseCholesky,
    b: CscView<'_, f64>,
    ws: &mut Workspace,
) -> Result<f64> {
    factor.ensure_valid()?;
    let sym = &*factor.symbolic.inner;
    let n = sym.n;
    if b.nrows() != n {
        return Err(Error::DimensionMismatch {
            context: "sparse_spd_trace_ainv_b matrix B row count".to_owned(),
            expected: n,
            actual: b.nrows(),
        });
    }
    if b.ncols() != n {
        return Err(Error::DimensionMismatch {
            context: "sparse_spd_trace_ainv_b matrix B column count".to_owned(),
            expected: n,
            actual: b.ncols(),
        });
    }
    if n == 0 {
        return Ok(0.0);
    }

    let b_col_ptr = b.col_ptr();
    let b_row_idx = b.row_idx();
    let b_values = b.values();

    // Validate containment in pattern(P^T (L + L^T) P) before growing workspace.
    for v in 0..n {
        let col_rows = &b_row_idx[b_col_ptr[v]..b_col_ptr[v + 1]];
        let off = if col_rows.first() == Some(&v) {
            0
        } else {
            col_rows.partition_point(|&u| u < v)
        };
        let q = sym.inv_perm[v];
        for &u in &col_rows[off..] {
            let p = sym.inv_perm[u];
            let lo = p.min(q);
            let hi = p.max(q);
            if lo != hi
                && factor.col_rows(lo)[1..]
                    .binary_search(&(hi as u32))
                    .is_err()
            {
                return Err(Error::InvalidInput {
                    detail: format!(
                        "sparse_spd_trace_ainv_b entry ({u}, {v}) lies outside filled Cholesky pattern"
                    ),
                });
            }
        }
    }

    let nnz_l = factor.nnz_l();
    let b_z = Workspace::bytes_for::<f64>(nnz_l)?;
    let b_y = Workspace::bytes_for::<f64>(n.checked_mul(4).ok_or(Error::AllocationFailed {
        bytes: usize::MAX,
        align: 64,
    })?)?;
    let req = b_z.checked_add(b_y).ok_or(Error::AllocationFailed {
        bytes: usize::MAX,
        align: 64,
    })?;
    let frame = ws.try_scope(req)?;
    let (z_values, rest) = frame.try_alloc::<f64>(nnz_l)?;

    factor.compute_z_into(z_values, rest)?;

    let mut trace_sum = 0.0_f64;
    let mut trace_comp = 0.0_f64;

    for v in 0..n {
        let start = b_col_ptr[v];
        let end = b_col_ptr[v + 1];
        let col_rows = &b_row_idx[start..end];
        let off = if col_rows.first() == Some(&v) {
            0
        } else {
            col_rows.partition_point(|&u| u < v)
        };
        let lower_rows = &col_rows[off..];
        let lower_vals = &b_values[start + off..end];
        let q = sym.inv_perm[v];
        let ev = factor.exp_at(v);

        for (&u, &b_val) in lower_rows.iter().zip(lower_vals) {
            let p = sym.inv_perm[u];
            let lo = p.min(q);
            let hi = p.max(q);
            let z_val = if lo == hi {
                z_values[sym.l_col_ptr[lo]]
            } else {
                let rel = factor.col_rows(lo)[1..]
                    .binary_search(&(hi as u32))
                    .map_err(|_| Error::InvalidInput {
                        detail: format!(
                            "sparse_spd_trace_ainv_b entry ({u}, {v}) lies outside filled Cholesky pattern"
                        ),
                    })?;
                z_values[sym.l_col_ptr[lo] + 1 + rel]
            };
            let is_diag = u == v;
            let shift = if is_diag {
                2 * ev
            } else {
                1 + ev + factor.exp_at(u)
            };
            let term = trace_term(z_val, b_val, shift, is_diag)?;
            neumaier_add(&mut trace_sum, &mut trace_comp, term);
        }
    }

    let trace = trace_sum + trace_comp;
    if !trace.is_finite() {
        return Err(Error::NumericalInstability {
            detail: "sparse Takahashi trace accumulation produced non-finite result".to_owned(),
        });
    }
    Ok(trace)
}

#[cfg(test)]
mod tests {
    use super::{SparseSelInv, sparse_spd_trace_ainv_b, sparse_spd_trace_ainv_b_with_workspace};
    use crate::amd::DEFAULT_AMD_DENSE_FACTOR;
    use crate::cholesky::symbolic::SupernodalPolicy;
    use crate::cholesky::{SparseCholesky, SymbolicSparseCholesky};
    use crate::csc::CscMat;
    use linearspan_core::{Error, Workspace};

    fn dense_inverse_via_chol(mat: &CscMat) -> Vec<f64> {
        let n = mat.nrows();
        let chol = SparseCholesky::factor(mat).unwrap();
        let mut inv = vec![0.0_f64; n * n];
        let mut e = vec![0.0_f64; n];
        for col in 0..n {
            e.fill(0.0);
            e[col] = 1.0;
            let x = chol.solve(&e).unwrap();
            for row in 0..n {
                inv[row * n + col] = x[row];
            }
        }
        inv
    }

    fn verify_selinv_and_trace(label: &str, mat: &CscMat, tol: f64) {
        let n = mat.nrows();
        let chol = SparseCholesky::factor(mat).unwrap();
        let sel = chol.selected_inverse().unwrap();
        let diag = chol.inverse_diag().unwrap();
        let ref_inv = dense_inverse_via_chol(mat);

        assert_eq!(sel.len(), n);
        assert_eq!(sel.nnz(), if n == 0 { 0 } else { 2 * chol.nnz_l() - n });

        let max_inv = ref_inv
            .iter()
            .fold(0.0_f64, |m, &v| m.max(v.abs()))
            .max(1e-300);

        // Check every diagonal and every entry in pattern(P^T (L + L^T) P), plus bitwise symmetry.
        for j in 0..n {
            assert!(
                (diag[j] - ref_inv[j * n + j]).abs() <= tol * ref_inv[j * n + j].abs().max(max_inv),
                "{label}: diag[{j}] got {} vs ref {}",
                diag[j],
                ref_inv[j * n + j]
            );
            let (rows, vals) = sel.col_entries(j).unwrap();
            for (&i, &v) in rows.iter().zip(vals) {
                let mirror = sel.get(j, i).expect("symmetric mirror entry must exist");
                assert_eq!(
                    v.to_bits(),
                    mirror.to_bits(),
                    "{label}: bitwise symmetry broken at ({i}, {j})"
                );
                let want = ref_inv[i * n + j];
                assert!(
                    (v - want).abs() <= tol * want.abs().max(max_inv),
                    "{label}: entry ({i}, {j}) got {v} vs want {want}"
                );
            }
        }

        // Convert into owned CscMat and verify view equivalence.
        let csc_inv = sel.clone().into_csc().unwrap();
        assert_eq!(csc_inv.nnz(), sel.nnz());
        let _ = sel.as_view().unwrap();

        // Exact identity tr(A^-1 A) == n:
        let tr_id = sparse_spd_trace_ainv_b(&chol, mat.as_view()).unwrap();
        if n > 0 {
            assert!(
                ((tr_id - n as f64) / (n as f64)).abs() <= tol,
                "{label}: tr(A^-1 A) got {tr_id}, expected {n}"
            );
        } else {
            assert_eq!(tr_id, 0.0);
        }

        // Construct an indefinite symmetric matrix B supported on pattern(L + L^T)
        // (including fill edges outside original A!) and test both full and lower-only B.
        let mut b_full_triplets = Vec::new();
        let mut b_lower_triplets = Vec::new();
        for col in 0..n {
            let (rows, _) = sel.col_entries(col).unwrap();
            for &row in rows {
                if row >= col {
                    let val = ((row * 11 + col * 7 + 3) as f64 * 0.31).sin()
                        - 0.4 * ((row + col) as f64 * 0.17).cos();
                    b_lower_triplets.push((row, col, val));
                    b_full_triplets.push((row, col, val));
                    if row != col {
                        b_full_triplets.push((col, row, val));
                    }
                }
            }
        }
        let b_full = CscMat::from_triplets(n, n, &b_full_triplets).unwrap();
        let b_lower = CscMat::from_triplets(n, n, &b_lower_triplets).unwrap();
        let b_dense = b_full.to_dense_row_major().unwrap();
        let mut tr_ref = 0.0_f64;
        for i in 0..n {
            for j in 0..n {
                tr_ref += ref_inv[i * n + j] * b_dense[j * n + i];
            }
        }
        let mut ws = Workspace::new();
        let tr_full =
            sparse_spd_trace_ainv_b_with_workspace(&chol, b_full.as_view(), &mut ws).unwrap();
        let tr_low =
            sparse_spd_trace_ainv_b_with_workspace(&chol, b_lower.as_view(), &mut ws).unwrap();
        assert_eq!(
            tr_full.to_bits(),
            tr_low.to_bits(),
            "{label}: full vs lower-only B trace must be bitwise identical"
        );
        assert!(
            (tr_full - tr_ref).abs() <= tol * tr_ref.abs().max(n as f64),
            "{label}: tr(A^-1 B) got {tr_full} vs ref {tr_ref}"
        );
    }

    #[test]
    fn selinv_matches_dense_across_1d_2d_3d_tree_arrow_disconnected_and_ill_conditioned() {
        // 0. Empty 0x0 and singleton 1x1
        let empty = CscMat::zeros(0, 0).unwrap();
        verify_selinv_and_trace("empty_0x0", &empty, 1e-13);
        let one = CscMat::from_triplets(1, 1, &[(0, 0, 8.0)]).unwrap();
        verify_selinv_and_trace("singleton_1x1", &one, 1e-14);

        // 1. 1D tridiagonal path (n = 45)
        let n1 = 45;
        let mut t1 = Vec::new();
        for i in 0..n1 {
            t1.push((i, i, 2.05 + 0.01 * (i as f64)));
            if i + 1 < n1 {
                t1.push((i + 1, i, -1.0));
            }
        }
        verify_selinv_and_trace(
            "path_1d",
            &CscMat::from_triplets(n1, n1, &t1).unwrap(),
            1e-12,
        );

        // 2. 2D 9x7 grid Laplacian (n = 63)
        let (gx, gy) = (9, 7);
        let mut t2 = Vec::new();
        for y in 0..gy {
            for x in 0..gx {
                let u = y * gx + x;
                t2.push((u, u, 4.15 + 0.02 * ((u % 5) as f64)));
                if x + 1 < gx {
                    t2.push((u + 1, u, -1.0));
                }
                if y + 1 < gy {
                    t2.push((u + gx, u, -0.92));
                }
            }
        }
        verify_selinv_and_trace(
            "grid_2d_9x7",
            &CscMat::from_triplets(gx * gy, gx * gy, &t2).unwrap(),
            1e-12,
        );

        // 3. 3D 4x4x4 Poisson grid (n = 64, width-4 supernodes & dense separator clique)
        let s3 = 4;
        let n3 = s3 * s3 * s3;
        let mut t3 = Vec::new();
        for z in 0..s3 {
            for y in 0..s3 {
                for x in 0..s3 {
                    let u = (z * s3 + y) * s3 + x;
                    t3.push((u, u, 6.2));
                    if x + 1 < s3 {
                        t3.push((u + 1, u, -1.0));
                    }
                    if y + 1 < s3 {
                        t3.push((u + s3, u, -0.95));
                    }
                    if z + 1 < s3 {
                        t3.push((u + s3 * s3, u, -0.9));
                    }
                }
            }
        }
        verify_selinv_and_trace(
            "grid_3d_4x4x4",
            &CscMat::from_triplets(n3, n3, &t3).unwrap(),
            1e-12,
        );

        // 4. General tree (rooted binary + irregular branches, n = 50, zero fill-in)
        let nt = 50;
        let mut tt = Vec::new();
        for i in 0..nt {
            tt.push((i, i, 3.5 + 0.03 * (i as f64)));
            if i > 0 {
                let p = (i - 1) / 3;
                tt.push((i, p, -0.65));
            }
        }
        verify_selinv_and_trace(
            "tree_50",
            &CscMat::from_triplets(nt, nt, &tt).unwrap(),
            1e-12,
        );

        // 5. Block-arrowhead (8 dense hubs coupled to 70 leaves — exercises galloping search path!)
        let nh = 8;
        let nl = 70;
        let na = nh + nl;
        let mut ta = Vec::new();
        for i in 0..na {
            ta.push((i, i, 18.0 + 0.04 * (i as f64)));
        }
        for h in 0..nh {
            for h2 in (h + 1)..nh {
                ta.push((h2, h, -0.25));
            }
            for l in 0..nl {
                if (h + l) % 3 == 0 {
                    ta.push((nh + l, h, -0.22 * (1.0 + 0.05 * (h as f64))));
                }
            }
        }
        verify_selinv_and_trace(
            "arrowhead_78",
            &CscMat::from_triplets(na, na, &ta).unwrap(),
            1e-12,
        );

        // 6. Disconnected components (3 disjoint blocks: 1x1, tridiagonal, dense clique)
        let mut td = vec![(0, 0, 5.0)];
        for i in 1..12 {
            td.push((i, i, 3.0));
            if i + 1 < 12 {
                td.push((i + 1, i, -0.9));
            }
        }
        for j in 12..20 {
            td.push((j, j, 10.0));
            for i in (j + 1)..20 {
                td.push((i, j, 0.4));
            }
        }
        let disc = CscMat::from_triplets(20, 20, &td).unwrap();
        verify_selinv_and_trace("disconnected_20", &disc, 1e-12);

        // 7. Ill-conditioned stiff Hodrick-Prescott pentadiagonal system (n = 60, lambda = 1e5, kappa ~ 1e9)
        let nhp = 60;
        let lam = 1.0e5;
        let mut d0 = vec![1.0; nhp];
        let mut d1 = vec![0.0; nhp - 1];
        let mut d2 = vec![0.0; nhp - 2];
        for r in 0..(nhp - 2) {
            d0[r] += lam;
            d0[r + 1] += 4.0 * lam;
            d0[r + 2] += lam;
            d1[r] -= 2.0 * lam;
            d1[r + 1] -= 2.0 * lam;
            d2[r] += lam;
        }
        let mut thp = Vec::new();
        for i in 0..nhp {
            thp.push((i, i, d0[i]));
            if i + 1 < nhp {
                thp.push((i + 1, i, d1[i]));
            }
            if i + 2 < nhp {
                thp.push((i + 2, i, d2[i]));
            }
        }
        verify_selinv_and_trace(
            "ill_conditioned_hp_60",
            &CscMat::from_triplets(nhp, nhp, &thp).unwrap(),
            1e-11,
        );
    }

    #[test]
    fn selinv_extreme_scales_and_fail_closed_validation() {
        // Mixed extreme scales [2^400, 2^-400, 2^40, 1.0] star graph
        let s = [2.0_f64.powi(400), 2.0_f64.powi(-400), 2.0_f64.powi(40), 1.0];
        let mut entries = vec![(0, 0, 4.0 * s[0] * s[0])];
        for i in 1..4 {
            entries.push((i, i, s[i] * s[i]));
            entries.push((i, 0, -0.5 * s[i] * s[0]));
        }
        let a = CscMat::from_triplets(4, 4, &entries).unwrap();
        let chol = SparseCholesky::factor(&a).unwrap();
        let sel = chol.selected_inverse().unwrap();
        let diag = chol.inverse_diag().unwrap();
        let ref_inv = dense_inverse_via_chol(&a);

        for i in 0..4 {
            assert!((diag[i] / ref_inv[i * 4 + i] - 1.0).abs() <= 1e-13);
            for j in 0..4 {
                if let Some(got) = sel.get(i, j) {
                    assert_eq!(got.to_bits(), sel.get(j, i).unwrap().to_bits());
                    assert!((got / ref_inv[i * 4 + j] - 1.0).abs() <= 1e-13);
                }
            }
        }
        let tr = sparse_spd_trace_ainv_b(&chol, a.as_view()).unwrap();
        assert!((tr - 4.0).abs() <= 1e-13);

        // Uniform 1e-300 and 1e300 scales:
        for &scale in &[1e-300_f64, 1e300_f64] {
            let mat = CscMat::from_triplets(
                3,
                3,
                &[
                    (0, 0, 4.0 * scale),
                    (1, 0, -scale),
                    (1, 1, 4.0 * scale),
                    (2, 1, -scale),
                    (2, 2, 4.0 * scale),
                ],
            )
            .unwrap();
            let c = SparseCholesky::factor(&mat).unwrap();
            let si = c.selected_inverse().unwrap();
            // Exact inverse of tridiagonal [4,-1,0;-1,4,-1;0,-1,4] has det=56, (A^-1)_{0,0} = 15/56.
            assert!((si.get(0, 0).unwrap() * scale - 15.0 / 56.0).abs() <= 1e-13);
            assert!((si.get(1, 0).unwrap() * scale - 4.0 / 56.0).abs() <= 1e-13);
            assert!((sparse_spd_trace_ainv_b(&c, mat.as_view()).unwrap() - 3.0).abs() <= 1e-13);
        }

        // Subnormal matrix A = 2^-1040 * I: explicit A^-1 = 2^+1040 * I overflows f64::MAX
        // (selected_inverse & inverse_diag fail closed), whereas tr(A^-1 A) == 2.0 succeeds!
        let sub = scale_by_exp_helper(-1040);
        let sub_a = CscMat::from_triplets(2, 2, &[(0, 0, sub), (1, 1, sub)]).unwrap();
        let sub_chol = SparseCholesky::factor(&sub_a).unwrap();
        assert!(matches!(
            sub_chol.selected_inverse(),
            Err(Error::NumericalInstability { .. })
        ));
        assert!(matches!(
            sub_chol.inverse_diag(),
            Err(Error::NumericalInstability { .. })
        ));
        assert_eq!(
            sparse_spd_trace_ainv_b(&sub_chol, sub_a.as_view()).unwrap(),
            2.0
        );

        // Fail closed when B has an entry outside pattern(P^T (L + L^T) P):
        let diag_a = CscMat::from_triplets(3, 3, &[(0, 0, 2.0), (1, 1, 3.0), (2, 2, 4.0)]).unwrap();
        let diag_chol = SparseCholesky::factor(&diag_a).unwrap();
        let out_of_pattern_b =
            CscMat::from_triplets(3, 3, &[(0, 0, 1.0), (2, 0, 0.5), (2, 2, 1.0)]).unwrap();
        let mut cold_ws = Workspace::new();
        assert!(matches!(
            sparse_spd_trace_ainv_b_with_workspace(
                &diag_chol,
                out_of_pattern_b.as_view(),
                &mut cold_ws
            ),
            Err(Error::InvalidInput { .. })
        ));
        assert_eq!(cold_ws.capacity_bytes(), 0);
    }

    #[test]
    fn selected_inverse_into_rejects_mismatched_symbolic_ordering_without_mutation() {
        use std::sync::Arc;

        // 1. Same input CSC matrix (identical lower_col_ptr and lower_row_idx) analyzed with two
        //    dense_factor values producing different AMD permutations AND different nnz_l:
        //    n = 100 bridge-cliques graph (two K_35 cliques 0..35 and 35..70 plus degree-20 bridge 99).
        //    At dense_factor = 0.0 (tau = 16), cliques + bridge are deferred in vertex order (nnz_l = 1310);
        //    at dense_factor = 10.0 (tau = 100), bridge 99 is eliminated first (nnz_l >= 1410).
        let n_bridge = 100_usize;
        let mut bridge_triplets = Vec::new();
        for j in 0..n_bridge {
            bridge_triplets.push((j, j, 40.0 + (j % 7) as f64));
            for i in (j + 1)..n_bridge {
                let linked = (i < 35)
                    || (j >= 35 && i < 70)
                    || (i == 99 && ((25..35).contains(&j) || (60..70).contains(&j)));
                if linked {
                    bridge_triplets.push((i, j, -0.1));
                }
            }
        }
        let bridge = CscMat::from_triplets(n_bridge, n_bridge, &bridge_triplets).unwrap();

        let sym_dense0 =
            SymbolicSparseCholesky::analyze_with_dense_factor(bridge.as_view(), 0.0).unwrap();
        let sym_default =
            SymbolicSparseCholesky::analyze_with_dense_factor(bridge.as_view(), 10.0).unwrap();
        assert_ne!(sym_dense0.perm(), sym_default.perm());
        assert_ne!(sym_dense0.nnz_l(), sym_default.nnz_l());

        let mut ws = Workspace::new();
        let chol_dense0 =
            SparseCholesky::factor_with_symbolic(&sym_dense0, bridge.as_view(), &mut ws).unwrap();
        let chol_default =
            SparseCholesky::factor_with_symbolic(&sym_default, bridge.as_view(), &mut ws).unwrap();

        let mut out_dense0 = chol_dense0.selected_inverse().unwrap();
        let mut out_default = chol_default.selected_inverse().unwrap();
        let snap_dense0: Vec<u64> = out_dense0.values().iter().map(|v| v.to_bits()).collect();
        let snap_default: Vec<u64> = out_default.values().iter().map(|v| v.to_bits()).collect();

        let mut cold_ws = Workspace::new();
        assert!(matches!(
            chol_dense0.selected_inverse_into(&mut out_default, &mut cold_ws),
            Err(Error::InvalidInput { .. })
        ));
        assert_eq!(cold_ws.capacity_bytes(), 0);
        assert_eq!(
            out_default
                .values()
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>(),
            snap_default
        );

        assert!(matches!(
            chol_default.selected_inverse_into(&mut out_dense0, &mut cold_ws),
            Err(Error::InvalidInput { .. })
        ));
        assert_eq!(cold_ws.capacity_bytes(), 0);
        assert_eq!(
            out_dense0
                .values()
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>(),
            snap_dense0
        );

        // 2. Same input CSC matrix, same nnz_l = 381, AND identical filled output CSC pattern,
        //    but different AMD permutations: disjoint K_20 (0..20, degree 19 > 16) and K_18
        //    (20..38, degree 17 > 16). dense_factor = 0.0 defers 0..20 before 20..38, whereas
        //    dense_factor = 10.0 eliminates lower-degree K_18 (20..38) before K_20 (0..20).
        let n_cliques = 38_usize;
        let mut clique_triplets = Vec::new();
        for j in 0..n_cliques {
            clique_triplets.push((j, j, 30.0 + j as f64));
            let end = if j < 20 { 20 } else { n_cliques };
            for i in (j + 1)..end {
                clique_triplets.push((i, j, -0.25));
            }
        }
        let cliques = CscMat::from_triplets(n_cliques, n_cliques, &clique_triplets).unwrap();
        let sym_cliques_0 =
            SymbolicSparseCholesky::analyze_with_dense_factor(cliques.as_view(), 0.0).unwrap();
        let sym_cliques_10 =
            SymbolicSparseCholesky::analyze_with_dense_factor(cliques.as_view(), 10.0).unwrap();
        assert_eq!(sym_cliques_0.nnz_l(), sym_cliques_10.nnz_l());
        assert_ne!(sym_cliques_0.perm(), sym_cliques_10.perm());

        let chol_cliques_0 =
            SparseCholesky::factor_with_symbolic(&sym_cliques_0, cliques.as_view(), &mut ws)
                .unwrap();
        let chol_cliques_10 =
            SparseCholesky::factor_with_symbolic(&sym_cliques_10, cliques.as_view(), &mut ws)
                .unwrap();
        let mut out_cliques_10 = chol_cliques_10.selected_inverse().unwrap();
        let snap_cliques_10: Vec<u64> = out_cliques_10
            .values()
            .iter()
            .map(|v| v.to_bits())
            .collect();

        assert!(matches!(
            chol_cliques_0.selected_inverse_into(&mut out_cliques_10, &mut cold_ws),
            Err(Error::InvalidInput { .. })
        ));
        assert_eq!(cold_ws.capacity_bytes(), 0);
        assert_eq!(
            out_cliques_10
                .values()
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>(),
            snap_cliques_10
        );

        // 3. Positive control: two independently constructed symbolic analyses with identical
        //    pattern and identical dense_factor (!Arc::ptr_eq, *sym_a == *sym_b) succeed cleanly.
        let mut bridge2_triplets = Vec::with_capacity(bridge_triplets.len());
        for &(r, c, v) in &bridge_triplets {
            bridge2_triplets.push((r, c, if r == c { v + 12.0 } else { v * 0.8 }));
        }
        let bridge2 = CscMat::from_triplets(n_bridge, n_bridge, &bridge2_triplets).unwrap();
        let chol_bridge2 = SparseCholesky::factor(&bridge2).unwrap();
        assert!(!Arc::ptr_eq(
            &chol_default.symbolic().inner,
            &chol_bridge2.symbolic().inner
        ));
        assert_eq!(chol_default.symbolic(), chol_bridge2.symbolic());
        chol_bridge2
            .selected_inverse_into(&mut out_default, &mut ws)
            .unwrap();
        let expected_bridge2 = chol_bridge2.selected_inverse().unwrap();
        assert_eq!(
            out_default
                .values()
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>(),
            expected_bridge2
                .values()
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>(),
        );
    }

    fn scale_by_exp_helper(exp: i32) -> f64 {
        linearspan_core::norm::scale_by_pow2_exp(1.0, exp)
    }

    #[test]
    fn selinv_chordal_fill_decay_flushes_offdiag_underflow_cleanly() {
        // (a) Cycle graph C_40 (N = 40, d_u = 1e10, edges -1.0 including closing chord (39, 0)),
        //     tested unscaled (d_u = 1e10 and d_u = 1e25) AND scaled by 2^450 (self.scaled == true,
        //     e_lo + e_hi = -482 < 0).
        let n_cycle = 40_usize;
        let build_cycle = |diag: f64, edge: f64| -> CscMat {
            let mut triplets = Vec::with_capacity(2 * n_cycle + 1);
            for i in 0..n_cycle {
                triplets.push((i, i, diag));
                if i + 1 < n_cycle {
                    triplets.push((i + 1, i, edge));
                }
            }
            triplets.push((n_cycle - 1, 0, edge));
            CscMat::from_triplets(n_cycle, n_cycle, &triplets).unwrap()
        };

        // Unscaled C_40 with d_u = 1e10 (exercises Y = Z L and diag_acc subnormal product decay).
        let c40 = build_cycle(1e10, -1.0);
        let chol_c40 = SparseCholesky::factor(&c40).unwrap();
        assert!(!chol_c40.scaled);
        let sel_c40 = chol_c40.selected_inverse().unwrap();
        let diag_c40 = chol_c40.inverse_diag().unwrap();
        let ref_c40 = dense_inverse_via_chol(&c40);
        let max_inv_c40 = ref_c40
            .iter()
            .fold(0.0_f64, |m, &v| m.max(v.abs()))
            .max(1e-300);

        for j in 0..n_cycle {
            assert!(
                (diag_c40[j] - ref_c40[j * n_cycle + j]).abs()
                    <= 1e-12 * ref_c40[j * n_cycle + j].abs().max(max_inv_c40)
            );
            let (rows, vals) = sel_c40.col_entries(j).unwrap();
            for (&i, &v) in rows.iter().zip(vals) {
                if v == 0.0 {
                    assert_eq!(
                        v.to_bits(),
                        0,
                        "C_40 unscaled must canonicalize -0.0 to +0.0"
                    );
                }
                assert_eq!(v.to_bits(), sel_c40.get(j, i).unwrap().to_bits());
                let want = ref_c40[i * n_cycle + j];
                assert!((v - want).abs() <= 1e-12 * want.abs().max(max_inv_c40));
            }
        }
        let tr_c40 = sparse_spd_trace_ainv_b(&chol_c40, c40.as_view()).unwrap();
        assert!(((tr_c40 - n_cycle as f64) / (n_cycle as f64)).abs() <= 1e-12);

        let mut adj_trip = Vec::with_capacity(n_cycle);
        for i in 0..(n_cycle - 1) {
            adj_trip.push((i + 1, i, 1.0));
        }
        adj_trip.push((n_cycle - 1, 0, 1.0));
        let b_adj = CscMat::from_triplets(n_cycle, n_cycle, &adj_trip).unwrap();
        let tr_adj = sparse_spd_trace_ainv_b(&chol_c40, b_adj.as_view()).unwrap();
        let tr_adj_ref: f64 = adj_trip
            .iter()
            .map(|&(r, c, v)| 2.0 * ref_c40[r * n_cycle + c] * v)
            .sum();
        assert!((tr_adj - tr_adj_ref).abs() <= 1e-12 * tr_adj_ref.abs().max(max_inv_c40));

        // Unscaled C_40 with d_u = 1e25 (still !scaled; guarantees -acc * inv_diag flushes
        // distant chordal fill directly to -0.0 -> canonicalized to +0.0 regardless of ordering).
        let c40_stiff = build_cycle(1e25, -1.0);
        let chol_stiff = SparseCholesky::factor(&c40_stiff).unwrap();
        assert!(!chol_stiff.scaled);
        let sel_stiff = chol_stiff.selected_inverse().unwrap();
        let ref_stiff = dense_inverse_via_chol(&c40_stiff);
        let max_inv_stiff = ref_stiff
            .iter()
            .fold(0.0_f64, |m, &v| m.max(v.abs()))
            .max(1e-300);
        let mut stiff_flushed_zero = false;
        for j in 0..n_cycle {
            let (rows, vals) = sel_stiff.col_entries(j).unwrap();
            for (&i, &v) in rows.iter().zip(vals) {
                if v == 0.0 {
                    assert_eq!(v.to_bits(), 0, "stiff C_40 must canonicalize -0.0 to +0.0");
                    if i != j {
                        stiff_flushed_zero = true;
                    }
                }
                assert_eq!(v.to_bits(), sel_stiff.get(j, i).unwrap().to_bits());
                let want = ref_stiff[i * n_cycle + j];
                assert!((v - want).abs() <= 1e-12 * want.abs().max(max_inv_stiff));
            }
        }
        assert!(
            stiff_flushed_zero,
            "expected at least one unscaled stiff C_40 fill entry to flush to +0.0"
        );
        let tr_stiff = sparse_spd_trace_ainv_b(&chol_stiff, c40_stiff.as_view()).unwrap();
        assert!(((tr_stiff - n_cycle as f64) / (n_cycle as f64)).abs() <= 1e-12);

        // 2^450-scaled C_40 (self.scaled == true, e_lo + e_hi = -482 < 0): exercises
        // scale_offdiag flushing nonzero Z entries to +0.0 and trace_term(..., is_diag = false).
        let scale_450 = scale_by_exp_helper(450);
        let c40_scaled = build_cycle(1e10 * scale_450, -scale_450);
        let chol_scaled = SparseCholesky::factor(&c40_scaled).unwrap();
        assert!(chol_scaled.scaled);
        let sel_scaled = chol_scaled.selected_inverse().unwrap();
        let diag_scaled = chol_scaled.inverse_diag().unwrap();
        let max_inv_scaled = linearspan_core::norm::scale_by_pow2_exp(max_inv_c40, -450);
        let mut scaled_flushed_zero = false;
        let mut b_fill_trip = Vec::new();
        for j in 0..n_cycle {
            let want_d = linearspan_core::norm::scale_by_pow2_exp(ref_c40[j * n_cycle + j], -450);
            assert!((diag_scaled[j] - want_d).abs() <= 1e-12 * want_d.abs().max(max_inv_scaled));
            let (rows, vals) = sel_scaled.col_entries(j).unwrap();
            for (&i, &v) in rows.iter().zip(vals) {
                if v == 0.0 {
                    assert_eq!(v.to_bits(), 0, "scaled C_40 must canonicalize -0.0 to +0.0");
                    if i != j {
                        scaled_flushed_zero = true;
                    }
                }
                assert_eq!(v.to_bits(), sel_scaled.get(j, i).unwrap().to_bits());
                let want = linearspan_core::norm::scale_by_pow2_exp(ref_c40[i * n_cycle + j], -450);
                assert!((v - want).abs() <= 1e-12 * want.abs().max(max_inv_scaled));
                if i > j {
                    b_fill_trip.push((i, j, 1.0));
                }
            }
        }
        assert!(
            scaled_flushed_zero,
            "expected at least one 2^450-scaled C_40 fill entry to flush to +0.0"
        );
        let tr_scaled_id = sparse_spd_trace_ainv_b(&chol_scaled, c40_scaled.as_view()).unwrap();
        assert!(((tr_scaled_id - n_cycle as f64) / (n_cycle as f64)).abs() <= 1e-12);

        let b_fill = CscMat::from_triplets(n_cycle, n_cycle, &b_fill_trip).unwrap();
        let tr_scaled_fill = sparse_spd_trace_ainv_b(&chol_scaled, b_fill.as_view()).unwrap();
        let tr_scaled_fill_ref: f64 = b_fill_trip
            .iter()
            .map(|&(r, c, v)| {
                2.0 * linearspan_core::norm::scale_by_pow2_exp(ref_c40[r * n_cycle + c], -450) * v
            })
            .sum();
        assert!(
            (tr_scaled_fill - tr_scaled_fill_ref).abs()
                <= 1e-12 * tr_scaled_fill_ref.abs().max(max_inv_scaled)
        );
        let tr_scaled_adj = sparse_spd_trace_ainv_b(&chol_scaled, b_adj.as_view()).unwrap();
        let tr_scaled_adj_ref = linearspan_core::norm::scale_by_pow2_exp(tr_adj_ref, -450);
        assert!(
            (tr_scaled_adj - tr_scaled_adj_ref).abs()
                <= 1e-12 * tr_scaled_adj_ref.abs().max(max_inv_scaled)
        );

        // (b) 2D GMRF grid 20x20 (N = 400, d_u = 1e12, neighbor edges -1.0, both simplicial
        //     and forced supernodal): exercises W = 2..4 supernode panels (z_rk, z_pk, diag_acc).
        let side = 20_usize;
        let n_grid = side * side;
        let mut grid_trip = Vec::with_capacity(3 * n_grid);
        for y in 0..side {
            for x in 0..side {
                let u = y * side + x;
                grid_trip.push((u, u, 1e12));
                if x + 1 < side {
                    grid_trip.push((u + 1, u, -1.0));
                }
                if y + 1 < side {
                    grid_trip.push((u + side, u, -1.0));
                }
            }
        }
        let grid = CscMat::from_triplets(n_grid, n_grid, &grid_trip).unwrap();
        let sym_simp = SymbolicSparseCholesky::analyze_with_policy(
            grid.as_view(),
            DEFAULT_AMD_DENSE_FACTOR,
            SupernodalPolicy::ForceSimplicial,
        )
        .unwrap();
        let sym_sup = SymbolicSparseCholesky::analyze_with_policy(
            grid.as_view(),
            DEFAULT_AMD_DENSE_FACTOR,
            SupernodalPolicy::ForceSupernodal,
        )
        .unwrap();
        assert!(sym_simp.inner.supernodal.is_none());
        assert!(sym_sup.inner.supernodal.is_some());
        assert!(
            sym_simp.inner.panels.windows(2).any(|w| w[1] - w[0] >= 2),
            "20x20 GMRF must exercise W >= 2 supernode panels in SelInv"
        );

        let mut ws = Workspace::new();
        let chol_simp =
            SparseCholesky::factor_with_symbolic(&sym_simp, grid.as_view(), &mut ws).unwrap();
        let chol_sup =
            SparseCholesky::factor_with_symbolic(&sym_sup, grid.as_view(), &mut ws).unwrap();
        let sel_simp = chol_simp.selected_inverse().unwrap();
        let sel_sup = chol_sup.selected_inverse().unwrap();
        let diag_simp = chol_simp.inverse_diag().unwrap();
        let diag_sup = chol_sup.inverse_diag().unwrap();

        assert_eq!(sel_simp.nnz(), sel_sup.nnz());
        for (label, sel, diag, chol) in [
            ("gmrf_20x20_simplicial", &sel_simp, &diag_simp, &chol_simp),
            ("gmrf_20x20_supernodal", &sel_sup, &diag_sup, &chol_sup),
        ] {
            for (j, &d) in diag.iter().enumerate() {
                assert!(d.is_finite() && d > 0.0, "{label}: diag[{j}]");
                assert_eq!(
                    d.to_bits(),
                    sel.get(j, j).unwrap().to_bits(),
                    "{label}: inverse_diag must match sel.get({j}, {j}) bitwise"
                );
                assert!(
                    (d * 1e12 - 1.0).abs() <= 1e-12,
                    "{label}: diag[{j}] = {d} out of expected 1e-12 range"
                );
                let (rows, vals) = sel.col_entries(j).unwrap();
                for (&i, &v) in rows.iter().zip(vals) {
                    if v == 0.0 {
                        assert_eq!(v.to_bits(), 0, "{label}: -0.0 at ({i}, {j})");
                    }
                    assert_eq!(
                        v.to_bits(),
                        sel.get(j, i).unwrap().to_bits(),
                        "{label}: bitwise symmetry broken at ({i}, {j})"
                    );
                }
            }
            let tr = sparse_spd_trace_ainv_b(chol, grid.as_view()).unwrap();
            assert!(
                ((tr - n_grid as f64) / (n_grid as f64)).abs() <= 1e-12,
                "{label}: tr(A^-1 A) = {tr}, expected {n_grid}"
            );
        }
        for (idx, (&vs, &vp)) in sel_simp
            .values()
            .iter()
            .zip(sel_sup.values().iter())
            .enumerate()
        {
            assert!(
                (vs - vp).abs() <= 1e-12 * vs.abs().max(vp.abs()).max(1e-12),
                "simplicial vs supernodal mismatch at offset {idx}: {vs} vs {vp}"
            );
        }
        let mut rhs = vec![0.0_f64; n_grid];
        for col in [0_usize, side - 1, n_grid / 2, n_grid - 1] {
            rhs.fill(0.0);
            rhs[col] = 1.0;
            let x = chol_simp.solve(&rhs).unwrap();
            let (rows, vals) = sel_simp.col_entries(col).unwrap();
            for (&row, &v) in rows.iter().zip(vals) {
                assert!(
                    (v - x[row]).abs() <= 1e-12 * x[row].abs().max(1e-12),
                    "20x20 GMRF ({row}, {col}): sel={v} vs solve={}",
                    x[row]
                );
            }
        }

        // (c) Preserved fail-closed guards:
        // 1. Off-diagonal overflow in trace_term (both shifted-product overflow and raw overflow).
        let a_ovf1 =
            CscMat::from_triplets(2, 2, &[(0, 0, 1.0), (1, 0, -0.5), (1, 1, 1.0)]).unwrap();
        let chol_ovf1 = SparseCholesky::factor(&a_ovf1).unwrap();
        let b_ovf = CscMat::from_triplets(2, 2, &[(1, 0, f64::MAX)]).unwrap();
        assert!(matches!(
            sparse_spd_trace_ainv_b(&chol_ovf1, b_ovf.as_view()),
            Err(Error::NumericalInstability { .. })
        ));
        let a_ovf2 =
            CscMat::from_triplets(2, 2, &[(0, 0, 0.25), (1, 0, -0.125), (1, 1, 0.25)]).unwrap();
        let chol_ovf2 = SparseCholesky::factor(&a_ovf2).unwrap();
        assert!(matches!(
            sparse_spd_trace_ainv_b(&chol_ovf2, b_ovf.as_view()),
            Err(Error::NumericalInstability { .. })
        ));

        // 2. Diagonal trace underflow fails closed (parity with banded.rs).
        let a_diag = CscMat::from_triplets(2, 2, &[(0, 0, 4.0), (1, 1, 4.0)]).unwrap();
        let chol_diag = SparseCholesky::factor(&a_diag).unwrap();
        let b_tiny_diag = CscMat::from_triplets(2, 2, &[(0, 0, f64::from_bits(1))]).unwrap();
        assert!(matches!(
            sparse_spd_trace_ainv_b(&chol_diag, b_tiny_diag.as_view()),
            Err(Error::NumericalInstability { .. })
        ));

        // 3. Diagonal overflow (sub_a = 2^-1040 * I) fails closed without mutating `out`
        //    in both selected_inverse_into and inverse_diag_into.
        let sub = scale_by_exp_helper(-1040);
        let sub_a = CscMat::from_triplets(2, 2, &[(0, 0, sub), (1, 1, sub)]).unwrap();
        let sym_2 = SymbolicSparseCholesky::analyze(a_diag.as_view()).unwrap();
        let chol_ok =
            SparseCholesky::factor_with_symbolic(&sym_2, a_diag.as_view(), &mut ws).unwrap();
        let chol_sub =
            SparseCholesky::factor_with_symbolic(&sym_2, sub_a.as_view(), &mut ws).unwrap();
        let mut sel_sentinel = SparseSelInv::from_symbolic(&sym_2).unwrap();
        chol_ok
            .selected_inverse_into(&mut sel_sentinel, &mut ws)
            .unwrap();
        let snap_sel: Vec<u64> = sel_sentinel.values().iter().map(|v| v.to_bits()).collect();
        assert!(matches!(
            chol_sub.selected_inverse_into(&mut sel_sentinel, &mut ws),
            Err(Error::NumericalInstability { .. })
        ));
        assert_eq!(
            sel_sentinel
                .values()
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>(),
            snap_sel
        );
        let mut diag_sentinel = [42.0_f64, -7.0_f64];
        let snap_diag = [diag_sentinel[0].to_bits(), diag_sentinel[1].to_bits()];
        assert!(matches!(
            chol_sub.inverse_diag_into(&mut diag_sentinel, &mut ws),
            Err(Error::NumericalInstability { .. })
        ));
        assert_eq!(
            [diag_sentinel[0].to_bits(), diag_sentinel[1].to_bits()],
            snap_diag
        );
    }

    #[test]
    fn sparse_selinv_from_symbolic_preallocates_zeroed_valid_csc_and_matches_selected_inverse() {
        // 1. Empty n == 0 symbolic preallocation.
        let empty = CscMat::zeros(0, 0).unwrap();
        let sym0 = SymbolicSparseCholesky::analyze(empty.as_view()).unwrap();
        let mut sel0 = SparseSelInv::from_symbolic(&sym0).unwrap();
        assert_eq!(sel0.nrows(), 0);
        assert_eq!(sel0.ncols(), 0);
        assert_eq!(sel0.len(), 0);
        assert!(sel0.is_empty());
        assert_eq!(sel0.nnz(), 0);
        assert_eq!(sel0.col_ptr(), &[0]);
        assert!(sel0.row_idx().is_empty());
        assert!(sel0.values().is_empty());
        assert!(sel0.col_entries(0).is_none());
        assert!(sel0.get(0, 0).is_none());
        let view0 = sel0.as_view().unwrap();
        assert_eq!(view0.nrows(), 0);
        assert_eq!(view0.nnz(), 0);
        let csc0 = sel0.clone().into_csc().unwrap();
        assert_eq!(csc0.nrows(), 0);
        assert_eq!(csc0.nnz(), 0);

        let mut ws = Workspace::new();
        let chol0 = SparseCholesky::factor_with_symbolic(&sym0, empty.as_view(), &mut ws).unwrap();
        chol0.selected_inverse_into(&mut sel0, &mut ws).unwrap();
        assert_eq!(sel0, chol0.selected_inverse().unwrap());

        // 2. Non-empty n > 0: preallocate from a structural-only (zero-valued) pattern before
        //    any numeric factor exists.
        let (gx, gy) = (5_usize, 5_usize);
        let n = gx * gy;
        let mut pattern_trip = Vec::new();
        let mut spd_trip = Vec::new();
        for y in 0..gy {
            for x in 0..gx {
                let u = y * gx + x;
                pattern_trip.push((u, u, 0.0));
                spd_trip.push((u, u, 4.25 + 0.05 * ((u % 4) as f64)));
                if x + 1 < gx {
                    pattern_trip.push((u + 1, u, 0.0));
                    spd_trip.push((u + 1, u, -1.0));
                }
                if y + 1 < gy {
                    pattern_trip.push((u + gx, u, 0.0));
                    spd_trip.push((u + gx, u, -0.9));
                }
            }
        }
        let pattern = CscMat::from_triplets(n, n, &pattern_trip).unwrap();
        let sym = SymbolicSparseCholesky::analyze(pattern.as_view()).unwrap();
        let mut sel = SparseSelInv::from_symbolic(&sym).unwrap();
        assert_eq!(sel.nrows(), n);
        assert_eq!(sel.ncols(), n);
        assert_eq!(sel.len(), n);
        assert!(!sel.is_empty());
        assert_eq!(sel.nnz(), 2 * sym.nnz_l() - n);
        assert!(sel.values().iter().all(|v| v.to_bits() == 0));

        // Valid CSC view & owned CSC immediately before any factorization.
        let pre_view = sel.as_view().unwrap();
        assert_eq!(pre_view.nrows(), n);
        assert_eq!(pre_view.ncols(), n);
        assert_eq!(pre_view.nnz(), sel.nnz());
        let pre_csc = sel.clone().into_csc().unwrap();
        assert_eq!(pre_csc.nnz(), sel.nnz());
        for col in 0..n {
            let (rows, vals) = sel.col_entries(col).unwrap();
            for (&row, &val) in rows.iter().zip(vals) {
                assert_eq!(val.to_bits(), 0);
                assert_eq!(sel.get(col, row).unwrap().to_bits(), 0);
            }
        }

        // Mismatched symbolic fails closed without mutating `sel` or growing `cold_ws`.
        let diag_trip: Vec<(usize, usize, f64)> = (0..n).map(|i| (i, i, 2.0)).collect();
        let diag_mat = CscMat::from_triplets(n, n, &diag_trip).unwrap();
        let chol_other = SparseCholesky::factor(&diag_mat).unwrap();
        let mut cold_ws = Workspace::new();
        assert!(matches!(
            chol_other.selected_inverse_into(&mut sel, &mut cold_ws),
            Err(Error::InvalidInput { .. })
        ));
        assert_eq!(cold_ws.capacity_bytes(), 0);
        assert!(sel.values().iter().all(|v| v.to_bits() == 0));

        // Populate into preallocated `sel` and verify 0-ULP bitwise equality vs `selected_inverse()`.
        let spd = CscMat::from_triplets(n, n, &spd_trip).unwrap();
        let chol = SparseCholesky::factor_with_symbolic(&sym, spd.as_view(), &mut ws).unwrap();
        chol.selected_inverse_into(&mut sel, &mut ws).unwrap();
        let expected = chol.selected_inverse().unwrap();
        assert_eq!(sel, expected);
        assert_eq!(
            sel.values().iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            expected
                .values()
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>()
        );
    }

    #[test]
    #[ignore = "manual release timing diagnostic for 3D Poisson N=1000 and N=4096 SelInv vs full N-RHS solve_mat_into"]
    fn selinv_3d_poisson_timing() {
        use linearspan_core::Mat;
        use std::hint::black_box;
        use std::time::Instant;

        for side in [10_usize, 16] {
            let n = side * side * side;
            let mut triplets = Vec::with_capacity(7 * n);
            for z in 0..side {
                for y in 0..side {
                    for x in 0..side {
                        let u = (z * side + y) * side + x;
                        triplets.push((u, u, 6.01));
                        if x + 1 < side {
                            triplets.push((u + 1, u, -1.0));
                        }
                        if y + 1 < side {
                            triplets.push((u + side, u, -1.0));
                        }
                        if z + 1 < side {
                            triplets.push((u + side * side, u, -1.0));
                        }
                    }
                }
            }
            let a = CscMat::from_triplets(n, n, &triplets).unwrap();
            let chol = SparseCholesky::factor(&a).unwrap();
            let mut sel = chol.selected_inverse().unwrap();
            let mut ws =
                Workspace::with_capacity_bytes(chol.selinv_workspace_bytes().unwrap()).unwrap();

            // Warmup + verify tr(A^-1 A) == N
            chol.selected_inverse_into(&mut sel, &mut ws).unwrap();
            let tr = sparse_spd_trace_ainv_b_with_workspace(&chol, a.as_view(), &mut ws).unwrap();
            assert!(((tr - n as f64) / (n as f64)).abs() <= 1e-12);

            let samples = 7;
            let mut sel_times = Vec::with_capacity(samples);
            for _ in 0..samples {
                let t0 = Instant::now();
                chol.selected_inverse_into(black_box(&mut sel), &mut ws)
                    .unwrap();
                black_box(&sel);
                sel_times.push(t0.elapsed().as_secs_f64() * 1e3);
            }
            sel_times.sort_by(f64::total_cmp);

            let eye = Mat::identity(n, n);
            let mut inv_dense = Mat::zeros(n, n);
            let mut ws_full =
                Workspace::with_capacity_bytes(chol.solve_mat_workspace_bytes(n).unwrap()).unwrap();
            chol.solve_mat_into(eye.as_ref(), inv_dense.as_mut(), &mut ws_full)
                .unwrap();
            let mut full_times = Vec::with_capacity(3);
            for _ in 0..3 {
                let t0 = Instant::now();
                chol.solve_mat_into(black_box(eye.as_ref()), inv_dense.as_mut(), &mut ws_full)
                    .unwrap();
                black_box(&inv_dense);
                full_times.push(t0.elapsed().as_secs_f64() * 1e3);
            }
            full_times.sort_by(f64::total_cmp);

            println!(
                "3D Poisson n={side} (N={n}, nnz(L)={}, sym_nnz={}): SelInv median={:.3} ms (min={:.3} ms) vs full N-RHS solve_mat_into median={:.3} ms ({:.2}x faster)",
                chol.nnz_l(),
                sel.nnz(),
                sel_times[samples / 2],
                sel_times[0],
                full_times[1],
                full_times[1] / sel_times[samples / 2],
            );
        }
    }

    #[test]
    fn unscaled_selinv_direct_scatter_canonicalizes_zero_and_matches_inverse_diag() {
        // Stationary AR(1)-like tridiagonal with positive off-diagonals produces negative Z
        // entries that flush to -0.0 across distant chordal edges; direct unscaled scatter must
        // canonicalize -0.0 -> +0.0, preserve bitwise symmetry, and match inverse_diag_into.
        let n = 64_usize;
        let mut triplets = Vec::with_capacity(2 * n);
        for i in 0..n {
            triplets.push((i, i, 4.0));
            if i + 1 < n {
                triplets.push((i + 1, i, 1e-300));
            }
        }
        // Add a chordal bridge so L has structural off-diagonals that decay cleanly to ±0.0.
        triplets.push((n - 1, 0, 1e-300));
        let a = CscMat::from_triplets(n, n, &triplets).unwrap();
        let sym = SymbolicSparseCholesky::analyze(a.as_view()).unwrap();
        let mut ws = Workspace::new();
        let chol = SparseCholesky::factor_with_symbolic(&sym, a.as_view(), &mut ws).unwrap();
        assert!(!chol.scaled);

        let mut sel = SparseSelInv::from_symbolic(&sym).unwrap();
        chol.selected_inverse_into(&mut sel, &mut ws).unwrap();
        let mut diag = vec![0.0_f64; n];
        chol.inverse_diag_into(&mut diag, &mut ws).unwrap();

        for &v in sel.values() {
            assert!(v.is_finite());
            if v == 0.0 {
                assert_eq!(v.to_bits(), 0, "expected canonical +0.0, got {v:?}");
            }
        }
        for (i, &expected_diag) in diag.iter().enumerate() {
            let d = sel.get(i, i).unwrap();
            assert!(d > 0.0);
            assert_eq!(d.to_bits(), expected_diag.to_bits());
            if i + 1 < n {
                assert_eq!(
                    sel.get(i + 1, i).unwrap().to_bits(),
                    sel.get(i, i + 1).unwrap().to_bits()
                );
            }
        }
    }
}
