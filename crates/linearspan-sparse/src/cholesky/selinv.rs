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

#[inline(always)]
fn selinv_fma(a: f64, b: f64, c: f64) -> Result<f64> {
    let val = a.mul_add(b, c);
    if val == 0.0 && c == 0.0 && a != 0.0 && b != 0.0 {
        return Err(Error::NumericalInstability {
            detail: "sparse Takahashi update underflowed".to_owned(),
        });
    }
    Ok(val)
}

#[inline]
fn trace_term(z: f64, b: f64, shift: i32) -> Result<f64> {
    if z == 0.0 || b == 0.0 {
        return Ok(0.0);
    }
    let product = z * b;
    if product.is_normal() {
        return checked_solution(product, shift);
    }
    let ez = pow2_exponent(z);
    let eb = pow2_exponent(b);
    checked_solution(
        scale_by_pow2_exp(z, -ez) * scale_by_pow2_exp(b, -eb),
        shift + ez + eb,
    )
}

/// Reusable symmetric sparse selected inverse $A^{-1}$ restricted to the filled Cholesky
/// sparsity pattern $\operatorname{pattern}(P^\top (L + L^\top) P)$ in original coordinates.
///
/// Stores both upper and lower triangles in canonical CSC layout (`col_ptr`, strictly increasing
/// `row_idx`, and `values` of length `2 * nnz(L) - n`) with exact bitwise symmetry
/// `self.get(i, j) == self.get(j, i)`. Repeated updates via
/// [`SparseCholesky::selected_inverse_into`] overwrite `values` in place with **zero heap
/// allocations**.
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
    fn allocate_for_symbolic(symbolic: &SymbolicSparseCholesky) -> Result<Self> {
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
        let mut out = SparseSelInv::allocate_for_symbolic(&self.symbolic)?;
        let mut ws = Workspace::new();
        self.selected_inverse_into(&mut out, &mut ws)?;
        Ok(out)
    }

    /// Recompute exact entries of $A^{-1}$ on $\operatorname{pattern}(P^\top (L + L^\top) P)$ into
    /// a preallocated [`SparseSelInv`] using `ws`, performing **strictly zero heap allocations**
    /// once `ws` holds at least [`Self::selinv_workspace_bytes`] bytes.
    ///
    /// `out` is left completely unmodified if pattern validation fails or any entry overflows or
    /// underflows on binary scale restoration.
    ///
    /// # Errors
    ///
    /// Returns:
    /// - [`Error::InvalidInput`] if `self` was invalidated or `out` has an incompatible symbolic
    ///   factor or sparsity pattern,
    /// - [`Error::DimensionMismatch`] if `out.len() != self.len()`,
    /// - [`Error::AllocationFailed`] if `ws` must grow and allocation fails, or
    /// - [`Error::NumericalInstability`] if a Takahashi recursion or unscaled inverse entry
    ///   overflows or underflows.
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

        // Validate and stage all restored entries before mutating `out.values`.
        let (restored, _) = rest.try_alloc::<f64>(nnz_l)?;
        if !self.scaled {
            for (dst, &z) in restored.iter_mut().zip(z_values.iter()) {
                *dst = if z == 0.0 { 0.0 } else { z };
            }
        } else {
            for lo in 0..n {
                let u_lo = sym.perm[lo];
                let e_lo = self.exp_at(u_lo);
                let base = sym.l_col_ptr[lo];
                let d_val = checked_solution(z_values[base], 2 * e_lo)?;
                restored[base] = if d_val == 0.0 { 0.0 } else { d_val };

                let r_start = sym.row_starts[lo];
                let len = sym.l_col_ptr[lo + 1] - base;
                for (off, &hi) in sym.l_row_idx[r_start + 1..r_start + len].iter().enumerate() {
                    let u_hi = sym.perm[hi as usize];
                    let idx = base + 1 + off;
                    let v = checked_solution(z_values[idx], e_lo + self.exp_at(u_hi))?;
                    restored[idx] = if v == 0.0 { 0.0 } else { v };
                }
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

        let (staged, _) = rest.try_alloc::<f64>(n)?;
        for (k, slot) in staged.iter_mut().enumerate() {
            let z_kk = z_values[sym.l_col_ptr[k]];
            let orig = sym.perm[k];
            *slot = if self.scaled {
                checked_solution(z_kk, 2 * self.exp_at(orig))?
            } else {
                z_kk
            };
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
                acc_b[k] = selinv_fma(z_bb, l_b[k], acc_b[k])?;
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
                        acc_b[k] = selinv_fma(z_ab, l_tails[k][a], acc_b[k])?;
                        ya[k] = selinv_fma(z_ab, l_b[k], ya[k])?;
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
                            acc_b[k] = selinv_fma(z_ab, l_tails[k][a], acc_b[k])?;
                            ya[k] = selinv_fma(z_ab, l_b[k], ya[k])?;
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
                            acc_b[k] = selinv_fma(z_ab, l_tails[k][a], acc_b[k])?;
                            ya[k] = selinv_fma(z_ab, l_b[k], ya[k])?;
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
            if !inv_diag.is_finite() {
                return Err(Error::NumericalInstability {
                    detail: format!(
                        "sparse Takahashi reciprocal pivot overflowed at column {}",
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
                    acc = selinv_fma(l_mk, z_rm, acc)?;
                }
                let z_rk = -acc * inv_diag;
                if !z_rk.is_finite() || (z_rk == 0.0 && acc != 0.0) {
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
                    acc = selinv_fma(z_panel[tail_p_start + a], l_tails[k][a], acc)?;
                }
                for m in (k + 1)..W {
                    let l_mk = l_cols[k][m - k];
                    let z_pm = if p >= m {
                        z_panel[rel_starts[m] + (p - m)]
                    } else {
                        z_panel[rel_starts[p] + (m - p)]
                    };
                    acc = selinv_fma(l_mk, z_pm, acc)?;
                }
                let z_pk = -acc * inv_diag;
                if !z_pk.is_finite() || (z_pk == 0.0 && acc != 0.0) {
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
                diag_acc = selinv_fma(l_mk, z_mk, diag_acc)?;
            }
            for a in 0..d {
                diag_acc = selinv_fma(z_panel[tail_k_start + a], l_tails[k][a], diag_acc)?;
            }
            let z_kk = (inv_diag - diag_acc) * inv_diag;
            if !z_kk.is_finite() {
                return Err(Error::NumericalInstability {
                    detail: format!(
                        "sparse Takahashi recursion produced non-finite diagonal Z[{0}, {0}]",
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
///
/// # Errors
///
/// Returns:
/// - [`Error::InvalidInput`] if `factor` was invalidated or `b` contains a lower-triangle entry
///   (`row >= col`) outside $\operatorname{pattern}(P^\top (L + L^\top) P)$,
/// - [`Error::DimensionMismatch`] if `b` is not `n × n` matching `factor.len()`,
/// - [`Error::AllocationFailed`] if `ws` must grow and allocation fails, or
/// - [`Error::NumericalInstability`] if a Takahashi recursion or trace term overflows/underflows.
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
            let shift = if u == v {
                2 * ev
            } else {
                1 + ev + factor.exp_at(u)
            };
            let term = trace_term(z_val, b_val, shift)?;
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
    use super::{sparse_spd_trace_ainv_b, sparse_spd_trace_ainv_b_with_workspace};
    use crate::cholesky::SparseCholesky;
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
        use crate::cholesky::SymbolicSparseCholesky;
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
}
