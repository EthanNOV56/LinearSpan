//! Numeric sparse $L U$ factorization dispatcher (`refactor_into`) with supernodal
//! left-looking panel BLAS-3 elimination, 1-column simplicial Gilbert–Peierls fallback,
//! exact binary Ruiz equilibration, global singularity certification, $O(\text{sup\_rows})$
//! row remapping, and exact-compensated log-determinant computation.

use linearspan_blas::blas1::with_fma;
use linearspan_core::norm::{pow2_exponent, scale_by_pow2_exp};
use linearspan_core::{Error, ExactAccumulator, Result, Workspace, WorkspaceFrame, two_prod};

use crate::csc::CscView;
use crate::equilibration::needs_scaling;
use crate::validate_finite_slice;

use super::SparseLu;
use super::panel::{MAX_SUP_W, PANEL_W, factor_supernodal_panel};
use super::symbolic::{SymbolicLuInner, perm_cycle_parity_u32};

pub(crate) const UNPIVOTED: u32 = u32::MAX;

/// Mutable view over the persistent supernodal factor buffers owned by [`SparseLu`].
pub(crate) struct SupernodalFactorMut<'a> {
    pub(crate) sup_col_ptr: &'a mut [usize],
    pub(crate) sup_row_ptr: &'a mut [usize],
    pub(crate) l_sup_row_idx: &'a mut Vec<u32>,
    pub(crate) sup_val_ptr: &'a mut [usize],
    pub(crate) l_sup_vals: &'a mut Vec<f64>,
    pub(crate) u_col_ptr: &'a mut [usize],
    pub(crate) u_row_idx: &'a mut Vec<u32>,
    pub(crate) u_values: &'a mut Vec<f64>,
    pub(crate) u_diag: &'a mut [f64],
    pub(crate) row_perm: &'a mut [usize],
    pub(crate) scaled: bool,
    pub(crate) row_exps: &'a [i32],
    pub(crate) col_exps: &'a [i32],
}

/// All 64B-aligned workspace slices checked out once per `refactor_into` for the supernodal engine.
pub(crate) struct SupernodalScratch<'a> {
    pub(crate) panel_x_raw: &'a mut [f64],
    pub(crate) gemm_buf: &'a mut [f64],
    pub(crate) panel_ul_vals: &'a mut [f64],
    pub(crate) u_seg_buf: &'a mut [f64],
    pub(crate) panel_ul_rows: &'a mut [u32],
    pub(crate) sup_prune_end: &'a mut [usize],
    pub(crate) pinv: &'a mut [u32],
    pub(crate) col_to_sup: &'a mut [u32],
    pub(crate) row_to_slot: &'a mut [u32],
    pub(crate) panel_rows: &'a mut [u32],
    pub(crate) slot_nz_mask: &'a mut [u32],
    pub(crate) sup_col_mask: &'a mut [u32],
    pub(crate) sup_touched: &'a mut [u32],
    pub(crate) panel_reach: &'a mut [u32],
    pub(crate) dfs_stack: &'a mut [u32],
    pub(crate) dfs_cursor: &'a mut [u32],
    pub(crate) sup_row_pos: &'a mut [u32],
    pub(crate) union_rows_scratch: &'a mut [u32],
    pub(crate) cand_slots: &'a mut [u32],
    pub(crate) sup_flags: &'a mut [u8],
    pub(crate) blas_frame: WorkspaceFrame<'a>,
}

/// Validate threshold partial-pivoting parameter $\tau \in (0, 1]$.
#[inline]
pub(crate) fn validate_pivot_tol(pivot_tol: f64) -> Result<()> {
    if !pivot_tol.is_finite() || pivot_tol <= 0.0 || pivot_tol > 1.0 {
        return Err(Error::InvalidInput {
            detail: format!("SparseLu pivot_tol must be finite and in (0.0, 1.0], got {pivot_tol}"),
        });
    }
    Ok(())
}

/// Amortized fallible reservation for dynamic $L$ and $U$ factor buffers.
#[inline]
pub(crate) fn reserve_amortized<T>(buf: &mut Vec<T>, additional: usize) -> Result<()> {
    if additional == 0 {
        return Ok(());
    }
    buf.try_reserve(additional)
        .map_err(|_| Error::AllocationFailed {
            bytes: buf
                .len()
                .saturating_add(additional)
                .saturating_mul(size_of::<T>()),
            align: align_of::<T>(),
        })
}

/// Reversible power-of-two entry scaling $2^{r_i + c_j} v$ rejecting overflow or bit loss.
#[inline]
pub(crate) fn lu_checked_scale(v: f64, r_exp: i32, c_exp: i32) -> Result<f64> {
    if v == 0.0 {
        return Ok(0.0);
    }
    let shift = i64::from(r_exp) + i64::from(c_exp);
    if !(-2098..=2098).contains(&shift) {
        return Err(Error::NumericalInstability {
            detail: "sparse LU equilibration shift exceeded binary64 exponent span".to_owned(),
        });
    }
    let s32 = shift as i32;
    let scaled = scale_by_pow2_exp(v, s32);
    if !scaled.is_finite()
        || (s32 < 0 && scaled.abs() <= f64::MIN_POSITIVE && scale_by_pow2_exp(scaled, -s32) != v)
    {
        return Err(Error::NumericalInstability {
            detail: "sparse LU input cannot be scaled without losing bits".to_owned(),
        });
    }
    Ok(scaled)
}

/// Two-pass pure-`i32` binary Ruiz equilibration computing $D_r = \operatorname{diag}(2^{r_i})$
/// and $D_c = \operatorname{diag}(2^{c_j})$ in original matrix coordinates.
#[cold]
#[inline(never)]
fn compute_binary_equilibration(
    n: usize,
    a_col_ptr: &[usize],
    a_row_idx: &[u32],
    a_values: &[f64],
    row_exps: &mut [i32],
    col_exps: &mut [i32],
) -> Result<()> {
    validate_finite_slice(a_values, "values")?;

    // Pass 1: Row maximum binary exponents across all nonzero entries.
    row_exps[..n].fill(i32::MIN);
    for col in 0..n {
        let start = a_col_ptr[col];
        let end = a_col_ptr[col + 1];
        for (&r_u32, &val) in a_row_idx[start..end].iter().zip(&a_values[start..end]) {
            if val != 0.0 {
                let r = r_u32 as usize;
                row_exps[r] = row_exps[r].max(pow2_exponent(val));
            }
        }
    }
    for (i, slot) in row_exps[..n].iter_mut().enumerate() {
        if *slot == i32::MIN {
            return Err(Error::SingularMatrix {
                detail: format!("SparseLu: row {i} is identically zero"),
            });
        }
        *slot = -*slot;
    }

    // Pass 2: Column maximum binary exponents after virtual row scaling.
    for (j, slot) in col_exps[..n].iter_mut().enumerate() {
        let start = a_col_ptr[j];
        let end = a_col_ptr[j + 1];
        let mut max_e = i32::MIN;
        for (&r_u32, &val) in a_row_idx[start..end].iter().zip(&a_values[start..end]) {
            if val != 0.0 {
                let eff = pow2_exponent(val).saturating_add(row_exps[r_u32 as usize]);
                max_e = max_e.max(eff);
            }
        }
        if max_e == i32::MIN {
            return Err(Error::SingularMatrix {
                detail: format!("SparseLu: column {j} is identically zero"),
            });
        }
        *slot = -max_e;
    }

    Ok(())
}

/// 1-column left-looking Gilbert–Peierls simplicial fallback for tiny (`n < 32`) or
/// strictly low-degree (`nnz <= 3n`, `max_deg <= 3`) matrices, populating the exact same
/// unified supernodal layout (`n_sup = n`, width-1 supernodes).
#[cold]
#[inline(never)]
#[allow(
    clippy::too_many_arguments,
    reason = "outlined cold simplicial fallback borrows workspace slices checked out upfront"
)]
fn factor_simplicial(
    sym: &SymbolicLuInner,
    a_values: &[f64],
    pivot_tol: f64,
    lu: &mut SparseLu,
    x: &mut [f64],
    l_prune_end: &mut [usize],
    pinv: &mut [u32],
    col_mark: &mut [u32],
    row_mark: &mut [u32],
    dfs_stack: &mut [u32],
    dfs_cursor: &mut [u32],
    reach: &mut [u32],
    lower_rows: &mut [u32],
) -> Result<(usize, usize, usize)> {
    let n = sym.n;
    pinv.fill(UNPIVOTED);
    lu.l_sup_row_idx.clear();
    lu.l_sup_vals.clear();
    lu.sup_col_ptr[0] = 0;
    lu.sup_row_ptr[0] = 0;
    lu.sup_val_ptr[0] = 0;
    lu.u_row_idx.clear();
    lu.u_values.clear();
    lu.u_col_ptr[0] = 0;

    let scaled = lu.scaled;
    let col_perm = &sym.col_perm;
    let a_col_ptr = &sym.a_col_ptr;
    let a_row_idx = &sym.a_row_idx;
    let sup_col_ptr = &mut lu.sup_col_ptr;
    let sup_row_ptr = &mut lu.sup_row_ptr;
    let sup_val_ptr = &mut lu.sup_val_ptr;
    let l_sup_row_idx = &mut lu.l_sup_row_idx;
    let l_sup_vals = &mut lu.l_sup_vals;
    let u_col_ptr = &mut lu.u_col_ptr;
    let u_row_idx = &mut lu.u_row_idx;
    let u_values = &mut lu.u_values;
    let u_diag = &mut lu.u_diag;
    let row_perm = &mut lu.row_perm;
    let row_exps = &lu.row_exps;
    let col_exps = &lu.col_exps;

    with_fma(
        #[inline(always)]
        || -> Result<()> {
            for k in 0..n {
                let stamp = (k + 1) as u32;
                let orig_col = col_perm[k];
                let c_start = a_col_ptr[orig_col];
                let c_end = a_col_ptr[orig_col + 1];
                let ce = if scaled { col_exps[orig_col] } else { 0 };

                let mut reach_len = 0_usize;
                let mut n_lower = 0_usize;

                // 1. Scatter A[:, col_perm[k]] into dense `x` and collect topological reach.
                for (&orig_r_u32, &raw_v) in a_row_idx[c_start..c_end]
                    .iter()
                    .zip(&a_values[c_start..c_end])
                {
                    let orig_r = orig_r_u32 as usize;
                    let val = if scaled {
                        lu_checked_scale(raw_v, row_exps[orig_r], ce)?
                    } else {
                        raw_v
                    };
                    x[orig_r] = val;

                    let j = pinv[orig_r];
                    if j == UNPIVOTED {
                        row_mark[orig_r] = stamp;
                        lower_rows[n_lower] = orig_r_u32;
                        n_lower += 1;
                    } else if col_mark[j as usize] != stamp {
                        col_mark[j as usize] = stamp;
                        dfs_stack[0] = j;
                        dfs_cursor[0] = (sup_row_ptr[j as usize] + 1) as u32;
                        let mut top = 1_usize;
                        while top > 0 {
                            let curr = dfs_stack[top - 1] as usize;
                            let mut p_cur = dfs_cursor[top - 1] as usize;
                            let p_end = l_prune_end[curr];
                            let mut pushed = false;
                            while p_cur < p_end {
                                let r_sub = l_sup_row_idx[p_cur] as usize;
                                p_cur += 1;
                                let nxt = pinv[r_sub];
                                if nxt != UNPIVOTED && col_mark[nxt as usize] != stamp {
                                    dfs_cursor[top - 1] = p_cur as u32;
                                    col_mark[nxt as usize] = stamp;
                                    dfs_stack[top] = nxt;
                                    dfs_cursor[top] = (sup_row_ptr[nxt as usize] + 1) as u32;
                                    top += 1;
                                    pushed = true;
                                    break;
                                }
                            }
                            if !pushed {
                                top -= 1;
                                reach[reach_len] = curr as u32;
                                reach_len += 1;
                            }
                        }
                    }
                }

                // 2. Left-looking triangular solve & Schur update in topological order.
                reserve_amortized(u_row_idx, reach_len)?;
                reserve_amortized(u_values, reach_len)?;

                for &j_u32 in reach[..reach_len].iter().rev() {
                    let j = j_u32 as usize;
                    let piv_r_j = row_perm[j];
                    let u_jk = x[piv_r_j];
                    x[piv_r_j] = 0.0;
                    if !u_jk.is_finite() {
                        return Err(Error::NumericalInstability {
                            detail: format!("SparseLu produced non-finite U entry at ({j}, {k})"),
                        });
                    }
                    if u_jk != 0.0 {
                        u_row_idx.push(j_u32);
                        u_values.push(u_jk);

                        let lj_start = sup_row_ptr[j] + 1;
                        let lj_end = sup_row_ptr[j + 1];
                        for (&ri_u32, &lij) in l_sup_row_idx[lj_start..lj_end]
                            .iter()
                            .zip(&l_sup_vals[lj_start..lj_end])
                        {
                            let ri = ri_u32 as usize;
                            x[ri] = (-lij).mul_add(u_jk, x[ri]);
                            if pinv[ri] == UNPIVOTED && row_mark[ri] != stamp {
                                row_mark[ri] = stamp;
                                lower_rows[n_lower] = ri_u32;
                                n_lower += 1;
                            }
                        }
                    }
                }
                let uk_start = u_col_ptr[k];
                let uk_end = u_values.len();
                u_col_ptr[k + 1] = uk_end;

                // 3. Threshold partial pivoting with diagonal preference (`orig_col`).
                let mut max_abs = 0.0_f64;
                let mut best_row = usize::MAX;
                for &r_u32 in &lower_rows[..n_lower] {
                    let r = r_u32 as usize;
                    let val = x[r];
                    if !val.is_finite() {
                        return Err(Error::NumericalInstability {
                            detail: format!(
                                "SparseLu candidate pivot overflowed at column {k}, row {r}"
                            ),
                        });
                    }
                    let a_val = val.abs();
                    if a_val > max_abs || (a_val == max_abs && a_val > 0.0 && r < best_row) {
                        max_abs = a_val;
                        best_row = r;
                    }
                }
                if max_abs == 0.0 || best_row == usize::MAX {
                    return Err(Error::SingularMatrix {
                        detail: format!(
                            "SparseLu encountered exact zero pivot at step {k} (column {orig_col})"
                        ),
                    });
                }

                let piv_row = if pinv[orig_col] == UNPIVOTED && row_mark[orig_col] == stamp {
                    let diag_abs = x[orig_col].abs();
                    let meets_thresh = if max_abs >= f64::MIN_POSITIVE {
                        diag_abs >= pivot_tol * max_abs
                    } else {
                        const UP64: f64 = f64::from_bits((1023_u64 + 64) << 52);
                        (diag_abs * UP64) >= pivot_tol * (max_abs * UP64)
                    };
                    if diag_abs > 0.0 && meets_thresh {
                        orig_col
                    } else {
                        best_row
                    }
                } else {
                    best_row
                };

                let u_kk = x[piv_row];
                x[piv_row] = 0.0;
                u_diag[k] = u_kk;
                pinv[piv_row] = k as u32;
                row_perm[k] = piv_row;

                // 4. Store width-1 supernode column `k`: `[u_kk, L[:, k]]`.
                reserve_amortized(l_sup_row_idx, n_lower)?;
                reserve_amortized(l_sup_vals, n_lower)?;
                l_sup_row_idx.push(piv_row as u32);
                l_sup_vals.push(u_kk);

                const RECIP_MIN: f64 = 1.0e-288;
                const RECIP_MAX: f64 = 1.0e288;
                let recip = if (RECIP_MIN..=RECIP_MAX).contains(&u_kk.abs()) {
                    Some(1.0 / u_kk)
                } else {
                    None
                };

                for &r_u32 in &lower_rows[..n_lower] {
                    let r = r_u32 as usize;
                    if r == piv_row {
                        continue;
                    }
                    let xr = x[r];
                    x[r] = 0.0;
                    let l_ik = match recip {
                        Some(inv) => xr * inv,
                        None => xr / u_kk,
                    };
                    if !l_ik.is_finite() {
                        return Err(Error::NumericalInstability {
                            detail: format!("SparseLu multiplier overflowed at ({r}, {k})"),
                        });
                    }
                    l_sup_row_idx.push(r_u32);
                    l_sup_vals.push(l_ik);
                }

                let lk_end = l_sup_row_idx.len();
                if lk_end > u32::MAX as usize {
                    return Err(Error::NumericalInstability {
                        detail: "SparseLu L factor nonzero count exceeded u32::MAX".to_owned(),
                    });
                }
                sup_col_ptr[k + 1] = k + 1;
                sup_row_ptr[k + 1] = lk_end;
                sup_val_ptr[k + 1] = l_sup_vals.len();
                l_prune_end[k] = lk_end;

                // 5. Eisenstat–Liu (1992) in-place symmetric structural pruning.
                let piv_u32 = piv_row as u32;
                for (&j_u32, &u_val) in u_row_idx[uk_start..uk_end]
                    .iter()
                    .zip(&u_values[uk_start..uk_end])
                {
                    if u_val == 0.0 {
                        continue;
                    }
                    let j = j_u32 as usize;
                    let lj_start = sup_row_ptr[j] + 1;
                    let lj_end = sup_row_ptr[j + 1];
                    if l_prune_end[j] == lj_end
                        && l_sup_row_idx[lj_start..lj_end].contains(&piv_u32)
                    {
                        let mut write_p = lj_start;
                        for lp in lj_start..lj_end {
                            if pinv[l_sup_row_idx[lp] as usize] != UNPIVOTED {
                                if lp != write_p {
                                    l_sup_row_idx.swap(write_p, lp);
                                    l_sup_vals.swap(write_p, lp);
                                }
                                write_p += 1;
                            }
                        }
                        l_prune_end[j] = write_p;
                    }
                }
            }
            Ok(())
        },
    )?;

    let nnz_l_total = lu.l_sup_vals.len();
    let nnz_u_total = n + lu.u_values.len();
    Ok((n, nnz_l_total, nnz_u_total))
}

/// Post-elimination global singularity guard, $O(\text{sup\_rows})$ `pinv` remapping,
/// exact cycle-parity `det_sign`, and `ExactAccumulator` `log_abs_det` finalization.
#[inline(never)]
fn finalize_factorization(
    sym: &SymbolicLuInner,
    counts: (usize, usize, usize),
    pinv: &[u32],
    parity_scratch: &mut [u32],
    lu: &mut SparseLu,
) -> Result<()> {
    let n = sym.n;
    let col_parity = sym.col_parity;
    let (n_sup, nnz_l_total, nnz_u_total) = counts;
    let mut max_diag = 0.0_f64;
    let mut min_diag = f64::INFINITY;
    for (i, &d) in lu.u_diag[..n].iter().enumerate() {
        let ad = d.abs();
        if !ad.is_finite() {
            return Err(Error::NumericalInstability {
                detail: format!("SparseLu produced non-finite diagonal pivot at index {i}"),
            });
        }
        max_diag = max_diag.max(ad);
        min_diag = min_diag.min(ad);
    }
    let singular_tol = (n as f64) * f64::EPSILON * max_diag;
    if max_diag == 0.0 || min_diag <= singular_tol {
        return Err(Error::SingularMatrix {
            detail: format!(
                "SparseLu pivot below singularity threshold (min |U_ii| = {min_diag:.3e}, max |U_ii| = {max_diag:.3e})"
            ),
        });
    }

    // Remap supernode row indices from original coordinates into permuted pivot coordinates.
    for r in &mut lu.l_sup_row_idx {
        *r = pinv[*r as usize];
    }

    // Compute exact cycle-parity sign and compensated natural log-determinant.
    let row_parity = perm_cycle_parity_u32(&lu.row_perm, parity_scratch);
    let mut sign: i8 = row_parity * col_parity;
    let mut acc = ExactAccumulator::new();
    for &d in &lu.u_diag[..n] {
        if d < 0.0 {
            sign = -sign;
        }
        acc.add(d.abs().ln());
    }
    if lu.scaled {
        let mut exp_sum: i64 = 0;
        for (&re, &ce) in lu.row_exps[..n].iter().zip(&lu.col_exps[..n]) {
            exp_sum += i64::from(re) + i64::from(ce);
        }
        let (hi, lo) = two_prod(-(exp_sum as f64), core::f64::consts::LN_2);
        acc.add(hi);
        acc.add(lo);
    }

    lu.n_sup = n_sup;
    lu.nnz_l_total = nnz_l_total;
    lu.nnz_u_total = nnz_u_total;
    lu.log_abs_det = acc.try_finalize()?;
    lu.det_sign = sign;
    lu.valid = true;
    Ok(())
}

impl SparseLu {
    /// Refactorize a new numeric [`CscView`] with the exact same CSC sparsity pattern as
    /// `self.symbolic()`, reusing `self`'s allocated $L$/$U$ buffers and `ws`.
    ///
    /// Performs **strictly `0` heap allocations** once `ws` holds at least
    /// [`super::SymbolicSparseLu::factor_workspace_bytes`] bytes and the new numeric fill does not
    /// exceed `self`'s existing $L$/$U$ buffer capacities (growing fallibly via `try_reserve`
    /// if a harder pivot sequence increases fill).
    ///
    /// **Fail-closed invalidation contract:**
    /// - Upfront argument/structural validation errors ([`Error::DimensionMismatch`], invalid
    ///   `pivot_tol`, sparsity-pattern mismatch [`Error::InvalidInput`], or `ws` growth
    ///   [`Error::AllocationFailed`]) return immediately **before mutating `self`**, preserving
    ///   the previous valid factorization intact.
    /// - Once numeric elimination begins, `self` is marked invalid until elimination and
    ///   singularity checks complete; if elimination fails (e.g. [`Error::SingularMatrix`] or
    ///   [`Error::NumericalInstability`]), all subsequent solve calls fail closed with
    ///   [`Error::InvalidInput`] until a later `refactor_into` succeeds.
    ///
    /// # Errors
    ///
    /// Returns:
    /// - [`Error::DimensionMismatch`] if `a.nrows() != self.dim()` or `a.ncols() != self.dim()`,
    /// - [`Error::InvalidInput`] if `pivot_tol` is not finite or not in `(0.0, 1.0]`, or if `a`'s
    ///   CSC sparsity pattern differs from `self.symbolic()`,
    /// - [`Error::AllocationFailed`] if `ws` or dynamic factor growth fails to allocate,
    /// - [`Error::SingularMatrix`] if `a` is structurally or numerically singular, or
    /// - [`Error::NumericalInstability`] if equilibration or elimination overflows.
    pub fn refactor_into(
        &mut self,
        a: CscView<'_, f64>,
        pivot_tol: f64,
        ws: &mut Workspace,
    ) -> Result<()> {
        let n = self.symbolic.inner.n;
        if a.nrows() != n {
            return Err(Error::DimensionMismatch {
                context: "SparseLu refactor_into matrix row count".to_owned(),
                expected: n,
                actual: a.nrows(),
            });
        }
        if a.ncols() != n {
            return Err(Error::DimensionMismatch {
                context: "SparseLu refactor_into matrix column count".to_owned(),
                expected: n,
                actual: a.ncols(),
            });
        }
        validate_pivot_tol(pivot_tol)?;
        self.symbolic.matches_pattern(a)?;
        self.refactor_prevalidated(a.values(), pivot_tol, ws)
    }

    /// Execute numeric factorization assuming dimensions, `pivot_tol`, and CSC sparsity pattern
    /// have already been validated against `self.symbolic`.
    pub(crate) fn refactor_prevalidated(
        &mut self,
        a_values: &[f64],
        pivot_tol: f64,
        ws: &mut Workspace,
    ) -> Result<()> {
        let n = self.symbolic.inner.n;
        if n == 0 {
            self.n_sup = 0;
            self.sup_col_ptr[0] = 0;
            self.sup_row_ptr[0] = 0;
            self.sup_val_ptr[0] = 0;
            self.u_col_ptr[0] = 0;
            self.l_sup_row_idx.clear();
            self.l_sup_vals.clear();
            self.u_row_idx.clear();
            self.u_values.clear();
            self.nnz_l_total = 0;
            self.nnz_u_total = 0;
            self.scaled = false;
            self.log_abs_det = 0.0;
            self.det_sign = 1;
            self.valid = true;
            return Ok(());
        }

        let req = self.symbolic.factor_workspace_bytes()?;
        let frame = ws.try_scope(req)?;
        let sym = self.symbolic.inner.clone();

        if !sym.use_supernodal {
            // Check out all 11 simplicial slices BEFORE mutating `self`.
            let (x, frame) = frame.try_alloc_zeroed::<f64>(n)?;
            let (l_prune_end, frame) = frame.try_alloc::<usize>(n)?;
            let (pinv, frame) = frame.try_alloc::<u32>(n)?;
            let (col_mark, frame) = frame.try_alloc_zeroed::<u32>(n)?;
            let (row_mark, frame) = frame.try_alloc_zeroed::<u32>(n)?;
            let (dfs_stack, frame) = frame.try_alloc::<u32>(n)?;
            let (dfs_cursor, frame) = frame.try_alloc::<u32>(n)?;
            let (reach, frame) = frame.try_alloc::<u32>(n)?;
            let (lower_rows, frame) = frame.try_alloc::<u32>(n)?;
            let (temp_row_exps, frame) = frame.try_alloc::<i32>(n)?;
            let (temp_col_exps, _) = frame.try_alloc::<i32>(n)?;

            self.valid = false;
            self.log_abs_det = f64::NAN;
            self.det_sign = 0;

            if needs_scaling(a_values) {
                compute_binary_equilibration(
                    n,
                    &sym.a_col_ptr,
                    &sym.a_row_idx,
                    a_values,
                    temp_row_exps,
                    temp_col_exps,
                )?;
                self.scaled = true;
                self.row_exps.copy_from_slice(temp_row_exps);
                self.col_exps.copy_from_slice(temp_col_exps);
            } else {
                self.scaled = false;
            }

            let counts = factor_simplicial(
                &sym,
                a_values,
                pivot_tol,
                self,
                x,
                l_prune_end,
                pinv,
                col_mark,
                row_mark,
                dfs_stack,
                dfs_cursor,
                reach,
                lower_rows,
            )?;

            return finalize_factorization(&sym, counts, pinv, dfs_stack, self);
        }

        // Supernodal panel path: check out all 22 slices + remainder BLAS frame BEFORE mutating `self`.
        let wn = n * PANEL_W;
        let (panel_x_raw, frame) = frame.try_alloc::<f64>(wn)?;
        let (gemm_buf, frame) = frame.try_alloc::<f64>(wn)?;
        let (panel_ul_vals, frame) = frame.try_alloc::<f64>(wn)?;
        let (u_seg_buf, frame) = frame.try_alloc::<f64>(MAX_SUP_W * PANEL_W)?;
        let (panel_ul_rows, frame) = frame.try_alloc::<u32>(wn)?;
        let (sup_prune_end, frame) = frame.try_alloc::<usize>(n)?;
        let (pinv, frame) = frame.try_alloc::<u32>(n)?;
        let (col_to_sup, frame) = frame.try_alloc::<u32>(n)?;
        let (row_to_slot, frame) = frame.try_alloc::<u32>(n)?;
        let (panel_rows, frame) = frame.try_alloc::<u32>(n)?;
        let (slot_nz_mask, frame) = frame.try_alloc::<u32>(n)?;
        let (sup_col_mask, frame) = frame.try_alloc_zeroed::<u32>(n)?;
        let (sup_touched, frame) = frame.try_alloc::<u32>(n)?;
        let (panel_reach, frame) = frame.try_alloc::<u32>(n)?;
        let (dfs_stack, frame) = frame.try_alloc::<u32>(n)?;
        let (dfs_cursor, frame) = frame.try_alloc::<u32>(n)?;
        let (sup_row_pos, frame) = frame.try_alloc::<u32>(n)?;
        let (union_rows_scratch, frame) = frame.try_alloc::<u32>(n)?;
        let (cand_slots, frame) = frame.try_alloc::<u32>(n)?;
        let (temp_row_exps, frame) = frame.try_alloc::<i32>(n)?;
        let (temp_col_exps, frame) = frame.try_alloc::<i32>(n)?;
        let (sup_flags, blas_frame) = frame.try_alloc::<u8>(n)?;

        let was_valid_unscaled = self.valid && !self.scaled && self.n_sup > 0;
        self.valid = false;
        self.log_abs_det = f64::NAN;
        self.det_sign = 0;

        if needs_scaling(a_values) {
            compute_binary_equilibration(
                n,
                &sym.a_col_ptr,
                &sym.a_row_idx,
                a_values,
                temp_row_exps,
                temp_col_exps,
            )?;
            self.scaled = true;
            self.row_exps.copy_from_slice(temp_row_exps);
            self.col_exps.copy_from_slice(temp_col_exps);
        } else {
            self.scaled = false;
        }

        let mut sc = SupernodalScratch {
            panel_x_raw,
            gemm_buf,
            panel_ul_vals,
            u_seg_buf,
            panel_ul_rows,
            sup_prune_end,
            pinv,
            col_to_sup,
            row_to_slot,
            panel_rows,
            slot_nz_mask,
            sup_col_mask,
            sup_touched,
            panel_reach,
            dfs_stack,
            dfs_cursor,
            sup_row_pos,
            union_rows_scratch,
            cand_slots,
            sup_flags,
            blas_frame,
        };
        if was_valid_unscaled
            && !self.scaled
            && super::static_refactor::try_refactor_same_pivots(
                &sym, a_values, pivot_tol, self, &mut sc,
            )?
        {
            return Ok(());
        }
        let counts = {
            let mut fac = SupernodalFactorMut {
                sup_col_ptr: &mut self.sup_col_ptr,
                sup_row_ptr: &mut self.sup_row_ptr,
                l_sup_row_idx: &mut self.l_sup_row_idx,
                sup_val_ptr: &mut self.sup_val_ptr,
                l_sup_vals: &mut self.l_sup_vals,
                u_col_ptr: &mut self.u_col_ptr,
                u_row_idx: &mut self.u_row_idx,
                u_values: &mut self.u_values,
                u_diag: &mut self.u_diag,
                row_perm: &mut self.row_perm,
                scaled: self.scaled,
                row_exps: &self.row_exps,
                col_exps: &self.col_exps,
            };
            factor_supernodal_panel(&sym, a_values, pivot_tol, &mut fac, &mut sc)?
        };

        finalize_factorization(&sym, counts, sc.pinv, sc.dfs_stack, self)
    }
}
