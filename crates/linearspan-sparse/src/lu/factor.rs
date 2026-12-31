//! Left-looking Gilbert–Peierls numeric sparse $L U$ factorization with
//! Eisenstat–Liu symmetric structural pruning, threshold partial pivoting,
//! exact binary Ruiz equilibration, and compensated log-determinant evaluation.

use linearspan_blas::blas1::with_fma;
use linearspan_core::norm::{pow2_exponent, scale_by_pow2_exp};
use linearspan_core::{Error, ExactAccumulator, Result, Workspace, two_prod};

use crate::csc::CscView;
use crate::equilibration::needs_scaling;
use crate::validate_finite_slice;

use super::SparseLu;
use super::symbolic::perm_cycle_parity_u32;

const UNPIVOTED: u32 = u32::MAX;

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
fn lu_checked_scale(v: f64, r_exp: i32, c_exp: i32) -> Result<f64> {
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

        if n == 0 {
            self.scaled = false;
            self.log_abs_det = 0.0;
            self.det_sign = 1;
            self.valid = true;
            return Ok(());
        }

        // Open workspace scope and check out all 11 slices BEFORE mutating `self` so an
        // allocation failure leaves any prior valid factorization untouched.
        let req = self.symbolic.factor_workspace_bytes()?;
        let frame = ws.try_scope(req)?;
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

        // Upfront validation and workspace checkout succeeded; numeric elimination begins now.
        self.valid = false;
        self.log_abs_det = f64::NAN;
        self.det_sign = 0;

        let sym = self.symbolic.inner.clone();
        let a_values = a.values();
        let extreme = needs_scaling(a_values);
        if extreme {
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

        pinv.fill(UNPIVOTED);
        self.l_row_idx.clear();
        self.l_values.clear();
        self.l_col_ptr[0] = 0;
        self.u_row_idx.clear();
        self.u_values.clear();
        self.u_col_ptr[0] = 0;

        let scaled = self.scaled;
        let col_perm = &sym.col_perm;
        let a_col_ptr = &sym.a_col_ptr;
        let a_row_idx = &sym.a_row_idx;
        let l_col_ptr = &mut self.l_col_ptr;
        let l_row_idx = &mut self.l_row_idx;
        let l_values = &mut self.l_values;
        let u_col_ptr = &mut self.u_col_ptr;
        let u_row_idx = &mut self.u_row_idx;
        let u_values = &mut self.u_values;
        let u_diag = &mut self.u_diag;
        let row_perm = &mut self.row_perm;
        let row_exps = &self.row_exps;
        let col_exps = &self.col_exps;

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

                    // 1. Scatter A[:, col_perm[k]] into dense workspace `x` and collect
                    //    topological reach via iterative DFS over pruned L columns.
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
                            dfs_cursor[0] = l_col_ptr[j as usize] as u32;
                            let mut top = 1_usize;
                            while top > 0 {
                                let curr = dfs_stack[top - 1] as usize;
                                let mut p_cur = dfs_cursor[top - 1] as usize;
                                let p_end = l_prune_end[curr];
                                let mut pushed = false;
                                while p_cur < p_end {
                                    let r_sub = l_row_idx[p_cur] as usize;
                                    p_cur += 1;
                                    let nxt = pinv[r_sub];
                                    if nxt != UNPIVOTED && col_mark[nxt as usize] != stamp {
                                        dfs_cursor[top - 1] = p_cur as u32;
                                        col_mark[nxt as usize] = stamp;
                                        dfs_stack[top] = nxt;
                                        dfs_cursor[top] = l_col_ptr[nxt as usize] as u32;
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
                                detail: format!(
                                    "SparseLu produced non-finite U entry at ({j}, {k})"
                                ),
                            });
                        }
                        u_row_idx.push(j_u32);
                        u_values.push(u_jk);

                        if u_jk != 0.0 {
                            let lj_start = l_col_ptr[j];
                            let lj_end = l_col_ptr[j + 1];
                            for (&ri_u32, &lij) in l_row_idx[lj_start..lj_end]
                                .iter()
                                .zip(&l_values[lj_start..lj_end])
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

                    // 3. Threshold partial pivoting with diagonal preference (`orig_col`)
                    //    and deterministic tie-breaking by smallest original row index.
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

                    // 4. Scale and store strict lower column L[:, k].
                    let l_add = n_lower.saturating_sub(1);
                    reserve_amortized(l_row_idx, l_add)?;
                    reserve_amortized(l_values, l_add)?;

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
                        l_row_idx.push(r_u32);
                        l_values.push(l_ik);
                    }
                    let lk_end = l_values.len();
                    if lk_end > u32::MAX as usize {
                        return Err(Error::NumericalInstability {
                            detail: "SparseLu L factor nonzero count exceeded u32::MAX".to_owned(),
                        });
                    }
                    l_col_ptr[k + 1] = lk_end;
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
                        let lj_start = l_col_ptr[j];
                        let lj_end = l_col_ptr[j + 1];
                        if l_prune_end[j] == lj_end
                            && l_row_idx[lj_start..lj_end].contains(&piv_u32)
                        {
                            let mut write_p = lj_start;
                            for lp in lj_start..lj_end {
                                if pinv[l_row_idx[lp] as usize] != UNPIVOTED {
                                    if lp != write_p {
                                        l_row_idx.swap(write_p, lp);
                                        l_values.swap(write_p, lp);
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

        // Post-elimination global numerical singularity guard.
        let mut max_diag = 0.0_f64;
        let mut min_diag = f64::INFINITY;
        for (i, &d) in self.u_diag[..n].iter().enumerate() {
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

        // Remap L off-diagonal rows from original coordinates into permuted pivot coordinates.
        for r in &mut self.l_row_idx {
            *r = pinv[*r as usize];
        }

        // Compute exact cycle-parity sign and compensated natural log-determinant.
        let row_parity = perm_cycle_parity_u32(&self.row_perm, dfs_stack);
        let mut sign: i8 = row_parity * sym.col_parity;
        let mut acc = ExactAccumulator::new();
        for &d in &self.u_diag[..n] {
            if d < 0.0 {
                sign = -sign;
            }
            acc.add(d.abs().ln());
        }
        if self.scaled {
            let mut exp_sum: i64 = 0;
            for (&re, &ce) in self.row_exps[..n].iter().zip(&self.col_exps[..n]) {
                exp_sum += i64::from(re) + i64::from(ce);
            }
            let (hi, lo) = two_prod(-(exp_sum as f64), core::f64::consts::LN_2);
            acc.add(hi);
            acc.add(lo);
        }

        self.log_abs_det = acc.try_finalize()?;
        self.det_sign = sign;
        self.valid = true;
        Ok(())
    }
}
