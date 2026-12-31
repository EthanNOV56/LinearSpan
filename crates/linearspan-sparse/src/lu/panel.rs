//! Supernodal left-looking panel sparse $L U$ factorization driver with
//! SoA 32-column L1d-resident panel accumulators, branchless within-panel
//! candidate compaction, 4-column SoA Schur updates, single-pass speculative
//! relaxed supernode amalgamation, and targeted Eisenstat–Liu pruning.

use linearspan_blas::blas1::with_fma;
use linearspan_core::{Error, Result};

use super::factor::{
    SupernodalFactorMut, SupernodalScratch, UNPIVOTED, lu_checked_scale, reserve_amortized,
};
use super::panel_bmod::{FULL_LAST_COL_FLAG, ORDINARY_L21_FLAG, is_ordinary_gemm, panel_bmod_fma};
use super::symbolic::{NONE32, SymbolicLuInner};

/// Panel width `W = 32` columns (full 32-bit `u32` reachability bitmask; 4 × 64B cache lines).
pub(crate) const PANEL_W: usize = 32;

/// Maximum supernode width `64` columns (matches `linearspan_blas` `KC = MC = NC = 64`).
pub(crate) const MAX_SUP_W: usize = 64;

const OFF_TAG: u32 = 1;
const PIV_TAG: u32 = 2;

/// Running panel state and cumulative supernode counters across panels.
struct PanelState {
    n_sup: usize,
    nnz_l_total: usize,
    in_sup_u_strict_nnz: usize,
    last_sup_true_nnz: usize,
    panel_u_len: [usize; PANEL_W],
    staged_l_len: [usize; PANEL_W],
}

/// Compact view over the SoA L1d-resident slot-packed panel accumulator (`panel_x_raw[jj * n + slot]`).
pub(super) struct PanelSlots<'a> {
    pub(super) row_to_slot: &'a mut [u32],
    pub(super) panel_rows: &'a mut [u32],
    pub(super) slot_nz_mask: &'a mut [u32],
    pub(super) panel_x_raw: &'a mut [f64],
    pub(super) col_init_len: [usize; PANEL_W],
    pub(super) n_slots: usize,
}

impl PanelSlots<'_> {
    /// Allocate or look up a compact panel row slot in $O(1)$ without touching `panel_x_raw`.
    #[inline(always)]
    pub(super) fn ensure_slot(&mut self, orig_r: usize) -> usize {
        let existing = self.row_to_slot[orig_r];
        if existing != NONE32 {
            return existing as usize;
        }
        let slot = self.n_slots;
        self.row_to_slot[orig_r] = slot as u32;
        self.panel_rows[slot] = orig_r as u32;
        self.slot_nz_mask[slot] = 0;
        self.n_slots = slot + 1;
        slot
    }
}

/// Incrementally zero-initialize column `jj` of `panel_x_raw` up to `target_slots` and return its slice.
#[inline(always)]
pub(super) fn ensure_col_init<'a>(
    panel_x_raw: &'a mut [f64],
    col_init_len: &mut [usize; PANEL_W],
    n: usize,
    jj: usize,
    target_slots: usize,
) -> &'a mut [f64] {
    let prev = col_init_len[jj];
    let base = jj * n;
    if prev < target_slots {
        panel_x_raw[base + prev..base + target_slots].fill(0.0);
        col_init_len[jj] = target_slots;
    }
    &mut panel_x_raw[base..base + target_slots]
}

/// Disjointly borrow 2 strictly increasing columns `c0 < c1` of SoA `panel_x_raw` (`0..len`).
#[inline(always)]
pub(super) fn borrow_2_cols_mut(
    panel_x_raw: &mut [f64],
    n: usize,
    len: usize,
    c0: usize,
    c1: usize,
) -> (&mut [f64], &mut [f64]) {
    debug_assert!(c0 < c1);
    let (left, right) = panel_x_raw.split_at_mut(c1 * n);
    (&mut left[c0 * n..c0 * n + len], &mut right[..len])
}

/// Disjointly borrow 4 strictly increasing columns `c0 < c1 < c2 < c3` of SoA `panel_x_raw` (`0..len`).
#[inline(always)]
fn borrow_4_cols_mut(
    panel_x_raw: &mut [f64],
    n: usize,
    len: usize,
    cols: [usize; 4],
) -> (&mut [f64], &mut [f64], &mut [f64], &mut [f64]) {
    let [c0, c1, c2, c3] = cols;
    debug_assert!(c0 < c1 && c1 < c2 && c2 < c3);
    let (left2, right3) = panel_x_raw.split_at_mut(c3 * n);
    let (left1, mid2) = left2.split_at_mut(c2 * n);
    let (low0, mid1) = left1.split_at_mut(c1 * n);
    (
        &mut low0[c0 * n..c0 * n + len],
        &mut mid1[..len],
        &mut mid2[..len],
        &mut right3[..len],
    )
}

/// Portable cache/register zero-padding relaxation rule for dynamic supernode amalgamation.
#[inline(always)]
const fn should_merge_relaxed(ns_new: usize, ms_union: usize, true_nnz_new: usize) -> bool {
    let diag_lower = ns_new * (ns_new - 1) / 2;
    let stored_lower = diag_lower.saturating_add(ns_new.saturating_mul(ms_union));
    if stored_lower <= true_nnz_new {
        return true;
    }
    let zeros = stored_lower - true_nnz_new;
    if ns_new <= 4 {
        zeros.saturating_mul(5) <= stored_lower.saturating_mul(2)
    } else if ns_new <= 8 {
        zeros.saturating_mul(4) <= stored_lower
    } else if ns_new <= 16 {
        zeros.saturating_mul(20) <= stored_lower.saturating_mul(3)
    } else {
        zeros.saturating_mul(10) <= stored_lower
    }
}

/// Stage 1: Scatter `A[:, col_perm[j0..j0 + w]]` into SoA `panel_x_raw` and run
/// multi-column supernode DFS over pruned `L` supernodes to obtain `(reach_len, n_touched)`.
#[inline(never)]
fn panel_scatter_and_dfs(
    j0: usize,
    w: usize,
    sym: &SymbolicLuInner,
    a_values: &[f64],
    slots: &mut PanelSlots<'_>,
    fac: &SupernodalFactorMut<'_>,
    sc: &mut SupernodalScratch<'_>,
) -> Result<(usize, usize)> {
    let n = sym.n;
    let mut reach_len = 0_usize;
    let mut n_touched = 0_usize;

    let sup_col_ptr = &*fac.sup_col_ptr;
    let sup_row_ptr = &*fac.sup_row_ptr;
    let l_sup_row_idx = fac.l_sup_row_idx.as_slice();

    for jj in 0..w {
        let bit = 1_u32 << jj;
        let orig_col = sym.col_perm[j0 + jj];
        let c_start = sym.a_col_ptr[orig_col];
        let c_end = sym.a_col_ptr[orig_col + 1];
        let ce = if fac.scaled {
            fac.col_exps[orig_col]
        } else {
            0
        };

        let _ = ensure_col_init(
            slots.panel_x_raw,
            &mut slots.col_init_len,
            n,
            jj,
            slots.n_slots,
        );
        let col_base = jj * n;

        for (&orig_r_u32, &raw_v) in sym.a_row_idx[c_start..c_end]
            .iter()
            .zip(&a_values[c_start..c_end])
        {
            let orig_r = orig_r_u32 as usize;
            let val = if fac.scaled {
                lu_checked_scale(raw_v, fac.row_exps[orig_r], ce)?
            } else {
                raw_v
            };
            let slot = slots.ensure_slot(orig_r);
            slots.panel_x_raw[col_base + slot] = val;
            slots.slot_nz_mask[slot] |= bit;

            let piv_j = sc.pinv[orig_r];
            if piv_j == UNPIVOTED {
                continue;
            }
            let s_root = sc.col_to_sup[piv_j as usize] as usize;
            if (sc.sup_col_mask[s_root] & bit) != 0 {
                continue;
            }
            if sc.sup_col_mask[s_root] == 0 {
                sc.sup_touched[n_touched] = s_root as u32;
                n_touched += 1;
            }
            sc.sup_col_mask[s_root] |= bit;
            sc.dfs_stack[0] = s_root as u32;
            let ns_root = sup_col_ptr[s_root + 1] - sup_col_ptr[s_root];
            sc.dfs_cursor[0] = (sup_row_ptr[s_root] + ns_root) as u32;
            let mut top = 1_usize;
            while top > 0 {
                let curr_s = sc.dfs_stack[top - 1] as usize;
                let mut p_cur = sc.dfs_cursor[top - 1] as usize;
                let p_end = sc.sup_prune_end[curr_s];
                let mut pushed = false;
                while p_cur < p_end {
                    let nxt_j = sc.pinv[l_sup_row_idx[p_cur] as usize];
                    p_cur += 1;
                    if nxt_j != UNPIVOTED {
                        let nxt_s = sc.col_to_sup[nxt_j as usize] as usize;
                        if (sc.sup_col_mask[nxt_s] & bit) == 0 {
                            sc.dfs_cursor[top - 1] = p_cur as u32;
                            if sc.sup_col_mask[nxt_s] == 0 {
                                sc.sup_touched[n_touched] = nxt_s as u32;
                                n_touched += 1;
                            }
                            sc.sup_col_mask[nxt_s] |= bit;
                            let ns_nxt = sup_col_ptr[nxt_s + 1] - sup_col_ptr[nxt_s];
                            sc.dfs_stack[top] = nxt_s as u32;
                            sc.dfs_cursor[top] = (sup_row_ptr[nxt_s] + ns_nxt) as u32;
                            top += 1;
                            pushed = true;
                            break;
                        }
                    }
                }
                if !pushed {
                    top -= 1;
                    // First-finish topological invariant: `sup_col_mask[curr_s] == bit` iff no
                    // column `< jj` visited `curr_s`, emitting `curr_s` once after all descendants.
                    if sc.sup_col_mask[curr_s] == bit {
                        sc.panel_reach[reach_len] = curr_s as u32;
                        reach_len += 1;
                    }
                }
            }
        }
        // Every newly allocated slot in column `jj` was written directly above.
        slots.col_init_len[jj] = slots.n_slots;
    }

    Ok((reach_len, n_touched))
}

/// Stage 3A: Within-panel threshold partial pivoting with branchless `cand_slots` compaction,
/// bitmask-driven `u_tail` extraction, and column-outer 4-column SoA Schur updates.
///
/// Returns `within_u_mask` (`within_u_mask[jj]` has bit `c` set iff `U[j0 + jj, j0 + c] != 0.0`).
#[inline(never)]
fn factor_within_panel_fma(
    panel_span: (usize, usize, usize),
    pivot_tol: f64,
    col_perm: &[usize],
    slots: &mut PanelSlots<'_>,
    st: &mut PanelState,
    fac: &mut SupernodalFactorMut<'_>,
    sc: &mut SupernodalScratch<'_>,
) -> Result<[u32; PANEL_W]> {
    let (n, j0, w) = panel_span;
    let n_slots = slots.n_slots;

    for jj in 0..w {
        let _ = ensure_col_init(slots.panel_x_raw, &mut slots.col_init_len, n, jj, n_slots);
    }

    // Pre-filter unpivoted panel slots once into idle `dfs_stack[..n_unpiv]`.
    let mut n_unpiv = 0_usize;
    for slot in 0..n_slots {
        if sc.pinv[slots.panel_rows[slot] as usize] == UNPIVOTED {
            sc.dfs_stack[n_unpiv] = slot as u32;
            n_unpiv += 1;
        }
    }

    let unpiv_slots = &sc.dfs_stack[..n_unpiv];
    let cand_slots = &mut *sc.cand_slots;
    let slot_nz_mask = &mut *slots.slot_nz_mask;
    let panel_rows = &*slots.panel_rows;
    let panel_x_raw = &mut *slots.panel_x_raw;
    let row_to_slot = &*slots.row_to_slot;
    let pinv = &mut *sc.pinv;
    let panel_ul_rows = &mut *sc.panel_ul_rows;
    let panel_ul_vals = &mut *sc.panel_ul_vals;
    let mut within_u_mask = [0_u32; PANEL_W];

    with_fma(
        #[inline(always)]
        || -> Result<()> {
            for jj in 0..w {
                let k = j0 + jj;
                let bit = 1_u32 << jj;
                let orig_col = col_perm[k];

                // Branchless candidate compaction (`n_cand <= idx < n = cand_slots.len()`).
                let mut n_cand = 0_usize;
                for &sl_u32 in unpiv_slots {
                    let has = usize::from((slot_nz_mask[sl_u32 as usize] & bit) != 0);
                    cand_slots[n_cand] = sl_u32;
                    n_cand += has;
                }

                let col_jj = &panel_x_raw[jj * n..jj * n + n_slots];
                let (mut max_abs, mut best_row, mut best_slot) = (0.0_f64, usize::MAX, 0_usize);
                for &sl_u32 in &cand_slots[..n_cand] {
                    let slot = sl_u32 as usize;
                    let val = col_jj[slot];
                    let r = panel_rows[slot] as usize;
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
                        best_slot = slot;
                    }
                }
                if max_abs == 0.0 || best_row == usize::MAX {
                    return Err(Error::SingularMatrix {
                        detail: format!(
                            "SparseLu encountered exact zero pivot at step {k} (column {orig_col})"
                        ),
                    });
                }

                let (piv_row, piv_slot) = if pinv[orig_col] == UNPIVOTED {
                    let os = row_to_slot[orig_col];
                    if os != NONE32 && (slot_nz_mask[os as usize] & bit) != 0 {
                        let diag_abs = col_jj[os as usize].abs();
                        let meets_thresh = if max_abs >= f64::MIN_POSITIVE {
                            diag_abs >= pivot_tol * max_abs
                        } else {
                            const UP64: f64 = f64::from_bits((1023_u64 + 64) << 52);
                            (diag_abs * UP64) >= pivot_tol * (max_abs * UP64)
                        };
                        if diag_abs > 0.0 && meets_thresh {
                            (orig_col, os as usize)
                        } else {
                            (best_row, best_slot)
                        }
                    } else {
                        (best_row, best_slot)
                    }
                } else {
                    (best_row, best_slot)
                };

                let u_kk = panel_x_raw[jj * n + piv_slot];
                panel_x_raw[jj * n + piv_slot] = 0.0;
                fac.u_diag[k] = u_kk;
                pinv[piv_row] = k as u32;
                fac.row_perm[k] = piv_row;

                // Safe shift when `jj == 31` (`w == 32`).
                let mut rem_piv_mask = if jj + 1 < w {
                    slot_nz_mask[piv_slot] >> (jj + 1)
                } else {
                    0
                };
                slot_nz_mask[piv_slot] = 0;

                let mut u_tail_mask = 0_u32;
                let mut u_nz_cols = [0_u8; PANEL_W];
                let mut u_nz_vals = [0.0_f64; PANEL_W];
                let mut u_nz_cnt = 0_usize;
                while rem_piv_mask != 0 {
                    let off = rem_piv_mask.trailing_zeros() as usize;
                    rem_piv_mask &= rem_piv_mask - 1;
                    let c_next = jj + 1 + off;
                    let uv = panel_x_raw[c_next * n + piv_slot];
                    panel_x_raw[c_next * n + piv_slot] = 0.0;
                    if !uv.is_finite() {
                        return Err(Error::NumericalInstability {
                            detail: format!(
                                "SparseLu produced non-finite U entry at ({k}, {})",
                                j0 + c_next
                            ),
                        });
                    }
                    if uv != 0.0 {
                        let pos = c_next * n + st.panel_u_len[c_next];
                        panel_ul_rows[pos] = k as u32;
                        panel_ul_vals[pos] = uv;
                        st.panel_u_len[c_next] += 1;
                        u_tail_mask |= 1_u32 << c_next;
                        u_nz_cols[u_nz_cnt] = c_next as u8;
                        u_nz_vals[u_nz_cnt] = uv;
                        u_nz_cnt += 1;
                    }
                }
                within_u_mask[jj] = u_tail_mask;

                let recip = if (1.0e-288..=1.0e288).contains(&u_kk.abs()) {
                    Some(1.0 / u_kk)
                } else {
                    None
                };
                let l_base = jj * n + st.panel_u_len[jj];
                let col_jj_mut = &mut panel_x_raw[jj * n..jj * n + n_slots];
                let mut l_cnt = 0_usize;
                for idx in 0..n_cand {
                    let slot = cand_slots[idx] as usize;
                    if slot == piv_slot {
                        continue;
                    }
                    let r_u32 = panel_rows[slot];
                    let xr = col_jj_mut[slot];
                    col_jj_mut[slot] = 0.0;
                    slot_nz_mask[slot] = (slot_nz_mask[slot] & !bit) | u_tail_mask;
                    let l_ik = match recip {
                        Some(inv) => xr * inv,
                        None => xr / u_kk,
                    };
                    if !l_ik.is_finite() {
                        return Err(Error::NumericalInstability {
                            detail: format!("SparseLu multiplier overflowed at ({r_u32}, {k})"),
                        });
                    }
                    // Retain structural entry even if xr cancelled to 0.0 for Eisenstat–Liu containment.
                    cand_slots[l_cnt] = slot as u32;
                    panel_ul_rows[l_base + l_cnt] = r_u32;
                    panel_ul_vals[l_base + l_cnt] = l_ik;
                    l_cnt += 1;
                }
                st.staged_l_len[jj] = l_cnt;

                // Column-outer, row-inner 4-col / 2-col / 1-col L1d-resident Schur update.
                if l_cnt > 0 && u_nz_cnt > 0 {
                    let l_slots = &cand_slots[..l_cnt];
                    let l_vals = &panel_ul_vals[l_base..l_base + l_cnt];
                    let mut t = 0_usize;
                    while t + 4 <= u_nz_cnt {
                        let cols4 = [
                            u_nz_cols[t] as usize,
                            u_nz_cols[t + 1] as usize,
                            u_nz_cols[t + 2] as usize,
                            u_nz_cols[t + 3] as usize,
                        ];
                        let (nu0, nu1, nu2, nu3) = (
                            -u_nz_vals[t],
                            -u_nz_vals[t + 1],
                            -u_nz_vals[t + 2],
                            -u_nz_vals[t + 3],
                        );
                        let (d0, d1, d2, d3) = borrow_4_cols_mut(panel_x_raw, n, n_slots, cols4);
                        for (&sl_u32, &lik) in l_slots.iter().zip(l_vals) {
                            let sl = sl_u32 as usize;
                            d0[sl] = lik.mul_add(nu0, d0[sl]);
                            d1[sl] = lik.mul_add(nu1, d1[sl]);
                            d2[sl] = lik.mul_add(nu2, d2[sl]);
                            d3[sl] = lik.mul_add(nu3, d3[sl]);
                        }
                        t += 4;
                    }
                    while t + 2 <= u_nz_cnt {
                        let (c0, c1) = (u_nz_cols[t] as usize, u_nz_cols[t + 1] as usize);
                        let (nu0, nu1) = (-u_nz_vals[t], -u_nz_vals[t + 1]);
                        let (d0, d1) = borrow_2_cols_mut(panel_x_raw, n, n_slots, c0, c1);
                        for (&sl_u32, &lik) in l_slots.iter().zip(l_vals) {
                            let sl = sl_u32 as usize;
                            d0[sl] = lik.mul_add(nu0, d0[sl]);
                            d1[sl] = lik.mul_add(nu1, d1[sl]);
                        }
                        t += 2;
                    }
                    if t < u_nz_cnt {
                        let c0 = u_nz_cols[t] as usize;
                        let nu0 = -u_nz_vals[t];
                        let d0 = &mut panel_x_raw[c0 * n..c0 * n + n_slots];
                        for (&sl_u32, &lik) in l_slots.iter().zip(l_vals) {
                            let sl = sl_u32 as usize;
                            d0[sl] = lik.mul_add(nu0, d0[sl]);
                        }
                    }
                }
            }
            Ok(())
        },
    )?;

    Ok(within_u_mask)
}

/// Split staged upper entries for column `k_c` into in-supernode `col_dst[0..]` vs off-supernode CSC `U`.
#[inline(always)]
fn split_panel_u_col(
    s0: usize,
    u_rows: &[u32],
    u_vals: &[f64],
    col_dst: &mut [f64],
    u_row_idx: &mut Vec<u32>,
    u_values: &mut Vec<f64>,
    in_sup_u_strict_nnz: &mut usize,
) {
    for (&ur_u32, &uv) in u_rows.iter().zip(u_vals.iter()) {
        let ur = ur_u32 as usize;
        if ur >= s0 {
            col_dst[ur - s0] = uv;
            if uv != 0.0 {
                *in_sup_u_strict_nnz += 1;
            }
        } else {
            u_row_idx.push(ur_u32);
            u_values.push(uv);
        }
    }
}

/// Attempt cross-panel exact or etree-connected relaxed subset merge of staged column `jj_cursor`
/// into `n_sup - 1`.
fn try_merge_prev_supernode(
    col_ctx: (usize, usize, usize),
    etree_parent: &[u32],
    st: &mut PanelState,
    fac: &mut SupernodalFactorMut<'_>,
    sc: &mut SupernodalScratch<'_>,
) -> Result<bool> {
    if st.n_sup == 0 {
        return Ok(false);
    }
    let (n, j0, jj_cursor) = col_ctx;
    let k_start = j0 + jj_cursor;
    let s_prev = st.n_sup - 1;
    let s_prev0 = fac.sup_col_ptr[s_prev];
    let ns_old = k_start - s_prev0;
    let (r_st, r_en) = (fac.sup_row_ptr[s_prev], fac.sup_row_ptr[st.n_sup]);
    let hs_old = r_en - r_st;
    let ms_old = hs_old - ns_old;
    let len0 = st.staged_l_len[jj_cursor];
    if sc.sup_prune_end[s_prev] != r_en || ns_old >= MAX_SUP_W || len0 + 1 > ms_old {
        return Ok(false);
    }
    let is_exact = len0 + 1 == ms_old;
    let tent_true_nnz = st.last_sup_true_nnz + len0;
    if !is_exact
        && (etree_parent[k_start - 1] != k_start as u32
            || !should_merge_relaxed(ns_old + 1, ms_old - 1, tent_true_nnz))
    {
        return Ok(false);
    }

    for (idx_r, &rr) in fac.l_sup_row_idx[r_st + ns_old..r_en].iter().enumerate() {
        sc.sup_row_pos[rr as usize] = (ns_old + idx_r) as u32;
    }
    let piv0 = fac.row_perm[k_start];
    let u_cnt = st.panel_u_len[jj_cursor];
    let l_base0 = jj_cursor * n + u_cnt;
    let rows0 = &sc.panel_ul_rows[l_base0..l_base0 + len0];
    let subset_match = sc.sup_row_pos[piv0] != NONE32
        && rows0.iter().all(|&r| sc.sup_row_pos[r as usize] != NONE32);

    if !subset_match {
        for &rr in &fac.l_sup_row_idx[r_st + ns_old..r_en] {
            sc.sup_row_pos[rr as usize] = NONE32;
        }
        return Ok(false);
    }

    let piv_loc = sc.sup_row_pos[piv0] as usize;
    if piv_loc != ns_old {
        let other_r = fac.l_sup_row_idx[r_st + ns_old];
        fac.l_sup_row_idx[r_st + ns_old] = piv0 as u32;
        fac.l_sup_row_idx[r_st + piv_loc] = other_r;
        sc.sup_row_pos[piv0] = ns_old as u32;
        sc.sup_row_pos[other_r as usize] = piv_loc as u32;
        let v_st = fac.sup_val_ptr[s_prev];
        for c_prev in 0..ns_old {
            let col_base = v_st + c_prev * hs_old;
            fac.l_sup_vals.swap(col_base + ns_old, col_base + piv_loc);
        }
    }

    reserve_amortized(fac.l_sup_vals, hs_old)?;
    reserve_amortized(fac.u_row_idx, u_cnt)?;
    reserve_amortized(fac.u_values, u_cnt)?;

    let new_col_start = fac.l_sup_vals.len();
    fac.l_sup_vals.resize(new_col_start + hs_old, 0.0);
    let new_col = &mut fac.l_sup_vals[new_col_start..new_col_start + hs_old];
    new_col[ns_old] = fac.u_diag[k_start];

    let u_base = jj_cursor * n;
    split_panel_u_col(
        s_prev0,
        &sc.panel_ul_rows[u_base..u_base + u_cnt],
        &sc.panel_ul_vals[u_base..u_base + u_cnt],
        new_col,
        fac.u_row_idx,
        fac.u_values,
        &mut st.in_sup_u_strict_nnz,
    );
    fac.u_col_ptr[k_start + 1] = fac.u_values.len();

    let mut ord0 = (sc.sup_flags[s_prev] & ORDINARY_L21_FLAG) != 0;
    let vals0 = &sc.panel_ul_vals[l_base0..l_base0 + len0];
    for (&r_u32, &lv) in rows0.iter().zip(vals0.iter()) {
        let dst_pos = sc.sup_row_pos[r_u32 as usize] as usize;
        if dst_pos > ns_old {
            ord0 &= is_ordinary_gemm(lv);
        }
        new_col[dst_pos] = lv;
    }
    for &rr in &fac.l_sup_row_idx[r_st + ns_old..r_en] {
        sc.sup_row_pos[rr as usize] = NONE32;
    }

    fac.sup_col_ptr[st.n_sup] = k_start + 1;
    fac.sup_val_ptr[st.n_sup] = fac.l_sup_vals.len();
    sc.col_to_sup[k_start] = s_prev as u32;
    sc.sup_flags[s_prev] =
        (u8::from(is_exact) * FULL_LAST_COL_FLAG) | (u8::from(ord0) * ORDINARY_L21_FLAG);
    st.last_sup_true_nnz = tent_true_nnz;
    st.nnz_l_total += ms_old;
    Ok(true)
}

/// Stage 3B: Pack staged panel columns `[j0..j0 + w)` into dynamic etree-connected relaxed
/// supernodes with `O(1)` lower-bound early break, 1-pass speculative row-union append,
/// and singleton `extend_from_slice` fast path.
#[inline(never)]
fn pack_panel_supernodes(
    panel_span: (usize, usize, usize),
    etree_parent: &[u32],
    st: &mut PanelState,
    fac: &mut SupernodalFactorMut<'_>,
    sc: &mut SupernodalScratch<'_>,
) -> Result<()> {
    let (n, j0, w) = panel_span;
    let mut jj_cursor = 0_usize;

    while jj_cursor < w {
        if try_merge_prev_supernode((n, j0, jj_cursor), etree_parent, st, fac, sc)? {
            jj_cursor += 1;
            continue;
        }

        let k_start = j0 + jj_cursor;
        let piv0 = fac.row_perm[k_start];
        sc.sup_row_pos[piv0] = PIV_TAG;

        let u_cnt0 = st.panel_u_len[jj_cursor];
        let l_base0 = jj_cursor * n + u_cnt0;
        let len0 = st.staged_l_len[jj_cursor];
        let mut union_raw_len = 0_usize;
        for &r_u32 in &sc.panel_ul_rows[l_base0..l_base0 + len0] {
            sc.sup_row_pos[r_u32 as usize] = OFF_TAG;
            sc.union_rows_scratch[union_raw_len] = r_u32;
            union_raw_len += 1;
        }
        let mut union_off_cnt = len0;
        let mut true_nnz = len0;
        let mut jj_end = jj_cursor + 1;

        while jj_end < w && (jj_end - jj_cursor + 1) <= MAX_SUP_W {
            let (k_prev, k_cand) = (j0 + jj_end - 1, j0 + jj_end);
            let (p_prev, p_cand) = (etree_parent[k_prev], etree_parent[k_cand]);
            let etree_conn = p_prev == k_cand as u32 || (p_prev != NONE32 && p_prev == p_cand);

            let cand_piv = fac.row_perm[k_cand];
            let cand_len = st.staged_l_len[jj_end];
            let in_prev_off = usize::from(sc.sup_row_pos[cand_piv] == OFF_TAG);
            let base_off = union_off_cnt - in_prev_off;
            let min_new = cand_len.saturating_sub(base_off);
            let true_nnz_tent = true_nnz + cand_len;

            // O(1) lower-bound early break before scanning `cand_rows`.
            if !etree_conn && !(in_prev_off == 1 && min_new == 0) {
                break;
            }
            if !should_merge_relaxed(jj_end - jj_cursor + 1, base_off + min_new, true_nnz_tent) {
                break;
            }

            let cand_base = jj_end * n + st.panel_u_len[jj_end];
            let cand_rows = &sc.panel_ul_rows[cand_base..cand_base + cand_len];
            let mut new_row_cnt = 0_usize;
            for &r_u32 in cand_rows {
                if sc.sup_row_pos[r_u32 as usize] == NONE32 {
                    sc.union_rows_scratch[union_raw_len + new_row_cnt] = r_u32;
                    new_row_cnt += 1;
                }
            }
            if !etree_conn && !(in_prev_off == 1 && new_row_cnt == 0) {
                break;
            }

            let ms_tent = base_off + new_row_cnt;
            if should_merge_relaxed(jj_end - jj_cursor + 1, ms_tent, true_nnz_tent) {
                sc.sup_row_pos[cand_piv] = PIV_TAG;
                union_off_cnt = ms_tent;
                for &r_u32 in &sc.union_rows_scratch[union_raw_len..union_raw_len + new_row_cnt] {
                    sc.sup_row_pos[r_u32 as usize] = OFF_TAG;
                }
                union_raw_len += new_row_cnt;
                true_nnz = true_nnz_tent;
                jj_end += 1;
            } else {
                break;
            }
        }

        // Singleton fast path (`ns_new == 1`).
        if jj_end == jj_cursor + 1 {
            let l_rows0 = &sc.panel_ul_rows[l_base0..l_base0 + len0];
            let l_vals0 = &sc.panel_ul_vals[l_base0..l_base0 + len0];
            sc.sup_row_pos[piv0] = NONE32;
            for &r_u32 in l_rows0 {
                sc.sup_row_pos[r_u32 as usize] = NONE32;
            }

            let s_new = st.n_sup;
            let hs_new = 1 + len0;
            let u_base = jj_cursor * n;
            reserve_amortized(fac.l_sup_row_idx, hs_new)?;
            reserve_amortized(fac.l_sup_vals, hs_new)?;
            reserve_amortized(fac.u_row_idx, u_cnt0)?;
            reserve_amortized(fac.u_values, u_cnt0)?;

            fac.l_sup_row_idx.push(piv0 as u32);
            fac.l_sup_row_idx.extend_from_slice(l_rows0);
            if fac.l_sup_row_idx.len() > u32::MAX as usize {
                return Err(Error::NumericalInstability {
                    detail: "SparseLu supernode row index buffer exceeded u32::MAX".to_owned(),
                });
            }

            let mut l_ord = true;
            for &lv in l_vals0 {
                l_ord &= is_ordinary_gemm(lv);
            }
            fac.l_sup_vals.push(fac.u_diag[k_start]);
            fac.l_sup_vals.extend_from_slice(l_vals0);

            fac.u_row_idx
                .extend_from_slice(&sc.panel_ul_rows[u_base..u_base + u_cnt0]);
            fac.u_values
                .extend_from_slice(&sc.panel_ul_vals[u_base..u_base + u_cnt0]);
            fac.u_col_ptr[k_start + 1] = fac.u_values.len();

            sc.col_to_sup[k_start] = s_new as u32;
            fac.sup_col_ptr[s_new + 1] = k_start + 1;
            fac.sup_row_ptr[s_new + 1] = fac.l_sup_row_idx.len();
            sc.sup_prune_end[s_new] = fac.l_sup_row_idx.len();
            fac.sup_val_ptr[s_new + 1] = fac.l_sup_vals.len();
            sc.sup_flags[s_new] = FULL_LAST_COL_FLAG | (u8::from(l_ord) * ORDINARY_L21_FLAG);
            st.last_sup_true_nnz = len0;
            st.nnz_l_total += hs_new;
            st.n_sup = s_new + 1;
            jj_cursor += 1;
            continue;
        }

        // Compact off-diagonal union rows (dropping any that became pivots); no sort needed.
        let mut ms_new = 0_usize;
        for i in 0..union_raw_len {
            let r_u32 = sc.union_rows_scratch[i];
            if sc.sup_row_pos[r_u32 as usize] == OFF_TAG {
                sc.union_rows_scratch[ms_new] = r_u32;
                ms_new += 1;
            }
        }

        let s_new = st.n_sup;
        let (s0_new, s1_new) = (j0 + jj_cursor, j0 + jj_end);
        let ns_new = jj_end - jj_cursor;
        let hs_new = ns_new + ms_new;

        for loc_c in 0..ns_new {
            sc.sup_row_pos[fac.row_perm[s0_new + loc_c]] = loc_c as u32;
        }
        for (idx_o, &orow) in sc.union_rows_scratch[..ms_new].iter().enumerate() {
            sc.sup_row_pos[orow as usize] = (ns_new + idx_o) as u32;
        }

        let block_elems = hs_new.checked_mul(ns_new).ok_or(Error::AllocationFailed {
            bytes: usize::MAX,
            align: align_of::<f64>(),
        })?;
        let u_add: usize = st.panel_u_len[jj_cursor..jj_end].iter().sum();
        reserve_amortized(fac.l_sup_row_idx, hs_new)?;
        reserve_amortized(fac.l_sup_vals, block_elems)?;
        reserve_amortized(fac.u_row_idx, u_add)?;
        reserve_amortized(fac.u_values, u_add)?;

        for loc_c in 0..ns_new {
            fac.l_sup_row_idx.push(fac.row_perm[s0_new + loc_c] as u32);
        }
        fac.l_sup_row_idx
            .extend_from_slice(&sc.union_rows_scratch[..ms_new]);
        if fac.l_sup_row_idx.len() > u32::MAX as usize {
            return Err(Error::NumericalInstability {
                detail: "SparseLu supernode row index buffer exceeded u32::MAX".to_owned(),
            });
        }

        let v_start = fac.l_sup_vals.len();
        fac.l_sup_vals.resize(v_start + block_elems, 0.0);
        let block = &mut fac.l_sup_vals[v_start..v_start + block_elems];
        let mut l21_ord = true;
        for loc_c in 0..ns_new {
            let jj_c = jj_cursor + loc_c;
            let k_c = j0 + jj_c;
            sc.col_to_sup[k_c] = s_new as u32;
            let col_dst = &mut block[loc_c * hs_new..(loc_c + 1) * hs_new];
            col_dst[loc_c] = fac.u_diag[k_c];

            let (u_base, u_cnt) = (jj_c * n, st.panel_u_len[jj_c]);
            split_panel_u_col(
                s0_new,
                &sc.panel_ul_rows[u_base..u_base + u_cnt],
                &sc.panel_ul_vals[u_base..u_base + u_cnt],
                col_dst,
                fac.u_row_idx,
                fac.u_values,
                &mut st.in_sup_u_strict_nnz,
            );
            fac.u_col_ptr[k_c + 1] = fac.u_values.len();

            let (l_base, l_cnt) = (u_base + u_cnt, st.staged_l_len[jj_c]);
            for (&r_u32, &lv) in sc.panel_ul_rows[l_base..l_base + l_cnt]
                .iter()
                .zip(&sc.panel_ul_vals[l_base..l_base + l_cnt])
            {
                let dst_pos = sc.sup_row_pos[r_u32 as usize] as usize;
                if dst_pos >= ns_new {
                    l21_ord &= is_ordinary_gemm(lv);
                }
                col_dst[dst_pos] = lv;
            }
        }

        for loc_c in 0..ns_new {
            sc.sup_row_pos[fac.row_perm[s0_new + loc_c]] = NONE32;
        }
        for &orow in &sc.union_rows_scratch[..ms_new] {
            sc.sup_row_pos[orow as usize] = NONE32;
        }

        fac.sup_col_ptr[s_new + 1] = s1_new;
        fac.sup_row_ptr[s_new + 1] = fac.l_sup_row_idx.len();
        sc.sup_prune_end[s_new] = fac.l_sup_row_idx.len();
        fac.sup_val_ptr[s_new + 1] = fac.l_sup_vals.len();
        sc.sup_flags[s_new] = (u8::from(st.staged_l_len[jj_end - 1] == ms_new)
            * FULL_LAST_COL_FLAG)
            | (u8::from(l21_ord) * ORDINARY_L21_FLAG);
        st.last_sup_true_nnz = true_nnz;
        st.nnz_l_total += ns_new + ns_new * (ns_new - 1) / 2 + ns_new * ms_new;
        st.n_sup = s_new + 1;
        jj_cursor = jj_end;
    }

    Ok(())
}

/// Partition `l_sup_row_idx` / `l_sup_vals` of ancestor supernode `s_anc` at column `k` if
/// `piv_k` lies in its off-diagonal rows, returning `true` once pruned.
#[inline(always)]
fn try_prune_ancestor_at(
    s_anc: usize,
    k: usize,
    piv_k: u32,
    fac: &mut SupernodalFactorMut<'_>,
    sc: &mut SupernodalScratch<'_>,
) -> bool {
    let (r_st, r_en) = (fac.sup_row_ptr[s_anc], fac.sup_row_ptr[s_anc + 1]);
    if sc.sup_prune_end[s_anc] != r_en {
        return false;
    }
    let ns_anc = fac.sup_col_ptr[s_anc + 1] - fac.sup_col_ptr[s_anc];
    if !fac.l_sup_row_idx[r_st + ns_anc..r_en].contains(&piv_k) {
        return false;
    }
    let hs_anc = r_en - r_st;
    let v_st_anc = fac.sup_val_ptr[s_anc];
    let mut write_p = r_st + ns_anc;
    for lp in (r_st + ns_anc)..r_en {
        let piv_time = sc.pinv[fac.l_sup_row_idx[lp] as usize];
        if piv_time != UNPIVOTED && (piv_time as usize) <= k {
            if lp != write_p {
                fac.l_sup_row_idx.swap(write_p, lp);
                let (r_loc_a, r_loc_b) = (write_p - r_st, lp - r_st);
                for c_anc in 0..ns_anc {
                    let base = v_st_anc + c_anc * hs_anc;
                    fac.l_sup_vals.swap(base + r_loc_a, base + r_loc_b);
                }
            }
            write_p += 1;
        }
    }
    sc.sup_prune_end[s_anc] = write_p;
    true
}

/// Stage 4: Targeted Eisenstat–Liu supernode symmetric pruning over off-panel `(s_anc, prune_mask)`
/// candidates recorded in `panel_bmod_fma` and in-panel supernodes via `within_u_mask`.
#[inline(never)]
fn prune_panel_supernodes(
    j0: usize,
    n_bmod_prune: usize,
    sup_range: (usize, usize),
    within_u_mask: &[u32; PANEL_W],
    fac: &mut SupernodalFactorMut<'_>,
    sc: &mut SupernodalScratch<'_>,
) {
    let (panel_sup_start, n_sup) = sup_range;

    // Pass A: Off-panel ancestors recorded during `panel_bmod_fma`.
    for idx in 0..n_bmod_prune {
        let s_anc = sc.dfs_cursor[idx] as usize;
        // Skip if `try_merge_prev_supernode` extended `s_anc` past `j0` (handled in Pass B).
        if fac.sup_col_ptr[s_anc + 1] > j0 || sc.sup_prune_end[s_anc] != fac.sup_row_ptr[s_anc + 1]
        {
            continue;
        }
        let mut mask = sc.panel_reach[idx];
        while mask != 0 {
            let jj = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            let k = j0 + jj;
            if try_prune_ancestor_at(s_anc, k, fac.row_perm[k] as u32, fac, sc) {
                break;
            }
        }
    }

    // Pass B: Newly formed in-panel supernodes (and any cross-panel-extended predecessor).
    let s_lo = panel_sup_start.saturating_sub(1);
    for s_anc in s_lo..n_sup {
        if (sc.sup_flags[s_anc] & FULL_LAST_COL_FLAG) == 0
            || sc.sup_prune_end[s_anc] != fac.sup_row_ptr[s_anc + 1]
        {
            continue;
        }
        let last_col = fac.sup_col_ptr[s_anc + 1] - 1;
        if last_col < j0 {
            continue;
        }
        let mut mask = within_u_mask[last_col - j0];
        while mask != 0 {
            let jj = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            let k = j0 + jj;
            if (sc.col_to_sup[k] as usize) > s_anc
                && try_prune_ancestor_at(s_anc, k, fac.row_perm[k] as u32, fac, sc)
            {
                break;
            }
        }
    }
}

/// Supernodal left-looking panel numeric factorization driver.
///
/// Returns `(n_sup, nnz_l_total, nnz_u_total)` upon completing all `n` columns.
#[inline(never)]
pub(crate) fn factor_supernodal_panel(
    sym: &SymbolicLuInner,
    a_values: &[f64],
    pivot_tol: f64,
    fac: &mut SupernodalFactorMut<'_>,
    sc: &mut SupernodalScratch<'_>,
) -> Result<(usize, usize, usize)> {
    let n = sym.n;
    sc.pinv.fill(UNPIVOTED);
    sc.row_to_slot.fill(NONE32);
    sc.sup_row_pos.fill(NONE32);

    fac.sup_col_ptr[0] = 0;
    fac.sup_row_ptr[0] = 0;
    fac.sup_val_ptr[0] = 0;
    fac.u_col_ptr[0] = 0;
    fac.l_sup_row_idx.clear();
    fac.l_sup_vals.clear();
    fac.u_row_idx.clear();
    fac.u_values.clear();

    let mut st = PanelState {
        n_sup: 0,
        nnz_l_total: 0,
        in_sup_u_strict_nnz: 0,
        last_sup_true_nnz: 0,
        panel_u_len: [0_usize; PANEL_W],
        staged_l_len: [0_usize; PANEL_W],
    };

    let mut j0 = 0_usize;
    while j0 < n {
        let w = (n - j0).min(PANEL_W);
        let span = (n, j0, w);

        let (n_bmod_prune, within_res) = {
            let mut slots = PanelSlots {
                row_to_slot: sc.row_to_slot,
                panel_rows: sc.panel_rows,
                slot_nz_mask: sc.slot_nz_mask,
                panel_x_raw: sc.panel_x_raw,
                col_init_len: [0_usize; PANEL_W],
                n_slots: 0,
            };
            let mut sc_rest = SupernodalScratch {
                panel_x_raw: &mut [],
                gemm_buf: sc.gemm_buf,
                panel_ul_vals: sc.panel_ul_vals,
                u_seg_buf: sc.u_seg_buf,
                panel_ul_rows: sc.panel_ul_rows,
                sup_prune_end: sc.sup_prune_end,
                pinv: sc.pinv,
                col_to_sup: sc.col_to_sup,
                row_to_slot: &mut [],
                panel_rows: &mut [],
                slot_nz_mask: &mut [],
                sup_col_mask: sc.sup_col_mask,
                sup_touched: sc.sup_touched,
                panel_reach: sc.panel_reach,
                dfs_stack: sc.dfs_stack,
                dfs_cursor: sc.dfs_cursor,
                sup_row_pos: sc.sup_row_pos,
                union_rows_scratch: sc.union_rows_scratch,
                cand_slots: sc.cand_slots,
                sup_flags: sc.sup_flags,
                blas_frame: sc.blas_frame.reborrow(),
            };
            let (reach_len, n_touched) =
                panel_scatter_and_dfs(j0, w, sym, a_values, &mut slots, fac, &mut sc_rest)?;

            let n_bmod_prune = panel_bmod_fma(
                (n, j0, reach_len, n_touched),
                &mut slots,
                &mut st.panel_u_len,
                fac,
                &mut sc_rest,
            )?;

            let within_res = factor_within_panel_fma(
                span,
                pivot_tol,
                &sym.col_perm,
                &mut slots,
                &mut st,
                fac,
                &mut sc_rest,
            );
            for &r_u32 in &slots.panel_rows[..slots.n_slots] {
                slots.row_to_slot[r_u32 as usize] = NONE32;
            }
            (n_bmod_prune, within_res)
        };
        let within_u_mask = within_res?;

        let panel_sup_start = st.n_sup;
        pack_panel_supernodes(span, &sym.etree_parent, &mut st, fac, sc)?;
        prune_panel_supernodes(
            j0,
            n_bmod_prune,
            (panel_sup_start, st.n_sup),
            &within_u_mask,
            fac,
            sc,
        );
        j0 += w;
    }

    let nnz_u_total = n + fac.u_values.len() + st.in_sup_u_strict_nnz;
    Ok((st.n_sup, st.nnz_l_total, nnz_u_total))
}
