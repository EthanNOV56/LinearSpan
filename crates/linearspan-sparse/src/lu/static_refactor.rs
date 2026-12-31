//! Fail-closed in-place static-pivot supernodal sparse $L U$ refactorization
//! (`try_refactor_same_pivots`).
//!
//! Reuses a valid unscaled supernodal [`SparseLu`] layout with zero DFS, zero amalgamation,
//! zero pruning, and zero extra workspace bytes. Every write is guarded by a 32-bit per-slot
//! mask (`slot_allowed_mask`) and `pivot_tol`; any missing fill, pivot violation, overflow,
//! or global singularity bails out atomically (`Ok(false)`) to dynamic `factor_supernodal_panel`.

use linearspan_blas::blas1::with_fma;
use linearspan_blas::blas3::gemm_into_with_frame;
use linearspan_core::{Error, ExactAccumulator, MatMut, MatRef, Par, Result, WorkspaceFrame};

use super::SparseLu;
use super::factor::SupernodalScratch;
use super::panel::{MAX_SUP_W, PANEL_W, borrow_2_cols_mut};
use super::panel_bmod::{
    BLAS3_GEMM_MIN_FMAS, BLAS3_GEMM_MIN_M, ORDINARY_L21_FLAG, gemm_gradual_fallback_col_major,
    is_ordinary_gemm, l21_mul_useg_col_major,
};
use super::symbolic::{NONE32, SymbolicLuInner, perm_cycle_parity_u32};

/// Mutable per-panel accumulator and scratch buffers for ancestor updates.
struct PanelAccum<'a, 'b> {
    stride: usize,
    n_slots: usize,
    panel_x_raw: &'a mut [f64],
    row_to_slot: &'a [u32],
    slot_allowed_mask: &'a [u32],
    sup_flags: &'a [u8],
    u_seg_buf: &'a mut [f64],
    gemm_buf: &'a mut [f64],
    rel_slots_buf: &'a mut [u32],
    blas_frame: &'a mut WorkspaceFrame<'b>,
}

/// 32-bit bitmask for bit positions `c_lo..c_hi` (`0 <= c_lo <= c_hi <= 32`) without shifting by 32.
#[inline(always)]
const fn range_bits_u32(c_lo: usize, c_hi: usize) -> u32 {
    match c_hi - c_lo {
        0 => 0,
        32.. => u32::MAX,
        width => ((1_u32 << width) - 1) << c_lo,
    }
}

/// Look up or allocate a compact panel slot for permuted pivot row `piv_r_u32`.
#[inline(always)]
fn ensure_panel_slot(sc: &mut SupernodalScratch<'_>, n_slots: &mut usize, piv_r_u32: u32) -> usize {
    let piv_r = piv_r_u32 as usize;
    let sl = sc.row_to_slot[piv_r];
    if sl != NONE32 {
        return sl as usize;
    }
    let idx = *n_slots;
    sc.row_to_slot[piv_r] = idx as u32;
    sc.panel_rows[idx] = piv_r_u32;
    sc.cand_slots[idx] = 0;
    *n_slots = idx + 1;
    idx
}

/// Restore `row_to_slot` and `sup_col_mask` to their clean invariants before panel exit or bail-out.
#[inline(always)]
fn cleanup_panel(sc: &mut SupernodalScratch<'_>, n_slots: usize, n_touched: usize) {
    for &r_u32 in &sc.panel_rows[..n_slots] {
        sc.row_to_slot[r_u32 as usize] = NONE32;
    }
    for &s_u32 in &sc.sup_touched[..n_touched] {
        sc.sup_col_mask[s_u32 as usize] = 0;
    }
}

/// Borrow per-panel scratch into `PanelAccum` and invoke `apply_ancestor_batch`.
#[inline(always)]
fn run_ancestor_batch(
    lu: &SparseLu,
    sc: &mut SupernodalScratch<'_>,
    dims: (usize, usize, usize),
    extra: Option<(usize, u32, Option<usize>)>,
) -> Result<bool> {
    let (stride, n_slots, n_off) = dims;
    let mut accum = PanelAccum {
        stride,
        n_slots,
        panel_x_raw: sc.panel_x_raw,
        row_to_slot: sc.row_to_slot,
        slot_allowed_mask: sc.cand_slots,
        sup_flags: sc.sup_flags,
        u_seg_buf: sc.u_seg_buf,
        gemm_buf: sc.gemm_buf,
        rel_slots_buf: sc.union_rows_scratch,
        blas_frame: &mut sc.blas_frame,
    };
    apply_ancestor_batch(
        lu,
        &sc.panel_reach[..n_off],
        sc.sup_col_mask,
        extra,
        &mut accum,
    )
}

/// Apply one completed ancestor supernode `s_anc` (columns `0..ns_a`) to active columns in `orig_mask`.
/// Returns `Ok(false)` if any nonzero lands outside `slot_allowed_mask` or overflows.
#[inline(always)]
fn apply_ancestor_supernode_fma(
    lu: &SparseLu,
    s_anc: usize,
    orig_mask: u32,
    ns_limit_opt: Option<usize>,
    accum: &mut PanelAccum<'_, '_>,
) -> Result<bool> {
    if orig_mask == 0 {
        return Ok(true);
    }

    let (s0_a, s1_a) = (lu.sup_col_ptr[s_anc], lu.sup_col_ptr[s_anc + 1]);
    let ns_full = s1_a - s0_a;
    let ns_a = ns_limit_opt.unwrap_or(ns_full);
    if ns_a == 0 || ns_a > MAX_SUP_W {
        return Ok(false);
    }
    let (r_st_a, r_en_a) = (lu.sup_row_ptr[s_anc], lu.sup_row_ptr[s_anc + 1]);
    let hs_a = r_en_a - r_st_a;
    let ms_a = hs_a - ns_a;
    let v_st_a = lu.sup_val_ptr[s_anc];

    let mut active_buf = [0_u8; PANEL_W];
    let mut k_act = 0_usize;
    let mut m_tmp = orig_mask;
    while m_tmp != 0 {
        active_buf[k_act] = m_tmp.trailing_zeros() as u8;
        k_act += 1;
        m_tmp &= m_tmp - 1;
    }
    let active_cols = &active_buf[..k_act];
    let (stride, n_slots) = (accum.stride, accum.n_slots);

    // Singleton ancestor fast path (`ns_a == 1`): L_11 = [1], bypass u_seg/gemm scratch buffers.
    if ns_a == 1 {
        let ps = accum.row_to_slot[s0_a];
        if ps == NONE32 || ms_a == 0 {
            return Ok(true);
        }
        let piv_sl = ps as usize;
        let off_rows = &lu.l_sup_row_idx[r_st_a + 1..r_en_a];
        let col_l = &lu.l_sup_vals[v_st_a + 1..v_st_a + hs_a];
        let rel_slots = &mut accum.rel_slots_buf[..ms_a];
        let mut any_missing = false;
        for (dst_s, &ri_u32) in rel_slots.iter_mut().zip(off_rows) {
            let sl = accum.row_to_slot[ri_u32 as usize];
            *dst_s = sl;
            any_missing |= sl == NONE32;
        }
        let l21_ord = (accum.sup_flags[s_anc] & ORDINARY_L21_FLAG) != 0;
        let mut disallowed = 0_u32;
        for &jj_u8 in active_cols {
            let jj = jj_u8 as usize;
            let col_x = &mut accum.panel_x_raw[jj * stride..jj * stride + n_slots];
            let vu = col_x[piv_sl];
            if vu == 0.0 {
                continue;
            }
            let bit = 1_u32 << jj;
            if !vu.is_finite() || (accum.slot_allowed_mask[piv_sl] & bit) == 0 {
                return Ok(false);
            }
            let nvu = -vu;
            if !any_missing && l21_ord && is_ordinary_gemm(vu) {
                let mut miss_bits = 0_u32;
                for (&sl_u32, &lv) in rel_slots.iter().zip(col_l) {
                    let sl = sl_u32 as usize;
                    col_x[sl] = lv.mul_add(nvu, col_x[sl]);
                    if lv != 0.0 {
                        miss_bits |= !accum.slot_allowed_mask[sl];
                    }
                }
                disallowed |= miss_bits & bit;
            } else {
                for (&sl_u32, &lv) in rel_slots.iter().zip(col_l) {
                    let prod = lv * nvu;
                    if prod == 0.0 {
                        continue;
                    }
                    if !prod.is_finite() || sl_u32 == NONE32 {
                        return Ok(false);
                    }
                    let sl = sl_u32 as usize;
                    col_x[sl] = lv.mul_add(nvu, col_x[sl]);
                    if !col_x[sl].is_finite() {
                        return Ok(false);
                    }
                    disallowed |= bit & !accum.slot_allowed_mask[sl];
                }
            }
        }
        return Ok(disallowed == 0);
    }

    let mut piv_slots = [NONE32; MAX_SUP_W];
    let mut first_nz = ns_a;
    for (c, ps_dst) in piv_slots[..ns_a].iter_mut().enumerate() {
        let ps = accum.row_to_slot[s0_a + c];
        *ps_dst = ps;
        if ps != NONE32 && first_nz == ns_a {
            let sl = ps as usize;
            if active_cols
                .iter()
                .any(|&jj_u8| accum.panel_x_raw[(jj_u8 as usize) * stride + sl] != 0.0)
            {
                first_nz = c;
            }
        }
    }
    if first_nz == ns_a {
        return Ok(true);
    }

    let block = &lu.l_sup_vals[v_st_a..v_st_a + hs_a * ns_full];
    let ns_eff = ns_a - first_nz;
    let u_seg = &mut accum.u_seg_buf[..ns_eff * k_act];

    let mut any_solved_nz = false;
    let mut all_u_ordinary = (accum.sup_flags[s_anc] & ORDINARY_L21_FLAG) != 0;

    for (a, &jj_u8) in active_cols.iter().enumerate() {
        let jj = jj_u8 as usize;
        let bit = 1_u32 << jj;
        let col_x = &mut accum.panel_x_raw[jj * stride..jj * stride + n_slots];
        let u_col = &mut u_seg[a * ns_eff..(a + 1) * ns_eff];

        let mut col_first = ns_eff;
        for (c_eff, &ps) in piv_slots[first_nz..ns_a].iter().enumerate() {
            let v = if ps != NONE32 {
                col_x[ps as usize]
            } else {
                0.0
            };
            u_col[c_eff] = v;
            if v != 0.0 && col_first == ns_eff {
                col_first = c_eff;
            }
        }
        if col_first == ns_eff {
            continue;
        }

        for c_eff in col_first..ns_eff {
            let vu = u_col[c_eff];
            if !vu.is_finite() {
                return Ok(false);
            }
            let ps = piv_slots[first_nz + c_eff];
            if vu != 0.0 {
                if ps == NONE32 || (accum.slot_allowed_mask[ps as usize] & bit) == 0 {
                    return Ok(false);
                }
                col_x[ps as usize] = vu;
                all_u_ordinary &= is_ordinary_gemm(vu);
                any_solved_nz = true;
                if c_eff + 1 < ns_eff {
                    let c = first_nz + c_eff;
                    let col_l = &block[c * hs_a + c + 1..c * hs_a + ns_a];
                    let nvu = -vu;
                    for (dst, &l_rc) in u_col[c_eff + 1..].iter_mut().zip(col_l) {
                        *dst = l_rc.mul_add(nvu, *dst);
                    }
                }
            } else if ps != NONE32 && (accum.slot_allowed_mask[ps as usize] & bit) != 0 {
                col_x[ps as usize] = 0.0;
            }
        }
    }

    if ms_a == 0 || !any_solved_nz {
        return Ok(true);
    }

    // Compute column-major `gemm_slice = L_21 * u_seg` (`ms_a × k_act`).
    let l21_base = &block[first_nz * hs_a + ns_a..];
    let gemm_slice = &mut accum.gemm_buf[..ms_a * k_act];
    if all_u_ordinary
        && ms_a >= BLAS3_GEMM_MIN_M
        && k_act >= 2
        && ms_a.saturating_mul(ns_eff).saturating_mul(k_act) >= BLAS3_GEMM_MIN_FMAS
    {
        let l21_ref = MatRef::from_strided_slice(l21_base, ms_a, ns_eff, 1, hs_a)?;
        let u_seg_ref = MatRef::from_col_major_slice(u_seg, ns_eff, k_act)?;
        let temp_mut = MatMut::from_col_major_slice_mut(gemm_slice, ms_a, k_act)?;
        match gemm_into_with_frame(
            0.0,
            temp_mut,
            1.0,
            l21_ref,
            u_seg_ref,
            Par::Seq,
            accum.blas_frame.reborrow(),
        ) {
            Ok(()) => {}
            Err(Error::NumericalInstability { .. }) => {
                if gemm_gradual_fallback_col_major(
                    l21_base, hs_a, ms_a, ns_eff, u_seg, gemm_slice, k_act,
                )
                .is_err()
                {
                    return Ok(false);
                }
            }
            Err(e) => return Err(e),
        }
    } else {
        l21_mul_useg_col_major(l21_base, hs_a, ms_a, ns_eff, u_seg, k_act, gemm_slice);
        if !all_u_ordinary && !gemm_slice.iter().all(|v| v.is_finite()) {
            return Ok(false);
        }
    }

    let rel_slots = &mut accum.rel_slots_buf[..ms_a];
    let mut any_missing_slot = false;
    for (dst_s, &ri_u32) in rel_slots
        .iter_mut()
        .zip(&lu.l_sup_row_idx[r_st_a + ns_a..r_en_a])
    {
        let sl = accum.row_to_slot[ri_u32 as usize];
        *dst_s = sl;
        any_missing_slot |= sl == NONE32;
    }

    let mut disallowed = 0_u32;
    if !any_missing_slot {
        let mut a = 0_usize;
        while a + 2 <= k_act {
            let (jc0, jc1) = (active_cols[a] as usize, active_cols[a + 1] as usize);
            let (b0, b1) = (1_u32 << jc0, 1_u32 << jc1);
            let (src0, src1) = (
                &gemm_slice[a * ms_a..(a + 1) * ms_a],
                &gemm_slice[(a + 1) * ms_a..(a + 2) * ms_a],
            );
            let (dst0, dst1) = borrow_2_cols_mut(accum.panel_x_raw, stride, n_slots, jc0, jc1);
            for (&sl_u32, (&v0, &v1)) in rel_slots.iter().zip(src0.iter().zip(src1)) {
                let sl = sl_u32 as usize;
                dst0[sl] -= v0;
                dst1[sl] -= v1;
                disallowed |= ((u32::from(v0 != 0.0) * b0) | (u32::from(v1 != 0.0) * b1))
                    & !accum.slot_allowed_mask[sl];
            }
            a += 2;
        }
        if a < k_act {
            let (jc, bc) = (active_cols[a] as usize, 1_u32 << active_cols[a]);
            let dst = &mut accum.panel_x_raw[jc * stride..jc * stride + n_slots];
            for (&sl_u32, &v) in rel_slots.iter().zip(&gemm_slice[a * ms_a..(a + 1) * ms_a]) {
                let sl = sl_u32 as usize;
                dst[sl] -= v;
                disallowed |= (u32::from(v != 0.0) * bc) & !accum.slot_allowed_mask[sl];
            }
        }
    } else {
        for (a, &jj_u8) in active_cols.iter().enumerate() {
            let (jc, bc) = (jj_u8 as usize, 1_u32 << jj_u8);
            let dst = &mut accum.panel_x_raw[jc * stride..jc * stride + n_slots];
            for (&sl_u32, &v) in rel_slots.iter().zip(&gemm_slice[a * ms_a..(a + 1) * ms_a]) {
                if sl_u32 == NONE32 {
                    if v != 0.0 {
                        return Ok(false);
                    }
                    continue;
                }
                let sl = sl_u32 as usize;
                dst[sl] -= v;
                disallowed |= (u32::from(v != 0.0) * bc) & !accum.slot_allowed_mask[sl];
            }
        }
    }
    Ok(disallowed == 0)
}

/// Apply a sorted batch of off-panel ancestors plus an optional extra ancestor/wide-prefix
/// update inside a single hoisted `with_fma` dispatch.
#[inline(never)]
fn apply_ancestor_batch(
    lu: &SparseLu,
    ancestors: &[u32],
    sup_col_mask: &[u32],
    extra: Option<(usize, u32, Option<usize>)>,
    accum: &mut PanelAccum<'_, '_>,
) -> Result<bool> {
    with_fma(
        #[inline(always)]
        || -> Result<bool> {
            for &s_u32 in ancestors {
                let s_anc = s_u32 as usize;
                if !apply_ancestor_supernode_fma(lu, s_anc, sup_col_mask[s_anc], None, accum)? {
                    return Ok(false);
                }
            }
            if let Some((s_anc, mask, ns_limit_opt)) = extra
                && !apply_ancestor_supernode_fma(lu, s_anc, mask, ns_limit_opt, accum)?
            {
                return Ok(false);
            }
            Ok(true)
        },
    )
}

/// Factor dense column-major supernode slice `M_s[:, c_lo..c_hi]` in place with exact
/// threshold-pivot checking, subnormal-safe scaling, and 4-column micro-blocked FMA updates.
///
/// Returns `Some((in_sup_u_strict_nnz, all_l_ordinary))` on success, or `None` on pivot
/// violation / non-finite entry.
#[inline(always)]
fn factor_dense_supernode_body(
    blk: &mut [f64],
    u_diag_slice: &mut [f64],
    hs: usize,
    col_range: (usize, usize),
    pivot_tol: f64,
) -> Option<(usize, bool)> {
    let (c_lo, c_hi) = col_range;
    let mut strict_u_nnz = 0_usize;
    let mut l_all_ordinary = true;

    for c in c_lo..c_hi {
        let (left, right) = blk.split_at_mut((c + 1) * hs);
        let col_c = &mut left[c * hs..(c + 1) * hs];

        for &uv in &col_c[..c] {
            if !uv.is_finite() {
                return None;
            }
            strict_u_nnz += usize::from(uv != 0.0);
        }

        let mut max_abs = 0.0_f64;
        for &v in &col_c[c..hs] {
            let av = v.abs();
            if !av.is_finite() {
                return None;
            }
            if av > max_abs {
                max_abs = av;
            }
        }
        let u_kk = col_c[c];
        let diag_abs = u_kk.abs();
        if max_abs == 0.0 || diag_abs == 0.0 || diag_abs < pivot_tol * max_abs {
            return None;
        }
        u_diag_slice[c - c_lo] = u_kk;

        if c + 1 == hs {
            continue;
        }
        let l_slice = &mut col_c[c + 1..hs];
        if (1.0e-288..=1.0e288).contains(&diag_abs) {
            let inv = 1.0 / u_kk;
            if !(max_abs * inv).is_finite() {
                return None;
            }
            for v in l_slice.iter_mut() {
                *v *= inv;
                l_all_ordinary &= is_ordinary_gemm(*v);
            }
        } else {
            for v in l_slice.iter_mut() {
                *v /= u_kk;
                if !v.is_finite() {
                    return None;
                }
                l_all_ordinary &= is_ordinary_gemm(*v);
            }
        }

        if c + 1 < c_hi {
            let l_tail = &col_c[c + 1..hs];
            let mut rem_slice = &mut right[..(c_hi - (c + 1)) * hs];
            while rem_slice.len() >= 4 * hs {
                let (c0, r1) = rem_slice.split_at_mut(hs);
                let (c1, r2) = r1.split_at_mut(hs);
                let (c2, r3) = r2.split_at_mut(hs);
                let (c3, next) = r3.split_at_mut(hs);
                let (u0, u1, u2, u3) = (-c0[c], -c1[c], -c2[c], -c3[c]);
                if u0 != 0.0 || u1 != 0.0 || u2 != 0.0 || u3 != 0.0 {
                    for (((v0, v1), (v2, v3)), &lv) in c0[c + 1..hs]
                        .iter_mut()
                        .zip(&mut c1[c + 1..hs])
                        .zip(c2[c + 1..hs].iter_mut().zip(&mut c3[c + 1..hs]))
                        .zip(l_tail)
                    {
                        *v0 = lv.mul_add(u0, *v0);
                        *v1 = lv.mul_add(u1, *v1);
                        *v2 = lv.mul_add(u2, *v2);
                        *v3 = lv.mul_add(u3, *v3);
                    }
                }
                rem_slice = next;
            }
            while rem_slice.len() >= hs {
                let (c0, next) = rem_slice.split_at_mut(hs);
                let u0 = -c0[c];
                if u0 != 0.0 {
                    for (v0, &lv) in c0[c + 1..hs].iter_mut().zip(l_tail) {
                        *v0 = lv.mul_add(u0, *v0);
                    }
                }
                rem_slice = next;
            }
        }
    }

    Some((strict_u_nnz, l_all_ordinary))
}

/// FMA-accelerated dense panel LU entry point for multi-column supernode slices (`c_hi - c_lo >= 2`).
#[inline(never)]
fn factor_dense_supernode_fma(
    blk: &mut [f64],
    u_diag_slice: &mut [f64],
    hs: usize,
    col_range: (usize, usize),
    pivot_tol: f64,
) -> Option<(usize, bool)> {
    with_fma(
        #[inline(always)]
        || factor_dense_supernode_body(blk, u_diag_slice, hs, col_range, pivot_tol),
    )
}

/// Execute Stages 2–4 for a single panel `[j0..j1)` (scatter `A_new`, off-panel + wide-prefix
/// ancestor updates, and in-place supernode gather/factor/intra-panel propagation).
///
/// Returns `Ok(Some(in_sup_u_strict_nnz))` on success or `Ok(None)` on static-pivot bail-out.
#[inline(always)]
fn refactor_panel_body(
    sym: &SymbolicLuInner,
    a_values: &[f64],
    pivot_tol: f64,
    panel: (usize, usize, usize, usize, bool),
    dims: (usize, usize, usize),
    lu: &mut SparseLu,
    sc: &mut SupernodalScratch<'_>,
) -> Result<Option<usize>> {
    let (j0, j1, s_cur, s_end, split_wide) = panel;
    let (stride, n_slots, n_touched) = dims;
    let w = j1 - j0;
    let s0_cur = lu.sup_col_ptr[s_cur];

    // Stage 2: Scatter A_new[:, col_perm[j0..j1]] in permuted pivot coordinates.
    for jj in 0..w {
        let k = j0 + jj;
        let bit = 1_u32 << jj;
        let orig_c = sym.col_perm[k];
        let (a_st, a_en) = (sym.a_col_ptr[orig_c], sym.a_col_ptr[orig_c + 1]);
        let col_x = &mut sc.panel_x_raw[jj * stride..jj * stride + n_slots];
        for (pos, (&r_u32, &val)) in sym.a_row_idx[a_st..a_en]
            .iter()
            .zip(&a_values[a_st..a_en])
            .enumerate()
        {
            if !val.is_finite() {
                return Err(Error::NonFiniteInput {
                    name: "values".to_owned(),
                    index: a_st + pos,
                });
            }
            if val == 0.0 {
                continue;
            }
            let piv_r = sc.pinv[r_u32 as usize] as usize;
            let sl = sc.row_to_slot[piv_r];
            if sl == NONE32 || (sc.cand_slots[sl as usize] & bit) == 0 {
                return Ok(None);
            }
            col_x[sl as usize] = val;
        }
    }

    // Stage 3: Sort off-panel ancestors `s_anc < s_cur` into ascending topological order
    // and apply them (+ completed prefix of a split wide supernode, if any) in one batch.
    let mut n_off = 0_usize;
    for &s_u32 in &sc.sup_touched[..n_touched] {
        if (s_u32 as usize) < s_cur {
            sc.panel_reach[n_off] = s_u32;
            n_off += 1;
        }
    }
    sc.panel_reach[..n_off].sort_unstable();

    let wide_prefix =
        (split_wide && j0 > s0_cur).then(|| (s_cur, range_bits_u32(0, w), Some(j0 - s0_cur)));
    if (n_off > 0 || wide_prefix.is_some())
        && !run_ancestor_batch(lu, sc, (stride, n_slots, n_off), wide_prefix)?
    {
        return Ok(None);
    }

    // Stage 4: Gather & factor each supernode (or wide sub-slice) in `s_cur..s_end`.
    let mut panel_strict_u = 0_usize;
    for s in s_cur..s_end {
        let (s0, s1) = (lu.sup_col_ptr[s], lu.sup_col_ptr[s + 1]);
        let ns = s1 - s0;
        let c_lo = s0.max(j0) - s0;
        let c_hi = s1.min(j1) - s0;
        let (r_st, r_en) = (lu.sup_row_ptr[s], lu.sup_row_ptr[s + 1]);
        let hs = r_en - r_st;
        let v_st = lu.sup_val_ptr[s];

        let sup_rel = &mut sc.union_rows_scratch[..hs];
        for (dst, &ri_u32) in sup_rel.iter_mut().zip(&lu.l_sup_row_idx[r_st..r_en]) {
            *dst = sc.row_to_slot[ri_u32 as usize];
        }

        for c in c_lo..c_hi {
            let k = s0 + c;
            let jj = k - j0;
            let col_x = &sc.panel_x_raw[jj * stride..jj * stride + n_slots];
            let (u_st, u_en) = (lu.u_col_ptr[k], lu.u_col_ptr[k + 1]);
            for (dst_u, &ri_u32) in lu.u_values[u_st..u_en]
                .iter_mut()
                .zip(&lu.u_row_idx[u_st..u_en])
            {
                let val = col_x[sc.row_to_slot[ri_u32 as usize] as usize];
                if !val.is_finite() {
                    return Ok(None);
                }
                *dst_u = val;
            }
            let col_base = v_st + c * hs;
            for (dst_m, &sl_u32) in lu.l_sup_vals[col_base..col_base + hs]
                .iter_mut()
                .zip(sup_rel.iter())
            {
                *dst_m = col_x[sl_u32 as usize];
            }
        }

        let blk = &mut lu.l_sup_vals[v_st..v_st + hs * ns];
        let u_diag_slice = &mut lu.u_diag[s0 + c_lo..s0 + c_hi];
        let dense_res = if c_hi - c_lo == 1 {
            factor_dense_supernode_body(blk, u_diag_slice, hs, (c_lo, c_hi), pivot_tol)
        } else {
            factor_dense_supernode_fma(blk, u_diag_slice, hs, (c_lo, c_hi), pivot_tol)
        };
        let Some((strict_u_add, l_all_ordinary)) = dense_res else {
            return Ok(None);
        };
        panel_strict_u += strict_u_add;
        if c_lo == 0 {
            sc.sup_flags[s] = u8::from(l_all_ordinary) * ORDINARY_L21_FLAG;
        } else if !l_all_ordinary {
            sc.sup_flags[s] = 0;
        }

        // Propagate completed supernode `s` to later supernodes inside the same panel.
        if c_hi == ns && s + 1 < s_end && sc.sup_col_mask[s] != 0 {
            let mask = sc.sup_col_mask[s] & range_bits_u32(s1 - j0, w);
            if mask != 0
                && !run_ancestor_batch(lu, sc, (stride, n_slots, 0), Some((s, mask, None)))?
            {
                return Ok(None);
            }
        }
    }
    Ok(Some(panel_strict_u))
}

/// Attempt fail-closed in-place static-pivot supernodal refactorization reusing `lu`'s
/// finalized layout and row permutation.
///
/// Returns `Ok(true)` once finalized (`lu.valid = true`), `Ok(false)` after restoring
/// `sc.row_to_slot` / `sc.sup_col_mask` on any missing fill, pivot violation, overflow, or
/// near-singularity (`lu.valid` stays `false`), or `Err(...)` on non-finite input / arena error.
#[inline(never)]
pub(crate) fn try_refactor_same_pivots(
    sym: &SymbolicLuInner,
    a_values: &[f64],
    pivot_tol: f64,
    lu: &mut SparseLu,
    sc: &mut SupernodalScratch<'_>,
) -> Result<bool> {
    let n = sym.n;
    let n_sup = lu.n_sup;

    // Pre-loop setup in existing scratch slices (0 extra bytes).
    for (k, &orig_r) in lu.row_perm[..n].iter().enumerate() {
        sc.pinv[orig_r] = k as u32;
    }
    for s in 0..n_sup {
        let (s0, s1) = (lu.sup_col_ptr[s], lu.sup_col_ptr[s + 1]);
        sc.col_to_sup[s0..s1].fill(s as u32);
    }
    sc.row_to_slot[..n].fill(NONE32);

    let mut s_cur = 0_usize;
    let mut j0 = 0_usize;
    let mut in_sup_u_strict_nnz = 0_usize;

    while j0 < n {
        while s_cur + 1 < n_sup && lu.sup_col_ptr[s_cur + 1] <= j0 {
            s_cur += 1;
        }
        let s0_cur = lu.sup_col_ptr[s_cur];
        let s1_cur = lu.sup_col_ptr[s_cur + 1];

        let (j1, s_end, split_wide) = if j0 == s0_cur && s1_cur - j0 <= PANEL_W {
            let mut se = s_cur + 1;
            while se < n_sup && lu.sup_col_ptr[se + 1] - j0 <= PANEL_W {
                se += 1;
            }
            (lu.sup_col_ptr[se], se, false)
        } else {
            ((j0 + PANEL_W).min(s1_cur), s_cur + 1, true)
        };
        let w = j1 - j0;

        // Stage 1: Register allowed structural rows of panel [j0..j1) & collect touched ancestors.
        let mut n_slots = 0_usize;
        let mut n_touched = 0_usize;
        for s in s_cur..s_end {
            let c_lo = lu.sup_col_ptr[s].max(j0) - j0;
            let c_hi = lu.sup_col_ptr[s + 1].min(j1) - j0;
            let s_bits = range_bits_u32(c_lo, c_hi);
            let (r_st, r_en) = (lu.sup_row_ptr[s], lu.sup_row_ptr[s + 1]);
            for &piv_r_u32 in &lu.l_sup_row_idx[r_st..r_en] {
                let sl_idx = ensure_panel_slot(sc, &mut n_slots, piv_r_u32);
                sc.cand_slots[sl_idx] |= s_bits;
            }
        }
        for jj in 0..w {
            let k = j0 + jj;
            let bit = 1_u32 << jj;
            let (u_st, u_en) = (lu.u_col_ptr[k], lu.u_col_ptr[k + 1]);
            for &piv_r_u32 in &lu.u_row_idx[u_st..u_en] {
                let sl_idx = ensure_panel_slot(sc, &mut n_slots, piv_r_u32);
                sc.cand_slots[sl_idx] |= bit;

                let s_anc_u32 = sc.col_to_sup[piv_r_u32 as usize];
                let s_anc = s_anc_u32 as usize;
                if sc.sup_col_mask[s_anc] == 0 {
                    sc.sup_touched[n_touched] = s_anc_u32;
                    n_touched += 1;
                }
                sc.sup_col_mask[s_anc] |= bit;
            }
        }

        // Compact odd-cache-line column stride keeping panel_x L1d-resident without set aliasing.
        let padded_odd = (n_slots.div_ceil(8) | 1) * 8;
        let stride = if padded_odd <= n { padded_odd } else { n_slots };
        sc.panel_x_raw[..w * stride].fill(0.0);

        let panel_res = refactor_panel_body(
            sym,
            a_values,
            pivot_tol,
            (j0, j1, s_cur, s_end, split_wide),
            (stride, n_slots, n_touched),
            lu,
            sc,
        );
        cleanup_panel(sc, n_slots, n_touched);
        match panel_res? {
            Some(add) => in_sup_u_strict_nnz += add,
            None => return Ok(false),
        }
        j0 = j1;
    }

    // Stage 5: Global singularity guard + compensated `log_abs_det` and exact `det_sign`.
    let (mut max_diag, mut min_diag) = (0.0_f64, f64::INFINITY);
    for &d in &lu.u_diag[..n] {
        let ad = d.abs();
        if !ad.is_finite() {
            return Ok(false);
        }
        (max_diag, min_diag) = (max_diag.max(ad), min_diag.min(ad));
    }
    if max_diag == 0.0 || min_diag <= (n as f64) * f64::EPSILON * max_diag {
        return Ok(false);
    }

    let mut acc = ExactAccumulator::new();
    let mut sign: i8 = perm_cycle_parity_u32(&lu.row_perm, sc.dfs_stack) * sym.col_parity;
    for &d in &lu.u_diag[..n] {
        if d < 0.0 {
            sign = -sign;
        }
        acc.add(d.abs().ln());
    }
    let Ok(log_abs_det) = acc.try_finalize() else {
        return Ok(false);
    };

    lu.nnz_u_total = n + lu.u_values.len() + in_sup_u_strict_nnz;
    lu.log_abs_det = log_abs_det;
    lu.det_sign = sign;
    lu.valid = true;
    Ok(true)
}
