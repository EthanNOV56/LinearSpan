//! Stage 2 supernode-to-panel update (`panel_bmod_fma`) with SoA L1d-resident panel
//! columns, ordinary-range GEMM guarding (`ORDINARY_L21_FLAG`), zero-bounds-check
//! unit-stride `4 × 2` column-major FMA microkernel, and targeted pruning capture.

use linearspan_blas::blas1::with_fma;
use linearspan_blas::blas3::gemm_into_with_frame;
use linearspan_core::{Error, MatMut, MatRef, Par, Result};

use super::factor::{SupernodalFactorMut, SupernodalScratch};
use super::panel::{MAX_SUP_W, PANEL_W, PanelSlots, borrow_2_cols_mut, ensure_col_init};
use super::symbolic::NONE32;

/// `sup_flags[s]` bit 0: last column of supernode `s` structurally covers all off-diagonal rows.
pub(super) const FULL_LAST_COL_FLAG: u8 = 0x01;

/// `sup_flags[s]` bit 1: every nonzero entry in `L_21` of supernode `s` lies in `[2^-280, 2^280)`.
pub(super) const ORDINARY_L21_FLAG: u8 = 0x02;

/// Portable BLAS-3 GEMM crossover matching SIMD microkernel tile dimensions (`MC` / `MR`).
pub(super) const BLAS3_GEMM_MIN_M: usize = 24;
pub(super) const BLAS3_GEMM_MIN_FMAS: usize = 2048;

const GEMM_ORDINARY_FIRST: u64 = (1023 - 280) << 52;
const GEMM_ORDINARY_END: u64 = (1023 + 280) << 52;

/// Exact match to `linearspan_blas::products::ordinary`: `v == 0.0` or `2^-280 <= |v| < 2^280`.
#[inline(always)]
pub(super) const fn is_ordinary_gemm(v: f64) -> bool {
    let bits = v.to_bits() & (u64::MAX >> 1);
    (bits == 0) | (bits.wrapping_sub(GEMM_ORDINARY_FIRST) < GEMM_ORDINARY_END - GEMM_ORDINARY_FIRST)
}

/// Zero-bounds-check, overwrite-initialized unit-stride `4`-column (`L_21`) × `2`-RHS (`u_seg`)
/// column-major FMA microkernel running inside `panel_bmod_fma`'s hoisted `with_fma`.
///
/// Splits the 4-term inner product into two independent 2-deep FMA chains to halve latency.
#[inline(always)]
pub(super) fn l21_mul_useg_col_major(
    l21_base: &[f64],
    hs: usize,
    ms: usize,
    ns_eff: usize,
    u_seg: &[f64],
    k_act: usize,
    out: &mut [f64],
) {
    let mut a = 0_usize;
    while a + 2 <= k_act {
        let (out0, rest) = out[a * ms..].split_at_mut(ms);
        let out1 = &mut rest[..ms];
        let u0 = &u_seg[a * ns_eff..(a + 1) * ns_eff];
        let u1 = &u_seg[(a + 1) * ns_eff..(a + 2) * ns_eff];
        let mut init = false;

        let mut c = 0_usize;
        while c + 4 <= ns_eff {
            let (b00, b10, b20, b30) = (u0[c], u0[c + 1], u0[c + 2], u0[c + 3]);
            let (b01, b11, b21, b31) = (u1[c], u1[c + 1], u1[c + 2], u1[c + 3]);
            if b00 != 0.0
                || b10 != 0.0
                || b20 != 0.0
                || b30 != 0.0
                || b01 != 0.0
                || b11 != 0.0
                || b21 != 0.0
                || b31 != 0.0
            {
                let (l0c, l0r) = l21_base[c * hs..c * hs + ms].as_chunks::<4>();
                let (l1c, l1r) = l21_base[(c + 1) * hs..(c + 1) * hs + ms].as_chunks::<4>();
                let (l2c, l2r) = l21_base[(c + 2) * hs..(c + 2) * hs + ms].as_chunks::<4>();
                let (l3c, l3r) = l21_base[(c + 3) * hs..(c + 3) * hs + ms].as_chunks::<4>();
                let (c0, r0) = out0.as_chunks_mut::<4>();
                let (c1, r1) = out1.as_chunks_mut::<4>();
                if !init {
                    for (((d0, d1), (v0, v1)), (v2, v3)) in c0
                        .iter_mut()
                        .zip(c1.iter_mut())
                        .zip(l0c.iter().zip(l1c))
                        .zip(l2c.iter().zip(l3c))
                    {
                        for lane in 0..4 {
                            d0[lane] = v1[lane].mul_add(b10, v0[lane] * b00)
                                + v3[lane].mul_add(b30, v2[lane] * b20);
                            d1[lane] = v1[lane].mul_add(b11, v0[lane] * b01)
                                + v3[lane].mul_add(b31, v2[lane] * b21);
                        }
                    }
                    for (((d0, d1), (&v0, &v1)), (&v2, &v3)) in r0
                        .iter_mut()
                        .zip(r1.iter_mut())
                        .zip(l0r.iter().zip(l1r))
                        .zip(l2r.iter().zip(l3r))
                    {
                        *d0 = v1.mul_add(b10, v0 * b00) + v3.mul_add(b30, v2 * b20);
                        *d1 = v1.mul_add(b11, v0 * b01) + v3.mul_add(b31, v2 * b21);
                    }
                    init = true;
                } else {
                    for (((d0, d1), (v0, v1)), (v2, v3)) in c0
                        .iter_mut()
                        .zip(c1.iter_mut())
                        .zip(l0c.iter().zip(l1c))
                        .zip(l2c.iter().zip(l3c))
                    {
                        for lane in 0..4 {
                            d0[lane] = v1[lane].mul_add(b10, v0[lane].mul_add(b00, d0[lane]))
                                + v3[lane].mul_add(b30, v2[lane] * b20);
                            d1[lane] = v1[lane].mul_add(b11, v0[lane].mul_add(b01, d1[lane]))
                                + v3[lane].mul_add(b31, v2[lane] * b21);
                        }
                    }
                    for (((d0, d1), (&v0, &v1)), (&v2, &v3)) in r0
                        .iter_mut()
                        .zip(r1.iter_mut())
                        .zip(l0r.iter().zip(l1r))
                        .zip(l2r.iter().zip(l3r))
                    {
                        *d0 = v1.mul_add(b10, v0.mul_add(b00, *d0)) + v3.mul_add(b30, v2 * b20);
                        *d1 = v1.mul_add(b11, v0.mul_add(b01, *d1)) + v3.mul_add(b31, v2 * b21);
                    }
                }
            }
            c += 4;
        }
        while c < ns_eff {
            let (b0, b1) = (u0[c], u1[c]);
            if b0 != 0.0 || b1 != 0.0 {
                let lc = &l21_base[c * hs..c * hs + ms];
                if !init {
                    for ((d0, d1), &lv) in out0.iter_mut().zip(out1.iter_mut()).zip(lc) {
                        *d0 = lv * b0;
                        *d1 = lv * b1;
                    }
                    init = true;
                } else {
                    for ((d0, d1), &lv) in out0.iter_mut().zip(out1.iter_mut()).zip(lc) {
                        *d0 = lv.mul_add(b0, *d0);
                        *d1 = lv.mul_add(b1, *d1);
                    }
                }
            }
            c += 1;
        }
        if !init {
            out0.fill(0.0);
            out1.fill(0.0);
        }
        a += 2;
    }

    if a < k_act {
        let out0 = &mut out[a * ms..(a + 1) * ms];
        let u0 = &u_seg[a * ns_eff..(a + 1) * ns_eff];
        let mut init = false;
        let mut c = 0_usize;
        while c + 4 <= ns_eff {
            let (b0, b1, b2, b3) = (u0[c], u0[c + 1], u0[c + 2], u0[c + 3]);
            if b0 != 0.0 || b1 != 0.0 || b2 != 0.0 || b3 != 0.0 {
                let (l0c, l0r) = l21_base[c * hs..c * hs + ms].as_chunks::<4>();
                let (l1c, l1r) = l21_base[(c + 1) * hs..(c + 1) * hs + ms].as_chunks::<4>();
                let (l2c, l2r) = l21_base[(c + 2) * hs..(c + 2) * hs + ms].as_chunks::<4>();
                let (l3c, l3r) = l21_base[(c + 3) * hs..(c + 3) * hs + ms].as_chunks::<4>();
                let (c0, r0) = out0.as_chunks_mut::<4>();
                if !init {
                    for ((d0, (v0, v1)), (v2, v3)) in c0
                        .iter_mut()
                        .zip(l0c.iter().zip(l1c))
                        .zip(l2c.iter().zip(l3c))
                    {
                        for lane in 0..4 {
                            d0[lane] = v1[lane].mul_add(b1, v0[lane] * b0)
                                + v3[lane].mul_add(b3, v2[lane] * b2);
                        }
                    }
                    for ((d0, (&v0, &v1)), (&v2, &v3)) in r0
                        .iter_mut()
                        .zip(l0r.iter().zip(l1r))
                        .zip(l2r.iter().zip(l3r))
                    {
                        *d0 = v1.mul_add(b1, v0 * b0) + v3.mul_add(b3, v2 * b2);
                    }
                    init = true;
                } else {
                    for ((d0, (v0, v1)), (v2, v3)) in c0
                        .iter_mut()
                        .zip(l0c.iter().zip(l1c))
                        .zip(l2c.iter().zip(l3c))
                    {
                        for lane in 0..4 {
                            d0[lane] = v1[lane].mul_add(b1, v0[lane].mul_add(b0, d0[lane]))
                                + v3[lane].mul_add(b3, v2[lane] * b2);
                        }
                    }
                    for ((d0, (&v0, &v1)), (&v2, &v3)) in r0
                        .iter_mut()
                        .zip(l0r.iter().zip(l1r))
                        .zip(l2r.iter().zip(l3r))
                    {
                        *d0 = v1.mul_add(b1, v0.mul_add(b0, *d0)) + v3.mul_add(b3, v2 * b2);
                    }
                }
            }
            c += 4;
        }
        while c < ns_eff {
            let b0 = u0[c];
            if b0 != 0.0 {
                let lc = &l21_base[c * hs..c * hs + ms];
                if !init {
                    for (d0, &lv) in out0.iter_mut().zip(lc) {
                        *d0 = lv * b0;
                    }
                    init = true;
                } else {
                    for (d0, &lv) in out0.iter_mut().zip(lc) {
                        *d0 = lv.mul_add(b0, *d0);
                    }
                }
            }
            c += 1;
        }
        if !init {
            out0.fill(0.0);
        }
    }
}

/// Cold IEEE-754 gradual-underflow fallback for column-major `L_21 * U_seg` if `gemm_into_with_frame`
/// unexpectedly reports `NumericalInstability`. Rejects genuine overflow to `±Inf`/`NaN`.
#[cold]
#[inline(never)]
pub(super) fn gemm_gradual_fallback_col_major(
    l21_base: &[f64],
    hs: usize,
    ms: usize,
    ns_eff: usize,
    u_seg: &[f64],
    out: &mut [f64],
    k_act: usize,
) -> Result<()> {
    for a in 0..k_act {
        let dst = &mut out[a * ms..(a + 1) * ms];
        let u_col = &u_seg[a * ns_eff..(a + 1) * ns_eff];
        dst.fill(0.0);
        for (c, &uc) in u_col.iter().enumerate() {
            if uc != 0.0 {
                let lc = &l21_base[c * hs..c * hs + ms];
                for (d, &lv) in dst.iter_mut().zip(lc) {
                    *d = lv.mul_add(uc, *d);
                }
            }
        }
        if dst.iter().any(|v| !v.is_finite()) {
            return Err(Error::NumericalInstability {
                detail: "SparseLu supernodal Schur update overflowed".to_owned(),
            });
        }
    }
    Ok(())
}

/// Stage 2: SoA supernode-to-panel update (`panel_bmod_fma`) in topological order.
///
/// Records prunable off-panel `(s_anc, prune_mask)` pairs in `sc.dfs_cursor[..n_bmod_prune]`
/// and `sc.panel_reach[..n_bmod_prune]` and returns `Ok(n_bmod_prune)`.
#[inline(never)]
pub(super) fn panel_bmod_fma(
    panel_meta: (usize, usize, usize, usize),
    slots: &mut PanelSlots<'_>,
    panel_u_len: &mut [usize; PANEL_W],
    fac: &SupernodalFactorMut<'_>,
    sc: &mut SupernodalScratch<'_>,
) -> Result<usize> {
    let (n, j0, reach_len, n_touched) = panel_meta;
    panel_u_len.fill(0);

    let sup_col_ptr = &*fac.sup_col_ptr;
    let sup_row_ptr = &*fac.sup_row_ptr;
    let l_sup_row_idx = fac.l_sup_row_idx.as_slice();
    let sup_val_ptr = &*fac.sup_val_ptr;
    let l_sup_vals = fac.l_sup_vals.as_slice();

    let panel_reach = &mut *sc.panel_reach;
    let sup_col_mask = &mut *sc.sup_col_mask;
    let sup_flags = &*sc.sup_flags;
    let sup_prune_end = &*sc.sup_prune_end;
    let dfs_cursor = &mut *sc.dfs_cursor;
    let panel_ul_rows = &mut *sc.panel_ul_rows;
    let panel_ul_vals = &mut *sc.panel_ul_vals;
    let u_seg_buf = &mut *sc.u_seg_buf;
    let gemm_buf = &mut *sc.gemm_buf;
    let rel_slots_buf = &mut *sc.union_rows_scratch;
    let blas_frame = &mut sc.blas_frame;
    let mut n_bmod_prune = 0_usize;

    let res = with_fma(
        #[inline(always)]
        || -> Result<()> {
            for &s_u32 in panel_reach[..reach_len].iter().rev() {
                let s_id = s_u32 as usize;
                let orig_mask = sup_col_mask[s_id];
                if orig_mask == 0 {
                    continue;
                }

                let (s0, s1) = (sup_col_ptr[s_id], sup_col_ptr[s_id + 1]);
                let ns = s1 - s0;
                let (r_st, r_en) = (sup_row_ptr[s_id], sup_row_ptr[s_id + 1]);
                let hs = r_en - r_st;
                let ms = hs - ns;
                let v_st = sup_val_ptr[s_id];

                let mut active_buf = [0_u8; PANEL_W];
                let mut k_act = 0_usize;
                let mut mask = orig_mask;
                while mask != 0 {
                    active_buf[k_act] = mask.trailing_zeros() as u8;
                    k_act += 1;
                    mask &= mask - 1;
                }
                let active_cols = &active_buf[..k_act];

                // --- Singleton supernode (`ns == 1`, SoA L1d-resident) ---
                if ns == 1 {
                    let piv_slot = slots.row_to_slot[l_sup_row_idx[r_st] as usize];
                    if piv_slot == NONE32 {
                        continue;
                    }
                    let slot = piv_slot as usize;
                    if (slots.slot_nz_mask[slot] & orig_mask) == 0 {
                        continue;
                    }
                    let mut nz_cols = [0_u8; PANEL_W];
                    let mut nz_vals = [0.0_f64; PANEL_W];
                    let (mut k_nz, mut nz_mask) = (0_usize, 0_u32);
                    for &jj_u8 in active_cols {
                        let jj = jj_u8 as usize;
                        let bit = 1_u32 << jj;
                        if (slots.slot_nz_mask[slot] & bit) == 0 {
                            continue;
                        }
                        let col_x = ensure_col_init(
                            slots.panel_x_raw,
                            &mut slots.col_init_len,
                            n,
                            jj,
                            slots.n_slots,
                        );
                        let u_jk = col_x[slot];
                        col_x[slot] = 0.0;
                        if !u_jk.is_finite() {
                            return Err(Error::NumericalInstability {
                                detail: format!(
                                    "SparseLu produced non-finite U entry at ({s0}, {})",
                                    j0 + jj
                                ),
                            });
                        }
                        if u_jk != 0.0 {
                            let pos = jj * n + panel_u_len[jj];
                            panel_ul_rows[pos] = s0 as u32;
                            panel_ul_vals[pos] = u_jk;
                            panel_u_len[jj] += 1;
                            nz_cols[k_nz] = jj_u8;
                            nz_vals[k_nz] = u_jk;
                            k_nz += 1;
                            nz_mask |= bit;
                        }
                    }
                    slots.slot_nz_mask[slot] &= !orig_mask;

                    if k_nz > 0 {
                        if (sup_flags[s_id] & FULL_LAST_COL_FLAG) != 0
                            && sup_prune_end[s_id] == r_en
                        {
                            dfs_cursor[n_bmod_prune] = s_id as u32;
                            sup_col_mask[s_id] = nz_mask;
                            n_bmod_prune += 1;
                        }
                        if ms > 0 {
                            let off_rows = &l_sup_row_idx[r_st + 1..r_en];
                            let off_vals = &l_sup_vals[v_st + 1..v_st + hs];
                            let rel_slots = &mut rel_slots_buf[..ms];
                            for (dst_s, &ri_u32) in rel_slots.iter_mut().zip(off_rows) {
                                let sl = slots.ensure_slot(ri_u32 as usize);
                                *dst_s = sl as u32;
                                slots.slot_nz_mask[sl] |= nz_mask;
                            }
                            let n_sl = slots.n_slots;
                            for (&jj_u8, &u_val) in nz_cols[..k_nz].iter().zip(&nz_vals[..k_nz]) {
                                let col_x = ensure_col_init(
                                    slots.panel_x_raw,
                                    &mut slots.col_init_len,
                                    n,
                                    jj_u8 as usize,
                                    n_sl,
                                );
                                let neg_u = -u_val;
                                for (&sl_u32, &lij) in rel_slots.iter().zip(off_vals) {
                                    let sl = sl_u32 as usize;
                                    col_x[sl] = lij.mul_add(neg_u, col_x[sl]);
                                }
                            }
                        }
                    }
                    continue;
                }

                // --- Multi-column supernode (`ns >= 2`): fused 1-pass SoA gather + TRSM + emit ---
                let mut piv_slots = [0_u32; MAX_SUP_W];
                let mut first_nz_c = ns;
                for (c, (&orig_piv_u32, dst_ps)) in l_sup_row_idx[r_st..r_st + ns]
                    .iter()
                    .zip(&mut piv_slots[..ns])
                    .enumerate()
                {
                    let ps = slots.row_to_slot[orig_piv_u32 as usize];
                    *dst_ps = ps;
                    if ps != NONE32
                        && (slots.slot_nz_mask[ps as usize] & orig_mask) != 0
                        && first_nz_c == ns
                    {
                        first_nz_c = c;
                    }
                }
                if first_nz_c == ns {
                    continue;
                }

                let block = &l_sup_vals[v_st..v_st + hs * ns];
                let ns_eff = ns - first_nz_c;
                let u_seg = &mut u_seg_buf[..ns_eff * k_act];

                let mut any_solved_nz = false;
                let mut last_col_nz_mask = 0_u32;
                let track_last_col = (sup_flags[s_id] & FULL_LAST_COL_FLAG) != 0;
                let mut all_u_ordinary = (sup_flags[s_id] & ORDINARY_L21_FLAG) != 0;

                for (a, &jj_u8) in active_cols.iter().enumerate() {
                    let jj = jj_u8 as usize;
                    let bit = 1_u32 << jj;
                    let col_x = ensure_col_init(
                        slots.panel_x_raw,
                        &mut slots.col_init_len,
                        n,
                        jj,
                        slots.n_slots,
                    );
                    let u_col = &mut u_seg[a * ns_eff..(a + 1) * ns_eff];
                    let mut col_first = ns_eff;
                    for (c_eff, &ps) in piv_slots[first_nz_c..ns].iter().enumerate() {
                        let v = if ps != NONE32 && (slots.slot_nz_mask[ps as usize] & bit) != 0 {
                            let sl = ps as usize;
                            let val = col_x[sl];
                            col_x[sl] = 0.0;
                            val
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

                    let mut pos = jj * n + panel_u_len[jj];
                    for c_eff in col_first..ns_eff {
                        let val_u = u_col[c_eff];
                        if !val_u.is_finite() {
                            return Err(Error::NumericalInstability {
                                detail: format!(
                                    "SparseLu produced non-finite U entry at ({}, {})",
                                    s0 + first_nz_c + c_eff,
                                    j0 + jj
                                ),
                            });
                        }
                        if val_u != 0.0 {
                            all_u_ordinary &= is_ordinary_gemm(val_u);
                            panel_ul_rows[pos] = (s0 + first_nz_c + c_eff) as u32;
                            panel_ul_vals[pos] = val_u;
                            pos += 1;
                            any_solved_nz = true;
                            if c_eff + 1 < ns_eff {
                                let c = first_nz_c + c_eff;
                                let col_l = &block[c * hs + c + 1..c * hs + ns];
                                let nxc = -val_u;
                                for (dst, &l_rc) in u_col[c_eff + 1..].iter_mut().zip(col_l) {
                                    *dst = l_rc.mul_add(nxc, *dst);
                                }
                            }
                        }
                    }
                    panel_u_len[jj] = pos - jj * n;
                    if track_last_col && u_col[ns_eff - 1] != 0.0 {
                        last_col_nz_mask |= bit;
                    }
                }
                for &ps in &piv_slots[first_nz_c..ns] {
                    if ps != NONE32 {
                        slots.slot_nz_mask[ps as usize] &= !orig_mask;
                    }
                }

                if last_col_nz_mask != 0 && sup_prune_end[s_id] == r_en {
                    dfs_cursor[n_bmod_prune] = s_id as u32;
                    sup_col_mask[s_id] = last_col_nz_mask;
                    n_bmod_prune += 1;
                }
                if ms == 0 || !any_solved_nz {
                    continue;
                }

                // Compute column-major `gemm_slice = L_21 * u_seg` (`ms × k_act`).
                let l21_base = &block[first_nz_c * hs + ns..];
                let gemm_slice = &mut gemm_buf[..ms * k_act];
                if all_u_ordinary
                    && ms >= BLAS3_GEMM_MIN_M
                    && k_act >= 2
                    && ms.saturating_mul(ns_eff).saturating_mul(k_act) >= BLAS3_GEMM_MIN_FMAS
                {
                    let l21_ref = MatRef::from_strided_slice(l21_base, ms, ns_eff, 1, hs)?;
                    let u_seg_ref = MatRef::from_col_major_slice(u_seg, ns_eff, k_act)?;
                    let temp_mut = MatMut::from_col_major_slice_mut(gemm_slice, ms, k_act)?;
                    match gemm_into_with_frame(
                        0.0,
                        temp_mut,
                        1.0,
                        l21_ref,
                        u_seg_ref,
                        Par::Seq,
                        blas_frame.reborrow(),
                    ) {
                        Ok(()) => {}
                        Err(Error::NumericalInstability { .. }) => {
                            gemm_gradual_fallback_col_major(
                                l21_base, hs, ms, ns_eff, u_seg, gemm_slice, k_act,
                            )?;
                        }
                        Err(e) => return Err(e),
                    }
                } else {
                    l21_mul_useg_col_major(l21_base, hs, ms, ns_eff, u_seg, k_act, gemm_slice);
                    if !all_u_ordinary && !gemm_slice.iter().all(|v| v.is_finite()) {
                        return Err(Error::NumericalInstability {
                            detail: "SparseLu supernodal Schur update overflowed".to_owned(),
                        });
                    }
                }

                // Pre-map `off_rows` once + SoA 2-column L1d-resident branchless scatter.
                let off_rows = &l_sup_row_idx[r_st + ns..r_en];
                let rel_slots = &mut rel_slots_buf[..ms];
                for (dst_s, &ri_u32) in rel_slots.iter_mut().zip(off_rows) {
                    *dst_s = slots.ensure_slot(ri_u32 as usize) as u32;
                }
                if last_col_nz_mask != 0 {
                    for &sl in rel_slots.iter() {
                        slots.slot_nz_mask[sl as usize] |= last_col_nz_mask;
                    }
                }
                let n_sl = slots.n_slots;
                for &jj_u8 in active_cols {
                    let _ = ensure_col_init(
                        slots.panel_x_raw,
                        &mut slots.col_init_len,
                        n,
                        jj_u8 as usize,
                        n_sl,
                    );
                }

                let mut a = 0_usize;
                while a + 2 <= k_act {
                    let (jc0, jc1) = (active_cols[a] as usize, active_cols[a + 1] as usize);
                    let (b0, b1) = (1_u32 << jc0, 1_u32 << jc1);
                    let src0 = &gemm_slice[a * ms..(a + 1) * ms];
                    let src1 = &gemm_slice[(a + 1) * ms..(a + 2) * ms];
                    let (dst0, dst1) = borrow_2_cols_mut(slots.panel_x_raw, n, n_sl, jc0, jc1);
                    for (&sl_u32, (&v0, &v1)) in rel_slots.iter().zip(src0.iter().zip(src1)) {
                        let sl = sl_u32 as usize;
                        dst0[sl] -= v0;
                        dst1[sl] -= v1;
                        slots.slot_nz_mask[sl] |=
                            (u32::from(v0 != 0.0) * b0) | (u32::from(v1 != 0.0) * b1);
                    }
                    a += 2;
                }
                if a < k_act {
                    let jc = active_cols[a] as usize;
                    let bc = 1_u32 << jc;
                    let src = &gemm_slice[a * ms..(a + 1) * ms];
                    let dst = &mut slots.panel_x_raw[jc * n..jc * n + n_sl];
                    for (&sl_u32, &v) in rel_slots.iter().zip(src) {
                        let sl = sl_u32 as usize;
                        dst[sl] -= v;
                        slots.slot_nz_mask[sl] |= u32::from(v != 0.0) * bc;
                    }
                }
            }
            Ok(())
        },
    );

    // Snapshot targeted pruning masks into idle `panel_reach[..n_bmod_prune]` before zeroing `sup_col_mask`.
    for idx in 0..n_bmod_prune {
        let s_id = dfs_cursor[idx] as usize;
        panel_reach[idx] = sup_col_mask[s_id];
    }
    for &s_u32 in &sc.sup_touched[..n_touched] {
        sup_col_mask[s_u32 as usize] = 0;
    }
    res.map(|()| n_bmod_prune)
}
