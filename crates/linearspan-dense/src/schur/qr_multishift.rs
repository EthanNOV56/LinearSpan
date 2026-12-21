//! Small-bulge multi-shift Francis QR sweep (`LAPACK dlaqr5`) and multi-shift + AED driver
//! (`LAPACK dlaqr0`).

use linearspan_blas::{
    apply_givens_cols, apply_givens_rows, blas1::with_fma, blas3::gemm_workspace_bytes,
};
use linearspan_core::{Error, MatMut, MatRef, Par, Result, Workspace, WorkspaceFrame};

use crate::scale_by_pow2_exp;

use super::{
    EXCEPTIONAL_DAT1, EXCEPTIONAL_DAT2,
    aed::aggressive_early_deflation,
    can_deflate_subdiag, checked_scale,
    dlahqr::{
        DLAHQR_CROSSOVER, MAX_ITERS_PER_EIG, apply_bulge_slice, converge_block_in_place_fallback,
        converge_small_block_windowed, fast_reflector_2, fast_reflector_3,
    },
    panel_gemm_with_frame, solve_2x2, verify_imaginary_part,
};

/// Maximum sliding diagonal window width `w` in `multishift_qr_sweep` (`dlaqr5`).
const BULGE_WIN_MAX: usize = 80;

/// Maximum bulges per packet in `multishift_qr_sweep` (`b <= 16` -> up to `32` shifts in a single
/// packet, spanning `3*(b - 1) + 4 <= 49` rows inside `BULGE_WIN_MAX = 80`).
const MAX_PACKET_BULGES: usize = 16;

/// Percentage of AED window deflation above which `dlaqr0` immediately re-enters AED without
/// paying for a full multi-shift QR sweep (`LAPACK NIBBLE = 14`).
const AED_NIBBLE_PERCENT: usize = 14;

/// Stagnant multi-shift sweep interval for Wilkinson exceptional shifts (`LAPACK KEXSH = 6`).
const EXCEPTIONAL_SWEEP_PERIOD: usize = 6;

/// Target `(num_shifts, aed_window)` schedule as a smooth portable function of active dimension `m`
/// (following Braman–Byers–Mathias 2002 / LAPACK `ilaenv` `ISPEC = 14, 15`).
#[inline]
pub(super) const fn shift_and_aed_schedule(m: usize) -> (usize, usize) {
    if m <= DLAHQR_CROSSOVER {
        (2, 0)
    } else if m < 150 {
        (16, 24)
    } else if m < 590 {
        (32, 48)
    } else if m < 3000 {
        (64, 96)
    } else {
        (128, 192)
    }
}

/// Exact 64-byte aligned [`WorkspaceFrame`] byte budget needed by [`schur_qr_driver_in_frame`]
/// on an $n \times n$ matrix, accounting separately for every individual `try_alloc` checkout
/// and recursive nested AED child frames.
pub(super) fn qr_multishift_workspace_bytes(n: usize, par: Par) -> Result<usize> {
    if n <= 1 {
        return Ok(0);
    }
    let overflow = || Error::AllocationFailed {
        bytes: usize::MAX,
        align: 64,
    };

    if n <= DLAHQR_CROSSOVER {
        let nn = n.checked_mul(n).ok_or_else(overflow)?;
        let sq = Workspace::bytes_for::<f64>(nn)?;
        let gemm = gemm_workspace_bytes(n, n, n, par)?;
        return sq
            .checked_mul(3)
            .and_then(|b| b.checked_add(gemm))
            .ok_or_else(overflow);
    }

    let (_, nw_top) = shift_and_aed_schedule(n);
    let shift_cap = nw_top.max(8);
    let shifts_bytes = Workspace::bytes_for::<f64>(shift_cap)?
        .checked_mul(2)
        .ok_or_else(overflow)?;

    // Branch 1: `converge_small_block_windowed` on `m <= DLAHQR_CROSSOVER`.
    let d_cap = DLAHQR_CROSSOVER;
    let d_sq_bytes = Workspace::bytes_for::<f64>(d_cap * d_cap)?;
    let d_tmp_bytes = Workspace::bytes_for::<f64>(n.checked_mul(d_cap).ok_or_else(overflow)?)?;
    let d_gemm_bytes = gemm_workspace_bytes(n, n, d_cap, par)?;
    let small_branch = d_sq_bytes
        .checked_mul(2)
        .and_then(|b| b.checked_add(d_tmp_bytes))
        .and_then(|b| b.checked_add(d_gemm_bytes))
        .ok_or_else(overflow)?;

    // Branch 2: `aggressive_early_deflation` on `nw <= nw_top`.
    let nw_sq = nw_top.checked_mul(nw_top).ok_or_else(overflow)?;
    let aed_mats = Workspace::bytes_for::<f64>(nw_sq)?
        .checked_mul(2)
        .ok_or_else(overflow)?;
    let aed_child = if nw_top > DLAHQR_CROSSOVER {
        qr_multishift_workspace_bytes(nw_top, par)?
    } else {
        0
    };
    let aed_hess_restore = Workspace::bytes_for::<f64>(nw_top)?
        .checked_mul(2)
        .ok_or_else(overflow)?;
    let aed_gemm_tmp = Workspace::bytes_for::<f64>(n.checked_mul(nw_top).ok_or_else(overflow)?)?;
    let aed_gemm = gemm_workspace_bytes(n, n, nw_top, par)?;
    let aed_offdiag = aed_gemm_tmp.checked_add(aed_gemm).ok_or_else(overflow)?;
    let aed_branch = aed_mats
        .checked_add(aed_child.max(aed_hess_restore).max(aed_offdiag))
        .ok_or_else(overflow)?;

    // Branch 3: `multishift_qr_sweep` (`dlaqr5`) on `w <= BULGE_WIN_MAX.min(n)`.
    let w_cap = BULGE_WIN_MAX.min(n);
    let w_sq_bytes = Workspace::bytes_for::<f64>(w_cap * w_cap)?;
    let w_tmp_bytes = Workspace::bytes_for::<f64>(n.checked_mul(w_cap).ok_or_else(overflow)?)?;
    let w_gemm_bytes = gemm_workspace_bytes(n, n, w_cap, par)?;
    let sweep_branch = w_sq_bytes
        .checked_mul(2)
        .and_then(|b| b.checked_add(w_tmp_bytes))
        .and_then(|b| b.checked_add(w_gemm_bytes))
        .ok_or_else(overflow)?;

    shifts_bytes
        .checked_add(small_branch.max(aed_branch).max(sweep_branch))
        .ok_or_else(overflow)
}

/// Pair real shifts by adjacent value and preserve conjugate pairs `(re, +im), (re, -im)` in place
/// so every double-shift bulge `(2*p, 2*p + 1)` receives either a true conjugate pair or two
/// nearby real shifts (`LAPACK dlaqr5` shift pairing). Returns the even shift count `2 * nb`.
fn pair_shifts_in_place(shifts_re: &mut [f64], shifts_im: &mut [f64]) -> usize {
    let n_raw = shifts_re.len().min(shifts_im.len());
    let mut i = 0_usize;
    while i < n_raw {
        if shifts_im[i] != 0.0 {
            if i + 1 < n_raw
                && shifts_im[i + 1] == -shifts_im[i]
                && shifts_re[i + 1] == shifts_re[i]
            {
                i += 2;
                continue;
            }
            shifts_im[i] = 0.0;
        }
        i += 1;
    }

    let mut write_pair = 0_usize;
    let mut idx = 0_usize;
    while idx < n_raw {
        if shifts_im[idx] != 0.0 && idx + 1 < n_raw {
            if idx != write_pair {
                let r0 = shifts_re[idx];
                let i0 = shifts_im[idx];
                let r1 = shifts_re[idx + 1];
                let i1 = shifts_im[idx + 1];
                for k in (write_pair..idx).rev() {
                    shifts_re[k + 2] = shifts_re[k];
                    shifts_im[k + 2] = shifts_im[k];
                }
                shifts_re[write_pair] = r0;
                shifts_im[write_pair] = i0;
                shifts_re[write_pair + 1] = r1;
                shifts_im[write_pair + 1] = i1;
            }
            write_pair += 2;
            idx += 2;
        } else {
            idx += 1;
        }
    }

    let reals = &mut shifts_re[write_pair..n_raw];
    reals.sort_by(|a, b| b.total_cmp(a));
    for im in &mut shifts_im[write_pair..n_raw] {
        *im = 0.0;
    }

    (n_raw / 2) * 2
}

/// Compute the normalized length-3 implicit double-shift introduction vector `v` (`LAPACK dlaqr1`)
/// at the top-left $3 \times 2$ corner of `h_win` (stride `w`).
#[inline(always)]
fn dlaqr1_intro_vector(
    h_win: &[f64],
    w: usize,
    rt1r: f64,
    rt1i: f64,
    rt2r: f64,
    rt2i: f64,
) -> [f64; 3] {
    let h00 = h_win[0];
    let h10 = h_win[1];
    let h01 = h_win[w];
    let h11 = h_win[w + 1];
    let h21 = h_win[w + 2];
    let s = (h00 - rt2r).abs() + rt2i.abs() + h10.abs();
    if s == 0.0 {
        return [0.0, 0.0, 0.0];
    }
    let h21s = h10 / s;
    let mut v0 = h21s * h01 + (h00 - rt1r) * ((h00 - rt2r) / s) - rt1i * (rt2i / s);
    let mut v1 = h21s * (h00 + h11 - rt1r - rt2r);
    let mut v2 = h21s * h21;
    let s_norm = v0.abs() + v1.abs() + v2.abs();
    if s_norm > 0.0 {
        v0 /= s_norm;
        v1 /= s_norm;
        v2 /= s_norm;
    }
    [v0, v1, v2]
}

/// Chase one packet of `b` (`1 <= b <= MAX_PACKET_BULGES`, `3 * b + 2 <= hi - lo`) tightly coupled
/// $3 \times 3$ bulges from `lo` to `hi` through sliding L1-cache diagonal windows of size
/// `w <= BULGE_WIN_MAX`, flushing off-diagonal updates via BLAS-3 GEMM (`LAPACK dlaqr5`).
#[allow(
    clippy::too_many_arguments,
    reason = "Internal dlaqr5 packet sweep passes active bounds, paired shifts, and pre-allocated window slices."
)]
fn chase_bulge_packet(
    mut h: MatMut<'_, f64>,
    mut z: Option<MatMut<'_, f64>>,
    lo: usize,
    hi: usize,
    row_min: usize,
    col_max: usize,
    packet_re: &[f64],
    packet_im: &[f64],
    b: usize,
    h_win: &mut [f64],
    u_win: &mut [f64],
    tmp_buf: &mut [f64],
    par: Par,
    mut gemm_frame: WorkspaceFrame<'_>,
) -> Result<()> {
    let n = h.nrows();
    let mut pos = [0_usize; MAX_PACKET_BULGES];
    let mut first_active = 0_usize;
    let mut num_introduced = 0_usize;

    let mut w_lo = lo;
    while first_active < b {
        let w_hi = (w_lo + BULGE_WIN_MAX).min(hi);
        let w = w_hi - w_lo;
        let is_first_window = w_lo == lo;
        let is_last_window = w_hi == hi;
        let u_off = usize::from(!is_first_window);
        let mut u_max_touched = u_off;
        let need_u = (w_lo > row_min) || (col_max > w_hi) || z.is_some();

        let mut col_min_row = [0_usize; BULGE_WIN_MAX];
        let mut col_max_row = [0_usize; BULGE_WIN_MAX];

        if need_u {
            for c in 0..w {
                col_min_row[c] = c;
                col_max_row[c] = c + 1;
                for r in 0..w {
                    h_win[c * w + r] = h[(w_lo + r, w_lo + c)];
                    u_win[c * w + r] = 0.0;
                }
                u_win[c * w + c] = 1.0;
            }
        } else {
            for c in 0..w {
                for r in 0..w {
                    h_win[c * w + r] = h[(w_lo + r, w_lo + c)];
                }
            }
        }

        with_fma(
            #[inline(always)]
            || -> Result<()> {
                loop {
                    if !is_last_window
                        && num_introduced > first_active
                        && pos[first_active] + 4 >= w_hi
                    {
                        break;
                    }

                    let mut p = first_active;
                    while p < num_introduced {
                        let g_k = pos[p];
                        let k_loc = g_k - w_lo;
                        let j = k_loc + 1;
                        if g_k == hi - 3 {
                            let (beta, tau, v1) =
                                fast_reflector_2(h_win[k_loc * w + j], h_win[k_loc * w + j + 1])?;
                            h_win[k_loc * w + j] = beta;
                            h_win[k_loc * w + j + 1] = 0.0;
                            u_max_touched = u_max_touched.max(j + 2);
                            let u_arg = if need_u {
                                let r0 = col_min_row[j].min(col_min_row[j + 1]);
                                let r1 = col_max_row[j].max(col_max_row[j + 1]);
                                if tau != 0.0 {
                                    col_min_row[j] = r0;
                                    col_min_row[j + 1] = r0;
                                    col_max_row[j] = r1;
                                    col_max_row[j + 1] = r1;
                                }
                                Some((&mut *u_win, w, r0, r1))
                            } else {
                                None
                            };
                            apply_bulge_slice(h_win, w, u_arg, j, 2, tau, v1, 0.0, j, w, 0, w);
                            first_active += 1;
                        } else {
                            let (beta, tau, v1, v2) = fast_reflector_3(
                                h_win[k_loc * w + j],
                                h_win[k_loc * w + j + 1],
                                h_win[k_loc * w + j + 2],
                            )?;
                            h_win[k_loc * w + j] = beta;
                            h_win[k_loc * w + j + 1] = 0.0;
                            h_win[k_loc * w + j + 2] = 0.0;
                            u_max_touched = u_max_touched.max(j + 3);
                            let row_end = (k_loc + 5).min(w);
                            let u_arg = if need_u {
                                let r0 = col_min_row[j]
                                    .min(col_min_row[j + 1])
                                    .min(col_min_row[j + 2]);
                                let r1 = col_max_row[j]
                                    .max(col_max_row[j + 1])
                                    .max(col_max_row[j + 2]);
                                if tau != 0.0 {
                                    col_min_row[j] = r0;
                                    col_min_row[j + 1] = r0;
                                    col_min_row[j + 2] = r0;
                                    col_max_row[j] = r1;
                                    col_max_row[j + 1] = r1;
                                    col_max_row[j + 2] = r1;
                                }
                                Some((&mut *u_win, w, r0, r1))
                            } else {
                                None
                            };
                            apply_bulge_slice(h_win, w, u_arg, j, 3, tau, v1, v2, j, w, 0, row_end);
                            pos[p] = g_k + 1;
                        }
                        p += 1;
                    }

                    if is_first_window
                        && num_introduced < b
                        && (num_introduced == 0 || pos[num_introduced - 1] >= lo + 3)
                    {
                        let p_new = num_introduced;
                        let v_intro = dlaqr1_intro_vector(
                            h_win,
                            w,
                            packet_re[2 * p_new],
                            packet_im[2 * p_new],
                            packet_re[2 * p_new + 1],
                            packet_im[2 * p_new + 1],
                        );
                        let (_, tau, v1, v2) =
                            fast_reflector_3(v_intro[0], v_intro[1], v_intro[2])?;
                        u_max_touched = u_max_touched.max(3);
                        let row_end = 4.min(w);
                        let u_arg = if need_u {
                            let r0 = col_min_row[0].min(col_min_row[1]).min(col_min_row[2]);
                            let r1 = col_max_row[0].max(col_max_row[1]).max(col_max_row[2]);
                            if tau != 0.0 {
                                col_min_row[0] = r0;
                                col_min_row[1] = r0;
                                col_min_row[2] = r0;
                                col_max_row[0] = r1;
                                col_max_row[1] = r1;
                                col_max_row[2] = r1;
                            }
                            Some((&mut *u_win, w, r0, r1))
                        } else {
                            None
                        };
                        apply_bulge_slice(h_win, w, u_arg, 0, 3, tau, v1, v2, 0, w, 0, row_end);
                        pos[p_new] = lo;
                        num_introduced += 1;
                    }

                    if first_active >= b {
                        break;
                    }
                }
                Ok(())
            },
        )?;

        for c in 0..w {
            for r in 0..w {
                h[(w_lo + r, w_lo + c)] = h_win[c * w + r];
            }
        }

        let u_dim = u_max_touched.saturating_sub(u_off);
        if need_u && u_dim > 0 {
            let g_u_lo = w_lo + u_off;
            let u_mat_full = MatRef::from_col_major_slice(&u_win[..w * w], w, w)?;
            let u_act = u_mat_full.submatrix(u_off, u_off, u_dim, u_dim)?;

            let top_rows = w_lo - row_min;
            if top_rows > 0 {
                let mut tmp_mat = MatMut::from_col_major_slice_mut(
                    &mut tmp_buf[..top_rows * u_dim],
                    top_rows,
                    u_dim,
                )?;
                let h_top = h.as_ref().submatrix(row_min, g_u_lo, top_rows, u_dim)?;
                panel_gemm_with_frame(
                    0.0,
                    tmp_mat.reborrow_mut(),
                    1.0,
                    h_top,
                    u_act,
                    par,
                    gemm_frame.reborrow(),
                )?;
                h.reborrow_mut()
                    .submatrix_mut(row_min, g_u_lo, top_rows, u_dim)?
                    .copy_from(tmp_mat.as_ref())?;
            }

            let right_cols = col_max - w_hi;
            if right_cols > 0 {
                let mut tmp_mat = MatMut::from_col_major_slice_mut(
                    &mut tmp_buf[..u_dim * right_cols],
                    u_dim,
                    right_cols,
                )?;
                let h_right = h.as_ref().submatrix(g_u_lo, w_hi, u_dim, right_cols)?;
                panel_gemm_with_frame(
                    0.0,
                    tmp_mat.reborrow_mut(),
                    1.0,
                    u_act.transpose(),
                    h_right,
                    par,
                    gemm_frame.reborrow(),
                )?;
                h.reborrow_mut()
                    .submatrix_mut(g_u_lo, w_hi, u_dim, right_cols)?
                    .copy_from(tmp_mat.as_ref())?;
            }

            if let Some(z_mat) = z.as_mut() {
                let mut tmp_mat =
                    MatMut::from_col_major_slice_mut(&mut tmp_buf[..n * u_dim], n, u_dim)?;
                let z_sub = z_mat.as_ref().submatrix(0, g_u_lo, n, u_dim)?;
                panel_gemm_with_frame(
                    0.0,
                    tmp_mat.reborrow_mut(),
                    1.0,
                    z_sub,
                    u_act,
                    par,
                    gemm_frame.reborrow(),
                )?;
                z_mat
                    .reborrow_mut()
                    .submatrix_mut(0, g_u_lo, n, u_dim)?
                    .copy_from(tmp_mat.as_ref())?;
            }
        }

        if first_active < b {
            w_lo = pos[b - 1];
        }
    }

    Ok(())
}

#[allow(
    clippy::too_many_arguments,
    reason = "Internal dlaqr5 entry point takes active range, shifts, and scoped WorkspaceFrame."
)]
fn multishift_qr_sweep(
    mut h: MatMut<'_, f64>,
    mut z: Option<MatMut<'_, f64>>,
    lo: usize,
    hi: usize,
    want_t: bool,
    shifts_re: &mut [f64],
    shifts_im: &mut [f64],
    par: Par,
    frame: WorkspaceFrame<'_>,
) -> Result<()> {
    let m = hi - lo;
    if m <= 3 {
        return converge_small_block_windowed(h, z, lo, hi, want_t, par, frame);
    }
    let ns_even = pair_shifts_in_place(shifts_re, shifts_im);
    let total_bulges = ns_even / 2;
    if total_bulges == 0 {
        return Ok(());
    }

    let n = h.nrows();
    let want_z = z.is_some();
    let row_min = if want_t || want_z { 0 } else { lo };
    let col_max = if want_t || want_z { n } else { hi };

    let max_b_for_m = ((m - 2) / 3).clamp(1, MAX_PACKET_BULGES);
    let w_alloc = BULGE_WIN_MAX.min(m);
    let max_rows = (hi - row_min)
        .max(col_max - lo)
        .max(if want_z { n } else { 0 });

    let (h_win, frame) = frame.try_alloc::<f64>(w_alloc * w_alloc)?;
    let (u_win, frame) = frame.try_alloc::<f64>(w_alloc * w_alloc)?;
    let (tmp_buf, mut gemm_frame) = frame.try_alloc::<f64>(max_rows.max(1) * w_alloc)?;

    let mut b_done = 0_usize;
    while b_done < total_bulges {
        let b = (total_bulges - b_done).min(max_b_for_m);
        let s_off = 2 * b_done;
        chase_bulge_packet(
            h.reborrow_mut(),
            z.as_mut().map(MatMut::reborrow_mut),
            lo,
            hi,
            row_min,
            col_max,
            &shifts_re[s_off..s_off + 2 * b],
            &shifts_im[s_off..s_off + 2 * b],
            b,
            h_win,
            u_win,
            tmp_buf,
            par,
            gemm_frame.reborrow(),
        )?;
        b_done += b;
    }

    Ok(())
}

fn fill_exceptional_shifts(
    h: MatRef<'_, f64>,
    lo: usize,
    hi: usize,
    ns: usize,
    shifts_re: &mut [f64],
    shifts_im: &mut [f64],
) -> Result<usize> {
    let mut count = 0_usize;
    let mut i = hi - 1;
    while count + 1 < ns && i > lo + 1 {
        let s = h[(i, i - 1)].abs() + h[(i - 1, i - 2)].abs();
        let a = EXCEPTIONAL_DAT1.mul_add(s, h[(i, i)]);
        let b = EXCEPTIONAL_DAT2 * s;
        let s2 = solve_2x2(a, b, s, a, false)?;
        shifts_re[count] = s2.eig1.re;
        shifts_im[count] = s2.eig1.im;
        shifts_re[count + 1] = s2.eig2.re;
        shifts_im[count + 1] = s2.eig2.im;
        count += 2;
        i = i.saturating_sub(2);
    }
    if count == 0 && hi >= lo + 2 {
        let m1 = hi - 2;
        let m2 = hi - 1;
        let s2 = solve_2x2(h[(m1, m1)], h[(m1, m2)], h[(m2, m1)], h[(m2, m2)], false)?;
        shifts_re[0] = s2.eig1.re;
        shifts_im[0] = s2.eig1.im;
        shifts_re[1] = s2.eig2.re;
        shifts_im[1] = s2.eig2.im;
        count = 2;
    }
    Ok(count)
}

/// Converge upper Hessenberg submatrix `H[base_lo..base_hi, base_lo..base_hi]` to canonical
/// Real Schur form via Aggressive Early Deflation (`dlaqr3`) + small-bulge multi-shift Francis QR
/// (`dlaqr5`) + L1-windowed small-block `dlahqr` (`LAPACK dlaqr0`).
pub(super) fn schur_qr_driver_in_frame(
    mut h: MatMut<'_, f64>,
    mut z: Option<MatMut<'_, f64>>,
    base_lo: usize,
    base_hi: usize,
    want_t: bool,
    par: Par,
    frame: WorkspaceFrame<'_>,
) -> Result<()> {
    let n = h.nrows();
    if base_hi <= base_lo + 1 {
        return Ok(());
    }

    if base_hi - base_lo <= DLAHQR_CROSSOVER {
        return converge_small_block_windowed(h, z, base_lo, base_hi, want_t, par, frame);
    }

    let (_, nw_cap) = shift_and_aed_schedule(base_hi - base_lo);
    let shift_cap = nw_cap.max(8);
    let (shifts_re, rem_frame) = frame.try_alloc::<f64>(shift_cap)?;
    let (shifts_im, mut work_frame) = rem_frame.try_alloc::<f64>(shift_cap)?;

    let active_span = (base_hi - base_lo).max(1);
    let max_equiv_iters = MAX_ITERS_PER_EIG.saturating_mul(active_span);
    let mut equiv_iters = 0_usize;
    let mut stag_sweeps = 0_usize;

    let mut hi = base_hi;
    while hi > base_lo {
        let mut lo = hi - 1;
        while lo > base_lo {
            let sub = h[(lo, lo - 1)].abs();
            if sub == 0.0 {
                break;
            }
            let pair = lo + 1 == hi && (lo == base_lo + 1 || h[(lo - 1, lo - 2)] == 0.0);
            let a = h[(lo - 1, lo - 1)];
            let d = h[(lo, lo)];
            let b = h[(lo - 1, lo)].abs();
            if can_deflate_subdiag(a, b, sub, d, pair)? {
                h[(lo, lo - 1)] = 0.0;
                break;
            }
            lo -= 1;
        }

        let m = hi - lo;
        if m == 1 {
            hi = lo;
            stag_sweeps = 0;
            continue;
        }
        if m == 2 {
            let i0 = lo;
            let i1 = lo + 1;
            let orthogonal = want_t || z.is_some();
            let entries = [h[(i0, i0)], h[(i0, i1)], h[(i1, i0)], h[(i1, i1)]];
            let shift = if entries.iter().all(|x| x.abs() <= f64::MIN_POSITIVE) {
                1022
            } else {
                0
            };
            let [a, b, c, d] = entries.map(|x| scale_by_pow2_exp(x, shift));
            let s2 = solve_2x2(a, b, c, d, orthogonal)?;
            h[(i0, i0)] = checked_scale(s2.a, -shift)?;
            h[(i0, i1)] = checked_scale(s2.b, -shift)?;
            h[(i1, i0)] = checked_scale(s2.c, -shift)?;
            h[(i1, i1)] = checked_scale(s2.d, -shift)?;
            if shift != 0 && s2.eig1.im != 0.0 {
                verify_imaginary_part(
                    h[(i0, i1)],
                    h[(i1, i0)],
                    checked_scale(s2.eig1.im, -shift)?,
                )?;
            }
            if orthogonal && (s2.cs != 1.0 || s2.sn != 0.0) {
                if i1 + 1 < n {
                    apply_givens_rows(
                        h.reborrow_mut().subcols_mut(i1 + 1, n - (i1 + 1))?,
                        i0,
                        i1,
                        s2.cs,
                        s2.sn,
                    )?;
                }
                if i0 > 0 {
                    apply_givens_cols(h.reborrow_mut().subrows_mut(0, i0)?, i0, i1, s2.cs, s2.sn)?;
                }
                if let Some(z_mat) = z.as_mut() {
                    apply_givens_cols(z_mat.reborrow_mut(), i0, i1, s2.cs, s2.sn)?;
                }
            }
            hi = lo;
            stag_sweeps = 0;
            continue;
        }

        if m <= DLAHQR_CROSSOVER {
            converge_small_block_windowed(
                h.reborrow_mut(),
                z.as_mut().map(MatMut::reborrow_mut),
                lo,
                hi,
                want_t,
                par,
                work_frame.reborrow(),
            )?;
            hi = lo;
            stag_sweeps = 0;
            continue;
        }
        if stag_sweeps >= 24 {
            // In-place fallback requiring strictly `0` workspace bytes even when `m > DLAHQR_CROSSOVER`
            // and `lo > 0 || hi < n`.
            converge_block_in_place_fallback(
                h.reborrow_mut(),
                z.as_mut().map(MatMut::reborrow_mut),
                lo,
                hi,
                want_t,
            )?;
            hi = lo;
            stag_sweeps = 0;
            continue;
        }

        if equiv_iters > max_equiv_iters {
            return Err(Error::ConvergenceFailure {
                algorithm: "Multi-shift Francis Real Schur QR with AED".to_owned(),
                iterations: equiv_iters,
                detail: format!("failed to converge active Hessenberg block [{lo}..{hi})"),
            });
        }

        let (ns_sched, nw_sched) = shift_and_aed_schedule(m);
        let nw = nw_sched.min(m - 1).min(shift_cap);
        let ns_target = ((ns_sched.min(m - 3).min(nw)) / 2 * 2).max(2);

        let kwtop = hi - nw;
        let window_is_nilpotent_shift = (kwtop..hi).all(|c| (kwtop..=c).all(|r| h[(r, c)] == 0.0));
        let (nd, mut n_shifts) = if window_is_nilpotent_shift {
            let n_exc = fill_exceptional_shifts(
                h.as_ref(),
                lo,
                hi,
                ns_target,
                &mut shifts_re[..ns_target],
                &mut shifts_im[..ns_target],
            )?;
            (0, n_exc)
        } else {
            aggressive_early_deflation(
                h.reborrow_mut(),
                z.as_mut().map(MatMut::reborrow_mut),
                lo,
                hi,
                nw,
                want_t,
                &mut shifts_re[..nw],
                &mut shifts_im[..nw],
                par,
                work_frame.reborrow(),
            )?
        };

        hi -= nd;
        if nd > 0 {
            stag_sweeps = 0;
            if nd * 100 > AED_NIBBLE_PERCENT * nw || hi - lo <= DLAHQR_CROSSOVER {
                continue;
            }
        } else {
            stag_sweeps += 1;
        }

        let m_rem = hi - lo;
        let ns_use = ((ns_target.min(m_rem.saturating_sub(3))) / 2 * 2).max(2);
        if stag_sweeps > 0 && stag_sweeps.is_multiple_of(EXCEPTIONAL_SWEEP_PERIOD) {
            n_shifts = fill_exceptional_shifts(
                h.as_ref(),
                lo,
                hi,
                ns_use,
                &mut shifts_re[..ns_use],
                &mut shifts_im[..ns_use],
            )?;
        } else if n_shifts < 2 {
            n_shifts = fill_exceptional_shifts(
                h.as_ref(),
                lo,
                hi,
                2,
                &mut shifts_re[..2],
                &mut shifts_im[..2],
            )?;
        } else if n_shifts > ns_use {
            let mut cut = n_shifts - ns_use;
            if cut > 0 && shifts_im[cut] < 0.0 && shifts_im[cut - 1] == -shifts_im[cut] {
                cut += 1;
            }
            let keep = ((n_shifts - cut) / 2) * 2;
            if keep >= 2 {
                shifts_re.copy_within(cut..cut + keep, 0);
                shifts_im.copy_within(cut..cut + keep, 0);
                n_shifts = keep;
            }
        }
        n_shifts = (n_shifts / 2) * 2;
        if n_shifts == 0 {
            continue;
        }

        equiv_iters += (n_shifts / 2).max(1);
        multishift_qr_sweep(
            h.reborrow_mut(),
            z.as_mut().map(MatMut::reborrow_mut),
            lo,
            hi,
            want_t,
            &mut shifts_re[..n_shifts],
            &mut shifts_im[..n_shifts],
            par,
            work_frame.reborrow(),
        )?;
    }

    Ok(())
}
