//! Stabilized Top-$\min(r, N)$-Swap Split Compact-WY Householder orthogonal-projector backend
//! for high-contrast ($\kappa(D)$ up to $10^8$) and extreme-scale [`super::LowRankWoodbury`]
//! factorizations and solves.

use linearspan_blas::{
    apply_block_householder_transpose_left_in_place, blas2::gemv_panel_into,
    build_block_householder_t, householder_reflector,
};
use linearspan_core::{
    Error, ExactAccumulator, Mat, MatMut, MatRef, Par, Result, Workspace, WorkspaceFrame,
    validate_finite_mat_named,
};

use crate::{centered_rhs_shift, ilog2_floor_pos, scale_by_pow2_exp};

use super::{
    LowRankWoodbury, WOODBURY_PANEL_NB, add_ws_bytes, all_in_safe_range_mat,
    all_in_safe_range_slice, gemm_seq, gemm_set, gemm_sub, in_safe_range,
};

#[derive(Debug, Clone)]
pub(super) struct StabilizedQrFactors {
    swaps: Vec<usize>,
    inv_sqrt_d: Vec<f64>,
    y_top: Mat<f64>,
    y_bot: Mat<f64>,
    t_mat: Mat<f64>,
    ordinary_factors: bool,
}

/// Compute `inv_sqrt_d * sqrt_alpha * x_ij` choosing the overflow/underflow-safe grouping.
#[inline]
fn scaled_factor_entry(inv_sqrt_d: f64, sqrt_alpha: f64, x_ij: f64) -> Result<f64> {
    if x_ij == 0.0 {
        return Ok(0.0);
    }
    let combined = inv_sqrt_d * sqrt_alpha;
    let val = if combined.is_finite() && combined != 0.0 {
        combined * x_ij
    } else {
        let left = inv_sqrt_d * x_ij;
        if left.is_finite() && left != 0.0 {
            left * sqrt_alpha
        } else {
            inv_sqrt_d * (sqrt_alpha * x_ij)
        }
    };
    if !val.is_finite() {
        return Err(Error::NumericalInstability {
            detail: "LowRankWoodbury scaled factor D^{-1/2} V^T overflowed finite f64 range"
                .to_owned(),
        });
    }
    Ok(val)
}

/// Compute $2^{\text{shift}} \cdot a \cdot b$ by multiplying unit-normalized significands in
/// $(-4, -1] \cup [1, 4)$ and applying the exact net binary exponent once, preventing intermediate
/// overflow or premature subnormal underflow on extreme-scale `StabilizedQr` solves.
#[inline]
fn mul_pow2_safe(a: f64, b: f64, shift: i32) -> f64 {
    if a == 0.0 || b == 0.0 {
        return a * b;
    }
    let ea = ilog2_floor_pos(a.abs());
    let eb = ilog2_floor_pos(b.abs());
    let prod = scale_by_pow2_exp(a, -ea) * scale_by_pow2_exp(b, -eb);
    let net = i64::from(shift) + i64::from(ea) + i64::from(eb);
    scale_by_pow2_exp(
        prod,
        net.clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32,
    )
}

/// Multiply an $r \times r$ upper-triangular matrix `t` (or its transpose) by vector `x` into `out`
/// (`out <- T * x` when `!TRANS`, `out <- T^T * x` when `TRANS`) without reading pre-existing `out`.
#[inline]
fn upper_tri_mv_into<const TRANS: bool>(t: MatRef<'_, f64>, x: &[f64], out: &mut [f64]) {
    let r = t.nrows();
    if TRANS {
        for j in 0..r {
            let mut sum = 0.0_f64;
            for i in 0..=j {
                sum = t[(i, j)].mul_add(x[i], sum);
            }
            out[j] = sum;
        }
    } else {
        out.fill(0.0);
        for (j, &xj) in x.iter().enumerate() {
            if xj != 0.0 {
                for (i, slot) in out[..=j].iter_mut().enumerate() {
                    *slot = t[(i, j)].mul_add(xj, *slot);
                }
            }
        }
    }
}

/// Scale row `i` of `mat` in place by `scale[i]`, returning `true` iff every scaled entry lies in
/// the ordinary binary64 product window `[2^-150, 2^150)`.
fn scale_mat_rows_in_place(mat: &mut MatMut<'_, f64>, scale: &[f64]) -> bool {
    let ncols = mat.ncols();
    let mut safe = true;
    for j in 0..ncols {
        for (i, &si) in scale.iter().enumerate() {
            let v = mat[(i, j)] * si;
            mat[(i, j)] = v;
            safe &= in_safe_range(v);
        }
    }
    safe
}

fn swap_mat_rows(mat: &mut MatMut<'_, f64>, swaps: &[usize], reverse: bool) {
    let ncols = mat.ncols();
    let mut swap_pair = |k: usize, piv: usize| {
        if k != piv {
            for j in 0..ncols {
                let a = mat[(k, j)];
                mat[(k, j)] = mat[(piv, j)];
                mat[(piv, j)] = a;
            }
        }
    };
    if reverse {
        for (k, &piv) in swaps.iter().enumerate().rev() {
            swap_pair(k, piv);
        }
    } else {
        for (k, &piv) in swaps.iter().enumerate() {
            swap_pair(k, piv);
        }
    }
}

pub(super) fn build_stabilized_qr(
    diag: &[f64],
    mut log_det_acc: ExactAccumulator,
    alpha: f64,
    x: MatRef<'_, f64>,
    par: Par,
) -> Result<LowRankWoodbury> {
    let (n, r) = x.shape();
    let r_bytes = Workspace::bytes_for::<f64>(r)?;
    let ws_bytes = add_ws_bytes(add_ws_bytes(r_bytes, r_bytes)?, r_bytes)?;

    // Swap the min(r, N) smallest diagonal entries into the leading Householder pivot rows.
    let k_piv = r.min(n);
    let mut row_order: Vec<usize> = (0..n).collect();
    let mut swaps = Vec::with_capacity(k_piv);
    for k in 0..k_piv {
        let mut best = k;
        let mut best_val = diag[row_order[k]];
        for idx in (k + 1)..n {
            let cand = diag[row_order[idx]];
            if cand < best_val {
                best_val = cand;
                best = idx;
            }
        }
        swaps.push(best);
        row_order.swap(k, best);
    }

    let mut inv_sqrt_d = Vec::with_capacity(n);
    for &orig_i in &row_order {
        inv_sqrt_d.push(1.0 / diag[orig_i].sqrt());
    }

    let m_aug = n.checked_add(r).ok_or_else(|| Error::InvalidInput {
        detail: "LowRankWoodbury augmented row count (N + r) overflows usize".to_owned(),
    })?;
    let mut a_aug = Mat::<f64>::try_zeros(m_aug, r)?;
    let sqrt_alpha = alpha.sqrt();
    for j in 0..r {
        for (i, &orig_i) in row_order.iter().enumerate() {
            a_aug[(i, j)] = scaled_factor_entry(inv_sqrt_d[i], sqrt_alpha, x[(orig_i, j)])?;
        }
        a_aug[(n + j, j)] = 1.0;
    }

    // Panel-blocked Householder QR of the (N + r) x r augmented matrix.
    let mut taus = vec![0.0_f64; r];
    let mut r_diag = vec![0.0_f64; r];
    let mut ws = Workspace::new();
    let panel_cap = WOODBURY_PANEL_NB.min(r);
    let mut t_panel = Mat::<f64>::try_zeros(panel_cap, panel_cap)?;

    for b0 in (0..r).step_by(WOODBURY_PANEL_NB) {
        let kb = (r - b0).min(WOODBURY_PANEL_NB);
        let b_end = b0 + kb;
        for j in b0..b_end {
            let active_rows = m_aug - j;
            let (beta, tau) = {
                let mut col_view = a_aug.as_mut().submatrix_mut(j, j, active_rows, 1)?;
                let col_slice =
                    col_view
                        .try_as_col_major_slice_mut()
                        .ok_or_else(|| Error::InvalidInput {
                            detail: "expected column-major augmented QR buffer".to_owned(),
                        })?;
                householder_reflector(col_slice)
            };
            if !beta.is_finite() || !tau.is_finite() || beta == 0.0 {
                return Err(Error::NumericalInstability {
                    detail: format!(
                        "LowRankWoodbury augmented QR pivot {j} overflowed or vanished"
                    ),
                });
            }
            r_diag[j] = beta;
            taus[j] = tau;

            if j + 1 < b_end && tau != 0.0 {
                let rem_cols = b_end - (j + 1);
                let (left_part, right_part) = a_aug
                    .as_mut()
                    .subrows_mut(j, active_rows)?
                    .split_at_col_mut(j + 1)?;
                let v_col = left_part.as_ref().submatrix(0, j, active_rows, 1)?;
                let v_slice =
                    v_col
                        .try_as_col_major_slice()
                        .ok_or_else(|| Error::InvalidInput {
                            detail: "expected contiguous reflector column".to_owned(),
                        })?;
                let mut trail = right_part.subcols_mut(0, rem_cols)?;
                let mut dots = [0.0_f64; WOODBURY_PANEL_NB];
                gemv_panel_into(
                    0.0,
                    &mut dots[..rem_cols],
                    tau,
                    trail.as_ref().transpose(),
                    v_slice,
                )?;
                for (c, &dc) in dots[..rem_cols].iter().enumerate() {
                    if dc != 0.0
                        && let Some(col_dst) = trail.reborrow_mut().col_slice_mut(0, c, active_rows)
                    {
                        for (dst, &vi) in col_dst.iter_mut().zip(v_slice) {
                            *dst = (-dc).mul_add(vi, *dst);
                        }
                    }
                }
            }
        }

        if b_end < r {
            let panel_rows = m_aug - b0;
            let v_panel = a_aug.as_ref().submatrix(b0, b0, panel_rows, kb)?;
            let mut t_sub = t_panel.as_mut().submatrix_mut(0, 0, kb, kb)?;
            build_block_householder_t(v_panel, &taus[b0..b_end], t_sub.reborrow_mut(), &mut ws)?;
            let trail_cols = r - b_end;
            let (v_part, c_trail) = a_aug
                .as_mut()
                .submatrix_mut(b0, b0, panel_rows, kb + trail_cols)?
                .split_at_col_mut(kb)?;
            apply_block_householder_transpose_left_in_place(
                v_part.as_ref(),
                t_sub.as_ref(),
                c_trail,
                par,
                &mut ws,
            )?;
        }
    }

    let mut t_mat = Mat::<f64>::try_zeros(r, r)?;
    build_block_householder_t(a_aug.as_ref(), &taus, t_mat.as_mut(), &mut ws)?;
    for j in 0..r {
        for i in 0..j {
            a_aug[(i, j)] = 0.0;
        }
        a_aug[(j, j)] = 1.0;
    }
    let mut y_top = Mat::<f64>::try_zeros(n, r)?;
    y_top.as_mut().copy_from(a_aug.as_ref().subrows(0, n)?)?;
    let mut y_bot = Mat::<f64>::try_zeros(r, r)?;
    y_bot.as_mut().copy_from(a_aug.as_ref().subrows(n, r)?)?;

    let ordinary_factors = all_in_safe_range_slice(&inv_sqrt_d)
        && all_in_safe_range_mat(y_top.as_ref())
        && all_in_safe_range_mat(y_bot.as_ref())
        && all_in_safe_range_mat(t_mat.as_ref());

    for &rd in &r_diag {
        let ln_r = rd.abs().ln();
        log_det_acc.add(ln_r);
        log_det_acc.add(ln_r);
    }

    Ok(LowRankWoodbury::from_stabilized_qr(
        n,
        r,
        ws_bytes,
        log_det_acc.finalize(),
        StabilizedQrFactors {
            swaps,
            inv_sqrt_d,
            y_top,
            y_bot,
            t_mat,
            ordinary_factors,
        },
    ))
}

pub(super) fn solve_stabilized_qr_slice(
    rhs: &mut [f64],
    qr: &StabilizedQrFactors,
    bot: &mut [f64],
    w: &mut [f64],
    tw: &mut [f64],
) -> Result<()> {
    let n = rhs.len();
    let r = qr.y_bot.nrows();

    for (k, &piv) in qr.swaps.iter().enumerate() {
        rhs.swap(k, piv);
    }
    let shift = if qr.ordinary_factors && all_in_safe_range_slice(rhs) {
        0
    } else {
        let mut min_exp = i32::MAX;
        let mut max_exp = i32::MIN;
        for (&yi, &isd) in rhs.iter().zip(&qr.inv_sqrt_d) {
            if yi != 0.0 {
                let e = ilog2_floor_pos(yi.abs()).saturating_add(ilog2_floor_pos(isd));
                min_exp = min_exp.min(e);
                max_exp = max_exp.max(e);
            }
        }
        if min_exp > max_exp {
            for (k, &piv) in qr.swaps.iter().enumerate().rev() {
                rhs.swap(k, piv);
            }
            return Ok(());
        }
        centered_rhs_shift(min_exp, max_exp)
    };
    if shift == 0 {
        for (yi, &isd) in rhs.iter_mut().zip(&qr.inv_sqrt_d) {
            *yi *= isd;
        }
    } else {
        for (yi, &isd) in rhs.iter_mut().zip(&qr.inv_sqrt_d) {
            *yi = mul_pow2_safe(*yi, isd, shift);
        }
    }

    let (y_top, y_bot, t_mat) = (qr.y_top.as_ref(), qr.y_bot.as_ref(), qr.t_mat.as_ref());
    // 1. Apply Q^T = I - Y * T^T * Y^T to [rhs; 0_r].
    gemv_panel_into(0.0, w, 1.0, y_top.transpose(), rhs)?;
    upper_tri_mv_into::<true>(t_mat, w, tw);
    gemv_panel_into(1.0, rhs, -1.0, y_top, tw)?;
    gemv_panel_into(0.0, bot, -1.0, y_bot, tw)?;

    // 2. Zero the leading r components of the (N + r) transformed vector.
    if n >= r {
        rhs[..r].fill(0.0);
    } else {
        rhs.fill(0.0);
        bot[..(r - n)].fill(0.0);
    }

    // 3. Apply Q = I - Y * T * Y^T to [rhs; bot], recovering the top N rows.
    gemv_panel_into(0.0, w, 1.0, y_bot.transpose(), bot)?;
    if n > r {
        gemv_panel_into(1.0, w, 1.0, y_top.subrows(r, n - r)?.transpose(), &rhs[r..])?;
    }
    upper_tri_mv_into::<false>(t_mat, w, tw);
    gemv_panel_into(1.0, rhs, -1.0, y_top, tw)?;

    // 4. Unscale by D_P^{-1/2} (and undo power-of-two shift) then undo pivot swaps.
    let mut all_finite = true;
    if shift == 0 {
        for (yi, &isd) in rhs.iter_mut().zip(&qr.inv_sqrt_d) {
            *yi *= isd;
            all_finite &= yi.is_finite();
        }
    } else {
        for (yi, &isd) in rhs.iter_mut().zip(&qr.inv_sqrt_d) {
            *yi = mul_pow2_safe(*yi, isd, -shift);
            all_finite &= yi.is_finite();
        }
    }
    for (k, &piv) in qr.swaps.iter().enumerate().rev() {
        rhs.swap(k, piv);
    }
    if !all_finite {
        return Err(Error::NumericalInstability {
            detail: "LowRankWoodbury::solve_in_place overflowed finite f64 range".to_owned(),
        });
    }
    Ok(())
}

pub(super) fn solve_stabilized_qr_mat_into(
    qr: &StabilizedQrFactors,
    rhs: MatRef<'_, f64>,
    mut out: MatMut<'_, f64>,
    frame: WorkspaceFrame<'_>,
) -> Result<()> {
    let n = rhs.nrows();
    let ncols = rhs.ncols();
    let r = qr.y_bot.nrows();
    let rn = r * ncols;
    let (bot_buf, frame) = frame.try_alloc::<f64>(rn)?;
    let (w_buf, frame) = frame.try_alloc::<f64>(rn)?;
    let (tw_buf, mut gf) = frame.try_alloc::<f64>(rn)?;

    if qr.ordinary_factors && all_in_safe_range_mat(rhs) {
        out.copy_from(rhs)?;
        swap_mat_rows(&mut out, &qr.swaps, false);
        if scale_mat_rows_in_place(&mut out, &qr.inv_sqrt_d) {
            let mut bot_m = MatMut::from_col_major_slice_mut(bot_buf, r, ncols)?;
            let mut w_m = MatMut::from_col_major_slice_mut(w_buf, r, ncols)?;
            let mut tw_m = MatMut::from_col_major_slice_mut(tw_buf, r, ncols)?;
            let (yt, yb, tm) = (qr.y_top.as_ref(), qr.y_bot.as_ref(), qr.t_mat.as_ref());

            // 1. Q^T = I - Y * T^T * Y^T on [out; 0_r].
            gemm_set(w_m.reborrow_mut(), yt.transpose(), out.as_ref(), &mut gf)?;
            gemm_set(tw_m.reborrow_mut(), tm.transpose(), w_m.as_ref(), &mut gf)?;
            gemm_sub(out.reborrow_mut(), yt, tw_m.as_ref(), &mut gf)?;
            gemm_seq(0.0, bot_m.reborrow_mut(), -1.0, yb, tw_m.as_ref(), &mut gf)?;

            // 2. Zero the leading r rows of [out; bot_m].
            if n >= r {
                out.reborrow_mut().subrows_mut(0, r)?.fill(0.0);
            } else {
                out.reborrow_mut().fill(0.0);
                bot_m.reborrow_mut().subrows_mut(0, r - n)?.fill(0.0);
            }

            // 3. Q = I - Y * T * Y^T on [out; bot_m], recovering top N rows.
            gemm_set(w_m.reborrow_mut(), yb.transpose(), bot_m.as_ref(), &mut gf)?;
            if n > r {
                let y_tail = yt.subrows(r, n - r)?.transpose();
                let out_tail = out.as_ref().subrows(r, n - r)?;
                gemm_seq(1.0, w_m.reborrow_mut(), 1.0, y_tail, out_tail, &mut gf)?;
            }
            gemm_set(tw_m.reborrow_mut(), tm, w_m.as_ref(), &mut gf)?;
            gemm_sub(out.reborrow_mut(), yt, tw_m.as_ref(), &mut gf)?;

            // 4. Unscale by D_P^{-1/2} and undo pivot swaps.
            scale_mat_rows_in_place(&mut out, &qr.inv_sqrt_d);
            swap_mat_rows(&mut out, &qr.swaps, true);
            return validate_finite_mat_named("out", out.as_ref()).map_err(|_| {
                Error::NumericalInstability {
                    detail: "LowRankWoodbury::solve_mat_into overflowed finite f64".to_owned(),
                }
            });
        }
    }

    // Extreme-scale fallback: solve each column with power-of-two exponent shifting.
    out.copy_from(rhs)?;
    if out.is_col_major() {
        for j in 0..ncols {
            if let Some(col) = out.reborrow_mut().col_slice_mut(0, j, n) {
                solve_stabilized_qr_slice(
                    col,
                    qr,
                    &mut bot_buf[..r],
                    &mut w_buf[..r],
                    &mut tw_buf[..r],
                )?;
            }
        }
        return Ok(());
    }
    for j in 0..ncols {
        solve_stabilized_qr_mat_col(
            &mut out,
            j,
            qr,
            &mut bot_buf[..r],
            &mut w_buf[..r],
            &mut tw_buf[..r],
        )?;
    }
    Ok(())
}

#[cold]
fn solve_stabilized_qr_mat_col(
    out: &mut MatMut<'_, f64>,
    col_idx: usize,
    qr: &StabilizedQrFactors,
    bot: &mut [f64],
    w: &mut [f64],
    tw: &mut [f64],
) -> Result<()> {
    let n = out.nrows();
    let (y_top, y_bot, t_mat) = (qr.y_top.as_ref(), qr.y_bot.as_ref(), qr.t_mat.as_ref());
    let r = y_bot.nrows();

    let swap_elem = |out_m: &mut MatMut<'_, f64>, k: usize, piv: usize| {
        if k != piv {
            let a = out_m[(k, col_idx)];
            out_m[(k, col_idx)] = out_m[(piv, col_idx)];
            out_m[(piv, col_idx)] = a;
        }
    };
    for (k, &piv) in qr.swaps.iter().enumerate() {
        swap_elem(out, k, piv);
    }

    let mut min_exp = i32::MAX;
    let mut max_exp = i32::MIN;
    for (i, &isd) in qr.inv_sqrt_d.iter().enumerate() {
        let yi = out[(i, col_idx)];
        if yi != 0.0 {
            let e = ilog2_floor_pos(yi.abs()).saturating_add(ilog2_floor_pos(isd));
            min_exp = min_exp.min(e);
            max_exp = max_exp.max(e);
        }
    }
    if min_exp > max_exp {
        for (k, &piv) in qr.swaps.iter().enumerate().rev() {
            swap_elem(out, k, piv);
        }
        return Ok(());
    }
    let shift = centered_rhs_shift(min_exp, max_exp);
    for (i, &isd) in qr.inv_sqrt_d.iter().enumerate() {
        out[(i, col_idx)] = mul_pow2_safe(out[(i, col_idx)], isd, shift);
    }
    let sub_y_top = |out_m: &mut MatMut<'_, f64>, coeff: &[f64]| {
        for (k, &twk) in coeff.iter().enumerate() {
            if twk != 0.0 {
                for i in 0..n {
                    out_m[(i, col_idx)] = (-twk).mul_add(y_top[(i, k)], out_m[(i, col_idx)]);
                }
            }
        }
    };

    for (k, wk) in w.iter_mut().enumerate() {
        *wk = (0..n).fold(0.0_f64, |acc, i| {
            y_top[(i, k)].mul_add(out[(i, col_idx)], acc)
        });
    }
    upper_tri_mv_into::<true>(t_mat, w, tw);
    sub_y_top(out, tw);
    gemv_panel_into(0.0, bot, -1.0, y_bot, tw)?;

    for i in 0..r.min(n) {
        out[(i, col_idx)] = 0.0;
    }
    if r > n {
        bot[..(r - n)].fill(0.0);
    }

    gemv_panel_into(0.0, w, 1.0, y_bot.transpose(), bot)?;
    if n > r {
        for (k, wk) in w.iter_mut().enumerate() {
            *wk = (r..n).fold(*wk, |acc, i| y_top[(i, k)].mul_add(out[(i, col_idx)], acc));
        }
    }
    upper_tri_mv_into::<false>(t_mat, w, tw);
    sub_y_top(out, tw);

    let mut all_finite = true;
    for (i, &isd) in qr.inv_sqrt_d.iter().enumerate() {
        let v = mul_pow2_safe(out[(i, col_idx)], isd, -shift);
        out[(i, col_idx)] = v;
        all_finite &= v.is_finite();
    }
    for (k, &piv) in qr.swaps.iter().enumerate().rev() {
        swap_elem(out, k, piv);
    }
    if !all_finite {
        return Err(Error::NumericalInstability {
            detail: "LowRankWoodbury::solve_mat_into overflowed finite f64 range".to_owned(),
        });
    }
    Ok(())
}
