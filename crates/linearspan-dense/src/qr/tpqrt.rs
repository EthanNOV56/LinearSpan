//! Blocked triangular-pentagonal Householder QR merge primitives (`dtpqrt` / `dtpmqrt`).
//!
//! Combines an $n \times n$ upper-triangular factor $R_{\text{top}}$ with either a second
//! $n \times n$ upper-triangular factor $R_{\text{bot}}$ ([`merge_triangular_qr_into`]) or a dense
//! $m \times n$ row panel ([`update_triangular_qr_panel_in_place`]) using compact-WY block
//! reflectors $V = \begin{bmatrix} I_k \\ W \end{bmatrix}$ and BLAS-3 trailing updates.

use linearspan_blas::blas1::with_fma;
use linearspan_blas::blas2::gemv_panel_into;
use linearspan_blas::blas3::{gemm_into_with_frame, gemm_workspace_bytes};
use linearspan_blas::{axpy, householder_reflector};
use linearspan_core::{
    Error, Mat, MatMut, MatRef, Par, Result, Workspace, WorkspaceFrame, validate_finite_mat_named,
};

use super::tsqr::{TSQR_MAX_COLS, UNSHIFTED_HI_EXCL_BITS, UNSHIFTED_LO_BITS};
use super::unpivoted::{column_pow2_shift, copy_input};
use crate::{ilog2_floor_pos, pow2_f64, scale_by_pow2_exp};

/// Compact-WY panel width for public [`merge_triangular_qr_into`] and
/// [`update_triangular_qr_panel_in_place`].
#[cfg(not(miri))]
pub(super) const TPQRT_NB: usize = 32;
#[cfg(miri)]
pub(super) const TPQRT_NB: usize = 16;

/// Merge two `n x n` column-major upper-triangular blocks `(r_top, r_bot)` in place into `r_top`,
/// writing the `n x n` upper-triangular reflector matrix `W` into `w_out` and full `n x n`
/// upper-triangular compact-WY factor `T` into `t_out` (`n <= TSQR_MAX_COLS`).
pub(super) fn tpqrt_tri_tri_full_t(
    r_top: &mut [f64],
    r_bot: &mut [f64],
    n: usize,
    mut w_out: MatMut<'_, f64>,
    mut t_out: MatMut<'_, f64>,
    _frame: WorkspaceFrame<'_>,
) -> Result<()> {
    let mut taus = [0.0_f64; TSQR_MAX_COLS];
    let mut vec_buf = [0.0_f64; TSQR_MAX_COLS + 1];

    for j in 0..n {
        vec_buf[0] = r_top[j * n + j];
        vec_buf[1..=j + 1].copy_from_slice(&r_bot[j * n..j * n + j + 1]);
        let (beta, tau) = householder_reflector(&mut vec_buf[..=j + 1]);
        if !beta.is_finite() || !tau.is_finite() {
            return Err(Error::NumericalInstability {
                detail: format!("TSQR tree Householder reflector overflowed at column {j}"),
            });
        }
        r_top[j * n + j] = beta;
        taus[j] = tau;
        r_bot[j * n..j * n + j + 1].copy_from_slice(&vec_buf[1..=j + 1]);
        r_bot[j * n + j + 1..(j + 1) * n].fill(0.0);

        if tau != 0.0 && j + 1 < n {
            let (bot_done, bot_trail) = r_bot.split_at_mut((j + 1) * n);
            let w_col = &bot_done[j * n..j * n + j + 1];
            with_fma(
                #[inline(always)]
                || {
                    for c_off in 0..(n - 1 - j) {
                        let c = j + 1 + c_off;
                        let bot_c = &mut bot_trail[c_off * n..c_off * n + j + 1];
                        let mut dot = 0.0_f64;
                        for (&wi, &bi) in w_col.iter().zip(bot_c.iter()) {
                            dot = wi.mul_add(bi, dot);
                        }
                        let coeff = tau * (r_top[c * n + j] + dot);
                        r_top[c * n + j] -= coeff;
                        if coeff != 0.0 {
                            let neg_c = -coeff;
                            for (bi, &wi) in bot_c.iter_mut().zip(w_col.iter()) {
                                *bi = neg_c.mul_add(wi, *bi);
                            }
                        }
                    }
                },
            );
        }
    }

    w_out.fill(0.0);
    for j in 0..n {
        for i in 0..=j {
            w_out[(i, j)] = r_bot[j * n + i];
        }
    }

    build_tpqrt_t(w_out.as_ref(), &taus[..n], t_out.reborrow_mut(), true)
}

/// Build the `k x k` upper-triangular compact-WY factor `T` for $V = \begin{bmatrix} I_k \\ W \end{bmatrix}$.
///
/// Since the top $k \times k$ block of $V$ is $I_k$, $(V_{:, 0..j}^\top v_j)_r = (W_{:, 0..j}^\top w_j)_r$
/// for every $r < j$.
fn build_tpqrt_t(
    w: MatRef<'_, f64>,
    taus: &[f64],
    mut t_out: MatMut<'_, f64>,
    upper_triangular_w: bool,
) -> Result<()> {
    let k = taus.len();
    let m2 = w.nrows();
    let mut z_stack = [0.0_f64; TSQR_MAX_COLS];
    let z_buf = &mut z_stack[..k];

    for (j, &tau_j) in taus.iter().enumerate() {
        for i in (j + 1)..k {
            t_out[(i, j)] = 0.0;
        }
        t_out[(j, j)] = tau_j;
        if j == 0 {
            continue;
        }
        if tau_j == 0.0 || m2 == 0 {
            for r in 0..j {
                t_out[(r, j)] = 0.0;
            }
            continue;
        }

        let z = &mut z_buf[..j];
        let active_rows = if upper_triangular_w { j.min(m2) } else { m2 };
        if active_rows == 0 {
            z.fill(0.0);
        } else if let Some((w_flat, w_cs)) = w.try_strided_col_major() {
            let w_j = &w_flat[j * w_cs..j * w_cs + active_rows];
            let w_prev = w.submatrix(0, 0, active_rows, j)?;
            gemv_panel_into(0.0, z, -tau_j, w_prev.transpose(), w_j)?;
        } else {
            with_fma(
                #[inline(always)]
                || {
                    for (r, zr) in z.iter_mut().enumerate() {
                        let rows = if upper_triangular_w {
                            (r + 1).min(active_rows)
                        } else {
                            active_rows
                        };
                        let mut sum = 0.0_f64;
                        for i in 0..rows {
                            sum = w[(i, r)].mul_add(w[(i, j)], sum);
                        }
                        *zr = -tau_j * sum;
                    }
                },
            );
        }

        with_fma(
            #[inline(always)]
            || {
                for r in 0..j {
                    let mut sum = 0.0_f64;
                    for (c, &zc) in z.iter().enumerate().skip(r) {
                        sum = t_out[(r, c)].mul_add(zc, sum);
                    }
                    t_out[(r, j)] = sum;
                }
            },
        );
    }
    Ok(())
}

pub(super) fn tpmqrt_scratch_bytes(m2: usize, k: usize, nrhs: usize) -> Result<usize> {
    if k == 0 || nrhs == 0 {
        return Ok(0);
    }
    let m_bytes =
        Workspace::bytes_for::<f64>(k.checked_mul(nrhs).ok_or(Error::AllocationFailed {
            bytes: usize::MAX,
            align: 64,
        })?)?;
    let gemm_bytes = if m2 > 0 {
        gemm_workspace_bytes(k, nrhs, m2, Par::Seq)?.max(gemm_workspace_bytes(
            m2,
            nrhs,
            k,
            Par::Seq,
        )?)
    } else {
        0
    };
    m_bytes
        .checked_mul(2)
        .and_then(|b| b.checked_add(gemm_bytes))
        .ok_or(Error::AllocationFailed {
            bytes: usize::MAX,
            align: 64,
        })
}

fn tpmqrt_compute_m<'a>(
    w_mat: MatRef<'_, f64>,
    t_mat: MatRef<'_, f64>,
    c_top: MatRef<'_, f64>,
    c_bot: MatRef<'_, f64>,
    transpose: bool,
    frame: WorkspaceFrame<'a>,
) -> Result<(&'a [f64], WorkspaceFrame<'a>)> {
    let k = t_mat.nrows();
    let m2 = w_mat.nrows();
    let nrhs = c_top.ncols();
    let kn = k * nrhs;
    let (m_buf, rest) = frame.try_alloc::<f64>(kn)?;
    let (tmp_buf, mut gemm_frame) = rest.try_alloc::<f64>(kn)?;

    {
        let mut m_cm = MatMut::from_col_major_slice_mut(m_buf, k, nrhs)?;
        copy_input(c_top, m_cm.reborrow_mut())?;
        if m2 > 0 {
            gemm_into_with_frame(
                1.0,
                m_cm.reborrow_mut(),
                1.0,
                w_mat.transpose(),
                c_bot,
                Par::Seq,
                gemm_frame.reborrow(),
            )?;
        }
    }

    let src_col = &mut tmp_buf[..k];
    with_fma(
        #[inline(always)]
        || {
            for col in m_buf.chunks_exact_mut(k) {
                src_col.copy_from_slice(col);
                if transpose {
                    for r in 0..k {
                        let mut sum = 0.0_f64;
                        for p in 0..=r {
                            sum = t_mat[(p, r)].mul_add(src_col[p], sum);
                        }
                        col[r] = sum;
                    }
                } else {
                    for r in 0..k {
                        let mut sum = 0.0_f64;
                        for p in r..k {
                            sum = t_mat[(r, p)].mul_add(src_col[p], sum);
                        }
                        col[r] = sum;
                    }
                }
            }
        },
    );

    Ok((m_buf, gemm_frame))
}

fn subtract_col_major_block(mut c_top: MatMut<'_, f64>, m_buf: &[f64]) -> Result<()> {
    let k = c_top.nrows();
    let nrhs = c_top.ncols();
    let m_ref = MatRef::from_col_major_slice(m_buf, k, nrhs)?;
    if c_top.is_col_major() {
        for j in 0..nrhs {
            if let Some(dst) = c_top.col_slice_mut(0, j, k) {
                let src = &m_buf[j * k..(j + 1) * k];
                for (d, &s) in dst.iter_mut().zip(src.iter()) {
                    *d -= s;
                }
            } else {
                for i in 0..k {
                    c_top[(i, j)] -= m_ref[(i, j)];
                }
            }
        }
    } else {
        for i in 0..k {
            for j in 0..nrhs {
                c_top[(i, j)] -= m_ref[(i, j)];
            }
        }
    }
    Ok(())
}

/// Apply compact-WY reflector $Q = I - V T V^\top$ (`transpose == false`) or
/// $Q^\top = I - V T^\top V^\top$ (`transpose == true`) where $V = \begin{bmatrix} I_k \\ W \end{bmatrix}$
/// to stacked matrices `(c_top, c_bot)` (`k x nrhs` and `m2 x nrhs`) in place.
pub(super) fn tpmqrt_apply_pair(
    w_mat: MatRef<'_, f64>,
    t_mat: MatRef<'_, f64>,
    c_top: MatMut<'_, f64>,
    c_bot: MatMut<'_, f64>,
    transpose: bool,
    frame: WorkspaceFrame<'_>,
) -> Result<()> {
    let k = t_mat.nrows();
    let m2 = w_mat.nrows();
    let nrhs = c_top.ncols();
    if k == 0 || nrhs == 0 {
        return Ok(());
    }
    let (m_buf, mut gemm_frame) = tpmqrt_compute_m(
        w_mat,
        t_mat,
        c_top.as_ref(),
        c_bot.as_ref(),
        transpose,
        frame,
    )?;
    subtract_col_major_block(c_top, m_buf)?;
    if m2 > 0 {
        let m_ref = MatRef::from_col_major_slice(m_buf, k, nrhs)?;
        gemm_into_with_frame(
            1.0,
            c_bot,
            -1.0,
            w_mat,
            m_ref,
            Par::Seq,
            gemm_frame.reborrow(),
        )?;
    }
    Ok(())
}

/// Apply compact-WY reflector $V = \begin{bmatrix} I_k \\ W \end{bmatrix}$ to disjoint row blocks
/// `top_row..top_row + k` and `bot_row..bot_row + m2` of `c` across arbitrary matrix layouts.
pub(super) fn tpmqrt_apply_rows_in_place(
    w_mat: MatRef<'_, f64>,
    t_mat: MatRef<'_, f64>,
    mut c: MatMut<'_, f64>,
    rows: (usize, usize),
    transpose: bool,
    frame: WorkspaceFrame<'_>,
) -> Result<()> {
    let (top_row, bot_row) = rows;
    let k = t_mat.nrows();
    let m2 = w_mat.nrows();
    let nrhs = c.ncols();
    if k == 0 || nrhs == 0 {
        return Ok(());
    }
    let (m_buf, mut gemm_frame) = {
        let c_ref = c.as_ref();
        let c_top = c_ref.subrows(top_row, k)?;
        let c_bot = c_ref.subrows(bot_row, m2)?;
        tpmqrt_compute_m(w_mat, t_mat, c_top, c_bot, transpose, frame)?
    };
    subtract_col_major_block(c.reborrow_mut().subrows_mut(top_row, k)?, m_buf)?;
    if m2 > 0 {
        let m_ref = MatRef::from_col_major_slice(m_buf, k, nrhs)?;
        gemm_into_with_frame(
            1.0,
            c.subrows_mut(bot_row, m2)?,
            -1.0,
            w_mat,
            m_ref,
            Par::Seq,
            gemm_frame.reborrow(),
        )?;
    }
    Ok(())
}

fn validate_upper_finite_named(name: &str, a: MatRef<'_, f64>) -> Result<()> {
    let n = a.nrows();
    if let Some((data, cs)) = a.try_strided_col_major() {
        for j in 0..n {
            for (i, &v) in data[j * cs..j * cs + j + 1].iter().enumerate() {
                if !v.is_finite() {
                    return Err(Error::NonFiniteInput {
                        name: name.to_owned(),
                        index: j * n + i,
                    });
                }
            }
        }
        return Ok(());
    }
    for j in 0..n {
        for i in 0..=j {
            if !a[(i, j)].is_finite() {
                return Err(Error::NonFiniteInput {
                    name: name.to_owned(),
                    index: j * n + i,
                });
            }
        }
    }
    Ok(())
}

#[inline]
fn panel_block_width(panel_nrows: usize, n: usize) -> usize {
    let base = if panel_nrows >= 256 {
        16.min(TPQRT_NB)
    } else {
        TPQRT_NB
    };
    base.min(n)
}

pub(super) fn tpqrt_panel_scratch_bytes(bot_rows: usize, n: usize, nb: usize) -> Result<usize> {
    if n == 0 || nb == 0 || bot_rows == 0 {
        return Ok(0);
    }
    let overflow = || Error::AllocationFailed {
        bytes: usize::MAX,
        align: 64,
    };
    let vec_bytes = Workspace::bytes_for::<f64>(bot_rows.checked_add(1).ok_or_else(overflow)?)?;
    let t_bytes = Workspace::bytes_for::<f64>(nb.checked_mul(nb).ok_or_else(overflow)?)?;
    let tau_bytes = Workspace::bytes_for::<f64>(nb)?;
    let z_bytes = Workspace::bytes_for::<f64>(nb)?;
    let panel_phase = vec_bytes.checked_add(z_bytes).ok_or_else(overflow)?;
    let mut max_apply = 0_usize;
    for b0 in (0..n).step_by(nb) {
        let kb = (n - b0).min(nb);
        let b1 = b0 + kb;
        if b1 < n {
            max_apply = max_apply.max(tpmqrt_scratch_bytes(bot_rows, kb, n - b1)?);
        }
    }
    t_bytes
        .checked_add(tau_bytes)
        .and_then(|b| b.checked_add(panel_phase.max(max_apply)))
        .ok_or_else(overflow)
}

/// Factor stacked `[r_top; bot]` (`r_top` is `n x n` column-major upper-triangular, `bot` is
/// `bot_rows x n` column-major; when `upper_bot == true`, `bot` is `n x n` upper-triangular) in
/// place via blocked compact-WY `dtpqrt` panels of width `nb`.
fn factor_tpqrt_blocked(
    r_top: &mut [f64],
    bot: &mut [f64],
    bot_rows: usize,
    n: usize,
    upper_bot: bool,
    nb: usize,
    mut frame: WorkspaceFrame<'_>,
) -> Result<()> {
    if n == 0 || bot_rows == 0 {
        return Ok(());
    }
    let (t_buf, rest) = frame.reborrow().try_alloc::<f64>(nb * nb)?;
    let (taus_buf, mut step_frame) = rest.try_alloc::<f64>(nb)?;

    let mut b0 = 0_usize;
    while b0 < n {
        let kb = (n - b0).min(nb);
        let b1 = b0 + kb;
        let active_bot_rows = if upper_bot { b1 } else { bot_rows };

        {
            let (vec_buf, sub_frame) = step_frame
                .reborrow()
                .try_alloc::<f64>(active_bot_rows + 1)?;
            let (dots_buf, _) = sub_frame.try_alloc::<f64>(nb)?;
            for (loc_j, tau_slot) in taus_buf.iter_mut().enumerate().take(kb) {
                let j = b0 + loc_j;
                let col_bot_rows = if upper_bot { j + 1 } else { bot_rows };
                vec_buf[0] = r_top[j * n + j];
                vec_buf[1..=col_bot_rows]
                    .copy_from_slice(&bot[j * bot_rows..j * bot_rows + col_bot_rows]);
                let (beta, tau) = householder_reflector(&mut vec_buf[..=col_bot_rows]);
                if !beta.is_finite() || !tau.is_finite() {
                    return Err(Error::NumericalInstability {
                        detail: format!(
                            "triangular QR merge Householder reflector overflowed at column {j}"
                        ),
                    });
                }
                r_top[j * n + j] = beta;
                *tau_slot = tau;
                bot[j * bot_rows..j * bot_rows + col_bot_rows]
                    .copy_from_slice(&vec_buf[1..=col_bot_rows]);
                if upper_bot && col_bot_rows < active_bot_rows {
                    bot[j * bot_rows + col_bot_rows..j * bot_rows + active_bot_rows].fill(0.0);
                }

                if tau != 0.0 && j + 1 < b1 {
                    let rem_cols = b1 - 1 - j;
                    let (bot_done, bot_rem) = bot.split_at_mut((j + 1) * bot_rows);
                    let w_col = &bot_done[j * bot_rows..j * bot_rows + col_bot_rows];
                    if col_bot_rows >= 32 && rem_cols >= 2 {
                        let bot_rem_mat = MatRef::from_strided_slice(
                            bot_rem,
                            col_bot_rows,
                            rem_cols,
                            1,
                            bot_rows,
                        )?;
                        let dots = &mut dots_buf[..rem_cols];
                        gemv_panel_into(0.0, dots, 1.0, bot_rem_mat.transpose(), w_col)?;
                        for (c_off, &dot) in dots.iter().enumerate() {
                            let c = j + 1 + c_off;
                            let coeff = tau * (r_top[c * n + j] + dot);
                            r_top[c * n + j] -= coeff;
                            if coeff != 0.0 {
                                axpy(
                                    -coeff,
                                    w_col,
                                    &mut bot_rem[c_off * bot_rows..c_off * bot_rows + col_bot_rows],
                                )?;
                            }
                        }
                    } else {
                        with_fma(
                            #[inline(always)]
                            || {
                                for c_off in 0..rem_cols {
                                    let c = j + 1 + c_off;
                                    let bot_c = &mut bot_rem
                                        [c_off * bot_rows..c_off * bot_rows + col_bot_rows];
                                    let mut dot = 0.0_f64;
                                    for (&wi, &bi) in w_col.iter().zip(bot_c.iter()) {
                                        dot = wi.mul_add(bi, dot);
                                    }
                                    let coeff = tau * (r_top[c * n + j] + dot);
                                    r_top[c * n + j] -= coeff;
                                    if coeff != 0.0 {
                                        let neg_c = -coeff;
                                        for (bi, &wi) in bot_c.iter_mut().zip(w_col.iter()) {
                                            *bi = neg_c.mul_add(wi, *bi);
                                        }
                                    }
                                }
                            },
                        );
                    }
                }
            }
        }

        if b1 < n {
            let n_trail = n - b1;
            let (bot_panel_slice, bot_trail_slice) = bot.split_at_mut(b1 * bot_rows);
            let w_panel = MatRef::from_strided_slice(
                &bot_panel_slice[b0 * bot_rows..],
                active_bot_rows,
                kb,
                1,
                bot_rows,
            )?;
            let mut t_blk = MatMut::from_col_major_slice_mut(&mut t_buf[..kb * kb], kb, kb)?;
            build_tpqrt_panel_t(
                w_panel,
                &taus_buf[..kb],
                t_blk.reborrow_mut(),
                step_frame.reborrow(),
            )?;

            let c_top =
                MatMut::from_strided_slice_mut(&mut r_top[b1 * n + b0..], kb, n_trail, 1, n)?;
            let c_bot = MatMut::from_strided_slice_mut(
                bot_trail_slice,
                active_bot_rows,
                n_trail,
                1,
                bot_rows,
            )?;
            tpmqrt_apply_pair(
                w_panel,
                t_blk.as_ref(),
                c_top,
                c_bot,
                true,
                step_frame.reborrow(),
            )?;
        }

        b0 = b1;
    }
    Ok(())
}

fn build_tpqrt_panel_t(
    w: MatRef<'_, f64>,
    taus: &[f64],
    mut t_out: MatMut<'_, f64>,
    frame: WorkspaceFrame<'_>,
) -> Result<()> {
    let k = taus.len();
    let m2 = w.nrows();
    let (z_buf, _) = frame.try_alloc::<f64>(k)?;
    let (w_flat, w_cs) = w
        .try_strided_col_major()
        .ok_or_else(|| Error::InvalidInput {
            detail: "internal tpqrt W panel is not column-major".to_owned(),
        })?;

    for (j, &tau_j) in taus.iter().enumerate() {
        for i in (j + 1)..k {
            t_out[(i, j)] = 0.0;
        }
        t_out[(j, j)] = tau_j;
        if j == 0 {
            continue;
        }
        if tau_j == 0.0 || m2 == 0 {
            for r in 0..j {
                t_out[(r, j)] = 0.0;
            }
            continue;
        }
        let z = &mut z_buf[..j];
        let w_j = &w_flat[j * w_cs..j * w_cs + m2];
        let w_prev = w.submatrix(0, 0, m2, j)?;
        gemv_panel_into(0.0, z, -tau_j, w_prev.transpose(), w_j)?;

        with_fma(
            #[inline(always)]
            || {
                for r in 0..j {
                    let mut sum = 0.0_f64;
                    for (c, &zc) in z.iter().enumerate().skip(r) {
                        sum = t_out[(r, c)].mul_add(zc, sum);
                    }
                    t_out[(r, j)] = sum;
                }
            },
        );
    }
    Ok(())
}

/// Return the 64-byte aligned [`Workspace`] byte budget required by [`merge_triangular_qr_into`]
/// for $n \times n$ upper-triangular factors (`0` heap allocations when pre-allocated).
///
/// # Errors
///
/// Returns [`Error::AllocationFailed`] if the required scratch byte count overflows addressable
/// allocation limits.
pub fn triangular_qr_merge_workspace_bytes(n: usize) -> Result<usize> {
    if n == 0 {
        return Ok(0);
    }
    let overflow = || Error::AllocationFailed {
        bytes: usize::MAX,
        align: 64,
    };
    let nn = n.checked_mul(n).ok_or_else(overflow)?;
    let two_nn = nn.checked_mul(2).ok_or_else(overflow)?;
    let work_bytes = Workspace::bytes_for::<f64>(two_nn)?;
    let out_bytes = Workspace::bytes_for::<f64>(nn)?;
    let shifts_bytes = Workspace::bytes_for::<i32>(n)?;
    let flags_bytes = Workspace::bytes_for::<u8>(n)?;
    let panel_bytes = tpqrt_panel_scratch_bytes(n, n, TPQRT_NB.min(n))?;
    work_bytes
        .checked_add(out_bytes)
        .and_then(|b| b.checked_add(shifts_bytes))
        .and_then(|b| b.checked_add(flags_bytes))
        .and_then(|b| b.checked_add(panel_bytes))
        .ok_or_else(overflow)
}

/// Merge two $n \times n$ upper-triangular QR factors `r_top` and `r_bot` into an $n \times n$
/// upper-triangular factor `r_out` via blocked compact-WY Householder reduction (`dtpqrt`),
/// performing strictly `0` heap allocations when `ws` holds at least
/// [`triangular_qr_merge_workspace_bytes`]`(n)` bytes.
///
/// Computes $\begin{bmatrix} R_{\text{top}} \\ R_{\text{bot}} \end{bmatrix} = Q \begin{bmatrix} R_{\text{out}} \\ 0 \end{bmatrix}$
/// in $\approx \frac{2}{3} n^3$ BLAS-3 FLOPs with per-column exact power-of-two equilibration,
/// satisfying $R_{\text{out}}^\top R_{\text{out}} = R_{\text{top}}^\top R_{\text{top}} + R_{\text{bot}}^\top R_{\text{bot}}$
/// and matching monolithic [`super::UnpivotedQr`] up to canonical row signs.
///
/// Strict lower-triangular entries (`i > j`) of `r_top` and `r_bot` are unread on input, and the
/// strict lower triangle of `r_out` is zeroed on output. On any error, `r_out` is left completely
/// unmodified.
///
/// # Errors
///
/// Returns [`Error::DimensionMismatch`] if `r_top`, `r_bot`, or `r_out` are not square $n \times n$
/// with matching order `n`, [`Error::NonFiniteInput`] if the upper triangle (`i <= j`) of `r_top`
/// or `r_bot` contains `NaN` or `±Inf`, [`Error::NumericalInstability`] if an entry of `r_out`
/// overflows finite `f64` or a nonzero column underflows to zero, or [`Error::AllocationFailed`]
/// if workspace growth fails.
pub fn merge_triangular_qr_into(
    r_top: MatRef<'_, f64>,
    r_bot: MatRef<'_, f64>,
    mut r_out: MatMut<'_, f64>,
    ws: &mut Workspace,
) -> Result<()> {
    let n = r_top.nrows();
    if r_top.ncols() != n {
        return Err(Error::DimensionMismatch {
            context: "merge_triangular_qr_into square r_top".to_owned(),
            expected: n,
            actual: r_top.ncols(),
        });
    }
    if r_bot.nrows() != n || r_bot.ncols() != n {
        return Err(Error::DimensionMismatch {
            context: "merge_triangular_qr_into r_bot shape".to_owned(),
            expected: n,
            actual: if r_bot.nrows() != n {
                r_bot.nrows()
            } else {
                r_bot.ncols()
            },
        });
    }
    if r_out.nrows() != n || r_out.ncols() != n {
        return Err(Error::DimensionMismatch {
            context: "merge_triangular_qr_into r_out shape".to_owned(),
            expected: n,
            actual: if r_out.nrows() != n {
                r_out.nrows()
            } else {
                r_out.ncols()
            },
        });
    }
    validate_upper_finite_named("r_top", r_top)?;
    validate_upper_finite_named("r_bot", r_bot)?;
    if n == 0 {
        return Ok(());
    }

    let needed = triangular_qr_merge_workspace_bytes(n)?;
    let frame = ws.try_scope(needed)?;
    let nn = n * n;
    let (work_both, frame) = frame.try_alloc_zeroed::<f64>(2 * nn)?;
    let (work_top, work_bot) = work_both.split_at_mut(nn);
    let (validated_out, frame) = frame.try_alloc_zeroed::<f64>(nn)?;
    let (col_shifts, frame) = frame.try_alloc::<i32>(n)?;
    let (col_nz_u8, panel_frame) = frame.try_alloc::<u8>(n)?;

    let mut any_nonzero = false;
    for j in 0..n {
        let top_col = &mut work_top[j * n..j * n + j + 1];
        let bot_col = &mut work_bot[j * n..j * n + j + 1];
        let mut min_abs = f64::INFINITY;
        let mut max_abs = 0.0_f64;
        for i in 0..=j {
            let vt = r_top[(i, j)];
            let vb = r_bot[(i, j)];
            top_col[i] = vt;
            bot_col[i] = vb;
            let at = vt.abs();
            if at != 0.0 {
                min_abs = min_abs.min(at);
                max_abs = max_abs.max(at);
            }
            let ab = vb.abs();
            if ab != 0.0 {
                min_abs = min_abs.min(ab);
                max_abs = max_abs.max(ab);
            }
        }
        if max_abs == 0.0 {
            col_nz_u8[j] = 0;
            col_shifts[j] = 0;
            continue;
        }
        any_nonzero = true;
        col_nz_u8[j] = 1;
        let shift = column_pow2_shift(ilog2_floor_pos(min_abs), ilog2_floor_pos(max_abs));
        col_shifts[j] = shift;
        if shift != 0 {
            if (-1022..=1023).contains(&shift) {
                let mult = pow2_f64(shift);
                for v in top_col.iter_mut() {
                    *v *= mult;
                }
                for v in bot_col.iter_mut() {
                    *v *= mult;
                }
            } else {
                for v in top_col.iter_mut() {
                    *v = scale_by_pow2_exp(*v, shift);
                }
                for v in bot_col.iter_mut() {
                    *v = scale_by_pow2_exp(*v, shift);
                }
            }
        }
    }

    if !any_nonzero {
        r_out.fill(0.0);
        return Ok(());
    }

    factor_tpqrt_blocked(work_top, work_bot, n, n, true, TPQRT_NB.min(n), panel_frame)?;

    unscale_and_check_cols(
        work_top,
        validated_out,
        n,
        col_shifts,
        col_nz_u8,
        "merge_triangular_qr_into",
    )?;
    let clean_ref = MatRef::from_col_major_slice(validated_out, n, n)?;
    copy_input(clean_ref, r_out)
}

/// Allocating wrapper around [`merge_triangular_qr_into`] returning the merged $n \times n$
/// upper-triangular QR factor $R$.
///
/// # Errors
///
/// Same error conditions as [`merge_triangular_qr_into`].
pub fn merge_triangular_qr(r_top: MatRef<'_, f64>, r_bot: MatRef<'_, f64>) -> Result<Mat<f64>> {
    let n = r_top.nrows();
    if r_top.ncols() != n {
        return Err(Error::DimensionMismatch {
            context: "merge_triangular_qr square r_top".to_owned(),
            expected: n,
            actual: r_top.ncols(),
        });
    }
    let mut r_out = Mat::<f64>::try_zeros(n, n)?;
    let mut ws = Workspace::new();
    merge_triangular_qr_into(r_top, r_bot, r_out.as_mut(), &mut ws)?;
    Ok(r_out)
}

/// Return the 64-byte aligned [`Workspace`] byte budget required by
/// [`update_triangular_qr_panel_in_place`] for an $n \times n$ upper-triangular factor and a
/// `panel_nrows x n` dense row panel (`0` heap allocations when pre-allocated).
///
/// # Errors
///
/// Returns [`Error::AllocationFailed`] if the required scratch byte count overflows addressable
/// allocation limits.
pub fn triangular_qr_panel_workspace_bytes(panel_nrows: usize, n: usize) -> Result<usize> {
    if n == 0 || panel_nrows == 0 {
        return Ok(0);
    }
    let overflow = || Error::AllocationFailed {
        bytes: usize::MAX,
        align: 64,
    };
    let nn = n.checked_mul(n).ok_or_else(overflow)?;
    let mn = panel_nrows.checked_mul(n).ok_or_else(overflow)?;
    let r_bytes = Workspace::bytes_for::<f64>(nn)?;
    let out_bytes = Workspace::bytes_for::<f64>(nn)?;
    let panel_bytes = Workspace::bytes_for::<f64>(mn)?;
    let shifts_bytes = Workspace::bytes_for::<i32>(n)?;
    let flags_bytes = Workspace::bytes_for::<u8>(n)?;
    let panel_nb = panel_block_width(panel_nrows, n);
    let factor_bytes = tpqrt_panel_scratch_bytes(panel_nrows, n, panel_nb)?;
    r_bytes
        .checked_add(out_bytes)
        .and_then(|b| b.checked_add(panel_bytes))
        .and_then(|b| b.checked_add(shifts_bytes))
        .and_then(|b| b.checked_add(flags_bytes))
        .and_then(|b| b.checked_add(factor_bytes))
        .ok_or_else(overflow)
}

/// Update an $n \times n$ upper-triangular QR factor `r` in place with a dense $m \times n$ row
/// chunk `panel` via blocked compact-WY Householder reduction (`dtpqrt` with $L = 0$), performing
/// strictly `0` heap allocations when `ws` holds at least
/// [`triangular_qr_panel_workspace_bytes`]`(panel.nrows(), n)` bytes.
///
/// Computes $\begin{bmatrix} R \\ \text{panel} \end{bmatrix} = Q \begin{bmatrix} \tilde{R} \\ 0 \end{bmatrix}$
/// in $O(m n^2)$ BLAS-3 FLOPs without forming normal equations or row-by-row Givens rotations.
/// Strict lower-triangular entries (`i > j`) of `r` are unread on input and zeroed on output;
/// `panel` is never mutated, and on any error `r` is left completely unmodified.
///
/// # Errors
///
/// Returns [`Error::DimensionMismatch`] if `r` is not square $n \times n$ or `panel.ncols() != n`,
/// [`Error::NonFiniteInput`] if the upper triangle of `r` or any entry of `panel` is non-finite,
/// [`Error::NumericalInstability`] on overflow or full-column underflow, or
/// [`Error::AllocationFailed`] if workspace growth fails.
pub fn update_triangular_qr_panel_in_place(
    mut r: MatMut<'_, f64>,
    panel: MatRef<'_, f64>,
    ws: &mut Workspace,
) -> Result<()> {
    let n = r.nrows();
    if r.ncols() != n {
        return Err(Error::DimensionMismatch {
            context: "update_triangular_qr_panel_in_place square r".to_owned(),
            expected: n,
            actual: r.ncols(),
        });
    }
    if panel.ncols() != n {
        return Err(Error::DimensionMismatch {
            context: "update_triangular_qr_panel_in_place panel cols".to_owned(),
            expected: n,
            actual: panel.ncols(),
        });
    }
    let m = panel.nrows();
    if n == 0 {
        return Ok(());
    }
    if m == 0 {
        validate_upper_finite_named("r", r.as_ref())?;
        for j in 0..(n - 1) {
            for i in (j + 1)..n {
                r[(i, j)] = 0.0;
            }
        }
        return Ok(());
    }

    let needed = triangular_qr_panel_workspace_bytes(m, n)?;
    let frame = ws.try_scope(needed)?;
    let nn = n * n;
    let mn = m * n;
    let (work_r, frame) = frame.try_alloc_zeroed::<f64>(nn)?;
    let (validated_out, frame) = frame.try_alloc_zeroed::<f64>(nn)?;
    let (work_p, frame) = frame.try_alloc::<f64>(mn)?;
    let (col_shifts, frame) = frame.try_alloc::<i32>(n)?;
    let (col_nz_u8, factor_frame) = frame.try_alloc::<u8>(n)?;

    copy_input(panel, MatMut::from_col_major_slice_mut(work_p, m, n)?)?;

    // Fast single-pass bit-range screen `[2^-400, 2^401)`: proves finiteness of both `r` (upper)
    // and `panel` and `shift == 0` without redundant validation + min/max scans.
    let mut all_unshifted = true;
    let mut any_nonzero = false;
    for j in 0..n {
        let r_col = &mut work_r[j * n..j * n + j + 1];
        let p_col = &work_p[j * m..(j + 1) * m];
        let mut col_nz = 0_u64;
        for (i, slot) in r_col.iter_mut().enumerate() {
            let vr = r[(i, j)];
            *slot = vr;
            let bits = vr.to_bits() & 0x7fff_ffff_ffff_ffff;
            col_nz |= bits;
            if bits != 0 && !(UNSHIFTED_LO_BITS..UNSHIFTED_HI_EXCL_BITS).contains(&bits) {
                all_unshifted = false;
            }
        }
        for &vp in p_col {
            let bits = vp.to_bits() & 0x7fff_ffff_ffff_ffff;
            col_nz |= bits;
            if bits != 0 && !(UNSHIFTED_LO_BITS..UNSHIFTED_HI_EXCL_BITS).contains(&bits) {
                all_unshifted = false;
            }
        }
        let nz = u8::from(col_nz != 0);
        col_nz_u8[j] = nz;
        col_shifts[j] = 0;
        if nz != 0 {
            any_nonzero = true;
        }
    }

    if !all_unshifted {
        validate_upper_finite_named("r", r.as_ref())?;
        validate_finite_mat_named("panel", panel)?;
        any_nonzero = false;
        for j in 0..n {
            let r_col = &mut work_r[j * n..j * n + j + 1];
            let p_col = &mut work_p[j * m..(j + 1) * m];
            let mut min_abs = f64::INFINITY;
            let mut max_abs = 0.0_f64;
            for &vr in r_col.iter() {
                let ar = vr.abs();
                if ar != 0.0 {
                    min_abs = min_abs.min(ar);
                    max_abs = max_abs.max(ar);
                }
            }
            for &vp in p_col.iter() {
                let ap = vp.abs();
                if ap != 0.0 {
                    min_abs = min_abs.min(ap);
                    max_abs = max_abs.max(ap);
                }
            }
            if max_abs == 0.0 {
                col_nz_u8[j] = 0;
                col_shifts[j] = 0;
                continue;
            }
            any_nonzero = true;
            col_nz_u8[j] = 1;
            let shift = column_pow2_shift(ilog2_floor_pos(min_abs), ilog2_floor_pos(max_abs));
            col_shifts[j] = shift;
            if shift != 0 {
                if (-1022..=1023).contains(&shift) {
                    let mult = pow2_f64(shift);
                    for v in r_col.iter_mut() {
                        *v *= mult;
                    }
                    for v in p_col.iter_mut() {
                        *v *= mult;
                    }
                } else {
                    for v in r_col.iter_mut() {
                        *v = scale_by_pow2_exp(*v, shift);
                    }
                    for v in p_col.iter_mut() {
                        *v = scale_by_pow2_exp(*v, shift);
                    }
                }
            }
        }
    }

    if !any_nonzero {
        r.fill(0.0);
        return Ok(());
    }

    let panel_nb = panel_block_width(m, n);
    factor_tpqrt_blocked(work_r, work_p, m, n, false, panel_nb, factor_frame)?;

    unscale_and_check_cols(
        work_r,
        validated_out,
        n,
        col_shifts,
        col_nz_u8,
        "update_triangular_qr_panel_in_place",
    )?;
    let clean_ref = MatRef::from_col_major_slice(validated_out, n, n)?;
    copy_input(clean_ref, r)
}

fn unscale_and_check_cols(
    raw_r: &[f64],
    dst_r: &mut [f64],
    n: usize,
    col_shifts: &[i32],
    col_nz_u8: &[u8],
    op: &str,
) -> Result<()> {
    for j in 0..n {
        let src_col = &raw_r[j * n..j * n + j + 1];
        let dst_col = &mut dst_r[j * n..j * n + j + 1];
        let unscale = col_shifts[j].saturating_neg();
        let mut any_nz_r = false;
        for (&raw, dst) in src_col.iter().zip(dst_col.iter_mut()) {
            if !raw.is_finite() {
                return Err(Error::NumericalInstability {
                    detail: format!("{op} produced non-finite R entry at col {j}"),
                });
            }
            let val = if unscale == 0 {
                raw
            } else {
                scale_by_pow2_exp(raw, unscale)
            };
            if !val.is_finite() {
                return Err(Error::NumericalInstability {
                    detail: format!("{op} R entry overflowed finite f64 at col {j}"),
                });
            }
            if val != 0.0 {
                any_nz_r = true;
            }
            *dst = val;
        }
        if col_nz_u8[j] != 0 && !any_nz_r {
            return Err(Error::NumericalInstability {
                detail: format!("{op} nonzero column {j} underflowed to zero in R"),
            });
        }
    }
    Ok(())
}
