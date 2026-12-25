//! Stage 1 (`sy2sb`) of two-stage Successive Band Reduction (SBR) for real symmetric matrices:
//!
//! Reduces an $n \times n$ dense lower-triangular symmetric matrix `work` to lower band storage
//! `ab` (`(2 * b) x n`) using panel QR, dynamic-work-stealing deterministic row-strip symmetric
//! products ($Z = M_{\text{sym\_lower}} V_k$, 100% unit-stride BLIS operands with `0`-ULP
//! `1T == 2T == 4T == 8T` bitwise parity), and native BLIS triangular rank-$2b$ trailing updates
//! (`gemmt_lower_into_with_frame`), while leaving the strict upper triangle ($i < j$) of `work`
//! completely unread and unmodified.

use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

use crate::spectral::{checked_reflector, parallel_segments};
use linearspan_blas::blas1::with_fma;
use linearspan_blas::blas2::gemv_panel_into;
use linearspan_blas::blas3::{gemm_workspace_bytes, gemmt_workspace_bytes};
use linearspan_blas::{apply_givens_cols, givens_rotation, householder_reflector};
use linearspan_core::{
    Error, MatMut, MatRef, Par, Result, Workspace, WorkspaceFrame, execute_chunks, l2_norm,
    validate_finite_slice_named,
};

use super::sbr::{SBR_B_LARGE, panel_gemm_par, solve_secular_roots_dynamic};
use super::tridiag::{
    build_panel_wy_t, ger_panel_col_major, sbr_gemm_with_frame as gemm_into_with_frame,
    sbr_gemmt_lower_with_frame,
};
use super::tridiag_eig_qr;
use crate::{centered_spectrum_shift, ilog2_floor_pos, scale_by_pow2_exp};

/// Base output row-strip height (`64 x 64 x 8 B = 32 KiB`, L1d-resident) for disjoint unit-stride
/// row strips of $Z = M_{\text{sym\_lower}} V_k$.
#[cfg(not(miri))]
const SYMM_OUT_TILE: usize = 64;
#[cfg(miri)]
const SYMM_OUT_TILE: usize = 16;

/// Trailing dimension threshold activating multi-worker dynamic strip claiming on
/// $Z = M_{\text{sym\_lower}} V_k$. Every strip's inner GEMMs are independent of [`Par`], so
/// `1T == 2T == 4T == 8T` is `0`-ULP identical across all sizes and scheduling orders.
#[cfg(not(miri))]
const PAR_SYMM_MIN: usize = 256;
#[cfg(miri)]
const PAR_SYMM_MIN: usize = 32;

/// Maximum concurrent workers and stack strip slots (`0` heap allocations).
const MAX_SYMM_WORKERS: usize = 8;
const MAX_SYMM_STRIPS: usize = 128;

#[inline]
const fn alloc_overflow() -> Error {
    Error::AllocationFailed {
        bytes: usize::MAX,
        align: 64,
    }
}

#[inline]
const fn symm_strip_height(m: usize) -> usize {
    let mult = m.div_ceil(SYMM_OUT_TILE * MAX_SYMM_STRIPS);
    SYMM_OUT_TILE * if mult == 0 { 1 } else { mult }
}

#[inline]
fn symm_worker_frame_bytes(m_max: usize, b: usize) -> Result<usize> {
    let strip_h = symm_strip_height(m_max);
    let tile_dim = m_max.min(strip_h);
    let tile_bytes = Workspace::bytes_for::<f64>(tile_dim * tile_dim)?;
    let g_diag = gemm_workspace_bytes(tile_dim, b, tile_dim, Par::Seq)?;
    let g_off = gemm_workspace_bytes(tile_dim, b, m_max, Par::Seq)?;
    tile_bytes
        .checked_add(g_diag.max(g_off))
        .ok_or_else(alloc_overflow)
}

/// Scratch bytes required in `frame` by [`sy2sb_with_frame`] for an $n \times n$ matrix with
/// semi-bandwidth `b` (monotone non-decreasing in `par.partition_budget()`).
pub(crate) fn sy2sb_frame_bytes(n: usize, b: usize, par: Par) -> Result<usize> {
    if n <= b {
        return Ok(0);
    }
    let m_max = n - b;
    let two_b = b.checked_mul(2).ok_or_else(alloc_overflow)?;
    let w_bytes = Workspace::bytes_for::<f64>(m_max.checked_mul(b).ok_or_else(alloc_overflow)?)?;
    let vw_bytes =
        Workspace::bytes_for::<f64>(m_max.checked_mul(two_b).ok_or_else(alloc_overflow)?)?;
    let aux_elems = (m_max.checked_mul(two_b).ok_or_else(alloc_overflow)?).max(
        m_max
            .checked_mul(b)
            .and_then(|v| v.checked_add(2 * b * b))
            .ok_or_else(alloc_overflow)?,
    );
    let wv_bytes = Workspace::bytes_for::<f64>(aux_elems)?;

    let worker_slots = if cfg!(feature = "rayon") && m_max >= PAR_SYMM_MIN {
        par.partition_budget().clamp(1, MAX_SYMM_WORKERS)
    } else {
        1
    };
    let symm_bytes = symm_worker_frame_bytes(m_max, b)?
        .checked_mul(worker_slots)
        .ok_or_else(alloc_overflow)?;

    let g_yt = gemm_workspace_bytes(m_max, b, b, par)?;
    let g_vty = gemm_workspace_bytes(b, b, m_max, Par::Seq)?;
    let g_kk = gemm_workspace_bytes(b, b, b, Par::Seq)?;
    let g_syr2k = gemmt_workspace_bytes(m_max, two_b, par)?;
    let rem_max = symm_bytes.max(g_yt).max(g_vty).max(g_kk).max(g_syr2k);

    w_bytes
        .checked_add(vw_bytes)
        .and_then(|v| v.checked_add(wv_bytes))
        .and_then(|v| v.checked_add(rem_max))
        .ok_or_else(alloc_overflow)
}

/// Compute disjoint output row strip `Z[r0..r0+bp, 0..bk]` (`bp x bk`, column-major in
/// `strip_out`) of $Z = M_{\text{sym\_lower}} V_k$ using 100% unit-stride BLIS GEMM operands and
/// reading strictly entries $(i, j)$ with $i \ge j$ of `m_trail`:
/// 1. `r0 > 0`: `strip_out = M[r0..r0+bp, 0..r0] * V[0..r0, :]` (`FFF`, strictly `i > j`)
/// 2. Diagonal mirrored `bp x bp` sub-blocks: `strip_out += tile_sym * V[c0..c0+bp, :]` (`FFF`, `i >= j`)
/// 3. `r0 + bp < m`: `strip_out += M[r0+bp..m, r0..r0+bp]^T * V[r0+bp..m, :]` (`CFF` unit-stride, strictly `i > j`)
fn compute_symm_row_strip(
    m_trail: MatRef<'_, f64>,
    v_panel: MatRef<'_, f64>,
    r0: usize,
    bp: usize,
    strip_out: &mut [f64],
    frame: WorkspaceFrame<'_>,
) -> Result<()> {
    let m = m_trail.nrows();
    let bk = v_panel.ncols();
    let (tile_buf, mut gemm_frame) = frame.try_alloc::<f64>(bp * bp)?;
    let mut z_strip = MatMut::from_col_major_slice_mut(&mut strip_out[..bp * bk], bp, bk)?;

    let beta_diag = if r0 > 0 {
        let m_left = m_trail.submatrix(r0, 0, bp, r0)?;
        let v_left = v_panel.subrows(0, r0)?;
        gemm_into_with_frame(
            0.0,
            z_strip.reborrow_mut(),
            1.0,
            m_left,
            v_left,
            Par::Seq,
            gemm_frame.reborrow(),
        )?;
        1.0
    } else {
        0.0
    };

    for j in 0..bp {
        tile_buf[j * bp + j] = m_trail[(r0 + j, r0 + j)];
        for i in (j + 1)..bp {
            let v = m_trail[(r0 + i, r0 + j)];
            tile_buf[j * bp + i] = v;
            tile_buf[i * bp + j] = v;
        }
    }
    let tile_ref = MatRef::from_col_major_slice(tile_buf, bp, bp)?;
    let v_mid = v_panel.subrows(r0, bp)?;
    gemm_into_with_frame(
        beta_diag,
        z_strip.reborrow_mut(),
        1.0,
        tile_ref,
        v_mid,
        Par::Seq,
        gemm_frame.reborrow(),
    )?;

    let r_end = r0 + bp;
    let rem = m - r_end;
    if rem > 0 {
        let m_bot = m_trail.submatrix(r_end, r0, rem, bp)?;
        let v_bot = v_panel.subrows(r_end, rem)?;
        gemm_into_with_frame(
            1.0,
            z_strip,
            1.0,
            m_bot.transpose(),
            v_bot,
            Par::Seq,
            gemm_frame,
        )?;
    }
    Ok(())
}

/// Compute $Z = M_{\text{sym\_lower}} V_k$ (`m x bk`, column-major in `z0_buf[..m * bk]`), reading
/// strictly the lower triangle ($i \ge j$) of `m_trail` across dynamically claimed `64`-row
/// disjoint output strips (`0` partial-sum buffers, dynamic load balancing across heterogeneous
/// cores, and `0`-ULP `1T == 2T == 4T == 8T` bitwise determinism).
fn symm_lower_v_with_frame(
    m_trail: MatRef<'_, f64>,
    v_panel: MatRef<'_, f64>,
    z0_buf: &mut [f64],
    stage_buf: &mut [f64],
    par: Par,
    mut frame: WorkspaceFrame<'_>,
) -> Result<()> {
    let m = m_trail.nrows();
    let bk = v_panel.ncols();
    if m == 0 || bk == 0 {
        return Ok(());
    }
    let strip_h = symm_strip_height(m);
    let num_strips = m.div_ceil(strip_h);
    let nworkers = if cfg!(feature = "rayon") && m >= PAR_SYMM_MIN {
        par.partition_budget().min(MAX_SYMM_WORKERS).min(num_strips)
    } else {
        1
    };

    if nworkers <= 1 {
        for s in 0..num_strips {
            let r0 = s * strip_h;
            let bp = (m - r0).min(strip_h);
            let strip_out = &mut stage_buf[r0 * bk..(r0 + bp) * bk];
            compute_symm_row_strip(m_trail, v_panel, r0, bp, strip_out, frame.reborrow())?;
        }
    } else {
        type StripJob<'a> = (usize, usize, &'a mut [f64]);
        let mut strip_slots: [Mutex<Option<StripJob<'_>>>; MAX_SYMM_STRIPS] =
            [const { Mutex::new(None) }; MAX_SYMM_STRIPS];
        let mut rem_stage = &mut stage_buf[..m * bk];
        for (s, slot) in strip_slots.iter_mut().enumerate().take(num_strips) {
            let r0 = s * strip_h;
            let bp = (m - r0).min(strip_h);
            let (chunk, next) = rem_stage.split_at_mut(bp * bk);
            *slot.get_mut().unwrap_or_else(|e| e.into_inner()) = Some((r0, bp, chunk));
            rem_stage = next;
        }

        let per_worker = symm_worker_frame_bytes(m, bk)?;
        let mut worker_frames: [Mutex<Option<WorkspaceFrame<'_>>>; MAX_SYMM_WORKERS] =
            [const { Mutex::new(None) }; MAX_SYMM_WORKERS];
        let worker_errs: [Mutex<Result<()>>; MAX_SYMM_WORKERS] =
            [const { Mutex::new(Ok(())) }; MAX_SYMM_WORKERS];
        let mut rem_f = frame.reborrow();
        for slot in worker_frames.iter_mut().take(nworkers) {
            let (wf, tail) = rem_f.try_split_bytes(per_worker)?;
            *slot.get_mut().unwrap_or_else(|e| e.into_inner()) = Some(wf);
            rem_f = tail;
        }

        let next_strip = AtomicUsize::new(0);
        execute_chunks(par, nworkers, 1, |w_start, w_end| {
            for w_idx in w_start..w_end {
                let Some(mut wf) = worker_frames[w_idx]
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .take()
                else {
                    continue;
                };
                loop {
                    let s = next_strip.fetch_add(1, Ordering::Relaxed);
                    if s >= num_strips {
                        break;
                    }
                    let Some((r0, bp, strip_out)) = strip_slots[s]
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .take()
                    else {
                        continue;
                    };
                    if let Err(err) =
                        compute_symm_row_strip(m_trail, v_panel, r0, bp, strip_out, wf.reborrow())
                    {
                        *worker_errs[w_idx].lock().unwrap_or_else(|e| e.into_inner()) = Err(err);
                        break;
                    }
                }
            }
        });
        for err_slot in worker_errs.into_iter().take(nworkers) {
            err_slot.into_inner().unwrap_or_else(|e| e.into_inner())?;
        }
    }

    for s in 0..num_strips {
        let r0 = s * strip_h;
        let bp = (m - r0).min(strip_h);
        let src = &stage_buf[r0 * bk..(r0 + bp) * bk];
        for col in 0..bk {
            z0_buf[col * m + r0..col * m + r0 + bp].copy_from_slice(&src[col * bp..(col + 1) * bp]);
        }
    }
    Ok(())
}

/// Parallel BLAS-3 lower-triangle rank-$2 k_b$ update
/// $M_{\text{lower}} \leftarrow M_{\text{lower}} - V W^\top - W V^\top$ via a single native BLIS
/// [`gemmt_lower_into_with_frame`] pass, leaving the strict upper triangle ($i < j$) of `m_trail`
/// completely unread and unmodified.
fn syr2k_lower_par_with_frame(
    m_trail: MatMut<'_, f64>,
    v_trail: MatRef<'_, f64>,
    w_trail: MatRef<'_, f64>,
    vw_buf: &mut [f64],
    wv_buf: &mut [f64],
    par: Par,
    gemm_frame: WorkspaceFrame<'_>,
) -> Result<()> {
    let rem = m_trail.nrows();
    if rem == 0 {
        return Ok(());
    }
    let nb = v_trail.ncols();
    let two_nb = 2 * nb;
    for col in 0..nb {
        let v_col =
            v_trail
                .col(col)?
                .try_as_col_major_slice()
                .ok_or_else(|| Error::InvalidInput {
                    detail: "syr2k_lower_par_with_frame requires col-major v_trail".to_owned(),
                })?;
        let w_col =
            w_trail
                .col(col)?
                .try_as_col_major_slice()
                .ok_or_else(|| Error::InvalidInput {
                    detail: "syr2k_lower_par_with_frame requires col-major w_trail".to_owned(),
                })?;
        vw_buf[col * rem..(col + 1) * rem].copy_from_slice(v_col);
        vw_buf[(nb + col) * rem..(nb + col + 1) * rem].copy_from_slice(w_col);
        wv_buf[col * rem..(col + 1) * rem].copy_from_slice(w_col);
        wv_buf[(nb + col) * rem..(nb + col + 1) * rem].copy_from_slice(v_col);
    }
    let vw_mat = MatRef::from_col_major_slice(&vw_buf[..rem * two_nb], rem, two_nb)?;
    let wv_mat = MatRef::from_col_major_slice(&wv_buf[..rem * two_nb], rem, two_nb)?;
    sbr_gemmt_lower_with_frame(
        1.0,
        m_trail,
        -1.0,
        vw_mat,
        wv_mat.transpose(),
        par,
        gemm_frame,
    )
}

/// Stage 1 (`sy2sb`): Reduce an $n \times n$ dense lower-triangular symmetric matrix `work` to
/// lower band storage `ab` (`ldab x n`, where `ldab = 2 * b`) using 100% Level-3 BLAS trailing
/// updates while leaving the strict upper triangle of `work` completely unread and unmodified.
pub(crate) fn sy2sb_with_frame(
    mut work: MatMut<'_, f64>,
    ab: &mut [f64],
    mut t_s1: Option<&mut [f64]>,
    b: usize,
    par: Par,
    frame: WorkspaceFrame<'_>,
) -> Result<()> {
    let n = work.nrows();
    let ldab = 2 * b;
    ab[..ldab * n].fill(0.0);

    if n <= b {
        for j in 0..n {
            for i in j..n {
                ab[(i - j) + j * ldab] = work[(i, j)];
            }
        }
        return Ok(());
    }

    let m_max = n - b;
    let two_b = 2 * b;
    let aux_elems = (m_max * two_b).max(m_max * b + 2 * b * b);
    let (w_buf, f1) = frame.try_alloc::<f64>(m_max * b)?;
    let (vw_buf, f2) = f1.try_alloc::<f64>(m_max * two_b)?;
    let (wv_buf, mut rem_frame) = f2.try_alloc::<f64>(aux_elems)?;

    let mut panel_work = [0.0_f64; SBR_B_LARGE];
    let mut taus_panel = [0.0_f64; SBR_B_LARGE];
    let mut t_panel = [0.0_f64; SBR_B_LARGE * SBR_B_LARGE];

    let mut k0 = 0_usize;
    while k0 + b < n {
        let r0 = k0 + b;
        let m = n - r0;
        let bk = b.min(m);

        for j_loc in 0..bk {
            let j_glob = k0 + j_loc;
            for i_glob in j_glob..r0 {
                ab[(i_glob - j_glob) + j_glob * ldab] = work[(i_glob, j_glob)];
            }
        }

        {
            let mut p_mat = work.reborrow_mut().submatrix_mut(r0, k0, m, b)?;
            for j_loc in 0..bk {
                let j_glob = k0 + j_loc;
                for i_loc in 0..j_loc {
                    ab[(b + i_loc - j_loc) + j_glob * ldab] = p_mat[(i_loc, j_loc)];
                    p_mat[(i_loc, j_loc)] = 0.0;
                }
                let (beta, tau) = {
                    let mut col_view = p_mat.reborrow_mut().col_mut(j_loc)?;
                    let col_slice = col_view.try_as_col_major_slice_mut().ok_or_else(|| {
                        Error::InvalidInput {
                            detail: "sy2sb_with_frame requires column-major scratch".to_owned(),
                        }
                    })?;
                    checked_reflector(householder_reflector(&mut col_slice[j_loc..m]))?
                };
                ab[b + j_glob * ldab] = beta;
                taus_panel[j_loc] = tau;

                if tau != 0.0 && j_loc + 1 < b {
                    let rem_p = b - j_loc - 1;
                    let (left_p, right_p) = p_mat.reborrow_mut().split_at_col_mut(j_loc + 1)?;
                    let v_col = left_p.as_ref().col(j_loc)?;
                    let v_full =
                        v_col
                            .try_as_col_major_slice()
                            .ok_or_else(|| Error::InvalidInput {
                                detail: "sy2sb_with_frame requires column-major scratch".to_owned(),
                            })?;
                    let v_vec = &v_full[j_loc..m];
                    let panel_rem = right_p.submatrix_mut(j_loc, 0, m - j_loc, rem_p)?;
                    gemv_panel_into(
                        0.0,
                        &mut panel_work[..rem_p],
                        1.0,
                        panel_rem.as_ref().transpose(),
                        v_vec,
                    )?;
                    ger_panel_col_major(-tau, v_vec, &panel_work[..rem_p], panel_rem)?;
                }
            }
        }

        let (panel_area, trail_area) = work.reborrow_mut().split_at_col_mut(r0)?;
        let v_panel = panel_area.as_ref().submatrix(r0, k0, m, bk)?;
        build_panel_wy_t(v_panel, &taus_panel[..bk], &mut t_panel[..bk * bk])?;
        if let Some(t_dst) = t_s1.as_deref_mut() {
            for c in 0..bk {
                let dst_off = (k0 + c) * b;
                t_dst[dst_off..dst_off + bk].copy_from_slice(&t_panel[c * bk..(c + 1) * bk]);
            }
        }

        // Phase A: `Z = M_trail_lower * V_k` directly in `w_buf[..m * bk]` (`0` transposes!),
        // then `Y = Z * T_k`, `K = sym(T_k^T * (V_k^T * Y))`, `W = Y - 0.5 * V_k * K`.
        let mut m_trail = trail_area.subrows_mut(r0, m)?;
        symm_lower_v_with_frame(
            m_trail.as_ref(),
            v_panel,
            &mut w_buf[..m * bk],
            vw_buf,
            par,
            rem_frame.reborrow(),
        )?;
        {
            let (y_slice, small_sq) = wv_buf.split_at_mut(m * bk);
            let (vty_slice, k_slice) = small_sq[..2 * bk * bk].split_at_mut(bk * bk);
            let z_ref = MatRef::from_col_major_slice(&w_buf[..m * bk], m, bk)?;
            let mut y_mat = MatMut::from_col_major_slice_mut(y_slice, m, bk)?;
            let t_ref = MatRef::from_col_major_slice(&t_panel[..bk * bk], bk, bk)?;
            gemm_into_with_frame(
                0.0,
                y_mat.reborrow_mut(),
                1.0,
                z_ref,
                t_ref,
                panel_gemm_par(m, bk, bk, par),
                rem_frame.reborrow(),
            )?;

            let mut vty_mat = MatMut::from_col_major_slice_mut(vty_slice, bk, bk)?;
            gemm_into_with_frame(
                0.0,
                vty_mat.reborrow_mut(),
                1.0,
                v_panel.transpose(),
                y_mat.as_ref(),
                Par::Seq,
                rem_frame.reborrow(),
            )?;
            let mut k_mat = MatMut::from_col_major_slice_mut(k_slice, bk, bk)?;
            gemm_into_with_frame(
                0.0,
                k_mat.reborrow_mut(),
                1.0,
                t_ref.transpose(),
                vty_mat.as_ref(),
                Par::Seq,
                rem_frame.reborrow(),
            )?;
            for j in 0..bk {
                for i in (j + 1)..bk {
                    let avg = 0.5 * (k_mat[(i, j)] + k_mat[(j, i)]);
                    k_mat[(i, j)] = avg;
                    k_mat[(j, i)] = avg;
                }
            }

            w_buf[..m * bk].copy_from_slice(y_slice);
            let mut w_mat = MatMut::from_col_major_slice_mut(&mut w_buf[..m * bk], m, bk)?;
            gemm_into_with_frame(
                1.0,
                w_mat.reborrow_mut(),
                -0.5,
                v_panel,
                k_mat.as_ref(),
                panel_gemm_par(m, bk, bk, par),
                rem_frame.reborrow(),
            )?;
        }

        // Phase B: `M_trail_lower -= V_k * W^T + W * V_k^T` via native BLIS `gemmt_lower`.
        let w_ref = MatRef::from_col_major_slice(&w_buf[..m * bk], m, bk)?;
        syr2k_lower_par_with_frame(
            m_trail.reborrow_mut(),
            v_panel,
            w_ref,
            vw_buf,
            wv_buf,
            par,
            rem_frame.reborrow(),
        )?;

        k0 += bk;
    }

    for j_glob in k0..n {
        for i_glob in j_glob..n {
            ab[(i_glob - j_glob) + j_glob * ldab] = work[(i_glob, j_glob)];
        }
    }
    Ok(())
}

const VALS_MERGE_F64_MULT: usize = 22;
const VALS_MERGE_USIZE_MULT: usize = 4;
const PROD_RENORM_LO: f64 = crate::pow2_f64(-256);
const PROD_RENORM_HI: f64 = crate::pow2_f64(256);

#[inline]
fn renorm_mant(v: &mut f64, exp_acc: &mut i64, sign: i64) {
    while *v > 0.0 && *v < PROD_RENORM_LO {
        *v = scale_by_pow2_exp(*v, 256);
        *exp_acc -= 256 * sign;
    }
    while *v > PROD_RENORM_HI && v.is_finite() {
        *v = scale_by_pow2_exp(*v, -256);
        *exp_acc += 256 * sign;
    }
}

/// Recompute the exact Gu–Eisenstat (1994) Löwner rank-1 vector $\hat{z} \in \mathbb{R}^k$ using
/// 4-lane multiply-accumulated numerator/denominator mantissas (`1` division per row on
/// well-separated poles), precomputed contiguous `(root_p_orig, root_tau)` slices, and an integer
/// binary-exponent accumulator so intermediate products never overflow or underflow `f64`.
#[allow(
    clippy::too_many_arguments,
    reason = "Internal Gu-Eisenstat driver populates caller-provided contiguous pole/tau scratch."
)]
pub(super) fn reconstruct_gu_eisenstat_z(
    poles: &[f64],
    orig_z: &[f64],
    roots_origin: &[usize],
    roots_tau_lam: &[f64],
    rho: f64,
    root_p_orig: &mut [f64],
    root_tau: &mut [f64],
    z_hat: &mut [f64],
    par: Par,
) -> Result<()> {
    let k = poles.len();
    for ((po, rt), (&orig_m, [tau_m, _])) in root_p_orig
        .iter_mut()
        .zip(root_tau.iter_mut())
        .zip(roots_origin.iter().zip(roots_tau_lam.as_chunks::<2>().0))
    {
        *po = poles[orig_m];
        *rt = *tau_m;
    }
    let root_po_ref = &*root_p_orig;
    let root_tau_ref = &*root_tau;
    let (last_po, last_tau) = (root_po_ref[k - 1], root_tau_ref[k - 1]);

    let compute_chunk = |start: usize, values: &mut [f64]| {
        with_fma(
            #[inline(always)]
            || {
                let step = |num: f64,
                            den: f64,
                            num_m: &mut f64,
                            den_m: &mut f64,
                            mant: &mut f64,
                            exp_acc: &mut i64| {
                    if num >= 1.0e-60 && den >= 1.0e-60 {
                        *num_m *= num;
                        *den_m *= den;
                        renorm_mant(num_m, exp_acc, 1);
                        renorm_mant(den_m, exp_acc, -1);
                    } else {
                        *mant *= num / den;
                        renorm_mant(mant, exp_acc, 1);
                    }
                };
                for (local, slot) in values.iter_mut().enumerate() {
                    let i = start + local;
                    let di = poles[i];
                    let mut mant = ((last_po - di) + last_tau) / rho;
                    let mut exp_acc = 0_i64;
                    renorm_mant(&mut mant, &mut exp_acc, 1);
                    let (mut num_m, mut den_m) = (1.0_f64, 1.0_f64);

                    let mut accum_range = |po_s: &[f64],
                                           rt_s: &[f64],
                                           pl_s: &[f64],
                                           negate: bool| {
                        let (po_c, po_t) = po_s.as_chunks::<4>();
                        let (rt_c, rt_t) = rt_s.as_chunks::<4>();
                        let (pl_c, pl_t) = pl_s.as_chunks::<4>();
                        for ((po, rt), pl) in po_c.iter().zip(rt_c).zip(pl_c) {
                            let (n0, n1, n2, n3, d0, d1, d2, d3) = if negate {
                                (
                                    -((po[0] - di) + rt[0]),
                                    -((po[1] - di) + rt[1]),
                                    -((po[2] - di) + rt[2]),
                                    -((po[3] - di) + rt[3]),
                                    di - pl[0],
                                    di - pl[1],
                                    di - pl[2],
                                    di - pl[3],
                                )
                            } else {
                                (
                                    (po[0] - di) + rt[0],
                                    (po[1] - di) + rt[1],
                                    (po[2] - di) + rt[2],
                                    (po[3] - di) + rt[3],
                                    pl[0] - di,
                                    pl[1] - di,
                                    pl[2] - di,
                                    pl[3] - di,
                                )
                            };
                            if n0 >= 1.0e-35
                                && n1 >= 1.0e-35
                                && n2 >= 1.0e-35
                                && n3 >= 1.0e-35
                                && d0 >= 1.0e-35
                                && d1 >= 1.0e-35
                                && d2 >= 1.0e-35
                                && d3 >= 1.0e-35
                            {
                                num_m *= (n0 * n1) * (n2 * n3);
                                den_m *= (d0 * d1) * (d2 * d3);
                                if !(PROD_RENORM_LO..=PROD_RENORM_HI).contains(&num_m) {
                                    renorm_mant(&mut num_m, &mut exp_acc, 1);
                                }
                                if !(PROD_RENORM_LO..=PROD_RENORM_HI).contains(&den_m) {
                                    renorm_mant(&mut den_m, &mut exp_acc, -1);
                                }
                            } else {
                                for (&nv, &dv) in [n0, n1, n2, n3].iter().zip(&[d0, d1, d2, d3]) {
                                    step(nv, dv, &mut num_m, &mut den_m, &mut mant, &mut exp_acc);
                                }
                            }
                        }
                        for ((&po, &rt), &pl) in po_t.iter().zip(rt_t).zip(pl_t) {
                            let (nv, dv) = if negate {
                                (-((po - di) + rt), di - pl)
                            } else {
                                ((po - di) + rt, pl - di)
                            };
                            step(nv, dv, &mut num_m, &mut den_m, &mut mant, &mut exp_acc);
                        }
                    };
                    accum_range(&root_po_ref[..i], &root_tau_ref[..i], &poles[..i], true);
                    accum_range(
                        &root_po_ref[i..k - 1],
                        &root_tau_ref[i..k - 1],
                        &poles[i + 1..k],
                        false,
                    );

                    mant = (mant / den_m) * num_m;
                    let mag = if mant <= 0.0 {
                        0.0
                    } else {
                        let half_exp = exp_acc.div_euclid(2);
                        let odd_scale = if exp_acc.rem_euclid(2) == 1 {
                            core::f64::consts::SQRT_2
                        } else {
                            1.0
                        };
                        scale_by_pow2_exp(
                            mant.sqrt() * odd_scale,
                            half_exp.clamp(-3000, 3000) as i32,
                        )
                    };
                    *slot = mag.copysign(orig_z[i]);
                }
            },
        );
    };

    let min_cols = if cfg!(miri) { 1 } else { 320 };
    let nworkers = if cfg!(feature = "rayon") && k >= min_cols {
        par.partition_budget().min(MAX_SYMM_WORKERS)
    } else {
        1
    };
    if nworkers <= 1 {
        compute_chunk(0, z_hat);
        return Ok(());
    }
    let cw = 16 * k.div_ceil(16 * MAX_SYMM_STRIPS).max(1);
    let nchunks = k.div_ceil(cw);
    type ZHatChunk<'a> = (usize, &'a mut [f64]);
    let mut slots: [Mutex<Option<ZHatChunk<'_>>>; MAX_SYMM_STRIPS] =
        [const { Mutex::new(None) }; MAX_SYMM_STRIPS];
    let mut rem_z = z_hat;
    for (c, slot) in slots.iter_mut().enumerate().take(nchunks) {
        let st = c * cw;
        let w = (k - st).min(cw);
        let (chunk, next) = rem_z.split_at_mut(w);
        *slot.get_mut().unwrap_or_else(|e| e.into_inner()) = Some((st, chunk));
        rem_z = next;
    }
    let next_c = AtomicUsize::new(0);
    execute_chunks(par, nworkers, 1, |_, _| {
        loop {
            let ci = next_c.fetch_add(1, Ordering::Relaxed);
            if ci >= nchunks {
                break;
            }
            if let Some((st, chunk)) = slots[ci].lock().unwrap_or_else(|e| e.into_inner()).take() {
                compute_chunk(st, chunk);
            }
        }
    });
    Ok(())
}

struct ValuesMergeView<'a> {
    coupling: &'a mut [f64],
    merged_d: &'a mut [f64],
    merged_d_orig: &'a mut [f64],
    merged_z: &'a mut [f64],
    active_d: &'a mut [f64],
    active_d_orig: &'a mut [f64],
    active_z: &'a mut [f64],
    deflated_d: &'a mut [f64],
    poles: &'a mut [f64],
    roots_tau_lam: &'a mut [f64],
    z_hat: &'a mut [f64],
    b_perm: &'a mut [f64],
    work_scratch: &'a mut [f64],
    merged_col: &'a mut [usize],
    active_col: &'a mut [usize],
    deflated_col: &'a mut [usize],
    roots_origin: &'a mut [usize],
}

impl<'a> ValuesMergeView<'a> {
    fn bytes_for_cap(cap: usize) -> Result<usize> {
        let f_b = Workspace::bytes_for::<f64>(
            cap.checked_mul(VALS_MERGE_F64_MULT)
                .ok_or_else(alloc_overflow)?,
        )?;
        let u_b = Workspace::bytes_for::<usize>(
            cap.checked_mul(VALS_MERGE_USIZE_MULT)
                .ok_or_else(alloc_overflow)?,
        )?;
        f_b.checked_add(u_b).ok_or_else(alloc_overflow)
    }

    fn from_frame(frame: WorkspaceFrame<'a>, cap: usize) -> Result<(Self, WorkspaceFrame<'a>)> {
        let (f_raw, frame) = frame.try_alloc::<f64>(cap * VALS_MERGE_F64_MULT)?;
        let (u_raw, frame) = frame.try_alloc::<usize>(cap * VALS_MERGE_USIZE_MULT)?;

        let (coupling, rf) = f_raw.split_at_mut(cap);
        let (merged_d, rf) = rf.split_at_mut(cap);
        let (merged_d_orig, rf) = rf.split_at_mut(cap);
        let (merged_z, rf) = rf.split_at_mut(cap);
        let (active_d, rf) = rf.split_at_mut(cap);
        let (active_d_orig, rf) = rf.split_at_mut(cap);
        let (active_z, rf) = rf.split_at_mut(cap);
        let (deflated_d, rf) = rf.split_at_mut(cap);
        let (poles, rf) = rf.split_at_mut(cap);
        let (roots_tau_lam, rf) = rf.split_at_mut(2 * cap);
        let (z_hat, rf) = rf.split_at_mut(cap);
        let (b_perm, rf) = rf.split_at_mut(2 * cap);
        let (work_scratch, _) = rf.split_at_mut(MAX_SYMM_WORKERS * cap);

        let (merged_col, ru) = u_raw.split_at_mut(cap);
        let (active_col, ru) = ru.split_at_mut(cap);
        let (deflated_col, ru) = ru.split_at_mut(cap);
        let (roots_origin, _) = ru.split_at_mut(cap);

        Ok((
            Self {
                coupling,
                merged_d,
                merged_d_orig,
                merged_z,
                active_d,
                active_d_orig,
                active_z,
                deflated_d,
                poles,
                roots_tau_lam,
                z_hat,
                b_perm,
                work_scratch,
                merged_col,
                active_col,
                deflated_col,
                roots_origin,
            },
            frame,
        ))
    }
}

const VALS_QR_LEAF: usize = 24;

fn tree_boundary_bytes(m: usize) -> Result<usize> {
    if m <= VALS_QR_LEAF {
        return Ok(0);
    }
    let level_b = Workspace::bytes_for::<f64>(m.checked_mul(2).ok_or_else(alloc_overflow)?)?;
    let n1 = m / 2;
    let n2 = m - n1;
    let sub = tree_boundary_bytes(n1)?
        .checked_add(tree_boundary_bytes(n2)?)
        .ok_or_else(alloc_overflow)?;
    level_b.checked_add(sub).ok_or_else(alloc_overflow)
}

/// Exact [`WorkspaceFrame`] byte upper bound required by [`tridiag_eig_dc_values_only`].
pub(crate) fn dc_values_only_frame_bytes(n: usize) -> Result<usize> {
    if n <= super::dc::DC_LEAF {
        return Ok(0);
    }
    let cap2 = n.div_ceil(2);
    let cap4 = cap2.div_ceil(2);
    let b1 = ValuesMergeView::bytes_for_cap(n)?;
    let b2 = ValuesMergeView::bytes_for_cap(cap2)?;
    let b4 = ValuesMergeView::bytes_for_cap(cap4)?;
    let gc_extra = Workspace::bytes_for::<f64>(n.checked_mul(2).ok_or_else(alloc_overflow)?)?;
    let views = b1
        .checked_add(b2)
        .and_then(|v| v.checked_add(b4))
        .and_then(|v| v.checked_add(b4))
        .and_then(|v| v.checked_add(gc_extra))
        .ok_or_else(alloc_overflow)?;
    views
        .checked_add(tree_boundary_bytes(n)?)
        .ok_or_else(alloc_overflow)
}

#[allow(
    clippy::too_many_arguments,
    reason = "Internal 2-row boundary Cuppen D&C merge kernel operates on pre-split child boundaries."
)]
fn merge_dc_values_halves(
    d: &mut [f64],
    b1: MatRef<'_, f64>,
    b2: MatRef<'_, f64>,
    mut b_out: Option<MatMut<'_, f64>>,
    n1: usize,
    beta: f64,
    theta: f64,
    par: Par,
    buf: &mut ValuesMergeView<'_>,
) -> Result<()> {
    let m = d.len();
    let n2 = m - n1;
    if let Some(b_dst) = b_out.as_mut() {
        for c in 0..n1 {
            b_dst[(0, c)] = b1[(0, c)];
            b_dst[(1, c)] = 0.0;
        }
        for c in 0..n2 {
            b_dst[(0, n1 + c)] = 0.0;
            b_dst[(1, n1 + c)] = b2[(1, c)];
        }
    }
    if beta == 0.0 {
        return match b_out {
            Some(b_dst) => super::qr_iter::sort_eigenpairs_in_place(d, b_dst),
            None => {
                d.sort_unstable_by(f64::total_cmp);
                Ok(())
            }
        };
    }

    let s1 = if beta >= 0.0 { 1.0 } else { -1.0 };
    let sqrt_theta = theta.sqrt();
    let w1 = s1 * sqrt_theta;
    let w2 = 1.0 / sqrt_theta;

    let u_raw = &mut buf.coupling[..m];
    for c in 0..n1 {
        u_raw[c] = w1 * b1[(1, c)];
    }
    for c in 0..n2 {
        u_raw[n1 + c] = w2 * b2[(0, c)];
    }
    let u_norm = l2_norm(u_raw);
    if u_norm == 0.0 {
        return match b_out {
            Some(b_dst) => super::qr_iter::sort_eigenpairs_in_place(d, b_dst),
            None => {
                d.sort_unstable_by(f64::total_cmp);
                Ok(())
            }
        };
    }
    for v in u_raw.iter_mut() {
        *v /= u_norm;
    }
    let rho_raw = beta.abs() * (u_norm * u_norm);

    let mut scale_max = rho_raw;
    for &dv in d.iter() {
        scale_max = scale_max.max(dv.abs());
    }
    let scale_shift = -ilog2_floor_pos(scale_max);
    let rho_scaled = scale_by_pow2_exp(rho_raw, scale_shift);

    let mut m_idx = 0_usize;
    let (mut i1, mut i2) = (0_usize, n1);
    while i1 < n1 && i2 < m {
        let d1_s = scale_by_pow2_exp(d[i1], scale_shift);
        let d2_s = scale_by_pow2_exp(d[i2], scale_shift);
        if d1_s <= d2_s {
            buf.merged_d[m_idx] = d1_s;
            buf.merged_d_orig[m_idx] = d[i1];
            buf.merged_z[m_idx] = u_raw[i1];
            buf.merged_col[m_idx] = i1;
            i1 += 1;
        } else {
            buf.merged_d[m_idx] = d2_s;
            buf.merged_d_orig[m_idx] = d[i2];
            buf.merged_z[m_idx] = u_raw[i2];
            buf.merged_col[m_idx] = i2;
            i2 += 1;
        }
        m_idx += 1;
    }
    while i1 < n1 {
        buf.merged_d[m_idx] = scale_by_pow2_exp(d[i1], scale_shift);
        buf.merged_d_orig[m_idx] = d[i1];
        buf.merged_z[m_idx] = u_raw[i1];
        buf.merged_col[m_idx] = i1;
        i1 += 1;
        m_idx += 1;
    }
    while i2 < m {
        buf.merged_d[m_idx] = scale_by_pow2_exp(d[i2], scale_shift);
        buf.merged_d_orig[m_idx] = d[i2];
        buf.merged_z[m_idx] = u_raw[i2];
        buf.merged_col[m_idx] = i2;
        i2 += 1;
        m_idx += 1;
    }

    let max_z = buf.merged_z[..m]
        .iter()
        .fold(0.0_f64, |acc, &zv| acc.max(zv.abs()));
    let norm_est = buf.merged_d[0]
        .abs()
        .max(buf.merged_d[m - 1].abs())
        .max(rho_scaled * max_z);
    let tol = 8.0 * f64::EPSILON * norm_est;

    let mut k = 0_usize;
    let mut def_len = 0_usize;
    for idx in 0..m {
        let mut item_d = buf.merged_d[idx];
        let mut item_d_orig = buf.merged_d_orig[idx];
        let mut item_z = buf.merged_z[idx];
        let item_col = buf.merged_col[idx];

        if rho_scaled * item_z.abs() <= tol {
            buf.deflated_d[def_len] = item_d_orig;
            buf.deflated_col[def_len] = item_col;
            def_len += 1;
            continue;
        }
        if k > 0 {
            let prev_idx = k - 1;
            let prev_d = buf.active_d[prev_idx];
            let prev_d_orig = buf.active_d_orig[prev_idx];
            let prev_z = buf.active_z[prev_idx];
            let prev_col = buf.active_col[prev_idx];

            let (c_g, s_g, r) = givens_rotation(item_z, prev_z);
            let off_err = (c_g * s_g * (item_d - prev_d)).abs();
            if off_err <= tol {
                if let Some(b_dst) = b_out.as_mut() {
                    apply_givens_cols(b_dst.reborrow_mut(), prev_col, item_col, c_g, -s_g)?;
                }
                let c2 = c_g * c_g;
                let s2 = s_g * s_g;
                buf.deflated_d[def_len] = c2 * prev_d_orig + s2 * item_d_orig;
                buf.deflated_col[def_len] = prev_col;
                def_len += 1;

                item_d = s2 * prev_d + c2 * item_d;
                item_d_orig = s2 * prev_d_orig + c2 * item_d_orig;
                item_z = r;
                buf.active_d[prev_idx] = item_d;
                buf.active_d_orig[prev_idx] = item_d_orig;
                buf.active_z[prev_idx] = item_z;
                buf.active_col[prev_idx] = item_col;
                continue;
            }
        }
        buf.active_d[k] = item_d;
        buf.active_d_orig[k] = item_d_orig;
        buf.active_z[k] = item_z;
        buf.active_col[k] = item_col;
        k += 1;
    }

    d[k..k + def_len].copy_from_slice(&buf.deflated_d[..def_len]);

    if k > 0 {
        let poles = &mut buf.poles[..k];
        let z_act = &mut buf.coupling[..k];
        poles.copy_from_slice(&buf.active_d[..k]);
        z_act.copy_from_slice(&buf.active_z[..k]);

        let z_act_norm = l2_norm(z_act);
        let rho_eff = rho_scaled * (z_act_norm * z_act_norm);
        for zv in z_act.iter_mut() {
            *zv /= z_act_norm;
        }

        let roots_origin = &mut buf.roots_origin[..k];
        let roots_tau_lam = &mut buf.roots_tau_lam[..2 * k];
        let vals_min_cols = if par.partition_budget() >= 4 { 64 } else { 96 };
        solve_secular_roots_dynamic(
            poles,
            z_act,
            rho_eff,
            par,
            vals_min_cols,
            roots_origin,
            roots_tau_lam,
        )?;

        if b_out.is_none() {
            for j in 0..k {
                d[j] = scale_by_pow2_exp(roots_tau_lam[2 * j + 1], -scale_shift);
            }
            d.sort_unstable_by(f64::total_cmp);
            return Ok(());
        }

        if let Some(mut b_dst) = b_out {
            let z_hat = &mut buf.z_hat[..k];
            let root_p_orig = &mut buf.merged_d[..k];
            let root_tau = &mut buf.active_d[..k];
            reconstruct_gu_eisenstat_z(
                poles,
                z_act,
                roots_origin,
                roots_tau_lam,
                rho_eff,
                root_p_orig,
                root_tau,
                z_hat,
                par,
            )?;

            let b_perm_slice = &mut buf.b_perm[..2 * m];
            for off in 0..def_len {
                let sc = buf.deflated_col[off];
                b_perm_slice[2 * (k + off)] = b_dst[(0, sc)];
                b_perm_slice[2 * (k + off) + 1] = b_dst[(1, sc)];
            }

            let b0_act = &mut buf.merged_z[..k];
            let b1_act = &mut buf.active_z[..k];
            for ((s0, s1), &sc) in b0_act
                .iter_mut()
                .zip(b1_act.iter_mut())
                .zip(&buf.active_col[..k])
            {
                *s0 = b_dst[(0, sc)];
                *s1 = b_dst[(1, sc)];
            }
            let b0_ref = &*b0_act;
            let b1_ref = &*b1_act;
            let root_po_ref = &*root_p_orig;
            let root_tau_ref = &*root_tau;
            let roots_tau_lam_ref = &*roots_tau_lam;
            crate::spectral::secular_columns(
                par,
                vals_min_cols,
                k,
                &mut d[..k],
                &mut b_perm_slice[..2 * k],
                &mut buf.work_scratch[..MAX_SYMM_WORKERS * k],
                |start, d_part, b_part, scratch| {
                    let col_vec = &mut scratch[..k];
                    with_fma(
                        #[inline(always)]
                        || {
                            for (local, (d_slot, [b0_slot, b1_slot])) in d_part
                                .iter_mut()
                                .zip(b_part.as_chunks_mut::<2>().0)
                                .enumerate()
                            {
                                let g_j = start + local;
                                let p_orig = root_po_ref[g_j];
                                let tau_j = root_tau_ref[g_j];
                                let lam_j = roots_tau_lam_ref[2 * g_j + 1];
                                let (mut sq, mut raw_top, mut raw_bot) =
                                    (0.0_f64, 0.0_f64, 0.0_f64);
                                for (((cv, (&zi, &pi)), &b0i), &b1i) in col_vec[..k]
                                    .iter_mut()
                                    .zip(z_hat.iter().zip(poles.iter()))
                                    .zip(b0_ref.iter())
                                    .zip(b1_ref.iter())
                                {
                                    let v = -zi / ((p_orig - pi) + tau_j);
                                    *cv = v;
                                    sq = v.mul_add(v, sq);
                                    raw_top = b0i.mul_add(v, raw_top);
                                    raw_bot = b1i.mul_add(v, raw_bot);
                                }
                                if sq > 1.0e-200
                                    && sq < 1.0e200
                                    && raw_top.is_finite()
                                    && raw_bot.is_finite()
                                {
                                    let inv_nrm = 1.0 / sq.sqrt();
                                    *b0_slot = raw_top * inv_nrm;
                                    *b1_slot = raw_bot * inv_nrm;
                                } else {
                                    let nrm = l2_norm(&col_vec[..k]);
                                    if nrm == 0.0 || !nrm.is_finite() {
                                        return Err(Error::NumericalInstability {
                                            detail: "tridiag_eig_dc_values_only secular vector normalization failed".to_owned(),
                                        });
                                    }
                                    let (mut r_top, mut r_bot) = (0.0_f64, 0.0_f64);
                                    for ((&cv, &b0i), &b1i) in
                                        col_vec.iter().zip(b0_ref.iter()).zip(b1_ref.iter())
                                    {
                                        let s_ij = cv / nrm;
                                        r_top = b0i.mul_add(s_ij, r_top);
                                        r_bot = b1i.mul_add(s_ij, r_bot);
                                    }
                                    *b0_slot = r_top;
                                    *b1_slot = r_bot;
                                }
                                *d_slot = scale_by_pow2_exp(lam_j, -scale_shift);
                            }
                            Ok(())
                        },
                    )
                },
            )?;

            for col in 0..m {
                b_dst[(0, col)] = b_perm_slice[2 * col];
                b_dst[(1, col)] = b_perm_slice[2 * col + 1];
            }
            return super::qr_iter::sort_eigenpairs_in_place(d, b_dst);
        }
    }

    match b_out {
        Some(mut b_dst) => {
            let b_perm_slice = &mut buf.b_perm[..2 * m];
            for off in 0..def_len {
                let sc = buf.deflated_col[off];
                b_perm_slice[2 * off] = b_dst[(0, sc)];
                b_perm_slice[2 * off + 1] = b_dst[(1, sc)];
            }
            for col in 0..m {
                b_dst[(0, col)] = b_perm_slice[2 * col];
                b_dst[(1, col)] = b_perm_slice[2 * col + 1];
            }
            super::qr_iter::sort_eigenpairs_in_place(d, b_dst)
        }
        None => {
            d.sort_unstable_by(f64::total_cmp);
            Ok(())
        }
    }
}

#[inline]
fn use_vals_qr_leaf(d: &[f64], e: &[f64]) -> bool {
    d.len() <= VALS_QR_LEAF || super::dc::use_qr_leaf(d, e)
}

fn cuppen_dc_values_rec(
    d: &mut [f64],
    e: &mut [f64],
    b_out: Option<MatMut<'_, f64>>,
    par: Par,
    frame: WorkspaceFrame<'_>,
    views: &mut [ValuesMergeView<'_>],
) -> Result<()> {
    let m = d.len();
    if use_vals_qr_leaf(d, e) {
        return match b_out {
            Some(mut b_dst) => {
                let mut q_stack = [0.0_f64; super::dc::DC_LEAF * super::dc::DC_LEAF];
                let mut q_leaf = MatMut::from_col_major_slice_mut(&mut q_stack[..m * m], m, m)?;
                for i in 0..m {
                    q_leaf[(i, i)] = 1.0;
                }
                tridiag_eig_qr(d, e, q_leaf.reborrow_mut())?;
                for col in 0..m {
                    b_dst[(0, col)] = q_leaf[(0, col)];
                    b_dst[(1, col)] = q_leaf[(m - 1, col)];
                }
                Ok(())
            }
            None => {
                let empty_q = MatMut::from_col_major_slice_mut(&mut [], 0, 0)?;
                tridiag_eig_qr(d, e, empty_q)
            }
        };
    }

    let (n1, beta, theta) = super::dc::tear_tridiag_mid(d, e);
    let n2 = m - n1;
    let (b_child_buf, mut sub_frame) = frame.try_alloc::<f64>(2 * m)?;
    let (b1_raw, b2_raw) = b_child_buf.split_at_mut(2 * n1);
    let mut b1 = MatMut::from_col_major_slice_mut(b1_raw, 2, n1)?;
    let mut b2 = MatMut::from_col_major_slice_mut(b2_raw, 2, n2)?;

    {
        let (d1, d2) = d.split_at_mut(n1);
        let (e1, e_rest) = e.split_at_mut(n1 - 1);
        let e2 = &mut e_rest[1..];

        // Flat 4-way fork at `BATCH_ROOT` so all 4 grandchildren run concurrently across 4 workers
        // (avoiding nested `in_outer_rayon_worker()` collapse) and both half-merges then engage the
        // full worker pool before the root merge.
        let fork_4way = if views.len() >= 4
            && par.partition_budget() >= 4
            && !use_vals_qr_leaf(d1, e1)
            && !use_vals_qr_leaf(d2, e2)
        {
            let (n11, n21) = (n1 / 2, n2 / 2);
            let (n12, n22) = (n1 - n11, n2 - n21);
            let gc_buf = Workspace::bytes_for::<f64>(2 * m)?;
            let b11_b = tree_boundary_bytes(n11)?;
            let b12_b = tree_boundary_bytes(n12)?;
            let b21_b = tree_boundary_bytes(n21)?;
            let b22_b = tree_boundary_bytes(n22)?;
            gc_buf
                .checked_add(b11_b)
                .and_then(|s| s.checked_add(b12_b))
                .and_then(|s| s.checked_add(b21_b))
                .and_then(|s| s.checked_add(b22_b))
                .filter(|&need| need <= sub_frame.remaining_bytes())
                .map(|_| (b11_b, b12_b, b21_b))
        } else {
            None
        };

        if let Some((b11_b, b12_b, b21_b)) = fork_4way {
            let (n11, beta1, theta1) = super::dc::tear_tridiag_mid(d1, e1);
            let n12 = n1 - n11;
            let (n21, beta2, theta2) = super::dc::tear_tridiag_mid(d2, e2);
            let n22 = n2 - n21;

            let (gc_raw, mut gc_frame) = sub_frame.reborrow().try_alloc::<f64>(2 * m)?;
            let (g1_raw, g2_raw) = gc_raw.split_at_mut(2 * n1);
            let (g11_raw, g12_raw) = g1_raw.split_at_mut(2 * n11);
            let (g21_raw, g22_raw) = g2_raw.split_at_mut(2 * n21);
            let mut b11 = MatMut::from_col_major_slice_mut(g11_raw, 2, n11)?;
            let mut b12 = MatMut::from_col_major_slice_mut(g12_raw, 2, n12)?;
            let mut b21 = MatMut::from_col_major_slice_mut(g21_raw, 2, n21)?;
            let mut b22 = MatMut::from_col_major_slice_mut(g22_raw, 2, n22)?;

            {
                let (d11, d12) = d1.split_at_mut(n11);
                let (e11, e1_rest) = e1.split_at_mut(n11 - 1);
                let e12 = &mut e1_rest[1..];
                let (d21, d22) = d2.split_at_mut(n21);
                let (e21, e2_rest) = e2.split_at_mut(n21 - 1);
                let e22 = &mut e2_rest[1..];

                let (f11, rem_f) = gc_frame.reborrow().try_split_bytes(b11_b)?;
                let (f12, rem_f) = rem_f.try_split_bytes(b12_b)?;
                let (f21, f22) = rem_f.try_split_bytes(b21_b)?;

                let (v11, rem_v) = views.split_at_mut(1);
                let (v12, rem_v) = rem_v.split_at_mut(1);
                let (v21, v22) = rem_v.split_at_mut(1);

                let mut jobs = [
                    (d11, e11, b11.reborrow_mut(), f11, v11),
                    (d12, e12, b12.reborrow_mut(), f12, v12),
                    (d21, e21, b21.reborrow_mut(), f21, v21),
                    (d22, e22, b22.reborrow_mut(), f22, v22),
                ];
                parallel_segments(par, &mut jobs, 2, |_, group| {
                    for (d_sub, e_sub, b_sub, f_sub, v_sub) in group.iter_mut() {
                        cuppen_dc_values_rec(
                            d_sub,
                            e_sub,
                            Some(b_sub.reborrow_mut()),
                            Par::Seq,
                            f_sub.reborrow(),
                            v_sub,
                        )?;
                    }
                    Ok(())
                })?;
            }

            merge_dc_values_halves(
                d1,
                b11.as_ref(),
                b12.as_ref(),
                Some(b1.reborrow_mut()),
                n11,
                beta1,
                theta1,
                par,
                &mut views[0],
            )?;
            merge_dc_values_halves(
                d2,
                b21.as_ref(),
                b22.as_ref(),
                Some(b2.reborrow_mut()),
                n21,
                beta2,
                theta2,
                par,
                &mut views[0],
            )?;
        } else {
            let left_need = tree_boundary_bytes(n1)?;
            let right_need = tree_boundary_bytes(n2)?;
            if views.len() >= 2
                && par.partition_budget() >= 2
                && left_need.saturating_add(right_need) <= sub_frame.remaining_bytes()
            {
                let (f1, f2) = sub_frame.reborrow().try_split_bytes(left_need)?;
                let (v1, v2) = views[..2].split_at_mut(1);
                let mut jobs = [
                    (d1, e1, b1.reborrow_mut(), f1, v1),
                    (d2, e2, b2.reborrow_mut(), f2, v2),
                ];
                parallel_segments(par, &mut jobs, 2, |_, group| {
                    for (d_sub, e_sub, b_sub, f_sub, v_sub) in group.iter_mut() {
                        cuppen_dc_values_rec(
                            d_sub,
                            e_sub,
                            Some(b_sub.reborrow_mut()),
                            Par::Seq,
                            f_sub.reborrow(),
                            v_sub,
                        )?;
                    }
                    Ok(())
                })?;
            } else {
                cuppen_dc_values_rec(
                    d1,
                    e1,
                    Some(b1.reborrow_mut()),
                    par,
                    sub_frame.reborrow(),
                    views,
                )?;
                cuppen_dc_values_rec(
                    d2,
                    e2,
                    Some(b2.reborrow_mut()),
                    par,
                    sub_frame.reborrow(),
                    views,
                )?;
            }
        }
    }

    merge_dc_values_halves(
        d,
        b1.as_ref(),
        b2.as_ref(),
        b_out,
        n1,
        beta,
        theta,
        par,
        &mut views[0],
    )
}

/// Zero-heap-allocation $O(n^2)$ 2-row boundary Cuppen Divide-and-Conquer tridiagonal eigenvalue
/// solver for [`super::SymEig::eigenvalues_only`]: propagates strictly the first and last rows of
/// each child eigenvector basis ($2 \times m$) and skips eigenvector reconstruction completely at
/// each unreduced block's root merge, yielding `0`-ULP `1T == 2T == 4T == 8T` bitwise determinism.
pub(crate) fn tridiag_eig_dc_values_only(
    d: &mut [f64],
    e: &mut [f64],
    par: Par,
    frame: WorkspaceFrame<'_>,
) -> Result<()> {
    let n = d.len();
    if n == 0 {
        return Ok(());
    }
    validate_finite_slice_named("d", d)?;
    validate_finite_slice_named("e", e)?;
    if n <= super::dc::DC_LEAF {
        let empty_q = MatMut::from_col_major_slice_mut(&mut [], 0, 0)?;
        return tridiag_eig_qr(d, e, empty_q);
    }

    let cap2 = n.div_ceil(2);
    let cap4 = cap2.div_ceil(2);
    let (v0, rest) = ValuesMergeView::from_frame(frame, n)?;
    let (v1, rest) = ValuesMergeView::from_frame(rest, cap2)?;
    let (v2, rest) = ValuesMergeView::from_frame(rest, cap4)?;
    let (v3, mut tree_frame) = ValuesMergeView::from_frame(rest, cap4)?;
    let mut views = [v0, v1, v2, v3];

    let mut l_end = 0_usize;
    while l_end < n {
        if l_end > 0 {
            e[l_end - 1] = 0.0;
        }
        let l = l_end;
        let mut m = l;
        while m + 1 < n {
            if super::qr_iter::is_deflated_scale_free(d[m], e[m], d[m + 1]) {
                e[m] = 0.0;
                break;
            }
            m += 1;
        }
        let b_len = m - l + 1;
        if b_len == 1 {
            l_end = l + 1;
            continue;
        }
        if b_len <= super::dc::DC_LEAF {
            let empty_q = MatMut::from_col_major_slice_mut(&mut [], 0, 0)?;
            tridiag_eig_qr(&mut d[l..=m], &mut e[l..m], empty_q)?;
            l_end = m + 1;
            continue;
        }

        let mut anorm = 0.0_f64;
        let mut min_exp = i32::MAX;
        let mut max_exp = i32::MIN;
        for &dv in &d[l..=m] {
            let av = dv.abs();
            if av > 0.0 {
                anorm = anorm.max(av);
                let ex = ilog2_floor_pos(av);
                min_exp = min_exp.min(ex);
                max_exp = max_exp.max(ex);
            }
        }
        for &ev in &e[l..m] {
            let av = ev.abs();
            if av > 0.0 {
                anorm = anorm.max(av);
                let ex = ilog2_floor_pos(av);
                min_exp = min_exp.min(ex);
                max_exp = max_exp.max(ex);
            }
        }
        if anorm == 0.0 {
            for ev in &mut e[l..m] {
                *ev = 0.0;
            }
            l_end = m + 1;
            continue;
        }

        let block_shift = centered_spectrum_shift(min_exp, max_exp);
        if block_shift != 0 {
            for dv in &mut d[l..=m] {
                *dv = scale_by_pow2_exp(*dv, block_shift);
            }
            for ev in &mut e[l..m] {
                *ev = scale_by_pow2_exp(*ev, block_shift);
            }
        }

        cuppen_dc_values_rec(
            &mut d[l..=m],
            &mut e[l..m],
            None,
            par,
            tree_frame.reborrow(),
            &mut views,
        )?;

        if block_shift != 0 {
            for dv in &mut d[l..=m] {
                let unscaled = scale_by_pow2_exp(*dv, -block_shift);
                if !unscaled.is_finite() {
                    return Err(Error::NumericalInstability {
                        detail: "tridiag_eig_dc_values_only eigenvalue overflowed during unscaling"
                            .to_owned(),
                    });
                }
                *dv = unscaled;
            }
        }
        l_end = m + 1;
    }

    d.sort_unstable_by(f64::total_cmp);
    Ok(())
}
