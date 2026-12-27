//! Blocked (`dsytrd` + `dlatrd`) and unblocked (`dsytd2`) Householder reduction of a real
//! symmetric matrix to tridiagonal form $Q^\top A Q = T$, plus backward accumulation of the
//! orthogonal basis $Q$ using either individual reflectors or compact-WY blocks.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, RwLock};

use super::accumulate_short;
pub(crate) use super::dc::sbr_gemm_with_frame;
pub(crate) use super::sbr::{build_panel_wy_t, ger_panel_col_major};
use crate::dag_sync::{DagBackoff, DagSignal, pool_parallelism};
use crate::spectral::checked_reflector;
use linearspan_blas::blas1::{ordered_dot, with_fma};
use linearspan_blas::blas2::symv_lower_panel_into;
use linearspan_blas::blas3::{
    gemm_into_with_frame, gemm_workspace_bytes, gemmt_lower_into_with_frame, gemmt_workspace_bytes,
    syr2k_lower_into,
};
use linearspan_blas::{
    apply_block_householder_left_in_place, axpy, blas2::gemv_panel_into, build_block_householder_t,
    householder_reflector, scal, symv_into,
};
use linearspan_core::{
    Error, MatMut, MatRef, Par, Result, Workspace, WorkspaceFrame, execute_chunks,
};

/// Panel block size for `dsytrd`/`dlatrd` blocked Householder tridiagonalization and `dorgtr`
/// compact-WY orthogonal accumulation.
#[cfg(not(miri))]
pub(crate) const SYMEIG_NB: usize = 32;
#[cfg(miri)]
pub(crate) const SYMEIG_NB: usize = 16;

// Starting at the identity, a short sequence of reflectors needs no
// triangular factors. Switch to compact-WY once the active square
// exceeds three panels.
const DIRECT_Q_LIMIT: usize = 3 * SYMEIG_NB;

// Single-barrier threshold for lower-triangle symmetrization, input bounds scan,
// and output basis checks (`320^2 * 8 B = 800 KiB`, amortizing 4-worker fork-join).
pub(super) const PARALLEL_COPY_MIN: usize = 320;

// D&C basis clearing threshold (`dc.rs` non-owned fallback path).
pub(super) const PARALLEL_SYMV_MIN: usize = 640;

/// Active submatrix threshold for persistent 1-launch-per-panel 8-slab dynamic `dlatrd`
/// reduction (`576^2 / 2 * 8 B = 1.33 MiB` lower triangle exceeding single-core L2 cache;
/// smaller L2-resident submatrices run `dlatrd` sequentially with `nb = 24` while parallelizing
/// BLAS-3 `syr2k`).
#[cfg(not(miri))]
pub(super) const PARALLEL_PANEL_MIN: usize = 576;
#[cfg(miri)]
pub(super) const PARALLEL_PANEL_MIN: usize = 36;

/// Trailing submatrix threshold for multi-worker `syr2k` / `gemmt_lower` updates inside
/// `dsytrd`.
#[cfg(not(miri))]
const PARALLEL_TRD_SYR2K_MIN: usize = 264;
#[cfg(miri)]
const PARALLEL_TRD_SYR2K_MIN: usize = 16;

/// Maximum column slab width (`lcm(4, 6, 8) = 24`-aligned) for compact-WY `Q` back-transformation.
#[cfg(not(miri))]
const TRD_WY_SLAB: usize = 240;
#[cfg(miri)]
const TRD_WY_SLAB: usize = 32;

/// Maximum worker partitions and stack chunk slots for `Workspace`-backed compact-WY `Q` slabs.
const MAX_TRD_WY_WORKERS: usize = 8;
const MAX_TRD_WY_CHUNKS: usize = 128;

/// Unblocked lower-triangle Householder tridiagonalization (`LAPACK dsytd2`, `UPLO = 'L'`) on a
/// column-major $m \times m$ trailing submatrix `a_sub`, writing:
/// - `d_sub[0..m]` (tridiagonal main diagonal),
/// - `e_sub[0..m - 1]` (tridiagonal off-diagonal),
/// - `taus_sub[0..m.saturating_sub(2)]` (Householder scalar factors $\tau_j$),
/// - unit-lower-trapezoidal reflector vectors into `a_sub[1..m, 0..m.saturating_sub(2)]` with
///   `a_sub[(j + 1, j)] == 1.0`.
pub(crate) fn tridiag_unblocked_col_major(
    mut a_sub: MatMut<'_, f64>,
    d_sub: &mut [f64],
    e_sub: &mut [f64],
    taus_sub: &mut [f64],
    work_p: &mut [f64],
) -> Result<()> {
    let m = a_sub.nrows();
    if m == 0 {
        return Ok(());
    }
    if m == 1 {
        d_sub[0] = a_sub[(0, 0)];
        return Ok(());
    }

    for j in 0..(m - 2) {
        d_sub[j] = a_sub[(j, j)];
        let tail_len = m - j - 1;

        let (beta, tau) = {
            let mut col_j = a_sub.reborrow_mut().col_mut(j)?;
            let col_slice =
                col_j
                    .try_as_col_major_slice_mut()
                    .ok_or_else(|| Error::InvalidInput {
                        detail: "tridiag_unblocked_col_major requires column-major storage"
                            .to_owned(),
                    })?;
            checked_reflector(householder_reflector(&mut col_slice[j + 1..m]))?
        };
        e_sub[j] = beta;
        taus_sub[j] = tau;

        if tau != 0.0 {
            let (left, mut trail) = a_sub.reborrow_mut().split_at_col_mut(j + 1)?;
            let v_col = left.as_ref().col(j)?;
            let v_full = v_col
                .try_as_col_major_slice()
                .ok_or_else(|| Error::InvalidInput {
                    detail: "tridiag_unblocked_col_major requires column-major storage".to_owned(),
                })?;
            let v = &v_full[j + 1..m];
            let mut trail_sq = trail.reborrow_mut().subrows_mut(j + 1, tail_len)?;

            // p = tau * A_sub * v (reads strictly lower triangle of `trail_sq`).
            let p = &mut work_p[..tail_len];
            symv_into(0.0, p, tau, trail_sq.as_ref(), v)?;

            // w = p - 0.5 * tau * (p^T v) * v (overwriting `p`).
            let pv = ordered_dot(p, v)?;
            let alpha = -0.5 * tau * pv;
            axpy(alpha, v, p)?;

            // Symmetric rank-2 update of lower triangle: A_sub <- A_sub - v w^T - w v^T.
            with_fma(
                #[inline(always)]
                || {
                    for (c, (&vc, &wc)) in v.iter().zip(p.iter()).enumerate() {
                        let dst = trail_sq.col_slice_mut(c, c, tail_len - c).ok_or_else(|| {
                            Error::InvalidInput {
                                detail: "tridiag_unblocked_col_major requires column-major storage"
                                    .to_owned(),
                            }
                        })?;
                        for ((value, &vr), &wr) in dst.iter_mut().zip(&v[c..]).zip(&p[c..]) {
                            *value = (-vr).mul_add(wc, (-wr).mul_add(vc, *value));
                        }
                    }
                    Ok(())
                },
            )?;
        }
    }

    // Final 2x2 corner (already tridiagonal; zero reflector needed).
    d_sub[m - 2] = a_sub[(m - 2, m - 2)];
    e_sub[m - 2] = a_sub[(m - 1, m - 2)];
    d_sub[m - 1] = a_sub[(m - 1, m - 1)];
    Ok(())
}

// For n > PARALLEL_COPY_MIN, split the input copy at four roughly equal-area
// lower-triangle column cuts rounded to cache lines.
pub(super) fn lower_cuts(n: usize) -> [usize; 3] {
    [27, 22, 15].map(|parts| n - (n * parts / 32).next_multiple_of(8))
}

/// Eight equal-area lower-triangle column cuts on `0..rem` rounded to multiples of 4 so every
/// slab `0..7` executes 100% 4-column AVX2 `symv_lower_four` micro-panels (`0`-ULP `1T == NT`).
fn trail_slab_cuts(rem: usize) -> [usize; 9] {
    let mut cuts = [0_usize; 9];
    cuts[8] = rem;
    for (idx, parts) in [60_usize, 55, 51, 45, 39, 32, 23].into_iter().enumerate() {
        let raw = rem.saturating_sub((rem * parts / 64).next_multiple_of(4));
        cuts[idx + 1] = (raw & !3).clamp(cuts[idx], rem);
    }
    cuts
}

#[inline]
fn col_major_err() -> Error {
    Error::InvalidInput {
        detail: "reduce_panel_dlatrd requires column-major storage".to_owned(),
    }
}

/// Apply prior panel rank-2 updates to column `l`, record `d[l]`, and form Householder reflector `l`.
fn dlatrd_prepare_col(
    mut panel_m: MatMut<'_, f64>,
    w_ref: MatRef<'_, f64>,
    l: usize,
    d_panel: &mut [f64],
    e_panel: &mut [f64],
    taus_panel: &mut [f64],
    z_buf: &mut [f64],
) -> Result<f64> {
    let m = panel_m.nrows();
    if l > 0 {
        for (p, slot) in z_buf.iter_mut().enumerate().take(l) {
            *slot = w_ref[(l, p)];
        }
        {
            let (v_prev_cols, right_cols) = panel_m.reborrow_mut().split_at_col_mut(l)?;
            let v_prev = v_prev_cols.as_ref().submatrix(l, 0, m - l, l)?;
            let mut col_l_view = right_cols.col_mut(0)?;
            let col_l = col_l_view
                .try_as_col_major_slice_mut()
                .ok_or_else(col_major_err)?;
            gemv_panel_into(1.0, &mut col_l[l..m], -1.0, v_prev, &z_buf[..l])?;
        }
        for (p, slot) in z_buf.iter_mut().enumerate().take(l) {
            *slot = panel_m[(l, p)];
        }
        {
            let w_prev = w_ref.submatrix(l, 0, m - l, l)?;
            let mut col_l_view = panel_m.reborrow_mut().col_mut(l)?;
            let col_l = col_l_view
                .try_as_col_major_slice_mut()
                .ok_or_else(col_major_err)?;
            gemv_panel_into(1.0, &mut col_l[l..m], -1.0, w_prev, &z_buf[..l])?;
        }
    }
    d_panel[l] = panel_m[(l, l)];
    let (beta, tau) = {
        let mut col_l_view = panel_m.col_mut(l)?;
        let col_l = col_l_view
            .try_as_col_major_slice_mut()
            .ok_or_else(col_major_err)?;
        checked_reflector(householder_reflector(&mut col_l[l + 1..m]))?
    };
    e_panel[l] = beta;
    taus_panel[l] = tau;
    Ok(tau)
}

/// Validate `w_sub`, apply deferred panel corrections, scale by `tau`, and orthogonalize `w_sub`.
#[allow(
    clippy::too_many_arguments,
    reason = "Shared dlatrd column finalizer borrows pre-split panel views and dot scratch."
)]
fn dlatrd_finish_col(
    w_sub: &mut [f64],
    v_l: &[f64],
    v_sub_prev: MatRef<'_, f64>,
    w_sub_prev: MatRef<'_, f64>,
    l: usize,
    tau: f64,
    z_buf: &mut [f64],
    v_dot: &mut [f64],
    compute_dots: bool,
) -> Result<()> {
    if !w_sub.iter().fold(true, |ok, x| ok & x.is_finite()) {
        return Err(Error::NumericalInstability {
            detail: "symmetric panel product lost range".to_owned(),
        });
    }
    if l > 0 {
        if compute_dots {
            gemv_panel_into(0.0, &mut z_buf[..l], 1.0, w_sub_prev.transpose(), v_l)?;
            gemv_panel_into(0.0, &mut v_dot[..l], 1.0, v_sub_prev.transpose(), v_l)?;
        }
        gemv_panel_into(1.0, w_sub, -1.0, v_sub_prev, &z_buf[..l])?;
        gemv_panel_into(1.0, w_sub, -1.0, w_sub_prev, &v_dot[..l])?;
    }
    scal(tau, w_sub);
    let alpha = -0.5 * tau * ordered_dot(w_sub, v_l)?;
    axpy(alpha, v_l, w_sub)
}

/// Reduce a panel of `nb` columns of an $m \times m$ ($m \ge \text{nb} + 2$) lower-triangular
/// symmetric matrix `m_mat` (`LAPACK dlatrd`, `UPLO = 'L'`).
///
/// For `m >= PARALLEL_PANEL_MIN`, splits the read-only trailing `(m - nb) x (m - nb)` lower
/// triangle into 8 fixed 4-col-aligned slabs and launches a single persistent self-helping worker
/// team across all `nb` steps (`1` barrier per panel instead of `nb`, dynamic P/E-core load
/// balancing, and fixed 8-slab merge order for `0`-ULP `1T == Auto == 2T == 4T == 8T` parity).
#[allow(
    clippy::too_many_arguments,
    reason = "The panel kernel accepts disjoint caller-owned buffers and the factorization thread budget."
)]
fn reduce_panel_dlatrd(
    par: Par,
    mut m_mat: MatMut<'_, f64>,
    nb: usize,
    mut w_mat: MatMut<'_, f64>,
    d_panel: &mut [f64],
    e_panel: &mut [f64],
    taus_panel: &mut [f64],
    z_buf: &mut [f64],
    scratch: &mut [f64],
) -> Result<()> {
    let m = m_mat.nrows();
    let mut v_dot = [0.0; SYMEIG_NB];

    if m < PARALLEL_PANEL_MIN {
        for l in 0..nb {
            let tau = dlatrd_prepare_col(
                m_mat.reborrow_mut(),
                w_mat.as_ref(),
                l,
                d_panel,
                e_panel,
                taus_panel,
                z_buf,
            )?;
            let sub_len = m - l - 1;
            let (w_prev_cols, w_right) = w_mat.reborrow_mut().split_at_col_mut(l)?;
            let mut w_col_l_view = w_right.col_mut(0)?;
            let w_col_l = w_col_l_view
                .try_as_col_major_slice_mut()
                .ok_or_else(col_major_err)?;
            let w_sub = &mut w_col_l[l + 1..m];
            if tau == 0.0 {
                w_sub.fill(0.0);
                continue;
            }
            let m_ref = m_mat.as_ref();
            let v_l_col = m_ref.col(l)?;
            let v_l = &v_l_col.try_as_col_major_slice().ok_or_else(col_major_err)?[l + 1..m];
            symv_lower_panel_into(w_sub, m_ref.submatrix(l + 1, l + 1, sub_len, sub_len)?, v_l)?;
            dlatrd_finish_col(
                w_sub,
                v_l,
                m_ref.submatrix(l + 1, 0, sub_len, l)?,
                w_prev_cols.as_ref().submatrix(l + 1, 0, sub_len, l)?,
                l,
                tau,
                z_buf,
                &mut v_dot,
                true,
            )?;
        }
        return Ok(());
    }

    let rem = m - nb;
    let cuts = trail_slab_cuts(rem);
    let (mut panel_m, trail_m) = m_mat.split_at_col_mut(nb)?;
    let trail_ref = trail_m.as_ref();
    let empty_ref = trail_ref.submatrix(0, 0, 0, 0)?;
    let mut trail_slabs: [(usize, MatRef<'_, f64>); 8] = [(0, empty_ref); 8];
    let mut num_slabs = 0_usize;
    for s in 0..8 {
        let (c0, c1) = (cuts[s], cuts[s + 1]);
        if c1 > c0 {
            trail_slabs[num_slabs] = (c0, trail_ref.submatrix(nb + c0, c0, rem - c0, c1 - c0)?);
            num_slabs += 1;
        }
    }

    const MIN_DLATRD_EPOCH_FMAS: usize = if cfg!(miri) { 1 } else { 48_000 };
    let by_work = ((rem * rem / 2) / MIN_DLATRD_EPOCH_FMAS).max(1);
    let nworkers = pool_parallelism(par)
        .min(MAX_TRD_WY_WORKERS)
        .min(num_slabs)
        .min(by_work);

    if nworkers <= 1 {
        let slab_tmp = &mut scratch[..rem];
        for l in 0..nb {
            let tau = dlatrd_prepare_col(
                panel_m.reborrow_mut(),
                w_mat.as_ref(),
                l,
                d_panel,
                e_panel,
                taus_panel,
                z_buf,
            )?;
            let sub_len = m - l - 1;
            let p_cols = nb - l - 1;
            let (w_prev_cols, w_right) = w_mat.reborrow_mut().split_at_col_mut(l)?;
            let mut w_col_l_view = w_right.col_mut(0)?;
            let w_col_l = w_col_l_view
                .try_as_col_major_slice_mut()
                .ok_or_else(col_major_err)?;
            let w_sub = &mut w_col_l[l + 1..m];
            if tau == 0.0 {
                w_sub.fill(0.0);
                continue;
            }
            let p_ref = panel_m.as_ref();
            let v_l_col = p_ref.col(l)?;
            let v_l = &v_l_col.try_as_col_major_slice().ok_or_else(col_major_err)?[l + 1..m];
            if p_cols > 0 {
                symv_lower_panel_into(w_sub, p_ref.submatrix(l + 1, l + 1, sub_len, p_cols)?, v_l)?;
            } else {
                w_sub.fill(0.0);
            }
            let v_tr = &v_l[p_cols..];
            for &(c0, panel_s) in &trail_slabs[..num_slabs] {
                let out_len = rem - c0;
                symv_lower_panel_into(&mut slab_tmp[..out_len], panel_s, &v_tr[c0..])?;
                for (dst, &val) in w_sub[p_cols + c0..].iter_mut().zip(&slab_tmp[..out_len]) {
                    *dst += val;
                }
            }
            dlatrd_finish_col(
                w_sub,
                v_l,
                p_ref.submatrix(l + 1, 0, sub_len, l)?,
                w_prev_cols.as_ref().submatrix(l + 1, 0, sub_len, l)?,
                l,
                tau,
                z_buf,
                &mut v_dot,
                true,
            )?;
        }
        return Ok(());
    }

    let (v_buf0, rem_scratch) = scratch.split_at_mut(rem);
    let (v_buf1, mut rem_scratch) = rem_scratch.split_at_mut(rem);
    let v_bufs = [RwLock::new(v_buf0), RwLock::new(v_buf1)];
    let mut slab_slots: [Mutex<&mut [f64]>; 8] = [const { Mutex::new(&mut []) }; 8];
    for (s, &(c0, _)) in trail_slabs[..num_slabs].iter().enumerate() {
        let (buf_s, next_s) = rem_scratch.split_at_mut(rem - c0);
        *slab_slots[s].get_mut().unwrap_or_else(|e| e.into_inner()) = buf_s;
        rem_scratch = next_s;
    }

    let epoch = AtomicUsize::new(0);
    let next_slab = [AtomicUsize::new(num_slabs), AtomicUsize::new(num_slabs)];
    let done_slabs = [AtomicUsize::new(0), AtomicUsize::new(0)];
    let leader_sig = DagSignal::new();
    let worker_sig = DagSignal::new();
    let slab_err: Mutex<Option<Error>> = Mutex::new(None);
    let leader_slot = Mutex::new(Some((panel_m, w_mat, d_panel, e_panel, taus_panel, z_buf)));
    let leader_res: Mutex<Result<()>> = Mutex::new(Ok(()));

    struct PanelExitGuard<'a, 'b> {
        v_bufs: &'a [RwLock<&'b mut [f64]>; 2],
        epoch: &'a AtomicUsize,
        worker_sig: &'a DagSignal,
    }
    impl Drop for PanelExitGuard<'_, '_> {
        fn drop(&mut self) {
            let _w0 = self.v_bufs[0].write().unwrap_or_else(|e| e.into_inner());
            let _w1 = self.v_bufs[1].write().unwrap_or_else(|e| e.into_inner());
            self.epoch.store(usize::MAX, Ordering::Release);
            self.worker_sig.notify_all();
        }
    }

    let drain_slabs = |slot: usize, v_tr: &[f64]| {
        loop {
            let s = next_slab[slot].fetch_add(1, Ordering::Relaxed);
            if s >= num_slabs {
                break;
            }
            let (c0, panel_s) = trail_slabs[s];
            let mut out_s = slab_slots[s].lock().unwrap_or_else(|e| e.into_inner());
            if let Err(err) = symv_lower_panel_into(&mut out_s, panel_s, &v_tr[c0..]) {
                *slab_err.lock().unwrap_or_else(|e| e.into_inner()) = Some(err);
            }
            drop(out_s);
            if done_slabs[slot].fetch_add(1, Ordering::AcqRel) + 1 == num_slabs {
                leader_sig.notify_all();
            }
        }
    };

    execute_chunks(par, nworkers, 1, |w_start, _| {
        if w_start == 0 {
            let _exit_guard = PanelExitGuard {
                v_bufs: &v_bufs,
                epoch: &epoch,
                worker_sig: &worker_sig,
            };
            let Some((mut panel_m, mut w_mat, d_panel, e_panel, taus_panel, z_buf)) =
                leader_slot.lock().unwrap_or_else(|e| e.into_inner()).take()
            else {
                return;
            };
            let mut cur_ep = 0_usize;
            let mut v_dot = [0.0; SYMEIG_NB];
            let res = (|| -> Result<()> {
                for l in 0..nb {
                    let tau = dlatrd_prepare_col(
                        panel_m.reborrow_mut(),
                        w_mat.as_ref(),
                        l,
                        d_panel,
                        e_panel,
                        taus_panel,
                        z_buf,
                    )?;
                    let sub_len = m - l - 1;
                    let p_cols = nb - l - 1;
                    let (w_prev_cols, w_right) = w_mat.reborrow_mut().split_at_col_mut(l)?;
                    let mut w_col_l_view = w_right.col_mut(0)?;
                    let w_col_l = w_col_l_view
                        .try_as_col_major_slice_mut()
                        .ok_or_else(col_major_err)?;
                    let w_sub = &mut w_col_l[l + 1..m];
                    if tau == 0.0 {
                        w_sub.fill(0.0);
                        continue;
                    }
                    let p_ref = panel_m.as_ref();
                    let v_l_col = p_ref.col(l)?;
                    let v_l =
                        &v_l_col.try_as_col_major_slice().ok_or_else(col_major_err)?[l + 1..m];

                    cur_ep += 1;
                    let slot = cur_ep & 1;
                    {
                        let mut v_w = v_bufs[slot].write().unwrap_or_else(|e| e.into_inner());
                        v_w.copy_from_slice(&v_l[p_cols..]);
                        done_slabs[slot].store(0, Ordering::Relaxed);
                        next_slab[slot].store(0, Ordering::Relaxed);
                        epoch.store(cur_ep, Ordering::Release);
                    }
                    worker_sig.notify_all();

                    if p_cols > 0 {
                        symv_lower_panel_into(
                            w_sub,
                            p_ref.submatrix(l + 1, l + 1, sub_len, p_cols)?,
                            v_l,
                        )?;
                    } else {
                        w_sub.fill(0.0);
                    }
                    let w_sub_prev = w_prev_cols.as_ref().submatrix(l + 1, 0, sub_len, l)?;
                    let v_sub_prev = p_ref.submatrix(l + 1, 0, sub_len, l)?;
                    if l > 0 {
                        gemv_panel_into(0.0, &mut z_buf[..l], 1.0, w_sub_prev.transpose(), v_l)?;
                        gemv_panel_into(0.0, &mut v_dot[..l], 1.0, v_sub_prev.transpose(), v_l)?;
                    }

                    {
                        let v_r = v_bufs[slot].read().unwrap_or_else(|e| e.into_inner());
                        drain_slabs(slot, &v_r);
                    }
                    let mut l_backoff = DagBackoff::new();
                    while done_slabs[slot].load(Ordering::Acquire) < num_slabs {
                        l_backoff.snooze(&leader_sig, || {
                            done_slabs[slot].load(Ordering::Acquire) >= num_slabs
                        });
                    }
                    if let Some(err) = slab_err.lock().unwrap_or_else(|e| e.into_inner()).take() {
                        return Err(err);
                    }

                    for (s, &(c0, _)) in trail_slabs[..num_slabs].iter().enumerate() {
                        let g_s = slab_slots[s].lock().unwrap_or_else(|e| e.into_inner());
                        for (dst, &val) in w_sub[p_cols + c0..].iter_mut().zip(&g_s[..rem - c0]) {
                            *dst += val;
                        }
                    }

                    dlatrd_finish_col(
                        w_sub, v_l, v_sub_prev, w_sub_prev, l, tau, z_buf, &mut v_dot, false,
                    )?;
                }
                Ok(())
            })();
            *leader_res.lock().unwrap_or_else(|e| e.into_inner()) = res;
        } else {
            let mut seen_ep = 0_usize;
            let mut w_backoff = DagBackoff::new();
            loop {
                let cur = epoch.load(Ordering::Acquire);
                if cur == usize::MAX {
                    break;
                }
                if cur == seen_ep {
                    w_backoff.snooze(&worker_sig, || epoch.load(Ordering::Acquire) != seen_ep);
                    continue;
                }
                let slot = cur & 1;
                let v_r = v_bufs[slot].read().unwrap_or_else(|e| e.into_inner());
                let ep = epoch.load(Ordering::Acquire);
                if ep == usize::MAX {
                    break;
                }
                if ep != cur {
                    continue;
                }
                w_backoff.reset();
                seen_ep = cur;
                drain_slabs(slot, &v_r);
            }
        }
    });

    leader_res.into_inner().unwrap_or_else(|e| e.into_inner())
}

/// Reduce a column-major symmetric matrix `a` ($n \times n$, reading strictly its lower triangle
/// $i \ge j$) to symmetric tridiagonal form $Q^\top A Q = T$ (`LAPACK dsytrd`, `UPLO = 'L'`).
pub(crate) fn tridiag_reduce_in_place(
    mut a: MatMut<'_, f64>,
    d: &mut [f64],
    e: &mut [f64],
    taus: &mut [f64],
    par: Par,
    ws: &mut Workspace,
    mut w_store: MatMut<'_, f64>,
) -> Result<()> {
    let n = a.nrows();
    if n == 0 {
        return Ok(());
    }
    if n == 1 {
        d[0] = a[(0, 0)];
        return Ok(());
    }

    let mut z_buf = [0.0_f64; SYMEIG_NB];
    // Only the final unblocked remainder needs a temporary vector.
    let mut p_buf = [0.0_f64; SYMEIG_NB + 1];

    let mut k0 = 0_usize;
    while k0 + SYMEIG_NB + 1 < n {
        let m = n - k0;
        let nb = if !cfg!(miri) && m < PARALLEL_PANEL_MIN {
            24
        } else {
            SYMEIG_NB
        };
        let rem = m - nb;

        let mut sub = a.reborrow_mut().submatrix_mut(k0, k0, m, m)?;
        let mut w_mat = w_store.reborrow_mut().submatrix_mut(0, 0, m, nb)?;

        let scratch = if m >= PARALLEL_PANEL_MIN {
            ws.try_alloc::<f64>(10 * m)?.0
        } else {
            &mut []
        };
        reduce_panel_dlatrd(
            par,
            sub.reborrow_mut(),
            nb,
            w_mat.reborrow_mut(),
            &mut d[k0..k0 + nb],
            &mut e[k0..k0 + nb],
            &mut taus[k0..k0 + nb],
            &mut z_buf[..nb],
            scratch,
        )?;

        let (panel_cols, trail_cols) = sub.split_at_col_mut(nb)?;
        let v_trail = panel_cols.as_ref().subrows(nb, rem)?;
        let w_trail = w_mat.as_ref().subrows(nb, rem)?;
        let m_trail = trail_cols.subrows_mut(nb, rem)?;

        let syr2k_par = if rem >= PARALLEL_TRD_SYR2K_MIN {
            par
        } else {
            Par::Seq
        };
        syr2k_lower_into(1.0, m_trail, -1.0, v_trail, w_trail, syr2k_par, ws)?;

        k0 += nb;
    }

    let rem = n - k0;
    let a_rem = a.submatrix_mut(k0, k0, rem, rem)?;
    let taus_rem = if k0 + 2 <= n {
        &mut taus[k0..n - 2]
    } else {
        &mut []
    };
    tridiag_unblocked_col_major(
        a_rem,
        &mut d[k0..n],
        &mut e[k0..n - 1],
        taus_rem,
        &mut p_buf[..rem],
    )
}

/// Scratch bytes required in `frame` by [`tridiag_reduce_with_frame`] for an $n \times n$ matrix.
pub(super) fn tridiag_reduce_frame_bytes(n: usize) -> Result<usize> {
    tridiag_reduce_par_frame_bytes(n, Par::Seq)
}

/// Scratch bytes required in `frame` by [`tridiag_reduce_par_with_frame`] under execution policy `par`.
pub(super) fn tridiag_reduce_par_frame_bytes(n: usize, par: Par) -> Result<usize> {
    if n <= SYMEIG_NB + 1 {
        return Ok(0);
    }
    let overflow = || Error::AllocationFailed {
        bytes: usize::MAX,
        align: 64,
    };
    let symv_bytes = if n >= PARALLEL_PANEL_MIN {
        Workspace::bytes_for::<f64>(10 * n)?
    } else {
        0
    };
    let two_nb = 2 * SYMEIG_NB;
    let pack_vw_bytes = Workspace::bytes_for::<f64>(n.checked_mul(two_nb).ok_or_else(overflow)?)?
        .checked_mul(2)
        .ok_or_else(overflow)?;
    let gemmt_par = if n >= PARALLEL_TRD_SYR2K_MIN {
        par
    } else {
        Par::Seq
    };
    let gemmt_bytes = gemmt_workspace_bytes(n, two_nb, gemmt_par)?;
    let syr2k_bytes = pack_vw_bytes
        .checked_add(gemmt_bytes)
        .ok_or_else(overflow)?;
    Ok(symv_bytes.max(syr2k_bytes))
}

/// Scratch bytes required in `frame` by [`accumulate_tridiag_q_with_frame`] for an $n \times n$
/// matrix.
pub(super) fn accumulate_q_frame_bytes(n: usize, reduced: bool) -> Result<usize> {
    if n <= 2 || (!reduced && n <= DIRECT_Q_LIMIT) {
        return Ok(0);
    }
    let overflow = || Error::AllocationFailed {
        bytes: usize::MAX,
        align: 64,
    };
    let w_bytes = Workspace::bytes_for::<f64>(SYMEIG_NB.checked_mul(n).ok_or_else(overflow)?)?
        .checked_mul(2)
        .ok_or_else(overflow)?;
    let gemm_vt = gemm_workspace_bytes(SYMEIG_NB, n, n, Par::Seq)?;
    let gemm_v = gemm_workspace_bytes(n, n, SYMEIG_NB, Par::Seq)?;
    w_bytes
        .checked_add(gemm_vt.max(gemm_v))
        .ok_or_else(overflow)
}

#[inline(always)]
fn wy_rows_accumulate(dst: &mut [f64], src: &[f64], coeff: impl Fn(usize) -> f64) {
    let n = dst.len();
    let count = src.len() / n;
    with_fma(
        #[inline(always)]
        || {
            let mut p = 0_usize;
            while p + 4 <= count {
                let rows = &src[p * n..(p + 4) * n];
                let (r0, rows) = rows.split_at(n);
                let (r1, rows) = rows.split_at(n);
                let (r2, r3) = rows.split_at(n);
                let (w0, w1, w2, w3) = (coeff(p), coeff(p + 1), coeff(p + 2), coeff(p + 3));
                for ((((d, &a0), &a1), &a2), &a3) in dst.iter_mut().zip(r0).zip(r1).zip(r2).zip(r3)
                {
                    *d = w3.mul_add(a3, w2.mul_add(a2, w1.mul_add(a1, w0.mul_add(a0, *d))));
                }
                p += 4;
            }
            for (off, row) in src[p * n..].chunks_exact(n).enumerate() {
                let w = coeff(p + off);
                for (d, &a) in dst.iter_mut().zip(row) {
                    *d = w.mul_add(a, *d);
                }
            }
        },
    );
}

/// Zero-heap-allocation sequential blocked tridiagonal reduction (`dsytrd`, `UPLO = 'L'`) inside a
/// [`WorkspaceFrame`] (`w_store` has at least `n * SYMEIG_NB` elements, `p_buf` has length `n`).
#[allow(
    clippy::too_many_arguments,
    reason = "Internal zero-alloc WorkspaceFrame tridiagonal reducer accepts pre-split buffers."
)]
pub(super) fn tridiag_reduce_with_frame(
    a: MatMut<'_, f64>,
    d: &mut [f64],
    e: &mut [f64],
    taus: &mut [f64],
    w_store: &mut [f64],
    p_buf: &mut [f64],
    frame: WorkspaceFrame<'_>,
) -> Result<()> {
    tridiag_reduce_par_with_frame(a, d, e, taus, w_store, p_buf, Par::Seq, frame)
}

/// Zero-heap-allocation parallel-capable blocked tridiagonal reduction (`dsytrd`, `UPLO = 'L'`)
/// inside a [`WorkspaceFrame`] (`0`-ULP `1T == NT` deterministic).
#[allow(
    clippy::too_many_arguments,
    reason = "Internal zero-alloc WorkspaceFrame tridiagonal reducer accepts pre-split buffers and Par."
)]
pub(super) fn tridiag_reduce_par_with_frame(
    mut a: MatMut<'_, f64>,
    d: &mut [f64],
    e: &mut [f64],
    taus: &mut [f64],
    w_store: &mut [f64],
    p_buf: &mut [f64],
    par: Par,
    mut frame: WorkspaceFrame<'_>,
) -> Result<()> {
    let n = a.nrows();
    if n == 0 {
        return Ok(());
    }
    if n == 1 {
        d[0] = a[(0, 0)];
        return Ok(());
    }

    let mut z_buf = [0.0_f64; SYMEIG_NB];
    let mut k0 = 0_usize;
    while k0 + SYMEIG_NB + 1 < n {
        let m = n - k0;
        let nb = if !cfg!(miri) && m < PARALLEL_PANEL_MIN {
            24
        } else {
            SYMEIG_NB
        };
        let rem = m - nb;

        let mut sub = a.reborrow_mut().submatrix_mut(k0, k0, m, m)?;
        let mut w_mat = MatMut::from_col_major_slice_mut(&mut w_store[..m * nb], m, nb)?;

        {
            let symv_scratch = if m >= PARALLEL_PANEL_MIN {
                frame.reborrow().try_alloc::<f64>(10 * m)?.0
            } else {
                &mut []
            };
            reduce_panel_dlatrd(
                par,
                sub.reborrow_mut(),
                nb,
                w_mat.reborrow_mut(),
                &mut d[k0..k0 + nb],
                &mut e[k0..k0 + nb],
                &mut taus[k0..k0 + nb],
                &mut z_buf[..nb],
                symv_scratch,
            )?;
        }

        let (panel_cols, trail_cols) = sub.split_at_col_mut(nb)?;
        let v_trail = panel_cols.as_ref().subrows(nb, rem)?;
        let w_trail = w_mat.as_ref().subrows(nb, rem)?;
        let m_trail = trail_cols.subrows_mut(nb, rem)?;
        let syr2k_par = if rem >= PARALLEL_TRD_SYR2K_MIN {
            par
        } else {
            Par::Seq
        };
        syr2k_lower_with_frame(m_trail, v_trail, w_trail, syr2k_par, frame.reborrow())?;

        k0 += nb;
    }

    let rem = n - k0;
    let a_rem = a.submatrix_mut(k0, k0, rem, rem)?;
    let taus_rem = if k0 + 2 <= n {
        &mut taus[k0..n - 2]
    } else {
        &mut []
    };
    tridiag_unblocked_col_major(
        a_rem,
        &mut d[k0..n],
        &mut e[k0..n - 1],
        taus_rem,
        &mut p_buf[..rem],
    )
}

/// Zero-heap-allocation backward accumulation / back-transformation of the tridiagonalization
/// orthogonal basis $Q = H_0 \cdots H_{n-3}$ inside a [`WorkspaceFrame`] using BLAS-3 compact-WY
/// [`gemm_into_with_frame`] (`dormtr` when `reduced == true`, `dorgtr` when `reduced == false`).
pub(super) fn accumulate_tridiag_q_with_frame(
    a_factors: MatRef<'_, f64>,
    taus: &[f64],
    mut q: MatMut<'_, f64>,
    reduced: bool,
    mut frame: WorkspaceFrame<'_>,
) -> Result<()> {
    let n = a_factors.nrows();
    if !reduced {
        q.fill(0.0);
        for i in 0..n {
            q[(i, i)] = 1.0;
        }
    }
    if n <= 2 {
        return Ok(());
    }
    if !reduced
        && n <= DIRECT_Q_LIMIT
        && let (Some(a), Some(q_slice)) = (
            a_factors.try_as_col_major_slice(),
            q.try_as_col_major_slice_mut(),
        )
    {
        accumulate_short(a, taus, q_slice, n);
        return Ok(());
    }

    let mut t_tile = [0.0_f64; SYMEIG_NB * SYMEIG_NB];
    let k_trd = n - 2;
    let sub_dim = n - 1;
    let num_blocks = k_trd.div_ceil(SYMEIG_NB);

    for blk_idx in (0..num_blocks).rev() {
        let b0 = blk_idx * SYMEIG_NB;
        let kb = (k_trd - b0).min(SYMEIG_NB);
        let rows = sub_dim - b0;
        let v_blk = a_factors.submatrix(1 + b0, b0, rows, kb)?;
        build_panel_wy_t(v_blk, &taus[b0..b0 + kb], &mut t_tile[..kb * kb])?;

        let col_start = if reduced { 0 } else { 1 + b0 };
        let n_cols = if reduced { n } else { rows };
        let mut c = q
            .reborrow_mut()
            .submatrix_mut(1 + b0, col_start, rows, n_cols)?;
        let w_elems = kb * n_cols;
        let (w_rm, rest_frame) = frame.reborrow().try_alloc::<f64>(w_elems)?;
        let (packed, mut gemm_frame) = rest_frame.try_alloc::<f64>(w_elems)?;

        // 1. Stage C_1 into row-major `w_rm` (`kb x n_cols`) and accumulate `W <- V_1^T * C_1`
        //    across independent columns so AVX2 vectorizes every row update.
        for col_idx in 0..n_cols {
            let c_col_view = c.as_ref().col(col_idx)?;
            let c_col = c_col_view
                .try_as_col_major_slice()
                .ok_or_else(|| Error::InvalidInput {
                    detail: "expected col-major q".to_owned(),
                })?;
            for r in 0..kb {
                w_rm[r * n_cols + col_idx] = c_col[r];
            }
        }
        for r in 0..kb {
            let (head, tail) = w_rm.split_at_mut((r + 1) * n_cols);
            let dst = &mut head[r * n_cols..];
            wy_rows_accumulate(dst, tail, |i| v_blk[(r + 1 + i, r)]);
        }

        // 2. W <- W + V_2^T * C_2 via BLAS-3 GEMM.
        let tail_rows = rows - kb;
        if tail_rows > 0 {
            let v2 = v_blk.subrows(kb, tail_rows)?;
            let c2 = c.as_ref().subrows(kb, tail_rows)?;
            let w_mut = MatMut::from_row_major_slice_mut(w_rm, kb, n_cols)?;
            gemm_into_with_frame(
                1.0,
                w_mut,
                1.0,
                v2.transpose(),
                c2,
                Par::Seq,
                gemm_frame.reborrow(),
            )?;
        }

        // 3. W <- T * W using row-major `tmp` (`packed[..n_cols]`).
        let tmp = &mut packed[..n_cols];
        for r in 0..kb {
            tmp.fill(0.0);
            wy_rows_accumulate(tmp, &w_rm[r * n_cols..], |p| t_tile[(r + p) * kb + r]);
            w_rm[r * n_cols..(r + 1) * n_cols].copy_from_slice(tmp);
        }

        // 4. C_2 <- C_2 - V_2 * W via BLAS-3 GEMM.
        if tail_rows > 0 {
            let v2 = v_blk.subrows(kb, tail_rows)?;
            let w_ref = MatRef::from_row_major_slice(w_rm, kb, n_cols)?;
            let c2_mut = c.reborrow_mut().subrows_mut(kb, tail_rows)?;
            gemm_into_with_frame(
                1.0,
                c2_mut,
                -1.0,
                v2,
                w_ref,
                Par::Seq,
                gemm_frame.reborrow(),
            )?;
        }

        // 5. W <- V_1 * W in reverse row order, then C_1 <- C_1 - W.
        for r in (0..kb).rev() {
            let (head, tail) = w_rm.split_at_mut(r * n_cols);
            let dst = &mut tail[..n_cols];
            wy_rows_accumulate(dst, head, |p| v_blk[(r, p)]);
        }
        for col_idx in 0..n_cols {
            let c1_col = c
                .col_slice_mut(0, col_idx, kb)
                .ok_or_else(|| Error::InvalidInput {
                    detail: "expected col-major q".to_owned(),
                })?;
            for r in 0..kb {
                c1_col[r] -= w_rm[r * n_cols + col_idx];
            }
        }
    }

    Ok(())
}

#[inline]
fn trd_wy_workers(par: Par, n: usize) -> usize {
    pool_parallelism(par)
        .min(MAX_TRD_WY_WORKERS)
        .min(n.div_ceil(32))
        .max(1)
}

#[inline]
fn trd_wy_chunk_width(n: usize, nworkers: usize) -> usize {
    let target = if nworkers <= 1 {
        TRD_WY_SLAB
    } else {
        n.div_ceil(3 * nworkers)
            .next_multiple_of(24)
            .clamp(48.min(TRD_WY_SLAB), TRD_WY_SLAB)
    };
    let min_for_cap = n.div_ceil(MAX_TRD_WY_CHUNKS).next_multiple_of(24).max(24);
    target.max(min_for_cap)
}

fn trd_wy_vu_elems(n: usize) -> Result<usize> {
    let overflow = || Error::AllocationFailed {
        bytes: usize::MAX,
        align: 64,
    };
    let k_trd = n.saturating_sub(2);
    let num_blocks = k_trd.div_ceil(SYMEIG_NB);
    let mut total = 0_usize;
    for blk_idx in 0..num_blocks {
        let b0 = blk_idx * SYMEIG_NB;
        let kb = (k_trd - b0).min(SYMEIG_NB);
        let rows_ext = n - b0;
        total = total
            .checked_add(rows_ext.checked_mul(kb).ok_or_else(overflow)?)
            .ok_or_else(overflow)?;
    }
    Ok(total)
}

#[inline]
fn trd_wy_worker_bytes(n: usize, width: usize) -> Result<usize> {
    let overflow = || Error::AllocationFailed {
        bytes: usize::MAX,
        align: 64,
    };
    let kb = SYMEIG_NB.min(n);
    let w_bytes = Workspace::bytes_for::<f64>(kb.checked_mul(width).ok_or_else(overflow)?)?;
    let g1 = gemm_workspace_bytes(kb, width, n, Par::Seq)?;
    let g2 = gemm_workspace_bytes(n, width, kb, Par::Seq)?;
    w_bytes.checked_add(g1.max(g2)).ok_or_else(overflow)
}

/// Workspace bytes required by [`accumulate_tridiag_q_in_place`] when `reduced == true` (`0` heap
/// allocations across all workers without [`crate::spectral::WyScratch`]).
pub(super) fn accumulate_tridiag_q_ws_bytes(n: usize, par: Par) -> Result<usize> {
    if n <= 2 {
        return Ok(0);
    }
    let overflow = || Error::AllocationFailed {
        bytes: usize::MAX,
        align: 64,
    };
    let nworkers = trd_wy_workers(par, n);
    let single_slab = nworkers <= 1 && n <= TRD_WY_SLAB;
    let vu_elems = if single_slab {
        n.checked_mul(SYMEIG_NB).ok_or_else(overflow)?
    } else {
        trd_wy_vu_elems(n)?
    };
    let vu_bytes = Workspace::bytes_for::<f64>(vu_elems)?
        .checked_mul(2)
        .ok_or_else(overflow)?;
    let v_tmp_b = Workspace::bytes_for::<f64>(n.checked_mul(SYMEIG_NB).ok_or_else(overflow)?)?;
    let prep_one = v_tmp_b
        .checked_add(gemm_workspace_bytes(n, SYMEIG_NB, SYMEIG_NB, Par::Seq)?)
        .ok_or_else(overflow)?;
    let prep_all = prep_one.checked_mul(nworkers).ok_or_else(overflow)?;
    let mut max_par_w = trd_wy_worker_bytes(n, n.min(TRD_WY_SLAB))?;
    for w in 1..=nworkers {
        let pw = trd_wy_worker_bytes(n, trd_wy_chunk_width(n, w).max(SYMEIG_NB))?
            .checked_mul(w)
            .ok_or_else(overflow)?;
        max_par_w = max_par_w.max(pw);
    }
    vu_bytes
        .checked_add(prep_all.max(max_par_w))
        .ok_or_else(overflow)
}

/// Accumulate the orthogonal tridiagonalization basis
/// $Q = H_0 H_1 \cdots H_{n-3} = \operatorname{diag}(1, Q_{\text{sub}}) \in \mathbb{R}^{n \times n}$
/// into `q` in place by backward accumulation. For larger matrices use
/// BLAS-3 compact-WY blocks (`LAPACK dorgtr`, `UPLO = 'L'`).
/// With `reduced` set, apply Q to the existing tridiagonal eigenvectors.
/// Otherwise build Q from the identity, skipping columns that cannot change.
pub(crate) fn accumulate_tridiag_q_in_place(
    a_factors: MatRef<'_, f64>,
    taus: &[f64],
    mut q: MatMut<'_, f64>,
    reduced: bool,
    par: Par,
    ws: &mut Workspace,
    _wy: &mut crate::spectral::WyScratch,
) -> Result<()> {
    let n = a_factors.nrows();
    if !reduced {
        q.fill(0.0);
        for i in 0..n {
            q[(i, i)] = 1.0;
        }
    }
    if n <= 2 {
        return Ok(());
    }

    if !reduced
        && n <= DIRECT_Q_LIMIT
        && let (Some(a), Some(q)) = (
            a_factors.try_as_col_major_slice(),
            q.try_as_col_major_slice_mut(),
        )
    {
        accumulate_short(a, taus, q, n);
        return Ok(());
    }

    if reduced {
        let k_trd = n - 2;
        let num_blocks = k_trd.div_ceil(SYMEIG_NB);
        let nworkers = trd_wy_workers(par, n);
        let single_slab = nworkers <= 1 && n <= TRD_WY_SLAB;
        let vu_elems = if single_slab {
            n * SYMEIG_NB
        } else {
            trd_wy_vu_elems(n)?
        };
        let total_bytes = accumulate_tridiag_q_ws_bytes(n, par)?;
        let frame = ws.try_scope(total_bytes)?;
        let (v_all, frame) = frame.try_alloc::<f64>(vu_elems)?;
        let (u_all, mut rest_frame) = frame.try_alloc::<f64>(vu_elems)?;

        let build_vu_blk = |blk_idx: usize,
                            vt_dst: &mut [f64],
                            u_dst: &mut [f64],
                            g_frame: WorkspaceFrame<'_>|
         -> Result<(usize, usize, usize)> {
            let mut t_tile = [0.0_f64; SYMEIG_NB * SYMEIG_NB];
            let b0 = blk_idx * SYMEIG_NB;
            let kb = (k_trd - b0).min(SYMEIG_NB);
            let rows_ext = n - b0;
            let rows_sub = rows_ext - 1;
            let v_blk = a_factors.submatrix(1 + b0, b0, rows_sub, kb)?;
            build_panel_wy_t(v_blk, &taus[b0..b0 + kb], &mut t_tile[..kb * kb])?;
            let elems = rows_ext * kb;
            let (v_tmp, g_sub) = g_frame.try_alloc::<f64>(elems)?;
            for j_loc in 0..kb {
                let col_dst = &mut v_tmp[j_loc * rows_ext..(j_loc + 1) * rows_ext];
                col_dst[..1 + j_loc].fill(0.0);
                col_dst[1 + j_loc] = 1.0;
                if j_loc + 1 < rows_sub {
                    let v_col = v_blk.col(j_loc)?.try_as_col_major_slice().ok_or_else(|| {
                        Error::InvalidInput {
                            detail: "accumulate_tridiag_q_in_place requires col-major factors"
                                .to_owned(),
                        }
                    })?;
                    col_dst[2 + j_loc..rows_ext].copy_from_slice(&v_col[1 + j_loc..rows_sub]);
                }
            }
            let v_ref = MatRef::from_col_major_slice(v_tmp, rows_ext, kb)?;
            let t_ref = MatRef::from_col_major_slice(&t_tile[..kb * kb], kb, kb)?;
            let u_mat = MatMut::from_col_major_slice_mut(&mut u_dst[..elems], rows_ext, kb)?;
            sbr_gemm_with_frame(0.0, u_mat, 1.0, v_ref, t_ref, Par::Seq, g_sub)?;
            for r0 in (0..rows_ext).step_by(8) {
                let r_end = (r0 + 8).min(rows_ext);
                for c0 in (0..kb).step_by(8) {
                    let c_end = (c0 + 8).min(kb);
                    for r in r0..r_end {
                        let dst_col = &mut vt_dst[r * kb..(r + 1) * kb];
                        for c in c0..c_end {
                            dst_col[c] = v_tmp[c * rows_ext + r];
                        }
                    }
                }
            }
            Ok((b0, kb, rows_ext))
        };

        if single_slab {
            let (w_cm_buf, mut gemm_frame) = rest_frame.try_alloc::<f64>(SYMEIG_NB * n)?;
            for blk_idx in (0..num_blocks).rev() {
                let (b0, kb, rows_ext) =
                    build_vu_blk(blk_idx, v_all, u_all, gemm_frame.reborrow())?;
                let elems = rows_ext * kb;
                let vt_ext = MatRef::from_col_major_slice(&v_all[..elems], kb, rows_ext)?;
                let u_ext = MatRef::from_col_major_slice(&u_all[..elems], rows_ext, kb)?;
                let c_ext = q.reborrow_mut().subrows_mut(b0, rows_ext)?;
                let mut w_cm = MatMut::from_col_major_slice_mut(&mut w_cm_buf[..kb * n], kb, n)?;
                sbr_gemm_with_frame(
                    0.0,
                    w_cm.reborrow_mut(),
                    1.0,
                    vt_ext,
                    c_ext.as_ref(),
                    Par::Seq,
                    gemm_frame.reborrow(),
                )?;
                sbr_gemm_with_frame(
                    1.0,
                    c_ext,
                    -1.0,
                    u_ext,
                    w_cm.as_ref(),
                    Par::Seq,
                    gemm_frame.reborrow(),
                )?;
            }
            return Ok(());
        }

        let cw = trd_wy_chunk_width(n, nworkers);
        if nworkers <= 1 || !(8..=MAX_TRD_WY_CHUNKS).contains(&num_blocks) {
            let mut blk_off = 0_usize;
            for blk_idx in 0..num_blocks {
                let (_, kb, rows_ext) = build_vu_blk(
                    blk_idx,
                    &mut v_all[blk_off..],
                    &mut u_all[blk_off..],
                    rest_frame.reborrow(),
                )?;
                blk_off += rows_ext * kb;
            }
        } else {
            let nw_b = nworkers.min(num_blocks);
            type VuPair<'a> = (usize, &'a mut [f64], &'a mut [f64]);
            let mut vu_slots: [Mutex<Option<VuPair<'_>>>; MAX_TRD_WY_CHUNKS] =
                [const { Mutex::new(None) }; MAX_TRD_WY_CHUNKS];
            let (mut rv, mut ru) = (&mut *v_all, &mut *u_all);
            for (blk_idx, slot) in vu_slots.iter_mut().enumerate().take(num_blocks) {
                let kb = (k_trd - blk_idx * SYMEIG_NB).min(SYMEIG_NB);
                let elems = (n - blk_idx * SYMEIG_NB) * kb;
                let (vp, tv) = rv.split_at_mut(elems);
                let (up, tu) = ru.split_at_mut(elems);
                *slot.get_mut().unwrap_or_else(|e| e.into_inner()) = Some((blk_idx, vp, up));
                (rv, ru) = (tv, tu);
            }
            let per_b = Workspace::bytes_for::<f64>(n * SYMEIG_NB)?
                .saturating_add(gemm_workspace_bytes(n, SYMEIG_NB, SYMEIG_NB, Par::Seq)?);
            let mut b_frames: [Mutex<Option<WorkspaceFrame<'_>>>; MAX_TRD_WY_WORKERS] =
                [const { Mutex::new(None) }; MAX_TRD_WY_WORKERS];
            let b_errs: [Mutex<Result<()>>; MAX_TRD_WY_WORKERS] =
                [const { Mutex::new(Ok(())) }; MAX_TRD_WY_WORKERS];
            let mut rf = rest_frame.reborrow();
            for slot in b_frames.iter_mut().take(nw_b) {
                let (bf, tf) = rf.try_split_bytes(per_b)?;
                *slot.get_mut().unwrap_or_else(|e| e.into_inner()) = Some(bf);
                rf = tf;
            }
            let next_blk = AtomicUsize::new(0);
            execute_chunks(par, nw_b, 1, |w_start, w_end| {
                for w_idx in w_start..w_end {
                    let Some(mut bf) = b_frames[w_idx]
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .take()
                    else {
                        continue;
                    };
                    loop {
                        let bi = next_blk.fetch_add(1, Ordering::Relaxed);
                        if bi >= num_blocks {
                            break;
                        }
                        let Some((blk_idx, vp, up)) = vu_slots[bi]
                            .lock()
                            .unwrap_or_else(|e| e.into_inner())
                            .take()
                        else {
                            continue;
                        };
                        if let Err(err) = build_vu_blk(blk_idx, vp, up, bf.reborrow()) {
                            *b_errs[w_idx].lock().unwrap_or_else(|e| e.into_inner()) = Err(err);
                            break;
                        }
                    }
                }
            });
            for slot in b_errs.into_iter().take(nw_b) {
                slot.into_inner().unwrap_or_else(|e| e.into_inner())?;
            }
        }

        let v_all_ref = &*v_all;
        let u_all_ref = &*u_all;
        let max_w = cw.max(SYMEIG_NB);
        let apply_slab = |mut slab: MatMut<'_, f64>, w_frame: WorkspaceFrame<'_>| -> Result<()> {
            let width = slab.ncols();
            let (w_cm_buf, mut gemm_frame) = w_frame.try_alloc::<f64>(SYMEIG_NB * width)?;
            let mut cursor = vu_elems;
            for blk_idx in (0..num_blocks).rev() {
                let b0 = blk_idx * SYMEIG_NB;
                let kb = (k_trd - b0).min(SYMEIG_NB);
                let rows_ext = n - b0;
                let elems = rows_ext * kb;
                cursor -= elems;
                let vt_ext =
                    MatRef::from_col_major_slice(&v_all_ref[cursor..cursor + elems], kb, rows_ext)?;
                let u_ext =
                    MatRef::from_col_major_slice(&u_all_ref[cursor..cursor + elems], rows_ext, kb)?;
                let c_ext = slab.reborrow_mut().subrows_mut(b0, rows_ext)?;
                let mut w_cm =
                    MatMut::from_col_major_slice_mut(&mut w_cm_buf[..kb * width], kb, width)?;
                sbr_gemm_with_frame(
                    0.0,
                    w_cm.reborrow_mut(),
                    1.0,
                    vt_ext,
                    c_ext.as_ref(),
                    Par::Seq,
                    gemm_frame.reborrow(),
                )?;
                sbr_gemm_with_frame(
                    1.0,
                    c_ext,
                    -1.0,
                    u_ext,
                    w_cm.as_ref(),
                    Par::Seq,
                    gemm_frame.reborrow(),
                )?;
            }
            Ok(())
        };

        if nworkers <= 1 {
            for col in (0..n).step_by(cw) {
                let width = (n - col).min(cw);
                let slab = q.reborrow_mut().subcols_mut(col, width)?;
                apply_slab(slab, rest_frame.reborrow())?;
            }
            return Ok(());
        }

        let num_chunks = n.div_ceil(cw);
        let mut chunk_slots: [Mutex<Option<MatMut<'_, f64>>>; MAX_TRD_WY_CHUNKS] =
            [const { Mutex::new(None) }; MAX_TRD_WY_CHUNKS];
        let mut rem_q = q;
        for (c_idx, slot) in chunk_slots.iter_mut().enumerate().take(num_chunks) {
            let width = (n - c_idx * cw).min(cw);
            let (slab, tail_q) = rem_q.split_at_col_mut(width)?;
            *slot.get_mut().unwrap_or_else(|e| e.into_inner()) = Some(slab);
            rem_q = tail_q;
        }

        let per_worker = trd_wy_worker_bytes(n, max_w)?;
        let mut worker_frames: [Mutex<Option<WorkspaceFrame<'_>>>; MAX_TRD_WY_WORKERS] =
            [const { Mutex::new(None) }; MAX_TRD_WY_WORKERS];
        let worker_errs: [Mutex<Result<()>>; MAX_TRD_WY_WORKERS] =
            [const { Mutex::new(Ok(())) }; MAX_TRD_WY_WORKERS];
        for slot in worker_frames.iter_mut().take(nworkers) {
            let (w_f, tail_f) = rest_frame.try_split_bytes(per_worker)?;
            *slot.get_mut().unwrap_or_else(|e| e.into_inner()) = Some(w_f);
            rest_frame = tail_f;
        }

        let next_chunk = AtomicUsize::new(0);
        execute_chunks(par, nworkers, 1, |w_start, w_end| {
            for w_idx in w_start..w_end {
                let Some(mut w_f) = worker_frames[w_idx]
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .take()
                else {
                    continue;
                };
                loop {
                    let c_idx = next_chunk.fetch_add(1, Ordering::Relaxed);
                    if c_idx >= num_chunks {
                        break;
                    }
                    let Some(slab) = chunk_slots[c_idx]
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .take()
                    else {
                        continue;
                    };
                    if let Err(err) = apply_slab(slab, w_f.reborrow()) {
                        *worker_errs[w_idx].lock().unwrap_or_else(|e| e.into_inner()) = Err(err);
                        break;
                    }
                }
            }
        });
        for slot in worker_errs.into_iter().take(nworkers) {
            slot.into_inner().unwrap_or_else(|e| e.into_inner())?;
        }
        return Ok(());
    }

    let mut t_buf = [0.0_f64; SYMEIG_NB * SYMEIG_NB];
    let k_trd = n - 2;
    let sub_dim = n - 1;

    let num_blocks = k_trd.div_ceil(SYMEIG_NB);
    for blk_idx in (0..num_blocks).rev() {
        let b0 = blk_idx * SYMEIG_NB;
        let kb = (k_trd - b0).min(SYMEIG_NB);
        let rows = sub_dim - b0;

        let v_blk = a_factors.submatrix(1 + b0, b0, rows, kb)?;
        let mut t_mat = MatMut::from_col_major_slice_mut(&mut t_buf[..kb * kb], kb, kb)?;
        build_block_householder_t(v_blk, &taus[b0..b0 + kb], t_mat.reborrow_mut(), ws)?;

        let q_sub = q.reborrow_mut().submatrix_mut(1 + b0, 1 + b0, rows, rows)?;
        apply_block_householder_left_in_place(v_blk, t_mat.as_ref(), q_sub, par, ws)?;
    }

    Ok(())
}

fn syr2k_lower_with_frame(
    m_trail: MatMut<'_, f64>,
    v_trail: MatRef<'_, f64>,
    w_trail: MatRef<'_, f64>,
    par: Par,
    frame: WorkspaceFrame<'_>,
) -> Result<()> {
    let rem = m_trail.nrows();
    if rem == 0 {
        return Ok(());
    }
    let (nb, two_nb) = (v_trail.ncols(), 2 * v_trail.ncols());
    let (vw_buf, frame) = frame.try_alloc::<f64>(rem * two_nb)?;
    let (wv_buf, gemm_frame) = frame.try_alloc::<f64>(rem * two_nb)?;
    for col in 0..nb {
        let v_c = v_trail
            .col(col)?
            .try_as_col_major_slice()
            .ok_or_else(col_major_err)?;
        let w_c = w_trail
            .col(col)?
            .try_as_col_major_slice()
            .ok_or_else(col_major_err)?;
        vw_buf[col * rem..(col + 1) * rem].copy_from_slice(v_c);
        vw_buf[(nb + col) * rem..(nb + col + 1) * rem].copy_from_slice(w_c);
        wv_buf[col * rem..(col + 1) * rem].copy_from_slice(w_c);
        wv_buf[(nb + col) * rem..(nb + col + 1) * rem].copy_from_slice(v_c);
    }
    let vw_mat = MatRef::from_col_major_slice(vw_buf, rem, two_nb)?;
    let wv_mat = MatRef::from_col_major_slice(wv_buf, rem, two_nb)?;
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

/// Internal lower-triangular BLIS `gemmt` wrapper (`1T == NT` `0`-ULP deterministic) with cold
/// ordered-FMA subnormal fallback operating strictly on the lower triangle ($i \ge j$), leaving
/// the strict upper triangle ($i < j$) of `c` completely unread and unmodified.
#[inline]
pub(crate) fn sbr_gemmt_lower_with_frame(
    beta: f64,
    mut c: MatMut<'_, f64>,
    alpha: f64,
    a: MatRef<'_, f64>,
    b: MatRef<'_, f64>,
    par: Par,
    frame: WorkspaceFrame<'_>,
) -> Result<()> {
    match gemmt_lower_into_with_frame(beta, c.reborrow_mut(), alpha, a, b, par, frame) {
        Ok(()) => Ok(()),
        Err(Error::NumericalInstability { .. }) => {
            sbr_gemmt_lower_subnormal_fallback(beta, c, alpha, a, b)
        }
        Err(err) => Err(err),
    }
}

#[cold]
fn sbr_gemmt_lower_subnormal_fallback(
    beta: f64,
    mut c: MatMut<'_, f64>,
    alpha: f64,
    a: MatRef<'_, f64>,
    b: MatRef<'_, f64>,
) -> Result<()> {
    let (n, k_dim) = (c.nrows(), a.ncols());
    with_fma(
        #[inline(always)]
        || {
            for j in 0..n {
                for i in j..n {
                    let mut sum = 0.0_f64;
                    for p in 0..k_dim {
                        sum = a[(i, p)].mul_add(b[(p, j)], sum);
                    }
                    let val = if beta == 0.0 {
                        alpha * sum
                    } else {
                        alpha.mul_add(sum, beta * c[(i, j)])
                    };
                    if !val.is_finite() {
                        return Err(Error::NumericalInstability {
                            detail: "lower-triangular GEMMT overflowed finite f64 range".to_owned(),
                        });
                    }
                    c[(i, j)] = val;
                }
            }
            Ok(())
        },
    )
}

#[cfg(test)]
mod tests {
    #[cfg(feature = "rayon")]
    use super::{Par, reduce_panel_dlatrd};

    #[cfg(feature = "rayon")]
    #[test]
    fn overflowing_symmetric_panel_fails_with_either_partition() {
        let n = super::PARALLEL_PANEL_MIN + 3;
        let run = |par| {
            let mut a = linearspan_core::Mat::zeros(n, n);
            a[(1, 0)] = 1.;
            a[(2, 0)] = 1.;
            a[(2, 1)] = f64::MAX;
            a[(2, 2)] = f64::MAX;
            let mut w = linearspan_core::Mat::zeros(n, 1);
            reduce_panel_dlatrd(
                par,
                a.as_mut(),
                1,
                w.as_mut(),
                &mut [0.],
                &mut [0.],
                &mut [0.],
                &mut [0.],
                &mut vec![f64::NAN; 10 * n],
            )
        };
        let expected = run(Par::Seq);
        assert!(matches!(
            expected,
            Err(super::Error::NumericalInstability { .. })
        ));
        assert_eq!(run(Par::Threads(3)), expected);
    }

    #[cfg(feature = "rayon")]
    #[test]
    fn parallel_symmetric_panel_preserves_serial_reduction_order() {
        // Successive tails cross the grouping threshold. Poison the unused upper triangle.
        let n = super::PARALLEL_PANEL_MIN + 3;
        let run = |par| {
            let mut a = linearspan_core::Mat::from_fn(n, n, |i, j| {
                if i < j {
                    f64::NAN
                } else {
                    ((i + 19 * j + 3) % 107) as f64 - 53.0
                }
            });
            let mut w = linearspan_core::Mat::zeros(n, 4);
            reduce_panel_dlatrd(
                par,
                a.as_mut(),
                4,
                w.as_mut(),
                &mut [0.0; 4],
                &mut [0.0; 4],
                &mut [0.0; 4],
                &mut [0.0; 4],
                &mut vec![f64::NAN; 10 * n],
            )
            .unwrap();
            w
        };
        let seq = run(Par::Seq);
        for workers in [2, 3, 4, 8] {
            let threaded = run(Par::Threads(workers));
            for j in 0..4 {
                for i in 0..n {
                    assert!(seq[(i, j)].is_finite());
                    assert_eq!(
                        seq[(i, j)].to_bits(),
                        threaded[(i, j)].to_bits(),
                        "({i}, {j})"
                    );
                }
            }
        }
    }
}
