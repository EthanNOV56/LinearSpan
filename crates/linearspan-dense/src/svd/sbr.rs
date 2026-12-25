//! Two-stage Successive Band Reduction (SBR) for general / thin Singular Value Decomposition:
//!
//! - **Stage 1 (`ge2gb`):** Level-3 BLAS reduction of an $m \times n$ ($m \ge n$) matrix to an
//!   $n \times n$ upper band matrix of upper bandwidth $b$ ($k_l = 0, k_u = b$) via alternating
//!   Left Panel QR and column-major Right Panel LQ with parallel column-partitioned trailing GEMMs.
//! - **Stage 2 (`gb2bd`):** Cache-resident upper-band-to-bidiagonal bulge chasing inside
//!   unit-row-stride skew-band `MatMut::from_strided_slice_mut` views (`(3 * b) x n`,
//!   `row_stride = 1`, `col_stride = 3b - 1`), parallelized across deterministic anti-diagonal
//!   parallelogram macro-tiles (`W = 4 * strip + q`) over disjoint `&mut` column slices (`0`-ULP
//!   identical across `1T == 2T == 4T == 8T`).
//! - **Back-transformation (`accumulate_sbr_uv_in_place`):** Reuses [`crate::symeig::sbr`]'s
//!   hoisted $m_b = 8$ two-GEMM `WY2` microkernel driver and `WY1` compact-WY block applicator in
//!   single-launch parallel column-slab passes for both $U$ and $V$.

use crate::reuse::resize;
use crate::spectral::{checked_reflector, parallel_segments};
use crate::symeig::sbr::{
    SBR_B_LARGE, SBR_MB, apply_wy1_block_with_frame, apply_wy2_to_slab_part, panel_gemm_par,
    wy_worker_frame_bytes,
};
use crate::symeig::tridiag::{
    build_panel_wy_t, ger_panel_col_major, sbr_gemm_with_frame as gemm_into_with_frame,
};
use linearspan_blas::blas1::{transpose_tile_col_to_row, transpose_tile_row_to_col};
use linearspan_blas::blas2::gemv_panel_into;
use linearspan_blas::blas3::gemm_workspace_bytes;
use linearspan_blas::householder_reflector;
use linearspan_core::{Error, MatMut, MatRef, Par, Result, Workspace, WorkspaceFrame};

use super::bidiag::mirror_upper_to_lower_tiled;

/// Strict dimension-only crossover gating full-vector 2-stage SVD SBR ($\min(m, n) \ge 4096$).
/// Strictly independent of [`Par`] so `1T == NT` remains `0`-ULP identical and $N \le 2048$
/// incurs zero regression.
pub(crate) const SVD_SBR_FULL_THRESHOLD: usize = 4096;

/// Dimension-only crossover gating values-only 2-stage SVD SBR ($c_{\text{wy}} = 0$).
#[allow(
    dead_code,
    reason = "Wave 3a values-only path wrapped publicly in Wave 3b."
)]
pub(crate) const SVD_SBR_VALUES_THRESHOLD: usize = 256;

/// Semi-bandwidth $b$ for moderate-$N$ ($256 \le k < 1024$) values-only 2-stage SBR.
#[cfg(not(miri))]
#[allow(
    dead_code,
    reason = "Wave 3a values-only path wrapped publicly in Wave 3b."
)]
const SVD_SBR_B_MED: usize = 16;
#[cfg(miri)]
#[allow(
    dead_code,
    reason = "Wave 3a values-only path wrapped publicly in Wave 3b."
)]
const SVD_SBR_B_MED: usize = 8;

/// Local phase thickness $H = 6$ ($3 H = 18 \ge 2 m_b = 16$) guaranteeing disjoint `ab` column
/// intervals across simultaneous wavefront macro-tiles on $W = 4 \cdot \text{strip} + q$.
const WAVE_H: usize = 6;

/// Maximum concurrent disjoint tiles dispatched per wavefront batch without heap allocation.
const WAVE_BATCH_CAP: usize = 64;

/// Minimum total wavefront work (`count * b^2 >= 4096`, ~1.5M FLOPs) before spawning across Rayon
/// workers; smaller wavefronts run inline with zero barrier overhead and `0`-ULP identical results.
const MIN_PAR_WAVE_WORK: usize = 4096;

/// Column slab width for fused `WY2` + `WY1` singular-vector accumulation.
const WY_SLAB: usize = 192;

/// Maximum worker partitions for fused `WY2` + `WY1` slab execution.
const MAX_WY_WORKERS: usize = 8;

#[inline]
const fn alloc_overflow() -> Error {
    Error::AllocationFailed {
        bytes: usize::MAX,
        align: 64,
    }
}

#[inline]
#[allow(
    dead_code,
    reason = "Wave 3a values-only path wrapped publicly in Wave 3b."
)]
pub(super) const fn values_only_band(k: usize) -> usize {
    if k >= 1024 {
        SBR_B_LARGE
    } else {
        SVD_SBR_B_MED
    }
}

#[inline]
fn worker_count(par: Par, n: usize) -> usize {
    let budget = if cfg!(feature = "rayon") {
        par.partition_budget().min(MAX_WY_WORKERS)
    } else {
        1
    };
    budget.min(n.div_ceil(64)).max(1)
}

/// Persistent scratch owned by [`super::ThinSvdBuffer`] strictly when $\min(m, n) \ge 4096$
/// (`0` heap bytes for all smaller dimensions), holding Stage-1 `T` factors and Stage-2 left/right
/// reflectors across Gu–Eisenstat bidiagonal D&C without borrowing [`Workspace`].
#[derive(Default)]
pub(crate) struct SvdSbrScratch {
    pub(crate) ab: Vec<f64>,
    pub(crate) t_u_s1: Vec<f64>,
    pub(crate) t_v_s1: Vec<f64>,
    pub(crate) v2_u_store: Vec<f64>,
    pub(crate) v2_v_store: Vec<f64>,
    pub(crate) strip_offsets: Vec<usize>,
}

impl SvdSbrScratch {
    pub(crate) fn prepare(&mut self, n: usize, b: usize) -> Result<()> {
        let ldab = b.checked_mul(3).ok_or_else(alloc_overflow)?;
        resize(
            &mut self.ab,
            ldab.checked_mul(n).ok_or_else(alloc_overflow)?,
            0.0,
        )?;
        let n_cap = n.max(1);
        resize(
            &mut self.t_u_s1,
            b.checked_mul(n_cap).ok_or_else(alloc_overflow)?,
            0.0,
        )?;
        resize(
            &mut self.t_v_s1,
            b.checked_mul(n_cap).ok_or_else(alloc_overflow)?,
            0.0,
        )?;

        let num_sweeps = n.saturating_sub(2);
        let num_strips = num_sweeps.div_ceil(SBR_MB);
        resize(&mut self.strip_offsets, num_strips + 1, 0)?;
        let mut total = 0_usize;
        self.strip_offsets[0] = 0;
        for p in 0..num_strips {
            let k0 = p * SBR_MB;
            let mb_eff = (num_sweeps - k0).min(SBR_MB);
            let steps_p = (n - 3 - k0) / b + 1;
            let elems = steps_p
                .checked_mul(mb_eff)
                .and_then(|v| v.checked_mul(b))
                .ok_or_else(alloc_overflow)?;
            total = total.checked_add(elems).ok_or_else(alloc_overflow)?;
            self.strip_offsets[p + 1] = total;
        }
        resize(&mut self.v2_u_store, total, 0.0)?;
        resize(&mut self.v2_v_store, total, 0.0)?;
        Ok(())
    }
}

/// Scratch bytes required in `frame` by [`ge2gb_with_frame`] for an $m \times n$ ($m \ge n$) matrix
/// with band width `b`.
pub(crate) fn ge2gb_frame_bytes(m: usize, n: usize, b: usize, par: Par) -> Result<usize> {
    if n == 0 {
        return Ok(0);
    }
    let bk = n.min(b);
    let vr_bytes = Workspace::bytes_for::<f64>(n.checked_mul(bk).ok_or_else(alloc_overflow)?)?;
    let w1_bytes = Workspace::bytes_for::<f64>(m.checked_mul(bk).ok_or_else(alloc_overflow)?)?;
    let g_l1 = gemm_workspace_bytes(bk, n, m, par)?;
    let g_l2 = gemm_workspace_bytes(bk, n, bk, par)?;
    let g_l3 = gemm_workspace_bytes(m, n, bk, par)?;
    let g_r1 = gemm_workspace_bytes(bk, m, n, par)?;
    let g_r2 = gemm_workspace_bytes(bk, m, bk, par)?;
    let g_r3 = gemm_workspace_bytes(m, n, bk, par)?;
    let gemm_max = g_l1.max(g_l2).max(g_l3).max(g_r1).max(g_r2).max(g_r3);

    vr_bytes
        .checked_add(w1_bytes)
        .and_then(|v| v.checked_add(w1_bytes))
        .and_then(|v| v.checked_add(w1_bytes))
        .and_then(|v| v.checked_add(gemm_max))
        .ok_or_else(alloc_overflow)
}

/// Scratch bytes required in `ws` by [`accumulate_sbr_uv_in_place`] for an $m \times n$ ($m \ge n$)
/// reduced matrix.
pub(crate) fn svd_wy2_wy1_workspace_bytes(m: usize, n: usize, b: usize, par: Par) -> Result<usize> {
    if n == 0 {
        return Ok(0);
    }
    let nworkers = worker_count(par, n);
    let width = n.div_ceil(nworkers).min(WY_SLAB);
    let per_worker = wy_worker_frame_bytes(m.checked_add(b).ok_or_else(alloc_overflow)?, b, width)?;
    per_worker.checked_mul(nworkers).ok_or_else(alloc_overflow)
}

/// Stage 1 (`ge2gb`): Reduce a column-major $m \times n$ ($m \ge n$) matrix `work` to an $n \times n$
/// upper band matrix ($k_l = 0, k_u = b$) stored in skew-band `ab` (`ldab = 3 * b`,
/// `diag_row = 2 * b - 1`) using 100% BLAS-3 trailing updates.
pub(crate) fn ge2gb_with_frame(
    mut work: MatMut<'_, f64>,
    ab: &mut [f64],
    mut t_u_s1: Option<&mut [f64]>,
    mut t_v_s1: Option<&mut [f64]>,
    b: usize,
    par: Par,
    frame: WorkspaceFrame<'_>,
) -> Result<()> {
    let (m, n) = work.shape();
    let ldab = 3 * b;
    let diag_row = 2 * b - 1;
    ab[..ldab * n].fill(0.0);
    if n == 0 {
        return Ok(());
    }

    let bk_max = n.min(b);
    let (vr_buf, f1) = frame.try_alloc::<f64>(n * bk_max)?;
    let (w1_buf, f2) = f1.try_alloc::<f64>(m * bk_max)?;
    let (w2_buf, f3) = f2.try_alloc::<f64>(m * bk_max)?;
    let (u_buf, mut gemm_frame) = f3.try_alloc::<f64>(m * bk_max)?;

    let mut panel_work = [0.0_f64; SBR_B_LARGE];
    let mut taus_panel = [0.0_f64; SBR_B_LARGE];
    let mut t_panel = [0.0_f64; SBR_B_LARGE * SBR_B_LARGE];

    let mut k0 = 0_usize;
    while k0 < n {
        let bk = (n - k0).min(b);
        let mr = m - k0;

        // 1. Left Panel QR on `work[k0..m, k0..k0 + bk]` (`mr x bk`, `mr >= bk`).
        {
            let mut p_mat = work.reborrow_mut().submatrix_mut(k0, k0, mr, bk)?;
            for j_loc in 0..bk {
                let j_glob = k0 + j_loc;
                for i_loc in 0..j_loc {
                    let i_glob = k0 + i_loc;
                    ab[(diag_row + i_glob - j_glob) + j_glob * ldab] = p_mat[(i_loc, j_loc)];
                    p_mat[(i_loc, j_loc)] = 0.0;
                }
                let (beta, tau) = {
                    let mut col_v = p_mat.reborrow_mut().col_mut(j_loc)?;
                    let col_s =
                        col_v
                            .try_as_col_major_slice_mut()
                            .ok_or_else(|| Error::InvalidInput {
                                detail: "ge2gb_with_frame requires column-major scratch".to_owned(),
                            })?;
                    checked_reflector(householder_reflector(&mut col_s[j_loc..mr]))?
                };
                ab[diag_row + j_glob * ldab] = beta;
                taus_panel[j_loc] = tau;

                if tau != 0.0 && j_loc + 1 < bk {
                    let rem_p = bk - j_loc - 1;
                    let (left_p, right_p) = p_mat.reborrow_mut().split_at_col_mut(j_loc + 1)?;
                    let v_col = left_p.as_ref().col(j_loc)?;
                    let v_full =
                        v_col
                            .try_as_col_major_slice()
                            .ok_or_else(|| Error::InvalidInput {
                                detail: "ge2gb_with_frame requires column-major scratch".to_owned(),
                            })?;
                    let v_vec = &v_full[j_loc..mr];
                    let panel_rem = right_p.submatrix_mut(j_loc, 0, mr - j_loc, rem_p)?;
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

        let c_next = k0 + bk;
        let rem_c = n - c_next;
        {
            let (left_area, right_area) = work.reborrow_mut().split_at_col_mut(c_next)?;
            let v_l = left_area.as_ref().submatrix(k0, k0, mr, bk)?;
            build_panel_wy_t(v_l, &taus_panel[..bk], &mut t_panel[..bk * bk])?;
            if let Some(t_dst) = t_u_s1.as_deref_mut() {
                for c in 0..bk {
                    let dst_off = (k0 + c) * b;
                    t_dst[dst_off..dst_off + bk].copy_from_slice(&t_panel[c * bk..(c + 1) * bk]);
                }
            }

            if rem_c > 0 {
                let trail = right_area.subrows_mut(k0, mr)?;
                let mut w_cm =
                    MatMut::from_col_major_slice_mut(&mut w1_buf[..bk * rem_c], bk, rem_c)?;
                let mut uw_cm =
                    MatMut::from_col_major_slice_mut(&mut w2_buf[..bk * rem_c], bk, rem_c)?;
                let t_ref = MatRef::from_col_major_slice(&t_panel[..bk * bk], bk, bk)?;
                gemm_into_with_frame(
                    0.0,
                    w_cm.reborrow_mut(),
                    1.0,
                    v_l.transpose(),
                    trail.as_ref(),
                    panel_gemm_par(bk, rem_c, mr, par),
                    gemm_frame.reborrow(),
                )?;
                gemm_into_with_frame(
                    0.0,
                    uw_cm.reborrow_mut(),
                    1.0,
                    t_ref.transpose(),
                    w_cm.as_ref(),
                    panel_gemm_par(bk, rem_c, bk, par),
                    gemm_frame.reborrow(),
                )?;
                gemm_into_with_frame(
                    1.0,
                    trail,
                    -1.0,
                    v_l,
                    uw_cm.as_ref(),
                    panel_gemm_par(mr, rem_c, bk, par),
                    gemm_frame.reborrow(),
                )?;
            }
        }

        // 2. Right Panel LQ on `work[k0..k0 + bk, c_next..n]` (`bk x rem_c`) when `rem_c > 0`.
        if rem_c > 0 {
            let kr = bk.min(rem_c);
            let mut vr_mat =
                MatMut::from_col_major_slice_mut(&mut vr_buf[..rem_c * bk], rem_c, bk)?;
            {
                let top_right = work.as_ref().submatrix(k0, c_next, bk, rem_c)?;
                transpose_tile_col_to_row(top_right, vr_mat.reborrow_mut().transpose_mut())?;
            }

            for i_loc in 0..kr {
                let i_glob = k0 + i_loc;
                for r in 0..i_loc {
                    let j_glob = c_next + r;
                    ab[(diag_row + i_glob - j_glob) + j_glob * ldab] = vr_mat[(r, i_loc)];
                    vr_mat[(r, i_loc)] = 0.0;
                }
                let (beta, tau) = {
                    let mut col_v = vr_mat.reborrow_mut().col_mut(i_loc)?;
                    let col_s =
                        col_v
                            .try_as_col_major_slice_mut()
                            .ok_or_else(|| Error::InvalidInput {
                                detail: "ge2gb_with_frame requires col-major VR scratch".to_owned(),
                            })?;
                    checked_reflector(householder_reflector(&mut col_s[i_loc..rem_c]))?
                };
                let j_diag = c_next + i_loc;
                ab[(diag_row + i_glob - j_diag) + j_diag * ldab] = beta;
                taus_panel[i_loc] = tau;

                if tau != 0.0 && i_loc + 1 < bk {
                    let rem_p = bk - i_loc - 1;
                    let (left_p, right_p) = vr_mat.reborrow_mut().split_at_col_mut(i_loc + 1)?;
                    let v_col = left_p.as_ref().col(i_loc)?;
                    let v_full =
                        v_col
                            .try_as_col_major_slice()
                            .ok_or_else(|| Error::InvalidInput {
                                detail: "ge2gb_with_frame requires col-major VR scratch".to_owned(),
                            })?;
                    let v_vec = &v_full[i_loc..rem_c];
                    let panel_rem = right_p.submatrix_mut(i_loc, 0, rem_c - i_loc, rem_p)?;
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

            for i_loc in kr..bk {
                let i_glob = k0 + i_loc;
                for r in 0..rem_c {
                    let j_glob = c_next + r;
                    ab[(diag_row + i_glob - j_glob) + j_glob * ldab] = vr_mat[(r, i_loc)];
                }
            }

            let vr_panel = vr_mat.as_ref().subcols(0, kr)?;
            build_panel_wy_t(vr_panel, &taus_panel[..kr], &mut t_panel[..kr * kr])?;
            if let Some(t_dst) = t_v_s1.as_deref_mut() {
                for c in 0..kr {
                    let dst_off = (k0 + c) * b;
                    t_dst[dst_off..dst_off + kr].copy_from_slice(&t_panel[c * kr..(c + 1) * kr]);
                }
                let store_upper = work.reborrow_mut().submatrix_mut(k0, c_next, kr, rem_c)?;
                transpose_tile_col_to_row(vr_panel, store_upper.transpose_mut())?;
            }

            let rem_r = m - c_next;
            if rem_r > 0 {
                let c_trail = work
                    .reborrow_mut()
                    .submatrix_mut(c_next, c_next, rem_r, rem_c)?;
                let mut wt_cm =
                    MatMut::from_col_major_slice_mut(&mut w1_buf[..kr * rem_r], kr, rem_r)?;
                let mut ut_cm =
                    MatMut::from_col_major_slice_mut(&mut w2_buf[..kr * rem_r], kr, rem_r)?;
                let mut u_cm =
                    MatMut::from_col_major_slice_mut(&mut u_buf[..rem_r * kr], rem_r, kr)?;
                let t_ref = MatRef::from_col_major_slice(&t_panel[..kr * kr], kr, kr)?;

                gemm_into_with_frame(
                    0.0,
                    wt_cm.reborrow_mut(),
                    1.0,
                    vr_panel.transpose(),
                    c_trail.as_ref().transpose(),
                    panel_gemm_par(kr, rem_r, rem_c, par),
                    gemm_frame.reborrow(),
                )?;
                gemm_into_with_frame(
                    0.0,
                    ut_cm.reborrow_mut(),
                    1.0,
                    t_ref.transpose(),
                    wt_cm.as_ref(),
                    panel_gemm_par(kr, rem_r, kr, par),
                    gemm_frame.reborrow(),
                )?;
                transpose_tile_row_to_col(ut_cm.as_ref().transpose(), u_cm.reborrow_mut())?;
                gemm_into_with_frame(
                    1.0,
                    c_trail,
                    -1.0,
                    u_cm.as_ref(),
                    vr_panel.transpose(),
                    panel_gemm_par(rem_r, rem_c, kr, par),
                    gemm_frame.reborrow(),
                )?;
            }
        }

        k0 += bk;
    }

    Ok(())
}

#[allow(
    clippy::too_many_arguments,
    reason = "Atomic Stage-2 bidiagonal bulge-chasing kernel operates on pre-split skew-band and reflector slices."
)]
fn gb2bd_step(
    ab_win: &mut [f64],
    col_lo: usize,
    ldab: usize,
    n: usize,
    b: usize,
    k: usize,
    step: usize,
    mut v2_u_slot: Option<&mut [f64]>,
    mut v2_v_slot: Option<&mut [f64]>,
) -> Result<()> {
    let l = k + 1 + step * b;
    if l >= n - 1 {
        if let Some(slot) = v2_u_slot.as_deref_mut() {
            slot.fill(0.0);
        }
        if let Some(slot) = v2_v_slot.as_deref_mut() {
            slot.fill(0.0);
        }
        return Ok(());
    }
    let r = (n - 1).min(k + (step + 1) * b);
    let len = r - l + 1;
    let c_row = if step == 0 { k } else { k + 1 + (step - 1) * b };
    let diag_row = 2 * b - 1;
    let skew_stride = ldab - 1;

    let mut v_r = [0.0_f64; SBR_B_LARGE];
    for (dj, slot) in v_r.iter_mut().enumerate().take(len) {
        let j = l + dj;
        *slot = ab_win[(j - col_lo) * ldab + (diag_row + c_row - j)];
    }
    let (beta_r, tau_r) = checked_reflector(householder_reflector(&mut v_r[..len]))?;
    ab_win[(l - col_lo) * ldab + (diag_row + c_row - l)] = beta_r;
    for dj in 1..len {
        let j = l + dj;
        ab_win[(j - col_lo) * ldab + (diag_row + c_row - j)] = 0.0;
    }
    if let Some(slot) = v2_v_slot {
        slot[0] = tau_r;
        slot[1..len].copy_from_slice(&v_r[1..len]);
        slot[len..b].fill(0.0);
    }

    let mut work = [0.0_f64; 2 * SBR_B_LARGE];
    if tau_r != 0.0 {
        let h_r = r - c_row;
        let base_r = (l - col_lo) * ldab + (diag_row + (c_row + 1) - l);
        let right_blk =
            MatMut::from_strided_slice_mut(&mut ab_win[base_r..], h_r, len, 1, skew_stride)?;
        gemv_panel_into(0.0, &mut work[..h_r], 1.0, right_blk.as_ref(), &v_r[..len])?;
        if !work[..h_r].iter().fold(true, |ok, x| ok & x.is_finite()) {
            return Err(Error::NumericalInstability {
                detail: "gb2bd right bulge update lost finite range".to_owned(),
            });
        }
        ger_panel_col_major(-tau_r, &work[..h_r], &v_r[..len], right_blk)?;
    }

    let x_off = (l - col_lo) * ldab + diag_row;
    let (beta_l, tau_l) =
        checked_reflector(householder_reflector(&mut ab_win[x_off..x_off + len]))?;
    let mut v_l = [0.0_f64; SBR_B_LARGE];
    v_l[0] = 1.0;
    v_l[1..len].copy_from_slice(&ab_win[x_off + 1..x_off + len]);
    ab_win[x_off] = beta_l;
    ab_win[x_off + 1..x_off + len].fill(0.0);
    if let Some(slot) = v2_u_slot {
        slot[0] = tau_l;
        slot[1..len].copy_from_slice(&v_l[1..len]);
        slot[len..b].fill(0.0);
    }

    if tau_l != 0.0 && l + 1 < n {
        let r_next = (n - 1).min(r + b);
        let w_l = r_next - l;
        let base_l = (l + 1 - col_lo) * ldab + (diag_row - 1);
        let left_blk =
            MatMut::from_strided_slice_mut(&mut ab_win[base_l..], len, w_l, 1, skew_stride)?;
        gemv_panel_into(
            0.0,
            &mut work[..w_l],
            1.0,
            left_blk.as_ref().transpose(),
            &v_l[..len],
        )?;
        if !work[..w_l].iter().fold(true, |ok, x| ok & x.is_finite()) {
            return Err(Error::NumericalInstability {
                detail: "gb2bd left bulge update lost finite range".to_owned(),
            });
        }
        ger_panel_col_major(-tau_l, &v_l[..len], &work[..w_l], left_blk)?;
    }

    Ok(())
}

#[derive(Clone, Copy)]
struct GbWaveTileSpec {
    strip: usize,
    q: usize,
    col_lo: usize,
    col_hi: usize,
}

type GbWaveJob<'a> = (
    GbWaveTileSpec,
    &'a mut [f64],
    Option<(&'a mut [f64], &'a mut [f64])>,
);

fn gb2bd_tile_col_bounds(n: usize, b: usize, strip: usize, q: usize) -> Option<(usize, usize)> {
    let num_sweeps = n.saturating_sub(2);
    let k0 = strip * SBR_MB;
    if k0 >= num_sweeps {
        return None;
    }
    let mb_eff = (num_sweeps - k0).min(SBR_MB);
    let t0 = q * WAVE_H;
    let t1 = (q + 1) * WAVE_H;
    let (mut lo, mut hi) = (usize::MAX, 0_usize);
    for delta in 0..mb_eff {
        let k = k0 + delta;
        let two_d = 2 * delta;
        if t1 <= two_d {
            continue;
        }
        for step in t0.saturating_sub(two_d)..(t1 - two_d) {
            let l = k + 1 + step * b;
            if l >= n - 1 {
                break;
            }
            let r_next = (n - 1).min(k + (step + 2) * b);
            lo = lo.min(l);
            hi = hi.max(r_next + 1);
        }
    }
    (lo < hi).then_some((lo, hi))
}

#[allow(
    clippy::too_many_arguments,
    reason = "Executes one parallelogram macro-tile over pre-split skew-band and left/right reflector slices."
)]
fn run_gb2bd_macro_tile(
    ab_win: &mut [f64],
    col_lo: usize,
    ldab: usize,
    n: usize,
    b: usize,
    strip: usize,
    q: usize,
    mut v2_uv_strip: Option<(&mut [f64], &mut [f64])>,
) -> Result<()> {
    let num_sweeps = n - 2;
    let k0 = strip * SBR_MB;
    let mb_eff = (num_sweeps - k0).min(SBR_MB);
    let t0 = q * WAVE_H;
    let t1 = (q + 1) * WAVE_H;
    for delta in 0..mb_eff {
        let k = k0 + delta;
        let two_d = 2 * delta;
        if t1 <= two_d {
            continue;
        }
        for step in t0.saturating_sub(two_d)..(t1 - two_d) {
            let l = k + 1 + step * b;
            if l >= n - 1 {
                break;
            }
            let off = (step * mb_eff + delta) * b;
            let (u_slot, v_slot) = match v2_uv_strip.as_mut() {
                Some((u_buf, v_buf)) => (
                    Some(&mut u_buf[off..off + b]),
                    Some(&mut v_buf[off..off + b]),
                ),
                None => (None, None),
            };
            gb2bd_step(ab_win, col_lo, ldab, n, b, k, step, u_slot, v_slot)?;
        }
    }
    Ok(())
}

/// Stage 2 (`gb2bd`): Chase bulges in skew-band `ab` (`ldab = 3 * b`) from upper bandwidth `b`
/// down to upper bidiagonal `(d, e)`, optionally recording Stage-2 left and right reflectors.
pub(crate) fn gb2bd_in_place(
    ab: &mut [f64],
    n: usize,
    b: usize,
    d: &mut [f64],
    e: &mut [f64],
    mut v2_stores: Option<(&mut [f64], &mut [f64], &[usize])>,
    par: Par,
) -> Result<()> {
    let ldab = 3 * b;
    let diag_row = 2 * b - 1;
    let super_row = 2 * b - 2;

    if n == 0 {
        return Ok(());
    }
    if n == 1 {
        d[0] = ab[diag_row];
        return Ok(());
    }
    if n == 2 || b <= 1 {
        for j in 0..n {
            d[j] = ab[j * ldab + diag_row];
        }
        for j in 0..(n - 1) {
            e[j] = ab[(j + 1) * ldab + super_row];
        }
        if let Some((u_buf, v_buf, _)) = v2_stores.as_mut() {
            u_buf.fill(0.0);
            v_buf.fill(0.0);
        }
        return Ok(());
    }

    let num_sweeps = n - 2;
    let num_strips = num_sweeps.div_ceil(SBR_MB);
    let use_wavefront = cfg!(feature = "rayon") && par.partition_budget() > 1 && num_strips > 1;

    if !use_wavefront {
        for strip in 0..num_strips {
            let k0 = strip * SBR_MB;
            let mb_eff = (num_sweeps - k0).min(SBR_MB);
            for delta in 0..mb_eff {
                let k = k0 + delta;
                let steps_k = (n - 3 - k) / b + 1;
                for step in 0..steps_k {
                    let (u_slot, v_slot) = match v2_stores.as_mut() {
                        Some((u_buf, v_buf, offs)) => {
                            let base = offs[strip] + (step * mb_eff + delta) * b;
                            (
                                Some(&mut u_buf[base..base + b]),
                                Some(&mut v_buf[base..base + b]),
                            )
                        }
                        None => (None, None),
                    };
                    gb2bd_step(ab, 0, ldab, n, b, k, step, u_slot, v_slot)?;
                }
            }
        }
    } else {
        let strip_num_q = |strip: usize| -> usize {
            let k0 = strip * SBR_MB;
            let mb_eff = (num_sweeps - k0).min(SBR_MB);
            let mut max_tau = 0_usize;
            for delta in 0..mb_eff {
                let k = k0 + delta;
                max_tau = max_tau.max(2 * delta + (n - 3 - k) / b);
            }
            max_tau / WAVE_H + 1
        };
        let mut max_w = 0_usize;
        for strip in 0..num_strips {
            max_w = max_w.max(4 * strip + strip_num_q(strip) - 1);
        }

        for w in 0..=max_w {
            let max_strip = (w / 4).min(num_strips - 1);
            let mut strip_cursor = Some(max_strip);
            while strip_cursor.is_some() {
                let mut specs = [GbWaveTileSpec {
                    strip: 0,
                    q: 0,
                    col_lo: 0,
                    col_hi: 0,
                }; WAVE_BATCH_CAP];
                let mut count = 0_usize;

                while let Some(s) = strip_cursor {
                    strip_cursor = s.checked_sub(1);
                    let q = w - 4 * s;
                    if q < strip_num_q(s)
                        && let Some((col_lo, col_hi)) = gb2bd_tile_col_bounds(n, b, s, q)
                    {
                        specs[count] = GbWaveTileSpec {
                            strip: s,
                            q,
                            col_lo,
                            col_hi,
                        };
                        count += 1;
                        if count == WAVE_BATCH_CAP {
                            break;
                        }
                    }
                }

                if count == 0 {
                    break;
                }
                if count * b * b < MIN_PAR_WAVE_WORK {
                    for &sp in &specs[..count] {
                        let ab_win = &mut ab[sp.col_lo * ldab..sp.col_hi * ldab];
                        let uv_slice = v2_stores.as_mut().map(|(u_buf, v_buf, offs)| {
                            let (lo, hi) = (offs[sp.strip], offs[sp.strip + 1]);
                            (&mut u_buf[lo..hi], &mut v_buf[lo..hi])
                        });
                        run_gb2bd_macro_tile(
                            ab_win, sp.col_lo, ldab, n, b, sp.strip, sp.q, uv_slice,
                        )?;
                    }
                    continue;
                }

                let mut jobs: [Option<GbWaveJob<'_>>; WAVE_BATCH_CAP] =
                    [const { None }; WAVE_BATCH_CAP];
                let mut ab_rem: &mut [f64] = &mut ab[..n * ldab];
                let mut ab_consumed = 0_usize;
                let mut v2_rem = v2_stores
                    .as_mut()
                    .map(|(u_buf, v_buf, offs)| (&mut **u_buf, &mut **v_buf, *offs));

                for (job_slot, &sp) in jobs.iter_mut().zip(specs[..count].iter()) {
                    if sp.col_lo < ab_consumed {
                        return Err(Error::InvalidInput {
                            detail: "gb2bd wavefront tile intervals overlapped".to_owned(),
                        });
                    }
                    let skip = (sp.col_lo - ab_consumed) * ldab;
                    let take = (sp.col_hi - sp.col_lo) * ldab;
                    let (_, after_skip) = ab_rem.split_at_mut(skip);
                    let (win, next_rem) = after_skip.split_at_mut(take);
                    ab_rem = next_rem;
                    ab_consumed = sp.col_hi;

                    let uv_part = if let Some((u_buf, v_buf, offs)) = v2_rem {
                        let (s_lo, s_hi) = (offs[sp.strip], offs[sp.strip + 1]);
                        let (u_before_hi, _) = u_buf.split_at_mut(s_hi);
                        let (u_head, u_strip) = u_before_hi.split_at_mut(s_lo);
                        let (v_before_hi, _) = v_buf.split_at_mut(s_hi);
                        let (v_head, v_strip) = v_before_hi.split_at_mut(s_lo);
                        v2_rem = Some((u_head, v_head, offs));
                        Some((u_strip, v_strip))
                    } else {
                        None
                    };
                    *job_slot = Some((sp, win, uv_part));
                }

                parallel_segments(par, &mut jobs[..count], 2, |_, group| {
                    for item in group.iter_mut() {
                        if let Some((sp, win, uv_part)) = item.take() {
                            run_gb2bd_macro_tile(
                                win, sp.col_lo, ldab, n, b, sp.strip, sp.q, uv_part,
                            )?;
                        }
                    }
                    Ok(())
                })?;
            }
        }
    }

    for j in 0..n {
        d[j] = ab[j * ldab + diag_row];
    }
    for j in 0..(n - 1) {
        e[j] = ab[(j + 1) * ldab + super_row];
    }
    Ok(())
}

/// Fused parallel back-transformation $U \leftarrow U_1 [U_2 U_{\text{bd}}; 0]$ ($m \times n$) and
/// $V \leftarrow V_1 (V_2 V_{\text{bd}})$ ($n \times n$) combining hoisted $m_b = 8$ two-GEMM `WY2`
/// and Stage-1 `WY1` across disjoint column slabs.
pub(crate) fn accumulate_sbr_uv_in_place(
    mut work_factors: MatMut<'_, f64>,
    b: usize,
    sbr: &SvdSbrScratch,
    u_out: MatMut<'_, f64>,
    v_out: MatMut<'_, f64>,
    par: Par,
    ws: &mut Workspace,
) -> Result<()> {
    let (m, n) = work_factors.shape();
    if n == 0 {
        return Ok(());
    }
    let nworkers = worker_count(par, n);
    let max_part_w = n.div_ceil(nworkers).min(WY_SLAB);
    let per_worker =
        wy_worker_frame_bytes(m.checked_add(b).ok_or_else(alloc_overflow)?, b, max_part_w)?;
    let total_bytes = per_worker
        .checked_mul(nworkers)
        .ok_or_else(alloc_overflow)?;

    {
        let mut frame = ws.try_scope(total_bytes)?;
        let mut splits: [Option<(MatMut<'_, f64>, WorkspaceFrame<'_>)>; MAX_WY_WORKERS] =
            [const { None }; MAX_WY_WORKERS];
        let mut rem_u = u_out;
        for (idx, slot) in splits[..nworkers].iter_mut().enumerate() {
            let width = n / nworkers + usize::from(idx < n % nworkers);
            let (slab, tail_u) = rem_u.split_at_col_mut(width)?;
            let (w_frame, tail_f) = frame.try_split_bytes(per_worker)?;
            *slot = Some((slab, w_frame));
            rem_u = tail_u;
            frame = tail_f;
        }

        let work_ref = work_factors.as_ref();
        let num_u_panels = n.div_ceil(b);
        parallel_segments(par, &mut splits[..nworkers], 2, |_, group| {
            for item in group.iter_mut() {
                if let Some((mut part, mut w_frame)) = item.take() {
                    if m > n {
                        part.reborrow_mut().subrows_mut(n, m - n)?.fill(0.0);
                    }
                    apply_wy2_to_slab_part(
                        n,
                        b,
                        &sbr.v2_u_store,
                        &sbr.strip_offsets,
                        part.reborrow_mut().subrows_mut(0, n)?,
                        w_frame.reborrow(),
                    )?;

                    for col in (0..part.ncols()).step_by(WY_SLAB) {
                        let width = (part.ncols() - col).min(WY_SLAB);
                        let mut slab = part.reborrow_mut().subcols_mut(col, width)?;
                        for p1 in (0..num_u_panels).rev() {
                            let k0 = p1 * b;
                            let bk = (n - k0).min(b);
                            let rows = m - k0;
                            let v_blk = work_ref.submatrix(k0, k0, rows, bk)?;
                            let mut t_compact = [0.0_f64; SBR_B_LARGE * SBR_B_LARGE];
                            for c in 0..bk {
                                let src_off = (k0 + c) * b;
                                t_compact[c * bk..(c + 1) * bk]
                                    .copy_from_slice(&sbr.t_u_s1[src_off..src_off + bk]);
                            }
                            let c_sub = slab.reborrow_mut().subrows_mut(k0, rows)?;
                            apply_wy1_block_with_frame(
                                v_blk,
                                &t_compact[..bk * bk],
                                bk,
                                c_sub,
                                w_frame.reborrow(),
                            )?;
                        }
                    }
                }
            }
            Ok(())
        })?;
    }

    if n <= 2 && n <= b {
        return Ok(());
    }
    mirror_upper_to_lower_tiled(work_factors.reborrow_mut().subrows_mut(0, n)?, n)?;

    let mut frame = ws.try_scope(total_bytes)?;
    let mut splits: [Option<(MatMut<'_, f64>, WorkspaceFrame<'_>)>; MAX_WY_WORKERS] =
        [const { None }; MAX_WY_WORKERS];
    let mut rem_v = v_out;
    for (idx, slot) in splits[..nworkers].iter_mut().enumerate() {
        let width = n / nworkers + usize::from(idx < n % nworkers);
        let (slab, tail_v) = rem_v.split_at_col_mut(width)?;
        let (w_frame, tail_f) = frame.try_split_bytes(per_worker)?;
        *slot = Some((slab, w_frame));
        rem_v = tail_v;
        frame = tail_f;
    }

    let work_ref = work_factors.as_ref();
    let num_v_panels = n.saturating_sub(b).div_ceil(b);
    parallel_segments(par, &mut splits[..nworkers], 2, |_, group| {
        for item in group.iter_mut() {
            if let Some((mut part, mut w_frame)) = item.take() {
                apply_wy2_to_slab_part(
                    n,
                    b,
                    &sbr.v2_v_store,
                    &sbr.strip_offsets,
                    part.reborrow_mut(),
                    w_frame.reborrow(),
                )?;

                if num_v_panels > 0 {
                    for col in (0..part.ncols()).step_by(WY_SLAB) {
                        let width = (part.ncols() - col).min(WY_SLAB);
                        let mut slab = part.reborrow_mut().subcols_mut(col, width)?;
                        for p1 in (0..num_v_panels).rev() {
                            let k0 = p1 * b;
                            let c_next = k0 + b;
                            let rem_c = n - c_next;
                            let kr = b.min(rem_c);
                            let v_blk = work_ref.submatrix(c_next, k0, rem_c, kr)?;
                            let mut t_compact = [0.0_f64; SBR_B_LARGE * SBR_B_LARGE];
                            for c in 0..kr {
                                let src_off = (k0 + c) * b;
                                t_compact[c * kr..(c + 1) * kr]
                                    .copy_from_slice(&sbr.t_v_s1[src_off..src_off + kr]);
                            }
                            let c_sub = slab.reborrow_mut().subrows_mut(c_next, rem_c)?;
                            apply_wy1_block_with_frame(
                                v_blk,
                                &t_compact[..kr * kr],
                                kr,
                                c_sub,
                                w_frame.reborrow(),
                            )?;
                        }
                    }
                }
            }
        }
        Ok(())
    })
}

#[cfg(test)]
mod tests {
    use super::{
        SvdSbrScratch, accumulate_sbr_uv_in_place, gb2bd_in_place, ge2gb_frame_bytes,
        ge2gb_with_frame,
    };
    use crate::ThinSvd;
    use crate::svd::buffer::{
        compute_svd_values_only, svd_values_only_into, svd_values_only_workspace_bytes,
    };
    use crate::svd::{SVD_DC_THRESHOLD, bidiag_svd_dc, bidiag_svd_qr};
    use crate::symeig::sbr::SBR_B_LARGE;
    use linearspan_blas::gemm;
    use linearspan_core::{Error, Mat, MatRef, Par, Workspace, frobenius_norm};

    fn verify_svd_decomp(
        a: MatRef<'_, f64>,
        u: MatRef<'_, f64>,
        s: &[f64],
        v: MatRef<'_, f64>,
        tol: f64,
    ) {
        let (m, n) = a.shape();
        let k = m.min(n);
        assert_eq!(u.shape(), (m, k));
        assert_eq!(v.shape(), (n, k));
        assert_eq!(s.len(), k);
        for idx in 0..k {
            assert!(s[idx] >= 0.0 && s[idx].is_finite());
            if idx + 1 < k {
                assert!(s[idx] >= s[idx + 1]);
            }
        }
        let utu = gemm(u.transpose(), u, Par::Seq).unwrap();
        let vtv = gemm(v.transpose(), v, Par::Seq).unwrap();
        let u_err =
            frobenius_norm(Mat::from_fn(k, k, |i, j| utu[(i, j)] - f64::from(i == j)).as_ref())
                .unwrap();
        let v_err =
            frobenius_norm(Mat::from_fn(k, k, |i, j| vtv[(i, j)] - f64::from(i == j)).as_ref())
                .unwrap();
        assert!(u_err <= tol, "{m}x{n}: ||U^T U - I||_F = {u_err:.3e}");
        assert!(v_err <= tol, "{m}x{n}: ||V^T V - I||_F = {v_err:.3e}");

        let a_norm = frobenius_norm(a).unwrap();
        if a_norm > 0.0 {
            let us = Mat::from_fn(m, k, |i, j| u[(i, j)] * s[j]);
            let recon = gemm(us.as_ref(), v.transpose(), Par::Seq).unwrap_or_else(|_| {
                Mat::from_fn(m, n, |i, j| {
                    (0..k).fold(0.0_f64, |acc, p| us[(i, p)].mul_add(v[(j, p)], acc))
                })
            });
            let rel = frobenius_norm(Mat::from_fn(m, n, |i, j| a[(i, j)] - recon[(i, j)]).as_ref())
                .unwrap()
                / a_norm;
            assert!(
                rel <= tol,
                "{m}x{n}: ||A - U S V^T||_F / ||A||_F = {rel:.3e}"
            );
        }
    }

    fn run_full_svd_sbr_direct(
        a: MatRef<'_, f64>,
        b: usize,
        par: Par,
    ) -> (Mat<f64>, Vec<f64>, Mat<f64>) {
        let (orig_m, orig_n) = a.shape();
        let tall = orig_m >= orig_n;
        let (m, n) = if tall {
            (orig_m, orig_n)
        } else {
            (orig_n, orig_m)
        };
        let mut work = Mat::from_fn(m, n, |i, j| if tall { a[(i, j)] } else { a[(j, i)] });
        let mut s = vec![0.0; n];
        let mut e = vec![0.0; n - 1];
        let mut u = Mat::zeros(m, n);
        let mut v = Mat::zeros(n, n);
        let mut sbr = SvdSbrScratch::default();
        let mut dc = crate::svd::dc::DcScratch::default();
        let mut ws = Workspace::new();

        let mut exec = |p: Par| -> linearspan_core::Result<()> {
            sbr.prepare(n, b)?;
            {
                let needed = ge2gb_frame_bytes(m, n, b, p)?;
                let frame = ws.try_scope(needed)?;
                ge2gb_with_frame(
                    work.as_mut(),
                    &mut sbr.ab,
                    Some(&mut sbr.t_u_s1),
                    Some(&mut sbr.t_v_s1),
                    b,
                    p,
                    frame,
                )?;
            }
            gb2bd_in_place(
                &mut sbr.ab,
                n,
                b,
                &mut s,
                &mut e,
                Some((&mut sbr.v2_u_store, &mut sbr.v2_v_store, &sbr.strip_offsets)),
                p,
            )?;
            let mut left = u.as_mut().subrows_mut(0, n)?;
            if n >= SVD_DC_THRESHOLD {
                bidiag_svd_dc(
                    &mut s,
                    &mut e,
                    left.reborrow_mut(),
                    v.as_mut().transpose_mut(),
                    p,
                    &mut ws,
                    &mut dc,
                    0,
                )?;
            } else {
                left.fill(0.0);
                v.as_mut().fill(0.0);
                for i in 0..n {
                    left[(i, i)] = 1.0;
                    v[(i, i)] = 1.0;
                }
                bidiag_svd_qr(&mut s, &mut e, left, v.as_mut().transpose_mut(), 0)?;
            }
            accumulate_sbr_uv_in_place(work.as_mut(), b, &sbr, u.as_mut(), v.as_mut(), p, &mut ws)
        };

        if par.partition_budget() > 1 {
            par.with_batch(|batch| batch.run(&mut exec)).unwrap();
        } else {
            exec(par).unwrap();
        }

        if tall { (u, s, v) } else { (v, s, u) }
    }

    #[test]
    fn ge2gb_and_gb2bd_full_sbr_preserve_accuracy_and_1t_to_8t_bitwise_parity() {
        let cases: &[(usize, usize, usize)] = if cfg!(miri) {
            &[(19, 19, 4), (25, 17, 4), (17, 25, 4)]
        } else {
            &[
                (19, 19, 4),
                (67, 65, 8),
                (135, 129, 16),
                (129, 145, 16),
                (263, 257, SBR_B_LARGE),
            ]
        };

        for &(m, n, b) in cases {
            let a = Mat::from_fn(m, n, |i, j| {
                let v = (((i * 971 + j * 37 + i * j * 11) % 1009) as f64 - 504.0) / 509.0;
                if i == j { v + 2.0 } else { v }
            });
            let (u_seq, s_seq, v_seq) = run_full_svd_sbr_direct(a.as_ref(), b, Par::Seq);
            verify_svd_decomp(a.as_ref(), u_seq.as_ref(), &s_seq, v_seq.as_ref(), 1.0e-12);

            let ref_svd = ThinSvd::factor_thin_with_par(a.as_ref(), Par::Seq).unwrap();
            let scale = frobenius_norm(a.as_ref()).unwrap().max(1.0);
            for (k, (&got, &want)) in s_seq.iter().zip(ref_svd.singular_values()).enumerate() {
                assert!(
                    (got - want).abs() <= 1.0e-12 * scale,
                    "{m}x{n} b={b} sv[{k}]: got {got} vs {want}"
                );
            }

            #[cfg(feature = "rayon")]
            if !cfg!(miri) {
                for threads in [2, 3, 4, 8] {
                    let (u_par, s_par, v_par) =
                        run_full_svd_sbr_direct(a.as_ref(), b, Par::Threads(threads));
                    for (&x, &y) in s_seq.iter().zip(s_par.iter()) {
                        assert_eq!(x.to_bits(), y.to_bits(), "{m}x{n} t={threads} s mismatch");
                    }
                    for (&x, &y) in u_seq
                        .as_ref()
                        .as_storage_slice()
                        .iter()
                        .zip(u_par.as_ref().as_storage_slice())
                    {
                        assert_eq!(x.to_bits(), y.to_bits(), "{m}x{n} t={threads} U mismatch");
                    }
                    for (&x, &y) in v_seq
                        .as_ref()
                        .as_storage_slice()
                        .iter()
                        .zip(v_par.as_ref().as_storage_slice())
                    {
                        assert_eq!(x.to_bits(), y.to_bits(), "{m}x{n} t={threads} V mismatch");
                    }
                }
            }
        }
    }

    #[test]
    fn svd_sbr_and_values_only_handle_clustered_grcar_kms_hilbert_walsh_and_extreme_scales() {
        let n = if cfg!(miri) { 33 } else { 131 };
        let b = if cfg!(miri) { 8 } else { 16 };

        let u_vec: Vec<f64> = (0..n).map(|i| ((i * 37 + 5) as f64).sin()).collect();
        let v_vec: Vec<f64> = (0..n).map(|i| ((i * 53 + 11) as f64).cos()).collect();
        let u_nsq: f64 = u_vec.iter().map(|x| x * x).sum();
        let v_nsq: f64 = v_vec.iter().map(|x| x * x).sum();
        let h_l = Mat::from_fn(n, n, |i, j| {
            f64::from(i == j) - 2.0 * u_vec[i] * u_vec[j] / u_nsq
        });
        let h_r = Mat::from_fn(n, n, |i, j| {
            f64::from(i == j) - 2.0 * v_vec[i] * v_vec[j] / v_nsq
        });
        let sv_clust: Vec<f64> = (0..n)
            .map(|i| 2.0 - (i / 4) as f64 * 0.01 - (i % 4) as f64 * 1.0e-11)
            .collect();
        let hls = Mat::from_fn(n, n, |i, j| h_l[(i, j)] * sv_clust[j]);
        let clustered = gemm(hls.as_ref(), h_r.as_ref().transpose(), Par::Seq).unwrap();

        let grcar = Mat::from_fn(n, n, |i, j| {
            if i == j + 1 {
                -1.0
            } else if j >= i && j <= i + 3 {
                1.0
            } else {
                0.0
            }
        });
        let kms = Mat::from_fn(n, n, |i, j| 0.75_f64.powi(i.abs_diff(j) as i32));
        let hilbert = Mat::from_fn(n, n, |i, j| 1.0 / ((i + j + 1) as f64));
        let walsh = Mat::from_fn(n, n, |i, j| {
            let r = i % 16;
            let c = j % 16;
            if (r & c).count_ones().is_multiple_of(2) {
                1.0
            } else {
                -1.0
            }
        });

        for (label, mat, tol) in [
            ("clustered-1e-11", &clustered, 1.0e-12),
            ("grcar", &grcar, 1.0e-12),
            ("kms", &kms, 1.0e-12),
            ("hilbert", &hilbert, 1.0e-12),
            ("walsh", &walsh, 1.0e-12),
        ] {
            let (u_sbr, s_sbr, v_sbr) = run_full_svd_sbr_direct(mat.as_ref(), b, Par::Seq);
            verify_svd_decomp(mat.as_ref(), u_sbr.as_ref(), &s_sbr, v_sbr.as_ref(), tol);

            let ref_svd = ThinSvd::factor_thin_with_par(mat.as_ref(), Par::Seq).unwrap();
            let norm = frobenius_norm(mat.as_ref()).unwrap().max(1.0);
            let mut vals_only = vec![f64::NAN; n];
            let mut ws = Workspace::new();
            compute_svd_values_only(mat.as_ref(), &mut vals_only, Par::Seq, &mut ws, Some(b))
                .unwrap();

            for k in 0..n {
                assert!(
                    (s_sbr[k] - ref_svd.singular_values()[k]).abs() <= tol * norm,
                    "{label} full SBR sv[{k}] mismatch"
                );
                assert!(
                    (vals_only[k] - ref_svd.singular_values()[k]).abs() <= tol * norm,
                    "{label} values-only SBR sv[{k}] mismatch"
                );
            }
        }
    }

    #[test]
    fn svd_values_only_preserves_tall_wide_extreme_scales_triangular_and_zero_workspace_growth() {
        let shapes: &[(usize, usize)] = if cfg!(miri) {
            &[(33, 33), (55, 33), (33, 55)]
        } else {
            &[(131, 131), (261, 261), (341, 261), (451, 261), (261, 451)]
        };

        for &(m, n) in shapes {
            let k = m.min(n);
            let mut ws = Workspace::new();
            let mut out = vec![0.0; k];
            let zero = Mat::zeros(m, n);
            svd_values_only_into(zero.as_ref(), &mut out, Par::Threads(8), &mut ws).unwrap();
            assert!(out.iter().all(|&x| x.to_bits() == 0));
            let warmed_cap = ws.capacity_bytes();
            assert_eq!(
                warmed_cap,
                svd_values_only_workspace_bytes(m, n, Par::Threads(8)).unwrap()
            );

            let dense = Mat::from_fn(m, n, |i, j| {
                let v = (((i * 971 + j * 37 + i * j * 11) % 1009) as f64 - 504.0) / 509.0;
                if i == j { v + 2.0 } else { v }
            });
            for scale in [1.0e-295, 1.0, 1.0e295] {
                let scaled = Mat::from_fn(m, n, |i, j| dense[(i, j)] * scale);
                let ref_svd = ThinSvd::factor_thin_with_par(scaled.as_ref(), Par::Seq).unwrap();
                let norm = frobenius_norm(scaled.as_ref()).unwrap();

                ws.try_alloc::<f64>(warmed_cap / 8)
                    .unwrap()
                    .0
                    .fill(f64::NAN);
                ws.reset();
                let mut out_seq = vec![0.0; k];
                svd_values_only_into(scaled.as_ref(), &mut out_seq, Par::Seq, &mut ws).unwrap();
                assert_eq!(ws.capacity_bytes(), warmed_cap, "{m}x{n} grew Workspace");

                for (idx, (&got, &want)) in
                    out_seq.iter().zip(ref_svd.singular_values()).enumerate()
                {
                    assert!(
                        (got - want).abs() <= 1.0e-12 * norm,
                        "{m}x{n} scale={scale:e} sv[{idx}] mismatch"
                    );
                }

                #[cfg(feature = "rayon")]
                if !cfg!(miri) {
                    for threads in [2, 4, 8] {
                        let mut out_par = vec![0.0; k];
                        svd_values_only_into(
                            scaled.as_ref(),
                            &mut out_par,
                            Par::Threads(threads),
                            &mut ws,
                        )
                        .unwrap();
                        assert_eq!(ws.capacity_bytes(), warmed_cap);
                        for (&x, &y) in out_seq.iter().zip(out_par.iter()) {
                            assert_eq!(x.to_bits(), y.to_bits(), "{m}x{n} 1T vs {threads}T");
                        }
                    }
                }
            }
        }

        let mu = f64::from_bits(1);
        let tri =
            Mat::from_row_major_slice(&[1.0, 0.0, 0.0, 1.0, 3.0 * mu, 0.0, 1.0, 1.0, 1.0], 3, 3)
                .unwrap();
        let mut s3 = [0.0; 3];
        svd_values_only_into(tri.as_ref(), &mut s3, Par::Seq, &mut Workspace::new()).unwrap();
        assert_eq!(s3[2].to_bits(), 2);

        let lost = Mat::from_row_major_slice(&[2.0 * mu, mu, mu, mu], 2, 2).unwrap();
        let sentinel = [99.0, 11.0];
        let mut untouched = sentinel;
        assert!(matches!(
            svd_values_only_into(
                lost.as_ref(),
                &mut untouched,
                Par::Seq,
                &mut Workspace::new()
            ),
            Err(Error::NumericalInstability { .. })
        ));
        assert_eq!(untouched, sentinel);
    }
}
