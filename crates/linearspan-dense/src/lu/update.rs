//! Contiguous triangular solves and trailing updates for blocked partial-pivoting LU.
use std::sync::{
    Mutex, OnceLock,
    atomic::{AtomicBool, AtomicUsize, Ordering},
};

use super::{LU_NB, MAX_LU_NB, PanelPivots, column_error, factor_outer_panel};
use crate::dag_sync::{
    DagBackoff, DagSignal, MAX_DAG_WORKERS, ThroughputTracker, dag_effective_workers,
    pool_parallelism,
};
use linearspan_blas::{
    axpy,
    blas1::with_fma,
    blas2::gemv_panel_into,
    blas3::{gemm_into_with_frame, gemm_workspace_bytes},
    gemm_into, transpose_tile_col_to_row, trsv_unit_lower_in_place,
};
use linearspan_core::{
    Error, MatMut, MatRef, Par, Result, Workspace, WorkspaceFrame, execute_chunks,
};

// Both the panel update and the transposed triangular solve apply
// four independent coefficients to the same eight contiguous entries.
type Tile = [[f64; 8]; 4];

#[inline(always)]
fn update_tile(tile: &mut Tile, coefficients: &[f64; 4], values: &[f64; 8]) {
    for r in 0..4 {
        for c in 0..8 {
            tile[r][c] = coefficients[r].mul_add(values[c], tile[r][c]);
        }
    }
}

/// Solve L11 U12 = A12 with contiguous rows of staged U12. The grouped
/// panel must match direct AXPYs. A full trailing solve matches GEMV,
/// including its separately rounded first dot product.
fn solve_panel_rows<const FUSED_FIRST: bool>(
    a: MatRef<'_, f64>,
    a12: MatRef<'_, f64>,
    u: &mut [f64],
) -> Result<()> {
    with_fma(
        #[inline(always)]
        || solve_rows::<FUSED_FIRST>(a, a12, u),
    )
}

#[inline(always)]
fn solve_rows<const FUSED_FIRST: bool>(
    a: MatRef<'_, f64>,
    a12: MatRef<'_, f64>,
    u: &mut [f64],
) -> Result<()> {
    let (kb, rem) = a12.shape();
    transpose_tile_col_to_row(a12, MatMut::from_row_major_slice_mut(u, kb, rem)?)?;
    // With a zero multiplier, keep the GEMV/scalar path:
    // skipping zero coefficients is significant for signed zeros.
    if kb >= 4 && rem >= 2 && nonzero_multipliers(a, kb) {
        solve_tiles::<FUSED_FIRST>(a, kb, rem, u);
    } else if rem == 1 {
        // Preserve column-major AXPY rounding on a single-column fringe slab
        // (`from_col_major_slice(prior, 1, i)` would otherwise satisfy `is_row_major()`).
        for i in 1..kb {
            let mut acc = u[i];
            if !FUSED_FIRST && i == 1 {
                acc -= a[(1, 0)] * u[0] + 0.0;
            } else {
                for p in 0..i {
                    let c = a[(i, p)];
                    if c != 0.0 {
                        acc = (-c).mul_add(u[p], acc);
                    }
                }
            }
            u[i] = acc;
        }
    } else {
        let mut coeffs = [0.0; MAX_LU_NB];
        for i in 1..kb {
            let (prior, rest) = u.split_at_mut(i * rem);
            let left = MatRef::from_col_major_slice(prior, rem, i)?;
            for (p, slot) in coeffs[..i].iter_mut().enumerate() {
                *slot = a[(i, p)];
            }
            if FUSED_FIRST && i == 1 {
                axpy(-coeffs[0], prior, &mut rest[..rem])?;
            } else {
                gemv_panel_into(1.0, &mut rest[..rem], -1.0, left, &coeffs[..i])?;
            }
        }
    }
    if !u[..kb * rem].iter().fold(true, |ok, v| ok & v.is_finite()) {
        return Err(Error::NumericalInstability {
            detail: "LU produced non-finite trailing panel entries".to_owned(),
        });
    }
    Ok(())
}

// Inspect just the strict lower triangle of L11. A column of multipliers
// is contiguous even when the leading dimension includes the entire matrix.
#[inline(always)]
fn nonzero_multipliers(a: MatRef<'_, f64>, kb: usize) -> bool {
    if let Some((data, ld)) = a.try_strided_col_major() {
        (1..kb).all(|i| {
            let col = (i - 1) * ld;
            data[col + i..col + kb]
                .iter()
                .fold(true, |ok, x| ok & (*x != 0.0))
        })
    } else {
        (1..kb).all(|i| (0..i).all(|p| a[(i, p)] != 0.0))
    }
}

/// Accumulate four rows of U12 together, using solved rows in increasing
/// order. Within each four-row diagonal block the triangular recurrence
/// completes one row before using it in later subtractions.
#[inline(always)]
fn solve_tiles<const FUSED_FIRST: bool>(
    left: MatRef<'_, f64>,
    kb: usize,
    width: usize,
    u: &mut [f64],
) {
    let kb4 = (kb / 4) * 4;
    let width8 = (width / 8) * 8;
    let mut coeffs = [[0.0; 4]; MAX_LU_NB];
    for first in (0..kb4).step_by(4) {
        let (prior, rows) = u.split_at_mut(first * width);
        let rows = &mut rows[..4 * width];
        for (p, line) in coeffs[..first + 4].iter_mut().enumerate() {
            for (r, slot) in line.iter_mut().enumerate() {
                *slot = -left[(first + r, p)];
            }
        }
        for j in (0..width8).step_by(8) {
            let mut tile: Tile =
                core::array::from_fn(|r| rows[r * width + j..].as_chunks::<8>().0[0]);
            for (co, src) in coeffs[..first].iter().zip(prior.chunks_exact(width)) {
                update_tile(&mut tile, co, &src[j..].as_chunks::<8>().0[0]);
            }
            for r in 1..4 {
                for p in 0..r {
                    let coef = coeffs[first + p][r];
                    for c in 0..8 {
                        tile[r][c] = if !FUSED_FIRST && first == 0 && r == 1 {
                            // A one-term dot adds its tail to +0.0, which
                            // also normalizes a product rounded to -0.0.
                            tile[r][c] - ((-coef) * tile[p][c] + 0.0)
                        } else {
                            coef.mul_add(tile[p][c], tile[r][c])
                        };
                    }
                }
            }
            for r in 0..4 {
                rows[r * width + j..].as_chunks_mut::<8>().0[0] = tile[r];
            }
        }
        let rem_w = width - width8;
        if rem_w > 0 {
            let j = width8;
            let mut tile = [[0.0; 8]; 4];
            for r in 0..4 {
                tile[r][..rem_w].copy_from_slice(&rows[r * width + j..r * width + width]);
            }
            for (co, src) in coeffs[..first].iter().zip(prior.chunks_exact(width)) {
                let s = &src[j..width];
                for r in 0..4 {
                    let cr = co[r];
                    for c in 0..rem_w {
                        tile[r][c] = cr.mul_add(s[c], tile[r][c]);
                    }
                }
            }
            for r in 1..4 {
                for p in 0..r {
                    let coef = coeffs[first + p][r];
                    for c in 0..rem_w {
                        tile[r][c] = if !FUSED_FIRST && first == 0 && r == 1 {
                            tile[r][c] - ((-coef) * tile[p][c] + 0.0)
                        } else {
                            coef.mul_add(tile[p][c], tile[r][c])
                        };
                    }
                }
            }
            for r in 0..4 {
                rows[r * width + j..r * width + width].copy_from_slice(&tile[r][..rem_w]);
            }
        }
    }
    for i in kb4..kb {
        let (prior, rest) = u.split_at_mut(i * width);
        let dst = &mut rest[..width];
        for (p, src) in prior.chunks_exact(width).enumerate() {
            let coef = -left[(i, p)];
            if !FUSED_FIRST && i == 1 {
                for (y, &x) in dst.iter_mut().zip(src) {
                    *y -= (-coef) * x + 0.0;
                }
            } else {
                for (y, &x) in dst.iter_mut().zip(src) {
                    *y = coef.mul_add(x, *y);
                }
            }
        }
    }
}

/// Other layouts use one full-width GEMM and stage L21 separately
/// because the storage spans of L21 and A22 overlap.
fn update_panel(
    mut a: MatMut<'_, f64>,
    kb: usize,
    buf: &mut [f64],
    gemm: impl FnOnce(MatMut<'_, f64>, MatRef<'_, f64>, MatRef<'_, f64>) -> Result<()>,
) -> Result<()> {
    let rem = a.nrows() - kb;
    let (u, l) = buf.split_at_mut(kb * rem);
    solve_panel_rows::<false>(a.as_ref(), a.as_ref().submatrix(0, kb, kb, rem)?, u)?;
    let u12 = MatRef::from_row_major_slice(u, kb, rem)?;
    a.reborrow_mut()
        .submatrix_mut(0, kb, kb, rem)?
        .copy_from(u12)?;
    let bottom = a.subrows_mut(kb, rem)?;
    let mut l21 = MatMut::from_col_major_slice_mut(l, rem, kb)?;
    l21.copy_from(bottom.as_ref().subcols(0, kb)?)?;
    gemm(bottom.subcols_mut(kb, rem)?, l21.as_ref(), u12)
}

/// Each task owns all rows of its columns. Its solved U block is both
/// written back and consumed by the corresponding Schur update while hot.
/// Returns the failure sub-stage (`1` for triangular solve, `2` for GEMM) on error
/// so parallel look-ahead preserves full-width serial error precedence.
fn update_columns_staged(
    left: MatRef<'_, f64>,
    mut target: MatMut<'_, f64>,
    frame: WorkspaceFrame<'_>,
) -> std::result::Result<(), (u8, Error)> {
    let kb = left.ncols();
    let rem = left.nrows() - kb;
    let width = target.ncols();
    let (u, pack) = frame.try_alloc::<f64>(kb * width).map_err(|e| (1, e))?;
    solve_panel_rows::<false>(left, target.as_ref().subrows(0, kb).map_err(|e| (1, e))?, u)
        .map_err(|e| (1, e))?;
    let u12 = MatRef::from_row_major_slice(u, kb, width).map_err(|e| (1, e))?;
    transpose_tile_col_to_row(
        u12.transpose(),
        target
            .reborrow_mut()
            .subrows_mut(0, kb)
            .map_err(|e| (1, e))?
            .transpose_mut(),
    )
    .map_err(|e| (1, e))?;
    let l21 = left.subrows(kb, rem).map_err(|e| (2, e))?;
    gemm_into_with_frame(
        1.0,
        target.subrows_mut(kb, rem).map_err(|e| (2, e))?,
        -1.0,
        l21,
        u12,
        Par::Seq,
        pack,
    )
    .map_err(|e| (2, e))
}

pub(super) fn update_columns(
    left: MatRef<'_, f64>,
    target: MatMut<'_, f64>,
    frame: WorkspaceFrame<'_>,
) -> Result<()> {
    update_columns_staged(left, target, frame).map_err(|(_, e)| e)
}

pub(super) fn column_bytes(rem: usize, width: usize, kb: usize) -> Result<usize> {
    Workspace::bytes_for::<f64>(width * kb)?
        .checked_add(gemm_workspace_bytes(rem, width, kb, Par::Seq)?)
        .ok_or(Error::AllocationFailed {
            bytes: usize::MAX,
            align: 64,
        })
}

// Advance just the requested columns by one full verified panel.
// The left and right views never overlap, including a deferred update.
pub(super) fn update_range(
    a: MatMut<'_, f64>,
    k: usize,
    kb: usize,
    first: usize,
    end: usize,
    ws: &mut Workspace,
) -> Result<()> {
    let height = a.nrows() - k;
    let width = end - first;
    let (left, right) = a.split_at_col_mut(first)?;
    let l = left.as_ref().submatrix(k, k, height, kb)?;
    let target = right.submatrix_mut(k, 0, height, width)?;
    let bytes = column_bytes(height - kb, width, kb)?;
    update_columns(l, target, ws.try_scope(bytes)?)
}

/// Minimum dimension for parallelizing upfront row-dominance prediction and owned input copy
/// (`384^2 * 8 B = 1.125 MiB`, keeping L2-resident moderate matrices to a single Rayon barrier).
pub(super) const PARALLEL_STAGE_MIN: usize = 8 * LU_NB;

/// Populate a recycled contiguous column-major `n x n` buffer with `src[j * n + row_perm[i]]`.
pub(super) fn fill_permuted_into(
    mut dst: MatMut<'_, f64>,
    src: &[f64],
    row_perm: &[usize],
    par: Par,
) -> Result<()> {
    let n = dst.nrows();
    let workers = pool_parallelism(par).min(n / 24).max(1);
    if workers <= 1 {
        let out = dst.try_as_col_major_slice_mut().ok_or_else(column_error)?;
        let perm = &row_perm[..n];
        for (dst_col, src_col) in out.chunks_exact_mut(n).zip(src.chunks_exact(n)) {
            for (slot, &row) in dst_col.iter_mut().zip(perm) {
                *slot = src_col[row];
            }
        }
        return Ok(());
    }
    let slots: [LeftPanelSlot<'_>; MAX_DAG_WORKERS] = std::array::from_fn(|_| Mutex::new(None));
    let mut rest = dst;
    let base = n / workers;
    let rem = n % workers;
    let mut col_off = 0_usize;
    for (w, slot) in slots[..workers].iter().enumerate() {
        let w_cols = base + usize::from(w < rem);
        let (part, next) = rest.split_at_col_mut(w_cols)?;
        rest = next;
        *slot.lock().unwrap_or_else(|e| e.into_inner()) = Some((col_off, part));
        col_off += w_cols;
    }
    let perm = &row_perm[..n];
    execute_chunks(par, workers, 1, |w, _| {
        let Some((c0, mut part)) = slots[w].lock().unwrap_or_else(|e| e.into_inner()).take() else {
            return;
        };
        for local_j in 0..part.ncols() {
            let src_col = &src[(c0 + local_j) * n..][..n];
            if let Some(dst_col) = part.col_slice_mut(0, local_j, n) {
                for (slot, &row) in dst_col.iter_mut().zip(perm) {
                    *slot = src_col[row];
                }
            }
        }
    });
    Ok(())
}

/// Copy a contiguous column-major `n x n` slice into a recycled buffer and return whether every
/// entry is finite (SIMD-vectorized fold per column).
pub(super) fn copy_finite_into(mut dst: MatMut<'_, f64>, src: &[f64], par: Par) -> Result<bool> {
    let n = dst.nrows();
    let workers = pool_parallelism(par).min(n / 24).max(1);
    if workers <= 1 {
        let out = dst.try_as_col_major_slice_mut().ok_or_else(column_error)?;
        let mut ok = true;
        for (dst_col, src_col) in out.chunks_exact_mut(n).zip(src.chunks_exact(n)) {
            dst_col.copy_from_slice(src_col);
            ok &= src_col.iter().fold(true, |acc, v| acc & v.is_finite());
        }
        return Ok(ok);
    }
    let slots: [LeftPanelSlot<'_>; MAX_DAG_WORKERS] = std::array::from_fn(|_| Mutex::new(None));
    let mut rest = dst;
    let base = n / workers;
    let rem = n % workers;
    let mut col_off = 0_usize;
    for (w, slot) in slots[..workers].iter().enumerate() {
        let w_cols = base + usize::from(w < rem);
        let (part, next) = rest.split_at_col_mut(w_cols)?;
        rest = next;
        *slot.lock().unwrap_or_else(|e| e.into_inner()) = Some((col_off, part));
        col_off += w_cols;
    }
    let all_finite = AtomicBool::new(true);
    execute_chunks(par, workers, 1, |w, _| {
        let Some((c0, mut part)) = slots[w].lock().unwrap_or_else(|e| e.into_inner()).take() else {
            return;
        };
        let mut ok = true;
        for local_j in 0..part.ncols() {
            let src_col = &src[(c0 + local_j) * n..][..n];
            if let Some(dst_col) = part.col_slice_mut(0, local_j, n) {
                dst_col.copy_from_slice(src_col);
                ok &= src_col.iter().fold(true, |acc, v| acc & v.is_finite());
            }
        }
        if !ok {
            all_finite.store(false, Ordering::Relaxed);
        }
    });
    Ok(all_finite.into_inner())
}

const MAX_DAG_SLABS: usize = 96;
const SLAB_TILE: usize = 24;
const MIN_SLAB_WORK: usize = 350_000;
const MIN_LU_FMAS_PER_WORKER: u128 = if cfg!(miri) { 1 } else { 2_000_000 };

/// Resolve worker count for the multi-panel column-major look-ahead DAG.
#[inline]
pub(super) fn dag_workers(n: usize, nb: usize, par: Par) -> usize {
    if n <= 2 * LU_NB {
        return 1;
    }
    let nu = n as u128;
    let dag_fmas = nu.saturating_mul(nu).saturating_mul(nu) / 3;
    let crit_fmas = 3_u128
        .saturating_mul(nb as u128)
        .saturating_mul(nu)
        .saturating_mul(nu)
        / 4;
    let max_slabs = n.div_ceil(nb).saturating_sub(1);
    dag_effective_workers(par, dag_fmas, crit_fmas, MIN_LU_FMAS_PER_WORKER, max_slabs)
}

struct PublishedLuPanel<'a> {
    mat: MatMut<'a, f64>,
    pivots: &'a [usize],
    kb: usize,
    has_swaps: bool,
}

#[inline]
fn apply_panel_swaps_to_slab(
    slab: &mut MatMut<'_, f64>,
    k_s: usize,
    pivots: &[usize],
) -> Result<()> {
    let rem_rows = slab.nrows() - k_s;
    for c in 0..slab.ncols() {
        let col = slab
            .col_slice_mut(k_s, c, rem_rows)
            .ok_or_else(column_error)?;
        for (j, &global_row) in pivots.iter().enumerate() {
            if k_s + j != global_row {
                col.swap(j, global_row - k_s);
            }
        }
    }
    Ok(())
}

type LuFailureSlot = Mutex<Option<((usize, u8, usize), Error)>>;
type LuDagSlab<'a> = Mutex<Option<(usize, usize, MatMut<'a, f64>, Option<&'a mut [usize]>)>>;
type LeftPanelSlot<'a> = Mutex<Option<(usize, MatMut<'a, f64>)>>;

#[inline]
fn record_lu_failure(
    failure: &LuFailureSlot,
    min_fail_step: &AtomicUsize,
    key: (usize, u8, usize),
    err: Error,
) {
    // A panel failure (`key.1 == 0`) blocks step `key.0` and drains steps `< key.0`.
    // A slab update failure (`key.1 > 0`, TRSM/GEMM at step `s = key.0`) must let all
    // remaining slabs finish step `s` (`cutoff = s + 1`) so same-step `(s, stage, rel_col)`
    // priority (`TRSM < GEMM`, then smallest column offset) matches `Par::Seq` deterministically,
    // while blocking panel `s + 1` promotion and all steps `>= s + 1`.
    let cutoff = if key.1 == 0 {
        key.0
    } else {
        key.0.saturating_add(1)
    };
    min_fail_step.fetch_min(cutoff, Ordering::AcqRel);
    let mut guard = failure.lock().unwrap_or_else(|e| e.into_inner());
    if guard.as_ref().is_none_or(|(prev, _)| key < *prev) {
        *guard = Some((key, err));
    }
}

/// Asynchronous multi-panel look-ahead slab DAG with deferred left-panel swaps.
///
/// Each disjoint column slab advances through ready panel steps in strictly increasing
/// order while resident in L2 cache, applying panel row swaps locally before `TRSM` + `GEMM`.
/// Factored panels freeze into `OnceLock` immediately without waiting for global barriers;
/// left `L` columns receive subsequent row swaps once in an L1d-resident parallel pass at the end.
pub(super) fn factor_col_major_dag<const VERIFY: bool>(
    mut a: MatMut<'_, f64>,
    row_perm: &mut [usize],
    nb: usize,
    workers: usize,
    par: Par,
    ws: &mut Workspace,
) -> Result<f64> {
    let n = a.nrows();
    let total_panels = n.div_ceil(nb);
    let first_rem_panels = total_panels;
    let max_slab_width = if first_rem_panels <= MAX_DAG_SLABS {
        nb
    } else {
        let active = MAX_DAG_SLABS / 2;
        let tail_cols = n - active * nb;
        let tail_slabs = MAX_DAG_SLABS - active;
        tail_cols
            .div_ceil(tail_slabs)
            .next_multiple_of(SLAB_TILE)
            .max(nb)
    };
    let overflow = || Error::AllocationFailed {
        bytes: usize::MAX,
        align: 64,
    };
    let panel_scratch = if nb > LU_NB {
        column_bytes(n - LU_NB, nb - LU_NB, LU_NB)?
    } else {
        0
    };
    let per_worker = column_bytes(n - nb, max_slab_width, nb)?.max(panel_scratch);
    let panels_bytes = Workspace::bytes_for::<usize>(total_panels + 1)?;
    let meta_bytes = Workspace::bytes_for::<usize>(n)?
        .checked_add(Workspace::bytes_for::<usize>(2 * n)?)
        .and_then(|b| b.checked_add(panels_bytes))
        .ok_or_else(overflow)?;
    let worker_bytes = per_worker.checked_mul(workers).ok_or_else(overflow)?;
    let total_bytes = meta_bytes.checked_add(worker_bytes).ok_or_else(overflow)?;

    let frame = ws.try_scope(total_bytes)?;
    let (all_pivots, frame) = frame.try_alloc::<usize>(n)?;
    let (swaps_flat, frame) = frame.try_alloc::<usize>(2 * n)?;
    let (panel_swap_start, mut frame) = frame.try_alloc::<usize>(total_panels + 1)?;

    par.with_batch(|batch| {
        batch.run(|_| {
            let mut win_k = 0_usize;
            while win_k < n {
                let rem_n = n - win_k;
                let rem_panels = rem_n.div_ceil(nb);
                if rem_panels == 1 {
                    let kb = rem_n;
                    let pivots = factor_outer_panel::<VERIFY>(
                        a.reborrow_mut().submatrix_mut(win_k, win_k, kb, kb)?,
                        win_k,
                        frame.reborrow(),
                    )?;
                    if !VERIFY {
                        all_pivots[win_k..win_k + kb].copy_from_slice(&pivots[..kb]);
                    }
                    break;
                }

                let (active_panels, num_slabs) = if rem_panels <= MAX_DAG_SLABS {
                    (rem_panels, rem_panels)
                } else {
                    (MAX_DAG_SLABS / 2, MAX_DAG_SLABS)
                };

                let active_cols = rem_n.min(active_panels * nb);
                let mut piv_rest = &mut all_pivots[win_k..win_k + active_cols];

                let sub = a.reborrow_mut().subcols_mut(win_k, rem_n)?;
                let kb0 = nb.min(rem_n);
                let (mut col0, mut rest_cols) = sub.split_at_col_mut(kb0)?;
                let (piv0_dst, next_piv) = piv_rest.split_at_mut(kb0);
                piv_rest = next_piv;
                let pivots0 = factor_outer_panel::<VERIFY>(
                    col0.reborrow_mut().subrows_mut(win_k, rem_n)?,
                    win_k,
                    frame.reborrow(),
                )?;
                let has_swaps0 = !VERIFY
                    && pivots0[..kb0]
                        .iter()
                        .enumerate()
                        .any(|(j, &r)| win_k + j != r);
                if !VERIFY {
                    piv0_dst.copy_from_slice(&pivots0[..kb0]);
                }

                let published: [OnceLock<PublishedLuPanel<'_>>; MAX_DAG_SLABS] =
                    std::array::from_fn(|_| OnceLock::new());
                let _ = published[0].set(PublishedLuPanel {
                    mat: col0,
                    pivots: &*piv0_dst,
                    kb: kb0,
                    has_swaps: has_swaps0,
                });

                let slabs: [LuDagSlab<'_>; MAX_DAG_SLABS] =
                    std::array::from_fn(|_| Mutex::new(None));
                let slab_step: [AtomicUsize; MAX_DAG_SLABS] =
                    std::array::from_fn(|_| AtomicUsize::new(usize::MAX));

                let tail_slabs = num_slabs - active_panels;
                let tail_total_cols = if tail_slabs > 0 {
                    rem_n - active_panels * nb
                } else {
                    0
                };
                let mut col_cursor = win_k + kb0;
                for idx in 1..num_slabs {
                    let rem_cols = rest_cols.ncols();
                    let width = if idx < active_panels {
                        if idx + 1 == rem_panels { rem_cols } else { nb }
                    } else {
                        let t_idx = idx - active_panels;
                        if t_idx + 1 == tail_slabs {
                            rem_cols
                        } else {
                            let tiles = tail_total_cols / SLAB_TILE;
                            (tiles / tail_slabs + usize::from(t_idx < tiles % tail_slabs))
                                * SLAB_TILE
                        }
                    };
                    let (part, next_rest) = rest_cols.split_at_col_mut(width)?;
                    rest_cols = next_rest;
                    let piv_slot = if idx < active_panels {
                        let (dst, rest_p) = piv_rest.split_at_mut(width);
                        piv_rest = rest_p;
                        Some(dst)
                    } else {
                        None
                    };
                    *slabs[idx].lock().unwrap_or_else(|e| e.into_inner()) =
                        Some((0, col_cursor, part, piv_slot));
                    slab_step[idx].store(0, Ordering::Relaxed);
                    col_cursor += width;
                }

                let mut w_frames: [Mutex<Option<WorkspaceFrame<'_>>>; MAX_DAG_WORKERS] =
                    std::array::from_fn(|_| Mutex::new(None));
                let active_workers = workers.min(num_slabs - 1).max(1);
                let mut frame_iter = frame.reborrow();
                for slot in &mut w_frames[..active_workers] {
                    let (mem, tail_frame) = frame_iter.try_split_bytes(per_worker)?;
                    frame_iter = tail_frame;
                    *slot.get_mut().unwrap_or_else(|e| e.into_inner()) = Some(mem);
                }

                let ready_count = AtomicUsize::new(1);
                let in_flight = AtomicUsize::new(0);
                let remaining_slabs = AtomicUsize::new(num_slabs - 1);
                let live_workers = AtomicUsize::new(active_workers);
                let min_fail_step = AtomicUsize::new(usize::MAX);
                let failure: LuFailureSlot = Mutex::new(None);
                let crit_busy = AtomicBool::new(false);
                let signal = DagSignal::new();
                let tracker = ThroughputTracker::new();

                execute_chunks(par, active_workers, 1, |w_idx, _| {
                    let Some(mut mem) = w_frames[w_idx]
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .take()
                    else {
                        return;
                    };

                    let mut backoff = DagBackoff::new();
                    let mut my_units = 0_usize;
                    loop {
                        let seen_epoch = signal.epoch();
                        let ready = ready_count.load(Ordering::Acquire);
                        let fail = min_fail_step.load(Ordering::Acquire);
                        let eff = ready.min(fail);

                        // Select the earliest runnable slab >= 1 on fast peers so imminent
                        // critical-path panels (`c == ready`, `ready + 1`, ...) stay caught up;
                        // steer trailing peers onto off-critical-path bulk slabs first.
                        let mut claimed = None;
                        let try_claim = |c: usize| {
                            let target_eff = eff.min(c);
                            if slab_step[c].load(Ordering::Acquire) >= target_eff {
                                return None;
                            }
                            let mut guard = slabs[c].lock().unwrap_or_else(|e| e.into_inner());
                            if let Some((s, col_off, mat, piv_slot)) = guard.take() {
                                if s < target_eff {
                                    in_flight.fetch_add(1, Ordering::AcqRel);
                                    if c == ready {
                                        crit_busy.store(true, Ordering::Release);
                                    }
                                    return Some((c, s, col_off, mat, piv_slot));
                                }
                                *guard = Some((s, col_off, mat, piv_slot));
                            }
                            None
                        };
                        if tracker.is_trailing_peer(my_units, 2 * nb) {
                            let split = ready.min(num_slabs - 1);
                            for c in ((split + 1)..num_slabs).rev().chain(1..=split) {
                                if let Some(item) = try_claim(c) {
                                    claimed = Some(item);
                                    break;
                                }
                            }
                        } else {
                            for c in 1..num_slabs {
                                if let Some(item) = try_claim(c) {
                                    claimed = Some(item);
                                    break;
                                }
                            }
                        }

                        let Some((c, mut s, col_off, mut col_mat, piv_slot)) = claimed else {
                            let rem = remaining_slabs.load(Ordering::Acquire);
                            if rem == 0 {
                                break;
                            }
                            let cur_live = live_workers.load(Ordering::Acquire);
                            if cur_live > rem
                                && live_workers
                                    .compare_exchange(
                                        cur_live,
                                        cur_live - 1,
                                        Ordering::AcqRel,
                                        Ordering::Relaxed,
                                    )
                                    .is_ok()
                            {
                                break;
                            }
                            if in_flight.load(Ordering::Acquire) == 0 {
                                let r2 = ready_count.load(Ordering::Acquire);
                                let f2 = min_fail_step.load(Ordering::Acquire);
                                let eff2 = r2.min(f2);
                                let all_quiescent = (1..num_slabs)
                                    .all(|c| slab_step[c].load(Ordering::Acquire) >= eff2.min(c));
                                if all_quiescent && in_flight.load(Ordering::Acquire) == 0 {
                                    break;
                                }
                            }
                            backoff.snooze(&signal, || signal.epoch() != seen_epoch);
                            continue;
                        };
                        backoff.reset();

                        // Fuse up to 4 ready steps while `col_mat` stays hot in L2 cache,
                        // yielding early on bulk slabs only if the critical-path panel is waiting.
                        let mut steps_done = 0_usize;
                        let mut slab_failed = false;
                        loop {
                            let cur_ready = ready_count.load(Ordering::Acquire);
                            let cur_fail = min_fail_step.load(Ordering::Acquire);
                            let limit = cur_ready.min(cur_fail).min(c);
                            if s >= limit {
                                break;
                            }
                            if c > cur_ready
                                && steps_done >= 1
                                && cur_ready < active_panels
                                && cur_ready < cur_fail
                                && !crit_busy.load(Ordering::Acquire)
                                && slab_step[cur_ready].load(Ordering::Acquire) < cur_ready
                            {
                                break;
                            }

                            let Some(panel_s) = published[s].get() else {
                                break;
                            };
                            let k_s = win_k + s * nb;
                            let kb_s = panel_s.kb;
                            let rem_s = n - (k_s + kb_s);
                            if panel_s.has_swaps
                                && let Err(e) = apply_panel_swaps_to_slab(
                                    &mut col_mat,
                                    k_s,
                                    &panel_s.pivots[..kb_s],
                                )
                            {
                                record_lu_failure(
                                    &failure,
                                    &min_fail_step,
                                    (s, 1, col_off - (k_s + kb_s)),
                                    e,
                                );
                                slab_failed = true;
                                break;
                            }
                            let res = panel_s
                                .mat
                                .as_ref()
                                .subrows(k_s, n - k_s)
                                .map_err(|e| (1_u8, e))
                                .and_then(|left| {
                                    col_mat
                                        .reborrow_mut()
                                        .subrows_mut(k_s, n - k_s)
                                        .map_err(|e| (1_u8, e))
                                        .and_then(|tgt| {
                                            update_columns_staged(left, tgt, mem.reborrow())
                                        })
                                });
                            if let Err((stage, mut err)) = res {
                                let rel_col = col_off - (k_s + kb_s);
                                if let Error::NonFiniteInput { index, .. } = &mut err {
                                    *index += rel_col * rem_s;
                                }
                                record_lu_failure(
                                    &failure,
                                    &min_fail_step,
                                    (s, stage, rel_col),
                                    err,
                                );
                                slab_failed = true;
                                break;
                            }
                            tracker.record(&mut my_units, col_mat.ncols());
                            s += 1;
                            steps_done += 1;
                            if c > cur_ready + 2 && steps_done >= 4 {
                                break;
                            }
                        }

                        if slab_failed {
                            if c == ready_count.load(Ordering::Acquire) {
                                crit_busy.store(false, Ordering::Release);
                            }
                            slab_step[c].store(usize::MAX, Ordering::Release);
                            remaining_slabs.fetch_sub(1, Ordering::AcqRel);
                            in_flight.fetch_sub(1, Ordering::AcqRel);
                            signal.notify_all();
                            continue;
                        }

                        // Zero-handoff promotion: if `c` has completed `0..c` and is an active
                        // panel (`c < active_panels`), factor and publish it immediately in L2!
                        if c < active_panels && s == c && c < min_fail_step.load(Ordering::Acquire)
                        {
                            let k_c = win_k + c * nb;
                            let kb_c = col_mat.ncols();
                            let fac = col_mat.reborrow_mut().subrows_mut(k_c, n - k_c).and_then(
                                |sub_c| factor_outer_panel::<VERIFY>(sub_c, k_c, mem.reborrow()),
                            );
                            match fac {
                                Ok(pivs) => {
                                    let Some(piv_dst) = piv_slot else {
                                        slab_step[c].store(usize::MAX, Ordering::Release);
                                        crit_busy.store(false, Ordering::Release);
                                        record_lu_failure(
                                            &failure,
                                            &min_fail_step,
                                            (c, 0, 0),
                                            column_error(),
                                        );
                                        remaining_slabs.fetch_sub(1, Ordering::AcqRel);
                                        in_flight.fetch_sub(1, Ordering::AcqRel);
                                        signal.notify_all();
                                        continue;
                                    };
                                    let swaps = !VERIFY
                                        && pivs[..kb_c]
                                            .iter()
                                            .enumerate()
                                            .any(|(j, &r)| k_c + j != r);
                                    if !VERIFY {
                                        piv_dst.copy_from_slice(&pivs[..kb_c]);
                                    }
                                    let _ = published[c].set(PublishedLuPanel {
                                        mat: col_mat,
                                        pivots: &*piv_dst,
                                        kb: kb_c,
                                        has_swaps: swaps,
                                    });
                                    slab_step[c].store(usize::MAX, Ordering::Release);
                                    crit_busy.store(false, Ordering::Release);
                                    ready_count.store(c + 1, Ordering::Release);
                                }
                                Err(err) => {
                                    slab_step[c].store(usize::MAX, Ordering::Release);
                                    crit_busy.store(false, Ordering::Release);
                                    record_lu_failure(&failure, &min_fail_step, (c, 0, 0), err);
                                }
                            }
                            remaining_slabs.fetch_sub(1, Ordering::AcqRel);
                            in_flight.fetch_sub(1, Ordering::AcqRel);
                            signal.notify_all();
                        } else if c >= active_panels && s >= active_panels {
                            slab_step[c].store(usize::MAX, Ordering::Release);
                            remaining_slabs.fetch_sub(1, Ordering::AcqRel);
                            in_flight.fetch_sub(1, Ordering::AcqRel);
                            signal.notify_all();
                        } else {
                            let mut guard = slabs[c].lock().unwrap_or_else(|e| e.into_inner());
                            slab_step[c].store(s, Ordering::Release);
                            *guard = Some((s, col_off, col_mat, piv_slot));
                            if c == ready_count.load(Ordering::Acquire) {
                                crit_busy.store(false, Ordering::Release);
                            }
                            drop(guard);
                            in_flight.fetch_sub(1, Ordering::AcqRel);
                            signal.notify_all();
                        }
                    }
                });

                if let Some((_, err)) = failure.into_inner().unwrap_or_else(|e| e.into_inner()) {
                    return Err(err);
                }

                win_k += active_panels * nb;
            }

            if VERIFY {
                return Ok(1.0);
            }

            // Build `row_perm`, `parity_sign`, and compact non-trivial swap table.
            let mut swap_count = 0_usize;
            panel_swap_start[0] = 0;
            for (col, &row) in all_pivots.iter().enumerate() {
                if col != row {
                    row_perm.swap(col, row);
                    swaps_flat[2 * swap_count] = col;
                    swaps_flat[2 * swap_count + 1] = row;
                    swap_count += 1;
                }
                if (col + 1).is_multiple_of(nb) {
                    panel_swap_start[(col + 1) / nb] = swap_count;
                }
            }
            panel_swap_start[total_panels] = swap_count;
            let parity_sign = if swap_count.is_multiple_of(2) {
                1.0
            } else {
                -1.0
            };

            // Back-permute left `L` panels (`0 .. total_panels - 1`) in L1d cache.
            if swap_count > 0 && total_panels > 1 {
                let left_panels = total_panels - 1;
                let left_cols = left_panels * nb;
                if workers <= 1 || left_cols.saturating_mul(swap_count) < 131_072 {
                    for panel_id in 0..left_panels {
                        let s_begin = panel_swap_start[panel_id + 1];
                        if s_begin >= swap_count {
                            break;
                        }
                        let active_swaps = &swaps_flat[2 * s_begin..2 * swap_count];
                        let col_base = panel_id * nb;
                        for c in col_base..col_base + nb {
                            let col = a.col_slice_mut(0, c, n).ok_or_else(column_error)?;
                            for &[r1, r2] in active_swaps.as_chunks::<2>().0 {
                                col.swap(r1, r2);
                            }
                        }
                    }
                } else {
                    let mut left_view = a.subcols_mut(0, left_cols)?;
                    let mut p_idx = 0_usize;
                    while p_idx < left_panels {
                        let batch_len = (left_panels - p_idx).min(MAX_DAG_SLABS);
                        let p_slots: [LeftPanelSlot<'_>; MAX_DAG_SLABS] =
                            std::array::from_fn(|_| Mutex::new(None));
                        for (local_i, slot) in p_slots.iter().enumerate().take(batch_len) {
                            let (part, next_left) = left_view.split_at_col_mut(nb)?;
                            left_view = next_left;
                            *slot.lock().unwrap_or_else(|e| e.into_inner()) =
                                Some((p_idx + local_i, part));
                        }
                        let cursor = AtomicUsize::new(0);
                        let bp_workers = workers.min(batch_len).max(1);
                        let bp_err = Mutex::new(Ok(()));
                        execute_chunks(par, bp_workers, 1, |_, _| {
                            loop {
                                let i = cursor.fetch_add(1, Ordering::Relaxed);
                                if i >= batch_len {
                                    break;
                                }
                                let Some((panel_id, mut p_mat)) =
                                    p_slots[i].lock().unwrap_or_else(|e| e.into_inner()).take()
                                else {
                                    continue;
                                };
                                let s_begin = panel_swap_start[panel_id + 1];
                                if s_begin >= swap_count {
                                    continue;
                                }
                                let active_swaps = &swaps_flat[2 * s_begin..2 * swap_count];
                                for c in 0..nb {
                                    let Some(col) = p_mat.col_slice_mut(0, c, n) else {
                                        *bp_err.lock().unwrap_or_else(|e| e.into_inner()) =
                                            Err(column_error());
                                        return;
                                    };
                                    for &[r1, r2] in active_swaps.as_chunks::<2>().0 {
                                        col.swap(r1, r2);
                                    }
                                }
                            }
                        });
                        bp_err.into_inner().unwrap_or_else(|e| e.into_inner())?;
                        p_idx += batch_len;
                    }
                }
            }

            Ok(parity_sign)
        })
    })
}

/// Single-step column-major slab update used when `update_trailing` is invoked directly
/// on short problems or single-step tests.
fn update_column_major<const VERIFY: bool>(
    a: MatMut<'_, f64>,
    kb: usize,
    offset: usize,
    par: Par,
    ws: &mut Workspace,
) -> Result<Option<PanelPivots>> {
    let rem = a.nrows() - kb;
    let work = rem.saturating_mul(rem).saturating_mul(kb);
    let workers = pool_parallelism(par)
        .min(rem / SLAB_TILE)
        .min(work / MIN_SLAB_WORK)
        .max(1);
    let slabs = if workers == 1 {
        1
    } else {
        rem.div_ceil(2 * SLAB_TILE).clamp(workers, MAX_DAG_WORKERS)
    };
    let max_width = if workers == 1 {
        rem
    } else {
        rem.div_ceil(slabs).next_multiple_of(SLAB_TILE)
    };
    let overflow = || Error::AllocationFailed {
        bytes: usize::MAX,
        align: 64,
    };
    let per = column_bytes(rem, max_width, kb)?;
    let mut frame = ws.try_scope(per.checked_mul(workers).ok_or_else(overflow)?)?;
    let (left, mut right) = a.split_at_col_mut(kb)?;
    let l = left.as_ref();
    if workers == 1 {
        return update_columns(l, right, frame).map(|()| None);
    }
    let mut buffers: [Mutex<Option<_>>; MAX_DAG_WORKERS] =
        [const { Mutex::new(None) }; MAX_DAG_WORKERS];
    for cell in &mut buffers[..workers] {
        let (memory, rest) = frame.try_split_bytes(per)?;
        *cell.get_mut().unwrap_or_else(|e| e.into_inner()) = Some(memory);
        frame = rest;
    }
    let mut jobs: [Mutex<Option<_>>; MAX_DAG_WORKERS] =
        [const { Mutex::new(None) }; MAX_DAG_WORKERS];
    for (i, slot) in jobs[..slabs].iter_mut().enumerate() {
        let cols = right.ncols();
        let width = if i + 1 == slabs {
            cols
        } else {
            let tiles = rem / SLAB_TILE;
            (tiles / slabs + usize::from(i < tiles % slabs)) * SLAB_TILE
        };
        let (target, other) = right.split_at_col_mut(width)?;
        *slot.get_mut().unwrap_or_else(|e| e.into_inner()) = Some((rem - cols, target));
        right = other;
    }
    let failure = Mutex::new(None);
    let cursor = AtomicUsize::new(0);
    execute_chunks(par, workers, 1, |start, _| {
        let Some(mut memory) = buffers[start]
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take()
        else {
            return;
        };
        while let Some(slot) = jobs[..slabs].get(cursor.fetch_add(1, Ordering::Relaxed)) {
            let item = slot.lock().unwrap_or_else(|e| e.into_inner()).take();
            let Some((col, mut target)) = item else {
                continue;
            };
            if let Err((stage, mut error)) =
                update_columns_staged(l, target.reborrow_mut(), memory.reborrow())
            {
                if let Error::NonFiniteInput { index, .. } = &mut error {
                    *index += col * rem;
                }
                let priority = (stage, col);
                let mut first = failure.lock().unwrap_or_else(|e| e.into_inner());
                if first.as_ref().is_none_or(|(key, _)| priority < *key) {
                    *first = Some((priority, error));
                }
            }
        }
    });
    let _ = offset;
    match failure.into_inner().unwrap_or_else(|e| e.into_inner()) {
        Some((_, e)) => Err(e),
        None => Ok(None),
    }
}

pub(super) fn update_trailing<const VERIFY: bool>(
    a: MatMut<'_, f64>,
    kb: usize,
    offset: usize,
    par: Par,
    ws: &mut Workspace,
) -> Result<Option<PanelPivots>> {
    let rem = a.nrows() - kb;
    if a.is_col_major() {
        return update_column_major::<VERIFY>(a, kb, offset, par, ws);
    }
    let len = rem.checked_mul(kb * 2).ok_or(Error::AllocationFailed {
        bytes: usize::MAX,
        align: 64,
    })?;
    // Small tails need no workspace beyond GEMM's own scratch.
    if rem <= LU_NB {
        let mut tile = [0.0; 2 * LU_NB * LU_NB];
        return update_panel(a, kb, &mut tile[..len], |out, left, right| {
            gemm_into(1.0, out, -1.0, left, right, Par::Seq, ws)
        })
        .map(|()| None);
    }
    let bytes = Workspace::bytes_for::<f64>(len)?
        .checked_add(gemm_workspace_bytes(rem, rem, kb, par)?)
        .ok_or(Error::AllocationFailed {
            bytes: usize::MAX,
            align: 64,
        })?;
    let (buf, frame) = ws.try_scope(bytes)?.try_alloc::<f64>(len)?;
    update_panel(a, kb, buf, |out, left, right| {
        gemm_into_with_frame(1.0, out, -1.0, left, right, par, frame)
    })
    .map(|()| None)
}

// Keep a multiple of eight columns active, so both the triangular solve
// and the fused strip update use full tiles inside each complete panel.
const GROUP: usize = 16;

/// Return the group width and whether two pivots can share a sweep.
/// Grouping and paired pivots can delay the detection of a non-finite U
/// entry. Each pivot can at most double any magnitude since |L[i,j]| <= 1.
/// Retain the original dynamic schedule unless that growth is safe.
/// A verified trial can always retry in the original order on failure.
#[inline(always)]
pub(super) fn panel_width<const VERIFY: bool>(a: MatRef<'_, f64>) -> (usize, bool) {
    const BOUND: f64 = f64::from_bits(f64::MAX.to_bits() - ((LU_NB as u64) << 52));
    let kb = a.ncols();
    let grouped = kb > GROUP && a.nrows() >= 64;
    if VERIFY {
        let col_major = a.try_strided_col_major().is_some();
        return (if grouped && col_major { GROUP } else { kb }, true);
    }
    if !grouped && kb <= 8 {
        return (kb, false);
    }
    let bounded = |x: &[f64]| x.iter().fold(true, |ok, v| ok & (v.abs() <= BOUND));
    let safe = if let Some(data) = a.try_as_col_major_slice() {
        bounded(data)
    } else if let Some((data, ld)) = a.try_strided_col_major() {
        (0..kb).all(|c| bounded(&data[c * ld..][..a.nrows()]))
    } else {
        false
    };
    (if grouped && safe { GROUP } else { kb }, safe)
}

/// Apply a group of pivots to all remaining columns of the panel.
/// Each of these columns has already undergone the same swaps as L.
pub(super) fn update_group(l: MatRef<'_, f64>, right: MatMut<'_, f64>) -> Result<()> {
    with_fma(
        #[inline(always)]
        || update_group_inner(l, right),
    )
}

#[inline(always)]
fn update_group_inner(l: MatRef<'_, f64>, mut right: MatMut<'_, f64>) -> Result<()> {
    debug_assert_eq!(l.ncols(), GROUP);
    let height = l.nrows();
    let width = right.ncols();
    let l11 = l.subrows(0, GROUP)?;
    let l21 = l.subrows(GROUP, height - GROUP)?;
    let mut temp = [0.0; GROUP * LU_NB];
    let u = &mut temp[..GROUP * width];
    // A one-column right-hand side would use the GEMV row-dot kernel.
    // A zero coefficient can also change a zero's sign when staging
    // across rows. In either case retain the original columnwise AXPYs.
    let staged = if width > 1 {
        solve_panel_rows::<true>(l11, right.as_ref().subrows(0, GROUP)?, u)?;
        u.iter().fold(true, |ok, x| ok & (*x != 0.0))
    } else {
        false
    };
    let mut first = 0;
    if staged {
        let stride = l21.col_stride();
        let data = l21.as_storage_slice();
        let columns: [&[f64]; GROUP] =
            core::array::from_fn(|p| &data[p * stride..p * stride + l21.nrows()]);
        let col_chunks: [&[[f64; 8]]; GROUP] = columns.map(|col| col.as_chunks::<8>().0);
        let tile_blocks = l21.nrows() / 8;
        while first + 4 <= width {
            let strips = right
                .col_slices_4_mut(0, first, height)
                .ok_or_else(column_error)?;
            let mut coefficients = [[0.0; 4]; GROUP];
            let parts = strips.map(|col| col.split_at_mut(GROUP));
            for (p, line) in coefficients.iter_mut().enumerate() {
                for (c, slot) in line.iter_mut().enumerate() {
                    let value = u[p * width + first + c];
                    parts[c].0[p] = value;
                    *slot = -value;
                }
            }
            let tails = parts.map(|(_, tail)| tail.as_chunks_mut::<8>());
            for i in 0..tile_blocks {
                let mut tile: Tile = core::array::from_fn(|c| tails[c].0[i]);
                for p in 0..GROUP {
                    update_tile(&mut tile, &coefficients[p], &col_chunks[p][i]);
                }
                for c in 0..4 {
                    tails[c].0[i] = tile[c];
                }
            }
            let offset = tile_blocks * 8;
            for (c, (_, tail)) in tails.into_iter().enumerate() {
                for (i, yi) in tail.iter_mut().enumerate() {
                    for p in 0..GROUP {
                        *yi = coefficients[p][c].mul_add(columns[p][offset + i], *yi);
                    }
                }
            }
            first += 4;
        }
    }
    for j in first..width {
        let target = right.col_slice_mut(0, j, height).ok_or_else(column_error)?;
        let (head, tail) = target.split_at_mut(GROUP);
        if staged {
            for (item, row) in head.iter_mut().zip(u.chunks_exact(width)) {
                *item = row[j];
            }
        } else {
            trsv_unit_lower_in_place(l11, head)?;
        }
        gemv_panel_into(1.0, tail, -1.0, l21, head)?;
    }
    Ok(())
}

/// Blocked 4-column, 8-row dual-vector triangular solve ($L y = P b$, $U x = y$) on column-major
/// packed `L\U` storage, preserving `0`-ULP parity with `trsv_unit_lower_in_place` + `trsv_upper_in_place`.
pub(super) fn solve_lu_col_major(
    data: &[f64],
    ld: usize,
    n: usize,
    check_pivots: bool,
    out: &mut [f64],
) -> Result<()> {
    if check_pivots {
        for i in 0..n {
            let diag = data[i * ld + i];
            if !diag.is_finite() || diag == 0.0 {
                return Err(Error::SingularMatrix {
                    detail: format!("trsv_upper: zero or non-finite pivot {diag} at index {i}"),
                });
            }
        }
    }
    with_fma(
        #[inline(always)]
        || {
            // 1. Unit-lower forward substitution: L y = P b
            let mut base = 0_usize;
            while base + 4 <= n {
                let cols: [&[f64]; 4] = core::array::from_fn(|k| &data[(base + k) * ld..][..n]);
                let mut coeff = [0.0_f64; 4];
                for k in 0..4 {
                    let j = base + k;
                    let mut v = out[j];
                    for p in 0..k {
                        let c = coeff[p];
                        if c != 0.0 {
                            v = c.mul_add(cols[p][j], v);
                        }
                    }
                    out[j] = v;
                    coeff[k] = -v;
                }
                let tail_start = base + 4;
                let out_tail = &mut out[tail_start..n];
                let [c0, c1, c2, c3] = cols.map(|col| &col[tail_start..]);
                if coeff.iter().all(|&c| c != 0.0) {
                    let [k0, k1, k2, k3] = coeff;
                    let (out_b, out_r) = out_tail.as_chunks_mut::<8>();
                    let (c0_b, c0_r) = c0.as_chunks::<8>();
                    let (c1_b, c1_r) = c1.as_chunks::<8>();
                    let (c2_b, c2_r) = c2.as_chunks::<8>();
                    let (c3_b, c3_r) = c3.as_chunks::<8>();
                    for ((((y, b0), b1), b2), b3) in
                        out_b.iter_mut().zip(c0_b).zip(c1_b).zip(c2_b).zip(c3_b)
                    {
                        let mut acc = *y;
                        for lane in 0..8 {
                            acc[lane] = k0.mul_add(b0[lane], acc[lane]);
                        }
                        for lane in 0..8 {
                            acc[lane] = k1.mul_add(b1[lane], acc[lane]);
                        }
                        for lane in 0..8 {
                            acc[lane] = k2.mul_add(b2[lane], acc[lane]);
                        }
                        for lane in 0..8 {
                            acc[lane] = k3.mul_add(b3[lane], acc[lane]);
                        }
                        *y = acc;
                    }
                    for ((((y, &v0), &v1), &v2), &v3) in
                        out_r.iter_mut().zip(c0_r).zip(c1_r).zip(c2_r).zip(c3_r)
                    {
                        let v = k0.mul_add(v0, *y);
                        let v = k1.mul_add(v1, v);
                        let v = k2.mul_add(v2, v);
                        *y = k3.mul_add(v3, v);
                    }
                } else {
                    for (cp, col) in coeff.into_iter().zip([c0, c1, c2, c3]) {
                        if cp != 0.0 {
                            for (y_val, &lv) in out_tail.iter_mut().zip(col) {
                                *y_val = cp.mul_add(lv, *y_val);
                            }
                        }
                    }
                }
                base = tail_start;
            }
            for j in base..n {
                let col = &data[j * ld..][..n];
                let x = -out[j];
                if x != 0.0 {
                    for r in (j + 1)..n {
                        out[r] = x.mul_add(col[r], out[r]);
                    }
                }
            }

            // 2. Upper backward substitution: U x = y
            let mut block_end = n;
            while block_end >= 4 {
                let block_start = block_end - 4;
                let cols: [&[f64]; 4] =
                    core::array::from_fn(|k| &data[(block_end - 1 - k) * ld..][..block_end]);
                let mut coeff = [0.0_f64; 4];
                for k in 0..4 {
                    let j = block_end - 1 - k;
                    let mut v = out[j];
                    for p in 0..k {
                        let c = coeff[p];
                        if c != 0.0 {
                            v = c.mul_add(cols[p][j], v);
                        }
                    }
                    v /= cols[k][j];
                    out[j] = v;
                    coeff[k] = -v;
                }
                let out_head = &mut out[..block_start];
                let [c0, c1, c2, c3] = cols.map(|col| &col[..block_start]);
                if coeff.iter().all(|&c| c != 0.0) {
                    let [k0, k1, k2, k3] = coeff;
                    let (out_b, out_r) = out_head.as_chunks_mut::<8>();
                    let (c0_b, c0_r) = c0.as_chunks::<8>();
                    let (c1_b, c1_r) = c1.as_chunks::<8>();
                    let (c2_b, c2_r) = c2.as_chunks::<8>();
                    let (c3_b, c3_r) = c3.as_chunks::<8>();
                    for ((((y, b0), b1), b2), b3) in
                        out_b.iter_mut().zip(c0_b).zip(c1_b).zip(c2_b).zip(c3_b)
                    {
                        let mut acc = *y;
                        for lane in 0..8 {
                            acc[lane] = k0.mul_add(b0[lane], acc[lane]);
                        }
                        for lane in 0..8 {
                            acc[lane] = k1.mul_add(b1[lane], acc[lane]);
                        }
                        for lane in 0..8 {
                            acc[lane] = k2.mul_add(b2[lane], acc[lane]);
                        }
                        for lane in 0..8 {
                            acc[lane] = k3.mul_add(b3[lane], acc[lane]);
                        }
                        *y = acc;
                    }
                    for ((((y, &v0), &v1), &v2), &v3) in
                        out_r.iter_mut().zip(c0_r).zip(c1_r).zip(c2_r).zip(c3_r)
                    {
                        let v = k0.mul_add(v0, *y);
                        let v = k1.mul_add(v1, v);
                        let v = k2.mul_add(v2, v);
                        *y = k3.mul_add(v3, v);
                    }
                } else {
                    for (cp, col) in coeff.into_iter().zip([c0, c1, c2, c3]) {
                        if cp != 0.0 {
                            for (y_val, &uv) in out_head.iter_mut().zip(col) {
                                *y_val = cp.mul_add(uv, *y_val);
                            }
                        }
                    }
                }
                block_end = block_start;
            }
            for j in (0..block_end).rev() {
                let col = &data[j * ld..][..j + 1];
                out[j] /= col[j];
                let x = -out[j];
                if x != 0.0 {
                    for r in 0..j {
                        out[r] = x.mul_add(col[r], out[r]);
                    }
                }
            }
        },
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{LU_NB, MAX_LU_NB, dag_workers};
    use linearspan_core::Par;

    #[test]
    fn lu_dag_workers_is_smoothly_monotone_without_cliffs() {
        for nb in [LU_NB, MAX_LU_NB] {
            for par in [Par::Seq, Par::Threads(2), Par::Threads(4), Par::Threads(8)] {
                let mut prev = 1_usize;
                for n in 1..=2048_usize {
                    let cur = dag_workers(n, nb, par);
                    assert!(
                        cur >= prev && cur - prev <= 1,
                        "LU dag_workers(nb={nb}) jump for {par:?} at n={n}: {prev} -> {cur}"
                    );
                    prev = cur;
                }
            }
        }
    }
}
