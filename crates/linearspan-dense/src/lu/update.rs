//! Contiguous triangular solves and trailing updates for blocked partial-pivoting LU.
use std::sync::{
    Mutex,
    atomic::{AtomicUsize, Ordering},
};

use super::{LU_NB, PanelPivots, column_error, factor_panel};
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
    // On a fringe or with a zero multiplier, keep the GEMV path:
    // skipping zero coefficients is significant for signed zeros.
    if kb.is_multiple_of(4) && rem.is_multiple_of(8) && nonzero_multipliers(a, kb) {
        solve_tiles::<FUSED_FIRST>(a, kb, rem, u);
    } else {
        let mut coeffs = [0.0; LU_NB];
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
    if !u.iter().fold(true, |ok, v| ok & v.is_finite()) {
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
    let mut coeffs = [[0.0; 4]; LU_NB];
    for first in (0..kb).step_by(4) {
        let (prior, rows) = u.split_at_mut(first * width);
        let rows = &mut rows[..4 * width];
        for (p, line) in coeffs[..first + 4].iter_mut().enumerate() {
            for (r, slot) in line.iter_mut().enumerate() {
                *slot = -left[(first + r, p)];
            }
        }
        for j in (0..width).step_by(8) {
            let mut tile: Tile =
                core::array::from_fn(|r| rows[r * width + j..].as_chunks::<8>().0[0]);
            for (co, src) in coeffs.iter().zip(prior.chunks_exact(width)) {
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
fn update_columns(
    left: MatRef<'_, f64>,
    mut target: MatMut<'_, f64>,
    frame: WorkspaceFrame<'_>,
) -> Result<()> {
    let kb = left.ncols();
    let rem = left.nrows() - kb;
    let width = target.ncols();
    let (u, pack) = frame.try_alloc::<f64>(kb * width)?;
    solve_panel_rows::<false>(left, target.as_ref().subrows(0, kb)?, u)?;
    let u12 = MatRef::from_row_major_slice(u, kb, width)?;
    transpose_tile_col_to_row(
        u12.transpose(),
        target.reborrow_mut().subrows_mut(0, kb)?.transpose_mut(),
    )?;
    let l21 = left.subrows(kb, rem)?;
    gemm_into_with_frame(
        1.0,
        target.subrows_mut(kb, rem)?,
        -1.0,
        l21,
        u12,
        Par::Seq,
        pack,
    )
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
    first: usize,
    end: usize,
    ws: &mut Workspace,
) -> Result<()> {
    let height = a.nrows() - k;
    let width = end - first;
    let (left, right) = a.split_at_col_mut(first)?;
    let l = left.as_ref().submatrix(k, k, height, LU_NB)?;
    let target = right.submatrix_mut(k, 0, height, width)?;
    let bytes = column_bytes(height - LU_NB, width, LU_NB)?;
    update_columns(l, target, ws.try_scope(bytes)?)
}

/// Slabs are independent. They keep identical increasing reduction order
/// and disjoint scratch, and the internal GEMM always runs sequentially.
fn update_column_major<const VERIFY: bool>(
    a: MatMut<'_, f64>,
    kb: usize,
    offset: usize,
    par: Par,
    ws: &mut Workspace,
) -> Result<Option<PanelPivots>> {
    const MAX_SLABS: usize = 32;
    // Include enough work per slab for the handoff and panel packing.
    const MIN_WORK: usize = 350_000;
    // Complete both eight-column solves and six-column GEMM tiles.
    const TILE: usize = 24;
    let rem = a.nrows() - kb;
    let work = rem.saturating_mul(rem).saturating_mul(kb);
    let workers = par
        .partition_budget()
        .min(MAX_SLABS)
        .min(rem / TILE)
        .min(work / MIN_WORK)
        .max(1);
    // Aim for two tiles per task. A full slab then covers the next
    // panel and its scratch fits the same budget as later slabs.
    let slabs = if workers == 1 {
        1
    } else {
        rem.div_ceil(2 * TILE).clamp(workers, MAX_SLABS)
    };
    // Each worker gets a whole number of tiles. The last one can
    // absorb a short tail without exceeding this common budget.
    let max_width = if workers == 1 {
        rem
    } else {
        rem.div_ceil(slabs).next_multiple_of(TILE)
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
    // A worker uses only one slab at a time. Keep that slab's scratch
    // through the entire queue to avoid allocating it for waiting tasks.
    let mut buffers: [Mutex<Option<_>>; MAX_SLABS] = [const { Mutex::new(None) }; MAX_SLABS];
    for cell in &mut buffers[..workers] {
        let (memory, rest) = frame.try_split_bytes(per)?;
        *cell.get_mut().unwrap_or_else(|e| e.into_inner()) = Some(memory);
        frame = rest;
    }
    let mut jobs: [Mutex<Option<_>>; MAX_SLABS] = [const { Mutex::new(None) }; MAX_SLABS];
    for (i, slot) in jobs[..slabs].iter_mut().enumerate() {
        let cols = right.ncols();
        let width = if i + 1 == slabs {
            cols
        } else {
            let tiles = rem / TILE;
            (tiles / slabs + usize::from(i < tiles % slabs)) * TILE
        };
        let (target, other) = right.split_at_col_mut(width)?;
        *slot.get_mut().unwrap_or_else(|e| e.into_inner()) = Some((rem - cols, target));
        right = other;
    }
    // When the first slab covers a full panel, its owner may factor
    // that panel while other workers finish disjoint Schur updates.
    // Replay the pivots only after all updates succeed. Their errors
    // take precedence over any error from the next panel.
    let next = Mutex::new(None);
    let failure = Mutex::new(None);
    // The cursor assigns unique columns. Each worker reuses only its
    // own scratch, so scheduling cannot change reduction order.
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
            if let Err(mut error) = update_columns(l, target.reborrow_mut(), memory.reborrow()) {
                // Match the full-width solve's error priority. L21 and U12
                // were already checked, so GEMM can only reject the old A22.
                let mut priority = (0, col);
                if let Error::NonFiniteInput { index, .. } = &mut error {
                    *index += col * rem;
                    priority.0 = 1;
                }
                let mut first = failure.lock().unwrap_or_else(|e| e.into_inner());
                if first.as_ref().is_none_or(|(key, _)| priority < *key) {
                    *first = Some((priority, error));
                }
            } else if col == 0 && slabs > workers && target.ncols() >= LU_NB {
                let panel = target
                    .submatrix_mut(kb, 0, rem, LU_NB)
                    .and_then(|a| factor_panel::<VERIFY>(a, offset));
                *next.lock().unwrap_or_else(|e| e.into_inner()) = Some(panel);
            }
        }
    });
    match failure.into_inner().unwrap_or_else(|e| e.into_inner()) {
        Some((_, e)) => Err(e),
        None => next
            .into_inner()
            .unwrap_or_else(|e| e.into_inner())
            .transpose(),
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
    if !grouped && (VERIFY || kb <= 8) {
        return (kb, VERIFY);
    }
    let bounded = |x: &[f64]| x.iter().fold(true, |ok, v| ok & (v.abs() <= BOUND));
    let safe = if let Some(data) = a.try_as_col_major_slice() {
        bounded(data)
    } else if let Some((data, ld)) = a.try_strided_col_major() {
        (0..kb).all(|c| bounded(&data[c * ld..][..a.nrows()]))
    } else {
        false
    };
    (if grouped && safe { GROUP } else { kb }, VERIFY || safe)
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
            for i in 0..l21.nrows() / 8 {
                let mut tile: Tile = core::array::from_fn(|c| tails[c].0[i]);
                for p in 0..GROUP {
                    update_tile(
                        &mut tile,
                        &coefficients[p],
                        &columns[p].as_chunks::<8>().0[i],
                    );
                }
                for c in 0..4 {
                    tails[c].0[i] = tile[c];
                }
            }
            let offset = l21.nrows() / 8 * 8;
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
