//! Contiguous triangular solves and trailing updates for blocked partial-pivoting LU.
use std::sync::Mutex;

use super::{LU_NB, column_error};
use linearspan_blas::{
    axpy,
    blas3::{gemm_into_with_frame, gemm_workspace_bytes},
    gemm_into, gemv_into, transpose_tile_col_to_row, trsv_unit_lower_in_place,
};
use linearspan_core::{
    Error, MatMut, MatRef, Par, Result, Workspace, WorkspaceFrame, execute_chunks,
};

/// Solve L11 U12 = A12 one whole row at a time. Each GEMV uses previously
/// solved, contiguous rows of the staged U12, including on padded inputs.
/// Within a panel the first subtraction replaces an AXPY and must stay fused.
/// In the full trailing solve keep the original GEMV ordering including
/// its single-column dot product, which rounds before subtraction.
fn solve_panel_rows<const FUSED_FIRST: bool>(
    a: MatRef<'_, f64>,
    a12: MatRef<'_, f64>,
    u: &mut [f64],
) -> Result<()> {
    let (kb, rem) = a12.shape();
    transpose_tile_col_to_row(a12, MatMut::from_row_major_slice_mut(u, kb, rem)?)?;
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
            gemv_into(1.0, &mut rest[..rem], -1.0, left, &coeffs[..i])?;
        }
    }
    if !u.iter().fold(true, |ok, v| ok & v.is_finite()) {
        return Err(Error::NumericalInstability {
            detail: "LU produced non-finite trailing panel entries".to_owned(),
        });
    }
    Ok(())
}

/// Small tails and non-column-major layouts use a single full-width GEMM.
/// A column split gives disjoint L21 and A22 views. Other strides need a
/// second staged operand because those two views share a storage span.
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
    if bottom.is_col_major() {
        let (l21, a22) = bottom.split_at_col_mut(kb)?;
        gemm(a22, l21.as_ref(), u12)
    } else {
        let mut l21 = MatMut::from_col_major_slice_mut(l, rem, kb)?;
        l21.copy_from(bottom.as_ref().subcols(0, kb)?)?;
        gemm(bottom.subcols_mut(kb, rem)?, l21.as_ref(), u12)
    }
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
    for c in 0..width {
        let dst = target.col_slice_mut(0, c, kb).ok_or_else(column_error)?;
        for (item, row) in dst.iter_mut().zip(u.chunks_exact(width)) {
            *item = row[c];
        }
    }
    let u12 = MatRef::from_row_major_slice(u, kb, width)?;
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

/// Slabs are independent. They keep identical increasing reduction order
/// and disjoint scratch, and the internal GEMM always runs sequentially.
fn update_column_major(a: MatMut<'_, f64>, kb: usize, par: Par, ws: &mut Workspace) -> Result<()> {
    const MAX_SLABS: usize = 32;
    // Include enough work per slab for the handoff and panel packing.
    const MIN_WORK: usize = 350_000;
    // Align the cuts to complete six-column GEMM tiles.
    const TILE: usize = 6;
    let rem = a.nrows() - kb;
    let work = rem.saturating_mul(rem).saturating_mul(kb);
    let workers = par
        .partition_budget()
        .min(MAX_SLABS)
        .min(rem / 24)
        .min(work / MIN_WORK)
        .max(1);
    // Rounding each cut upward can only reduce the average remaining
    // width. Every job therefore fits the same fixed-size checkout.
    let max_width = if workers == 1 {
        rem
    } else {
        rem.div_ceil(workers).next_multiple_of(TILE)
    };
    let overflow = || Error::AllocationFailed {
        bytes: usize::MAX,
        align: 64,
    };
    let per = Workspace::bytes_for::<f64>(max_width * kb)?
        .checked_add(gemm_workspace_bytes(rem, max_width, kb, Par::Seq)?)
        .ok_or_else(overflow)?;
    let mut frame = ws.try_scope(per.checked_mul(workers).ok_or_else(overflow)?)?;
    let (left, mut right) = a.split_at_col_mut(kb)?;
    let l = left.as_ref();
    if workers == 1 {
        return update_columns(l, right, frame);
    }
    let mut jobs: [Mutex<Option<_>>; MAX_SLABS] = [const { Mutex::new(None) }; MAX_SLABS];
    for (i, slot) in jobs[..workers].iter_mut().enumerate() {
        let cols = right.ncols();
        let width = cols.div_ceil(workers - i).next_multiple_of(TILE).min(cols);
        let (target, other) = right.split_at_col_mut(width)?;
        let (memory, rest) = frame.try_split_bytes(per)?;
        *slot.get_mut().unwrap_or_else(|e| e.into_inner()) = Some((rem - cols, target, memory));
        frame = rest;
        right = other;
    }
    let failure = Mutex::new(None);
    execute_chunks(par, workers, 1, |start, end| {
        for slot in &jobs[start..end] {
            let item = slot.lock().unwrap_or_else(|e| e.into_inner()).take();
            if let Some((col, target, memory)) = item
                && let Err(mut error) = update_columns(l, target, memory)
            {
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
            }
        }
    });
    match failure.into_inner().unwrap_or_else(|e| e.into_inner()) {
        Some((_, e)) => Err(e),
        None => Ok(()),
    }
}

pub(super) fn update_trailing(
    a: MatMut<'_, f64>,
    kb: usize,
    par: Par,
    ws: &mut Workspace,
) -> Result<()> {
    let rem = a.nrows() - kb;
    if a.is_col_major() && rem > LU_NB {
        return update_column_major(a, kb, par, ws);
    }
    let copies = if a.is_col_major() { 1 } else { 2 };
    let len = rem
        .checked_mul(kb * copies)
        .ok_or(Error::AllocationFailed {
            bytes: usize::MAX,
            align: 64,
        })?;
    // Small tails need no workspace beyond GEMM's own scratch.
    if rem <= LU_NB {
        let mut tile = [0.0; 2 * LU_NB * LU_NB];
        return update_panel(a, kb, &mut tile[..len], |out, left, right| {
            gemm_into(1.0, out, -1.0, left, right, Par::Seq, ws)
        });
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
}

// Multiple of the four-column GEMV register block. Keeping only this
// many columns active avoids repeatedly streaming the entire tall panel.
const GROUP: usize = 12;

/// Grouping delays some U checks until the entire group is factored.
/// Since |L[i,j]| <= 1, each pivot can at most double the largest
/// magnitude. Keep the original check order whenever overflow is possible,
/// or if an earlier Schur update already produced a non-finite value.
pub(super) fn panel_width(a: MatRef<'_, f64>, k: usize, kb: usize) -> usize {
    const BOUND: f64 = f64::from_bits(f64::MAX.to_bits() - ((LU_NB as u64) << 52));
    if kb <= GROUP || a.nrows() - k < 64 {
        return kb;
    }
    if let Some((data, ld)) = a.try_strided_col_major() {
        for c in k..k + kb {
            let col = &data[c * ld + k..c * ld + a.nrows()];
            if !col.iter().fold(true, |ok, x| ok & (x.abs() <= BOUND)) {
                return kb;
            }
        }
        return GROUP;
    }
    kb
}

/// Solve the short unit triangular system and apply all GROUP ordered
/// subtractions to each remaining column in one GEMV. The untouched
/// column has already undergone the same swaps as L.
pub(super) fn update_group(l: MatRef<'_, f64>, mut right: MatMut<'_, f64>) -> Result<()> {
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
    for j in 0..width {
        let target = right.col_slice_mut(0, j, height).ok_or_else(column_error)?;
        let (head, tail) = target.split_at_mut(GROUP);
        if staged {
            for (item, row) in head.iter_mut().zip(u.chunks_exact(width)) {
                *item = row[j];
            }
        } else {
            trsv_unit_lower_in_place(l11, head)?;
        }
        gemv_into(1.0, tail, -1.0, l21, head)?;
    }
    Ok(())
}
