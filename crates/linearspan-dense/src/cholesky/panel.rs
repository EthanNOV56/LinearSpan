//! Tall Cholesky panels, asynchronous look-ahead tile/slab updates and the diagonal dominance certificate.
use std::sync::{
    Mutex, RwLock,
    atomic::{AtomicBool, AtomicUsize, Ordering},
};

use super::tile::{
    NR_TILE as NR, PACK_ROWS as ROWS, PackedPanel as Panel, PackedRows as Rows,
    apply_fused_l2_panels, strip_panel,
};
use super::{CHOL_NB, cholesky_unblocked_in_place};
use crate::dag_sync::{DagBackoff, DagSignal, ThroughputTracker, dag_effective_workers};
use linearspan_blas::{
    blas1::with_fma,
    blas3::{syrk_lower_into_with_frame, syrk_lower_workspace_bytes},
    trsm_lower_t_right_in_place,
};
use linearspan_core::{
    Error, MatMut, MatRef, Par, Result, Workspace, WorkspaceFrame, execute_chunks,
    validate_finite_mat_named,
};

fn column_error() -> Error {
    Error::InvalidInput {
        detail: "expected contiguous Cholesky panel columns".into(),
    }
}

const MAX_LOOKAHEAD: usize = 8;
const MAX_FUSE_STEPS: usize = 4;
const COOP_CHUNK_STRIPS: usize = CHOL_NB / ROWS;
const MAX_DAG_SLABS: usize = 112;
const MIN_CHOL_FMAS_PER_WORKER: u128 = if cfg!(miri) { 1 } else { 4_000_000 };
const MIN_COOP_FMAS_PER_WORKER: usize = if cfg!(miri) { 1 } else { 192_000 };

/// Bound $|L_{ip}| \le 2^{480}$ guaranteeing $48 \cdot (2^{480})^2 < 2^{966} < 2^{970} = \operatorname{ulp}(\text{f64::MAX})/2$,
/// so subtracting any rank-`CHOL_NB` dot product from any finite `f64` entry is provably finite.
const SAFE_PACK_BOUND: f64 = crate::pow2_f64(480);

#[inline]
const fn chol_dag_fmas(n: usize, nb: usize) -> u128 {
    let trail = 3 * nb;
    let t = if n < trail { n } else { trail } as u128;
    let nu = n as u128;
    nu.saturating_mul(nu)
        .saturating_mul(nu)
        .saturating_sub(t.saturating_mul(t).saturating_mul(t))
        / 6
}

#[inline]
const fn chol_crit_fmas(n: usize, nb: usize) -> u128 {
    let trail = 3 * nb;
    let t = if n < trail { n } else { trail } as u128;
    let nu = n as u128;
    3_u128
        .saturating_mul(nb as u128)
        .saturating_mul(nu.saturating_mul(nu).saturating_sub(t.saturating_mul(t)))
        / 4
}

const fn chol_parallel_min(nb: usize) -> usize {
    let mut k = 4_usize;
    while k < 64 {
        let n = k * nb;
        if chol_dag_fmas(n, nb) >= 2 * chol_crit_fmas(n, nb) {
            return n;
        }
        k += 1;
    }
    9 * nb
}

#[inline]
pub(super) fn dag_workers(n: usize, col_major: bool, par: Par) -> usize {
    if !col_major || n < PARALLEL_MIN {
        return 1;
    }
    let max_slabs = ((n - MIN_TRAIL) / STRIP).max(2);
    dag_effective_workers(
        par,
        chol_dag_fmas(n, CHOL_NB),
        chol_crit_fmas(n, CHOL_NB),
        MIN_CHOL_FMAS_PER_WORKER,
        max_slabs,
    )
}

#[inline]
fn lookahead_slots(n: usize, workers: usize) -> usize {
    let steps = (n.saturating_sub(MIN_TRAIL)) / CHOL_NB;
    let coop_span = workers * CHOL_NB;
    let desired = if n <= coop_span {
        3
    } else {
        (workers + 2).clamp(3, MAX_LOOKAHEAD)
    };
    desired.min(steps.max(1))
}

/// Reserve all vectors, look-ahead packing slots and any detached panel before
/// altering the matrix.
pub(super) fn scratch(
    ws: &mut Workspace,
    n: usize,
    col_major: bool,
    par: Par,
) -> Result<(&mut [f64], WorkspaceFrame<'_>, bool)> {
    let vectors = Workspace::bytes_for::<f64>(3 * n)?;
    let workers = dag_workers(n, col_major, par);
    let pipeline = workers > 1;
    let rem = n.saturating_sub(CHOL_NB);
    // The look-ahead ring buffer and the BLAS scratch for the short tail never overlap.
    let packing = if pipeline {
        let slots = lookahead_slots(n, workers);
        let per_slot = rem.next_multiple_of(ROWS) * CHOL_NB;
        let packed = Workspace::bytes_for::<f64>(slots.checked_mul(per_slot).ok_or(
            Error::AllocationFailed {
                bytes: usize::MAX,
                align: 64,
            },
        )?)?;
        packed.max(syrk_lower_workspace_bytes(MIN_TRAIL, CHOL_NB, Par::Seq)?)
    } else {
        syrk_lower_workspace_bytes(rem, CHOL_NB, par)?
    };
    let panel = if col_major {
        0
    } else {
        Workspace::bytes_for::<f64>(n * CHOL_NB.min(n))?
    };
    let bytes = vectors
        .checked_add(packing)
        .and_then(|b| b.checked_add(panel))
        .ok_or(Error::AllocationFailed {
            bytes: usize::MAX,
            align: 64,
        })?;
    let (work, frame) = ws.try_scope(bytes)?.try_alloc::<f64>(3 * n)?;
    Ok((work, frame, pipeline))
}

/// Keep the diagonal block disjoint from the right-hand side. Read
/// each active input at its original stride and write only the lower
/// triangle. A disputed pivot or zero coefficient needs a column restart.
pub(super) fn factor_panel(
    panel: MatMut<'_, f64>,
    offset: usize,
    scratch: Option<WorkspaceFrame<'_>>,
) -> Result<()> {
    factor_and_pack(panel, offset, scratch, None).map(|_| ())
}

/// Factor a panel and optionally pack its solved lower rows.
/// Returns `Ok(true)` when every packed entry satisfies `|x| <= 2^480` (certifying
/// closure over finite `f64` updates), or `Ok(false)` when finite entries exceed `2^480`.
fn factor_and_pack(
    mut panel: MatMut<'_, f64>,
    offset: usize,
    scratch: Option<WorkspaceFrame<'_>>,
    packed: Option<&mut [Panel]>,
) -> Result<bool> {
    let width = panel.ncols();
    let rem = panel.nrows() - width;
    let unblocked = |mut panel: MatMut<'_, f64>, packed: Option<&mut [Panel]>| -> Result<bool> {
        cholesky_unblocked_in_place(panel.reborrow_mut(), offset)?;
        if let Some(data) = packed {
            return pack(panel.as_ref().subrows(width, rem)?, data, offset);
        }
        Ok(true)
    };
    // A short contiguous rectangle already supports the four-column
    // kernel. A strided one benefits from packing even for a single strip.
    if rem < 32
        && (panel.try_as_col_major_slice().is_some() || width < 4 || (rem != 0 && rem < ROWS))
    {
        return unblocked(panel, packed);
    }
    // Use idle rank-update space without increasing the allocation.
    // A reserved pack or parallel task may already own this space.
    // Keep the same bounded stack fallback.
    let mut buffer;
    let len = width * width;
    let tile = if let Some(frame) = scratch
        && frame.remaining_bytes() >= Workspace::bytes_for::<f64>(len)?
    {
        frame.try_alloc::<f64>(len)?.0
    } else {
        buffer = [0.; CHOL_NB * CHOL_NB];
        &mut buffer[..len]
    };
    let input = panel
        .as_ref()
        .try_strided_col_major()
        .ok_or_else(column_error)?;
    let solved = if rem == 0 {
        super::tile::factor::<8>(Some(input), tile, width, width, offset).is_ok()
    } else {
        super::tile::groups::<8>(Some(input), tile, width, width, 0) == width
    };
    if !solved {
        // Keep the column-wise GEMV zero-skip rule and the first failing
        // division below the block, even if a later pivot has failed.
        return unblocked(panel, packed);
    }
    for (j, col) in tile.chunks_exact(width).enumerate() {
        panel
            .col_slice_mut(j, j, width - j)
            .ok_or_else(column_error)?
            .copy_from_slice(&col[j..]);
    }
    if rem == 0 {
        return Ok(true);
    }
    let rhs = panel.subrows_mut(width, rem)?;
    if let Some(data) = packed {
        let top = tile
            .as_chunks::<CHOL_NB>()
            .0
            .as_chunks::<CHOL_NB>()
            .0
            .first()
            .ok_or_else(column_error)?;
        solve_packed(top, rhs, data, offset)
    } else {
        let top = MatRef::from_col_major_slice(tile, width, width)?;
        solve_rows(top, rhs).map(|()| true)
    }
}

/// Pad only the final partial row strip. TRSM keeps the same sequence
/// of fused subtractions and divisions in each independent row. The
/// following rank update validates the assembled rectangle in column order.
fn solve_rows(top: MatRef<'_, f64>, mut rhs: MatMut<'_, f64>) -> Result<()> {
    let width = rhs.ncols();
    let full = rhs.nrows() / ROWS * ROWS;
    let tail = rhs.nrows() - full;
    // TRSM needs no scratch up to order 64.
    let solve = |part: MatMut<'_, f64>| {
        trsm_lower_t_right_in_place(top, part, Par::Seq, &mut Workspace::new())
    };
    if tail == 0 {
        return solve(rhs);
    }
    if full > 0 {
        solve(rhs.reborrow_mut().subrows_mut(0, full)?)?;
    }
    let mut buffer = [[0.; ROWS]; CHOL_NB];
    let block = &mut buffer[..width];
    for (j, col) in block.iter_mut().enumerate() {
        col[..tail].copy_from_slice(rhs.col_slice_mut(full, j, tail).ok_or_else(column_error)?);
    }
    solve(MatMut::from_col_major_slice_mut(
        block.as_flattened_mut(),
        ROWS,
        width,
    )?)?;
    for (j, col) in block.iter().enumerate() {
        rhs.col_slice_mut(full, j, tail)
            .ok_or_else(column_error)?
            .copy_from_slice(&col[..tail]);
    }
    Ok(())
}

/// Recover the same first overflowing division as the column-wise path.
/// The lower update validates its factors in column order before C.
pub(super) fn update_error(err: Error, offset: usize, rows: usize) -> Error {
    match err {
        Error::NonFiniteInput { ref name, index } if name == "a" => {
            super::column_overflow(offset + index / rows)
        }
        other => other,
    }
}

/// Certify strict diagonal dominance of the symmetric matrix represented
/// by its lower triangle. Success also proves finiteness. The range
/// checks reject nonfinite diagonals and NaN off-diagonals. Either
/// infinity makes a nonnegative radius infinite, failing its margin.
/// For n <= 2^20 a positive summand sees fewer than n+16 additions,
/// so gamma_(n+16) < 2^-32. Requiring a 2^-8 gap leaves room for that
/// bound and for rounding the comparison threshold. Thus every exact
/// Gershgorin interval lies strictly above zero.
pub(super) fn dominant(a: MatRef<'_, f64>, radii: &mut [f64]) -> bool {
    let Some((data, ld)) = a.try_strided_col_major() else {
        return false;
    };
    let n = a.nrows();
    if n > 1 << 20 {
        return false;
    }
    with_fma(
        #[inline(always)]
        || {
            radii.fill(0.);
            let minimum = crate::pow2_f64(-256);
            for j in 0..n {
                let off = j * ld;
                let d = data[off + j];
                if !(crate::pow2_f64(-128)..=crate::pow2_f64(128)).contains(&d) {
                    return false;
                }
                // Each value counts toward two radii. The suffix of this column
                // completes radius j and feeds the as yet incomplete later rows.
                let (blocks, tail) = data[off + j + 1..off + n].as_chunks::<8>();
                let (tracked, rest) = radii[j + 1..].as_chunks_mut::<8>();
                let mut acc = [0.; 8];
                // Preserve a full mask for each lane until the column is
                // complete, alongside the eight ordered partial sums.
                let mut failures = [0_u64; 8];
                for (&x, r) in blocks.iter().zip(tracked) {
                    for t in 0..8 {
                        let v = x[t].abs();
                        failures[t] |= if (v == 0.) | (v >= minimum) {
                            0
                        } else {
                            u64::MAX
                        };
                        r[t] += v;
                        acc[t] += v;
                    }
                }
                let mut ordinary = failures == [0; 8];
                let mut sum = acc.into_iter().sum::<f64>();
                for (x, r) in tail.iter().zip(rest) {
                    let v = x.abs();
                    ordinary &= (v == 0.0) | (v >= minimum);
                    *r += v;
                    sum += v;
                }
                if !ordinary || radii[j] + sum >= d * (255.0 / 256.0) {
                    return false;
                }
            }
            true
        },
    )
}

// Both the first task (one panel) and later strips start on whole
// groups of four columns. Only the last strip can have a fringe.
const COLS: usize = 4;
const ROW_TILE_STRIPS: usize = 32;
const L2_FUSE_ROW_CUTOFF: usize = 1024;
const STRIP: usize = 24;
const MIN_TRAIL: usize = 3 * CHOL_NB;
pub(super) const PARALLEL_MIN: usize = chol_parallel_min(CHOL_NB);
const _: () = assert!(
    CHOL_NB.is_multiple_of(2 * ROWS)
        && STRIP.is_multiple_of(COLS)
        && STRIP.is_multiple_of(NR)
        && ROWS == 2 * COLS
);

/// Solve directly into a pack buffer, writing back the solved rectangle once and
/// validating `L21` before `C`. Returns `Ok(true)` if all entries satisfy `|x| <= 2^480`.
fn solve_packed(
    diagonal: &[[f64; CHOL_NB]; CHOL_NB],
    mut rhs: MatMut<'_, f64>,
    data: &mut [Panel],
    offset: usize,
) -> Result<bool> {
    let n = rhs.nrows();
    let active_strips = n.div_ceil(ROWS);
    let data = &mut data[..active_strips];
    let (clean, bounded) = with_fma(
        #[inline(always)]
        || -> Result<(bool, bool)> {
            for j in (0..CHOL_NB).step_by(COLS) {
                let cols = rhs.col_slices_4_mut(0, j, n).ok_or_else(column_error)?;
                let [a, b, c, d] = cols.map(|col| col.as_chunks_mut::<ROWS>().0);
                for ((((v, w), x), y), block) in
                    a.iter_mut().zip(b).zip(c).zip(d).zip(data.iter_mut())
                {
                    [*v, *w, *x, *y] =
                        super::tile::solve_strip(diagonal, block, j, [*v, *w, *x, *y]);
                }
            }
            if !n.is_multiple_of(ROWS) {
                let start = n / ROWS * ROWS;
                for j in (0..CHOL_NB).step_by(COLS) {
                    let ends = rhs
                        .col_slices_4_mut(start, j, n - start)
                        .ok_or_else(column_error)?;
                    let mut tile = [[0.; ROWS]; COLS];
                    for (dest, src) in tile.iter_mut().zip(&ends) {
                        dest[..src.len()].copy_from_slice(src);
                    }
                    let solved = super::tile::solve_strip(diagonal, &mut data[n / ROWS], j, tile);
                    for (dest, src) in ends.into_iter().zip(solved) {
                        dest.copy_from_slice(&src[..dest.len()]);
                    }
                }
            }
            let flat = data.as_flattened().as_flattened();
            let bounded = flat
                .iter()
                .fold(true, |ok, x| ok & (x.abs() <= SAFE_PACK_BOUND));
            if bounded {
                return Ok((true, true));
            }
            let finite = flat.iter().fold(true, |ok, x| ok & x.is_finite());
            Ok((finite, false))
        },
    )?;
    if !clean {
        validate_finite_mat_named("a", rhs.as_ref()).map_err(|e| update_error(e, offset, n))?;
    }
    Ok(bounded)
}

/// Store each eight-row strip in increasing panel-column order. Zero
/// padding is private to this pack and never reads matrix padding.
/// Returns `Ok(true)` if all packed entries satisfy `|x| <= 2^480`.
fn pack(left: MatRef<'_, f64>, data: &mut [Panel], offset: usize) -> Result<bool> {
    let Some((x, ld)) = left.try_strided_col_major() else {
        return Err(column_error());
    };
    let rows = left.nrows();
    let data = &mut data[..rows.div_ceil(ROWS)];
    let (valid, bounded) = with_fma(
        #[inline(always)]
        || {
            let mut valid = true;
            let mut bounded = true;
            for (b, block) in data.iter_mut().enumerate() {
                let r = b * ROWS;
                if r + ROWS <= rows {
                    for (col, dst) in block.iter_mut().enumerate() {
                        let start = col * ld + r;
                        dst.copy_from_slice(&x[start..start + ROWS]);
                        for &v in dst.iter() {
                            let ok_b = v.abs() <= SAFE_PACK_BOUND;
                            bounded &= ok_b;
                            valid &= ok_b | v.is_finite();
                        }
                    }
                } else {
                    for (col, dst) in block.iter_mut().enumerate() {
                        let start = col * ld + r;
                        dst[..rows - r].copy_from_slice(&x[start..start + rows - r]);
                        dst[rows - r..].fill(0.);
                        for &v in dst.iter() {
                            let ok_b = v.abs() <= SAFE_PACK_BOUND;
                            bounded &= ok_b;
                            valid &= ok_b | v.is_finite();
                        }
                    }
                }
            }
            (valid, bounded)
        },
    );
    if !valid {
        validate_finite_mat_named("a", left).map_err(|e| update_error(e, offset, rows))?;
    }
    Ok(bounded)
}

/// 4-column `8 x 4` dot product used by cooperative row-wise panel updates.
#[inline(always)]
fn product(left: &Panel, right: &Panel, part: usize) -> [Rows; COLS] {
    let mut tile = [[0.; ROWS]; COLS];
    for p in 0..CHOL_NB {
        let rhs = &right[p].as_chunks::<COLS>().0[part];
        for c in 0..COLS {
            for i in 0..ROWS {
                tile[c][i] = left[p][i].mul_add(rhs[c], tile[c][i]);
            }
        }
    }
    tile
}

#[inline(always)]
fn strip(mut target: MatMut<'_, f64>, data: &[Panel], start: usize) -> Result<()> {
    strip_panel(&mut target, data, 0, start)
}

/// The parallel prefix may already have solved this panel. Otherwise
/// solve it here, directly into the shared pack for a short sequential
/// update. Each dot follows increasing panel-column order. The initial lower
/// triangle has already been validated. Later updates must check C after
/// L21 to preserve the same first error as the BLAS path.
pub(super) fn update(
    target: MatMut<'_, f64>,
    mut panel: MatMut<'_, f64>,
    offset: usize,
    par: Par,
    mut scratch: WorkspaceFrame<'_>,
    solved: bool,
) -> Result<()> {
    let n = target.nrows();
    // A sequential strip can use the same working set up to the
    // parallel crossover. Only use space already reserved for SYRK.
    if par == Par::Seq && (ROWS..=PARALLEL_MIN).contains(&n) {
        let len = n.next_multiple_of(ROWS) * CHOL_NB;
        if scratch.remaining_bytes() >= Workspace::bytes_for::<f64>(len)? {
            let (buf, rest) = scratch.try_alloc::<f64>(len)?;
            let data = buf.as_chunks_mut::<ROWS>().0.as_chunks_mut::<CHOL_NB>().0;
            if solved {
                pack(panel.as_ref().subrows(CHOL_NB, n)?, data, offset)?;
            } else {
                factor_and_pack(panel, offset, Some(rest), Some(data))?;
            }
            if offset != 0 {
                super::validate_triangle("c", target.as_ref())?;
            }
            with_fma(
                #[inline(always)]
                || strip(target, data, 0),
            )?;
            return Ok(());
        }
    }
    if !solved {
        factor_panel(panel.reborrow_mut(), offset, Some(scratch.reborrow()))?;
    }
    let left = panel.as_ref().subrows(CHOL_NB, n)?;
    syrk_lower_into_with_frame(1., target, -1., left, par, scratch)
        .map_err(|e| update_error(e, offset, n))
}

struct PackSlot<'a> {
    step: usize,
    active_len: usize,
    data: &'a mut [Panel],
}

struct CoopQueue<'a> {
    step: usize,
    top: Square,
    with_prev: bool,
    rem_total: usize,
    chunk_unit: usize,
    next_row: usize,
    cols: [Option<MatMut<'a, f64>>; CHOL_NB],
}

#[inline]
fn coop_chunk_unit(rem_total: usize, active_workers: usize) -> usize {
    let target_chunks = 2 * active_workers.max(1);
    let strips_per_chunk = rem_total
        .div_ceil(ROWS)
        .div_ceil(target_chunks)
        .clamp(1, COOP_CHUNK_STRIPS);
    strips_per_chunk * ROWS
}

type CoopChunk<'a> = (
    usize,
    Square,
    bool,
    usize,
    usize,
    [Option<MatMut<'a, f64>>; CHOL_NB],
);
type CholDagSlab<'a> = Mutex<Option<(usize, usize, MatMut<'a, f64>)>>;

impl<'a> CoopQueue<'a> {
    fn from_panel(
        step: usize,
        top: Square,
        with_prev: bool,
        mut panel: MatMut<'a, f64>,
        row_skip: usize,
        rem_total: usize,
        chunk_unit: usize,
    ) -> Result<Self> {
        let mut cols: [Option<MatMut<'a, f64>>; CHOL_NB] = [const { None }; CHOL_NB];
        for slot in &mut cols {
            let (col, rest) = panel.split_at_col_mut(1)?;
            panel = rest;
            let (_, suffix) = col.split_at_row_mut(row_skip)?;
            let (active, _) = suffix.split_at_row_mut(rem_total)?;
            *slot = Some(active);
        }
        Ok(Self {
            step,
            top,
            with_prev,
            rem_total,
            chunk_unit,
            next_row: 0,
            cols,
        })
    }

    fn pop_chunk(&mut self, active_step: &AtomicUsize) -> Option<CoopChunk<'a>> {
        let rem = self.rem_total.saturating_sub(self.next_row);
        if rem == 0 {
            active_step.store(usize::MAX, Ordering::Release);
            return None;
        }
        let chunk_h = rem.min(self.chunk_unit);
        let row_start = self.next_row;
        self.next_row += chunk_h;
        if self.next_row >= self.rem_total {
            active_step.store(usize::MAX, Ordering::Release);
        }
        let mut out_cols: [Option<MatMut<'a, f64>>; CHOL_NB] = [const { None }; CHOL_NB];
        for (dst, src_opt) in out_cols.iter_mut().zip(self.cols.iter_mut()) {
            if let Some(col) = src_opt.take()
                && let Ok((head, tail)) = col.split_at_row_mut(chunk_h)
            {
                *dst = Some(head);
                if !tail.is_empty() {
                    *src_opt = Some(tail);
                }
            }
        }
        Some((
            self.step,
            self.top,
            self.with_prev,
            row_start,
            chunk_h,
            out_cols,
        ))
    }
}

/// Cooperative `update_rows` + direct `Panel` packing for one `<= CHOL_NB`-row chunk.
/// Returns `(all_bounded_480, first_nonfinite_col_or_max)`.
#[inline(always)]
fn coop_solve_and_pack_chunk(
    top: &Square,
    prev_data: Option<&[Panel]>,
    prev_row_offset: usize,
    chunk_h: usize,
    chunk_cols: &mut [Option<MatMut<'_, f64>>; CHOL_NB],
    pack_out: &mut [Panel; COOP_CHUNK_STRIPS],
) -> Result<(bool, usize)> {
    let mut slices: [&mut [f64]; CHOL_NB] = std::array::from_fn(|_| &mut [][..]);
    for (dst, src_opt) in slices.iter_mut().zip(chunk_cols.iter_mut()) {
        let col_mat = src_opt.as_mut().ok_or_else(column_error)?;
        *dst = col_mat
            .try_as_col_major_slice_mut()
            .ok_or_else(column_error)?;
    }
    let strips = chunk_h.div_ceil(ROWS);
    for (strip_idx, pack_block) in pack_out.iter_mut().enumerate().take(strips) {
        let i = strip_idx * ROWS;
        let width = (chunk_h - i).min(ROWS);
        for (q, columns) in slices.as_chunks_mut::<COLS>().0.iter_mut().enumerate() {
            let j = q * COLS;
            let mut tile = [[0.; ROWS]; COLS];
            if let Some(data) = prev_data {
                tile = product(
                    &data[(prev_row_offset + i) / ROWS],
                    &data[j / ROWS],
                    j % ROWS / COLS,
                );
                for (dst, src) in tile.iter_mut().zip(&*columns) {
                    let mut x = [0.; ROWS];
                    if width == ROWS {
                        x = src.as_chunks::<ROWS>().0[strip_idx];
                    } else {
                        x[..width].copy_from_slice(&src[i..i + width]);
                    }
                    for r in 0..ROWS {
                        dst[r] = x[r] - dst[r];
                    }
                }
            } else {
                for (dst, src) in tile.iter_mut().zip(&*columns) {
                    if width == ROWS {
                        *dst = src.as_chunks::<ROWS>().0[strip_idx];
                    } else {
                        dst[..width].copy_from_slice(&src[i..i + width]);
                    }
                }
            }
            let solved = super::tile::solve_strip(top, pack_block, j, tile);
            for (dst, src) in columns.iter_mut().zip(solved) {
                if width == ROWS {
                    dst.as_chunks_mut::<ROWS>().0[strip_idx] = src;
                } else {
                    dst[i..i + width].copy_from_slice(&src[..width]);
                }
            }
        }
    }
    let flat = pack_out[..strips].as_flattened().as_flattened();
    let bounded = flat
        .iter()
        .fold(true, |ok, x| ok & (x.abs() <= SAFE_PACK_BOUND));
    if bounded {
        return Ok((true, usize::MAX));
    }
    for (j, col_slice) in slices.iter().enumerate() {
        if !col_slice.iter().fold(true, |ok, x| ok & x.is_finite()) {
            return Ok((false, j));
        }
    }
    Ok((false, usize::MAX))
}

#[inline]
fn start_rows_at(
    target: &mut MatMut<'_, f64>,
    row_off: usize,
    data: Option<&[Panel]>,
    top: &mut Square,
) -> Result<bool> {
    for (j, col) in top.iter_mut().enumerate() {
        col[j..].copy_from_slice(
            target
                .col_slice_mut(row_off + j, j, CHOL_NB - j)
                .ok_or_else(column_error)?,
        );
    }
    if let Some(data) = data {
        let dst = MatMut::from_col_major_slice_mut(top.as_flattened_mut(), CHOL_NB, CHOL_NB)?;
        with_fma(
            #[inline(always)]
            || strip(dst, &data[..CHOL_NB / ROWS], 0),
        )?;
    }
    if super::tile::groups::<8>(None, top.as_flattened_mut(), CHOL_NB, CHOL_NB, 0) != CHOL_NB {
        return Ok(false);
    }
    for (j, col) in top.iter().enumerate() {
        target
            .col_slice_mut(row_off + j, j, CHOL_NB - j)
            .ok_or_else(column_error)?
            .copy_from_slice(&col[j..]);
    }
    Ok(true)
}

#[inline]
fn record_chol_failure(
    failure: &Mutex<Option<(usize, Error)>>,
    min_fail_step: &AtomicUsize,
    step: usize,
    err: Error,
) {
    min_fail_step.fetch_min(step, Ordering::AcqRel);
    let mut guard = failure.lock().unwrap_or_else(|e| e.into_inner());
    if guard.as_ref().is_none_or(|(prev, _)| step < *prev) {
        *guard = Some((step, err));
    }
}

/// Asynchronous multi-panel look-ahead slab/tile DAG with cooperative panel transition.
///
/// - In the look-ahead regime ($R > 4 (W - 1) \text{CHOL\_NB}$), a bounded ring buffer of
///   `depth <= 8` `RwLock<PackSlot>` slots lets critical-path panels race ahead asynchronously
///   without per-panel barriers while trailing workers fuse `2..=4` ready updates in L2 cache.
/// - On `panel0` and in the cooperative-panel regime ($R \le 4 (W - 1) \text{CHOL\_NB}$),
///   critical-path panels publish `48`-row chunks via `CoopQueue` as soon as their `48 x 48`
///   diagonal block finishes so all available workers parallelize `update_rows + TRSM + pack`.
pub(super) fn factor_prefix(
    mut a: MatMut<'_, f64>,
    par: Par,
    mut scratch: WorkspaceFrame<'_>,
) -> Result<usize> {
    let n = a.nrows();
    let workers = dag_workers(n, true, par);
    if workers <= 1 {
        return Ok(0);
    }
    let depth = lookahead_slots(n, workers);
    let total_steps = (n - MIN_TRAIL) / CHOL_NB;

    par.with_batch(|batch| {
        batch.run(|_| {
            let mut win_s = 0_usize;
            let mut panel0_presolved = false;

            while win_s < total_steps {
                let win_k = win_s * CHOL_NB;
                let sub_n = n - win_k;
                let rem_steps = total_steps - win_s;

                let max_panel_steps = MAX_DAG_SLABS - 17;
                let win_steps = rem_steps.min(max_panel_steps);
                let is_final_window = win_s + win_steps == total_steps;
                let tail_cols = sub_n - (win_steps + 1) * CHOL_NB;
                let tail_budget = MAX_DAG_SLABS - (win_steps + 1);
                let tail_slab_w = if tail_cols == 0 {
                    STRIP
                } else {
                    tail_cols
                        .div_ceil(tail_budget)
                        .next_multiple_of(NR)
                        .max(STRIP)
                };

                let sub = a.reborrow_mut().submatrix_mut(win_k, win_k, sub_n, sub_n)?;
                let (mut panel0, mut rest_cols) = sub.split_at_col_mut(CHOL_NB)?;

                let per_slot_strips = (sub_n - CHOL_NB).div_ceil(ROWS);
                let win_depth = depth.min(win_steps).max(1);
                let (raw_pack, _) = scratch
                    .reborrow()
                    .try_alloc::<f64>(win_depth * per_slot_strips * ROWS * CHOL_NB)?;
                let mut all_panels = raw_pack
                    .as_chunks_mut::<ROWS>()
                    .0
                    .as_chunks_mut::<CHOL_NB>()
                    .0;

                let (slot0_buf, rem_panels) = all_panels.split_at_mut(per_slot_strips);
                all_panels = rem_panels;

                // Partition remaining columns into `win_steps` 48-col panels (`1..=win_steps`)
                // followed by `24`-col tail slabs (`win_steps + 1 .. num_slabs`).
                let slabs: [CholDagSlab<'_>; MAX_DAG_SLABS] =
                    std::array::from_fn(|_| Mutex::new(None));
                let slab_step: [AtomicUsize; MAX_DAG_SLABS] =
                    std::array::from_fn(|_| AtomicUsize::new(usize::MAX));
                let mut num_slabs = 1_usize;
                let mut col_cursor = CHOL_NB;

                for idx in 1..=win_steps {
                    let (part, next_rest) = rest_cols.split_at_col_mut(CHOL_NB)?;
                    rest_cols = next_rest;
                    *slabs[idx].lock().unwrap_or_else(|e| e.into_inner()) =
                        Some((0, col_cursor, part));
                    slab_step[idx].store(0, Ordering::Relaxed);
                    col_cursor += CHOL_NB;
                    num_slabs = idx + 1;
                }
                while !rest_cols.is_empty() {
                    let width = if num_slabs + 1 == MAX_DAG_SLABS {
                        rest_cols.ncols()
                    } else {
                        tail_slab_w.min(rest_cols.ncols())
                    };
                    let (part, next_rest) = rest_cols.split_at_col_mut(width)?;
                    rest_cols = next_rest;
                    *slabs[num_slabs].lock().unwrap_or_else(|e| e.into_inner()) =
                        Some((0, col_cursor, part));
                    slab_step[num_slabs].store(0, Ordering::Relaxed);
                    col_cursor += width;
                    num_slabs += 1;
                }

                let active_workers = workers.min(num_slabs - 1).max(1);
                let can_coop = |rem_rows: usize| {
                    rem_rows.saturating_mul(CHOL_NB * CHOL_NB / 2)
                        >= active_workers.saturating_mul(MIN_COOP_FMAS_PER_WORKER)
                };

                // Set up `panel0` either for parallel cooperative `TRSM + pack` inside
                // `execute_chunks` (when per-worker TRSM work clears amortization) or synchronous
                // factor+pack so all workers claim trailing slabs immediately at iteration 0.
                let coop_queue: Mutex<Option<CoopQueue<'_>>> = Mutex::new(None);
                let coop_active_step = AtomicUsize::new(usize::MAX);
                let coop_pending = AtomicUsize::new(0);
                let coop_bad_col = AtomicUsize::new(usize::MAX);
                let coop_bounded = AtomicBool::new(true);

                let mut top0 = [[0.; CHOL_NB]; CHOL_NB];
                let (initial_ready, p0_bounded) = if panel0_presolved {
                    let b = pack(
                        panel0.as_ref().subrows(CHOL_NB, sub_n - CHOL_NB)?,
                        slot0_buf,
                        win_k,
                    )?;
                    (1_usize, b)
                } else if can_coop(sub_n - CHOL_NB)
                    && start_rows_at(&mut panel0, 0, None, &mut top0)?
                {
                    let rem0 = sub_n - CHOL_NB;
                    let unit0 = coop_chunk_unit(rem0, active_workers);
                    let chunks0 = rem0.div_ceil(unit0);
                    let q0 = CoopQueue::from_panel(0, top0, false, panel0, CHOL_NB, rem0, unit0)?;
                    *coop_queue.lock().unwrap_or_else(|e| e.into_inner()) = Some(q0);
                    coop_pending.store(chunks0, Ordering::Relaxed);
                    coop_active_step.store(0, Ordering::Relaxed);
                    (0_usize, true)
                } else {
                    let b = factor_and_pack(panel0, win_k, None, Some(slot0_buf))?;
                    (1_usize, b)
                };

                let mut ring_opts: [Option<RwLock<PackSlot<'_>>>; MAX_LOOKAHEAD] =
                    std::array::from_fn(|_| None);
                ring_opts[0] = Some(RwLock::new(PackSlot {
                    step: if initial_ready == 1 { 0 } else { usize::MAX },
                    active_len: per_slot_strips,
                    data: slot0_buf,
                }));
                for slot_opt in ring_opts.iter_mut().take(win_depth).skip(1) {
                    let (buf, tail_p) = all_panels.split_at_mut(per_slot_strips);
                    all_panels = tail_p;
                    *slot_opt = Some(RwLock::new(PackSlot {
                        step: usize::MAX,
                        active_len: 0,
                        data: buf,
                    }));
                }

                let consumers_left: [AtomicUsize; MAX_LOOKAHEAD] =
                    std::array::from_fn(|_| AtomicUsize::new(0));
                if initial_ready == 1 {
                    consumers_left[0].store(num_slabs - 1, Ordering::Relaxed);
                }

                let guarded_step = AtomicUsize::new(if p0_bounded { usize::MAX } else { 0 });
                let ready_panels = AtomicUsize::new(initial_ready);
                let in_flight = AtomicUsize::new(0);
                let min_fail_step = AtomicUsize::new(usize::MAX);
                let failure: Mutex<Option<(usize, Error)>> = Mutex::new(None);
                let crit_busy = AtomicBool::new(initial_ready == 0);
                let coop_row_threshold = active_workers * CHOL_NB;
                let signal = DagSignal::new();
                let tracker = ThroughputTracker::new();

                execute_chunks(par, active_workers, 1, |_, _| {
                    let total_strips = sub_n.div_ceil(ROWS);
                    let mut backoff = DagBackoff::new();
                    let mut my_units = 0_usize;

                    loop {
                        let seen_epoch = signal.epoch();

                        // Priority 0: help drain active cooperative critical-path panel chunks!
                        if coop_active_step.load(Ordering::Acquire) != usize::MAX {
                            let popped = {
                                let mut qg = coop_queue.lock().unwrap_or_else(|e| e.into_inner());
                                let item = qg.as_mut().and_then(|q| q.pop_chunk(&coop_active_step));
                                if item.is_some() {
                                    in_flight.fetch_add(1, Ordering::AcqRel);
                                }
                                item
                            };
                            if let Some((
                                c_step,
                                top_c,
                                with_prev,
                                row_start,
                                chunk_h,
                                mut chunk_cols,
                            )) = popped
                            {
                                backoff.reset();
                                let mut local_pack = [[[0.; ROWS]; CHOL_NB]; COOP_CHUNK_STRIPS];
                                let chunk_res = with_fma(
                                    #[inline(always)]
                                    || -> Result<(bool, usize)> {
                                        if with_prev {
                                            let Some(prev_rw) =
                                                &ring_opts[(c_step - 1) % win_depth]
                                            else {
                                                return Err(column_error());
                                            };
                                            let prev_g =
                                                prev_rw.read().unwrap_or_else(|e| e.into_inner());
                                            if prev_g.step != c_step - 1 {
                                                return Err(column_error());
                                            }
                                            coop_solve_and_pack_chunk(
                                                &top_c,
                                                Some(&prev_g.data[..prev_g.active_len]),
                                                CHOL_NB + row_start,
                                                chunk_h,
                                                &mut chunk_cols,
                                                &mut local_pack,
                                            )
                                        } else {
                                            coop_solve_and_pack_chunk(
                                                &top_c,
                                                None,
                                                row_start,
                                                chunk_h,
                                                &mut chunk_cols,
                                                &mut local_pack,
                                            )
                                        }
                                    },
                                );

                                let mut should_notify = false;
                                match chunk_res {
                                    Ok((bounded, bad_col)) => {
                                        if !bounded {
                                            coop_bounded.store(false, Ordering::Release);
                                        }
                                        if bad_col < CHOL_NB {
                                            coop_bad_col.fetch_min(bad_col, Ordering::AcqRel);
                                        } else if let Some(dst_rw) = &ring_opts[c_step % win_depth]
                                        {
                                            let strips = chunk_h.div_ceil(ROWS);
                                            let dst_off = row_start / ROWS;
                                            let mut w_slot =
                                                dst_rw.write().unwrap_or_else(|e| e.into_inner());
                                            w_slot.data[dst_off..dst_off + strips]
                                                .copy_from_slice(&local_pack[..strips]);
                                        }
                                    }
                                    Err(err) => {
                                        record_chol_failure(&failure, &min_fail_step, c_step, err);
                                        should_notify = true;
                                    }
                                }

                                if coop_pending.fetch_sub(1, Ordering::AcqRel) == 1 {
                                    should_notify = true;
                                    if with_prev {
                                        consumers_left[(c_step - 1) % win_depth]
                                            .fetch_sub(1, Ordering::AcqRel);
                                    }
                                    let bad_col = coop_bad_col.load(Ordering::Acquire);
                                    if bad_col < CHOL_NB {
                                        record_chol_failure(
                                            &failure,
                                            &min_fail_step,
                                            c_step,
                                            super::column_overflow(
                                                win_k + c_step * CHOL_NB + bad_col,
                                            ),
                                        );
                                        if c_step > 0 {
                                            slab_step[c_step].store(usize::MAX, Ordering::Release);
                                        }
                                        crit_busy.store(false, Ordering::Release);
                                    } else if let Some(dst_rw) = &ring_opts[c_step % win_depth] {
                                        if !coop_bounded.load(Ordering::Acquire) {
                                            guarded_step.fetch_min(c_step, Ordering::AcqRel);
                                        }
                                        {
                                            let mut w_slot =
                                                dst_rw.write().unwrap_or_else(|e| e.into_inner());
                                            w_slot.step = c_step;
                                        }
                                        consumers_left[c_step % win_depth]
                                            .store(num_slabs - 1 - c_step, Ordering::Release);
                                        if c_step > 0 {
                                            slab_step[c_step].store(usize::MAX, Ordering::Release);
                                        }
                                        crit_busy.store(false, Ordering::Release);
                                        ready_panels.store(c_step + 1, Ordering::Release);
                                    }
                                }
                                if in_flight.fetch_sub(1, Ordering::AcqRel) == 1 || should_notify {
                                    signal.notify_all();
                                }
                                continue;
                            }
                        }

                        let ready = ready_panels.load(Ordering::Acquire);
                        let fail = min_fail_step.load(Ordering::Acquire);
                        let guard_s = guarded_step.load(Ordering::Acquire);
                        let max_step = ready
                            .min(fail)
                            .min(guard_s.saturating_add(1))
                            .min(win_steps);

                        let mut claimed = None;
                        if max_step > 0 {
                            let try_claim = |c: usize| {
                                let target_eff = max_step.min(c);
                                let cur_st = slab_step[c].load(Ordering::Acquire);
                                let ready_to_factor = c <= win_steps
                                    && cur_st == c
                                    && c < fail
                                    && c <= guard_s.saturating_add(1)
                                    && (c == win_steps
                                        || consumers_left[c % win_depth].load(Ordering::Acquire)
                                            == 0);
                                if cur_st >= target_eff && !ready_to_factor {
                                    return None;
                                }
                                let mut guard = slabs[c].lock().unwrap_or_else(|e| e.into_inner());
                                if let Some((s, col_off, mat)) = guard.take() {
                                    let can_factor = c <= win_steps
                                        && s == c
                                        && c < fail
                                        && c <= guard_s.saturating_add(1)
                                        && (c == win_steps
                                            || consumers_left[c % win_depth]
                                                .load(Ordering::Acquire)
                                                == 0);
                                    if s < target_eff || can_factor {
                                        in_flight.fetch_add(1, Ordering::AcqRel);
                                        if c == ready {
                                            crit_busy.store(true, Ordering::Release);
                                        }
                                        return Some((c, s, col_off, mat));
                                    }
                                    *guard = Some((s, col_off, mat));
                                }
                                None
                            };
                            if tracker.is_trailing_peer(my_units, 2 * CHOL_NB) {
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
                        }

                        let Some((c, mut s, col_off, mut col_mat)) = claimed else {
                            if coop_active_step.load(Ordering::Acquire) == usize::MAX
                                && in_flight.load(Ordering::Acquire) == 0
                            {
                                let r2 = ready_panels.load(Ordering::Acquire);
                                let f2 = min_fail_step.load(Ordering::Acquire);
                                let g2 = guarded_step.load(Ordering::Acquire);
                                let max2 = r2.min(f2).min(g2.saturating_add(1)).min(win_steps);
                                let all_quiescent = (r2 > 0 || f2 == 0)
                                    && (1..num_slabs).all(|c| {
                                        let st = slab_step[c].load(Ordering::Acquire);
                                        let factorable = c <= win_steps
                                            && st == c
                                            && c < f2
                                            && c <= g2.saturating_add(1)
                                            && (c == win_steps
                                                || consumers_left[c % win_depth]
                                                    .load(Ordering::Acquire)
                                                    == 0);
                                        st >= max2.min(c) && !factorable
                                    });
                                if all_quiescent
                                    && coop_active_step.load(Ordering::Acquire) == usize::MAX
                                    && in_flight.load(Ordering::Acquire) == 0
                                {
                                    break;
                                }
                            }
                            backoff.snooze(&signal, || signal.epoch() != seen_epoch);
                            continue;
                        };
                        backoff.reset();

                        let panel_rows_c = sub_n.saturating_sub(c * CHOL_NB);
                        let want_coop = c < win_steps
                            && panel_rows_c <= coop_row_threshold
                            && can_coop(panel_rows_c.saturating_sub(CHOL_NB));
                        let step_cap = if want_coop { c - 1 } else { c };

                        let mut slab_failed = false;
                        loop {
                            let cur_ready = ready_panels.load(Ordering::Acquire);
                            let cur_fail = min_fail_step.load(Ordering::Acquire);
                            let cur_guard = guarded_step.load(Ordering::Acquire);
                            let limit = cur_ready
                                .min(cur_fail)
                                .min(cur_guard.saturating_add(1))
                                .min(win_steps)
                                .min(step_cap);
                            if s >= limit {
                                break;
                            }
                            let max_fuse = (limit - s).min(MAX_FUSE_STEPS);
                            let batch_end = s + max_fuse;
                            let batch_cnt = batch_end - s;

                            let step_res = with_fma(
                                #[inline(always)]
                                || -> Result<()> {
                                    let mut guards = [const { None }; MAX_FUSE_STEPS];
                                    for (idx, step_id) in (s..batch_end).enumerate() {
                                        let Some(rw) = &ring_opts[step_id % win_depth] else {
                                            return Err(column_error());
                                        };
                                        let g = rw.read().unwrap_or_else(|e| e.into_inner());
                                        if g.step != step_id {
                                            return Err(column_error());
                                        }
                                        guards[idx] = Some(g);
                                    }

                                    // When `sub_n <= L2_FUSE_ROW_CUTOFF` or `batch_cnt == 1`, `col_mat`
                                    // already fits in per-core L2: sweep each panel once with zero sub-tile overhead.
                                    if batch_cnt == 1 || sub_n <= L2_FUSE_ROW_CUTOFF {
                                        for (idx, step_id) in (s..batch_end).enumerate() {
                                            let Some(g) = &guards[idx] else {
                                                return Err(column_error());
                                            };
                                            let r_base = (step_id + 1) * CHOL_NB;
                                            strip_panel(
                                                &mut col_mat,
                                                &g.data[..g.active_len],
                                                r_base,
                                                col_off - r_base,
                                            )?;
                                        }
                                        return Ok(());
                                    }

                                    // For large trailing matrices (`sub_n > 1024`) with `2..=4` ready panels,
                                    // pre-gather `rhs` per `48`-col chunk and fuse updates across `256`-row L2 blocks!
                                    let mut panel_slices: [&[Panel]; MAX_FUSE_STEPS] =
                                        [&[]; MAX_FUSE_STEPS];
                                    for (idx, g_opt) in guards.iter().enumerate().take(batch_cnt) {
                                        let Some(g) = g_opt else {
                                            return Err(column_error());
                                        };
                                        panel_slices[idx] = &g.data[..g.active_len];
                                    }
                                    apply_fused_l2_panels(
                                        &mut col_mat,
                                        &panel_slices,
                                        batch_cnt,
                                        s,
                                        col_off,
                                        total_strips,
                                        ROW_TILE_STRIPS,
                                    )
                                },
                            );

                            let mut freed_slot = false;
                            for step_id in s..batch_end {
                                if consumers_left[step_id % win_depth]
                                    .fetch_sub(1, Ordering::AcqRel)
                                    == 1
                                {
                                    freed_slot = true;
                                }
                            }
                            if freed_slot {
                                signal.notify_all();
                            }

                            if let Err(err) = step_res {
                                record_chol_failure(&failure, &min_fail_step, s, err);
                                slab_failed = true;
                                break;
                            }
                            tracker.record(&mut my_units, batch_cnt * col_mat.ncols());
                            s = batch_end;

                            let nr = ready_panels.load(Ordering::Acquire);
                            if c > nr
                                && (coop_active_step.load(Ordering::Acquire) != usize::MAX
                                    || (nr <= win_steps
                                        && nr < min_fail_step.load(Ordering::Acquire)
                                        && !crit_busy.load(Ordering::Acquire)
                                        && slab_step[nr].load(Ordering::Acquire) <= nr))
                            {
                                break;
                            }
                        }

                        if slab_failed {
                            if c == ready_panels.load(Ordering::Acquire) {
                                crit_busy.store(false, Ordering::Release);
                            }
                            slab_step[c].store(usize::MAX, Ordering::Release);
                            in_flight.fetch_sub(1, Ordering::AcqRel);
                            signal.notify_all();
                            continue;
                        }

                        // Cooperative Critical-Path Fast Path (`panel_rows_c <= active_workers * CHOL_NB`):
                        // Now that `Col[c]` (`1 <= c < win_steps`) has caught up to `s == c - 1`,
                        // solve its `48 x 48` diagonal block immediately and publish adaptive row
                        // chunks to `coop_queue` so all workers parallelize `update_rows + TRSM + pack`!
                        let cur_ready_c = ready_panels.load(Ordering::Acquire);
                        let cur_fail_c = min_fail_step.load(Ordering::Acquire);
                        let cur_guard_c = guarded_step.load(Ordering::Acquire);
                        let max_now_c = cur_ready_c
                            .min(cur_fail_c)
                            .min(cur_guard_c.saturating_add(1))
                            .min(win_steps);
                        if want_coop && s + 1 == c && c <= max_now_c {
                            if c != cur_guard_c.saturating_add(1)
                                && c < cur_fail_c
                                && coop_active_step.load(Ordering::Acquire) == usize::MAX
                                && consumers_left[c % win_depth].load(Ordering::Acquire) == 0
                                && col_mat
                                    .col_slice_mut(c * CHOL_NB + 1, 0, CHOL_NB - 1)
                                    .is_some_and(|sl| !sl.contains(&0.))
                            {
                                let mut top_c = [[0.; CHOL_NB]; CHOL_NB];
                                let top_ok = if let Some(prev_rw) = &ring_opts[(c - 1) % win_depth]
                                {
                                    let prev_g = prev_rw.read().unwrap_or_else(|e| e.into_inner());
                                    if prev_g.step == c - 1 {
                                        start_rows_at(
                                            &mut col_mat,
                                            c * CHOL_NB,
                                            Some(&prev_g.data[..prev_g.active_len]),
                                            &mut top_c,
                                        )
                                    } else {
                                        Ok(false)
                                    }
                                } else {
                                    Ok(false)
                                };
                                match top_ok {
                                    Ok(true) => {
                                        let rem_c = panel_rows_c - CHOL_NB;
                                        let active_len_c = rem_c.div_ceil(ROWS);
                                        if let Some(dst_rw) = &ring_opts[c % win_depth] {
                                            let mut w_slot =
                                                dst_rw.write().unwrap_or_else(|e| e.into_inner());
                                            w_slot.step = usize::MAX;
                                            w_slot.active_len = active_len_c;
                                        }
                                        let unit_c = coop_chunk_unit(rem_c, active_workers);
                                        let chunks_c = rem_c.div_ceil(unit_c);
                                        match CoopQueue::from_panel(
                                            c,
                                            top_c,
                                            true,
                                            col_mat,
                                            (c + 1) * CHOL_NB,
                                            rem_c,
                                            unit_c,
                                        ) {
                                            Ok(qc) => {
                                                coop_bad_col.store(usize::MAX, Ordering::Release);
                                                coop_bounded.store(true, Ordering::Release);
                                                coop_pending.store(chunks_c, Ordering::Release);
                                                *coop_queue
                                                    .lock()
                                                    .unwrap_or_else(|e| e.into_inner()) = Some(qc);
                                                coop_active_step.store(c, Ordering::Release);
                                                in_flight.fetch_sub(1, Ordering::AcqRel);
                                                signal.notify_all();
                                                continue;
                                            }
                                            Err(err) => {
                                                record_chol_failure(
                                                    &failure,
                                                    &min_fail_step,
                                                    c,
                                                    err,
                                                );
                                                slab_step[c].store(usize::MAX, Ordering::Release);
                                                crit_busy.store(false, Ordering::Release);
                                                in_flight.fetch_sub(1, Ordering::AcqRel);
                                                signal.notify_all();
                                                continue;
                                            }
                                        }
                                    }
                                    Ok(false) => {}
                                    Err(err) => {
                                        record_chol_failure(&failure, &min_fail_step, c, err);
                                        slab_step[c].store(usize::MAX, Ordering::Release);
                                        crit_busy.store(false, Ordering::Release);
                                        in_flight.fetch_sub(1, Ordering::AcqRel);
                                        signal.notify_all();
                                        continue;
                                    }
                                }
                            }

                            // Fallback when cooperative queue is busy, ring slot is still draining,
                            // or `start_rows_at` deferred a disputed/zero pivot: complete step `c - 1`
                            // via `strip_panel` so `s` advances monotonically to `c`.
                            let last_res = with_fma(
                                #[inline(always)]
                                || -> Result<()> {
                                    let Some(rw) = &ring_opts[(c - 1) % win_depth] else {
                                        return Err(column_error());
                                    };
                                    let g = rw.read().unwrap_or_else(|e| e.into_inner());
                                    if g.step != c - 1 {
                                        return Err(column_error());
                                    }
                                    let r_base = c * CHOL_NB;
                                    strip_panel(
                                        &mut col_mat,
                                        &g.data[..g.active_len],
                                        r_base,
                                        col_off - r_base,
                                    )
                                },
                            );
                            if consumers_left[(c - 1) % win_depth].fetch_sub(1, Ordering::AcqRel)
                                == 1
                            {
                                signal.notify_all();
                            }
                            if let Err(err) = last_res {
                                record_chol_failure(&failure, &min_fail_step, c - 1, err);
                                if c == ready_panels.load(Ordering::Acquire) {
                                    crit_busy.store(false, Ordering::Release);
                                }
                                slab_step[c].store(usize::MAX, Ordering::Release);
                                in_flight.fetch_sub(1, Ordering::AcqRel);
                                signal.notify_all();
                                continue;
                            }
                            tracker.record(&mut my_units, col_mat.ncols());
                            s = c;
                        }

                        let cur_fail = min_fail_step.load(Ordering::Acquire);
                        let cur_guard = guarded_step.load(Ordering::Acquire);

                        // Promote panel `c` (`1 <= c <= win_steps`) directly to factor + pack!
                        if c <= win_steps
                            && s == c
                            && c < cur_fail
                            && c <= cur_guard.saturating_add(1)
                        {
                            let global_offset = win_k + c * CHOL_NB;
                            let local_row_off = c * CHOL_NB;
                            let panel_rows = sub_n - local_row_off;

                            if c == win_steps || c == cur_guard.saturating_add(1) {
                                // Final solved panel of this window (or guarded checkpoint):
                                // solve `Col[c]` in place without overwriting a ring slot!
                                let solve_res =
                                    if c == cur_guard.saturating_add(1) || is_final_window {
                                        col_mat
                                            .reborrow_mut()
                                            .subrows_mut(local_row_off, panel_rows)
                                            .and_then(|p| factor_panel(p, global_offset, None))
                                    } else {
                                        // Non-final window boundary (`N > 4608`): next window solves `panel0`.
                                        Ok(())
                                    };
                                match solve_res {
                                    Ok(()) => {
                                        slab_step[c].store(usize::MAX, Ordering::Release);
                                        crit_busy.store(false, Ordering::Release);
                                        ready_panels.store(c + 1, Ordering::Release);
                                    }
                                    Err(err) => {
                                        slab_step[c].store(usize::MAX, Ordering::Release);
                                        crit_busy.store(false, Ordering::Release);
                                        record_chol_failure(&failure, &min_fail_step, c, err);
                                    }
                                }
                                in_flight.fetch_sub(1, Ordering::AcqRel);
                                signal.notify_all();
                                continue;
                            }

                            let slot_idx = c % win_depth;
                            if consumers_left[slot_idx].load(Ordering::Acquire) == 0
                                && let Some(rw) = &ring_opts[slot_idx]
                            {
                                let mut w_slot = rw.write().unwrap_or_else(|e| e.into_inner());
                                let rem_after_c = panel_rows - CHOL_NB;
                                let active_len = rem_after_c.div_ceil(ROWS);
                                let res = col_mat
                                    .reborrow_mut()
                                    .subrows_mut(local_row_off, panel_rows)
                                    .and_then(|p| {
                                        factor_and_pack(
                                            p,
                                            global_offset,
                                            None,
                                            Some(&mut w_slot.data[..active_len]),
                                        )
                                    });
                                match res {
                                    Ok(bounded) => {
                                        w_slot.step = c;
                                        w_slot.active_len = active_len;
                                        drop(w_slot);
                                        if !bounded {
                                            guarded_step.fetch_min(c, Ordering::AcqRel);
                                        }
                                        consumers_left[slot_idx]
                                            .store(num_slabs - 1 - c, Ordering::Release);
                                        slab_step[c].store(usize::MAX, Ordering::Release);
                                        crit_busy.store(false, Ordering::Release);
                                        ready_panels.store(c + 1, Ordering::Release);
                                    }
                                    Err(err) => {
                                        drop(w_slot);
                                        slab_step[c].store(usize::MAX, Ordering::Release);
                                        crit_busy.store(false, Ordering::Release);
                                        record_chol_failure(&failure, &min_fail_step, c, err);
                                    }
                                }
                                in_flight.fetch_sub(1, Ordering::AcqRel);
                                signal.notify_all();
                                continue;
                            }
                        }

                        let mut guard = slabs[c].lock().unwrap_or_else(|e| e.into_inner());
                        slab_step[c].store(s, Ordering::Release);
                        *guard = Some((s, col_off, col_mat));
                        if c == ready_panels.load(Ordering::Acquire) {
                            crit_busy.store(false, Ordering::Release);
                        }
                        drop(guard);
                        in_flight.fetch_sub(1, Ordering::AcqRel);
                        signal.notify_all();
                    }
                });

                if let Some((_, err)) = failure.into_inner().unwrap_or_else(|e| e.into_inner()) {
                    return Err(err);
                }

                let guard_s = guarded_step.load(Ordering::Relaxed);
                if guard_s < win_steps {
                    // Panel `guard_s + 1` succeeded on its diagonal block! Validate its solved
                    // `L21` rows in column order before validating `C^{(guard_s + 1)}`.
                    let solved_s = guard_s + 1;
                    let l21_col = win_k + solved_s * CHOL_NB;
                    let c_off = l21_col + CHOL_NB;
                    if c_off < n {
                        let rem_s = n - c_off;
                        let l21 = a.as_ref().submatrix(c_off, l21_col, rem_s, CHOL_NB)?;
                        validate_finite_mat_named("a", l21)
                            .map_err(|e| update_error(e, l21_col, rem_s))?;
                        let c_mat = a.as_ref().submatrix(c_off, c_off, rem_s, rem_s)?;
                        crate::validate_finite_lower_mat_named("c", c_mat)?;
                    }
                    win_s += solved_s;
                    panel0_presolved = true;
                } else {
                    win_s += win_steps;
                    panel0_presolved = false;
                }
            }
            Ok(total_steps * CHOL_NB)
        })
    })
}

type Square = [[f64; CHOL_NB]; CHOL_NB];

#[cfg(test)]
mod tests {
    use super::{CHOL_NB, cholesky_unblocked_in_place, dominant, factor_panel};
    use crate::Cholesky;
    use linearspan_core::{Error, Mat, Par, Workspace};

    #[cfg(feature = "rayon")]
    #[test]
    fn owned_factor_ignores_padding_and_reports_the_first_invalid_lower_entry() {
        use linearspan_core::MatRef;

        let n = super::PARALLEL_MIN + 3;
        let a = Mat::from_fn(n, n, panel_entry);
        let expected = Cholesky::factor_with_par(a.as_ref(), Par::Seq).unwrap();
        for (rs, cs) in [(1, n + 3), (n + 5, 1), (2, 2 * n + 3)] {
            let mut data = vec![f64::NAN; (n - 1) * (rs + cs) + 1];
            for j in 0..n {
                for i in j..n {
                    data[i * rs + j * cs] = a[(i, j)];
                }
            }
            let view = MatRef::from_strided_slice(&data, n, n, rs, cs).unwrap();
            let got = Cholesky::factor_with_par(view, Par::Threads(4)).unwrap();
            for j in 0..n {
                for i in 0..n {
                    assert_eq!(
                        got.lower_factor()[(i, j)].to_bits(),
                        expected.lower_factor()[(i, j)].to_bits()
                    );
                }
            }
            data[(n - 1) * rs] = f64::NEG_INFINITY;
            data[rs + cs] = f64::INFINITY;
            let view = MatRef::from_strided_slice(&data, n, n, rs, cs).unwrap();
            assert_eq!(
                Cholesky::factor_with_par(view, Par::Threads(4)).unwrap_err(),
                Error::NonFiniteInput {
                    name: "a".into(),
                    index: n - 1,
                }
            );
        }
    }

    #[cfg(feature = "rayon")]
    #[test]
    fn parallel_prefix_matches_serial_for_padded_columns_and_fringe() {
        let n = super::PARALLEL_MIN + 5;
        let ld = n + 3;
        let sentinel = f64::from_bits(f64::NAN.to_bits() | 13);
        let a = Mat::from_fn(n, n, |i, j| {
            if i == j {
                4.
            } else if i < j {
                sentinel
            } else if i == n - 1 && j == 0 {
                f64::from_bits(1)
            } else if i == CHOL_NB + 1 && j == CHOL_NB {
                -0.
            } else {
                panel_entry(i, j) * 0.125
            }
        });
        let expected = Cholesky::factor_with_par(a.as_ref(), Par::Seq).unwrap();
        let mut buf = vec![sentinel; ld * n + 1];
        let mut ws = Workspace::new();
        for threads in [2, 4] {
            let mut view =
                linearspan_core::MatMut::from_strided_slice_mut(&mut buf[1..], n, n, 1, ld)
                    .unwrap();
            view.copy_from(a.as_ref()).unwrap();
            Cholesky::factor_in_place(view, Par::Threads(threads), &mut ws).unwrap();
            assert_eq!(buf[0].to_bits(), sentinel.to_bits());
            for (j, col) in buf[1..].chunks_exact(ld).enumerate() {
                for (i, v) in col.iter().enumerate() {
                    let x = if i < n {
                        expected.lower_factor()[(i, j)]
                    } else {
                        sentinel
                    };
                    assert_eq!(v.to_bits(), x.to_bits(), "i={i} j={j}");
                }
            }
        }
    }

    #[cfg(feature = "rayon")]
    #[test]
    fn panel_overflow_preserves_column_order_with_clean_trailing_strips() {
        // The initial and second panels are packed by advance, the last
        // by the serial tail. Other strips stay finite in all three cases.
        let n = super::PARALLEL_MIN + 7;
        for start in [0, CHOL_NB, super::PARALLEL_MIN - super::MIN_TRAIL] {
            let mut a = Mat::identity(n, n);
            for j in start..start + CHOL_NB {
                for i in j + 1..start + CHOL_NB {
                    a[(i, j)] = 1. / 4096.;
                }
            }
            // The earlier column fails in the last, partial row strip.
            // The later column fails in the first complete row strip.
            for (row, col) in [(n - 1, start + 5), (start + CHOL_NB, start + 9)] {
                a[(col, col)] = 0.25;
                a[(row, col)] = f64::MAX;
            }
            let check = |a: &Mat<f64>| {
                let seq = Cholesky::factor_with_par(a.as_ref(), Par::Seq).unwrap_err();
                let par = Cholesky::factor_with_par(a.as_ref(), Par::Threads(4)).unwrap_err();
                assert_eq!(seq, par);
                par
            };
            let first = super::super::column_overflow(start + 5);
            assert_eq!(check(&a), first);
            a[(start + 12, start + 12)] = -1.;
            assert_eq!(check(&a), first);
            a[(start + 3, start + 3)] = -1.;
            assert!(
                matches!(check(&a), Error::NotPositiveDefinite {pivot_index, ..} if pivot_index == start + 3)
            );
        }
    }

    #[cfg(feature = "rayon")]
    #[test]
    fn parallel_probe_reports_panel_failure_before_nonfinite_tail() {
        let n = super::PARALLEL_MIN + 3;
        let mut a = Mat::identity(n, n);
        // A large but finite solved entry overflows on squaring, outside
        // the next panel. The following SYRK must report its C index.
        let row = 2 * CHOL_NB + 7;
        a[(row, 0)] = 1.0e200;
        a[(n - 1, 0)] = 1.0e200;
        let check = |a: &Mat<f64>| {
            let serial = Cholesky::factor_with_par(a.as_ref(), Par::Seq).unwrap_err();
            let actual = Cholesky::factor_with_par(a.as_ref(), Par::Threads(4)).unwrap_err();
            assert_eq!(actual, serial);
            actual
        };
        assert_eq!(
            check(&a),
            Error::NonFiniteInput {
                name: "c".into(),
                index: 7 * (n - 2 * CHOL_NB) + 7
            }
        );
        // A later panel division is checked before that same C input.
        for i in CHOL_NB..2 * CHOL_NB {
            for j in CHOL_NB..i {
                a[(i, j)] = 1. / 4096.;
            }
        }
        a[(CHOL_NB, CHOL_NB)] = 0.25;
        a[(n - 2, CHOL_NB)] = f64::MAX;
        assert_eq!(check(&a), super::super::column_overflow(CHOL_NB));
        a[(n - 2, CHOL_NB)] = 0.;
        a[(CHOL_NB, CHOL_NB)] = -1.;
        assert!(matches!(
            check(&a),
            Error::NotPositiveDefinite {
                pivot_index: CHOL_NB,
                ..
            }
        ));
    }

    #[test]
    fn dominance_needs_both_halves_a_margin_and_ordinary_scales() {
        let n = 97;
        let mut a = Mat::from_fn(
            n,
            n,
            |i, j| if i < j { f64::NAN } else { f64::from(i == j) },
        );
        let mut r = vec![0.; n];
        a[(n - 1, 0)] = 0.5;
        a[(n - 1, 1)] = 0.25;
        assert!(dominant(a.as_ref(), &mut r));
        // Only the last row combines both entries. A check of just the
        // stored columns would miss the borderline and singular cases.
        for x in [(255.0_f64 / 256.0 - 0.5), 0.5, 0.5_f64.next_up()] {
            a[(n - 1, 1)] = x;
            assert!(!dominant(a.as_ref(), &mut r));
        }
        for invalid in [
            f64::from_bits(1),
            f64::NAN,
            f64::INFINITY,
            f64::NEG_INFINITY,
        ] {
            a[(n - 1, 1)] = invalid;
            assert!(!dominant(a.as_ref(), &mut r));
            a[(5, 1)] = invalid;
            a[(n - 1, 1)] = 0.125;
            assert!(!dominant(a.as_ref(), &mut r));
            a[(5, 1)] = 0.0;
        }
        a[(n - 1, 1)] = 0.125;
        let min = crate::pow2_f64(-256);
        for row in [2, 5, 8, 9, 31, n - 1] {
            for v in [0., -0., min, -min, min.next_up()] {
                a[(row, 1)] = v;
                assert!(dominant(a.as_ref(), &mut r));
            }
            for v in [
                min.next_down(),
                -min.next_down(),
                f64::from_bits(1),
                f64::from_bits(0x7ff0_0000_0000_0001),
            ] {
                a[(row, 1)] = v;
                assert!(!dominant(a.as_ref(), &mut r));
            }
            a[(row, 1)] = 0.;
        }
        for d in [
            f64::MAX,
            f64::MIN_POSITIVE,
            f64::from_bits(1),
            f64::NAN,
            f64::INFINITY,
        ] {
            a[(5, 5)] = d;
            assert!(!dominant(a.as_ref(), &mut r));
        }
    }

    fn panel_entry(i: usize, j: usize) -> f64 {
        if i < j {
            f64::NAN
        } else if i == j {
            4.
        } else {
            ((i * 7 + j * 19) % 53 + 1) as f64 / 4096.
        }
    }

    #[test]
    fn shared_panel_keeps_the_diagonal_private_until_all_groups_finish() {
        use super::{COOP_CHUNK_STRIPS, CoopQueue, ROWS, coop_solve_and_pack_chunk, start_rows_at};
        use linearspan_blas::blas1::with_fma;
        use std::sync::atomic::AtomicUsize;

        // Both claim sizes end in a one-row tail. The original upper
        // triangle is poisoned and must stay untouched, even on restart.
        for (n, height) in [
            (3 * CHOL_NB + 1, (CHOL_NB / 2).max(ROWS)),
            (4 * CHOL_NB + 1, CHOL_NB),
        ] {
            let mut panel = Mat::from_fn(n, CHOL_NB, panel_entry);
            panel[(CHOL_NB, 0)] = -0.;
            panel[(n - 1, 0)] = f64::from_bits(3);
            let packed = vec![[[0.; ROWS]; CHOL_NB]; n.div_ceil(ROWS)];
            let mut top = [[0.; CHOL_NB]; CHOL_NB];
            let same = |a: &Mat<f64>, b: &Mat<f64>| {
                for j in 0..CHOL_NB {
                    for i in 0..n {
                        assert_eq!(a[(i, j)].to_bits(), b[(i, j)].to_bits());
                    }
                }
            };
            for (i, j, bad) in [(1, 0, -0.), (CHOL_NB - 1, CHOL_NB - 1, -1.)] {
                let mut failed = panel.clone();
                failed[(i, j)] = bad;
                let old = failed.clone();
                assert!(!start_rows_at(&mut failed.as_mut(), 0, Some(&packed), &mut top).unwrap());
                same(&failed, &old);
            }

            let mut expected = panel.clone();
            factor_panel(expected.as_mut(), 0, None).unwrap();

            assert!(start_rows_at(&mut panel.as_mut(), 0, Some(&packed), &mut top).unwrap());
            let rem = n - CHOL_NB;
            let active = AtomicUsize::new(0);
            let mut local_pack = [[[0.; ROWS]; CHOL_NB]; COOP_CHUNK_STRIPS];
            {
                let mut queue =
                    CoopQueue::from_panel(0, top, true, panel.as_mut(), CHOL_NB, rem, height)
                        .unwrap();
                for expected_start in (0..rem).step_by(height) {
                    let (_, top_c, _, row_start, chunk_h, mut chunk_cols) =
                        queue.pop_chunk(&active).unwrap();
                    assert_eq!(row_start, expected_start);
                    let (bounded, bad_col) = with_fma(
                        #[inline(always)]
                        || {
                            coop_solve_and_pack_chunk(
                                &top_c,
                                Some(&packed),
                                CHOL_NB + row_start,
                                chunk_h,
                                &mut chunk_cols,
                                &mut local_pack,
                            )
                        },
                    )
                    .unwrap();
                    assert!(bounded && bad_col == usize::MAX);
                }
                assert!(queue.pop_chunk(&active).is_none());
            }
            same(&panel, &expected);
        }
    }

    #[test]
    fn packed_panels_match_column_order_including_fringe_and_zero_coefficients() {
        use crate::cholesky::{factor_panel_column, tile};
        for n in [
            4,
            7,
            8,
            9,
            10,
            11,
            12,
            16,
            17,
            22,
            23,
            31,
            32,
            CHOL_NB,
            CHOL_NB + 1,
            CHOL_NB + 13,
        ] {
            let width = n.min(CHOL_NB);
            let mut a = Mat::from_fn(n, width, panel_entry);
            for zeros in [false, true] {
                if zeros {
                    let j = width - 3;
                    for k in 0..j {
                        a[(j, k)] = 0.;
                    }
                    a[(n - 1, 0)] = -1.;
                    a[(n - 1, j)] = -0.;
                }
                let src = a.try_as_col_major_slice().unwrap();
                let mut expected = src.to_vec();
                for j in 0..width {
                    let (left, right) = expected.split_at_mut(j * n);
                    factor_panel_column(left, n, &mut right[..n], j, 7 + j).unwrap();
                }
                let mut narrow = src.to_vec();
                let mut paired = src.to_vec();
                tile::factor::<4>(None, &mut narrow, n, width, 7).unwrap();
                tile::factor::<8>(None, &mut paired, n, width, 7).unwrap();
                for actual in [narrow, paired] {
                    assert!(
                        actual
                            .iter()
                            .zip(&expected)
                            .all(|(a, b)| a.to_bits() == b.to_bits()),
                        "n={n} zeros={zeros}"
                    );
                }
                if n == width {
                    let owned = Cholesky::factor(a.as_ref()).unwrap();
                    let mut packed = a.clone();
                    let mut ws = Workspace::new();
                    Cholesky::factor_in_place(packed.as_mut(), Par::Seq, &mut ws).unwrap();
                    if n <= super::super::CHOL_SMALL_THRESHOLD {
                        assert_eq!(ws.capacity_bytes(), 0);
                    }
                    for j in 0..n {
                        for i in 0..n {
                            let want = if i < j { 0. } else { expected[j * n + i] };
                            assert_eq!(
                                packed[(i, j)].to_bits(),
                                want.to_bits(),
                                "packed n={n} zeros={zeros} ({i},{j})"
                            );
                            assert_eq!(
                                owned.lower_factor()[(i, j)].to_bits(),
                                want.to_bits(),
                                "n={n} zeros={zeros} ({i},{j})"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn private_input_errors_precede_overflow_and_failed_pivots() {
        let n = 8;
        let mut a = Mat::from_fn(n, n, panel_entry);
        a[(0, 0)] = 0.25;
        a[(n - 1, 0)] = f64::MAX;
        a[(5, 5)] = -1.;
        // The first tile succeeds on top but overflows below it.
        assert_eq!(
            Cholesky::factor(a.as_ref()).unwrap_err(),
            super::super::column_overflow(0)
        );
        assert_eq!(
            Cholesky::factor_in_place(a.clone().as_mut(), Par::Seq, &mut Workspace::new())
                .unwrap_err(),
            super::super::column_overflow(0)
        );
        for (i, j) in [(3, 1), (7, 1), (6, 5), (7, 7)] {
            let mut bad = a.clone();
            bad[(i, j)] = f64::NAN;
            assert_eq!(
                Cholesky::factor(bad.as_ref()).unwrap_err(),
                Error::NonFiniteInput {
                    name: "a".into(),
                    index: j * n + i
                }
            );
        }
    }

    #[test]
    fn packed_validation_precedes_mutation_across_stack_and_panel_boundaries() {
        use linearspan_core::{MatMut, MatRef};
        let poison = f64::from_bits(f64::NAN.to_bits() + 37);
        let mut ws = Workspace::new();
        for n in [3, 7, 15, 16, 17, 22, 23, 31, 32, 33, 65, 97] {
            let mut data = vec![poison; n * n + 3];
            for j in 0..n {
                for i in j..n {
                    data[j * n + i] = panel_entry(i, j);
                }
            }
            for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
                let index = n + n - 1;
                data[index] = bad;
                data[2 * n + 2] = f64::NAN;
                let before = data.clone();
                let err = Error::NonFiniteInput {
                    name: "a".into(),
                    index,
                };
                let src = MatRef::from_strided_slice(&data, n, n, 1, n).unwrap();
                assert_eq!(Cholesky::factor(src).unwrap_err(), err);
                let view = MatMut::from_strided_slice_mut(&mut data, n, n, 1, n).unwrap();
                assert_eq!(
                    Cholesky::factor_in_place(view, Par::Seq, &mut ws).unwrap_err(),
                    err
                );
                assert!(
                    data.iter()
                        .zip(before)
                        .all(|(a, b)| a.to_bits() == b.to_bits())
                );
            }
        }
    }

    #[test]
    fn short_updates_match_blas_with_dirty_scratch_and_ignored_upper() {
        use linearspan_blas::blas3::syrk_lower_into;
        let poison = f64::from_bits(f64::NAN.to_bits() + 73);
        let mut ws = Workspace::new();
        for n in [
            super::ROWS,
            super::ROWS + 1,
            CHOL_NB - 1,
            CHOL_NB,
            CHOL_NB + 1,
            2 * CHOL_NB - 7,
            super::MIN_TRAIL,
            super::PARALLEL_MIN - 1,
        ] {
            let left = Mat::from_fn(n, CHOL_NB, |i, j| match (i + 3 * j) % 11 {
                0 => -0.,
                1 => f64::from_bits(3),
                2 => -1. / 3.,
                _ => ((i + 1) * (j + 2)) as f64 / 2048.,
            });
            let mut expected = Mat::from_fn(n, n, |i, j| {
                if i < j {
                    poison
                } else if i % 5 == 0 {
                    -0.
                } else {
                    1. + (i * j) as f64 / 17.
                }
            });
            let mut actual = expected.clone();
            syrk_lower_into(
                1.,
                expected.as_mut(),
                -1.,
                left.as_ref(),
                Par::Seq,
                &mut Workspace::new(),
            )
            .unwrap();
            let slots = n.next_multiple_of(super::ROWS) * CHOL_NB;
            let mut frame = ws
                .try_scope(Workspace::bytes_for::<f64>(slots).unwrap())
                .unwrap();
            frame
                .reborrow()
                .try_alloc::<f64>(slots)
                .unwrap()
                .0
                .fill(poison);
            let mut panel = Mat::from_fn(CHOL_NB + n, CHOL_NB, |i, j| {
                if i < CHOL_NB {
                    poison
                } else {
                    left[(i - CHOL_NB, j)]
                }
            });
            super::update(
                actual.as_mut(),
                panel.as_mut(),
                CHOL_NB,
                Par::Seq,
                frame,
                true,
            )
            .unwrap();
            for j in 0..n {
                for i in 0..n {
                    assert_eq!(
                        expected[(i, j)].to_bits(),
                        actual[(i, j)].to_bits(),
                        "n={n} i={i} j={j}"
                    );
                }
            }
        }
    }

    #[test]
    fn short_update_keeps_error_order_and_rejects_before_writing() {
        let n = CHOL_NB + 1;
        let mut left = Mat::from_fn(CHOL_NB + n, CHOL_NB, |_, _| 1.);
        let mut target = Mat::identity(n, n);
        let mut ws = Workspace::new();
        let slots = n.next_multiple_of(super::ROWS) * CHOL_NB;
        let mut frame = ws
            .try_scope(Workspace::bytes_for::<f64>(slots).unwrap())
            .unwrap();
        target[(n - 1, 2)] = f64::INFINITY;
        left[(CHOL_NB + n - 1, 3)] = f64::NEG_INFINITY;
        let old = target.clone();
        assert_eq!(
            super::update(
                target.as_mut(),
                left.as_mut(),
                CHOL_NB,
                Par::Seq,
                frame.reborrow(),
                true
            )
            .unwrap_err(),
            super::super::column_overflow(CHOL_NB + 3)
        );
        assert_eq!(
            target.as_ref().as_storage_slice(),
            old.as_ref().as_storage_slice()
        );
        left[(CHOL_NB + n - 1, 3)] = 1.;
        assert_eq!(
            super::update(
                target.as_mut(),
                left.as_mut(),
                CHOL_NB,
                Par::Seq,
                frame,
                true
            )
            .unwrap_err(),
            Error::NonFiniteInput {
                name: "c".into(),
                index: 3 * n - 1
            }
        );
        assert_eq!(
            target.as_ref().as_storage_slice(),
            old.as_ref().as_storage_slice()
        );
    }

    #[test]
    fn tall_panel_matches_column_recurrence_down_to_signed_zeros() {
        for rem in [
            1, 7, 8, 9, 16, 17, 25, 31, 32, 33, 39, 40, 47, 48, 49, 57, 79, 80, 81,
        ] {
            let height = CHOL_NB + rem;
            for zeros in [false, true] {
                let mut expected = Mat::from_fn(height, CHOL_NB, panel_entry);
                if zeros {
                    expected[(1, 0)] = -0.;
                    expected[(height - 1, 0)] = -1.;
                    expected[(height - 1, 1)] = -0.;
                }
                expected[(height - 2, 0)] = f64::from_bits(3);
                let mut actual = expected.clone();
                cholesky_unblocked_in_place(expected.as_mut(), 7).unwrap();
                let ld = height + 3;
                let poison = f64::from_bits(f64::NAN.to_bits() + 81);
                let mut data = vec![poison; ld * CHOL_NB + 1];
                let mut padded = linearspan_core::MatMut::from_strided_slice_mut(
                    &mut data[1..],
                    height,
                    CHOL_NB,
                    1,
                    ld,
                )
                .unwrap();
                padded.copy_from(actual.as_ref()).unwrap();
                let mut ws = Workspace::new();
                let len = CHOL_NB * CHOL_NB;
                let mut frame = ws
                    .try_scope(Workspace::bytes_for::<f64>(len).unwrap())
                    .unwrap();
                frame
                    .reborrow()
                    .try_alloc::<f64>(len)
                    .unwrap()
                    .0
                    .fill(poison);
                if rem >= super::ROWS {
                    let mut packed =
                        vec![[[poison; super::ROWS]; CHOL_NB]; rem.div_ceil(super::ROWS)];
                    super::factor_and_pack(padded, 7, Some(frame), Some(&mut packed)).unwrap();
                    for (b, block) in packed.iter().enumerate() {
                        for (j, col) in block.iter().enumerate() {
                            for (r, &v) in col.iter().enumerate() {
                                let row = CHOL_NB + b * super::ROWS + r;
                                if row < height {
                                    assert_eq!(
                                        v.to_bits(),
                                        expected[(row, j)].to_bits(),
                                        "pack rem={rem} row={row} j={j} zeros={zeros}"
                                    );
                                } else {
                                    assert_eq!(v, 0.);
                                }
                            }
                        }
                    }
                } else {
                    factor_panel(padded, 7, Some(frame)).unwrap();
                }

                factor_panel(actual.as_mut(), 7, None).unwrap();
                for j in 0..CHOL_NB {
                    let col = &data[1 + j * ld..1 + (j + 1) * ld];
                    assert!(
                        col[height..]
                            .iter()
                            .all(|x| x.to_bits() == poison.to_bits())
                    );
                    for (i, &v) in col[..height].iter().enumerate() {
                        assert_eq!(
                            v.to_bits(),
                            expected[(i, j)].to_bits(),
                            "padded rem={rem} i={i} j={j} zeros={zeros}"
                        );
                        assert_eq!(
                            actual[(i, j)].to_bits(),
                            expected[(i, j)].to_bits(),
                            "rem={rem} i={i} j={j}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn first_overflow_below_the_diagonal_block_precedes_a_later_bad_pivot() {
        let n = CHOL_NB + 39;
        for d in [4., -1.] {
            let mut a = Mat::from_fn(n, n, panel_entry);
            a[(0, 0)] = 0.25;
            a[(n - 1, 0)] = f64::MAX;
            a[(3, 3)] = d;
            let err = Error::NumericalInstability {
                detail: "cholesky column 0 overflowed during pivot division".to_owned(),
            };
            let mut trouble = a.clone();
            let rem = n - CHOL_NB;
            let mut c = Mat::identity(rem, rem);
            c[(rem - 1, 0)] = f64::INFINITY;
            let old = c.clone();
            let mut ws = Workspace::new();
            let entries = rem.next_multiple_of(super::ROWS) * CHOL_NB + CHOL_NB * CHOL_NB;
            let scratch = ws
                .try_scope(Workspace::bytes_for::<f64>(entries).unwrap())
                .unwrap();
            assert_eq!(
                super::update(
                    c.as_mut(),
                    trouble.as_mut().subcols_mut(0, CHOL_NB).unwrap(),
                    CHOL_NB,
                    Par::Seq,
                    scratch,
                    false
                )
                .unwrap_err(),
                super::super::column_overflow(CHOL_NB)
            );
            assert_eq!(
                c.as_ref().as_storage_slice(),
                old.as_ref().as_storage_slice()
            );
            assert_eq!(Cholesky::factor(a.as_ref()).unwrap_err(), err);
            assert_eq!(
                Cholesky::factor_in_place(a.as_mut(), Par::Threads(4), &mut Workspace::new())
                    .unwrap_err(),
                err
            );
        }
    }

    #[test]
    fn row_major_validation_and_mirroring_preserve_order_and_padding() {
        use linearspan_core::MatMut;
        let marker = f64::from_bits(f64::NAN.to_bits() + 57);
        for n in [1, 7, 8, 9, 15, 16, 17, 81, 95, 96, 97, 193, 257] {
            let a = Mat::from_fn(n, n, panel_entry);
            let expected = Cholesky::factor_with_par(a.as_ref(), Par::Seq).unwrap();
            let ld = n + 3;
            let mut data = vec![marker; n * ld];
            for i in 0..n {
                for j in 0..=i {
                    data[i * ld + j] = a[(i, j)];
                }
            }
            let mut ws = Workspace::new();
            if n > 2 {
                data[(n - 1) * ld] = f64::INFINITY;
                data[ld + 1] = f64::NEG_INFINITY;
                let before = data.clone();
                let row = MatMut::from_strided_slice_mut(&mut data, n, n, ld, 1).unwrap();
                let err = Cholesky::factor_in_place(row, Par::Seq, &mut ws).unwrap_err();
                assert_eq!(
                    err,
                    Error::NonFiniteInput {
                        name: "a".to_owned(),
                        index: n - 1
                    }
                );
                assert!(
                    data.iter()
                        .zip(before)
                        .all(|(x, y)| x.to_bits() == y.to_bits())
                );
                data[(n - 1) * ld] = a[(n - 1, 0)];
                data[ld + 1] = a[(1, 1)];
            }
            let row = MatMut::from_strided_slice_mut(&mut data, n, n, ld, 1).unwrap();
            Cholesky::factor_in_place(row, Par::Threads(4), &mut ws).unwrap();
            for (i, r) in data.chunks_exact(ld).enumerate() {
                for (j, x) in r[..n].iter().enumerate() {
                    assert_eq!(
                        x.to_bits(),
                        expected.lower_factor()[(i, j)].to_bits(),
                        "n={n} at ({i},{j})"
                    );
                }
                assert!(r[n..].iter().all(|v| v.to_bits() == marker.to_bits()));
            }
        }
    }

    #[test]
    fn fused_l2_panels_handles_wide_tail_slabs_beyond_48_columns() {
        // Regression test for `wb > 48` (which occurs in `factor_prefix` for `N >= 5377`):
        // verify 3 fused panel updates (`s = 0..3`) across a `1157 x 113` wide tail slab
        // (`wb = 113 = 48 + 48 + 17`, `19 > RHS_GROUPS = 8` groups) match sequential
        // `strip_panel` bitwise (`0` ULP) across all `113` columns, including `48..113`.
        let sub_n: usize = 1157;
        let wb: usize = 113;
        let col_off = 3 * CHOL_NB; // `col_off >= 3 * 48` so steps `0, 1, 2` update this slab
        let total_strips = sub_n.div_ceil(super::ROWS);

        let mut packs: Vec<Vec<super::Panel>> = (0..3)
            .map(|step_id| {
                let rows = sub_n - (step_id + 1) * CHOL_NB;
                let left = Mat::from_fn(rows, CHOL_NB, |i, j| {
                    (((i * 31 + j * 17 + step_id * 53 + 7) % 251) as f64 - 125.0) / 256.0
                });
                let mut buf = vec![[[0.0; super::ROWS]; CHOL_NB]; rows.div_ceil(super::ROWS)];
                super::pack(left.as_ref(), &mut buf, 0).unwrap();
                buf
            })
            .collect();

        let init = Mat::from_fn(sub_n, wb, |i, j| {
            let g_col = col_off + j;
            if i < g_col {
                f64::NAN // strict upper entries above diagonal must never be touched!
            } else if i == g_col {
                16.0 + (j % 11) as f64 * 0.25
            } else {
                (((i * 19 + j * 43 + 3) % 199) as f64 - 99.0) / 128.0
            }
        });
        let mut want = init.clone();
        let mut got = init.clone();

        super::with_fma(|| {
            for (step_id, p_vec) in packs.iter().enumerate() {
                let r_base = (step_id + 1) * CHOL_NB;
                super::strip_panel(&mut want.as_mut(), p_vec, r_base, col_off - r_base).unwrap();
            }
            let slices: [&[super::Panel]; super::MAX_FUSE_STEPS] = [
                packs[0].as_slice(),
                packs[1].as_slice(),
                packs[2].as_slice(),
                &[],
            ];
            super::apply_fused_l2_panels(
                &mut got.as_mut(),
                &slices,
                3,
                0,
                col_off,
                total_strips,
                super::ROW_TILE_STRIPS,
            )
            .unwrap();
        });
        packs.clear();

        for j in 0..wb {
            let g_col = col_off + j;
            // Confirm columns `48..113` actually changed from `init`!
            assert_ne!(
                want[(g_col, j)].to_bits(),
                init[(g_col, j)].to_bits(),
                "fixture must modify column {j}"
            );
            for i in 0..sub_n {
                if i < g_col {
                    assert!(got[(i, j)].is_nan(), "strict upper touched at ({i}, {j})");
                } else {
                    assert_eq!(
                        got[(i, j)].to_bits(),
                        want[(i, j)].to_bits(),
                        "wide fused L2 mismatch at ({i}, {j}) (wb={wb})"
                    );
                }
            }
        }
    }

    #[test]
    fn chol_dag_workers_is_smoothly_monotone_without_cliffs() {
        assert_eq!(super::PARALLEL_MIN, 9 * CHOL_NB);
        for par in [Par::Seq, Par::Threads(2), Par::Threads(4), Par::Threads(8)] {
            let mut prev = 1_usize;
            for n in 1..=2048_usize {
                let cur = super::dag_workers(n, true, par);
                assert!(
                    cur >= prev && cur - prev <= 1,
                    "Cholesky dag_workers jump for {par:?} at n={n}: {prev} -> {cur}"
                );
                prev = cur;
            }
        }
    }
}
