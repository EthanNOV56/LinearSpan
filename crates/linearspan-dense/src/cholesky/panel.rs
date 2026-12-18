//! Tall Cholesky panels, parallel Schur updates and the diagonal dominance certificate.
use std::sync::{
    Mutex, OnceLock,
    atomic::{AtomicBool, Ordering},
};

use super::{CHOL_NB, cholesky_unblocked_in_place};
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

/// Reserve all vectors, packing space and any detached panel before
/// altering the matrix.
pub(super) fn scratch(
    ws: &mut Workspace,
    n: usize,
    col_major: bool,
    par: Par,
) -> Result<(&mut [f64], WorkspaceFrame<'_>, bool)> {
    let vectors = Workspace::bytes_for::<f64>(3 * n)?;
    let pipeline = n >= PARALLEL_MIN && col_major && par.partition_budget() > 1;
    let rem = n.saturating_sub(CHOL_NB);
    // The shared pack and the BLAS scratch for the short tail never overlap.
    let packing = if pipeline {
        let packed = Workspace::bytes_for::<f64>(rem.next_multiple_of(ROWS) * CHOL_NB)?;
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
    factor_and_pack(panel, offset, scratch, None)
}

/// Only a complete panel followed by a short sequential update
/// supplies a pack. On a column restart, pack the solved rows afterwards.
fn factor_and_pack(
    mut panel: MatMut<'_, f64>,
    offset: usize,
    scratch: Option<WorkspaceFrame<'_>>,
    packed: Option<&mut [Panel]>,
) -> Result<()> {
    let width = panel.ncols();
    let rem = panel.nrows() - width;
    let unblocked = |mut panel: MatMut<'_, f64>, packed: Option<&mut [Panel]>| -> Result<()> {
        cholesky_unblocked_in_place(panel.reborrow_mut(), offset)?;
        if let Some(data) = packed {
            pack(panel.as_ref().subrows(width, rem)?, data, offset)?;
        }
        Ok(())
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
        return Ok(());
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
        solve_rows(top, rhs)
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
const ROWS: usize = 8;
const COLS: usize = 4;
const STRIP: usize = 24;
const MIN_TRAIL: usize = 3 * CHOL_NB;
pub(super) const PARALLEL_MIN: usize = 8 * CHOL_NB;
const _: () =
    assert!(CHOL_NB.is_multiple_of(2 * ROWS) && STRIP.is_multiple_of(COLS) && ROWS == 2 * COLS);
type Rows = [f64; ROWS];
type Panel = [Rows; CHOL_NB];

/// For a short sequential update, solve directly into the shared pack.
/// Write the already solved rectangle back once, validating L21 before C.
fn solve_packed(
    diagonal: &[[f64; CHOL_NB]; CHOL_NB],
    mut rhs: MatMut<'_, f64>,
    data: &mut [Panel],
    offset: usize,
) -> Result<()> {
    let n = rhs.nrows();
    let clean = with_fma(
        #[inline(always)]
        || -> Result<bool> {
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
            // Only the last strip may need private zero padding. Its
            // inactive lanes stay zero under finite solves.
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
            // Scan the contiguous pack once. Only a failure needs the
            // column-major traversal to report the first overflowing column.
            Ok(data
                .as_flattened()
                .as_flattened()
                .iter()
                .fold(true, |ok, x| ok & x.is_finite()))
        },
    )?;
    if !clean {
        validate_finite_mat_named("a", rhs.as_ref()).map_err(|e| update_error(e, offset, n))?;
    }
    Ok(())
}

/// Store each eight-row strip in increasing panel-column order. Zero
/// padding is private to this pack and never reads matrix padding.
fn pack(left: MatRef<'_, f64>, data: &mut [Panel], offset: usize) -> Result<()> {
    let Some((x, ld)) = left.try_strided_col_major() else {
        return Err(column_error());
    };
    let rows = left.nrows();
    // Check each strip during packing. On overflow recover the first
    // failing division in column order before updating the trailing block.
    if !with_fma(
        #[inline(always)]
        || {
            let mut valid = true;
            for (b, block) in data.iter_mut().enumerate() {
                let r = b * ROWS;
                if r + ROWS <= rows {
                    for (col, dst) in block.iter_mut().enumerate() {
                        let start = col * ld + r;
                        dst.copy_from_slice(&x[start..start + ROWS]);
                        valid &= dst.iter().fold(true, |ok, x| ok & x.is_finite());
                    }
                } else {
                    for (col, dst) in block.iter_mut().enumerate() {
                        let start = col * ld + r;
                        dst[..rows - r].copy_from_slice(&x[start..start + rows - r]);
                        dst[rows - r..].fill(0.);
                        valid &= dst.iter().fold(true, |ok, x| ok & x.is_finite());
                    }
                }
            }

            valid
        },
    ) {
        validate_finite_mat_named("a", left).map_err(|e| update_error(e, offset, rows))?;
    }
    Ok(())
}

/// Use the same packed rows on both sides. Like the full rank update, start
/// each dot at positive zero, fuse in column order and round once before
/// subtracting from the old entry. This includes the sign of an exact zero.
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

/// A full diagonal tile starts at either half of an eight-row strip.
/// Only these active suffixes are written, leaving the upper half alone.
#[inline(always)]
fn store_diagonal<const START: usize>(cols: [&mut [f64]; COLS], block: [Rows; COLS]) {
    for (j, (column, values)) in cols.into_iter().zip(block).enumerate() {
        let y = &mut column.as_chunks_mut::<ROWS>().0[0];
        for i in START + j..ROWS {
            y[i] -= values[i];
        }
    }
}

/// Update only active cells. Interior tiles are contiguous, and diagonal
/// tiles, the last rows and the last columns use the same dots with a mask.
#[inline(always)]
fn strip(mut target: MatMut<'_, f64>, data: &[Panel], start: usize) -> Result<bool> {
    let n = target.nrows();
    for j in (0..target.ncols()).step_by(COLS) {
        let col = start + j;
        let right = &data[col / ROWS];
        let part = col % ROWS / COLS;
        let full = target.ncols() - j >= COLS;
        for (idx, left) in data.iter().enumerate().skip(col / ROWS) {
            let row = idx * ROWS;
            if full && row + ROWS <= n {
                let dst = target
                    .col_slices_4_mut(row, j, ROWS)
                    .ok_or_else(column_error)?;
                // Share the full products across masks. Apply the triangular
                // restriction only when writing back active entries.
                let block = product(left, right, part);
                if row > col {
                    for (column, values) in dst.into_iter().zip(block) {
                        let y = &mut column.as_chunks_mut::<ROWS>().0[0];
                        for i in 0..ROWS {
                            y[i] -= values[i];
                        }
                    }
                } else if row == col {
                    store_diagonal::<0>(dst, block);
                } else {
                    store_diagonal::<COLS>(dst, block);
                }
            } else {
                let block = product(left, right, part);
                for (c, values) in block.iter().take(target.ncols() - j).enumerate() {
                    for (i, &v) in values
                        .iter()
                        .take(n - row)
                        .enumerate()
                        .skip((col + c).saturating_sub(row))
                    {
                        target[(row + i, j + c)] -= v;
                    }
                }
            }
        }
    }
    // The first strip feeds factor_panel immediately. Check all other
    // columns here while hot, before they become C in the next rank update.
    if start == 0 {
        return Ok(true);
    }
    let Some((src, ld)) = target.as_ref().try_strided_col_major() else {
        return Err(column_error());
    };
    Ok((0..target.ncols()).all(|j| {
        src[j * ld + start + j..j * ld + n]
            .iter()
            .fold(true, |ok, x| ok & x.is_finite())
    }))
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

/// Split the initial solve into independent row strips just like
/// subsequent panels, omitting the update from a preceding panel.
/// The first advance packs and checks all solved rows in column order.
fn first_panel(mut panel: MatMut<'_, f64>, par: Par) -> Result<()> {
    let n = panel.nrows();
    let mut top = [[0.; CHOL_NB]; CHOL_NB];
    if !start_rows(&mut panel, None, &mut top)? {
        return cholesky_unblocked_in_place(panel, 0);
    }
    let mut views = [const { None }; CHOL_NB];
    let solves = Solves::new(&top, panel, &mut views)?;
    let workers = par.partition_budget().min(32).min(n / CHOL_NB);
    execute_chunks(par, workers, 1, |_, _| solves.run(n, None));
    Ok(())
}

/// Return the offset of the last solved panel. Keep the initial solve
/// and all large updates in the same batch. An existing batch already
/// supplies the active worker budget.
pub(super) fn factor_prefix(
    mut a: MatMut<'_, f64>,
    par: Par,
    mut scratch: WorkspaceFrame<'_>,
) -> Result<usize> {
    let n = a.nrows();
    par.with_batch(|batch| {
        batch.run(|_| {
            first_panel(a.reborrow_mut().subcols_mut(0, CHOL_NB)?, par)?;
            let mut k = 0;
            while n - k >= CHOL_NB + MIN_TRAIL {
                let rem = n - k - CHOL_NB;
                let block = a.reborrow_mut().submatrix_mut(k + CHOL_NB, k, rem, n - k)?;
                let (left, trail) = block.split_at_col_mut(CHOL_NB)?;
                advance(trail, left.as_ref(), par, scratch.reborrow(), k)?;
                k += CHOL_NB;
            }
            Ok(k)
        })
    })
}

type Square = [[f64; CHOL_NB]; CHOL_NB];

/// Try just the next diagonal block in private storage. A disputed pivot
/// or zero coefficient falls back to the existing column restart with
/// the complete, untouched panel, preserving the first numerical error.
fn start_rows(
    target: &mut MatMut<'_, f64>,
    data: Option<&[Panel]>,
    top: &mut Square,
) -> Result<bool> {
    for (j, col) in top.iter_mut().enumerate() {
        col[j..].copy_from_slice(
            target
                .col_slice_mut(j, j, CHOL_NB - j)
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
            .col_slice_mut(j, j, CHOL_NB - j)
            .ok_or_else(column_error)?
            .copy_from_slice(&col[j..]);
    }
    Ok(true)
}

/// Below this diagonal block rows are independent. Each entry receives
/// the same rounded rank update before its ordered triangular solve.
#[inline(always)]
fn update_rows(top: &Square, data: Option<&[Panel]>, start: usize, mut cols: Segment<'_>) {
    let mut block = [[0.; ROWS]; CHOL_NB];
    let n = cols[0].len();
    for i in (0..n).step_by(ROWS) {
        let width = (n - i).min(ROWS);
        for (q, columns) in cols.as_chunks_mut::<COLS>().0.iter_mut().enumerate() {
            let j = q * COLS;
            let mut tile = if let Some(data) = data {
                product(&data[(start + i) / ROWS], &data[j / ROWS], j % ROWS / COLS)
            } else {
                [[0.; ROWS]; COLS]
            };
            for (dst, src) in tile.iter_mut().zip(&*columns) {
                let mut x = [0.; ROWS];
                if width == ROWS {
                    x = src.as_chunks::<ROWS>().0[i / ROWS];
                } else {
                    x[..width].copy_from_slice(&src[i..i + width]);
                }
                // Keep one fixed-width subtraction for all lanes. In
                // the first panel x - (+0) preserves every finite x,
                // including either sign of zero.
                for r in 0..ROWS {
                    dst[r] = x[r] - dst[r];
                }
            }
            let solved = super::tile::solve_strip(top, &mut block, j, tile);
            for (dst, src) in columns.iter_mut().zip(solved) {
                if width == ROWS {
                    dst.as_chunks_mut::<ROWS>().0[i / ROWS] = src;
                } else {
                    dst[i..i + width].copy_from_slice(&src[..width]);
                }
            }
        }
    }
}

type Segment<'a> = [&'a mut [f64]; CHOL_NB];

struct Solves<'a> {
    top: &'a Square,
    rows: Mutex<Segment<'a>>,
}

impl<'a> Solves<'a> {
    /// Each column has its own disjoint storage span. Borrow the active
    /// suffix of each one, even for a padded or transposed view.
    fn new<'m>(
        top: &'a Square,
        mut panel: MatMut<'m, f64>,
        views: &'a mut [Option<MatMut<'m, f64>>; CHOL_NB],
    ) -> Result<Self> {
        let rem = panel.nrows() - CHOL_NB;
        for entry in &mut *views {
            let (col, rest) = panel.split_at_col_mut(1)?;
            *entry = Some(col);
            panel = rest;
        }
        let mut rows: Segment<'_> = std::array::from_fn(|_| &mut [][..]);
        for (dst, src) in rows.iter_mut().zip(views.iter_mut().flatten()) {
            *dst = src
                .col_slice_mut(CHOL_NB, 0, rem)
                .ok_or_else(column_error)?;
        }
        Ok(Self {
            top,
            rows: Mutex::new(rows),
        })
    }

    /// Give each worker a different group of complete row strips.
    /// Only the final group can end in a partial strip.
    fn take(&self, n: usize) -> Option<(usize, Segment<'a>)> {
        let mut rows = self.rows.lock().unwrap_or_else(|e| e.into_inner());
        let rem = rows[0].len();
        if rem == 0 {
            return None;
        }
        // A short update would otherwise leave only one or two
        // claims by the time the diagonal block becomes available.
        let height = if n < 4 * CHOL_NB {
            CHOL_NB / 2
        } else {
            CHOL_NB
        };
        let part = std::array::from_fn(|j| {
            let (chunk, rest) = std::mem::take(&mut rows[j]).split_at_mut(rem.min(height));
            rows[j] = rest;
            chunk
        });
        Some((n - rem, part))
    }

    fn run(&self, n: usize, data: Option<&[Panel]>) {
        while let Some((start, columns)) = self.take(n) {
            with_fma(
                #[inline(always)]
                || update_rows(self.top, data, start, columns),
            );
        }
    }
}

/// The first worker starts the next panel. While it factors that
/// diagonal block, other workers update trailing columns. For shorter
/// updates they help finish the panel as soon as its diagonal is ready.
/// No worker waits for publication or shares writable output.
fn advance(
    mut target: MatMut<'_, f64>,
    left: MatRef<'_, f64>,
    par: Par,
    scratch: WorkspaceFrame<'_>,
    offset: usize,
) -> Result<()> {
    let n = target.ncols();
    // Even the shortest update has at least four half-panel row
    // groups. Keep a full team available for its remaining solve.
    let workers = par.partition_budget().min(32).min((n / CHOL_NB).max(4));
    let (buf, _) = scratch.try_alloc::<f64>(n.next_multiple_of(ROWS) * CHOL_NB)?;
    let data = buf.as_chunks_mut::<ROWS>().0.as_chunks_mut::<CHOL_NB>().0;
    pack(left, data, offset)?;
    let next = offset + CHOL_NB;
    // The first CHOL_NB columns need both an update and a solve,
    // about three panel widths of work at the average column cost.
    // Zeros in the leading column often trigger the column restart on
    // banded matrices. Avoid speculatively updating the diagonal twice.
    let share = n <= (3 * workers - 1) * CHOL_NB
        && !target
            .col_slice_mut(1, 0, CHOL_NB - 1)
            .ok_or_else(column_error)?
            .contains(&0.);
    let mut top = [[0.; CHOL_NB]; CHOL_NB];
    let mut views = [const { None }; CHOL_NB];
    let ready = OnceLock::<Solves<'_>>::new();
    let queue = Mutex::new((
        Some(target.reborrow_mut()),
        share.then_some((&mut top, &mut views)),
    ));
    let result = Mutex::new(Ok(()));
    let finite = AtomicBool::new(true);
    let work = || -> Result<()> {
        let mut pending = share;
        loop {
            if pending && let Some(solves) = ready.get() {
                solves.run(n, Some(data));
                pending = false;
            }
            let (col, mut part, first) = {
                let mut q = queue.lock().unwrap_or_else(|e| e.into_inner());
                let Some(target) = q.0.take() else {
                    return Ok(());
                };
                let col = n - target.ncols();
                let width = if col == 0 {
                    CHOL_NB
                } else {
                    let width = if n < 4 * CHOL_NB {
                        ROWS
                    } else if n <= PARALLEL_MIN {
                        2 * ROWS
                    } else {
                        STRIP
                    };
                    width.min(target.ncols())
                };
                let (part, rest) = target.split_at_col_mut(width)?;
                if !rest.is_empty() {
                    q.0 = Some(rest);
                }
                (col, part, q.1.take())
            };
            if let Some((top, views)) = first
                && start_rows(&mut part, Some(data), top)?
            {
                let solves = Solves::new(top, part, views)?;
                ready.set(solves).map_err(|_| column_error())?;
                continue;
            }
            let clean = with_fma(
                #[inline(always)]
                || strip(part.reborrow_mut(), data, col),
            )?;
            if col == 0 {
                // Only this task can encounter a numerical failure. Finish
                // the rank update even if its subsequent panel solve fails.
                if let Err(e) = factor_panel(part, next, None) {
                    *result.lock().unwrap_or_else(|e| e.into_inner()) = Err(e);
                }
            } else if !clean {
                finite.store(false, Ordering::Relaxed);
            }
        }
    };
    execute_chunks(par, workers, 1, |_, _| {
        if let Err(e) = work() {
            *result.lock().unwrap_or_else(|e| e.into_inner()) = Err(e);
        }
    });
    // The first update sees the caller-validated lower triangle. Every
    // subsequent update sees a checked tail. If the new tail is nonfinite,
    // preserve the serial order of failures across the panel, solved L21 and C.
    result.into_inner().unwrap_or_else(|e| e.into_inner())?;
    if !finite.into_inner() {
        let rem = n - CHOL_NB;
        let tail = target.as_ref().subrows(CHOL_NB, rem)?;
        let (solved, c) = tail.split_at_col(CHOL_NB)?;
        validate_finite_mat_named("a", solved).map_err(|e| update_error(e, next, rem))?;
        crate::validate_finite_lower_mat_named("c", c)?;
    }
    Ok(())
}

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
        use super::{ROWS, Solves, start_rows, update_rows};
        use linearspan_blas::blas1::with_fma;

        // Both claim sizes end in a one-row tail. The original upper
        // triangle is poisoned and must stay untouched, even on restart.
        for (n, height) in [(3 * CHOL_NB + 1, CHOL_NB / 2), (4 * CHOL_NB + 1, CHOL_NB)] {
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
                assert!(!start_rows(&mut failed.as_mut(), Some(&packed), &mut top).unwrap());
                same(&failed, &old);
            }

            let mut expected = panel.clone();
            factor_panel(expected.as_mut(), 0, None).unwrap();
            let mut first = panel.clone();
            super::first_panel(first.as_mut(), Par::Threads(4)).unwrap();
            same(&first, &expected);
            assert!(start_rows(&mut panel.as_mut(), Some(&packed), &mut top).unwrap());
            let mut views = [const { None }; CHOL_NB];
            let solves = Solves::new(&top, panel.as_mut(), &mut views).unwrap();
            for expected_start in (CHOL_NB..n).step_by(height) {
                let (start, rows) = solves.take(n).unwrap();
                assert_eq!(start, expected_start);
                with_fma(
                    #[inline(always)]
                    || update_rows(solves.top, Some(&packed), start, rows),
                );
            }
            assert!(solves.take(n).is_none());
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
}
