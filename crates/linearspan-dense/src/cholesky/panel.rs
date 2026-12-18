//! Tall Cholesky panels, parallel Schur updates and the diagonal dominance certificate.
use std::sync::{
    Mutex,
    atomic::{AtomicBool, Ordering},
};

use super::{CHOL_NB, cholesky_unblocked_in_place};
use linearspan_blas::{
    blas1::with_fma, blas3::syrk_lower_workspace_bytes, trsm_lower_t_right_in_place,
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
    let pipeline = n >= 2 * MIN_TRAIL && col_major && par.partition_budget() > 1;
    let rem = n.saturating_sub(CHOL_NB);
    // The shared pack and the BLAS scratch for the short tail never overlap.
    let packing = if pipeline {
        let packed = Workspace::bytes_for::<f64>(rem.next_multiple_of(ROWS) * CHOL_NB)?;
        packed.max(syrk_lower_workspace_bytes(MIN_TRAIL, CHOL_NB, par)?)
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

/// Factor the small diagonal block on the stack. Its column spans would
/// otherwise overlap the RHS buffer in a column-major panel. The separate
/// block also lets us restart in strict column order on a disputed pivot.
pub(super) fn factor_panel(mut panel: MatMut<'_, f64>, offset: usize) -> Result<()> {
    let width = panel.ncols();
    let rem = panel.nrows() - width;
    // A short rectangle stays on the column path. For the final
    // diagonal block, pack strided columns to use the four-column kernel.
    if rem < 32 && (rem != 0 || width < 4 || panel.try_as_col_major_slice().is_some()) {
        return cholesky_unblocked_in_place(panel, offset);
    }
    let mut tile = [0.; CHOL_NB * CHOL_NB];
    let mut top = MatMut::from_col_major_slice_mut(&mut tile[..width * width], width, width)?;
    for j in 0..width {
        let src = panel
            .col_slice_mut(j, j, width - j)
            .ok_or_else(column_error)?;
        top.col_slice_mut(j, j, width - j)
            .ok_or_else(column_error)?
            .copy_from_slice(src);
    }
    if cholesky_unblocked_in_place(top.reborrow_mut(), offset).is_err() {
        // Earlier divisions below the diagonal block can fail first.
        // The condition probe also needs a complete prefix of columns.
        return cholesky_unblocked_in_place(panel, offset);
    }
    // The column-wise GEMV skips zero coefficients, which can affect the
    // sign of an exactly zero RHS. Keep its rule on such panels.
    if rem != 0
        && tile[..width * width]
            .chunks_exact(width)
            .enumerate()
            .any(|(j, c)| c[j + 1..].iter().fold(false, |hit, x| hit | (*x == 0.0)))
    {
        return cholesky_unblocked_in_place(panel, offset);
    }
    let top = MatRef::from_col_major_slice(&tile[..width * width], width, width)?;
    for (j, col) in tile[..width * width].chunks_exact(width).enumerate() {
        panel
            .col_slice_mut(j, j, width - j)
            .ok_or_else(column_error)?
            .copy_from_slice(&col[j..]);
    }
    if rem == 0 {
        return Ok(());
    }
    // TRSM needs no scratch up to order 64. The following SYRK validates
    // every solved entry before using it or writing the trailing matrix.
    trsm_lower_t_right_in_place(
        top,
        panel.subrows_mut(width, rem)?,
        Par::Seq,
        &mut Workspace::new(),
    )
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
        let mut ordinary = true;
        for (x, r) in blocks.iter().zip(tracked) {
            for t in 0..8 {
                let v = x[t].abs();
                ordinary &= (v == 0.0) | (v >= minimum);
                r[t] += v;
                acc[t] += v;
            }
        }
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
}

// Both the first task (one panel) and later strips start on whole
// groups of four columns. Only the last strip can have a fringe.
const ROWS: usize = 8;
const COLS: usize = 4;
const STRIP: usize = 24;
const MIN_TRAIL: usize = 4 * CHOL_NB;
const _: () = assert!(
    CHOL_NB.is_multiple_of(COLS) && STRIP.is_multiple_of(COLS) && ROWS.is_multiple_of(COLS)
);
type Rows = [f64; ROWS];
type Panel = [Rows; CHOL_NB];

/// Store each eight-row strip in increasing panel-column order. Zero
/// padding is private to this pack and never reads matrix padding.
fn pack(left: MatRef<'_, f64>, data: &mut [Panel], offset: usize) -> Result<()> {
    let Some((x, ld)) = left.try_strided_col_major() else {
        return Err(column_error());
    };
    let rows = left.nrows();
    for (b, block) in data.iter_mut().enumerate() {
        let r = b * ROWS;
        if r + ROWS <= rows {
            for (col, dst) in block.iter_mut().enumerate() {
                let start = col * ld + r;
                dst.copy_from_slice(&x[start..start + ROWS]);
            }
        } else {
            for (col, dst) in block.iter_mut().enumerate() {
                let start = col * ld + r;
                dst[..rows - r].copy_from_slice(&x[start..start + rows - r]);
                dst[rows - r..].fill(0.);
            }
        }
    }
    // On an overflow, identify the first failing division in the original
    // column order before any task can write to the trailing matrix.
    if !with_fma(
        #[inline(always)]
        || {
            data.as_flattened()
                .as_flattened()
                .iter()
                .fold(true, |ok, x| ok & x.is_finite())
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
            let block = product(left, right, part);
            if full && row > col && row + ROWS <= n {
                let dst = target
                    .col_slices_4_mut(row, j, ROWS)
                    .ok_or_else(column_error)?;
                for (column, values) in dst.into_iter().zip(block) {
                    let y = &mut column.as_chunks_mut::<ROWS>().0[0];
                    for i in 0..ROWS {
                        y[i] -= values[i];
                    }
                }
            } else {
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

/// Return the offset of the last solved panel. Keep the first solve and
/// the short tail on the caller, with one pool entry for the intervening
/// updates. An existing batch already supplies the active worker budget.
pub(super) fn factor_prefix(
    mut a: MatMut<'_, f64>,
    par: Par,
    mut scratch: WorkspaceFrame<'_>,
) -> Result<usize> {
    let n = a.nrows();
    factor_panel(a.reborrow_mut().subcols_mut(0, CHOL_NB)?, 0)?;
    par.with_batch(|batch| {
        batch.run(|_| {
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

/// The first worker owns every column of the next panel so its solve
/// can overlap the rest of the update. All workers read the same immutable
/// pack. The queue hands out disjoint columns from longest to shortest.
fn advance(
    mut target: MatMut<'_, f64>,
    left: MatRef<'_, f64>,
    par: Par,
    scratch: WorkspaceFrame<'_>,
    offset: usize,
) -> Result<()> {
    let n = target.ncols();
    let workers = par.partition_budget().min(32).min(n / CHOL_NB);
    let (buf, _) = scratch.try_alloc::<f64>(n.next_multiple_of(ROWS) * CHOL_NB)?;
    let data = buf.as_chunks_mut::<ROWS>().0.as_chunks_mut::<CHOL_NB>().0;
    pack(left, data, offset)?;
    let next = offset + CHOL_NB;
    let queue = Mutex::new(Some(target.reborrow_mut()));
    let result = Mutex::new(Ok(()));
    let finite = AtomicBool::new(true);
    let work = || -> Result<()> {
        loop {
            let (col, mut part) = {
                let mut q = queue.lock().unwrap_or_else(|e| e.into_inner());
                let Some(target) = q.take() else {
                    return Ok(());
                };
                let col = n - target.ncols();
                let width = if col == 0 {
                    CHOL_NB
                } else {
                    STRIP.min(target.ncols())
                };
                let (part, rest) = target.split_at_col_mut(width)?;
                if !rest.is_empty() {
                    *q = Some(rest);
                }
                (col, part)
            };
            let clean = with_fma(
                #[inline(always)]
                || strip(part.reborrow_mut(), data, col),
            )?;
            if col == 0 {
                // Only this task can encounter a numerical failure. Finish
                // the rank update even if its subsequent panel solve fails.
                if let Err(e) = factor_panel(part, next) {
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
    fn parallel_prefix_matches_serial_for_padded_columns_and_fringe() {
        let n = 2 * super::MIN_TRAIL + 5;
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
    fn parallel_probe_reports_panel_failure_before_nonfinite_tail() {
        let n = 2 * super::MIN_TRAIL + 3;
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
    fn packed_panels_match_column_order_including_fringe_and_zero_coefficients() {
        use crate::cholesky::{factor_panel_column, tile};
        for n in [
            4,
            7,
            8,
            9,
            10,
            11,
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
                let mut actual = src.to_vec();
                tile::factor(None, &mut actual, n, width, 7).unwrap();
                assert!(
                    actual
                        .iter()
                        .zip(&expected)
                        .all(|(a, b)| a.to_bits() == b.to_bits()),
                    "n={n} zeros={zeros}"
                );
                if n == width {
                    let owned = Cholesky::factor(a.as_ref()).unwrap();
                    for j in 0..n {
                        for i in 0..n {
                            let want = if i < j { 0. } else { expected[j * n + i] };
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
    fn tall_panel_matches_column_recurrence_down_to_signed_zeros() {
        for rem in [31, 32, 33, 39, 40, 57] {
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
                factor_panel(actual.as_mut(), 7).unwrap();
                for j in 0..CHOL_NB {
                    for i in 0..height {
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
