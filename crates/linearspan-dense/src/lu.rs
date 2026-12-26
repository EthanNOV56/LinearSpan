//! Blocked right-looking partial-pivoting LU factorization ($P A = L U$) and exact
//! power-of-two row/column equilibrated LU ([`EquilibratedLu`]).
//!
//! - The owned path can prearrange rows of a permuted column-dominant
//!   matrix during input copy. Every predicted pivot is verified strictly.
//! - Each column slab solves its unit lower triangular system, then updates
//!   its Schur complement with GEMM (`nb = 48`, compact under Miri).
//! - Guards singularity via $\min_i |U_{ii}| \le n \varepsilon_{\text{mach}} \max_i |U_{ii}|$,
//!   failing closed with [`Error::SingularMatrix`].
//! - Tracks exact permutation cycle parity and computes overflow-safe `(sign, log_abs_det)`
//!   matching `numpy.linalg.slogdet` via the 2176-bit [`ExactAccumulator`].
//! - [`EquilibratedLu`] performs row and column power-of-two equilibration entirely in `i32`
//!   binary exponents before scaling, eliminating intermediate float underflow/overflow even when
//!   rows and columns simultaneously span `1e-300..1e300`.

use std::sync::Mutex;

use linearspan_blas::{
    argmax_abs, blas1::with_fma, trsm_unit_lower_left_in_place, trsm_upper_left_in_place,
    trsv_unit_lower_in_place, trsv_upper_in_place,
};
use linearspan_core::{
    Col, ColMut, ColRef, Error, ExactAccumulator, Execution, Mat, MatMut, MatRef, Par, Result,
    Workspace, WorkspaceFrame, auto_factor_par, auto_gemm_par, execute_chunks, two_prod,
    validate_finite_mat_named, validate_finite_slice_named,
};

use crate::{
    equilibration::{Solve, SolveRange, scaling_lost_bits},
    ilog2_floor_pos, scale_by_pow2_exp, validate_non_empty_square_mat,
};

mod cache;
mod ordering;
mod update;
#[cfg(test)]
mod update_tests;

use cache::{PooledLuMat, take_owned_lu_mat, with_owned_lu_scratch};
use update::{
    copy_finite_into, dag_workers, factor_col_major_dag, fill_permuted_into, panel_width,
    solve_lu_col_major, update_group, update_trailing,
};

/// Inner panel block size for right-looking blocked BLAS-3 LU (compact under Miri).
#[cfg(not(miri))]
const LU_NB: usize = 48;
#[cfg(miri)]
const LU_NB: usize = 16;

/// Maximum outer panel width (`2 * LU_NB = 96`, factored as two `LU_NB` sub-panels).
const MAX_LU_NB: usize = 2 * LU_NB;

/// Dimension-driven outer panel width (`LU_NB = 48` for moderate matrices, `MAX_LU_NB = 96`
/// for `n >= 16 * LU_NB = 768`). Strictly independent of [`Par`] so `1T == 2T == 4T == 8T`
/// remains `0`-ULP identical while halving trailing Schur-complement traffic at large `n`.
#[inline]
const fn outer_lu_nb(n: usize) -> usize {
    #[cfg(miri)]
    {
        let _ = n;
        LU_NB
    }
    #[cfg(not(miri))]
    {
        if n >= 16 * LU_NB { MAX_LU_NB } else { LU_NB }
    }
}

/// Swap rows `r1` and `r2` across columns `col_start..col_end` of `a`.
#[inline]
fn swap_rows_in_cols(
    a: &mut MatMut<'_, f64>,
    r1: usize,
    r2: usize,
    col_start: usize,
    col_end: usize,
) {
    if r1 == r2 || col_start >= col_end {
        return;
    }
    let span = r1.max(r2) + 1;
    if a.is_col_major() {
        for c in col_start..col_end {
            if let Some(col) = a.col_slice_mut(0, c, span) {
                col.swap(r1, r2);
            }
        }
        return;
    }
    for c in col_start..col_end {
        let tmp = a[(r1, c)];
        a[(r1, c)] = a[(r2, c)];
        a[(r2, c)] = tmp;
    }
}

fn column_error() -> Error {
    Error::InvalidInput {
        detail: "LU expected contiguous panel column".to_owned(),
    }
}

/// Absolute binary64 bits preserve magnitude ordering for all finite entries
/// and put infinity and every NaN above them. Strict comparison preserves the
/// first maximum on ties and makes one non-finite check per column sufficient.
#[inline(always)]
fn pivot_row<const VERIFY: bool>(a: MatRef<'_, f64>, col: usize, offset: usize) -> Result<usize> {
    let mut best = 0_u64;
    let mut row = col;
    let mut consider = |i, v: f64| {
        let magnitude = v.abs().to_bits();
        if magnitude > best {
            best = magnitude;
            row = col + i;
        }
    };
    if let Some((data, ld)) = a.try_strided_col_major() {
        let values = &data[col * ld + col..col * ld + a.nrows()];
        if VERIFY {
            // Comparing all lanes against the diagonal avoids a serial argmax
            // dependency when no swap is needed. NaNs fail the ordered comparison.
            let first = values[0].abs();
            if first > 0.0
                && first.is_finite()
                && values[1..]
                    .iter()
                    .fold(true, |ok, x| ok & (x.abs() < first))
            {
                return Ok(col);
            }
            // Equal magnitudes need the original row order to break ties.
            return Err(Error::NumericalInstability {
                detail: "LU predicted pivot was not strictly maximal".to_owned(),
            });
        }
        if let Ok(Some(idx)) = argmax_abs(values) {
            if values[idx] == 0.0 {
                let global_col = col + offset;
                return Err(Error::SingularMatrix {
                    detail: format!("LU encountered exact zero pivot at column {global_col}"),
                });
            }
            return Ok(col + idx);
        }
        for (i, &v) in values.iter().enumerate() {
            consider(i, v);
        }
    } else {
        for i in col..a.nrows() {
            consider(i - col, a[(i, col)]);
        }
    }
    // Keep the returned row panel-local. Only diagnostics and the pivot
    // log use global coordinates.
    let col = col + offset;
    if best >= f64::INFINITY.to_bits() {
        let row = row + offset;
        return Err(Error::NumericalInstability {
            detail: format!("LU panel encountered non-finite entry at ({row}, {col})"),
        });
    }
    if best == 0 {
        return Err(Error::SingularMatrix {
            detail: format!("LU encountered exact zero pivot at column {col}"),
        });
    }
    Ok(row)
}

/// Apply panel pivots in their original order. On column-major inputs
/// replay the nontrivial swaps within one contiguous column at a time.
fn apply_pivots(
    a: &mut MatMut<'_, f64>,
    k: usize,
    pivots: &[usize],
    row_perm: &mut [usize],
    par: Par,
) -> Result<f64> {
    let n = a.nrows();
    let end = k + pivots.len();
    let mut swaps = [(0, 0); MAX_LU_NB];
    let mut count = 0;
    for (j, &row) in pivots.iter().enumerate() {
        if k + j != row {
            row_perm.swap(k + j, row);
            swaps[count] = (k + j, row);
            count += 1;
        }
    }
    let parity = if count.is_multiple_of(2) { 1. } else { -1. };
    if count == 0 || pivots.len() == n {
        return Ok(parity);
    }
    if a.is_col_major() {
        let replay = |col: &mut [f64]| {
            for &(i, j) in &swaps[..count] {
                col.swap(i, j);
            }
        };
        // Keep the order inside a column, but distribute independent
        // strips when there are enough swaps to cover the pool handoff.
        const STRIP: usize = 24;
        let workers = par.partition_budget().min(n / STRIP);
        if workers > 1
            && (n - pivots.len()).saturating_mul(count) >= 8192
            && let Some(data) = a.try_as_col_major_slice_mut()
        {
            let (before, rest) = data.split_at_mut(k * n);
            let after = &mut rest[pivots.len() * n..];
            let strips = Mutex::new(
                before
                    .chunks_mut(STRIP * n)
                    .chain(after.chunks_mut(STRIP * n)),
            );
            // Drop the guard before replaying the swaps.
            let next = || strips.lock().unwrap_or_else(|e| e.into_inner()).next();
            execute_chunks(par, workers, 1, |_, _| {
                while let Some(strip) = next() {
                    for col in strip.chunks_exact_mut(n) {
                        replay(col);
                    }
                }
            });
        } else {
            for c in (0..k).chain(end..n) {
                replay(a.col_slice_mut(0, c, n).ok_or_else(column_error)?);
            }
        }
    } else {
        for &(i, j) in &swaps[..count] {
            swap_rows_in_cols(a, i, j, 0, k);
            swap_rows_in_cols(a, i, j, end, n);
        }
    }
    Ok(parity)
}

fn nonfinite_upper(col: usize) -> Error {
    Error::NumericalInstability {
        detail: format!("LU produced non-finite U entry in row {col}"),
    }
}

/// Apply one pivot, or a pair in substitution order. Skipping
/// zero coefficients preserves the signs of zeros in the target column.
#[inline(always)]
fn eliminate_column(
    target: &mut [f64],
    row: usize,
    first: &[f64],
    second: Option<&[f64]>,
) -> Result<()> {
    let x = -target[0];
    if !x.is_finite() {
        return Err(nonfinite_upper(row));
    }
    let (tail, coefficient, multipliers) = if let Some(second) = second {
        if x != 0.0 {
            target[1] = x.mul_add(first[0], target[1]);
        }
        let y = -target[1];
        if !y.is_finite() {
            return Err(nonfinite_upper(row + 1));
        }
        if x != 0.0 && y != 0.0 {
            for ((v, &l), &m) in target[2..].iter_mut().zip(&first[1..]).zip(second) {
                *v = y.mul_add(m, x.mul_add(l, *v));
            }
            return Ok(());
        }
        if x != 0.0 {
            (&mut target[2..], x, &first[1..])
        } else {
            (&mut target[2..], y, second)
        }
    } else {
        (&mut target[1..], x, first)
    };
    if coefficient != 0.0 {
        for (v, &m) in tail.iter_mut().zip(multipliers) {
            *v = coefficient.mul_add(m, *v);
        }
    }
    Ok(())
}

/// Apply the pivot rows in order, keeping the read-only columns hot.
#[inline(always)]
fn eliminate_columns(
    mut right: MatMut<'_, f64>,
    col: usize,
    count: usize,
    first: &[f64],
    second: Option<&[f64]>,
    offset: usize,
) -> Result<()> {
    let n = right.nrows();
    let len = n - col;
    let mut c = 0_usize;
    if let Some(second) = second {
        while c + 4 <= count {
            let Some(cols) = right.col_slices_4_mut(col, c, len) else {
                break;
            };
            let mut xs = [0.0_f64; 4];
            let mut ys = [0.0_f64; 4];
            let row = col + offset;
            for k in 0..4 {
                let x = -cols[k][0];
                if !x.is_finite() {
                    return Err(nonfinite_upper(row));
                }
                if x != 0.0 {
                    cols[k][1] = x.mul_add(first[0], cols[k][1]);
                }
                let y = -cols[k][1];
                if !y.is_finite() {
                    return Err(nonfinite_upper(row + 1));
                }
                xs[k] = x;
                ys[k] = y;
            }
            if xs.iter().all(|&v| v != 0.0) && ys.iter().all(|&v| v != 0.0) {
                let [t0, t1, t2, t3] = cols.map(|s| s[2..].as_chunks_mut::<8>());
                let (l_b, l_r) = first[1..].as_chunks::<8>();
                let (m_b, m_r) = second.as_chunks::<8>();
                for (((((b0, b1), b2), b3), lb), mb) in
                    t0.0.iter_mut()
                        .zip(t1.0)
                        .zip(t2.0)
                        .zip(t3.0)
                        .zip(l_b)
                        .zip(m_b)
                {
                    for lane in 0..8 {
                        let lv = lb[lane];
                        let mv = mb[lane];
                        b0[lane] = ys[0].mul_add(mv, xs[0].mul_add(lv, b0[lane]));
                        b1[lane] = ys[1].mul_add(mv, xs[1].mul_add(lv, b1[lane]));
                        b2[lane] = ys[2].mul_add(mv, xs[2].mul_add(lv, b2[lane]));
                        b3[lane] = ys[3].mul_add(mv, xs[3].mul_add(lv, b3[lane]));
                    }
                }
                for (((((v0, v1), v2), v3), &lv), &mv) in
                    t0.1.iter_mut()
                        .zip(t1.1)
                        .zip(t2.1)
                        .zip(t3.1)
                        .zip(l_r)
                        .zip(m_r)
                {
                    *v0 = ys[0].mul_add(mv, xs[0].mul_add(lv, *v0));
                    *v1 = ys[1].mul_add(mv, xs[1].mul_add(lv, *v1));
                    *v2 = ys[2].mul_add(mv, xs[2].mul_add(lv, *v2));
                    *v3 = ys[3].mul_add(mv, xs[3].mul_add(lv, *v3));
                }
            } else {
                for k in 0..4 {
                    let (x, y) = (xs[k], ys[k]);
                    let tail = &mut cols[k][2..];
                    if x != 0.0 && y != 0.0 {
                        for ((v, &l), &m) in tail.iter_mut().zip(&first[1..]).zip(second) {
                            *v = y.mul_add(m, x.mul_add(l, *v));
                        }
                    } else if x != 0.0 {
                        for (v, &l) in tail.iter_mut().zip(&first[1..]) {
                            *v = x.mul_add(l, *v);
                        }
                    } else if y != 0.0 {
                        for (v, &m) in tail.iter_mut().zip(second) {
                            *v = y.mul_add(m, *v);
                        }
                    }
                }
            }
            c += 4;
        }
    }
    for j in c..count {
        let target = right.col_slice_mut(col, j, len).ok_or_else(column_error)?;
        eliminate_column(target, col + offset, first, second)?;
    }
    Ok(())
}

type PanelPivots = [usize; LU_NB];
type OuterPanelPivots = [usize; MAX_LU_NB];

#[inline]
fn swap_panel_rows_at(
    mat: &mut MatMut<'_, f64>,
    offset: usize,
    local_start: usize,
    pivots: &[usize],
) -> Result<()> {
    let m = mat.nrows();
    for c in 0..mat.ncols() {
        let col = mat.col_slice_mut(0, c, m).ok_or_else(column_error)?;
        for (j, &global_row) in pivots.iter().enumerate() {
            let src = local_start + j;
            let dst = global_row - offset;
            if src != dst {
                col.swap(src, dst);
            }
        }
    }
    Ok(())
}

/// Factor an outer panel (`width <= MAX_LU_NB`), splitting wide panels (`width > LU_NB`)
/// into two `LU_NB`-width sub-panels with a BLAS-3 middle update so large matrices halve
/// trailing Schur-complement traffic while remaining `0`-ULP identical across `1T == NT`.
fn factor_outer_panel<const VERIFY: bool>(
    panel: MatMut<'_, f64>,
    offset: usize,
    frame: WorkspaceFrame<'_>,
) -> Result<OuterPanelPivots> {
    let mut out = [0_usize; MAX_LU_NB];
    let width = panel.ncols();
    if width <= LU_NB {
        let p0 = factor_panel::<VERIFY>(panel, offset)?;
        out[..width].copy_from_slice(&p0[..width]);
        return Ok(out);
    }
    let m = panel.nrows();
    let right_w = width - LU_NB;
    let (mut left, mut right) = panel.split_at_col_mut(LU_NB)?;
    let p0 = factor_panel::<VERIFY>(left.reborrow_mut(), offset)?;
    out[..LU_NB].copy_from_slice(&p0[..LU_NB]);
    if !VERIFY {
        swap_panel_rows_at(&mut right, offset, 0, &p0[..LU_NB])?;
    }
    update::update_columns(left.as_ref(), right.reborrow_mut(), frame)?;
    let p1 = factor_panel::<VERIFY>(
        right.reborrow_mut().subrows_mut(LU_NB, m - LU_NB)?,
        offset + LU_NB,
    )?;
    out[LU_NB..width].copy_from_slice(&p1[..right_w]);
    if !VERIFY {
        swap_panel_rows_at(&mut left, offset, LU_NB, &p1[..right_w])?;
    }
    Ok(out)
}

/// Return global row indices. Only the panel columns may be changed
/// here, so work on the other columns can proceed concurrently.
fn factor_panel<const VERIFY: bool>(
    mut panel: MatMut<'_, f64>,
    offset: usize,
) -> Result<PanelPivots> {
    let mut pivots = [0; LU_NB];
    let width = panel.ncols();
    with_fma(
        #[inline(always)]
        || lu_panel_factor::<VERIFY>(&mut panel, offset, &mut pivots[..width]),
    )?;
    Ok(pivots)
}

/// Factor an `(n - k) x kb` panel with partial row pivoting. The chosen pivot
/// has maximal finite magnitude, so each multiplier has magnitude at most one.
/// Direct division also supports subnormal pivots with infinite reciprocals.
#[inline(always)]
fn lu_panel_factor<const VERIFY: bool>(
    a: &mut MatMut<'_, f64>,
    offset: usize,
    local_piv: &mut [usize],
) -> Result<()> {
    let n = a.nrows();
    let panel_end = local_piv.len();
    let (block, pair) = panel_width::<VERIFY>(a.as_ref());
    let mut first = 0;
    for group in local_piv.chunks_mut(block) {
        let end = first + group.len();
        for (j, piv_slot) in group.iter_mut().enumerate() {
            let col = first + j;
            let piv_row = match pivot_row::<VERIFY>(a.as_ref(), col, offset) {
                Ok(row) => row,
                Err(error) => {
                    // Leave the same completed prefix on in-place failure.
                    if !VERIFY && pair && j % 2 == 1 {
                        let (mut left, right) = a.reborrow_mut().split_at_col_mut(col + 1)?;
                        let prev = left
                            .col_slice_mut(col, col - 1, n - col)
                            .ok_or_else(column_error)?;
                        eliminate_columns(right, col - 1, end - col - 1, prev, None, offset)?;
                    }
                    return Err(error);
                }
            };
            *piv_slot = piv_row + offset;
            if piv_row != col {
                swap_rows_in_cols(a, col, piv_row, 0, panel_end);
            }

            let u_kk = a[(col, col)];
            let next = col + 1;
            if next == n {
                continue;
            }
            // Match LAPACK `dgetf2`: multiply by `1 / u_kk` (`vmulpd`) whenever both
            // `|u_kk|` and `|1 / u_kk|` are safely normal, falling back to direct division
            // for extreme or subnormal pivots without losing mantissa bits.
            const RECIP_MIN: f64 = 1.0e-288;
            const RECIP_MAX: f64 = 1.0e288;
            let recip_safe = (RECIP_MIN..=RECIP_MAX).contains(&u_kk.abs());
            if a.is_col_major() {
                let (mut left, right) = a.reborrow_mut().split_at_col_mut(next)?;
                let l_tail =
                    left.col_slice_mut(next, col, n - next)
                        .ok_or_else(|| Error::InvalidInput {
                            detail: "LU expected contiguous pivot column".to_owned(),
                        })?;
                if recip_safe {
                    let recip = 1.0 / u_kk;
                    for v in l_tail.iter_mut() {
                        *v *= recip;
                    }
                } else {
                    for v in l_tail.iter_mut() {
                        *v /= u_kk;
                    }
                }
                // Advance one pivot column first. A later swap moves both
                // its multipliers and the untouched rows of each target.
                // Apply both pivots in order on the remaining columns.
                if pair && j % 2 == 1 {
                    let (data, ld) = left
                        .as_ref()
                        .try_strided_col_major()
                        .ok_or_else(column_error)?;
                    let prev = &data[(col - 1) * ld + col..][..n - col];
                    let curr = &data[col * ld + next..][..n - next];
                    eliminate_columns(right, col - 1, end - next, prev, Some(curr), offset)?;
                } else {
                    let count = if pair {
                        (end - next).min(1)
                    } else {
                        end - next
                    };
                    eliminate_columns(right, col, count, l_tail, None, offset)?;
                }
            } else {
                for c in next..panel_end {
                    if !a[(col, c)].is_finite() {
                        return Err(nonfinite_upper(col + offset));
                    }
                }
                let recip = if recip_safe { Some(1.0 / u_kk) } else { None };
                for i in next..n {
                    let mult = match recip {
                        Some(r) => a[(i, col)] * r,
                        None => a[(i, col)] / u_kk,
                    };
                    a[(i, col)] = mult;
                    if mult != 0.0 {
                        for c in next..panel_end {
                            a[(i, c)] = (-mult).mul_add(a[(col, c)], a[(i, c)]);
                        }
                    }
                }
            }
        }
        if end < panel_end {
            let (left, right) = a.reborrow_mut().split_at_col_mut(end)?;
            update_group(
                left.as_ref().submatrix(first, first, n - first, block)?,
                right.submatrix_mut(first, 0, n - first, panel_end - end)?,
            )?;
        }
        first = end;
    }
    Ok(())
}

/// Core blocked right-looking partial-pivoting LU factorization in place.
fn lu_factor_in_place_validated<const VERIFY: bool>(
    mut a: MatMut<'_, f64>,
    row_perm: &mut [usize],
    par: Par,
    ws: &mut Workspace,
) -> Result<f64> {
    let n = a.nrows();
    if !VERIFY {
        for (i, slot) in row_perm.iter_mut().enumerate() {
            *slot = i;
        }
    }
    let nb = if a.is_col_major() {
        outer_lu_nb(n)
    } else {
        LU_NB
    };
    let workers = if a.is_col_major() {
        dag_workers(n, nb, par)
    } else {
        1
    };
    if workers > 1 {
        let parity_sign =
            factor_col_major_dag::<VERIFY>(a.reborrow_mut(), row_perm, nb, workers, par, ws)?;
        return check_lu_singularity(a.as_ref(), parity_sign);
    }
    let mut parity_sign = 1.0_f64;

    // In a verified trial no previous panel is changed by later row
    // swaps. On one worker, advance an L2-sized group of columns
    // through earlier panels in order, then factor that group. Keep
    // the usual schedule for pivoting, parallelism and small problems.
    const STRIP: usize = 4 * LU_NB;
    let mut end = if VERIFY && n >= 16 * LU_NB && par.partition_budget() == 1 {
        // The initial panel updates less than a full group. Reserve
        // room for a full group and its possible tail before the first write.
        let panel_scratch = if nb > LU_NB {
            update::column_bytes(n - LU_NB, nb - LU_NB, LU_NB)?
        } else {
            0
        };
        ws.preallocate(update::column_bytes(n - nb, STRIP + nb, nb)?.max(panel_scratch))?;
        0
    } else {
        n
    };
    let mut k = 0_usize;
    while k < n {
        if k == end {
            end = if n - k >= STRIP + nb { k + STRIP } else { n };
            for panel in (0..k).step_by(nb) {
                update::update_range(a.reborrow_mut(), panel, nb, k, end, ws)?;
            }
        }
        let kb = (n - k).min(nb);
        let k1 = k + kb;
        let rem = n - k1;

        let panel_bytes = if kb > LU_NB {
            update::column_bytes(n - k - LU_NB, kb - LU_NB, LU_NB)?
        } else {
            0
        };
        let pivots = factor_outer_panel::<VERIFY>(
            a.reborrow_mut().submatrix_mut(k, k, n - k, kb)?,
            k,
            ws.try_scope(panel_bytes)?,
        )?;
        if !VERIFY {
            parity_sign *= apply_pivots(&mut a, k, &pivots[..kb], row_perm, par)?;
        }

        if end < n {
            if k1 < end {
                update::update_range(a.reborrow_mut(), k, kb, k1, end, ws)?;
            }
        } else if rem > 0 {
            let _ = update_trailing::<VERIFY>(
                a.reborrow_mut().submatrix_mut(k, k, n - k, n - k)?,
                kb,
                k1,
                par,
                ws,
            )?;
        }
        k = k1;
    }

    check_lu_singularity(a.as_ref(), parity_sign)
}

/// Fail-closed singularity guard: `min |U_ii| <= n * eps * max |U_ii|`.
fn check_lu_singularity(a: MatRef<'_, f64>, parity_sign: f64) -> Result<f64> {
    let n = a.nrows();
    let mut max_diag = 0.0_f64;
    let mut min_diag = f64::INFINITY;
    for i in 0..n {
        let d = a[(i, i)].abs();
        if !d.is_finite() {
            return Err(Error::NumericalInstability {
                detail: format!("LU produced non-finite diagonal pivot at index {i}"),
            });
        }
        max_diag = max_diag.max(d);
        min_diag = min_diag.min(d);
    }
    let singular_tol = (n as f64) * f64::EPSILON * max_diag;
    if max_diag == 0.0 || min_diag <= singular_tol {
        return Err(Error::SingularMatrix {
            detail: format!(
                "LU pivot below singularity threshold (min |U_ii| = {min_diag:.3e}, max |U_ii| = {max_diag:.3e})"
            ),
        });
    }

    Ok(parity_sign)
}

/// Validate that `row_perm` is a length-`n` permutation index array whose entries are `< n`.
#[inline]
fn validate_row_perm_indices(row_perm: &[usize], n: usize, context: &str) -> Result<()> {
    if row_perm.len() != n {
        return Err(Error::DimensionMismatch {
            context: format!("{context} row_perm length"),
            expected: n,
            actual: row_perm.len(),
        });
    }
    for (i, &p) in row_perm.iter().enumerate() {
        if p >= n {
            return Err(Error::InvalidInput {
                detail: format!("{context}: row_perm[{i}] = {p} out of bounds for dim={n}"),
            });
        }
    }
    Ok(())
}

/// General square LU factorization with partial row pivoting ($P A = L U$).
#[derive(Debug, Clone)]
pub struct Lu {
    lu: PooledLuMat,
    row_perm_fwd: Vec<usize>,
    parity_sign: f64,
    log_det: std::sync::OnceLock<(f64, f64)>,
}

impl Lu {
    /// Compute the partial-pivoting LU factorization of square matrix `a` with automatic FLOP-
    /// and outer-Rayon-aware parallelism dispatch.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidInput`] if `a` is empty, [`Error::DimensionMismatch`] if `a` is
    /// not square, [`Error::NonFiniteInput`] if any entry is non-finite,
    /// [`Error::SingularMatrix`] if `a` is numerically singular, or
    /// [`Error::AllocationFailed`] / [`Error::NumericalInstability`] on allocation or overflow.
    pub fn factor(a: MatRef<'_, f64>) -> Result<Self> {
        Self::factor_with_par(a, auto_factor_par(a.nrows(), a.ncols()))
    }

    /// Compute the partial-pivoting LU factorization of square matrix `a` using an explicit
    /// parallelism policy `par`.
    ///
    /// For a permuted, strictly column-dominant matrix, the input copy
    /// may place predicted pivot rows on the diagonal. Each pivot must
    /// still be the unique maximum in its active column. A tie or a
    /// mismatch restarts partial pivoting in the original row order.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidInput`] if `a` is empty, [`Error::DimensionMismatch`] if `a` is
    /// not square, [`Error::NonFiniteInput`] if any entry is non-finite,
    /// [`Error::SingularMatrix`] if `a` is numerically singular, or
    /// [`Error::AllocationFailed`] / [`Error::NumericalInstability`] on allocation or overflow.
    pub fn factor_with_par(a: MatRef<'_, f64>, par: Par) -> Result<Self> {
        let n = validate_non_empty_square_mat("Lu::factor", a)?;
        let contiguous = a.try_as_col_major_slice();
        if contiguous.is_none() {
            // A broadcast input may have an enormous logical extent.
            validate_finite_mat_named("a", a)?;
        }
        // Retain bounded thread-local workspace across owned factorizations.
        // Allocate the owned factor storage on the calling thread so repeated
        // factor+drop cycles reuse the caller's heap arena rather than faulting
        // per-worker arenas, while parallelizing large column fills and DAG updates.
        with_owned_lu_scratch(|ws| {
            let stage_par = if n < update::PARALLEL_STAGE_MIN {
                Par::Seq
            } else {
                par
            };
            let mut row_perm_fwd = Vec::new();
            crate::reuse::resize(&mut row_perm_fwd, n, 0_usize)?;
            let mut lu = if let Some(src) = contiguous {
                if let Some(sign) = ordering::predict(src, &mut row_perm_fwd, stage_par) {
                    // Each proposed column has a finite 1-norm estimate. Fold the
                    // permutation into the initialization of each new element.
                    let mut trial = if let Some(mut recycled) = take_owned_lu_mat(n) {
                        fill_permuted_into(recycled.as_mut(), src, &row_perm_fwd, stage_par)?;
                        PooledLuMat(recycled)
                    } else {
                        PooledLuMat(Mat::try_from_fn_with_par(n, n, stage_par, |i, j| {
                            src[j * n + row_perm_fwd[i]]
                        })?)
                    };
                    match lu_factor_in_place_validated::<true>(
                        trial.as_mut(),
                        &mut row_perm_fwd,
                        par,
                        ws,
                    ) {
                        Ok(_) => {
                            return Ok(Self {
                                lu: trial,
                                row_perm_fwd,
                                parity_sign: sign,
                                log_det: Default::default(),
                            });
                        }
                        // Re-run a disputed pivot or a non-finite update in
                        // the original order, including error coordinates.
                        Err(Error::NumericalInstability { .. } | Error::NonFiniteInput { .. }) => {}
                        Err(error) => return Err(error),
                    }
                    trial
                        .0
                        .try_as_col_major_slice_mut()
                        .ok_or_else(column_error)?
                        .copy_from_slice(src);
                    trial
                } else if let Some(mut recycled) = take_owned_lu_mat(n) {
                    let all_finite = copy_finite_into(recycled.as_mut(), src, stage_par)?;
                    if !all_finite {
                        validate_finite_slice_named("a", src)?;
                    }
                    PooledLuMat(recycled)
                } else {
                    let invalid = std::sync::atomic::AtomicBool::new(false);
                    let copy = Mat::try_from_fn_with_par(n, n, stage_par, |i, j| {
                        let v = src[j * n + i];
                        if !v.is_finite() {
                            invalid.store(true, std::sync::atomic::Ordering::Relaxed);
                        }
                        v
                    })?;
                    if invalid.into_inner() {
                        validate_finite_slice_named("a", src)?;
                    }
                    PooledLuMat(copy)
                }
            } else {
                let mut copy = match take_owned_lu_mat(n) {
                    Some(recycled) => PooledLuMat(recycled),
                    None => PooledLuMat(Mat::try_zeros(n, n)?),
                };
                copy.as_mut().copy_from(a)?;
                copy
            };
            let parity_sign =
                lu_factor_in_place_validated::<false>(lu.as_mut(), &mut row_perm_fwd, par, ws)?;
            Ok(Self {
                lu,
                row_perm_fwd,
                parity_sign,
                log_det: Default::default(),
            })
        })
    }

    /// Compute the partial-pivoting LU factorization $P A = L U$ **in place** using a reusable
    /// 64-byte aligned [`Workspace`] (`0` heap allocations after warm-up).
    ///
    /// On success, overwrites `a` with packed unit-lower $L$ (strictly below diagonal) and upper
    /// $U$ (on and above diagonal), writes the forward row permutation into `row_perm` (satisfying
    /// $(P A)_{i, :} = A_{\text{row\_perm}(i), :}$), and returns the exact permutation parity sign
    /// $\det(P) \in \{+1.0, -1.0\}$.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidInput`] if `a` is empty, [`Error::DimensionMismatch`] if `a` is
    /// not square or `row_perm.len() != a.nrows()`, [`Error::NonFiniteInput`] if any entry of `a`
    /// is non-finite, [`Error::SingularMatrix`] if `a` is numerically singular, or
    /// [`Error::AllocationFailed`] / [`Error::NumericalInstability`] on workspace or overflow.
    pub fn factor_in_place<'exec>(
        a: MatMut<'_, f64>,
        row_perm: &mut [usize],
        par: impl Into<Execution<'exec>>,
        ws: &mut Workspace,
    ) -> Result<f64> {
        let n = validate_non_empty_square_mat("Lu::factor_in_place", a.as_ref())?;
        if row_perm.len() != n {
            return Err(Error::DimensionMismatch {
                context: "Lu::factor_in_place row_perm length".to_owned(),
                expected: n,
                actual: row_perm.len(),
            });
        }
        validate_finite_mat_named("a", a.as_ref())?;
        par.into()
            .run(|par| lu_factor_in_place_validated::<false>(a, row_perm, par, ws))
    }

    /// Solve $A x = b$ into `out` directly from a pre-factored packed `lu` matrix and `row_perm`
    /// (such as produced by [`Self::factor_in_place`]) with strictly `0` heap allocations.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidInput`], [`Error::DimensionMismatch`], [`Error::NonFiniteInput`],
    /// [`Error::SingularMatrix`], or [`Error::NumericalInstability`].
    pub fn solve_with_factor_into(
        lu: MatRef<'_, f64>,
        row_perm: &[usize],
        b: ColRef<'_, f64>,
        mut out: ColMut<'_, f64>,
    ) -> Result<()> {
        let n = validate_non_empty_square_mat("Lu::solve_with_factor_into", lu)?;
        validate_row_perm_indices(row_perm, n, "Lu::solve_with_factor_into")?;
        if b.len() != n {
            return Err(Error::DimensionMismatch {
                context: "Lu::solve_with_factor_into rhs length".to_owned(),
                expected: n,
                actual: b.len(),
            });
        }
        if out.len() != n {
            return Err(Error::DimensionMismatch {
                context: "Lu::solve_with_factor_into out length".to_owned(),
                expected: n,
                actual: out.len(),
            });
        }
        validate_finite_slice_named("b", b.as_slice())?;

        let b_slice = b.as_slice();
        let out_slice = out.as_mut_slice();
        for (slot, &src_row) in out_slice.iter_mut().zip(row_perm.iter()) {
            *slot = b_slice[src_row];
        }
        if let Some((data, ld)) = lu.try_strided_col_major() {
            solve_lu_col_major(data, ld, n, true, out_slice)?;
        } else {
            trsv_unit_lower_in_place(lu, out_slice)?;
            trsv_upper_in_place(lu, out_slice)?;
        }
        if out_slice.iter().any(|v| !v.is_finite()) {
            return Err(Error::NumericalInstability {
                detail: "Lu solve produced non-finite values".to_owned(),
            });
        }
        Ok(())
    }

    /// Solve $A X = B$ into `out` directly from a pre-factored packed `lu` matrix and `row_perm`
    /// using a reusable [`Workspace`] (`0` heap allocations after warm-up).
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidInput`], [`Error::DimensionMismatch`], [`Error::NonFiniteInput`],
    /// [`Error::SingularMatrix`], [`Error::AllocationFailed`], or [`Error::NumericalInstability`].
    pub fn solve_mat_with_factor_into<'exec>(
        lu: MatRef<'_, f64>,
        row_perm: &[usize],
        b: MatRef<'_, f64>,
        mut out: MatMut<'_, f64>,
        par: impl Into<Execution<'exec>>,
        ws: &mut Workspace,
    ) -> Result<()> {
        let par = par.into();
        let n = validate_non_empty_square_mat("Lu::solve_mat_with_factor_into", lu)?;
        validate_row_perm_indices(row_perm, n, "Lu::solve_mat_with_factor_into")?;
        if b.nrows() != n {
            return Err(Error::DimensionMismatch {
                context: "Lu::solve_mat_with_factor_into rhs rows".to_owned(),
                expected: n,
                actual: b.nrows(),
            });
        }
        if out.nrows() != n {
            return Err(Error::DimensionMismatch {
                context: "Lu::solve_mat_with_factor_into out rows".to_owned(),
                expected: n,
                actual: out.nrows(),
            });
        }
        if out.ncols() != b.ncols() {
            return Err(Error::DimensionMismatch {
                context: "Lu::solve_mat_with_factor_into out cols".to_owned(),
                expected: b.ncols(),
                actual: out.ncols(),
            });
        }
        validate_finite_mat_named("b", b)?;
        let nrhs = b.ncols();
        if nrhs == 0 {
            return Ok(());
        }
        for col in 0..nrhs {
            for (i, &src_row) in row_perm.iter().enumerate() {
                out[(i, col)] = b[(src_row, col)];
            }
        }
        trsm_unit_lower_left_in_place(lu, out.reborrow_mut(), par, ws)?;
        trsm_upper_left_in_place(lu, out.reborrow_mut(), par, ws)?;
        validate_finite_mat_named("out", out.as_ref()).map_err(|_| {
            Error::NumericalInstability {
                detail: "Lu::solve_mat_with_factor_into produced non-finite values".to_owned(),
            }
        })?;
        Ok(())
    }

    /// Matrix dimension $n$.
    #[inline]
    #[must_use]
    pub const fn dim(&self) -> usize {
        self.lu.nrows()
    }

    /// View of the combined packed $L \backslash U$ storage (unit lower $L$ strictly below
    /// diagonal, upper $U$ on and above diagonal).
    #[inline]
    #[must_use]
    pub fn factors(&self) -> MatRef<'_, f64> {
        self.lu.as_ref()
    }

    /// Forward row permutation slice satisfying $(P A)_{i, :} = A_{\text{perm}(i), :}$.
    #[inline]
    #[must_use]
    pub fn row_permutation(&self) -> &[usize] {
        &self.row_perm_fwd
    }

    /// Exact permutation parity sign $\det(P) \in \{+1.0, -1.0\}$.
    #[inline]
    #[must_use]
    pub const fn parity_sign(&self) -> f64 {
        self.parity_sign
    }

    /// Solve $A x = b$ for a single RHS column vector.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`] if `b.len() != self.dim()`,
    /// [`Error::NonFiniteInput`] if `b` contains non-finite values, or
    /// [`Error::AllocationFailed`] / [`Error::NumericalInstability`] on allocation or overflow.
    pub fn solve(&self, b: ColRef<'_, f64>) -> Result<Col<f64>> {
        let mut out = Col::<f64>::try_zeros(self.dim())?;
        self.solve_into(b, out.as_mut())?;
        Ok(out)
    }

    /// Solve $A x = b$ into `out` with strictly `0` heap allocations.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`], [`Error::NonFiniteInput`],
    /// [`Error::SingularMatrix`], or [`Error::NumericalInstability`].
    pub fn solve_into(&self, b: ColRef<'_, f64>, mut out: ColMut<'_, f64>) -> Result<()> {
        let n = self.dim();
        if b.len() != n {
            return Err(Error::DimensionMismatch {
                context: "Lu::solve_into rhs length".to_owned(),
                expected: n,
                actual: b.len(),
            });
        }
        if out.len() != n {
            return Err(Error::DimensionMismatch {
                context: "Lu::solve_into out length".to_owned(),
                expected: n,
                actual: out.len(),
            });
        }
        let b_slice = b.as_slice();
        validate_finite_slice_named("b", b_slice)?;
        let out_slice = out.as_mut_slice();
        for (slot, &src_row) in out_slice.iter_mut().zip(&self.row_perm_fwd[..n]) {
            *slot = b_slice[src_row];
        }
        if let Some((data, ld)) = self.lu.as_ref().try_strided_col_major() {
            solve_lu_col_major(data, ld, n, false, out_slice)?;
        } else {
            trsv_unit_lower_in_place(self.lu.as_ref(), out_slice)?;
            trsv_upper_in_place(self.lu.as_ref(), out_slice)?;
        }
        if out_slice.iter().any(|v| !v.is_finite()) {
            return Err(Error::NumericalInstability {
                detail: "Lu solve produced non-finite values".to_owned(),
            });
        }
        Ok(())
    }

    /// Solve $A X = B$ for multiple RHS columns.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`], [`Error::NonFiniteInput`],
    /// [`Error::AllocationFailed`], or [`Error::NumericalInstability`].
    pub fn solve_mat(&self, b: MatRef<'_, f64>) -> Result<Mat<f64>> {
        let n = self.dim();
        if b.nrows() != n {
            return Err(Error::DimensionMismatch {
                context: "Lu::solve_mat rhs rows".to_owned(),
                expected: n,
                actual: b.nrows(),
            });
        }
        let mut out = Mat::<f64>::try_zeros(n, b.ncols())?;
        let par = auto_gemm_par(n, b.ncols(), n);
        with_owned_lu_scratch(|ws| self.solve_mat_into(b, out.as_mut(), par, ws))?;
        Ok(out)
    }

    /// Solve $A X = B$ into `out` using a reusable [`Workspace`] (`0` heap allocations after
    /// warm-up).
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`], [`Error::NonFiniteInput`],
    /// [`Error::SingularMatrix`], [`Error::AllocationFailed`], or [`Error::NumericalInstability`].
    pub fn solve_mat_into<'exec>(
        &self,
        b: MatRef<'_, f64>,
        out: MatMut<'_, f64>,
        par: impl Into<Execution<'exec>>,
        ws: &mut Workspace,
    ) -> Result<()> {
        Self::solve_mat_with_factor_into(self.lu.as_ref(), &self.row_perm_fwd, b, out, par, ws)
    }

    /// Compute the explicit matrix inverse $A^{-1}$.
    ///
    /// # Errors
    ///
    /// Returns [`Error::AllocationFailed`] on allocation failure or
    /// [`Error::NumericalInstability`] if $A^{-1}$ overflows `f64::MAX`.
    pub fn inverse(&self) -> Result<Mat<f64>> {
        let n = self.dim();
        let mut out = Mat::<f64>::try_zeros(n, n)?;
        for (i, &src_row) in self.row_perm_fwd.iter().enumerate() {
            out[(i, src_row)] = 1.0;
        }
        let par = auto_gemm_par(n, n, n);
        with_owned_lu_scratch(|ws| {
            trsm_unit_lower_left_in_place(self.lu.as_ref(), out.as_mut(), par, ws)?;
            trsm_upper_left_in_place(self.lu.as_ref(), out.as_mut(), par, ws)
        })?;
        validate_finite_mat_named("inverse", out.as_ref()).map_err(|_| {
            Error::NumericalInstability {
                detail: "Lu::inverse overflowed finite f64 range".to_owned(),
            }
        })?;
        Ok(out)
    }

    /// Determinant $\det(A) = \det(P) \prod_{i=0}^{n-1} U_{ii}$.
    ///
    /// May overflow or underflow for large dimensions or extreme scales; prefer
    /// [`Self::log_abs_det`] when numerical range safety is required.
    #[must_use]
    pub fn det(&self) -> f64 {
        let mut prod = self.parity_sign;
        let lu = self.lu.as_ref();
        for i in 0..self.dim() {
            prod *= lu[(i, i)];
        }
        prod
    }

    /// Overflow-safe sign and exact-compensated log absolute determinant
    /// `(sign, ln |det(A)|)`, matching `numpy.linalg.slogdet`.
    ///
    /// `sign` is `+1.0` or `-1.0`, and `log_abs` is $\sum_{i=0}^{n-1} \ln |U_{ii}|$ accumulated
    /// with the 2176-bit [`ExactAccumulator`]. The first read takes O(n)
    /// time and no heap allocation. Concurrent readers share that result.
    /// Subsequent reads take constant time.
    #[must_use]
    pub fn log_abs_det(&self) -> (f64, f64) {
        *self.log_det.get_or_init(|| {
            let mut sign = self.parity_sign;
            let mut acc = ExactAccumulator::new();
            let lu = self.lu.as_ref();
            for i in 0..self.dim() {
                let d = lu[(i, i)];
                if d < 0.0 {
                    sign = -sign;
                }
                acc.add(d.abs().ln());
            }
            (sign, acc.finalize())
        })
    }
}

/// Row- and column-equilibrated partial-pivoting LU factorization
/// $A_{\text{eq}} = D_r A D_c$ with exact power-of-two diagonal matrices
/// $D_r = \operatorname{diag}(2^{r_i})$ and $D_c = \operatorname{diag}(2^{c_j})$.
///
/// Each matrix entry is scaled once by the sum of its row and column
/// exponents. Factorization returns [`Error::NumericalInstability`] if
/// this would discard input bits. For a diagonal matrix, solves divide
/// directly by the original diagonal.
///
/// When a common scale is insufficient, the solver tracks an exponent
/// per row through both triangular solves. For more than 128 rows,
/// factors that use triangular solves reserve 16 bytes per row for this
/// fallback. Concurrent fallback solves on the same factor share a lock.
/// Ordinary solves take no lock. Clones own independent storage.
#[derive(Debug, Clone)]
pub struct EquilibratedLu {
    limits: SolveRange,
    lu_eq: Lu,
    row_exps: Vec<i32>,
    col_exps: Vec<i32>,
}

impl EquilibratedLu {
    /// Compute the power-of-two row/column equilibrated LU factorization of `a` with automatic
    /// parallelism dispatch.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidInput`], [`Error::DimensionMismatch`], [`Error::NonFiniteInput`],
    /// [`Error::SingularMatrix`], [`Error::AllocationFailed`], or [`Error::NumericalInstability`].
    pub fn factor(a: MatRef<'_, f64>) -> Result<Self> {
        Self::factor_with_par(a, auto_factor_par(a.nrows(), a.ncols()))
    }

    /// Compute the power-of-two row/column equilibrated LU factorization of `a` with explicit
    /// parallelism policy `par`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidInput`], [`Error::DimensionMismatch`], [`Error::NonFiniteInput`],
    /// [`Error::SingularMatrix`], [`Error::AllocationFailed`], or [`Error::NumericalInstability`].
    pub fn factor_with_par(a: MatRef<'_, f64>, par: Par) -> Result<Self> {
        let n = validate_non_empty_square_mat("EquilibratedLu::factor", a)?;
        validate_finite_mat_named("a", a)?;

        // Pass 1: Row max binary exponents purely in `i32`.
        let mut row_exps = vec![0_i32; n];
        for (i, r_exp) in row_exps.iter_mut().enumerate() {
            let mut max_e = i32::MIN;
            for j in 0..n {
                let v = a[(i, j)].abs();
                if v > 0.0 {
                    let e = ilog2_floor_pos(v);
                    if e > max_e {
                        max_e = e;
                    }
                }
            }
            if max_e == i32::MIN {
                return Err(Error::SingularMatrix {
                    detail: format!("EquilibratedLu: row {i} is identically zero"),
                });
            }
            *r_exp = -max_e;
        }

        // Pass 2: Column max binary exponents AFTER virtual row scaling (pure `i32` addition —
        // zero intermediate float underflow even when row & col scales differ by 600+ decades!).
        let mut col_exps = vec![0_i32; n];
        for (j, c_exp) in col_exps.iter_mut().enumerate() {
            let mut max_e = i32::MIN;
            for (i, &re) in row_exps.iter().enumerate() {
                let v = a[(i, j)].abs();
                if v > 0.0 {
                    let e = ilog2_floor_pos(v).saturating_add(re);
                    if e > max_e {
                        max_e = e;
                    }
                }
            }
            if max_e == i32::MIN {
                return Err(Error::SingularMatrix {
                    detail: format!("EquilibratedLu: column {j} is identically zero"),
                });
            }
            *c_exp = -max_e;
        }

        // Form A_eq = D_r * A * D_c with a single exact power-of-two scale per entry.
        let mut diagonal = true;
        let mut a_eq = Mat::<f64>::try_zeros(n, n)?;
        for j in 0..n {
            let ce = col_exps[j];
            for (i, &re) in row_exps.iter().enumerate() {
                let shift = re + ce;
                let v = scale_by_pow2_exp(a[(i, j)], shift);
                if !v.is_finite() {
                    return Err(Error::NumericalInstability {
                        detail: format!(
                            "EquilibratedLu scaling overflowed finite f64 range at ({i}, {j})"
                        ),
                    });
                }
                if scaling_lost_bits(a[(i, j)], v, shift) {
                    return Err(Error::NumericalInstability {
                        detail: format!("LU equilibration would discard input bits at ({i}, {j})"),
                    });
                }
                diagonal &= i == j || v == 0.;
                a_eq[(i, j)] = v;
            }
        }

        let lu_eq = Lu::factor_with_par(a_eq.as_ref(), par)?;
        Ok(Self {
            limits: if diagonal {
                SolveRange::diagonal(a)?
            } else {
                SolveRange::new(lu_eq.factors())?
            },
            lu_eq,
            row_exps,
            col_exps,
        })
    }

    /// Matrix dimension $n$.
    #[inline]
    #[must_use]
    pub const fn dim(&self) -> usize {
        self.lu_eq.dim()
    }

    /// Exact binary row scaling exponents `r_i` ($D_r = \operatorname{diag}(2^{r_i})$).
    #[inline]
    #[must_use]
    pub fn row_exponents(&self) -> &[i32] {
        &self.row_exps
    }

    /// Exact binary column scaling exponents `c_j` ($D_c = \operatorname{diag}(2^{c_j})$).
    #[inline]
    #[must_use]
    pub fn col_exponents(&self) -> &[i32] {
        &self.col_exps
    }

    /// Reference to the underlying [`Lu`] factorization of the equilibrated matrix $D_r A D_c$.
    #[inline]
    #[must_use]
    pub const fn equilibrated_factor(&self) -> &Lu {
        &self.lu_eq
    }

    fn solver(&self) -> Solve<'_> {
        Solve {
            factor: self.lu_eq.factors(),
            rows: &self.row_exps,
            cols: &self.col_exps,
            perm: Some(self.lu_eq.row_permutation()),
            limits: &self.limits,
        }
    }

    /// Solve $A x = b$ for a single RHS column vector across extreme scales (`1e-308..1e308`).
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`], [`Error::NonFiniteInput`],
    /// [`Error::AllocationFailed`], or [`Error::NumericalInstability`].
    pub fn solve(&self, b: ColRef<'_, f64>) -> Result<Col<f64>> {
        let mut out = Col::<f64>::try_zeros(self.dim())?;
        self.solve_into(b, out.as_mut())?;
        Ok(out)
    }

    /// Solve $A x = b$ into `out` with no heap allocations on success.
    /// A nonzero right-hand side whose entire solution rounds to zero is
    /// a range error. Individual entries may round to zero.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`], [`Error::NonFiniteInput`],
    /// [`Error::SingularMatrix`], or [`Error::NumericalInstability`].
    pub fn solve_into(&self, b: ColRef<'_, f64>, mut out: ColMut<'_, f64>) -> Result<()> {
        let n = self.dim();
        if b.len() != n {
            return Err(Error::DimensionMismatch {
                context: "EquilibratedLu::solve_into rhs length".to_owned(),
                expected: n,
                actual: b.len(),
            });
        }
        if out.len() != n {
            return Err(Error::DimensionMismatch {
                context: "EquilibratedLu::solve_into out length".to_owned(),
                expected: n,
                actual: out.len(),
            });
        }
        validate_finite_slice_named("b", b.as_slice())?;
        self.solver().column(|i| b[i], out.as_mut_slice())
    }

    /// Solve $A X = B$ for multiple RHS columns across extreme scales.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`], [`Error::NonFiniteInput`],
    /// [`Error::AllocationFailed`], or [`Error::NumericalInstability`].
    pub fn solve_mat(&self, b: MatRef<'_, f64>) -> Result<Mat<f64>> {
        let n = self.dim();
        if b.nrows() != n {
            return Err(Error::DimensionMismatch {
                context: "EquilibratedLu::solve_mat rhs rows".to_owned(),
                expected: n,
                actual: b.nrows(),
            });
        }
        let mut out = Mat::<f64>::try_zeros(n, b.ncols())?;
        let par = auto_gemm_par(n, b.ncols(), n);
        with_owned_lu_scratch(|ws| self.solve_mat_into(b, out.as_mut(), par, ws))?;
        Ok(out)
    }

    /// Solve $A X = B$ into `out` using a reusable [`Workspace`] (`0` heap allocations after
    /// warm-up).
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`], [`Error::NonFiniteInput`],
    /// [`Error::AllocationFailed`], or [`Error::NumericalInstability`].
    pub fn solve_mat_into<'exec>(
        &self,
        b: MatRef<'_, f64>,
        out: MatMut<'_, f64>,
        par: impl Into<Execution<'exec>>,
        ws: &mut Workspace,
    ) -> Result<()> {
        let par = par.into();
        let n = self.dim();
        let nrhs = b.ncols();
        if b.nrows() != n {
            return Err(Error::DimensionMismatch {
                context: "EquilibratedLu::solve_mat_into rhs rows".to_owned(),
                expected: n,
                actual: b.nrows(),
            });
        }
        if out.nrows() != n {
            return Err(Error::DimensionMismatch {
                context: "EquilibratedLu::solve_mat_into out rows".to_owned(),
                expected: n,
                actual: out.nrows(),
            });
        }
        if out.ncols() != nrhs {
            return Err(Error::DimensionMismatch {
                context: "EquilibratedLu::solve_mat_into out cols".to_owned(),
                expected: nrhs,
                actual: out.ncols(),
            });
        }
        validate_finite_mat_named("b", b)?;
        if nrhs == 0 {
            return Ok(());
        }

        self.solver().matrix(b, out, par, ws)
    }

    /// Overflow-safe sign and exact-compensated log absolute determinant
    /// `(sign, ln |det(A)|)`, matching `numpy.linalg.slogdet`.
    ///
    /// Computes $\ln |\det(A)| = \sum_i \ln |U_{\text{eq}, ii}| - (\ln 2) \sum_i (r_i + c_i)$
    /// using the 2176-bit [`ExactAccumulator`].
    #[must_use]
    pub fn log_abs_det(&self) -> (f64, f64) {
        let mut sign = self.lu_eq.parity_sign();
        let factors = self.lu_eq.factors();
        let mut acc = ExactAccumulator::new();
        let mut exp_sum: i64 = 0;
        for i in 0..self.dim() {
            let d = factors[(i, i)];
            if d < 0.0 {
                sign = -sign;
            }
            acc.add(d.abs().ln());
            exp_sum += i64::from(self.row_exps[i]) + i64::from(self.col_exps[i]);
        }
        let (hi, lo) = two_prod(-(exp_sum as f64), core::f64::consts::LN_2);
        acc.add(hi);
        acc.add(lo);
        (sign, acc.finalize())
    }

    /// Compute the explicit matrix inverse $A^{-1} = D_c A_{\text{eq}}^{-1} D_r$.
    ///
    /// # Errors
    ///
    /// Returns [`Error::AllocationFailed`] on allocation failure or
    /// [`Error::NumericalInstability`] on overflow or loss of an entire inverse column.
    pub fn inverse(&self) -> Result<Mat<f64>> {
        self.solver().inverse()
    }
}

#[cfg(test)]
mod tests {
    use linearspan_blas::{gemm, gemv};
    use linearspan_core::{Col, Error, Mat, MatMut, Par, Workspace, frobenius_norm};

    use super::{EquilibratedLu, LU_NB, Lu};

    fn permutation_cycle_parity(perm: &[usize]) -> f64 {
        let n = perm.len();
        let mut visited = vec![false; n];
        let mut cycles = 0_usize;
        for start in 0..n {
            if visited[start] {
                continue;
            }
            cycles += 1;
            let mut cur = start;
            while !visited[cur] {
                visited[cur] = true;
                cur = perm[cur];
            }
        }
        if (n - cycles).is_multiple_of(2) {
            1.0
        } else {
            -1.0
        }
    }

    fn make_nonsymmetric_well_cond(n: usize) -> Mat<f64> {
        Mat::from_fn(n, n, |i, j| {
            let base = (((i * 17 + j * 31 + 5) % 41) as f64 - 20.0) * 0.05;
            if i == j {
                base + (n as f64) * 0.15 + 2.0
            } else {
                base
            }
        })
    }

    #[test]
    fn lu_blocked_and_unblocked_solve_inverse_and_slogdet_across_layouts() {
        for &n in &[1_usize, 5, 32, LU_NB + 1, LU_NB + 29] {
            let a_cm = make_nonsymmetric_well_cond(n);
            let a_rm = a_cm.to_row_major();

            let lu_cm = Lu::factor_with_par(a_cm.as_ref(), Par::Seq).unwrap();
            let lu_rm = Lu::factor_with_par(a_rm.as_ref(), Par::Seq).unwrap();

            // Exact cycle parity consistency.
            assert_eq!(
                lu_cm.parity_sign(),
                permutation_cycle_parity(lu_cm.row_permutation())
            );
            assert_eq!(lu_cm.row_permutation(), lu_rm.row_permutation());

            // Verify P A = L U directly.
            let factors = lu_cm.factors();
            let perm = lu_cm.row_permutation();
            let l = Mat::from_fn(n, n, |i, j| {
                if i > j {
                    factors[(i, j)]
                } else if i == j {
                    1.0
                } else {
                    0.0
                }
            });
            let u = Mat::from_fn(n, n, |i, j| if i <= j { factors[(i, j)] } else { 0.0 });
            let lu_prod = gemm(l.as_ref(), u.as_ref(), Par::Seq).unwrap();
            let pa = Mat::from_fn(n, n, |i, j| a_cm[(perm[i], j)]);
            let diff = Mat::from_fn(n, n, |i, j| lu_prod[(i, j)] - pa[(i, j)]);
            let rel_err =
                frobenius_norm(diff.as_ref()).unwrap() / frobenius_norm(a_cm.as_ref()).unwrap();
            assert!(rel_err <= 1e-13, "n={n}: PA - LU rel_err={rel_err:.3e}");

            // Single-RHS and multi-RHS solves match truth.
            let x_true = Col::from_fn(n, |i| ((i as f64) * 0.41).cos() + 0.3);
            let b = gemv(a_cm.as_ref(), x_true.as_slice()).unwrap();
            let x_sol = lu_cm.solve(b.as_ref()).unwrap();
            let max_err = x_true
                .iter()
                .zip(x_sol.iter())
                .map(|(&t, &s)| (t - s).abs())
                .fold(0.0_f64, f64::max);
            assert!(max_err <= 1e-12, "n={n}: max_err={max_err:.3e}");

            let b_mat = Mat::from_fn(n, 4, |i, j| ((i * 3 + j + 1) as f64) * 0.1 - 0.5);
            let x_mat = lu_cm.solve_mat(b_mat.as_ref()).unwrap();
            let ax = gemm(a_cm.as_ref(), x_mat.as_ref(), Par::Seq).unwrap();
            let res_mat = Mat::from_fn(n, 4, |i, j| ax[(i, j)] - b_mat[(i, j)]);
            assert!(
                frobenius_norm(res_mat.as_ref()).unwrap()
                    <= 1e-12 * frobenius_norm(a_cm.as_ref()).unwrap(),
                "n={n}: multi-RHS residual too large"
            );

            // Inverse check: ||A * A^-1 - I||_F <= 1e-12 * n.
            let inv = lu_cm.inverse().unwrap();
            let prod = gemm(a_cm.as_ref(), inv.as_ref(), Par::Seq).unwrap();
            let id_err = Mat::from_fn(n, n, |i, j| prod[(i, j)] - if i == j { 1.0 } else { 0.0 });
            assert!(frobenius_norm(id_err.as_ref()).unwrap() <= 1e-12 * (n as f64));

            // Row-major in-place factorization matches column-major factors.
            let mut a_rm_mut = a_rm.clone();
            let mut rm_perm = vec![0_usize; n];
            let mut ws = Workspace::new();
            let rm_sign =
                Lu::factor_in_place(a_rm_mut.as_mut(), &mut rm_perm, Par::Seq, &mut ws).unwrap();
            assert_eq!(rm_sign, lu_cm.parity_sign());
            assert_eq!(rm_perm, lu_cm.row_permutation());
            let mut max_f_diff = 0.0_f64;
            for j in 0..n {
                for i in 0..n {
                    max_f_diff = max_f_diff.max((a_rm_mut[(i, j)] - factors[(i, j)]).abs());
                }
            }
            assert!(
                max_f_diff <= 1e-13,
                "n={n}: rm vs cm factor diff={max_f_diff:.3e}"
            );
        }
    }

    #[test]
    fn lu_full_width_pivots_match_across_strides_and_reuse_workspace() {
        // Shift the largest entries out of the panel and leave a partial final block.
        let n = 2 * LU_NB + 7;
        let base = make_nonsymmetric_well_cond(n);
        let a = Mat::from_fn(n, n, |i, j| base[((i + LU_NB + 3) % n, j)]);
        let reference = Lu::factor_with_par(a.as_ref(), Par::Seq).unwrap();
        let expected = reference.factors();
        let perm = reference.row_permutation();
        assert!(perm[0] >= LU_NB);
        assert_eq!(reference.parity_sign(), permutation_cycle_parity(perm));
        // Independent scalar reconstruction of P A, without calling GEMM.
        for i in 0..n {
            for j in 0..n {
                let mut sum = if i <= j { expected[(i, j)] } else { 0.0 };
                for p in 0..i.min(j + 1) {
                    sum = expected[(i, p)].mul_add(expected[(p, j)], sum);
                }
                assert!((sum - a[(perm[i], j)]).abs() <= 1e-12);
            }
        }
        for (rs, cs) in [(1, n + 3), (n + 5, 1), (2, 2 * n + 3)] {
            let mut storage = vec![f64::NAN; (rs + cs) * n];
            let mut work = MatMut::from_strided_slice_mut(&mut storage, n, n, rs, cs).unwrap();
            let mut got = vec![0; n];
            let mut ws = Workspace::new();
            let mut capacity = 0;
            for _ in 0..2 {
                work.copy_from(a.as_ref()).unwrap();
                let sign =
                    Lu::factor_in_place(work.reborrow_mut(), &mut got, Par::Threads(4), &mut ws)
                        .unwrap();
                assert_eq!(got, perm);
                assert_eq!(sign, reference.parity_sign());
                if capacity != 0 {
                    assert_eq!(ws.capacity_bytes(), capacity);
                }
                capacity = ws.capacity_bytes();
                assert!(capacity >= Workspace::bytes_for::<f64>(LU_NB * (n - LU_NB)).unwrap());
                for i in 0..n {
                    for j in 0..n {
                        if rs == 1 {
                            assert_eq!(work[(i, j)].to_bits(), expected[(i, j)].to_bits());
                        } else {
                            assert!((work[(i, j)] - expected[(i, j)]).abs() <= 1e-13);
                        }
                    }
                }
            }
            assert!(storage[rs.min(cs) * (n - 1) + 1].is_nan());
        }
    }

    #[test]
    fn lu_rejects_overflow_in_upper_entries_and_keeps_first_pivot_on_ties() {
        let tiny = f64::from_bits(1);
        let a = Mat::from_row_major_slice(&[tiny, 0.0, -tiny, tiny], 2, 2).unwrap();
        let lu = Lu::factor(a.as_ref()).unwrap();
        assert_eq!(lu.row_permutation(), &[0, 1]);
        assert_eq!(lu.factors()[(1, 0)], -1.0);
        for n in [3, 2 * LU_NB + 1] {
            let mut a = Mat::from_fn(n, n, |i, j| if i == j { 1.0 } else { 0.0 });
            a[(1, 0)] = -1.0;
            a[(0, n - 1)] = f64::MAX;
            a[(1, n - 1)] = f64::MAX;
            assert!(matches!(
                Lu::factor(a.as_ref()),
                Err(Error::NumericalInstability { .. })
            ));
        }
    }

    #[test]
    fn lu_slogdet_sign_and_magnitude_and_singularity_guard() {
        // Known 3x3 permutation + sign flip with exact det = -12.0.
        let a = Mat::from_row_major_slice(
            &[
                0.0, 2.0, 1.0, //
                3.0, 0.0, 0.0, //
                0.0, 0.0, 2.0,
            ],
            3,
            3,
        )
        .unwrap();
        let lu = Lu::factor(a.as_ref()).unwrap();
        assert!((lu.det() + 12.0).abs() <= 1e-13);
        let (sign, log_abs) = lu.log_abs_det();
        assert_eq!(sign, -1.0);
        assert!((log_abs - 12.0_f64.ln()).abs() <= 1e-14);

        // Singular matrix fails closed with Error::SingularMatrix.
        let singular = Mat::from_row_major_slice(
            &[
                1.0, 2.0, 3.0, //
                2.0, 4.0, 6.0, //
                1.0, 0.0, 1.0,
            ],
            3,
            3,
        )
        .unwrap();
        assert!(matches!(
            Lu::factor(singular.as_ref()),
            Err(Error::SingularMatrix { .. })
        ));
    }

    #[test]
    fn equilibrated_lu_handles_extreme_1e_pm_300_and_mixed_row_col_scales() {
        // 1. Uniform extreme scales: 1e-300 and 1e300.
        for &scale in &[1e-300_f64, 1e300_f64] {
            let a =
                Mat::from_row_major_slice(&[2.0 * scale, -scale, 0.5 * scale, 3.0 * scale], 2, 2)
                    .unwrap();
            let eq = EquilibratedLu::factor(a.as_ref()).unwrap();
            let x_true = Col::from_slice(&[-1.25, 2.5]);
            let b = Col::from_slice(&[
                (2.0 * (-1.25) - 2.5) * scale,
                (0.5 * (-1.25) + 3.0 * 2.5) * scale,
            ]);
            let x = eq.solve(b.as_ref()).unwrap();
            assert!((x[0] - x_true[0]).abs() <= 1e-14);
            assert!((x[1] - x_true[1]).abs() <= 1e-14);

            // det = 6.5 * scale^2 > 0
            let (sign, log_abs) = eq.log_abs_det();
            assert_eq!(sign, 1.0);
            assert!((log_abs - (6.5_f64.ln() + 2.0 * scale.ln())).abs() <= 1e-11);

            let inv = eq.inverse().unwrap();
            assert!(((inv[(0, 0)] * scale) - 3.0 / 6.5).abs() <= 1e-14);
            assert!(((inv[(0, 1)] * scale) - 1.0 / 6.5).abs() <= 1e-14);
            assert!(((inv[(1, 0)] * scale) + 0.5 / 6.5).abs() <= 1e-14);
            assert!(((inv[(1, 1)] * scale) - 2.0 / 6.5).abs() <= 1e-14);
        }

        // 2. Adversarial mixed column scales spanning 600 orders of magnitude:
        // A = [[1e-300, 1e300], [2e-300, 3e300]], x = [1e300, 1e-300] => b = [2.0, 5.0].
        // Naive float row-then-col scaling underflows col 0 to zero! Pure i32 exponent scaling
        // solves this to full machine precision.
        let a_adv = Mat::from_row_major_slice(&[1e-300, 1e300, 2e-300, 3e300], 2, 2).unwrap();
        let eq_adv = EquilibratedLu::factor(a_adv.as_ref()).unwrap();
        let b_adv = Col::from_slice(&[2.0, 5.0]);
        let x_adv = eq_adv.solve(b_adv.as_ref()).unwrap();
        assert!((x_adv[0] / 1e300 - 1.0).abs() <= 1e-14);
        assert!((x_adv[1] / 1e-300 - 1.0).abs() <= 1e-14);

        // det(A) = 1e-300 * 3e300 - 1e300 * 2e-300 = 1.0 => (sign = +1.0, log_abs = 0.0).
        let (sign_adv, log_adv) = eq_adv.log_abs_det();
        assert_eq!(sign_adv, 1.0);
        assert!(log_adv.abs() <= 1e-13);

        // Overflowing RHS (true x_0 = 1e550 > f64::MAX) must fail closed with NumericalInstability.
        let b_overflow = Col::from_slice(&[2e250, 5e250]);
        assert!(matches!(
            eq_adv.solve(b_overflow.as_ref()),
            Err(Error::NumericalInstability { .. })
        ));

        // Multi-RHS with disparate finite column scales (1e-250 vs 1e250 -> > 400-bit spread)
        // exercises the per-column power-of-two shift path cleanly.
        let a_unit = Mat::from_row_major_slice(&[2.0, -1.0, 0.5, 3.0], 2, 2).unwrap();
        let eq_unit = EquilibratedLu::factor(a_unit.as_ref()).unwrap();
        let b_multi = Mat::from_row_major_slice(
            &[
                1.0e-250, 1.0e250, //
                3.5e-250, 3.5e250,
            ],
            2,
            2,
        )
        .unwrap();
        let x_multi = eq_unit.solve_mat(b_multi.as_ref()).unwrap();
        // [2, -1; 0.5, 3] * [1, 1] = [1, 3.5]
        assert!((x_multi[(0, 0)] / 1e-250 - 1.0).abs() <= 1e-13);
        assert!((x_multi[(1, 0)] / 1e-250 - 1.0).abs() <= 1e-13);
        assert!((x_multi[(0, 1)] / 1e250 - 1.0).abs() <= 1e-13);
        assert!((x_multi[(1, 1)] / 1e250 - 1.0).abs() <= 1e-13);

        // 3. Centered RHS shift regression: diag(2^512, 1.0) with b = [0.5 + 11*2^-53, 2^512]
        // and 2^1020 * I_2 with b = [2^960, 2^1020] retain full 53-bit precision without
        // premature subnormal underflow.
        let p512 = 2.0_f64.powi(512);
        let a_d512 = Mat::from_row_major_slice(&[p512, 0.0, 0.0, 1.0], 2, 2).unwrap();
        let eq_d512 = EquilibratedLu::factor(a_d512.as_ref()).unwrap();
        let v_sr = 0.5 + 11.0 * 2.0_f64.powi(-53);
        let x_d512 = eq_d512
            .solve(Col::from_slice(&[v_sr, p512]).as_ref())
            .unwrap();
        assert_eq!(x_d512[0], v_sr * 2.0_f64.powi(-512));
        assert_eq!(x_d512[1], p512);

        let p1020 = 2.0_f64.powi(1020);
        let a_1020 = Mat::from_row_major_slice(&[p1020, 0.0, 0.0, p1020], 2, 2).unwrap();
        let eq_1020 = EquilibratedLu::factor(a_1020.as_ref()).unwrap();
        let x_1020 = eq_1020
            .solve(Col::from_slice(&[2.0_f64.powi(960), p1020]).as_ref())
            .unwrap();
        assert_eq!(x_1020[0], 2.0_f64.powi(-60));
        assert_eq!(x_1020[1], 1.0);

        // Fail-closed unrepresentable underflow on full column vs allowed partial underflow.
        let a_huge = Mat::from_row_major_slice(&[1e300, 0.0, 0.0, 1e300], 2, 2).unwrap();
        let eq_huge = EquilibratedLu::factor(a_huge.as_ref()).unwrap();
        assert!(matches!(
            eq_huge.solve(Col::from_slice(&[1e-300, -1e-300]).as_ref()),
            Err(Error::NumericalInstability { .. })
        ));
        let partial = eq_huge
            .solve(Col::from_slice(&[1e-300, 1e300]).as_ref())
            .unwrap();
        assert_eq!(partial[0], 0.0);
        assert_eq!(partial[1], 1.0);
    }

    #[test]
    fn dag_same_step_multi_slab_nonfinite_c_reports_earliest_column_offset() {
        let n = 384;
        // Pre-seed two distinct trailing slabs (`col 110` in slab 2 and `col 310` in slab 6)
        // with `INFINITY` below row 48 so both fail `gemm` input validation at step `s = 0`
        // (`(0, 2, rel_col)`) and verify `rel_col = 110 - 48` wins across all thread counts.
        let mut base = Mat::<f64>::identity(n, n);
        base[(100, 110)] = f64::INFINITY;
        base[(60, 310)] = f64::INFINITY;
        let rem0 = n - 48;
        let want_err = Error::NonFiniteInput {
            name: "c".to_owned(),
            index: (110 - 48) * rem0 + (100 - 48),
        };

        for par in [Par::Threads(2), Par::Threads(4), Par::Threads(8)] {
            let mut work = base.clone();
            let mut perm: Vec<usize> = (0..n).collect();
            let mut ws = Workspace::new();
            let workers = par.partition_budget().max(2);
            let err = super::update::factor_col_major_dag::<false>(
                work.as_mut(),
                &mut perm,
                super::outer_lu_nb(n),
                workers,
                par,
                &mut ws,
            )
            .unwrap_err();
            assert_eq!(err, want_err, "mismatch for {par:?}");
        }
    }
}
