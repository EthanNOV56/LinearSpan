//! Symmetric Positive Definite (SPD) Cholesky factorization ($A = L L^\top$) and exact
//! power-of-two diagonally equilibrated Cholesky ([`EquilibratedCholesky`]).
//!
//! - Small matrices ($n \le 32$) use no workspace storage. Packed in-place
//!   factors stage their result on the stack before committing it.
//! - Larger matrices ($n > 32$) use right-looking blocked Cholesky (`nb = 48`). Tall
//!   panels solve against a small diagonal block. Short sequential updates
//!   solve directly into the pack shared by both sides of the rank update.
//!   Other panels can use [`linearspan_blas::trsm_lower_t_right_in_place`]. Large
//!   parallel updates start the next solve as soon as its columns are ready.
//!   Other layouts use [`linearspan_blas::blas3::syrk_lower_into_with_frame`].
//!   A triangular condition probe screens for pivots sensitive to rounding unless
//!   strict diagonal dominance has already certified positive definiteness.
//!   Disputed columns use the original entries, including their off-diagonals.
//! - All routines read strictly the lower triangle ($i \ge j$), validate finiteness up front
//!   before mutating caller buffers, fail closed with [`Error::NotPositiveDefinite`] on any
//!   non-positive pivot, produce exact bitwise-symmetric inverses, and perform strictly `0` heap
//!   allocations on `*_in_place` / `*_into` hot paths after [`Workspace`] warm-up.

use linearspan_blas::{
    axpy,
    blas2::gemv_panel_into,
    blas3::{syrk_lower_into_with_frame, trsm_llt_left_in_place},
    gram_xtx_into, trsm_lower_left_in_place, trsm_lower_t_left_in_place, trsv_lower_in_place,
    trsv_lower_t_in_place,
};
use linearspan_core::{
    Col, ColMut, ColRef, Error, ExactAccumulator, Execution, Mat, MatMut, MatRef, Par, Result,
    Workspace, WorkspaceFrame, arena::with_tls_workspace, auto_factor_par, auto_gemm_par, two_prod,
    validate_finite_mat_named, validate_finite_slice_named,
};

use crate::{
    equilibration::{Solve, SolveRange, TriSolveKind, scaling_lost_bits},
    ilog2_floor_pos, scale_by_pow2_exp, validate_finite_lower_mat_named,
    validate_non_empty_square_mat,
};

mod packed;
mod panel;
mod pivot;
#[cfg(test)]
mod pivot_tests;
mod refine;
mod tile;

pub use packed::{
    cholesky_packed_lower_in_place, packed_lower_len, trsv_packed_lower_in_place,
    trsv_packed_lower_t_in_place,
};

/// Dimension threshold at or below which Cholesky uses the unblocked fast path directly.
const CHOL_SMALL_THRESHOLD: usize = 32;

/// Panel block size for right-looking blocked BLAS-3 Cholesky (compact under Miri).
#[cfg(not(miri))]
const CHOL_NB: usize = 48;
#[cfg(miri)]
const CHOL_NB: usize = 16;

/// Require disjoint row or column spans before parallel initialization.
/// A broadcast can have a tiny physical footprint even when its logical
/// allocation would be enormous.
#[inline]
fn disjoint_square_spans(a: MatRef<'_, f64>) -> bool {
    let inner = a.row_stride().min(a.col_stride());
    let outer = a.row_stride().max(a.col_stride());
    inner != 0 && outer > a.nrows().saturating_sub(1).saturating_mul(inner)
}

/// Share the first writes to the private factor. For cache-sized
/// column-major factors, separate zeroing from the contiguous copy so
/// neither inner loop has to branch at the diagonal. Larger factors
/// benefit more from writing each element just once.
fn parallel_lower(a: MatRef<'_, f64>, par: Par) -> Result<Mat<f64>> {
    use std::sync::{
        Mutex,
        atomic::{AtomicBool, Ordering},
    };
    let n = a.nrows();
    let invalid = AtomicBool::new(false);
    const COPY_LIMIT: usize = 3 * 1024 * 1024 / size_of::<f64>();
    let trial = if n.saturating_mul(n) <= COPY_LIMIT
        && let Some((src, ld)) = a.try_strided_col_major()
    {
        Mat::try_from_fn_with_par(n, n, par, |_, _| 0.).and_then(|mut l| {
            let dst = l
                .try_as_col_major_slice_mut()
                .ok_or_else(|| Error::InvalidInput {
                    detail: "expected a column-major Cholesky output".to_owned(),
                })?;
            let workers = panel::dag_workers(n, true, par);
            // Early columns are longer. Let each worker take several
            // groups, releasing the lock before inspecting the inputs.
            let width = n.div_ceil(4 * workers);
            let groups = Mutex::new(dst.chunks_mut(width * n).enumerate());
            let take = || groups.lock().unwrap_or_else(|e| e.into_inner()).next();
            linearspan_core::execute_chunks(par, workers, 1, |_, _| {
                while let Some((index, part)) = take() {
                    let valid = linearspan_blas::blas1::with_fma(
                        #[inline(always)]
                        || {
                            let mut valid = true;
                            for (k, col) in part.chunks_exact_mut(n).enumerate() {
                                let j = index * width + k;
                                let input = &src[j * ld + j..j * ld + n];
                                for (slot, &x) in col[j..].iter_mut().zip(input) {
                                    valid &= x.is_finite();
                                    *slot = x;
                                }
                            }
                            valid
                        },
                    );
                    if !valid {
                        invalid.store(true, Ordering::Relaxed);
                    }
                }
            });
            Ok(l)
        })
    } else {
        Mat::try_from_fn_with_par(n, n, par, |i, j| {
            if i < j {
                return 0.;
            }
            let value = a[(i, j)];
            if !value.is_finite() {
                invalid.store(true, Ordering::Relaxed);
            }
            value
        })
    };
    // Replay only on failure to recover the canonical shape or first
    // invalid lower entry, including when allocation failed.
    if trial.is_err() || invalid.into_inner() {
        validate_triangle("a", a)?;
    }
    trial
}

/// Check a whole column before branching so the common finite case can vectorize.
/// The shared validator supplies the canonical column-major error index on failure.
fn validate_triangle(name: &str, a: MatRef<'_, f64>) -> Result<()> {
    let n = a.nrows();
    n.checked_mul(n).ok_or_else(|| Error::InvalidInput {
        detail: "Cholesky matrix size overflows usize".to_owned(),
    })?;
    if let Some((data, ld)) = a.try_strided_col_major() {
        for j in 0..n {
            if !data[j * ld + j..j * ld + n]
                .iter()
                .fold(true, |ok, v| ok & v.is_finite())
            {
                return validate_finite_lower_mat_named(name, a);
            }
        }
        return Ok(());
    }
    if let Some((data, ld)) = a.try_strided_row_major() {
        for i in 0..n {
            if !data[i * ld..=i * ld + i]
                .iter()
                .fold(true, |ok, v| ok & v.is_finite())
            {
                return validate_finite_lower_mat_named(name, a);
            }
        }
        return Ok(());
    }
    validate_finite_lower_mat_named(name, a)
}

#[inline]
pub(super) fn cholesky_pivot(diag: f64, pivot_index: usize) -> Result<f64> {
    // A positive finite f64, including the smallest subnormal, has a finite nonzero root.
    if diag > 0.0 && diag <= f64::MAX {
        Ok(diag.sqrt())
    } else {
        Err(Error::NotPositiveDefinite {
            pivot_index,
            pivot_value: diag,
        })
    }
}

#[cold]
fn column_overflow(pivot_index: usize) -> Error {
    Error::NumericalInstability {
        detail: format!("cholesky column {pivot_index} overflowed during pivot division"),
    }
}

#[inline]
fn check_dim_eq(context: &'static str, expected: usize, actual: usize) -> Result<()> {
    (actual == expected)
        .then_some(())
        .ok_or_else(|| Error::DimensionMismatch {
            context: context.to_owned(),
            expected,
            actual,
        })
}

#[inline]
fn check_finite_out(xs: &[f64], detail: &'static str) -> Result<()> {
    xs.iter()
        .fold(true, |ok, v| ok & v.is_finite())
        .then_some(())
        .ok_or_else(|| Error::NumericalInstability {
            detail: detail.to_owned(),
        })
}

/// Fused single-`with_fma` forward (`L y = b`) and/or backward (`L^T x = y`) substitution on a
/// strided column-major lower factor `L` (`0`-ULP identical to `trsv_lower_in_place` +
/// `trsv_lower_t_in_place`, eliminating per-row `dot_dispatch` transitions on `L^T`).
#[inline]
fn solve_col_major_tri<const FORWARD: bool, const BACKWARD: bool>(
    data: &[f64],
    ld: usize,
    x: &mut [f64],
) {
    linearspan_blas::blas1::with_fma(
        #[inline(always)]
        || {
            let n = x.len();
            if FORWARD {
                for j in 0..n {
                    let col = &data[j * ld..j * ld + n];
                    x[j] /= col[j];
                    let s = -x[j];
                    if s != 0.0 {
                        x[j + 1..n]
                            .iter_mut()
                            .zip(&col[j + 1..n])
                            .for_each(|(y, &v)| *y = s.mul_add(v, *y));
                    }
                }
            }
            if BACKWARD {
                for i in (0..n).rev() {
                    let col = &data[i * ld..i * ld + n];
                    if i + 1 < n {
                        let (ca, ra) = col[i + 1..n].as_chunks::<4>();
                        let (cb, rb) = x[i + 1..n].as_chunks::<4>();
                        let mut s = [0.0_f64; 4];
                        for (va, vb) in ca.iter().zip(cb) {
                            (0..4).for_each(|k| s[k] = va[k].mul_add(vb[k], s[k]));
                        }
                        let rem = ra.iter().zip(rb).fold(0.0, |r, (&a, &b)| a.mul_add(b, r));
                        x[i] -= ((s[0] + s[1]) + (s[2] + s[3])) + rem;
                    }
                    x[i] /= col[i];
                }
            }
        },
    );
}

/// Stage small contiguous row-major in-place Cholesky (`n <= CHOL_SMALL_THRESHOLD`) through the
/// packed column-major stack kernel so row-major inputs avoid dual mirrors and fail closed.
fn staged_row_major(data: &mut [f64], n: usize) -> Result<()> {
    let mut buf = [0.0_f64; CHOL_SMALL_THRESHOLD * CHOL_SMALL_THRESHOLD];
    let col = &mut buf[..n * n];
    for i in 0..n {
        data[i * n..=i * n + i]
            .iter()
            .enumerate()
            .for_each(|(j, &v)| col[j * n + i] = v);
    }
    tile::staged(col, n)?;
    for i in 0..n {
        let row = &mut data[i * n..(i + 1) * n];
        row[..=i]
            .iter_mut()
            .enumerate()
            .for_each(|(j, s)| *s = col[j * n + i]);
        row[i + 1..].fill(0.0);
    }
    Ok(())
}

/// Factor one column without touching the strict upper triangle. In-place
/// callers keep original off-diagonals there for the condition check.
#[inline]
fn factor_panel_column(
    left: &[f64],
    ld: usize,
    col: &mut [f64],
    j: usize,
    pivot_index: usize,
) -> Result<()> {
    let n = col.len();
    let active = &mut col[j..];
    let mut diag = active[0];
    if j != 0 {
        // Accumulate the negative sum of squares from -0, then add the original
        // diagonal once. The rest of the column starts at A[i,j], so GEMV
        // applies the same ordered fused subtractions as successive AXPYs.
        active[0] = -0.0;
        if active.len() <= CHOL_SMALL_THRESHOLD {
            linearspan_blas::blas1::with_fma(
                #[inline(always)]
                || {
                    for k in 0..j {
                        let c = -left[k * ld + j];
                        if c != 0.0 {
                            active
                                .iter_mut()
                                .zip(&left[k * ld + j..k * ld + n])
                                .for_each(|(y, &x)| *y = c.mul_add(x, *y));
                        }
                    }
                },
            );
        } else if j == 1 {
            // A one-column GEMV can take the row-dot path, rounding the product
            // before subtraction. AXPY retains the single FMA here.
            axpy(-left[j], &left[j..n], active)?;
        } else {
            let mut buf = [0.0; PANEL_CAPACITY];
            let coeffs = &mut buf[..j];
            for (k, coeff) in coeffs.iter_mut().enumerate() {
                *coeff = left[k * ld + j];
            }
            let panel = MatRef::from_strided_slice(&left[j..], n - j, j, 1, ld)?;
            gemv_panel_into(1.0, active, -1.0, panel, coeffs)?;
        }
        diag += active[0];
    }
    let pivot = cholesky_pivot(diag, pivot_index)?;
    active[0] = pivot;
    let mut finite = true;
    for v in &mut active[1..] {
        *v /= pivot;
        finite &= v.is_finite();
    }
    if !finite {
        return Err(column_overflow(pivot_index));
    }
    Ok(())
}

const PANEL_CAPACITY: usize = if CHOL_NB > CHOL_SMALL_THRESHOLD {
    CHOL_NB
} else {
    CHOL_SMALL_THRESHOLD
};

/// Factor a square diagonal block or a full column-major panel (rows >= columns).
/// `pivot_offset` maps local pivots to indices in the original matrix.
fn cholesky_unblocked_in_place(mut a: MatMut<'_, f64>, pivot_offset: usize) -> Result<()> {
    let n = a.nrows();
    let width = a.ncols();
    if width <= PANEL_CAPACITY
        && let Some(packed) = a.try_as_col_major_slice_mut()
    {
        return tile::factor::<8>(None, packed, n, width, pivot_offset);
    }
    if width <= PANEL_CAPACITY && a.is_col_major() {
        let ld = a.col_stride();
        for j in 0..width {
            let (left, mut right) = a.reborrow_mut().split_at_col_mut(j)?;
            let col = right
                .col_slice_mut(0, 0, n)
                .ok_or_else(|| Error::InvalidInput {
                    detail: "expected a contiguous Cholesky panel column".to_owned(),
                })?;
            factor_panel_column(
                left.as_ref().as_storage_slice(),
                ld,
                col,
                j,
                pivot_offset + j,
            )?;
        }
        return Ok(());
    }
    // General strided panels, also used for an unblocked test reference.
    for j in 0..width {
        let sum_sq = (0..j).fold(0.0_f64, |s, k| a[(j, k)].mul_add(a[(j, k)], s));
        let l_jj = cholesky_pivot(a[(j, j)] - sum_sq, pivot_offset + j)?;
        a[(j, j)] = l_jj;
        for i in (j + 1)..n {
            let acc = (0..j).fold(a[(i, j)], |s, k| (-a[(j, k)]).mul_add(a[(i, k)], s));
            let val = acc / l_jj;
            if !val.is_finite() {
                return Err(Error::NumericalInstability {
                    detail: format!(
                        "cholesky entry ({}, {}) overflowed during pivot division",
                        pivot_offset + i,
                        pivot_offset + j
                    ),
                });
            }
            a[(i, j)] = val;
        }
    }
    Ok(())
}

/// Zero out the strict upper triangle (`i < j`) of a square matrix in place.
#[inline]
fn zero_strict_upper(a: &mut MatMut<'_, f64>, par: Par) {
    let n = a.nrows();
    // Parallelize only when the matrix exceeds L2/L3 cache (`n >= 2048`, `>= 32 MiB`)
    // so cache-resident `factor_in_place` loops avoid cross-core RFO invalidations.
    let workers = if n >= 2048 {
        panel::dag_workers(n, a.is_col_major(), par)
    } else {
        1
    };
    if workers > 1
        && let Some(data) = a.try_as_col_major_slice_mut()
    {
        let width = n.div_ceil(4 * workers).max(1);
        let groups = std::sync::Mutex::new(data.chunks_mut(width * n).enumerate());
        let take = || groups.lock().unwrap_or_else(|e| e.into_inner()).next();
        par.with_batch(|batch| {
            batch.run(|_| {
                linearspan_core::execute_chunks(par, workers, 1, |_, _| {
                    while let Some((index, part)) = take() {
                        for (k, col) in part.chunks_exact_mut(n).enumerate() {
                            let j = index * width + k;
                            col[..j].fill(0.0);
                        }
                    }
                });
            });
        });
        return;
    }
    if a.is_row_major() && !a.is_col_major() {
        for i in 0..n {
            if let Some(upper) = a.row_slice_mut(i, i + 1, n - i - 1) {
                upper.fill(0.0);
            } else {
                (i + 1..n).for_each(|j| a[(i, j)] = 0.0);
            }
        }
        return;
    }
    for j in 1..n {
        if let Some(upper) = a.col_slice_mut(0, j, j) {
            upper.fill(0.0);
        } else {
            (0..j).for_each(|i| a[(i, j)] = 0.0);
        }
    }
}

/// A single right-looking factorization also handles a row-major input
/// through the transposed view of its mirrored lower triangle.
fn cholesky_blocked_in_place(
    mut a: MatMut<'_, f64>,
    par: Par,
    mut scratch: WorkspaceFrame<'_>,
    pipeline: bool,
) -> Result<()> {
    let n = a.nrows();
    // The last panel from the parallel prefix is already solved. Its rank
    // update is the first of the ordinary short-tail updates below.
    let start = if pipeline {
        panel::factor_prefix(a.reborrow_mut(), par, scratch.reborrow())?
    } else {
        0
    };
    // After the last parallel update the trailing order is below
    // MIN_TRAIL. Keep its packed solves and updates on the caller.
    let par = if pipeline { Par::Seq } else { par };
    let mut k = start;
    while k < n {
        let kb = (n - k).min(CHOL_NB);
        let rem = n - (k + kb);
        let sub = a.reborrow_mut().submatrix_mut(k, k, n - k, n - k)?;
        if sub.is_col_major() {
            let (panel, trail) = sub.split_at_col_mut(kb)?;
            let solved = pipeline && k == start;
            if rem > 0 {
                let a22 = trail.subrows_mut(kb, rem)?;
                panel::update(a22, panel, k, par, scratch.reborrow(), solved)?;
            } else if !solved {
                panel::factor_panel(panel, k, Some(scratch.reborrow()))?;
            }
        } else {
            // A general strided panel may overlap the trailing matrix's
            // storage span. Detach only those columns, keeping padding intact.
            let mut sub = sub;
            let (buf, mut frame) = scratch.reborrow().try_alloc::<f64>((n - k) * kb)?;
            let mut panel = MatMut::from_col_major_slice_mut(buf, n - k, kb)?;
            for j in 0..kb {
                for i in j..(n - k) {
                    panel[(i, j)] = sub[(i, j)];
                }
            }
            let result = panel::factor_panel(panel.reborrow_mut(), k, Some(frame.reborrow()));
            for j in 0..kb {
                for i in j..(n - k) {
                    sub[(i, j)] = panel[(i, j)];
                }
            }
            result?;
            if rem > 0 {
                let a22 = sub.submatrix_mut(kb, kb, rem, rem)?;
                let l21 = panel.as_ref().subrows(kb, rem)?;
                syrk_lower_into_with_frame(1.0, a22, -1.0, l21, par, frame)
                    .map_err(|e| panel::update_error(e, k, rem))?;
            }
        }
        k += kb;
    }
    Ok(())
}

/// Symmetric Positive Definite (SPD) Cholesky factorization ($A = L L^\top$).
#[derive(Debug, Clone)]
pub struct Cholesky {
    l: Mat<f64>,
}

impl Cholesky {
    /// Factor a symmetric positive definite matrix $A = L L^\top$ using its lower triangle
    /// ($i \ge j$) with automatic parallelism.
    ///
    /// The upper triangle is ignored. Use [`linearspan_blas::symv_into`]
    /// to check a residual from the same lower triangle.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidInput`] if `a` is empty, [`Error::DimensionMismatch`] if `a` is
    /// not square, [`Error::NonFiniteInput`] if any lower-triangle entry is `NaN` or infinite,
    /// [`Error::NotPositiveDefinite`] if any pivot is non-positive, or
    /// [`Error::AllocationFailed`] / [`Error::NumericalInstability`] on allocation or overflow
    /// failure.
    pub fn factor(a: MatRef<'_, f64>) -> Result<Self> {
        Self::factor_with_par(a, auto_factor_par(a.nrows(), a.ncols()))
    }

    /// Factor a symmetric positive definite matrix $A = L L^\top$ using its lower triangle
    /// ($i \ge j$) and an explicit parallelism policy `par`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidInput`] if `a` is empty, [`Error::DimensionMismatch`] if `a` is
    /// not square, [`Error::NonFiniteInput`] if any lower-triangle entry is `NaN` or infinite,
    /// [`Error::NotPositiveDefinite`] if any pivot is non-positive, or
    /// [`Error::AllocationFailed`] / [`Error::NumericalInstability`] on allocation or overflow
    /// failure.
    pub fn factor_with_par(a: MatRef<'_, f64>, par: Par) -> Result<Self> {
        let n = validate_non_empty_square_mat("Cholesky::factor", a)?;
        let init_parallel = disjoint_square_spans(a) && panel::dag_workers(n, true, par) > 1;
        let finish = |mut l: Mat<f64>| {
            with_tls_workspace(|ws| Self::factor_prepared(l.as_mut(), Some(a), false, par, ws))?;
            Ok(Self { l })
        };
        if init_parallel {
            // Reuse one pool entry for initialization and all panel updates.
            return par.with_batch(|batch| batch.run(|_| finish(parallel_lower(a, par)?)));
        }
        let l = if let Some((src, ld)) = a.try_strided_col_major() {
            // Unit-stride columns cannot be repeated. Copy only active
            // entries and check each one while writing the private factor.
            let mut l = match Mat::<f64>::try_zeros(n, n) {
                Ok(mat) => mat,
                Err(err) => {
                    validate_triangle("a", a)?;
                    return Err(err);
                }
            };
            let dst = l
                .try_as_col_major_slice_mut()
                .ok_or_else(|| Error::InvalidInput {
                    detail: "expected a column-major Cholesky output".to_owned(),
                })?;
            if n <= tile::STACK_LIMIT && ld == n {
                tile::checked(src, dst, n)?;
                return Ok(Self { l });
            }
            for (j, col) in dst.chunks_exact_mut(n).enumerate() {
                let mut valid = true;
                for (slot, &x) in col[j..].iter_mut().zip(&src[j * ld + j..j * ld + n]) {
                    valid &= x.is_finite();
                    *slot = x;
                }
                if !valid {
                    validate_finite_lower_mat_named("a", a)?;
                }
            }
            l
        } else {
            // General read-only views can have an overflowing logical
            // size despite a short backing slice. Check before allocating.
            validate_triangle("a", a)?;
            let mut l = Mat::<f64>::try_zeros(n, n)?;
            for j in 0..n {
                for i in j..n {
                    l[(i, j)] = a[(i, j)];
                }
            }
            l
        };
        finish(l)
    }

    /// Factor a symmetric positive definite matrix $A = L L^\top$ **in place** using a reusable
    /// 64-byte aligned [`Workspace`] (`0` heap allocations after warm-up).
    ///
    /// Reads strictly the lower triangle ($i \ge j$), validates finiteness up front before
    /// modifying `a`, overwrites the lower triangle with $L$, and zeroes the strict upper triangle
    /// ($i < j$).
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidInput`] if `a` is empty, [`Error::DimensionMismatch`] if `a` is
    /// not square, [`Error::NonFiniteInput`] if any lower-triangle entry is `NaN` or infinite,
    /// [`Error::NotPositiveDefinite`] if any pivot is non-positive, or
    /// [`Error::AllocationFailed`] / [`Error::NumericalInstability`] on workspace or overflow
    /// failure.
    pub fn factor_in_place<'exec>(
        mut a: MatMut<'_, f64>,
        par: impl Into<Execution<'exec>>,
        ws: &mut Workspace,
    ) -> Result<()> {
        let n = validate_non_empty_square_mat("Cholesky::factor_in_place", a.as_ref())?;
        if n <= CHOL_SMALL_THRESHOLD {
            if let Some(data) = a.try_as_col_major_slice_mut() {
                return tile::staged(data, n);
            }
            if let Some(data) = a.try_as_row_major_slice_mut() {
                return staged_row_major(data, n);
            }
        }
        let transposed = a.is_row_major() && !a.is_col_major();
        // The blocked column-major path also validates while checking
        // diagonal dominance. Mirroring needs validated inputs immediately.
        if transposed || n <= CHOL_SMALL_THRESHOLD {
            validate_triangle("a", a.as_ref())?;
        }
        par.into().run(|par| {
            if transposed {
                // Give the row-major case a contiguous column-major view.
                pivot::mirror_original(&mut a);
                Self::factor_prepared(a.reborrow_mut().transpose_mut(), None, true, par, ws)?;
                let mut t = a.reborrow_mut().transpose_mut();
                pivot::mirror_original(&mut t);
            } else {
                Self::factor_prepared(a.reborrow_mut(), None, false, par, ws)?;
            }
            zero_strict_upper(&mut a, par);
            Ok(())
        })
    }

    fn factor_prepared(
        mut a: MatMut<'_, f64>,
        original: Option<MatRef<'_, f64>>,
        mirrored: bool,
        par: Par,
        ws: &mut Workspace,
    ) -> Result<()> {
        let n = a.nrows();
        let save = original.is_none() && !mirrored;
        if n <= CHOL_SMALL_THRESHOLD {
            if save {
                pivot::mirror_original(&mut a);
            }
            let mut work = [0.0; 3 * CHOL_SMALL_THRESHOLD];
            let (diag, sums) = work[..3 * n].split_at_mut(n);
            pivot::save_diagonal(a.as_ref(), diag);
            let result = cholesky_unblocked_in_place(a.reborrow_mut(), 0);
            return pivot::check(a, original, diag, sums, result);
        }
        // The whole factorization determines the automatic budget.
        // A shallow rank update alone may miss the rectangular GEMM
        // threshold. Below the parallel prefix crossover, contiguous
        // panels share one pack and need no separate pool entries.
        let par = if n <= 3 * CHOL_NB || (a.is_col_major() && n < panel::PARALLEL_MIN) {
            Par::Seq
        } else if par == Par::Auto {
            Par::Threads(auto_factor_par(n, n).partition_budget())
        } else {
            par
        };
        let (work, scratch, pipeline) =
            panel::scratch(ws, n, a.is_col_major(), par).or_else(|err| {
                // Preserve the first nonfinite input error even on scratch failure.
                if save {
                    validate_triangle("a", a.as_ref())?;
                }
                Err(err)
            })?;
        let (diag, sums) = work.split_at_mut(n);
        if save {
            if panel::dominant(a.as_ref(), diag) {
                return cholesky_blocked_in_place(a, par, scratch, pipeline);
            }
            validate_triangle("a", a.as_ref())?;
            pivot::mirror_original(&mut a);
        }
        pivot::save_diagonal(a.as_ref(), diag);
        let result = cholesky_blocked_in_place(a.reborrow_mut(), par, scratch, pipeline);
        pivot::check(a, original, diag, sums, result)
    }

    fn solve_llt_inner(
        l: MatRef<'_, f64>,
        b: ColRef<'_, f64>,
        mut out: ColMut<'_, f64>,
        check_pivots: bool,
    ) -> Result<()> {
        let n = l.nrows();
        check_dim_eq("Cholesky::solve_with_factor_into rhs length", n, b.len())?;
        check_dim_eq("Cholesky::solve_with_factor_into out length", n, out.len())?;
        validate_finite_slice_named("b", b.as_slice())?;
        if let Some((data, ld)) = l.try_strided_col_major() {
            if check_pivots {
                for i in 0..n {
                    let d = data[i * ld + i];
                    if !d.is_finite() || d == 0.0 {
                        return Err(Error::SingularMatrix {
                            detail: format!(
                                "trsv_lower: zero or non-finite pivot {d} at index {i}"
                            ),
                        });
                    }
                }
            }
            let dst = out.as_mut_slice();
            dst.copy_from_slice(b.as_slice());
            if n <= CHOL_SMALL_THRESHOLD {
                solve_col_major_tri::<true, true>(data, ld, dst);
            } else {
                trsv_lower_in_place(l, dst)?;
                solve_col_major_tri::<false, true>(data, ld, dst);
            }
        } else {
            out.as_mut_slice().copy_from_slice(b.as_slice());
            trsv_lower_in_place(l, out.as_mut_slice())?;
            trsv_lower_t_in_place(l, out.as_mut_slice())?;
        }
        check_finite_out(out.as_slice(), "Cholesky solve produced non-finite values")
    }

    /// Solve $L L^\top x = b$ into `out` directly from a pre-factored lower-triangular Cholesky
    /// factor `l` (such as one produced by [`Self::factor_in_place`]) with strictly `0` heap
    /// allocations.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidInput`] if `l` is empty, [`Error::DimensionMismatch`] on shape
    /// mismatch, [`Error::NonFiniteInput`] if `b` has non-finite entries,
    /// [`Error::SingularMatrix`] if any diagonal pivot of `l` is zero or non-finite, or
    /// [`Error::NumericalInstability`] if the solution overflows to non-finite values.
    pub fn solve_with_factor_into(
        l: MatRef<'_, f64>,
        b: ColRef<'_, f64>,
        out: ColMut<'_, f64>,
    ) -> Result<()> {
        validate_non_empty_square_mat("Cholesky::solve_with_factor_into", l)?;
        Self::solve_llt_inner(l, b, out, true)
    }

    /// Matrix dimension $n$.
    #[inline]
    #[must_use]
    pub const fn dim(&self) -> usize {
        self.l.nrows()
    }

    /// View of the lower-triangular Cholesky factor $L$ ($A = L L^\top$).
    #[inline]
    #[must_use]
    pub fn lower_factor(&self) -> MatRef<'_, f64> {
        self.l.as_ref()
    }

    /// Solve $A x = b$ for a single RHS column vector.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`] if `b.len() != self.dim()`,
    /// [`Error::NonFiniteInput`] if `b` contains non-finite values, or
    /// [`Error::AllocationFailed`] / [`Error::NumericalInstability`] on allocation or overflow
    /// failure.
    pub fn solve(&self, b: ColRef<'_, f64>) -> Result<Col<f64>> {
        let mut out = Col::<f64>::try_zeros(self.dim())?;
        self.solve_into(b, out.as_mut())?;
        Ok(out)
    }

    /// Solve $A x = b$ into `out` with strictly `0` heap allocations.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`] if `b.len() != self.dim()` or
    /// `out.len() != self.dim()`, [`Error::NonFiniteInput`] if `b` contains non-finite values, or
    /// [`Error::NumericalInstability`] if the solution overflows to non-finite values.
    pub fn solve_into(&self, b: ColRef<'_, f64>, out: ColMut<'_, f64>) -> Result<()> {
        Self::solve_llt_inner(self.l.as_ref(), b, out, false)
    }

    /// Solve $A X = B$ for multiple RHS columns.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`] if `b.nrows() != self.dim()`,
    /// [`Error::NonFiniteInput`] if `b` contains non-finite values, or
    /// [`Error::AllocationFailed`] / [`Error::NumericalInstability`] on allocation or overflow
    /// failure.
    pub fn solve_mat(&self, b: MatRef<'_, f64>) -> Result<Mat<f64>> {
        check_dim_eq("Cholesky::solve_mat rhs rows", self.dim(), b.nrows())?;
        let mut out = Mat::<f64>::try_zeros(self.dim(), b.ncols())?;
        let par = auto_gemm_par(self.dim(), b.ncols(), self.dim());
        with_tls_workspace(|ws| self.solve_mat_into(b, out.as_mut(), par, ws))?;
        Ok(out)
    }

    /// Solve $A X = B$ into `out` using a reusable [`Workspace`] (`0` heap allocations after
    /// warm-up).
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`] on incompatible shapes, [`Error::NonFiniteInput`] if
    /// `b` contains non-finite values, or [`Error::AllocationFailed`] /
    /// [`Error::NumericalInstability`] on workspace or overflow failure.
    pub fn solve_mat_into<'exec>(
        &self,
        b: MatRef<'_, f64>,
        mut out: MatMut<'_, f64>,
        par: impl Into<Execution<'exec>>,
        ws: &mut Workspace,
    ) -> Result<()> {
        let par = par.into();
        let n = self.dim();
        check_dim_eq("Cholesky::solve_mat_into rhs rows", n, b.nrows())?;
        check_dim_eq("Cholesky::solve_mat_into out rows", n, out.nrows())?;
        check_dim_eq("Cholesky::solve_mat_into out cols", b.ncols(), out.ncols())?;
        validate_finite_mat_named("b", b)?;
        if b.ncols() == 0 {
            return Ok(());
        }
        out.copy_from(b)?;
        trsm_llt_left_in_place(self.l.as_ref(), out.reborrow_mut(), par, ws)?;
        validate_finite_mat_named("out", out.as_ref()).map_err(|_| {
            Error::NumericalInstability {
                detail: "Cholesky::solve_mat_into produced non-finite values".to_owned(),
            }
        })?;
        Ok(())
    }

    fn solve_tri_vec<const LOWER: bool>(&self, b: ColRef<'_, f64>) -> Result<Col<f64>> {
        let n = self.dim();
        let (ctx, err) = if LOWER {
            (
                "Cholesky::solve_lower rhs length",
                "Cholesky::solve_lower produced non-finite values",
            )
        } else {
            (
                "Cholesky::solve_upper_t rhs length",
                "Cholesky::solve_upper_t produced non-finite values",
            )
        };
        check_dim_eq(ctx, n, b.len())?;
        validate_finite_slice_named("b", b.as_slice())?;
        let mut out = Col::<f64>::try_zeros(n)?;
        out.as_mut_slice().copy_from_slice(b.as_slice());
        if let Some((data, ld)) = self.l.as_ref().try_strided_col_major() {
            if LOWER {
                solve_col_major_tri::<true, false>(data, ld, out.as_mut_slice());
            } else {
                solve_col_major_tri::<false, true>(data, ld, out.as_mut_slice());
            }
        } else if LOWER {
            trsv_lower_in_place(self.l.as_ref(), out.as_mut_slice())?;
        } else {
            trsv_lower_t_in_place(self.l.as_ref(), out.as_mut_slice())?;
        }
        check_finite_out(out.as_slice(), err)?;
        Ok(out)
    }

    fn solve_tri_mat<const LOWER: bool>(&self, b: MatRef<'_, f64>) -> Result<Mat<f64>> {
        let n = self.dim();
        let (ctx, err) = if LOWER {
            (
                "Cholesky::solve_lower_mat rhs rows",
                "Cholesky::solve_lower_mat produced non-finite values",
            )
        } else {
            (
                "Cholesky::solve_upper_t_mat rhs rows",
                "Cholesky::solve_upper_t_mat produced non-finite values",
            )
        };
        check_dim_eq(ctx, n, b.nrows())?;
        validate_finite_mat_named("b", b)?;
        let mut out = Mat::<f64>::try_zeros(n, b.ncols())?;
        if b.ncols() == 0 {
            return Ok(out);
        }
        out.as_mut().copy_from(b)?;
        let par = auto_gemm_par(n, b.ncols(), n);
        with_tls_workspace(|ws| {
            if LOWER {
                trsm_lower_left_in_place(self.l.as_ref(), out.as_mut(), par, ws)
            } else {
                trsm_lower_t_left_in_place(self.l.as_ref(), out.as_mut(), par, ws)
            }
        })?;
        validate_finite_mat_named("out", out.as_ref()).map_err(|_| {
            Error::NumericalInstability {
                detail: err.to_owned(),
            }
        })?;
        Ok(out)
    }

    /// Solve the lower-triangular system $L x = b$.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`] if `b.len() != self.dim()`,
    /// [`Error::NonFiniteInput`] if `b` contains non-finite values, or
    /// [`Error::AllocationFailed`] / [`Error::NumericalInstability`] on allocation or overflow.
    pub fn solve_lower(&self, b: ColRef<'_, f64>) -> Result<Col<f64>> {
        self.solve_tri_vec::<true>(b)
    }

    /// Solve the lower-triangular matrix system $L X = B$.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`] if `b.nrows() != self.dim()`,
    /// [`Error::NonFiniteInput`] if `b` contains non-finite values, or
    /// [`Error::AllocationFailed`] / [`Error::NumericalInstability`] on allocation or overflow.
    pub fn solve_lower_mat(&self, b: MatRef<'_, f64>) -> Result<Mat<f64>> {
        self.solve_tri_mat::<true>(b)
    }

    /// Solve the transposed lower-triangular system $L^\top x = b$.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`] if `b.len() != self.dim()`,
    /// [`Error::NonFiniteInput`] if `b` contains non-finite values, or
    /// [`Error::AllocationFailed`] / [`Error::NumericalInstability`] on allocation or overflow.
    pub fn solve_upper_t(&self, b: ColRef<'_, f64>) -> Result<Col<f64>> {
        self.solve_tri_vec::<false>(b)
    }

    /// Solve the transposed lower-triangular matrix system $L^\top X = B$.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`] if `b.nrows() != self.dim()`,
    /// [`Error::NonFiniteInput`] if `b` contains non-finite values, or
    /// [`Error::AllocationFailed`] / [`Error::NumericalInstability`] on allocation or overflow.
    pub fn solve_upper_t_mat(&self, b: MatRef<'_, f64>) -> Result<Mat<f64>> {
        self.solve_tri_mat::<false>(b)
    }

    /// Compute the exact bitwise-symmetric inverse $A^{-1} = L^{-\top} L^{-1}$.
    ///
    /// Guarantees `inv[(i, j)].to_bits() == inv[(j, i)].to_bits()` for all `(i, j)`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::AllocationFailed`] on allocation failure or
    /// [`Error::NumericalInstability`] if the inverse overflows `f64::MAX`.
    pub fn inverse(&self) -> Result<Mat<f64>> {
        let n = self.dim();
        let par = auto_gemm_par(n, n, n);
        let mut l_inv = Mat::<f64>::try_zeros(n, n)?;
        (0..n).for_each(|i| l_inv[(i, i)] = 1.0);
        let mut inv = Mat::<f64>::try_zeros(n, n)?;
        with_tls_workspace(|ws| {
            trsm_lower_left_in_place(self.l.as_ref(), l_inv.as_mut(), par, ws)?;
            gram_xtx_into(inv.as_mut(), l_inv.as_ref(), par, ws)
        })?;
        validate_finite_mat_named("inverse", inv.as_ref()).map_err(|_| {
            Error::NumericalInstability {
                detail: "Cholesky::inverse overflowed finite f64 range".to_owned(),
            }
        })?;
        Ok(inv)
    }

    /// Overflow-safe exact-compensated log-determinant $\ln |A| = 2 \sum_{i=0}^{n-1} \ln L_{ii}$.
    ///
    /// Accumulates $\sum \ln L_{ii}$ with the 2176-bit [`ExactAccumulator`] to prevent
    /// cancellation loss across widely varying diagonal scales.
    #[must_use]
    pub fn log_det(&self) -> f64 {
        let mut acc = ExactAccumulator::new();
        (0..self.dim()).for_each(|i| acc.add(self.l[(i, i)].ln()));
        2.0 * acc.finalize()
    }
}

/// Stabilization policy for [`EquilibratedCholesky`] when an input covariance or precision matrix
/// is mildly indefinite or singular from floating-point roundoff.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum CholeskyJitterPolicy {
    /// Strictly reject non-positive-definite matrices with [`Error::NotPositiveDefinite`] and add
    /// zero diagonal jitter (default).
    Strict,
    /// Retry with ascending diagonal jitter factors applied to the equilibrated $O(1)$-diagonal
    /// matrix $C = D A D$, accepting the smallest jitter that yields an SPD factor.
    AdaptiveRelative {
        /// Initial relative diagonal jitter on $C$ (must be finite and `> 0.0`, e.g. `1e-12`).
        initial_jitter: f64,
        /// Multiplicative growth factor per retry (must be finite and `> 1.0`, e.g. `100.0`).
        growth: f64,
        /// Maximum number of jittered retries (`>= 1`, e.g. `4` for `1e-12, 1e-10, 1e-8, 1e-6`).
        max_retries: usize,
    },
}

impl Default for CholeskyJitterPolicy {
    #[inline]
    fn default() -> Self {
        Self::Strict
    }
}

impl CholeskyJitterPolicy {
    /// Standard adaptive relative jitter schedule (`1e-12, 1e-10, 1e-8, 1e-6`) on the
    /// equilibrated matrix $C$.
    #[inline]
    #[must_use]
    pub const fn default_adaptive() -> Self {
        Self::AdaptiveRelative {
            initial_jitter: 1e-12,
            growth: 100.0,
            max_retries: 4,
        }
    }

    fn validate(self) -> Result<()> {
        let Self::AdaptiveRelative {
            initial_jitter,
            growth,
            max_retries,
        } = self
        else {
            return Ok(());
        };
        let invalid = |detail: String| Err(Error::InvalidInput { detail });
        if !initial_jitter.is_finite() || initial_jitter <= 0.0 {
            return invalid(format!(
                "CholeskyJitterPolicy::AdaptiveRelative initial_jitter must be finite > 0, got {initial_jitter}"
            ));
        }
        if !growth.is_finite() || growth <= 1.0 {
            return invalid(format!(
                "CholeskyJitterPolicy::AdaptiveRelative growth must be finite > 1, got {growth}"
            ));
        }
        if max_retries == 0 {
            return invalid(
                "CholeskyJitterPolicy::AdaptiveRelative max_retries must be >= 1".to_owned(),
            );
        }
        Ok(())
    }
}

/// Diagonally equilibrated SPD Cholesky factorization $A = D^{-1} C D^{-1}$ ($C = L_C L_C^\top$)
/// using exact power-of-two diagonal scaling $D = \operatorname{diag}(2^{e_i})$.
///
/// Diagonal scaling must preserve every bit of the lower triangle. If a
/// nonzero entry would lose bits, factorization returns
/// [`Error::NumericalInstability`]. Optional [`CholeskyJitterPolicy`]
/// applies to the scaled matrix. For a diagonal matrix with no applied
/// jitter, solves divide directly by the original diagonal.
///
/// When a common scale is insufficient, the solver tracks an exponent
/// per row through both triangular solves. For more than 128 rows,
/// factors that use triangular solves reserve 16 bytes per row for this
/// fallback. Concurrent fallback solves on the same factor share a lock.
/// Ordinary solves take no lock. Clones own independent storage.
#[derive(Debug, Clone)]
pub struct EquilibratedCholesky {
    limits: SolveRange,
    chol_c: Cholesky,
    /// Exact binary exponents `e_i` such that $D = \operatorname{diag}(2^{e_i})$ and $C = D A D$.
    diag_exps: Vec<i32>,
    /// Diagonal jitter applied to the equilibrated matrix $C$ (`0.0` when strict or unnecessary).
    applied_jitter: f64,
}

impl EquilibratedCholesky {
    /// Strictly factor `a` using exact power-of-two diagonal equilibration and zero jitter
    /// ([`CholeskyJitterPolicy::Strict`]).
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidInput`], [`Error::DimensionMismatch`], [`Error::NonFiniteInput`],
    /// [`Error::NotPositiveDefinite`], [`Error::AllocationFailed`], or
    /// [`Error::NumericalInstability`].
    pub fn factor(a: MatRef<'_, f64>) -> Result<Self> {
        Self::factor_with_par_and_policy(
            a,
            auto_factor_par(a.nrows(), a.ncols()),
            CholeskyJitterPolicy::Strict,
        )
    }

    /// Factor `a` using exact power-of-two diagonal equilibration and the requested
    /// [`CholeskyJitterPolicy`].
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidInput`], [`Error::DimensionMismatch`], [`Error::NonFiniteInput`],
    /// [`Error::NotPositiveDefinite`], [`Error::AllocationFailed`], or
    /// [`Error::NumericalInstability`].
    pub fn factor_with_policy(a: MatRef<'_, f64>, policy: CholeskyJitterPolicy) -> Result<Self> {
        Self::factor_with_par_and_policy(a, auto_factor_par(a.nrows(), a.ncols()), policy)
    }

    /// Factor `a` using exact power-of-two diagonal equilibration, explicit parallelism policy
    /// `par`, and stabilization policy `policy`.
    ///
    /// Reads strictly the lower triangle ($i \ge j$) of `a`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidInput`], [`Error::DimensionMismatch`], [`Error::NonFiniteInput`],
    /// [`Error::NotPositiveDefinite`], [`Error::AllocationFailed`], or
    /// [`Error::NumericalInstability`].
    pub fn factor_with_par_and_policy(
        a: MatRef<'_, f64>,
        par: Par,
        policy: CholeskyJitterPolicy,
    ) -> Result<Self> {
        policy.validate()?;
        validate_non_empty_square_mat("EquilibratedCholesky::factor", a)?;
        validate_triangle("a", a)?;
        Self::factor_validated(a, par, policy, |i, j| (a[(i, j)], 0))
    }

    // The validated lower triangle may come from an average of both
    // triangles. Fold its binary exponent into the equilibration shift
    // before rounding. The diagonal must be unchanged.
    pub(super) fn factor_validated(
        a: MatRef<'_, f64>,
        par: Par,
        policy: CholeskyJitterPolicy,
        entry: impl Fn(usize, usize) -> (f64, i32),
    ) -> Result<Self> {
        let n = a.nrows();
        let strict = matches!(policy, CholeskyJitterPolicy::Strict);
        let max_pos = (0..n).fold(0.0_f64, |acc, i| acc.max(a[(i, i)]));
        if !strict && max_pos <= 0.0 {
            return Err(Error::NotPositiveDefinite {
                pivot_index: 0,
                pivot_value: a[(0, 0)],
            });
        }
        let fallback_exp = if max_pos > 0.0 {
            -ilog2_floor_pos(max_pos).div_euclid(2)
        } else {
            0
        };
        let mut diag_exps = vec![0_i32; n];
        for (i, slot) in diag_exps.iter_mut().enumerate() {
            let d = a[(i, i)];
            *slot = if d > 0.0 {
                -ilog2_floor_pos(d).div_euclid(2)
            } else if strict {
                return Err(Error::NotPositiveDefinite {
                    pivot_index: i,
                    pivot_value: d,
                });
            } else {
                fallback_exp
            };
        }

        // Form lower triangle of C = D A D with exact power-of-two scaling (zero mantissa loss).
        let mut diagonal = true;
        let mut c_base = Mat::<f64>::try_zeros(n, n)?;
        for j in 0..n {
            let ej = diag_exps[j];
            for i in j..n {
                let (value, adjust) = entry(i, j);
                let shift = diag_exps[i] + ej + adjust;
                let scaled = scale_by_pow2_exp(value, shift);
                if !scaled.is_finite() {
                    return Err(Error::NotPositiveDefinite {
                        pivot_index: i,
                        pivot_value: scaled,
                    });
                }
                if scaling_lost_bits(value, scaled, shift) {
                    return Err(Error::NumericalInstability {
                        detail: "Cholesky equilibration would discard input bits".to_owned(),
                    });
                }
                diagonal &= i == j || scaled == 0.;
                c_base[(i, j)] = scaled;
            }
        }

        match Cholesky::factor_with_par(c_base.as_ref(), par) {
            Ok(chol_c) => Ok(Self {
                limits: if diagonal {
                    SolveRange::diagonal(a)?
                } else {
                    SolveRange::new(chol_c.lower_factor())?
                },
                chol_c,
                diag_exps,
                applied_jitter: 0.0,
            }),
            Err(first_err) => {
                let CholeskyJitterPolicy::AdaptiveRelative {
                    initial_jitter,
                    growth,
                    max_retries,
                } = policy
                else {
                    return Err(first_err);
                };

                let mut jitter = initial_jitter;
                let mut c_try = Mat::<f64>::try_zeros(n, n)?;
                let mut ws = Workspace::new();
                for _attempt in 0..max_retries {
                    if !jitter.is_finite() {
                        break;
                    }
                    for j in 0..n {
                        for i in j..n {
                            c_try[(i, j)] = c_base[(i, j)] + if i == j { jitter } else { 0.0 };
                        }
                    }
                    if Cholesky::factor_in_place(c_try.as_mut(), par, &mut ws).is_ok() {
                        return Ok(Self {
                            limits: SolveRange::new(c_try.as_ref())?,
                            chol_c: Cholesky { l: c_try },
                            diag_exps,
                            applied_jitter: jitter,
                        });
                    }
                    jitter *= growth;
                }
                Err(first_err)
            }
        }
    }

    /// Matrix dimension $n$.
    #[inline]
    #[must_use]
    pub const fn dim(&self) -> usize {
        self.chol_c.dim()
    }

    /// Relative diagonal jitter applied to the equilibrated matrix $C$ (`0.0` if no jitter was
    /// required).
    #[inline]
    #[must_use]
    pub const fn applied_jitter(&self) -> f64 {
        self.applied_jitter
    }

    /// Exact power-of-two diagonal scaling exponents `e_i` such that $C = D A D$ with
    /// $D = \operatorname{diag}(2^{e_i})$.
    #[inline]
    #[must_use]
    pub fn diag_exponents(&self) -> &[i32] {
        &self.diag_exps
    }

    /// Reference to the underlying Cholesky factorization of the equilibrated matrix $C = D A D$.
    #[inline]
    #[must_use]
    pub const fn equilibrated_factor(&self) -> &Cholesky {
        &self.chol_c
    }

    /// Reconstruct the unscaled lower-triangular Cholesky factor $L_A = D^{-1} L_C$ satisfying
    /// $L_A L_A^\top = A$ (or $A + \text{jitter} \cdot D^{-2}$ if jitter was applied).
    ///
    /// # Errors
    ///
    /// Returns [`Error::AllocationFailed`] on allocation failure or
    /// [`Error::NumericalInstability`] if unscaling overflows or a diagonal
    /// entry rounds to zero.
    pub fn lower_factor(&self) -> Result<Mat<f64>> {
        let n = self.dim();
        let lc = self.chol_c.lower_factor();
        let mut out = Mat::<f64>::try_zeros(n, n)?;
        for j in 0..n {
            for i in j..n {
                let val = scale_by_pow2_exp(lc[(i, j)], -self.diag_exps[i]);
                if !val.is_finite() || (i == j && val <= 0.0) {
                    return Err(Error::NumericalInstability {
                        detail: format!(
                            "EquilibratedCholesky::lower_factor entry ({i}, {j}) overflowed or underflowed to non-positive"
                        ),
                    });
                }
                out[(i, j)] = val;
            }
        }
        Ok(out)
    }

    fn solver(&self) -> Solve<'_> {
        Solve {
            factor: self.chol_c.lower_factor(),
            rows: &self.diag_exps,
            cols: &self.diag_exps,
            perm: None,
            limits: &self.limits,
        }
    }

    /// Solve $A x = b$ for a single RHS column vector across extreme scales (`1e-308..1e308`).
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`] if `b.len() != self.dim()`,
    /// [`Error::NonFiniteInput`] if `b` has non-finite entries, or
    /// [`Error::AllocationFailed`] / [`Error::NumericalInstability`] on allocation
    /// or range failure.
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
    /// Returns [`Error::DimensionMismatch`] if lengths mismatch, [`Error::NonFiniteInput`] if `b`
    /// has non-finite entries, or [`Error::NumericalInstability`] if the solution overflows
    /// or the entire nonzero solution underflows.
    pub fn solve_into(&self, b: ColRef<'_, f64>, mut out: ColMut<'_, f64>) -> Result<()> {
        let n = self.dim();
        check_dim_eq("EquilibratedCholesky::solve_into rhs length", n, b.len())?;
        check_dim_eq("EquilibratedCholesky::solve_into out length", n, out.len())?;
        validate_finite_slice_named("b", b.as_slice())?;
        self.solver().column(|i| b[i], out.as_mut_slice())
    }

    /// Solve $A X = B$ for multiple RHS columns across extreme scales.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`] if `b.nrows() != self.dim()`,
    /// [`Error::NonFiniteInput`] if `b` has non-finite entries, or
    /// [`Error::AllocationFailed`] / [`Error::NumericalInstability`] on allocation
    /// or range failure.
    pub fn solve_mat(&self, b: MatRef<'_, f64>) -> Result<Mat<f64>> {
        let n = self.dim();
        check_dim_eq("EquilibratedCholesky::solve_mat rhs rows", n, b.nrows())?;
        let mut out = Mat::<f64>::try_zeros(n, b.ncols())?;
        let par = auto_gemm_par(n, b.ncols(), n);
        with_tls_workspace(|ws| self.solve_mat_into(b, out.as_mut(), par, ws))?;
        Ok(out)
    }

    /// Solve $A X = B$ into `out` using a reusable [`Workspace`] (`0` heap allocations after
    /// warm-up).
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`] on incompatible shapes, [`Error::NonFiniteInput`] if
    /// `b` has non-finite entries, or [`Error::AllocationFailed`] /
    /// [`Error::NumericalInstability`] on workspace, scaling or range failure.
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
        check_dim_eq(
            "EquilibratedCholesky::solve_mat_into rhs rows",
            n,
            b.nrows(),
        )?;
        check_dim_eq(
            "EquilibratedCholesky::solve_mat_into out rows",
            n,
            out.nrows(),
        )?;
        check_dim_eq(
            "EquilibratedCholesky::solve_mat_into out cols",
            nrhs,
            out.ncols(),
        )?;
        validate_finite_mat_named("b", b)?;
        if nrhs == 0 {
            return Ok(());
        }

        self.solver().matrix(b, out, par, ws)
    }

    /// Solve the unscaled lower-triangular system $L x = b$ ($L = D^{-1} L_C$) via $L_C x = D b$
    /// without materializing $L$.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`], [`Error::NonFiniteInput`],
    /// [`Error::AllocationFailed`], or [`Error::NumericalInstability`].
    pub fn solve_lower(&self, b: ColRef<'_, f64>) -> Result<Col<f64>> {
        self.solver().tri_vec_alloc(TriSolveKind::Lower, b)
    }

    /// Solve the unscaled lower-triangular system $L x = b$ ($L = D^{-1} L_C$) into `out` with
    /// zero heap allocations and without materializing $L$. Errors leave `out` unchanged.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`], [`Error::NonFiniteInput`], or
    /// [`Error::NumericalInstability`].
    pub fn solve_lower_into(&self, b: ColRef<'_, f64>, out: ColMut<'_, f64>) -> Result<()> {
        self.solver().tri_column_into(TriSolveKind::Lower, b, out)
    }

    /// Solve the unscaled lower-triangular matrix system $L X = B$ ($L = D^{-1} L_C$) via
    /// $L_C X = D B$ without materializing $L$.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`], [`Error::NonFiniteInput`],
    /// [`Error::AllocationFailed`], or [`Error::NumericalInstability`].
    pub fn solve_lower_mat(&self, b: MatRef<'_, f64>) -> Result<Mat<f64>> {
        self.solver().tri_mat_alloc(TriSolveKind::Lower, b)
    }

    /// Solve the unscaled lower-triangular matrix system $L X = B$ ($L = D^{-1} L_C$) into `out`
    /// using a reusable [`Workspace`] (`0` heap allocations after warm-up) without materializing
    /// $L$.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`], [`Error::NonFiniteInput`],
    /// [`Error::AllocationFailed`], or [`Error::NumericalInstability`].
    pub fn solve_lower_mat_into<'exec>(
        &self,
        b: MatRef<'_, f64>,
        out: MatMut<'_, f64>,
        par: impl Into<Execution<'exec>>,
        ws: &mut Workspace,
    ) -> Result<()> {
        self.solver()
            .tri_matrix_into(TriSolveKind::Lower, b, out, par.into(), ws)
    }

    /// Solve the unscaled transposed lower-triangular system $L^\top x = b$ ($L = D^{-1} L_C$)
    /// via $L_C^\top y = b, \; x = D y$ without materializing $L$.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`], [`Error::NonFiniteInput`],
    /// [`Error::AllocationFailed`], or [`Error::NumericalInstability`].
    pub fn solve_upper_t(&self, b: ColRef<'_, f64>) -> Result<Col<f64>> {
        self.solver().tri_vec_alloc(TriSolveKind::UpperT, b)
    }

    /// Solve the unscaled transposed lower-triangular system $L^\top x = b$ ($L = D^{-1} L_C$)
    /// into `out` with zero heap allocations and without materializing $L$. Errors leave `out`
    /// unchanged.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`], [`Error::NonFiniteInput`], or
    /// [`Error::NumericalInstability`].
    pub fn solve_upper_t_into(&self, b: ColRef<'_, f64>, out: ColMut<'_, f64>) -> Result<()> {
        self.solver().tri_column_into(TriSolveKind::UpperT, b, out)
    }

    /// Solve the unscaled transposed lower-triangular matrix system $L^\top X = B$
    /// ($L = D^{-1} L_C$) via $L_C^\top Y = B, \; X = D Y$ without materializing $L$.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`], [`Error::NonFiniteInput`],
    /// [`Error::AllocationFailed`], or [`Error::NumericalInstability`].
    pub fn solve_upper_t_mat(&self, b: MatRef<'_, f64>) -> Result<Mat<f64>> {
        self.solver().tri_mat_alloc(TriSolveKind::UpperT, b)
    }

    /// Solve the unscaled transposed lower-triangular matrix system $L^\top X = B$
    /// ($L = D^{-1} L_C$) into `out` using a reusable [`Workspace`] (`0` heap allocations after
    /// warm-up) without materializing $L$.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`], [`Error::NonFiniteInput`],
    /// [`Error::AllocationFailed`], or [`Error::NumericalInstability`].
    pub fn solve_upper_t_mat_into<'exec>(
        &self,
        b: MatRef<'_, f64>,
        out: MatMut<'_, f64>,
        par: impl Into<Execution<'exec>>,
        ws: &mut Workspace,
    ) -> Result<()> {
        self.solver()
            .tri_matrix_into(TriSolveKind::UpperT, b, out, par.into(), ws)
    }

    /// Exact exponent-compensated log-determinant
    /// $\ln |A| = \ln |C| - 2 (\ln 2) \sum_{i=0}^{n-1} e_i$.
    #[must_use]
    pub fn log_det(&self) -> f64 {
        let lc = self.chol_c.lower_factor();
        let mut acc = ExactAccumulator::new();
        let mut exp_sum: i64 = 0;
        for (i, &ei) in self.diag_exps.iter().enumerate() {
            acc.add(lc[(i, i)].ln());
            exp_sum += i64::from(ei);
        }
        let (hi, lo) = two_prod(-(exp_sum as f64), core::f64::consts::LN_2);
        acc.add(hi);
        acc.add(lo);
        2.0 * acc.finalize()
    }

    /// Compute the bitwise-symmetric inverse $A^{-1} = D C^{-1} D$.
    ///
    /// Guarantees `inv[(i, j)].to_bits() == inv[(j, i)].to_bits()` for all `(i, j)`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::AllocationFailed`] on allocation failure or
    /// [`Error::NumericalInstability`] on overflow, loss of an entire inverse column,
    /// or a nonpositive inverse diagonal.
    pub fn inverse(&self) -> Result<Mat<f64>> {
        self.solver().inverse()
    }
}

#[cfg(test)]
mod tests {
    use linearspan_blas::{gemm, gemv};
    use linearspan_core::{Col, Error, Mat, MatMut, MatRef, Par, Workspace, frobenius_norm};

    use super::{
        CHOL_NB, CHOL_SMALL_THRESHOLD, Cholesky, CholeskyJitterPolicy, EquilibratedCholesky,
        cholesky_unblocked_in_place,
    };

    fn make_spd(n: usize) -> Mat<f64> {
        let b = Mat::from_fn(n, n, |i, j| {
            let x = ((i * 7 + j * 13 + 3) % 29) as f64 - 14.0;
            x * 0.04
        });
        let mut a = gemm(b.as_ref(), b.as_ref().transpose(), Par::Seq).unwrap();
        for i in 0..n {
            a[(i, i)] += (n as f64) * 0.25 + 1.5;
        }
        a
    }

    #[test]
    fn cholesky_blocked_matches_unblocked_and_recovers_solution_inverse_and_logdet() {
        // Test across small unblocked (n = 1, 7, 32) and multi-block (n = 33, 65, 96).
        for &n in &[
            1_usize,
            7,
            CHOL_SMALL_THRESHOLD,
            CHOL_SMALL_THRESHOLD + 1,
            65,
            96,
        ] {
            let a = make_spd(n);
            let chol = Cholesky::factor_with_par(a.as_ref(), Par::Seq).unwrap();
            let l = chol.lower_factor();

            // Strict upper triangle must be exact zero.
            for j in 1..n {
                for i in 0..j {
                    assert_eq!(l[(i, j)], 0.0);
                }
            }

            // Verify ||L L^T - A||_F / ||A||_F <= 1e-13.
            let recon = gemm(l, l.transpose(), Par::Seq).unwrap();
            let diff = Mat::from_fn(n, n, |i, j| recon[(i, j)] - a[(i, j)]);
            let rel_err =
                frobenius_norm(diff.as_ref()).unwrap() / frobenius_norm(a.as_ref()).unwrap();
            assert!(rel_err <= 1e-13, "n={n}: rel_err={rel_err:.3e}");

            // Direct comparison against pure unblocked Cholesky on blocked sizes (n > 32).
            if n > CHOL_SMALL_THRESHOLD {
                let mut unblk = a.clone();
                cholesky_unblocked_in_place(unblk.as_mut(), 0).unwrap();
                let mut max_diff = 0.0_f64;
                for j in 0..n {
                    for i in j..n {
                        max_diff = max_diff.max((l[(i, j)] - unblk[(i, j)]).abs());
                    }
                }
                assert!(
                    max_diff <= 1e-13 * frobenius_norm(a.as_ref()).unwrap().sqrt(),
                    "n={n}: blocked vs unblocked max_diff={max_diff:.3e}"
                );
            }

            // Single-RHS and multi-RHS solves.
            let x_true = Col::from_fn(n, |i| ((i as f64) * 0.37).sin() - 0.25);
            let b = gemv(a.as_ref(), x_true.as_slice()).unwrap();
            let x_sol = chol.solve(b.as_ref()).unwrap();
            let max_x_err = x_true
                .iter()
                .zip(x_sol.iter())
                .map(|(&t, &s)| (t - s).abs())
                .fold(0.0_f64, f64::max);
            assert!(max_x_err <= 1e-12, "n={n}: max_x_err={max_x_err:.3e}");

            // Lower and upper-transpose triangular solves compose to full solve.
            let y_low = chol.solve_lower(b.as_ref()).unwrap();
            let x_comp = chol.solve_upper_t(y_low.as_ref()).unwrap();
            for i in 0..n {
                assert!((x_comp[i] - x_sol[i]).abs() <= 1e-14);
            }

            let rhs_mat = Mat::from_fn(n, 3, |i, j| ((i + 1) as f64 * 0.2) - (j as f64) * 0.5);
            let x_mat = chol.solve_mat(rhs_mat.as_ref()).unwrap();
            let y_mat = chol.solve_lower_mat(rhs_mat.as_ref()).unwrap();
            let x_mat2 = chol.solve_upper_t_mat(y_mat.as_ref()).unwrap();
            for j in 0..3 {
                for i in 0..n {
                    assert!((x_mat[(i, j)] - x_mat2[(i, j)]).abs() <= 1e-13);
                }
            }

            // Bitwise-symmetric inverse & residual ||A * A^-1 - I||_F <= 1e-12.
            let inv = chol.inverse().unwrap();
            for j in 0..n {
                for i in 0..n {
                    assert_eq!(inv[(i, j)].to_bits(), inv[(j, i)].to_bits());
                }
            }
            let prod = gemm(a.as_ref(), inv.as_ref(), Par::Seq).unwrap();
            let id_err = Mat::from_fn(n, n, |i, j| prod[(i, j)] - if i == j { 1.0 } else { 0.0 });
            assert!(
                frobenius_norm(id_err.as_ref()).unwrap() <= 1e-12 * (n as f64),
                "n={n}: inverse residual too large"
            );

            // Log-determinant finiteness & monotonicity check on diagonal.
            let ld = chol.log_det();
            assert!(ld.is_finite());
        }
    }

    #[test]
    fn owned_initialization_requires_disjoint_input_spans() {
        let n = 1usize << (usize::BITS / 2 - 2);
        let broadcast = MatRef::from_strided_slice(&[f64::NAN], n, n, 0, 0).unwrap();
        assert!(!super::disjoint_square_spans(broadcast));

        let data = [0.; 64];
        // Strides (3, 6) cover 28 slots for 16 entries, but (2, 0)
        // and (0, 1) alias. A length check alone is insufficient.
        for (rs, cs) in [(0, 8), (1, 1), (3, 6), (6, 3)] {
            let a = MatRef::from_strided_slice(&data, 4, 4, rs, cs).unwrap();
            assert!(!super::disjoint_square_spans(a));
        }
        for (rs, cs) in [(1, 4), (7, 1), (2, 7), (9, 2)] {
            let a = MatRef::from_strided_slice(&data, 4, 4, rs, cs).unwrap();
            assert!(super::disjoint_square_spans(a));
        }
    }

    #[test]
    fn cholesky_reads_strictly_lower_triangle_and_works_across_layouts() {
        let n = CHOL_NB + 17;
        let a_cm = make_spd(n);
        let mut a_poisoned_upper_cm = a_cm.clone();
        let mut a_poisoned_upper_rm = a_cm.to_row_major();
        for j in 1..n {
            for i in 0..j {
                a_poisoned_upper_cm[(i, j)] = f64::NAN;
                a_poisoned_upper_rm[(i, j)] = f64::INFINITY;
            }
        }

        let chol_ref = Cholesky::factor_with_par(a_cm.as_ref(), Par::Seq).unwrap();
        let chol_cm = Cholesky::factor_with_par(a_poisoned_upper_cm.as_ref(), Par::Seq).unwrap();
        let chol_rm = Cholesky::factor_with_par(a_poisoned_upper_rm.as_ref(), Par::Seq).unwrap();

        let mut ws = Workspace::new();
        Cholesky::factor_in_place(a_poisoned_upper_rm.as_mut(), Par::Seq, &mut ws).unwrap();

        for j in 0..n {
            for i in 0..n {
                assert!(
                    (chol_ref.lower_factor()[(i, j)] - chol_cm.lower_factor()[(i, j)]).abs()
                        <= 1e-14
                );
                assert!(
                    (chol_ref.lower_factor()[(i, j)] - chol_rm.lower_factor()[(i, j)]).abs()
                        <= 1e-13
                );
                assert!(
                    (chol_ref.lower_factor()[(i, j)] - a_poisoned_upper_rm[(i, j)]).abs() <= 1e-13
                );
            }
        }
    }

    #[test]
    fn panel_fma_order_matches_scalar_strides_and_preserves_padding() {
        for n in [
            3,
            7,
            8,
            15,
            16,
            17,
            31,
            32,
            CHOL_NB + 1,
            CHOL_NB + 3,
            CHOL_NB + 15,
            CHOL_NB + 16,
            CHOL_NB * 2 + 5,
        ] {
            let a = make_spd(n);
            let expected = Cholesky::factor_with_par(a.as_ref(), Par::Seq).unwrap();
            // Unit row stride with padding exercises split columns. A non-unit
            // row stride selects the independent scalar reference on small panels.
            for stride in [1, 2] {
                let ld = stride * n + 3;
                let sentinel = f64::from_bits(f64::NAN.to_bits() | 123);
                let mut buf = vec![sentinel; ld * n + 1];
                for j in 0..n {
                    for i in j..n {
                        buf[1 + j * ld + i * stride] = a[(i, j)];
                    }
                }
                let view = MatMut::from_strided_slice_mut(&mut buf[1..], n, n, stride, ld).unwrap();
                let mut ws = Workspace::new();
                Cholesky::factor_in_place(view, Par::Threads(4), &mut ws).unwrap();
                if n <= CHOL_SMALL_THRESHOLD {
                    assert_eq!(ws.capacity_bytes(), 0);
                }
                assert_eq!(buf[0].to_bits(), sentinel.to_bits());
                for (j, col) in buf[1..].chunks_exact(ld).enumerate() {
                    for (pos, &val) in col.iter().enumerate() {
                        let i = pos / stride;
                        if i >= n || pos % stride != 0 {
                            assert_eq!(val.to_bits(), sentinel.to_bits());
                        } else {
                            let want = expected.lower_factor()[(i, j)];
                            if stride == 1 || n <= CHOL_SMALL_THRESHOLD || i < j {
                                assert_eq!(val.to_bits(), want.to_bits(), "n={n} ({i},{j})");
                            } else {
                                assert!((val - want).abs() <= 1e-13);
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn panel_preserves_single_fma_cancellation_and_extreme_positive_pivots() {
        // v^2 rounds down. A separate multiplication and subtraction would
        // silently erase this nonzero off-diagonal entry.
        let v = 1.0 + 2.0_f64.powi(-27);
        let rounded = v * v;
        for j in [1, 2, 4, 7] {
            let mut a = Mat::<f64>::identity(j + 2, j + 2);
            a[(j, 0)] = v;
            a[(j + 1, 0)] = v;
            a[(j, j)] = 3.0;
            a[(j + 1, j)] = rounded;
            a[(j + 1, j + 1)] = 4.0;
            let chol = Cholesky::factor(a.as_ref()).unwrap();
            let expected = (-v).mul_add(v, rounded) / (3.0 - rounded).sqrt();
            assert_ne!(expected, 0.0);
            assert_eq!(
                chol.lower_factor()[(j + 1, j)].to_bits(),
                expected.to_bits()
            );
        }

        let mut a = Mat::<f64>::identity(4, 4);
        a[(2, 2)] = f64::from_bits(1);
        a[(3, 3)] = f64::MAX;
        let chol = Cholesky::factor(a.as_ref()).unwrap();
        for i in [2, 3] {
            assert_eq!(chol.lower_factor()[(i, i)], a[(i, i)].sqrt());
        }
    }

    #[test]
    fn panel_errors_keep_global_indices_and_validate_before_writing() {
        let n = CHOL_NB + 5;
        let mut a = Mat::<f64>::identity(n, n);
        a[(0, 1)] = f64::NAN;
        a[(n - 1, 1)] = f64::INFINITY;
        a[(2, 2)] = f64::NEG_INFINITY;
        let before = a.clone();
        let mut ws = Workspace::new();
        let err = Cholesky::factor_in_place(a.as_mut(), Par::Seq, &mut ws).unwrap_err();
        assert_eq!(
            err,
            Error::NonFiniteInput {
                name: "a".to_owned(),
                index: 2 * n - 1
            }
        );
        for j in 0..n {
            for i in 0..n {
                assert_eq!(a[(i, j)].to_bits(), before[(i, j)].to_bits());
            }
        }

        let mut a = Mat::<f64>::identity(n, n);
        a[(n - 1, 0)] = 1.0;
        assert_eq!(
            Cholesky::factor(a.as_ref()).unwrap_err(),
            Error::NotPositiveDefinite {
                pivot_index: n - 1,
                pivot_value: 0.0,
            }
        );
        a[(0, 0)] = f64::from_bits(1);
        a[(n - 1, 0)] = f64::MAX;
        assert!(matches!(
            Cholesky::factor(a.as_ref()),
            Err(Error::NumericalInstability { .. })
        ));

        let huge = MatRef::from_strided_slice(&[1.0], usize::MAX, usize::MAX, 0, 0).unwrap();
        assert!(matches!(
            Cholesky::factor_with_par(huge, Par::Seq),
            Err(Error::InvalidInput { .. })
        ));
    }

    #[test]
    fn cholesky_rejects_non_spd_and_non_finite_lower_triangle() {
        let indefinite = Mat::from_row_major_slice(&[2.0, 3.0, 3.0, 1.0], 2, 2).unwrap();
        assert!(matches!(
            Cholesky::factor(indefinite.as_ref()),
            Err(Error::NotPositiveDefinite { pivot_index: 1, .. })
        ));

        let mut bad_lower = make_spd(4);
        bad_lower[(3, 1)] = f64::NAN;
        assert_eq!(
            Cholesky::factor(bad_lower.as_ref()).unwrap_err(),
            Error::NonFiniteInput {
                name: "a".to_owned(),
                index: 4 + 3,
            }
        );

        let empty = MatRef::<f64>::from_col_major_slice(&[], 0, 0).unwrap();
        assert!(matches!(
            Cholesky::factor(empty),
            Err(Error::InvalidInput { .. })
        ));
    }

    #[test]
    fn equilibrated_cholesky_handles_extreme_1e_pm_300_and_jitter_policy() {
        // 1. Uniform extreme scales: 1e-300 and 1e300.
        for &scale in &[1e-300_f64, 1e300_f64] {
            let a = Mat::from_row_major_slice(
                &[4.0 * scale, 1.0 * scale, 1.0 * scale, 3.0 * scale],
                2,
                2,
            )
            .unwrap();
            let eq = EquilibratedCholesky::factor(a.as_ref()).unwrap();
            let x_true = Col::from_slice(&[1.5, -2.25]);
            let b = Col::from_slice(&[(4.0 * 1.5 - 2.25) * scale, (1.5 - 3.0 * 2.25) * scale]);
            let x = eq.solve(b.as_ref()).unwrap();
            assert!((x[0] - x_true[0]).abs() <= 1e-14);
            assert!((x[1] - x_true[1]).abs() <= 1e-14);

            // Exact det(A) = 11 * scale^2 => ln det(A) = ln(11) + 2 * ln(scale).
            let expected_ld = 11.0_f64.ln() + 2.0 * scale.ln();
            assert!((eq.log_det() - expected_ld).abs() <= 1e-11);

            let inv = eq.inverse().unwrap();
            assert_eq!(inv[(0, 1)].to_bits(), inv[(1, 0)].to_bits());
            assert!(((inv[(0, 0)] * scale) - 3.0 / 11.0).abs() <= 1e-14);
            assert!(((inv[(0, 1)] * scale) + 1.0 / 11.0).abs() <= 1e-14);
            assert!(((inv[(1, 1)] * scale) - 4.0 / 11.0).abs() <= 1e-14);
        }

        // 2. Wildly mixed diagonal scales (600 orders of magnitude within one matrix!):
        // A = D^-1 C D^-1 with D^-1 = diag(1e-150, 1e150), C = [[4, 1], [1, 3]].
        // So A = [[4e-300, 1.0], [1.0, 3e300]].
        let a_mixed = Mat::from_row_major_slice(&[4e-300, 1.0, 1.0, 3e300], 2, 2).unwrap();
        let eq_mixed = EquilibratedCholesky::factor(a_mixed.as_ref()).unwrap();
        let b_mixed = Col::from_slice(&[5e-150, 4e150]); // x_true = [1e150, 1e-150]
        let x_mixed = eq_mixed.solve(b_mixed.as_ref()).unwrap();
        assert!((x_mixed[0] / 1e150 - 1.0).abs() <= 1e-14);
        assert!((x_mixed[1] / 1e-150 - 1.0).abs() <= 1e-14);
        assert!((eq_mixed.log_det() - 11.0_f64.ln()).abs() <= 1e-12);

        // 3. AdaptiveRelative jitter recovers rank-deficient PSD matrix while Strict rejects it.
        let semi_def = Mat::from_row_major_slice(&[1.0, 1.0, 1.0, 1.0], 2, 2).unwrap();
        assert!(matches!(
            EquilibratedCholesky::factor(semi_def.as_ref()),
            Err(Error::NotPositiveDefinite { .. })
        ));
        let stabilized = EquilibratedCholesky::factor_with_policy(
            semi_def.as_ref(),
            CholeskyJitterPolicy::default_adaptive(),
        )
        .unwrap();
        assert!(stabilized.applied_jitter() > 0.0);
        let inv_s = stabilized.inverse().unwrap();
        assert_eq!(inv_s[(0, 1)].to_bits(), inv_s[(1, 0)].to_bits());

        // 4. Multi-RHS with > 400-bit per-column disparity exercises per-column shift path.
        let a_unit = Mat::from_row_major_slice(&[4.0, 1.0, 1.0, 3.0], 2, 2).unwrap();
        let eq_unit = EquilibratedCholesky::factor(a_unit.as_ref()).unwrap();
        let b_disp = Mat::from_row_major_slice(
            &[
                5.0e-250, 5.0e250, //
                4.0e-250, 4.0e250,
            ],
            2,
            2,
        )
        .unwrap();
        let x_disp = eq_unit.solve_mat(b_disp.as_ref()).unwrap();
        assert!((x_disp[(0, 0)] / 1e-250 - 1.0).abs() <= 1e-13);
        assert!((x_disp[(1, 0)] / 1e-250 - 1.0).abs() <= 1e-13);
        assert!((x_disp[(0, 1)] / 1e250 - 1.0).abs() <= 1e-13);
        assert!((x_disp[(1, 1)] / 1e250 - 1.0).abs() <= 1e-13);

        // 5. Extreme-exponent centered RHS shift & fail-closed unrepresentable underflow regressions.
        let p512 = 2.0_f64.powi(512);
        let a_diag512 = Mat::from_row_major_slice(&[p512, 0.0, 0.0, 1.0], 2, 2).unwrap();
        let eq_d512 = EquilibratedCholesky::factor(a_diag512.as_ref()).unwrap();
        let v_sr = 0.5 + 11.0 * 2.0_f64.powi(-53);
        let b_d512 = Col::from_slice(&[v_sr, p512]);
        let x_d512 = eq_d512.solve(b_d512.as_ref()).unwrap();
        assert_eq!(x_d512[0], v_sr * 2.0_f64.powi(-512));
        assert_eq!(x_d512[1], p512);

        let p1020 = 2.0_f64.powi(1020);
        let a_1020 = Mat::from_row_major_slice(&[p1020, 0.0, 0.0, p1020], 2, 2).unwrap();
        let eq_1020 = EquilibratedCholesky::factor(a_1020.as_ref()).unwrap();
        let b_1020 = Col::from_slice(&[2.0_f64.powi(960), p1020]);
        let x_1020 = eq_1020.solve(b_1020.as_ref()).unwrap();
        assert_eq!(x_1020[0], 2.0_f64.powi(-60));
        assert_eq!(x_1020[1], 1.0);

        // Unrepresentable underflow (true x = [1e-600, -1e-600]) must fail closed, while partial
        // underflow alongside a nonzero component ([1e-600 -> 0, 1.0]) must succeed.
        let a_huge = Mat::from_row_major_slice(&[1e300, 0.0, 0.0, 1e300], 2, 2).unwrap();
        let eq_huge = EquilibratedCholesky::factor(a_huge.as_ref()).unwrap();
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
    fn small_cholesky_1_to_33_layouts_fail_closed_and_fused_solve_parity() {
        let mut ws = Workspace::new();
        let orders: Vec<usize> = if cfg!(miri) {
            vec![1, 4, 7, 8, 15, 16, 17, 20]
        } else {
            (1..=33).collect()
        };
        for n in orders {
            let a = make_spd(n);
            let mut a_cm = a.clone();
            let mut a_rm = a.to_row_major();
            for j in 1..n {
                for i in 0..j {
                    a_cm[(i, j)] = f64::NAN;
                    a_rm[(i, j)] = f64::INFINITY;
                }
            }
            let chol = Cholesky::factor_with_par(a_cm.as_ref(), Par::Seq).unwrap();
            Cholesky::factor_in_place(a_cm.as_mut(), Par::Seq, &mut ws).unwrap();
            Cholesky::factor_in_place(a_rm.as_mut(), Par::Seq, &mut ws).unwrap();
            if n <= CHOL_SMALL_THRESHOLD {
                assert_eq!(ws.capacity_bytes(), 0);
            }
            for j in 0..n {
                for i in 0..n {
                    assert_eq!(
                        a_cm[(i, j)].to_bits(),
                        chol.lower_factor()[(i, j)].to_bits(),
                        "cm n={n} ({i},{j})"
                    );
                    assert_eq!(
                        a_rm[(i, j)].to_bits(),
                        chol.lower_factor()[(i, j)].to_bits(),
                        "rm n={n} ({i},{j})"
                    );
                }
            }

            let b = Col::from_fn(n, |i| {
                if i % 5 == 0 {
                    -0.0
                } else {
                    ((i * 7 + 3) % 17) as f64 * 0.25 - 2.0
                }
            });
            let x_owned = chol.solve(b.as_ref()).unwrap();
            let mut x_cm = Col::zeros(n);
            let mut x_rm = Col::zeros(n);
            Cholesky::solve_with_factor_into(a_cm.as_ref(), b.as_ref(), x_cm.as_mut()).unwrap();
            Cholesky::solve_with_factor_into(a_rm.as_ref(), b.as_ref(), x_rm.as_mut()).unwrap();
            let y_low = chol.solve_lower(b.as_ref()).unwrap();
            let x_split = chol.solve_upper_t(y_low.as_ref()).unwrap();
            for i in 0..n {
                assert_eq!(x_cm[i].to_bits(), x_owned[i].to_bits());
                assert_eq!(x_split[i].to_bits(), x_owned[i].to_bits());
                assert!((x_rm[i] - x_owned[i]).abs() <= 1e-13 * x_owned[i].abs().max(1.0));
            }
        }

        // Row-major small `factor_in_place` must leave input untouched on NaN or non-SPD!
        for n in [4_usize, 20] {
            let mut bad_nan = make_spd(n).to_row_major();
            bad_nan[(n - 1, 1)] = f64::NAN;
            let saved = bad_nan.clone();
            assert_eq!(
                Cholesky::factor_in_place(bad_nan.as_mut(), Par::Seq, &mut ws),
                Err(Error::NonFiniteInput {
                    name: "a".to_owned(),
                    index: n + (n - 1),
                })
            );
            for j in 0..n {
                for i in 0..n {
                    assert_eq!(bad_nan[(i, j)].to_bits(), saved[(i, j)].to_bits());
                }
            }

            let mut bad_spd = make_spd(n).to_row_major();
            bad_spd[(n - 1, n - 1)] = -1.0;
            let saved_spd = bad_spd.clone();
            assert!(matches!(
                Cholesky::factor_in_place(bad_spd.as_mut(), Par::Seq, &mut ws),
                Err(Error::NotPositiveDefinite { .. })
            ));
            for j in 0..n {
                for i in 0..n {
                    assert_eq!(bad_spd[(i, j)].to_bits(), saved_spd[(i, j)].to_bits());
                }
            }
        }

        // Singular factor in `solve_with_factor_into` must leave `out` untouched!
        let mut sing = Mat::identity(8, 8);
        sing[(5, 5)] = 0.0;
        let b = Col::from_fn(8, |i| (i + 1) as f64);
        let mut out = Col::from_fn(8, |i| 100.0 + i as f64);
        let saved_out = out.clone();
        assert!(matches!(
            Cholesky::solve_with_factor_into(sing.as_ref(), b.as_ref(), out.as_mut()),
            Err(Error::SingularMatrix { .. })
        ));
        assert_eq!(out.as_slice(), saved_out.as_slice());
    }
}
