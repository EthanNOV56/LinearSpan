//! Unpivoted blocked compact-WY Householder QR factorization ([`UnpivotedQr`]) with arbitrary
//! `Q` column-range extraction (`dgeqrf` / `dorgqr` / `dormqr`).

use core::ops::Range;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

use linearspan_blas::{
    apply_block_householder_left_in_place, apply_block_householder_transpose_left_in_place,
    blas2::gemv_panel_into, block_householder_workspace_bytes, build_block_householder_t, ger_into,
    householder_reflector, transpose_tile_col_to_row,
};
use linearspan_core::{
    Error, Execution, Mat, MatMut, MatRef, Par, Result, Workspace, auto_factor_par, auto_gemm_par,
    execute_chunks, validate_finite_mat_named,
};

use super::{QR_NB, apply_householder_to_slice};
use crate::reuse::{resize, resize_mat};
use crate::{ilog2_floor_pos, pow2_f64, scale_by_pow2_exp};

/// Safe exponent window `(2^-900, 2^900)` within which compact-WY `Q` / `Q^T` application runs
/// directly as a single multi-column BLAS-3 sweep without per-column power-of-two rescaling.
const APPLY_FAST_LO: f64 = pow2_f64(-900);
const APPLY_FAST_HI: f64 = pow2_f64(900);

/// Stack staging capacity (in `f64` elements) for extreme-scale column `Q` / `Q^T` application.
pub(super) const APPLY_STACK_ROWS: usize = 64;

/// Compute a power-of-two exponent shift for a column whose nonzero binary exponents span
/// `[min_exp, max_exp]`:
///
/// - Returns `0` when `[min_exp, max_exp]` already sits inside `[-400, 400]`.
/// - Always enforces `max_exp + shift <= 985` (`>= 38` bits of summation headroom below
///   `f64::MAX`) so inner products never spuriously overflow to `±Inf`, even when the same column
///   simultaneously contains deep subnormals.
/// - Preserves all mantissa bits losslessly whenever `max_exp - min_exp <= 2007`.
#[inline]
pub(super) fn column_pow2_shift(min_exp: i32, max_exp: i32) -> i32 {
    if min_exp >= -400 && max_exp <= 400 {
        return 0;
    }
    let mid = (i64::from(min_exp) + i64::from(max_exp)) / 2;
    let hi_cap = 985_i64 - i64::from(max_exp);
    let lo_cap = -1005_i64 - i64::from(min_exp);
    let s = if lo_cap <= hi_cap {
        (-mid).clamp(lo_cap, hi_cap)
    } else {
        let lossless = (-1022_i64 - i64::from(min_exp)).min(0);
        if lossless <= hi_cap {
            (-mid).clamp(lossless, hi_cap)
        } else {
            hi_cap
        }
    };
    s.clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32
}

/// Choose compact-WY block width `nb <= min(m, n)` balancing `T`-construction overhead against
/// Level-3 GEMM trailing updates.
#[inline]
fn wy_width(m: usize, n: usize) -> usize {
    let k = m.min(n);
    if k == 0 {
        return 0;
    }
    let cap = if m >= 4_096 && k <= QR_NB {
        8
    } else if k <= 6 * QR_NB {
        QR_NB / 2
    } else {
        QR_NB
    };
    cap.min(k)
}

/// Copy `src` into column-major `dst`, converting row-major inputs via cache-tiled transpose.
#[inline]
pub(super) fn copy_input(src: MatRef<'_, f64>, mut dst: MatMut<'_, f64>) -> Result<()> {
    if src.is_row_major() && !src.is_col_major() {
        transpose_tile_col_to_row(src.transpose(), dst.transpose_mut())
    } else {
        dst.copy_from(src)
    }
}

/// Maximum [`Workspace`] byte budget needed during blocked compact-WY factorization of an
/// `m x n` matrix with panel width `nb`.
fn factor_workspace_bytes(m: usize, n: usize, nb: usize, par: Par) -> Result<usize> {
    let k = m.min(n);
    if k == 0 || nb == 0 {
        return Ok(0);
    }
    let mut max_bytes = 0_usize;
    for b0 in (0..k).step_by(nb) {
        let kb = (k - b0).min(nb);
        let trailing_cols = n - (b0 + kb);
        let bytes = block_householder_workspace_bytes(m - b0, kb, trailing_cols, par)?;
        max_bytes = max_bytes.max(bytes);
    }
    Ok(max_bytes)
}

/// Partition `matrix` columns across workers without altering per-column inner-product reductions.
fn panel_column_jobs<'a>(
    par: Par,
    mut matrix: MatMut<'a, f64>,
    run: impl Fn(MatMut<'a, f64>) -> Result<()> + Sync,
) -> Result<()> {
    const MAX_JOBS: usize = 16;
    let n = matrix.ncols();
    let work = matrix.nrows().saturating_mul(n);
    let workers = if work < 65_536 {
        1
    } else {
        par.partition_budget().min(MAX_JOBS).min(n / 2)
    };
    if workers <= 1 {
        return run(matrix);
    }
    let parts = (workers * 4)
        .min(MAX_JOBS)
        .min(n / 32)
        .min(work / 32_768)
        .max(workers);
    let mut jobs: [Mutex<Option<MatMut<'a, f64>>>; MAX_JOBS] =
        [const { Mutex::new(None) }; MAX_JOBS];
    for (idx, item) in jobs.iter_mut().enumerate().take(parts) {
        let len = n / parts + usize::from(idx < n % parts);
        let (block, rest) = matrix.split_at_col_mut(len)?;
        matrix = rest;
        *item.get_mut().unwrap_or_else(|e| e.into_inner()) = Some(block);
    }
    let err = Mutex::new(Ok(()));
    let cursor = AtomicUsize::new(0);
    execute_chunks(par, workers, 1, |_, _| {
        while let Some(item) = jobs[..parts].get(cursor.fetch_add(1, Ordering::Relaxed)) {
            if let Some(block) = item.lock().unwrap_or_else(|e| e.into_inner()).take()
                && let Err(e) = run(block)
            {
                *err.lock().unwrap_or_else(|e| e.into_inner()) = Err(e);
            }
        }
    });
    err.into_inner().unwrap_or_else(|e| e.into_inner())
}

/// Apply `H = I - tau * v * v^T` (`v = [1, v_tail]`) from the left to rows `row_off..` of `right`.
fn update_panel_columns(
    tau: f64,
    v_tail: &[f64],
    right: MatMut<'_, f64>,
    row_off: usize,
    par: Par,
) -> Result<()> {
    panel_column_jobs(par, right, |mut right| {
        const GROUP: usize = 32;
        let tail_len = v_tail.len();
        let mut dots = [0.0_f64; GROUP];
        for c in (0..right.ncols()).step_by(GROUP) {
            let size = GROUP.min(right.ncols() - c);
            let mut group = right
                .reborrow_mut()
                .submatrix_mut(row_off, c, tail_len + 1, size)?;
            let dots_slice = &mut dots[..size];
            if tail_len > 0 {
                gemv_panel_into(
                    0.0,
                    dots_slice,
                    1.0,
                    group.as_ref().submatrix(1, 0, tail_len, size)?.transpose(),
                    v_tail,
                )?;
            } else {
                dots_slice.fill(0.0);
            }
            for (off, co) in dots_slice.iter_mut().enumerate() {
                *co = tau * (group[(0, off)] + *co);
                group[(0, off)] -= *co;
            }
            if tail_len > 0 {
                ger_into(
                    -1.0,
                    v_tail,
                    dots_slice,
                    group.submatrix_mut(1, 0, tail_len, size)?,
                )?;
            }
        }
        Ok(())
    })
}

/// Factor a column-major `rows x kb` (`rows >= kb`) panel in place without column pivoting,
/// preserving exact column order and identity reflectors (`tau == 0.0`) on dependent columns.
pub(super) fn factor_unpivoted_panel(
    mut panel: MatMut<'_, f64>,
    taus: &mut [f64],
    par: Par,
) -> Result<()> {
    let rows = panel.nrows();
    let kb = taus.len();
    if kb == 0 {
        return Ok(());
    }
    let noncontiguous = || Error::InvalidInput {
        detail: "internal UnpivotedQr panel column is not contiguous".to_owned(),
    };
    let strip_width = if rows >= 16_384 && par.partition_budget() == 1 {
        if rows >= 32_768 { 4 } else { 8 }
    } else {
        kb
    };
    for start in (0..kb).step_by(strip_width) {
        let end = (start + strip_width).min(kb);
        let (mut prefix, _) = panel.reborrow_mut().split_at_col_mut(end)?;
        for (j, tau_slot) in taus.iter_mut().enumerate().take(end) {
            let (mut left, right) = prefix.reborrow_mut().split_at_col_mut((j + 1).max(start))?;
            let col_j = left
                .col_slice_mut(j, j, rows - j)
                .ok_or_else(noncontiguous)?;
            if j >= start {
                let (beta, tau) = householder_reflector(col_j);
                if !beta.is_finite() || !tau.is_finite() {
                    return Err(Error::NumericalInstability {
                        detail: format!(
                            "UnpivotedQr Householder reflector overflowed at panel column {j}"
                        ),
                    });
                }
                *tau_slot = tau;
                col_j[0] = beta;
            }
            let tau = *tau_slot;
            let v_tail = &col_j[1..];
            if tau != 0.0 && right.ncols() > 0 {
                update_panel_columns(tau, v_tail, right, j, par)?;
            }
        }
    }
    Ok(())
}

/// Validate `range` against `nrows` (`0 <= range.start <= range.end <= nrows`).
#[inline]
fn validate_q_range(nrows: usize, range: &Range<usize>) -> Result<()> {
    if range.start > range.end {
        return Err(Error::InvalidInput {
            detail: format!(
                "UnpivotedQr column range start ({}) exceeds end ({})",
                range.start, range.end
            ),
        });
    }
    if range.end > nrows {
        return Err(Error::InvalidInput {
            detail: format!(
                "UnpivotedQr column range {}..{} exceeds orthogonal factor order {nrows}",
                range.start, range.end
            ),
        });
    }
    Ok(())
}

/// Check whether every nonzero element of `mat` lies strictly inside `(APPLY_FAST_LO, APPLY_FAST_HI)`.
#[inline]
pub(super) fn in_fast_apply_window(&v: &f64) -> bool {
    let av = v.abs();
    av == 0.0 || (av > APPLY_FAST_LO && av < APPLY_FAST_HI)
}

pub(super) fn within_fast_apply_window(mat: MatRef<'_, f64>) -> bool {
    if let Some(flat) = mat
        .try_as_col_major_slice()
        .or_else(|| mat.try_as_row_major_slice())
    {
        return flat.iter().all(in_fast_apply_window);
    }
    if let Some((data, stride)) = mat.try_strided_col_major() {
        let m = mat.nrows();
        return (0..mat.ncols()).all(|j| {
            data[j * stride..j * stride + m]
                .iter()
                .all(in_fast_apply_window)
        });
    }
    if let Some((data, stride)) = mat.try_strided_row_major() {
        let n = mat.ncols();
        return (0..mat.nrows()).all(|i| {
            data[i * stride..i * stride + n]
                .iter()
                .all(in_fast_apply_window)
        });
    }
    for j in 0..mat.ncols() {
        for i in 0..mat.nrows() {
            if !in_fast_apply_window(&mat[(i, j)]) {
                return false;
            }
        }
    }
    true
}

/// Unpivoted Householder QR factorization (`dgeqrf` / `dorgqr` / `dormqr`) preserving input column
/// order and full `m x m` orthogonal `Q` action across tall, square, wide, rank-deficient, and
/// empty matrices.
///
/// Given an `m x n` real matrix `A` with `k = min(m, n)`, computes
/// `A = Q [R; 0]` (for `m >= n`) or `A = Q R` (for `m < n`), where:
///
/// - `Q = H_0 H_1 ... H_{k-1}` is `m x m` orthogonal (`Q^T Q = Q Q^T = I_m`), stored implicitly in
///   blocked compact-WY form `(V, T)` so arbitrary column slices `Q[:, start..end]` can be
///   extracted via [`Self::q_cols`] / [`Self::q_cols_into`] without materializing `m x m` `Q`.
/// - `R` ([`Self::r_factor`]) is `k x n` upper triangular (`m >= n`) or upper trapezoidal
///   (`m < n`) in the exact input column order with strict lower entries (`i > j`) zeroed.
/// - When a column is zero or linearly dependent on preceding columns so its subdiagonal norm is
///   zero (`tau_j == 0`), `H_j = I_m` and all `m` columns of `Q` (including both leading `0..k`
///   and trailing `k..m` orthogonal-complement columns) remain mutually orthonormal to machine
///   precision.
#[derive(Debug, Clone)]
pub struct UnpivotedQr {
    /// Column-major `m x n` working storage holding unit-lower-trapezoidal Householder reflector
    /// tails strictly below the diagonal in columns `0..min(m, n)`.
    qr: Mat<f64>,
    /// Clean `min(m, n) x n` upper-triangular / upper-trapezoidal factor `R` in original units.
    r_mat: Mat<f64>,
    /// Compact-WY block upper-triangular factors `T` of shape `nb x min(m, n)`.
    t_factors: Mat<f64>,
    /// Non-negative diagonal magnitudes `|R[0, 0]|, ..., |R[k - 1, k - 1]|` (`k = min(m, n)`).
    r_diag_abs: Vec<f64>,
    /// Fixed binary-tree TSQR factors when `m >> n` (`num_leaves >= 4`), empty otherwise.
    tsqr: super::tsqr::TsqrFactors,
    nrows: usize,
    ncols: usize,
}

/// Reusable factor and scratch storage for zero-allocation [`UnpivotedQr::factor_into`] loops.
pub struct UnpivotedQrBuffer {
    output: UnpivotedQr,
    taus: Vec<f64>,
    col_shifts: Vec<i32>,
    col_nonzero: Vec<bool>,
}

impl UnpivotedQrBuffer {
    /// Creates an empty reusable buffer with zero initial heap allocations.
    #[inline]
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}

impl Default for UnpivotedQrBuffer {
    fn default() -> Self {
        Self {
            output: UnpivotedQr {
                qr: Mat::default(),
                r_mat: Mat::default(),
                t_factors: Mat::default(),
                r_diag_abs: Vec::new(),
                tsqr: super::tsqr::TsqrFactors::default(),
                nrows: 0,
                ncols: 0,
            },
            taus: Vec::new(),
            col_shifts: Vec::new(),
            col_nonzero: Vec::new(),
        }
    }
}

impl core::fmt::Debug for UnpivotedQrBuffer {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("UnpivotedQrBuffer").finish_non_exhaustive()
    }
}

impl UnpivotedQr {
    /// Compute the unpivoted Householder QR factorization of `a` (`m x n`) with automatic
    /// parallelism dispatch.
    ///
    /// Preserves the exact input column order without column pivoting. Rank-deficient, zero, wide
    /// (`m < n`), and `0`-row or `0`-column matrices are all valid inputs.
    ///
    /// # Errors
    ///
    /// Returns [`Error::NonFiniteInput`] if `a` contains `NaN` or infinite values,
    /// [`Error::InvalidInput`] if `a`'s logical element count overflows `usize`,
    /// [`Error::NumericalInstability`] if an entry of `R` overflows finite `f64` or an entire
    /// nonzero input column underflows to zero in `R`, or [`Error::AllocationFailed`] if memory
    /// allocation fails.
    pub fn factor(a: MatRef<'_, f64>) -> Result<Self> {
        let (m, n) = a.shape();
        let par = if super::tsqr::tsqr_leaf_count(m, n) >= 4 {
            if linearspan_core::in_outer_rayon_worker() {
                Par::Seq
            } else {
                let work = (m as u128)
                    .saturating_mul(n as u128)
                    .saturating_mul(n as u128);
                if work >= 8_000_000 {
                    Par::Auto
                } else {
                    Par::Seq
                }
            }
        } else {
            auto_factor_par(m, n)
        };
        Self::factor_with_par(a, par)
    }

    /// Compute the unpivoted Householder QR factorization of `a` (`m x n`) using an explicit
    /// parallelism policy `par`.
    ///
    /// # Errors
    ///
    /// Same error conditions as [`Self::factor`].
    pub fn factor_with_par(a: MatRef<'_, f64>, par: Par) -> Result<Self> {
        let mut out = UnpivotedQrBuffer::new();
        let mut ws = Workspace::new();
        let (m, n) = a.shape();
        let k = m.min(n);
        if (k >= 2 * QR_NB || (m >= 4_096 && k >= 4)) && m.saturating_mul(n) >= 131_072 {
            par.with_batch(|batch| batch.run(|p| out.compute(a, p, &mut ws, false)))?;
        } else {
            out.compute(a, par, &mut ws, false)?;
        }
        Ok(out.output)
    }

    /// Compute the unpivoted Householder QR factorization of `a` into reusable storage `out` and
    /// scratch `ws`, performing strictly `0` heap allocations after warm-up on the same matrix
    /// shape (including warm-up on a zero matrix).
    ///
    /// # Errors
    ///
    /// Same error conditions as [`Self::factor`]. After an error `out` and `ws` remain valid for
    /// subsequent calls.
    pub fn factor_into<'r, 'exec>(
        a: MatRef<'_, f64>,
        par: impl Into<Execution<'exec>>,
        out: &'r mut UnpivotedQrBuffer,
        ws: &mut Workspace,
    ) -> Result<&'r Self> {
        par.into().run(|p| out.compute(a, p, ws, true))?;
        Ok(&out.output)
    }

    /// Number of rows `m` of the factored matrix (and order of the `m x m` orthogonal factor `Q`).
    #[inline]
    #[must_use]
    pub const fn nrows(&self) -> usize {
        self.nrows
    }

    /// Number of columns `n` of the factored matrix.
    #[inline]
    #[must_use]
    pub const fn ncols(&self) -> usize {
        self.ncols
    }

    /// Clean `min(m, n) x n` upper-triangular (`m >= n`) or upper-trapezoidal (`m < n`) factor `R`
    /// in the original input column order and units, with strict lower entries (`i > j`) zeroed.
    #[inline]
    #[must_use]
    pub fn r_factor(&self) -> MatRef<'_, f64> {
        self.r_mat.as_ref()
    }

    /// Non-negative diagonal magnitudes `|R[0, 0]|, ..., |R[k - 1, k - 1]|` (`k = min(m, n)`) in
    /// the original input column order.
    #[inline]
    #[must_use]
    pub fn r_diag_abs(&self) -> &[f64] {
        &self.r_diag_abs
    }

    /// Return the 64-byte aligned [`Workspace`] byte budget sufficient for [`Self::q_cols_into`]
    /// on any column range of width up to `ncols`, as well as [`Self::apply_q_left_in_place`] and
    /// [`Self::apply_q_transpose_left_in_place`] on any right-hand side with up to `ncols`
    /// columns.
    ///
    /// # Errors
    ///
    /// Returns [`Error::AllocationFailed`] if the required scratch byte count overflows
    /// addressable allocation limits.
    pub fn q_cols_workspace_bytes(&self, ncols: usize) -> Result<usize> {
        if self.tsqr.num_leaves >= 4 {
            return super::tsqr::tsqr_q_cols_workspace_bytes(
                self.nrows,
                self.ncols,
                self.t_factors.nrows(),
                self.tsqr.num_leaves,
                ncols,
            );
        }
        let nb = self.t_factors.nrows();
        let k = self.t_factors.ncols();
        if ncols == 0 || nb == 0 || k == 0 {
            return Ok(0);
        }
        let mut max_bytes = 0_usize;
        for b0 in (0..k).step_by(nb) {
            let kb = (k - b0).min(nb);
            let bytes = block_householder_workspace_bytes(self.nrows - b0, kb, ncols, Par::Seq)?;
            max_bytes = max_bytes.max(bytes);
        }
        if self.nrows > APPLY_STACK_ROWS {
            max_bytes = max_bytes.max(Workspace::bytes_for::<f64>(self.nrows)?);
        }
        Ok(max_bytes)
    }

    /// Extract columns `range` (`start..end`) of the `m x m` orthogonal factor `Q` into a newly
    /// allocated `m x range.len()` matrix without materializing the full `m x m` matrix `Q`.
    ///
    /// Common slices include `0..k` (`k = min(m, n)`) for the thin leading orthonormal basis and
    /// `k..m` (when `m > n`) for an orthonormal basis of the left nullspace (`A^T q = 0`).
    /// An empty range (`start == end <= m`) returns an `m x 0` matrix.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidInput`] if `range.start > range.end` or `range.end > self.nrows()`,
    /// or [`Error::AllocationFailed`] if memory allocation fails.
    pub fn q_cols(&self, range: Range<usize>) -> Result<Mat<f64>> {
        validate_q_range(self.nrows, &range)?;
        let width = range.end - range.start;
        let mut out = Mat::<f64>::try_zeros(self.nrows, width)?;
        if width == 0 {
            return Ok(out);
        }
        let par = auto_gemm_par(self.nrows, width, self.t_factors.ncols());
        let mut ws = Workspace::new();
        self.q_cols_into_validated(range, out.as_mut(), par, &mut ws)?;
        Ok(out)
    }

    /// Extract columns `range` (`start..end`) of the `m x m` orthogonal factor `Q` into `out`
    /// (`m x range.len()`) without materializing `m x m` `Q`, performing strictly `0` heap
    /// allocations when `ws` holds at least [`Self::q_cols_workspace_bytes`]`(range.len())` bytes
    /// (or after warm-up).
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidInput`] if `range.start > range.end` or `range.end > self.nrows()`,
    /// [`Error::DimensionMismatch`] if `out.nrows() != self.nrows()` or
    /// `out.ncols() != range.len()`, or [`Error::AllocationFailed`] if workspace growth fails.
    /// Validation errors leave `out` unmodified.
    pub fn q_cols_into(
        &self,
        range: Range<usize>,
        out: MatMut<'_, f64>,
        ws: &mut Workspace,
    ) -> Result<()> {
        validate_q_range(self.nrows, &range)?;
        let width = range.end - range.start;
        if out.nrows() != self.nrows {
            return Err(Error::DimensionMismatch {
                context: "UnpivotedQr::q_cols_into out rows".to_owned(),
                expected: self.nrows,
                actual: out.nrows(),
            });
        }
        if out.ncols() != width {
            return Err(Error::DimensionMismatch {
                context: "UnpivotedQr::q_cols_into out cols".to_owned(),
                expected: width,
                actual: out.ncols(),
            });
        }
        if width == 0 {
            return Ok(());
        }
        self.q_cols_into_validated(range, out, Par::Seq, ws)
    }

    fn q_cols_into_validated(
        &self,
        range: Range<usize>,
        mut out: MatMut<'_, f64>,
        par: Par,
        ws: &mut Workspace,
    ) -> Result<()> {
        if self.tsqr.num_leaves >= 4 {
            return super::tsqr::tsqr_q_cols_into(
                super::tsqr::TsqrView {
                    m: self.nrows,
                    n: self.ncols,
                    qr_mat: &self.qr,
                    t_factors: &self.t_factors,
                    tsqr: &self.tsqr,
                },
                range,
                out,
                ws,
            );
        }
        let width = range.end - range.start;
        out.fill(0.0);
        for c in 0..width {
            out[(range.start + c, c)] = 1.0;
        }

        let nb = self.t_factors.nrows();
        let k = self.t_factors.ncols();
        if nb == 0 || k == 0 {
            return Ok(());
        }

        let m = self.nrows;
        let num_blocks = k.div_ceil(nb);
        for blk_idx in (0..num_blocks).rev() {
            let b0 = blk_idx * nb;
            if range.end <= b0 {
                continue;
            }
            let kb_full = (k - b0).min(nb);
            // When `range.end < b0 + kb_full`, no later block ran and `out[range.end..m, :]` is
            // still identically zero, so reflectors `range.end..b0 + kb_full` act as identity and
            // the leading `kb x kb` principal submatrix of `T_blk` is exact.
            let kb = kb_full.min(range.end - b0);
            let col_off = b0.saturating_sub(range.start);
            let active_cols = width - col_off;
            let v_blk = self.qr.as_ref().submatrix(b0, b0, m - b0, kb)?;
            let t_blk = self.t_factors.as_ref().submatrix(0, b0, kb, kb)?;
            let out_sub = out
                .reborrow_mut()
                .submatrix_mut(b0, col_off, m - b0, active_cols)?;
            apply_block_householder_left_in_place(v_blk, t_blk, out_sub, par, ws)?;
        }
        Ok(())
    }

    /// Multiply `rhs` (`m x nrhs`) on the left by the `m x m` orthogonal factor `Q` in place
    /// (`rhs <- Q * rhs`, LAPACK `dormqr` left no-transpose), performing strictly `0` heap
    /// allocations when `ws` holds at least [`Self::q_cols_workspace_bytes`]`(rhs.ncols())` bytes.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`] if `rhs.nrows() != self.nrows()`,
    /// [`Error::NonFiniteInput`] if `rhs` contains `NaN` or infinite values,
    /// [`Error::NumericalInstability`] if an extreme-scale result overflows finite `f64` or a
    /// nonzero column underflows to zero, or [`Error::AllocationFailed`] if workspace growth
    /// fails. All errors leave `rhs` unmodified.
    pub fn apply_q_left_in_place(&self, rhs: MatMut<'_, f64>, ws: &mut Workspace) -> Result<()> {
        self.apply_q_impl(rhs, false, ws)
    }

    /// Multiply `rhs` (`m x nrhs`) on the left by `Q^T` in place (`rhs <- Q^T * rhs`, LAPACK
    /// `dormqr` left transpose), performing strictly `0` heap allocations when `ws` holds at least
    /// [`Self::q_cols_workspace_bytes`]`(rhs.ncols())` bytes.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`] if `rhs.nrows() != self.nrows()`,
    /// [`Error::NonFiniteInput`] if `rhs` contains `NaN` or infinite values,
    /// [`Error::NumericalInstability`] if an extreme-scale result overflows finite `f64` or a
    /// nonzero column underflows to zero, or [`Error::AllocationFailed`] if workspace growth
    /// fails. All errors leave `rhs` unmodified.
    pub fn apply_q_transpose_left_in_place(
        &self,
        rhs: MatMut<'_, f64>,
        ws: &mut Workspace,
    ) -> Result<()> {
        self.apply_q_impl(rhs, true, ws)
    }

    fn apply_q_impl(
        &self,
        mut rhs: MatMut<'_, f64>,
        transpose: bool,
        ws: &mut Workspace,
    ) -> Result<()> {
        if rhs.nrows() != self.nrows {
            return Err(Error::DimensionMismatch {
                context: if transpose {
                    "UnpivotedQr::apply_q_transpose_left_in_place rhs rows"
                } else {
                    "UnpivotedQr::apply_q_left_in_place rhs rows"
                }
                .to_owned(),
                expected: self.nrows,
                actual: rhs.nrows(),
            });
        }
        validate_finite_mat_named("rhs", rhs.as_ref())?;

        let nb = self.t_factors.nrows();
        let k = self.t_factors.ncols();
        if rhs.is_empty() || nb == 0 || k == 0 {
            return Ok(());
        }

        if within_fast_apply_window(rhs.as_ref()) {
            return self.apply_blocks_raw(rhs, transpose, ws);
        }

        // Near-boundary scale fallback: stage each column into a scratch `m`-vector scaled by
        // `column_pow2_shift` (enforcing `max_exp + shift <= 985` even in the presence of
        // subnormals), apply the stored Householder sequence, and preflight finite non-underflow
        // across all columns before committing any writes to `rhs`.
        let m = self.nrows;
        let nrhs = rhs.ncols();
        let mut stack_buf = [0.0_f64; APPLY_STACK_ROWS];
        let stage: &mut [f64] = if m <= APPLY_STACK_ROWS {
            &mut stack_buf[..m]
        } else {
            ws.try_alloc::<f64>(m)?.0
        };

        if nrhs == 1 {
            if self.eval_scaled_col(rhs.as_ref(), 0, transpose, stage)? {
                for (i, &val) in stage.iter().enumerate() {
                    rhs[(i, 0)] = val;
                }
            }
            return Ok(());
        }

        for c in 0..nrhs {
            let col_in_fast_window = (0..m).all(|i| in_fast_apply_window(&rhs[(i, c)]));
            if !col_in_fast_window {
                self.eval_scaled_col(rhs.as_ref(), c, transpose, stage)?;
            }
        }
        for c in 0..nrhs {
            if self.eval_scaled_col(rhs.as_ref(), c, transpose, stage)? {
                for (i, &val) in stage.iter().enumerate() {
                    rhs[(i, c)] = val;
                }
            }
        }
        Ok(())
    }

    fn eval_scaled_col(
        &self,
        rhs: MatRef<'_, f64>,
        c: usize,
        transpose: bool,
        stage: &mut [f64],
    ) -> Result<bool> {
        let m = self.nrows;
        let mut min_abs = f64::INFINITY;
        let mut max_abs = 0.0_f64;
        for i in 0..m {
            let av = rhs[(i, c)].abs();
            if av != 0.0 {
                min_abs = min_abs.min(av);
                max_abs = max_abs.max(av);
            }
        }
        if max_abs == 0.0 {
            return Ok(false);
        }
        let shift = column_pow2_shift(ilog2_floor_pos(min_abs), ilog2_floor_pos(max_abs));
        for (i, dst) in stage.iter_mut().enumerate() {
            *dst = scale_by_pow2_exp(rhs[(i, c)], shift);
        }
        self.apply_single_column_reflectors(stage, transpose)?;
        let unscale = shift.saturating_neg();
        let mut any_nonzero = false;
        for slot in stage.iter_mut() {
            let val = scale_by_pow2_exp(*slot, unscale);
            if !val.is_finite() {
                return Err(Error::NumericalInstability {
                    detail: "UnpivotedQr orthogonal application overflowed finite f64 range"
                        .to_owned(),
                });
            }
            if val != 0.0 {
                any_nonzero = true;
            }
            *slot = val;
        }
        if !any_nonzero {
            return Err(Error::NumericalInstability {
                detail: "UnpivotedQr orthogonal application underflowed nonzero column to zero"
                    .to_owned(),
            });
        }
        Ok(true)
    }

    fn apply_single_column_reflectors(&self, col: &mut [f64], transpose: bool) -> Result<()> {
        if self.tsqr.num_leaves >= 4 {
            return super::tsqr::tsqr_apply_single_column_reflectors(
                super::tsqr::TsqrView {
                    m: self.nrows,
                    n: self.ncols,
                    qr_mat: &self.qr,
                    t_factors: &self.t_factors,
                    tsqr: &self.tsqr,
                },
                col,
                transpose,
            );
        }
        let m = self.nrows;
        let nb = self.t_factors.nrows();
        let k = self.t_factors.ncols();
        let qr_flat = self
            .qr
            .try_as_col_major_slice()
            .ok_or_else(|| Error::InvalidInput {
                detail: "internal UnpivotedQr working matrix is not column-major".to_owned(),
            })?;
        if transpose {
            for j in 0..k {
                let tau = self.t_factors[(j % nb, j)];
                if tau != 0.0 {
                    let v_tail = &qr_flat[j * m + j + 1..(j + 1) * m];
                    apply_householder_to_slice(tau, v_tail, &mut col[j..m])?;
                }
            }
        } else {
            for j in (0..k).rev() {
                let tau = self.t_factors[(j % nb, j)];
                if tau != 0.0 {
                    let v_tail = &qr_flat[j * m + j + 1..(j + 1) * m];
                    apply_householder_to_slice(tau, v_tail, &mut col[j..m])?;
                }
            }
        }
        Ok(())
    }

    fn apply_blocks_raw(
        &self,
        mut c: MatMut<'_, f64>,
        transpose: bool,
        ws: &mut Workspace,
    ) -> Result<()> {
        if self.tsqr.num_leaves >= 4 {
            return super::tsqr::tsqr_apply_blocks_raw(
                super::tsqr::TsqrView {
                    m: self.nrows,
                    n: self.ncols,
                    qr_mat: &self.qr,
                    t_factors: &self.t_factors,
                    tsqr: &self.tsqr,
                },
                c,
                transpose,
                ws,
            );
        }
        let m = self.nrows;
        let nb = self.t_factors.nrows();
        let k = self.t_factors.ncols();
        let num_blocks = k.div_ceil(nb);
        if transpose {
            for blk_idx in 0..num_blocks {
                let b0 = blk_idx * nb;
                let kb = (k - b0).min(nb);
                let v_blk = self.qr.as_ref().submatrix(b0, b0, m - b0, kb)?;
                let t_blk = self.t_factors.as_ref().submatrix(0, b0, kb, kb)?;
                let c_sub = c.reborrow_mut().subrows_mut(b0, m - b0)?;
                apply_block_householder_transpose_left_in_place(v_blk, t_blk, c_sub, Par::Seq, ws)?;
            }
        } else {
            for blk_idx in (0..num_blocks).rev() {
                let b0 = blk_idx * nb;
                let kb = (k - b0).min(nb);
                let v_blk = self.qr.as_ref().submatrix(b0, b0, m - b0, kb)?;
                let t_blk = self.t_factors.as_ref().submatrix(0, b0, kb, kb)?;
                let c_sub = c.reborrow_mut().subrows_mut(b0, m - b0)?;
                apply_block_householder_left_in_place(v_blk, t_blk, c_sub, Par::Seq, ws)?;
            }
        }
        Ok(())
    }
}

impl UnpivotedQrBuffer {
    fn compute(
        &mut self,
        a: MatRef<'_, f64>,
        par: Par,
        ws: &mut Workspace,
        reusable: bool,
    ) -> Result<()> {
        let (m, n) = a.shape();
        let num_leaves = super::tsqr::tsqr_leaf_count(m, n);
        if num_leaves >= 4 {
            let out = &mut self.output;
            out.nrows = m;
            out.ncols = n;
            return super::tsqr::compute_tsqr(
                a,
                num_leaves,
                par,
                &mut out.qr,
                &mut out.r_mat,
                &mut out.t_factors,
                &mut out.r_diag_abs,
                &mut out.tsqr,
                &mut self.col_shifts,
                &mut self.col_nonzero,
                ws,
                reusable,
            );
        }

        let k = m.min(n);
        let nb = wy_width(m, n);

        if reusable {
            ws.preallocate(factor_workspace_bytes(m, n, nb, par)?)?;
        }

        let out = &mut self.output;
        out.tsqr.num_leaves = 0;
        if k == 0 {
            validate_finite_mat_named("a", a)?;
            resize_mat(&mut out.qr, m, 0)?;
            resize_mat(&mut out.r_mat, 0, n)?;
            resize_mat(&mut out.t_factors, 0, 0)?;
            resize(&mut out.r_diag_abs, 0, 0.0)?;
            resize(&mut self.taus, 0, 0.0)?;
            resize(&mut self.col_shifts, 0, 0)?;
            resize(&mut self.col_nonzero, 0, false)?;
            out.nrows = m;
            out.ncols = n;
            return Ok(());
        }

        resize_mat(&mut out.qr, m, n)?;
        resize_mat(&mut out.r_mat, k, n)?;
        resize_mat(&mut out.t_factors, nb, k)?;
        resize(&mut out.r_diag_abs, k, 0.0)?;
        resize(&mut self.taus, k, 0.0)?;
        resize(&mut self.col_shifts, n, 0)?;
        resize(&mut self.col_nonzero, n, false)?;
        out.nrows = m;
        out.ncols = n;

        copy_input(a, out.qr.as_mut())?;
        let qr_flat = out
            .qr
            .try_as_col_major_slice_mut()
            .ok_or_else(|| Error::InvalidInput {
                detail: "internal UnpivotedQr working matrix is not column-major".to_owned(),
            })?;

        let mut all_unshifted = true;
        let mut any_matrix_nonzero = false;
        for (j, col) in qr_flat.chunks_exact(m).enumerate() {
            let mut col_nz = 0_u64;
            for &v in col {
                let bits = v.to_bits() & 0x7fff_ffff_ffff_ffff;
                col_nz |= bits;
                if bits != 0
                    && !(super::tsqr::UNSHIFTED_LO_BITS..super::tsqr::UNSHIFTED_HI_EXCL_BITS)
                        .contains(&bits)
                {
                    all_unshifted = false;
                }
            }
            let nz = col_nz != 0;
            self.col_nonzero[j] = nz;
            self.col_shifts[j] = 0;
            any_matrix_nonzero |= nz;
        }

        if !all_unshifted {
            validate_finite_mat_named("a", a)?;
            any_matrix_nonzero = false;
            for (j, col) in qr_flat.chunks_exact_mut(m).enumerate() {
                let mut min_abs = f64::INFINITY;
                let mut max_abs = 0.0_f64;
                for &v in col.iter() {
                    let av = v.abs();
                    if av != 0.0 {
                        if av < min_abs {
                            min_abs = av;
                        }
                        if av > max_abs {
                            max_abs = av;
                        }
                    }
                }
                if max_abs == 0.0 {
                    self.col_nonzero[j] = false;
                    self.col_shifts[j] = 0;
                    continue;
                }
                any_matrix_nonzero = true;
                self.col_nonzero[j] = true;
                let shift = column_pow2_shift(ilog2_floor_pos(min_abs), ilog2_floor_pos(max_abs));
                self.col_shifts[j] = shift;
                if shift != 0 {
                    if (-1022..=1023).contains(&shift) {
                        let mult = pow2_f64(shift);
                        for v in col.iter_mut() {
                            *v *= mult;
                        }
                    } else {
                        for v in col.iter_mut() {
                            *v = scale_by_pow2_exp(*v, shift);
                        }
                    }
                }
            }
        }

        out.r_mat.as_mut().fill(0.0);
        if !any_matrix_nonzero {
            out.t_factors.as_mut().fill(0.0);
            out.r_diag_abs.fill(0.0);
            self.taus.fill(0.0);
            return Ok(());
        }

        let mut b0 = 0_usize;
        while b0 < k {
            let kb = (k - b0).min(nb);
            let b1 = b0 + kb;
            let sub = out.qr.as_mut().submatrix_mut(b0, b0, m - b0, n - b0)?;
            let (mut panel, mut trailing) = sub.split_at_col_mut(kb)?;

            factor_unpivoted_panel(panel.reborrow_mut(), &mut self.taus[b0..b1], par)?;

            let mut t_blk = out.t_factors.as_mut().submatrix_mut(0, b0, kb, kb)?;
            build_block_householder_t(
                panel.as_ref(),
                &self.taus[b0..b1],
                t_blk.reborrow_mut(),
                ws,
            )?;

            if b1 < n {
                apply_block_householder_transpose_left_in_place(
                    panel.as_ref(),
                    t_blk.as_ref(),
                    trailing.reborrow_mut(),
                    par,
                    ws,
                )?;
            }
            b0 = b1;
        }

        let qr_flat = out
            .qr
            .try_as_col_major_slice()
            .ok_or_else(|| Error::InvalidInput {
                detail: "internal UnpivotedQr working matrix is not column-major".to_owned(),
            })?;
        let r_flat = out
            .r_mat
            .try_as_col_major_slice_mut()
            .ok_or_else(|| Error::InvalidInput {
                detail: "internal UnpivotedQr R matrix is not column-major".to_owned(),
            })?;

        for (j, (qr_col, r_col)) in qr_flat
            .chunks_exact(m)
            .zip(r_flat.chunks_exact_mut(k))
            .enumerate()
        {
            let rows_in_r = (j + 1).min(k);
            let shift = self.col_shifts[j];
            let unscale = shift.saturating_neg();
            let mut any_nz_r = false;
            if unscale == 0 {
                for (&raw, dst) in qr_col[..rows_in_r]
                    .iter()
                    .zip(r_col[..rows_in_r].iter_mut())
                {
                    if !raw.is_finite() {
                        return Err(Error::NumericalInstability {
                            detail: format!("UnpivotedQr produced non-finite R entry at col {j}"),
                        });
                    }
                    if raw != 0.0 {
                        any_nz_r = true;
                    }
                    *dst = raw;
                }
            } else {
                for (&raw, dst) in qr_col[..rows_in_r]
                    .iter()
                    .zip(r_col[..rows_in_r].iter_mut())
                {
                    if !raw.is_finite() {
                        return Err(Error::NumericalInstability {
                            detail: format!("UnpivotedQr produced non-finite R entry at col {j}"),
                        });
                    }
                    let val = scale_by_pow2_exp(raw, unscale);
                    if !val.is_finite() {
                        return Err(Error::NumericalInstability {
                            detail: format!("UnpivotedQr R entry overflowed finite f64 at col {j}"),
                        });
                    }
                    if val != 0.0 {
                        any_nz_r = true;
                    }
                    *dst = val;
                }
            }
            if self.col_nonzero[j] && !any_nz_r {
                return Err(Error::NumericalInstability {
                    detail: format!("UnpivotedQr nonzero column {j} underflowed to zero in R"),
                });
            }
        }

        for (j, slot) in out.r_diag_abs.iter_mut().enumerate() {
            *slot = out.r_mat[(j, j)].abs();
        }

        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use linearspan_blas::{gemm, gemv};
    use linearspan_core::{Error, Mat, MatMut, MatRef, Par, Workspace, frobenius_norm, l2_norm};

    use super::{UnpivotedQr, UnpivotedQrBuffer};

    fn assert_orthonormal_columns(q: MatRef<'_, f64>, tol: f64) {
        let k = q.ncols();
        if k == 0 {
            return;
        }
        let qtq = gemm(q.transpose(), q, Par::Seq).unwrap();
        let mut diff_sq = 0.0_f64;
        for j in 0..k {
            for i in 0..k {
                let expected = if i == j { 1.0 } else { 0.0 };
                let d = qtq[(i, j)] - expected;
                diff_sq = d.mul_add(d, diff_sq);
            }
        }
        let err = diff_sq.sqrt();
        assert!(
            err <= tol,
            "orthonormality ||Q^T Q - I_{k}||_F = {err:e} > {tol:e}"
        );
    }

    fn assert_upper_trapezoidal_clean(r: MatRef<'_, f64>) {
        for j in 0..r.ncols() {
            for i in (j + 1)..r.nrows() {
                assert_eq!(r[(i, j)], 0.0, "strict lower R[({i}, {j})] must be 0.0");
            }
        }
    }

    fn verify_full_qr_invariants(a: MatRef<'_, f64>, qr: &UnpivotedQr) {
        let (m, n) = a.shape();
        let k = m.min(n);
        assert_eq!(qr.nrows(), m);
        assert_eq!(qr.ncols(), n);

        let r = qr.r_factor();
        assert_eq!(r.shape(), (k, n));
        assert_upper_trapezoidal_clean(r);
        assert_eq!(qr.r_diag_abs().len(), k);
        for (j, &d) in qr.r_diag_abs().iter().enumerate() {
            assert!(d >= 0.0 && d.is_finite());
            assert_eq!(d.to_bits(), r[(j, j)].abs().to_bits());
        }

        let q_full = qr.q_cols(0..m).unwrap();
        assert_eq!(q_full.shape(), (m, m));
        assert_orthonormal_columns(q_full.as_ref(), 1e-13);

        let q_thin = qr.q_cols(0..k).unwrap();
        assert_eq!(q_thin.shape(), (m, k));
        assert_orthonormal_columns(q_thin.as_ref(), 1e-13);

        if m > 0 && n > 0 {
            let recon = if k > 0 {
                gemm(q_thin.as_ref(), r, Par::Seq).unwrap()
            } else {
                Mat::zeros(m, n)
            };
            let mut diff = Mat::zeros(m, n);
            for j in 0..n {
                for i in 0..m {
                    diff[(i, j)] = recon[(i, j)] - a[(i, j)];
                }
            }
            let a_norm = frobenius_norm(a).unwrap();
            let err_norm = frobenius_norm(diff.as_ref()).unwrap();
            assert!(
                err_norm <= 1e-13 * a_norm.max(1.0),
                "reconstruction ||Q_thin R - A||_F = {err_norm:e} > {:e} ({m}x{n})",
                1e-13 * a_norm.max(1.0)
            );
        }

        // Verify trailing orthogonal complement `k..m` lies in left nullspace `A^T Q_null = 0`.
        if m > k {
            let q_null = qr.q_cols(k..m).unwrap();
            assert_eq!(q_null.shape(), (m, m - k));
            assert_orthonormal_columns(q_null.as_ref(), 1e-13);
            if n > 0 {
                let at_qnull = gemm(a.transpose(), q_null.as_ref(), Par::Seq).unwrap();
                let null_res = frobenius_norm(at_qnull.as_ref()).unwrap();
                let a_norm = frobenius_norm(a).unwrap();
                assert!(
                    null_res <= 1e-13 * a_norm.max(1.0),
                    "nullspace ||A^T Q_null||_F = {null_res:e} ({m}x{n})"
                );
            }
        }
    }

    #[test]
    fn issue_8_worked_examples_order_preservation_identical_cols_and_nullspace() {
        // 1. Order preservation: [[1, 0], [0, 10], [0, 0]] -> |diag(R)| == [1, 10]
        // (unlike column-pivoted QR which swaps column 1 ahead of column 0).
        let a_order = Mat::from_row_major_slice(&[1.0, 0.0, 0.0, 10.0, 0.0, 0.0], 3, 2).unwrap();
        let qr_order = UnpivotedQr::factor(a_order.as_ref()).unwrap();
        assert_eq!(qr_order.r_diag_abs(), &[1.0, 10.0]);
        verify_full_qr_invariants(a_order.as_ref(), &qr_order);

        // 2a. Identical columns: [[1, 1], [1, 1], [1, 1]] -> r_diag_abs[1] ~ 0,
        // q_cols(0..2) still returns 2 orthonormal columns, q_cols(2..3) orthogonal to both.
        let a_ident = Mat::from_row_major_slice(&[1.0, 1.0, 1.0, 1.0, 1.0, 1.0], 3, 2).unwrap();
        let qr_ident = UnpivotedQr::factor(a_ident.as_ref()).unwrap();
        assert_eq!(qr_ident.r_diag_abs().len(), 2);
        assert!((qr_ident.r_diag_abs()[0] - 3.0_f64.sqrt()).abs() <= 1e-14);
        assert!(
            qr_ident.r_diag_abs()[1] <= 1e-14,
            "expected second diagonal ~ 0, got {:e}",
            qr_ident.r_diag_abs()[1]
        );
        let q2 = qr_ident.q_cols(0..2).unwrap();
        assert_eq!(q2.shape(), (3, 2));
        assert_orthonormal_columns(q2.as_ref(), 1e-14);
        let q_tail = qr_ident.q_cols(2..3).unwrap();
        assert_eq!(q_tail.shape(), (3, 1));
        assert_orthonormal_columns(q_tail.as_ref(), 1e-14);
        let cross = gemm(q2.as_ref().transpose(), q_tail.as_ref(), Par::Seq).unwrap();
        assert!(
            frobenius_norm(cross.as_ref()).unwrap() <= 1e-14,
            "q_cols(2..3) not orthogonal to q_cols(0..2)"
        );
        verify_full_qr_invariants(a_ident.as_ref(), &qr_ident);

        // 2b. Identical binary-exact columns where subdiagonal norm is literally 0 (`tau_1 == 0`):
        // [[3, 3], [4, 4], [0, 0]] -> |diag(R)| == [5, 0] exactly.
        let a_exact_dep = Mat::from_row_major_slice(&[3.0, 3.0, 4.0, 4.0, 0.0, 0.0], 3, 2).unwrap();
        let qr_exact_dep = UnpivotedQr::factor(a_exact_dep.as_ref()).unwrap();
        assert_eq!(qr_exact_dep.r_diag_abs(), &[5.0, 0.0]);
        let q2_exact = qr_exact_dep.q_cols(0..2).unwrap();
        assert_orthonormal_columns(q2_exact.as_ref(), 1e-14);
        let q_tail_exact = qr_exact_dep.q_cols(2..3).unwrap();
        assert_orthonormal_columns(q_tail_exact.as_ref(), 1e-14);
        let cross_exact = gemm(
            q2_exact.as_ref().transpose(),
            q_tail_exact.as_ref(),
            Par::Seq,
        )
        .unwrap();
        assert!(frobenius_norm(cross_exact.as_ref()).unwrap() <= 1e-14);

        // 3. Orthogonal complement / nullspace: [[1, 0], [0, 1], [1, 1]]
        // -> trailing column q_cols(2..3) satisfies ||A^T q_2|| <= 1e-14 and ||q_2|| == 1.
        let a_null = Mat::from_row_major_slice(&[1.0, 0.0, 0.0, 1.0, 1.0, 1.0], 3, 2).unwrap();
        let qr_null = UnpivotedQr::factor(a_null.as_ref()).unwrap();
        let q2_null = qr_null.q_cols(2..3).unwrap();
        assert_eq!(q2_null.shape(), (3, 1));
        let q2_slice = q2_null.try_as_col_major_slice().unwrap();
        assert!((l2_norm(q2_slice) - 1.0).abs() <= 1e-14);
        let at_q2 = gemv(a_null.as_ref().transpose(), q2_slice).unwrap();
        assert!(
            l2_norm(at_q2.as_slice()) <= 1e-14,
            "||A^T q_2||_2 = {:e}",
            l2_norm(at_q2.as_slice())
        );
        verify_full_qr_invariants(a_null.as_ref(), &qr_null);
    }

    #[test]
    fn tall_multiblock_square_wide_rank_deficient_zero_and_empty_shapes() {
        // Multi-block tall (m = 100, n = 45 spans multiple compact-WY blocks), single-block tall,
        // square, wide (including multi-block wide m = 35, n = 60), 1x1, 1xn, mx1.
        let shapes = [
            (1, 1),
            (1, 5),
            (5, 1),
            (6, 4),
            (6, 6),
            (4, 7),
            (35, 60),
            (100, 45),
        ];
        for (m, n) in shapes {
            let a = Mat::from_fn(m, n, |i, j| {
                let base = (((i * 37 + j * 53 + i * j * 7 + 11) % 199) as f64 - 99.0) / 32.0;
                if i == j { base + 5.0 } else { base }
            });
            let qr_col = UnpivotedQr::factor_with_par(a.as_ref(), Par::Seq).unwrap();
            verify_full_qr_invariants(a.as_ref(), &qr_col);

            // Row-major, strided padded submatrix, and multi-thread parity (`0`-ULP bit identity).
            let a_row = a.to_row_major();
            let qr_row = UnpivotedQr::factor_with_par(a_row.as_ref(), Par::Threads(4)).unwrap();
            assert_eq!(qr_col.r_factor(), qr_row.r_factor());
            for (lhs, rhs) in qr_col
                .r_factor()
                .try_as_col_major_slice()
                .unwrap()
                .iter()
                .zip(qr_row.r_factor().try_as_col_major_slice().unwrap())
            {
                assert_eq!(lhs.to_bits(), rhs.to_bits());
            }

            let padded = Mat::from_fn_row_major(m + 2, n + 2, |i, j| {
                if i == 0 || i > m || j == 0 || j > n {
                    f64::NAN
                } else {
                    a[(i - 1, j - 1)]
                }
            });
            let sub_view = padded.as_ref().submatrix(1, 1, m, n).unwrap();
            let qr_sub = UnpivotedQr::factor(sub_view).unwrap();
            assert_eq!(qr_col.r_factor(), qr_sub.r_factor());

            // Zero matrix of shape (m, n): R = 0, |diag(R)| = 0, Q = I_m.
            let z = Mat::<f64>::zeros(m, n);
            let qr_z = UnpivotedQr::factor(z.as_ref()).unwrap();
            assert_eq!(qr_z.r_diag_abs(), vec![0.0; m.min(n)].as_slice());
            assert_eq!(frobenius_norm(qr_z.r_factor()).unwrap(), 0.0);
            assert_eq!(qr_z.q_cols(0..m).unwrap(), Mat::<f64>::identity(m, m));
        }

        // Rank-deficient matrix with leading, interior, and trailing zero/dependent columns
        // across a multi-block shape (m = 60, n = 36).
        let a_def = Mat::from_fn(60, 36, |i, j| match j {
            0 | 13 | 24 | 35 => 0.0,
            5 => (((i * 17 + 3) % 29) as f64 - 14.0) * 0.25,
            19 => 2.5 * ((((i * 17 + 3) % 29) as f64 - 14.0) * 0.25),
            _ => (((i * 31 + j * 19 + i * j * 3) % 97) as f64 - 48.0) / 16.0,
        });
        let qr_def = UnpivotedQr::factor(a_def.as_ref()).unwrap();
        assert_eq!(qr_def.r_diag_abs()[0], 0.0);
        assert_eq!(qr_def.r_diag_abs()[13], 0.0);
        assert_eq!(qr_def.r_diag_abs()[24], 0.0);
        assert_eq!(qr_def.r_diag_abs()[35], 0.0);
        assert!(qr_def.r_diag_abs()[19] <= 1e-13 * qr_def.r_diag_abs()[5]);
        verify_full_qr_invariants(a_def.as_ref(), &qr_def);

        // 0-row and 0-column edge cases: 0x0, mx0, 0xn.
        for (m, n) in [(0, 0), (4, 0), (0, 5)] {
            let empty = Mat::<f64>::zeros(m, n);
            let qr_empty = UnpivotedQr::factor(empty.as_ref()).unwrap();
            assert_eq!(qr_empty.nrows(), m);
            assert_eq!(qr_empty.ncols(), n);
            assert_eq!(qr_empty.r_factor().shape(), (0, n));
            assert!(qr_empty.r_diag_abs().is_empty());
            assert_eq!(qr_empty.q_cols_workspace_bytes(4).unwrap(), 0);
            let q_all = qr_empty.q_cols(0..m).unwrap();
            assert_eq!(q_all, Mat::<f64>::identity(m, m));
            let q_nil = qr_empty.q_cols(m..m).unwrap();
            assert_eq!(q_nil.shape(), (m, 0));

            let mut rhs = Mat::from_fn(m, 3, |i, j| (i * 10 + j + 1) as f64);
            let rhs_orig = rhs.clone();
            let mut ws = Workspace::new();
            qr_empty
                .apply_q_left_in_place(rhs.as_mut(), &mut ws)
                .unwrap();
            assert_eq!(rhs, rhs_orig);
            qr_empty
                .apply_q_transpose_left_in_place(rhs.as_mut(), &mut ws)
                .unwrap();
            assert_eq!(rhs, rhs_orig);
        }
    }

    #[test]
    fn arbitrary_q_cols_ranges_and_apply_q_parity_with_zero_workspace_growth() {
        // Multi-block factor (m = 42, n = 30 -> 2 compact-WY blocks) to test every slice boundary:
        // empty ranges, prefixes inside block 0, block-straddling ranges, interior ranges, and
        // trailing orthogonal-complement ranges.
        let (m, n) = (42, 30);
        let a = Mat::from_fn(m, n, |i, j| {
            let v = (((i * 23 + j * 41 + i * j * 5) % 131) as f64 - 65.0) / 32.0;
            if j == 7 || j == 25 {
                0.0
            } else if i == j {
                v + 3.0
            } else {
                v
            }
        });
        let qr = UnpivotedQr::factor(a.as_ref()).unwrap();
        let q_full = qr.q_cols(0..m).unwrap();
        assert_orthonormal_columns(q_full.as_ref(), 1e-13);

        let max_width = m;
        let budget = qr.q_cols_workspace_bytes(max_width).unwrap();
        let mut ws = Workspace::with_capacity_bytes(budget).unwrap();
        let cap_initial = ws.capacity_bytes();

        for (start, end) in [
            (0, 0),
            (15, 15),
            (m, m),
            (0, 1),
            (0, 5),
            (0, 24),
            (0, 25),
            (0, n),
            (3, 19),
            (10, 28),
            (24, 30),
            (27, 38),
            (n, m),
            (m - 1, m),
            (0, m),
        ] {
            let q_slice = qr.q_cols(start..end).unwrap();
            let width = end - start;
            assert_eq!(q_slice.shape(), (m, width));

            let mut out_col = Mat::<f64>::from_fn(m, width, |_, _| f64::NAN);
            qr.q_cols_into(start..end, out_col.as_mut(), &mut ws)
                .unwrap();
            assert_eq!(ws.capacity_bytes(), cap_initial);

            let mut out_row = Mat::<f64>::zeros_row_major(m, width);
            qr.q_cols_into(start..end, out_row.as_mut(), &mut ws)
                .unwrap();
            assert_eq!(ws.capacity_bytes(), cap_initial);

            for c in 0..width {
                for r in 0..m {
                    assert!((q_slice[(r, c)] - q_full[(r, start + c)]).abs() <= 1e-14);
                    assert!((out_col[(r, c)] - q_full[(r, start + c)]).abs() <= 1e-14);
                    assert!((out_row[(r, c)] - q_full[(r, start + c)]).abs() <= 1e-14);
                }
            }
        }

        // Verify `apply_q_left_in_place` and `apply_q_transpose_left_in_place` match explicit
        // `Q * B` and `Q^T * B` across column-major, row-major, and strided views, and invert
        // each other to machine precision without growing the pre-sized workspace.
        let nrhs = 7;
        let apply_budget = qr.q_cols_workspace_bytes(nrhs).unwrap();
        let mut ws_apply = Workspace::with_capacity_bytes(apply_budget).unwrap();
        let cap_apply = ws_apply.capacity_bytes();

        let b = Mat::from_fn(m, nrhs, |i, j| {
            (((i * 19 + j * 29 + 7) % 83) as f64 - 41.0) * 0.125
        });
        let qb_ref = gemm(q_full.as_ref(), b.as_ref(), Par::Seq).unwrap();
        let qtb_ref = gemm(q_full.as_ref().transpose(), b.as_ref(), Par::Seq).unwrap();

        let mut rhs_cm = b.clone();
        qr.apply_q_left_in_place(rhs_cm.as_mut(), &mut ws_apply)
            .unwrap();
        assert_eq!(ws_apply.capacity_bytes(), cap_apply);
        for j in 0..nrhs {
            for i in 0..m {
                assert!((rhs_cm[(i, j)] - qb_ref[(i, j)]).abs() <= 1e-13);
            }
        }
        qr.apply_q_transpose_left_in_place(rhs_cm.as_mut(), &mut ws_apply)
            .unwrap();
        assert_eq!(ws_apply.capacity_bytes(), cap_apply);
        for j in 0..nrhs {
            for i in 0..m {
                assert!((rhs_cm[(i, j)] - b[(i, j)]).abs() <= 1e-13);
            }
        }

        let mut rhs_rm = b.to_row_major();
        qr.apply_q_transpose_left_in_place(rhs_rm.as_mut(), &mut ws_apply)
            .unwrap();
        assert_eq!(ws_apply.capacity_bytes(), cap_apply);
        for j in 0..nrhs {
            for i in 0..m {
                assert!((rhs_rm[(i, j)] - qtb_ref[(i, j)]).abs() <= 1e-13);
            }
        }
        qr.apply_q_left_in_place(rhs_rm.as_mut(), &mut ws_apply)
            .unwrap();
        assert_eq!(ws_apply.capacity_bytes(), cap_apply);
        for j in 0..nrhs {
            for i in 0..m {
                assert!((rhs_rm[(i, j)] - b[(i, j)]).abs() <= 1e-13);
            }
        }

        // Reusable `UnpivotedQrBuffer` warm-up on zeros -> dense -> rank-deficient -> zeros.
        let mut factor_buf = UnpivotedQrBuffer::new();
        let mut ws_factor = Workspace::new();
        let zero = Mat::<f64>::zeros(m, n);
        UnpivotedQr::factor_into(zero.as_ref(), Par::Seq, &mut factor_buf, &mut ws_factor).unwrap();
        let factor_cap = ws_factor.capacity_bytes();
        let reused =
            UnpivotedQr::factor_into(a.as_ref(), Par::Seq, &mut factor_buf, &mut ws_factor)
                .unwrap();
        assert_eq!(ws_factor.capacity_bytes(), factor_cap);
        assert_eq!(reused.r_factor(), qr.r_factor());
        assert_eq!(reused.r_diag_abs(), qr.r_diag_abs());
    }

    #[test]
    fn extreme_scales_mixed_column_scales_and_fail_closed_errors() {
        // 1. Uniform extreme scales: subnormals, 1e-300, 1e-250, 1e250, 1e300.
        let base = [
            [3.0_f64, 1.0, -2.0],
            [4.0, -2.0, 1.0],
            [0.0, 3.0, 4.0],
            [0.0, 4.0, -1.0],
            [0.0, 0.0, 2.0],
        ];
        for scale in [f64::from_bits(8), 1e-300, 1e-250, 1e250, 1e300] {
            let a = Mat::from_fn(5, 3, |i, j| base[i][j] * scale);
            let qr = UnpivotedQr::factor(a.as_ref()).unwrap();
            let q_full = qr.q_cols(0..5).unwrap();
            assert_orthonormal_columns(q_full.as_ref(), 1e-13);

            // column 0 is [3, 4, 0, 0, 0] * scale -> |R[0, 0]| = 5 * scale.
            assert!((qr.r_diag_abs()[0] - 5.0 * scale).abs() <= 1e-13 * (5.0 * scale));

            // Check `Q * [R; 0] == A` and `Q^T * A == [R; 0]` directly at extreme scale.
            let mut ws = Workspace::new();
            let mut qt_a = a.clone();
            qr.apply_q_transpose_left_in_place(qt_a.as_mut(), &mut ws)
                .unwrap();
            let r = qr.r_factor();
            for j in 0..3 {
                for i in 0..5 {
                    let target = if i < 3 { r[(i, j)] } else { 0.0 };
                    assert!(
                        (qt_a[(i, j)] - target).abs() <= 1e-13 * (10.0 * scale),
                        "scale={scale:e} Q^T A mismatch at ({i},{j}): got {:e} expected {:e}",
                        qt_a[(i, j)],
                        target
                    );
                }
            }
            qr.apply_q_left_in_place(qt_a.as_mut(), &mut ws).unwrap();
            for j in 0..3 {
                for i in 0..5 {
                    assert!(
                        (qt_a[(i, j)] - a[(i, j)]).abs() <= 1e-13 * (10.0 * scale),
                        "scale={scale:e} Q Q^T A mismatch at ({i},{j})"
                    );
                }
            }
        }

        // 2. Mixed column scales spanning 500 decades in both increasing and decreasing order.
        for col_scales in [[1e-250_f64, 1.0, 1e250], [1e250, 1.0, 1e-250]] {
            let a_mix = Mat::from_fn(5, 3, |i, j| base[i][j] * col_scales[j]);
            let qr_mix = UnpivotedQr::factor(a_mix.as_ref()).unwrap();
            let q_thin = qr_mix.q_cols(0..3).unwrap();
            assert_orthonormal_columns(q_thin.as_ref(), 1e-14);
            let q_null = qr_mix.q_cols(3..5).unwrap();
            assert_orthonormal_columns(q_null.as_ref(), 1e-14);

            let r_mix = qr_mix.r_factor();
            for j in 0..3 {
                let s = col_scales[j];
                assert!(qr_mix.r_diag_abs()[j] > 0.5 * s && qr_mix.r_diag_abs()[j] < 20.0 * s);
                // Componentwise column-relative reconstruction `||Q_thin (R[:, j] / s) - A[:, j] / s||_2`.
                let r_col_scaled: Vec<f64> = (0..3).map(|i| r_mix[(i, j)] / s).collect();
                let recon_col = gemv(q_thin.as_ref(), &r_col_scaled).unwrap();
                let mut err_sq = 0.0_f64;
                let mut ref_sq = 0.0_f64;
                for i in 0..5 {
                    let target = base[i][j];
                    let d = recon_col[i] - target;
                    err_sq = d.mul_add(d, err_sq);
                    ref_sq = target.mul_add(target, ref_sq);
                }
                assert!(
                    err_sq.sqrt() <= 1e-13 * ref_sq.sqrt(),
                    "mixed-scale col {j} (scale {s:e}) rel err = {:e}",
                    err_sq.sqrt() / ref_sq.sqrt()
                );
            }
        }

        // 3. Genuine overflow and full-column underflow fail closed with `Error::NumericalInstability`
        // while preserving `rhs` bitwise across single- and multi-column inputs.
        let a_overflow = Mat::from_col_major_slice(&[f64::MAX, f64::MAX], 2, 1).unwrap();
        assert!(matches!(
            UnpivotedQr::factor(a_overflow.as_ref()),
            Err(Error::NumericalInstability { .. })
        ));

        let a_rot = Mat::from_col_major_slice(&[1.0, 1.0], 2, 1).unwrap();
        let qr_rot = UnpivotedQr::factor(a_rot.as_ref()).unwrap();
        let mut rhs_overflow = Mat::from_col_major_slice(&[f64::MAX, f64::MAX], 2, 1).unwrap();
        let rhs_overflow_orig = rhs_overflow.clone();
        let mut ws = Workspace::new();
        assert!(matches!(
            qr_rot.apply_q_transpose_left_in_place(rhs_overflow.as_mut(), &mut ws),
            Err(Error::NumericalInstability { .. })
        ));
        assert_eq!(rhs_overflow, rhs_overflow_orig);
        assert!(matches!(
            qr_rot.apply_q_left_in_place(rhs_overflow.as_mut(), &mut ws),
            Err(Error::NumericalInstability { .. })
        ));
        assert_eq!(rhs_overflow, rhs_overflow_orig);

        // Multi-column atomic preservation when column 0 is valid and column 1 overflows.
        let mut rhs_multi_overflow =
            Mat::from_col_major_slice(&[1.0, 2.0, f64::MAX, f64::MAX], 2, 2).unwrap();
        let rhs_multi_orig = rhs_multi_overflow.clone();
        assert!(matches!(
            qr_rot.apply_q_left_in_place(rhs_multi_overflow.as_mut(), &mut ws),
            Err(Error::NumericalInstability { .. })
        ));
        assert_eq!(rhs_multi_overflow, rhs_multi_orig);
        assert!(matches!(
            qr_rot.apply_q_transpose_left_in_place(rhs_multi_overflow.as_mut(), &mut ws),
            Err(Error::NumericalInstability { .. })
        ));
        assert_eq!(rhs_multi_overflow, rhs_multi_orig);

        // 4. Adversarial regression: near-`f64::MAX` (`2^1023`) mixed with `f64::from_bits(1)` in
        // the same column (audit reproducer `a = ones(9, 1)`, `rhs = [2^1023 x 5, 0 x 3, 2^-1074]^T`,
        // plus multi-reflector `m = 81 > 64` workspace staging path with `0` capacity growth).
        let a_ones9 = Mat::from_fn(9, 1, |_, _| 1.0);
        let qr_ones9 = UnpivotedQr::factor(a_ones9.as_ref()).unwrap();
        let p1023 = crate::pow2_f64(1023);
        let sub_min = f64::from_bits(1);
        let rhs_mixed_span = Mat::from_fn(9, 1, |i, _| {
            if i < 5 {
                p1023
            } else if i == 8 {
                sub_min
            } else {
                0.0
            }
        });
        let rhs_unsub_ref = Mat::from_fn(9, 1, |i, _| if i < 5 { p1023 } else { 0.0 });

        let mut ws_ones9 =
            Workspace::with_capacity_bytes(qr_ones9.q_cols_workspace_bytes(1).unwrap()).unwrap();
        let cap_ones9 = ws_ones9.capacity_bytes();

        for transpose in [false, true] {
            let mut got = rhs_mixed_span.clone();
            let mut expected = rhs_unsub_ref.clone();
            if transpose {
                qr_ones9
                    .apply_q_transpose_left_in_place(got.as_mut(), &mut ws_ones9)
                    .unwrap();
                qr_ones9
                    .apply_q_transpose_left_in_place(expected.as_mut(), &mut ws_ones9)
                    .unwrap();
            } else {
                qr_ones9
                    .apply_q_left_in_place(got.as_mut(), &mut ws_ones9)
                    .unwrap();
                qr_ones9
                    .apply_q_left_in_place(expected.as_mut(), &mut ws_ones9)
                    .unwrap();
            }
            assert_eq!(ws_ones9.capacity_bytes(), cap_ones9);
            for i in 0..9 {
                assert!(got[(i, 0)].is_finite());
                assert_eq!(got[(i, 0)].to_bits(), expected[(i, 0)].to_bits());
            }
            assert!((got[(0, 0)] - (-5.0 / 3.0) * p1023).abs() <= 1e-14 * p1023);
            assert!((got[(1, 0)] - (1.0 / 3.0) * p1023).abs() <= 1e-14 * p1023);
            assert!((got[(8, 0)] - (-2.0 / 3.0) * p1023).abs() <= 1e-14 * p1023);
        }

        // Full-column subnormal underflow on `a = ones(9, 1)` (`[-1/3 * 2^-1074; 9] -> 0.0`)
        // fails closed and preserves multi-column `rhs` bitwise.
        let mut rhs_underflow = Mat::from_fn(9, 2, |i, j| {
            if j == 0 {
                (i + 1) as f64
            } else if i == 0 {
                sub_min
            } else {
                0.0
            }
        });
        let rhs_underflow_orig = rhs_underflow.clone();
        assert!(matches!(
            qr_ones9.apply_q_left_in_place(rhs_underflow.as_mut(), &mut ws_ones9),
            Err(Error::NumericalInstability { .. })
        ));
        assert_eq!(rhs_underflow, rhs_underflow_orig);

        // Also verify factoring `A` itself when a trailing column of `A` mixes `2^1023` and `2^-1074`,
        // and verify `m = 81 > 64` multi-reflector workspace staging (`Q != Q^T`) with 0 growth.
        let a_9x2_mixed = Mat::from_fn(9, 2, |i, j| {
            if j == 0 {
                1.0
            } else if i < 5 {
                p1023
            } else if i == 8 {
                sub_min
            } else {
                0.0
            }
        });
        let qr_9x2_mixed = UnpivotedQr::factor(a_9x2_mixed.as_ref()).unwrap();
        assert!((qr_9x2_mixed.r_factor()[(0, 1)] - (-5.0 / 3.0) * p1023).abs() <= 1e-14 * p1023);

        let m_tall = 81;
        let a_81x2 = Mat::from_fn(
            m_tall,
            2,
            |i, j| if j == 0 { 1.0 } else { (i % 7) as f64 - 3.0 },
        );
        let qr_81x2 = UnpivotedQr::factor(a_81x2.as_ref()).unwrap();
        let mut ws_81 =
            Workspace::with_capacity_bytes(qr_81x2.q_cols_workspace_bytes(2).unwrap()).unwrap();
        let cap_81 = ws_81.capacity_bytes();
        let p1020 = crate::pow2_f64(1020);
        let rhs_81 = Mat::from_fn(m_tall, 2, |i, j| {
            if j == 0 {
                (i + 1) as f64
            } else if i < 10 {
                p1020
            } else if i == m_tall - 1 {
                sub_min
            } else {
                0.0
            }
        });
        let mut rhs_81_work = rhs_81.clone();
        qr_81x2
            .apply_q_left_in_place(rhs_81_work.as_mut(), &mut ws_81)
            .unwrap();
        qr_81x2
            .apply_q_transpose_left_in_place(rhs_81_work.as_mut(), &mut ws_81)
            .unwrap();
        assert_eq!(ws_81.capacity_bytes(), cap_81);
        for i in 0..10 {
            assert!((rhs_81_work[(i, 1)] - p1020).abs() <= 1e-13 * p1020);
        }

        // 5. Near-boundary extreme RHS in `apply_q_left_in_place` / `apply_q_transpose_left_in_place`
        // (outside `2^-900..2^900`, exercising per-column exact power-of-two rescaling) and
        // `UnpivotedQrBuffer` retry safety after validation / overflow errors.
        let qr_345 = UnpivotedQr::factor(
            Mat::from_col_major_slice(&[3.0, 4.0], 2, 1)
                .unwrap()
                .as_ref(),
        )
        .unwrap();
        // For [3, 4]^T, H_0 = [[-0.6, -0.8], [-0.8, 0.6]].
        // Applying Q^T to [3 * min_sub, 4 * min_sub]^T yields [-5 * min_sub, 0]^T exactly.
        let mut sub_rhs =
            Mat::from_col_major_slice(&[f64::from_bits(3), f64::from_bits(4)], 2, 1).unwrap();
        qr_345
            .apply_q_transpose_left_in_place(sub_rhs.as_mut(), &mut ws)
            .unwrap();
        assert_eq!(sub_rhs[(0, 0)], -f64::from_bits(5));
        assert_eq!(sub_rhs[(1, 0)], 0.0);
        qr_345
            .apply_q_left_in_place(sub_rhs.as_mut(), &mut ws)
            .unwrap();
        assert_eq!(sub_rhs[(0, 0)], f64::from_bits(3));
        assert_eq!(sub_rhs[(1, 0)], f64::from_bits(4));

        let big_p2 = crate::pow2_f64(980);
        let mut huge_rhs = Mat::from_col_major_slice(&[3.0 * big_p2, 4.0 * big_p2], 2, 1).unwrap();
        qr_345
            .apply_q_transpose_left_in_place(huge_rhs.as_mut(), &mut ws)
            .unwrap();
        assert!((huge_rhs[(0, 0)] - (-5.0 * big_p2)).abs() <= 1e-14 * (5.0 * big_p2));
        assert!(huge_rhs[(1, 0)].abs() <= 1e-14 * (5.0 * big_p2));

        // 5. Invalid range, dimension mismatch, and non-finite input errors fail closed without
        // corrupting destination buffers, and reusable buffers recover cleanly.
        let a_std = Mat::from_row_major_slice(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], 3, 2).unwrap();
        let qr_std = UnpivotedQr::factor(a_std.as_ref()).unwrap();

        let two = core::hint::black_box(2_usize);
        let reversed = two..1;
        assert!(matches!(
            qr_std.q_cols(reversed.clone()),
            Err(Error::InvalidInput { .. })
        ));
        assert!(matches!(
            qr_std.q_cols(0..4),
            Err(Error::InvalidInput { .. })
        ));
        assert!(matches!(
            qr_std.q_cols(4..4),
            Err(Error::InvalidInput { .. })
        ));

        let mut sentinel_buf = [42.0_f64; 6];
        let out_view = MatMut::from_col_major_slice_mut(&mut sentinel_buf, 3, 2).unwrap();
        assert!(matches!(
            qr_std.q_cols_into(reversed, out_view, &mut ws),
            Err(Error::InvalidInput { .. })
        ));
        assert_eq!(sentinel_buf, [42.0; 6]);

        let wrong_rows = MatMut::from_col_major_slice_mut(&mut sentinel_buf[..4], 2, 2).unwrap();
        assert!(matches!(
            qr_std.q_cols_into(0..2, wrong_rows, &mut ws),
            Err(Error::DimensionMismatch { .. })
        ));
        assert_eq!(sentinel_buf, [42.0; 6]);

        let wrong_cols = MatMut::from_col_major_slice_mut(&mut sentinel_buf[..3], 3, 1).unwrap();
        assert!(matches!(
            qr_std.q_cols_into(0..2, wrong_cols, &mut ws),
            Err(Error::DimensionMismatch { .. })
        ));
        assert_eq!(sentinel_buf, [42.0; 6]);

        let mut bad_rhs_rows = [7.0_f64; 4];
        assert!(matches!(
            qr_std.apply_q_left_in_place(
                MatMut::from_col_major_slice_mut(&mut bad_rhs_rows, 2, 2).unwrap(),
                &mut ws,
            ),
            Err(Error::DimensionMismatch { .. })
        ));
        assert!(matches!(
            qr_std.apply_q_transpose_left_in_place(
                MatMut::from_col_major_slice_mut(&mut bad_rhs_rows, 2, 2).unwrap(),
                &mut ws,
            ),
            Err(Error::DimensionMismatch { .. })
        ));
        assert_eq!(bad_rhs_rows, [7.0; 4]);

        let mut retry_buf = UnpivotedQrBuffer::new();
        for non_finite in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let mut bad_a = a_std.clone();
            bad_a[(1, 1)] = non_finite;
            assert_eq!(
                UnpivotedQr::factor(bad_a.as_ref()).unwrap_err(),
                Error::NonFiniteInput {
                    name: "a".to_owned(),
                    index: 4,
                }
            );
            assert_eq!(
                UnpivotedQr::factor_into(bad_a.as_ref(), Par::Seq, &mut retry_buf, &mut ws)
                    .unwrap_err(),
                Error::NonFiniteInput {
                    name: "a".to_owned(),
                    index: 4,
                }
            );

            let mut bad_rhs = [1.0_f64, 2.0, non_finite, 4.0, 5.0, 6.0];
            let orig_bits = bad_rhs.map(f64::to_bits);
            assert_eq!(
                qr_std
                    .apply_q_left_in_place(
                        MatMut::from_col_major_slice_mut(&mut bad_rhs, 3, 2).unwrap(),
                        &mut ws,
                    )
                    .unwrap_err(),
                Error::NonFiniteInput {
                    name: "rhs".to_owned(),
                    index: 2,
                }
            );
            assert_eq!(bad_rhs.map(f64::to_bits), orig_bits);

            assert_eq!(
                qr_std
                    .apply_q_transpose_left_in_place(
                        MatMut::from_col_major_slice_mut(&mut bad_rhs, 3, 2).unwrap(),
                        &mut ws,
                    )
                    .unwrap_err(),
                Error::NonFiniteInput {
                    name: "rhs".to_owned(),
                    index: 2,
                }
            );
            assert_eq!(bad_rhs.map(f64::to_bits), orig_bits);
        }

        // Recover `retry_buf` after `NumericalInstability` as well.
        assert!(matches!(
            UnpivotedQr::factor_into(a_overflow.as_ref(), Par::Seq, &mut retry_buf, &mut ws),
            Err(Error::NumericalInstability { .. })
        ));
        let recovered =
            UnpivotedQr::factor_into(a_std.as_ref(), Par::Seq, &mut retry_buf, &mut ws).unwrap();
        assert_eq!(recovered.r_factor(), qr_std.r_factor());
        assert_eq!(recovered.r_diag_abs(), qr_std.r_diag_abs());

        // Workspace byte overflow check.
        assert!(matches!(
            qr_std.q_cols_workspace_bytes(usize::MAX),
            Err(Error::AllocationFailed { .. })
        ));
    }

    #[test]
    #[cfg(not(miri))]
    fn tall_strip_panel_matches_parallel_and_thin_reconstruction() {
        // `m = 16_417 >= 16_384` exercises cache-strip blocking (`strip_width = 8`) in sequential
        // mode and `0`-ULP parity against `Par::Threads(4)`.
        let (m, n) = (16_417, 11);
        let a = Mat::from_fn(m, n, |i, j| {
            if j == 4 {
                0.0
            } else {
                let v = (((i * 79 + j * 13 + i * j * 3) % 257) as f64 - 128.0) / 1024.0;
                if i == j { v + 8.0 } else { v }
            }
        });
        let seq = UnpivotedQr::factor_with_par(a.as_ref(), Par::Seq).unwrap();
        let thr = UnpivotedQr::factor_with_par(a.as_ref(), Par::Threads(4)).unwrap();
        assert_eq!(seq.r_diag_abs()[4], 0.0);
        for (x, y) in seq
            .r_factor()
            .try_as_col_major_slice()
            .unwrap()
            .iter()
            .zip(thr.r_factor().try_as_col_major_slice().unwrap())
        {
            assert_eq!(x.to_bits(), y.to_bits());
        }
        let q_thin = seq.q_cols(0..n).unwrap();
        assert_orthonormal_columns(q_thin.as_ref(), 1e-13);
        let recon = gemm(q_thin.as_ref(), seq.r_factor(), Par::Seq).unwrap();
        for j in 0..n {
            for i in [0, 4, 10, 8192, m - 1] {
                assert!((recon[(i, j)] - a[(i, j)]).abs() <= 1e-12);
            }
        }
    }
}
