//! Thin Singular Value Decomposition ($A = U \Sigma V^\top$, [`ThinSvd`]) with built-in exact
//! power-of-two equilibration, tall-skinny / wide blocked compact-WY QR pre-reduction, blocked
//! Golub–Kahan Householder bidiagonalization (`dgebrd` + `dlabrd`), Demmel–Kahan zero-shift
//! implicit QR iteration (`bidiag_svd_qr`, `dbdsqr`-equivalent, $\min(m, n) < 128$), and
//! Gu–Eisenstat Divide-and-Conquer bidiagonal SVD (`bidiag_svd_dc`, `dbdsdc`-equivalent,
//! $\min(m, n) \ge 128$).
//!
//! - **Extreme-scale power-of-two equilibration:** Inputs spanning IEEE-754 subnormals
//!   (`f64::from_bits(1)`) through `1e308` are pre-shifted by an exact power of two (`0`-ULP
//!   mantissa preservation) before factorization and unscaled afterward, failing closed with
//!   [`Error::NumericalInstability`] if any rescaled singular value overflows `f64::MAX`.
//! - **Short matrices:** If both dimensions are at most 64, store Householder vectors
//!   in the two output bases and expand them in place before bidiagonal QR iteration.
//! - **Fast $O(m n^2)$ / $O(n m^2)$ rectangular pre-reduction:** For larger inputs with $m \ge 1.6 n$ (or
//!   $n \ge 1.6 m$ via transpose duality), reduces to an $n \times n$ (or $m \times m$) upper
//!   triangle $R$ via blocked BLAS-3 compact-WY QR before bidiagonalization and multiplies
//!   $U = Q_1 U_R$ without materializing $m \times m$ $Q$.
//! - **Automatic two-wave bidiagonal dispatch:** Dispatches $\min(m, n) < 128$ (and D&C leaf
//!   subproblems of up to 32 entries) to `bidiag_svd_qr` and $\min(m, n) \ge 128$ to `bidiag_svd_dc`.

mod bidiag;
mod buffer;
mod dc;
#[cfg(test)]
mod dc_tests;
mod midpoint;
mod qr_iter;
mod range;
mod refine;
mod sbr;
mod secular;
mod triangular;

pub use buffer::ThinSvdBuffer;

pub(crate) use buffer::{svd_values_only_into, svd_values_only_workspace_bytes};
pub(crate) use dc::{SVD_DC_THRESHOLD, bidiag_svd_dc};
pub(crate) use qr_iter::bidiag_svd_qr;

use linearspan_blas::blas1::ordered_dot;
use linearspan_core::{
    Col, ColMut, ColRef, Error, Execution, Mat, MatMut, MatRef, Par, Result, Workspace,
    auto_factor_par, auto_gemm_par, validate_finite_mat_named, validate_finite_slice_named,
};

use crate::{centered_rhs_shift, exceeds_rel_threshold, ilog2_floor_pos, scale_by_pow2_exp};

/// Scale `v` by $2^{\text{exp}}$ for an arbitrary `i64` exponent without `i32` wraparound.
#[inline]
pub(super) fn scale_by_pow2_i64(v: f64, exp: i64) -> f64 {
    scale_by_pow2_exp(v, exp.clamp(-3000, 3000) as i32)
}

// Single-pass finiteness + magnitude-bounds scan using IEEE-754 integer magnitude ordering.
// Returns `None` if any non-finite value is present (caller replays canonical validation).
pub(super) fn scan_finite_and_bounds(a: MatRef<'_, f64>) -> Option<(f64, f64)> {
    const EXP_INF: u64 = 0x7ff0_0000_0000_0000;
    const ABS_MASK: u64 = 0x7fff_ffff_ffff_ffff;
    let scan = |s: &[f64], lo: &mut u64, hi: &mut u64| {
        let (chunks, tail) = s.as_chunks::<8>();
        let (mut l, mut h) = ([*lo; 8], [*hi; 8]);
        for ch in chunks {
            for i in 0..8 {
                let v = ch[i].to_bits() & ABS_MASK;
                if v != 0 && v < l[i] {
                    l[i] = v;
                }
                if v > h[i] {
                    h[i] = v;
                }
            }
        }
        *lo = l.into_iter().fold(*lo, u64::min);
        *hi = h.into_iter().fold(*hi, u64::max);
        for &x in tail {
            let v = x.to_bits() & ABS_MASK;
            if v != 0 && v < *lo {
                *lo = v;
            }
            if v > *hi {
                *hi = v;
            }
        }
    };
    let (mut lo, mut hi) = (u64::MAX, 0_u64);
    if let Some(flat) = a
        .try_as_col_major_slice()
        .or_else(|| a.try_as_row_major_slice())
    {
        scan(flat, &mut lo, &mut hi);
    } else if let Some((data, stride)) = a.try_strided_col_major() {
        for j in 0..a.ncols() {
            scan(&data[j * stride..j * stride + a.nrows()], &mut lo, &mut hi);
        }
    } else if let Some((data, stride)) = a.try_strided_row_major() {
        for i in 0..a.nrows() {
            scan(&data[i * stride..i * stride + a.ncols()], &mut lo, &mut hi);
        }
    } else {
        for j in 0..a.ncols() {
            for i in 0..a.nrows() {
                let v = a[(i, j)].to_bits() & ABS_MASK;
                if v != 0 && v < lo {
                    lo = v;
                }
                if v > hi {
                    hi = v;
                }
            }
        }
    }
    if hi >= EXP_INF {
        return None;
    }
    let min_nz = if lo == u64::MAX {
        f64::INFINITY
    } else {
        f64::from_bits(lo)
    };
    Some((min_nz, f64::from_bits(hi)))
}

/// Overflow-free integer check for $m \ge 1.6 n$ ($5 m \ge 8 n$).
#[inline]
pub(super) const fn should_qr_prereduce(m: usize, n: usize) -> bool {
    m > n && (m / n >= 2 || 5 * (m - n) >= 3 * n)
}

/// Validate an optional relative singular-value tolerance (`None` -> `max(m, n) * f64::EPSILON`).
#[inline]
fn resolve_opt_rel_tol(name: &str, tol: Option<f64>, nrows: usize, ncols: usize) -> Result<f64> {
    match tol {
        Some(t) => {
            if !t.is_finite() {
                return Err(Error::NonFiniteInput {
                    name: name.to_owned(),
                    index: 0,
                });
            }
            if t < 0.0 {
                return Err(Error::InvalidInput {
                    detail: format!("`{name}` must be non-negative, got {t}"),
                });
            }
            Ok(t)
        }
        None => Ok((nrows.max(ncols) as f64) * f64::EPSILON),
    }
}

// Two binary64 factors with exponents >= -459 lie on a grid of step
// 2^-511 or coarser. Products and any cancellation thus retain at least
// the normal-range grid 2^-1022. The upper bound also leaves room to
// accumulate every term of an addressable column without overflow.
const PROJECTION_LIMIT: i32 = 459;

/// Keep all nonzero RHS entries normal, with room for a column dot
/// product. A wider column uses independent exponents for the modes.
#[inline]
fn rhs_col_shift(b: MatRef<'_, f64>, col: usize) -> Option<i32> {
    let mut min_e = i32::MAX;
    let mut max_e = i32::MIN;
    for i in 0..b.nrows() {
        let av = b[(i, col)].abs();
        if av > 0.0 {
            let e = ilog2_floor_pos(av);
            min_e = min_e.min(e);
            max_e = max_e.max(e);
        }
    }
    if max_e == i32::MIN {
        return Some(0);
    }
    let (lo, hi) = (-PROJECTION_LIMIT - min_e, PROJECTION_LIMIT - max_e);
    (lo <= hi).then(|| centered_rhs_shift(min_e, max_e).clamp(lo, hi))
}

/// Thin Singular Value Decomposition $A = U \Sigma V^\top$ of an $m \times n$ real matrix ($k = \min(m, n)$),
/// with $U \in \mathbb{R}^{m \times k}$, $V \in \mathbb{R}^{n \times k}$, and non-negative singular
/// values sorted in non-increasing order ($\sigma_0 \ge \sigma_1 \ge \dots \ge \sigma_{k-1} \ge 0$).
#[derive(Debug, Clone)]
pub struct ThinSvd {
    u: Mat<f64>,
    v: Mat<f64>,
    s: Vec<f64>,
    nrows: usize,
    ncols: usize,
}

impl ThinSvd {
    /// Compute the thin SVD $A = U \Sigma V^\top$ of `a` with automatic FLOP- and
    /// outer-Rayon-aware parallelism dispatch.
    ///
    /// Rank-deficient inputs are valid. The factor stores all computed
    /// singular values. Choose a relative cutoff when calling [`Self::rank`],
    /// [`Self::solve_ls`] or [`Self::pinv`]. A zero cutoff retains every
    /// positive value, which can amplify noise when solving a system.
    ///
    /// # Errors
    ///
    /// Empty or non-finite inputs return [`Error::InvalidInput`] or
    /// [`Error::NonFiniteInput`]. A non-finite intermediate, overflow or
    /// detected loss of a nonzero singular value to underflow returns
    /// [`Error::NumericalInstability`]. Other failures include
    /// [`Error::ConvergenceFailure`] and [`Error::AllocationFailed`].
    ///
    /// # Examples
    ///
    /// Inspect a small singular value even when the default solve would
    /// discard its direction.
    ///
    /// ```
    /// use linearspan_core::Mat;
    /// use linearspan_dense::ThinSvd;
    /// # fn main() -> linearspan_core::Result<()> {
    /// let a = Mat::from_row_major_slice(&[
    ///     1., 0.,    0.,
    ///     1., 1e-24, 0.,
    ///     1., 1.,    1.,
    /// ], 3, 3)?;
    /// let svd = ThinSvd::factor_thin(a.as_ref())?;
    /// assert_eq!(svd.rank(None)?, 2);
    /// assert_eq!(svd.rank(Some(0.))?, 3);
    /// assert!((svd.singular_values()[2] / 5e-25 - 1.).abs() < 1e-13);
    /// # Ok(())
    /// # }
    /// ```
    pub fn factor_thin(a: MatRef<'_, f64>) -> Result<Self> {
        Self::factor_thin_with_par(a, auto_factor_par(a.nrows(), a.ncols()))
    }

    /// Compute the thin SVD $A = U \Sigma V^\top$ of `a` using an explicit parallelism policy `par`.
    ///
    /// # Errors
    ///
    /// Same error conditions as [`Self::factor_thin`].
    pub fn factor_thin_with_par(a: MatRef<'_, f64>, par: Par) -> Result<Self> {
        let mut out = ThinSvdBuffer::default();
        // Long panels submit two GEMVs per reflector pair. Enter the pool
        // once, as callers of the reusable interface can do with with_batch.
        if a.nrows().min(a.ncols()) >= bidiag::PAR_GEMV_MIN && par.partition_budget() > 1 {
            par.with_batch(|batch| batch.run(|p| out.compute(a, p, &mut Workspace::new(), false)))?;
        } else {
            out.compute(a, par, &mut Workspace::new(), false)?;
        }
        Ok(out.factor)
    }

    /// Compute a thin SVD in `out`, reusing both bases and the singular values
    /// across calls. A zero matrix also prepares storage for the same shape and
    /// execution policy. The returned factor borrows `out`, leaving `ws` free
    /// for solves.
    ///
    /// For a parallel loop, call [`Par::with_batch`] once and pass its token
    /// to every factorization, including warm-up. Submitting separate calls
    /// to the thread pool can allocate even with a warmed workspace.
    ///
    /// # Errors
    ///
    /// Same errors as [`Self::factor_thin`]. After an error the buffer can be reused.
    pub fn factor_thin_into<'a, 'exec>(
        a: MatRef<'_, f64>,
        par: impl Into<Execution<'exec>>,
        out: &'a mut ThinSvdBuffer,
        ws: &mut Workspace,
    ) -> Result<&'a Self> {
        par.into().run(|par| out.compute(a, par, ws, true))?;
        Ok(&out.factor)
    }

    /// Compute only the non-negative singular values of `a` in non-increasing (descending) order
    /// ($\sigma_0 \ge \sigma_1 \ge \dots \ge \sigma_{k-1} \ge 0$, $k = \min(m, n)$) with automatic
    /// parallelism dispatch.
    ///
    /// Skips left/right singular-vector accumulation completely and automatically dispatches
    /// $\min(m, n) \ge 256$ to two-stage Successive Band Reduction (SBR) while preserving exact
    /// power-of-two equilibration, rectangular QR pre-reduction ($m \ge 1.6 n$ / $n \ge 1.6 m$),
    /// isolated triangular certification, and `0`-ULP `1T == NT` determinism.
    ///
    /// # Errors
    ///
    /// Same error conditions as [`Self::factor_thin`].
    ///
    /// # Examples
    ///
    /// ```
    /// use linearspan_core::MatRef;
    /// use linearspan_dense::ThinSvd;
    /// # fn main() -> linearspan_core::Result<()> {
    /// let a = MatRef::from_row_major_slice(&[3.0, 0.0, 0.0, 4.0, 0.0, 0.0], 3, 2)?;
    /// let svals = ThinSvd::singular_values_only(a)?;
    /// assert!((svals[0] - 4.0).abs() <= 1e-14);
    /// assert!((svals[1] - 3.0).abs() <= 1e-14);
    /// # Ok(())
    /// # }
    /// ```
    pub fn singular_values_only(a: MatRef<'_, f64>) -> Result<Vec<f64>> {
        Self::singular_values_only_with_par(a, auto_factor_par(a.nrows(), a.ncols()))
    }

    /// Compute only the non-negative singular values of `a` in non-increasing order using an
    /// explicit parallelism policy `par`.
    ///
    /// # Errors
    ///
    /// Same error conditions as [`Self::factor_thin`].
    pub fn singular_values_only_with_par(a: MatRef<'_, f64>, par: Par) -> Result<Vec<f64>> {
        let (m, n) = a.shape();
        if a.is_empty() {
            return Err(Error::InvalidInput {
                detail: format!(
                    "ThinSvd::singular_values_only: matrix must be non-empty, got {m}x{n}"
                ),
            });
        }
        let k = m.min(n);
        let mut out = Vec::new();
        crate::reuse::resize(&mut out, k, 0.0)?;
        let mut ws = Workspace::new();
        if k >= bidiag::PAR_GEMV_MIN && par.partition_budget() > 1 {
            par.with_batch(|batch| {
                Self::singular_values_only_into_with_par(a, &mut out, batch, &mut ws)
            })?;
        } else {
            Self::singular_values_only_into_with_par(a, &mut out, par, &mut ws)?;
        }
        Ok(out)
    }

    /// Compute only the singular values of `a` into `out_singular_values` (length $\min(m, n)$)
    /// using automatic parallelism dispatch and reusable scratch `ws`.
    ///
    /// Any error leaves `out_singular_values` untouched. For strictly zero heap allocations in a
    /// parallel loop, prefer [`Self::singular_values_only_into_with_par`] inside
    /// [`Par::with_batch`].
    ///
    /// # Errors
    ///
    /// Same error conditions as [`Self::factor_thin`], plus [`Error::DimensionMismatch`] if
    /// `out_singular_values.len() != a.nrows().min(a.ncols())`.
    pub fn singular_values_only_into(
        a: MatRef<'_, f64>,
        out_singular_values: &mut [f64],
        ws: &mut Workspace,
    ) -> Result<()> {
        Self::singular_values_only_into_with_par(
            a,
            out_singular_values,
            auto_factor_par(a.nrows(), a.ncols()),
            ws,
        )
    }

    /// Compute only the singular values of `a` into `out_singular_values` (length $\min(m, n)$)
    /// using an explicit [`Execution`] policy (`Par` or [`Par::with_batch`] token) and reusable
    /// `ws` (`0` heap allocations after warm-up or [`Self::singular_values_only_workspace_bytes`]
    /// sizing).
    ///
    /// Any error leaves `out_singular_values` untouched.
    ///
    /// # Errors
    ///
    /// Same error conditions as [`Self::singular_values_only_into`].
    pub fn singular_values_only_into_with_par<'exec>(
        a: MatRef<'_, f64>,
        out_singular_values: &mut [f64],
        par: impl Into<Execution<'exec>>,
        ws: &mut Workspace,
    ) -> Result<()> {
        svd_values_only_into(a, out_singular_values, par, ws)
    }

    /// Sufficient 64-byte aligned [`Workspace`] capacity in bytes for
    /// [`Self::singular_values_only_into`] / [`Self::singular_values_only_into_with_par`] on an
    /// `nrows x ncols` matrix under execution policy `par`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::AllocationFailed`] if the required byte count overflows `usize`.
    pub fn singular_values_only_workspace_bytes<'exec>(
        nrows: usize,
        ncols: usize,
        par: impl Into<Execution<'exec>>,
    ) -> Result<usize> {
        svd_values_only_workspace_bytes(nrows, ncols, par)
    }

    /// Number of rows $m$ of the factored matrix.
    #[inline]
    #[must_use]
    pub const fn nrows(&self) -> usize {
        self.nrows
    }

    /// Number of columns $n$ of the factored matrix.
    #[inline]
    #[must_use]
    pub const fn ncols(&self) -> usize {
        self.ncols
    }

    /// Thin left singular vector matrix $U \in \mathbb{R}^{m \times k}$ ($k = \min(m, n)$,
    /// $U^\top U = I_k$).
    #[inline]
    #[must_use]
    pub fn u(&self) -> MatRef<'_, f64> {
        self.u.as_ref()
    }

    /// Thin right singular vector matrix $V \in \mathbb{R}^{n \times k}$ ($k = \min(m, n)$,
    /// $V^\top V = I_k$, satisfying $A = U \Sigma V^\top$).
    #[inline]
    #[must_use]
    pub fn v(&self) -> MatRef<'_, f64> {
        self.v.as_ref()
    }

    /// Non-negative singular values sorted in non-increasing order
    /// ($\sigma_0 \ge \sigma_1 \ge \dots \ge \sigma_{k-1} \ge 0$, length $k = \min(m, n)$).
    #[inline]
    #[must_use]
    pub fn singular_values(&self) -> &[f64] {
        &self.s
    }

    /// Numerical rank counting singular values strictly exceeding
    /// $\tau_{\text{rel}} \cdot \sigma_{\max}$ (evaluated in normalized power-of-two coordinates so
    /// subnormal spectra never suffer threshold underflow).
    ///
    /// When `tol` is `None`, defaults to $\tau_{\text{rel}} = \max(m, n) \cdot \varepsilon_{\text{mach}}$.
    ///
    /// # Errors
    ///
    /// Returns [`Error::NonFiniteInput`] if `tol` is `NaN` or `±Inf`, or [`Error::InvalidInput`]
    /// if `tol < 0.0`.
    pub fn rank(&self, tol: Option<f64>) -> Result<usize> {
        let rel = resolve_opt_rel_tol("tol", tol, self.nrows, self.ncols)?;
        let s_max = self.s.first().copied().unwrap_or(0.0);
        if s_max <= 0.0 {
            return Ok(0);
        }
        Ok(self
            .s
            .iter()
            .filter(|&&sv| exceeds_rel_threshold(sv, rel, s_max))
            .count())
    }

    /// Spectral 2-norm condition number $\kappa_2(A) = \sigma_{\max} / \sigma_{\min}$
    /// (`f64::INFINITY` if singular, zero, or overflowing `f64::MAX`).
    #[must_use]
    pub fn condition_number(&self) -> f64 {
        let (Some(&s_max), Some(&s_min)) = (self.s.first(), self.s.last()) else {
            return f64::INFINITY;
        };
        if s_max <= 0.0 || s_min <= 0.0 {
            return f64::INFINITY;
        }
        // Normalize exponents before dividing so subnormal `(2^-1070 / 2^-1074)` computes exact `16.0`.
        let max_e = ilog2_floor_pos(s_max);
        let min_e = ilog2_floor_pos(s_min);
        let ratio_mant = scale_by_pow2_exp(s_max, -max_e) / scale_by_pow2_exp(s_min, -min_e);
        scale_by_pow2_i64(ratio_mant, i64::from(max_e) - i64::from(min_e))
    }

    /// Minimum-$\ell_2$-norm least-squares solution $x = V_r \Sigma_r^{-1} U_r^\top b$ for a single
    /// RHS column vector `b`, truncating singular values $\le \tau_{\text{rel}} \cdot \sigma_{\max}$.
    ///
    /// Uses exact power-of-two windows. When a shared window cannot
    /// preserve the retained modes, projects each one with its own binary
    /// exponent. Returns [`Error::NumericalInstability`] for range failure,
    /// including a nonzero component rounding to zero in the scaled sum.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`] if `b.len() != self.nrows()`,
    /// [`Error::NonFiniteInput`] if `b` or `tol` contains non-finite values,
    /// [`Error::InvalidInput`] if `tol < 0.0`, or [`Error::AllocationFailed`] /
    /// [`Error::NumericalInstability`].
    pub fn solve_ls(&self, b: ColRef<'_, f64>, tol: Option<f64>) -> Result<Col<f64>> {
        let mut out = Col::<f64>::try_zeros(self.ncols)?;
        let mut ws = Workspace::new();
        self.solve_ls_into(b, tol, out.as_mut(), &mut ws)?;
        Ok(out)
    }

    /// Zero-allocation [`Workspace`] variant of [`Self::solve_ls`] (`0` heap allocations after
    /// warm-up).
    ///
    /// # Errors
    ///
    /// Same error conditions as [`Self::solve_ls`], plus [`Error::DimensionMismatch`] if
    /// `out.len() != self.ncols()`.
    pub fn solve_ls_into(
        &self,
        b: ColRef<'_, f64>,
        tol: Option<f64>,
        mut out: ColMut<'_, f64>,
        ws: &mut Workspace,
    ) -> Result<()> {
        validate_finite_slice_named("b", b.as_slice())?;
        self.solve_ls_mat_into(b.as_mat(), tol, out.as_mat_mut(), Par::Seq, ws)
    }

    /// Minimum-Frobenius-norm multi-RHS least-squares solution $X = V_r \Sigma_r^{-1} U_r^\top B$.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`] if `b.nrows() != self.nrows()`,
    /// [`Error::NonFiniteInput`] if `b` or `tol` contains non-finite values,
    /// [`Error::InvalidInput`] if `tol < 0.0`, or [`Error::AllocationFailed`] /
    /// [`Error::NumericalInstability`].
    pub fn solve_ls_mat(&self, b: MatRef<'_, f64>, tol: Option<f64>) -> Result<Mat<f64>> {
        if b.nrows() != self.nrows {
            return Err(Error::DimensionMismatch {
                context: "ThinSvd::solve_ls_mat rhs rows".to_owned(),
                expected: self.nrows,
                actual: b.nrows(),
            });
        }
        let mut out = Mat::<f64>::try_zeros(self.ncols, b.ncols())?;
        let par = auto_gemm_par(self.ncols, b.ncols(), self.s.len());
        let mut ws = Workspace::new();
        self.solve_ls_mat_into(b, tol, out.as_mut(), par, &mut ws)?;
        Ok(out)
    }

    /// Zero-allocation [`Workspace`] variant of [`Self::solve_ls_mat`] (`0` heap allocations after
    /// warm-up).
    ///
    /// Note: `_par` is currently ignored and the computation executes sequentially.
    ///
    /// # Errors
    ///
    /// Same error conditions as [`Self::solve_ls_mat`], plus [`Error::DimensionMismatch`] if
    /// `out.shape() != (self.ncols(), b.ncols())`.
    pub fn solve_ls_mat_into(
        &self,
        b: MatRef<'_, f64>,
        tol: Option<f64>,
        out: MatMut<'_, f64>,
        _par: Par,
        ws: &mut Workspace,
    ) -> Result<()> {
        Self::check_ls_buffers(self.nrows, self.ncols, b, &out)?;
        self.solve_ls_validated(b, self.rank(tol)?, out, ws)
    }

    fn check_ls_buffers(
        m: usize,
        n: usize,
        b: MatRef<'_, f64>,
        out: &MatMut<'_, f64>,
    ) -> Result<()> {
        let nrhs = b.ncols();
        if b.nrows() != m {
            return Err(Error::DimensionMismatch {
                context: "ThinSvd::solve_ls_mat_into rhs rows".to_owned(),
                expected: m,
                actual: b.nrows(),
            });
        }
        if out.nrows() != n {
            return Err(Error::DimensionMismatch {
                context: "ThinSvd::solve_ls_mat_into out rows".to_owned(),
                expected: n,
                actual: out.nrows(),
            });
        }
        if out.ncols() != nrhs {
            return Err(Error::DimensionMismatch {
                context: "ThinSvd::solve_ls_mat_into out cols".to_owned(),
                expected: nrhs,
                actual: out.ncols(),
            });
        }
        validate_finite_mat_named("b", b)
    }

    fn ls_workspace_bytes(&self) -> Result<usize> {
        let b_bytes = Workspace::bytes_for::<f64>(self.nrows)?;
        let y_bytes = Workspace::bytes_for::<f64>(self.s.len())?;
        let x_bytes = Workspace::bytes_for::<f64>(self.ncols)?;
        b_bytes
            .checked_add(y_bytes)
            .and_then(|acc| acc.checked_add(x_bytes))
            .ok_or(Error::AllocationFailed {
                bytes: usize::MAX,
                align: 64,
            })
    }

    fn solve_ls_validated(
        &self,
        b: MatRef<'_, f64>,
        r: usize,
        mut out: MatMut<'_, f64>,
        ws: &mut Workspace,
    ) -> Result<()> {
        let (m, n, nrhs) = (self.nrows, self.ncols, b.ncols());
        if nrhs == 0 {
            return Ok(());
        }
        if r == 0 {
            out.fill(0.0);
            return Ok(());
        }

        let k = self.s.len();
        let need_bytes = self.ls_workspace_bytes()?;
        let frame = ws.try_scope(need_bytes)?;
        let (b_buf, f1) = frame.try_alloc::<f64>(m)?;
        let (y_buf, f2) = f1.try_alloc::<f64>(k)?;
        let (x_buf, _) = f2.try_alloc::<f64>(n)?;

        let u_r = self.u.as_ref().subcols(0, r)?;
        let v_r = self.v.as_ref().subcols(0, r)?;

        // The two bases are owned, packed columns. Only retained directions
        // can shrink either projection below the normal range. A nonzero
        // component lost in U^T b could grow back after division by sigma.
        let tiny = |basis: MatRef<'_, f64>| {
            const MIN: u64 = ((1023 - PROJECTION_LIMIT) as u64) << 52;
            basis.as_storage_slice().iter().fold(false, |found, &v| {
                found | (v.abs().to_bits().wrapping_sub(1) < MIN - 1)
            })
        };
        let wide = self.needs_split_exponents(r) || tiny(u_r) || tiny(v_r);
        'columns: for col in 0..nrhs {
            let Some(b_shift) = rhs_col_shift(b, col).filter(|_| !wide) else {
                self.solve_separate_exponents(b, col, &mut y_buf[..r], b_buf, &mut out)?;
                continue;
            };
            for (i, slot) in b_buf.iter_mut().enumerate() {
                *slot = scale_by_pow2_exp(b[(i, col)], b_shift);
            }
            if b_buf.iter().all(|&value| value == 0.0) {
                for i in 0..n {
                    out[(i, col)] = 0.0;
                }
                continue;
            }

            let y_r = &mut y_buf[..r];
            range::project(u_r.transpose(), b_buf, y_r)?;

            let mut min_z_exp = i64::MAX;
            let mut max_z_exp = i64::MIN;
            for (j, yj) in y_r.iter_mut().enumerate() {
                let y_val = *yj;
                if y_val != 0.0 {
                    let e_sv = ilog2_floor_pos(self.s[j]);
                    let m_sv = scale_by_pow2_exp(self.s[j], -e_sv);
                    let q_j = y_val / m_sv;
                    if !q_j.is_normal() {
                        self.solve_separate_exponents(b, col, y_r, b_buf, &mut out)?;
                        continue 'columns;
                    }
                    *yj = q_j;
                    let e_z = i64::from(ilog2_floor_pos(q_j.abs())) - i64::from(e_sv);
                    min_z_exp = min_z_exp.min(e_z);
                    max_z_exp = max_z_exp.max(e_z);
                }
            }

            if max_z_exp == i64::MIN {
                for i in 0..n {
                    out[(i, col)] = 0.0;
                }
                continue;
            }

            let ideal_z_shift = -((min_z_exp + max_z_exp) / 2);
            let hi_z_cap = i64::from(PROJECTION_LIMIT) - max_z_exp;
            let lo_z_cap = -i64::from(PROJECTION_LIMIT) - min_z_exp;
            if lo_z_cap > hi_z_cap {
                self.solve_separate_exponents(b, col, y_r, b_buf, &mut out)?;
                continue;
            }
            let z_shift = ideal_z_shift.clamp(lo_z_cap, hi_z_cap);

            for (j, qj) in y_r.iter_mut().enumerate() {
                if *qj != 0.0 {
                    let e_sv = i64::from(ilog2_floor_pos(self.s[j]));
                    *qj = scale_by_pow2_i64(*qj, -e_sv + z_shift);
                }
            }

            range::project(v_r, y_r, x_buf)?;

            let total_unscale = -z_shift - i64::from(b_shift);
            let mut any_nonzero_x = false;
            for (i, &xv) in x_buf.iter().enumerate() {
                let val = scale_by_pow2_i64(xv, total_unscale);
                if !val.is_finite() || (val == 0.0 && xv != 0.0) {
                    self.solve_separate_exponents(b, col, y_r, b_buf, &mut out)?;
                    continue 'columns;
                }
                let clean = if val == 0.0 { 0.0 } else { val };
                if clean != 0.0 {
                    any_nonzero_x = true;
                }
                out[(i, col)] = clean;
            }

            if !any_nonzero_x {
                self.solve_separate_exponents(b, col, y_r, b_buf, &mut out)?;
            }
        }

        Ok(())
    }

    /// Compute the Moore–Penrose pseudoinverse $A^+ = V_r \Sigma_r^{-1} U_r^\top \in \mathbb{R}^{n \times m}$,
    /// truncating singular values $\le \tau_{\text{rel}} \cdot \sigma_{\max}$.
    ///
    /// When `tol` is `None`, defaults to $\tau_{\text{rel}} = \max(m, n) \cdot \varepsilon_{\text{mach}}$.
    ///
    /// # Errors
    ///
    /// Returns [`Error::NonFiniteInput`] if `tol` is non-finite, [`Error::InvalidInput`] if
    /// `tol < 0.0`, [`Error::AllocationFailed`] on allocation failure, or
    /// [`Error::NumericalInstability`] if $A^+$ overflows `f64::MAX`, underflows completely,
    /// or a nonzero entry in the separate-exponent path rounds to zero.
    pub fn pinv(&self, tol: Option<f64>) -> Result<Mat<f64>> {
        let mut out = Mat::<f64>::try_zeros(self.ncols, self.nrows)?;
        let par = auto_gemm_par(self.ncols, self.nrows, self.s.len());
        let mut ws = Workspace::new();
        self.pinv_into(tol, out.as_mut(), par, &mut ws)?;
        Ok(out)
    }

    /// Compute $A^+ = V_r \Sigma_r^{-1} U_r^\top$ into `out` ($n \times m$) using a reusable
    /// [`Workspace`] (`0` heap allocations after warm-up).
    ///
    /// Note: `_par` is currently ignored and the computation executes sequentially.
    ///
    /// # Errors
    ///
    /// Same error conditions as [`Self::pinv`], plus [`Error::DimensionMismatch`] if
    /// `out.shape() != (self.ncols(), self.nrows())`.
    pub fn pinv_into(
        &self,
        tol: Option<f64>,
        mut out: MatMut<'_, f64>,
        _par: Par,
        ws: &mut Workspace,
    ) -> Result<()> {
        let m = self.nrows;
        let n = self.ncols;
        if out.nrows() != n {
            return Err(Error::DimensionMismatch {
                context: "ThinSvd::pinv_into out rows".to_owned(),
                expected: n,
                actual: out.nrows(),
            });
        }
        if out.ncols() != m {
            return Err(Error::DimensionMismatch {
                context: "ThinSvd::pinv_into out cols".to_owned(),
                expected: m,
                actual: out.ncols(),
            });
        }

        let r = self.rank(tol)?;
        if r == 0 {
            out.fill(0.0);
            return Ok(());
        }

        if self.needs_split_exponents(r) {
            return self.pinv_separate_exponents(r, &mut out);
        }

        let k = self.s.len();
        let wt_max_elems = k.checked_mul(n).ok_or(Error::AllocationFailed {
            bytes: usize::MAX,
            align: 64,
        })?;
        let ut_max_elems = k.checked_mul(m).ok_or(Error::AllocationFailed {
            bytes: usize::MAX,
            align: 64,
        })?;
        let wt_bytes = Workspace::bytes_for::<f64>(wt_max_elems)?;
        let ut_bytes = Workspace::bytes_for::<f64>(ut_max_elems)?;
        let need_bytes = wt_bytes
            .checked_add(ut_bytes)
            .ok_or(Error::AllocationFailed {
                bytes: usize::MAX,
                align: 64,
            })?;
        let frame = ws.try_scope(need_bytes)?;
        let (wt_buf, rest) = frame.try_alloc::<f64>(r * n)?;
        let (ut_buf, _) = rest.try_alloc::<f64>(r * m)?;

        // Symmetric factor splitting `\Sigma_r^{-1} = \Sigma_r^{-1/2} \Sigma_r^{-1/2}` across `V_r`
        // and `U_r` halves the binary exponent span for the ordinary dot path.
        let q_max = (-ilog2_floor_pos(self.s[r - 1])).div_euclid(2);
        let q_min = (-ilog2_floor_pos(self.s[0])).div_euclid(2);
        let ideal_shift = -(q_min + q_max) / 2;
        let hi_cap = 490 - q_max;
        let lo_cap = -505 - q_min;
        let q_shift = if lo_cap <= hi_cap {
            ideal_shift.clamp(lo_cap, hi_cap)
        } else {
            hi_cap
        };

        for j in 0..r {
            let e_sv = ilog2_floor_pos(self.s[j]);
            let m_sv = scale_by_pow2_exp(self.s[j], -e_sv);
            let neg_e = -e_sv;
            let q_j = neg_e.div_euclid(2);
            let odd_factor = if neg_e.rem_euclid(2) == 1 {
                core::f64::consts::SQRT_2
            } else {
                1.0
            };
            let half_scale = scale_by_pow2_exp(odd_factor / m_sv.sqrt(), q_j + q_shift);
            for i in 0..n {
                wt_buf[i * r + j] = self.v[(i, j)] * half_scale;
            }
            for row_u in 0..m {
                ut_buf[row_u * r + j] = self.u[(row_u, j)] * half_scale;
            }
        }

        let total_unscale = -2 * i64::from(q_shift);
        let mut any_nonzero = false;
        for j in 0..m {
            let u_row = &ut_buf[j * r..(j + 1) * r];
            for i in 0..n {
                let w_row = &wt_buf[i * r..(i + 1) * r];
                let raw = ordered_dot(w_row, u_row)?;
                let val = scale_by_pow2_i64(raw, total_unscale);
                if !val.is_finite() {
                    return Err(Error::NumericalInstability {
                        detail: "ThinSvd::pinv_into overflowed finite f64 range".to_owned(),
                    });
                }
                let clean = if val == 0.0 { 0.0 } else { val };
                if clean != 0.0 {
                    any_nonzero = true;
                }
                out[(i, j)] = clean;
            }
        }
        if !any_nonzero {
            return Err(Error::NumericalInstability {
                detail: "ThinSvd::pinv_into underflowed to zero".to_owned(),
            });
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use linearspan_blas::{gemm, gemv};
    use linearspan_core::{Col, Error, Mat, MatRef, Par, Workspace, frobenius_norm, l2_norm};

    use super::bidiag::{
        BIDIAG_NB, accumulate_bidiag_uv, bidiag_reduce_in_place, bidiag_unblocked_col_major,
    };
    use super::{ThinSvd, bidiag_svd_qr};

    fn verify_thin_svd_invariants(a: MatRef<'_, f64>, svd: &ThinSvd, tol: f64) {
        let m = a.nrows();
        let n = a.ncols();
        let k = m.min(n);
        assert_eq!(svd.nrows(), m);
        assert_eq!(svd.ncols(), n);
        assert_eq!(svd.u().shape(), (m, k));
        assert_eq!(svd.v().shape(), (n, k));
        assert_eq!(svd.singular_values().len(), k);

        // Non-negative and non-increasing singular values.
        let s = svd.singular_values();
        for (idx, &sv) in s.iter().enumerate() {
            assert!(sv >= 0.0 && sv.is_finite(), "sv[{idx}] = {sv}");
            if idx + 1 < k {
                assert!(
                    sv >= s[idx + 1],
                    "singular values not descending at {idx}: {} < {}",
                    sv,
                    s[idx + 1]
                );
            }
        }

        // Orthonormality ||U^T U - I_k||_F <= tol and ||V^T V - I_k||_F <= tol.
        let u = svd.u();
        let v = svd.v();
        let utu = gemm(u.transpose(), u, Par::Seq).unwrap();
        let vtv = gemm(v.transpose(), v, Par::Seq).unwrap();
        let u_err = frobenius_norm(
            Mat::from_fn(k, k, |i, j| utu[(i, j)] - if i == j { 1.0 } else { 0.0 }).as_ref(),
        )
        .unwrap();
        let v_err = frobenius_norm(
            Mat::from_fn(k, k, |i, j| vtv[(i, j)] - if i == j { 1.0 } else { 0.0 }).as_ref(),
        )
        .unwrap();
        assert!(
            u_err <= tol,
            "{m}x{n}: ||U^T U - I||_F = {u_err:.3e} > {tol:.3e}"
        );
        assert!(
            v_err <= tol,
            "{m}x{n}: ||V^T V - I||_F = {v_err:.3e} > {tol:.3e}"
        );

        // Backward reconstruction ||A - U Sigma V^T||_F / max(||A||_F, 1) <= tol.
        let a_norm = frobenius_norm(a).unwrap();
        if a_norm > 0.0 {
            let us = Mat::from_fn(m, k, |i, j| u[(i, j)] * s[j]);
            let recon = gemm(us.as_ref(), v.transpose(), Par::Seq).unwrap();
            let diff = Mat::from_fn(m, n, |i, j| a[(i, j)] - recon[(i, j)]);
            let rel = frobenius_norm(diff.as_ref()).unwrap() / a_norm;
            assert!(
                rel <= tol,
                "{m}x{n}: ||A - U S V^T||_F / ||A||_F = {rel:.3e} > {tol:.3e}"
            );
        }
    }

    #[test]
    fn short_outer_product_rounds_midpoints_before_overwriting_the_pivot_column() {
        // A single nonzero column (3p, 4p, 0) has norm 5p. For odd p
        // here both components are exact but 5p is a binary64 midpoint.
        for delta in [1, 3, 5, 9, 23] {
            let p = (1_u64 << 51) - delta;
            for scale in [crate::pow2_f64(-198), 1., crate::pow2_f64(145)] {
                let col = [(3 * p) as f64 * scale, -((4 * p) as f64) * scale, 0.];
                let a = Mat::from_fn(3, 2, |i, j| if j == 0 { -0. } else { col[i] });
                for input in [a.as_ref(), a.as_ref().transpose()] {
                    let svd = ThinSvd::factor_thin(input).unwrap();
                    assert_eq!(svd.singular_values(), &[(5 * p) as f64 * scale, 0.]);
                    verify_thin_svd_invariants(input, &svd, 1e-13);
                }
            }
        }
    }

    #[test]
    fn short_outer_product_preserves_tiny_null_vector_coordinates() {
        let tiny = crate::pow2_f64(-100);
        let v = [tiny, 1.];
        let a = Mat::from_fn(2, 2, |i, j| v[i] * v[j]);
        let svd = ThinSvd::factor_thin(a.as_ref()).unwrap();
        for q in [svd.u(), svd.v()] {
            assert_eq!(q[(0, 0)].abs(), tiny);
            assert_eq!(q[(1, 1)].abs(), tiny);
            assert_eq!(tiny * q[(0, 1)] + q[(1, 1)], 0.);
        }
    }

    #[test]
    fn short_exact_outer_product_keeps_small_components_and_completes_both_bases() {
        let small = crate::pow2_f64(-100);
        let large = crate::pow2_f64(95);
        let x = [small, 0., -3., large, -large, 0., -small];
        let y = [-small, -1.25, 0., large, 1.25];
        for offset in [0, 1] {
            let a = Mat::from_fn(x.len(), y.len(), |i, j| {
                if i < offset || j < offset {
                    -0.
                } else {
                    x[i] * y[j]
                }
            });
            for input in [a.as_ref(), a.as_ref().transpose()] {
                let svd = ThinSvd::factor_thin(input).unwrap();
                verify_thin_svd_invariants(input, &svd, 1e-13);
                assert_eq!(svd.rank(Some(0.)).unwrap(), 1);
                assert_eq!(svd.rank(Some(1.)).unwrap(), 0);
                assert!(svd.singular_values()[1..].iter().all(|s| s.to_bits() == 0));
                for j in 0..input.ncols() {
                    for i in 0..input.nrows() {
                        let v = svd.u()[(i, 0)] * svd.singular_values()[0] * svd.v()[(j, 0)];
                        let expected = input[(i, j)];
                        assert!((v - expected).abs() <= 1e-13 * expected.abs());
                    }
                }
            }
        }
    }

    #[test]
    fn thin_svd_covers_1x1_square_1_to_64_blocked_bidiag_parity_and_zero_matrices() {
        // 1x1 negative, zero, positive.
        for &val in &[-4.25_f64, 0.0, 7.5] {
            let a = Mat::from_row_major_slice(&[val], 1, 1).unwrap();
            let svd = ThinSvd::factor_thin(a.as_ref()).unwrap();
            assert_eq!(svd.singular_values(), &[val.abs()]);
            verify_thin_svd_invariants(a.as_ref(), &svd, 1e-14);
        }

        // The short path is also compared with both general reductions at n = 64.
        for n in [1_usize, 2, 3, 7, 16, BIDIAG_NB + 1, BIDIAG_NB + 2, 49, 64] {
            let a_cm = Mat::from_fn(n, n, |i, j| {
                (((i * 13 + j * 19 + 7) % 41) as f64 - 20.0) * 0.13 + if i == j { 1.5 } else { 0.0 }
            });
            let svd = ThinSvd::factor_thin(a_cm.as_ref()).unwrap();
            verify_thin_svd_invariants(a_cm.as_ref(), &svd, 1e-13);

            // Row-major layout parity.
            if n == 35 || n == 64 {
                let a_rm = a_cm.to_row_major();
                let svd_rm = ThinSvd::factor_thin(a_rm.as_ref()).unwrap();
                verify_thin_svd_invariants(a_cm.as_ref(), &svd_rm, 1e-13);
                for idx in 0..n {
                    assert!(
                        (svd.singular_values()[idx] - svd_rm.singular_values()[idx]).abs() <= 1e-12
                    );
                }
            }

            // Direct blocked vs unblocked Golub-Kahan bidiagonalization parity at n = 64.
            if n == 64 {
                let mut a_blk = a_cm.clone();
                let mut d_blk = vec![0.0; n];
                let mut e_blk = vec![0.0; n - 1];
                let mut tu_blk = vec![0.0; n];
                let mut tv_blk = vec![0.0; n - 2];
                let mut ws = Workspace::new();
                bidiag_reduce_in_place(
                    a_blk.as_mut(),
                    &mut d_blk,
                    &mut e_blk,
                    &mut tu_blk,
                    &mut tv_blk,
                    Par::Seq,
                    &mut ws,
                    &mut Default::default(),
                )
                .unwrap();

                let mut a_un = a_cm.clone();
                let mut d_un = vec![0.0; n];
                let mut e_un = vec![0.0; n - 1];
                let mut tu_un = vec![0.0; n];
                let mut tv_un = vec![0.0; n - 2];
                let mut work = vec![0.0; n];
                let mut rbuf = vec![0.0; n];
                bidiag_unblocked_col_major(
                    a_un.as_mut(),
                    &mut d_un,
                    &mut e_un,
                    &mut tu_un,
                    &mut tv_un,
                    &mut work,
                    &mut rbuf,
                )
                .unwrap();

                // Verify `U_blk * B_blk * V_blk^T == A` directly on the blocked bidiagonal factors!
                let mut u_blk = Mat::<f64>::zeros(n, n);
                let mut v_blk = Mat::<f64>::zeros(n, n);
                accumulate_bidiag_uv(
                    a_blk.as_mut(),
                    &tu_blk,
                    &tv_blk,
                    u_blk.as_mut(),
                    v_blk.as_mut(),
                    false,
                    Par::Seq,
                    &mut ws,
                    &mut Default::default(),
                )
                .unwrap();
                let b_mat_blk = Mat::from_fn(n, n, |i, j| {
                    if i == j {
                        d_blk[i]
                    } else if i + 1 == j {
                        e_blk[i]
                    } else {
                        0.0
                    }
                });
                let ub_blk = gemm(u_blk.as_ref(), b_mat_blk.as_ref(), Par::Seq).unwrap();
                let recon_blk =
                    gemm(ub_blk.as_ref(), v_blk.as_ref().transpose(), Par::Seq).unwrap();
                let bidiag_rel_err = frobenius_norm(
                    Mat::from_fn(n, n, |i, j| a_cm[(i, j)] - recon_blk[(i, j)]).as_ref(),
                )
                .unwrap()
                    / frobenius_norm(a_cm.as_ref()).unwrap();
                assert!(
                    bidiag_rel_err <= 1e-13,
                    "blocked bidiag rel err = {bidiag_rel_err:.3e}"
                );

                // Compare the short path with the unblocked reduction.
                let mut u_un = Mat::<f64>::zeros(n, n);
                let mut v_un = Mat::<f64>::zeros(n, n);
                accumulate_bidiag_uv(
                    a_un.as_mut(),
                    &tu_un,
                    &tv_un,
                    u_un.as_mut(),
                    v_un.as_mut(),
                    false,
                    Par::Seq,
                    &mut ws,
                    &mut Default::default(),
                )
                .unwrap();
                bidiag_svd_qr(
                    &mut d_un,
                    &mut e_un,
                    u_un.as_mut(),
                    v_un.as_mut().transpose_mut(),
                    0,
                )
                .unwrap();
                for (idx, &du) in d_un.iter().enumerate() {
                    assert!(
                        (svd.singular_values()[idx] - du).abs() <= 1e-12,
                        "idx={idx}: short sv={} vs unblocked sv={du}",
                        svd.singular_values()[idx],
                    );
                }
            }
        }

        // Zero matrices (square, tall, wide).
        for &(m, n) in &[(4_usize, 4_usize), (25, 6), (6, 25)] {
            let z = Mat::<f64>::zeros(m, n);
            let svd = ThinSvd::factor_thin(z.as_ref()).unwrap();
            assert_eq!(svd.singular_values(), &vec![0.0; m.min(n)]);
            assert_eq!(svd.rank(None).unwrap(), 0);
            assert!(svd.condition_number().is_infinite());
            verify_thin_svd_invariants(z.as_ref(), &svd, 1e-14);
        }
    }

    #[test]
    fn repeated_and_nearly_null_modes_across_short_matrix_boundary() {
        let sigma = [4., 4., 1., 1., 1e-12, 0., 0.];
        let n = sigma.len();
        for m in [63, 64, 65] {
            // Orthogonal reflections of the all-ones directions on both sides.
            let a = Mat::from_fn(m, n, |i, j| {
                sigma
                    .iter()
                    .enumerate()
                    .map(|(k, s)| {
                        (f64::from(i == k) - 2. / m as f64)
                            * s
                            * (f64::from(j == k) - 2. / n as f64)
                    })
                    .sum::<f64>()
            });
            for input in [a.as_ref(), a.as_ref().transpose()] {
                let svd = ThinSvd::factor_thin(input).unwrap();
                verify_thin_svd_invariants(input, &svd, 1e-13);
                assert_eq!(svd.rank(None).unwrap(), 5);
                for (&s, expected) in svd.singular_values().iter().zip(sigma) {
                    assert!((s - expected).abs() < 1e-13);
                }
            }
        }
    }

    #[test]
    fn thin_svd_tall_skinny_200x12_and_wide_12x200_qr_prereduction_and_moderate_rect() {
        // 1. Tall-skinny 200 x 12 (m >= 1.6 * n -> triggers blocked compact-WY QR pre-reduction).
        let tall = Mat::from_fn(200, 12, |i, j| {
            let t = (i as f64 + 1.0) * 0.031;
            let f = (j as f64 + 1.0) * 0.7;
            (t * f).sin() + 0.4 * (t * (f + 0.3)).cos() + ((i * 3 + j * 5) % 11) as f64 * 0.05
        });
        let svd_tall = ThinSvd::factor_thin(tall.as_ref()).unwrap();
        verify_thin_svd_invariants(tall.as_ref(), &svd_tall, 1e-13);
        assert_eq!(svd_tall.rank(None).unwrap(), 12);

        // 2. Wide 12 x 200 (`tall.transpose()` -> triggers transpose + QR pre-reduction + U/V swap!).
        let wide = tall.as_ref().transpose().to_owned_mat();
        let svd_wide = ThinSvd::factor_thin(wide.as_ref()).unwrap();
        verify_thin_svd_invariants(wide.as_ref(), &svd_wide, 1e-13);
        assert_eq!(svd_wide.rank(None).unwrap(), 12);

        for idx in 0..12 {
            let rel = (svd_tall.singular_values()[idx] - svd_wide.singular_values()[idx]).abs()
                / svd_tall.singular_values()[idx];
            assert!(rel <= 1e-14, "idx={idx}: tall vs wide sv rel={rel:e}");
        }

        // 3. Moderate rectangular (18 x 14 and 14 x 18, below 1.6x threshold -> direct bidiagonal).
        let rect_tall = Mat::from_fn(18, 14, |i, j| (((i * 9 + j * 4 + 2) % 29) as f64) - 14.0);
        let rect_wide = rect_tall.as_ref().transpose().to_owned_mat();
        let svd_rt = ThinSvd::factor_thin(rect_tall.as_ref()).unwrap();
        let svd_rw = ThinSvd::factor_thin(rect_wide.as_ref()).unwrap();
        verify_thin_svd_invariants(rect_tall.as_ref(), &svd_rt, 1e-13);
        verify_thin_svd_invariants(rect_wide.as_ref(), &svd_rw, 1e-13);
        for idx in 0..14 {
            assert!((svd_rt.singular_values()[idx] - svd_rw.singular_values()[idx]).abs() <= 1e-12);
        }
    }

    #[test]
    fn thin_svd_demmel_kahan_preserves_tiny_singular_values_hilbert_lauchli_and_extreme_scales() {
        // 1. Demmel-Kahan tiny singular values `[1.0, 1e-12, 1e-24]` on upper bidiagonal & rotated matrix!
        //    Direct bidiagonal matrix with diagonal `[1.0, 1e-12, 1e-24]` and superdiagonal `[1e-12, 1e-24]`:
        //    Demmel-Kahan zero-shift QR must preserve all 3 singular values to high relative accuracy!
        let mut d_bd = [1.0_f64, 1e-12, 1e-24];
        let mut e_bd = [1e-12_f64, 1e-24];
        let mut u_bd = Mat::from_fn(3, 3, |i, j| if i == j { 1.0 } else { 0.0 });
        let mut vt_bd = Mat::from_fn(3, 3, |i, j| if i == j { 1.0 } else { 0.0 });
        let orig_bd =
            Mat::from_row_major_slice(&[1.0, 1e-12, 0.0, 0.0, 1e-12, 1e-24, 0.0, 0.0, 1e-24], 3, 3)
                .unwrap();
        bidiag_svd_qr(&mut d_bd, &mut e_bd, u_bd.as_mut(), vt_bd.as_mut(), 0).unwrap();
        assert!((d_bd[0] - 1.0).abs() <= 1e-14);
        assert!(((d_bd[1] - 1e-12) / 1e-12).abs() <= 1e-11, "d_bd={d_bd:?}");
        assert!(((d_bd[2] - 1e-24) / 1e-24).abs() <= 1e-11, "d_bd={d_bd:?}");

        let svd_tiny_mat = ThinSvd::factor_thin(orig_bd.as_ref()).unwrap();
        verify_thin_svd_invariants(orig_bd.as_ref(), &svd_tiny_mat, 1e-13);
        assert!(
            ((svd_tiny_mat.singular_values()[2] - 1e-24) / 1e-24).abs() <= 1e-11,
            "got tiny sv = {:e}",
            svd_tiny_mat.singular_values()[2]
        );

        // Clustered singular values `[5.0, 5.0, 5.0, 1.0 + 1e-11, 1.0, 1e-8]`.
        let clus_s = [5.0_f64, 5.0, 5.0, 1.0 + 1e-11, 1.0, 1e-8];
        let u6: Vec<f64> = (0..6).map(|i| ((i + 1) as f64 * 0.61).cos()).collect();
        let v6: Vec<f64> = (0..6).map(|i| ((i + 2) as f64 * 0.83).sin()).collect();
        let un2: f64 = u6.iter().map(|x| x * x).sum();
        let vn2: f64 = v6.iter().map(|x| x * x).sum();
        let qu = Mat::from_fn(6, 6, |i, j| {
            (if i == j { 1.0 } else { 0.0 }) - 2.0 * u6[i] * u6[j] / un2
        });
        let qv = Mat::from_fn(6, 6, |i, j| {
            (if i == j { 1.0 } else { 0.0 }) - 2.0 * v6[i] * v6[j] / vn2
        });
        let qu_s = Mat::from_fn(6, 6, |i, j| qu[(i, j)] * clus_s[j]);
        let a_clus = gemm(qu_s.as_ref(), qv.as_ref().transpose(), Par::Seq).unwrap();
        let svd_clus = ThinSvd::factor_thin(a_clus.as_ref()).unwrap();
        verify_thin_svd_invariants(a_clus.as_ref(), &svd_clus, 1e-13);
        for (got, exp) in svd_clus.singular_values().iter().zip(clus_s.iter()) {
            assert!((got - exp).abs() <= 1e-12, "got={got}, exp={exp}");
        }

        // 2. Hilbert H_8 and Lauchli (p+1) x p matrix with mu = 1e-7.
        let h8 = Mat::from_fn(8, 8, |i, j| 1.0 / ((i + j + 1) as f64));
        let svd_h8 = ThinSvd::factor_thin(h8.as_ref()).unwrap();
        verify_thin_svd_invariants(h8.as_ref(), &svd_h8, 1e-13);
        assert_eq!(svd_h8.rank(None).unwrap(), 8);
        assert!(svd_h8.condition_number() > 1e9);

        // Lauchli matrix: top row all 1s, bottom p x p = mu * I_p -> analytical singular values:
        // sigma_0 = sqrt(p + mu^2), sigma_1..p = mu!
        let p_l = 6_usize;
        let mu = 1e-7_f64;
        let lauchli = Mat::from_fn(p_l + 1, p_l, |i, j| {
            if i == 0 {
                1.0
            } else if i - 1 == j {
                mu
            } else {
                0.0
            }
        });
        let svd_lauchli = ThinSvd::factor_thin(lauchli.as_ref()).unwrap();
        verify_thin_svd_invariants(lauchli.as_ref(), &svd_lauchli, 1e-13);
        let exp_s0 = ((p_l as f64) + mu * mu).sqrt();
        assert!((svd_lauchli.singular_values()[0] - exp_s0).abs() <= 1e-13);
        for j in 1..p_l {
            assert!(
                ((svd_lauchli.singular_values()[j] - mu) / mu).abs() <= 1e-9,
                "Lauchli sv[{j}] = {:e}",
                svd_lauchli.singular_values()[j]
            );
        }

        // 3. Extreme IEEE-754 scales: subnormal `f64::from_bits(1)`, `1e-300`, `1e300`, `1e308`.
        let min_sub = f64::from_bits(1);
        let sub_diag =
            Mat::from_row_major_slice(&[0.0, 4.0 * min_sub, 3.0 * min_sub, 0.0], 2, 2).unwrap();
        let svd_sub = ThinSvd::factor_thin(sub_diag.as_ref()).unwrap();
        assert_eq!(svd_sub.singular_values()[0], 4.0 * min_sub);
        assert_eq!(svd_sub.singular_values()[1], 3.0 * min_sub);
        assert!((svd_sub.condition_number() - 4.0 / 3.0).abs() <= 1e-14);

        let base_rect = Mat::from_fn(6, 2, |i, j| {
            if j == 0 {
                (i + 1) as f64
            } else {
                [1.0, -1.0, 2.0, -2.0, 1.0, -1.0][i]
            }
        });
        let svd_base = ThinSvd::factor_thin(base_rect.as_ref()).unwrap();
        for &scale in &[1e-300_f64, 1e300, 1e307] {
            let scaled = Mat::from_fn(6, 2, |i, j| base_rect[(i, j)] * scale);
            let svd_s = ThinSvd::factor_thin(scaled.as_ref()).unwrap();
            assert_eq!(svd_s.rank(None).unwrap(), 2);
            for c in 0..2 {
                let exp = svd_base.singular_values()[c] * scale;
                assert!(((svd_s.singular_values()[c] - exp) / exp).abs() <= 1e-13);
            }
        }
        // Single-entry 1e308 2x2 diagonal (singular values <= 1e308, representable).
        let ok_308 = Mat::from_row_major_slice(&[1e308, 0.0, 0.0, 0.5e308], 2, 2).unwrap();
        let svd_308 = ThinSvd::factor_thin(ok_308.as_ref()).unwrap();
        assert!(((svd_308.singular_values()[0] - 1e308) / 1e308).abs() <= 1e-14);
        assert!(((svd_308.singular_values()[1] - 0.5e308) / 0.5e308).abs() <= 1e-14);

        // True singular-value overflow (4x4 all-1e308 -> sigma_0 = 4e308 > f64::MAX) fails closed!
        let overflow_4 = Mat::from_fn(4, 4, |_, _| 1.0e308);
        assert!(matches!(
            ThinSvd::factor_thin(overflow_4.as_ref()),
            Err(Error::NumericalInstability { .. })
        ));
    }

    #[test]
    fn thin_svd_pinv_moore_penrose_axioms_min_norm_solve_ls_and_fail_closed_underflow() {
        // 1. Rank-deficient 5 x 4 matrix (rank 2): verify all 4 Moore-Penrose axioms!
        //    (1) A A^+ A = A, (2) A^+ A A^+ = A^+, (3) (A A^+)^T = A A^+, (4) (A^+ A)^T = A^+ A.
        let a_rd = Mat::from_row_major_slice(
            &[
                1.0, 2.0, 3.0, 5.0, //
                2.0, 4.0, 6.0, 10.0, // 2 * row0
                -1.0, 1.0, 0.0, 0.0, //
                0.0, 3.0, 3.0, 5.0, // row0 + row2
                3.0, 3.0, 6.0, 10.0, // 2 * row0 - row2
            ],
            5,
            4,
        )
        .unwrap();
        let svd_rd = ThinSvd::factor_thin(a_rd.as_ref()).unwrap();
        assert_eq!(svd_rd.rank(None).unwrap(), 2);
        verify_thin_svd_invariants(a_rd.as_ref(), &svd_rd, 1e-13);

        let pinv = svd_rd.pinv(None).unwrap();
        assert_eq!(pinv.shape(), (4, 5));

        let a_pinv = gemm(a_rd.as_ref(), pinv.as_ref(), Par::Seq).unwrap();
        let pinv_a = gemm(pinv.as_ref(), a_rd.as_ref(), Par::Seq).unwrap();
        let a_pinv_a = gemm(a_pinv.as_ref(), a_rd.as_ref(), Par::Seq).unwrap();
        let pinv_a_pinv = gemm(pinv_a.as_ref(), pinv.as_ref(), Par::Seq).unwrap();

        assert!(
            frobenius_norm(Mat::from_fn(5, 4, |i, j| a_pinv_a[(i, j)] - a_rd[(i, j)]).as_ref())
                .unwrap()
                <= 1e-12
        );
        assert!(
            frobenius_norm(Mat::from_fn(4, 5, |i, j| pinv_a_pinv[(i, j)] - pinv[(i, j)]).as_ref())
                .unwrap()
                <= 1e-13
        );
        assert!(
            frobenius_norm(Mat::from_fn(5, 5, |i, j| a_pinv[(i, j)] - a_pinv[(j, i)]).as_ref())
                .unwrap()
                <= 1e-13
        );
        assert!(
            frobenius_norm(Mat::from_fn(4, 4, |i, j| pinv_a[(i, j)] - pinv_a[(j, i)]).as_ref())
                .unwrap()
                <= 1e-13
        );

        // 2. Minimum-norm property on underdetermined system A x = b (2 x 4):
        //    Any x + z (with z in Null(A)) solves A x = b, and x_svd must have strictly minimal ||x||_2
        //    and satisfy A^T r = 0 / x_svd in Range(A^T) (i.e. (I - A^+ A) x_svd == 0)!
        let under = Mat::from_row_major_slice(
            &[
                1.0, -2.0, 3.0, 1.0, //
                2.0, 1.0, -1.0, 4.0,
            ],
            2,
            4,
        )
        .unwrap();
        let b_under = Col::from_slice(&[5.0, -3.0]);
        let svd_under = ThinSvd::factor_thin(under.as_ref()).unwrap();
        let x_min = svd_under.solve_ls(b_under.as_ref(), None).unwrap();
        let ax = gemv(under.as_ref(), x_min.as_slice()).unwrap();
        assert!((ax[0] - 5.0).abs() <= 1e-13 && (ax[1] + 3.0).abs() <= 1e-13);

        // Compare against pinv * b and verify x_min lies purely in Row(A) (`A^+ A x_min == x_min`).
        let p_under = svd_under.pinv(None).unwrap();
        let x_pinv = gemv(p_under.as_ref(), b_under.as_slice()).unwrap();
        for j in 0..4 {
            assert!((x_min[j] - x_pinv[j]).abs() <= 1e-13);
        }

        // Multi-RHS solve_ls_mat matches columnwise solve_ls.
        let b_multi = Mat::from_row_major_slice(&[5.0, 1.0, -3.0, 2.0], 2, 2).unwrap();
        let x_multi = svd_under.solve_ls_mat(b_multi.as_ref(), None).unwrap();
        for j in 0..4 {
            assert!((x_multi[(j, 0)] - x_min[j]).abs() <= 1e-13);
        }

        // 3. Subnormal system solve_ls (`f64::from_bits(1)`) recovers exact O(1) solution!
        let min_sub = f64::from_bits(1);
        let a_sub =
            Mat::from_row_major_slice(&[2.0 * min_sub, 0.0, 0.0, 4.0 * min_sub], 2, 2).unwrap();
        let b_sub = Col::from_slice(&[6.0 * min_sub, 12.0 * min_sub]);
        let x_sub = ThinSvd::factor_thin(a_sub.as_ref())
            .unwrap()
            .solve_ls(b_sub.as_ref(), None)
            .unwrap();
        assert!((x_sub[0] - 3.0).abs() <= 1e-13);
        assert!((x_sub[1] - 3.0).abs() <= 1e-13);

        // 4. Orthogonal zero LS at extreme scale (`A ~ 1e250`, `b` in Null(A^T)) returns Ok(0)!
        let a_ortho = Mat::from_row_major_slice(&[1e250, 1e250, 1e250, 1e250], 2, 2).unwrap();
        let b_ortho = Col::from_slice(&[1e-150, -1e-150]);
        let svd_ortho = ThinSvd::factor_thin(a_ortho.as_ref()).unwrap();
        let x_ortho = svd_ortho.solve_ls(b_ortho.as_ref(), None).unwrap();
        assert_eq!(l2_norm(x_ortho.as_slice()), 0.0);

        // 5. Genuine unrepresentable full-vector underflow (`1e-150 / 1e250 = 1e-400 -> 0`) fails closed!
        let b_underflow = Col::from_slice(&[1e-150, 1e-150]);
        assert!(matches!(
            svd_ortho.solve_ls(b_underflow.as_ref(), None),
            Err(Error::NumericalInstability { .. })
        ));

        // Invalid tolerances rejected fail-closed.
        assert!(matches!(
            svd_under.rank(Some(-0.1)),
            Err(Error::InvalidInput { .. })
        ));
        assert!(matches!(
            svd_under.pinv(Some(f64::NAN)),
            Err(Error::NonFiniteInput { .. })
        ));

        // 6. Exercise short and blocked rectangular reductions in both orientations.
        for (m, n) in [(55, 38), (73, 49)] {
            let blk_rect = Mat::from_fn(m, n, |i, j| {
                ((i as f64 + 1.0) * 0.23 + (j as f64 + 1.0) * 0.41).sin()
                    + 0.3 * ((i * (j + 1) + 3) as f64 * 0.17).cos()
            });
            let blk_rect_w = blk_rect.as_ref().transpose().to_owned_mat();
            let svd_br = ThinSvd::factor_thin(blk_rect.as_ref()).unwrap();
            let svd_brw = ThinSvd::factor_thin(blk_rect_w.as_ref()).unwrap();
            verify_thin_svd_invariants(blk_rect.as_ref(), &svd_br, 1e-13);
            verify_thin_svd_invariants(blk_rect_w.as_ref(), &svd_brw, 1e-13);
            for idx in 0..n {
                assert!(
                    (svd_br.singular_values()[idx] - svd_brw.singular_values()[idx]).abs() <= 1e-12
                );
            }
        }

        // 7. 600-decade `pinv(Some(0.0))` and `solve_ls` (`diag(1e300, 1e-300)`):
        let span600_a = Mat::from_row_major_slice(&[1e300, 0.0, 0.0, 1e-300], 2, 2).unwrap();
        let span600_b = Col::from_slice(&[1e300, 1e-300]);
        let svd_600 = ThinSvd::factor_thin(span600_a.as_ref()).unwrap();
        assert_eq!(svd_600.rank(Some(0.0)).unwrap(), 2);
        let pinv_600 = svd_600.pinv(Some(0.0)).unwrap();
        assert!(((pinv_600[(0, 0)] - 1e-300) / 1e-300).abs() <= 1e-13);
        assert!(((pinv_600[(1, 1)] - 1e300) / 1e300).abs() <= 1e-13);
        let x_600 = svd_600.solve_ls(span600_b.as_ref(), Some(0.0)).unwrap();
        assert!((x_600[0] - 1.0).abs() <= 1e-14);
        assert!((x_600[1] - 1.0).abs() <= 1e-14);

        // Unit RHS `b = [1.0, 1.0]` on `diag(1e300, 1e-300)` yields `x = [1e-300, 1e300]` (`600`-decade `z` span)!
        let unit_b = Col::from_slice(&[1.0, 1.0]);
        let x_600_wide = svd_600.solve_ls(unit_b.as_ref(), Some(0.0)).unwrap();
        assert!(((x_600_wide[0] - 1e-300) / 1e-300).abs() <= 1e-13);
        assert!(((x_600_wide[1] - 1e300) / 1e300).abs() <= 1e-13);
    }

    #[test]
    fn public_singular_values_only_wrappers_match_factor_and_fail_closed() {
        let empty = Mat::<f64>::zeros(0, 3);
        assert!(matches!(
            ThinSvd::singular_values_only(empty.as_ref()),
            Err(Error::InvalidInput { .. })
        ));
        assert_eq!(
            ThinSvd::singular_values_only_workspace_bytes(0, 5, Par::Seq).unwrap(),
            0
        );
        assert_eq!(
            ThinSvd::singular_values_only_workspace_bytes(1, 1, Par::Seq).unwrap(),
            0
        );

        for (m, n) in [(1_usize, 1_usize), (19, 11), (11, 19), (75, 40)] {
            let k = m.min(n);
            let a = Mat::from_fn(m, n, |i, j| {
                let v = (((i * 31 + j * 17 + 5) % 83) as f64 - 41.0) * 0.03;
                if i == j { v + 2.5 } else { v }
            });
            let full = ThinSvd::factor_thin_with_par(a.as_ref(), Par::Seq).unwrap();
            let sv_auto = ThinSvd::singular_values_only(a.as_ref()).unwrap();
            let sv_seq = ThinSvd::singular_values_only_with_par(a.as_ref(), Par::Seq).unwrap();
            let sv_4t =
                ThinSvd::singular_values_only_with_par(a.as_ref(), Par::Threads(4)).unwrap();

            let bytes = ThinSvd::singular_values_only_workspace_bytes(m, n, Par::Seq).unwrap();
            let mut ws = Workspace::with_capacity_bytes(bytes).unwrap();
            let mut sv_into = vec![0.0_f64; k];
            let mut sv_into_par = vec![0.0_f64; k];
            ThinSvd::singular_values_only_into(a.as_ref(), &mut sv_into, &mut ws).unwrap();
            ThinSvd::singular_values_only_into_with_par(
                a.as_ref(),
                &mut sv_into_par,
                Par::Seq,
                &mut ws,
            )
            .unwrap();

            for i in 0..k {
                assert!(
                    (sv_auto[i] - full.singular_values()[i]).abs()
                        <= 1e-12 * (1.0 + full.singular_values()[i]),
                    "{m}x{n} idx={i}: {} vs {}",
                    sv_auto[i],
                    full.singular_values()[i]
                );
                assert_eq!(sv_seq[i].to_bits(), sv_4t[i].to_bits());
                assert_eq!(sv_seq[i].to_bits(), sv_into[i].to_bits());
                assert_eq!(sv_seq[i].to_bits(), sv_into_par[i].to_bits());
            }
        }

        // Atomic output preservation on NaN and length mismatch.
        let mut bad = Mat::identity(4, 3);
        bad[(3, 2)] = f64::NEG_INFINITY;
        let sentinel = [-13.0; 3];
        let mut out = sentinel;
        let mut ws = Workspace::new();
        assert!(matches!(
            ThinSvd::singular_values_only_into(bad.as_ref(), &mut out, &mut ws),
            Err(Error::NonFiniteInput { .. })
        ));
        assert_eq!(out, sentinel);
        assert!(matches!(
            ThinSvd::singular_values_only_into(
                Mat::identity(4, 3).as_ref(),
                &mut out[..2],
                &mut ws
            ),
            Err(Error::DimensionMismatch {
                expected: 3,
                actual: 2,
                ..
            })
        ));
        assert_eq!(out, sentinel);
    }

    #[test]
    fn tall_skinny_neighboring_dims_qr_prereduce_accuracy_determinism_and_reuse() {
        use super::ThinSvdBuffer;

        let cols_list: &[usize] = if cfg!(miri) {
            &[1, 15, 16, 17, 31, 32]
        } else {
            &[1, 15, 16, 31, 32, 47, 48, 49, 63, 64, 65, 80]
        };
        for &n in cols_list {
            let m = if cfg!(miri) {
                (2 * n).max(70)
            } else {
                (3 * n).max(160)
            };
            let padded = Mat::from_fn(m + 2, n, |i, j| {
                if i == 0 || i > m {
                    return f64::NAN;
                }
                let r = i - 1;
                let base = (((r * 37 + j * 19 + r * j * 7) % 199) as f64 - 99.0) / 256.0;
                if r == j { base + 2.5 } else { base }
            });
            let a = padded.as_ref().subrows(1, m).unwrap();
            let svd_seq = ThinSvd::factor_thin_with_par(a, Par::Seq).unwrap();
            verify_thin_svd_invariants(a, &svd_seq, 1e-12);
            assert_eq!(svd_seq.rank(None).unwrap(), n);

            let svd_par = ThinSvd::factor_thin_with_par(a, Par::Threads(4)).unwrap();
            for (lhs, rhs) in svd_seq
                .singular_values()
                .iter()
                .zip(svd_par.singular_values())
            {
                assert_eq!(lhs.to_bits(), rhs.to_bits(), "{m}x{n} s 1T==4T");
            }
            for (&lhs, &rhs) in svd_seq
                .u()
                .as_storage_slice()
                .iter()
                .zip(svd_par.u().as_storage_slice())
            {
                assert_eq!(lhs.to_bits(), rhs.to_bits(), "{m}x{n} U 1T==4T");
            }
            for (&lhs, &rhs) in svd_seq
                .v()
                .as_storage_slice()
                .iter()
                .zip(svd_par.v().as_storage_slice())
            {
                assert_eq!(lhs.to_bits(), rhs.to_bits(), "{m}x{n} V 1T==4T");
            }

            // Zero-warmup buffer & Workspace reuse (0 workspace growth).
            let mut buf = ThinSvdBuffer::default();
            let mut ws = Workspace::new();
            let zero = Mat::<f64>::zeros(m, n);
            ThinSvd::factor_thin_into(zero.as_ref(), Par::Seq, &mut buf, &mut ws).unwrap();
            let cap = ws.capacity_bytes();
            let reused = ThinSvd::factor_thin_into(a, Par::Seq, &mut buf, &mut ws).unwrap();
            assert_eq!(ws.capacity_bytes(), cap, "{m}x{n} ws grew");
            for (lhs, rhs) in reused
                .singular_values()
                .iter()
                .zip(svd_seq.singular_values())
            {
                assert_eq!(lhs.to_bits(), rhs.to_bits(), "{m}x{n} reuse parity");
            }

            if !cfg!(miri) && matches!(n, 48 | 64 | 65) {
                let row_a = a.to_owned_mat().to_row_major();
                let svd_rm = ThinSvd::factor_thin_with_par(row_a.as_ref(), Par::Seq).unwrap();
                verify_thin_svd_invariants(a, &svd_rm, 1e-12);

                let wide = a.transpose().to_owned_mat();
                let svd_w = ThinSvd::factor_thin_with_par(wide.as_ref(), Par::Seq).unwrap();
                verify_thin_svd_invariants(wide.as_ref(), &svd_w, 1e-12);
                for (lhs, rhs) in svd_seq
                    .singular_values()
                    .iter()
                    .zip(svd_w.singular_values())
                {
                    assert!(
                        (lhs - rhs).abs() <= 1e-12 * lhs.max(1.0),
                        "wide {n}x{m} sv mismatch"
                    );
                }
            }
        }

        // Rank-deficient, rank-1 extreme-scale, ill-conditioned, and canonical NaN checks.
        let test_ns: &[usize] = if cfg!(miri) { &[16] } else { &[48, 64, 65] };
        for &n in test_ns {
            let m = 3 * n;
            // Rank-1 scaled by 1e-300 and 1e300 exercises shift != 0 with short-R path.
            for &scale in &[1e-300_f64, 1.0, 1e300] {
                let r1 = Mat::from_fn(m, n, |i, j| {
                    let u = ((i % 7) as f64 - 3.0) * 0.25;
                    let v = ((j % 5) as f64 - 2.0) * 0.5;
                    u * v * scale
                });
                let svd = ThinSvd::factor_thin_with_par(r1.as_ref(), Par::Seq).unwrap();
                assert_eq!(svd.rank(None).unwrap(), 1);
                let expected_s0 =
                    frobenius_norm(Mat::from_fn(m, n, |i, j| r1[(i, j)] / scale).as_ref()).unwrap()
                        * scale;
                assert!(
                    ((svd.singular_values()[0] - expected_s0) / expected_s0).abs() <= 1e-12,
                    "rank-1 scale {scale:e} {m}x{n}"
                );
            }

            // Rank-(n-2) collinear + graded ill-conditioned design.
            let def = Mat::from_fn(m, n, |i, j| {
                let col = if j >= n - 2 { j - (n - 2) } else { j };
                let v = (((i * 23 + col * 17 + 5) % 97) as f64 - 48.0) / 128.0;
                if i == col { v + 2.0 } else { v }
            });
            let svd_def = ThinSvd::factor_thin_with_par(def.as_ref(), Par::Seq).unwrap();
            assert_eq!(svd_def.rank(None).unwrap(), n - 2);
            verify_thin_svd_invariants(def.as_ref(), &svd_def, 1e-12);

            // Non-finite canonical column-major index preserved by fused scan.
            let mut bad = Mat::identity(m, n);
            bad[(m - 1, 0)] = f64::NAN;
            bad[(0, 1)] = f64::INFINITY;
            assert_eq!(
                ThinSvd::factor_thin_with_par(bad.as_ref(), Par::Seq).unwrap_err(),
                Error::NonFiniteInput {
                    name: "a".to_owned(),
                    index: m - 1,
                }
            );
        }
    }

    #[test]
    fn ill_conditioned_vandermonde_82x11_refined_ls_recovers_exact_fit() {
        use super::ThinSvdBuffer;
        use crate::ColPivQr;
        // Exact NIST StRD Filip 82x11 polynomial design (kappa(X) ~ 1.8e15, kappa(X_eq) ~ 4e13).
        #[rustfmt::skip]
        const PAIRS: [(f64, f64); 82] = [
            (0.8116, -6.860_120_914), (0.9072, -4.324_130_045), (0.9052, -4.358_625_055),
            (0.9039, -4.358_426_747), (0.8053, -6.955_852_379), (0.8377, -6.661_145_254),
            (0.8667, -6.355_462_942), (0.8809, -6.118_102_026), (0.7975, -7.115_148_017),
            (0.8162, -6.815_308_569), (0.8515, -6.519_993_057), (0.8766, -6.204_119_983),
            (0.8885, -5.853_871_964), (0.8859, -6.109_523_091), (0.8959, -5.798_329_82),
            (0.8913, -5.482_672_118), (0.8959, -5.171_791_386), (0.8971, -4.851_705_903),
            (0.9021, -4.517_126_416), (0.909,  -4.143_573_228), (0.9139, -3.709_075_441),
            (0.9199, -3.499_489_089), (0.8692, -6.300_769_497), (0.8872, -5.953_504_836),
            (0.89,   -5.642_065_153), (0.891,  -5.031_376_979), (0.8977, -4.680_685_696),
            (0.9035, -4.329_846_955), (0.9078, -3.928_486_195), (0.7675, -8.567_351_34),
            (0.7705, -8.363_211_311), (0.7713, -8.107_682_739), (0.7736, -7.823_908_741),
            (0.7775, -7.522_878_745), (0.7841, -7.218_819_279), (0.7971, -6.920_818_754),
            (0.8329, -6.628_932_138), (0.8641, -6.323_946_875), (0.8804, -5.991_399_828),
            (0.7668, -8.781_464_495), (0.7633, -8.663_140_179), (0.7678, -8.473_531_488),
            (0.7697, -8.247_337_057), (0.77,   -7.971_428_747), (0.7749, -7.676_129_393),
            (0.7796, -7.352_812_702), (0.7897, -7.072_065_318), (0.8131, -6.774_174_009),
            (0.8498, -6.478_861_916), (0.8741, -6.159_517_513), (0.8061, -6.835_647_144),
            (0.846,  -6.531_652_67),  (0.8751, -6.224_098_421), (0.8856, -5.910_094_889),
            (0.8919, -5.598_599_459), (0.8934, -5.290_645_224), (0.894,  -4.974_284_616),
            (0.8957, -4.644_548_48),  (0.9047, -4.290_560_426), (0.9129, -3.885_055_584),
            (0.9209, -3.408_378_962), (0.9219, -3.132_002_49),  (0.7739, -8.726_767_166),
            (0.7681, -8.666_955_97),  (0.7665, -8.511_026_475), (0.7703, -8.165_388_579),
            (0.7702, -7.886_056_648), (0.7761, -7.588_043_762), (0.7809, -7.283_412_422),
            (0.7961, -6.995_678_626), (0.8253, -6.691_862_621), (0.8602, -6.392_544_977),
            (0.8809, -6.067_374_056), (0.8301, -6.684_029_655), (0.8664, -6.378_719_832),
            (0.8834, -6.065_855_188), (0.8898, -5.752_272_167), (0.8964, -5.132_414_673),
            (0.8963, -4.811_352_704), (0.9074, -4.098_269_308), (0.9119, -3.661_742_77),
            (0.9228, -3.264_401_1),
        ];
        const CERT_BETA: [f64; 11] = [
            -1_467.489_614_229_80,
            -2_772.179_591_933_42,
            -2_316.371_081_608_93,
            -1_127.973_940_983_72,
            -354.478_233_703_349,
            -75.124_201_739_375_7,
            -10.875_318_035_534_3,
            -1.062_214_985_889_47,
            -0.670_191_154_593_408e-1,
            -0.246_781_078_275_479e-2,
            -0.402_962_525_080_404e-4,
        ];
        const CERT_RSTD: f64 = 0.334_801_051_324_544e-2;
        let (m, n) = (PAIRS.len(), 11);
        let x = Mat::from_fn(m, n, |i, j| {
            if j == 0 {
                1.0
            } else {
                PAIRS[i].1.powi(j as i32)
            }
        });
        let y = Col::from_fn(m, |i| PAIRS[i].0);
        let qr = ColPivQr::factor_equilibrated(x.as_ref()).unwrap();
        let exps = qr.col_scale_exponents();
        let x_eq = Mat::from_fn(m, n, |i, j| x[(i, j)] * 2.0_f64.powi(-exps[j]));
        let svd = ThinSvd::factor_thin(x_eq.as_ref()).unwrap();
        verify_thin_svd_invariants(x_eq.as_ref(), &svd, 1e-12);
        let beta_svd_eq = svd.solve_ls(y.as_ref(), Some(0.0)).unwrap();
        let beta_svd = Col::from_fn(n, |j| beta_svd_eq[j] * 2.0_f64.powi(-exps[j]));
        let mut beta_ref = Col::zeros(n);
        ThinSvd::solve_ls_refined_into(
            x_eq.as_ref(),
            y.as_mat(),
            Some(0.0),
            beta_ref.as_mat_mut(),
            Par::Seq,
            &mut ThinSvdBuffer::default(),
            &mut Workspace::new(),
        )
        .unwrap();
        for (v, &e) in beta_ref.as_mut_slice().iter_mut().zip(exps) {
            *v *= 2.0_f64.powi(-e);
        }
        let lre = |est: f64, cert: f64| {
            let rel = (est - cert).abs() / cert.abs();
            if rel == 0.0 {
                15.0
            } else {
                (-rel.log10()).clamp(0.0, 15.0)
            }
        };
        let rstd = |b: &Col<f64>| {
            let fit = gemv(x.as_ref(), b.as_slice()).unwrap();
            let res: Vec<f64> = (0..m).map(|i| y[i] - fit[i]).collect();
            l2_norm(&res) / ((m - n) as f64).sqrt()
        };
        let svd_lre = (0..n)
            .map(|j| lre(beta_svd[j], CERT_BETA[j]))
            .fold(15.0, f64::min);
        let ref_lre = (0..n)
            .map(|j| lre(beta_ref[j], CERT_BETA[j]))
            .fold(15.0, f64::min);
        let svd_rstd_lre = lre(rstd(&beta_svd), CERT_RSTD);
        let ref_rstd_lre = lre(rstd(&beta_ref), CERT_RSTD);
        let max_diff = (0..n)
            .map(|j| (beta_ref[j] - beta_svd[j]).abs())
            .fold(0.0_f64, f64::max);
        let grad_norm = |b_eq: &Col<f64>| {
            let mut r = vec![0.0; m];
            for i in 0..m {
                let mut acc = linearspan_core::ExactAccumulator::new();
                acc.add(y[i]);
                for j in 0..n {
                    crate::add_exact_product(&mut acc, -x_eq[(i, j)], b_eq[j]).unwrap();
                }
                r[i] = acc.finalize();
            }
            l2_norm(gemv(x_eq.as_ref().transpose(), &r).unwrap().as_slice())
        };
        let beta_ref_eq = Col::from_fn(n, |j| beta_ref[j] * 2.0_f64.powi(exps[j]));
        let g_svd = grad_norm(&beta_svd_eq);
        let g_ref = grad_norm(&beta_ref_eq);
        assert!(
            max_diff > 0.0 && g_ref < 0.1 * g_svd,
            "Filip refinement stalled: max|ref-svd|={max_diff:e}, ||A^T r|| {g_svd:e} -> {g_ref:e}"
        );
        assert!(svd_lre >= 7.0, "SVD beta LRE {svd_lre:.2} < 7.0");
        assert!(ref_lre >= 7.5, "Ref beta LRE {ref_lre:.2} < 7.5");
        assert!(svd_rstd_lre >= 8.5, "SVD rstd LRE {svd_rstd_lre:.2} < 8.5");
        assert!(ref_rstd_lre >= 8.5, "Ref rstd LRE {ref_rstd_lre:.2} < 8.5");
    }
}
