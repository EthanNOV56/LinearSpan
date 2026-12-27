//! Complex FFT plans (`FftPlan`), execution directions & normalization modes, zero-allocation
//! split/interleaved/batched `Par` execution, and Tier-1 convenience wrappers (`fft`, `ifft`).

use std::sync::{Arc, Mutex};

use linearspan_core::arena::with_tls_workspace;
use linearspan_core::{
    Complex64, Error, MatMut, MatRef, Par, Result, Workspace, WorkspaceFrame, execute_chunks,
};

use crate::bailey::{BaileyPlan, bailey_crossover, choose_bailey_factors};
use crate::bluestein::BluesteinPlan;
use crate::scale::{
    ScaleMode, check_len, checked_add_bytes, checked_mul_bytes, col_max_abs_finite,
    postscale_and_check_split, prescale_slice, scan_finite_complex_max_abs,
    scan_finite_split_max_abs, validate_finite_mat_checked,
};
use crate::simd;
use crate::stockham::StockhamPlan;
use crate::twiddle::{factor_smooth_radices, next_smooth_len};

/// Maximum parallel worker slots allocated on the stack (`0` heap allocations).
pub(crate) const MAX_WORKERS: usize = 32;

/// Minimum batch columns required to engage multi-threaded parallelism.
pub(crate) const MIN_PAR_COLS: usize = 4;

/// Minimum estimated `5 * ncols * N * log2(N)` work threshold for parallel batch dispatch.
pub(crate) const MIN_PAR_WORK: u128 = 262_144;

/// Maximum SIMD strip width for batched column Stockham staging.
const BATCH_STRIP_MAX: usize = 8;

/// Transform direction for complex FFTs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FftDirection {
    /// Forward DFT: $X_k = \alpha \sum_{n=0}^{N-1} x_n \, e^{-i 2\pi k n / N}$.
    Forward,
    /// Backward (inverse) DFT: $x_n = \alpha \sum_{k=0}^{N-1} X_k \, e^{+i 2\pi k n / N}$.
    Backward,
}

/// Normalization convention matching `scipy.fft` and `numpy.fft`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum FftNorm {
    /// Unnormalized forward (`1.0`), `1 / N` scaled backward (default).
    #[default]
    Backward,
    /// Unitary symmetric scaling (`1 / sqrt(N)` on both forward and backward).
    Ortho,
    /// `1 / N` scaled forward, unnormalized backward (`1.0`).
    Forward,
}

/// Compute the normalization factor $\alpha$ for a length-`len` transform.
#[inline]
#[must_use]
pub(crate) fn norm_scale(dir: FftDirection, norm: FftNorm, len: usize) -> f64 {
    match (dir, norm) {
        (FftDirection::Forward, FftNorm::Backward) | (FftDirection::Backward, FftNorm::Forward) => {
            1.0
        }
        (_, FftNorm::Ortho) => 1.0 / (len as f64).sqrt(),
        (FftDirection::Forward, FftNorm::Forward) | (FftDirection::Backward, FftNorm::Backward) => {
            1.0 / (len as f64)
        }
    }
}

/// Resolve deterministic parallel worker count (`1..=MAX_WORKERS`) for batched transforms.
#[inline]
#[must_use]
pub(crate) fn resolve_batch_workers(len: usize, ncols: usize, par: Par) -> usize {
    if ncols < MIN_PAR_COLS {
        return 1;
    }
    let budget = par.partition_budget();
    if budget <= 1 {
        return 1;
    }
    let log_n = len.max(2).ilog2() as u128;
    let work = 5_u128
        .saturating_mul(ncols as u128)
        .saturating_mul(len as u128)
        .saturating_mul(log_n);
    if work < MIN_PAR_WORK {
        return 1;
    }
    budget.min(ncols.div_ceil(MIN_PAR_COLS)).min(MAX_WORKERS)
}

struct SplitIntoTask<'a> {
    c0: usize,
    width: usize,
    out_re: MatMut<'a, f64>,
    out_im: MatMut<'a, f64>,
    wf: WorkspaceFrame<'a>,
}

struct SplitInPlaceTask<'a> {
    re: MatMut<'a, f64>,
    im: MatMut<'a, f64>,
    wf: WorkspaceFrame<'a>,
}

struct StagedSplitTask<'a> {
    c0: usize,
    width: usize,
    sr: &'a mut [f64],
    si: &'a mut [f64],
    wf: WorkspaceFrame<'a>,
}

struct StagedSplitDone<'a> {
    c0: usize,
    width: usize,
    sr: &'a mut [f64],
    si: &'a mut [f64],
}

#[derive(Debug)]
enum FftKind {
    Stockham(StockhamPlan),
    Bailey(BaileyPlan),
    Bluestein(BluesteinPlan),
}

#[derive(Debug)]
struct FftPlanInner {
    len: usize,
    kind: FftKind,
}

/// Reusable, immutable 1D and batched complex FFT plan (`Clone`, `Debug`, `Send`, `Sync`).
///
/// Automatically selects Split-Complex Stockham (`{2, 3, 5}`-smooth), L2-strip Bailey
/// Four-Step (large `{2, 3, 5}`-smooth lengths), or `u128` Bluestein Chirp-Z (arbitrary
/// lengths including primes).
///
/// ## Phase-2 Composition
///
/// 2D complex transforms over `(N0, N1)` compose directly via
/// `plan_n0.exec_batch_split_into(...)` followed by
/// `plan_n1.exec_batch_split_in_place(..., out_re.transpose_mut(), out_im.transpose_mut(), ...)`.
#[derive(Debug, Clone)]
pub struct FftPlan {
    inner: Arc<FftPlanInner>,
}

impl FftPlan {
    /// Construct a reusable complex FFT plan for length `len >= 1`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidInput`] if `len == 0` or if internal size calculations overflow
    /// `usize`, or [`Error::AllocationFailed`] if workspace precomputation fails.
    pub fn new(len: usize) -> Result<Self> {
        if len == 0 {
            return Err(Error::InvalidInput {
                detail: "FFT length must be >= 1".to_owned(),
            });
        }
        let (radices, rem) = factor_smooth_radices(len);
        let kind = if rem == 1 {
            if len > bailey_crossover()
                && let Some((n1, n2)) = choose_bailey_factors(len)
            {
                FftKind::Bailey(BaileyPlan::new(len, n1, n2))
            } else {
                FftKind::Stockham(StockhamPlan::new(len, &radices))
            }
        } else {
            FftKind::Bluestein(BluesteinPlan::new(len)?)
        };
        Ok(Self {
            inner: Arc::new(FftPlanInner { len, kind }),
        })
    }

    /// Returns the transform length `N >= 1`.
    #[inline]
    #[must_use]
    #[allow(
        clippy::len_without_is_empty,
        reason = "FftPlan always has strictly positive length >= 1."
    )]
    pub fn len(&self) -> usize {
        self.inner.len
    }

    /// Core scratch bytes required by the underlying engine (without outer staging).
    pub(crate) fn core_workspace_bytes(&self) -> Result<usize> {
        match &self.inner.kind {
            FftKind::Stockham(p) => p.workspace_bytes(),
            FftKind::Bailey(p) => p.workspace_bytes(),
            FftKind::Bluestein(p) => p.workspace_bytes(),
        }
    }

    /// Exact 64-byte aligned workspace byte budget sufficient for all 1D methods on this plan
    /// (`exec_split_into`, `exec_split_in_place`, `exec_into`, `exec_in_place`), including
    /// extreme-scale equilibration.
    ///
    /// # Errors
    ///
    /// Returns [`Error::AllocationFailed`] if the byte budget overflows `isize::MAX`.
    pub fn workspace_bytes(&self) -> Result<usize> {
        let staging = checked_mul_bytes(Workspace::bytes_for::<f64>(self.inner.len)?, 4)?;
        checked_add_bytes(staging, self.core_workspace_bytes()?)
    }

    /// Exact 64-byte aligned workspace byte budget sufficient for batched execution of `ncols`
    /// columns under execution policy `par`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::AllocationFailed`] if the byte budget overflows `isize::MAX`.
    pub fn batch_workspace_bytes(&self, ncols: usize, par: Par) -> Result<usize> {
        if ncols == 0 {
            return Ok(0);
        }
        let n = self.inner.len;
        let workers = resolve_batch_workers(n, ncols, par);
        let strip_w = BATCH_STRIP_MAX.min(ncols);
        let strip_elems = n.checked_mul(strip_w).ok_or(Error::AllocationFailed {
            bytes: usize::MAX,
            align: 64,
        })?;
        let strip_bytes = if matches!(self.inner.kind, FftKind::Stockham(_)) {
            checked_mul_bytes(Workspace::bytes_for::<f64>(strip_elems)?, 4)?
        } else {
            0
        };
        let per_worker = checked_add_bytes(self.workspace_bytes()?, strip_bytes)?;
        if workers <= 1 {
            return Ok(per_worker);
        }
        let chunk_cols = ncols.div_ceil(workers);
        let chunk_elems = n.checked_mul(chunk_cols).ok_or(Error::AllocationFailed {
            bytes: usize::MAX,
            align: 64,
        })?;
        let out_stage = checked_mul_bytes(Workspace::bytes_for::<f64>(chunk_elems)?, 2)?;
        let total_per_worker = checked_add_bytes(per_worker, out_stage)?;
        checked_mul_bytes(total_per_worker, workers)
    }

    /// Internal unvalidated direct forward transform (`in -> out`, scaled by `alpha`).
    ///
    /// Used by `RfftPlan` and internal helpers after finiteness and scaling are handled.
    pub(crate) fn exec_raw_fwd(
        &self,
        in_re: &[f64],
        in_im: &[f64],
        out_re: &mut [f64],
        out_im: &mut [f64],
        alpha: f64,
        frame: WorkspaceFrame<'_>,
    ) -> Result<()> {
        match &self.inner.kind {
            FftKind::Stockham(p) => {
                p.exec_unnorm_fwd(in_re, in_im, out_re, out_im, frame)?;
                if alpha != 1.0 {
                    simd::scale_in_place(out_re, alpha);
                    simd::scale_in_place(out_im, alpha);
                }
                Ok(())
            }
            FftKind::Bailey(p) => p.exec_unnorm_fwd(in_re, in_im, out_re, out_im, alpha, frame),
            FftKind::Bluestein(p) => p.exec_fwd_scaled(in_re, in_im, out_re, out_im, alpha, frame),
        }
    }

    /// Execute one already-validated split-complex column `(in_re, in_im) -> (out_re, out_im)`
    /// given its pre-scanned `max_abs`.
    #[allow(
        clippy::too_many_arguments,
        reason = "Validated split-complex single-column helper takes separate real/imag input and output slices plus direction, norm, max_abs, and frame."
    )]
    fn exec_validated_split_into(
        &self,
        dir: FftDirection,
        norm: FftNorm,
        in_re: &[f64],
        in_im: &[f64],
        out_re: &mut [f64],
        out_im: &mut [f64],
        max_abs: f64,
        frame: WorkspaceFrame<'_>,
    ) -> Result<()> {
        let n = self.inner.len;
        let alpha = norm_scale(dir, norm, n);
        match ScaleMode::from_max_abs(max_abs) {
            ScaleMode::Zero => {
                out_re.fill(0.0);
                out_im.fill(0.0);
                Ok(())
            }
            ScaleMode::Direct => match dir {
                FftDirection::Forward => {
                    self.exec_raw_fwd(in_re, in_im, out_re, out_im, alpha, frame)
                }
                FftDirection::Backward => {
                    self.exec_raw_fwd(in_im, in_re, out_im, out_re, alpha, frame)
                }
            },
            ScaleMode::Scaled(exp) => {
                let (sr, frame) = frame.try_alloc::<f64>(n)?;
                let (si, frame) = frame.try_alloc::<f64>(n)?;
                let (dr, frame) = frame.try_alloc::<f64>(n)?;
                let (di, rest) = frame.try_alloc::<f64>(n)?;
                prescale_slice(in_re, sr, exp);
                prescale_slice(in_im, si, exp);
                match dir {
                    FftDirection::Forward => self.exec_raw_fwd(sr, si, dr, di, alpha, rest)?,
                    FftDirection::Backward => self.exec_raw_fwd(si, sr, di, dr, alpha, rest)?,
                }
                postscale_and_check_split(dr, di, exp)?;
                out_re.copy_from_slice(dr);
                out_im.copy_from_slice(di);
                Ok(())
            }
        }
    }

    /// Execute an out-of-place split-complex 1D FFT using reusable `ws` scratch.
    ///
    /// Leaves `out_re` and `out_im` untouched on any dimension, finiteness, allocation,
    /// overflow, or total-underflow error.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`], [`Error::NonFiniteInput`],
    /// [`Error::NumericalInstability`], or [`Error::AllocationFailed`].
    #[allow(
        clippy::too_many_arguments,
        reason = "Split-complex out-of-place FFT takes separate real/imag input and output slices plus direction, norm, and workspace."
    )]
    pub fn exec_split_into(
        &self,
        dir: FftDirection,
        norm: FftNorm,
        in_re: &[f64],
        in_im: &[f64],
        out_re: &mut [f64],
        out_im: &mut [f64],
        ws: &mut Workspace,
    ) -> Result<()> {
        let n = self.inner.len;
        check_len("in_re", n, in_re.len())?;
        check_len("in_im", n, in_im.len())?;
        check_len("out_re", n, out_re.len())?;
        check_len("out_im", n, out_im.len())?;
        let max_abs = scan_finite_split_max_abs(in_re, in_im)?;
        let bytes = self.workspace_bytes()?;
        let frame = ws.try_scope(bytes)?;
        self.exec_validated_split_into(dir, norm, in_re, in_im, out_re, out_im, max_abs, frame)
    }

    /// Execute an in-place split-complex 1D FFT using reusable `ws` scratch.
    ///
    /// Leaves `re` and `im` untouched on any dimension, finiteness, allocation, overflow,
    /// or total-underflow error.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`], [`Error::NonFiniteInput`],
    /// [`Error::NumericalInstability`], or [`Error::AllocationFailed`].
    pub fn exec_split_in_place(
        &self,
        dir: FftDirection,
        norm: FftNorm,
        re: &mut [f64],
        im: &mut [f64],
        ws: &mut Workspace,
    ) -> Result<()> {
        let n = self.inner.len;
        check_len("re", n, re.len())?;
        check_len("im", n, im.len())?;
        let max_abs = scan_finite_split_max_abs(re, im)?;
        let bytes = self.workspace_bytes()?;
        let frame = ws.try_scope(bytes)?;
        let alpha = norm_scale(dir, norm, n);

        match ScaleMode::from_max_abs(max_abs) {
            ScaleMode::Zero => {
                re.fill(0.0);
                im.fill(0.0);
                Ok(())
            }
            ScaleMode::Direct => match &self.inner.kind {
                FftKind::Bailey(p) => match dir {
                    FftDirection::Forward => p.exec_unnorm_fwd_in_place(re, im, alpha, frame),
                    FftDirection::Backward => p.exec_unnorm_fwd_in_place(im, re, alpha, frame),
                },
                FftKind::Bluestein(p) => match dir {
                    FftDirection::Forward => p.exec_fwd_in_place_scaled(re, im, alpha, frame),
                    FftDirection::Backward => p.exec_fwd_in_place_scaled(im, re, alpha, frame),
                },
                FftKind::Stockham(_) => {
                    let (in_re, frame) = frame.try_alloc::<f64>(n)?;
                    let (in_im, rest) = frame.try_alloc::<f64>(n)?;
                    in_re.copy_from_slice(re);
                    in_im.copy_from_slice(im);
                    match dir {
                        FftDirection::Forward => {
                            self.exec_raw_fwd(in_re, in_im, re, im, alpha, rest)
                        }
                        FftDirection::Backward => {
                            self.exec_raw_fwd(in_im, in_re, im, re, alpha, rest)
                        }
                    }
                }
            },
            ScaleMode::Scaled(exp) => {
                let (sr, frame) = frame.try_alloc::<f64>(n)?;
                let (si, frame) = frame.try_alloc::<f64>(n)?;
                let (dr, frame) = frame.try_alloc::<f64>(n)?;
                let (di, rest) = frame.try_alloc::<f64>(n)?;
                prescale_slice(re, sr, exp);
                prescale_slice(im, si, exp);
                match dir {
                    FftDirection::Forward => self.exec_raw_fwd(sr, si, dr, di, alpha, rest)?,
                    FftDirection::Backward => self.exec_raw_fwd(si, sr, di, dr, alpha, rest)?,
                }
                postscale_and_check_split(dr, di, exp)?;
                re.copy_from_slice(dr);
                im.copy_from_slice(di);
                Ok(())
            }
        }
    }

    /// Execute an out-of-place interleaved `&[Complex64]` 1D FFT using reusable `ws` scratch.
    ///
    /// Leaves `output` untouched on any error.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`], [`Error::NonFiniteInput`],
    /// [`Error::NumericalInstability`], or [`Error::AllocationFailed`].
    pub fn exec_into(
        &self,
        dir: FftDirection,
        norm: FftNorm,
        input: &[Complex64],
        output: &mut [Complex64],
        ws: &mut Workspace,
    ) -> Result<()> {
        let n = self.inner.len;
        check_len("input", n, input.len())?;
        check_len("output", n, output.len())?;
        let max_abs = scan_finite_complex_max_abs("input", input)?;
        let bytes = self.workspace_bytes()?;
        let frame = ws.try_scope(bytes)?;
        let alpha = norm_scale(dir, norm, n);

        match ScaleMode::from_max_abs(max_abs) {
            ScaleMode::Zero => {
                output.fill(Complex64::new(0.0, 0.0));
                Ok(())
            }
            ScaleMode::Direct => {
                let (in_re, frame) = frame.try_alloc::<f64>(n)?;
                let (in_im, frame) = frame.try_alloc::<f64>(n)?;
                let (out_re, frame) = frame.try_alloc::<f64>(n)?;
                let (out_im, rest) = frame.try_alloc::<f64>(n)?;
                for i in 0..n {
                    in_re[i] = input[i].re;
                    in_im[i] = input[i].im;
                }
                match dir {
                    FftDirection::Forward => {
                        self.exec_raw_fwd(in_re, in_im, out_re, out_im, alpha, rest)?;
                    }
                    FftDirection::Backward => {
                        self.exec_raw_fwd(in_im, in_re, out_im, out_re, alpha, rest)?;
                    }
                }
                for i in 0..n {
                    output[i] = Complex64::new(out_re[i], out_im[i]);
                }
                Ok(())
            }
            ScaleMode::Scaled(exp) => {
                let (sr, frame) = frame.try_alloc::<f64>(n)?;
                let (si, frame) = frame.try_alloc::<f64>(n)?;
                let (dr, frame) = frame.try_alloc::<f64>(n)?;
                let (di, rest) = frame.try_alloc::<f64>(n)?;
                let shift = -exp;
                for i in 0..n {
                    sr[i] = linearspan_core::norm::scale_by_pow2_exp(input[i].re, shift);
                    si[i] = linearspan_core::norm::scale_by_pow2_exp(input[i].im, shift);
                }
                match dir {
                    FftDirection::Forward => self.exec_raw_fwd(sr, si, dr, di, alpha, rest)?,
                    FftDirection::Backward => self.exec_raw_fwd(si, sr, di, dr, alpha, rest)?,
                }
                postscale_and_check_split(dr, di, exp)?;
                for i in 0..n {
                    output[i] = Complex64::new(dr[i], di[i]);
                }
                Ok(())
            }
        }
    }

    /// Execute an in-place interleaved `&mut [Complex64]` 1D FFT using reusable `ws` scratch.
    ///
    /// Leaves `data` untouched on any error.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`], [`Error::NonFiniteInput`],
    /// [`Error::NumericalInstability`], or [`Error::AllocationFailed`].
    pub fn exec_in_place(
        &self,
        dir: FftDirection,
        norm: FftNorm,
        data: &mut [Complex64],
        ws: &mut Workspace,
    ) -> Result<()> {
        let n = self.inner.len;
        check_len("data", n, data.len())?;
        let max_abs = scan_finite_complex_max_abs("data", data)?;
        let bytes = self.workspace_bytes()?;
        let frame = ws.try_scope(bytes)?;
        let alpha = norm_scale(dir, norm, n);

        match ScaleMode::from_max_abs(max_abs) {
            ScaleMode::Zero => {
                data.fill(Complex64::new(0.0, 0.0));
                Ok(())
            }
            ScaleMode::Direct => {
                let (in_re, frame) = frame.try_alloc::<f64>(n)?;
                let (in_im, frame) = frame.try_alloc::<f64>(n)?;
                let (out_re, frame) = frame.try_alloc::<f64>(n)?;
                let (out_im, rest) = frame.try_alloc::<f64>(n)?;
                for i in 0..n {
                    in_re[i] = data[i].re;
                    in_im[i] = data[i].im;
                }
                match dir {
                    FftDirection::Forward => {
                        self.exec_raw_fwd(in_re, in_im, out_re, out_im, alpha, rest)?;
                    }
                    FftDirection::Backward => {
                        self.exec_raw_fwd(in_im, in_re, out_im, out_re, alpha, rest)?;
                    }
                }
                for i in 0..n {
                    data[i] = Complex64::new(out_re[i], out_im[i]);
                }
                Ok(())
            }
            ScaleMode::Scaled(exp) => {
                let (sr, frame) = frame.try_alloc::<f64>(n)?;
                let (si, frame) = frame.try_alloc::<f64>(n)?;
                let (dr, frame) = frame.try_alloc::<f64>(n)?;
                let (di, rest) = frame.try_alloc::<f64>(n)?;
                let shift = -exp;
                for i in 0..n {
                    sr[i] = linearspan_core::norm::scale_by_pow2_exp(data[i].re, shift);
                    si[i] = linearspan_core::norm::scale_by_pow2_exp(data[i].im, shift);
                }
                match dir {
                    FftDirection::Forward => self.exec_raw_fwd(sr, si, dr, di, alpha, rest)?,
                    FftDirection::Backward => self.exec_raw_fwd(si, sr, di, dr, alpha, rest)?,
                }
                postscale_and_check_split(dr, di, exp)?;
                for i in 0..n {
                    data[i] = Complex64::new(dr[i], di[i]);
                }
                Ok(())
            }
        }
    }

    /// Pre-validate all extreme-scale columns in a batch so `out` stays 100% untouched on
    /// overflow or total underflow in any column.
    fn precheck_extreme_batch_cols(
        &self,
        dir: FftDirection,
        norm: FftNorm,
        in_re: MatRef<'_, f64>,
        in_im: MatRef<'_, f64>,
        mut frame: WorkspaceFrame<'_>,
    ) -> Result<()> {
        let n = self.inner.len;
        let ncols = in_re.ncols();
        let alpha = norm_scale(dir, norm, n);
        for c in 0..ncols {
            let max_abs = col_max_abs_finite(in_re, c).max(col_max_abs_finite(in_im, c));
            if let ScaleMode::Scaled(exp) = ScaleMode::from_max_abs(max_abs) {
                let child = frame.reborrow();
                let (sr, child) = child.try_alloc::<f64>(n)?;
                let (si, child) = child.try_alloc::<f64>(n)?;
                let (dr, child) = child.try_alloc::<f64>(n)?;
                let (di, rest) = child.try_alloc::<f64>(n)?;
                let shift = -exp;
                for r in 0..n {
                    sr[r] = linearspan_core::norm::scale_by_pow2_exp(in_re[(r, c)], shift);
                    si[r] = linearspan_core::norm::scale_by_pow2_exp(in_im[(r, c)], shift);
                }
                match dir {
                    FftDirection::Forward => self.exec_raw_fwd(sr, si, dr, di, alpha, rest)?,
                    FftDirection::Backward => self.exec_raw_fwd(si, sr, di, dr, alpha, rest)?,
                }
                postscale_and_check_split(dr, di, exp)?;
            }
        }
        Ok(())
    }

    /// Process columns `0..out_re.ncols()` of `(in_re, in_im)` (already sliced to the same
    /// column span) into `(out_re, out_im)` using `frame`.
    #[allow(
        clippy::too_many_arguments,
        reason = "Batched column chunk helper takes split real/imag MatRef inputs, MatMut outputs, direction, norm, and frame."
    )]
    fn exec_batch_chunk_into(
        &self,
        dir: FftDirection,
        norm: FftNorm,
        in_re: MatRef<'_, f64>,
        in_im: MatRef<'_, f64>,
        mut out_re: MatMut<'_, f64>,
        mut out_im: MatMut<'_, f64>,
        mut frame: WorkspaceFrame<'_>,
    ) -> Result<()> {
        let n = self.inner.len;
        let ncols = out_re.ncols();
        let alpha = norm_scale(dir, norm, n);

        // Zero-shuffle batched SIMD Stockham path when Stockham engine is active.
        if let FftKind::Stockham(ref splan) = self.inner.kind
            && ncols >= 2
        {
            let strip_w = simd::simd_width().clamp(2, BATCH_STRIP_MAX).min(ncols);
            let mut col = 0_usize;
            while col < ncols {
                let w = (ncols - col).min(strip_w);
                let mut all_direct = true;
                for off in 0..w {
                    let peak = col_max_abs_finite(in_re, col + off)
                        .max(col_max_abs_finite(in_im, col + off));
                    if ScaleMode::from_max_abs(peak) != ScaleMode::Direct {
                        all_direct = false;
                        break;
                    }
                }
                if all_direct && w >= 2 {
                    let used = n * w;
                    let child = frame.reborrow();
                    let (sa_re, child) = child.try_alloc::<f64>(used)?;
                    let (sa_im, child) = child.try_alloc::<f64>(used)?;
                    let (sb_re, child) = child.try_alloc::<f64>(used)?;
                    let (sb_im, _) = child.try_alloc::<f64>(used)?;

                    // Gather `(n, w)` into row-major strip (swapping re/im for Backward).
                    for r in 0..n {
                        let dst = r * w;
                        for off in 0..w {
                            let xr = in_re[(r, col + off)];
                            let xi = in_im[(r, col + off)];
                            if dir == FftDirection::Forward {
                                sa_re[dst + off] = xr;
                                sa_im[dst + off] = xi;
                            } else {
                                sa_re[dst + off] = xi;
                                sa_im[dst + off] = xr;
                            }
                        }
                    }

                    let in_a = splan.exec_batched_ping_pong(w, sa_re, sa_im, sb_re, sb_im);
                    let (res_re, res_im) = if in_a { (sa_re, sa_im) } else { (sb_re, sb_im) };
                    if alpha != 1.0 {
                        simd::scale_in_place(res_re, alpha);
                        simd::scale_in_place(res_im, alpha);
                    }
                    for r in 0..n {
                        let src = r * w;
                        for off in 0..w {
                            if dir == FftDirection::Forward {
                                out_re[(r, col + off)] = res_re[src + off];
                                out_im[(r, col + off)] = res_im[src + off];
                            } else {
                                out_re[(r, col + off)] = res_im[src + off];
                                out_im[(r, col + off)] = res_re[src + off];
                            }
                        }
                    }
                    col += w;
                    continue;
                }
                for off in 0..w {
                    self.exec_single_mat_col_into(
                        dir,
                        norm,
                        in_re,
                        in_im,
                        out_re.reborrow_mut(),
                        out_im.reborrow_mut(),
                        col + off,
                        frame.reborrow(),
                    )?;
                }
                col += w;
            }
            return Ok(());
        }

        for c in 0..ncols {
            self.exec_single_mat_col_into(
                dir,
                norm,
                in_re,
                in_im,
                out_re.reborrow_mut(),
                out_im.reborrow_mut(),
                c,
                frame.reborrow(),
            )?;
        }
        Ok(())
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "Executes a single validated batch column with arbitrary strided MatRef/MatMut views."
    )]
    fn exec_single_mat_col_into(
        &self,
        dir: FftDirection,
        norm: FftNorm,
        in_re: MatRef<'_, f64>,
        in_im: MatRef<'_, f64>,
        mut out_re: MatMut<'_, f64>,
        mut out_im: MatMut<'_, f64>,
        col: usize,
        frame: WorkspaceFrame<'_>,
    ) -> Result<()> {
        let n = self.inner.len;
        let max_abs = col_max_abs_finite(in_re, col).max(col_max_abs_finite(in_im, col));
        if let (Some((ir_data, ir_cs)), Some((ii_data, ii_cs))) =
            (in_re.try_strided_col_major(), in_im.try_strided_col_major())
            && out_re.is_col_major()
            && out_im.is_col_major()
            && let (Some(or_col), Some(oi_col)) = (
                out_re.col_slice_mut(0, col, n),
                out_im.col_slice_mut(0, col, n),
            )
        {
            let ir_col = &ir_data[col * ir_cs..col * ir_cs + n];
            let ii_col = &ii_data[col * ii_cs..col * ii_cs + n];
            return self.exec_validated_split_into(
                dir, norm, ir_col, ii_col, or_col, oi_col, max_abs, frame,
            );
        }

        let alpha = norm_scale(dir, norm, n);
        match ScaleMode::from_max_abs(max_abs) {
            ScaleMode::Zero => {
                for r in 0..n {
                    out_re[(r, col)] = 0.0;
                    out_im[(r, col)] = 0.0;
                }
                Ok(())
            }
            ScaleMode::Direct => {
                let (sr, frame) = frame.try_alloc::<f64>(n)?;
                let (si, frame) = frame.try_alloc::<f64>(n)?;
                let (dr, frame) = frame.try_alloc::<f64>(n)?;
                let (di, rest) = frame.try_alloc::<f64>(n)?;
                for r in 0..n {
                    sr[r] = in_re[(r, col)];
                    si[r] = in_im[(r, col)];
                }
                match dir {
                    FftDirection::Forward => self.exec_raw_fwd(sr, si, dr, di, alpha, rest)?,
                    FftDirection::Backward => self.exec_raw_fwd(si, sr, di, dr, alpha, rest)?,
                }
                for r in 0..n {
                    out_re[(r, col)] = dr[r];
                    out_im[(r, col)] = di[r];
                }
                Ok(())
            }
            ScaleMode::Scaled(exp) => {
                let (sr, frame) = frame.try_alloc::<f64>(n)?;
                let (si, frame) = frame.try_alloc::<f64>(n)?;
                let (dr, frame) = frame.try_alloc::<f64>(n)?;
                let (di, rest) = frame.try_alloc::<f64>(n)?;
                let shift = -exp;
                for r in 0..n {
                    sr[r] = linearspan_core::norm::scale_by_pow2_exp(in_re[(r, col)], shift);
                    si[r] = linearspan_core::norm::scale_by_pow2_exp(in_im[(r, col)], shift);
                }
                match dir {
                    FftDirection::Forward => self.exec_raw_fwd(sr, si, dr, di, alpha, rest)?,
                    FftDirection::Backward => self.exec_raw_fwd(si, sr, di, dr, alpha, rest)?,
                }
                postscale_and_check_split(dr, di, exp)?;
                for r in 0..n {
                    out_re[(r, col)] = dr[r];
                    out_im[(r, col)] = di[r];
                }
                Ok(())
            }
        }
    }

    /// Execute a batched out-of-place split-complex FFT independently over every column of
    /// `(in_re, in_im)` into `(out_re, out_im)` under parallelism policy `par`.
    ///
    /// Accepts column-major, row-major, transposed, or arbitrarily strided views with `0`-ULP
    /// `Par::Seq == Par::Threads(k)` determinism and zero heap allocations after `ws` warm-up.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`], [`Error::NonFiniteInput`],
    /// [`Error::NumericalInstability`], or [`Error::AllocationFailed`].
    #[allow(
        clippy::too_many_arguments,
        reason = "Batched split-complex out-of-place FFT takes real/imag MatRef inputs, MatMut outputs, direction, norm, Par, and Workspace."
    )]
    pub fn exec_batch_split_into(
        &self,
        dir: FftDirection,
        norm: FftNorm,
        in_re: MatRef<'_, f64>,
        in_im: MatRef<'_, f64>,
        mut out_re: MatMut<'_, f64>,
        mut out_im: MatMut<'_, f64>,
        par: Par,
        ws: &mut Workspace,
    ) -> Result<()> {
        let n = self.inner.len;
        let ncols = in_re.ncols();
        check_len("in_re.nrows", n, in_re.nrows())?;
        check_len("in_im.nrows", n, in_im.nrows())?;
        check_len("in_im.ncols", ncols, in_im.ncols())?;
        check_len("out_re.nrows", n, out_re.nrows())?;
        check_len("out_re.ncols", ncols, out_re.ncols())?;
        check_len("out_im.nrows", n, out_im.nrows())?;
        check_len("out_im.ncols", ncols, out_im.ncols())?;
        if ncols == 0 {
            return Ok(());
        }
        validate_finite_mat_checked("in_re", in_re)?;
        validate_finite_mat_checked("in_im", in_im)?;

        let bytes = self.batch_workspace_bytes(ncols, par)?;
        let mut frame = ws.try_scope(bytes)?;
        self.precheck_extreme_batch_cols(dir, norm, in_re, in_im, frame.reborrow())?;

        let workers = resolve_batch_workers(n, ncols, par);
        if workers <= 1 {
            return self.exec_batch_chunk_into(dir, norm, in_re, in_im, out_re, out_im, frame);
        }

        let base = ncols / workers;
        let rem = ncols % workers;
        let strip_w = BATCH_STRIP_MAX.min(ncols);
        let strip_bytes = if matches!(self.inner.kind, FftKind::Stockham(_)) {
            checked_mul_bytes(Workspace::bytes_for::<f64>(n * strip_w)?, 4)?
        } else {
            0
        };
        let per_worker = checked_add_bytes(self.workspace_bytes()?, strip_bytes)?;

        if out_re.is_col_major() && out_im.is_col_major() {
            let slots: [Mutex<Option<SplitIntoTask<'_>>>; MAX_WORKERS] =
                core::array::from_fn(|_| Mutex::new(None));
            let mut cur_or = out_re;
            let mut cur_oi = out_im;
            let mut cur_frame = frame;
            let mut col_start = 0_usize;
            for (idx, slot) in slots.iter().enumerate().take(workers) {
                let width = base + usize::from(idx < rem);
                let (or_head, or_tail) = cur_or.split_at_col_mut(width)?;
                let (oi_head, oi_tail) = cur_oi.split_at_col_mut(width)?;
                let (wf, rest_frame) = cur_frame.try_split_bytes(per_worker)?;
                cur_or = or_tail;
                cur_oi = oi_tail;
                cur_frame = rest_frame;
                if let Ok(mut guard) = slot.lock() {
                    *guard = Some(SplitIntoTask {
                        c0: col_start,
                        width,
                        out_re: or_head,
                        out_im: oi_head,
                        wf,
                    });
                }
                col_start += width;
            }
            let first_err: Mutex<Option<Error>> = Mutex::new(None);
            execute_chunks(par, workers, 1, |start, end| {
                for slot in &slots[start..end] {
                    let task = slot.lock().ok().and_then(|mut g| g.take());
                    if let Some(t) = task {
                        let res = in_re.subcols(t.c0, t.width).and_then(|ir_sub| {
                            in_im.subcols(t.c0, t.width).and_then(|ii_sub| {
                                self.exec_batch_chunk_into(
                                    dir, norm, ir_sub, ii_sub, t.out_re, t.out_im, t.wf,
                                )
                            })
                        });
                        if let Err(err) = res
                            && let Ok(mut eg) = first_err.lock()
                            && eg.is_none()
                        {
                            *eg = Some(err);
                        }
                    }
                }
            });
            if let Ok(mut eg) = first_err.lock()
                && let Some(err) = eg.take()
            {
                return Err(err);
            }
            return Ok(());
        }

        // Non-col-major output (`RowMajor` or arbitrary strided): stage each worker's column chunk
        // into disjoint `WorkspaceFrame` slices in parallel, then scatter to `out` on join.
        let tasks: [Mutex<Option<StagedSplitTask<'_>>>; MAX_WORKERS] =
            core::array::from_fn(|_| Mutex::new(None));
        let done: [Mutex<Option<StagedSplitDone<'_>>>; MAX_WORKERS] =
            core::array::from_fn(|_| Mutex::new(None));

        let mut cur_frame = frame;
        let mut col_start = 0_usize;
        for (idx, slot) in tasks.iter().enumerate().take(workers) {
            let width = base + usize::from(idx < rem);
            let (sr, rest) = cur_frame.try_alloc::<f64>(n * width)?;
            let (si, rest) = rest.try_alloc::<f64>(n * width)?;
            let (wf, rest) = rest.try_split_bytes(per_worker)?;
            cur_frame = rest;
            if let Ok(mut guard) = slot.lock() {
                *guard = Some(StagedSplitTask {
                    c0: col_start,
                    width,
                    sr,
                    si,
                    wf,
                });
            }
            col_start += width;
        }

        let first_err: Mutex<Option<Error>> = Mutex::new(None);
        execute_chunks(par, workers, 1, |start, end| {
            for (task_slot, done_slot) in tasks[start..end].iter().zip(&done[start..end]) {
                let task = task_slot.lock().ok().and_then(|mut g| g.take());
                if let Some(t) = task {
                    let res = self.exec_staged_chunk_into(
                        dir, norm, in_re, in_im, t.c0, t.width, t.sr, t.si, t.wf,
                    );
                    if let Err(err) = res
                        && let Ok(mut eg) = first_err.lock()
                        && eg.is_none()
                    {
                        *eg = Some(err);
                    }
                    if let Ok(mut guard) = done_slot.lock() {
                        *guard = Some(StagedSplitDone {
                            c0: t.c0,
                            width: t.width,
                            sr: t.sr,
                            si: t.si,
                        });
                    }
                }
            }
        });
        if let Ok(mut eg) = first_err.lock()
            && let Some(err) = eg.take()
        {
            return Err(err);
        }
        for slot in done.iter().take(workers) {
            if let Ok(mut guard) = slot.lock()
                && let Some(d) = guard.take()
            {
                for off in 0..d.width {
                    let base_off = off * n;
                    for r in 0..n {
                        out_re[(r, d.c0 + off)] = d.sr[base_off + r];
                        out_im[(r, d.c0 + off)] = d.si[base_off + r];
                    }
                }
            }
        }
        Ok(())
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "Stages a parallel worker column chunk into disjoint col-major buffers."
    )]
    fn exec_staged_chunk_into(
        &self,
        dir: FftDirection,
        norm: FftNorm,
        in_re: MatRef<'_, f64>,
        in_im: MatRef<'_, f64>,
        c0: usize,
        width: usize,
        sr: &mut [f64],
        si: &mut [f64],
        wf: WorkspaceFrame<'_>,
    ) -> Result<()> {
        let n = self.inner.len;
        let ir_sub = in_re.subcols(c0, width)?;
        let ii_sub = in_im.subcols(c0, width)?;
        let or_mat = MatMut::from_col_major_slice_mut(sr, n, width)?;
        let oi_mat = MatMut::from_col_major_slice_mut(si, n, width)?;
        self.exec_batch_chunk_into(dir, norm, ir_sub, ii_sub, or_mat, oi_mat, wf)
    }

    /// Execute a batched in-place split-complex FFT independently over every column of
    /// `(re, im)` under parallelism policy `par`.
    ///
    /// Leaves `(re, im)` untouched on any error.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`], [`Error::NonFiniteInput`],
    /// [`Error::NumericalInstability`], or [`Error::AllocationFailed`].
    pub fn exec_batch_split_in_place(
        &self,
        dir: FftDirection,
        norm: FftNorm,
        mut re: MatMut<'_, f64>,
        mut im: MatMut<'_, f64>,
        par: Par,
        ws: &mut Workspace,
    ) -> Result<()> {
        let n = self.inner.len;
        let ncols = re.ncols();
        check_len("re.nrows", n, re.nrows())?;
        check_len("im.nrows", n, im.nrows())?;
        check_len("im.ncols", ncols, im.ncols())?;
        if ncols == 0 {
            return Ok(());
        }
        validate_finite_mat_checked("re", re.as_ref())?;
        validate_finite_mat_checked("im", im.as_ref())?;

        let bytes = self.batch_workspace_bytes(ncols, par)?;
        let mut frame = ws.try_scope(bytes)?;
        self.precheck_extreme_batch_cols(dir, norm, re.as_ref(), im.as_ref(), frame.reborrow())?;

        let workers = resolve_batch_workers(n, ncols, par);
        if workers <= 1 {
            return self.exec_batch_chunk_in_place(dir, norm, re, im, frame);
        }

        let base = ncols / workers;
        let rem = ncols % workers;
        let strip_w = BATCH_STRIP_MAX.min(ncols);
        let strip_bytes = if matches!(self.inner.kind, FftKind::Stockham(_)) {
            checked_mul_bytes(Workspace::bytes_for::<f64>(n * strip_w)?, 4)?
        } else {
            0
        };
        let per_worker = checked_add_bytes(self.workspace_bytes()?, strip_bytes)?;

        if re.is_col_major() && im.is_col_major() {
            let slots: [Mutex<Option<SplitInPlaceTask<'_>>>; MAX_WORKERS] =
                core::array::from_fn(|_| Mutex::new(None));
            let mut cur_r = re;
            let mut cur_i = im;
            let mut cur_frame = frame;
            for (idx, slot) in slots.iter().enumerate().take(workers) {
                let width = base + usize::from(idx < rem);
                let (r_head, r_tail) = cur_r.split_at_col_mut(width)?;
                let (i_head, i_tail) = cur_i.split_at_col_mut(width)?;
                let (wf, rest_frame) = cur_frame.try_split_bytes(per_worker)?;
                cur_r = r_tail;
                cur_i = i_tail;
                cur_frame = rest_frame;
                if let Ok(mut guard) = slot.lock() {
                    *guard = Some(SplitInPlaceTask {
                        re: r_head,
                        im: i_head,
                        wf,
                    });
                }
            }
            let first_err: Mutex<Option<Error>> = Mutex::new(None);
            execute_chunks(par, workers, 1, |start, end| {
                for slot in &slots[start..end] {
                    let task = slot.lock().ok().and_then(|mut g| g.take());
                    if let Some(t) = task
                        && let Err(err) =
                            self.exec_batch_chunk_in_place(dir, norm, t.re, t.im, t.wf)
                        && let Ok(mut eg) = first_err.lock()
                        && eg.is_none()
                    {
                        *eg = Some(err);
                    }
                }
            });
            if let Ok(mut eg) = first_err.lock()
                && let Some(err) = eg.take()
            {
                return Err(err);
            }
            return Ok(());
        }

        // Non-col-major in-place parallel: stage into disjoint col-major buffers, run parallel
        // in-place transforms, and scatter back on join.
        let tasks: [Mutex<Option<StagedSplitTask<'_>>>; MAX_WORKERS] =
            core::array::from_fn(|_| Mutex::new(None));
        let done: [Mutex<Option<StagedSplitDone<'_>>>; MAX_WORKERS] =
            core::array::from_fn(|_| Mutex::new(None));
        let mut cur_frame = frame;
        let mut col_start = 0_usize;
        for (idx, slot) in tasks.iter().enumerate().take(workers) {
            let width = base + usize::from(idx < rem);
            let (sr, rest) = cur_frame.try_alloc::<f64>(n * width)?;
            let (si, rest) = rest.try_alloc::<f64>(n * width)?;
            let (wf, rest) = rest.try_split_bytes(per_worker)?;
            cur_frame = rest;
            for off in 0..width {
                let dst = off * n;
                for r in 0..n {
                    sr[dst + r] = re[(r, col_start + off)];
                    si[dst + r] = im[(r, col_start + off)];
                }
            }
            if let Ok(mut guard) = slot.lock() {
                *guard = Some(StagedSplitTask {
                    c0: col_start,
                    width,
                    sr,
                    si,
                    wf,
                });
            }
            col_start += width;
        }
        let first_err: Mutex<Option<Error>> = Mutex::new(None);
        execute_chunks(par, workers, 1, |start, end| {
            for (task_slot, done_slot) in tasks[start..end].iter().zip(&done[start..end]) {
                let task = task_slot.lock().ok().and_then(|mut g| g.take());
                if let Some(t) = task {
                    let res = self.exec_staged_chunk_in_place(dir, norm, t.width, t.sr, t.si, t.wf);
                    if let Err(err) = res
                        && let Ok(mut eg) = first_err.lock()
                        && eg.is_none()
                    {
                        *eg = Some(err);
                    }
                    if let Ok(mut guard) = done_slot.lock() {
                        *guard = Some(StagedSplitDone {
                            c0: t.c0,
                            width: t.width,
                            sr: t.sr,
                            si: t.si,
                        });
                    }
                }
            }
        });
        if let Ok(mut eg) = first_err.lock()
            && let Some(err) = eg.take()
        {
            return Err(err);
        }
        for slot in done.iter().take(workers) {
            if let Ok(mut guard) = slot.lock()
                && let Some(d) = guard.take()
            {
                for off in 0..d.width {
                    let base_off = off * n;
                    for r in 0..n {
                        re[(r, d.c0 + off)] = d.sr[base_off + r];
                        im[(r, d.c0 + off)] = d.si[base_off + r];
                    }
                }
            }
        }
        Ok(())
    }

    fn exec_staged_chunk_in_place(
        &self,
        dir: FftDirection,
        norm: FftNorm,
        width: usize,
        sr: &mut [f64],
        si: &mut [f64],
        wf: WorkspaceFrame<'_>,
    ) -> Result<()> {
        let n = self.inner.len;
        let r_mat = MatMut::from_col_major_slice_mut(sr, n, width)?;
        let i_mat = MatMut::from_col_major_slice_mut(si, n, width)?;
        self.exec_batch_chunk_in_place(dir, norm, r_mat, i_mat, wf)
    }

    fn exec_batch_chunk_in_place(
        &self,
        dir: FftDirection,
        norm: FftNorm,
        mut re: MatMut<'_, f64>,
        mut im: MatMut<'_, f64>,
        mut frame: WorkspaceFrame<'_>,
    ) -> Result<()> {
        let n = self.inner.len;
        let ncols = re.ncols();
        let alpha = norm_scale(dir, norm, n);

        if let FftKind::Stockham(ref splan) = self.inner.kind
            && ncols >= 2
        {
            let strip_w = simd::simd_width().clamp(2, BATCH_STRIP_MAX).min(ncols);
            let mut col = 0_usize;
            while col < ncols {
                let w = (ncols - col).min(strip_w);
                let mut all_direct = true;
                for off in 0..w {
                    let peak = col_max_abs_finite(re.as_ref(), col + off)
                        .max(col_max_abs_finite(im.as_ref(), col + off));
                    if ScaleMode::from_max_abs(peak) != ScaleMode::Direct {
                        all_direct = false;
                        break;
                    }
                }
                if all_direct && w >= 2 {
                    let used = n * w;
                    let child = frame.reborrow();
                    let (sa_re, child) = child.try_alloc::<f64>(used)?;
                    let (sa_im, child) = child.try_alloc::<f64>(used)?;
                    let (sb_re, child) = child.try_alloc::<f64>(used)?;
                    let (sb_im, _) = child.try_alloc::<f64>(used)?;

                    for r in 0..n {
                        let dst = r * w;
                        for off in 0..w {
                            let xr = re[(r, col + off)];
                            let xi = im[(r, col + off)];
                            if dir == FftDirection::Forward {
                                sa_re[dst + off] = xr;
                                sa_im[dst + off] = xi;
                            } else {
                                sa_re[dst + off] = xi;
                                sa_im[dst + off] = xr;
                            }
                        }
                    }
                    let in_a = splan.exec_batched_ping_pong(w, sa_re, sa_im, sb_re, sb_im);
                    let (res_re, res_im) = if in_a { (sa_re, sa_im) } else { (sb_re, sb_im) };
                    if alpha != 1.0 {
                        simd::scale_in_place(res_re, alpha);
                        simd::scale_in_place(res_im, alpha);
                    }
                    for r in 0..n {
                        let src = r * w;
                        for off in 0..w {
                            if dir == FftDirection::Forward {
                                re[(r, col + off)] = res_re[src + off];
                                im[(r, col + off)] = res_im[src + off];
                            } else {
                                re[(r, col + off)] = res_im[src + off];
                                im[(r, col + off)] = res_re[src + off];
                            }
                        }
                    }
                    col += w;
                    continue;
                }
                for off in 0..w {
                    self.exec_single_mat_col_in_place(
                        dir,
                        norm,
                        re.reborrow_mut(),
                        im.reborrow_mut(),
                        col + off,
                        frame.reborrow(),
                    )?;
                }
                col += w;
            }
            return Ok(());
        }

        for c in 0..ncols {
            self.exec_single_mat_col_in_place(
                dir,
                norm,
                re.reborrow_mut(),
                im.reborrow_mut(),
                c,
                frame.reborrow(),
            )?;
        }
        Ok(())
    }

    fn exec_single_mat_col_in_place(
        &self,
        dir: FftDirection,
        norm: FftNorm,
        mut re: MatMut<'_, f64>,
        mut im: MatMut<'_, f64>,
        col: usize,
        frame: WorkspaceFrame<'_>,
    ) -> Result<()> {
        let n = self.inner.len;
        let max_abs =
            col_max_abs_finite(re.as_ref(), col).max(col_max_abs_finite(im.as_ref(), col));
        let alpha = norm_scale(dir, norm, n);
        match ScaleMode::from_max_abs(max_abs) {
            ScaleMode::Zero => {
                for r in 0..n {
                    re[(r, col)] = 0.0;
                    im[(r, col)] = 0.0;
                }
                Ok(())
            }
            ScaleMode::Direct => {
                let (sr, frame) = frame.try_alloc::<f64>(n)?;
                let (si, frame) = frame.try_alloc::<f64>(n)?;
                let (dr, frame) = frame.try_alloc::<f64>(n)?;
                let (di, rest) = frame.try_alloc::<f64>(n)?;
                for r in 0..n {
                    sr[r] = re[(r, col)];
                    si[r] = im[(r, col)];
                }
                match dir {
                    FftDirection::Forward => self.exec_raw_fwd(sr, si, dr, di, alpha, rest)?,
                    FftDirection::Backward => self.exec_raw_fwd(si, sr, di, dr, alpha, rest)?,
                }
                for r in 0..n {
                    re[(r, col)] = dr[r];
                    im[(r, col)] = di[r];
                }
                Ok(())
            }
            ScaleMode::Scaled(exp) => {
                let (sr, frame) = frame.try_alloc::<f64>(n)?;
                let (si, frame) = frame.try_alloc::<f64>(n)?;
                let (dr, frame) = frame.try_alloc::<f64>(n)?;
                let (di, rest) = frame.try_alloc::<f64>(n)?;
                let shift = -exp;
                for r in 0..n {
                    sr[r] = linearspan_core::norm::scale_by_pow2_exp(re[(r, col)], shift);
                    si[r] = linearspan_core::norm::scale_by_pow2_exp(im[(r, col)], shift);
                }
                match dir {
                    FftDirection::Forward => self.exec_raw_fwd(sr, si, dr, di, alpha, rest)?,
                    FftDirection::Backward => self.exec_raw_fwd(si, sr, di, dr, alpha, rest)?,
                }
                postscale_and_check_split(dr, di, exp)?;
                for r in 0..n {
                    re[(r, col)] = dr[r];
                    im[(r, col)] = di[r];
                }
                Ok(())
            }
        }
    }
}

/// Compute the exact 64-byte aligned workspace byte budget for a 1D complex FFT of length `len`
/// without constructing twiddle tables.
///
/// # Errors
///
/// Returns [`Error::InvalidInput`] if `len == 0` or padding overflows, or
/// [`Error::AllocationFailed`] if the byte budget overflows `isize::MAX`.
pub fn fft_workspace_bytes(len: usize) -> Result<usize> {
    if len == 0 {
        return Err(Error::InvalidInput {
            detail: "FFT length must be >= 1".to_owned(),
        });
    }
    let core_bytes = fft_core_workspace_bytes(len)?;
    let staging = checked_mul_bytes(Workspace::bytes_for::<f64>(len)?, 4)?;
    checked_add_bytes(staging, core_bytes)
}

pub(crate) fn fft_core_workspace_bytes(len: usize) -> Result<usize> {
    let (radices, rem) = factor_smooth_radices(len);
    if rem == 1 {
        if len > bailey_crossover()
            && let Some((n1, n2)) = choose_bailey_factors(len)
        {
            let n2_stride = crate::bailey::l1d_padded_stride(n2);
            let t_elems = n1.checked_mul(n2_stride).ok_or(Error::AllocationFailed {
                bytes: usize::MAX,
                align: 64,
            })?;
            let strip_max = 64_usize.min(n1.max(n2));
            let strip_elems = strip_max
                .checked_mul(n1.max(n2))
                .ok_or(Error::AllocationFailed {
                    bytes: usize::MAX,
                    align: 64,
                })?;
            let t_bytes = checked_mul_bytes(Workspace::bytes_for::<f64>(t_elems)?, 2)?;
            let s_bytes = checked_mul_bytes(Workspace::bytes_for::<f64>(strip_elems)?, 4)?;
            return checked_add_bytes(t_bytes, s_bytes);
        }
        return if radices.len() <= 1 {
            Ok(0)
        } else {
            checked_mul_bytes(Workspace::bytes_for::<f64>(len)?, 2)
        };
    }
    let min_pad = len
        .checked_mul(2)
        .and_then(|v| v.checked_sub(1))
        .ok_or_else(|| Error::InvalidInput {
            detail: format!("Bluestein padding length overflows usize for len={len}"),
        })?;
    let pad_len = next_smooth_len(min_pad)?;
    let buf_bytes = checked_mul_bytes(Workspace::bytes_for::<f64>(pad_len)?, 4)?;
    let inner_bytes = fft_core_workspace_bytes(pad_len)?;
    checked_add_bytes(buf_bytes, inner_bytes)
}

/// Convenience Tier-1 unnormalized forward 1D complex FFT (`FftNorm::Backward`).
///
/// # Errors
///
/// Returns [`Error::InvalidInput`] if `input` is empty, [`Error::NonFiniteInput`] if any entry
/// is non-finite, [`Error::NumericalInstability`] on overflow/total underflow, or
/// [`Error::AllocationFailed`] on allocation failure.
pub fn fft(input: &[Complex64]) -> Result<Vec<Complex64>> {
    let plan = FftPlan::new(input.len())?;
    let mut output = vec![Complex64::new(0.0, 0.0); input.len()];
    with_tls_workspace(|ws| {
        plan.exec_into(
            FftDirection::Forward,
            FftNorm::Backward,
            input,
            &mut output,
            ws,
        )
    })?;
    Ok(output)
}

/// Convenience Tier-1 `1 / N` normalized inverse 1D complex FFT (`FftNorm::Backward`).
///
/// # Errors
///
/// Returns [`Error::InvalidInput`] if `input` is empty, [`Error::NonFiniteInput`] if any entry
/// is non-finite, [`Error::NumericalInstability`] on overflow/total underflow, or
/// [`Error::AllocationFailed`] on allocation failure.
pub fn ifft(input: &[Complex64]) -> Result<Vec<Complex64>> {
    let plan = FftPlan::new(input.len())?;
    let mut output = vec![Complex64::new(0.0, 0.0); input.len()];
    with_tls_workspace(|ws| {
        plan.exec_into(
            FftDirection::Backward,
            FftNorm::Backward,
            input,
            &mut output,
            ws,
        )
    })?;
    Ok(output)
}
