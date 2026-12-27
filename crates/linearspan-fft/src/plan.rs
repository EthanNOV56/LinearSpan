//! Complex FFT plans (`FftPlan`), execution directions & normalization modes, zero-allocation
//! split/interleaved/batched `Par` execution, and Tier-1 convenience wrappers (`fft`, `ifft`).

use std::sync::Arc;

use linearspan_core::arena::with_tls_workspace;
use linearspan_core::{Complex64, Error, Par, Result, Workspace, WorkspaceFrame};

use crate::bailey::{
    BaileyPlan, bailey_crossover, bailey_workspace_bytes_for, choose_bailey_factors,
};
use crate::bluestein::BluesteinPlan;
use crate::scale::{
    ScaleMode, check_len, checked_add_bytes, checked_mul_bytes, postscale_and_check_split,
    prescale_slice, scan_finite_complex_max_abs, scan_finite_split_max_abs,
};
use crate::simd;
use crate::stockham::{StockhamPlan, stockham_workspace_bytes_for};
use crate::twiddle::{factor_smooth_radices, next_smooth_len};

/// Maximum parallel worker slots allocated on the stack (`0` heap allocations).
pub(crate) const MAX_WORKERS: usize = 32;

/// Minimum batch columns required to engage multi-threaded parallelism.
pub(crate) const MIN_PAR_COLS: usize = 4;

/// Minimum estimated `5 * ncols * N * log2(N)` work threshold for parallel batch dispatch.
pub(crate) const MIN_PAR_WORK: u128 = 262_144;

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

#[derive(Debug)]
pub(crate) enum FftKind {
    Stockham(StockhamPlan),
    Bailey(BaileyPlan),
    Bluestein(BluesteinPlan),
}

#[derive(Debug)]
pub(crate) struct FftPlanInner {
    pub(crate) len: usize,
    pub(crate) kind: FftKind,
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
    pub(crate) inner: Arc<FftPlanInner>,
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
    pub(crate) fn exec_validated_split_into(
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

    /// Execute one already-validated split-complex column `(re, im)` in place given its
    /// pre-scanned `max_abs`.
    pub(crate) fn exec_validated_split_in_place(
        &self,
        dir: FftDirection,
        norm: FftNorm,
        re: &mut [f64],
        im: &mut [f64],
        max_abs: f64,
        frame: WorkspaceFrame<'_>,
    ) -> Result<()> {
        let n = self.inner.len;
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
        self.exec_validated_split_in_place(dir, norm, re, im, max_abs, frame)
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
            return bailey_workspace_bytes_for(n1, n2);
        }
        return stockham_workspace_bytes_for(len, radices.len());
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
