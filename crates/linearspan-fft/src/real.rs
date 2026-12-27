//! Real-to-complex (`RFFT`) and Hermitian-symmetric complex-to-real (`IRFFT`) plans for
//! arbitrary lengths `N >= 1`:
//! - Even $N = 2H$: half-size length-$H$ complex FFT packing,
//! - Odd `{3, 5}`-smooth $N = 3^b 5^c$: PocketFFT real half-complex Stockham,
//! - Odd $N$ with prime factor $\ge 7$: Hermitian-folded `u128` Bluestein Chirp-Z.

use std::sync::{Arc, Mutex};

use linearspan_core::arena::with_tls_workspace;
use linearspan_core::{
    Complex64, Error, MatMut, MatRef, Par, Result, Workspace, WorkspaceFrame, execute_chunks,
};

use crate::bluestein::BluesteinPlan;
use crate::plan::{
    FftDirection, FftNorm, FftPlan, MAX_WORKERS, fft_core_workspace_bytes, norm_scale,
    resolve_batch_workers,
};
use crate::scale::{
    ScaleMode, check_len, checked_add_bytes, checked_mul_bytes, col_max_abs_finite,
    postscale_and_check_real, postscale_and_check_split, prescale_slice,
    scan_finite_complex_max_abs, scan_finite_slice_max_abs, scan_finite_split_max_abs,
    validate_finite_mat_checked,
};
use crate::simd;
use crate::stockham::{
    C3_SIN, C5_COS1, C5_COS2, C5_SIN1, C5_SIN2, butterfly3_scalar, butterfly5_scalar, cmul_twiddle,
};
use crate::twiddle::{
    StageTwiddles, build_stockham_stages, factor_smooth_radices, next_smooth_len, sincos_2pi_ratio,
};

struct RfftColTask<'a> {
    c0: usize,
    width: usize,
    out_re: MatMut<'a, f64>,
    out_im: MatMut<'a, f64>,
    wf: WorkspaceFrame<'a>,
}

struct RfftStagedTask<'a> {
    c0: usize,
    width: usize,
    sr: &'a mut [f64],
    si: &'a mut [f64],
    wf: WorkspaceFrame<'a>,
}

struct RfftStagedDone<'a> {
    c0: usize,
    width: usize,
    sr: &'a mut [f64],
    si: &'a mut [f64],
}

struct IrfftColTask<'a> {
    c0: usize,
    width: usize,
    out: MatMut<'a, f64>,
    wf: WorkspaceFrame<'a>,
}

struct IrfftStagedTask<'a> {
    c0: usize,
    width: usize,
    so: &'a mut [f64],
    wf: WorkspaceFrame<'a>,
}

struct IrfftStagedDone<'a> {
    c0: usize,
    width: usize,
    so: &'a mut [f64],
}

#[derive(Debug)]
enum RfftKind {
    LenOne,
    Even {
        half_plan: FftPlan,
        tw_cos: Vec<f64>,
        tw_sin: Vec<f64>,
    },
    OddSmooth {
        stages: Vec<StageTwiddles>,
    },
    OddBluestein(BluesteinPlan),
}

#[derive(Debug)]
struct RfftPlanInner {
    real_len: usize,
    complex_len: usize,
    kind: RfftKind,
}

/// Reusable, immutable 1D and batched real-to-complex (`RFFT`) / complex-to-real (`IRFFT`) plan
/// (`Clone`, `Debug`, `Send`, `Sync`).
///
/// ## Phase-2 Composition
///
/// `Rfft2dPlan` composes directly on top of [`RfftPlan`] and [`FftPlan`] by running
/// `plan_n1.rfft_batch_split_into` on transposed rows followed by
/// `plan_n0.exec_batch_split_in_place` on the `N1 / 2 + 1` complex columns.
#[derive(Debug, Clone)]
pub struct RfftPlan {
    inner: Arc<RfftPlanInner>,
}

impl RfftPlan {
    /// Construct a reusable real FFT plan for real signal length `real_len >= 1`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidInput`] if `real_len == 0` or padding overflows `usize`, or
    /// [`Error::AllocationFailed`] on allocation failure.
    pub fn new(real_len: usize) -> Result<Self> {
        if real_len == 0 {
            return Err(Error::InvalidInput {
                detail: "RFFT length must be >= 1".to_owned(),
            });
        }
        let complex_len = real_len / 2 + 1;
        let kind = if real_len == 1 {
            RfftKind::LenOne
        } else if (real_len & 1) == 0 {
            let h = real_len / 2;
            let half_plan = FftPlan::new(h)?;
            let mut tw_cos = Vec::with_capacity(h);
            let mut tw_sin = Vec::with_capacity(h);
            let denom = real_len as u64;
            for k in 0..h {
                let (c, s) = sincos_2pi_ratio(k as u64, denom);
                tw_cos.push(c);
                tw_sin.push(s);
            }
            RfftKind::Even {
                half_plan,
                tw_cos,
                tw_sin,
            }
        } else {
            let (radices, rem) = factor_smooth_radices(real_len);
            if rem == 1 {
                RfftKind::OddSmooth {
                    stages: build_stockham_stages(real_len, &radices),
                }
            } else {
                RfftKind::OddBluestein(BluesteinPlan::new(real_len)?)
            }
        };
        Ok(Self {
            inner: Arc::new(RfftPlanInner {
                real_len,
                complex_len,
                kind,
            }),
        })
    }

    /// Returns the real-domain length `N >= 1`.
    #[inline]
    #[must_use]
    pub fn real_len(&self) -> usize {
        self.inner.real_len
    }

    /// Returns the Hermitian-spectrum length `N / 2 + 1`.
    #[inline]
    #[must_use]
    pub fn complex_len(&self) -> usize {
        self.inner.complex_len
    }

    /// Core scratch bytes required by the underlying real transform kernel.
    pub(crate) fn core_workspace_bytes(&self) -> Result<usize> {
        match &self.inner.kind {
            RfftKind::LenOne => Ok(0),
            RfftKind::Even { half_plan, .. } => {
                let h = self.inner.real_len / 2;
                let h_bufs = checked_mul_bytes(Workspace::bytes_for::<f64>(h)?, 4)?;
                checked_add_bytes(h_bufs, half_plan.core_workspace_bytes()?)
            }
            RfftKind::OddSmooth { .. } => {
                checked_mul_bytes(Workspace::bytes_for::<f64>(self.inner.real_len)?, 2)
            }
            RfftKind::OddBluestein(p) => p.workspace_bytes(),
        }
    }

    /// Exact 64-byte aligned workspace byte budget sufficient for all 1D `RFFT` / `IRFFT`
    /// methods on this plan (including extreme-scale equilibration).
    ///
    /// # Errors
    ///
    /// Returns [`Error::AllocationFailed`] if the byte budget overflows `isize::MAX`.
    pub fn workspace_bytes(&self) -> Result<usize> {
        let n = self.inner.real_len;
        let clen = self.inner.complex_len;
        let real_stage = checked_mul_bytes(Workspace::bytes_for::<f64>(n)?, 2)?;
        let cplx_stage = checked_mul_bytes(Workspace::bytes_for::<f64>(clen)?, 4)?;
        let outer = checked_add_bytes(real_stage, cplx_stage)?;
        checked_add_bytes(outer, self.core_workspace_bytes()?)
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
        let n = self.inner.real_len;
        let workers = resolve_batch_workers(n, ncols, par);
        let per_worker = self.workspace_bytes()?;
        if workers <= 1 {
            return Ok(per_worker);
        }
        let chunk_cols = ncols.div_ceil(workers);
        let max_rows = n.max(self.inner.complex_len);
        let stage_elems = max_rows
            .checked_mul(chunk_cols)
            .ok_or(Error::AllocationFailed {
                bytes: usize::MAX,
                align: 64,
            })?;
        let out_stage = checked_mul_bytes(Workspace::bytes_for::<f64>(stage_elems)?, 2)?;
        checked_mul_bytes(checked_add_bytes(per_worker, out_stage)?, workers)
    }

    /// Internal direct unvalidated `RFFT` kernel (used by `RfftPlan` and `DctPlan`).
    pub(crate) fn exec_rfft_direct(
        &self,
        norm: FftNorm,
        input: &[f64],
        out_re: &mut [f64],
        out_im: &mut [f64],
        frame: WorkspaceFrame<'_>,
    ) -> Result<()> {
        let n = self.inner.real_len;
        let alpha = norm_scale(FftDirection::Forward, norm, n);
        match &self.inner.kind {
            RfftKind::LenOne => {
                out_re[0] = alpha * input[0];
                out_im[0] = 0.0;
                Ok(())
            }
            RfftKind::Even {
                half_plan,
                tw_cos,
                tw_sin,
            } => {
                let h = n / 2;
                let (zr, frame) = frame.try_alloc::<f64>(h)?;
                let (zi, frame) = frame.try_alloc::<f64>(h)?;
                let (big_zr, frame) = frame.try_alloc::<f64>(h)?;
                let (big_zi, rest) = frame.try_alloc::<f64>(h)?;

                simd::deinterleave_pairs(input, zr, zi);
                half_plan.exec_raw_fwd(zr, zi, big_zr, big_zi, 1.0, rest)?;

                out_re[0] = alpha * (big_zr[0] + big_zi[0]);
                out_im[0] = 0.0;
                out_re[h] = alpha * (big_zr[0] - big_zi[0]);
                out_im[h] = 0.0;

                for k in 1..h {
                    let j = h - k;
                    let er = 0.5 * (big_zr[k] + big_zr[j]);
                    let ei = 0.5 * (big_zi[k] - big_zi[j]);
                    let orr = 0.5 * (big_zi[k] + big_zi[j]);
                    let ori = -0.5 * (big_zr[k] - big_zr[j]);
                    let (tr, ti) = cmul_twiddle(orr, ori, tw_cos[k], tw_sin[k]);
                    out_re[k] = alpha * (er + tr);
                    out_im[k] = alpha * (ei + ti);
                }
                Ok(())
            }
            RfftKind::OddSmooth { stages } => {
                let (buf_a, frame) = frame.try_alloc::<f64>(n)?;
                let (buf_b, _) = frame.try_alloc::<f64>(n)?;
                buf_a.copy_from_slice(input);
                let mut in_a = true;
                for stage in stages {
                    if in_a {
                        odd_hc_fwd_stage(stage, buf_a, buf_b);
                    } else {
                        odd_hc_fwd_stage(stage, buf_b, buf_a);
                    }
                    in_a = !in_a;
                }
                let hc = if in_a { buf_a } else { buf_b };
                let h = n / 2;
                out_re[0] = alpha * hc[0];
                out_im[0] = 0.0;
                for k in 1..=h {
                    out_re[k] = alpha * hc[2 * k - 1];
                    out_im[k] = alpha * hc[2 * k];
                }
                Ok(())
            }
            RfftKind::OddBluestein(p) => p.exec_rfft_scaled(input, out_re, out_im, alpha, frame),
        }
    }

    /// Internal direct unvalidated `IRFFT` kernel (used by `RfftPlan` and `DctPlan`).
    ///
    /// Projects Hermitian endpoints `in_im[0]` (and `in_im[N / 2]` when `N` is even) to `0.0`.
    pub(crate) fn exec_irfft_direct(
        &self,
        norm: FftNorm,
        in_re: &[f64],
        in_im: &[f64],
        output: &mut [f64],
        frame: WorkspaceFrame<'_>,
    ) -> Result<()> {
        let n = self.inner.real_len;
        match &self.inner.kind {
            RfftKind::LenOne => {
                let alpha = norm_scale(FftDirection::Backward, norm, n);
                output[0] = alpha * in_re[0];
                Ok(())
            }
            RfftKind::Even {
                half_plan,
                tw_cos,
                tw_sin,
            } => {
                let h = n / 2;
                let beta = match norm {
                    FftNorm::Backward => 1.0 / (h as f64),
                    FftNorm::Ortho => 2.0 / (n as f64).sqrt(),
                    FftNorm::Forward => 2.0,
                };
                let (wr, frame) = frame.try_alloc::<f64>(h)?;
                let (wi, frame) = frame.try_alloc::<f64>(h)?;
                let (yr, frame) = frame.try_alloc::<f64>(h)?;
                let (yi, rest) = frame.try_alloc::<f64>(h)?;

                wr[0] = 0.5 * (in_re[0] + in_re[h]);
                wi[0] = 0.5 * (in_re[0] - in_re[h]);
                for k in 1..h {
                    let j = h - k;
                    let er = 0.5 * (in_re[k] + in_re[j]);
                    let ei = 0.5 * (in_im[k] - in_im[j]);
                    let dr = 0.5 * (in_re[k] - in_re[j]);
                    let di = 0.5 * (in_im[k] + in_im[j]);
                    let ck = tw_cos[k];
                    let sk = tw_sin[k];
                    let ur = -dr.mul_add(sk, di * ck);
                    let ui = dr.mul_add(ck, -di * sk);
                    wr[k] = er + ur;
                    wi[k] = ei + ui;
                }
                // Unnormalized backward length-H FFT via conjugate-swap identity.
                half_plan.exec_raw_fwd(wi, wr, yi, yr, 1.0, rest)?;
                simd::interleave_pairs_scaled(yr, yi, beta, output);
                Ok(())
            }
            RfftKind::OddSmooth { stages } => {
                let alpha = norm_scale(FftDirection::Backward, norm, n);
                let (buf_a, frame) = frame.try_alloc::<f64>(n)?;
                let (buf_b, _) = frame.try_alloc::<f64>(n)?;
                let h = n / 2;
                buf_a[0] = in_re[0];
                for k in 1..=h {
                    buf_a[2 * k - 1] = in_re[k];
                    buf_a[2 * k] = in_im[k];
                }
                let mut in_a = true;
                for stage in stages.iter().rev() {
                    if in_a {
                        odd_hc_bwd_stage(stage, buf_a, buf_b);
                    } else {
                        odd_hc_bwd_stage(stage, buf_b, buf_a);
                    }
                    in_a = !in_a;
                }
                let res = if in_a { buf_a } else { buf_b };
                if alpha == 1.0 {
                    output.copy_from_slice(res);
                } else {
                    for (d, &s) in output.iter_mut().zip(res.iter()) {
                        *d = alpha * s;
                    }
                }
                Ok(())
            }
            RfftKind::OddBluestein(p) => {
                let alpha = norm_scale(FftDirection::Backward, norm, n);
                p.exec_irfft_scaled(in_re, in_im, output, alpha, frame)
            }
        }
    }

    fn exec_validated_rfft_split(
        &self,
        norm: FftNorm,
        input: &[f64],
        out_re: &mut [f64],
        out_im: &mut [f64],
        max_abs: f64,
        frame: WorkspaceFrame<'_>,
    ) -> Result<()> {
        let n = self.inner.real_len;
        let clen = self.inner.complex_len;
        match ScaleMode::from_max_abs(max_abs) {
            ScaleMode::Zero => {
                out_re.fill(0.0);
                out_im.fill(0.0);
                Ok(())
            }
            ScaleMode::Direct => self.exec_rfft_direct(norm, input, out_re, out_im, frame),
            ScaleMode::Scaled(exp) => {
                let (sx, frame) = frame.try_alloc::<f64>(n)?;
                let (dr, frame) = frame.try_alloc::<f64>(clen)?;
                let (di, rest) = frame.try_alloc::<f64>(clen)?;
                prescale_slice(input, sx, exp);
                self.exec_rfft_direct(norm, sx, dr, di, rest)?;
                postscale_and_check_split(dr, di, exp)?;
                out_re.copy_from_slice(dr);
                out_im.copy_from_slice(di);
                Ok(())
            }
        }
    }

    /// Compute the peak absolute value of the effective Hermitian-projected spectrum
    /// (excluding `in_im[0]` and, for even `N`, `in_im[N / 2]`), after full finiteness
    /// validation of all bins.
    #[inline]
    fn effective_irfft_max_abs(&self, in_re: &[f64], in_im: &[f64]) -> f64 {
        let mut peak = 0.0_f64;
        for &v in in_re {
            peak = peak.max(v.abs());
        }
        let im_end = if (self.inner.real_len & 1) == 0 {
            self.inner.complex_len - 1
        } else {
            self.inner.complex_len
        };
        if im_end > 1 {
            for &v in &in_im[1..im_end] {
                peak = peak.max(v.abs());
            }
        }
        peak
    }

    fn exec_validated_irfft_split(
        &self,
        norm: FftNorm,
        in_re: &[f64],
        in_im: &[f64],
        output: &mut [f64],
        eff_max_abs: f64,
        frame: WorkspaceFrame<'_>,
    ) -> Result<()> {
        let n = self.inner.real_len;
        let clen = self.inner.complex_len;
        match ScaleMode::from_max_abs(eff_max_abs) {
            ScaleMode::Zero => {
                output.fill(0.0);
                Ok(())
            }
            ScaleMode::Direct => self.exec_irfft_direct(norm, in_re, in_im, output, frame),
            ScaleMode::Scaled(exp) => {
                let (sr, frame) = frame.try_alloc::<f64>(clen)?;
                let (si, frame) = frame.try_alloc::<f64>(clen)?;
                let (dout, rest) = frame.try_alloc::<f64>(n)?;
                prescale_slice(in_re, sr, exp);
                prescale_slice(in_im, si, exp);
                self.exec_irfft_direct(norm, sr, si, dout, rest)?;
                postscale_and_check_real(dout, exp)?;
                output.copy_from_slice(dout);
                Ok(())
            }
        }
    }

    /// Execute a 1D real-to-split-complex `RFFT` using reusable `ws` scratch.
    ///
    /// Leaves `out_re` and `out_im` untouched on any error.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`], [`Error::NonFiniteInput`],
    /// [`Error::NumericalInstability`], or [`Error::AllocationFailed`].
    pub fn rfft_split_into(
        &self,
        norm: FftNorm,
        input: &[f64],
        out_re: &mut [f64],
        out_im: &mut [f64],
        ws: &mut Workspace,
    ) -> Result<()> {
        check_len("input", self.inner.real_len, input.len())?;
        check_len("out_re", self.inner.complex_len, out_re.len())?;
        check_len("out_im", self.inner.complex_len, out_im.len())?;
        let max_abs = scan_finite_slice_max_abs("input", input)?;
        let bytes = self.workspace_bytes()?;
        let frame = ws.try_scope(bytes)?;
        self.exec_validated_rfft_split(norm, input, out_re, out_im, max_abs, frame)
    }

    /// Execute a 1D real-to-interleaved-complex `RFFT` using reusable `ws` scratch.
    ///
    /// Leaves `output` untouched on any error.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`], [`Error::NonFiniteInput`],
    /// [`Error::NumericalInstability`], or [`Error::AllocationFailed`].
    pub fn rfft_into(
        &self,
        norm: FftNorm,
        input: &[f64],
        output: &mut [Complex64],
        ws: &mut Workspace,
    ) -> Result<()> {
        let clen = self.inner.complex_len;
        check_len("input", self.inner.real_len, input.len())?;
        check_len("output", clen, output.len())?;
        let max_abs = scan_finite_slice_max_abs("input", input)?;
        let bytes = self.workspace_bytes()?;
        let frame = ws.try_scope(bytes)?;
        let (or, frame) = frame.try_alloc::<f64>(clen)?;
        let (oi, rest) = frame.try_alloc::<f64>(clen)?;
        self.exec_validated_rfft_split(norm, input, or, oi, max_abs, rest)?;
        for k in 0..clen {
            output[k] = Complex64::new(or[k], oi[k]);
        }
        Ok(())
    }

    /// Execute a 1D split-complex-to-real `IRFFT` using reusable `ws` scratch.
    ///
    /// Validates finiteness of every input bin (including `in_im[0]` and, for even `N`,
    /// `in_im[N / 2]`) before projecting Hermitian endpoints to `0.0`. Leaves `output`
    /// untouched on any error.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`], [`Error::NonFiniteInput`],
    /// [`Error::NumericalInstability`], or [`Error::AllocationFailed`].
    pub fn irfft_split_into(
        &self,
        norm: FftNorm,
        in_re: &[f64],
        in_im: &[f64],
        output: &mut [f64],
        ws: &mut Workspace,
    ) -> Result<()> {
        check_len("in_re", self.inner.complex_len, in_re.len())?;
        check_len("in_im", self.inner.complex_len, in_im.len())?;
        check_len("output", self.inner.real_len, output.len())?;
        let _ = scan_finite_split_max_abs(in_re, in_im)?;
        let eff_max = self.effective_irfft_max_abs(in_re, in_im);
        let bytes = self.workspace_bytes()?;
        let frame = ws.try_scope(bytes)?;
        self.exec_validated_irfft_split(norm, in_re, in_im, output, eff_max, frame)
    }

    /// Execute a 1D interleaved-complex-to-real `IRFFT` using reusable `ws` scratch.
    ///
    /// Leaves `output` untouched on any error.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`], [`Error::NonFiniteInput`],
    /// [`Error::NumericalInstability`], or [`Error::AllocationFailed`].
    pub fn irfft_into(
        &self,
        norm: FftNorm,
        input: &[Complex64],
        output: &mut [f64],
        ws: &mut Workspace,
    ) -> Result<()> {
        let clen = self.inner.complex_len;
        check_len("input", clen, input.len())?;
        check_len("output", self.inner.real_len, output.len())?;
        let _ = scan_finite_complex_max_abs("input", input)?;
        let bytes = self.workspace_bytes()?;
        let frame = ws.try_scope(bytes)?;
        let (ir, frame) = frame.try_alloc::<f64>(clen)?;
        let (ii, rest) = frame.try_alloc::<f64>(clen)?;
        for k in 0..clen {
            ir[k] = input[k].re;
            ii[k] = input[k].im;
        }
        let eff_max = self.effective_irfft_max_abs(ir, ii);
        self.exec_validated_irfft_split(norm, ir, ii, output, eff_max, rest)
    }

    fn exec_rfft_batch_chunk(
        &self,
        norm: FftNorm,
        input: MatRef<'_, f64>,
        mut out_re: MatMut<'_, f64>,
        mut out_im: MatMut<'_, f64>,
        mut frame: WorkspaceFrame<'_>,
    ) -> Result<()> {
        let n = self.inner.real_len;
        let clen = self.inner.complex_len;
        let ncols = input.ncols();
        for c in 0..ncols {
            let max_abs = col_max_abs_finite(input, c);
            if let Some((in_data, in_cs)) = input.try_strided_col_major()
                && out_re.is_col_major()
                && out_im.is_col_major()
                && let (Some(or_col), Some(oi_col)) = (
                    out_re.col_slice_mut(0, c, clen),
                    out_im.col_slice_mut(0, c, clen),
                )
            {
                let in_col = &in_data[c * in_cs..c * in_cs + n];
                self.exec_validated_rfft_split(
                    norm,
                    in_col,
                    or_col,
                    oi_col,
                    max_abs,
                    frame.reborrow(),
                )?;
                continue;
            }
            let child = frame.reborrow();
            let (in_col, child) = child.try_alloc::<f64>(n)?;
            let (or_col, child) = child.try_alloc::<f64>(clen)?;
            let (oi_col, rest) = child.try_alloc::<f64>(clen)?;
            for r in 0..n {
                in_col[r] = input[(r, c)];
            }
            self.exec_validated_rfft_split(norm, in_col, or_col, oi_col, max_abs, rest)?;
            for k in 0..clen {
                out_re[(k, c)] = or_col[k];
                out_im[(k, c)] = oi_col[k];
            }
        }
        Ok(())
    }

    /// Execute a batched real-to-split-complex `RFFT` over every column of `input` under `par`.
    ///
    /// Leaves `out_re` and `out_im` untouched on any error.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`], [`Error::NonFiniteInput`],
    /// [`Error::NumericalInstability`], or [`Error::AllocationFailed`].
    #[allow(
        clippy::too_many_arguments,
        reason = "Batched RFFT takes norm, input MatRef, split real/imag MatMut outputs, Par, and Workspace."
    )]
    pub fn rfft_batch_split_into(
        &self,
        norm: FftNorm,
        input: MatRef<'_, f64>,
        mut out_re: MatMut<'_, f64>,
        mut out_im: MatMut<'_, f64>,
        par: Par,
        ws: &mut Workspace,
    ) -> Result<()> {
        let n = self.inner.real_len;
        let clen = self.inner.complex_len;
        let ncols = input.ncols();
        check_len("input.nrows", n, input.nrows())?;
        check_len("out_re.nrows", clen, out_re.nrows())?;
        check_len("out_re.ncols", ncols, out_re.ncols())?;
        check_len("out_im.nrows", clen, out_im.nrows())?;
        check_len("out_im.ncols", ncols, out_im.ncols())?;
        if ncols == 0 {
            return Ok(());
        }
        validate_finite_mat_checked("input", input)?;

        let bytes = self.batch_workspace_bytes(ncols, par)?;
        let mut frame = ws.try_scope(bytes)?;

        // Pre-validate extreme-scale columns before touching outputs.
        for c in 0..ncols {
            let max_abs = col_max_abs_finite(input, c);
            if let ScaleMode::Scaled(exp) = ScaleMode::from_max_abs(max_abs) {
                let child = frame.reborrow();
                let (sx, child) = child.try_alloc::<f64>(n)?;
                let (dr, child) = child.try_alloc::<f64>(clen)?;
                let (di, rest) = child.try_alloc::<f64>(clen)?;
                let shift = -exp;
                for r in 0..n {
                    sx[r] = linearspan_core::norm::scale_by_pow2_exp(input[(r, c)], shift);
                }
                self.exec_rfft_direct(norm, sx, dr, di, rest)?;
                postscale_and_check_split(dr, di, exp)?;
            }
        }

        let workers = resolve_batch_workers(n, ncols, par);
        if workers <= 1 {
            return self.exec_rfft_batch_chunk(norm, input, out_re, out_im, frame);
        }

        let base = ncols / workers;
        let rem = ncols % workers;
        let per_worker = self.workspace_bytes()?;

        if out_re.is_col_major() && out_im.is_col_major() {
            let slots: [Mutex<Option<RfftColTask<'_>>>; MAX_WORKERS] =
                core::array::from_fn(|_| Mutex::new(None));
            let mut cur_or = out_re;
            let mut cur_oi = out_im;
            let mut cur_frame = frame;
            let mut c0 = 0_usize;
            for (idx, slot) in slots.iter().enumerate().take(workers) {
                let w = base + usize::from(idx < rem);
                let (or_h, or_t) = cur_or.split_at_col_mut(w)?;
                let (oi_h, oi_t) = cur_oi.split_at_col_mut(w)?;
                let (wf, rest_f) = cur_frame.try_split_bytes(per_worker)?;
                cur_or = or_t;
                cur_oi = oi_t;
                cur_frame = rest_f;
                if let Ok(mut g) = slot.lock() {
                    *g = Some(RfftColTask {
                        c0,
                        width: w,
                        out_re: or_h,
                        out_im: oi_h,
                        wf,
                    });
                }
                c0 += w;
            }
            let first_err: Mutex<Option<Error>> = Mutex::new(None);
            execute_chunks(par, workers, 1, |start, end| {
                for slot in &slots[start..end] {
                    let task = slot.lock().ok().and_then(|mut g| g.take());
                    if let Some(t) = task {
                        let res = input.subcols(t.c0, t.width).and_then(|in_sub| {
                            self.exec_rfft_batch_chunk(norm, in_sub, t.out_re, t.out_im, t.wf)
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

        let tasks: [Mutex<Option<RfftStagedTask<'_>>>; MAX_WORKERS] =
            core::array::from_fn(|_| Mutex::new(None));
        let done: [Mutex<Option<RfftStagedDone<'_>>>; MAX_WORKERS] =
            core::array::from_fn(|_| Mutex::new(None));
        let mut cur_frame = frame;
        let mut c0 = 0_usize;
        for (idx, slot) in tasks.iter().enumerate().take(workers) {
            let w = base + usize::from(idx < rem);
            let (sr, rest) = cur_frame.try_alloc::<f64>(clen * w)?;
            let (si, rest) = rest.try_alloc::<f64>(clen * w)?;
            let (wf, rest) = rest.try_split_bytes(per_worker)?;
            cur_frame = rest;
            if let Ok(mut g) = slot.lock() {
                *g = Some(RfftStagedTask {
                    c0,
                    width: w,
                    sr,
                    si,
                    wf,
                });
            }
            c0 += w;
        }
        let first_err: Mutex<Option<Error>> = Mutex::new(None);
        execute_chunks(par, workers, 1, |start, end| {
            for (task_slot, done_slot) in tasks[start..end].iter().zip(&done[start..end]) {
                let task = task_slot.lock().ok().and_then(|mut g| g.take());
                if let Some(t) = task {
                    let res =
                        self.exec_rfft_staged_chunk(norm, input, t.c0, t.width, t.sr, t.si, t.wf);
                    if let Err(err) = res
                        && let Ok(mut eg) = first_err.lock()
                        && eg.is_none()
                    {
                        *eg = Some(err);
                    }
                    if let Ok(mut g) = done_slot.lock() {
                        *g = Some(RfftStagedDone {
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
            if let Ok(mut g) = slot.lock()
                && let Some(d) = g.take()
            {
                for off in 0..d.width {
                    let b = off * clen;
                    for k in 0..clen {
                        out_re[(k, d.c0 + off)] = d.sr[b + k];
                        out_im[(k, d.c0 + off)] = d.si[b + k];
                    }
                }
            }
        }
        Ok(())
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "Stages a parallel RFFT worker chunk into disjoint col-major output slices."
    )]
    fn exec_rfft_staged_chunk(
        &self,
        norm: FftNorm,
        input: MatRef<'_, f64>,
        col_start: usize,
        width: usize,
        sr: &mut [f64],
        si: &mut [f64],
        wf: WorkspaceFrame<'_>,
    ) -> Result<()> {
        let clen = self.inner.complex_len;
        let in_sub = input.subcols(col_start, width)?;
        let or_m = MatMut::from_col_major_slice_mut(sr, clen, width)?;
        let oi_m = MatMut::from_col_major_slice_mut(si, clen, width)?;
        self.exec_rfft_batch_chunk(norm, in_sub, or_m, oi_m, wf)
    }

    fn exec_irfft_batch_chunk(
        &self,
        norm: FftNorm,
        in_re: MatRef<'_, f64>,
        in_im: MatRef<'_, f64>,
        mut output: MatMut<'_, f64>,
        mut frame: WorkspaceFrame<'_>,
    ) -> Result<()> {
        let n = self.inner.real_len;
        let clen = self.inner.complex_len;
        let ncols = in_re.ncols();
        for c in 0..ncols {
            if let (Some((ir_data, ir_cs)), Some((ii_data, ii_cs))) =
                (in_re.try_strided_col_major(), in_im.try_strided_col_major())
                && output.is_col_major()
                && let Some(out_col) = output.col_slice_mut(0, c, n)
            {
                let ir_col = &ir_data[c * ir_cs..c * ir_cs + clen];
                let ii_col = &ii_data[c * ii_cs..c * ii_cs + clen];
                let eff_max = self.effective_irfft_max_abs(ir_col, ii_col);
                self.exec_validated_irfft_split(
                    norm,
                    ir_col,
                    ii_col,
                    out_col,
                    eff_max,
                    frame.reborrow(),
                )?;
                continue;
            }
            let child = frame.reborrow();
            let (ir_col, child) = child.try_alloc::<f64>(clen)?;
            let (ii_col, child) = child.try_alloc::<f64>(clen)?;
            let (out_col, rest) = child.try_alloc::<f64>(n)?;
            for k in 0..clen {
                ir_col[k] = in_re[(k, c)];
                ii_col[k] = in_im[(k, c)];
            }
            let eff_max = self.effective_irfft_max_abs(ir_col, ii_col);
            self.exec_validated_irfft_split(norm, ir_col, ii_col, out_col, eff_max, rest)?;
            for r in 0..n {
                output[(r, c)] = out_col[r];
            }
        }
        Ok(())
    }

    /// Execute a batched split-complex-to-real `IRFFT` over every column of `(in_re, in_im)`
    /// under `par`.
    ///
    /// Leaves `output` untouched on any error.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`], [`Error::NonFiniteInput`],
    /// [`Error::NumericalInstability`], or [`Error::AllocationFailed`].
    #[allow(
        clippy::too_many_arguments,
        reason = "Batched IRFFT takes norm, split real/imag MatRef inputs, output MatMut, Par, and Workspace."
    )]
    pub fn irfft_batch_split_into(
        &self,
        norm: FftNorm,
        in_re: MatRef<'_, f64>,
        in_im: MatRef<'_, f64>,
        mut output: MatMut<'_, f64>,
        par: Par,
        ws: &mut Workspace,
    ) -> Result<()> {
        let n = self.inner.real_len;
        let clen = self.inner.complex_len;
        let ncols = in_re.ncols();
        check_len("in_re.nrows", clen, in_re.nrows())?;
        check_len("in_im.nrows", clen, in_im.nrows())?;
        check_len("in_im.ncols", ncols, in_im.ncols())?;
        check_len("output.nrows", n, output.nrows())?;
        check_len("output.ncols", ncols, output.ncols())?;
        if ncols == 0 {
            return Ok(());
        }
        validate_finite_mat_checked("in_re", in_re)?;
        validate_finite_mat_checked("in_im", in_im)?;

        let bytes = self.batch_workspace_bytes(ncols, par)?;
        let mut frame = ws.try_scope(bytes)?;

        // Pre-validate extreme-scale columns before touching output.
        let im_end = if (n & 1) == 0 { clen - 1 } else { clen };
        for c in 0..ncols {
            let mut peak = col_max_abs_finite(in_re, c);
            for k in 1..im_end {
                peak = peak.max(in_im[(k, c)].abs());
            }
            if let ScaleMode::Scaled(exp) = ScaleMode::from_max_abs(peak) {
                let child = frame.reborrow();
                let (sr, child) = child.try_alloc::<f64>(clen)?;
                let (si, child) = child.try_alloc::<f64>(clen)?;
                let (dout, rest) = child.try_alloc::<f64>(n)?;
                let shift = -exp;
                for k in 0..clen {
                    sr[k] = linearspan_core::norm::scale_by_pow2_exp(in_re[(k, c)], shift);
                    si[k] = linearspan_core::norm::scale_by_pow2_exp(in_im[(k, c)], shift);
                }
                self.exec_irfft_direct(norm, sr, si, dout, rest)?;
                postscale_and_check_real(dout, exp)?;
            }
        }

        let workers = resolve_batch_workers(n, ncols, par);
        if workers <= 1 {
            return self.exec_irfft_batch_chunk(norm, in_re, in_im, output, frame);
        }

        let base = ncols / workers;
        let rem = ncols % workers;
        let per_worker = self.workspace_bytes()?;

        if output.is_col_major() {
            let slots: [Mutex<Option<IrfftColTask<'_>>>; MAX_WORKERS] =
                core::array::from_fn(|_| Mutex::new(None));
            let mut cur_out = output;
            let mut cur_frame = frame;
            let mut c0 = 0_usize;
            for (idx, slot) in slots.iter().enumerate().take(workers) {
                let w = base + usize::from(idx < rem);
                let (oh, ot) = cur_out.split_at_col_mut(w)?;
                let (wf, rest_f) = cur_frame.try_split_bytes(per_worker)?;
                cur_out = ot;
                cur_frame = rest_f;
                if let Ok(mut g) = slot.lock() {
                    *g = Some(IrfftColTask {
                        c0,
                        width: w,
                        out: oh,
                        wf,
                    });
                }
                c0 += w;
            }
            let first_err: Mutex<Option<Error>> = Mutex::new(None);
            execute_chunks(par, workers, 1, |start, end| {
                for slot in &slots[start..end] {
                    let task = slot.lock().ok().and_then(|mut g| g.take());
                    if let Some(t) = task {
                        let res = in_re.subcols(t.c0, t.width).and_then(|ir_sub| {
                            in_im.subcols(t.c0, t.width).and_then(|ii_sub| {
                                self.exec_irfft_batch_chunk(norm, ir_sub, ii_sub, t.out, t.wf)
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

        let tasks: [Mutex<Option<IrfftStagedTask<'_>>>; MAX_WORKERS] =
            core::array::from_fn(|_| Mutex::new(None));
        let done: [Mutex<Option<IrfftStagedDone<'_>>>; MAX_WORKERS] =
            core::array::from_fn(|_| Mutex::new(None));
        let mut cur_frame = frame;
        let mut c0 = 0_usize;
        for (idx, slot) in tasks.iter().enumerate().take(workers) {
            let w = base + usize::from(idx < rem);
            let (so, rest) = cur_frame.try_alloc::<f64>(n * w)?;
            let (wf, rest) = rest.try_split_bytes(per_worker)?;
            cur_frame = rest;
            if let Ok(mut g) = slot.lock() {
                *g = Some(IrfftStagedTask {
                    c0,
                    width: w,
                    so,
                    wf,
                });
            }
            c0 += w;
        }
        let first_err: Mutex<Option<Error>> = Mutex::new(None);
        execute_chunks(par, workers, 1, |start, end| {
            for (task_slot, done_slot) in tasks[start..end].iter().zip(&done[start..end]) {
                let task = task_slot.lock().ok().and_then(|mut g| g.take());
                if let Some(t) = task {
                    let res =
                        self.exec_irfft_staged_chunk(norm, in_re, in_im, t.c0, t.width, t.so, t.wf);
                    if let Err(err) = res
                        && let Ok(mut eg) = first_err.lock()
                        && eg.is_none()
                    {
                        *eg = Some(err);
                    }
                    if let Ok(mut g) = done_slot.lock() {
                        *g = Some(IrfftStagedDone {
                            c0: t.c0,
                            width: t.width,
                            so: t.so,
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
            if let Ok(mut g) = slot.lock()
                && let Some(d) = g.take()
            {
                for off in 0..d.width {
                    let b = off * n;
                    for r in 0..n {
                        output[(r, d.c0 + off)] = d.so[b + r];
                    }
                }
            }
        }
        Ok(())
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "Stages a parallel IRFFT worker chunk into a disjoint col-major output slice."
    )]
    fn exec_irfft_staged_chunk(
        &self,
        norm: FftNorm,
        in_re: MatRef<'_, f64>,
        in_im: MatRef<'_, f64>,
        col_start: usize,
        width: usize,
        so: &mut [f64],
        wf: WorkspaceFrame<'_>,
    ) -> Result<()> {
        let n = self.inner.real_len;
        let ir_sub = in_re.subcols(col_start, width)?;
        let ii_sub = in_im.subcols(col_start, width)?;
        let o_mat = MatMut::from_col_major_slice_mut(so, n, width)?;
        self.exec_irfft_batch_chunk(norm, ir_sub, ii_sub, o_mat, wf)
    }
}

/// PocketFFT real half-complex Stockham forward stage for odd `{3, 5}`-smooth lengths.
fn odd_hc_fwd_stage(stage: &StageTwiddles, src: &[f64], dst: &mut [f64]) {
    let r = stage.radix;
    let l = stage.l;
    let m = stage.m;
    let rl = r * l;
    let lh = (l - 1) / 2;

    match r {
        3 => {
            for q in 0..m {
                let base = rl * q;
                let z0 = src[l * q];
                let z1 = src[l * (q + m)];
                let z2 = src[l * (q + 2 * m)];
                let s1 = z1 + z2;
                let d1 = z1 - z2;
                dst[base] = z0 + s1;
                dst[base + 2 * l - 1] = (-0.5_f64).mul_add(s1, z0);
                dst[base + 2 * l] = -C3_SIN * d1;

                for j in 1..=lh {
                    let s0 = l * q + 2 * j - 1;
                    let s1_idx = l * (q + m) + 2 * j - 1;
                    let s2_idx = l * (q + 2 * m) + 2 * j - 1;
                    let (z1r, z1i) =
                        cmul_twiddle(src[s1_idx], src[s1_idx + 1], stage.cos[j], stage.sin[j]);
                    let (z2r, z2i) = cmul_twiddle(
                        src[s2_idx],
                        src[s2_idx + 1],
                        stage.cos[l + j],
                        stage.sin[l + j],
                    );
                    let y = butterfly3_scalar(src[s0], src[s0 + 1], z1r, z1i, z2r, z2i);
                    // y0 -> hc(j), y1 -> hc(j + l), conj(y2) -> hc(l - j)
                    dst[base + 2 * j - 1] = y[0].0;
                    dst[base + 2 * j] = y[0].1;
                    dst[base + 2 * (j + l) - 1] = y[1].0;
                    dst[base + 2 * (j + l)] = y[1].1;
                    dst[base + 2 * (l - j) - 1] = y[2].0;
                    dst[base + 2 * (l - j)] = -y[2].1;
                }
            }
        }
        5 => {
            for q in 0..m {
                let base = rl * q;
                let z0 = src[l * q];
                let z1 = src[l * (q + m)];
                let z2 = src[l * (q + 2 * m)];
                let z3 = src[l * (q + 3 * m)];
                let z4 = src[l * (q + 4 * m)];
                let s1 = z1 + z4;
                let d1 = z1 - z4;
                let s2 = z2 + z3;
                let d2 = z2 - z3;
                dst[base] = z0 + (s1 + s2);
                dst[base + 2 * l - 1] = z0 + C5_COS1.mul_add(s1, -C5_COS2 * s2);
                dst[base + 2 * l] = -C5_SIN1.mul_add(d1, C5_SIN2 * d2);
                dst[base + 4 * l - 1] = z0 + (-C5_COS2).mul_add(s1, C5_COS1 * s2);
                dst[base + 4 * l] = -C5_SIN2.mul_add(d1, -C5_SIN1 * d2);

                for j in 1..=lh {
                    let s0 = l * q + 2 * j - 1;
                    let s1_idx = l * (q + m) + 2 * j - 1;
                    let s2_idx = l * (q + 2 * m) + 2 * j - 1;
                    let s3_idx = l * (q + 3 * m) + 2 * j - 1;
                    let s4_idx = l * (q + 4 * m) + 2 * j - 1;
                    let (z1r, z1i) =
                        cmul_twiddle(src[s1_idx], src[s1_idx + 1], stage.cos[j], stage.sin[j]);
                    let (z2r, z2i) = cmul_twiddle(
                        src[s2_idx],
                        src[s2_idx + 1],
                        stage.cos[l + j],
                        stage.sin[l + j],
                    );
                    let (z3r, z3i) = cmul_twiddle(
                        src[s3_idx],
                        src[s3_idx + 1],
                        stage.cos[2 * l + j],
                        stage.sin[2 * l + j],
                    );
                    let (z4r, z4i) = cmul_twiddle(
                        src[s4_idx],
                        src[s4_idx + 1],
                        stage.cos[3 * l + j],
                        stage.sin[3 * l + j],
                    );
                    let y = butterfly5_scalar(
                        src[s0],
                        src[s0 + 1],
                        z1r,
                        z1i,
                        z2r,
                        z2i,
                        z3r,
                        z3i,
                        z4r,
                        z4i,
                    );
                    // y0 -> hc(j), y1 -> hc(j+l), y2 -> hc(j+2l), conj(y3) -> hc(2l-j), conj(y4) -> hc(l-j)
                    dst[base + 2 * j - 1] = y[0].0;
                    dst[base + 2 * j] = y[0].1;
                    dst[base + 2 * (j + l) - 1] = y[1].0;
                    dst[base + 2 * (j + l)] = y[1].1;
                    dst[base + 2 * (j + 2 * l) - 1] = y[2].0;
                    dst[base + 2 * (j + 2 * l)] = y[2].1;
                    dst[base + 2 * (2 * l - j) - 1] = y[3].0;
                    dst[base + 2 * (2 * l - j)] = -y[3].1;
                    dst[base + 2 * (l - j) - 1] = y[4].0;
                    dst[base + 2 * (l - j)] = -y[4].1;
                }
            }
        }
        _ => {}
    }
}

/// Complex multiply `(xr + i xi) * (c + i s)` for backward half-complex twiddle step.
#[inline(always)]
fn cmul_pos_twiddle(xr: f64, xi: f64, c: f64, s: f64) -> (f64, f64) {
    (xr.mul_add(c, -xi * s), xr.mul_add(s, xi * c))
}

/// PocketFFT real half-complex Stockham backward stage for odd `{3, 5}`-smooth lengths.
fn odd_hc_bwd_stage(stage: &StageTwiddles, src: &[f64], dst: &mut [f64]) {
    let r = stage.radix;
    let l = stage.l;
    let m = stage.m;
    let rl = r * l;
    let lh = (l - 1) / 2;

    match r {
        3 => {
            let two_c3 = 2.0 * C3_SIN;
            for q in 0..m {
                let base = rl * q;
                let y0 = src[base];
                let y1r = src[base + 2 * l - 1];
                let y1i = src[base + 2 * l];
                let mr = y0 - y1r;
                dst[l * q] = y0 + 2.0 * y1r;
                dst[l * (q + m)] = (-two_c3).mul_add(y1i, mr);
                dst[l * (q + 2 * m)] = two_c3.mul_add(y1i, mr);

                for j in 1..=lh {
                    let (y0r, y0i) = (src[base + 2 * j - 1], src[base + 2 * j]);
                    let (y1r, y1i) = (src[base + 2 * (j + l) - 1], src[base + 2 * (j + l)]);
                    let (y2r, y2i) = (src[base + 2 * (l - j) - 1], -src[base + 2 * (l - j)]);
                    // Backward Radix-3 via conjugate swap: pass (im, re) into forward butterfly3.
                    let z = butterfly3_scalar(y0i, y0r, y1i, y1r, y2i, y2r);
                    let d0 = l * q + 2 * j - 1;
                    dst[d0] = z[0].1;
                    dst[d0 + 1] = z[0].0;

                    let (x1r, x1i) = cmul_pos_twiddle(z[1].1, z[1].0, stage.cos[j], stage.sin[j]);
                    let d1 = l * (q + m) + 2 * j - 1;
                    dst[d1] = x1r;
                    dst[d1 + 1] = x1i;

                    let (x2r, x2i) =
                        cmul_pos_twiddle(z[2].1, z[2].0, stage.cos[l + j], stage.sin[l + j]);
                    let d2 = l * (q + 2 * m) + 2 * j - 1;
                    dst[d2] = x2r;
                    dst[d2 + 1] = x2i;
                }
            }
        }
        5 => {
            for q in 0..m {
                let base = rl * q;
                let y0 = src[base];
                let (y1r, y1i) = (src[base + 2 * l - 1], src[base + 2 * l]);
                let (y2r, y2i) = (src[base + 4 * l - 1], src[base + 4 * l]);
                let ar = y0 + 2.0 * C5_COS1.mul_add(y1r, -C5_COS2 * y2r);
                let qr = 2.0 * C5_SIN1.mul_add(y1i, C5_SIN2 * y2i);
                let br = y0 + 2.0 * (-C5_COS2).mul_add(y1r, C5_COS1 * y2r);
                let pr = 2.0 * C5_SIN2.mul_add(y1i, -C5_SIN1 * y2i);
                dst[l * q] = y0 + 2.0 * (y1r + y2r);
                dst[l * (q + m)] = ar - qr;
                dst[l * (q + 2 * m)] = br - pr;
                dst[l * (q + 3 * m)] = br + pr;
                dst[l * (q + 4 * m)] = ar + qr;

                for j in 1..=lh {
                    let (y0r, y0i) = (src[base + 2 * j - 1], src[base + 2 * j]);
                    let (y1r, y1i) = (src[base + 2 * (j + l) - 1], src[base + 2 * (j + l)]);
                    let (y2r, y2i) = (src[base + 2 * (j + 2 * l) - 1], src[base + 2 * (j + 2 * l)]);
                    let (y3r, y3i) = (
                        src[base + 2 * (2 * l - j) - 1],
                        -src[base + 2 * (2 * l - j)],
                    );
                    let (y4r, y4i) = (src[base + 2 * (l - j) - 1], -src[base + 2 * (l - j)]);
                    // Backward Radix-5 via conjugate swap.
                    let z = butterfly5_scalar(y0i, y0r, y1i, y1r, y2i, y2r, y3i, y3r, y4i, y4r);
                    let d0 = l * q + 2 * j - 1;
                    dst[d0] = z[0].1;
                    dst[d0 + 1] = z[0].0;

                    let (x1r, x1i) = cmul_pos_twiddle(z[1].1, z[1].0, stage.cos[j], stage.sin[j]);
                    let d1 = l * (q + m) + 2 * j - 1;
                    dst[d1] = x1r;
                    dst[d1 + 1] = x1i;

                    let (x2r, x2i) =
                        cmul_pos_twiddle(z[2].1, z[2].0, stage.cos[l + j], stage.sin[l + j]);
                    let d2 = l * (q + 2 * m) + 2 * j - 1;
                    dst[d2] = x2r;
                    dst[d2 + 1] = x2i;

                    let (x3r, x3i) = cmul_pos_twiddle(
                        z[3].1,
                        z[3].0,
                        stage.cos[2 * l + j],
                        stage.sin[2 * l + j],
                    );
                    let d3 = l * (q + 3 * m) + 2 * j - 1;
                    dst[d3] = x3r;
                    dst[d3 + 1] = x3i;

                    let (x4r, x4i) = cmul_pos_twiddle(
                        z[4].1,
                        z[4].0,
                        stage.cos[3 * l + j],
                        stage.sin[3 * l + j],
                    );
                    let d4 = l * (q + 4 * m) + 2 * j - 1;
                    dst[d4] = x4r;
                    dst[d4 + 1] = x4i;
                }
            }
        }
        _ => {}
    }
}

/// Compute the exact 64-byte aligned workspace byte budget for a 1D `RFFT` / `IRFFT` of real
/// length `real_len` without constructing twiddle tables.
///
/// # Errors
///
/// Returns [`Error::InvalidInput`] if `real_len == 0` or padding overflows, or
/// [`Error::AllocationFailed`] if the byte budget overflows `isize::MAX`.
pub fn rfft_workspace_bytes(real_len: usize) -> Result<usize> {
    if real_len == 0 {
        return Err(Error::InvalidInput {
            detail: "RFFT length must be >= 1".to_owned(),
        });
    }
    let clen = real_len / 2 + 1;
    let core = if real_len == 1 {
        0
    } else if (real_len & 1) == 0 {
        let h = real_len / 2;
        let h_bufs = checked_mul_bytes(Workspace::bytes_for::<f64>(h)?, 4)?;
        checked_add_bytes(h_bufs, fft_core_workspace_bytes(h)?)?
    } else {
        let (_, rem) = factor_smooth_radices(real_len);
        if rem == 1 {
            checked_mul_bytes(Workspace::bytes_for::<f64>(real_len)?, 2)?
        } else {
            let min_pad = real_len
                .checked_mul(2)
                .and_then(|v| v.checked_sub(1))
                .ok_or_else(|| Error::InvalidInput {
                    detail: format!("Bluestein padding length overflows usize for len={real_len}"),
                })?;
            let pad_len = next_smooth_len(min_pad)?;
            let buf_bytes = checked_mul_bytes(Workspace::bytes_for::<f64>(pad_len)?, 4)?;
            checked_add_bytes(buf_bytes, fft_core_workspace_bytes(pad_len)?)?
        }
    };
    let real_stage = checked_mul_bytes(Workspace::bytes_for::<f64>(real_len)?, 2)?;
    let cplx_stage = checked_mul_bytes(Workspace::bytes_for::<f64>(clen)?, 4)?;
    checked_add_bytes(checked_add_bytes(real_stage, cplx_stage)?, core)
}

/// Convenience Tier-1 unnormalized forward 1D `RFFT` (`FftNorm::Backward`).
///
/// # Errors
///
/// Returns [`Error::InvalidInput`] if `input` is empty, [`Error::NonFiniteInput`] if any entry
/// is non-finite, [`Error::NumericalInstability`] on overflow/total underflow, or
/// [`Error::AllocationFailed`] on allocation failure.
pub fn rfft(input: &[f64]) -> Result<Vec<Complex64>> {
    let plan = RfftPlan::new(input.len())?;
    let mut output = vec![Complex64::new(0.0, 0.0); plan.complex_len()];
    with_tls_workspace(|ws| plan.rfft_into(FftNorm::Backward, input, &mut output, ws))?;
    Ok(output)
}

/// Convenience Tier-1 `1 / real_len` normalized inverse 1D `IRFFT` (`FftNorm::Backward`).
///
/// # Errors
///
/// Returns [`Error::InvalidInput`] if `real_len == 0`, [`Error::DimensionMismatch`] if
/// `input.len() != real_len / 2 + 1`, [`Error::NonFiniteInput`] if any bin is non-finite,
/// [`Error::NumericalInstability`] on overflow/total underflow, or
/// [`Error::AllocationFailed`] on allocation failure.
pub fn irfft(input: &[Complex64], real_len: usize) -> Result<Vec<f64>> {
    let plan = RfftPlan::new(real_len)?;
    let mut output = vec![0.0_f64; real_len];
    with_tls_workspace(|ws| plan.irfft_into(FftNorm::Backward, input, &mut output, ws))?;
    Ok(output)
}
