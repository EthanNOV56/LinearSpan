//! Makhoul single-length-$N$ `DCT-II`, `DCT-III`, and `IDCT-II` plans (`DctPlan`, `DctNorm`)
//! supporting all even and odd lengths $N \ge 1$, extreme-scale equilibration, and zero-alloc
//! batched parallel execution.

use std::sync::{Arc, Mutex};

use linearspan_core::arena::with_tls_workspace;
use linearspan_core::{
    Error, MatMut, MatRef, Par, Result, Workspace, WorkspaceFrame, execute_chunks,
};

use crate::plan::{FftNorm, MAX_WORKERS, resolve_batch_workers};
use crate::real::{RfftPlan, rfft_workspace_bytes};
use crate::scale::{
    ScaleMode, check_len, checked_add_bytes, checked_mul_bytes, col_max_abs_finite,
    postscale_and_check_real, prescale_slice, scan_finite_slice_max_abs,
    validate_finite_mat_checked,
};
use crate::twiddle::sincos_2pi_ratio;

/// $\sqrt{2}$ bit pattern for Makhoul even-length midpoint bin $N / 2$.
const SQRT_2: f64 = core::f64::consts::SQRT_2;

/// Normalization convention for `DCT-II`, `DCT-III`, and `IDCT-II` matching `scipy.fft`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum DctNorm {
    /// Unnormalized `DCT-II` / `DCT-III` (`2 * sum` / `X[0] + 2 * sum`) with `1 / (2N)` on
    /// `IDCT-II` (default, matching `scipy.fft.dct(..., norm="backward")`).
    #[default]
    Backward,
    /// Orthonormal DCT matrix $Q^\top Q = I$ (`IDCT-II == DCT-III`, matching
    /// `scipy.fft.dct(..., norm="ortho")`).
    Ortho,
}

struct DctColTask<'a> {
    c0: usize,
    width: usize,
    out: MatMut<'a, f64>,
    wf: WorkspaceFrame<'a>,
}

struct DctInPlaceTask<'a> {
    data: MatMut<'a, f64>,
    wf: WorkspaceFrame<'a>,
}

struct DctStagedTask<'a> {
    c0: usize,
    width: usize,
    buf: &'a mut [f64],
    wf: WorkspaceFrame<'a>,
}

struct DctStagedDone<'a> {
    c0: usize,
    width: usize,
    buf: &'a mut [f64],
}

#[derive(Debug)]
struct DctPlanInner {
    len: usize,
    rfft: RfftPlan,
    /// Precomputed `(cos(pi*k/(2N)), sin(pi*k/(2N)))` for `k in 0..((N + 1) / 2)`.
    tw_cos: Vec<f64>,
    tw_sin: Vec<f64>,
}

/// Reusable, immutable 1D and batched Makhoul `DCT-II` / `DCT-III` / `IDCT-II` plan
/// (`Clone`, `Debug`, `Send`, `Sync`).
///
/// ## Phase-2 Composition
///
/// Track 9 randomized sketching (SRHT / orthogonal DCT) invokes
/// [`Self::dct2_batch_in_place`] with [`DctNorm::Ortho`] across all $d$ sketch columns in
/// strictly `0` heap allocations and `0`-ULP `1T == NT` reproducibility.
#[derive(Debug, Clone)]
pub struct DctPlan {
    inner: Arc<DctPlanInner>,
}

impl DctPlan {
    /// Construct a reusable DCT plan for length `len >= 1`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidInput`] if `len == 0` or padding overflows `usize`, or
    /// [`Error::AllocationFailed`] on allocation failure.
    pub fn new(len: usize) -> Result<Self> {
        if len == 0 {
            return Err(Error::InvalidInput {
                detail: "DCT length must be >= 1".to_owned(),
            });
        }
        let rfft = RfftPlan::new(len)?;
        let h = len.div_ceil(2);
        let denom = (len as u64)
            .checked_mul(4)
            .ok_or_else(|| Error::InvalidInput {
                detail: format!("DCT length {len} exceeds 62-bit twiddle range"),
            })?;
        let mut tw_cos = Vec::with_capacity(h);
        let mut tw_sin = Vec::with_capacity(h);
        for k in 0..h {
            let (c, s) = sincos_2pi_ratio(k as u64, denom);
            tw_cos.push(c);
            tw_sin.push(s);
        }
        Ok(Self {
            inner: Arc::new(DctPlanInner {
                len,
                rfft,
                tw_cos,
                tw_sin,
            }),
        })
    }

    /// Returns the transform length `N >= 1`.
    #[inline]
    #[must_use]
    #[allow(
        clippy::len_without_is_empty,
        reason = "DctPlan always has strictly positive length >= 1."
    )]
    pub fn len(&self) -> usize {
        self.inner.len
    }

    /// Exact 64-byte aligned workspace byte budget sufficient for all 1D `DCT-II`, `DCT-III`,
    /// and `IDCT-II` methods on this plan (including in-place and extreme-scale equilibration).
    ///
    /// # Errors
    ///
    /// Returns [`Error::AllocationFailed`] if the byte budget overflows `isize::MAX`.
    pub fn workspace_bytes(&self) -> Result<usize> {
        let n = self.inner.len;
        let clen = self.inner.rfft.complex_len();
        let real_bufs = checked_mul_bytes(Workspace::bytes_for::<f64>(n)?, 5)?;
        let cplx_bufs = checked_mul_bytes(Workspace::bytes_for::<f64>(clen)?, 2)?;
        let outer = checked_add_bytes(real_bufs, cplx_bufs)?;
        checked_add_bytes(outer, self.inner.rfft.core_workspace_bytes()?)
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
        let per_worker = self.workspace_bytes()?;
        if workers <= 1 {
            return Ok(per_worker);
        }
        let chunk_cols = ncols.div_ceil(workers);
        let stage_elems = n.checked_mul(chunk_cols).ok_or(Error::AllocationFailed {
            bytes: usize::MAX,
            align: 64,
        })?;
        let out_stage = Workspace::bytes_for::<f64>(stage_elems)?;
        checked_mul_bytes(checked_add_bytes(per_worker, out_stage)?, workers)
    }

    /// Direct unvalidated Makhoul `DCT-II` (`input -> output`).
    fn exec_dct2_direct(
        &self,
        norm: DctNorm,
        input: &[f64],
        output: &mut [f64],
        frame: WorkspaceFrame<'_>,
    ) -> Result<()> {
        let n = self.inner.len;
        if n == 1 {
            output[0] = match norm {
                DctNorm::Backward => 2.0 * input[0],
                DctNorm::Ortho => input[0],
            };
            return Ok(());
        }
        let h = n.div_ceil(2);
        let half = n / 2;
        let clen = self.inner.rfft.complex_len();
        let (v, frame) = frame.try_alloc::<f64>(n)?;
        let (vr, frame) = frame.try_alloc::<f64>(clen)?;
        let (vi, rest) = frame.try_alloc::<f64>(clen)?;

        for m in 0..h {
            v[m] = input[2 * m];
        }
        for m in 0..half {
            v[n - 1 - m] = input[2 * m + 1];
        }

        self.inner
            .rfft
            .exec_rfft_direct(FftNorm::Backward, v, vr, vi, rest)?;

        output[0] = 2.0 * vr[0];
        for k in 1..h {
            let ck = self.inner.tw_cos[k];
            let sk = self.inner.tw_sin[k];
            output[k] = 2.0 * ck.mul_add(vr[k], sk * vi[k]);
            output[n - k] = 2.0 * sk.mul_add(vr[k], -ck * vi[k]);
        }
        if (n & 1) == 0 {
            output[half] = SQRT_2 * vr[half];
        }

        if norm == DctNorm::Ortho {
            let s0 = (0.25 / (n as f64)).sqrt();
            let sk = (0.5 / (n as f64)).sqrt();
            output[0] *= s0;
            for val in &mut output[1..] {
                *val *= sk;
            }
        }
        Ok(())
    }

    /// Direct unvalidated Makhoul `DCT-III` (`input -> output`, with optional `extra_scale`).
    fn exec_dct3_direct(
        &self,
        norm: DctNorm,
        extra_scale: f64,
        input: &[f64],
        output: &mut [f64],
        frame: WorkspaceFrame<'_>,
    ) -> Result<()> {
        let n = self.inner.len;
        if n == 1 {
            output[0] = extra_scale * input[0];
            return Ok(());
        }
        let h = n.div_ceil(2);
        let half = n / 2;
        let clen = self.inner.rfft.complex_len();
        let (u, frame) = frame.try_alloc::<f64>(n)?;
        let (wr, frame) = frame.try_alloc::<f64>(clen)?;
        let (wi, rest) = frame.try_alloc::<f64>(clen)?;

        let (s0, sk_scale) = match norm {
            DctNorm::Backward => (extra_scale, extra_scale),
            DctNorm::Ortho => (
                extra_scale * (1.0 / (n as f64)).sqrt(),
                extra_scale * (0.5 / (n as f64)).sqrt(),
            ),
        };

        wr[0] = s0 * input[0];
        wi[0] = 0.0;
        for k in 1..h {
            let ck = self.inner.tw_cos[k];
            let sk = self.inner.tw_sin[k];
            let xk = sk_scale * input[k];
            let xnk = sk_scale * input[n - k];
            wr[k] = ck.mul_add(xk, sk * xnk);
            wi[k] = sk.mul_add(xk, -ck * xnk);
        }
        if (n & 1) == 0 {
            wr[half] = SQRT_2 * (sk_scale * input[half]);
            wi[half] = 0.0;
        }

        // Unnormalized IRFFT (`FftNorm::Forward` == N * irfft_backward).
        self.inner
            .rfft
            .exec_irfft_direct(FftNorm::Forward, wr, wi, u, rest)?;

        for m in 0..h {
            output[2 * m] = u[m];
        }
        for m in 0..half {
            output[2 * m + 1] = u[n - 1 - m];
        }
        Ok(())
    }

    fn exec_validated_1d(
        &self,
        kind: DctOp,
        norm: DctNorm,
        input: &[f64],
        output: &mut [f64],
        max_abs: f64,
        frame: WorkspaceFrame<'_>,
    ) -> Result<()> {
        let n = self.inner.len;
        let extra = kind.extra_scale(norm, n);
        match ScaleMode::from_max_abs(max_abs) {
            ScaleMode::Zero => {
                output.fill(0.0);
                Ok(())
            }
            ScaleMode::Direct => match kind {
                DctOp::Dct2 => self.exec_dct2_direct(norm, input, output, frame),
                DctOp::Dct3 | DctOp::Idct2 => {
                    self.exec_dct3_direct(norm, extra, input, output, frame)
                }
            },
            ScaleMode::Scaled(exp) => {
                let (sx, frame) = frame.try_alloc::<f64>(n)?;
                let (dout, rest) = frame.try_alloc::<f64>(n)?;
                prescale_slice(input, sx, exp);
                match kind {
                    DctOp::Dct2 => self.exec_dct2_direct(norm, sx, dout, rest)?,
                    DctOp::Dct3 | DctOp::Idct2 => {
                        self.exec_dct3_direct(norm, extra, sx, dout, rest)?;
                    }
                }
                postscale_and_check_real(dout, exp)?;
                output.copy_from_slice(dout);
                Ok(())
            }
        }
    }

    fn exec_validated_1d_in_place(
        &self,
        kind: DctOp,
        norm: DctNorm,
        data: &mut [f64],
        max_abs: f64,
        frame: WorkspaceFrame<'_>,
    ) -> Result<()> {
        let n = self.inner.len;
        let extra = kind.extra_scale(norm, n);
        match ScaleMode::from_max_abs(max_abs) {
            ScaleMode::Zero => {
                data.fill(0.0);
                Ok(())
            }
            ScaleMode::Direct => {
                let (in_copy, rest) = frame.try_alloc::<f64>(n)?;
                in_copy.copy_from_slice(data);
                match kind {
                    DctOp::Dct2 => self.exec_dct2_direct(norm, in_copy, data, rest),
                    DctOp::Dct3 | DctOp::Idct2 => {
                        self.exec_dct3_direct(norm, extra, in_copy, data, rest)
                    }
                }
            }
            ScaleMode::Scaled(exp) => {
                let (sx, frame) = frame.try_alloc::<f64>(n)?;
                let (dout, rest) = frame.try_alloc::<f64>(n)?;
                prescale_slice(data, sx, exp);
                match kind {
                    DctOp::Dct2 => self.exec_dct2_direct(norm, sx, dout, rest)?,
                    DctOp::Dct3 | DctOp::Idct2 => {
                        self.exec_dct3_direct(norm, extra, sx, dout, rest)?;
                    }
                }
                postscale_and_check_real(dout, exp)?;
                data.copy_from_slice(dout);
                Ok(())
            }
        }
    }

    /// Execute an out-of-place 1D `DCT-II` using reusable `ws` scratch.
    ///
    /// Leaves `output` untouched on any error.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`], [`Error::NonFiniteInput`],
    /// [`Error::NumericalInstability`], or [`Error::AllocationFailed`].
    pub fn dct2_into(
        &self,
        norm: DctNorm,
        input: &[f64],
        output: &mut [f64],
        ws: &mut Workspace,
    ) -> Result<()> {
        check_len("input", self.inner.len, input.len())?;
        check_len("output", self.inner.len, output.len())?;
        let max_abs = scan_finite_slice_max_abs("input", input)?;
        let bytes = self.workspace_bytes()?;
        let frame = ws.try_scope(bytes)?;
        self.exec_validated_1d(DctOp::Dct2, norm, input, output, max_abs, frame)
    }

    /// Execute an in-place 1D `DCT-II` using reusable `ws` scratch.
    ///
    /// Leaves `data` untouched on any error.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`], [`Error::NonFiniteInput`],
    /// [`Error::NumericalInstability`], or [`Error::AllocationFailed`].
    pub fn dct2_in_place(&self, norm: DctNorm, data: &mut [f64], ws: &mut Workspace) -> Result<()> {
        check_len("data", self.inner.len, data.len())?;
        let max_abs = scan_finite_slice_max_abs("data", data)?;
        let bytes = self.workspace_bytes()?;
        let frame = ws.try_scope(bytes)?;
        self.exec_validated_1d_in_place(DctOp::Dct2, norm, data, max_abs, frame)
    }

    /// Execute an out-of-place 1D `DCT-III` using reusable `ws` scratch.
    ///
    /// Leaves `output` untouched on any error.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`], [`Error::NonFiniteInput`],
    /// [`Error::NumericalInstability`], or [`Error::AllocationFailed`].
    pub fn dct3_into(
        &self,
        norm: DctNorm,
        input: &[f64],
        output: &mut [f64],
        ws: &mut Workspace,
    ) -> Result<()> {
        check_len("input", self.inner.len, input.len())?;
        check_len("output", self.inner.len, output.len())?;
        let max_abs = scan_finite_slice_max_abs("input", input)?;
        let bytes = self.workspace_bytes()?;
        let frame = ws.try_scope(bytes)?;
        self.exec_validated_1d(DctOp::Dct3, norm, input, output, max_abs, frame)
    }

    /// Execute an in-place 1D `DCT-III` using reusable `ws` scratch.
    ///
    /// Leaves `data` untouched on any error.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`], [`Error::NonFiniteInput`],
    /// [`Error::NumericalInstability`], or [`Error::AllocationFailed`].
    pub fn dct3_in_place(&self, norm: DctNorm, data: &mut [f64], ws: &mut Workspace) -> Result<()> {
        check_len("data", self.inner.len, data.len())?;
        let max_abs = scan_finite_slice_max_abs("data", data)?;
        let bytes = self.workspace_bytes()?;
        let frame = ws.try_scope(bytes)?;
        self.exec_validated_1d_in_place(DctOp::Dct3, norm, data, max_abs, frame)
    }

    /// Execute an out-of-place 1D `IDCT-II` (exact inverse of [`Self::dct2_into`]) using
    /// reusable `ws` scratch.
    ///
    /// Leaves `output` untouched on any error.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`], [`Error::NonFiniteInput`],
    /// [`Error::NumericalInstability`], or [`Error::AllocationFailed`].
    pub fn idct2_into(
        &self,
        norm: DctNorm,
        input: &[f64],
        output: &mut [f64],
        ws: &mut Workspace,
    ) -> Result<()> {
        check_len("input", self.inner.len, input.len())?;
        check_len("output", self.inner.len, output.len())?;
        let max_abs = scan_finite_slice_max_abs("input", input)?;
        let bytes = self.workspace_bytes()?;
        let frame = ws.try_scope(bytes)?;
        self.exec_validated_1d(DctOp::Idct2, norm, input, output, max_abs, frame)
    }

    fn exec_batch_chunk_into(
        &self,
        kind: DctOp,
        norm: DctNorm,
        input: MatRef<'_, f64>,
        mut output: MatMut<'_, f64>,
        mut frame: WorkspaceFrame<'_>,
    ) -> Result<()> {
        let n = self.inner.len;
        let ncols = input.ncols();
        for c in 0..ncols {
            let max_abs = col_max_abs_finite(input, c);
            if let Some((in_data, in_cs)) = input.try_strided_col_major()
                && output.is_col_major()
                && let Some(out_col) = output.col_slice_mut(0, c, n)
            {
                let in_col = &in_data[c * in_cs..c * in_cs + n];
                self.exec_validated_1d(kind, norm, in_col, out_col, max_abs, frame.reborrow())?;
                continue;
            }
            let child = frame.reborrow();
            let (in_col, child) = child.try_alloc::<f64>(n)?;
            let (out_col, rest) = child.try_alloc::<f64>(n)?;
            for r in 0..n {
                in_col[r] = input[(r, c)];
            }
            self.exec_validated_1d(kind, norm, in_col, out_col, max_abs, rest)?;
            for r in 0..n {
                output[(r, c)] = out_col[r];
            }
        }
        Ok(())
    }

    fn exec_batch_into_impl(
        &self,
        kind: DctOp,
        norm: DctNorm,
        input: MatRef<'_, f64>,
        mut output: MatMut<'_, f64>,
        par: Par,
        ws: &mut Workspace,
    ) -> Result<()> {
        let n = self.inner.len;
        let ncols = input.ncols();
        check_len("input.nrows", n, input.nrows())?;
        check_len("output.nrows", n, output.nrows())?;
        check_len("output.ncols", ncols, output.ncols())?;
        if ncols == 0 {
            return Ok(());
        }
        validate_finite_mat_checked("input", input)?;

        let bytes = self.batch_workspace_bytes(ncols, par)?;
        let mut frame = ws.try_scope(bytes)?;

        // Pre-validate extreme-scale columns before writing outputs.
        let extra = kind.extra_scale(norm, n);
        for c in 0..ncols {
            let max_abs = col_max_abs_finite(input, c);
            if let ScaleMode::Scaled(exp) = ScaleMode::from_max_abs(max_abs) {
                let child = frame.reborrow();
                let (sx, child) = child.try_alloc::<f64>(n)?;
                let (dout, rest) = child.try_alloc::<f64>(n)?;
                let shift = -exp;
                for r in 0..n {
                    sx[r] = linearspan_core::norm::scale_by_pow2_exp(input[(r, c)], shift);
                }
                match kind {
                    DctOp::Dct2 => self.exec_dct2_direct(norm, sx, dout, rest)?,
                    DctOp::Dct3 | DctOp::Idct2 => {
                        self.exec_dct3_direct(norm, extra, sx, dout, rest)?;
                    }
                }
                postscale_and_check_real(dout, exp)?;
            }
        }

        let workers = resolve_batch_workers(n, ncols, par);
        if workers <= 1 {
            return self.exec_batch_chunk_into(kind, norm, input, output, frame);
        }

        let base = ncols / workers;
        let rem = ncols % workers;
        let per_worker = self.workspace_bytes()?;

        if output.is_col_major() {
            let slots: [Mutex<Option<DctColTask<'_>>>; MAX_WORKERS] =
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
                    *g = Some(DctColTask {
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
                        let res = input.subcols(t.c0, t.width).and_then(|in_sub| {
                            self.exec_batch_chunk_into(kind, norm, in_sub, t.out, t.wf)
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

        let tasks: [Mutex<Option<DctStagedTask<'_>>>; MAX_WORKERS] =
            core::array::from_fn(|_| Mutex::new(None));
        let done: [Mutex<Option<DctStagedDone<'_>>>; MAX_WORKERS] =
            core::array::from_fn(|_| Mutex::new(None));
        let mut cur_frame = frame;
        let mut c0 = 0_usize;
        for (idx, slot) in tasks.iter().enumerate().take(workers) {
            let w = base + usize::from(idx < rem);
            let (so, rest) = cur_frame.try_alloc::<f64>(n * w)?;
            let (wf, rest) = rest.try_split_bytes(per_worker)?;
            cur_frame = rest;
            if let Ok(mut g) = slot.lock() {
                *g = Some(DctStagedTask {
                    c0,
                    width: w,
                    buf: so,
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
                        self.exec_staged_chunk_into(kind, norm, input, t.c0, t.width, t.buf, t.wf);
                    if let Err(err) = res
                        && let Ok(mut eg) = first_err.lock()
                        && eg.is_none()
                    {
                        *eg = Some(err);
                    }
                    if let Ok(mut g) = done_slot.lock() {
                        *g = Some(DctStagedDone {
                            c0: t.c0,
                            width: t.width,
                            buf: t.buf,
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
                        output[(r, d.c0 + off)] = d.buf[b + r];
                    }
                }
            }
        }
        Ok(())
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "Stages a parallel DCT worker chunk into a disjoint col-major output slice."
    )]
    fn exec_staged_chunk_into(
        &self,
        kind: DctOp,
        norm: DctNorm,
        input: MatRef<'_, f64>,
        col_start: usize,
        width: usize,
        so: &mut [f64],
        wf: WorkspaceFrame<'_>,
    ) -> Result<()> {
        let n = self.inner.len;
        let in_sub = input.subcols(col_start, width)?;
        let o_mat = MatMut::from_col_major_slice_mut(so, n, width)?;
        self.exec_batch_chunk_into(kind, norm, in_sub, o_mat, wf)
    }

    fn exec_batch_chunk_in_place(
        &self,
        kind: DctOp,
        norm: DctNorm,
        mut data: MatMut<'_, f64>,
        mut frame: WorkspaceFrame<'_>,
    ) -> Result<()> {
        let n = self.inner.len;
        let ncols = data.ncols();
        for c in 0..ncols {
            let max_abs = col_max_abs_finite(data.as_ref(), c);
            if data.is_col_major()
                && let Some(col_slice) = data.col_slice_mut(0, c, n)
            {
                self.exec_validated_1d_in_place(kind, norm, col_slice, max_abs, frame.reborrow())?;
                continue;
            }
            let child = frame.reborrow();
            let (buf, rest) = child.try_alloc::<f64>(n)?;
            for r in 0..n {
                buf[r] = data[(r, c)];
            }
            self.exec_validated_1d_in_place(kind, norm, buf, max_abs, rest)?;
            for r in 0..n {
                data[(r, c)] = buf[r];
            }
        }
        Ok(())
    }

    /// Execute a batched out-of-place `DCT-II` independently over every column of `input`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`], [`Error::NonFiniteInput`],
    /// [`Error::NumericalInstability`], or [`Error::AllocationFailed`].
    pub fn dct2_batch_into(
        &self,
        norm: DctNorm,
        input: MatRef<'_, f64>,
        output: MatMut<'_, f64>,
        par: Par,
        ws: &mut Workspace,
    ) -> Result<()> {
        self.exec_batch_into_impl(DctOp::Dct2, norm, input, output, par, ws)
    }

    /// Execute a batched in-place `DCT-II` independently over every column of `data`.
    ///
    /// Leaves `data` untouched on any error.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`], [`Error::NonFiniteInput`],
    /// [`Error::NumericalInstability`], or [`Error::AllocationFailed`].
    pub fn dct2_batch_in_place(
        &self,
        norm: DctNorm,
        mut data: MatMut<'_, f64>,
        par: Par,
        ws: &mut Workspace,
    ) -> Result<()> {
        let n = self.inner.len;
        let ncols = data.ncols();
        check_len("data.nrows", n, data.nrows())?;
        if ncols == 0 {
            return Ok(());
        }
        validate_finite_mat_checked("data", data.as_ref())?;

        let bytes = self.batch_workspace_bytes(ncols, par)?;
        let mut frame = ws.try_scope(bytes)?;

        for c in 0..ncols {
            let max_abs = col_max_abs_finite(data.as_ref(), c);
            if let ScaleMode::Scaled(exp) = ScaleMode::from_max_abs(max_abs) {
                let child = frame.reborrow();
                let (sx, child) = child.try_alloc::<f64>(n)?;
                let (dout, rest) = child.try_alloc::<f64>(n)?;
                let shift = -exp;
                for r in 0..n {
                    sx[r] = linearspan_core::norm::scale_by_pow2_exp(data[(r, c)], shift);
                }
                self.exec_dct2_direct(norm, sx, dout, rest)?;
                postscale_and_check_real(dout, exp)?;
            }
        }

        let workers = resolve_batch_workers(n, ncols, par);
        if workers <= 1 {
            return self.exec_batch_chunk_in_place(DctOp::Dct2, norm, data, frame);
        }

        let base = ncols / workers;
        let rem = ncols % workers;
        let per_worker = self.workspace_bytes()?;

        if data.is_col_major() {
            let slots: [Mutex<Option<DctInPlaceTask<'_>>>; MAX_WORKERS] =
                core::array::from_fn(|_| Mutex::new(None));
            let mut cur = data;
            let mut cur_frame = frame;
            for (idx, slot) in slots.iter().enumerate().take(workers) {
                let w = base + usize::from(idx < rem);
                let (head, tail) = cur.split_at_col_mut(w)?;
                let (wf, rest_f) = cur_frame.try_split_bytes(per_worker)?;
                cur = tail;
                cur_frame = rest_f;
                if let Ok(mut g) = slot.lock() {
                    *g = Some(DctInPlaceTask { data: head, wf });
                }
            }
            let first_err: Mutex<Option<Error>> = Mutex::new(None);
            execute_chunks(par, workers, 1, |start, end| {
                for slot in &slots[start..end] {
                    let task = slot.lock().ok().and_then(|mut g| g.take());
                    if let Some(t) = task
                        && let Err(err) =
                            self.exec_batch_chunk_in_place(DctOp::Dct2, norm, t.data, t.wf)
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

        let tasks: [Mutex<Option<DctStagedTask<'_>>>; MAX_WORKERS] =
            core::array::from_fn(|_| Mutex::new(None));
        let done: [Mutex<Option<DctStagedDone<'_>>>; MAX_WORKERS] =
            core::array::from_fn(|_| Mutex::new(None));
        let mut cur_frame = frame;
        let mut c0 = 0_usize;
        for (idx, slot) in tasks.iter().enumerate().take(workers) {
            let w = base + usize::from(idx < rem);
            let (buf, rest) = cur_frame.try_alloc::<f64>(n * w)?;
            let (wf, rest) = rest.try_split_bytes(per_worker)?;
            cur_frame = rest;
            for off in 0..w {
                let b = off * n;
                for r in 0..n {
                    buf[b + r] = data[(r, c0 + off)];
                }
            }
            if let Ok(mut g) = slot.lock() {
                *g = Some(DctStagedTask {
                    c0,
                    width: w,
                    buf,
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
                        self.exec_staged_chunk_in_place(DctOp::Dct2, norm, t.width, t.buf, t.wf);
                    if let Err(err) = res
                        && let Ok(mut eg) = first_err.lock()
                        && eg.is_none()
                    {
                        *eg = Some(err);
                    }
                    if let Ok(mut g) = done_slot.lock() {
                        *g = Some(DctStagedDone {
                            c0: t.c0,
                            width: t.width,
                            buf: t.buf,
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
                        data[(r, d.c0 + off)] = d.buf[b + r];
                    }
                }
            }
        }
        Ok(())
    }

    fn exec_staged_chunk_in_place(
        &self,
        kind: DctOp,
        norm: DctNorm,
        width: usize,
        buf: &mut [f64],
        wf: WorkspaceFrame<'_>,
    ) -> Result<()> {
        let n = self.inner.len;
        let mat = MatMut::from_col_major_slice_mut(buf, n, width)?;
        self.exec_batch_chunk_in_place(kind, norm, mat, wf)
    }

    /// Execute a batched out-of-place `DCT-III` independently over every column of `input`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`], [`Error::NonFiniteInput`],
    /// [`Error::NumericalInstability`], or [`Error::AllocationFailed`].
    pub fn dct3_batch_into(
        &self,
        norm: DctNorm,
        input: MatRef<'_, f64>,
        output: MatMut<'_, f64>,
        par: Par,
        ws: &mut Workspace,
    ) -> Result<()> {
        self.exec_batch_into_impl(DctOp::Dct3, norm, input, output, par, ws)
    }

    /// Execute a batched out-of-place `IDCT-II` independently over every column of `input`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`], [`Error::NonFiniteInput`],
    /// [`Error::NumericalInstability`], or [`Error::AllocationFailed`].
    pub fn idct2_batch_into(
        &self,
        norm: DctNorm,
        input: MatRef<'_, f64>,
        output: MatMut<'_, f64>,
        par: Par,
        ws: &mut Workspace,
    ) -> Result<()> {
        self.exec_batch_into_impl(DctOp::Idct2, norm, input, output, par, ws)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DctOp {
    Dct2,
    Dct3,
    Idct2,
}

impl DctOp {
    #[inline]
    fn extra_scale(self, norm: DctNorm, len: usize) -> f64 {
        match (self, norm) {
            (Self::Idct2, DctNorm::Backward) => 0.5 / (len as f64),
            _ => 1.0,
        }
    }
}

/// Compute the exact 64-byte aligned workspace byte budget for a 1D `DCT-II` / `DCT-III` /
/// `IDCT-II` of length `len` without constructing twiddle tables.
///
/// # Errors
///
/// Returns [`Error::InvalidInput`] if `len == 0` or padding overflows, or
/// [`Error::AllocationFailed`] if the byte budget overflows `isize::MAX`.
pub fn dct_workspace_bytes(len: usize) -> Result<usize> {
    if len == 0 {
        return Err(Error::InvalidInput {
            detail: "DCT length must be >= 1".to_owned(),
        });
    }
    let clen = len / 2 + 1;
    let real_bufs = checked_mul_bytes(Workspace::bytes_for::<f64>(len)?, 5)?;
    let cplx_bufs = checked_mul_bytes(Workspace::bytes_for::<f64>(clen)?, 2)?;
    let rfft_bytes = rfft_workspace_bytes(len)?;
    checked_add_bytes(checked_add_bytes(real_bufs, cplx_bufs)?, rfft_bytes)
}

/// Convenience Tier-1 1D `DCT-II`.
///
/// # Errors
///
/// Returns [`Error::InvalidInput`] if `input` is empty, [`Error::NonFiniteInput`] if any entry
/// is non-finite, [`Error::NumericalInstability`] on overflow/total underflow, or
/// [`Error::AllocationFailed`] on allocation failure.
pub fn dct2(input: &[f64], norm: DctNorm) -> Result<Vec<f64>> {
    let plan = DctPlan::new(input.len())?;
    let mut output = vec![0.0_f64; input.len()];
    with_tls_workspace(|ws| plan.dct2_into(norm, input, &mut output, ws))?;
    Ok(output)
}

/// Convenience Tier-1 1D `DCT-III`.
///
/// # Errors
///
/// Returns [`Error::InvalidInput`] if `input` is empty, [`Error::NonFiniteInput`] if any entry
/// is non-finite, [`Error::NumericalInstability`] on overflow/total underflow, or
/// [`Error::AllocationFailed`] on allocation failure.
pub fn dct3(input: &[f64], norm: DctNorm) -> Result<Vec<f64>> {
    let plan = DctPlan::new(input.len())?;
    let mut output = vec![0.0_f64; input.len()];
    with_tls_workspace(|ws| plan.dct3_into(norm, input, &mut output, ws))?;
    Ok(output)
}

/// Convenience Tier-1 1D `IDCT-II` (exact inverse of [`dct2`]).
///
/// # Errors
///
/// Returns [`Error::InvalidInput`] if `input` is empty, [`Error::NonFiniteInput`] if any entry
/// is non-finite, [`Error::NumericalInstability`] on overflow/total underflow, or
/// [`Error::AllocationFailed`] on allocation failure.
pub fn idct2(input: &[f64], norm: DctNorm) -> Result<Vec<f64>> {
    let plan = DctPlan::new(input.len())?;
    let mut output = vec![0.0_f64; input.len()];
    with_tls_workspace(|ws| plan.idct2_into(norm, input, &mut output, ws))?;
    Ok(output)
}
