//! Pure-safe `f64::mul_add` Split-Complex Stockham auto-sort Radix-2/3/4/5/8 kernels
//! (both 1D and strided `V`-column batched), plus scalar reference helpers for tile transposes,
//! multi-column gather/scatter, Bailey twiddle recurrence, complex modulation, scaling, and
//! pair deinterleaving/interleaving.
//!
//! Every SIMD backend in `crate::simd` mirrors these exact `f64::mul_add` butterfly trees
//! to maintain `0`-ULP bitwise parity across `Scalar`, `AVX2+FMA`, `AVX-512`, and `NEON`.

use linearspan_core::{Error, Result, Workspace, WorkspaceFrame};

use crate::scale::{checked_add_bytes, checked_mul_bytes};
use crate::simd;
use crate::twiddle::{FRAC_1_SQRT_2, StageTwiddles, build_stockham_stages};

/// Inter-plane L1d/L2 cache-set skew (`16` `f64`s = `128 B` = `2` cache lines).
pub(crate) const PLANE_SKEW_F64: usize = 16;

/// Exact 64-byte aligned set-skewed ping-pong workspace bytes required by a `num_stages`-stage
/// 1D Stockham FFT of length `len` (shared by `StockhamPlan::workspace_bytes` and
/// `plan::fft_core_workspace_bytes`).
#[inline]
pub(crate) fn stockham_workspace_bytes_for(len: usize, num_stages: usize) -> Result<usize> {
    if num_stages <= 1 {
        return Ok(0);
    }
    let lead = Workspace::bytes_for::<f64>(PLANE_SKEW_F64)?;
    let skewed_len = len
        .checked_add(PLANE_SKEW_F64)
        .ok_or(Error::AllocationFailed {
            bytes: usize::MAX,
            align: 64,
        })?;
    let skewed = Workspace::bytes_for::<f64>(skewed_len)?;
    let plain = Workspace::bytes_for::<f64>(len)?;
    if num_stages == 2 {
        checked_add_bytes(checked_add_bytes(lead, skewed)?, plain)
    } else {
        let three_skewed = checked_mul_bytes(skewed, 3)?;
        checked_add_bytes(checked_add_bytes(lead, three_skewed)?, plain)
    }
}

/// $\sin(2\pi / 3) = \sqrt{3} / 2$.
pub(crate) const C3_SIN: f64 = f64::from_bits(0x3feb_b67a_e858_4caa);

/// $\cos(2\pi / 5) = (\sqrt{5} - 1) / 4$.
pub(crate) const C5_COS1: f64 = f64::from_bits(0x3fd3_c6ef_372f_e950);

/// $-\cos(4\pi / 5) = (\sqrt{5} + 1) / 4$.
pub(crate) const C5_COS2: f64 = f64::from_bits(0x3fe9_e377_9b97_f4a8);

/// $\sin(2\pi / 5)$.
pub(crate) const C5_SIN1: f64 = f64::from_bits(0x3fee_6f0e_1344_54ff);

/// $\sin(4\pi / 5)$.
pub(crate) const C5_SIN2: f64 = f64::from_bits(0x3fe2_cf23_0475_5a5e);

/// Precomputed `{2, 3, 5}`-smooth Split-Complex Stockham plan.
#[derive(Debug, Clone)]
pub(crate) struct StockhamPlan {
    pub(crate) len: usize,
    pub(crate) stages: Vec<StageTwiddles>,
}

impl StockhamPlan {
    /// Construct a Stockham plan from an already-validated smooth radix schedule.
    #[must_use]
    pub(crate) fn new(len: usize, radices: &[usize]) -> Self {
        Self {
            len,
            stages: build_stockham_stages(len, radices),
        }
    }

    /// Ping-pong workspace bytes required by [`Self::exec_unnorm_fwd`].
    #[inline]
    pub(crate) fn workspace_bytes(&self) -> Result<usize> {
        stockham_workspace_bytes_for(self.len, self.stages.len())
    }

    /// Execute an unnormalized forward complex DFT `(in_re, in_im) -> (out_re, out_im)`.
    ///
    /// Backward DFTs use the conjugate-swap identity by passing `(in_im, in_re)` and
    /// `(out_im, out_re)`.
    pub(crate) fn exec_unnorm_fwd(
        &self,
        in_re: &[f64],
        in_im: &[f64],
        out_re: &mut [f64],
        out_im: &mut [f64],
        frame: WorkspaceFrame<'_>,
    ) -> Result<()> {
        let num_stages = self.stages.len();
        if num_stages == 0 {
            out_re[0] = in_re[0];
            out_im[0] = in_im[0];
            return Ok(());
        }
        if num_stages == 1 {
            simd::stockham_stage_1d(&self.stages[0], in_re, in_im, out_re, out_im);
            return Ok(());
        }

        let (_lead, frame) = frame.try_alloc::<f64>(PLANE_SKEW_F64)?;
        if num_stages == 2 {
            let (tmp_re_raw, frame) = frame.try_alloc::<f64>(self.len + PLANE_SKEW_F64)?;
            let tmp_re = &mut tmp_re_raw[..self.len];
            let (tmp_im, _) = frame.try_alloc::<f64>(self.len)?;
            simd::stockham_stage_1d(&self.stages[0], in_re, in_im, tmp_re, tmp_im);
            simd::stockham_stage_1d(&self.stages[1], tmp_re, tmp_im, out_re, out_im);
            return Ok(());
        }

        // For `num_stages >= 3`, ping-pong intermediate stages strictly inside two 64B-aligned,
        // L1d-set-skewed scratch pairs (`+2, +4, +6, +8` cache lines) and write only the final
        // stage to caller `(out_re, out_im)` (zero cache-line splits, zero Set-0 collisions).
        let (a_re_raw, frame) = frame.try_alloc::<f64>(self.len + PLANE_SKEW_F64)?;
        let (a_im_raw, frame) = frame.try_alloc::<f64>(self.len + PLANE_SKEW_F64)?;
        let (b_re_raw, frame) = frame.try_alloc::<f64>(self.len + PLANE_SKEW_F64)?;
        let (b_im, _) = frame.try_alloc::<f64>(self.len)?;
        let a_re = &mut a_re_raw[..self.len];
        let a_im = &mut a_im_raw[..self.len];
        let b_re = &mut b_re_raw[..self.len];

        simd::stockham_stage_1d(&self.stages[0], in_re, in_im, a_re, a_im);
        let mut in_a = true;
        for stage in &self.stages[1..num_stages - 1] {
            if in_a {
                simd::stockham_stage_1d(stage, a_re, a_im, b_re, b_im);
            } else {
                simd::stockham_stage_1d(stage, b_re, b_im, a_re, a_im);
            }
            in_a = !in_a;
        }
        let last = &self.stages[num_stages - 1];
        if in_a {
            simd::stockham_stage_1d(last, a_re, a_im, out_re, out_im);
        } else {
            simd::stockham_stage_1d(last, b_re, b_im, out_re, out_im);
        }
        Ok(())
    }

    /// Execute an unnormalized forward complex DFT across `width` interleaved columns stored
    /// in row-major `(len, width)` buffers, ping-ponging between `buf_a` (input) and `buf_b`.
    ///
    /// Returns `true` if the final output resides in `buf_a`, or `false` if it resides in `buf_b`.
    pub(crate) fn exec_batched_ping_pong(
        &self,
        width: usize,
        buf_a_re: &mut [f64],
        buf_a_im: &mut [f64],
        buf_b_re: &mut [f64],
        buf_b_im: &mut [f64],
    ) -> bool {
        let mut in_a = true;
        for stage in &self.stages {
            if in_a {
                simd::stockham_stage_batched_strided(
                    stage, width, width, width, buf_a_re, buf_a_im, buf_b_re, buf_b_im,
                );
            } else {
                simd::stockham_stage_batched_strided(
                    stage, width, width, width, buf_b_re, buf_b_im, buf_a_re, buf_a_im,
                );
            }
            in_a = !in_a;
        }
        in_a
    }

    /// Execute an unnormalized forward complex DFT across `width` columns reading Stage 0
    /// directly from strided `(in_re, in_im)` (`in_stride`) and ping-ponging subsequent stages
    /// between `(buf_a, buf_b)` with row stride `strip_stride`.
    ///
    /// Returns `true` if the final output resides in `buf_a`, or `false` if it resides in `buf_b`.
    #[allow(
        clippy::too_many_arguments,
        reason = "Zero-copy strided Stage-0 batched Stockham takes strided input planes, strides, and two ping-pong scratch buffer pairs."
    )]
    pub(crate) fn exec_batched_strided_from(
        &self,
        width: usize,
        in_re: &[f64],
        in_im: &[f64],
        in_stride: usize,
        strip_stride: usize,
        buf_a_re: &mut [f64],
        buf_a_im: &mut [f64],
        buf_b_re: &mut [f64],
        buf_b_im: &mut [f64],
    ) -> bool {
        if self.stages.is_empty() {
            buf_a_re[..width].copy_from_slice(&in_re[..width]);
            buf_a_im[..width].copy_from_slice(&in_im[..width]);
            return true;
        }
        simd::stockham_stage_batched_strided(
            &self.stages[0],
            width,
            in_stride,
            strip_stride,
            in_re,
            in_im,
            buf_a_re,
            buf_a_im,
        );
        let mut in_a = true;
        for stage in &self.stages[1..] {
            if in_a {
                simd::stockham_stage_batched_strided(
                    stage,
                    width,
                    strip_stride,
                    strip_stride,
                    buf_a_re,
                    buf_a_im,
                    buf_b_re,
                    buf_b_im,
                );
            } else {
                simd::stockham_stage_batched_strided(
                    stage,
                    width,
                    strip_stride,
                    strip_stride,
                    buf_b_re,
                    buf_b_im,
                    buf_a_re,
                    buf_a_im,
                );
            }
            in_a = !in_a;
        }
        in_a
    }

    /// Execute an unnormalized forward complex DFT across `width` columns reading Stage 0
    /// directly from strided `(in_re, in_im)` (`in_stride`) and writing the final stage
    /// directly to strided `(out_re, out_im)` (`out_stride`).
    #[allow(
        clippy::too_many_arguments,
        reason = "Zero-copy strided Stage-0 and final-stage batched Stockham takes strided input/output planes, strides, and scratch pairs."
    )]
    pub(crate) fn exec_batched_strided_into(
        &self,
        width: usize,
        in_re: &[f64],
        in_im: &[f64],
        in_stride: usize,
        out_re: &mut [f64],
        out_im: &mut [f64],
        out_stride: usize,
        strip_stride: usize,
        buf_a_re: &mut [f64],
        buf_a_im: &mut [f64],
        buf_b_re: &mut [f64],
        buf_b_im: &mut [f64],
    ) {
        let num_stages = self.stages.len();
        if num_stages == 0 {
            out_re[..width].copy_from_slice(&in_re[..width]);
            out_im[..width].copy_from_slice(&in_im[..width]);
            return;
        }
        if num_stages == 1 {
            simd::stockham_stage_batched_strided(
                &self.stages[0],
                width,
                in_stride,
                out_stride,
                in_re,
                in_im,
                out_re,
                out_im,
            );
            return;
        }
        simd::stockham_stage_batched_strided(
            &self.stages[0],
            width,
            in_stride,
            strip_stride,
            in_re,
            in_im,
            buf_a_re,
            buf_a_im,
        );
        let mut in_a = true;
        for stage in &self.stages[1..num_stages - 1] {
            if in_a {
                simd::stockham_stage_batched_strided(
                    stage,
                    width,
                    strip_stride,
                    strip_stride,
                    buf_a_re,
                    buf_a_im,
                    buf_b_re,
                    buf_b_im,
                );
            } else {
                simd::stockham_stage_batched_strided(
                    stage,
                    width,
                    strip_stride,
                    strip_stride,
                    buf_b_re,
                    buf_b_im,
                    buf_a_re,
                    buf_a_im,
                );
            }
            in_a = !in_a;
        }
        let last = &self.stages[num_stages - 1];
        if in_a {
            simd::stockham_stage_batched_strided(
                last,
                width,
                strip_stride,
                out_stride,
                buf_a_re,
                buf_a_im,
                out_re,
                out_im,
            );
        } else {
            simd::stockham_stage_batched_strided(
                last,
                width,
                strip_stride,
                out_stride,
                buf_b_re,
                buf_b_im,
                out_re,
                out_im,
            );
        }
    }
}

/// Complex multiply `(xr + i xi) * (c - i s)` using exact `f64::mul_add`.
#[inline(always)]
pub(crate) fn cmul_twiddle(xr: f64, xi: f64, c: f64, s: f64) -> (f64, f64) {
    (xr.mul_add(c, xi * s), (-xr).mul_add(s, xi * c))
}

/// Scalar Radix-2 butterfly: `y0 = z0 + z1`, `y1 = z0 - z1`.
#[inline(always)]
pub(crate) fn butterfly2_scalar(
    z0r: f64,
    z0i: f64,
    z1r: f64,
    z1i: f64,
) -> ((f64, f64), (f64, f64)) {
    ((z0r + z1r, z0i + z1i), (z0r - z1r, z0i - z1i))
}

/// Scalar Radix-3 butterfly using exact `f64::mul_add`.
#[inline(always)]
pub(crate) fn butterfly3_scalar(
    z0r: f64,
    z0i: f64,
    z1r: f64,
    z1i: f64,
    z2r: f64,
    z2i: f64,
) -> [(f64, f64); 3] {
    let s1r = z1r + z2r;
    let s1i = z1i + z2i;
    let d1r = z1r - z2r;
    let d1i = z1i - z2i;
    let mr = (-0.5_f64).mul_add(s1r, z0r);
    let mi = (-0.5_f64).mul_add(s1i, z0i);
    [
        (z0r + s1r, z0i + s1i),
        (C3_SIN.mul_add(d1i, mr), (-C3_SIN).mul_add(d1r, mi)),
        ((-C3_SIN).mul_add(d1i, mr), C3_SIN.mul_add(d1r, mi)),
    ]
}

/// Scalar Radix-4 butterfly.
#[inline(always)]
#[allow(
    clippy::too_many_arguments,
    reason = "Four split-complex inputs match the 4-branch Stockham butterfly directly."
)]
pub(crate) fn butterfly4_scalar(
    z0r: f64,
    z0i: f64,
    z1r: f64,
    z1i: f64,
    z2r: f64,
    z2i: f64,
    z3r: f64,
    z3i: f64,
) -> [(f64, f64); 4] {
    let t0r = z0r + z2r;
    let t0i = z0i + z2i;
    let t1r = z0r - z2r;
    let t1i = z0i - z2i;
    let t2r = z1r + z3r;
    let t2i = z1i + z3i;
    let t3r = z1r - z3r;
    let t3i = z1i - z3i;
    [
        (t0r + t2r, t0i + t2i),
        (t1r + t3i, t1i - t3r),
        (t0r - t2r, t0i - t2i),
        (t1r - t3i, t1i + t3r),
    ]
}

/// Scalar Radix-5 butterfly using exact `f64::mul_add`.
#[inline(always)]
#[allow(
    clippy::too_many_arguments,
    reason = "Five split-complex inputs match the 5-branch Stockham butterfly directly."
)]
pub(crate) fn butterfly5_scalar(
    z0r: f64,
    z0i: f64,
    z1r: f64,
    z1i: f64,
    z2r: f64,
    z2i: f64,
    z3r: f64,
    z3i: f64,
    z4r: f64,
    z4i: f64,
) -> [(f64, f64); 5] {
    let s1r = z1r + z4r;
    let s1i = z1i + z4i;
    let d1r = z1r - z4r;
    let d1i = z1i - z4i;
    let s2r = z2r + z3r;
    let s2i = z2i + z3i;
    let d2r = z2r - z3r;
    let d2i = z2i - z3i;

    let ar = z0r + C5_COS1.mul_add(s1r, -C5_COS2 * s2r);
    let ai = z0i + C5_COS1.mul_add(s1i, -C5_COS2 * s2i);
    let br = z0r + (-C5_COS2).mul_add(s1r, C5_COS1 * s2r);
    let bi = z0i + (-C5_COS2).mul_add(s1i, C5_COS1 * s2i);

    let qr = C5_SIN1.mul_add(d1i, C5_SIN2 * d2i);
    let qi = C5_SIN1.mul_add(d1r, C5_SIN2 * d2r);
    let pr = C5_SIN2.mul_add(d1i, -C5_SIN1 * d2i);
    let pi = C5_SIN2.mul_add(d1r, -C5_SIN1 * d2r);

    [
        (z0r + (s1r + s2r), z0i + (s1i + s2i)),
        (ar + qr, ai - qi),
        (br + pr, bi - pi),
        (br - pr, bi + pi),
        (ar - qr, ai + qi),
    ]
}

/// Scalar Radix-8 butterfly using exact `f64::mul_add` (`44` add/sub + `8` FMAs).
#[inline(always)]
#[allow(
    clippy::too_many_arguments,
    reason = "Eight split-complex inputs match the 8-branch Stockham butterfly directly."
)]
pub(crate) fn butterfly8_scalar(
    z0r: f64,
    z0i: f64,
    z1r: f64,
    z1i: f64,
    z2r: f64,
    z2i: f64,
    z3r: f64,
    z3i: f64,
    z4r: f64,
    z4i: f64,
    z5r: f64,
    z5i: f64,
    z6r: f64,
    z6i: f64,
    z7r: f64,
    z7i: f64,
) -> [(f64, f64); 8] {
    const D_POS: f64 = FRAC_1_SQRT_2;
    const D_NEG: f64 = -FRAC_1_SQRT_2;

    // Odd 4-DFT intermediates (z1, z3, z5, z7):
    let (b0r, b0i) = (z1r + z5r, z1i + z5i);
    let (b1r, b1i) = (z1r - z5r, z1i - z5i);
    let (b2r, b2i) = (z3r + z7r, z3i + z7i);
    let (b3r, b3i) = (z3r - z7r, z3i - z7i);
    let (o0r, o0i) = (b0r + b2r, b0i + b2i);
    let (o2r, o2i) = (b0r - b2r, b0i - b2i);
    let (o1r, o1i) = (b1r + b3i, b1i - b3r);
    let (o3r, o3i) = (b1r - b3i, b1i + b3r);
    let (u1r, u1i) = (o1r + o1i, o1i - o1r);
    let (u3r, u3i) = (o3i - o3r, o3r + o3i);

    // Even 4-DFT intermediates (z0, z2, z4, z6):
    let (a0r, a0i) = (z0r + z4r, z0i + z4i);
    let (a1r, a1i) = (z0r - z4r, z0i - z4i);
    let (a2r, a2i) = (z2r + z6r, z2i + z6i);
    let (a3r, a3i) = (z2r - z6r, z2i - z6i);
    let (e0r, e0i) = (a0r + a2r, a0i + a2i);
    let (e2r, e2i) = (a0r - a2r, a0i - a2i);
    let (e1r, e1i) = (a1r + a3i, a1i - a3r);
    let (e3r, e3i) = (a1r - a3i, a1i + a3r);

    [
        (e0r + o0r, e0i + o0i),
        (D_POS.mul_add(u1r, e1r), D_POS.mul_add(u1i, e1i)),
        (e2r + o2i, e2i - o2r),
        (D_POS.mul_add(u3r, e3r), D_NEG.mul_add(u3i, e3i)),
        (e0r - o0r, e0i - o0i),
        (D_NEG.mul_add(u1r, e1r), D_NEG.mul_add(u1i, e1i)),
        (e2r - o2i, e2i + o2r),
        (D_NEG.mul_add(u3r, e3r), D_POS.mul_add(u3i, e3i)),
    ]
}

/// Pure-safe scalar 1D Stockham stage covering `j in j_start..stage.l`.
pub(crate) fn stockham_stage_1d_tail_scalar(
    stage: &StageTwiddles,
    j_start: usize,
    src_re: &[f64],
    src_im: &[f64],
    dst_re: &mut [f64],
    dst_im: &mut [f64],
) {
    let l = stage.l;
    let m = stage.m;
    let lm = l * m;
    if j_start >= l {
        return;
    }
    match stage.radix {
        2 => {
            if l == 1 {
                for q in 0..m {
                    let (y0, y1) =
                        butterfly2_scalar(src_re[q], src_im[q], src_re[q + lm], src_im[q + lm]);
                    let d = 2 * q;
                    dst_re[d] = y0.0;
                    dst_im[d] = y0.1;
                    dst_re[d + 1] = y1.0;
                    dst_im[d + 1] = y1.1;
                }
            } else {
                let c1 = &stage.cos[..l];
                let s1 = &stage.sin[..l];
                for q in 0..m {
                    let s_base = l * q;
                    let d_base = 2 * l * q;
                    for j in j_start..l {
                        let (z1r, z1i) = cmul_twiddle(
                            src_re[s_base + lm + j],
                            src_im[s_base + lm + j],
                            c1[j],
                            s1[j],
                        );
                        let (y0, y1) =
                            butterfly2_scalar(src_re[s_base + j], src_im[s_base + j], z1r, z1i);
                        dst_re[d_base + j] = y0.0;
                        dst_im[d_base + j] = y0.1;
                        dst_re[d_base + l + j] = y1.0;
                        dst_im[d_base + l + j] = y1.1;
                    }
                }
            }
        }
        3 => {
            let lm2 = 2 * lm;
            if l == 1 {
                for q in 0..m {
                    let y = butterfly3_scalar(
                        src_re[q],
                        src_im[q],
                        src_re[q + lm],
                        src_im[q + lm],
                        src_re[q + lm2],
                        src_im[q + lm2],
                    );
                    let d = 3 * q;
                    for u in 0..3 {
                        dst_re[d + u] = y[u].0;
                        dst_im[d + u] = y[u].1;
                    }
                }
            } else {
                let c1 = &stage.cos[..l];
                let s1 = &stage.sin[..l];
                let c2 = &stage.cos[l..2 * l];
                let s2 = &stage.sin[l..2 * l];
                for q in 0..m {
                    let s_base = l * q;
                    let d_base = 3 * l * q;
                    for j in j_start..l {
                        let (z1r, z1i) = cmul_twiddle(
                            src_re[s_base + lm + j],
                            src_im[s_base + lm + j],
                            c1[j],
                            s1[j],
                        );
                        let (z2r, z2i) = cmul_twiddle(
                            src_re[s_base + lm2 + j],
                            src_im[s_base + lm2 + j],
                            c2[j],
                            s2[j],
                        );
                        let y = butterfly3_scalar(
                            src_re[s_base + j],
                            src_im[s_base + j],
                            z1r,
                            z1i,
                            z2r,
                            z2i,
                        );
                        for u in 0..3 {
                            dst_re[d_base + u * l + j] = y[u].0;
                            dst_im[d_base + u * l + j] = y[u].1;
                        }
                    }
                }
            }
        }
        4 => {
            let lm2 = 2 * lm;
            let lm3 = 3 * lm;
            if l == 1 {
                for q in 0..m {
                    let y = butterfly4_scalar(
                        src_re[q],
                        src_im[q],
                        src_re[q + lm],
                        src_im[q + lm],
                        src_re[q + lm2],
                        src_im[q + lm2],
                        src_re[q + lm3],
                        src_im[q + lm3],
                    );
                    let d = 4 * q;
                    for u in 0..4 {
                        dst_re[d + u] = y[u].0;
                        dst_im[d + u] = y[u].1;
                    }
                }
            } else {
                let c1 = &stage.cos[..l];
                let s1 = &stage.sin[..l];
                let c2 = &stage.cos[l..2 * l];
                let s2 = &stage.sin[l..2 * l];
                let c3 = &stage.cos[2 * l..3 * l];
                let s3 = &stage.sin[2 * l..3 * l];
                for q in 0..m {
                    let s_base = l * q;
                    let d_base = 4 * l * q;
                    for j in j_start..l {
                        let (z1r, z1i) = cmul_twiddle(
                            src_re[s_base + lm + j],
                            src_im[s_base + lm + j],
                            c1[j],
                            s1[j],
                        );
                        let (z2r, z2i) = cmul_twiddle(
                            src_re[s_base + lm2 + j],
                            src_im[s_base + lm2 + j],
                            c2[j],
                            s2[j],
                        );
                        let (z3r, z3i) = cmul_twiddle(
                            src_re[s_base + lm3 + j],
                            src_im[s_base + lm3 + j],
                            c3[j],
                            s3[j],
                        );
                        let y = butterfly4_scalar(
                            src_re[s_base + j],
                            src_im[s_base + j],
                            z1r,
                            z1i,
                            z2r,
                            z2i,
                            z3r,
                            z3i,
                        );
                        for u in 0..4 {
                            dst_re[d_base + u * l + j] = y[u].0;
                            dst_im[d_base + u * l + j] = y[u].1;
                        }
                    }
                }
            }
        }
        5 => {
            let lm2 = 2 * lm;
            let lm3 = 3 * lm;
            let lm4 = 4 * lm;
            if l == 1 {
                for q in 0..m {
                    let y = butterfly5_scalar(
                        src_re[q],
                        src_im[q],
                        src_re[q + lm],
                        src_im[q + lm],
                        src_re[q + lm2],
                        src_im[q + lm2],
                        src_re[q + lm3],
                        src_im[q + lm3],
                        src_re[q + lm4],
                        src_im[q + lm4],
                    );
                    let d = 5 * q;
                    for u in 0..5 {
                        dst_re[d + u] = y[u].0;
                        dst_im[d + u] = y[u].1;
                    }
                }
            } else {
                let c1 = &stage.cos[..l];
                let s1 = &stage.sin[..l];
                let c2 = &stage.cos[l..2 * l];
                let s2 = &stage.sin[l..2 * l];
                let c3 = &stage.cos[2 * l..3 * l];
                let s3 = &stage.sin[2 * l..3 * l];
                let c4 = &stage.cos[3 * l..4 * l];
                let s4 = &stage.sin[3 * l..4 * l];
                for q in 0..m {
                    let s_base = l * q;
                    let d_base = 5 * l * q;
                    for j in j_start..l {
                        let (z1r, z1i) = cmul_twiddle(
                            src_re[s_base + lm + j],
                            src_im[s_base + lm + j],
                            c1[j],
                            s1[j],
                        );
                        let (z2r, z2i) = cmul_twiddle(
                            src_re[s_base + lm2 + j],
                            src_im[s_base + lm2 + j],
                            c2[j],
                            s2[j],
                        );
                        let (z3r, z3i) = cmul_twiddle(
                            src_re[s_base + lm3 + j],
                            src_im[s_base + lm3 + j],
                            c3[j],
                            s3[j],
                        );
                        let (z4r, z4i) = cmul_twiddle(
                            src_re[s_base + lm4 + j],
                            src_im[s_base + lm4 + j],
                            c4[j],
                            s4[j],
                        );
                        let y = butterfly5_scalar(
                            src_re[s_base + j],
                            src_im[s_base + j],
                            z1r,
                            z1i,
                            z2r,
                            z2i,
                            z3r,
                            z3i,
                            z4r,
                            z4i,
                        );
                        for u in 0..5 {
                            dst_re[d_base + u * l + j] = y[u].0;
                            dst_im[d_base + u * l + j] = y[u].1;
                        }
                    }
                }
            }
        }
        8 => {
            let lm2 = 2 * lm;
            let lm3 = 3 * lm;
            let lm4 = 4 * lm;
            let lm5 = 5 * lm;
            let lm6 = 6 * lm;
            let lm7 = 7 * lm;
            if l == 1 {
                for q in 0..m {
                    let y = butterfly8_scalar(
                        src_re[q],
                        src_im[q],
                        src_re[q + lm],
                        src_im[q + lm],
                        src_re[q + lm2],
                        src_im[q + lm2],
                        src_re[q + lm3],
                        src_im[q + lm3],
                        src_re[q + lm4],
                        src_im[q + lm4],
                        src_re[q + lm5],
                        src_im[q + lm5],
                        src_re[q + lm6],
                        src_im[q + lm6],
                        src_re[q + lm7],
                        src_im[q + lm7],
                    );
                    let d = 8 * q;
                    for u in 0..8 {
                        dst_re[d + u] = y[u].0;
                        dst_im[d + u] = y[u].1;
                    }
                }
            } else {
                let c1 = &stage.cos[..l];
                let s1 = &stage.sin[..l];
                let c2 = &stage.cos[l..2 * l];
                let s2 = &stage.sin[l..2 * l];
                let c3 = &stage.cos[2 * l..3 * l];
                let s3 = &stage.sin[2 * l..3 * l];
                let c4 = &stage.cos[3 * l..4 * l];
                let s4 = &stage.sin[3 * l..4 * l];
                let c5 = &stage.cos[4 * l..5 * l];
                let s5 = &stage.sin[4 * l..5 * l];
                let c6 = &stage.cos[5 * l..6 * l];
                let s6 = &stage.sin[5 * l..6 * l];
                let c7 = &stage.cos[6 * l..7 * l];
                let s7 = &stage.sin[6 * l..7 * l];
                for q in 0..m {
                    let s_base = l * q;
                    let d_base = 8 * l * q;
                    for j in j_start..l {
                        let (z1r, z1i) = cmul_twiddle(
                            src_re[s_base + lm + j],
                            src_im[s_base + lm + j],
                            c1[j],
                            s1[j],
                        );
                        let (z2r, z2i) = cmul_twiddle(
                            src_re[s_base + lm2 + j],
                            src_im[s_base + lm2 + j],
                            c2[j],
                            s2[j],
                        );
                        let (z3r, z3i) = cmul_twiddle(
                            src_re[s_base + lm3 + j],
                            src_im[s_base + lm3 + j],
                            c3[j],
                            s3[j],
                        );
                        let (z4r, z4i) = cmul_twiddle(
                            src_re[s_base + lm4 + j],
                            src_im[s_base + lm4 + j],
                            c4[j],
                            s4[j],
                        );
                        let (z5r, z5i) = cmul_twiddle(
                            src_re[s_base + lm5 + j],
                            src_im[s_base + lm5 + j],
                            c5[j],
                            s5[j],
                        );
                        let (z6r, z6i) = cmul_twiddle(
                            src_re[s_base + lm6 + j],
                            src_im[s_base + lm6 + j],
                            c6[j],
                            s6[j],
                        );
                        let (z7r, z7i) = cmul_twiddle(
                            src_re[s_base + lm7 + j],
                            src_im[s_base + lm7 + j],
                            c7[j],
                            s7[j],
                        );
                        let y = butterfly8_scalar(
                            src_re[s_base + j],
                            src_im[s_base + j],
                            z1r,
                            z1i,
                            z2r,
                            z2i,
                            z3r,
                            z3i,
                            z4r,
                            z4i,
                            z5r,
                            z5i,
                            z6r,
                            z6i,
                            z7r,
                            z7i,
                        );
                        for u in 0..8 {
                            dst_re[d_base + u * l + j] = y[u].0;
                            dst_im[d_base + u * l + j] = y[u].1;
                        }
                    }
                }
            }
        }
        _ => {}
    }
}

/// Pure-safe scalar 1D Stockham stage covering all `j in 0..stage.l`.
#[inline]
pub(crate) fn stockham_stage_1d_scalar(
    stage: &StageTwiddles,
    src_re: &[f64],
    src_im: &[f64],
    dst_re: &mut [f64],
    dst_im: &mut [f64],
) {
    stockham_stage_1d_tail_scalar(stage, 0, src_re, src_im, dst_re, dst_im);
}

/// Pure-safe scalar strided batched Stockham stage over row-major `(len, width)` buffers
/// with source row stride `src_stride` and destination row stride `dst_stride`, covering
/// column slice `c_start..c_end`.
#[allow(
    clippy::too_many_arguments,
    reason = "Matches the split-complex strided batched Stockham dispatch signature with column range."
)]
pub(crate) fn stockham_stage_batched_range_scalar(
    stage: &StageTwiddles,
    src_stride: usize,
    dst_stride: usize,
    c_start: usize,
    c_end: usize,
    src_re: &[f64],
    src_im: &[f64],
    dst_re: &mut [f64],
    dst_im: &mut [f64],
) {
    if c_start >= c_end {
        return;
    }
    let l = stage.l;
    let m = stage.m;
    let lm = l * m;
    let ss = src_stride;
    let ds = dst_stride;

    match stage.radix {
        2 => {
            for q in 0..m {
                for j in 0..l {
                    let i0 = (l * q + j) * ss;
                    let i1 = (l * q + lm + j) * ss;
                    let o0 = (2 * l * q + j) * ds;
                    let o1 = o0 + l * ds;
                    if l == 1 {
                        for c in c_start..c_end {
                            let (y0, y1) = butterfly2_scalar(
                                src_re[i0 + c],
                                src_im[i0 + c],
                                src_re[i1 + c],
                                src_im[i1 + c],
                            );
                            dst_re[o0 + c] = y0.0;
                            dst_im[o0 + c] = y0.1;
                            dst_re[o1 + c] = y1.0;
                            dst_im[o1 + c] = y1.1;
                        }
                    } else {
                        let (c1, s1) = (stage.cos[j], stage.sin[j]);
                        for c in c_start..c_end {
                            let (z1r, z1i) = cmul_twiddle(src_re[i1 + c], src_im[i1 + c], c1, s1);
                            let (y0, y1) =
                                butterfly2_scalar(src_re[i0 + c], src_im[i0 + c], z1r, z1i);
                            dst_re[o0 + c] = y0.0;
                            dst_im[o0 + c] = y0.1;
                            dst_re[o1 + c] = y1.0;
                            dst_im[o1 + c] = y1.1;
                        }
                    }
                }
            }
        }
        3 => {
            let lm2 = 2 * lm;
            for q in 0..m {
                for j in 0..l {
                    let i0 = (l * q + j) * ss;
                    let i1 = (l * q + lm + j) * ss;
                    let i2 = (l * q + lm2 + j) * ss;
                    let o0 = (3 * l * q + j) * ds;
                    let o1 = o0 + l * ds;
                    let o2 = o1 + l * ds;
                    if l == 1 {
                        for c in c_start..c_end {
                            let y = butterfly3_scalar(
                                src_re[i0 + c],
                                src_im[i0 + c],
                                src_re[i1 + c],
                                src_im[i1 + c],
                                src_re[i2 + c],
                                src_im[i2 + c],
                            );
                            dst_re[o0 + c] = y[0].0;
                            dst_im[o0 + c] = y[0].1;
                            dst_re[o1 + c] = y[1].0;
                            dst_im[o1 + c] = y[1].1;
                            dst_re[o2 + c] = y[2].0;
                            dst_im[o2 + c] = y[2].1;
                        }
                    } else {
                        let (c1, s1) = (stage.cos[j], stage.sin[j]);
                        let (c2, s2) = (stage.cos[l + j], stage.sin[l + j]);
                        for c in c_start..c_end {
                            let (z1r, z1i) = cmul_twiddle(src_re[i1 + c], src_im[i1 + c], c1, s1);
                            let (z2r, z2i) = cmul_twiddle(src_re[i2 + c], src_im[i2 + c], c2, s2);
                            let y = butterfly3_scalar(
                                src_re[i0 + c],
                                src_im[i0 + c],
                                z1r,
                                z1i,
                                z2r,
                                z2i,
                            );
                            dst_re[o0 + c] = y[0].0;
                            dst_im[o0 + c] = y[0].1;
                            dst_re[o1 + c] = y[1].0;
                            dst_im[o1 + c] = y[1].1;
                            dst_re[o2 + c] = y[2].0;
                            dst_im[o2 + c] = y[2].1;
                        }
                    }
                }
            }
        }
        4 => {
            let lm2 = 2 * lm;
            let lm3 = 3 * lm;
            for q in 0..m {
                for j in 0..l {
                    let i0 = (l * q + j) * ss;
                    let i1 = (l * q + lm + j) * ss;
                    let i2 = (l * q + lm2 + j) * ss;
                    let i3 = (l * q + lm3 + j) * ss;
                    let o0 = (4 * l * q + j) * ds;
                    let o1 = o0 + l * ds;
                    let o2 = o1 + l * ds;
                    let o3 = o2 + l * ds;
                    if l == 1 {
                        for c in c_start..c_end {
                            let y = butterfly4_scalar(
                                src_re[i0 + c],
                                src_im[i0 + c],
                                src_re[i1 + c],
                                src_im[i1 + c],
                                src_re[i2 + c],
                                src_im[i2 + c],
                                src_re[i3 + c],
                                src_im[i3 + c],
                            );
                            dst_re[o0 + c] = y[0].0;
                            dst_im[o0 + c] = y[0].1;
                            dst_re[o1 + c] = y[1].0;
                            dst_im[o1 + c] = y[1].1;
                            dst_re[o2 + c] = y[2].0;
                            dst_im[o2 + c] = y[2].1;
                            dst_re[o3 + c] = y[3].0;
                            dst_im[o3 + c] = y[3].1;
                        }
                    } else {
                        let (c1, s1) = (stage.cos[j], stage.sin[j]);
                        let (c2, s2) = (stage.cos[l + j], stage.sin[l + j]);
                        let (c3, s3) = (stage.cos[2 * l + j], stage.sin[2 * l + j]);
                        for c in c_start..c_end {
                            let (z1r, z1i) = cmul_twiddle(src_re[i1 + c], src_im[i1 + c], c1, s1);
                            let (z2r, z2i) = cmul_twiddle(src_re[i2 + c], src_im[i2 + c], c2, s2);
                            let (z3r, z3i) = cmul_twiddle(src_re[i3 + c], src_im[i3 + c], c3, s3);
                            let y = butterfly4_scalar(
                                src_re[i0 + c],
                                src_im[i0 + c],
                                z1r,
                                z1i,
                                z2r,
                                z2i,
                                z3r,
                                z3i,
                            );
                            dst_re[o0 + c] = y[0].0;
                            dst_im[o0 + c] = y[0].1;
                            dst_re[o1 + c] = y[1].0;
                            dst_im[o1 + c] = y[1].1;
                            dst_re[o2 + c] = y[2].0;
                            dst_im[o2 + c] = y[2].1;
                            dst_re[o3 + c] = y[3].0;
                            dst_im[o3 + c] = y[3].1;
                        }
                    }
                }
            }
        }
        5 => {
            let lm2 = 2 * lm;
            let lm3 = 3 * lm;
            let lm4 = 4 * lm;
            for q in 0..m {
                for j in 0..l {
                    let i0 = (l * q + j) * ss;
                    let i1 = (l * q + lm + j) * ss;
                    let i2 = (l * q + lm2 + j) * ss;
                    let i3 = (l * q + lm3 + j) * ss;
                    let i4 = (l * q + lm4 + j) * ss;
                    let o0 = (5 * l * q + j) * ds;
                    let o1 = o0 + l * ds;
                    let o2 = o1 + l * ds;
                    let o3 = o2 + l * ds;
                    let o4 = o3 + l * ds;
                    if l == 1 {
                        for c in c_start..c_end {
                            let y = butterfly5_scalar(
                                src_re[i0 + c],
                                src_im[i0 + c],
                                src_re[i1 + c],
                                src_im[i1 + c],
                                src_re[i2 + c],
                                src_im[i2 + c],
                                src_re[i3 + c],
                                src_im[i3 + c],
                                src_re[i4 + c],
                                src_im[i4 + c],
                            );
                            dst_re[o0 + c] = y[0].0;
                            dst_im[o0 + c] = y[0].1;
                            dst_re[o1 + c] = y[1].0;
                            dst_im[o1 + c] = y[1].1;
                            dst_re[o2 + c] = y[2].0;
                            dst_im[o2 + c] = y[2].1;
                            dst_re[o3 + c] = y[3].0;
                            dst_im[o3 + c] = y[3].1;
                            dst_re[o4 + c] = y[4].0;
                            dst_im[o4 + c] = y[4].1;
                        }
                    } else {
                        let (c1, s1) = (stage.cos[j], stage.sin[j]);
                        let (c2, s2) = (stage.cos[l + j], stage.sin[l + j]);
                        let (c3, s3) = (stage.cos[2 * l + j], stage.sin[2 * l + j]);
                        let (c4, s4) = (stage.cos[3 * l + j], stage.sin[3 * l + j]);
                        for c in c_start..c_end {
                            let (z1r, z1i) = cmul_twiddle(src_re[i1 + c], src_im[i1 + c], c1, s1);
                            let (z2r, z2i) = cmul_twiddle(src_re[i2 + c], src_im[i2 + c], c2, s2);
                            let (z3r, z3i) = cmul_twiddle(src_re[i3 + c], src_im[i3 + c], c3, s3);
                            let (z4r, z4i) = cmul_twiddle(src_re[i4 + c], src_im[i4 + c], c4, s4);
                            let y = butterfly5_scalar(
                                src_re[i0 + c],
                                src_im[i0 + c],
                                z1r,
                                z1i,
                                z2r,
                                z2i,
                                z3r,
                                z3i,
                                z4r,
                                z4i,
                            );
                            dst_re[o0 + c] = y[0].0;
                            dst_im[o0 + c] = y[0].1;
                            dst_re[o1 + c] = y[1].0;
                            dst_im[o1 + c] = y[1].1;
                            dst_re[o2 + c] = y[2].0;
                            dst_im[o2 + c] = y[2].1;
                            dst_re[o3 + c] = y[3].0;
                            dst_im[o3 + c] = y[3].1;
                            dst_re[o4 + c] = y[4].0;
                            dst_im[o4 + c] = y[4].1;
                        }
                    }
                }
            }
        }
        8 => {
            let lm2 = 2 * lm;
            let lm3 = 3 * lm;
            let lm4 = 4 * lm;
            let lm5 = 5 * lm;
            let lm6 = 6 * lm;
            let lm7 = 7 * lm;
            for q in 0..m {
                for j in 0..l {
                    let i0 = (l * q + j) * ss;
                    let i1 = (l * q + lm + j) * ss;
                    let i2 = (l * q + lm2 + j) * ss;
                    let i3 = (l * q + lm3 + j) * ss;
                    let i4 = (l * q + lm4 + j) * ss;
                    let i5 = (l * q + lm5 + j) * ss;
                    let i6 = (l * q + lm6 + j) * ss;
                    let i7 = (l * q + lm7 + j) * ss;
                    let o0 = (8 * l * q + j) * ds;
                    let o1 = o0 + l * ds;
                    let o2 = o1 + l * ds;
                    let o3 = o2 + l * ds;
                    let o4 = o3 + l * ds;
                    let o5 = o4 + l * ds;
                    let o6 = o5 + l * ds;
                    let o7 = o6 + l * ds;
                    if l == 1 {
                        for c in c_start..c_end {
                            let y = butterfly8_scalar(
                                src_re[i0 + c],
                                src_im[i0 + c],
                                src_re[i1 + c],
                                src_im[i1 + c],
                                src_re[i2 + c],
                                src_im[i2 + c],
                                src_re[i3 + c],
                                src_im[i3 + c],
                                src_re[i4 + c],
                                src_im[i4 + c],
                                src_re[i5 + c],
                                src_im[i5 + c],
                                src_re[i6 + c],
                                src_im[i6 + c],
                                src_re[i7 + c],
                                src_im[i7 + c],
                            );
                            dst_re[o0 + c] = y[0].0;
                            dst_im[o0 + c] = y[0].1;
                            dst_re[o1 + c] = y[1].0;
                            dst_im[o1 + c] = y[1].1;
                            dst_re[o2 + c] = y[2].0;
                            dst_im[o2 + c] = y[2].1;
                            dst_re[o3 + c] = y[3].0;
                            dst_im[o3 + c] = y[3].1;
                            dst_re[o4 + c] = y[4].0;
                            dst_im[o4 + c] = y[4].1;
                            dst_re[o5 + c] = y[5].0;
                            dst_im[o5 + c] = y[5].1;
                            dst_re[o6 + c] = y[6].0;
                            dst_im[o6 + c] = y[6].1;
                            dst_re[o7 + c] = y[7].0;
                            dst_im[o7 + c] = y[7].1;
                        }
                    } else {
                        let (c1, s1) = (stage.cos[j], stage.sin[j]);
                        let (c2, s2) = (stage.cos[l + j], stage.sin[l + j]);
                        let (c3, s3) = (stage.cos[2 * l + j], stage.sin[2 * l + j]);
                        let (c4, s4) = (stage.cos[3 * l + j], stage.sin[3 * l + j]);
                        let (c5, s5) = (stage.cos[4 * l + j], stage.sin[4 * l + j]);
                        let (c6, s6) = (stage.cos[5 * l + j], stage.sin[5 * l + j]);
                        let (c7, s7) = (stage.cos[6 * l + j], stage.sin[6 * l + j]);
                        for c in c_start..c_end {
                            let (z1r, z1i) = cmul_twiddle(src_re[i1 + c], src_im[i1 + c], c1, s1);
                            let (z2r, z2i) = cmul_twiddle(src_re[i2 + c], src_im[i2 + c], c2, s2);
                            let (z3r, z3i) = cmul_twiddle(src_re[i3 + c], src_im[i3 + c], c3, s3);
                            let (z4r, z4i) = cmul_twiddle(src_re[i4 + c], src_im[i4 + c], c4, s4);
                            let (z5r, z5i) = cmul_twiddle(src_re[i5 + c], src_im[i5 + c], c5, s5);
                            let (z6r, z6i) = cmul_twiddle(src_re[i6 + c], src_im[i6 + c], c6, s6);
                            let (z7r, z7i) = cmul_twiddle(src_re[i7 + c], src_im[i7 + c], c7, s7);
                            let y = butterfly8_scalar(
                                src_re[i0 + c],
                                src_im[i0 + c],
                                z1r,
                                z1i,
                                z2r,
                                z2i,
                                z3r,
                                z3i,
                                z4r,
                                z4i,
                                z5r,
                                z5i,
                                z6r,
                                z6i,
                                z7r,
                                z7i,
                            );
                            dst_re[o0 + c] = y[0].0;
                            dst_im[o0 + c] = y[0].1;
                            dst_re[o1 + c] = y[1].0;
                            dst_im[o1 + c] = y[1].1;
                            dst_re[o2 + c] = y[2].0;
                            dst_im[o2 + c] = y[2].1;
                            dst_re[o3 + c] = y[3].0;
                            dst_im[o3 + c] = y[3].1;
                            dst_re[o4 + c] = y[4].0;
                            dst_im[o4 + c] = y[4].1;
                            dst_re[o5 + c] = y[5].0;
                            dst_im[o5 + c] = y[5].1;
                            dst_re[o6 + c] = y[6].0;
                            dst_im[o6 + c] = y[6].1;
                            dst_re[o7 + c] = y[7].0;
                            dst_im[o7 + c] = y[7].1;
                        }
                    }
                }
            }
        }
        _ => {}
    }
}

/// Scalar cache-blocked `8 x 8` split-complex matrix transpose:
/// `(nrows, ncols)` row-major `(src_re, src_im)` (row stride `src_stride`) ->
/// `(ncols, nrows)` row-major `(dst_re, dst_im)` (row stride `dst_stride`).
#[allow(
    clippy::too_many_arguments,
    reason = "Split-complex strided tile transpose takes source/destination real and imaginary planes with strides and dimensions."
)]
pub(crate) fn transpose_split_scalar(
    src_re: &[f64],
    src_im: &[f64],
    src_stride: usize,
    dst_re: &mut [f64],
    dst_im: &mut [f64],
    dst_stride: usize,
    nrows: usize,
    ncols: usize,
) {
    const BLK: usize = 8;
    let mut r0 = 0_usize;
    while r0 < nrows {
        let r_end = (r0 + BLK).min(nrows);
        let mut c0 = 0_usize;
        while c0 < ncols {
            let c_end = (c0 + BLK).min(ncols);
            for r in r0..r_end {
                let s_row = r * src_stride;
                for c in c0..c_end {
                    let d_idx = c * dst_stride + r;
                    dst_re[d_idx] = src_re[s_row + c];
                    dst_im[d_idx] = src_im[s_row + c];
                }
            }
            c0 = c_end;
        }
        r0 = r_end;
    }
}

/// Scalar pointwise complex multiply `(a_re + i a_im) * (b_re + i b_im)` using exact `mul_add`.
pub(crate) fn pointwise_mul_split_scalar(
    a_re: &[f64],
    a_im: &[f64],
    b_re: &[f64],
    b_im: &[f64],
    out_re: &mut [f64],
    out_im: &mut [f64],
) {
    for i in 0..out_re.len() {
        let ar = a_re[i];
        let ai = a_im[i];
        let br = b_re[i];
        let bi = b_im[i];
        out_re[i] = ar.mul_add(br, -ai * bi);
        out_im[i] = ar.mul_add(bi, ai * br);
    }
}

/// Scalar scale `buf[i] *= alpha`.
#[inline]
pub(crate) fn scale_in_place_scalar(buf: &mut [f64], alpha: f64) {
    if alpha == 1.0 {
        return;
    }
    for v in buf.iter_mut() {
        *v *= alpha;
    }
}

/// Scalar deinterleave `src[2*m] -> out_re[m]`, `src[2*m + 1] -> out_im[m]`.
#[inline]
pub(crate) fn deinterleave_pairs_scalar(src: &[f64], out_re: &mut [f64], out_im: &mut [f64]) {
    let h = out_re.len();
    for m in 0..h {
        out_re[m] = src[2 * m];
        out_im[m] = src[2 * m + 1];
    }
}

/// Scalar interleave `dst[2*m] = beta * in_re[m]`, `dst[2*m + 1] = beta * in_im[m]`.
#[inline]
pub(crate) fn interleave_pairs_scaled_scalar(
    in_re: &[f64],
    in_im: &[f64],
    beta: f64,
    dst: &mut [f64],
) {
    let h = in_re.len();
    for m in 0..h {
        dst[2 * m] = beta * in_re[m];
        dst[2 * m + 1] = beta * in_im[m];
    }
}

/// Scalar gather of `W` contiguous columns into row-major `(n, W)` AoSoA buffer `dst`.
#[inline]
pub(crate) fn gather_cols_scalar<const W: usize>(cols: [&[f64]; W], dst: &mut [f64]) {
    let n = cols[0].len();
    for r in 0..n {
        let row = &mut dst[r * W..r * W + W];
        for (slot, col) in row.iter_mut().zip(cols.iter()) {
            *slot = col[r];
        }
    }
}

/// Scalar scatter of row-major `(n, W)` AoSoA buffer `src` into `W` contiguous columns with
/// fused `alpha` scaling (`0`-ULP identical to `scale_in_place` + scatter).
#[inline]
pub(crate) fn scatter_cols_scaled_scalar<const W: usize>(
    src: &[f64],
    alpha: f64,
    cols: &mut [&mut [f64]; W],
) {
    let n = cols[0].len();
    if alpha == 1.0 {
        for r in 0..n {
            let row = &src[r * W..r * W + W];
            for (col, &val) in cols.iter_mut().zip(row.iter()) {
                col[r] = val;
            }
        }
    } else {
        for r in 0..n {
            let row = &src[r * W..r * W + W];
            for (col, &val) in cols.iter_mut().zip(row.iter()) {
                col[r] = val * alpha;
            }
        }
    }
}

/// Scalar `f64::mul_add` Bailey Step-2 twiddle recurrence and modulation covering column range
/// `c_start..c_end` across `nrows` rows of `(data_re, data_im)` (row stride `data_stride`).
#[allow(
    clippy::too_many_arguments,
    reason = "Bailey step-2 twiddle recurrence updates cur_c/cur_s and modulates nrows rows of split-complex strip data."
)]
pub(crate) fn bailey_twiddle_step_range_scalar(
    c_start: usize,
    c_end: usize,
    step_cos: &[f64],
    step_sin: &[f64],
    cur_c: &mut [f64],
    cur_s: &mut [f64],
    data_re: &mut [f64],
    data_im: &mut [f64],
    data_stride: usize,
    nrows: usize,
) {
    if c_start >= c_end || nrows == 0 {
        return;
    }
    for r in 0..nrows {
        if r > 0 {
            for c in c_start..c_end {
                let sc = step_cos[c];
                let ss = step_sin[c];
                let cc = cur_c[c];
                let cs = cur_s[c];
                cur_c[c] = cc.mul_add(sc, (-cs) * ss);
                cur_s[c] = cc.mul_add(ss, cs * sc);
            }
        }
        let row_off = r * data_stride;
        for c in c_start..c_end {
            let idx = row_off + c;
            let (zr, zi) = cmul_twiddle(data_re[idx], data_im[idx], cur_c[c], cur_s[c]);
            data_re[idx] = zr;
            data_im[idx] = zi;
        }
    }
}

/// Scalar `f64::mul_add` Bailey Step-2 twiddle recurrence and modulation across `0..width`.
#[inline]
#[allow(
    clippy::too_many_arguments,
    reason = "Bailey step-2 twiddle recurrence updates cur_c/cur_s and modulates nrows rows of split-complex strip data."
)]
pub(crate) fn bailey_twiddle_step_scalar(
    width: usize,
    step_cos: &[f64],
    step_sin: &[f64],
    cur_c: &mut [f64],
    cur_s: &mut [f64],
    data_re: &mut [f64],
    data_im: &mut [f64],
    data_stride: usize,
    nrows: usize,
) {
    bailey_twiddle_step_range_scalar(
        0,
        width,
        step_cos,
        step_sin,
        cur_c,
        cur_s,
        data_re,
        data_im,
        data_stride,
        nrows,
    );
}
