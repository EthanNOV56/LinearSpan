//! Cache-aware 1-transpose L2-strip Bailey Four-Step FFT with L1d-padded split-complex
//! tile transpose and $O(\sqrt{N})$ plan storage.

use linearspan_core::{Error, Result, Workspace, WorkspaceFrame};

use crate::scale::{checked_add_bytes, checked_mul_bytes};
use crate::simd;
use crate::stockham::{PLANE_SKEW_F64, StockhamPlan};
use crate::twiddle::{factor_smooth_radices, sincos_2pi_ratio};

/// Maximum column strip width in Bailey Step 1 and Step 3.
const BAILEY_MAX_STRIP: usize = 64;

/// Re-anchor interval along $k_2$ for fused Step-1 twiddle multiplication $\omega_N^{n_1 k_2}$.
const TWIDDLE_REANCHOR_ROWS: usize = 64;

/// Runtime L2-derived crossover length above which `{2, 3, 5}`-smooth FFTs use Bailey Four-Step.
///
/// Under `cfg!(miri)`, lowered to `32` so Miri strict-provenance tests exercise Bailey on
/// compact `8 x 8` (`N = 64`) and `10 x 12` (`N = 120`) factorizations.
#[inline]
#[must_use]
pub(crate) fn bailey_crossover() -> usize {
    if cfg!(miri) {
        32
    } else {
        (simd::detect_l2_bytes() / 64).max(1024)
    }
}

/// L1d-conflict-avoiding row stride for `T[n1 * stride + k2]` in `f64` elements.
#[inline]
#[must_use]
pub(crate) const fn l1d_padded_stride(cols: usize) -> usize {
    if cols >= 64 && (cols & 63) == 0 {
        cols + 8
    } else {
        cols
    }
}

/// Choose `(n1, n2)` with `n1 * n2 == n`, `n1 >= 4`, `n2 >= 4`, minimizing `|n1 - n2|`
/// for a `{2, 3, 5}`-smooth `n`.
#[must_use]
pub(crate) fn choose_bailey_factors(n: usize) -> Option<(usize, usize)> {
    let mut rem = n;
    let mut a = 0_usize;
    while rem > 0 && (rem & 1) == 0 {
        rem >>= 1;
        a += 1;
    }
    let mut b = 0_usize;
    while rem > 0 && rem.is_multiple_of(3) {
        rem /= 3;
        b += 1;
    }
    let mut c = 0_usize;
    while rem > 0 && rem.is_multiple_of(5) {
        rem /= 5;
        c += 1;
    }
    if rem != 1 || n < 16 {
        return None;
    }

    let mut best: Option<(usize, usize)> = None;
    let mut best_diff = usize::MAX;
    let mut p5 = 1_usize;
    for _ in 0..=c {
        let mut p35 = p5;
        for _ in 0..=b {
            let mut d = p35;
            for _ in 0..=a {
                let other = n / d;
                if d >= 4 && other >= 4 {
                    let (lo, hi) = if d <= other { (d, other) } else { (other, d) };
                    let diff = hi - lo;
                    if diff < best_diff || (diff == best_diff && best.is_some_and(|b| lo < b.0)) {
                        best_diff = diff;
                        best = Some((lo, hi));
                    }
                }
                d = d.saturating_mul(2);
            }
            p35 = p35.saturating_mul(3);
        }
        p5 = p5.saturating_mul(5);
    }
    best
}

/// Exact 64-byte aligned workspace byte budget required by a Bailey Four-Step plan with
/// factors `(n1, n2)` (shared by `BaileyPlan::workspace_bytes` and `fft_core_workspace_bytes`).
pub(crate) fn bailey_workspace_bytes_for(n1: usize, n2: usize) -> Result<usize> {
    let n2_stride = l1d_padded_stride(n2);
    let t_elems = n1
        .checked_mul(n2_stride)
        .and_then(|v| v.checked_add(PLANE_SKEW_F64))
        .ok_or(Error::AllocationFailed {
            bytes: usize::MAX,
            align: 64,
        })?;
    let max_dim = n1.max(n2);
    let strip_max = BAILEY_MAX_STRIP.min(max_dim);
    let strip_stride = l1d_padded_stride(strip_max);
    let strip_elems = max_dim
        .checked_mul(strip_stride)
        .and_then(|v| v.checked_add(PLANE_SKEW_F64))
        .ok_or(Error::AllocationFailed {
            bytes: usize::MAX,
            align: 64,
        })?;
    let t_bytes = checked_mul_bytes(Workspace::bytes_for::<f64>(t_elems)?, 2)?;
    let strip_bytes = checked_mul_bytes(Workspace::bytes_for::<f64>(strip_elems)?, 4)?;
    checked_add_bytes(t_bytes, strip_bytes)
}

/// Precomputed 1-transpose L2-strip Bailey Four-Step plan (`N = n1 * n2`).
///
/// Plan memory is strictly $O(\sqrt{N})$ (`plan_n1`, `plan_n2`, and `n1` step twiddles).
#[derive(Debug, Clone)]
pub(crate) struct BaileyPlan {
    pub(crate) len: usize,
    pub(crate) n1: usize,
    pub(crate) n2: usize,
    pub(crate) n2_stride: usize,
    pub(crate) plan_n1: StockhamPlan,
    pub(crate) plan_n2: StockhamPlan,
    /// Per-column step twiddle $\omega_N^{n_1} = c - i s$ for $0 \le n_1 < n_1$.
    pub(crate) step_cos: Vec<f64>,
    pub(crate) step_sin: Vec<f64>,
}

impl BaileyPlan {
    /// Construct a Bailey plan for `{2, 3, 5}`-smooth `n = n1 * n2`.
    #[must_use]
    pub(crate) fn new(n: usize, n1: usize, n2: usize) -> Self {
        let (r1, _) = factor_smooth_radices(n1);
        let (r2, _) = factor_smooth_radices(n2);
        let plan_n1 = StockhamPlan::new(n1, &r1);
        let plan_n2 = StockhamPlan::new(n2, &r2);
        let n2_stride = l1d_padded_stride(n2);

        let mut step_cos = Vec::with_capacity(n1);
        let mut step_sin = Vec::with_capacity(n1);
        let denom = n as u64;
        for col in 0..n1 {
            let (c, s) = sincos_2pi_ratio(col as u64, denom);
            step_cos.push(c);
            step_sin.push(s);
        }

        Self {
            len: n,
            n1,
            n2,
            n2_stride,
            plan_n1,
            plan_n2,
            step_cos,
            step_sin,
        }
    }

    /// Exact workspace byte budget required by [`Self::exec_unnorm_fwd`].
    pub(crate) fn workspace_bytes(&self) -> Result<usize> {
        bailey_workspace_bytes_for(self.n1, self.n2)
    }

    #[inline]
    fn choose_strip_width(inner_len: usize, outer_len: usize) -> usize {
        let v = simd::simd_width();
        let l2 = simd::detect_l2_bytes();
        let raw = l2 / (64 * inner_len.max(1));
        let aligned = (raw / v) * v;
        aligned.clamp(v, BAILEY_MAX_STRIP).min(outer_len).max(1)
    }

    /// Execute an unnormalized forward complex DFT `(in_re, in_im) -> (out_re, out_im)` via
    /// 1-transpose L2-strip Bailey Four-Step.
    ///
    /// Safe for both out-of-place and aliased-concept in-place execution (via
    /// [`Self::exec_unnorm_fwd_in_place`]) because Step 1 reads `in` completely into `T`
    /// before Step 3 writes `out`.
    pub(crate) fn exec_unnorm_fwd(
        &self,
        in_re: &[f64],
        in_im: &[f64],
        out_re: &mut [f64],
        out_im: &mut [f64],
        alpha: f64,
        frame: WorkspaceFrame<'_>,
    ) -> Result<()> {
        let t_base = self.n1 * self.n2_stride;
        let t_alloc = t_base + PLANE_SKEW_F64;
        let max_dim = self.n1.max(self.n2);
        let strip_max = BAILEY_MAX_STRIP.min(max_dim);
        let strip_cap = max_dim * l1d_padded_stride(strip_max);
        let strip_alloc = strip_cap + PLANE_SKEW_F64;

        let (t_re_raw, frame) = frame.try_alloc::<f64>(t_alloc)?;
        let (t_im_raw, frame) = frame.try_alloc::<f64>(t_alloc)?;
        let (sa_re_raw, frame) = frame.try_alloc::<f64>(strip_alloc)?;
        let (sa_im_raw, frame) = frame.try_alloc::<f64>(strip_alloc)?;
        let (sb_re_raw, frame) = frame.try_alloc::<f64>(strip_alloc)?;
        let (sb_im_raw, _) = frame.try_alloc::<f64>(strip_alloc)?;

        let t_re = &mut t_re_raw[..t_base];
        let t_im = &mut t_im_raw[..t_base];
        let sa_re = &mut sa_re_raw[..strip_cap];
        let sa_im = &mut sa_im_raw[..strip_cap];
        let sb_re = &mut sb_re_raw[..strip_cap];
        let sb_im = &mut sb_im_raw[..strip_cap];

        self.step1_and_transpose(in_re, in_im, t_re, t_im, sa_re, sa_im, sb_re, sb_im);
        self.step3_write_natural(
            t_re, t_im, out_re, out_im, alpha, sa_re, sa_im, sb_re, sb_im,
        );
        Ok(())
    }

    /// Execute an in-place forward complex DFT on `(re, im)` with zero extra `in` copy.
    pub(crate) fn exec_unnorm_fwd_in_place(
        &self,
        re: &mut [f64],
        im: &mut [f64],
        alpha: f64,
        frame: WorkspaceFrame<'_>,
    ) -> Result<()> {
        let t_base = self.n1 * self.n2_stride;
        let t_alloc = t_base + PLANE_SKEW_F64;
        let max_dim = self.n1.max(self.n2);
        let strip_max = BAILEY_MAX_STRIP.min(max_dim);
        let strip_cap = max_dim * l1d_padded_stride(strip_max);
        let strip_alloc = strip_cap + PLANE_SKEW_F64;

        let (t_re_raw, frame) = frame.try_alloc::<f64>(t_alloc)?;
        let (t_im_raw, frame) = frame.try_alloc::<f64>(t_alloc)?;
        let (sa_re_raw, frame) = frame.try_alloc::<f64>(strip_alloc)?;
        let (sa_im_raw, frame) = frame.try_alloc::<f64>(strip_alloc)?;
        let (sb_re_raw, frame) = frame.try_alloc::<f64>(strip_alloc)?;
        let (sb_im_raw, _) = frame.try_alloc::<f64>(strip_alloc)?;

        let t_re = &mut t_re_raw[..t_base];
        let t_im = &mut t_im_raw[..t_base];
        let sa_re = &mut sa_re_raw[..strip_cap];
        let sa_im = &mut sa_im_raw[..strip_cap];
        let sb_re = &mut sb_re_raw[..strip_cap];
        let sb_im = &mut sb_im_raw[..strip_cap];

        self.step1_and_transpose(re, im, t_re, t_im, sa_re, sa_im, sb_re, sb_im);
        self.step3_write_natural(t_re, t_im, re, im, alpha, sa_re, sa_im, sb_re, sb_im);
        Ok(())
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "Bailey Step 1 fuses zero-copy strided N2 Stockham, 64-row L1d-slab SIMD twiddle multiply, and tile transpose into T."
    )]
    fn step1_and_transpose(
        &self,
        in_re: &[f64],
        in_im: &[f64],
        t_re: &mut [f64],
        t_im: &mut [f64],
        sa_re: &mut [f64],
        sa_im: &mut [f64],
        sb_re: &mut [f64],
        sb_im: &mut [f64],
    ) {
        let n = self.len as u64;
        let n1 = self.n1;
        let n2 = self.n2;
        let strip_w = Self::choose_strip_width(n2, n1);
        let mut cur_c = [1.0_f64; BAILEY_MAX_STRIP];
        let mut cur_s = [0.0_f64; BAILEY_MAX_STRIP];

        let mut c0 = 0_usize;
        while c0 < n1 {
            let w = (n1 - c0).min(strip_w);
            let strip_stride = l1d_padded_stride(w);
            let used = n2 * strip_stride;

            // Zero-copy strided Stage-0 directly from flat `(n2, n1)` input into `(sa, sb)`.
            let in_a = self.plan_n2.exec_batched_strided_from(
                w,
                &in_re[c0..],
                &in_im[c0..],
                n1,
                strip_stride,
                &mut sa_re[..used],
                &mut sa_im[..used],
                &mut sb_re[..used],
                &mut sb_im[..used],
            );
            let (res_re, res_im) = if in_a {
                (&mut sa_re[..used], &mut sa_im[..used])
            } else {
                (&mut sb_re[..used], &mut sb_im[..used])
            };

            // Process 64-row L1d slabs: SIMD FMA twiddle multiply immediately followed by
            // hot-L1d split-complex tile transpose into `T[c0..c0+w, k_slab..k_slab+slab_rows]`.
            let t_base_off = c0 * self.n2_stride;
            let mut k_slab = 0_usize;
            while k_slab < n2 {
                let slab_rows = (n2 - k_slab).min(TWIDDLE_REANCHOR_ROWS);
                if k_slab == 0 {
                    if slab_rows > 1 {
                        cur_c[..w].copy_from_slice(&self.step_cos[c0..c0 + w]);
                        cur_s[..w].copy_from_slice(&self.step_sin[c0..c0 + w]);
                        simd::bailey_twiddle_step(
                            w,
                            &self.step_cos[c0..c0 + w],
                            &self.step_sin[c0..c0 + w],
                            &mut cur_c[..w],
                            &mut cur_s[..w],
                            &mut res_re[strip_stride..],
                            &mut res_im[strip_stride..],
                            strip_stride,
                            slab_rows - 1,
                        );
                    }
                } else {
                    for col_off in 0..w {
                        let col = c0 + col_off;
                        let prod =
                            (u128::from(col as u64) * u128::from(k_slab as u64)) % u128::from(n);
                        let (c, s) = sincos_2pi_ratio(prod as u64, n);
                        cur_c[col_off] = c;
                        cur_s[col_off] = s;
                    }
                    let slab_off = k_slab * strip_stride;
                    simd::bailey_twiddle_step(
                        w,
                        &self.step_cos[c0..c0 + w],
                        &self.step_sin[c0..c0 + w],
                        &mut cur_c[..w],
                        &mut cur_s[..w],
                        &mut res_re[slab_off..],
                        &mut res_im[slab_off..],
                        strip_stride,
                        slab_rows,
                    );
                }

                let slab_off = k_slab * strip_stride;
                let t_off = t_base_off + k_slab;
                simd::transpose_split_tile(
                    &res_re[slab_off..],
                    &res_im[slab_off..],
                    strip_stride,
                    &mut t_re[t_off..],
                    &mut t_im[t_off..],
                    self.n2_stride,
                    slab_rows,
                    w,
                );
                k_slab += slab_rows;
            }
            c0 += w;
        }
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "Bailey Step 3 runs zero-copy strided N1 Stockham on L2 strips of T and writes natural order directly to out."
    )]
    fn step3_write_natural(
        &self,
        t_re: &[f64],
        t_im: &[f64],
        out_re: &mut [f64],
        out_im: &mut [f64],
        alpha: f64,
        sa_re: &mut [f64],
        sa_im: &mut [f64],
        sb_re: &mut [f64],
        sb_im: &mut [f64],
    ) {
        let n1 = self.n1;
        let n2 = self.n2;
        let strip_w = Self::choose_strip_width(n1, n2);

        let mut k0 = 0_usize;
        while k0 < n2 {
            let w = (n2 - k0).min(strip_w);
            let strip_stride = l1d_padded_stride(w);
            let used = n1 * strip_stride;

            if alpha == 1.0 {
                // Zero-copy Stage-0 from `T` and zero-copy final stage directly to natural `out`.
                self.plan_n1.exec_batched_strided_into(
                    w,
                    &t_re[k0..],
                    &t_im[k0..],
                    self.n2_stride,
                    &mut out_re[k0..],
                    &mut out_im[k0..],
                    n2,
                    strip_stride,
                    &mut sa_re[..used],
                    &mut sa_im[..used],
                    &mut sb_re[..used],
                    &mut sb_im[..used],
                );
            } else {
                let in_a = self.plan_n1.exec_batched_strided_from(
                    w,
                    &t_re[k0..],
                    &t_im[k0..],
                    self.n2_stride,
                    strip_stride,
                    &mut sa_re[..used],
                    &mut sa_im[..used],
                    &mut sb_re[..used],
                    &mut sb_im[..used],
                );
                let (res_re, res_im) = if in_a {
                    (&mut sa_re[..used], &mut sa_im[..used])
                } else {
                    (&mut sb_re[..used], &mut sb_im[..used])
                };

                for k1 in 0..n1 {
                    let src_off = k1 * strip_stride;
                    let dst_off = k1 * n2 + k0;
                    simd::scale_in_place(&mut res_re[src_off..src_off + w], alpha);
                    simd::scale_in_place(&mut res_im[src_off..src_off + w], alpha);
                    out_re[dst_off..dst_off + w].copy_from_slice(&res_re[src_off..src_off + w]);
                    out_im[dst_off..dst_off + w].copy_from_slice(&res_im[src_off..src_off + w]);
                }
            }
            k0 += w;
        }
    }
}

#[cfg(test)]
mod tests {
    use linearspan_core::Workspace;

    use super::{BaileyPlan, choose_bailey_factors, l1d_padded_stride};
    use crate::stockham::StockhamPlan;
    use crate::twiddle::factor_smooth_radices;

    #[test]
    fn bailey_matches_stockham_on_square_and_rectangular_factors() {
        assert_eq!(l1d_padded_stride(64), 72);
        assert_eq!(l1d_padded_stride(128), 136);
        assert_eq!(l1d_padded_stride(60), 60);
        assert_eq!(choose_bailey_factors(64), Some((8, 8)));
        assert_eq!(choose_bailey_factors(120), Some((10, 12)));

        let mut ws = Workspace::new();
        for &n in &[64_usize, 120, 256] {
            let (n1, n2) = choose_bailey_factors(n).unwrap();
            let bplan = BaileyPlan::new(n, n1, n2);
            let (radices, rem) = factor_smooth_radices(n);
            assert_eq!(rem, 1);
            let splan = StockhamPlan::new(n, &radices);

            let in_re: Vec<f64> = (0..n)
                .map(|i| ((i * 17 + 3) % 29) as f64 * 0.1 - 1.2)
                .collect();
            let in_im: Vec<f64> = (0..n)
                .map(|i| ((i * 13 + 7) % 23) as f64 * 0.1 - 1.0)
                .collect();

            let mut s_re = vec![0.0; n];
            let mut s_im = vec![0.0; n];
            let sb = splan.workspace_bytes().unwrap();
            splan
                .exec_unnorm_fwd(
                    &in_re,
                    &in_im,
                    &mut s_re,
                    &mut s_im,
                    ws.try_scope(sb).unwrap(),
                )
                .unwrap();

            let mut b_re = vec![0.0; n];
            let mut b_im = vec![0.0; n];
            let bb = bplan.workspace_bytes().unwrap();
            bplan
                .exec_unnorm_fwd(
                    &in_re,
                    &in_im,
                    &mut b_re,
                    &mut b_im,
                    1.0,
                    ws.try_scope(bb).unwrap(),
                )
                .unwrap();

            let mut err_sq = 0.0_f64;
            let mut ref_sq = 0.0_f64;
            for i in 0..n {
                let dr = b_re[i] - s_re[i];
                let di = b_im[i] - s_im[i];
                err_sq += dr * dr + di * di;
                ref_sq += s_re[i] * s_re[i] + s_im[i] * s_im[i];
            }
            assert!(
                (err_sq / ref_sq).sqrt() <= 1e-13,
                "Bailey mismatch at n={n}"
            );

            // In-place parity check.
            let mut ip_re = in_re.clone();
            let mut ip_im = in_im.clone();
            bplan
                .exec_unnorm_fwd_in_place(&mut ip_re, &mut ip_im, 1.0, ws.try_scope(bb).unwrap())
                .unwrap();
            for i in 0..n {
                assert_eq!(ip_re[i].to_bits(), b_re[i].to_bits());
                assert_eq!(ip_im[i].to_bits(), b_im[i].to_bits());
            }
        }
    }
}
