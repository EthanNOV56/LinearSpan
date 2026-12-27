//! Arbitrary-length Bluestein (Chirp-Z) DFT using exact `u128` chirp angles and minimal
//! `{2, 3, 5}`-smooth padding $M \ge 2N - 1$, plus Hermitian-folded odd-length `RFFT` / `IRFFT`.

use linearspan_core::{Error, Result, Workspace, WorkspaceFrame};

use crate::bailey::{BaileyPlan, bailey_crossover, choose_bailey_factors};
use crate::scale::{checked_add_bytes, checked_mul_bytes};
use crate::simd;
use crate::stockham::{StockhamPlan, cmul_twiddle};
use crate::twiddle::{factor_smooth_radices, next_smooth_len, sincos_2pi_ratio};

/// Smooth inner transform engine for Bluestein's length-$M$ circular convolution.
#[derive(Debug, Clone)]
enum SmoothEngine {
    Stockham(StockhamPlan),
    Bailey(BaileyPlan),
}

impl SmoothEngine {
    fn new(m: usize) -> Self {
        if m > bailey_crossover()
            && let Some((n1, n2)) = choose_bailey_factors(m)
        {
            return Self::Bailey(BaileyPlan::new(m, n1, n2));
        }
        let (radices, _) = factor_smooth_radices(m);
        Self::Stockham(StockhamPlan::new(m, &radices))
    }

    fn workspace_bytes(&self) -> Result<usize> {
        match self {
            Self::Stockham(p) => p.workspace_bytes(),
            Self::Bailey(p) => p.workspace_bytes(),
        }
    }

    fn exec_unnorm_fwd(
        &self,
        in_re: &[f64],
        in_im: &[f64],
        out_re: &mut [f64],
        out_im: &mut [f64],
        frame: WorkspaceFrame<'_>,
    ) -> Result<()> {
        match self {
            Self::Stockham(p) => p.exec_unnorm_fwd(in_re, in_im, out_re, out_im, frame),
            Self::Bailey(p) => p.exec_unnorm_fwd(in_re, in_im, out_re, out_im, 1.0, frame),
        }
    }
}

/// Precomputed Bluestein Chirp-Z plan for an arbitrary length `N >= 1`.
#[derive(Debug, Clone)]
pub(crate) struct BluesteinPlan {
    pub(crate) len: usize,
    pub(crate) pad_len: usize,
    /// Chirp table $w_k = e^{-i \pi k^2 / N} = c_k - i\,s_k$.
    pub(crate) chirp_cos: Vec<f64>,
    pub(crate) chirp_sin: Vec<f64>,
    /// Pre-scaled impulse spectrum $\hat{B}$ (`1 / M` folded in so $\|\hat{B}\|_\infty < 1$).
    pub(crate) b_hat_re: Vec<f64>,
    pub(crate) b_hat_im: Vec<f64>,
    inner: SmoothEngine,
}

impl BluesteinPlan {
    /// Construct a Bluestein plan for length `len >= 1`.
    pub(crate) fn new(len: usize) -> Result<Self> {
        if len == 0 {
            return Err(Error::InvalidInput {
                detail: "FFT length must be >= 1".to_owned(),
            });
        }
        let min_pad = len
            .checked_mul(2)
            .and_then(|v| v.checked_sub(1))
            .ok_or_else(|| Error::InvalidInput {
                detail: format!("Bluestein padding length overflows usize for len={len}"),
            })?;
        let pad_len = next_smooth_len(min_pad)?;
        let inner = SmoothEngine::new(pad_len);

        // Exact u128 chirp table: rem = (k^2) mod (2N), angle = 2*pi*rem / (2N) = pi*k^2 / N.
        let mut chirp_cos = Vec::with_capacity(len);
        let mut chirp_sin = Vec::with_capacity(len);
        let two_n_u128 = 2_u128 * (len as u128);
        let two_n_u64 = u64::try_from(two_n_u128).map_err(|_| Error::InvalidInput {
            detail: format!("FFT length {len} exceeds supported 63-bit twiddle range"),
        })?;
        for k in 0..len {
            let ku = k as u128;
            let rem = ((ku * ku) % two_n_u128) as u64;
            let (c, s) = sincos_2pi_ratio(rem, two_n_u64);
            chirp_cos.push(c);
            chirp_sin.push(s);
        }

        // Build impulse sequence b[0] = (1/M, 0), b[k] = b[M - k] = conj(w_k) / M = (wc, +ws) / M.
        let mut b_re = vec![0.0_f64; pad_len];
        let mut b_im = vec![0.0_f64; pad_len];
        let inv_m = 1.0 / (pad_len as f64);
        b_re[0] = inv_m;
        for k in 1..len {
            let cr = chirp_cos[k] * inv_m;
            let ci = chirp_sin[k] * inv_m;
            b_re[k] = cr;
            b_im[k] = ci;
            b_re[pad_len - k] = cr;
            b_im[pad_len - k] = ci;
        }

        let mut b_hat_re = vec![0.0_f64; pad_len];
        let mut b_hat_im = vec![0.0_f64; pad_len];
        let inner_bytes = inner.workspace_bytes()?;
        let mut tmp_ws = Workspace::with_capacity_bytes(inner_bytes)?;
        inner.exec_unnorm_fwd(&b_re, &b_im, &mut b_hat_re, &mut b_hat_im, tmp_ws.scope())?;

        Ok(Self {
            len,
            pad_len,
            chirp_cos,
            chirp_sin,
            b_hat_re,
            b_hat_im,
            inner,
        })
    }

    /// Exact workspace byte budget required by Bluestein execution.
    pub(crate) fn workspace_bytes(&self) -> Result<usize> {
        let buf_bytes = checked_mul_bytes(Workspace::bytes_for::<f64>(self.pad_len)?, 4)?;
        let inner_bytes = self.inner.workspace_bytes()?;
        checked_add_bytes(buf_bytes, inner_bytes)
    }

    /// Run length-$M$ circular convolution on pre-modulated `(a_re, a_im)` into `(c_re, c_im)`.
    fn convolve(
        &self,
        a_re: &mut [f64],
        a_im: &mut [f64],
        c_re: &mut [f64],
        c_im: &mut [f64],
        mut rest: WorkspaceFrame<'_>,
    ) -> Result<()> {
        // Forward length-M DFT: c = FFT_M(a).
        self.inner
            .exec_unnorm_fwd(a_re, a_im, c_re, c_im, rest.reborrow())?;
        // Pointwise multiply by pre-scaled B_hat into a.
        simd::pointwise_mul_split(c_re, c_im, &self.b_hat_re, &self.b_hat_im, a_re, a_im);
        // Unnormalized inverse length-M DFT via conjugate swap: (ci, cr) = FFT_M(ai, ar).
        self.inner.exec_unnorm_fwd(a_im, a_re, c_im, c_re, rest)?;
        Ok(())
    }

    /// Execute forward complex Bluestein DFT `(in_re, in_im) -> (out_re, out_im)` scaled by `alpha`.
    ///
    /// Backward DFTs pass `(in_im, in_re)` and `(out_im, out_re)` via the conjugate-swap identity.
    pub(crate) fn exec_fwd_scaled(
        &self,
        in_re: &[f64],
        in_im: &[f64],
        out_re: &mut [f64],
        out_im: &mut [f64],
        alpha: f64,
        frame: WorkspaceFrame<'_>,
    ) -> Result<()> {
        let n = self.len;
        let m = self.pad_len;
        let (a_re, frame) = frame.try_alloc::<f64>(m)?;
        let (a_im, frame) = frame.try_alloc::<f64>(m)?;
        let (c_re, frame) = frame.try_alloc::<f64>(m)?;
        let (c_im, rest) = frame.try_alloc::<f64>(m)?;

        for k in 0..n {
            let (zr, zi) = cmul_twiddle(in_re[k], in_im[k], self.chirp_cos[k], self.chirp_sin[k]);
            a_re[k] = zr;
            a_im[k] = zi;
        }
        a_re[n..m].fill(0.0);
        a_im[n..m].fill(0.0);

        self.convolve(a_re, a_im, c_re, c_im, rest)?;

        for k in 0..n {
            let (zr, zi) = cmul_twiddle(c_re[k], c_im[k], self.chirp_cos[k], self.chirp_sin[k]);
            out_re[k] = alpha * zr;
            out_im[k] = alpha * zi;
        }
        Ok(())
    }

    /// Execute in-place forward complex Bluestein DFT on `(re, im)` scaled by `alpha`.
    pub(crate) fn exec_fwd_in_place_scaled(
        &self,
        re: &mut [f64],
        im: &mut [f64],
        alpha: f64,
        frame: WorkspaceFrame<'_>,
    ) -> Result<()> {
        let n = self.len;
        let m = self.pad_len;
        let (a_re, frame) = frame.try_alloc::<f64>(m)?;
        let (a_im, frame) = frame.try_alloc::<f64>(m)?;
        let (c_re, frame) = frame.try_alloc::<f64>(m)?;
        let (c_im, rest) = frame.try_alloc::<f64>(m)?;

        for k in 0..n {
            let (zr, zi) = cmul_twiddle(re[k], im[k], self.chirp_cos[k], self.chirp_sin[k]);
            a_re[k] = zr;
            a_im[k] = zi;
        }
        a_re[n..m].fill(0.0);
        a_im[n..m].fill(0.0);

        self.convolve(a_re, a_im, c_re, c_im, rest)?;

        for k in 0..n {
            let (zr, zi) = cmul_twiddle(c_re[k], c_im[k], self.chirp_cos[k], self.chirp_sin[k]);
            re[k] = alpha * zr;
            im[k] = alpha * zi;
        }
        Ok(())
    }

    /// Execute Hermitian-folded real-to-complex `RFFT` for odd length `N` with prime factor `>= 7`,
    /// writing `complex_len = N / 2 + 1` bins into `(out_re, out_im)`.
    pub(crate) fn exec_rfft_scaled(
        &self,
        input: &[f64],
        out_re: &mut [f64],
        out_im: &mut [f64],
        alpha: f64,
        frame: WorkspaceFrame<'_>,
    ) -> Result<()> {
        let n = self.len;
        let m = self.pad_len;
        let h = n / 2;
        let (a_re, frame) = frame.try_alloc::<f64>(m)?;
        let (a_im, frame) = frame.try_alloc::<f64>(m)?;
        let (c_re, frame) = frame.try_alloc::<f64>(m)?;
        let (c_im, rest) = frame.try_alloc::<f64>(m)?;

        for k in 0..n {
            let x = input[k];
            a_re[k] = x * self.chirp_cos[k];
            a_im[k] = -x * self.chirp_sin[k];
        }
        a_re[n..m].fill(0.0);
        a_im[n..m].fill(0.0);

        self.convolve(a_re, a_im, c_re, c_im, rest)?;

        let (z0r, _) = cmul_twiddle(c_re[0], c_im[0], self.chirp_cos[0], self.chirp_sin[0]);
        out_re[0] = alpha * z0r;
        out_im[0] = 0.0;
        for k in 1..=h {
            let (zr, zi) = cmul_twiddle(c_re[k], c_im[k], self.chirp_cos[k], self.chirp_sin[k]);
            out_re[k] = alpha * zr;
            out_im[k] = alpha * zi;
        }
        Ok(())
    }

    /// Execute Hermitian-folded complex-to-real `IRFFT` for odd length `N` with prime factor `>= 7`.
    ///
    /// Projects `in_im[0]` to `0.0` (callers validate finiteness of `in_im[0]` before calling).
    pub(crate) fn exec_irfft_scaled(
        &self,
        in_re: &[f64],
        in_im: &[f64],
        output: &mut [f64],
        alpha: f64,
        frame: WorkspaceFrame<'_>,
    ) -> Result<()> {
        let n = self.len;
        let m = self.pad_len;
        let h = n / 2;
        let (a_re, frame) = frame.try_alloc::<f64>(m)?;
        let (a_im, frame) = frame.try_alloc::<f64>(m)?;
        let (c_re, frame) = frame.try_alloc::<f64>(m)?;
        let (c_im, rest) = frame.try_alloc::<f64>(m)?;

        // Conjugate-swap backward DFT: feed u = (X_im, X_re) into forward Bluestein;
        // the real output is the imaginary component of the forward Bluestein result.
        let (z0r, z0i) = cmul_twiddle(0.0, in_re[0], self.chirp_cos[0], self.chirp_sin[0]);
        a_re[0] = z0r;
        a_im[0] = z0i;
        for k in 1..=h {
            let xr = in_re[k];
            let xi = in_im[k];
            let (zkr, zki) = cmul_twiddle(xi, xr, self.chirp_cos[k], self.chirp_sin[k]);
            a_re[k] = zkr;
            a_im[k] = zki;

            let nk = n - k;
            let (znr, zni) = cmul_twiddle(-xi, xr, self.chirp_cos[nk], self.chirp_sin[nk]);
            a_re[nk] = znr;
            a_im[nk] = zni;
        }
        a_re[n..m].fill(0.0);
        a_im[n..m].fill(0.0);

        self.convolve(a_re, a_im, c_re, c_im, rest)?;

        for k in 0..n {
            let (_, zi) = cmul_twiddle(c_re[k], c_im[k], self.chirp_cos[k], self.chirp_sin[k]);
            output[k] = alpha * zi;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use linearspan_core::Workspace;

    use super::BluesteinPlan;
    use crate::twiddle::sincos_2pi_ratio;

    #[test]
    fn bluestein_matches_direct_dft_on_primes_and_composites() {
        let mut ws = Workspace::new();
        for &n in &[7_usize, 11, 13, 17, 31, 97] {
            let plan = BluesteinPlan::new(n).unwrap();
            let in_re: Vec<f64> = (0..n)
                .map(|i| ((i * 11 + 5) % 19) as f64 * 0.2 - 1.5)
                .collect();
            let in_im: Vec<f64> = (0..n)
                .map(|i| ((i * 7 + 2) % 17) as f64 * 0.15 - 1.0)
                .collect();

            let mut out_re = vec![0.0; n];
            let mut out_im = vec![0.0; n];
            let bytes = plan.workspace_bytes().unwrap();
            plan.exec_fwd_scaled(
                &in_re,
                &in_im,
                &mut out_re,
                &mut out_im,
                1.0,
                ws.try_scope(bytes).unwrap(),
            )
            .unwrap();

            let mut err_sq = 0.0_f64;
            let mut ref_sq = 0.0_f64;
            for k in 0..n {
                let mut rr = 0.0_f64;
                let mut ri = 0.0_f64;
                for j in 0..n {
                    let (c, s) = sincos_2pi_ratio(((k * j) % n) as u64, n as u64);
                    rr += in_re[j].mul_add(c, in_im[j] * s);
                    ri += (-in_re[j]).mul_add(s, in_im[j] * c);
                }
                err_sq += (out_re[k] - rr).powi(2) + (out_im[k] - ri).powi(2);
                ref_sq += rr * rr + ri * ri;
            }
            assert!(
                (err_sq / ref_sq).sqrt() <= 1e-13,
                "Bluestein mismatch at n={n}"
            );
        }
    }
}
