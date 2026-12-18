//! Gu–Eisenstat (1995) Divide-and-Conquer upper bidiagonal Singular Value Decomposition with
//! exact deflation, shifted difference-of-squares rational secular root finding, Löwner orthogonal
//! left/right singular-vector reconstruction, and half-block BLAS-3 `gemm_into_with_frame` updates
//! (`LAPACK dbdsdc` / `dlasd1`–`dlasd4` equivalent).
//!
//! Dispatched automatically by [`super::ThinSvd`] whenever $\min(m, n) \ge 128$, delegating leaf
//! subproblems ($k \le 32$) to [`super::bidiag_svd_qr`].

use linearspan_blas::{
    apply_givens_cols, apply_givens_rows, blas3::gemm_into_with_frame, givens_rotation,
};
use linearspan_core::{
    Error, Mat, MatMut, Par, Result, Workspace, l2_norm, validate_finite_slice_named,
};

use super::qr_iter::bidiag_svd_qr;
use crate::{centered_spectrum_shift, ilog2_floor_pos, scale_by_pow2_exp};

/// Dimension threshold (`min(m, n) >= 128`) at which [`super::ThinSvd`] dispatches to bidiagonal D&C.
pub(crate) const SVD_DC_THRESHOLD: usize = 128;

/// Keep isolated blocks and graded recursive subproblems on QR up to this size.
const DC_LEAF: usize = 32;

// A graded block can have a tiny singular value even with no tiny entries.
// Use the forward and reverse Demmel–Kahan bounds before subdividing again.
fn use_qr_leaf(d: &[f64], e: &[f64]) -> bool {
    let n = d.len();
    if n <= 8 {
        return true;
    }
    if n > DC_LEAF {
        return false;
    }
    let hi = d.iter().chain(e).map(|v| v.abs()).fold(0.0, f64::max);
    let threshold = hi * ((n as f64) * f64::EPSILON).sqrt();
    let mut mu = d[0].abs();
    let mut lam = d[n - 1].abs();
    for j in 0..n - 1 {
        if mu.min(lam) <= threshold {
            return true;
        }
        mu = d[j + 1].abs() * (mu / (mu + e[j].abs()));
        lam = d[n - 2 - j].abs() * (lam / (lam + e[n - 2 - j].abs()));
    }
    mu.min(lam) <= threshold
}

/// Maximum safeguarded rational secular iterations per singular value before failing closed.
const MAX_SECULAR_ITERS: usize = 120;

/// Binary-exponent renormalization bounds (`2^-256` / `2^256`) keeping Gu–Eisenstat product
/// mantissas clear of IEEE-754 overflow and gradual underflow.
const PROD_RENORM_LO: f64 = crate::pow2_f64(-256);
const PROD_RENORM_HI: f64 = crate::pow2_f64(256);

/// Sparsity support of an active left basis column (`i >= 1`) in $U_{\text{work}}$ (all zero on
/// removed middle row `m = n1`), enabling half-block BLAS-3 GEMMs on `0..n1` and `(m + 1)..k`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum UOrigin {
    /// Nonzero strictly in top rows `0..n1` (`U_1`).
    Top,
    /// Nonzero in `0..n1` and `(m + 1)..k` (zero on row `m`) after Givens deflation.
    Dense,
    /// Nonzero strictly in bottom rows `(m + 1)..k` (`U_2`).
    Bot,
}

impl UOrigin {
    #[inline]
    const fn merge(self, other: Self) -> Self {
        match (self, other) {
            (Self::Top, Self::Top) => Self::Top,
            (Self::Bot, Self::Bot) => Self::Bot,
            _ => Self::Dense,
        }
    }
}

/// Sparsity support of an active right basis row in $V_{\text{work}}^\top$, enabling half-block
/// BLAS-3 GEMMs on left columns `0..=n1` and right columns `(n1 + 1)..k`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum VOrigin {
    /// Nonzero strictly in left columns `0..=n1` (`V_1^T`).
    Top,
    /// Nonzero across `0..k` after Givens deflation between a `Top` and a `Bot` row.
    Dense,
    /// Nonzero strictly in right columns `(n1 + 1)..k` (`V_2^T`).
    Bot,
}

impl VOrigin {
    #[inline]
    const fn merge(self, other: Self) -> Self {
        match (self, other) {
            (Self::Top, Self::Top) => Self::Top,
            (Self::Bot, Self::Bot) => Self::Bot,
            _ => Self::Dense,
        }
    }
}

/// Positive-pole (`i >= 1`) arrowhead entry tracked through merge-sorting and `dlasd2` deflation.
#[derive(Debug, Clone, Copy)]
struct PosPoleEntry {
    d: f64,
    d_orig: f64,
    z: f64,
    z_orig: f64,
    slot: usize,
    u_origin: UOrigin,
    v_origin: VOrigin,
}

/// Shifted secular singular-value root $\hat{\sigma}_j = \delta_{\text{origin\_idx}} + \tau_j > 0$
/// preserving full 53-bit relative accuracy on $(\hat{\sigma}_j - \delta_i)(\hat{\sigma}_j + \delta_i)$.
#[derive(Debug, Clone, Copy)]
struct SvdSecularRoot {
    origin_idx: usize,
    tau: f64,
    sigma: f64,
}

impl SvdSecularRoot {
    /// Evaluate $\hat{\sigma}_j^2 - \delta_i^2 = (\hat{\sigma}_j - \delta_i)(\hat{\sigma}_j + \delta_i)$
    /// without squaring or catastrophic cancellation.
    #[inline]
    fn diff_sq_from_pole(self, poles: &[f64], i: usize) -> f64 {
        let diff = (poles[self.origin_idx] - poles[i]) + self.tau;
        let sum = self.sigma + poles[i];
        diff * sum
    }
}

/// Evaluate the shifted SVD secular function
/// $f(\tau) = \rho^{-1} + \sum_{i=0}^{m-1} \frac{w_i^2}{(\delta_i - \sigma)(\delta_i + \sigma)}$
/// at $\sigma = \delta_{\text{orig}} + \tau > 0$, together with squared-coordinate split
/// derivatives $(\psi', \phi')$ and floating-point stopping floor `err_f`.
#[inline]
fn eval_svd_secular_shifted(
    poles: &[f64],
    shifted_poles: &[f64],
    w: &[f64],
    rho_inv: f64,
    orig_pole: f64,
    j: usize,
    tau: f64,
) -> (f64, f64, f64, f64, f64, f64) {
    let sigma = orig_pole + tau;
    let mut psi = 0.0_f64;
    let mut dpsi = 0.0_f64;
    for i in 0..=j {
        let d_minus = shifted_poles[i] - tau;
        let d_plus = poles[i] + sigma;
        let di_sq = d_minus * d_plus;
        let w2 = w[i] * w[i];
        let term = w2 / di_sq;
        psi += term;
        dpsi += term / di_sq;
    }

    let mut phi = 0.0_f64;
    let mut dphi = 0.0_f64;
    for i in (j + 1)..poles.len() {
        let d_minus = shifted_poles[i] - tau;
        let d_plus = poles[i] + sigma;
        let di_sq = d_minus * d_plus;
        let w2 = w[i] * w[i];
        let term = w2 / di_sq;
        phi += term;
        dphi += term / di_sq;
    }

    let pos = rho_inv + phi;
    let f = pos + psi;
    let df_dtau = 2.0 * sigma * (dpsi + dphi);
    let err_f = f64::EPSILON * (8.0 * (pos - psi) + tau.abs() * df_dtau);
    (f, psi, phi, dpsi, dphi, err_f)
}

/// Two-pole Borges–Gragg rational step $\delta x \in (D_j, D_{j+1})$ in squared coordinates
/// ($0 \le j < m - 1$, where $D_j = \delta_j^2 - \sigma^2 < 0 < \delta_{j+1}^2 - \sigma^2 = D_{j+1}$).
#[inline]
fn interior_rational_step_sq(f: f64, dpsi: f64, dphi: f64, dj_sq: f64, dj1_sq: f64) -> f64 {
    let prod = dj_sq * dj1_sq;
    let b = f * prod;
    let a = (dj_sq + dj1_sq).mul_add(f, -prod * (dpsi + dphi));
    let c = f - dj_sq.mul_add(dpsi, dj1_sq * dphi);
    let disc = (a * a - 4.0 * b * c).max(0.0).sqrt();

    if a >= 0.0 {
        let denom = a + disc;
        if denom == 0.0 { 0.0 } else { (2.0 * b) / denom }
    } else if c != 0.0 {
        (a - disc) / (2.0 * c)
    } else {
        -f / (dpsi + dphi)
    }
}

/// Exact-pole + linear Bunch–Nielsen–Sorensen rational step $\delta x \in (D_{m-1}, +\infty)$
/// for the exterior singular value $j = m - 1$ ($m \ge 2$, where $D_{m-1} = \delta_{m-1}^2 - \sigma^2 < 0$).
#[inline]
fn exterior_rational_step_sq(f: f64, dpsi_total: f64, w_last: f64, dr_sq: f64) -> f64 {
    let w2_last = w_last * w_last;
    let dpsi_last = w2_last / (dr_sq * dr_sq);
    let h1 = (dpsi_total - dpsi_last).max(0.0);
    if h1 == 0.0 {
        let c1 = f - dr_sq * dpsi_total;
        return if c1 > 0.0 {
            (f * dr_sq) / c1
        } else {
            -f / dpsi_total
        };
    }

    let h0 = f - w2_last / dr_sq;
    let b_ext = h0 - h1 * dr_sq;
    let c_ext = f * dr_sq;
    let disc = (b_ext * b_ext - 4.0 * h1 * c_ext).max(0.0).sqrt();

    if b_ext >= 0.0 {
        let denom = b_ext + disc;
        if denom == 0.0 {
            0.0
        } else {
            (-2.0 * c_ext) / denom
        }
    } else {
        (-b_ext + disc) / (2.0 * h1)
    }
}

/// Cancellation-free conversion from a squared-coordinate step $\delta x = (\sigma + \delta\tau)^2 - \sigma^2$
/// to the linear singular-value offset step $\delta\tau$.
#[inline]
fn dx_to_dtau(sigma: f64, dx: f64) -> f64 {
    let denom = sigma + (sigma * sigma + dx).max(0.0).sqrt();
    if denom == 0.0 { 0.0 } else { dx / denom }
}

/// Safeguarded midpoint between `tau_lo` and `tau_hi` (`tau_lo < tau_hi`, same non-zero sign).
#[inline]
fn safeguarded_bisect(tau_lo: f64, tau_hi: f64) -> f64 {
    if tau_lo > 0.0 && tau_hi > 64.0 * tau_lo {
        (tau_lo * tau_hi).sqrt()
    } else if tau_hi < 0.0 && tau_lo < 64.0 * tau_hi {
        -((tau_lo * tau_hi).sqrt())
    } else {
        0.5 * (tau_lo + tau_hi)
    }
}

/// Solve the $j$-th root ($0 \le j < m$) of $1 + \rho \sum_{i=0}^{m-1} \frac{w_i^2}{\delta_i^2 - \sigma^2} = 0$
/// (`LAPACK dlasd4`), where $0 \le \delta_0 < \delta_1 < \dots < \delta_{m-1}$, `rho > 0`, and $\|w\|_2 = 1$.
fn solve_secular_dlasd4(
    poles: &[f64],
    w: &[f64],
    sqrt_rho: f64,
    j: usize,
    shifted_poles: &mut [f64],
) -> Result<SvdSecularRoot> {
    let m = poles.len();
    let rho = sqrt_rho * sqrt_rho;
    if m == 1 {
        let sigma = l2_norm(&[poles[0], sqrt_rho]);
        let tau = if sigma + poles[0] == 0.0 {
            0.0
        } else {
            rho / (sigma + poles[0])
        };
        return Ok(SvdSecularRoot {
            origin_idx: 0,
            tau,
            sigma: poles[0] + tau,
        });
    }

    let rho_inv = 1.0 / rho;
    let (origin_idx, mut tau_lo, mut tau_hi, mut tau) = if j + 1 < m {
        let dj = poles[j];
        let dj1 = poles[j + 1];
        let h = dj1 - dj;
        for i in 0..m {
            shifted_poles[i] = poles[i] - dj;
        }
        let tau_mid = 0.5 * h;
        let (f_mid, psi_mid, phi_mid, dpsi_mid, dphi_mid, err_mid) =
            eval_svd_secular_shifted(poles, shifted_poles, w, rho_inv, dj, j, tau_mid);
        if f_mid.abs() <= err_mid {
            return Ok(SvdSecularRoot {
                origin_idx: j,
                tau: tau_mid,
                sigma: dj + tau_mid,
            });
        }

        let sigma_mid = dj + tau_mid;
        if f_mid > 0.0 {
            let hi = tau_mid;
            let pos_mid = rho_inv + phi_mid;
            let dx_lo = 0.5 * (w[j] * w[j]) / pos_mid;
            let lo = (dx_lo / (dj + (dj * dj + dx_lo).sqrt()))
                .min(0.5 * hi)
                .max(f64::MIN_POSITIVE);
            let dj_sq = (-tau_mid) * (dj + sigma_mid);
            let dj1_sq = (h - tau_mid) * (dj1 + sigma_mid);
            let dx = interior_rational_step_sq(f_mid, dpsi_mid, dphi_mid, dj_sq, dj1_sq);
            let cand = tau_mid + dx_to_dtau(sigma_mid, dx);
            let init = if cand > lo && cand < hi {
                cand
            } else {
                safeguarded_bisect(lo, hi)
            };
            (j, lo, hi, init)
        } else {
            let orig = j + 1;
            for i in 0..m {
                shifted_poles[i] = poles[i] - dj1;
            }
            let lo = -0.5 * h;
            let abs_psi = (-psi_mid).max(rho_inv);
            let dx_hi = 0.5 * (w[orig] * w[orig]) / abs_psi;
            let hi = (-(dx_hi / (2.0 * dj1)))
                .max(0.5 * lo)
                .min(-f64::MIN_POSITIVE);
            let dj_sq = (-0.5 * h) * (dj + sigma_mid);
            let dj1_sq = (0.5 * h) * (dj1 + sigma_mid);
            let dx = interior_rational_step_sq(f_mid, dpsi_mid, dphi_mid, dj_sq, dj1_sq);
            let cand = lo + dx_to_dtau(sigma_mid, dx);
            let init = if cand > lo && cand < hi {
                cand
            } else {
                safeguarded_bisect(lo, hi)
            };
            (orig, lo, hi, init)
        }
    } else {
        let orig = m - 1;
        let dm1 = poles[orig];
        for i in 0..m {
            shifted_poles[i] = poles[i] - dm1;
        }
        let dx_upper = rho * (1.0 + 16.0 * f64::EPSILON);
        let upper = dx_upper / (dm1 + (dm1 * dm1 + dx_upper).sqrt());
        let tau_mid = 0.5 * upper;
        let (f_mid, _psi_mid, _phi_mid, dpsi_mid, _dphi_mid, err_mid) =
            eval_svd_secular_shifted(poles, shifted_poles, w, rho_inv, dm1, orig, tau_mid);
        if f_mid.abs() <= err_mid {
            return Ok(SvdSecularRoot {
                origin_idx: orig,
                tau: tau_mid,
                sigma: dm1 + tau_mid,
            });
        }

        let (lo, hi) = if f_mid > 0.0 {
            let hi = tau_mid;
            let dx_lo = 0.5 * rho * (w[orig] * w[orig]);
            let lo = (dx_lo / (dm1 + (dm1 * dm1 + dx_lo).sqrt()))
                .min(0.5 * hi)
                .max(f64::MIN_POSITIVE);
            (lo, hi)
        } else {
            (tau_mid, upper)
        };
        let sigma_mid = dm1 + tau_mid;
        let dr_sq = (-tau_mid) * (dm1 + sigma_mid);
        let dx = exterior_rational_step_sq(f_mid, dpsi_mid, w[orig], dr_sq);
        let cand = tau_mid + dx_to_dtau(sigma_mid, dx);
        let init = if cand > lo && cand < hi {
            cand
        } else {
            safeguarded_bisect(lo, hi)
        };
        (orig, lo, hi, init)
    };

    let orig_pole = poles[origin_idx];
    let mut prev_abs_f = f64::INFINITY;
    let mut slow_steps = 0_u32;

    for _iter in 0..MAX_SECULAR_ITERS {
        let (f, _psi, _phi, dpsi, dphi, err_f) =
            eval_svd_secular_shifted(poles, shifted_poles, w, rho_inv, orig_pole, j, tau);

        if f < 0.0 {
            tau_lo = tau_lo.max(tau);
        } else if f > 0.0 {
            tau_hi = tau_hi.min(tau);
        } else {
            return Ok(SvdSecularRoot {
                origin_idx,
                tau,
                sigma: orig_pole + tau,
            });
        }

        let scale_tau = tau_lo.abs().max(tau_hi.abs());
        if f.abs() <= err_f || (tau_hi - tau_lo) <= 2.0 * f64::EPSILON * scale_tau {
            return Ok(SvdSecularRoot {
                origin_idx,
                tau,
                sigma: orig_pole + tau,
            });
        }

        if f.abs() > 0.5 * prev_abs_f {
            slow_steps += 1;
        } else {
            slow_steps = 0;
        }
        prev_abs_f = f.abs();

        let sigma = orig_pole + tau;
        let dx = if j + 1 < m {
            let dj_sq = (shifted_poles[j] - tau) * (poles[j] + sigma);
            let dj1_sq = (shifted_poles[j + 1] - tau) * (poles[j + 1] + sigma);
            interior_rational_step_sq(f, dpsi, dphi, dj_sq, dj1_sq)
        } else {
            let dr_sq = (shifted_poles[m - 1] - tau) * (poles[m - 1] + sigma);
            exterior_rational_step_sq(f, dpsi, w[m - 1], dr_sq)
        };

        let cand = tau + dx_to_dtau(sigma, dx);
        tau = if slow_steps < 2 && cand > tau_lo && cand < tau_hi {
            cand
        } else {
            slow_steps = 0;
            safeguarded_bisect(tau_lo, tau_hi)
        };
    }

    Err(Error::ConvergenceFailure {
        algorithm: "bidiag_svd_dc::dlasd4".to_owned(),
        iterations: MAX_SECULAR_ITERS,
        detail: format!(
            "SVD secular root j={j}/{m} failed to converge in bracket [{tau_lo:.3e}, {tau_hi:.3e}]"
        ),
    })
}

/// Recompute the exact Gu–Eisenstat (1995) Löwner vector $\hat{z} \in \mathbb{R}^m$ for
/// $1 + \sum_{i=0}^{m-1} \frac{\hat{z}_i^2}{\delta_i^2 - \hat{\sigma}_j^2} = 0$:
///
/// $$\hat{z}_i = \operatorname{copysign}\!\left(
/// \sqrt{ (\hat{\sigma}_{m-1}^2 - \delta_i^2)
///        \prod_{r=0}^{i-1} \frac{\delta_i^2 - \hat{\sigma}_r^2}{\delta_i^2 - \delta_r^2}
///        \prod_{r=i}^{m-2} \frac{\hat{\sigma}_r^2 - \delta_i^2}{\delta_{r+1}^2 - \delta_i^2} },\; z_i
/// \right)$$
///
/// evaluating every difference of squares in factored $(a - b)(a + b)$ shifted form with an
/// integer binary-exponent accumulator so no intermediate product ever overflows or underflows.
fn reconstruct_gu_eisenstat_svd_z(
    poles: &[f64],
    orig_z: &[f64],
    roots: &[SvdSecularRoot],
    z_hat: &mut [f64],
    par: Par,
) -> Result<()> {
    let m = poles.len();
    crate::spectral::parallel_segments(par, z_hat, 192, |start, values| {
        for (local, slot) in values.iter_mut().enumerate() {
            let i = start + local;
            let di = poles[i];
            let mut mant = roots[m - 1].diff_sq_from_pole(poles, i);
            let mut exp_acc = 0_i64;

            for (r, &root_r) in roots.iter().enumerate().take(i) {
                let num = -root_r.diff_sq_from_pole(poles, i);
                let den = (di - poles[r]) * (di + poles[r]);
                mant *= num / den;
                if mant > 0.0 && mant < PROD_RENORM_LO {
                    mant = scale_by_pow2_exp(mant, 256);
                    exp_acc -= 256;
                } else if mant > PROD_RENORM_HI {
                    mant = scale_by_pow2_exp(mant, -256);
                    exp_acc += 256;
                }
            }

            for r in i..(m - 1) {
                let num = roots[r].diff_sq_from_pole(poles, i);
                let den = (poles[r + 1] - di) * (poles[r + 1] + di);
                mant *= num / den;
                if mant > 0.0 && mant < PROD_RENORM_LO {
                    mant = scale_by_pow2_exp(mant, 256);
                    exp_acc -= 256;
                } else if mant > PROD_RENORM_HI {
                    mant = scale_by_pow2_exp(mant, -256);
                    exp_acc += 256;
                }
            }

            let mag = if mant <= 0.0 {
                0.0
            } else {
                let half_exp = exp_acc.div_euclid(2);
                let odd_scale = if exp_acc.rem_euclid(2) == 1 {
                    core::f64::consts::SQRT_2
                } else {
                    1.0
                };
                scale_by_pow2_exp(mant.sqrt() * odd_scale, half_exp.clamp(-3000, 3000) as i32)
            };
            *slot = mag.copysign(orig_z[i]);
        }
        Ok(())
    })
}

/// Canonicalize `-0.0 -> +0.0` and sort singular values `d` **descending**
/// ($\sigma_0 \ge \sigma_1 \ge \dots \ge \sigma_{k-1} \ge 0$), permuting columns of `u` and rows
/// of `vt` in lockstep (`0` heap allocations).
fn sort_svd_descending_in_place(d: &mut [f64], mut u: MatMut<'_, f64>, mut vt: MatMut<'_, f64>) {
    let k = d.len();
    for val in d.iter_mut() {
        if *val == 0.0 {
            *val = 0.0;
        }
    }
    if k <= 1 || d.windows(2).all(|w| w[0] >= w[1]) {
        return;
    }
    let want_u = u.nrows() > 0;
    let want_vt = vt.ncols() > 0;
    let u_rows = u.nrows();
    let vt_cols = vt.ncols();

    for i in 0..(k - 1) {
        let mut max_idx = i;
        let mut max_val = d[i];
        for (j, &dj) in d.iter().enumerate().skip(i + 1) {
            if dj > max_val {
                max_val = dj;
                max_idx = j;
            }
        }
        if max_idx != i {
            d.swap(i, max_idx);
            if want_u {
                for r in 0..u_rows {
                    let tmp = u[(r, i)];
                    u[(r, i)] = u[(r, max_idx)];
                    u[(r, max_idx)] = tmp;
                }
            }
            if want_vt {
                for c in 0..vt_cols {
                    let tmp = vt[(i, c)];
                    vt[(i, c)] = vt[(max_idx, c)];
                    vt[(max_idx, c)] = tmp;
                }
            }
        }
    }
}

/// Solve all secular roots on `poles` (`len == m >= 1`) with raw weights `z_sec` (`len == m`) and
/// reconstruct Gu–Eisenstat weights `z_hat` (`len == m`).
fn solve_and_reconstruct_svd_secular(
    poles: &[f64],
    z_sec: &[f64],
    roots_out: &mut Vec<SvdSecularRoot>,
    par: Par,
    z_hat_out: &mut [f64],
    shifted_storage: &mut [f64],
) -> Result<()> {
    let m = poles.len();
    let z_norm = l2_norm(z_sec);
    if z_norm == 0.0 || !z_norm.is_finite() {
        return Err(Error::NumericalInstability {
            detail: "bidiag_svd_dc secular weight vector norm underflowed".to_owned(),
        });
    }
    let mut w = Vec::with_capacity(m);
    for &zv in z_sec {
        w.push(zv / z_norm);
    }
    roots_out.resize(
        m,
        SvdSecularRoot {
            origin_idx: 0,
            tau: 0.0,
            sigma: 0.0,
        },
    );
    crate::spectral::secular_columns(
        par,
        m,
        roots_out,
        &mut [],
        shifted_storage,
        |start, slice, _, scratch| {
            let shifted_poles = &mut scratch[..m];
            for (local, slot) in slice.iter_mut().enumerate() {
                *slot = solve_secular_dlasd4(poles, &w, z_norm, start + local, shifted_poles)?;
            }
            Ok(())
        },
    )?;
    reconstruct_gu_eisenstat_svd_z(poles, z_sec, roots_out, z_hat_out, par)
}

/// Recursively compute singular values `d[0..k]` (sorted descending) and square orthogonal factors
/// `u_out` ($k \times k$, $U$) and `vt_out` ($k \times k$, $V^\top$) of an already-equilibrated
/// upper bidiagonal matrix $B = \operatorname{bidiag}(d, e)$.
fn bidiag_svd_dc_rec(
    d: &mut [f64],
    e: &mut [f64],
    mut u_out: MatMut<'_, f64>,
    mut vt_out: MatMut<'_, f64>,
    par: Par,
    ws: &mut Workspace,
) -> Result<()> {
    let k = d.len();
    if use_qr_leaf(d, e) {
        u_out.fill(0.0);
        vt_out.fill(0.0);
        for i in 0..k {
            u_out[(i, i)] = 1.0;
            vt_out[(i, i)] = 1.0;
        }
        return bidiag_svd_qr(d, e, u_out, vt_out);
    }

    // Remove middle row `m = k / 2` (`n1 = m`, `n2 = k - m - 1`).
    let m = k / 2;
    let n1 = m;
    let n2 = k - m - 1;
    let alpha = d[m];
    let beta = e[m];
    let e_couple = e[n1 - 1];
    e[n1 - 1] = 0.0;
    e[m] = 0.0;

    // 1. Reduce `n1 x (n1 + 1)` top block `B_top = [B_1, e_couple * e_{n1}]` to `[B_1_tilde, 0]`
    //    in `n1` right Givens rotations (`B_top * R_0 = [B_1_tilde, 0]`).
    let mut r0_cs = vec![(1.0_f64, 0.0_f64); n1];
    {
        let d1 = &mut d[0..n1];
        let e1 = &mut e[0..(n1 - 1)];
        let mut bulge = e_couple;
        for j in (0..n1).rev() {
            if bulge == 0.0 {
                break;
            }
            let (c, s, r) = givens_rotation(d1[j], bulge);
            d1[j] = r;
            r0_cs[j] = (c, s);
            if j > 0 {
                bulge = -s * e1[j - 1];
                e1[j - 1] *= c;
            }
        }
    }

    // 2. Recursively solve square `n1 x n1` `B_1_tilde` and `n2 x n2` `B_2`.
    u_out.fill(0.0);
    vt_out.fill(0.0);
    bidiag_svd_dc_rec(
        &mut d[0..n1],
        &mut e[0..(n1 - 1)],
        u_out.reborrow_mut().submatrix_mut(0, 1, n1, n1)?,
        vt_out.reborrow_mut().submatrix_mut(1, 0, n1, n1)?,
        par,
        ws,
    )?;
    vt_out[(0, n1)] = 1.0;
    {
        // Row 0 holds the null direction. Rotating columns commutes with
        // the row permutation that put the first child into rows 1..=n1.
        let mut vt1 = vt_out.reborrow_mut().submatrix_mut(0, 0, n1 + 1, n1 + 1)?;
        for (j, &(c, s)) in r0_cs.iter().enumerate() {
            if c != 1.0 || s != 0.0 {
                apply_givens_cols(vt1.reborrow_mut(), j, n1, c, -s)?;
            }
        }
    }
    bidiag_svd_dc_rec(
        &mut d[(m + 1)..k],
        &mut e[(m + 1)..(k - 1)],
        u_out.reborrow_mut().submatrix_mut(m + 1, m + 1, n2, n2)?,
        vt_out.reborrow_mut().submatrix_mut(m + 1, m + 1, n2, n2)?,
        par,
        ws,
    )?;
    let mut d_orig_arr = vec![0.0_f64; k];
    let mut z_orig_arr = vec![0.0_f64; k];
    let mut d_arr = vec![0.0_f64; k];
    let mut z_arr = vec![0.0_f64; k];
    u_out[(m, 0)] = 1.0;
    for slot in 0..=n1 {
        z_orig_arr[slot] = alpha * vt_out[(slot, n1)];
    }
    for slot in (m + 1)..k {
        z_orig_arr[slot] = beta * vt_out[(slot, m + 1)];
    }
    d_orig_arr[1..=n1].copy_from_slice(&d[..n1]);
    d_orig_arr[(m + 1)..].copy_from_slice(&d[(m + 1)..]);
    d_arr.copy_from_slice(&d_orig_arr);
    z_arr.copy_from_slice(&z_orig_arr);

    // Exact power-of-two scaling of `(d_arr, z_arr)` into `[0.0, 2.0)`.
    let mut scale_max = 0.0_f64;
    for i in 0..k {
        scale_max = scale_max.max(d_arr[i]).max(z_arr[i].abs());
    }
    if scale_max == 0.0 {
        d.fill(0.0);
        return Ok(());
    }
    let scale_shift = -ilog2_floor_pos(scale_max);
    for i in 0..k {
        d_arr[i] = scale_by_pow2_exp(d_arr[i], scale_shift);
        z_arr[i] = scale_by_pow2_exp(z_arr[i], scale_shift);
    }
    let tol = 8.0 * f64::EPSILON * scale_by_pow2_exp(scale_max, scale_shift);

    // 4. Merge the two descending child spectra (`1..=n1` and `(n1 + 1)..k`) into ascending pole
    //    order in O(k) by reading both ranges backwards.
    let mut merged_pos = Vec::with_capacity(k - 1);
    let (mut p1, mut p2) = (n1, n2);
    while p1 > 0 && p2 > 0 {
        let s1 = p1;
        let s2 = n1 + p2;
        if d_orig_arr[s1] <= d_orig_arr[s2] {
            merged_pos.push(PosPoleEntry {
                d: d_arr[s1],
                d_orig: d_orig_arr[s1],
                z: z_arr[s1],
                z_orig: z_orig_arr[s1],
                slot: s1,
                u_origin: UOrigin::Top,
                v_origin: VOrigin::Top,
            });
            p1 -= 1;
        } else {
            merged_pos.push(PosPoleEntry {
                d: d_arr[s2],
                d_orig: d_orig_arr[s2],
                z: z_arr[s2],
                z_orig: z_orig_arr[s2],
                slot: s2,
                u_origin: UOrigin::Bot,
                v_origin: VOrigin::Bot,
            });
            p2 -= 1;
        }
    }
    while p1 > 0 {
        let s1 = p1;
        merged_pos.push(PosPoleEntry {
            d: d_arr[s1],
            d_orig: d_orig_arr[s1],
            z: z_arr[s1],
            z_orig: z_orig_arr[s1],
            slot: s1,
            u_origin: UOrigin::Top,
            v_origin: VOrigin::Top,
        });
        p1 -= 1;
    }
    while p2 > 0 {
        let s2 = n1 + p2;
        merged_pos.push(PosPoleEntry {
            d: d_arr[s2],
            d_orig: d_orig_arr[s2],
            z: z_arr[s2],
            z_orig: z_orig_arr[s2],
            slot: s2,
            u_origin: UOrigin::Bot,
            v_origin: VOrigin::Bot,
        });
        p2 -= 1;
    }

    // 5. `dlasd2` exact deflation across positive poles:
    //    - Check tiny `|z_i| <= tol` FIRST so already-decoupled tiny singular values retain their
    //      exact unscaled `d_orig` without being zeroed!
    //    - Next check `d_i <= tol` (when `|z_i| > tol`): merge `z_i` into `z_0` via right Givens
    //      on `vt_out` rows `(0, slot)` and deflate singular value `0.0`.
    //    - Next check `|c * s * (d_curr - d_prev)| <= tol`: Givens-deflate on both `u_out` cols
    //      and `vt_out` rows.
    let mut z0 = z_arr[0];
    let mut z0_orig = z_orig_arr[0];
    let mut v0_origin = VOrigin::Top;
    let mut active_pos: Vec<PosPoleEntry> = Vec::with_capacity(k - 1);
    let mut deflated: Vec<(f64, usize)> = Vec::with_capacity(k);

    for mut item in merged_pos {
        if item.z.abs() <= tol {
            deflated.push((item.d_orig, item.slot));
            continue;
        }
        if item.d <= tol {
            let (c_g, s_g, r) = givens_rotation(z0, item.z);
            z0 = r;
            z0_orig = c_g.mul_add(z0_orig, s_g * item.z_orig);
            apply_givens_rows(vt_out.reborrow_mut(), 0, item.slot, c_g, s_g)?;
            v0_origin = v0_origin.merge(item.v_origin);
            deflated.push((0.0, item.slot));
            continue;
        }
        if let Some(prev) = active_pos.pop() {
            let (c_g, s_g, r) = givens_rotation(item.z, prev.z);
            let off_err = (c_g * s_g * (item.d - prev.d)).abs();
            if off_err <= tol {
                apply_givens_cols(u_out.reborrow_mut(), prev.slot, item.slot, c_g, -s_g)?;
                apply_givens_rows(vt_out.reborrow_mut(), prev.slot, item.slot, c_g, -s_g)?;
                let c2 = c_g * c_g;
                let s2 = s_g * s_g;
                let d_def_orig = c2 * prev.d_orig + s2 * item.d_orig;
                let d_surv = s2 * prev.d + c2 * item.d;
                let d_surv_orig = s2 * prev.d_orig + c2 * item.d_orig;
                deflated.push((d_def_orig, prev.slot));

                item.d = d_surv;
                item.d_orig = d_surv_orig;
                item.z = r;
                item.z_orig = c_g.mul_add(item.z_orig, s_g * prev.z_orig);
                item.u_origin = prev.u_origin.merge(item.u_origin);
                item.v_origin = prev.v_origin.merge(item.v_origin);
                active_pos.push(item);
            } else {
                active_pos.push(prev);
                active_pos.push(item);
            }
        } else {
            active_pos.push(item);
        }
    }

    // When all `i >= 1` poles deflated (`active_pos.is_empty()`), `M` is strictly diagonal with
    // `(0, 0) = z0_orig`, so slot `0` deflates directly with exact unscaled singular value `|z0_orig|`!
    let z0_active = z0.abs() > tol;
    if active_pos.is_empty() {
        if z0_orig < 0.0 {
            negate_col(u_out.reborrow_mut(), 0);
        }
        deflated.push((z0_orig.abs(), 0));
    }

    let p_pos = active_pos.len();
    let p = if p_pos == 0 { 0 } else { 1 + p_pos };

    if p == 0 {
        for &(d_def, slot) in &deflated {
            d[slot] = d_def;
        }
    } else {
        // Build `p x p` left (`s_u_cols[:, j]`) and right (`s_v_cols[:, j]`) secular singular
        // vectors plus scaled singular values `sigma_scaled[0..p]`.
        let mut u_perm_idx = Vec::with_capacity(p_pos);
        for (idx, item) in active_pos.iter().enumerate() {
            if item.u_origin == UOrigin::Top {
                u_perm_idx.push(idx);
            }
        }
        let u_k_top = u_perm_idx.len();
        for (idx, item) in active_pos.iter().enumerate() {
            if item.u_origin == UOrigin::Dense {
                u_perm_idx.push(idx);
            }
        }
        let u_k_top_dense = u_perm_idx.len();
        for (idx, item) in active_pos.iter().enumerate() {
            if item.u_origin == UOrigin::Bot {
                u_perm_idx.push(idx);
            }
        }

        let mut v_slots = Vec::with_capacity(p);
        let mut v_origins = Vec::with_capacity(p);
        v_slots.push(0_usize);
        v_origins.push(v0_origin);
        for item in &active_pos {
            v_slots.push(item.slot);
            v_origins.push(item.v_origin);
        }

        let mut v_perm_idx = Vec::with_capacity(p);
        for (idx, &orig) in v_origins.iter().enumerate() {
            if orig == VOrigin::Top {
                v_perm_idx.push(idx);
            }
        }
        let v_k_top = v_perm_idx.len();
        for (idx, &orig) in v_origins.iter().enumerate() {
            if orig == VOrigin::Dense {
                v_perm_idx.push(idx);
            }
        }
        let v_k_top_dense = v_perm_idx.len();
        for (idx, &orig) in v_origins.iter().enumerate() {
            if orig == VOrigin::Bot {
                v_perm_idx.push(idx);
            }
        }

        // Write normalized vectors in partitioned row order and descending
        // root order, so later GEMMs consume the secular matrices directly.
        let mut u_rows = vec![0usize; p];
        let mut v_rows = vec![0usize; p];
        for (p_row, &act_idx) in u_perm_idx.iter().enumerate() {
            u_rows[1 + act_idx] = 1 + p_row;
        }
        for (p_row, &act_idx) in v_perm_idx.iter().enumerate() {
            v_rows[act_idx] = p_row;
        }
        let frame = ws.try_scope(crate::spectral::merge_bytes(k, p, 2, par)?)?;
        let (su_storage, frame) = frame.try_alloc::<f64>(p * p)?;
        let (sv_storage, frame) = frame.try_alloc::<f64>(p * p)?;
        let (perm_storage, mut gemm_frame) = frame.try_alloc::<f64>(k * k)?;
        let mut sigma_scaled = vec![0.0_f64; p];

        if z0_active {
            let mut poles = Vec::with_capacity(p);
            let mut z_sec = Vec::with_capacity(p);
            poles.push(0.0);
            z_sec.push(z0);
            for item in &active_pos {
                poles.push(item.d);
                z_sec.push(item.z);
            }
            let mut roots = Vec::with_capacity(p);
            let mut z_hat = vec![0.0_f64; p];
            solve_and_reconstruct_svd_secular(
                &poles,
                &z_sec,
                &mut roots,
                par,
                &mut z_hat,
                perm_storage,
            )?;

            crate::spectral::secular_columns(
                par,
                p,
                su_storage,
                sv_storage,
                perm_storage,
                |start, u_cols, v_cols, work| {
                    let (u_col, v_col) = work[..2 * p].split_at_mut(p);
                    for (idx, (left, right)) in u_cols
                        .chunks_exact_mut(p)
                        .zip(v_cols.chunks_exact_mut(p))
                        .enumerate()
                    {
                        let root_j = roots[p - 1 - start - idx];
                        for i in 0..p {
                            v_col[i] = -z_hat[i] / root_j.diff_sq_from_pole(&poles, i);
                        }
                        u_col[0] = -1.0;
                        for i in 1..p {
                            u_col[i] = poles[i] * v_col[i];
                        }
                        let vn = l2_norm(v_col);
                        let un = l2_norm(u_col);
                        if vn == 0.0 || !vn.is_finite() || un == 0.0 || !un.is_finite() {
                            return Err(Error::NumericalInstability {
                                detail:
                                    "bidiag_svd_dc secular singular-vector normalization failed"
                                        .to_owned(),
                            });
                        }
                        for i in 0..p {
                            right[v_rows[i]] = v_col[i] / vn;
                            left[u_rows[i]] = u_col[i] / un;
                        }
                    }
                    Ok(())
                },
            )?;
            for (slot, root) in sigma_scaled.iter_mut().zip(&roots) {
                *slot = root.sigma;
            }
        } else {
            // `|z_0| <= tol` with `p_pos >= 1`: exact zero mode `sigma_0 = 0.0` paired with
            // `p_pos` positive secular roots on `active_pos`, with Gu-Eisenstat-orthogonal left
            // nullvector `u_0 = normalize([-1, z_hat_1 / d_1, ..., z_hat_{p-1} / d_{p-1}])`.
            let mut poles_pos = Vec::with_capacity(p_pos);
            let mut z_pos = Vec::with_capacity(p_pos);
            for item in &active_pos {
                poles_pos.push(item.d);
                z_pos.push(item.z);
            }
            let mut roots_pos = Vec::with_capacity(p_pos);
            let mut z_hat_pos = vec![0.0_f64; p_pos];
            solve_and_reconstruct_svd_secular(
                &poles_pos,
                &z_pos,
                &mut roots_pos,
                par,
                &mut z_hat_pos,
                perm_storage,
            )?;

            let mut s_u = MatMut::from_col_major_slice_mut(su_storage, p, p)?;
            let mut s_v = MatMut::from_col_major_slice_mut(sv_storage, p, p)?;
            s_v.reborrow_mut().col_mut(p - 1)?.fill(0.0);
            let mut u0_col = vec![0.0_f64; p];
            u0_col[0] = -1.0;
            for i in 0..p_pos {
                u0_col[1 + i] = z_hat_pos[i] / poles_pos[i];
            }
            let u0_norm = l2_norm(&u0_col);
            if u0_norm == 0.0 || !u0_norm.is_finite() {
                return Err(Error::NumericalInstability {
                    detail: "bidiag_svd_dc zero-mode left singular vector normalization failed"
                        .to_owned(),
                });
            }
            s_v[(v_rows[0], p - 1)] = 1.0;
            for i in 0..p {
                s_u[(u_rows[i], p - 1)] = u0_col[i] / u0_norm;
            }
            sigma_scaled[0] = 0.0;

            let mut v_col = vec![0.0_f64; p];
            let mut u_col = vec![0.0_f64; p];
            for (r, &root_r) in roots_pos.iter().enumerate() {
                let j = 1 + r;
                v_col[0] = 0.0;
                u_col[0] = -1.0;
                for i in 0..p_pos {
                    let vi = -z_hat_pos[i] / root_r.diff_sq_from_pole(&poles_pos, i);
                    v_col[1 + i] = vi;
                    u_col[1 + i] = poles_pos[i] * vi;
                }
                let vn = l2_norm(&v_col);
                let un = l2_norm(&u_col);
                if vn == 0.0 || !vn.is_finite() || un == 0.0 || !un.is_finite() {
                    return Err(Error::NumericalInstability {
                        detail: "bidiag_svd_dc positive secular vector normalization failed"
                            .to_owned(),
                    });
                }
                for i in 0..p {
                    s_v[(v_rows[i], p - 1 - j)] = v_col[i] / vn;
                    s_u[(u_rows[i], p - 1 - j)] = u_col[i] / un;
                }
                sigma_scaled[j] = root_r.sigma;
            }
        }

        for j in 0..p {
            d[j] = scale_by_pow2_exp(sigma_scaled[p - 1 - j], -scale_shift);
        }

        let s_u = MatMut::from_col_major_slice_mut(su_storage, p, p)?;
        let s_v = MatMut::from_col_major_slice_mut(sv_storage, p, p)?;
        // Half-block BLAS-3 GEMM for `U_merged[:, 0..p] = U_active * S_U`:
        // - Row `m` (`n1`) comes strictly from slot `0` (`u_out[(m, 0)] == 1.0`),
        // - Rows `0..n1` multiply `Top + Dense` positive columns,
        // - Rows `(m + 1)..k` multiply `Dense + Bot` positive columns.
        {
            let mut u_perm = MatMut::from_col_major_slice_mut(perm_storage, k, k)?;
            for (off, &(d_def, src)) in deflated.iter().enumerate() {
                d[p + off] = d_def;
                u_perm
                    .reborrow_mut()
                    .col_mut(p + off)?
                    .copy_from(u_out.as_ref().col(src)?)?;
            }
            for (p_col, &pos_idx) in u_perm_idx.iter().enumerate() {
                let src_col = active_pos[pos_idx].slot;
                let start = if p_col < u_k_top_dense { 0 } else { m + 1 };
                let end = if p_col < u_k_top { n1 } else { k };
                u_perm
                    .reborrow_mut()
                    .submatrix_mut(start, p_col, end - start, 1)?
                    .copy_from(u_out.as_ref().submatrix(start, src_col, end - start, 1)?)?;
            }
            if p < k {
                u_out
                    .reborrow_mut()
                    .subcols_mut(p, k - p)?
                    .copy_from(u_perm.as_ref().subcols(p, k - p)?)?;
            }
            if u_k_top_dense == 0 || u_k_top == p_pos {
                u_out.reborrow_mut().subcols_mut(0, p)?.fill(0.0);
            }
            for j in 0..p {
                u_out[(m, j)] = s_u[(0, j)];
            }
            if u_k_top_dense > 0 {
                let lhs = u_perm.as_ref().submatrix(0, 0, n1, u_k_top_dense)?;
                let rhs = s_u.as_ref().subrows(1, u_k_top_dense)?;
                let dst = u_out.reborrow_mut().submatrix_mut(0, 0, n1, p)?;
                gemm_into_with_frame(0.0, dst, 1.0, lhs, rhs, par, gemm_frame.reborrow())?;
            }
            let u_k_dense_bot = p_pos - u_k_top;
            if u_k_dense_bot > 0 {
                let lhs = u_perm
                    .as_ref()
                    .submatrix(m + 1, u_k_top, n2, u_k_dense_bot)?;
                let rhs = s_u.as_ref().subrows(1 + u_k_top, u_k_dense_bot)?;
                let dst = u_out.reborrow_mut().submatrix_mut(m + 1, 0, n2, p)?;
                gemm_into_with_frame(0.0, dst, 1.0, lhs, rhs, par, gemm_frame.reborrow())?;
            }
        }

        // The U products have finished. Reuse the permutation buffer
        // for rows of VT and multiply transposed views in column-major order.
        let mut vt_perm = MatMut::from_row_major_slice_mut(perm_storage, k, k)?;
        for (off, &(_, src)) in deflated.iter().enumerate() {
            vt_perm
                .reborrow_mut()
                .row_mut(p + off)?
                .copy_from(vt_out.as_ref().row(src)?)?;
        }
        for (p_idx, &act_idx) in v_perm_idx.iter().enumerate() {
            let src_row = v_slots[act_idx];
            let start = if p_idx < v_k_top_dense { 0 } else { m + 1 };
            let end = if p_idx < v_k_top { m + 1 } else { k };
            vt_perm
                .reborrow_mut()
                .submatrix_mut(p_idx, start, 1, end - start)?
                .copy_from(vt_out.as_ref().submatrix(src_row, start, 1, end - start)?)?;
        }
        if p < k {
            vt_out
                .reborrow_mut()
                .subrows_mut(p, k - p)?
                .copy_from(vt_perm.as_ref().subrows(p, k - p)?)?;
        }
        if v_k_top_dense == 0 || v_k_top == p {
            vt_out.reborrow_mut().subrows_mut(0, p)?.fill(0.0);
        }
        if v_k_top_dense > 0 {
            let rhs = s_v.as_ref().subrows(0, v_k_top_dense)?;
            let lhs = vt_perm.as_ref().submatrix(0, 0, v_k_top_dense, n1 + 1)?;
            let dst = vt_out.reborrow_mut().submatrix_mut(0, 0, p, n1 + 1)?;
            gemm_into_with_frame(
                0.0,
                dst.transpose_mut(),
                1.0,
                lhs.transpose(),
                rhs,
                par,
                gemm_frame.reborrow(),
            )?;
        }
        let v_k_dense_bot = p - v_k_top;
        if v_k_dense_bot > 0 {
            let rhs = s_v.as_ref().subrows(v_k_top, v_k_dense_bot)?;
            let lhs = vt_perm
                .as_ref()
                .submatrix(v_k_top, n1 + 1, v_k_dense_bot, n2)?;
            let dst = vt_out.reborrow_mut().submatrix_mut(0, n1 + 1, p, n2)?;
            gemm_into_with_frame(
                0.0,
                dst.transpose_mut(),
                1.0,
                lhs.transpose(),
                rhs,
                par,
                gemm_frame.reborrow(),
            )?;
        }
    }

    sort_svd_descending_in_place(d, u_out, vt_out);
    Ok(())
}

/// Negate column `col` of `u` (`u.nrows() > 0`).
#[inline]
fn negate_col(mut u: MatMut<'_, f64>, col: usize) {
    for r in 0..u.nrows() {
        let v = -u[(r, col)];
        u[(r, col)] = if v == 0.0 { 0.0 } else { v };
    }
}

/// Negate row `row` of `vt` (`vt.ncols() > 0`).
#[inline]
fn negate_row(mut vt: MatMut<'_, f64>, row: usize) {
    for c in 0..vt.ncols() {
        let v = -vt[(row, c)];
        vt[(row, c)] = if v == 0.0 { 0.0 } else { v };
    }
}

/// Compute all singular values and (optionally) accumulated left/right singular vectors of an
/// upper bidiagonal matrix $B \in \mathbb{R}^{k \times k}$ (`d` of length `k`, superdiagonal `e`
/// of length `k - 1`) via Gu–Eisenstat Divide-and-Conquer (`LAPACK dbdsdc`-equivalent).
///
/// - Non-empty outputs receive the singular vectors of B directly. A tall
///   `u` is zero-padded. The caller applies Householder reflectors afterwards.
/// - On return, `d` contains non-negative singular values sorted **descending**
///   ($\sigma_0 \ge \sigma_1 \ge \dots \ge \sigma_{k-1} \ge 0$) and `e` is zeroed.
pub(crate) fn bidiag_svd_dc(
    d: &mut [f64],
    e: &mut [f64],
    mut u: MatMut<'_, f64>,
    mut vt: MatMut<'_, f64>,
    par: Par,
    ws: &mut Workspace,
) -> Result<()> {
    let k = d.len();
    let want_u = u.nrows() > 0 || u.ncols() > 0;
    let want_vt = vt.nrows() > 0 || vt.ncols() > 0;

    if k == 0 {
        if !e.is_empty() {
            return Err(Error::DimensionMismatch {
                context: "bidiag_svd_dc superdiagonal length".to_owned(),
                expected: 0,
                actual: e.len(),
            });
        }
        if want_u {
            return Err(Error::DimensionMismatch {
                context: "bidiag_svd_dc u.ncols".to_owned(),
                expected: 0,
                actual: u.ncols(),
            });
        }
        if want_vt {
            return Err(Error::DimensionMismatch {
                context: "bidiag_svd_dc vt.nrows".to_owned(),
                expected: 0,
                actual: vt.nrows(),
            });
        }
        return Ok(());
    }
    if e.len() != k - 1 {
        return Err(Error::DimensionMismatch {
            context: "bidiag_svd_dc superdiagonal length".to_owned(),
            expected: k - 1,
            actual: e.len(),
        });
    }
    if want_u && u.ncols() != k {
        return Err(Error::DimensionMismatch {
            context: "bidiag_svd_dc u.ncols".to_owned(),
            expected: k,
            actual: u.ncols(),
        });
    }
    if want_vt && vt.nrows() != k {
        return Err(Error::DimensionMismatch {
            context: "bidiag_svd_dc vt.nrows".to_owned(),
            expected: k,
            actual: vt.nrows(),
        });
    }

    validate_finite_slice_named("d", d)?;
    validate_finite_slice_named("e", e)?;

    if want_u && u.nrows() < k {
        return Err(Error::DimensionMismatch {
            context: "bidiag_svd_dc u.nrows".to_owned(),
            expected: k,
            actual: u.nrows(),
        });
    }
    if want_vt && vt.ncols() != k {
        return Err(Error::DimensionMismatch {
            context: "bidiag_svd_dc vt.ncols".to_owned(),
            expected: k,
            actual: vt.ncols(),
        });
    }
    if want_u {
        u.fill(0.0);
        for i in 0..k {
            u[(i, i)] = 1.0;
        }
    }
    if want_vt {
        vt.fill(0.0);
        for i in 0..k {
            vt[(i, i)] = 1.0;
        }
    }
    if k <= DC_LEAF {
        return bidiag_svd_qr(d, e, u, vt);
    }

    let mut l_end = 0_usize;
    while l_end < k {
        let l = l_end;
        let mut hi = l;
        while hi + 1 < k && e[hi] != 0.0 {
            hi += 1;
        }
        let b_len = hi - l + 1;

        if b_len == 1 {
            if d[l] < 0.0 {
                d[l] = -d[l];
                if want_u && u.nrows() > 0 {
                    negate_col(u.reborrow_mut(), l);
                } else if want_vt && vt.ncols() > 0 {
                    negate_row(vt.reborrow_mut(), l);
                }
            } else if d[l] == 0.0 {
                d[l] = 0.0;
            }
            l_end = l + 1;
            continue;
        }

        if b_len <= DC_LEAF {
            let u_sub = if want_u {
                u.reborrow_mut().submatrix_mut(l, l, b_len, b_len)?
            } else {
                MatMut::from_col_major_slice_mut(&mut [], 0, 0)?
            };
            let vt_sub = if want_vt {
                vt.reborrow_mut().submatrix_mut(l, l, b_len, b_len)?
            } else {
                MatMut::from_col_major_slice_mut(&mut [], 0, 0)?
            };
            bidiag_svd_qr(&mut d[l..=hi], &mut e[l..hi], u_sub, vt_sub)?;
            l_end = hi + 1;
            continue;
        }

        // Local exact power-of-two equilibration of isolated unreduced bidiagonal block `l..=hi`.
        let mut bnorm = 0.0_f64;
        let mut min_exp = i32::MAX;
        let mut max_exp = i32::MIN;
        for &dv in &d[l..=hi] {
            let av = dv.abs();
            if av > 0.0 {
                bnorm = bnorm.max(av);
                let ex = ilog2_floor_pos(av);
                min_exp = min_exp.min(ex);
                max_exp = max_exp.max(ex);
            }
        }
        for &ev in &e[l..hi] {
            let av = ev.abs();
            if av > 0.0 {
                bnorm = bnorm.max(av);
                let ex = ilog2_floor_pos(av);
                min_exp = min_exp.min(ex);
                max_exp = max_exp.max(ex);
            }
        }
        if bnorm == 0.0 {
            for ev in &mut e[l..hi] {
                *ev = 0.0;
            }
            l_end = hi + 1;
            continue;
        }

        let blk_shift = centered_spectrum_shift(min_exp, max_exp);
        if blk_shift != 0 {
            for dv in &mut d[l..=hi] {
                *dv = scale_by_pow2_exp(*dv, blk_shift);
            }
            for ev in &mut e[l..hi] {
                *ev = scale_by_pow2_exp(*ev, blk_shift);
            }
        }

        if want_u && want_vt {
            bidiag_svd_dc_rec(
                &mut d[l..=hi],
                &mut e[l..hi],
                u.reborrow_mut().submatrix_mut(l, l, b_len, b_len)?,
                vt.reborrow_mut().submatrix_mut(l, l, b_len, b_len)?,
                par,
                ws,
            )?;
        } else {
            let mut u_blk = Mat::<f64>::try_zeros(b_len, b_len)?;
            let mut vt_blk = Mat::<f64>::try_zeros_row_major(b_len, b_len)?;
            bidiag_svd_dc_rec(
                &mut d[l..=hi],
                &mut e[l..hi],
                u_blk.as_mut(),
                vt_blk.as_mut(),
                par,
                ws,
            )?;
            if want_u {
                u.reborrow_mut()
                    .submatrix_mut(l, l, b_len, b_len)?
                    .copy_from(u_blk.as_ref())?;
            }
            if want_vt {
                vt.reborrow_mut()
                    .submatrix_mut(l, l, b_len, b_len)?
                    .copy_from(vt_blk.as_ref())?;
            }
        }
        if blk_shift != 0 {
            for dv in &mut d[l..=hi] {
                let unscaled = scale_by_pow2_exp(*dv, -blk_shift);
                if !unscaled.is_finite() {
                    return Err(Error::NumericalInstability {
                        detail: "bidiag_svd_dc singular value overflowed during block unscaling"
                            .to_owned(),
                    });
                }
                *dv = unscaled;
            }
        }

        l_end = hi + 1;
    }

    sort_svd_descending_in_place(d, u, vt);
    Ok(())
}

#[cfg(test)]
mod tests {
    use linearspan_blas::gemm;
    use linearspan_core::{Error, Mat, MatMut, MatRef, Par, Workspace, frobenius_norm};

    use super::bidiag_svd_dc;
    use crate::ThinSvd;
    use crate::svd::bidiag_svd_qr;

    #[test]
    fn graded_recursive_leaves_preserve_tiny_singular_values() {
        // All entries are O(1), but the smallest singular value decays as
        // 8^-n. A normwise residual cannot distinguish its loss from rounding.
        let mut ws = Workspace::new();
        for n in 9..=32 {
            let mut d = vec![0.125; n];
            let mut e = vec![1.0; n - 1];
            let mut u = Mat::zeros(n, n);
            let mut vt = Mat::zeros(n, n);
            super::bidiag_svd_dc_rec(&mut d, &mut e, u.as_mut(), vt.as_mut(), Par::Seq, &mut ws)
                .unwrap();
            // |det B| = product(sigma_i) exactly for this triangular B.
            let ratio = d.iter().product::<f64>() / 0.125_f64.powi(n as i32);
            assert!((ratio - 1.0).abs() < 1e-12, "n={n}, det ratio={ratio}");
        }
    }

    fn verify_dc_bidiag_against_qr(d_orig: &[f64], e_orig: &[f64], tol: f64) {
        let k = d_orig.len();
        let mut d_dc = d_orig.to_vec();
        let mut e_dc = e_orig.to_vec();
        let mut u_dc = Mat::from_fn(k, k, |i, j| if i == j { 1.0 } else { 0.0 });
        let mut vt_dc = Mat::from_fn(k, k, |i, j| if i == j { 1.0 } else { 0.0 });
        let mut ws = Workspace::new();
        bidiag_svd_dc(
            &mut d_dc,
            &mut e_dc,
            u_dc.as_mut(),
            vt_dc.as_mut(),
            Par::Seq,
            &mut ws,
        )
        .unwrap();

        let mut d_qr = d_orig.to_vec();
        let mut e_qr = e_orig.to_vec();
        let mut u_qr = Mat::from_fn(k, k, |i, j| if i == j { 1.0 } else { 0.0 });
        let mut vt_qr = Mat::from_fn(k, k, |i, j| if i == j { 1.0 } else { 0.0 });
        bidiag_svd_qr(&mut d_qr, &mut e_qr, u_qr.as_mut(), vt_qr.as_mut()).unwrap();

        for idx in 0..k {
            assert!(d_dc[idx] >= 0.0 && d_dc[idx].is_finite());
            if idx + 1 < k {
                assert!(
                    d_dc[idx] >= d_dc[idx + 1],
                    "k={k}: non-descending sv at {idx}: {} < {}",
                    d_dc[idx],
                    d_dc[idx + 1]
                );
            }
        }

        let utu = gemm(u_dc.as_ref().transpose(), u_dc.as_ref(), Par::Seq).unwrap();
        let vtv = gemm(vt_dc.as_ref(), vt_dc.as_ref().transpose(), Par::Seq).unwrap();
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
            "k={k}: ||U^T U - I||_F = {u_err:.3e} > {tol:.3e}"
        );
        assert!(
            v_err <= tol,
            "k={k}: ||V^T V - I||_F = {v_err:.3e} > {tol:.3e}"
        );

        let b_mat = Mat::from_fn(k, k, |i, j| {
            if i == j {
                d_orig[i]
            } else if i + 1 == j {
                e_orig[i]
            } else {
                0.0
            }
        });
        let b_norm = frobenius_norm(b_mat.as_ref()).unwrap();
        if b_norm > 0.0 {
            let u_sig = Mat::from_fn(k, k, |i, j| u_dc[(i, j)] * d_dc[j]);
            let recon = gemm(u_sig.as_ref(), vt_dc.as_ref(), Par::Seq).unwrap();
            let rel_err =
                frobenius_norm(Mat::from_fn(k, k, |i, j| b_mat[(i, j)] - recon[(i, j)]).as_ref())
                    .unwrap()
                    / b_norm;
            assert!(
                rel_err <= tol,
                "k={k}: ||B - U S V^T||_F / ||B||_F = {rel_err:.3e} > {tol:.3e}"
            );

            let spec_tol = 1e-12 * b_norm;
            for idx in 0..k {
                let diff = (d_dc[idx] - d_qr[idx]).abs();
                assert!(
                    diff <= spec_tol,
                    "k={k}, idx={idx}: dc={} vs qr={} (diff={diff:.3e})",
                    d_dc[idx],
                    d_qr[idx]
                );
            }
        }
    }

    fn verify_full_thin_svd_vs_qr(a: MatRef<'_, f64>, tol: f64) {
        let m = a.nrows();
        let n = a.ncols();
        let k = m.min(n);
        let svd = ThinSvd::factor_thin_with_par(a, Par::Seq).unwrap();

        let s = svd.singular_values();
        for idx in 0..k {
            assert!(s[idx] >= 0.0 && s[idx].is_finite());
            if idx + 1 < k {
                assert!(s[idx] >= s[idx + 1]);
            }
        }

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
        assert!(u_err <= tol, "{m}x{n}: ||U^T U - I||_F = {u_err:.3e}");
        assert!(v_err <= tol, "{m}x{n}: ||V^T V - I||_F = {v_err:.3e}");

        let a_norm = frobenius_norm(a).unwrap();
        if a_norm > 0.0 {
            let us = Mat::from_fn(m, k, |i, j| u[(i, j)] * s[j]);
            let recon = gemm(us.as_ref(), v.transpose(), Par::Seq).unwrap();
            let rel_err =
                frobenius_norm(Mat::from_fn(m, n, |i, j| a[(i, j)] - recon[(i, j)]).as_ref())
                    .unwrap()
                    / a_norm;
            assert!(
                rel_err <= tol,
                "{m}x{n}: ||A - U S V^T||_F / ||A||_F = {rel_err:.3e}"
            );

            // Differential oracle against Wave-1 bidiagonalization + `bidiag_svd_qr` (when `m == n`).
            if m == n {
                let mut work = a.to_owned_mat();
                let mut d_qr = vec![0.0; n];
                let mut e_qr = vec![0.0; n - 1];
                let mut tu = vec![0.0; n];
                let mut tv = vec![0.0; n - 2];
                let mut ws = Workspace::new();
                crate::svd::bidiag::bidiag_reduce_in_place(
                    work.as_mut(),
                    &mut d_qr,
                    &mut e_qr,
                    &mut tu,
                    &mut tv,
                    Par::Seq,
                    &mut ws,
                )
                .unwrap();
                let empty_u = MatMut::from_col_major_slice_mut(&mut [], 0, 0).unwrap();
                let empty_vt = MatMut::from_col_major_slice_mut(&mut [], 0, 0).unwrap();
                bidiag_svd_qr(&mut d_qr, &mut e_qr, empty_u, empty_vt).unwrap();

                let spec_tol = 1e-12 * a_norm;
                for idx in 0..k {
                    let diff = (s[idx] - d_qr[idx]).abs();
                    assert!(
                        diff <= spec_tol,
                        "n={n}, idx={idx}: ThinSvd dc={} vs qr={} (diff={diff:.3e})",
                        s[idx],
                        d_qr[idx]
                    );
                }
            }
        }
    }

    #[test]
    fn bidiag_svd_dc_matches_qr_across_n128_n160_n224_and_rectangular_shapes() {
        for &n in &[128_usize, 160, 224] {
            let a = Mat::from_fn(n, n, |i, j| {
                ((i as f64 + 1.0) * 0.31 + (j as f64 + 1.0) * 0.57).sin()
                    + 0.4 * (((i * 7 + j * 11 + 3) % 43) as f64 - 21.0) * 0.05
                    + if i == j { 0.75 } else { 0.0 }
            });
            verify_full_thin_svd_vs_qr(a.as_ref(), 1e-13);

            // Clement-style bidiagonal matrix at `n`.
            let d_bd: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.13).cos()).collect();
            let e_bd: Vec<f64> = (0..(n - 1))
                .map(|i| (((i + 1) * (n - 1 - i)) as f64).sqrt() * 0.02)
                .collect();
            verify_dc_bidiag_against_qr(&d_bd, &e_bd, 1e-13);
        }

        // Moderate rectangular (`170 x 132` and `132 x 170`, ratio < 1.6 -> direct bidiag + D&C)
        // and tall/wide (`260 x 134` and `134 x 260`, ratio >= 1.6 -> QR pre-reduction + D&C!).
        for &(m, n) in &[(170_usize, 132_usize), (260, 134)] {
            let tall = Mat::from_fn(m, n, |i, j| {
                ((i as f64 + 0.5) * 0.19 - (j as f64) * 0.43).sin()
                    + 0.35 * ((i * (j + 1) + 5) as f64 * 0.09).cos()
            });
            let wide = tall.as_ref().transpose().to_owned_mat();
            let svd_t = ThinSvd::factor_thin_with_par(tall.as_ref(), Par::Seq).unwrap();
            let svd_w = ThinSvd::factor_thin_with_par(wide.as_ref(), Par::Seq).unwrap();
            verify_full_thin_svd_vs_qr(tall.as_ref(), 1e-13);
            verify_full_thin_svd_vs_qr(wide.as_ref(), 1e-13);
            let norm = frobenius_norm(tall.as_ref()).unwrap();
            for idx in 0..n {
                assert!(
                    (svd_t.singular_values()[idx] - svd_w.singular_values()[idx]).abs()
                        <= 1e-12 * norm
                );
            }
        }
    }

    #[test]
    fn bidiag_svd_dc_preserves_orthogonality_on_wilkinson_repeated_and_clustered_spectra() {
        // 1. Wilkinson-like nearly-degenerate bidiagonal matrix at `n = 129, 161`.
        for &n in &[129_usize, 161] {
            let mid = (n / 2) as f64;
            let d_w: Vec<f64> = (0..n).map(|i| (mid - i as f64).abs() + 0.5).collect();
            let e_w = vec![1.0_f64; n - 1];
            verify_dc_bidiag_against_qr(&d_w, &e_w, 1e-13);
        }

        // 2. 10x repeated singular values (including exact 0.0) rotated by distinct left and right
        //    dense Householder transforms (`140 x 140`).
        let n_rep = 140_usize;
        let levels = [
            25.0_f64, 18.0, 12.5, 9.0, 6.0, 4.0, 2.5, 1.5, 1.0, 0.5, 0.25, 0.1, 0.01, 0.0,
        ];
        let mut s_rep = Vec::with_capacity(n_rep);
        for &lv in &levels {
            for _ in 0..10 {
                s_rep.push(lv);
            }
        }
        let u_v: Vec<f64> = (0..n_rep).map(|i| ((i + 1) as f64 * 0.37).sin()).collect();
        let v_v: Vec<f64> = (0..n_rep).map(|i| ((i + 2) as f64 * 0.61).cos()).collect();
        let un2: f64 = u_v.iter().map(|x| x * x).sum();
        let vn2: f64 = v_v.iter().map(|x| x * x).sum();
        let qu = Mat::from_fn(n_rep, n_rep, |i, j| {
            (if i == j { 1.0 } else { 0.0 }) - 2.0 * u_v[i] * u_v[j] / un2
        });
        let qv = Mat::from_fn(n_rep, n_rep, |i, j| {
            (if i == j { 1.0 } else { 0.0 }) - 2.0 * v_v[i] * v_v[j] / vn2
        });
        let qu_s = Mat::from_fn(n_rep, n_rep, |i, j| qu[(i, j)] * s_rep[j]);
        let a_rep = gemm(qu_s.as_ref(), qv.as_ref().transpose(), Par::Seq).unwrap();
        verify_full_thin_svd_vs_qr(a_rep.as_ref(), 1e-13);

        // 3. Tight `1e-12` and `1e-14` singular-value clusters (`136 x 136`).
        let n_cl = 136_usize;
        let mut s_cl = Vec::with_capacity(n_cl);
        for g in 0..17 {
            let base = 20.0 - (g as f64) * 1.1;
            for off in 0..4 {
                s_cl.push(base - (off as f64) * 1.0e-12);
            }
            for off in 0..4 {
                s_cl.push(base - 0.4 - (off as f64) * 1.0e-14);
            }
        }
        let uc: Vec<f64> = (0..n_cl).map(|i| ((i + 1) as f64 * 0.49).cos()).collect();
        let vc: Vec<f64> = (0..n_cl).map(|i| ((i + 4) as f64 * 0.73).sin()).collect();
        let ucn: f64 = uc.iter().map(|x| x * x).sum();
        let vcn: f64 = vc.iter().map(|x| x * x).sum();
        let qu_c = Mat::from_fn(n_cl, n_cl, |i, j| {
            (if i == j { 1.0 } else { 0.0 }) - 2.0 * uc[i] * uc[j] / ucn
        });
        let qv_c = Mat::from_fn(n_cl, n_cl, |i, j| {
            (if i == j { 1.0 } else { 0.0 }) - 2.0 * vc[i] * vc[j] / vcn
        });
        let qu_cs = Mat::from_fn(n_cl, n_cl, |i, j| qu_c[(i, j)] * s_cl[j]);
        let a_cl = gemm(qu_cs.as_ref(), qv_c.as_ref().transpose(), Par::Seq).unwrap();
        verify_full_thin_svd_vs_qr(a_cl.as_ref(), 1e-13);
    }

    #[test]
    fn bidiag_svd_dc_covers_deflation_stress_extreme_scales_determinism_and_validation() {
        let n = 136_usize;

        // 1. Zero off-diagonals (`e = 0`) with negative, zero, and positive diagonals.
        let d_diag: Vec<f64> = (0..n)
            .map(|i| (((i * 17 + 5) % 23) as f64 - 11.0) * 0.9)
            .collect();
        verify_dc_bidiag_against_qr(&d_diag, &vec![0.0_f64; n - 1], 1e-14);

        // 2. All-zero diagonals (`d = 0, e = 1` -> stresses `alpha = 0`, `z_0 = 0` exact zero-mode
        //    nullvector `u_0`, and tiny-`d_i` deflation across every merge level!).
        verify_dc_bidiag_against_qr(&vec![0.0_f64; n], &vec![1.0_f64; n - 1], 1e-13);

        // 3. Zero middle row (`d[n/2] = 0`, `e[n/2] = 0`) inside otherwise dense bidiagonal.
        let mut d_mid0 = vec![2.0_f64; n];
        let mut e_mid0 = vec![1.0_f64; n - 1];
        d_mid0[n / 2] = 0.0;
        e_mid0[n / 2] = 0.0;
        verify_dc_bidiag_against_qr(&d_mid0, &e_mid0, 1e-13);

        // 4. Identity, zero matrix, and rank-deficient (`140 x 132` of rank 24).
        let id = Mat::from_fn(n, n, |i, j| if i == j { 1.0 } else { 0.0 });
        let svd_id = ThinSvd::factor_thin(id.as_ref()).unwrap();
        assert!(
            svd_id
                .singular_values()
                .iter()
                .all(|&v| (v - 1.0).abs() <= 1e-14)
        );
        verify_full_thin_svd_vs_qr(id.as_ref(), 1e-14);

        let z_mat = Mat::<f64>::zeros(n, n);
        let svd_z = ThinSvd::factor_thin(z_mat.as_ref()).unwrap();
        assert_eq!(svd_z.singular_values(), &vec![0.0; n]);
        verify_full_thin_svd_vs_qr(z_mat.as_ref(), 1e-14);

        let lhs_rk = Mat::from_fn(140, 24, |i, j| {
            let base = if i == j { 3.0 } else { 0.0 };
            base + (((i + 1) * (j + 2) + (i % 7) * (j % 5)) as f64 * 0.37).sin()
        });
        let rhs_rk = Mat::from_fn(24, 132, |i, j| {
            let base = if i == j { 3.0 } else { 0.0 };
            base + (((i + 2) * (j + 1) + (i % 5) * (j % 11)) as f64 * 0.29).cos()
        });
        let a_rk24 = gemm(lhs_rk.as_ref(), rhs_rk.as_ref(), Par::Seq).unwrap();
        let svd_rk24 = ThinSvd::factor_thin(a_rk24.as_ref()).unwrap();
        assert_eq!(svd_rk24.rank(Some(1e-10)).unwrap(), 24);
        verify_full_thin_svd_vs_qr(a_rk24.as_ref(), 1e-13);

        // 5. Extreme scales (`1e-300`, `1e300`, `1e308` bounded bidiagonal, subnormal `f64::from_bits(1)`,
        //    and 600-decade multi-scale block-diagonal) at `n = 132`.
        let n_sc = 132_usize;
        let base_b = Mat::from_fn(n_sc, n_sc, |i, j| {
            if i == j {
                0.45 * (1.0 + (i % 5) as f64 * 0.04)
            } else if i + 1 == j {
                0.2
            } else {
                0.0
            }
        });
        let svd_base = ThinSvd::factor_thin_with_par(base_b.as_ref(), Par::Seq).unwrap();
        for &scale in &[1e-300_f64, 1e300, 1e308] {
            let scaled = Mat::from_fn(n_sc, n_sc, |i, j| base_b[(i, j)] * scale);
            let svd_s = ThinSvd::factor_thin_with_par(scaled.as_ref(), Par::Seq).unwrap();
            let u = svd_s.u();
            let v = svd_s.v();
            let utu = gemm(u.transpose(), u, Par::Seq).unwrap();
            let vtv = gemm(v.transpose(), v, Par::Seq).unwrap();
            let u_err = frobenius_norm(
                Mat::from_fn(n_sc, n_sc, |i, j| {
                    utu[(i, j)] - if i == j { 1.0 } else { 0.0 }
                })
                .as_ref(),
            )
            .unwrap();
            let v_err = frobenius_norm(
                Mat::from_fn(n_sc, n_sc, |i, j| {
                    vtv[(i, j)] - if i == j { 1.0 } else { 0.0 }
                })
                .as_ref(),
            )
            .unwrap();
            assert!(u_err <= 1e-13 && v_err <= 1e-13);
            for idx in 0..n_sc {
                let exp_sv = svd_base.singular_values()[idx] * scale;
                let rel = (svd_s.singular_values()[idx] - exp_sv).abs() / exp_sv;
                assert!(rel <= 1e-12, "scale={scale:e}, idx={idx}: rel={rel:.3e}");
            }
        }

        // Subnormal `f64::from_bits(1)` (`2^-1074`) 128x128 anti-diagonal permutation matrix.
        let min_sub = f64::from_bits(1);
        let a_sub = Mat::from_fn(128, 128, |i, j| if i + j == 127 { min_sub } else { 0.0 });
        let svd_sub = ThinSvd::factor_thin_with_par(a_sub.as_ref(), Par::Seq).unwrap();
        assert!(svd_sub.singular_values().iter().all(|&sv| sv == min_sub));

        // 600-decade multi-scale block-diagonal (`66` modes at `1e300` + `66` modes at `1e-300`).
        let a_multi = Mat::from_fn(132, 132, |i, j| {
            if i < 66 && j < 66 {
                base_b[(i, j)] * 1e300
            } else if i >= 66 && j >= 66 {
                base_b[(i, j)] * 1e-300
            } else {
                0.0
            }
        });
        let svd_multi = ThinSvd::factor_thin_with_par(a_multi.as_ref(), Par::Seq).unwrap();
        assert_eq!(svd_multi.rank(Some(0.0)).unwrap(), 132);
        assert!(svd_multi.singular_values()[0] > 1e299);
        assert!(
            svd_multi.singular_values()[131] > 1e-301 && svd_multi.singular_values()[131] < 1e-299
        );

        // True singular-value overflow at `128 x 128` fails closed with `Error::NumericalInstability`.
        let over = Mat::from_fn(128, 128, |_, _| 1.0e308);
        assert!(matches!(
            ThinSvd::factor_thin(over.as_ref()),
            Err(Error::NumericalInstability { .. })
        ));

        // Graded unreduced bidiagonal (`n = 130`, `d_i = 10^{-i}`, `e_i = 0.25 * 10^{-i}`):
        // verifies checking `|z_i| <= tol` before `d_i <= tol` + keeping exact unscaled `d_orig`
        // preserves even the `1e-129` singular value inside a single unreduced D&C tree!
        let d_grad: Vec<f64> = (0..130_i32).map(|i| 10.0_f64.powi(-i)).collect();
        let e_grad: Vec<f64> = (0..129_i32).map(|i| 0.25 * 10.0_f64.powi(-i)).collect();
        verify_dc_bidiag_against_qr(&d_grad, &e_grad, 1e-13);
        let mut d_g_dc = d_grad;
        let mut e_g_dc = e_grad;
        let mut ws_g = Workspace::new();
        bidiag_svd_dc(
            &mut d_g_dc,
            &mut e_g_dc,
            MatMut::from_col_major_slice_mut(&mut [], 0, 0).unwrap(),
            MatMut::from_col_major_slice_mut(&mut [], 0, 0).unwrap(),
            Par::Seq,
            &mut ws_g,
        )
        .unwrap();
        assert!(
            d_g_dc[129] > 1e-130 && d_g_dc[129] < 1e-128,
            "smallest graded singular value lost: {:e}",
            d_g_dc[129]
        );

        // 6. Strict 0-ULP (`to_bits()`) determinism across `Par::Seq`, `Par::Auto`, and `Par::Threads(4)`
        //    at `160 x 160` and tall `280 x 160`.
        for &(m_d, n_d) in &[(160_usize, 160_usize), (280, 160)] {
            let a_det = Mat::from_fn(m_d, n_d, |i, j| {
                ((i as f64 + 1.0) * 0.27 + (j as f64 + 1.0) * 0.41).sin()
                    + 0.3 * (((i + 1) * (j + 2)) as f64 * 0.05).cos()
            });
            let s_seq = ThinSvd::factor_thin_with_par(a_det.as_ref(), Par::Seq).unwrap();
            let s_auto = ThinSvd::factor_thin_with_par(a_det.as_ref(), Par::Auto).unwrap();
            let s_t4 = ThinSvd::factor_thin_with_par(a_det.as_ref(), Par::Threads(4)).unwrap();

            for c in 0..n_d {
                assert_eq!(
                    s_seq.singular_values()[c].to_bits(),
                    s_auto.singular_values()[c].to_bits()
                );
                assert_eq!(
                    s_seq.singular_values()[c].to_bits(),
                    s_t4.singular_values()[c].to_bits()
                );
                for r in 0..m_d {
                    assert_eq!(s_seq.u()[(r, c)].to_bits(), s_auto.u()[(r, c)].to_bits());
                    assert_eq!(s_seq.u()[(r, c)].to_bits(), s_t4.u()[(r, c)].to_bits());
                }
                for r in 0..n_d {
                    assert_eq!(s_seq.v()[(r, c)].to_bits(), s_auto.v()[(r, c)].to_bits());
                    assert_eq!(s_seq.v()[(r, c)].to_bits(), s_t4.v()[(r, c)].to_bits());
                }
            }
        }

        // 7. Validation & singular-values-only `0 x 0` view coverage on `bidiag_svd_dc`.
        let mut ws = Workspace::new();
        assert!(
            bidiag_svd_dc(
                &mut [],
                &mut [],
                MatMut::from_col_major_slice_mut(&mut [], 0, 0).unwrap(),
                MatMut::from_col_major_slice_mut(&mut [], 0, 0).unwrap(),
                Par::Seq,
                &mut ws,
            )
            .is_ok()
        );

        let mut d_only: Vec<f64> = (0..70).map(|i| 1.0 + (i as f64) * 0.2).collect();
        let mut e_only = vec![0.35_f64; 69];
        let mut d_only_qr = d_only.clone();
        let mut e_only_qr = e_only.clone();
        bidiag_svd_dc(
            &mut d_only,
            &mut e_only,
            MatMut::from_col_major_slice_mut(&mut [], 0, 0).unwrap(),
            MatMut::from_col_major_slice_mut(&mut [], 0, 0).unwrap(),
            Par::Seq,
            &mut ws,
        )
        .unwrap();
        bidiag_svd_qr(
            &mut d_only_qr,
            &mut e_only_qr,
            MatMut::from_col_major_slice_mut(&mut [], 0, 0).unwrap(),
            MatMut::from_col_major_slice_mut(&mut [], 0, 0).unwrap(),
        )
        .unwrap();
        for idx in 0..70 {
            assert!((d_only[idx] - d_only_qr[idx]).abs() <= 1e-12);
        }

        let mut d_bad = [1.0, 2.0];
        let mut e_bad = [1.0, 2.0];
        assert!(matches!(
            bidiag_svd_dc(
                &mut d_bad,
                &mut e_bad,
                MatMut::from_col_major_slice_mut(&mut [], 0, 0).unwrap(),
                MatMut::from_col_major_slice_mut(&mut [], 0, 0).unwrap(),
                Par::Seq,
                &mut ws,
            ),
            Err(Error::DimensionMismatch { .. })
        ));
        let mut d_nan = [1.0, f64::INFINITY];
        let mut e_ok = [0.5];
        assert!(matches!(
            bidiag_svd_dc(
                &mut d_nan,
                &mut e_ok,
                MatMut::from_col_major_slice_mut(&mut [], 0, 0).unwrap(),
                MatMut::from_col_major_slice_mut(&mut [], 0, 0).unwrap(),
                Par::Seq,
                &mut ws,
            ),
            Err(Error::NonFiniteInput { .. })
        ));
    }
}
