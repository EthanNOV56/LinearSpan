//! Shifted secular equation and Gu–Eisenstat weight reconstruction.
use crate::scale_by_pow2_exp;
use crate::spectral::MIN_SECULAR_COLS;
use linearspan_core::{Error, Par, Result, l2_norm};

/// Maximum safeguarded rational secular iterations per singular value before failing closed.
const MAX_SECULAR_ITERS: usize = 120;

/// Binary-exponent renormalization bounds (`2^-256` / `2^256`) keeping Gu–Eisenstat product
/// mantissas clear of IEEE-754 overflow and gradual underflow.
const PROD_RENORM_LO: f64 = crate::pow2_f64(-256);
const PROD_RENORM_HI: f64 = crate::pow2_f64(256);

/// Shifted secular singular-value root $\hat{\sigma}_j = \delta_{\text{origin\_idx}} + \tau_j > 0$
/// preserving full 53-bit relative accuracy on $(\hat{\sigma}_j - \delta_i)(\hat{\sigma}_j + \delta_i)$.
#[derive(Debug, Clone, Copy)]
pub(super) struct SvdSecularRoot {
    origin_idx: usize,
    tau: f64,
    pub(super) sigma: f64,
}

impl SvdSecularRoot {
    /// Evaluate $\hat{\sigma}_j^2 - \delta_i^2 = (\hat{\sigma}_j - \delta_i)(\hat{\sigma}_j + \delta_i)$
    /// without squaring or catastrophic cancellation.
    #[inline]
    pub(super) fn diff_sq_from_pole(self, poles: &[f64], i: usize) -> f64 {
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
    let mid = j + 1;
    let (psi, dpsi) = crate::spectral::secular_terms(
        &shifted_poles[..mid],
        &w[..mid],
        tau,
        Some((&poles[..mid], sigma)),
    );
    let (phi, dphi) = crate::spectral::secular_terms(
        &shifted_poles[mid..],
        &w[mid..],
        tau,
        Some((&poles[mid..], sigma)),
    );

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
        tau_lo.sqrt() * tau_hi.sqrt()
    } else if tau_hi < 0.0 && tau_lo < 64.0 * tau_hi {
        -(tau_lo.abs().sqrt() * tau_hi.abs().sqrt())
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
        if f_mid.is_finite() && f_mid.abs() <= err_mid {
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
        if f_mid.is_finite() && f_mid.abs() <= err_mid {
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

        if !f.is_finite() {
            return Err(Error::NumericalInstability {
                detail: format!(
                    "SVD secular evaluation became non-finite at j={j}/{m}, tau={tau:.3e}"
                ),
            });
        }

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

/// Recompute the Gu–Eisenstat (1995) Löwner vector $\hat{z} \in \mathbb{R}^m$ for
/// $1 + \sum_{i=0}^{m-1} \frac{\hat{z}_i^2}{\delta_i^2 - \hat{\sigma}_j^2} = 0$:
///
/// $$\hat{z}_i = \operatorname{copysign}\!\left(
/// \sqrt{ (\hat{\sigma}_{m-1}^2 - \delta_i^2)
///        \prod_{r=0}^{i-1} \frac{\delta_i^2 - \hat{\sigma}_r^2}{\delta_i^2 - \delta_r^2}
///        \prod_{r=i}^{m-2} \frac{\hat{\sigma}_r^2 - \delta_i^2}{\delta_{r+1}^2 - \delta_i^2} },\; z_i
/// \right)$$
///
/// evaluating every difference of squares in factored $(a - b)(a + b)$ shifted form with an
/// integer exponent accumulator. For factors close to one, carry the subtraction residual\n/// through the product. The weight and the individual ratios are still rounded.
fn reconstruct_gu_eisenstat_svd_z(
    poles: &[f64],
    orig_z: &[f64],
    roots: &[SvdSecularRoot],
    z_hat: &mut [f64],
    par: Par,
) -> Result<()> {
    let m = poles.len();
    crate::spectral::parallel_segments(par, z_hat, MIN_SECULAR_COLS, |start, values| {
        for (local, slot) in values.iter_mut().enumerate() {
            let i = start + local;
            let di = poles[i];
            let mut mant = roots[m - 1].diff_sq_from_pole(poles, i);
            let mut exp_acc = 0_i64;

            let mut correction = 0.0;
            // The paired ratio is 1 - gap / den. Use that form only if the
            // increment is small, so a ratio near zero is never computed by
            // subtracting near equals. Otherwise keep the shifted numerator.
            let mut update = |gap: f64, den: f64, num: f64| {
                if gap >= 0.0 && gap < 0.5 * den {
                    let x = gap / den;
                    let delta = mant * x;
                    let next = mant - delta;
                    // next >= mant/2. Sterbenz's lemma gives mant-next
                    // exactly. Carry the subtraction residual to the next term.
                    correction = (correction - correction * x) + ((mant - next) - delta);
                    mant = next;
                } else {
                    let ratio = num / den;
                    mant *= ratio;
                    correction *= ratio;
                }
                if mant > 0.0 && mant < PROD_RENORM_LO {
                    mant = scale_by_pow2_exp(mant, 256);
                    correction = scale_by_pow2_exp(correction, 256);
                    exp_acc -= 256;
                } else if mant > PROD_RENORM_HI {
                    mant = scale_by_pow2_exp(mant, -256);
                    correction = scale_by_pow2_exp(correction, -256);
                    exp_acc += 256;
                }
            };
            for (r, &root) in roots.iter().enumerate().take(i) {
                // d_r <= sigma_r <= d_i, so den - num = sigma_r^2 - d_r^2.
                let den = (di - poles[r]) * (di + poles[r]);
                update(
                    root.diff_sq_from_pole(poles, r),
                    den,
                    -root.diff_sq_from_pole(poles, i),
                );
            }
            for r in i..(m - 1) {
                // d_i <= sigma_r <= d_{r+1}. The complementary gap reverses sign.
                let den = (poles[r + 1] - di) * (poles[r + 1] + di);
                update(
                    -roots[r].diff_sq_from_pole(poles, r + 1),
                    den,
                    roots[r].diff_sq_from_pole(poles, i),
                );
            }
            mant += correction;

            let mag = if mant == 0.0 {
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
            if !mag.is_finite() || (mag == 0.0 && mant != 0.0) {
                return Err(Error::NumericalInstability {
                    detail: "bidiag_svd_dc could not represent a reconstructed weight".to_owned(),
                });
            }
            *slot = mag.copysign(orig_z[i]);
        }
        Ok(())
    })
}

/// Solve all secular roots on `poles` (`len == m >= 1`) with raw weights `z_sec` (`len == m`) and
/// reconstruct Gu–Eisenstat weights `z_hat` (`len == m`).
pub(super) fn solve_and_reconstruct_svd_secular(
    poles: &[f64],
    z_sec: &[f64],
    roots_out: &mut Vec<SvdSecularRoot>,
    par: Par,
    z_hat_out: &mut [f64],
    shifted_storage: &mut [f64],
    w: &mut Vec<f64>,
) -> Result<()> {
    let m = poles.len();
    let z_norm = l2_norm(z_sec);
    if z_norm == 0.0 || !z_norm.is_finite() {
        return Err(Error::NumericalInstability {
            detail: "bidiag_svd_dc secular weight vector norm underflowed".to_owned(),
        });
    }
    w.clear();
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
        MIN_SECULAR_COLS,
        m,
        roots_out,
        &mut [],
        shifted_storage,
        |start, slice, _, scratch| {
            let shifted_poles = &mut scratch[..m];
            for (local, slot) in slice.iter_mut().enumerate() {
                *slot = solve_secular_dlasd4(poles, w, z_norm, start + local, shifted_poles)?;
            }
            Ok(())
        },
    )?;
    reconstruct_gu_eisenstat_svd_z(poles, z_sec, roots_out, z_hat_out, par)
}

#[cfg(test)]
mod tests {
    use super::{
        SvdSecularRoot, reconstruct_gu_eisenstat_svd_z, safeguarded_bisect, solve_secular_dlasd4,
    };
    use crate::pow2_f64;
    use linearspan_core::{Error, Par};

    fn shifted(poles: &[f64], origin_idx: usize, tau: f64) -> SvdSecularRoot {
        SvdSecularRoot {
            origin_idx,
            tau,
            sigma: poles[origin_idx] + tau,
        }
    }

    #[test]
    fn adjacent_poles_keep_sub_ulp_offsets_and_signed_zeros() {
        for exp in [-240, 0, 240] {
            let scale = pow2_f64(exp);
            let poles = [scale, scale * (1.0 + f64::EPSILON)];
            let width = scale * f64::EPSILON;
            for origin in 0..2 {
                for fraction in [0.0, pow2_f64(-60), 0.25, 0.5] {
                    let tau = if origin == 0 {
                        width * fraction
                    } else {
                        -width * fraction
                    };
                    let roots = [
                        shifted(&poles, origin, tau),
                        shifted(&poles, 1, 0.5 * scale),
                    ];
                    let mut z = [0.0; 2];
                    reconstruct_gu_eisenstat_svd_z(&poles, &[1.0, -1.0], &roots, &mut z, Par::Seq)
                        .unwrap();
                    // In units of scale, d = (1, 1+eps), sigma_outer = 1.5+eps.
                    // Compute the small factors from the exact fractions of the gap.
                    let [left, right] = if origin == 0 {
                        [fraction, 1.0 - fraction]
                    } else {
                        [1.0 - fraction, fraction]
                    };
                    let eps = f64::EPSILON;
                    let r0 = (0.5 + eps) * (2.5 + eps) * left * (2.0 + left * eps) / (2.0 + eps);
                    let r1 =
                        0.5 * (2.5 + 2.0 * eps) * right * (2.0 + (1.0 + left) * eps) / (2.0 + eps);
                    for (got, want) in z.into_iter().zip([r0.sqrt(), -r1.sqrt()]) {
                        if want == 0.0 {
                            assert_eq!(got.to_bits(), want.to_bits());
                        } else {
                            assert!((got / scale / want - 1.0).abs() <= 4.0 * eps);
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn two_tiny_ratios_keep_a_representable_signed_weight() {
        let poles = [0.0, 1.0, 2.0];
        let t = pow2_f64(-550);
        let roots = [
            shifted(&poles, 1, -t),
            shifted(&poles, 1, t),
            shifted(&poles, 2, 0.5),
        ];
        let mut z = [0.0; 3];
        reconstruct_gu_eisenstat_svd_z(&poles, &[1.0, -1.0, 1.0], &roots, &mut z, Par::Seq)
            .unwrap();
        // z[1]^2 = (2.5^2-1) (2t-t^2) (2t+t^2) / 3. Even t^2 underflows.
        assert!((z[1] / t + 7.0_f64.sqrt()).abs() <= 4.0 * f64::EPSILON);
    }

    #[test]
    fn sub_ulp_decrements_survive_the_complete_product() {
        const N: usize = 257;
        let poles: [f64; N] = core::array::from_fn(|i| i as f64 / 256.0);
        let roots: [_; N] = core::array::from_fn(|r| {
            if r + 1 == N {
                shifted(&poles, r, 1.0)
            } else {
                shifted(&poles, r + 1, -poles[r + 1] * pow2_f64(-56))
            }
        });
        let mut z = [0.0; N];
        let mut parallel = [0.0; N];
        reconstruct_gu_eisenstat_svd_z(&poles, &[-1.0; N], &roots, &mut z, Par::Seq).unwrap();
        reconstruct_gu_eisenstat_svd_z(&poles, &[-1.0; N], &roots, &mut parallel, Par::Threads(2))
            .unwrap();
        // -2(1-2^-56)^256 rounds to -2(1-2^-48) even though each ratio rounds to one.
        assert_eq!(z[0], -2.0 * (1.0 - pow2_f64(-48)));
        assert_eq!(z.map(f64::to_bits), parallel.map(f64::to_bits));
    }

    #[test]
    fn safeguarded_bisect_avoids_underflow_to_pole_and_solver_rejects_nan() {
        let mid_pos = safeguarded_bisect(f64::MIN_POSITIVE, 0.5);
        assert!(mid_pos.is_finite() && mid_pos > f64::MIN_POSITIVE && mid_pos < 0.5);

        let mid_neg = safeguarded_bisect(-0.5, -f64::MIN_POSITIVE);
        assert!(mid_neg.is_finite() && mid_neg > -0.5 && mid_neg < -f64::MIN_POSITIVE);

        let mut shifted_poles = [0.0; 2];
        let res = solve_secular_dlasd4(&[0.0, 1.0], &[f64::NAN, 1.0], 1.0, 0, &mut shifted_poles);
        assert!(matches!(res, Err(Error::NumericalInstability { .. })));
    }
}
