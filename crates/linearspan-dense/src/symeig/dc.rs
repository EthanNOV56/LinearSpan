//! Cuppen Divide-and-Conquer real symmetric tridiagonal eigensolver with exact deflation,
//! shifted two-pole/exterior rational secular root finding, Gu–Eisenstat (1994) Löwner orthogonal
//! eigenvector reconstruction, and half-block BLAS-3 `gemm_into_with_frame` back-transformation
//! (`LAPACK dstedc` / `dlaed1`–`dlaed4` equivalent).
//!
//! Dispatched automatically by [`super::SymEig`] for $n \ge 128$, delegating leaf subproblems
//! ($m \le 32$) to [`super::tridiag_eig_qr`].

use linearspan_blas::{apply_givens_cols, blas3::gemm_into_with_frame, givens_rotation};
use linearspan_core::{
    Error, Mat, MatMut, Par, Result, Workspace, WorkspaceFrame, l2_norm,
    validate_finite_slice_named,
};

use super::PARALLEL_BASIS_MIN;
use super::qr_iter::{is_deflated_scale_free, tridiag_eig_qr};
use crate::{centered_spectrum_shift, ilog2_floor_pos, scale_by_pow2_exp};

/// Dimension threshold (`n >= 128`) at which [`super::SymEig`] dispatches to Cuppen D&C.
pub(crate) const SYMEIG_DC_THRESHOLD: usize = 128;

/// Keep isolated blocks and graded recursive subproblems on QR up to this size.
const DC_LEAF: usize = 32;

// Small balanced blocks benefit from further splitting. Keep graded blocks
// on QR to preserve small scales through the last levels of the tree.
fn use_qr_leaf(d: &[f64], e: &[f64]) -> bool {
    d.len() <= 8
        || d.len() <= DC_LEAF && {
            let lo = d.iter().map(|v| v.abs()).fold(f64::INFINITY, f64::min);
            let hi = d.iter().chain(e).map(|v| v.abs()).fold(0.0, f64::max);
            lo <= hi * f64::EPSILON.sqrt()
        }
}

/// Maximum safeguarded rational secular iterations per eigenvalue before failing closed.
const MAX_SECULAR_ITERS: usize = 120;

/// Binary-exponent renormalization threshold (`2^-256` / `2^256`) keeping Gu–Eisenstat product
/// mantissas strictly away from IEEE-754 overflow and gradual underflow.
const PROD_RENORM_LO: f64 = crate::pow2_f64(-256);
const PROD_RENORM_HI: f64 = crate::pow2_f64(256);

/// Sparsity support of a basis column inside a merged $\operatorname{diag}(Q_1, Q_2)$ block
/// (`LAPACK dlaed2` `COLTYP` 1, 2, 3), enabling 2× fewer FLOPs during the `dlaed3` GEMM update.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ColOrigin {
    /// Nonzero strictly in top rows `0..n1` (`Q_1`).
    Top,
    /// Nonzero across both halves after Givens deflation between a `Top` and a `Bot` column.
    Dense,
    /// Nonzero strictly in bottom rows `n1..m` (`Q_2`).
    Bot,
}

impl ColOrigin {
    #[inline]
    const fn merge(self, other: Self) -> Self {
        match (self, other) {
            (Self::Top, Self::Top) => Self::Top,
            (Self::Bot, Self::Bot) => Self::Bot,
            _ => Self::Dense,
        }
    }
}

/// Candidate eigenpair entry tracked through merge-sorting and `dlaed2` deflation.
#[derive(Debug, Clone, Copy)]
struct MergeEntry {
    d: f64,
    d_orig: f64,
    z: f64,
    col: usize,
    origin: ColOrigin,
}

/// Shifted secular root $\hat{\lambda}_j = \delta_{\text{origin\_idx}} + \tau_j$ preserving full
/// 53-bit relative accuracy on $\hat{\lambda}_j - \delta_i = (\delta_{\text{origin\_idx}} - \delta_i) + \tau_j$.
#[derive(Debug, Clone, Copy)]
struct SecularRoot {
    origin_idx: usize,
    tau: f64,
    lam: f64,
}

impl SecularRoot {
    /// Evaluate $\hat{\lambda}_j - \delta_i$ without catastrophic cancellation near flanking poles.
    #[inline]
    fn diff_from_pole(self, poles: &[f64], i: usize) -> f64 {
        (poles[self.origin_idx] - poles[i]) + self.tau
    }
}

/// Evaluate the shifted secular function
/// $f(\tau) = \rho^{-1} + \sum_{i=0}^{j} \frac{z_i^2}{d'_i - \tau} + \sum_{i=j+1}^{k-1} \frac{z_i^2}{d'_i - \tau}$
/// together with split derivatives $(\psi', \phi')$ and floating-point stopping floor `err_f`.
#[inline]
fn eval_secular_shifted(
    shifted_poles: &[f64],
    z: &[f64],
    rho_inv: f64,
    j: usize,
    tau: f64,
) -> (f64, f64, f64, f64, f64, f64) {
    let mid = j + 1;
    let (psi, dpsi) = crate::spectral::secular_terms(&shifted_poles[..mid], &z[..mid], tau, None);
    let (phi, dphi) = crate::spectral::secular_terms(&shifted_poles[mid..], &z[mid..], tau, None);

    let pos = rho_inv + phi;
    let f = pos + psi;
    let f_prime = dpsi + dphi;
    let err_f = f64::EPSILON * (8.0 * (pos - psi) + tau.abs() * f_prime);
    (f, psi, phi, dpsi, dphi, err_f)
}

/// Two-pole Borges–Gragg rational step $\eta \in (\Delta_j, \Delta_{j+1})$ for an interior root
/// ($0 \le j < k - 1$, where $\Delta_j < 0 < \Delta_{j+1}$).
#[inline]
fn interior_rational_step(f: f64, dpsi: f64, dphi: f64, dj: f64, dj1: f64) -> f64 {
    let prod = dj * dj1;
    let b = f * prod;
    let a = (dj + dj1).mul_add(f, -prod * (dpsi + dphi));
    let c = f - dj.mul_add(dpsi, dj1 * dphi);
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

/// Exact-pole + linear Bunch–Nielsen–Sorensen rational step $\eta \in (\Delta_{k-1}, +\infty)$
/// for the exterior root $j = k - 1$ ($k \ge 2$, where $\Delta_{k-1} < 0$).
#[inline]
fn exterior_rational_step(f: f64, dpsi_total: f64, z_last: f64, dr: f64) -> f64 {
    let z2_last = z_last * z_last;
    let dpsi_last = z2_last / (dr * dr);
    let h1 = (dpsi_total - dpsi_last).max(0.0);
    if h1 == 0.0 {
        let c1 = f - dr * dpsi_total;
        return if c1 > 0.0 {
            (f * dr) / c1
        } else {
            -f / dpsi_total
        };
    }

    let h0 = f - z2_last / dr;
    let b_ext = h0 - h1 * dr;
    let c_ext = f * dr;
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

/// Safeguarded midpoint between `tau_lo` and `tau_hi` (`tau_lo < tau_hi`, same non-zero sign),
/// switching to geometric mean when the bracket spans more than 6 octaves near a tiny-weight pole.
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

/// Solve the $j$-th root ($0 \le j < k$) of $1 + \rho \sum_{i=0}^{k-1} \frac{z_i^2}{\delta_i - \lambda} = 0$
/// (`LAPACK dlaed4`), where `poles` is strictly ascending, `rho > 0`, and $\|z\|_2 = 1$.
fn solve_secular_dlaed4(
    poles: &[f64],
    z: &[f64],
    rho: f64,
    j: usize,
    shifted_poles: &mut [f64],
) -> Result<SecularRoot> {
    let k = poles.len();
    if k == 1 {
        let tau = rho * z[0] * z[0];
        return Ok(SecularRoot {
            origin_idx: 0,
            tau,
            lam: poles[0] + tau,
        });
    }

    let rho_inv = 1.0 / rho;
    let (origin_idx, mut tau_lo, mut tau_hi, mut tau) = if j + 1 < k {
        let h = poles[j + 1] - poles[j];
        for i in 0..k {
            shifted_poles[i] = poles[i] - poles[j];
        }
        let tau_mid = 0.5 * h;
        let (f_mid, psi_mid, phi_mid, dpsi_mid, dphi_mid, err_mid) =
            eval_secular_shifted(shifted_poles, z, rho_inv, j, tau_mid);
        if f_mid.abs() <= err_mid {
            return Ok(SecularRoot {
                origin_idx: j,
                tau: tau_mid,
                lam: poles[j] + tau_mid,
            });
        }

        if f_mid > 0.0 {
            let hi = tau_mid;
            let lo = (0.5 * (z[j] * z[j]) / (rho_inv + phi_mid))
                .min(0.5 * hi)
                .max(f64::MIN_POSITIVE);
            let eta = interior_rational_step(f_mid, dpsi_mid, dphi_mid, -tau_mid, h - tau_mid);
            let cand = tau_mid + eta;
            let init = if cand > lo && cand < hi {
                cand
            } else {
                safeguarded_bisect(lo, hi)
            };
            (j, lo, hi, init)
        } else {
            let orig = j + 1;
            for i in 0..k {
                shifted_poles[i] = poles[i] - poles[orig];
            }
            let lo = -0.5 * h;
            let abs_psi = (-psi_mid).max(rho_inv);
            let hi = (-0.5 * (z[orig] * z[orig]) / abs_psi)
                .max(0.5 * lo)
                .min(-f64::MIN_POSITIVE);
            let eta = interior_rational_step(f_mid, dpsi_mid, dphi_mid, -0.5 * h, 0.5 * h);
            let cand = lo + eta;
            let init = if cand > lo && cand < hi {
                cand
            } else {
                safeguarded_bisect(lo, hi)
            };
            (orig, lo, hi, init)
        }
    } else {
        let orig = k - 1;
        for i in 0..k {
            shifted_poles[i] = poles[i] - poles[orig];
        }
        let upper = rho * (1.0 + 16.0 * f64::EPSILON);
        let tau_mid = 0.5 * upper;
        let (f_mid, _psi_mid, _phi_mid, dpsi_mid, _dphi_mid, err_mid) =
            eval_secular_shifted(shifted_poles, z, rho_inv, orig, tau_mid);
        if f_mid.abs() <= err_mid {
            return Ok(SecularRoot {
                origin_idx: orig,
                tau: tau_mid,
                lam: poles[orig] + tau_mid,
            });
        }

        let (lo, hi) = if f_mid > 0.0 {
            let hi = tau_mid;
            let lo = (0.5 * rho * z[orig] * z[orig])
                .min(0.5 * hi)
                .max(f64::MIN_POSITIVE);
            (lo, hi)
        } else {
            (tau_mid, upper)
        };
        let eta = exterior_rational_step(f_mid, dpsi_mid, z[orig], -tau_mid);
        let cand = tau_mid + eta;
        let init = if cand > lo && cand < hi {
            cand
        } else {
            safeguarded_bisect(lo, hi)
        };
        (orig, lo, hi, init)
    };

    let mut prev_abs_f = f64::INFINITY;
    let mut slow_steps = 0_u32;

    for _iter in 0..MAX_SECULAR_ITERS {
        let (f, _psi, _phi, dpsi, dphi, err_f) =
            eval_secular_shifted(shifted_poles, z, rho_inv, j, tau);

        if f < 0.0 {
            tau_lo = tau_lo.max(tau);
        } else if f > 0.0 {
            tau_hi = tau_hi.min(tau);
        } else {
            return Ok(SecularRoot {
                origin_idx,
                tau,
                lam: poles[origin_idx] + tau,
            });
        }

        let scale_tau = tau_lo.abs().max(tau_hi.abs());
        if f.abs() <= err_f || (tau_hi - tau_lo) <= 2.0 * f64::EPSILON * scale_tau {
            return Ok(SecularRoot {
                origin_idx,
                tau,
                lam: poles[origin_idx] + tau,
            });
        }

        if f.abs() > 0.5 * prev_abs_f {
            slow_steps += 1;
        } else {
            slow_steps = 0;
        }
        prev_abs_f = f.abs();

        let eta = if j + 1 < k {
            interior_rational_step(
                f,
                dpsi,
                dphi,
                shifted_poles[j] - tau,
                shifted_poles[j + 1] - tau,
            )
        } else {
            exterior_rational_step(f, dpsi, z[k - 1], shifted_poles[k - 1] - tau)
        };

        let cand = tau + eta;
        tau = if slow_steps < 2 && cand > tau_lo && cand < tau_hi {
            cand
        } else {
            slow_steps = 0;
            safeguarded_bisect(tau_lo, tau_hi)
        };
    }

    Err(Error::ConvergenceFailure {
        algorithm: "tridiag_eig_dc::dlaed4".to_owned(),
        iterations: MAX_SECULAR_ITERS,
        detail: format!(
            "secular root j={j}/{k} failed to converge in bracket [{tau_lo:.3e}, {tau_hi:.3e}]"
        ),
    })
}

/// Recompute the exact Gu–Eisenstat (1994) Löwner rank-1 vector $\hat{z} \in \mathbb{R}^k$:
///
/// $$\hat{z}_i = \operatorname{copysign}\!\left(
/// \sqrt{ \frac{\hat{\lambda}_{k-1} - \delta_i}{\rho}
///        \prod_{m=0}^{i-1} \frac{\delta_i - \hat{\lambda}_m}{\delta_i - \delta_m}
///        \prod_{m=i}^{k-2} \frac{\hat{\lambda}_m - \delta_i}{\delta_{m+1} - \delta_i} },\; z_i
/// \right)$$
///
/// using paired $O(1)$ ratios and an integer binary-exponent accumulator so intermediate products
/// never overflow or underflow `f64` at any matrix dimension $k$.
fn reconstruct_gu_eisenstat_z(
    poles: &[f64],
    orig_z: &[f64],
    roots: &[SecularRoot],
    rho: f64,
    z_hat: &mut [f64],
    par: Par,
) -> Result<()> {
    let k = poles.len();
    crate::spectral::parallel_segments(par, z_hat, 192, |start, values| {
        for (local, slot) in values.iter_mut().enumerate() {
            let i = start + local;
            let di = poles[i];
            let mut mant = roots[k - 1].diff_from_pole(poles, i) / rho;
            let mut exp_acc = 0_i64;

            for (m, &root_m) in roots.iter().enumerate().take(i) {
                let num = -root_m.diff_from_pole(poles, i);
                let den = di - poles[m];
                mant *= num / den;
                if mant > 0.0 && mant < PROD_RENORM_LO {
                    mant = scale_by_pow2_exp(mant, 256);
                    exp_acc -= 256;
                } else if mant > PROD_RENORM_HI {
                    mant = scale_by_pow2_exp(mant, -256);
                    exp_acc += 256;
                }
            }

            for m in i..(k - 1) {
                let num = roots[m].diff_from_pole(poles, i);
                let den = poles[m + 1] - di;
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

// Split siblings on only one level of any path. Larger nodes use the
// worker pool for secular columns and half-block GEMMs.
const FORK_RANGE: core::ops::Range<usize> = PARALLEL_BASIS_MIN..2 * PARALLEL_BASIS_MIN;

#[derive(Default)]
pub(crate) struct MergeScratch([MergeBuffers; 2]);

impl MergeScratch {
    pub(super) fn reserve(&mut self, n: usize, par: Par) -> Result<usize> {
        self.0[0].reserve(n)?;
        if super::parallel_basis(n, par) {
            // An odd split assigns the extra column to the right child.
            self.0[1].reserve(n.div_ceil(2).min(PARALLEL_BASIS_MIN))?;
            Ok(2)
        } else {
            Ok(1)
        }
    }
}

/// Each child returns its merge vectors before the parent needs them.
#[derive(Default)]
struct MergeBuffers {
    coupling: Vec<f64>,
    merged: Vec<MergeEntry>,
    active: Vec<MergeEntry>,
    deflated: Vec<(f64, usize)>,
    poles: Vec<f64>,
    roots: Vec<SecularRoot>,
    z_hat: Vec<f64>,
    perm_act: Vec<usize>,
}

impl MergeBuffers {
    fn reserve(&mut self, n: usize) -> Result<()> {
        use crate::reuse::reserve;
        reserve(&mut self.coupling, n)?;
        reserve(&mut self.merged, n)?;
        reserve(&mut self.active, n)?;
        reserve(&mut self.deflated, n)?;
        reserve(&mut self.poles, n)?;
        reserve(&mut self.roots, n)?;
        reserve(&mut self.z_hat, n)?;
        reserve(&mut self.perm_act, n)
    }
}

/// Recursively compute eigenvalues `d[0..m]` (sorted ascending) and orthogonal eigenvectors
/// `z_out` ($m \times m$) of an already-equilibrated unreduced symmetric tridiagonal matrix.
fn cuppen_dc_rec(
    d: &mut [f64],
    e: &mut [f64],
    mut z_out: MatMut<'_, f64>,
    par: Par,
    mut frame: WorkspaceFrame<'_>,
    buffers: &mut [MergeBuffers],
) -> Result<()> {
    let m = d.len();
    if use_qr_leaf(d, e) {
        for i in 0..m {
            z_out[(i, i)] = 1.0;
        }
        return tridiag_eig_qr(d, e, z_out);
    }

    let n1 = m / 2;
    let n2 = m - n1;
    let beta = e[n1 - 1];
    e[n1 - 1] = 0.0;

    // Dongarra-Sorensen (1987) geometric-mean weighted rank-1 splitting:
    // choose `theta = sqrt(|d[n1 - 1]| / |d[n1]|)` (clamped to `[2^-64, 2^64]`, `1.0` when equal
    // or zero) so `[theta * |beta|, beta; beta, |beta| / theta] = |beta| * w * w^T` subtracts
    // shifts proportional to the neighboring diagonals when unclamped.
    // The two child blocks may be indefinite even for a positive definite input.
    let theta = if beta != 0.0 {
        let a_left = d[n1 - 1].abs();
        let a_right = d[n1].abs();
        if a_left > 0.0 && a_right > 0.0 && a_left != a_right {
            (a_left.sqrt() / a_right.sqrt()).clamp(crate::pow2_f64(-64), crate::pow2_f64(64))
        } else {
            1.0
        }
    } else {
        1.0
    };

    if beta != 0.0 {
        let abs_beta = beta.abs();
        d[n1 - 1] -= theta * abs_beta;
        d[n1] -= abs_beta / theta;
    }

    // Solve top `n1 x n1` and bottom `n2 x n2` tridiagonal subproblems directly into the
    // diagonal blocks of `z_out` (`[Q_1, 0; 0, Q_2]`).
    // The root initializes the full off-diagonal to zero before
    // descending. Each child writes only its own diagonal block.
    {
        let (d1, d2) = d.split_at_mut(n1);
        let (e1, e_rest) = e.split_at_mut(n1 - 1);
        let e2 = &mut e_rest[1..];

        let (left_cols, right_cols) = z_out.reborrow_mut().split_at_col_mut(n1)?;
        let z1 = left_cols.subrows_mut(0, n1)?;
        let z2 = right_cols.subrows_mut(n1, n2)?;

        // The two diagonal blocks are disjoint. Use the parent's unused
        // square scratch until both children finish, with one vector set
        // and a complete serial reduction per worker.
        let split = if buffers.len() > 1 && FORK_RANGE.contains(&m) {
            let left = crate::spectral::merge_bytes(n1, n1, 1, Par::Seq)?;
            let right = crate::spectral::merge_bytes(n2, n2, 1, Par::Seq)?;
            (left.saturating_add(right) <= frame.remaining_bytes()).then_some(left)
        } else {
            None
        };
        if let Some(bytes) = split {
            let (f1, f2) = frame.reborrow().try_split_bytes(bytes)?;
            let (buf1, buf2) = buffers.split_at_mut(1);
            let mut jobs = [(d1, e1, z1, f1, buf1), (d2, e2, z2, f2, buf2)];
            crate::spectral::parallel_segments(par, &mut jobs, 2, |_, group| {
                for (d, e, z, f, work) in group {
                    cuppen_dc_rec(d, e, z.reborrow_mut(), Par::Seq, f.reborrow(), work)?;
                }
                Ok(())
            })?;
        } else {
            cuppen_dc_rec(d1, e1, z1, par, frame.reborrow(), buffers)?;
            cuppen_dc_rec(d2, e2, z2, par, frame.reborrow(), buffers)?;
        }
    }

    // With zero coupling, only the order of the two spectra needs to change.
    if beta == 0.0 {
        return sort_eigenpairs_in_place(d, z_out);
    }

    // Form raw rank-1 coupling vector `u = [w1 * Q_1[n1 - 1, :]^T; w2 * Q_2[0, :]^T]`
    // (`w1 = s1 * sqrt(theta)`, `w2 = 1 / sqrt(theta)`, `w1 * w2 = s1`).
    let s1 = if beta >= 0.0 { 1.0 } else { -1.0 };
    let sqrt_theta = theta.sqrt();
    let w1 = s1 * sqrt_theta;
    let w2 = 1.0 / sqrt_theta;
    let MergeBuffers {
        coupling: u_raw,
        merged,
        active,
        deflated,
        poles,
        roots,
        z_hat,
        perm_act,
    } = &mut buffers[0];
    u_raw.resize(m, 0.0);
    for c in 0..n1 {
        u_raw[c] = w1 * z_out[(n1 - 1, c)];
    }
    for c in 0..n2 {
        u_raw[n1 + c] = w2 * z_out[(n1, n1 + c)];
    }
    let u_norm = l2_norm(u_raw);
    if u_norm == 0.0 {
        return sort_eigenpairs_in_place(d, z_out);
    }
    for v in u_raw.iter_mut() {
        *v /= u_norm;
    }
    let rho_raw = beta.abs() * (u_norm * u_norm);

    // Exact power-of-two scaling of `(d, rho)` so `max(max |d_i|, rho) in [1.0, 2.0)`.
    let mut scale_max = rho_raw;
    for &dv in d.iter() {
        scale_max = scale_max.max(dv.abs());
    }
    let scale_shift = -ilog2_floor_pos(scale_max);
    let rho_scaled = scale_by_pow2_exp(rho_raw, scale_shift);

    // Merge the two already-sorted halves `0..n1` and `n1..m` into ascending pole order in O(m).
    merged.clear();
    let (mut i1, mut i2) = (0_usize, n1);
    while i1 < n1 && i2 < m {
        let d1_s = scale_by_pow2_exp(d[i1], scale_shift);
        let d2_s = scale_by_pow2_exp(d[i2], scale_shift);
        if d1_s <= d2_s {
            merged.push(MergeEntry {
                d: d1_s,
                d_orig: d[i1],
                z: u_raw[i1],
                col: i1,
                origin: ColOrigin::Top,
            });
            i1 += 1;
        } else {
            merged.push(MergeEntry {
                d: d2_s,
                d_orig: d[i2],
                z: u_raw[i2],
                col: i2,
                origin: ColOrigin::Bot,
            });
            i2 += 1;
        }
    }
    while i1 < n1 {
        merged.push(MergeEntry {
            d: scale_by_pow2_exp(d[i1], scale_shift),
            d_orig: d[i1],
            z: u_raw[i1],
            col: i1,
            origin: ColOrigin::Top,
        });
        i1 += 1;
    }
    while i2 < m {
        merged.push(MergeEntry {
            d: scale_by_pow2_exp(d[i2], scale_shift),
            d_orig: d[i2],
            z: u_raw[i2],
            col: i2,
            origin: ColOrigin::Bot,
        });
        i2 += 1;
    }

    // `dlaed2` exact deflation:
    // 1. Type-1 tiny `|z_i|` (`rho * |z_i| <= tol`),
    // 2. Type-2 Givens deflation of close/repeated poles (`|c * s * (d_curr - d_prev)| <= tol`),
    //    applying the corresponding plane rotation immediately to columns of `z_out`.
    let max_z = merged
        .iter()
        .fold(0.0_f64, |acc, item| acc.max(item.z.abs()));
    let norm_est = merged[0]
        .d
        .abs()
        .max(merged[m - 1].d.abs())
        .max(rho_scaled * max_z);
    let tol = 8.0 * f64::EPSILON * norm_est;

    active.clear();
    deflated.clear();

    for mut item in merged.drain(..) {
        if rho_scaled * item.z.abs() <= tol {
            deflated.push((item.d_orig, item.col));
            continue;
        }
        if let Some(prev) = active.pop() {
            let (c_g, s_g, r) = givens_rotation(item.z, prev.z);
            let off_err = (c_g * s_g * (item.d - prev.d)).abs();
            if off_err <= tol {
                apply_givens_cols(z_out.reborrow_mut(), prev.col, item.col, c_g, -s_g)?;
                let c2 = c_g * c_g;
                let s2 = s_g * s_g;
                let d_def_orig = c2 * prev.d_orig + s2 * item.d_orig;
                let d_surv = s2 * prev.d + c2 * item.d;
                let d_surv_orig = s2 * prev.d_orig + c2 * item.d_orig;
                deflated.push((d_def_orig, prev.col));

                item.d = d_surv;
                item.d_orig = d_surv_orig;
                item.z = r;
                item.origin = prev.origin.merge(item.origin);
                active.push(item);
            } else {
                active.push(prev);
                active.push(item);
            }
        } else {
            active.push(item);
        }
    }

    let k = active.len();
    let (frame, _) = frame.try_split_bytes(crate::spectral::merge_bytes(m, k, 1, par)?)?;
    let (q_storage, frame) = frame.try_alloc::<f64>(m * m)?;
    let (s_storage, mut gemm_frame) = frame.try_alloc::<f64>(k * k)?;
    let mut q_perm = MatMut::from_col_major_slice_mut(q_storage, m, m)?;
    // Preserve deflated columns before either half-block GEMM writes z_out.
    for (off, &(d_def_orig, src_col)) in deflated.iter().enumerate() {
        d[k + off] = d_def_orig;
        q_perm
            .reborrow_mut()
            .col_mut(k + off)?
            .copy_from(z_out.as_ref().col(src_col)?)?;
    }

    if k > 0 {
        poles.clear();
        let z_act = u_raw;
        z_act.clear();
        for item in active.iter() {
            poles.push(item.d);
            z_act.push(item.z);
        }

        // Renormalize `z_act` after Type-1 deflation so `||z_act||_2 == 1` exactly for `dlaed4`.
        let z_act_norm = l2_norm(z_act);
        let rho_eff = rho_scaled * (z_act_norm * z_act_norm);
        for zv in z_act.iter_mut() {
            *zv /= z_act_norm;
        }

        // Solve all `k` secular roots via `dlaed4`.
        roots.resize(
            k,
            SecularRoot {
                origin_idx: 0,
                tau: 0.0,
                lam: 0.0,
            },
        );
        crate::spectral::secular_columns(
            par,
            k,
            roots,
            &mut [],
            s_storage,
            |start, slice, _, scratch| {
                let shifted_poles = &mut scratch[..k];
                for (local, slot) in slice.iter_mut().enumerate() {
                    *slot =
                        solve_secular_dlaed4(poles, z_act, rho_eff, start + local, shifted_poles)?;
                }
                Ok(())
            },
        )?;
        // Gu–Eisenstat (1994) Löwner reconstruction of `z_hat` and normalized secular matrix `S`.
        z_hat.resize(k, 0.0);
        reconstruct_gu_eisenstat_z(poles, z_act, roots, rho_eff, z_hat, par)?;
        // Partition active indices by `ColOrigin` (`Top`, `Dense`, `Bot`) so `Q_perm * S_perm`
        // executes via two half-height BLAS-3 GEMMs (`0..n1` and `n1..m`) in 1/2 the FLOPs!
        perm_act.clear();
        for (idx, item) in active.iter().enumerate() {
            if item.origin == ColOrigin::Top {
                perm_act.push(idx);
            }
        }
        let k_top = perm_act.len();
        for (idx, item) in active.iter().enumerate() {
            if item.origin == ColOrigin::Dense {
                perm_act.push(idx);
            }
        }
        let k_top_dense = perm_act.len();
        for (idx, item) in active.iter().enumerate() {
            if item.origin == ColOrigin::Bot {
                perm_act.push(idx);
            }
        }

        crate::spectral::secular_columns(
            par,
            k,
            &mut d[..k],
            s_storage,
            &mut q_storage[..m * k],
            |start, values, columns, tmp| {
                let col_vec = &mut tmp[..k];
                for (j, (slot, column)) in values
                    .iter_mut()
                    .zip(columns.chunks_exact_mut(k))
                    .enumerate()
                {
                    let root_j = roots[start + j];
                    for i in 0..k {
                        col_vec[i] = -z_hat[i] / root_j.diff_from_pole(poles, i);
                    }
                    let nrm = l2_norm(col_vec);
                    if nrm == 0.0 || !nrm.is_finite() {
                        return Err(Error::NumericalInstability {
                            detail: "tridiag_eig_dc secular eigenvector normalization failed"
                                .to_owned(),
                        });
                    }
                    // Normalize in pole order before gathering into the
                    // compact Top/Dense/Bot layout for the two GEMMs.
                    for v in col_vec.iter_mut() {
                        *v /= nrm;
                    }
                    for (dst, &i) in column.iter_mut().zip(perm_act.iter()) {
                        *dst = col_vec[i];
                    }
                    *slot = scale_by_pow2_exp(root_j.lam, -scale_shift);
                }
                Ok(())
            },
        )?;
        let s_perm = MatMut::from_col_major_slice_mut(s_storage, k, k)?;
        let mut q_perm = MatMut::from_col_major_slice_mut(q_storage, m, m)?;

        for (p_col, &act_idx) in perm_act.iter().enumerate() {
            let src_col = active[act_idx].col;
            let start = if p_col < k_top_dense { 0 } else { n1 };
            let end = if p_col < k_top { n1 } else { m };
            q_perm
                .reborrow_mut()
                .submatrix_mut(start, p_col, end - start, 1)?
                .copy_from(z_out.as_ref().submatrix(start, src_col, end - start, 1)?)?;
        }
        // Half-block BLAS-3 GEMM (`dlaed3`):
        // - Top half `0..n1` multiplies only `0..k_top_dense` (`Top` + `Dense` columns),
        // - Bottom half `n1..m` multiplies only `k_top..k` (`Dense` + `Bot` columns).
        if k_top_dense == 0 || k_top == k {
            z_out.reborrow_mut().subcols_mut(0, k)?.fill(0.0);
        }
        if k_top_dense > 0 {
            let q_top = q_perm.as_ref().submatrix(0, 0, n1, k_top_dense)?;
            let s_top = s_perm.as_ref().subrows(0, k_top_dense)?;
            let out_top = z_out.reborrow_mut().submatrix_mut(0, 0, n1, k)?;
            gemm_into_with_frame(0.0, out_top, 1.0, q_top, s_top, par, gemm_frame.reborrow())?;
        }
        let k_dense_bot = k - k_top;
        if k_dense_bot > 0 {
            let q_bot = q_perm.as_ref().submatrix(n1, k_top, n2, k_dense_bot)?;
            let s_bot = s_perm.as_ref().subrows(k_top, k_dense_bot)?;
            let out_bot = z_out.reborrow_mut().submatrix_mut(n1, 0, n2, k)?;
            gemm_into_with_frame(0.0, out_bot, 1.0, q_bot, s_bot, par, gemm_frame.reborrow())?;
        }
    }

    if k < m {
        let q_perm = MatMut::from_col_major_slice_mut(q_storage, m, m)?;
        for col in k..m {
            z_out
                .reborrow_mut()
                .col_mut(col)?
                .copy_from(q_perm.as_ref().col(col)?)?;
        }
    }
    sort_eigenpairs_in_place(d, z_out)
}

/// Canonicalize `-0.0 -> +0.0` and sort eigenvalues `d` ascending while permuting columns of `q`
/// in lockstep (`0` heap allocations).
fn sort_eigenpairs_in_place(d: &mut [f64], mut q: MatMut<'_, f64>) -> Result<()> {
    let n = d.len();
    for val in d.iter_mut() {
        if *val == 0.0 {
            *val = 0.0;
        }
    }
    if n <= 1 || d.windows(2).all(|w| w[0] <= w[1]) {
        return Ok(());
    }
    let want_q = q.nrows() > 0;
    let q_rows = q.nrows();
    for i in 0..(n - 1) {
        let mut min_idx = i;
        let mut min_val = d[i];
        for (j, &dj) in d.iter().enumerate().skip(i + 1) {
            if dj < min_val {
                min_val = dj;
                min_idx = j;
            }
        }
        if min_idx != i {
            d.swap(i, min_idx);
            if want_q {
                if q.as_ref().is_col_major() {
                    let (mut left, mut right) = q.reborrow_mut().split_at_col_mut(min_idx)?;
                    if let (Some(dst), Some(src)) = (
                        left.col_slice_mut(0, i, q_rows),
                        right.col_slice_mut(0, 0, q_rows),
                    ) {
                        dst.swap_with_slice(src);
                        continue;
                    }
                }
                for r in 0..q_rows {
                    let tmp = q[(r, i)];
                    q[(r, i)] = q[(r, min_idx)];
                    q[(r, min_idx)] = tmp;
                }
            }
        }
    }
    Ok(())
}

/// Compute all eigenvalues and (optionally) accumulated eigenvectors of a real symmetric
/// tridiagonal matrix with diagonal `d` (`len == n`) and off-diagonal `e` (`len == n - 1`) via
/// Cuppen's Divide-and-Conquer algorithm with Gu–Eisenstat Löwner eigenvector reconstruction
/// (`LAPACK dstedc`-equivalent).
///
/// - A non-empty `q` receives the tridiagonal eigenvectors. The caller
///   applies the original Householder reflectors after this solve.
/// - On return, `d` contains eigenvalues sorted ascending ($\lambda_0 \le \dots \le \lambda_{n-1}$),
///   `e` is zeroed, and columns of `q` match `d`.
pub(crate) fn tridiag_eig_dc(
    d: &mut [f64],
    e: &mut [f64],
    mut q: MatMut<'_, f64>,
    par: Par,
    ws: &mut Workspace,
    scratch: &mut MergeScratch,
) -> Result<()> {
    let n = d.len();
    let want_q = q.nrows() > 0 || q.ncols() > 0;
    if n == 0 {
        if !e.is_empty() {
            return Err(Error::DimensionMismatch {
                context: "tridiag_eig_dc off-diagonal length".to_owned(),
                expected: 0,
                actual: e.len(),
            });
        }
        if want_q {
            return Err(Error::DimensionMismatch {
                context: "tridiag_eig_dc q.ncols".to_owned(),
                expected: 0,
                actual: q.ncols(),
            });
        }
        return Ok(());
    }
    if e.len() != n - 1 {
        return Err(Error::DimensionMismatch {
            context: "tridiag_eig_dc off-diagonal length".to_owned(),
            expected: n - 1,
            actual: e.len(),
        });
    }
    if want_q && q.ncols() != n {
        return Err(Error::DimensionMismatch {
            context: "tridiag_eig_dc q.ncols".to_owned(),
            expected: n,
            actual: q.ncols(),
        });
    }

    validate_finite_slice_named("d", d)?;
    validate_finite_slice_named("e", e)?;

    if want_q {
        if q.nrows() != n {
            return Err(Error::DimensionMismatch {
                context: "tridiag_eig_dc q.nrows".to_owned(),
                expected: n,
                actual: q.nrows(),
            });
        }
        q.fill(0.0);
        for i in 0..n {
            q[(i, i)] = 1.0;
        }
    }
    if n <= DC_LEAF {
        return tridiag_eig_qr(d, e, q);
    }

    let slots = scratch.reserve(n, par)?;
    let buffers = &mut scratch.0[..slots];
    let mut l_end = 0_usize;
    while l_end < n {
        if l_end > 0 {
            e[l_end - 1] = 0.0;
        }
        let l = l_end;
        let mut m = l;
        while m + 1 < n {
            if is_deflated_scale_free(d[m], e[m], d[m + 1]) {
                e[m] = 0.0;
                break;
            }
            m += 1;
        }

        let b_len = m - l + 1;
        if b_len == 1 {
            l_end = l + 1;
            continue;
        }

        if b_len <= DC_LEAF {
            let q_sub = if want_q {
                q.reborrow_mut().submatrix_mut(l, l, b_len, b_len)?
            } else {
                MatMut::from_col_major_slice_mut(&mut [], 0, 0)?
            };
            tridiag_eig_qr(&mut d[l..=m], &mut e[l..m], q_sub)?;
            l_end = m + 1;
            continue;
        }

        // Local exact power-of-two equilibration of isolated unreduced subblock `l..=m`.
        let mut anorm = 0.0_f64;
        let mut min_exp = i32::MAX;
        let mut max_exp = i32::MIN;
        for &dv in &d[l..=m] {
            let av = dv.abs();
            if av > 0.0 {
                anorm = anorm.max(av);
                let ex = ilog2_floor_pos(av);
                min_exp = min_exp.min(ex);
                max_exp = max_exp.max(ex);
            }
        }
        for &ev in &e[l..m] {
            let av = ev.abs();
            if av > 0.0 {
                anorm = anorm.max(av);
                let ex = ilog2_floor_pos(av);
                min_exp = min_exp.min(ex);
                max_exp = max_exp.max(ex);
            }
        }
        if anorm == 0.0 {
            for ev in &mut e[l..m] {
                *ev = 0.0;
            }
            l_end = m + 1;
            continue;
        }

        let block_shift = centered_spectrum_shift(min_exp, max_exp);
        if block_shift != 0 {
            for dv in &mut d[l..=m] {
                *dv = scale_by_pow2_exp(*dv, block_shift);
            }
            for ev in &mut e[l..m] {
                *ev = scale_by_pow2_exp(*ev, block_shift);
            }
        }

        let frame = ws.try_scope(crate::spectral::merge_bytes(b_len, b_len, 1, par)?)?;
        if want_q {
            let z_blk = q.reborrow_mut().submatrix_mut(l, l, b_len, b_len)?;
            cuppen_dc_rec(&mut d[l..=m], &mut e[l..m], z_blk, par, frame, buffers)?;
        } else {
            let mut z_blk = Mat::<f64>::try_zeros(b_len, b_len)?;
            cuppen_dc_rec(
                &mut d[l..=m],
                &mut e[l..m],
                z_blk.as_mut(),
                par,
                frame,
                buffers,
            )?;
        }
        if block_shift != 0 {
            for dv in &mut d[l..=m] {
                let unscaled = scale_by_pow2_exp(*dv, -block_shift);
                if !unscaled.is_finite() {
                    return Err(Error::NumericalInstability {
                        detail: "tridiag_eig_dc eigenvalue overflowed during block unscaling"
                            .to_owned(),
                    });
                }
                *dv = unscaled;
            }
        }

        l_end = m + 1;
    }

    sort_eigenpairs_in_place(d, q)
}

#[cfg(test)]
mod tests {
    use linearspan_blas::gemm;
    use linearspan_core::{Error, Mat, MatMut, MatRef, Par, Workspace, frobenius_norm};

    use super::tridiag_eig_dc;
    use crate::SymEig;
    use crate::symeig::tridiag_eig_qr;

    fn verify_dc_tridiag_against_qr(d_orig: &[f64], e_orig: &[f64], tol: f64) {
        let n = d_orig.len();
        let mut d_dc = d_orig.to_vec();
        let mut e_dc = e_orig.to_vec();
        let mut q_dc = Mat::from_fn(n, n, |i, j| if i == j { 1.0 } else { 0.0 });
        let mut ws = Workspace::new();
        tridiag_eig_dc(
            &mut d_dc,
            &mut e_dc,
            q_dc.as_mut(),
            Par::Seq,
            &mut ws,
            &mut Default::default(),
        )
        .unwrap();

        let mut d_qr = d_orig.to_vec();
        let mut e_qr = e_orig.to_vec();
        let mut q_qr = Mat::from_fn(n, n, |i, j| if i == j { 1.0 } else { 0.0 });
        tridiag_eig_qr(&mut d_qr, &mut e_qr, q_qr.as_mut()).unwrap();

        for k in 0..n.saturating_sub(1) {
            assert!(
                d_dc[k] <= d_dc[k + 1],
                "n={n}: non-ascending eigenvalues at {k}: {} > {}",
                d_dc[k],
                d_dc[k + 1]
            );
        }

        let qtq = gemm(q_dc.as_ref().transpose(), q_dc.as_ref(), Par::Seq).unwrap();
        let ortho_err = frobenius_norm(
            Mat::from_fn(n, n, |i, j| qtq[(i, j)] - if i == j { 1.0 } else { 0.0 }).as_ref(),
        )
        .unwrap();
        assert!(
            ortho_err <= tol,
            "n={n}: ||Q^T Q - I||_F = {ortho_err:.3e} > {tol:.3e}"
        );

        let t_mat = Mat::from_fn(n, n, |i, j| {
            if i == j {
                d_orig[i]
            } else if i + 1 == j {
                e_orig[i]
            } else if j + 1 == i {
                e_orig[j]
            } else {
                0.0
            }
        });
        let t_norm = frobenius_norm(t_mat.as_ref()).unwrap();
        if t_norm > 0.0 {
            let q_lam = Mat::from_fn(n, n, |i, j| q_dc[(i, j)] * d_dc[j]);
            let recon = gemm(q_lam.as_ref(), q_dc.as_ref().transpose(), Par::Seq).unwrap();
            let rel_err =
                frobenius_norm(Mat::from_fn(n, n, |i, j| t_mat[(i, j)] - recon[(i, j)]).as_ref())
                    .unwrap()
                    / t_norm;
            assert!(
                rel_err <= tol,
                "n={n}: ||T - Q L Q^T||_F / ||T||_F = {rel_err:.3e} > {tol:.3e}"
            );

            let spec_tol = 1e-12 * t_norm;
            for k in 0..n {
                let diff = (d_dc[k] - d_qr[k]).abs();
                assert!(
                    diff <= spec_tol,
                    "n={n}, k={k}: dc={} vs qr={} (diff={diff:.3e} > {spec_tol:.3e})",
                    d_dc[k],
                    d_qr[k]
                );
            }
        }
    }

    fn verify_full_symeig_vs_qr(a: MatRef<'_, f64>, tol: f64) {
        let n = a.nrows();
        let eig_dc = SymEig::factor_with_par(a, Par::Seq).unwrap();

        let evals = eig_dc.eigenvalues();
        for k in 0..n.saturating_sub(1) {
            assert!(evals[k] <= evals[k + 1]);
        }

        let q = eig_dc.eigenvectors();
        let qtq = gemm(q.transpose(), q, Par::Seq).unwrap();
        let ortho_err = frobenius_norm(
            Mat::from_fn(n, n, |i, j| qtq[(i, j)] - if i == j { 1.0 } else { 0.0 }).as_ref(),
        )
        .unwrap();
        assert!(
            ortho_err <= tol,
            "n={n}: full SymEig ||Q^T Q - I||_F = {ortho_err:.3e}"
        );

        let a_norm = frobenius_norm(a).unwrap();
        if a_norm > 0.0 {
            let q_lam = Mat::from_fn(n, n, |i, j| q[(i, j)] * evals[j]);
            let recon = gemm(q_lam.as_ref(), q.transpose(), Par::Seq).unwrap();
            let rel_err =
                frobenius_norm(Mat::from_fn(n, n, |i, j| a[(i, j)] - recon[(i, j)]).as_ref())
                    .unwrap()
                    / a_norm;
            assert!(
                rel_err <= tol,
                "n={n}: full SymEig ||A - Q L Q^T||_F / ||A||_F = {rel_err:.3e}"
            );

            // Differential oracle against Wave-1 tridiagonalization + `tridiag_eig_qr`.
            let mut work = a.to_owned_mat();
            let mut d_qr = vec![0.0; n];
            let mut e_qr = vec![0.0; n - 1];
            let mut taus = vec![0.0; n - 2];
            let mut q_qr = Mat::<f64>::zeros(n, n);
            let mut ws = Workspace::new();
            crate::symeig::tridiag::tridiag_reduce_in_place(
                work.as_mut(),
                &mut d_qr,
                &mut e_qr,
                &mut taus,
                Par::Seq,
                &mut ws,
                q_qr.as_mut(),
            )
            .unwrap();
            crate::symeig::tridiag::accumulate_tridiag_q_in_place(
                work.as_ref(),
                &taus,
                q_qr.as_mut(),
                false,
                Par::Seq,
                &mut ws,
                &mut Default::default(),
            )
            .unwrap();
            tridiag_eig_qr(&mut d_qr, &mut e_qr, q_qr.as_mut()).unwrap();

            let spec_tol = 1e-12 * a_norm;
            for k in 0..n {
                let diff = (evals[k] - d_qr[k]).abs();
                assert!(
                    diff <= spec_tol,
                    "n={n}, k={k}: SymEig dc={} vs qr={} (diff={diff:.3e})",
                    evals[k],
                    d_qr[k]
                );
            }
        }
    }

    #[test]
    fn cuppen_dc_matches_qr_across_n128_n160_n224_dense_toeplitz_and_clement() {
        for &n in &[128_usize, 160, 224] {
            // 1. Dense pseudorandom symmetric matrix (and row-major check at n = 128).
            let a = Mat::from_fn(n, n, |i, j| {
                let lo = i.min(j) as f64;
                let hi = i.max(j) as f64;
                ((lo * 0.37 + hi * 0.71 + 0.5).sin())
                    + 0.45 * ((lo * 1.13 - hi * 0.29).cos())
                    + if i == j { (i as f64) * 0.02 } else { 0.0 }
            });
            verify_full_symeig_vs_qr(a.as_ref(), 1e-13);

            if n == 128 {
                let a_rm = a.to_row_major();
                let eig_rm = SymEig::factor(a_rm.as_ref()).unwrap();
                verify_full_symeig_vs_qr(a_rm.as_ref(), 1e-13);
                assert_eq!(eig_rm.len(), 128);
            }

            // 2. Kac-Murdock-Szego / Toeplitz symmetric matrix `0.65^|i - j|`.
            if n <= 160 {
                let toep = Mat::from_fn(n, n, |i, j| 0.65_f64.powi(i.abs_diff(j) as i32));
                verify_full_symeig_vs_qr(toep.as_ref(), 1e-13);
            }

            // 3. Symmetric Clement tridiagonal (`d = 0`, `e_k = sqrt((k + 1) * (n - 1 - k))`) with
            //    alternating off-diagonal signs.
            let d_clem = vec![0.0_f64; n];
            let e_clem: Vec<f64> = (0..(n - 1))
                .map(|k| {
                    let mag = (((k + 1) * (n - 1 - k)) as f64).sqrt();
                    if k % 2 == 0 { mag } else { -mag }
                })
                .collect();
            verify_dc_tridiag_against_qr(&d_clem, &e_clem, 1e-13);
        }
    }

    #[test]
    fn cuppen_dc_preserves_orthogonality_on_wilkinson_repeated_and_tight_clusters() {
        // 1. Wilkinson W_{2k+1}^+ tridiagonal matrices at n = 129, 161, 225:
        //    exponentially close eigenvalue pairs (`< 1e-16` separation) stress Gu-Eisenstat
        //    Lowner eigenvector reconstruction where naive D&C completely loses orthogonality!
        for &n in &[129_usize, 161, 225] {
            let mid = (n / 2) as f64;
            let d_w: Vec<f64> = (0..n).map(|i| (mid - i as f64).abs()).collect();
            let e_w = vec![1.0_f64; n - 1];
            verify_dc_tridiag_against_qr(&d_w, &e_w, 1e-13);
        }

        // 2. 10x exact repeated eigenvalues rotated by two dense Householder reflections (`n = 140`).
        let n_rep = 140_usize;
        let base_levels = [
            -12.0_f64, -7.5, -3.0, -1.25, 0.0, 0.5, 2.0, 4.5, 8.0, 11.0, 15.0, 19.5, 24.0, 30.0,
        ];
        let mut spec_rep = Vec::with_capacity(n_rep);
        for &lv in &base_levels {
            for _ in 0..10 {
                spec_rep.push(lv);
            }
        }
        let u1: Vec<f64> = (0..n_rep).map(|i| ((i + 1) as f64 * 0.41).sin()).collect();
        let u2: Vec<f64> = (0..n_rep).map(|i| ((i + 3) as f64 * 0.67).cos()).collect();
        let n1_sq: f64 = u1.iter().map(|v| v * v).sum();
        let n2_sq: f64 = u2.iter().map(|v| v * v).sum();
        let h1 = Mat::from_fn(n_rep, n_rep, |i, j| {
            (if i == j { 1.0 } else { 0.0 }) - 2.0 * u1[i] * u1[j] / n1_sq
        });
        let h2 = Mat::from_fn(n_rep, n_rep, |i, j| {
            (if i == j { 1.0 } else { 0.0 }) - 2.0 * u2[i] * u2[j] / n2_sq
        });
        let q_orth = gemm(h1.as_ref(), h2.as_ref(), Par::Seq).unwrap();
        let q_lam = Mat::from_fn(n_rep, n_rep, |i, j| q_orth[(i, j)] * spec_rep[j]);
        let a_rep = gemm(q_lam.as_ref(), q_orth.as_ref().transpose(), Par::Seq).unwrap();
        verify_full_symeig_vs_qr(a_rep.as_ref(), 1e-13);

        // 3. Tight `1e-12` and `1e-14` eigenvalue clusters rotated by dense orthogonal basis (`n = 136`).
        let n_cl = 136_usize;
        let mut spec_cl = Vec::with_capacity(n_cl);
        for g in 0..17 {
            let center = (g as f64 - 8.0) * 2.5;
            for off in 0..4 {
                spec_cl.push(center + (off as f64) * 1.0e-12);
            }
            for off in 0..4 {
                spec_cl.push(center + 0.5 + (off as f64) * 1.0e-14);
            }
        }
        let u_cl: Vec<f64> = (0..n_cl).map(|i| ((i + 2) as f64 * 0.53).sin()).collect();
        let n_cl_sq: f64 = u_cl.iter().map(|v| v * v).sum();
        let q_cl = Mat::from_fn(n_cl, n_cl, |i, j| {
            (if i == j { 1.0 } else { 0.0 }) - 2.0 * u_cl[i] * u_cl[j] / n_cl_sq
        });
        let q_cl_lam = Mat::from_fn(n_cl, n_cl, |i, j| q_cl[(i, j)] * spec_cl[j]);
        let a_cl = gemm(q_cl_lam.as_ref(), q_cl.as_ref().transpose(), Par::Seq).unwrap();
        verify_full_symeig_vs_qr(a_cl.as_ref(), 1e-13);
    }

    #[test]
    fn cuppen_dc_covers_deflation_stress_extreme_scales_determinism_and_validation() {
        let n = 136_usize;

        // 1. Zero off-diagonals with unordered negative/zero/positive diagonals.
        let d_diag: Vec<f64> = (0..n)
            .map(|i| (((i * 19 + 7) % 29) as f64 - 14.0) * 1.25)
            .collect();
        let e_zero = vec![0.0_f64; n - 1];
        verify_dc_tridiag_against_qr(&d_diag, &e_zero, 1e-14);

        // 2. Zero diagonals (`d = 0, e = 1`), identity matrix, zero matrix, and rank-deficient PSD.
        verify_dc_tridiag_against_qr(&vec![0.0_f64; n], &vec![1.0_f64; n - 1], 1e-13);

        let id_mat = Mat::from_fn(n, n, |i, j| if i == j { 1.0 } else { 0.0 });
        let eig_id = SymEig::factor(id_mat.as_ref()).unwrap();
        assert!(
            eig_id
                .eigenvalues()
                .iter()
                .all(|&v| (v - 1.0).abs() <= 1e-14)
        );
        verify_full_symeig_vs_qr(id_mat.as_ref(), 1e-14);

        let zero_mat = Mat::<f64>::zeros(n, n);
        let eig_z = SymEig::factor(zero_mat.as_ref()).unwrap();
        assert_eq!(eig_z.eigenvalues(), &vec![0.0; n]);
        verify_full_symeig_vs_qr(zero_mat.as_ref(), 1e-14);

        // Rank-20 PSD matrix of size `136 x 136`.
        let f_low = Mat::from_fn(n, 20, |i, j| ((i * (j + 1) + 3) as f64 * 0.19).sin());
        let a_rk20 = gemm(f_low.as_ref(), f_low.as_ref().transpose(), Par::Seq).unwrap();
        verify_full_symeig_vs_qr(a_rk20.as_ref(), 1e-13);

        // 3. Extreme scales (`1e-300`, `1e300`, `1e308` bounded tridiagonal, subnormal `f64::from_bits(1)`,
        //    and 600-decade multi-scale block-diagonal) at `n = 132`.
        let n_sc = 132_usize;
        let base_t = Mat::from_fn(n_sc, n_sc, |i, j| {
            if i == j {
                0.4 * (1.0 + (i % 7) as f64 * 0.05)
            } else if i.abs_diff(j) == 1 {
                0.15
            } else {
                0.0
            }
        });
        let eig_base = SymEig::factor_with_par(base_t.as_ref(), Par::Seq).unwrap();
        for &scale in &[1e-300_f64, 1e300, 1e308] {
            let scaled = Mat::from_fn(n_sc, n_sc, |i, j| base_t[(i, j)] * scale);
            let eig_s = SymEig::factor_with_par(scaled.as_ref(), Par::Seq).unwrap();
            let q = eig_s.eigenvectors();
            let qtq = gemm(q.transpose(), q, Par::Seq).unwrap();
            let ortho = frobenius_norm(
                Mat::from_fn(n_sc, n_sc, |i, j| {
                    qtq[(i, j)] - if i == j { 1.0 } else { 0.0 }
                })
                .as_ref(),
            )
            .unwrap();
            assert!(ortho <= 1e-13, "scale={scale:e}: ortho={ortho:.3e}");
            for k in 0..n_sc {
                let exp_ev = eig_base.eigenvalues()[k] * scale;
                let rel = (eig_s.eigenvalues()[k] - exp_ev).abs() / exp_ev.abs();
                assert!(rel <= 1e-12, "scale={scale:e}, k={k}: rel={rel:.3e}");
            }
        }

        // Subnormal `f64::from_bits(1)` (`2^-1074`) 2x2-tiled symmetric block matrix at `n = 128`.
        let min_sub = f64::from_bits(1);
        let a_sub = Mat::from_fn(128, 128, |i, j| if (i ^ 1) == j { min_sub } else { 0.0 });
        let eig_sub = SymEig::factor_with_par(a_sub.as_ref(), Par::Seq).unwrap();
        for &ev in &eig_sub.eigenvalues()[..64] {
            assert_eq!(ev, -min_sub);
        }
        for &ev in &eig_sub.eigenvalues()[64..] {
            assert_eq!(ev, min_sub);
        }

        // 600-decade multi-scale block-diagonal (`66` modes at `1e-300` + `66` modes at `1e300`, `n = 132`).
        let a_multi = Mat::from_fn(132, 132, |i, j| {
            if i < 66 && j < 66 {
                base_t[(i, j)] * 1e-300
            } else if i >= 66 && j >= 66 {
                base_t[(i, j)] * 1e300
            } else {
                0.0
            }
        });
        let eig_multi = SymEig::factor_with_par(a_multi.as_ref(), Par::Seq).unwrap();
        assert!(eig_multi.eigenvalues()[0] > 0.0 && eig_multi.eigenvalues()[0] < 1e-299);
        assert!(eig_multi.eigenvalues()[65] > 1e-301 && eig_multi.eigenvalues()[65] < 1e-299);
        assert!(eig_multi.eigenvalues()[66] > 1e299);

        // True eigenvalue overflow at `n = 128` fails closed with `Error::NumericalInstability`.
        let over = Mat::from_fn(128, 128, |_, _| 1.0e308);
        assert!(matches!(
            SymEig::factor(over.as_ref()),
            Err(Error::NumericalInstability { .. })
        ));

        // Weakly coupled graded unreduced tridiagonal (`n = 130`, `d_i` spanning `1e-200..1e187`
        // with nonzero `e_i` everywhere): verifies deflated poles retain exact unscaled `d_orig`
        // without flushing `1e-200` through the root node's `scale_shift`!
        let d_graded: Vec<f64> = (0..130_i32).map(|i| 10.0_f64.powi(-200 + 3 * i)).collect();
        let e_graded: Vec<f64> = (0..129)
            .map(|i| 0.1 * d_graded[i].sqrt() * d_graded[i + 1].sqrt())
            .collect();
        let mut d_g_dc = d_graded.clone();
        let mut e_g_dc = e_graded.clone();
        let mut q_g_dc = Mat::from_fn(130, 130, |i, j| if i == j { 1.0 } else { 0.0 });
        let mut ws_g = Workspace::new();
        tridiag_eig_dc(
            &mut d_g_dc,
            &mut e_g_dc,
            q_g_dc.as_mut(),
            Par::Seq,
            &mut ws_g,
            &mut Default::default(),
        )
        .unwrap();
        assert!(
            d_g_dc[0] > 0.5e-200 && d_g_dc[0] < 2.0e-200,
            "smallest graded mode flushed: {}",
            d_g_dc[0]
        );

        // `SymEig::nearest_psd_in_place` at `n = 136 >= 128` matches `SymEig::factor` (`tridiag_eig_dc`)
        // `project_psd`, preserves bitwise symmetry, and holds Workspace capacity constant.
        let a_indef_136 = Mat::from_fn(136, 136, |i, j| {
            let lo = i.min(j) as f64;
            let hi = i.max(j) as f64;
            if i == j {
                0.2
            } else {
                0.35 * (lo * 0.43 + hi * 0.61).cos()
            }
        });
        let proj_dc = SymEig::factor_with_par(a_indef_136.as_ref(), Par::Seq)
            .unwrap()
            .project_psd(1e-4)
            .unwrap();
        let mut work_psd = a_indef_136.clone();
        let mut ws_psd = Workspace::new();
        SymEig::nearest_psd_in_place(work_psd.as_mut(), 1e-4, &mut ws_psd).unwrap();
        let cap_psd = ws_psd.capacity_bytes();
        work_psd.as_mut().copy_from(a_indef_136.as_ref()).unwrap();
        ws_psd.reset();
        SymEig::nearest_psd_in_place(work_psd.as_mut(), 1e-4, &mut ws_psd).unwrap();
        assert_eq!(ws_psd.capacity_bytes(), cap_psd);
        let diff_psd = frobenius_norm(
            Mat::from_fn(136, 136, |i, j| work_psd[(i, j)] - proj_dc[(i, j)]).as_ref(),
        )
        .unwrap()
            / frobenius_norm(proj_dc.as_ref()).unwrap();
        assert!(
            diff_psd <= 1e-12,
            "nearest_psd vs dc project_psd diff={diff_psd:e}"
        );

        // 4. Strict 0-ULP (`to_bits()`) determinism across `Par::Seq`, `Par::Auto`, and `Par::Threads(4)` at `n = 160`.
        let n_det = 160_usize;
        let a_det = Mat::from_fn(n_det, n_det, |i, j| {
            let lo = i.min(j) as f64;
            let hi = i.max(j) as f64;
            ((lo * 0.51 + hi * 0.29).sin()) + 0.3 * ((lo * hi + 1.0) * 0.07).cos()
        });
        let eig_seq = SymEig::factor_with_par(a_det.as_ref(), Par::Seq).unwrap();
        let eig_auto = SymEig::factor_with_par(a_det.as_ref(), Par::Auto).unwrap();
        let eig_t4 = SymEig::factor_with_par(a_det.as_ref(), Par::Threads(4)).unwrap();
        for k in 0..n_det {
            assert_eq!(
                eig_seq.eigenvalues()[k].to_bits(),
                eig_auto.eigenvalues()[k].to_bits()
            );
            assert_eq!(
                eig_seq.eigenvalues()[k].to_bits(),
                eig_t4.eigenvalues()[k].to_bits()
            );
            for r in 0..n_det {
                assert_eq!(
                    eig_seq.eigenvectors()[(r, k)].to_bits(),
                    eig_auto.eigenvectors()[(r, k)].to_bits()
                );
                assert_eq!(
                    eig_seq.eigenvectors()[(r, k)].to_bits(),
                    eig_t4.eigenvectors()[(r, k)].to_bits()
                );
            }
        }

        // 5. Validation & eigenvalues-only `0 x 0` view coverage on `tridiag_eig_dc`.
        let mut ws = Workspace::new();
        let empty_q = MatMut::from_col_major_slice_mut(&mut [], 0, 0).unwrap();
        assert!(
            tridiag_eig_dc(
                &mut [],
                &mut [],
                empty_q,
                Par::Seq,
                &mut ws,
                &mut Default::default()
            )
            .is_ok()
        );

        let mut d_only: Vec<f64> = (0..70).map(|i| (i as f64) * 0.5).collect();
        let mut e_only = vec![0.25_f64; 69];
        let mut d_only_qr = d_only.clone();
        let mut e_only_qr = e_only.clone();
        tridiag_eig_dc(
            &mut d_only,
            &mut e_only,
            MatMut::from_col_major_slice_mut(&mut [], 0, 0).unwrap(),
            Par::Seq,
            &mut ws,
            &mut Default::default(),
        )
        .unwrap();
        tridiag_eig_qr(
            &mut d_only_qr,
            &mut e_only_qr,
            MatMut::from_col_major_slice_mut(&mut [], 0, 0).unwrap(),
        )
        .unwrap();
        for k in 0..70 {
            assert!((d_only[k] - d_only_qr[k]).abs() <= 1e-12);
        }

        let mut d_bad = [1.0, 2.0];
        let mut e_bad = [1.0, 2.0];
        assert!(matches!(
            tridiag_eig_dc(
                &mut d_bad,
                &mut e_bad,
                MatMut::from_col_major_slice_mut(&mut [], 0, 0).unwrap(),
                Par::Seq,
                &mut ws,
                &mut Default::default()
            ),
            Err(Error::DimensionMismatch { .. })
        ));
        let mut d_nan = [1.0, f64::NAN];
        let mut e_ok = [0.5];
        assert!(matches!(
            tridiag_eig_dc(
                &mut d_nan,
                &mut e_ok,
                MatMut::from_col_major_slice_mut(&mut [], 0, 0).unwrap(),
                Par::Seq,
                &mut ws,
                &mut Default::default()
            ),
            Err(Error::NonFiniteInput { .. })
        ));
    }
}
