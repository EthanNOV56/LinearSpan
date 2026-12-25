//! Cuppen Divide-and-Conquer real symmetric tridiagonal eigensolver with exact deflation,
//! shifted two-pole/exterior rational secular root finding, Gu–Eisenstat (1994) Löwner orthogonal
//! eigenvector reconstruction, and half-block BLAS-3 `gemm_into_with_frame` back-transformation
//! (`LAPACK dstedc` / `dlaed1`–`dlaed4` equivalent).
//!
//! The default for [`super::SymEig`] at $n \ge 128$, delegating leaf subproblems
//! ($m \le 32$) to [`super::tridiag_eig_qr`].

use linearspan_blas::{
    apply_givens_cols,
    blas3::{gemm_into_with_frame, gemm_workspace_bytes},
    givens_rotation,
};
use linearspan_core::{
    Error, Mat, MatMut, MatRef, Par, Result, Workspace, WorkspaceFrame, l2_norm,
    validate_finite_slice_named,
};

use super::PARALLEL_BASIS_MIN;
use super::qr_iter::{is_deflated_scale_free, sort_eigenpairs_in_place, tridiag_eig_qr};
use super::sbr_stage1::{reconstruct_gu_eisenstat_z, solve_secular_roots_dynamic};
use crate::{centered_spectrum_shift, ilog2_floor_pos, scale_by_pow2_exp};

/// Default order threshold for Cuppen divide and conquer.
pub(crate) const SYMEIG_DC_THRESHOLD: usize = 128;

/// Keep isolated blocks and graded recursive subproblems on QR up to this size.
pub(super) const DC_LEAF: usize = 32;

// Small balanced blocks benefit from further splitting. Keep graded blocks
// on QR to preserve small scales through the last levels of the tree.
pub(super) fn use_qr_leaf(d: &[f64], e: &[f64]) -> bool {
    d.len() <= 8
        || d.len() <= DC_LEAF && {
            let lo = d.iter().map(|v| v.abs()).fold(f64::INFINITY, f64::min);
            let hi = d.iter().chain(e).map(|v| v.abs()).fold(0.0, f64::max);
            lo <= hi * f64::EPSILON.sqrt()
        }
}

/// Maximum safeguarded rational secular iterations per eigenvalue before failing closed.
const MAX_SECULAR_ITERS: usize = 120;

// Root solves, reconstruction products and normalized columns all
// partition by independent outputs with the same reduction order.
pub(super) fn parallel_columns_min(par: Par) -> usize {
    let min = crate::spectral::MIN_SECULAR_COLS;
    if par.partition_budget() >= 4 {
        min / 2
    } else {
        min
    }
}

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

    #[inline]
    const fn to_u32(self) -> u32 {
        match self {
            Self::Top => 0,
            Self::Dense => 1,
            Self::Bot => 2,
        }
    }

    #[inline]
    const fn from_u32(code: u32) -> Self {
        match code {
            0 => Self::Top,
            2 => Self::Bot,
            _ => Self::Dense,
        }
    }
}

/// Shifted secular root $\hat{\lambda}_j = \delta_{\text{origin\_idx}} + \tau_j$ preserving full
/// 53-bit relative accuracy on $\hat{\lambda}_j - \delta_i = (\delta_{\text{origin\_idx}} - \delta_i) + \tau_j$.
#[derive(Debug, Clone, Copy)]
pub(super) struct SecularRoot {
    pub(super) origin_idx: usize,
    pub(super) tau: f64,
    pub(super) lam: f64,
}

#[inline]
pub(super) fn diff_from_pole(poles: &[f64], origin_idx: usize, tau: f64, i: usize) -> f64 {
    (poles[origin_idx] - poles[i]) + tau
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
pub(super) fn solve_secular_dlaed4(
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

// Two-way child forks handle 2-3 worker pools up to `FORK_LIMIT`.
// Four-or-more worker pools fork 4 grandchildren simultaneously up to
// `FORK_4WAY_LIMIT` (`896`) and run the two half-merges across all workers,
// keeping every worker active through recursive D&C levels with 0-ULP parity.
const FORK_LIMIT: usize = 2 * PARALLEL_BASIS_MIN;
const FORK_4WAY_LIMIT: usize = 4 * PARALLEL_BASIS_MIN;

const MERGE_F64_MULTIPLIER: usize = 12;
const MERGE_USIZE_MULTIPLIER: usize = 5;
const MERGE_U32_MULTIPLIER: usize = 2;

/// Exact [`Workspace`] byte footprint for one symmetric Cuppen D&C merge (`n1.max(n2) = m.div_ceil(2)`,
/// avoiding the `+1` row overshoot past `MC = 128` multiples on even powers of two).
pub(super) fn dc_merge_bytes(m: usize, active: usize, par: Par) -> Result<usize> {
    let overflow = || Error::AllocationFailed {
        bytes: usize::MAX,
        align: 64,
    };
    let perm = Workspace::bytes_for::<f64>(m.checked_mul(m).ok_or_else(overflow)?)?;
    let secular = Workspace::bytes_for::<f64>(active.checked_mul(active).ok_or_else(overflow)?)?;
    let gemm = gemm_workspace_bytes(m.div_ceil(2), active, active, par)?;
    secular
        .checked_add(perm)
        .and_then(|b| b.checked_add(gemm))
        .ok_or_else(overflow)
}

/// Exact [`Workspace`] byte footprint for one [`MergeView`] of capacity `cap`.
pub(super) fn merge_view_bytes(cap: usize) -> Result<usize> {
    let overflow = || Error::AllocationFailed {
        bytes: usize::MAX,
        align: 64,
    };
    let f64_b =
        Workspace::bytes_for::<f64>(cap.checked_mul(MERGE_F64_MULTIPLIER).ok_or_else(overflow)?)?;
    let usize_b = Workspace::bytes_for::<usize>(
        cap.checked_mul(MERGE_USIZE_MULTIPLIER)
            .ok_or_else(overflow)?,
    )?;
    let u32_b =
        Workspace::bytes_for::<u32>(cap.checked_mul(MERGE_U32_MULTIPLIER).ok_or_else(overflow)?)?;
    f64_b
        .checked_add(usize_b)
        .and_then(|b| b.checked_add(u32_b))
        .ok_or_else(overflow)
}

#[derive(Default)]
pub(crate) struct MergeScratch([MergeBuffers; 4]);

impl MergeScratch {
    pub(super) fn reserve(&mut self, n: usize, par: Par) -> Result<usize> {
        self.0[0].reserve(n)?;
        if !super::parallel_basis(n, par) {
            return Ok(1);
        }
        // An odd split assigns the extra column to the right child.
        let cap2 = n.div_ceil(2).min(PARALLEL_BASIS_MIN);
        self.0[1].reserve(cap2)?;
        if par.partition_budget() >= 4 {
            let cap4 = n.div_ceil(2).div_ceil(2).min(PARALLEL_BASIS_MIN);
            self.0[2].reserve(cap4)?;
            self.0[3].reserve(cap4)?;
            Ok(4)
        } else {
            Ok(2)
        }
    }
}

/// Owned backing vectors for one worker's D&C merge scratch inside [`SymEigBuffer`].
#[derive(Default)]
struct MergeBuffers {
    cap: usize,
    f64_buf: Vec<f64>,
    usize_buf: Vec<usize>,
    u32_buf: Vec<u32>,
}

impl MergeBuffers {
    fn reserve(&mut self, n: usize) -> Result<()> {
        use crate::reuse::resize;
        let cap = self.cap.max(n);
        resize(&mut self.f64_buf, cap * MERGE_F64_MULTIPLIER, 0.0)?;
        resize(&mut self.usize_buf, cap * MERGE_USIZE_MULTIPLIER, 0)?;
        resize(&mut self.u32_buf, cap * MERGE_U32_MULTIPLIER, 0)?;
        self.cap = cap;
        Ok(())
    }

    fn as_view(&mut self) -> MergeView<'_> {
        MergeView::from_raw_slices(
            self.cap,
            &mut self.f64_buf,
            &mut self.usize_buf,
            &mut self.u32_buf,
        )
    }
}

/// Borrowed slice-backed D&C merge scratch shared identically by [`SymEigBuffer`] and
/// zero-allocation [`WorkspaceFrame`] callers (`nearest_psd_in_place`).
struct MergeView<'a> {
    coupling: &'a mut [f64],
    merged_d: &'a mut [f64],
    merged_d_orig: &'a mut [f64],
    merged_z: &'a mut [f64],
    active_d: &'a mut [f64],
    active_d_orig: &'a mut [f64],
    active_z: &'a mut [f64],
    deflated_d: &'a mut [f64],
    poles: &'a mut [f64],
    roots_tau_lam: &'a mut [f64],
    z_hat: &'a mut [f64],
    merged_col: &'a mut [usize],
    active_col: &'a mut [usize],
    deflated_col: &'a mut [usize],
    roots_origin: &'a mut [usize],
    perm_act: &'a mut [usize],
    merged_origin: &'a mut [u32],
    active_origin: &'a mut [u32],
}

impl<'a> MergeView<'a> {
    fn from_raw_slices(
        cap: usize,
        f64_raw: &'a mut [f64],
        usize_raw: &'a mut [usize],
        u32_raw: &'a mut [u32],
    ) -> Self {
        let (coupling, rest_f) = f64_raw.split_at_mut(cap);
        let (merged_d, rest_f) = rest_f.split_at_mut(cap);
        let (merged_d_orig, rest_f) = rest_f.split_at_mut(cap);
        let (merged_z, rest_f) = rest_f.split_at_mut(cap);
        let (active_d, rest_f) = rest_f.split_at_mut(cap);
        let (active_d_orig, rest_f) = rest_f.split_at_mut(cap);
        let (active_z, rest_f) = rest_f.split_at_mut(cap);
        let (deflated_d, rest_f) = rest_f.split_at_mut(cap);
        let (poles, rest_f) = rest_f.split_at_mut(cap);
        let (roots_tau_lam, rest_f) = rest_f.split_at_mut(2 * cap);
        let (z_hat, _) = rest_f.split_at_mut(cap);

        let (merged_col, rest_u) = usize_raw.split_at_mut(cap);
        let (active_col, rest_u) = rest_u.split_at_mut(cap);
        let (deflated_col, rest_u) = rest_u.split_at_mut(cap);
        let (roots_origin, rest_u) = rest_u.split_at_mut(cap);
        let (perm_act, _) = rest_u.split_at_mut(cap);

        let (merged_origin, rest_o) = u32_raw.split_at_mut(cap);
        let (active_origin, _) = rest_o.split_at_mut(cap);

        Self {
            coupling,
            merged_d,
            merged_d_orig,
            merged_z,
            active_d,
            active_d_orig,
            active_z,
            deflated_d,
            poles,
            roots_tau_lam,
            z_hat,
            merged_col,
            active_col,
            deflated_col,
            roots_origin,
            perm_act,
            merged_origin,
            active_origin,
        }
    }

    fn from_frame(frame: WorkspaceFrame<'a>, cap: usize) -> Result<(Self, WorkspaceFrame<'a>)> {
        let (f64_raw, frame) = frame.try_alloc::<f64>(cap * MERGE_F64_MULTIPLIER)?;
        let (usize_raw, frame) = frame.try_alloc::<usize>(cap * MERGE_USIZE_MULTIPLIER)?;
        let (u32_raw, frame) = frame.try_alloc::<u32>(cap * MERGE_U32_MULTIPLIER)?;
        Ok((
            Self::from_raw_slices(cap, f64_raw, usize_raw, u32_raw),
            frame,
        ))
    }
}

/// Apply Dongarra–Sorensen rank-1 midpoint tearing to `(d, e)`, clamping `theta` by `|beta|` so
/// graded/SPD matrices preserve scale matching while indefinite matrices with a near-zero split
/// diagonal never suffer artificial norm inflation.
#[inline]
pub(super) fn tear_tridiag_mid(d: &mut [f64], e: &mut [f64]) -> (usize, f64, f64) {
    let n1 = d.len() / 2;
    let beta = e[n1 - 1];
    e[n1 - 1] = 0.0;
    if beta == 0.0 {
        return (n1, 0.0, 1.0);
    }
    let abs_beta = beta.abs();
    let a_left = d[n1 - 1].abs();
    let a_right = d[n1].abs();
    let theta = if a_left > 0.0 && a_right > 0.0 && a_left != a_right {
        let lo = (abs_beta / a_right.max(abs_beta)).max(crate::pow2_f64(-64));
        let hi = if a_left <= abs_beta {
            1.0
        } else if a_left * crate::pow2_f64(-64) >= abs_beta {
            crate::pow2_f64(64)
        } else {
            (a_left / abs_beta).min(crate::pow2_f64(64))
        };
        (a_left.sqrt() / a_right.sqrt()).clamp(lo, hi)
    } else {
        1.0
    };
    d[n1 - 1] -= theta * abs_beta;
    d[n1] -= abs_beta / theta;
    (n1, beta, theta)
}

/// Merge two solved child blocks `0..n1` and `n1..m` after rank-1 tearing `(beta, theta)`.
#[allow(
    clippy::too_many_arguments,
    reason = "Internal Cuppen D&C merge kernel takes split offset, rank-1 tear parameters, and scratch views."
)]
fn merge_dc_halves(
    d: &mut [f64],
    mut z_out: MatMut<'_, f64>,
    n1: usize,
    beta: f64,
    theta: f64,
    par: Par,
    frame: WorkspaceFrame<'_>,
    buf: &mut MergeView<'_>,
) -> Result<()> {
    let m = d.len();
    let n2 = m - n1;
    if beta == 0.0 {
        return sort_eigenpairs_in_place(d, z_out);
    }

    // Form raw rank-1 coupling vector `u = [w1 * Q_1[n1 - 1, :]^T; w2 * Q_2[0, :]^T]`
    // (`w1 = s1 * sqrt(theta)`, `w2 = 1 / sqrt(theta)`, `w1 * w2 = s1`).
    let s1 = if beta >= 0.0 { 1.0 } else { -1.0 };
    let sqrt_theta = theta.sqrt();
    let w1 = s1 * sqrt_theta;
    let w2 = 1.0 / sqrt_theta;

    let u_raw = &mut buf.coupling[..m];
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
    let mut m_idx = 0_usize;
    let (mut i1, mut i2) = (0_usize, n1);
    while i1 < n1 && i2 < m {
        let d1_s = scale_by_pow2_exp(d[i1], scale_shift);
        let d2_s = scale_by_pow2_exp(d[i2], scale_shift);
        if d1_s <= d2_s {
            buf.merged_d[m_idx] = d1_s;
            buf.merged_d_orig[m_idx] = d[i1];
            buf.merged_z[m_idx] = u_raw[i1];
            buf.merged_col[m_idx] = i1;
            buf.merged_origin[m_idx] = ColOrigin::Top.to_u32();
            i1 += 1;
        } else {
            buf.merged_d[m_idx] = d2_s;
            buf.merged_d_orig[m_idx] = d[i2];
            buf.merged_z[m_idx] = u_raw[i2];
            buf.merged_col[m_idx] = i2;
            buf.merged_origin[m_idx] = ColOrigin::Bot.to_u32();
            i2 += 1;
        }
        m_idx += 1;
    }
    while i1 < n1 {
        buf.merged_d[m_idx] = scale_by_pow2_exp(d[i1], scale_shift);
        buf.merged_d_orig[m_idx] = d[i1];
        buf.merged_z[m_idx] = u_raw[i1];
        buf.merged_col[m_idx] = i1;
        buf.merged_origin[m_idx] = ColOrigin::Top.to_u32();
        i1 += 1;
        m_idx += 1;
    }
    while i2 < m {
        buf.merged_d[m_idx] = scale_by_pow2_exp(d[i2], scale_shift);
        buf.merged_d_orig[m_idx] = d[i2];
        buf.merged_z[m_idx] = u_raw[i2];
        buf.merged_col[m_idx] = i2;
        buf.merged_origin[m_idx] = ColOrigin::Bot.to_u32();
        i2 += 1;
        m_idx += 1;
    }

    // `dlaed2` exact deflation:
    // 1. Type-1 tiny `|z_i|` (`rho * |z_i| <= tol`),
    // 2. Type-2 Givens deflation of close/repeated poles (`|c * s * (d_curr - d_prev)| <= tol`),
    //    applying the corresponding plane rotation immediately to columns of `z_out`.
    let max_z = buf.merged_z[..m]
        .iter()
        .fold(0.0_f64, |acc, &zv| acc.max(zv.abs()));
    let norm_est = buf.merged_d[0]
        .abs()
        .max(buf.merged_d[m - 1].abs())
        .max(rho_scaled * max_z);
    let tol = 8.0 * f64::EPSILON * norm_est;

    let mut k = 0_usize;
    let mut def_len = 0_usize;

    for idx in 0..m {
        let mut item_d = buf.merged_d[idx];
        let mut item_d_orig = buf.merged_d_orig[idx];
        let mut item_z = buf.merged_z[idx];
        let item_col = buf.merged_col[idx];
        let mut item_origin = ColOrigin::from_u32(buf.merged_origin[idx]);

        if rho_scaled * item_z.abs() <= tol {
            buf.deflated_d[def_len] = item_d_orig;
            buf.deflated_col[def_len] = item_col;
            def_len += 1;
            continue;
        }
        if k > 0 {
            let prev_idx = k - 1;
            let prev_d = buf.active_d[prev_idx];
            let prev_d_orig = buf.active_d_orig[prev_idx];
            let prev_z = buf.active_z[prev_idx];
            let prev_col = buf.active_col[prev_idx];
            let prev_origin = ColOrigin::from_u32(buf.active_origin[prev_idx]);

            let (c_g, s_g, r) = givens_rotation(item_z, prev_z);
            let off_err = (c_g * s_g * (item_d - prev_d)).abs();
            if off_err <= tol {
                apply_givens_cols(z_out.reborrow_mut(), prev_col, item_col, c_g, -s_g)?;
                let c2 = c_g * c_g;
                let s2 = s_g * s_g;
                buf.deflated_d[def_len] = c2 * prev_d_orig + s2 * item_d_orig;
                buf.deflated_col[def_len] = prev_col;
                def_len += 1;

                item_d = s2 * prev_d + c2 * item_d;
                item_d_orig = s2 * prev_d_orig + c2 * item_d_orig;
                item_z = r;
                item_origin = prev_origin.merge(item_origin);
                buf.active_d[prev_idx] = item_d;
                buf.active_d_orig[prev_idx] = item_d_orig;
                buf.active_z[prev_idx] = item_z;
                buf.active_col[prev_idx] = item_col;
                buf.active_origin[prev_idx] = item_origin.to_u32();
                continue;
            }
        }
        buf.active_d[k] = item_d;
        buf.active_d_orig[k] = item_d_orig;
        buf.active_z[k] = item_z;
        buf.active_col[k] = item_col;
        buf.active_origin[k] = item_origin.to_u32();
        k += 1;
    }

    let (frame, _) = frame.try_split_bytes(dc_merge_bytes(m, k, par)?)?;
    let (q_storage, frame) = frame.try_alloc::<f64>(m * m)?;
    let (s_storage, mut gemm_frame) = frame.try_alloc::<f64>(k * k)?;
    let mut q_perm = MatMut::from_col_major_slice_mut(q_storage, m, m)?;
    // Preserve deflated columns before either half-block GEMM writes z_out.
    for off in 0..def_len {
        d[k + off] = buf.deflated_d[off];
        q_perm
            .reborrow_mut()
            .col_mut(k + off)?
            .copy_from(z_out.as_ref().col(buf.deflated_col[off])?)?;
    }

    if k > 0 {
        let poles = &mut buf.poles[..k];
        let z_act = &mut buf.coupling[..k];
        poles.copy_from_slice(&buf.active_d[..k]);
        z_act.copy_from_slice(&buf.active_z[..k]);

        // Renormalize `z_act` after Type-1 deflation so `||z_act||_2 == 1` exactly for `dlaed4`.
        let z_act_norm = l2_norm(z_act);
        let rho_eff = rho_scaled * (z_act_norm * z_act_norm);
        for zv in z_act.iter_mut() {
            *zv /= z_act_norm;
        }

        let roots_origin = &mut buf.roots_origin[..k];
        let roots_tau_lam = &mut buf.roots_tau_lam[..2 * k];
        solve_secular_roots_dynamic(
            poles,
            z_act,
            rho_eff,
            par,
            parallel_columns_min(par),
            roots_origin,
            roots_tau_lam,
            s_storage,
        )?;

        // Gu–Eisenstat (1994) Löwner reconstruction of `z_hat` and normalized secular matrix `S`.
        let z_hat = &mut buf.z_hat[..k];
        reconstruct_gu_eisenstat_z(
            poles,
            z_act,
            roots_origin,
            roots_tau_lam,
            rho_eff,
            z_hat,
            par,
        )?;

        // Partition active indices by `ColOrigin` (`Top`, `Dense`, `Bot`) so `Q_perm * S_perm`
        // executes via two half-height BLAS-3 GEMMs (`0..n1` and `n1..m`) in 1/2 the FLOPs!
        let active_origin = &buf.active_origin[..k];
        let perm_act = &mut buf.perm_act[..k];
        let mut p_len = 0_usize;
        for (idx, &code) in active_origin.iter().enumerate() {
            if ColOrigin::from_u32(code) == ColOrigin::Top {
                perm_act[p_len] = idx;
                p_len += 1;
            }
        }
        let k_top = p_len;
        for (idx, &code) in active_origin.iter().enumerate() {
            if ColOrigin::from_u32(code) == ColOrigin::Dense {
                perm_act[p_len] = idx;
                p_len += 1;
            }
        }
        let k_top_dense = p_len;
        for (idx, &code) in active_origin.iter().enumerate() {
            if ColOrigin::from_u32(code) == ColOrigin::Bot {
                perm_act[p_len] = idx;
                p_len += 1;
            }
        }

        let roots_origin_ref = &*roots_origin;
        let roots_tau_lam_ref = &*roots_tau_lam;
        let perm_act_ref = &*perm_act;
        let src = z_out.as_ref();
        let src_cm = src.try_as_col_major_slice();
        let active_col_ref = &buf.active_col[..k];
        let min_cols = parallel_columns_min(par);
        let max_by_frame = gemm_frame.remaining_bytes() / Workspace::bytes_for::<f64>(k)?.max(1);
        let parts = if cfg!(feature = "rayon") && k >= min_cols && max_by_frame >= 2 {
            par.partition_budget().min(8).min(max_by_frame)
        } else {
            1
        };
        let gather_and_normalize = |start: usize,
                                    d_part: &mut [f64],
                                    s_part: &mut [f64],
                                    q_part: &mut [f64],
                                    col_vec: &mut [f64]|
         -> Result<()> {
            for ((j, (slot, s_col)), q_col) in d_part
                .iter_mut()
                .zip(s_part.chunks_exact_mut(k))
                .enumerate()
                .zip(q_part.chunks_exact_mut(m))
            {
                let g_j = start + j;
                let p_orig = poles[roots_origin_ref[g_j]];
                let tau_j = roots_tau_lam_ref[2 * g_j];
                let lam_j = roots_tau_lam_ref[2 * g_j + 1];
                let mut sq = 0.0_f64;
                for (cv, (&zi, &pi)) in col_vec[..k].iter_mut().zip(z_hat.iter().zip(poles.iter()))
                {
                    let v = -zi / ((p_orig - pi) + tau_j);
                    *cv = v;
                    sq = v.mul_add(v, sq);
                }
                let nrm = if sq > 1.0e-200 && sq < 1.0e200 {
                    sq.sqrt()
                } else {
                    l2_norm(&col_vec[..k])
                };
                if nrm == 0.0 || !nrm.is_finite() {
                    return Err(Error::NumericalInstability {
                        detail: "tridiag_eig_dc secular eigenvector normalization failed"
                            .to_owned(),
                    });
                }
                let inv_nrm = 1.0 / nrm;
                if inv_nrm.is_finite() && inv_nrm > 1.0e-200 {
                    for (dst, &i) in s_col.iter_mut().zip(perm_act_ref.iter()) {
                        *dst = col_vec[i] * inv_nrm;
                    }
                } else {
                    for (dst, &i) in s_col.iter_mut().zip(perm_act_ref.iter()) {
                        *dst = col_vec[i] / nrm;
                    }
                }
                *slot = scale_by_pow2_exp(lam_j, -scale_shift);

                let src_col = active_col_ref[perm_act_ref[g_j]];
                let lo = if g_j < k_top_dense { 0 } else { n1 };
                let hi = if g_j < k_top { n1 } else { m };
                if let Some(flat) = src_cm {
                    q_col[lo..hi].copy_from_slice(&flat[src_col * m + lo..src_col * m + hi]);
                } else {
                    MatMut::from_col_major_slice_mut(&mut q_col[lo..hi], hi - lo, 1)?
                        .copy_from(src.submatrix(lo, src_col, hi - lo, 1)?)?;
                }
            }
            Ok(())
        };

        if parts <= 1 {
            gather_and_normalize(
                0,
                &mut d[..k],
                &mut s_storage[..k * k],
                &mut q_storage[..m * k],
                &mut buf.merged_d[..k],
            )?;
        } else {
            type GatherJob<'a> = (
                usize,
                &'a mut [f64],
                &'a mut [f64],
                &'a mut [f64],
                &'a mut [f64],
            );
            let tmp_all = gemm_frame.reborrow().try_alloc::<f64>(parts * k)?.0;
            let mut jobs: [Option<GatherJob<'_>>; 8] = [const { None }; 8];
            let mut rem_d = &mut d[..k];
            let mut rem_s = &mut s_storage[..k * k];
            let mut rem_q = &mut q_storage[..m * k];
            let mut rem_t = tmp_all;
            let mut c_start = 0_usize;
            for (idx, job) in jobs[..parts].iter_mut().enumerate() {
                let w = k / parts + usize::from(idx < k % parts);
                let (d_p, next_d) = rem_d.split_at_mut(w);
                let (s_p, next_s) = rem_s.split_at_mut(w * k);
                let (q_p, next_q) = rem_q.split_at_mut(w * m);
                let (t_p, next_t) = rem_t.split_at_mut(k);
                *job = Some((c_start, d_p, s_p, q_p, t_p));
                (rem_d, rem_s, rem_q, rem_t) = (next_d, next_s, next_q, next_t);
                c_start += w;
            }
            crate::spectral::parallel_segments(par, &mut jobs[..parts], 2, |_, group| {
                for item in group.iter_mut() {
                    if let Some((st, d_p, s_p, q_p, t_p)) = item.take() {
                        gather_and_normalize(st, d_p, s_p, q_p, t_p)?;
                    }
                }
                Ok(())
            })?;
        }
        let s_perm_ref = MatRef::from_col_major_slice(&s_storage[..k * k], k, k)?;
        let q_perm_ref = MatRef::from_col_major_slice(&q_storage[..m * m], m, m)?;
        let k_dense_bot = k - k_top;
        let run_half_gemms = |mut z_part: MatMut<'_, f64>,
                              col_lo: usize,
                              width: usize,
                              g_par: Par,
                              mut w_f: WorkspaceFrame<'_>|
         -> Result<()> {
            if k_top_dense == 0 || k_top == k {
                z_part.fill(0.0);
            }
            if k_top_dense > 0 {
                let q_top = q_perm_ref.submatrix(0, 0, n1, k_top_dense)?;
                let s_top = s_perm_ref.submatrix(0, col_lo, k_top_dense, width)?;
                let out_top = z_part.reborrow_mut().subrows_mut(0, n1)?;
                gemm_into_with_frame(0.0, out_top, 1.0, q_top, s_top, g_par, w_f.reborrow())?;
            }
            if k_dense_bot > 0 {
                let q_bot = q_perm_ref.submatrix(n1, k_top, n2, k_dense_bot)?;
                let s_bot = s_perm_ref.submatrix(k_top, col_lo, k_dense_bot, width)?;
                let out_bot = z_part.subrows_mut(n1, n2)?;
                gemm_into_with_frame(0.0, out_bot, 1.0, q_bot, s_bot, g_par, w_f)?;
            }
            Ok(())
        };

        // Fuse `out_top` + `out_bot` across disjoint column slabs in one parallel launch.
        let mut nw = if cfg!(feature = "rayon") && k >= 68 {
            par.partition_budget().min(8).min(k / 17)
        } else {
            1
        };
        let mut per_w = 0_usize;
        while nw > 1 {
            let need = gemm_workspace_bytes(n1.max(n2), k.div_ceil(nw), k, Par::Seq)?;
            if need.saturating_mul(nw) <= gemm_frame.remaining_bytes() {
                per_w = need;
                break;
            }
            nw -= 1;
        }
        if nw > 1 {
            type HalfGemmJob<'a, 'f> = (usize, usize, MatMut<'a, f64>, WorkspaceFrame<'f>);
            let mut jobs: [Option<HalfGemmJob<'_, '_>>; 8] = [const { None }; 8];
            let mut rem_z = z_out.reborrow_mut().subcols_mut(0, k)?;
            let mut rem_f = gemm_frame.reborrow();
            let mut c_off = 0_usize;
            for (idx, slot) in jobs[..nw].iter_mut().enumerate() {
                let w = k / nw + usize::from(idx < k % nw);
                let (z_part, next_z) = rem_z.split_at_col_mut(w)?;
                let (w_f, next_f) = rem_f.try_split_bytes(per_w)?;
                *slot = Some((c_off, w, z_part, w_f));
                (rem_z, rem_f) = (next_z, next_f);
                c_off += w;
            }
            crate::spectral::parallel_segments(par, &mut jobs[..nw], 2, |_, group| {
                for item in group.iter_mut() {
                    if let Some((col_lo, width, z_part, w_f)) = item.take() {
                        run_half_gemms(z_part, col_lo, width, Par::Seq, w_f)?;
                    }
                }
                Ok(())
            })?;
        } else {
            let z_act = z_out.reborrow_mut().subcols_mut(0, k)?;
            run_half_gemms(z_act, 0, k, par, gemm_frame.reborrow())?;
        }
    }

    if k < m {
        let q_perm = MatRef::from_col_major_slice(&q_storage[..m * m], m, m)?;
        for col in k..m {
            z_out
                .reborrow_mut()
                .col_mut(col)?
                .copy_from(q_perm.col(col)?)?;
        }
    }
    sort_eigenpairs_in_place(d, z_out)
}

/// Recursively compute eigenvalues `d[0..m]` (sorted ascending) and orthogonal eigenvectors
/// `z_out` ($m \times m$) of an already-equilibrated unreduced symmetric tridiagonal matrix.
fn cuppen_dc_rec(
    d: &mut [f64],
    e: &mut [f64],
    mut z_out: MatMut<'_, f64>,
    par: Par,
    mut frame: WorkspaceFrame<'_>,
    views: &mut [MergeView<'_>],
) -> Result<()> {
    let m = d.len();
    if use_qr_leaf(d, e) {
        for i in 0..m {
            z_out[(i, i)] = 1.0;
        }
        return tridiag_eig_qr(d, e, z_out);
    }

    let (n1, beta, theta) = tear_tridiag_mid(d, e);
    let n2 = m - n1;

    // Solve top `n1 x n1` and bottom `n2 x n2` tridiagonal subproblems directly into the
    // diagonal blocks of `z_out` (`[Q_1, 0; 0, Q_2]`).
    {
        let (d1, d2) = d.split_at_mut(n1);
        let (e1, e_rest) = e.split_at_mut(n1 - 1);
        let e2 = &mut e_rest[1..];

        let (left_cols, right_cols) = z_out.reborrow_mut().split_at_col_mut(n1)?;
        let mut z1 = left_cols.subrows_mut(0, n1)?;
        let mut z2 = right_cols.subrows_mut(n1, n2)?;

        // When 4+ workers are available and neither child is a direct QR leaf, tear one
        // level deeper so all 4 grandchildren execute simultaneously across the 4 workers
        // and both level-1 merges then utilize the full worker pool (`0`-ULP identical to Seq).
        let fork_4way = if views.len() >= 4
            && par.partition_budget() >= 4
            && m < FORK_4WAY_LIMIT
            && super::parallel_basis(m, par)
            && !use_qr_leaf(d1, e1)
            && !use_qr_leaf(d2, e2)
        {
            let (n11, n21) = (n1 / 2, n2 / 2);
            let (n12, n22) = (n1 - n11, n2 - n21);
            let b11 = dc_merge_bytes(n11, n11, Par::Seq)?;
            let b12 = dc_merge_bytes(n12, n12, Par::Seq)?;
            let b21 = dc_merge_bytes(n21, n21, Par::Seq)?;
            let b22 = dc_merge_bytes(n22, n22, Par::Seq)?;
            let total = b11
                .checked_add(b12)
                .and_then(|s| s.checked_add(b21))
                .and_then(|s| s.checked_add(b22));
            total
                .filter(|&need| need <= frame.remaining_bytes())
                .map(|_| (b11, b12, b21))
        } else {
            None
        };

        if let Some((b11, b12, b21)) = fork_4way {
            let (n11, beta1, theta1) = tear_tridiag_mid(d1, e1);
            let n12 = n1 - n11;
            let (n21, beta2, theta2) = tear_tridiag_mid(d2, e2);
            let n22 = n2 - n21;

            {
                let (d11, d12) = d1.split_at_mut(n11);
                let (e11, e1_rest) = e1.split_at_mut(n11 - 1);
                let e12 = &mut e1_rest[1..];
                let (z1_left, z1_right) = z1.reborrow_mut().split_at_col_mut(n11)?;
                let z11 = z1_left.subrows_mut(0, n11)?;
                let z12 = z1_right.subrows_mut(n11, n12)?;

                let (d21, d22) = d2.split_at_mut(n21);
                let (e21, e2_rest) = e2.split_at_mut(n21 - 1);
                let e22 = &mut e2_rest[1..];
                let (z2_left, z2_right) = z2.reborrow_mut().split_at_col_mut(n21)?;
                let z21 = z2_left.subrows_mut(0, n21)?;
                let z22 = z2_right.subrows_mut(n21, n22)?;

                let (f11, rem) = frame.reborrow().try_split_bytes(b11)?;
                let (f12, rem) = rem.try_split_bytes(b12)?;
                let (f21, f22) = rem.try_split_bytes(b21)?;

                let (v11, rem_v) = views.split_at_mut(1);
                let (v12, rem_v) = rem_v.split_at_mut(1);
                let (v21, v22) = rem_v.split_at_mut(1);

                let mut jobs = [
                    (d11, e11, z11, f11, v11),
                    (d12, e12, z12, f12, v12),
                    (d21, e21, z21, f21, v21),
                    (d22, e22, z22, f22, v22),
                ];
                crate::spectral::parallel_segments(par, &mut jobs, 2, |_, group| {
                    for (d_sub, e_sub, z_sub, f_sub, v_sub) in group {
                        cuppen_dc_rec(
                            d_sub,
                            e_sub,
                            z_sub.reborrow_mut(),
                            Par::Seq,
                            f_sub.reborrow(),
                            v_sub,
                        )?;
                    }
                    Ok(())
                })?;
            }

            merge_dc_halves(
                d1,
                z1,
                n11,
                beta1,
                theta1,
                par,
                frame.reborrow(),
                &mut views[0],
            )?;
            merge_dc_halves(
                d2,
                z2,
                n21,
                beta2,
                theta2,
                par,
                frame.reborrow(),
                &mut views[0],
            )?;
        } else {
            let split_2way = if views.len() > 1 && m < FORK_LIMIT && super::parallel_basis(m, par) {
                let left = dc_merge_bytes(n1, n1, Par::Seq)?;
                let right = dc_merge_bytes(n2, n2, Par::Seq)?;
                (left.saturating_add(right) <= frame.remaining_bytes()).then_some(left)
            } else {
                None
            };
            if let Some(bytes) = split_2way {
                let (f1, f2) = frame.reborrow().try_split_bytes(bytes)?;
                let (v1, v2) = views.split_at_mut(1);
                let mut jobs = [(d1, e1, z1, f1, v1), (d2, e2, z2, f2, v2)];
                crate::spectral::parallel_segments(par, &mut jobs, 2, |_, group| {
                    for (d_sub, e_sub, z_sub, f_sub, v_sub) in group {
                        cuppen_dc_rec(
                            d_sub,
                            e_sub,
                            z_sub.reborrow_mut(),
                            Par::Seq,
                            f_sub.reborrow(),
                            v_sub,
                        )?;
                    }
                    Ok(())
                })?;
            } else {
                cuppen_dc_rec(d1, e1, z1, par, frame.reborrow(), views)?;
                cuppen_dc_rec(d2, e2, z2, par, frame.reborrow(), views)?;
            }
        }
    }

    merge_dc_halves(d, z_out, n1, beta, theta, par, frame, &mut views[0])
}

enum DcArena<'a> {
    Ws(&'a mut Workspace),
    Frame(WorkspaceFrame<'a>),
}

impl DcArena<'_> {
    fn try_scope(&mut self, bytes: usize) -> Result<WorkspaceFrame<'_>> {
        match self {
            Self::Ws(ws) => ws.try_scope(bytes),
            Self::Frame(frame) => Ok(frame.reborrow().try_split_bytes(bytes)?.0),
        }
    }
}

/// Total [`Workspace`] bytes needed by [`tridiag_eig_dc_ws_only`] (carving `1..=4` [`MergeView`]s
/// plus `merge_bytes` from a single arena allocation without allocating `MergeScratch` `Vec`s).
pub(super) fn dc_ws_only_bytes(n: usize, par: Par) -> Result<usize> {
    let overflow = || Error::AllocationFailed {
        bytes: usize::MAX,
        align: 64,
    };
    let mut total = dc_merge_bytes(n, n, par)?;
    if n <= DC_LEAF {
        return Ok(total);
    }
    total = total
        .checked_add(merge_view_bytes(n)?)
        .ok_or_else(overflow)?;
    if super::parallel_basis(n, par) {
        let cap2 = n.div_ceil(2).min(PARALLEL_BASIS_MIN);
        total = total
            .checked_add(merge_view_bytes(cap2)?)
            .ok_or_else(overflow)?;
        if par.partition_budget() >= 4 {
            let cap4 = n.div_ceil(2).div_ceil(2).min(PARALLEL_BASIS_MIN);
            let two_c4 = merge_view_bytes(cap4)?
                .checked_mul(2)
                .ok_or_else(overflow)?;
            total = total.checked_add(two_c4).ok_or_else(overflow)?;
        }
    }
    Ok(total)
}

/// Owned-factorization Cuppen D&C entry point carving all [`MergeView`]s directly out of `ws`
/// (`0` temporary `MergeScratch` heap `Vec` allocations).
pub(super) fn tridiag_eig_dc_ws_only(
    d: &mut [f64],
    e: &mut [f64],
    q: MatMut<'_, f64>,
    par: Par,
    ws: &mut Workspace,
) -> Result<()> {
    let n = d.len();
    if n <= DC_LEAF {
        return tridiag_eig_dc_core(d, e, q, par, DcArena::Ws(ws), &mut [], true);
    }
    let frame = ws.try_scope(dc_ws_only_bytes(n, par)?)?;
    let (v0, rest) = MergeView::from_frame(frame, n)?;
    if !super::parallel_basis(n, par) {
        return tridiag_eig_dc_core(d, e, q, par, DcArena::Frame(rest), &mut [v0], true);
    }
    let cap2 = n.div_ceil(2).min(PARALLEL_BASIS_MIN);
    let (v1, rest) = MergeView::from_frame(rest, cap2)?;
    if par.partition_budget() >= 4 {
        let cap4 = n.div_ceil(2).div_ceil(2).min(PARALLEL_BASIS_MIN);
        let (v2, rest) = MergeView::from_frame(rest, cap4)?;
        let (v3, rest) = MergeView::from_frame(rest, cap4)?;
        tridiag_eig_dc_core(
            d,
            e,
            q,
            par,
            DcArena::Frame(rest),
            &mut [v0, v1, v2, v3],
            true,
        )
    } else {
        tridiag_eig_dc_core(d, e, q, par, DcArena::Frame(rest), &mut [v0, v1], true)
    }
}

/// Zero-heap-allocation Cuppen Divide-and-Conquer solver operating entirely inside an
/// existing [`WorkspaceFrame`] (used by [`super::SymEig::nearest_psd_in_place`]).
pub(super) fn tridiag_eig_dc_with_frame(
    d: &mut [f64],
    e: &mut [f64],
    q: MatMut<'_, f64>,
    frame: WorkspaceFrame<'_>,
) -> Result<()> {
    let n = d.len();
    if n <= DC_LEAF {
        return tridiag_eig_dc_core(d, e, q, Par::Seq, DcArena::Frame(frame), &mut [], false);
    }
    let (view, rest) = MergeView::from_frame(frame, n)?;
    tridiag_eig_dc_core(d, e, q, Par::Seq, DcArena::Frame(rest), &mut [view], false)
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
    q: MatMut<'_, f64>,
    par: Par,
    ws: &mut Workspace,
    scratch: &mut MergeScratch,
) -> Result<()> {
    let n = d.len();
    if n <= DC_LEAF {
        return tridiag_eig_dc_core(d, e, q, par, DcArena::Ws(ws), &mut [], false);
    }
    let slots = scratch.reserve(n, par)?;
    let [b0, b1, b2, b3] = &mut scratch.0;
    let mut views = [b0.as_view(), b1.as_view(), b2.as_view(), b3.as_view()];
    tridiag_eig_dc_core(d, e, q, par, DcArena::Ws(ws), &mut views[..slots], false)
}

fn tridiag_eig_dc_core(
    d: &mut [f64],
    e: &mut [f64],
    mut q: MatMut<'_, f64>,
    par: Par,
    mut arena: DcArena<'_>,
    views: &mut [MergeView<'_>],
    only_first_panel_dirty: bool,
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
        if only_first_panel_dirty {
            let dirty_cols = super::tridiag::SYMEIG_NB.min(n);
            q.reborrow_mut().subcols_mut(0, dirty_cols)?.fill(0.0);
        } else if n > super::tridiag::PARALLEL_SYMV_MIN
            && let Some(values) = q.try_as_col_major_slice_mut()
        {
            crate::spectral::parallel_segments(par, values, 1, |_, slab| {
                slab.fill(0.0);
                Ok(())
            })?;
        } else {
            q.fill(0.0);
        }
        for i in 0..n {
            q[(i, i)] = 1.0;
        }
    }
    if n <= DC_LEAF {
        return tridiag_eig_qr(d, e, q);
    }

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

        let frame = arena.try_scope(dc_merge_bytes(b_len, b_len, par)?)?;
        if want_q {
            let z_blk = q.reborrow_mut().submatrix_mut(l, l, b_len, b_len)?;
            cuppen_dc_rec(&mut d[l..=m], &mut e[l..m], z_blk, par, frame, views)?;
        } else {
            let mut z_blk = Mat::<f64>::try_zeros(b_len, b_len)?;
            cuppen_dc_rec(
                &mut d[l..=m],
                &mut e[l..m],
                z_blk.as_mut(),
                par,
                frame,
                views,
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
