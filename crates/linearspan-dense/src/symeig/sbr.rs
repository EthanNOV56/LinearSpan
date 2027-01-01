//! Two-stage Successive Band Reduction (SBR) for real symmetric matrices:
//!
//! - **Stage 1 (`sy2sb`):** Level-3 BLAS reduction from dense lower-triangular symmetric storage
//!   to symmetric lower band form of semi-bandwidth $b$ using panel QR, tiled lower-only symmetric
//!   products ($Z^\top = V^\top M_{\text{lower}}$, strict upper triangle unread/untouched), and
//!   compact-WY rank-$2b$ trailing updates.
//! - **Stage 2 (`sb2st`):** Cache-resident bulge chasing from symmetric band width $b$ to
//!   tridiagonal $(d, e)$ inside unit-row-stride skew-band `MatMut::from_strided_slice_mut` views
//!   (`row_stride = 1`, `col_stride = 2b - 1`), parallelized across deterministic anti-diagonal
//!   parallelogram macro-tiles (`W = 4 * strip + q`) over disjoint `&mut` column slices (`0`-ULP
//!   identical across `1T == 2T == 4T == 8T`).
//! - **Back-transformation (`accumulate_sbr_q_in_place`):** Constant-step strip tiles of width
//!   $m_b = 8$ ($\le \text{SMALL\_DIM\_MAX} = 16$) hoisting $(U_{\text{tile}} = V_{\text{tile}} T_{\text{tile}}, V_{\text{tile}}^\top)$
//!   outside the `WY_SLAB` loop and fused with Stage-1 `WY1` in a single parallel column-slab pass.
//! - **Values-only fast path (`symeig_values_only_into`):** Skips Stage-2 reflector storage and
//!   `WY1`/`WY2` completely, activating 2-stage SBR at $N \ge 768$ while preserving extreme-scale
//!   power-of-two equilibration, $2 \times 2$ hidden-low-part certification, Sturm leading-minor
//!   certification, and modular prime rank witnesses.

use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

use crate::reuse::resize;
use crate::spectral::{checked_reflector, parallel_segments};
use linearspan_blas::blas1::{ordered_dot, with_fma};
use linearspan_blas::blas2::{gemv_panel_into, symv_lower_panel_into};
use linearspan_blas::blas3::gemm_workspace_bytes;
use linearspan_blas::{axpy, householder_reflector};
use linearspan_core::{
    Error, MatMut, MatRef, Par, Result, Workspace, WorkspaceFrame, execute_chunks,
};

pub(super) use super::sbr_stage1::{dc_values_only_frame_bytes, tridiag_eig_dc_values_only};
pub(crate) use super::sbr_stage1::{sy2sb_frame_bytes, sy2sb_with_frame};
use super::tridiag::sbr_gemm_with_frame as gemm_into_with_frame;
use super::{SymEigBuffer, tridiag_eig_qr};

const MAX_OWNED_SYMEIG_BUFFER_BYTES: usize = 16 * 1024 * 1024;

pub(super) fn with_owned_symeig_scratch<R>(
    f: impl FnOnce(&mut SymEigBuffer, &mut Workspace) -> Result<R>,
) -> Result<R> {
    std::thread_local! {
        static CACHE: core::cell::RefCell<SymEigBuffer> =
            core::cell::RefCell::new(SymEigBuffer::new());
    }
    struct Reset<'a>(&'a mut SymEigBuffer);
    impl Drop for Reset<'_> {
        fn drop(&mut self) {
            self.0.trim_owned_scratch(MAX_OWNED_SYMEIG_BUFFER_BYTES);
        }
    }
    linearspan_core::arena::with_tls_workspace(|ws| {
        CACHE.with(|cell| {
            if let Ok(mut guard) = cell.try_borrow_mut() {
                let clean = Reset(&mut guard);
                f(clean.0, ws)
            } else {
                f(&mut SymEigBuffer::new(), ws)
            }
        })
    })
}

/// Strict dimension-only crossover gating full-eigenvector 2-stage SBR ($N \ge 4096$, where the
/// $64\text{ MiB}$ symmetric lower triangle spills L3 cache). Strictly independent of [`Par`] so
/// `1T == NT` remains `0`-ULP identical and $N \le 2048$ incurs zero regression.
pub(crate) const SYMEIG_SBR_FULL_THRESHOLD: usize = 4096;

/// Dimension-only crossover gating values-only 2-stage SBR ($c_{\text{wy}} = 0$, $N \ge 768$).
/// Below $N = 768$, the symmetric lower triangle ($\le 2.25\text{ MiB}$) fits inside per-core L2/L3
/// slice cache so 1-stage `dsytrd` avoids Stage-2's $6 b N^2$ bulge-chasing overhead.
#[allow(
    dead_code,
    reason = "Wave 3a values-only path wrapped publicly in Wave 3b."
)]
pub(crate) const SYMEIG_SBR_VALUES_THRESHOLD: usize = 768;

/// Semi-bandwidth $b$ for large-$N$ ($N \ge 1024$) Stage-1 band reduction (`ldab = 2 * b = 64`,
/// giving odd skew-band column stride `63` free of cache-set aliasing).
#[cfg(not(miri))]
pub(crate) const SBR_B_LARGE: usize = 32;
#[cfg(miri)]
pub(crate) const SBR_B_LARGE: usize = 16;

/// Semi-bandwidth $b$ for moderate-$N$ ($256 \le N < 1024$) values-only 2-stage SBR, halving
/// Stage-2 $6 b N^2$ bulge-chasing FLOPs while keeping Stage-1 `syr2k` depth $2b = 32$.
#[cfg(not(miri))]
#[allow(
    dead_code,
    reason = "Wave 3a values-only path wrapped publicly in Wave 3b."
)]
const SBR_B_MED: usize = 16;
#[cfg(miri)]
#[allow(
    dead_code,
    reason = "Wave 3a values-only path wrapped publicly in Wave 3b."
)]
const SBR_B_MED: usize = 8;

/// Sweep-strip width $m_b = 8$ (`<= SMALL_DIM_MAX = 16`) for Stage-2 wavefront macro-tiles and
/// zero-pack direct AVX2 two-GEMM `WY2` back-transformation.
pub(crate) const SBR_MB: usize = 8;

/// Maximum `rows_tile <= SBR_B_LARGE + SBR_MB - 1` for stack-hoisted `(U_tile, VT_tile)` buffers.
const MAX_TILE_ROWS: usize = SBR_B_LARGE + SBR_MB;

/// Maximum concurrent disjoint tiles dispatched per wavefront batch without heap allocation.
const WAVE_BATCH_CAP: usize = 64;

/// Minimum concurrent disjoint wavefront macro-tiles and step-square work (`count >= 3` and
/// `count * mw * wave_h * b^2 >= 98_304`) before spawning across Rayon workers; smaller wavefronts
/// run inline with zero barrier overhead and `0`-ULP identical results.
const MIN_PAR_WAVE_TILES: usize = 3;
const MIN_PAR_WAVE_STEP_WORK: usize = 98_304;

/// Column slab width for fused `WY2` + `WY1` eigenvector accumulation.
const WY_SLAB: usize = 192;

/// Maximum worker partitions for fused `WY2` + `WY1` slab execution.
const MAX_WY_WORKERS: usize = 8;

/// Build the upper-triangular $k \times k$ compact-WY factor $T$ (`dlarft`, column-major) for a
/// column-major unit-lower-trapezoidal reflector panel `v` ($m \times k$, $k \le 64$) using stack
/// scratch only (`0` workspace bytes).
pub(crate) fn build_panel_wy_t(
    v: MatRef<'_, f64>,
    taus: &[f64],
    t_col_major: &mut [f64],
) -> Result<()> {
    let m = v.nrows();
    let k = taus.len();
    t_col_major[..k * k].fill(0.0);
    let mut z = [0.0_f64; 64];
    for j in 0..k {
        let tau_j = taus[j];
        t_col_major[j * k + j] = tau_j;
        if j == 0 || tau_j == 0.0 {
            continue;
        }
        for (r, slot) in z.iter_mut().enumerate().take(j) {
            *slot = -tau_j * v[(j, r)];
        }
        if j + 1 < m {
            let v_bot_left = v.submatrix(j + 1, 0, m - j - 1, j)?;
            let v_col = v.col(j)?;
            let v_slice = v_col
                .try_as_col_major_slice()
                .ok_or_else(|| Error::InvalidInput {
                    detail: "build_panel_wy_t requires column-major panel".to_owned(),
                })?;
            gemv_panel_into(
                1.0,
                &mut z[..j],
                -tau_j,
                v_bot_left.transpose(),
                &v_slice[j + 1..m],
            )?;
        }
        with_fma(
            #[inline(always)]
            || {
                for (c, &zc) in z.iter().enumerate().take(j) {
                    for r in 0..=c {
                        t_col_major[j * k + r] =
                            zc.mul_add(t_col_major[c * k + r], t_col_major[j * k + r]);
                    }
                }
            },
        );
    }
    Ok(())
}

/// Rank-1 column-major panel update $A \leftarrow A + \alpha x y^\top$ without per-call full-view
/// finiteness scans on skew-band strided submatrices.
#[inline]
pub(crate) fn ger_panel_col_major(
    alpha: f64,
    x: &[f64],
    y: &[f64],
    mut a: MatMut<'_, f64>,
) -> Result<()> {
    let (m, n) = a.shape();
    if alpha == 0.0 || m == 0 || n == 0 {
        return Ok(());
    }
    with_fma(
        #[inline(always)]
        || {
            let mut j = 0_usize;
            while j + 4 <= n {
                if let Some([c0, c1, c2, c3]) = a.col_slices_4_mut(0, j, m) {
                    let (a0, a1, a2, a3) = (
                        alpha * y[j],
                        alpha * y[j + 1],
                        alpha * y[j + 2],
                        alpha * y[j + 3],
                    );
                    for ((((d0, d1), d2), d3), &xi) in c0
                        .iter_mut()
                        .zip(c1.iter_mut())
                        .zip(c2.iter_mut())
                        .zip(c3.iter_mut())
                        .zip(x.iter())
                    {
                        *d0 = a0.mul_add(xi, *d0);
                        *d1 = a1.mul_add(xi, *d1);
                        *d2 = a2.mul_add(xi, *d2);
                        *d3 = a3.mul_add(xi, *d3);
                    }
                    j += 4;
                } else {
                    break;
                }
            }
            while j < n {
                let aj = alpha * y[j];
                if aj != 0.0 {
                    let col = a
                        .col_slice_mut(0, j, m)
                        .ok_or_else(|| Error::InvalidInput {
                            detail: "ger_panel_col_major requires unit-row-stride view".to_owned(),
                        })?;
                    for (d, &xi) in col.iter_mut().zip(x.iter()) {
                        *d = aj.mul_add(xi, *d);
                    }
                }
                j += 1;
            }
            Ok(())
        },
    )
}

/// Maximum safeguarded rational secular iterations per eigenvalue before failing closed.
const MAX_SECULAR_ITERS: usize = 120;
const MAX_ROOT_WORKERS: usize = 8;
const MAX_ROOT_STRIPS: usize = 128;

/// Shifted secular root $\hat{\lambda}_j = \delta_{\text{origin\_idx}} + \tau_j$ preserving full
/// 53-bit relative accuracy on $\hat{\lambda}_j - \delta_i = (\delta_{\text{origin\_idx}} - \delta_i) + \tau_j$.
#[derive(Debug, Clone, Copy)]
pub(super) struct SecularRoot {
    pub(super) origin_idx: usize,
    pub(super) tau: f64,
    pub(super) lam: f64,
}

#[inline]
fn secular_side_origin(poles: &[f64], weights: &[f64], pole_orig: f64, tau: f64) -> (f64, f64) {
    let weights = &weights[..poles.len()];
    with_fma(
        #[inline(always)]
        || {
            let (p_chunks, p_tail) = poles.as_chunks::<4>();
            let (w_chunks, w_tail) = weights.as_chunks::<4>();
            let mut value = [0.0_f64; 4];
            let mut derivative = [0.0_f64; 4];
            for (pc, wc) in p_chunks.iter().zip(w_chunks) {
                for l in 0..4 {
                    let ratio = wc[l] / ((pc[l] - pole_orig) - tau);
                    value[l] = ratio.mul_add(wc[l], value[l]);
                    derivative[l] = ratio.mul_add(ratio, derivative[l]);
                }
            }
            let sum = |a: [f64; 4]| (a[0] + a[1]) + (a[2] + a[3]);
            let (mut value, mut derivative) = (sum(value), sum(derivative));
            for (&p, &w) in p_tail.iter().zip(w_tail) {
                let ratio = w / ((p - pole_orig) - tau);
                value = ratio.mul_add(w, value);
                derivative = ratio.mul_add(ratio, derivative);
            }
            (value, derivative)
        },
    )
}

#[inline]
fn eval_secular_origin(
    poles: &[f64],
    z: &[f64],
    pole_orig: f64,
    rho_inv: f64,
    j: usize,
    tau: f64,
) -> (f64, f64, f64, f64, f64, f64) {
    let mid = j + 1;
    let (psi, dpsi) = secular_side_origin(&poles[..mid], &z[..mid], pole_orig, tau);
    let (phi, dphi) = secular_side_origin(&poles[mid..], &z[mid..], pole_orig, tau);

    let pos = rho_inv + phi;
    let f = pos + psi;
    let f_prime = dpsi + dphi;
    let err_f = f64::EPSILON * (8.0 * (pos - psi) + tau.abs() * f_prime);
    (f, psi, phi, dpsi, dphi, err_f)
}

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

/// Solve the $j$-th root ($0 \le j < k$) of $1 + \rho \sum_{i=0}^{k-1} \frac{z_i^2}{\delta_i - \lambda} = 0$
/// (`LAPACK dlaed4`), where `poles` is strictly ascending, `rho > 0`, and $\|z\|_2 = 1$.
pub(super) fn solve_secular_dlaed4(
    poles: &[f64],
    z: &[f64],
    rho: f64,
    j: usize,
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
    let (origin_idx, pole_orig, mut tau_lo, mut tau_hi, mut tau) = if j + 1 < k {
        let pj = poles[j];
        let pj1 = poles[j + 1];
        let h = pj1 - pj;
        let tau_mid = 0.5 * h;
        let (f_mid, psi_mid, phi_mid, dpsi_mid, dphi_mid, err_mid) =
            eval_secular_origin(poles, z, pj, rho_inv, j, tau_mid);
        if f_mid.is_finite() && f_mid.abs() <= err_mid {
            return Ok(SecularRoot {
                origin_idx: j,
                tau: tau_mid,
                lam: pj + tau_mid,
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
            (j, pj, lo, hi, init)
        } else {
            let orig = j + 1;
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
            (orig, pj1, lo, hi, init)
        }
    } else {
        let orig = k - 1;
        let p_last = poles[orig];
        let upper = rho * (1.0 + 16.0 * f64::EPSILON);
        let tau_mid = 0.5 * upper;
        let (f_mid, _psi_mid, _phi_mid, dpsi_mid, _dphi_mid, err_mid) =
            eval_secular_origin(poles, z, p_last, rho_inv, orig, tau_mid);
        if f_mid.is_finite() && f_mid.abs() <= err_mid {
            return Ok(SecularRoot {
                origin_idx: orig,
                tau: tau_mid,
                lam: p_last + tau_mid,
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
        (orig, p_last, lo, hi, init)
    };

    let mut prev_abs_f = f64::INFINITY;
    let mut slow_steps = 0_u32;

    for _iter in 0..MAX_SECULAR_ITERS {
        let (f, _psi, _phi, dpsi, dphi, err_f) =
            eval_secular_origin(poles, z, pole_orig, rho_inv, j, tau);
        if !f.is_finite() {
            return Err(Error::NumericalInstability {
                detail: format!("secular f non-finite at j={j}/{k}, tau={tau:.3e}"),
            });
        }
        if f < 0.0 {
            tau_lo = tau_lo.max(tau);
        } else if f > 0.0 {
            tau_hi = tau_hi.min(tau);
        } else {
            return Ok(SecularRoot {
                origin_idx,
                tau,
                lam: pole_orig + tau,
            });
        }

        let scale_tau = tau_lo.abs().max(tau_hi.abs());
        if f.abs() <= err_f || (tau_hi - tau_lo) <= 2.0 * f64::EPSILON * scale_tau {
            return Ok(SecularRoot {
                origin_idx,
                tau,
                lam: pole_orig + tau,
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
                (poles[j] - pole_orig) - tau,
                (poles[j + 1] - pole_orig) - tau,
            )
        } else {
            exterior_rational_step(f, dpsi, z[k - 1], (poles[k - 1] - pole_orig) - tau)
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

/// Solve all `k` secular roots via `dlaed4` using dynamic 8-root work-stealing chunks so variable
/// root iteration counts and heterogeneous P/E cores finish simultaneously (`0`-ULP `1T == NT`).
#[allow(
    clippy::too_many_arguments,
    reason = "Shared dynamic secular root solver borrows pre-split pole, weight, output, and scratch slices."
)]
pub(super) fn solve_secular_roots_dynamic(
    poles: &[f64],
    z_act: &[f64],
    rho_eff: f64,
    par: Par,
    min_cols: usize,
    roots_origin: &mut [usize],
    roots_tau_lam: &mut [f64],
) -> Result<()> {
    let k = poles.len();
    let r_parts = if cfg!(feature = "rayon") && k >= min_cols {
        par.partition_budget().min(MAX_ROOT_WORKERS)
    } else {
        1
    };
    if r_parts <= 1 {
        for (j, (os, [ts, ls])) in roots_origin
            .iter_mut()
            .zip(roots_tau_lam.as_chunks_mut::<2>().0)
            .enumerate()
        {
            let r = solve_secular_dlaed4(poles, z_act, rho_eff, j)?;
            (*os, *ts, *ls) = (r.origin_idx, r.tau, r.lam);
        }
        return Ok(());
    }
    let cw = 8 * k.div_ceil(8 * MAX_ROOT_STRIPS).max(1);
    let nchunks = k.div_ceil(cw);
    type RootChunk<'a> = (usize, &'a mut [usize], &'a mut [f64]);
    let mut c_slots: [Mutex<Option<RootChunk<'_>>>; MAX_ROOT_STRIPS] =
        [const { Mutex::new(None) }; MAX_ROOT_STRIPS];
    let (mut ro_rem, mut rtl_rem) = (roots_origin, roots_tau_lam);
    for (c, slot) in c_slots.iter_mut().enumerate().take(nchunks) {
        let st = c * cw;
        let w = (k - st).min(cw);
        let (ro_c, ro_n) = ro_rem.split_at_mut(w);
        let (rtl_c, rtl_n) = rtl_rem.split_at_mut(2 * w);
        *slot.get_mut().unwrap_or_else(|e| e.into_inner()) = Some((st, ro_c, rtl_c));
        (ro_rem, rtl_rem) = (ro_n, rtl_n);
    }
    let w_errs: [Mutex<Result<()>>; MAX_ROOT_WORKERS] =
        [const { Mutex::new(Ok(())) }; MAX_ROOT_WORKERS];
    let next_c = AtomicUsize::new(0);
    execute_chunks(par, r_parts, 1, |ws, we| {
        for err_slot in &w_errs[ws..we] {
            loop {
                let ci = next_c.fetch_add(1, Ordering::Relaxed);
                if ci >= nchunks {
                    break;
                }
                let Some((st, ro_c, rtl_c)) =
                    c_slots[ci].lock().unwrap_or_else(|e| e.into_inner()).take()
                else {
                    continue;
                };
                let res = (|| -> Result<()> {
                    for (loc, (os, [ts, ls])) in ro_c
                        .iter_mut()
                        .zip(rtl_c.as_chunks_mut::<2>().0)
                        .enumerate()
                    {
                        let r = solve_secular_dlaed4(poles, z_act, rho_eff, st + loc)?;
                        (*os, *ts, *ls) = (r.origin_idx, r.tau, r.lam);
                    }
                    Ok(())
                })();
                if let Err(err) = res {
                    *err_slot.lock().unwrap_or_else(|e| e.into_inner()) = Err(err);
                    break;
                }
            }
        }
    });
    for slot in w_errs.into_iter().take(r_parts) {
        slot.into_inner().unwrap_or_else(|e| e.into_inner())?;
    }
    Ok(())
}

#[inline]
const fn alloc_overflow() -> Error {
    Error::AllocationFailed {
        bytes: usize::MAX,
        align: 64,
    }
}

#[inline]
#[allow(
    dead_code,
    reason = "Wave 3a values-only path wrapped publicly in Wave 3b."
)]
pub(super) const fn values_only_band(n: usize) -> usize {
    if n >= 1024 { SBR_B_LARGE } else { SBR_B_MED }
}

/// Gate inner panel BLAS-3 GEMMs against sub-threshold Rayon barrier overhead when an explicit
/// `Par::Threads(k)` policy is active (`0`-ULP identical because BLIS GEMM is `1T == NT` exact).
#[inline]
pub(crate) const fn panel_gemm_par(m: usize, n: usize, k: usize, par: Par) -> Par {
    if m < 48 || n < 48 || (m as u128) * (n as u128) * (k as u128) < 4_000_000 {
        Par::Seq
    } else {
        par
    }
}

#[inline]
fn worker_count(par: Par, n: usize) -> usize {
    let budget = if cfg!(feature = "rayon") {
        par.partition_budget().min(MAX_WY_WORKERS)
    } else {
        1
    };
    budget.min(n.div_ceil(64)).max(1)
}

/// Persistent scratch owned by [`super::SymEigBuffer`] strictly when $n \ge 4096$ (`0` heap bytes
/// for all $n < 4096$), keeping Stage-1 `T` factors and Stage-2 reflectors alive across Cuppen
/// D&C without borrowing [`Workspace`].
#[derive(Default)]
pub(crate) struct SymSbrScratch {
    ab: Vec<f64>,
    t_s1: Vec<f64>,
    v2_store: Vec<f64>,
    strip_offsets: Vec<usize>,
}

impl SymSbrScratch {
    pub(super) fn retained_bytes(&self) -> usize {
        (self.ab.capacity() + self.t_s1.capacity() + self.v2_store.capacity()) * size_of::<f64>()
            + self.strip_offsets.capacity() * size_of::<usize>()
    }

    pub(crate) fn prepare(&mut self, n: usize, b: usize) -> Result<()> {
        let ldab = b.checked_mul(2).ok_or_else(alloc_overflow)?;
        resize(
            &mut self.ab,
            ldab.checked_mul(n).ok_or_else(alloc_overflow)?,
            0.0,
        )?;
        let n_s1 = n.saturating_sub(b).max(1);
        resize(
            &mut self.t_s1,
            b.checked_mul(n_s1).ok_or_else(alloc_overflow)?,
            0.0,
        )?;

        let num_sweeps = n.saturating_sub(2);
        let num_strips = num_sweeps.div_ceil(SBR_MB);
        resize(&mut self.strip_offsets, num_strips + 1, 0)?;
        let mut total = 0_usize;
        self.strip_offsets[0] = 0;
        for p in 0..num_strips {
            let k0 = p * SBR_MB;
            let mb_eff = (num_sweeps - k0).min(SBR_MB);
            let steps_p = (n - 3 - k0) / b + 1;
            let elems = steps_p
                .checked_mul(mb_eff)
                .and_then(|v| v.checked_mul(b))
                .ok_or_else(alloc_overflow)?;
            total = total.checked_add(elems).ok_or_else(alloc_overflow)?;
            self.strip_offsets[p + 1] = total;
        }
        resize(&mut self.v2_store, total, 0.0)?;
        Ok(())
    }
}

/// Scratch bytes required in `ws` by [`accumulate_sbr_q_in_place`] for an $n \times n$ matrix.
pub(crate) fn wy2_wy1_workspace_bytes(n: usize, b: usize, par: Par) -> Result<usize> {
    if n <= 2 {
        return Ok(0);
    }
    let nworkers = worker_count(par, n);
    let width = n.div_ceil(nworkers).min(WY_SLAB);
    let per_worker = wy_worker_frame_bytes(n, b, width)?;
    per_worker.checked_mul(nworkers).ok_or_else(alloc_overflow)
}

pub(crate) fn wy_worker_frame_bytes(n: usize, b: usize, width: usize) -> Result<usize> {
    let wy2_w = Workspace::bytes_for::<f64>(SBR_MB * width)?;
    let rows_tile = (b + SBR_MB).min(n);
    let wy2_g1 = gemm_workspace_bytes(SBR_MB, width, rows_tile, Par::Seq)?;
    let wy2_g2 = gemm_workspace_bytes(rows_tile, width, SBR_MB, Par::Seq)?;
    let wy2_bytes = wy2_w
        .checked_add(wy2_g1.max(wy2_g2))
        .ok_or_else(alloc_overflow)?;

    if n <= b {
        return Ok(wy2_bytes);
    }
    let m_max = n - b;
    let kb = b.min(m_max);
    let w_bytes = Workspace::bytes_for::<f64>(kb * width)?;
    let tail = m_max - kb;
    let wy1_g0 = gemm_workspace_bytes(kb, width, kb, Par::Seq)?;
    let wy1_g1 = gemm_workspace_bytes(kb, width, tail, Par::Seq)?;
    let wy1_g2 = gemm_workspace_bytes(tail, width, kb, Par::Seq)?;
    let wy1_bytes = w_bytes
        .checked_mul(2)
        .and_then(|v| v.checked_add(wy1_g0.max(wy1_g1).max(wy1_g2)))
        .ok_or_else(alloc_overflow)?;

    Ok(wy2_bytes.max(wy1_bytes))
}

/// Execute a single Stage-2 symmetric bulge-chasing step `(k, step)` inside a column-sliced
/// window `ab_win` covering global columns `col_lo .. col_hi` of `ab` (`ldab = 2 * b`).
#[allow(
    clippy::too_many_arguments,
    reason = "Atomic Stage-2 bulge-chasing kernel operates on pre-split skew-band and reflector slices."
)]
fn sb2st_step(
    ab_win: &mut [f64],
    col_lo: usize,
    ldab: usize,
    n: usize,
    b: usize,
    k: usize,
    step: usize,
    mut v2_slot: Option<&mut [f64]>,
) -> Result<()> {
    let l = k + 1 + step * b;
    if l >= n - 1 {
        if let Some(slot) = v2_slot.as_deref_mut() {
            slot.fill(0.0);
        }
        return Ok(());
    }
    let r = (n - 1).min(k + (step + 1) * b);
    let len = r - l + 1;
    let c_col = if step == 0 { k } else { k + 1 + (step - 1) * b };

    // 1. Generate Householder reflector `(v, tau)` on `ab[c_col, l..=r]`.
    let x_off = (c_col - col_lo) * ldab + (l - c_col);
    let (beta, tau) = checked_reflector(householder_reflector(&mut ab_win[x_off..x_off + len]))?;

    let mut v_buf = [0.0_f64; SBR_B_LARGE];
    v_buf[0] = 1.0;
    v_buf[1..len].copy_from_slice(&ab_win[x_off + 1..x_off + len]);
    ab_win[x_off] = beta;
    ab_win[x_off + 1..x_off + len].fill(0.0);

    if let Some(slot) = v2_slot {
        slot[0] = tau;
        slot[1..len].copy_from_slice(&v_buf[1..len]);
        slot[len..b].fill(0.0);
    }
    if tau == 0.0 {
        return Ok(());
    }

    let v = &v_buf[..len];
    let mut work = [0.0_f64; SBR_B_LARGE];
    let skew_stride = ldab - 1;

    // 2. Left update on `A[l..=r, c_col + 1 .. l]` when `step >= 1`.
    if c_col + 1 < l {
        let w_left = l - (c_col + 1);
        let base = (c_col + 1 - col_lo) * ldab + (l - (c_col + 1));
        let left_blk =
            MatMut::from_strided_slice_mut(&mut ab_win[base..], len, w_left, 1, skew_stride)?;
        gemv_panel_into(
            0.0,
            &mut work[..w_left],
            1.0,
            left_blk.as_ref().transpose(),
            v,
        )?;
        if !work[..w_left].iter().fold(true, |ok, x| ok & x.is_finite()) {
            return Err(Error::NumericalInstability {
                detail: "sb2st left bulge update lost finite range".to_owned(),
            });
        }
        ger_panel_col_major(-tau, v, &work[..w_left], left_blk)?;
    }

    // 3. Two-sided symmetric rank-2 update on diagonal block `A[l..=r, l..=r]` (lower triangle).
    {
        let base = (l - col_lo) * ldab;
        let mut diag_blk =
            MatMut::from_strided_slice_mut(&mut ab_win[base..], len, len, 1, skew_stride)?;
        let p = &mut work[..len];
        symv_lower_panel_into(p, diag_blk.as_ref(), v)?;
        for val in p.iter_mut() {
            *val *= tau;
        }
        if !p.iter().fold(true, |ok, x| ok & x.is_finite()) {
            return Err(Error::NumericalInstability {
                detail: "sb2st diagonal symmetric update lost finite range".to_owned(),
            });
        }
        let alpha = -0.5 * tau * ordered_dot(p, v)?;
        axpy(alpha, v, p)?;
        if !p.iter().fold(true, |ok, x| ok & x.is_finite()) {
            return Err(Error::NumericalInstability {
                detail: "sb2st diagonal rank-2 vector lost finite range".to_owned(),
            });
        }
        with_fma(
            #[inline(always)]
            || {
                for (c, (&vc, &wc)) in v.iter().zip(p.iter()).enumerate() {
                    let dst = diag_blk.col_slice_mut(c, c, len - c).ok_or_else(|| {
                        Error::InvalidInput {
                            detail: "sb2st requires unit-row-stride skew-band view".to_owned(),
                        }
                    })?;
                    for ((value, &vr), &wr) in dst.iter_mut().zip(&v[c..]).zip(&p[c..]) {
                        *value = (-vr).mul_add(wc, (-wr).mul_add(vc, *value));
                    }
                }
                Ok(())
            },
        )?;
    }

    // 4. Right update below diagonal on `A[r + 1 ..= r_next, l..=r]` (creating next bulge).
    if r + 1 < n {
        let r_next = (n - 1).min(r + b);
        let h_bel = r_next - r;
        let base = (l - col_lo) * ldab + len;
        let below_blk =
            MatMut::from_strided_slice_mut(&mut ab_win[base..], h_bel, len, 1, skew_stride)?;
        gemv_panel_into(0.0, &mut work[..h_bel], 1.0, below_blk.as_ref(), v)?;
        if !work[..h_bel].iter().fold(true, |ok, x| ok & x.is_finite()) {
            return Err(Error::NumericalInstability {
                detail: "sb2st trailing bulge update lost finite range".to_owned(),
            });
        }
        ger_panel_col_major(-tau, &work[..h_bel], v, below_blk)?;
    }

    Ok(())
}

#[derive(Clone, Copy)]
struct WaveTileSpec {
    strip: usize,
    q: usize,
    col_lo: usize,
    col_hi: usize,
}

type SymWaveJob<'a> = (WaveTileSpec, &'a mut [f64], Option<&'a mut [f64]>);

/// Compute exact `[col_lo, col_hi)` (exclusive `col_hi`) in `ab` touched by parallelogram
/// macro-tile `(strip, q)` (`2 * delta + step in [q * wave_h .. (q + 1) * wave_h)`).
fn sb2st_tile_col_bounds(
    n: usize,
    b: usize,
    mw: usize,
    wave_h: usize,
    strip: usize,
    q: usize,
) -> Option<(usize, usize)> {
    let num_sweeps = n.saturating_sub(2);
    let k0 = strip * mw;
    if k0 >= num_sweeps {
        return None;
    }
    let mb_eff = (num_sweeps - k0).min(mw);
    let t0 = q * wave_h;
    let t1 = (q + 1) * wave_h;
    let mut lo = usize::MAX;
    let mut hi = 0_usize;
    for delta in 0..mb_eff {
        let k = k0 + delta;
        let two_d = 2 * delta;
        if t1 <= two_d {
            continue;
        }
        let step_lo = t0.saturating_sub(two_d);
        let step_hi = t1 - two_d;
        for step in step_lo..step_hi {
            let l = k + 1 + step * b;
            if l >= n - 1 {
                break;
            }
            let r = (n - 1).min(k + (step + 1) * b);
            let c_col = if step == 0 { k } else { k + 1 + (step - 1) * b };
            lo = lo.min(c_col);
            hi = hi.max(r + 1);
        }
    }
    (lo < hi).then_some((lo, hi))
}

#[allow(
    clippy::too_many_arguments,
    reason = "Executes one parallelogram macro-tile over pre-split skew-band and reflector slices."
)]
fn run_sb2st_macro_tile(
    ab_win: &mut [f64],
    col_lo: usize,
    ldab: usize,
    n: usize,
    b: usize,
    mw: usize,
    wave_h: usize,
    strip: usize,
    q: usize,
    mut v2_strip: Option<&mut [f64]>,
) -> Result<()> {
    let num_sweeps = n - 2;
    let k0 = strip * mw;
    let mb_eff = (num_sweeps - k0).min(mw);
    let t0 = q * wave_h;
    let t1 = (q + 1) * wave_h;
    for delta in 0..mb_eff {
        let k = k0 + delta;
        let two_d = 2 * delta;
        if t1 <= two_d {
            continue;
        }
        let step_lo = t0.saturating_sub(two_d);
        let step_hi = t1 - two_d;
        for step in step_lo..step_hi {
            let l = k + 1 + step * b;
            if l >= n - 1 {
                break;
            }
            let slot = v2_strip.as_deref_mut().map(|buf| {
                let off = (step * mb_eff + delta) * b;
                &mut buf[off..off + b]
            });
            sb2st_step(ab_win, col_lo, ldab, n, b, k, step, slot)?;
        }
    }
    Ok(())
}

/// Stage 2 (`sb2st`): Chase bulges in skew-band `ab` (`ldab = 2 * b`) from semi-bandwidth `b`
/// down to tridiagonal `(d, e)`, optionally recording Stage-2 reflectors into `v2_store`.
///
/// Parallelizes across deterministic anti-diagonal parallelogram macro-tiles (`W = slope * strip + q`
/// with `(slope - 1) * wave_h >= 2 * mw`) over provably disjoint `&mut` column slices of `ab`,
/// yielding `0`-ULP bitwise identical `(d, e)` and `v2_store` across `Par::Seq` and `Par::Threads(k)`.
pub(crate) fn sb2st_in_place(
    ab: &mut [f64],
    n: usize,
    b: usize,
    d: &mut [f64],
    e: &mut [f64],
    mut v2_store: Option<(&mut [f64], &[usize])>,
    par: Par,
) -> Result<()> {
    let ldab = 2 * b;
    if n == 0 {
        return Ok(());
    }
    if n == 1 {
        d[0] = ab[0];
        return Ok(());
    }
    if n == 2 || b <= 1 {
        for j in 0..n {
            d[j] = ab[j * ldab];
        }
        for j in 0..(n - 1) {
            e[j] = ab[j * ldab + 1];
        }
        if let Some((buf, _)) = v2_store.as_mut() {
            buf.fill(0.0);
        }
        return Ok(());
    }

    // When `v2_store` is omitted (values-only SBR), use `(mw = 6, wave_h = 6, slope = 3)` tiles
    // (`(3 - 1) * 6 = 12 >= 2 * 6`), shrinking tile spacing from `24 * b` to `18 * b` (`36` steps
    // per tile) so `N >= 2048` exposes 3-4 concurrent macro-tiles while `N <= 1024` runs inline
    // with zero synchronization overhead.
    let (mw, wave_h, slope) = if v2_store.is_none() {
        (6_usize, 6_usize, 3_usize)
    } else {
        (SBR_MB, 8_usize, 3_usize)
    };
    let num_sweeps = n - 2;
    let num_strips = num_sweeps.div_ceil(mw);
    let use_wavefront = cfg!(feature = "rayon") && par.partition_budget() > 1 && num_strips > 1;

    if !use_wavefront {
        for strip in 0..num_strips {
            let k0 = strip * mw;
            let mb_eff = (num_sweeps - k0).min(mw);
            for delta in 0..mb_eff {
                let k = k0 + delta;
                let steps_k = (n - 3 - k) / b + 1;
                for step in 0..steps_k {
                    let slot = v2_store.as_mut().map(|(buf, offs)| {
                        let base = offs[strip] + (step * mb_eff + delta) * b;
                        &mut buf[base..base + b]
                    });
                    sb2st_step(ab, 0, ldab, n, b, k, step, slot)?;
                }
            }
        }
    } else {
        let strip_num_q = |strip: usize| -> usize {
            let k0 = strip * mw;
            let mb_eff = (num_sweeps - k0).min(mw);
            let mut max_tau = 0_usize;
            for delta in 0..mb_eff {
                let k = k0 + delta;
                let max_step = (n - 3 - k) / b;
                max_tau = max_tau.max(2 * delta + max_step);
            }
            max_tau / wave_h + 1
        };
        let mut max_w = 0_usize;
        for strip in 0..num_strips {
            max_w = max_w.max(slope * strip + strip_num_q(strip) - 1);
        }

        for w in 0..=max_w {
            let max_strip = (w / slope).min(num_strips - 1);
            let mut strip_cursor = Some(max_strip);
            while strip_cursor.is_some() {
                let mut specs = [WaveTileSpec {
                    strip: 0,
                    q: 0,
                    col_lo: 0,
                    col_hi: 0,
                }; WAVE_BATCH_CAP];
                let mut count = 0_usize;

                while let Some(s) = strip_cursor {
                    strip_cursor = s.checked_sub(1);
                    let q = w - slope * s;
                    if q < strip_num_q(s)
                        && let Some((col_lo, col_hi)) =
                            sb2st_tile_col_bounds(n, b, mw, wave_h, s, q)
                    {
                        specs[count] = WaveTileSpec {
                            strip: s,
                            q,
                            col_lo,
                            col_hi,
                        };
                        count += 1;
                        if count == WAVE_BATCH_CAP {
                            break;
                        }
                    }
                }

                if count == 0 {
                    break;
                }
                if count < MIN_PAR_WAVE_TILES
                    || count * mw * wave_h * b * b < MIN_PAR_WAVE_STEP_WORK
                {
                    for &sp in &specs[..count] {
                        let ab_win = &mut ab[sp.col_lo * ldab..sp.col_hi * ldab];
                        let v2_slice = v2_store
                            .as_mut()
                            .map(|(buf, offs)| &mut buf[offs[sp.strip]..offs[sp.strip + 1]]);
                        run_sb2st_macro_tile(
                            ab_win, sp.col_lo, ldab, n, b, mw, wave_h, sp.strip, sp.q, v2_slice,
                        )?;
                    }
                    continue;
                }

                // Split `&mut ab` left-to-right across provably disjoint `[col_lo, col_hi)` windows
                // and `&mut v2_store` right-to-left across strictly decreasing `strip` indices.
                let mut jobs: [Option<SymWaveJob<'_>>; WAVE_BATCH_CAP] =
                    [const { None }; WAVE_BATCH_CAP];
                let mut ab_rem: &mut [f64] = &mut ab[..n * ldab];
                let mut ab_consumed = 0_usize;
                let mut v2_rem = v2_store.as_mut().map(|(buf, offs)| (&mut **buf, *offs));

                for (job_slot, &sp) in jobs.iter_mut().zip(specs[..count].iter()) {
                    if sp.col_lo < ab_consumed {
                        return Err(Error::InvalidInput {
                            detail: "sb2st wavefront tile intervals overlapped".to_owned(),
                        });
                    }
                    let skip = (sp.col_lo - ab_consumed) * ldab;
                    let take = (sp.col_hi - sp.col_lo) * ldab;
                    let (_, after_skip) = ab_rem.split_at_mut(skip);
                    let (win, next_rem) = after_skip.split_at_mut(take);
                    ab_rem = next_rem;
                    ab_consumed = sp.col_hi;

                    let v2_part = if let Some((v_buf, offs)) = v2_rem {
                        let s_lo = offs[sp.strip];
                        let s_hi = offs[sp.strip + 1];
                        let (before_hi, _) = v_buf.split_at_mut(s_hi);
                        let (head, strip_buf) = before_hi.split_at_mut(s_lo);
                        v2_rem = Some((head, offs));
                        Some(strip_buf)
                    } else {
                        None
                    };
                    *job_slot = Some((sp, win, v2_part));
                }

                parallel_segments(par, &mut jobs[..count], 2, |_, group| {
                    for item in group.iter_mut() {
                        if let Some((sp, win, v2_part)) = item.take() {
                            run_sb2st_macro_tile(
                                win, sp.col_lo, ldab, n, b, mw, wave_h, sp.strip, sp.q, v2_part,
                            )?;
                        }
                    }
                    Ok(())
                })?;
            }
        }
    }

    for j in 0..n {
        d[j] = ab[j * ldab];
    }
    for j in 0..(n - 1) {
        e[j] = ab[j * ldab + 1];
    }
    Ok(())
}

/// Apply one precomputed compact-WY block $I - V T V^\top$ (`v_blk` of shape `rows x kb`,
/// upper-triangular column-major `t_col_major` of shape `kb x kb`) to `c` (`rows x width`,
/// column-major) inside `frame` (`0` heap allocations) using 100% column-major BLAS-3 GEMMs while
/// never reading `v_blk[(i, j)]` for $i \le j$.
pub(crate) fn apply_wy1_block_with_frame(
    v_blk: MatRef<'_, f64>,
    t_col_major: &[f64],
    kb: usize,
    mut c: MatMut<'_, f64>,
    frame: WorkspaceFrame<'_>,
) -> Result<()> {
    let rows = c.nrows();
    let width = c.ncols();
    if kb == 0 || width == 0 {
        return Ok(());
    }
    let w_elems = kb * width;
    let (w_buf, f1) = frame.try_alloc::<f64>(w_elems)?;
    let (tw_buf, mut gemm_frame) = f1.try_alloc::<f64>(w_elems)?;

    // Materialize explicit unit-lower-triangular `V_1` (`kb x kb`) on stack without reading `i <= j`.
    let mut v1_stack = [0.0_f64; SBR_B_LARGE * SBR_B_LARGE];
    let v1_slice = &mut v1_stack[..kb * kb];
    for col in 0..kb {
        v1_slice[col * kb + col] = 1.0;
        for row in (col + 1)..kb {
            v1_slice[col * kb + row] = v_blk[(row, col)];
        }
    }
    let v1_ref = MatRef::from_col_major_slice(v1_slice, kb, kb)?;
    let t_ref = MatRef::from_col_major_slice(&t_col_major[..kb * kb], kb, kb)?;

    // 1. `W <- V_1^T * C_1` (`kb x width`, column-major).
    let mut w_cm = MatMut::from_col_major_slice_mut(w_buf, kb, width)?;
    gemm_into_with_frame(
        0.0,
        w_cm.reborrow_mut(),
        1.0,
        v1_ref.transpose(),
        c.as_ref().subrows(0, kb)?,
        Par::Seq,
        gemm_frame.reborrow(),
    )?;

    // 2. `W <- W + V_2^T * C_2`.
    let tail_rows = rows - kb;
    if tail_rows > 0 {
        let v2 = v_blk.subrows(kb, tail_rows)?;
        let c2 = c.as_ref().subrows(kb, tail_rows)?;
        gemm_into_with_frame(
            1.0,
            w_cm.reborrow_mut(),
            1.0,
            v2.transpose(),
            c2,
            Par::Seq,
            gemm_frame.reborrow(),
        )?;
    }

    // 3. `TW <- T * W` (`kb x width`, column-major).
    let mut tw_cm = MatMut::from_col_major_slice_mut(tw_buf, kb, width)?;
    gemm_into_with_frame(
        0.0,
        tw_cm.reborrow_mut(),
        1.0,
        t_ref,
        w_cm.as_ref(),
        Par::Seq,
        gemm_frame.reborrow(),
    )?;

    // 4. `C_2 <- C_2 - V_2 * TW`.
    if tail_rows > 0 {
        let v2 = v_blk.subrows(kb, tail_rows)?;
        let c2_mut = c.reborrow_mut().subrows_mut(kb, tail_rows)?;
        gemm_into_with_frame(
            1.0,
            c2_mut,
            -1.0,
            v2,
            tw_cm.as_ref(),
            Par::Seq,
            gemm_frame.reborrow(),
        )?;
    }

    // 5. `C_1 <- C_1 - V_1 * TW`.
    let c1_mut = c.subrows_mut(0, kb)?;
    gemm_into_with_frame(
        1.0,
        c1_mut,
        -1.0,
        v1_ref,
        tw_cm.as_ref(),
        Par::Seq,
        gemm_frame,
    )
}

/// Apply Stage-2 `WY2` (`m_b = 8` constant-step strip tiles hoisting `(U_tile = V_tile * T_tile,
/// VT_tile = V_tile^T)` outside the `WY_SLAB` column loop and hitting zero-pack direct AVX2 GEMM)
/// onto a worker's column partition `part` (`n x part_cols`).
pub(crate) fn apply_wy2_to_slab_part(
    n: usize,
    b: usize,
    v2_store: &[f64],
    strip_offsets: &[usize],
    mut part: MatMut<'_, f64>,
    mut frame: WorkspaceFrame<'_>,
) -> Result<()> {
    if n <= 2 || b <= 1 || part.ncols() == 0 {
        return Ok(());
    }
    let num_sweeps = n - 2;
    let num_strips = num_sweeps.div_ceil(SBR_MB);
    let max_w = part.ncols().min(WY_SLAB);
    let (w_buf, mut gemm_frame) = frame.reborrow().try_alloc::<f64>(SBR_MB * max_w)?;

    let mut v_tile = [0.0_f64; MAX_TILE_ROWS * SBR_MB];
    let mut vt_tile = [0.0_f64; SBR_MB * MAX_TILE_ROWS];
    let mut u_tile = [0.0_f64; MAX_TILE_ROWS * SBR_MB];
    let mut t_tile = [0.0_f64; SBR_MB * SBR_MB];
    let mut taus_tile = [0.0_f64; SBR_MB];
    let mut z_tmp = [0.0_f64; SBR_MB];

    for strip in (0..num_strips).rev() {
        let k0 = strip * SBR_MB;
        let mb_eff = (num_sweeps - k0).min(SBR_MB);
        let steps_p = (n - 3 - k0) / b + 1;
        let v2_strip = &v2_store[strip_offsets[strip]..strip_offsets[strip + 1]];

        for step in 0..steps_p {
            let mut m_act = 0_usize;
            let mut any_nonzero_tau = false;
            for delta in 0..mb_eff {
                if (k0 + delta) + 1 + step * b < n - 1 {
                    m_act = delta + 1;
                    let tau = v2_strip[(step * mb_eff + delta) * b];
                    taus_tile[delta] = tau;
                    any_nonzero_tau |= tau != 0.0;
                } else {
                    break;
                }
            }
            if m_act == 0 || !any_nonzero_tau {
                continue;
            }

            let r_start = k0 + 1 + step * b;
            let r_end = (n - 1).min((k0 + m_act - 1) + (step + 1) * b);
            let rows_tile = r_end - r_start + 1;

            // Materialize explicit unit-lower-trapezoidal `V_tile` (`rows_tile x m_act`).
            v_tile[..rows_tile * m_act].fill(0.0);
            for delta in 0..m_act {
                let col_off = delta * rows_tile;
                v_tile[col_off + delta] = 1.0;
                let tau = taus_tile[delta];
                if tau != 0.0 {
                    let r_k = (n - 1).min((k0 + delta) + (step + 1) * b);
                    let l_k = (k0 + delta) + 1 + step * b;
                    let len = r_k - l_k + 1;
                    let slot =
                        &v2_strip[(step * mb_eff + delta) * b..(step * mb_eff + delta) * b + len];
                    v_tile[col_off + delta + 1..col_off + delta + len]
                        .copy_from_slice(&slot[1..len]);
                }
            }

            // Build `T_tile` (`m_act x m_act` upper triangular), `VT_tile` (`m_act x rows_tile`),
            // and `U_tile = V_tile * T_tile` (`rows_tile x m_act`) ONCE outside the `WY_SLAB` loop.
            t_tile[..m_act * m_act].fill(0.0);
            with_fma(
                #[inline(always)]
                || {
                    for j in 0..m_act {
                        let tau_j = taus_tile[j];
                        t_tile[j * m_act + j] = tau_j;
                        if j > 0 && tau_j != 0.0 {
                            let vj = &v_tile[j * rows_tile..(j + 1) * rows_tile];
                            for (r, zr) in z_tmp.iter_mut().enumerate().take(j) {
                                let vr = &v_tile[r * rows_tile..(r + 1) * rows_tile];
                                let mut dot = 0.0_f64;
                                for i in r..rows_tile {
                                    dot = vr[i].mul_add(vj[i], dot);
                                }
                                *zr = -tau_j * dot;
                            }
                            for (c, &zc) in z_tmp.iter().enumerate().take(j) {
                                for r in 0..=c {
                                    t_tile[j * m_act + r] =
                                        zc.mul_add(t_tile[c * m_act + r], t_tile[j * m_act + r]);
                                }
                            }
                        }
                    }

                    for j in 0..m_act {
                        for i in 0..rows_tile {
                            vt_tile[i * m_act + j] = v_tile[j * rows_tile + i];
                        }
                    }

                    u_tile[..rows_tile * m_act].fill(0.0);
                    for j in 0..m_act {
                        let u_col = &mut u_tile[j * rows_tile..(j + 1) * rows_tile];
                        for c in 0..=j {
                            let t_cj = t_tile[j * m_act + c];
                            if t_cj != 0.0 {
                                let v_col = &v_tile[c * rows_tile..(c + 1) * rows_tile];
                                for i in c..rows_tile {
                                    u_col[i] = t_cj.mul_add(v_col[i], u_col[i]);
                                }
                            }
                        }
                    }
                },
            );

            let vt_ref =
                MatRef::from_col_major_slice(&vt_tile[..m_act * rows_tile], m_act, rows_tile)?;
            let u_ref =
                MatRef::from_col_major_slice(&u_tile[..rows_tile * m_act], rows_tile, m_act)?;

            for col in (0..part.ncols()).step_by(WY_SLAB) {
                let width = (part.ncols() - col).min(WY_SLAB);
                let c_sub = part
                    .reborrow_mut()
                    .submatrix_mut(r_start, col, rows_tile, width)?;
                let mut w_mat =
                    MatMut::from_col_major_slice_mut(&mut w_buf[..m_act * width], m_act, width)?;
                gemm_into_with_frame(
                    0.0,
                    w_mat.reborrow_mut(),
                    1.0,
                    vt_ref,
                    c_sub.as_ref(),
                    Par::Seq,
                    gemm_frame.reborrow(),
                )?;
                gemm_into_with_frame(
                    1.0,
                    c_sub,
                    -1.0,
                    u_ref,
                    w_mat.as_ref(),
                    Par::Seq,
                    gemm_frame.reborrow(),
                )?;
            }
        }
    }
    Ok(())
}

/// Fused single-launch parallel back-transformation $Q \leftarrow Q_1 (Q_2 Z)$ combining Stage-2
/// two-GEMM `WY2` ($m_b = 8$) and Stage-1 `WY1` across disjoint column slabs of `q`.
pub(crate) fn accumulate_sbr_q_in_place(
    work_factors: MatRef<'_, f64>,
    b: usize,
    sbr: &SymSbrScratch,
    q: MatMut<'_, f64>,
    par: Par,
    ws: &mut Workspace,
) -> Result<()> {
    let n = work_factors.nrows();
    if n <= 2 {
        return Ok(());
    }
    let nworkers = worker_count(par, n);
    let max_part_w = n.div_ceil(nworkers).min(WY_SLAB);
    let per_worker = wy_worker_frame_bytes(n, b, max_part_w)?;
    let total_bytes = per_worker
        .checked_mul(nworkers)
        .ok_or_else(alloc_overflow)?;
    let mut frame = ws.try_scope(total_bytes)?;

    let mut splits: [Option<(MatMut<'_, f64>, WorkspaceFrame<'_>)>; MAX_WY_WORKERS] =
        [const { None }; MAX_WY_WORKERS];
    let mut rem_q = q;
    for (idx, slot) in splits[..nworkers].iter_mut().enumerate() {
        let width = n / nworkers + usize::from(idx < n % nworkers);
        let (slab, tail_q) = rem_q.split_at_col_mut(width)?;
        let (w_frame, tail_f) = frame.try_split_bytes(per_worker)?;
        *slot = Some((slab, w_frame));
        rem_q = tail_q;
        frame = tail_f;
    }

    let n_s1 = n.saturating_sub(b);
    let num_s1_panels = n_s1.div_ceil(b);

    parallel_segments(par, &mut splits[..nworkers], 2, |_, group| {
        for item in group.iter_mut() {
            if let Some((mut part, mut w_frame)) = item.take() {
                // 1. Stage-2 `WY2` (`m_b = 8` hoisted direct AVX2 micro-GEMMs).
                apply_wy2_to_slab_part(
                    n,
                    b,
                    &sbr.v2_store,
                    &sbr.strip_offsets,
                    part.reborrow_mut(),
                    w_frame.reborrow(),
                )?;

                // 2. Stage-1 `WY1` fused immediately on the same worker's columns with zero barrier.
                if num_s1_panels > 0 {
                    for col in (0..part.ncols()).step_by(WY_SLAB) {
                        let width = (part.ncols() - col).min(WY_SLAB);
                        let mut slab = part.reborrow_mut().subcols_mut(col, width)?;
                        for p1 in (0..num_s1_panels).rev() {
                            let k0 = p1 * b;
                            let r0 = k0 + b;
                            let m = n - r0;
                            let bk = b.min(m);
                            let v_blk = work_factors.submatrix(r0, k0, m, bk)?;
                            let mut t_compact = [0.0_f64; SBR_B_LARGE * SBR_B_LARGE];
                            for c in 0..bk {
                                let src_off = (k0 + c) * b;
                                t_compact[c * bk..(c + 1) * bk]
                                    .copy_from_slice(&sbr.t_s1[src_off..src_off + bk]);
                            }
                            let c_sub = slab.reborrow_mut().subrows_mut(r0, m)?;
                            apply_wy1_block_with_frame(
                                v_blk,
                                &t_compact[..bk * bk],
                                bk,
                                c_sub,
                                w_frame.reborrow(),
                            )?;
                        }
                    }
                }
            }
        }
        Ok(())
    })
}

/// Run the full 2-stage SBR symmetric reduction + D&C + fused `WY2`/`WY1` back-transformation on
/// already-equilibrated lower-triangular `work`, returning the restored global shift.
#[allow(
    clippy::too_many_arguments,
    reason = "Internal 2-stage SBR driver borrows disjoint SymEigBuffer components."
)]
pub(crate) fn factor_symeig_sbr_equilibrated(
    mut work: MatMut<'_, f64>,
    d: &mut [f64],
    e: &mut [f64],
    mut q: MatMut<'_, f64>,
    b: usize,
    par: Par,
    ws: &mut Workspace,
    sbr: &mut SymSbrScratch,
    merge: &mut super::dc::MergeScratch,
    restore_shift: impl FnOnce(&mut [f64], &mut [f64]) -> i32,
) -> Result<i32> {
    let n = work.nrows();
    sbr.prepare(n, b)?;
    {
        let sy2sb_bytes = sy2sb_frame_bytes(n, b, par)?;
        let frame = ws.try_scope(sy2sb_bytes)?;
        sy2sb_with_frame(
            work.reborrow_mut(),
            &mut sbr.ab,
            Some(&mut sbr.t_s1),
            b,
            par,
            frame,
        )?;
    }
    sb2st_in_place(
        &mut sbr.ab,
        n,
        b,
        d,
        e,
        Some((&mut sbr.v2_store, &sbr.strip_offsets)),
        par,
    )?;
    let restored_shift = restore_shift(d, e);

    if n >= super::SYMEIG_DC_THRESHOLD {
        super::tridiag_eig_dc(d, e, q.reborrow_mut(), par, ws, merge)?;
    } else {
        q.fill(0.0);
        for i in 0..n {
            q[(i, i)] = 1.0;
        }
        tridiag_eig_qr(d, e, q.reborrow_mut())?;
    }

    accumulate_sbr_q_in_place(work.as_ref(), b, sbr, q, par, ws)?;
    Ok(restored_shift)
}

#[cfg(test)]
mod tests {
    use super::{
        SBR_B_LARGE, SymSbrScratch, factor_symeig_sbr_equilibrated, sb2st_in_place,
        sy2sb_frame_bytes, sy2sb_with_frame,
    };
    use crate::SymEig;
    use crate::symeig::{
        compute_symeig_values_only, symeig_values_only_into, symeig_values_only_workspace_bytes,
    };
    use linearspan_blas::gemm;
    use linearspan_core::{Error, Mat, MatRef, Par, Workspace, frobenius_norm};

    fn verify_symeig_decomp(a: MatRef<'_, f64>, evals: &[f64], q: MatRef<'_, f64>, tol: f64) {
        let n = a.nrows();
        assert_eq!(evals.len(), n);
        assert_eq!(q.shape(), (n, n));
        for idx in 0..n.saturating_sub(1) {
            assert!(
                evals[idx] <= evals[idx + 1],
                "non-ascending at {idx}: {} > {}",
                evals[idx],
                evals[idx + 1]
            );
        }
        let qtq = gemm(q.transpose(), q, Par::Seq).unwrap();
        let orth =
            frobenius_norm(Mat::from_fn(n, n, |i, j| qtq[(i, j)] - f64::from(i == j)).as_ref())
                .unwrap();
        assert!(
            orth <= tol,
            "n={n}: ||Q^T Q - I||_F = {orth:.3e} > {tol:.3e}"
        );

        let a_sym = Mat::from_fn(n, n, |i, j| 0.5 * (a[(i, j)] + a[(j, i)]));
        let a_norm = frobenius_norm(a_sym.as_ref()).unwrap();
        if a_norm > 0.0 {
            let ql = Mat::from_fn(n, n, |i, j| q[(i, j)] * evals[j]);
            let recon = gemm(ql.as_ref(), q.transpose(), Par::Seq).unwrap_or_else(|_| {
                Mat::from_fn(n, n, |i, j| {
                    (0..n).fold(0.0_f64, |acc, p| ql[(i, p)].mul_add(q[(j, p)], acc))
                })
            });
            let err =
                frobenius_norm(Mat::from_fn(n, n, |i, j| a_sym[(i, j)] - recon[(i, j)]).as_ref())
                    .unwrap()
                    / a_norm;
            assert!(
                err <= tol,
                "n={n}: ||A - Q L Q^T||_F / ||A||_F = {err:.3e} > {tol:.3e}"
            );
        }
    }

    fn run_full_sbr_direct(a: MatRef<'_, f64>, b: usize, par: Par) -> (Vec<f64>, Mat<f64>) {
        let n = a.nrows();
        let mut work = Mat::from_fn(n, n, |i, j| {
            if i < j {
                // Poison strict upper triangle with NaN to verify 100% unread-triangle isolation!
                f64::NAN
            } else {
                0.5 * (a[(i, j)] + a[(j, i)])
            }
        });
        let mut d = vec![0.0; n];
        let mut e = vec![0.0; n - 1];
        let mut q = Mat::zeros(n, n);
        let mut ws = Workspace::new();
        let mut sbr = SymSbrScratch::default();
        let mut merge = crate::symeig::dc::MergeScratch::default();
        if par.partition_budget() > 1 {
            par.with_batch(|batch| {
                batch.run(|p| {
                    factor_symeig_sbr_equilibrated(
                        work.as_mut(),
                        &mut d,
                        &mut e,
                        q.as_mut(),
                        b,
                        p,
                        &mut ws,
                        &mut sbr,
                        &mut merge,
                        |_, _| 0,
                    )
                })
            })
            .unwrap();
        } else {
            factor_symeig_sbr_equilibrated(
                work.as_mut(),
                &mut d,
                &mut e,
                q.as_mut(),
                b,
                par,
                &mut ws,
                &mut sbr,
                &mut merge,
                |_, _| 0,
            )
            .unwrap();
        }
        (d, q)
    }

    #[test]
    fn sy2sb_and_sb2st_full_sbr_preserve_accuracy_poisoned_upper_and_1t_to_8t_bitwise_parity() {
        let orders: &[(usize, usize)] = if cfg!(miri) {
            &[(19, 4), (35, 8)]
        } else {
            &[(17, 4), (65, 8), (129, 16), (257, SBR_B_LARGE)]
        };

        for &(n, b) in orders {
            // 1. Asymmetric dense matrix (testing poisoned strict upper triangle in `work`).
            let dense = Mat::from_fn(n, n, |i, j| {
                let v = (((i * 131 + j * 59 + i * j * 17 + 7) % 1009) as f64 - 504.0) / 256.0;
                if i == j { v + 1.5 } else { v }
            });
            let (d_seq, q_seq) = run_full_sbr_direct(dense.as_ref(), b, Par::Seq);
            verify_symeig_decomp(dense.as_ref(), &d_seq, q_seq.as_ref(), 1.0e-12);

            let ref_1stage = SymEig::factor_with_par(dense.as_ref(), Par::Seq).unwrap();
            let scale = frobenius_norm(dense.as_ref()).unwrap().max(1.0);
            for (k, (&got, &want)) in d_seq.iter().zip(ref_1stage.eigenvalues()).enumerate() {
                assert!(
                    (got - want).abs() <= 1.0e-12 * scale,
                    "n={n}, b={b}, k={k}: got {got} vs 1-stage {want}"
                );
            }

            #[cfg(feature = "rayon")]
            if !cfg!(miri) {
                for threads in [2, 3, 4, 8] {
                    let (d_par, q_par) =
                        run_full_sbr_direct(dense.as_ref(), b, Par::Threads(threads));
                    for (k, (&x, &y)) in d_seq.iter().zip(d_par.iter()).enumerate() {
                        assert_eq!(
                            x.to_bits(),
                            y.to_bits(),
                            "n={n}, b={b}, t={threads}: eval[{k}] mismatch"
                        );
                    }
                    for (&x, &y) in q_seq
                        .as_ref()
                        .as_storage_slice()
                        .iter()
                        .zip(q_par.as_ref().as_storage_slice())
                    {
                        assert_eq!(
                            x.to_bits(),
                            y.to_bits(),
                            "n={n}, b={b}, t={threads}: Q bit mismatch"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn full_sbr_and_values_only_handle_clustered_wilkinson_kms_hilbert_walsh_and_extreme_scales() {
        let n = if cfg!(miri) { 33 } else { 131 };
        let b = if cfg!(miri) { 8 } else { 16 };

        // 1. Clustered `1e-11` spacing conjugated by dense Householder reflection `H = I - 2 u u^T`.
        let u_vec: Vec<f64> = (0..n).map(|i| ((i * 37 + 5) as f64).sin()).collect();
        let u_norm_sq: f64 = u_vec.iter().map(|v| v * v).sum();
        let lam_clustered: Vec<f64> = (0..n)
            .map(|i| 1.0 + (i / 4) as f64 * 0.25 + (i % 4) as f64 * 1.0e-11)
            .collect();
        // `A = H * diag(lam) * H`, where `(H x)_i = x_i - (2 / ||u||^2) u_i (u^T x)`.
        let mut h_mat = Mat::zeros(n, n);
        for j in 0..n {
            for i in 0..n {
                h_mat[(i, j)] = f64::from(i == j) - 2.0 * u_vec[i] * u_vec[j] / u_norm_sq;
            }
        }
        let hl = Mat::from_fn(n, n, |i, j| h_mat[(i, j)] * lam_clustered[j]);
        let clustered = gemm(hl.as_ref(), h_mat.as_ref().transpose(), Par::Seq).unwrap();

        // 2. Dense-conjugated Wilkinson matrix (`W_n^-`).
        let half = (n - 1) as f64 * 0.5;
        let wilk_trid = Mat::from_fn(n, n, |i, j| match i.abs_diff(j) {
            0 => (i as f64 - half).abs(),
            1 => 1.0,
            _ => 0.0,
        });
        let hw = gemm(h_mat.as_ref(), wilk_trid.as_ref(), Par::Seq).unwrap();
        let wilkinson = gemm(hw.as_ref(), h_mat.as_ref().transpose(), Par::Seq).unwrap();

        // 3. Kac-Murdock-Szego (KMS) Toeplitz `rho^{|i - j|}` (`rho = 0.75`).
        let kms = Mat::from_fn(n, n, |i, j| 0.75_f64.powi(i.abs_diff(j) as i32));

        // 4. Hilbert matrix `1 / (i + j + 1)`.
        let hilbert = Mat::from_fn(n, n, |i, j| 1.0 / ((i + j + 1) as f64));

        // 5. Rank-deficient Walsh block matrix (exact rank 16).
        let walsh = Mat::from_fn(n, n, |i, j| {
            let r = i % 16;
            let c = j % 16;
            if (r & c).count_ones().is_multiple_of(2) {
                1.0
            } else {
                -1.0
            }
        });

        for (label, mat, tol) in [
            ("clustered-1e-11", &clustered, 1.0e-12),
            ("wilkinson", &wilkinson, 1.0e-12),
            ("kms", &kms, 1.0e-12),
            ("hilbert", &hilbert, 1.0e-12),
            ("walsh", &walsh, 1.0e-12),
        ] {
            let (d_sbr, q_sbr) = run_full_sbr_direct(mat.as_ref(), b, Par::Seq);
            verify_symeig_decomp(mat.as_ref(), &d_sbr, q_sbr.as_ref(), tol);

            let ref_eig = SymEig::factor_with_par(mat.as_ref(), Par::Seq).unwrap();
            let norm = frobenius_norm(mat.as_ref()).unwrap().max(1.0);
            let mut vals_only = vec![f64::NAN; n];
            let mut ws = Workspace::new();
            compute_symeig_values_only(mat.as_ref(), &mut vals_only, Par::Seq, &mut ws, Some(b))
                .unwrap();

            for k in 0..n {
                assert!(
                    (d_sbr[k] - ref_eig.eigenvalues()[k]).abs() <= tol * norm,
                    "{label} full SBR eval[{k}] mismatch"
                );
                assert!(
                    (vals_only[k] - ref_eig.eigenvalues()[k]).abs() <= tol * norm,
                    "{label} values-only SBR eval[{k}] mismatch"
                );
            }
        }
    }

    #[test]
    fn values_only_preserves_600_decade_scales_sturm_rank_witness_and_zero_workspace_growth() {
        let orders: &[usize] = if cfg!(miri) { &[33] } else { &[261, 517, 773] };
        for &n in orders {
            let mut ws = Workspace::new();
            let mut out = vec![0.0; n];

            // Warm Workspace on `Mat::zeros(n, n)` (diagonal shortcut) at max tested thread count,
            // poison Workspace with NaNs, then run dense values-only, extreme scales, and row-major
            // views with zero capacity growth!
            let zero = Mat::zeros(n, n);
            symeig_values_only_into(zero.as_ref(), &mut out, Par::Threads(8), &mut ws).unwrap();
            assert!(out.iter().all(|&x| x.to_bits() == 0));
            let warmed_cap = ws.capacity_bytes();
            assert_eq!(
                warmed_cap,
                symeig_values_only_workspace_bytes(n, Par::Threads(8)).unwrap()
            );

            let dense = Mat::from_fn(n, n, |i, j| {
                (((i * 97 + j * 43 + i * j * 11 + 3) % 1009) as f64 - 504.0) / 256.0
            });
            let dense_rm = dense.to_row_major();
            for scale in [1.0e-295, 1.0, 1.0e295] {
                let scaled = Mat::from_fn(n, n, |i, j| dense[(i, j)] * scale);
                let ref_eig = SymEig::factor_with_par(scaled.as_ref(), Par::Seq).unwrap();
                let norm = frobenius_norm(scaled.as_ref()).unwrap();

                ws.try_alloc::<f64>(warmed_cap / 8)
                    .unwrap()
                    .0
                    .fill(f64::NAN);
                ws.reset();
                let mut out_seq = vec![0.0; n];
                symeig_values_only_into(scaled.as_ref(), &mut out_seq, Par::Seq, &mut ws).unwrap();
                assert_eq!(ws.capacity_bytes(), warmed_cap);

                for (k, (&got, &want)) in out_seq.iter().zip(ref_eig.eigenvalues()).enumerate() {
                    assert!(
                        (got - want).abs() <= 1.0e-12 * norm,
                        "n={n}, scale={scale:e}, k={k}: got {got:e} vs {want:e}"
                    );
                }

                #[cfg(feature = "rayon")]
                if !cfg!(miri) {
                    for threads in [2, 4, 8] {
                        let mut out_par = vec![0.0; n];
                        symeig_values_only_into(
                            scaled.as_ref(),
                            &mut out_par,
                            Par::Threads(threads),
                            &mut ws,
                        )
                        .unwrap();
                        assert_eq!(ws.capacity_bytes(), warmed_cap);
                        for (k, (&x, &y)) in out_seq.iter().zip(out_par.iter()).enumerate() {
                            assert_eq!(
                                x.to_bits(),
                                y.to_bits(),
                                "n={n} values-only 1T vs {threads}T mismatch at {k}"
                            );
                        }
                    }
                }
            }

            // Row-major 0-ULP parity with col-major.
            let mut out_cm = vec![0.0; n];
            let mut out_rm = vec![0.0; n];
            symeig_values_only_into(dense.as_ref(), &mut out_cm, Par::Threads(4), &mut ws).unwrap();
            symeig_values_only_into(dense_rm.as_ref(), &mut out_rm, Par::Threads(4), &mut ws)
                .unwrap();
            assert_eq!(ws.capacity_bytes(), warmed_cap);
            for (&x, &y) in out_cm.iter().zip(out_rm.iter()) {
                assert_eq!(x.to_bits(), y.to_bits());
            }

            // Sturm graded tridiagonal midpoint check.
            let tiny = f64::from_bits(1);
            let mut graded = Mat::zeros(n, n);
            graded[(0, 0)] = tiny;
            graded[(1, 1)] = tiny;
            graded[(0, 1)] = 1.0;
            graded[(1, 0)] = 1.0;
            graded[(1, 2)] = 1.0;
            graded[(2, 1)] = 1.0;
            let mut out_graded = vec![0.0; n];
            symeig_values_only_into(graded.as_ref(), &mut out_graded, Par::Seq, &mut ws).unwrap();
            assert_eq!(ws.capacity_bytes(), warmed_cap);
            assert_eq!(out_graded[n - 2].to_bits(), 1);
        }

        // 600-decade diagonal + 2x2 hidden-low-part + lost-mode prime rank witness + atomic errors.
        let tiny = f64::from_bits(1);
        let wide_diag = Mat::from_row_major_slice(
            &[1.0e300, 0.0, 0.0, 0.0, -1.0e300, 0.0, 0.0, 0.0, 1.0e-300],
            3,
            3,
        )
        .unwrap();
        let mut d3 = [0.0; 3];
        symeig_values_only_into(wide_diag.as_ref(), &mut d3, Par::Seq, &mut Workspace::new())
            .unwrap();
        assert_eq!(d3, [-1.0e300, 1.0e-300, 1.0e300]);

        let hidden_pair =
            Mat::from_row_major_slice(&[1.0, 2.0, 2.0_f64.powi(-500), 1.0], 2, 2).unwrap();
        let mut d2 = [0.0; 2];
        symeig_values_only_into(
            hidden_pair.as_ref(),
            &mut d2,
            Par::Seq,
            &mut Workspace::new(),
        )
        .unwrap();
        assert_eq!(d2, [-2.0_f64.powi(-501), 2.0]);

        let lost_mode = Mat::from_row_major_slice(&[2.0 * tiny, tiny, tiny, tiny], 2, 2).unwrap();
        let sentinel = [42.0, -17.0];
        let mut untouched = sentinel;
        assert!(matches!(
            symeig_values_only_into(
                lost_mode.as_ref(),
                &mut untouched,
                Par::Seq,
                &mut Workspace::new()
            ),
            Err(Error::NumericalInstability { .. })
        ));
        assert_eq!(untouched, sentinel);

        // Sturm graded tridiagonal midpoint check is covered in the loop above.
    }

    #[test]
    fn standalone_sy2sb_and_sb2st_preserve_eigenvalues_across_odd_sizes_and_bandwidths() {
        let mut ws = Workspace::new();
        for &(n, b) in &[(5_usize, 2_usize), (19, 4), (37, 8)] {
            let a = Mat::from_fn(n, n, |i, j| {
                let lo = i.min(j);
                let hi = i.max(j);
                (((lo * 53 + hi * 29 + 7) % 199) as f64 - 99.0) / 32.0
            });
            let mut work = a.clone();
            let mut ab = vec![0.0; 2 * b * n];
            let frame = ws
                .try_scope(sy2sb_frame_bytes(n, b, Par::Seq).unwrap())
                .unwrap();
            sy2sb_with_frame(work.as_mut(), &mut ab, None, b, Par::Seq, frame).unwrap();

            let mut d = vec![0.0; n];
            let mut e = vec![0.0; n - 1];
            sb2st_in_place(&mut ab, n, b, &mut d, &mut e, None, Par::Seq).unwrap();

            let empty_q = linearspan_core::MatMut::from_col_major_slice_mut(&mut [], 0, 0).unwrap();
            crate::symeig::tridiag_eig_qr(&mut d, &mut e, empty_q).unwrap();

            let want = SymEig::factor_with_par(a.as_ref(), Par::Seq).unwrap();
            for (k, (&got, &exp)) in d.iter().zip(want.eigenvalues()).enumerate() {
                assert!(
                    (got - exp).abs() < 1.0e-12,
                    "n={n}, b={b}, k={k}: {got} vs {exp}"
                );
            }
        }
    }

    #[test]
    fn extreme_scale_banded_matrices_with_bandwidth_2_to_b_are_not_misclassified_as_tridiagonal() {
        let orders: &[(usize, Option<usize>)] = if cfg!(miri) {
            &[(15, Some(8))]
        } else {
            &[(33, Some(8)), (516, None), (771, None)]
        };

        for &(n, forced_band) in orders {
            let num_blocks = n / 3;
            let mut ws = Workspace::new();

            // 1. 3x3 rank-1 blocks `c * 1 1^T` (`bw = 2 <= b`) at `c = 0.25 * f64::MAX`:
            //    eigenvalues are `0.75 * f64::MAX` (`num_blocks` copies) and `0.0` (`2 * num_blocks`).
            let c_ok = 0.25 * f64::MAX;
            let mut a_ok = Mat::zeros(n, n);
            for blk in 0..num_blocks {
                let base = 3 * blk;
                for i in 0..3 {
                    for j in 0..3 {
                        a_ok[(base + i, base + j)] = c_ok;
                    }
                }
            }
            let mut out = vec![f64::NAN; n];
            match forced_band {
                Some(b) => {
                    compute_symeig_values_only(a_ok.as_ref(), &mut out, Par::Seq, &mut ws, Some(b))
                        .unwrap()
                }
                None => symeig_values_only_into(a_ok.as_ref(), &mut out, Par::Threads(4), &mut ws)
                    .unwrap(),
            }
            let zero_count = n - num_blocks;
            for &z in &out[..zero_count] {
                assert!(
                    z.abs() <= 1.0e-12 * f64::MAX,
                    "n={n}: expected ~0 eigenvalue on 0.25*MAX rank-1 block, got {z:e}"
                );
            }
            let target_ok = 0.75 * f64::MAX;
            for &hi in &out[zero_count..] {
                assert!(
                    hi.is_finite() && (hi - target_ok).abs() <= 1.0e-12 * f64::MAX,
                    "n={n}: expected 0.75*MAX ({target_ok:e}), got {hi:e}"
                );
            }

            // 2. 3x3 rank-1 blocks `c * 1 1^T` at `c = 0.5 * f64::MAX` (true top eigenvalue
            //    `1.5 * f64::MAX > f64::MAX`): must fail closed with `NumericalInstability`
            //    without mutating `out_sentinel`.
            let c_ovf = 0.5 * f64::MAX;
            let mut a_ovf = Mat::zeros(n, n);
            for blk in 0..num_blocks {
                let base = 3 * blk;
                for i in 0..3 {
                    for j in 0..3 {
                        a_ovf[(base + i, base + j)] = c_ovf;
                    }
                }
            }
            let sentinel = vec![-123.0; n];
            let mut out_ovf = sentinel.clone();
            let res_ovf = match forced_band {
                Some(b) => compute_symeig_values_only(
                    a_ovf.as_ref(),
                    &mut out_ovf,
                    Par::Seq,
                    &mut ws,
                    Some(b),
                ),
                None => {
                    symeig_values_only_into(a_ovf.as_ref(), &mut out_ovf, Par::Threads(4), &mut ws)
                }
            };
            assert!(
                matches!(res_ovf, Err(Error::NumericalInstability { .. })),
                "n={n}: expected NumericalInstability on 0.5*MAX 3x3 rank-1 block, got {res_ovf:?}"
            );
            assert_eq!(out_ovf, sentinel);

            // 3. Nonsingular 3x3 blocks `[[0, h, h], [h, h, -h], [h, -h, h]]` (`bw = 2 <= b`)
            //    with `h = 0.45 * f64::MAX`: exact eigenvalues `{-sqrt(2)*h, +sqrt(2)*h, +2*h}`.
            let h = 0.45 * f64::MAX;
            let mut a_nonsing = Mat::zeros(n, n);
            for blk in 0..num_blocks {
                let base = 3 * blk;
                let pat = [[0.0, h, h], [h, h, -h], [h, -h, h]];
                for i in 0..3 {
                    for j in 0..3 {
                        a_nonsing[(base + i, base + j)] = pat[i][j];
                    }
                }
            }
            match forced_band {
                Some(b) => compute_symeig_values_only(
                    a_nonsing.as_ref(),
                    &mut out,
                    Par::Seq,
                    &mut ws,
                    Some(b),
                )
                .unwrap(),
                None => {
                    symeig_values_only_into(a_nonsing.as_ref(), &mut out, Par::Threads(4), &mut ws)
                        .unwrap()
                }
            }
            let rt2_h = core::f64::consts::SQRT_2 * h;
            let two_h = 2.0 * h;
            for &v in &out[..num_blocks] {
                assert!((v + rt2_h).abs() <= 1.0e-12 * f64::MAX, "n={n}: got {v:e}");
            }
            for &v in &out[num_blocks..2 * num_blocks] {
                assert!((v - rt2_h).abs() <= 1.0e-12 * f64::MAX, "n={n}: got {v:e}");
            }
            for &v in &out[2 * num_blocks..] {
                assert!((v - two_h).abs() <= 1.0e-12 * f64::MAX, "n={n}: got {v:e}");
            }

            // 4. Genuine tridiagonal (`bw = 1`) `[f64::MAX, 1.0; 1.0, 0.0]` + zeros:
            //    `is_tridiagonal_lower == true` MUST still restore pair units and recover
            //    `-1.0 / f64::MAX`.
            let mut a_trid = Mat::zeros(n, n);
            a_trid[(0, 0)] = f64::MAX;
            a_trid[(0, 1)] = 1.0;
            a_trid[(1, 0)] = 1.0;
            match forced_band {
                Some(b) => compute_symeig_values_only(
                    a_trid.as_ref(),
                    &mut out,
                    Par::Seq,
                    &mut ws,
                    Some(b),
                )
                .unwrap(),
                None => {
                    symeig_values_only_into(a_trid.as_ref(), &mut out, Par::Threads(4), &mut ws)
                        .unwrap()
                }
            }
            assert_eq!(out[0], -1.0 / f64::MAX);
            assert_eq!(out[n - 1], f64::MAX);
        }
    }

    #[test]
    fn safeguarded_bisect_avoids_underflow_to_pole_and_dlaed4_rejects_nan() {
        let mid_pos = super::safeguarded_bisect(f64::MIN_POSITIVE, 0.5);
        assert!(mid_pos.is_finite() && mid_pos > f64::MIN_POSITIVE && mid_pos < 0.5);

        let mid_neg = super::safeguarded_bisect(-0.5, -f64::MIN_POSITIVE);
        assert!(mid_neg.is_finite() && mid_neg > -0.5 && mid_neg < -f64::MIN_POSITIVE);

        let res = super::solve_secular_dlaed4(&[0.0, 1.0], &[f64::NAN, 1.0], 1.0, 0);
        assert!(matches!(res, Err(Error::NumericalInstability { .. })));
    }
}
