//! `with_fma`-vectorized L1-windowed direct double-shift Francis QR (`LAPACK dlahqr`)
//! and inline fast-path $2 \times 2$ / $3 \times 3$ bulge Householder microkernels.

use linearspan_blas::{blas1::with_fma, householder_reflector};
use linearspan_core::{Error, MatMut, MatRef, Par, Result, WorkspaceFrame};

use crate::{pow2_f64, scale_by_pow2_exp};

use super::{
    EXCEPTIONAL_DAT1, EXCEPTIONAL_DAT2, can_deflate_subdiag, checked_scale,
    copy_col_major_slice_to_view, copy_view_to_col_major_slice, fast_shift_2x2,
    gemm_left_t_in_place, gemm_right_in_place, solve_2x2, verify_imaginary_part,
};

/// Active block crossover at or below which L1-windowed direct double-shift Francis QR (`dlahqr`)
/// finishes the subproblem directly (`LAPACK ilaenv ISPEC=12 NMIN = 75`).
pub(super) const DLAHQR_CROSSOVER: usize = 75;

/// Maximum double-shift iterations per active dimension before failing closed.
pub(super) const MAX_ITERS_PER_EIG: usize = 100;

/// Safe ordinary magnitude thresholds for inline fast-path 2x2 / 3x3 bulge reflectors.
const REFL_LO: f64 = pow2_f64(-400);
const REFL_HI: f64 = pow2_f64(400);

/// Inline fast-path length-2 Householder reflector `(beta, tau, v1)` with exact fallback to
/// [`householder_reflector`] on extreme scales.
#[inline(always)]
pub(super) fn fast_reflector_2(x0: f64, x1: f64) -> Result<(f64, f64, f64)> {
    if x1 == 0.0 && x0.is_finite() {
        return Ok((x0, 0.0, 0.0));
    }
    let scale = x0.abs().max(x1.abs());
    if (REFL_LO..=REFL_HI).contains(&scale) {
        let norm = x0.mul_add(x0, x1 * x1).sqrt();
        let beta = -norm.copysign(x0);
        let tau = (beta - x0) / beta;
        let v1 = x1 / (x0 - beta);
        return Ok((beta, tau, v1));
    }
    let mut v = [x0, x1];
    let (beta, tau) = householder_reflector(&mut v);
    if !beta.is_finite() || !tau.is_finite() {
        return Err(Error::NumericalInstability {
            detail: "Francis QR 2x2 bulge reflector overflowed".to_owned(),
        });
    }
    Ok((beta, tau, v[1]))
}

/// Inline fast-path length-3 Householder reflector `(beta, tau, v1, v2)` with exact fallback to
/// [`householder_reflector`] on extreme scales.
#[inline(always)]
pub(super) fn fast_reflector_3(x0: f64, x1: f64, x2: f64) -> Result<(f64, f64, f64, f64)> {
    if x1 == 0.0 && x2 == 0.0 && x0.is_finite() {
        return Ok((x0, 0.0, 0.0, 0.0));
    }
    let scale = x0.abs().max(x1.abs()).max(x2.abs());
    if (REFL_LO..=REFL_HI).contains(&scale) {
        let tail_sq = x1.mul_add(x1, x2 * x2);
        let norm = x0.mul_add(x0, tail_sq).sqrt();
        let beta = -norm.copysign(x0);
        let tau = (beta - x0) / beta;
        let inv = 1.0 / (x0 - beta);
        return Ok((beta, tau, x1 * inv, x2 * inv));
    }
    let mut v = [x0, x1, x2];
    let (beta, tau) = householder_reflector(&mut v);
    if !beta.is_finite() || !tau.is_finite() {
        return Err(Error::NumericalInstability {
            detail: "Francis QR 3x3 bulge reflector overflowed".to_owned(),
        });
    }
    Ok((beta, tau, v[1], v[2]))
}

/// Inline fast-path length-4 Householder reflector `(beta, tau, v1, v2, v3)` for $2 \times 2$
/// Schur block swaps (`dlaexc`), with exact fallback to [`householder_reflector`] on extreme scales.
#[inline(always)]
pub(super) fn fast_reflector_4(
    x0: f64,
    x1: f64,
    x2: f64,
    x3: f64,
) -> Result<(f64, f64, f64, f64, f64)> {
    if x1 == 0.0 && x2 == 0.0 && x3 == 0.0 && x0.is_finite() {
        return Ok((x0, 0.0, 0.0, 0.0, 0.0));
    }
    let scale = x0.abs().max(x1.abs()).max(x2.abs()).max(x3.abs());
    if (REFL_LO..=REFL_HI).contains(&scale) {
        let tail_sq = x1.mul_add(x1, x2.mul_add(x2, x3 * x3));
        let norm = x0.mul_add(x0, tail_sq).sqrt();
        let beta = -norm.copysign(x0);
        let tau = (beta - x0) / beta;
        let inv = 1.0 / (x0 - beta);
        return Ok((beta, tau, x1 * inv, x2 * inv, x3 * inv));
    }
    let mut v = [x0, x1, x2, x3];
    let (beta, tau) = householder_reflector(&mut v);
    if !beta.is_finite() || !tau.is_finite() {
        return Err(Error::NumericalInstability {
            detail: "RealSchur 4x4 block-swap reflector overflowed".to_owned(),
        });
    }
    Ok((beta, tau, v[1], v[2], v[3]))
}

/// Apply a length-2 (`nr == 2`) or length-3 (`nr == 3`) Householder similarity step on rows/cols
/// `k .. k + nr` of a contiguous column-major `m x m` slice `h_loc` (and optionally right-update
/// rows `u_r0 .. u_r1` of column-major `u_loc` with stride `u_ld`).
///
/// Must be called inside `with_fma` so all slice inner loops compile with inline SIMD FMA.
#[inline(always)]
#[allow(
    clippy::too_many_arguments,
    reason = "Hot bulge microkernel passes scalars and slice bounds directly in registers."
)]
pub(super) fn apply_bulge_slice(
    h_loc: &mut [f64],
    m: usize,
    u_loc: Option<(&mut [f64], usize, usize, usize)>,
    k: usize,
    nr: usize,
    tau: f64,
    v1: f64,
    v2: f64,
    col_start: usize,
    col_end: usize,
    row_start: usize,
    row_end: usize,
) {
    if tau == 0.0 {
        return;
    }
    let ntau = -tau;
    if nr == 3 {
        let left_slice = &mut h_loc[col_start * m..col_end * m];
        let n_cols = col_end - col_start;
        let groups = n_cols / 4;
        let (quads, rem_cols) = left_slice.split_at_mut(groups * 4 * m);
        for quad in quads.chunks_exact_mut(4 * m) {
            let (q0, rest) = quad.split_at_mut(m);
            let (q1, rest) = rest.split_at_mut(m);
            let (q2, q3) = rest.split_at_mut(m);
            let s0 = &mut q0[k..k + 3];
            let s1 = &mut q1[k..k + 3];
            let s2 = &mut q2[k..k + 3];
            let s3 = &mut q3[k..k + 3];

            let nf0 = ntau * v2.mul_add(s0[2], v1.mul_add(s0[1], s0[0]));
            let nf1 = ntau * v2.mul_add(s1[2], v1.mul_add(s1[1], s1[0]));
            let nf2 = ntau * v2.mul_add(s2[2], v1.mul_add(s2[1], s2[0]));
            let nf3 = ntau * v2.mul_add(s3[2], v1.mul_add(s3[1], s3[0]));

            s0[0] += nf0;
            s0[1] = nf0.mul_add(v1, s0[1]);
            s0[2] = nf0.mul_add(v2, s0[2]);

            s1[0] += nf1;
            s1[1] = nf1.mul_add(v1, s1[1]);
            s1[2] = nf1.mul_add(v2, s1[2]);

            s2[0] += nf2;
            s2[1] = nf2.mul_add(v1, s2[1]);
            s2[2] = nf2.mul_add(v2, s2[2]);

            s3[0] += nf3;
            s3[1] = nf3.mul_add(v1, s3[1]);
            s3[2] = nf3.mul_add(v2, s3[2]);
        }
        for col in rem_cols.chunks_exact_mut(m) {
            let sub = &mut col[k..k + 3];
            let h0 = sub[0];
            let h1 = sub[1];
            let h2 = sub[2];
            let nf = ntau * v2.mul_add(h2, v1.mul_add(h1, h0));
            sub[0] = h0 + nf;
            sub[1] = nf.mul_add(v1, h1);
            sub[2] = nf.mul_add(v2, h2);
        }
        {
            let (_, rest) = h_loc.split_at_mut(k * m);
            let (c0_all, rest) = rest.split_at_mut(m);
            let (c1_all, rest) = rest.split_at_mut(m);
            let c2_all = &mut rest[..m];
            let c0 = &mut c0_all[row_start..row_end];
            let c1 = &mut c1_all[row_start..row_end];
            let c2 = &mut c2_all[row_start..row_end];
            for ((x0, x1), x2) in c0.iter_mut().zip(c1.iter_mut()).zip(c2.iter_mut()) {
                let h0 = *x0;
                let h1 = *x1;
                let h2 = *x2;
                let nf = ntau * v2.mul_add(h2, v1.mul_add(h1, h0));
                *x0 = h0 + nf;
                *x1 = nf.mul_add(v1, h1);
                *x2 = nf.mul_add(v2, h2);
            }
        }
        if let Some((u_slice, u_ld, u_r0, u_r1)) = u_loc {
            let (_, rest) = u_slice.split_at_mut(k * u_ld);
            let (c0_all, rest) = rest.split_at_mut(u_ld);
            let (c1_all, rest) = rest.split_at_mut(u_ld);
            let c2_all = &mut rest[..u_ld];
            let c0 = &mut c0_all[u_r0..u_r1];
            let c1 = &mut c1_all[u_r0..u_r1];
            let c2 = &mut c2_all[u_r0..u_r1];
            for ((z0, z1), z2) in c0.iter_mut().zip(c1.iter_mut()).zip(c2.iter_mut()) {
                let a0 = *z0;
                let a1 = *z1;
                let a2 = *z2;
                let nf = ntau * v2.mul_add(a2, v1.mul_add(a1, a0));
                *z0 = a0 + nf;
                *z1 = nf.mul_add(v1, a1);
                *z2 = nf.mul_add(v2, a2);
            }
        }
    } else {
        let left_slice = &mut h_loc[col_start * m..col_end * m];
        let n_cols = col_end - col_start;
        let groups = n_cols / 4;
        let (quads, rem_cols) = left_slice.split_at_mut(groups * 4 * m);
        for quad in quads.chunks_exact_mut(4 * m) {
            let (q0, rest) = quad.split_at_mut(m);
            let (q1, rest) = rest.split_at_mut(m);
            let (q2, q3) = rest.split_at_mut(m);
            let s0 = &mut q0[k..k + 2];
            let s1 = &mut q1[k..k + 2];
            let s2 = &mut q2[k..k + 2];
            let s3 = &mut q3[k..k + 2];

            let nf0 = ntau * v1.mul_add(s0[1], s0[0]);
            let nf1 = ntau * v1.mul_add(s1[1], s1[0]);
            let nf2 = ntau * v1.mul_add(s2[1], s2[0]);
            let nf3 = ntau * v1.mul_add(s3[1], s3[0]);

            s0[0] += nf0;
            s0[1] = nf0.mul_add(v1, s0[1]);
            s1[0] += nf1;
            s1[1] = nf1.mul_add(v1, s1[1]);
            s2[0] += nf2;
            s2[1] = nf2.mul_add(v1, s2[1]);
            s3[0] += nf3;
            s3[1] = nf3.mul_add(v1, s3[1]);
        }
        for col in rem_cols.chunks_exact_mut(m) {
            let sub = &mut col[k..k + 2];
            let h0 = sub[0];
            let h1 = sub[1];
            let nf = ntau * v1.mul_add(h1, h0);
            sub[0] = h0 + nf;
            sub[1] = nf.mul_add(v1, h1);
        }
        {
            let (_, rest) = h_loc.split_at_mut(k * m);
            let (c0_all, rest) = rest.split_at_mut(m);
            let c1_all = &mut rest[..m];
            let c0 = &mut c0_all[row_start..row_end];
            let c1 = &mut c1_all[row_start..row_end];
            for (x0, x1) in c0.iter_mut().zip(c1.iter_mut()) {
                let h0 = *x0;
                let h1 = *x1;
                let nf = ntau * v1.mul_add(h1, h0);
                *x0 = h0 + nf;
                *x1 = nf.mul_add(v1, h1);
            }
        }
        if let Some((u_slice, u_ld, u_r0, u_r1)) = u_loc {
            let (_, rest) = u_slice.split_at_mut(k * u_ld);
            let (c0_all, rest) = rest.split_at_mut(u_ld);
            let c1_all = &mut rest[..u_ld];
            let c0 = &mut c0_all[u_r0..u_r1];
            let c1 = &mut c1_all[u_r0..u_r1];
            for (z0, z1) in c0.iter_mut().zip(c1.iter_mut()) {
                let a0 = *z0;
                let a1 = *z1;
                let nf = ntau * v1.mul_add(a1, a0);
                *z0 = a0 + nf;
                *z1 = nf.mul_add(v1, a1);
            }
        }
    }
}

#[inline(always)]
fn apply_givens_2x2_slice(
    h_loc: &mut [f64],
    u_loc: Option<&mut [f64]>,
    m: usize,
    i0: usize,
    cs: f64,
    sn: f64,
) {
    let i1 = i0 + 1;
    for col in h_loc[(i1 + 1) * m..m * m].chunks_exact_mut(m) {
        let x = col[i0];
        let y = col[i1];
        col[i0] = cs.mul_add(x, sn * y);
        col[i1] = cs.mul_add(y, -sn * x);
    }
    if i0 > 0 {
        let (_, rest) = h_loc.split_at_mut(i0 * m);
        let (c0, rest) = rest.split_at_mut(m);
        let c1 = &mut rest[..m];
        for (x, y) in c0[..i0].iter_mut().zip(c1[..i0].iter_mut()) {
            let xv = *x;
            let yv = *y;
            *x = cs.mul_add(xv, sn * yv);
            *y = cs.mul_add(yv, -sn * xv);
        }
    }
    if let Some(u_slice) = u_loc {
        let (_, rest) = u_slice.split_at_mut(i0 * m);
        let (c0, rest) = rest.split_at_mut(m);
        let c1 = &mut rest[..m];
        for (x, y) in c0[..m].iter_mut().zip(c1[..m].iter_mut()) {
            let xv = *x;
            let yv = *y;
            *x = cs.mul_add(xv, sn * yv);
            *y = cs.mul_add(yv, -sn * xv);
        }
    }
}

/// Converge contiguous column-major $m \times m$ Hessenberg slice `h_loc` on `[base_lo..base_hi)`
/// via direct Francis implicit double-shift QR (`LAPACK dlahqr`), optionally accumulating into
/// column-major $m \times m$ `u_loc`.
pub(super) fn dlahqr_slice(
    h_loc: &mut [f64],
    mut u_loc: Option<&mut [f64]>,
    m: usize,
    base_lo: usize,
    base_hi: usize,
    want_full_t: bool,
) -> Result<()> {
    let orthogonal = want_full_t || u_loc.is_some();
    let mut hi = base_hi;
    let active_span = base_hi.saturating_sub(base_lo).max(1);
    let max_total_iters = MAX_ITERS_PER_EIG.saturating_mul(active_span);
    let mut total_iters = 0_usize;
    let mut stag_iters = 0_usize;

    with_fma(
        #[inline(always)]
        || -> Result<()> {
            while hi > base_lo {
                let mut lo = hi - 1;
                while lo > base_lo {
                    let sub = h_loc[(lo - 1) * m + lo].abs();
                    if sub == 0.0 {
                        break;
                    }
                    let a = h_loc[(lo - 1) * m + (lo - 1)];
                    let d = h_loc[lo * m + lo];
                    if sub <= f64::EPSILON * a.abs() + f64::EPSILON * d.abs() {
                        let pair = lo + 1 == hi
                            && (lo == base_lo + 1 || h_loc[(lo - 2) * m + (lo - 1)] == 0.0);
                        let b = h_loc[lo * m + (lo - 1)].abs();
                        if can_deflate_subdiag(a, b, sub, d, pair)? {
                            h_loc[(lo - 1) * m + lo] = 0.0;
                            break;
                        }
                    }
                    lo -= 1;
                }

                let block_size = hi - lo;
                if block_size == 1 {
                    hi = lo;
                    stag_iters = 0;
                    continue;
                }
                if block_size == 2 {
                    let i0 = lo;
                    let i1 = lo + 1;
                    let entries = [
                        h_loc[i0 * m + i0],
                        h_loc[i1 * m + i0],
                        h_loc[i0 * m + i1],
                        h_loc[i1 * m + i1],
                    ];
                    let shift = if entries.iter().all(|x| x.abs() <= f64::MIN_POSITIVE) {
                        1022
                    } else {
                        0
                    };
                    let [a, b, c, d] = entries.map(|x| scale_by_pow2_exp(x, shift));
                    let s2 = solve_2x2(a, b, c, d, orthogonal)?;
                    h_loc[i0 * m + i0] = checked_scale(s2.a, -shift)?;
                    h_loc[i1 * m + i0] = checked_scale(s2.b, -shift)?;
                    h_loc[i0 * m + i1] = checked_scale(s2.c, -shift)?;
                    h_loc[i1 * m + i1] = checked_scale(s2.d, -shift)?;
                    if shift != 0 && s2.eig1.im != 0.0 {
                        verify_imaginary_part(
                            h_loc[i1 * m + i0],
                            h_loc[i0 * m + i1],
                            checked_scale(s2.eig1.im, -shift)?,
                        )?;
                    }
                    if orthogonal && (s2.cs != 1.0 || s2.sn != 0.0) {
                        apply_givens_2x2_slice(h_loc, u_loc.as_deref_mut(), m, i0, s2.cs, s2.sn);
                    }
                    hi = lo;
                    stag_iters = 0;
                    continue;
                }

                total_iters += 1;
                stag_iters += 1;
                if total_iters > max_total_iters {
                    return Err(Error::ConvergenceFailure {
                        algorithm: "Francis double-shift Real Schur QR".to_owned(),
                        iterations: total_iters,
                        detail: format!("failed to converge active Hessenberg block [{lo}..{hi})"),
                    });
                }

                let (rt1r, rt1i, rt2r, rt2i) = if stag_iters == 10 || stag_iters == 30 {
                    let s =
                        h_loc[(hi - 2) * m + (hi - 1)].abs() + h_loc[(hi - 3) * m + (hi - 2)].abs();
                    let a_ad = EXCEPTIONAL_DAT1.mul_add(s, h_loc[(hi - 1) * m + (hi - 1)]);
                    let b_ad = EXCEPTIONAL_DAT2 * s;
                    fast_shift_2x2(a_ad, b_ad, s, a_ad)?
                } else if stag_iters.is_multiple_of(10) {
                    let s = h_loc[lo * m + (lo + 1)].abs() + h_loc[(lo + 1) * m + (lo + 2)].abs();
                    let a_ad = EXCEPTIONAL_DAT1.mul_add(s, h_loc[lo * m + lo]);
                    let b_ad = EXCEPTIONAL_DAT2 * s;
                    fast_shift_2x2(a_ad, b_ad, s, a_ad)?
                } else {
                    let m1 = hi - 2;
                    let m2 = hi - 1;
                    fast_shift_2x2(
                        h_loc[m1 * m + m1],
                        h_loc[m2 * m + m1],
                        h_loc[m1 * m + m2],
                        h_loc[m2 * m + m2],
                    )?
                };

                let mut start_m = lo;
                let mut v_init = [0.0_f64; 3];
                for p in (lo..=(hi - 3)).rev() {
                    let h_mm = h_loc[p * m + p];
                    let h_m1m1 = h_loc[(p + 1) * m + (p + 1)];
                    let h_m1m = h_loc[p * m + (p + 1)];
                    let s = (h_mm - rt2r).abs() + rt2i.abs() + h_m1m.abs();
                    if s == 0.0 {
                        v_init = [0.0, 0.0, 0.0];
                    } else {
                        let h21s = h_m1m / s;
                        let mut v0 = h21s * h_loc[(p + 1) * m + p]
                            + (h_mm - rt1r) * ((h_mm - rt2r) / s)
                            - rt1i * (rt2i / s);
                        let mut v1 = h21s * (h_mm + h_m1m1 - rt1r - rt2r);
                        let mut v2 = h21s * h_loc[(p + 1) * m + (p + 2)];
                        let s_norm = v0.abs() + v1.abs() + v2.abs();
                        if s_norm > 0.0 {
                            let inv_s = 1.0 / s_norm;
                            v0 *= inv_s;
                            v1 *= inv_s;
                            v2 *= inv_s;
                        }
                        v_init = [v0, v1, v2];
                    }
                    start_m = p;
                    if p == lo {
                        break;
                    }
                    let lhs = h_loc[(p - 1) * m + p].abs() * (v_init[1].abs() + v_init[2].abs());
                    let diag_scale = h_loc[(p - 1) * m + (p - 1)].abs() + h_mm.abs() + h_m1m1.abs();
                    if lhs <= f64::EPSILON * v_init[0].abs() * diag_scale {
                        break;
                    }
                }

                let col_end = if orthogonal { m } else { hi };
                let row_start = if orthogonal { 0 } else { lo };

                for k in start_m..(hi - 1) {
                    let nr = (hi - k).min(3);
                    let (beta, tau, v1, v2) = if nr == 3 {
                        let (x0, x1, x2) = if k > start_m {
                            let prev = (k - 1) * m;
                            (h_loc[prev + k], h_loc[prev + k + 1], h_loc[prev + k + 2])
                        } else {
                            (v_init[0], v_init[1], v_init[2])
                        };
                        fast_reflector_3(x0, x1, x2)?
                    } else {
                        let (x0, x1) = if k > start_m {
                            let prev = (k - 1) * m;
                            (h_loc[prev + k], h_loc[prev + k + 1])
                        } else {
                            (v_init[0], v_init[1])
                        };
                        let (b, t, v1) = fast_reflector_2(x0, x1)?;
                        (b, t, v1, 0.0)
                    };

                    if k > start_m {
                        let prev = (k - 1) * m;
                        h_loc[prev + k] = beta;
                        h_loc[prev + k + 1] = 0.0;
                        if nr == 3 {
                            h_loc[prev + k + 2] = 0.0;
                        }
                    } else if start_m > lo {
                        h_loc[(k - 1) * m + k] *= 1.0 - tau;
                    }

                    let row_end = (k + nr + 1).min(hi);
                    apply_bulge_slice(
                        h_loc,
                        m,
                        u_loc.as_deref_mut().map(|u| (u, m, 0, m)),
                        k,
                        nr,
                        tau,
                        v1,
                        v2,
                        k,
                        col_end,
                        row_start,
                        row_end,
                    );
                }
            }
            Ok(())
        },
    )
}

/// Converge an active subblock `H[block_lo..block_hi, block_lo..block_hi]` of arbitrary size
/// (`m > DLAHQR_CROSSOVER`) directly in place on column-major `h` (and `z` when present) using
/// strictly `0` workspace bytes (stagnation fallback).
pub(super) fn converge_block_in_place_fallback(
    mut h: MatMut<'_, f64>,
    z: Option<MatMut<'_, f64>>,
    block_lo: usize,
    block_hi: usize,
    want_t: bool,
) -> Result<()> {
    let n = h.nrows();
    if block_hi <= block_lo + 1 {
        return Ok(());
    }
    let h_slice = h
        .try_as_col_major_slice_mut()
        .ok_or_else(|| Error::InvalidInput {
            detail: "dlahqr in-place fallback requires column-major H".to_owned(),
        })?;
    if let Some(mut z_mat) = z {
        let z_slice = z_mat
            .try_as_col_major_slice_mut()
            .ok_or_else(|| Error::InvalidInput {
                detail: "dlahqr in-place fallback requires column-major Z".to_owned(),
            })?;
        dlahqr_slice(h_slice, Some(z_slice), n, block_lo, block_hi, true)
    } else {
        dlahqr_slice(h_slice, None, n, block_lo, block_hi, want_t)
    }
}

/// Converge an isolated active subblock `H[block_lo..block_hi, block_lo..block_hi]` of size
/// `m = block_hi - block_lo <= DLAHQR_CROSSOVER` in L1 cache and flush off-diagonal updates to
/// `H` and `Z` via BLAS-3 GEMM.
pub(super) fn converge_small_block_windowed(
    mut h: MatMut<'_, f64>,
    mut z: Option<MatMut<'_, f64>>,
    block_lo: usize,
    block_hi: usize,
    want_t: bool,
    par: Par,
    frame: WorkspaceFrame<'_>,
) -> Result<()> {
    let n = h.nrows();
    let m = block_hi - block_lo;
    let want_z = z.is_some();
    if m <= 1 {
        return Ok(());
    }

    if block_lo == 0
        && block_hi == n
        && let Some(h_slice) = h.reborrow_mut().try_as_col_major_slice_mut()
    {
        if let Some(z_mat) = z.as_mut() {
            if let Some(z_slice) = z_mat.reborrow_mut().try_as_col_major_slice_mut() {
                return dlahqr_slice(h_slice, Some(z_slice), n, 0, n, true);
            }
        } else {
            return dlahqr_slice(h_slice, None, n, 0, n, want_t);
        }
    }

    if !want_t && !want_z {
        let (h_loc, _) = frame.try_alloc::<f64>(m * m)?;
        copy_view_to_col_major_slice(h.as_ref().submatrix(block_lo, block_lo, m, m)?, h_loc);
        dlahqr_slice(h_loc, None, m, 0, m, false)?;
        copy_col_major_slice_to_view(
            h_loc,
            h.reborrow_mut().submatrix_mut(block_lo, block_lo, m, m)?,
        );
        return Ok(());
    }

    let (h_loc, frame) = frame.try_alloc::<f64>(m * m)?;
    let (u_loc, rest_frame) = frame.try_alloc_zeroed::<f64>(m * m)?;
    copy_view_to_col_major_slice(h.as_ref().submatrix(block_lo, block_lo, m, m)?, h_loc);
    for c in 0..m {
        u_loc[c * m + c] = 1.0;
    }
    dlahqr_slice(h_loc, Some(u_loc), m, 0, m, true)?;
    copy_col_major_slice_to_view(
        h_loc,
        h.reborrow_mut().submatrix_mut(block_lo, block_lo, m, m)?,
    );

    let max_rows = block_lo.max(n - block_hi).max(if want_z { n } else { 0 });
    if max_rows > 0 {
        let (tmp_buf, mut gemm_frame) = rest_frame.try_alloc::<f64>(max_rows * m)?;
        let u_ref = MatRef::from_col_major_slice(u_loc, m, m)?;

        if block_lo > 0 {
            let h_top_mut = h.reborrow_mut().submatrix_mut(0, block_lo, block_lo, m)?;
            gemm_right_in_place(h_top_mut, u_ref, tmp_buf, par, gemm_frame.reborrow())?;
        }
        let right_cols = n - block_hi;
        if right_cols > 0 {
            let h_right_mut = h
                .reborrow_mut()
                .submatrix_mut(block_lo, block_hi, m, right_cols)?;
            gemm_left_t_in_place(u_ref, h_right_mut, tmp_buf, par, gemm_frame.reborrow())?;
        }
        if let Some(z_mat) = z {
            let z_sub_mut = z_mat.submatrix_mut(0, block_lo, n, m)?;
            gemm_right_in_place(z_sub_mut, u_ref, tmp_buf, par, gemm_frame)?;
        }
    }

    Ok(())
}
