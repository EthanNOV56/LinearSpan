//! Strict non-FMA single-RHS, certified single-RHS (`project_certified*`), and 128-row × 4-RHS
//! strip-tiled multi-RHS projection routines for [`CertifiedMgs2Projector`].
//!
//! All evaluation loops forbid FMA contraction and OS `libm` calls and execute the exact
//! canonical 4-lane reduction and ascending basis-column subtraction order, guaranteeing `0`-ULP
//! bitwise identity between single-RHS [`CertifiedMgs2Projector::project_in_place`] and multi-RHS
//! [`CertifiedMgs2Projector::project_mat_into`] across column-major, row-major, and strided views.

#![forbid(unsafe_code)]

use linearspan_core::{
    Col, Error, Mat, MatMut, MatRef, Result, Workspace, WorkspaceFrame, two_sum,
    validate_finite_mat_named, validate_finite_slice_named,
};

use crate::{ilog2_floor_pos, pow2_f64, scale_by_pow2_exp};

use super::certified::{
    CertifiedMgs2Projector, SUBNORMAL_MIN, U_F64, dekker_two_prod_in_range, dot_rounding_depth,
    gamma, inflate_norm_upper,
};
use super::{PANEL_ROW_BLK, SMALL_MGS_MAX_RANK, check_mat_bytes, dim_mismatch};

/// Lower threshold $2^{-800}$ below which weighted squared norms switch to exact power-of-two
/// prescaled evaluation to avoid subnormal rounding or underflow.
const NORM_FAST_FLOOR: f64 = pow2_f64(-800);

/// Canonical 4-lane non-FMA IEEE-754 inner product with fixed parenthesization
/// `(s[0] + s[1]) + (s[2] + s[3]) + tail`, guaranteeing `0`-ULP invariance across all targets.
#[inline(always)]
pub(super) fn dot_non_fma_4lane(a: &[f64], b: &[f64]) -> f64 {
    let (ac, ar) = a.as_chunks::<4>();
    let (bc, br) = b.as_chunks::<4>();
    let mut s = [0.0_f64; 4];
    for (ua, ub) in ac.iter().zip(bc) {
        s[0] += ua[0] * ub[0];
        s[1] += ua[1] * ub[1];
        s[2] += ua[2] * ub[2];
        s[3] += ua[3] * ub[3];
    }
    let mut total = (s[0] + s[1]) + (s[2] + s[3]);
    for (&x, &y) in ar.iter().zip(br) {
        total += x * y;
    }
    total
}

/// 4-column batched strict non-FMA inner products `coeff[j] = dot_non_fma_4lane(qw_j, y)` with
/// `0`-ULP bitwise parity against sequential [`dot_non_fma_4lane`] calls and 4x lower `y` traffic.
#[inline(always)]
pub(super) fn dot_4col_non_fma_4lane(
    qw_hat_flat: &[f64],
    m: usize,
    y: &[f64],
    coeff: &mut [f64],
    err_msg: &'static str,
) -> Result<()> {
    let r = coeff.len();
    let (yc, yr) = y.as_chunks::<4>();
    let full_m4 = yc.len() * 4;
    let mut j = 0_usize;
    while j + 4 <= r {
        let q0 = qw_hat_flat[j * m..j * m + full_m4].as_chunks::<4>().0;
        let q1 = qw_hat_flat[(j + 1) * m..(j + 1) * m + full_m4]
            .as_chunks::<4>()
            .0;
        let q2 = qw_hat_flat[(j + 2) * m..(j + 2) * m + full_m4]
            .as_chunks::<4>()
            .0;
        let q3 = qw_hat_flat[(j + 3) * m..(j + 3) * m + full_m4]
            .as_chunks::<4>()
            .0;
        let (mut s0, mut s1, mut s2, mut s3) =
            ([0.0_f64; 4], [0.0_f64; 4], [0.0_f64; 4], [0.0_f64; 4]);
        for (idx, &yv) in yc.iter().enumerate() {
            let (u0, u1, u2, u3) = (q0[idx], q1[idx], q2[idx], q3[idx]);
            for lane in 0..4 {
                s0[lane] += u0[lane] * yv[lane];
                s1[lane] += u1[lane] * yv[lane];
                s2[lane] += u2[lane] * yv[lane];
                s3[lane] += u3[lane] * yv[lane];
            }
        }
        let sums = [s0, s1, s2, s3];
        for (c, sc) in sums.iter().enumerate() {
            let mut tot = (sc[0] + sc[1]) + (sc[2] + sc[3]);
            let qt = &qw_hat_flat[(j + c) * m + full_m4..(j + c + 1) * m];
            for (&qv, &yv) in qt.iter().zip(yr) {
                tot += qv * yv;
            }
            if !tot.is_finite() {
                return Err(Error::NumericalInstability {
                    detail: err_msg.to_owned(),
                });
            }
            coeff[j + c] = tot;
        }
        j += 4;
    }
    while j < r {
        let cj = dot_non_fma_4lane(&qw_hat_flat[j * m..(j + 1) * m], y);
        if !cj.is_finite() {
            return Err(Error::NumericalInstability {
                detail: err_msg.to_owned(),
            });
        }
        coeff[j] = cj;
        j += 1;
    }
    Ok(())
}

#[inline(always)]
fn slice_all_finite_4lane(xs: &[f64]) -> bool {
    let (chunks, tail) = xs.as_chunks::<4>();
    let mut ok = [true; 4];
    for c in chunks {
        ok[0] &= c[0].is_finite();
        ok[1] &= c[1].is_finite();
        ok[2] &= c[2].is_finite();
        ok[3] &= c[3].is_finite();
    }
    let mut all = (ok[0] & ok[1]) & (ok[2] & ok[3]);
    for &x in tail {
        all &= x.is_finite();
    }
    all
}

/// 16-row register-blocked unit-stride non-FMA subtraction `y -= hat_Q * coeff` in strictly
/// ascending `j = 0..r` order (`0`-ULP identical to per-row inner `j`, reading/writing `y` once
/// per tile in 4 YMM registers with hoisted finiteness verification).
#[inline(always)]
pub(super) fn sub_q_coeff_strip_tiled(
    q_hat_flat: &[f64],
    m: usize,
    y: &mut [f64],
    coeff: &[f64],
    err_msg: &'static str,
) -> Result<()> {
    let full_m16 = (m / 16) * 16;
    let mut r0 = 0_usize;
    while r0 < full_m16 {
        let mut c0 = [y[r0], y[r0 + 1], y[r0 + 2], y[r0 + 3]];
        let mut c1 = [y[r0 + 4], y[r0 + 5], y[r0 + 6], y[r0 + 7]];
        let mut c2 = [y[r0 + 8], y[r0 + 9], y[r0 + 10], y[r0 + 11]];
        let mut c3 = [y[r0 + 12], y[r0 + 13], y[r0 + 14], y[r0 + 15]];
        for (j, &cj) in coeff.iter().enumerate() {
            let q = &q_hat_flat[j * m + r0..j * m + r0 + 16];
            for l in 0..4 {
                c0[l] -= q[l] * cj;
                c1[l] -= q[l + 4] * cj;
                c2[l] -= q[l + 8] * cj;
                c3[l] -= q[l + 12] * cj;
            }
        }
        y[r0..r0 + 4].copy_from_slice(&c0);
        y[r0 + 4..r0 + 8].copy_from_slice(&c1);
        y[r0 + 8..r0 + 12].copy_from_slice(&c2);
        y[r0 + 12..r0 + 16].copy_from_slice(&c3);
        r0 += 16;
    }
    if full_m16 < m {
        let y_tail = &mut y[full_m16..m];
        for (j, &cj) in coeff.iter().enumerate() {
            let q_tail = &q_hat_flat[j * m + full_m16..(j + 1) * m];
            for (yi, &qi) in y_tail.iter_mut().zip(q_tail) {
                *yi -= qi * cj;
            }
        }
    }
    if !slice_all_finite_4lane(y) {
        return Err(Error::NumericalInstability {
            detail: err_msg.to_owned(),
        });
    }
    Ok(())
}

/// 16-row register-blocked non-FMA subtraction `y -= hat_Q * coeff` fused with
/// `sum_abs_out[i] = |y_in[i]| + |y_out[i]|` in a single pass over `y`.
#[inline(always)]
pub(super) fn sub_q_coeff_strip_tiled_abs_sum(
    q_hat_flat: &[f64],
    m: usize,
    y: &mut [f64],
    sum_abs_out: &mut [f64],
    coeff: &[f64],
    err_msg: &'static str,
) -> Result<()> {
    let full_m16 = (m / 16) * 16;
    let mut r0 = 0_usize;
    while r0 < full_m16 {
        let mut c0 = [y[r0], y[r0 + 1], y[r0 + 2], y[r0 + 3]];
        let mut c1 = [y[r0 + 4], y[r0 + 5], y[r0 + 6], y[r0 + 7]];
        let mut c2 = [y[r0 + 8], y[r0 + 9], y[r0 + 10], y[r0 + 11]];
        let mut c3 = [y[r0 + 12], y[r0 + 13], y[r0 + 14], y[r0 + 15]];
        let a0 = [c0[0].abs(), c0[1].abs(), c0[2].abs(), c0[3].abs()];
        let a1 = [c1[0].abs(), c1[1].abs(), c1[2].abs(), c1[3].abs()];
        let a2 = [c2[0].abs(), c2[1].abs(), c2[2].abs(), c2[3].abs()];
        let a3 = [c3[0].abs(), c3[1].abs(), c3[2].abs(), c3[3].abs()];
        for (j, &cj) in coeff.iter().enumerate() {
            let q = &q_hat_flat[j * m + r0..j * m + r0 + 16];
            for l in 0..4 {
                c0[l] -= q[l] * cj;
                c1[l] -= q[l + 4] * cj;
                c2[l] -= q[l + 8] * cj;
                c3[l] -= q[l + 12] * cj;
            }
        }
        y[r0..r0 + 4].copy_from_slice(&c0);
        y[r0 + 4..r0 + 8].copy_from_slice(&c1);
        y[r0 + 8..r0 + 12].copy_from_slice(&c2);
        y[r0 + 12..r0 + 16].copy_from_slice(&c3);
        let a_out = &mut sum_abs_out[r0..r0 + 16];
        for l in 0..4 {
            a_out[l] = a0[l] + c0[l].abs();
            a_out[l + 4] = a1[l] + c1[l].abs();
            a_out[l + 8] = a2[l] + c2[l].abs();
            a_out[l + 12] = a3[l] + c3[l].abs();
        }
        r0 += 16;
    }
    if full_m16 < m {
        for (dst, &yi) in sum_abs_out[full_m16..m].iter_mut().zip(&y[full_m16..m]) {
            *dst = yi.abs();
        }
        let y_tail = &mut y[full_m16..m];
        for (j, &cj) in coeff.iter().enumerate() {
            let q_tail = &q_hat_flat[j * m + full_m16..(j + 1) * m];
            for (yi, &qi) in y_tail.iter_mut().zip(q_tail) {
                *yi -= qi * cj;
            }
        }
        for (dst, &yi) in sum_abs_out[full_m16..m].iter_mut().zip(&y[full_m16..m]) {
            *dst += yi.abs();
        }
    }
    if !slice_all_finite_4lane(y) {
        return Err(Error::NumericalInstability {
            detail: err_msg.to_owned(),
        });
    }
    Ok(())
}

#[inline(always)]
fn dot2_merge_4lane(s_hi: [f64; 4], s_lo: [f64; 4], abs_sum: [f64; 4], init_hi: f64) -> (f64, f64) {
    let (a_hi, e0) = two_sum(s_hi[0], s_hi[1]);
    let (b_hi, e1) = two_sum(s_hi[2], s_hi[3]);
    let (ab_hi, e2) = two_sum(a_hi, b_hi);
    let (t_hi, e3) = two_sum(init_hi, ab_hi);
    let lo = ((s_lo[0] + s_lo[1]) + (s_lo[2] + s_lo[3])) + ((e0 + e1) + (e2 + e3));
    let abs_tot = init_hi.abs() + ((abs_sum[0] + abs_sum[1]) + (abs_sum[2] + abs_sum[3]));
    (t_hi + lo, abs_tot)
}

/// Veltkamp-Dekker splitting constant $2^{27} + 1$.
const DEKKER_SPLIT_4: f64 = 134_217_729.0;

#[inline(always)]
fn dekker_two_prod_4(a: [f64; 4], b: [f64; 4]) -> ([f64; 4], [f64; 4]) {
    let hi = [a[0] * b[0], a[1] * b[1], a[2] * b[2], a[3] * b[3]];
    let ca = [
        DEKKER_SPLIT_4 * a[0],
        DEKKER_SPLIT_4 * a[1],
        DEKKER_SPLIT_4 * a[2],
        DEKKER_SPLIT_4 * a[3],
    ];
    let a_hi = [
        ca[0] - (ca[0] - a[0]),
        ca[1] - (ca[1] - a[1]),
        ca[2] - (ca[2] - a[2]),
        ca[3] - (ca[3] - a[3]),
    ];
    let a_lo = [
        a[0] - a_hi[0],
        a[1] - a_hi[1],
        a[2] - a_hi[2],
        a[3] - a_hi[3],
    ];
    let cb = [
        DEKKER_SPLIT_4 * b[0],
        DEKKER_SPLIT_4 * b[1],
        DEKKER_SPLIT_4 * b[2],
        DEKKER_SPLIT_4 * b[3],
    ];
    let b_hi = [
        cb[0] - (cb[0] - b[0]),
        cb[1] - (cb[1] - b[1]),
        cb[2] - (cb[2] - b[2]),
        cb[3] - (cb[3] - b[3]),
    ];
    let b_lo = [
        b[0] - b_hi[0],
        b[1] - b_hi[1],
        b[2] - b_hi[2],
        b[3] - b_hi[3],
    ];
    let err1 = [
        hi[0] - a_hi[0] * b_hi[0],
        hi[1] - a_hi[1] * b_hi[1],
        hi[2] - a_hi[2] * b_hi[2],
        hi[3] - a_hi[3] * b_hi[3],
    ];
    let err2 = [
        err1[0] - a_lo[0] * b_hi[0],
        err1[1] - a_lo[1] * b_hi[1],
        err1[2] - a_lo[2] * b_hi[2],
        err1[3] - a_lo[3] * b_hi[3],
    ];
    let err3 = [
        err2[0] - a_hi[0] * b_lo[0],
        err2[1] - a_hi[1] * b_lo[1],
        err2[2] - a_hi[2] * b_lo[2],
        err2[3] - a_hi[3] * b_lo[3],
    ];
    let lo = [
        a_lo[0] * b_lo[0] - err3[0],
        a_lo[1] * b_lo[1] - err3[1],
        a_lo[2] * b_lo[2] - err3[2],
        a_lo[3] * b_lo[3] - err3[3],
    ];
    (hi, lo)
}

#[inline(always)]
fn two_sum_4(a: [f64; 4], b: [f64; 4]) -> ([f64; 4], [f64; 4]) {
    let s = [a[0] + b[0], a[1] + b[1], a[2] + b[2], a[3] + b[3]];
    let v = [s[0] - a[0], s[1] - a[1], s[2] - a[2], s[3] - a[3]];
    let e = [
        (a[0] - (s[0] - v[0])) + (b[0] - v[0]),
        (a[1] - (s[1] - v[1])) + (b[1] - v[1]),
        (a[2] - (s[2] - v[2])) + (b[2] - v[2]),
        (a[3] - (s[3] - v[3])) + (b[3] - v[3]),
    ];
    (s, e)
}

/// Branchless 4-lane Ogita-Rump-Oishi `Dot2` for `(u, v)` in strict-normal range
/// (`[2^-300, 2^300]`): unweighted `init_hi + sum_i u_i * v_i` OR pre-expanded weighted
/// `init_hi + sum_i (wk_hi_i + wk_lo_i) * u_i` (stage-by-stage 4-wide AVX2 YMM vectorization,
/// zero stack spills, and zero FMA).
#[inline(always)]
pub(super) fn dot2_1col_preweighted_fast(
    u: &[f64],
    wk_hi: &[f64],
    wk_lo: Option<&[f64]>,
    init_hi: f64,
) -> (f64, f64) {
    let (uc, ur) = u.as_chunks::<4>();
    let (hc, hr) = wk_hi.as_chunks::<4>();
    let (mut s_hi, mut s_lo, mut abs_sum) = ([0.0_f64; 4], [0.0_f64; 4], [0.0_f64; 4]);
    if let Some(lo_slice) = wk_lo {
        let (lc, lr) = lo_slice.as_chunks::<4>();
        for ((&uv, &hv), &lv) in uc.iter().zip(hc).zip(lc) {
            let (p_hi, p_lo1) = dekker_two_prod_4(hv, uv);
            let (ns, e) = two_sum_4(s_hi, p_hi);
            s_hi = ns;
            s_lo = [
                s_lo[0] + (e[0] + (p_lo1[0] + lv[0] * uv[0])),
                s_lo[1] + (e[1] + (p_lo1[1] + lv[1] * uv[1])),
                s_lo[2] + (e[2] + (p_lo1[2] + lv[2] * uv[2])),
                s_lo[3] + (e[3] + (p_lo1[3] + lv[3] * uv[3])),
            ];
            abs_sum = [
                abs_sum[0] + p_hi[0].abs(),
                abs_sum[1] + p_hi[1].abs(),
                abs_sum[2] + p_hi[2].abs(),
                abs_sum[3] + p_hi[3].abs(),
            ];
        }
        for ((&ui, &hi), &li) in ur.iter().zip(hr).zip(lr) {
            let (p_hi, p_lo1) = dekker_two_prod_in_range(hi, ui);
            let (ns, e) = two_sum(s_hi[0], p_hi);
            s_hi[0] = ns;
            s_lo[0] += e + (p_lo1 + li * ui);
            abs_sum[0] += p_hi.abs();
        }
    } else {
        for (&uv, &hv) in uc.iter().zip(hc) {
            let (p_hi, p_lo) = dekker_two_prod_4(uv, hv);
            let (ns, e) = two_sum_4(s_hi, p_hi);
            s_hi = ns;
            s_lo = [
                s_lo[0] + (e[0] + p_lo[0]),
                s_lo[1] + (e[1] + p_lo[1]),
                s_lo[2] + (e[2] + p_lo[2]),
                s_lo[3] + (e[3] + p_lo[3]),
            ];
            abs_sum = [
                abs_sum[0] + p_hi[0].abs(),
                abs_sum[1] + p_hi[1].abs(),
                abs_sum[2] + p_hi[2].abs(),
                abs_sum[3] + p_hi[3].abs(),
            ];
        }
        for (&ui, &hi) in ur.iter().zip(hr) {
            let (p_hi, p_lo) = dekker_two_prod_in_range(ui, hi);
            let (ns, e) = two_sum(s_hi[0], p_hi);
            s_hi[0] = ns;
            s_lo[0] += e + p_lo;
            abs_sum[0] += p_hi.abs();
        }
    }
    dot2_merge_4lane(s_hi, s_lo, abs_sum, init_hi)
}

/// Precompute the exact Dekker low-order residual `wk_lo[i]` of `w_hat[i] * q_hat_k[i]` into
/// dead scratch buffer `wk_lo_out` once per `append_col` (`qw_hat_k[i]` already stores `wk_hi`).
#[inline(always)]
pub(super) fn precompute_wk_lo_fast(w_hat: &[f64], q_hat_k: &[f64], wk_lo_out: &mut [f64]) {
    let (wc, wr) = w_hat.as_chunks::<4>();
    let (kc, kr) = q_hat_k.as_chunks::<4>();
    let (oc, or) = wk_lo_out.as_chunks_mut::<4>();
    for ((&wv, &kv), ov) in wc.iter().zip(kc).zip(oc) {
        let (_, lo) = dekker_two_prod_4(wv, kv);
        *ov = lo;
    }
    for ((&wi, &ki), oi) in wr.iter().zip(kr).zip(or) {
        let (_, lo) = dekker_two_prod_in_range(wi, ki);
        *oi = lo;
    }
}

/// Canonical 4-lane non-FMA weighted squared norm $\sum_i (\hat{w}_i v_i) v_i$.
#[inline(always)]
fn norm_sq_non_fma_w(v: &[f64], w_hat: Option<&[f64]>) -> f64 {
    let Some(w) = w_hat else {
        return dot_non_fma_4lane(v, v);
    };
    let (wc, wr) = w.as_chunks::<4>();
    let (vc, vr) = v.as_chunks::<4>();
    let mut s = [0.0_f64; 4];
    for (uw, uv) in wc.iter().zip(vc) {
        s[0] += (uw[0] * uv[0]) * uv[0];
        s[1] += (uw[1] * uv[1]) * uv[1];
        s[2] += (uw[2] * uv[2]) * uv[2];
        s[3] += (uw[3] * uv[3]) * uv[3];
    }
    let mut total = (s[0] + s[1]) + (s[2] + s[3]);
    for (&wi, &vi) in wr.iter().zip(vr) {
        total += (wi * vi) * vi;
    }
    total
}

/// Cold prescaled 4-lane non-FMA weighted squared norm on $2^{\text{shift}} v$ with zero extra
/// allocation.
#[cold]
#[inline(never)]
fn norm_sq_non_fma_w_scaled(v: &[f64], w_hat: Option<&[f64]>, shift: i32) -> f64 {
    let (vc, vr) = v.as_chunks::<4>();
    let mut s = [0.0_f64; 4];
    if let Some(w) = w_hat {
        let (wc, wr) = w.as_chunks::<4>();
        for (uw, uv) in wc.iter().zip(vc) {
            let x0 = scale_by_pow2_exp(uv[0], shift);
            let x1 = scale_by_pow2_exp(uv[1], shift);
            let x2 = scale_by_pow2_exp(uv[2], shift);
            let x3 = scale_by_pow2_exp(uv[3], shift);
            s[0] += (uw[0] * x0) * x0;
            s[1] += (uw[1] * x1) * x1;
            s[2] += (uw[2] * x2) * x2;
            s[3] += (uw[3] * x3) * x3;
        }
        let mut total = (s[0] + s[1]) + (s[2] + s[3]);
        for (&wi, &vi) in wr.iter().zip(vr) {
            let xi = scale_by_pow2_exp(vi, shift);
            total += (wi * xi) * xi;
        }
        total
    } else {
        for uv in vc {
            let x0 = scale_by_pow2_exp(uv[0], shift);
            let x1 = scale_by_pow2_exp(uv[1], shift);
            let x2 = scale_by_pow2_exp(uv[2], shift);
            let x3 = scale_by_pow2_exp(uv[3], shift);
            s[0] += x0 * x0;
            s[1] += x1 * x1;
            s[2] += x2 * x2;
            s[3] += x3 * x3;
        }
        let mut total = (s[0] + s[1]) + (s[2] + s[3]);
        for &vi in vr {
            let xi = scale_by_pow2_exp(vi, shift);
            total += xi * xi;
        }
        total
    }
}

/// Overflow/underflow-safe non-FMA $\hat{W}$-norm returning `(norm_hat, prescale_exp, div_denom)`.
///
/// When `prescale_exp == 0`, normalizing by `div_denom` evaluates `v[i] / div_denom`; when
/// `prescale_exp != 0`, normalizing evaluates `scale_by_pow2_exp(v[i], -prescale_exp) / div_denom`.
#[inline(always)]
pub(super) fn norm_w_non_fma_safe(v: &[f64], w_hat: Option<&[f64]>) -> Result<(f64, i32, f64)> {
    let sq = norm_sq_non_fma_w(v, w_hat);
    if sq >= NORM_FAST_FLOOR && sq.is_finite() {
        let r = sq.sqrt();
        return Ok((r, 0, r));
    }
    norm_w_non_fma_safe_cold(v, w_hat)
}

#[cold]
#[inline(never)]
fn norm_w_non_fma_safe_cold(v: &[f64], w_hat: Option<&[f64]>) -> Result<(f64, i32, f64)> {
    let mut max_e = i32::MIN;
    if let Some(w) = w_hat {
        for (&wi, &x) in w.iter().zip(v) {
            if x != 0.0 {
                let eff_e = ilog2_floor_pos(x) + ilog2_floor_pos(wi).div_euclid(2);
                if eff_e > max_e {
                    max_e = eff_e;
                }
            }
        }
    } else {
        for &x in v {
            if x != 0.0 {
                let e = ilog2_floor_pos(x);
                if e > max_e {
                    max_e = e;
                }
            }
        }
    }
    if max_e == i32::MIN {
        return Ok((0.0, 0, 1.0));
    }
    let sq_s = norm_sq_non_fma_w_scaled(v, w_hat, -max_e);
    if !sq_s.is_finite() || sq_s <= 0.0 {
        return Err(Error::NumericalInstability {
            detail:
                "CertifiedMgs2Projector prescaled weighted norm exceeded representable f64 range"
                    .to_owned(),
        });
    }
    let root_s = sq_s.sqrt();
    let norm_hat = scale_by_pow2_exp(root_s, max_e);
    Ok((norm_hat, max_e, root_s))
}

impl CertifiedMgs2Projector {
    /// Project `y` onto $\operatorname{span}(B)^{\perp_W}$ via unconditional strict non-FMA
    /// two-pass weighted MGS2, returning a newly allocated 64-byte aligned [`Col<f64>`].
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`] if `y.len() != self.dim()`,
    /// [`Error::NonFiniteInput`] if `y` contains `NaN` or infinite values, or
    /// [`Error::AllocationFailed`] / [`Error::NumericalInstability`] on allocation or overflow
    /// failure.
    pub fn project(&self, y: &[f64]) -> Result<Col<f64>> {
        let m = self.dim();
        if y.len() != m {
            return Err(dim_mismatch(
                "CertifiedMgs2Projector::project y length",
                m,
                y.len(),
            ));
        }
        validate_finite_slice_named("y", y)?;
        let mut out = Col::<f64>::try_zeros(m)?;
        out.as_mut_slice().copy_from_slice(y);
        let mut ws = Workspace::with_capacity_bytes(self.workspace_bytes())?;
        self.project_validated_in_place_with_frame(out.as_mut_slice(), ws.scope())?;
        Ok(out)
    }

    /// Project `y` **in place** onto $\operatorname{span}(B)^{\perp_W}$ in $O(m r)$ time with
    /// strictly `0` heap allocations once `ws` holds at least [`Self::workspace_bytes`] bytes
    /// (`0` bytes when `basis_rank() <= 8`).
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`], [`Error::NonFiniteInput`],
    /// [`Error::AllocationFailed`], or [`Error::NumericalInstability`].
    pub fn project_in_place(&self, y: &mut [f64], ws: &mut Workspace) -> Result<()> {
        let m = self.dim();
        if y.len() != m {
            return Err(dim_mismatch(
                "CertifiedMgs2Projector::project_in_place y length",
                m,
                y.len(),
            ));
        }
        validate_finite_slice_named("y", y)?;
        let frame = ws.try_scope(self.workspace_bytes())?;
        self.project_validated_in_place_with_frame(y, frame)
    }

    /// Project `y` **in place** onto $\operatorname{span}(B)^{\perp_W}$ using a pre-sized
    /// [`WorkspaceFrame`] with strictly `0` heap allocations.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`], [`Error::NonFiniteInput`],
    /// [`Error::AllocationFailed`], or [`Error::NumericalInstability`].
    pub fn project_in_place_with_frame(
        &self,
        y: &mut [f64],
        frame: WorkspaceFrame<'_>,
    ) -> Result<()> {
        let m = self.dim();
        if y.len() != m {
            return Err(dim_mismatch(
                "CertifiedMgs2Projector::project_in_place_with_frame y length",
                m,
                y.len(),
            ));
        }
        validate_finite_slice_named("y", y)?;
        let needed = self.workspace_bytes();
        if frame.remaining_bytes() < needed {
            return Err(Error::AllocationFailed {
                bytes: needed,
                align: 64,
            });
        }
        self.project_validated_in_place_with_frame(y, frame)
    }

    fn project_validated_in_place_with_frame(
        &self,
        y: &mut [f64],
        frame: WorkspaceFrame<'_>,
    ) -> Result<()> {
        let m = self.dim();
        let r = self.basis_rank();
        if m == 0 || r == 0 {
            return Ok(());
        }
        let mut c_stack = [0.0_f64; SMALL_MGS_MAX_RANK];
        let coeff: &mut [f64] = if r <= SMALL_MGS_MAX_RANK {
            &mut c_stack[..r]
        } else {
            frame.try_alloc::<f64>(r)?.0
        };
        let q_hat_flat = self.q_hat_flat();
        let qw_hat_flat = self.qw_hat_flat();

        linearspan_blas::with_simd(
            #[inline(always)]
            || {
                for _pass in 0..2 {
                    dot_4col_non_fma_4lane(
                        qw_hat_flat,
                        m,
                        y,
                        coeff,
                        "CertifiedMgs2Projector projection inner product overflowed finite f64",
                    )?;
                    sub_q_coeff_strip_tiled(
                        q_hat_flat,
                        m,
                        y,
                        coeff,
                        "CertifiedMgs2Projector projection residual overflowed finite f64",
                    )?;
                }
                Ok(())
            },
        )
    }

    /// Project `y` onto $\operatorname{span}(B)^{\perp_W}$ and return `(y_perp, delta)` where
    /// `|(y_perp)_i - (y_perp_exact)_i| <= delta[i]` holds non-asymptotically for every
    /// `0 <= i < self.dim()`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`], [`Error::NonFiniteInput`],
    /// [`Error::AllocationFailed`], or [`Error::NumericalInstability`].
    pub fn project_certified(&self, y: &[f64]) -> Result<(Col<f64>, Col<f64>)> {
        let m = self.dim();
        if y.len() != m {
            return Err(dim_mismatch(
                "CertifiedMgs2Projector::project_certified y length",
                m,
                y.len(),
            ));
        }
        validate_finite_slice_named("y", y)?;
        let mut y_out = Col::<f64>::try_zeros(m)?;
        let mut delta = Col::<f64>::try_zeros(m)?;
        y_out.as_mut_slice().copy_from_slice(y);
        let mut ws = Workspace::with_capacity_bytes(self.workspace_bytes())?;
        self.project_certified_validated_in_place_with_frame(
            y_out.as_mut_slice(),
            delta.as_mut_slice(),
            ws.scope(),
        )?;
        Ok((y_out, delta))
    }

    /// Project `y` **in place** onto $\operatorname{span}(B)^{\perp_W}$ and write certified
    /// non-asymptotic componentwise residual error bounds into `delta_out`, performing strictly
    /// `0` heap allocations once `ws` holds at least [`Self::workspace_bytes`] bytes (`0` bytes
    /// when `basis_rank() <= 8`).
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`] if `y.len() != self.dim()` or
    /// `delta_out.len() != self.dim()`, [`Error::NonFiniteInput`] if `y` contains non-finite
    /// values, [`Error::AllocationFailed`], or [`Error::NumericalInstability`].
    pub fn project_certified_in_place(
        &self,
        y: &mut [f64],
        delta_out: &mut [f64],
        ws: &mut Workspace,
    ) -> Result<()> {
        self.validate_certified_args(y, delta_out)?;
        let frame = ws.try_scope(self.workspace_bytes())?;
        self.project_certified_validated_in_place_with_frame(y, delta_out, frame)
    }

    /// Project `y` **in place** and write certified componentwise residual error bounds into
    /// `delta_out` using a pre-sized [`WorkspaceFrame`] with strictly `0` heap allocations.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`], [`Error::NonFiniteInput`],
    /// [`Error::AllocationFailed`], or [`Error::NumericalInstability`].
    pub fn project_certified_in_place_with_frame(
        &self,
        y: &mut [f64],
        delta_out: &mut [f64],
        frame: WorkspaceFrame<'_>,
    ) -> Result<()> {
        self.validate_certified_args(y, delta_out)?;
        let needed = self.workspace_bytes();
        if frame.remaining_bytes() < needed {
            return Err(Error::AllocationFailed {
                bytes: needed,
                align: 64,
            });
        }
        self.project_certified_validated_in_place_with_frame(y, delta_out, frame)
    }

    fn validate_certified_args(&self, y: &[f64], delta_out: &[f64]) -> Result<()> {
        let m = self.dim();
        if y.len() != m {
            return Err(dim_mismatch(
                "CertifiedMgs2Projector::project_certified_in_place y length",
                m,
                y.len(),
            ));
        }
        if delta_out.len() != m {
            return Err(dim_mismatch(
                "CertifiedMgs2Projector::project_certified_in_place delta_out length",
                m,
                delta_out.len(),
            ));
        }
        validate_finite_slice_named("y", y)?;
        Ok(())
    }

    fn project_certified_validated_in_place_with_frame(
        &self,
        y: &mut [f64],
        delta_out: &mut [f64],
        frame: WorkspaceFrame<'_>,
    ) -> Result<()> {
        let m = self.dim();
        let r = self.basis_rank();
        if m == 0 {
            return Ok(());
        }
        if r == 0 {
            delta_out.fill(0.0);
            return Ok(());
        }

        let mut c_stack = [0.0_f64; SMALL_MGS_MAX_RANK];
        let coeff: &mut [f64] = if r <= SMALL_MGS_MAX_RANK {
            &mut c_stack[..r]
        } else {
            frame.try_alloc::<f64>(r)?.0
        };
        let w_hat = self.w_hat();
        let q_hat_flat = self.q_hat_flat();
        let qw_hat_flat = self.qw_hat_flat();

        let d_dot = dot_rounding_depth(m, w_hat.is_some());
        let norm_inf = 1.0 / (1.0 - ((d_dot + 4) as f64) * U_F64).max(1e-300);
        let r_inf = 1.0 / (1.0 - ((r + 3) as f64) * U_F64).max(1e-300);

        let (y_n0, y_exp, c1_n0, y1_n0, y1_exp, c2_n0) = linearspan_blas::with_simd(
            #[inline(always)]
            || -> Result<(f64, i32, f64, f64, i32, f64)> {
                let (y_n0, y_exp, _) = norm_w_non_fma_safe(y, w_hat)?;

                // Pass 1: c1_hat = hat_Q_W^T y, y^(1) = y - hat_Q c1_hat,
                // and stash |y_i| + |y^(1)_i| directly in delta_out[i].
                dot_4col_non_fma_4lane(
                    qw_hat_flat,
                    m,
                    y,
                    coeff,
                    "CertifiedMgs2Projector Pass-1 inner product overflowed finite f64",
                )?;
                let (c1_n0, _, _) = norm_w_non_fma_safe(coeff, None)?;
                sub_q_coeff_strip_tiled_abs_sum(
                    q_hat_flat,
                    m,
                    y,
                    delta_out,
                    coeff,
                    "CertifiedMgs2Projector Pass-1 residual overflowed finite f64",
                )?;
                let (y1_n0, y1_exp, _) = norm_w_non_fma_safe(y, w_hat)?;

                // Pass 2 (unconditional): c2_hat = hat_Q_W^T y^(1), y_perp = y^(1) - hat_Q c2_hat.
                dot_4col_non_fma_4lane(
                    qw_hat_flat,
                    m,
                    y,
                    coeff,
                    "CertifiedMgs2Projector Pass-2 inner product overflowed finite f64",
                )?;
                let (c2_n0, _, _) = norm_w_non_fma_safe(coeff, None)?;
                sub_q_coeff_strip_tiled(
                    q_hat_flat,
                    m,
                    y,
                    coeff,
                    "CertifiedMgs2Projector Pass-2 residual overflowed finite f64",
                )?;
                Ok((y_n0, y_exp, c1_n0, y1_n0, y1_exp, c2_n0))
            },
        )?;
        let y_is_zero = y_n0 == 0.0 && y_exp == 0;
        let y_norm_hat = if y_is_zero {
            0.0
        } else if y_n0 == 0.0 {
            SUBNORMAL_MIN
        } else {
            inflate_norm_upper(y_n0, norm_inf)
        };
        let c1_norm_hat = inflate_norm_upper(c1_n0, r_inf);
        let y1_norm_hat = if y1_n0 == 0.0 && y1_exp == 0 {
            0.0
        } else if y1_n0 == 0.0 {
            SUBNORMAL_MIN
        } else {
            inflate_norm_upper(y1_n0, norm_inf)
        };
        let c2_norm_hat = inflate_norm_upper(c2_n0, r_inf);

        if y_is_zero {
            delta_out.fill(0.0);
            return Ok(());
        }

        // Assemble non-asymptotic componentwise residual error bounds delta_i (Theorem 2)
        // directly in hat_W-equilibrated coordinates so weight shift s_w cancels identically.
        let phi = self.orthogonality_defect();
        let omega_hat = self.omega_r_hat();
        let eta_s = (self.eps_r_hat() * omega_hat) / (1.0 - 2.0 * U_F64);
        if phi >= 1.0
            || !eta_s.is_finite()
            || eta_s >= (1.0 - phi).sqrt()
            || !y_norm_hat.is_finite()
            || !y1_norm_hat.is_finite()
            || !c1_norm_hat.is_finite()
            || !c2_norm_hat.is_finite()
        {
            delta_out.fill(f64::INFINITY);
            return Ok(());
        }

        let sigma_u_low = (1.0 - phi).sqrt() - eta_s;
        let sq_1_phi = (1.0 + phi).sqrt();
        let one_minus_phi = 1.0 - phi;
        let gr = gamma(r);
        let gr1 = gamma(r + 1);
        let g_dot = gamma(d_dot);
        let sqrt_r = (r as f64).sqrt();

        // Additive subnormal rounding guards (0-ULP impact on ordinary scales; strictly sound
        // down to f64::MIN_POSITIVE and subnormals where products incur <= 0.5 * SUBNORMAL_MIN).
        let sub_dot = (0.5 * (m as f64) + 2.0) * SUBNORMAL_MIN;
        let sub_e1_hat = (r as f64) * (self.w_hat_sum_sqrt() * SUBNORMAL_MIN) + 2.0 * SUBNORMAL_MIN;

        let e1_hat_bar =
            gr * y_norm_hat + gr1 * ((r as f64) * (1.0 + phi)).sqrt() * c1_norm_hat + sub_e1_hat;
        let dc1_bar = sqrt_r * (g_dot * sq_1_phi * y_norm_hat + sub_dot) + SUBNORMAL_MIN;
        let dc2_bar = sqrt_r * (g_dot * sq_1_phi * y1_norm_hat + sub_dot) + SUBNORMAL_MIN;

        let qty_bar = (sq_1_phi * y_norm_hat).min(c1_norm_hat + dc1_bar);
        let xi_bar = qty_bar / one_minus_phi + 2.0 * SUBNORMAL_MIN;
        let nu_perp_bar = y_norm_hat.min(y1_norm_hat + e1_hat_bar);
        let zeta_bar = (eta_s / (sigma_u_low * sigma_u_low)) * nu_perp_bar
            + (eta_s / sigma_u_low) * xi_bar
            + 2.0 * SUBNORMAL_MIN;

        let k_q_hat = (sq_1_phi / one_minus_phi) * e1_hat_bar
            + (phi * c2_norm_hat + dc2_bar) / one_minus_phi
            + zeta_bar
            + gr1 * (c1_norm_hat + c2_norm_hat)
            + 4.0 * SUBNORMAL_MIN;
        let k_e_shared = omega_hat * (xi_bar + zeta_bar) + 4.0 * SUBNORMAL_MIN;
        if !k_q_hat.is_finite() || !k_e_shared.is_finite() {
            delta_out.fill(f64::INFINITY);
            return Ok(());
        }

        let out_guard = 1.0 / (1.0 - 16.0 * U_F64);
        let row_sub_guard = (2.0 * (r as f64) + 4.0) * SUBNORMAL_MIN;
        let q_hat_row_bound = self.q_hat_row_bound();
        let e_row_bound = self.e_row_bound();
        linearspan_blas::with_simd(
            #[inline(always)]
            || {
                let (dc, dr) = delta_out.as_chunks_mut::<4>();
                let (qc, qr) = q_hat_row_bound.as_chunks::<4>();
                let (ec, er) = e_row_bound.as_chunks::<4>();
                for ((dv, &qv), &ev) in dc.iter_mut().zip(qc).zip(ec) {
                    *dv = [
                        (gr * dv[0] + qv[0] * k_q_hat + ev[0] * k_e_shared + row_sub_guard)
                            * out_guard,
                        (gr * dv[1] + qv[1] * k_q_hat + ev[1] * k_e_shared + row_sub_guard)
                            * out_guard,
                        (gr * dv[2] + qv[2] * k_q_hat + ev[2] * k_e_shared + row_sub_guard)
                            * out_guard,
                        (gr * dv[3] + qv[3] * k_q_hat + ev[3] * k_e_shared + row_sub_guard)
                            * out_guard,
                    ];
                }
                for ((d_slot, &qr_i), &er_i) in dr.iter_mut().zip(qr).zip(er) {
                    *d_slot = (gr * *d_slot + qr_i * k_q_hat + er_i * k_e_shared + row_sub_guard)
                        * out_guard;
                }
            },
        );
        Ok(())
    }

    /// Project every column of an $m \times \text{ncols}$ matrix `y` onto
    /// $\operatorname{span}(B)^{\perp_W}$ with `0`-ULP bitwise parity against column-by-column
    /// [`Self::project_in_place`], returning a newly allocated 64-byte aligned column-major
    /// [`Mat<f64>`].
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`], [`Error::NonFiniteInput`], [`Error::InvalidInput`],
    /// [`Error::AllocationFailed`], or [`Error::NumericalInstability`].
    pub fn project_mat(&self, y: MatRef<'_, f64>) -> Result<Mat<f64>> {
        let m = self.dim();
        if y.nrows() != m {
            return Err(dim_mismatch(
                "CertifiedMgs2Projector::project_mat y rows",
                m,
                y.nrows(),
            ));
        }
        check_mat_bytes("CertifiedMgs2Projector::project_mat y", y)?;
        validate_finite_mat_named("y", y)?;
        let ncols = y.ncols();
        let mut out = Mat::<f64>::try_zeros(m, ncols)?;
        let mut ws = Workspace::with_capacity_bytes(self.project_mat_workspace_bytes(ncols)?)?;
        self.project_mat_validated_into_with_frame(y, out.as_mut(), ws.scope())?;
        Ok(out)
    }

    /// Project every column of `y` into `out` via 128-row × 4-RHS strip-tiled strict non-FMA
    /// two-pass MGS2 with `0`-ULP bitwise parity against [`Self::project_in_place`], performing
    /// strictly `0` heap allocations once `ws` holds at least
    /// [`Self::project_mat_workspace_bytes`]`(y.ncols())` bytes.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`], [`Error::NonFiniteInput`], [`Error::InvalidInput`],
    /// [`Error::AllocationFailed`], or [`Error::NumericalInstability`].
    pub fn project_mat_into(
        &self,
        y: MatRef<'_, f64>,
        out: MatMut<'_, f64>,
        ws: &mut Workspace,
    ) -> Result<()> {
        self.validate_project_mat_args(y, out.as_ref())?;
        let needed = self.project_mat_workspace_bytes(y.ncols())?;
        let frame = ws.try_scope(needed)?;
        self.project_mat_validated_into_with_frame(y, out, frame)
    }

    /// Project every column of `y` into `out` using a pre-sized [`WorkspaceFrame`] with strictly
    /// `0` heap allocations and `0`-ULP bitwise parity against [`Self::project_in_place`].
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`], [`Error::NonFiniteInput`], [`Error::InvalidInput`],
    /// [`Error::AllocationFailed`], or [`Error::NumericalInstability`].
    pub fn project_mat_into_with_frame(
        &self,
        y: MatRef<'_, f64>,
        out: MatMut<'_, f64>,
        frame: WorkspaceFrame<'_>,
    ) -> Result<()> {
        self.validate_project_mat_args(y, out.as_ref())?;
        let needed = self.project_mat_workspace_bytes(y.ncols())?;
        if frame.remaining_bytes() < needed {
            return Err(Error::AllocationFailed {
                bytes: needed,
                align: 64,
            });
        }
        self.project_mat_validated_into_with_frame(y, out, frame)
    }

    fn validate_project_mat_args(&self, y: MatRef<'_, f64>, out: MatRef<'_, f64>) -> Result<()> {
        let m = self.dim();
        let ncols = y.ncols();
        if y.nrows() != m {
            return Err(dim_mismatch(
                "CertifiedMgs2Projector::project_mat_into y rows",
                m,
                y.nrows(),
            ));
        }
        if out.nrows() != m {
            return Err(dim_mismatch(
                "CertifiedMgs2Projector::project_mat_into out rows",
                m,
                out.nrows(),
            ));
        }
        if out.ncols() != ncols {
            return Err(dim_mismatch(
                "CertifiedMgs2Projector::project_mat_into out cols",
                ncols,
                out.ncols(),
            ));
        }
        check_mat_bytes("CertifiedMgs2Projector::project_mat_into y", y)?;
        validate_finite_mat_named("y", y)?;
        Ok(())
    }

    fn project_mat_validated_into_with_frame(
        &self,
        y: MatRef<'_, f64>,
        mut out: MatMut<'_, f64>,
        frame: WorkspaceFrame<'_>,
    ) -> Result<()> {
        let m = self.dim();
        let ncols = y.ncols();
        if m == 0 || ncols == 0 {
            return Ok(());
        }
        out.copy_from(y)?;
        let r = self.basis_rank();
        if r == 0 {
            return Ok(());
        }

        let kb_max = ncols.min(4);
        let mut acc_stack = [0.0_f64; SMALL_MGS_MAX_RANK * 16];
        let mut c_stack = [0.0_f64; SMALL_MGS_MAX_RANK * 4];
        let (acc_buf, c_buf): (&mut [f64], &mut [f64]) = if r <= SMALL_MGS_MAX_RANK {
            (&mut acc_stack[..r * kb_max * 4], &mut c_stack[..r * kb_max])
        } else {
            let (ab, rem) = frame.try_alloc::<f64>(r * kb_max * 4)?;
            let (cb, _) = rem.try_alloc::<f64>(r * kb_max)?;
            (ab, cb)
        };

        let q_hat_flat = self.q_hat_flat();
        let qw_hat_flat = self.qw_hat_flat();
        let full_m4 = (m / 4) * 4;

        linearspan_blas::with_simd(
            #[inline(always)]
            || {
                let mut c0 = 0_usize;
                while c0 < ncols {
                    let kb = (ncols - c0).min(4);
                    if kb == 4
                        && let Some(mut cols4) = out.col_slices_4_mut(0, c0, m)
                    {
                        project_4cols_col_major_strip_tiled(
                            q_hat_flat,
                            qw_hat_flat,
                            m,
                            full_m4,
                            r,
                            &mut cols4,
                            &mut acc_buf[..r * 16],
                            &mut c_buf[..r * 4],
                        )?;
                    } else if kb == 1
                        && let Some(col0) = out.col_slice_mut(0, c0, m)
                    {
                        project_1col_strip_buf(q_hat_flat, qw_hat_flat, m, col0, &mut c_buf[..r])?;
                    } else {
                        project_kb_strided_strip_tiled(
                            q_hat_flat,
                            qw_hat_flat,
                            m,
                            full_m4,
                            r,
                            c0,
                            kb,
                            out.reborrow_mut(),
                            &mut acc_buf[..r * kb * 4],
                            &mut c_buf[..r * kb],
                        )?;
                    }
                    c0 += kb;
                }
                Ok(())
            },
        )
    }
}

#[inline(always)]
fn project_1col_strip_buf(
    q_hat_flat: &[f64],
    qw_hat_flat: &[f64],
    m: usize,
    col: &mut [f64],
    coeff: &mut [f64],
) -> Result<()> {
    for _pass in 0..2 {
        dot_4col_non_fma_4lane(
            qw_hat_flat,
            m,
            col,
            coeff,
            "CertifiedMgs2Projector::project_mat_into inner product overflowed finite f64",
        )?;
        sub_q_coeff_strip_tiled(
            q_hat_flat,
            m,
            col,
            coeff,
            "CertifiedMgs2Projector::project_mat_into residual overflowed finite f64",
        )?;
    }
    Ok(())
}

/// 128-row × 4-RHS strip-tiled strict non-FMA two-pass projection on 4 contiguous column slices,
/// preserving exact 4-lane reduction order and ascending `j = 0..r` subtraction (`0`-ULP parity
/// with single-vector [`CertifiedMgs2Projector::project_in_place`]).
#[inline(always)]
#[allow(
    clippy::too_many_arguments,
    reason = "Strip-tiled 4-RHS kernel takes explicit scratch slices to guarantee zero allocation."
)]
fn project_4cols_col_major_strip_tiled(
    q_hat_flat: &[f64],
    qw_hat_flat: &[f64],
    m: usize,
    full_m4: usize,
    r: usize,
    cols4: &mut [&mut [f64]; 4],
    acc: &mut [f64],
    c_blk: &mut [f64],
) -> Result<()> {
    for _pass in 0..2 {
        acc.fill(0.0);
        let mut r0 = 0_usize;
        while r0 < full_m4 {
            let blk_end = (r0 + PANEL_ROW_BLK).min(full_m4);
            let y0 = cols4[0][r0..blk_end].as_chunks::<4>().0;
            let y1 = cols4[1][r0..blk_end].as_chunks::<4>().0;
            let y2 = cols4[2][r0..blk_end].as_chunks::<4>().0;
            let y3 = cols4[3][r0..blk_end].as_chunks::<4>().0;
            for j in 0..r {
                let qw_chunks = qw_hat_flat[j * m + r0..j * m + blk_end].as_chunks::<4>().0;
                let base = j * 16;
                let mut l0 = [acc[base], acc[base + 1], acc[base + 2], acc[base + 3]];
                let mut l1 = [acc[base + 4], acc[base + 5], acc[base + 6], acc[base + 7]];
                let mut l2 = [acc[base + 8], acc[base + 9], acc[base + 10], acc[base + 11]];
                let mut l3 = [
                    acc[base + 12],
                    acc[base + 13],
                    acc[base + 14],
                    acc[base + 15],
                ];
                for (idx, &qv) in qw_chunks.iter().enumerate() {
                    let v0 = y0[idx];
                    let v1 = y1[idx];
                    let v2 = y2[idx];
                    let v3 = y3[idx];
                    for lane in 0..4 {
                        l0[lane] += qv[lane] * v0[lane];
                        l1[lane] += qv[lane] * v1[lane];
                        l2[lane] += qv[lane] * v2[lane];
                        l3[lane] += qv[lane] * v3[lane];
                    }
                }
                acc[base..base + 4].copy_from_slice(&l0);
                acc[base + 4..base + 8].copy_from_slice(&l1);
                acc[base + 8..base + 12].copy_from_slice(&l2);
                acc[base + 12..base + 16].copy_from_slice(&l3);
            }
            r0 = blk_end;
        }

        // Finalize `(s[0] + s[1]) + (s[2] + s[3]) + tail` identically to `dot_non_fma_4lane`.
        for j in 0..r {
            let qw_tail = &qw_hat_flat[j * m + full_m4..(j + 1) * m];
            for (c, y_col) in cols4.iter().enumerate() {
                let off = j * 16 + c * 4;
                let mut tot = (acc[off] + acc[off + 1]) + (acc[off + 2] + acc[off + 3]);
                for (&qwv, &yv) in qw_tail.iter().zip(&y_col[full_m4..m]) {
                    tot += qwv * yv;
                }
                if !tot.is_finite() {
                    return Err(Error::NumericalInstability {
                        detail:
                            "CertifiedMgs2Projector::project_mat_into inner product overflowed finite f64"
                                .to_owned(),
                    });
                }
                c_blk[j * 4 + c] = tot;
            }
        }

        // 4-row-vectorized × 4-RHS register-blocked subtraction `out -= hat_Q * C` in strictly
        // ascending `j = 0..r` order: loads `cols4[0..4]` once into 4 YMM accumulators, sweeps
        // `j = 0..r` reusing each 4-row chunk of `hat_Q`, and stores `cols4[0..4]` once.
        let [col0, col1, col2, col3] = cols4;
        let mut r0 = 0_usize;
        while r0 < full_m4 {
            let mut cur0 = [col0[r0], col0[r0 + 1], col0[r0 + 2], col0[r0 + 3]];
            let mut cur1 = [col1[r0], col1[r0 + 1], col1[r0 + 2], col1[r0 + 3]];
            let mut cur2 = [col2[r0], col2[r0 + 1], col2[r0 + 2], col2[r0 + 3]];
            let mut cur3 = [col3[r0], col3[r0 + 1], col3[r0 + 2], col3[r0 + 3]];
            for j in 0..r {
                let q = &q_hat_flat[j * m + r0..j * m + r0 + 4];
                let cj = j * 4;
                let (c0, c1, c2, c3) = (c_blk[cj], c_blk[cj + 1], c_blk[cj + 2], c_blk[cj + 3]);
                for l in 0..4 {
                    cur0[l] -= q[l] * c0;
                    cur1[l] -= q[l] * c1;
                    cur2[l] -= q[l] * c2;
                    cur3[l] -= q[l] * c3;
                }
            }
            col0[r0..r0 + 4].copy_from_slice(&cur0);
            col1[r0..r0 + 4].copy_from_slice(&cur1);
            col2[r0..r0 + 4].copy_from_slice(&cur2);
            col3[r0..r0 + 4].copy_from_slice(&cur3);
            r0 += 4;
        }
        for idx in full_m4..m {
            let (mut cur0, mut cur1, mut cur2, mut cur3) =
                (col0[idx], col1[idx], col2[idx], col3[idx]);
            for j in 0..r {
                let qv = q_hat_flat[j * m + idx];
                let cj = j * 4;
                cur0 -= qv * c_blk[cj];
                cur1 -= qv * c_blk[cj + 1];
                cur2 -= qv * c_blk[cj + 2];
                cur3 -= qv * c_blk[cj + 3];
            }
            col0[idx] = cur0;
            col1[idx] = cur1;
            col2[idx] = cur2;
            col3[idx] = cur3;
        }
        if !slice_all_finite_4lane(col0)
            || !slice_all_finite_4lane(col1)
            || !slice_all_finite_4lane(col2)
            || !slice_all_finite_4lane(col3)
        {
            return Err(Error::NumericalInstability {
                detail: "CertifiedMgs2Projector::project_mat_into residual overflowed finite f64"
                    .to_owned(),
            });
        }
    }
    Ok(())
}

/// Generic 128-row × `kb`-RHS (`1 <= kb <= 4`) strip-tiled strict non-FMA two-pass projection for
/// row-major, strided, or trailing `< 4` column blocks with `0`-ULP parity against single-RHS.
#[allow(
    clippy::too_many_arguments,
    reason = "Strided strip-tiled multi-RHS kernel takes explicit scratch slices to guarantee zero allocation."
)]
fn project_kb_strided_strip_tiled(
    q_hat_flat: &[f64],
    qw_hat_flat: &[f64],
    m: usize,
    full_m4: usize,
    r: usize,
    c0: usize,
    kb: usize,
    mut out: MatMut<'_, f64>,
    acc: &mut [f64],
    c_blk: &mut [f64],
) -> Result<()> {
    for _pass in 0..2 {
        acc.fill(0.0);
        let mut r0 = 0_usize;
        while r0 < full_m4 {
            let blk_end = (r0 + PANEL_ROW_BLK).min(full_m4);
            for j in 0..r {
                let qw_j = &qw_hat_flat[j * m..(j + 1) * m];
                for c in 0..kb {
                    let off = (j * kb + c) * 4;
                    let mut s0 = acc[off];
                    let mut s1 = acc[off + 1];
                    let mut s2 = acc[off + 2];
                    let mut s3 = acc[off + 3];
                    let mut idx = r0;
                    while idx < blk_end {
                        s0 += qw_j[idx] * out[(idx, c0 + c)];
                        s1 += qw_j[idx + 1] * out[(idx + 1, c0 + c)];
                        s2 += qw_j[idx + 2] * out[(idx + 2, c0 + c)];
                        s3 += qw_j[idx + 3] * out[(idx + 3, c0 + c)];
                        idx += 4;
                    }
                    acc[off] = s0;
                    acc[off + 1] = s1;
                    acc[off + 2] = s2;
                    acc[off + 3] = s3;
                }
            }
            r0 = blk_end;
        }

        for j in 0..r {
            let qw_j = &qw_hat_flat[j * m..(j + 1) * m];
            for c in 0..kb {
                let off = (j * kb + c) * 4;
                let mut tot = (acc[off] + acc[off + 1]) + (acc[off + 2] + acc[off + 3]);
                for idx in full_m4..m {
                    tot += qw_j[idx] * out[(idx, c0 + c)];
                }
                if !tot.is_finite() {
                    return Err(Error::NumericalInstability {
                        detail:
                            "CertifiedMgs2Projector::project_mat_into inner product overflowed finite f64"
                                .to_owned(),
                    });
                }
                c_blk[j * kb + c] = tot;
            }
        }

        let mut r0 = 0_usize;
        while r0 < m {
            let blk_end = (r0 + PANEL_ROW_BLK).min(m);
            for idx in r0..blk_end {
                for c in 0..kb {
                    let mut cur = out[(idx, c0 + c)];
                    for j in 0..r {
                        cur -= q_hat_flat[j * m + idx] * c_blk[j * kb + c];
                    }
                    if !cur.is_finite() {
                        return Err(Error::NumericalInstability {
                            detail:
                                "CertifiedMgs2Projector::project_mat_into residual overflowed finite f64"
                                    .to_owned(),
                        });
                    }
                    out[(idx, c0 + c)] = cur;
                }
            }
            r0 = blk_end;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    #![allow(
        clippy::unwrap_used,
        clippy::expect_used,
        reason = "Unit tests unwrap validated fixtures."
    )]
    use super::*;

    #[test]
    fn single_rhs_and_batch_project_mat_have_0ulp_parity_across_layouts() {
        for (m, r, ncols) in [(137, 7, 11), (261, 11, 9)] {
            let basis = Mat::from_fn(m, r, |i, j| {
                (((i + 1) * (j + 2)) as f64 * 0.31).sin() + 0.15 * ((i + 3 * j) as f64 * 0.17).cos()
            });
            let weights: Vec<f64> = (0..m)
                .map(|i| 0.25 + ((i * 11 + 3) % 17) as f64 * 0.15)
                .collect();
            let proj =
                CertifiedMgs2Projector::build_full_rank(m, Some(&weights), basis.as_ref(), None)
                    .unwrap();

            let y_cm = Mat::from_fn(m, ncols, |i, c| {
                (((i + 2) * (c + 5)) as f64 * 0.29).cos() - 0.3 * ((i + c) as f64 * 0.11).sin()
            });
            let y_rm = y_cm.to_row_major();

            let batch_cm = proj.project_mat(y_cm.as_ref()).unwrap();
            let mut batch_rm_out = Mat::<f64>::zeros_row_major(m, ncols);
            let mut ws_mat = Workspace::with_capacity_bytes(
                CertifiedMgs2Projector::mat_project_workspace_bytes(r, ncols).unwrap(),
            )
            .unwrap();
            proj.project_mat_into_with_frame(y_rm.as_ref(), batch_rm_out.as_mut(), ws_mat.scope())
                .unwrap();

            let mut ws_single = Workspace::with_capacity_bytes(
                CertifiedMgs2Projector::project_workspace_bytes(r).unwrap(),
            )
            .unwrap();
            for c in 0..ncols {
                let mut col: Vec<f64> = (0..m).map(|i| y_cm[(i, c)]).collect();
                let (cert_y, cert_d) = proj.project_certified(&col).unwrap();
                proj.project_in_place(&mut col, &mut ws_single).unwrap();
                for i in 0..m {
                    assert_eq!(col[i].to_bits(), batch_cm[(i, c)].to_bits());
                    assert_eq!(col[i].to_bits(), batch_rm_out[(i, c)].to_bits());
                    assert_eq!(col[i].to_bits(), cert_y[i].to_bits());
                    assert!(cert_d[i].is_finite() && cert_d[i] >= 0.0);
                }
            }
        }
    }

    #[test]
    fn certified_bounds_sound_on_well_conditioned_ill_conditioned_and_tie_fixtures() {
        // 1. Adversarial tie-breaking fixture: A = Y = [1, 2, 3, 4, 5], R = [0, 0, 0, 1, 2].
        let a_mat = Mat::from_col_major_slice(&[1.0, 2.0, 3.0, 4.0, 5.0], 5, 1).unwrap();
        let proj = CertifiedMgs2Projector::build_full_rank(5, None, a_mat.as_ref(), None).unwrap();

        let (yp_a, d_a) = proj.project_certified(&[1.0, 2.0, 3.0, 4.0, 5.0]).unwrap();
        let (yp_r, d_r) = proj.project_certified(&[0.0, 0.0, 0.0, 1.0, 2.0]).unwrap();

        // True Y_perp = [0, 0, 0, 0, 0]; true R_perp = [-14/55, -28/55, -42/55, -1/55, 40/55].
        let r_exact = [
            -14.0 / 55.0,
            -28.0 / 55.0,
            -42.0 / 55.0,
            -1.0 / 55.0,
            40.0 / 55.0,
        ];
        for i in 0..5 {
            assert!(
                yp_a[i].abs() <= d_a[i],
                "tie residual exceeded delta at {i}"
            );
            assert!(
                (yp_r[i] - r_exact[i]).abs() <= d_r[i],
                "R_perp error exceeded delta at {i}"
            );
            assert!(d_a[i] < 1e-13);
            assert!(d_r[i] < 1e-13);
        }
        // All 10 pairs of Y_perp certify as ties; all 10 pairs of R_perp certify as strictly ordered.
        for i in 0..5 {
            for j in (i + 1)..5 {
                assert!((yp_a[i] - yp_a[j]).abs() <= d_a[i] + d_a[j]);
                assert!((yp_r[i] - yp_r[j]).abs() > d_r[i] + d_r[j]);
            }
        }

        // 2. Ill-conditioned basis (kappa ~ 1e8) with known exact orthogonal residual `y_orth`.
        let b_ill = Mat::from_col_major_slice(
            &[
                1.0, 0.0, 0.0, 0.0, 0.0, // col 0
                1.0, 1e-8, 0.0, 0.0, 0.0, // col 1 (kappa ~ 1e8)
            ],
            5,
            2,
        )
        .unwrap();
        let p_ill =
            CertifiedMgs2Projector::build_full_rank(5, None, b_ill.as_ref(), Some(1e-12)).unwrap();
        assert!(p_ill.r_inv_norm_bound() >= 1e8);
        assert!(p_ill.orthogonality_defect() < 1e-14);
        let y_ill = [5.0, -3.0, 1.25, -2.5, 4.75];
        let y_ill_exact = [0.0, 0.0, 1.25, -2.5, 4.75];
        let mut y_ip = y_ill;
        let mut d_ip = [0.0_f64; 5];
        let mut ws = Workspace::new();
        p_ill
            .project_certified_in_place(&mut y_ip, &mut d_ip, &mut ws)
            .unwrap();
        for i in 0..5 {
            assert!(
                (y_ip[i] - y_ill_exact[i]).abs() <= d_ip[i],
                "ill-conditioned bound violated at {i}"
            );
            assert!(d_ip[i].is_finite() && d_ip[i] < 1e-5);
        }

        // 3. Pathological rel_tol = 0.0 near-singular basis honestly returns +inf bounds.
        let b_ns = Mat::from_col_major_slice(
            &[
                1.0, 0.0, 0.0, 0.0, 0.0, //
                0.0, 1.0, 0.0, 0.0, 0.0, //
                1.0, 1.0, 1e-16, 0.0, 0.0,
            ],
            5,
            3,
        )
        .unwrap();
        let p_ns =
            CertifiedMgs2Projector::build_full_rank(5, None, b_ns.as_ref(), Some(0.0)).unwrap();
        let (yp_ns, d_ns) = p_ns
            .project_certified(&[2.5, -1.3, 0.7, 4.1, -0.9])
            .unwrap();
        assert!(yp_ns.as_slice().iter().all(|v| v.is_finite()));
        assert!(d_ns.as_slice().iter().all(|v| v.is_infinite() && *v > 0.0));
    }

    #[test]
    fn certified_and_mat_projection_fail_closed_atomically() {
        let basis = Mat::from_fn(20, 10, |i, j| (((i + 1) * (j + 2)) as f64 * 0.43).sin());
        let proj = CertifiedMgs2Projector::build_full_rank(20, None, basis.as_ref(), None).unwrap();
        assert!(proj.workspace_bytes() > 0);

        let mut y = vec![1.0_f64; 20];
        let mut delta = vec![-7.0_f64; 20];
        let y_snap = y.clone();
        let d_snap = delta.clone();

        // Wrong delta_out length leaves both slices unchanged.
        let mut ws = Workspace::with_capacity_bytes(proj.workspace_bytes()).unwrap();
        assert!(matches!(
            proj.project_certified_in_place(&mut y, &mut [0.0; 19], &mut ws),
            Err(Error::DimensionMismatch {
                expected: 20,
                actual: 19,
                ..
            })
        ));
        assert_eq!(y, y_snap);

        // Non-finite y leaves delta_out unchanged.
        let mut y_bad = y.clone();
        y_bad[5] = f64::INFINITY;
        assert!(matches!(
            proj.project_certified_in_place(&mut y_bad, &mut delta, &mut ws),
            Err(Error::NonFiniteInput { index: 5, .. })
        ));
        assert_eq!(delta, d_snap);

        // Undersized frame fails before mutating y or delta_out.
        let mut tiny = Workspace::new();
        assert!(matches!(
            proj.project_certified_in_place_with_frame(&mut y, &mut delta, tiny.scope()),
            Err(Error::AllocationFailed { .. })
        ));
        assert_eq!(y, y_snap);
        assert_eq!(delta, d_snap);

        // Undersized frame in project_mat_into_with_frame fails before mutating out.
        let y_mat = Mat::from_fn(20, 5, |i, j| (i + j) as f64);
        let mut out_mat = Mat::from_fn(20, 5, |_, _| -99.0);
        assert!(matches!(
            proj.project_mat_into_with_frame(y_mat.as_ref(), out_mat.as_mut(), tiny.scope()),
            Err(Error::AllocationFailed { .. })
        ));
        for j in 0..5 {
            for i in 0..20 {
                assert_eq!(out_mat[(i, j)], -99.0);
            }
        }
    }

    #[test]
    fn issue63_extreme_y_scales_row_underflow_weight_shift_and_subnormal_soundness() {
        // 1. Issue #63 primary reproducer: m = 64, k = 3, kappa ~ 1e9, exact-in-span y across
        //    [1e-200 .. 1e+160] covering both coeff^2 underflow and coeff^2 overflow.
        let m = 64;
        let mut basis = Mat::<f64>::zeros(m, 3);
        let eps = pow2_f64(-30); // ~9.31e-10 -> kappa ~ 1e9
        for i in 0..m {
            let b0 = 1.0_f64;
            let b1 = if i % 2 == 0 { 1.0 } else { -1.0 };
            let delta_i = match i % 3 {
                0 => eps,
                1 => -eps,
                _ => 0.0,
            };
            basis[(i, 0)] = b0;
            basis[(i, 1)] = b1;
            basis[(i, 2)] = b0 + delta_i;
        }
        let proj =
            CertifiedMgs2Projector::build_full_rank(m, None, basis.as_ref(), Some(1e-12)).unwrap();
        assert!(proj.r_inv_norm_bound() > 1e8 && proj.r_inv_norm_bound().is_finite());

        for &scale in &[1e-200_f64, 1e-180, 1e-154, 1e-150, 1.0, 1e150, 1e154, 1e160] {
            // Exact in-span difference vector y = scale * 1.5 * (b0 - b2) (exact y_perp = 0).
            let y_diff: Vec<f64> = (0..m)
                .map(|i| scale * 1.5 * (basis[(i, 0)] - basis[(i, 2)]))
                .collect();
            let (yp_d, d_d) = proj.project_certified(&y_diff).unwrap();
            for i in 0..m {
                assert!(
                    d_d[i].is_finite(),
                    "y_diff delta[{i}] not finite at scale={scale:e}"
                );
                assert!(
                    yp_d[i].abs() <= d_d[i],
                    "y_diff bound violated at scale={scale:e}, i={i}: |y_perp|={:e} > delta={:e}",
                    yp_d[i].abs(),
                    d_d[i]
                );
            }

            // Exact in-span O(scale) vector y = scale * b0 (hits c1^2 overflow at 1e154/1e160).
            let y_b0: Vec<f64> = (0..m).map(|i| scale * basis[(i, 0)]).collect();
            let (yp_0, d_0) = proj.project_certified(&y_b0).unwrap();
            for i in 0..m {
                assert!(
                    d_0[i].is_finite(),
                    "y_b0 delta[{i}] not finite at scale={scale:e}"
                );
                assert!(
                    yp_0[i].abs() <= d_0[i],
                    "y_b0 bound violated at scale={scale:e}, i={i}: |y_perp|={:e} > delta={:e}",
                    yp_0[i].abs(),
                    d_0[i]
                );
            }
        }

        // 2. Unweighted q_row_bound / e_row_bound underflow reproducer: col_0 = [1, 1, 1, 2^-545].
        let col_tiny_row =
            Mat::from_col_major_slice(&[1.0, 1.0, 1.0, pow2_f64(-545)], 4, 1).unwrap();
        let p_tiny =
            CertifiedMgs2Projector::build_full_rank(4, None, col_tiny_row.as_ref(), None).unwrap();
        assert!(p_tiny.q_hat_row_bound()[3] > 0.0);
        assert!(p_tiny.e_row_bound()[3] > 0.0);
        for y_orth in [[0.3, 0.3, -0.6, 0.0], [1.0, 2.0, -3.0, 0.0]] {
            let (yp, dp) = p_tiny.project_certified(&y_orth).unwrap();
            assert!(dp[3].is_finite() && dp[3] > 0.0);
            assert!(
                yp[3].abs() <= dp[3],
                "tiny-row bound violated: |y_perp[3]|={:e} > delta[3]={:e}",
                yp[3].abs(),
                dp[3]
            );
        }

        // 3. Premature -s_w scaling reproducer: w = 2^-900 with y ~ 2^-700 and w = 2^900 with y ~ 2^700.
        let b_one = Mat::from_col_major_slice(&[1.0, 1.0, 1.0, 1.0], 4, 1).unwrap();
        for (w_exp, y_exp) in [(-900_i32, -700_i32), (900_i32, 700_i32)] {
            let w_vec = vec![pow2_f64(w_exp); 4];
            let p_sw =
                CertifiedMgs2Projector::build_full_rank(4, Some(&w_vec), b_one.as_ref(), None)
                    .unwrap();
            let s = pow2_f64(y_exp);
            let y_orth = [s, s, -2.0 * s, 0.0];
            let (yp_o, d_o) = p_sw.project_certified(&y_orth).unwrap();
            for i in 0..4 {
                assert!(
                    d_o[i].is_finite(),
                    "orth delta[{i}] not finite ({w_exp},{y_exp})"
                );
                assert!(
                    (yp_o[i] - y_orth[i]).abs() <= d_o[i],
                    "orth bound violated ({w_exp},{y_exp}) i={i}"
                );
            }
            let y_span = [s, s, s, s];
            let (yp_s, d_s) = p_sw.project_certified(&y_span).unwrap();
            for i in 0..4 {
                assert!(
                    d_s[i].is_finite(),
                    "span delta[{i}] not finite ({w_exp},{y_exp})"
                );
                assert!(
                    yp_s[i].abs() <= d_s[i],
                    "span bound violated ({w_exp},{y_exp}) i={i}"
                );
            }
        }

        // 4. Subnormal y boundary reproducer: col_0 = [1, 2, 3, 4, 5], y = 2^e * [1, 2, 3, 4, 5].
        let a_mat = Mat::from_col_major_slice(&[1.0, 2.0, 3.0, 4.0, 5.0], 5, 1).unwrap();
        let p_sub = CertifiedMgs2Projector::build_full_rank(5, None, a_mat.as_ref(), None).unwrap();
        for exp in [-1022_i32, -1040, -1070] {
            let scale_mult = scale_by_pow2_exp(1.0, exp);
            let y_sub = [
                scale_mult,
                2.0 * scale_mult,
                3.0 * scale_mult,
                4.0 * scale_mult,
                5.0 * scale_mult,
            ];
            let (yp, dp) = p_sub.project_certified(&y_sub).unwrap();
            for i in 0..5 {
                assert!(
                    dp[i].is_finite(),
                    "subnormal delta[{i}] not finite at exp={exp}"
                );
                assert!(
                    yp[i].abs() <= dp[i],
                    "subnormal bound violated at exp={exp}, i={i}: |y_perp|={:e} > delta={:e}",
                    yp[i].abs(),
                    dp[i]
                );
            }
        }

        // 5. Exact zero vector still yields exact 0.0 bounds and 0-ULP parity on -0.0.
        let (yp_z, dp_z) = p_sub
            .project_certified(&[-0.0, 0.0, -0.0, 0.0, 0.0])
            .unwrap();
        let y_plain_z = p_sub.project(&[-0.0, 0.0, -0.0, 0.0, 0.0]).unwrap();
        for i in 0..5 {
            assert_eq!(yp_z[i].to_bits(), y_plain_z[i].to_bits());
            assert_eq!(dp_z[i], 0.0);
        }
    }
}
