//! Quarantined `x86_64` AVX2+FMA error-free transformations (Ogita–Rump–Oishi `TwoProd` +
//! Knuth `TwoSum` 4-lane `Dot2` for `compensated_dot`, `weighted_dot`, `frobenius_inner`, and
//! `compensated_gemv[_t]_into`) and checked elementwise matrix/vector scans and streaming commits.
//!
//! Every EFT fast-path kernel preserves exact `0`-ULP lane-wise parity with its paired pure-safe
//! scalar `f64::mul_add` reference implementation across all alignments and tail lengths.

#![allow(
    unsafe_code,
    reason = "Quarantined runtime-checked x86_64 AVX2+FMA EFT and checked elementwise microkernels on bounds-checked slices."
)]

use std::arch::x86_64::{
    __m256d, _mm256_add_epi64, _mm256_add_pd, _mm256_and_pd, _mm256_castpd_si256,
    _mm256_castsi256_pd, _mm256_fmadd_pd, _mm256_fmsub_pd, _mm256_mul_pd, _mm256_or_si256,
    _mm256_set1_epi64x, _mm256_set1_pd, _mm256_setzero_pd, _mm256_setzero_si256, _mm256_sub_pd,
    _mm256_testz_si256, _mm256_xor_pd,
};

use linearspan_core::{MatMut, MatRef, Result, two_sum};

use super::stream::transpose4;
use super::x86_avx2::has_avx2_fma;
use super::x86_avx2_direct::{loadu_pd4, storeu_pd4};
use crate::products::ordinary;

/// Merge two `(sum, comp)` pairs via branchless Knuth `TwoSum`, matching scalar `merge_dot2`.
#[inline(always)]
fn merge_dot2_pair(left: (f64, f64), right: (f64, f64)) -> (f64, f64) {
    let s = left.0 + right.0;
    let v = s - left.0;
    let e = (left.0 - (s - v)) + (right.0 - v);
    (s, (left.1 + right.1) + e)
}

/// Scalar single-lane `Dot2` step matching `blas1::dot2_step` bit-for-bit (used for `0..3` tails).
#[inline]
#[target_feature(enable = "avx2,fma")]
fn dot2_tail_step(s: &mut f64, c: &mut f64, m: &mut f64, x: f64, y: f64) {
    let p = x * y;
    let ep = x.mul_add(y, -p);
    let t = *s + p;
    let v = t - *s;
    let es = (*s - (t - v)) + (p - v);
    *s = t;
    *c += ep + es;
    *m += p.abs();
}

/// Scalar single-lane scaled `Dot2` step matching `comp_gemv::dot2_scaled_step` bit-for-bit.
#[inline]
#[target_feature(enable = "avx2,fma")]
fn dot2_scaled_tail_step<const ALPHA_ONE: bool>(
    s: &mut f64,
    c: &mut f64,
    m: &mut f64,
    alpha: f64,
    a_ij: f64,
    x_j: f64,
) {
    let p = a_ij * x_j;
    let ep = a_ij.mul_add(x_j, -p);
    let (q, eq) = if ALPHA_ONE {
        (p, ep)
    } else {
        let q_hi = alpha * p;
        let q_lo1 = alpha.mul_add(p, -q_hi);
        (q_hi, alpha.mul_add(ep, q_lo1))
    };
    let t = *s + q;
    let v = t - *s;
    let es = (*s - (t - v)) + (q - v);
    *s = t;
    *c += eq + es;
    *m += q.abs();
}

/// 4-lane AVX2+FMA Ogita–Rump–Oishi `TwoProd` (`_mm256_mul_pd` + `_mm256_fmsub_pd`) fused with
/// branchless Knuth `TwoSum` (`6` `vaddpd`/`vsubpd` ops, with only a single `vaddpd` on each of
/// the loop-carried `s`, `c`, and `m` chains).
#[inline]
#[target_feature(enable = "avx2,fma")]
fn dot2_step_pd(
    s: &mut __m256d,
    c: &mut __m256d,
    m: &mut __m256d,
    vx: __m256d,
    vy: __m256d,
    abs_mask: __m256d,
) {
    let p = _mm256_mul_pd(vx, vy);
    let ep = _mm256_fmsub_pd(vx, vy, p);
    let t = _mm256_add_pd(*s, p);
    let v = _mm256_sub_pd(t, *s);
    let tv = _mm256_sub_pd(t, v);
    let pv = _mm256_sub_pd(p, v);
    let es = _mm256_add_pd(_mm256_sub_pd(*s, tv), pv);
    *s = t;
    *c = _mm256_add_pd(*c, _mm256_add_pd(ep, es));
    *m = _mm256_add_pd(*m, _mm256_and_pd(p, abs_mask));
}

/// 4-lane AVX2+FMA scaled `Dot2` step for `alpha * a_ij * x_j`, specialized on `ALPHA_ONE`.
#[inline]
#[target_feature(enable = "avx2,fma")]
fn dot2_scaled_step_pd<const ALPHA_ONE: bool>(
    s: &mut __m256d,
    c: &mut __m256d,
    m: &mut __m256d,
    alpha_v: __m256d,
    va: __m256d,
    vx: __m256d,
    abs_mask: __m256d,
) {
    let p = _mm256_mul_pd(va, vx);
    let ep = _mm256_fmsub_pd(va, vx, p);
    let (q, eq) = if ALPHA_ONE {
        (p, ep)
    } else {
        let q_hi = _mm256_mul_pd(alpha_v, p);
        let q_lo1 = _mm256_fmsub_pd(alpha_v, p, q_hi);
        (q_hi, _mm256_fmadd_pd(alpha_v, ep, q_lo1))
    };
    let t = _mm256_add_pd(*s, q);
    let v = _mm256_sub_pd(t, *s);
    let tv = _mm256_sub_pd(t, v);
    let qv = _mm256_sub_pd(q, v);
    let es = _mm256_add_pd(_mm256_sub_pd(*s, tv), qv);
    *s = t;
    *c = _mm256_add_pd(*c, _mm256_add_pd(eq, es));
    *m = _mm256_add_pd(*m, _mm256_and_pd(q, abs_mask));
}

#[inline]
#[target_feature(enable = "avx2,fma")]
fn abs_mask_pd() -> __m256d {
    _mm256_castsi256_pd(_mm256_set1_epi64x(i64::MAX))
}

#[cfg_attr(all(target_feature = "avx2", target_feature = "fma"), inline)]
#[target_feature(enable = "avx2,fma")]
fn dot2_4way_parts_avx2_fma(a: &[f64], b: &[f64]) -> ((f64, f64), f64) {
    let n = a.len().min(b.len());
    let (a, b) = (&a[..n], &b[..n]);
    let mask = abs_mask_pd();
    let mut s = _mm256_setzero_pd();
    let mut c = _mm256_setzero_pd();
    let mut m = _mm256_setzero_pd();

    let (oct_a, tail_a) = a.as_chunks::<8>();
    let (oct_b, tail_b) = b.as_chunks::<8>();
    for (oa, ob) in oct_a.iter().zip(oct_b.iter()) {
        let (ca, _) = oa.as_chunks::<4>();
        let (cb, _) = ob.as_chunks::<4>();
        dot2_step_pd(
            &mut s,
            &mut c,
            &mut m,
            loadu_pd4(&ca[0]),
            loadu_pd4(&cb[0]),
            mask,
        );
        dot2_step_pd(
            &mut s,
            &mut c,
            &mut m,
            loadu_pd4(&ca[1]),
            loadu_pd4(&cb[1]),
            mask,
        );
    }

    let (quad_a, rem_a) = tail_a.as_chunks::<4>();
    let (quad_b, rem_b) = tail_b.as_chunks::<4>();
    for (qa, qb) in quad_a.iter().zip(quad_b.iter()) {
        dot2_step_pd(&mut s, &mut c, &mut m, loadu_pd4(qa), loadu_pd4(qb), mask);
    }

    let mut sa = [0.0_f64; 4];
    let mut ca = [0.0_f64; 4];
    let mut ma = [0.0_f64; 4];
    storeu_pd4(&mut sa, s);
    storeu_pd4(&mut ca, c);
    storeu_pd4(&mut ma, m);

    for (k, (&xv, &yv)) in rem_a.iter().zip(rem_b.iter()).enumerate() {
        dot2_tail_step(&mut sa[k], &mut ca[k], &mut ma[k], xv, yv);
    }

    let l01 = merge_dot2_pair((sa[0], ca[0]), (sa[1], ca[1]));
    let l23 = merge_dot2_pair((sa[2], ca[2]), (sa[3], ca[3]));
    let merged = merge_dot2_pair(l01, l23);
    let mag = (ma[0] + ma[1]) + (ma[2] + ma[3]);
    (merged, mag)
}

/// Runtime-dispatched AVX2+FMA 4-lane `Dot2` inner product (`0`-ULP identical to scalar `dot2_4way`).
#[inline]
pub(crate) fn try_dot2_4way_avx2(a: &[f64], b: &[f64]) -> Option<(f64, f64)> {
    if a.is_empty() || !has_avx2_fma() {
        return None;
    }
    // SAFETY: `has_avx2_fma()` verified `avx2` and `fma` support at runtime; `a` and `b` are
    // valid shared slices accessed exclusively via bounds-checked fixed-size array chunks.
    let ((sum, comp), mag) = unsafe { dot2_4way_parts_avx2_fma(a, b) };
    Some((sum + comp, mag))
}

/// Runtime-dispatched AVX2+FMA 4-lane `Dot2` returning unmerged `((sum, comp), mag)` for
/// `mat_ops::frobenius_inner` without nested `with_fma` dispatch (`0`-ULP parity).
#[inline]
pub(crate) fn try_dot2_4way_parts_avx2(a: &[f64], b: &[f64]) -> Option<((f64, f64), f64)> {
    if a.is_empty() || !has_avx2_fma() {
        return None;
    }
    // SAFETY: `has_avx2_fma()` verified `avx2` and `fma` support at runtime; `a` and `b` are
    // valid shared slices accessed exclusively via bounds-checked fixed-size array chunks.
    Some(unsafe { dot2_4way_parts_avx2_fma(a, b) })
}

#[cfg_attr(all(target_feature = "avx2", target_feature = "fma"), inline)]
#[target_feature(enable = "avx2,fma")]
fn dot2_strided_avx2_fma(
    da: &[f64],
    stride_a: usize,
    db: &[f64],
    stride_b: usize,
    outer: usize,
    inner: usize,
) -> ((f64, f64), f64) {
    let mask = abs_mask_pd();
    let mut vs = _mm256_setzero_pd();
    let mut vc = _mm256_setzero_pd();
    let mut vm = _mm256_setzero_pd();

    if (inner & 3) == 0 {
        for o in 0..outer {
            let (ca, _) = da[o * stride_a..o * stride_a + inner].as_chunks::<4>();
            let (cb, _) = db[o * stride_b..o * stride_b + inner].as_chunks::<4>();
            for (xa, xb) in ca.iter().zip(cb.iter()) {
                dot2_step_pd(
                    &mut vs,
                    &mut vc,
                    &mut vm,
                    loadu_pd4(xa),
                    loadu_pd4(xb),
                    mask,
                );
            }
        }
        let (mut sa, mut ca, mut ma) = ([0.0_f64; 4], [0.0_f64; 4], [0.0_f64; 4]);
        storeu_pd4(&mut sa, vs);
        storeu_pd4(&mut ca, vc);
        storeu_pd4(&mut ma, vm);
        let l01 = merge_dot2_pair((sa[0], ca[0]), (sa[1], ca[1]));
        let l23 = merge_dot2_pair((sa[2], ca[2]), (sa[3], ca[3]));
        return (merge_dot2_pair(l01, l23), (ma[0] + ma[1]) + (ma[2] + ma[3]));
    }

    let (mut sa, mut ca, mut ma) = ([0.0_f64; 4], [0.0_f64; 4], [0.0_f64; 4]);
    let mut tail_lane = 0_usize;
    for o in 0..outer {
        let (chunks_a, rem_a) = da[o * stride_a..o * stride_a + inner].as_chunks::<4>();
        let (chunks_b, rem_b) = db[o * stride_b..o * stride_b + inner].as_chunks::<4>();
        if !chunks_a.is_empty() {
            vs = loadu_pd4(&sa);
            vc = loadu_pd4(&ca);
            vm = loadu_pd4(&ma);
            for (xa, xb) in chunks_a.iter().zip(chunks_b.iter()) {
                dot2_step_pd(
                    &mut vs,
                    &mut vc,
                    &mut vm,
                    loadu_pd4(xa),
                    loadu_pd4(xb),
                    mask,
                );
            }
            storeu_pd4(&mut sa, vs);
            storeu_pd4(&mut ca, vc);
            storeu_pd4(&mut ma, vm);
        }
        for (&x, &y) in rem_a.iter().zip(rem_b.iter()) {
            let lane = tail_lane;
            tail_lane = (lane + 1) & 3;
            dot2_tail_step(&mut sa[lane], &mut ca[lane], &mut ma[lane], x, y);
        }
    }
    let l01 = merge_dot2_pair((sa[0], ca[0]), (sa[1], ca[1]));
    let l23 = merge_dot2_pair((sa[2], ca[2]), (sa[3], ca[3]));
    (merge_dot2_pair(l01, l23), (ma[0] + ma[1]) + (ma[2] + ma[3]))
}

/// Single-dispatch AVX2+FMA 4-lane `Dot2` over strided column-major or row-major matrix pairs
/// (`0`-ULP identical to `mat_ops::Dot2Accum`).
#[inline]
pub(crate) fn try_dot2_strided_avx2(
    da: &[f64],
    stride_a: usize,
    db: &[f64],
    stride_b: usize,
    outer: usize,
    inner: usize,
) -> Option<((f64, f64), f64)> {
    if outer == 0 || inner == 0 || !has_avx2_fma() {
        return None;
    }
    // SAFETY: `has_avx2_fma()` verified `avx2` and `fma` support at runtime; `da` and `db` are
    // valid shared slices accessed exclusively via bounds-checked fixed-size array chunks.
    Some(unsafe { dot2_strided_avx2_fma(da, stride_a, db, stride_b, outer, inner) })
}

#[cfg_attr(all(target_feature = "avx2", target_feature = "fma"), inline)]
#[target_feature(enable = "avx2,fma")]
fn dot2_weighted_4way_avx2_fma(x: &[f64], y: &[f64], w: &[f64]) -> (f64, f64, bool) {
    let n = x.len().min(y.len()).min(w.len());
    let (x, y, w) = (&x[..n], &y[..n], &w[..n]);
    let mask = abs_mask_pd();
    let neg_767 = _mm256_set1_epi64x(-(767 << 52));
    let mut s = _mm256_setzero_pd();
    let mut c = _mm256_setzero_pd();
    let mut m = _mm256_setzero_pd();
    let mut flag = _mm256_setzero_si256();

    let (cx, rx) = x.as_chunks::<4>();
    let (cy, ry) = y.as_chunks::<4>();
    let (cw, rw) = w.as_chunks::<4>();

    for ((xa, ya), wa) in cx.iter().zip(cy.iter()).zip(cw.iter()) {
        let vx = loadu_pd4(xa);
        let vy = loadu_pd4(ya);
        let vw = loadu_pd4(wa);
        flag = _mm256_or_si256(flag, _mm256_add_epi64(_mm256_castpd_si256(vx), neg_767));
        flag = _mm256_or_si256(flag, _mm256_add_epi64(_mm256_castpd_si256(vy), neg_767));
        flag = _mm256_or_si256(flag, _mm256_add_epi64(_mm256_castpd_si256(vw), neg_767));

        let p1 = _mm256_mul_pd(vx, vy);
        let e1 = _mm256_fmsub_pd(vx, vy, p1);
        let p = _mm256_mul_pd(p1, vw);
        let e2 = _mm256_fmsub_pd(p1, vw, p);
        let ep = _mm256_fmadd_pd(e1, vw, e2);

        let t = _mm256_add_pd(s, p);
        let v = _mm256_sub_pd(t, s);
        let tv = _mm256_sub_pd(t, v);
        let pv = _mm256_sub_pd(p, v);
        let es = _mm256_add_pd(_mm256_sub_pd(s, tv), pv);
        s = t;
        c = _mm256_add_pd(c, _mm256_add_pd(ep, es));
        m = _mm256_add_pd(m, _mm256_and_pd(p, mask));
    }

    let mut sa = [0.0_f64; 4];
    let mut ca = [0.0_f64; 4];
    let mut ma = [0.0_f64; 4];
    storeu_pd4(&mut sa, s);
    storeu_pd4(&mut ca, c);
    storeu_pd4(&mut ma, m);

    let mut tail_ord = true;
    for (k, ((&xi, &yi), &wi)) in rx.iter().zip(ry.iter()).zip(rw.iter()).enumerate() {
        tail_ord &= ordinary(xi) & ordinary(yi) & ordinary(wi);
        let p1 = xi * yi;
        let e1 = xi.mul_add(yi, -p1);
        let p = p1 * wi;
        let e2 = p1.mul_add(wi, -p);
        let ep = e1.mul_add(wi, e2);
        let t = sa[k] + p;
        let v = t - sa[k];
        let es = (sa[k] - (t - v)) + (p - v);
        sa[k] = t;
        ca[k] += ep + es;
        ma[k] += p.abs();
    }

    let fast_ord = _mm256_testz_si256(flag, _mm256_set1_epi64x(0x600 << 52)) != 0;
    let all_ord = tail_ord
        && (fast_ord
            || super::x86_avx2_blas12::ordinary_strips([
                &x[..cx.len() * 4],
                &y[..cy.len() * 4],
                &w[..cw.len() * 4],
            ]));

    let l01 = merge_dot2_pair((sa[0], ca[0]), (sa[1], ca[1]));
    let l23 = merge_dot2_pair((sa[2], ca[2]), (sa[3], ca[3]));
    let (sum, comp) = merge_dot2_pair(l01, l23);
    let mag = (ma[0] + ma[1]) + (ma[2] + ma[3]);
    (sum + comp, mag, all_ord)
}

/// Runtime-dispatched AVX2+FMA 4-lane weighted `Dot2` (`0`-ULP identical to `dot2_weighted_4way`).
#[inline]
pub(crate) fn try_dot2_weighted_4way_avx2(
    x: &[f64],
    y: &[f64],
    w: &[f64],
) -> Option<(f64, f64, bool)> {
    if x.is_empty() || !has_avx2_fma() {
        return None;
    }
    // SAFETY: `has_avx2_fma()` verified `avx2` and `fma` support; `x`, `y`, `w` are bounds-checked
    // shared slices accessed exclusively via fixed-size array chunks.
    Some(unsafe { dot2_weighted_4way_avx2_fma(x, y, w) })
}

#[derive(Clone, Copy)]
struct GemvScalars {
    alpha: f64,
    beta: f64,
    cond_scale: f64,
}

#[inline]
#[target_feature(enable = "avx2,fma")]
fn finalize_gemv_row_dot2(
    scm: [__m256d; 3],
    rem_a: &[f64],
    rem_x: &[f64],
    sc: GemvScalars,
    old_yi: f64,
) -> (f64, f64) {
    let mut sa = [0.0_f64; 4];
    let mut ca = [0.0_f64; 4];
    let mut ma = [0.0_f64; 4];
    storeu_pd4(&mut sa, scm[0]);
    storeu_pd4(&mut ca, scm[1]);
    storeu_pd4(&mut ma, scm[2]);

    if sc.alpha == 1.0 {
        for (k, (&aij, &xj)) in rem_a.iter().zip(rem_x.iter()).enumerate() {
            dot2_scaled_tail_step::<true>(&mut sa[k], &mut ca[k], &mut ma[k], sc.alpha, aij, xj);
        }
    } else {
        for (k, (&aij, &xj)) in rem_a.iter().zip(rem_x.iter()).enumerate() {
            dot2_scaled_tail_step::<false>(&mut sa[k], &mut ca[k], &mut ma[k], sc.alpha, aij, xj);
        }
    }

    let l01 = merge_dot2_pair((sa[0], ca[0]), (sa[1], ca[1]));
    let l23 = merge_dot2_pair((sa[2], ca[2]), (sa[3], ca[3]));
    let (mut sum, mut comp) = merge_dot2_pair(l01, l23);
    let mut mag = (ma[0] + ma[1]) + (ma[2] + ma[3]);

    if sc.beta != 0.0 {
        dot2_scaled_tail_step::<true>(&mut sum, &mut comp, &mut mag, 1.0, sc.beta, old_yi);
    }
    (sum + comp, mag)
}

#[inline]
fn certify_gemv_row(
    total: f64,
    mag: f64,
    n: usize,
    cond_scale: f64,
    beta: f64,
    old_yi: f64,
) -> Option<f64> {
    const MIN: f64 = f64::from_bits((1023 - 900) << 52);
    const MAX: f64 = f64::from_bits((1023 + 960) << 52);

    let abs_total = total.abs();
    let steps = (n / 4 + 5) as f64;
    if (MIN..=MAX).contains(&abs_total)
        && steps < 67_108_864.0
        && (steps * steps) * mag <= cond_scale * abs_total
    {
        return Some(total);
    }
    // Caller certified `all_ordinary` and `alpha != 0.0`, so any nonzero term `alpha * a_ij * x_j`
    // has magnitude >= 2^-840 > 0 in binary64; `mag == 0.0` implies every term had a zero factor.
    if total == 0.0 && mag == 0.0 && (beta == 0.0 || old_yi == 0.0) {
        return Some(0.0);
    }
    None
}

#[target_feature(enable = "avx2,fma")]
fn comp_gemv_rowmajor_avx2_fma<const ALPHA_ONE: bool>(
    data: &[f64],
    rs: usize,
    sc: GemvScalars,
    x: &[f64],
    y: &mut [f64],
    eval_exact: &dyn Fn(usize, f64) -> Result<f64>,
) -> Result<()> {
    let n = x.len();
    let m = y.len();
    let mask = abs_mask_pd();
    let alpha_v = _mm256_set1_pd(sc.alpha);
    let (cx, rem_x) = x.as_chunks::<4>();

    let mut i = 0_usize;
    // Process 2 rows per pass over `x`: `6` YMM accumulators + `1` x load + `2` row loads = `9` YMMs (0 spills).
    while i + 2 <= m {
        let row0 = &data[i * rs..i * rs + n];
        let row1 = &data[(i + 1) * rs..(i + 1) * rs + n];
        let (ca0, rem_a0) = row0.as_chunks::<4>();
        let (ca1, rem_a1) = row1.as_chunks::<4>();

        let mut s0 = _mm256_setzero_pd();
        let mut c0 = _mm256_setzero_pd();
        let mut m0 = _mm256_setzero_pd();
        let mut s1 = _mm256_setzero_pd();
        let mut c1 = _mm256_setzero_pd();
        let mut m1 = _mm256_setzero_pd();

        for ((a0, a1), xv) in ca0.iter().zip(ca1.iter()).zip(cx.iter()) {
            let vx = loadu_pd4(xv);
            dot2_scaled_step_pd::<ALPHA_ONE>(
                &mut s0,
                &mut c0,
                &mut m0,
                alpha_v,
                loadu_pd4(a0),
                vx,
                mask,
            );
            dot2_scaled_step_pd::<ALPHA_ONE>(
                &mut s1,
                &mut c1,
                &mut m1,
                alpha_v,
                loadu_pd4(a1),
                vx,
                mask,
            );
        }

        let old0 = if sc.beta == 0.0 { 0.0 } else { y[i] };
        let old1 = if sc.beta == 0.0 { 0.0 } else { y[i + 1] };
        let (tot0, mag0) = finalize_gemv_row_dot2([s0, c0, m0], rem_a0, rem_x, sc, old0);
        let (tot1, mag1) = finalize_gemv_row_dot2([s1, c1, m1], rem_a1, rem_x, sc, old1);

        y[i] = match certify_gemv_row(tot0, mag0, n, sc.cond_scale, sc.beta, old0) {
            Some(v) => v,
            None => eval_exact(i, old0)?,
        };
        y[i + 1] = match certify_gemv_row(tot1, mag1, n, sc.cond_scale, sc.beta, old1) {
            Some(v) => v,
            None => eval_exact(i + 1, old1)?,
        };
        i += 2;
    }

    if i < m {
        let row0 = &data[i * rs..i * rs + n];
        let (ca0, rem_a0) = row0.as_chunks::<4>();
        let mut s0 = _mm256_setzero_pd();
        let mut c0 = _mm256_setzero_pd();
        let mut m0 = _mm256_setzero_pd();
        for (a0, xv) in ca0.iter().zip(cx.iter()) {
            dot2_scaled_step_pd::<ALPHA_ONE>(
                &mut s0,
                &mut c0,
                &mut m0,
                alpha_v,
                loadu_pd4(a0),
                loadu_pd4(xv),
                mask,
            );
        }
        let old0 = if sc.beta == 0.0 { 0.0 } else { y[i] };
        let (tot0, mag0) = finalize_gemv_row_dot2([s0, c0, m0], rem_a0, rem_x, sc, old0);
        y[i] = match certify_gemv_row(tot0, mag0, n, sc.cond_scale, sc.beta, old0) {
            Some(v) => v,
            None => eval_exact(i, old0)?,
        };
    }
    Ok(())
}

/// Column-major 4-row blocked AVX2+FMA `Dot2` GEMV: transposes `4 x 64` column-major micro-blocks
/// into an L1-hot `2 KiB` stack staging buffer (`[f64; 256]`) via in-register `transpose4` so both
/// column loads and `Dot2` accumulations run with contiguous vector accesses and zero register spills,
/// producing `0`-ULP bit-identical results to `comp_gemv_rowmajor_avx2_fma`.
#[target_feature(enable = "avx2,fma")]
fn comp_gemv_colmajor_avx2_fma<const ALPHA_ONE: bool>(
    data: &[f64],
    cs: usize,
    sc: GemvScalars,
    x: &[f64],
    y: &mut [f64],
    eval_exact: &dyn Fn(usize, f64) -> Result<f64>,
) -> Result<()> {
    const COL_BLK: usize = 64;
    let m = y.len();
    let n = x.len();
    let n4 = n / 4 * 4;
    let rem_x = &x[n4..];
    let mask = abs_mask_pd();
    let alpha_v = _mm256_set1_pd(sc.alpha);
    let mut stage = [[0.0_f64; COL_BLK]; 4];

    let mut i = 0_usize;
    while i + 4 <= m {
        let mut s = [_mm256_setzero_pd(); 4];
        let mut c = [_mm256_setzero_pd(); 4];
        let mut mag = [_mm256_setzero_pd(); 4];

        let mut j0 = 0_usize;
        while j0 < n4 {
            let blk_cols = (n4 - j0).min(COL_BLK);
            for col_quad in (0..blk_cols).step_by(4) {
                let gcol = j0 + col_quad;
                let c0 = loadu_pd4(&data[gcol * cs + i..gcol * cs + i + 4].as_chunks::<4>().0[0]);
                let c1 = loadu_pd4(
                    &data[(gcol + 1) * cs + i..(gcol + 1) * cs + i + 4]
                        .as_chunks::<4>()
                        .0[0],
                );
                let c2 = loadu_pd4(
                    &data[(gcol + 2) * cs + i..(gcol + 2) * cs + i + 4]
                        .as_chunks::<4>()
                        .0[0],
                );
                let c3 = loadu_pd4(
                    &data[(gcol + 3) * cs + i..(gcol + 3) * cs + i + 4]
                        .as_chunks::<4>()
                        .0[0],
                );
                let rows = transpose4([c0, c1, c2, c3]);
                for r in 0..4 {
                    storeu_pd4(
                        &mut stage[r][col_quad..col_quad + 4].as_chunks_mut::<4>().0[0],
                        rows[r],
                    );
                }
            }

            let x_blk = x[j0..j0 + blk_cols].as_chunks::<4>().0;
            for pair in [0_usize, 2] {
                let r_a = stage[pair][..blk_cols].as_chunks::<4>().0;
                let r_b = stage[pair + 1][..blk_cols].as_chunks::<4>().0;
                let (mut sa, mut ca, mut ma) = (s[pair], c[pair], mag[pair]);
                let (mut sb, mut cb, mut mb) = (s[pair + 1], c[pair + 1], mag[pair + 1]);
                for ((va, vb), vx) in r_a.iter().zip(r_b.iter()).zip(x_blk.iter()) {
                    let xv = loadu_pd4(vx);
                    dot2_scaled_step_pd::<ALPHA_ONE>(
                        &mut sa,
                        &mut ca,
                        &mut ma,
                        alpha_v,
                        loadu_pd4(va),
                        xv,
                        mask,
                    );
                    dot2_scaled_step_pd::<ALPHA_ONE>(
                        &mut sb,
                        &mut cb,
                        &mut mb,
                        alpha_v,
                        loadu_pd4(vb),
                        xv,
                        mask,
                    );
                }
                (s[pair], c[pair], mag[pair]) = (sa, ca, ma);
                (s[pair + 1], c[pair + 1], mag[pair + 1]) = (sb, cb, mb);
            }
            j0 += blk_cols;
        }

        for r in 0..4 {
            let gi = i + r;
            let mut rem_a = [0.0_f64; 3];
            for (k, slot) in rem_a.iter_mut().enumerate().take(n - n4) {
                *slot = data[(n4 + k) * cs + gi];
            }
            let old = if sc.beta == 0.0 { 0.0 } else { y[gi] };
            let (tot, mg) =
                finalize_gemv_row_dot2([s[r], c[r], mag[r]], &rem_a[..n - n4], rem_x, sc, old);
            y[gi] = match certify_gemv_row(tot, mg, n, sc.cond_scale, sc.beta, old) {
                Some(v) => v,
                None => eval_exact(gi, old)?,
            };
        }
        i += 4;
    }

    // Remaining 1..3 rows.
    while i < m {
        let mut s0 = _mm256_setzero_pd();
        let mut c0 = _mm256_setzero_pd();
        let mut m0 = _mm256_setzero_pd();
        let (cx, _) = x[..n4].as_chunks::<4>();
        for (blk, xv) in cx.iter().enumerate() {
            let base = blk * 4;
            let row_chunk = [
                data[base * cs + i],
                data[(base + 1) * cs + i],
                data[(base + 2) * cs + i],
                data[(base + 3) * cs + i],
            ];
            dot2_scaled_step_pd::<ALPHA_ONE>(
                &mut s0,
                &mut c0,
                &mut m0,
                alpha_v,
                loadu_pd4(&row_chunk),
                loadu_pd4(xv),
                mask,
            );
        }
        let mut rem_a = [0.0_f64; 3];
        for (k, slot) in rem_a.iter_mut().enumerate().take(n - n4) {
            *slot = data[(n4 + k) * cs + i];
        }
        let old = if sc.beta == 0.0 { 0.0 } else { y[i] };
        let (tot, mg) = finalize_gemv_row_dot2([s0, c0, m0], &rem_a[..n - n4], rem_x, sc, old);
        y[i] = match certify_gemv_row(tot, mg, n, sc.cond_scale, sc.beta, old) {
            Some(v) => v,
            None => eval_exact(i, old)?,
        };
        i += 1;
    }
    Ok(())
}

/// Dispatch entry for `compensated_gemv[_t]_into` on `all_ordinary` inputs (`0`-ULP parity).
pub(crate) fn try_compensated_gemv_avx2(
    op: MatRef<'_, f64>,
    alpha: f64,
    x: &[f64],
    beta: f64,
    y: &mut [f64],
    eval_exact: impl Fn(usize, f64) -> Result<f64>,
) -> Result<bool> {
    if !has_avx2_fma() {
        return Ok(false);
    }
    const COND_POW2: f64 = f64::from_bits((1023 + 44) << 52);
    const COND_GEN: f64 = f64::from_bits((1023 + 42) << 52);
    let alpha_is_pow2 = (alpha.to_bits() & ((1_u64 << 52) - 1)) == 0;
    let cond_scale = if alpha_is_pow2 { COND_POW2 } else { COND_GEN };
    let sc = GemvScalars {
        alpha,
        beta,
        cond_scale,
    };

    if let Some((data, rs)) = op.try_strided_row_major() {
        if alpha == 1.0 {
            // SAFETY: `has_avx2_fma()` verified `avx2` and `fma`; `data`, `x`, `y` are validated slices.
            unsafe {
                comp_gemv_rowmajor_avx2_fma::<true>(data, rs, sc, x, y, &eval_exact)?;
            }
        } else {
            // SAFETY: `has_avx2_fma()` verified `avx2` and `fma`; `data`, `x`, `y` are validated slices.
            unsafe {
                comp_gemv_rowmajor_avx2_fma::<false>(data, rs, sc, x, y, &eval_exact)?;
            }
        }
        return Ok(true);
    }

    if let Some((data, cs)) = op.try_strided_col_major() {
        if alpha == 1.0 {
            // SAFETY: `has_avx2_fma()` verified `avx2` and `fma`; `data`, `x`, `y` are validated slices.
            unsafe {
                comp_gemv_colmajor_avx2_fma::<true>(data, cs, sc, x, y, &eval_exact)?;
            }
        } else {
            // SAFETY: `has_avx2_fma()` verified `avx2` and `fma`; `data`, `x`, `y` are validated slices.
            unsafe {
                comp_gemv_colmajor_avx2_fma::<false>(data, cs, sc, x, y, &eval_exact)?;
            }
        }
        return Ok(true);
    }

    Ok(false)
}

/// Fused single-pass AVX2+FMA symmetric-lower EFT segment kernel: sweeps one contiguous lower
/// column tail `a[j+1..n, j]` (or lower row prefix `a[i, 0..i]`) once, simultaneously updating
/// 4-lane `Dot2` AXPY accumulators `(s_seg, c_seg, m_seg)` with `alpha * a_seg[k] * x_piv` and
/// reducing the mirrored strict-upper 4-lane `Dot2` inner product `alpha * (a_seg · x_seg)` into
/// `(dot_s, dot_c, dot_m)` (`0`-ULP identical to `comp_gemv::sym_eft_segment_scalar`).
#[inline]
#[target_feature(enable = "avx2,fma")]
fn sym_eft_segment_avx2_fma<const UNIT_ALPHA: bool>(
    alpha: f64,
    x_piv: f64,
    a_seg: &[f64],
    x_seg: &[f64],
    s_seg: &mut [f64],
    c_seg: &mut [f64],
    m_seg: &mut [f64],
) -> (f64, f64, f64) {
    let n = a_seg
        .len()
        .min(x_seg.len())
        .min(s_seg.len())
        .min(c_seg.len())
        .min(m_seg.len());
    let (a_seg, x_seg) = (&a_seg[..n], &x_seg[..n]);
    let (s_seg, c_seg, m_seg) = (&mut s_seg[..n], &mut c_seg[..n], &mut m_seg[..n]);
    let mask = abs_mask_pd();
    let vxp = _mm256_set1_pd(x_piv);
    let mut vds = _mm256_setzero_pd();
    let mut vdc = _mm256_setzero_pd();
    let mut vdm = _mm256_setzero_pd();

    let (ca, ra) = a_seg.as_chunks::<4>();
    let (cx, rx) = x_seg.as_chunks::<4>();
    let (cs, rs) = s_seg.as_chunks_mut::<4>();
    let (cc, rc) = c_seg.as_chunks_mut::<4>();
    let (cm, rm) = m_seg.as_chunks_mut::<4>();

    if UNIT_ALPHA {
        let sign_v = if alpha < 0.0 {
            _mm256_set1_pd(-0.0)
        } else {
            _mm256_setzero_pd()
        };
        for ((((a4, x4), s4), c4), m4) in ca.iter().zip(cx).zip(cs).zip(cc).zip(cm) {
            let va = _mm256_xor_pd(loadu_pd4(a4), sign_v);
            dot2_step_pd(&mut vds, &mut vdc, &mut vdm, va, loadu_pd4(x4), mask);
            let (mut vs, mut vc, mut vm) = (loadu_pd4(s4), loadu_pd4(c4), loadu_pd4(m4));
            dot2_step_pd(&mut vs, &mut vc, &mut vm, va, vxp, mask);
            storeu_pd4(s4, vs);
            storeu_pd4(c4, vc);
            storeu_pd4(m4, vm);
        }
    } else {
        let alpha_v = _mm256_set1_pd(alpha);
        for ((((a4, x4), s4), c4), m4) in ca.iter().zip(cx).zip(cs).zip(cc).zip(cm) {
            let va = loadu_pd4(a4);
            dot2_scaled_step_pd::<false>(
                &mut vds,
                &mut vdc,
                &mut vdm,
                alpha_v,
                va,
                loadu_pd4(x4),
                mask,
            );
            let (mut vs, mut vc, mut vm) = (loadu_pd4(s4), loadu_pd4(c4), loadu_pd4(m4));
            dot2_scaled_step_pd::<false>(&mut vs, &mut vc, &mut vm, alpha_v, va, vxp, mask);
            storeu_pd4(s4, vs);
            storeu_pd4(c4, vc);
            storeu_pd4(m4, vm);
        }
    }

    let (mut ds, mut dc, mut dm) = ([0.0_f64; 4], [0.0_f64; 4], [0.0_f64; 4]);
    storeu_pd4(&mut ds, vds);
    storeu_pd4(&mut dc, vdc);
    storeu_pd4(&mut dm, vdm);

    for (k, &ak_raw) in ra.iter().enumerate() {
        if UNIT_ALPHA {
            let ak = if alpha < 0.0 { -ak_raw } else { ak_raw };
            dot2_tail_step(&mut ds[k], &mut dc[k], &mut dm[k], ak, rx[k]);
            dot2_tail_step(&mut rs[k], &mut rc[k], &mut rm[k], ak, x_piv);
        } else {
            dot2_scaled_tail_step::<false>(
                &mut ds[k], &mut dc[k], &mut dm[k], alpha, ak_raw, rx[k],
            );
            dot2_scaled_tail_step::<false>(
                &mut rs[k], &mut rc[k], &mut rm[k], alpha, ak_raw, x_piv,
            );
        }
    }

    let l01 = merge_dot2_pair((ds[0], dc[0]), (ds[1], dc[1]));
    let l23 = merge_dot2_pair((ds[2], dc[2]), (ds[3], dc[3]));
    let (dot_s, dot_c) = merge_dot2_pair(l01, l23);
    let dot_m = (dm[0] + dm[1]) + (dm[2] + dm[3]);
    (dot_s, dot_c, dot_m)
}

#[inline]
#[target_feature(enable = "avx2,fma")]
fn sym_eft_axpy_avx2_fma<const UNIT_ALPHA: bool>(
    alpha: f64,
    x_piv: f64,
    a_seg: &[f64],
    s_seg: &mut [f64],
    c_seg: &mut [f64],
    m_seg: &mut [f64],
) {
    let n = a_seg
        .len()
        .min(s_seg.len())
        .min(c_seg.len())
        .min(m_seg.len());
    let (ca, ra) = a_seg[..n].as_chunks::<4>();
    let (cs, rs) = s_seg[..n].as_chunks_mut::<4>();
    let (cc, rc) = c_seg[..n].as_chunks_mut::<4>();
    let (cm, rm) = m_seg[..n].as_chunks_mut::<4>();
    let mask = abs_mask_pd();
    let vxp = _mm256_set1_pd(x_piv);
    if UNIT_ALPHA {
        let sign_v = if alpha < 0.0 {
            _mm256_set1_pd(-0.0)
        } else {
            _mm256_setzero_pd()
        };
        for (((a4, s4), c4), m4) in ca.iter().zip(cs).zip(cc).zip(cm) {
            let va = _mm256_xor_pd(loadu_pd4(a4), sign_v);
            let (mut vs, mut vc, mut vm) = (loadu_pd4(s4), loadu_pd4(c4), loadu_pd4(m4));
            dot2_step_pd(&mut vs, &mut vc, &mut vm, va, vxp, mask);
            storeu_pd4(s4, vs);
            storeu_pd4(c4, vc);
            storeu_pd4(m4, vm);
        }
        for (((&ak_raw, sv), cv), mv) in ra.iter().zip(rs).zip(rc).zip(rm) {
            let ak = if alpha < 0.0 { -ak_raw } else { ak_raw };
            dot2_tail_step(sv, cv, mv, ak, x_piv);
        }
    } else {
        let alpha_v = _mm256_set1_pd(alpha);
        for (((a4, s4), c4), m4) in ca.iter().zip(cs).zip(cc).zip(cm) {
            let (mut vs, mut vc, mut vm) = (loadu_pd4(s4), loadu_pd4(c4), loadu_pd4(m4));
            dot2_scaled_step_pd::<false>(
                &mut vs,
                &mut vc,
                &mut vm,
                alpha_v,
                loadu_pd4(a4),
                vxp,
                mask,
            );
            storeu_pd4(s4, vs);
            storeu_pd4(c4, vc);
            storeu_pd4(m4, vm);
        }
        for (((&ak_raw, sv), cv), mv) in ra.iter().zip(rs).zip(rc).zip(rm) {
            dot2_scaled_tail_step::<false>(sv, cv, mv, alpha, ak_raw, x_piv);
        }
    }
}

#[inline]
#[target_feature(enable = "avx2,fma")]
fn sym_eft_dot_avx2_fma<const UNIT_ALPHA: bool>(
    alpha: f64,
    a_seg: &[f64],
    x_seg: &[f64],
) -> (f64, f64, f64) {
    let n = a_seg.len().min(x_seg.len());
    let (ca, ra) = a_seg[..n].as_chunks::<4>();
    let (cx, rx) = x_seg[..n].as_chunks::<4>();
    let mask = abs_mask_pd();
    let mut vds = _mm256_setzero_pd();
    let mut vdc = _mm256_setzero_pd();
    let mut vdm = _mm256_setzero_pd();
    if UNIT_ALPHA {
        let sign_v = if alpha < 0.0 {
            _mm256_set1_pd(-0.0)
        } else {
            _mm256_setzero_pd()
        };
        for (a4, x4) in ca.iter().zip(cx) {
            let va = _mm256_xor_pd(loadu_pd4(a4), sign_v);
            dot2_step_pd(&mut vds, &mut vdc, &mut vdm, va, loadu_pd4(x4), mask);
        }
    } else {
        let alpha_v = _mm256_set1_pd(alpha);
        for (a4, x4) in ca.iter().zip(cx) {
            dot2_scaled_step_pd::<false>(
                &mut vds,
                &mut vdc,
                &mut vdm,
                alpha_v,
                loadu_pd4(a4),
                loadu_pd4(x4),
                mask,
            );
        }
    }
    let (mut ds, mut dc, mut dm) = ([0.0_f64; 4], [0.0_f64; 4], [0.0_f64; 4]);
    storeu_pd4(&mut ds, vds);
    storeu_pd4(&mut dc, vdc);
    storeu_pd4(&mut dm, vdm);
    for (k, (&ak_raw, &xk)) in ra.iter().zip(rx).enumerate() {
        if UNIT_ALPHA {
            let ak = if alpha < 0.0 { -ak_raw } else { ak_raw };
            dot2_tail_step(&mut ds[k], &mut dc[k], &mut dm[k], ak, xk);
        } else {
            dot2_scaled_tail_step::<false>(&mut ds[k], &mut dc[k], &mut dm[k], alpha, ak_raw, xk);
        }
    }
    let l01 = merge_dot2_pair((ds[0], dc[0]), (ds[1], dc[1]));
    let l23 = merge_dot2_pair((ds[2], dc[2]), (ds[3], dc[3]));
    let (dot_s, dot_c) = merge_dot2_pair(l01, l23);
    (dot_s, dot_c, (dm[0] + dm[1]) + (dm[2] + dm[3]))
}

#[target_feature(enable = "avx2,fma")]
#[allow(
    clippy::too_many_arguments,
    reason = "Single-dispatch AVX2 windowed symmetric-lower EFT driver eliminates per-column and per-diagonal dispatch overhead."
)]
fn eval_sym_lower_window_eft_avx2_fma<const UNIT_ALPHA: bool, const ROW_MAJOR: bool>(
    data: &[f64],
    stride: usize,
    alpha: f64,
    x: &[f64],
    beta: f64,
    y_win: &[f64],
    b0: usize,
    s_win: &mut [f64],
    c_win: &mut [f64],
    m_win: &mut [f64],
) {
    let n = x.len();
    let br = s_win.len();
    let b1 = b0 + br;
    if !ROW_MAJOR {
        for j in 0..b0 {
            sym_eft_axpy_avx2_fma::<UNIT_ALPHA>(
                alpha,
                x[j],
                &data[j * stride + b0..j * stride + b1],
                s_win,
                c_win,
                m_win,
            );
        }
        for j in b0..b1 {
            let loc = j - b0;
            let xj = x[j];
            let a_jj = data[j * stride + j];
            if UNIT_ALPHA {
                let ak = if alpha < 0.0 { -a_jj } else { a_jj };
                dot2_tail_step(&mut s_win[loc], &mut c_win[loc], &mut m_win[loc], ak, xj);
            } else {
                dot2_scaled_tail_step::<false>(
                    &mut s_win[loc],
                    &mut c_win[loc],
                    &mut m_win[loc],
                    alpha,
                    a_jj,
                    xj,
                );
            }
            if j + 1 < b1 {
                let len_in = b1 - (j + 1);
                let (ds1, dc1, dm1) = sym_eft_segment_avx2_fma::<UNIT_ALPHA>(
                    alpha,
                    xj,
                    &data[j * stride + j + 1..j * stride + b1],
                    &x[j + 1..b1],
                    &mut s_win[loc + 1..loc + 1 + len_in],
                    &mut c_win[loc + 1..loc + 1 + len_in],
                    &mut m_win[loc + 1..loc + 1 + len_in],
                );
                let (ns, nc) = merge_dot2_pair((s_win[loc], c_win[loc]), (ds1, dc1));
                s_win[loc] = ns;
                c_win[loc] = nc;
                m_win[loc] += dm1;
            }
            if b1 < n {
                let (ds2, dc2, dm2) = sym_eft_dot_avx2_fma::<UNIT_ALPHA>(
                    alpha,
                    &data[j * stride + b1..j * stride + n],
                    &x[b1..n],
                );
                let (ns, nc) = merge_dot2_pair((s_win[loc], c_win[loc]), (ds2, dc2));
                s_win[loc] = ns;
                c_win[loc] = nc;
                m_win[loc] += dm2;
            }
        }
    } else {
        for i in b0..b1 {
            let loc = i - b0;
            let xi = x[i];
            let row = &data[i * stride..i * stride + i + 1];
            if b0 > 0 {
                let (ds0, dc0, dm0) =
                    sym_eft_dot_avx2_fma::<UNIT_ALPHA>(alpha, &row[..b0], &x[..b0]);
                let (ns, nc) = merge_dot2_pair((s_win[loc], c_win[loc]), (ds0, dc0));
                s_win[loc] = ns;
                c_win[loc] = nc;
                m_win[loc] += dm0;
            }
            if loc > 0 {
                let (ds1, dc1, dm1) = sym_eft_segment_avx2_fma::<UNIT_ALPHA>(
                    alpha,
                    xi,
                    &row[b0..i],
                    &x[b0..i],
                    &mut s_win[..loc],
                    &mut c_win[..loc],
                    &mut m_win[..loc],
                );
                let (ns, nc) = merge_dot2_pair((s_win[loc], c_win[loc]), (ds1, dc1));
                s_win[loc] = ns;
                c_win[loc] = nc;
                m_win[loc] += dm1;
            }
            if UNIT_ALPHA {
                let ak = if alpha < 0.0 { -row[i] } else { row[i] };
                dot2_tail_step(&mut s_win[loc], &mut c_win[loc], &mut m_win[loc], ak, xi);
            } else {
                dot2_scaled_tail_step::<false>(
                    &mut s_win[loc],
                    &mut c_win[loc],
                    &mut m_win[loc],
                    alpha,
                    row[i],
                    xi,
                );
            }
        }
        for i in b1..n {
            sym_eft_axpy_avx2_fma::<UNIT_ALPHA>(
                alpha,
                x[i],
                &data[i * stride + b0..i * stride + b1],
                s_win,
                c_win,
                m_win,
            );
        }
    }
    for r in 0..br {
        if beta != 0.0 {
            dot2_scaled_tail_step::<true>(
                &mut s_win[r],
                &mut c_win[r],
                &mut m_win[r],
                1.0,
                beta,
                y_win[r],
            );
        }
        s_win[r] += c_win[r];
    }
}

/// Single-dispatch AVX2+FMA windowed symmetric-lower EFT engine (`0`-ULP identical to scalar).
#[allow(
    clippy::too_many_arguments,
    reason = "Mirrors eval_sym_lower_window_eft to perform one AVX2 dispatch per window instead of per diagonal/column."
)]
pub(crate) fn try_eval_sym_lower_window_eft_avx2(
    a_sym: MatRef<'_, f64>,
    alpha: f64,
    x: &[f64],
    beta: f64,
    y_win: &[f64],
    b0: usize,
    s_win: &mut [f64],
    c_win: &mut [f64],
    m_win: &mut [f64],
) -> bool {
    if !has_avx2_fma() {
        return false;
    }
    let unit = alpha == 1.0 || alpha == -1.0;
    if let Some((data, cs)) = a_sym.try_strided_col_major() {
        if unit {
            // SAFETY: `has_avx2_fma()` verified `avx2` and `fma`; all slices are bounds-checked.
            unsafe {
                eval_sym_lower_window_eft_avx2_fma::<true, false>(
                    data, cs, alpha, x, beta, y_win, b0, s_win, c_win, m_win,
                );
            }
        } else {
            // SAFETY: `has_avx2_fma()` verified `avx2` and `fma`; all slices are bounds-checked.
            unsafe {
                eval_sym_lower_window_eft_avx2_fma::<false, false>(
                    data, cs, alpha, x, beta, y_win, b0, s_win, c_win, m_win,
                );
            }
        }
        return true;
    }
    if let Some((data, rs)) = a_sym.try_strided_row_major() {
        if unit {
            // SAFETY: `has_avx2_fma()` verified `avx2` and `fma`; all slices are bounds-checked.
            unsafe {
                eval_sym_lower_window_eft_avx2_fma::<true, true>(
                    data, rs, alpha, x, beta, y_win, b0, s_win, c_win, m_win,
                );
            }
        } else {
            // SAFETY: `has_avx2_fma()` verified `avx2` and `fma`; all slices are bounds-checked.
            unsafe {
                eval_sym_lower_window_eft_avx2_fma::<false, true>(
                    data, rs, alpha, x, beta, y_win, b0, s_win, c_win, m_win,
                );
            }
        }
        return true;
    }
    false
}

/// Vectorized `4 x 4` `transpose4` commit for mixed col-major / row-major `mat_add_into` & `mat_sub_into`.
#[target_feature(enable = "avx2,fma")]
fn commit_binary_mixed_colmajor_avx2<const SUB: bool>(
    dst: &mut MatMut<'_, f64>,
    a: MatRef<'_, f64>,
    b: MatRef<'_, f64>,
) -> bool {
    let (nrows, ncols) = dst.shape();
    let n4 = nrows / 4 * 4;
    let c4 = ncols / 4 * 4;

    match (
        a.try_strided_col_major(),
        a.try_strided_row_major(),
        b.try_strided_col_major(),
        b.try_strided_row_major(),
    ) {
        (Some((da, csa)), _, _, Some((db, rsb))) => {
            for j in (0..c4).step_by(4) {
                let Some(dcols) = dst.col_slices_4_mut(0, j, nrows) else {
                    return false;
                };
                for i in (0..n4).step_by(4) {
                    let rb = transpose4([
                        loadu_pd4(&db[i * rsb + j..i * rsb + j + 4].as_chunks::<4>().0[0]),
                        loadu_pd4(
                            &db[(i + 1) * rsb + j..(i + 1) * rsb + j + 4]
                                .as_chunks::<4>()
                                .0[0],
                        ),
                        loadu_pd4(
                            &db[(i + 2) * rsb + j..(i + 2) * rsb + j + 4]
                                .as_chunks::<4>()
                                .0[0],
                        ),
                        loadu_pd4(
                            &db[(i + 3) * rsb + j..(i + 3) * rsb + j + 4]
                                .as_chunks::<4>()
                                .0[0],
                        ),
                    ]);
                    for d in 0..4 {
                        let off = (j + d) * csa + i;
                        let va = loadu_pd4(&da[off..off + 4].as_chunks::<4>().0[0]);
                        let res = if SUB {
                            _mm256_sub_pd(va, rb[d])
                        } else {
                            _mm256_add_pd(va, rb[d])
                        };
                        storeu_pd4(&mut dcols[d][i..i + 4].as_chunks_mut::<4>().0[0], res);
                    }
                }
                for d in 0..4 {
                    for i in n4..nrows {
                        let va = da[(j + d) * csa + i];
                        let vb = db[i * rsb + j + d];
                        dcols[d][i] = if SUB { va - vb } else { va + vb };
                    }
                }
            }
            for j in c4..ncols {
                for i in 0..nrows {
                    let va = da[j * csa + i];
                    let vb = db[i * rsb + j];
                    dst[(i, j)] = if SUB { va - vb } else { va + vb };
                }
            }
            true
        }
        (_, Some((da, rsa)), Some((db, csb)), _) => {
            for j in (0..c4).step_by(4) {
                let Some(dcols) = dst.col_slices_4_mut(0, j, nrows) else {
                    return false;
                };
                for i in (0..n4).step_by(4) {
                    let ra = transpose4([
                        loadu_pd4(&da[i * rsa + j..i * rsa + j + 4].as_chunks::<4>().0[0]),
                        loadu_pd4(
                            &da[(i + 1) * rsa + j..(i + 1) * rsa + j + 4]
                                .as_chunks::<4>()
                                .0[0],
                        ),
                        loadu_pd4(
                            &da[(i + 2) * rsa + j..(i + 2) * rsa + j + 4]
                                .as_chunks::<4>()
                                .0[0],
                        ),
                        loadu_pd4(
                            &da[(i + 3) * rsa + j..(i + 3) * rsa + j + 4]
                                .as_chunks::<4>()
                                .0[0],
                        ),
                    ]);
                    for d in 0..4 {
                        let off = (j + d) * csb + i;
                        let vb = loadu_pd4(&db[off..off + 4].as_chunks::<4>().0[0]);
                        let res = if SUB {
                            _mm256_sub_pd(ra[d], vb)
                        } else {
                            _mm256_add_pd(ra[d], vb)
                        };
                        storeu_pd4(&mut dcols[d][i..i + 4].as_chunks_mut::<4>().0[0], res);
                    }
                }
                for d in 0..4 {
                    for i in n4..nrows {
                        let va = da[i * rsa + j + d];
                        let vb = db[(j + d) * csb + i];
                        dcols[d][i] = if SUB { va - vb } else { va + vb };
                    }
                }
            }
            for j in c4..ncols {
                for i in 0..nrows {
                    let va = da[i * rsa + j];
                    let vb = db[j * csb + i];
                    dst[(i, j)] = if SUB { va - vb } else { va + vb };
                }
            }
            true
        }
        (_, Some((da, rsa)), _, Some((db, rsb))) => {
            for j in (0..c4).step_by(4) {
                let Some(dcols) = dst.col_slices_4_mut(0, j, nrows) else {
                    return false;
                };
                for i in (0..n4).step_by(4) {
                    let mut rows = [_mm256_setzero_pd(); 4];
                    for r in 0..4 {
                        let va = loadu_pd4(
                            &da[(i + r) * rsa + j..(i + r) * rsa + j + 4]
                                .as_chunks::<4>()
                                .0[0],
                        );
                        let vb = loadu_pd4(
                            &db[(i + r) * rsb + j..(i + r) * rsb + j + 4]
                                .as_chunks::<4>()
                                .0[0],
                        );
                        rows[r] = if SUB {
                            _mm256_sub_pd(va, vb)
                        } else {
                            _mm256_add_pd(va, vb)
                        };
                    }
                    let cols = transpose4(rows);
                    for d in 0..4 {
                        storeu_pd4(&mut dcols[d][i..i + 4].as_chunks_mut::<4>().0[0], cols[d]);
                    }
                }
                for d in 0..4 {
                    for i in n4..nrows {
                        let va = da[i * rsa + j + d];
                        let vb = db[i * rsb + j + d];
                        dcols[d][i] = if SUB { va - vb } else { va + vb };
                    }
                }
            }
            for j in c4..ncols {
                for i in 0..nrows {
                    let va = da[i * rsa + j];
                    let vb = db[i * rsb + j];
                    dst[(i, j)] = if SUB { va - vb } else { va + vb };
                }
            }
            true
        }
        _ => false,
    }
}

pub(crate) fn try_commit_binary_mixed_avx2(
    dst: &mut MatMut<'_, f64>,
    a: MatRef<'_, f64>,
    b: MatRef<'_, f64>,
    sub: bool,
) -> bool {
    if dst.nrows() < 4 || dst.ncols() < 4 || !has_avx2_fma() {
        return false;
    }
    if dst.is_col_major() {
        return if sub {
            // SAFETY: `has_avx2_fma()` verified `avx2` and `fma`; views are bounds-checked.
            unsafe { commit_binary_mixed_colmajor_avx2::<true>(dst, a, b) }
        } else {
            // SAFETY: `has_avx2_fma()` verified `avx2` and `fma`; views are bounds-checked.
            unsafe { commit_binary_mixed_colmajor_avx2::<false>(dst, a, b) }
        };
    }
    if dst.is_row_major() {
        let mut dt = dst.reborrow_mut().transpose_mut();
        return if sub {
            // SAFETY: `has_avx2_fma()` verified `avx2` and `fma`; transposed views are bounds-checked.
            unsafe {
                commit_binary_mixed_colmajor_avx2::<true>(&mut dt, a.transpose(), b.transpose())
            }
        } else {
            // SAFETY: `has_avx2_fma()` verified `avx2` and `fma`; transposed views are bounds-checked.
            unsafe {
                commit_binary_mixed_colmajor_avx2::<false>(&mut dt, a.transpose(), b.transpose())
            }
        };
    }
    false
}

/// Vectorized `4 x 4` `transpose4` AVX2+FMA `Y <- alpha * X + Y` when `Y` is col-major and `X` is row-major.
#[target_feature(enable = "avx2,fma")]
fn axpy_row_to_col_avx2_fma(alpha: f64, dx: &[f64], rsx: usize, y: &mut MatMut<'_, f64>) -> bool {
    let (nrows, ncols) = y.shape();
    let n4 = nrows / 4 * 4;
    let c4 = ncols / 4 * 4;
    let alpha_v = _mm256_set1_pd(alpha);

    for j in (0..c4).step_by(4) {
        let Some(ycols) = y.col_slices_4_mut(0, j, nrows) else {
            return false;
        };
        for i in (0..n4).step_by(4) {
            let rx = transpose4([
                loadu_pd4(&dx[i * rsx + j..i * rsx + j + 4].as_chunks::<4>().0[0]),
                loadu_pd4(
                    &dx[(i + 1) * rsx + j..(i + 1) * rsx + j + 4]
                        .as_chunks::<4>()
                        .0[0],
                ),
                loadu_pd4(
                    &dx[(i + 2) * rsx + j..(i + 2) * rsx + j + 4]
                        .as_chunks::<4>()
                        .0[0],
                ),
                loadu_pd4(
                    &dx[(i + 3) * rsx + j..(i + 3) * rsx + j + 4]
                        .as_chunks::<4>()
                        .0[0],
                ),
            ]);
            for d in 0..4 {
                let yc = &mut ycols[d][i..i + 4].as_chunks_mut::<4>().0[0];
                let res = _mm256_fmadd_pd(alpha_v, rx[d], loadu_pd4(yc));
                storeu_pd4(yc, res);
            }
        }
        for d in 0..4 {
            for i in n4..nrows {
                ycols[d][i] = alpha.mul_add(dx[i * rsx + j + d], ycols[d][i]);
            }
        }
    }
    for j in c4..ncols {
        for i in 0..nrows {
            y[(i, j)] = alpha.mul_add(dx[i * rsx + j], y[(i, j)]);
        }
    }
    true
}

pub(crate) fn try_axpy_mixed_avx2(alpha: f64, x: MatRef<'_, f64>, y: &mut MatMut<'_, f64>) -> bool {
    if y.nrows() < 4 || y.ncols() < 4 || !has_avx2_fma() {
        return false;
    }
    if y.is_col_major()
        && let Some((dx, rsx)) = x.try_strided_row_major()
    {
        // SAFETY: `has_avx2_fma()` verified `avx2` and `fma`; `dx` and `y` are bounds-checked.
        return unsafe { axpy_row_to_col_avx2_fma(alpha, dx, rsx, y) };
    }
    if y.is_row_major()
        && let Some((dx, csx)) = x.try_strided_col_major()
    {
        let mut yt = y.reborrow_mut().transpose_mut();
        // SAFETY: `has_avx2_fma()` verified `avx2` and `fma`; transposed `y` is col-major and `x^T` is row-major.
        return unsafe { axpy_row_to_col_avx2_fma(alpha, dx, csx, &mut yt) };
    }
    false
}

#[inline]
#[target_feature(enable = "avx2,fma")]
fn two_sum_pd(a: __m256d, b: __m256d) -> (__m256d, __m256d) {
    let s = _mm256_add_pd(a, b);
    let v = _mm256_sub_pd(s, a);
    let e = _mm256_add_pd(_mm256_sub_pd(a, _mm256_sub_pd(s, v)), _mm256_sub_pd(b, v));
    (s, e)
}
#[inline]
#[target_feature(enable = "avx2,fma")]
fn dd_add_blk4(hi: &mut [f64; 4], lo: &mut [f64; 4], vx: __m256d) {
    let (s, e) = two_sum_pd(loadu_pd4(hi), vx);
    let (nh, nl) = two_sum_pd(s, _mm256_add_pd(loadu_pd4(lo), e));
    storeu_pd4(hi, nh);
    storeu_pd4(lo, nl);
}
#[target_feature(enable = "avx2,fma")]
fn dd_add_avx2(hi: &mut [f64], lo: &mut [f64], x: &[f64]) {
    let ((ch, rh), (cl, rl)) = (hi.as_chunks_mut::<4>(), lo.as_chunks_mut::<4>());
    let (cx, rx) = x.as_chunks::<4>();
    let n = ch.len().min(cl.len()).min(cx.len());
    for i in (0..(n & !1)).step_by(2) {
        dd_add_blk4(&mut ch[i], &mut cl[i], loadu_pd4(&cx[i]));
        dd_add_blk4(&mut ch[i + 1], &mut cl[i + 1], loadu_pd4(&cx[i + 1]));
    }
    if (n & 1) != 0 {
        dd_add_blk4(&mut ch[n - 1], &mut cl[n - 1], loadu_pd4(&cx[n - 1]));
    }
    for ((h, l), &xi) in rh.iter_mut().zip(rl).zip(rx) {
        let (s, e) = two_sum(*h, xi);
        (*h, *l) = two_sum(s, *l + e);
    }
}
#[target_feature(enable = "avx2,fma")]
fn dd_add_sq_avx2(s: (&mut [f64], &mut [f64]), q: (&mut [f64], &mut [f64]), x: &[f64]) {
    let ((ch, rh), (cl, rl)) = (s.0.as_chunks_mut::<4>(), s.1.as_chunks_mut::<4>());
    let ((cqh, rqh), (cql, rql)) = (q.0.as_chunks_mut::<4>(), q.1.as_chunks_mut::<4>());
    let (cx, rx) = x.as_chunks::<4>();
    for ((((h, l), qh), ql), xv) in ch.iter_mut().zip(cl).zip(cqh).zip(cql).zip(cx) {
        let vx = loadu_pd4(xv);
        dd_add_blk4(h, l, vx);
        let p = _mm256_mul_pd(vx, vx);
        let (qs, qe) = two_sum_pd(loadu_pd4(qh), p);
        let e2 = _mm256_add_pd(qe, _mm256_fmsub_pd(vx, vx, p));
        let (nqh, nql) = two_sum_pd(qs, _mm256_add_pd(e2, loadu_pd4(ql)));
        storeu_pd4(qh, nqh);
        storeu_pd4(ql, nql);
    }
    for ((((h, l), qh), ql), &xi) in rh.iter_mut().zip(rl).zip(rqh).zip(rql).zip(rx) {
        let (ts, te) = two_sum(*h, xi);
        (*h, *l) = two_sum(ts, *l + te);
        let p = xi * xi;
        let (qs, qe) = two_sum(*qh, p);
        (*qh, *ql) = two_sum(qs, (qe + xi.mul_add(xi, -p)) + *ql);
    }
}
#[inline]
pub(super) fn try_dd_add_avx2(
    s: (&mut [f64], &mut [f64]),
    sq: Option<(&mut [f64], &mut [f64])>,
    x: &[f64],
) -> bool {
    if x.len() < 4 || !has_avx2_fma() {
        return false;
    }
    if let Some(q) = sq {
        // SAFETY: `has_avx2_fma()` verified `avx2` and `fma`; slices are equal-length and bounds-checked.
        unsafe { dd_add_sq_avx2(s, q, x) };
    } else {
        // SAFETY: `has_avx2_fma()` verified `avx2` and `fma`; slices are equal-length and bounds-checked.
        unsafe { dd_add_avx2(s.0, s.1, x) };
    }
    true
}

#[cfg(test)]
mod tests {
    use linearspan_core::Mat;

    use super::{
        sym_eft_segment_avx2_fma, try_commit_binary_mixed_avx2, try_dot2_4way_avx2,
        try_dot2_weighted_4way_avx2,
    };
    use crate::simd::x86_avx2::has_avx2_fma;

    #[test]
    fn dot2_avx2_matches_scalar_reference_to_zero_ulp_across_tails_and_cancellation() {
        if !has_avx2_fma() {
            return;
        }
        for len in [1_usize, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 33, 65] {
            let mut a: Vec<f64> = (0..len)
                .map(|i| ((i * 13 + 3) as f64 * 0.37).sin() * 100.0)
                .collect();
            let b: Vec<f64> = (0..len)
                .map(|i| ((i * 7 + 5) as f64 * 0.53).cos() * 10.0)
                .collect();
            let w: Vec<f64> = (0..len)
                .map(|i| ((i * 11 + 1) as f64 * 0.29).sin() * 2.0)
                .collect();
            if len >= 9 {
                a[0] = 1e20;
                a[4] = 1.0;
                a[8] = -1e20;
            }

            let (got_tot, got_mag) = try_dot2_4way_avx2(&a, &b).unwrap();
            // Compare against exact 4-lane scalar `dot2_step` + `merge_dot2_pair`.
            let mut s = [0.0_f64; 4];
            let mut c = [0.0_f64; 4];
            let mut m = [0.0_f64; 4];
            for (idx, (&xv, &yv)) in a.iter().zip(b.iter()).enumerate() {
                let k = idx & 3;
                let p = xv * yv;
                let ep = xv.mul_add(yv, -p);
                let t = s[k] + p;
                let v = t - s[k];
                let es = (s[k] - (t - v)) + (p - v);
                s[k] = t;
                c[k] += ep + es;
                m[k] += p.abs();
            }
            let l01 = super::merge_dot2_pair((s[0], c[0]), (s[1], c[1]));
            let l23 = super::merge_dot2_pair((s[2], c[2]), (s[3], c[3]));
            let (sum, comp) = super::merge_dot2_pair(l01, l23);
            let want_tot = sum + comp;
            let want_mag = (m[0] + m[1]) + (m[2] + m[3]);

            assert_eq!(got_tot.to_bits(), want_tot.to_bits(), "len={len}");
            assert_eq!(got_mag.to_bits(), want_mag.to_bits(), "len={len}");

            let (wt, wm, word) = try_dot2_weighted_4way_avx2(&a, &b, &w).unwrap();
            assert!(wt.is_finite() && wm.is_finite() && word, "len={len}");
        }
    }

    #[test]
    fn mixed_layout_binary_commit_handles_col_and_row_major() {
        if !has_avx2_fma() {
            return;
        }
        let a_cm = Mat::from_fn(9, 7, |i, j| (i * 7 + j) as f64);
        let b_rm = Mat::from_fn_row_major(9, 7, |i, j| 100.0 + (i * 3 + j) as f64);
        let mut dst = Mat::zeros(9, 7);
        assert!(try_commit_binary_mixed_avx2(
            &mut dst.as_mut(),
            a_cm.as_ref(),
            b_rm.as_ref(),
            false
        ));
        for j in 0..7 {
            for i in 0..9 {
                assert_eq!(dst[(i, j)], a_cm[(i, j)] + b_rm[(i, j)]);
            }
        }
    }

    #[test]
    fn sym_eft_segment_avx2_matches_scalar_to_zero_ulp_across_tails_and_alphas() {
        if !has_avx2_fma() {
            return;
        }
        for alpha in [1.0, -1.0, 0.3, -2.75] {
            let x_piv = -1.375_f64;
            for len in [0_usize, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 33, 65] {
                let mut a: Vec<f64> = (0..len)
                    .map(|i| ((i * 17 + 5) as f64 * 0.41).sin() * 50.0)
                    .collect();
                let x: Vec<f64> = (0..len)
                    .map(|i| ((i * 11 + 3) as f64 * 0.29).cos() * 12.0)
                    .collect();
                if len >= 9 {
                    a[0] = 1e20;
                    a[4] = -0.0;
                    a[8] = -1e20;
                }
                let s_init: Vec<f64> = (0..len).map(|i| (i as f64) * 0.5 - 3.0).collect();
                let c_init: Vec<f64> = (0..len).map(|i| (i as f64) * 1e-16).collect();
                let m_init: Vec<f64> = (0..len).map(|i| (i as f64) * 2.0).collect();

                let (mut s_avx, mut c_avx, mut m_avx) =
                    (s_init.clone(), c_init.clone(), m_init.clone());
                let (ds_a, dc_a, dm_a) = if alpha == 1.0 || alpha == -1.0 {
                    // SAFETY: `has_avx2_fma()` verified above; slices are bounds-checked.
                    unsafe {
                        sym_eft_segment_avx2_fma::<true>(
                            alpha, x_piv, &a, &x, &mut s_avx, &mut c_avx, &mut m_avx,
                        )
                    }
                } else {
                    // SAFETY: `has_avx2_fma()` verified above; slices are bounds-checked.
                    unsafe {
                        sym_eft_segment_avx2_fma::<false>(
                            alpha, x_piv, &a, &x, &mut s_avx, &mut c_avx, &mut m_avx,
                        )
                    }
                };

                let (mut s_ref, mut c_ref, mut m_ref) = (s_init, c_init, m_init);
                let (mut ds, mut dc, mut dm) = ([0.0_f64; 4], [0.0_f64; 4], [0.0_f64; 4]);
                let unit = alpha == 1.0 || alpha == -1.0;
                for idx in 0..len {
                    let lane = idx & 3;
                    if unit {
                        let ak = if alpha < 0.0 { -a[idx] } else { a[idx] };
                        for (sv, cv, mv, yv) in [
                            (&mut ds[lane], &mut dc[lane], &mut dm[lane], x[idx]),
                            (&mut s_ref[idx], &mut c_ref[idx], &mut m_ref[idx], x_piv),
                        ] {
                            let p = ak * yv;
                            let ep = ak.mul_add(yv, -p);
                            let t = *sv + p;
                            let v = t - *sv;
                            let es = (*sv - (t - v)) + (p - v);
                            *sv = t;
                            *cv += ep + es;
                            *mv += p.abs();
                        }
                    } else {
                        for (sv, cv, mv, yv) in [
                            (&mut ds[lane], &mut dc[lane], &mut dm[lane], x[idx]),
                            (&mut s_ref[idx], &mut c_ref[idx], &mut m_ref[idx], x_piv),
                        ] {
                            let p = a[idx] * yv;
                            let ep = a[idx].mul_add(yv, -p);
                            let q = alpha * p;
                            let ql = alpha.mul_add(p, -q);
                            let eq = alpha.mul_add(ep, ql);
                            let t = *sv + q;
                            let v = t - *sv;
                            let es = (*sv - (t - v)) + (q - v);
                            *sv = t;
                            *cv += eq + es;
                            *mv += q.abs();
                        }
                    }
                }
                let l01 = super::merge_dot2_pair((ds[0], dc[0]), (ds[1], dc[1]));
                let l23 = super::merge_dot2_pair((ds[2], dc[2]), (ds[3], dc[3]));
                let (ds_r, dc_r) = super::merge_dot2_pair(l01, l23);
                let dm_r = (dm[0] + dm[1]) + (dm[2] + dm[3]);

                assert_eq!(ds_a.to_bits(), ds_r.to_bits(), "alpha={alpha}, len={len}");
                assert_eq!(dc_a.to_bits(), dc_r.to_bits(), "alpha={alpha}, len={len}");
                assert_eq!(dm_a.to_bits(), dm_r.to_bits(), "alpha={alpha}, len={len}");
                for idx in 0..len {
                    assert_eq!(s_avx[idx].to_bits(), s_ref[idx].to_bits());
                    assert_eq!(c_avx[idx].to_bits(), c_ref[idx].to_bits());
                    assert_eq!(m_avx[idx].to_bits(), m_ref[idx].to_bits());
                }
            }
        }
    }

    #[test]
    fn dot2_strided_avx2_matches_scalar_lanes_for_aligned_and_odd_inner_lengths() {
        if !has_avx2_fma() {
            return;
        }
        for &(outer, inner, sa, sb) in &[(4_usize, 8_usize, 11_usize, 13_usize), (5, 7, 10, 9)] {
            let mut da = vec![f64::NAN; outer * sa];
            let mut db = vec![f64::INFINITY; outer * sb];
            let mut s = [0.0_f64; 4];
            let mut c = [0.0_f64; 4];
            let mut m = [0.0_f64; 4];
            let mut tail_lane = 0_usize;
            for o in 0..outer {
                for i in 0..inner {
                    let x = ((o * 13 + i * 7 + 1) as f64) * 0.125 - 2.0;
                    let y = 1.25 - ((o * 5 + i * 11 + 3) as f64) * 0.0625;
                    da[o * sa + i] = x;
                    db[o * sb + i] = y;
                }
                let (ca, ra) = da[o * sa..o * sa + inner].as_chunks::<4>();
                let (cb, rb) = db[o * sb..o * sb + inner].as_chunks::<4>();
                for (xa, xb) in ca.iter().zip(cb) {
                    for k in 0..4 {
                        let p = xa[k] * xb[k];
                        let ep = xa[k].mul_add(xb[k], -p);
                        let t = s[k] + p;
                        let v = t - s[k];
                        let es = (s[k] - (t - v)) + (p - v);
                        s[k] = t;
                        c[k] += ep + es;
                        m[k] += p.abs();
                    }
                }
                for (&x, &y) in ra.iter().zip(rb) {
                    let lane = tail_lane;
                    tail_lane = (lane + 1) & 3;
                    let p = x * y;
                    let ep = x.mul_add(y, -p);
                    let t = s[lane] + p;
                    let v = t - s[lane];
                    let es = (s[lane] - (t - v)) + (p - v);
                    s[lane] = t;
                    c[lane] += ep + es;
                    m[lane] += p.abs();
                }
            }
            let l01 = super::merge_dot2_pair((s[0], c[0]), (s[1], c[1]));
            let l23 = super::merge_dot2_pair((s[2], c[2]), (s[3], c[3]));
            let (ws, wc) = super::merge_dot2_pair(l01, l23);
            let wm = (m[0] + m[1]) + (m[2] + m[3]);

            let ((gs, gc), gm) =
                super::try_dot2_strided_avx2(&da, sa, &db, sb, outer, inner).unwrap();
            assert_eq!(gs.to_bits(), ws.to_bits(), "outer={outer} inner={inner}");
            assert_eq!(gc.to_bits(), wc.to_bits(), "outer={outer} inner={inner}");
            assert_eq!(gm.to_bits(), wm.to_bits(), "outer={outer} inner={inner}");
        }
    }

    #[test]
    fn dd_add_lanes_avx2_matches_scalar_zero_ulp() {
        if !has_avx2_fma() {
            return;
        }
        for len in [4_usize, 5, 7, 8, 9, 15, 16, 17, 33] {
            let x: Vec<f64> = (0..len)
                .map(|i| match i % 5 {
                    0 => -0.0,
                    1 => f64::from_bits(1),
                    2 => 1e16,
                    _ => (i as f64) * 0.375 - 4.25,
                })
                .collect();
            let mut g_hi: Vec<f64> = (0..len).map(|i| (i as f64) * 1.25 - 2.0).collect();
            let mut g_lo: Vec<f64> = (0..len).map(|i| (i as f64) * 1e-16).collect();
            let mut g_qh: Vec<f64> = (0..len).map(|i| (i as f64) * 2.0).collect();
            let mut g_ql: Vec<f64> = (0..len).map(|i| -(i as f64) * 1e-17).collect();
            let (mut r_hi, mut r_lo, mut r_qh, mut r_ql) =
                (g_hi.clone(), g_lo.clone(), g_qh.clone(), g_ql.clone());

            assert!(super::try_dd_add_avx2((&mut g_hi, &mut g_lo), None, &x));
            for i in 0..len {
                let (s, e) = linearspan_core::two_sum(r_hi[i], x[i]);
                (r_hi[i], r_lo[i]) = linearspan_core::two_sum(s, r_lo[i] + e);
                assert_eq!(g_hi[i].to_bits(), r_hi[i].to_bits());
                assert_eq!(g_lo[i].to_bits(), r_lo[i].to_bits());
            }

            let (mut r_hi2, mut r_lo2) = (g_hi.clone(), g_lo.clone());
            assert!(super::try_dd_add_avx2(
                (&mut g_hi, &mut g_lo),
                Some((&mut g_qh, &mut g_ql)),
                &x
            ));
            for i in 0..len {
                let (s, e) = linearspan_core::two_sum(r_hi2[i], x[i]);
                (r_hi2[i], r_lo2[i]) = linearspan_core::two_sum(s, r_lo2[i] + e);
                let p = x[i] * x[i];
                let (qs, qe) = linearspan_core::two_sum(r_qh[i], p);
                (r_qh[i], r_ql[i]) =
                    linearspan_core::two_sum(qs, (qe + x[i].mul_add(x[i], -p)) + r_ql[i]);
                assert_eq!(g_hi[i].to_bits(), r_hi2[i].to_bits());
                assert_eq!(g_lo[i].to_bits(), r_lo2[i].to_bits());
                assert_eq!(g_qh[i].to_bits(), r_qh[i].to_bits());
                assert_eq!(g_ql[i].to_bits(), r_ql[i].to_bits());
            }
        }
    }
}
