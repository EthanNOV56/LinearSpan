//! Quarantined `aarch64` NEON (`ASIMD`) multi-lane double-double error-free transformation (EFT)
//! accumulators (`dd_add_lanes_in_place` and `dd_add_sq_lanes_in_place`).
//!
//! Every kernel maintains exact `0`-ULP bitwise parity with its paired pure-safe scalar, AVX2+FMA,
//! and AVX-512 implementations across arbitrary alignments, tail lengths, subnormals, and signed
//! zeros, using strictly in-bounds `as_chunks` array loads/stores for Miri strict-provenance
//! safety.

#![allow(
    unsafe_code,
    reason = "Quarantined runtime-checked aarch64 NEON multi-lane EFT kernels on bounds-checked slices."
)]

use core::arch::aarch64::{float64x2_t, vaddq_f64, vfmaq_f64, vmulq_f64, vnegq_f64, vsubq_f64};

use linearspan_core::two_sum;

use super::aarch64_neon::{has_neon, loadu_f64x2, storeu_f64x2};

#[inline]
#[target_feature(enable = "neon")]
fn two_sum_f64x2(a: float64x2_t, b: float64x2_t) -> (float64x2_t, float64x2_t) {
    let s = vaddq_f64(a, b);
    let v = vsubq_f64(s, a);
    let e = vaddq_f64(vsubq_f64(a, vsubq_f64(s, v)), vsubq_f64(b, v));
    (s, e)
}

#[inline]
#[target_feature(enable = "neon")]
fn dd_add_block2(hi: &mut [f64; 2], lo: &mut [f64; 2], x: &[f64; 2]) {
    let (s, e) = two_sum_f64x2(loadu_f64x2(hi), loadu_f64x2(x));
    let (nh, nl) = two_sum_f64x2(s, vaddq_f64(loadu_f64x2(lo), e));
    storeu_f64x2(hi, nh);
    storeu_f64x2(lo, nl);
}

#[inline]
#[target_feature(enable = "neon")]
fn dd_add_sq_block2(
    hi: &mut [f64; 2],
    lo: &mut [f64; 2],
    qhi: &mut [f64; 2],
    qlo: &mut [f64; 2],
    x: &[f64; 2],
) {
    let vx = loadu_f64x2(x);
    let (s, e) = two_sum_f64x2(loadu_f64x2(hi), vx);
    let (nh, nl) = two_sum_f64x2(s, vaddq_f64(loadu_f64x2(lo), e));
    storeu_f64x2(hi, nh);
    storeu_f64x2(lo, nl);

    // Note: `vfmsq_f64(a, b, c)` computes `a - b * c` (negated error!). Use
    // `vfmaq_f64(vnegq_f64(p_hi), vx, vx)` = `(-p_hi) + vx * vx` for exact `fmsub` parity.
    let p_hi = vmulq_f64(vx, vx);
    let p_lo = vfmaq_f64(vnegq_f64(p_hi), vx, vx);
    let (qs, qe) = two_sum_f64x2(loadu_f64x2(qhi), p_hi);
    let lo_term = vaddq_f64(vaddq_f64(qe, p_lo), loadu_f64x2(qlo));
    let (nqh, nql) = two_sum_f64x2(qs, lo_term);
    storeu_f64x2(qhi, nqh);
    storeu_f64x2(qlo, nql);
}

#[cfg_attr(target_feature = "neon", inline)]
#[target_feature(enable = "neon")]
fn dd_add_lanes_neon_impl(sum_hi: &mut [f64], sum_lo: &mut [f64], x: &[f64]) {
    let (ch4, rh4) = sum_hi.as_chunks_mut::<4>();
    let (cl4, rl4) = sum_lo.as_chunks_mut::<4>();
    let (cx4, rx4) = x.as_chunks::<4>();
    for ((h4, l4), x4) in ch4.iter_mut().zip(cl4.iter_mut()).zip(cx4.iter()) {
        let ([h0, h1], _) = h4.as_chunks_mut::<2>() else {
            continue;
        };
        let ([l0, l1], _) = l4.as_chunks_mut::<2>() else {
            continue;
        };
        let ([x0, x1], _) = x4.as_chunks::<2>() else {
            continue;
        };
        dd_add_block2(h0, l0, x0);
        dd_add_block2(h1, l1, x1);
    }
    let (ch2, rh) = rh4.as_chunks_mut::<2>();
    let (cl2, rl) = rl4.as_chunks_mut::<2>();
    let (cx2, rx) = rx4.as_chunks::<2>();
    for ((h2, l2), x2) in ch2.iter_mut().zip(cl2.iter_mut()).zip(cx2.iter()) {
        dd_add_block2(h2, l2, x2);
    }
    for ((hi, lo), &xi) in rh.iter_mut().zip(rl.iter_mut()).zip(rx.iter()) {
        let (s, e) = two_sum(*hi, xi);
        (*hi, *lo) = two_sum(s, *lo + e);
    }
}

#[cfg_attr(target_feature = "neon", inline)]
#[target_feature(enable = "neon")]
fn dd_add_sq_lanes_neon_impl(
    sum_hi: &mut [f64],
    sum_lo: &mut [f64],
    sq_hi: &mut [f64],
    sq_lo: &mut [f64],
    x: &[f64],
) {
    let (ch4, rh4) = sum_hi.as_chunks_mut::<4>();
    let (cl4, rl4) = sum_lo.as_chunks_mut::<4>();
    let (cqh4, rqh4) = sq_hi.as_chunks_mut::<4>();
    let (cql4, rql4) = sq_lo.as_chunks_mut::<4>();
    let (cx4, rx4) = x.as_chunks::<4>();
    for ((((h4, l4), qh4), ql4), x4) in ch4
        .iter_mut()
        .zip(cl4.iter_mut())
        .zip(cqh4.iter_mut())
        .zip(cql4.iter_mut())
        .zip(cx4.iter())
    {
        let ([h0, h1], _) = h4.as_chunks_mut::<2>() else {
            continue;
        };
        let ([l0, l1], _) = l4.as_chunks_mut::<2>() else {
            continue;
        };
        let ([qh0, qh1], _) = qh4.as_chunks_mut::<2>() else {
            continue;
        };
        let ([ql0, ql1], _) = ql4.as_chunks_mut::<2>() else {
            continue;
        };
        let ([x0, x1], _) = x4.as_chunks::<2>() else {
            continue;
        };
        dd_add_sq_block2(h0, l0, qh0, ql0, x0);
        dd_add_sq_block2(h1, l1, qh1, ql1, x1);
    }
    let (ch2, rh) = rh4.as_chunks_mut::<2>();
    let (cl2, rl) = rl4.as_chunks_mut::<2>();
    let (cqh2, rqh) = rqh4.as_chunks_mut::<2>();
    let (cql2, rql) = rql4.as_chunks_mut::<2>();
    let (cx2, rx) = rx4.as_chunks::<2>();
    for ((((h2, l2), qh2), ql2), x2) in ch2
        .iter_mut()
        .zip(cl2.iter_mut())
        .zip(cqh2.iter_mut())
        .zip(cql2.iter_mut())
        .zip(cx2.iter())
    {
        dd_add_sq_block2(h2, l2, qh2, ql2, x2);
    }
    for ((((hi, lo), qhi), qlo), &xi) in rh
        .iter_mut()
        .zip(rl.iter_mut())
        .zip(rqh.iter_mut())
        .zip(rql.iter_mut())
        .zip(rx.iter())
    {
        let (s, e) = two_sum(*hi, xi);
        (*hi, *lo) = two_sum(s, *lo + e);
        let p_hi = xi * xi;
        let p_lo = xi.mul_add(xi, -p_hi);
        let (qs, qe) = two_sum(*qhi, p_hi);
        (*qhi, *qlo) = two_sum(qs, (qe + p_lo) + *qlo);
    }
}

#[inline]
pub(crate) fn try_dd_add_lanes_neon(sum_hi: &mut [f64], sum_lo: &mut [f64], x: &[f64]) -> bool {
    let n = x.len().min(sum_hi.len()).min(sum_lo.len());
    if n < 2 || !has_neon() {
        return false;
    }
    // SAFETY: `has_neon()` verified NEON support; slices are equal-length and bounds-checked.
    unsafe { dd_add_lanes_neon_impl(&mut sum_hi[..n], &mut sum_lo[..n], &x[..n]) };
    true
}

#[inline]
pub(crate) fn try_dd_add_sq_lanes_neon(
    sum_hi: &mut [f64],
    sum_lo: &mut [f64],
    sq_hi: &mut [f64],
    sq_lo: &mut [f64],
    x: &[f64],
) -> bool {
    let n = x
        .len()
        .min(sum_hi.len())
        .min(sum_lo.len())
        .min(sq_hi.len())
        .min(sq_lo.len());
    if n < 2 || !has_neon() {
        return false;
    }
    // SAFETY: `has_neon()` verified NEON support; slices are equal-length and bounds-checked.
    unsafe {
        dd_add_sq_lanes_neon_impl(
            &mut sum_hi[..n],
            &mut sum_lo[..n],
            &mut sq_hi[..n],
            &mut sq_lo[..n],
            &x[..n],
        );
    }
    true
}

#[cfg(test)]
mod tests {
    use linearspan_core::two_sum;

    use super::{has_neon, try_dd_add_lanes_neon, try_dd_add_sq_lanes_neon};

    #[test]
    fn neon_dd_add_and_sq_lanes_match_scalar_zero_ulp() {
        if !has_neon() {
            return;
        }
        for n in [2_usize, 3, 4, 5, 7, 8, 9, 17, 33] {
            let x: Vec<f64> = (0..n)
                .map(|i| match i % 5 {
                    0 => -0.0,
                    1 => f64::from_bits(1),
                    2 => 1e16,
                    _ => (i as f64) * 0.375 - 4.25,
                })
                .collect();
            let mut g_hi: Vec<f64> = (0..n).map(|i| (i as f64) * 1.25 - 3.0).collect();
            let mut g_lo: Vec<f64> = (0..n).map(|i| (i as f64) * 1e-16).collect();
            let mut g_qhi: Vec<f64> = (0..n).map(|i| (i as f64) * 2.0).collect();
            let mut g_qlo: Vec<f64> = (0..n).map(|i| -(i as f64) * 1e-17).collect();

            let (mut r_hi, mut r_lo, mut r_qhi, mut r_qlo) =
                (g_hi.clone(), g_lo.clone(), g_qhi.clone(), g_qlo.clone());
            assert!(try_dd_add_lanes_neon(&mut g_hi, &mut g_lo, &x));
            for i in 0..n {
                let (s, e) = two_sum(r_hi[i], x[i]);
                (r_hi[i], r_lo[i]) = two_sum(s, r_lo[i] + e);
                assert_eq!(g_hi[i].to_bits(), r_hi[i].to_bits());
                assert_eq!(g_lo[i].to_bits(), r_lo[i].to_bits());
            }

            let (mut r_hi2, mut r_lo2) = (g_hi.clone(), g_lo.clone());
            assert!(try_dd_add_sq_lanes_neon(
                &mut g_hi, &mut g_lo, &mut g_qhi, &mut g_qlo, &x
            ));
            for i in 0..n {
                let (s, e) = two_sum(r_hi2[i], x[i]);
                (r_hi2[i], r_lo2[i]) = two_sum(s, r_lo2[i] + e);
                let p_hi = x[i] * x[i];
                let p_lo = x[i].mul_add(x[i], -p_hi);
                let (qs, qe) = two_sum(r_qhi[i], p_hi);
                (r_qhi[i], r_qlo[i]) = two_sum(qs, (qe + p_lo) + r_qlo[i]);
                assert_eq!(g_hi[i].to_bits(), r_hi2[i].to_bits());
                assert_eq!(g_lo[i].to_bits(), r_lo2[i].to_bits());
                assert_eq!(g_qhi[i].to_bits(), r_qhi[i].to_bits());
                assert_eq!(g_qlo[i].to_bits(), r_qlo[i].to_bits());
            }
        }
    }
}
