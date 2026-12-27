//! Quarantined `x86_64` AVX-512 (`avx512f + avx512dq + avx512vl + fma`) multi-lane double-double
//! error-free transformation (EFT) accumulators (`dd_add_lanes_in_place` and
//! `dd_add_sq_lanes_in_place`) and bit-preserving `RowMajor <-> STb` full-tile pack/unpack kernels
//! (`B in {8, 16}`).
//!
//! Every kernel maintains exact `0`-ULP bitwise parity with its paired pure-safe scalar and AVX2
//! reference implementations across arbitrary alignments, tail lengths, subnormals, signed zeros,
//! and quiet/signaling `NaN` payloads, using strictly in-bounds `as_chunks` array loads/stores
//! for Miri strict-provenance safety.

#![allow(
    unsafe_code,
    reason = "Quarantined runtime-checked x86_64 AVX-512 multi-lane EFT and bit-preserving STb tile pack/unpack kernels on bounds-checked slices."
)]

use std::arch::x86_64::{
    __m512d, __m512i, _mm512_add_pd, _mm512_fmsub_pd, _mm512_loadu_si512, _mm512_mul_pd,
    _mm512_storeu_si512, _mm512_sub_pd,
};

use linearspan_core::two_sum;

use super::x86_avx512_blas12::{ZMM_BLAS1_F64_MIN, has_avx512, loadu_pd8, storeu_pd8};

#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,fma")]
fn two_sum_pd8(a: __m512d, b: __m512d) -> (__m512d, __m512d) {
    let s = _mm512_add_pd(a, b);
    let v = _mm512_sub_pd(s, a);
    let e = _mm512_add_pd(_mm512_sub_pd(a, _mm512_sub_pd(s, v)), _mm512_sub_pd(b, v));
    (s, e)
}

#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,fma")]
fn dd_add_block8(hi: &mut [f64; 8], lo: &mut [f64; 8], x: &[f64; 8]) {
    let (s, e) = two_sum_pd8(loadu_pd8(hi), loadu_pd8(x));
    let (nh, nl) = two_sum_pd8(s, _mm512_add_pd(loadu_pd8(lo), e));
    storeu_pd8(hi, nh);
    storeu_pd8(lo, nl);
}

#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,fma")]
fn dd_add_sq_block8(
    hi: &mut [f64; 8],
    lo: &mut [f64; 8],
    qhi: &mut [f64; 8],
    qlo: &mut [f64; 8],
    x: &[f64; 8],
) {
    let vx = loadu_pd8(x);
    let (s, e) = two_sum_pd8(loadu_pd8(hi), vx);
    let (nh, nl) = two_sum_pd8(s, _mm512_add_pd(loadu_pd8(lo), e));
    storeu_pd8(hi, nh);
    storeu_pd8(lo, nl);

    let p_hi = _mm512_mul_pd(vx, vx);
    let p_lo = _mm512_fmsub_pd(vx, vx, p_hi);
    let (qs, qe) = two_sum_pd8(loadu_pd8(qhi), p_hi);
    let lo_term = _mm512_add_pd(_mm512_add_pd(qe, p_lo), loadu_pd8(qlo));
    let (nqh, nql) = two_sum_pd8(qs, lo_term);
    storeu_pd8(qhi, nqh);
    storeu_pd8(qlo, nql);
}

#[cfg_attr(
    all(
        target_feature = "avx512f",
        target_feature = "avx512dq",
        target_feature = "avx512vl",
        target_feature = "fma"
    ),
    inline
)]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,fma")]
fn dd_add_lanes_avx512_fma(sum_hi: &mut [f64], sum_lo: &mut [f64], x: &[f64]) {
    let (ch16, rh16) = sum_hi.as_chunks_mut::<16>();
    let (cl16, rl16) = sum_lo.as_chunks_mut::<16>();
    let (cx16, rx16) = x.as_chunks::<16>();
    for ((h16, l16), x16) in ch16.iter_mut().zip(cl16.iter_mut()).zip(cx16.iter()) {
        let ([h0, h1], _) = h16.as_chunks_mut::<8>() else {
            continue;
        };
        let ([l0, l1], _) = l16.as_chunks_mut::<8>() else {
            continue;
        };
        let ([x0, x1], _) = x16.as_chunks::<8>() else {
            continue;
        };
        dd_add_block8(h0, l0, x0);
        dd_add_block8(h1, l1, x1);
    }
    let (ch8, rh) = rh16.as_chunks_mut::<8>();
    let (cl8, rl) = rl16.as_chunks_mut::<8>();
    let (cx8, rx) = rx16.as_chunks::<8>();
    for ((h8, l8), x8) in ch8.iter_mut().zip(cl8.iter_mut()).zip(cx8.iter()) {
        dd_add_block8(h8, l8, x8);
    }
    for ((hi, lo), &xi) in rh.iter_mut().zip(rl.iter_mut()).zip(rx.iter()) {
        let (s, e) = two_sum(*hi, xi);
        (*hi, *lo) = two_sum(s, *lo + e);
    }
}

#[cfg_attr(
    all(
        target_feature = "avx512f",
        target_feature = "avx512dq",
        target_feature = "avx512vl",
        target_feature = "fma"
    ),
    inline
)]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,fma")]
fn dd_add_sq_lanes_avx512_fma(
    sum_hi: &mut [f64],
    sum_lo: &mut [f64],
    sq_hi: &mut [f64],
    sq_lo: &mut [f64],
    x: &[f64],
) {
    let (ch16, rh16) = sum_hi.as_chunks_mut::<16>();
    let (cl16, rl16) = sum_lo.as_chunks_mut::<16>();
    let (cqh16, rqh16) = sq_hi.as_chunks_mut::<16>();
    let (cql16, rql16) = sq_lo.as_chunks_mut::<16>();
    let (cx16, rx16) = x.as_chunks::<16>();
    for ((((h16, l16), qh16), ql16), x16) in ch16
        .iter_mut()
        .zip(cl16.iter_mut())
        .zip(cqh16.iter_mut())
        .zip(cql16.iter_mut())
        .zip(cx16.iter())
    {
        let ([h0, h1], _) = h16.as_chunks_mut::<8>() else {
            continue;
        };
        let ([l0, l1], _) = l16.as_chunks_mut::<8>() else {
            continue;
        };
        let ([qh0, qh1], _) = qh16.as_chunks_mut::<8>() else {
            continue;
        };
        let ([ql0, ql1], _) = ql16.as_chunks_mut::<8>() else {
            continue;
        };
        let ([x0, x1], _) = x16.as_chunks::<8>() else {
            continue;
        };
        dd_add_sq_block8(h0, l0, qh0, ql0, x0);
        dd_add_sq_block8(h1, l1, qh1, ql1, x1);
    }
    let (ch8, rh) = rh16.as_chunks_mut::<8>();
    let (cl8, rl) = rl16.as_chunks_mut::<8>();
    let (cqh8, rqh) = rqh16.as_chunks_mut::<8>();
    let (cql8, rql) = rql16.as_chunks_mut::<8>();
    let (cx8, rx) = rx16.as_chunks::<8>();
    for ((((h8, l8), qh8), ql8), x8) in ch8
        .iter_mut()
        .zip(cl8.iter_mut())
        .zip(cqh8.iter_mut())
        .zip(cql8.iter_mut())
        .zip(cx8.iter())
    {
        dd_add_sq_block8(h8, l8, qh8, ql8, x8);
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
pub(super) fn try_dd_add_lanes_avx512(sum_hi: &mut [f64], sum_lo: &mut [f64], x: &[f64]) -> bool {
    let n = x.len().min(sum_hi.len()).min(sum_lo.len());
    if n < ZMM_BLAS1_F64_MIN || !has_avx512() {
        return false;
    }
    // SAFETY: `has_avx512()` verified `avx512f,avx512dq,avx512vl,fma`; slices are equal-length and bounds-checked.
    unsafe { dd_add_lanes_avx512_fma(&mut sum_hi[..n], &mut sum_lo[..n], &x[..n]) };
    true
}

#[inline]
pub(super) fn try_dd_add_sq_lanes_avx512(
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
    if n < ZMM_BLAS1_F64_MIN || !has_avx512() {
        return false;
    }
    // SAFETY: `has_avx512()` verified `avx512f,avx512dq,avx512vl,fma`; slices are equal-length and bounds-checked.
    unsafe {
        dd_add_sq_lanes_avx512_fma(
            &mut sum_hi[..n],
            &mut sum_lo[..n],
            &mut sq_hi[..n],
            &mut sq_lo[..n],
            &x[..n],
        );
    }
    true
}

#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,fma")]
fn copy_full_stb_avx512<const B: usize>(src: &[f64], dst: &mut [f64]) {
    for (s, d) in src[..B]
        .as_chunks::<8>()
        .0
        .iter()
        .zip(dst[..B].as_chunks_mut::<8>().0)
    {
        // SAFETY: `s` is a live `[f64; 8]` (64B provenance); unaligned integer load; `avx512f` active.
        let v = unsafe { _mm512_loadu_si512(s.as_ptr().cast::<__m512i>()) };
        // SAFETY: `d` is an exclusive `[f64; 8]` (64B provenance); unaligned integer store; `avx512f` active.
        unsafe { _mm512_storeu_si512(d.as_mut_ptr().cast::<__m512i>(), v) };
    }
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl,fma")]
fn pack_stb_full_avx512<const B: usize>(
    src: &[f64],
    (nrows, rs, c0): (usize, usize, usize),
    dst_tile: &mut [f64],
) {
    let (quads, rem) = dst_tile[..nrows * B]
        .as_chunks_mut::<B>()
        .0
        .as_chunks_mut::<4>();
    for (g, q) in quads.iter_mut().enumerate() {
        for (k, d) in q.iter_mut().enumerate() {
            copy_full_stb_avx512::<B>(&src[(g * 4 + k) * rs + c0..], d);
        }
    }
    for (k, d) in rem.iter_mut().enumerate() {
        copy_full_stb_avx512::<B>(&src[(quads.len() * 4 + k) * rs + c0..], d);
    }
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl,fma")]
fn unpack_stb_full_avx512<const B: usize>(
    src_tile: &[f64],
    dst: &mut [f64],
    (nrows, rs, c0): (usize, usize, usize),
) {
    let (quads, rem) = src_tile[..nrows * B].as_chunks::<B>().0.as_chunks::<4>();
    for (g, q) in quads.iter().enumerate() {
        for (k, s) in q.iter().enumerate() {
            copy_full_stb_avx512::<B>(s, &mut dst[(g * 4 + k) * rs + c0..]);
        }
    }
    for (k, s) in rem.iter().enumerate() {
        copy_full_stb_avx512::<B>(s, &mut dst[(quads.len() * 4 + k) * rs + c0..]);
    }
}

#[inline]
pub(super) fn try_pack_row_major_to_stb_avx512<const B: usize>(
    src: &[f64],
    (nrows, rs, c0, b_len): (usize, usize, usize, usize),
    dst_tile: &mut [f64],
) -> bool {
    if B < 8 || b_len != B || nrows.saturating_mul(B) < ZMM_BLAS1_F64_MIN || !has_avx512() {
        return false;
    }
    // SAFETY: `has_avx512()` verified AVX-512F/DQ/VL+FMA; caller validated `B in {8, 16}` and slice spans.
    unsafe { pack_stb_full_avx512::<B>(src, (nrows, rs, c0), dst_tile) };
    true
}

#[inline]
pub(super) fn try_unpack_stb_to_row_major_avx512<const B: usize>(
    src_tile: &[f64],
    dst: &mut [f64],
    (nrows, rs, c0, b_len): (usize, usize, usize, usize),
) -> bool {
    if B < 8 || b_len != B || nrows.saturating_mul(B) < ZMM_BLAS1_F64_MIN || !has_avx512() {
        return false;
    }
    // SAFETY: `has_avx512()` verified AVX-512F/DQ/VL+FMA; caller validated `B in {8, 16}` and slice spans.
    unsafe { unpack_stb_full_avx512::<B>(src_tile, dst, (nrows, rs, c0)) };
    true
}

#[cfg(test)]
mod tests {
    use linearspan_core::two_sum;

    use super::{
        dd_add_lanes_avx512_fma, dd_add_sq_lanes_avx512_fma, has_avx512, try_dd_add_lanes_avx512,
        try_dd_add_sq_lanes_avx512,
    };

    #[test]
    fn avx512_dd_add_and_sq_lanes_match_scalar_zero_ulp() {
        if !has_avx512() {
            return;
        }
        let lens: &[usize] = if cfg!(miri) {
            &[0, 1, 3, 7, 8, 15, 16, 17, 128, 129]
        } else {
            &[
                0, 1, 3, 4, 7, 8, 9, 15, 16, 17, 31, 32, 33, 127, 128, 129, 257,
            ]
        };
        let offsets: &[usize] = if cfg!(miri) {
            &[0, 3, 7]
        } else {
            &[0, 1, 2, 3, 4, 5, 6, 7]
        };
        let max_n = *lens.last().unwrap();
        let raw_hi: Vec<f64> = (0..max_n + 8)
            .map(|i| match i % 7 {
                0 => -0.0,
                1 => f64::from_bits(1),
                2 => 1e16,
                _ => ((i * 17 + 3) % 89) as f64 * 0.25 - 11.0,
            })
            .collect();
        let raw_lo: Vec<f64> = (0..max_n + 8).map(|i| (i as f64) * 1e-16).collect();
        let raw_qhi: Vec<f64> = (0..max_n + 8).map(|i| (i as f64) * 2.5).collect();
        let raw_qlo: Vec<f64> = (0..max_n + 8).map(|i| -(i as f64) * 1e-17).collect();
        let raw_x: Vec<f64> = (0..max_n + 8)
            .map(|i| match i % 9 {
                0 => -0.0,
                1 => f64::from_bits(1),
                2 => -1e16,
                _ => ((i * 13 + 5) % 73) as f64 * 0.375 - 13.25,
            })
            .collect();

        for &off in offsets {
            for &n in lens {
                let x = &raw_x[off..off + n];
                let mut g_hi = raw_hi[off..off + n].to_vec();
                let mut g_lo = raw_lo[off..off + n].to_vec();
                let mut g_qhi = raw_qhi[off..off + n].to_vec();
                let mut g_qlo = raw_qlo[off..off + n].to_vec();

                let mut r_hi = g_hi.clone();
                let mut r_lo = g_lo.clone();
                let mut r_qhi = g_qhi.clone();
                let mut r_qlo = g_qlo.clone();

                // SAFETY: `has_avx512()` verified above; slices are equal-length.
                unsafe { dd_add_lanes_avx512_fma(&mut g_hi, &mut g_lo, x) };
                for i in 0..n {
                    let (s, e) = two_sum(r_hi[i], x[i]);
                    (r_hi[i], r_lo[i]) = two_sum(s, r_lo[i] + e);
                    assert_eq!(g_hi[i].to_bits(), r_hi[i].to_bits());
                    assert_eq!(g_lo[i].to_bits(), r_lo[i].to_bits());
                }

                let mut g_hi2 = raw_hi[off..off + n].to_vec();
                let mut g_lo2 = raw_lo[off..off + n].to_vec();
                let mut r_hi2 = g_hi2.clone();
                let mut r_lo2 = g_lo2.clone();
                // SAFETY: `has_avx512()` verified above; slices are equal-length.
                unsafe {
                    dd_add_sq_lanes_avx512_fma(&mut g_hi2, &mut g_lo2, &mut g_qhi, &mut g_qlo, x);
                }
                for i in 0..n {
                    let (s, e) = two_sum(r_hi2[i], x[i]);
                    (r_hi2[i], r_lo2[i]) = two_sum(s, r_lo2[i] + e);
                    let p_hi = x[i] * x[i];
                    let p_lo = x[i].mul_add(x[i], -p_hi);
                    let (qs, qe) = two_sum(r_qhi[i], p_hi);
                    (r_qhi[i], r_qlo[i]) = two_sum(qs, (qe + p_lo) + r_qlo[i]);
                    assert_eq!(g_hi2[i].to_bits(), r_hi2[i].to_bits());
                    assert_eq!(g_lo2[i].to_bits(), r_lo2[i].to_bits());
                    assert_eq!(g_qhi[i].to_bits(), r_qhi[i].to_bits());
                    assert_eq!(g_qlo[i].to_bits(), r_qlo[i].to_bits());
                }
            }
        }

        // Verify threshold dispatch wrappers at `n = 128`.
        let mut h = vec![1.0; 128];
        let mut l = vec![0.0; 128];
        let mut qh = vec![0.0; 128];
        let mut ql = vec![0.0; 128];
        let x = vec![2.0; 128];
        assert!(try_dd_add_lanes_avx512(&mut h, &mut l, &x));
        assert!(try_dd_add_sq_lanes_avx512(
            &mut h, &mut l, &mut qh, &mut ql, &x
        ));
        assert_eq!(h[0], 5.0);
        assert_eq!(qh[0], 4.0);
    }

    #[test]
    fn avx512_stb_full_tile_preserves_special_bits() {
        if !has_avx512() {
            return;
        }
        fn check<const B: usize>(nrows: usize) {
            let rs = B + 5;
            let c0 = 2;
            let rm_len = (nrows - 1) * rs + c0 + B;
            let guard = f64::from_bits(0xfff8_0000_dead_beef);
            let mut src = vec![guard; rm_len];
            for r in 0..nrows {
                for c in 0..B {
                    src[r * rs + c0 + c] = match (r * 13 + c) % 5 {
                        0 => -0.0,
                        1 => f64::from_bits(0x7ff0_0000_0000_0123),
                        2 => f64::from_bits(1),
                        _ => (r * 32 + c) as f64 - 3.25,
                    };
                }
            }
            let mut tile = vec![guard; nrows * B];
            assert!(super::try_pack_row_major_to_stb_avx512::<B>(
                &src,
                (nrows, rs, c0, B),
                &mut tile
            ));
            let mut dst = vec![guard; rm_len];
            assert!(super::try_unpack_stb_to_row_major_avx512::<B>(
                &tile,
                &mut dst,
                (nrows, rs, c0, B)
            ));
            for (g, w) in dst.iter().zip(&src) {
                assert_eq!(g.to_bits(), w.to_bits());
            }
        }
        check::<8>(17);
        check::<16>(9);
    }
}
