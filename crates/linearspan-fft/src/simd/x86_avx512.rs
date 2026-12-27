//! Quarantined `x86_64` AVX-512 (`avx512f + avx512dq + avx512vl + fma`, `V = 8`)
//! Split-Complex Stockham 1D & batched kernels, `8 x 8` split-complex tile transpose,
//! pointwise complex multiply, scaling, and pair deinterleave/interleave.
//!
//! Uses **exclusively** fixed-immediate `vunpcklpd` / `vunpckhpd` / `vshuff64x2` shuffles
//! (zero `_mm512_permutexvar_pd`, zero `_mm512_cvtps_pd`) so `miri-avx512` passes 100% under
//! `-Zmiri-strict-provenance` with `0`-ULP bitwise parity against `crate::stockham`.

#![allow(
    unsafe_code,
    reason = "Quarantined runtime-checked x86_64 AVX-512F+DQ+VL+FMA FFT kernels verified under miri-avx512."
)]

use std::arch::x86_64::{
    __m512d, _mm512_add_pd, _mm512_fmadd_pd, _mm512_loadu_pd, _mm512_mul_pd, _mm512_set1_pd,
    _mm512_setzero_pd, _mm512_shuffle_f64x2, _mm512_storeu_pd, _mm512_sub_pd, _mm512_unpackhi_pd,
    _mm512_unpacklo_pd,
};

use crate::stockham::{
    C3_SIN, C5_COS1, C5_COS2, C5_SIN1, C5_SIN2, stockham_stage_1d_tail_scalar,
    stockham_stage_batched_range_scalar,
};
use crate::twiddle::StageTwiddles;

/// Runtime CPUID check for `avx512f + avx512dq + avx512vl + fma` (no `avx512bw`).
#[inline]
#[must_use]
pub(super) fn has_avx512() -> bool {
    std::arch::is_x86_feature_detected!("avx512f")
        && std::arch::is_x86_feature_detected!("avx512dq")
        && std::arch::is_x86_feature_detected!("avx512vl")
        && std::arch::is_x86_feature_detected!("fma")
}

#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,fma")]
fn loadu_pd8(src: &[f64; 8]) -> __m512d {
    let ptr = src.as_ptr();
    // SAFETY: `src` is a live shared `[f64; 8]` (64 initialized bytes, valid provenance),
    // `_mm512_loadu_pd` requires no alignment, and `avx512f` is enabled by `#[target_feature]`.
    unsafe { _mm512_loadu_pd(ptr) }
}

#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,fma")]
fn storeu_pd8(dst: &mut [f64; 8], val: __m512d) {
    let ptr = dst.as_mut_ptr();
    // SAFETY: `dst` is an exclusive mutable `[f64; 8]` (64 writable bytes, valid provenance),
    // `_mm512_storeu_pd` requires no alignment, and `avx512f` is enabled by `#[target_feature]`.
    unsafe { _mm512_storeu_pd(ptr, val) }
}

#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,fma")]
fn cmul_twiddle_avx512(
    xr: __m512d,
    xi: __m512d,
    c: __m512d,
    s: __m512d,
    neg_one: __m512d,
) -> (__m512d, __m512d) {
    let zr = _mm512_fmadd_pd(xr, c, _mm512_mul_pd(xi, s));
    let zi = _mm512_fmadd_pd(_mm512_mul_pd(neg_one, xr), s, _mm512_mul_pd(xi, c));
    (zr, zi)
}

#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,fma")]
fn butterfly2_avx512(
    z0r: __m512d,
    z0i: __m512d,
    z1r: __m512d,
    z1i: __m512d,
) -> ((__m512d, __m512d), (__m512d, __m512d)) {
    (
        (_mm512_add_pd(z0r, z1r), _mm512_add_pd(z0i, z1i)),
        (_mm512_sub_pd(z0r, z1r), _mm512_sub_pd(z0i, z1i)),
    )
}

#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,fma")]
fn butterfly3_avx512(
    z0r: __m512d,
    z0i: __m512d,
    z1r: __m512d,
    z1i: __m512d,
    z2r: __m512d,
    z2i: __m512d,
) -> [(__m512d, __m512d); 3] {
    let neg_half = _mm512_set1_pd(-0.5);
    let c3 = _mm512_set1_pd(C3_SIN);
    let nc3 = _mm512_set1_pd(-C3_SIN);
    let s1r = _mm512_add_pd(z1r, z2r);
    let s1i = _mm512_add_pd(z1i, z2i);
    let d1r = _mm512_sub_pd(z1r, z2r);
    let d1i = _mm512_sub_pd(z1i, z2i);
    let mr = _mm512_fmadd_pd(neg_half, s1r, z0r);
    let mi = _mm512_fmadd_pd(neg_half, s1i, z0i);
    [
        (_mm512_add_pd(z0r, s1r), _mm512_add_pd(z0i, s1i)),
        (_mm512_fmadd_pd(c3, d1i, mr), _mm512_fmadd_pd(nc3, d1r, mi)),
        (_mm512_fmadd_pd(nc3, d1i, mr), _mm512_fmadd_pd(c3, d1r, mi)),
    ]
}

#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,fma")]
#[allow(
    clippy::too_many_arguments,
    reason = "Four split-complex AVX-512 inputs match the Radix-4 butterfly directly."
)]
fn butterfly4_avx512(
    z0r: __m512d,
    z0i: __m512d,
    z1r: __m512d,
    z1i: __m512d,
    z2r: __m512d,
    z2i: __m512d,
    z3r: __m512d,
    z3i: __m512d,
) -> [(__m512d, __m512d); 4] {
    let t0r = _mm512_add_pd(z0r, z2r);
    let t0i = _mm512_add_pd(z0i, z2i);
    let t1r = _mm512_sub_pd(z0r, z2r);
    let t1i = _mm512_sub_pd(z0i, z2i);
    let t2r = _mm512_add_pd(z1r, z3r);
    let t2i = _mm512_add_pd(z1i, z3i);
    let t3r = _mm512_sub_pd(z1r, z3r);
    let t3i = _mm512_sub_pd(z1i, z3i);
    [
        (_mm512_add_pd(t0r, t2r), _mm512_add_pd(t0i, t2i)),
        (_mm512_add_pd(t1r, t3i), _mm512_sub_pd(t1i, t3r)),
        (_mm512_sub_pd(t0r, t2r), _mm512_sub_pd(t0i, t2i)),
        (_mm512_sub_pd(t1r, t3i), _mm512_add_pd(t1i, t3r)),
    ]
}

#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,fma")]
#[allow(
    clippy::too_many_arguments,
    reason = "Five split-complex AVX-512 inputs match the Radix-5 butterfly directly."
)]
fn butterfly5_avx512(
    z0r: __m512d,
    z0i: __m512d,
    z1r: __m512d,
    z1i: __m512d,
    z2r: __m512d,
    z2i: __m512d,
    z3r: __m512d,
    z3i: __m512d,
    z4r: __m512d,
    z4i: __m512d,
) -> [(__m512d, __m512d); 5] {
    let c1 = _mm512_set1_pd(C5_COS1);
    let nc2 = _mm512_set1_pd(-C5_COS2);
    let s1v = _mm512_set1_pd(C5_SIN1);
    let ns1v = _mm512_set1_pd(-C5_SIN1);
    let s2v = _mm512_set1_pd(C5_SIN2);

    let s1r = _mm512_add_pd(z1r, z4r);
    let s1i = _mm512_add_pd(z1i, z4i);
    let d1r = _mm512_sub_pd(z1r, z4r);
    let d1i = _mm512_sub_pd(z1i, z4i);
    let s2r = _mm512_add_pd(z2r, z3r);
    let s2i = _mm512_add_pd(z2i, z3i);
    let d2r = _mm512_sub_pd(z2r, z3r);
    let d2i = _mm512_sub_pd(z2i, z3i);

    let ar = _mm512_add_pd(z0r, _mm512_fmadd_pd(c1, s1r, _mm512_mul_pd(nc2, s2r)));
    let ai = _mm512_add_pd(z0i, _mm512_fmadd_pd(c1, s1i, _mm512_mul_pd(nc2, s2i)));
    let br = _mm512_add_pd(z0r, _mm512_fmadd_pd(nc2, s1r, _mm512_mul_pd(c1, s2r)));
    let bi = _mm512_add_pd(z0i, _mm512_fmadd_pd(nc2, s1i, _mm512_mul_pd(c1, s2i)));

    let qr = _mm512_fmadd_pd(s1v, d1i, _mm512_mul_pd(s2v, d2i));
    let qi = _mm512_fmadd_pd(s1v, d1r, _mm512_mul_pd(s2v, d2r));
    let pr = _mm512_fmadd_pd(s2v, d1i, _mm512_mul_pd(ns1v, d2i));
    let pi = _mm512_fmadd_pd(s2v, d1r, _mm512_mul_pd(ns1v, d2r));

    [
        (
            _mm512_add_pd(z0r, _mm512_add_pd(s1r, s2r)),
            _mm512_add_pd(z0i, _mm512_add_pd(s1i, s2i)),
        ),
        (_mm512_add_pd(ar, qr), _mm512_sub_pd(ai, qi)),
        (_mm512_add_pd(br, pr), _mm512_sub_pd(bi, pi)),
        (_mm512_sub_pd(br, pr), _mm512_add_pd(bi, pi)),
        (_mm512_sub_pd(ar, qr), _mm512_add_pd(ai, qi)),
    ]
}

/// Fixed-immediate `8 x 8` `f64` transpose using only `vunpcklpd`, `vunpckhpd`, and `vshuff64x2`.
#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,fma")]
fn transpose8_f64(c: [__m512d; 8]) -> [__m512d; 8] {
    let z = _mm512_setzero_pd();
    let (mut t, mut u, mut r) = ([z; 8], [z; 8], [z; 8]);
    for k in 0..4 {
        t[2 * k] = _mm512_unpacklo_pd(c[2 * k], c[2 * k + 1]);
        t[2 * k + 1] = _mm512_unpackhi_pd(c[2 * k], c[2 * k + 1]);
    }
    for k in 0..4 {
        let idx = (k & 2) * 2 + (k & 1);
        let (a, b) = (t[idx], t[idx + 2]);
        u[idx] = _mm512_shuffle_f64x2::<0x88>(a, b);
        u[idx + 2] = _mm512_shuffle_f64x2::<0xDD>(a, b);
    }
    for k in 0..4 {
        r[k] = _mm512_shuffle_f64x2::<0x88>(u[k], u[k + 4]);
        r[k + 4] = _mm512_shuffle_f64x2::<0xDD>(u[k], u[k + 4]);
    }
    r
}

/// Fixed-immediate AVX-512 deinterleave of 8 `(re, im)` pairs (`vshuff64x2` + `vunpcklpd/hpd`).
#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,fma")]
fn deinterleave8_f64(v0: __m512d, v1: __m512d) -> (__m512d, __m512d) {
    let a = _mm512_shuffle_f64x2::<0x88>(v0, v1);
    let b = _mm512_shuffle_f64x2::<0xDD>(v0, v1);
    (_mm512_unpacklo_pd(a, b), _mm512_unpackhi_pd(a, b))
}

/// Fixed-immediate AVX-512 interleave of 8 `(re, im)` pairs (`vunpcklpd/hpd` + `vshuff64x2`).
#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,fma")]
fn interleave8_f64(re: __m512d, im: __m512d) -> (__m512d, __m512d) {
    let u0 = _mm512_unpacklo_pd(re, im);
    let u1 = _mm512_unpackhi_pd(re, im);
    let m0 = _mm512_shuffle_f64x2::<0x44>(u0, u1);
    let m1 = _mm512_shuffle_f64x2::<0xEE>(u0, u1);
    (
        _mm512_shuffle_f64x2::<0xD8>(m0, m0),
        _mm512_shuffle_f64x2::<0xD8>(m1, m1),
    )
}

/// Dispatch 1D Split-Complex Stockham stage (`l >= 8`) on AVX-512.
pub(super) fn stockham_stage_1d_avx512(
    stage: &StageTwiddles,
    src_re: &[f64],
    src_im: &[f64],
    dst_re: &mut [f64],
    dst_im: &mut [f64],
) {
    // SAFETY: Caller verified `has_avx512()` before dispatching here.
    unsafe { stockham_stage_1d_avx512_impl(stage, src_re, src_im, dst_re, dst_im) }
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl,fma")]
fn stockham_stage_1d_avx512_impl(
    stage: &StageTwiddles,
    src_re: &[f64],
    src_im: &[f64],
    dst_re: &mut [f64],
    dst_im: &mut [f64],
) {
    let l = stage.l;
    let m = stage.m;
    let lm = l * m;
    let j_vec = l / 8;
    let j_done = j_vec * 8;
    let neg_one = _mm512_set1_pd(-1.0);

    match stage.radix {
        2 => {
            let (c1v, _) = stage.cos[..l].as_chunks::<8>();
            let (s1v, _) = stage.sin[..l].as_chunks::<8>();
            for q in 0..m {
                let sb = l * q;
                let db = 2 * l * q;
                let (x0r, _) = src_re[sb..sb + l].as_chunks::<8>();
                let (x0i, _) = src_im[sb..sb + l].as_chunks::<8>();
                let (x1r, _) = src_re[sb + lm..sb + lm + l].as_chunks::<8>();
                let (x1i, _) = src_im[sb + lm..sb + lm + l].as_chunks::<8>();
                let (d0rs, d1rs) = dst_re[db..db + 2 * l].split_at_mut(l);
                let (d0is, d1is) = dst_im[db..db + 2 * l].split_at_mut(l);
                let (d0r, _) = d0rs.as_chunks_mut::<8>();
                let (d1r, _) = d1rs.as_chunks_mut::<8>();
                let (d0i, _) = d0is.as_chunks_mut::<8>();
                let (d1i, _) = d1is.as_chunks_mut::<8>();
                for j in 0..j_vec {
                    let (z1r, z1i) = cmul_twiddle_avx512(
                        loadu_pd8(&x1r[j]),
                        loadu_pd8(&x1i[j]),
                        loadu_pd8(&c1v[j]),
                        loadu_pd8(&s1v[j]),
                        neg_one,
                    );
                    let (y0, y1) =
                        butterfly2_avx512(loadu_pd8(&x0r[j]), loadu_pd8(&x0i[j]), z1r, z1i);
                    storeu_pd8(&mut d0r[j], y0.0);
                    storeu_pd8(&mut d0i[j], y0.1);
                    storeu_pd8(&mut d1r[j], y1.0);
                    storeu_pd8(&mut d1i[j], y1.1);
                }
            }
        }
        3 => {
            let lm2 = 2 * lm;
            let (c1v, _) = stage.cos[..l].as_chunks::<8>();
            let (s1v, _) = stage.sin[..l].as_chunks::<8>();
            let (c2v, _) = stage.cos[l..2 * l].as_chunks::<8>();
            let (s2v, _) = stage.sin[l..2 * l].as_chunks::<8>();
            for q in 0..m {
                let sb = l * q;
                let db = 3 * l * q;
                let (x0r, _) = src_re[sb..sb + l].as_chunks::<8>();
                let (x0i, _) = src_im[sb..sb + l].as_chunks::<8>();
                let (x1r, _) = src_re[sb + lm..sb + lm + l].as_chunks::<8>();
                let (x1i, _) = src_im[sb + lm..sb + lm + l].as_chunks::<8>();
                let (x2r, _) = src_re[sb + lm2..sb + lm2 + l].as_chunks::<8>();
                let (x2i, _) = src_im[sb + lm2..sb + lm2 + l].as_chunks::<8>();
                let (d0rs, rem) = dst_re[db..db + 3 * l].split_at_mut(l);
                let (d1rs, d2rs) = rem.split_at_mut(l);
                let (d0is, rem) = dst_im[db..db + 3 * l].split_at_mut(l);
                let (d1is, d2is) = rem.split_at_mut(l);
                let (d0r, _) = d0rs.as_chunks_mut::<8>();
                let (d1r, _) = d1rs.as_chunks_mut::<8>();
                let (d2r, _) = d2rs.as_chunks_mut::<8>();
                let (d0i, _) = d0is.as_chunks_mut::<8>();
                let (d1i, _) = d1is.as_chunks_mut::<8>();
                let (d2i, _) = d2is.as_chunks_mut::<8>();
                for j in 0..j_vec {
                    let (z1r, z1i) = cmul_twiddle_avx512(
                        loadu_pd8(&x1r[j]),
                        loadu_pd8(&x1i[j]),
                        loadu_pd8(&c1v[j]),
                        loadu_pd8(&s1v[j]),
                        neg_one,
                    );
                    let (z2r, z2i) = cmul_twiddle_avx512(
                        loadu_pd8(&x2r[j]),
                        loadu_pd8(&x2i[j]),
                        loadu_pd8(&c2v[j]),
                        loadu_pd8(&s2v[j]),
                        neg_one,
                    );
                    let y = butterfly3_avx512(
                        loadu_pd8(&x0r[j]),
                        loadu_pd8(&x0i[j]),
                        z1r,
                        z1i,
                        z2r,
                        z2i,
                    );
                    storeu_pd8(&mut d0r[j], y[0].0);
                    storeu_pd8(&mut d0i[j], y[0].1);
                    storeu_pd8(&mut d1r[j], y[1].0);
                    storeu_pd8(&mut d1i[j], y[1].1);
                    storeu_pd8(&mut d2r[j], y[2].0);
                    storeu_pd8(&mut d2i[j], y[2].1);
                }
            }
        }
        4 => {
            let lm2 = 2 * lm;
            let lm3 = 3 * lm;
            let (c1v, _) = stage.cos[..l].as_chunks::<8>();
            let (s1v, _) = stage.sin[..l].as_chunks::<8>();
            let (c2v, _) = stage.cos[l..2 * l].as_chunks::<8>();
            let (s2v, _) = stage.sin[l..2 * l].as_chunks::<8>();
            let (c3v, _) = stage.cos[2 * l..3 * l].as_chunks::<8>();
            let (s3v, _) = stage.sin[2 * l..3 * l].as_chunks::<8>();
            for q in 0..m {
                let sb = l * q;
                let db = 4 * l * q;
                let (x0r, _) = src_re[sb..sb + l].as_chunks::<8>();
                let (x0i, _) = src_im[sb..sb + l].as_chunks::<8>();
                let (x1r, _) = src_re[sb + lm..sb + lm + l].as_chunks::<8>();
                let (x1i, _) = src_im[sb + lm..sb + lm + l].as_chunks::<8>();
                let (x2r, _) = src_re[sb + lm2..sb + lm2 + l].as_chunks::<8>();
                let (x2i, _) = src_im[sb + lm2..sb + lm2 + l].as_chunks::<8>();
                let (x3r, _) = src_re[sb + lm3..sb + lm3 + l].as_chunks::<8>();
                let (x3i, _) = src_im[sb + lm3..sb + lm3 + l].as_chunks::<8>();
                let (d0rs, rem) = dst_re[db..db + 4 * l].split_at_mut(l);
                let (d1rs, rem) = rem.split_at_mut(l);
                let (d2rs, d3rs) = rem.split_at_mut(l);
                let (d0is, rem) = dst_im[db..db + 4 * l].split_at_mut(l);
                let (d1is, rem) = rem.split_at_mut(l);
                let (d2is, d3is) = rem.split_at_mut(l);
                let (d0r, _) = d0rs.as_chunks_mut::<8>();
                let (d1r, _) = d1rs.as_chunks_mut::<8>();
                let (d2r, _) = d2rs.as_chunks_mut::<8>();
                let (d3r, _) = d3rs.as_chunks_mut::<8>();
                let (d0i, _) = d0is.as_chunks_mut::<8>();
                let (d1i, _) = d1is.as_chunks_mut::<8>();
                let (d2i, _) = d2is.as_chunks_mut::<8>();
                let (d3i, _) = d3is.as_chunks_mut::<8>();
                for j in 0..j_vec {
                    let (z1r, z1i) = cmul_twiddle_avx512(
                        loadu_pd8(&x1r[j]),
                        loadu_pd8(&x1i[j]),
                        loadu_pd8(&c1v[j]),
                        loadu_pd8(&s1v[j]),
                        neg_one,
                    );
                    let (z2r, z2i) = cmul_twiddle_avx512(
                        loadu_pd8(&x2r[j]),
                        loadu_pd8(&x2i[j]),
                        loadu_pd8(&c2v[j]),
                        loadu_pd8(&s2v[j]),
                        neg_one,
                    );
                    let (z3r, z3i) = cmul_twiddle_avx512(
                        loadu_pd8(&x3r[j]),
                        loadu_pd8(&x3i[j]),
                        loadu_pd8(&c3v[j]),
                        loadu_pd8(&s3v[j]),
                        neg_one,
                    );
                    let y = butterfly4_avx512(
                        loadu_pd8(&x0r[j]),
                        loadu_pd8(&x0i[j]),
                        z1r,
                        z1i,
                        z2r,
                        z2i,
                        z3r,
                        z3i,
                    );
                    storeu_pd8(&mut d0r[j], y[0].0);
                    storeu_pd8(&mut d0i[j], y[0].1);
                    storeu_pd8(&mut d1r[j], y[1].0);
                    storeu_pd8(&mut d1i[j], y[1].1);
                    storeu_pd8(&mut d2r[j], y[2].0);
                    storeu_pd8(&mut d2i[j], y[2].1);
                    storeu_pd8(&mut d3r[j], y[3].0);
                    storeu_pd8(&mut d3i[j], y[3].1);
                }
            }
        }
        5 => {
            let lm2 = 2 * lm;
            let lm3 = 3 * lm;
            let lm4 = 4 * lm;
            let (c1v, _) = stage.cos[..l].as_chunks::<8>();
            let (s1v, _) = stage.sin[..l].as_chunks::<8>();
            let (c2v, _) = stage.cos[l..2 * l].as_chunks::<8>();
            let (s2v, _) = stage.sin[l..2 * l].as_chunks::<8>();
            let (c3v, _) = stage.cos[2 * l..3 * l].as_chunks::<8>();
            let (s3v, _) = stage.sin[2 * l..3 * l].as_chunks::<8>();
            let (c4v, _) = stage.cos[3 * l..4 * l].as_chunks::<8>();
            let (s4v, _) = stage.sin[3 * l..4 * l].as_chunks::<8>();
            for q in 0..m {
                let sb = l * q;
                let db = 5 * l * q;
                let (x0r, _) = src_re[sb..sb + l].as_chunks::<8>();
                let (x0i, _) = src_im[sb..sb + l].as_chunks::<8>();
                let (x1r, _) = src_re[sb + lm..sb + lm + l].as_chunks::<8>();
                let (x1i, _) = src_im[sb + lm..sb + lm + l].as_chunks::<8>();
                let (x2r, _) = src_re[sb + lm2..sb + lm2 + l].as_chunks::<8>();
                let (x2i, _) = src_im[sb + lm2..sb + lm2 + l].as_chunks::<8>();
                let (x3r, _) = src_re[sb + lm3..sb + lm3 + l].as_chunks::<8>();
                let (x3i, _) = src_im[sb + lm3..sb + lm3 + l].as_chunks::<8>();
                let (x4r, _) = src_re[sb + lm4..sb + lm4 + l].as_chunks::<8>();
                let (x4i, _) = src_im[sb + lm4..sb + lm4 + l].as_chunks::<8>();
                let (d0rs, rem) = dst_re[db..db + 5 * l].split_at_mut(l);
                let (d1rs, rem) = rem.split_at_mut(l);
                let (d2rs, rem) = rem.split_at_mut(l);
                let (d3rs, d4rs) = rem.split_at_mut(l);
                let (d0is, rem) = dst_im[db..db + 5 * l].split_at_mut(l);
                let (d1is, rem) = rem.split_at_mut(l);
                let (d2is, rem) = rem.split_at_mut(l);
                let (d3is, d4is) = rem.split_at_mut(l);
                let (d0r, _) = d0rs.as_chunks_mut::<8>();
                let (d1r, _) = d1rs.as_chunks_mut::<8>();
                let (d2r, _) = d2rs.as_chunks_mut::<8>();
                let (d3r, _) = d3rs.as_chunks_mut::<8>();
                let (d4r, _) = d4rs.as_chunks_mut::<8>();
                let (d0i, _) = d0is.as_chunks_mut::<8>();
                let (d1i, _) = d1is.as_chunks_mut::<8>();
                let (d2i, _) = d2is.as_chunks_mut::<8>();
                let (d3i, _) = d3is.as_chunks_mut::<8>();
                let (d4i, _) = d4is.as_chunks_mut::<8>();
                for j in 0..j_vec {
                    let (z1r, z1i) = cmul_twiddle_avx512(
                        loadu_pd8(&x1r[j]),
                        loadu_pd8(&x1i[j]),
                        loadu_pd8(&c1v[j]),
                        loadu_pd8(&s1v[j]),
                        neg_one,
                    );
                    let (z2r, z2i) = cmul_twiddle_avx512(
                        loadu_pd8(&x2r[j]),
                        loadu_pd8(&x2i[j]),
                        loadu_pd8(&c2v[j]),
                        loadu_pd8(&s2v[j]),
                        neg_one,
                    );
                    let (z3r, z3i) = cmul_twiddle_avx512(
                        loadu_pd8(&x3r[j]),
                        loadu_pd8(&x3i[j]),
                        loadu_pd8(&c3v[j]),
                        loadu_pd8(&s3v[j]),
                        neg_one,
                    );
                    let (z4r, z4i) = cmul_twiddle_avx512(
                        loadu_pd8(&x4r[j]),
                        loadu_pd8(&x4i[j]),
                        loadu_pd8(&c4v[j]),
                        loadu_pd8(&s4v[j]),
                        neg_one,
                    );
                    let y = butterfly5_avx512(
                        loadu_pd8(&x0r[j]),
                        loadu_pd8(&x0i[j]),
                        z1r,
                        z1i,
                        z2r,
                        z2i,
                        z3r,
                        z3i,
                        z4r,
                        z4i,
                    );
                    storeu_pd8(&mut d0r[j], y[0].0);
                    storeu_pd8(&mut d0i[j], y[0].1);
                    storeu_pd8(&mut d1r[j], y[1].0);
                    storeu_pd8(&mut d1i[j], y[1].1);
                    storeu_pd8(&mut d2r[j], y[2].0);
                    storeu_pd8(&mut d2i[j], y[2].1);
                    storeu_pd8(&mut d3r[j], y[3].0);
                    storeu_pd8(&mut d3i[j], y[3].1);
                    storeu_pd8(&mut d4r[j], y[4].0);
                    storeu_pd8(&mut d4i[j], y[4].1);
                }
            }
        }
        _ => {}
    }

    if j_done < l {
        stockham_stage_1d_tail_scalar(stage, j_done, src_re, src_im, dst_re, dst_im);
    }
}

/// Dispatch `width`-column batched Split-Complex Stockham stage on AVX-512.
pub(super) fn stockham_stage_batched_avx512(
    stage: &StageTwiddles,
    width: usize,
    src_re: &[f64],
    src_im: &[f64],
    dst_re: &mut [f64],
    dst_im: &mut [f64],
) {
    // SAFETY: Caller verified `has_avx512()` before dispatching here.
    unsafe { stockham_stage_batched_avx512_impl(stage, width, src_re, src_im, dst_re, dst_im) }
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl,fma")]
fn stockham_stage_batched_avx512_impl(
    stage: &StageTwiddles,
    width: usize,
    src_re: &[f64],
    src_im: &[f64],
    dst_re: &mut [f64],
    dst_im: &mut [f64],
) {
    let l = stage.l;
    let m = stage.m;
    let lm = l * m;
    let w = width;
    let c_vec = w / 8;
    let c_done = c_vec * 8;
    let neg_one = _mm512_set1_pd(-1.0);

    match stage.radix {
        2 => {
            for q in 0..m {
                for j in 0..l {
                    let i0 = (l * q + j) * w;
                    let i1 = (l * q + lm + j) * w;
                    let o0 = (2 * l * q + j) * w;
                    let (x0r, _) = src_re[i0..i0 + w].as_chunks::<8>();
                    let (x0i, _) = src_im[i0..i0 + w].as_chunks::<8>();
                    let (x1r, _) = src_re[i1..i1 + w].as_chunks::<8>();
                    let (x1i, _) = src_im[i1..i1 + w].as_chunks::<8>();
                    let (dr0s, dr1s) = dst_re[o0..o0 + l * w + w].split_at_mut(l * w);
                    let (di0s, di1s) = dst_im[o0..o0 + l * w + w].split_at_mut(l * w);
                    let (d0r, _) = dr0s[..w].as_chunks_mut::<8>();
                    let (d1r, _) = dr1s[..w].as_chunks_mut::<8>();
                    let (d0i, _) = di0s[..w].as_chunks_mut::<8>();
                    let (d1i, _) = di1s[..w].as_chunks_mut::<8>();
                    if l == 1 {
                        for c in 0..c_vec {
                            let (y0, y1) = butterfly2_avx512(
                                loadu_pd8(&x0r[c]),
                                loadu_pd8(&x0i[c]),
                                loadu_pd8(&x1r[c]),
                                loadu_pd8(&x1i[c]),
                            );
                            storeu_pd8(&mut d0r[c], y0.0);
                            storeu_pd8(&mut d0i[c], y0.1);
                            storeu_pd8(&mut d1r[c], y1.0);
                            storeu_pd8(&mut d1i[c], y1.1);
                        }
                    } else {
                        let c1 = _mm512_set1_pd(stage.cos[j]);
                        let s1 = _mm512_set1_pd(stage.sin[j]);
                        for c in 0..c_vec {
                            let (z1r, z1i) = cmul_twiddle_avx512(
                                loadu_pd8(&x1r[c]),
                                loadu_pd8(&x1i[c]),
                                c1,
                                s1,
                                neg_one,
                            );
                            let (y0, y1) =
                                butterfly2_avx512(loadu_pd8(&x0r[c]), loadu_pd8(&x0i[c]), z1r, z1i);
                            storeu_pd8(&mut d0r[c], y0.0);
                            storeu_pd8(&mut d0i[c], y0.1);
                            storeu_pd8(&mut d1r[c], y1.0);
                            storeu_pd8(&mut d1i[c], y1.1);
                        }
                    }
                }
            }
        }
        3 => {
            let lm2 = 2 * lm;
            for q in 0..m {
                for j in 0..l {
                    let i0 = (l * q + j) * w;
                    let i1 = (l * q + lm + j) * w;
                    let i2 = (l * q + lm2 + j) * w;
                    let o0 = (3 * l * q + j) * w;
                    let (x0r, _) = src_re[i0..i0 + w].as_chunks::<8>();
                    let (x0i, _) = src_im[i0..i0 + w].as_chunks::<8>();
                    let (x1r, _) = src_re[i1..i1 + w].as_chunks::<8>();
                    let (x1i, _) = src_im[i1..i1 + w].as_chunks::<8>();
                    let (x2r, _) = src_re[i2..i2 + w].as_chunks::<8>();
                    let (x2i, _) = src_im[i2..i2 + w].as_chunks::<8>();
                    let (dr0s, rem) = dst_re[o0..o0 + 2 * l * w + w].split_at_mut(l * w);
                    let (dr1s, dr2s) = rem.split_at_mut(l * w);
                    let (di0s, rem) = dst_im[o0..o0 + 2 * l * w + w].split_at_mut(l * w);
                    let (di1s, di2s) = rem.split_at_mut(l * w);
                    let (d0r, _) = dr0s[..w].as_chunks_mut::<8>();
                    let (d1r, _) = dr1s[..w].as_chunks_mut::<8>();
                    let (d2r, _) = dr2s[..w].as_chunks_mut::<8>();
                    let (d0i, _) = di0s[..w].as_chunks_mut::<8>();
                    let (d1i, _) = di1s[..w].as_chunks_mut::<8>();
                    let (d2i, _) = di2s[..w].as_chunks_mut::<8>();
                    if l == 1 {
                        for c in 0..c_vec {
                            let y = butterfly3_avx512(
                                loadu_pd8(&x0r[c]),
                                loadu_pd8(&x0i[c]),
                                loadu_pd8(&x1r[c]),
                                loadu_pd8(&x1i[c]),
                                loadu_pd8(&x2r[c]),
                                loadu_pd8(&x2i[c]),
                            );
                            storeu_pd8(&mut d0r[c], y[0].0);
                            storeu_pd8(&mut d0i[c], y[0].1);
                            storeu_pd8(&mut d1r[c], y[1].0);
                            storeu_pd8(&mut d1i[c], y[1].1);
                            storeu_pd8(&mut d2r[c], y[2].0);
                            storeu_pd8(&mut d2i[c], y[2].1);
                        }
                    } else {
                        let (c1, s1) = (_mm512_set1_pd(stage.cos[j]), _mm512_set1_pd(stage.sin[j]));
                        let (c2, s2) = (
                            _mm512_set1_pd(stage.cos[l + j]),
                            _mm512_set1_pd(stage.sin[l + j]),
                        );
                        for c in 0..c_vec {
                            let (z1r, z1i) = cmul_twiddle_avx512(
                                loadu_pd8(&x1r[c]),
                                loadu_pd8(&x1i[c]),
                                c1,
                                s1,
                                neg_one,
                            );
                            let (z2r, z2i) = cmul_twiddle_avx512(
                                loadu_pd8(&x2r[c]),
                                loadu_pd8(&x2i[c]),
                                c2,
                                s2,
                                neg_one,
                            );
                            let y = butterfly3_avx512(
                                loadu_pd8(&x0r[c]),
                                loadu_pd8(&x0i[c]),
                                z1r,
                                z1i,
                                z2r,
                                z2i,
                            );
                            storeu_pd8(&mut d0r[c], y[0].0);
                            storeu_pd8(&mut d0i[c], y[0].1);
                            storeu_pd8(&mut d1r[c], y[1].0);
                            storeu_pd8(&mut d1i[c], y[1].1);
                            storeu_pd8(&mut d2r[c], y[2].0);
                            storeu_pd8(&mut d2i[c], y[2].1);
                        }
                    }
                }
            }
        }
        4 => {
            let lm2 = 2 * lm;
            let lm3 = 3 * lm;
            for q in 0..m {
                for j in 0..l {
                    let i0 = (l * q + j) * w;
                    let i1 = (l * q + lm + j) * w;
                    let i2 = (l * q + lm2 + j) * w;
                    let i3 = (l * q + lm3 + j) * w;
                    let o0 = (4 * l * q + j) * w;
                    let (x0r, _) = src_re[i0..i0 + w].as_chunks::<8>();
                    let (x0i, _) = src_im[i0..i0 + w].as_chunks::<8>();
                    let (x1r, _) = src_re[i1..i1 + w].as_chunks::<8>();
                    let (x1i, _) = src_im[i1..i1 + w].as_chunks::<8>();
                    let (x2r, _) = src_re[i2..i2 + w].as_chunks::<8>();
                    let (x2i, _) = src_im[i2..i2 + w].as_chunks::<8>();
                    let (x3r, _) = src_re[i3..i3 + w].as_chunks::<8>();
                    let (x3i, _) = src_im[i3..i3 + w].as_chunks::<8>();
                    let (dr0s, rem) = dst_re[o0..o0 + 3 * l * w + w].split_at_mut(l * w);
                    let (dr1s, rem) = rem.split_at_mut(l * w);
                    let (dr2s, dr3s) = rem.split_at_mut(l * w);
                    let (di0s, rem) = dst_im[o0..o0 + 3 * l * w + w].split_at_mut(l * w);
                    let (di1s, rem) = rem.split_at_mut(l * w);
                    let (di2s, di3s) = rem.split_at_mut(l * w);
                    let (d0r, _) = dr0s[..w].as_chunks_mut::<8>();
                    let (d1r, _) = dr1s[..w].as_chunks_mut::<8>();
                    let (d2r, _) = dr2s[..w].as_chunks_mut::<8>();
                    let (d3r, _) = dr3s[..w].as_chunks_mut::<8>();
                    let (d0i, _) = di0s[..w].as_chunks_mut::<8>();
                    let (d1i, _) = di1s[..w].as_chunks_mut::<8>();
                    let (d2i, _) = di2s[..w].as_chunks_mut::<8>();
                    let (d3i, _) = di3s[..w].as_chunks_mut::<8>();
                    if l == 1 {
                        for c in 0..c_vec {
                            let y = butterfly4_avx512(
                                loadu_pd8(&x0r[c]),
                                loadu_pd8(&x0i[c]),
                                loadu_pd8(&x1r[c]),
                                loadu_pd8(&x1i[c]),
                                loadu_pd8(&x2r[c]),
                                loadu_pd8(&x2i[c]),
                                loadu_pd8(&x3r[c]),
                                loadu_pd8(&x3i[c]),
                            );
                            storeu_pd8(&mut d0r[c], y[0].0);
                            storeu_pd8(&mut d0i[c], y[0].1);
                            storeu_pd8(&mut d1r[c], y[1].0);
                            storeu_pd8(&mut d1i[c], y[1].1);
                            storeu_pd8(&mut d2r[c], y[2].0);
                            storeu_pd8(&mut d2i[c], y[2].1);
                            storeu_pd8(&mut d3r[c], y[3].0);
                            storeu_pd8(&mut d3i[c], y[3].1);
                        }
                    } else {
                        let (c1, s1) = (_mm512_set1_pd(stage.cos[j]), _mm512_set1_pd(stage.sin[j]));
                        let (c2, s2) = (
                            _mm512_set1_pd(stage.cos[l + j]),
                            _mm512_set1_pd(stage.sin[l + j]),
                        );
                        let (c3, s3) = (
                            _mm512_set1_pd(stage.cos[2 * l + j]),
                            _mm512_set1_pd(stage.sin[2 * l + j]),
                        );
                        for c in 0..c_vec {
                            let (z1r, z1i) = cmul_twiddle_avx512(
                                loadu_pd8(&x1r[c]),
                                loadu_pd8(&x1i[c]),
                                c1,
                                s1,
                                neg_one,
                            );
                            let (z2r, z2i) = cmul_twiddle_avx512(
                                loadu_pd8(&x2r[c]),
                                loadu_pd8(&x2i[c]),
                                c2,
                                s2,
                                neg_one,
                            );
                            let (z3r, z3i) = cmul_twiddle_avx512(
                                loadu_pd8(&x3r[c]),
                                loadu_pd8(&x3i[c]),
                                c3,
                                s3,
                                neg_one,
                            );
                            let y = butterfly4_avx512(
                                loadu_pd8(&x0r[c]),
                                loadu_pd8(&x0i[c]),
                                z1r,
                                z1i,
                                z2r,
                                z2i,
                                z3r,
                                z3i,
                            );
                            storeu_pd8(&mut d0r[c], y[0].0);
                            storeu_pd8(&mut d0i[c], y[0].1);
                            storeu_pd8(&mut d1r[c], y[1].0);
                            storeu_pd8(&mut d1i[c], y[1].1);
                            storeu_pd8(&mut d2r[c], y[2].0);
                            storeu_pd8(&mut d2i[c], y[2].1);
                            storeu_pd8(&mut d3r[c], y[3].0);
                            storeu_pd8(&mut d3i[c], y[3].1);
                        }
                    }
                }
            }
        }
        5 => {
            let lm2 = 2 * lm;
            let lm3 = 3 * lm;
            let lm4 = 4 * lm;
            for q in 0..m {
                for j in 0..l {
                    let i0 = (l * q + j) * w;
                    let i1 = (l * q + lm + j) * w;
                    let i2 = (l * q + lm2 + j) * w;
                    let i3 = (l * q + lm3 + j) * w;
                    let i4 = (l * q + lm4 + j) * w;
                    let o0 = (5 * l * q + j) * w;
                    let (x0r, _) = src_re[i0..i0 + w].as_chunks::<8>();
                    let (x0i, _) = src_im[i0..i0 + w].as_chunks::<8>();
                    let (x1r, _) = src_re[i1..i1 + w].as_chunks::<8>();
                    let (x1i, _) = src_im[i1..i1 + w].as_chunks::<8>();
                    let (x2r, _) = src_re[i2..i2 + w].as_chunks::<8>();
                    let (x2i, _) = src_im[i2..i2 + w].as_chunks::<8>();
                    let (x3r, _) = src_re[i3..i3 + w].as_chunks::<8>();
                    let (x3i, _) = src_im[i3..i3 + w].as_chunks::<8>();
                    let (x4r, _) = src_re[i4..i4 + w].as_chunks::<8>();
                    let (x4i, _) = src_im[i4..i4 + w].as_chunks::<8>();
                    let (dr0s, rem) = dst_re[o0..o0 + 4 * l * w + w].split_at_mut(l * w);
                    let (dr1s, rem) = rem.split_at_mut(l * w);
                    let (dr2s, rem) = rem.split_at_mut(l * w);
                    let (dr3s, dr4s) = rem.split_at_mut(l * w);
                    let (di0s, rem) = dst_im[o0..o0 + 4 * l * w + w].split_at_mut(l * w);
                    let (di1s, rem) = rem.split_at_mut(l * w);
                    let (di2s, rem) = rem.split_at_mut(l * w);
                    let (di3s, di4s) = rem.split_at_mut(l * w);
                    let (d0r, _) = dr0s[..w].as_chunks_mut::<8>();
                    let (d1r, _) = dr1s[..w].as_chunks_mut::<8>();
                    let (d2r, _) = dr2s[..w].as_chunks_mut::<8>();
                    let (d3r, _) = dr3s[..w].as_chunks_mut::<8>();
                    let (d4r, _) = dr4s[..w].as_chunks_mut::<8>();
                    let (d0i, _) = di0s[..w].as_chunks_mut::<8>();
                    let (d1i, _) = di1s[..w].as_chunks_mut::<8>();
                    let (d2i, _) = di2s[..w].as_chunks_mut::<8>();
                    let (d3i, _) = di3s[..w].as_chunks_mut::<8>();
                    let (d4i, _) = di4s[..w].as_chunks_mut::<8>();
                    if l == 1 {
                        for c in 0..c_vec {
                            let y = butterfly5_avx512(
                                loadu_pd8(&x0r[c]),
                                loadu_pd8(&x0i[c]),
                                loadu_pd8(&x1r[c]),
                                loadu_pd8(&x1i[c]),
                                loadu_pd8(&x2r[c]),
                                loadu_pd8(&x2i[c]),
                                loadu_pd8(&x3r[c]),
                                loadu_pd8(&x3i[c]),
                                loadu_pd8(&x4r[c]),
                                loadu_pd8(&x4i[c]),
                            );
                            storeu_pd8(&mut d0r[c], y[0].0);
                            storeu_pd8(&mut d0i[c], y[0].1);
                            storeu_pd8(&mut d1r[c], y[1].0);
                            storeu_pd8(&mut d1i[c], y[1].1);
                            storeu_pd8(&mut d2r[c], y[2].0);
                            storeu_pd8(&mut d2i[c], y[2].1);
                            storeu_pd8(&mut d3r[c], y[3].0);
                            storeu_pd8(&mut d3i[c], y[3].1);
                            storeu_pd8(&mut d4r[c], y[4].0);
                            storeu_pd8(&mut d4i[c], y[4].1);
                        }
                    } else {
                        let (c1, s1) = (_mm512_set1_pd(stage.cos[j]), _mm512_set1_pd(stage.sin[j]));
                        let (c2, s2) = (
                            _mm512_set1_pd(stage.cos[l + j]),
                            _mm512_set1_pd(stage.sin[l + j]),
                        );
                        let (c3, s3) = (
                            _mm512_set1_pd(stage.cos[2 * l + j]),
                            _mm512_set1_pd(stage.sin[2 * l + j]),
                        );
                        let (c4, s4) = (
                            _mm512_set1_pd(stage.cos[3 * l + j]),
                            _mm512_set1_pd(stage.sin[3 * l + j]),
                        );
                        for c in 0..c_vec {
                            let (z1r, z1i) = cmul_twiddle_avx512(
                                loadu_pd8(&x1r[c]),
                                loadu_pd8(&x1i[c]),
                                c1,
                                s1,
                                neg_one,
                            );
                            let (z2r, z2i) = cmul_twiddle_avx512(
                                loadu_pd8(&x2r[c]),
                                loadu_pd8(&x2i[c]),
                                c2,
                                s2,
                                neg_one,
                            );
                            let (z3r, z3i) = cmul_twiddle_avx512(
                                loadu_pd8(&x3r[c]),
                                loadu_pd8(&x3i[c]),
                                c3,
                                s3,
                                neg_one,
                            );
                            let (z4r, z4i) = cmul_twiddle_avx512(
                                loadu_pd8(&x4r[c]),
                                loadu_pd8(&x4i[c]),
                                c4,
                                s4,
                                neg_one,
                            );
                            let y = butterfly5_avx512(
                                loadu_pd8(&x0r[c]),
                                loadu_pd8(&x0i[c]),
                                z1r,
                                z1i,
                                z2r,
                                z2i,
                                z3r,
                                z3i,
                                z4r,
                                z4i,
                            );
                            storeu_pd8(&mut d0r[c], y[0].0);
                            storeu_pd8(&mut d0i[c], y[0].1);
                            storeu_pd8(&mut d1r[c], y[1].0);
                            storeu_pd8(&mut d1i[c], y[1].1);
                            storeu_pd8(&mut d2r[c], y[2].0);
                            storeu_pd8(&mut d2i[c], y[2].1);
                            storeu_pd8(&mut d3r[c], y[3].0);
                            storeu_pd8(&mut d3i[c], y[3].1);
                            storeu_pd8(&mut d4r[c], y[4].0);
                            storeu_pd8(&mut d4i[c], y[4].1);
                        }
                    }
                }
            }
        }
        _ => {}
    }

    if c_done < w {
        stockham_stage_batched_range_scalar(stage, w, c_done, w, src_re, src_im, dst_re, dst_im);
    }
}

/// Paired `8 x 8` AVX-512 split-complex tile transpose with exact scalar tail.
#[allow(
    clippy::too_many_arguments,
    reason = "Paired split-complex strided tile transpose takes real and imaginary planes with strides and dimensions."
)]
pub(super) fn transpose_split_avx512(
    src_re: &[f64],
    src_im: &[f64],
    src_stride: usize,
    dst_re: &mut [f64],
    dst_im: &mut [f64],
    dst_stride: usize,
    nrows: usize,
    ncols: usize,
) {
    // SAFETY: Caller verified `has_avx512()` before dispatching here.
    unsafe {
        transpose_split_avx512_impl(
            src_re, src_im, src_stride, dst_re, dst_im, dst_stride, nrows, ncols,
        );
    }
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl,fma")]
#[allow(
    clippy::too_many_arguments,
    reason = "Paired split-complex strided tile transpose takes real and imaginary planes with strides and dimensions."
)]
fn transpose_split_avx512_impl(
    src_re: &[f64],
    src_im: &[f64],
    src_stride: usize,
    dst_re: &mut [f64],
    dst_im: &mut [f64],
    dst_stride: usize,
    nrows: usize,
    ncols: usize,
) {
    let r_end = (nrows / 8) * 8;
    let c_end = (ncols / 8) * 8;

    let mut r = 0_usize;
    while r < r_end {
        let mut c = 0_usize;
        while c < c_end {
            let mut vr = [_mm512_setzero_pd(); 8];
            let mut vi = [_mm512_setzero_pd(); 8];
            for k in 0..8 {
                let off = (r + k) * src_stride + c;
                let (br, _) = src_re[off..off + 8].as_chunks::<8>();
                let (bi, _) = src_im[off..off + 8].as_chunks::<8>();
                vr[k] = loadu_pd8(&br[0]);
                vi[k] = loadu_pd8(&bi[0]);
            }
            let tr = transpose8_f64(vr);
            let ti = transpose8_f64(vi);
            for k in 0..8 {
                let off = (c + k) * dst_stride + r;
                let (dr, _) = dst_re[off..off + 8].as_chunks_mut::<8>();
                let (di, _) = dst_im[off..off + 8].as_chunks_mut::<8>();
                storeu_pd8(&mut dr[0], tr[k]);
                storeu_pd8(&mut di[0], ti[k]);
            }
            c += 8;
        }
        for col in c_end..ncols {
            for k in 0..8 {
                let s_idx = (r + k) * src_stride + col;
                let d_idx = col * dst_stride + (r + k);
                dst_re[d_idx] = src_re[s_idx];
                dst_im[d_idx] = src_im[s_idx];
            }
        }
        r += 8;
    }
    for row in r_end..nrows {
        for col in 0..ncols {
            let s_idx = row * src_stride + col;
            let d_idx = col * dst_stride + row;
            dst_re[d_idx] = src_re[s_idx];
            dst_im[d_idx] = src_im[s_idx];
        }
    }
}

/// AVX-512 pointwise complex multiply `(a_re + i a_im) * (b_re + i b_im)`.
pub(super) fn pointwise_mul_split_avx512(
    a_re: &[f64],
    a_im: &[f64],
    b_re: &[f64],
    b_im: &[f64],
    out_re: &mut [f64],
    out_im: &mut [f64],
) {
    // SAFETY: Caller verified `has_avx512()` before dispatching here.
    unsafe { pointwise_mul_split_avx512_impl(a_re, a_im, b_re, b_im, out_re, out_im) }
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl,fma")]
fn pointwise_mul_split_avx512_impl(
    a_re: &[f64],
    a_im: &[f64],
    b_re: &[f64],
    b_im: &[f64],
    out_re: &mut [f64],
    out_im: &mut [f64],
) {
    let neg_one = _mm512_set1_pd(-1.0);
    let (ar_c, ar_t) = a_re.as_chunks::<8>();
    let (ai_c, ai_t) = a_im.as_chunks::<8>();
    let (br_c, br_t) = b_re.as_chunks::<8>();
    let (bi_c, bi_t) = b_im.as_chunks::<8>();
    let (or_c, or_t) = out_re.as_chunks_mut::<8>();
    let (oi_c, oi_t) = out_im.as_chunks_mut::<8>();
    for i in 0..or_c.len() {
        let ar = loadu_pd8(&ar_c[i]);
        let ai = loadu_pd8(&ai_c[i]);
        let br = loadu_pd8(&br_c[i]);
        let bi = loadu_pd8(&bi_c[i]);
        let rr = _mm512_fmadd_pd(ar, br, _mm512_mul_pd(_mm512_mul_pd(neg_one, ai), bi));
        let ri = _mm512_fmadd_pd(ar, bi, _mm512_mul_pd(ai, br));
        storeu_pd8(&mut or_c[i], rr);
        storeu_pd8(&mut oi_c[i], ri);
    }
    for i in 0..or_t.len() {
        let (ar, ai, br, bi) = (ar_t[i], ai_t[i], br_t[i], bi_t[i]);
        or_t[i] = ar.mul_add(br, -ai * bi);
        oi_t[i] = ar.mul_add(bi, ai * br);
    }
}

/// AVX-512 in-place slice scaling `buf[i] *= alpha`.
pub(super) fn scale_in_place_avx512(buf: &mut [f64], alpha: f64) {
    // SAFETY: Caller verified `has_avx512()` before dispatching here.
    unsafe { scale_in_place_avx512_impl(buf, alpha) }
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl,fma")]
fn scale_in_place_avx512_impl(buf: &mut [f64], alpha: f64) {
    let va = _mm512_set1_pd(alpha);
    let (chunks, tail) = buf.as_chunks_mut::<8>();
    for blk in chunks {
        storeu_pd8(blk, _mm512_mul_pd(loadu_pd8(blk), va));
    }
    for v in tail {
        *v *= alpha;
    }
}

/// AVX-512 pair deinterleave `src[2*m] -> out_re[m]`, `src[2*m+1] -> out_im[m]`.
pub(super) fn deinterleave_pairs_avx512(src: &[f64], out_re: &mut [f64], out_im: &mut [f64]) {
    // SAFETY: Caller verified `has_avx512()` before dispatching here.
    unsafe { deinterleave_pairs_avx512_impl(src, out_re, out_im) }
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl,fma")]
fn deinterleave_pairs_avx512_impl(src: &[f64], out_re: &mut [f64], out_im: &mut [f64]) {
    let (sr_c, sr_t) = src.as_chunks::<16>();
    let (or_c, or_t) = out_re.as_chunks_mut::<8>();
    let (oi_c, oi_t) = out_im.as_chunks_mut::<8>();
    for i in 0..or_c.len() {
        let (p, _) = sr_c[i].as_chunks::<8>();
        let (re, im) = deinterleave8_f64(loadu_pd8(&p[0]), loadu_pd8(&p[1]));
        storeu_pd8(&mut or_c[i], re);
        storeu_pd8(&mut oi_c[i], im);
    }
    for m in 0..or_t.len() {
        or_t[m] = sr_t[2 * m];
        oi_t[m] = sr_t[2 * m + 1];
    }
}

/// AVX-512 scaled pair interleave `dst[2*m] = beta * in_re[m]`, `dst[2*m+1] = beta * in_im[m]`.
pub(super) fn interleave_pairs_scaled_avx512(
    in_re: &[f64],
    in_im: &[f64],
    beta: f64,
    dst: &mut [f64],
) {
    // SAFETY: Caller verified `has_avx512()` before dispatching here.
    unsafe { interleave_pairs_scaled_avx512_impl(in_re, in_im, beta, dst) }
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl,fma")]
fn interleave_pairs_scaled_avx512_impl(in_re: &[f64], in_im: &[f64], beta: f64, dst: &mut [f64]) {
    let vb = _mm512_set1_pd(beta);
    let (ir_c, ir_t) = in_re.as_chunks::<8>();
    let (ii_c, ii_t) = in_im.as_chunks::<8>();
    let (d_c, d_t) = dst.as_chunks_mut::<16>();
    for i in 0..ir_c.len() {
        let re = _mm512_mul_pd(loadu_pd8(&ir_c[i]), vb);
        let im = _mm512_mul_pd(loadu_pd8(&ii_c[i]), vb);
        let (v0, v1) = interleave8_f64(re, im);
        let (p, _) = d_c[i].as_chunks_mut::<8>();
        storeu_pd8(&mut p[0], v0);
        storeu_pd8(&mut p[1], v1);
    }
    for m in 0..ir_t.len() {
        d_t[2 * m] = beta * ir_t[m];
        d_t[2 * m + 1] = beta * ii_t[m];
    }
}
