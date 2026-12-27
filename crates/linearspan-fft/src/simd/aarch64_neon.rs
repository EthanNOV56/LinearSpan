//! Quarantined `aarch64` NEON (`ASIMD`, `V = 2`) Split-Complex Stockham 1D & batched kernels,
//! `2 x 2` split-complex tile transpose, pointwise complex multiply, scaling, and pair
//! deinterleave/interleave.
//!
//! Every kernel maintains `0`-ULP bitwise parity with the pure-safe `f64::mul_add` scalar
//! reference in `crate::stockham` and performs zero past-the-end reads or writes under
//! `-Zmiri-strict-provenance`.

#![allow(
    unsafe_code,
    reason = "Quarantined runtime-checked aarch64 NEON FFT kernels verified against scalar mul_add oracle."
)]

use core::arch::aarch64::{
    float64x2_t, vaddq_f64, vdupq_n_f64, vfmaq_f64, vld1q_f64, vmulq_f64, vst1q_f64, vsubq_f64,
    vtrn1q_f64, vtrn2q_f64,
};

use crate::stockham::{
    C3_SIN, C5_COS1, C5_COS2, C5_SIN1, C5_SIN2, stockham_stage_1d_tail_scalar,
    stockham_stage_batched_range_scalar,
};
use crate::twiddle::StageTwiddles;

/// Runtime/compile-time check for `aarch64` NEON (`ASIMD`) support.
#[inline]
#[must_use]
pub(super) fn has_neon() -> bool {
    cfg!(target_feature = "neon")
        || (!cfg!(miri) && std::arch::is_aarch64_feature_detected!("neon"))
}

#[inline]
#[target_feature(enable = "neon")]
fn loadu_f64x2(src: &[f64; 2]) -> float64x2_t {
    let ptr = src.as_ptr();
    // SAFETY: `src` is a live shared `[f64; 2]` (16 initialized bytes, valid provenance),
    // `vld1q_f64` requires no 16-byte alignment, and `neon` is enabled by `#[target_feature]`.
    unsafe { vld1q_f64(ptr) }
}

#[inline]
#[target_feature(enable = "neon")]
fn storeu_f64x2(dst: &mut [f64; 2], val: float64x2_t) {
    let ptr = dst.as_mut_ptr();
    // SAFETY: `dst` is an exclusive mutable `[f64; 2]` (16 writable bytes, valid provenance),
    // `vst1q_f64` requires no 16-byte alignment, and `neon` is enabled by `#[target_feature]`.
    unsafe { vst1q_f64(ptr, val) }
}

#[inline]
#[target_feature(enable = "neon")]
fn cmul_twiddle_neon(
    xr: float64x2_t,
    xi: float64x2_t,
    c: float64x2_t,
    s: float64x2_t,
    neg_one: float64x2_t,
) -> (float64x2_t, float64x2_t) {
    let zr = vfmaq_f64(vmulq_f64(xi, s), xr, c);
    let zi = vfmaq_f64(vmulq_f64(xi, c), vmulq_f64(neg_one, xr), s);
    (zr, zi)
}

#[inline]
#[target_feature(enable = "neon")]
fn butterfly2_neon(
    z0r: float64x2_t,
    z0i: float64x2_t,
    z1r: float64x2_t,
    z1i: float64x2_t,
) -> ((float64x2_t, float64x2_t), (float64x2_t, float64x2_t)) {
    (
        (vaddq_f64(z0r, z1r), vaddq_f64(z0i, z1i)),
        (vsubq_f64(z0r, z1r), vsubq_f64(z0i, z1i)),
    )
}

#[inline]
#[target_feature(enable = "neon")]
fn butterfly3_neon(
    z0r: float64x2_t,
    z0i: float64x2_t,
    z1r: float64x2_t,
    z1i: float64x2_t,
    z2r: float64x2_t,
    z2i: float64x2_t,
) -> [(float64x2_t, float64x2_t); 3] {
    let neg_half = vdupq_n_f64(-0.5);
    let c3 = vdupq_n_f64(C3_SIN);
    let nc3 = vdupq_n_f64(-C3_SIN);
    let s1r = vaddq_f64(z1r, z2r);
    let s1i = vaddq_f64(z1i, z2i);
    let d1r = vsubq_f64(z1r, z2r);
    let d1i = vsubq_f64(z1i, z2i);
    let mr = vfmaq_f64(z0r, neg_half, s1r);
    let mi = vfmaq_f64(z0i, neg_half, s1i);
    [
        (vaddq_f64(z0r, s1r), vaddq_f64(z0i, s1i)),
        (vfmaq_f64(mr, c3, d1i), vfmaq_f64(mi, nc3, d1r)),
        (vfmaq_f64(mr, nc3, d1i), vfmaq_f64(mi, c3, d1r)),
    ]
}

#[inline]
#[target_feature(enable = "neon")]
#[allow(
    clippy::too_many_arguments,
    reason = "Four split-complex NEON inputs match the Radix-4 butterfly directly."
)]
fn butterfly4_neon(
    z0r: float64x2_t,
    z0i: float64x2_t,
    z1r: float64x2_t,
    z1i: float64x2_t,
    z2r: float64x2_t,
    z2i: float64x2_t,
    z3r: float64x2_t,
    z3i: float64x2_t,
) -> [(float64x2_t, float64x2_t); 4] {
    let t0r = vaddq_f64(z0r, z2r);
    let t0i = vaddq_f64(z0i, z2i);
    let t1r = vsubq_f64(z0r, z2r);
    let t1i = vsubq_f64(z0i, z2i);
    let t2r = vaddq_f64(z1r, z3r);
    let t2i = vaddq_f64(z1i, z3i);
    let t3r = vsubq_f64(z1r, z3r);
    let t3i = vsubq_f64(z1i, z3i);
    [
        (vaddq_f64(t0r, t2r), vaddq_f64(t0i, t2i)),
        (vaddq_f64(t1r, t3i), vsubq_f64(t1i, t3r)),
        (vsubq_f64(t0r, t2r), vsubq_f64(t0i, t2i)),
        (vsubq_f64(t1r, t3i), vaddq_f64(t1i, t3r)),
    ]
}

#[inline]
#[target_feature(enable = "neon")]
#[allow(
    clippy::too_many_arguments,
    reason = "Five split-complex NEON inputs match the Radix-5 butterfly directly."
)]
fn butterfly5_neon(
    z0r: float64x2_t,
    z0i: float64x2_t,
    z1r: float64x2_t,
    z1i: float64x2_t,
    z2r: float64x2_t,
    z2i: float64x2_t,
    z3r: float64x2_t,
    z3i: float64x2_t,
    z4r: float64x2_t,
    z4i: float64x2_t,
) -> [(float64x2_t, float64x2_t); 5] {
    let c1 = vdupq_n_f64(C5_COS1);
    let nc2 = vdupq_n_f64(-C5_COS2);
    let s1v = vdupq_n_f64(C5_SIN1);
    let ns1v = vdupq_n_f64(-C5_SIN1);
    let s2v = vdupq_n_f64(C5_SIN2);

    let s1r = vaddq_f64(z1r, z4r);
    let s1i = vaddq_f64(z1i, z4i);
    let d1r = vsubq_f64(z1r, z4r);
    let d1i = vsubq_f64(z1i, z4i);
    let s2r = vaddq_f64(z2r, z3r);
    let s2i = vaddq_f64(z2i, z3i);
    let d2r = vsubq_f64(z2r, z3r);
    let d2i = vsubq_f64(z2i, z3i);

    let ar = vaddq_f64(z0r, vfmaq_f64(vmulq_f64(nc2, s2r), c1, s1r));
    let ai = vaddq_f64(z0i, vfmaq_f64(vmulq_f64(nc2, s2i), c1, s1i));
    let br = vaddq_f64(z0r, vfmaq_f64(vmulq_f64(c1, s2r), nc2, s1r));
    let bi = vaddq_f64(z0i, vfmaq_f64(vmulq_f64(c1, s2i), nc2, s1i));

    let qr = vfmaq_f64(vmulq_f64(s2v, d2i), s1v, d1i);
    let qi = vfmaq_f64(vmulq_f64(s2v, d2r), s1v, d1r);
    let pr = vfmaq_f64(vmulq_f64(ns1v, d2i), s2v, d1i);
    let pi = vfmaq_f64(vmulq_f64(ns1v, d2r), s2v, d1r);

    [
        (
            vaddq_f64(z0r, vaddq_f64(s1r, s2r)),
            vaddq_f64(z0i, vaddq_f64(s1i, s2i)),
        ),
        (vaddq_f64(ar, qr), vsubq_f64(ai, qi)),
        (vaddq_f64(br, pr), vsubq_f64(bi, pi)),
        (vsubq_f64(br, pr), vaddq_f64(bi, pi)),
        (vsubq_f64(ar, qr), vaddq_f64(ai, qi)),
    ]
}

/// Dispatch 1D Split-Complex Stockham stage (`l >= 2`) on NEON.
pub(super) fn stockham_stage_1d_neon(
    stage: &StageTwiddles,
    src_re: &[f64],
    src_im: &[f64],
    dst_re: &mut [f64],
    dst_im: &mut [f64],
) {
    // SAFETY: Caller verified `has_neon()` before dispatching here.
    unsafe { stockham_stage_1d_neon_impl(stage, src_re, src_im, dst_re, dst_im) }
}

#[target_feature(enable = "neon")]
fn stockham_stage_1d_neon_impl(
    stage: &StageTwiddles,
    src_re: &[f64],
    src_im: &[f64],
    dst_re: &mut [f64],
    dst_im: &mut [f64],
) {
    let l = stage.l;
    let m = stage.m;
    let lm = l * m;
    let j_vec = l / 2;
    let j_done = j_vec * 2;
    let neg_one = vdupq_n_f64(-1.0);

    match stage.radix {
        2 => {
            let (c1v, _) = stage.cos[..l].as_chunks::<2>();
            let (s1v, _) = stage.sin[..l].as_chunks::<2>();
            for q in 0..m {
                let sb = l * q;
                let db = 2 * l * q;
                let (x0r, _) = src_re[sb..sb + l].as_chunks::<2>();
                let (x0i, _) = src_im[sb..sb + l].as_chunks::<2>();
                let (x1r, _) = src_re[sb + lm..sb + lm + l].as_chunks::<2>();
                let (x1i, _) = src_im[sb + lm..sb + lm + l].as_chunks::<2>();
                let (d0rs, d1rs) = dst_re[db..db + 2 * l].split_at_mut(l);
                let (d0is, d1is) = dst_im[db..db + 2 * l].split_at_mut(l);
                let (d0r, _) = d0rs.as_chunks_mut::<2>();
                let (d1r, _) = d1rs.as_chunks_mut::<2>();
                let (d0i, _) = d0is.as_chunks_mut::<2>();
                let (d1i, _) = d1is.as_chunks_mut::<2>();
                for j in 0..j_vec {
                    let (z1r, z1i) = cmul_twiddle_neon(
                        loadu_f64x2(&x1r[j]),
                        loadu_f64x2(&x1i[j]),
                        loadu_f64x2(&c1v[j]),
                        loadu_f64x2(&s1v[j]),
                        neg_one,
                    );
                    let (y0, y1) =
                        butterfly2_neon(loadu_f64x2(&x0r[j]), loadu_f64x2(&x0i[j]), z1r, z1i);
                    storeu_f64x2(&mut d0r[j], y0.0);
                    storeu_f64x2(&mut d0i[j], y0.1);
                    storeu_f64x2(&mut d1r[j], y1.0);
                    storeu_f64x2(&mut d1i[j], y1.1);
                }
            }
        }
        3 => {
            let lm2 = 2 * lm;
            let (c1v, _) = stage.cos[..l].as_chunks::<2>();
            let (s1v, _) = stage.sin[..l].as_chunks::<2>();
            let (c2v, _) = stage.cos[l..2 * l].as_chunks::<2>();
            let (s2v, _) = stage.sin[l..2 * l].as_chunks::<2>();
            for q in 0..m {
                let sb = l * q;
                let db = 3 * l * q;
                let (x0r, _) = src_re[sb..sb + l].as_chunks::<2>();
                let (x0i, _) = src_im[sb..sb + l].as_chunks::<2>();
                let (x1r, _) = src_re[sb + lm..sb + lm + l].as_chunks::<2>();
                let (x1i, _) = src_im[sb + lm..sb + lm + l].as_chunks::<2>();
                let (x2r, _) = src_re[sb + lm2..sb + lm2 + l].as_chunks::<2>();
                let (x2i, _) = src_im[sb + lm2..sb + lm2 + l].as_chunks::<2>();
                let (d0rs, rem) = dst_re[db..db + 3 * l].split_at_mut(l);
                let (d1rs, d2rs) = rem.split_at_mut(l);
                let (d0is, rem) = dst_im[db..db + 3 * l].split_at_mut(l);
                let (d1is, d2is) = rem.split_at_mut(l);
                let (d0r, _) = d0rs.as_chunks_mut::<2>();
                let (d1r, _) = d1rs.as_chunks_mut::<2>();
                let (d2r, _) = d2rs.as_chunks_mut::<2>();
                let (d0i, _) = d0is.as_chunks_mut::<2>();
                let (d1i, _) = d1is.as_chunks_mut::<2>();
                let (d2i, _) = d2is.as_chunks_mut::<2>();
                for j in 0..j_vec {
                    let (z1r, z1i) = cmul_twiddle_neon(
                        loadu_f64x2(&x1r[j]),
                        loadu_f64x2(&x1i[j]),
                        loadu_f64x2(&c1v[j]),
                        loadu_f64x2(&s1v[j]),
                        neg_one,
                    );
                    let (z2r, z2i) = cmul_twiddle_neon(
                        loadu_f64x2(&x2r[j]),
                        loadu_f64x2(&x2i[j]),
                        loadu_f64x2(&c2v[j]),
                        loadu_f64x2(&s2v[j]),
                        neg_one,
                    );
                    let y = butterfly3_neon(
                        loadu_f64x2(&x0r[j]),
                        loadu_f64x2(&x0i[j]),
                        z1r,
                        z1i,
                        z2r,
                        z2i,
                    );
                    storeu_f64x2(&mut d0r[j], y[0].0);
                    storeu_f64x2(&mut d0i[j], y[0].1);
                    storeu_f64x2(&mut d1r[j], y[1].0);
                    storeu_f64x2(&mut d1i[j], y[1].1);
                    storeu_f64x2(&mut d2r[j], y[2].0);
                    storeu_f64x2(&mut d2i[j], y[2].1);
                }
            }
        }
        4 => {
            let lm2 = 2 * lm;
            let lm3 = 3 * lm;
            let (c1v, _) = stage.cos[..l].as_chunks::<2>();
            let (s1v, _) = stage.sin[..l].as_chunks::<2>();
            let (c2v, _) = stage.cos[l..2 * l].as_chunks::<2>();
            let (s2v, _) = stage.sin[l..2 * l].as_chunks::<2>();
            let (c3v, _) = stage.cos[2 * l..3 * l].as_chunks::<2>();
            let (s3v, _) = stage.sin[2 * l..3 * l].as_chunks::<2>();
            for q in 0..m {
                let sb = l * q;
                let db = 4 * l * q;
                let (x0r, _) = src_re[sb..sb + l].as_chunks::<2>();
                let (x0i, _) = src_im[sb..sb + l].as_chunks::<2>();
                let (x1r, _) = src_re[sb + lm..sb + lm + l].as_chunks::<2>();
                let (x1i, _) = src_im[sb + lm..sb + lm + l].as_chunks::<2>();
                let (x2r, _) = src_re[sb + lm2..sb + lm2 + l].as_chunks::<2>();
                let (x2i, _) = src_im[sb + lm2..sb + lm2 + l].as_chunks::<2>();
                let (x3r, _) = src_re[sb + lm3..sb + lm3 + l].as_chunks::<2>();
                let (x3i, _) = src_im[sb + lm3..sb + lm3 + l].as_chunks::<2>();
                let (d0rs, rem) = dst_re[db..db + 4 * l].split_at_mut(l);
                let (d1rs, rem) = rem.split_at_mut(l);
                let (d2rs, d3rs) = rem.split_at_mut(l);
                let (d0is, rem) = dst_im[db..db + 4 * l].split_at_mut(l);
                let (d1is, rem) = rem.split_at_mut(l);
                let (d2is, d3is) = rem.split_at_mut(l);
                let (d0r, _) = d0rs.as_chunks_mut::<2>();
                let (d1r, _) = d1rs.as_chunks_mut::<2>();
                let (d2r, _) = d2rs.as_chunks_mut::<2>();
                let (d3r, _) = d3rs.as_chunks_mut::<2>();
                let (d0i, _) = d0is.as_chunks_mut::<2>();
                let (d1i, _) = d1is.as_chunks_mut::<2>();
                let (d2i, _) = d2is.as_chunks_mut::<2>();
                let (d3i, _) = d3is.as_chunks_mut::<2>();
                for j in 0..j_vec {
                    let (z1r, z1i) = cmul_twiddle_neon(
                        loadu_f64x2(&x1r[j]),
                        loadu_f64x2(&x1i[j]),
                        loadu_f64x2(&c1v[j]),
                        loadu_f64x2(&s1v[j]),
                        neg_one,
                    );
                    let (z2r, z2i) = cmul_twiddle_neon(
                        loadu_f64x2(&x2r[j]),
                        loadu_f64x2(&x2i[j]),
                        loadu_f64x2(&c2v[j]),
                        loadu_f64x2(&s2v[j]),
                        neg_one,
                    );
                    let (z3r, z3i) = cmul_twiddle_neon(
                        loadu_f64x2(&x3r[j]),
                        loadu_f64x2(&x3i[j]),
                        loadu_f64x2(&c3v[j]),
                        loadu_f64x2(&s3v[j]),
                        neg_one,
                    );
                    let y = butterfly4_neon(
                        loadu_f64x2(&x0r[j]),
                        loadu_f64x2(&x0i[j]),
                        z1r,
                        z1i,
                        z2r,
                        z2i,
                        z3r,
                        z3i,
                    );
                    storeu_f64x2(&mut d0r[j], y[0].0);
                    storeu_f64x2(&mut d0i[j], y[0].1);
                    storeu_f64x2(&mut d1r[j], y[1].0);
                    storeu_f64x2(&mut d1i[j], y[1].1);
                    storeu_f64x2(&mut d2r[j], y[2].0);
                    storeu_f64x2(&mut d2i[j], y[2].1);
                    storeu_f64x2(&mut d3r[j], y[3].0);
                    storeu_f64x2(&mut d3i[j], y[3].1);
                }
            }
        }
        5 => {
            let lm2 = 2 * lm;
            let lm3 = 3 * lm;
            let lm4 = 4 * lm;
            let (c1v, _) = stage.cos[..l].as_chunks::<2>();
            let (s1v, _) = stage.sin[..l].as_chunks::<2>();
            let (c2v, _) = stage.cos[l..2 * l].as_chunks::<2>();
            let (s2v, _) = stage.sin[l..2 * l].as_chunks::<2>();
            let (c3v, _) = stage.cos[2 * l..3 * l].as_chunks::<2>();
            let (s3v, _) = stage.sin[2 * l..3 * l].as_chunks::<2>();
            let (c4v, _) = stage.cos[3 * l..4 * l].as_chunks::<2>();
            let (s4v, _) = stage.sin[3 * l..4 * l].as_chunks::<2>();
            for q in 0..m {
                let sb = l * q;
                let db = 5 * l * q;
                let (x0r, _) = src_re[sb..sb + l].as_chunks::<2>();
                let (x0i, _) = src_im[sb..sb + l].as_chunks::<2>();
                let (x1r, _) = src_re[sb + lm..sb + lm + l].as_chunks::<2>();
                let (x1i, _) = src_im[sb + lm..sb + lm + l].as_chunks::<2>();
                let (x2r, _) = src_re[sb + lm2..sb + lm2 + l].as_chunks::<2>();
                let (x2i, _) = src_im[sb + lm2..sb + lm2 + l].as_chunks::<2>();
                let (x3r, _) = src_re[sb + lm3..sb + lm3 + l].as_chunks::<2>();
                let (x3i, _) = src_im[sb + lm3..sb + lm3 + l].as_chunks::<2>();
                let (x4r, _) = src_re[sb + lm4..sb + lm4 + l].as_chunks::<2>();
                let (x4i, _) = src_im[sb + lm4..sb + lm4 + l].as_chunks::<2>();
                let (d0rs, rem) = dst_re[db..db + 5 * l].split_at_mut(l);
                let (d1rs, rem) = rem.split_at_mut(l);
                let (d2rs, rem) = rem.split_at_mut(l);
                let (d3rs, d4rs) = rem.split_at_mut(l);
                let (d0is, rem) = dst_im[db..db + 5 * l].split_at_mut(l);
                let (d1is, rem) = rem.split_at_mut(l);
                let (d2is, rem) = rem.split_at_mut(l);
                let (d3is, d4is) = rem.split_at_mut(l);
                let (d0r, _) = d0rs.as_chunks_mut::<2>();
                let (d1r, _) = d1rs.as_chunks_mut::<2>();
                let (d2r, _) = d2rs.as_chunks_mut::<2>();
                let (d3r, _) = d3rs.as_chunks_mut::<2>();
                let (d4r, _) = d4rs.as_chunks_mut::<2>();
                let (d0i, _) = d0is.as_chunks_mut::<2>();
                let (d1i, _) = d1is.as_chunks_mut::<2>();
                let (d2i, _) = d2is.as_chunks_mut::<2>();
                let (d3i, _) = d3is.as_chunks_mut::<2>();
                let (d4i, _) = d4is.as_chunks_mut::<2>();
                for j in 0..j_vec {
                    let (z1r, z1i) = cmul_twiddle_neon(
                        loadu_f64x2(&x1r[j]),
                        loadu_f64x2(&x1i[j]),
                        loadu_f64x2(&c1v[j]),
                        loadu_f64x2(&s1v[j]),
                        neg_one,
                    );
                    let (z2r, z2i) = cmul_twiddle_neon(
                        loadu_f64x2(&x2r[j]),
                        loadu_f64x2(&x2i[j]),
                        loadu_f64x2(&c2v[j]),
                        loadu_f64x2(&s2v[j]),
                        neg_one,
                    );
                    let (z3r, z3i) = cmul_twiddle_neon(
                        loadu_f64x2(&x3r[j]),
                        loadu_f64x2(&x3i[j]),
                        loadu_f64x2(&c3v[j]),
                        loadu_f64x2(&s3v[j]),
                        neg_one,
                    );
                    let (z4r, z4i) = cmul_twiddle_neon(
                        loadu_f64x2(&x4r[j]),
                        loadu_f64x2(&x4i[j]),
                        loadu_f64x2(&c4v[j]),
                        loadu_f64x2(&s4v[j]),
                        neg_one,
                    );
                    let y = butterfly5_neon(
                        loadu_f64x2(&x0r[j]),
                        loadu_f64x2(&x0i[j]),
                        z1r,
                        z1i,
                        z2r,
                        z2i,
                        z3r,
                        z3i,
                        z4r,
                        z4i,
                    );
                    storeu_f64x2(&mut d0r[j], y[0].0);
                    storeu_f64x2(&mut d0i[j], y[0].1);
                    storeu_f64x2(&mut d1r[j], y[1].0);
                    storeu_f64x2(&mut d1i[j], y[1].1);
                    storeu_f64x2(&mut d2r[j], y[2].0);
                    storeu_f64x2(&mut d2i[j], y[2].1);
                    storeu_f64x2(&mut d3r[j], y[3].0);
                    storeu_f64x2(&mut d3i[j], y[3].1);
                    storeu_f64x2(&mut d4r[j], y[4].0);
                    storeu_f64x2(&mut d4i[j], y[4].1);
                }
            }
        }
        _ => {}
    }

    if j_done < l {
        stockham_stage_1d_tail_scalar(stage, j_done, src_re, src_im, dst_re, dst_im);
    }
}

/// Dispatch `width`-column batched Split-Complex Stockham stage on NEON.
pub(super) fn stockham_stage_batched_neon(
    stage: &StageTwiddles,
    width: usize,
    src_re: &[f64],
    src_im: &[f64],
    dst_re: &mut [f64],
    dst_im: &mut [f64],
) {
    // SAFETY: Caller verified `has_neon()` before dispatching here.
    unsafe { stockham_stage_batched_neon_impl(stage, width, src_re, src_im, dst_re, dst_im) }
}

#[target_feature(enable = "neon")]
fn stockham_stage_batched_neon_impl(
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
    let c_vec = w / 2;
    let c_done = c_vec * 2;
    let neg_one = vdupq_n_f64(-1.0);

    match stage.radix {
        2 => {
            for q in 0..m {
                for j in 0..l {
                    let i0 = (l * q + j) * w;
                    let i1 = (l * q + lm + j) * w;
                    let o0 = (2 * l * q + j) * w;
                    let (x0r, _) = src_re[i0..i0 + w].as_chunks::<2>();
                    let (x0i, _) = src_im[i0..i0 + w].as_chunks::<2>();
                    let (x1r, _) = src_re[i1..i1 + w].as_chunks::<2>();
                    let (x1i, _) = src_im[i1..i1 + w].as_chunks::<2>();
                    let (dr0s, dr1s) = dst_re[o0..o0 + l * w + w].split_at_mut(l * w);
                    let (di0s, di1s) = dst_im[o0..o0 + l * w + w].split_at_mut(l * w);
                    let (d0r, _) = dr0s[..w].as_chunks_mut::<2>();
                    let (d1r, _) = dr1s[..w].as_chunks_mut::<2>();
                    let (d0i, _) = di0s[..w].as_chunks_mut::<2>();
                    let (d1i, _) = di1s[..w].as_chunks_mut::<2>();
                    if l == 1 {
                        for c in 0..c_vec {
                            let (y0, y1) = butterfly2_neon(
                                loadu_f64x2(&x0r[c]),
                                loadu_f64x2(&x0i[c]),
                                loadu_f64x2(&x1r[c]),
                                loadu_f64x2(&x1i[c]),
                            );
                            storeu_f64x2(&mut d0r[c], y0.0);
                            storeu_f64x2(&mut d0i[c], y0.1);
                            storeu_f64x2(&mut d1r[c], y1.0);
                            storeu_f64x2(&mut d1i[c], y1.1);
                        }
                    } else {
                        let c1 = vdupq_n_f64(stage.cos[j]);
                        let s1 = vdupq_n_f64(stage.sin[j]);
                        for c in 0..c_vec {
                            let (z1r, z1i) = cmul_twiddle_neon(
                                loadu_f64x2(&x1r[c]),
                                loadu_f64x2(&x1i[c]),
                                c1,
                                s1,
                                neg_one,
                            );
                            let (y0, y1) = butterfly2_neon(
                                loadu_f64x2(&x0r[c]),
                                loadu_f64x2(&x0i[c]),
                                z1r,
                                z1i,
                            );
                            storeu_f64x2(&mut d0r[c], y0.0);
                            storeu_f64x2(&mut d0i[c], y0.1);
                            storeu_f64x2(&mut d1r[c], y1.0);
                            storeu_f64x2(&mut d1i[c], y1.1);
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
                    let (x0r, _) = src_re[i0..i0 + w].as_chunks::<2>();
                    let (x0i, _) = src_im[i0..i0 + w].as_chunks::<2>();
                    let (x1r, _) = src_re[i1..i1 + w].as_chunks::<2>();
                    let (x1i, _) = src_im[i1..i1 + w].as_chunks::<2>();
                    let (x2r, _) = src_re[i2..i2 + w].as_chunks::<2>();
                    let (x2i, _) = src_im[i2..i2 + w].as_chunks::<2>();
                    let (dr0s, rem) = dst_re[o0..o0 + 2 * l * w + w].split_at_mut(l * w);
                    let (dr1s, dr2s) = rem.split_at_mut(l * w);
                    let (di0s, rem) = dst_im[o0..o0 + 2 * l * w + w].split_at_mut(l * w);
                    let (di1s, di2s) = rem.split_at_mut(l * w);
                    let (d0r, _) = dr0s[..w].as_chunks_mut::<2>();
                    let (d1r, _) = dr1s[..w].as_chunks_mut::<2>();
                    let (d2r, _) = dr2s[..w].as_chunks_mut::<2>();
                    let (d0i, _) = di0s[..w].as_chunks_mut::<2>();
                    let (d1i, _) = di1s[..w].as_chunks_mut::<2>();
                    let (d2i, _) = di2s[..w].as_chunks_mut::<2>();
                    if l == 1 {
                        for c in 0..c_vec {
                            let y = butterfly3_neon(
                                loadu_f64x2(&x0r[c]),
                                loadu_f64x2(&x0i[c]),
                                loadu_f64x2(&x1r[c]),
                                loadu_f64x2(&x1i[c]),
                                loadu_f64x2(&x2r[c]),
                                loadu_f64x2(&x2i[c]),
                            );
                            storeu_f64x2(&mut d0r[c], y[0].0);
                            storeu_f64x2(&mut d0i[c], y[0].1);
                            storeu_f64x2(&mut d1r[c], y[1].0);
                            storeu_f64x2(&mut d1i[c], y[1].1);
                            storeu_f64x2(&mut d2r[c], y[2].0);
                            storeu_f64x2(&mut d2i[c], y[2].1);
                        }
                    } else {
                        let (c1, s1) = (vdupq_n_f64(stage.cos[j]), vdupq_n_f64(stage.sin[j]));
                        let (c2, s2) =
                            (vdupq_n_f64(stage.cos[l + j]), vdupq_n_f64(stage.sin[l + j]));
                        for c in 0..c_vec {
                            let (z1r, z1i) = cmul_twiddle_neon(
                                loadu_f64x2(&x1r[c]),
                                loadu_f64x2(&x1i[c]),
                                c1,
                                s1,
                                neg_one,
                            );
                            let (z2r, z2i) = cmul_twiddle_neon(
                                loadu_f64x2(&x2r[c]),
                                loadu_f64x2(&x2i[c]),
                                c2,
                                s2,
                                neg_one,
                            );
                            let y = butterfly3_neon(
                                loadu_f64x2(&x0r[c]),
                                loadu_f64x2(&x0i[c]),
                                z1r,
                                z1i,
                                z2r,
                                z2i,
                            );
                            storeu_f64x2(&mut d0r[c], y[0].0);
                            storeu_f64x2(&mut d0i[c], y[0].1);
                            storeu_f64x2(&mut d1r[c], y[1].0);
                            storeu_f64x2(&mut d1i[c], y[1].1);
                            storeu_f64x2(&mut d2r[c], y[2].0);
                            storeu_f64x2(&mut d2i[c], y[2].1);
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
                    let (x0r, _) = src_re[i0..i0 + w].as_chunks::<2>();
                    let (x0i, _) = src_im[i0..i0 + w].as_chunks::<2>();
                    let (x1r, _) = src_re[i1..i1 + w].as_chunks::<2>();
                    let (x1i, _) = src_im[i1..i1 + w].as_chunks::<2>();
                    let (x2r, _) = src_re[i2..i2 + w].as_chunks::<2>();
                    let (x2i, _) = src_im[i2..i2 + w].as_chunks::<2>();
                    let (x3r, _) = src_re[i3..i3 + w].as_chunks::<2>();
                    let (x3i, _) = src_im[i3..i3 + w].as_chunks::<2>();
                    let (dr0s, rem) = dst_re[o0..o0 + 3 * l * w + w].split_at_mut(l * w);
                    let (dr1s, rem) = rem.split_at_mut(l * w);
                    let (dr2s, dr3s) = rem.split_at_mut(l * w);
                    let (di0s, rem) = dst_im[o0..o0 + 3 * l * w + w].split_at_mut(l * w);
                    let (di1s, rem) = rem.split_at_mut(l * w);
                    let (di2s, di3s) = rem.split_at_mut(l * w);
                    let (d0r, _) = dr0s[..w].as_chunks_mut::<2>();
                    let (d1r, _) = dr1s[..w].as_chunks_mut::<2>();
                    let (d2r, _) = dr2s[..w].as_chunks_mut::<2>();
                    let (d3r, _) = dr3s[..w].as_chunks_mut::<2>();
                    let (d0i, _) = di0s[..w].as_chunks_mut::<2>();
                    let (d1i, _) = di1s[..w].as_chunks_mut::<2>();
                    let (d2i, _) = di2s[..w].as_chunks_mut::<2>();
                    let (d3i, _) = di3s[..w].as_chunks_mut::<2>();
                    if l == 1 {
                        for c in 0..c_vec {
                            let y = butterfly4_neon(
                                loadu_f64x2(&x0r[c]),
                                loadu_f64x2(&x0i[c]),
                                loadu_f64x2(&x1r[c]),
                                loadu_f64x2(&x1i[c]),
                                loadu_f64x2(&x2r[c]),
                                loadu_f64x2(&x2i[c]),
                                loadu_f64x2(&x3r[c]),
                                loadu_f64x2(&x3i[c]),
                            );
                            storeu_f64x2(&mut d0r[c], y[0].0);
                            storeu_f64x2(&mut d0i[c], y[0].1);
                            storeu_f64x2(&mut d1r[c], y[1].0);
                            storeu_f64x2(&mut d1i[c], y[1].1);
                            storeu_f64x2(&mut d2r[c], y[2].0);
                            storeu_f64x2(&mut d2i[c], y[2].1);
                            storeu_f64x2(&mut d3r[c], y[3].0);
                            storeu_f64x2(&mut d3i[c], y[3].1);
                        }
                    } else {
                        let (c1, s1) = (vdupq_n_f64(stage.cos[j]), vdupq_n_f64(stage.sin[j]));
                        let (c2, s2) =
                            (vdupq_n_f64(stage.cos[l + j]), vdupq_n_f64(stage.sin[l + j]));
                        let (c3, s3) = (
                            vdupq_n_f64(stage.cos[2 * l + j]),
                            vdupq_n_f64(stage.sin[2 * l + j]),
                        );
                        for c in 0..c_vec {
                            let (z1r, z1i) = cmul_twiddle_neon(
                                loadu_f64x2(&x1r[c]),
                                loadu_f64x2(&x1i[c]),
                                c1,
                                s1,
                                neg_one,
                            );
                            let (z2r, z2i) = cmul_twiddle_neon(
                                loadu_f64x2(&x2r[c]),
                                loadu_f64x2(&x2i[c]),
                                c2,
                                s2,
                                neg_one,
                            );
                            let (z3r, z3i) = cmul_twiddle_neon(
                                loadu_f64x2(&x3r[c]),
                                loadu_f64x2(&x3i[c]),
                                c3,
                                s3,
                                neg_one,
                            );
                            let y = butterfly4_neon(
                                loadu_f64x2(&x0r[c]),
                                loadu_f64x2(&x0i[c]),
                                z1r,
                                z1i,
                                z2r,
                                z2i,
                                z3r,
                                z3i,
                            );
                            storeu_f64x2(&mut d0r[c], y[0].0);
                            storeu_f64x2(&mut d0i[c], y[0].1);
                            storeu_f64x2(&mut d1r[c], y[1].0);
                            storeu_f64x2(&mut d1i[c], y[1].1);
                            storeu_f64x2(&mut d2r[c], y[2].0);
                            storeu_f64x2(&mut d2i[c], y[2].1);
                            storeu_f64x2(&mut d3r[c], y[3].0);
                            storeu_f64x2(&mut d3i[c], y[3].1);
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
                    let (x0r, _) = src_re[i0..i0 + w].as_chunks::<2>();
                    let (x0i, _) = src_im[i0..i0 + w].as_chunks::<2>();
                    let (x1r, _) = src_re[i1..i1 + w].as_chunks::<2>();
                    let (x1i, _) = src_im[i1..i1 + w].as_chunks::<2>();
                    let (x2r, _) = src_re[i2..i2 + w].as_chunks::<2>();
                    let (x2i, _) = src_im[i2..i2 + w].as_chunks::<2>();
                    let (x3r, _) = src_re[i3..i3 + w].as_chunks::<2>();
                    let (x3i, _) = src_im[i3..i3 + w].as_chunks::<2>();
                    let (x4r, _) = src_re[i4..i4 + w].as_chunks::<2>();
                    let (x4i, _) = src_im[i4..i4 + w].as_chunks::<2>();
                    let (dr0s, rem) = dst_re[o0..o0 + 4 * l * w + w].split_at_mut(l * w);
                    let (dr1s, rem) = rem.split_at_mut(l * w);
                    let (dr2s, rem) = rem.split_at_mut(l * w);
                    let (dr3s, dr4s) = rem.split_at_mut(l * w);
                    let (di0s, rem) = dst_im[o0..o0 + 4 * l * w + w].split_at_mut(l * w);
                    let (di1s, rem) = rem.split_at_mut(l * w);
                    let (di2s, rem) = rem.split_at_mut(l * w);
                    let (di3s, di4s) = rem.split_at_mut(l * w);
                    let (d0r, _) = dr0s[..w].as_chunks_mut::<2>();
                    let (d1r, _) = dr1s[..w].as_chunks_mut::<2>();
                    let (d2r, _) = dr2s[..w].as_chunks_mut::<2>();
                    let (d3r, _) = dr3s[..w].as_chunks_mut::<2>();
                    let (d4r, _) = dr4s[..w].as_chunks_mut::<2>();
                    let (d0i, _) = di0s[..w].as_chunks_mut::<2>();
                    let (d1i, _) = di1s[..w].as_chunks_mut::<2>();
                    let (d2i, _) = di2s[..w].as_chunks_mut::<2>();
                    let (d3i, _) = di3s[..w].as_chunks_mut::<2>();
                    let (d4i, _) = di4s[..w].as_chunks_mut::<2>();
                    if l == 1 {
                        for c in 0..c_vec {
                            let y = butterfly5_neon(
                                loadu_f64x2(&x0r[c]),
                                loadu_f64x2(&x0i[c]),
                                loadu_f64x2(&x1r[c]),
                                loadu_f64x2(&x1i[c]),
                                loadu_f64x2(&x2r[c]),
                                loadu_f64x2(&x2i[c]),
                                loadu_f64x2(&x3r[c]),
                                loadu_f64x2(&x3i[c]),
                                loadu_f64x2(&x4r[c]),
                                loadu_f64x2(&x4i[c]),
                            );
                            storeu_f64x2(&mut d0r[c], y[0].0);
                            storeu_f64x2(&mut d0i[c], y[0].1);
                            storeu_f64x2(&mut d1r[c], y[1].0);
                            storeu_f64x2(&mut d1i[c], y[1].1);
                            storeu_f64x2(&mut d2r[c], y[2].0);
                            storeu_f64x2(&mut d2i[c], y[2].1);
                            storeu_f64x2(&mut d3r[c], y[3].0);
                            storeu_f64x2(&mut d3i[c], y[3].1);
                            storeu_f64x2(&mut d4r[c], y[4].0);
                            storeu_f64x2(&mut d4i[c], y[4].1);
                        }
                    } else {
                        let (c1, s1) = (vdupq_n_f64(stage.cos[j]), vdupq_n_f64(stage.sin[j]));
                        let (c2, s2) =
                            (vdupq_n_f64(stage.cos[l + j]), vdupq_n_f64(stage.sin[l + j]));
                        let (c3, s3) = (
                            vdupq_n_f64(stage.cos[2 * l + j]),
                            vdupq_n_f64(stage.sin[2 * l + j]),
                        );
                        let (c4, s4) = (
                            vdupq_n_f64(stage.cos[3 * l + j]),
                            vdupq_n_f64(stage.sin[3 * l + j]),
                        );
                        for c in 0..c_vec {
                            let (z1r, z1i) = cmul_twiddle_neon(
                                loadu_f64x2(&x1r[c]),
                                loadu_f64x2(&x1i[c]),
                                c1,
                                s1,
                                neg_one,
                            );
                            let (z2r, z2i) = cmul_twiddle_neon(
                                loadu_f64x2(&x2r[c]),
                                loadu_f64x2(&x2i[c]),
                                c2,
                                s2,
                                neg_one,
                            );
                            let (z3r, z3i) = cmul_twiddle_neon(
                                loadu_f64x2(&x3r[c]),
                                loadu_f64x2(&x3i[c]),
                                c3,
                                s3,
                                neg_one,
                            );
                            let (z4r, z4i) = cmul_twiddle_neon(
                                loadu_f64x2(&x4r[c]),
                                loadu_f64x2(&x4i[c]),
                                c4,
                                s4,
                                neg_one,
                            );
                            let y = butterfly5_neon(
                                loadu_f64x2(&x0r[c]),
                                loadu_f64x2(&x0i[c]),
                                z1r,
                                z1i,
                                z2r,
                                z2i,
                                z3r,
                                z3i,
                                z4r,
                                z4i,
                            );
                            storeu_f64x2(&mut d0r[c], y[0].0);
                            storeu_f64x2(&mut d0i[c], y[0].1);
                            storeu_f64x2(&mut d1r[c], y[1].0);
                            storeu_f64x2(&mut d1i[c], y[1].1);
                            storeu_f64x2(&mut d2r[c], y[2].0);
                            storeu_f64x2(&mut d2i[c], y[2].1);
                            storeu_f64x2(&mut d3r[c], y[3].0);
                            storeu_f64x2(&mut d3i[c], y[3].1);
                            storeu_f64x2(&mut d4r[c], y[4].0);
                            storeu_f64x2(&mut d4i[c], y[4].1);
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

/// Paired `2 x 2` NEON split-complex tile transpose with exact scalar tail.
#[allow(
    clippy::too_many_arguments,
    reason = "Paired split-complex strided tile transpose takes real and imaginary planes with strides and dimensions."
)]
pub(super) fn transpose_split_neon(
    src_re: &[f64],
    src_im: &[f64],
    src_stride: usize,
    dst_re: &mut [f64],
    dst_im: &mut [f64],
    dst_stride: usize,
    nrows: usize,
    ncols: usize,
) {
    // SAFETY: Caller verified `has_neon()` before dispatching here.
    unsafe {
        transpose_split_neon_impl(
            src_re, src_im, src_stride, dst_re, dst_im, dst_stride, nrows, ncols,
        );
    }
}

#[target_feature(enable = "neon")]
#[allow(
    clippy::too_many_arguments,
    reason = "Paired split-complex strided tile transpose takes real and imaginary planes with strides and dimensions."
)]
fn transpose_split_neon_impl(
    src_re: &[f64],
    src_im: &[f64],
    src_stride: usize,
    dst_re: &mut [f64],
    dst_im: &mut [f64],
    dst_stride: usize,
    nrows: usize,
    ncols: usize,
) {
    let r_end = (nrows / 2) * 2;
    let c_end = (ncols / 2) * 2;

    let mut r = 0_usize;
    while r < r_end {
        let mut c = 0_usize;
        while c < c_end {
            let off0 = r * src_stride + c;
            let off1 = (r + 1) * src_stride + c;
            let (r0, _) = src_re[off0..off0 + 2].as_chunks::<2>();
            let (r1, _) = src_re[off1..off1 + 2].as_chunks::<2>();
            let (i0, _) = src_im[off0..off0 + 2].as_chunks::<2>();
            let (i1, _) = src_im[off1..off1 + 2].as_chunks::<2>();
            let (vr0, vr1) = (loadu_f64x2(&r0[0]), loadu_f64x2(&r1[0]));
            let (vi0, vi1) = (loadu_f64x2(&i0[0]), loadu_f64x2(&i1[0]));

            let do0 = c * dst_stride + r;
            let do1 = (c + 1) * dst_stride + r;
            let (dr0, _) = dst_re[do0..do0 + 2].as_chunks_mut::<2>();
            let (dr1, _) = dst_re[do1..do1 + 2].as_chunks_mut::<2>();
            let (di0, _) = dst_im[do0..do0 + 2].as_chunks_mut::<2>();
            let (di1, _) = dst_im[do1..do1 + 2].as_chunks_mut::<2>();
            storeu_f64x2(&mut dr0[0], vtrn1q_f64(vr0, vr1));
            storeu_f64x2(&mut dr1[0], vtrn2q_f64(vr0, vr1));
            storeu_f64x2(&mut di0[0], vtrn1q_f64(vi0, vi1));
            storeu_f64x2(&mut di1[0], vtrn2q_f64(vi0, vi1));
            c += 2;
        }
        for col in c_end..ncols {
            for k in 0..2 {
                let s_idx = (r + k) * src_stride + col;
                let d_idx = col * dst_stride + (r + k);
                dst_re[d_idx] = src_re[s_idx];
                dst_im[d_idx] = src_im[s_idx];
            }
        }
        r += 2;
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

/// NEON pointwise complex multiply `(a_re + i a_im) * (b_re + i b_im)`.
pub(super) fn pointwise_mul_split_neon(
    a_re: &[f64],
    a_im: &[f64],
    b_re: &[f64],
    b_im: &[f64],
    out_re: &mut [f64],
    out_im: &mut [f64],
) {
    // SAFETY: Caller verified `has_neon()` before dispatching here.
    unsafe { pointwise_mul_split_neon_impl(a_re, a_im, b_re, b_im, out_re, out_im) }
}

#[target_feature(enable = "neon")]
fn pointwise_mul_split_neon_impl(
    a_re: &[f64],
    a_im: &[f64],
    b_re: &[f64],
    b_im: &[f64],
    out_re: &mut [f64],
    out_im: &mut [f64],
) {
    let neg_one = vdupq_n_f64(-1.0);
    let (ar_c, ar_t) = a_re.as_chunks::<2>();
    let (ai_c, ai_t) = a_im.as_chunks::<2>();
    let (br_c, br_t) = b_re.as_chunks::<2>();
    let (bi_c, bi_t) = b_im.as_chunks::<2>();
    let (or_c, or_t) = out_re.as_chunks_mut::<2>();
    let (oi_c, oi_t) = out_im.as_chunks_mut::<2>();
    for i in 0..or_c.len() {
        let ar = loadu_f64x2(&ar_c[i]);
        let ai = loadu_f64x2(&ai_c[i]);
        let br = loadu_f64x2(&br_c[i]);
        let bi = loadu_f64x2(&bi_c[i]);
        let rr = vfmaq_f64(vmulq_f64(vmulq_f64(neg_one, ai), bi), ar, br);
        let ri = vfmaq_f64(vmulq_f64(ai, br), ar, bi);
        storeu_f64x2(&mut or_c[i], rr);
        storeu_f64x2(&mut oi_c[i], ri);
    }
    for i in 0..or_t.len() {
        let (ar, ai, br, bi) = (ar_t[i], ai_t[i], br_t[i], bi_t[i]);
        or_t[i] = ar.mul_add(br, -ai * bi);
        oi_t[i] = ar.mul_add(bi, ai * br);
    }
}

/// NEON in-place slice scaling `buf[i] *= alpha`.
pub(super) fn scale_in_place_neon(buf: &mut [f64], alpha: f64) {
    // SAFETY: Caller verified `has_neon()` before dispatching here.
    unsafe { scale_in_place_neon_impl(buf, alpha) }
}

#[target_feature(enable = "neon")]
fn scale_in_place_neon_impl(buf: &mut [f64], alpha: f64) {
    let va = vdupq_n_f64(alpha);
    let (chunks, tail) = buf.as_chunks_mut::<2>();
    for blk in chunks {
        storeu_f64x2(blk, vmulq_f64(loadu_f64x2(blk), va));
    }
    for v in tail {
        *v *= alpha;
    }
}

/// NEON pair deinterleave `src[2*m] -> out_re[m]`, `src[2*m+1] -> out_im[m]`.
pub(super) fn deinterleave_pairs_neon(src: &[f64], out_re: &mut [f64], out_im: &mut [f64]) {
    // SAFETY: Caller verified `has_neon()` before dispatching here.
    unsafe { deinterleave_pairs_neon_impl(src, out_re, out_im) }
}

#[target_feature(enable = "neon")]
fn deinterleave_pairs_neon_impl(src: &[f64], out_re: &mut [f64], out_im: &mut [f64]) {
    let (sr_c, sr_t) = src.as_chunks::<4>();
    let (or_c, or_t) = out_re.as_chunks_mut::<2>();
    let (oi_c, oi_t) = out_im.as_chunks_mut::<2>();
    for i in 0..or_c.len() {
        let (p, _) = sr_c[i].as_chunks::<2>();
        let v0 = loadu_f64x2(&p[0]);
        let v1 = loadu_f64x2(&p[1]);
        storeu_f64x2(&mut or_c[i], vtrn1q_f64(v0, v1));
        storeu_f64x2(&mut oi_c[i], vtrn2q_f64(v0, v1));
    }
    for m in 0..or_t.len() {
        or_t[m] = sr_t[2 * m];
        oi_t[m] = sr_t[2 * m + 1];
    }
}

/// NEON scaled pair interleave `dst[2*m] = beta * in_re[m]`, `dst[2*m+1] = beta * in_im[m]`.
pub(super) fn interleave_pairs_scaled_neon(
    in_re: &[f64],
    in_im: &[f64],
    beta: f64,
    dst: &mut [f64],
) {
    // SAFETY: Caller verified `has_neon()` before dispatching here.
    unsafe { interleave_pairs_scaled_neon_impl(in_re, in_im, beta, dst) }
}

#[target_feature(enable = "neon")]
fn interleave_pairs_scaled_neon_impl(in_re: &[f64], in_im: &[f64], beta: f64, dst: &mut [f64]) {
    let vb = vdupq_n_f64(beta);
    let (ir_c, ir_t) = in_re.as_chunks::<2>();
    let (ii_c, ii_t) = in_im.as_chunks::<2>();
    let (d_c, d_t) = dst.as_chunks_mut::<4>();
    for i in 0..ir_c.len() {
        let re = vmulq_f64(loadu_f64x2(&ir_c[i]), vb);
        let im = vmulq_f64(loadu_f64x2(&ii_c[i]), vb);
        let (p, _) = d_c[i].as_chunks_mut::<2>();
        storeu_f64x2(&mut p[0], vtrn1q_f64(re, im));
        storeu_f64x2(&mut p[1], vtrn2q_f64(re, im));
    }
    for m in 0..ir_t.len() {
        d_t[2 * m] = beta * ir_t[m];
        d_t[2 * m + 1] = beta * ii_t[m];
    }
}
