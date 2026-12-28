//! Quarantined `aarch64` NEON (`ASIMD`, `V = 2`) `2 x 2` tile transpose, `2`-column `ColMajor`
//! gather/scatter+scale, Bailey Step-2 hardware-FMA twiddle recurrence, pointwise complex multiply,
//! scaling, and pair deinterleave/interleave kernels.

#![allow(
    unsafe_code,
    reason = "Quarantined runtime-checked aarch64 NEON tile, gather/scatter, and Bailey twiddle kernels."
)]

use core::arch::aarch64::{vdupq_n_f64, vfmaq_f64, vmulq_f64, vtrn1q_f64, vtrn2q_f64};

use super::aarch64_neon::{cmul_twiddle_neon, loadu_f64x2, storeu_f64x2};
use crate::stockham::bailey_twiddle_step_range_scalar;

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
            storeu_f64x2(&mut dr0[0], vtrn1q_f64(vr0, vr1));
            let (dr1, _) = dst_re[do1..do1 + 2].as_chunks_mut::<2>();
            storeu_f64x2(&mut dr1[0], vtrn2q_f64(vr0, vr1));
            let (di0, _) = dst_im[do0..do0 + 2].as_chunks_mut::<2>();
            storeu_f64x2(&mut di0[0], vtrn1q_f64(vi0, vi1));
            let (di1, _) = dst_im[do1..do1 + 2].as_chunks_mut::<2>();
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

/// Single-plane `2 x 2` NEON gather from 2 contiguous columns into row-major `(n, 2)` `dst`.
pub(super) fn gather_cols_2_neon(cols: [&[f64]; 2], dst: &mut [f64]) {
    // SAFETY: Caller verified `has_neon()` before dispatching here.
    unsafe { gather_cols_2_neon_impl(cols, dst) }
}

#[target_feature(enable = "neon")]
fn gather_cols_2_neon_impl(cols: [&[f64]; 2], dst: &mut [f64]) {
    let n = cols[0].len();
    let r_vec = n / 2;
    let r_done = r_vec * 2;
    let (c0, _) = cols[0].as_chunks::<2>();
    let (c1, _) = cols[1].as_chunks::<2>();
    let (d_chunks, _) = dst[..n * 2].as_chunks_mut::<2>();

    for blk in 0..r_vec {
        let v0 = loadu_f64x2(&c0[blk]);
        let v1 = loadu_f64x2(&c1[blk]);
        storeu_f64x2(&mut d_chunks[2 * blk], vtrn1q_f64(v0, v1));
        storeu_f64x2(&mut d_chunks[2 * blk + 1], vtrn2q_f64(v0, v1));
    }
    for r in r_done..n {
        dst[2 * r] = cols[0][r];
        dst[2 * r + 1] = cols[1][r];
    }
}

/// Single-plane `2 x 2` NEON scatter from row-major `(n, 2)` `src` into 2 contiguous columns
/// with fused `alpha` scaling (`0`-ULP identical to `scale_in_place` + scatter).
pub(super) fn scatter_cols_2_scaled_neon(src: &[f64], alpha: f64, cols: &mut [&mut [f64]; 2]) {
    // SAFETY: Caller verified `has_neon()` before dispatching here.
    unsafe { scatter_cols_2_scaled_neon_impl(src, alpha, cols) }
}

#[target_feature(enable = "neon")]
fn scatter_cols_2_scaled_neon_impl(src: &[f64], alpha: f64, cols: &mut [&mut [f64]; 2]) {
    let n = cols[0].len();
    let r_vec = n / 2;
    let r_done = r_vec * 2;
    let (s_chunks, _) = src[..n * 2].as_chunks::<2>();

    {
        let [col0, col1] = &mut *cols;
        let (c0, _) = col0.as_chunks_mut::<2>();
        let (c1, _) = col1.as_chunks_mut::<2>();

        if alpha == 1.0 {
            for blk in 0..r_vec {
                let v0 = loadu_f64x2(&s_chunks[2 * blk]);
                let v1 = loadu_f64x2(&s_chunks[2 * blk + 1]);
                storeu_f64x2(&mut c0[blk], vtrn1q_f64(v0, v1));
                storeu_f64x2(&mut c1[blk], vtrn2q_f64(v0, v1));
            }
        } else {
            let va = vdupq_n_f64(alpha);
            for blk in 0..r_vec {
                let v0 = vmulq_f64(loadu_f64x2(&s_chunks[2 * blk]), va);
                let v1 = vmulq_f64(loadu_f64x2(&s_chunks[2 * blk + 1]), va);
                storeu_f64x2(&mut c0[blk], vtrn1q_f64(v0, v1));
                storeu_f64x2(&mut c1[blk], vtrn2q_f64(v0, v1));
            }
        }
    }

    if alpha == 1.0 {
        for r in r_done..n {
            cols[0][r] = src[2 * r];
            cols[1][r] = src[2 * r + 1];
        }
    } else {
        for r in r_done..n {
            cols[0][r] = src[2 * r] * alpha;
            cols[1][r] = src[2 * r + 1] * alpha;
        }
    }
}

/// NEON Bailey Step-2 twiddle recurrence and modulation across `nrows` rows (`0`-ULP
/// identical to `bailey_twiddle_step_scalar`).
#[allow(
    clippy::too_many_arguments,
    reason = "Bailey step-2 twiddle recurrence updates cur_c/cur_s and modulates nrows rows of split-complex strip data."
)]
pub(super) fn bailey_twiddle_step_neon(
    width: usize,
    step_cos: &[f64],
    step_sin: &[f64],
    cur_c: &mut [f64],
    cur_s: &mut [f64],
    data_re: &mut [f64],
    data_im: &mut [f64],
    data_stride: usize,
    nrows: usize,
) {
    // SAFETY: Caller verified `has_neon()` before dispatching here.
    unsafe {
        bailey_twiddle_step_neon_impl(
            width,
            step_cos,
            step_sin,
            cur_c,
            cur_s,
            data_re,
            data_im,
            data_stride,
            nrows,
        );
    }
}

#[target_feature(enable = "neon")]
#[allow(
    clippy::too_many_arguments,
    reason = "Bailey step-2 twiddle recurrence updates cur_c/cur_s and modulates nrows rows of split-complex strip data."
)]
fn bailey_twiddle_step_neon_impl(
    width: usize,
    step_cos: &[f64],
    step_sin: &[f64],
    cur_c: &mut [f64],
    cur_s: &mut [f64],
    data_re: &mut [f64],
    data_im: &mut [f64],
    data_stride: usize,
    nrows: usize,
) {
    let c_vec = width / 2;
    let c_done = c_vec * 2;
    let neg_one = vdupq_n_f64(-1.0);
    let (sc_v, _) = step_cos[..width].as_chunks::<2>();
    let (ss_v, _) = step_sin[..width].as_chunks::<2>();
    let (cc_v, _) = cur_c[..width].as_chunks_mut::<2>();
    let (cs_v, _) = cur_s[..width].as_chunks_mut::<2>();

    for blk in 0..c_vec {
        let sc = loadu_f64x2(&sc_v[blk]);
        let ss = loadu_f64x2(&ss_v[blk]);
        let mut cc = loadu_f64x2(&cc_v[blk]);
        let mut cs = loadu_f64x2(&cs_v[blk]);
        let c_off = blk * 2;

        for r in 0..nrows {
            if r > 0 {
                let next_c = vfmaq_f64(vmulq_f64(vmulq_f64(neg_one, cs), ss), cc, sc);
                let next_s = vfmaq_f64(vmulq_f64(cs, sc), cc, ss);
                cc = next_c;
                cs = next_s;
            }
            let off = r * data_stride + c_off;
            let (dr, _) = data_re[off..off + 2].as_chunks_mut::<2>();
            let (di, _) = data_im[off..off + 2].as_chunks_mut::<2>();
            let (zr, zi) =
                cmul_twiddle_neon(loadu_f64x2(&dr[0]), loadu_f64x2(&di[0]), cc, cs, neg_one);
            storeu_f64x2(&mut dr[0], zr);
            storeu_f64x2(&mut di[0], zi);
        }
        storeu_f64x2(&mut cc_v[blk], cc);
        storeu_f64x2(&mut cs_v[blk], cs);
    }

    if c_done < width {
        bailey_twiddle_step_range_scalar(
            c_done,
            width,
            step_cos,
            step_sin,
            cur_c,
            cur_s,
            data_re,
            data_im,
            data_stride,
            nrows,
        );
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
