//! Quarantined `x86_64` AVX-512 (`avx512f + avx512dq + avx512vl + fma`, `V = 8`) fixed-immediate
//! `8 x 8` tile transpose, `8`-column `ColMajor` gather/scatter+scale, Bailey Step-2 hardware-FMA
//! twiddle recurrence, pointwise complex multiply, scaling, and pair deinterleave/interleave kernels.
//!
//! Uses **exclusively** `_mm512_{loadu,storeu,set1,setzero,add,sub,mul,fmadd,unpacklo,unpackhi}_pd`
//! and `_mm512_shuffle_f64x2::<IMM8>` (zero `_mm512_permutexvar_pd`, zero `_mm512_cvtps_pd`,
//! zero masked loads/stores) so `miri-avx512` passes 100% under `-Zmiri-strict-provenance`.

#![allow(
    unsafe_code,
    reason = "Quarantined runtime-checked x86_64 AVX-512F+DQ+VL+FMA tile, gather/scatter, and Bailey twiddle kernels verified under miri-avx512."
)]

use std::arch::x86_64::{
    __m512d, _mm512_fmadd_pd, _mm512_mul_pd, _mm512_set1_pd, _mm512_setzero_pd,
    _mm512_shuffle_f64x2, _mm512_unpackhi_pd, _mm512_unpacklo_pd,
};

use super::x86_avx512::{cmul_twiddle_avx512, loadu_pd8, storeu_pd8, transpose8_f64};
use crate::stockham::bailey_twiddle_step_range_scalar;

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

/// Single-plane `8 x 8` AVX-512 gather from 8 contiguous columns into row-major `(n, 8)` `dst`.
pub(super) fn gather_cols_8_avx512(cols: [&[f64]; 8], dst: &mut [f64]) {
    // SAFETY: Caller verified `has_avx512()` before dispatching here.
    unsafe { gather_cols_8_avx512_impl(cols, dst) }
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl,fma")]
fn gather_cols_8_avx512_impl(cols: [&[f64]; 8], dst: &mut [f64]) {
    let n = cols[0].len();
    let r_vec = n / 8;
    let r_done = r_vec * 8;
    let (c0, _) = cols[0].as_chunks::<8>();
    let (c1, _) = cols[1].as_chunks::<8>();
    let (c2, _) = cols[2].as_chunks::<8>();
    let (c3, _) = cols[3].as_chunks::<8>();
    let (c4, _) = cols[4].as_chunks::<8>();
    let (c5, _) = cols[5].as_chunks::<8>();
    let (c6, _) = cols[6].as_chunks::<8>();
    let (c7, _) = cols[7].as_chunks::<8>();
    let (d_chunks, _) = dst[..n * 8].as_chunks_mut::<8>();

    for blk in 0..r_vec {
        let t = transpose8_f64([
            loadu_pd8(&c0[blk]),
            loadu_pd8(&c1[blk]),
            loadu_pd8(&c2[blk]),
            loadu_pd8(&c3[blk]),
            loadu_pd8(&c4[blk]),
            loadu_pd8(&c5[blk]),
            loadu_pd8(&c6[blk]),
            loadu_pd8(&c7[blk]),
        ]);
        let d = 8 * blk;
        for k in 0..8 {
            storeu_pd8(&mut d_chunks[d + k], t[k]);
        }
    }
    for r in r_done..n {
        let row = &mut dst[r * 8..r * 8 + 8];
        for (slot, col) in row.iter_mut().zip(cols.iter()) {
            *slot = col[r];
        }
    }
}

/// Single-plane `8 x 8` AVX-512 scatter from row-major `(n, 8)` `src` into 8 contiguous columns
/// with fused `alpha` scaling (`0`-ULP identical to `scale_in_place` + scatter).
pub(super) fn scatter_cols_8_scaled_avx512(src: &[f64], alpha: f64, cols: &mut [&mut [f64]; 8]) {
    // SAFETY: Caller verified `has_avx512()` before dispatching here.
    unsafe { scatter_cols_8_scaled_avx512_impl(src, alpha, cols) }
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl,fma")]
fn scatter_cols_8_scaled_avx512_impl(src: &[f64], alpha: f64, cols: &mut [&mut [f64]; 8]) {
    let n = cols[0].len();
    let r_vec = n / 8;
    let r_done = r_vec * 8;
    let (s_chunks, _) = src[..n * 8].as_chunks::<8>();

    {
        let [col0, col1, col2, col3, col4, col5, col6, col7] = &mut *cols;
        let (c0, _) = col0.as_chunks_mut::<8>();
        let (c1, _) = col1.as_chunks_mut::<8>();
        let (c2, _) = col2.as_chunks_mut::<8>();
        let (c3, _) = col3.as_chunks_mut::<8>();
        let (c4, _) = col4.as_chunks_mut::<8>();
        let (c5, _) = col5.as_chunks_mut::<8>();
        let (c6, _) = col6.as_chunks_mut::<8>();
        let (c7, _) = col7.as_chunks_mut::<8>();

        if alpha == 1.0 {
            for blk in 0..r_vec {
                let s = 8 * blk;
                let t = transpose8_f64([
                    loadu_pd8(&s_chunks[s]),
                    loadu_pd8(&s_chunks[s + 1]),
                    loadu_pd8(&s_chunks[s + 2]),
                    loadu_pd8(&s_chunks[s + 3]),
                    loadu_pd8(&s_chunks[s + 4]),
                    loadu_pd8(&s_chunks[s + 5]),
                    loadu_pd8(&s_chunks[s + 6]),
                    loadu_pd8(&s_chunks[s + 7]),
                ]);
                storeu_pd8(&mut c0[blk], t[0]);
                storeu_pd8(&mut c1[blk], t[1]);
                storeu_pd8(&mut c2[blk], t[2]);
                storeu_pd8(&mut c3[blk], t[3]);
                storeu_pd8(&mut c4[blk], t[4]);
                storeu_pd8(&mut c5[blk], t[5]);
                storeu_pd8(&mut c6[blk], t[6]);
                storeu_pd8(&mut c7[blk], t[7]);
            }
        } else {
            let va = _mm512_set1_pd(alpha);
            for blk in 0..r_vec {
                let s = 8 * blk;
                let t = transpose8_f64([
                    _mm512_mul_pd(loadu_pd8(&s_chunks[s]), va),
                    _mm512_mul_pd(loadu_pd8(&s_chunks[s + 1]), va),
                    _mm512_mul_pd(loadu_pd8(&s_chunks[s + 2]), va),
                    _mm512_mul_pd(loadu_pd8(&s_chunks[s + 3]), va),
                    _mm512_mul_pd(loadu_pd8(&s_chunks[s + 4]), va),
                    _mm512_mul_pd(loadu_pd8(&s_chunks[s + 5]), va),
                    _mm512_mul_pd(loadu_pd8(&s_chunks[s + 6]), va),
                    _mm512_mul_pd(loadu_pd8(&s_chunks[s + 7]), va),
                ]);
                storeu_pd8(&mut c0[blk], t[0]);
                storeu_pd8(&mut c1[blk], t[1]);
                storeu_pd8(&mut c2[blk], t[2]);
                storeu_pd8(&mut c3[blk], t[3]);
                storeu_pd8(&mut c4[blk], t[4]);
                storeu_pd8(&mut c5[blk], t[5]);
                storeu_pd8(&mut c6[blk], t[6]);
                storeu_pd8(&mut c7[blk], t[7]);
            }
        }
    }

    if alpha == 1.0 {
        for r in r_done..n {
            let row = &src[r * 8..r * 8 + 8];
            for (col, &val) in cols.iter_mut().zip(row.iter()) {
                col[r] = val;
            }
        }
    } else {
        for r in r_done..n {
            let row = &src[r * 8..r * 8 + 8];
            for (col, &val) in cols.iter_mut().zip(row.iter()) {
                col[r] = val * alpha;
            }
        }
    }
}

/// AVX-512 Bailey Step-2 twiddle recurrence and modulation across `nrows` rows (`0`-ULP
/// identical to `bailey_twiddle_step_scalar`, zero soft-float `fma()` calls).
#[allow(
    clippy::too_many_arguments,
    reason = "Bailey step-2 twiddle recurrence updates cur_c/cur_s and modulates nrows rows of split-complex strip data."
)]
pub(super) fn bailey_twiddle_step_avx512(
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
    // SAFETY: Caller verified `has_avx512()` before dispatching here.
    unsafe {
        bailey_twiddle_step_avx512_impl(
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

#[target_feature(enable = "avx512f,avx512dq,avx512vl,fma")]
#[allow(
    clippy::too_many_arguments,
    reason = "Bailey step-2 twiddle recurrence updates cur_c/cur_s and modulates nrows rows of split-complex strip data."
)]
fn bailey_twiddle_step_avx512_impl(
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
    let c_vec = width / 8;
    let c_done = c_vec * 8;
    let neg_one = _mm512_set1_pd(-1.0);
    let (sc_v, _) = step_cos[..width].as_chunks::<8>();
    let (ss_v, _) = step_sin[..width].as_chunks::<8>();
    let (cc_v, _) = cur_c[..width].as_chunks_mut::<8>();
    let (cs_v, _) = cur_s[..width].as_chunks_mut::<8>();

    for blk in 0..c_vec {
        let sc = loadu_pd8(&sc_v[blk]);
        let ss = loadu_pd8(&ss_v[blk]);
        let mut cc = loadu_pd8(&cc_v[blk]);
        let mut cs = loadu_pd8(&cs_v[blk]);
        let c_off = blk * 8;

        for r in 0..nrows {
            if r > 0 {
                let next_c = _mm512_fmadd_pd(cc, sc, _mm512_mul_pd(_mm512_mul_pd(neg_one, cs), ss));
                let next_s = _mm512_fmadd_pd(cc, ss, _mm512_mul_pd(cs, sc));
                cc = next_c;
                cs = next_s;
            }
            let off = r * data_stride + c_off;
            let (dr, _) = data_re[off..off + 8].as_chunks_mut::<8>();
            let (di, _) = data_im[off..off + 8].as_chunks_mut::<8>();
            let (zr, zi) =
                cmul_twiddle_avx512(loadu_pd8(&dr[0]), loadu_pd8(&di[0]), cc, cs, neg_one);
            storeu_pd8(&mut dr[0], zr);
            storeu_pd8(&mut di[0], zi);
        }
        storeu_pd8(&mut cc_v[blk], cc);
        storeu_pd8(&mut cs_v[blk], cs);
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
