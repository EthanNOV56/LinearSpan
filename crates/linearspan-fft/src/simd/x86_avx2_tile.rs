//! Quarantined `x86_64` AVX2+FMA (`V = 4`) CPUID L2 cache discovery, `4 x 4` tile transpose,
//! `4`-column `ColMajor` gather/scatter+scale, Bailey Step-2 hardware-FMA twiddle recurrence,
//! pointwise complex multiply, scaling, and pair deinterleave/interleave kernels.

#![allow(
    unsafe_code,
    reason = "Quarantined runtime-checked x86_64 AVX2+FMA tile, gather/scatter, Bailey twiddle, and CPUID L2 kernels."
)]

use std::arch::x86_64::{
    __m256d, _mm256_fmadd_pd, _mm256_mul_pd, _mm256_permute2f128_pd, _mm256_set1_pd,
    _mm256_unpackhi_pd, _mm256_unpacklo_pd,
};

use super::x86_avx2::{cmul_twiddle_avx2, interleave4_f64, loadu_pd4, storeu_pd4, transpose4_f64};
use crate::stockham::bailey_twiddle_step_range_scalar;

/// Discover per-thread L2 cache budget (`core_l2 / sharing.max(2)`) via architectural CPUID
/// leaves `0x8000_001D`, `0x04`, or `0x8000_0006`, clamped to `[MIN_L2_BYTES, MAX_L2_BYTES]`.
#[cfg(not(miri))]
#[must_use]
pub(super) fn detect_l2_bytes() -> usize {
    use super::{DEFAULT_L2_BYTES, MAX_L2_BYTES, MIN_L2_BYTES};
    if cfg!(target_env = "sgx") {
        return DEFAULT_L2_BYTES;
    }
    static L2_BYTES: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *L2_BYTES.get_or_init(|| {
        #[allow(unused_unsafe, reason = "__cpuid is unsafe on MSRV 1.89")]
        // SAFETY: x86_64 supports CPUID and SGX/Miri are excluded above; register-only.
        let cpuid = |id| unsafe { std::arch::x86_64::__cpuid(id) };
        #[allow(unused_unsafe, reason = "__cpuid_count is unsafe on MSRV 1.89")]
        // SAFETY: x86_64 supports CPUID and SGX/Miri are excluded above; register-only.
        let cpuid_count = |id, sub| unsafe { std::arch::x86_64::__cpuid_count(id, sub) };

        let max_ext = cpuid(0x8000_0000).eax;
        let leaf = if max_ext >= 0x8000_001d && (cpuid(0x8000_0001).ecx & (1 << 22)) != 0 {
            Some(0x8000_001d)
        } else if cpuid(0).eax >= 4 {
            Some(0x04)
        } else {
            None
        };
        if let Some(id) = leaf {
            for sub in 0..32_u32 {
                let r = cpuid_count(id, sub);
                let kind = r.eax & 0x1f;
                if kind == 0 {
                    break;
                }
                if kind == 2 {
                    continue;
                }
                let level = (r.eax >> 5) & 0x7;
                if level == 2 {
                    let ways = ((r.ebx >> 22) & 0x3ff) as usize + 1;
                    let parts = ((r.ebx >> 12) & 0x3ff) as usize + 1;
                    let line = (r.ebx & 0xfff) as usize + 1;
                    let sets = r.ecx as usize + 1;
                    let sharing = ((r.eax >> 14) & 0xfff) as usize + 1;
                    let bytes = ways
                        .saturating_mul(parts)
                        .saturating_mul(line)
                        .saturating_mul(sets)
                        / sharing.max(2);
                    if bytes > 0 {
                        return bytes.clamp(MIN_L2_BYTES, MAX_L2_BYTES);
                    }
                }
            }
        }
        if max_ext >= 0x8000_0006 {
            let l2_kb = (cpuid(0x8000_0006).ecx >> 16) as usize;
            if l2_kb > 0 {
                return (l2_kb.saturating_mul(1024) / 2).clamp(MIN_L2_BYTES, MAX_L2_BYTES);
            }
        }
        DEFAULT_L2_BYTES
    })
}

#[inline]
#[target_feature(enable = "avx2,fma")]
fn deinterleave4_f64(v0: __m256d, v1: __m256d) -> (__m256d, __m256d) {
    let a = _mm256_permute2f128_pd::<0x20>(v0, v1);
    let b = _mm256_permute2f128_pd::<0x31>(v0, v1);
    (_mm256_unpacklo_pd(a, b), _mm256_unpackhi_pd(a, b))
}

/// Paired `4 x 4` AVX2 split-complex tile transpose with exact scalar tail.
#[allow(
    clippy::too_many_arguments,
    reason = "Paired split-complex strided tile transpose takes real and imaginary planes with strides and dimensions."
)]
pub(super) fn transpose_split_avx2(
    src_re: &[f64],
    src_im: &[f64],
    src_stride: usize,
    dst_re: &mut [f64],
    dst_im: &mut [f64],
    dst_stride: usize,
    nrows: usize,
    ncols: usize,
) {
    // SAFETY: Caller verified `has_avx2_fma()` before dispatching here.
    unsafe {
        transpose_split_avx2_impl(
            src_re, src_im, src_stride, dst_re, dst_im, dst_stride, nrows, ncols,
        );
    }
}

#[target_feature(enable = "avx2,fma")]
#[allow(
    clippy::too_many_arguments,
    reason = "Paired split-complex strided tile transpose takes real and imaginary planes with strides and dimensions."
)]
fn transpose_split_avx2_impl(
    src_re: &[f64],
    src_im: &[f64],
    src_stride: usize,
    dst_re: &mut [f64],
    dst_im: &mut [f64],
    dst_stride: usize,
    nrows: usize,
    ncols: usize,
) {
    let r_end = (nrows / 4) * 4;
    let c_end = (ncols / 4) * 4;

    let mut r = 0_usize;
    while r < r_end {
        let mut c = 0_usize;
        while c < c_end {
            let mut vr = [_mm256_set1_pd(0.0); 4];
            let mut vi = [_mm256_set1_pd(0.0); 4];
            for k in 0..4 {
                let off = (r + k) * src_stride + c;
                let (br, _) = src_re[off..off + 4].as_chunks::<4>();
                let (bi, _) = src_im[off..off + 4].as_chunks::<4>();
                vr[k] = loadu_pd4(&br[0]);
                vi[k] = loadu_pd4(&bi[0]);
            }
            let tr = transpose4_f64(vr);
            let ti = transpose4_f64(vi);
            for k in 0..4 {
                let off = (c + k) * dst_stride + r;
                let (dr, _) = dst_re[off..off + 4].as_chunks_mut::<4>();
                let (di, _) = dst_im[off..off + 4].as_chunks_mut::<4>();
                storeu_pd4(&mut dr[0], tr[k]);
                storeu_pd4(&mut di[0], ti[k]);
            }
            c += 4;
        }
        for col in c_end..ncols {
            for k in 0..4 {
                let s_idx = (r + k) * src_stride + col;
                let d_idx = col * dst_stride + (r + k);
                dst_re[d_idx] = src_re[s_idx];
                dst_im[d_idx] = src_im[s_idx];
            }
        }
        r += 4;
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

/// Single-plane `4 x 4` AVX2 gather from 4 contiguous columns into row-major `(n, 4)` `dst`.
pub(super) fn gather_cols_4_avx2(cols: [&[f64]; 4], dst: &mut [f64]) {
    // SAFETY: Caller verified `has_avx2_fma()` before dispatching here.
    unsafe { gather_cols_4_avx2_impl(cols, dst) }
}

#[target_feature(enable = "avx2,fma")]
fn gather_cols_4_avx2_impl(cols: [&[f64]; 4], dst: &mut [f64]) {
    let n = cols[0].len();
    let r_vec = n / 4;
    let r_done = r_vec * 4;
    let (c0, _) = cols[0].as_chunks::<4>();
    let (c1, _) = cols[1].as_chunks::<4>();
    let (c2, _) = cols[2].as_chunks::<4>();
    let (c3, _) = cols[3].as_chunks::<4>();
    let (d_chunks, _) = dst[..n * 4].as_chunks_mut::<4>();

    for blk in 0..r_vec {
        let t = transpose4_f64([
            loadu_pd4(&c0[blk]),
            loadu_pd4(&c1[blk]),
            loadu_pd4(&c2[blk]),
            loadu_pd4(&c3[blk]),
        ]);
        let d = 4 * blk;
        for k in 0..4 {
            storeu_pd4(&mut d_chunks[d + k], t[k]);
        }
    }
    for r in r_done..n {
        let row = &mut dst[r * 4..r * 4 + 4];
        for (slot, col) in row.iter_mut().zip(cols.iter()) {
            *slot = col[r];
        }
    }
}

/// Single-plane `4 x 4` AVX2 scatter from row-major `(n, 4)` `src` into 4 contiguous columns
/// with fused `alpha` scaling (`0`-ULP identical to `scale_in_place` + scatter).
pub(super) fn scatter_cols_4_scaled_avx2(src: &[f64], alpha: f64, cols: &mut [&mut [f64]; 4]) {
    // SAFETY: Caller verified `has_avx2_fma()` before dispatching here.
    unsafe { scatter_cols_4_scaled_avx2_impl(src, alpha, cols) }
}

#[target_feature(enable = "avx2,fma")]
fn scatter_cols_4_scaled_avx2_impl(src: &[f64], alpha: f64, cols: &mut [&mut [f64]; 4]) {
    let n = cols[0].len();
    let r_vec = n / 4;
    let r_done = r_vec * 4;
    let (s_chunks, _) = src[..n * 4].as_chunks::<4>();

    {
        let [col0, col1, col2, col3] = &mut *cols;
        let (c0, _) = col0.as_chunks_mut::<4>();
        let (c1, _) = col1.as_chunks_mut::<4>();
        let (c2, _) = col2.as_chunks_mut::<4>();
        let (c3, _) = col3.as_chunks_mut::<4>();

        if alpha == 1.0 {
            for blk in 0..r_vec {
                let s = 4 * blk;
                let t = transpose4_f64([
                    loadu_pd4(&s_chunks[s]),
                    loadu_pd4(&s_chunks[s + 1]),
                    loadu_pd4(&s_chunks[s + 2]),
                    loadu_pd4(&s_chunks[s + 3]),
                ]);
                storeu_pd4(&mut c0[blk], t[0]);
                storeu_pd4(&mut c1[blk], t[1]);
                storeu_pd4(&mut c2[blk], t[2]);
                storeu_pd4(&mut c3[blk], t[3]);
            }
        } else {
            let va = _mm256_set1_pd(alpha);
            for blk in 0..r_vec {
                let s = 4 * blk;
                let t = transpose4_f64([
                    _mm256_mul_pd(loadu_pd4(&s_chunks[s]), va),
                    _mm256_mul_pd(loadu_pd4(&s_chunks[s + 1]), va),
                    _mm256_mul_pd(loadu_pd4(&s_chunks[s + 2]), va),
                    _mm256_mul_pd(loadu_pd4(&s_chunks[s + 3]), va),
                ]);
                storeu_pd4(&mut c0[blk], t[0]);
                storeu_pd4(&mut c1[blk], t[1]);
                storeu_pd4(&mut c2[blk], t[2]);
                storeu_pd4(&mut c3[blk], t[3]);
            }
        }
    }

    if alpha == 1.0 {
        for r in r_done..n {
            let row = &src[r * 4..r * 4 + 4];
            for (col, &val) in cols.iter_mut().zip(row.iter()) {
                col[r] = val;
            }
        }
    } else {
        for r in r_done..n {
            let row = &src[r * 4..r * 4 + 4];
            for (col, &val) in cols.iter_mut().zip(row.iter()) {
                col[r] = val * alpha;
            }
        }
    }
}

/// AVX2+FMA Bailey Step-2 twiddle recurrence and modulation across `nrows` rows (`0`-ULP
/// identical to `bailey_twiddle_step_scalar`, zero soft-float `fma()` calls).
#[allow(
    clippy::too_many_arguments,
    reason = "Bailey step-2 twiddle recurrence updates cur_c/cur_s and modulates nrows rows of split-complex strip data."
)]
pub(super) fn bailey_twiddle_step_avx2(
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
    // SAFETY: Caller verified `has_avx2_fma()` before dispatching here.
    unsafe {
        bailey_twiddle_step_avx2_impl(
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

#[target_feature(enable = "avx2,fma")]
#[allow(
    clippy::too_many_arguments,
    reason = "Bailey step-2 twiddle recurrence updates cur_c/cur_s and modulates nrows rows of split-complex strip data."
)]
fn bailey_twiddle_step_avx2_impl(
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
    let c_vec = width / 4;
    let c_done = c_vec * 4;
    let neg_one = _mm256_set1_pd(-1.0);
    let (sc_v, _) = step_cos[..width].as_chunks::<4>();
    let (ss_v, _) = step_sin[..width].as_chunks::<4>();
    let (cc_v, _) = cur_c[..width].as_chunks_mut::<4>();
    let (cs_v, _) = cur_s[..width].as_chunks_mut::<4>();

    for blk in 0..c_vec {
        let sc = loadu_pd4(&sc_v[blk]);
        let ss = loadu_pd4(&ss_v[blk]);
        let mut cc = loadu_pd4(&cc_v[blk]);
        let mut cs = loadu_pd4(&cs_v[blk]);
        let c_off = blk * 4;

        for r in 0..nrows {
            if r > 0 {
                let next_c = _mm256_fmadd_pd(cc, sc, _mm256_mul_pd(_mm256_mul_pd(neg_one, cs), ss));
                let next_s = _mm256_fmadd_pd(cc, ss, _mm256_mul_pd(cs, sc));
                cc = next_c;
                cs = next_s;
            }
            let off = r * data_stride + c_off;
            let (dr, _) = data_re[off..off + 4].as_chunks_mut::<4>();
            let (di, _) = data_im[off..off + 4].as_chunks_mut::<4>();
            let (zr, zi) = cmul_twiddle_avx2(loadu_pd4(&dr[0]), loadu_pd4(&di[0]), cc, cs, neg_one);
            storeu_pd4(&mut dr[0], zr);
            storeu_pd4(&mut di[0], zi);
        }
        storeu_pd4(&mut cc_v[blk], cc);
        storeu_pd4(&mut cs_v[blk], cs);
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

/// AVX2+FMA pointwise complex multiply `(a_re + i a_im) * (b_re + i b_im)`.
pub(super) fn pointwise_mul_split_avx2(
    a_re: &[f64],
    a_im: &[f64],
    b_re: &[f64],
    b_im: &[f64],
    out_re: &mut [f64],
    out_im: &mut [f64],
) {
    // SAFETY: Caller verified `has_avx2_fma()` before dispatching here.
    unsafe { pointwise_mul_split_avx2_impl(a_re, a_im, b_re, b_im, out_re, out_im) }
}

#[target_feature(enable = "avx2,fma")]
fn pointwise_mul_split_avx2_impl(
    a_re: &[f64],
    a_im: &[f64],
    b_re: &[f64],
    b_im: &[f64],
    out_re: &mut [f64],
    out_im: &mut [f64],
) {
    let neg_one = _mm256_set1_pd(-1.0);
    let (ar_c, ar_t) = a_re.as_chunks::<4>();
    let (ai_c, ai_t) = a_im.as_chunks::<4>();
    let (br_c, br_t) = b_re.as_chunks::<4>();
    let (bi_c, bi_t) = b_im.as_chunks::<4>();
    let (or_c, or_t) = out_re.as_chunks_mut::<4>();
    let (oi_c, oi_t) = out_im.as_chunks_mut::<4>();
    for i in 0..or_c.len() {
        let ar = loadu_pd4(&ar_c[i]);
        let ai = loadu_pd4(&ai_c[i]);
        let br = loadu_pd4(&br_c[i]);
        let bi = loadu_pd4(&bi_c[i]);
        let rr = _mm256_fmadd_pd(ar, br, _mm256_mul_pd(_mm256_mul_pd(neg_one, ai), bi));
        let ri = _mm256_fmadd_pd(ar, bi, _mm256_mul_pd(ai, br));
        storeu_pd4(&mut or_c[i], rr);
        storeu_pd4(&mut oi_c[i], ri);
    }
    for i in 0..or_t.len() {
        let (ar, ai, br, bi) = (ar_t[i], ai_t[i], br_t[i], bi_t[i]);
        or_t[i] = ar.mul_add(br, -ai * bi);
        oi_t[i] = ar.mul_add(bi, ai * br);
    }
}

/// AVX2 in-place slice scaling `buf[i] *= alpha`.
pub(super) fn scale_in_place_avx2(buf: &mut [f64], alpha: f64) {
    // SAFETY: Caller verified `has_avx2_fma()` before dispatching here.
    unsafe { scale_in_place_avx2_impl(buf, alpha) }
}

#[target_feature(enable = "avx2,fma")]
fn scale_in_place_avx2_impl(buf: &mut [f64], alpha: f64) {
    let va = _mm256_set1_pd(alpha);
    let (chunks, tail) = buf.as_chunks_mut::<4>();
    for blk in chunks {
        storeu_pd4(blk, _mm256_mul_pd(loadu_pd4(blk), va));
    }
    for v in tail {
        *v *= alpha;
    }
}

/// AVX2 pair deinterleave `src[2*m] -> out_re[m]`, `src[2*m+1] -> out_im[m]`.
pub(super) fn deinterleave_pairs_avx2(src: &[f64], out_re: &mut [f64], out_im: &mut [f64]) {
    // SAFETY: Caller verified `has_avx2_fma()` before dispatching here.
    unsafe { deinterleave_pairs_avx2_impl(src, out_re, out_im) }
}

#[target_feature(enable = "avx2,fma")]
fn deinterleave_pairs_avx2_impl(src: &[f64], out_re: &mut [f64], out_im: &mut [f64]) {
    let (sr_c, sr_t) = src.as_chunks::<8>();
    let (or_c, or_t) = out_re.as_chunks_mut::<4>();
    let (oi_c, oi_t) = out_im.as_chunks_mut::<4>();
    for i in 0..or_c.len() {
        let (p, _) = sr_c[i].as_chunks::<4>();
        let (re, im) = deinterleave4_f64(loadu_pd4(&p[0]), loadu_pd4(&p[1]));
        storeu_pd4(&mut or_c[i], re);
        storeu_pd4(&mut oi_c[i], im);
    }
    for m in 0..or_t.len() {
        or_t[m] = sr_t[2 * m];
        oi_t[m] = sr_t[2 * m + 1];
    }
}

/// AVX2 scaled pair interleave `dst[2*m] = beta * in_re[m]`, `dst[2*m+1] = beta * in_im[m]`.
pub(super) fn interleave_pairs_scaled_avx2(
    in_re: &[f64],
    in_im: &[f64],
    beta: f64,
    dst: &mut [f64],
) {
    // SAFETY: Caller verified `has_avx2_fma()` before dispatching here.
    unsafe { interleave_pairs_scaled_avx2_impl(in_re, in_im, beta, dst) }
}

#[target_feature(enable = "avx2,fma")]
fn interleave_pairs_scaled_avx2_impl(in_re: &[f64], in_im: &[f64], beta: f64, dst: &mut [f64]) {
    let vb = _mm256_set1_pd(beta);
    let (ir_c, ir_t) = in_re.as_chunks::<4>();
    let (ii_c, ii_t) = in_im.as_chunks::<4>();
    let (d_c, d_t) = dst.as_chunks_mut::<8>();
    for i in 0..ir_c.len() {
        let re = _mm256_mul_pd(loadu_pd4(&ir_c[i]), vb);
        let im = _mm256_mul_pd(loadu_pd4(&ii_c[i]), vb);
        let (v0, v1) = interleave4_f64(re, im);
        let (p, _) = d_c[i].as_chunks_mut::<4>();
        storeu_pd4(&mut p[0], v0);
        storeu_pd4(&mut p[1], v1);
    }
    for m in 0..ir_t.len() {
        d_t[2 * m] = beta * ir_t[m];
        d_t[2 * m + 1] = beta * ii_t[m];
    }
}
