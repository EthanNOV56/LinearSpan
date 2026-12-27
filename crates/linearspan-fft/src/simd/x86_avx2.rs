//! Quarantined `x86_64` AVX2+FMA (`V = 4`) Split-Complex Stockham 1D & batched kernels,
//! `4 x 4` split-complex tile transpose, pointwise complex multiply, scaling, pair
//! deinterleave/interleave, and CPUID L2 cache discovery.
//!
//! Every kernel maintains `0`-ULP bitwise parity with the pure-safe `f64::mul_add` scalar
//! reference in `crate::stockham` and performs zero past-the-end reads or writes under
//! `-Zmiri-strict-provenance`.

#![allow(
    unsafe_code,
    reason = "Quarantined runtime-checked x86_64 AVX2+FMA FFT kernels and CPUID L2 cache discovery."
)]

use std::arch::x86_64::{
    __m256d, _mm256_add_pd, _mm256_fmadd_pd, _mm256_loadu_pd, _mm256_mul_pd,
    _mm256_permute2f128_pd, _mm256_set1_pd, _mm256_storeu_pd, _mm256_sub_pd, _mm256_unpackhi_pd,
    _mm256_unpacklo_pd,
};

use crate::stockham::{
    C3_SIN, C5_COS1, C5_COS2, C5_SIN1, C5_SIN2, butterfly2_scalar, butterfly4_scalar,
    stockham_stage_1d_scalar, stockham_stage_1d_tail_scalar, stockham_stage_batched_range_scalar,
};
use crate::twiddle::StageTwiddles;

/// Runtime CPUID check for `x86_64` AVX2 + FMA support.
#[inline]
#[must_use]
pub(super) fn has_avx2_fma() -> bool {
    std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
}

/// Discover per-thread L2 cache bytes via architectural CPUID leaves `0x8000_001D`, `0x04`,
/// or `0x8000_0006`, clamped to `[MIN_L2_BYTES, MAX_L2_BYTES]`.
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
                        / sharing.max(1);
                    if bytes > 0 {
                        return bytes.clamp(MIN_L2_BYTES, MAX_L2_BYTES);
                    }
                }
            }
        }
        if max_ext >= 0x8000_0006 {
            let l2_kb = (cpuid(0x8000_0006).ecx >> 16) as usize;
            if l2_kb > 0 {
                return l2_kb.saturating_mul(1024).clamp(MIN_L2_BYTES, MAX_L2_BYTES);
            }
        }
        DEFAULT_L2_BYTES
    })
}

#[inline]
#[target_feature(enable = "avx2,fma")]
fn loadu_pd4(src: &[f64; 4]) -> __m256d {
    let ptr = src.as_ptr();
    // SAFETY: `src` is a live shared `[f64; 4]` (32 initialized bytes, valid provenance),
    // `_mm256_loadu_pd` requires no alignment, and `avx2` is enabled by `#[target_feature]`.
    unsafe { _mm256_loadu_pd(ptr) }
}

#[inline]
#[target_feature(enable = "avx2,fma")]
fn storeu_pd4(dst: &mut [f64; 4], val: __m256d) {
    let ptr = dst.as_mut_ptr();
    // SAFETY: `dst` is an exclusive mutable `[f64; 4]` (32 writable bytes, valid provenance),
    // `_mm256_storeu_pd` requires no alignment, and `avx2` is enabled by `#[target_feature]`.
    unsafe { _mm256_storeu_pd(ptr, val) }
}

#[inline]
#[target_feature(enable = "avx2,fma")]
fn cmul_twiddle_avx2(
    xr: __m256d,
    xi: __m256d,
    c: __m256d,
    s: __m256d,
    neg_one: __m256d,
) -> (__m256d, __m256d) {
    let zr = _mm256_fmadd_pd(xr, c, _mm256_mul_pd(xi, s));
    let zi = _mm256_fmadd_pd(_mm256_mul_pd(neg_one, xr), s, _mm256_mul_pd(xi, c));
    (zr, zi)
}

#[inline]
#[target_feature(enable = "avx2,fma")]
fn butterfly2_avx2(
    z0r: __m256d,
    z0i: __m256d,
    z1r: __m256d,
    z1i: __m256d,
) -> ((__m256d, __m256d), (__m256d, __m256d)) {
    (
        (_mm256_add_pd(z0r, z1r), _mm256_add_pd(z0i, z1i)),
        (_mm256_sub_pd(z0r, z1r), _mm256_sub_pd(z0i, z1i)),
    )
}

#[inline]
#[target_feature(enable = "avx2,fma")]
fn butterfly3_avx2(
    z0r: __m256d,
    z0i: __m256d,
    z1r: __m256d,
    z1i: __m256d,
    z2r: __m256d,
    z2i: __m256d,
) -> [(__m256d, __m256d); 3] {
    let neg_half = _mm256_set1_pd(-0.5);
    let c3 = _mm256_set1_pd(C3_SIN);
    let nc3 = _mm256_set1_pd(-C3_SIN);
    let s1r = _mm256_add_pd(z1r, z2r);
    let s1i = _mm256_add_pd(z1i, z2i);
    let d1r = _mm256_sub_pd(z1r, z2r);
    let d1i = _mm256_sub_pd(z1i, z2i);
    let mr = _mm256_fmadd_pd(neg_half, s1r, z0r);
    let mi = _mm256_fmadd_pd(neg_half, s1i, z0i);
    [
        (_mm256_add_pd(z0r, s1r), _mm256_add_pd(z0i, s1i)),
        (_mm256_fmadd_pd(c3, d1i, mr), _mm256_fmadd_pd(nc3, d1r, mi)),
        (_mm256_fmadd_pd(nc3, d1i, mr), _mm256_fmadd_pd(c3, d1r, mi)),
    ]
}

#[inline]
#[target_feature(enable = "avx2,fma")]
#[allow(
    clippy::too_many_arguments,
    reason = "Four split-complex AVX2 inputs match the Radix-4 butterfly directly."
)]
fn butterfly4_avx2(
    z0r: __m256d,
    z0i: __m256d,
    z1r: __m256d,
    z1i: __m256d,
    z2r: __m256d,
    z2i: __m256d,
    z3r: __m256d,
    z3i: __m256d,
) -> [(__m256d, __m256d); 4] {
    let t0r = _mm256_add_pd(z0r, z2r);
    let t0i = _mm256_add_pd(z0i, z2i);
    let t1r = _mm256_sub_pd(z0r, z2r);
    let t1i = _mm256_sub_pd(z0i, z2i);
    let t2r = _mm256_add_pd(z1r, z3r);
    let t2i = _mm256_add_pd(z1i, z3i);
    let t3r = _mm256_sub_pd(z1r, z3r);
    let t3i = _mm256_sub_pd(z1i, z3i);
    [
        (_mm256_add_pd(t0r, t2r), _mm256_add_pd(t0i, t2i)),
        (_mm256_add_pd(t1r, t3i), _mm256_sub_pd(t1i, t3r)),
        (_mm256_sub_pd(t0r, t2r), _mm256_sub_pd(t0i, t2i)),
        (_mm256_sub_pd(t1r, t3i), _mm256_add_pd(t1i, t3r)),
    ]
}

#[inline]
#[target_feature(enable = "avx2,fma")]
#[allow(
    clippy::too_many_arguments,
    reason = "Five split-complex AVX2 inputs match the Radix-5 butterfly directly."
)]
fn butterfly5_avx2(
    z0r: __m256d,
    z0i: __m256d,
    z1r: __m256d,
    z1i: __m256d,
    z2r: __m256d,
    z2i: __m256d,
    z3r: __m256d,
    z3i: __m256d,
    z4r: __m256d,
    z4i: __m256d,
) -> [(__m256d, __m256d); 5] {
    let c1 = _mm256_set1_pd(C5_COS1);
    let nc2 = _mm256_set1_pd(-C5_COS2);
    let s1v = _mm256_set1_pd(C5_SIN1);
    let ns1v = _mm256_set1_pd(-C5_SIN1);
    let s2v = _mm256_set1_pd(C5_SIN2);

    let s1r = _mm256_add_pd(z1r, z4r);
    let s1i = _mm256_add_pd(z1i, z4i);
    let d1r = _mm256_sub_pd(z1r, z4r);
    let d1i = _mm256_sub_pd(z1i, z4i);
    let s2r = _mm256_add_pd(z2r, z3r);
    let s2i = _mm256_add_pd(z2i, z3i);
    let d2r = _mm256_sub_pd(z2r, z3r);
    let d2i = _mm256_sub_pd(z2i, z3i);

    let ar = _mm256_add_pd(z0r, _mm256_fmadd_pd(c1, s1r, _mm256_mul_pd(nc2, s2r)));
    let ai = _mm256_add_pd(z0i, _mm256_fmadd_pd(c1, s1i, _mm256_mul_pd(nc2, s2i)));
    let br = _mm256_add_pd(z0r, _mm256_fmadd_pd(nc2, s1r, _mm256_mul_pd(c1, s2r)));
    let bi = _mm256_add_pd(z0i, _mm256_fmadd_pd(nc2, s1i, _mm256_mul_pd(c1, s2i)));

    let qr = _mm256_fmadd_pd(s1v, d1i, _mm256_mul_pd(s2v, d2i));
    let qi = _mm256_fmadd_pd(s1v, d1r, _mm256_mul_pd(s2v, d2r));
    let pr = _mm256_fmadd_pd(s2v, d1i, _mm256_mul_pd(ns1v, d2i));
    let pi = _mm256_fmadd_pd(s2v, d1r, _mm256_mul_pd(ns1v, d2r));

    [
        (
            _mm256_add_pd(z0r, _mm256_add_pd(s1r, s2r)),
            _mm256_add_pd(z0i, _mm256_add_pd(s1i, s2i)),
        ),
        (_mm256_add_pd(ar, qr), _mm256_sub_pd(ai, qi)),
        (_mm256_add_pd(br, pr), _mm256_sub_pd(bi, pi)),
        (_mm256_sub_pd(br, pr), _mm256_add_pd(bi, pi)),
        (_mm256_sub_pd(ar, qr), _mm256_add_pd(ai, qi)),
    ]
}

#[inline]
#[target_feature(enable = "avx2,fma")]
fn transpose4_f64(c: [__m256d; 4]) -> [__m256d; 4] {
    let t0 = _mm256_unpacklo_pd(c[0], c[1]);
    let t1 = _mm256_unpackhi_pd(c[0], c[1]);
    let t2 = _mm256_unpacklo_pd(c[2], c[3]);
    let t3 = _mm256_unpackhi_pd(c[2], c[3]);
    [
        _mm256_permute2f128_pd::<0x20>(t0, t2),
        _mm256_permute2f128_pd::<0x20>(t1, t3),
        _mm256_permute2f128_pd::<0x31>(t0, t2),
        _mm256_permute2f128_pd::<0x31>(t1, t3),
    ]
}

#[inline]
#[target_feature(enable = "avx2,fma")]
fn interleave4_f64(a: __m256d, b: __m256d) -> (__m256d, __m256d) {
    let u0 = _mm256_unpacklo_pd(a, b);
    let u1 = _mm256_unpackhi_pd(a, b);
    (
        _mm256_permute2f128_pd::<0x20>(u0, u1),
        _mm256_permute2f128_pd::<0x31>(u0, u1),
    )
}

#[inline]
#[target_feature(enable = "avx2,fma")]
fn deinterleave4_f64(v0: __m256d, v1: __m256d) -> (__m256d, __m256d) {
    let a = _mm256_permute2f128_pd::<0x20>(v0, v1);
    let b = _mm256_permute2f128_pd::<0x31>(v0, v1);
    (_mm256_unpacklo_pd(a, b), _mm256_unpackhi_pd(a, b))
}

/// Dispatch 1D Split-Complex Stockham stage on AVX2+FMA.
pub(super) fn stockham_stage_1d_avx2(
    stage: &StageTwiddles,
    src_re: &[f64],
    src_im: &[f64],
    dst_re: &mut [f64],
    dst_im: &mut [f64],
) {
    // SAFETY: Caller verified `has_avx2_fma()` before dispatching here.
    unsafe { stockham_stage_1d_avx2_impl(stage, src_re, src_im, dst_re, dst_im) }
}

#[target_feature(enable = "avx2,fma")]
fn stockham_stage_1d_avx2_impl(
    stage: &StageTwiddles,
    src_re: &[f64],
    src_im: &[f64],
    dst_re: &mut [f64],
    dst_im: &mut [f64],
) {
    let l = stage.l;
    let m = stage.m;
    let lm = l * m;

    // Fast Stage-0 (`l == 1`) vectorized Radix-4 and Radix-2 across 4 `q` indices at a time.
    if l == 1 {
        match stage.radix {
            4 => {
                let q_vec = m / 4;
                let (s0r, _) = src_re[..m].as_chunks::<4>();
                let (s1r, _) = src_re[m..2 * m].as_chunks::<4>();
                let (s2r, _) = src_re[2 * m..3 * m].as_chunks::<4>();
                let (s3r, _) = src_re[3 * m..4 * m].as_chunks::<4>();
                let (s0i, _) = src_im[..m].as_chunks::<4>();
                let (s1i, _) = src_im[m..2 * m].as_chunks::<4>();
                let (s2i, _) = src_im[2 * m..3 * m].as_chunks::<4>();
                let (s3i, _) = src_im[3 * m..4 * m].as_chunks::<4>();
                let (dr, _) = dst_re[..4 * m].as_chunks_mut::<4>();
                let (di, _) = dst_im[..4 * m].as_chunks_mut::<4>();

                for blk in 0..q_vec {
                    let y = butterfly4_avx2(
                        loadu_pd4(&s0r[blk]),
                        loadu_pd4(&s0i[blk]),
                        loadu_pd4(&s1r[blk]),
                        loadu_pd4(&s1i[blk]),
                        loadu_pd4(&s2r[blk]),
                        loadu_pd4(&s2i[blk]),
                        loadu_pd4(&s3r[blk]),
                        loadu_pd4(&s3i[blk]),
                    );
                    let tr = transpose4_f64([y[0].0, y[1].0, y[2].0, y[3].0]);
                    let ti = transpose4_f64([y[0].1, y[1].1, y[2].1, y[3].1]);
                    let d = 4 * blk;
                    for u in 0..4 {
                        storeu_pd4(&mut dr[d + u], tr[u]);
                        storeu_pd4(&mut di[d + u], ti[u]);
                    }
                }
                for q in (q_vec * 4)..m {
                    let y = butterfly4_scalar(
                        src_re[q],
                        src_im[q],
                        src_re[q + m],
                        src_im[q + m],
                        src_re[q + 2 * m],
                        src_im[q + 2 * m],
                        src_re[q + 3 * m],
                        src_im[q + 3 * m],
                    );
                    let d = 4 * q;
                    for u in 0..4 {
                        dst_re[d + u] = y[u].0;
                        dst_im[d + u] = y[u].1;
                    }
                }
                return;
            }
            2 => {
                let q_vec = m / 4;
                let (s0r, _) = src_re[..m].as_chunks::<4>();
                let (s1r, _) = src_re[m..2 * m].as_chunks::<4>();
                let (s0i, _) = src_im[..m].as_chunks::<4>();
                let (s1i, _) = src_im[m..2 * m].as_chunks::<4>();
                let (dr, _) = dst_re[..2 * m].as_chunks_mut::<4>();
                let (di, _) = dst_im[..2 * m].as_chunks_mut::<4>();

                for blk in 0..q_vec {
                    let (y0, y1) = butterfly2_avx2(
                        loadu_pd4(&s0r[blk]),
                        loadu_pd4(&s0i[blk]),
                        loadu_pd4(&s1r[blk]),
                        loadu_pd4(&s1i[blk]),
                    );
                    let (r0, r1) = interleave4_f64(y0.0, y1.0);
                    let (i0, i1) = interleave4_f64(y0.1, y1.1);
                    storeu_pd4(&mut dr[2 * blk], r0);
                    storeu_pd4(&mut dr[2 * blk + 1], r1);
                    storeu_pd4(&mut di[2 * blk], i0);
                    storeu_pd4(&mut di[2 * blk + 1], i1);
                }
                for q in (q_vec * 4)..m {
                    let (y0, y1) =
                        butterfly2_scalar(src_re[q], src_im[q], src_re[q + m], src_im[q + m]);
                    dst_re[2 * q] = y0.0;
                    dst_im[2 * q] = y0.1;
                    dst_re[2 * q + 1] = y1.0;
                    dst_im[2 * q + 1] = y1.1;
                }
                return;
            }
            _ => {
                stockham_stage_1d_scalar(stage, src_re, src_im, dst_re, dst_im);
                return;
            }
        }
    }

    let j_vec = l / 4;
    let j_done = j_vec * 4;
    let neg_one = _mm256_set1_pd(-1.0);

    match stage.radix {
        2 => {
            let (c1v, _) = stage.cos[..l].as_chunks::<4>();
            let (s1v, _) = stage.sin[..l].as_chunks::<4>();
            for q in 0..m {
                let sb = l * q;
                let db = 2 * l * q;
                let (x0r, _) = src_re[sb..sb + l].as_chunks::<4>();
                let (x0i, _) = src_im[sb..sb + l].as_chunks::<4>();
                let (x1r, _) = src_re[sb + lm..sb + lm + l].as_chunks::<4>();
                let (x1i, _) = src_im[sb + lm..sb + lm + l].as_chunks::<4>();
                let (d0rs, d1rs) = dst_re[db..db + 2 * l].split_at_mut(l);
                let (d0is, d1is) = dst_im[db..db + 2 * l].split_at_mut(l);
                let (d0r, _) = d0rs.as_chunks_mut::<4>();
                let (d1r, _) = d1rs.as_chunks_mut::<4>();
                let (d0i, _) = d0is.as_chunks_mut::<4>();
                let (d1i, _) = d1is.as_chunks_mut::<4>();
                for j in 0..j_vec {
                    let (z1r, z1i) = cmul_twiddle_avx2(
                        loadu_pd4(&x1r[j]),
                        loadu_pd4(&x1i[j]),
                        loadu_pd4(&c1v[j]),
                        loadu_pd4(&s1v[j]),
                        neg_one,
                    );
                    let (y0, y1) =
                        butterfly2_avx2(loadu_pd4(&x0r[j]), loadu_pd4(&x0i[j]), z1r, z1i);
                    storeu_pd4(&mut d0r[j], y0.0);
                    storeu_pd4(&mut d0i[j], y0.1);
                    storeu_pd4(&mut d1r[j], y1.0);
                    storeu_pd4(&mut d1i[j], y1.1);
                }
            }
        }
        3 => {
            let lm2 = 2 * lm;
            let (c1v, _) = stage.cos[..l].as_chunks::<4>();
            let (s1v, _) = stage.sin[..l].as_chunks::<4>();
            let (c2v, _) = stage.cos[l..2 * l].as_chunks::<4>();
            let (s2v, _) = stage.sin[l..2 * l].as_chunks::<4>();
            for q in 0..m {
                let sb = l * q;
                let db = 3 * l * q;
                let (x0r, _) = src_re[sb..sb + l].as_chunks::<4>();
                let (x0i, _) = src_im[sb..sb + l].as_chunks::<4>();
                let (x1r, _) = src_re[sb + lm..sb + lm + l].as_chunks::<4>();
                let (x1i, _) = src_im[sb + lm..sb + lm + l].as_chunks::<4>();
                let (x2r, _) = src_re[sb + lm2..sb + lm2 + l].as_chunks::<4>();
                let (x2i, _) = src_im[sb + lm2..sb + lm2 + l].as_chunks::<4>();
                let (d0rs, rem) = dst_re[db..db + 3 * l].split_at_mut(l);
                let (d1rs, d2rs) = rem.split_at_mut(l);
                let (d0is, rem) = dst_im[db..db + 3 * l].split_at_mut(l);
                let (d1is, d2is) = rem.split_at_mut(l);
                let (d0r, _) = d0rs.as_chunks_mut::<4>();
                let (d1r, _) = d1rs.as_chunks_mut::<4>();
                let (d2r, _) = d2rs.as_chunks_mut::<4>();
                let (d0i, _) = d0is.as_chunks_mut::<4>();
                let (d1i, _) = d1is.as_chunks_mut::<4>();
                let (d2i, _) = d2is.as_chunks_mut::<4>();
                for j in 0..j_vec {
                    let (z1r, z1i) = cmul_twiddle_avx2(
                        loadu_pd4(&x1r[j]),
                        loadu_pd4(&x1i[j]),
                        loadu_pd4(&c1v[j]),
                        loadu_pd4(&s1v[j]),
                        neg_one,
                    );
                    let (z2r, z2i) = cmul_twiddle_avx2(
                        loadu_pd4(&x2r[j]),
                        loadu_pd4(&x2i[j]),
                        loadu_pd4(&c2v[j]),
                        loadu_pd4(&s2v[j]),
                        neg_one,
                    );
                    let y =
                        butterfly3_avx2(loadu_pd4(&x0r[j]), loadu_pd4(&x0i[j]), z1r, z1i, z2r, z2i);
                    storeu_pd4(&mut d0r[j], y[0].0);
                    storeu_pd4(&mut d0i[j], y[0].1);
                    storeu_pd4(&mut d1r[j], y[1].0);
                    storeu_pd4(&mut d1i[j], y[1].1);
                    storeu_pd4(&mut d2r[j], y[2].0);
                    storeu_pd4(&mut d2i[j], y[2].1);
                }
            }
        }
        4 => {
            let lm2 = 2 * lm;
            let lm3 = 3 * lm;
            let (c1v, _) = stage.cos[..l].as_chunks::<4>();
            let (s1v, _) = stage.sin[..l].as_chunks::<4>();
            let (c2v, _) = stage.cos[l..2 * l].as_chunks::<4>();
            let (s2v, _) = stage.sin[l..2 * l].as_chunks::<4>();
            let (c3v, _) = stage.cos[2 * l..3 * l].as_chunks::<4>();
            let (s3v, _) = stage.sin[2 * l..3 * l].as_chunks::<4>();
            for q in 0..m {
                let sb = l * q;
                let db = 4 * l * q;
                let (x0r, _) = src_re[sb..sb + l].as_chunks::<4>();
                let (x0i, _) = src_im[sb..sb + l].as_chunks::<4>();
                let (x1r, _) = src_re[sb + lm..sb + lm + l].as_chunks::<4>();
                let (x1i, _) = src_im[sb + lm..sb + lm + l].as_chunks::<4>();
                let (x2r, _) = src_re[sb + lm2..sb + lm2 + l].as_chunks::<4>();
                let (x2i, _) = src_im[sb + lm2..sb + lm2 + l].as_chunks::<4>();
                let (x3r, _) = src_re[sb + lm3..sb + lm3 + l].as_chunks::<4>();
                let (x3i, _) = src_im[sb + lm3..sb + lm3 + l].as_chunks::<4>();
                let (d0rs, rem) = dst_re[db..db + 4 * l].split_at_mut(l);
                let (d1rs, rem) = rem.split_at_mut(l);
                let (d2rs, d3rs) = rem.split_at_mut(l);
                let (d0is, rem) = dst_im[db..db + 4 * l].split_at_mut(l);
                let (d1is, rem) = rem.split_at_mut(l);
                let (d2is, d3is) = rem.split_at_mut(l);
                let (d0r, _) = d0rs.as_chunks_mut::<4>();
                let (d1r, _) = d1rs.as_chunks_mut::<4>();
                let (d2r, _) = d2rs.as_chunks_mut::<4>();
                let (d3r, _) = d3rs.as_chunks_mut::<4>();
                let (d0i, _) = d0is.as_chunks_mut::<4>();
                let (d1i, _) = d1is.as_chunks_mut::<4>();
                let (d2i, _) = d2is.as_chunks_mut::<4>();
                let (d3i, _) = d3is.as_chunks_mut::<4>();
                for j in 0..j_vec {
                    let (z1r, z1i) = cmul_twiddle_avx2(
                        loadu_pd4(&x1r[j]),
                        loadu_pd4(&x1i[j]),
                        loadu_pd4(&c1v[j]),
                        loadu_pd4(&s1v[j]),
                        neg_one,
                    );
                    let (z2r, z2i) = cmul_twiddle_avx2(
                        loadu_pd4(&x2r[j]),
                        loadu_pd4(&x2i[j]),
                        loadu_pd4(&c2v[j]),
                        loadu_pd4(&s2v[j]),
                        neg_one,
                    );
                    let (z3r, z3i) = cmul_twiddle_avx2(
                        loadu_pd4(&x3r[j]),
                        loadu_pd4(&x3i[j]),
                        loadu_pd4(&c3v[j]),
                        loadu_pd4(&s3v[j]),
                        neg_one,
                    );
                    let y = butterfly4_avx2(
                        loadu_pd4(&x0r[j]),
                        loadu_pd4(&x0i[j]),
                        z1r,
                        z1i,
                        z2r,
                        z2i,
                        z3r,
                        z3i,
                    );
                    storeu_pd4(&mut d0r[j], y[0].0);
                    storeu_pd4(&mut d0i[j], y[0].1);
                    storeu_pd4(&mut d1r[j], y[1].0);
                    storeu_pd4(&mut d1i[j], y[1].1);
                    storeu_pd4(&mut d2r[j], y[2].0);
                    storeu_pd4(&mut d2i[j], y[2].1);
                    storeu_pd4(&mut d3r[j], y[3].0);
                    storeu_pd4(&mut d3i[j], y[3].1);
                }
            }
        }
        5 => {
            let lm2 = 2 * lm;
            let lm3 = 3 * lm;
            let lm4 = 4 * lm;
            let (c1v, _) = stage.cos[..l].as_chunks::<4>();
            let (s1v, _) = stage.sin[..l].as_chunks::<4>();
            let (c2v, _) = stage.cos[l..2 * l].as_chunks::<4>();
            let (s2v, _) = stage.sin[l..2 * l].as_chunks::<4>();
            let (c3v, _) = stage.cos[2 * l..3 * l].as_chunks::<4>();
            let (s3v, _) = stage.sin[2 * l..3 * l].as_chunks::<4>();
            let (c4v, _) = stage.cos[3 * l..4 * l].as_chunks::<4>();
            let (s4v, _) = stage.sin[3 * l..4 * l].as_chunks::<4>();
            for q in 0..m {
                let sb = l * q;
                let db = 5 * l * q;
                let (x0r, _) = src_re[sb..sb + l].as_chunks::<4>();
                let (x0i, _) = src_im[sb..sb + l].as_chunks::<4>();
                let (x1r, _) = src_re[sb + lm..sb + lm + l].as_chunks::<4>();
                let (x1i, _) = src_im[sb + lm..sb + lm + l].as_chunks::<4>();
                let (x2r, _) = src_re[sb + lm2..sb + lm2 + l].as_chunks::<4>();
                let (x2i, _) = src_im[sb + lm2..sb + lm2 + l].as_chunks::<4>();
                let (x3r, _) = src_re[sb + lm3..sb + lm3 + l].as_chunks::<4>();
                let (x3i, _) = src_im[sb + lm3..sb + lm3 + l].as_chunks::<4>();
                let (x4r, _) = src_re[sb + lm4..sb + lm4 + l].as_chunks::<4>();
                let (x4i, _) = src_im[sb + lm4..sb + lm4 + l].as_chunks::<4>();
                let (d0rs, rem) = dst_re[db..db + 5 * l].split_at_mut(l);
                let (d1rs, rem) = rem.split_at_mut(l);
                let (d2rs, rem) = rem.split_at_mut(l);
                let (d3rs, d4rs) = rem.split_at_mut(l);
                let (d0is, rem) = dst_im[db..db + 5 * l].split_at_mut(l);
                let (d1is, rem) = rem.split_at_mut(l);
                let (d2is, rem) = rem.split_at_mut(l);
                let (d3is, d4is) = rem.split_at_mut(l);
                let (d0r, _) = d0rs.as_chunks_mut::<4>();
                let (d1r, _) = d1rs.as_chunks_mut::<4>();
                let (d2r, _) = d2rs.as_chunks_mut::<4>();
                let (d3r, _) = d3rs.as_chunks_mut::<4>();
                let (d4r, _) = d4rs.as_chunks_mut::<4>();
                let (d0i, _) = d0is.as_chunks_mut::<4>();
                let (d1i, _) = d1is.as_chunks_mut::<4>();
                let (d2i, _) = d2is.as_chunks_mut::<4>();
                let (d3i, _) = d3is.as_chunks_mut::<4>();
                let (d4i, _) = d4is.as_chunks_mut::<4>();
                for j in 0..j_vec {
                    let (z1r, z1i) = cmul_twiddle_avx2(
                        loadu_pd4(&x1r[j]),
                        loadu_pd4(&x1i[j]),
                        loadu_pd4(&c1v[j]),
                        loadu_pd4(&s1v[j]),
                        neg_one,
                    );
                    let (z2r, z2i) = cmul_twiddle_avx2(
                        loadu_pd4(&x2r[j]),
                        loadu_pd4(&x2i[j]),
                        loadu_pd4(&c2v[j]),
                        loadu_pd4(&s2v[j]),
                        neg_one,
                    );
                    let (z3r, z3i) = cmul_twiddle_avx2(
                        loadu_pd4(&x3r[j]),
                        loadu_pd4(&x3i[j]),
                        loadu_pd4(&c3v[j]),
                        loadu_pd4(&s3v[j]),
                        neg_one,
                    );
                    let (z4r, z4i) = cmul_twiddle_avx2(
                        loadu_pd4(&x4r[j]),
                        loadu_pd4(&x4i[j]),
                        loadu_pd4(&c4v[j]),
                        loadu_pd4(&s4v[j]),
                        neg_one,
                    );
                    let y = butterfly5_avx2(
                        loadu_pd4(&x0r[j]),
                        loadu_pd4(&x0i[j]),
                        z1r,
                        z1i,
                        z2r,
                        z2i,
                        z3r,
                        z3i,
                        z4r,
                        z4i,
                    );
                    storeu_pd4(&mut d0r[j], y[0].0);
                    storeu_pd4(&mut d0i[j], y[0].1);
                    storeu_pd4(&mut d1r[j], y[1].0);
                    storeu_pd4(&mut d1i[j], y[1].1);
                    storeu_pd4(&mut d2r[j], y[2].0);
                    storeu_pd4(&mut d2i[j], y[2].1);
                    storeu_pd4(&mut d3r[j], y[3].0);
                    storeu_pd4(&mut d3i[j], y[3].1);
                    storeu_pd4(&mut d4r[j], y[4].0);
                    storeu_pd4(&mut d4i[j], y[4].1);
                }
            }
        }
        _ => {}
    }

    if j_done < l {
        stockham_stage_1d_tail_scalar(stage, j_done, src_re, src_im, dst_re, dst_im);
    }
}

/// Dispatch `width`-column batched Split-Complex Stockham stage on AVX2+FMA.
pub(super) fn stockham_stage_batched_avx2(
    stage: &StageTwiddles,
    width: usize,
    src_re: &[f64],
    src_im: &[f64],
    dst_re: &mut [f64],
    dst_im: &mut [f64],
) {
    // SAFETY: Caller verified `has_avx2_fma()` before dispatching here.
    unsafe { stockham_stage_batched_avx2_impl(stage, width, src_re, src_im, dst_re, dst_im) }
}

#[target_feature(enable = "avx2,fma")]
fn stockham_stage_batched_avx2_impl(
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
    let c_vec = w / 4;
    let c_done = c_vec * 4;
    let neg_one = _mm256_set1_pd(-1.0);

    match stage.radix {
        2 => {
            for q in 0..m {
                for j in 0..l {
                    let i0 = (l * q + j) * w;
                    let i1 = (l * q + lm + j) * w;
                    let o0 = (2 * l * q + j) * w;
                    let (x0r, _) = src_re[i0..i0 + w].as_chunks::<4>();
                    let (x0i, _) = src_im[i0..i0 + w].as_chunks::<4>();
                    let (x1r, _) = src_re[i1..i1 + w].as_chunks::<4>();
                    let (x1i, _) = src_im[i1..i1 + w].as_chunks::<4>();
                    let (dr0s, dr1s) = dst_re[o0..o0 + l * w + w].split_at_mut(l * w);
                    let (di0s, di1s) = dst_im[o0..o0 + l * w + w].split_at_mut(l * w);
                    let (d0r, _) = dr0s[..w].as_chunks_mut::<4>();
                    let (d1r, _) = dr1s[..w].as_chunks_mut::<4>();
                    let (d0i, _) = di0s[..w].as_chunks_mut::<4>();
                    let (d1i, _) = di1s[..w].as_chunks_mut::<4>();
                    if l == 1 {
                        for c in 0..c_vec {
                            let (y0, y1) = butterfly2_avx2(
                                loadu_pd4(&x0r[c]),
                                loadu_pd4(&x0i[c]),
                                loadu_pd4(&x1r[c]),
                                loadu_pd4(&x1i[c]),
                            );
                            storeu_pd4(&mut d0r[c], y0.0);
                            storeu_pd4(&mut d0i[c], y0.1);
                            storeu_pd4(&mut d1r[c], y1.0);
                            storeu_pd4(&mut d1i[c], y1.1);
                        }
                    } else {
                        let c1 = _mm256_set1_pd(stage.cos[j]);
                        let s1 = _mm256_set1_pd(stage.sin[j]);
                        for c in 0..c_vec {
                            let (z1r, z1i) = cmul_twiddle_avx2(
                                loadu_pd4(&x1r[c]),
                                loadu_pd4(&x1i[c]),
                                c1,
                                s1,
                                neg_one,
                            );
                            let (y0, y1) =
                                butterfly2_avx2(loadu_pd4(&x0r[c]), loadu_pd4(&x0i[c]), z1r, z1i);
                            storeu_pd4(&mut d0r[c], y0.0);
                            storeu_pd4(&mut d0i[c], y0.1);
                            storeu_pd4(&mut d1r[c], y1.0);
                            storeu_pd4(&mut d1i[c], y1.1);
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
                    let (x0r, _) = src_re[i0..i0 + w].as_chunks::<4>();
                    let (x0i, _) = src_im[i0..i0 + w].as_chunks::<4>();
                    let (x1r, _) = src_re[i1..i1 + w].as_chunks::<4>();
                    let (x1i, _) = src_im[i1..i1 + w].as_chunks::<4>();
                    let (x2r, _) = src_re[i2..i2 + w].as_chunks::<4>();
                    let (x2i, _) = src_im[i2..i2 + w].as_chunks::<4>();
                    let (dr0s, rem) = dst_re[o0..o0 + 2 * l * w + w].split_at_mut(l * w);
                    let (dr1s, dr2s) = rem.split_at_mut(l * w);
                    let (di0s, rem) = dst_im[o0..o0 + 2 * l * w + w].split_at_mut(l * w);
                    let (di1s, di2s) = rem.split_at_mut(l * w);
                    let (d0r, _) = dr0s[..w].as_chunks_mut::<4>();
                    let (d1r, _) = dr1s[..w].as_chunks_mut::<4>();
                    let (d2r, _) = dr2s[..w].as_chunks_mut::<4>();
                    let (d0i, _) = di0s[..w].as_chunks_mut::<4>();
                    let (d1i, _) = di1s[..w].as_chunks_mut::<4>();
                    let (d2i, _) = di2s[..w].as_chunks_mut::<4>();
                    if l == 1 {
                        for c in 0..c_vec {
                            let y = butterfly3_avx2(
                                loadu_pd4(&x0r[c]),
                                loadu_pd4(&x0i[c]),
                                loadu_pd4(&x1r[c]),
                                loadu_pd4(&x1i[c]),
                                loadu_pd4(&x2r[c]),
                                loadu_pd4(&x2i[c]),
                            );
                            storeu_pd4(&mut d0r[c], y[0].0);
                            storeu_pd4(&mut d0i[c], y[0].1);
                            storeu_pd4(&mut d1r[c], y[1].0);
                            storeu_pd4(&mut d1i[c], y[1].1);
                            storeu_pd4(&mut d2r[c], y[2].0);
                            storeu_pd4(&mut d2i[c], y[2].1);
                        }
                    } else {
                        let (c1, s1) = (_mm256_set1_pd(stage.cos[j]), _mm256_set1_pd(stage.sin[j]));
                        let (c2, s2) = (
                            _mm256_set1_pd(stage.cos[l + j]),
                            _mm256_set1_pd(stage.sin[l + j]),
                        );
                        for c in 0..c_vec {
                            let (z1r, z1i) = cmul_twiddle_avx2(
                                loadu_pd4(&x1r[c]),
                                loadu_pd4(&x1i[c]),
                                c1,
                                s1,
                                neg_one,
                            );
                            let (z2r, z2i) = cmul_twiddle_avx2(
                                loadu_pd4(&x2r[c]),
                                loadu_pd4(&x2i[c]),
                                c2,
                                s2,
                                neg_one,
                            );
                            let y = butterfly3_avx2(
                                loadu_pd4(&x0r[c]),
                                loadu_pd4(&x0i[c]),
                                z1r,
                                z1i,
                                z2r,
                                z2i,
                            );
                            storeu_pd4(&mut d0r[c], y[0].0);
                            storeu_pd4(&mut d0i[c], y[0].1);
                            storeu_pd4(&mut d1r[c], y[1].0);
                            storeu_pd4(&mut d1i[c], y[1].1);
                            storeu_pd4(&mut d2r[c], y[2].0);
                            storeu_pd4(&mut d2i[c], y[2].1);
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
                    let (x0r, _) = src_re[i0..i0 + w].as_chunks::<4>();
                    let (x0i, _) = src_im[i0..i0 + w].as_chunks::<4>();
                    let (x1r, _) = src_re[i1..i1 + w].as_chunks::<4>();
                    let (x1i, _) = src_im[i1..i1 + w].as_chunks::<4>();
                    let (x2r, _) = src_re[i2..i2 + w].as_chunks::<4>();
                    let (x2i, _) = src_im[i2..i2 + w].as_chunks::<4>();
                    let (x3r, _) = src_re[i3..i3 + w].as_chunks::<4>();
                    let (x3i, _) = src_im[i3..i3 + w].as_chunks::<4>();
                    let (dr0s, rem) = dst_re[o0..o0 + 3 * l * w + w].split_at_mut(l * w);
                    let (dr1s, rem) = rem.split_at_mut(l * w);
                    let (dr2s, dr3s) = rem.split_at_mut(l * w);
                    let (di0s, rem) = dst_im[o0..o0 + 3 * l * w + w].split_at_mut(l * w);
                    let (di1s, rem) = rem.split_at_mut(l * w);
                    let (di2s, di3s) = rem.split_at_mut(l * w);
                    let (d0r, _) = dr0s[..w].as_chunks_mut::<4>();
                    let (d1r, _) = dr1s[..w].as_chunks_mut::<4>();
                    let (d2r, _) = dr2s[..w].as_chunks_mut::<4>();
                    let (d3r, _) = dr3s[..w].as_chunks_mut::<4>();
                    let (d0i, _) = di0s[..w].as_chunks_mut::<4>();
                    let (d1i, _) = di1s[..w].as_chunks_mut::<4>();
                    let (d2i, _) = di2s[..w].as_chunks_mut::<4>();
                    let (d3i, _) = di3s[..w].as_chunks_mut::<4>();
                    if l == 1 {
                        for c in 0..c_vec {
                            let y = butterfly4_avx2(
                                loadu_pd4(&x0r[c]),
                                loadu_pd4(&x0i[c]),
                                loadu_pd4(&x1r[c]),
                                loadu_pd4(&x1i[c]),
                                loadu_pd4(&x2r[c]),
                                loadu_pd4(&x2i[c]),
                                loadu_pd4(&x3r[c]),
                                loadu_pd4(&x3i[c]),
                            );
                            storeu_pd4(&mut d0r[c], y[0].0);
                            storeu_pd4(&mut d0i[c], y[0].1);
                            storeu_pd4(&mut d1r[c], y[1].0);
                            storeu_pd4(&mut d1i[c], y[1].1);
                            storeu_pd4(&mut d2r[c], y[2].0);
                            storeu_pd4(&mut d2i[c], y[2].1);
                            storeu_pd4(&mut d3r[c], y[3].0);
                            storeu_pd4(&mut d3i[c], y[3].1);
                        }
                    } else {
                        let (c1, s1) = (_mm256_set1_pd(stage.cos[j]), _mm256_set1_pd(stage.sin[j]));
                        let (c2, s2) = (
                            _mm256_set1_pd(stage.cos[l + j]),
                            _mm256_set1_pd(stage.sin[l + j]),
                        );
                        let (c3, s3) = (
                            _mm256_set1_pd(stage.cos[2 * l + j]),
                            _mm256_set1_pd(stage.sin[2 * l + j]),
                        );
                        for c in 0..c_vec {
                            let (z1r, z1i) = cmul_twiddle_avx2(
                                loadu_pd4(&x1r[c]),
                                loadu_pd4(&x1i[c]),
                                c1,
                                s1,
                                neg_one,
                            );
                            let (z2r, z2i) = cmul_twiddle_avx2(
                                loadu_pd4(&x2r[c]),
                                loadu_pd4(&x2i[c]),
                                c2,
                                s2,
                                neg_one,
                            );
                            let (z3r, z3i) = cmul_twiddle_avx2(
                                loadu_pd4(&x3r[c]),
                                loadu_pd4(&x3i[c]),
                                c3,
                                s3,
                                neg_one,
                            );
                            let y = butterfly4_avx2(
                                loadu_pd4(&x0r[c]),
                                loadu_pd4(&x0i[c]),
                                z1r,
                                z1i,
                                z2r,
                                z2i,
                                z3r,
                                z3i,
                            );
                            storeu_pd4(&mut d0r[c], y[0].0);
                            storeu_pd4(&mut d0i[c], y[0].1);
                            storeu_pd4(&mut d1r[c], y[1].0);
                            storeu_pd4(&mut d1i[c], y[1].1);
                            storeu_pd4(&mut d2r[c], y[2].0);
                            storeu_pd4(&mut d2i[c], y[2].1);
                            storeu_pd4(&mut d3r[c], y[3].0);
                            storeu_pd4(&mut d3i[c], y[3].1);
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
                    let (x0r, _) = src_re[i0..i0 + w].as_chunks::<4>();
                    let (x0i, _) = src_im[i0..i0 + w].as_chunks::<4>();
                    let (x1r, _) = src_re[i1..i1 + w].as_chunks::<4>();
                    let (x1i, _) = src_im[i1..i1 + w].as_chunks::<4>();
                    let (x2r, _) = src_re[i2..i2 + w].as_chunks::<4>();
                    let (x2i, _) = src_im[i2..i2 + w].as_chunks::<4>();
                    let (x3r, _) = src_re[i3..i3 + w].as_chunks::<4>();
                    let (x3i, _) = src_im[i3..i3 + w].as_chunks::<4>();
                    let (x4r, _) = src_re[i4..i4 + w].as_chunks::<4>();
                    let (x4i, _) = src_im[i4..i4 + w].as_chunks::<4>();
                    let (dr0s, rem) = dst_re[o0..o0 + 4 * l * w + w].split_at_mut(l * w);
                    let (dr1s, rem) = rem.split_at_mut(l * w);
                    let (dr2s, rem) = rem.split_at_mut(l * w);
                    let (dr3s, dr4s) = rem.split_at_mut(l * w);
                    let (di0s, rem) = dst_im[o0..o0 + 4 * l * w + w].split_at_mut(l * w);
                    let (di1s, rem) = rem.split_at_mut(l * w);
                    let (di2s, rem) = rem.split_at_mut(l * w);
                    let (di3s, di4s) = rem.split_at_mut(l * w);
                    let (d0r, _) = dr0s[..w].as_chunks_mut::<4>();
                    let (d1r, _) = dr1s[..w].as_chunks_mut::<4>();
                    let (d2r, _) = dr2s[..w].as_chunks_mut::<4>();
                    let (d3r, _) = dr3s[..w].as_chunks_mut::<4>();
                    let (d4r, _) = dr4s[..w].as_chunks_mut::<4>();
                    let (d0i, _) = di0s[..w].as_chunks_mut::<4>();
                    let (d1i, _) = di1s[..w].as_chunks_mut::<4>();
                    let (d2i, _) = di2s[..w].as_chunks_mut::<4>();
                    let (d3i, _) = di3s[..w].as_chunks_mut::<4>();
                    let (d4i, _) = di4s[..w].as_chunks_mut::<4>();
                    if l == 1 {
                        for c in 0..c_vec {
                            let y = butterfly5_avx2(
                                loadu_pd4(&x0r[c]),
                                loadu_pd4(&x0i[c]),
                                loadu_pd4(&x1r[c]),
                                loadu_pd4(&x1i[c]),
                                loadu_pd4(&x2r[c]),
                                loadu_pd4(&x2i[c]),
                                loadu_pd4(&x3r[c]),
                                loadu_pd4(&x3i[c]),
                                loadu_pd4(&x4r[c]),
                                loadu_pd4(&x4i[c]),
                            );
                            storeu_pd4(&mut d0r[c], y[0].0);
                            storeu_pd4(&mut d0i[c], y[0].1);
                            storeu_pd4(&mut d1r[c], y[1].0);
                            storeu_pd4(&mut d1i[c], y[1].1);
                            storeu_pd4(&mut d2r[c], y[2].0);
                            storeu_pd4(&mut d2i[c], y[2].1);
                            storeu_pd4(&mut d3r[c], y[3].0);
                            storeu_pd4(&mut d3i[c], y[3].1);
                            storeu_pd4(&mut d4r[c], y[4].0);
                            storeu_pd4(&mut d4i[c], y[4].1);
                        }
                    } else {
                        let (c1, s1) = (_mm256_set1_pd(stage.cos[j]), _mm256_set1_pd(stage.sin[j]));
                        let (c2, s2) = (
                            _mm256_set1_pd(stage.cos[l + j]),
                            _mm256_set1_pd(stage.sin[l + j]),
                        );
                        let (c3, s3) = (
                            _mm256_set1_pd(stage.cos[2 * l + j]),
                            _mm256_set1_pd(stage.sin[2 * l + j]),
                        );
                        let (c4, s4) = (
                            _mm256_set1_pd(stage.cos[3 * l + j]),
                            _mm256_set1_pd(stage.sin[3 * l + j]),
                        );
                        for c in 0..c_vec {
                            let (z1r, z1i) = cmul_twiddle_avx2(
                                loadu_pd4(&x1r[c]),
                                loadu_pd4(&x1i[c]),
                                c1,
                                s1,
                                neg_one,
                            );
                            let (z2r, z2i) = cmul_twiddle_avx2(
                                loadu_pd4(&x2r[c]),
                                loadu_pd4(&x2i[c]),
                                c2,
                                s2,
                                neg_one,
                            );
                            let (z3r, z3i) = cmul_twiddle_avx2(
                                loadu_pd4(&x3r[c]),
                                loadu_pd4(&x3i[c]),
                                c3,
                                s3,
                                neg_one,
                            );
                            let (z4r, z4i) = cmul_twiddle_avx2(
                                loadu_pd4(&x4r[c]),
                                loadu_pd4(&x4i[c]),
                                c4,
                                s4,
                                neg_one,
                            );
                            let y = butterfly5_avx2(
                                loadu_pd4(&x0r[c]),
                                loadu_pd4(&x0i[c]),
                                z1r,
                                z1i,
                                z2r,
                                z2i,
                                z3r,
                                z3i,
                                z4r,
                                z4i,
                            );
                            storeu_pd4(&mut d0r[c], y[0].0);
                            storeu_pd4(&mut d0i[c], y[0].1);
                            storeu_pd4(&mut d1r[c], y[1].0);
                            storeu_pd4(&mut d1i[c], y[1].1);
                            storeu_pd4(&mut d2r[c], y[2].0);
                            storeu_pd4(&mut d2i[c], y[2].1);
                            storeu_pd4(&mut d3r[c], y[3].0);
                            storeu_pd4(&mut d3i[c], y[3].1);
                            storeu_pd4(&mut d4r[c], y[4].0);
                            storeu_pd4(&mut d4i[c], y[4].1);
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
