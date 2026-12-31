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
    __m128d, __m256d, __m512d, __m512i, _mm_add_pd, _mm_cvtsd_f64, _mm_fmadd_pd, _mm_fmadd_sd,
    _mm_loadu_pd, _mm_set_sd, _mm_set1_pd, _mm_storeu_pd, _mm_sub_pd, _mm256_add_pd, _mm256_and_pd,
    _mm256_castpd256_pd128, _mm256_castsi256_pd, _mm256_cmpeq_epi64, _mm256_extractf128_pd,
    _mm256_fmadd_pd, _mm256_fmsub_pd, _mm256_mul_pd, _mm256_or_si256, _mm256_set1_epi64x,
    _mm256_set1_pd, _mm256_setzero_si256, _mm256_sub_pd, _mm256_testz_si256, _mm512_add_epi32,
    _mm512_add_pd, _mm512_and_pd, _mm512_and_si512, _mm512_castpd_si512, _mm512_castpd512_pd256,
    _mm512_castsi512_pd, _mm512_castsi512_si256, _mm512_cmpeq_epi32_mask, _mm512_div_pd,
    _mm512_extractf64x4_pd, _mm512_extracti64x4_epi64, _mm512_fmadd_pd, _mm512_fmsub_pd,
    _mm512_fnmadd_pd, _mm512_loadu_pd, _mm512_loadu_si512, _mm512_max_epu32, _mm512_min_epu32,
    _mm512_mul_pd, _mm512_set1_epi32, _mm512_set1_epi64, _mm512_set1_pd, _mm512_setzero_pd,
    _mm512_setzero_si512, _mm512_storeu_si512, _mm512_sub_pd,
};

use linearspan_core::{MatMut, MatRef, two_sum};

use super::packing_par::with_col_slices_8_mut;
use super::x86_avx2::has_avx2_fma;
use super::x86_avx2_direct::{loadu_pd4, storeu_pd4};
use super::x86_avx512_blas12::{ZMM_BLAS1_F64_MIN, has_avx512, loadu_pd8, storeu_pd8};
use super::x86_avx512_direct::transpose8x8_from;

#[cfg(not(miri))]
const TRSM_LEAF_MAX: usize = 32;
#[cfg(miri)]
const TRSM_LEAF_MAX: usize = 16;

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
        let (vh0, vh1) = (loadu_pd8(h0), loadu_pd8(h1));
        let (vl0, vl1) = (loadu_pd8(l0), loadu_pd8(l1));
        let (vx0, vx1) = (loadu_pd8(x0), loadu_pd8(x1));
        let (s0, e0) = two_sum_pd8(vh0, vx0);
        let (s1, e1) = two_sum_pd8(vh1, vx1);
        let (nh0, nl0) = two_sum_pd8(s0, _mm512_add_pd(vl0, e0));
        let (nh1, nl1) = two_sum_pd8(s1, _mm512_add_pd(vl1, e1));
        storeu_pd8(h0, nh0);
        storeu_pd8(l0, nl0);
        storeu_pd8(h1, nh1);
        storeu_pd8(l1, nl1);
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
#[target_feature(enable = "avx512f,avx512dq,avx512vl,fma")]
fn accum_max_hi_epu32_zmm(acc: __m512i, v: __m512d) -> __m512i {
    let bits = _mm512_castpd_si512(v);
    _mm512_max_epu32(acc, _mm512_add_epi32(bits, bits))
}

#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,fma")]
fn max_hi_epu32_lt_zmm(acc: __m512i, exp_limit: u32) -> bool {
    let thresh = _mm512_set1_epi32((exp_limit << 21) as i32);
    (_mm512_cmpeq_epi32_mask(_mm512_min_epu32(acc, thresh), thresh) & 0xAAAA) == 0
}

#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,fma")]
fn slices_exp_lt3_avx512_impl(a: &[f64], b: &[f64], c: &[f64], exp_limit: u32) -> bool {
    if exp_limit > 2047 {
        return true;
    }
    let lim = u64::from(exp_limit) << 52;
    let ((ba, ra), (bb, rb), (bc, rc)) =
        (a.as_chunks::<8>(), b.as_chunks::<8>(), c.as_chunks::<8>());
    if ra.iter().zip(rb).zip(rc).rev().any(|((&xa, &xb), &xc)| {
        (xa.to_bits() & (u64::MAX >> 1)) >= lim
            || (xb.to_bits() & (u64::MAX >> 1)) >= lim
            || (xc.to_bits() & (u64::MAX >> 1)) >= lim
    }) {
        return false;
    }
    let mut m0 = _mm512_setzero_si512();
    let mut m1 = _mm512_setzero_si512();
    let mut m2 = _mm512_setzero_si512();
    for ((qa, qb), qc) in ba.iter().zip(bb).zip(bc).rev() {
        m0 = accum_max_hi_epu32_zmm(m0, loadu_pd8(qa));
        m1 = accum_max_hi_epu32_zmm(m1, loadu_pd8(qb));
        m2 = accum_max_hi_epu32_zmm(m2, loadu_pd8(qc));
    }
    let m = _mm512_max_epu32(_mm512_max_epu32(m0, m1), m2);
    max_hi_epu32_lt_zmm(m, exp_limit)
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
fn checked_dd_add_lanes_avx512_fma(
    sum_hi: &mut [f64],
    sum_lo: &mut [f64],
    x: &[f64],
    exp_limit: u32,
) -> bool {
    if !slices_exp_lt3_avx512_impl(sum_hi, sum_lo, x, exp_limit) {
        return false;
    }
    dd_add_lanes_avx512_fma(sum_hi, sum_lo, x);
    true
}

#[inline]
pub(crate) fn try_checked_dd_add_lanes_avx512(
    sum_hi: &mut [f64],
    sum_lo: &mut [f64],
    x: &[f64],
    exp_limit: u32,
) -> Option<bool> {
    let n = x.len().min(sum_hi.len()).min(sum_lo.len());
    if n < ZMM_BLAS1_F64_MIN || !has_avx512() {
        return None;
    }
    // SAFETY: `has_avx512()` verified `avx512f,avx512dq,avx512vl,fma`; slices are equal-length and bounds-checked.
    Some(unsafe {
        checked_dd_add_lanes_avx512_fma(&mut sum_hi[..n], &mut sum_lo[..n], &x[..n], exp_limit)
    })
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

// --- Canonical `16`-Lane `Dot2` (`dot2_16way`) for `compensated_dot` (`n >= 64`) ---

#[inline(always)]
fn merge_dot2_scalar(left: (f64, f64), right: (f64, f64)) -> (f64, f64) {
    let s = left.0 + right.0;
    let v = s - left.0;
    let e = (left.0 - (s - v)) + (right.0 - v);
    (s, (left.1 + right.1) + e)
}

#[inline(always)]
fn dot2_scalar_tail_step(s: &mut f64, c: &mut f64, m: &mut f64, x: f64, y: f64) {
    let p = x * y;
    let ep = x.mul_add(y, -p);
    let t = *s + p;
    let v = t - *s;
    let es = (*s - (t - v)) + (p - v);
    *s = t;
    *c += ep + es;
    *m += p.abs();
}

#[inline]
#[target_feature(enable = "fma")]
fn loadu_pd2(src: &[f64; 2]) -> __m128d {
    // SAFETY: `src` is a live shared `[f64; 2]` (16B provenance); unaligned load; SSE2 baseline.
    unsafe { _mm_loadu_pd(src.as_ptr()) }
}

#[inline]
#[target_feature(enable = "fma")]
fn storeu_pd2(dst: &mut [f64; 2], v: __m128d) {
    // SAFETY: `dst` is an exclusive `[f64; 2]` (16B provenance); unaligned store; SSE2 baseline.
    unsafe { _mm_storeu_pd(dst.as_mut_ptr(), v) }
}

#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,fma")]
fn loadu_pd8_eft(src: &[f64; 8]) -> __m512d {
    // SAFETY: `src` is a live shared `[f64; 8]` (64B provenance); unaligned load; `avx512f` active.
    unsafe { _mm512_loadu_pd(src.as_ptr()) }
}

type Dot2Acc8 = (__m512d, __m512d, __m512d);

#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,fma")]
fn dot2_step_pd8(
    (s, c, m): Dot2Acc8,
    vx: __m512d,
    vy: __m512d,
    (abs_mask, one): (__m512d, __m512d),
) -> Dot2Acc8 {
    let p = _mm512_mul_pd(vx, vy);
    let ep = _mm512_fmsub_pd(vx, vy, p);
    let t = _mm512_add_pd(s, p);
    let v = _mm512_sub_pd(t, s);
    let tv = _mm512_sub_pd(t, v);
    let stv = _mm512_sub_pd(s, tv);
    let pv = _mm512_fmsub_pd(one, p, v);
    let es = _mm512_add_pd(stv, pv);
    let et = _mm512_fmadd_pd(one, ep, es);
    let c_new = _mm512_fmadd_pd(one, et, c);
    let m_new = _mm512_fmadd_pd(one, _mm512_and_pd(p, abs_mask), m);
    (t, c_new, m_new)
}

/// Pure-SSA interleaved 16-element AVX-512 `Dot2` step balancing FMA (`11`) and FADD (`11`) pipes
/// via exact IEEE-754 `1.0` FMA identities (`0`-ULP identical to scalar `dot2_16way`, `<= 16` live
/// ZMM registers = `0` Windows x64 spills). Syntactically inlined via macro to avoid `E0518`
/// (`#[inline(always)]` + `#[target_feature]`) on MSRV `1.89`.
macro_rules! dot2_pair16_ssa {
    ($s0:ident, $c0:ident, $m0:ident, $s1:ident, $c1:ident, $m1:ident, $ka:expr, $kb:expr, $abs_mask:expr, $one:expr) => {{
        let (ca, cb) = ($ka.as_chunks::<8>().0, $kb.as_chunks::<8>().0);
        let (vx0, vy0) = (loadu_pd8_eft(&ca[0]), loadu_pd8_eft(&cb[0]));
        let (vx1, vy1) = (loadu_pd8_eft(&ca[1]), loadu_pd8_eft(&cb[1]));
        let p0 = _mm512_mul_pd(vx0, vy0);
        let p1 = _mm512_mul_pd(vx1, vy1);
        let ep0 = _mm512_fmsub_pd(vx0, vy0, p0);
        let ep1 = _mm512_fmsub_pd(vx1, vy1, p1);
        let t0 = _mm512_add_pd($s0, p0);
        let t1 = _mm512_add_pd($s1, p1);
        $m0 = _mm512_fmadd_pd($one, _mm512_and_pd(p0, $abs_mask), $m0);
        $m1 = _mm512_fmadd_pd($one, _mm512_and_pd(p1, $abs_mask), $m1);
        let v0 = _mm512_sub_pd(t0, $s0);
        let v1 = _mm512_sub_pd(t1, $s1);
        let pv0 = _mm512_fmsub_pd($one, p0, v0);
        let pv1 = _mm512_fmsub_pd($one, p1, v1);
        let tv0 = _mm512_sub_pd(t0, v0);
        let tv1 = _mm512_sub_pd(t1, v1);
        let stv0 = _mm512_sub_pd($s0, tv0);
        let stv1 = _mm512_sub_pd($s1, tv1);
        let es0 = _mm512_add_pd(stv0, pv0);
        let es1 = _mm512_add_pd(stv1, pv1);
        let et0 = _mm512_fmadd_pd($one, ep0, es0);
        let et1 = _mm512_fmadd_pd($one, ep1, es1);
        $s0 = t0;
        $s1 = t1;
        $c0 = _mm512_fmadd_pd($one, et0, $c0);
        $c1 = _mm512_add_pd($c1, et1);
    }};
}

#[inline]
#[target_feature(enable = "avx2,fma")]
fn dot2_step_pd4(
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
    let es = _mm256_add_pd(_mm256_sub_pd(*s, _mm256_sub_pd(t, v)), _mm256_sub_pd(p, v));
    *s = t;
    *c = _mm256_add_pd(*c, _mm256_add_pd(ep, es));
    *m = _mm256_add_pd(*m, _mm256_and_pd(p, abs_mask));
}

#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,fma")]
fn merge_dot2_pd8(
    (sa, ca): (__m512d, __m512d),
    (sb, cb): (__m512d, __m512d),
) -> (__m512d, __m512d) {
    let s = _mm512_add_pd(sa, sb);
    let v = _mm512_sub_pd(s, sa);
    let e = _mm512_add_pd(_mm512_sub_pd(sa, _mm512_sub_pd(s, v)), _mm512_sub_pd(sb, v));
    (s, _mm512_add_pd(_mm512_add_pd(ca, cb), e))
}

#[inline]
#[target_feature(enable = "avx2,fma")]
fn merge_dot2_pd4(
    (sa, ca): (__m256d, __m256d),
    (sb, cb): (__m256d, __m256d),
) -> (__m256d, __m256d) {
    let s = _mm256_add_pd(sa, sb);
    let v = _mm256_sub_pd(s, sa);
    let e = _mm256_add_pd(_mm256_sub_pd(sa, _mm256_sub_pd(s, v)), _mm256_sub_pd(sb, v));
    (s, _mm256_add_pd(_mm256_add_pd(ca, cb), e))
}

#[inline]
#[target_feature(enable = "avx2,fma")]
fn merge_dot2_pd2(
    (sa, ca): (__m128d, __m128d),
    (sb, cb): (__m128d, __m128d),
) -> (__m128d, __m128d) {
    let s = _mm_add_pd(sa, sb);
    let v = _mm_sub_pd(s, sa);
    let e = _mm_add_pd(_mm_sub_pd(sa, _mm_sub_pd(s, v)), _mm_sub_pd(sb, v));
    (s, _mm_add_pd(_mm_add_pd(ca, cb), e))
}

#[inline]
#[target_feature(enable = "avx2,fma")]
fn finish_dot2_pd4(s4: __m256d, c4: __m256d, m4: __m256d) -> (f64, f64) {
    let (s2, c2) = merge_dot2_pd2(
        (_mm256_castpd256_pd128(s4), _mm256_castpd256_pd128(c4)),
        (
            _mm256_extractf128_pd::<1>(s4),
            _mm256_extractf128_pd::<1>(c4),
        ),
    );
    let m2 = _mm_add_pd(_mm256_castpd256_pd128(m4), _mm256_extractf128_pd::<1>(m4));
    let (mut sa, mut ca, mut ma) = ([0.0_f64; 2], [0.0_f64; 2], [0.0_f64; 2]);
    storeu_pd2(&mut sa, s2);
    storeu_pd2(&mut ca, c2);
    storeu_pd2(&mut ma, m2);
    let (sum, comp) = merge_dot2_scalar((sa[0], ca[0]), (sa[1], ca[1]));
    (sum + comp, ma[0] + ma[1])
}

/// 16-lane AVX-512 `Dot2` (`2` independent `__m512d` triples, `2x` 32-elem unroll, 50/50 FMA/FADD
/// pipe balance) with Miri-clean scalar tail and deterministic `16 -> 8 -> 4 -> 2 -> 1` merge tree.
#[target_feature(enable = "avx512f,avx512dq,avx512vl,fma")]
fn dot2_16way_avx512(a: &[f64], b: &[f64]) -> (f64, f64) {
    let (abs_mask, one) = (
        _mm512_castsi512_pd(_mm512_set1_epi64(i64::MAX)),
        _mm512_set1_pd(1.0),
    );
    let z = _mm512_setzero_pd();
    let (mut s0, mut c0, mut m0) = (z, z, z);
    let (mut s1, mut c1, mut m1) = (z, z, z);
    let ((a32, ra32), (b32, rb32)) = (a.as_chunks::<32>(), b.as_chunks::<32>());
    for (ka, kb) in a32.iter().zip(b32) {
        let (qa, qb) = (ka.as_chunks::<16>().0, kb.as_chunks::<16>().0);
        dot2_pair16_ssa!(s0, c0, m0, s1, c1, m1, &qa[0], &qb[0], abs_mask, one);
        dot2_pair16_ssa!(s0, c0, m0, s1, c1, m1, &qa[1], &qb[1], abs_mask, one);
    }
    let ((a16, ra), (b16, rb)) = (ra32.as_chunks::<16>(), rb32.as_chunks::<16>());
    for (ka, kb) in a16.iter().zip(b16) {
        dot2_pair16_ssa!(s0, c0, m0, s1, c1, m1, ka, kb, abs_mask, one);
    }
    let rem = ra.len();
    if rem >= 8 {
        let (a8, b8) = (&ra.as_chunks::<8>().0[0], &rb.as_chunks::<8>().0[0]);
        (s0, c0, m0) = dot2_step_pd8(
            (s0, c0, m0),
            loadu_pd8_eft(a8),
            loadu_pd8_eft(b8),
            (abs_mask, one),
        );
        if rem > 8 {
            let (mut sa, mut ca, mut ma) = ([0.0_f64; 8], [0.0_f64; 8], [0.0_f64; 8]);
            storeu_pd8(&mut sa, s1);
            storeu_pd8(&mut ca, c1);
            storeu_pd8(&mut ma, m1);
            for (k, (&xv, &yv)) in ra[8..].iter().zip(&rb[8..]).enumerate() {
                dot2_scalar_tail_step(&mut sa[k], &mut ca[k], &mut ma[k], xv, yv);
            }
            (s1, c1, m1) = (loadu_pd8_eft(&sa), loadu_pd8_eft(&ca), loadu_pd8_eft(&ma));
        }
    } else if rem > 0 {
        let (mut sa, mut ca, mut ma) = ([0.0_f64; 8], [0.0_f64; 8], [0.0_f64; 8]);
        storeu_pd8(&mut sa, s0);
        storeu_pd8(&mut ca, c0);
        storeu_pd8(&mut ma, m0);
        for (k, (&xv, &yv)) in ra.iter().zip(rb).enumerate() {
            dot2_scalar_tail_step(&mut sa[k], &mut ca[k], &mut ma[k], xv, yv);
        }
        (s0, c0, m0) = (loadu_pd8_eft(&sa), loadu_pd8_eft(&ca), loadu_pd8_eft(&ma));
    }
    let (s8, c8) = merge_dot2_pd8((s0, c0), (s1, c1));
    let m8 = _mm512_add_pd(m0, m1);
    let (s4, c4) = merge_dot2_pd4(
        (_mm512_castpd512_pd256(s8), _mm512_castpd512_pd256(c8)),
        (
            _mm512_extractf64x4_pd::<1>(s8),
            _mm512_extractf64x4_pd::<1>(c8),
        ),
    );
    let m4 = _mm256_add_pd(_mm512_castpd512_pd256(m8), _mm512_extractf64x4_pd::<1>(m8));
    finish_dot2_pd4(s4, c4, m4)
}

/// L1d-striped (`256`-element blocks, 2 passes × `2` YMM triples = `0` YMM spills) AVX2+FMA
/// 16-lane `Dot2`, strictly `0`-ULP identical to [`dot2_16way_avx512`] and scalar `dot2_16way`.
#[target_feature(enable = "avx2,fma")]
fn dot2_16way_avx2_fma(a: &[f64], b: &[f64]) -> (f64, f64) {
    let abs_mask = _mm256_castsi256_pd(_mm256_set1_epi64x(i64::MAX));
    let (mut s_all, mut c_all, mut m_all) =
        ([[0.0_f64; 4]; 4], [[0.0_f64; 4]; 4], [[0.0_f64; 4]; 4]);
    let mut run_half = |a_blk: &[[f64; 16]], b_blk: &[[f64; 16]], half: usize| {
        let idx0 = half * 2;
        let idx1 = idx0 + 1;
        let (mut s0, mut c0, mut m0) = (
            loadu_pd4(&s_all[idx0]),
            loadu_pd4(&c_all[idx0]),
            loadu_pd4(&m_all[idx0]),
        );
        let (mut s1, mut c1, mut m1) = (
            loadu_pd4(&s_all[idx1]),
            loadu_pd4(&c_all[idx1]),
            loadu_pd4(&m_all[idx1]),
        );
        for (ka, kb) in a_blk.iter().zip(b_blk) {
            let (ca, cb) = (ka.as_chunks::<4>().0, kb.as_chunks::<4>().0);
            dot2_step_pd4(
                &mut s0,
                &mut c0,
                &mut m0,
                loadu_pd4(&ca[idx0]),
                loadu_pd4(&cb[idx0]),
                abs_mask,
            );
            dot2_step_pd4(
                &mut s1,
                &mut c1,
                &mut m1,
                loadu_pd4(&ca[idx1]),
                loadu_pd4(&cb[idx1]),
                abs_mask,
            );
        }
        storeu_pd4(&mut s_all[idx0], s0);
        storeu_pd4(&mut c_all[idx0], c0);
        storeu_pd4(&mut m_all[idx0], m0);
        storeu_pd4(&mut s_all[idx1], s1);
        storeu_pd4(&mut c_all[idx1], c1);
        storeu_pd4(&mut m_all[idx1], m1);
    };
    let ((a16, ra), (b16, rb)) = (a.as_chunks::<16>(), b.as_chunks::<16>());
    for (ba, bb) in a16.chunks(16).zip(b16.chunks(16)) {
        run_half(ba, bb, 0);
        run_half(ba, bb, 1);
    }
    for (k, (&xv, &yv)) in ra.iter().zip(rb).enumerate() {
        dot2_scalar_tail_step(
            &mut s_all[k / 4][k & 3],
            &mut c_all[k / 4][k & 3],
            &mut m_all[k / 4][k & 3],
            xv,
            yv,
        );
    }
    let (q0s, q0c) = merge_dot2_pd4(
        (loadu_pd4(&s_all[0]), loadu_pd4(&c_all[0])),
        (loadu_pd4(&s_all[2]), loadu_pd4(&c_all[2])),
    );
    let q0m = _mm256_add_pd(loadu_pd4(&m_all[0]), loadu_pd4(&m_all[2]));
    let (q1s, q1c) = merge_dot2_pd4(
        (loadu_pd4(&s_all[1]), loadu_pd4(&c_all[1])),
        (loadu_pd4(&s_all[3]), loadu_pd4(&c_all[3])),
    );
    let q1m = _mm256_add_pd(loadu_pd4(&m_all[1]), loadu_pd4(&m_all[3]));
    let (s4, c4) = merge_dot2_pd4((q0s, q0c), (q1s, q1c));
    let m4 = _mm256_add_pd(q0m, q1m);
    finish_dot2_pd4(s4, c4, m4)
}

#[inline]
pub(super) fn try_dot2_16way_x86(a: &[f64], b: &[f64]) -> Option<(f64, f64)> {
    let n = a.len().min(b.len());
    if n == 0 {
        return None;
    }
    if has_avx512() {
        // SAFETY: `has_avx512()` verified `avx512f,avx512dq,avx512vl,fma`; shared slices valid.
        return Some(unsafe { dot2_16way_avx512(&a[..n], &b[..n]) });
    }
    if has_avx2_fma() {
        // SAFETY: `has_avx2_fma()` verified `avx2,fma`; shared slices valid.
        return Some(unsafe { dot2_16way_avx2_fma(&a[..n], &b[..n]) });
    }
    None
}

const SHORT_FMA_MAX: usize = 15;
const SHORT_XPBY_XMM_MAX: usize = 3;

/// Strictly 128-bit XMM short `axpy` for `1 <= n <= 3` (`< 1` YMM vector).
/// Touches zero YMM registers so LLVM's `X86VZeroUpper` pass emits zero `vzeroupper` instructions.
#[inline]
#[target_feature(enable = "fma")]
fn axpy_short_xmm_fma_impl(alpha: f64, x: &[f64], y: &mut [f64]) {
    let n = x.len().min(y.len());
    let av = _mm_set1_pd(alpha);
    if let (Some(x2), Some(y2)) = (x[..n].first_chunk::<2>(), y[..n].first_chunk_mut::<2>()) {
        storeu_pd2(y2, _mm_fmadd_pd(av, loadu_pd2(x2), loadu_pd2(y2)));
    }
    if (n & 1) != 0 {
        let i = n - 1;
        y[i] = _mm_cvtsd_f64(_mm_fmadd_sd(av, _mm_set_sd(x[i]), _mm_set_sd(y[i])));
    }
}

/// Dual-pipe YMM short `axpy` for `4 <= n <= 15` (`8 + 4` YMM + branchless `2` XMM + `1` scalar).
/// Skips AVX-512 and alignment-peel overhead while keeping `#[inline]` for `with_fma`.
#[inline]
#[target_feature(enable = "avx2,fma")]
fn axpy_short_avx2_fma_impl(alpha: f64, x: &[f64], y: &mut [f64]) {
    let n = x.len().min(y.len());
    let av = _mm256_set1_pd(alpha);
    let ((x8, xr8), (y8, yr8)) = (x[..n].as_chunks::<8>(), y[..n].as_chunks_mut::<8>());
    for (xb, yb) in x8.iter().zip(y8) {
        let (xa, ya) = (xb.as_chunks::<4>().0, yb.as_chunks_mut::<4>().0);
        let r0 = _mm256_fmadd_pd(av, loadu_pd4(&xa[0]), loadu_pd4(&ya[0]));
        let r1 = _mm256_fmadd_pd(av, loadu_pd4(&xa[1]), loadu_pd4(&ya[1]));
        storeu_pd4(&mut ya[0], r0);
        storeu_pd4(&mut ya[1], r1);
    }
    let (xr4, yr4) = if let (Some((x4, xt)), Some((y4, yt))) = (
        xr8.split_first_chunk::<4>(),
        yr8.split_first_chunk_mut::<4>(),
    ) {
        storeu_pd4(y4, _mm256_fmadd_pd(av, loadu_pd4(x4), loadu_pd4(y4)));
        (xt, yt)
    } else {
        (xr8, yr8)
    };
    let av2 = _mm256_castpd256_pd128(av);
    if let (Some(x2), Some(y2)) = (xr4.first_chunk::<2>(), yr4.first_chunk_mut::<2>()) {
        storeu_pd2(y2, _mm_fmadd_pd(av2, loadu_pd2(x2), loadu_pd2(y2)));
    }
    if (xr4.len() & 1) != 0 {
        let i = xr4.len() - 1;
        yr4[i] = _mm_cvtsd_f64(_mm_fmadd_sd(av2, _mm_set_sd(xr4[i]), _mm_set_sd(yr4[i])));
    }
}

/// Strictly 128-bit XMM short checked `xpby` for `1 <= n <= 3` (`< 1` YMM vector).
/// Touches zero YMM registers so LLVM's `X86VZeroUpper` pass emits zero `vzeroupper` instructions.
#[inline]
#[target_feature(enable = "fma")]
fn xpby_short_xmm_fma_impl(x: &[f64], beta: f64, y: &mut [f64]) -> bool {
    let n = x.len().min(y.len());
    let mut tmp = [0.0_f64; 4];
    let bv = _mm_set1_pd(beta);
    if let (Some(x2), Some(y2), Some(t2)) = (
        x[..n].first_chunk::<2>(),
        y[..n].first_chunk::<2>(),
        tmp[..n].first_chunk_mut::<2>(),
    ) {
        storeu_pd2(t2, _mm_fmadd_pd(bv, loadu_pd2(y2), loadu_pd2(x2)));
    }
    if (n & 1) != 0 {
        let i = n - 1;
        tmp[i] = _mm_cvtsd_f64(_mm_fmadd_sd(bv, _mm_set_sd(y[i]), _mm_set_sd(x[i])));
    }
    let mut bad = 0_u64;
    for &r in &tmp[..n] {
        bad |= (r.to_bits() & 0x7fff_ffff_ffff_ffff).wrapping_add(0x0010_0000_0000_0000);
    }
    let ok = (bad & 0x8000_0000_0000_0000) == 0;
    if ok {
        if let Some(y2) = y[..n].first_chunk_mut::<2>() {
            *y2 = [tmp[0], tmp[1]];
        }
        if (n & 1) != 0 {
            let i = n - 1;
            y[i] = tmp[i];
        }
    }
    ok
}

#[inline]
pub(crate) fn try_axpy_short_avx2_fma(alpha: f64, x: &[f64], y: &mut [f64]) -> bool {
    let n = x.len().min(y.len());
    if n > SHORT_FMA_MAX || !has_avx2_fma() {
        return false;
    }
    if n < 4 {
        // SAFETY: `has_avx2_fma()` verified `fma`; `x` and `y` have length >= `n`.
        unsafe { axpy_short_xmm_fma_impl(alpha, &x[..n], &mut y[..n]) };
    } else {
        // SAFETY: `has_avx2_fma()` verified `avx2,fma`; `x` and `y` have length >= `n`.
        unsafe { axpy_short_avx2_fma_impl(alpha, &x[..n], &mut y[..n]) };
    }
    true
}

#[inline]
pub(crate) fn try_xpby_short_avx2_fma(x: &[f64], beta: f64, y: &mut [f64]) -> Option<bool> {
    let n = x.len().min(y.len());
    if n > SHORT_XPBY_XMM_MAX || !has_avx2_fma() {
        return None;
    }
    // SAFETY: `has_avx2_fma()` verified `fma`; `x` and `y` have length >= `n`.
    Some(unsafe { xpby_short_xmm_fma_impl(&x[..n], beta, &mut y[..n]) })
}

// --- ZMM `16`-Column Left-Diagonal TRSM Leaves (`trsm_{lower,upper}_diag_avx512`) ---

#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,fma")]
fn has_zero_pd8(v: __m512d) -> bool {
    let abs_bits = _mm512_and_si512(_mm512_castpd_si512(v), _mm512_set1_epi64(i64::MAX));
    let z = _mm256_setzero_si256();
    let eq = _mm256_or_si256(
        _mm256_cmpeq_epi64(_mm512_castsi512_si256(abs_bits), z),
        _mm256_cmpeq_epi64(_mm512_extracti64x4_epi64::<1>(abs_bits), z),
    );
    _mm256_testz_si256(eq, eq) == 0
}

#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,fma")]
fn fnmadd_zero_skip_pd8(x: __m512d, c: f64, y: __m512d, has_z: bool) -> __m512d {
    if !has_z {
        return _mm512_fnmadd_pd(x, _mm512_set1_pd(c), y);
    }
    let (mut xs, mut ys) = ([0.0_f64; 8], [0.0_f64; 8]);
    storeu_pd8(&mut xs, x);
    storeu_pd8(&mut ys, y);
    for (&xv, yv) in xs.iter().zip(ys.iter_mut()) {
        if xv != 0.0 {
            *yv = (-xv).mul_add(c, *yv);
        }
    }
    loadu_pd8(&ys)
}

#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,fma")]
fn load_cols16_to_rows(
    b: &MatMut<'_, f64>,
    m: usize,
    j0: usize,
    rows: &mut [(__m512d, __m512d); TRSM_LEAF_MAX],
) {
    let (cs, data, m8) = (b.col_stride(), b.as_ref().as_storage_slice(), (m / 8) * 8);
    for blk in 0..(m / 8) {
        let r0 = blk * 8;
        let t0 = transpose8x8_from(|d| {
            loadu_pd8(&data[(j0 + d) * cs + r0..][..8].as_chunks::<8>().0[0])
        });
        let t1 = transpose8x8_from(|d| {
            loadu_pd8(&data[(j0 + 8 + d) * cs + r0..][..8].as_chunks::<8>().0[0])
        });
        for (dst, (&v0, &v1)) in rows[r0..r0 + 8].iter_mut().zip(t0.iter().zip(&t1)) {
            *dst = (v0, v1);
        }
    }
    for (off, row_dst) in rows[m8..m].iter_mut().enumerate() {
        let i = m8 + off;
        let lo: [f64; 8] = std::array::from_fn(|d| data[(j0 + d) * cs + i]);
        let hi: [f64; 8] = std::array::from_fn(|d| data[(j0 + 8 + d) * cs + i]);
        *row_dst = (loadu_pd8(&lo), loadu_pd8(&hi));
    }
}

#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,fma")]
fn store_rows_to_cols16(
    rows: &[(__m512d, __m512d); TRSM_LEAF_MAX],
    b: &mut MatMut<'_, f64>,
    m: usize,
    j0: usize,
) -> bool {
    let m8 = (m / 8) * 8;
    let write_half = |b: &mut MatMut<'_, f64>, col_off: usize, hi_half: bool| -> bool {
        with_col_slices_8_mut(b, 0, j0 + col_off, m, |mut cols| {
            for blk in 0..(m / 8) {
                let r0 = blk * 8;
                let t = transpose8x8_from(|d| {
                    if hi_half {
                        rows[r0 + d].1
                    } else {
                        rows[r0 + d].0
                    }
                });
                for (col, &v) in cols.iter_mut().zip(&t) {
                    storeu_pd8(&mut col[r0..r0 + 8].as_chunks_mut::<8>().0[0], v);
                }
            }
            for (off, &(v0, v1)) in rows[m8..m].iter().enumerate() {
                let mut tmp = [0.0_f64; 8];
                storeu_pd8(&mut tmp, if hi_half { v1 } else { v0 });
                for (col, &v) in cols.iter_mut().zip(&tmp) {
                    col[m8 + off] = v;
                }
            }
        })
        .is_some()
    };
    write_half(b, 0, false) && write_half(b, 8, true)
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl,fma")]
fn trsm_tri_diag_col_avx512_inner<const UPPER: bool>(
    (t_data, ldt): (&[f64], usize),
    unit_diag: bool,
    b: &mut MatMut<'_, f64>,
) -> usize {
    let (m, n) = b.shape();
    let full = (n / 16) * 16;
    let z = _mm512_setzero_pd();
    let mut rows = [(z, z); TRSM_LEAF_MAX];
    for j0 in (0..full).step_by(16) {
        load_cols16_to_rows(b, m, j0, &mut rows);
        for step in 0..m {
            let p = if UPPER { m - 1 - step } else { step };
            let (mut xp0, mut xp1) = rows[p];
            if UPPER || !unit_diag {
                let dv = _mm512_set1_pd(t_data[p * ldt + p]);
                xp0 = _mm512_div_pd(xp0, dv);
                xp1 = _mm512_div_pd(xp1, dv);
                rows[p] = (xp0, xp1);
            }
            let (z0, z1) = (has_zero_pd8(xp0), has_zero_pd8(xp1));
            let (r_slice, c_slice) = if UPPER {
                (&mut rows[..p], &t_data[p * ldt..p * ldt + p])
            } else {
                (&mut rows[p + 1..m], &t_data[p * ldt + p + 1..p * ldt + m])
            };
            if !z0 && !z1 {
                for (row_i, &c) in r_slice.iter_mut().zip(c_slice) {
                    let cv = _mm512_set1_pd(c);
                    row_i.0 = _mm512_fnmadd_pd(xp0, cv, row_i.0);
                    row_i.1 = _mm512_fnmadd_pd(xp1, cv, row_i.1);
                }
            } else {
                for (row_i, &c) in r_slice.iter_mut().zip(c_slice) {
                    row_i.0 = fnmadd_zero_skip_pd8(xp0, c, row_i.0, z0);
                    row_i.1 = fnmadd_zero_skip_pd8(xp1, c, row_i.1, z1);
                }
            }
        }
        if !store_rows_to_cols16(&rows, b, m, j0) {
            return j0;
        }
    }
    full
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl,fma")]
fn trsm_upper_diag_row_avx512_inner(
    (u_data, ldu): (&[f64], usize),
    b: &mut MatMut<'_, f64>,
) -> usize {
    let (m, n) = b.shape();
    let full = (n / 16) * 16;
    let z = _mm512_setzero_pd();
    let mut rows = [(z, z); TRSM_LEAF_MAX];
    for j0 in (0..full).step_by(16) {
        load_cols16_to_rows(b, m, j0, &mut rows);
        for i in (0..m).rev() {
            let dv = _mm512_set1_pd(u_data[i * ldu + i]);
            let coeff = &u_data[i * ldu + (i + 1)..i * ldu + m];
            let (c4, c_rem) = coeff.as_chunks::<4>();
            let (r4, r_rem) = rows[i + 1..m].as_chunks::<4>();
            let (mut s0, mut s1) = ([z; 4], [z; 4]);
            for (cs, rs) in c4.iter().zip(r4) {
                for ((&c, &(x0, x1)), (a0, a1)) in
                    cs.iter().zip(rs).zip(s0.iter_mut().zip(s1.iter_mut()))
                {
                    let cv = _mm512_set1_pd(c);
                    *a0 = _mm512_fmadd_pd(cv, x0, *a0);
                    *a1 = _mm512_fmadd_pd(cv, x1, *a1);
                }
            }
            let (mut rem0, mut rem1) = (z, z);
            for (&c, &(x0, x1)) in c_rem.iter().zip(r_rem) {
                let cv = _mm512_set1_pd(c);
                rem0 = _mm512_fmadd_pd(cv, x0, rem0);
                rem1 = _mm512_fmadd_pd(cv, x1, rem1);
            }
            let sum0 = _mm512_add_pd(
                _mm512_add_pd(_mm512_add_pd(s0[0], s0[1]), _mm512_add_pd(s0[2], s0[3])),
                rem0,
            );
            let sum1 = _mm512_add_pd(
                _mm512_add_pd(_mm512_add_pd(s1[0], s1[1]), _mm512_add_pd(s1[2], s1[3])),
                rem1,
            );
            rows[i] = (
                _mm512_div_pd(_mm512_sub_pd(rows[i].0, sum0), dv),
                _mm512_div_pd(_mm512_sub_pd(rows[i].1, sum1), dv),
            );
        }
        if !store_rows_to_cols16(&rows, b, m, j0) {
            return j0;
        }
    }
    full
}

/// Solve `full = (n / 16) * 16` RHS columns of diagonal lower block `L X = B` (`m <= TRSM_LEAF_MAX`)
/// in `16`-column (`2 x __m512d`) ZMM registers, returning columns solved (`0` if skipped).
pub(crate) fn try_trsm_lower_diag_avx512(
    l: MatRef<'_, f64>,
    unit_diag: bool,
    b: &mut MatMut<'_, f64>,
) -> usize {
    let (m, n) = b.shape();
    if m == 0
        || m > TRSM_LEAF_MAX
        || n < 16
        || !b.is_col_major()
        || (m > 1 && b.row_stride() != 1)
        || !has_avx512()
    {
        return 0;
    }
    if let Some(l_cm) = l.try_strided_col_major() {
        // SAFETY: `has_avx512()` verified AVX-512F/DQ/VL + FMA; `m <= TRSM_LEAF_MAX`, `b` col-major.
        return unsafe { trsm_tri_diag_col_avx512_inner::<false>(l_cm, unit_diag, b) };
    }
    let mut l_sub = [0.0_f64; TRSM_LEAF_MAX * TRSM_LEAF_MAX];
    for p in 0..m {
        if !unit_diag {
            l_sub[p * TRSM_LEAF_MAX + p] = l[(p, p)];
        }
        for i in (p + 1)..m {
            l_sub[p * TRSM_LEAF_MAX + i] = l[(i, p)];
        }
    }
    // SAFETY: `has_avx512()` verified AVX-512F/DQ/VL + FMA; `l_sub` is packed lower triangle.
    unsafe { trsm_tri_diag_col_avx512_inner::<false>((&l_sub, TRSM_LEAF_MAX), unit_diag, b) }
}

/// Solve `full = (n / 16) * 16` RHS columns of diagonal upper block `U X = B` (`m <= TRSM_LEAF_MAX`)
/// in `16`-column (`2 x __m512d`) ZMM registers, matching `trsv_upper_validated` to `0` ULP.
pub(crate) fn try_trsm_upper_diag_avx512(u: MatRef<'_, f64>, b: &mut MatMut<'_, f64>) -> usize {
    let (m, n) = b.shape();
    if m == 0
        || m > TRSM_LEAF_MAX
        || n < 16
        || !b.is_col_major()
        || (m > 1 && b.row_stride() != 1)
        || !has_avx512()
    {
        return 0;
    }
    if let Some(u_cm) = u.try_strided_col_major() {
        // SAFETY: `has_avx512()` verified AVX-512F/DQ/VL + FMA; `m <= TRSM_LEAF_MAX`, `b` col-major.
        return unsafe { trsm_tri_diag_col_avx512_inner::<true>(u_cm, false, b) };
    }
    if let Some(u_rm) = u.try_strided_row_major() {
        // SAFETY: `has_avx512()` verified AVX-512F/DQ/VL + FMA; `m <= TRSM_LEAF_MAX`, `b` col-major.
        return unsafe { trsm_upper_diag_row_avx512_inner(u_rm, b) };
    }
    let mut u_sup = [0.0_f64; TRSM_LEAF_MAX * TRSM_LEAF_MAX];
    for i in 0..m {
        for j in i..m {
            u_sup[i * TRSM_LEAF_MAX + j] = u[(i, j)];
        }
    }
    // SAFETY: `has_avx512()` verified AVX-512F/DQ/VL + FMA; `u_sup` is packed upper triangle.
    unsafe { trsm_upper_diag_row_avx512_inner((&u_sup, TRSM_LEAF_MAX), b) }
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
fn run_avx512<R>(kernel: impl FnOnce() -> R) -> R {
    kernel()
}

/// Execute `kernel` inside an `avx512f,avx512dq,avx512vl,fma` target-feature frame when
/// supported at runtime, falling back to `avx2,fma` or direct scalar execution otherwise.
#[inline]
pub(crate) fn with_simd<R>(kernel: impl FnOnce() -> R) -> R {
    if has_avx512() {
        // SAFETY: `has_avx512()` verified `avx512f`, `avx512dq`, `avx512vl`, and `fma`
        // support at runtime. `kernel` is a safe `FnOnce` moved by value, introducing no
        // pointer, alignment, bounds, or aliasing preconditions.
        return unsafe { run_avx512(kernel) };
    }
    super::x86_avx2_blas12::with_fma(kernel)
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

    #[test]
    fn dot2_16way_avx512_avx2_and_short_fma_match_scalar_zero_ulp() {
        let scalar_dot2_16 = |a: &[f64], b: &[f64]| -> (f64, f64) {
            let (mut s, mut c, mut m) = ([0.0_f64; 16], [0.0_f64; 16], [0.0_f64; 16]);
            for (i, (&xv, &yv)) in a.iter().zip(b).enumerate() {
                super::dot2_scalar_tail_step(
                    &mut s[i & 15],
                    &mut c[i & 15],
                    &mut m[i & 15],
                    xv,
                    yv,
                );
            }
            let (mut s8, mut c8, mut m8) = ([0.0; 8], [0.0; 8], [0.0; 8]);
            for k in 0..8 {
                (s8[k], c8[k]) = super::merge_dot2_scalar((s[k], c[k]), (s[k + 8], c[k + 8]));
                m8[k] = m[k] + m[k + 8];
            }
            let (mut s4, mut c4, mut m4) = ([0.0; 4], [0.0; 4], [0.0; 4]);
            for k in 0..4 {
                (s4[k], c4[k]) = super::merge_dot2_scalar((s8[k], c8[k]), (s8[k + 4], c8[k + 4]));
                m4[k] = m8[k] + m8[k + 4];
            }
            let l0 = super::merge_dot2_scalar((s4[0], c4[0]), (s4[2], c4[2]));
            let l1 = super::merge_dot2_scalar((s4[1], c4[1]), (s4[3], c4[3]));
            let (sum, comp) = super::merge_dot2_scalar(l0, l1);
            (sum + comp, (m4[0] + m4[2]) + (m4[1] + m4[3]))
        };
        let lens: &[usize] = if cfg!(miri) {
            &[1, 15, 16, 17, 64, 65, 129]
        } else {
            &[1, 7, 15, 16, 17, 63, 64, 65, 127, 128, 257, 513, 4099]
        };
        let max_n = *lens.last().unwrap();
        let raw_a: Vec<f64> = (0..max_n + 8)
            .map(|i| ((i * 29 + 7) % 101) as f64 * 0.125 - 6.25)
            .collect();
        let raw_b: Vec<f64> = (0..max_n + 8)
            .map(|i| ((i * 17 + 3) % 89) as f64 * 0.0625 - 2.75)
            .collect();
        let offsets: &[usize] = if cfg!(miri) { &[0, 3] } else { &[0, 1, 3, 7] };
        for &off in offsets {
            for &n in lens {
                let (a, b) = (&raw_a[off..off + n], &raw_b[off..off + n]);
                let want = scalar_dot2_16(a, b);
                if super::has_avx2_fma() {
                    // SAFETY: `has_avx2_fma()` verified above.
                    let g2 = unsafe { super::dot2_16way_avx2_fma(a, b) };
                    assert_eq!(g2.0.to_bits(), want.0.to_bits());
                    assert_eq!(g2.1.to_bits(), want.1.to_bits());
                }
                if has_avx512() {
                    // SAFETY: `has_avx512()` verified above.
                    let g5 = unsafe { super::dot2_16way_avx512(a, b) };
                    assert_eq!(g5.0.to_bits(), want.0.to_bits());
                    assert_eq!(g5.1.to_bits(), want.1.to_bits());
                }
            }
        }
        if super::has_avx2_fma() {
            for &off in &[0_usize, 1, 3] {
                for n in 0..=15_usize {
                    let x = &raw_a[off..off + n];
                    let y0 = &raw_b[off..off + n];
                    let mut ya = y0.to_vec();
                    assert!(super::try_axpy_short_avx2_fma(-1.375, x, &mut ya));
                    for i in 0..n {
                        assert_eq!(ya[i].to_bits(), (-1.375_f64).mul_add(x[i], y0[i]).to_bits());
                    }
                    if n <= 3 {
                        let mut yb = y0.to_vec();
                        assert_eq!(
                            super::try_xpby_short_avx2_fma(x, -0.625, &mut yb),
                            Some(true)
                        );
                        for i in 0..n {
                            assert_eq!(
                                yb[i].to_bits(),
                                (-0.625_f64).mul_add(y0[i], x[i]).to_bits()
                            );
                        }
                    }
                }
            }
            let mut y16 = raw_b[..16].to_vec();
            assert!(!super::try_axpy_short_avx2_fma(
                -1.375,
                &raw_a[..16],
                &mut y16
            ));
            assert_eq!(y16, raw_b[..16]);

            let mut y4 = raw_b[..4].to_vec();
            assert_eq!(
                super::try_xpby_short_avx2_fma(&raw_a[..4], -0.625, &mut y4),
                None
            );
            assert_eq!(y4, raw_b[..4]);

            for bad_len in [1_usize, 2, 3] {
                let mut y_bad = vec![1.0_f64; bad_len];
                y_bad[0] = -0.0;
                y_bad[bad_len - 1] = f64::MAX;
                let saved = y_bad.clone();
                assert_eq!(
                    super::try_xpby_short_avx2_fma(&vec![1.0; bad_len], 2.0, &mut y_bad),
                    Some(false)
                );
                for (g, s) in y_bad.iter().zip(&saved) {
                    assert_eq!(g.to_bits(), s.to_bits());
                }
            }
        }
    }
}
