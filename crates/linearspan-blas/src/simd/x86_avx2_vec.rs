//! Quarantined `x86_64` AVX2+FMA checked BLAS-1 vector kernels (`scale_into`,
//! `hadamard_mul_into`, `xpby`, `widen_f32_to_f64`, `dot_f32`, `argmax_abs`) and
//! L1d-blocked `4 x 4` tile-transpose microkernels (`f64 -> f64`, `f32 -> f32`, and
//! fused widening `f32 -> f64`).
//!
//! Every kernel maintains exact `0`-ULP parity with its paired pure-safe scalar
//! reference implementation across arbitrary alignments, tail lengths, subnormals,
//! signed zeros (`±0.0`), `±Inf`, and quiet/signaling `NaN` bit patterns.

#![allow(
    unsafe_code,
    reason = "Quarantined runtime-checked x86_64 AVX2+FMA checked BLAS-1 vector and 4x4 tile-transpose microkernels on bounds-checked slices."
)]

use core::any::TypeId;
use std::arch::x86_64::{
    __m128, __m128i, __m256d, __m256i, _mm_add_sd, _mm_castsi128_ps, _mm_cvtsd_f64, _mm_loadu_ps,
    _mm_loadu_si128, _mm_storeu_si128, _mm_unpackhi_epi32, _mm_unpackhi_epi64, _mm_unpacklo_epi32,
    _mm_unpacklo_epi64, _mm256_add_epi64, _mm256_add_pd, _mm256_and_si256, _mm256_blendv_epi8,
    _mm256_castpd_si256, _mm256_castpd256_pd128, _mm256_cmpgt_epi64, _mm256_cvtps_pd,
    _mm256_extractf128_pd, _mm256_fmadd_pd, _mm256_hadd_pd, _mm256_mul_pd, _mm256_set1_epi64x,
    _mm256_set1_pd, _mm256_setr_epi64x, _mm256_setzero_pd, _mm256_storeu_si256,
};

use linearspan_core::{Error, Float, MatMut, Result};

use super::stream::transpose4;
use super::x86_avx2::has_avx2_fma;
use super::x86_avx2_direct::{loadu_pd4, storeu_pd4};

/// Non-negative 63-bit magnitude threshold where IEEE-754 binary64 values become non-finite
/// (`±Inf` has magnitude bits `0x7ff0_0000_0000_0000`, `NaN` has `> 0x7ff0_0000_0000_0000`).
const INF_MAG_BITS_I64: i64 = 0x7ff0_0000_0000_0000;

/// Unaligned 128-bit load of `4` contiguous `f32` values from a safe fixed-size reference.
#[inline]
#[target_feature(enable = "avx2,fma")]
fn loadu_ps4(src: &[f32; 4]) -> __m128 {
    let ptr = src.as_ptr();
    // SAFETY: `src` is a live shared reference to `[f32; 4]` (16 initialized bytes), so `ptr`
    // is non-null, carries valid provenance for 16 bytes, and `_mm_loadu_ps` imposes no 16-byte
    // alignment requirement; `avx2` (which implies SSE) is enabled by `#[target_feature]`.
    unsafe { _mm_loadu_ps(ptr) }
}

/// Bit-preserving unaligned 128-bit integer load of `4` contiguous `f32` bit patterns.
#[inline]
#[target_feature(enable = "avx2,fma")]
fn loadu_f32x4_bits(src: &[f32; 4]) -> __m128i {
    let ptr = src.as_ptr().cast::<__m128i>();
    // SAFETY: `src` is a live shared reference to `[f32; 4]` (16 initialized bytes), so `ptr`
    // is non-null, carries valid shared provenance for 16 bytes, and `_mm_loadu_si128` imposes
    // no 16-byte alignment requirement and performs zero floating-point NaN canonicalization.
    unsafe { _mm_loadu_si128(ptr) }
}

/// Bit-preserving unaligned 128-bit integer store of `4` contiguous `f32` bit patterns.
#[inline]
#[target_feature(enable = "avx2,fma")]
fn storeu_f32x4_bits(dst: &mut [f32; 4], vals: __m128i) {
    let ptr = dst.as_mut_ptr().cast::<__m128i>();
    // SAFETY: `dst` is an exclusive mutable reference to `[f32; 4]` (16 writable bytes), so
    // `ptr` is non-null, unaliased, carries valid mutable provenance for 16 bytes, and
    // `_mm_storeu_si128` imposes no 16-byte alignment requirement.
    unsafe { _mm_storeu_si128(ptr, vals) }
}

/// Unaligned 256-bit store of `4` signed 64-bit integers into an exclusive fixed-size reference.
#[inline]
#[target_feature(enable = "avx2,fma")]
fn storeu_i64x4(dst: &mut [i64; 4], vals: __m256i) {
    let ptr = dst.as_mut_ptr().cast::<__m256i>();
    // SAFETY: `dst` is an exclusive mutable reference to `[i64; 4]` (32 writable bytes), so
    // `ptr` is non-null, unaliased, carries valid mutable provenance for 32 bytes, and
    // `_mm256_storeu_si256` imposes no 32-byte alignment requirement; `avx2` is enabled.
    unsafe { _mm256_storeu_si256(ptr, vals) }
}

/// Horizontal pairwise reduction `(lane0 + lane1) + (lane2 + lane3)` matching 4-way scalar order.
#[inline]
#[target_feature(enable = "avx2,fma")]
fn hsum_pd(v: __m256d) -> f64 {
    let pairs = _mm256_hadd_pd(v, v);
    _mm_cvtsd_f64(_mm_add_sd(
        _mm256_castpd256_pd128(pairs),
        _mm256_extractf128_pd::<1>(pairs),
    ))
}

#[target_feature(enable = "avx2,fma")]
fn scale_slices_avx2_impl(dst: &mut [f64], alpha: f64, x: &[f64]) {
    let av = _mm256_set1_pd(alpha);
    let (qd, td) = dst.as_chunks_mut::<16>();
    let (qx, tx) = x.as_chunks::<16>();
    for (kd, kx) in qd.iter_mut().zip(qx.iter()) {
        let (cd, _) = kd.as_chunks_mut::<4>();
        let (cx, _) = kx.as_chunks::<4>();
        let r0 = _mm256_mul_pd(av, loadu_pd4(&cx[0]));
        let r1 = _mm256_mul_pd(av, loadu_pd4(&cx[1]));
        let r2 = _mm256_mul_pd(av, loadu_pd4(&cx[2]));
        let r3 = _mm256_mul_pd(av, loadu_pd4(&cx[3]));
        storeu_pd4(&mut cd[0], r0);
        storeu_pd4(&mut cd[1], r1);
        storeu_pd4(&mut cd[2], r2);
        storeu_pd4(&mut cd[3], r3);
    }
    let (vd, rd) = td.as_chunks_mut::<4>();
    let (vx, rx) = tx.as_chunks::<4>();
    for (d, s) in vd.iter_mut().zip(vx.iter()) {
        storeu_pd4(d, _mm256_mul_pd(av, loadu_pd4(s)));
    }
    for (d, &v) in rd.iter_mut().zip(rx.iter()) {
        *d = alpha * v;
    }
}

/// Pure IEEE-754 (`0`-ULP) dispatched `dst[i] = alpha * x[i]`.
#[inline]
pub(crate) fn scale_slices_avx2(dst: &mut [f64], alpha: f64, x: &[f64]) {
    if has_avx2_fma() {
        // SAFETY: `has_avx2_fma()` verified `avx2` and `fma`; `dst` is exclusive and `x` is shared.
        unsafe { scale_slices_avx2_impl(dst, alpha, x) };
        return;
    }
    for (d, &v) in dst.iter_mut().zip(x.iter()) {
        *d = alpha * v;
    }
}

#[target_feature(enable = "avx2,fma")]
fn hadamard_slices_avx2_impl(dst: &mut [f64], a: &[f64], b: &[f64]) {
    let (qd, td) = dst.as_chunks_mut::<16>();
    let (qa, ta) = a.as_chunks::<16>();
    let (qb, tb) = b.as_chunks::<16>();
    for ((kd, ka), kb) in qd.iter_mut().zip(qa.iter()).zip(qb.iter()) {
        let (cd, _) = kd.as_chunks_mut::<4>();
        let (ca, _) = ka.as_chunks::<4>();
        let (cb, _) = kb.as_chunks::<4>();
        let r0 = _mm256_mul_pd(loadu_pd4(&ca[0]), loadu_pd4(&cb[0]));
        let r1 = _mm256_mul_pd(loadu_pd4(&ca[1]), loadu_pd4(&cb[1]));
        let r2 = _mm256_mul_pd(loadu_pd4(&ca[2]), loadu_pd4(&cb[2]));
        let r3 = _mm256_mul_pd(loadu_pd4(&ca[3]), loadu_pd4(&cb[3]));
        storeu_pd4(&mut cd[0], r0);
        storeu_pd4(&mut cd[1], r1);
        storeu_pd4(&mut cd[2], r2);
        storeu_pd4(&mut cd[3], r3);
    }
    let (vd, rd) = td.as_chunks_mut::<4>();
    let (va, ra) = ta.as_chunks::<4>();
    let (vb, rb) = tb.as_chunks::<4>();
    for ((d, x), y) in vd.iter_mut().zip(va.iter()).zip(vb.iter()) {
        storeu_pd4(d, _mm256_mul_pd(loadu_pd4(x), loadu_pd4(y)));
    }
    for ((d, &u), &v) in rd.iter_mut().zip(ra.iter()).zip(rb.iter()) {
        *d = u * v;
    }
}

/// Pure IEEE-754 (`0`-ULP) dispatched `dst[i] = a[i] * b[i]`.
#[inline]
pub(crate) fn hadamard_slices_avx2(dst: &mut [f64], a: &[f64], b: &[f64]) {
    if has_avx2_fma() {
        // SAFETY: `has_avx2_fma()` verified `avx2` and `fma`; `dst` is exclusive and `a`, `b` are shared.
        unsafe { hadamard_slices_avx2_impl(dst, a, b) };
        return;
    }
    for ((d, &u), &v) in dst.iter_mut().zip(a.iter()).zip(b.iter()) {
        *d = u * v;
    }
}

#[target_feature(enable = "avx2,fma")]
fn xpby_slices_avx2_impl(x: &[f64], beta: f64, y: &mut [f64]) {
    let bv = _mm256_set1_pd(beta);
    let (qx, tx) = x.as_chunks::<16>();
    let (qy, ty) = y.as_chunks_mut::<16>();
    for (kx, ky) in qx.iter().zip(qy.iter_mut()) {
        let (cx, _) = kx.as_chunks::<4>();
        let (cy, _) = ky.as_chunks_mut::<4>();
        let r0 = _mm256_fmadd_pd(bv, loadu_pd4(&cy[0]), loadu_pd4(&cx[0]));
        let r1 = _mm256_fmadd_pd(bv, loadu_pd4(&cy[1]), loadu_pd4(&cx[1]));
        let r2 = _mm256_fmadd_pd(bv, loadu_pd4(&cy[2]), loadu_pd4(&cx[2]));
        let r3 = _mm256_fmadd_pd(bv, loadu_pd4(&cy[3]), loadu_pd4(&cx[3]));
        storeu_pd4(&mut cy[0], r0);
        storeu_pd4(&mut cy[1], r1);
        storeu_pd4(&mut cy[2], r2);
        storeu_pd4(&mut cy[3], r3);
    }
    let (vx, rx) = tx.as_chunks::<4>();
    let (vy, ry) = ty.as_chunks_mut::<4>();
    for (sx, sy) in vx.iter().zip(vy.iter_mut()) {
        let r = _mm256_fmadd_pd(bv, loadu_pd4(sy), loadu_pd4(sx));
        storeu_pd4(sy, r);
    }
    for (&xi, yi) in rx.iter().zip(ry.iter_mut()) {
        *yi = beta.mul_add(*yi, xi);
    }
}

/// FMA (`0`-ULP `beta.mul_add(y[i], x[i])`) dispatched `y[i] = x[i] + beta * y[i]`.
#[inline]
pub(crate) fn xpby_slices_avx2(x: &[f64], beta: f64, y: &mut [f64]) {
    if has_avx2_fma() {
        // SAFETY: `has_avx2_fma()` verified `avx2` and `fma`; `y` is exclusive and `x` is shared.
        unsafe { xpby_slices_avx2_impl(x, beta, y) };
        return;
    }
    for (&xi, yi) in x.iter().zip(y.iter_mut()) {
        *yi = beta.mul_add(*yi, xi);
    }
}

#[target_feature(enable = "avx2,fma")]
fn widen_f32_slices_avx2_impl(src: &[f32], dst: &mut [f64]) {
    let (qs, ts) = src.as_chunks::<16>();
    let (qd, td) = dst.as_chunks_mut::<16>();
    for (ks, kd) in qs.iter().zip(qd.iter_mut()) {
        let (cs, _) = ks.as_chunks::<4>();
        let (cd, _) = kd.as_chunks_mut::<4>();
        let r0 = _mm256_cvtps_pd(loadu_ps4(&cs[0]));
        let r1 = _mm256_cvtps_pd(loadu_ps4(&cs[1]));
        let r2 = _mm256_cvtps_pd(loadu_ps4(&cs[2]));
        let r3 = _mm256_cvtps_pd(loadu_ps4(&cs[3]));
        storeu_pd4(&mut cd[0], r0);
        storeu_pd4(&mut cd[1], r1);
        storeu_pd4(&mut cd[2], r2);
        storeu_pd4(&mut cd[3], r3);
    }
    let (vs, rs) = ts.as_chunks::<4>();
    let (vd, rd) = td.as_chunks_mut::<4>();
    for (s, d) in vs.iter().zip(vd.iter_mut()) {
        storeu_pd4(d, _mm256_cvtps_pd(loadu_ps4(s)));
    }
    for (&sv, dv) in rs.iter().zip(rd.iter_mut()) {
        *dv = f64::from(sv);
    }
}

/// Exact IEEE-754 widening conversion `dst[i] = f64::from(src[i])`.
#[inline]
pub(crate) fn widen_f32_slices_avx2(src: &[f32], dst: &mut [f64]) {
    if has_avx2_fma() {
        // SAFETY: `has_avx2_fma()` verified `avx2` and `fma`; `dst` is exclusive and `src` is shared.
        unsafe { widen_f32_slices_avx2_impl(src, dst) };
        return;
    }
    for (&sv, dv) in src.iter().zip(dst.iter_mut()) {
        *dv = f64::from(sv);
    }
}

/// Widening `f32 -> f64` inner product preserving exact 4-lane sequential accumulation order
/// `((s0 + s1) + (s2 + s3)) + rem` (`0`-ULP identical to `blas1::dot_f32_widened`).
///
/// Every finite `f32` product has at most `24 + 24 = 48 <= 53` significand bits and is therefore
/// 100% exact in binary64 (`_mm256_mul_pd` incurs zero rounding error). Decoupling loop-independent
/// `_mm256_mul_pd` from loop-carried `_mm256_add_pd` halves the accumulator critical-path latency
/// (`vaddpd` vs `vfmadd231pd`) while remaining `0`-ULP bit-identical to fused `mul_add` across all
/// finite, subnormal, signed-zero, infinite, and `NaN` inputs.
#[target_feature(enable = "avx2,fma")]
fn dot_f32_avx2_fma(a: &[f32], b: &[f32]) -> f64 {
    let mut acc = _mm256_setzero_pd();
    let (hex_a, tail_a) = a.as_chunks::<16>();
    let (hex_b, tail_b) = b.as_chunks::<16>();
    for (ha, hb) in hex_a.iter().zip(hex_b.iter()) {
        let (ca, _) = ha.as_chunks::<4>();
        let (cb, _) = hb.as_chunks::<4>();
        let p0 = _mm256_mul_pd(
            _mm256_cvtps_pd(loadu_ps4(&ca[0])),
            _mm256_cvtps_pd(loadu_ps4(&cb[0])),
        );
        let p1 = _mm256_mul_pd(
            _mm256_cvtps_pd(loadu_ps4(&ca[1])),
            _mm256_cvtps_pd(loadu_ps4(&cb[1])),
        );
        let p2 = _mm256_mul_pd(
            _mm256_cvtps_pd(loadu_ps4(&ca[2])),
            _mm256_cvtps_pd(loadu_ps4(&cb[2])),
        );
        let p3 = _mm256_mul_pd(
            _mm256_cvtps_pd(loadu_ps4(&ca[3])),
            _mm256_cvtps_pd(loadu_ps4(&cb[3])),
        );
        acc = _mm256_add_pd(acc, p0);
        acc = _mm256_add_pd(acc, p1);
        acc = _mm256_add_pd(acc, p2);
        acc = _mm256_add_pd(acc, p3);
    }
    let (quad_a, rem_a) = tail_a.as_chunks::<4>();
    let (quad_b, rem_b) = tail_b.as_chunks::<4>();
    for (qa, qb) in quad_a.iter().zip(quad_b.iter()) {
        let p = _mm256_mul_pd(
            _mm256_cvtps_pd(loadu_ps4(qa)),
            _mm256_cvtps_pd(loadu_ps4(qb)),
        );
        acc = _mm256_add_pd(acc, p);
    }
    let total = hsum_pd(acc);
    let mut rem = 0.0_f64;
    for (&xv, &yv) in rem_a.iter().zip(rem_b.iter()) {
        rem += f64::from(xv) * f64::from(yv);
    }
    total + rem
}

#[inline]
pub(crate) fn try_dot_f32_avx2(a: &[f32], b: &[f32]) -> Option<f64> {
    if !has_avx2_fma() {
        return None;
    }
    // SAFETY: `has_avx2_fma()` verified `avx2` and `fma`; `a` and `b` are valid shared slices.
    Some(unsafe { dot_f32_avx2_fma(a, b) })
}

#[cold]
fn find_first_non_finite_error(x: &[f64]) -> Result<Option<usize>> {
    for (i, &v) in x.iter().enumerate() {
        if !v.is_finite() {
            return Err(Error::NonFiniteInput {
                name: "x".to_owned(),
                index: i,
            });
        }
    }
    Err(Error::NonFiniteInput {
        name: "x".to_owned(),
        index: 0,
    })
}

/// Single-pass 16-wide integer-magnitude AVX2 `argmax_abs`:
/// masking the sign bit turns every IEEE-754 binary64 value into a non-negative 63-bit integer
/// that is strictly monotonic with `|x|` on all finite values (`±0.0 -> 0`, subnormals, normals)
/// while mapping every `±Inf` and quiet/signaling `NaN` to `>= INF_MAG_BITS_I64`.
#[target_feature(enable = "avx2,fma")]
fn argmax_abs_avx2_impl(x: &[f64]) -> Result<Option<usize>> {
    if x.is_empty() {
        return Ok(None);
    }
    let abs_mask = _mm256_set1_epi64x(i64::MAX);
    let mut best_mag = -1_i64;
    let mut best_idx = 0_usize;
    let mut offset = 0_usize;

    let (blocks16, rem16) = x.as_chunks::<16>();
    if !blocks16.is_empty() {
        let neg1 = _mm256_set1_epi64x(-1);
        let step16 = _mm256_set1_epi64x(16);
        let mut bm0 = neg1;
        let mut bm1 = neg1;
        let mut bm2 = neg1;
        let mut bm3 = neg1;
        let mut bi0 = _mm256_setr_epi64x(0, 1, 2, 3);
        let mut bi1 = _mm256_setr_epi64x(4, 5, 6, 7);
        let mut bi2 = _mm256_setr_epi64x(8, 9, 10, 11);
        let mut bi3 = _mm256_setr_epi64x(12, 13, 14, 15);
        let mut idx0 = bi0;
        let mut idx1 = bi1;
        let mut idx2 = bi2;
        let mut idx3 = bi3;

        for blk in blocks16 {
            let (c, _) = blk.as_chunks::<4>();
            let m0 = _mm256_and_si256(_mm256_castpd_si256(loadu_pd4(&c[0])), abs_mask);
            let m1 = _mm256_and_si256(_mm256_castpd_si256(loadu_pd4(&c[1])), abs_mask);
            let m2 = _mm256_and_si256(_mm256_castpd_si256(loadu_pd4(&c[2])), abs_mask);
            let m3 = _mm256_and_si256(_mm256_castpd_si256(loadu_pd4(&c[3])), abs_mask);

            let g0 = _mm256_cmpgt_epi64(m0, bm0);
            let g1 = _mm256_cmpgt_epi64(m1, bm1);
            let g2 = _mm256_cmpgt_epi64(m2, bm2);
            let g3 = _mm256_cmpgt_epi64(m3, bm3);

            bm0 = _mm256_blendv_epi8(bm0, m0, g0);
            bm1 = _mm256_blendv_epi8(bm1, m1, g1);
            bm2 = _mm256_blendv_epi8(bm2, m2, g2);
            bm3 = _mm256_blendv_epi8(bm3, m3, g3);

            bi0 = _mm256_blendv_epi8(bi0, idx0, g0);
            bi1 = _mm256_blendv_epi8(bi1, idx1, g1);
            bi2 = _mm256_blendv_epi8(bi2, idx2, g2);
            bi3 = _mm256_blendv_epi8(bi3, idx3, g3);

            idx0 = _mm256_add_epi64(idx0, step16);
            idx1 = _mm256_add_epi64(idx1, step16);
            idx2 = _mm256_add_epi64(idx2, step16);
            idx3 = _mm256_add_epi64(idx3, step16);
        }

        for (bm, bi) in [(bm0, bi0), (bm1, bi1), (bm2, bi2), (bm3, bi3)] {
            let mut mags = [0_i64; 4];
            let mut idxs = [0_i64; 4];
            storeu_i64x4(&mut mags, bm);
            storeu_i64x4(&mut idxs, bi);
            for (&m, &ix) in mags.iter().zip(idxs.iter()) {
                let uix = ix as usize;
                if m > best_mag || (m == best_mag && uix < best_idx) {
                    best_mag = m;
                    best_idx = uix;
                }
            }
        }
        offset = blocks16.len() * 16;
    }

    let (blocks4, rem4) = rem16.as_chunks::<4>();
    if !blocks4.is_empty() {
        let mut bm = _mm256_set1_epi64x(-1);
        let base = offset as i64;
        let mut bi = _mm256_setr_epi64x(base, base + 1, base + 2, base + 3);
        let mut idx = bi;
        let step4 = _mm256_set1_epi64x(4);
        for c in blocks4 {
            let m = _mm256_and_si256(_mm256_castpd_si256(loadu_pd4(c)), abs_mask);
            let g = _mm256_cmpgt_epi64(m, bm);
            bm = _mm256_blendv_epi8(bm, m, g);
            bi = _mm256_blendv_epi8(bi, idx, g);
            idx = _mm256_add_epi64(idx, step4);
        }
        let mut mags = [0_i64; 4];
        let mut idxs = [0_i64; 4];
        storeu_i64x4(&mut mags, bm);
        storeu_i64x4(&mut idxs, bi);
        for (&m, &ix) in mags.iter().zip(idxs.iter()) {
            let uix = ix as usize;
            if m > best_mag || (m == best_mag && uix < best_idx) {
                best_mag = m;
                best_idx = uix;
            }
        }
        offset += blocks4.len() * 4;
    }

    for (k, &v) in rem4.iter().enumerate() {
        let m = (v.to_bits() & (u64::MAX >> 1)) as i64;
        if m > best_mag {
            best_mag = m;
            best_idx = offset + k;
        }
    }

    if best_mag >= INF_MAG_BITS_I64 {
        return find_first_non_finite_error(x);
    }
    Ok(Some(best_idx))
}

#[inline]
pub(crate) fn try_argmax_abs_avx2(x: &[f64]) -> Option<Result<Option<usize>>> {
    if !has_avx2_fma() {
        return None;
    }
    // SAFETY: `has_avx2_fma()` verified `avx2` and `fma`; `x` is a valid shared slice.
    Some(unsafe { argmax_abs_avx2_impl(x) })
}

/// Bit-preserving in-register `4 x 4` 32-bit transpose (`__m128i` integer shuffles preserve
/// all quiet and signaling `NaN` payload bits without floating-point canonicalization).
#[inline]
#[target_feature(enable = "avx2,fma")]
fn transpose4_u32(c: [__m128i; 4]) -> [__m128i; 4] {
    let t0 = _mm_unpacklo_epi32(c[0], c[1]);
    let t1 = _mm_unpackhi_epi32(c[0], c[1]);
    let t2 = _mm_unpacklo_epi32(c[2], c[3]);
    let t3 = _mm_unpackhi_epi32(c[2], c[3]);
    [
        _mm_unpacklo_epi64(t0, t2),
        _mm_unpackhi_epi64(t0, t2),
        _mm_unpacklo_epi64(t1, t3),
        _mm_unpackhi_epi64(t1, t3),
    ]
}

#[inline]
#[target_feature(enable = "avx2,fma")]
fn transpose_4rows_f64(
    src_strip: &[f64],
    ld: usize,
    r: usize,
    ncols: usize,
    rows: [&mut [f64]; 4],
) {
    let d = rows.map(|row| row.as_chunks_mut::<4>());
    let body = ncols / 4 * 4;
    for c in (0..body).step_by(4) {
        let base = r + c * ld;
        let c0 = loadu_pd4(&src_strip[base..base + 4].as_chunks::<4>().0[0]);
        let c1 = loadu_pd4(&src_strip[base + ld..base + ld + 4].as_chunks::<4>().0[0]);
        let c2 = loadu_pd4(
            &src_strip[base + 2 * ld..base + 2 * ld + 4]
                .as_chunks::<4>()
                .0[0],
        );
        let c3 = loadu_pd4(
            &src_strip[base + 3 * ld..base + 3 * ld + 4]
                .as_chunks::<4>()
                .0[0],
        );
        let tr = transpose4([c0, c1, c2, c3]);
        let blk = c / 4;
        storeu_pd4(&mut d[0].0[blk], tr[0]);
        storeu_pd4(&mut d[1].0[blk], tr[1]);
        storeu_pd4(&mut d[2].0[blk], tr[2]);
        storeu_pd4(&mut d[3].0[blk], tr[3]);
    }
    for (t, c) in (body..ncols).enumerate() {
        let base = r + c * ld;
        for j in 0..4 {
            d[j].1[t] = src_strip[base + j];
        }
    }
}

#[inline]
#[target_feature(enable = "avx2,fma")]
fn transpose_4rows_f32(
    src_strip: &[f32],
    ld: usize,
    r: usize,
    ncols: usize,
    rows: [&mut [f32]; 4],
) {
    let d = rows.map(|row| row.as_chunks_mut::<4>());
    let body = ncols / 4 * 4;
    for c in (0..body).step_by(4) {
        let base = r + c * ld;
        let c0 = loadu_f32x4_bits(&src_strip[base..base + 4].as_chunks::<4>().0[0]);
        let c1 = loadu_f32x4_bits(&src_strip[base + ld..base + ld + 4].as_chunks::<4>().0[0]);
        let c2 = loadu_f32x4_bits(
            &src_strip[base + 2 * ld..base + 2 * ld + 4]
                .as_chunks::<4>()
                .0[0],
        );
        let c3 = loadu_f32x4_bits(
            &src_strip[base + 3 * ld..base + 3 * ld + 4]
                .as_chunks::<4>()
                .0[0],
        );
        let tr = transpose4_u32([c0, c1, c2, c3]);
        let blk = c / 4;
        storeu_f32x4_bits(&mut d[0].0[blk], tr[0]);
        storeu_f32x4_bits(&mut d[1].0[blk], tr[1]);
        storeu_f32x4_bits(&mut d[2].0[blk], tr[2]);
        storeu_f32x4_bits(&mut d[3].0[blk], tr[3]);
    }
    for (t, c) in (body..ncols).enumerate() {
        let base = r + c * ld;
        for j in 0..4 {
            d[j].1[t] = src_strip[base + j];
        }
    }
}

#[inline]
#[target_feature(enable = "avx2,fma")]
fn transpose_4rows_f32_to_f64(
    src_strip: &[f32],
    ld: usize,
    r: usize,
    ncols: usize,
    rows: [&mut [f64]; 4],
) {
    let d = rows.map(|row| row.as_chunks_mut::<4>());
    let body = ncols / 4 * 4;
    for c in (0..body).step_by(4) {
        let base = r + c * ld;
        let c0 = loadu_f32x4_bits(&src_strip[base..base + 4].as_chunks::<4>().0[0]);
        let c1 = loadu_f32x4_bits(&src_strip[base + ld..base + ld + 4].as_chunks::<4>().0[0]);
        let c2 = loadu_f32x4_bits(
            &src_strip[base + 2 * ld..base + 2 * ld + 4]
                .as_chunks::<4>()
                .0[0],
        );
        let c3 = loadu_f32x4_bits(
            &src_strip[base + 3 * ld..base + 3 * ld + 4]
                .as_chunks::<4>()
                .0[0],
        );
        let tr = transpose4_u32([c0, c1, c2, c3]);
        let blk = c / 4;
        storeu_pd4(&mut d[0].0[blk], _mm256_cvtps_pd(_mm_castsi128_ps(tr[0])));
        storeu_pd4(&mut d[1].0[blk], _mm256_cvtps_pd(_mm_castsi128_ps(tr[1])));
        storeu_pd4(&mut d[2].0[blk], _mm256_cvtps_pd(_mm_castsi128_ps(tr[2])));
        storeu_pd4(&mut d[3].0[blk], _mm256_cvtps_pd(_mm_castsi128_ps(tr[3])));
    }
    for (t, c) in (body..ncols).enumerate() {
        let base = r + c * ld;
        for j in 0..4 {
            d[j].1[t] = f64::from(src_strip[base + j]);
        }
    }
}

#[inline]
fn cast_shared_slice<T: 'static, Dst: 'static>(s: &[T]) -> Option<&[Dst]> {
    if TypeId::of::<T>() != TypeId::of::<Dst>() {
        return None;
    }
    let ptr = s.as_ptr().cast::<Dst>();
    let len = s.len();
    // SAFETY: `TypeId::of::<T>() == TypeId::of::<Dst>()` certifies `T` and `Dst` are the exact
    // same concrete `'static` type with identical size, alignment, and validity invariants, and
    // `ptr` preserves `s`'s shared provenance over `len` elements for lifetime `'_`.
    Some(unsafe { std::slice::from_raw_parts(ptr, len) })
}

#[inline]
fn cast_mut_slice<U: 'static, Dst: 'static>(s: &mut [U]) -> Option<&mut [Dst]> {
    if TypeId::of::<U>() != TypeId::of::<Dst>() {
        return None;
    }
    let ptr = s.as_mut_ptr().cast::<Dst>();
    let len = s.len();
    // SAFETY: `TypeId::of::<U>() == TypeId::of::<Dst>()` certifies `U` and `Dst` are the exact
    // same concrete `'static` type with identical size, alignment, and validity invariants, and
    // `ptr` preserves `s`'s exclusive mutable provenance over `len` elements for lifetime `'_`.
    Some(unsafe { std::slice::from_raw_parts_mut(ptr, len) })
}

#[target_feature(enable = "avx2,fma")]
fn transpose_col_to_row_avx2_impl<T: Float, U: Float>(
    src_data: &[T],
    ld: usize,
    nrows: usize,
    ncols: usize,
    dst: &mut MatMut<'_, U>,
    convert: impl Fn(T) -> U + Copy,
) -> Result<()> {
    let end = nrows / 4 * 4;
    for start in (0..ncols).step_by(128) {
        let blk_cols = (ncols - start).min(128);
        let src_strip = &src_data[start * ld..];
        for r in (0..end).step_by(4) {
            let Some(rows) = dst.row_slices_4_mut(r, start, blk_cols) else {
                return Err(Error::InvalidInput {
                    detail: "invalid tile row span".into(),
                });
            };
            let [r0, r1, r2, r3] = rows;
            if let Some(sf64) = cast_shared_slice::<T, f64>(src_strip)
                && let (Some(d0), Some(d1), Some(d2), Some(d3)) = (
                    cast_mut_slice::<U, f64>(r0),
                    cast_mut_slice::<U, f64>(r1),
                    cast_mut_slice::<U, f64>(r2),
                    cast_mut_slice::<U, f64>(r3),
                )
            {
                transpose_4rows_f64(sf64, ld, r, blk_cols, [d0, d1, d2, d3]);
            } else if let Some(sf32) = cast_shared_slice::<T, f32>(src_strip) {
                if let (Some(d0), Some(d1), Some(d2), Some(d3)) = (
                    cast_mut_slice::<U, f32>(r0),
                    cast_mut_slice::<U, f32>(r1),
                    cast_mut_slice::<U, f32>(r2),
                    cast_mut_slice::<U, f32>(r3),
                ) {
                    transpose_4rows_f32(sf32, ld, r, blk_cols, [d0, d1, d2, d3]);
                } else if let (Some(d0), Some(d1), Some(d2), Some(d3)) = (
                    cast_mut_slice::<U, f64>(r0),
                    cast_mut_slice::<U, f64>(r1),
                    cast_mut_slice::<U, f64>(r2),
                    cast_mut_slice::<U, f64>(r3),
                ) {
                    transpose_4rows_f32_to_f64(sf32, ld, r, blk_cols, [d0, d1, d2, d3]);
                }
            }
        }
    }
    for r in end..nrows {
        for c in 0..ncols {
            dst[(r, c)] = convert(src_data[r + ld * c]);
        }
    }
    Ok(())
}

/// Dispatched AVX2 L1d-blocked `4 x 4` column-to-row tile transpose for `(f64 -> f64)`,
/// `(f32 -> f32)`, and widening `(f32 -> f64)`.
#[inline]
pub(crate) fn try_transpose_col_to_row_avx2<T: Float, U: Float>(
    src_data: &[T],
    ld: usize,
    nrows: usize,
    ncols: usize,
    dst: &mut MatMut<'_, U>,
    convert: impl Fn(T) -> U + Copy,
) -> Option<Result<()>> {
    let supported = (TypeId::of::<T>() == TypeId::of::<f64>()
        && TypeId::of::<U>() == TypeId::of::<f64>())
        || (TypeId::of::<T>() == TypeId::of::<f32>()
            && (TypeId::of::<U>() == TypeId::of::<f32>()
                || TypeId::of::<U>() == TypeId::of::<f64>()));
    if !supported || !has_avx2_fma() {
        return None;
    }
    // SAFETY: `has_avx2_fma()` verified `avx2` and `fma`; `src_data` and `dst` are validated
    // strided views whose fixed-size 4-element chunks are bounds-checked via `as_chunks[_mut]`.
    Some(unsafe { transpose_col_to_row_avx2_impl(src_data, ld, nrows, ncols, dst, convert) })
}

#[cfg(test)]
mod tests {
    use linearspan_core::{Error, MatMut};

    use super::{
        hadamard_slices_avx2, scale_slices_avx2, try_argmax_abs_avx2, try_dot_f32_avx2,
        try_transpose_col_to_row_avx2, widen_f32_slices_avx2, xpby_slices_avx2,
    };
    use crate::simd::x86_avx2::has_avx2_fma;

    #[test]
    fn avx2_vec_kernels_match_scalar_zero_ulp_and_preserve_ties_and_nan_payloads() {
        if !has_avx2_fma() {
            return;
        }
        for n in [0_usize, 1, 3, 4, 7, 15, 16, 17, 31, 32, 33] {
            let a: Vec<f64> = (0..n).map(|i| (i as f64) * 0.375 - 2.25).collect();
            let b: Vec<f64> = (0..n).map(|i| 1.5 - (i as f64) * 0.125).collect();
            let mut dst = vec![f64::NAN; n];

            scale_slices_avx2(&mut dst, -1.75, &a);
            for i in 0..n {
                assert_eq!(dst[i].to_bits(), (-1.75 * a[i]).to_bits());
            }

            hadamard_slices_avx2(&mut dst, &a, &b);
            for i in 0..n {
                assert_eq!(dst[i].to_bits(), (a[i] * b[i]).to_bits());
            }

            let mut y = b.clone();
            xpby_slices_avx2(&a, -0.625, &mut y);
            for i in 0..n {
                assert_eq!(y[i].to_bits(), (-0.625_f64).mul_add(b[i], a[i]).to_bits());
            }

            let af32: Vec<f32> = (0..n).map(|i| (i as f32) * 0.25 - 1.5).collect();
            let bf32: Vec<f32> = (0..n).map(|i| 0.75 + (i as f32) * 0.125).collect();
            widen_f32_slices_avx2(&af32, &mut dst);
            for i in 0..n {
                assert_eq!(dst[i].to_bits(), f64::from(af32[i]).to_bits());
            }

            let got_dot = try_dot_f32_avx2(&af32, &bf32).unwrap();
            let mut s = [0.0_f64; 5];
            for i in 0..n {
                let lane = if i < n / 4 * 4 { i % 4 } else { 4 };
                s[lane] += f64::from(af32[i]) * f64::from(bf32[i]);
            }
            let want_dot = ((s[0] + s[1]) + (s[2] + s[3])) + s[4];
            assert_eq!(got_dot.to_bits(), want_dot.to_bits());
        }

        // argmax_abs tie breaking across 16-lane vector boundaries and Inf-before-NaN index order.
        let mut tied = vec![1.0_f64; 35];
        tied[5] = -9.5;
        tied[21] = 9.5;
        tied[34] = -9.5;
        assert_eq!(try_argmax_abs_avx2(&tied).unwrap().unwrap(), Some(5));

        let mut inf_then_nan = vec![1.0_f64; 35];
        inf_then_nan[3] = f64::NEG_INFINITY;
        inf_then_nan[22] = f64::NAN;
        assert!(matches!(
            try_argmax_abs_avx2(&inf_then_nan).unwrap(),
            Err(Error::NonFiniteInput { ref name, index: 3 }) if name == "x"
        ));

        // 4x4 f32 tile transpose preserves custom signaling/quiet NaN payloads and padding sentinels.
        let (m, n, ld, rs) = (5_usize, 7_usize, 8_usize, 10_usize);
        let snan = f32::from_bits(0x7f80_0123);
        let mut src = vec![f32::from_bits(0x7fc0_beef); ld * n];
        for c in 0..n {
            for r in 0..m {
                src[r + c * ld] = if (r, c) == (2, 3) {
                    snan
                } else {
                    (r * 10 + c) as f32
                };
            }
        }
        let guard = f32::from_bits(0x7fc0_7777);
        let mut out = vec![guard; (m - 1) * rs + n];
        {
            let mut dst = MatMut::from_strided_slice_mut(&mut out, m, n, rs, 1).unwrap();
            try_transpose_col_to_row_avx2(&src, ld, m, n, &mut dst, |v| v)
                .unwrap()
                .unwrap();
        }
        assert_eq!(out[2 * rs + 3].to_bits(), snan.to_bits());
        assert_eq!(out[n].to_bits(), guard.to_bits());
    }
}
