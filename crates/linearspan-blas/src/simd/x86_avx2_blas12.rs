//! AVX2+FMA Level-1 and Level-2 kernels with runtime feature checks.
//! Scalar references live in `simd`, `blas1`, and `blas2`.

#![allow(
    unsafe_code,
    reason = "Quarantined x86_64 AVX2+FMA Level-1/2 microkernels with checked slice access and runtime feature detection."
)]

use std::arch::x86_64::{
    __m256d, _mm_add_sd, _mm_cvtsd_f64, _mm256_add_pd, _mm256_castpd256_pd128,
    _mm256_extractf128_pd, _mm256_fmadd_pd, _mm256_hadd_pd, _mm256_mul_pd, _mm256_permute2f128_pd,
    _mm256_set1_pd, _mm256_setzero_pd,
};

use linearspan_core::{MatMut, MatRef};

use super::x86_avx2::has_avx2_fma;
use super::x86_avx2_direct::{loadu_pd4, storeu_pd4};
use super::x86_avx2_vec::{STREAM_STORE_AVX2_MIN, align32_peel};

#[cfg_attr(all(target_feature = "avx2", target_feature = "fma"), inline)]
#[target_feature(enable = "avx2,fma")]
fn run_fma<R>(kernel: impl FnOnce() -> R) -> R {
    kernel()
}

#[cold]
#[inline(never)]
fn run_scalar<R>(kernel: impl FnOnce() -> R) -> R {
    kernel()
}

#[inline]
pub(crate) fn with_fma<R>(kernel: impl FnOnce() -> R) -> R {
    if !has_avx2_fma() {
        return run_scalar(kernel);
    }
    // SAFETY: Both target features are present. The only argument is a safe
    // FnOnce moved by value. No pointer access, alignment, bounds or aliasing
    // preconditions are introduced by calling it.
    unsafe { run_fma(kernel) }
}

/// An exponent occupies the high 32-bit half of each double. Unsigned
/// lane maxima after masking are exact, with zero low halves. A single
/// all-ones exponent therefore survives across both compact GEMM inputs,
/// without performing arithmetic on any signaling NaN.
#[inline]
#[target_feature(enable = "avx2,fma")]
pub(super) fn finite_strips<const N: usize>(inputs: [&[f64]; N]) -> bool {
    use std::arch::x86_64::{
        _mm256_and_si256, _mm256_castpd_si256, _mm256_cmpeq_epi64, _mm256_max_epu32,
        _mm256_set1_epi64x, _mm256_setzero_si256, _mm256_testz_si256,
    };
    let mask = _mm256_set1_epi64x(0x7ff0_0000_0000_0000);
    let mut max = [_mm256_setzero_si256(); 4];
    for x in inputs {
        let (blocks, rem) = x.as_chunks::<16>();
        for block in blocks {
            let lanes = block.as_chunks::<4>().0;
            for i in 0..4 {
                let bits = _mm256_castpd_si256(loadu_pd4(&lanes[i]));
                max[i] = _mm256_max_epu32(max[i], _mm256_and_si256(bits, mask));
            }
        }
        if !rem.iter().all(|x| x.is_finite()) {
            return false;
        }
    }
    let high = _mm256_max_epu32(
        _mm256_max_epu32(max[0], max[1]),
        _mm256_max_epu32(max[2], max[3]),
    );
    let bad = _mm256_cmpeq_epi64(high, mask);
    _mm256_testz_si256(bad, bad) != 0
}

// Shift the biased exponent interval [767, 1279) onto [0, 512).
// Bits 9 and 10 of every shifted exponent must then be zero. The sign
// cannot affect those bits. Zeros and the edges of the ordinary window
// need the full check, as do all non-finite and out-of-range operands.
#[inline]
#[target_feature(enable = "avx2,fma")]
pub(super) fn ordinary_strips<const N: usize>(inputs: [&[f64]; N]) -> bool {
    use std::arch::x86_64::{
        _mm256_add_epi64, _mm256_castpd_si256, _mm256_or_si256, _mm256_set1_epi64x,
        _mm256_setzero_si256, _mm256_testz_si256,
    };
    let mut flags = [_mm256_setzero_si256(); 4];
    for x in inputs {
        let (blocks, tail) = x.as_chunks::<16>();
        for block in blocks {
            for (flag, lane) in flags.iter_mut().zip(block.as_chunks::<4>().0) {
                let bits = _mm256_castpd_si256(loadu_pd4(lane));
                let shifted = _mm256_add_epi64(bits, _mm256_set1_epi64x(-(767 << 52)));
                *flag = _mm256_or_si256(*flag, shifted);
            }
        }
        if !tail.iter().all(|&x| crate::products::ordinary(x)) {
            return false;
        }
    }
    let combined = _mm256_or_si256(
        _mm256_or_si256(flags[0], flags[1]),
        _mm256_or_si256(flags[2], flags[3]),
    );
    _mm256_testz_si256(combined, _mm256_set1_epi64x(0x600 << 52)) != 0
        || inputs.into_iter().all(|x| full_range_check(x))
}

#[inline]
#[target_feature(enable = "avx2,fma")]
fn clean_strip<const PRODUCTS: bool>(values: &[f64]) -> bool {
    if PRODUCTS {
        ordinary_strips([values])
    } else {
        finite_strips([values])
    }
}

#[inline(never)]
#[target_feature(enable = "avx2,fma")]
fn full_range_check(values: &[f64]) -> bool {
    use crate::products::{END, FIRST};
    use std::arch::x86_64::{
        _mm256_and_si256, _mm256_castpd_si256, _mm256_cmpgt_epi64, _mm256_or_si256,
        _mm256_set1_epi64x, _mm256_setzero_si256, _mm256_testz_si256,
    };
    let mut bad = _mm256_setzero_si256();
    let (blocks, tail) = values.as_chunks::<16>();
    for block in blocks {
        let mut hits = _mm256_setzero_si256();
        for lanes in block.as_chunks::<4>().0 {
            let bits = _mm256_castpd_si256(loadu_pd4(lanes));
            let mag = _mm256_and_si256(bits, _mm256_set1_epi64x(i64::MAX));
            let hi = _mm256_cmpgt_epi64(mag, _mm256_set1_epi64x((END - 1) as i64));
            let lo = _mm256_cmpgt_epi64(_mm256_set1_epi64x(FIRST as i64), mag);
            let nonzero = _mm256_cmpgt_epi64(mag, _mm256_setzero_si256());
            let failed = _mm256_or_si256(hi, _mm256_and_si256(lo, nonzero));
            hits = _mm256_or_si256(hits, failed);
        }
        bad = _mm256_or_si256(bad, hits);
    }
    _mm256_testz_si256(bad, bad) != 0 && tail.iter().all(|&x| crate::products::ordinary(x))
}

#[target_feature(enable = "avx2,fma")]
fn clean_matrix<const PRODUCTS: bool>(a: MatRef<'_, f64>, lower: bool) -> bool {
    if !lower
        && let Some(flat) = a
            .try_as_col_major_slice()
            .or_else(|| a.try_as_row_major_slice())
    {
        return clean_strip::<PRODUCTS>(flat);
    }
    // Padding may contain arbitrary values, as may the unused upper triangle.
    if let Some((data, stride)) = a.try_strided_col_major() {
        return (0..a.ncols()).all(|j| {
            let start = j * stride;
            let skip = if lower { j } else { 0 };
            clean_strip::<PRODUCTS>(&data[start + skip..start + a.nrows()])
        });
    }
    if let Some((data, stride)) = a.try_strided_row_major() {
        return (0..a.nrows()).all(|i| {
            let start = i * stride;
            let width = if lower { i + 1 } else { a.ncols() };
            clean_strip::<PRODUCTS>(&data[start..start + width])
        });
    }
    false
}

/// Return true only for a complete, successful SIMD scan. The caller
/// falls back to the scalar validator to recover the exact error location.
#[inline]
pub(crate) fn scan_fast_path<const PRODUCTS: bool>(a: MatRef<'_, f64>, lower: bool) -> bool {
    if a.is_empty() || (lower && a.ncols() != a.nrows()) || !has_avx2_fma() {
        return false;
    }
    // SAFETY: both target features were checked above. The matrix is
    // read-only and its unit-stride slices use checked, unaligned loads.
    unsafe { clean_matrix::<PRODUCTS>(a, lower) }
}

/// Match the scalar reduction tree (0 + 1) + (2 + 3).
#[inline]
#[target_feature(enable = "avx2,fma")]
fn hsum_pd(v: __m256d) -> f64 {
    let pairs = _mm256_hadd_pd(v, v);
    _mm_cvtsd_f64(_mm_add_sd(
        _mm256_castpd256_pd128(pairs),
        _mm256_extractf128_pd::<1>(pairs),
    ))
}

/// Simultaneous pairwise horizontal sum of `4` `__m256d` vectors in a register.
#[inline]
#[target_feature(enable = "avx2,fma")]
fn hsum4_vec(v0: __m256d, v1: __m256d, v2: __m256d, v3: __m256d) -> __m256d {
    let t0 = _mm256_hadd_pd(v0, v1);
    let t1 = _mm256_hadd_pd(v2, v3);
    _mm256_add_pd(
        _mm256_permute2f128_pd::<0x20>(t0, t1),
        _mm256_permute2f128_pd::<0x31>(t0, t1),
    )
}

/// Simultaneous pairwise horizontal sum of `4` `__m256d` vectors into `[sum(v0), sum(v1), sum(v2), sum(v3)]`.
#[inline]
#[target_feature(enable = "avx2,fma")]
pub(super) fn hsum4_pd(v0: __m256d, v1: __m256d, v2: __m256d, v3: __m256d) -> [f64; 4] {
    let mut out = [0.0_f64; 4];
    storeu_pd4(&mut out, hsum4_vec(v0, v1, v2, v3));
    out
}

/// Use one register so each lane follows the scalar four-way FMA order.
///
/// Caller must ensure `a.len() == b.len()`.
// Let callers compiled with both features inline the short loop across crates.
// Portable builds keep the runtime dispatch boundary.
#[cfg_attr(all(target_feature = "avx2", target_feature = "fma"), inline)]
#[target_feature(enable = "avx2,fma")]
fn dot_avx2_fma(a: &[f64], b: &[f64]) -> f64 {
    let n = a.len().min(b.len());
    let (vecs_a, rem_a) = a[..n].as_chunks::<4>();
    let (vecs_b, rem_b) = b[..n].as_chunks::<4>();
    let mut acc = _mm256_setzero_pd();
    for (va, vb) in vecs_a.iter().zip(vecs_b) {
        acc = _mm256_fmadd_pd(loadu_pd4(va), loadu_pd4(vb), acc);
    }
    let total = hsum_pd(acc);
    let mut rem = 0.0_f64;
    for (&xv, &yv) in rem_a.iter().zip(rem_b.iter()) {
        rem = xv.mul_add(yv, rem);
    }
    total + rem
}

/// 4-YMM unrolled (`16` `f64` per iteration) AVX2+FMA `y <- alpha * x + y` (`0`-ULP parity with
/// `f64::mul_add`), peeling `0..=3` leading elements so bulk stores are 32-byte aligned.
///
/// Caller must ensure `x.len() == y.len()`.
#[cfg_attr(all(target_feature = "avx2", target_feature = "fma"), inline)]
#[target_feature(enable = "avx2,fma")]
fn axpy_avx2_fma(alpha: f64, x: &[f64], y: &mut [f64]) {
    if alpha == 0.0 {
        return;
    }
    let n = x.len().min(y.len());
    let (x, y) = (&x[..n], &mut y[..n]);
    let lead = if n >= 16 { align32_peel(y) } else { 0 };
    for i in 0..lead {
        y[i] = alpha.mul_add(x[i], y[i]);
    }
    let alpha_v = _mm256_set1_pd(alpha);
    let (quads_x, tail_x) = x[lead..].as_chunks::<16>();
    let (quads_y, tail_y) = y[lead..].as_chunks_mut::<16>();

    for (qx, qy) in quads_x.iter().zip(quads_y.iter_mut()) {
        let (cx, _) = qx.as_chunks::<4>();
        let (cy, _) = qy.as_chunks_mut::<4>();
        let r0 = _mm256_fmadd_pd(alpha_v, loadu_pd4(&cx[0]), loadu_pd4(&cy[0]));
        let r1 = _mm256_fmadd_pd(alpha_v, loadu_pd4(&cx[1]), loadu_pd4(&cy[1]));
        let r2 = _mm256_fmadd_pd(alpha_v, loadu_pd4(&cx[2]), loadu_pd4(&cy[2]));
        let r3 = _mm256_fmadd_pd(alpha_v, loadu_pd4(&cx[3]), loadu_pd4(&cy[3]));
        storeu_pd4(&mut cy[0], r0);
        storeu_pd4(&mut cy[1], r1);
        storeu_pd4(&mut cy[2], r2);
        storeu_pd4(&mut cy[3], r3);
    }

    let (vecs_x, rem_x) = tail_x.as_chunks::<4>();
    let (vecs_y, rem_y) = tail_y.as_chunks_mut::<4>();
    for (vx, vy) in vecs_x.iter().zip(vecs_y.iter_mut()) {
        let r = _mm256_fmadd_pd(alpha_v, loadu_pd4(vx), loadu_pd4(vy));
        storeu_pd4(vy, r);
    }

    for (&xv, yv) in rem_x.iter().zip(rem_y.iter_mut()) {
        *yv = alpha.mul_add(xv, *yv);
    }
}

/// 4-YMM unrolled (`16` `f64` per iteration) AVX2 `x <- alpha * x` (`0`-ULP parity with scalar),
/// peeling `0..=3` leading elements so bulk stores are 32-byte aligned.
#[cfg_attr(all(target_feature = "avx2", target_feature = "fma"), inline)]
#[target_feature(enable = "avx2,fma")]
fn scal_avx2_fma(alpha: f64, x: &mut [f64]) {
    if alpha == 1.0 {
        return;
    }
    let lead = align32_peel(x);
    for v in &mut x[..lead] {
        *v *= alpha;
    }
    let alpha_v = _mm256_set1_pd(alpha);
    let (quads, tail) = x[lead..].as_chunks_mut::<16>();
    for q in quads {
        let (c, _) = q.as_chunks_mut::<4>();
        let r0 = _mm256_mul_pd(alpha_v, loadu_pd4(&c[0]));
        let r1 = _mm256_mul_pd(alpha_v, loadu_pd4(&c[1]));
        let r2 = _mm256_mul_pd(alpha_v, loadu_pd4(&c[2]));
        let r3 = _mm256_mul_pd(alpha_v, loadu_pd4(&c[3]));
        storeu_pd4(&mut c[0], r0);
        storeu_pd4(&mut c[1], r1);
        storeu_pd4(&mut c[2], r2);
        storeu_pd4(&mut c[3], r3);
    }
    let (vecs, rem) = tail.as_chunks_mut::<4>();
    for v in vecs {
        let r = _mm256_mul_pd(alpha_v, loadu_pd4(v));
        storeu_pd4(v, r);
    }
    for v in rem {
        *v *= alpha;
    }
}

/// Exponent offset for the fast `[2^-256, 2^256)` range filter used inside
/// checked AVX2 GEMV loops. Subtracting this biased exponent leaves exponent
/// bits 9 and 10 clear iff `|v| in [2^-256, 2^256)`.
const GEMV_CHECK_FIRST: i64 = (1023 - 256) << 52;
const _: () = assert!(
    GEMV_CHECK_FIRST as u64 >= crate::products::FIRST
        && ((1023 + 256) << 52) <= crate::products::END
);

/// Cold exact `ordinary` verification for a row or column tile whose fast
/// exponent filter tripped (e.g., on exact `0.0` or edge-of-range ordinary values).
#[cold]
#[inline(never)]
#[target_feature(enable = "avx2,fma")]
fn all_ordinary_slices<const K: usize>(slices: [&[f64]; K]) -> bool {
    slices.into_iter().all(|s| full_range_check(s))
}

/// 4-column fused AVX2+FMA `y <- y + sum_k ax[k] * cols[k]` reducing `y` bandwidth by 4x.
/// When `CHECK` is true, certifies all four columns are `ordinary`.
#[inline]
#[target_feature(enable = "avx2,fma")]
fn axpy4_cols_avx2_fma<const CHECK: bool>(y: &mut [f64], cols: [&[f64]; 4], ax: [f64; 4]) -> bool {
    use std::arch::x86_64::{
        _mm256_add_epi64, _mm256_castpd_si256, _mm256_or_si256, _mm256_set1_epi64x,
        _mm256_setzero_si256, _mm256_testz_si256,
    };
    let v_ax = [
        _mm256_set1_pd(ax[0]),
        _mm256_set1_pd(ax[1]),
        _mm256_set1_pd(ax[2]),
        _mm256_set1_pd(ax[3]),
    ];
    let neg_first = _mm256_set1_epi64x(-GEMV_CHECK_FIRST);
    let (mut f0, mut f1) = (_mm256_setzero_si256(), _mm256_setzero_si256());

    let (y8, y_tail) = y.as_chunks_mut::<8>();
    let [c0, c1, c2, c3] = cols.map(|c| c.as_chunks::<8>());
    for (step, yb) in y8.iter_mut().enumerate() {
        let yc = yb.as_chunks_mut::<4>().0;
        let (mut yv0, mut yv1) = (loadu_pd4(&yc[0]), loadu_pd4(&yc[1]));
        for (k, blk) in [c0.0[step], c1.0[step], c2.0[step], c3.0[step]]
            .iter()
            .enumerate()
        {
            let a = blk.as_chunks::<4>().0;
            let (x0, x1) = (loadu_pd4(&a[0]), loadu_pd4(&a[1]));
            yv0 = _mm256_fmadd_pd(v_ax[k], x0, yv0);
            yv1 = _mm256_fmadd_pd(v_ax[k], x1, yv1);
            if CHECK {
                f0 = _mm256_or_si256(f0, _mm256_add_epi64(_mm256_castpd_si256(x0), neg_first));
                f1 = _mm256_or_si256(f1, _mm256_add_epi64(_mm256_castpd_si256(x1), neg_first));
            }
        }
        storeu_pd4(&mut yc[0], yv0);
        storeu_pd4(&mut yc[1], yv1);
    }

    let (y4, y_rem) = y_tail.as_chunks_mut::<4>();
    let [t0, t1, t2, t3] = [c0.1, c1.1, c2.1, c3.1].map(|c| c.as_chunks::<4>());
    for (step, yv_dst) in y4.iter_mut().enumerate() {
        let mut yv = loadu_pd4(yv_dst);
        for (k, col) in [&t0.0[step], &t1.0[step], &t2.0[step], &t3.0[step]]
            .into_iter()
            .enumerate()
        {
            let xv = loadu_pd4(col);
            yv = _mm256_fmadd_pd(v_ax[k], xv, yv);
            if CHECK {
                f0 = _mm256_or_si256(f0, _mm256_add_epi64(_mm256_castpd_si256(xv), neg_first));
            }
        }
        storeu_pd4(yv_dst, yv);
    }

    if CHECK {
        let fast_ok =
            _mm256_testz_si256(_mm256_or_si256(f0, f1), _mm256_set1_epi64x(0x600 << 52)) != 0;
        let rem_ok = y_rem.is_empty()
            || [t0.1, t1.1, t2.1, t3.1]
                .into_iter()
                .all(|s| s.iter().all(|&v| crate::products::ordinary(v)));
        if !rem_ok || (!fast_ok && !all_ordinary_slices(cols)) {
            return false;
        }
    }

    for (i, yv) in y_rem.iter_mut().enumerate() {
        let mut acc = *yv;
        acc = ax[0].mul_add(t0.1[i], acc);
        acc = ax[1].mul_add(t1.1[i], acc);
        acc = ax[2].mul_add(t2.1[i], acc);
        acc = ax[3].mul_add(t3.1[i], acc);
        *yv = acc;
    }
    true
}

/// Inner column-major 4-column blocked loop shared by unchecked and checked GEMV.
#[inline]
#[target_feature(enable = "avx2,fma")]
fn gemv_col_body<const CHECK: bool>(
    y: &mut [f64],
    alpha: f64,
    a_data: &[f64],
    lda: usize,
    m: usize,
    x: &[f64],
) -> bool {
    let n = x.len();
    let mut j = 0_usize;
    while j + 4 <= n {
        let ax = [
            alpha * x[j],
            alpha * x[j + 1],
            alpha * x[j + 2],
            alpha * x[j + 3],
        ];
        let cols = [
            &a_data[j * lda..j * lda + m],
            &a_data[(j + 1) * lda..(j + 1) * lda + m],
            &a_data[(j + 2) * lda..(j + 2) * lda + m],
            &a_data[(j + 3) * lda..(j + 3) * lda + m],
        ];
        if ax.iter().all(|&v| v != 0.0) {
            if !axpy4_cols_avx2_fma::<CHECK>(y, cols, ax) {
                return false;
            }
        } else {
            for (axk, ck) in ax.into_iter().zip(cols) {
                if axk != 0.0 {
                    if CHECK && !clean_strip::<true>(ck) {
                        return false;
                    }
                    axpy_avx2_fma(axk, ck, y);
                }
            }
        }
        j += 4;
    }

    while j < n {
        let axj = alpha * x[j];
        if axj != 0.0 {
            let col = &a_data[j * lda..j * lda + m];
            if CHECK && !clean_strip::<true>(col) {
                return false;
            }
            axpy_avx2_fma(axj, col, y);
        }
        j += 1;
    }
    true
}

#[inline]
#[target_feature(enable = "avx2,fma")]
fn gemv_col_step<const VECS: usize, const HAS_TAIL: bool>(
    acc: &mut [__m256d; VECS],
    tail: &mut [f64],
    ax: f64,
    col_slice: &[f64],
) {
    if VECS > 0 {
        let av = _mm256_set1_pd(ax);
        for (a, c) in acc.iter_mut().zip(col_slice[..4 * VECS].as_chunks::<4>().0) {
            *a = _mm256_fmadd_pd(av, loadu_pd4(c), *a);
        }
    }
    if HAS_TAIL {
        for (t, &c) in tail.iter_mut().zip(&col_slice[4 * VECS..]) {
            *t = ax.mul_add(c, *t);
        }
    }
}

/// Register-resident `4 * VECS + tail`-row column-major strip keeping `y` in registers across
/// `j = 0..x.len()` with 4-column unrolled nonzero checks in exact sequential FMA order.
#[inline]
#[target_feature(enable = "avx2,fma")]
fn gemv_col_strip<const VECS: usize, const HAS_TAIL: bool>(
    beta: f64,
    y_slice: &mut [f64],
    alpha: f64,
    a_data: &[f64],
    lda: usize,
    i0: usize,
    x: &[f64],
) {
    let (v_part, s_part) = y_slice.split_at_mut(4 * VECS);
    let y_vecs = v_part.as_chunks_mut::<4>().0;
    let tail_len = if HAS_TAIL { s_part.len() } else { 0 };
    let strip_len = 4 * VECS + tail_len;
    let mut acc = [_mm256_setzero_pd(); VECS];
    let mut tail_buf = [0.0_f64; 3];
    let tail = &mut tail_buf[..tail_len];
    if beta == 1.0 {
        for (a, yv) in acc.iter_mut().zip(y_vecs.iter()) {
            *a = loadu_pd4(yv);
        }
        if HAS_TAIL {
            tail.copy_from_slice(s_part);
        }
    } else if beta != 0.0 {
        let bv = _mm256_set1_pd(beta);
        for (a, yv) in acc.iter_mut().zip(y_vecs.iter()) {
            *a = _mm256_mul_pd(bv, loadu_pd4(yv));
        }
        if HAS_TAIL {
            for (t, &s) in tail.iter_mut().zip(s_part.iter()) {
                *t = beta * s;
            }
        }
    }
    let (x4, x_rem) = x.as_chunks::<4>();
    for (blk, xq) in x4.iter().enumerate() {
        let j0 = blk * 4;
        let ax = [alpha * xq[0], alpha * xq[1], alpha * xq[2], alpha * xq[3]];
        if ax.iter().all(|&v| v != 0.0) {
            for (d, &axd) in ax.iter().enumerate() {
                let b = (j0 + d) * lda + i0;
                gemv_col_step::<VECS, HAS_TAIL>(&mut acc, tail, axd, &a_data[b..b + strip_len]);
            }
        } else {
            for (d, &axd) in ax.iter().enumerate() {
                if axd != 0.0 {
                    let b = (j0 + d) * lda + i0;
                    gemv_col_step::<VECS, HAS_TAIL>(&mut acc, tail, axd, &a_data[b..b + strip_len]);
                }
            }
        }
    }
    for (d, &xj) in x_rem.iter().enumerate() {
        let axj = alpha * xj;
        if axj != 0.0 {
            let b = (x4.len() * 4 + d) * lda + i0;
            gemv_col_step::<VECS, HAS_TAIL>(&mut acc, tail, axj, &a_data[b..b + strip_len]);
        }
    }
    for (yv, &a) in y_vecs.iter_mut().zip(acc.iter()) {
        storeu_pd4(yv, a);
    }
    if HAS_TAIL {
        s_part.copy_from_slice(tail);
    }
}

/// 16-row strip-mined register-resident column-major GEMV for compact row counts (`m <= 64`,
/// `lda <= 64`), fusing any `1..=3` scalar tail rows into the final strip to avoid extra sweeps.
#[target_feature(enable = "avx2,fma")]
fn gemv_col_small_m(beta: f64, y: &mut [f64], alpha: f64, a_data: &[f64], lda: usize, x: &[f64]) {
    let m = y.len();
    let mut i0 = 0_usize;
    while m - i0 >= 20 || (m - i0 == 16) {
        gemv_col_strip::<4, false>(beta, &mut y[i0..i0 + 16], alpha, a_data, lda, i0, x);
        i0 += 16;
    }
    let rem = m - i0;
    if rem == 0 {
        return;
    }
    let sub = &mut y[i0..m];
    match (rem / 4, !rem.is_multiple_of(4)) {
        (4, true) => gemv_col_strip::<4, true>(beta, sub, alpha, a_data, lda, i0, x),
        (3, false) => gemv_col_strip::<3, false>(beta, sub, alpha, a_data, lda, i0, x),
        (3, true) => gemv_col_strip::<3, true>(beta, sub, alpha, a_data, lda, i0, x),
        (2, false) => gemv_col_strip::<2, false>(beta, sub, alpha, a_data, lda, i0, x),
        (2, true) => gemv_col_strip::<2, true>(beta, sub, alpha, a_data, lda, i0, x),
        (1, false) => gemv_col_strip::<1, false>(beta, sub, alpha, a_data, lda, i0, x),
        (1, true) => gemv_col_strip::<1, true>(beta, sub, alpha, a_data, lda, i0, x),
        (0, true) => gemv_col_strip::<0, true>(beta, sub, alpha, a_data, lda, i0, x),
        _ => {}
    }
}

/// Column-major 4-column register-blocked AVX2+FMA `y <- beta * y + alpha * A * x`.
#[target_feature(enable = "avx2,fma")]
fn gemv_col_avx2_fma(
    beta: f64,
    y: &mut [f64],
    alpha: f64,
    a_data: &[f64],
    lda: usize,
    m: usize,
    x: &[f64],
) {
    if alpha == 0.0 || x.is_empty() || m == 0 {
        if beta == 0.0 {
            y.fill(0.0);
        } else if beta != 1.0 {
            scal_avx2_fma(beta, y);
        }
        return;
    }
    if m <= 64 && lda <= 64 {
        gemv_col_small_m(beta, &mut y[..m], alpha, a_data, lda, x);
        return;
    }
    if beta == 0.0 {
        y.fill(0.0);
    } else if beta != 1.0 {
        scal_avx2_fma(beta, y);
    }
    let _ = gemv_col_body::<false>(y, alpha, a_data, lda, m, x);
}

/// Checked single-pass column-major AVX2+FMA GEMV staging only `staged[..m]`.
/// Skips columns where `x[j] == 0.0` (matching masked-zero semantics) and
/// returns `true` iff `x`, active `y_in`, and all active columns are `ordinary`.
#[target_feature(enable = "avx2,fma")]
fn gemv_col_checked_avx2_fma(
    beta: f64,
    y_in: &[f64],
    staged: &mut [std::mem::MaybeUninit<f64>],
    alpha: f64,
    a_data: &[f64],
    lda: usize,
    x: &[f64],
) -> bool {
    let inputs_ok = if beta == 0.0 {
        ordinary_strips([x])
    } else {
        ordinary_strips([x, y_in])
    };
    if !inputs_ok {
        return false;
    }

    let m = y_in.len();
    if beta == 0.0 {
        for slot in staged.iter_mut() {
            slot.write(0.0);
        }
    } else if beta == 1.0 {
        for (slot, &v) in staged.iter_mut().zip(y_in.iter()) {
            slot.write(v);
        }
    } else {
        for (slot, &v) in staged.iter_mut().zip(y_in.iter()) {
            slot.write(beta * v);
        }
    }
    let ptr = staged.as_mut_ptr().cast::<f64>();
    // SAFETY: Every element of `staged[..m]` was initialized above,
    // `MaybeUninit<f64>` is `#[repr(transparent)]` over `f64`, `ptr` preserves
    // `staged`'s exclusive mutable provenance for `m` elements, and `staged`
    // is not accessed while `y_buf` is live.
    let y_buf = unsafe { std::slice::from_raw_parts_mut(ptr, m) };
    gemv_col_body::<true>(y_buf, alpha, a_data, lda, m, x)
}

const GEMV_LONG_ROW: usize = 256;

/// `ROWS`-row (`4` or `8`) AVX2+FMA inner loop unrolled by `8` columns (`2` YMM vectors of `x`
/// reused across `ROWS` rows per iteration) with `2` independent flag lanes.
#[inline]
#[target_feature(enable = "avx2,fma")]
fn gemv_block_w8<const ROWS: usize, const CHECK: bool>(
    x: &[[f64; 8]],
    rows: [&[[f64; 8]]; ROWS],
    acc: &mut [__m256d; ROWS],
) -> std::arch::x86_64::__m256i {
    use std::arch::x86_64::{
        _mm256_add_epi64, _mm256_castpd_si256, _mm256_or_si256, _mm256_set1_epi64x,
        _mm256_setzero_si256,
    };
    let n_blk = x.len();
    if rows.iter().any(|row| row.len() < n_blk) {
        return _mm256_setzero_si256();
    }
    let neg_first = _mm256_set1_epi64x(-GEMV_CHECK_FIRST);
    let mut a = *acc;
    let mut f0 = _mm256_setzero_si256();
    let mut f1 = _mm256_setzero_si256();
    for (step, xb) in x.iter().enumerate() {
        let xc = xb.as_chunks::<4>().0;
        for (p, x4) in xc.iter().enumerate() {
            let xv = loadu_pd4(x4);
            for r in 0..ROWS {
                let v = loadu_pd4(&rows[r][step].as_chunks::<4>().0[p]);
                a[r] = _mm256_fmadd_pd(v, xv, a[r]);
                if CHECK {
                    let s = _mm256_add_epi64(_mm256_castpd_si256(v), neg_first);
                    if (r & 1) == 0 {
                        f0 = _mm256_or_si256(f0, s);
                    } else {
                        f1 = _mm256_or_si256(f1, s);
                    }
                }
            }
        }
    }
    *acc = a;
    if CHECK {
        _mm256_or_si256(f0, f1)
    } else {
        _mm256_setzero_si256()
    }
}

/// Shared row-tile dot-product driver for `ROWS` (`4` or `8`, `GROUPS = ROWS / 4`) consecutive
/// rows, preserving exact `dot_scalar_4way` reduction order across alignment peeling and tails
/// with zero intermediate stack round-trips.
#[inline]
#[target_feature(enable = "avx2,fma")]
fn gemv_dots<const ROWS: usize, const GROUPS: usize, const CHECK: bool>(
    data: &[f64],
    i: usize,
    lda: usize,
    x: &[f64],
    lead: usize,
) -> Option<[__m256d; GROUPS]> {
    use std::arch::x86_64::{
        _mm256_add_epi64, _mm256_and_pd, _mm256_andnot_pd, _mm256_blendv_pd, _mm256_castpd_si256,
        _mm256_castsi256_pd, _mm256_cmpgt_epi64, _mm256_or_si256, _mm256_set1_epi64x,
        _mm256_setr_epi64x, _mm256_testz_si256,
    };
    let n = x.len();
    let rows: [&[f64]; ROWS] = std::array::from_fn(|r| {
        let start = (i + r) * lda;
        &data[start..start + n]
    });
    let full = n / 4 * 4;
    let mut acc = [_mm256_setzero_pd(); ROWS];
    let end = full - (4 - lead) % 4;
    let mask = if lead != 0 {
        let m = _mm256_castsi256_pd(_mm256_cmpgt_epi64(
            _mm256_set1_epi64x(lead as i64),
            _mm256_setr_epi64x(0, 1, 2, 3),
        ));
        let xv = _mm256_and_pd(m, loadu_pd4(&x.as_chunks::<4>().0[0]));
        for r in 0..ROWS {
            let a = _mm256_and_pd(m, loadu_pd4(&rows[r].as_chunks::<4>().0[0]));
            acc[r] = rotate_left(_mm256_fmadd_pd(a, xv, _mm256_setzero_pd()), lead);
        }
        m
    } else {
        _mm256_setzero_pd()
    };

    let (blocks, rest) = x[lead..end].as_chunks::<8>();
    let strips = rows.map(|row| row[lead..end].as_chunks::<8>());
    let mut flags = gemv_block_w8::<ROWS, CHECK>(blocks, strips.map(|s| s.0), &mut acc);

    if let Some(chunk) = rest.first_chunk::<4>() {
        let xv = loadu_pd4(chunk);
        let neg_first = _mm256_set1_epi64x(-GEMV_CHECK_FIRST);
        for (a_slot, (_, rr)) in acc.iter_mut().zip(strips) {
            let v = loadu_pd4(&rr.as_chunks::<4>().0[0]);
            if CHECK {
                flags = _mm256_or_si256(flags, _mm256_add_epi64(_mm256_castpd_si256(v), neg_first));
            }
            *a_slot = _mm256_fmadd_pd(v, xv, *a_slot);
        }
    }

    if CHECK {
        let fast_ok = _mm256_testz_si256(flags, _mm256_set1_epi64x(0x600 << 52)) != 0;
        let ends_ok = (lead == 0 && end == n)
            || rows.iter().all(|row| {
                row[..lead]
                    .iter()
                    .chain(&row[end..])
                    .all(|&v| crate::products::ordinary(v))
            });
        if !ends_ok || (!fast_ok && !all_ordinary_slices(rows)) {
            return None;
        }
    }

    if lead != 0 {
        let last = full / 4 - 1;
        let xv = _mm256_andnot_pd(mask, loadu_pd4(&x.as_chunks::<4>().0[last]));
        for r in 0..ROWS {
            let a = _mm256_andnot_pd(mask, loadu_pd4(&rows[r].as_chunks::<4>().0[last]));
            let prior = rotate_left(acc[r], 4 - lead);
            acc[r] = _mm256_blendv_pd(_mm256_fmadd_pd(a, xv, prior), prior, mask);
        }
    }

    let mut out = [_mm256_setzero_pd(); GROUPS];
    if full < n {
        let mut tails = [0.0; ROWS];
        for (p, &xv) in x[full..].iter().enumerate() {
            for r in 0..ROWS {
                tails[r] = rows[r][full + p].mul_add(xv, tails[r]);
            }
        }
        for (k, tail) in tails.as_chunks::<4>().0.iter().enumerate() {
            let t = k * 4;
            out[k] = _mm256_add_pd(
                hsum4_vec(acc[t], acc[t + 1], acc[t + 2], acc[t + 3]),
                loadu_pd4(tail),
            );
        }
    } else {
        for (k, slot) in out.iter_mut().enumerate() {
            let t = k * 4;
            *slot = hsum4_vec(acc[t], acc[t + 1], acc[t + 2], acc[t + 3]);
        }
    }
    Some(out)
}

#[inline]
#[target_feature(enable = "avx2,fma")]
fn scale_dots4(dv: __m256d, y_old: Option<&[f64; 4]>, alpha: f64, beta: f64) -> __m256d {
    let av = _mm256_set1_pd(alpha);
    if beta == 0.0 {
        _mm256_mul_pd(av, dv)
    } else if let Some(prev) = y_old {
        if beta == 1.0 {
            _mm256_fmadd_pd(av, dv, loadu_pd4(prev))
        } else {
            _mm256_fmadd_pd(av, dv, _mm256_mul_pd(_mm256_set1_pd(beta), loadu_pd4(prev)))
        }
    } else {
        _mm256_mul_pd(av, dv)
    }
}

/// Register-resident small-`n` (`n <= 32`) row-major GEMV keeping `x` in YMM registers across
/// all `y.len()` rows while preserving exact `dot_scalar_4way` 4-lane reduction order (`0`-ULP).
#[target_feature(enable = "avx2,fma")]
fn gemv_row_small_n(beta: f64, y: &mut [f64], alpha: f64, a_data: &[f64], lda: usize, x: &[f64]) {
    let n = x.len();
    let (x4, x_rem) = x.as_chunks::<4>();
    let q = x4.len();
    let mut xv = [_mm256_setzero_pd(); 8];
    for (dst, src) in xv.iter_mut().zip(x4) {
        *dst = loadu_pd4(src);
    }
    let full = q * 4;
    let mut i = 0;
    while i + 4 <= y.len() {
        let r0 = &a_data[i * lda..i * lda + n];
        let r1 = &a_data[(i + 1) * lda..(i + 1) * lda + n];
        let r2 = &a_data[(i + 2) * lda..(i + 2) * lda + n];
        let r3 = &a_data[(i + 3) * lda..(i + 3) * lda + n];
        let (c0, c1, c2, c3) = (
            r0.as_chunks::<4>().0,
            r1.as_chunks::<4>().0,
            r2.as_chunks::<4>().0,
            r3.as_chunks::<4>().0,
        );
        let (mut a0, mut a1, mut a2, mut a3) = (
            _mm256_setzero_pd(),
            _mm256_setzero_pd(),
            _mm256_setzero_pd(),
            _mm256_setzero_pd(),
        );
        for (&xvp, (((v0, v1), v2), v3)) in xv[..q].iter().zip(c0.iter().zip(c1).zip(c2).zip(c3)) {
            a0 = _mm256_fmadd_pd(loadu_pd4(v0), xvp, a0);
            a1 = _mm256_fmadd_pd(loadu_pd4(v1), xvp, a1);
            a2 = _mm256_fmadd_pd(loadu_pd4(v2), xvp, a2);
            a3 = _mm256_fmadd_pd(loadu_pd4(v3), xvp, a3);
        }
        let mut dv = hsum4_vec(a0, a1, a2, a3);
        if !x_rem.is_empty() {
            let mut t = [0.0; 4];
            for (p, &xt) in x_rem.iter().enumerate() {
                t[0] = r0[full + p].mul_add(xt, t[0]);
                t[1] = r1[full + p].mul_add(xt, t[1]);
                t[2] = r2[full + p].mul_add(xt, t[2]);
                t[3] = r3[full + p].mul_add(xt, t[3]);
            }
            dv = _mm256_add_pd(dv, loadu_pd4(&t));
        }
        let dst = &mut y[i..i + 4].as_chunks_mut::<4>().0[0];
        let v = scale_dots4(dv, (beta != 0.0).then_some(&*dst), alpha, beta);
        storeu_pd4(dst, v);
        i += 4;
    }
    while i < y.len() {
        let s = dot_avx2_fma(&a_data[i * lda..i * lda + n], x);
        super::x86_avx2_direct::commit_scalar_entry(&mut y[i], s, alpha, beta, true);
        i += 1;
    }
}

/// Row-major (or transposed column-major) unchecked AVX2+FMA GEMV.
#[target_feature(enable = "avx2,fma")]
fn gemv_row_avx2_fma(beta: f64, y: &mut [f64], alpha: f64, a_data: &[f64], lda: usize, x: &[f64]) {
    let n = x.len();
    if n == 0 || alpha == 0.0 {
        if beta == 0.0 {
            y.fill(0.0);
        } else if beta != 1.0 {
            scal_avx2_fma(beta, y);
        }
        return;
    }
    if n <= 32 {
        gemv_row_small_n(beta, y, alpha, a_data, lda, x);
        return;
    }

    let lead = if n >= GEMV_LONG_ROW && lda.is_multiple_of(4) {
        a_data.as_ptr().align_offset(32) % 4
    } else {
        0
    };
    let mut i = 0;
    while i + 8 <= y.len() {
        let Some(dots) = gemv_dots::<8, 2, false>(a_data, i, lda, x, lead) else {
            return;
        };
        let dsts = y[i..i + 8].as_chunks_mut::<4>().0;
        for k in 0..2 {
            let v = scale_dots4(dots[k], (beta != 0.0).then_some(&dsts[k]), alpha, beta);
            storeu_pd4(&mut dsts[k], v);
        }
        i += 8;
    }
    if i + 4 <= y.len() {
        let Some([dots]) = gemv_dots::<4, 1, false>(a_data, i, lda, x, lead) else {
            return;
        };
        let dst = &mut y[i..i + 4].as_chunks_mut::<4>().0[0];
        let v = scale_dots4(dots, (beta != 0.0).then_some(&*dst), alpha, beta);
        storeu_pd4(dst, v);
        i += 4;
    }
    while i < y.len() {
        let row = &a_data[i * lda..i * lda + n];
        let s = dot_avx2_fma(row, x);
        super::x86_avx2_direct::commit_scalar_entry(&mut y[i], s, alpha, beta, true);
        i += 1;
    }
}

/// Checked single-pass row-major AVX2+FMA GEMV writing into uninitialized
/// stack storage `staged` while reading `y_in` only when `beta != 0.0`.
/// Returns `true` iff `x`, active `y_in`, and all rows of `a_data` are
/// `ordinary`, in which case every slot of `staged` is initialized.
#[target_feature(enable = "avx2,fma")]
fn gemv_row_checked_avx2_fma(
    beta: f64,
    y_in: &[f64],
    staged: &mut [std::mem::MaybeUninit<f64>],
    alpha: f64,
    a_data: &[f64],
    lda: usize,
    x: &[f64],
) -> bool {
    let inputs_ok = if beta == 0.0 {
        ordinary_strips([x])
    } else {
        ordinary_strips([x, y_in])
    };
    if !inputs_ok {
        return false;
    }

    let n = x.len();
    let lead = if n >= GEMV_LONG_ROW && lda.is_multiple_of(4) {
        a_data.as_ptr().align_offset(32) % 4
    } else {
        0
    };
    let mut i = 0;
    while i + 8 <= y_in.len() {
        let Some(dots) = gemv_dots::<8, 2, true>(a_data, i, lda, x, lead) else {
            return false;
        };
        let prevs = y_in[i..i + 8].as_chunks::<4>().0;
        for (k, dst_chunk) in staged[i..i + 8]
            .as_chunks_mut::<4>()
            .0
            .iter_mut()
            .enumerate()
        {
            let v = scale_dots4(dots[k], (beta != 0.0).then_some(&prevs[k]), alpha, beta);
            let mut tmp = [0.0_f64; 4];
            storeu_pd4(&mut tmp, v);
            for (slot, val) in dst_chunk.iter_mut().zip(tmp) {
                slot.write(val);
            }
        }
        i += 8;
    }
    if i + 4 <= y_in.len() {
        let Some([dots]) = gemv_dots::<4, 1, true>(a_data, i, lda, x, lead) else {
            return false;
        };
        let prev = (beta != 0.0).then(|| &y_in[i..i + 4].as_chunks::<4>().0[0]);
        let v = scale_dots4(dots, prev, alpha, beta);
        let mut tmp = [0.0_f64; 4];
        storeu_pd4(&mut tmp, v);
        for (slot, val) in staged[i..i + 4].iter_mut().zip(tmp) {
            slot.write(val);
        }
        i += 4;
    }
    while i < y_in.len() {
        let row = &a_data[i * lda..i * lda + n];
        if !clean_strip::<true>(row) {
            return false;
        }
        let s = dot_avx2_fma(row, x);
        let val = if beta == 0.0 {
            alpha * s
        } else if beta == 1.0 {
            alpha.mul_add(s, y_in[i])
        } else {
            alpha.mul_add(s, beta * y_in[i])
        };
        staged[i].write(val);
        i += 1;
    }
    true
}

#[inline]
#[target_feature(enable = "avx2,fma")]
fn rotate_left(v: __m256d, shift: usize) -> __m256d {
    use std::arch::x86_64::_mm256_permute4x64_pd;
    match shift {
        1 => _mm256_permute4x64_pd::<0b00_11_10_01>(v),
        2 => _mm256_permute4x64_pd::<0b01_00_11_10>(v),
        3 => _mm256_permute4x64_pd::<0b10_01_00_11>(v),
        _ => v,
    }
}

/// Fused single-pass 1-column AVX2+FMA `y_tail += ax * col` AND `return dot(col, x_tail)`.
#[inline]
#[target_feature(enable = "avx2,fma")]
fn fused_dot_axpy_1col_avx2_fma(ax: f64, col: &[f64], x_tail: &[f64], y_tail: &mut [f64]) -> f64 {
    if ax == 0.0 {
        return dot_avx2_fma(col, x_tail);
    }
    let ax_v = _mm256_set1_pd(ax);
    let mut dot0 = _mm256_setzero_pd();
    let (c4, c_r) = col.as_chunks::<4>();
    let (x4, x_r) = x_tail.as_chunks::<4>();
    let (y4, y_r) = y_tail.as_chunks_mut::<4>();
    for ((cv, xv), yv) in c4.iter().zip(x4.iter()).zip(y4.iter_mut()) {
        let av = loadu_pd4(cv);
        let r = _mm256_fmadd_pd(ax_v, av, loadu_pd4(yv));
        storeu_pd4(yv, r);
        dot0 = _mm256_fmadd_pd(av, loadu_pd4(xv), dot0);
    }

    let mut sum = 0.0_f64;
    for ((&av, &xv), yv) in c_r.iter().zip(x_r.iter()).zip(y_r.iter_mut()) {
        *yv = ax.mul_add(av, *yv);
        sum = av.mul_add(xv, sum);
    }
    hsum_pd(dot0) + sum
}

/// Fuse four neighboring lower-column AXPYs and dot products over the common
/// tail. Store each dot lane in physical row order and rotate back by the
/// start of that column's dot before reducing. Start and end fragments keep
/// the scalar four-way reduction tree, including the final scalar remainder.
#[inline]
#[target_feature(enable = "avx2,fma")]
fn symv_lower_four(alpha: f64, y: &mut [f64], cols: [&[f64]; 4], x: &[f64], ax: [f64; 4]) {
    // The caller first peels 0..3 columns, so the common tail ends
    // at a four-row boundary. The last four rows finish each dot.
    let last = x.len() / 4 - 1;
    let mut seed = [[0.0; 4]; 4];
    for c in 0..4 {
        for i in c..4 {
            y[i] = ax[c].mul_add(cols[c][i], y[i]);
            if i > c {
                seed[c][i] = cols[c][i].mul_add(x[i], 0.0);
            }
        }
    }
    let mut d0 = loadu_pd4(&seed[0]);
    let mut d1 = loadu_pd4(&seed[1]);
    let mut d2 = loadu_pd4(&seed[2]);
    let mut d3 = _mm256_setzero_pd();
    let s0 = _mm256_set1_pd(ax[0]);
    let s1 = _mm256_set1_pd(ax[1]);
    let s2 = _mm256_set1_pd(ax[2]);
    let s3 = _mm256_set1_pd(ax[3]);
    let x4 = x.as_chunks::<4>().0;
    let y4 = y.as_chunks_mut::<4>().0;
    let c0 = cols[0].as_chunks::<4>().0;
    let c1 = cols[1].as_chunks::<4>().0;
    let c2 = cols[2].as_chunks::<4>().0;
    let c3 = cols[3].as_chunks::<4>().0;
    for i in 1..last {
        let xv = loadu_pd4(&x4[i]);
        let mut yv = loadu_pd4(&y4[i]);
        let a0 = loadu_pd4(&c0[i]);
        let a1 = loadu_pd4(&c1[i]);
        let a2 = loadu_pd4(&c2[i]);
        let a3 = loadu_pd4(&c3[i]);
        yv = _mm256_fmadd_pd(s0, a0, yv);
        d0 = _mm256_fmadd_pd(a0, xv, d0);
        yv = _mm256_fmadd_pd(s1, a1, yv);
        d1 = _mm256_fmadd_pd(a1, xv, d1);
        yv = _mm256_fmadd_pd(s2, a2, yv);
        d2 = _mm256_fmadd_pd(a2, xv, d2);
        yv = _mm256_fmadd_pd(s3, a3, yv);
        d3 = _mm256_fmadd_pd(a3, xv, d3);
        storeu_pd4(&mut y4[i], yv);
    }

    let mut yv = loadu_pd4(&y4[last]);
    yv = _mm256_fmadd_pd(s0, loadu_pd4(&c0[last]), yv);
    yv = _mm256_fmadd_pd(s1, loadu_pd4(&c1[last]), yv);
    yv = _mm256_fmadd_pd(s2, loadu_pd4(&c2[last]), yv);
    yv = _mm256_fmadd_pd(s3, loadu_pd4(&c3[last]), yv);
    storeu_pd4(&mut y4[last], yv);
    y[0] = alpha.mul_add(finish_dot::<0>(d0, &c0[last], &x4[last]), y[0]);
    y[1] = alpha.mul_add(finish_dot::<1>(d1, &c1[last], &x4[last]), y[1]);
    y[2] = alpha.mul_add(finish_dot::<2>(d2, &c2[last], &x4[last]), y[2]);
    y[3] = alpha.mul_add(finish_dot::<3>(d3, &c3[last], &x4[last]), y[3]);
}

/// The dot for column C starts at row C+1. Its last complete group
/// therefore includes rows 0..=C of the final four. Add all remaining
/// entries as one scalar tail, exactly as in dot_scalar_4way.
#[inline]
#[target_feature(enable = "avx2,fma")]
fn finish_dot<const C: usize>(acc: __m256d, a: &[f64; 4], x: &[f64; 4]) -> f64 {
    let mut lanes = [0.0; 4];
    storeu_pd4(&mut lanes, acc);
    for i in 0..=C {
        lanes[i] = a[i].mul_add(x[i], lanes[i]);
    }
    let mut rem = 0.0;
    for i in C + 1..4 {
        rem = a[i].mul_add(x[i], rem);
    }
    let sum = (lanes[(C + 1) % 4] + lanes[(C + 2) % 4]) + (lanes[(C + 3) % 4] + lanes[C]);
    sum + rem
}

/// Column-major lower-triangle SYMV. Fuse the AXPY and dot over each complete
/// column tail. Adding partial dots separately to the diagonal changes cancellation
/// and can overflow even when the scalar result is finite.
#[target_feature(enable = "avx2,fma")]
fn symv_lower_col_avx2_fma(
    beta: f64,
    y: &mut [f64],
    alpha: f64,
    a_data: &[f64],
    lda: usize,
    x: &[f64],
    cols: usize,
) {
    let n = x.len();
    if beta == 0.0 {
        y.fill(0.0);
    } else if beta != 1.0 {
        scal_avx2_fma(beta, y);
    }
    if alpha == 0.0 || n == 0 {
        return;
    }

    let mut j = 0;
    while j < cols {
        // Use a single column for short tails and for groups with zero
        // coefficients. AXPY must skip those terms even when A has infinities.
        if cols - j >= 4 && n - j >= 64 && (n - j).is_multiple_of(4) {
            let ax = [
                alpha * x[j],
                alpha * x[j + 1],
                alpha * x[j + 2],
                alpha * x[j + 3],
            ];
            if ax.iter().all(|&v| v != 0.0) {
                let col = |k: usize| &a_data[(j + k) * lda + j..(j + k) * lda + n];
                symv_lower_four(
                    alpha,
                    &mut y[j..],
                    [col(0), col(1), col(2), col(3)],
                    &x[j..],
                    ax,
                );
                j += 4;
                continue;
            }
        }

        let col = &a_data[j * lda..j * lda + n];
        let axj = alpha * x[j];
        y[j] = axj.mul_add(col[j], y[j]);
        if j + 1 < n {
            let (y_head, y_tail) = y.split_at_mut(j + 1);
            let d = fused_dot_axpy_1col_avx2_fma(axj, &col[j + 1..n], &x[j + 1..n], y_tail);
            y_head[j] = alpha.mul_add(d, y_head[j]);
        }
        j += 1;
    }
}

/// Row-major single-pass fused AVX2+FMA symmetric lower-triangle `symv` (reading strictly `i >= j`).
#[target_feature(enable = "avx2,fma")]
fn symv_lower_row_avx2_fma(
    beta: f64,
    y: &mut [f64],
    alpha: f64,
    a_data: &[f64],
    lda: usize,
    x: &[f64],
) {
    let n = x.len();
    if beta == 0.0 {
        y.fill(0.0);
    } else if beta != 1.0 {
        scal_avx2_fma(beta, y);
    }
    if alpha == 0.0 || n == 0 {
        return;
    }

    for i in 0..n {
        let row = &a_data[i * lda..i * lda + i + 1];
        let xi = x[i];
        let axi = alpha * xi;
        let dot_pre = if i > 0 {
            let (y_pre, _) = y.split_at_mut(i);
            fused_dot_axpy_1col_avx2_fma(axi, &row[..i], &x[..i], y_pre)
        } else {
            0.0
        };
        y[i] = alpha.mul_add(row[i].mul_add(xi, dot_pre), y[i]);
    }
}

/// 4-way fused AVX2+FMA outer-product update `cols[k] += s[k] * vec` reading `vec` once per 4
/// target slices.
#[inline]
#[target_feature(enable = "avx2,fma")]
fn ger4_slices_avx2_fma(vec: &[f64], cols: [&mut [f64]; 4], s: [f64; 4]) {
    let vs = [
        _mm256_set1_pd(s[0]),
        _mm256_set1_pd(s[1]),
        _mm256_set1_pd(s[2]),
        _mm256_set1_pd(s[3]),
    ];
    let (v8, v_t) = vec.as_chunks::<8>();
    let [c0, c1, c2, c3] = cols.map(|c| c.as_chunks_mut::<8>());
    for (step, vb) in v8.iter().enumerate() {
        let vc = vb.as_chunks::<4>().0;
        let (x0, x1) = (loadu_pd4(&vc[0]), loadu_pd4(&vc[1]));
        for (k, blk) in [
            &mut c0.0[step],
            &mut c1.0[step],
            &mut c2.0[step],
            &mut c3.0[step],
        ]
        .into_iter()
        .enumerate()
        {
            let a = blk.as_chunks_mut::<4>().0;
            let r0 = _mm256_fmadd_pd(vs[k], x0, loadu_pd4(&a[0]));
            let r1 = _mm256_fmadd_pd(vs[k], x1, loadu_pd4(&a[1]));
            storeu_pd4(&mut a[0], r0);
            storeu_pd4(&mut a[1], r1);
        }
    }
    let (v4, v_r) = v_t.as_chunks::<4>();
    let [t0, t1, t2, t3] = [c0.1, c1.1, c2.1, c3.1].map(|c| c.as_chunks_mut::<4>());
    for (step, vv) in v4.iter().enumerate() {
        let xv = loadu_pd4(vv);
        for (k, dst) in [
            &mut t0.0[step],
            &mut t1.0[step],
            &mut t2.0[step],
            &mut t3.0[step],
        ]
        .into_iter()
        .enumerate()
        {
            let r = _mm256_fmadd_pd(vs[k], xv, loadu_pd4(dst));
            storeu_pd4(dst, r);
        }
    }
    for (p, &xv) in v_r.iter().enumerate() {
        t0.1[p] = s[0].mul_add(xv, t0.1[p]);
        t1.1[p] = s[1].mul_add(xv, t1.1[p]);
        t2.1[p] = s[2].mul_add(xv, t2.1[p]);
        t3.1[p] = s[3].mul_add(xv, t3.1[p]);
    }
}

/// Rank-1 outer-product update `A <- A + alpha * x * y^T` for column-major or row-major `A`.
#[target_feature(enable = "avx2,fma")]
fn ger_avx2_fma(alpha: f64, x: &[f64], y: &[f64], a: &mut MatMut<'_, f64>) -> bool {
    let (m, n) = (a.nrows(), a.ncols());
    if m == 0 || n == 0 || alpha == 0.0 {
        return true;
    }

    if a.is_col_major() && (a.row_stride() == 1 || m == 1) {
        let mut j = 0_usize;
        while j + 4 <= n {
            let ay = [
                alpha * y[j],
                alpha * y[j + 1],
                alpha * y[j + 2],
                alpha * y[j + 3],
            ];
            if ay.iter().all(|&v| v != 0.0)
                && let Some(cols) = a.col_slices_4_mut(0, j, m)
            {
                ger4_slices_avx2_fma(x, cols, ay);
            } else {
                for (d, &ayd) in ay.iter().enumerate() {
                    if ayd != 0.0 {
                        let Some(col) = a.col_slice_mut(0, j + d, m) else {
                            return false;
                        };
                        axpy_avx2_fma(ayd, x, col);
                    }
                }
            }
            j += 4;
        }
        while j < n {
            let ayj = alpha * y[j];
            if ayj != 0.0 {
                let Some(col) = a.col_slice_mut(0, j, m) else {
                    return false;
                };
                axpy_avx2_fma(ayj, x, col);
            }
            j += 1;
        }
        return true;
    }

    if a.is_row_major() && (a.col_stride() == 1 || n == 1) {
        let mut i = 0_usize;
        while i + 4 <= m {
            let ax = [
                alpha * x[i],
                alpha * x[i + 1],
                alpha * x[i + 2],
                alpha * x[i + 3],
            ];
            if ax.iter().all(|&v| v != 0.0)
                && let Some(rows) = a.row_slices_4_mut(i, 0, n)
            {
                ger4_slices_avx2_fma(y, rows, ax);
            } else {
                for (d, &axd) in ax.iter().enumerate() {
                    if axd != 0.0 {
                        let Some(row) = a.row_slice_mut(i + d, 0, n) else {
                            return false;
                        };
                        axpy_avx2_fma(axd, y, row);
                    }
                }
            }
            i += 4;
        }
        while i < m {
            let axi = alpha * x[i];
            if axi != 0.0 {
                let Some(row) = a.row_slice_mut(i, 0, n) else {
                    return false;
                };
                axpy_avx2_fma(axi, y, row);
            }
            i += 1;
        }
        return true;
    }

    false
}

/// Dispatch entry for `dot` when AVX2+FMA is available at runtime.
#[inline]
#[must_use]
pub(crate) fn dot_avx2(a: &[f64], b: &[f64]) -> f64 {
    if a.is_empty() {
        return 0.0;
    }
    if !has_avx2_fma() {
        return super::dot_scalar_4way(a, b);
    }
    // SAFETY: AVX2+FMA checked above. Safe slices enforce bounds, alignment and aliasing.
    unsafe { dot_avx2_fma(a, b) }
}

/// Dispatch entry for `axpy` when AVX2+FMA is available at runtime.
#[inline]
pub(crate) fn axpy_avx2(alpha: f64, x: &[f64], y: &mut [f64]) {
    if x.is_empty() {
        return;
    }
    if !has_avx2_fma() {
        return super::axpy_scalar_4way(alpha, x, y);
    }
    // SAFETY: AVX2+FMA checked above. Safe slices enforce bounds, alignment and aliasing.
    unsafe { axpy_avx2_fma(alpha, x, y) }
}

/// Dispatch entry for `scal` with inline SSE2 fast path on short slices and 32B-aligned AVX2 bulk.
#[inline]
pub(crate) fn scal_avx2(alpha: f64, x: &mut [f64]) {
    if x.len() < STREAM_STORE_AVX2_MIN || !has_avx2_fma() {
        return super::scal_scalar_4way(alpha, x);
    }
    // SAFETY: AVX2+FMA checked above. Safe slices enforce bounds, alignment and aliasing.
    unsafe { scal_avx2_fma(alpha, x) }
}

/// Certify the matrix while computing into a bounded uninitialized stack
/// buffer (for both unit-strided row-major and column-major views). On any
/// non-ordinary input, `y` remains unmodified and the caller falls back to the
/// canonical validator for exact error reporting.
pub(crate) fn try_checked_gemv(
    beta: f64,
    y: &mut [f64],
    alpha: f64,
    a: MatRef<'_, f64>,
    x: &[f64],
) -> bool {
    // Limit stack staging to 8 KiB without zero-initializing unused capacity.
    const CAPACITY: usize = 1024;
    if !has_avx2_fma() || !(1..=CAPACITY).contains(&y.len()) || x.len() < 4 {
        return false;
    }
    let mut scratch = [std::mem::MaybeUninit::<f64>::uninit(); CAPACITY];
    let staged = &mut scratch[..y.len()];
    let ok = if let Some((data, lda)) = a.try_strided_row_major() {
        // SAFETY: AVX2+FMA checked above. Row spans, `x`, and `y` are
        // dimension-checked shared slices; `staged` is exclusive stack storage
        // disjoint from `y`. All vector loads/stores use checked array refs.
        unsafe { gemv_row_checked_avx2_fma(beta, y, staged, alpha, data, lda, x) }
    } else if let Some((data, lda)) = a.try_strided_col_major() {
        // SAFETY: AVX2+FMA checked above. Column spans, `x`, and `y` are
        // dimension-checked shared slices; `staged` is exclusive stack storage
        // disjoint from `y`. All vector loads/stores use checked array refs.
        unsafe { gemv_col_checked_avx2_fma(beta, y, staged, alpha, data, lda, x) }
    } else {
        return false;
    };
    if !ok {
        return false;
    }
    for (dst, src) in y.iter_mut().zip(staged.iter()) {
        // SAFETY: The checked kernel returned `true`, which only happens after
        // initializing every slot in `staged[..y.len()]`.
        *dst = unsafe { src.assume_init() };
    }
    true
}

/// Dispatch entry for `gemv` when AVX2+FMA is available at runtime, returning `true` if `a` had
/// unit-strided rows or columns and was handled directly in AVX2+FMA.
#[inline]
pub(crate) fn try_gemv_avx2(
    beta: f64,
    y: &mut [f64],
    alpha: f64,
    a: MatRef<'_, f64>,
    x: &[f64],
) -> bool {
    if !has_avx2_fma() {
        return false;
    }
    if let Some((a_data, lda)) = a.try_strided_row_major() {
        // SAFETY: AVX2+FMA checked above. The view validates each row span,
        // x has one entry per column, and y is exclusive. All vector loads
        // and stores use checked array references and permit unaligned data.
        unsafe { gemv_row_avx2_fma(beta, y, alpha, a_data, lda, x) };
        return true;
    }
    if let Some((a_data, lda)) = a.try_strided_col_major() {
        let m = a.nrows();
        // SAFETY: AVX2+FMA checked above. Safe slices enforce bounds, alignment and aliasing.
        unsafe { gemv_col_avx2_fma(beta, y, alpha, a_data, lda, m, x) };
        return true;
    }
    false
}

/// Dispatch entry for lower-triangular `symv` when AVX2+FMA is available at runtime, returning
/// `true` if `a_sym` had unit-strided columns or rows.
#[inline]
pub(crate) fn try_symv_lower_avx2(
    beta: f64,
    y: &mut [f64],
    alpha: f64,
    a_sym: MatRef<'_, f64>,
    x: &[f64],
) -> bool {
    if !has_avx2_fma() {
        return false;
    }
    if let Some((a_data, lda)) = a_sym.try_strided_col_major() {
        // SAFETY: AVX2+FMA checked above. The panel has at most x.len()
        // columns, each with x.len() rows. Its validated slice permits
        // unaligned loads and y is an exclusive slice of that same height.
        unsafe { symv_lower_col_avx2_fma(beta, y, alpha, a_data, lda, x, a_sym.ncols()) };
        return true;
    }
    if let Some((a_data, lda)) = a_sym.try_strided_row_major() {
        // SAFETY: AVX2+FMA checked above. Safe slices enforce bounds, alignment and aliasing.
        unsafe { symv_lower_row_avx2_fma(beta, y, alpha, a_data, lda, x) };
        return true;
    }
    false
}

/// Dispatch entry for `ger` when AVX2+FMA is available at runtime, returning `true` if `a` had
/// unit-strided columns or rows.
#[inline]
pub(crate) fn try_ger_avx2(alpha: f64, x: &[f64], y: &[f64], a: &mut MatMut<'_, f64>) -> bool {
    if !has_avx2_fma() {
        return false;
    }
    // SAFETY: AVX2+FMA checked above. Safe slices enforce bounds, alignment and aliasing.
    unsafe { ger_avx2_fma(alpha, x, y, a) }
}

#[cfg(test)]
mod tests {
    use linearspan_core::{Mat, MatMut};

    use super::{
        axpy_avx2, dot_avx2, has_avx2_fma, scal_avx2, try_checked_gemv, try_gemv_avx2,
        try_ger_avx2, try_symv_lower_avx2,
    };
    use crate::simd::{axpy_scalar_4way, dot_scalar_4way, scal_scalar_4way};

    #[test]
    fn symv_four_columns_preserve_each_dot_tree_on_strided_lower_triangles() {
        if !has_avx2_fma() {
            return;
        }
        let sizes: &[usize] = if cfg!(miri) {
            &[65]
        } else {
            &[63, 64, 65, 66, 67, 96, 129, 259]
        };
        for &n in sizes {
            let values = Mat::from_fn(n + 3, n, |r, c| {
                if r <= c {
                    f64::NAN
                } else {
                    ((r * 83 + c * 57) % 113) as f64 / 53.0 - 1.0
                }
            });
            let a = values.as_ref().subrows(1, n).unwrap();
            let mut x: Vec<f64> = (0..n)
                .map(|i| ((i * 37 + 17) % 101) as f64 / 47.0 - 0.125)
                .collect();
            x[n - 4] = -0.0;
            x[n - 3] = f64::from_bits(1);
            x[n - 2] = 0.0;
            if n > 80 {
                x[6] = -0.0;
                x[10] = 0.0;
            }
            for special in [
                0.75,
                f64::MAX / 256.0,
                f64::NEG_INFINITY,
                f64::INFINITY,
                f64::NAN,
            ] {
                x[n - 1] = special;
                let alpha = 0.875;
                let mut expected = vec![-0.125; n];
                let mut actual = expected.clone();
                for j in 0..n {
                    let col = a.col(j).unwrap().try_as_col_major_slice().unwrap();
                    let coeff = alpha * x[j];
                    expected[j] = coeff.mul_add(col[j], expected[j]);
                    if j + 1 < n {
                        if coeff != 0.0 {
                            axpy_scalar_4way(coeff, &col[j + 1..], &mut expected[j + 1..]);
                        }
                        expected[j] =
                            alpha.mul_add(dot_scalar_4way(&col[j + 1..], &x[j + 1..]), expected[j]);
                    }
                }
                assert!(try_symv_lower_avx2(1.0, &mut actual, alpha, a, &x));
                for (i, (&got, &want)) in actual.iter().zip(&expected).enumerate() {
                    assert!(
                        got.to_bits() == want.to_bits() || (got.is_nan() && want.is_nan()),
                        "n={n} i={i} got={got:?}, want={want:?}"
                    );
                }
                if cfg!(miri) {
                    break;
                }
            }
        }
    }

    #[test]
    fn finite_scan_covers_unaligned_tails_padding_and_all_exponent_bits() {
        if !super::has_avx2_fma() {
            return;
        }
        for len in [1, 3, 15, 16, 17, 31, 32, 33, 63, 64, 65] {
            let mut data = vec![f64::NAN; len + 2];
            data[1..=len].fill(f64::MAX);
            for (i, value) in [-0.0, 0.0, f64::from_bits(1), -f64::MAX]
                .into_iter()
                .enumerate()
                .take(len)
            {
                data[1 + i] = value;
            }
            for bad in [
                f64::INFINITY,
                f64::NEG_INFINITY,
                f64::from_bits(0x7ff0_0000_0000_0001),
                f64::NAN,
            ] {
                for index in [0, len / 2, len - 1] {
                    data[1 + index] = bad;
                    let view =
                        linearspan_core::MatRef::from_col_major_slice(&data[1..=len], len, 1)
                            .unwrap();
                    assert!(!super::scan_fast_path::<false>(view, false));
                    data[1 + index] = -f64::MAX;
                }
            }
            let view =
                linearspan_core::MatRef::from_col_major_slice(&data[1..=len], len, 1).unwrap();
            assert!(super::scan_fast_path::<false>(view, false));
        }
        for row_major in [false, true] {
            let n = 23;
            let mut a = linearspan_core::Mat::from_fn(n + 2, n, |_, _| f64::NAN);
            if row_major {
                a = a.to_row_major();
            }
            for j in 0..n {
                for i in j..n {
                    a[(i + 1, j)] = f64::from_bits(1);
                }
            }
            let view = a.as_ref().subrows(1, n).unwrap();
            assert!(super::scan_fast_path::<false>(view, true));
            assert!(!super::scan_fast_path::<false>(view, false));
            a[(n, n - 1)] = f64::NEG_INFINITY;
            assert!(!super::scan_fast_path::<false>(
                a.as_ref().subrows(1, n).unwrap(),
                true
            ));
        }
    }

    #[test]
    fn dot_axpy_and_scal_avx2_match_scalar_oracles_across_tails_and_ieee_specials() {
        if !has_avx2_fma() {
            return;
        }
        let max_len = if cfg!(miri) { 35 } else { 97 };
        let mut raw_a = vec![0.0_f64; max_len + 8];
        let mut raw_b = vec![0.0_f64; max_len + 8];
        for (i, slot) in raw_a.iter_mut().enumerate() {
            *slot = ((i * 17 + 3) % 41) as f64 * 0.125 - 2.375;
        }
        for (i, slot) in raw_b.iter_mut().enumerate() {
            *slot = ((i * 13 + 7) % 37) as f64 * 0.0625 - 1.125;
        }

        for off_a in [0_usize, 1, 3] {
            for off_b in [0_usize, 2] {
                for len in 0..=max_len {
                    let a = &raw_a[off_a..off_a + len];
                    let b = &raw_b[off_b..off_b + len];
                    let got_dot = dot_avx2(a, b);
                    let want_dot = dot_scalar_4way(a, b);
                    assert_eq!(got_dot.to_bits(), want_dot.to_bits(), "dot len={len}");

                    let mut y_avx = b.to_vec();
                    let mut y_ref = b.to_vec();
                    axpy_avx2(-1.75, a, &mut y_avx);
                    axpy_scalar_4way(-1.75, a, &mut y_ref);
                    for i in 0..len {
                        assert_eq!(y_avx[i].to_bits(), y_ref[i].to_bits());
                    }

                    scal_avx2(2.25, &mut y_avx);
                    scal_scalar_4way(2.25, &mut y_ref);
                    for i in 0..len {
                        assert_eq!(y_avx[i].to_bits(), y_ref[i].to_bits());
                    }
                }
            }
        }

        // Subnormals, ±0.0, ±Inf, NaN bitwise parity.
        let sub = f64::from_bits(3);
        let mut y1 = [-0.0, sub, f64::INFINITY, f64::NEG_INFINITY, f64::NAN, 1.5];
        let mut y2 = y1;
        let x_sp = [0.0, 2.0, 1.0, 1.0, 2.0, sub];
        axpy_avx2(-3.0, &x_sp, &mut y1);
        axpy_scalar_4way(-3.0, &x_sp, &mut y2);
        for (a, b) in y1.iter().zip(y2.iter()) {
            if b.is_nan() {
                assert!(a.is_nan());
            } else {
                assert_eq!(a.to_bits(), b.to_bits());
            }
        }
        assert_eq!(
            dot_avx2(&[sub; 19], &[2.0; 19]).to_bits(),
            dot_scalar_4way(&[sub; 19], &[2.0; 19]).to_bits()
        );
    }

    #[test]
    fn gemv_rows_keep_order_across_alignment_page_stride_and_tail_boundaries() {
        if !has_avx2_fma() {
            return;
        }
        let shapes: &[(usize, usize, usize)] = if cfg!(miri) {
            &[(12, 259, 260)]
        } else {
            &[
                (7, 255, 256),
                (8, 255, 256),
                (11, 256, 260),
                (12, 257, 260),
                (13, 258, 260),
                (23, 259, 260),
                (25, 260, 264),
                (31, 263, 269),
                (17, 511, 512),
                (19, 512, 512),
                (23, 517, 517),
                (24, 519, 520),
            ]
        };
        for &(m, n, ld) in shapes {
            let len = (m - 1) * ld + n;
            let mut x: Vec<_> = (0..n).map(|i| (i % 73) as f64 / 31.0 - 1.0).collect();
            x[..16].fill(1.0);
            x[5] = 1.0 - f64::EPSILON;
            let mut buf = vec![f64::NAN; len + 3];
            for offset in 0..4 {
                buf.fill(f64::NAN);
                let data = &mut buf[offset..offset + len];
                for r in 0..m {
                    let row = &mut data[r * ld..r * ld + n];
                    for (c, v) in row.iter_mut().enumerate() {
                        *v = ((r * 17 + c * 29) % 97) as f64 / 37.0 - 1.0;
                    }
                    match r % 12 {
                        0 => {
                            row.fill(0.0);
                            row[0] = 1e16;
                            row[8] = -1e16;
                            row[12] = 1.0;
                        }
                        1 => {
                            row.fill(0.0);
                            row[1] = -1.0;
                            row[5] = 1.0 + f64::EPSILON;
                        }
                        2 => {
                            row.fill(-0.0);
                            row[0] = f64::from_bits(1);
                        }
                        3 => row[n - 1] = 1e200,
                        4 => row[n - 2] = 1e-200,
                        5 => row[0] = f64::INFINITY,
                        6 => row[n - 3] = f64::NEG_INFINITY,
                        7 => row[n - 4] = f64::NAN,
                        8 => row.fill(-0.0),
                        _ => {}
                    }
                }
                let view = linearspan_core::MatRef::from_strided_slice(data, m, n, ld, 1).unwrap();
                for beta in [-0.0, 1.0, -0.625] {
                    let alpha = -0.875;
                    let old = if beta == 0.0 { f64::NAN } else { 0.75 };
                    let mut actual = vec![old; m];
                    assert!(try_gemv_avx2(beta, &mut actual, alpha, view, &x));
                    for (r, &got) in actual.iter().enumerate() {
                        let dot = dot_scalar_4way(&data[r * ld..r * ld + n], &x);
                        let want = if beta == 0.0 {
                            alpha * dot
                        } else {
                            alpha.mul_add(dot, beta * old)
                        };
                        assert!(
                            got.to_bits() == want.to_bits() || (got.is_nan() && want.is_nan()),
                            "m={m} n={n} ld={ld} r={r} offset={offset} beta={beta}"
                        );
                    }
                    if cfg!(miri) {
                        break;
                    }
                }
            }
        }
    }

    #[test]
    fn gemv_symv_and_ger_avx2_match_scalar_mul_add_across_layouts_strides_and_tails() {
        if !has_avx2_fma() {
            return;
        }
        let shapes: &[(usize, usize)] = if cfg!(miri) {
            &[(1, 1), (5, 7), (11, 9), (19, 14)]
        } else {
            &[(1, 1), (3, 5), (7, 11), (19, 23), (37, 29)]
        };

        for &(m, n) in shapes {
            let a_pad = Mat::from_fn(m + 3, n + 2, |i, j| ((i * 7 + j * 5) as f64) * 0.125 - 1.75);
            let a_cm = a_pad.as_ref().submatrix(1, 1, m, n).unwrap();
            let a_rm_pad = a_pad.to_row_major();
            let a_rm = a_rm_pad.as_ref().submatrix(1, 1, m, n).unwrap();

            let mut x: Vec<f64> = (0..n).map(|j| (j as f64) * 0.25 - 1.125).collect();
            if n > 2 {
                x[1] = 0.0;
            }
            let y_init: Vec<f64> = (0..m).map(|i| (i as f64) * 0.5 - 2.0).collect();

            let mut y_oracle = y_init.clone();
            for i in 0..m {
                let mut s = 0.0_f64;
                for j in 0..n {
                    s = a_cm[(i, j)].mul_add(x[j], s);
                }
                y_oracle[i] = (-1.5_f64).mul_add(s, 0.75 * y_oracle[i]);
            }

            for av in [a_cm, a_rm] {
                let mut y_got = y_init.clone();
                assert!(try_gemv_avx2(0.75, &mut y_got, -1.5, av, &x));
                for i in 0..m {
                    assert!(
                        (y_got[i] - y_oracle[i]).abs() <= 1e-12 * y_oracle[i].abs().max(1.0),
                        "gemv ({m}x{n}) row {i}: got={} want={}",
                        y_got[i],
                        y_oracle[i]
                    );
                }

                // beta == 0.0 overwrites NaN safely.
                let mut y_nan = vec![f64::NAN; m];
                assert!(try_gemv_avx2(0.0, &mut y_nan, 1.0, av, &x));
                assert!(y_nan.iter().all(|v| v.is_finite()));
            }

            // GER on strided col-major and strided row-major views (0-ULP vs scalar mul_add).
            let gx: Vec<f64> = (0..m).map(|i| (i as f64) * 0.375 - 0.875).collect();
            let gy = x.clone();
            let mut cm_work = a_pad.clone();
            let mut rm_work = a_rm_pad.clone();
            {
                let mut sub_cm = cm_work.as_mut().submatrix_mut(1, 1, m, n).unwrap();
                assert!(try_ger_avx2(-0.625, &gx, &gy, &mut sub_cm));
                let mut sub_rm = rm_work.as_mut().submatrix_mut(1, 1, m, n).unwrap();
                assert!(try_ger_avx2(-0.625, &gx, &gy, &mut sub_rm));
            }
            for i in 0..m {
                for j in 0..n {
                    let want_cm = (-0.625 * gy[j]).mul_add(gx[i], a_pad[(i + 1, j + 1)]);
                    let want_rm = (-0.625 * gx[i]).mul_add(gy[j], a_pad[(i + 1, j + 1)]);
                    assert_eq!(cm_work[(i + 1, j + 1)].to_bits(), want_cm.to_bits());
                    assert_eq!(rm_work[(i + 1, j + 1)].to_bits(), want_rm.to_bits());
                }
            }
        }

        // SYMV lower-triangle-only (strict upper poisoned with NaN!) across odd/even sizes.
        let sym_sizes: &[usize] = if cfg!(miri) {
            &[1, 4, 7, 13, 18]
        } else {
            &[1, 3, 4, 9, 17, 35]
        };
        for &n in sym_sizes {
            let sym_pad = Mat::from_fn(n + 2, n + 2, |i, j| {
                if i < j {
                    f64::NAN
                } else {
                    ((i * 11 + j * 3) as f64) * 0.0625 - 1.25
                }
            });
            let sym_rm_pad = sym_pad.to_row_major();
            let sym_cm = sym_pad.as_ref().submatrix(1, 1, n, n).unwrap();
            let sym_rm = sym_rm_pad.as_ref().submatrix(1, 1, n, n).unwrap();

            let mut sx: Vec<f64> = (0..n).map(|i| (i as f64) * 0.25 - 0.75).collect();
            if n > 3 {
                sx[2] = 0.0;
            }
            let sy_init: Vec<f64> = (0..n).map(|i| (i as f64) * -0.125 + 0.5).collect();

            let mut sy_ref = sy_init.clone();
            for r in 0..n {
                let mut s = 0.0_f64;
                for c in 0..n {
                    let a_rc = if r >= c {
                        sym_cm[(r, c)]
                    } else {
                        sym_cm[(c, r)]
                    };
                    s = a_rc.mul_add(sx[c], s);
                }
                sy_ref[r] = 1.25_f64.mul_add(s, -0.5 * sy_ref[r]);
            }

            for sv in [sym_cm, sym_rm] {
                let mut sy_got = sy_init.clone();
                assert!(try_symv_lower_avx2(-0.5, &mut sy_got, 1.25, sv, &sx));
                for r in 0..n {
                    assert!(
                        (sy_got[r] - sy_ref[r]).abs() <= 1e-12 * sy_ref[r].abs().max(1.0),
                        "symv n={n} r={r}: got={} want={}",
                        sy_got[r],
                        sy_ref[r]
                    );
                }
            }

            // Non-unit-stride view cleanly declines fast path (`returns false`) without UB.
            let mut strided_buf = vec![1.0_f64; 4 * n * n.max(1)];
            if n >= 2 {
                let mut non_unit =
                    MatMut::from_strided_slice_mut(&mut strided_buf, n, n, 2, 2 * n).unwrap();
                assert!(!try_ger_avx2(1.0, &sx, &sx, &mut non_unit));
                assert!(!try_gemv_avx2(
                    0.0,
                    &mut sy_ref,
                    1.0,
                    non_unit.as_ref(),
                    &sx
                ));
                assert!(!try_symv_lower_avx2(
                    0.0,
                    &mut sy_ref,
                    1.0,
                    non_unit.as_ref(),
                    &sx
                ));
            }
        }
    }

    #[test]
    fn try_checked_gemv_row_and_col_staging_and_fail_closed() {
        if !has_avx2_fma() {
            return;
        }
        let poison = f64::from_bits(0x7ff8_0000_0000_00cd);
        let shapes: &[(usize, usize)] = if cfg!(miri) {
            &[(3, 5), (9, 12)]
        } else {
            &[(1, 4), (3, 5), (7, 12), (9, 13), (15, 252)]
        };
        for &(m, n) in shapes {
            let mut a_cm = Mat::from_fn(m + 2, n + 1, |i, j| {
                if (i + j) % 11 == 0 {
                    0.0
                } else {
                    ((i * 13 + j * 7 + 1) % 53) as f64 * 0.125 - 1.5
                }
            });
            let mut a_rm = a_cm.to_row_major();
            let x: Vec<f64> = (0..n).map(|j| (j as f64) * 0.25 + 0.5).collect();

            for beta in [0.0, 1.0, -0.75] {
                let y_init: Vec<f64> = (0..m)
                    .map(|i| {
                        if beta == 0.0 {
                            poison
                        } else {
                            (i as f64) * 0.5 - 1.0
                        }
                    })
                    .collect();

                for is_row in [true, false] {
                    let view = if is_row {
                        a_rm.as_ref().submatrix(1, 0, m, n).unwrap()
                    } else {
                        a_cm.as_ref().submatrix(1, 0, m, n).unwrap()
                    };
                    let mut got = y_init.clone();
                    let mut want = y_init.clone();
                    assert!(try_checked_gemv(beta, &mut got, -1.25, view, &x));
                    assert!(try_gemv_avx2(beta, &mut want, -1.25, view, &x));
                    for i in 0..m {
                        assert_eq!(
                            got[i].to_bits(),
                            want[i].to_bits(),
                            "m={m} n={n} is_row={is_row} beta={beta} i={i}"
                        );
                    }

                    // Active non-finite entry in matrix leaves `y` untouched bitwise.
                    let saved = if is_row {
                        let old = a_rm[(m, n - 1)];
                        a_rm[(m, n - 1)] = poison;
                        old
                    } else {
                        let old = a_cm[(m, n - 1)];
                        a_cm[(m, n - 1)] = poison;
                        old
                    };
                    let bad_view = if is_row {
                        a_rm.as_ref().submatrix(1, 0, m, n).unwrap()
                    } else {
                        a_cm.as_ref().submatrix(1, 0, m, n).unwrap()
                    };
                    let mut untouched = y_init.clone();
                    assert!(!try_checked_gemv(beta, &mut untouched, -1.25, bad_view, &x));
                    for i in 0..m {
                        assert_eq!(untouched[i].to_bits(), y_init[i].to_bits());
                    }
                    if is_row {
                        a_rm[(m, n - 1)] = saved;
                    } else {
                        a_cm[(m, n - 1)] = saved;
                    }
                }
            }
        }
    }

    #[test]
    fn gemv_col_small_m_register_resident_matches_scalar_zero_ulp() {
        if !has_avx2_fma() {
            return;
        }
        let ms: &[usize] = if cfg!(miri) {
            &[1, 3, 4, 15, 16, 17]
        } else {
            &[1, 2, 3, 4, 7, 8, 12, 15, 16, 17, 20, 31, 32, 33, 63, 64, 65]
        };
        let n = if cfg!(miri) { 19 } else { 131 };
        let mut x: Vec<f64> = (0..n)
            .map(|j| ((j * 11 + 3) % 41) as f64 * 0.125 - 2.0)
            .collect();
        x[0] = 0.0;
        x[n / 2] = -0.0;
        for &m in ms {
            for pad in [0_usize, 3] {
                let lda = m + pad;
                let a = Mat::from_fn(lda, n, |i, j| {
                    if i >= m {
                        f64::NAN
                    } else {
                        ((i * 17 + j * 13 + 5) % 53) as f64 * 0.0625 - 1.5
                    }
                });
                let view = a.as_ref().subrows(0, m).unwrap();
                for beta in [0.0, 1.0, -0.75] {
                    let y0: Vec<f64> = (0..m)
                        .map(|i| {
                            if beta == 0.0 {
                                f64::NAN
                            } else {
                                (i as f64) * 0.25 - 1.0
                            }
                        })
                        .collect();
                    let mut got = y0.clone();
                    assert!(try_gemv_avx2(beta, &mut got, -1.375, view, &x));
                    for i in 0..m {
                        let mut want = if beta == 0.0 { 0.0 } else { beta * y0[i] };
                        for j in 0..n {
                            let axj = -1.375 * x[j];
                            if axj != 0.0 {
                                want = axj.mul_add(view[(i, j)], want);
                            }
                        }
                        assert_eq!(
                            got[i].to_bits(),
                            want.to_bits(),
                            "m={m} lda={lda} beta={beta} i={i}"
                        );
                    }
                }
            }
        }
    }
}
