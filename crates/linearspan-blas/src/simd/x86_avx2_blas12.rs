//! Quarantined `x86_64` AVX2+FMA Level-1 (`dot`, `axpy`, `scal`), register-blocked Level-2
//! (`gemv` col/row, single-pass 4-column `symv`, 4-way `ger`), and zero-pack direct small-matrix
//! (`<= 32 x 32`) `gemm` / `syrk` microkernels.
//!
//! Every kernel pairs with a 100% pure-safe `f64::mul_add` scalar reference implementation in
//! [`crate::simd`], [`crate::blas1`], [`crate::blas2`], and [`crate::blas3`], and is verified
//! differentially across tail lengths, unaligned offsets, strided views, and IEEE-754 special
//! values under Miri AVX2.

#![allow(
    unsafe_code,
    reason = "Quarantined x86_64 AVX2+FMA Level-1/2 and direct small-matrix microkernels audited against scalar mul_add oracles and Miri AVX2 strict provenance."
)]

use std::arch::x86_64::{
    __m128d, __m256d, _mm_add_pd, _mm_add_sd, _mm_cvtsd_f64, _mm_fmadd_pd, _mm_loadu_pd,
    _mm_mul_pd, _mm_set1_pd, _mm_setzero_pd, _mm_storeu_pd, _mm_unpackhi_pd, _mm256_add_pd,
    _mm256_castpd256_pd128, _mm256_extractf128_pd, _mm256_fmadd_pd, _mm256_hadd_pd,
    _mm256_loadu_pd, _mm256_mul_pd, _mm256_permute2f128_pd, _mm256_set1_pd, _mm256_setzero_pd,
    _mm256_storeu_pd,
};

use linearspan_core::{MatMut, MatRef};

use super::x86_avx2::has_avx2_fma;

/// Unaligned 256-bit load of `4` contiguous `f64` values from a safe fixed-size reference.
#[inline]
#[target_feature(enable = "avx2,fma")]
fn loadu_pd4(src: &[f64; 4]) -> __m256d {
    let ptr = src.as_ptr();
    // SAFETY: `src` is a live shared reference to `[f64; 4]` (32 initialized bytes), so `ptr`
    // is non-null, carries valid provenance for 32 bytes, and `_mm256_loadu_pd` imposes no
    // 32-byte alignment requirement; `avx2` is enabled by `#[target_feature]`.
    unsafe { _mm256_loadu_pd(ptr) }
}

/// Unaligned 256-bit store of `4` contiguous `f64` values into an exclusive fixed-size reference.
#[inline]
#[target_feature(enable = "avx2,fma")]
fn storeu_pd4(dst: &mut [f64; 4], vals: __m256d) {
    let ptr = dst.as_mut_ptr();
    // SAFETY: `dst` is an exclusive mutable reference to `[f64; 4]` (32 writable bytes), so
    // `ptr` is non-null, unaliased, carries valid mutable provenance for 32 bytes, and
    // `_mm256_storeu_pd` imposes no 32-byte alignment requirement; `avx2` is enabled.
    unsafe { _mm256_storeu_pd(ptr, vals) }
}

/// Unaligned 128-bit load of `2` contiguous `f64` values from a safe fixed-size reference.
#[inline]
#[target_feature(enable = "avx2,fma")]
fn loadu_pd2(src: &[f64; 2]) -> __m128d {
    let ptr = src.as_ptr();
    // SAFETY: `src` is a live shared reference to `[f64; 2]` (16 initialized bytes), so `ptr`
    // is non-null, carries valid provenance for 16 bytes, and `_mm_loadu_pd` imposes no 16-byte
    // alignment requirement; SSE2/AVX2 are enabled by `#[target_feature]`.
    unsafe { _mm_loadu_pd(ptr) }
}

/// Unaligned 128-bit store of `2` contiguous `f64` values into an exclusive fixed-size reference.
#[inline]
#[target_feature(enable = "avx2,fma")]
fn storeu_pd2(dst: &mut [f64; 2], vals: __m128d) {
    let ptr = dst.as_mut_ptr();
    // SAFETY: `dst` is an exclusive mutable reference to `[f64; 2]` (16 writable bytes), so
    // `ptr` is non-null, unaliased, carries valid mutable provenance for 16 bytes, and
    // `_mm_storeu_pd` imposes no 16-byte alignment requirement; SSE2/AVX2 are enabled.
    unsafe { _mm_storeu_pd(ptr, vals) }
}

/// Pairwise horizontal sum of a single 4-lane `__m256d` vector `((v[0] + v[2]) + (v[1] + v[3]))`.
#[inline]
#[target_feature(enable = "avx2,fma")]
fn hsum_pd(v: __m256d) -> f64 {
    let lo128 = _mm256_castpd256_pd128(v);
    let hi128 = _mm256_extractf128_pd::<1>(v);
    let sum128 = _mm_add_pd(lo128, hi128);
    let shuf = _mm_unpackhi_pd(sum128, sum128);
    _mm_cvtsd_f64(_mm_add_sd(sum128, shuf))
}

/// Simultaneous pairwise horizontal sum of `4` `__m256d` vectors into `[sum(v0), sum(v1), sum(v2), sum(v3)]`.
#[inline]
#[target_feature(enable = "avx2,fma")]
fn hsum4_pd(v0: __m256d, v1: __m256d, v2: __m256d, v3: __m256d) -> [f64; 4] {
    let t0 = _mm256_hadd_pd(v0, v1);
    let t1 = _mm256_hadd_pd(v2, v3);
    let lo = _mm256_permute2f128_pd::<0x20>(t0, t1);
    let hi = _mm256_permute2f128_pd::<0x31>(t0, t1);
    let sum4 = _mm256_add_pd(lo, hi);
    let mut out = [0.0_f64; 4];
    storeu_pd4(&mut out, sum4);
    out
}

/// 4-YMM unrolled (`16` `f64` per iteration) AVX2+FMA inner product.
///
/// Caller must ensure `a.len() == b.len()`.
#[target_feature(enable = "avx2,fma")]
fn dot_avx2_fma(a: &[f64], b: &[f64]) -> f64 {
    let (quads_a, tail_a) = a.as_chunks::<16>();
    let (quads_b, tail_b) = b.as_chunks::<16>();

    let mut acc0 = _mm256_setzero_pd();
    let mut acc1 = _mm256_setzero_pd();
    let mut acc2 = _mm256_setzero_pd();
    let mut acc3 = _mm256_setzero_pd();

    for (qa, qb) in quads_a.iter().zip(quads_b.iter()) {
        let (ca, _) = qa.as_chunks::<4>();
        let (cb, _) = qb.as_chunks::<4>();
        acc0 = _mm256_fmadd_pd(loadu_pd4(&ca[0]), loadu_pd4(&cb[0]), acc0);
        acc1 = _mm256_fmadd_pd(loadu_pd4(&ca[1]), loadu_pd4(&cb[1]), acc1);
        acc2 = _mm256_fmadd_pd(loadu_pd4(&ca[2]), loadu_pd4(&cb[2]), acc2);
        acc3 = _mm256_fmadd_pd(loadu_pd4(&ca[3]), loadu_pd4(&cb[3]), acc3);
    }

    let (vecs_a, rem_a) = tail_a.as_chunks::<4>();
    let (vecs_b, rem_b) = tail_b.as_chunks::<4>();
    for (va, vb) in vecs_a.iter().zip(vecs_b.iter()) {
        acc0 = _mm256_fmadd_pd(loadu_pd4(va), loadu_pd4(vb), acc0);
    }

    let sum01 = _mm256_add_pd(acc0, acc1);
    let sum23 = _mm256_add_pd(acc2, acc3);
    let total = hsum_pd(_mm256_add_pd(sum01, sum23));

    let mut rem = 0.0_f64;
    for (&xv, &yv) in rem_a.iter().zip(rem_b.iter()) {
        rem = xv.mul_add(yv, rem);
    }
    total + rem
}

/// 4-YMM unrolled (`16` `f64` per iteration) AVX2+FMA `y <- alpha * x + y` (`0`-ULP parity with
/// `f64::mul_add`).
///
/// Caller must ensure `x.len() == y.len()`.
#[target_feature(enable = "avx2,fma")]
fn axpy_avx2_fma(alpha: f64, x: &[f64], y: &mut [f64]) {
    if alpha == 0.0 {
        return;
    }
    let alpha_v = _mm256_set1_pd(alpha);
    let (quads_x, tail_x) = x.as_chunks::<16>();
    let (quads_y, tail_y) = y.as_chunks_mut::<16>();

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

/// 4-YMM unrolled (`16` `f64` per iteration) AVX2 `x <- alpha * x` (`0`-ULP parity with scalar).
#[target_feature(enable = "avx2,fma")]
fn scal_avx2_fma(alpha: f64, x: &mut [f64]) {
    if alpha == 1.0 {
        return;
    }
    let alpha_v = _mm256_set1_pd(alpha);
    let (quads, tail) = x.as_chunks_mut::<16>();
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

/// 4-column fused AVX2+FMA `y <- y + ax0 * c0 + ax1 * c1 + ax2 * c2 + ax3 * c3` reducing `y`
/// load/store bandwidth by 4x.
#[inline]
#[target_feature(enable = "avx2,fma")]
#[allow(
    clippy::too_many_arguments,
    reason = "Internal 4-column fused AXPY primitive passes 4 column slices and scalars directly."
)]
fn axpy4_cols_avx2_fma(
    y: &mut [f64],
    c0: &[f64],
    c1: &[f64],
    c2: &[f64],
    c3: &[f64],
    ax0: f64,
    ax1: f64,
    ax2: f64,
    ax3: f64,
) {
    let v_ax0 = _mm256_set1_pd(ax0);
    let v_ax1 = _mm256_set1_pd(ax1);
    let v_ax2 = _mm256_set1_pd(ax2);
    let v_ax3 = _mm256_set1_pd(ax3);

    let (y8, y_tail) = y.as_chunks_mut::<8>();
    let (c0_8, c0_t) = c0.as_chunks::<8>();
    let (c1_8, c1_t) = c1.as_chunks::<8>();
    let (c2_8, c2_t) = c2.as_chunks::<8>();
    let (c3_8, c3_t) = c3.as_chunks::<8>();

    for ((((yb, b0), b1), b2), b3) in y8
        .iter_mut()
        .zip(c0_8.iter())
        .zip(c1_8.iter())
        .zip(c2_8.iter())
        .zip(c3_8.iter())
    {
        let (yc, _) = yb.as_chunks_mut::<4>();
        let (a0, _) = b0.as_chunks::<4>();
        let (a1, _) = b1.as_chunks::<4>();
        let (a2, _) = b2.as_chunks::<4>();
        let (a3, _) = b3.as_chunks::<4>();

        let mut yv0 = loadu_pd4(&yc[0]);
        let mut yv1 = loadu_pd4(&yc[1]);
        yv0 = _mm256_fmadd_pd(v_ax0, loadu_pd4(&a0[0]), yv0);
        yv1 = _mm256_fmadd_pd(v_ax0, loadu_pd4(&a0[1]), yv1);
        yv0 = _mm256_fmadd_pd(v_ax1, loadu_pd4(&a1[0]), yv0);
        yv1 = _mm256_fmadd_pd(v_ax1, loadu_pd4(&a1[1]), yv1);
        yv0 = _mm256_fmadd_pd(v_ax2, loadu_pd4(&a2[0]), yv0);
        yv1 = _mm256_fmadd_pd(v_ax2, loadu_pd4(&a2[1]), yv1);
        yv0 = _mm256_fmadd_pd(v_ax3, loadu_pd4(&a3[0]), yv0);
        yv1 = _mm256_fmadd_pd(v_ax3, loadu_pd4(&a3[1]), yv1);
        storeu_pd4(&mut yc[0], yv0);
        storeu_pd4(&mut yc[1], yv1);
    }

    let (y4, y_rem) = y_tail.as_chunks_mut::<4>();
    let (c0_4, c0_r) = c0_t.as_chunks::<4>();
    let (c1_4, c1_r) = c1_t.as_chunks::<4>();
    let (c2_4, c2_r) = c2_t.as_chunks::<4>();
    let (c3_4, c3_r) = c3_t.as_chunks::<4>();

    for ((((yv_dst, v0), v1), v2), v3) in y4
        .iter_mut()
        .zip(c0_4.iter())
        .zip(c1_4.iter())
        .zip(c2_4.iter())
        .zip(c3_4.iter())
    {
        let mut yv = loadu_pd4(yv_dst);
        yv = _mm256_fmadd_pd(v_ax0, loadu_pd4(v0), yv);
        yv = _mm256_fmadd_pd(v_ax1, loadu_pd4(v1), yv);
        yv = _mm256_fmadd_pd(v_ax2, loadu_pd4(v2), yv);
        yv = _mm256_fmadd_pd(v_ax3, loadu_pd4(v3), yv);
        storeu_pd4(yv_dst, yv);
    }

    for (i, yv) in y_rem.iter_mut().enumerate() {
        let mut acc = *yv;
        acc = ax0.mul_add(c0_r[i], acc);
        acc = ax1.mul_add(c1_r[i], acc);
        acc = ax2.mul_add(c2_r[i], acc);
        acc = ax3.mul_add(c3_r[i], acc);
        *yv = acc;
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
    if beta == 0.0 {
        y.fill(0.0);
    } else if beta != 1.0 {
        scal_avx2_fma(beta, y);
    }
    if alpha == 0.0 || x.is_empty() || m == 0 {
        return;
    }

    let n = x.len();
    let mut j = 0_usize;
    while j + 4 <= n {
        let ax0 = alpha * x[j];
        let ax1 = alpha * x[j + 1];
        let ax2 = alpha * x[j + 2];
        let ax3 = alpha * x[j + 3];
        let c0 = &a_data[j * lda..j * lda + m];
        let c1 = &a_data[(j + 1) * lda..(j + 1) * lda + m];
        let c2 = &a_data[(j + 2) * lda..(j + 2) * lda + m];
        let c3 = &a_data[(j + 3) * lda..(j + 3) * lda + m];

        if ax0 != 0.0 && ax1 != 0.0 && ax2 != 0.0 && ax3 != 0.0 {
            axpy4_cols_avx2_fma(y, c0, c1, c2, c3, ax0, ax1, ax2, ax3);
        } else {
            if ax0 != 0.0 {
                axpy_avx2_fma(ax0, c0, y);
            }
            if ax1 != 0.0 {
                axpy_avx2_fma(ax1, c1, y);
            }
            if ax2 != 0.0 {
                axpy_avx2_fma(ax2, c2, y);
            }
            if ax3 != 0.0 {
                axpy_avx2_fma(ax3, c3, y);
            }
        }
        j += 4;
    }

    while j < n {
        let axj = alpha * x[j];
        if axj != 0.0 {
            axpy_avx2_fma(axj, &a_data[j * lda..j * lda + m], y);
        }
        j += 1;
    }
}

/// Row-major (or transposed column-major) 4-row register-blocked AVX2+FMA
/// `y <- beta * y + alpha * A * x`, reducing `x` memory reads by 4x.
#[target_feature(enable = "avx2,fma")]
fn gemv_row_avx2_fma(
    beta: f64,
    y: &mut [f64],
    alpha: f64,
    a_data: &[f64],
    lda: usize,
    n: usize,
    x: &[f64],
) {
    let m = y.len();
    if m == 0 {
        return;
    }
    if n == 0 || alpha == 0.0 {
        if beta == 0.0 {
            y.fill(0.0);
        } else if beta != 1.0 {
            scal_avx2_fma(beta, y);
        }
        return;
    }

    let commit = |slot: &mut f64, dot_val: f64| {
        *slot = if beta == 0.0 {
            alpha * dot_val
        } else if beta == 1.0 {
            alpha.mul_add(dot_val, *slot)
        } else {
            alpha.mul_add(dot_val, beta * *slot)
        };
    };

    let (x8, x_tail) = x.as_chunks::<8>();
    let (x4, x_rem) = x_tail.as_chunks::<4>();

    let mut i = 0_usize;
    while i + 4 <= m {
        let r0 = &a_data[i * lda..i * lda + n];
        let r1 = &a_data[(i + 1) * lda..(i + 1) * lda + n];
        let r2 = &a_data[(i + 2) * lda..(i + 2) * lda + n];
        let r3 = &a_data[(i + 3) * lda..(i + 3) * lda + n];

        let mut acc0 = _mm256_setzero_pd();
        let mut acc1 = _mm256_setzero_pd();
        let mut acc2 = _mm256_setzero_pd();
        let mut acc3 = _mm256_setzero_pd();

        let (r0_8, r0_t) = r0.as_chunks::<8>();
        let (r1_8, r1_t) = r1.as_chunks::<8>();
        let (r2_8, r2_t) = r2.as_chunks::<8>();
        let (r3_8, r3_t) = r3.as_chunks::<8>();

        for ((((xb, b0), b1), b2), b3) in x8
            .iter()
            .zip(r0_8.iter())
            .zip(r1_8.iter())
            .zip(r2_8.iter())
            .zip(r3_8.iter())
        {
            let (xc, _) = xb.as_chunks::<4>();
            let (a0, _) = b0.as_chunks::<4>();
            let (a1, _) = b1.as_chunks::<4>();
            let (a2, _) = b2.as_chunks::<4>();
            let (a3, _) = b3.as_chunks::<4>();

            let xv0 = loadu_pd4(&xc[0]);
            let xv1 = loadu_pd4(&xc[1]);
            acc0 = _mm256_fmadd_pd(loadu_pd4(&a0[0]), xv0, acc0);
            acc1 = _mm256_fmadd_pd(loadu_pd4(&a1[0]), xv0, acc1);
            acc2 = _mm256_fmadd_pd(loadu_pd4(&a2[0]), xv0, acc2);
            acc3 = _mm256_fmadd_pd(loadu_pd4(&a3[0]), xv0, acc3);

            acc0 = _mm256_fmadd_pd(loadu_pd4(&a0[1]), xv1, acc0);
            acc1 = _mm256_fmadd_pd(loadu_pd4(&a1[1]), xv1, acc1);
            acc2 = _mm256_fmadd_pd(loadu_pd4(&a2[1]), xv1, acc2);
            acc3 = _mm256_fmadd_pd(loadu_pd4(&a3[1]), xv1, acc3);
        }

        let (r0_4, r0_r) = r0_t.as_chunks::<4>();
        let (r1_4, r1_r) = r1_t.as_chunks::<4>();
        let (r2_4, r2_r) = r2_t.as_chunks::<4>();
        let (r3_4, r3_r) = r3_t.as_chunks::<4>();

        for ((((xv_s, v0), v1), v2), v3) in x4
            .iter()
            .zip(r0_4.iter())
            .zip(r1_4.iter())
            .zip(r2_4.iter())
            .zip(r3_4.iter())
        {
            let xv = loadu_pd4(xv_s);
            acc0 = _mm256_fmadd_pd(loadu_pd4(v0), xv, acc0);
            acc1 = _mm256_fmadd_pd(loadu_pd4(v1), xv, acc1);
            acc2 = _mm256_fmadd_pd(loadu_pd4(v2), xv, acc2);
            acc3 = _mm256_fmadd_pd(loadu_pd4(v3), xv, acc3);
        }

        let mut sums = hsum4_pd(acc0, acc1, acc2, acc3);
        for (p, &xv) in x_rem.iter().enumerate() {
            sums[0] = r0_r[p].mul_add(xv, sums[0]);
            sums[1] = r1_r[p].mul_add(xv, sums[1]);
            sums[2] = r2_r[p].mul_add(xv, sums[2]);
            sums[3] = r3_r[p].mul_add(xv, sums[3]);
        }

        commit(&mut y[i], sums[0]);
        commit(&mut y[i + 1], sums[1]);
        commit(&mut y[i + 2], sums[2]);
        commit(&mut y[i + 3], sums[3]);
        i += 4;
    }

    while i < m {
        let row = &a_data[i * lda..i * lda + n];
        let s = dot_avx2_fma(row, x);
        commit(&mut y[i], s);
        i += 1;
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
    let mut dot1 = _mm256_setzero_pd();

    let (c8, c_t) = col.as_chunks::<8>();
    let (x8, x_t) = x_tail.as_chunks::<8>();
    let (y8, y_t) = y_tail.as_chunks_mut::<8>();

    for ((cb, xb), yb) in c8.iter().zip(x8.iter()).zip(y8.iter_mut()) {
        let (cc, _) = cb.as_chunks::<4>();
        let (xc, _) = xb.as_chunks::<4>();
        let (yc, _) = yb.as_chunks_mut::<4>();

        let a0 = loadu_pd4(&cc[0]);
        let a1 = loadu_pd4(&cc[1]);
        let r0 = _mm256_fmadd_pd(ax_v, a0, loadu_pd4(&yc[0]));
        let r1 = _mm256_fmadd_pd(ax_v, a1, loadu_pd4(&yc[1]));
        storeu_pd4(&mut yc[0], r0);
        storeu_pd4(&mut yc[1], r1);
        dot0 = _mm256_fmadd_pd(a0, loadu_pd4(&xc[0]), dot0);
        dot1 = _mm256_fmadd_pd(a1, loadu_pd4(&xc[1]), dot1);
    }

    let (c4, c_r) = c_t.as_chunks::<4>();
    let (x4, x_r) = x_t.as_chunks::<4>();
    let (y4, y_r) = y_t.as_chunks_mut::<4>();
    for ((cv, xv), yv) in c4.iter().zip(x4.iter()).zip(y4.iter_mut()) {
        let av = loadu_pd4(cv);
        let r = _mm256_fmadd_pd(ax_v, av, loadu_pd4(yv));
        storeu_pd4(yv, r);
        dot0 = _mm256_fmadd_pd(av, loadu_pd4(xv), dot0);
    }

    let mut sum = hsum_pd(_mm256_add_pd(dot0, dot1));
    for ((&av, &xv), yv) in c_r.iter().zip(x_r.iter()).zip(y_r.iter_mut()) {
        *yv = ax.mul_add(av, *yv);
        sum = av.mul_add(xv, sum);
    }
    sum
}

/// Column-major 4-column single-pass fused AVX2+FMA symmetric lower-triangle `symv`
/// (`y <- beta * y + alpha * A_sym * x`, reading strictly `i >= j`), cutting `A`, `x`, and `y`
/// memory traffic by 3x–4x during `SymEig` Householder tridiagonalization (`dsytrd`).
#[target_feature(enable = "avx2,fma")]
fn symv_lower_col_avx2_fma(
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

    let mut j = 0_usize;
    while j + 4 <= n {
        let c0 = &a_data[j * lda..j * lda + n];
        let c1 = &a_data[(j + 1) * lda..(j + 1) * lda + n];
        let c2 = &a_data[(j + 2) * lda..(j + 2) * lda + n];
        let c3 = &a_data[(j + 3) * lda..(j + 3) * lda + n];

        let ax0 = alpha * x[j];
        let ax1 = alpha * x[j + 1];
        let ax2 = alpha * x[j + 2];
        let ax3 = alpha * x[j + 3];

        // 1. Diagonal 4x4 lower-triangular subblock `j..j+4, j..j+4` (10 entries).
        let cols4 = [c0, c1, c2, c3];
        let axs4 = [ax0, ax1, ax2, ax3];
        for d_col in 0..4 {
            let gc = j + d_col;
            let col_s = cols4[d_col];
            let ax_c = axs4[d_col];
            y[gc] = ax_c.mul_add(col_s[gc], y[gc]);
            let mut sub_dot = 0.0_f64;
            for d_row in (d_col + 1)..4 {
                let gr = j + d_row;
                let a_rc = col_s[gr];
                if ax_c != 0.0 {
                    y[gr] = ax_c.mul_add(a_rc, y[gr]);
                }
                sub_dot = a_rc.mul_add(x[gr], sub_dot);
            }
            y[gc] = alpha.mul_add(sub_dot, y[gc]);
        }

        // 2. Strict tail rows `(j + 4)..n`: single fused sweep reading `A`, `x`, `y` once.
        let tail_start = j + 4;
        if tail_start < n {
            let x_tail = &x[tail_start..n];
            let (y_head, y_tail) = y.split_at_mut(tail_start);
            let t0 = &c0[tail_start..n];
            let t1 = &c1[tail_start..n];
            let t2 = &c2[tail_start..n];
            let t3 = &c3[tail_start..n];

            if ax0 != 0.0 && ax1 != 0.0 && ax2 != 0.0 && ax3 != 0.0 {
                let v_ax0 = _mm256_set1_pd(ax0);
                let v_ax1 = _mm256_set1_pd(ax1);
                let v_ax2 = _mm256_set1_pd(ax2);
                let v_ax3 = _mm256_set1_pd(ax3);

                let mut dot0 = _mm256_setzero_pd();
                let mut dot1 = _mm256_setzero_pd();
                let mut dot2 = _mm256_setzero_pd();
                let mut dot3 = _mm256_setzero_pd();

                let (x4, x_rem) = x_tail.as_chunks::<4>();
                let (y4, y_rem) = y_tail.as_chunks_mut::<4>();
                let (t0_4, t0_r) = t0.as_chunks::<4>();
                let (t1_4, t1_r) = t1.as_chunks::<4>();
                let (t2_4, t2_r) = t2.as_chunks::<4>();
                let (t3_4, t3_r) = t3.as_chunks::<4>();

                for (((((xv_s, yv_s), v0), v1), v2), v3) in x4
                    .iter()
                    .zip(y4.iter_mut())
                    .zip(t0_4.iter())
                    .zip(t1_4.iter())
                    .zip(t2_4.iter())
                    .zip(t3_4.iter())
                {
                    let xv = loadu_pd4(xv_s);
                    let mut yv = loadu_pd4(yv_s);

                    let a0 = loadu_pd4(v0);
                    yv = _mm256_fmadd_pd(v_ax0, a0, yv);
                    dot0 = _mm256_fmadd_pd(a0, xv, dot0);

                    let a1 = loadu_pd4(v1);
                    yv = _mm256_fmadd_pd(v_ax1, a1, yv);
                    dot1 = _mm256_fmadd_pd(a1, xv, dot1);

                    let a2 = loadu_pd4(v2);
                    yv = _mm256_fmadd_pd(v_ax2, a2, yv);
                    dot2 = _mm256_fmadd_pd(a2, xv, dot2);

                    let a3 = loadu_pd4(v3);
                    yv = _mm256_fmadd_pd(v_ax3, a3, yv);
                    dot3 = _mm256_fmadd_pd(a3, xv, dot3);

                    storeu_pd4(yv_s, yv);
                }

                let mut dots = hsum4_pd(dot0, dot1, dot2, dot3);
                for (p, (&xv, yv)) in x_rem.iter().zip(y_rem.iter_mut()).enumerate() {
                    let a0 = t0_r[p];
                    let a1 = t1_r[p];
                    let a2 = t2_r[p];
                    let a3 = t3_r[p];
                    let mut acc = *yv;
                    acc = ax0.mul_add(a0, acc);
                    acc = ax1.mul_add(a1, acc);
                    acc = ax2.mul_add(a2, acc);
                    acc = ax3.mul_add(a3, acc);
                    *yv = acc;
                    dots[0] = a0.mul_add(xv, dots[0]);
                    dots[1] = a1.mul_add(xv, dots[1]);
                    dots[2] = a2.mul_add(xv, dots[2]);
                    dots[3] = a3.mul_add(xv, dots[3]);
                }

                y_head[j] = alpha.mul_add(dots[0], y_head[j]);
                y_head[j + 1] = alpha.mul_add(dots[1], y_head[j + 1]);
                y_head[j + 2] = alpha.mul_add(dots[2], y_head[j + 2]);
                y_head[j + 3] = alpha.mul_add(dots[3], y_head[j + 3]);
            } else {
                let d0 = fused_dot_axpy_1col_avx2_fma(ax0, t0, x_tail, y_tail);
                let d1 = fused_dot_axpy_1col_avx2_fma(ax1, t1, x_tail, y_tail);
                let d2 = fused_dot_axpy_1col_avx2_fma(ax2, t2, x_tail, y_tail);
                let d3 = fused_dot_axpy_1col_avx2_fma(ax3, t3, x_tail, y_tail);
                y_head[j] = alpha.mul_add(d0, y_head[j]);
                y_head[j + 1] = alpha.mul_add(d1, y_head[j + 1]);
                y_head[j + 2] = alpha.mul_add(d2, y_head[j + 2]);
                y_head[j + 3] = alpha.mul_add(d3, y_head[j + 3]);
            }
        }
        j += 4;
    }

    while j < n {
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

/// 4-way fused AVX2+FMA outer-product update `c0..c3 += s0..s3 * vec` reading `vec` once per 4
/// target slices.
#[inline]
#[target_feature(enable = "avx2,fma")]
#[allow(
    clippy::too_many_arguments,
    reason = "Internal 4-way GER primitive updates 4 disjoint slices from one broadcast vector."
)]
fn ger4_slices_avx2_fma(
    vec: &[f64],
    c0: &mut [f64],
    c1: &mut [f64],
    c2: &mut [f64],
    c3: &mut [f64],
    s0: f64,
    s1: f64,
    s2: f64,
    s3: f64,
) {
    let vs0 = _mm256_set1_pd(s0);
    let vs1 = _mm256_set1_pd(s1);
    let vs2 = _mm256_set1_pd(s2);
    let vs3 = _mm256_set1_pd(s3);

    let (v8, v_t) = vec.as_chunks::<8>();
    let (c0_8, c0_t) = c0.as_chunks_mut::<8>();
    let (c1_8, c1_t) = c1.as_chunks_mut::<8>();
    let (c2_8, c2_t) = c2.as_chunks_mut::<8>();
    let (c3_8, c3_t) = c3.as_chunks_mut::<8>();

    for ((((vb, b0), b1), b2), b3) in v8
        .iter()
        .zip(c0_8.iter_mut())
        .zip(c1_8.iter_mut())
        .zip(c2_8.iter_mut())
        .zip(c3_8.iter_mut())
    {
        let (vc, _) = vb.as_chunks::<4>();
        let (a0, _) = b0.as_chunks_mut::<4>();
        let (a1, _) = b1.as_chunks_mut::<4>();
        let (a2, _) = b2.as_chunks_mut::<4>();
        let (a3, _) = b3.as_chunks_mut::<4>();

        let x0 = loadu_pd4(&vc[0]);
        let x1 = loadu_pd4(&vc[1]);

        let r00 = _mm256_fmadd_pd(vs0, x0, loadu_pd4(&a0[0]));
        let r01 = _mm256_fmadd_pd(vs0, x1, loadu_pd4(&a0[1]));
        storeu_pd4(&mut a0[0], r00);
        storeu_pd4(&mut a0[1], r01);

        let r10 = _mm256_fmadd_pd(vs1, x0, loadu_pd4(&a1[0]));
        let r11 = _mm256_fmadd_pd(vs1, x1, loadu_pd4(&a1[1]));
        storeu_pd4(&mut a1[0], r10);
        storeu_pd4(&mut a1[1], r11);

        let r20 = _mm256_fmadd_pd(vs2, x0, loadu_pd4(&a2[0]));
        let r21 = _mm256_fmadd_pd(vs2, x1, loadu_pd4(&a2[1]));
        storeu_pd4(&mut a2[0], r20);
        storeu_pd4(&mut a2[1], r21);

        let r30 = _mm256_fmadd_pd(vs3, x0, loadu_pd4(&a3[0]));
        let r31 = _mm256_fmadd_pd(vs3, x1, loadu_pd4(&a3[1]));
        storeu_pd4(&mut a3[0], r30);
        storeu_pd4(&mut a3[1], r31);
    }

    let (v4, v_r) = v_t.as_chunks::<4>();
    let (c0_4, c0_r) = c0_t.as_chunks_mut::<4>();
    let (c1_4, c1_r) = c1_t.as_chunks_mut::<4>();
    let (c2_4, c2_r) = c2_t.as_chunks_mut::<4>();
    let (c3_4, c3_r) = c3_t.as_chunks_mut::<4>();

    for ((((vv, a0), a1), a2), a3) in v4
        .iter()
        .zip(c0_4.iter_mut())
        .zip(c1_4.iter_mut())
        .zip(c2_4.iter_mut())
        .zip(c3_4.iter_mut())
    {
        let xv = loadu_pd4(vv);
        let r0 = _mm256_fmadd_pd(vs0, xv, loadu_pd4(a0));
        let r1 = _mm256_fmadd_pd(vs1, xv, loadu_pd4(a1));
        let r2 = _mm256_fmadd_pd(vs2, xv, loadu_pd4(a2));
        let r3 = _mm256_fmadd_pd(vs3, xv, loadu_pd4(a3));
        storeu_pd4(a0, r0);
        storeu_pd4(a1, r1);
        storeu_pd4(a2, r2);
        storeu_pd4(a3, r3);
    }

    for (p, &xv) in v_r.iter().enumerate() {
        c0_r[p] = s0.mul_add(xv, c0_r[p]);
        c1_r[p] = s1.mul_add(xv, c1_r[p]);
        c2_r[p] = s2.mul_add(xv, c2_r[p]);
        c3_r[p] = s3.mul_add(xv, c3_r[p]);
    }
}

/// Rank-1 outer-product update `A <- A + alpha * x * y^T` for column-major or row-major `A`.
#[target_feature(enable = "avx2,fma")]
fn ger_avx2_fma(alpha: f64, x: &[f64], y: &[f64], a: &mut MatMut<'_, f64>) -> bool {
    let m = a.nrows();
    let n = a.ncols();
    if m == 0 || n == 0 || alpha == 0.0 {
        return true;
    }

    if a.is_col_major() && (a.row_stride() == 1 || m == 1) {
        let mut j = 0_usize;
        while j + 4 <= n {
            let ay0 = alpha * y[j];
            let ay1 = alpha * y[j + 1];
            let ay2 = alpha * y[j + 2];
            let ay3 = alpha * y[j + 3];
            if ay0 != 0.0
                && ay1 != 0.0
                && ay2 != 0.0
                && ay3 != 0.0
                && let Some([c0, c1, c2, c3]) = a.col_slices_4_mut(0, j, m)
            {
                ger4_slices_avx2_fma(x, c0, c1, c2, c3, ay0, ay1, ay2, ay3);
            } else {
                for (d, &ayd) in [ay0, ay1, ay2, ay3].iter().enumerate() {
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
            let ax0 = alpha * x[i];
            let ax1 = alpha * x[i + 1];
            let ax2 = alpha * x[i + 2];
            let ax3 = alpha * x[i + 3];
            if ax0 != 0.0
                && ax1 != 0.0
                && ax2 != 0.0
                && ax3 != 0.0
                && let Some([r0, r1, r2, r3]) = a.row_slices_4_mut(i, 0, n)
            {
                ger4_slices_avx2_fma(y, r0, r1, r2, r3, ax0, ax1, ax2, ax3);
            } else {
                for (d, &axd) in [ax0, ax1, ax2, ax3].iter().enumerate() {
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
    debug_assert!(has_avx2_fma());
    // SAFETY: Caller verified `has_avx2_fma()` via runtime CPU feature detection.
    unsafe { dot_avx2_fma(a, b) }
}

/// Dispatch entry for `axpy` when AVX2+FMA is available at runtime.
#[inline]
pub(crate) fn axpy_avx2(alpha: f64, x: &[f64], y: &mut [f64]) {
    debug_assert!(has_avx2_fma());
    // SAFETY: Caller verified `has_avx2_fma()` via runtime CPU feature detection.
    unsafe { axpy_avx2_fma(alpha, x, y) }
}

/// Dispatch entry for `scal` when AVX2+FMA is available at runtime.
#[inline]
pub(crate) fn scal_avx2(alpha: f64, x: &mut [f64]) {
    debug_assert!(has_avx2_fma());
    // SAFETY: Caller verified `has_avx2_fma()` via runtime CPU feature detection.
    unsafe { scal_avx2_fma(alpha, x) }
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
    debug_assert!(has_avx2_fma());
    if let Some((a_data, lda)) = a.try_strided_row_major() {
        let n = a.ncols();
        // SAFETY: Caller verified `has_avx2_fma()` via runtime CPU feature detection.
        unsafe { gemv_row_avx2_fma(beta, y, alpha, a_data, lda, n, x) };
        return true;
    }
    if let Some((a_data, lda)) = a.try_strided_col_major() {
        let m = a.nrows();
        // SAFETY: Caller verified `has_avx2_fma()` via runtime CPU feature detection.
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
    debug_assert!(has_avx2_fma());
    if let Some((a_data, lda)) = a_sym.try_strided_col_major() {
        // SAFETY: Caller verified `has_avx2_fma()` via runtime CPU feature detection.
        unsafe { symv_lower_col_avx2_fma(beta, y, alpha, a_data, lda, x) };
        return true;
    }
    if let Some((a_data, lda)) = a_sym.try_strided_row_major() {
        // SAFETY: Caller verified `has_avx2_fma()` via runtime CPU feature detection.
        unsafe { symv_lower_row_avx2_fma(beta, y, alpha, a_data, lda, x) };
        return true;
    }
    false
}

/// Dispatch entry for `ger` when AVX2+FMA is available at runtime, returning `true` if `a` had
/// unit-strided columns or rows.
#[inline]
pub(crate) fn try_ger_avx2(alpha: f64, x: &[f64], y: &[f64], a: &mut MatMut<'_, f64>) -> bool {
    debug_assert!(has_avx2_fma());
    // SAFETY: Caller verified `has_avx2_fma()` via runtime CPU feature detection.
    unsafe { ger_avx2_fma(alpha, x, y, a) }
}

#[inline(always)]
#[target_feature(enable = "avx2,fma")]
fn commit_direct_col8(
    col: &mut [f64],
    top: __m256d,
    bot: __m256d,
    alpha_v: __m256d,
    beta_v: __m256d,
    beta: f64,
) {
    let (c, _) = col[..8].as_chunks_mut::<4>();
    if beta == 0.0 {
        storeu_pd4(&mut c[0], _mm256_mul_pd(alpha_v, top));
        storeu_pd4(&mut c[1], _mm256_mul_pd(alpha_v, bot));
    } else if beta == 1.0 {
        let o0 = loadu_pd4(&c[0]);
        let o1 = loadu_pd4(&c[1]);
        storeu_pd4(&mut c[0], _mm256_fmadd_pd(alpha_v, top, o0));
        storeu_pd4(&mut c[1], _mm256_fmadd_pd(alpha_v, bot, o1));
    } else {
        let o0 = loadu_pd4(&c[0]);
        let o1 = loadu_pd4(&c[1]);
        storeu_pd4(
            &mut c[0],
            _mm256_fmadd_pd(alpha_v, top, _mm256_mul_pd(beta_v, o0)),
        );
        storeu_pd4(
            &mut c[1],
            _mm256_fmadd_pd(alpha_v, bot, _mm256_mul_pd(beta_v, o1)),
        );
    }
}

#[inline(always)]
#[target_feature(enable = "avx2,fma")]
fn commit_direct_col4(
    col: &mut [f64],
    vals: __m256d,
    alpha_v: __m256d,
    beta_v: __m256d,
    beta: f64,
) {
    let (c, _) = col[..4].as_chunks_mut::<4>();
    if beta == 0.0 {
        storeu_pd4(&mut c[0], _mm256_mul_pd(alpha_v, vals));
    } else if beta == 1.0 {
        let old = loadu_pd4(&c[0]);
        storeu_pd4(&mut c[0], _mm256_fmadd_pd(alpha_v, vals, old));
    } else {
        let old = loadu_pd4(&c[0]);
        storeu_pd4(
            &mut c[0],
            _mm256_fmadd_pd(alpha_v, vals, _mm256_mul_pd(beta_v, old)),
        );
    }
}

#[inline(always)]
#[target_feature(enable = "avx2,fma")]
fn commit_direct_col2(
    col: &mut [f64],
    vals: __m128d,
    alpha_v: __m128d,
    beta_v: __m128d,
    beta: f64,
) {
    let (c, _) = col[..2].as_chunks_mut::<2>();
    if beta == 0.0 {
        storeu_pd2(&mut c[0], _mm_mul_pd(alpha_v, vals));
    } else if beta == 1.0 {
        let old = loadu_pd2(&c[0]);
        storeu_pd2(&mut c[0], _mm_fmadd_pd(alpha_v, vals, old));
    } else {
        let old = loadu_pd2(&c[0]);
        storeu_pd2(
            &mut c[0],
            _mm_fmadd_pd(alpha_v, vals, _mm_mul_pd(beta_v, old)),
        );
    }
}

#[inline(always)]
fn commit_direct_scalar(slot: &mut f64, val: f64, alpha: f64, beta: f64) {
    *slot = if beta == 0.0 {
        alpha * val
    } else if beta == 1.0 {
        alpha.mul_add(val, *slot)
    } else {
        alpha.mul_add(val, beta * *slot)
    };
}

/// Zero-pack direct `m x 4` column-major AVX2+FMA strip (`8x4` + `4x4` + `2x4` + `1x4`).
#[inline]
#[target_feature(enable = "avx2,fma")]
#[allow(
    clippy::too_many_arguments,
    reason = "Internal register-tiled direct 4-column kernel keeps slice/stride state in registers."
)]
fn direct_col_strip4_avx2_fma(
    cols: [&mut [f64]; 4],
    alpha: f64,
    beta: f64,
    a_data: &[f64],
    lda: usize,
    b_data: &[f64],
    ldb: usize,
    b_col_major: bool,
    j_base: usize,
    k: usize,
) {
    let [c0, c1, c2, c3] = cols;
    let m = c0.len();
    let alpha_v4 = _mm256_set1_pd(alpha);
    let beta_v4 = _mm256_set1_pd(beta);
    let alpha_v2 = _mm_set1_pd(alpha);
    let beta_v2 = _mm_set1_pd(beta);

    let load_b4 = |p: usize| -> [f64; 4] {
        if b_col_major {
            [
                b_data[j_base * ldb + p],
                b_data[(j_base + 1) * ldb + p],
                b_data[(j_base + 2) * ldb + p],
                b_data[(j_base + 3) * ldb + p],
            ]
        } else {
            let off = p * ldb + j_base;
            [
                b_data[off],
                b_data[off + 1],
                b_data[off + 2],
                b_data[off + 3],
            ]
        }
    };

    let mut ir = 0_usize;
    while ir + 8 <= m {
        let z = _mm256_setzero_pd();
        let (mut acc00, mut acc10) = (z, z);
        let (mut acc01, mut acc11) = (z, z);
        let (mut acc02, mut acc12) = (z, z);
        let (mut acc03, mut acc13) = (z, z);

        let mut p = 0_usize;
        while p + 2 <= k {
            for step in 0..2 {
                let a_off = (p + step) * lda + ir;
                let (ac, _) = a_data[a_off..a_off + 8].as_chunks::<4>();
                let a0 = loadu_pd4(&ac[0]);
                let a1 = loadu_pd4(&ac[1]);
                let [b0, b1, b2, b3] = load_b4(p + step);
                let (bv0, bv1, bv2, bv3) = (
                    _mm256_set1_pd(b0),
                    _mm256_set1_pd(b1),
                    _mm256_set1_pd(b2),
                    _mm256_set1_pd(b3),
                );
                acc00 = _mm256_fmadd_pd(a0, bv0, acc00);
                acc10 = _mm256_fmadd_pd(a1, bv0, acc10);
                acc01 = _mm256_fmadd_pd(a0, bv1, acc01);
                acc11 = _mm256_fmadd_pd(a1, bv1, acc11);
                acc02 = _mm256_fmadd_pd(a0, bv2, acc02);
                acc12 = _mm256_fmadd_pd(a1, bv2, acc12);
                acc03 = _mm256_fmadd_pd(a0, bv3, acc03);
                acc13 = _mm256_fmadd_pd(a1, bv3, acc13);
            }
            p += 2;
        }
        if p < k {
            let a_off = p * lda + ir;
            let (ac, _) = a_data[a_off..a_off + 8].as_chunks::<4>();
            let a0 = loadu_pd4(&ac[0]);
            let a1 = loadu_pd4(&ac[1]);
            let [b0, b1, b2, b3] = load_b4(p);
            let (bv0, bv1, bv2, bv3) = (
                _mm256_set1_pd(b0),
                _mm256_set1_pd(b1),
                _mm256_set1_pd(b2),
                _mm256_set1_pd(b3),
            );
            acc00 = _mm256_fmadd_pd(a0, bv0, acc00);
            acc10 = _mm256_fmadd_pd(a1, bv0, acc10);
            acc01 = _mm256_fmadd_pd(a0, bv1, acc01);
            acc11 = _mm256_fmadd_pd(a1, bv1, acc11);
            acc02 = _mm256_fmadd_pd(a0, bv2, acc02);
            acc12 = _mm256_fmadd_pd(a1, bv2, acc12);
            acc03 = _mm256_fmadd_pd(a0, bv3, acc03);
            acc13 = _mm256_fmadd_pd(a1, bv3, acc13);
        }

        commit_direct_col8(&mut c0[ir..ir + 8], acc00, acc10, alpha_v4, beta_v4, beta);
        commit_direct_col8(&mut c1[ir..ir + 8], acc01, acc11, alpha_v4, beta_v4, beta);
        commit_direct_col8(&mut c2[ir..ir + 8], acc02, acc12, alpha_v4, beta_v4, beta);
        commit_direct_col8(&mut c3[ir..ir + 8], acc03, acc13, alpha_v4, beta_v4, beta);
        ir += 8;
    }

    if ir + 4 <= m {
        let z = _mm256_setzero_pd();
        let (mut acc0, mut acc1, mut acc2, mut acc3) = (z, z, z, z);
        for p in 0..k {
            let a_off = p * lda + ir;
            let (ac, _) = a_data[a_off..a_off + 4].as_chunks::<4>();
            let a0 = loadu_pd4(&ac[0]);
            let [b0, b1, b2, b3] = load_b4(p);
            acc0 = _mm256_fmadd_pd(a0, _mm256_set1_pd(b0), acc0);
            acc1 = _mm256_fmadd_pd(a0, _mm256_set1_pd(b1), acc1);
            acc2 = _mm256_fmadd_pd(a0, _mm256_set1_pd(b2), acc2);
            acc3 = _mm256_fmadd_pd(a0, _mm256_set1_pd(b3), acc3);
        }
        commit_direct_col4(&mut c0[ir..ir + 4], acc0, alpha_v4, beta_v4, beta);
        commit_direct_col4(&mut c1[ir..ir + 4], acc1, alpha_v4, beta_v4, beta);
        commit_direct_col4(&mut c2[ir..ir + 4], acc2, alpha_v4, beta_v4, beta);
        commit_direct_col4(&mut c3[ir..ir + 4], acc3, alpha_v4, beta_v4, beta);
        ir += 4;
    }

    if ir + 2 <= m {
        let z = _mm_setzero_pd();
        let (mut acc0, mut acc1, mut acc2, mut acc3) = (z, z, z, z);
        for p in 0..k {
            let a_off = p * lda + ir;
            let (ac, _) = a_data[a_off..a_off + 2].as_chunks::<2>();
            let a0 = loadu_pd2(&ac[0]);
            let [b0, b1, b2, b3] = load_b4(p);
            acc0 = _mm_fmadd_pd(a0, _mm_set1_pd(b0), acc0);
            acc1 = _mm_fmadd_pd(a0, _mm_set1_pd(b1), acc1);
            acc2 = _mm_fmadd_pd(a0, _mm_set1_pd(b2), acc2);
            acc3 = _mm_fmadd_pd(a0, _mm_set1_pd(b3), acc3);
        }
        commit_direct_col2(&mut c0[ir..ir + 2], acc0, alpha_v2, beta_v2, beta);
        commit_direct_col2(&mut c1[ir..ir + 2], acc1, alpha_v2, beta_v2, beta);
        commit_direct_col2(&mut c2[ir..ir + 2], acc2, alpha_v2, beta_v2, beta);
        commit_direct_col2(&mut c3[ir..ir + 2], acc3, alpha_v2, beta_v2, beta);
        ir += 2;
    }

    if ir < m {
        let (mut s0, mut s1, mut s2, mut s3) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
        for p in 0..k {
            let av = a_data[p * lda + ir];
            let [b0, b1, b2, b3] = load_b4(p);
            s0 = av.mul_add(b0, s0);
            s1 = av.mul_add(b1, s1);
            s2 = av.mul_add(b2, s2);
            s3 = av.mul_add(b3, s3);
        }
        commit_direct_scalar(&mut c0[ir], s0, alpha, beta);
        commit_direct_scalar(&mut c1[ir], s1, alpha, beta);
        commit_direct_scalar(&mut c2[ir], s2, alpha, beta);
        commit_direct_scalar(&mut c3[ir], s3, alpha, beta);
    }
}

/// Zero-pack direct `m x 1` column-major AVX2+FMA strip for `1..3` trailing columns.
#[inline]
#[target_feature(enable = "avx2,fma")]
#[allow(
    clippy::too_many_arguments,
    reason = "Internal register-tiled direct 1-column kernel keeps slice/stride state in registers."
)]
fn direct_col_strip1_avx2_fma(
    col: &mut [f64],
    alpha: f64,
    beta: f64,
    a_data: &[f64],
    lda: usize,
    b_data: &[f64],
    ldb: usize,
    b_col_major: bool,
    j_col: usize,
    k: usize,
) {
    let m = col.len();
    let alpha_v4 = _mm256_set1_pd(alpha);
    let beta_v4 = _mm256_set1_pd(beta);
    let alpha_v2 = _mm_set1_pd(alpha);
    let beta_v2 = _mm_set1_pd(beta);
    let load_b1 = |p: usize| -> f64 {
        if b_col_major {
            b_data[j_col * ldb + p]
        } else {
            b_data[p * ldb + j_col]
        }
    };

    let mut ir = 0_usize;
    while ir + 8 <= m {
        let mut acc0 = _mm256_setzero_pd();
        let mut acc1 = _mm256_setzero_pd();
        for p in 0..k {
            let a_off = p * lda + ir;
            let (ac, _) = a_data[a_off..a_off + 8].as_chunks::<4>();
            let bv = _mm256_set1_pd(load_b1(p));
            acc0 = _mm256_fmadd_pd(loadu_pd4(&ac[0]), bv, acc0);
            acc1 = _mm256_fmadd_pd(loadu_pd4(&ac[1]), bv, acc1);
        }
        commit_direct_col8(&mut col[ir..ir + 8], acc0, acc1, alpha_v4, beta_v4, beta);
        ir += 8;
    }
    if ir + 4 <= m {
        let mut acc0 = _mm256_setzero_pd();
        for p in 0..k {
            let a_off = p * lda + ir;
            let (ac, _) = a_data[a_off..a_off + 4].as_chunks::<4>();
            acc0 = _mm256_fmadd_pd(loadu_pd4(&ac[0]), _mm256_set1_pd(load_b1(p)), acc0);
        }
        commit_direct_col4(&mut col[ir..ir + 4], acc0, alpha_v4, beta_v4, beta);
        ir += 4;
    }
    if ir + 2 <= m {
        let mut acc0 = _mm_setzero_pd();
        for p in 0..k {
            let a_off = p * lda + ir;
            let (ac, _) = a_data[a_off..a_off + 2].as_chunks::<2>();
            acc0 = _mm_fmadd_pd(loadu_pd2(&ac[0]), _mm_set1_pd(load_b1(p)), acc0);
        }
        commit_direct_col2(&mut col[ir..ir + 2], acc0, alpha_v2, beta_v2, beta);
        ir += 2;
    }
    if ir < m {
        let mut s0 = 0.0_f64;
        for p in 0..k {
            s0 = a_data[p * lda + ir].mul_add(load_b1(p), s0);
        }
        commit_direct_scalar(&mut col[ir], s0, alpha, beta);
    }
}

/// Zero-pack direct register-tiled AVX2+FMA GEMM on small column-major `C`.
#[target_feature(enable = "avx2,fma")]
pub(super) fn try_gemm_direct_small_avx2_fma(
    beta: f64,
    c: &mut MatMut<'_, f64>,
    alpha: f64,
    a: MatRef<'_, f64>,
    b: MatRef<'_, f64>,
) -> bool {
    let m = c.nrows();
    let n = c.ncols();
    let k = a.ncols();
    if !c.is_col_major() || (m > 1 && c.row_stride() != 1) {
        return false;
    }
    let Some((a_data, lda)) = a.try_strided_col_major() else {
        return false;
    };
    let (b_data, ldb, b_col_major) = if let Some((bd, ld)) = b.try_strided_col_major() {
        (bd, ld, true)
    } else if let Some((bd, ld)) = b.try_strided_row_major() {
        (bd, ld, false)
    } else {
        return false;
    };

    let mut jr = 0_usize;
    while jr + 4 <= n {
        let Some(cols4) = c.col_slices_4_mut(0, jr, m) else {
            return false;
        };
        direct_col_strip4_avx2_fma(
            cols4,
            alpha,
            beta,
            a_data,
            lda,
            b_data,
            ldb,
            b_col_major,
            jr,
            k,
        );
        jr += 4;
    }
    while jr < n {
        let Some(col1) = c.col_slice_mut(0, jr, m) else {
            return false;
        };
        direct_col_strip1_avx2_fma(
            col1,
            alpha,
            beta,
            a_data,
            lda,
            b_data,
            ldb,
            b_col_major,
            jr,
            k,
        );
        jr += 1;
    }
    true
}

/// Zero-pack direct register-tiled AVX2+FMA lower-triangle SYRK ($C \leftarrow \beta C + \alpha A A^\top$,
/// writing strictly `i >= j`) on small `n <= 32, k <= 64` matrices.
#[target_feature(enable = "avx2,fma")]
pub(super) fn try_syrk_lower_direct_small_avx2_fma(
    beta: f64,
    c: &mut MatMut<'_, f64>,
    alpha: f64,
    a: MatRef<'_, f64>,
) -> bool {
    let n = c.nrows();
    let k = a.ncols();
    if !c.is_col_major() || (n > 1 && c.row_stride() != 1) {
        return false;
    }
    let Some((a_data, lda)) = a.try_strided_col_major() else {
        return false;
    };

    let mut jr = 0_usize;
    while jr + 4 <= n {
        let z = _mm256_setzero_pd();
        let (mut d0, mut d1, mut d2, mut d3) = (z, z, z, z);
        for p in 0..k {
            let off = p * lda + jr;
            let (ac, _) = a_data[off..off + 4].as_chunks::<4>();
            let av = loadu_pd4(&ac[0]);
            d0 = _mm256_fmadd_pd(av, _mm256_set1_pd(ac[0][0]), d0);
            d1 = _mm256_fmadd_pd(av, _mm256_set1_pd(ac[0][1]), d1);
            d2 = _mm256_fmadd_pd(av, _mm256_set1_pd(ac[0][2]), d2);
            d3 = _mm256_fmadd_pd(av, _mm256_set1_pd(ac[0][3]), d3);
        }
        let mut diag_cols = [[0.0_f64; 4]; 4];
        storeu_pd4(&mut diag_cols[0], d0);
        storeu_pd4(&mut diag_cols[1], d1);
        storeu_pd4(&mut diag_cols[2], d2);
        storeu_pd4(&mut diag_cols[3], d3);

        let Some(cols_diag) = c.col_slices_4_mut(jr, jr, 4) else {
            return false;
        };
        for (dj, col_dst) in cols_diag.into_iter().enumerate() {
            for di in dj..4 {
                commit_direct_scalar(&mut col_dst[di], diag_cols[dj][di], alpha, beta);
            }
        }

        let rem = n - (jr + 4);
        if rem > 0 {
            let Some(cols_sub) = c.col_slices_4_mut(jr + 4, jr, rem) else {
                return false;
            };
            direct_col_strip4_avx2_fma(
                cols_sub,
                alpha,
                beta,
                &a_data[jr + 4..],
                lda,
                a_data,
                lda,
                false,
                jr,
                k,
            );
        }
        jr += 4;
    }

    while jr < n {
        let rem_inc = n - jr;
        let Some(col_dst) = c.col_slice_mut(jr, jr, rem_inc) else {
            return false;
        };
        direct_col_strip1_avx2_fma(
            col_dst,
            alpha,
            beta,
            &a_data[jr..],
            lda,
            a_data,
            lda,
            false,
            jr,
            k,
        );
        jr += 1;
    }
    true
}

#[cfg(test)]
mod tests {
    use linearspan_core::{Mat, MatMut, MatRef};

    use super::{
        axpy_avx2, dot_avx2, has_avx2_fma, scal_avx2, try_gemv_avx2, try_ger_avx2,
        try_symv_lower_avx2,
    };
    use crate::simd::{axpy_scalar_4way, dot_scalar_4way, scal_scalar_4way};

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
                    let tol = (len.max(1) as f64) * f64::EPSILON * want_dot.abs().max(1.0) * 4.0;
                    assert!(
                        (got_dot - want_dot).abs() <= tol,
                        "dot len={len}: got={got_dot} want={want_dot}"
                    );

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
            let mut sym_pad = Mat::from_fn(n + 2, n + 2, |i, j| {
                if i < j {
                    f64::NAN
                } else {
                    ((i * 11 + j * 3) as f64) * 0.0625 - 1.25
                }
            });
            let mut sym_rm_pad = sym_pad.to_row_major();
            let sym_cm = sym_pad.as_mut().submatrix_mut(1, 1, n, n).unwrap().as_ref();
            let sym_rm = sym_rm_pad
                .as_mut()
                .submatrix_mut(1, 1, n, n)
                .unwrap()
                .as_ref();

            let mut sx: Vec<f64> = (0..n).map(|i| (i as f64) * 0.25 - 0.75).collect();
            if n > 3 {
                sx[2] = 0.0;
            }
            let sy_init: Vec<f64> = (0..n).map(|i| (i as f64) * -0.125 + 0.5).collect();

            let mut sy_ref = sy_init.clone();
            for r in 0..n {
                let mut s = 0.0_f64;
                for c in 0..n {
                    let a_rc = if r >= c { sym_cm[(r, c)] } else { sym_cm[(c, r)] };
                    s = a_rc.mul_add(sx[c], s);
                }
                sy_ref[r] = 1.25_f64.mul_add(s, -0.5 * sy_ref[r]);
            }

            for sv in [
                MatRef::from_strided_slice(
                    sym_pad.try_as_col_major_slice().unwrap(),
                    n + 2,
                    n + 2,
                    1,
                    n + 2,
                )
                .unwrap()
                .submatrix(1, 1, n, n)
                .unwrap(),
                sym_rm,
            ] {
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
                assert!(!try_gemv_avx2(0.0, &mut sy_ref, 1.0, non_unit.as_ref(), &sx));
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
}
