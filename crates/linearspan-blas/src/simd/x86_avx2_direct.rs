//! Small direct GEMM/SYRK kernels and vector loads and stores shared with packed tiles.
#![allow(
    unsafe_code,
    reason = "Unaligned AVX2 loads and stores operate on fixed-size array references."
)]
use super::packing::MR;
use linearspan_core::{MatMut, MatRef};
use std::arch::x86_64::{
    __m128d, __m256d, _mm_fmadd_pd, _mm_loadu_pd, _mm_mul_pd, _mm_set1_pd, _mm_setzero_pd,
    _mm_storeu_pd, _mm256_fmadd_pd, _mm256_loadu_pd, _mm256_mul_pd, _mm256_set1_pd,
    _mm256_setzero_pd, _mm256_storeu_pd,
};

/// Unaligned 256-bit load of `4` contiguous `f64` values from a safe fixed-size reference.
#[inline]
#[target_feature(enable = "avx2,fma")]
pub(super) fn loadu_pd4(src: &[f64; 4]) -> __m256d {
    let ptr = src.as_ptr();
    // SAFETY: `src` is a live shared reference to `[f64; 4]` (32 initialized bytes), so `ptr`
    // is non-null, carries valid provenance for 32 bytes, and `_mm256_loadu_pd` imposes no
    // 32-byte alignment requirement; `avx2` is enabled by this function's `#[target_feature]`.
    unsafe { _mm256_loadu_pd(ptr) }
}

/// Unaligned 256-bit store of `4` contiguous `f64` values into an exclusive fixed-size reference.
#[inline]
#[target_feature(enable = "avx2,fma")]
pub(super) fn storeu_pd4(dst: &mut [f64; 4], vals: __m256d) {
    let ptr = dst.as_mut_ptr();
    // SAFETY: `dst` is an exclusive mutable reference to `[f64; 4]` (32 writable bytes), so
    // `ptr` is non-null, unaliased, carries valid mutable provenance for 32 bytes, and
    // `_mm256_storeu_pd` imposes no 32-byte alignment requirement; `avx2` is enabled.
    unsafe { _mm256_storeu_pd(ptr, vals) }
}

/// Unaligned 128-bit load of `2` contiguous `f64` values from a safe fixed-size reference.
#[inline]
#[target_feature(enable = "avx2,fma")]
pub(super) fn loadu_pd2(src: &[f64; 2]) -> __m128d {
    let ptr = src.as_ptr();
    // SAFETY: `src` is a live shared reference to `[f64; 2]` (16 initialized bytes), so `ptr`
    // is non-null, carries valid provenance for 16 bytes, and `_mm_loadu_pd` imposes no 16-byte
    // alignment requirement; SSE2/AVX2 are enabled by `#[target_feature]`.
    unsafe { _mm_loadu_pd(ptr) }
}

/// Unaligned 128-bit store of `2` contiguous `f64` values into an exclusive fixed-size reference.
#[inline]
#[target_feature(enable = "avx2,fma")]
pub(super) fn storeu_pd2(dst: &mut [f64; 2], vals: __m128d) {
    let ptr = dst.as_mut_ptr();
    // SAFETY: `dst` is an exclusive mutable reference to `[f64; 2]` (16 writable bytes), so
    // `ptr` is non-null, unaliased, carries valid mutable provenance for 16 bytes, and
    // `_mm_storeu_pd` imposes no 16-byte alignment requirement; SSE2/AVX2 are enabled.
    unsafe { _mm_storeu_pd(ptr, vals) }
}

/// Vectorized column-major writeback of `8` contiguous rows `(top, bot)` into `col_slice`.
#[inline]
#[target_feature(enable = "avx2,fma")]
pub(super) fn commit_col8_avx2(
    col_slice: &mut [f64],
    top: __m256d,
    bot: __m256d,
    alpha_v: __m256d,
    beta_v: __m256d,
    beta: f64,
    first_k: bool,
) {
    let (chunks, _) = col_slice[..MR].as_chunks_mut::<4>();
    if first_k && beta == 0.0 {
        storeu_pd4(&mut chunks[0], _mm256_mul_pd(alpha_v, top));
        storeu_pd4(&mut chunks[1], _mm256_mul_pd(alpha_v, bot));
    } else if first_k && beta != 1.0 {
        let old0 = loadu_pd4(&chunks[0]);
        let old1 = loadu_pd4(&chunks[1]);
        storeu_pd4(
            &mut chunks[0],
            _mm256_fmadd_pd(alpha_v, top, _mm256_mul_pd(beta_v, old0)),
        );
        storeu_pd4(
            &mut chunks[1],
            _mm256_fmadd_pd(alpha_v, bot, _mm256_mul_pd(beta_v, old1)),
        );
    } else {
        let old0 = loadu_pd4(&chunks[0]);
        let old1 = loadu_pd4(&chunks[1]);
        storeu_pd4(&mut chunks[0], _mm256_fmadd_pd(alpha_v, top, old0));
        storeu_pd4(&mut chunks[1], _mm256_fmadd_pd(alpha_v, bot, old1));
    }
}

/// Vectorized column-major writeback of `4` contiguous rows into `col_slice[..4]`.
#[inline]
#[target_feature(enable = "avx2,fma")]
fn commit_col4_avx2(
    col_slice: &mut [f64],
    vals: __m256d,
    alpha_v: __m256d,
    beta_v: __m256d,
    beta: f64,
) {
    let (chunks, _) = col_slice[..4].as_chunks_mut::<4>();
    if beta == 0.0 {
        storeu_pd4(&mut chunks[0], _mm256_mul_pd(alpha_v, vals));
    } else if beta == 1.0 {
        let old = loadu_pd4(&chunks[0]);
        storeu_pd4(&mut chunks[0], _mm256_fmadd_pd(alpha_v, vals, old));
    } else {
        let old = loadu_pd4(&chunks[0]);
        storeu_pd4(
            &mut chunks[0],
            _mm256_fmadd_pd(alpha_v, vals, _mm256_mul_pd(beta_v, old)),
        );
    }
}

/// Vectorized column-major writeback of `2` contiguous rows into `col_slice[..2]`.
#[inline]
#[target_feature(enable = "avx2,fma")]
fn commit_col2_avx2(
    col_slice: &mut [f64],
    vals: __m128d,
    alpha_v: __m128d,
    beta_v: __m128d,
    beta: f64,
) {
    let (chunks, _) = col_slice[..2].as_chunks_mut::<2>();
    if beta == 0.0 {
        storeu_pd2(&mut chunks[0], _mm_mul_pd(alpha_v, vals));
    } else if beta == 1.0 {
        let old = loadu_pd2(&chunks[0]);
        storeu_pd2(&mut chunks[0], _mm_fmadd_pd(alpha_v, vals, old));
    } else {
        let old = loadu_pd2(&chunks[0]);
        storeu_pd2(
            &mut chunks[0],
            _mm_fmadd_pd(alpha_v, vals, _mm_mul_pd(beta_v, old)),
        );
    }
}

/// Scalar single-element FMA commit matching `blas3::gemm::commit_entry` bit-for-bit.
#[inline]
#[target_feature(enable = "avx2,fma")]
pub(super) fn commit_scalar_entry(slot: &mut f64, val: f64, alpha: f64, beta: f64, first_k: bool) {
    if first_k && beta == 0.0 {
        *slot = alpha * val;
    } else if first_k && beta != 1.0 {
        *slot = alpha.mul_add(val, beta * *slot);
    } else {
        *slot = alpha.mul_add(val, *slot);
    }
}

/// Zero-pack direct `m x 4` column-major AVX2+FMA strip (`8x4` + `4x4` + `2x4` + `1x4`) loading
/// strictly active lanes (`0` stack zeroing, `0` padded-lane `0 * Inf` bleed).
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
            let a_off0 = p * lda + ir;
            let (ac0, _) = a_data[a_off0..a_off0 + 8].as_chunks::<4>();
            let a00 = loadu_pd4(&ac0[0]);
            let a10 = loadu_pd4(&ac0[1]);
            let [b00, b01, b02, b03] = load_b4(p);
            let bv0 = _mm256_set1_pd(b00);
            let bv1 = _mm256_set1_pd(b01);
            let bv2 = _mm256_set1_pd(b02);
            let bv3 = _mm256_set1_pd(b03);
            acc00 = _mm256_fmadd_pd(a00, bv0, acc00);
            acc10 = _mm256_fmadd_pd(a10, bv0, acc10);
            acc01 = _mm256_fmadd_pd(a00, bv1, acc01);
            acc11 = _mm256_fmadd_pd(a10, bv1, acc11);
            acc02 = _mm256_fmadd_pd(a00, bv2, acc02);
            acc12 = _mm256_fmadd_pd(a10, bv2, acc12);
            acc03 = _mm256_fmadd_pd(a00, bv3, acc03);
            acc13 = _mm256_fmadd_pd(a10, bv3, acc13);

            let a_off1 = (p + 1) * lda + ir;
            let (ac1, _) = a_data[a_off1..a_off1 + 8].as_chunks::<4>();
            let a01 = loadu_pd4(&ac1[0]);
            let a11 = loadu_pd4(&ac1[1]);
            let [b10, b11, b12, b13] = load_b4(p + 1);
            let bv0_n = _mm256_set1_pd(b10);
            let bv1_n = _mm256_set1_pd(b11);
            let bv2_n = _mm256_set1_pd(b12);
            let bv3_n = _mm256_set1_pd(b13);
            acc00 = _mm256_fmadd_pd(a01, bv0_n, acc00);
            acc10 = _mm256_fmadd_pd(a11, bv0_n, acc10);
            acc01 = _mm256_fmadd_pd(a01, bv1_n, acc01);
            acc11 = _mm256_fmadd_pd(a11, bv1_n, acc11);
            acc02 = _mm256_fmadd_pd(a01, bv2_n, acc02);
            acc12 = _mm256_fmadd_pd(a11, bv2_n, acc12);
            acc03 = _mm256_fmadd_pd(a01, bv3_n, acc03);
            acc13 = _mm256_fmadd_pd(a11, bv3_n, acc13);
            p += 2;
        }
        if p < k {
            let a_off = p * lda + ir;
            let (ac, _) = a_data[a_off..a_off + 8].as_chunks::<4>();
            let a0 = loadu_pd4(&ac[0]);
            let a1 = loadu_pd4(&ac[1]);
            let [b0, b1, b2, b3] = load_b4(p);
            let bv0 = _mm256_set1_pd(b0);
            let bv1 = _mm256_set1_pd(b1);
            let bv2 = _mm256_set1_pd(b2);
            let bv3 = _mm256_set1_pd(b3);
            acc00 = _mm256_fmadd_pd(a0, bv0, acc00);
            acc10 = _mm256_fmadd_pd(a1, bv0, acc10);
            acc01 = _mm256_fmadd_pd(a0, bv1, acc01);
            acc11 = _mm256_fmadd_pd(a1, bv1, acc11);
            acc02 = _mm256_fmadd_pd(a0, bv2, acc02);
            acc12 = _mm256_fmadd_pd(a1, bv2, acc12);
            acc03 = _mm256_fmadd_pd(a0, bv3, acc03);
            acc13 = _mm256_fmadd_pd(a1, bv3, acc13);
        }

        commit_col8_avx2(
            &mut c0[ir..ir + 8],
            acc00,
            acc10,
            alpha_v4,
            beta_v4,
            beta,
            true,
        );
        commit_col8_avx2(
            &mut c1[ir..ir + 8],
            acc01,
            acc11,
            alpha_v4,
            beta_v4,
            beta,
            true,
        );
        commit_col8_avx2(
            &mut c2[ir..ir + 8],
            acc02,
            acc12,
            alpha_v4,
            beta_v4,
            beta,
            true,
        );
        commit_col8_avx2(
            &mut c3[ir..ir + 8],
            acc03,
            acc13,
            alpha_v4,
            beta_v4,
            beta,
            true,
        );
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
        commit_col4_avx2(&mut c0[ir..ir + 4], acc0, alpha_v4, beta_v4, beta);
        commit_col4_avx2(&mut c1[ir..ir + 4], acc1, alpha_v4, beta_v4, beta);
        commit_col4_avx2(&mut c2[ir..ir + 4], acc2, alpha_v4, beta_v4, beta);
        commit_col4_avx2(&mut c3[ir..ir + 4], acc3, alpha_v4, beta_v4, beta);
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
        commit_col2_avx2(&mut c0[ir..ir + 2], acc0, alpha_v2, beta_v2, beta);
        commit_col2_avx2(&mut c1[ir..ir + 2], acc1, alpha_v2, beta_v2, beta);
        commit_col2_avx2(&mut c2[ir..ir + 2], acc2, alpha_v2, beta_v2, beta);
        commit_col2_avx2(&mut c3[ir..ir + 2], acc3, alpha_v2, beta_v2, beta);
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
        commit_scalar_entry(&mut c0[ir], s0, alpha, beta, true);
        commit_scalar_entry(&mut c1[ir], s1, alpha, beta, true);
        commit_scalar_entry(&mut c2[ir], s2, alpha, beta, true);
        commit_scalar_entry(&mut c3[ir], s3, alpha, beta, true);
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
        commit_col8_avx2(
            &mut col[ir..ir + 8],
            acc0,
            acc1,
            alpha_v4,
            beta_v4,
            beta,
            true,
        );
        ir += 8;
    }
    if ir + 4 <= m {
        let mut acc0 = _mm256_setzero_pd();
        for p in 0..k {
            let a_off = p * lda + ir;
            let (ac, _) = a_data[a_off..a_off + 4].as_chunks::<4>();
            acc0 = _mm256_fmadd_pd(loadu_pd4(&ac[0]), _mm256_set1_pd(load_b1(p)), acc0);
        }
        commit_col4_avx2(&mut col[ir..ir + 4], acc0, alpha_v4, beta_v4, beta);
        ir += 4;
    }
    if ir + 2 <= m {
        let mut acc0 = _mm_setzero_pd();
        for p in 0..k {
            let a_off = p * lda + ir;
            let (ac, _) = a_data[a_off..a_off + 2].as_chunks::<2>();
            acc0 = _mm_fmadd_pd(loadu_pd2(&ac[0]), _mm_set1_pd(load_b1(p)), acc0);
        }
        commit_col2_avx2(&mut col[ir..ir + 2], acc0, alpha_v2, beta_v2, beta);
        ir += 2;
    }
    if ir < m {
        let mut s0 = 0.0_f64;
        for p in 0..k {
            s0 = a_data[p * lda + ir].mul_add(load_b1(p), s0);
        }
        commit_scalar_entry(&mut col[ir], s0, alpha, beta, true);
    }
}

/// Attempt zero-pack direct register-tiled AVX2+FMA GEMM on small column-major `C` when `A` has
/// unit-strided columns and `B` has unit-strided columns or rows (`0` stack packing buffers).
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

/// Attempt zero-pack direct register-tiled AVX2+FMA lower-triangle SYRK ($C \leftarrow \beta C + \alpha A A^\top$,
/// writing strictly `i >= j`) on small `n <= 32, k <= 64` matrices without stack packing.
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
        // 1. Diagonal 4x4 lower-triangular block `jr..jr+4, jr..jr+4` in 4 YMM accumulators.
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
                commit_scalar_entry(&mut col_dst[di], diag_cols[dj][di], alpha, beta, true);
            }
        }

        // 2. Strictly-below-diagonal `(n - jr - 4) x 4` block via direct 4-column AVX2 GEMM!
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
