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

/// A slice spanning just the active rows of one column. All columns of the same
/// matrix have the same span, including for the strided right operand of SYRK.
#[inline(always)]
fn rhs_col(b: MatRef<'_, f64>, col: usize) -> &[f64] {
    let base = col * b.col_stride();
    let len = (b.nrows() - 1) * b.row_stride() + 1;
    &b.as_storage_slice()[base..base + len]
}

/// One outer product on eight independent FMA chains. The two B broadcasts
/// alternate, leaving room for eight accumulators and two contiguous A vectors.
macro_rules! rank1_update_8x4 {
    ($acc:ident, $a:expr, $b0:expr, $b1:expr, $b2:expr, $b3:expr) => {{
        let (ac, _) = $a.as_chunks::<4>();
        let a0 = loadu_pd4(&ac[0]);
        let a1 = loadu_pd4(&ac[1]);
        let v0 = _mm256_set1_pd($b0);
        let v1 = _mm256_set1_pd($b1);
        $acc[0][0] = _mm256_fmadd_pd(a0, v0, $acc[0][0]);
        $acc[0][1] = _mm256_fmadd_pd(a1, v0, $acc[0][1]);
        let v2 = _mm256_set1_pd($b2);
        $acc[1][0] = _mm256_fmadd_pd(a0, v1, $acc[1][0]);
        $acc[1][1] = _mm256_fmadd_pd(a1, v1, $acc[1][1]);
        let v3 = _mm256_set1_pd($b3);
        $acc[2][0] = _mm256_fmadd_pd(a0, v2, $acc[2][0]);
        $acc[2][1] = _mm256_fmadd_pd(a1, v2, $acc[2][1]);
        $acc[3][0] = _mm256_fmadd_pd(a0, v3, $acc[3][0]);
        $acc[3][1] = _mm256_fmadd_pd(a1, v3, $acc[3][1]);
    }};
}

#[inline]
#[target_feature(enable = "avx2,fma")]
fn overwrite_col8(out: &mut [f64; MR], acc: [__m256d; 2]) {
    let (chunks, _) = out.as_chunks_mut::<4>();
    storeu_pd4(&mut chunks[0], acc[0]);
    storeu_pd4(&mut chunks[1], acc[1]);
}

/// Apply the same 8x4 update to contiguous column-major products (`C = A B`).
/// Viewing A and C in eight-row units removes the per-strip strided view setup
/// and the per-entry scaling branches. Each dot product still follows 0..k.
#[inline]
#[target_feature(enable = "avx2,fma")]
fn overwrite_full_strips(c: &mut [f64], a: &[f64], b: &[f64], m: usize, n: usize, k: usize) {
    let rows = m / MR;
    let (a, _) = a.as_chunks::<MR>();
    let (c, _) = c.as_chunks_mut::<MR>();
    for strip in 0..n / 4 {
        let (b0, rest) = b[4 * strip * k..].split_at(k);
        let (b1, rest) = rest.split_at(k);
        let (b2, rest) = rest.split_at(k);
        let b3 = &rest[..k];
        let out = &mut c[4 * strip * rows..4 * (strip + 1) * rows];
        for ir in 0..rows {
            let mut acc = [[_mm256_setzero_pd(); 2]; 4];
            for p in 0..k {
                rank1_update_8x4!(acc, a[p * rows + ir], b0[p], b1[p], b2[p], b3[p]);
            }
            overwrite_col8(&mut out[ir], acc[0]);
            overwrite_col8(&mut out[rows + ir], acc[1]);
            overwrite_col8(&mut out[2 * rows + ir], acc[2]);
            overwrite_col8(&mut out[3 * rows + ir], acc[3]);
        }
    }
}

/// Zero-pack direct `m x 4` column-major AVX2+FMA strip (`8x4` + `4x4` + `2x4` + `1x4`) loading
/// strictly active lanes (`0` stack zeroing, `0` padded-lane `0 * Inf` bleed).
#[inline]
#[target_feature(enable = "avx2,fma")]
fn direct_col_strip4_avx2_fma(
    cols: [&mut [f64]; 4],
    alpha: f64,
    beta: f64,
    a_data: &[f64],
    lda: usize,
    b: MatRef<'_, f64>,
    j_base: usize,
) {
    let [c0, c1, c2, c3] = cols;
    let m = c0.len();
    let k = b.nrows();
    let alpha_v4 = _mm256_set1_pd(alpha);
    let beta_v4 = _mm256_set1_pd(beta);
    let alpha_v2 = _mm_set1_pd(alpha);
    let beta_v2 = _mm_set1_pd(beta);

    // Resolve the four column bases once. A single offset advances all streams,
    // including a transposed operand. Keep the broadcasts in the FMA loop so no
    // call crosses a live YMM accumulator (an out-of-line closure spills all eight).
    let b0 = rhs_col(b, j_base);
    let b1 = rhs_col(b, j_base + 1);
    let b2 = rhs_col(b, j_base + 2);
    let b3 = rhs_col(b, j_base + 3);
    let rs = b.row_stride();

    let mut ir = 0_usize;
    while ir + 8 <= m {
        let mut acc = [[_mm256_setzero_pd(); 2]; 4];
        // Unroll in increasing depth order, without reassociating the dot products.
        macro_rules! step {
            ($p:expr) => {{
                let p = $p;
                let off = p * lda + ir;
                let t = p * rs;
                rank1_update_8x4!(acc, a_data[off..off + 8], b0[t], b1[t], b2[t], b3[t]);
            }};
        }
        let mut p = 0;
        while p + 2 <= k {
            step!(p);
            step!(p + 1);
            p += 2;
        }
        if p < k {
            step!(p);
        }
        macro_rules! commit {
            ($c:ident, $j:literal) => {
                commit_col8_avx2(
                    &mut $c[ir..ir + 8],
                    acc[$j][0],
                    acc[$j][1],
                    alpha_v4,
                    beta_v4,
                    beta,
                    true,
                )
            };
        }
        commit!(c0, 0);
        commit!(c1, 1);
        commit!(c2, 2);
        commit!(c3, 3);
        ir += 8;
    }

    if ir + 4 <= m {
        let z = _mm256_setzero_pd();
        let (mut acc0, mut acc1, mut acc2, mut acc3) = (z, z, z, z);
        for p in 0..k {
            let a_off = p * lda + ir;
            let (ac, _) = a_data[a_off..a_off + 4].as_chunks::<4>();
            let a0 = loadu_pd4(&ac[0]);
            let t = p * rs;
            acc0 = _mm256_fmadd_pd(a0, _mm256_set1_pd(b0[t]), acc0);
            acc1 = _mm256_fmadd_pd(a0, _mm256_set1_pd(b1[t]), acc1);
            acc2 = _mm256_fmadd_pd(a0, _mm256_set1_pd(b2[t]), acc2);
            acc3 = _mm256_fmadd_pd(a0, _mm256_set1_pd(b3[t]), acc3);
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
            let t = p * rs;
            acc0 = _mm_fmadd_pd(a0, _mm_set1_pd(b0[t]), acc0);
            acc1 = _mm_fmadd_pd(a0, _mm_set1_pd(b1[t]), acc1);
            acc2 = _mm_fmadd_pd(a0, _mm_set1_pd(b2[t]), acc2);
            acc3 = _mm_fmadd_pd(a0, _mm_set1_pd(b3[t]), acc3);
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
            let t = p * rs;
            s0 = av.mul_add(b0[t], s0);
            s1 = av.mul_add(b1[t], s1);
            s2 = av.mul_add(b2[t], s2);
            s3 = av.mul_add(b3[t], s3);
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
fn direct_col_strip1_avx2_fma(
    col: &mut [f64],
    alpha: f64,
    beta: f64,
    a_data: &[f64],
    lda: usize,
    b: MatRef<'_, f64>,
    j_col: usize,
) {
    let m = col.len();
    let k = b.nrows();
    let alpha_v4 = _mm256_set1_pd(alpha);
    let beta_v4 = _mm256_set1_pd(beta);
    let alpha_v2 = _mm_set1_pd(alpha);
    let beta_v2 = _mm_set1_pd(beta);
    let b0 = rhs_col(b, j_col);
    let rs = b.row_stride();

    let mut ir = 0_usize;
    while ir + 8 <= m {
        let mut acc0 = _mm256_setzero_pd();
        let mut acc1 = _mm256_setzero_pd();
        for p in 0..k {
            let a_off = p * lda + ir;
            let (ac, _) = a_data[a_off..a_off + 8].as_chunks::<4>();
            let bv = _mm256_set1_pd(b0[p * rs]);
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
            acc0 = _mm256_fmadd_pd(loadu_pd4(&ac[0]), _mm256_set1_pd(b0[p * rs]), acc0);
        }
        commit_col4_avx2(&mut col[ir..ir + 4], acc0, alpha_v4, beta_v4, beta);
        ir += 4;
    }
    if ir + 2 <= m {
        let mut acc0 = _mm_setzero_pd();
        for p in 0..k {
            let a_off = p * lda + ir;
            let (ac, _) = a_data[a_off..a_off + 2].as_chunks::<2>();
            acc0 = _mm_fmadd_pd(loadu_pd2(&ac[0]), _mm_set1_pd(b0[p * rs]), acc0);
        }
        commit_col2_avx2(&mut col[ir..ir + 2], acc0, alpha_v2, beta_v2, beta);
        ir += 2;
    }
    if ir < m {
        let mut s0 = 0.0_f64;
        for p in 0..k {
            s0 = a_data[p * lda + ir].mul_add(b0[p * rs], s0);
        }
        commit_scalar_entry(&mut col[ir], s0, alpha, beta, true);
    }
}

/// Attempt zero-pack direct register-tiled AVX2+FMA GEMM on small column-major `C` when `A` has
/// unit-strided columns. The right-hand operand can use any valid stride pair.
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
    if !c.is_col_major() || (m > 1 && c.row_stride() != 1) {
        return false;
    }
    let Some((a_data, lda)) = a.try_strided_col_major() else {
        return false;
    };
    let mut jr = 0_usize;
    if m.is_multiple_of(MR)
        && n >= 4
        && alpha == 1.0
        && beta == 0.0
        && lda == m
        && let Some(b_data) = b.try_as_col_major_slice()
        && let Some(out) = c.try_as_col_major_slice_mut()
    {
        overwrite_full_strips(out, a_data, b_data, m, n, a.ncols());
        jr = n / 4 * 4;
    }
    while jr + 4 <= n {
        let Some(cols4) = c.col_slices_4_mut(0, jr, m) else {
            return false;
        };
        direct_col_strip4_avx2_fma(cols4, alpha, beta, a_data, lda, b, jr);
        jr += 4;
    }
    while jr < n {
        let Some(col1) = c.col_slice_mut(0, jr, m) else {
            return false;
        };
        direct_col_strip1_avx2_fma(col1, alpha, beta, a_data, lda, b, jr);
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
                a.transpose(),
                jr,
            );
        }
        jr += 4;
    }

    while jr < n {
        let rem_inc = n - jr;
        let Some(col_dst) = c.col_slice_mut(jr, jr, rem_inc) else {
            return false;
        };
        direct_col_strip1_avx2_fma(col_dst, alpha, beta, &a_data[jr..], lda, a.transpose(), jr);
        jr += 1;
    }
    true
}

#[cfg(test)]
mod tests {
    use crate::blas3::{gemm_scalar_into, syrk_lower_into, syrk_lower_scalar_into};
    use crate::simd::{gemm_dispatch, packing::DIRECT_SMALL_K_MAX, x86_avx2::has_avx2_fma};
    use linearspan_core::{Mat, MatMut, MatRef, Par, Workspace};

    fn assert_same_bits(got: &[f64], expected: &[f64]) {
        assert_eq!(got.len(), expected.len());
        for (i, (&g, &e)) in got.iter().zip(expected).enumerate() {
            if e.is_nan() {
                assert!(g.is_nan(), "offset {i}: expected NaN, got {g}");
            } else {
                assert_eq!(g.to_bits(), e.to_bits(), "offset {i}: {g} != {e}");
            }
        }
    }

    #[test]
    fn direct_gemm_matches_ordered_fma_with_strides_tails_and_extremes() {
        if !has_avx2_fma() {
            return;
        }
        let mut ws = Workspace::new();
        let mut scalar_ws = Workspace::new();
        let depth = DIRECT_SMALL_K_MAX;
        // (m, n, k, leading dimension of A and C, B row stride, B column stride).
        // Include packed and padded columns, transposes, two non-unit strides,
        // a broadcast row, and all possible counts of trailing columns.
        for (m, n, k, ld, rs, cs) in [
            (8, 7, 1, 8, usize::MAX, 1),
            (16, 9, 5, 16, 1, 5),
            (24, 12, depth, 24, 1, depth),
            (15, 6, 7, 19, 9, 1),
            (23, 7, 4, 25, 2, 11),
            (9, 5, 3, 11, 0, 2),
        ] {
            let mut a = vec![f64::NAN; 1 + ld * k];
            let mut b = vec![f64::NAN; 2 + (k - 1) * rs + (n - 1) * cs];
            for p in 0..k {
                for i in 0..m {
                    a[1 + p * ld + i] = ((i * 19 + p * 17) % 31) as f64 / 13.0 - 1.0;
                }
                for j in 0..n {
                    b[1 + p * rs + j * cs] = ((j * 7 + p * 3) % 13) as f64 / 7.0 - 0.5;
                }
            }
            a[1..7].copy_from_slice(&[
                -0.0,
                f64::from_bits(1),
                f64::MAX,
                f64::INFINITY,
                f64::NEG_INFINITY,
                f64::NAN,
            ]);
            let a = MatRef::from_strided_slice(&a[1..], m, k, 1, ld).unwrap();
            let b = MatRef::from_strided_slice(&b[1..], k, n, rs, cs).unwrap();
            for (alpha, beta) in [(1.0, -0.0), (-0.7, 1.0), (1.2, -0.3)] {
                let mut got = vec![123.0; 2 + ld * n];
                for j in 0..n {
                    got[1 + j * ld..1 + j * ld + m].fill(if beta == 0.0 { f64::NAN } else { 0.43 });
                }
                let mut expected = got.clone();
                let c = MatMut::from_strided_slice_mut(&mut got[1..], m, n, 1, ld).unwrap();
                let oracle =
                    MatMut::from_strided_slice_mut(&mut expected[1..], m, n, 1, ld).unwrap();
                // Exercise raw IEEE-754 kernel parity below the public
                // preflight, which rejects these non-finite operands.
                gemm_dispatch(beta, c, alpha, a, b, Par::Seq, &mut ws).unwrap();
                gemm_scalar_into(beta, oracle, alpha, a, b, Par::Seq, &mut scalar_ws).unwrap();
                // Compare the whole backing store, including unaligned guards and padding.
                assert_same_bits(&got, &expected);
                assert_eq!(ws.capacity_bytes(), 0);
            }
        }
    }

    #[test]
    fn direct_syrk_matches_scalar_and_preserves_upper_triangle() {
        if !has_avx2_fma() {
            return;
        }
        let (n, k) = (19, 11);
        let a = Mat::from_fn(n + 2, k, |i, j| ((17 * i + j) % 31) as f64 / 11.0 - 1.0);
        let a = a.as_ref().subrows(1, n).unwrap();
        let mut got = Mat::from_fn(n, n, |i, j| (n * i + j) as f64 / 17.0);
        let mut expected = got.clone();
        let mut ws = Workspace::new();
        syrk_lower_into(-0.3, got.as_mut(), 1.1, a, Par::Seq, &mut ws).unwrap();
        assert_eq!(ws.capacity_bytes(), 0);
        syrk_lower_scalar_into(-0.3, expected.as_mut(), 1.1, a, Par::Seq, &mut ws).unwrap();
        assert_same_bits(
            got.as_ref().as_storage_slice(),
            expected.as_ref().as_storage_slice(),
        );
    }
}
