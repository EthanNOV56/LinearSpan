//! Pure-safe AVX2+FMA streaming, fused pack+check, and vectorized tile epilogue helpers.
//! All functions are called after runtime AVX2 and FMA detection.
#![forbid(unsafe_code)]

use std::arch::x86_64::{
    __m128d, __m256d, __m256i, _mm_fmadd_pd, _mm_mul_pd, _mm_set1_pd, _mm256_add_epi64,
    _mm256_and_si256, _mm256_castpd_si256, _mm256_castpd256_pd128, _mm256_cmpgt_epi64,
    _mm256_extractf128_pd, _mm256_fmadd_pd, _mm256_mul_pd, _mm256_or_si256, _mm256_permute2f128_pd,
    _mm256_set1_epi64x, _mm256_set1_pd, _mm256_setzero_si256, _mm256_testz_si256,
    _mm256_unpackhi_pd, _mm256_unpacklo_pd,
};

use linearspan_core::{MatMut, MatRef, Par};

use super::packing::{
    DirectColumns, KC, MR, NR, cache_blocking, distribute_columns, distribute_strips,
    packed_a_elems, packed_b_elems,
};
use super::x86_avx2::{
    Acc8x6, accumulate_8x6_columns, accumulate_8x6_packed, overwrite_columns, stream_tile,
};
use super::x86_avx2_blas12::ordinary_strips;
use super::x86_avx2_direct::{loadu_pd2, loadu_pd4, storeu_pd2, storeu_pd4};
use crate::products::{END, FIRST, ordinary};

/// With 16-row strips, 12 accumulators leave room for three broadcasts and one A vector.
#[derive(Clone, Copy)]
pub(super) struct StripPanel {
    pub(super) rows: usize,
    pub(super) depth: usize,
    pub(super) lda: usize,
    pub(super) ldb: usize,
    pub(super) ldc: usize,
    pub(super) wide: bool,
    pub(super) serial: bool,
}

/// In-register `4 x 4` transpose of four `__m256d` vectors.
#[inline]
#[target_feature(enable = "avx2,fma")]
pub(super) fn transpose4(v: [__m256d; 4]) -> [__m256d; 4] {
    let t0 = _mm256_unpacklo_pd(v[0], v[1]);
    let t1 = _mm256_unpackhi_pd(v[0], v[1]);
    let t2 = _mm256_unpacklo_pd(v[2], v[3]);
    let t3 = _mm256_unpackhi_pd(v[2], v[3]);
    [
        _mm256_permute2f128_pd::<0x20>(t0, t2),
        _mm256_permute2f128_pd::<0x20>(t1, t3),
        _mm256_permute2f128_pd::<0x31>(t0, t2),
        _mm256_permute2f128_pd::<0x31>(t1, t3),
    ]
}

/// In-register transpose of `6` column vectors (`4` rows each) into `4` contiguous `6`-element
/// row pairs `(__m256d, __m128d)`.
#[inline]
#[target_feature(enable = "avx2,fma")]
pub(super) fn transpose_4x6_half(
    col0: __m256d,
    col1: __m256d,
    col2: __m256d,
    col3: __m256d,
    col4: __m256d,
    col5: __m256d,
) -> [(__m256d, __m128d); 4] {
    let t0 = _mm256_unpacklo_pd(col0, col1);
    let t1 = _mm256_unpackhi_pd(col0, col1);
    let t2 = _mm256_unpacklo_pd(col2, col3);
    let t3 = _mm256_unpackhi_pd(col2, col3);

    let r0_4 = _mm256_permute2f128_pd::<0x20>(t0, t2);
    let r1_4 = _mm256_permute2f128_pd::<0x20>(t1, t3);
    let r2_4 = _mm256_permute2f128_pd::<0x31>(t0, t2);
    let r3_4 = _mm256_permute2f128_pd::<0x31>(t1, t3);

    let u0 = _mm256_unpacklo_pd(col4, col5);
    let u1 = _mm256_unpackhi_pd(col4, col5);

    let r0_2 = _mm256_castpd256_pd128(u0);
    let r1_2 = _mm256_castpd256_pd128(u1);
    let r2_2 = _mm256_extractf128_pd::<1>(u0);
    let r3_2 = _mm256_extractf128_pd::<1>(u1);

    [(r0_4, r0_2), (r1_4, r1_2), (r2_4, r2_2), (r3_4, r3_2)]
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
pub(super) fn commit_col4_avx2(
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
pub(super) fn commit_col2_avx2(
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

/// Vectorized row-major writeback of a single `6`-column row `(left4, right2)` into `row_slice`.
#[inline]
#[target_feature(enable = "avx2,fma")]
#[allow(
    clippy::too_many_arguments,
    reason = "Internal register-level vector epilogue keeps broadcast constants in registers."
)]
fn commit_row6_avx2(
    row_slice: &mut [f64],
    left4: __m256d,
    right2: __m128d,
    alpha_v4: __m256d,
    beta_v4: __m256d,
    alpha_v2: __m128d,
    beta_v2: __m128d,
    beta: f64,
    first_k: bool,
) {
    let (head, tail) = row_slice[..NR].split_at_mut(4);
    let (c4, _) = head.as_chunks_mut::<4>();
    let (c2, _) = tail.as_chunks_mut::<2>();
    if first_k && beta == 0.0 {
        storeu_pd4(&mut c4[0], _mm256_mul_pd(alpha_v4, left4));
        storeu_pd2(&mut c2[0], _mm_mul_pd(alpha_v2, right2));
    } else if first_k && beta != 1.0 {
        let old4 = loadu_pd4(&c4[0]);
        let old2 = loadu_pd2(&c2[0]);
        storeu_pd4(
            &mut c4[0],
            _mm256_fmadd_pd(alpha_v4, left4, _mm256_mul_pd(beta_v4, old4)),
        );
        storeu_pd2(
            &mut c2[0],
            _mm_fmadd_pd(alpha_v2, right2, _mm_mul_pd(beta_v2, old2)),
        );
    } else {
        let old4 = loadu_pd4(&c4[0]);
        let old2 = loadu_pd2(&c2[0]);
        storeu_pd4(&mut c4[0], _mm256_fmadd_pd(alpha_v4, left4, old4));
        storeu_pd2(&mut c2[0], _mm_fmadd_pd(alpha_v2, right2, old2));
    }
}

/// Commit a `(mr_tile x nr_tile)` (`<= 8 x 6`) accumulator tile into `c[i_base.., j_base..]`
/// with zero `submatrix_mut` overhead on both packed and strided column-major / row-major views.
/// The slow remainder/row-major/strided fallback is outlined so the hot `8 x 6` col-major path
/// always inlines without spilling the 12-YMM `Acc8x6` tile to the stack.
#[inline]
#[target_feature(enable = "avx2,fma")]
#[allow(
    clippy::too_many_arguments,
    reason = "Internal microkernel epilogue avoids extra struct indirection in hot loops."
)]
pub(super) fn commit_tile_rect_8x6(
    c: &mut MatMut<'_, f64>,
    i_base: usize,
    j_base: usize,
    mr_tile: usize,
    nr_tile: usize,
    acc: Acc8x6,
    alpha: f64,
    beta: f64,
    first_k: bool,
) {
    if mr_tile == MR
        && nr_tile == NR
        && let Some(cols6) = c.col_slices_6_mut(i_base, j_base, MR)
    {
        let alpha_v4 = _mm256_set1_pd(alpha);
        let beta_v4 = _mm256_set1_pd(beta);
        let cols_ymm = [
            (acc.c00, acc.c10),
            (acc.c01, acc.c11),
            (acc.c02, acc.c12),
            (acc.c03, acc.c13),
            (acc.c04, acc.c14),
            (acc.c05, acc.c15),
        ];
        for (col_s, &(top, bot)) in cols6.into_iter().zip(cols_ymm.iter()) {
            commit_col8_avx2(col_s, top, bot, alpha_v4, beta_v4, beta, first_k);
        }
        return;
    }
    commit_tile_rect_8x6_slow(
        c, i_base, j_base, mr_tile, nr_tile, acc, alpha, beta, first_k,
    );
}

#[inline(never)]
#[target_feature(enable = "avx2,fma")]
#[allow(
    clippy::too_many_arguments,
    reason = "Outlined fallback keeps hot 8x6 col-major epilogue compact and register-resident."
)]
fn commit_tile_rect_8x6_slow(
    c: &mut MatMut<'_, f64>,
    i_base: usize,
    j_base: usize,
    mr_tile: usize,
    nr_tile: usize,
    acc: Acc8x6,
    alpha: f64,
    beta: f64,
    first_k: bool,
) {
    if mr_tile == MR {
        let alpha_v4 = _mm256_set1_pd(alpha);
        let beta_v4 = _mm256_set1_pd(beta);
        let cols_ymm = [
            (acc.c00, acc.c10),
            (acc.c01, acc.c11),
            (acc.c02, acc.c12),
            (acc.c03, acc.c13),
            (acc.c04, acc.c14),
            (acc.c05, acc.c15),
        ];
        if nr_tile == NR {
            if let Some(rows8) = c.row_slices_8_mut(i_base, j_base, NR) {
                let alpha_v2 = _mm_set1_pd(alpha);
                let beta_v2 = _mm_set1_pd(beta);
                let top_rows =
                    transpose_4x6_half(acc.c00, acc.c01, acc.c02, acc.c03, acc.c04, acc.c05);
                let bot_rows =
                    transpose_4x6_half(acc.c10, acc.c11, acc.c12, acc.c13, acc.c14, acc.c15);
                for (row_s, &(l4, r2)) in rows8
                    .into_iter()
                    .zip(top_rows.iter().chain(bot_rows.iter()))
                {
                    commit_row6_avx2(
                        row_s, l4, r2, alpha_v4, beta_v4, alpha_v2, beta_v2, beta, first_k,
                    );
                }
                return;
            }
        } else if c.is_col_major() && c.row_stride() == 1 {
            let mut all_ok = true;
            for (dj, &(top, bot)) in cols_ymm.iter().enumerate().take(nr_tile) {
                if let Some(col_s) = c.col_slice_mut(i_base, j_base + dj, MR) {
                    commit_col8_avx2(col_s, top, bot, alpha_v4, beta_v4, beta, first_k);
                } else {
                    all_ok = false;
                    break;
                }
            }
            if all_ok {
                return;
            }
        }
    }

    // Bottom-edge row remainder (`mr_tile < 8`) or arbitrary non-unit-strided fallback.
    let cols = acc.to_cols();
    if c.is_col_major() && (c.row_stride() == 1 || mr_tile == 1) {
        for (dj, col_vals) in cols.iter().enumerate().take(nr_tile) {
            if let Some(col_s) = c.col_slice_mut(i_base, j_base + dj, mr_tile) {
                for (slot, &val) in col_s.iter_mut().zip(col_vals.iter()) {
                    commit_scalar_entry(slot, val, alpha, beta, first_k);
                }
            } else {
                for (di, &val) in col_vals.iter().enumerate().take(mr_tile) {
                    commit_scalar_entry(
                        &mut c[(i_base + di, j_base + dj)],
                        val,
                        alpha,
                        beta,
                        first_k,
                    );
                }
            }
        }
        return;
    }

    for (dj, col_vals) in cols.iter().enumerate().take(nr_tile) {
        for (di, &val) in col_vals.iter().enumerate().take(mr_tile) {
            commit_scalar_entry(
                &mut c[(i_base + di, j_base + dj)],
                val,
                alpha,
                beta,
                first_k,
            );
        }
    }
}

/// Commit only the lower-triangle (`global_i >= global_j`) entries of an `8 x 6` accumulator
/// tile into `c[i_base.., j_base..]`. Strictly-below-diagonal tiles delegate directly to
/// [`commit_tile_rect_8x6`] for full vectorized writeback.
#[inline]
#[target_feature(enable = "avx2,fma")]
#[allow(
    clippy::too_many_arguments,
    reason = "Internal lower-triangle microkernel epilogue avoids extra struct allocation."
)]
pub(super) fn commit_tile_lower_8x6(
    c: &mut MatMut<'_, f64>,
    i_base: usize,
    j_base: usize,
    row_offset: usize,
    col_offset: usize,
    mr_tile: usize,
    nr_tile: usize,
    acc: Acc8x6,
    alpha: f64,
    beta: f64,
    first_k: bool,
) {
    let gi0 = row_offset + i_base;
    let gj0 = col_offset + j_base;
    if gi0 >= gj0 + nr_tile - 1 {
        commit_tile_rect_8x6(
            c, i_base, j_base, mr_tile, nr_tile, acc, alpha, beta, first_k,
        );
        return;
    }
    let cols = acc.to_cols();
    if c.is_col_major() && (c.row_stride() == 1 || mr_tile == 1) {
        for (dj, col_vals) in cols.iter().enumerate().take(nr_tile) {
            let gj = gj0 + dj;
            if let Some(col_s) = c.col_slice_mut(i_base, j_base + dj, mr_tile) {
                for (di, (slot, &val)) in col_s.iter_mut().zip(col_vals.iter()).enumerate() {
                    if gi0 + di >= gj {
                        commit_scalar_entry(slot, val, alpha, beta, first_k);
                    }
                }
                continue;
            }
            for (di, &val) in col_vals.iter().enumerate().take(mr_tile) {
                if gi0 + di >= gj {
                    commit_scalar_entry(
                        &mut c[(i_base + di, j_base + dj)],
                        val,
                        alpha,
                        beta,
                        first_k,
                    );
                }
            }
        }
        return;
    }
    for (dj, col_vals) in cols.iter().enumerate().take(nr_tile) {
        let gj = gj0 + dj;
        for (di, &val) in col_vals.iter().enumerate().take(mr_tile) {
            if gi0 + di >= gj {
                commit_scalar_entry(
                    &mut c[(i_base + di, j_base + dj)],
                    val,
                    alpha,
                    beta,
                    first_k,
                );
            }
        }
    }
}

/// Shift biased exponents `[767, 1279)` onto `[0, 512)` and accumulate OR flags.
/// If bits 9 and 10 of every lane stay zero, every lane is guaranteed finite and
/// strictly inside `[FIRST, END)` with zero false positives.
#[inline]
#[target_feature(enable = "avx2,fma")]
fn accum_ordinary(flag: __m256i, v: __m256d) -> __m256i {
    let bits = _mm256_castpd_si256(v);
    let shifted = _mm256_add_epi64(bits, _mm256_set1_epi64x(-(767 << 52)));
    _mm256_or_si256(flag, shifted)
}

/// Exact AVX2 check matching `crate::products::ordinary` bit-for-bit on a contiguous
/// hot packed slice (accepting `±0.0` and `[FIRST, END)`, rejecting subnormals, huge
/// finite magnitudes, `±Inf`, and `NaN`).
#[inline(never)]
#[target_feature(enable = "avx2,fma")]
fn full_range_check_avx2(values: &[f64]) -> bool {
    let mut bad = _mm256_setzero_si256();
    let (blocks, tail) = values.as_chunks::<16>();
    let mask_abs = _mm256_set1_epi64x(i64::MAX);
    let end_m1 = _mm256_set1_epi64x((END - 1) as i64);
    let first = _mm256_set1_epi64x(FIRST as i64);
    let zero = _mm256_setzero_si256();
    for block in blocks {
        let mut hits = zero;
        for lanes in block.as_chunks::<4>().0 {
            let bits = _mm256_castpd_si256(loadu_pd4(lanes));
            let mag = _mm256_and_si256(bits, mask_abs);
            let hi = _mm256_cmpgt_epi64(mag, end_m1);
            let lo = _mm256_cmpgt_epi64(first, mag);
            let nonzero = _mm256_cmpgt_epi64(mag, zero);
            let failed = _mm256_or_si256(hi, _mm256_and_si256(lo, nonzero));
            hits = _mm256_or_si256(hits, failed);
        }
        bad = _mm256_or_si256(bad, hits);
    }
    _mm256_testz_si256(bad, bad) != 0 && tail.iter().all(|&x| ordinary(x))
}

#[inline]
#[target_feature(enable = "avx2,fma")]
fn check_flag_or_packed(flag: __m256i, packed: &[f64]) -> bool {
    _mm256_testz_si256(flag, _mm256_set1_epi64x(0x600 << 52)) != 0 || full_range_check_avx2(packed)
}

/// AVX2-vectorized `A` panel packing (`MR = 8` strips) with optional fused ordinary-range check.
/// Returns `true` when `CHECK == false` or when every active entry of `a[r0..r0+mc, k0..k0+kc]`
/// satisfies `crate::products::ordinary`.
#[inline(never)]
#[target_feature(enable = "avx2,fma")]
pub(super) fn pack_a_panel_avx2<const CHECK: bool>(
    a: MatRef<'_, f64>,
    r0: usize,
    mc: usize,
    k0: usize,
    kc: usize,
    dst: &mut [f64],
) -> bool {
    let total = packed_a_elems(mc, kc);
    let step = MR * kc;
    let mut flag0 = _mm256_setzero_si256();
    let mut flag1 = _mm256_setzero_si256();
    let mut scalar_ok = true;

    if let Some((data, lda)) = a.try_strided_col_major() {
        let mut ir = 0_usize;
        let mut off = 0_usize;
        while ir + MR <= mc {
            let row = r0 + ir;
            let strip = &mut dst[off..off + step];
            for (p, chunk) in strip.as_chunks_mut::<MR>().0.iter_mut().enumerate() {
                let col_off = (k0 + p) * lda + row;
                let (src, _) = data[col_off..col_off + MR].as_chunks::<4>();
                let (out, _) = chunk.as_chunks_mut::<4>();
                let v0 = loadu_pd4(&src[0]);
                let v1 = loadu_pd4(&src[1]);
                if CHECK {
                    flag0 = accum_ordinary(flag0, v0);
                    flag1 = accum_ordinary(flag1, v1);
                }
                storeu_pd4(&mut out[0], v0);
                storeu_pd4(&mut out[1], v1);
            }
            ir += MR;
            off += step;
        }
        if ir < mc {
            let mr_rem = mc - ir;
            let row = r0 + ir;
            let strip = &mut dst[off..off + step];
            for (p, chunk) in strip.as_chunks_mut::<MR>().0.iter_mut().enumerate() {
                let col_off = (k0 + p) * lda + row;
                let src = &data[col_off..col_off + mr_rem];
                chunk[..mr_rem].copy_from_slice(src);
                chunk[mr_rem..].fill(0.0);
                if CHECK {
                    for &v in src {
                        scalar_ok &= ordinary(v);
                    }
                }
            }
        }
    } else if let Some((data, lda)) = a.try_strided_row_major() {
        let mut ir = 0_usize;
        let mut off = 0_usize;
        while ir + MR <= mc {
            let row = r0 + ir;
            let base = row * lda + k0;
            let s0 = &data[base..base + kc];
            let s1 = &data[base + lda..base + lda + kc];
            let s2 = &data[base + 2 * lda..base + 2 * lda + kc];
            let s3 = &data[base + 3 * lda..base + 3 * lda + kc];
            let s4 = &data[base + 4 * lda..base + 4 * lda + kc];
            let s5 = &data[base + 5 * lda..base + 5 * lda + kc];
            let s6 = &data[base + 6 * lda..base + 6 * lda + kc];
            let s7 = &data[base + 7 * lda..base + 7 * lda + kc];
            let chunks = dst[off..off + step].as_chunks_mut::<MR>().0;
            let kc4 = kc / 4 * 4;
            let mut p = 0_usize;
            while p < kc4 {
                let v0 = loadu_pd4(&s0[p..p + 4].as_chunks::<4>().0[0]);
                let v1 = loadu_pd4(&s1[p..p + 4].as_chunks::<4>().0[0]);
                let v2 = loadu_pd4(&s2[p..p + 4].as_chunks::<4>().0[0]);
                let v3 = loadu_pd4(&s3[p..p + 4].as_chunks::<4>().0[0]);
                let v4 = loadu_pd4(&s4[p..p + 4].as_chunks::<4>().0[0]);
                let v5 = loadu_pd4(&s5[p..p + 4].as_chunks::<4>().0[0]);
                let v6 = loadu_pd4(&s6[p..p + 4].as_chunks::<4>().0[0]);
                let v7 = loadu_pd4(&s7[p..p + 4].as_chunks::<4>().0[0]);
                if CHECK {
                    flag0 = accum_ordinary(flag0, v0);
                    flag1 = accum_ordinary(flag1, v1);
                    flag0 = accum_ordinary(flag0, v2);
                    flag1 = accum_ordinary(flag1, v3);
                    flag0 = accum_ordinary(flag0, v4);
                    flag1 = accum_ordinary(flag1, v5);
                    flag0 = accum_ordinary(flag0, v6);
                    flag1 = accum_ordinary(flag1, v7);
                }
                let top = transpose4([v0, v1, v2, v3]);
                let bot = transpose4([v4, v5, v6, v7]);
                for q in 0..4 {
                    let (out, _) = chunks[p + q].as_chunks_mut::<4>();
                    storeu_pd4(&mut out[0], top[q]);
                    storeu_pd4(&mut out[1], bot[q]);
                }
                p += 4;
            }
            for p in kc4..kc {
                let vals = [s0[p], s1[p], s2[p], s3[p], s4[p], s5[p], s6[p], s7[p]];
                chunks[p] = vals;
                if CHECK {
                    for v in vals {
                        scalar_ok &= ordinary(v);
                    }
                }
            }
            ir += MR;
            off += step;
        }
        if ir < mc {
            let mr_rem = mc - ir;
            let strip = &mut dst[off..off + step];
            strip.fill(0.0);
            let chunks = strip.as_chunks_mut::<MR>().0;
            for d in 0..mr_rem {
                let row_s = &data[(r0 + ir + d) * lda + k0..(r0 + ir + d) * lda + k0 + kc];
                for (chunk, &val) in chunks.iter_mut().zip(row_s.iter()) {
                    chunk[d] = val;
                    if CHECK {
                        scalar_ok &= ordinary(val);
                    }
                }
            }
        }
    } else {
        let mut ir = 0_usize;
        let mut off = 0_usize;
        while ir < mc {
            let mr_rem = (mc - ir).min(MR);
            let strip = &mut dst[off..off + step];
            for (p, chunk) in strip.as_chunks_mut::<MR>().0.iter_mut().enumerate() {
                let kp = k0 + p;
                for (d, slot) in chunk.iter_mut().enumerate() {
                    if d < mr_rem {
                        let v = a[(r0 + ir + d, kp)];
                        *slot = v;
                        if CHECK {
                            scalar_ok &= ordinary(v);
                        }
                    } else {
                        *slot = 0.0;
                    }
                }
            }
            ir += MR;
            off += step;
        }
    }

    if !CHECK {
        return true;
    }
    scalar_ok && check_flag_or_packed(_mm256_or_si256(flag0, flag1), &dst[..total])
}

/// AVX2-vectorized `B` panel packing (`NR = 6` strips) with optional fused ordinary-range check.
/// Returns `true` when `CHECK == false` or when every active entry of `b[k0..k0+kc, c0..c0+nc]`
/// satisfies `crate::products::ordinary`.
#[inline(never)]
#[target_feature(enable = "avx2,fma")]
pub(super) fn pack_b_panel_avx2<const CHECK: bool>(
    b: MatRef<'_, f64>,
    k0: usize,
    kc: usize,
    c0: usize,
    nc: usize,
    dst: &mut [f64],
) -> bool {
    let total = packed_b_elems(nc, kc);
    let step = NR * kc;
    let mut flag0 = _mm256_setzero_si256();
    let mut flag1 = _mm256_setzero_si256();
    let mut scalar_ok = true;

    if let Some((data, ldb)) = b.try_strided_col_major() {
        let mut jr = 0_usize;
        let mut off = 0_usize;
        while jr + NR <= nc {
            let col = c0 + jr;
            let base = col * ldb + k0;
            let s0 = &data[base..base + kc];
            let s1 = &data[base + ldb..base + ldb + kc];
            let s2 = &data[base + 2 * ldb..base + 2 * ldb + kc];
            let s3 = &data[base + 3 * ldb..base + 3 * ldb + kc];
            let s4 = &data[base + 4 * ldb..base + 4 * ldb + kc];
            let s5 = &data[base + 5 * ldb..base + 5 * ldb + kc];
            let chunks = dst[off..off + step].as_chunks_mut::<NR>().0;
            let kc4 = kc / 4 * 4;
            let mut p = 0_usize;
            while p < kc4 {
                let v0 = loadu_pd4(&s0[p..p + 4].as_chunks::<4>().0[0]);
                let v1 = loadu_pd4(&s1[p..p + 4].as_chunks::<4>().0[0]);
                let v2 = loadu_pd4(&s2[p..p + 4].as_chunks::<4>().0[0]);
                let v3 = loadu_pd4(&s3[p..p + 4].as_chunks::<4>().0[0]);
                let v4 = loadu_pd4(&s4[p..p + 4].as_chunks::<4>().0[0]);
                let v5 = loadu_pd4(&s5[p..p + 4].as_chunks::<4>().0[0]);
                if CHECK {
                    flag0 = accum_ordinary(flag0, v0);
                    flag1 = accum_ordinary(flag1, v1);
                    flag0 = accum_ordinary(flag0, v2);
                    flag1 = accum_ordinary(flag1, v3);
                    flag0 = accum_ordinary(flag0, v4);
                    flag1 = accum_ordinary(flag1, v5);
                }
                let rows = transpose_4x6_half(v0, v1, v2, v3, v4, v5);
                for (q, &(r4, r2)) in rows.iter().enumerate() {
                    let (head, tail) = chunks[p + q].split_at_mut(4);
                    storeu_pd4(&mut head.as_chunks_mut::<4>().0[0], r4);
                    storeu_pd2(&mut tail.as_chunks_mut::<2>().0[0], r2);
                }
                p += 4;
            }
            for p in kc4..kc {
                let vals = [s0[p], s1[p], s2[p], s3[p], s4[p], s5[p]];
                chunks[p] = vals;
                if CHECK {
                    for v in vals {
                        scalar_ok &= ordinary(v);
                    }
                }
            }
            jr += NR;
            off += step;
        }
        if jr < nc {
            let nr_rem = nc - jr;
            let strip = &mut dst[off..off + step];
            strip.fill(0.0);
            let chunks = strip.as_chunks_mut::<NR>().0;
            for d in 0..nr_rem {
                let col_s = &data[(c0 + jr + d) * ldb + k0..(c0 + jr + d) * ldb + k0 + kc];
                for (chunk, &val) in chunks.iter_mut().zip(col_s.iter()) {
                    chunk[d] = val;
                    if CHECK {
                        scalar_ok &= ordinary(val);
                    }
                }
            }
        }
    } else if let Some((data, ldb)) = b.try_strided_row_major() {
        let mut jr = 0_usize;
        let mut off = 0_usize;
        while jr + NR <= nc {
            let col = c0 + jr;
            let strip = &mut dst[off..off + step];
            for (p, chunk) in strip.as_chunks_mut::<NR>().0.iter_mut().enumerate() {
                let row_off = (k0 + p) * ldb + col;
                let src = &data[row_off..row_off + NR];
                let v4 = loadu_pd4(&src[..4].as_chunks::<4>().0[0]);
                let v2 = loadu_pd2(&src[4..6].as_chunks::<2>().0[0]);
                if CHECK {
                    flag0 = accum_ordinary(flag0, v4);
                    scalar_ok &= ordinary(src[4]) & ordinary(src[5]);
                }
                let (head, tail) = chunk.split_at_mut(4);
                storeu_pd4(&mut head.as_chunks_mut::<4>().0[0], v4);
                storeu_pd2(&mut tail.as_chunks_mut::<2>().0[0], v2);
            }
            jr += NR;
            off += step;
        }
        if jr < nc {
            let nr_rem = nc - jr;
            let col = c0 + jr;
            let strip = &mut dst[off..off + step];
            for (p, chunk) in strip.as_chunks_mut::<NR>().0.iter_mut().enumerate() {
                let row_off = (k0 + p) * ldb + col;
                let src = &data[row_off..row_off + nr_rem];
                chunk[..nr_rem].copy_from_slice(src);
                chunk[nr_rem..].fill(0.0);
                if CHECK {
                    for &v in src {
                        scalar_ok &= ordinary(v);
                    }
                }
            }
        }
    } else {
        let mut jr = 0_usize;
        let mut off = 0_usize;
        while jr < nc {
            let nr_rem = (nc - jr).min(NR);
            let strip = &mut dst[off..off + step];
            for (p, chunk) in strip.as_chunks_mut::<NR>().0.iter_mut().enumerate() {
                let kp = k0 + p;
                for (d, slot) in chunk.iter_mut().enumerate() {
                    if d < nr_rem {
                        let v = b[(kp, c0 + jr + d)];
                        *slot = v;
                        if CHECK {
                            scalar_ok &= ordinary(v);
                        }
                    } else {
                        *slot = 0.0;
                    }
                }
            }
            jr += NR;
            off += step;
        }
    }

    if !CHECK {
        return true;
    }
    scalar_ok && check_flag_or_packed(_mm256_or_si256(flag0, flag1), &dst[..total])
}

/// AVX2 16-row strip packing matching `packing::pack_overwrite_strips`, with optional fused
/// ordinary-range check. Both sequential and parallel modes use identical strip layouts.
#[target_feature(enable = "avx2,fma")]
pub(super) fn pack_overwrite_strips_avx2<const CHECK: bool>(
    packed: &mut [f64],
    a: &[f64],
    lda: usize,
    depth: usize,
    par: Par,
    count: usize,
) -> bool {
    let span = 16 * depth;
    if count == 1 {
        let mut flag0 = _mm256_setzero_si256();
        let mut flag1 = _mm256_setzero_si256();
        const WIDTH: usize = 32;
        for head in (0..depth).step_by(WIDTH) {
            let end = (head + WIDTH).min(depth);
            for (strip, out) in packed.chunks_exact_mut(span).enumerate() {
                let lanes = out.as_chunks_mut::<MR>().0;
                for p in head..end {
                    let start = p * lda + strip * 16;
                    let col = a[start..start + 16].as_chunks::<4>().0;
                    let v0 = loadu_pd4(&col[0]);
                    let v1 = loadu_pd4(&col[1]);
                    let v2 = loadu_pd4(&col[2]);
                    let v3 = loadu_pd4(&col[3]);
                    if CHECK {
                        flag0 = accum_ordinary(flag0, v0);
                        flag1 = accum_ordinary(flag1, v1);
                        flag0 = accum_ordinary(flag0, v2);
                        flag1 = accum_ordinary(flag1, v3);
                    }
                    let dst0 = lanes[p].as_chunks_mut::<4>().0;
                    storeu_pd4(&mut dst0[0], v0);
                    storeu_pd4(&mut dst0[1], v1);
                    let dst1 = lanes[depth + p].as_chunks_mut::<4>().0;
                    storeu_pd4(&mut dst1[0], v2);
                    storeu_pd4(&mut dst1[1], v3);
                }
            }
        }
        return !CHECK || check_flag_or_packed(_mm256_or_si256(flag0, flag1), packed);
    }

    use std::sync::atomic::{AtomicBool, Ordering};
    let clean = AtomicBool::new(true);
    distribute_strips(packed, span, par, count, |out, strip| {
        let ok = pack_one_overwrite_strip::<CHECK>(out, a, lda, depth, strip);
        if CHECK && !ok {
            clean.store(false, Ordering::Relaxed);
        }
    });
    !CHECK || clean.load(Ordering::Relaxed)
}

#[inline]
#[target_feature(enable = "avx2,fma")]
fn pack_one_overwrite_strip<const CHECK: bool>(
    out: &mut [f64],
    a: &[f64],
    lda: usize,
    depth: usize,
    strip: usize,
) -> bool {
    let mut flag0 = _mm256_setzero_si256();
    let mut flag1 = _mm256_setzero_si256();
    let lanes = out.as_chunks_mut::<MR>().0;
    for p in 0..depth {
        let start = p * lda + strip * 16;
        let col = a[start..start + 16].as_chunks::<4>().0;
        let v0 = loadu_pd4(&col[0]);
        let v1 = loadu_pd4(&col[1]);
        let v2 = loadu_pd4(&col[2]);
        let v3 = loadu_pd4(&col[3]);
        if CHECK {
            flag0 = accum_ordinary(flag0, v0);
            flag1 = accum_ordinary(flag1, v1);
            flag0 = accum_ordinary(flag0, v2);
            flag1 = accum_ordinary(flag1, v3);
        }
        let dst0 = lanes[p].as_chunks_mut::<4>().0;
        storeu_pd4(&mut dst0[0], v0);
        storeu_pd4(&mut dst0[1], v1);
        let dst1 = lanes[depth + p].as_chunks_mut::<4>().0;
        storeu_pd4(&mut dst1[0], v2);
        storeu_pd4(&mut dst1[1], v3);
    }
    !CHECK || check_flag_or_packed(_mm256_or_si256(flag0, flag1), out)
}

/// Fast ordinary-range check for a matrix view, including thin remainder panels (`< 64`
/// entries) that fall below `scan_fast_path`'s size threshold.
#[inline]
pub(super) fn is_ordinary_mat_fast(a: MatRef<'_, f64>) -> bool {
    if a.is_empty() {
        return true;
    }
    if crate::simd::scan_fast_path::<true>(a, false) {
        return true;
    }
    if a.nrows().saturating_mul(a.ncols()) < 64 {
        for j in 0..a.ncols() {
            for i in 0..a.nrows() {
                if !ordinary(a[(i, j)]) {
                    return false;
                }
            }
        }
        return true;
    }
    false
}

/// Parallel ordinary-range check over up to three remaining un-packed matrix regions in ONE
/// barrier pass (eliminating per-region barrier overhead on multi-thread GEMM).
#[cfg(feature = "rayon")]
fn are_ordinary_regions_par(regions: &[MatRef<'_, f64>], par: Par, count: usize) -> bool {
    let total: usize = regions
        .iter()
        .map(|r| r.nrows().saturating_mul(r.ncols()))
        .sum();
    if total == 0 {
        return true;
    }
    if count <= 1 || total < 16_384 {
        return regions.iter().all(|&r| is_ordinary_mat_fast(r));
    }
    use std::sync::atomic::{AtomicBool, Ordering};
    let clean = AtomicBool::new(true);
    linearspan_core::execute_chunks(par, count, 1, |start, end| {
        for &mat in regions {
            if mat.is_empty() {
                continue;
            }
            let x = if mat.is_row_major() {
                mat.transpose()
            } else {
                mat
            };
            let ncols = x.ncols();
            let width = ncols / count;
            let extra = ncols % count;
            let offset = |i: usize| width * i + i.min(extra);
            let lo = offset(start);
            let hi = offset(end);
            if lo < hi && !x.subcols(lo, hi - lo).is_ok_and(is_ordinary_mat_fast) {
                clean.store(false, Ordering::Relaxed);
                return;
            }
        }
    });
    clean.load(Ordering::Relaxed)
}

/// Sequential BLIS packed GEMM with fused pack+check on the first `A` and `B` panels.
/// Certifies 100% of `A`, `B`, and active `C` BEFORE the very first write to `C`.
/// Returns `false` (leaving `C` untouched) if any entry is non-ordinary or unsupported.
#[target_feature(enable = "avx2,fma")]
#[allow(
    clippy::too_many_arguments,
    reason = "Internal fused BLIS driver keeps hot parameters in registers with zero allocation."
)]
pub(super) fn gemm_slab_packed_checked_avx2(
    beta: f64,
    mut c: MatMut<'_, f64>,
    alpha: f64,
    a: MatRef<'_, f64>,
    b: MatRef<'_, f64>,
    scratch: &mut [f64],
    direct: Option<DirectColumns<'_>>,
) -> bool {
    let (m, n, k) = (c.nrows(), c.ncols(), a.ncols());
    let (mc_cap, nc_cap) = cache_blocking();
    let left = direct.and_then(|d| d.left);
    let max_mc = if left.is_none() { m.min(mc_cap) } else { 0 };
    let max_nc = if direct.is_none() { n.min(nc_cap) } else { 0 };
    let max_kc = k.min(KC);
    let (pack_a, rest) = scratch.split_at_mut(packed_a_elems(max_mc, max_kc));
    let pack_b = &mut rest[..packed_b_elems(max_nc, max_kc)];

    // 1. Pack & verify panel (0, 0) of B and A, then verify any remaining regions + active C
    //    strictly BEFORE any write to C.
    let nc0 = n.min(nc_cap);
    let kc0 = k.min(KC);
    let mc0 = m.min(mc_cap);

    if direct.is_none() {
        if !pack_b_panel_avx2::<true>(b, 0, kc0, 0, nc0, pack_b) {
            return false;
        }
        if nc0 < n
            && !b
                .submatrix(0, nc0, kc0, n - nc0)
                .is_ok_and(is_ordinary_mat_fast)
        {
            return false;
        }
        if kc0 < k
            && !b
                .submatrix(kc0, 0, k - kc0, n)
                .is_ok_and(is_ordinary_mat_fast)
        {
            return false;
        }
    } else if !is_ordinary_mat_fast(b) {
        return false;
    }

    if left.is_none() {
        let pa_used = packed_a_elems(mc0, kc0);
        if !pack_a_panel_avx2::<true>(a, 0, mc0, 0, kc0, &mut pack_a[..pa_used]) {
            return false;
        }
        if mc0 < m
            && !a
                .submatrix(mc0, 0, m - mc0, kc0)
                .is_ok_and(is_ordinary_mat_fast)
        {
            return false;
        }
        if kc0 < k
            && !a
                .submatrix(0, kc0, m, k - kc0)
                .is_ok_and(is_ordinary_mat_fast)
        {
            return false;
        }
    } else if !is_ordinary_mat_fast(a) {
        return false;
    }

    if beta != 0.0 && !is_ordinary_mat_fast(c.as_ref()) {
        return false;
    }

    // 2. All active operands are certified ordinary; panel (0, 0) of A and B is already packed.
    let mut j0 = 0_usize;
    while j0 < n {
        let nc = (n - j0).min(nc_cap);
        let mut p0 = 0_usize;
        while p0 < k {
            let kc = (k - p0).min(KC);
            let first_k = p0 == 0;
            if direct.is_none() && !(j0 == 0 && p0 == 0) {
                pack_b_panel_avx2::<false>(b, p0, kc, j0, nc, pack_b);
            }

            let mut i0 = 0_usize;
            while i0 < m {
                let mc = (m - i0).min(mc_cap);
                let pa_used = if left.is_some() {
                    0
                } else {
                    packed_a_elems(mc, kc)
                };
                let pack_a_mc = &mut pack_a[..pa_used];
                if left.is_none() && !(j0 == 0 && p0 == 0 && i0 == 0) {
                    pack_a_panel_avx2::<false>(a, i0, mc, p0, kc, pack_a_mc);
                }

                let b_step = NR * kc;
                let a_step = MR * kc;
                for jr in (0..nc).step_by(NR) {
                    let nr_tile = (nc - jr).min(NR);
                    let cols = direct.map(|d| d.columns(j0 + jr, nr_tile, p0, kc));
                    for ir in (0..mc).step_by(MR) {
                        let mr_tile = (mc - ir).min(MR);
                        let acc = if let Some(columns) = cols {
                            let (rows, step) = if let Some((data, step)) = left {
                                (&data[p0 * step + (i0 + ir) / MR..], step)
                            } else {
                                (pack_a_mc[ir * kc..].as_chunks::<MR>().0, 1)
                            };
                            accumulate_8x6_columns::<false>(rows, step, columns)
                        } else {
                            let pa = &pack_a_mc[ir * kc..ir * kc + a_step];
                            let pb = &pack_b[jr * kc..jr * kc + b_step];
                            accumulate_8x6_packed(Acc8x6::zero(), pa, pb)
                        };
                        commit_tile_rect_8x6(
                            &mut c,
                            i0 + ir,
                            j0 + jr,
                            mr_tile,
                            nr_tile,
                            acc,
                            alpha,
                            beta,
                            first_k,
                        );
                    }
                }
                i0 += mc;
            }
            p0 += kc;
        }
        j0 += nc;
    }
    true
}

/// Fused pack+check driver for packed `overwrite_full_rows` (`alpha == 1, beta == 0`,
/// `m % 16 == 0`, col-major `A` and `B`, contiguous `C`). Packs panel `(p0 = 0, row = 0)`
/// of `A` with fused ordinary checking and verifies any remaining `A` + `B` before writing `C`.
#[target_feature(enable = "avx2,fma")]
#[allow(
    clippy::too_many_arguments,
    reason = "Internal overwrite driver keeps hot parameters in registers with zero allocation."
)]
pub(super) fn overwrite_full_rows_packed_checked_avx2(
    c: &mut [f64],
    a: MatRef<'_, f64>,
    b: MatRef<'_, f64>,
    packed: &mut [f64],
    block: usize,
    par: Par,
    count: usize,
    shape: impl Fn() -> bool + Sync,
) -> bool {
    let (m, k) = (a.nrows(), a.ncols());
    let (a_data, lda) = (a.as_storage_slice(), a.col_stride());
    let (b_data, ldb) = (b.as_storage_slice(), b.col_stride());
    let depth0 = k.min(KC);
    let pack_all_single_kc = count == 1 && k <= KC && packed.len() >= m * k;
    let rows0 = if pack_all_single_kc { m } else { m.min(block) };

    let mut run = |par: Par| -> bool {
        if pack_all_single_kc {
            // Check B first, then pack+verify A blocks in reverse order so row = 0 stays
            // hottest in L1/L2 when compute begins immediately after.
            if !is_ordinary_mat_fast(b) {
                return false;
            }
            let num_blocks = m.div_ceil(block);
            for blk in (0..num_blocks).rev() {
                let row = blk * block;
                let rows = (m - row).min(block);
                if !pack_overwrite_strips_avx2::<true>(
                    &mut packed[row * k..(row + rows) * k],
                    &a_data[row..],
                    lda,
                    k,
                    par,
                    1,
                ) {
                    return false;
                }
            }
        } else {
            // 1. Pack and verify panel (p0 = 0, row = 0) of A.
            if !pack_overwrite_strips_avx2::<true>(
                &mut packed[..rows0 * depth0],
                a_data,
                lda,
                depth0,
                par,
                count,
            ) {
                return false;
            }
            // 2. Verify remaining un-packed regions of A and all of B in one pass before writing C.
            let Ok(rem_rows) = a.submatrix(rows0, 0, m - rows0, depth0) else {
                return false;
            };
            let Ok(rem_depth) = a.submatrix(0, depth0, m, k - depth0) else {
                return false;
            };
            let regions = [rem_rows, rem_depth, b];
            #[cfg(feature = "rayon")]
            let rest_ok = are_ordinary_regions_par(&regions, par, count);
            #[cfg(not(feature = "rayon"))]
            let rest_ok = {
                let _ = par;
                regions.iter().all(|&r| is_ordinary_mat_fast(r))
            };
            if !rest_ok {
                return false;
            }
        }
        // 3. All active entries are verified ordinary; execute panel (0, 0) and remainder.
        let make_panel = |rows, depth, wide| StripPanel {
            rows,
            depth,
            lda,
            ldb,
            ldc: m,
            wide,
            serial: count == 1,
        };
        if pack_all_single_kc {
            let wide = shape();
            for row in (0..m).step_by(block) {
                let rows = (m - row).min(block);
                let panel_buf = &packed[row * k..(row + rows) * k];
                let panel = make_panel(rows, k, wide);
                overwrite_columns::<true, false, false, false>(
                    panel_buf, b_data, c, panel, true, row,
                );
            }
            return true;
        }
        for p0 in (0..k).step_by(KC) {
            let depth = (k - p0).min(KC);
            for row in (0..m).step_by(block) {
                let rows = (m - row).min(block);
                let panel_buf = &mut packed[..rows * depth];
                if !(p0 == 0 && row == 0) {
                    pack_overwrite_strips_avx2::<false>(
                        panel_buf,
                        &a_data[p0 * lda + row..],
                        lda,
                        depth,
                        par,
                        count,
                    );
                }
                distribute_columns(c, m, par, count, &shape, |out, col, wide| {
                    let rhs = &b_data[col * ldb + p0..];
                    let panel = make_panel(rows, depth, wide);
                    overwrite_columns::<true, false, false, false>(
                        panel_buf,
                        rhs,
                        out,
                        panel,
                        p0 == 0,
                        row,
                    );
                });
            }
        }
        true
    };

    #[cfg(feature = "rayon")]
    if count > 1 {
        return par.with_batch(|batch| batch.run(|_| run(par)));
    }
    run(par)
}

/// Decline wide or non-finite operands before writing any output.
#[target_feature(enable = "avx2,fma")]
pub(super) fn checked_stream(
    c: &mut [f64],
    lhs: &[f64],
    b: &[f64],
    m: usize,
    n: usize,
    k: usize,
) -> bool {
    if !ordinary_strips([lhs, b]) {
        return false;
    }
    match lhs.as_ptr().addr() % 32 {
        0 => stream::<0>(c, lhs, b, m, n, k),
        16 => stream::<2>(c, lhs, b, m, n, k),
        8 => stream::<3>(c, lhs, b, m, n, k),
        24 => stream::<1>(c, lhs, b, m, n, k),
        _ => false,
    }
}

// Join the prefix of each column and its final MR - HEAD entries.
// Only this edge tile needs a noncontiguous load. All other tiles
// start at lhs[HEAD] plus an integral number of MR-row blocks.
#[inline(always)]
fn joined<const HEAD: usize>(col: &[[f64; MR]]) -> [f64; MR] {
    let mut lane = col[col.len() - 1];
    lane[..HEAD].copy_from_slice(&col[0][..HEAD]);
    lane
}

#[target_feature(enable = "avx2,fma")]
fn stream<const HEAD: usize>(
    c: &mut [f64],
    lhs: &[f64],
    b: &[f64],
    m: usize,
    n: usize,
    k: usize,
) -> bool {
    let original = lhs.as_chunks::<MR>().0;
    // The final shortened column still has step - 1 full tiles.
    let a = lhs[HEAD..].as_chunks::<MR>().0;
    let count = n / NR;
    let step = m / MR;
    let columns = |j: usize| std::array::from_fn(|q| &b[(j * NR + q) * k..][..k]);
    let rest = &b[count * NR * k..];
    let (full, tail) = c.split_at_mut(count * NR * m);
    for (j, all) in full.chunks_exact_mut(NR * m).enumerate() {
        if HEAD != 0 {
            let edge = stream_tile::<true>(original, step, columns(j), joined::<HEAD>).to_cols();
            for (dst, col) in all.chunks_exact_mut(m).zip(edge) {
                dst[..HEAD].copy_from_slice(&col[..HEAD]);
                dst[m - MR + HEAD..].copy_from_slice(&col[HEAD..]);
            }
        }
        let out = all[HEAD..].as_chunks_mut::<MR>().0;
        overwrite_six::<HEAD>(a, columns(j), out, step, k);
    }
    if !tail.is_empty() {
        let panel = StripPanel {
            rows: m,
            depth: k,
            lda: m,
            ldb: k,
            ldc: m,
            wide: false,
            serial: true,
        };
        overwrite_columns::<false, false, false, true>(lhs, rest, tail, panel, true, 0);
    }
    true
}

/// Keep six column pointers outside the inner FMA loop.
#[inline(never)]
#[target_feature(enable = "avx2,fma")]
fn overwrite_six<const HEAD: usize>(
    a: &[[f64; MR]],
    cols: [&[f64]; NR],
    out: &mut [[f64; MR]],
    step: usize,
    k: usize,
) {
    let cols = cols.map(|x| &x[..k]);
    for i in 0..step - usize::from(HEAD != 0) {
        let result = stream_tile::<true>(a, step, cols, |col| col[i]).to_cols();
        for (q, col) in result.iter().enumerate() {
            out[q * step + i] = *col;
        }
    }
}
