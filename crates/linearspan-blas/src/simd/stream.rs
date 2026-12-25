//! Pure-safe AVX2+FMA streaming, fused pack+check, and vectorized tile epilogue helpers.
//! All functions are called after runtime AVX2 and FMA detection.
#![forbid(unsafe_code)]

use std::arch::x86_64::{
    __m128d, __m256d, __m256i, _mm_cvtsd_f64, _mm_fmadd_pd, _mm_mul_pd, _mm_set1_pd,
    _mm256_add_epi64, _mm256_and_si256, _mm256_castpd_si256, _mm256_castpd256_pd128,
    _mm256_cmpgt_epi64, _mm256_extractf128_pd, _mm256_fmadd_pd, _mm256_mul_pd, _mm256_or_si256,
    _mm256_permute2f128_pd, _mm256_set1_epi64x, _mm256_set1_pd, _mm256_setzero_pd,
    _mm256_setzero_si256, _mm256_testz_si256, _mm256_unpackhi_pd, _mm256_unpacklo_pd,
};

use linearspan_core::{MatMut, MatRef};

use super::packing::{
    DirectPlan, KC, MICRO_KC, MR, NR, TALL_L1_B_COLS_MAX, TRI_LOWER, TRI_NONE, TRI_UPPER,
    cache_blocking, packed_a_elems, packed_b_elems, round_up_mr, tile_is_full_rect, tri_ir_bounds,
};
use super::x86_avx2::{Acc8x6, accumulate_8x6_packed, overwrite_columns, stream_tile};
use super::x86_avx2_blas12::{ordinary_strips, scan_fast_path};
use super::x86_avx2_direct::{
    accumulate_8x6_columns, loadu_pd2, loadu_pd4, storeu_pd2, storeu_pd4,
};
use super::x86_avx2_small::{LeftPanel, RightPanel, gemm_tile_colmajor_avx2};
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
pub(super) fn transpose_4x6_half(c: [__m256d; NR]) -> [(__m256d, __m128d); 4] {
    let t0 = _mm256_unpacklo_pd(c[0], c[1]);
    let t1 = _mm256_unpackhi_pd(c[0], c[1]);
    let t2 = _mm256_unpacklo_pd(c[2], c[3]);
    let t3 = _mm256_unpackhi_pd(c[2], c[3]);

    let r0_4 = _mm256_permute2f128_pd::<0x20>(t0, t2);
    let r1_4 = _mm256_permute2f128_pd::<0x20>(t1, t3);
    let r2_4 = _mm256_permute2f128_pd::<0x31>(t0, t2);
    let r3_4 = _mm256_permute2f128_pd::<0x31>(t1, t3);

    let u0 = _mm256_unpacklo_pd(c[4], c[5]);
    let u1 = _mm256_unpackhi_pd(c[4], c[5]);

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

/// Vectorized column-major writeback of `mr_tile` (`1..=7`) contiguous rows from `(top, bot)`
/// registers into `col_slice[..mr_tile]` with zero `[[f64; 8]; 6]` stack spill.
#[inline]
#[target_feature(enable = "avx2,fma")]
pub(super) fn commit_col_rem_avx2(
    col_slice: &mut [f64],
    top: __m256d,
    bot: __m256d,
    mr_tile: usize,
    alpha: f64,
    beta: f64,
    first_k: bool,
) {
    let eff_beta = if first_k { beta } else { 1.0 };
    let (rem_vec, mut off) = if mr_tile >= 4 {
        commit_col4_avx2(
            &mut col_slice[..4],
            top,
            _mm256_set1_pd(alpha),
            _mm256_set1_pd(eff_beta),
            eff_beta,
        );
        (bot, 4_usize)
    } else {
        (top, 0_usize)
    };
    let lo2 = _mm256_castpd256_pd128(rem_vec);
    if (mr_tile & 2) != 0 {
        commit_col2_avx2(
            &mut col_slice[off..off + 2],
            lo2,
            _mm_set1_pd(alpha),
            _mm_set1_pd(eff_beta),
            eff_beta,
        );
        off += 2;
        if (mr_tile & 1) != 0 {
            let hi2 = _mm256_extractf128_pd::<1>(rem_vec);
            commit_scalar_entry(
                &mut col_slice[off],
                _mm_cvtsd_f64(hi2),
                alpha,
                beta,
                first_k,
            );
        }
    } else if (mr_tile & 1) != 0 {
        commit_scalar_entry(
            &mut col_slice[off],
            _mm_cvtsd_f64(lo2),
            alpha,
            beta,
            first_k,
        );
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
        let cols_ymm = acc.col_pairs();
        if first_k && beta == 0.0 && alpha == 1.0 {
            for (col_s, &(top, bot)) in cols6.into_iter().zip(cols_ymm.iter()) {
                let (chunks, _) = col_s[..MR].as_chunks_mut::<4>();
                storeu_pd4(&mut chunks[0], top);
                storeu_pd4(&mut chunks[1], bot);
            }
            return;
        }
        let alpha_v4 = _mm256_set1_pd(alpha);
        let beta_v4 = _mm256_set1_pd(beta);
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
        let cols_ymm = acc.col_pairs();
        if nr_tile == NR {
            if let Some(rows8) = c.row_slices_8_mut(i_base, j_base, NR) {
                let alpha_v2 = _mm_set1_pd(alpha);
                let beta_v2 = _mm_set1_pd(beta);
                let top_rows =
                    transpose_4x6_half([acc.c00, acc.c01, acc.c02, acc.c03, acc.c04, acc.c05]);
                let bot_rows =
                    transpose_4x6_half([acc.c10, acc.c11, acc.c12, acc.c13, acc.c14, acc.c15]);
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

    // Bottom-edge row remainder (`mr_tile < 8`) on unit-stride column-major output.
    if c.is_col_major() && (c.row_stride() == 1 || mr_tile == 1) {
        let cols_ymm = acc.col_pairs();
        let mut all_ok = true;
        for (dj, &(top, bot)) in cols_ymm.iter().enumerate().take(nr_tile) {
            if let Some(col_s) = c.col_slice_mut(i_base, j_base + dj, mr_tile) {
                commit_col_rem_avx2(col_s, top, bot, mr_tile, alpha, beta, first_k);
            } else {
                all_ok = false;
                break;
            }
        }
        if all_ok {
            return;
        }
    }

    let cols = acc.to_cols();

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

/// Outlined diagonal-crossing triangular epilogue (`LOWER = true`: `gi >= gj`; `LOWER = false`:
/// `gi <= gj`) keeping `blis_macro_loop_avx2` free of `[[f64; 8]; 6]` stack allocations while
/// never reading or writing the unread strict opposite triangle.
#[inline(never)]
#[target_feature(enable = "avx2,fma")]
#[allow(
    clippy::too_many_arguments,
    reason = "Outlined diagonal epilogue keeps hot BLIS inner loop register-resident."
)]
fn commit_tile_tri_8x6_slow<const LOWER: bool>(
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
    let (gi0, gj0) = (row_offset + i_base, col_offset + j_base);
    let cols_ymm = acc.col_pairs();
    let col_fast = c.is_col_major() && (c.row_stride() == 1 || mr_tile == 1);
    let alpha_v = _mm256_set1_pd(alpha);
    let beta_v = _mm256_set1_pd(beta);
    let eff_beta = if first_k { beta } else { 1.0 };
    let eff_beta_v = _mm256_set1_pd(eff_beta);
    let unpack_col = |top: __m256d, bot: __m256d| -> [f64; MR] {
        let mut buf = [0.0_f64; MR];
        let (ch, _) = buf.as_chunks_mut::<4>();
        storeu_pd4(&mut ch[0], top);
        storeu_pd4(&mut ch[1], bot);
        buf
    };

    for (dj, &(top, bot)) in cols_ymm.iter().enumerate().take(nr_tile) {
        let gj = gj0 + dj;
        let (r0, r1) = if LOWER {
            (gj.saturating_sub(gi0), mr_tile)
        } else if gj < gi0 {
            continue;
        } else {
            (0, (gj - gi0 + 1).min(mr_tile))
        };
        if r0 >= r1 {
            continue;
        }
        let len = r1 - r0;
        if col_fast && let Some(col_s) = c.col_slice_mut(i_base + r0, j_base + dj, len) {
            if r0 == 0 && len == MR {
                commit_col8_avx2(col_s, top, bot, alpha_v, beta_v, beta, first_k);
            } else if r0 == 0 {
                commit_col_rem_avx2(col_s, top, bot, len, alpha, beta, first_k);
            } else if r0 == 4 && len == 4 {
                commit_col4_avx2(col_s, bot, alpha_v, eff_beta_v, eff_beta);
            } else {
                let col_vals = unpack_col(top, bot);
                for (slot, &val) in col_s.iter_mut().zip(&col_vals[r0..r1]) {
                    commit_scalar_entry(slot, val, alpha, beta, first_k);
                }
            }
            continue;
        }
        let col_vals = unpack_col(top, bot);
        for (di, &val) in col_vals.iter().enumerate().take(r1).skip(r0) {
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

/// Dispatch microkernel epilogue across rectangular (`TRI_NONE`), lower (`TRI_LOWER`), and
/// upper (`TRI_UPPER`) modes, fast-pathing all full interior `8 x 6` tiles inline.
#[inline]
#[target_feature(enable = "avx2,fma")]
#[allow(
    clippy::too_many_arguments,
    reason = "Internal microkernel epilogue forwards register-resident accumulator tile directly."
)]
pub(super) fn commit_tile_mode_8x6<const MODE: u8>(
    c: &mut MatMut<'_, f64>,
    i: usize,
    j: usize,
    r_off: usize,
    c_off: usize,
    mr: usize,
    nr: usize,
    acc: Acc8x6,
    alpha: f64,
    beta: f64,
    first_k: bool,
) {
    if MODE == TRI_NONE || tile_is_full_rect::<MODE>(r_off + i, c_off + j, mr, nr) {
        commit_tile_rect_8x6(c, i, j, mr, nr, acc, alpha, beta, first_k);
    } else if MODE == TRI_LOWER {
        commit_tile_tri_8x6_slow::<true>(c, i, j, r_off, c_off, mr, nr, acc, alpha, beta, first_k);
    } else {
        commit_tile_tri_8x6_slow::<false>(c, i, j, r_off, c_off, mr, nr, acc, alpha, beta, first_k);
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
            let base = (r0 + ir) * lda + k0;
            let s: [&[f64]; MR] = std::array::from_fn(|d| &data[base + d * lda..][..kc]);
            let chunks = dst[off..off + step].as_chunks_mut::<MR>().0;
            let kc4 = kc / 4 * 4;
            let mut p = 0_usize;
            while p < kc4 {
                let v: [__m256d; MR] =
                    std::array::from_fn(|d| loadu_pd4(&s[d][p..p + 4].as_chunks::<4>().0[0]));
                if CHECK {
                    for q in 0..4 {
                        flag0 = accum_ordinary(flag0, v[2 * q]);
                        flag1 = accum_ordinary(flag1, v[2 * q + 1]);
                    }
                }
                let top = transpose4([v[0], v[1], v[2], v[3]]);
                let bot = transpose4([v[4], v[5], v[6], v[7]]);
                for q in 0..4 {
                    let (out, _) = chunks[p + q].as_chunks_mut::<4>();
                    storeu_pd4(&mut out[0], top[q]);
                    storeu_pd4(&mut out[1], bot[q]);
                }
                p += 4;
            }
            for p in kc4..kc {
                let vals: [f64; MR] = std::array::from_fn(|d| s[d][p]);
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
        super::packing::pack_a_panel(a, r0, mc, k0, kc, dst);
        if CHECK {
            scalar_ok &= (0..mc).all(|i| (0..kc).all(|p| ordinary(a[(r0 + i, k0 + p)])));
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
            let base = (c0 + jr) * ldb + k0;
            let s: [&[f64]; NR] = std::array::from_fn(|d| &data[base + d * ldb..][..kc]);
            let chunks = dst[off..off + step].as_chunks_mut::<NR>().0;
            let kc4 = kc / 4 * 4;
            let mut p = 0_usize;
            while p < kc4 {
                let v: [__m256d; NR] =
                    std::array::from_fn(|d| loadu_pd4(&s[d][p..p + 4].as_chunks::<4>().0[0]));
                if CHECK {
                    for q in 0..3 {
                        flag0 = accum_ordinary(flag0, v[2 * q]);
                        flag1 = accum_ordinary(flag1, v[2 * q + 1]);
                    }
                }
                let rows = transpose_4x6_half(v);
                for (q, &(r4, r2)) in rows.iter().enumerate() {
                    let (head, tail) = chunks[p + q].split_at_mut(4);
                    storeu_pd4(&mut head.as_chunks_mut::<4>().0[0], r4);
                    storeu_pd2(&mut tail.as_chunks_mut::<2>().0[0], r2);
                }
                p += 4;
            }
            for p in kc4..kc {
                let vals: [f64; NR] = std::array::from_fn(|d| s[d][p]);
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
        super::packing::pack_b_panel(b, k0, kc, c0, nc, dst);
        if CHECK {
            scalar_ok &= (0..nc).all(|j| (0..kc).all(|p| ordinary(b[(k0 + p, c0 + j)])));
        }
    }

    if !CHECK {
        return true;
    }
    scalar_ok && check_flag_or_packed(_mm256_or_si256(flag0, flag1), &dst[..total])
}

/// Sequential AVX2 16-row strip packing matching `packing::pack_overwrite_strips`, fused with
/// an ordinary-range check over all packed entries.
#[target_feature(enable = "avx2,fma")]
pub(super) fn pack_overwrite_strips_checked_avx2(
    packed: &mut [f64],
    a: &[f64],
    lda: usize,
    depth: usize,
) -> bool {
    let span = 16 * depth;
    let mut flag0 = _mm256_setzero_si256();
    let mut flag1 = _mm256_setzero_si256();
    // Keep active source pages within half the 64-entry L1 dTLB (<= 32 4 KiB pages = 128 KiB):
    // compact panels pack in a single pass; taller panels band 32 columns at a time.
    let width = if lda.saturating_mul(depth) <= 16_384 {
        depth
    } else {
        32
    };
    for head in (0..depth).step_by(width) {
        let end = (head + width).min(depth);
        for (strip, out) in packed.chunks_exact_mut(span).enumerate() {
            let lanes = out.as_chunks_mut::<MR>().0;
            for p in head..end {
                let start = p * lda + strip * 16;
                let col = a[start..start + 16].as_chunks::<4>().0;
                let v0 = loadu_pd4(&col[0]);
                let v1 = loadu_pd4(&col[1]);
                let v2 = loadu_pd4(&col[2]);
                let v3 = loadu_pd4(&col[3]);
                flag0 = accum_ordinary(flag0, v0);
                flag1 = accum_ordinary(flag1, v1);
                flag0 = accum_ordinary(flag0, v2);
                flag1 = accum_ordinary(flag1, v3);
                let dst0 = lanes[p].as_chunks_mut::<4>().0;
                storeu_pd4(&mut dst0[0], v0);
                storeu_pd4(&mut dst0[1], v1);
                let dst1 = lanes[depth + p].as_chunks_mut::<4>().0;
                storeu_pd4(&mut dst1[0], v2);
                storeu_pd4(&mut dst1[1], v3);
            }
        }
    }
    check_flag_or_packed(_mm256_or_si256(flag0, flag1), packed)
}

/// Fast ordinary-range check for a matrix view, running AVX2 directly on unit-strided views of
/// all sizes (including `< 64` remainder panels).
#[inline]
pub(super) fn is_ordinary_mat_fast(a: MatRef<'_, f64>) -> bool {
    a.is_empty()
        || scan_fast_path::<true>(a, false)
        || (a.nrows().saturating_mul(a.ncols()) < 64
            && (0..a.ncols()).all(|j| (0..a.nrows()).all(|i| ordinary(a[(i, j)]))))
}

/// Outlined stack-packed `B` (`n <= 48, k <= MICRO_KC`) driver for tall column-major `A`
/// (`lda > 2 * mc_cap`, e.g. `(4096 x 32) * (32 x 32)`): packs `B` once into L1d (`<= 24 KiB`)
/// and iterates `ir` outer, `jr` inner so every `8 x k` slice of `A` (`<= 4 KiB`) stays hot in
/// L1d and L1 dTLB across all `jr` strips with zero `Workspace` allocation and zero `A` packing.
#[inline(never)]
#[target_feature(enable = "avx2,fma")]
#[allow(
    clippy::too_many_arguments,
    reason = "Outlined stack-buffered L1-resident B driver isolates 24 KiB stack frame from hot paths."
)]
pub(super) fn gemm_tall_l1_b_avx2<const CHECK: bool>(
    beta: f64,
    c: &mut MatMut<'_, f64>,
    alpha: f64,
    a: MatRef<'_, f64>,
    b: MatRef<'_, f64>,
    a_data: &[f64],
    lda: usize,
    row_off: usize,
    col_off: usize,
) -> bool {
    let (m, n, k) = (c.nrows(), c.ncols(), a.ncols());
    let mut pack_b = [0.0_f64; TALL_L1_B_COLS_MAX * MICRO_KC];
    let pb_len = packed_b_elems(n, k);
    let pb_buf = &mut pack_b[..pb_len];

    if CHECK {
        if !pack_b_panel_avx2::<true>(b, 0, k, col_off, n, pb_buf) {
            return false;
        }
        if !is_ordinary_mat_fast(a) || (beta != 0.0 && !is_ordinary_mat_fast(c.as_ref())) {
            return false;
        }
    } else {
        pack_b_panel_avx2::<false>(b, 0, k, col_off, n, pb_buf);
    }

    let aligned_a = m.is_multiple_of(MR) && lda.is_multiple_of(MR) && row_off.is_multiple_of(MR);
    let a_chunks = a_data.as_chunks::<MR>().0;
    let a_step = lda / MR;
    let full_jr = n / NR * NR;

    for ir in (0..m).step_by(MR) {
        let mr_tile = (m - ir).min(MR);
        if aligned_a {
            let a_row_chunks = &a_chunks[(row_off + ir) / MR..];
            for jr in (0..full_jr).step_by(NR) {
                let pb = pb_buf[jr * k..jr * k + NR * k].as_chunks::<NR>().0;
                let acc =
                    super::x86_avx2_small::accum_8x_w_packed_b::<6>(a_row_chunks, a_step, pb, k);
                commit_tile_rect_8x6(c, ir, jr, MR, NR, acc, alpha, beta, true);
            }
            if full_jr < n {
                let pb = &pb_buf[full_jr * k..full_jr * k + NR * k];
                gemm_tile_colmajor_avx2(
                    c,
                    ir,
                    full_jr,
                    MR,
                    n - full_jr,
                    k,
                    LeftPanel::ColMajor {
                        data: a_data,
                        lda,
                        row0: row_off + ir,
                        col0: 0,
                    },
                    RightPanel::Packed(pb),
                    alpha,
                    beta,
                    true,
                );
            }
        } else {
            let lp = LeftPanel::ColMajor {
                data: a_data,
                lda,
                row0: row_off + ir,
                col0: 0,
            };
            for jr in (0..n).step_by(NR) {
                let nr_tile = (n - jr).min(NR);
                let pb = &pb_buf[jr * k..jr * k + NR * k];
                gemm_tile_colmajor_avx2(
                    c,
                    ir,
                    jr,
                    mr_tile,
                    nr_tile,
                    k,
                    lp,
                    RightPanel::Packed(pb),
                    alpha,
                    beta,
                    true,
                );
            }
        }
    }
    true
}

/// Compute effective `(max_mc, max_nc)` panel caps fitting strictly within `scratch.len()`
/// (guaranteeing transposed row-major `C` calls never exceed caller `WorkspaceFrame` budgets).
#[inline]
pub(super) fn effective_panel_caps(
    m: usize,
    n: usize,
    max_kc: usize,
    scratch_len: usize,
    plan: DirectPlan<'_>,
) -> (usize, usize) {
    let (mc_cap, nc_cap) = cache_blocking();
    let max_mc = if plan.left.is_none() {
        m.min(mc_cap)
    } else {
        0
    };
    if plan.right.is_some() {
        return (max_mc, n.min(nc_cap));
    }
    let avail_strips = scratch_len / max_kc.max(1);
    let b_strips_cap = avail_strips.saturating_sub(round_up_mr(max_mc)) / NR * NR;
    let eff_nc_cap = nc_cap.min(b_strips_cap.max(NR));
    (max_mc, n.min(eff_nc_cap))
}

#[inline]
fn is_ordinary_c_mode<const MODE: u8>(c: MatRef<'_, f64>) -> bool {
    match MODE {
        TRI_LOWER => {
            if scan_fast_path::<true>(c, true) {
                return true;
            }
            c.nrows() < 8 && (0..c.ncols()).all(|j| (j..c.nrows()).all(|i| ordinary(c[(i, j)])))
        }
        TRI_UPPER => {
            if scan_fast_path::<true>(c.transpose(), true) {
                return true;
            }
            c.nrows() < 8 && (0..c.ncols()).all(|j| (0..=j).all(|i| ordinary(c[(i, j)])))
        }
        _ => is_ordinary_mat_fast(c),
    }
}

/// Sequential BLIS packed/direct GEMM / GEMMT (`MODE`: `TRI_NONE`, `TRI_LOWER`, `TRI_UPPER`) with
/// fused pack+check on the first `A` and `B` panels. Certifies 100% of `A`, `B`, and the active
/// output region of `C` BEFORE the very first write to `C`.
/// Returns `false` (leaving `C` untouched) if any active entry is non-ordinary or unsupported.
#[target_feature(enable = "avx2,fma")]
#[allow(
    clippy::too_many_arguments,
    reason = "Internal fused BLIS driver keeps hot parameters in registers with zero allocation."
)]
pub(super) fn gemm_slab_packed_checked_avx2<const MODE: u8>(
    beta: f64,
    mut c: MatMut<'_, f64>,
    alpha: f64,
    a: MatRef<'_, f64>,
    b: MatRef<'_, f64>,
    scratch: &mut [f64],
    plan: DirectPlan<'_>,
) -> bool {
    if MODE == TRI_NONE
        && let Some(dl) = plan.left
        && dl.tall_l1_b
    {
        return gemm_tall_l1_b_avx2::<true>(beta, &mut c, alpha, a, b, dl.data, dl.stride, 0, 0);
    }

    let (m, n, k) = (c.nrows(), c.ncols(), a.ncols());
    let mc_cap = cache_blocking().0;
    let max_kc = k.min(KC);
    let (max_mc, max_nc) = effective_panel_caps(m, n, max_kc, scratch.len(), plan);
    let pa_cap = packed_a_elems(max_mc, max_kc);
    let pb_cap = if plan.right.is_none() {
        packed_b_elems(max_nc, max_kc)
    } else {
        0
    };
    if pa_cap + pb_cap > scratch.len() {
        return false;
    }
    let (pack_a, rest) = scratch.split_at_mut(pa_cap);
    let pack_b = &mut rest[..pb_cap];

    // 1. Pack & verify panel (0, 0) of B and A, then verify any remaining regions + active C
    //    strictly BEFORE any write to C.
    let nc0 = max_nc;
    let kc0 = max_kc;
    let mc0 = m.min(mc_cap);

    if plan.left.is_some()
        && plan.right.is_some()
        && let (Some(af), Some(bf)) = (
            a.try_as_col_major_slice()
                .or_else(|| a.try_as_row_major_slice()),
            b.try_as_col_major_slice()
                .or_else(|| b.try_as_row_major_slice()),
        )
    {
        if !ordinary_strips([af, bf]) {
            return false;
        }
    } else {
        if plan.right.is_none() {
            if !pack_b_panel_avx2::<true>(b, 0, kc0, 0, nc0, pack_b) {
                return false;
            }
            if (nc0 < n
                && !b
                    .submatrix(0, nc0, kc0, n - nc0)
                    .is_ok_and(is_ordinary_mat_fast))
                || (kc0 < k
                    && !b
                        .submatrix(kc0, 0, k - kc0, n)
                        .is_ok_and(is_ordinary_mat_fast))
            {
                return false;
            }
        } else if !is_ordinary_mat_fast(b) {
            return false;
        }

        if plan.left.is_none() {
            let pa_used = packed_a_elems(mc0, kc0);
            if !pack_a_panel_avx2::<true>(a, 0, mc0, 0, kc0, &mut pack_a[..pa_used]) {
                return false;
            }
            if (mc0 < m
                && !a
                    .submatrix(mc0, 0, m - mc0, kc0)
                    .is_ok_and(is_ordinary_mat_fast))
                || (kc0 < k
                    && !a
                        .submatrix(0, kc0, m, k - kc0)
                        .is_ok_and(is_ordinary_mat_fast))
            {
                return false;
            }
        } else if !is_ordinary_mat_fast(a) {
            return false;
        }
    }

    if beta != 0.0 && !is_ordinary_c_mode::<MODE>(c.as_ref()) {
        return false;
    }

    blis_macro_loop_avx2::<MODE, true>(
        beta, &mut c, alpha, a, b, 0, 0, max_nc, pack_a, pack_b, plan,
    );
    true
}

#[inline(never)]
#[target_feature(enable = "avx2,fma")]
fn accum_4x6_half<const BOT: bool>(
    a_rows: &[[f64; MR]],
    a_step: usize,
    cols: Option<[&[f64]; NR]>,
    pb: &[[f64; NR]],
    kc: usize,
) -> Acc8x6 {
    let z = _mm256_setzero_pd();
    let mut c = [z; NR];
    let h = usize::from(BOT);
    if let Some(b_cols) = cols {
        for p in 0..kc {
            let a4 = loadu_pd4(&a_rows[p * a_step].as_chunks::<4>().0[h]);
            for j in 0..NR {
                c[j] = _mm256_fmadd_pd(a4, _mm256_set1_pd(b_cols[j][p]), c[j]);
            }
        }
    } else {
        for (p, br) in pb.iter().take(kc).enumerate() {
            let a4 = loadu_pd4(&a_rows[p * a_step].as_chunks::<4>().0[h]);
            for j in 0..NR {
                c[j] = _mm256_fmadd_pd(a4, _mm256_set1_pd(br[j]), c[j]);
            }
        }
    }
    Acc8x6::from_half::<BOT>(c)
}

#[inline]
#[target_feature(enable = "avx2,fma")]
#[allow(
    clippy::too_many_arguments,
    reason = "Internal tile accumulator keeps plan descriptors and slice bounds in registers."
)]
fn accum_plan_tile_8x6<const MODE: u8>(
    cols: Option<[&[f64]; NR]>,
    left_chunks: Option<(&[[f64; MR]], usize)>,
    pack_a_mc: &[f64],
    pack_b: &[f64],
    gi_tile: usize,
    gj_jr_min: usize,
    mr_tile: usize,
    nr_tile: usize,
    ir: usize,
    jr: usize,
    p0: usize,
    kc: usize,
) -> Acc8x6 {
    let half_lo = MODE == TRI_LOWER && gi_tile + 4 <= gj_jr_min;
    let half_up = MODE == TRI_UPPER && (mr_tile <= 4 || gi_tile + 4 >= gj_jr_min + nr_tile);
    if half_lo || half_up {
        let (rows, step) = if let Some((data, step)) = left_chunks {
            (&data[p0 * step + gi_tile / MR..], step)
        } else {
            (pack_a_mc[ir * kc..].as_chunks::<MR>().0, 1)
        };
        let pb = if cols.is_some() {
            &[][..]
        } else {
            pack_b[jr * kc..jr * kc + NR * kc].as_chunks::<NR>().0
        };
        return if half_lo {
            accum_4x6_half::<true>(rows, step, cols, pb, kc)
        } else {
            accum_4x6_half::<false>(rows, step, cols, pb, kc)
        };
    }
    if let Some(columns) = cols {
        if let Some((data, step)) = left_chunks {
            accumulate_8x6_columns::<false>(&data[p0 * step + gi_tile / MR..], step, columns)
        } else {
            accumulate_8x6_columns::<true>(pack_a_mc[ir * kc..].as_chunks::<MR>().0, 1, columns)
        }
    } else if let Some((data, step)) = left_chunks {
        let rows = &data[p0 * step + gi_tile / MR..];
        let pb = pack_b[jr * kc..jr * kc + NR * kc].as_chunks::<NR>().0;
        super::x86_avx2_small::accum_8x_w_packed_b::<6>(rows, step, pb, kc)
    } else {
        let pa = &pack_a_mc[ir * kc..ir * kc + MR * kc];
        let pb = &pack_b[jr * kc..jr * kc + NR * kc];
        accumulate_8x6_packed(Acc8x6::zero(), pa, pb)
    }
}

/// Shared BLIS 5-loop (`NC -> KC -> MC -> NR -> MR`) AVX2+FMA macro-kernel parameterized by
/// `MODE` (`TRI_NONE`, `TRI_LOWER`, `TRI_UPPER`) and `PREPACKED_00`.
#[inline]
#[target_feature(enable = "avx2,fma")]
#[allow(
    clippy::too_many_arguments,
    reason = "Shared BLIS macro-kernel loop avoids duplicating the 5-loop nest across checked and unchecked drivers."
)]
pub(super) fn blis_macro_loop_avx2<const MODE: u8, const PREPACKED_00: bool>(
    beta: f64,
    c_slab: &mut MatMut<'_, f64>,
    alpha: f64,
    a: MatRef<'_, f64>,
    b: MatRef<'_, f64>,
    row_off: usize,
    col_off: usize,
    max_nc: usize,
    pack_a: &mut [f64],
    pack_b: &mut [f64],
    plan: DirectPlan<'_>,
) {
    let (m, n, k) = (c_slab.nrows(), c_slab.ncols(), a.ncols());
    let mc_cap = if plan.left.is_some() {
        m
    } else {
        cache_blocking().0
    };
    let col_c = c_slab.is_col_major() && (m <= 1 || c_slab.row_stride() == 1);
    let left_chunks = plan
        .left
        .map(|dl| (dl.data.as_chunks::<MR>().0, dl.stride / MR));

    let mut j0 = 0_usize;
    while j0 < n {
        let nc = (n - j0).min(max_nc.max(1));
        let gj_jc_min = col_off + j0;
        if MODE == TRI_LOWER && row_off + m <= gj_jc_min {
            break;
        }
        if MODE == TRI_UPPER && row_off >= gj_jc_min + nc {
            j0 += nc;
            continue;
        }

        let mut p0 = 0_usize;
        while p0 < k {
            let kc = (k - p0).min(KC);
            let first_k = p0 == 0;
            if plan.right.is_none() && !(PREPACKED_00 && j0 == 0 && p0 == 0) {
                pack_b_panel_avx2::<false>(b, p0, kc, gj_jc_min, nc, pack_b);
            }

            let mut i0 = 0_usize;
            while i0 < m {
                let mc = (m - i0).min(mc_cap);
                let gi_ic_min = row_off + i0;
                if MODE == TRI_LOWER && gi_ic_min + mc <= gj_jc_min {
                    i0 += mc;
                    continue;
                }
                if MODE == TRI_UPPER && gi_ic_min >= gj_jc_min + nc {
                    break;
                }
                let pa_used = if plan.left.is_some() {
                    0
                } else {
                    packed_a_elems(mc, kc)
                };
                let pack_a_mc = &mut pack_a[..pa_used];
                if plan.left.is_none() && !(PREPACKED_00 && j0 == 0 && p0 == 0 && i0 == 0) {
                    pack_a_panel_avx2::<false>(a, gi_ic_min, mc, p0, kc, pack_a_mc);
                }

                let b_step = NR * kc;
                let a_step = MR * kc;
                let jr_start = if MODE == TRI_UPPER {
                    (gi_ic_min.saturating_sub(gj_jc_min) / NR) * NR
                } else {
                    0
                };
                for jr in (jr_start..nc).step_by(NR) {
                    let gj_jr_min = gj_jc_min + jr;
                    if MODE == TRI_LOWER && gi_ic_min + mc <= gj_jr_min {
                        break;
                    }
                    let nr_tile = (nc - jr).min(NR);
                    let (ir_start, ir_end) =
                        tri_ir_bounds::<MODE, MR>(gi_ic_min, mc, gj_jr_min, nr_tile);
                    let cols = plan.right.map(|dr| dr.columns(gj_jr_min, nr_tile, p0, kc));
                    let rem_rp = (col_c && nr_tile < NR).then(|| match plan.right {
                        Some(dr) => RightPanel::ColMajor {
                            data: dr.data,
                            ldb: dr.stride,
                            row0: p0,
                            col0: gj_jr_min,
                        },
                        None => RightPanel::Packed(&pack_b[jr * kc..jr * kc + b_step]),
                    });

                    for ir in (ir_start..ir_end).step_by(MR) {
                        let mr_tile = (mc - ir).min(MR);
                        let gi_tile = gi_ic_min + ir;
                        if let Some(rp) = rem_rp
                            && tile_is_full_rect::<MODE>(gi_tile, gj_jr_min, mr_tile, nr_tile)
                        {
                            let lp = match plan.left {
                                Some(dl) => LeftPanel::ColMajor {
                                    data: dl.data,
                                    lda: dl.stride,
                                    row0: gi_tile,
                                    col0: p0,
                                },
                                None => LeftPanel::Packed(&pack_a_mc[ir * kc..ir * kc + a_step]),
                            };
                            gemm_tile_colmajor_avx2(
                                c_slab,
                                i0 + ir,
                                j0 + jr,
                                mr_tile,
                                nr_tile,
                                kc,
                                lp,
                                rp,
                                alpha,
                                beta,
                                first_k,
                            );
                            continue;
                        }
                        let acc = accum_plan_tile_8x6::<MODE>(
                            cols,
                            left_chunks,
                            pack_a_mc,
                            pack_b,
                            gi_tile,
                            gj_jr_min,
                            mr_tile,
                            nr_tile,
                            ir,
                            jr,
                            p0,
                            kc,
                        );
                        commit_tile_mode_8x6::<MODE>(
                            c_slab,
                            i0 + ir,
                            j0 + jr,
                            row_off,
                            col_off,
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
