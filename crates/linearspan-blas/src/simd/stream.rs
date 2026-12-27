//! Pure-safe AVX2+FMA streaming, fused pack+check, and vectorized tile epilogue helpers.
//! All functions are called after runtime AVX2 and FMA detection.
#![forbid(unsafe_code)]

use std::arch::x86_64::{
    __m128d, __m256d, __m256i, _mm_cvtsd_f64, _mm_fmadd_pd, _mm_mul_pd, _mm_set1_pd,
    _mm_unpackhi_pd, _mm256_add_epi64, _mm256_and_si256, _mm256_castpd_si256,
    _mm256_castpd256_pd128, _mm256_cmpgt_epi64, _mm256_extractf128_pd, _mm256_fmadd_pd,
    _mm256_mul_pd, _mm256_or_si256, _mm256_permute2f128_pd, _mm256_permute4x64_pd,
    _mm256_set1_epi64x, _mm256_set1_pd, _mm256_setzero_pd, _mm256_setzero_si256,
    _mm256_testz_si256, _mm256_unpackhi_pd, _mm256_unpacklo_pd,
};

use linearspan_core::{MatMut, MatRef};

use super::packing::{KC, MICRO_KC, MR, NR, cache_blocking, packed_a_elems, packed_b_elems};
use super::packing_par::{
    DirectPlan, TALL_L1_B_COLS_MAX, TRI_LOWER, TRI_NONE, TRI_UPPER, effective_panel_caps,
    tile_is_full_rect, tri_ir_bounds,
};
use super::x86_avx2::{Acc8x6, overwrite_columns, stream_tile};
use super::x86_avx2_blas12::{ordinary_strips, scan_fast_path};
use super::x86_avx2_direct::{loadu_pd2, loadu_pd4, storeu_pd2, storeu_pd4};
use super::x86_avx2_small::{
    LeftPanel, RightPanel, accum_8x_w_2x, gemm_tile_colmajor_avx2, slice_b_cols, step_8x_w,
};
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
    let (ch, _) = col_slice[..MR].as_chunks_mut::<4>();
    let (r0, r1) = if first_k && beta == 0.0 {
        (_mm256_mul_pd(alpha_v, top), _mm256_mul_pd(alpha_v, bot))
    } else if first_k && beta != 1.0 {
        (
            _mm256_fmadd_pd(alpha_v, top, _mm256_mul_pd(beta_v, loadu_pd4(&ch[0]))),
            _mm256_fmadd_pd(alpha_v, bot, _mm256_mul_pd(beta_v, loadu_pd4(&ch[1]))),
        )
    } else {
        (
            _mm256_fmadd_pd(alpha_v, top, loadu_pd4(&ch[0])),
            _mm256_fmadd_pd(alpha_v, bot, loadu_pd4(&ch[1])),
        )
    };
    storeu_pd4(&mut ch[0], r0);
    storeu_pd4(&mut ch[1], r1);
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
    let (ch, _) = col_slice[..4].as_chunks_mut::<4>();
    let res = if beta == 0.0 {
        _mm256_mul_pd(alpha_v, vals)
    } else if beta == 1.0 {
        _mm256_fmadd_pd(alpha_v, vals, loadu_pd4(&ch[0]))
    } else {
        _mm256_fmadd_pd(alpha_v, vals, _mm256_mul_pd(beta_v, loadu_pd4(&ch[0])))
    };
    storeu_pd4(&mut ch[0], res);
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
    let (ch, _) = col_slice[..2].as_chunks_mut::<2>();
    let res = if beta == 0.0 {
        _mm_mul_pd(alpha_v, vals)
    } else if beta == 1.0 {
        _mm_fmadd_pd(alpha_v, vals, loadu_pd2(&ch[0]))
    } else {
        _mm_fmadd_pd(alpha_v, vals, _mm_mul_pd(beta_v, loadu_pd2(&ch[0])))
    };
    storeu_pd2(&mut ch[0], res);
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

/// Commit subrange `s0..s1` (`0 <= s0 < s1 <= 4`) of a 4-lane vector `v` into `dst[..s1 - s0]`
/// purely from YMM/XMM registers with zero stack stores or store-to-load forwarding stalls.
#[inline]
#[target_feature(enable = "avx2,fma")]
fn commit_half_subrange_avx2(
    dst: &mut [f64],
    v: __m256d,
    (s0, s1): (usize, usize),
    (alpha_v4, eff_beta_v4): (__m256d, __m256d),
    (alpha, beta, eff_beta, first_k): (f64, f64, f64, bool),
) {
    if s0 == 0 && s1 == 4 {
        commit_col4_avx2(dst, v, alpha_v4, eff_beta_v4, eff_beta);
        return;
    }
    let (lo2, hi2) = (_mm256_castpd256_pd128(v), _mm256_extractf128_pd::<1>(v));
    let (av2, bv2) = (_mm_set1_pd(alpha), _mm_set1_pd(eff_beta));
    let lane = |i: usize| match i {
        0 => _mm_cvtsd_f64(lo2),
        1 => _mm_cvtsd_f64(_mm_unpackhi_pd(lo2, lo2)),
        2 => _mm_cvtsd_f64(hi2),
        _ => _mm_cvtsd_f64(_mm_unpackhi_pd(hi2, hi2)),
    };
    match (s0, s1) {
        (0, 3) => {
            commit_col2_avx2(&mut dst[..2], lo2, av2, bv2, eff_beta);
            commit_scalar_entry(&mut dst[2], lane(2), alpha, beta, first_k);
        }
        (1, 4) => {
            commit_scalar_entry(&mut dst[0], lane(1), alpha, beta, first_k);
            commit_col2_avx2(&mut dst[1..3], hi2, av2, bv2, eff_beta);
        }
        (0, 2) => commit_col2_avx2(dst, lo2, av2, bv2, eff_beta),
        (2, 4) => commit_col2_avx2(dst, hi2, av2, bv2, eff_beta),
        (1, 3) => {
            let mid2 = _mm256_castpd256_pd128(_mm256_permute4x64_pd::<0b00_00_10_01>(v));
            commit_col2_avx2(dst, mid2, av2, bv2, eff_beta);
        }
        (s, _) => commit_scalar_entry(&mut dst[0], lane(s), alpha, beta, first_k),
    }
}

/// Vectorized column-major writeback of any active row interval `r0..r1` (`0 <= r0 < r1 <= 8`)
/// from `(top, bot)` registers into `col_slice[..r1 - r0]` with zero stack spill.
#[inline]
#[target_feature(enable = "avx2,fma")]
fn commit_col_range_avx2(
    col_slice: &mut [f64],
    (top, bot): (__m256d, __m256d),
    (r0, r1): (usize, usize),
    (alpha_v4, beta_v4, eff_v4): (__m256d, __m256d, __m256d),
    scalars: (f64, f64, f64, bool),
) {
    if r0 == 0 && r1 == MR {
        commit_col8_avx2(col_slice, top, bot, alpha_v4, beta_v4, scalars.1, scalars.3);
        return;
    }
    let mut off = 0_usize;
    if r0 < 4 {
        let t1 = r1.min(4);
        off = t1 - r0;
        commit_half_subrange_avx2(
            &mut col_slice[..off],
            top,
            (r0, t1),
            (alpha_v4, eff_v4),
            scalars,
        );
    }
    if r1 > 4 {
        let (b0, b1) = (r0.saturating_sub(4), r1 - 4);
        commit_half_subrange_avx2(
            &mut col_slice[off..off + (b1 - b0)],
            bot,
            (b0, b1),
            (alpha_v4, eff_v4),
            scalars,
        );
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
    let eff = if first_k { beta } else { 1.0 };
    let vecs = (
        _mm256_set1_pd(alpha),
        _mm256_set1_pd(beta),
        _mm256_set1_pd(eff),
    );
    commit_col_range_avx2(
        col_slice,
        (top, bot),
        (0, mr_tile),
        vecs,
        (alpha, beta, eff, first_k),
    );
}

#[inline]
#[target_feature(enable = "avx2,fma")]
fn commit_pair_scalar_range(
    c: &mut MatMut<'_, f64>,
    (i_base, j_col): (usize, usize),
    (top, bot): (__m256d, __m256d),
    (r0, r1): (usize, usize),
    (alpha, beta, first_k): (f64, f64, bool),
) {
    let mut vals = [0.0_f64; MR];
    let (ch, _) = vals.as_chunks_mut::<4>();
    storeu_pd4(&mut ch[0], top);
    storeu_pd4(&mut ch[1], bot);
    for (di, &val) in vals.iter().enumerate().take(r1).skip(r0) {
        commit_scalar_entry(&mut c[(i_base + di, j_col)], val, alpha, beta, first_k);
    }
}

#[inline(never)]
#[target_feature(enable = "avx2,fma")]
#[allow(
    clippy::too_many_arguments,
    reason = "Outlined fallback passes 6 column pairs by reference so 12 YMMs never cross stack ABI."
)]
fn commit_tile_rect_8x6_slow(
    c: &mut MatMut<'_, f64>,
    i_base: usize,
    j_base: usize,
    mr_tile: usize,
    nr_tile: usize,
    cols_ymm: &[(__m256d, __m256d); NR],
    alpha: f64,
    beta: f64,
    first_k: bool,
) {
    if mr_tile == MR
        && nr_tile == NR
        && let Some(rows8) = c.row_slices_8_mut(i_base, j_base, NR)
    {
        let eff = if first_k { beta } else { 1.0 };
        let (av4, ev4, av2, ev2) = (
            _mm256_set1_pd(alpha),
            _mm256_set1_pd(eff),
            _mm_set1_pd(alpha),
            _mm_set1_pd(eff),
        );
        let top_rows = transpose_4x6_half(cols_ymm.map(|p| p.0));
        let bot_rows = transpose_4x6_half(cols_ymm.map(|p| p.1));
        for (row_s, &(l4, r2)) in rows8.into_iter().zip(top_rows.iter().chain(&bot_rows)) {
            let (head, tail) = row_s[..NR].split_at_mut(4);
            commit_col4_avx2(head, l4, av4, ev4, eff);
            commit_col2_avx2(tail, r2, av2, ev2, eff);
        }
        return;
    }

    if c.is_col_major() && (c.row_stride() == 1 || mr_tile == 1) {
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

    for (dj, &pair) in cols_ymm.iter().enumerate().take(nr_tile) {
        commit_pair_scalar_range(
            c,
            (i_base, j_base + dj),
            pair,
            (0, mr_tile),
            (alpha, beta, first_k),
        );
    }
}

/// Outlined diagonal-crossing triangular epilogue (`LOWER = true`: `gi >= gj`; `LOWER = false`:
/// `gi <= gj`) passing `cols_ymm` by reference (`0` System V stack vector args in caller) while
/// never reading or writing the unread strict opposite triangle.
#[inline(never)]
#[target_feature(enable = "avx2,fma")]
fn commit_tile_tri_8x6_slow<const LOWER: bool>(
    c: &mut MatMut<'_, f64>,
    (i_base, j_base, row_offset, col_offset): (usize, usize, usize, usize),
    (mr_tile, nr_tile): (usize, usize),
    cols_ymm: &[(__m256d, __m256d); NR],
    (alpha, beta, first_k): (f64, f64, bool),
) {
    let (gi0, gj0) = (row_offset + i_base, col_offset + j_base);
    let eff_beta = if first_k { beta } else { 1.0 };
    let vecs = (
        _mm256_set1_pd(alpha),
        _mm256_set1_pd(beta),
        _mm256_set1_pd(eff_beta),
    );
    let scalars = (alpha, beta, eff_beta, first_k);
    let active_rows = |dj: usize| -> (usize, usize) {
        let gj = gj0 + dj;
        if LOWER {
            (gj.saturating_sub(gi0), mr_tile)
        } else if gj < gi0 {
            (1, 0)
        } else {
            (0, (gj - gi0 + 1).min(mr_tile))
        }
    };

    if nr_tile == NR
        && let Some(cols6) = c.col_slices_6_mut(i_base, j_base, mr_tile)
    {
        for (dj, (col_s, &pair)) in cols6.into_iter().zip(cols_ymm.iter()).enumerate() {
            let (r0, r1) = active_rows(dj);
            if r0 < r1 {
                commit_col_range_avx2(&mut col_s[r0..r1], pair, (r0, r1), vecs, scalars);
            }
        }
        return;
    }

    let col_fast = c.is_col_major() && (c.row_stride() == 1 || mr_tile == 1);
    for (dj, &(top, bot)) in cols_ymm.iter().enumerate().take(nr_tile) {
        let (r0, r1) = active_rows(dj);
        if r0 >= r1 {
            continue;
        }
        if col_fast && let Some(col_s) = c.col_slice_mut(i_base + r0, j_base + dj, r1 - r0) {
            commit_col_range_avx2(col_s, (top, bot), (r0, r1), vecs, scalars);
            continue;
        }
        commit_pair_scalar_range(
            c,
            (i_base, j_base + dj),
            (top, bot),
            (r0, r1),
            (alpha, beta, first_k),
        );
    }
}

macro_rules! store_col8_pair {
    ($col8:expr, $pair:expr, ($alpha:expr, $eff:expr), ($av:expr, $bv:expr)) => {{
        let ((top, bot), (ch, _)) = ($pair, $col8.as_chunks_mut::<4>());
        let (r0, r1) = if $eff == 0.0 && $alpha == 1.0 {
            (top, bot)
        } else if $eff == 0.0 {
            (_mm256_mul_pd($av, top), _mm256_mul_pd($av, bot))
        } else if $eff == 1.0 {
            (
                _mm256_fmadd_pd($av, top, loadu_pd4(&ch[0])),
                _mm256_fmadd_pd($av, bot, loadu_pd4(&ch[1])),
            )
        } else {
            (
                _mm256_fmadd_pd($av, top, _mm256_mul_pd($bv, loadu_pd4(&ch[0]))),
                _mm256_fmadd_pd($av, bot, _mm256_mul_pd($bv, loadu_pd4(&ch[1]))),
            )
        };
        storeu_pd4(&mut ch[0], r0);
        storeu_pd4(&mut ch[1], r1);
    }};
}

macro_rules! commit_acc_mode_8x6 {
    ($MODE:expr, $c:expr, ($i:expr, $j:expr, $r_off:expr, $c_off:expr, $mr:expr, $nr:expr),
     $acc:expr, ($alpha:expr, $beta:expr, $first_k:expr)) => {{
        let (c, (i, j, r_off, c_off, mr, nr), (alpha, beta, first_k)) =
            ($c, ($i, $j, $r_off, $c_off, $mr, $nr), ($alpha, $beta, $first_k));
        let cols_ymm = $acc.col_pairs();
        let full_rect = $MODE == TRI_NONE || tile_is_full_rect::<$MODE>(r_off + i, c_off + j, mr, nr);
        if full_rect && mr == MR && nr == NR && let Some(cols6) = c.col_slices_6_mut(i, j, MR) {
            let eff = if first_k { beta } else { 1.0 };
            let (av, bv) = (_mm256_set1_pd(alpha), _mm256_set1_pd(eff));
            for (col_s, &pair) in cols6.into_iter().zip(&cols_ymm) {
                store_col8_pair!(col_s[..MR], pair, (alpha, eff), (av, bv));
            }
        } else if full_rect {
            commit_tile_rect_8x6_slow(c, i, j, mr, nr, &cols_ymm, alpha, beta, first_k);
        } else if $MODE == TRI_LOWER {
            commit_tile_tri_8x6_slow::<true>(c, (i, j, r_off, c_off), (mr, nr), &cols_ymm, (alpha, beta, first_k));
        } else {
            commit_tile_tri_8x6_slow::<false>(c, (i, j, r_off, c_off), (mr, nr), &cols_ymm, (alpha, beta, first_k));
        }
    }};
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
    commit_acc_mode_8x6!(
        MODE,
        c,
        (i, j, r_off, c_off, mr, nr),
        acc,
        (alpha, beta, first_k)
    );
}

/// Shift biased exponents `[767, 1279)` onto `[0, 512)` and accumulate OR flags (2 integer SIMD ops).
#[inline]
#[target_feature(enable = "avx2,fma")]
fn accum_ordinary(flag: __m256i, v: __m256d) -> __m256i {
    let shifted = _mm256_add_epi64(_mm256_castpd_si256(v), _mm256_set1_epi64x(-(767 << 52)));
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
    let (total, step, full_strips) = (packed_a_elems(mc, kc), MR * kc, mc / MR);
    let (mut flag0, mut flag1, mut scalar_ok) =
        (_mm256_setzero_si256(), _mm256_setzero_si256(), true);
    let mut handled_rem = false;

    if let Some((data, lda)) = a.try_strided_col_major() {
        let p_band = if lda.saturating_mul(kc) > 32_768 {
            32
        } else {
            kc.max(1)
        };
        for p_head in (0..kc).step_by(p_band) {
            let p_end = (p_head + p_band).min(kc);
            for s in 0..full_strips {
                let row = r0 + s * MR;
                let chunks = dst[s * step..(s + 1) * step].as_chunks_mut::<MR>().0;
                for (off_p, chunk) in chunks[p_head..p_end].iter_mut().enumerate() {
                    let col_off = (k0 + p_head + off_p) * lda + row;
                    let (src, _) = data[col_off..col_off + MR].as_chunks::<4>();
                    let (out, _) = chunk.as_chunks_mut::<4>();
                    let (v0, v1) = (loadu_pd4(&src[0]), loadu_pd4(&src[1]));
                    if CHECK {
                        flag0 = accum_ordinary(flag0, v0);
                        flag1 = accum_ordinary(flag1, v1);
                    }
                    storeu_pd4(&mut out[0], v0);
                    storeu_pd4(&mut out[1], v1);
                }
            }
        }
    } else if let Some((data, lda)) = a.try_strided_row_major() {
        let kc4 = kc / 4 * 4;
        for s_idx in 0..full_strips {
            let (ir, off) = (s_idx * MR, s_idx * step);
            let base = (r0 + ir) * lda + k0;
            let s: [&[f64]; MR] = std::array::from_fn(|d| &data[base + d * lda..][..kc]);
            let sc: [&[[f64; 4]]; MR] = std::array::from_fn(|d| s[d].as_chunks::<4>().0);
            let chunks = dst[off..off + step].as_chunks_mut::<MR>().0;
            for (blk, out4) in chunks[..kc4].as_chunks_mut::<4>().0.iter_mut().enumerate() {
                let v: [__m256d; MR] = std::array::from_fn(|d| loadu_pd4(&sc[d][blk]));
                if CHECK {
                    for q in 0..4 {
                        flag0 = accum_ordinary(flag0, v[2 * q]);
                        flag1 = accum_ordinary(flag1, v[2 * q + 1]);
                    }
                }
                let top = transpose4([v[0], v[1], v[2], v[3]]);
                let bot = transpose4([v[4], v[5], v[6], v[7]]);
                for (q, col_dst) in out4.iter_mut().enumerate() {
                    let (out, _) = col_dst.as_chunks_mut::<4>();
                    storeu_pd4(&mut out[0], top[q]);
                    storeu_pd4(&mut out[1], bot[q]);
                }
            }
            for (p, chunk) in chunks.iter_mut().enumerate().take(kc).skip(kc4) {
                let vals: [f64; MR] = std::array::from_fn(|d| s[d][p]);
                *chunk = vals;
                if CHECK {
                    scalar_ok &= vals.iter().all(|&v| ordinary(v));
                }
            }
        }
    } else {
        handled_rem = true;
        super::packing::pack_a_panel(a, r0, mc, k0, kc, dst);
        if CHECK {
            scalar_ok &= full_range_check_avx2(&dst[..total]);
        }
    }
    let ir = full_strips * MR;
    if !handled_rem && ir < mc {
        let rem_dst = &mut dst[full_strips * step..total];
        super::packing::pack_a_micro_8(a, r0 + ir, mc - ir, k0, kc, rem_dst);
        if CHECK {
            scalar_ok &= full_range_check_avx2(rem_dst);
        }
    }
    !CHECK || (scalar_ok && check_flag_or_packed(_mm256_or_si256(flag0, flag1), &dst[..total]))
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
    let (total, step, full_strips) = (packed_b_elems(nc, kc), NR * kc, nc / NR);
    let (mut flag0, mut flag1, mut scalar_ok) =
        (_mm256_setzero_si256(), _mm256_setzero_si256(), true);
    let mut handled_rem = false;

    if let Some((data, ldb)) = b.try_strided_col_major() {
        let kc4 = kc / 4 * 4;
        for s_idx in 0..full_strips {
            let (jr, off) = (s_idx * NR, s_idx * step);
            let base = (c0 + jr) * ldb + k0;
            let s: [&[f64]; NR] = std::array::from_fn(|d| &data[base + d * ldb..][..kc]);
            let sc: [&[[f64; 4]]; NR] = std::array::from_fn(|d| s[d].as_chunks::<4>().0);
            let chunks = dst[off..off + step].as_chunks_mut::<NR>().0;
            for (blk, out4) in chunks[..kc4].as_chunks_mut::<4>().0.iter_mut().enumerate() {
                let v: [__m256d; NR] = std::array::from_fn(|d| loadu_pd4(&sc[d][blk]));
                if CHECK {
                    for q in 0..3 {
                        flag0 = accum_ordinary(flag0, v[2 * q]);
                        flag1 = accum_ordinary(flag1, v[2 * q + 1]);
                    }
                }
                let rows = transpose_4x6_half(v);
                for (col_dst, &(r4, r2)) in out4.iter_mut().zip(rows.iter()) {
                    let (head, tail) = col_dst.split_at_mut(4);
                    storeu_pd4(&mut head.as_chunks_mut::<4>().0[0], r4);
                    storeu_pd2(&mut tail.as_chunks_mut::<2>().0[0], r2);
                }
            }
            for (p, chunk) in chunks.iter_mut().enumerate().take(kc).skip(kc4) {
                let vals: [f64; NR] = std::array::from_fn(|d| s[d][p]);
                *chunk = vals;
                if CHECK {
                    scalar_ok &= vals.iter().all(|&v| ordinary(v));
                }
            }
        }
    } else if let Some((data, ldb)) = b.try_strided_row_major() {
        let p_band = if ldb.saturating_mul(kc) > 32_768 {
            32
        } else {
            kc.max(1)
        };
        for p_head in (0..kc).step_by(p_band) {
            let p_end = (p_head + p_band).min(kc);
            for s in 0..full_strips {
                let col = c0 + s * NR;
                let chunks = dst[s * step..(s + 1) * step].as_chunks_mut::<NR>().0;
                for (off_p, chunk) in chunks[p_head..p_end].iter_mut().enumerate() {
                    let row_off = (k0 + p_head + off_p) * ldb + col;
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
            }
        }
    } else {
        handled_rem = true;
        super::packing::pack_b_panel(b, k0, kc, c0, nc, dst);
        if CHECK {
            scalar_ok &= full_range_check_avx2(&dst[..total]);
        }
    }
    let jr = full_strips * NR;
    if !handled_rem && jr < nc {
        let rem_dst = &mut dst[full_strips * step..total];
        super::packing::pack_b_micro_6(b, k0, kc, c0 + jr, nc - jr, rem_dst);
        if CHECK {
            scalar_ok &= full_range_check_avx2(rem_dst);
        }
    }
    !CHECK || (scalar_ok && check_flag_or_packed(_mm256_or_si256(flag0, flag1), &dst[..total]))
}

/// Sequential AVX2 16-row strip packing matching `packing_par::pack_overwrite_strips`, fused with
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

#[inline(never)]
#[target_feature(enable = "avx2,fma")]
fn strided_ordinary_avx2(data: &[f64], stride: usize, len: usize, count: usize) -> bool {
    let mut flag = _mm256_setzero_si256();
    for k in 0..count {
        let s = &data[k * stride..k * stride + len];
        let (vecs, tail) = s.as_chunks::<4>();
        for v in vecs {
            flag = accum_ordinary(flag, loadu_pd4(v));
        }
        if !tail.iter().all(|&x| ordinary(x)) {
            return false;
        }
    }
    _mm256_testz_si256(flag, _mm256_set1_epi64x(0x600 << 52)) != 0
        || (0..count).all(|k| full_range_check_avx2(&data[k * stride..k * stride + len]))
}

#[inline]
#[target_feature(enable = "avx2,fma")]
fn is_ordinary_mat_avx2(a: MatRef<'_, f64>) -> bool {
    if a.is_empty() {
        return true;
    }
    if let Some(flat) = a
        .try_as_col_major_slice()
        .or_else(|| a.try_as_row_major_slice())
    {
        return ordinary_strips([flat]);
    }
    if let Some((d, st)) = a.try_strided_col_major() {
        return strided_ordinary_avx2(d, st, a.nrows(), a.ncols());
    }
    if let Some((d, st)) = a.try_strided_row_major() {
        return strided_ordinary_avx2(d, st, a.ncols(), a.nrows());
    }
    is_ordinary_mat_fast(a)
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
        if !is_ordinary_mat_avx2(a) || (beta != 0.0 && !is_ordinary_mat_avx2(c.as_ref())) {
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
        let jr_tail = if aligned_a {
            let a_row_chunks = &a_chunks[(row_off + ir) / MR..];
            for jr in (0..full_jr).step_by(NR) {
                let pb = pb_buf[jr * k..jr * k + NR * k].as_chunks::<NR>().0;
                let tc = ([ir, jr, 0, 0, MR, NR], (alpha, beta, true));
                commit_plan_packed_b_strided::<TRI_NONE>(c, tc, k, a_row_chunks, a_step, pb);
            }
            full_jr
        } else {
            0
        };
        let lp = LeftPanel::ColMajor {
            data: a_data,
            lda,
            row0: row_off + ir,
            col0: 0,
        };
        for jr in (jr_tail..n).step_by(NR) {
            let pb = RightPanel::Packed(&pb_buf[jr * k..jr * k + NR * k]);
            gemm_tile_colmajor_avx2(
                c,
                ir,
                jr,
                mr_tile,
                (n - jr).min(NR),
                k,
                lp,
                pb,
                alpha,
                beta,
                true,
            );
        }
    }
    true
}

#[inline]
pub(super) fn is_ordinary_c_mode<const MODE: u8>(c: MatRef<'_, f64>) -> bool {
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
                && !matches!(b.submatrix(0, nc0, kc0, n - nc0), Ok(s) if is_ordinary_mat_avx2(s)))
                || (kc0 < k
                    && !matches!(b.submatrix(kc0, 0, k - kc0, n), Ok(s) if is_ordinary_mat_avx2(s)))
            {
                return false;
            }
        } else if !is_ordinary_mat_avx2(b) {
            return false;
        }

        if plan.left.is_none() {
            let pa_used = packed_a_elems(mc0, kc0);
            if !pack_a_panel_avx2::<true>(a, 0, mc0, 0, kc0, &mut pack_a[..pa_used]) {
                return false;
            }
            if (mc0 < m
                && !matches!(a.submatrix(mc0, 0, m - mc0, kc0), Ok(s) if is_ordinary_mat_avx2(s)))
                || (kc0 < k
                    && !matches!(a.submatrix(0, kc0, m, k - kc0), Ok(s) if is_ordinary_mat_avx2(s)))
            {
                return false;
            }
        } else if !is_ordinary_mat_avx2(a) {
            return false;
        }
    }

    if beta != 0.0
        && !(if MODE == TRI_NONE {
            is_ordinary_mat_avx2(c.as_ref())
        } else {
            is_ordinary_c_mode::<MODE>(c.as_ref())
        })
    {
        return false;
    }

    blis_macro_loop_avx2::<MODE, true>(
        beta, &mut c, alpha, a, b, 0, 0, max_nc, pack_a, pack_b, plan,
    );
    true
}

#[inline]
#[target_feature(enable = "avx2,fma")]
fn accum_4x6_half<const BOT: bool>(
    a_rows: &[[f64; MR]],
    a_step: usize,
    cols: Option<[&[f64]; NR]>,
    pb: &[[f64; NR]],
    kc: usize,
) -> [__m256d; NR] {
    let z = _mm256_setzero_pd();
    let (mut c0, mut c1, mut c2, mut c3, mut c4, mut c5) = (z, z, z, z, z, z);
    let h = usize::from(BOT);
    if kc == 0 {
        return [c0, c1, c2, c3, c4, c5];
    }
    macro_rules! step4 {
        ($ac:expr, [$b0:expr, $b1:expr, $b2:expr, $b3:expr, $b4:expr, $b5:expr]) => {{
            let av = loadu_pd4(&$ac.as_chunks::<4>().0[h]);
            let (mut e, mut o) = (_mm256_set1_pd($b0), _mm256_set1_pd($b1));
            c0 = _mm256_fmadd_pd(av, e, c0);
            e = _mm256_set1_pd($b2);
            c1 = _mm256_fmadd_pd(av, o, c1);
            o = _mm256_set1_pd($b3);
            c2 = _mm256_fmadd_pd(av, e, c2);
            e = _mm256_set1_pd($b4);
            c3 = _mm256_fmadd_pd(av, o, c3);
            o = _mm256_set1_pd($b5);
            c4 = _mm256_fmadd_pd(av, e, c4);
            c5 = _mm256_fmadd_pd(av, o, c5);
        }};
    }
    let mut ac = a_rows.chunks(a_step.max(1));
    if let Some(bc) = cols {
        let [b0, b1, b2, b3, b4, b5] = bc.map(|s| &s[..kc]);
        for (((((&x0, &x1), &x2), &x3), &x4), &x5) in
            b0.iter().zip(b1).zip(b2).zip(b3).zip(b4).zip(b5)
        {
            if let Some(c) = ac.next() {
                step4!(c[0], [x0, x1, x2, x3, x4, x5]);
            }
        }
    } else {
        for br in &pb[..kc] {
            if let Some(c) = ac.next() {
                step4!(c[0], [br[0], br[1], br[2], br[3], br[4], br[5]]);
            }
        }
    }
    [c0, c1, c2, c3, c4, c5]
}

type TileOutCtx = ([usize; 6], (f64, f64, bool));

#[inline(never)]
#[target_feature(enable = "avx2,fma")]
fn commit_plan_half_4x6<const MODE: u8, const BOT: bool>(
    c: &mut MatMut<'_, f64>,
    tc: TileOutCtx,
    kc: usize,
    rs: (&[[f64; MR]], usize),
    cols: Option<[&[f64]; NR]>,
    pb: &[[f64; NR]],
) {
    let half = accum_4x6_half::<BOT>(rs.0, rs.1, cols, pb, kc);
    let ([i, j, r_off, c_off, mr, nr], (alpha, beta, first_k)) = tc;
    if MODE != TRI_NONE
        && nr == NR
        && let Some(cols6) = c.col_slices_6_mut(i, j, mr)
    {
        let (gi0, gj0, eff) = (r_off + i, c_off + j, if first_k { beta } else { 1.0 });
        let v2 = (_mm256_set1_pd(alpha), _mm256_set1_pd(eff));
        let sc = (alpha, beta, eff, first_k);
        for (dj, (col_s, &hv)) in cols6.into_iter().zip(&half).enumerate() {
            let gj = gj0 + dj;
            let (r0, r1) = if MODE == TRI_LOWER {
                (gj.saturating_sub(gi0), mr)
            } else if gj < gi0 {
                (1, 0)
            } else {
                (0, (gj - gi0 + 1).min(mr))
            };
            let (s0, s1) = if BOT {
                (r0.saturating_sub(4), r1.saturating_sub(4))
            } else {
                (r0.min(4), r1.min(4))
            };
            if s0 < s1 {
                let base = if BOT { 4 + s0 } else { s0 };
                commit_half_subrange_avx2(&mut col_s[base..base + (s1 - s0)], hv, (s0, s1), v2, sc);
            }
        }
        return;
    }
    let acc = Acc8x6::from_half::<BOT>(half);
    commit_acc_mode_8x6!(
        MODE,
        c,
        (i, j, r_off, c_off, mr, nr),
        acc,
        (alpha, beta, first_k)
    );
}

macro_rules! def_commit_plan {
    ($fn_name:ident ( $kc:ident : usize $(, $arg:ident : $ty:ty)* ) => $acc:expr) => {
        #[inline(never)]
        #[target_feature(enable = "avx2,fma")]
        fn $fn_name<const MODE: u8>(
            c: &mut MatMut<'_, f64>, tc: TileOutCtx, $kc: usize $(, $arg : $ty)*
        ) {
            let acc = if $kc == 0 { Acc8x6::zero() } else { $acc };
            let ([i, j, r_off, c_off, mr, nr], (alpha, beta, first_k)) = tc;
            commit_acc_mode_8x6!(MODE, c, (i, j, r_off, c_off, mr, nr), acc, (alpha, beta, first_k));
        }
    };
}

def_commit_plan!(commit_plan_col_b_step1(kc: usize, a: &[[f64; MR]], cols: [&[f64]; NR]) =>
    accum_8x_w_2x!(step1_cols 6, &a[..kc], slice_b_cols::<6>(cols, kc)));
def_commit_plan!(commit_plan_col_b_strided(kc: usize, a: &[[f64; MR]], step: usize, cols: [&[f64]; NR]) =>
    accum_8x_w_2x!(strided_cols 6, a, step, slice_b_cols::<6>(cols, kc)));
def_commit_plan!(commit_plan_packed_b_strided(kc: usize, a: &[[f64; MR]], step: usize, pb: &[[f64; NR]]) =>
    accum_8x_w_2x!(strided_rows 6, a, step, &pb[..kc]));
def_commit_plan!(commit_plan_packed_ab(kc: usize, pa: &[f64], pb: &[f64]) =>
    accum_8x_w_2x!(step1_rows 6, &pa.as_chunks::<MR>().0[..kc], &pb.as_chunks::<NR>().0[..kc]));

macro_rules! def_strip_plan {
    ($fn_name:ident ( $tiles:ident, $kc:ident : usize $(, $arg:ident : $ty:ty)* ) => $prep:stmt => |$t:ident| $acc:expr) => {
        #[inline(never)]
        #[target_feature(enable = "avx2,fma")]
        fn $fn_name(
            cols6: [&mut [f64]; NR], $tiles: usize, (alpha, eff): (f64, f64), $kc: usize $(, $arg : $ty)*
        ) {
            let mut out = cols6.map(|s| &mut s.as_chunks_mut::<MR>().0[..$tiles]);
            $prep
            for $t in 0..$tiles {
                let pairs = (if $kc == 0 { Acc8x6::zero() } else { $acc }).col_pairs();
                let (av, bv) = (_mm256_set1_pd(alpha), _mm256_set1_pd(eff));
                for (c_col, &pair) in out.iter_mut().zip(&pairs) {
                    store_col8_pair!(c_col[$t], pair, (alpha, eff), (av, bv));
                }
            }
        }
    };
}

def_strip_plan!(strip_col_b_step1(tiles, kc: usize, pa: &[[f64; MR]], cols: [&[f64]; NR]) =>
    let (pa, cols) = (&pa[..tiles * kc], slice_b_cols::<6>(cols, kc)) => |t|
    accum_8x_w_2x!(step1_cols 6, &pa[t * kc..(t + 1) * kc], cols));
def_strip_plan!(strip_col_b_strided(tiles, kc: usize, a: &[[f64; MR]], step: usize, cols: [&[f64]; NR]) =>
    let cols = slice_b_cols::<6>(cols, kc) => |t|
    accum_8x_w_2x!(strided_cols 6, &a[t..], step, cols));
def_strip_plan!(strip_packed_b_strided(tiles, kc: usize, a: &[[f64; MR]], step: usize, pb: &[[f64; NR]]) =>
    let pb = &pb[..kc] => |t|
    accum_8x_w_2x!(strided_rows 6, &a[t..], step, pb));
def_strip_plan!(strip_packed_ab(tiles, kc: usize, pa: &[[f64; MR]], pb: &[[f64; NR]]) =>
    let (pa, pb) = (&pa[..tiles * kc], &pb[..kc]) => |t|
    accum_8x_w_2x!(step1_rows 6, &pa[t * kc..(t + 1) * kc], pb));

#[inline(never)]
#[target_feature(enable = "avx2,fma")]
#[allow(
    clippy::too_many_arguments,
    reason = "Outlined inner ir-strip driver isolates GPR pressure from outer 4 BLIS loops."
)]
fn run_blis_jr_strip_avx2<'a, const MODE: u8>(
    c_slab: &mut MatMut<'_, f64>,
    plan: DirectPlan<'_>,
    left_chunks: Option<(&'a [[f64; MR]], usize)>,
    cols: Option<[&[f64]; NR]>,
    rem_rp: Option<RightPanel<'_>>,
    (pack_a_mc, pack_b): (&[f64], &[f64]),
    [row_off, col_off, i0, j0, jr, p0, mc, kc]: [usize; 8],
    (ir_start, ir_end, nr_tile): (usize, usize, usize),
    sc: (f64, f64, bool),
) {
    let (gi_ic_min, gj_jr_min, a_step) = (row_off + i0, col_off + j0 + jr, MR * kc);
    let (mut rect0, mut rect1) = (ir_end, ir_end);
    if nr_tile == NR {
        let mut ir = ir_start;
        while ir < ir_end {
            if mc - ir >= MR && tile_is_full_rect::<MODE>(gi_ic_min + ir, gj_jr_min, MR, NR) {
                if rect0 == ir_end {
                    rect0 = ir;
                }
                rect1 = ir + MR;
            } else if rect0 < ir_end {
                break;
            }
            ir += MR;
        }
    }
    let a_at =
        |d: &'a [[f64; MR]], st: usize, gi: usize| -> &'a [[f64; MR]] { &d[p0 * st + gi / MR..] };
    let run_edge = |c: &mut MatMut<'_, f64>, lo: usize, hi: usize| {
        for ir in (lo..hi).step_by(MR) {
            let (mr_tile, gi_tile) = ((mc - ir).min(MR), gi_ic_min + ir);
            let pa_s = || &pack_a_mc[ir * kc..ir * kc + a_step];
            let pb_s = || &pack_b[jr * kc..jr * kc + NR * kc];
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
                    None => LeftPanel::Packed(pa_s()),
                };
                let (ri, rj) = (i0 + ir, j0 + jr);
                gemm_tile_colmajor_avx2(c, ri, rj, mr_tile, nr_tile, kc, lp, rp, sc.0, sc.1, sc.2);
                continue;
            }
            let tc = ([i0 + ir, j0 + jr, row_off, col_off, mr_tile, nr_tile], sc);
            let half_lo = MODE == TRI_LOWER && gi_tile + 4 <= gj_jr_min;
            let half_up = MODE == TRI_UPPER && (mr_tile <= 4 || gi_tile + 4 >= gj_jr_min + nr_tile);
            if half_lo || half_up {
                let rs = match left_chunks {
                    Some((d, st)) => (a_at(d, st, gi_tile), st),
                    None => (pa_s().as_chunks::<MR>().0, 1),
                };
                let pb = if cols.is_some() {
                    &[][..]
                } else {
                    pb_s().as_chunks::<NR>().0
                };
                if half_lo {
                    commit_plan_half_4x6::<MODE, true>(c, tc, kc, rs, cols, pb);
                } else {
                    commit_plan_half_4x6::<MODE, false>(c, tc, kc, rs, cols, pb);
                }
            } else if let Some(b_c) = cols {
                match left_chunks {
                    Some((d, st)) => {
                        commit_plan_col_b_strided::<MODE>(c, tc, kc, a_at(d, st, gi_tile), st, b_c)
                    }
                    None => {
                        commit_plan_col_b_step1::<MODE>(c, tc, kc, pa_s().as_chunks::<MR>().0, b_c)
                    }
                }
            } else if let Some((d, st)) = left_chunks {
                let pb_r = pb_s().as_chunks::<NR>().0;
                commit_plan_packed_b_strided::<MODE>(c, tc, kc, a_at(d, st, gi_tile), st, pb_r);
            } else {
                commit_plan_packed_ab::<MODE>(c, tc, kc, pa_s(), pb_s());
            }
        }
    };
    if rect0 < rect1 {
        run_edge(c_slab, ir_start, rect0);
        if let Some(cols6) = c_slab.col_slices_6_mut(i0 + rect0, j0 + jr, rect1 - rect0) {
            let (tiles, ab, gi0) = (
                (rect1 - rect0) / MR,
                (sc.0, if sc.2 { sc.1 } else { 1.0 }),
                gi_ic_min + rect0,
            );
            let pa_r = || &pack_a_mc.as_chunks::<MR>().0[(rect0 / MR) * kc..(rect1 / MR) * kc];
            let pb_r = || &pack_b[jr * kc..jr * kc + NR * kc].as_chunks::<NR>().0[..kc];
            if let Some(columns) = cols {
                let b_s = slice_b_cols::<6>(columns, kc);
                match left_chunks {
                    Some((d, st)) => {
                        strip_col_b_strided(cols6, tiles, ab, kc, a_at(d, st, gi0), st, b_s)
                    }
                    None => strip_col_b_step1(cols6, tiles, ab, kc, pa_r(), b_s),
                }
            } else if let Some((d, st)) = left_chunks {
                strip_packed_b_strided(cols6, tiles, ab, kc, a_at(d, st, gi0), st, pb_r());
            } else {
                strip_packed_ab(cols6, tiles, ab, kc, pa_r(), pb_r());
            }
            run_edge(c_slab, rect1, ir_end);
            return;
        }
        run_edge(c_slab, rect0, ir_end);
        return;
    }
    run_edge(c_slab, ir_start, ir_end);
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
                    if ir_start >= ir_end {
                        continue;
                    }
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
                    run_blis_jr_strip_avx2::<MODE>(
                        c_slab,
                        plan,
                        left_chunks,
                        cols,
                        rem_rp,
                        (pack_a_mc, pack_b),
                        [row_off, col_off, i0, j0, jr, p0, mc, kc],
                        (ir_start, ir_end, nr_tile),
                        (alpha, beta, first_k),
                    );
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
