//! Quarantined `x86_64` AVX2+FMA BLIS register-tiled `8 x 6` Level-3 microkernels (`gemm`, `trsm`,
//! `syrk`, lower-only `syrk_lower` / `syr2k_lower`, fused `O(1)`-workspace `gram_xtwx`) and
//! full-height 16 x 3 GEMM overwrites plus zero-pack direct `8 x 4` / `4 x 4` small-matrix kernels (`<= 32 x 32`).
//!
//! # Register Allocation (`MR = 8, NR = 6`, 16/16 YMM Registers)
//!
//! - `c00..c05`, `c10..c15`: `12` YMM accumulators (`2` vectors of `4 x f64` per column across `6`
//!   columns = `48` `f64` outputs held simultaneously in registers).
//! - `a0`, `a1`: `2` YMM registers streaming `8` contiguous `f64` rows from the packed `A`
//!   micro-panel.
//! - `b_even`, `b_odd`: `2` ping-pong YMM registers broadcasting scalar entries from the `B`
//!   micro-panel overlapped with `vfmadd231pd`.
//! - Target register budget in the `K`-loop: `12 + 2 + 2 = 16` YMM registers.

#![allow(
    unsafe_code,
    reason = "Runtime-checked calls to AVX2+FMA microkernels."
)]

use std::arch::x86_64::{
    __m128d, __m256d, _mm_fmadd_pd, _mm_mul_pd, _mm_set1_pd, _mm256_castpd128_pd256,
    _mm256_castpd256_pd128, _mm256_extractf128_pd, _mm256_fmadd_pd, _mm256_insertf128_pd,
    _mm256_mul_pd, _mm256_permute2f128_pd, _mm256_set1_pd, _mm256_setzero_pd, _mm256_unpackhi_pd,
    _mm256_unpacklo_pd,
};

use super::stream::StripPanel;
use super::x86_avx2_direct::{
    commit_col8_avx2, commit_scalar_entry, loadu_pd2, loadu_pd4, prefetch_tile, storeu_pd2,
    storeu_pd4, try_gemm_direct_small_avx2_fma, try_syrk_lower_direct_small_avx2_fma,
};
use crate::blas3::scale_or_zero_symmetric;
use linearspan_core::{MatMut, MatRef, Par, Result, Workspace, WorkspaceFrame};

use super::packing::{
    DIRECT_SMALL_DIM_MAX, DIRECT_SMALL_K_MAX, DirectColumns, KC, MC, MICRO_KC, MR, NC, NR,
    blis_single_slab_scratch_elems, distribute_columns, is_small_gemm, is_small_symmetric,
    mirror_lower_to_upper, pack_a_micro_8, pack_a_panel, pack_b_micro_6, pack_b_panel,
    pack_b_weighted_micro_6, pack_b_weighted_panel, pack_overwrite_strips, packed_a_elems,
    packed_b_elems, run_symmetric_lower_packed, scale_or_zero_mat,
};
#[cfg(feature = "rayon")]
use super::packing::{resolve_blis_par_slabs, run_blis_par_slabs};

/// Runtime check for `x86_64` AVX2 + FMA support (cached atomically by `std::arch`).
#[inline]
#[must_use]
pub(crate) fn has_avx2_fma() -> bool {
    std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
}

/// `12`-YMM register accumulator tile representing an `8 x 6` column-major block of `f64`s.
#[derive(Clone, Copy)]
pub(super) struct Acc8x6 {
    c00: __m256d,
    c10: __m256d,
    c01: __m256d,
    c11: __m256d,
    c02: __m256d,
    c12: __m256d,
    c03: __m256d,
    c13: __m256d,
    c04: __m256d,
    c14: __m256d,
    c05: __m256d,
    c15: __m256d,
}

impl Acc8x6 {
    #[inline]
    #[target_feature(enable = "avx2,fma")]
    fn zero() -> Self {
        let z = _mm256_setzero_pd();
        Self {
            c00: z,
            c10: z,
            c01: z,
            c11: z,
            c02: z,
            c12: z,
            c03: z,
            c13: z,
            c04: z,
            c14: z,
            c05: z,
            c15: z,
        }
    }

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    pub(super) fn to_cols(self) -> [[f64; MR]; NR] {
        let mut out = [[0.0_f64; MR]; NR];
        let store_col = |dst: &mut [f64; MR], top: __m256d, bot: __m256d| {
            let (chunks, _) = dst.as_chunks_mut::<4>();
            storeu_pd4(&mut chunks[0], top);
            storeu_pd4(&mut chunks[1], bot);
        };
        store_col(&mut out[0], self.c00, self.c10);
        store_col(&mut out[1], self.c01, self.c11);
        store_col(&mut out[2], self.c02, self.c12);
        store_col(&mut out[3], self.c03, self.c13);
        store_col(&mut out[4], self.c04, self.c14);
        store_col(&mut out[5], self.c05, self.c15);
        out
    }
}

/// Single rank-1 outer product update `C_8x6 += a_8 * b_6^T` using strictly `12 + 2 + 2 = 16`
/// YMM registers. Paired broadcasts update both top vectors before reloading `even`.
macro_rules! rank1_update_8x6 {
    ($tile:ident, $a:expr, $b:expr) => {
        rank1_update_8x6!($tile, $a, $b, false)
    };
    ($tile:ident, $a:expr, $b:expr, $paired:expr) => {{
        let (a, _) = $a.as_chunks::<4>();
        let (a0, a1) = (loadu_pd4(&a[0]), loadu_pd4(&a[1]));
        let b = $b;
        let (mut even, mut odd) = (_mm256_set1_pd(b[0]), _mm256_set1_pd(b[1]));
        macro_rules! pair {
            ($tl:ident, $tr:ident, $bl:ident, $br:ident, $reload:expr) => {{
                $tile.$tl = _mm256_fmadd_pd(a0, even, $tile.$tl);
                if $paired {
                    $tile.$tr = _mm256_fmadd_pd(a0, odd, $tile.$tr);
                }
                $tile.$bl = _mm256_fmadd_pd(a1, even, $tile.$bl);
                if !$paired {
                    $reload;
                    $tile.$tr = _mm256_fmadd_pd(a0, odd, $tile.$tr);
                }
                $tile.$br = _mm256_fmadd_pd(a1, odd, $tile.$br);
                if $paired {
                    $reload;
                }
            }};
        }
        pair!(c00, c01, c10, c11, even = _mm256_set1_pd(b[2]));
        odd = _mm256_set1_pd(b[3]);
        pair!(c02, c03, c12, c13, even = _mm256_set1_pd(b[4]));
        odd = _mm256_set1_pd(b[5]);
        pair!(c04, c05, c14, c15, {});
    }};
}

/// The packed streams are contiguous. Unroll twice to avoid the extra
/// register spills of a longer loop while preserving increasing FMA order.
#[inline]
#[target_feature(enable = "avx2,fma")]
fn accumulate_8x6_packed(mut acc: Acc8x6, pa: &[f64], pb: &[f64]) -> Acc8x6 {
    let (a, _) = pa.as_chunks::<MR>();
    let (b, _) = pb.as_chunks::<NR>();
    let (a_pairs, a_tail) = a.as_chunks::<2>();
    let (b_pairs, b_tail) = b.as_chunks::<2>();
    for (ap, bp) in a_pairs.iter().zip(b_pairs) {
        rank1_update_8x6!(acc, ap[0], bp[0]);
        rank1_update_8x6!(acc, ap[1], bp[1]);
    }
    if let ([a_last], [b_last]) = (a_tail, b_tail) {
        rank1_update_8x6!(acc, a_last, b_last);
    }
    acc
}

/// Read one MR-row block from each column. P groups broadcasts in pairs.
#[inline]
#[target_feature(enable = "avx2,fma")]
pub(super) fn stream_tile<const P: bool>(
    a: &[[f64; MR]],
    step: usize,
    b: [&[f64]; NR],
    take: impl Fn(&[[f64; MR]]) -> [f64; MR],
) -> Acc8x6 {
    let [b0, b1, b2, b3, b4, b5] = b;
    let mut acc = Acc8x6::zero();
    for (p, col) in a.chunks(step).enumerate() {
        let left = take(col);
        rank1_update_8x6!(acc, left, [b0[p], b1[p], b2[p], b3[p], b4[p], b5[p]], P);
    }
    acc
}

/// Six unit-stride B columns. P pairs the top FMAs on packed overwrites.
#[inline]
#[target_feature(enable = "avx2,fma")]
fn accumulate_8x6_columns<const P: bool>(a: &[[f64; MR]], step: usize, b: [&[f64]; NR]) -> Acc8x6 {
    let [b0, b1, b2, b3, b4, b5] = b;
    let mut acc = Acc8x6::zero();
    for p in 0..b0.len() {
        let left = &a[p * step];
        rank1_update_8x6!(acc, left, [b0[p], b1[p], b2[p], b3[p], b4[p], b5[p]], P);
    }
    acc
}

/// In-register transpose of `6` column vectors (`4` rows each) into `4` contiguous `6`-element
/// row pairs `(__m256d, __m128d)`.
#[inline]
#[target_feature(enable = "avx2,fma")]
fn transpose_4x6_half(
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
#[inline]
#[target_feature(enable = "avx2,fma")]
#[allow(
    clippy::too_many_arguments,
    reason = "Internal microkernel epilogue avoids extra struct indirection in hot loops."
)]
fn commit_tile_rect_8x6(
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

        // Unified Fast Path 1: Packed OR strided column-major C (`0` submatrix_mut calls!).
        if nr_tile == NR {
            if let Some(cols6) = c.col_slices_6_mut(i_base, j_base, MR) {
                for (col_s, &(top, bot)) in cols6.into_iter().zip(cols_ymm.iter()) {
                    commit_col8_avx2(col_s, top, bot, alpha_v4, beta_v4, beta, first_k);
                }
                return;
            }
            // Unified Fast Path 2: Packed OR strided row-major C via 8-row slice borrow.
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
            // Vectorize full-height right-edge column remainders (`nr_tile` in `1..=5`).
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
fn commit_tile_lower_8x6(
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

/// Small-matrix direct/stack-micro-tiled AVX2+FMA GEMM kernel over an output slab `c_slab`,
/// bypassing `Workspace` allocation and full panel packing while maintaining 0-ULP equivalence
/// with [`gemm_slab_packed_avx2_fma`].
#[target_feature(enable = "avx2,fma")]
fn gemm_slab_small_avx2_fma(
    beta: f64,
    mut c_slab: MatMut<'_, f64>,
    alpha: f64,
    a: MatRef<'_, f64>,
    b: MatRef<'_, f64>,
    row_off: usize,
    col_off: usize,
) {
    let m = c_slab.nrows();
    let n = c_slab.ncols();
    let k = a.ncols();
    if m == 0 || n == 0 {
        return;
    }
    if k == 0 || alpha == 0.0 {
        scale_or_zero_mat(c_slab, beta);
        return;
    }

    if k <= DIRECT_SMALL_K_MAX
        && let (Ok(a_sub), Ok(b_sub)) = (a.subrows(row_off, m), b.subcols(col_off, n))
        && try_gemm_direct_small_avx2_fma(beta, &mut c_slab, alpha, a_sub, b_sub)
    {
        return;
    }

    let mut a_micro = [0.0_f64; MR * MICRO_KC];
    let mut b_micro = [0.0_f64; NR * MICRO_KC];

    let mut p0 = 0_usize;
    while p0 < k {
        let kc = (k - p0).min(KC);
        let first_k = p0 == 0;

        let mut jr = 0_usize;
        while jr < n {
            let nr_tile = (n - jr).min(NR);
            let mut ir = 0_usize;
            while ir < m {
                let mr_tile = (m - ir).min(MR);
                let mut tile_acc = Acc8x6::zero();
                let mut sub_p = 0_usize;
                while sub_p < kc {
                    let sub_kc = (kc - sub_p).min(MICRO_KC);
                    pack_a_micro_8(
                        a,
                        row_off + ir,
                        mr_tile,
                        p0 + sub_p,
                        sub_kc,
                        &mut a_micro[..MR * sub_kc],
                    );
                    pack_b_micro_6(
                        b,
                        p0 + sub_p,
                        sub_kc,
                        col_off + jr,
                        nr_tile,
                        &mut b_micro[..NR * sub_kc],
                    );
                    tile_acc = accumulate_8x6_packed(
                        tile_acc,
                        &a_micro[..MR * sub_kc],
                        &b_micro[..NR * sub_kc],
                    );
                    sub_p += sub_kc;
                }

                commit_tile_rect_8x6(
                    &mut c_slab,
                    ir,
                    jr,
                    mr_tile,
                    nr_tile,
                    tile_acc,
                    alpha,
                    beta,
                    first_k,
                );
                ir += MR;
            }
            jr += NR;
        }
        p0 += kc;
    }
}

#[target_feature(enable = "avx2,fma")]
fn overwrite_strips<
    const WIDTH: usize,
    const PACKED: bool,
    const ENDS: bool,
    const SINGLE: bool,
>(
    a: &[f64],
    b: &[f64],
    c: &mut [f64],
    panel: StripPanel,
    first: bool,
) {
    let (rows, depth, ldc) = (panel.rows, panel.depth, panel.ldc);
    let a = a.as_chunks::<4>().0;
    let c = c.as_chunks_mut::<4>().0;
    debug_assert!(!ENDS || (first && rows == 16 && !PACKED));
    let step = panel.lda / 4;
    let cols: [&[f64]; WIDTH] = std::array::from_fn(|j| &b[j * panel.ldb..j * panel.ldb + depth]);
    let zero = _mm256_setzero_pd();
    for strip in 0..rows / 16 {
        let i = 4 * strip;
        let data = &a[if PACKED { i * depth } else { i }..];
        let mut acc = [[zero; 4]; WIDTH];
        for p in 0..depth {
            let v = cols.map(|col| _mm256_set1_pd(col[p]));
            for r in 0..4 {
                let x = if PACKED {
                    // The two eight-row halves each contain one vector pair per depth.
                    let half = &data.as_chunks::<2>().0[r / 2 * depth..][..depth];
                    loadu_pd4(&half[p][r % 2])
                } else if ENDS {
                    let vals = data[p * step..p * step + 4].as_flattened();
                    if r == 0 {
                        let tail = &data[p * step + ldc / 4 - 1];
                        let head = _mm256_castpd128_pd256(loadu_pd2(&vals.as_chunks::<2>().0[0]));
                        _mm256_insertf128_pd::<1>(head, loadu_pd2(&tail.as_chunks::<2>().0[1]))
                    } else {
                        loadu_pd4(&vals[2..14].as_chunks::<4>().0[r - 1])
                    }
                } else {
                    loadu_pd4(&data[p * step + r])
                };
                for j in 0..WIDTH {
                    acc[j][r] = _mm256_fmadd_pd(x, v[j], acc[j][r]);
                }
            }
        }
        // Match the packed kernel's KC boundaries. Only the first
        // block overwrites C without reading it (alpha=1, beta=0).
        for (j, result) in acc.iter().enumerate() {
            if ENDS {
                let col = &mut c[j * (ldc / 4)..(j + 1) * (ldc / 4)];
                let flat = col.as_flattened_mut();
                let pairs = flat.as_chunks_mut::<2>().0;
                storeu_pd2(&mut pairs[0], _mm256_castpd256_pd128(result[0]));
                let tail = _mm256_extractf128_pd::<1>(result[0]);
                storeu_pd2(&mut pairs[ldc / 2 - 1], tail);
                let middle = flat[2..14].as_chunks_mut::<4>().0;
                for (dst, &val) in middle.iter_mut().zip(&result[1..]) {
                    storeu_pd4(dst, val);
                }
                continue;
            }
            let dst = j * (ldc / 16) + strip;
            for (slot, &value) in c.as_chunks_mut::<4>().0[dst].iter_mut().zip(result) {
                let y = if SINGLE || first {
                    value
                } else {
                    _mm256_fmadd_pd(_mm256_set1_pd(1.), value, loadu_pd4(slot))
                };
                storeu_pd4(slot, y);
            }
        }
    }
}

#[target_feature(enable = "avx2,fma")]
pub(super) fn overwrite_columns<
    const PACKED: bool,
    const ENDS: bool,
    const STREAM: bool,
    const TAIL: bool,
>(
    a: &[f64],
    b: &[f64],
    c: &mut [f64],
    panel: StripPanel,
    first: bool,
    row: usize,
) {
    // Use 8 x 6 where selected and 16 x 3 for the remaining columns.
    let mut start = 0;
    if !TAIL && !ENDS && panel.wide {
        let a = a.as_chunks::<MR>().0;
        for out in c.chunks_exact_mut(NR * panel.ldc) {
            let cols = std::array::from_fn(|j| &b[(start + j) * panel.ldb..][..panel.depth]);
            let out = out[row..].as_chunks_mut::<MR>().0;
            for i in 0..panel.rows / MR {
                let acc = if PACKED {
                    prefetch_tile(out, panel.ldc / MR, i, !first && panel.serial);
                    accumulate_8x6_columns::<true>(&a[i * panel.depth..][..panel.depth], 1, cols)
                } else if STREAM {
                    let step = panel.lda / MR;
                    // The last active column can end before its padding.
                    let part = &a[..a.len().min(step * panel.depth)];
                    stream_tile::<false>(part, step, cols, |col| col[i])
                } else {
                    accumulate_8x6_columns::<false>(&a[i..], panel.lda / MR, cols)
                };
                for (j, col) in acc.to_cols().iter().enumerate() {
                    let p = j * (panel.ldc / MR) + i;
                    for (slot, &v) in out[p].iter_mut().zip(col) {
                        commit_scalar_entry(slot, v, 1., 0., first);
                    }
                }
            }
            start += NR;
        }
    }
    for (tile, out) in c[start * panel.ldc..].chunks_mut(3 * panel.ldc).enumerate() {
        let b = &b[(start + tile * 3) * panel.ldb..];
        let width = out.len() / panel.ldc;
        let out = &mut out[row..];
        match width {
            1 => overwrite_strips::<1, PACKED, ENDS, TAIL>(a, b, out, panel, first),
            2 => overwrite_strips::<2, PACKED, ENDS, TAIL>(a, b, out, panel, first),
            _ => overwrite_strips::<3, PACKED, ENDS, TAIL>(a, b, out, panel, first),
        }
    }
}

/// Share the packed left panel. With at most MC rows per worker and
/// NC >= MC, either orientation fits the public workspace budget.
#[target_feature(enable = "avx2,fma")]
fn overwrite_full_rows(
    c: &mut [f64],
    a: MatRef<'_, f64>,
    b: MatRef<'_, f64>,
    par: Par,
    ws: &mut dyn crate::blas3::PackingScratch,
) -> Result<()> {
    let (m, n, k) = (a.nrows(), b.ncols(), a.ncols());
    #[cfg(feature = "rayon")]
    let count = resolve_blis_par_slabs(m, n, k, false, par, n);
    #[cfg(not(feature = "rayon"))]
    let count = 1;
    let (a, lda) = (a.as_storage_slice(), a.col_stride());
    let (b, ldb) = (b.as_storage_slice(), b.col_stride());

    let make_panel = |rows, depth, wide| StripPanel {
        rows,
        depth,
        lda,
        ldb,
        ldc: m,
        wide,
        serial: count == 1,
    };
    // Join the two ends at a 16-byte offset so the middle can use 32-byte aligned loads.
    let short = lda <= 2 * MC && lda.is_multiple_of(4);
    let addr = a.as_ptr().addr();
    let misaligned = n / 3 >= 32 && !addr.is_multiple_of(32);
    let ends = short && misaligned && addr.is_multiple_of(16) && k <= KC && lda * k <= MC * KC;
    // Stream bounded panels directly when each worker has several
    // strips to process. Larger leading dimensions benefit from packing.
    let medium = count > 1
        && (8 * NR * count..=3 * MC).contains(&n)
        && k <= 2 * KC
        && lda <= 3 * MC
        && lda.is_multiple_of(MR);
    let shape = || count == 1 || !super::x86_avx2_direct::prefer_tall_tile();
    if ends || ((short || medium) && !misaligned) {
        let direct = || lda.is_multiple_of(MR) && (!short || shape());
        distribute_columns(c, m, par, count, direct, |out, col, wide| {
            for p0 in (0..k).step_by(KC) {
                let depth = (k - p0).min(KC);
                let a = &a[p0 * lda..];
                let b = &b[col * ldb + p0..];
                let mut panel = make_panel(m, depth, wide);
                let mut row = 0;
                if ends {
                    let edge = StripPanel { rows: 16, ..panel };
                    overwrite_columns::<false, true, false, false>(a, b, out, edge, true, 0);
                    panel.rows -= 16;
                    row = 14;
                }
                let a = &a[row..];
                if count == 1 {
                    overwrite_columns::<false, false, true, false>(a, b, out, panel, p0 == 0, row);
                } else {
                    overwrite_columns::<false, false, false, false>(a, b, out, panel, p0 == 0, row);
                }
            }
        });
        return Ok(());
    }
    // Balance row blocks to avoid a final pass of tiny tasks.
    let limit = MC * count.min(4);
    let block = m.div_ceil(m.div_ceil(limit)).next_multiple_of(16);
    let capacity = block * k.min(KC);
    let (packed, _) = ws.packing_frame(capacity)?.try_alloc::<f64>(capacity)?;
    for p0 in (0..k).step_by(KC) {
        let depth = (k - p0).min(KC);
        for row in (0..m).step_by(block) {
            let rows = (m - row).min(block);
            let packed = &mut packed[..rows * depth];
            pack_overwrite_strips(packed, &a[p0 * lda + row..], lda, depth, par, count);
            distribute_columns(c, m, par, count, shape, |out, col, wide| {
                let b = &b[col * ldb + p0..];
                let panel = make_panel(rows, depth, wide);
                overwrite_columns::<true, false, false, false>(packed, b, out, panel, p0 == 0, row);
            });
        }
    }
    Ok(())
}

/// Full BLIS cache-blocked (`NC -> KC -> MC -> NR -> MR`) AVX2+FMA GEMM over a single slab.
#[target_feature(enable = "avx2,fma")]
#[allow(
    clippy::too_many_arguments,
    reason = "Internal BLIS slab driver keeps hot parameters in registers with zero allocation."
)]
fn gemm_slab_packed_avx2_fma(
    beta: f64,
    mut c_slab: MatMut<'_, f64>,
    alpha: f64,
    a: MatRef<'_, f64>,
    b: MatRef<'_, f64>,
    row_off: usize,
    col_off: usize,
    scratch: &mut [f64],
    direct: Option<DirectColumns<'_>>,
) {
    let (m, n, k) = (c_slab.nrows(), c_slab.ncols(), a.ncols());
    if m == 0 || n == 0 {
        return;
    }
    if k == 0 || alpha == 0.0 {
        scale_or_zero_mat(c_slab, beta);
        return;
    }

    // LU, pivoted QR and bidiagonalization subtract a shallow product.
    // Reuse one packed B strip across all rows. Stream A only if aligned
    // and within four MC x KC panels (1 MiB), limiting cache misses.
    if alpha == -1.
        && beta == 1.
        && k <= MICRO_KC
        && direct.is_none()
        && b.is_row_major()
        && c_slab.is_col_major()
        && let Some((data, lda)) = a.try_strided_col_major()
        && lda.saturating_mul(k) <= 4 * MC * KC
        && data[row_off..].as_ptr().addr().is_multiple_of(32)
        && m.is_multiple_of(MR)
        && lda.is_multiple_of(MR)
        && let Ok((mut full, tail)) = c_slab.reborrow_mut().split_at_col_mut(n / NR * NR)
    {
        let data = data[row_off..].as_chunks::<MR>().0;
        let step = lda / MR;
        let pb = &mut scratch[..NR * k];
        let mut j0 = 0;
        while let Some(cols) = full.col_slices_6_mut(0, j0, m) {
            pack_b_micro_6(b, 0, k, col_off + j0, NR, pb);
            let mut dst = cols.map(|col| col.as_chunks_mut::<MR>().0);
            for i in 0..m / MR {
                let mut acc = Acc8x6::zero();
                for (p, row) in pb.as_chunks::<NR>().0.iter().enumerate() {
                    rank1_update_8x6!(acc, data[p * step + i], row);
                }
                for (col, values) in dst.iter_mut().zip(acc.to_cols()) {
                    for (slot, v) in col[i].iter_mut().zip(values) {
                        *slot = (-1.0_f64).mul_add(v, *slot);
                    }
                }
            }
            j0 += NR;
        }
        gemm_slab_small_avx2_fma(beta, tail, alpha, a, b, row_off, col_off + j0);
        return;
    }

    let left = direct.and_then(|d| d.left);
    let max_mc = if left.is_none() { m.min(MC) } else { 0 };
    let max_nc = if direct.is_none() { n.min(NC) } else { 0 };
    let max_kc = k.min(KC);
    let (pack_a, rest) = scratch.split_at_mut(packed_a_elems(max_mc, max_kc));
    let pack_b = &mut rest[..packed_b_elems(max_nc, max_kc)];

    let mut j0 = 0_usize;
    while j0 < n {
        let nc = (n - j0).min(NC);
        let mut p0 = 0_usize;
        while p0 < k {
            let kc = (k - p0).min(KC);
            let first_k = p0 == 0;
            if direct.is_none() {
                pack_b_panel(b, p0, kc, col_off + j0, nc, pack_b);
            }

            let mut i0 = 0_usize;
            while i0 < m {
                let mc = (m - i0).min(MC);
                let pa_used = if left.is_some() {
                    0
                } else {
                    packed_a_elems(mc, kc)
                };
                let pack_a_mc = &mut pack_a[..pa_used];
                if left.is_none() {
                    pack_a_panel(a, row_off + i0, mc, p0, kc, pack_a_mc);
                }

                let b_step = NR * kc;
                let a_step = MR * kc;
                for jr in (0..nc).step_by(NR) {
                    let nr_tile = (nc - jr).min(NR);
                    let cols = direct.map(|d| d.columns(col_off + j0 + jr, nr_tile, p0, kc));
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
                            &mut c_slab,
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
}

/// Small-matrix lower-triangle AVX2+FMA kernel for `syrk` and `gram_xtwx` bypassing `Workspace`.
#[target_feature(enable = "avx2,fma")]
fn symmetric_lower_small_avx2_fma(
    beta: f64,
    mut c_slab: MatMut<'_, f64>,
    alpha: f64,
    k: usize,
    pack_a_micro: impl Fn(usize, usize, usize, usize, &mut [f64]),
    pack_b_micro: impl Fn(usize, usize, usize, usize, &mut [f64]),
) {
    let n = c_slab.nrows();
    if n == 0 || k == 0 {
        return;
    }

    let mut a_micro = [0.0_f64; MR * MICRO_KC];
    let mut b_micro = [0.0_f64; NR * MICRO_KC];

    let mut p0 = 0_usize;
    while p0 < k {
        let kc = (k - p0).min(KC);
        let first_k = p0 == 0;

        let mut jr = 0_usize;
        while jr < n {
            let nr_tile = (n - jr).min(NR);
            let mut ir = (jr / MR) * MR;
            while ir < n {
                let mr_tile = (n - ir).min(MR);
                if ir + mr_tile > jr {
                    let mut tile_acc = Acc8x6::zero();
                    let mut sub_p = 0_usize;
                    while sub_p < kc {
                        let sub_kc = (kc - sub_p).min(MICRO_KC);
                        pack_a_micro(ir, mr_tile, p0 + sub_p, sub_kc, &mut a_micro[..MR * sub_kc]);
                        pack_b_micro(jr, nr_tile, p0 + sub_p, sub_kc, &mut b_micro[..NR * sub_kc]);
                        tile_acc = accumulate_8x6_packed(
                            tile_acc,
                            &a_micro[..MR * sub_kc],
                            &b_micro[..NR * sub_kc],
                        );
                        sub_p += sub_kc;
                    }
                    commit_tile_lower_8x6(
                        &mut c_slab,
                        ir,
                        jr,
                        0,
                        0,
                        mr_tile,
                        nr_tile,
                        tile_acc,
                        alpha,
                        beta,
                        first_k,
                    );
                }
                ir += MR;
            }
            jr += NR;
        }
        p0 += kc;
    }
}

/// Full BLIS cache-blocked lower-triangle (`global_i >= global_j`) AVX2+FMA kernel serving
/// `syrk`, `syrk_lower`, `syr2k_lower`, and fused `gram_xtwx` (~2x fewer FLOPs by skipping all
/// strict upper-triangle blocks and micro-tiles).
#[target_feature(enable = "avx2,fma")]
#[allow(
    clippy::too_many_arguments,
    reason = "Internal lower-triangle BLIS slab kernel keeps hot parameters in registers."
)]
fn symmetric_lower_slab_packed_avx2_fma(
    beta: f64,
    mut c_slab: MatMut<'_, f64>,
    alpha: f64,
    k: usize,
    row_off: usize,
    col_off: usize,
    (scratch, shared): (&mut [f64], Option<&[f64]>),
    pack_a_fn: impl Fn(usize, usize, usize, usize, &mut [f64]),
    pack_b_fn: impl Fn(usize, usize, usize, usize, &mut [f64]),
) {
    let m = c_slab.nrows();
    let n = c_slab.ncols();
    if m == 0 || n == 0 || k == 0 {
        return;
    }

    let max_mc = if shared.is_some() { 0 } else { m.min(MC) };
    let max_nc = n.min(NC);
    let max_kc = k.min(KC);
    let pa_cap = packed_a_elems(max_mc, max_kc);
    let pb_cap = packed_b_elems(max_nc, max_kc);
    let (pack_a, rest) = scratch.split_at_mut(pa_cap);
    let pack_b = &mut rest[..pb_cap];

    let mut j0 = 0_usize;
    while j0 < n {
        let nc = (n - j0).min(NC);
        let gj_block_start = col_off + j0;
        if row_off + m <= gj_block_start {
            break;
        }

        let mut p0 = 0_usize;
        while p0 < k {
            let kc = (k - p0).min(KC);
            let first_k = p0 == 0;
            pack_b_fn(gj_block_start, nc, p0, kc, pack_b);

            let b_step = NR * kc;
            let a_step = MR * kc;
            let mut i0 = 0_usize;
            while i0 < m {
                let mc = (m - i0).min(MC);
                let gi_block_end = row_off + i0 + mc;
                if gi_block_end <= gj_block_start {
                    i0 += mc;
                    continue;
                }
                let pa_used = packed_a_elems(mc, kc);
                let pack_a_mc = if let Some(left) = shared {
                    &left[i0 * kc..i0 * kc + pa_used]
                } else {
                    pack_a_fn(row_off + i0, mc, p0, kc, &mut pack_a[..pa_used]);
                    &pack_a[..pa_used]
                };

                let mut jr = 0_usize;
                let mut b_strip = 0_usize;
                while jr < nc {
                    let nr_tile = (nc - jr).min(NR);
                    let gj_tile = gj_block_start + jr;
                    if gi_block_end <= gj_tile {
                        break;
                    }
                    let pb = &pack_b[b_strip..b_strip + b_step];

                    let mut ir = 0_usize;
                    let mut a_strip = 0_usize;
                    while ir < mc {
                        let mr_tile = (mc - ir).min(MR);
                        if row_off + i0 + ir + mr_tile > gj_tile {
                            let pa = &pack_a_mc[a_strip..a_strip + a_step];
                            let acc = accumulate_8x6_packed(Acc8x6::zero(), pa, pb);
                            commit_tile_lower_8x6(
                                &mut c_slab,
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
                        ir += MR;
                        a_strip += a_step;
                    }
                    jr += NR;
                    b_strip += b_step;
                }
                i0 += mc;
            }
            p0 += kc;
        }
        j0 += nc;
    }
}

/// Dispatch entry for `gemm_dispatch_with_frame` when AVX2+FMA is available at runtime.
pub(crate) fn gemm_avx2_with_frame(
    beta: f64,
    c: MatMut<'_, f64>,
    alpha: f64,
    a: MatRef<'_, f64>,
    b: MatRef<'_, f64>,
    par: Par,
    mut frame: WorkspaceFrame<'_>,
) -> Result<()> {
    gemm_avx2(beta, c, alpha, a, b, par, &mut frame)
}

/// Dispatch entry for `gemm_dispatch` when AVX2+FMA is available at runtime.
pub(crate) fn gemm_avx2(
    beta: f64,
    mut c: MatMut<'_, f64>,
    alpha: f64,
    a: MatRef<'_, f64>,
    b: MatRef<'_, f64>,
    par: Par,
    ws: &mut dyn crate::blas3::PackingScratch,
) -> Result<()> {
    debug_assert!(has_avx2_fma());
    let (m, n, k) = (c.nrows(), c.ncols(), a.ncols());
    if m == 0 || n == 0 {
        return Ok(());
    }
    if k == 0 || alpha == 0.0 {
        scale_or_zero_mat(c, beta);
        return Ok(());
    }

    if m <= DIRECT_SMALL_DIM_MAX && n <= DIRECT_SMALL_DIM_MAX && k <= DIRECT_SMALL_K_MAX {
        // SAFETY: `has_avx2_fma()` verified AVX2 and FMA support at entry.
        let handled = unsafe { try_gemm_direct_small_avx2_fma(beta, &mut c, alpha, a, b) };
        if handled {
            return Ok(());
        }
    }

    let min_dim = if cfg!(miri) { 17 } else { 48 };
    let min_depth = if cfg!(miri) { 17 } else { 96 };
    if alpha == 1.0 && beta == 0.0 && m.min(n) >= min_dim && k >= min_depth {
        // Cᵀ = Bᵀ Aᵀ reuses the same streams for row-major products.
        let (left, right, storage) = if c.is_row_major() {
            (b.transpose(), a.transpose(), c.try_as_row_major_slice_mut())
        } else {
            (a, b, c.try_as_col_major_slice_mut())
        };
        if left.nrows().is_multiple_of(16)
            && left.is_col_major()
            && right.is_col_major()
            && let Some(out) = storage
        {
            // SAFETY: AVX2 and FMA were checked at dispatch. Inputs are
            // shared views with validated dimensions. The exclusive output
            // and workspace are split into disjoint checked slices and all
            // vector loads and stores accept unaligned four-value arrays.
            return unsafe { overwrite_full_rows(out, left, right, par, ws) };
        }
    }

    let use_small = is_small_gemm(m, n, k);
    let direct = DirectColumns::select(&c, a, b);
    let scratch_len = |width: usize| {
        if use_small || direct.is_some_and(|d| d.left.is_some()) {
            0
        } else if direct.is_some() {
            packed_a_elems(m.min(MC), k.min(KC))
        } else {
            blis_single_slab_scratch_elems(m, width, k)
        }
    };

    #[cfg(feature = "rayon")]
    {
        let split_cols = c.is_col_major();
        let split_rows = !split_cols && c.is_row_major();
        let split_dim = if split_cols {
            n
        } else if split_rows {
            m
        } else {
            0
        };
        let num_slabs = resolve_blis_par_slabs(m, n, k, false, par, split_dim);
        if num_slabs > 1 {
            // Each boundary rounds to the nearest NR columns, so two
            // endpoint errors together can add at most NR columns.
            let width = if split_cols {
                n.div_ceil(num_slabs).saturating_add(NR).min(n)
            } else {
                n
            };
            let per_slab = scratch_len(width);
            let frame = ws.packing_frame(per_slab * num_slabs)?;
            return run_blis_par_slabs::<false>(
                c,
                par,
                num_slabs,
                per_slab,
                frame,
                |c_part, r_off, c_off, s| {
                    if use_small {
                        // SAFETY: `has_avx2_fma()` verified AVX2 and FMA support at entry.
                        unsafe {
                            gemm_slab_small_avx2_fma(beta, c_part, alpha, a, b, r_off, c_off);
                        }
                    } else {
                        // SAFETY: `has_avx2_fma()` verified AVX2 and FMA support at entry.
                        unsafe {
                            gemm_slab_packed_avx2_fma(
                                beta, c_part, alpha, a, b, r_off, c_off, s, direct,
                            );
                        }
                    }
                },
            );
        }
    }

    #[cfg(not(feature = "rayon"))]
    let _ = par;

    if use_small {
        // SAFETY: `has_avx2_fma()` verified AVX2 and FMA support at entry.
        unsafe {
            gemm_slab_small_avx2_fma(beta, c, alpha, a, b, 0, 0);
        }
        return Ok(());
    }

    let per_slab = scratch_len(n);
    let frame = ws.packing_frame(per_slab)?;
    let (scratch, _) = frame.try_alloc::<f64>(per_slab)?;
    // SAFETY: `has_avx2_fma()` verified AVX2 and FMA support at entry.
    unsafe {
        gemm_slab_packed_avx2_fma(beta, c, alpha, a, b, 0, 0, scratch, direct);
    }
    Ok(())
}

/// Shared AVX2+FMA SYRK implementation with configurable `mirror_upper` (`true` for `syrk_into`,
/// `false` for `syrk_lower_into` used in Cholesky Schur complement updates).
fn syrk_avx2_impl(
    beta: f64,
    mut c: MatMut<'_, f64>,
    alpha: f64,
    a: MatRef<'_, f64>,
    mirror_upper: bool,
    par: Par,
    ws: &mut dyn crate::blas3::PackingScratch,
) -> Result<()> {
    debug_assert!(has_avx2_fma());
    let n = c.nrows();
    let k = a.ncols();
    if n == 0 {
        return Ok(());
    }
    if k == 0 || alpha == 0.0 {
        scale_or_zero_symmetric(c, beta, mirror_upper);
        return Ok(());
    }

    if n <= DIRECT_SMALL_DIM_MAX && k <= DIRECT_SMALL_K_MAX {
        // SAFETY: `has_avx2_fma()` verified AVX2 and FMA support at entry.
        let handled = unsafe { try_syrk_lower_direct_small_avx2_fma(beta, &mut c, alpha, a) };
        if handled {
            if mirror_upper {
                mirror_lower_to_upper(&mut c);
            }
            return Ok(());
        }
    }

    if is_small_symmetric(n, k) {
        let a_t = a.transpose();
        // SAFETY: `has_avx2_fma()` verified AVX2 and FMA support at entry.
        unsafe {
            symmetric_lower_small_avx2_fma(
                beta,
                c.reborrow_mut(),
                alpha,
                k,
                |r0, mr, p0, kc, dst| pack_a_micro_8(a, r0, mr, p0, kc, dst),
                |c0, nr, p0, kc, dst| pack_b_micro_6(a_t, p0, kc, c0, nr, dst),
            );
        }
        if mirror_upper {
            mirror_lower_to_upper(&mut c);
        }
        return Ok(());
    }

    let a_t = a.transpose();
    // With beta zero a full symmetric overwrite is invariant under
    // transposition. Split columns so workers pack disjoint B panels
    // and write contiguous vectors. Lower-only updates keep their layout.
    let min_depth = if cfg!(miri) { 17 } else { 96 };
    let c = if mirror_upper
        && beta == 0.
        && n >= MC
        && k >= min_depth
        && c.try_as_row_major_slice_mut().is_some()
    {
        c.transpose_mut()
    } else {
        c
    };
    super::packing::run_syrk_packed(
        c,
        a,
        mirror_upper,
        beta == 0.,
        par,
        ws,
        |c_part, r_off, c_off, scratch| {
            // SAFETY: `has_avx2_fma()` verified AVX2 and FMA support at entry.
            unsafe {
                symmetric_lower_slab_packed_avx2_fma(
                    beta,
                    c_part,
                    alpha,
                    k,
                    r_off,
                    c_off,
                    scratch,
                    |r0, mc, p0, kc, dst| pack_a_panel(a, r0, mc, p0, kc, dst),
                    |c0, nc, p0, kc, dst| pack_b_panel(a_t, p0, kc, c0, nc, dst),
                );
            }
        },
    )
}

/// Dispatch entry for `syrk_dispatch` ($C \leftarrow \beta C + \alpha A A^\top$, bitwise symmetric).
#[inline]
pub(crate) fn syrk_avx2(
    beta: f64,
    c: MatMut<'_, f64>,
    alpha: f64,
    a: MatRef<'_, f64>,
    par: Par,
    ws: &mut Workspace,
) -> Result<()> {
    syrk_avx2_impl(beta, c, alpha, a, true, par, ws)
}

/// Dispatch entry for `syrk_lower_dispatch` ($C_{ij} \leftarrow \beta C_{ij} + \alpha (A A^\top)_{ij}$
/// for $i \ge j$ only, leaving $i < j$ untouched).
#[inline]
pub(crate) fn syrk_lower_avx2(
    beta: f64,
    c: MatMut<'_, f64>,
    alpha: f64,
    a: MatRef<'_, f64>,
    par: Par,
    ws: &mut dyn crate::blas3::PackingScratch,
) -> Result<()> {
    syrk_avx2_impl(beta, c, alpha, a, false, par, ws)
}

/// Dispatch entry for `syr2k_lower_dispatch` ($C_{ij} \leftarrow \beta C_{ij} + \alpha (A B^\top + B A^\top)_{ij}$
/// for $i \ge j$ only, leaving $i < j$ untouched, ~2x fewer FLOPs than two full GEMMs).
pub(crate) fn syr2k_lower_avx2(
    beta: f64,
    c: MatMut<'_, f64>,
    alpha: f64,
    a: MatRef<'_, f64>,
    b: MatRef<'_, f64>,
    par: Par,
    ws: &mut Workspace,
) -> Result<()> {
    debug_assert!(has_avx2_fma());
    let n = c.nrows();
    let k = a.ncols();
    if n == 0 {
        return Ok(());
    }
    if k == 0 || alpha == 0.0 {
        scale_or_zero_symmetric(c, beta, false);
        return Ok(());
    }

    let a_t = a.transpose();
    let b_t = b.transpose();
    run_symmetric_lower_packed(c, k, false, par, ws, |mut c_part, r_off, c_off, scratch| {
        // SAFETY: `has_avx2_fma()` verified AVX2 and FMA support at entry.
        unsafe {
            symmetric_lower_slab_packed_avx2_fma(
                beta,
                c_part.reborrow_mut(),
                alpha,
                k,
                r_off,
                c_off,
                (scratch, None),
                |r0, mc, p0, kc, dst| pack_a_panel(a, r0, mc, p0, kc, dst),
                |c0, nc, p0, kc, dst| pack_b_panel(b_t, p0, kc, c0, nc, dst),
            );
        }
        // SAFETY: `has_avx2_fma()` verified AVX2 and FMA support at entry.
        unsafe {
            symmetric_lower_slab_packed_avx2_fma(
                1.0,
                c_part,
                alpha,
                k,
                r_off,
                c_off,
                (scratch, None),
                |r0, mc, p0, kc, dst| pack_a_panel(b, r0, mc, p0, kc, dst),
                |c0, nc, p0, kc, dst| pack_b_panel(a_t, p0, kc, c0, nc, dst),
            );
        }
    })
}

/// Dispatch entry for `gram_xtwx_dispatch` ($\text{out} \leftarrow X^\top \operatorname{diag}(w) X$,
/// fused weighted packing, `O(1)` workspace in `n`, signed weights, bitwise symmetric).
pub(crate) fn gram_xtwx_avx2(
    mut out: MatMut<'_, f64>,
    x: MatRef<'_, f64>,
    weights: &[f64],
    par: Par,
    ws: &mut Workspace,
) -> Result<()> {
    debug_assert!(has_avx2_fma());
    let p = out.nrows();
    let n = x.nrows();
    if p == 0 {
        return Ok(());
    }
    if n == 0 {
        out.fill(0.0);
        return Ok(());
    }

    let x_t = x.transpose();
    if p.saturating_mul(p).saturating_mul(n) <= super::packing::SMALL_MNK_MAX {
        // SAFETY: `has_avx2_fma()` verified AVX2 and FMA support at entry.
        unsafe {
            symmetric_lower_small_avx2_fma(
                0.0,
                out.reborrow_mut(),
                1.0,
                n,
                |r0, mr, t0, kc, dst| pack_a_micro_8(x_t, r0, mr, t0, kc, dst),
                |c0, nr, t0, kc, dst| pack_b_weighted_micro_6(x, weights, t0, kc, c0, nr, dst),
            );
        }
        mirror_lower_to_upper(&mut out);
        return Ok(());
    }

    run_symmetric_lower_packed(out, n, true, par, ws, |o_part, r_off, c_off, scratch| {
        // SAFETY: `has_avx2_fma()` verified AVX2 and FMA support at entry.
        unsafe {
            symmetric_lower_slab_packed_avx2_fma(
                0.0,
                o_part,
                1.0,
                n,
                r_off,
                c_off,
                (scratch, None),
                |r0, mc, t0, kc, dst| pack_a_panel(x_t, r0, mc, t0, kc, dst),
                |c0, nc, t0, kc, dst| pack_b_weighted_panel(x, weights, t0, kc, c0, nc, dst),
            );
        }
    })
}

/// The caller checks a square factor, matching RHS width, and every
/// diagonal. Report the complete rectangle, leaving either fringe to the
/// same scalar recurrence as on machines without AVX2.
pub(crate) fn try_trsm_panel(l: MatRef<'_, f64>, b: MatMut<'_, f64>) -> Result<(usize, usize)> {
    if !has_avx2_fma() || b.is_empty() || !b.is_col_major() || b.ncols() > super::TRSM_PANEL_MAX {
        return Ok((0, 0));
    }
    // SAFETY: AVX2 and FMA are checked above. Checked matrix splits
    // separate prior columns from each exclusive output tile. Unaligned
    // loads and stores take only bounded, initialized array references.
    unsafe { trsm_panel_avx2(l, b) }
}

/// For X L^T = B, update six columns together using each eight-row
/// strip of X once. Finish the small triangular solve in registers.
/// Each lane subtracts products in increasing index order and divides
/// by the original diagonal, including for subnormal pivots.
#[target_feature(enable = "avx2,fma")]
fn trsm_panel_avx2(l: MatRef<'_, f64>, mut b: MatMut<'_, f64>) -> Result<(usize, usize)> {
    use std::arch::x86_64::_mm256_div_pd;
    let full = b.ncols() / NR * NR;
    let rows = b.nrows() / MR * MR;
    let mut coeffs = [[0.; NR]; super::TRSM_PANEL_MAX];
    for j in (0..full).step_by(NR) {
        // Store -L for the FMA updates. Only the lower triangle is read.
        for (p, line) in coeffs[..j + NR].iter_mut().enumerate() {
            for (r, v) in line.iter_mut().enumerate().skip(p.saturating_sub(j)) {
                *v = -l[(j + r, p)];
            }
        }
        let (prior, mut rhs) = b.reborrow_mut().split_at_col_mut(j)?;
        let ld = prior.col_stride();
        let x = prior.as_ref().as_storage_slice();
        for i in (0..rows).step_by(MR) {
            let cols = rhs.col_slices_6_mut(i, 0, MR).ok_or_else(|| {
                linearspan_core::Error::InvalidInput {
                    detail: "expected six contiguous TRSM column strips".to_owned(),
                }
            })?;
            let mut a = Acc8x6::zero();
            macro_rules! load {
                ($u:ident, $v:ident, $col:literal) => {{
                    let c = cols[$col].as_chunks::<4>().0;
                    a.$u = loadu_pd4(&c[0]);
                    a.$v = loadu_pd4(&c[1]);
                }};
            }
            load!(c00, c10, 0);
            load!(c01, c11, 1);
            load!(c02, c12, 2);
            load!(c03, c13, 3);
            load!(c04, c14, 4);
            load!(c05, c15, 5);
            for (p, line) in coeffs[..j].iter().enumerate() {
                let base = i + p * ld;
                rank1_update_8x6!(a, x[base..base + MR], line);
            }
            // Divide and commit one column, then apply it to every later
            // column in this tile before solving the next one.
            macro_rules! solve {
                ($u:ident, $v:ident, $col:literal $(, ($tu:ident, $tv:ident, $r:literal))*) => {{
                    let d = _mm256_set1_pd(-coeffs[j + $col][$col]);
                    let lo = _mm256_div_pd(a.$u, d);
                    let hi = _mm256_div_pd(a.$v, d);
                    let c = cols[$col].as_chunks_mut::<4>().0;
                    storeu_pd4(&mut c[0], lo);
                    storeu_pd4(&mut c[1], hi);
                    $(
                        let t = _mm256_set1_pd(coeffs[j + $col][$r]);
                        a.$tu = _mm256_fmadd_pd(lo, t, a.$tu);
                        a.$tv = _mm256_fmadd_pd(hi, t, a.$tv);
                    )*
                }};
            }
            solve!(
                c00,
                c10,
                0,
                (c01, c11, 1),
                (c02, c12, 2),
                (c03, c13, 3),
                (c04, c14, 4),
                (c05, c15, 5)
            );
            solve!(
                c01,
                c11,
                1,
                (c02, c12, 2),
                (c03, c13, 3),
                (c04, c14, 4),
                (c05, c15, 5)
            );
            solve!(c02, c12, 2, (c03, c13, 3), (c04, c14, 4), (c05, c15, 5));
            solve!(c03, c13, 3, (c04, c14, 4), (c05, c15, 5));
            solve!(c04, c14, 4, (c05, c15, 5));
            solve!(c05, c15, 5);
        }
    }
    Ok((rows, full))
}

#[cfg(test)]
mod tests {
    use linearspan_core::{Mat, MatMut, MatRef, Par, Workspace};

    use super::{
        gemm_avx2, gemm_slab_packed_avx2_fma, gemm_slab_small_avx2_fma, gram_xtwx_avx2,
        has_avx2_fma, syr2k_lower_avx2, syrk_avx2, syrk_lower_avx2,
    };
    use crate::blas3::{
        gemm_scalar_into, gram_xtwx_scalar_into, syr2k_lower_scalar_into, syrk_lower_scalar_into,
        syrk_scalar_into,
    };
    use crate::simd::packing::blis_single_slab_scratch_elems;

    fn assert_bitwise_symmetric(m: MatRef<'_, f64>) {
        assert_eq!(m.nrows(), m.ncols());
        for i in 0..m.nrows() {
            for j in (i + 1)..m.ncols() {
                assert_eq!(
                    m[(i, j)].to_bits(),
                    m[(j, i)].to_bits(),
                    "asymmetry at ({i}, {j})"
                );
            }
        }
    }

    fn assert_oracle_parity(got: MatRef<'_, f64>, oracle: MatRef<'_, f64>, k: usize, ctx: &str) {
        assert_eq!(got.shape(), oracle.shape(), "{ctx}: shape mismatch");
        let scale_tol = ((k.max(1) as f64) * f64::EPSILON) * 4.0;
        for i in 0..got.nrows() {
            for j in 0..got.ncols() {
                let g = got[(i, j)];
                let r = oracle[(i, j)];
                if r.is_nan() {
                    assert!(g.is_nan(), "{ctx} ({i},{j}): expected NaN, got {g}");
                    continue;
                }
                if r.is_infinite() {
                    assert_eq!(
                        g.to_bits(),
                        r.to_bits(),
                        "{ctx} ({i},{j}): inf mismatch got={g} ref={r}"
                    );
                    continue;
                }
                let diff = (g - r).abs();
                let bound = scale_tol * r.abs().max(1.0);
                assert!(
                    diff <= bound || g.to_bits() == r.to_bits(),
                    "{ctx} ({i},{j}): got={g:e} ref={r:e} diff={diff:e} > bound={bound:e}"
                );
            }
        }
    }

    #[test]
    fn overwrite_strips_match_ordered_fma_on_padded_panels_in_both_layouts() {
        use super::KC;
        // Compare the raw kernel to the ordered FMA oracle, including subnormal
        // operands. The public wrapper instead retries such operands exactly.
        use crate::blas3::gemm_workspace_bytes;
        use crate::simd::gemm_dispatch_with_frame;
        if !has_avx2_fma() {
            return;
        }
        let cases: &[_] = if cfg!(miri) {
            &[(32, 17, 17, 0, 0), (48, 19, 19, 1, 1)]
        } else {
            &[
                (128, 49, KC + 1, 4, 1),
                (64, 65, 97, 8, 1),
                (128, 127, KC + 1, 0, 0),
                (112, 101, 128, 8, 2),
                (272, 51, KC + 1, 1, 0),
                (288, 52, KC + 3, 2, 2),
                (304, 53, 129, 0, 0),
                (176, 122, KC + 31, 8, 0),
                (336, 129, KC + 33, 16, 4),
                (544, 83, KC + 63, 8, 1),
                (320, 103, 2 * KC + 1, 3, 2),
                (272, 197, KC + 3, 1, 1),
                (272, 197, KC + 1, 8, 4),
                (384, 383, 2 * KC, 0, 0),
                (400, 200, KC + 7, 0, 0),
                (288, 50, 2 * KC + 3, 1, 1),
                (112, 95, 127, 8, 2),
                (112, 96, 127, 8, 2),
                (128, 97, 128, 4, 2),
                (160, 98, 160, 8, 2),
                (224, 99, 192, 4, 2),
                (192, 100, 2 * KC + 3, 8, 0),
                (240, 101, KC + 1, 16, 4),
            ]
        };
        for &(m, n, k, pad, start) in cases {
            let lhs = Mat::from_fn(m + pad, k, |i, p| {
                if i < start || i >= m + start {
                    f64::NAN
                } else {
                    match (i + 3 * p) % 23 {
                        0 => -0.,
                        1 => f64::from_bits(1),
                        2 => 1e200,
                        _ => ((i * 7 + p * 13) % 37) as f64 / 17. - 1.,
                    }
                }
            });
            let rhs = Mat::from_fn(k + 2, n, |p, j| {
                if p == 0 || p > k {
                    f64::INFINITY
                } else if (p + j) % 17 == 0 {
                    -1e-200
                } else {
                    ((p * 19 + j * 3) % 41) as f64 / 19. - 1.
                }
            });
            let a = lhs.as_ref().subrows(start, m).unwrap();
            let b = rhs.as_ref().subrows(1, k).unwrap();
            let expected = Mat::from_fn(m, n, |i, j| {
                let mut sum = 0.;
                for p0 in (0..k).step_by(KC) {
                    let mut block = 0.;
                    for p in p0..k.min(p0 + KC) {
                        block = a[(i, p)].mul_add(b[(p, j)], block);
                    }
                    sum = if p0 == 0 {
                        block
                    } else {
                        1_f64.mul_add(block, sum)
                    };
                }
                sum
            });
            let mut ws = Workspace::new();
            for par in [Par::Seq, Par::Threads(4)] {
                for row in [false, true] {
                    let mut out = Mat::from_fn(m, n, |_, _| f64::NAN);
                    let (x, y, c) = if row {
                        (b.transpose(), a.transpose(), out.as_mut().transpose_mut())
                    } else {
                        (a, b, out.as_mut())
                    };
                    let bytes = gemm_workspace_bytes(c.nrows(), c.ncols(), k, par).unwrap();
                    gemm_dispatch_with_frame(-0., c, 1., x, y, par, ws.try_scope(bytes).unwrap())
                        .unwrap();
                    for j in 0..n {
                        for i in 0..m {
                            assert_eq!(out[(i, j)].to_bits(), expected[(i, j)].to_bits());
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn packed_overwrites_keep_the_same_bits_when_workers_change_tile_shape() {
        if !has_avx2_fma() {
            return;
        }
        let (rows, n, row, ldc) = (32, 11, 16, 64);
        let (first_depth, tail) = (super::KC.min(32), 3);
        let k = first_depth + tail;
        let a = Mat::from_fn(rows, k, |i, p| ((i * 13 + p * 23) % 43) as f64 / 19. - 1.);
        let b = Mat::from_fn(k + 1, n, |p, j| {
            if p == k {
                f64::NAN
            } else {
                ((p * 71 + j * 11) % 47) as f64 / 23. - 1.
            }
        });
        for (start_wide, serial) in [(false, true), (true, true), (false, false), (true, false)] {
            let mut out = vec![f64::NAN; ldc * n];
            for (p, depth, wide) in [
                (0, first_depth, start_wide),
                (first_depth, tail, !start_wide),
            ] {
                let mut packed = vec![0.; rows * depth];
                super::pack_overwrite_strips(
                    &mut packed,
                    &a.as_ref().as_storage_slice()[p * rows..],
                    rows,
                    depth,
                    Par::Seq,
                    1,
                );
                let panel = super::StripPanel {
                    rows,
                    depth,
                    lda: rows,
                    ldb: k + 1,
                    ldc,
                    wide,
                    serial,
                };
                let right = &b.as_ref().as_storage_slice()[p..];
                // SAFETY: AVX2+FMA were checked. Both inputs have the full indicated
                // depth. C has exclusive, disjoint columns and guard rows at both
                // ends. All loads and stores use checked unaligned array references.
                unsafe {
                    super::overwrite_columns::<true, false, false, false>(
                        &packed,
                        right,
                        &mut out,
                        panel,
                        p == 0,
                        row,
                    )
                }
            }
            for j in 0..n {
                let column = &out[j * ldc..][..ldc];
                assert!(
                    column[..row]
                        .iter()
                        .chain(&column[row + rows..])
                        .all(|x| x.is_nan())
                );
                for i in 0..rows {
                    let dot = |p, depth| {
                        (p..p + depth).fold(0., |acc, t| a[(i, t)].mul_add(b[(t, j)], acc))
                    };
                    let sum = 1_f64.mul_add(dot(first_depth, tail), dot(0, first_depth));
                    assert_eq!(column[row + i].to_bits(), sum.to_bits());
                }
            }
        }
    }

    #[test]
    fn split_strip_joins_only_the_ends_and_preserves_output_guards() {
        if !has_avx2_fma() {
            return;
        }
        // This is small enough for the reduced Miri panel capacity.
        // The general small-K dispatch would otherwise skip this kernel.
        let (m, n, k) = (32, 98, 8);
        let storage = Mat::from_fn(m * k + 2, 1, |i, _| {
            if i < 2 {
                f64::NAN
            } else {
                (i % 23) as f64 / 13.0 - 1.0
            }
        });
        let a =
            MatRef::from_col_major_slice(&storage.as_ref().as_storage_slice()[2..], m, k).unwrap();
        let b = Mat::from_fn(k, n, |p, j| ((p * 7 + j * 13) % 17) as f64 / 11.0 - 0.5);
        let mut out = vec![f64::NAN; m * n + 2];
        let mut ws = Workspace::new();
        // SAFETY: AVX2 and FMA were detected. The read-only factors have
        // compatible shapes, a unit row stride and 32 full rows for A.
        // C and scratch are disjoint exclusive slices. Every load and
        // store uses an unaligned operation on a checked array reference.
        unsafe {
            super::overwrite_full_rows(&mut out[1..1 + m * n], a, b.as_ref(), Par::Seq, &mut ws)
        }
        .unwrap();
        assert_eq!(ws.capacity_bytes(), 0);
        assert!(out[0].is_nan() && out[m * n + 1].is_nan());
        for j in 0..n {
            for i in 0..m {
                let sum = (0..k).fold(0., |s, p| a[(i, p)].mul_add(b[(p, j)], s));
                assert_eq!(out[1 + j * m + i].to_bits(), sum.to_bits());
            }
        }
    }

    #[test]
    fn symmetric_overwrite_and_lower_only_keep_order_across_mirror_stripes() {
        use super::KC;
        if !has_avx2_fma() {
            return;
        }
        let n = if cfg!(miri) { 19 } else { 225 };
        let k = KC + 3;
        let scale = -0.625_f64;
        let x = Mat::from_fn_row_major(k, n, |p, j| match (p + 7 * j) % 29 {
            0 => -0.,
            1 => f64::from_bits(1),
            2 => 1e130,
            3 => -1e-130,
            _ => ((p * 7 + j * 5) % 31) as f64 / 17.0 - 1.,
        });
        let diag = vec![0.25; n];
        let oracle = Mat::from_fn(n, n, |i, j| {
            let dot = |lo, hi| (lo..hi).fold(0., |s, p| x[(p, i)].mul_add(x[(p, j)], s));
            scale.mul_add(dot(KC, k), scale * dot(0, KC))
        });
        let mut ws = Workspace::new();
        for par in [Par::Seq, Par::Threads(4)] {
            let mut out = Mat::from_fn_row_major(n, n, |_, _| f64::NAN);
            crate::blas3::syrk_plus_diag_into(out.as_mut(), &diag, scale, x.as_ref(), par, &mut ws)
                .unwrap();
            assert_bitwise_symmetric(out.as_ref());
            for i in 0..n {
                for j in 0..n {
                    let expected = if i == j {
                        oracle[(i, j)] + diag[i]
                    } else {
                        oracle[(i, j)]
                    };
                    assert_eq!(out[(i, j)].to_bits(), expected.to_bits());
                }
            }
            out.as_mut().fill(f64::INFINITY);
            crate::blas3::syrk_lower_into(
                -0.,
                out.as_mut(),
                scale,
                x.as_ref().transpose(),
                par,
                &mut ws,
            )
            .unwrap();
            for i in 0..n {
                for j in 0..n {
                    let expected = if i >= j {
                        oracle[(i, j)]
                    } else {
                        f64::INFINITY
                    };
                    assert_eq!(out[(i, j)].to_bits(), expected.to_bits());
                }
            }
        }
    }

    #[cfg(all(feature = "rayon", not(miri)))]
    #[test]
    fn overwrite_preflight_keeps_first_invalid_argument_and_output() {
        use crate::blas3::gemm_into_with_frame;
        use linearspan_core::Error;
        if !has_avx2_fma() {
            return;
        }
        let (m, n, k) = (288, 101, 257);
        let mut a = Mat::<f64>::zeros(m, k);
        let mut b = Mat::<f64>::zeros(k, n);
        a[(0, k - 1)] = f64::NAN;
        a[(m - 1, 0)] = f64::NEG_INFINITY;
        b[(0, 0)] = f64::INFINITY;
        let mut out = Mat::from_fn(m, n, |_, _| -3.);
        let saved = out.clone();
        let mut ws = Workspace::new();
        for (name, index) in [("a", m - 1), ("b", 0)] {
            let result = gemm_into_with_frame(
                0.,
                out.as_mut(),
                1.,
                a.as_ref(),
                b.as_ref(),
                Par::Threads(4),
                ws.scope(),
            );
            assert_eq!(
                result,
                Err(Error::NonFiniteInput {
                    name: name.into(),
                    index
                })
            );
            assert_eq!(out, saved);
            a[(0, k - 1)] = 0.;
            a[(m - 1, 0)] = 0.;
        }
        b[(0, 0)] = 0.;
        assert!(matches!(
            gemm_into_with_frame(
                0.,
                out.as_mut(),
                1.,
                a.as_ref(),
                b.as_ref(),
                Par::Threads(4),
                ws.scope()
            ),
            Err(Error::AllocationFailed { .. })
        ));
        assert_eq!(out, saved);
    }

    #[test]
    fn gemm_streams_padded_columns_and_packs_only_incomplete_left_strips() {
        use super::{KC, MC, MR, packed_a_elems};
        if !has_avx2_fma() {
            return;
        }
        let (height, n, k) = if cfg!(miri) {
            (24, 17, 19)
        } else {
            (MC + MR, 71, 2 * KC + 3)
        };
        for m in [height, height + 1] {
            let mut lhs = Mat::from_fn(height + MR, k, |_, _| f64::NAN);
            let mut rhs = Mat::from_fn(k + 1, n, |_, _| f64::NAN);
            for p in 0..k {
                for i in 0..m {
                    lhs[(i + 1, p)] = ((11 * i + 7 * p) % 43) as f64 / 21.0 - 1.0;
                }
                for j in 0..n {
                    rhs[(p + 1, j)] = ((19 * j + 3 * p) % 37) as f64 / 17.0 - 1.0;
                }
            }
            let a = lhs.as_ref().subrows(1, m).unwrap();
            let b = rhs.as_ref().subrows(1, k).unwrap();
            let initial = Mat::from_fn(m, n, |i, j| ((5 * i + 13 * j) % 29) as f64 / 11.0);
            let mut out = initial.clone();
            let mut ws = Workspace::new();
            gemm_avx2(-0.25, out.as_mut(), 1.5, a, b, Par::Seq, &mut ws).unwrap();
            let scratch = if m == height {
                0
            } else {
                packed_a_elems(m.min(MC), k.min(KC)) * size_of::<f64>()
            };
            assert_eq!(ws.capacity_bytes(), scratch);
            let mut threaded = initial.clone();
            gemm_avx2(
                -0.25,
                threaded.as_mut(),
                1.5,
                a,
                b,
                Par::Threads(4),
                &mut ws,
            )
            .unwrap();
            for j in 0..n {
                for i in 0..m {
                    let mut expected = -0.25 * initial[(i, j)];
                    for p0 in (0..k).step_by(KC) {
                        let mut block = 0.0;
                        for p in p0..k.min(p0 + KC) {
                            block = a[(i, p)].mul_add(b[(p, j)], block);
                        }
                        expected = 1.5_f64.mul_add(block, expected);
                    }
                    assert_eq!(out[(i, j)].to_bits(), expected.to_bits());
                    assert_eq!(threaded[(i, j)].to_bits(), expected.to_bits());
                }
            }
        }
    }

    #[test]
    fn shallow_update_matches_ordered_fma_with_padded_slabs() {
        if !has_avx2_fma() {
            return;
        }
        // Exercise the packed driver directly. Miri's reduced KC otherwise
        // routes every eligible depth through the stack-only dispatcher.
        let cases: &[(usize, usize, usize)] = if cfg!(miri) {
            &[(8, 11, 15)]
        } else {
            &[(40, 24, 32), (136, 49, 47), (208, 53, 48), (40, 31, 64)]
        };
        let (r, s) = (4, 2);
        for &(m, n, k) in cases {
            let a = Mat::from_fn(m + 8, k, |i, p| {
                if !(r..r + m).contains(&i) {
                    f64::NAN
                } else if i == r {
                    -0.
                } else if i == r + 1 {
                    f64::from_bits(1)
                } else {
                    ((7 * i + 3 * p) % 29) as f64 / 13. - 1.
                }
            });
            let b = Mat::from_fn_row_major(k, n + 5, |p, j| {
                if (s..s + n).contains(&j) {
                    ((p + 11 * j) % 23) as f64 / 11. - 1.
                } else {
                    f64::INFINITY
                }
            });
            let mut out = Mat::from_fn(m + 3, n, |i, _| if i <= 2 { -0. } else { 0.375 });
            let before = out.clone();
            let mut scratch = vec![0.; blis_single_slab_scratch_elems(m, n, k)];
            let slab = out.as_mut().subrows_mut(2, m).unwrap();
            // SAFETY: AVX2 and FMA were checked above. A and B cover this
            // entire slab, and scratch and output are disjoint allocations.
            // Vector loads and stores support unaligned slice addresses.
            unsafe {
                gemm_slab_packed_avx2_fma(
                    1.,
                    slab,
                    -1.,
                    a.as_ref(),
                    b.as_ref(),
                    r,
                    s,
                    &mut scratch,
                    None,
                );
            }
            for j in 0..n {
                for i in 0..m + 3 {
                    let mut expected = before[(i, j)];
                    if (2..2 + m).contains(&i) {
                        let mut dot = 0.;
                        for p in 0..k {
                            dot = a[(r + i - 2, p)].mul_add(b[(p, s + j)], dot);
                        }
                        expected = (-1.0_f64).mul_add(dot, expected);
                    }
                    assert_eq!(out[(i, j)].to_bits(), expected.to_bits(), "({i}, {j})");
                }
            }
        }
    }

    #[test]
    fn gemm_avx2_matches_scalar_oracle_across_0_to_67_remainders_and_direct_equals_packed_0_ulp() {
        if !has_avx2_fma() {
            return;
        }
        let mut ws = Workspace::new();

        #[cfg(not(miri))]
        let dims: Vec<(usize, usize, usize)> = {
            let mut v = Vec::new();
            for m in 0..=67 {
                let n = (m * 5 + 3) % 68;
                let k = (m * 7 + 11) % 68;
                v.push((m, n, k));
            }
            for m in 1..=17 {
                for n in 1..=13 {
                    v.push((m, n, 19));
                }
            }
            v.push((8, 8, 8));
            v.push((16, 16, 16));
            v.push((32, 32, 32));
            v
        };
        #[cfg(miri)]
        let dims: Vec<(usize, usize, usize)> = vec![
            (0, 5, 4),
            (5, 0, 4),
            (5, 6, 0),
            (1, 1, 1),
            (7, 5, 9),
            (8, 6, 16),
            (8, 8, 8),
            (9, 7, 17),
            (15, 11, 13),
            (16, 16, 16),
            (25, 19, 21),
        ];

        for (idx, &(m, n, k)) in dims.iter().enumerate() {
            let a_cm = Mat::from_fn(m, k, |i, j| {
                (((i * 7 + j * 11 + idx) % 29) as f64 - 14.0) * 0.125
            });
            let b_cm = Mat::from_fn(k, n, |i, j| {
                (((i * 13 + j * 5 + idx) % 31) as f64 - 15.0) * 0.0625
            });
            let a_rm = a_cm.to_row_major();
            let b_rm = b_cm.to_row_major();

            let av = if idx % 2 == 0 {
                a_cm.as_ref()
            } else {
                a_rm.as_ref()
            };
            let bv = if idx % 3 == 0 {
                b_cm.as_ref()
            } else {
                b_rm.as_ref()
            };

            let (alpha, beta) = match idx % 4 {
                0 => (1.0, 0.0),
                1 => (1.5, -0.5),
                2 => (-0.75, 1.0),
                _ => (2.0, 0.0),
            };

            let init_val = if beta == 0.0 { f64::NAN } else { 0.375 };
            let mut c_got = if idx % 2 == 0 {
                Mat::from_fn(m, n, |_, _| init_val)
            } else {
                Mat::from_fn_row_major(m, n, |_, _| init_val)
            };
            let mut c_ref = c_got.clone();

            gemm_avx2(beta, c_got.as_mut(), alpha, av, bv, Par::Seq, &mut ws).unwrap();
            gemm_scalar_into(beta, c_ref.as_mut(), alpha, av, bv, Par::Seq, &mut ws).unwrap();
            assert_oracle_parity(
                c_got.as_ref(),
                c_ref.as_ref(),
                k,
                &format!("gemm ({m}x{n}x{k})"),
            );
        }

        // Verify parity between small-matrix direct path and packed BLIS path!
        for &(m, n, k) in &[(8, 6, 15), (8, 8, 8), (13, 11, 19), (16, 12, 17)] {
            let a = Mat::from_fn(m, k, |i, j| ((i * 5 + j * 3) as f64) * 0.1 - 0.9);
            let b_cm = Mat::from_fn(k, n, |i, j| ((i * 7 + j * 2) as f64) * 0.1 - 0.7);
            let b_rm = b_cm.to_row_major();
            let mut scratch = vec![0.0_f64; blis_single_slab_scratch_elems(m, n, k)];

            for bv in [b_cm.as_ref(), b_rm.as_ref()] {
                for row_major_c in [false, true] {
                    let mut c_direct = if row_major_c {
                        Mat::from_fn_row_major(m, n, |i, j| (i + j) as f64 * 0.25)
                    } else {
                        Mat::from_fn(m, n, |i, j| (i + j) as f64 * 0.25)
                    };
                    let mut c_packed = c_direct.clone();
                    // SAFETY: `has_avx2_fma()` checked at top of test.
                    unsafe {
                        gemm_slab_small_avx2_fma(
                            -0.5,
                            c_direct.as_mut(),
                            1.25,
                            a.as_ref(),
                            bv,
                            0,
                            0,
                        );
                    }
                    // SAFETY: `has_avx2_fma()` checked at top of test.
                    unsafe {
                        gemm_slab_packed_avx2_fma(
                            -0.5,
                            c_packed.as_mut(),
                            1.25,
                            a.as_ref(),
                            bv,
                            0,
                            0,
                            &mut scratch,
                            None,
                        );
                    }
                    for i in 0..m {
                        for j in 0..n {
                            assert_eq!(
                                c_direct[(i, j)].to_bits(),
                                c_packed[(i, j)].to_bits(),
                                "direct vs packed 0-ULP mismatch at ({i},{j}) for ({m},{n},{k})"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn gemm_syrk_syrk_lower_syr2k_lower_and_gram_xtwx_cover_layouts_strides_and_ieee() {
        if !has_avx2_fma() {
            return;
        }
        let mut ws = Workspace::new();

        let (m, n, k) = if cfg!(miri) {
            (35, 29, 33)
        } else {
            (139, 131, 275)
        };

        let mut a_pad = Mat::from_fn(m + 4, k + 4, |_, _| f64::NAN);
        let mut b_pad = Mat::from_fn_row_major(k + 4, n + 4, |_, _| f64::NAN);
        for i in 0..m {
            for p in 0..k {
                a_pad[(i + 2, p + 1)] = (((i * 11 + p * 3) % 37) as f64 - 18.0) * 0.05;
            }
        }
        for p in 0..k {
            for j in 0..n {
                b_pad[(p + 1, j + 2)] = (((p * 7 + j * 13) % 41) as f64 - 20.0) * 0.04;
            }
        }
        let a_sub = a_pad.as_ref().submatrix(2, 1, m, k).unwrap();
        let b_sub = b_pad.as_ref().submatrix(1, 2, k, n).unwrap();

        let mut c_cm_pad = Mat::from_fn(m + 3, n + 3, |_, _| f64::NAN);
        let mut c_rm_pad = Mat::from_fn_row_major(m + 3, n + 3, |_, _| f64::NAN);
        let mut c_ref = Mat::from_fn(m, n, |_, _| f64::NAN);

        {
            let c_cm_sub = c_cm_pad.as_mut().submatrix_mut(1, 1, m, n).unwrap();
            gemm_avx2(0.0, c_cm_sub, 1.25, a_sub, b_sub, Par::Seq, &mut ws).unwrap();
        }
        {
            let c_rm_sub = c_rm_pad.as_mut().submatrix_mut(1, 1, m, n).unwrap();
            gemm_avx2(0.0, c_rm_sub, 1.25, a_sub, b_sub, Par::Seq, &mut ws).unwrap();
        }
        gemm_scalar_into(0.0, c_ref.as_mut(), 1.25, a_sub, b_sub, Par::Seq, &mut ws).unwrap();

        assert_oracle_parity(
            c_cm_pad.as_ref().submatrix(1, 1, m, n).unwrap(),
            c_ref.as_ref(),
            k,
            "strided col-major packed gemm",
        );
        assert_oracle_parity(
            c_rm_pad.as_ref().submatrix(1, 1, m, n).unwrap(),
            c_ref.as_ref(),
            k,
            "strided row-major packed gemm",
        );

        let (sm, sn, sk) = (11, 9, 13);
        let sa = Mat::from_fn(sm, sk, |i, j| (i + j) as f64 * 0.25 - 1.0);
        let sb = Mat::from_fn(sk, sn, |i, j| (i * 2 + j) as f64 * 0.125 - 0.5);
        let mut s_buf = vec![1.0_f64; 2 * sm * 2 * sn];
        {
            let sc = MatMut::from_strided_slice_mut(&mut s_buf, sm, sn, 2, 2 * sm).unwrap();
            gemm_avx2(0.5, sc, -1.5, sa.as_ref(), sb.as_ref(), Par::Seq, &mut ws).unwrap();
        }
        let mut s_ref = Mat::from_fn(sm, sn, |_, _| 1.0);
        gemm_scalar_into(
            0.5,
            s_ref.as_mut(),
            -1.5,
            sa.as_ref(),
            sb.as_ref(),
            Par::Seq,
            &mut ws,
        )
        .unwrap();
        let sc_ref = MatRef::from_strided_slice(&s_buf, sm, sn, 2, 2 * sm).unwrap();
        assert_oracle_parity(sc_ref, s_ref.as_ref(), sk, "non-unit strided C");

        let syrk_dims: &[(usize, usize)] = if cfg!(miri) {
            &[(0, 4), (7, 5), (15, 19), (27, 21)]
        } else {
            &[(0, 4), (7, 5), (16, 13), (32, 25), (67, 53), (149, 133)]
        };
        for &(dim, depth) in syrk_dims {
            let x = Mat::from_fn(depth, dim, |i, j| {
                (((i * 9 + j * 5) % 23) as f64 - 11.0) * 0.08
            });
            let y = Mat::from_fn(dim, depth, |i, j| {
                (((i * 3 + j * 11) % 19) as f64 - 9.0) * 0.06
            });
            let x_rm = x.to_row_major();
            let weights: Vec<f64> = (0..depth).map(|t| ((t % 11) as f64 - 5.0) * 0.35).collect();

            let mut s_got_cm = Mat::from_fn(dim, dim, |i, j| (i.min(j) + 1) as f64 * 0.25);
            let mut s_got_rm = s_got_cm.to_row_major();
            let mut s_ref_m = s_got_cm.clone();

            syrk_avx2(
                -0.5,
                s_got_cm.as_mut(),
                1.25,
                x.as_ref().transpose(),
                Par::Seq,
                &mut ws,
            )
            .unwrap();
            syrk_avx2(
                -0.5,
                s_got_rm.as_mut(),
                1.25,
                x_rm.as_ref().transpose(),
                Par::Seq,
                &mut ws,
            )
            .unwrap();
            syrk_scalar_into(
                -0.5,
                s_ref_m.as_mut(),
                1.25,
                x.as_ref().transpose(),
                Par::Seq,
                &mut ws,
            )
            .unwrap();

            assert_bitwise_symmetric(s_got_cm.as_ref());
            assert_bitwise_symmetric(s_got_rm.as_ref());
            assert_oracle_parity(s_got_cm.as_ref(), s_ref_m.as_ref(), depth, "syrk cm");
            assert_oracle_parity(s_got_rm.as_ref(), s_ref_m.as_ref(), depth, "syrk rm");

            // Verify `syrk_lower_avx2` and `syr2k_lower_avx2` preserve NaN sentinel in strict upper triangle!
            let mut sl_got = Mat::from_fn(dim, dim, |i, j| if i < j { f64::NAN } else { 0.5 });
            let mut sl_ref = sl_got.clone();
            syrk_lower_avx2(0.75, sl_got.as_mut(), -1.25, y.as_ref(), Par::Seq, &mut ws).unwrap();
            syrk_lower_scalar_into(0.75, sl_ref.as_mut(), -1.25, y.as_ref(), Par::Seq, &mut ws)
                .unwrap();
            assert_oracle_parity(sl_got.as_ref(), sl_ref.as_ref(), depth, "syrk_lower");

            let mut s2_got = Mat::from_fn(dim, dim, |i, j| if i < j { f64::NAN } else { 0.25 });
            let mut s2_ref = s2_got.clone();
            syr2k_lower_avx2(
                1.0,
                s2_got.as_mut(),
                -1.0,
                x.as_ref().transpose(),
                y.as_ref(),
                Par::Seq,
                &mut ws,
            )
            .unwrap();
            syr2k_lower_scalar_into(
                1.0,
                s2_ref.as_mut(),
                -1.0,
                x.as_ref().transpose(),
                y.as_ref(),
                Par::Seq,
                &mut ws,
            )
            .unwrap();
            assert_oracle_parity(s2_got.as_ref(), s2_ref.as_ref(), 2 * depth, "syr2k_lower");

            let mut gw_cm = Mat::from_fn(dim, dim, |_, _| f64::NAN);
            let mut gw_rm = Mat::from_fn_row_major(dim, dim, |_, _| f64::NAN);
            let mut gw_ref = Mat::from_fn(dim, dim, |_, _| f64::NAN);

            gram_xtwx_avx2(gw_cm.as_mut(), x.as_ref(), &weights, Par::Seq, &mut ws).unwrap();
            gram_xtwx_avx2(gw_rm.as_mut(), x_rm.as_ref(), &weights, Par::Seq, &mut ws).unwrap();
            gram_xtwx_scalar_into(gw_ref.as_mut(), x.as_ref(), &weights, Par::Seq, &mut ws)
                .unwrap();

            assert_bitwise_symmetric(gw_cm.as_ref());
            assert_bitwise_symmetric(gw_rm.as_ref());
            assert_oracle_parity(gw_cm.as_ref(), gw_ref.as_ref(), depth, "gram_xtwx cm");
            assert_oracle_parity(gw_rm.as_ref(), gw_ref.as_ref(), depth, "gram_xtwx rm");
        }

        for scale in [f64::from_bits(5), 1.0e-200_f64, 1.0e200_f64] {
            let ea = Mat::from_fn(9, 11, |i, j| ((i as f64) - 4.0) * scale + (j as f64) * 0.0);
            let eb = Mat::from_fn(11, 7, |i, j| ((i + j) % 5) as f64 * 0.5);
            let mut eg = Mat::from_fn(9, 7, |_, _| f64::NAN);
            let mut er = Mat::from_fn(9, 7, |_, _| f64::NAN);
            gemm_avx2(
                0.0,
                eg.as_mut(),
                1.0,
                ea.as_ref(),
                eb.as_ref(),
                Par::Seq,
                &mut ws,
            )
            .unwrap();
            gemm_scalar_into(
                0.0,
                er.as_mut(),
                1.0,
                ea.as_ref(),
                eb.as_ref(),
                Par::Seq,
                &mut ws,
            )
            .unwrap();
            for i in 0..9 {
                for j in 0..7 {
                    assert_eq!(eg[(i, j)].to_bits(), er[(i, j)].to_bits());
                }
            }
        }

        let mut inf_a = Mat::from_fn(3, 5, |i, j| (i + j + 1) as f64);
        inf_a[(0, 2)] = f64::INFINITY;
        inf_a[(2, 4)] = f64::NAN;
        let inf_b = Mat::from_fn(5, 4, |i, j| (i + j + 1) as f64);
        let mut inf_got = Mat::zeros(3, 4);
        let mut inf_ref = Mat::zeros(3, 4);
        gemm_avx2(
            0.0,
            inf_got.as_mut(),
            1.0,
            inf_a.as_ref(),
            inf_b.as_ref(),
            Par::Seq,
            &mut ws,
        )
        .unwrap();
        gemm_scalar_into(
            0.0,
            inf_ref.as_mut(),
            1.0,
            inf_a.as_ref(),
            inf_b.as_ref(),
            Par::Seq,
            &mut ws,
        )
        .unwrap();
        assert_oracle_parity(inf_got.as_ref(), inf_ref.as_ref(), 5, "inf/nan remainder");
    }

    #[test]
    fn avx2_par_seq_matches_par_auto_and_par_threads_zero_ulp() {
        if !has_avx2_fma() {
            return;
        }
        let mut ws = Workspace::new();
        let (m, n, k) = if cfg!(miri) {
            (27, 25, 21)
        } else {
            (265, 131, 263)
        };
        #[cfg(feature = "rayon")]
        for (rows, cols, depth, symmetric) in [(m, n, k, false), (m, m, k, true), (k, k, m, true)] {
            assert!(
                super::resolve_blis_par_slabs(
                    rows,
                    cols,
                    depth,
                    symmetric,
                    Par::Threads(4),
                    rows.min(cols)
                ) > 1
            );
        }
        let a = Mat::from_fn(m, k, |i, j| (((i * 7 + j * 3) % 29) as f64 - 14.0) * 0.05);
        let b = Mat::from_fn(k, n, |i, j| (((i * 5 + j * 11) % 31) as f64 - 15.0) * 0.04);
        let w: Vec<f64> = (0..m).map(|i| ((i % 9) as f64 - 4.0) * 0.3).collect();

        for row_major in [false, true] {
            let mut c_seq = if row_major {
                Mat::zeros_row_major(m, n)
            } else {
                Mat::zeros(m, n)
            };
            let mut c_auto = c_seq.clone();
            let mut c_t4 = c_seq.clone();

            gemm_avx2(
                0.0,
                c_seq.as_mut(),
                1.0,
                a.as_ref(),
                b.as_ref(),
                Par::Seq,
                &mut ws,
            )
            .unwrap();
            gemm_avx2(
                0.0,
                c_auto.as_mut(),
                1.0,
                a.as_ref(),
                b.as_ref(),
                Par::Auto,
                &mut ws,
            )
            .unwrap();
            gemm_avx2(
                0.0,
                c_t4.as_mut(),
                1.0,
                a.as_ref(),
                b.as_ref(),
                Par::Threads(4),
                &mut ws,
            )
            .unwrap();

            for i in 0..m {
                for j in 0..n {
                    assert_eq!(c_seq[(i, j)].to_bits(), c_auto[(i, j)].to_bits());
                    assert_eq!(c_seq[(i, j)].to_bits(), c_t4[(i, j)].to_bits());
                }
            }
        }

        let mut s_seq = Mat::zeros(m, m);
        let mut s_t4 = Mat::zeros(m, m);
        syrk_avx2(0.0, s_seq.as_mut(), 1.0, a.as_ref(), Par::Seq, &mut ws).unwrap();
        syrk_avx2(
            0.0,
            s_t4.as_mut(),
            1.0,
            a.as_ref(),
            Par::Threads(4),
            &mut ws,
        )
        .unwrap();
        assert_bitwise_symmetric(s_t4.as_ref());
        for i in 0..m {
            for j in 0..m {
                assert_eq!(s_seq[(i, j)].to_bits(), s_t4[(i, j)].to_bits());
            }
        }

        let mut gw_seq = Mat::zeros(k, k);
        let mut gw_t4 = Mat::zeros(k, k);
        gram_xtwx_avx2(gw_seq.as_mut(), a.as_ref(), &w, Par::Seq, &mut ws).unwrap();
        gram_xtwx_avx2(gw_t4.as_mut(), a.as_ref(), &w, Par::Threads(4), &mut ws).unwrap();
        assert_bitwise_symmetric(gw_t4.as_ref());
        for i in 0..k {
            for j in 0..k {
                assert_eq!(gw_seq[(i, j)].to_bits(), gw_t4[(i, j)].to_bits());
            }
        }
    }
}
