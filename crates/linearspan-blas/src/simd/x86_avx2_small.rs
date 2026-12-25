//! Quarantined `x86_64` AVX2+FMA direct small-matrix GEMM (`1 <= m, n <= 32`) across all 8
//! `(A, B, C)` column-major/row-major layout triples, plus named-register (`Acc8x6`),
//! bounds-check-free width-exact (`8 x W` for `W in 1..=6`) and zero-spill row-remainder
//! (`mr_rem in 1..=7`) microkernels shared by the general BLIS driver.
//!
//! Zero-stack-zeroing unpackless column strips (`8x6` + `(4+2+1)x6` + width-exact `8xW` +
//! `(4+2+1)xW`, and dedicated `12x4` for `m == 12`) eliminate `memset` overhead on small GEMMs
//! while preserving `0`-ULP FMA depth boundaries.

#![allow(
    unsafe_code,
    reason = "Quarantined runtime-checked x86_64 AVX2+FMA direct small and remainder-tile GEMM microkernels."
)]

use std::arch::x86_64::{
    __m256d, _mm_fmadd_pd, _mm_set1_pd, _mm_setzero_pd, _mm256_fmadd_pd, _mm256_set1_pd,
    _mm256_setzero_pd,
};

use linearspan_core::{MatMut, MatRef};

use super::packing::{DIRECT_SMALL_DIM_MAX, DIRECT_SMALL_K_MAX, KC, MR, NR, SYRK_SLAB_FMAS};
use super::stream::{
    commit_col_rem_avx2, commit_col2_avx2, commit_col4_avx2, commit_col8_avx2, commit_scalar_entry,
    transpose4,
};
use super::x86_avx2::{Acc8x6, accumulate_8x6_packed, has_avx2_fma};
use super::x86_avx2_blas12::ordinary_strips;
use super::x86_avx2_direct::{
    checked_symmetric, checked_symmetric_row, loadu_pd2, loadu_pd4, storeu_pd2, storeu_pd4,
};
use crate::products::ordinary;

/// Left-hand micro-tile operand source (`MR = 8`-packed panel or direct unit-stride column-major).
#[derive(Clone, Copy)]
pub(super) enum LeftPanel<'a> {
    Packed(&'a [f64]),
    ColMajor {
        data: &'a [f64],
        lda: usize,
        row0: usize,
        col0: usize,
    },
}

/// Right-hand micro-tile operand source (`NR = 6`-packed panel, direct column-major, or direct row-major).
#[derive(Clone, Copy)]
pub(super) enum RightPanel<'a> {
    Packed(&'a [f64]),
    ColMajor {
        data: &'a [f64],
        ldb: usize,
        row0: usize,
        col0: usize,
    },
    RowMajor {
        data: &'a [f64],
        ldb: usize,
        row0: usize,
        col0: usize,
    },
}

#[inline]
#[target_feature(enable = "avx2,fma")]
pub(super) fn shift_right_panel<'a>(right: RightPanel<'a>, col_delta: usize) -> RightPanel<'a> {
    match right {
        RightPanel::Packed(_) => right,
        RightPanel::ColMajor {
            data,
            ldb,
            row0,
            col0,
        } => RightPanel::ColMajor {
            data,
            ldb,
            row0,
            col0: col0 + col_delta,
        },
        RightPanel::RowMajor {
            data,
            ldb,
            row0,
            col0,
        } => RightPanel::RowMajor {
            data,
            ldb,
            row0,
            col0: col0 + col_delta,
        },
    }
}

#[inline]
#[target_feature(enable = "avx2,fma")]
pub(super) fn overwrite_col8(out: &mut [f64; MR], acc: [__m256d; 2]) {
    let (chunks, _) = out.as_chunks_mut::<4>();
    storeu_pd4(&mut chunks[0], acc[0]);
    storeu_pd4(&mut chunks[1], acc[1]);
}

/// One outer product on eight independent FMA chains (`8 x 4` tile).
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

/// Single `8 x W` (`W in 1..=6`) rank-1 step on named registers `(c00..c15)` with a single
/// live broadcast (`12` accumulators + `2` `A` vectors + `1` broadcast = `15` YMMs, leaving `1`
/// spare YMM for out-of-order load scheduling with strictly `0` stack spills).
macro_rules! step_8x_w {
    ($W:expr, $a:expr, $b0:expr, $b1:expr, $b2:expr, $b3:expr, $b4:expr, $b5:expr,
     $c00:ident, $c10:ident, $c01:ident, $c11:ident, $c02:ident, $c12:ident,
     $c03:ident, $c13:ident, $c04:ident, $c14:ident, $c05:ident, $c15:ident) => {{
        let (ac, _) = $a.as_chunks::<4>();
        let (a0, a1) = (loadu_pd4(&ac[0]), loadu_pd4(&ac[1]));
        let b_e = _mm256_set1_pd($b0);
        $c00 = _mm256_fmadd_pd(a0, b_e, $c00);
        $c10 = _mm256_fmadd_pd(a1, b_e, $c10);
        if $W >= 2 {
            let b_o = _mm256_set1_pd($b1);
            $c01 = _mm256_fmadd_pd(a0, b_o, $c01);
            $c11 = _mm256_fmadd_pd(a1, b_o, $c11);
        }
        if $W >= 3 {
            let b_e = _mm256_set1_pd($b2);
            $c02 = _mm256_fmadd_pd(a0, b_e, $c02);
            $c12 = _mm256_fmadd_pd(a1, b_e, $c12);
        }
        if $W >= 4 {
            let b_o = _mm256_set1_pd($b3);
            $c03 = _mm256_fmadd_pd(a0, b_o, $c03);
            $c13 = _mm256_fmadd_pd(a1, b_o, $c13);
        }
        if $W >= 5 {
            let b_e = _mm256_set1_pd($b4);
            $c04 = _mm256_fmadd_pd(a0, b_e, $c04);
            $c14 = _mm256_fmadd_pd(a1, b_e, $c14);
        }
        if $W == 6 {
            let b_o = _mm256_set1_pd($b5);
            $c05 = _mm256_fmadd_pd(a0, b_o, $c05);
            $c15 = _mm256_fmadd_pd(a1, b_o, $c15);
        }
    }};
}

/// Bounds-check-free, spill-free `8 x W` (`W in 1..=6`) accumulation on 12 named YMM registers.
macro_rules! accum_8x_w_2x {
    (@run $W:expr, |$step:ident| $body:block) => {{
        let z = _mm256_setzero_pd();
        let (mut c00, mut c10, mut c01, mut c11, mut c02, mut c12) = (z, z, z, z, z, z);
        let (mut c03, mut c13, mut c04, mut c14, mut c05, mut c15) = (z, z, z, z, z, z);
        macro_rules! $step {
            ($a:expr, [$b0:expr, $b1:expr, $b2:expr, $b3:expr, $b4:expr, $b5:expr]) => {
                step_8x_w!($W, $a, $b0, $b1, $b2, $b3, $b4, $b5,
                    c00, c10, c01, c11, c02, c12, c03, c13, c04, c14, c05, c15)
            };
        }
        $body
        Acc8x6 { c00, c10, c01, c11, c02, c12, c03, c13, c04, c14, c05, c15 }
    }};
    (step1_rows $W:expr, $a_s:expr, $b_s:expr) => {
        accum_8x_w_2x!(@run $W, |go| {
            let ((ap, at), (bp, bt)) = ($a_s.as_chunks::<2>(), $b_s.as_chunks::<2>());
            for (a2, b2) in ap.iter().zip(bp) {
                go!(a2[0], [b2[0][0], b2[0][1], b2[0][2], b2[0][3], b2[0][4], b2[0][5]]);
                go!(a2[1], [b2[1][0], b2[1][1], b2[1][2], b2[1][3], b2[1][4], b2[1][5]]);
            }
            if let ([al], [bl]) = (at, bt) {
                go!(al, [bl[0], bl[1], bl[2], bl[3], bl[4], bl[5]]);
            }
        })
    };
    (step1_cols $W:expr, $a_s:expr, $cols:expr) => {
        accum_8x_w_2x!(@run $W, |go| {
            let (a_s, [b0, b1, b2, b3, b4, b5]) = ($a_s, $cols);
            let (ap, at) = a_s.as_chunks::<2>();
            let [p0, p1, p2, p3, p4, p5] = [b0, b1, b2, b3, b4, b5].map(|s| s.as_chunks::<2>().0);
            for ((((((a2, x0), x1), x2), x3), x4), x5) in
                ap.iter().zip(p0).zip(p1).zip(p2).zip(p3).zip(p4).zip(p5)
            {
                go!(a2[0], [x0[0], x1[0], x2[0], x3[0], x4[0], x5[0]]);
                go!(a2[1], [x0[1], x1[1], x2[1], x3[1], x4[1], x5[1]]);
            }
            if let [al] = at {
                let i = a_s.len() - 1;
                go!(al, [b0[i], b1[i], b2[i], b3[i], b4[i], b5[i]]);
            }
        })
    };
    (strided_rows $W:expr, $a:expr, $step:expr, $b_s:expr) => {
        accum_8x_w_2x!(@run $W, |go| {
            let mut ac = $a.chunks($step.max(1));
            for br in $b_s {
                if let Some(c) = ac.next() {
                    go!(c[0], [br[0], br[1], br[2], br[3], br[4], br[5]]);
                }
            }
        })
    };
    (strided_cols $W:expr, $a:expr, $step:expr, $cols:expr) => {
        accum_8x_w_2x!(@run $W, |go| {
            let ([b0, b1, b2, b3, b4, b5], mut ac) = ($cols, $a.chunks($step.max(1)));
            for (((((&x0, &x1), &x2), &x3), &x4), &x5) in
                b0.iter().zip(b1).zip(b2).zip(b3).zip(b4).zip(b5)
            {
                if let Some(c) = ac.next() {
                    go!(c[0], [x0, x1, x2, x3, x4, x5]);
                }
            }
        })
    };
}
pub(super) use {accum_8x_w_2x, step_8x_w};

#[inline(always)]
pub(super) fn slice_b_cols<const W: usize>(b: [&[f64]; NR], kc: usize) -> [&[f64]; NR] {
    let b0 = &b[0][..kc];
    [
        b0,
        if W >= 2 { &b[1][..kc] } else { b0 },
        if W >= 3 { &b[2][..kc] } else { b0 },
        if W >= 4 { &b[3][..kc] } else { b0 },
        if W >= 5 { &b[4][..kc] } else { b0 },
        if W == 6 { &b[5][..kc] } else { b0 },
    ]
}

// ============================================================================
// Bounds-Check-Free Named-Register `8 x W` (`W in 1..=6`) BLIS Remainder Tiles
// ============================================================================

#[inline]
#[target_feature(enable = "avx2,fma")]
fn accum_8x_w_packed_b<const W: usize>(
    a: &[[f64; MR]],
    a_step: usize,
    b: &[[f64; NR]],
    kc: usize,
) -> Acc8x6 {
    if kc == 0 {
        return Acc8x6::zero();
    }
    if W == 6 && a_step == 1 {
        return accumulate_8x6_packed(
            Acc8x6::zero(),
            a[..kc].as_flattened(),
            b[..kc].as_flattened(),
        );
    }
    let b_s = &b[..kc];
    if a_step == 1 {
        accum_8x_w_2x!(step1_rows W, &a[..kc], b_s)
    } else {
        accum_8x_w_2x!(strided_rows W, a, a_step, b_s)
    }
}

#[inline]
#[target_feature(enable = "avx2,fma")]
fn accum_8x_w_col_b<const W: usize>(
    a: &[[f64; MR]],
    a_step: usize,
    b_cols: [&[f64]; NR],
    kc: usize,
) -> Acc8x6 {
    if kc == 0 {
        return Acc8x6::zero();
    }
    let cols = slice_b_cols::<W>(b_cols, kc);
    if a_step == 1 {
        accum_8x_w_2x!(step1_cols W, &a[..kc], cols)
    } else {
        accum_8x_w_2x!(strided_cols W, a, a_step, cols)
    }
}

#[inline]
#[target_feature(enable = "avx2,fma")]
#[allow(
    clippy::too_many_arguments,
    reason = "Internal register-resident epilogue keeps tile bounds and scalars unboxed."
)]
fn commit_acc_colmajor_avx2(
    c: &mut MatMut<'_, f64>,
    i_base: usize,
    j_base: usize,
    mr_tile: usize,
    nr_tile: usize,
    acc: Acc8x6,
    alpha: f64,
    beta: f64,
    first_k: bool,
) -> bool {
    let cols_ymm = acc.col_pairs();
    if mr_tile == MR {
        let alpha_v = _mm256_set1_pd(alpha);
        let beta_v = _mm256_set1_pd(beta);
        if nr_tile == 6
            && let Some(cols6) = c.col_slices_6_mut(i_base, j_base, MR)
        {
            for (col_s, &(top, bot)) in cols6.into_iter().zip(cols_ymm.iter()) {
                commit_col8_avx2(col_s, top, bot, alpha_v, beta_v, beta, first_k);
            }
            return true;
        }
        if nr_tile == 4
            && let Some(cols4) = c.col_slices_4_mut(i_base, j_base, MR)
        {
            for (col_s, &(top, bot)) in cols4.into_iter().zip(cols_ymm.iter()) {
                commit_col8_avx2(col_s, top, bot, alpha_v, beta_v, beta, first_k);
            }
            return true;
        }
        for (dj, &(top, bot)) in cols_ymm.iter().enumerate().take(nr_tile) {
            let Some(col_s) = c.col_slice_mut(i_base, j_base + dj, MR) else {
                return false;
            };
            commit_col8_avx2(col_s, top, bot, alpha_v, beta_v, beta, first_k);
        }
        return true;
    }

    for (dj, &(top, bot)) in cols_ymm.iter().enumerate().take(nr_tile) {
        let Some(col_s) = c.col_slice_mut(i_base, j_base + dj, mr_tile) else {
            return false;
        };
        commit_col_rem_avx2(col_s, top, bot, mr_tile, alpha, beta, first_k);
    }
    true
}

#[inline]
#[target_feature(enable = "avx2,fma")]
fn eval_resolved_tile(
    a_chunks: &[[f64; MR]],
    a_step: usize,
    right: RightPanel<'_>,
    nr_tile: usize,
    kc: usize,
) -> Option<Acc8x6> {
    match right {
        RightPanel::Packed(pb) => {
            let b_chunks = &pb.as_chunks::<NR>().0[..kc];
            let acc = match nr_tile {
                6 => accum_8x_w_packed_b::<6>(a_chunks, a_step, b_chunks, kc),
                5 => accum_8x_w_packed_b::<5>(a_chunks, a_step, b_chunks, kc),
                4 => accum_8x_w_packed_b::<4>(a_chunks, a_step, b_chunks, kc),
                3 => accum_8x_w_packed_b::<3>(a_chunks, a_step, b_chunks, kc),
                2 => accum_8x_w_packed_b::<2>(a_chunks, a_step, b_chunks, kc),
                1 => accum_8x_w_packed_b::<1>(a_chunks, a_step, b_chunks, kc),
                _ => return None,
            };
            Some(acc)
        }
        RightPanel::ColMajor {
            data,
            ldb,
            row0,
            col0,
        } => {
            let first = &data[col0 * ldb + row0..col0 * ldb + row0 + kc];
            let b_cols: [&[f64]; NR] = std::array::from_fn(|j| {
                if j < nr_tile {
                    let off = (col0 + j) * ldb + row0;
                    &data[off..off + kc]
                } else {
                    first
                }
            });
            let acc = match nr_tile {
                6 => accum_8x_w_col_b::<6>(a_chunks, a_step, b_cols, kc),
                5 => accum_8x_w_col_b::<5>(a_chunks, a_step, b_cols, kc),
                4 => accum_8x_w_col_b::<4>(a_chunks, a_step, b_cols, kc),
                3 => accum_8x_w_col_b::<3>(a_chunks, a_step, b_cols, kc),
                2 => accum_8x_w_col_b::<2>(a_chunks, a_step, b_cols, kc),
                1 => accum_8x_w_col_b::<1>(a_chunks, a_step, b_cols, kc),
                _ => return None,
            };
            Some(acc)
        }
        RightPanel::RowMajor { .. } => None,
    }
}

#[inline(never)]
#[target_feature(enable = "avx2,fma")]
#[allow(
    clippy::too_many_arguments,
    reason = "Outlined staging fallback isolates stack buffers from the register-resident tile dispatcher."
)]
fn gemm_tile_staged_fallback(
    c: &mut MatMut<'_, f64>,
    i_base: usize,
    j_base: usize,
    mr_tile: usize,
    nr_tile: usize,
    kc: usize,
    left: LeftPanel<'_>,
    right: RightPanel<'_>,
    alpha: f64,
    beta: f64,
    first_k: bool,
) -> bool {
    let mut a_buf = [[0.0_f64; MR]; KC];
    let (a_chunks, a_step): (&[[f64; MR]], usize) = match left {
        LeftPanel::Packed(pa) => (&pa.as_chunks::<MR>().0[..kc], 1),
        LeftPanel::ColMajor {
            data,
            lda,
            row0,
            col0,
        } => {
            for (p, dst) in a_buf[..kc].iter_mut().enumerate() {
                let off = (col0 + p) * lda + row0;
                dst[..mr_tile].copy_from_slice(&data[off..off + mr_tile]);
            }
            (&a_buf[..kc], 1)
        }
    };

    let mut b_buf = [[0.0_f64; NR]; KC];
    let eff_right = match right {
        RightPanel::RowMajor {
            data,
            ldb,
            row0,
            col0,
        } => {
            for (p, dst) in b_buf[..kc].iter_mut().enumerate() {
                let off = (row0 + p) * ldb + col0;
                dst[..nr_tile].copy_from_slice(&data[off..off + nr_tile]);
            }
            RightPanel::Packed(b_buf[..kc].as_flattened())
        }
        other => other,
    };

    let Some(acc) = eval_resolved_tile(a_chunks, a_step, eff_right, nr_tile, kc) else {
        return false;
    };
    commit_acc_colmajor_avx2(
        c, i_base, j_base, mr_tile, nr_tile, acc, alpha, beta, first_k,
    )
}

/// Outlined width-remainder (`nr_tile < NR`) or small-SYRK tile dispatcher so the 12 monomorphized
/// `8 x W` variants never bloat or spill registers in the hot `8 x 6` BLIS `ir` loop.
#[inline(never)]
#[target_feature(enable = "avx2,fma")]
#[allow(
    clippy::too_many_arguments,
    reason = "Unified micro-tile dispatcher keeps hot coordinates and operand descriptors unboxed."
)]
pub(super) fn gemm_tile_colmajor_avx2(
    c: &mut MatMut<'_, f64>,
    i_base: usize,
    j_base: usize,
    mr_tile: usize,
    nr_tile: usize,
    kc: usize,
    left: LeftPanel<'_>,
    right: RightPanel<'_>,
    alpha: f64,
    beta: f64,
    first_k: bool,
) -> bool {
    let resolved_left = match left {
        LeftPanel::Packed(pa) => Some((&pa.as_chunks::<MR>().0[..kc], 1_usize)),
        LeftPanel::ColMajor {
            data,
            lda,
            row0,
            col0,
        } if mr_tile == MR && lda.is_multiple_of(MR) && row0.is_multiple_of(MR) => {
            let step = lda / MR;
            Some((&data.as_chunks::<MR>().0[col0 * step + row0 / MR..], step))
        }
        LeftPanel::ColMajor { .. } => None,
    };

    if let Some((a_chunks, a_step)) = resolved_left
        && let Some(acc) = eval_resolved_tile(a_chunks, a_step, right, nr_tile, kc)
    {
        return commit_acc_colmajor_avx2(
            c, i_base, j_base, mr_tile, nr_tile, acc, alpha, beta, first_k,
        );
    }

    gemm_tile_staged_fallback(
        c, i_base, j_base, mr_tile, nr_tile, kc, left, right, alpha, beta, first_k,
    )
}

// ============================================================================
// Zero-Stack-Zeroing Unpackless Column Strips (`12xW` and `(8+4+2+1)xW`, `W in 1..=6`)
// ============================================================================

#[inline(always)]
fn rhs_col(b: MatRef<'_, f64>, col: usize) -> &[f64] {
    let base = col * b.col_stride();
    let len = (b.nrows() - 1) * b.row_stride() + 1;
    &b.as_storage_slice()[base..base + len]
}

/// Dedicated `12 x W` (`W in 1..=4`) single-pass named-register kernel (`<= 16` YMMs, `0` spills).
#[inline(never)]
#[target_feature(enable = "avx2,fma")]
fn direct_12x_strip_avx2<const W: usize>(
    c: &mut MatMut<'_, f64>,
    j_base: usize,
    a_data: &[f64],
    lda: usize,
    b: MatRef<'_, f64>,
    (alpha, beta): (f64, f64),
) -> bool {
    let (k, rs) = (b.nrows(), b.row_stride());
    let b0 = rhs_col(b, j_base);
    let b1 = if W >= 2 { rhs_col(b, j_base + 1) } else { b0 };
    let b2 = if W >= 3 { rhs_col(b, j_base + 2) } else { b0 };
    let b3 = if W == 4 { rhs_col(b, j_base + 3) } else { b0 };

    let z = _mm256_setzero_pd();
    let (mut r00, mut r10, mut r20) = (z, z, z);
    let (mut r01, mut r11, mut r21) = (z, z, z);
    let (mut r02, mut r12, mut r22) = (z, z, z);
    let (mut r03, mut r13, mut r23) = (z, z, z);
    for p in 0..k {
        let a_off = p * lda;
        let (ac, _) = a_data[a_off..a_off + 12].as_chunks::<4>();
        let (a0, a1, a2) = (loadu_pd4(&ac[0]), loadu_pd4(&ac[1]), loadu_pd4(&ac[2]));
        let t = p * rs;
        let v0 = _mm256_set1_pd(b0[t]);
        r00 = _mm256_fmadd_pd(a0, v0, r00);
        r10 = _mm256_fmadd_pd(a1, v0, r10);
        r20 = _mm256_fmadd_pd(a2, v0, r20);
        if W >= 2 {
            let v1 = _mm256_set1_pd(b1[t]);
            r01 = _mm256_fmadd_pd(a0, v1, r01);
            r11 = _mm256_fmadd_pd(a1, v1, r11);
            r21 = _mm256_fmadd_pd(a2, v1, r21);
        }
        if W >= 3 {
            let v2 = _mm256_set1_pd(b2[t]);
            r02 = _mm256_fmadd_pd(a0, v2, r02);
            r12 = _mm256_fmadd_pd(a1, v2, r12);
            r22 = _mm256_fmadd_pd(a2, v2, r22);
        }
        if W == 4 {
            let v3 = _mm256_set1_pd(b3[t]);
            r03 = _mm256_fmadd_pd(a0, v3, r03);
            r13 = _mm256_fmadd_pd(a1, v3, r13);
            r23 = _mm256_fmadd_pd(a2, v3, r23);
        }
    }
    let triplets = [
        (r00, r10, r20),
        (r01, r11, r21),
        (r02, r12, r22),
        (r03, r13, r23),
    ];
    if alpha == 1.0 && beta == 0.0 {
        if W == 4
            && let Some(cols4) = c.col_slices_4_mut(0, j_base, 12)
        {
            for (col_s, &(t0, t1, t2)) in cols4.into_iter().zip(triplets.iter()) {
                let (ch, _) = col_s.as_chunks_mut::<4>();
                storeu_pd4(&mut ch[0], t0);
                storeu_pd4(&mut ch[1], t1);
                storeu_pd4(&mut ch[2], t2);
            }
            return true;
        }
        for (dj, &(t0, t1, t2)) in triplets.iter().enumerate().take(W) {
            let Some(col_s) = c.col_slice_mut(0, j_base + dj, 12) else {
                return false;
            };
            let (ch, _) = col_s.as_chunks_mut::<4>();
            storeu_pd4(&mut ch[0], t0);
            storeu_pd4(&mut ch[1], t1);
            storeu_pd4(&mut ch[2], t2);
        }
        return true;
    }

    let alpha_v = _mm256_set1_pd(alpha);
    let beta_v = _mm256_set1_pd(beta);
    for (dj, &(t0, t1, t2)) in triplets.iter().enumerate().take(W) {
        let Some(col_s) = c.col_slice_mut(0, j_base + dj, 12) else {
            return false;
        };
        commit_col8_avx2(&mut col_s[..8], t0, t1, alpha_v, beta_v, beta, true);
        commit_col4_avx2(&mut col_s[8..12], t2, alpha_v, beta_v, beta);
    }
    true
}

/// Single-pass `(4*HAS4 + 2*HAS2 + HAS1) x W` (`W in 1..=3`, `<= 13` registers, `0` spills)
/// remainder-row FMA tail reading `B` once across all active `(4, 2, 1)` sub-strips.
#[inline]
#[target_feature(enable = "avx2,fma")]
fn direct_rem_rows_w_avx2<const HAS4: bool, const HAS2: bool, const HAS1: bool, const W: usize>(
    c: &mut MatMut<'_, f64>,
    (ir, j_base): (usize, usize),
    a_data: &[f64],
    lda: usize,
    b: MatRef<'_, f64>,
    (alpha, beta): (f64, f64),
) -> bool {
    let (k, rs) = (b.nrows(), b.row_stride());
    let b0 = rhs_col(b, j_base);
    let b1 = if W >= 2 { rhs_col(b, j_base + 1) } else { b0 };
    let b2 = if W == 3 { rhs_col(b, j_base + 2) } else { b0 };

    let off2 = 4 * usize::from(HAS4);
    let off1 = off2 + 2 * usize::from(HAS2);
    let mr = off1 + usize::from(HAS1);

    let z4 = _mm256_setzero_pd();
    let (mut q0, mut q1, mut q2) = (z4, z4, z4);
    let z2 = _mm_setzero_pd();
    let (mut h0, mut h1, mut h2) = (z2, z2, z2);
    let (mut s0, mut s1, mut s2) = (0.0_f64, 0.0_f64, 0.0_f64);

    macro_rules! rem_step {
        ($ls:expr, $v0:expr, $v1:expr, $v2:expr) => {{
            let (v0, v1, v2) = ($v0, $v1, $v2);
            if HAS4 {
                let a4 = loadu_pd4(&$ls[..4].as_chunks::<4>().0[0]);
                q0 = _mm256_fmadd_pd(a4, _mm256_set1_pd(v0), q0);
                if W >= 2 {
                    q1 = _mm256_fmadd_pd(a4, _mm256_set1_pd(v1), q1);
                }
                if W == 3 {
                    q2 = _mm256_fmadd_pd(a4, _mm256_set1_pd(v2), q2);
                }
            }
            if HAS2 {
                let a2 = loadu_pd2(&$ls[off2..off2 + 2].as_chunks::<2>().0[0]);
                h0 = _mm_fmadd_pd(a2, _mm_set1_pd(v0), h0);
                if W >= 2 {
                    h1 = _mm_fmadd_pd(a2, _mm_set1_pd(v1), h1);
                }
                if W == 3 {
                    h2 = _mm_fmadd_pd(a2, _mm_set1_pd(v2), h2);
                }
            }
            if HAS1 {
                let a1 = $ls[off1];
                s0 = a1.mul_add(v0, s0);
                if W >= 2 {
                    s1 = a1.mul_add(v1, s1);
                }
                if W == 3 {
                    s2 = a1.mul_add(v2, s2);
                }
            }
        }};
    }

    if rs == 1 && k > 0 {
        let (b0, b1, b2) = (&b0[..k], &b1[..k], &b2[..k]);
        let a_s = &a_data[ir..(k - 1) * lda + ir + mr];
        let mut ao = 0_usize;
        for p in 0..k {
            rem_step!(a_s[ao..ao + mr], b0[p], b1[p], b2[p]);
            ao += lda;
        }
    } else {
        for p in 0..k {
            let base = p * lda + ir;
            let t = p * rs;
            rem_step!(a_data[base..base + mr], b0[t], b1[t], b2[t]);
        }
    }

    let (qs, hs, ss) = ([q0, q1, q2], [h0, h1, h2], [s0, s1, s2]);
    let (av4, bv4, av2, bv2) = (
        _mm256_set1_pd(alpha),
        _mm256_set1_pd(beta),
        _mm_set1_pd(alpha),
        _mm_set1_pd(beta),
    );
    let direct = alpha == 1.0 && beta == 0.0;
    for dj in 0..W {
        let Some(col_s) = c.col_slice_mut(ir, j_base + dj, mr) else {
            return false;
        };
        if HAS4 {
            if direct {
                storeu_pd4(&mut col_s[..4].as_chunks_mut::<4>().0[0], qs[dj]);
            } else {
                commit_col4_avx2(&mut col_s[..4], qs[dj], av4, bv4, beta);
            }
        }
        if HAS2 {
            let dst2 = &mut col_s[off2..off2 + 2];
            if direct {
                storeu_pd2(&mut dst2.as_chunks_mut::<2>().0[0], hs[dj]);
            } else {
                commit_col2_avx2(dst2, hs[dj], av2, bv2, beta);
            }
        }
        if HAS1 {
            if direct {
                col_s[off1] = ss[dj];
            } else {
                commit_scalar_entry(&mut col_s[off1], ss[dj], alpha, beta, true);
            }
        }
    }
    true
}

#[inline]
#[target_feature(enable = "avx2,fma")]
fn dispatch_rem_rows_sub<const W: usize>(
    c: &mut MatMut<'_, f64>,
    pos: (usize, usize),
    rem_rows: usize,
    a_data: &[f64],
    lda: usize,
    b: MatRef<'_, f64>,
    ab: (f64, f64),
) -> bool {
    match rem_rows {
        7 => direct_rem_rows_w_avx2::<true, true, true, W>(c, pos, a_data, lda, b, ab),
        6 => direct_rem_rows_w_avx2::<true, true, false, W>(c, pos, a_data, lda, b, ab),
        5 => direct_rem_rows_w_avx2::<true, false, true, W>(c, pos, a_data, lda, b, ab),
        4 => direct_rem_rows_w_avx2::<true, false, false, W>(c, pos, a_data, lda, b, ab),
        3 => direct_rem_rows_w_avx2::<false, true, true, W>(c, pos, a_data, lda, b, ab),
        2 => direct_rem_rows_w_avx2::<false, true, false, W>(c, pos, a_data, lda, b, ab),
        1 => direct_rem_rows_w_avx2::<false, false, true, W>(c, pos, a_data, lda, b, ab),
        _ => true,
    }
}

/// Zero-pack direct `m x W` (`W in 1..=6`) column-major strip (`8xW` + fused `(4+2+1)xW`),
/// loading strictly active lanes with `0` stack zeroing and `0` packing copies!
#[inline(never)]
#[target_feature(enable = "avx2,fma")]
fn direct_col_strip_w_avx2<const W: usize>(
    c: &mut MatMut<'_, f64>,
    j_base: usize,
    a_data: &[f64],
    lda: usize,
    b: MatRef<'_, f64>,
    ab: (f64, f64),
) -> bool {
    let (alpha, beta) = ab;
    let m = c.nrows();
    let k = b.nrows();
    let rs = b.row_stride();
    let b0 = rhs_col(b, j_base);
    let b1 = if W >= 2 { rhs_col(b, j_base + 1) } else { b0 };
    let b2 = if W >= 3 { rhs_col(b, j_base + 2) } else { b0 };
    let b3 = if W >= 4 { rhs_col(b, j_base + 3) } else { b0 };
    let b4 = if W >= 5 { rhs_col(b, j_base + 4) } else { b0 };
    let b5 = if W == 6 { rhs_col(b, j_base + 5) } else { b0 };

    let alpha_v4 = _mm256_set1_pd(alpha);
    let beta_v4 = _mm256_set1_pd(beta);

    let mut ir = 0_usize;
    while ir + 8 <= m {
        let z = _mm256_setzero_pd();
        let (mut c00, mut c10, mut c01, mut c11, mut c02, mut c12) = (z, z, z, z, z, z);
        let (mut c03, mut c13, mut c04, mut c14, mut c05, mut c15) = (z, z, z, z, z, z);
        let mut p = 0_usize;
        while p + 2 <= k {
            let (off0, t0) = (p * lda + ir, p * rs);
            step_8x_w!(
                W,
                a_data[off0..off0 + 8],
                b0[t0],
                b1[t0],
                b2[t0],
                b3[t0],
                b4[t0],
                b5[t0],
                c00,
                c10,
                c01,
                c11,
                c02,
                c12,
                c03,
                c13,
                c04,
                c14,
                c05,
                c15
            );
            let p1 = p + 1;
            let (off1, t1) = (p1 * lda + ir, p1 * rs);
            step_8x_w!(
                W,
                a_data[off1..off1 + 8],
                b0[t1],
                b1[t1],
                b2[t1],
                b3[t1],
                b4[t1],
                b5[t1],
                c00,
                c10,
                c01,
                c11,
                c02,
                c12,
                c03,
                c13,
                c04,
                c14,
                c05,
                c15
            );
            p += 2;
        }
        if p < k {
            let (off, t) = (p * lda + ir, p * rs);
            step_8x_w!(
                W,
                a_data[off..off + 8],
                b0[t],
                b1[t],
                b2[t],
                b3[t],
                b4[t],
                b5[t],
                c00,
                c10,
                c01,
                c11,
                c02,
                c12,
                c03,
                c13,
                c04,
                c14,
                c05,
                c15
            );
        }
        let pairs = [
            (c00, c10),
            (c01, c11),
            (c02, c12),
            (c03, c13),
            (c04, c14),
            (c05, c15),
        ];
        let write_col8 = |col_s: &mut [f64], (top, bot): (__m256d, __m256d)| {
            if alpha == 1.0 && beta == 0.0 {
                let (ch, _) = col_s[..8].as_chunks_mut::<4>();
                storeu_pd4(&mut ch[0], top);
                storeu_pd4(&mut ch[1], bot);
            } else {
                commit_col8_avx2(col_s, top, bot, alpha_v4, beta_v4, beta, true);
            }
        };
        if W == 6
            && let Some(cols6) = c.col_slices_6_mut(ir, j_base, 8)
        {
            for (col_s, &pair) in cols6.into_iter().zip(pairs.iter()) {
                write_col8(col_s, pair);
            }
        } else {
            for (dj, &pair) in pairs.iter().enumerate().take(W) {
                let Some(col_s) = c.col_slice_mut(ir, j_base + dj, 8) else {
                    return false;
                };
                write_col8(col_s, pair);
            }
        }
        ir += 8;
    }

    let rem_rows = m - ir;
    if rem_rows == 0 {
        return true;
    }
    match W {
        6 => {
            dispatch_rem_rows_sub::<3>(c, (ir, j_base), rem_rows, a_data, lda, b, ab)
                && dispatch_rem_rows_sub::<3>(c, (ir, j_base + 3), rem_rows, a_data, lda, b, ab)
        }
        5 => {
            dispatch_rem_rows_sub::<3>(c, (ir, j_base), rem_rows, a_data, lda, b, ab)
                && dispatch_rem_rows_sub::<2>(c, (ir, j_base + 3), rem_rows, a_data, lda, b, ab)
        }
        4 => {
            dispatch_rem_rows_sub::<2>(c, (ir, j_base), rem_rows, a_data, lda, b, ab)
                && dispatch_rem_rows_sub::<2>(c, (ir, j_base + 2), rem_rows, a_data, lda, b, ab)
        }
        3 => dispatch_rem_rows_sub::<3>(c, (ir, j_base), rem_rows, a_data, lda, b, ab),
        2 => dispatch_rem_rows_sub::<2>(c, (ir, j_base), rem_rows, a_data, lda, b, ab),
        1 => dispatch_rem_rows_sub::<1>(c, (ir, j_base), rem_rows, a_data, lda, b, ab),
        _ => false,
    }
}

/// Core zero-pack column-major `C` + column-major `A` driver (`0` stack zeroing, arbitrary `m`!).
#[inline]
#[target_feature(enable = "avx2,fma")]
fn exec_direct_col_a_avx2(
    c: &mut MatMut<'_, f64>,
    alpha: f64,
    beta: f64,
    a_data: &[f64],
    lda: usize,
    b: MatRef<'_, f64>,
) -> bool {
    let (m, n, k) = (c.nrows(), c.ncols(), b.nrows());

    if m == 12 {
        let mut jr = 0_usize;
        while jr + 4 <= n {
            if !direct_12x_strip_avx2::<4>(c, jr, a_data, lda, b, (alpha, beta)) {
                return false;
            }
            jr += 4;
        }
        let rem = n - jr;
        if rem > 0 {
            let ok = match rem {
                3 => direct_12x_strip_avx2::<3>(c, jr, a_data, lda, b, (alpha, beta)),
                2 => direct_12x_strip_avx2::<2>(c, jr, a_data, lda, b, (alpha, beta)),
                1 => direct_12x_strip_avx2::<1>(c, jr, a_data, lda, b, (alpha, beta)),
                _ => false,
            };
            if !ok {
                return false;
            }
        }
        return true;
    }

    let mut jr = 0_usize;
    if m.is_multiple_of(MR)
        && m <= 4 * MR
        && n >= 4
        && alpha == 1.0
        && beta == 0.0
        && lda == m
        && let Some(b_data) = b.try_as_col_major_slice()
        && let Some(out) = c.try_as_col_major_slice_mut()
    {
        overwrite_full_strips(out, a_data, b_data, m, n, k);
        jr = n / 4 * 4;
    }

    while jr + 6 <= n {
        if !direct_col_strip_w_avx2::<6>(c, jr, a_data, lda, b, (alpha, beta)) {
            return false;
        }
        jr += 6;
    }
    let rem = n - jr;
    if rem > 0 {
        let ok = match rem {
            5 => direct_col_strip_w_avx2::<5>(c, jr, a_data, lda, b, (alpha, beta)),
            4 => direct_col_strip_w_avx2::<4>(c, jr, a_data, lda, b, (alpha, beta)),
            3 => direct_col_strip_w_avx2::<3>(c, jr, a_data, lda, b, (alpha, beta)),
            2 => direct_col_strip_w_avx2::<2>(c, jr, a_data, lda, b, (alpha, beta)),
            1 => direct_col_strip_w_avx2::<1>(c, jr, a_data, lda, b, (alpha, beta)),
            _ => false,
        };
        if !ok {
            return false;
        }
    }
    true
}

/// Outlined stack-transposing helper for small row-major `A` (`m <= 32, k <= 64`), keeping its
/// stack frame completely out of the `ColMajor` `A` fast path.
#[inline(never)]
#[target_feature(enable = "avx2,fma")]
fn stage_and_exec_small_row_a<const CAP: usize>(
    c: &mut MatMut<'_, f64>,
    alpha: f64,
    beta: f64,
    a_data: &[f64],
    rsa: usize,
    b: MatRef<'_, f64>,
) -> bool {
    let (m, k) = (c.nrows(), b.nrows());
    let mut a_stage = [0.0_f64; CAP];
    let dst = &mut a_stage[..m * k];
    let m4 = m / 4 * 4;
    let k4 = k / 4 * 4;
    for i in (0..m4).step_by(4) {
        let r0 = &a_data[i * rsa..i * rsa + k];
        let r1 = &a_data[(i + 1) * rsa..(i + 1) * rsa + k];
        let r2 = &a_data[(i + 2) * rsa..(i + 2) * rsa + k];
        let r3 = &a_data[(i + 3) * rsa..(i + 3) * rsa + k];
        for p in (0..k4).step_by(4) {
            let cols = transpose4([
                loadu_pd4(&r0[p..p + 4].as_chunks::<4>().0[0]),
                loadu_pd4(&r1[p..p + 4].as_chunks::<4>().0[0]),
                loadu_pd4(&r2[p..p + 4].as_chunks::<4>().0[0]),
                loadu_pd4(&r3[p..p + 4].as_chunks::<4>().0[0]),
            ]);
            for (q, &col) in cols.iter().enumerate() {
                let off = (p + q) * m + i;
                storeu_pd4(&mut dst[off..off + 4].as_chunks_mut::<4>().0[0], col);
            }
        }
        for p in k4..k {
            let off = p * m + i;
            dst[off] = r0[p];
            dst[off + 1] = r1[p];
            dst[off + 2] = r2[p];
            dst[off + 3] = r3[p];
        }
    }
    for i in m4..m {
        let row = &a_data[i * rsa..i * rsa + k];
        for (p, &val) in row.iter().enumerate() {
            dst[p * m + i] = val;
        }
    }
    exec_direct_col_a_avx2(c, alpha, beta, dst, m, b)
}

/// Attempt zero-pack direct register-tiled AVX2+FMA GEMM on small/shallow views (`k <= 64`)
/// across column-major, row-major, and mixed layouts (`C^T = beta * C^T + alpha * B^T * A^T`).
#[inline]
#[target_feature(enable = "avx2,fma")]
pub(super) fn try_gemm_direct_small_avx2_fma(
    beta: f64,
    c: &mut MatMut<'_, f64>,
    alpha: f64,
    a: MatRef<'_, f64>,
    b: MatRef<'_, f64>,
) -> bool {
    if !c.is_col_major() {
        if c.is_row_major() && (c.ncols() <= 1 || c.col_stride() == 1) {
            let mut ct = c.reborrow_mut().transpose_mut();
            return try_gemm_direct_small_col_c(beta, &mut ct, alpha, b.transpose(), a.transpose());
        }
        return false;
    }
    try_gemm_direct_small_col_c(beta, c, alpha, a, b)
}

#[inline]
#[target_feature(enable = "avx2,fma")]
fn try_gemm_direct_small_col_c(
    beta: f64,
    c: &mut MatMut<'_, f64>,
    alpha: f64,
    a: MatRef<'_, f64>,
    b: MatRef<'_, f64>,
) -> bool {
    let (m, k) = (c.nrows(), a.ncols());
    if !c.is_col_major() || (m > 1 && c.row_stride() != 1) {
        return false;
    }
    if let Some((a_data, lda)) = a.try_strided_col_major() {
        return exec_direct_col_a_avx2(c, alpha, beta, a_data, lda, b);
    }
    const L1D_DIRECT_DIM_MAX: usize = 40;
    const ROW_STAGE_CAP: usize = L1D_DIRECT_DIM_MAX * DIRECT_SMALL_K_MAX;
    if m <= L1D_DIRECT_DIM_MAX
        && k <= DIRECT_SMALL_K_MAX
        && let Some((a_data, rsa)) = a.try_strided_row_major()
    {
        let elems = m * k;
        return if elems <= 256 {
            stage_and_exec_small_row_a::<256>(c, alpha, beta, a_data, rsa, b)
        } else if elems <= 1024 {
            stage_and_exec_small_row_a::<1024>(c, alpha, beta, a_data, rsa, b)
        } else {
            stage_and_exec_small_row_a::<ROW_STAGE_CAP>(c, alpha, beta, a_data, rsa, b)
        };
    }
    false
}

#[inline]
#[target_feature(enable = "avx2,fma")]
fn is_ordinary_small_mat(a: MatRef<'_, f64>) -> bool {
    if let Some(flat) = a
        .try_as_col_major_slice()
        .or_else(|| a.try_as_row_major_slice())
    {
        return ordinary_strips([flat]);
    }
    if let Some((data, cs)) = a.try_strided_col_major() {
        let m = a.nrows();
        return (0..a.ncols()).all(|j| ordinary_strips([&data[j * cs..j * cs + m]]));
    }
    if let Some((data, rs)) = a.try_strided_row_major() {
        let n = a.ncols();
        return (0..a.nrows()).all(|i| ordinary_strips([&data[i * rs..i * rs + n]]));
    }
    for j in 0..a.ncols() {
        for i in 0..a.nrows() {
            if !ordinary(a[(i, j)]) {
                return false;
            }
        }
    }
    true
}

#[inline(never)]
#[target_feature(enable = "avx2,fma")]
fn overwrite_12x_strip_w<const W: usize>(
    out: &mut [[f64; 12]],
    a: &[[f64; 12]],
    b: &[f64],
    k: usize,
) {
    let b0 = &b[..k];
    let b1 = if W >= 2 { &b[k..2 * k] } else { b0 };
    let b2 = if W >= 3 { &b[2 * k..3 * k] } else { b0 };
    let b3 = if W == 4 { &b[3 * k..4 * k] } else { b0 };
    let z = _mm256_setzero_pd();
    let (mut r00, mut r10, mut r20, mut r01, mut r11, mut r21) = (z, z, z, z, z, z);
    let (mut r02, mut r12, mut r22, mut r03, mut r13, mut r23) = (z, z, z, z, z, z);
    for ((((a_col, &x0), &x1), &x2), &x3) in a[..k].iter().zip(b0).zip(b1).zip(b2).zip(b3) {
        let (ac, _) = a_col.as_chunks::<4>();
        let (a0, a1, a2) = (loadu_pd4(&ac[0]), loadu_pd4(&ac[1]), loadu_pd4(&ac[2]));
        let v0 = _mm256_set1_pd(x0);
        (r00, r10, r20) = (
            _mm256_fmadd_pd(a0, v0, r00),
            _mm256_fmadd_pd(a1, v0, r10),
            _mm256_fmadd_pd(a2, v0, r20),
        );
        if W >= 2 {
            let v1 = _mm256_set1_pd(x1);
            (r01, r11, r21) = (
                _mm256_fmadd_pd(a0, v1, r01),
                _mm256_fmadd_pd(a1, v1, r11),
                _mm256_fmadd_pd(a2, v1, r21),
            );
        }
        if W >= 3 {
            let v2 = _mm256_set1_pd(x2);
            (r02, r12, r22) = (
                _mm256_fmadd_pd(a0, v2, r02),
                _mm256_fmadd_pd(a1, v2, r12),
                _mm256_fmadd_pd(a2, v2, r22),
            );
        }
        if W == 4 {
            let v3 = _mm256_set1_pd(x3);
            (r03, r13, r23) = (
                _mm256_fmadd_pd(a0, v3, r03),
                _mm256_fmadd_pd(a1, v3, r13),
                _mm256_fmadd_pd(a2, v3, r23),
            );
        }
    }
    let cols = [
        (r00, r10, r20),
        (r01, r11, r21),
        (r02, r12, r22),
        (r03, r13, r23),
    ];
    for (dst, &(t0, t1, t2)) in out.iter_mut().take(W).zip(&cols) {
        let (ch, _) = dst.as_chunks_mut::<4>();
        storeu_pd4(&mut ch[0], t0);
        storeu_pd4(&mut ch[1], t1);
        storeu_pd4(&mut ch[2], t2);
    }
}

#[target_feature(enable = "avx2,fma")]
fn checked_product(c: &mut [f64], a: &[f64], b: &[f64], m: usize, n: usize, k: usize) -> bool {
    if m == 8 && n == 8 && k == 8 {
        if !ordinary_strips([&a[..64], &b[..64]]) {
            return false;
        }
        let left = &a.as_chunks::<8>().0[..8];
        let out = &mut c.as_chunks_mut::<8>().0[..8];
        let right = &b.as_chunks::<8>().0[..8];
        for start in [0, 4] {
            let mut acc = [[_mm256_setzero_pd(); 2]; 4];
            for p in 0..8 {
                rank1_update_8x4!(
                    acc,
                    left[p],
                    right[start][p],
                    right[start + 1][p],
                    right[start + 2][p],
                    right[start + 3][p]
                );
            }
            for i in 0..4 {
                overwrite_col8(&mut out[start + i], acc[i]);
            }
        }
        return true;
    }
    if m == 4 && n == 4 && k == 4 {
        let (a, b) = (&a[..16], &b[..16]);
        if !ordinary_strips([a, b]) {
            return false;
        }
        overwrite_four(&mut c[..16], a, Some(b));
        return true;
    }
    if !ordinary_strips([a, b]) {
        return false;
    }
    if m == 12 {
        let left = &a.as_chunks::<12>().0[..k];
        let out = &mut c.as_chunks_mut::<12>().0[..n];
        let mut jr = 0_usize;
        while jr + 4 <= n {
            overwrite_12x_strip_w::<4>(&mut out[jr..jr + 4], left, &b[jr * k..], k);
            jr += 4;
        }
        match n - jr {
            3 => overwrite_12x_strip_w::<3>(&mut out[jr..], left, &b[jr * k..], k),
            2 => overwrite_12x_strip_w::<2>(&mut out[jr..], left, &b[jr * k..], k),
            1 => overwrite_12x_strip_w::<1>(&mut out[jr..], left, &b[jr * k..], k),
            _ => {}
        }
        return true;
    }
    if m == 4 {
        overwrite_four(c, a, Some(b));
    } else {
        overwrite_full_strips(c, a, b, m, n, k);
        if n.is_multiple_of(4) {
            return true;
        }
        let start = n / 4 * 4;
        let tail = c[start * m..].as_chunks_mut::<MR>().0;
        let left = a.as_chunks::<MR>().0;
        let right = &b[start * k..];
        match m / MR {
            1 => overwrite_columns::<1, 1, 1>(tail, left, right, k),
            2 => overwrite_columns::<2, 2, 1>(tail, left, right, k),
            3 => overwrite_columns::<3, 3, 1>(tail, left, right, k),
            _ => overwrite_columns::<4, 2, 1>(tail, left, right, k),
        }
    }
    true
}

#[inline]
#[target_feature(enable = "avx2,fma")]
fn checked_small_gemm_avx2(
    c: &mut MatMut<'_, f64>,
    a: MatRef<'_, f64>,
    b: MatRef<'_, f64>,
) -> bool {
    let ok = if let (Some(af), Some(bf)) = (
        a.try_as_col_major_slice()
            .or_else(|| a.try_as_row_major_slice()),
        b.try_as_col_major_slice()
            .or_else(|| b.try_as_row_major_slice()),
    ) {
        ordinary_strips([af, bf])
    } else {
        is_ordinary_small_mat(a) && is_ordinary_small_mat(b)
    };
    if !ok {
        return false;
    }
    try_gemm_direct_small_avx2_fma(0.0, c, 1.0, a, b)
}

/// Try a complete `alpha = 1, beta = 0` overwrite before generic strided dispatch.
/// Any non-ordinary input or unsupported view leaves `c` 100% untouched so the public
/// validator reports the caller's exact argument name and canonical column-major index.
#[inline(always)]
pub(crate) fn try_overwrite(
    beta: f64,
    c: &mut MatMut<'_, f64>,
    alpha: f64,
    a: MatRef<'_, f64>,
    b: Option<MatRef<'_, f64>>,
) -> bool {
    let (m, k) = a.shape();
    let n = c.ncols();
    // Architectural 32 KiB L1d working-set bound (`4,096` `f64`s across `A + B + C`) for general
    // mixed-layout direct GEMM overwrites (`m, n <= 40, k <= 64`), plus zero-staging unpackless
    // column-strip streaming when `A + B_strip` (`(rows + NR) * k <= 5,632` `f64`s, `<= 72`) fits
    // the L1d/L2 hot window on matching unit-stride `(A, B, C)` layouts without `16`-row alignment.
    const L1D_DIRECT_F64_CAP: usize = 4_096;
    const L1D_DIRECT_DIM_MAX: usize = 40;
    const UNPACKLESS_STRIP_F64_CAP: usize = 5_632;
    const UNPACKLESS_STRIP_DIM_MAX: usize = if cfg!(miri) { KC } else { 72 };
    if alpha != 1.0
        || beta != 0.0
        || m == 0
        || n == 0
        || k == 0
        || c.nrows() != m
        || !has_avx2_fma()
    {
        return false;
    }
    if b.is_none() && (m > DIRECT_SMALL_DIM_MAX || n > DIRECT_SMALL_DIM_MAX) {
        return false;
    }
    if let Some(b_mat) = b {
        let within_l1d_mixed = m <= L1D_DIRECT_DIM_MAX
            && n <= L1D_DIRECT_DIM_MAX
            && k <= DIRECT_SMALL_K_MAX
            && (m <= DIRECT_SMALL_DIM_MAX
                || m.saturating_mul(k)
                    .saturating_add(k.saturating_mul(n))
                    .saturating_add(m.saturating_mul(n))
                    <= L1D_DIRECT_F64_CAP);
        if !within_l1d_mixed {
            let same_col = c.is_col_major()
                && (m <= 1 || c.row_stride() == 1)
                && a.is_col_major()
                && (m <= 1 || a.row_stride() == 1)
                && b_mat.is_col_major()
                && (k <= 1 || b_mat.row_stride() == 1);
            let same_row = c.is_row_major()
                && (n <= 1 || c.col_stride() == 1)
                && a.is_row_major()
                && (k <= 1 || a.col_stride() == 1)
                && b_mat.is_row_major()
                && (n <= 1 || b_mat.col_stride() == 1);
            let eff_rows = if same_row && !same_col { n } else { m };
            let within_unpackless_strip = (same_col || same_row)
                && !eff_rows.is_multiple_of(16)
                && m <= UNPACKLESS_STRIP_DIM_MAX
                && n <= UNPACKLESS_STRIP_DIM_MAX
                && k <= UNPACKLESS_STRIP_DIM_MAX
                && eff_rows.saturating_add(NR).saturating_mul(k) <= UNPACKLESS_STRIP_F64_CAP;
            if !within_unpackless_strip {
                return false;
            }
        }
    }
    const {
        assert!(DIRECT_SMALL_K_MAX < 256);
    }
    let panels = k > DIRECT_SMALL_K_MAX;
    if b.is_none()
        && panels
        && (m < MR
            || k.saturating_mul(m * (m + 1) / 2) >= 2 * SYRK_SLAB_FMAS
            || !matches!(a.row_stride(), 1 | 2)
            || a.col_stride() <= (m - 1) * a.row_stride())
    {
        return false;
    }
    if let Some(b) = b {
        if b.shape() != (k, n) {
            return false;
        }
        let (dst, left, right, rows, cols) = if c.row_stride() == 1 {
            (
                c.try_as_col_major_slice_mut(),
                a.try_as_col_major_slice(),
                b.try_as_col_major_slice(),
                m,
                n,
            )
        } else {
            (
                c.try_as_row_major_slice_mut(),
                b.try_as_row_major_slice(),
                a.try_as_row_major_slice(),
                n,
                m,
            )
        };
        if !panels
            && ((rows == 4 && cols.is_multiple_of(4))
                || rows == 12
                || (rows.is_multiple_of(MR) && rows <= 4 * MR))
            && let (Some(dst), Some(left), Some(right)) = (dst, left, right)
        {
            // SAFETY: `has_avx2_fma()` verified `avx2` and `fma`; `left` and `right` are shared,
            // `dst` is exclusive and disjoint.
            return unsafe { checked_product(dst, left, right, rows, cols, k) };
        }
        if k <= UNPACKLESS_STRIP_DIM_MAX
            && ((c.is_col_major() && (m <= 1 || c.row_stride() == 1))
                || (c.is_row_major() && (n <= 1 || c.col_stride() == 1)))
        {
            // SAFETY: `has_avx2_fma()` verified `avx2` and `fma`; `a` and `b` are certified
            // ordinary before any write to exclusive `c`.
            return unsafe { checked_small_gemm_avx2(c, a, b) };
        }
        return false;
    }
    if m != n || !(panels || m == 4 || m.is_multiple_of(MR)) {
        return false;
    }
    let dst = if c.row_stride() == 1 {
        c.try_as_col_major_slice_mut()
    } else {
        c.try_as_row_major_slice_mut()
    };
    let Some(dst) = dst else {
        return false;
    };
    if panels || a.try_as_col_major_slice().is_some() {
        // SAFETY: `has_avx2_fma()` verified `avx2` and `fma`; input is shared, `dst` is exclusive.
        return unsafe { checked_symmetric(dst, a, panels) };
    }
    if let Some(left) = a.try_as_row_major_slice() {
        // SAFETY: `has_avx2_fma()` verified `avx2` and `fma`; input is shared, `dst` is exclusive.
        return unsafe { checked_symmetric_row(dst, left, m, k) };
    }
    false
}

#[inline]
#[target_feature(enable = "avx2,fma")]
pub(super) fn overwrite_four(c: &mut [f64], a: &[f64], b: Option<&[f64]>) {
    let left = a.as_chunks::<4>().0;
    for (j, out) in c
        .as_chunks_mut::<4>()
        .0
        .as_chunks_mut::<4>()
        .0
        .iter_mut()
        .enumerate()
    {
        let mut acc = [_mm256_setzero_pd(); 4];
        for (p, x) in left.iter().enumerate() {
            let v = loadu_pd4(x);
            for col in 0..4 {
                let right = if let Some(b) = b {
                    b[(4 * j + col) * left.len() + p]
                } else {
                    x[col]
                };
                acc[col] = _mm256_fmadd_pd(v, _mm256_set1_pd(right), acc[col]);
            }
        }
        for col in 0..4 {
            storeu_pd4(&mut out[col], acc[col]);
        }
    }
}

#[inline]
#[target_feature(enable = "avx2,fma")]
fn overwrite_full_strips(c: &mut [f64], a: &[f64], b: &[f64], m: usize, n: usize, k: usize) {
    let (a, _) = a.as_chunks::<MR>();
    let (c, _) = c.as_chunks_mut::<MR>();
    let c = &mut c[..(n / 4 * 4) * (m / MR)];
    match m / MR {
        1 => overwrite_columns::<1, 1, 4>(c, a, b, k),
        2 => overwrite_pairs::<2>(c, a, b, k),
        3 => overwrite_columns::<3, 3, 2>(c, a, b, k),
        4 => overwrite_pairs::<4>(c, a, b, k),
        rows => {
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
    }
}

#[inline]
#[target_feature(enable = "avx2,fma")]
fn overwrite_pairs<const R: usize>(c: &mut [[f64; MR]], a: &[[f64; MR]], b: &[f64], k: usize) {
    let cols = c.len() / R / 6 * 6;
    let (left, right) = c.split_at_mut(cols * R);
    overwrite_columns::<R, 2, 3>(left, a, b, k);
    overwrite_columns::<R, 2, 2>(right, a, &b[cols * k..], k);
}

#[inline]
#[target_feature(enable = "avx2,fma")]
fn overwrite_columns<const R: usize, const H: usize, const W: usize>(
    c: &mut [[f64; MR]],
    a: &[[f64; MR]],
    mut b: &[f64],
    k: usize,
) {
    debug_assert!(R.is_multiple_of(H) && c.len().is_multiple_of(R * W));
    let a = &a.as_chunks::<R>().0[..k];
    let c = c.as_chunks_mut::<R>().0.as_chunks_mut::<W>().0;
    for out in c {
        let mut cols = [&[][..]; W];
        for col in &mut cols {
            let (head, tail) = b.split_at(k);
            *col = head;
            b = tail;
        }
        for ir in (0..R).step_by(H) {
            let z = _mm256_setzero_pd();
            let mut acc = [[[z; 2]; H]; W];
            for p in 0..k {
                let mut v = [z; W];
                for j in 0..W {
                    v[j] = _mm256_set1_pd(cols[j][p]);
                }
                for i in 0..H {
                    for (half, lanes) in a[p][ir + i].as_chunks::<4>().0.iter().enumerate() {
                        let left = loadu_pd4(lanes);
                        for j in 0..W {
                            acc[j][i][half] = _mm256_fmadd_pd(left, v[j], acc[j][i][half]);
                        }
                    }
                }
            }
            for j in 0..W {
                for i in 0..H {
                    overwrite_col8(&mut out[j][ir + i], acc[j][i]);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use linearspan_core::{Mat, Par, Workspace};

    use super::try_overwrite;
    use crate::blas3::gemm_scalar_into;
    use crate::simd::x86_avx2::has_avx2_fma;

    #[test]
    fn small_direct_gemm_matches_scalar_fma_to_zero_ulp_across_all_8_layouts_and_remainders() {
        if !has_avx2_fma() {
            return;
        }
        let mut ws = Workspace::new();
        let shapes: &[(usize, usize, usize)] = if cfg!(miri) {
            &[(5, 7, 6), (12, 12, 12), (15, 13, 11)]
        } else {
            &[
                (5, 7, 6),
                (7, 9, 11),
                (12, 12, 12),
                (12, 15, 17),
                (17, 19, 13),
                (23, 21, 29),
                (31, 31, 31),
                (32, 31, 17),
                (33, 33, 33),
            ]
        };

        for &(m, n, k) in shapes {
            let a_cm = Mat::from_fn(m, k, |i, p| {
                ((i * 7 + p * 3 + 1) % 23) as f64 * 0.125 - 1.25
            });
            let b_cm = Mat::from_fn(k, n, |p, j| {
                ((p * 5 + j * 11 + 2) % 29) as f64 * 0.125 - 1.5
            });
            let a_rm = a_cm.to_row_major();
            let b_rm = b_cm.to_row_major();

            let mut want = Mat::zeros(m, n);
            gemm_scalar_into(
                0.0,
                want.as_mut(),
                1.0,
                a_cm.as_ref(),
                b_cm.as_ref(),
                Par::Seq,
                &mut ws,
            )
            .unwrap();

            for a_view in [a_cm.as_ref(), a_rm.as_ref()] {
                for b_view in [b_cm.as_ref(), b_rm.as_ref()] {
                    for c_row in [false, true] {
                        let mut got = if c_row {
                            Mat::from_fn_row_major(m, n, |_, _| f64::NAN)
                        } else {
                            Mat::from_fn(m, n, |_, _| f64::NAN)
                        };
                        assert!(
                            try_overwrite(0.0, &mut got.as_mut(), 1.0, a_view, Some(b_view)),
                            "expected small overwrite to handle {m}x{n}x{k} c_row={c_row}"
                        );
                        for j in 0..n {
                            for i in 0..m {
                                assert_eq!(
                                    got[(i, j)].to_bits(),
                                    want[(i, j)].to_bits(),
                                    "mismatch at ({i},{j}) for {m}x{n}x{k} c_row={c_row}"
                                );
                            }
                        }
                    }
                }
            }
        }

        // Verify unpackless L1d/L2 column-strip boundary orders (`N=63, 65`) and fail-closed
        // untouched-destination semantics on non-ordinary inputs.
        let strip_orders: &[usize] = if cfg!(miri) { &[15] } else { &[63, 65, 71] };
        for &ord in strip_orders {
            let a_cm = Mat::from_fn(ord, ord, |i, p| ((i * 3 + p * 5) % 19) as f64 * 0.25 - 2.0);
            let b_cm = Mat::from_fn(ord, ord, |p, j| ((p * 7 + j * 2) % 23) as f64 * 0.125 - 1.0);
            let mut want = Mat::zeros(ord, ord);
            gemm_scalar_into(
                0.0,
                want.as_mut(),
                1.0,
                a_cm.as_ref(),
                b_cm.as_ref(),
                Par::Seq,
                &mut ws,
            )
            .unwrap();

            for c_row in [false, true] {
                let a_rm = a_cm.to_row_major();
                let b_rm = b_cm.to_row_major();
                let (av, bv) = if c_row {
                    (a_rm.as_ref(), b_rm.as_ref())
                } else {
                    (a_cm.as_ref(), b_cm.as_ref())
                };
                let mut got = if c_row {
                    Mat::from_fn_row_major(ord, ord, |_, _| -999.0)
                } else {
                    Mat::from_fn(ord, ord, |_, _| -999.0)
                };
                assert!(try_overwrite(0.0, &mut got.as_mut(), 1.0, av, Some(bv)));
                for j in 0..ord {
                    for i in 0..ord {
                        assert_eq!(got[(i, j)].to_bits(), want[(i, j)].to_bits());
                    }
                }

                let mut b_bad = b_cm.clone();
                b_bad[(ord - 1, ord - 1)] = f64::NAN;
                let b_bad_rm = b_bad.to_row_major();
                let bv_bad = if c_row {
                    b_bad_rm.as_ref()
                } else {
                    b_bad.as_ref()
                };
                let mut untouched = if c_row {
                    Mat::from_fn_row_major(ord, ord, |i, j| (i * 100 + j) as f64)
                } else {
                    Mat::from_fn(ord, ord, |i, j| (i * 100 + j) as f64)
                };
                assert!(!try_overwrite(
                    0.0,
                    &mut untouched.as_mut(),
                    1.0,
                    av,
                    Some(bv_bad)
                ));
                for j in 0..ord {
                    for i in 0..ord {
                        assert_eq!(untouched[(i, j)], (i * 100 + j) as f64);
                    }
                }
            }
        }
    }
}
