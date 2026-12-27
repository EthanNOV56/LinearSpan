//! Quarantined `aarch64` NEON (`ASIMD`) BLIS register-tiled `8 x 4` Level-3 microkernels
//! (`gemm`, `syrk`, lower-only `syrk_lower` / `syr2k_lower`, and fused `O(1)`-workspace
//! `gram_xtwx`).
//!
//! # Register Allocation (`MR = 8, NR = 4`, 32 Architectural 128-bit `v0..v31` Registers)
//!
//! - `c0[0..4]..c3[0..4]`: `16` `float64x2_t` accumulators (`4` vectors of `2 x f64` per column
//!   across `4` columns = `32` `f64` outputs held simultaneously in registers across the full
//!   `KC` panel, saturating 4-wide 4-cycle `fmla` pipelines with zero spills).
//! - `a0..a3`: `4` `float64x2_t` registers streaming `8` contiguous `f64` rows (`64` bytes = 1
//!   cache line) from the packed `A` micro-panel.
//! - `b01, b23`: `2` `float64x2_t` registers streaming `4` `f64` columns from the packed `B`
//!   micro-panel, consumed directly via lane-indexed `vfmaq_laneq_f64::<0>` and
//!   `vfmaq_laneq_f64::<1>` with zero broadcast/splat overhead (`22 / 32` live registers, or
//!   `28 / 32` under `2x` software-pipelined preload).

#![allow(
    unsafe_code,
    reason = "Quarantined runtime-checked aarch64 NEON 8x4 BLIS Level-3 GEMM/SYRK/SYR2K and fused weighted Gram microkernels."
)]

use core::arch::aarch64::{
    float64x2_t, uint64x2_t, vdupq_n_f64, vdupq_n_u64, vfmaq_f64, vfmaq_laneq_f64, vgetq_lane_f64,
    vld1q_f64, vld1q_u64, vmulq_f64, vst1q_f64, vst1q_u64, vtrn1q_f64, vtrn2q_f64,
};

use linearspan_core::{MatMut, MatRef, Par, Result, Workspace, WorkspaceFrame};

use super::aarch64_neon_blas12::try_gemv_mat_neon;
use super::packing::{
    KC, MICRO_KC, MR, NR, SMALL_MNK_MAX, blis_single_slab_scratch_elems, cache_blocking,
    is_small_gemm, is_small_symmetric, mc, pack_a_micro, pack_a_panel, pack_b_micro, pack_b_panel,
    pack_b_weighted_micro, pack_b_weighted_panel, packed_a_elems, packed_b_elems,
};
use super::packing_par::{
    DirectRight, TRI_LOWER, TRI_NONE, TRI_UPPER, mirror_lower_to_upper, run_symmetric_lower_packed,
    run_syrk_packed, scale_or_zero_mat, scale_or_zero_mode, tile_is_full_rect, tri_ir_bounds,
};
#[cfg(feature = "rayon")]
use super::packing_par::{
    max_par_slab_len, resolve_blis_par_slabs, resolve_lower_slabs, run_blis_par_slabs,
};
use crate::blas3::scale_or_zero_symmetric;

/// Runtime/compile-time check for `aarch64` NEON (`ASIMD`) support.
/// Standard `aarch64` targets enable `neon` statically (`0`-instruction constant `true`,
/// including under cross-arch Miri); custom `-C target-feature=-neon` builds query OS HWCAP.
#[inline]
#[must_use]
pub(crate) fn has_neon() -> bool {
    cfg!(target_feature = "neon")
        || (!cfg!(miri) && std::arch::is_aarch64_feature_detected!("neon"))
}

/// Unaligned 128-bit load of `2` contiguous `f64` values from a safe fixed-size reference.
#[inline]
#[target_feature(enable = "neon")]
pub(super) fn loadu_f64x2(src: &[f64; 2]) -> float64x2_t {
    let ptr = src.as_ptr();
    // SAFETY: `src` is a live shared reference to `[f64; 2]` (16 initialized bytes), so `ptr`
    // is non-null, carries valid shared provenance for 16 bytes, and `vld1q_f64` imposes no
    // 16-byte alignment requirement; `neon` is enabled by `#[target_feature]`.
    unsafe { vld1q_f64(ptr) }
}

/// Unaligned 128-bit store of `2` contiguous `f64` values into an exclusive fixed-size reference.
#[inline]
#[target_feature(enable = "neon")]
pub(super) fn storeu_f64x2(dst: &mut [f64; 2], vals: float64x2_t) {
    let ptr = dst.as_mut_ptr();
    // SAFETY: `dst` is an exclusive mutable reference to `[f64; 2]` (16 writable bytes), so
    // `ptr` is non-null, unaliased, carries valid mutable provenance for 16 bytes, and
    // `vst1q_f64` imposes no 16-byte alignment requirement; `neon` is enabled.
    unsafe { vst1q_f64(ptr, vals) }
}

/// `16`-register NEON accumulator tile representing an `8 x 4` column-major block of `f64`s.
#[derive(Clone, Copy)]
struct Acc8x4 {
    c0: [float64x2_t; 4],
    c1: [float64x2_t; 4],
    c2: [float64x2_t; 4],
    c3: [float64x2_t; 4],
}

impl Acc8x4 {
    #[inline]
    #[target_feature(enable = "neon")]
    fn zero() -> Self {
        let z = vdupq_n_f64(0.0);
        Self {
            c0: [z; 4],
            c1: [z; 4],
            c2: [z; 4],
            c3: [z; 4],
        }
    }

    #[inline]
    #[target_feature(enable = "neon")]
    fn rank1_step(&mut self, a_col: &[f64; MR], b_row: &[f64; NR]) {
        let (ac, _) = a_col.as_chunks::<2>();
        let (bc, _) = b_row.as_chunks::<2>();
        let a0 = loadu_f64x2(&ac[0]);
        let a1 = loadu_f64x2(&ac[1]);
        let a2 = loadu_f64x2(&ac[2]);
        let a3 = loadu_f64x2(&ac[3]);
        let b01 = loadu_f64x2(&bc[0]);
        let b23 = loadu_f64x2(&bc[1]);

        self.c0[0] = vfmaq_laneq_f64::<0>(self.c0[0], a0, b01);
        self.c0[1] = vfmaq_laneq_f64::<0>(self.c0[1], a1, b01);
        self.c0[2] = vfmaq_laneq_f64::<0>(self.c0[2], a2, b01);
        self.c0[3] = vfmaq_laneq_f64::<0>(self.c0[3], a3, b01);

        self.c1[0] = vfmaq_laneq_f64::<1>(self.c1[0], a0, b01);
        self.c1[1] = vfmaq_laneq_f64::<1>(self.c1[1], a1, b01);
        self.c1[2] = vfmaq_laneq_f64::<1>(self.c1[2], a2, b01);
        self.c1[3] = vfmaq_laneq_f64::<1>(self.c1[3], a3, b01);

        self.c2[0] = vfmaq_laneq_f64::<0>(self.c2[0], a0, b23);
        self.c2[1] = vfmaq_laneq_f64::<0>(self.c2[1], a1, b23);
        self.c2[2] = vfmaq_laneq_f64::<0>(self.c2[2], a2, b23);
        self.c2[3] = vfmaq_laneq_f64::<0>(self.c2[3], a3, b23);

        self.c3[0] = vfmaq_laneq_f64::<1>(self.c3[0], a0, b23);
        self.c3[1] = vfmaq_laneq_f64::<1>(self.c3[1], a1, b23);
        self.c3[2] = vfmaq_laneq_f64::<1>(self.c3[2], a2, b23);
        self.c3[3] = vfmaq_laneq_f64::<1>(self.c3[3], a3, b23);
    }

    #[inline]
    #[target_feature(enable = "neon")]
    fn to_cols(self) -> [[f64; MR]; NR] {
        let mut out = [[0.0_f64; MR]; NR];
        for (dst_col, vecs) in out
            .iter_mut()
            .zip([self.c0, self.c1, self.c2, self.c3].iter())
        {
            let (chunks, _) = dst_col.as_chunks_mut::<2>();
            storeu_f64x2(&mut chunks[0], vecs[0]);
            storeu_f64x2(&mut chunks[1], vecs[1]);
            storeu_f64x2(&mut chunks[2], vecs[2]);
            storeu_f64x2(&mut chunks[3], vecs[3]);
        }
        out
    }
}

/// Accumulate packed `MR = 8` by `NR = 4` micro-panels with `2x` unrolling in increasing `k` order.
#[inline]
#[target_feature(enable = "neon")]
fn accumulate_8x4_packed(mut acc: Acc8x4, pa: &[f64], pb: &[f64]) -> Acc8x4 {
    let (a, _) = pa.as_chunks::<MR>();
    let (b, _) = pb.as_chunks::<NR>();
    let (a_pairs, a_tail) = a.as_chunks::<2>();
    let (b_pairs, b_tail) = b.as_chunks::<2>();
    for (ap, bp) in a_pairs.iter().zip(b_pairs.iter()) {
        acc.rank1_step(&ap[0], &bp[0]);
        acc.rank1_step(&ap[1], &bp[1]);
    }
    if let ([a_last], [b_last]) = (a_tail, b_tail) {
        acc.rank1_step(a_last, b_last);
    }
    acc
}

/// Accumulate packed `A` (`MR = 8`) against `4` direct strided column-major `B` columns.
#[inline]
#[target_feature(enable = "neon")]
fn accumulate_8x4_direct_b(pa: &[f64], cols: [&[f64]; NR]) -> Acc8x4 {
    let [b0, b1, b2, b3] = cols;
    let (a, _) = pa.as_chunks::<MR>();
    let mut acc = Acc8x4::zero();
    for (p, a_col) in a.iter().enumerate() {
        let b_row = [b0[p], b1[p], b2[p], b3[p]];
        acc.rank1_step(a_col, &b_row);
    }
    acc
}

#[inline]
fn commit_scalar_entry(slot: &mut f64, val: f64, alpha: f64, beta: f64, first_k: bool) {
    if first_k && beta == 0.0 {
        *slot = alpha * val;
    } else if first_k && beta != 1.0 {
        *slot = alpha.mul_add(val, beta * *slot);
    } else {
        *slot = alpha.mul_add(val, *slot);
    }
}

#[inline]
#[target_feature(enable = "neon")]
fn commit_vec2_neon(
    dst: &mut [f64; 2],
    acc: float64x2_t,
    alpha_v: float64x2_t,
    beta_v: float64x2_t,
    beta: f64,
    first_k: bool,
) {
    if first_k && beta == 0.0 {
        storeu_f64x2(dst, vmulq_f64(alpha_v, acc));
    } else if first_k && beta != 1.0 {
        let old = loadu_f64x2(dst);
        storeu_f64x2(dst, vfmaq_f64(vmulq_f64(beta_v, old), alpha_v, acc));
    } else {
        let old = loadu_f64x2(dst);
        storeu_f64x2(dst, vfmaq_f64(old, alpha_v, acc));
    }
}

/// Commit a rectangular `(mr_tile x nr_tile)` (`<= 8 x 4`) NEON accumulator tile into `c`,
/// vectorizing both full `8 x 4` column-major and row-major outputs.
#[inline]
#[target_feature(enable = "neon")]
#[allow(
    clippy::too_many_arguments,
    reason = "Internal microkernel epilogue avoids extra struct packing in hot inner loops."
)]
fn commit_tile_rect_8x4(
    c: &mut MatMut<'_, f64>,
    i_base: usize,
    j_base: usize,
    mr_tile: usize,
    nr_tile: usize,
    acc: Acc8x4,
    alpha: f64,
    beta: f64,
    first_k: bool,
) {
    if mr_tile == MR && nr_tile == NR {
        let alpha_v = vdupq_n_f64(alpha);
        let beta_v = vdupq_n_f64(beta);
        if let Some(cols) = c.col_slices_4_mut(i_base, j_base, MR) {
            for (col_s, vecs) in cols
                .into_iter()
                .zip([acc.c0, acc.c1, acc.c2, acc.c3].iter())
            {
                let (chunks, _) = col_s.as_chunks_mut::<2>();
                commit_vec2_neon(&mut chunks[0], vecs[0], alpha_v, beta_v, beta, first_k);
                commit_vec2_neon(&mut chunks[1], vecs[1], alpha_v, beta_v, beta, first_k);
                commit_vec2_neon(&mut chunks[2], vecs[2], alpha_v, beta_v, beta, first_k);
                commit_vec2_neon(&mut chunks[3], vecs[3], alpha_v, beta_v, beta, first_k);
            }
            return;
        }
        if let Some(rows) = c.row_slices_8_mut(i_base, j_base, NR) {
            let [r0, r1, r2, r3, r4, r5, r6, r7] = rows;
            let row_pairs = [(r0, r1), (r2, r3), (r4, r5), (r6, r7)];
            for (blk, (ra, rb)) in row_pairs.into_iter().enumerate() {
                let ra_01 = vtrn1q_f64(acc.c0[blk], acc.c1[blk]);
                let rb_01 = vtrn2q_f64(acc.c0[blk], acc.c1[blk]);
                let ra_23 = vtrn1q_f64(acc.c2[blk], acc.c3[blk]);
                let rb_23 = vtrn2q_f64(acc.c2[blk], acc.c3[blk]);
                let (ca, _) = ra.as_chunks_mut::<2>();
                let (cb, _) = rb.as_chunks_mut::<2>();
                commit_vec2_neon(&mut ca[0], ra_01, alpha_v, beta_v, beta, first_k);
                commit_vec2_neon(&mut ca[1], ra_23, alpha_v, beta_v, beta, first_k);
                commit_vec2_neon(&mut cb[0], rb_01, alpha_v, beta_v, beta, first_k);
                commit_vec2_neon(&mut cb[1], rb_23, alpha_v, beta_v, beta, first_k);
            }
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

#[inline]
#[target_feature(enable = "neon")]
#[allow(
    clippy::too_many_arguments,
    reason = "Register-resident NEON sub-column epilogue keeps vector constants unboxed."
)]
fn commit_col_range_neon(
    col_s: &mut [f64],
    vecs: &[float64x2_t; 4],
    r0: usize,
    r1: usize,
    alpha_v: float64x2_t,
    beta_v: float64x2_t,
    alpha: f64,
    beta: f64,
    first_k: bool,
) {
    let mut i = r0;
    let mut off = 0_usize;
    if (i & 1) != 0 {
        let v = vgetq_lane_f64::<1>(vecs[i / 2]);
        commit_scalar_entry(&mut col_s[0], v, alpha, beta, first_k);
        i += 1;
        off += 1;
    }
    while i + 2 <= r1 {
        let (pair, _) = col_s[off..off + 2].as_chunks_mut::<2>();
        commit_vec2_neon(&mut pair[0], vecs[i / 2], alpha_v, beta_v, beta, first_k);
        i += 2;
        off += 2;
    }
    if i < r1 {
        let v = vgetq_lane_f64::<0>(vecs[i / 2]);
        commit_scalar_entry(&mut col_s[off], v, alpha, beta, first_k);
    }
}

/// Commit strictly lower-triangular (`global_i >= global_j`) entries of an `(mr_tile x nr_tile)`
/// NEON accumulator tile, forwarding interior tiles directly to [`commit_tile_rect_8x4`].
#[inline]
#[target_feature(enable = "neon")]
#[allow(
    clippy::too_many_arguments,
    reason = "Internal lower-triangle microkernel epilogue keeps parameters in registers."
)]
fn commit_tile_lower_8x4(
    c: &mut MatMut<'_, f64>,
    i_base: usize,
    j_base: usize,
    row_off: usize,
    col_off: usize,
    mr_tile: usize,
    nr_tile: usize,
    acc: Acc8x4,
    alpha: f64,
    beta: f64,
    first_k: bool,
) {
    let gi0 = row_off + i_base;
    let gj0 = col_off + j_base;
    if nr_tile > 0 && tile_is_full_rect::<TRI_LOWER>(gi0, gj0, mr_tile, nr_tile) {
        commit_tile_rect_8x4(
            c, i_base, j_base, mr_tile, nr_tile, acc, alpha, beta, first_k,
        );
        return;
    }
    if c.is_col_major() && (c.row_stride() == 1 || mr_tile == 1) {
        let alpha_v = vdupq_n_f64(alpha);
        let beta_v = vdupq_n_f64(beta);
        let all_vecs = [acc.c0, acc.c1, acc.c2, acc.c3];
        let mut all_ok = true;
        for (dj, vecs) in all_vecs.iter().enumerate().take(nr_tile) {
            let r0 = (gj0 + dj).saturating_sub(gi0);
            if r0 >= mr_tile {
                continue;
            }
            if let Some(col_s) = c.col_slice_mut(i_base + r0, j_base + dj, mr_tile - r0) {
                commit_col_range_neon(
                    col_s, vecs, r0, mr_tile, alpha_v, beta_v, alpha, beta, first_k,
                );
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
        let start = (gj0 + dj).saturating_sub(gi0);
        for (di, &val) in col_vals.iter().enumerate().take(mr_tile).skip(start) {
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

/// Commit strictly upper-triangular (`global_i <= global_j`) entries of an `(mr_tile x nr_tile)`
/// NEON accumulator tile, forwarding interior tiles directly to [`commit_tile_rect_8x4`].
#[inline]
#[target_feature(enable = "neon")]
#[allow(
    clippy::too_many_arguments,
    reason = "Internal upper-triangle microkernel epilogue keeps parameters in registers."
)]
fn commit_tile_upper_8x4(
    c: &mut MatMut<'_, f64>,
    i_base: usize,
    j_base: usize,
    row_off: usize,
    col_off: usize,
    mr_tile: usize,
    nr_tile: usize,
    acc: Acc8x4,
    alpha: f64,
    beta: f64,
    first_k: bool,
) {
    let gi0 = row_off + i_base;
    let gj0 = col_off + j_base;
    if nr_tile > 0 && tile_is_full_rect::<TRI_UPPER>(gi0, gj0, mr_tile, nr_tile) {
        commit_tile_rect_8x4(
            c, i_base, j_base, mr_tile, nr_tile, acc, alpha, beta, first_k,
        );
        return;
    }
    if c.is_col_major() && (c.row_stride() == 1 || mr_tile == 1) {
        let alpha_v = vdupq_n_f64(alpha);
        let beta_v = vdupq_n_f64(beta);
        let all_vecs = [acc.c0, acc.c1, acc.c2, acc.c3];
        let mut all_ok = true;
        for (dj, vecs) in all_vecs.iter().enumerate().take(nr_tile) {
            let gj = gj0 + dj;
            if gj < gi0 {
                continue;
            }
            let r1 = (gj - gi0 + 1).min(mr_tile);
            if let Some(col_s) = c.col_slice_mut(i_base, j_base + dj, r1) {
                commit_col_range_neon(col_s, vecs, 0, r1, alpha_v, beta_v, alpha, beta, first_k);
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
        let gj = gj0 + dj;
        if gj < gi0 {
            continue;
        }
        let active_rows = (gj - gi0 + 1).min(mr_tile);
        for (di, &val) in col_vals.iter().enumerate().take(active_rows) {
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

#[inline]
#[target_feature(enable = "neon")]
#[allow(
    clippy::too_many_arguments,
    reason = "Internal microkernel epilogue dispatches across rectangular and triangular modes."
)]
fn commit_tile_mode_8x4<const MODE: u8>(
    c: &mut MatMut<'_, f64>,
    i_base: usize,
    j_base: usize,
    row_off: usize,
    col_off: usize,
    mr_tile: usize,
    nr_tile: usize,
    acc: Acc8x4,
    alpha: f64,
    beta: f64,
    first_k: bool,
) {
    match MODE {
        TRI_LOWER => commit_tile_lower_8x4(
            c, i_base, j_base, row_off, col_off, mr_tile, nr_tile, acc, alpha, beta, first_k,
        ),
        TRI_UPPER => commit_tile_upper_8x4(
            c, i_base, j_base, row_off, col_off, mr_tile, nr_tile, acc, alpha, beta, first_k,
        ),
        _ => commit_tile_rect_8x4(
            c, i_base, j_base, mr_tile, nr_tile, acc, alpha, beta, first_k,
        ),
    }
}

/// Small-matrix stack-micro-tiled NEON GEMM / GEMMT kernel bypassing `Workspace` allocation while
/// maintaining `0`-ULP equivalence with [`gemm_slab_packed_neon`].
#[target_feature(enable = "neon")]
fn gemm_slab_small_neon<const MODE: u8>(
    beta: f64,
    mut c_slab: MatMut<'_, f64>,
    alpha: f64,
    a: MatRef<'_, f64>,
    b: MatRef<'_, f64>,
    row_off: usize,
    col_off: usize,
) {
    let (m, n, k) = (c_slab.nrows(), c_slab.ncols(), a.ncols());
    if m == 0 || n == 0 {
        return;
    }
    if k == 0 || alpha == 0.0 {
        scale_or_zero_mode::<MODE>(c_slab, row_off, col_off, beta);
        return;
    }

    let mut a_micro = [0.0_f64; MR * MICRO_KC];
    let mut b_micro = [0.0_f64; NR * MICRO_KC];
    let jr_start = if MODE == TRI_UPPER {
        (row_off.saturating_sub(col_off) / NR) * NR
    } else {
        0
    };

    let mut p0 = 0_usize;
    while p0 < k {
        let kc = (k - p0).min(KC);
        let first_k = p0 == 0;
        let mut jr = jr_start;
        while jr < n {
            if MODE == TRI_LOWER && row_off + m <= col_off + jr {
                break;
            }
            let nr_tile = (n - jr).min(NR);
            let (ir_start, ir_end) = tri_ir_bounds::<MODE, MR>(row_off, m, col_off + jr, nr_tile);
            if kc <= MICRO_KC && ir_start < ir_end {
                pack_b_micro::<NR>(b, p0, kc, col_off + jr, nr_tile, &mut b_micro[..NR * kc]);
            }
            let mut ir = ir_start;
            while ir < ir_end {
                let mr_tile = (m - ir).min(MR);
                let mut tile_acc = Acc8x4::zero();
                let mut sub_p = 0_usize;
                while sub_p < kc {
                    let sub_kc = (kc - sub_p).min(MICRO_KC);
                    pack_a_micro::<MR>(
                        a,
                        row_off + ir,
                        mr_tile,
                        p0 + sub_p,
                        sub_kc,
                        &mut a_micro[..MR * sub_kc],
                    );
                    if kc > MICRO_KC {
                        pack_b_micro::<NR>(
                            b,
                            p0 + sub_p,
                            sub_kc,
                            col_off + jr,
                            nr_tile,
                            &mut b_micro[..NR * sub_kc],
                        );
                    }
                    tile_acc = accumulate_8x4_packed(
                        tile_acc,
                        &a_micro[..MR * sub_kc],
                        &b_micro[..NR * sub_kc],
                    );
                    sub_p += sub_kc;
                }
                commit_tile_mode_8x4::<MODE>(
                    &mut c_slab,
                    ir,
                    jr,
                    row_off,
                    col_off,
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

#[inline]
fn effective_panel_caps_neon(
    m: usize,
    n: usize,
    max_kc: usize,
    scratch_len: usize,
    direct_right: bool,
) -> (usize, usize) {
    let (mc_cap, nc_cap) = cache_blocking();
    let mc = m.min(mc_cap);
    if direct_right {
        return (mc, n.min(nc_cap));
    }
    let pa = packed_a_elems(mc, max_kc);
    let rem = scratch_len.saturating_sub(pa);
    let max_nc_by_buf = ((rem / max_kc.max(1)) / NR) * NR;
    let nc = n.min(nc_cap).min(max_nc_by_buf.max(NR));
    (mc, nc)
}

/// Full BLIS cache-blocked (`NC -> KC -> MC -> NR -> MR`) NEON GEMM / GEMMT over a single output slab.
#[target_feature(enable = "neon")]
#[allow(
    clippy::too_many_arguments,
    reason = "Internal BLIS slab driver keeps hot parameters in registers with zero allocation."
)]
fn gemm_slab_packed_neon<const MODE: u8>(
    beta: f64,
    mut c_slab: MatMut<'_, f64>,
    alpha: f64,
    a: MatRef<'_, f64>,
    b: MatRef<'_, f64>,
    row_off: usize,
    col_off: usize,
    scratch: &mut [f64],
    right: Option<DirectRight<'_>>,
) {
    let (m, n, k) = (c_slab.nrows(), c_slab.ncols(), a.ncols());
    if m == 0 || n == 0 {
        return;
    }
    if k == 0 || alpha == 0.0 {
        scale_or_zero_mode::<MODE>(c_slab, row_off, col_off, beta);
        return;
    }

    let max_kc = k.min(KC);
    let (max_mc, max_nc) = effective_panel_caps_neon(m, n, max_kc, scratch.len(), right.is_some());
    let pa_cap = packed_a_elems(max_mc, max_kc);
    let pb_cap = if right.is_none() {
        packed_b_elems(max_nc, max_kc)
    } else {
        0
    };
    let (pack_a, rest) = scratch.split_at_mut(pa_cap);
    let pack_b = &mut rest[..pb_cap];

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
            if right.is_none() {
                pack_b_panel(b, p0, kc, gj_jc_min, nc, pack_b);
            }

            let mut i0 = 0_usize;
            while i0 < m {
                let mc = (m - i0).min(max_mc);
                let gi_ic_min = row_off + i0;
                if MODE == TRI_LOWER && gi_ic_min + mc <= gj_jc_min {
                    i0 += mc;
                    continue;
                }
                if MODE == TRI_UPPER && gi_ic_min >= gj_jc_min + nc {
                    break;
                }
                let pa_used = packed_a_elems(mc, kc);
                let pack_a_mc = &mut pack_a[..pa_used];
                pack_a_panel(a, gi_ic_min, mc, p0, kc, pack_a_mc);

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
                    let cols = right.map(|dr| dr.columns(gj_jr_min, nr_tile, p0, kc));
                    for ir in (ir_start..ir_end).step_by(MR) {
                        let mr_tile = (mc - ir).min(MR);
                        let pa = &pack_a_mc[ir * kc..ir * kc + a_step];
                        let acc = if let Some(columns) = cols {
                            accumulate_8x4_direct_b(pa, columns)
                        } else {
                            let pb = &pack_b[jr * kc..jr * kc + b_step];
                            accumulate_8x4_packed(Acc8x4::zero(), pa, pb)
                        };
                        commit_tile_mode_8x4::<MODE>(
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
                }
                i0 += mc;
            }
            p0 += kc;
        }
        j0 += nc;
    }
}

/// Dispatch entry for `gemm_dispatch_with_frame` on `aarch64` NEON.
pub(crate) fn gemm_neon_with_frame(
    beta: f64,
    c: MatMut<'_, f64>,
    alpha: f64,
    a: MatRef<'_, f64>,
    b: MatRef<'_, f64>,
    par: Par,
    mut frame: WorkspaceFrame<'_>,
) -> Result<()> {
    gemm_neon(beta, c, alpha, a, b, par, &mut frame)
}

/// Dispatch entry for `gemm_dispatch` on `aarch64` NEON.
pub(crate) fn gemm_neon(
    beta: f64,
    c: MatMut<'_, f64>,
    alpha: f64,
    a: MatRef<'_, f64>,
    b: MatRef<'_, f64>,
    par: Par,
    ws: &mut dyn crate::blas3::PackingScratch,
) -> Result<()> {
    debug_assert!(has_neon());
    let (orig_m, orig_n, k) = (c.nrows(), c.ncols(), a.ncols());
    if orig_m == 0 || orig_n == 0 {
        return Ok(());
    }
    if k == 0 || alpha == 0.0 {
        scale_or_zero_mat(c, beta);
        return Ok(());
    }

    let orig_slab_budget = blis_single_slab_scratch_elems(orig_m, orig_n, k);
    let (mut c, a, b) = if !c.is_col_major() && c.is_row_major() {
        (c.transpose_mut(), b.transpose(), a.transpose())
    } else {
        (c, a, b)
    };
    let (m, n) = (c.nrows(), c.ncols());

    if n == 1 && k <= KC && !a.is_row_major() && try_gemv_mat_neon(beta, &mut c, alpha, a, b) {
        return Ok(());
    }

    let use_small = is_small_gemm(orig_m, orig_n, k);
    let right = DirectRight::select_col_major(&c, m, b);
    let mc_cap = cache_blocking().0;
    let scratch_len = |width: usize| {
        if use_small {
            0
        } else if right.is_some() {
            packed_a_elems(m.min(mc_cap), k.min(KC)).min(orig_slab_budget)
        } else {
            blis_single_slab_scratch_elems(m, width, k).min(orig_slab_budget)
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
        let num_slabs = resolve_blis_par_slabs(orig_m, orig_n, k, false, par, split_dim);
        if num_slabs > 1 {
            let width = if split_cols {
                n.div_ceil(num_slabs).saturating_add(NR).min(n)
            } else {
                n
            };
            let per_slab = scratch_len(width);
            let frame = ws.packing_frame(per_slab * num_slabs)?;
            return run_blis_par_slabs::<TRI_NONE>(
                c,
                par,
                num_slabs,
                per_slab,
                frame,
                |c_part, r_off, c_off, s| {
                    if use_small {
                        // SAFETY: `has_neon()` verified NEON support at entry.
                        unsafe {
                            gemm_slab_small_neon::<TRI_NONE>(
                                beta, c_part, alpha, a, b, r_off, c_off,
                            );
                        }
                    } else {
                        // SAFETY: `has_neon()` verified NEON support at entry.
                        unsafe {
                            gemm_slab_packed_neon::<TRI_NONE>(
                                beta, c_part, alpha, a, b, r_off, c_off, s, right,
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
        // SAFETY: `has_neon()` verified NEON support at entry.
        unsafe {
            gemm_slab_small_neon::<TRI_NONE>(beta, c, alpha, a, b, 0, 0);
        }
        return Ok(());
    }

    let per_slab = scratch_len(n);
    let frame = ws.packing_frame(per_slab)?;
    let (scratch, _) = frame.try_alloc::<f64>(per_slab)?;
    // SAFETY: `has_neon()` verified NEON support at entry.
    unsafe {
        gemm_slab_packed_neon::<TRI_NONE>(beta, c, alpha, a, b, 0, 0, scratch, right);
    }
    Ok(())
}

fn gemmt_neon_mode<const MODE: u8>(
    beta: f64,
    c: MatMut<'_, f64>,
    alpha: f64,
    a: MatRef<'_, f64>,
    b: MatRef<'_, f64>,
    par: Par,
    mut frame: WorkspaceFrame<'_>,
) -> Result<()> {
    let (n, k) = (c.nrows(), a.ncols());
    let orig_slab_budget = blis_single_slab_scratch_elems(n, n, k);
    let use_small = is_small_symmetric(n, k);
    let right = DirectRight::select_col_major(&c, n, b);
    let mc_cap = cache_blocking().0;
    let scratch_len = |width: usize| {
        if use_small {
            0
        } else if right.is_some() {
            packed_a_elems(n.min(mc_cap), k.min(KC)).min(orig_slab_budget)
        } else {
            blis_single_slab_scratch_elems(n, width, k).min(orig_slab_budget)
        }
    };

    #[cfg(feature = "rayon")]
    {
        let split_cols = c.is_col_major();
        let split_dim = if split_cols || c.is_row_major() { n } else { 0 };
        let num_slabs = resolve_lower_slabs(n, k, par, split_dim);
        if num_slabs > 1 {
            let width = if split_cols {
                max_par_slab_len::<MODE>(n, num_slabs, true)
            } else {
                n
            };
            let per_slab = scratch_len(width);
            return run_blis_par_slabs::<MODE>(
                c,
                par,
                num_slabs,
                per_slab,
                frame,
                |c_part, r_off, c_off, s| {
                    if use_small {
                        // SAFETY: `has_neon()` verified NEON support at entry.
                        unsafe {
                            gemm_slab_small_neon::<MODE>(beta, c_part, alpha, a, b, r_off, c_off);
                        }
                    } else {
                        // SAFETY: `has_neon()` verified NEON support at entry.
                        unsafe {
                            gemm_slab_packed_neon::<MODE>(
                                beta, c_part, alpha, a, b, r_off, c_off, s, right,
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
        // SAFETY: `has_neon()` verified NEON support at entry.
        unsafe {
            gemm_slab_small_neon::<MODE>(beta, c, alpha, a, b, 0, 0);
        }
        return Ok(());
    }

    let per_slab = scratch_len(n);
    let (scratch, _) = frame.reborrow().try_alloc::<f64>(per_slab)?;
    // SAFETY: `has_neon()` verified NEON support at entry.
    unsafe {
        gemm_slab_packed_neon::<MODE>(beta, c, alpha, a, b, 0, 0, scratch, right);
    }
    Ok(())
}

/// Dispatch entry for native BLIS triangular `gemmt` on `aarch64` NEON.
pub(crate) fn gemmt_neon_with_frame<const LOWER: bool>(
    beta: f64,
    c: MatMut<'_, f64>,
    alpha: f64,
    a: MatRef<'_, f64>,
    b: MatRef<'_, f64>,
    par: Par,
    frame: WorkspaceFrame<'_>,
) -> Result<()> {
    debug_assert!(has_neon());
    let (n, k) = (c.nrows(), a.ncols());
    if n == 0 {
        return Ok(());
    }
    if k == 0 || alpha == 0.0 {
        if LOWER {
            scale_or_zero_mode::<TRI_LOWER>(c, 0, 0, beta);
        } else {
            scale_or_zero_mode::<TRI_UPPER>(c, 0, 0, beta);
        }
        return Ok(());
    }
    let (c, a, b, lower) = if !c.is_col_major() && c.is_row_major() {
        (c.transpose_mut(), b.transpose(), a.transpose(), !LOWER)
    } else {
        (c, a, b, LOWER)
    };
    if lower {
        gemmt_neon_mode::<TRI_LOWER>(beta, c, alpha, a, b, par, frame)
    } else {
        gemmt_neon_mode::<TRI_UPPER>(beta, c, alpha, a, b, par, frame)
    }
}

/// Small-matrix lower-triangle NEON kernel for `syrk` and `gram_xtwx` bypassing `Workspace`.
#[target_feature(enable = "neon")]
fn symmetric_lower_small_neon(
    beta: f64,
    mut c_slab: MatMut<'_, f64>,
    alpha: f64,
    k: usize,
    pack_a_fn: impl Fn(usize, usize, usize, usize, &mut [f64]),
    pack_b_fn: impl Fn(usize, usize, usize, usize, &mut [f64]),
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
                    let mut tile_acc = Acc8x4::zero();
                    let mut sub_p = 0_usize;
                    while sub_p < kc {
                        let sub_kc = (kc - sub_p).min(MICRO_KC);
                        pack_a_fn(ir, mr_tile, p0 + sub_p, sub_kc, &mut a_micro[..MR * sub_kc]);
                        pack_b_fn(jr, nr_tile, p0 + sub_p, sub_kc, &mut b_micro[..NR * sub_kc]);
                        tile_acc = accumulate_8x4_packed(
                            tile_acc,
                            &a_micro[..MR * sub_kc],
                            &b_micro[..NR * sub_kc],
                        );
                        sub_p += sub_kc;
                    }
                    commit_tile_lower_8x4(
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

/// Full BLIS cache-blocked lower-triangle (`global_i >= global_j`) NEON kernel (~2x fewer FLOPs).
#[target_feature(enable = "neon")]
#[allow(
    clippy::too_many_arguments,
    reason = "Internal lower-triangle BLIS slab kernel keeps hot parameters in registers."
)]
fn symmetric_lower_slab_packed_neon(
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
    let (m, n) = (c_slab.nrows(), c_slab.ncols());
    if m == 0 || n == 0 || k == 0 {
        return;
    }

    let (mc_cap, nc_cap) = cache_blocking();
    let max_mc = if shared.is_some() { 0 } else { m.min(mc_cap) };
    let max_nc = n.min(nc_cap);
    let max_kc = k.min(KC);
    let pa_cap = packed_a_elems(max_mc, max_kc);
    let pb_cap = packed_b_elems(max_nc, max_kc);
    let (pack_a, rest) = scratch.split_at_mut(pa_cap);
    let pack_b = &mut rest[..pb_cap];

    let mut j0 = 0_usize;
    while j0 < n {
        let nc = (n - j0).min(nc_cap);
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
                let mc = (m - i0).min(mc_cap);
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
                            let acc = accumulate_8x4_packed(Acc8x4::zero(), pa, pb);
                            commit_tile_lower_8x4(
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

fn syrk_neon_impl(
    beta: f64,
    mut c: MatMut<'_, f64>,
    alpha: f64,
    a: MatRef<'_, f64>,
    mirror_upper: bool,
    par: Par,
    ws: &mut dyn crate::blas3::PackingScratch,
) -> Result<()> {
    debug_assert!(has_neon());
    let (n, k) = (c.nrows(), a.ncols());
    if n == 0 {
        return Ok(());
    }
    if k == 0 || alpha == 0.0 {
        scale_or_zero_symmetric(c, beta, mirror_upper);
        return Ok(());
    }

    let a_t = a.transpose();
    if is_small_symmetric(n, k) {
        // SAFETY: `has_neon()` verified NEON support at entry.
        unsafe {
            symmetric_lower_small_neon(
                beta,
                c.reborrow_mut(),
                alpha,
                k,
                |r0, mr, p0, kc, dst| pack_a_micro::<MR>(a, r0, mr, p0, kc, dst),
                |c0, nr, p0, kc, dst| pack_b_micro::<NR>(a_t, p0, kc, c0, nr, dst),
            );
        }
        if mirror_upper {
            mirror_lower_to_upper(&mut c);
        }
        return Ok(());
    }

    let min_depth = if cfg!(miri) { 17 } else { 96 };
    let c = if mirror_upper
        && beta == 0.0
        && n >= mc()
        && k >= min_depth
        && c.try_as_row_major_slice_mut().is_some()
    {
        c.transpose_mut()
    } else {
        c
    };
    run_syrk_packed(
        c,
        a,
        mirror_upper,
        beta == 0.0,
        par,
        ws,
        |c_part, r_off, c_off, scratch| {
            // SAFETY: `has_neon()` verified NEON support at entry.
            unsafe {
                symmetric_lower_slab_packed_neon(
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

/// Dispatch entry for `syrk_dispatch` on `aarch64` NEON (bitwise symmetric output).
#[inline]
pub(crate) fn syrk_neon(
    beta: f64,
    c: MatMut<'_, f64>,
    alpha: f64,
    a: MatRef<'_, f64>,
    par: Par,
    ws: &mut dyn crate::blas3::PackingScratch,
) -> Result<()> {
    syrk_neon_impl(beta, c, alpha, a, true, par, ws)
}

/// Dispatch entry for `syrk_lower_dispatch` on `aarch64` NEON (strict upper triangle untouched).
#[inline]
pub(crate) fn syrk_lower_neon(
    beta: f64,
    c: MatMut<'_, f64>,
    alpha: f64,
    a: MatRef<'_, f64>,
    par: Par,
    ws: &mut dyn crate::blas3::PackingScratch,
) -> Result<()> {
    syrk_neon_impl(beta, c, alpha, a, false, par, ws)
}

/// Dispatch entry for `syr2k_lower_dispatch` on `aarch64` NEON (strict upper triangle untouched).
pub(crate) fn syr2k_lower_neon(
    beta: f64,
    c: MatMut<'_, f64>,
    alpha: f64,
    a: MatRef<'_, f64>,
    b: MatRef<'_, f64>,
    par: Par,
    ws: &mut Workspace,
) -> Result<()> {
    debug_assert!(has_neon());
    let (n, k) = (c.nrows(), a.ncols());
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
        // SAFETY: `has_neon()` verified NEON support at entry.
        unsafe {
            symmetric_lower_slab_packed_neon(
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
        // SAFETY: `has_neon()` verified NEON support at entry.
        unsafe {
            symmetric_lower_slab_packed_neon(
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

/// Dispatch entry for `gram_xtwx_dispatch` on `aarch64` NEON (fused weighted packing, bitwise symmetric).
pub(crate) fn gram_xtwx_neon(
    mut out: MatMut<'_, f64>,
    x: MatRef<'_, f64>,
    weights: &[f64],
    par: Par,
    ws: &mut Workspace,
) -> Result<()> {
    debug_assert!(has_neon());
    let (p, n) = (out.nrows(), x.nrows());
    if p == 0 {
        return Ok(());
    }
    if n == 0 {
        out.fill(0.0);
        return Ok(());
    }

    let x_t = x.transpose();
    if p.saturating_mul(p).saturating_mul(n) <= SMALL_MNK_MAX {
        // SAFETY: `has_neon()` verified NEON support at entry.
        unsafe {
            symmetric_lower_small_neon(
                0.0,
                out.reborrow_mut(),
                1.0,
                n,
                |r0, mr, t0, kc, dst| pack_a_micro::<MR>(x_t, r0, mr, t0, kc, dst),
                |c0, nr, t0, kc, dst| pack_b_weighted_micro::<NR>(x, weights, t0, kc, c0, nr, dst),
            );
        }
        mirror_lower_to_upper(&mut out);
        return Ok(());
    }

    run_symmetric_lower_packed(out, n, true, par, ws, |o_part, r_off, c_off, scratch| {
        // SAFETY: `has_neon()` verified NEON support at entry.
        unsafe {
            symmetric_lower_slab_packed_neon(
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

#[inline]
#[target_feature(enable = "neon")]
fn loadu_f64x2_bits(s: &[f64; 2]) -> uint64x2_t {
    // SAFETY: `s` is a live `[f64; 2]` (16B provenance); unaligned integer load; `neon` active.
    unsafe { vld1q_u64(s.as_ptr().cast::<u64>()) }
}

#[inline]
#[target_feature(enable = "neon")]
fn storeu_f64x2_bits(d: &mut [f64; 2], v: uint64x2_t) {
    // SAFETY: `d` is an exclusive `[f64; 2]` (16B provenance); unaligned integer store; `neon` active.
    unsafe { vst1q_u64(d.as_mut_ptr().cast::<u64>(), v) }
}

#[inline]
#[target_feature(enable = "neon")]
fn copy_row_bits_neon<const B: usize>(src: &[f64], dst: &mut [f64], b_len: usize) {
    let mut off = 0_usize;
    if B >= 8 && (b_len & 8) != 0 {
        for (s, d) in src[off..off + 8]
            .as_chunks::<2>()
            .0
            .iter()
            .zip(dst[off..off + 8].as_chunks_mut::<2>().0)
        {
            storeu_f64x2_bits(d, loadu_f64x2_bits(s));
        }
        off += 8;
    }
    if B >= 4 && (b_len & 4) != 0 {
        for (s, d) in src[off..off + 4]
            .as_chunks::<2>()
            .0
            .iter()
            .zip(dst[off..off + 4].as_chunks_mut::<2>().0)
        {
            storeu_f64x2_bits(d, loadu_f64x2_bits(s));
        }
        off += 4;
    }
    if (b_len & 2) != 0 {
        storeu_f64x2_bits(
            &mut dst[off..off + 2].as_chunks_mut::<2>().0[0],
            loadu_f64x2_bits(&src[off..off + 2].as_chunks::<2>().0[0]),
        );
        off += 2;
    }
    if (b_len & 1) != 0 {
        dst[off..off + 1].copy_from_slice(&src[off..off + 1]);
    }
}

#[target_feature(enable = "neon")]
fn pack_stb_neon_impl<const B: usize>(
    src: &[f64],
    nrows: usize,
    row_stride: usize,
    c0: usize,
    b_len: usize,
    pad_bits: u64,
    dst_tile: &mut [f64],
) {
    let (dst_rows, _) = dst_tile[..nrows * B].as_chunks_mut::<B>();
    if b_len == B {
        let (quads, rem) = dst_rows.as_chunks_mut::<4>();
        for (g, q) in quads.iter_mut().enumerate() {
            let base = g * 4 * row_stride + c0;
            for (k, d_row) in q.iter_mut().enumerate() {
                for (s, d) in src[base + k * row_stride..base + k * row_stride + B]
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .zip(d_row.as_chunks_mut::<2>().0)
                {
                    storeu_f64x2_bits(d, loadu_f64x2_bits(s));
                }
            }
        }
        let r0 = quads.len() * 4;
        for (k, d_row) in rem.iter_mut().enumerate() {
            let base = (r0 + k) * row_stride + c0;
            for (s, d) in src[base..base + B]
                .as_chunks::<2>()
                .0
                .iter()
                .zip(d_row.as_chunks_mut::<2>().0)
            {
                storeu_f64x2_bits(d, loadu_f64x2_bits(s));
            }
        }
        return;
    }
    let pv = vdupq_n_u64(pad_bits);
    for (r, d_row) in dst_rows.iter_mut().enumerate() {
        for d in d_row.as_chunks_mut::<2>().0 {
            storeu_f64x2_bits(d, pv);
        }
        let base = r * row_stride + c0;
        copy_row_bits_neon::<B>(&src[base..base + b_len], &mut d_row[..b_len], b_len);
    }
}

#[target_feature(enable = "neon")]
fn unpack_stb_neon_impl<const B: usize>(
    src_tile: &[f64],
    nrows: usize,
    dst: &mut [f64],
    row_stride: usize,
    c0: usize,
    b_len: usize,
) {
    let (src_rows, _) = src_tile[..nrows * B].as_chunks::<B>();
    if b_len == B {
        let (quads, rem) = src_rows.as_chunks::<4>();
        for (g, q) in quads.iter().enumerate() {
            let base = g * 4 * row_stride + c0;
            for (k, s_row) in q.iter().enumerate() {
                for (s, d) in s_row.as_chunks::<2>().0.iter().zip(
                    dst[base + k * row_stride..base + k * row_stride + B]
                        .as_chunks_mut::<2>()
                        .0,
                ) {
                    storeu_f64x2_bits(d, loadu_f64x2_bits(s));
                }
            }
        }
        let r0 = quads.len() * 4;
        for (k, s_row) in rem.iter().enumerate() {
            let base = (r0 + k) * row_stride + c0;
            for (s, d) in s_row
                .as_chunks::<2>()
                .0
                .iter()
                .zip(dst[base..base + B].as_chunks_mut::<2>().0)
            {
                storeu_f64x2_bits(d, loadu_f64x2_bits(s));
            }
        }
        return;
    }
    for (r, s_row) in src_rows.iter().enumerate() {
        let base = r * row_stride + c0;
        copy_row_bits_neon::<B>(&s_row[..b_len], &mut dst[base..base + b_len], b_len);
    }
}

#[inline]
pub(crate) fn try_pack_row_major_to_stb_neon<const B: usize>(
    src: &[f64],
    nrows: usize,
    row_stride: usize,
    c0: usize,
    b_len: usize,
    pad_bits: u64,
    dst_tile: &mut [f64],
) -> bool {
    if !has_neon() {
        return false;
    }
    // SAFETY: `has_neon()` verified NEON; caller validated `B in {4, 8, 16}` and slice spans.
    unsafe { pack_stb_neon_impl::<B>(src, nrows, row_stride, c0, b_len, pad_bits, dst_tile) };
    true
}

#[inline]
pub(crate) fn try_unpack_stb_to_row_major_neon<const B: usize>(
    src_tile: &[f64],
    nrows: usize,
    dst: &mut [f64],
    row_stride: usize,
    c0: usize,
    b_len: usize,
) -> bool {
    if !has_neon() {
        return false;
    }
    // SAFETY: `has_neon()` verified NEON; caller validated `B in {4, 8, 16}` and slice spans.
    unsafe { unpack_stb_neon_impl::<B>(src_tile, nrows, dst, row_stride, c0, b_len) };
    true
}

#[cfg(test)]
mod tests {
    use linearspan_core::{Mat, MatRef, Par, Workspace};

    use super::{
        gemm_neon, gram_xtwx_neon, has_neon, syr2k_lower_neon, syrk_lower_neon, syrk_neon,
    };
    use crate::blas3::{
        gemm_scalar_into, gram_xtwx_scalar_into, syr2k_lower_scalar_into, syrk_lower_scalar_into,
        syrk_scalar_into,
    };

    fn assert_close_mat(got: MatRef<'_, f64>, want: MatRef<'_, f64>, k: usize, ctx: &str) {
        let tol = ((k.max(1) as f64) * f64::EPSILON) * 8.0;
        for j in 0..got.ncols() {
            for i in 0..got.nrows() {
                let (g, r) = (got[(i, j)], want[(i, j)]);
                if r.is_nan() {
                    assert!(g.is_nan(), "{ctx} ({i},{j}) expected NaN, got {g}");
                } else {
                    let diff = (g - r).abs();
                    assert!(
                        diff <= tol * r.abs().max(1.0) || g.to_bits() == r.to_bits(),
                        "{ctx} ({i},{j}): got={g:e} want={r:e} diff={diff:e}"
                    );
                }
            }
        }
    }

    #[test]
    fn neon_blas3_gemm_syrk_and_gram_match_scalar_oracle_and_determinism() {
        if !has_neon() {
            return;
        }
        let mut ws = Workspace::new();
        let shapes: &[(usize, usize, usize)] = if cfg!(miri) {
            &[(9, 17, 1), (19, 17, 19), (21, 19, 17)]
        } else {
            &[(9, 17, 1), (15, 13, 11), (33, 65, 29), (73, 259, 67)]
        };

        for &(m, k, n) in shapes {
            let a = Mat::from_fn(m, k, |i, p| ((i * 7 + p * 11) % 37) as f64 * 0.125 - 2.0);
            let b = Mat::from_fn(k, n, |p, j| ((p * 13 + j * 5) % 41) as f64 * 0.125 - 2.5);
            let a_rm = a.to_row_major();
            let b_rm = b.to_row_major();
            for (av, bv) in [(a.as_ref(), b.as_ref()), (a_rm.as_ref(), b_rm.as_ref())] {
                let mut c_neon = Mat::from_fn(m, n, |i, j| (i + j) as f64 * 0.25);
                let mut c_ref = c_neon.clone();
                let mut c_par = c_neon.clone();
                let mut c_rm_neon = c_neon.to_row_major();
                gemm_neon(0.5, c_neon.as_mut(), -1.25, av, bv, Par::Seq, &mut ws).unwrap();
                gemm_neon(0.5, c_par.as_mut(), -1.25, av, bv, Par::Threads(4), &mut ws).unwrap();
                gemm_neon(0.5, c_rm_neon.as_mut(), -1.25, av, bv, Par::Seq, &mut ws).unwrap();
                gemm_scalar_into(0.5, c_ref.as_mut(), -1.25, av, bv, Par::Seq, &mut ws).unwrap();
                assert_close_mat(c_neon.as_ref(), c_ref.as_ref(), k, "gemm_neon");
                assert_close_mat(c_rm_neon.as_ref(), c_ref.as_ref(), k, "gemm_neon_rm");
                for j in 0..n {
                    for i in 0..m {
                        assert_eq!(c_neon[(i, j)].to_bits(), c_par[(i, j)].to_bits());
                    }
                }
            }
        }

        let (n, k) = if cfg!(miri) { (19, 17) } else { (67, 35) };
        let a = Mat::from_fn(n, k, |i, p| ((i * 5 + p * 9) % 29) as f64 * 0.125 - 1.75);
        let b = Mat::from_fn(n, k, |i, p| ((i * 3 + p * 7) % 31) as f64 * 0.125 - 1.5);
        let mut s_neon = Mat::<f64>::zeros(n, n);
        let mut s_ref = Mat::<f64>::zeros(n, n);
        syrk_neon(
            0.0,
            s_neon.as_mut(),
            1.0,
            a.as_ref(),
            Par::Threads(4),
            &mut ws,
        )
        .unwrap();
        syrk_scalar_into(0.0, s_ref.as_mut(), 1.0, a.as_ref(), Par::Seq, &mut ws).unwrap();
        assert_close_mat(s_neon.as_ref(), s_ref.as_ref(), k, "syrk_neon");
        for j in 0..n {
            for i in (j + 1)..n {
                assert_eq!(s_neon[(i, j)].to_bits(), s_neon[(j, i)].to_bits());
            }
        }

        // Strict-upper NaN isolation on syrk_lower and syr2k_lower.
        let poison = Mat::from_fn(n, n, |i, j| if i >= j { 1.0 } else { f64::NAN });
        let (mut l_neon, mut l_ref) = (poison.clone(), poison.clone());
        syrk_lower_neon(0.5, l_neon.as_mut(), -0.75, a.as_ref(), Par::Seq, &mut ws).unwrap();
        syrk_lower_scalar_into(0.5, l_ref.as_mut(), -0.75, a.as_ref(), Par::Seq, &mut ws).unwrap();
        assert_close_mat(l_neon.as_ref(), l_ref.as_ref(), k, "syrk_lower_neon");

        let (mut l2_neon, mut l2_ref) = (poison.clone(), poison);
        syr2k_lower_neon(
            0.5,
            l2_neon.as_mut(),
            0.25,
            a.as_ref(),
            b.as_ref(),
            Par::Seq,
            &mut ws,
        )
        .unwrap();
        syr2k_lower_scalar_into(
            0.5,
            l2_ref.as_mut(),
            0.25,
            a.as_ref(),
            b.as_ref(),
            Par::Seq,
            &mut ws,
        )
        .unwrap();
        assert_close_mat(l2_neon.as_ref(), l2_ref.as_ref(), k, "syr2k_lower_neon");

        let x = a.as_ref().transpose().to_owned_mat();
        let w: Vec<f64> = (0..k).map(|i| (i as f64) * 0.25 - 2.0).collect();
        let (mut g_neon, mut g_ref) = (Mat::zeros(n, n), Mat::zeros(n, n));
        gram_xtwx_neon(g_neon.as_mut(), x.as_ref(), &w, Par::Seq, &mut ws).unwrap();
        gram_xtwx_scalar_into(g_ref.as_mut(), x.as_ref(), &w, Par::Seq, &mut ws).unwrap();
        assert_close_mat(g_neon.as_ref(), g_ref.as_ref(), k, "gram_xtwx_neon");
        for j in 0..n {
            for i in (j + 1)..n {
                assert_eq!(g_neon[(i, j)].to_bits(), g_neon[(j, i)].to_bits());
            }
        }

        // Native BLIS lower & upper gemmt_neon_with_frame across col-major & row-major outputs,
        // strict opposite-triangle NaN isolation, beta == 0.0 dirty active NaN overwrite, and 1T == 4T.
        let sentinel = f64::from_bits(f64::NAN.to_bits() | 0x4e4f);
        for &(gn, gk) in &[(7_usize, 5_usize), (n, k), (25, 19)] {
            let ga = Mat::from_fn(gn, gk, |i, p| {
                ((i * 11 + p * 7 + 1) % 31) as f64 * 0.125 - 1.5
            });
            let gb = Mat::from_fn(gk, gn, |p, j| {
                ((p * 5 + j * 13 + 3) % 37) as f64 * 0.125 - 2.0
            });
            let mut full = Mat::from_fn(gn, gn, |i, j| (i + j * 2) as f64 * 0.25 - 1.0);
            let c0 = full.clone();
            gemm_scalar_into(
                -0.5,
                full.as_mut(),
                1.25,
                ga.as_ref(),
                gb.as_ref(),
                Par::Seq,
                &mut ws,
            )
            .unwrap();
            let bytes = crate::blas3::gemmt_workspace_bytes(gn, gk, Par::Threads(4)).unwrap();
            let mut fws = Workspace::with_capacity_bytes(bytes).unwrap();
            for row_out in [false, true] {
                let mut c_lo = if row_out {
                    c0.to_row_major()
                } else {
                    c0.clone()
                };
                let mut c_up = if row_out {
                    c0.to_row_major()
                } else {
                    c0.clone()
                };
                for j in 0..gn {
                    for i in 0..j {
                        c_lo[(i, j)] = sentinel;
                    }
                    for i in (j + 1)..gn {
                        c_up[(i, j)] = sentinel;
                    }
                }
                let mut c_lo_par = c_lo.clone();
                let mut c_up_par = c_up.clone();
                super::gemmt_neon_with_frame::<true>(
                    -0.5,
                    c_lo.as_mut(),
                    1.25,
                    ga.as_ref(),
                    gb.as_ref(),
                    Par::Seq,
                    fws.scope(),
                )
                .unwrap();
                super::gemmt_neon_with_frame::<true>(
                    -0.5,
                    c_lo_par.as_mut(),
                    1.25,
                    ga.as_ref(),
                    gb.as_ref(),
                    Par::Threads(4),
                    fws.scope(),
                )
                .unwrap();
                super::gemmt_neon_with_frame::<false>(
                    -0.5,
                    c_up.as_mut(),
                    1.25,
                    ga.as_ref(),
                    gb.as_ref(),
                    Par::Seq,
                    fws.scope(),
                )
                .unwrap();
                super::gemmt_neon_with_frame::<false>(
                    -0.5,
                    c_up_par.as_mut(),
                    1.25,
                    ga.as_ref(),
                    gb.as_ref(),
                    Par::Threads(4),
                    fws.scope(),
                )
                .unwrap();
                for j in 0..gn {
                    for i in 0..gn {
                        assert_eq!(c_lo[(i, j)].to_bits(), c_lo_par[(i, j)].to_bits());
                        assert_eq!(c_up[(i, j)].to_bits(), c_up_par[(i, j)].to_bits());
                        if i >= j {
                            assert!((c_lo[(i, j)] - full[(i, j)]).abs() <= 1e-12);
                        } else {
                            assert_eq!(c_lo[(i, j)].to_bits(), sentinel.to_bits());
                        }
                        if i <= j {
                            assert!((c_up[(i, j)] - full[(i, j)]).abs() <= 1e-12);
                        } else {
                            assert_eq!(c_up[(i, j)].to_bits(), sentinel.to_bits());
                        }
                    }
                }
            }
        }

        // Single-KC FMA chain depth parity (`1x1`, `13x1`, `1x13`, `13x19`) across col- and row-major `A`.
        let big = 2.0_f64.powi(60);
        for (m, n) in [(1, 1), (13, 1), (1, 13), (13, 19)] {
            for (cancel_at, expected) in [(super::KC / 4, 1.0_f64), (super::KC, 0.0)] {
                let k = cancel_at + 2;
                let a_cm = Mat::from_fn(m, k, |_, p| match p {
                    0 => big,
                    _ if p == cancel_at => -big,
                    _ if p == cancel_at + 1 => 1.0,
                    _ => 0.0,
                });
                let a_rm = a_cm.to_row_major();
                let b = Mat::from_fn(k, n, |_, _| 1.0);
                for a_view in [a_cm.as_ref(), a_rm.as_ref()] {
                    let mut c = Mat::from_fn(m, n, |_, _| f64::NAN);
                    gemm_neon(0.0, c.as_mut(), 1.0, a_view, b.as_ref(), Par::Seq, &mut ws).unwrap();
                    for x in c.as_ref().as_storage_slice() {
                        assert_eq!(x.to_bits(), expected.to_bits(), "{m}x{n}x{k}");
                    }
                }
            }
        }
    }
}
