//! Zero-allocation BLAS-3 capacitance multi-RHS solve kernels (`solve_capacitance_mat_into`)
//! for [`super::LowRankWoodbury`].
//!
//! Computes $X = D^{-1} Y - \alpha W (L_S^{-\top} L_S^{-1} (W^\top Y))$ in two cache-blocked
//! register-tiled passes with strictly `0` heap allocations on a pre-sized [`WorkspaceFrame`]:
//! 1. **Fused `rhs` validation + $T = W^\top Y$ (`try_wt_mul_rhs_checked`)**: scans each
//!    `WT_RHS_ROW_BLK` row panel of `rhs` in L1d for finiteness and magnitude `< 2^300` before
//!    touching `out`, packs `8`-column panels of `W` into a 64-byte aligned `8 KiB` workspace slice
//!    in L1d, and accumulates $T$ via standalone `with_fma` `8 x W` outer-product microkernels
//!    (`12` `%ymm` accumulators, zero horizontal reductions, zero cross-lane shuffles, zero stack
//!    spills).
//! 2. **Level-3 capacitance solve + fused $X = D^{-1} Y + W (-\alpha S^{-1} T)$**: solves
//!    $L_S L_S^\top Z = T$ via `trsm_llt_left_in_place` / panel-blocked `trsm` + `gemm`, scales
//!    $\hat{T} = -\alpha Z$, and writes `out` directly without reading pre-existing `out` entries.

use linearspan_blas::{
    blas1::with_fma, blas3::trsm_llt_left_in_place, hadamard_mul_into, trsm_lower_left_in_place,
    trsm_lower_t_left_in_place, trsv_lower_in_place, trsv_lower_t_in_place,
};
use linearspan_core::{
    Error, MatMut, MatRef, Par, Result, Workspace, WorkspaceFrame, validate_finite_mat_named,
};

use super::{WOODBURY_PANEL_NB, gemm_seq, gemm_set, gemm_sub};

/// Non-negative signed 64-bit magnitude ceiling `|y| < 2^300` (sign bit masked to `0`) certifying
/// that an RHS entry is finite and cannot overflow intermediate `W^T * Y` accumulations when
/// `|W_{i,p}| < 2^150`. Using `i64` avoids AVX2 unsigned-compare sign-bit `vpxor` flips.
const RHS_FAST_LIMIT_BITS_I64: i64 = (1023 + 300) << 52;

/// Unsigned magnitude bit ceiling `|t| < 2^700` certifying that `inv_diag * rhs + W * (-alpha * T)`
/// cannot overflow `f64::MAX` (`2^1024`) when `|inv_diag|, |W| < 2^150` and `|rhs| < 2^300`.
const T_FAST_LIMIT_BITS: u64 = (1023 + 700) << 52;

/// L1d-resident sample panel height (`128 * 8 = 1 KiB` per column; `16 KiB` across `16` RHS cols +
/// `8 KiB` 64B-aligned packed `W` panel = `24 KiB` inside 32–48 KiB L1d) for fused `rhs`
/// validation + `T = W^T * rhs`.
#[cfg(not(miri))]
pub(super) const WT_RHS_ROW_BLK: usize = 128;
#[cfg(miri)]
pub(super) const WT_RHS_ROW_BLK: usize = 32;

/// L2-resident row block height (`128 * 64 * 8 = 64 KiB` of `W`) for fused
/// `out = D^{-1} * rhs - alpha * W * T` updates.
#[cfg(not(miri))]
const FUSED_OUT_MC: usize = 128;
#[cfg(miri)]
const FUSED_OUT_MC: usize = 16;

/// Depth chunk for `W * T` accumulation so `T[p0..p_end, j0..j0+6]` stays inside L1d for any `r`.
#[cfg(not(miri))]
const FUSED_OUT_KC: usize = 64;
#[cfg(miri)]
const FUSED_OUT_KC: usize = 16;

/// Solve $L L^\top X = B$ in place on a column-major $r \times \text{ncols}$ matrix `b` using
/// Level-3 `trsm` diagonal solves and BLAS-3 `gemm_into_with_frame` off-diagonal updates (`0` heap
/// allocations across both SIMD and `--no-default-features` scalar builds).
fn llt_solve_col_major_with_frame(
    l: MatRef<'_, f64>,
    mut b: MatMut<'_, f64>,
    frame: WorkspaceFrame<'_>,
) -> Result<()> {
    let r = l.nrows();
    let ncols = b.ncols();
    if r == 0 || ncols == 0 {
        return Ok(());
    }
    if ncols == 1
        && let Some(col) = b.reborrow_mut().col_slice_mut(0, 0, r)
    {
        trsv_lower_in_place(l, col)?;
        trsv_lower_t_in_place(l, col)?;
        return Ok(());
    }
    let mut empty_ws = Workspace::new();
    if r <= WOODBURY_PANEL_NB {
        return trsm_llt_left_in_place(l, b, Par::Seq, &mut empty_ws);
    }

    let (stage, mut gf) = frame.try_alloc::<f64>(WOODBURY_PANEL_NB * ncols)?;

    // Forward blocked solve: L * Y = B
    for b0 in (0..r).step_by(WOODBURY_PANEL_NB) {
        let kb = (r - b0).min(WOODBURY_PANEL_NB);
        let l_diag = l.submatrix(b0, b0, kb, kb)?;
        let rem = r - (b0 + kb);
        {
            let mut b_pan = b.reborrow_mut().subrows_mut(b0, kb)?;
            trsm_lower_left_in_place(l_diag, b_pan.reborrow_mut(), Par::Seq, &mut empty_ws)?;
            if rem > 0 {
                for col_idx in 0..ncols {
                    if let Some(col_slice) = b_pan.reborrow_mut().col_slice_mut(0, col_idx, kb) {
                        stage[col_idx * kb..(col_idx + 1) * kb].copy_from_slice(col_slice);
                    }
                }
            }
        }
        if rem > 0 {
            let b_top = MatRef::from_col_major_slice(&stage[..kb * ncols], kb, ncols)?;
            let b_bot = b.reborrow_mut().subrows_mut(b0 + kb, rem)?;
            gemm_sub(b_bot, l.submatrix(b0 + kb, b0, rem, kb)?, b_top, &mut gf)?;
        }
    }

    // Backward blocked solve: L^T * X = Y
    let mut b_end = r;
    while b_end > 0 {
        let kb = b_end.min(WOODBURY_PANEL_NB);
        let b0 = b_end - kb;
        let l_diag = l.submatrix(b0, b0, kb, kb)?;
        {
            let mut b_pan = b.reborrow_mut().subrows_mut(b0, kb)?;
            trsm_lower_t_left_in_place(l_diag, b_pan.reborrow_mut(), Par::Seq, &mut empty_ws)?;
            if b0 > 0 {
                for col_idx in 0..ncols {
                    if let Some(col_slice) = b_pan.reborrow_mut().col_slice_mut(0, col_idx, kb) {
                        stage[col_idx * kb..(col_idx + 1) * kb].copy_from_slice(col_slice);
                    }
                }
            }
        }
        if b0 > 0 {
            let b_pan = MatRef::from_col_major_slice(&stage[..kb * ncols], kb, ncols)?;
            let b_prefix = b.reborrow_mut().subrows_mut(0, b0)?;
            gemm_sub(
                b_prefix,
                l.submatrix(b0, 0, kb, b0)?.transpose(),
                b_pan,
                &mut gf,
            )?;
        }
        b_end = b0;
    }
    Ok(())
}

/// Write `out[i, j] = scale[i] * rhs[i, j]` across arbitrary layouts without reading pre-existing
/// `out` entries.
fn write_row_scaled_mat(
    scale: &[f64],
    rhs: MatRef<'_, f64>,
    mut out: MatMut<'_, f64>,
) -> Result<()> {
    let (nrows, ncols) = rhs.shape();
    if let Some((src, src_ld)) = rhs.try_strided_col_major()
        && out.is_col_major()
    {
        for j in 0..ncols {
            if let Some(dst_col) = out.reborrow_mut().col_slice_mut(0, j, nrows) {
                let src_col = &src[j * src_ld..j * src_ld + nrows];
                hadamard_mul_into(dst_col, scale, src_col)?;
            }
        }
        return Ok(());
    }
    for j in 0..ncols {
        for (i, &si) in scale.iter().enumerate() {
            out[(i, j)] = si * rhs[(i, j)];
        }
    }
    Ok(())
}

/// Vectorized `4`-lane `i64` magnitude-bit scan over `rhs[i0..i0 + blk, 0..ncols]`, warming the
/// L1d RHS panel while certifying finiteness and `|y| < 2^300` before `out` is mutated.
fn rhs_panel_within_fast_limit(
    rhs_data: &[f64],
    rhs_ld: usize,
    i0: usize,
    blk: usize,
    ncols: usize,
) -> bool {
    with_fma(
        #[inline(always)]
        || {
            let mask = i64::MAX;
            let mut m_lanes = [0_i64; 4];
            let mut m_tail = 0_i64;
            for j in 0..ncols {
                let y_col = &rhs_data[j * rhs_ld + i0..j * rhs_ld + i0 + blk];
                let (chunks, rem) = y_col.as_chunks::<4>();
                for ch in chunks {
                    for lane in 0..4 {
                        m_lanes[lane] = m_lanes[lane].max((ch[lane].to_bits() as i64) & mask);
                    }
                }
                for &v in rem {
                    m_tail = m_tail.max((v.to_bits() as i64) & mask);
                }
            }
            let max_bits = m_lanes[0]
                .max(m_lanes[1])
                .max(m_lanes[2].max(m_lanes[3]))
                .max(m_tail);
            max_bits < RHS_FAST_LIMIT_BITS_I64
        },
    )
}

/// Pack `W[i0..i0 + blk, p0..p0 + pb]` (`pb <= 8`) into a 64B-aligned `8 * blk` buffer in L1d
/// using `4 x 4` register transposes when `pb == 8` and zero-padding `pb..8` when `pb < 8`.
fn pack_w_panel_8(
    w_data: &[f64],
    n: usize,
    i0: usize,
    blk: usize,
    p0: usize,
    pb: usize,
    pack_w: &mut [f64],
) {
    with_fma(
        #[inline(always)]
        || {
            let active = &mut pack_w[..8 * blk];
            if pb == 8 {
                let w0 = &w_data[p0 * n + i0..p0 * n + i0 + blk];
                let w1 = &w_data[(p0 + 1) * n + i0..(p0 + 1) * n + i0 + blk];
                let w2 = &w_data[(p0 + 2) * n + i0..(p0 + 2) * n + i0 + blk];
                let w3 = &w_data[(p0 + 3) * n + i0..(p0 + 3) * n + i0 + blk];
                let w4 = &w_data[(p0 + 4) * n + i0..(p0 + 4) * n + i0 + blk];
                let w5 = &w_data[(p0 + 5) * n + i0..(p0 + 5) * n + i0 + blk];
                let w6 = &w_data[(p0 + 6) * n + i0..(p0 + 6) * n + i0 + blk];
                let w7 = &w_data[(p0 + 7) * n + i0..(p0 + 7) * n + i0 + blk];

                let blk4 = blk / 4 * 4;
                for k in (0..blk4).step_by(4) {
                    let dst = &mut active[8 * k..8 * (k + 4)];
                    for r_off in 0..4 {
                        let kk = k + r_off;
                        let lo = [w0[kk], w1[kk], w2[kk], w3[kk]];
                        let hi = [w4[kk], w5[kk], w6[kk], w7[kk]];
                        dst[8 * r_off..8 * r_off + 4].copy_from_slice(&lo);
                        dst[8 * r_off + 4..8 * r_off + 8].copy_from_slice(&hi);
                    }
                }
                for kk in blk4..blk {
                    let dst = &mut active[8 * kk..8 * (kk + 1)];
                    dst[..4].copy_from_slice(&[w0[kk], w1[kk], w2[kk], w3[kk]]);
                    dst[4..8].copy_from_slice(&[w4[kk], w5[kk], w6[kk], w7[kk]]);
                }
                return;
            }

            active.fill(0.0);
            let (rows, _) = active.as_chunks_mut::<8>();
            for dp in 0..pb {
                let w_col = &w_data[(p0 + dp) * n + i0..(p0 + dp) * n + i0 + blk];
                for (dst_row, &v) in rows.iter_mut().zip(w_col) {
                    dst_row[dp] = v;
                }
            }
        },
    );
}

#[inline(always)]
fn add_t_col8(t_buf: &mut [f64], off: usize, pb: usize, c_lo: [f64; 4], c_hi: [f64; 4]) {
    if pb == 8 {
        let (dst, _) = t_buf[off..off + 8].as_chunks_mut::<4>();
        for lane in 0..4 {
            dst[0][lane] += c_lo[lane];
            dst[1][lane] += c_hi[lane];
        }
    } else {
        let lo_n = pb.min(4);
        for lane in 0..lo_n {
            t_buf[off + lane] += c_lo[lane];
        }
        if pb > 4 {
            for lane in 0..(pb - 4) {
                t_buf[off + 4 + lane] += c_hi[lane];
            }
        }
    }
}

/// Standalone `with_fma` `8 x 6` outer-product microkernel using named `[f64; 4]` `%ymm`
/// accumulators and zipped slice iterators (`12` `%ymm` accumulators, zero inner-loop bounds
/// checks, zero stack spills).
#[allow(
    clippy::too_many_arguments,
    reason = "Named-register 8x6 microkernel keeps 12 YMM accumulators in hardware registers."
)]
fn run_wt_rhs_strip_6(
    pw_flat: &[f64],
    rhs_data: &[f64],
    rhs_ld: usize,
    i0: usize,
    blk: usize,
    t_buf: &mut [f64],
    r: usize,
    p0: usize,
    pb: usize,
    j0: usize,
) {
    let pw_active = &pw_flat[..8 * blk];
    let y0 = &rhs_data[j0 * rhs_ld + i0..j0 * rhs_ld + i0 + blk];
    let y1 = &rhs_data[(j0 + 1) * rhs_ld + i0..(j0 + 1) * rhs_ld + i0 + blk];
    let y2 = &rhs_data[(j0 + 2) * rhs_ld + i0..(j0 + 2) * rhs_ld + i0 + blk];
    let y3 = &rhs_data[(j0 + 3) * rhs_ld + i0..(j0 + 3) * rhs_ld + i0 + blk];
    let y4 = &rhs_data[(j0 + 4) * rhs_ld + i0..(j0 + 4) * rhs_ld + i0 + blk];
    let y5 = &rhs_data[(j0 + 5) * rhs_ld + i0..(j0 + 5) * rhs_ld + i0 + blk];

    with_fma(
        #[inline(always)]
        || {
            let mut c0_lo = [0.0_f64; 4];
            let mut c0_hi = [0.0_f64; 4];
            let mut c1_lo = [0.0_f64; 4];
            let mut c1_hi = [0.0_f64; 4];
            let mut c2_lo = [0.0_f64; 4];
            let mut c2_hi = [0.0_f64; 4];
            let mut c3_lo = [0.0_f64; 4];
            let mut c3_hi = [0.0_f64; 4];
            let mut c4_lo = [0.0_f64; 4];
            let mut c4_hi = [0.0_f64; 4];
            let mut c5_lo = [0.0_f64; 4];
            let mut c5_hi = [0.0_f64; 4];

            let (pw_rows, _) = pw_active.as_chunks::<8>();
            for ((((((pw_row, &b0), &b1), &b2), &b3), &b4), &b5) in pw_rows
                .iter()
                .zip(y0)
                .zip(y1)
                .zip(y2)
                .zip(y3)
                .zip(y4)
                .zip(y5)
            {
                let (wc, _) = pw_row.as_chunks::<4>();
                let a_lo = wc[0];
                let a_hi = wc[1];
                for lane in 0..4 {
                    c0_lo[lane] = a_lo[lane].mul_add(b0, c0_lo[lane]);
                    c0_hi[lane] = a_hi[lane].mul_add(b0, c0_hi[lane]);
                    c1_lo[lane] = a_lo[lane].mul_add(b1, c1_lo[lane]);
                    c1_hi[lane] = a_hi[lane].mul_add(b1, c1_hi[lane]);
                    c2_lo[lane] = a_lo[lane].mul_add(b2, c2_lo[lane]);
                    c2_hi[lane] = a_hi[lane].mul_add(b2, c2_hi[lane]);
                    c3_lo[lane] = a_lo[lane].mul_add(b3, c3_lo[lane]);
                    c3_hi[lane] = a_hi[lane].mul_add(b3, c3_hi[lane]);
                    c4_lo[lane] = a_lo[lane].mul_add(b4, c4_lo[lane]);
                    c4_hi[lane] = a_hi[lane].mul_add(b4, c4_hi[lane]);
                    c5_lo[lane] = a_lo[lane].mul_add(b5, c5_lo[lane]);
                    c5_hi[lane] = a_hi[lane].mul_add(b5, c5_hi[lane]);
                }
            }

            add_t_col8(t_buf, j0 * r + p0, pb, c0_lo, c0_hi);
            add_t_col8(t_buf, (j0 + 1) * r + p0, pb, c1_lo, c1_hi);
            add_t_col8(t_buf, (j0 + 2) * r + p0, pb, c2_lo, c2_hi);
            add_t_col8(t_buf, (j0 + 3) * r + p0, pb, c3_lo, c3_hi);
            add_t_col8(t_buf, (j0 + 4) * r + p0, pb, c4_lo, c4_hi);
            add_t_col8(t_buf, (j0 + 5) * r + p0, pb, c5_lo, c5_hi);
        },
    );
}

#[allow(
    clippy::too_many_arguments,
    reason = "Named-register 8x4 microkernel keeps 8 YMM accumulators in hardware registers."
)]
fn run_wt_rhs_strip_4(
    pw_flat: &[f64],
    rhs_data: &[f64],
    rhs_ld: usize,
    i0: usize,
    blk: usize,
    t_buf: &mut [f64],
    r: usize,
    p0: usize,
    pb: usize,
    j0: usize,
) {
    let pw_active = &pw_flat[..8 * blk];
    let y0 = &rhs_data[j0 * rhs_ld + i0..j0 * rhs_ld + i0 + blk];
    let y1 = &rhs_data[(j0 + 1) * rhs_ld + i0..(j0 + 1) * rhs_ld + i0 + blk];
    let y2 = &rhs_data[(j0 + 2) * rhs_ld + i0..(j0 + 2) * rhs_ld + i0 + blk];
    let y3 = &rhs_data[(j0 + 3) * rhs_ld + i0..(j0 + 3) * rhs_ld + i0 + blk];

    with_fma(
        #[inline(always)]
        || {
            let mut c0_lo = [0.0_f64; 4];
            let mut c0_hi = [0.0_f64; 4];
            let mut c1_lo = [0.0_f64; 4];
            let mut c1_hi = [0.0_f64; 4];
            let mut c2_lo = [0.0_f64; 4];
            let mut c2_hi = [0.0_f64; 4];
            let mut c3_lo = [0.0_f64; 4];
            let mut c3_hi = [0.0_f64; 4];

            let (pw_rows, _) = pw_active.as_chunks::<8>();
            for ((((pw_row, &b0), &b1), &b2), &b3) in pw_rows.iter().zip(y0).zip(y1).zip(y2).zip(y3)
            {
                let (wc, _) = pw_row.as_chunks::<4>();
                let a_lo = wc[0];
                let a_hi = wc[1];
                for lane in 0..4 {
                    c0_lo[lane] = a_lo[lane].mul_add(b0, c0_lo[lane]);
                    c0_hi[lane] = a_hi[lane].mul_add(b0, c0_hi[lane]);
                    c1_lo[lane] = a_lo[lane].mul_add(b1, c1_lo[lane]);
                    c1_hi[lane] = a_hi[lane].mul_add(b1, c1_hi[lane]);
                    c2_lo[lane] = a_lo[lane].mul_add(b2, c2_lo[lane]);
                    c2_hi[lane] = a_hi[lane].mul_add(b2, c2_hi[lane]);
                    c3_lo[lane] = a_lo[lane].mul_add(b3, c3_lo[lane]);
                    c3_hi[lane] = a_hi[lane].mul_add(b3, c3_hi[lane]);
                }
            }

            add_t_col8(t_buf, j0 * r + p0, pb, c0_lo, c0_hi);
            add_t_col8(t_buf, (j0 + 1) * r + p0, pb, c1_lo, c1_hi);
            add_t_col8(t_buf, (j0 + 2) * r + p0, pb, c2_lo, c2_hi);
            add_t_col8(t_buf, (j0 + 3) * r + p0, pb, c3_lo, c3_hi);
        },
    );
}

#[allow(
    clippy::too_many_arguments,
    reason = "Named-register 8x2 microkernel keeps 4 YMM accumulators in hardware registers."
)]
fn run_wt_rhs_strip_2(
    pw_flat: &[f64],
    rhs_data: &[f64],
    rhs_ld: usize,
    i0: usize,
    blk: usize,
    t_buf: &mut [f64],
    r: usize,
    p0: usize,
    pb: usize,
    j0: usize,
) {
    let pw_active = &pw_flat[..8 * blk];
    let y0 = &rhs_data[j0 * rhs_ld + i0..j0 * rhs_ld + i0 + blk];
    let y1 = &rhs_data[(j0 + 1) * rhs_ld + i0..(j0 + 1) * rhs_ld + i0 + blk];

    with_fma(
        #[inline(always)]
        || {
            let mut c0_lo = [0.0_f64; 4];
            let mut c0_hi = [0.0_f64; 4];
            let mut c1_lo = [0.0_f64; 4];
            let mut c1_hi = [0.0_f64; 4];

            let (pw_rows, _) = pw_active.as_chunks::<8>();
            for ((pw_row, &b0), &b1) in pw_rows.iter().zip(y0).zip(y1) {
                let (wc, _) = pw_row.as_chunks::<4>();
                let a_lo = wc[0];
                let a_hi = wc[1];
                for lane in 0..4 {
                    c0_lo[lane] = a_lo[lane].mul_add(b0, c0_lo[lane]);
                    c0_hi[lane] = a_hi[lane].mul_add(b0, c0_hi[lane]);
                    c1_lo[lane] = a_lo[lane].mul_add(b1, c1_lo[lane]);
                    c1_hi[lane] = a_hi[lane].mul_add(b1, c1_hi[lane]);
                }
            }

            add_t_col8(t_buf, j0 * r + p0, pb, c0_lo, c0_hi);
            add_t_col8(t_buf, (j0 + 1) * r + p0, pb, c1_lo, c1_hi);
        },
    );
}

#[allow(
    clippy::too_many_arguments,
    reason = "Named-register 8x1 microkernel keeps 2 YMM accumulators in hardware registers."
)]
fn run_wt_rhs_strip_1(
    pw_flat: &[f64],
    rhs_data: &[f64],
    rhs_ld: usize,
    i0: usize,
    blk: usize,
    t_buf: &mut [f64],
    r: usize,
    p0: usize,
    pb: usize,
    j0: usize,
) {
    let pw_active = &pw_flat[..8 * blk];
    let y0 = &rhs_data[j0 * rhs_ld + i0..j0 * rhs_ld + i0 + blk];

    with_fma(
        #[inline(always)]
        || {
            let mut c0_lo = [0.0_f64; 4];
            let mut c0_hi = [0.0_f64; 4];

            let (pw_rows, _) = pw_active.as_chunks::<8>();
            for (pw_row, &b0) in pw_rows.iter().zip(y0) {
                let (wc, _) = pw_row.as_chunks::<4>();
                let a_lo = wc[0];
                let a_hi = wc[1];
                for lane in 0..4 {
                    c0_lo[lane] = a_lo[lane].mul_add(b0, c0_lo[lane]);
                    c0_hi[lane] = a_hi[lane].mul_add(b0, c0_hi[lane]);
                }
            }

            add_t_col8(t_buf, j0 * r + p0, pb, c0_lo, c0_hi);
        },
    );
}

/// Single L1-blocked pass computing $T = W^\top Y \in \mathbb{R}^{r \times \text{ncols}}$ into
/// `t_buf` using 64B-aligned `pack_w` scratch while certifying that every entry of `rhs` is finite
/// with `|y| < 2^300`. Never touches `out`; returns `false` if any `rhs` entry is non-finite or
/// `>= 2^300`.
#[allow(
    clippy::too_many_arguments,
    reason = "Internal L1-blocked pass takes pre-sliced W, RHS, T, and 64B-aligned pack scratch."
)]
fn try_wt_mul_rhs_checked(
    w_data: &[f64],
    n: usize,
    r: usize,
    rhs_data: &[f64],
    rhs_ld: usize,
    ncols: usize,
    t_buf: &mut [f64],
    pack_w: &mut [f64],
) -> bool {
    t_buf.fill(0.0);
    for i0 in (0..n).step_by(WT_RHS_ROW_BLK) {
        let blk = (n - i0).min(WT_RHS_ROW_BLK);
        if !rhs_panel_within_fast_limit(rhs_data, rhs_ld, i0, blk, ncols) {
            return false;
        }

        for p0 in (0..r).step_by(8) {
            let pb = (r - p0).min(8);
            pack_w_panel_8(w_data, n, i0, blk, p0, pb, pack_w);

            let mut j0 = 0_usize;
            while j0 + 6 <= ncols {
                run_wt_rhs_strip_6(pack_w, rhs_data, rhs_ld, i0, blk, t_buf, r, p0, pb, j0);
                j0 += 6;
            }
            if ncols - j0 >= 4 {
                run_wt_rhs_strip_4(pack_w, rhs_data, rhs_ld, i0, blk, t_buf, r, p0, pb, j0);
                j0 += 4;
            }
            if ncols - j0 >= 2 {
                run_wt_rhs_strip_2(pack_w, rhs_data, rhs_ld, i0, blk, t_buf, r, p0, pb, j0);
                j0 += 2;
            }
            if j0 < ncols {
                run_wt_rhs_strip_1(pack_w, rhs_data, rhs_ld, i0, blk, t_buf, r, p0, pb, j0);
            }
        }
    }
    true
}

/// Update `W_COLS` (`1..=6`) destination columns over rows `ib..ib + mc` via
/// `out[i, j] = (if FIRST_P { inv_diag[i] * rhs[i, j] } else { out[i, j] }) + sum_{p} W[i, p] * T_hat[p, j]`,
/// writing `out` without reading pre-existing entries when `FIRST_P` is `true` (`NaN`-safe).
#[inline(always)]
#[allow(
    clippy::too_many_arguments,
    reason = "Register-tiled microkernel keeps column slices and panel bounds in registers."
)]
fn fused_out_strip_w<const W_COLS: usize, const FIRST_P: bool>(
    inv_diag: &[f64],
    w_range: &[f64],
    n: usize,
    ib: usize,
    mc: usize,
    rhs_cols: [&[f64]; W_COLS],
    t_slices: [&[f64]; W_COLS],
    out_cols: &mut [&mut [f64]; W_COLS],
) {
    let kc = t_slices
        .iter()
        .fold(w_range.len() / n, |acc, s| acc.min(s.len()));
    let w_active = &w_range[..kc * n];
    let mc8 = mc / 8 * 8;

    for ir_off in (0..mc8).step_by(8) {
        let ir = ib + ir_off;
        let mut c_lo = [[0.0_f64; 4]; W_COLS];
        let mut c_hi = [[0.0_f64; 4]; W_COLS];

        if FIRST_P {
            let (d_chunks, _) = inv_diag[ir..ir + 8].as_chunks::<4>();
            let d_lo = d_chunks[0];
            let d_hi = d_chunks[1];
            for dj in 0..W_COLS {
                let (y_chunks, _) = rhs_cols[dj][ir..ir + 8].as_chunks::<4>();
                let y_lo = y_chunks[0];
                let y_hi = y_chunks[1];
                for lane in 0..4 {
                    c_lo[dj][lane] = d_lo[lane] * y_lo[lane];
                    c_hi[dj][lane] = d_hi[lane] * y_hi[lane];
                }
            }
        } else {
            for dj in 0..W_COLS {
                let (o_chunks, _) = out_cols[dj][ir..ir + 8].as_chunks::<4>();
                c_lo[dj] = o_chunks[0];
                c_hi[dj] = o_chunks[1];
            }
        }

        for (p_idx, w_col) in w_active.chunks_exact(n).enumerate() {
            let (w_chunks, _) = w_col[ir..ir + 8].as_chunks::<4>();
            let a_lo = w_chunks[0];
            let a_hi = w_chunks[1];
            for dj in 0..W_COLS {
                let b = t_slices[dj][p_idx];
                for lane in 0..4 {
                    c_lo[dj][lane] = a_lo[lane].mul_add(b, c_lo[dj][lane]);
                    c_hi[dj][lane] = a_hi[lane].mul_add(b, c_hi[dj][lane]);
                }
            }
        }

        for dj in 0..W_COLS {
            out_cols[dj][ir..ir + 4].copy_from_slice(&c_lo[dj]);
            out_cols[dj][ir + 4..ir + 8].copy_from_slice(&c_hi[dj]);
        }
    }

    for i_rem in mc8..mc {
        let i = ib + i_rem;
        let inv_d = inv_diag[i];
        let mut acc: [f64; W_COLS] = std::array::from_fn(|dj| {
            if FIRST_P {
                inv_d * rhs_cols[dj][i]
            } else {
                out_cols[dj][i]
            }
        });
        for (p_idx, w_col) in w_active.chunks_exact(n).enumerate() {
            let w_ip = w_col[i];
            for dj in 0..W_COLS {
                acc[dj] = w_ip.mul_add(t_slices[dj][p_idx], acc[dj]);
            }
        }
        for dj in 0..W_COLS {
            out_cols[dj][i] = acc[dj];
        }
    }
}

/// Extract `W_COLS` disjoint mutable column slices of length `n` from a column-major `MatMut`,
/// preserving arbitrary inter-column padding (`col_stride >= n`) with zero `unsafe`.
fn with_out_col_strip<const W_COLS: usize>(
    strip_view: MatMut<'_, f64>,
    n: usize,
    mut body: impl FnMut(&mut [&mut [f64]; W_COLS]),
) -> Result<()> {
    let mut rem = strip_view;
    let mut single_views: [Option<MatMut<'_, f64>>; W_COLS] = [const { None }; W_COLS];
    for slot in &mut single_views {
        let (col_m, next) = rem.split_at_col_mut(1)?;
        *slot = Some(col_m);
        rem = next;
    }
    let mut slices_opt: [Option<&mut [f64]>; W_COLS] = [const { None }; W_COLS];
    for (dst, src) in slices_opt.iter_mut().zip(single_views.iter_mut()) {
        if let Some(m_col) = src
            && let Some(s) = m_col.col_slice_mut(0, 0, n)
        {
            *dst = Some(s);
        }
    }
    if slices_opt.iter().any(Option::is_none) {
        return Err(Error::InvalidInput {
            detail: "expected unit-stride column-major destination in solve_capacitance_mat_into"
                .to_owned(),
        });
    }
    let mut iter = slices_opt.into_iter();
    let mut arr: [&mut [f64]; W_COLS] =
        std::array::from_fn(|_| iter.next().flatten().unwrap_or(&mut []));
    body(&mut arr);
    Ok(())
}

#[allow(
    clippy::too_many_arguments,
    reason = "Forwards column-major buffers and tile parameters to const-generic `8 x W` register strips."
)]
fn run_fused_out_strip<const W_COLS: usize>(
    inv_diag: &[f64],
    w_data: &[f64],
    n: usize,
    r: usize,
    rhs_data: &[f64],
    rhs_ld: usize,
    t_buf: &[f64],
    j0: usize,
    strip_out: MatMut<'_, f64>,
) -> Result<()> {
    let rhs_cols: [&[f64]; W_COLS] =
        std::array::from_fn(|dj| &rhs_data[(j0 + dj) * rhs_ld..(j0 + dj) * rhs_ld + n]);
    let t_cols: [&[f64]; W_COLS] =
        std::array::from_fn(|dj| &t_buf[(j0 + dj) * r..(j0 + dj + 1) * r]);
    with_out_col_strip::<W_COLS>(strip_out, n, |out_cols| {
        with_fma(
            #[inline(always)]
            || {
                for p0 in (0..r).step_by(FUSED_OUT_KC) {
                    let p_end = (p0 + FUSED_OUT_KC).min(r);
                    let w_range = &w_data[p0 * n..p_end * n];
                    let t_slices: [&[f64]; W_COLS] =
                        std::array::from_fn(|dj| &t_cols[dj][p0..p_end]);
                    for ib in (0..n).step_by(FUSED_OUT_MC) {
                        let mc = (n - ib).min(FUSED_OUT_MC);
                        if p0 == 0 {
                            fused_out_strip_w::<W_COLS, true>(
                                inv_diag, w_range, n, ib, mc, rhs_cols, t_slices, out_cols,
                            );
                        } else {
                            fused_out_strip_w::<W_COLS, false>(
                                inv_diag, w_range, n, ib, mc, rhs_cols, t_slices, out_cols,
                            );
                        }
                    }
                }
            },
        );
    })
}

/// Execute the BLAS-3 capacitance multi-RHS solve
/// $X = D^{-1} Y - \alpha W (L_S^{-\top} L_S^{-1} (W^\top Y))$ with `0` heap allocations on a
/// pre-sized [`WorkspaceFrame`], preserving atomic fail-closed validation on `rhs`.
pub(super) fn solve_capacitance_mat_into(
    alpha: f64,
    inv_diag: &[f64],
    w_mat: MatRef<'_, f64>,
    l_s: MatRef<'_, f64>,
    rhs: MatRef<'_, f64>,
    mut out: MatMut<'_, f64>,
    frame: WorkspaceFrame<'_>,
) -> Result<()> {
    let (n, r) = w_mat.shape();
    let ncols = rhs.ncols();
    let (t_buf, mut gf) = frame.try_alloc::<f64>(r * ncols)?;

    if let Some(w_data) = w_mat.try_as_col_major_slice()
        && let Some((rhs_data, rhs_ld)) = rhs.try_strided_col_major()
        && out.is_col_major()
        && (n <= 1 || out.row_stride() == 1)
    {
        let fast_ok = {
            let (pack_w, _) = gf.reborrow().try_alloc::<f64>(8 * n.min(WT_RHS_ROW_BLK))?;
            try_wt_mul_rhs_checked(w_data, n, r, rhs_data, rhs_ld, ncols, t_buf, pack_w)
        };
        if fast_ok {
            {
                let mut t_mat = MatMut::from_col_major_slice_mut(t_buf, r, ncols)?;
                llt_solve_col_major_with_frame(l_s, t_mat.reborrow_mut(), gf.reborrow())?;
            }

            let neg_alpha = -alpha;
            let mut t_safe = true;
            for v in t_buf.iter_mut() {
                let sv = *v * neg_alpha;
                *v = sv;
                t_safe &= (sv.to_bits() & (u64::MAX >> 1)) < T_FAST_LIMIT_BITS;
            }

            let mut j0 = 0_usize;
            let mut out_rem = out.reborrow_mut();
            while j0 + 6 <= ncols {
                let (strip, next) = out_rem.split_at_col_mut(6)?;
                out_rem = next;
                run_fused_out_strip::<6>(
                    inv_diag, w_data, n, r, rhs_data, rhs_ld, t_buf, j0, strip,
                )?;
                j0 += 6;
            }
            match ncols - j0 {
                5 => run_fused_out_strip::<5>(
                    inv_diag, w_data, n, r, rhs_data, rhs_ld, t_buf, j0, out_rem,
                )?,
                4 => run_fused_out_strip::<4>(
                    inv_diag, w_data, n, r, rhs_data, rhs_ld, t_buf, j0, out_rem,
                )?,
                3 => run_fused_out_strip::<3>(
                    inv_diag, w_data, n, r, rhs_data, rhs_ld, t_buf, j0, out_rem,
                )?,
                2 => run_fused_out_strip::<2>(
                    inv_diag, w_data, n, r, rhs_data, rhs_ld, t_buf, j0, out_rem,
                )?,
                1 => run_fused_out_strip::<1>(
                    inv_diag, w_data, n, r, rhs_data, rhs_ld, t_buf, j0, out_rem,
                )?,
                _ => {}
            }

            if !t_safe {
                validate_finite_mat_named("out", out.as_ref()).map_err(|_| {
                    Error::NumericalInstability {
                        detail: "LowRankWoodbury::solve_mat_into overflowed finite f64 range"
                            .to_owned(),
                    }
                })?;
            }
            return Ok(());
        }
    }

    // General layout / extreme-magnitude fallback (`out` untouched prior to `rhs` validation).
    validate_finite_mat_named("rhs", rhs)?;
    let mut t_mat = MatMut::from_col_major_slice_mut(t_buf, r, ncols)?;
    gemm_set(t_mat.reborrow_mut(), w_mat.transpose(), rhs, &mut gf)?;
    llt_solve_col_major_with_frame(l_s, t_mat.reborrow_mut(), gf.reborrow())?;
    write_row_scaled_mat(inv_diag, rhs, out.reborrow_mut())?;
    gemm_seq(
        1.0,
        out.reborrow_mut(),
        -alpha,
        w_mat,
        t_mat.as_ref(),
        &mut gf,
    )?;
    validate_finite_mat_named("out", out.as_ref()).map_err(|_| Error::NumericalInstability {
        detail: "LowRankWoodbury::solve_mat_into overflowed finite f64 range".to_owned(),
    })
}
