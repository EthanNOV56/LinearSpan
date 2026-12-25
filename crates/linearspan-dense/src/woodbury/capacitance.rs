//! Fast BLAS-3 capacitance factorization kernels for [`super::LowRankWoodbury`]:
//! - Bounded thread-local scratch arena (`with_owned_woodbury_scratch`, `<= 32 MiB`) eliminating
//!   per-call `mmap` / minor page-fault / `munmap` TLB-shootdown churn on owned factorizations.
//! - Fused L2-resident sample-block (`CAP_GRAM_SAMPLE_KC = 256`) construction + deterministic
//!   block-reduced capacitance Gram accumulation (`0`-ULP `1T == NT` identical) for both
//!   $H = D + \alpha B^\top B$ and $H = D + U M U^\top$ (never materializing full $N \times r$
//!   $V^\top = U L_M$ in DRAM and avoiding `alloc_zeroed` on $W$).

use std::sync::{
    Mutex,
    atomic::{AtomicBool, Ordering},
};

use linearspan_blas::{
    blas1::with_fma,
    blas3::{gemmt_lower_into_with_frame, gemmt_workspace_bytes},
};
use linearspan_core::{
    Error, Mat, MatMut, MatRef, Par, Result, Workspace, WorkspaceFrame, execute_chunks,
};

use super::{add_ws_bytes, in_safe_range};

/// Tile dimensions for single-pass cache-blocked `b (r x m) -> w (m x r)` transpose + row scaling.
#[cfg(not(miri))]
const TRANSPOSE_IB: usize = 64;
#[cfg(miri)]
const TRANSPOSE_IB: usize = 16;

#[cfg(not(miri))]
const TRANSPOSE_JB: usize = 8;
#[cfg(miri)]
const TRANSPOSE_JB: usize = 4;

/// Power-of-two L2-resident sample block depth (`256 == BLIS PRODUCT_DEPTH`, `256 * 64 * 8 = 128 KiB`
/// per factor at `r = 64`, giving `8` balanced blocks at `N = 2000` and `20` balanced blocks at
/// `N = 5000`) for fused factor-tile + deterministic capacitance Gram reduction (`0`-ULP `1T == NT`).
#[cfg(not(miri))]
pub(super) const CAP_GRAM_SAMPLE_KC: usize = 256;
#[cfg(miri)]
pub(super) const CAP_GRAM_SAMPLE_KC: usize = 32;

const CAP_GRAM_KC_SHIFT: u32 = CAP_GRAM_SAMPLE_KC.trailing_zeros();
const CAP_GRAM_KC_MASK: usize = CAP_GRAM_SAMPLE_KC - 1;

/// Maximum concurrent worker partitions for fused sample-block capacitance reduction.
const MAX_FACTOR_WORKERS: usize = 32;

/// Element threshold (`64_000` `f64`s = `500 KiB`) at or above which final `w_tiles -> w_mat`
/// packing runs across `par` threads instead of sequentially on the caller thread.
const PAR_W_PACK_MIN_ELEMS: usize = 64_000;

/// Maximum thread-local scratch capacity (`32 MiB`) retained across owned `LowRankWoodbury::factor*`
/// calls; larger one-off allocations are released automatically on scope exit.
const MAX_OWNED_WOODBURY_SCRATCH_BYTES: usize = 32 * 1024 * 1024;

pub(super) fn with_owned_woodbury_scratch<R>(
    f: impl FnOnce(&mut Workspace) -> Result<R>,
) -> Result<R> {
    std::thread_local! {
        static CACHE: core::cell::RefCell<Workspace> =
            const { core::cell::RefCell::new(Workspace::new()) };
    }
    struct Reset<'a>(&'a mut Workspace);
    impl Drop for Reset<'_> {
        fn drop(&mut self) {
            if self.0.capacity_bytes() > MAX_OWNED_WOODBURY_SCRATCH_BYTES {
                *self.0 = Workspace::new();
            } else {
                self.0.reset();
            }
        }
    }
    CACHE.with(|cell| {
        if let Ok(mut guard) = cell.try_borrow_mut() {
            guard.reset();
            let clean = Reset(&mut guard);
            f(clean.0)
        } else {
            let mut fallback = Workspace::new();
            f(&mut fallback)
        }
    })
}

fn add_lower_slice_in_place(dst: &mut Mat<f64>, src_col_major: &[f64], r: usize) {
    if let Some(d_flat) = dst.try_as_col_major_slice_mut() {
        for j in 0..r {
            let d_col = &mut d_flat[j * r + j..(j + 1) * r];
            let s_col = &src_col_major[j * r + j..(j + 1) * r];
            for (d, &s) in d_col.iter_mut().zip(s_col) {
                *d += s;
            }
        }
        return;
    }
    for j in 0..r {
        for i in j..r {
            dst[(i, j)] += src_col_major[j * r + i];
        }
    }
}

/// Check whether every entry in the lower triangle (`i >= j`) of `l` lies in `[2^-150, 2^150)`.
fn lower_in_safe_range(l: MatRef<'_, f64>) -> bool {
    let r = l.nrows();
    if let Some((data, ld)) = l.try_strided_col_major() {
        for j in 0..r {
            let col = &data[j * ld + j..j * ld + r];
            if !col.iter().fold(true, |ok, &v| ok & in_safe_range(v)) {
                return false;
            }
        }
        return true;
    }
    for j in 0..r {
        for i in j..r {
            if !in_safe_range(l[(i, j)]) {
                return false;
            }
        }
    }
    true
}

/// Single-pass cache-blocked transpose + row scale from column-major `b` (`r x nb`, stride `b_ld`)
/// into column-major `w_dst` (`nb x r`, column stride `w_ld >= nb`), certifying `in_safe_range` on
/// all `b` and `w` entries.
fn transpose_scale_col_major_strided(
    w_dst: &mut [f64],
    w_ld: usize,
    nb: usize,
    r: usize,
    b_data: &[f64],
    b_ld: usize,
    inv_diag: &[f64],
) -> bool {
    with_fma(
        #[inline(always)]
        || {
            let mut safe = true;
            for j0 in (0..r).step_by(TRANSPOSE_JB) {
                let jb = (r - j0).min(TRANSPOSE_JB);
                let jb4 = jb / 4 * 4;
                let w_chunk = &mut w_dst[j0 * w_ld..(j0 + jb) * w_ld];

                for i_base in (0..nb).step_by(TRANSPOSE_IB) {
                    let ib = (nb - i_base).min(TRANSPOSE_IB);
                    let ib4 = ib / 4 * 4;

                    let mut ii = 0_usize;
                    while ii < ib4 {
                        let i0 = i_base + ii;
                        let d = [
                            inv_diag[i0],
                            inv_diag[i0 + 1],
                            inv_diag[i0 + 2],
                            inv_diag[i0 + 3],
                        ];
                        let c0 = &b_data[i0 * b_ld + j0..i0 * b_ld + j0 + jb];
                        let c1 = &b_data[(i0 + 1) * b_ld + j0..(i0 + 1) * b_ld + j0 + jb];
                        let c2 = &b_data[(i0 + 2) * b_ld + j0..(i0 + 2) * b_ld + j0 + jb];
                        let c3 = &b_data[(i0 + 3) * b_ld + j0..(i0 + 3) * b_ld + j0 + jb];

                        let mut dj = 0_usize;
                        while dj < jb4 {
                            let rows = [
                                [c0[dj], c1[dj], c2[dj], c3[dj]],
                                [c0[dj + 1], c1[dj + 1], c2[dj + 1], c3[dj + 1]],
                                [c0[dj + 2], c1[dj + 2], c2[dj + 2], c3[dj + 2]],
                                [c0[dj + 3], c1[dj + 3], c2[dj + 3], c3[dj + 3]],
                            ];
                            for (k, bk) in rows.into_iter().enumerate() {
                                let mut wk = [0.0_f64; 4];
                                for lane in 0..4 {
                                    let bv = bk[lane];
                                    let wv = d[lane] * bv;
                                    safe &= in_safe_range(bv) & in_safe_range(wv);
                                    wk[lane] = wv;
                                }
                                let dst_off = (dj + k) * w_ld + i0;
                                w_chunk[dst_off..dst_off + 4].copy_from_slice(&wk);
                            }
                            dj += 4;
                        }
                        for dj_tail in jb4..jb {
                            let bk = [c0[dj_tail], c1[dj_tail], c2[dj_tail], c3[dj_tail]];
                            let mut wk = [0.0_f64; 4];
                            for lane in 0..4 {
                                let bv = bk[lane];
                                let wv = d[lane] * bv;
                                safe &= in_safe_range(bv) & in_safe_range(wv);
                                wk[lane] = wv;
                            }
                            let dst_off = dj_tail * w_ld + i0;
                            w_chunk[dst_off..dst_off + 4].copy_from_slice(&wk);
                        }
                        ii += 4;
                    }

                    for i_tail in (i_base + ib4)..(i_base + ib) {
                        let inv_d = inv_diag[i_tail];
                        let b_col = &b_data[i_tail * b_ld + j0..i_tail * b_ld + j0 + jb];
                        for (dj, &bv) in b_col.iter().enumerate() {
                            let wv = inv_d * bv;
                            safe &= in_safe_range(bv) & in_safe_range(wv);
                            w_chunk[dj * w_ld + i_tail] = wv;
                        }
                    }
                }
            }
            safe
        },
    )
}

#[allow(
    clippy::too_many_arguments,
    reason = "Block helper forwards pre-classified matrix views and dimensions without heap wrappers."
)]
fn fill_w_strided_from_b(
    b: MatRef<'_, f64>,
    b_cm: Option<(&[f64], usize)>,
    b_rm: Option<(&[f64], usize)>,
    inv_diag_blk: &[f64],
    i0: usize,
    nb: usize,
    r: usize,
    w_dst: &mut [f64],
    w_ld: usize,
) -> bool {
    if let Some((b_data, b_ld)) = b_cm {
        return transpose_scale_col_major_strided(
            w_dst,
            w_ld,
            nb,
            r,
            &b_data[i0 * b_ld..],
            b_ld,
            inv_diag_blk,
        );
    }
    if let Some((b_data, b_rs)) = b_rm {
        return with_fma(
            #[inline(always)]
            || {
                let mut safe = true;
                for (j, w_col) in w_dst.chunks_exact_mut(w_ld).take(r).enumerate() {
                    let b_seg = &b_data[j * b_rs + i0..j * b_rs + i0 + nb];
                    for ((slot, &bv), &inv_d) in w_col[..nb].iter_mut().zip(b_seg).zip(inv_diag_blk)
                    {
                        let wv = inv_d * bv;
                        safe &= in_safe_range(bv) & in_safe_range(wv);
                        *slot = wv;
                    }
                }
                safe
            },
        );
    }
    let mut safe = true;
    for (j, w_col) in w_dst.chunks_exact_mut(w_ld).take(r).enumerate() {
        for (i_loc, (slot, &inv_d)) in w_col[..nb].iter_mut().zip(inv_diag_blk).enumerate() {
            let bv = b[(j, i0 + i_loc)];
            let wv = inv_d * bv;
            safe &= in_safe_range(bv) & in_safe_range(wv);
            *slot = wv;
        }
    }
    safe
}

#[inline(always)]
fn store_vt_w_col8(
    vt_col: &mut [f64],
    w_col: &mut [f64],
    ir: usize,
    v_lo: [f64; 4],
    v_hi: [f64; 4],
    d_lo: [f64; 4],
    d_hi: [f64; 4],
) -> bool {
    let mut w_lo = [0.0_f64; 4];
    let mut w_hi = [0.0_f64; 4];
    let mut ok = true;
    for lane in 0..4 {
        let v0 = v_lo[lane];
        let v1 = v_hi[lane];
        let w0 = d_lo[lane] * v0;
        let w1 = d_hi[lane] * v1;
        ok &= in_safe_range(v0) & in_safe_range(v1) & in_safe_range(w0) & in_safe_range(w1);
        w_lo[lane] = w0;
        w_hi[lane] = w1;
    }
    vt_col[ir..ir + 4].copy_from_slice(&v_lo);
    vt_col[ir + 4..ir + 8].copy_from_slice(&v_hi);
    w_col[ir..ir + 4].copy_from_slice(&w_lo);
    w_col[ir + 4..ir + 8].copy_from_slice(&w_hi);
    ok
}

/// Named-register `8 x 6` lower-triangular strip kernel for `(V^T, W) = (U * L_M, D^{-1} * U * L_M)`
/// (`12` `%ymm` accumulators, zero inner-loop bounds checks via `chunks(u_ld)` + zipped `L_M`
/// columns, ~50% fewer FLOPs than dense `GEMM`).
#[allow(
    clippy::too_many_arguments,
    reason = "Named-register 8x6 microkernel keeps pre-sliced factor spans in registers."
)]
fn compute_vt_and_w_strip_6(
    u_data: &[f64],
    u_ld: usize,
    l_data: &[f64],
    l_ld: usize,
    inv_diag: &[f64],
    n: usize,
    r: usize,
    j0: usize,
    vt_strip: &mut [f64],
    w_strip: &mut [f64],
) -> bool {
    with_fma(
        #[inline(always)]
        || {
            for dj in 0..6 {
                let u_col = &u_data[(j0 + dj) * u_ld..(j0 + dj) * u_ld + n];
                if !u_col.iter().fold(true, |ok, &v| ok & in_safe_range(v)) {
                    return false;
                }
            }

            let p_rect = j0 + 6;
            let l0_all = &l_data[j0 * l_ld..j0 * l_ld + r];
            let l1_all = &l_data[(j0 + 1) * l_ld..(j0 + 1) * l_ld + r];
            let l2_all = &l_data[(j0 + 2) * l_ld..(j0 + 2) * l_ld + r];
            let l3_all = &l_data[(j0 + 3) * l_ld..(j0 + 3) * l_ld + r];
            let l4_all = &l_data[(j0 + 4) * l_ld..(j0 + 4) * l_ld + r];
            let l5_all = &l_data[(j0 + 5) * l_ld..(j0 + 5) * l_ld + r];

            let l0_rect = &l0_all[p_rect..r];
            let l1_rect = &l1_all[p_rect..r];
            let l2_rect = &l2_all[p_rect..r];
            let l3_rect = &l3_all[p_rect..r];
            let l4_rect = &l4_all[p_rect..r];
            let l5_rect = &l5_all[p_rect..r];

            let u_diag = &u_data[j0 * u_ld..(p_rect - 1) * u_ld + n];
            let u_rect = if p_rect < r {
                &u_data[p_rect * u_ld..(r - 1) * u_ld + n]
            } else {
                &[]
            };

            let (vt0, vt_r) = vt_strip.split_at_mut(n);
            let (vt1, vt_r) = vt_r.split_at_mut(n);
            let (vt2, vt_r) = vt_r.split_at_mut(n);
            let (vt3, vt_r) = vt_r.split_at_mut(n);
            let (vt4, vt5) = vt_r.split_at_mut(n);

            let (w0, w_r) = w_strip.split_at_mut(n);
            let (w1, w_r) = w_r.split_at_mut(n);
            let (w2, w_r) = w_r.split_at_mut(n);
            let (w3, w_r) = w_r.split_at_mut(n);
            let (w4, w5) = w_r.split_at_mut(n);

            let mut safe = true;
            let n8 = n / 8 * 8;
            for ir in (0..n8).step_by(8) {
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

                for (dp, u_col) in u_diag.chunks(u_ld).enumerate() {
                    let p = j0 + dp;
                    let (uc, _) = u_col[ir..ir + 8].as_chunks::<4>();
                    let a_lo = uc[0];
                    let a_hi = uc[1];
                    let b0 = l0_all[p];
                    for lane in 0..4 {
                        c0_lo[lane] = a_lo[lane].mul_add(b0, c0_lo[lane]);
                        c0_hi[lane] = a_hi[lane].mul_add(b0, c0_hi[lane]);
                    }
                    if dp >= 1 {
                        let b1 = l1_all[p];
                        for lane in 0..4 {
                            c1_lo[lane] = a_lo[lane].mul_add(b1, c1_lo[lane]);
                            c1_hi[lane] = a_hi[lane].mul_add(b1, c1_hi[lane]);
                        }
                    }
                    if dp >= 2 {
                        let b2 = l2_all[p];
                        for lane in 0..4 {
                            c2_lo[lane] = a_lo[lane].mul_add(b2, c2_lo[lane]);
                            c2_hi[lane] = a_hi[lane].mul_add(b2, c2_hi[lane]);
                        }
                    }
                    if dp >= 3 {
                        let b3 = l3_all[p];
                        for lane in 0..4 {
                            c3_lo[lane] = a_lo[lane].mul_add(b3, c3_lo[lane]);
                            c3_hi[lane] = a_hi[lane].mul_add(b3, c3_hi[lane]);
                        }
                    }
                    if dp >= 4 {
                        let b4 = l4_all[p];
                        for lane in 0..4 {
                            c4_lo[lane] = a_lo[lane].mul_add(b4, c4_lo[lane]);
                            c4_hi[lane] = a_hi[lane].mul_add(b4, c4_hi[lane]);
                        }
                    }
                    if dp >= 5 {
                        let b5 = l5_all[p];
                        for lane in 0..4 {
                            c5_lo[lane] = a_lo[lane].mul_add(b5, c5_lo[lane]);
                            c5_hi[lane] = a_hi[lane].mul_add(b5, c5_hi[lane]);
                        }
                    }
                }

                for ((((((u_col, &b0), &b1), &b2), &b3), &b4), &b5) in u_rect
                    .chunks(u_ld)
                    .zip(l0_rect)
                    .zip(l1_rect)
                    .zip(l2_rect)
                    .zip(l3_rect)
                    .zip(l4_rect)
                    .zip(l5_rect)
                {
                    let (uc, _) = u_col[ir..ir + 8].as_chunks::<4>();
                    let a_lo = uc[0];
                    let a_hi = uc[1];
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

                let (dc, _) = inv_diag[ir..ir + 8].as_chunks::<4>();
                let (d_lo, d_hi) = (dc[0], dc[1]);
                safe &= store_vt_w_col8(vt0, w0, ir, c0_lo, c0_hi, d_lo, d_hi);
                safe &= store_vt_w_col8(vt1, w1, ir, c1_lo, c1_hi, d_lo, d_hi);
                safe &= store_vt_w_col8(vt2, w2, ir, c2_lo, c2_hi, d_lo, d_hi);
                safe &= store_vt_w_col8(vt3, w3, ir, c3_lo, c3_hi, d_lo, d_hi);
                safe &= store_vt_w_col8(vt4, w4, ir, c4_lo, c4_hi, d_lo, d_hi);
                safe &= store_vt_w_col8(vt5, w5, ir, c5_lo, c5_hi, d_lo, d_hi);
            }

            let vt_cols = [vt0, vt1, vt2, vt3, vt4, vt5];
            let w_cols = [w0, w1, w2, w3, w4, w5];
            let l_cols = [l0_all, l1_all, l2_all, l3_all, l4_all, l5_all];
            for i in n8..n {
                let inv_d = inv_diag[i];
                let mut acc = [0.0_f64; 6];
                for p in j0..r {
                    let u_ip = u_data[p * u_ld + i];
                    let dj_end = (p - j0 + 1).min(6);
                    for dj in 0..dj_end {
                        acc[dj] = u_ip.mul_add(l_cols[dj][p], acc[dj]);
                    }
                }
                for dj in 0..6 {
                    let v = acc[dj];
                    let wv = inv_d * v;
                    safe &= in_safe_range(v) & in_safe_range(wv);
                    vt_cols[dj][i] = v;
                    w_cols[dj][i] = wv;
                }
            }
            safe
        },
    )
}

/// Tail strip (`1 <= W <= 5`, covering at most the final `r % 6` columns where depth `<= 5`) for
/// `(V^T, W) = (U * L_M, D^{-1} * U * L_M)`.
#[allow(
    clippy::too_many_arguments,
    reason = "Tail strip kernel keeps column-major buffers and offsets in registers."
)]
fn compute_vt_and_w_strip_tail<const W: usize>(
    u_data: &[f64],
    u_ld: usize,
    l_data: &[f64],
    l_ld: usize,
    inv_diag: &[f64],
    n: usize,
    r: usize,
    j0: usize,
    vt_strip: &mut [f64],
    w_strip: &mut [f64],
) -> bool {
    with_fma(
        #[inline(always)]
        || {
            for dj in 0..W {
                let u_col = &u_data[(j0 + dj) * u_ld..(j0 + dj) * u_ld + n];
                if !u_col.iter().fold(true, |ok, &v| ok & in_safe_range(v)) {
                    return false;
                }
            }
            let l_cols: [&[f64]; W] =
                std::array::from_fn(|dj| &l_data[(j0 + dj) * l_ld..(j0 + dj) * l_ld + r]);
            let mut safe = true;
            let n8 = n / 8 * 8;
            for ir in (0..n8).step_by(8) {
                let mut acc_lo = [[0.0_f64; 4]; W];
                let mut acc_hi = [[0.0_f64; 4]; W];
                for p in j0..r {
                    let (uc, _) = u_data[p * u_ld + ir..p * u_ld + ir + 8].as_chunks::<4>();
                    let a_lo = uc[0];
                    let a_hi = uc[1];
                    let dj_end = (p - j0 + 1).min(W);
                    for dj in 0..dj_end {
                        let c = l_cols[dj][p];
                        for lane in 0..4 {
                            acc_lo[dj][lane] = a_lo[lane].mul_add(c, acc_lo[dj][lane]);
                            acc_hi[dj][lane] = a_hi[lane].mul_add(c, acc_hi[dj][lane]);
                        }
                    }
                }
                let (dc, _) = inv_diag[ir..ir + 8].as_chunks::<4>();
                let (d_lo, d_hi) = (dc[0], dc[1]);
                for dj in 0..W {
                    let off = dj * n;
                    safe &= store_vt_w_col8(
                        &mut vt_strip[off..off + n],
                        &mut w_strip[off..off + n],
                        ir,
                        acc_lo[dj],
                        acc_hi[dj],
                        d_lo,
                        d_hi,
                    );
                }
            }
            for i in n8..n {
                let inv_d = inv_diag[i];
                let mut acc = [0.0_f64; W];
                for p in j0..r {
                    let u_ip = u_data[p * u_ld + i];
                    let dj_end = (p - j0 + 1).min(W);
                    for (dj, slot) in acc.iter_mut().enumerate().take(dj_end) {
                        *slot = u_ip.mul_add(l_cols[dj][p], *slot);
                    }
                }
                for (dj, &v) in acc.iter().enumerate() {
                    let wv = inv_d * v;
                    safe &= in_safe_range(v) & in_safe_range(wv);
                    vt_strip[dj * n + i] = v;
                    w_strip[dj * n + i] = wv;
                }
            }
            safe
        },
    )
}

#[allow(
    clippy::too_many_arguments,
    reason = "Dispatcher forwards strip buffers and dimensions directly to const-width microkernels."
)]
fn dispatch_vt_and_w_strip(
    width: usize,
    u_data: &[f64],
    u_ld: usize,
    l_data: &[f64],
    l_ld: usize,
    inv_diag: &[f64],
    n: usize,
    r: usize,
    j0: usize,
    vt_strip: &mut [f64],
    w_strip: &mut [f64],
) -> bool {
    match width {
        6 => compute_vt_and_w_strip_6(
            u_data, u_ld, l_data, l_ld, inv_diag, n, r, j0, vt_strip, w_strip,
        ),
        5 => compute_vt_and_w_strip_tail::<5>(
            u_data, u_ld, l_data, l_ld, inv_diag, n, r, j0, vt_strip, w_strip,
        ),
        4 => compute_vt_and_w_strip_tail::<4>(
            u_data, u_ld, l_data, l_ld, inv_diag, n, r, j0, vt_strip, w_strip,
        ),
        3 => compute_vt_and_w_strip_tail::<3>(
            u_data, u_ld, l_data, l_ld, inv_diag, n, r, j0, vt_strip, w_strip,
        ),
        2 => compute_vt_and_w_strip_tail::<2>(
            u_data, u_ld, l_data, l_ld, inv_diag, n, r, j0, vt_strip, w_strip,
        ),
        1 => compute_vt_and_w_strip_tail::<1>(
            u_data, u_ld, l_data, l_ld, inv_diag, n, r, j0, vt_strip, w_strip,
        ),
        _ => false,
    }
}

#[allow(
    clippy::too_many_arguments,
    reason = "Block helper forwards pre-validated column-major factor slices without heap wrappers."
)]
fn fill_vt_and_w_block(
    u_data: &[f64],
    u_ld: usize,
    l_data: &[f64],
    l_ld: usize,
    inv_diag_blk: &[f64],
    i0: usize,
    nb: usize,
    r: usize,
    vt_blk: &mut [f64],
    w_blk: &mut [f64],
) -> bool {
    const STRIP_W: usize = 6;
    let u_sub = &u_data[i0..];
    for (idx, (vt_s, w_s)) in vt_blk[..nb * r]
        .chunks_mut(STRIP_W * nb)
        .zip(w_blk[..nb * r].chunks_mut(STRIP_W * nb))
        .enumerate()
    {
        let j0 = idx * STRIP_W;
        let width = vt_s.len() / nb;
        if !dispatch_vt_and_w_strip(
            width,
            u_sub,
            u_ld,
            l_data,
            l_ld,
            inv_diag_blk,
            nb,
            r,
            j0,
            vt_s,
            w_s,
        ) {
            return false;
        }
    }
    if nb < CAP_GRAM_SAMPLE_KC {
        for j in (1..r).rev() {
            w_blk.copy_within(j * nb..(j + 1) * nb, j * CAP_GRAM_SAMPLE_KC);
        }
    }
    true
}

#[inline]
fn w_block_ref(w_blk: &[f64], nb: usize, r: usize) -> Result<MatRef<'_, f64>> {
    if nb == CAP_GRAM_SAMPLE_KC {
        MatRef::from_col_major_slice(w_blk, CAP_GRAM_SAMPLE_KC, r)
    } else {
        MatRef::from_strided_slice(w_blk, nb, r, 1, CAP_GRAM_SAMPLE_KC)
    }
}

pub(super) enum WScratch<'a> {
    ColMajor(&'a [f64]),
    Tiles(&'a [f64]),
}

/// Materialize owned 64-byte aligned column-major $W \in \mathbb{R}^{N \times r}$ from either
/// contiguous column-major scratch (`1T` `memcpy` vectorization) or fixed-stride sample-block
/// tiles (`NT` branchless loads) using uninitialized aligned allocation (`Mat::try_from_fn_with_par`,
/// zero `alloc_zeroed` page faults).
pub(super) fn materialize_w_from_scratch(
    w_src: WScratch<'_>,
    n: usize,
    r: usize,
    par: Par,
) -> Result<Mat<f64>> {
    let copy_par = if n.saturating_mul(r) < PAR_W_PACK_MIN_ELEMS {
        Par::Seq
    } else {
        par
    };
    match w_src {
        WScratch::ColMajor(w_cm) => {
            Mat::try_from_fn_with_par(n, r, copy_par, |i, j| w_cm[j * n + i])
        }
        WScratch::Tiles(w_tiles) => Mat::try_from_fn_with_par(n, r, copy_par, |i, j| {
            w_tiles
                [((i >> CAP_GRAM_KC_SHIFT) * r + j) * CAP_GRAM_SAMPLE_KC + (i & CAP_GRAM_KC_MASK)]
        }),
    }
}

fn reduce_gram_partials(s_partials: &[f64], r: usize, num_blks: usize) -> Result<Mat<f64>> {
    let blk_elems = r * r;
    let mut s = Mat::from_col_major_slice(&s_partials[..blk_elems], r, r)?;
    for blk in 1..num_blks {
        add_lower_slice_in_place(
            &mut s,
            &s_partials[blk * blk_elems..(blk + 1) * blk_elems],
            r,
        );
    }
    Ok(s)
}

/// Allocate `(w_tiles, s_partials, remaining_worker_frames)` inside `ws` for `n` samples, rank `r`,
/// and `workers` concurrent partitions (`0` heap allocations once `ws` is warmed).
fn checkout_capacitance_scratch<'a>(
    ws: &'a mut Workspace,
    n: usize,
    r: usize,
    workers: usize,
    need_vt_blk: bool,
) -> Result<(&'a mut [f64], &'a mut [f64], WorkspaceFrame<'a>, usize)> {
    let num_blks = n.div_ceil(CAP_GRAM_SAMPLE_KC);
    let kc_max = n.min(CAP_GRAM_SAMPLE_KC);
    let w_elems = num_blks
        .checked_mul(CAP_GRAM_SAMPLE_KC)
        .and_then(|rows| rows.checked_mul(r))
        .ok_or(Error::AllocationFailed {
            bytes: usize::MAX,
            align: 64,
        })?;
    let rr = r.checked_mul(r).ok_or(Error::AllocationFailed {
        bytes: usize::MAX,
        align: 64,
    })?;
    let s_elems = num_blks.checked_mul(rr).ok_or(Error::AllocationFailed {
        bytes: usize::MAX,
        align: 64,
    })?;

    let w_bytes = Workspace::bytes_for::<f64>(w_elems)?;
    let s_bytes = Workspace::bytes_for::<f64>(s_elems)?;
    let vt_bytes = if need_vt_blk {
        Workspace::bytes_for::<f64>(kc_max.saturating_mul(r))?
    } else {
        0
    };
    let gemmt_bytes = gemmt_workspace_bytes(r, kc_max, Par::Seq)?;
    let per_worker_bytes = add_ws_bytes(vt_bytes, gemmt_bytes)?;

    let mut total_bytes = add_ws_bytes(w_bytes, s_bytes)?;
    for _ in 0..workers {
        total_bytes = add_ws_bytes(total_bytes, per_worker_bytes)?;
    }

    let frame = ws.try_scope(total_bytes)?;
    let (w_tiles, frame) = frame.try_alloc::<f64>(w_elems)?;
    let (s_partials, rem_frame) = frame.try_alloc::<f64>(s_elems)?;
    Ok((w_tiles, s_partials, rem_frame, per_worker_bytes))
}

/// Fused L2-resident capacitance Gram + tiled $W = D^{-1} B^\top$ construction for
/// $H = D + \alpha B^\top B$ (`0`-ULP `1T == NT` deterministic).
///
/// Invokes `finish(s_mat, w_tiles)` only when all entries of $B$ and $W$ lie in `[2^-150, 2^150)`,
/// allowing the caller to validate `max_s_diag` and factor `Cholesky(S)` before materializing the
/// final owned `w_mat`.
pub(super) fn try_capacitance_from_b<R>(
    alpha: f64,
    b: MatRef<'_, f64>,
    inv_diag: &[f64],
    par: Par,
    ws: &mut Workspace,
    finish: impl FnOnce(Mat<f64>, WScratch<'_>) -> Result<Option<R>>,
) -> Result<Option<R>> {
    let (r, n) = b.shape();
    let num_blks = n.div_ceil(CAP_GRAM_SAMPLE_KC);
    let workers = par
        .partition_budget()
        .min(num_blks)
        .clamp(1, MAX_FACTOR_WORKERS);
    let b_cm = b.try_strided_col_major();
    let b_rm = if b_cm.is_none() {
        b.try_strided_row_major()
    } else {
        None
    };

    let (w_tiles, s_partials, mut rem_frame, per_worker_bytes) =
        checkout_capacitance_scratch(ws, n, r, workers, false)?;

    if workers <= 1 {
        let w_cm = &mut w_tiles[..n * r];
        if !fill_w_strided_from_b(b, b_cm, b_rm, inv_diag, 0, n, r, w_cm, n) {
            return Ok(None);
        }
        let w_full = MatRef::from_col_major_slice(w_cm, n, r)?;
        for (blk, s_blk) in s_partials.chunks_exact_mut(r * r).enumerate() {
            let i0 = blk * CAP_GRAM_SAMPLE_KC;
            let nb = (n - i0).min(CAP_GRAM_SAMPLE_KC);
            let s_view = MatMut::from_col_major_slice_mut(s_blk, r, r)?;
            gemmt_lower_into_with_frame(
                0.0,
                s_view,
                alpha,
                b.subcols(i0, nb)?,
                w_full.subrows(i0, nb)?,
                Par::Seq,
                rem_frame.reborrow(),
            )?;
        }
        let s_mat = reduce_gram_partials(s_partials, r, num_blks)?;
        return finish(s_mat, WScratch::ColMajor(w_cm));
    }

    let mut worker_frames: [Option<WorkspaceFrame<'_>>; MAX_FACTOR_WORKERS] =
        [const { None }; MAX_FACTOR_WORKERS];
    for slot in &mut worker_frames[..workers] {
        let (wf, tail) = rem_frame.try_split_bytes(per_worker_bytes)?;
        *slot = Some(wf);
        rem_frame = tail;
    }
    let frame_pool = Mutex::new(worker_frames[..workers].iter_mut());
    let block_queue = Mutex::new(
        w_tiles
            .chunks_exact_mut(CAP_GRAM_SAMPLE_KC * r)
            .zip(s_partials.chunks_exact_mut(r * r))
            .enumerate(),
    );
    let all_ok = AtomicBool::new(true);
    let first_err: Mutex<Option<Error>> = Mutex::new(None);

    execute_chunks(par, workers, 1, |_, _| {
        let Some(mut wf) = frame_pool
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .next()
            .and_then(Option::take)
        else {
            return;
        };
        loop {
            let next = block_queue.lock().unwrap_or_else(|e| e.into_inner()).next();
            let Some((blk, (w_blk, s_blk))) = next else {
                break;
            };
            if !all_ok.load(Ordering::Relaxed) {
                break;
            }
            let i0 = blk * CAP_GRAM_SAMPLE_KC;
            let nb = (n - i0).min(CAP_GRAM_SAMPLE_KC);
            if !fill_w_strided_from_b(
                b,
                b_cm,
                b_rm,
                &inv_diag[i0..i0 + nb],
                i0,
                nb,
                r,
                w_blk,
                CAP_GRAM_SAMPLE_KC,
            ) {
                all_ok.store(false, Ordering::Relaxed);
                break;
            }
            let res = (|| -> Result<()> {
                let s_view = MatMut::from_col_major_slice_mut(s_blk, r, r)?;
                let w_ref = w_block_ref(w_blk, nb, r)?;
                gemmt_lower_into_with_frame(
                    0.0,
                    s_view,
                    alpha,
                    b.subcols(i0, nb)?,
                    w_ref,
                    Par::Seq,
                    wf.reborrow(),
                )
            })();
            if let Err(e) = res {
                all_ok.store(false, Ordering::Relaxed);
                let mut err_slot = first_err.lock().unwrap_or_else(|p| p.into_inner());
                if err_slot.is_none() {
                    *err_slot = Some(e);
                }
                break;
            }
        }
    });

    if let Some(err) = first_err.into_inner().unwrap_or_else(|e| e.into_inner()) {
        return Err(err);
    }
    if !all_ok.into_inner() {
        return Ok(None);
    }

    let s_mat = reduce_gram_partials(s_partials, r, num_blks)?;
    finish(s_mat, WScratch::Tiles(w_tiles))
}

/// Fused L2-resident $(V^\top, W) = (U L_M, D^{-1} U L_M)$ + capacitance Gram $S_0 = V W$
/// construction for $H = D + U M U^\top$ (~50% fewer FLOPs than dense `GEMM`, zero full $N \times r$
/// $V^\top$ DRAM allocation, `0`-ULP `1T == NT` deterministic).
pub(super) fn try_capacitance_general<R>(
    u: MatRef<'_, f64>,
    l_m: MatRef<'_, f64>,
    inv_diag: &[f64],
    par: Par,
    ws: &mut Workspace,
    finish: impl FnOnce(Mat<f64>, WScratch<'_>) -> Result<Option<R>>,
) -> Result<Option<R>> {
    let (n, r) = u.shape();
    let (Some((u_data, u_ld)), Some((l_data, l_ld))) =
        (u.try_strided_col_major(), l_m.try_strided_col_major())
    else {
        return Ok(None);
    };
    if !lower_in_safe_range(l_m) {
        return Ok(None);
    }

    let num_blks = n.div_ceil(CAP_GRAM_SAMPLE_KC);
    let kc_max = n.min(CAP_GRAM_SAMPLE_KC);
    let workers = par
        .partition_budget()
        .min(num_blks)
        .clamp(1, MAX_FACTOR_WORKERS);

    let (w_tiles, s_partials, mut rem_frame, per_worker_bytes) =
        checkout_capacitance_scratch(ws, n, r, workers, true)?;

    if workers <= 1 {
        let (vt_blk, mut gemmt_frame) = rem_frame.try_alloc::<f64>(kc_max * r)?;
        for (blk, (w_blk, s_blk)) in w_tiles
            .chunks_exact_mut(CAP_GRAM_SAMPLE_KC * r)
            .zip(s_partials.chunks_exact_mut(r * r))
            .enumerate()
        {
            let i0 = blk * CAP_GRAM_SAMPLE_KC;
            let nb = (n - i0).min(CAP_GRAM_SAMPLE_KC);
            if !fill_vt_and_w_block(
                u_data,
                u_ld,
                l_data,
                l_ld,
                &inv_diag[i0..i0 + nb],
                i0,
                nb,
                r,
                vt_blk,
                w_blk,
            ) {
                return Ok(None);
            }
            let s_view = MatMut::from_col_major_slice_mut(s_blk, r, r)?;
            let vt_ref = MatRef::from_col_major_slice(&vt_blk[..nb * r], nb, r)?;
            let w_ref = w_block_ref(w_blk, nb, r)?;
            gemmt_lower_into_with_frame(
                0.0,
                s_view,
                1.0,
                vt_ref.transpose(),
                w_ref,
                Par::Seq,
                gemmt_frame.reborrow(),
            )?;
        }
    } else {
        let mut worker_frames: [Option<WorkspaceFrame<'_>>; MAX_FACTOR_WORKERS] =
            [const { None }; MAX_FACTOR_WORKERS];
        for slot in &mut worker_frames[..workers] {
            let (wf, tail) = rem_frame.try_split_bytes(per_worker_bytes)?;
            *slot = Some(wf);
            rem_frame = tail;
        }
        let frame_pool = Mutex::new(worker_frames[..workers].iter_mut());
        let block_queue = Mutex::new(
            w_tiles
                .chunks_exact_mut(CAP_GRAM_SAMPLE_KC * r)
                .zip(s_partials.chunks_exact_mut(r * r))
                .enumerate(),
        );
        let all_ok = AtomicBool::new(true);
        let first_err: Mutex<Option<Error>> = Mutex::new(None);

        execute_chunks(par, workers, 1, |_, _| {
            let Some(wf) = frame_pool
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .next()
                .and_then(Option::take)
            else {
                return;
            };
            let Ok((vt_blk, mut gemmt_frame)) = wf.try_alloc::<f64>(kc_max * r) else {
                all_ok.store(false, Ordering::Relaxed);
                return;
            };
            loop {
                let next = block_queue.lock().unwrap_or_else(|e| e.into_inner()).next();
                let Some((blk, (w_blk, s_blk))) = next else {
                    break;
                };
                if !all_ok.load(Ordering::Relaxed) {
                    break;
                }
                let i0 = blk * CAP_GRAM_SAMPLE_KC;
                let nb = (n - i0).min(CAP_GRAM_SAMPLE_KC);
                if !fill_vt_and_w_block(
                    u_data,
                    u_ld,
                    l_data,
                    l_ld,
                    &inv_diag[i0..i0 + nb],
                    i0,
                    nb,
                    r,
                    vt_blk,
                    w_blk,
                ) {
                    all_ok.store(false, Ordering::Relaxed);
                    break;
                }
                let res = (|| -> Result<()> {
                    let s_view = MatMut::from_col_major_slice_mut(s_blk, r, r)?;
                    let vt_ref = MatRef::from_col_major_slice(&vt_blk[..nb * r], nb, r)?;
                    let w_ref = w_block_ref(w_blk, nb, r)?;
                    gemmt_lower_into_with_frame(
                        0.0,
                        s_view,
                        1.0,
                        vt_ref.transpose(),
                        w_ref,
                        Par::Seq,
                        gemmt_frame.reborrow(),
                    )
                })();
                if let Err(e) = res {
                    all_ok.store(false, Ordering::Relaxed);
                    let mut err_slot = first_err.lock().unwrap_or_else(|p| p.into_inner());
                    if err_slot.is_none() {
                        *err_slot = Some(e);
                    }
                    break;
                }
            }
        });

        if let Some(err) = first_err.into_inner().unwrap_or_else(|e| e.into_inner()) {
            return Err(err);
        }
        if !all_ok.into_inner() {
            return Ok(None);
        }
    }

    let s_mat = reduce_gram_partials(s_partials, r, num_blks)?;
    finish(s_mat, WScratch::Tiles(w_tiles))
}
