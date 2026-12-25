//! Fast BLAS-3 capacitance factorization kernels for [`super::LowRankWoodbury`]:
//! - Single-pass cache-tiled `W = D^{-1} B^T` construction (`try_build_w_from_b`).
//! - Fused lower-triangular `(V^T, W) = (U * L_M, D^{-1} * U * L_M)` construction
//!   (`try_build_vt_and_w_general`, ~50% fewer FLOPs than dense `GEMM`).
//! - Deterministic sample-block-reduced capacitance Gram accumulation
//!   (`compute_capacitance_gram_lower`, `0`-ULP `1T == NT` identical).

use std::sync::{
    Mutex,
    atomic::{AtomicBool, AtomicUsize, Ordering},
};

use linearspan_blas::{blas1::with_fma, gemmt_lower_into};
use linearspan_core::{
    Error, Execution, Mat, MatMut, MatRef, Par, Result, Workspace, execute_chunks,
};

use super::in_safe_range;

/// Tile dimensions for single-pass cache-blocked `b (r x n) -> w_mat (n x r)` transpose + scaling.
#[cfg(not(miri))]
const TRANSPOSE_IB: usize = 64;
#[cfg(miri)]
const TRANSPOSE_IB: usize = 16;

#[cfg(not(miri))]
const TRANSPOSE_JB: usize = 8;
#[cfg(miri)]
const TRANSPOSE_JB: usize = 4;

/// L2-resident sample block depth (`512 * 64 * 8 = 256 KiB` per factor at `r = 64`, yielding `4`
/// balanced blocks at `N = 2000` and `10` blocks at `N = 5000`) for deterministic block-reduced
/// capacitance Gram formation `S_lower = alpha * A * W` (`0`-ULP identical across `1T == NT`).
#[cfg(not(miri))]
const CAP_GRAM_SAMPLE_KC: usize = 512;
#[cfg(miri)]
const CAP_GRAM_SAMPLE_KC: usize = 32;

fn add_lower_in_place(dst: &mut Mat<f64>, src: MatRef<'_, f64>) {
    let r = dst.nrows();
    if let (Some(d_flat), Some((s_data, s_ld))) = (
        dst.try_as_col_major_slice_mut(),
        src.try_strided_col_major(),
    ) {
        for j in 0..r {
            let d_col = &mut d_flat[j * r + j..(j + 1) * r];
            let s_col = &s_data[j * s_ld + j..j * s_ld + r];
            for (d, &s) in d_col.iter_mut().zip(s_col) {
                *d += s;
            }
        }
        return;
    }
    for j in 0..r {
        for i in j..r {
            dst[(i, j)] += src[(i, j)];
        }
    }
}

/// Compute the lower triangle of $S_0 = \alpha A W \in \mathbb{R}^{r \times r}$ for
/// $A \in \mathbb{R}^{r \times N}$ and $W \in \mathbb{R}^{N \times r}$ by reducing fixed
/// `CAP_GRAM_SAMPLE_KC` sample blocks in deterministic sequential order (`0`-ULP `1T == NT`).
pub(super) fn compute_capacitance_gram_lower(
    alpha: f64,
    a: MatRef<'_, f64>,
    w_mat: MatRef<'_, f64>,
    exec: Execution<'_>,
) -> Result<Mat<f64>> {
    let (r, n) = a.shape();
    let mut s = Mat::<f64>::try_zeros(r, r)?;
    if r == 0 || n == 0 || alpha == 0.0 {
        return Ok(s);
    }
    let num_blks = n.div_ceil(CAP_GRAM_SAMPLE_KC);
    if num_blks == 1 {
        let mut ws = Workspace::new();
        gemmt_lower_into(0.0, s.as_mut(), alpha, a, w_mat, Par::Seq, &mut ws)?;
        return Ok(s);
    }

    let workers = exec.partition_budget().min(num_blks).max(1);
    if workers <= 1 {
        let mut ws = Workspace::new();
        let nb0 = CAP_GRAM_SAMPLE_KC.min(n);
        gemmt_lower_into(
            0.0,
            s.as_mut(),
            alpha,
            a.subcols(0, nb0)?,
            w_mat.subrows(0, nb0)?,
            Par::Seq,
            &mut ws,
        )?;
        let mut s_tmp = Mat::<f64>::try_zeros(r, r)?;
        for blk in 1..num_blks {
            let i0 = blk * CAP_GRAM_SAMPLE_KC;
            let nb = (n - i0).min(CAP_GRAM_SAMPLE_KC);
            gemmt_lower_into(
                0.0,
                s_tmp.as_mut(),
                alpha,
                a.subcols(i0, nb)?,
                w_mat.subrows(i0, nb)?,
                Par::Seq,
                &mut ws,
            )?;
            add_lower_in_place(&mut s, s_tmp.as_ref());
        }
        return Ok(s);
    }

    let mut partials = Mat::<f64>::try_zeros(r, r * num_blks)?;
    let Some(part_flat) = partials.try_as_col_major_slice_mut() else {
        return Err(Error::InvalidInput {
            detail: "expected contiguous column-major partial Gram buffer".to_owned(),
        });
    };
    let blk_elems = r * r;
    let first_err: Mutex<Option<Error>> = Mutex::new(None);
    let slots: Vec<Mutex<Option<&mut [f64]>>> = part_flat
        .chunks_exact_mut(blk_elems)
        .map(|chunk| Mutex::new(Some(chunk)))
        .collect();
    let next_blk = AtomicUsize::new(0);
    execute_chunks(exec, workers, 1, |_, _| {
        let mut ws = Workspace::new();
        loop {
            let blk = next_blk.fetch_add(1, Ordering::Relaxed);
            let Some(slot) = slots.get(blk) else {
                break;
            };
            let Some(chunk) = slot.lock().unwrap_or_else(|e| e.into_inner()).take() else {
                continue;
            };
            let i0 = blk * CAP_GRAM_SAMPLE_KC;
            let nb = (n - i0).min(CAP_GRAM_SAMPLE_KC);
            let res = (|| -> Result<()> {
                let s_blk = MatMut::from_col_major_slice_mut(chunk, r, r)?;
                gemmt_lower_into(
                    0.0,
                    s_blk,
                    alpha,
                    a.subcols(i0, nb)?,
                    w_mat.subrows(i0, nb)?,
                    Par::Seq,
                    &mut ws,
                )
            })();
            if let Err(e) = res {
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
    s.as_mut().copy_from(partials.as_ref().subcols(0, r)?)?;
    for blk in 1..num_blks {
        add_lower_in_place(&mut s, partials.as_ref().subcols(blk * r, r)?);
    }
    Ok(s)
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

/// Transpose and row-scale a column chunk `j0..j0 + jb` of `w_mat` (`n x jb`, column-major) from
/// column-major `b` (`r x n`, stride `b_ld`), certifying `in_safe_range` on both `b` and `w_mat`.
fn transpose_scale_col_chunk(
    w_chunk: &mut [f64],
    n: usize,
    j0: usize,
    jb: usize,
    b_data: &[f64],
    b_ld: usize,
    inv_diag: &[f64],
) -> bool {
    with_fma(
        #[inline(always)]
        || {
            let mut safe = true;
            let jb4 = jb / 4 * 4;
            for i_base in (0..n).step_by(TRANSPOSE_IB) {
                let ib = (n - i_base).min(TRANSPOSE_IB);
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
                            let dst_off = (dj + k) * n + i0;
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
                        let dst_off = dj_tail * n + i0;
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
                        w_chunk[dj * n + i_tail] = wv;
                    }
                }
            }
            safe
        },
    )
}

/// Build column-major $W = D^{-1} B^\top \in \mathbb{R}^{N \times r}$ from $B \in \mathbb{R}^{r \times N}$
/// in a single cache-tiled pass while certifying that every entry of $B$ and $W$ lies in
/// `[2^-150, 2^150)`. Returns `Ok(None)` if any entry is non-finite or outside `[2^-150, 2^150)`.
pub(super) fn try_build_w_from_b(
    b: MatRef<'_, f64>,
    inv_diag: &[f64],
    exec: Execution<'_>,
) -> Result<Option<Mat<f64>>> {
    let (r, n) = b.shape();
    let mut w_mat = Mat::<f64>::try_zeros(n, r)?;
    let Some(w_flat) = w_mat.try_as_col_major_slice_mut() else {
        return Ok(None);
    };

    if let Some((b_data, b_ld)) = b.try_strided_col_major() {
        let num_chunks = r.div_ceil(TRANSPOSE_JB);
        let workers = exec.partition_budget().min(num_chunks).max(1);
        if workers <= 1 {
            let ok = transpose_scale_col_chunk(w_flat, n, 0, r, b_data, b_ld, inv_diag);
            return Ok(ok.then_some(w_mat));
        }
        let all_ok = AtomicBool::new(true);
        let slots: Vec<Mutex<Option<&mut [f64]>>> = w_flat
            .chunks_mut(TRANSPOSE_JB * n)
            .map(|chunk| Mutex::new(Some(chunk)))
            .collect();
        let next_chunk = AtomicUsize::new(0);
        execute_chunks(exec, workers, 1, |_, _| {
            loop {
                let chunk_idx = next_chunk.fetch_add(1, Ordering::Relaxed);
                let Some(slot) = slots.get(chunk_idx) else {
                    break;
                };
                let Some(w_chunk) = slot.lock().unwrap_or_else(|e| e.into_inner()).take() else {
                    continue;
                };
                let j0 = chunk_idx * TRANSPOSE_JB;
                let jb = w_chunk.len() / n;
                if !transpose_scale_col_chunk(w_chunk, n, j0, jb, b_data, b_ld, inv_diag) {
                    all_ok.store(false, Ordering::Relaxed);
                }
            }
        });
        return Ok(all_ok.into_inner().then_some(w_mat));
    }

    if let Some((b_data, b_rs)) = b.try_strided_row_major() {
        let ok = with_fma(
            #[inline(always)]
            || {
                let mut safe = true;
                for (j, w_col) in w_flat.chunks_exact_mut(n).enumerate() {
                    let b_row = &b_data[j * b_rs..j * b_rs + n];
                    for ((slot, &bv), &inv_d) in w_col.iter_mut().zip(b_row).zip(inv_diag) {
                        let wv = inv_d * bv;
                        safe &= in_safe_range(bv) & in_safe_range(wv);
                        *slot = wv;
                    }
                }
                safe
            },
        );
        return Ok(ok.then_some(w_mat));
    }

    let mut safe = true;
    for (j, w_col) in w_flat.chunks_exact_mut(n).enumerate() {
        for (i, (slot, &inv_d)) in w_col.iter_mut().zip(inv_diag).enumerate() {
            let bv = b[(j, i)];
            let wv = inv_d * bv;
            safe &= in_safe_range(bv) & in_safe_range(wv);
            *slot = wv;
        }
    }
    Ok(safe.then_some(w_mat))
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

                // 6 x 6 diagonal lower triangle (`p = j0 .. j0 + 6`).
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

                // Rectangular lower panel `p = (j0 + 6) .. r` — zero bounds checks!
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

/// Form $V^\top = U L_M \in \mathbb{R}^{N \times r}$ and $W = D^{-1} V^\top \in \mathbb{R}^{N \times r}$
/// in a single fused lower-triangular pass (~50% fewer FLOPs than dense `GEMM`, `0`-ULP `1T == NT`
/// deterministic). Returns `Ok(None)` if `u` is not column-major or any operand/output leaves
/// `[2^-150, 2^150)`.
pub(super) fn try_build_vt_and_w_general(
    u: MatRef<'_, f64>,
    l_m: MatRef<'_, f64>,
    inv_diag: &[f64],
    exec: Execution<'_>,
) -> Result<Option<(Mat<f64>, Mat<f64>)>> {
    let (n, r) = u.shape();
    let (Some((u_data, u_ld)), Some((l_data, l_ld))) =
        (u.try_strided_col_major(), l_m.try_strided_col_major())
    else {
        return Ok(None);
    };
    if !lower_in_safe_range(l_m) {
        return Ok(None);
    }

    let mut vt = Mat::<f64>::try_zeros(n, r)?;
    let mut w_mat = Mat::<f64>::try_zeros(n, r)?;
    let (Some(vt_flat), Some(w_flat)) = (
        vt.try_as_col_major_slice_mut(),
        w_mat.try_as_col_major_slice_mut(),
    ) else {
        return Ok(None);
    };

    const STRIP_W: usize = 6;
    let num_strips = r.div_ceil(STRIP_W);
    let workers = exec.partition_budget().min(num_strips).max(1);

    if workers <= 1 {
        for (idx, (vt_s, w_s)) in vt_flat
            .chunks_mut(STRIP_W * n)
            .zip(w_flat.chunks_mut(STRIP_W * n))
            .enumerate()
        {
            let j0 = idx * STRIP_W;
            let width = vt_s.len() / n;
            if !dispatch_vt_and_w_strip(
                width, u_data, u_ld, l_data, l_ld, inv_diag, n, r, j0, vt_s, w_s,
            ) {
                return Ok(None);
            }
        }
        return Ok(Some((vt, w_mat)));
    }

    let all_ok = AtomicBool::new(true);
    let slots: Vec<_> = vt_flat
        .chunks_mut(STRIP_W * n)
        .zip(w_flat.chunks_mut(STRIP_W * n))
        .map(|pair| Mutex::new(Some(pair)))
        .collect();
    let next_strip = AtomicUsize::new(0);
    execute_chunks(exec, workers, 1, |_, _| {
        loop {
            let idx = next_strip.fetch_add(1, Ordering::Relaxed);
            let Some(slot) = slots.get(idx) else {
                break;
            };
            let Some((vt_s, w_s)) = slot.lock().unwrap_or_else(|e| e.into_inner()).take() else {
                continue;
            };
            let j0 = idx * STRIP_W;
            let width = vt_s.len() / n;
            if !dispatch_vt_and_w_strip(
                width, u_data, u_ld, l_data, l_ld, inv_diag, n, r, j0, vt_s, w_s,
            ) {
                all_ok.store(false, Ordering::Relaxed);
            }
        }
    });
    Ok(all_ok.into_inner().then_some((vt, w_mat)))
}
