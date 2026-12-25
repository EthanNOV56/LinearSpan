//! Left-looking dense frontal BLAS-3 numeric factorization, recursive diagonally-dominant
//! trapezoidal Cholesky, `PivotProbe` / CRT minor certification, and exact-CSC extraction for
//! relaxed supernodal [`super::SparseCholesky`].

use linearspan_blas::blas3::{
    gemm_into_with_frame, gemmt_lower_into_with_frame, syrk_lower_into_with_frame,
    trsm_lower_t_right_in_place,
};
use linearspan_core::minor::{CertifiedColumn, PivotProbe};
use linearspan_core::norm::scale_by_pow2_exp;
use linearspan_core::{Error, MatMut, MatRef, Par, Result, Workspace, WorkspaceFrame};

use crate::neumaier_add;

use super::symbolic::{
    CONTRIB_STRIP_NB, ExtractRun, SupernodalSymbolic, SymbolicInner, sn_off_rows,
};

/// Leaf threshold for recursive trapezoidal Cholesky on strictly diagonally dominant wide
/// supernodes (`32 <= 64`, so leaf `trsm_lower_t_right_in_place` uses 0 workspace bytes).
const DOM_LEAF_NB: usize = 32;

/// Panel block width inside general (non-diagonally-dominant) wide supernodes (`48 <= 64`).
const SUPER_NB: usize = 48;

/// Minimum FMA work `p * p_1 * n_d` before dispatching a `n_d >= 5` frontal Schur update to BLAS-3.
const BLAS3_UPDATE_MIN_FMAS: usize = 512;

/// Scatter-subtract `contrib_slice` (`p × p1` column-major) into `l_s` (`h_s`-strided columns at
/// strictly increasing local column indices `rel_rows[0..p1]`), unrolling 4 disjoint target columns
/// at a time via `split_at_mut` so `rel_rows` is loaded once per 4 columns in `#![forbid(unsafe_code)]`.
#[inline]
fn scatter_subtract_contrib(
    l_s: &mut [f64],
    h_s: usize,
    rel_rows: &[u32],
    p1: usize,
    p: usize,
    contrib_slice: &[f64],
) {
    let mut cj = 0_usize;
    while cj + 4 <= p1 {
        let c0 = rel_rows[cj] as usize;
        let c1 = rel_rows[cj + 1] as usize;
        let c2 = rel_rows[cj + 2] as usize;
        let c3 = rel_rows[cj + 3] as usize;

        let (part0, rest1) = l_s.split_at_mut(c1 * h_s);
        let (part1, rest2) = rest1.split_at_mut((c2 - c1) * h_s);
        let (part2, rest3) = rest2.split_at_mut((c3 - c2) * h_s);

        let d0 = &mut part0[c0 * h_s..(c0 + 1) * h_s];
        let d1 = &mut part1[..h_s];
        let d2 = &mut part2[..h_s];
        let d3 = &mut rest3[..h_s];

        let s0 = &contrib_slice[cj * p..(cj + 1) * p];
        let s1 = &contrib_slice[(cj + 1) * p..(cj + 2) * p];
        let s2 = &contrib_slice[(cj + 2) * p..(cj + 3) * p];
        let s3 = &contrib_slice[(cj + 3) * p..(cj + 4) * p];

        // Triangular top 4 rows `cj .. cj + 4`:
        d0[rel_rows[cj] as usize] -= s0[cj];
        let r1 = rel_rows[cj + 1] as usize;
        d0[r1] -= s0[cj + 1];
        d1[r1] -= s1[cj + 1];
        let r2 = rel_rows[cj + 2] as usize;
        d0[r2] -= s0[cj + 2];
        d1[r2] -= s1[cj + 2];
        d2[r2] -= s2[cj + 2];
        let r3 = rel_rows[cj + 3] as usize;
        d0[r3] -= s0[cj + 3];
        d1[r3] -= s1[cj + 3];
        d2[r3] -= s2[cj + 3];
        d3[r3] -= s3[cj + 3];

        // Shared rectangular body `cj + 4 .. p`: one `rel_rows[i]` load updates all 4 columns!
        for i in (cj + 4)..p {
            let r_loc = rel_rows[i] as usize;
            d0[r_loc] -= s0[i];
            d1[r_loc] -= s1[i];
            d2[r_loc] -= s2[i];
            d3[r_loc] -= s3[i];
        }
        cj += 4;
    }

    while cj < p1 {
        let c_loc = rel_rows[cj] as usize;
        let dst_col = &mut l_s[c_loc * h_s..(c_loc + 1) * h_s];
        let src_col = &contrib_slice[cj * p..(cj + 1) * p];
        for (&r_loc, &val) in rel_rows[cj..p].iter().zip(&src_col[cj..p]) {
            dst_col[r_loc as usize] -= val;
        }
        cj += 1;
    }
}

/// Apply descendant supernode `d`'s compact `m_d × n_d` off-diagonal Schur-complement update to
/// ancestor supernode `s`'s panel `l_s`, strip-mining non-contiguous contributions in
/// `CONTRIB_STRIP_NB = 64` column strips so `contrib_buf` remains L2-cache resident.
#[allow(
    clippy::too_many_arguments,
    reason = "hot frontal assembly helper borrows disjoint supernode slices and pre-allocated workspace buffers"
)]
#[inline]
fn apply_descendant_update(
    u_col_base: &[f64],
    m_d: usize,
    n_d: usize,
    k1: usize,
    p1: usize,
    p2: usize,
    l_s: &mut [f64],
    h_s: usize,
    rel_rows: &[u32],
    contrib_buf: &mut [f64],
    mut blas_frame: WorkspaceFrame<'_>,
) -> Result<()> {
    let p = p1 + p2;

    if n_d == 1 {
        let u_col = &u_col_base[k1..k1 + p];
        for cj in 0..p1 {
            let u_j = u_col[cj];
            if u_j == 0.0 {
                continue;
            }
            let c_loc = rel_rows[cj] as usize;
            let dst_col = &mut l_s[c_loc * h_s..(c_loc + 1) * h_s];
            for (&r_loc, &u_i) in rel_rows[cj..p].iter().zip(&u_col[cj..p]) {
                let slot = &mut dst_col[r_loc as usize];
                *slot = (-u_i).mul_add(u_j, *slot);
            }
        }
        return Ok(());
    }
    if n_d == 2 {
        let u_c0 = &u_col_base[k1..k1 + p];
        let u_c1 = &u_col_base[m_d + k1..m_d + k1 + p];
        for cj in 0..p1 {
            let (u_j0, u_j1) = (u_c0[cj], u_c1[cj]);
            if u_j0 == 0.0 && u_j1 == 0.0 {
                continue;
            }
            let c_loc = rel_rows[cj] as usize;
            let dst_col = &mut l_s[c_loc * h_s..(c_loc + 1) * h_s];
            for ((&r_loc, &u_i0), &u_i1) in
                rel_rows[cj..p].iter().zip(&u_c0[cj..p]).zip(&u_c1[cj..p])
            {
                let slot = &mut dst_col[r_loc as usize];
                let t = (-u_i0).mul_add(u_j0, *slot);
                *slot = (-u_i1).mul_add(u_j1, t);
            }
        }
        return Ok(());
    }
    if n_d == 3 {
        let u_c0 = &u_col_base[k1..k1 + p];
        let u_c1 = &u_col_base[m_d + k1..m_d + k1 + p];
        let u_c2 = &u_col_base[2 * m_d + k1..2 * m_d + k1 + p];
        for cj in 0..p1 {
            let (u_j0, u_j1, u_j2) = (u_c0[cj], u_c1[cj], u_c2[cj]);
            if u_j0 == 0.0 && u_j1 == 0.0 && u_j2 == 0.0 {
                continue;
            }
            let c_loc = rel_rows[cj] as usize;
            let dst_col = &mut l_s[c_loc * h_s..(c_loc + 1) * h_s];
            for i in cj..p {
                let slot = &mut dst_col[rel_rows[i] as usize];
                let t0 = (-u_c0[i]).mul_add(u_j0, *slot);
                let t1 = (-u_c1[i]).mul_add(u_j1, t0);
                *slot = (-u_c2[i]).mul_add(u_j2, t1);
            }
        }
        return Ok(());
    }
    if n_d == 4 {
        let u_c0 = &u_col_base[k1..k1 + p];
        let u_c1 = &u_col_base[m_d + k1..m_d + k1 + p];
        let u_c2 = &u_col_base[2 * m_d + k1..2 * m_d + k1 + p];
        let u_c3 = &u_col_base[3 * m_d + k1..3 * m_d + k1 + p];
        for cj in 0..p1 {
            let (u_j0, u_j1, u_j2, u_j3) = (u_c0[cj], u_c1[cj], u_c2[cj], u_c3[cj]);
            let c_loc = rel_rows[cj] as usize;
            let dst_col = &mut l_s[c_loc * h_s..(c_loc + 1) * h_s];
            for i in cj..p {
                let slot = &mut dst_col[rel_rows[i] as usize];
                let t0 = (-u_c0[i]).mul_add(u_j0, *slot);
                let t1 = (-u_c1[i]).mul_add(u_j1, t0);
                let t2 = (-u_c2[i]).mul_add(u_j2, t1);
                *slot = (-u_c3[i]).mul_add(u_j3, t2);
            }
        }
        return Ok(());
    }
    if p.saturating_mul(p1).saturating_mul(n_d) < BLAS3_UPDATE_MIN_FMAS {
        for col_d in 0..n_d {
            let u_col = &u_col_base[col_d * m_d + k1..col_d * m_d + k1 + p];
            for cj in 0..p1 {
                let u_j = u_col[cj];
                if u_j == 0.0 {
                    continue;
                }
                let c_loc = rel_rows[cj] as usize;
                let dst_col = &mut l_s[c_loc * h_s..(c_loc + 1) * h_s];
                for (&r_loc, &u_i) in rel_rows[cj..p].iter().zip(&u_col[cj..p]) {
                    let slot = &mut dst_col[r_loc as usize];
                    *slot = (-u_i).mul_add(u_j, *slot);
                }
            }
        }
        return Ok(());
    }

    let u_full = MatRef::from_strided_slice(&u_col_base[k1..], p, n_d, 1, m_d)?;
    let u1 = u_full.subrows(0, p1)?;

    let c0 = rel_rows[0] as usize;
    let cols_contiguous = (rel_rows[p1 - 1] as usize) - c0 + 1 == p1;
    if cols_contiguous {
        {
            let mut l_s_mat = MatMut::from_col_major_slice_mut(l_s, h_s, l_s.len() / h_s)?;
            let c11_dst = l_s_mat.reborrow_mut().submatrix_mut(c0, c0, p1, p1)?;
            gemmt_lower_into_with_frame(
                1.0,
                c11_dst,
                -1.0,
                u1,
                u1.transpose(),
                Par::Seq,
                blas_frame.reborrow(),
            )?;

            if p2 == 0 {
                return Ok(());
            }
            let r0 = rel_rows[p1] as usize;
            let bot_contiguous = (rel_rows[p - 1] as usize) - r0 + 1 == p2;
            if bot_contiguous {
                let u2 = u_full.subrows(p1, p2)?;
                let c21_dst = l_s_mat.submatrix_mut(r0, c0, p2, p1)?;
                return gemm_into_with_frame(
                    1.0,
                    c21_dst,
                    -1.0,
                    u2,
                    u1.transpose(),
                    Par::Seq,
                    blas_frame,
                );
            }
        }

        let u2 = u_full.subrows(p1, p2)?;
        let bot_rel = &rel_rows[p1..p];
        let mut c_off = 0_usize;
        while c_off < p1 {
            let cb = (p1 - c_off).min(CONTRIB_STRIP_NB);
            let u1_strip = u1.subrows(c_off, cb)?;
            let contrib_slice = &mut contrib_buf[..p2 * cb];
            {
                let c21_tmp = MatMut::from_col_major_slice_mut(contrib_slice, p2, cb)?;
                gemm_into_with_frame(
                    0.0,
                    c21_tmp,
                    1.0,
                    u2,
                    u1_strip.transpose(),
                    Par::Seq,
                    blas_frame.reborrow(),
                )?;
            }
            for cj in 0..cb {
                let dst_col = &mut l_s[(c0 + c_off + cj) * h_s..(c0 + c_off + cj + 1) * h_s];
                let src_col = &contrib_slice[cj * p2..(cj + 1) * p2];
                for (&r_loc, &val) in bot_rel.iter().zip(src_col) {
                    dst_col[r_loc as usize] -= val;
                }
            }
            c_off += cb;
        }
        return Ok(());
    }

    let mut c_off = 0_usize;
    while c_off < p1 {
        let cb = (p1 - c_off).min(CONTRIB_STRIP_NB);
        let p_rem = p - c_off;
        let p2_rem = p_rem - cb;
        let u_rem = u_full.subrows(c_off, p_rem)?;
        let u1_strip = u_rem.subrows(0, cb)?;
        let contrib_slice = &mut contrib_buf[..p_rem * cb];

        if cb < SUPER_NB && p2_rem > 0 {
            let contrib_mat = MatMut::from_col_major_slice_mut(contrib_slice, p_rem, cb)?;
            gemm_into_with_frame(
                0.0,
                contrib_mat,
                1.0,
                u_rem,
                u1_strip.transpose(),
                Par::Seq,
                blas_frame.reborrow(),
            )?;
        } else {
            let mut contrib_mat = MatMut::from_col_major_slice_mut(contrib_slice, p_rem, cb)?;
            let c11_tmp = contrib_mat.reborrow_mut().subrows_mut(0, cb)?;
            gemmt_lower_into_with_frame(
                0.0,
                c11_tmp,
                1.0,
                u1_strip,
                u1_strip.transpose(),
                Par::Seq,
                blas_frame.reborrow(),
            )?;
            if p2_rem > 0 {
                let u2_rem = u_rem.subrows(cb, p2_rem)?;
                let c21_tmp = contrib_mat.subrows_mut(cb, p2_rem)?;
                gemm_into_with_frame(
                    0.0,
                    c21_tmp,
                    1.0,
                    u2_rem,
                    u1_strip.transpose(),
                    Par::Seq,
                    blas_frame.reborrow(),
                )?;
            }
        }

        scatter_subtract_contrib(l_s, h_s, &rel_rows[c_off..p], cb, p_rem, contrib_slice);
        c_off += cb;
    }
    Ok(())
}

/// Look up an already-extracted exact CSC factor entry $L_{i, j}$ (`i >= j, j < s0`) from
/// `l_values` on the cold `PivotProbe::verify` certification path.
#[cold]
fn lookup_exact_l_entry(sym: &SymbolicInner, l_values: &[f64], i: usize, j: usize) -> f64 {
    if i < j {
        return 0.0;
    }
    let col_len = sym.l_col_ptr[j + 1] - sym.l_col_ptr[j];
    let r_start = sym.row_starts[j];
    let rows = &sym.l_row_idx[r_start..r_start + col_len];
    let Ok(off) = rows.binary_search(&i) else {
        return 0.0;
    };
    l_values[sym.l_col_ptr[j] + off]
}

/// Certify strict diagonal dominance of the scaled symmetric matrix $C = P D A D P^\top$ from its
/// lower-triangle entries in $O(n + \operatorname{nnz}(A))$ time using `radii` scratch.
pub(crate) fn certify_scaled_diag_dominant(
    n: usize,
    c_col_ptr: &[usize],
    c_row_idx: &[usize],
    c_values: &[f64],
    orig_diag: &[f64],
    radii: &mut [f64],
) -> bool {
    if n > (1 << 20) {
        return false;
    }
    let min_diag = scale_by_pow2_exp(1.0, -128);
    let max_val = scale_by_pow2_exp(1.0, 128);
    let min_off = scale_by_pow2_exp(1.0, -256);

    for &d in &orig_diag[..n] {
        if !(min_diag..=max_val).contains(&d) {
            return false;
        }
    }
    radii[..n].fill(0.0);
    for col in 0..n {
        for pos in c_col_ptr[col]..c_col_ptr[col + 1] {
            let row = c_row_idx[pos];
            if row != col {
                let v = c_values[pos].abs();
                if v != 0.0 && !(min_off..=max_val).contains(&v) {
                    return false;
                }
                radii[col] += v;
                radii[row] += v;
            }
        }
    }
    let margin = 1.0 - (1.0 / 65_536.0);
    for k in 0..n {
        let bound = orig_diag[k] * margin;
        if !radii[k].is_finite() || radii[k] > bound {
            return false;
        }
    }
    true
}

/// Recursive cache-oblivious BLAS-3 trapezoidal Cholesky on a strictly diagonally dominant wide
/// supernode panel (`h × w`, `h >= w`, column-major with leading dimension `ld`).
#[allow(
    clippy::too_many_arguments,
    reason = "recursive trapezoidal Cholesky carries column-major base slice, leading dimension, and subpanel offsets"
)]
fn factor_dom_trapezoid_recursive(
    l_s: &mut [f64],
    ld: usize,
    row_off: usize,
    col_off: usize,
    h: usize,
    w: usize,
    s0_col: usize,
    sum_ln_diag: &mut f64,
    comp_ln_diag: &mut f64,
    mut blas_frame: WorkspaceFrame<'_>,
) -> Result<()> {
    if w == 0 {
        return Ok(());
    }
    if w <= DOM_LEAF_NB {
        let mut diag_tile = [0.0_f64; DOM_LEAF_NB * DOM_LEAF_NB];
        let sub_data = &mut l_s[col_off * ld..];
        for c in 0..w {
            for prev in 0..c {
                let l_cp = sub_data[prev * ld + row_off + c];
                if l_cp != 0.0 {
                    let (left_p, right_p) = sub_data.split_at_mut(c * ld);
                    let src_prev = &left_p[prev * ld + row_off + c..prev * ld + row_off + w];
                    let dst_cur = &mut right_p[row_off + c..row_off + w];
                    for (dst, &src) in dst_cur.iter_mut().zip(src_prev) {
                        *dst = (-l_cp).mul_add(src, *dst);
                    }
                }
            }
            let d = sub_data[c * ld + row_off + c];
            if !(d > 0.0 && d.is_finite()) {
                return Err(Error::NotPositiveDefinite {
                    pivot_index: s0_col + c,
                    pivot_value: d,
                });
            }
            let l_kk = d.sqrt();
            sub_data[c * ld + row_off + c] = l_kk;
            let inv = 1.0 / l_kk;
            for val in &mut sub_data[c * ld + row_off + c + 1..c * ld + row_off + w] {
                *val *= inv;
            }
            neumaier_add(sum_ln_diag, comp_ln_diag, l_kk.ln());
            diag_tile[c * w..c * w + c].fill(0.0);
            diag_tile[c * w + c..(c + 1) * w]
                .copy_from_slice(&sub_data[c * ld + row_off + c..c * ld + row_off + w]);
        }
        if h > w {
            let l_diag = MatRef::from_col_major_slice(&diag_tile[..w * w], w, w)?;
            let l_below =
                MatMut::from_strided_slice_mut(&mut sub_data[row_off + w..], h - w, w, 1, ld)?;
            trsm_lower_t_right_in_place(l_diag, l_below, Par::Seq, &mut Workspace::new())?;
        }
        return Ok(());
    }

    let half = w / 2;
    let n1 = if half >= 24 {
        (half / 24) * 24
    } else {
        (half / 8).max(1) * 8
    };
    let n2 = w - n1;
    let m_off = h - w;

    factor_dom_trapezoid_recursive(
        l_s,
        ld,
        row_off,
        col_off,
        h,
        n1,
        s0_col,
        sum_ln_diag,
        comp_ln_diag,
        blas_frame.reborrow(),
    )?;

    {
        let (left_slice, right_slice) = l_s.split_at_mut((col_off + n1) * ld);
        let left_base = &left_slice[col_off * ld..];
        let l21 = MatRef::from_strided_slice(&left_base[row_off + n1..], n2, n1, 1, ld)?;
        let a22 = MatMut::from_strided_slice_mut(&mut right_slice[row_off + n1..], n2, n2, 1, ld)?;
        if n2 <= 72 {
            gemmt_lower_into_with_frame(
                1.0,
                a22,
                -1.0,
                l21,
                l21.transpose(),
                Par::Seq,
                blas_frame.reborrow(),
            )?;
        } else {
            syrk_lower_into_with_frame(1.0, a22, -1.0, l21, Par::Seq, blas_frame.reborrow())?;
        }
        if m_off > 0 {
            let l31 = MatRef::from_strided_slice(&left_base[row_off + w..], m_off, n1, 1, ld)?;
            let a32 =
                MatMut::from_strided_slice_mut(&mut right_slice[row_off + w..], m_off, n2, 1, ld)?;
            gemm_into_with_frame(
                1.0,
                a32,
                -1.0,
                l31,
                l21.transpose(),
                Par::Seq,
                blas_frame.reborrow(),
            )?;
        }
    }

    factor_dom_trapezoid_recursive(
        l_s,
        ld,
        row_off + n1,
        col_off + n1,
        n2 + m_off,
        n2,
        s0_col + n1,
        sum_ln_diag,
        comp_ln_diag,
        blas_frame,
    )
}

/// Construct a concrete witness vector $v \in \mathbb{R}^{k+1}$ ($v_k = 1$) via backward
/// substitution $\tilde{L}_{0..k, 0..k}^\top v_{0..k} = -\tilde{L}_{k, 0..k}^\top$ and certify
/// $v^\top C_{0..=k, 0..=k} v < 0$ directly on the original scaled matrix $C$ with a rigorous
/// Higham §3.1 floating-point rounding bound when a large (`> MAX_ORDER`) connected component
/// exceeds the CRT minor budget.
#[cold]
fn certify_indefinite_witness(
    sym: &SymbolicInner,
    l_values_before: &[f64],
    l_s: &[f64],
    s0: usize,
    h_s: usize,
    k: usize,
    c_values: &[f64],
) -> bool {
    let Ok(mut v) = crate::filled_vec(k + 1, 0.0_f64) else {
        return false;
    };
    v[k] = 1.0;

    let col_k = k - s0;
    for c in (0..col_k).rev() {
        let j = s0 + c;
        let col_slice = &l_s[c * h_s..(c + 1) * h_s];
        let l_jj = col_slice[c];
        if !l_jj.is_finite() || l_jj <= 0.0 {
            return false;
        }
        let mut sum = 0.0_f64;
        for r in (c + 1)..=col_k {
            sum = col_slice[r].mul_add(v[s0 + r], sum);
        }
        if !sum.is_finite() {
            return false;
        }
        v[j] = -sum / l_jj;
        if !v[j].is_finite() {
            return false;
        }
    }

    for j in (0..s0).rev() {
        let start = sym.l_col_ptr[j];
        let col_len = sym.l_col_ptr[j + 1] - start;
        let vals = &l_values_before[start..start + col_len];
        let rows = &sym.l_row_idx[sym.row_starts[j]..sym.row_starts[j] + col_len];
        let l_jj = vals[0];
        if !l_jj.is_finite() || l_jj <= 0.0 {
            return false;
        }
        let mut sum = 0.0_f64;
        for (&r, &l_rj) in rows[1..].iter().zip(&vals[1..]) {
            if r > k {
                break;
            }
            sum = l_rj.mul_add(v[r], sum);
        }
        if !sum.is_finite() {
            return false;
        }
        v[j] = -sum / l_jj;
        if !v[j].is_finite() {
            return false;
        }
    }

    let mut sum_q = 0.0_f64;
    let mut comp_q = 0.0_f64;
    let mut abs_sum = 0.0_f64;
    let mut terms = 0_usize;
    for lo in 0..=k {
        let v_lo = v[lo];
        if v_lo == 0.0 {
            continue;
        }
        for pos in sym.c_col_ptr[lo]..sym.c_col_ptr[lo + 1] {
            let hi = sym.c_row_idx[pos];
            if hi > k {
                continue;
            }
            let v_hi = v[hi];
            if v_hi == 0.0 {
                continue;
            }
            let coeff = if hi == lo {
                c_values[pos]
            } else {
                2.0 * c_values[pos]
            };
            let term = coeff * (v_lo * v_hi);
            neumaier_add(&mut sum_q, &mut comp_q, term);
            abs_sum += term.abs();
            terms += 1;
        }
    }
    let q = sum_q + comp_q;
    let err_bound = (terms.saturating_add(4) as f64) * f64::EPSILON * abs_sum;
    q.is_finite() && err_bound.is_finite() && q < -err_bound
}

/// Cold certification handler when a pivot triggers `PivotProbe::suspect()`.
#[cold]
#[allow(
    clippy::too_many_arguments,
    reason = "cold minor-certification helper inspects original CSC and partial supernodal buffers"
)]
fn verify_suspect_supernode_pivot(
    sym: &SymbolicInner,
    l_values_before: &[f64],
    l_s: &[f64],
    s0: usize,
    s1: usize,
    n_s: usize,
    h_s: usize,
    r_s_slice: &[usize],
    k: usize,
    d: f64,
    diag_k: f64,
    l_kk: f64,
    check_pivot: f64,
    scaled: bool,
    scale_exps: &[i32],
    c_values: &[f64],
    base_probe: PivotProbe,
    state: &mut PivotProbe,
) -> Result<Option<CertifiedColumn>> {
    let get = |i: usize, j: usize| {
        let (hi, lo) = (i.max(j), i.min(j));
        (sym.c_col_ptr[lo]..sym.c_col_ptr[lo + 1])
            .find(|&pos| sym.c_row_idx[pos] == hi)
            .map_or(0.0, |pos| c_values[pos])
    };
    let factor_lookup = |ri: usize, cj: usize| -> f64 {
        if cj < s0 {
            lookup_exact_l_entry(sym, l_values_before, ri, cj)
        } else {
            let loc_c = cj - s0;
            let loc_r = if ri < s1 {
                ri - s0
            } else {
                let Ok(off) = r_s_slice.binary_search(&ri) else {
                    return 0.0;
                };
                n_s + off
            };
            l_s[loc_c * h_s + loc_r]
        }
    };
    let unscale_neg_pivot = || {
        let exp_orig = if scaled {
            scale_exps.get(sym.perm[k]).copied().unwrap_or(0)
        } else {
            0
        };
        let unscaled = scale_by_pow2_exp(d, -2 * exp_orig);
        if unscaled.is_finite() && unscaled <= 0.0 {
            unscaled
        } else {
            d.min(0.0)
        }
    };
    let cert = state.verify(k, l_kk, get, factor_lookup).map_err(|err| {
        if (d < 0.0 && matches!(err, Error::NotPositiveDefinite { .. }))
            || (d <= 0.0
                && matches!(err, Error::NumericalInstability { .. })
                && certify_indefinite_witness(sym, l_values_before, l_s, s0, h_s, k, c_values))
        {
            Error::NotPositiveDefinite {
                pivot_index: k,
                pivot_value: unscale_neg_pivot(),
            }
        } else {
            err
        }
    })?;
    if cert.is_none() && d > 0.0 && check_pivot == 0.0 {
        *state = base_probe;
        state.finish(diag_k, l_kk);
    }
    Ok(cert)
}

/// Extract exact structural Cholesky entries of supernode `s` directly from L1/L2-hot `l_s` into
/// `l_values`.
#[inline]
fn extract_supernode_to_exact_csc(
    sym: &SymbolicInner,
    runs: &[ExtractRun],
    extract_rel_rows: &[u32],
    s0: usize,
    h_s: usize,
    l_s: &[f64],
    l_values: &mut [f64],
) {
    for run in runs {
        let f0 = run.f_start as usize;
        let f1 = run.f_end as usize;

        if run.tail_contiguous {
            for j in f0..f1 {
                let loc_c = j - s0;
                let col_len = sym.l_col_ptr[j + 1] - sym.l_col_ptr[j];
                let src_start = loc_c * h_s + loc_c;
                l_values[sym.l_col_ptr[j]..sym.l_col_ptr[j + 1]]
                    .copy_from_slice(&l_s[src_start..src_start + col_len]);
            }
        } else {
            let rel_off = run.rel_offset as usize;
            let rel_len = run.rel_len as usize;
            let rel_slice = &extract_rel_rows[rel_off..rel_off + rel_len];
            for j in f0..f1 {
                let loc_c = j - s0;
                let sn_col = &l_s[loc_c * h_s..(loc_c + 1) * h_s];
                let dst_start = sym.l_col_ptr[j];
                let diag_band = f1 - j;
                l_values[dst_start..dst_start + diag_band]
                    .copy_from_slice(&sn_col[loc_c..loc_c + diag_band]);
                let dst_tail = &mut l_values[dst_start + diag_band..sym.l_col_ptr[j + 1]];
                for (dst, &r_loc) in dst_tail.iter_mut().zip(rel_slice) {
                    *dst = sn_col[r_loc as usize];
                }
            }
        }
    }
}

/// Execute left-looking supernodal BLAS-3 numeric Cholesky factorization using an L2/L3-hot
/// `front_buf`, a compact multifrontal `l21_buf` stack, and immediate per-supernode extraction
/// into exact `l_values` with strictly zero heap allocations.
#[allow(
    clippy::too_many_arguments,
    reason = "numeric supernodal driver borrows disjoint factor and pre-allocated workspace slices directly inside with_fma"
)]
pub(crate) fn factor_supernodal(
    sym: &SymbolicInner,
    sn: &SupernodalSymbolic,
    l_values: &mut [f64],
    fused: &mut bool,
    scaled: bool,
    scale_exps: &[i32],
    probes: &mut [PivotProbe],
    c_values: &[f64],
    orig_diag: &[f64],
    front_buf: &mut [f64],
    l21_buf: &mut [f64],
    contrib_buf: &mut [f64],
    row_map: &mut [u32],
    rel_rows: &mut [u32],
    desc_meta: &mut [u32],
    mut blas_frame: WorkspaceFrame<'_>,
) -> Result<f64> {
    let n = sym.n;
    let n_super = sn.n_super;
    if n == 0 {
        return Ok(0.0);
    }

    let (desc_head, rest_meta) = desc_meta.split_at_mut(n_super);
    let (desc_next, next_row_pos) = rest_meta.split_at_mut(n_super);
    desc_head.fill(u32::MAX);
    desc_next.fill(u32::MAX);
    next_row_pos.fill(0);

    let mut sum_ln_diag = 0.0_f64;
    let mut comp_ln_diag = 0.0_f64;
    let relative_roundoff = n.max(4) as f64 * f64::EPSILON;
    let mut empty_ws = Workspace::new();
    let mut diag_tile = [0.0_f64; SUPER_NB * SUPER_NB];
    let diag_dominant = certify_scaled_diag_dominant(
        n,
        &sym.c_col_ptr,
        &sym.c_row_idx,
        c_values,
        orig_diag,
        &mut l_values[..n],
    );
    if !diag_dominant {
        probes.fill(PivotProbe::default());
    }

    for s in 0..n_super {
        let s0 = sn.sn_col_ptr[s];
        let s1 = sn.sn_col_ptr[s + 1];
        let n_s = s1 - s0;
        let r_s_slice = sn_off_rows(&sym.row_starts, &sym.l_col_ptr, &sym.l_row_idx, s1);
        let m_s = r_s_slice.len();
        let h_s = n_s + m_s;

        let l_s = &mut front_buf[..h_s * n_s];
        l_s.fill(0.0);

        let c_range = sym.c_col_ptr[s0]..sym.c_col_ptr[s1];
        for (&dst_off, &val) in sn.sn_init_off[c_range.clone()]
            .iter()
            .zip(&c_values[c_range])
        {
            l_s[dst_off as usize] = val;
        }

        let mut d_cur = desc_head[s];
        if d_cur != u32::MAX {
            for (idx, &r) in r_s_slice.iter().enumerate() {
                row_map[r] = (n_s + idx) as u32;
            }
            while d_cur != u32::MAX {
                let d = d_cur as usize;
                let next_d = desc_next[d];

                let d1 = sn.sn_col_ptr[d + 1];
                let n_d = d1 - sn.sn_col_ptr[d];
                let r_d_slice = sn_off_rows(&sym.row_starts, &sym.l_col_ptr, &sym.l_row_idx, d1);
                let m_d = r_d_slice.len();

                let k1 = next_row_pos[d] as usize;
                let mut k2 = k1 + 1;
                while k2 < m_d && r_d_slice[k2] < s1 {
                    k2 += 1;
                }
                let p1 = k2 - k1;
                let p2 = m_d - k2;
                let p = p1 + p2;

                for (i, &r) in r_d_slice[k1..k2].iter().enumerate() {
                    rel_rows[i] = (r - s0) as u32;
                }
                for (i, &r) in r_d_slice[k2..m_d].iter().enumerate() {
                    rel_rows[p1 + i] = row_map[r];
                }

                let l21_base = sn.sn_l21_offset[d];
                let u_col_base = &l21_buf[l21_base..l21_base + m_d * n_d];
                apply_descendant_update(
                    u_col_base,
                    m_d,
                    n_d,
                    k1,
                    p1,
                    p2,
                    l_s,
                    h_s,
                    &rel_rows[..p],
                    contrib_buf,
                    blas_frame.reborrow(),
                )?;

                next_row_pos[d] = k2 as u32;
                if k2 < m_d {
                    let next_s = sn.col_to_sn[r_d_slice[k2]] as usize;
                    desc_next[d] = desc_head[next_s];
                    desc_head[next_s] = d as u32;
                }
                d_cur = next_d;
            }
        }

        if diag_dominant && n_s <= 8 {
            for col in 0..n_s {
                for prev in 0..col {
                    let l_cp = l_s[prev * h_s + col];
                    if l_cp != 0.0 {
                        let (left_part, right_part) = l_s.split_at_mut(col * h_s);
                        let src_prev = &left_part[prev * h_s + col..prev * h_s + h_s];
                        let dst_cur = &mut right_part[col..h_s];
                        for (dst, &src) in dst_cur.iter_mut().zip(src_prev) {
                            *dst = (-l_cp).mul_add(src, *dst);
                        }
                    }
                }
                let d = l_s[col * h_s + col];
                if !(d > 0.0 && d.is_finite()) {
                    return Err(Error::NotPositiveDefinite {
                        pivot_index: s0 + col,
                        pivot_value: d,
                    });
                }
                let l_kk = d.sqrt();
                l_s[col * h_s + col] = l_kk;
                let inv = 1.0 / l_kk;
                for val in &mut l_s[col * h_s + col + 1..(col + 1) * h_s] {
                    *val *= inv;
                }
                neumaier_add(&mut sum_ln_diag, &mut comp_ln_diag, l_kk.ln());
            }
        } else if diag_dominant {
            factor_dom_trapezoid_recursive(
                l_s,
                h_s,
                0,
                0,
                h_s,
                n_s,
                s0,
                &mut sum_ln_diag,
                &mut comp_ln_diag,
                blas_frame.reborrow(),
            )?;
        } else if n_s <= 8 {
            for col in 0..n_s {
                let k = s0 + col;
                for prev in 0..col {
                    let l_cp = l_s[prev * h_s + col];
                    let prev_probe = probes[s0 + prev];
                    probes[k].add(l_cp, prev_probe);
                    if l_cp != 0.0 {
                        let (left_part, right_part) = l_s.split_at_mut(col * h_s);
                        let src_prev = &left_part[prev * h_s + col..prev * h_s + h_s];
                        let dst_cur = &mut right_part[col..h_s];
                        for (dst, &src) in dst_cur.iter_mut().zip(src_prev) {
                            *dst = (-l_cp).mul_add(src, *dst);
                        }
                    }
                }

                let d = l_s[col * h_s + col];
                if !d.is_finite() {
                    if d.is_sign_negative() {
                        return Err(Error::NotPositiveDefinite {
                            pivot_index: k,
                            pivot_value: d,
                        });
                    }
                    return Err(Error::NumericalInstability {
                        detail: format!("Cholesky pivot overflowed or became NaN at step {k}"),
                    });
                }

                let diag_k = orig_diag[k];
                let roundoff = relative_roundoff * diag_k;
                let mut l_kk = if d > 0.0 { d.sqrt() } else { 0.0 };
                let base_probe = probes[k];
                let mut state = base_probe;
                let check_pivot = if d <= roundoff { 0.0 } else { l_kk };
                state.finish(diag_k, check_pivot);

                let col_certified = if state.suspect() {
                    verify_suspect_supernode_pivot(
                        sym,
                        &l_values[..sym.l_col_ptr[s0]],
                        l_s,
                        s0,
                        s1,
                        n_s,
                        h_s,
                        r_s_slice,
                        k,
                        d,
                        diag_k,
                        l_kk,
                        check_pivot,
                        scaled,
                        scale_exps,
                        c_values,
                        base_probe,
                        &mut state,
                    )?
                } else {
                    None
                };

                probes[k] = state;
                if let Some(cert_col) = col_certified {
                    *fused = true;
                    l_kk = cert_col.diagonal();
                    l_s[col * h_s + col] = l_kk;
                    let get = |i: usize, j: usize| {
                        let (hi, lo) = (i.max(j), i.min(j));
                        (sym.c_col_ptr[lo]..sym.c_col_ptr[lo + 1])
                            .find(|&pos| sym.c_row_idx[pos] == hi)
                            .map_or(0.0, |pos| c_values[pos])
                    };
                    for r in (col + 1)..h_s {
                        let g_row = if r < n_s { s0 + r } else { r_s_slice[r - n_s] };
                        let edge = cert_col.edge(g_row, get)?;
                        l_s[col * h_s + r] = edge;
                        if r >= n_s {
                            probes[g_row].add(edge, state);
                        }
                    }
                } else {
                    l_s[col * h_s + col] = l_kk;
                    let col_slice = &mut l_s[col * h_s..(col + 1) * h_s];
                    for val in &mut col_slice[col + 1..n_s] {
                        let quot = *val / l_kk;
                        if !quot.is_finite() {
                            return Err(Error::NumericalInstability {
                                detail: format!(
                                    "non-finite off-diagonal Cholesky factor entry at col {k}"
                                ),
                            });
                        }
                        *val = quot;
                    }
                    for (&g_row, val) in r_s_slice.iter().zip(&mut col_slice[n_s..h_s]) {
                        let quot = *val / l_kk;
                        if !quot.is_finite() {
                            return Err(Error::NumericalInstability {
                                detail: format!(
                                    "non-finite off-diagonal Cholesky factor entry at ({g_row}, {k})"
                                ),
                            });
                        }
                        *val = quot;
                        probes[g_row].add(quot, state);
                    }
                }
                neumaier_add(&mut sum_ln_diag, &mut comp_ln_diag, l_kk.ln());
            }
        } else {
            let mut j0 = 0_usize;
            while j0 < n_s {
                let nb = (n_s - j0).min(SUPER_NB);
                let j1 = j0 + nb;
                let mut certified_mask = 0_u64;

                for c in 0..nb {
                    let col = j0 + c;
                    let k = s0 + col;

                    for prev in j0..col {
                        let l_cp = l_s[prev * h_s + col];
                        let prev_probe = probes[s0 + prev];
                        probes[k].add(l_cp, prev_probe);
                        if l_cp != 0.0 {
                            let (left_part, right_part) = l_s.split_at_mut(col * h_s);
                            let src_prev = &left_part[prev * h_s + col..prev * h_s + j1];
                            let dst_cur = &mut right_part[col..j1];
                            for (dst, &src) in dst_cur.iter_mut().zip(src_prev) {
                                *dst = (-l_cp).mul_add(src, *dst);
                            }
                        }
                    }

                    let d = l_s[col * h_s + col];
                    if !d.is_finite() {
                        if d.is_sign_negative() {
                            return Err(Error::NotPositiveDefinite {
                                pivot_index: k,
                                pivot_value: d,
                            });
                        }
                        return Err(Error::NumericalInstability {
                            detail: format!("Cholesky pivot overflowed or became NaN at step {k}"),
                        });
                    }

                    let diag_k = orig_diag[k];
                    let roundoff = relative_roundoff * diag_k;
                    let mut l_kk = if d > 0.0 { d.sqrt() } else { 0.0 };
                    let base_probe = probes[k];
                    let mut state = base_probe;
                    let check_pivot = if d <= roundoff { 0.0 } else { l_kk };
                    state.finish(diag_k, check_pivot);

                    let col_certified = if state.suspect() {
                        verify_suspect_supernode_pivot(
                            sym,
                            &l_values[..sym.l_col_ptr[s0]],
                            l_s,
                            s0,
                            s1,
                            n_s,
                            h_s,
                            r_s_slice,
                            k,
                            d,
                            diag_k,
                            l_kk,
                            check_pivot,
                            scaled,
                            scale_exps,
                            c_values,
                            base_probe,
                            &mut state,
                        )?
                    } else {
                        None
                    };

                    if let Some(cert_col) = col_certified {
                        *fused = true;
                        certified_mask |= 1_u64 << c;
                        l_kk = cert_col.diagonal();
                        l_s[col * h_s + col] = l_kk;
                        let get = |i: usize, j: usize| {
                            let (hi, lo) = (i.max(j), i.min(j));
                            (sym.c_col_ptr[lo]..sym.c_col_ptr[lo + 1])
                                .find(|&pos| sym.c_row_idx[pos] == hi)
                                .map_or(0.0, |pos| c_values[pos])
                        };
                        for r in (col + 1)..h_s {
                            let g_row = if r < n_s { s0 + r } else { r_s_slice[r - n_s] };
                            l_s[col * h_s + r] = cert_col.edge(g_row, get)?;
                        }
                    } else {
                        l_s[col * h_s + col] = l_kk;
                        for r in (col + 1)..j1 {
                            let quot = l_s[col * h_s + r] / l_kk;
                            if !quot.is_finite() {
                                return Err(Error::NumericalInstability {
                                    detail: format!(
                                        "non-finite off-diagonal Cholesky factor entry at ({}, {k})",
                                        s0 + r
                                    ),
                                });
                            }
                            l_s[col * h_s + r] = quot;
                        }
                    }

                    probes[k] = state;
                    neumaier_add(&mut sum_ln_diag, &mut comp_ln_diag, l_kk.ln());
                }

                if j1 < h_s {
                    if certified_mask == 0 {
                        for c in 0..nb {
                            diag_tile[c * nb..c * nb + c].fill(0.0);
                            diag_tile[c * nb + c..(c + 1) * nb].copy_from_slice(
                                &l_s[(j0 + c) * h_s + j0 + c..(j0 + c) * h_s + j1],
                            );
                        }
                        let l_diag_nb =
                            MatRef::from_col_major_slice(&diag_tile[..nb * nb], nb, nb)?;
                        let panel_mat = MatMut::from_col_major_slice_mut(l_s, h_s, n_s)?;
                        let l_below_nb = panel_mat.submatrix_mut(j1, j0, h_s - j1, nb)?;
                        trsm_lower_t_right_in_place(
                            l_diag_nb,
                            l_below_nb,
                            Par::Seq,
                            &mut empty_ws,
                        )?;
                    } else {
                        for c in 0..nb {
                            let col = j0 + c;
                            let k = s0 + col;
                            let l_kk = l_s[col * h_s + col];
                            if (certified_mask & (1_u64 << c)) == 0 {
                                for prev in j0..col {
                                    let l_cp = l_s[prev * h_s + col];
                                    if l_cp != 0.0 {
                                        for r in j1..h_s {
                                            l_s[col * h_s + r] = (-l_cp)
                                                .mul_add(l_s[prev * h_s + r], l_s[col * h_s + r]);
                                        }
                                    }
                                }
                                for r in j1..h_s {
                                    let quot = l_s[col * h_s + r] / l_kk;
                                    if !quot.is_finite() {
                                        return Err(Error::NumericalInstability {
                                            detail: format!(
                                                "non-finite off-diagonal Cholesky factor entry at col {k}"
                                            ),
                                        });
                                    }
                                    l_s[col * h_s + r] = quot;
                                }
                            }
                        }
                    }

                    for c in 0..nb {
                        let col = j0 + c;
                        let k = s0 + col;
                        let pk = probes[k];
                        let col_slice = &l_s[col * h_s..(col + 1) * h_s];
                        for (r_off, &val) in col_slice[j1..n_s].iter().enumerate() {
                            if !val.is_finite() {
                                return Err(Error::NumericalInstability {
                                    detail: format!(
                                        "non-finite off-diagonal Cholesky factor entry at ({}, {k})",
                                        s0 + j1 + r_off
                                    ),
                                });
                            }
                            probes[s0 + j1 + r_off].add(val, pk);
                        }
                        for (&g_row, &val) in r_s_slice.iter().zip(&col_slice[n_s..h_s]) {
                            if !val.is_finite() {
                                return Err(Error::NumericalInstability {
                                    detail: format!(
                                        "non-finite off-diagonal Cholesky factor entry at ({g_row}, {k})"
                                    ),
                                });
                            }
                            probes[g_row].add(val, pk);
                        }
                    }
                }

                if j1 < n_s {
                    let trail_n = n_s - j1;
                    let panel_mat = MatMut::from_col_major_slice_mut(l_s, h_s, n_s)?;
                    let (left_cols, mut right_cols) = panel_mat.split_at_col_mut(j1)?;
                    let l_sub_diag = left_cols.as_ref().submatrix(j1, j0, trail_n, nb)?;
                    let l_trail_diag = right_cols.reborrow_mut().subrows_mut(j1, trail_n)?;

                    if trail_n <= 96 {
                        gemmt_lower_into_with_frame(
                            1.0,
                            l_trail_diag,
                            -1.0,
                            l_sub_diag,
                            l_sub_diag.transpose(),
                            Par::Seq,
                            blas_frame.reborrow(),
                        )?;
                    } else {
                        syrk_lower_into_with_frame(
                            1.0,
                            l_trail_diag,
                            -1.0,
                            l_sub_diag,
                            Par::Seq,
                            blas_frame.reborrow(),
                        )?;
                    }

                    if m_s > 0 {
                        let l_off_pan = left_cols.as_ref().submatrix(n_s, j0, m_s, nb)?;
                        let l_trail_off = right_cols.subrows_mut(n_s, m_s)?;
                        gemm_into_with_frame(
                            1.0,
                            l_trail_off,
                            -1.0,
                            l_off_pan,
                            l_sub_diag.transpose(),
                            Par::Seq,
                            blas_frame.reborrow(),
                        )?;
                    }
                }

                j0 = j1;
            }
        }

        // Immediately extract exact structural nonzeros of `s` while `l_s` is hot in L1/L2 cache!
        let ext_start = sn.sn_extract_ptr[s] as usize;
        let ext_end = sn.sn_extract_ptr[s + 1] as usize;
        extract_supernode_to_exact_csc(
            sym,
            &sn.extract_runs[ext_start..ext_end],
            &sn.extract_rel_rows,
            s0,
            h_s,
            l_s,
            l_values,
        );

        // Push compact `m_s × n_s` off-diagonal block `L_21^{(s)}` onto the multifrontal stack.
        if m_s > 0 {
            let l21_base = sn.sn_l21_offset[s];
            for col in 0..n_s {
                l21_buf[l21_base + col * m_s..l21_base + (col + 1) * m_s]
                    .copy_from_slice(&l_s[col * h_s + n_s..(col + 1) * h_s]);
            }
            let first_target = sn.col_to_sn[r_s_slice[0]] as usize;
            desc_next[s] = desc_head[first_target];
            desc_head[first_target] = s as u32;
        }
    }

    let scale_log_shift = if scaled {
        let sum: f64 = scale_exps.iter().map(|&e| f64::from(e)).sum();
        -2.0 * core::f64::consts::LN_2 * sum
    } else {
        0.0
    };
    Ok(2.0 * (sum_ln_diag + comp_ln_diag) + scale_log_shift)
}

#[cfg(test)]
mod tests {
    use crate::amd::DEFAULT_AMD_DENSE_FACTOR;
    use crate::cholesky::symbolic::{SupernodalPolicy, sn_off_rows};
    use crate::cholesky::{SparseCholesky, SymbolicSparseCholesky, sparse_spd_trace_ainv_b};
    use crate::csc::CscMat;
    use linearspan_core::{Error, Mat, Workspace, l2_norm};

    fn build_3d_grid(side: usize, lower_only: bool) -> CscMat {
        let n = side * side * side;
        let mut triplets = Vec::with_capacity(7 * n);
        for z in 0..side {
            for y in 0..side {
                for x in 0..side {
                    let u = (z * side + y) * side + x;
                    triplets.push((u, u, 6.15 + 0.01 * ((u % 11) as f64)));
                    for &(cond, v, val) in &[
                        (x + 1 < side, u + 1, -1.0),
                        (y + 1 < side, u + side, -0.96),
                        (z + 1 < side, u + side * side, -0.92),
                    ] {
                        if cond {
                            triplets.push((v, u, val));
                            if !lower_only {
                                triplets.push((u, v, val));
                            }
                        }
                    }
                }
            }
        }
        CscMat::from_triplets(n, n, &triplets).unwrap()
    }

    fn build_2d_grid(side: usize) -> CscMat {
        let n = side * side;
        let mut triplets = Vec::with_capacity(5 * n);
        for y in 0..side {
            for x in 0..side {
                let u = y * side + x;
                triplets.push((u, u, 4.05 + 0.01 * ((u % 7) as f64)));
                if x + 1 < side {
                    triplets.push((u + 1, u, -1.0));
                }
                if y + 1 < side {
                    triplets.push((u + side, u, -0.95));
                }
            }
        }
        CscMat::from_triplets(n, n, &triplets).unwrap()
    }

    fn assert_supernodal_matches_simplicial(label: &str, mat: &CscMat, tol: f64) {
        let n = mat.nrows();
        let sym_simp = SymbolicSparseCholesky::analyze_with_policy(
            mat.as_view(),
            DEFAULT_AMD_DENSE_FACTOR,
            SupernodalPolicy::ForceSimplicial,
        )
        .unwrap();
        let sym_sup = SymbolicSparseCholesky::analyze_with_policy(
            mat.as_view(),
            DEFAULT_AMD_DENSE_FACTOR,
            SupernodalPolicy::ForceSupernodal,
        )
        .unwrap();

        assert!(sym_simp.inner.supernodal.is_none());
        assert!(sym_sup.inner.supernodal.is_some());
        assert_eq!(sym_simp.perm(), sym_sup.perm(), "{label} perm");
        assert_eq!(sym_simp.inv_perm(), sym_sup.inv_perm(), "{label} inv_perm");
        assert_eq!(sym_simp.nnz_l(), sym_sup.nnz_l(), "{label} nnz_l");
        assert_eq!(sym_simp.col_ptr(), sym_sup.col_ptr(), "{label} col_ptr");
        assert_eq!(
            sym_simp.inner.l_row_idx, sym_sup.inner.l_row_idx,
            "{label} exact compressed l_row_idx parity"
        );

        let mut ws_simp =
            Workspace::with_capacity_bytes(sym_simp.factor_workspace_bytes().unwrap()).unwrap();
        let mut ws_sup =
            Workspace::with_capacity_bytes(sym_sup.factor_workspace_bytes().unwrap()).unwrap();

        let chol_simp =
            SparseCholesky::factor_with_symbolic(&sym_simp, mat.as_view(), &mut ws_simp).unwrap();
        let chol_sup =
            SparseCholesky::factor_with_symbolic(&sym_sup, mat.as_view(), &mut ws_sup).unwrap();

        assert_eq!(chol_simp.nnz_l(), chol_sup.nnz_l(), "{label} factor nnz_l");
        let ld_diff = (chol_simp.log_det() - chol_sup.log_det()).abs();
        let ld_scale = chol_simp.log_det().abs().max(1.0);
        assert!(
            ld_diff <= tol * ld_scale,
            "{label} log_det mismatch: simp={} vs sup={}",
            chol_simp.log_det(),
            chol_sup.log_det()
        );

        let l_norm = l2_norm(&chol_simp.l_values).max(1e-300);
        let l_diff: Vec<f64> = chol_simp
            .l_values
            .iter()
            .zip(&chol_sup.l_values)
            .map(|(a, b)| a - b)
            .collect();
        assert!(
            l2_norm(&l_diff) / l_norm <= tol,
            "{label} L CSC relative diff {}",
            l2_norm(&l_diff) / l_norm
        );

        let rhs: Vec<f64> = (0..n)
            .map(|i| ((i * 11 + 3) as f64 * 0.27).sin() + 0.5)
            .collect();
        let x_simp = chol_simp.solve(&rhs).unwrap();
        let x_sup = chol_sup.solve(&rhs).unwrap();
        if n > 0 {
            let x_denom = l2_norm(&x_simp).max(1e-300);
            let x_diff: Vec<f64> = x_simp.iter().zip(&x_sup).map(|(a, b)| a - b).collect();
            assert!(
                l2_norm(&x_diff) / x_denom <= tol,
                "{label} solve_into diff {}",
                l2_norm(&x_diff) / x_denom
            );
        }

        for nrhs in [0_usize, 1, 3, 8, 19] {
            let b_mat = Mat::from_fn(n, nrhs, |i, j| {
                if j == 2 {
                    0.0
                } else {
                    ((i * 5 + j * 13) as f64 * 0.19).cos()
                }
            });
            let xm_simp = chol_simp.solve_mat(b_mat.as_ref()).unwrap();
            let xm_sup = chol_sup.solve_mat(b_mat.as_ref()).unwrap();
            for j in 0..nrhs {
                let c_simp: Vec<f64> = (0..n).map(|i| xm_simp[(i, j)]).collect();
                let c_sup: Vec<f64> = (0..n).map(|i| xm_sup[(i, j)]).collect();
                let denom = l2_norm(&c_simp).max(1.0);
                let diff: Vec<f64> = c_simp.iter().zip(&c_sup).map(|(a, b)| a - b).collect();
                assert!(
                    l2_norm(&diff) / denom <= tol,
                    "{label} solve_mat nrhs={nrhs} col={j} diff={}",
                    l2_norm(&diff) / denom
                );
            }
        }

        let sel_simp = chol_simp.selected_inverse().unwrap();
        let sel_sup = chol_sup.selected_inverse().unwrap();
        assert_eq!(sel_simp.col_ptr(), sel_sup.col_ptr());
        assert_eq!(sel_simp.row_idx(), sel_sup.row_idx());
        if n > 0 {
            let sel_denom = l2_norm(sel_simp.values()).max(1e-300);
            let sel_diff: Vec<f64> = sel_simp
                .values()
                .iter()
                .zip(sel_sup.values())
                .map(|(a, b)| a - b)
                .collect();
            assert!(
                l2_norm(&sel_diff) / sel_denom <= 10.0 * tol,
                "{label} SelInv diff {}",
                l2_norm(&sel_diff) / sel_denom
            );
            let tr_simp = sparse_spd_trace_ainv_b(&chol_simp, mat.as_view()).unwrap();
            let tr_sup = sparse_spd_trace_ainv_b(&chol_sup, mat.as_view()).unwrap();
            assert!(
                (tr_sup - tr_simp).abs() <= 10.0 * tol * tr_simp.abs().max(n as f64),
                "{label} trace parity simp={tr_simp} vs sup={tr_sup}"
            );
            if !chol_simp.fused {
                assert!(((tr_sup - n as f64) / (n as f64)).abs() <= 10.0 * tol);
            }
        }
    }

    #[test]
    fn forced_supernodal_matches_simplicial_across_topologies_and_wide_panels() {
        assert_supernodal_matches_simplicial("empty_0x0", &CscMat::zeros(0, 0).unwrap(), 1e-13);
        assert_supernodal_matches_simplicial(
            "singleton_1x1",
            &CscMat::from_triplets(1, 1, &[(0, 0, 7.5)]).unwrap(),
            1e-13,
        );

        // 1. Strictly diagonally dominant 140x140 dense clique (exercises recursive trapezoidal path)
        let n_dense = 140;
        let mut dom_trip = Vec::with_capacity(n_dense * (n_dense + 1) / 2);
        for j in 0..n_dense {
            dom_trip.push((j, j, 150.0 + (j % 9) as f64));
            for i in (j + 1)..n_dense {
                dom_trip.push((i, j, (((i * 7 + j * 3) % 13) as f64 - 6.0) * 0.08));
            }
        }
        assert_supernodal_matches_simplicial(
            "dense_dom_140x140",
            &CscMat::from_triplets(n_dense, n_dense, &dom_trip).unwrap(),
            1e-12,
        );

        // 2. Non-diagonally-dominant SPD Gram clique `I + U U^T` of order 72 (> SUPER_NB = 48,
        //    exercises general `PivotProbe` blocked `SUPER_NB` wide-supernode path!)
        let n_gram = 72;
        let mut gram_trip = Vec::with_capacity(n_gram * (n_gram + 1) / 2);
        for j in 0..n_gram {
            let uj = ((j + 1) as f64 * 0.37).sin();
            let vj = ((j + 3) as f64 * 0.19).cos();
            gram_trip.push((j, j, 1.0 + uj * uj + vj * vj));
            for i in (j + 1)..n_gram {
                let ui = ((i + 1) as f64 * 0.37).sin();
                let vi = ((i + 3) as f64 * 0.19).cos();
                gram_trip.push((i, j, ui * uj + vi * vj));
            }
        }
        assert_supernodal_matches_simplicial(
            "dense_nondom_gram_72x72",
            &CscMat::from_triplets(n_gram, n_gram, &gram_trip).unwrap(),
            1e-11,
        );

        // 3. 3D 5x5x5 grid (lower-only vs full symmetric vs noisy strict-upper entries)
        let g3_low = build_3d_grid(5, true);
        let g3_full = build_3d_grid(5, false);
        assert_supernodal_matches_simplicial("grid3d_5x5x5_low", &g3_low, 1e-12);

        let mut noisy_trip = Vec::new();
        for c in 0..g3_low.ncols() {
            if let Some((rows, vals)) = g3_low.col_entries(c) {
                for (&r, &v) in rows.iter().zip(vals) {
                    noisy_trip.push((r, c, v));
                }
            }
        }
        noisy_trip.push((0, g3_low.ncols() - 1, 9999.0));
        noisy_trip.push((2, g3_low.ncols() - 2, -4321.0));
        let g3_noisy_upper =
            CscMat::from_triplets(g3_low.nrows(), g3_low.ncols(), &noisy_trip).unwrap();
        let sym_sup_low = SymbolicSparseCholesky::analyze_with_policy(
            g3_low.as_view(),
            DEFAULT_AMD_DENSE_FACTOR,
            SupernodalPolicy::ForceSupernodal,
        )
        .unwrap();
        let sym_sup_full = SymbolicSparseCholesky::analyze_with_policy(
            g3_full.as_view(),
            DEFAULT_AMD_DENSE_FACTOR,
            SupernodalPolicy::ForceSupernodal,
        )
        .unwrap();
        let sym_sup_noisy = SymbolicSparseCholesky::analyze_with_policy(
            g3_noisy_upper.as_view(),
            DEFAULT_AMD_DENSE_FACTOR,
            SupernodalPolicy::ForceSupernodal,
        )
        .unwrap();
        let mut ws = Workspace::new();
        let f_low =
            SparseCholesky::factor_with_symbolic(&sym_sup_low, g3_low.as_view(), &mut ws).unwrap();
        let f_full =
            SparseCholesky::factor_with_symbolic(&sym_sup_full, g3_full.as_view(), &mut ws)
                .unwrap();
        let f_noisy =
            SparseCholesky::factor_with_symbolic(&sym_sup_noisy, g3_noisy_upper.as_view(), &mut ws)
                .unwrap();
        assert_eq!(f_low.log_det().to_bits(), f_full.log_det().to_bits());
        assert_eq!(f_low.log_det().to_bits(), f_noisy.log_det().to_bits());
        assert_eq!(f_low.l_values, f_noisy.l_values);

        // 4. Disconnected components
        let mut disc = vec![(0, 0, 4.0)];
        for i in 1..20 {
            disc.push((i, i, 5.0));
            if i + 1 < 20 {
                disc.push((i + 1, i, -1.1));
            }
        }
        for j in 20..36 {
            disc.push((j, j, 25.0));
            for i in (j + 1)..36 {
                disc.push((i, j, -0.3));
            }
        }
        assert_supernodal_matches_simplicial(
            "disconnected_36",
            &CscMat::from_triplets(36, 36, &disc).unwrap(),
            1e-12,
        );
    }

    #[test]
    fn adaptive_crossover_preserves_simplicial_on_2d_50x50_and_activates_on_wide_3d_grids() {
        let g2_50 = build_2d_grid(50);
        let sym_2d = SymbolicSparseCholesky::analyze(g2_50.as_view()).unwrap();
        assert!(
            sym_2d.inner.supernodal.is_none(),
            "2D 50x50 grid must stay on lightweight 4-column simplicial path"
        );

        for side in [12_usize, 15, 16, 17] {
            let g3 = build_3d_grid(side, true);
            let sym_3d = SymbolicSparseCholesky::analyze(g3.as_view()).unwrap();
            assert!(
                sym_3d.inner.supernodal.is_some(),
                "3D {side}x{side}x{side} grid must activate relaxed supernodal BLAS-3 path"
            );
        }
    }

    #[test]
    fn forced_supernodal_handles_extreme_scales_suspect_pivots_and_non_spd() {
        let base = build_3d_grid(3, true);
        for &scale in &[1e-300_f64, 1e300_f64] {
            let mut trip = Vec::new();
            for c in 0..base.ncols() {
                if let Some((rows, vals)) = base.col_entries(c) {
                    for (&r, &v) in rows.iter().zip(vals) {
                        trip.push((r, c, v * scale));
                    }
                }
            }
            let scaled_mat = CscMat::from_triplets(base.nrows(), base.ncols(), &trip).unwrap();
            let sym_sup = SymbolicSparseCholesky::analyze_with_policy(
                scaled_mat.as_view(),
                DEFAULT_AMD_DENSE_FACTOR,
                SupernodalPolicy::ForceSupernodal,
            )
            .unwrap();
            let sym_simp = SymbolicSparseCholesky::analyze_with_policy(
                scaled_mat.as_view(),
                DEFAULT_AMD_DENSE_FACTOR,
                SupernodalPolicy::ForceSimplicial,
            )
            .unwrap();
            let mut ws = Workspace::new();
            let c_sup =
                SparseCholesky::factor_with_symbolic(&sym_sup, scaled_mat.as_view(), &mut ws)
                    .unwrap();
            let c_simp =
                SparseCholesky::factor_with_symbolic(&sym_simp, scaled_mat.as_view(), &mut ws)
                    .unwrap();
            assert!((c_sup.log_det() - c_simp.log_det()).abs() <= 1e-12 * c_simp.log_det().abs());
            let rhs: Vec<f64> = (0..base.nrows())
                .map(|i| (i as f64 + 1.0) * scale)
                .collect();
            let x_sup = c_sup.solve(&rhs).unwrap();
            let x_simp = c_simp.solve(&rhs).unwrap();
            let diff: Vec<f64> = x_sup.iter().zip(&x_simp).map(|(a, b)| a - b).collect();
            assert!(l2_norm(&diff) / l2_norm(&x_simp) <= 1e-12);
        }

        let eps = f64::EPSILON;
        let x = 1.0 + eps;
        let y = 1.0 + 2.0_f64.powi(-25) + 2.0 * eps;
        let z = 1.0 + 2.0_f64.powi(-26) + eps;
        let tiny_minor = CscMat::from_triplets(
            3,
            3,
            &[
                (0, 0, x),
                (1, 0, z),
                (2, 0, x),
                (1, 1, y),
                (2, 1, z),
                (2, 2, 2.0),
            ],
        )
        .unwrap();
        assert_supernodal_matches_simplicial("tiny_positive_minor_crt", &tiny_minor, 1e-12);

        let indef = CscMat::from_triplets(
            3,
            3,
            &[
                (0, 0, 1.0),
                (1, 0, 1.0 + eps),
                (1, 1, 1.0 + 2.0 * eps),
                (2, 2, 1.0),
            ],
        )
        .unwrap();
        let sym_indef = SymbolicSparseCholesky::analyze_with_policy(
            indef.as_view(),
            DEFAULT_AMD_DENSE_FACTOR,
            SupernodalPolicy::ForceSupernodal,
        )
        .unwrap();
        let mut ws = Workspace::new();
        assert!(matches!(
            SparseCholesky::factor_with_symbolic(&sym_indef, indef.as_view(), &mut ws),
            Err(Error::NotPositiveDefinite { .. })
        ));
    }

    #[test]
    #[ignore = "manual release profiling breakdown for 3D Poisson supernodal stages"]
    #[allow(
        clippy::print_stdout,
        reason = "manual ignored profiling test prints per-stage microsecond breakdown"
    )]
    fn profile_3d_poisson_breakdown() {
        use std::time::Instant;

        let g2 = build_2d_grid(50);
        {
            let mut t_2d = Vec::new();
            let rhs2: Vec<f64> = (0..g2.nrows()).map(|i| (i as f64 * 0.13).sin()).collect();
            for _ in 0..7 {
                let t0 = Instant::now();
                let f = SparseCholesky::factor(&g2).unwrap();
                let x = f.solve(&rhs2).unwrap();
                std::hint::black_box(&x);
                t_2d.push(t0.elapsed().as_secs_f64() * 1e6);
            }
            t_2d.sort_by(f64::total_cmp);
            println!(
                "2D 50x50 (N=2500): supernodal={}, factor+solve_med={:.1} us (min={:.1} us)",
                SymbolicSparseCholesky::analyze(g2.as_view())
                    .unwrap()
                    .inner
                    .supernodal
                    .is_some(),
                t_2d[3],
                t_2d[0],
            );
        }

        for side in [10_usize, 15, 16, 17, 24, 32] {
            let a = build_3d_grid(side, false);
            let view = a.as_view();
            let n = a.nrows();

            let samples = if side >= 32 { 3 } else { 5 };
            let mut t_sym = Vec::new();
            let mut sym_last = None;
            for _ in 0..samples {
                let t0 = Instant::now();
                let s = SymbolicSparseCholesky::analyze_with_policy(
                    view,
                    DEFAULT_AMD_DENSE_FACTOR,
                    SupernodalPolicy::ForceSupernodal,
                )
                .unwrap();
                t_sym.push(t0.elapsed().as_secs_f64() * 1e6);
                sym_last = Some(s);
            }
            t_sym.sort_by(f64::total_cmp);
            let sym = sym_last.unwrap();

            let sn = sym.inner.supernodal.as_ref().unwrap();
            let ws_bytes = sym.factor_workspace_bytes().unwrap();
            let mut ws = Workspace::with_capacity_bytes(ws_bytes).unwrap();
            let mut chol = SparseCholesky::factor_with_symbolic(&sym, view, &mut ws).unwrap();

            let mut t_refac = Vec::new();
            for _ in 0..samples {
                let t0 = Instant::now();
                chol.refactor_into(view, &mut ws).unwrap();
                t_refac.push(t0.elapsed().as_secs_f64() * 1e6);
            }
            t_refac.sort_by(f64::total_cmp);

            let mut t_full = Vec::new();
            for _ in 0..samples {
                let t0 = Instant::now();
                let f = SparseCholesky::factor(&a).unwrap();
                std::hint::black_box(&f);
                t_full.push(t0.elapsed().as_secs_f64() * 1e6);
            }
            t_full.sort_by(f64::total_cmp);

            let mut sn_flops = 0_u128;
            for s in 0..sn.n_super {
                let s1 = sn.sn_col_ptr[s + 1];
                let n_s = (s1 - sn.sn_col_ptr[s]) as u128;
                let m_s = sn_off_rows(
                    &sym.inner.row_starts,
                    &sym.inner.l_col_ptr,
                    &sym.inner.l_row_idx,
                    s1,
                )
                .len() as u128;
                sn_flops += (n_s * n_s * n_s) / 3 + m_s * n_s * n_s + m_s * m_s * n_s;
            }

            println!(
                "3D side={side} (N={n}): exact_nnz={}, sn_flops={:.1}M ({:.2}GF/s), front_kb={}, peak_l21_kb={}, n_super={}, max_w={}, ws_kb={} | analyze_med={:.0} us, refactor_med={:.0} us, auto_full_med={:.0} us",
                sym.nnz_l(),
                sn_flops as f64 / 1e6,
                (sn_flops as f64 / 1e9) / (t_refac[samples / 2] * 1e-6),
                (sn.max_front_elems * 8) / 1024,
                (sn.peak_l21_elems * 8) / 1024,
                sn.n_super,
                sn.max_front_width,
                ws_bytes / 1024,
                t_sym[samples / 2],
                t_refac[samples / 2],
                t_full[samples / 2],
            );
        }
    }
}
