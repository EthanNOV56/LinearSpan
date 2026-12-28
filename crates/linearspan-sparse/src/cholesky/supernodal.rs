//! Left-looking dense frontal BLAS-3 numeric factorization with split L1/L2-resident `L_11`
//! diagonal blocks and zero-copy in-place `L_21` multifrontal panels, recursive diagonally-dominant
//! Cholesky, `PivotProbe` / CRT minor certification, and exact-CSC extraction for relaxed
//! supernodal [`super::SparseCholesky`].

use linearspan_blas::blas1::with_fma;
use linearspan_blas::blas3::{
    gemm_into_with_frame, gemmt_lower_into_with_frame, syrk_lower_into_with_frame,
    trsm_lower_t_right_in_place,
};
use linearspan_core::minor::PivotProbe;
use linearspan_core::{Error, MatMut, MatRef, Par, Result, Workspace, WorkspaceFrame};

use crate::neumaier_add;

use super::symbolic::{
    CONTRIB_STRIP_NB, L21_INIT_TAG, MAX_STACK_RUNS, SupernodalSymbolic, SymbolicInner,
    certify_scaled_diag_dominant, encode_row_runs, extract_supernode_to_exact_csc, sn_off_rows,
    verify_suspect_supernode_pivot,
};

/// Panel block width inside supernodes (`48 <= 64`, `2 * lcm(MR=8, NR=6)`).
const SUPER_NB: usize = 48;

/// Minimum FMA work `p * p_1 * n_d` before dispatching a contiguous-column `n_d >= 5` update to BLAS-3.
const BLAS3_CONTIG_MIN_FMAS: usize = 1024;

/// Minimum FMA work `p * p_1 * n_d` before dispatching a non-contiguous `n_d >= 5` update to
/// BLAS-3 + `contrib_buf` scatter rather than direct L1-resident 4-column FMA updates.
const BLAS3_NONCONTIG_MIN_FMAS: usize = 2560;

#[inline(always)]
fn subtract_runs_in_col(dst_col: &mut [f64], src_col: &[f64], runs: &[(u32, u32)]) {
    let mut src_off = 0_usize;
    for &(r0_u32, rlen_u32) in runs {
        let (r0, rlen) = (r0_u32 as usize, rlen_u32 as usize);
        for (d, &s) in dst_col[r0..r0 + rlen]
            .iter_mut()
            .zip(&src_col[src_off..src_off + rlen])
        {
            *d -= s;
        }
        src_off += rlen;
    }
}

/// Borrow disjoint descendant `d` (`&[f64]`) and ancestor `s` (`&mut [f64]`) slices simultaneously
/// from `l21_buf` in `#![forbid(unsafe_code)]`.
#[inline(always)]
fn borrow_l21_pair_mut(
    l21_buf: &mut [f64],
    d_off: usize,
    d_len: usize,
    s_off: usize,
    s_len: usize,
) -> Result<(&[f64], &mut [f64])> {
    if s_len == 0 {
        return Ok((&l21_buf[d_off..d_off + d_len], &mut []));
    }
    if d_off + d_len <= s_off {
        let (left, right) = l21_buf.split_at_mut(s_off);
        Ok((&left[d_off..d_off + d_len], &mut right[..s_len]))
    } else if s_off + s_len <= d_off {
        let (left, right) = l21_buf.split_at_mut(d_off);
        Ok((&right[..d_len], &mut left[s_off..s_off + s_len]))
    } else {
        Err(Error::NumericalInstability {
            detail: "overlapping supernodal L21 intervals".to_owned(),
        })
    }
}

/// Scatter-subtract `W` contiguous `m_s`-strided columns from `contrib` into `dst_cols` at `bot_rel`.
#[inline(always)]
fn scatter_contig_chunk<const W: usize>(
    dst_cols: &mut [f64],
    m_s: usize,
    bot_rel: &[u32],
    p2: usize,
    contrib: &[f64],
) {
    let mut cj = 0_usize;
    for blk in dst_cols.chunks_exact_mut(W * m_s) {
        let srcs: [&[f64]; W] = std::array::from_fn(|k| &contrib[(cj + k) * p2..(cj + k + 1) * p2]);
        for (i, &r_u32) in bot_rel[..p2].iter().enumerate() {
            let r = r_u32 as usize;
            for (k, &s) in srcs.iter().enumerate() {
                blk[k * m_s + r] -= s[i];
            }
        }
        cj += W;
    }
}

/// Scatter-subtract `contrib` (`p2 × cb` column-major, `p2 = bot_rel.len()`) into `dst_window`
/// (`cb` contiguous `m_s`-strided columns of `l21`) at local row indices `bot_rel`.
#[inline(always)]
fn scatter_subtract_contig_cols(
    dst_window: &mut [f64],
    m_s: usize,
    bot_rel: &[u32],
    runs_opt: Option<&[(u32, u32)]>,
    contrib: &[f64],
) {
    let p2 = bot_rel.len();
    let cb = dst_window.len() / m_s;
    if let Some(runs) = runs_opt {
        for (cj, col_dst) in dst_window.chunks_exact_mut(m_s).enumerate() {
            subtract_runs_in_col(col_dst, &contrib[cj * p2..(cj + 1) * p2], runs);
        }
        return;
    }
    let n4 = (cb / 4) * 4;
    if n4 > 0 {
        scatter_contig_chunk::<4>(
            &mut dst_window[..n4 * m_s],
            m_s,
            bot_rel,
            p2,
            &contrib[..n4 * p2],
        );
    }
    if n4 < cb {
        scatter_contig_chunk::<1>(
            &mut dst_window[n4 * m_s..],
            m_s,
            bot_rel,
            p2,
            &contrib[n4 * p2..],
        );
    }
}

/// Update `L_21[bot_rel, c0 .. c0 + p1] -= u2 * u1^T` for contiguous target columns `c0 .. c0 + p1`,
/// executing direct in-place `gemm_into_with_frame` when `bot_rel` decomposes into `<= 4` runs and
/// AVX2 slice-vectorized run subtraction across `CONTRIB_STRIP_NB` strips otherwise.
#[allow(
    clippy::too_many_arguments,
    reason = "internal L21 assembly helper borrows disjoint matrix views and workspace scratch"
)]
#[inline(always)]
fn update_l21_contig_cols(
    u2: MatRef<'_, f64>,
    u1: MatRef<'_, f64>,
    l21: &mut [f64],
    m_s: usize,
    n_s: usize,
    c0: usize,
    p1: usize,
    bot_rel: &[u32],
    bot_contig_r0: Option<usize>,
    contrib_buf: &mut [f64],
    mut blas_frame: WorkspaceFrame<'_>,
) -> Result<()> {
    let p2 = u2.nrows();
    if p2 == 0 {
        return Ok(());
    }
    if let Some(r0) = bot_contig_r0 {
        let l21_mat = MatMut::from_col_major_slice_mut(l21, m_s, n_s)?;
        return gemm_into_with_frame(
            1.0,
            l21_mat.submatrix_mut(r0, c0, p2, p1)?,
            -1.0,
            u2,
            u1.transpose(),
            Par::Seq,
            blas_frame,
        );
    }

    let mut run_buf = [(0_u32, 0_u32); MAX_STACK_RUNS];
    let runs_count = encode_row_runs(&bot_rel[..p2], &mut run_buf);
    if let Some(nr) = runs_count.filter(|&nr| nr <= 4 && p1 >= 12 && p2 >= 8 * nr) {
        let mut src_off = 0_usize;
        for &(r0_u32, rlen_u32) in &run_buf[..nr] {
            let (r0, rlen) = (r0_u32 as usize, rlen_u32 as usize);
            let l21_mat = MatMut::from_col_major_slice_mut(l21, m_s, n_s)?;
            gemm_into_with_frame(
                1.0,
                l21_mat.submatrix_mut(r0, c0, rlen, p1)?,
                -1.0,
                u2.subrows(src_off, rlen)?,
                u1.transpose(),
                Par::Seq,
                blas_frame.reborrow(),
            )?;
            src_off += rlen;
        }
        return Ok(());
    }
    let runs_slice = runs_count.map(|nr| &run_buf[..nr]);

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
        let col_start = c0 + c_off;
        scatter_subtract_contig_cols(
            &mut l21[col_start * m_s..(col_start + cb) * m_s],
            m_s,
            &bot_rel[..p2],
            runs_slice,
            contrib_slice,
        );
        c_off += cb;
    }
    Ok(())
}

/// Scatter-subtract `contrib_slice` (`p_rem × cb` column-major, `p_rem = top_rem + p2`) into split
/// `(l11, l21)` at strictly increasing column/row indices `rel_top[0..top_rem]` (`< n_s`) and
/// `rel_bot[0..p2]` (`< m_s`), unrolling 4 disjoint columns at a time.
#[allow(
    clippy::too_many_arguments,
    reason = "split L11/L21 4-column scatter helper keeps slice bounds and strides in registers"
)]
#[inline(always)]
fn scatter_subtract_split(
    l11: &mut [f64],
    n_s: usize,
    l21: &mut [f64],
    m_s: usize,
    rel_top: &[u32],
    rel_bot: &[u32],
    cb: usize,
    contrib_slice: &[f64],
) {
    let top_rem = rel_top.len();
    let p2 = rel_bot.len();
    let p_rem = top_rem + p2;
    let mut bot_run_buf = [(0_u32, 0_u32); MAX_STACK_RUNS];
    let bot_runs = if p2 > 0 {
        encode_row_runs(rel_bot, &mut bot_run_buf)
    } else {
        None
    };

    if let Some(nr) = bot_runs {
        for (cj, &c_u32) in rel_top[..cb].iter().enumerate() {
            let c_loc = c_u32 as usize;
            let src_col = &contrib_slice[cj * p_rem..(cj + 1) * p_rem];
            let dst11 = &mut l11[c_loc * n_s..(c_loc + 1) * n_s];
            for (&r_loc, &val) in rel_top[cj..top_rem].iter().zip(&src_col[cj..top_rem]) {
                dst11[r_loc as usize] -= val;
            }
            subtract_runs_in_col(
                &mut l21[c_loc * m_s..(c_loc + 1) * m_s],
                &src_col[top_rem..p_rem],
                &bot_run_buf[..nr],
            );
        }
        return;
    }

    for (cj, &c_u32) in rel_top[..cb].iter().enumerate() {
        let c_loc = c_u32 as usize;
        let src_col = &contrib_slice[cj * p_rem..(cj + 1) * p_rem];
        let dst11 = &mut l11[c_loc * n_s..(c_loc + 1) * n_s];
        for (&r_loc, &val) in rel_top[cj..top_rem].iter().zip(&src_col[cj..top_rem]) {
            dst11[r_loc as usize] -= val;
        }
        if p2 > 0 {
            let dst21 = &mut l21[c_loc * m_s..(c_loc + 1) * m_s];
            for (&r_loc, &val) in rel_bot.iter().zip(&src_col[top_rem..p_rem]) {
                dst21[r_loc as usize] -= val;
            }
        }
    }
}

#[allow(
    clippy::too_many_arguments,
    reason = "const-generic K-column FMA kernel keeps split L11/L21 slices and offsets unboxed"
)]
#[inline(always)]
fn small_desc_chunk<const K: usize>(
    u_cols: [&[f64]; K],
    p1: usize,
    p2: usize,
    l11: &mut [f64],
    n_s: usize,
    l21: &mut [f64],
    m_s: usize,
    contig_c0: Option<usize>,
    bot_contig_r0: Option<usize>,
    rel_top: &[u32],
    rel_bot: &[u32],
) {
    for cj in 0..p1 {
        let uj: [f64; K] = std::array::from_fn(|k| u_cols[k][cj]);
        if K <= 2 && uj.iter().all(|&v| v == 0.0) {
            continue;
        }
        let c_loc = contig_c0.map_or_else(|| rel_top[cj] as usize, |c0| c0 + cj);

        if contig_c0.is_some() {
            let dst11 = &mut l11[c_loc * n_s + c_loc..c_loc * n_s + c_loc + (p1 - cj)];
            for (off, slot) in dst11.iter_mut().enumerate() {
                let i = cj + off;
                let mut acc = *slot;
                for k in 0..K {
                    acc = (-u_cols[k][i]).mul_add(uj[k], acc);
                }
                *slot = acc;
            }
        } else {
            let dst11 = &mut l11[c_loc * n_s..(c_loc + 1) * n_s];
            for i in cj..p1 {
                let slot = &mut dst11[rel_top[i] as usize];
                let mut acc = *slot;
                for k in 0..K {
                    acc = (-u_cols[k][i]).mul_add(uj[k], acc);
                }
                *slot = acc;
            }
        }

        if p2 > 0 {
            if let Some(r0) = bot_contig_r0 {
                let dst21 = &mut l21[c_loc * m_s + r0..c_loc * m_s + r0 + p2];
                for (off, slot) in dst21.iter_mut().enumerate() {
                    let i = p1 + off;
                    let mut acc = *slot;
                    for k in 0..K {
                        acc = (-u_cols[k][i]).mul_add(uj[k], acc);
                    }
                    *slot = acc;
                }
            } else {
                let dst21 = &mut l21[c_loc * m_s..(c_loc + 1) * m_s];
                for (off, &r_u32) in rel_bot.iter().enumerate() {
                    let i = p1 + off;
                    let slot = &mut dst21[r_u32 as usize];
                    let mut acc = *slot;
                    for k in 0..K {
                        acc = (-u_cols[k][i]).mul_add(uj[k], acc);
                    }
                    *slot = acc;
                }
            }
        }
    }
}

/// Direct L1-cache FMA update for narrow descendants (`n_d <= 4` or `< BLAS3_UPDATE_MIN_FMAS`),
/// batching 4 descendant columns per pass and exploiting contiguous `L_11` / `L_21` spans.
#[allow(
    clippy::too_many_arguments,
    reason = "small-update microkernel borrows split L11/L21 buffers and optional contiguity offsets"
)]
#[inline(always)]
fn apply_small_descendant_update(
    u_col_base: &[f64],
    m_d: usize,
    n_d: usize,
    k1: usize,
    p1: usize,
    p2: usize,
    l11: &mut [f64],
    n_s: usize,
    l21: &mut [f64],
    m_s: usize,
    contig_c0: Option<usize>,
    bot_contig_r0: Option<usize>,
    rel_top: &[u32],
    rel_bot: &[u32],
) {
    let p = p1 + p2;
    let col_slice = |cd: usize| &u_col_base[cd * m_d + k1..cd * m_d + k1 + p];
    let mut col_d = 0_usize;
    while col_d + 4 <= n_d {
        small_desc_chunk::<4>(
            std::array::from_fn(|k| col_slice(col_d + k)),
            p1,
            p2,
            l11,
            n_s,
            l21,
            m_s,
            contig_c0,
            bot_contig_r0,
            rel_top,
            rel_bot,
        );
        col_d += 4;
    }
    if col_d + 2 <= n_d {
        small_desc_chunk::<2>(
            std::array::from_fn(|k| col_slice(col_d + k)),
            p1,
            p2,
            l11,
            n_s,
            l21,
            m_s,
            contig_c0,
            bot_contig_r0,
            rel_top,
            rel_bot,
        );
        col_d += 2;
    }
    if col_d < n_d {
        small_desc_chunk::<1>(
            [col_slice(col_d)],
            p1,
            p2,
            l11,
            n_s,
            l21,
            m_s,
            contig_c0,
            bot_contig_r0,
            rel_top,
            rel_bot,
        );
    }
}

/// Apply descendant supernode `d`'s compact `m_d × n_d` off-diagonal Schur-complement update to
/// ancestor supernode `s`'s split `(l11, l21)` panels inside its own hardware-FMA frame.
#[allow(
    clippy::too_many_arguments,
    reason = "outlined FMA boundary for frontal descendant Schur-complement updates"
)]
#[inline(never)]
fn apply_descendant_update_fma(
    u_col_base: &[f64],
    m_d: usize,
    n_d: usize,
    k1: usize,
    p1: usize,
    p2: usize,
    l11: &mut [f64],
    n_s: usize,
    l21: &mut [f64],
    m_s: usize,
    contig_c0: Option<usize>,
    bot_contig_r0: Option<usize>,
    rel_top: &[u32],
    rel_bot: &[u32],
    contrib_buf: &mut [f64],
    mut blas_frame: WorkspaceFrame<'_>,
) -> Result<()> {
    with_fma(
        #[inline(always)]
        || {
            let p = p1 + p2;
            let min_fmas = if contig_c0.is_some() {
                BLAS3_CONTIG_MIN_FMAS
            } else {
                BLAS3_NONCONTIG_MIN_FMAS
            };
            if n_d <= 4 || p.saturating_mul(p1).saturating_mul(n_d) < min_fmas {
                apply_small_descendant_update(
                    u_col_base,
                    m_d,
                    n_d,
                    k1,
                    p1,
                    p2,
                    l11,
                    n_s,
                    l21,
                    m_s,
                    contig_c0,
                    bot_contig_r0,
                    rel_top,
                    rel_bot,
                );
                return Ok(());
            }

            let u_full = MatRef::from_strided_slice(&u_col_base[k1..], p, n_d, 1, m_d)?;
            let u1 = u_full.subrows(0, p1)?;

            if let Some(c0) = contig_c0 {
                {
                    let l11_mat = MatMut::from_col_major_slice_mut(l11, n_s, n_s)?;
                    let c11_dst = l11_mat.submatrix_mut(c0, c0, p1, p1)?;
                    gemmt_lower_into_with_frame(
                        1.0,
                        c11_dst,
                        -1.0,
                        u1,
                        u1.transpose(),
                        Par::Seq,
                        blas_frame.reborrow(),
                    )?;
                }
                if p2 == 0 {
                    return Ok(());
                }
                let u2 = u_full.subrows(p1, p2)?;
                return update_l21_contig_cols(
                    u2,
                    u1,
                    l21,
                    m_s,
                    n_s,
                    c0,
                    p1,
                    rel_bot,
                    bot_contig_r0,
                    contrib_buf,
                    blas_frame,
                );
            }

            // Two-run in-place BLAS-3 decomposition when `rel_top` splits into exactly two wide intervals!
            let c_a = rel_top[0] as usize;
            let mut split = 1_usize;
            while split < p1 && (rel_top[split] as usize) == c_a + split {
                split += 1;
            }
            let len_b = p1 - split;
            if split >= 8 && len_b >= 8 {
                let c_b = rel_top[split] as usize;
                if (rel_top[p1 - 1] as usize) - c_b + 1 == len_b {
                    let ua = u1.subrows(0, split)?;
                    let ub = u1.subrows(split, len_b)?;
                    {
                        let mut l11_mat = MatMut::from_col_major_slice_mut(l11, n_s, n_s)?;
                        gemmt_lower_into_with_frame(
                            1.0,
                            l11_mat
                                .reborrow_mut()
                                .submatrix_mut(c_a, c_a, split, split)?,
                            -1.0,
                            ua,
                            ua.transpose(),
                            Par::Seq,
                            blas_frame.reborrow(),
                        )?;
                        gemm_into_with_frame(
                            1.0,
                            l11_mat
                                .reborrow_mut()
                                .submatrix_mut(c_b, c_a, len_b, split)?,
                            -1.0,
                            ub,
                            ua.transpose(),
                            Par::Seq,
                            blas_frame.reborrow(),
                        )?;
                        gemmt_lower_into_with_frame(
                            1.0,
                            l11_mat.submatrix_mut(c_b, c_b, len_b, len_b)?,
                            -1.0,
                            ub,
                            ub.transpose(),
                            Par::Seq,
                            blas_frame.reborrow(),
                        )?;
                    }
                    if p2 > 0 {
                        let u2 = u_full.subrows(p1, p2)?;
                        update_l21_contig_cols(
                            u2,
                            ua,
                            l21,
                            m_s,
                            n_s,
                            c_a,
                            split,
                            rel_bot,
                            bot_contig_r0,
                            contrib_buf,
                            blas_frame.reborrow(),
                        )?;
                        update_l21_contig_cols(
                            u2,
                            ub,
                            l21,
                            m_s,
                            n_s,
                            c_b,
                            len_b,
                            rel_bot,
                            bot_contig_r0,
                            contrib_buf,
                            blas_frame,
                        )?;
                    }
                    return Ok(());
                }
            }

            let mut c_off = 0_usize;
            while c_off < p1 {
                let cb = (p1 - c_off).min(CONTRIB_STRIP_NB);
                let p_rem = p - c_off;
                let p2_rem = p_rem - cb;
                let u_rem = u_full.subrows(c_off, p_rem)?;
                let u1_strip = u_rem.subrows(0, cb)?;
                let contrib_slice = &mut contrib_buf[..p_rem * cb];

                if cb < 32 && p2_rem > 0 {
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
                    let mut contrib_mat =
                        MatMut::from_col_major_slice_mut(contrib_slice, p_rem, cb)?;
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

                scatter_subtract_split(
                    l11,
                    n_s,
                    l21,
                    m_s,
                    &rel_top[c_off..p1],
                    rel_bot,
                    cb,
                    contrib_slice,
                );
                c_off += cb;
            }
            Ok(())
        },
    )
}

/// Zero-allocation right-transposed lower triangular solve $B \leftarrow B L^{-\top}$ using
/// `48`-column (`2 * lcm(8, 6)`) direct AVX2 microkernel leaves (`<= 64` -> `0` workspace bytes)
/// and recursive `gemm_into_with_frame` off-diagonal updates for `> 48` columns.
fn trsm_right_lower_t_with_frame(
    l: MatRef<'_, f64>,
    b: MatMut<'_, f64>,
    mut blas_frame: WorkspaceFrame<'_>,
) -> Result<()> {
    let n = b.ncols();
    if b.nrows() == 0 || n == 0 {
        return Ok(());
    }
    if n <= SUPER_NB || (n <= 64 && b.nrows() < 64) {
        return trsm_lower_t_right_in_place(l, b, Par::Seq, &mut Workspace::new());
    }
    let blocks = n.div_ceil(SUPER_NB);
    let n1 = (blocks / 2) * SUPER_NB;
    let n2 = n - n1;
    let (mut b1, mut b2) = b.split_at_col_mut(n1)?;
    trsm_right_lower_t_with_frame(
        l.submatrix(0, 0, n1, n1)?,
        b1.reborrow_mut(),
        blas_frame.reborrow(),
    )?;
    gemm_into_with_frame(
        1.0,
        b2.reborrow_mut(),
        -1.0,
        b1.as_ref(),
        l.submatrix(n1, 0, n2, n1)?.transpose(),
        Par::Seq,
        blas_frame.reborrow(),
    )?;
    trsm_right_lower_t_with_frame(l.submatrix(n1, n1, n2, n2)?, b2, blas_frame)
}

/// Blocked BLAS-3 Cholesky factorization on an L1/L2-resident `n_s × n_s` square diagonal block
/// `l11` (`SUPER_NB = 48` right-looking panels, copying only active lower-triangle entries into
/// `diag_tile` when `j1 < n_s` with zero strict-upper `.fill(0.0)`), owning its hardware-FMA frame.
#[allow(
    clippy::too_many_arguments,
    reason = "outlined FMA boundary for right-looking diagonally-dominant supernode panel Cholesky"
)]
#[inline(never)]
fn factor_dom_square_fma(
    l11: &mut [f64],
    n_s: usize,
    s0_col: usize,
    diag_tile: &mut [f64; SUPER_NB * SUPER_NB],
    empty_ws: &mut Workspace,
    sum_ln_diag: &mut f64,
    comp_ln_diag: &mut f64,
    mut blas_frame: WorkspaceFrame<'_>,
) -> Result<()> {
    with_fma(
        #[inline(always)]
        || {
            let mut j0 = 0_usize;
            while j0 < n_s {
                let nb = (n_s - j0).min(SUPER_NB);
                let j1 = j0 + nb;
                for c in 0..nb {
                    let col = j0 + c;
                    {
                        let (left_p, right_p) = l11.split_at_mut(col * n_s);
                        let dst_cur = &mut right_p[col..j1];
                        let mut prev = j0;
                        while prev + 4 <= col {
                            let c0 = left_p[prev * n_s + col];
                            let c1 = left_p[(prev + 1) * n_s + col];
                            let c2 = left_p[(prev + 2) * n_s + col];
                            let c3 = left_p[(prev + 3) * n_s + col];
                            let s0 = &left_p[prev * n_s + col..prev * n_s + j1];
                            let s1 = &left_p[(prev + 1) * n_s + col..(prev + 1) * n_s + j1];
                            let s2 = &left_p[(prev + 2) * n_s + col..(prev + 2) * n_s + j1];
                            let s3 = &left_p[(prev + 3) * n_s + col..(prev + 3) * n_s + j1];
                            for (r, dst) in dst_cur.iter_mut().enumerate() {
                                let t0 = (-c0).mul_add(s0[r], *dst);
                                let t1 = (-c1).mul_add(s1[r], t0);
                                let t2 = (-c2).mul_add(s2[r], t1);
                                *dst = (-c3).mul_add(s3[r], t2);
                            }
                            prev += 4;
                        }
                        while prev < col {
                            let l_cp = left_p[prev * n_s + col];
                            if l_cp != 0.0 {
                                let src_prev = &left_p[prev * n_s + col..prev * n_s + j1];
                                for (dst, &src) in dst_cur.iter_mut().zip(src_prev) {
                                    *dst = (-l_cp).mul_add(src, *dst);
                                }
                            }
                            prev += 1;
                        }
                    }
                    let d = l11[col * n_s + col];
                    if !(d > 0.0 && d.is_finite()) {
                        return Err(Error::NotPositiveDefinite {
                            pivot_index: s0_col + col,
                            pivot_value: d,
                        });
                    }
                    let l_kk = d.sqrt();
                    l11[col * n_s + col] = l_kk;
                    let inv = 1.0 / l_kk;
                    for val in &mut l11[col * n_s + col + 1..col * n_s + j1] {
                        *val *= inv;
                    }
                    neumaier_add(sum_ln_diag, comp_ln_diag, l_kk.ln());
                }
                if j1 < n_s {
                    let trail_n = n_s - j1;
                    for c in 0..nb {
                        diag_tile[c * nb + c..(c + 1) * nb]
                            .copy_from_slice(&l11[(j0 + c) * n_s + j0 + c..(j0 + c) * n_s + j1]);
                    }
                    let l_diag_nb = MatRef::from_col_major_slice(&diag_tile[..nb * nb], nb, nb)?;
                    let mut l11_mat = MatMut::from_col_major_slice_mut(l11, n_s, n_s)?;
                    trsm_lower_t_right_in_place(
                        l_diag_nb,
                        l11_mat.reborrow_mut().submatrix_mut(j1, j0, trail_n, nb)?,
                        Par::Seq,
                        empty_ws,
                    )?;
                    let (left_11, right_11) = l11_mat.split_at_col_mut(j1)?;
                    let l_sub = left_11.as_ref().submatrix(j1, j0, trail_n, nb)?;
                    let l_trail = right_11.subrows_mut(j1, trail_n)?;
                    if trail_n <= 96 {
                        gemmt_lower_into_with_frame(
                            1.0,
                            l_trail,
                            -1.0,
                            l_sub,
                            l_sub.transpose(),
                            Par::Seq,
                            blas_frame.reborrow(),
                        )?;
                    } else {
                        syrk_lower_into_with_frame(
                            1.0,
                            l_trail,
                            -1.0,
                            l_sub,
                            Par::Seq,
                            blas_frame.reborrow(),
                        )?;
                    }
                }
                j0 = j1;
            }
            Ok(())
        },
    )
}

/// Outlined hardware-FMA Cholesky panel factorization for narrow (`n_s <= 8`) diagonally-dominant
/// supernodes, factoring `l11` and solving `l21` in a single L1-resident pass.
#[inline(never)]
fn factor_dom_small_panel_fma(
    l11: &mut [f64],
    l21: &mut [f64],
    s0: usize,
    n_s: usize,
    m_s: usize,
    sum_ln_diag: &mut f64,
    comp_ln_diag: &mut f64,
) -> Result<()> {
    with_fma(
        #[inline(always)]
        || {
            for col in 0..n_s {
                for prev in 0..col {
                    let l_cp = l11[prev * n_s + col];
                    if l_cp != 0.0 {
                        let (left_part, right_part) = l11.split_at_mut(col * n_s);
                        let src_prev = &left_part[prev * n_s + col..(prev + 1) * n_s];
                        let dst_cur = &mut right_part[col..n_s];
                        for (dst, &src) in dst_cur.iter_mut().zip(src_prev) {
                            *dst = (-l_cp).mul_add(src, *dst);
                        }
                    }
                }
                let d = l11[col * n_s + col];
                if !(d > 0.0 && d.is_finite()) {
                    return Err(Error::NotPositiveDefinite {
                        pivot_index: s0 + col,
                        pivot_value: d,
                    });
                }
                let l_kk = d.sqrt();
                l11[col * n_s + col] = l_kk;
                let inv = 1.0 / l_kk;
                for val in &mut l11[col * n_s + col + 1..(col + 1) * n_s] {
                    *val *= inv;
                }
                if m_s > 0 {
                    let (prev_21, cur_21_rest) = l21.split_at_mut(col * m_s);
                    let dst_21 = &mut cur_21_rest[..m_s];
                    let mut p = 0_usize;
                    while p + 4 <= col {
                        let c0 = l11[p * n_s + col];
                        let c1 = l11[(p + 1) * n_s + col];
                        let c2 = l11[(p + 2) * n_s + col];
                        let c3 = l11[(p + 3) * n_s + col];
                        let s0_21 = &prev_21[p * m_s..(p + 1) * m_s];
                        let s1_21 = &prev_21[(p + 1) * m_s..(p + 2) * m_s];
                        let s2_21 = &prev_21[(p + 2) * m_s..(p + 3) * m_s];
                        let s3_21 = &prev_21[(p + 3) * m_s..(p + 4) * m_s];
                        for (r, dst) in dst_21.iter_mut().enumerate() {
                            let t0 = (-c0).mul_add(s0_21[r], *dst);
                            let t1 = (-c1).mul_add(s1_21[r], t0);
                            let t2 = (-c2).mul_add(s2_21[r], t1);
                            *dst = (-c3).mul_add(s3_21[r], t2);
                        }
                        p += 4;
                    }
                    while p < col {
                        let cp = l11[p * n_s + col];
                        if cp != 0.0 {
                            let sp_21 = &prev_21[p * m_s..(p + 1) * m_s];
                            for (dst, &src) in dst_21.iter_mut().zip(sp_21) {
                                *dst = (-cp).mul_add(src, *dst);
                            }
                        }
                        p += 1;
                    }
                    for val in dst_21 {
                        *val *= inv;
                    }
                }
                neumaier_add(sum_ln_diag, comp_ln_diag, l_kk.ln());
            }
            Ok(())
        },
    )
}

/// Outlined hardware-FMA panel factorization with `PivotProbe` / CRT minor certification for
/// non-diagonally-dominant supernodes.
#[allow(
    clippy::too_many_arguments,
    reason = "outlined FMA boundary for PivotProbe-certified non-dominant supernode panels"
)]
#[inline(never)]
fn factor_nondom_panel_fma(
    sym: &SymbolicInner,
    l_values_before: &[f64],
    fused: &mut bool,
    scaled: bool,
    scale_exps: &[i32],
    probes: &mut [PivotProbe],
    c_values: &[f64],
    orig_diag: &[f64],
    relative_roundoff: f64,
    s0: usize,
    s1: usize,
    n_s: usize,
    m_s: usize,
    r_s_slice: &[u32],
    l11: &mut [f64],
    l21: &mut [f64],
    diag_tile: &mut [f64; SUPER_NB * SUPER_NB],
    empty_ws: &mut Workspace,
    sum_ln_diag: &mut f64,
    comp_ln_diag: &mut f64,
    mut blas_frame: WorkspaceFrame<'_>,
) -> Result<()> {
    with_fma(
        #[inline(always)]
        || {
            let mut j0 = 0_usize;
            while j0 < n_s {
                let nb = (n_s - j0).min(SUPER_NB);
                let j1 = j0 + nb;
                let mut certified_mask = 0_u64;

                for c in 0..nb {
                    let col = j0 + c;
                    let k = s0 + col;

                    for prev in j0..col {
                        let l_cp = l11[prev * n_s + col];
                        let prev_probe = probes[s0 + prev];
                        probes[k].add(l_cp, prev_probe);
                        if l_cp != 0.0 {
                            let (left_part, right_part) = l11.split_at_mut(col * n_s);
                            let src_prev = &left_part[prev * n_s + col..prev * n_s + j1];
                            let dst_cur = &mut right_part[col..j1];
                            for (dst, &src) in dst_cur.iter_mut().zip(src_prev) {
                                *dst = (-l_cp).mul_add(src, *dst);
                            }
                        }
                    }

                    let d = l11[col * n_s + col];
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
                            l_values_before,
                            l11,
                            l21,
                            s0,
                            s1,
                            n_s,
                            m_s,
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
                        l11[col * n_s + col] = l_kk;
                        let get = |i: usize, j: usize| {
                            let (hi, lo) = (i.max(j), i.min(j));
                            let target = hi as u32;
                            (sym.c_col_ptr[lo]..sym.c_col_ptr[lo + 1])
                                .find(|&pos| sym.c_row_idx[pos] == target)
                                .map_or(0.0, |pos| c_values[pos])
                        };
                        for r in (col + 1)..n_s {
                            l11[col * n_s + r] = cert_col.edge(s0 + r, get)?;
                        }
                        for (off, &g_row) in r_s_slice.iter().enumerate() {
                            l21[col * m_s + off] = cert_col.edge(g_row as usize, get)?;
                        }
                    } else {
                        l11[col * n_s + col] = l_kk;
                        for r in (col + 1)..j1 {
                            let quot = l11[col * n_s + r] / l_kk;
                            if !quot.is_finite() {
                                return Err(Error::NumericalInstability {
                                    detail: format!(
                                        "non-finite off-diagonal Cholesky factor entry at ({}, {k})",
                                        s0 + r
                                    ),
                                });
                            }
                            l11[col * n_s + r] = quot;
                        }
                    }

                    probes[k] = state;
                    neumaier_add(sum_ln_diag, comp_ln_diag, l_kk.ln());
                }

                if j1 < n_s || m_s > 0 {
                    if certified_mask == 0 {
                        if j1 < n_s {
                            for c in 0..nb {
                                diag_tile[c * nb + c..(c + 1) * nb].copy_from_slice(
                                    &l11[(j0 + c) * n_s + j0 + c..(j0 + c) * n_s + j1],
                                );
                            }
                            let l_diag_nb =
                                MatRef::from_col_major_slice(&diag_tile[..nb * nb], nb, nb)?;
                            let l11_mat = MatMut::from_col_major_slice_mut(l11, n_s, n_s)?;
                            let l_below_11 = l11_mat.submatrix_mut(j1, j0, n_s - j1, nb)?;
                            trsm_lower_t_right_in_place(l_diag_nb, l_below_11, Par::Seq, empty_ws)?;
                        }
                        if m_s > 0 {
                            let l11_ref = MatRef::from_col_major_slice(l11, n_s, n_s)?;
                            let l_diag_nb = l11_ref.submatrix(j0, j0, nb, nb)?;
                            let l21_mat = MatMut::from_col_major_slice_mut(l21, m_s, n_s)?;
                            let l_below_21 = l21_mat.subcols_mut(j0, nb)?;
                            trsm_lower_t_right_in_place(l_diag_nb, l_below_21, Par::Seq, empty_ws)?;
                        }
                    } else {
                        for c in 0..nb {
                            let col = j0 + c;
                            let k = s0 + col;
                            let l_kk = l11[col * n_s + col];
                            if (certified_mask & (1_u64 << c)) == 0 {
                                for prev in j0..col {
                                    let l_cp = l11[prev * n_s + col];
                                    if l_cp != 0.0 {
                                        for r in j1..n_s {
                                            l11[col * n_s + r] = (-l_cp)
                                                .mul_add(l11[prev * n_s + r], l11[col * n_s + r]);
                                        }
                                        for r in 0..m_s {
                                            l21[col * m_s + r] = (-l_cp)
                                                .mul_add(l21[prev * m_s + r], l21[col * m_s + r]);
                                        }
                                    }
                                }
                                for r in j1..n_s {
                                    let quot = l11[col * n_s + r] / l_kk;
                                    if !quot.is_finite() {
                                        return Err(Error::NumericalInstability {
                                            detail: format!(
                                                "non-finite off-diagonal Cholesky factor entry at col {k}"
                                            ),
                                        });
                                    }
                                    l11[col * n_s + r] = quot;
                                }
                                for r in 0..m_s {
                                    let quot = l21[col * m_s + r] / l_kk;
                                    if !quot.is_finite() {
                                        return Err(Error::NumericalInstability {
                                            detail: format!(
                                                "non-finite off-diagonal Cholesky factor entry at col {k}"
                                            ),
                                        });
                                    }
                                    l21[col * m_s + r] = quot;
                                }
                            }
                        }
                    }

                    for c in 0..nb {
                        let col = j0 + c;
                        let k = s0 + col;
                        let pk = probes[k];
                        let col_11 = &l11[col * n_s..(col + 1) * n_s];
                        for (r_off, &val) in col_11[j1..n_s].iter().enumerate() {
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
                        if m_s > 0 {
                            let col_21 = &l21[col * m_s..(col + 1) * m_s];
                            for (&g_row, &val) in r_s_slice.iter().zip(col_21) {
                                if !val.is_finite() {
                                    return Err(Error::NumericalInstability {
                                        detail: format!(
                                            "non-finite off-diagonal Cholesky factor entry at ({g_row}, {k})"
                                        ),
                                    });
                                }
                                probes[g_row as usize].add(val, pk);
                            }
                        }
                    }
                }

                if j1 < n_s {
                    let trail_n = n_s - j1;
                    let l11_mat = MatMut::from_col_major_slice_mut(l11, n_s, n_s)?;
                    let (left_11, right_11) = l11_mat.split_at_col_mut(j1)?;
                    let l_sub_diag = left_11.as_ref().submatrix(j1, j0, trail_n, nb)?;
                    let l_trail_diag = right_11.subrows_mut(j1, trail_n)?;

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
                        let l21_mat = MatMut::from_col_major_slice_mut(l21, m_s, n_s)?;
                        let (left_21, right_21) = l21_mat.split_at_col_mut(j1)?;
                        let l_off_pan = left_21.as_ref().subcols(j0, nb)?;
                        gemm_into_with_frame(
                            1.0,
                            right_21,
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
            Ok(())
        },
    )
}

/// Execute left-looking supernodal BLAS-3 numeric Cholesky factorization using an L1/L2-hot
/// `front_buf` (`L_11`, `<= 512 KiB`), zero-copy in-place assembly inside `l21_buf` (`L_21`), and
/// immediate per-supernode extraction into exact `l_values` with strictly zero heap allocations.
#[allow(
    clippy::too_many_arguments,
    reason = "numeric supernodal driver borrows disjoint factor and pre-allocated workspace slices"
)]
pub(crate) fn factor_supernodal(
    sym: &SymbolicInner,
    sn: &SupernodalSymbolic,
    l_values: &mut [f64],
    fused: &mut bool,
    scaled: bool,
    scale_exps: &[i32],
    probes: &mut Vec<PivotProbe>,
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
        probes.clear();
        probes.resize(n, PivotProbe::default());
    }

    for s in 0..n_super {
        let s0 = sn.sn_col_ptr[s];
        let s1 = sn.sn_col_ptr[s + 1];
        let n_s = s1 - s0;
        let r_s_slice = sn_off_rows(&sym.row_starts, &sym.l_col_ptr, &sym.l_row_idx, s1);
        let m_s = r_s_slice.len();
        let l21_s_base = sn.sn_l21_offset[s];
        let l21_s_len = m_s * n_s;

        let l11 = &mut front_buf[..n_s * n_s];
        if n_s <= 32 {
            l11.fill(0.0);
        } else {
            for c in 0..n_s {
                l11[c * n_s + c..(c + 1) * n_s].fill(0.0);
            }
        }
        if l21_s_len > 0 {
            l21_buf[l21_s_base..l21_s_base + l21_s_len].fill(0.0);
        }

        let c_range = sym.c_col_ptr[s0]..sym.c_col_ptr[s1];
        {
            let l21_init = if l21_s_len > 0 {
                &mut l21_buf[l21_s_base..l21_s_base + l21_s_len]
            } else {
                &mut []
            };
            for (&dst_off, &val) in sn.sn_init_off[c_range.clone()]
                .iter()
                .zip(&c_values[c_range])
            {
                if (dst_off & L21_INIT_TAG) == 0 {
                    l11[dst_off as usize] = val;
                } else {
                    l21_init[(dst_off & !L21_INIT_TAG) as usize] = val;
                }
            }
        }

        let mut d_cur = desc_head[s];
        if d_cur != u32::MAX {
            let rs_global_contig =
                m_s > 0 && ((r_s_slice[m_s - 1] - r_s_slice[0]) as usize + 1 == m_s);
            let rs_first = if m_s > 0 { r_s_slice[0] as usize } else { 0 };
            let mut row_map_ready = false;

            while d_cur != u32::MAX {
                let d = d_cur as usize;
                let next_d = desc_next[d];

                let d1 = sn.sn_col_ptr[d + 1];
                let n_d = d1 - sn.sn_col_ptr[d];
                let r_d_slice = sn_off_rows(&sym.row_starts, &sym.l_col_ptr, &sym.l_row_idx, d1);
                let m_d = r_d_slice.len();

                let k1 = next_row_pos[d] as usize;
                let mut k2 = k1 + 1;
                let s1_u32 = s1 as u32;
                while k2 < m_d && r_d_slice[k2] < s1_u32 {
                    k2 += 1;
                }
                let p1 = k2 - k1;
                let p2 = m_d - k2;
                let p = p1 + p2;

                let contig_c0 = if (r_d_slice[k2 - 1] - r_d_slice[k1]) as usize + 1 == p1 {
                    Some((r_d_slice[k1] as usize) - s0)
                } else {
                    for (i, &r) in r_d_slice[k1..k2].iter().enumerate() {
                        rel_rows[i] = r - (s0 as u32);
                    }
                    None
                };

                let bot_contig_r0 = if p2 == 0 {
                    None
                } else if rs_global_contig {
                    if (r_d_slice[m_d - 1] - r_d_slice[k2]) as usize + 1 == p2 {
                        let r0 = (r_d_slice[k2] as usize) - rs_first;
                        if contig_c0.is_none() {
                            for i in 0..p2 {
                                rel_rows[p1 + i] = (r0 + i) as u32;
                            }
                        }
                        Some(r0)
                    } else {
                        for (i, &r) in r_d_slice[k2..m_d].iter().enumerate() {
                            rel_rows[p1 + i] = r - (rs_first as u32);
                        }
                        None
                    }
                } else {
                    if !row_map_ready {
                        for (idx, &r) in r_s_slice.iter().enumerate() {
                            row_map[r as usize] = idx as u32;
                        }
                        row_map_ready = true;
                    }
                    for (i, &r) in r_d_slice[k2..m_d].iter().enumerate() {
                        rel_rows[p1 + i] = row_map[r as usize];
                    }
                    let r0 = rel_rows[p1] as usize;
                    if (rel_rows[p - 1] as usize) - r0 + 1 == p2 {
                        Some(r0)
                    } else {
                        None
                    }
                };

                let (rel_top, rel_bot) = rel_rows[..p].split_at(p1);
                let l21_d_base = sn.sn_l21_offset[d];
                let (u_col_base, l21_s) =
                    borrow_l21_pair_mut(l21_buf, l21_d_base, m_d * n_d, l21_s_base, l21_s_len)?;
                apply_descendant_update_fma(
                    u_col_base,
                    m_d,
                    n_d,
                    k1,
                    p1,
                    p2,
                    l11,
                    n_s,
                    l21_s,
                    m_s,
                    contig_c0,
                    bot_contig_r0,
                    rel_top,
                    rel_bot,
                    contrib_buf,
                    blas_frame.reborrow(),
                )?;

                next_row_pos[d] = k2 as u32;
                if k2 < m_d {
                    let next_s = sn.col_to_sn[r_d_slice[k2] as usize] as usize;
                    desc_next[d] = desc_head[next_s];
                    desc_head[next_s] = d as u32;
                }
                d_cur = next_d;
            }
        }

        let l21 = if l21_s_len > 0 {
            &mut l21_buf[l21_s_base..l21_s_base + l21_s_len]
        } else {
            &mut []
        };

        if diag_dominant && n_s <= 8 {
            factor_dom_small_panel_fma(
                l11,
                l21,
                s0,
                n_s,
                m_s,
                &mut sum_ln_diag,
                &mut comp_ln_diag,
            )?;
        } else if diag_dominant {
            factor_dom_square_fma(
                l11,
                n_s,
                s0,
                &mut diag_tile,
                &mut empty_ws,
                &mut sum_ln_diag,
                &mut comp_ln_diag,
                blas_frame.reborrow(),
            )?;
            if m_s > 0 {
                let l11_ref = MatRef::from_col_major_slice(l11, n_s, n_s)?;
                let l21_mut = MatMut::from_col_major_slice_mut(l21, m_s, n_s)?;
                trsm_right_lower_t_with_frame(l11_ref, l21_mut, blas_frame.reborrow())?;
            }
        } else {
            factor_nondom_panel_fma(
                sym,
                &l_values[..sym.l_col_ptr[s0]],
                fused,
                scaled,
                scale_exps,
                probes,
                c_values,
                orig_diag,
                relative_roundoff,
                s0,
                s1,
                n_s,
                m_s,
                r_s_slice,
                l11,
                l21,
                &mut diag_tile,
                &mut empty_ws,
                &mut sum_ln_diag,
                &mut comp_ln_diag,
                blas_frame.reborrow(),
            )?;
        }

        // Immediately extract exact structural nonzeros of `s` while `l11` and `l21` are hot!
        let ext_start = sn.sn_extract_ptr[s] as usize;
        let ext_end = sn.sn_extract_ptr[s + 1] as usize;
        extract_supernode_to_exact_csc(
            sym,
            &sn.extract_runs[ext_start..ext_end],
            &sn.extract_rel_rows,
            s0,
            n_s,
            m_s,
            l11,
            l21,
            l_values,
        );

        // `L_21^{(s)}` is already in place inside `l21_buf[l21_s_base..]`; link directly!
        if m_s > 0 {
            let first_target = sn.col_to_sn[r_s_slice[0] as usize] as usize;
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

        match (chol_simp.selected_inverse(), chol_sup.selected_inverse()) {
            (Ok(sel_simp), Ok(sel_sup)) => {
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
            (Err(Error::NumericalInstability { .. }), Err(Error::NumericalInstability { .. }))
                if chol_simp.fused && chol_sup.fused =>
            {
                assert!(matches!(
                    sparse_spd_trace_ainv_b(&chol_simp, mat.as_view()),
                    Err(Error::NumericalInstability { .. })
                ));
                assert!(matches!(
                    sparse_spd_trace_ainv_b(&chol_sup, mat.as_view()),
                    Err(Error::NumericalInstability { .. })
                ));
            }
            (r_simp, r_sup) => panic!(
                "{label}: mismatched or unexpected SelInv outcomes: simp={r_simp:?}, sup={r_sup:?}"
            ),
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
    fn relaxed_supernodal_3d_neighboring_cubes_match_simplicial() {
        // Odd (7^3 = 343) and even (8^3 = 512) 3D cubes exercise 8-wide leaf amalgamation,
        // zero-copy L21_INIT_TAG assembly inside l21_buf, multi-run L21 subtraction, and
        // SUPER_NB = 48 panel boundaries against exact 4-column simplicial elimination.
        for side in [7_usize, 8] {
            let g = build_3d_grid(side, true);
            assert_supernodal_matches_simplicial(&format!("grid3d_{side}cube"), &g, 1e-12);
        }
    }

    #[test]
    #[ignore = "manual release profiling breakdown for 3D Poisson supernodal stages"]
    #[allow(
        clippy::print_stdout,
        reason = "manual ignored profiling test prints per-stage microsecond breakdown"
    )]
    fn profile_3d_poisson_breakdown() {
        use std::time::Instant;

        let build_bench_3d = |side: usize| -> CscMat {
            let plane = side * side;
            let n = plane * side;
            let mut triplets = Vec::with_capacity(7 * n);
            for z in 0..side {
                for y in 0..side {
                    for x in 0..side {
                        let idx = z * plane + y * side + x;
                        let mut deg = 0.0_f64;
                        for (cond, nb) in [
                            (z > 0, idx.wrapping_sub(plane)),
                            (z + 1 < side, idx + plane),
                            (y > 0, idx.wrapping_sub(side)),
                            (y + 1 < side, idx + side),
                            (x > 0, idx.wrapping_sub(1)),
                            (x + 1 < side, idx + 1),
                        ] {
                            if cond {
                                triplets.push((nb, idx, -1.0));
                                deg += 1.0;
                            }
                        }
                        triplets.push((idx, idx, deg + 0.01));
                    }
                }
            }
            CscMat::from_triplets(n, n, &triplets).unwrap()
        };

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

        for side in [10_usize, 15, 16, 17, 23, 24, 25, 32] {
            let a = build_bench_3d(side);
            let view = a.as_view();
            let n = a.nrows();
            let rhs: Vec<f64> = (0..n).map(|i| (i as f64 * 0.17).sin()).collect();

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
                let x = SparseCholesky::factor(&a)
                    .and_then(|f| f.solve(&rhs))
                    .unwrap();
                std::hint::black_box(&x);
                t_full.push(t0.elapsed().as_secs_f64() * 1e6);
            }
            t_full.sort_by(f64::total_cmp);

            let mut sn_flops = 0_u128;
            let mut stored_lower_sum = 0_usize;
            let mut hist = [0_usize; 6];
            for s in 0..sn.n_super {
                let s1 = sn.sn_col_ptr[s + 1];
                let n_s = s1 - sn.sn_col_ptr[s];
                let m_s = sn_off_rows(
                    &sym.inner.row_starts,
                    &sym.inner.l_col_ptr,
                    &sym.inner.l_row_idx,
                    s1,
                )
                .len();
                stored_lower_sum += n_s * (n_s + 1) / 2 + m_s * n_s;
                let (ns128, ms128) = (n_s as u128, m_s as u128);
                sn_flops +=
                    (ns128 * ns128 * ns128) / 3 + ms128 * ns128 * ns128 + ms128 * ms128 * ns128;
                let b = match n_s {
                    1..=4 => 0,
                    5..=8 => 1,
                    9..=32 => 2,
                    33..=64 => 3,
                    65..=128 => 4,
                    _ => 5,
                };
                hist[b] += 1;
            }

            println!(
                "3D side={side} (N={n}): exact_nnz={}, pad_nnz={} ({:.1}%), l_row_idx={}, ext_runs={}, ext_rel={}, sn_flops={:.1}M ({:.2}GF/s), front_kb={}, peak_l21_kb={}, n_super={}, ws_kb={} | analyze={:.0} us, refactor={:.0} us, full+solve={:.0} us (min={:.0} us) | hist={hist:?}",
                sym.nnz_l(),
                stored_lower_sum,
                100.0 * (stored_lower_sum as f64 / sym.nnz_l() as f64 - 1.0),
                sym.inner.l_row_idx.len(),
                sn.extract_runs.len(),
                sn.extract_rel_rows.len(),
                sn_flops as f64 / 1e6,
                (sn_flops as f64 / 1e9) / (t_refac[samples / 2] * 1e-6),
                (sn.max_front_elems * 8) / 1024,
                (sn.peak_l21_elems * 8) / 1024,
                sn.n_super,
                ws_bytes / 1024,
                t_sym[samples / 2],
                t_refac[samples / 2],
                t_full[samples / 2],
                t_full[0],
            );
        }
    }
}
