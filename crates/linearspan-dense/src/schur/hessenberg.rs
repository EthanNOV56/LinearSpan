//! Blocked panel compact-WY Householder reduction to upper Hessenberg form (`dgehrd` + `dlahr2`),
//! vectorized unblocked remainder (`dgehd2`), and backward orthogonal basis accumulation (`dorghr`).

use linearspan_blas::{
    axpy, blas1::with_fma, blas2::gemv_panel_into, blas3::gemm_workspace_bytes,
    householder_reflector, transpose_tile_col_to_row,
};
use linearspan_core::{Error, Mat, MatMut, MatRef, Par, Result, Workspace, WorkspaceFrame};

use crate::spectral::{checked_reflector, internal_error};

use super::{balance::upper_hessenberg, panel_gemm_with_frame};

/// Maximum panel width for blocked Hessenberg reduction (`dgehrd` / `dlahr2`).
#[cfg(not(miri))]
pub(super) const HESS_NB_MAX: usize = 32;
#[cfg(miri)]
pub(super) const HESS_NB_MAX: usize = 16;

/// Active submatrix threshold below which direct register-blocked backward reflector accumulation
/// beats building and applying compact-WY triangular factors.
const DIRECT_Z_LIMIT: usize = 48;

/// Upper bound in bytes on the [`WorkspaceFrame`] capacity needed by
/// [`reduce_to_hessenberg_in_frame`] for an $n \times n$ matrix.
pub(super) fn hessenberg_workspace_bytes(n: usize, want_z: bool, par: Par) -> Result<usize> {
    if n <= 2 {
        return Ok(0);
    }
    let overflow = || Error::AllocationFailed {
        bytes: usize::MAX,
        align: 64,
    };
    let nb = HESS_NB_MAX.min(n);
    let panel_elems = n.checked_mul(nb).ok_or_else(overflow)?;
    let taus_bytes = Workspace::bytes_for::<f64>(n)?;
    let y_bytes = Workspace::bytes_for::<f64>(panel_elems)?;
    let t_store_bytes = if want_z {
        Workspace::bytes_for::<f64>(panel_elems)?
    } else {
        Workspace::bytes_for::<f64>(nb * nb)?
    };
    let wy_w_bytes = Workspace::bytes_for::<f64>(panel_elems)?
        .checked_add(Workspace::bytes_for::<f64>(n)?)
        .ok_or_else(overflow)?;
    let gemm_bytes = gemm_workspace_bytes(n, n, nb, par)?.max(gemm_workspace_bytes(nb, n, n, par)?);
    taus_bytes
        .checked_add(y_bytes)
        .and_then(|b| b.checked_add(t_store_bytes))
        .and_then(|b| b.checked_add(wy_w_bytes))
        .and_then(|b| b.checked_add(gemm_bytes))
        .ok_or_else(overflow)
}

/// Choose adaptive power-of-two panel width (`32 -> 16 -> 8`) for remaining active span `rem`
/// (`rem = ihi - k0`), returning `0` when the remaining columns should use the vectorized
/// unblocked `dgehd2` finish.
#[inline]
const fn choose_panel_nb(rem: usize) -> usize {
    if HESS_NB_MAX >= 32 && rem > 40 {
        32
    } else if rem > 22 {
        16
    } else if rem > 11 {
        8
    } else {
        0
    }
}

/// Four-way row-major FMA update `dst[0..n] += sum_p coeff(p) * src[p * n .. (p + 1) * n]`.
/// Must be called inside `with_fma` so LLVM vectorizes across all `n` right-hand-side columns.
#[inline(always)]
fn wy_rows_4way(dst: &mut [f64], src: &[f64], coeff: impl Fn(usize) -> f64) {
    let n = dst.len();
    if n == 0 {
        return;
    }
    let count = src.len() / n;
    let mut p = 0_usize;
    while p + 4 <= count {
        let rows = &src[p * n..(p + 4) * n];
        let (r0, rows) = rows.split_at(n);
        let (r1, rows) = rows.split_at(n);
        let (r2, r3) = rows.split_at(n);
        let w0 = coeff(p);
        let w1 = coeff(p + 1);
        let w2 = coeff(p + 2);
        let w3 = coeff(p + 3);
        for ((((d, &a0), &a1), &a2), &a3) in dst
            .iter_mut()
            .zip(r0.iter())
            .zip(r1.iter())
            .zip(r2.iter())
            .zip(r3.iter())
        {
            let x = w0.mul_add(a0, *d);
            let y = w1.mul_add(a1, x);
            let z = w2.mul_add(a2, y);
            *d = w3.mul_add(a3, z);
        }
        p += 4;
    }
    for (idx, row) in src[p * n..].chunks_exact(n).enumerate() {
        let w = coeff(p + idx);
        for (d, &a) in dst.iter_mut().zip(row.iter()) {
            *d = w.mul_add(a, *d);
        }
    }
}

/// Apply compact-WY block reflector $(I_m - V \operatorname{op}(T) V^\top)$ from the left to
/// $m \times n_c$ matrix `c` in place using `frame`, storing $W$ ($k \times n_c$) in row-major
/// layout so all triangular steps vectorize across `n_c` columns while BLAS-3 GEMM operates
/// directly on row-major $W$ with zero intermediate tile transposes.
///
/// - `v` ($m \times k$, $m \ge k$) is unit lower trapezoidal (strict upper triangle and diagonal
///   are ignored; implicit `1.0` on diagonal and `0.0` above diagonal).
/// - `t` ($k \times k$) is upper triangular (`transpose_t == false` applies $I - V T V^\top$;
///   `transpose_t == true` applies $I - V T^\top V^\top$).
fn apply_wy_left_with_frame(
    v: MatRef<'_, f64>,
    t: MatRef<'_, f64>,
    mut c: MatMut<'_, f64>,
    transpose_t: bool,
    par: Par,
    frame: WorkspaceFrame<'_>,
) -> Result<()> {
    let m = v.nrows();
    let k = v.ncols();
    let n_c = c.ncols();
    if k == 0 || n_c == 0 {
        return Ok(());
    }
    let tail_rows = m - k;
    let (w_buf, frame) = frame.try_alloc::<f64>(k * n_c)?;
    let (tmp_row, mut rest_frame) = frame.try_alloc::<f64>(n_c)?;

    // 1. Copy C1 = C[0..k, 0..n_c] into row-major W (k x n_c) and apply W <- V1^T * C1 in place.
    transpose_tile_col_to_row(
        c.as_ref().subrows(0, k)?,
        MatMut::from_row_major_slice_mut(w_buf, k, n_c)?,
    )
    .map_err(internal_error)?;
    with_fma(
        #[inline(always)]
        || {
            for r in 0..k {
                let (head, tail) = w_buf.split_at_mut((r + 1) * n_c);
                let dst = &mut head[r * n_c..];
                wy_rows_4way(dst, tail, |i| v[(r + 1 + i, r)]);
            }
        },
    );

    // 2. W <- W + V2^T * C2 via BLAS-3 GEMM directly into row-major W.
    if tail_rows > 0 {
        let v2 = v.subrows(k, tail_rows)?;
        let c2 = c.as_ref().subrows(k, tail_rows)?;
        let w_mat = MatMut::from_row_major_slice_mut(w_buf, k, n_c)?;
        panel_gemm_with_frame(
            1.0,
            w_mat,
            1.0,
            v2.transpose(),
            c2,
            par,
            rest_frame.reborrow(),
        )?;
    }

    // 3. W <- op(T) * W in place across contiguous length-`n_c` rows.
    with_fma(
        #[inline(always)]
        || {
            for step in 0..k {
                let r = if transpose_t { k - 1 - step } else { step };
                tmp_row.fill(0.0);
                if transpose_t {
                    wy_rows_4way(tmp_row, &w_buf[..(r + 1) * n_c], |p| t[(p, r)]);
                } else {
                    wy_rows_4way(tmp_row, &w_buf[r * n_c..], |p| t[(r, r + p)]);
                }
                w_buf[r * n_c..(r + 1) * n_c].copy_from_slice(tmp_row);
            }
        },
    );

    // 4. C2 <- C2 - V2 * W via BLAS-3 GEMM directly from row-major W.
    if tail_rows > 0 {
        let v2 = v.subrows(k, tail_rows)?;
        let w_ref = MatRef::from_row_major_slice(w_buf, k, n_c)?;
        let c2_mut = c.reborrow_mut().subrows_mut(k, tail_rows)?;
        panel_gemm_with_frame(1.0, c2_mut, -1.0, v2, w_ref, par, rest_frame)?;
    }

    // 5. W <- V1 * W in place (reverse row order), then C1 <- C1 - W.
    with_fma(
        #[inline(always)]
        || {
            for r in (0..k).rev() {
                let (head, tail) = w_buf.split_at_mut(r * n_c);
                let dst = &mut tail[..n_c];
                wy_rows_4way(dst, head, |p| v[(r, p)]);
            }
            for (r, row_src) in w_buf.chunks_exact(n_c).enumerate() {
                for (j, &val) in row_src.iter().enumerate() {
                    c[(r, j)] -= val;
                }
            }
        },
    );

    Ok(())
}

/// Apply compact-WY block reflector $(I_m - V T V^\top)$ during backward `dorghr` orthogonal basis
/// accumulation to $Z_{\text{sub}} = \begin{bmatrix} I_k & 0 \\ 0 & Q_{22} \end{bmatrix}$ ($m \times m$),
/// exploiting the exact zero off-diagonal and leading $I_k$ structure to skip $k$ columns in both
/// BLAS-3 GEMMs and all $V_1^\top C_1$ work.
fn apply_wy_dorghr_block(
    v: MatRef<'_, f64>,
    t: MatRef<'_, f64>,
    mut z_sub: MatMut<'_, f64>,
    par: Par,
    mut frame: WorkspaceFrame<'_>,
) -> Result<()> {
    let m = v.nrows();
    let k = v.ncols();
    if k == 0 {
        return Ok(());
    }
    let tail = m - k;

    // 1. Right `tail` columns `[0; Q_22]` (width `tail = m - k`):
    //    W_R = T * (V_2^T * Q_22), Q_22 <- Q_22 - V_2 * W_R, Z_12 <- -V_1 * W_R.
    if tail > 0 {
        let (w_r, sub_frame) = frame.reborrow().try_alloc::<f64>(k * tail)?;
        let (tmp_row, mut gemm_frame) = sub_frame.try_alloc::<f64>(tail)?;

        let v2 = v.subrows(k, tail)?;
        {
            let q22 = z_sub.as_ref().submatrix(k, k, tail, tail)?;
            let w_mat = MatMut::from_row_major_slice_mut(w_r, k, tail)?;
            panel_gemm_with_frame(
                0.0,
                w_mat,
                1.0,
                v2.transpose(),
                q22,
                par,
                gemm_frame.reborrow(),
            )?;
        }

        with_fma(
            #[inline(always)]
            || {
                for r in 0..k {
                    tmp_row.fill(0.0);
                    wy_rows_4way(tmp_row, &w_r[r * tail..], |p| t[(r, r + p)]);
                    w_r[r * tail..(r + 1) * tail].copy_from_slice(tmp_row);
                }
            },
        );

        {
            let w_ref = MatRef::from_row_major_slice(w_r, k, tail)?;
            let q22_mut = z_sub.reborrow_mut().submatrix_mut(k, k, tail, tail)?;
            panel_gemm_with_frame(1.0, q22_mut, -1.0, v2, w_ref, par, gemm_frame)?;
        }

        with_fma(
            #[inline(always)]
            || {
                for r in (0..k).rev() {
                    let (head, tail_rows) = w_r.split_at_mut(r * tail);
                    let dst = &mut tail_rows[..tail];
                    wy_rows_4way(dst, head, |p| v[(r, p)]);
                }
                for (r, row_src) in w_r.chunks_exact(tail).enumerate() {
                    for (j, &val) in row_src.iter().enumerate() {
                        z_sub[(r, k + j)] = -val;
                    }
                }
            },
        );
    }

    // 2. Left `k` columns `[I_k; 0]`:
    //    M = T * V_1^T (k x k upper-triangular product, strict lower explicitly zeroed for NaN-clean GEMM),
    //    Z_21 = -V_2 * M, Z_11 = I_k - V_1 * M.
    let (m_buf, gemm_frame) = frame.try_alloc::<f64>(k * k)?;
    with_fma(
        #[inline(always)]
        || {
            for c in 0..k {
                let col_off = c * k;
                for r in 0..=c {
                    let mut sum = t[(r, c)];
                    for p in r..c {
                        sum = t[(r, p)].mul_add(v[(c, p)], sum);
                    }
                    m_buf[col_off + r] = sum;
                }
                m_buf[col_off + c + 1..col_off + k].fill(0.0);
            }
        },
    );

    if tail > 0 {
        let v2 = v.subrows(k, tail)?;
        let m_ref = MatRef::from_col_major_slice(m_buf, k, k)?;
        let z21_mut = z_sub.reborrow_mut().submatrix_mut(k, 0, tail, k)?;
        panel_gemm_with_frame(0.0, z21_mut, -1.0, v2, m_ref, par, gemm_frame)?;
    }

    with_fma(
        #[inline(always)]
        || {
            for c in 0..k {
                let m_col = &m_buf[c * k..(c + 1) * k];
                for r in 0..k {
                    let mut sum = if r <= c { m_col[r] } else { 0.0 };
                    let p_lim = if r <= c { r } else { c + 1 };
                    for (p, &mp) in m_col.iter().enumerate().take(p_lim) {
                        sum = v[(r, p)].mul_add(mp, sum);
                    }
                    let diag = if r == c { 1.0 } else { 0.0 };
                    z_sub[(r, c)] = diag - sum;
                }
            }
        },
    );

    Ok(())
}

/// Reduce a panel of `nb` columns `k0 .. k0 + nb` (`k0 + nb + 1 < ihi`) via `dlahr2`,
/// computing compact-WY `t_mat` ($n_b \times n_b$) and right-product `y_mat`
/// (`(ihi - row_min) x nb`), then updating the trailing matrix via BLAS-3 GEMM.
#[allow(
    clippy::too_many_arguments,
    reason = "Internal dlahr2 panel kernel takes disjoint caller-checked views and scratch buffers."
)]
fn reduce_panel_dlahr2(
    h: &mut Mat<f64>,
    k0: usize,
    nb: usize,
    ihi: usize,
    row_min: usize,
    col_max: usize,
    taus_panel: &mut [f64],
    mut t_mat: MatMut<'_, f64>,
    mut y_mat: MatMut<'_, f64>,
    par: Par,
    mut frame: WorkspaceFrame<'_>,
) -> Result<()> {
    let m = ihi - k0 - 1;
    let y_rows = ihi - row_min;
    let mut e_panel = [0.0_f64; HESS_NB_MAX];
    let mut w_small = [0.0_f64; HESS_NB_MAX];
    let mut v_row = [0.0_f64; HESS_NB_MAX];

    for l in 0..nb {
        let k = k0 + l;
        if l > 0 {
            // Extract row `l - 1` of unit-lower-trapezoidal V[:, 0..l], stored directly in
            // H[k0 + l, k0 .. k0 + l] (since H[k0 + (l - 1) + 1, k0 + (l - 1)] == 1.0).
            for (c, slot) in v_row[..l].iter_mut().enumerate() {
                *slot = h[(k, k0 + c)];
            }

            // Right update of global column k = k0 + l across rows row_min..ihi:
            // H[row_min..ihi, k] -= Y[:, 0..l] * v_row[0..l].
            let y_prev = y_mat.as_ref().subcols(0, l)?;
            let mut h_mut = h.as_mut();
            let col_k =
                h_mut
                    .col_slice_mut(row_min, k, y_rows)
                    .ok_or_else(|| Error::InvalidInput {
                        detail: "Hessenberg panel requires column-major H".to_owned(),
                    })?;
            gemv_panel_into(1.0, col_k, -1.0, y_prev, &v_row[..l]).map_err(internal_error)?;

            // Left update of H[k0 + 1 .. ihi, k] by (I_m - V_l * T_l^T * V_l^T):
            // 1) w = V_l^T * c, split into top l x l unit-lower V_{l,1} and dense (m - l) x l V_{l,2}.
            with_fma(
                #[inline(always)]
                || {
                    for p in 0..l {
                        let mut sum = h[(k0 + 1 + p, k)];
                        for r in (p + 1)..l {
                            sum = h[(k0 + 1 + r, k0 + p)].mul_add(h[(k0 + 1 + r, k)], sum);
                        }
                        w_small[p] = sum;
                    }
                },
            );
            let tail_len = m - l;
            {
                let h_ref = h.as_ref();
                let v_l2 = h_ref.submatrix(k0 + 1 + l, k0, tail_len, l)?;
                let c_tail_view = h_ref.submatrix(k0 + 1 + l, k, tail_len, 1)?;
                let c_tail =
                    c_tail_view
                        .try_as_col_major_slice()
                        .ok_or_else(|| Error::InvalidInput {
                            detail: "Hessenberg panel requires column-major H".to_owned(),
                        })?;
                gemv_panel_into(1.0, &mut w_small[..l], 1.0, v_l2.transpose(), c_tail)
                    .map_err(internal_error)?;
            }

            // 2) w <- T_l^T * w (in-place reverse loop).
            with_fma(
                #[inline(always)]
                || {
                    for r in (0..l).rev() {
                        let mut acc = t_mat[(r, r)] * w_small[r];
                        for p in 0..r {
                            acc = t_mat[(p, r)].mul_add(w_small[p], acc);
                        }
                        w_small[r] = acc;
                    }
                },
            );

            // 3) c <- c - V_l * w.
            {
                let (left_cols, mut right_cols) = h.as_mut().split_at_col_mut(k)?;
                let v_l2 = left_cols.as_ref().submatrix(k0 + 1 + l, k0, tail_len, l)?;
                let c_tail = right_cols
                    .col_slice_mut(k0 + 1 + l, 0, tail_len)
                    .ok_or_else(|| Error::InvalidInput {
                        detail: "Hessenberg panel requires column-major H".to_owned(),
                    })?;
                gemv_panel_into(1.0, c_tail, -1.0, v_l2, &w_small[..l]).map_err(internal_error)?;
            }
            with_fma(
                #[inline(always)]
                || {
                    for r in 0..l {
                        let mut sum = w_small[r];
                        for (p, &wp) in w_small.iter().enumerate().take(r) {
                            sum = h[(k0 + 1 + r, k0 + p)].mul_add(wp, sum);
                        }
                        h[(k0 + 1 + r, k)] -= sum;
                    }
                },
            );
        }

        // Generate Householder reflector on H[k + 1 .. ihi, k] (length m - l >= 2).
        let sub_len = m - l;
        let (beta, tau) = {
            let mut h_mut = h.as_mut();
            let v_slice =
                h_mut
                    .col_slice_mut(k + 1, k, sub_len)
                    .ok_or_else(|| Error::InvalidInput {
                        detail: "Hessenberg panel requires column-major H".to_owned(),
                    })?;
            checked_reflector(householder_reflector(v_slice))?
        };
        // Note: H[k + 1, k] is now 1.0; save beta in e_panel[l] until panel trailing update completes.
        e_panel[l] = beta;
        taus_panel[l] = tau;

        for r in (l + 1)..nb {
            t_mat[(r, l)] = 0.0;
        }
        if tau == 0.0 {
            for r in 0..=l {
                t_mat[(r, l)] = 0.0;
            }
            if let Some(y_col) = y_mat.col_slice_mut(0, l, y_rows) {
                y_col.fill(0.0);
            } else {
                for r in 0..y_rows {
                    y_mat[(r, l)] = 0.0;
                }
            }
            continue;
        }

        // Compute Y[:, l] = tau * H^(0)[row_min..ihi, k + 1 .. ihi] * v_l[l..m]
        // (columns k + 1 .. ihi of H are untouched so far and equal H^(0)).
        {
            let h_ref = h.as_ref();
            let h_trail = h_ref.submatrix(row_min, k + 1, y_rows, sub_len)?;
            let v_view = h_ref.submatrix(k + 1, k, sub_len, 1)?;
            let v_slice = v_view
                .try_as_col_major_slice()
                .ok_or_else(|| Error::InvalidInput {
                    detail: "Hessenberg panel requires column-major H".to_owned(),
                })?;
            let y_col = y_mat
                .col_slice_mut(0, l, y_rows)
                .ok_or_else(|| Error::InvalidInput {
                    detail: "Hessenberg Y workspace must be column-major".to_owned(),
                })?;
            gemv_panel_into(0.0, y_col, tau, h_trail, v_slice).map_err(internal_error)?;

            if l > 0 {
                // z = V_l[l..m, 0..l]^T * v_l[l..m] (dense rectangular submatrix H[k+1..ihi, k0..k]).
                let v_prev_tail = h_ref.submatrix(k + 1, k0, sub_len, l)?;
                gemv_panel_into(
                    0.0,
                    &mut w_small[..l],
                    -tau,
                    v_prev_tail.transpose(),
                    v_slice,
                )
                .map_err(internal_error)?;

                // T[0..l, l] = T[0..l, 0..l] * (-tau * z), where w_small = -tau * z.
                with_fma(
                    #[inline(always)]
                    || {
                        for r in 0..l {
                            let mut sum = 0.0_f64;
                            for (c, &wc) in w_small.iter().enumerate().take(l).skip(r) {
                                sum = t_mat[(r, c)].mul_add(wc, sum);
                            }
                            t_mat[(r, l)] = sum;
                        }
                    },
                );

                // Y[:, l] += (H^(0) V_l T_l) * (-tau * V_l^T v_l) = Y[:, 0..l] * w_small[0..l].
                let (y_prev, mut y_cur) = y_mat.reborrow_mut().split_at_col_mut(l)?;
                let y_col_mut =
                    y_cur
                        .col_slice_mut(0, 0, y_rows)
                        .ok_or_else(|| Error::InvalidInput {
                            detail: "Hessenberg Y workspace must be column-major".to_owned(),
                        })?;
                gemv_panel_into(1.0, y_col_mut, 1.0, y_prev.as_ref(), &w_small[..l])
                    .map_err(internal_error)?;
            }
        }
        t_mat[(l, l)] = tau;
    }

    // 1. Right trailing BLAS-3 update on columns k0 + nb .. ihi, rows row_min .. ihi:
    //    H[row_min..ihi, k0+nb..ihi] -= Y[:, 0..nb] * (H[k0+nb..ihi, k0..k0+nb])^T.
    //    Note H[k0+nb, k0+nb-1] still holds 1.0, so H[k0+nb..ihi, k0..k0+nb] is 100% dense V_rem!
    let rem_active_cols = ihi - (k0 + nb);
    {
        let (left_h, mut right_h) = h.as_mut().split_at_col_mut(k0 + nb)?;
        let v_rem = left_h
            .as_ref()
            .submatrix(k0 + nb, k0, rem_active_cols, nb)?;
        let h_right_dst =
            right_h
                .reborrow_mut()
                .submatrix_mut(row_min, 0, y_rows, rem_active_cols)?;
        panel_gemm_with_frame(
            1.0,
            h_right_dst,
            -1.0,
            y_mat.as_ref(),
            v_rem.transpose(),
            par,
            frame.reborrow(),
        )?;
    }

    // 2. Restore subdiagonal betas into H[k0 + l + 1, k0 + l].
    for (l, &beta) in e_panel[..nb].iter().enumerate() {
        h[(k0 + l + 1, k0 + l)] = beta;
    }

    // 3. Left trailing BLAS-3 compact-WY update on rows k0 + 1 .. ihi, cols k0 + nb .. col_max:
    //    H[k0+1..ihi, k0+nb..col_max] <- (I_m - V * T^T * V^T) * H[k0+1..ihi, k0+nb..col_max].
    let rem_total_cols = col_max - (k0 + nb);
    if rem_total_cols > 0 {
        let (left_h, right_h) = h.as_mut().split_at_col_mut(k0 + nb)?;
        let v_full = left_h.as_ref().submatrix(k0 + 1, k0, m, nb)?;
        let c_trail = right_h.submatrix_mut(k0 + 1, 0, m, rem_total_cols)?;
        apply_wy_left_with_frame(v_full, t_mat.as_ref(), c_trail, true, par, frame)?;
    }

    Ok(())
}

/// Vectorized unblocked Hessenberg reduction (`dgehd2`) for remaining columns `k_start .. ihi - 2`.
fn reduce_unblocked_dgehd2(
    h: &mut Mat<f64>,
    k_start: usize,
    ihi: usize,
    row_min: usize,
    col_max: usize,
    taus_rem: &mut [f64],
    work: &mut [f64],
) -> Result<()> {
    if ihi <= k_start + 2 {
        return Ok(());
    }
    let y_rows = ihi - row_min;
    for k in k_start..(ihi - 2) {
        let m_sub = ihi - k - 1;
        let (beta, tau) = {
            let mut h_mut = h.as_mut();
            let col_slice =
                h_mut
                    .col_slice_mut(k + 1, k, m_sub)
                    .ok_or_else(|| Error::InvalidInput {
                        detail: "dgehd2 requires column-major H".to_owned(),
                    })?;
            checked_reflector(householder_reflector(col_slice))?
        };
        taus_rem[k - k_start] = tau;

        if tau != 0.0 {
            // 1. Left apply (I - tau v v^T) to H[k + 1 .. ihi, k + 1 .. col_max].
            let n_cols = col_max - (k + 1);
            if n_cols > 0 {
                let (left_h, mut right_h) = h.as_mut().split_at_col_mut(k + 1)?;
                let v_view = left_h.as_ref().submatrix(k + 1, k, m_sub, 1)?;
                let v_slice =
                    v_view
                        .try_as_col_major_slice()
                        .ok_or_else(|| Error::InvalidInput {
                            detail: "dgehd2 requires column-major H".to_owned(),
                        })?;
                let c_sub = right_h.as_ref().submatrix(k + 1, 0, m_sub, n_cols)?;
                let w = &mut work[..n_cols];
                gemv_panel_into(0.0, w, tau, c_sub.transpose(), v_slice).map_err(internal_error)?;
                for (j, &wj) in w.iter().enumerate() {
                    if wj != 0.0 {
                        let dst = right_h.col_slice_mut(k + 1, j, m_sub).ok_or_else(|| {
                            Error::InvalidInput {
                                detail: "dgehd2 requires column-major H".to_owned(),
                            }
                        })?;
                        axpy(-wj, v_slice, dst).map_err(internal_error)?;
                    }
                }
            }

            // 2. Right apply (I - tau v v^T) to H[row_min .. ihi, k + 1 .. ihi].
            {
                let (left_h, mut right_h) = h.as_mut().split_at_col_mut(k + 1)?;
                let v_view = left_h.as_ref().submatrix(k + 1, k, m_sub, 1)?;
                let v_slice =
                    v_view
                        .try_as_col_major_slice()
                        .ok_or_else(|| Error::InvalidInput {
                            detail: "dgehd2 requires column-major H".to_owned(),
                        })?;
                let r_sub = right_h.as_ref().submatrix(row_min, 0, y_rows, m_sub)?;
                let w = &mut work[..y_rows];
                gemv_panel_into(0.0, w, tau, r_sub, v_slice).map_err(internal_error)?;
                for (idx, &vi) in v_slice.iter().enumerate() {
                    if vi != 0.0 {
                        let dst = right_h.col_slice_mut(row_min, idx, y_rows).ok_or_else(|| {
                            Error::InvalidInput {
                                detail: "dgehd2 requires column-major H".to_owned(),
                            }
                        })?;
                        axpy(-vi, w, dst).map_err(internal_error)?;
                    }
                }
            }
        }
        h[(k + 1, k)] = beta;
    }
    Ok(())
}

/// Fast register-blocked backward accumulation of `Q_act` (`sub_dim x sub_dim`, where
/// `sub_dim = ihi - ilo - 1 <= DIRECT_Z_LIMIT`) into `z[ilo + 1 .. ihi, ilo + 1 .. ihi]`.
fn accumulate_hessenberg_short(
    h: &Mat<f64>,
    ilo: usize,
    ihi: usize,
    taus: &[f64],
    z: &mut Mat<f64>,
) {
    // Form Q_act^T first using the newly exposed leading column as scratch, then transpose in place,
    // matching `symeig/tridiag.rs::accumulate_short`.
    with_fma(
        #[inline(always)]
        || {
            for (j_loc, &tau) in taus.iter().enumerate().rev() {
                if tau == 0.0 {
                    continue;
                }
                let g_col = ilo + j_loc;
                let r = ilo + 1 + j_loc;
                let tail_len = ihi - (r + 1);
                z[(r, r)] = 1.0 - tau;
                for i in (r + 1)..ihi {
                    let mut sum = 0.0_f64;
                    for c_off in 0..tail_len {
                        let w_c = h[(r + 1 + c_off, g_col)];
                        sum = w_c.mul_add(z[(i, r + 1 + c_off)], sum);
                    }
                    z[(i, r)] = -tau * sum;
                }
                for c_off in 0..tail_len {
                    let col_idx = r + 1 + c_off;
                    let w_c = h[(col_idx, g_col)];
                    z[(r, col_idx)] = -tau * w_c;
                    for i in (r + 1)..ihi {
                        let ti = z[(i, r)];
                        z[(i, col_idx)] = w_c.mul_add(ti, z[(i, col_idx)]);
                    }
                }
            }
            for c in (ilo + 1)..ihi {
                for r in (c + 1)..ihi {
                    let tmp = z[(r, c)];
                    z[(r, c)] = z[(c, r)];
                    z[(c, r)] = tmp;
                }
            }
        },
    );
}

/// Build an upper-triangular $k_b \times k_b$ compact-WY factor $T$ directly from unit-lower-trapezoidal
/// `v` ($m \times k_b$) and `taus` (used for the unblocked `<= 10`-column remainder during `dorghr`).
fn build_small_wy_t(v: MatRef<'_, f64>, taus: &[f64], mut t_out: MatMut<'_, f64>) {
    let m = v.nrows();
    let kb = taus.len();
    let mut z = [0.0_f64; HESS_NB_MAX];
    with_fma(
        #[inline(always)]
        || {
            for (j, &tau_j) in taus.iter().enumerate() {
                for r in (j + 1)..kb {
                    t_out[(r, j)] = 0.0;
                }
                t_out[(j, j)] = tau_j;
                if j == 0 {
                    continue;
                }
                if tau_j == 0.0 {
                    for r in 0..j {
                        t_out[(r, j)] = 0.0;
                    }
                    continue;
                }
                for (r, z_slot) in z.iter_mut().enumerate().take(j) {
                    let mut dot = v[(j, r)];
                    for row in (j + 1)..m {
                        dot = v[(row, r)].mul_add(v[(row, j)], dot);
                    }
                    *z_slot = -tau_j * dot;
                }
                for r in 0..j {
                    let mut sum = 0.0_f64;
                    for (c, &zc) in z.iter().enumerate().take(j).skip(r) {
                        sum = t_out[(r, c)].mul_add(zc, sum);
                    }
                    t_out[(r, j)] = sum;
                }
            }
        },
    );
}

/// Reduce `h[ilo..ihi, ilo..ihi]` in place to upper Hessenberg form via blocked compact-WY
/// Householder similarity (`dgehrd` + `dlahr2`), optionally accumulating the orthogonal basis
/// into `z_out` ($A = Z H Z^\top$) and zeroing the strict lower Hessenberg triangle on exit.
///
/// When `want_t == false && z_out.is_none()` (values-only mode), off-diagonal updates outside
/// `ilo..ihi` and all orthogonal basis accumulation are skipped completely.
pub(super) fn reduce_to_hessenberg_in_frame(
    h: &mut Mat<f64>,
    ilo: usize,
    ihi: usize,
    want_t: bool,
    mut z_out: Option<&mut Mat<f64>>,
    par: Par,
    frame: WorkspaceFrame<'_>,
) -> Result<()> {
    let n = h.nrows();
    let want_z = z_out.is_some();
    if let Some(z) = z_out.as_deref_mut() {
        z.as_mut().fill(0.0);
        for i in 0..n {
            z[(i, i)] = 1.0;
        }
    }
    if ihi <= ilo + 2 || upper_hessenberg(h, ilo, ihi) {
        return Ok(());
    }

    let row_min = if want_t || want_z { 0 } else { ilo };
    let col_max = if want_t || want_z { n } else { ihi };
    let y_rows = ihi - row_min;
    let k_total = (ihi - ilo) - 2;
    let nb_cap = HESS_NB_MAX.min(k_total);

    let (taus, frame) = frame.try_alloc::<f64>(k_total)?;
    let t_rows = nb_cap.max(1);
    let (y_buf, frame) = frame.try_alloc::<f64>(y_rows * t_rows)?;
    let t_cols = if want_z { k_total } else { t_rows };
    let (t_buf, mut rest_frame) = frame.try_alloc::<f64>(t_rows * t_cols)?;

    // Record panel boundaries `(offset_from_ilo, width)` on stack or by replaying `choose_panel_nb`.
    let mut k0 = ilo;
    while {
        let nb = choose_panel_nb(ihi - k0);
        nb > 0 && k0 + nb + 1 < ihi
    } {
        let nb = choose_panel_nb(ihi - k0);
        let rel = k0 - ilo;
        let y_mat = MatMut::from_col_major_slice_mut(&mut y_buf[..y_rows * nb], y_rows, nb)?;
        let mut t_all = MatMut::from_col_major_slice_mut(t_buf, t_rows, t_cols)?;
        let t_col_off = if want_z { rel } else { 0 };
        let t_mat = t_all.reborrow_mut().submatrix_mut(0, t_col_off, nb, nb)?;
        reduce_panel_dlahr2(
            h,
            k0,
            nb,
            ihi,
            row_min,
            col_max,
            &mut taus[rel..rel + nb],
            t_mat,
            y_mat,
            par,
            rest_frame.reborrow(),
        )?;
        k0 += nb;
    }

    // Vectorized unblocked remainder (`<= 10` columns). Reuse `y_buf` (which has length >= n) as work vector.
    let work_len = y_rows.max(col_max - k0);
    let (work_vec, mut accum_frame) = if y_buf.len() >= work_len {
        (&mut y_buf[..work_len], rest_frame)
    } else {
        rest_frame.try_alloc::<f64>(work_len)?
    };
    reduce_unblocked_dgehd2(
        h,
        k0,
        ihi,
        row_min,
        col_max,
        &mut taus[k0 - ilo..],
        work_vec,
    )?;

    // Accumulate Z on `ilo + 1 .. ihi` before zeroing reflector tails in `h`.
    if let Some(z) = z_out {
        let sub_dim = ihi - ilo - 1;
        if sub_dim <= DIRECT_Z_LIMIT {
            accumulate_hessenberg_short(h, ilo, ihi, taus, z);
        } else {
            // Replay exact panel schedule in reverse: first the unblocked tail `k0 .. ihi - 2`,
            // then each blocked panel `rel .. rel + nb` whose `T` is already stored in `t_buf`!
            let tail_rel = k0 - ilo;
            let tail_kb = k_total - tail_rel;
            let mut t_all = MatMut::from_col_major_slice_mut(t_buf, t_rows, t_cols)?;

            if tail_kb > 0 {
                let m_tail = ihi - (k0 + 1);
                let v_tail = h.as_ref().submatrix(k0 + 1, k0, m_tail, tail_kb)?;
                let mut t_tail = t_all
                    .reborrow_mut()
                    .submatrix_mut(0, tail_rel, tail_kb, tail_kb)?;
                build_small_wy_t(v_tail, &taus[tail_rel..k_total], t_tail.reborrow_mut());
                let z_sub = z.as_mut().submatrix_mut(k0 + 1, k0 + 1, m_tail, m_tail)?;
                apply_wy_dorghr_block(v_tail, t_tail.as_ref(), z_sub, par, accum_frame.reborrow())?;
            }

            // Collect blocked panel starts (at most `n / 8` panels).
            let mut cur = ilo;
            let mut panels_end = tail_rel;
            while panels_end > 0 {
                // Walk forward to find the last panel ending at `ilo + panels_end`.
                cur = ilo;
                let mut last_rel = 0;
                let mut last_nb = 0;
                while cur < ilo + panels_end {
                    let nb = choose_panel_nb(ihi - cur);
                    last_rel = cur - ilo;
                    last_nb = nb;
                    cur += nb;
                }
                let p_k0 = ilo + last_rel;
                let m_blk = ihi - (p_k0 + 1);
                let v_blk = h.as_ref().submatrix(p_k0 + 1, p_k0, m_blk, last_nb)?;
                let t_blk = t_all.as_ref().submatrix(0, last_rel, last_nb, last_nb)?;
                let z_sub = z.as_mut().submatrix_mut(p_k0 + 1, p_k0 + 1, m_blk, m_blk)?;
                apply_wy_dorghr_block(v_blk, t_blk, z_sub, par, accum_frame.reborrow())?;
                panels_end = last_rel;
            }
            let _ = cur;
        }
    }

    // Zero strict lower Hessenberg triangle H[k + 2 .. ihi, k] = 0.0.
    for k in ilo..(ihi - 2) {
        if let Some(col_tail) = h.as_mut().col_slice_mut(k + 2, k, ihi - (k + 2)) {
            col_tail.fill(0.0);
        } else {
            for r in (k + 2)..ihi {
                h[(r, k)] = 0.0;
            }
        }
    }

    Ok(())
}
