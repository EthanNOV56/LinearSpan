//! Blocked (`dsytrd` + `dlatrd`) and unblocked (`dsytd2`) Householder reduction of a real
//! symmetric matrix to tridiagonal form $Q^\top A Q = T$, plus backward accumulation of the
//! orthogonal basis $Q$ using either individual reflectors or compact-WY blocks.

use crate::spectral::checked_reflector;
use linearspan_blas::blas1::{ordered_dot, with_fma};
use linearspan_blas::blas2::symv_lower_panel_into;
use linearspan_blas::blas3::{
    gemm_into_with_frame, gemm_workspace_bytes, gemmt_lower_into_with_frame, syr2k_lower_into,
};
use linearspan_blas::{
    apply_block_householder_left_in_place, axpy, blas2::gemv_panel_into, build_block_householder_t,
    householder_reflector, scal, symv_into,
};
use linearspan_core::{Error, MatMut, MatRef, Par, Result, Workspace, WorkspaceFrame};

/// Panel block size for `dsytrd`/`dlatrd` blocked Householder tridiagonalization and `dorgtr`
/// compact-WY orthogonal accumulation.
#[cfg(not(miri))]
pub(crate) const SYMEIG_NB: usize = 32;
#[cfg(miri)]
pub(crate) const SYMEIG_NB: usize = 16;

// Starting at the identity, a short sequence of reflectors needs no
// triangular factors. Switch to compact-WY once the active square
// exceeds three panels.
const DIRECT_Q_LIMIT: usize = 3 * SYMEIG_NB;

// Single-barrier threshold for lower-triangle symmetrization, input bounds scan,
// and output basis checks (`320^2 * 8 B = 800 KiB`, amortizing 4-worker fork-join).
pub(super) const PARALLEL_COPY_MIN: usize = 320;

// Per-column `dlatrd` symmetric products below 320 (~400 KiB lower triangle)
// fit in L2 and execute in < 6 us sequentially, where per-column Rayon barriers
// have negative ROI. Above 320, partition across four fixed column slabs with a
// fixed 4-way merge sum so 1T == 2T == 4T == 8T stays 0-ULP identical.
pub(super) const PARALLEL_SYMV_MIN: usize = 320;

/// Column slab width for `Workspace`-backed parallel compact-WY `Q` back-transformation.
const TRD_WY_SLAB: usize = 256;

/// Maximum worker partitions for `Workspace`-backed parallel compact-WY `Q` slabs.
const MAX_TRD_WY_WORKERS: usize = 8;

/// Tile width for frame-backed lower-triangle `syr2k` updates (`64 x 64 = 32 KiB`).
const FRAME_SYR2K_TILE: usize = 64;

/// Unblocked lower-triangle Householder tridiagonalization (`LAPACK dsytd2`, `UPLO = 'L'`) on a
/// column-major $m \times m$ trailing submatrix `a_sub`, writing:
/// - `d_sub[0..m]` (tridiagonal main diagonal),
/// - `e_sub[0..m - 1]` (tridiagonal off-diagonal),
/// - `taus_sub[0..m.saturating_sub(2)]` (Householder scalar factors $\tau_j$),
/// - unit-lower-trapezoidal reflector vectors into `a_sub[1..m, 0..m.saturating_sub(2)]` with
///   `a_sub[(j + 1, j)] == 1.0`.
pub(crate) fn tridiag_unblocked_col_major(
    mut a_sub: MatMut<'_, f64>,
    d_sub: &mut [f64],
    e_sub: &mut [f64],
    taus_sub: &mut [f64],
    work_p: &mut [f64],
) -> Result<()> {
    let m = a_sub.nrows();
    if m == 0 {
        return Ok(());
    }
    if m == 1 {
        d_sub[0] = a_sub[(0, 0)];
        return Ok(());
    }

    for j in 0..(m - 2) {
        d_sub[j] = a_sub[(j, j)];
        let tail_len = m - j - 1;

        let (beta, tau) = {
            let mut col_j = a_sub.reborrow_mut().col_mut(j)?;
            let col_slice =
                col_j
                    .try_as_col_major_slice_mut()
                    .ok_or_else(|| Error::InvalidInput {
                        detail: "tridiag_unblocked_col_major requires column-major storage"
                            .to_owned(),
                    })?;
            checked_reflector(householder_reflector(&mut col_slice[j + 1..m]))?
        };
        e_sub[j] = beta;
        taus_sub[j] = tau;

        if tau != 0.0 {
            let (left, mut trail) = a_sub.reborrow_mut().split_at_col_mut(j + 1)?;
            let v_col = left.as_ref().col(j)?;
            let v_full = v_col
                .try_as_col_major_slice()
                .ok_or_else(|| Error::InvalidInput {
                    detail: "tridiag_unblocked_col_major requires column-major storage".to_owned(),
                })?;
            let v = &v_full[j + 1..m];
            let mut trail_sq = trail.reborrow_mut().subrows_mut(j + 1, tail_len)?;

            // p = tau * A_sub * v (reads strictly lower triangle of `trail_sq`).
            let p = &mut work_p[..tail_len];
            symv_into(0.0, p, tau, trail_sq.as_ref(), v)?;

            // w = p - 0.5 * tau * (p^T v) * v (overwriting `p`).
            let pv = ordered_dot(p, v)?;
            let alpha = -0.5 * tau * pv;
            axpy(alpha, v, p)?;

            // Symmetric rank-2 update of lower triangle: A_sub <- A_sub - v w^T - w v^T.
            with_fma(
                #[inline(always)]
                || {
                    for (c, (&vc, &wc)) in v.iter().zip(p.iter()).enumerate() {
                        let dst = trail_sq.col_slice_mut(c, c, tail_len - c).ok_or_else(|| {
                            Error::InvalidInput {
                                detail: "tridiag_unblocked_col_major requires column-major storage"
                                    .to_owned(),
                            }
                        })?;
                        for ((value, &vr), &wr) in dst.iter_mut().zip(&v[c..]).zip(&p[c..]) {
                            *value = (-vr).mul_add(wc, (-wr).mul_add(vc, *value));
                        }
                    }
                    Ok(())
                },
            )?;
        }
    }

    // Final 2x2 corner (already tridiagonal; zero reflector needed).
    d_sub[m - 2] = a_sub[(m - 2, m - 2)];
    e_sub[m - 2] = a_sub[(m - 1, m - 2)];
    d_sub[m - 1] = a_sub[(m - 1, m - 1)];
    Ok(())
}

// For n >= PARALLEL_SYMV_MIN, split both the input copy and each
// long symmetric product at the same lower-triangle column cuts.
// Equal triangular areas leave roughly 28, 23 and 16 parts out of
// 32. Give the first group extra work to offset the shorter columns
// in the last group. Round each remaining height to a cache line.
pub(super) fn lower_cuts(n: usize) -> [usize; 3] {
    [27, 22, 15].map(|parts| n - (n * parts / 32).next_multiple_of(8))
}

// Partition the lower triangle by columns so each matrix entry is read
// once for both contributions. Each column keeps its full ordered dot.
// The same four groups, including their merge order, apply at every
// thread budget. Scratch holds three additional vectors of length n.
// The middle two workers can also compute W^T x and V^T x while the
// panel is resident. Both are independent of the symmetric product.
fn panel_product(
    par: Par,
    y: &mut [f64],
    a: MatRef<'_, f64>,
    x: &[f64],
    scratch: &mut [f64],
    w: (MatRef<'_, f64>, &mut [f64]),
    v: (MatRef<'_, f64>, &mut [f64]),
) -> Result<()> {
    let n = x.len();
    if n < PARALLEL_SYMV_MIN {
        symv_into(0.0, y, 1.0, a, x)?;
        if w.0.ncols() != 0 {
            gemv_panel_into(0.0, w.1, 1.0, w.0.transpose(), x)?;
            gemv_panel_into(0.0, v.1, 1.0, v.0.transpose(), x)?;
        }
        return Ok(());
    }
    let [i, j, k] = lower_cuts(n);
    let (u, rest) = scratch.split_at_mut(n - i);
    let (tmp, rest) = rest.split_at_mut(n - j);
    let mut jobs = [
        (0, i, y, None),
        (i, j, u, Some(w)),
        (j, k, tmp, Some(v)),
        (k, n, &mut rest[..n - k], None),
    ];

    crate::spectral::parallel_segments(par, &mut jobs, 2, |_, group| {
        for (start, end, output, projection) in group {
            let panel = a.submatrix(*start, *start, n - *start, *end - *start)?;
            symv_lower_panel_into(output, panel, &x[*start..])?;
            if let Some((cols, dots)) = projection
                && !dots.is_empty()
            {
                gemv_panel_into(0.0, dots, 1.0, cols.transpose(), x)?;
            }
        }
        Ok(())
    })?;
    let [
        (_, _, result, _),
        (_, _, u_part, _),
        (_, _, tmp_part, _),
        (_, _, rest_part, _),
    ] = jobs;
    for (r, &u_val) in result[i..j].iter_mut().zip(&u_part[..j - i]) {
        *r += u_val;
    }
    for ((r, &u_val), &t_val) in result[j..k]
        .iter_mut()
        .zip(&u_part[j - i..k - i])
        .zip(&tmp_part[..k - j])
    {
        *r = (*r + u_val) + t_val;
    }
    for (((r, &u_val), &t_val), &w_val) in result[k..n]
        .iter_mut()
        .zip(&u_part[k - i..])
        .zip(&tmp_part[k - j..])
        .zip(rest_part.iter())
    {
        *r = ((*r + u_val) + t_val) + w_val;
    }
    Ok(())
}

/// Reduce a panel of `nb` columns of an $m \times m$ ($m \ge \text{nb} + 2$) lower-triangular
/// symmetric matrix `m_mat` (`LAPACK dlatrd`, `UPLO = 'L'`).
#[allow(
    clippy::too_many_arguments,
    reason = "The panel kernel accepts disjoint caller-owned buffers and the factorization thread budget."
)]
fn reduce_panel_dlatrd(
    par: Par,
    mut m_mat: MatMut<'_, f64>,
    nb: usize,
    mut w_mat: MatMut<'_, f64>,
    d_panel: &mut [f64],
    e_panel: &mut [f64],
    taus_panel: &mut [f64],
    z_buf: &mut [f64],
    scratch: &mut [f64],
) -> Result<()> {
    let m = m_mat.nrows();
    w_mat.fill(0.0);
    let mut v_dot = [0.0; SYMEIG_NB];

    for l in 0..nb {
        if l > 0 {
            for p in 0..l {
                z_buf[p] = w_mat[(l, p)];
            }
            {
                let (v_prev_cols, right_cols) = m_mat.reborrow_mut().split_at_col_mut(l)?;
                let v_prev = v_prev_cols.as_ref().submatrix(l, 0, m - l, l)?;
                let mut col_l_view = right_cols.col_mut(0)?;
                let col_l =
                    col_l_view
                        .try_as_col_major_slice_mut()
                        .ok_or_else(|| Error::InvalidInput {
                            detail: "reduce_panel_dlatrd requires column-major storage".to_owned(),
                        })?;
                gemv_panel_into(1.0, &mut col_l[l..m], -1.0, v_prev, &z_buf[..l])?;
            }

            for p in 0..l {
                z_buf[p] = m_mat[(l, p)];
            }
            {
                let w_prev = w_mat.as_ref().submatrix(l, 0, m - l, l)?;
                let mut col_l_view = m_mat.reborrow_mut().col_mut(l)?;
                let col_l =
                    col_l_view
                        .try_as_col_major_slice_mut()
                        .ok_or_else(|| Error::InvalidInput {
                            detail: "reduce_panel_dlatrd requires column-major storage".to_owned(),
                        })?;
                gemv_panel_into(1.0, &mut col_l[l..m], -1.0, w_prev, &z_buf[..l])?;
            }
        }

        d_panel[l] = m_mat[(l, l)];

        let (beta, tau) = {
            let mut col_l_view = m_mat.reborrow_mut().col_mut(l)?;
            let col_l =
                col_l_view
                    .try_as_col_major_slice_mut()
                    .ok_or_else(|| Error::InvalidInput {
                        detail: "reduce_panel_dlatrd requires column-major storage".to_owned(),
                    })?;
            checked_reflector(householder_reflector(&mut col_l[l + 1..m]))?
        };
        e_panel[l] = beta;
        taus_panel[l] = tau;

        if tau == 0.0 {
            continue;
        }

        let sub_len = m - l - 1;
        let m_ref = m_mat.as_ref();
        let v_l_col = m_ref.col(l)?;
        let v_l_full = v_l_col
            .try_as_col_major_slice()
            .ok_or_else(|| Error::InvalidInput {
                detail: "reduce_panel_dlatrd requires column-major storage".to_owned(),
            })?;
        let v_l = &v_l_full[l + 1..m];
        let m_sub = m_ref.submatrix(l + 1, l + 1, sub_len, sub_len)?;

        let (w_prev_cols, w_right) = w_mat.reborrow_mut().split_at_col_mut(l)?;
        let mut w_col_l_view = w_right.col_mut(0)?;
        let w_col_l =
            w_col_l_view
                .try_as_col_major_slice_mut()
                .ok_or_else(|| Error::InvalidInput {
                    detail: "reduce_panel_dlatrd requires column-major W workspace".to_owned(),
                })?;
        let w_sub = &mut w_col_l[l + 1..m];

        let w_sub_prev = w_prev_cols.as_ref().submatrix(l + 1, 0, sub_len, l)?;
        let v_sub_prev = m_ref.submatrix(l + 1, 0, sub_len, l)?;
        panel_product(
            par,
            w_sub,
            m_sub,
            v_l,
            scratch,
            (w_sub_prev, &mut z_buf[..l]),
            (v_sub_prev, &mut v_dot[..l]),
        )?;
        if !w_sub.iter().fold(true, |ok, x| ok & x.is_finite()) {
            return Err(Error::NumericalInstability {
                detail: "symmetric panel product lost range".to_owned(),
            });
        }
        if l > 0 {
            gemv_panel_into(1.0, w_sub, -1.0, v_sub_prev, &z_buf[..l])?;
            gemv_panel_into(1.0, w_sub, -1.0, w_sub_prev, &v_dot[..l])?;
        }

        scal(tau, w_sub);
        let alpha = -0.5 * tau * ordered_dot(w_sub, v_l)?;
        axpy(alpha, v_l, w_sub)?;
    }

    Ok(())
}

/// Reduce a column-major symmetric matrix `a` ($n \times n$, reading strictly its lower triangle
/// $i \ge j$) to symmetric tridiagonal form $Q^\top A Q = T$ (`LAPACK dsytrd`, `UPLO = 'L'`).
pub(crate) fn tridiag_reduce_in_place(
    mut a: MatMut<'_, f64>,
    d: &mut [f64],
    e: &mut [f64],
    taus: &mut [f64],
    par: Par,
    ws: &mut Workspace,
    mut w_store: MatMut<'_, f64>,
) -> Result<()> {
    let n = a.nrows();
    if n == 0 {
        return Ok(());
    }
    if n == 1 {
        d[0] = a[(0, 0)];
        return Ok(());
    }

    let mut z_buf = [0.0_f64; SYMEIG_NB];
    // Only the final unblocked remainder needs a temporary vector.
    let mut p_buf = [0.0_f64; SYMEIG_NB + 1];

    let mut k0 = 0_usize;
    while k0 + SYMEIG_NB + 1 < n {
        let m = n - k0;
        let nb = if !cfg!(miri) && m <= 320 {
            24
        } else {
            SYMEIG_NB
        };
        let rem = m - nb;

        let mut sub = a.reborrow_mut().submatrix_mut(k0, k0, m, m)?;
        let mut w_mat = w_store.reborrow_mut().submatrix_mut(0, 0, m, nb)?;

        let scratch = if m > PARALLEL_SYMV_MIN {
            ws.try_alloc::<f64>(3 * m)?.0
        } else {
            &mut []
        };
        reduce_panel_dlatrd(
            par,
            sub.reborrow_mut(),
            nb,
            w_mat.reborrow_mut(),
            &mut d[k0..k0 + nb],
            &mut e[k0..k0 + nb],
            &mut taus[k0..k0 + nb],
            &mut z_buf[..nb],
            scratch,
        )?;

        let (panel_cols, trail_cols) = sub.split_at_col_mut(nb)?;
        let v_trail = panel_cols.as_ref().subrows(nb, rem)?;
        let w_trail = w_mat.as_ref().subrows(nb, rem)?;
        let m_trail = trail_cols.subrows_mut(nb, rem)?;

        syr2k_lower_into(1.0, m_trail, -1.0, v_trail, w_trail, par, ws)?;

        k0 += nb;
    }

    let rem = n - k0;
    let a_rem = a.submatrix_mut(k0, k0, rem, rem)?;
    let taus_rem = if k0 + 2 <= n {
        &mut taus[k0..n - 2]
    } else {
        &mut []
    };
    tridiag_unblocked_col_major(
        a_rem,
        &mut d[k0..n],
        &mut e[k0..n - 1],
        taus_rem,
        &mut p_buf[..rem],
    )
}

/// Scratch bytes required in `frame` by [`tridiag_reduce_with_frame`] for an $n \times n$ matrix.
pub(super) fn tridiag_reduce_frame_bytes(n: usize) -> Result<usize> {
    if n <= SYMEIG_NB + 1 {
        return Ok(0);
    }
    let overflow = || Error::AllocationFailed {
        bytes: usize::MAX,
        align: 64,
    };
    let symv_bytes = if n > PARALLEL_SYMV_MIN {
        Workspace::bytes_for::<f64>(3 * n)?
    } else {
        0
    };
    let tile_dim = n.min(FRAME_SYR2K_TILE);
    let tile_bytes = Workspace::bytes_for::<f64>(tile_dim * tile_dim)?;
    let two_nb = 2 * SYMEIG_NB;
    let pack_vw_bytes = Workspace::bytes_for::<f64>(n.checked_mul(two_nb).ok_or_else(overflow)?)?
        .checked_mul(2)
        .ok_or_else(overflow)?;
    let gemm_diag = gemm_workspace_bytes(tile_dim, tile_dim, SYMEIG_NB, Par::Seq)?;
    let gemm_rect = gemm_workspace_bytes(n, tile_dim, two_nb, Par::Seq)?;
    let syr2k_bytes = tile_bytes
        .checked_add(pack_vw_bytes)
        .and_then(|b| b.checked_add(gemm_diag.max(gemm_rect)))
        .ok_or_else(overflow)?;
    Ok(symv_bytes.max(syr2k_bytes))
}

/// Scratch bytes required in `frame` by [`accumulate_tridiag_q_with_frame`] for an $n \times n$
/// matrix.
pub(super) fn accumulate_q_frame_bytes(n: usize, reduced: bool) -> Result<usize> {
    if n <= 2 || (!reduced && n <= DIRECT_Q_LIMIT) {
        return Ok(0);
    }
    let overflow = || Error::AllocationFailed {
        bytes: usize::MAX,
        align: 64,
    };
    let w_bytes = Workspace::bytes_for::<f64>(SYMEIG_NB.checked_mul(n).ok_or_else(overflow)?)?
        .checked_mul(2)
        .ok_or_else(overflow)?;
    let gemm_vt = gemm_workspace_bytes(SYMEIG_NB, n, n, Par::Seq)?;
    let gemm_v = gemm_workspace_bytes(n, n, SYMEIG_NB, Par::Seq)?;
    w_bytes
        .checked_add(gemm_vt.max(gemm_v))
        .ok_or_else(overflow)
}

#[inline(always)]
fn wy_rows_accumulate(dst: &mut [f64], src: &[f64], coeff: impl Fn(usize) -> f64) {
    let n = dst.len();
    let count = src.len() / n;
    with_fma(
        #[inline(always)]
        || {
            let mut p = 0_usize;
            while p + 4 <= count {
                let rows = &src[p * n..(p + 4) * n];
                let (r0, rows) = rows.split_at(n);
                let (r1, rows) = rows.split_at(n);
                let (r2, r3) = rows.split_at(n);
                let (w0, w1, w2, w3) = (coeff(p), coeff(p + 1), coeff(p + 2), coeff(p + 3));
                for ((((d, &a0), &a1), &a2), &a3) in dst.iter_mut().zip(r0).zip(r1).zip(r2).zip(r3)
                {
                    *d = w3.mul_add(a3, w2.mul_add(a2, w1.mul_add(a1, w0.mul_add(a0, *d))));
                }
                p += 4;
            }
            for (off, row) in src[p * n..].chunks_exact(n).enumerate() {
                let w = coeff(p + off);
                for (d, &a) in dst.iter_mut().zip(row) {
                    *d = w.mul_add(a, *d);
                }
            }
        },
    );
}

/// Lower-triangle symmetric rank-$2k$ update $M_{\text{lower}} \leftarrow M_{\text{lower}} - V W^\top - W V^\top$
/// inside a [`WorkspaceFrame`] using BLAS-3 [`gemm_into_with_frame`] while leaving the strict
/// upper triangle $i < j$ of `m_trail` completely unread and unmodified.
fn syr2k_lower_with_frame(
    mut m_trail: MatMut<'_, f64>,
    v_trail: MatRef<'_, f64>,
    w_trail: MatRef<'_, f64>,
    frame: WorkspaceFrame<'_>,
) -> Result<()> {
    let rem = m_trail.nrows();
    if rem == 0 {
        return Ok(());
    }
    let nb = v_trail.ncols();
    let two_nb = 2 * nb;
    let tile_cap = rem.min(FRAME_SYR2K_TILE);
    let (tile_buf, frame) = frame.try_alloc::<f64>(tile_cap * tile_cap)?;

    // Pack `[V, W]` and `[W, V]` once (`rem x 2*nb`) so off-diagonal strips execute a single
    // `2*nb`-depth GEMM instead of two `nb`-depth GEMMs.
    let (vw_buf, frame) = frame.try_alloc::<f64>(rem * two_nb)?;
    let (wv_buf, mut gemm_frame) = frame.try_alloc::<f64>(rem * two_nb)?;
    for col in 0..nb {
        let v_col =
            v_trail
                .col(col)?
                .try_as_col_major_slice()
                .ok_or_else(|| Error::InvalidInput {
                    detail: "expected col-major v_trail".to_owned(),
                })?;
        let w_col =
            w_trail
                .col(col)?
                .try_as_col_major_slice()
                .ok_or_else(|| Error::InvalidInput {
                    detail: "expected col-major w_trail".to_owned(),
                })?;
        vw_buf[col * rem..(col + 1) * rem].copy_from_slice(v_col);
        vw_buf[(nb + col) * rem..(nb + col + 1) * rem].copy_from_slice(w_col);
        wv_buf[col * rem..(col + 1) * rem].copy_from_slice(w_col);
        wv_buf[(nb + col) * rem..(nb + col + 1) * rem].copy_from_slice(v_col);
    }
    let vw_mat = MatRef::from_col_major_slice(vw_buf, rem, two_nb)?;
    let wv_mat = MatRef::from_col_major_slice(wv_buf, rem, two_nb)?;

    let mut c0 = 0_usize;
    while c0 < rem {
        let b = (rem - c0).min(FRAME_SYR2K_TILE);
        let v_top = v_trail.subrows(c0, b)?;
        let w_top = w_trail.subrows(c0, b)?;

        // Diagonal `b x b` block: compute `T = V_top * W_top^T` in one `nb`-depth GEMM and
        // subtract `T[i, j] + T[j, i]` strictly on `i >= j`.
        {
            let mut tile_mat = MatMut::from_col_major_slice_mut(&mut tile_buf[..b * b], b, b)?;
            gemm_into_with_frame(
                0.0,
                tile_mat.reborrow_mut(),
                1.0,
                v_top,
                w_top.transpose(),
                Par::Seq,
                gemm_frame.reborrow(),
            )?;
            let mut m_diag = m_trail.reborrow_mut().submatrix_mut(c0, c0, b, b)?;
            for j in 0..b {
                m_diag[(j, j)] -= 2.0 * tile_mat[(j, j)];
                for i in (j + 1)..b {
                    m_diag[(i, j)] -= tile_mat[(i, j)] + tile_mat[(j, i)];
                }
            }
        }

        // Strictly-lower off-diagonal rectangle `c0 + b .. rem` x `c0 .. c0 + b` in one `2*nb` GEMM.
        let rows = rem - (c0 + b);
        if rows > 0 {
            let vw_bot = vw_mat.subrows(c0 + b, rows)?;
            let wv_top = wv_mat.subrows(c0, b)?;
            let m_rect = m_trail.reborrow_mut().submatrix_mut(c0 + b, c0, rows, b)?;
            gemm_into_with_frame(
                1.0,
                m_rect,
                -1.0,
                vw_bot,
                wv_top.transpose(),
                Par::Seq,
                gemm_frame.reborrow(),
            )?;
        }

        c0 += b;
    }
    Ok(())
}

/// Zero-heap-allocation blocked tridiagonal reduction (`dsytrd`, `UPLO = 'L'`) operating purely
/// inside a [`WorkspaceFrame`] (`w_store` has at least `n * SYMEIG_NB` elements, `p_buf` has
/// length `n`).
#[allow(
    clippy::too_many_arguments,
    reason = "Internal zero-alloc WorkspaceFrame tridiagonal reducer accepts pre-split buffers."
)]
pub(super) fn tridiag_reduce_with_frame(
    mut a: MatMut<'_, f64>,
    d: &mut [f64],
    e: &mut [f64],
    taus: &mut [f64],
    w_store: &mut [f64],
    p_buf: &mut [f64],
    mut frame: WorkspaceFrame<'_>,
) -> Result<()> {
    let n = a.nrows();
    if n == 0 {
        return Ok(());
    }
    if n == 1 {
        d[0] = a[(0, 0)];
        return Ok(());
    }

    let mut z_buf = [0.0_f64; SYMEIG_NB];
    let mut k0 = 0_usize;
    while k0 + SYMEIG_NB + 1 < n {
        let m = n - k0;
        let nb = SYMEIG_NB;
        let rem = m - nb;

        let mut sub = a.reborrow_mut().submatrix_mut(k0, k0, m, m)?;
        let mut w_mat = MatMut::from_col_major_slice_mut(&mut w_store[..m * nb], m, nb)?;

        {
            let symv_scratch = if m > PARALLEL_SYMV_MIN {
                frame.reborrow().try_alloc::<f64>(3 * m)?.0
            } else {
                &mut []
            };
            reduce_panel_dlatrd(
                Par::Seq,
                sub.reborrow_mut(),
                nb,
                w_mat.reborrow_mut(),
                &mut d[k0..k0 + nb],
                &mut e[k0..k0 + nb],
                &mut taus[k0..k0 + nb],
                &mut z_buf,
                symv_scratch,
            )?;
        }

        let (panel_cols, trail_cols) = sub.split_at_col_mut(nb)?;
        let v_trail = panel_cols.as_ref().subrows(nb, rem)?;
        let w_trail = w_mat.as_ref().subrows(nb, rem)?;
        let m_trail = trail_cols.subrows_mut(nb, rem)?;

        syr2k_lower_with_frame(m_trail, v_trail, w_trail, frame.reborrow())?;

        k0 += nb;
    }

    let rem = n - k0;
    let a_rem = a.submatrix_mut(k0, k0, rem, rem)?;
    let taus_rem = if k0 + 2 <= n {
        &mut taus[k0..n - 2]
    } else {
        &mut []
    };
    tridiag_unblocked_col_major(
        a_rem,
        &mut d[k0..n],
        &mut e[k0..n - 1],
        taus_rem,
        &mut p_buf[..rem],
    )
}

/// Zero-heap-allocation backward accumulation / back-transformation of the tridiagonalization
/// orthogonal basis $Q = H_0 \cdots H_{n-3}$ inside a [`WorkspaceFrame`] using BLAS-3 compact-WY
/// [`gemm_into_with_frame`] (`dormtr` when `reduced == true`, `dorgtr` when `reduced == false`).
pub(super) fn accumulate_tridiag_q_with_frame(
    a_factors: MatRef<'_, f64>,
    taus: &[f64],
    mut q: MatMut<'_, f64>,
    reduced: bool,
    mut frame: WorkspaceFrame<'_>,
) -> Result<()> {
    let n = a_factors.nrows();
    if !reduced {
        q.fill(0.0);
        for i in 0..n {
            q[(i, i)] = 1.0;
        }
    }
    if n <= 2 {
        return Ok(());
    }
    if !reduced
        && n <= DIRECT_Q_LIMIT
        && let (Some(a), Some(q_slice)) = (
            a_factors.try_as_col_major_slice(),
            q.try_as_col_major_slice_mut(),
        )
    {
        accumulate_short(a, taus, q_slice, n);
        return Ok(());
    }

    let mut t_tile = [0.0_f64; SYMEIG_NB * SYMEIG_NB];
    let mut z_buf = [0.0_f64; SYMEIG_NB];
    let k_trd = n - 2;
    let sub_dim = n - 1;
    let num_blocks = k_trd.div_ceil(SYMEIG_NB);

    for blk_idx in (0..num_blocks).rev() {
        let b0 = blk_idx * SYMEIG_NB;
        let kb = (k_trd - b0).min(SYMEIG_NB);
        let rows = sub_dim - b0;
        let v_blk = a_factors.submatrix(1 + b0, b0, rows, kb)?;

        // Build upper-triangular `kb x kb` compact-WY factor `T` (`dlarft`).
        for j_loc in 0..kb {
            let tau_j = taus[b0 + j_loc];
            for i in (j_loc + 1)..kb {
                t_tile[j_loc * kb + i] = 0.0;
            }
            t_tile[j_loc * kb + j_loc] = tau_j;
            if j_loc == 0 {
                continue;
            }
            if tau_j == 0.0 {
                for r in 0..j_loc {
                    t_tile[j_loc * kb + r] = 0.0;
                }
                continue;
            }
            for (r, z_slot) in z_buf.iter_mut().enumerate().take(j_loc) {
                *z_slot = -tau_j * v_blk[(j_loc, r)];
            }
            let tail_len = rows - j_loc - 1;
            if tail_len > 0 {
                let v_bot_left = v_blk.submatrix(j_loc + 1, 0, tail_len, j_loc)?;
                let v_j_col = v_blk.col(j_loc)?;
                let v_j_slice =
                    v_j_col
                        .try_as_col_major_slice()
                        .ok_or_else(|| Error::InvalidInput {
                            detail: "expected col-major v_blk".to_owned(),
                        })?;
                gemv_panel_into(
                    1.0,
                    &mut z_buf[..j_loc],
                    -tau_j,
                    v_bot_left.transpose(),
                    &v_j_slice[j_loc + 1..rows],
                )?;
            }
            for r in 0..j_loc {
                let mut sum = 0.0_f64;
                for (c_idx, &zc) in z_buf.iter().enumerate().take(j_loc).skip(r) {
                    sum = t_tile[c_idx * kb + r].mul_add(zc, sum);
                }
                t_tile[j_loc * kb + r] = sum;
            }
        }

        let col_start = if reduced { 0 } else { 1 + b0 };
        let n_cols = if reduced { n } else { rows };
        let mut c = q
            .reborrow_mut()
            .submatrix_mut(1 + b0, col_start, rows, n_cols)?;
        let w_elems = kb * n_cols;
        let (w_rm, rest_frame) = frame.reborrow().try_alloc::<f64>(w_elems)?;
        let (packed, mut gemm_frame) = rest_frame.try_alloc::<f64>(w_elems)?;

        // 1. Stage C_1 into row-major `w_rm` (`kb x n_cols`) and accumulate `W <- V_1^T * C_1`
        //    across independent columns so AVX2 vectorizes every row update.
        for col_idx in 0..n_cols {
            let c_col_view = c.as_ref().col(col_idx)?;
            let c_col = c_col_view
                .try_as_col_major_slice()
                .ok_or_else(|| Error::InvalidInput {
                    detail: "expected col-major q".to_owned(),
                })?;
            for r in 0..kb {
                w_rm[r * n_cols + col_idx] = c_col[r];
            }
        }
        for r in 0..kb {
            let (head, tail) = w_rm.split_at_mut((r + 1) * n_cols);
            let dst = &mut head[r * n_cols..];
            wy_rows_accumulate(dst, tail, |i| v_blk[(r + 1 + i, r)]);
        }

        // 2. W <- W + V_2^T * C_2 via BLAS-3 GEMM.
        let tail_rows = rows - kb;
        if tail_rows > 0 {
            let v2 = v_blk.subrows(kb, tail_rows)?;
            let c2 = c.as_ref().subrows(kb, tail_rows)?;
            let w_mut = MatMut::from_row_major_slice_mut(w_rm, kb, n_cols)?;
            gemm_into_with_frame(
                1.0,
                w_mut,
                1.0,
                v2.transpose(),
                c2,
                Par::Seq,
                gemm_frame.reborrow(),
            )?;
        }

        // 3. W <- T * W using row-major `tmp` (`packed[..n_cols]`).
        let tmp = &mut packed[..n_cols];
        for r in 0..kb {
            tmp.fill(0.0);
            wy_rows_accumulate(tmp, &w_rm[r * n_cols..], |p| t_tile[(r + p) * kb + r]);
            w_rm[r * n_cols..(r + 1) * n_cols].copy_from_slice(tmp);
        }

        // 4. C_2 <- C_2 - V_2 * W via BLAS-3 GEMM.
        if tail_rows > 0 {
            let v2 = v_blk.subrows(kb, tail_rows)?;
            let w_ref = MatRef::from_row_major_slice(w_rm, kb, n_cols)?;
            let c2_mut = c.reborrow_mut().subrows_mut(kb, tail_rows)?;
            gemm_into_with_frame(
                1.0,
                c2_mut,
                -1.0,
                v2,
                w_ref,
                Par::Seq,
                gemm_frame.reborrow(),
            )?;
        }

        // 5. W <- V_1 * W in reverse row order, then C_1 <- C_1 - W.
        for r in (0..kb).rev() {
            let (head, tail) = w_rm.split_at_mut(r * n_cols);
            let dst = &mut tail[..n_cols];
            wy_rows_accumulate(dst, head, |p| v_blk[(r, p)]);
        }
        for col_idx in 0..n_cols {
            let c1_col = c
                .col_slice_mut(0, col_idx, kb)
                .ok_or_else(|| Error::InvalidInput {
                    detail: "expected col-major q".to_owned(),
                })?;
            for r in 0..kb {
                c1_col[r] -= w_rm[r * n_cols + col_idx];
            }
        }
    }

    Ok(())
}

// Form Q^T from the identity, expanding the active square by one
// row and column at each step. For v = [1; w], the new block is
// diag(1,Z) (I - tau v v^T), i.e. [[1-tau,-tau w^T],[t,Z+t w^T]]
// with t = -tau Z w. The new first column is also the scratch space.
fn accumulate_short(a: &[f64], taus: &[f64], q: &mut [f64], n: usize) {
    with_fma(
        #[inline(always)]
        move || {
            for (j, &tau) in taus.iter().enumerate().rev() {
                if tau == 0.0 {
                    continue;
                }
                let r = j + 1;
                let w = &a[j * n + r + 1..r * n];
                let (prefix, trailing) = q.split_at_mut((r + 1) * n);
                let lead = &mut prefix[r * n + r..];
                lead[0] = 1.0 - tau;
                let t = &mut lead[1..];
                // Keep four consecutive contributions to each t[i] in
                // registers. Preserve the serial left-to-right FMA chain.
                let (panels, tail) = w.as_chunks::<4>();
                for (wj, columns) in panels.iter().zip(trailing.chunks_exact(4 * n)) {
                    let (a, columns) = columns.split_at(n);
                    let (b, columns) = columns.split_at(n);
                    let (c, d) = columns.split_at(n);
                    for ((((ti, &a), &b), &c), &d) in t
                        .iter_mut()
                        .zip(&a[r + 1..])
                        .zip(&b[r + 1..])
                        .zip(&c[r + 1..])
                        .zip(&d[r + 1..])
                    {
                        *ti = wj[3]
                            .mul_add(d, wj[2].mul_add(c, wj[1].mul_add(b, wj[0].mul_add(a, *ti))));
                    }
                }
                for (&wj, col) in tail
                    .iter()
                    .zip(trailing[panels.len() * 4 * n..].chunks_exact(n))
                {
                    for (ti, &qij) in t.iter_mut().zip(&col[r + 1..]) {
                        *ti = wj.mul_add(qij, *ti);
                    }
                }
                for x in t.iter_mut() {
                    *x *= -tau;
                }
                for (&wj, col) in w.iter().zip(trailing.chunks_exact_mut(n)) {
                    col[r] = -tau * wj;
                    for (qij, &ti) in col[r + 1..].iter_mut().zip(t.iter()) {
                        *qij = wj.mul_add(ti, *qij);
                    }
                }
            }
            for j in 1..n {
                for i in j + 1..n {
                    q.swap(i + j * n, j + i * n);
                }
            }
        },
    );
}

#[inline]
fn trd_wy_workers(par: Par, n: usize) -> usize {
    let budget = if cfg!(feature = "rayon") {
        par.partition_budget().min(MAX_TRD_WY_WORKERS)
    } else {
        1
    };
    budget.min(n.div_ceil(64)).max(1)
}

#[inline]
fn trd_wy_worker_bytes(rows: usize, width: usize) -> Result<usize> {
    let overflow = || Error::AllocationFailed {
        bytes: usize::MAX,
        align: 64,
    };
    let kb = SYMEIG_NB.min(rows);
    let w_bytes = Workspace::bytes_for::<f64>(kb.checked_mul(width).ok_or_else(overflow)?)?
        .checked_mul(2)
        .ok_or_else(overflow)?;
    let tail = rows - kb;
    let g0 = gemm_workspace_bytes(kb, width, kb, Par::Seq)?;
    let g1 = gemm_workspace_bytes(kb, width, tail, Par::Seq)?;
    let g2 = gemm_workspace_bytes(tail, width, kb, Par::Seq)?;
    w_bytes.checked_add(g0.max(g1).max(g2)).ok_or_else(overflow)
}

/// Workspace bytes required by [`accumulate_tridiag_q_in_place`] when `reduced == true` (`0` heap
/// allocations across all workers without [`crate::spectral::WyScratch`]).
pub(super) fn accumulate_tridiag_q_ws_bytes(n: usize, par: Par) -> Result<usize> {
    if n <= 2 {
        return Ok(0);
    }
    let overflow = || Error::AllocationFailed {
        bytes: usize::MAX,
        align: 64,
    };
    let k_trd = n - 2;
    let t_bytes = Workspace::bytes_for::<f64>(
        (SYMEIG_NB * SYMEIG_NB)
            .checked_mul(k_trd.div_ceil(SYMEIG_NB))
            .ok_or_else(overflow)?,
    )?;
    let nworkers = trd_wy_workers(par, n);
    let max_w = n.div_ceil(nworkers).min(TRD_WY_SLAB);
    let workers_bytes = trd_wy_worker_bytes(n - 1, max_w)?
        .checked_mul(nworkers)
        .ok_or_else(overflow)?;
    t_bytes.checked_add(workers_bytes).ok_or_else(overflow)
}

/// Accumulate the orthogonal tridiagonalization basis
/// $Q = H_0 H_1 \cdots H_{n-3} = \operatorname{diag}(1, Q_{\text{sub}}) \in \mathbb{R}^{n \times n}$
/// into `q` in place by backward accumulation. For larger matrices use
/// BLAS-3 compact-WY blocks (`LAPACK dorgtr`, `UPLO = 'L'`).
/// With `reduced` set, apply Q to the existing tridiagonal eigenvectors.
/// Otherwise build Q from the identity, skipping columns that cannot change.
pub(crate) fn accumulate_tridiag_q_in_place(
    a_factors: MatRef<'_, f64>,
    taus: &[f64],
    mut q: MatMut<'_, f64>,
    reduced: bool,
    par: Par,
    ws: &mut Workspace,
    _wy: &mut crate::spectral::WyScratch,
) -> Result<()> {
    let n = a_factors.nrows();
    if !reduced {
        q.fill(0.0);
        for i in 0..n {
            q[(i, i)] = 1.0;
        }
    }
    if n <= 2 {
        return Ok(());
    }

    if !reduced
        && n <= DIRECT_Q_LIMIT
        && let (Some(a), Some(q)) = (
            a_factors.try_as_col_major_slice(),
            q.try_as_col_major_slice_mut(),
        )
    {
        accumulate_short(a, taus, q, n);
        return Ok(());
    }

    if reduced {
        let k_trd = n - 2;
        let sub_dim = n - 1;
        let num_blocks = k_trd.div_ceil(SYMEIG_NB);
        let stride_t = SYMEIG_NB * SYMEIG_NB;
        let total_bytes = accumulate_tridiag_q_ws_bytes(n, par)?;
        let frame = ws.try_scope(total_bytes)?;
        let (t_all, mut rest_frame) = frame.try_alloc::<f64>(num_blocks * stride_t)?;

        for blk_idx in 0..num_blocks {
            let b0 = blk_idx * SYMEIG_NB;
            let kb = (k_trd - b0).min(SYMEIG_NB);
            let rows = sub_dim - b0;
            let v_blk = a_factors.submatrix(1 + b0, b0, rows, kb)?;
            build_panel_wy_t(
                v_blk,
                &taus[b0..b0 + kb],
                &mut t_all[blk_idx * stride_t..blk_idx * stride_t + kb * kb],
            )?;
        }

        let nworkers = trd_wy_workers(par, n);
        let max_w = n.div_ceil(nworkers).min(TRD_WY_SLAB);
        let per_worker = trd_wy_worker_bytes(sub_dim, max_w)?;
        let mut splits: [Option<(MatMut<'_, f64>, WorkspaceFrame<'_>)>; MAX_TRD_WY_WORKERS] =
            [const { None }; MAX_TRD_WY_WORKERS];
        let mut rem_q = q.subrows_mut(1, sub_dim)?;
        for (idx, slot) in splits[..nworkers].iter_mut().enumerate() {
            let width = n / nworkers + usize::from(idx < n % nworkers);
            let (slab, tail_q) = rem_q.split_at_col_mut(width)?;
            let (w_frame, tail_f) = rest_frame.try_split_bytes(per_worker)?;
            *slot = Some((slab, w_frame));
            rem_q = tail_q;
            rest_frame = tail_f;
        }

        let t_all_ref = &*t_all;
        return crate::spectral::parallel_segments(par, &mut splits[..nworkers], 2, |_, group| {
            for item in group.iter_mut() {
                if let Some((mut part, mut w_frame)) = item.take() {
                    for col in (0..part.ncols()).step_by(TRD_WY_SLAB) {
                        let width = (part.ncols() - col).min(TRD_WY_SLAB);
                        let mut slab = part.reborrow_mut().subcols_mut(col, width)?;
                        for blk_idx in (0..num_blocks).rev() {
                            let b0 = blk_idx * SYMEIG_NB;
                            let kb = (k_trd - b0).min(SYMEIG_NB);
                            let rows = sub_dim - b0;
                            let v_blk = a_factors.submatrix(1 + b0, b0, rows, kb)?;
                            let t_blk =
                                &t_all_ref[blk_idx * stride_t..blk_idx * stride_t + kb * kb];
                            let c_sub = slab.reborrow_mut().subrows_mut(b0, rows)?;
                            super::sbr::apply_wy1_block_with_frame(
                                v_blk,
                                t_blk,
                                kb,
                                c_sub,
                                w_frame.reborrow(),
                            )?;
                        }
                    }
                }
            }
            Ok(())
        });
    }

    let mut t_buf = [0.0_f64; SYMEIG_NB * SYMEIG_NB];
    let k_trd = n - 2;
    let sub_dim = n - 1;

    let num_blocks = k_trd.div_ceil(SYMEIG_NB);
    for blk_idx in (0..num_blocks).rev() {
        let b0 = blk_idx * SYMEIG_NB;
        let kb = (k_trd - b0).min(SYMEIG_NB);
        let rows = sub_dim - b0;

        let v_blk = a_factors.submatrix(1 + b0, b0, rows, kb)?;
        let mut t_mat = MatMut::from_col_major_slice_mut(&mut t_buf[..kb * kb], kb, kb)?;
        build_block_householder_t(v_blk, &taus[b0..b0 + kb], t_mat.reborrow_mut(), ws)?;

        let q_sub = q.reborrow_mut().submatrix_mut(1 + b0, 1 + b0, rows, rows)?;
        apply_block_householder_left_in_place(v_blk, t_mat.as_ref(), q_sub, par, ws)?;
    }

    Ok(())
}

/// Rank-1 column-major panel update $A \leftarrow A + \alpha x y^\top$ without per-call full-view
/// finiteness scans on skew-band strided submatrices.
#[inline]
pub(crate) fn ger_panel_col_major(
    alpha: f64,
    x: &[f64],
    y: &[f64],
    mut a: MatMut<'_, f64>,
) -> Result<()> {
    let (m, n) = a.shape();
    if alpha == 0.0 || m == 0 || n == 0 {
        return Ok(());
    }
    with_fma(
        #[inline(always)]
        || {
            let mut j = 0_usize;
            while j + 4 <= n {
                if let Some([c0, c1, c2, c3]) = a.col_slices_4_mut(0, j, m) {
                    let (a0, a1, a2, a3) = (
                        alpha * y[j],
                        alpha * y[j + 1],
                        alpha * y[j + 2],
                        alpha * y[j + 3],
                    );
                    for ((((d0, d1), d2), d3), &xi) in c0
                        .iter_mut()
                        .zip(c1.iter_mut())
                        .zip(c2.iter_mut())
                        .zip(c3.iter_mut())
                        .zip(x.iter())
                    {
                        *d0 = a0.mul_add(xi, *d0);
                        *d1 = a1.mul_add(xi, *d1);
                        *d2 = a2.mul_add(xi, *d2);
                        *d3 = a3.mul_add(xi, *d3);
                    }
                    j += 4;
                } else {
                    break;
                }
            }
            while j < n {
                let aj = alpha * y[j];
                if aj != 0.0 {
                    let col = a
                        .col_slice_mut(0, j, m)
                        .ok_or_else(|| Error::InvalidInput {
                            detail: "ger_panel_col_major requires unit-row-stride view".to_owned(),
                        })?;
                    for (d, &xi) in col.iter_mut().zip(x.iter()) {
                        *d = aj.mul_add(xi, *d);
                    }
                }
                j += 1;
            }
            Ok(())
        },
    )
}

/// Build the upper-triangular $k \times k$ compact-WY factor $T$ (`dlarft`, column-major) for a
/// column-major unit-lower-trapezoidal reflector panel `v` ($m \times k$, $k \le 64$) using stack
/// scratch only (`0` workspace bytes).
pub(crate) fn build_panel_wy_t(
    v: MatRef<'_, f64>,
    taus: &[f64],
    t_col_major: &mut [f64],
) -> Result<()> {
    let m = v.nrows();
    let k = taus.len();
    t_col_major[..k * k].fill(0.0);
    let mut z = [0.0_f64; 64];
    for j in 0..k {
        let tau_j = taus[j];
        t_col_major[j * k + j] = tau_j;
        if j == 0 || tau_j == 0.0 {
            continue;
        }
        for (r, slot) in z.iter_mut().enumerate().take(j) {
            *slot = -tau_j * v[(j, r)];
        }
        if j + 1 < m {
            let v_bot_left = v.submatrix(j + 1, 0, m - j - 1, j)?;
            let v_col = v.col(j)?;
            let v_slice = v_col
                .try_as_col_major_slice()
                .ok_or_else(|| Error::InvalidInput {
                    detail: "build_panel_wy_t requires column-major panel".to_owned(),
                })?;
            gemv_panel_into(
                1.0,
                &mut z[..j],
                -tau_j,
                v_bot_left.transpose(),
                &v_slice[j + 1..m],
            )?;
        }
        with_fma(
            #[inline(always)]
            || {
                for (c, &zc) in z.iter().enumerate().take(j) {
                    for r in 0..=c {
                        t_col_major[j * k + r] =
                            zc.mul_add(t_col_major[c * k + r], t_col_major[j * k + r]);
                    }
                }
            },
        );
    }
    Ok(())
}

/// Internal SBR/QR panel BLAS-3 GEMM over a [`WorkspaceFrame`]: executes the full SIMD/parallel
/// [`gemm_into_with_frame`] fast path on ordinary panels, and when an orthogonal elimination
/// residual decays below $2^{-480}$ so [`gemm_into_with_frame`] rejects a harmless $< 2^{-1075}$
/// product underflow without mutating `c`, falls back to ordered FMA while still rejecting
/// genuine overflow.
#[inline]
pub(crate) fn sbr_gemm_with_frame(
    beta: f64,
    mut c: MatMut<'_, f64>,
    alpha: f64,
    a: MatRef<'_, f64>,
    b: MatRef<'_, f64>,
    par: Par,
    frame: WorkspaceFrame<'_>,
) -> Result<()> {
    match gemm_into_with_frame(beta, c.reborrow_mut(), alpha, a, b, par, frame) {
        Ok(()) => Ok(()),
        Err(Error::NumericalInstability { .. }) => {
            sbr_gemm_subnormal_fallback(beta, c, alpha, a, b)
        }
        Err(err) => Err(err),
    }
}

#[cold]
fn sbr_gemm_subnormal_fallback(
    beta: f64,
    mut c: MatMut<'_, f64>,
    alpha: f64,
    a: MatRef<'_, f64>,
    b: MatRef<'_, f64>,
) -> Result<()> {
    let (m, n, k_dim) = (c.nrows(), c.ncols(), a.ncols());
    with_fma(
        #[inline(always)]
        || {
            for j in 0..n {
                for i in 0..m {
                    let mut sum = 0.0_f64;
                    for p in 0..k_dim {
                        sum = a[(i, p)].mul_add(b[(p, j)], sum);
                    }
                    let val = if beta == 0.0 {
                        alpha * sum
                    } else {
                        alpha.mul_add(sum, beta * c[(i, j)])
                    };
                    if !val.is_finite() {
                        return Err(Error::NumericalInstability {
                            detail: "SBR panel GEMM overflowed finite f64 range".to_owned(),
                        });
                    }
                    c[(i, j)] = val;
                }
            }
            Ok(())
        },
    )
}

/// Internal lower-triangular BLIS `gemmt` wrapper (`1T == NT` `0`-ULP deterministic) with cold
/// ordered-FMA subnormal fallback operating strictly on the lower triangle ($i \ge j$), leaving
/// the strict upper triangle ($i < j$) of `c` completely unread and unmodified.
#[inline]
pub(crate) fn sbr_gemmt_lower_with_frame(
    beta: f64,
    mut c: MatMut<'_, f64>,
    alpha: f64,
    a: MatRef<'_, f64>,
    b: MatRef<'_, f64>,
    par: Par,
    frame: WorkspaceFrame<'_>,
) -> Result<()> {
    match gemmt_lower_into_with_frame(beta, c.reborrow_mut(), alpha, a, b, par, frame) {
        Ok(()) => Ok(()),
        Err(Error::NumericalInstability { .. }) => {
            sbr_gemmt_lower_subnormal_fallback(beta, c, alpha, a, b)
        }
        Err(err) => Err(err),
    }
}

#[cold]
fn sbr_gemmt_lower_subnormal_fallback(
    beta: f64,
    mut c: MatMut<'_, f64>,
    alpha: f64,
    a: MatRef<'_, f64>,
    b: MatRef<'_, f64>,
) -> Result<()> {
    let (n, k_dim) = (c.nrows(), a.ncols());
    with_fma(
        #[inline(always)]
        || {
            for j in 0..n {
                for i in j..n {
                    let mut sum = 0.0_f64;
                    for p in 0..k_dim {
                        sum = a[(i, p)].mul_add(b[(p, j)], sum);
                    }
                    let val = if beta == 0.0 {
                        alpha * sum
                    } else {
                        alpha.mul_add(sum, beta * c[(i, j)])
                    };
                    if !val.is_finite() {
                        return Err(Error::NumericalInstability {
                            detail: "lower-triangular GEMMT overflowed finite f64 range".to_owned(),
                        });
                    }
                    c[(i, j)] = val;
                }
            }
            Ok(())
        },
    )
}

#[cfg(test)]
mod tests {
    #[cfg(feature = "rayon")]
    use super::{Par, reduce_panel_dlatrd};

    #[cfg(feature = "rayon")]
    #[test]
    fn overflowing_symmetric_panel_fails_with_either_partition() {
        let n = super::PARALLEL_SYMV_MIN + 3;
        let run = |par| {
            let mut a = linearspan_core::Mat::zeros(n, n);
            a[(1, 0)] = 1.;
            a[(2, 0)] = 1.;
            a[(2, 1)] = f64::MAX;
            a[(2, 2)] = f64::MAX;
            let mut w = linearspan_core::Mat::zeros(n, 1);
            reduce_panel_dlatrd(
                par,
                a.as_mut(),
                1,
                w.as_mut(),
                &mut [0.],
                &mut [0.],
                &mut [0.],
                &mut [0.],
                &mut vec![f64::NAN; 3 * n],
            )
        };
        let expected = run(Par::Seq);
        assert!(matches!(
            expected,
            Err(super::Error::NumericalInstability { .. })
        ));
        assert_eq!(run(Par::Threads(3)), expected);
    }

    #[cfg(feature = "rayon")]
    #[test]
    fn parallel_symmetric_panel_preserves_serial_reduction_order() {
        // Successive tails cross the grouping threshold. Poison the unused upper triangle.
        let n = super::PARALLEL_SYMV_MIN + 3;
        let run = |par| {
            let mut a = linearspan_core::Mat::from_fn(n, n, |i, j| {
                if i < j {
                    f64::NAN
                } else {
                    ((i + 19 * j + 3) % 107) as f64 - 53.0
                }
            });
            let mut w = linearspan_core::Mat::zeros(n, 4);
            reduce_panel_dlatrd(
                par,
                a.as_mut(),
                4,
                w.as_mut(),
                &mut [0.0; 4],
                &mut [0.0; 4],
                &mut [0.0; 4],
                &mut [0.0; 4],
                &mut vec![f64::NAN; 3 * n],
            )
            .unwrap();
            w
        };
        let seq = run(Par::Seq);
        for workers in [2, 3, 4, 8] {
            let threaded = run(Par::Threads(workers));
            for j in 0..4 {
                for i in 0..n {
                    assert!(seq[(i, j)].is_finite());
                    assert_eq!(
                        seq[(i, j)].to_bits(),
                        threaded[(i, j)].to_bits(),
                        "({i}, {j})"
                    );
                }
            }
        }
    }
}
