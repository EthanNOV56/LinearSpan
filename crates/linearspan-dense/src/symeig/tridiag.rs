//! Blocked (`dsytrd` + `dlatrd`) and unblocked (`dsytd2`) Householder reduction of a real
//! symmetric matrix to tridiagonal form $Q^\top A Q = T$, plus backward accumulation of the
//! orthogonal basis $Q$ using either individual reflectors or compact-WY blocks.

use crate::spectral::checked_reflector;
use linearspan_blas::blas1::{ordered_dot, with_fma};
use linearspan_blas::blas2::symv_lower_panel_into;
use linearspan_blas::{
    apply_block_householder_left_in_place, axpy, blas2::gemv_panel_into, blas3::syr2k_lower_into,
    build_block_householder_t, householder_reflector, scal, symv_into,
};
use linearspan_core::{Error, MatMut, MatRef, Par, Result, Workspace};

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

// Long tails amortize three extra output vectors and the final sum.
pub(super) const PARALLEL_SYMV_MIN: usize = 384;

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
    let [(_, _, result, _), rest @ ..] = jobs;
    for (start, _, terms, _) in rest {
        for (sum, contribution) in result[start..].iter_mut().zip(terms) {
            *sum += *contribution;
        }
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
        let nb = SYMEIG_NB;
        let rem = m - nb;

        let mut sub = a.reborrow_mut().submatrix_mut(k0, k0, m, m)?;
        let mut w_mat = w_store.reborrow_mut().submatrix_mut(0, 0, m, nb)?;

        // The later merge already reserves an n-square workspace.
        // Here m <= n and 3*m <= n*n for every blocked panel.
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
            &mut z_buf,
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

/// Zero-heap-allocation tridiagonal reduction + `dorgtr` orthogonal accumulation operating purely
/// over pre-checked-out [`Workspace`] slices (`a_col_major` of length `n * n`, `q_col_major` of
/// length `n * n`, `w_buf` of length `n * SYMEIG_NB`, and `p_buf` of length `n`).
#[allow(
    clippy::too_many_arguments,
    reason = "Internal zero-alloc WorkspaceFrame kernel accepts pre-split 64B-aligned buffers directly."
)]
pub(crate) fn tridiag_reduce_and_accumulate_in_slices(
    a_buf: &mut [f64],
    q_buf: &mut [f64],
    n: usize,
    d: &mut [f64],
    e: &mut [f64],
    taus: &mut [f64],
    w_buf: &mut [f64],
    p_buf: &mut [f64],
) -> Result<()> {
    let mut z_buf = [0.0_f64; SYMEIG_NB];

    {
        let mut a = MatMut::from_col_major_slice_mut(a_buf, n, n)?;
        let mut k0 = 0_usize;
        while k0 + SYMEIG_NB + 1 < n {
            let m = n - k0;
            let nb = SYMEIG_NB;
            let rem = m - nb;

            let mut sub = a.reborrow_mut().submatrix_mut(k0, k0, m, m)?;
            let mut w_mat = MatMut::from_col_major_slice_mut(&mut w_buf[..m * nb], m, nb)?;

            reduce_panel_dlatrd(
                Par::Seq,
                sub.reborrow_mut(),
                nb,
                w_mat.reborrow_mut(),
                &mut d[k0..k0 + nb],
                &mut e[k0..k0 + nb],
                &mut taus[k0..k0 + nb],
                &mut z_buf,
                q_buf,
            )?;

            // Update ONLY the lower triangle (`r >= c`) of `m_trail` (`rem x rem`) in 1/2 the FLOPs
            // of two full GEMMs using unit-stride `axpy`, with zero Workspace re-entry!
            let (panel_cols, mut trail_cols) = sub.split_at_col_mut(nb)?;
            let v_trail = panel_cols.as_ref().subrows(nb, rem)?;
            let w_trail = w_mat.as_ref().subrows(nb, rem)?;

            for p in 0..nb {
                let v_col_view = v_trail.col(p)?;
                let w_col_view = w_trail.col(p)?;
                let v_slice =
                    v_col_view
                        .try_as_col_major_slice()
                        .ok_or_else(|| Error::InvalidInput {
                            detail: "expected col-major v_trail".to_owned(),
                        })?;
                let w_slice =
                    w_col_view
                        .try_as_col_major_slice()
                        .ok_or_else(|| Error::InvalidInput {
                            detail: "expected col-major w_trail".to_owned(),
                        })?;

                for c in 0..rem {
                    let vc = v_slice[c];
                    let wc = w_slice[c];
                    let mut m_col_view = trail_cols.reborrow_mut().col_mut(c)?;
                    let m_col = m_col_view.try_as_col_major_slice_mut().ok_or_else(|| {
                        Error::InvalidInput {
                            detail: "expected col-major m_trail".to_owned(),
                        }
                    })?;
                    let dst = &mut m_col[nb + c..nb + rem];
                    if wc != 0.0 {
                        axpy(-wc, &v_slice[c..rem], dst)?;
                    }
                    if vc != 0.0 {
                        axpy(-vc, &w_slice[c..rem], dst)?;
                    }
                }
            }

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
        )?;
    }

    // Initialize the basis for backward accumulation.
    q_buf.fill(0.0);
    for i in 0..n {
        q_buf[i * n + i] = 1.0;
    }
    if n <= 2 {
        return Ok(());
    }

    if n <= DIRECT_Q_LIMIT {
        accumulate_short(a_buf, taus, q_buf, n);
        return Ok(());
    }
    let mut t_tile = [0.0_f64; SYMEIG_NB * SYMEIG_NB];
    let k_trd = n - 2;
    let num_blocks = k_trd.div_ceil(SYMEIG_NB);
    for blk_idx in (0..num_blocks).rev() {
        let b0 = blk_idx * SYMEIG_NB;
        let kb = (k_trd - b0).min(SYMEIG_NB);
        let n_cols = (n - 1) - b0;

        // Build upper-triangular `kb x kb` compact-WY `T` in `t_tile`.
        for j_loc in 0..kb {
            let g_col = b0 + j_loc;
            let tau_j = taus[g_col];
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
            let v_j_tail = &a_buf[g_col * n + (g_col + 2)..(g_col + 1) * n];
            for (r, z_slot) in z_buf.iter_mut().enumerate().take(j_loc) {
                let g_r = b0 + r;
                let v_r_at_j = a_buf[g_r * n + (g_col + 1)];
                let v_r_tail = &a_buf[g_r * n + (g_col + 2)..(g_r + 1) * n];
                let d_tail = ordered_dot(v_r_tail, v_j_tail)?;
                *z_slot = -tau_j * (v_r_at_j + d_tail);
            }
            for r in 0..j_loc {
                let mut sum = 0.0_f64;
                for (c_idx, &zc) in z_buf.iter().enumerate().take(j_loc).skip(r) {
                    sum = t_tile[c_idx * kb + r].mul_add(zc, sum);
                }
                t_tile[j_loc * kb + r] = sum;
            }
        }

        // Apply `I - V_blk * T * V_blk^T` to `q_buf[(1 + b0)..n, (1 + b0)..n]` using `w_buf[..kb * n_cols]`.
        let w_slice = &mut w_buf[..kb * n_cols];
        for c_off in 0..n_cols {
            let q_col_idx = 1 + b0 + c_off;
            let q_col = &q_buf[q_col_idx * n + (1 + b0)..(q_col_idx + 1) * n];
            let w_col = &mut w_slice[c_off * kb..(c_off + 1) * kb];
            for (loc_r, w_slot) in w_col.iter_mut().enumerate() {
                let g_col = b0 + loc_r;
                let v_tail = &a_buf[g_col * n + (g_col + 2)..(g_col + 1) * n];
                let tail_dot = ordered_dot(v_tail, &q_col[loc_r + 1..])?;
                *w_slot = q_col[loc_r] + tail_dot;
            }
            for loc_r in 0..kb {
                let mut sum = 0.0_f64;
                for p_idx in loc_r..kb {
                    sum = t_tile[p_idx * kb + loc_r].mul_add(w_col[p_idx], sum);
                }
                w_col[loc_r] = sum;
            }
        }

        for c_off in 0..n_cols {
            let q_col_idx = 1 + b0 + c_off;
            let q_col = &mut q_buf[q_col_idx * n + (1 + b0)..(q_col_idx + 1) * n];
            let w_col = &w_slice[c_off * kb..(c_off + 1) * kb];
            for (loc_r, &w_val) in w_col.iter().enumerate() {
                if w_val != 0.0 {
                    q_col[loc_r] -= w_val;
                    let g_col = b0 + loc_r;
                    let v_tail = &a_buf[g_col * n + (g_col + 2)..(g_col + 1) * n];
                    if !v_tail.is_empty() {
                        axpy(-w_val, v_tail, &mut q_col[loc_r + 1..])?;
                    }
                }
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
    wy: &mut crate::spectral::WyScratch,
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

    if reduced && super::use_wy_slabs(n, par) {
        return wy.apply(
            a_factors.subrows(1, n - 1)?,
            taus,
            q.subrows_mut(1, n - 1)?,
            SYMEIG_NB,
            par,
            ws,
        );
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

        let q_sub = q.reborrow_mut().submatrix_mut(
            1 + b0,
            if reduced { 0 } else { 1 + b0 },
            rows,
            if reduced { n } else { rows },
        )?;
        apply_block_householder_left_in_place(v_blk, t_mat.as_ref(), q_sub, par, ws)?;
    }

    Ok(())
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
