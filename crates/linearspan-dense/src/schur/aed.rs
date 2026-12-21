//! Aggressive Early Deflation (`AED`, Braman–Byers–Mathias 2002 Part I / LAPACK `dlaqr3`)
//! and Bai–Demmel adjacent Real Schur block swapping (`dlaexc` + `dlasy2` + `dtrexc`).

use linearspan_blas::{blas1::with_fma, householder_reflector};
use linearspan_core::{MatMut, MatRef, Par, Result, WorkspaceFrame, l2_norm};

use super::{
    dlahqr::{DLAHQR_CROSSOVER, dlahqr_slice},
    panel_gemm_with_frame,
    qr_multishift::schur_qr_driver_in_frame,
    solve_2x2,
};

/// Stability factor for accepting an adjacent Real Schur block swap (`LAPACK dlaexc`).
const SWAP_STABILITY_FACTOR: f64 = 20.0;

/// Solve the tiny $n_1 \times n_2$ ($n_1, n_2 \in \{1, 2\}$) continuous Sylvester equation
/// $T_{11} X - X T_{22} = \gamma T_{12}$ via Gaussian elimination with complete pivoting and
/// overflow scaling (`LAPACK dlasy2`).
fn solve_tiny_sylvester(
    t11: &[f64; 4],
    n1: usize,
    t22: &[f64; 4],
    n2: usize,
    t12: &[f64; 4],
) -> ([f64; 4], f64) {
    let m = n1 * n2;
    let mut sys = [0.0_f64; 16];
    let mut rhs = [0.0_f64; 4];

    let mut max_abs = 0.0_f64;
    for r in 0..n1 {
        for c in 0..n1 {
            max_abs = max_abs.max(t11[c * 2 + r].abs());
        }
    }
    for r in 0..n2 {
        for c in 0..n2 {
            max_abs = max_abs.max(t22[c * 2 + r].abs());
        }
    }
    let smin = (f64::EPSILON * max_abs).max(f64::MIN_POSITIVE);

    // Unknown X[i, j] sits at index `j * n1 + i` (`i in 0..n1`, `j in 0..n2`).
    for j in 0..n2 {
        for i in 0..n1 {
            let row = j * n1 + i;
            rhs[row] = t12[j * 2 + i];
            for k in 0..n1 {
                let col = j * n1 + k;
                sys[col * 4 + row] += t11[k * 2 + i];
            }
            for l in 0..n2 {
                let col = l * n1 + i;
                sys[col * 4 + row] -= t22[j * 2 + l];
            }
        }
    }

    let mut col_perm = [0_usize, 1, 2, 3];
    for step in 0..m {
        let mut best_val = -1.0_f64;
        let mut best_r = step;
        let mut best_c = step;
        for c in step..m {
            for r in step..m {
                let v = sys[c * 4 + r].abs();
                if v > best_val {
                    best_val = v;
                    best_r = r;
                    best_c = c;
                }
            }
        }
        if best_r != step {
            for c in 0..m {
                sys.swap(c * 4 + step, c * 4 + best_r);
            }
            rhs.swap(step, best_r);
        }
        if best_c != step {
            for r in 0..m {
                sys.swap(step * 4 + r, best_c * 4 + r);
            }
            col_perm.swap(step, best_c);
        }
        if sys[step * 4 + step].abs() < smin {
            sys[step * 4 + step] = if sys[step * 4 + step] < 0.0 {
                -smin
            } else {
                smin
            };
        }
        let piv = sys[step * 4 + step];
        for r in (step + 1)..m {
            let mult = sys[step * 4 + r] / piv;
            sys[step * 4 + r] = 0.0;
            for c in (step + 1)..m {
                sys[c * 4 + r] = (-mult).mul_add(sys[c * 4 + step], sys[c * 4 + r]);
            }
            rhs[r] = (-mult).mul_add(rhs[step], rhs[r]);
        }
    }

    let mut gamma = 1.0_f64;
    let mut sol = [0.0_f64; 4];
    for step in (0..m).rev() {
        let mut sum = rhs[step];
        for c in (step + 1)..m {
            sum = (-sys[c * 4 + step]).mul_add(sol[c], sum);
        }
        let piv = sys[step * 4 + step];
        if piv.abs() < 1.0 && sum.abs() > piv.abs() * (f64::MAX * 0.125) {
            gamma *= 0.5;
            for v in &mut rhs[..m] {
                *v *= 0.5;
            }
            for v in &mut sol[(step + 1)..m] {
                *v *= 0.5;
            }
            sum *= 0.5;
        }
        sol[step] = sum / piv;
    }

    let mut x_out = [0.0_f64; 4];
    for idx in 0..m {
        let orig = col_perm[idx];
        let i = orig % n1;
        let j = orig / n1;
        x_out[j * 2 + i] = sol[idx];
    }
    (x_out, gamma)
}

/// Attempt to swap adjacent diagonal Real Schur blocks at `j1` (size `n1 in {1, 2}`) and
/// `j1 + n1` (size `n2 in {1, 2}`) inside $n_w \times n_w$ `(t_win, v_win)` (`LAPACK dlaexc`).
///
/// Returns `true` if the swap succeeded within the backward-stability threshold; returns `false`
/// leaving `t_win` and `v_win` untouched if the swap would be numerically unstable.
pub(super) fn dlaexc_swap(
    mut t_win: MatMut<'_, f64>,
    mut v_win: MatMut<'_, f64>,
    j1: usize,
    n1: usize,
    n2: usize,
) -> bool {
    let nw = t_win.nrows();
    let d = n1 + n2;
    if j1 + d > nw {
        return false;
    }

    // Extract d x d local block `t_loc` (column-major stride 4).
    let mut t_loc = [0.0_f64; 16];
    let mut flat_for_norm = [0.0_f64; 16];
    for c in 0..d {
        for r in 0..d {
            let val = t_win[(j1 + r, j1 + c)];
            t_loc[c * 4 + r] = val;
            flat_for_norm[c * d + r] = val;
        }
    }
    let norm_t = l2_norm(&flat_for_norm[..d * d]);
    if !norm_t.is_finite() {
        return false;
    }

    let mut t11 = [0.0_f64; 4];
    let mut t22 = [0.0_f64; 4];
    let mut t12 = [0.0_f64; 4];
    for c in 0..n1 {
        for r in 0..n1 {
            t11[c * 2 + r] = t_loc[c * 4 + r];
        }
    }
    for c in 0..n2 {
        for r in 0..n2 {
            t22[c * 2 + r] = t_loc[(n1 + c) * 4 + (n1 + r)];
        }
        for r in 0..n1 {
            t12[c * 2 + r] = t_loc[(n1 + c) * 4 + r];
        }
    }

    let (x_mat, gamma) = solve_tiny_sylvester(&t11, n1, &t22, n2, &t12);

    // Build d x d orthogonal Q_loc from QR of W = [-X; gamma * I_{n2}] (d x n2).
    let mut w_cols = [[0.0_f64; 4]; 2];
    for c in 0..n2 {
        for r in 0..n1 {
            w_cols[c][r] = -x_mat[c * 2 + r];
        }
        w_cols[c][n1 + c] = gamma;
    }

    let mut q_loc = [0.0_f64; 16];
    for i in 0..d {
        q_loc[i * 4 + i] = 1.0;
    }

    // Reflector 0 on w_cols[0][0..d].
    let (_, tau0) = householder_reflector(&mut w_cols[0][..d]);
    if !tau0.is_finite() {
        return false;
    }
    if tau0 != 0.0 {
        // Right-apply H0 to q_loc (which is I_d -> H0).
        for r in 0..d {
            let mut dot = 0.0_f64;
            for k in 0..d {
                dot = q_loc[k * 4 + r].mul_add(w_cols[0][k], dot);
            }
            let f = tau0 * dot;
            for k in 0..d {
                q_loc[k * 4 + r] = (-f).mul_add(w_cols[0][k], q_loc[k * 4 + r]);
            }
        }
        if n2 == 2 {
            // Left-apply H0 to w_cols[1][0..d].
            let mut dot = 0.0_f64;
            for k in 0..d {
                dot = w_cols[0][k].mul_add(w_cols[1][k], dot);
            }
            let f = tau0 * dot;
            for k in 0..d {
                w_cols[1][k] = (-f).mul_add(w_cols[0][k], w_cols[1][k]);
            }
        }
    }

    if n2 == 2 {
        // Reflector 1 on w_cols[1][1..d].
        let (_, tau1) = householder_reflector(&mut w_cols[1][1..d]);
        if !tau1.is_finite() {
            return false;
        }
        if tau1 != 0.0 {
            for r in 0..d {
                let mut dot = 0.0_f64;
                for k in 1..d {
                    dot = q_loc[k * 4 + r].mul_add(w_cols[1][k], dot);
                }
                let f = tau1 * dot;
                for k in 1..d {
                    q_loc[k * 4 + r] = (-f).mul_add(w_cols[1][k], q_loc[k * 4 + r]);
                }
            }
        }
    }

    // Form t_new = Q_loc^T * t_loc * Q_loc.
    let mut tq = [0.0_f64; 16];
    let mut t_new = [0.0_f64; 16];
    for c in 0..d {
        for r in 0..d {
            let mut s = 0.0_f64;
            for k in 0..d {
                s = t_loc[k * 4 + r].mul_add(q_loc[c * 4 + k], s);
            }
            tq[c * 4 + r] = s;
        }
    }
    for c in 0..d {
        for r in 0..d {
            let mut s = 0.0_f64;
            for k in 0..d {
                s = q_loc[r * 4 + k].mul_add(tq[c * 4 + k], s);
            }
            if !s.is_finite() {
                return false;
            }
            t_new[c * 4 + r] = s;
        }
    }

    // Bai–Demmel backward-error test on bottom-left n1 x n2 block.
    let thresh = (SWAP_STABILITY_FACTOR * f64::EPSILON * norm_t).max(f64::MIN_POSITIVE);
    for c in 0..n2 {
        for r in n2..d {
            if t_new[c * 4 + r].abs() > thresh {
                return false;
            }
            t_new[c * 4 + r] = 0.0;
        }
    }

    // Standardize top 2x2 block (if n2 == 2) into canonical Real Schur form.
    if n2 == 2 {
        let Ok(s2) = solve_2x2(t_new[0], t_new[4], t_new[1], t_new[5], true) else {
            return false;
        };
        t_new[0] = s2.a;
        t_new[4] = s2.b;
        t_new[1] = s2.c;
        t_new[5] = s2.d;
        if s2.cs != 1.0 || s2.sn != 0.0 {
            for c in 2..d {
                let x = t_new[c * 4];
                let y = t_new[c * 4 + 1];
                t_new[c * 4] = s2.cs.mul_add(x, s2.sn * y);
                t_new[c * 4 + 1] = s2.cs.mul_add(y, -s2.sn * x);
            }
            for r in 0..d {
                let x = q_loc[r];
                let y = q_loc[4 + r];
                q_loc[r] = s2.cs.mul_add(x, s2.sn * y);
                q_loc[4 + r] = s2.cs.mul_add(y, -s2.sn * x);
            }
        }
    }

    // Standardize bottom 2x2 block (if n1 == 2) into canonical Real Schur form.
    if n1 == 2 {
        let o = n2;
        let Ok(s2) = solve_2x2(
            t_new[o * 4 + o],
            t_new[(o + 1) * 4 + o],
            t_new[o * 4 + o + 1],
            t_new[(o + 1) * 4 + o + 1],
            true,
        ) else {
            return false;
        };
        t_new[o * 4 + o] = s2.a;
        t_new[(o + 1) * 4 + o] = s2.b;
        t_new[o * 4 + o + 1] = s2.c;
        t_new[(o + 1) * 4 + o + 1] = s2.d;
        if s2.cs != 1.0 || s2.sn != 0.0 {
            for r in 0..o {
                let x = t_new[o * 4 + r];
                let y = t_new[(o + 1) * 4 + r];
                t_new[o * 4 + r] = s2.cs.mul_add(x, s2.sn * y);
                t_new[(o + 1) * 4 + r] = s2.cs.mul_add(y, -s2.sn * x);
            }
            for r in 0..d {
                let x = q_loc[o * 4 + r];
                let y = q_loc[(o + 1) * 4 + r];
                q_loc[o * 4 + r] = s2.cs.mul_add(x, s2.sn * y);
                q_loc[(o + 1) * 4 + r] = s2.cs.mul_add(y, -s2.sn * x);
            }
        }
    }

    // Commit swap to t_win and v_win.
    for c in 0..d {
        for r in 0..d {
            t_win[(j1 + r, j1 + c)] = t_new[c * 4 + r];
        }
    }

    with_fma(
        #[inline(always)]
        || {
            // Left-update t_win[j1..j1+d, j1+d..nw] <- Q_loc^T * t_win[...]
            for col in (j1 + d)..nw {
                let mut old = [0.0_f64; 4];
                for r in 0..d {
                    old[r] = t_win[(j1 + r, col)];
                }
                for r in 0..d {
                    let mut acc = 0.0_f64;
                    for k in 0..d {
                        acc = q_loc[r * 4 + k].mul_add(old[k], acc);
                    }
                    t_win[(j1 + r, col)] = acc;
                }
            }

            // Right-update t_win[0..j1, j1..j1+d] <- t_win[...] * Q_loc
            if j1 > 0
                && let Some(t_data) = t_win.try_as_col_major_slice_mut()
            {
                let nw_ld = nw;
                for row in 0..j1 {
                    let mut old = [0.0_f64; 4];
                    for c in 0..d {
                        old[c] = t_data[(j1 + c) * nw_ld + row];
                    }
                    for c in 0..d {
                        let mut acc = 0.0_f64;
                        for k in 0..d {
                            acc = old[k].mul_add(q_loc[c * 4 + k], acc);
                        }
                        t_data[(j1 + c) * nw_ld + row] = acc;
                    }
                }
            } else {
                for row in 0..j1 {
                    let mut old = [0.0_f64; 4];
                    for c in 0..d {
                        old[c] = t_win[(row, j1 + c)];
                    }
                    for c in 0..d {
                        let mut acc = 0.0_f64;
                        for k in 0..d {
                            acc = old[k].mul_add(q_loc[c * 4 + k], acc);
                        }
                        t_win[(row, j1 + c)] = acc;
                    }
                }
            }

            // Right-update v_win[0..nw, j1..j1+d] <- v_win[...] * Q_loc using contiguous column slices.
            if let Some(v_data) = v_win.try_as_col_major_slice_mut() {
                let nw_ld = nw;
                for row in 0..nw_ld {
                    let mut old = [0.0_f64; 4];
                    for c in 0..d {
                        old[c] = v_data[(j1 + c) * nw_ld + row];
                    }
                    for c in 0..d {
                        let mut acc = 0.0_f64;
                        for k in 0..d {
                            acc = old[k].mul_add(q_loc[c * 4 + k], acc);
                        }
                        v_data[(j1 + c) * nw_ld + row] = acc;
                    }
                }
            } else {
                for row in 0..nw {
                    let mut old = [0.0_f64; 4];
                    for c in 0..d {
                        old[c] = v_win[(row, j1 + c)];
                    }
                    for c in 0..d {
                        let mut acc = 0.0_f64;
                        for k in 0..d {
                            acc = old[k].mul_add(q_loc[c * 4 + k], acc);
                        }
                        v_win[(row, j1 + c)] = acc;
                    }
                }
            }
        },
    );

    true
}

/// Move a $1 \times 1$ block starting at `pos` upward toward `target` (`target <= pos`),
/// returning the final index reached (`>= target`).
fn move_1x1_up(
    mut t_win: MatMut<'_, f64>,
    mut v_win: MatMut<'_, f64>,
    mut pos: usize,
    target: usize,
) -> usize {
    while pos > target {
        let n1 = if pos >= 2 && t_win[(pos - 1, pos - 2)] != 0.0 {
            2
        } else {
            1
        };
        let j1 = pos - n1;
        if !dlaexc_swap(t_win.reborrow_mut(), v_win.reborrow_mut(), j1, n1, 1) {
            break;
        }
        pos = j1;
    }
    pos
}

/// Move a block of size `bs in {1, 2}` starting at `pos` upward toward `i_top`, returning the
/// updated `new_i_top` boundary separating tested-undeflated blocks from untested blocks.
fn trexc_move_block_to_top(
    mut t_win: MatMut<'_, f64>,
    mut v_win: MatMut<'_, f64>,
    pos: usize,
    bs: usize,
    i_top: usize,
) -> usize {
    if bs == 1 {
        let landed = move_1x1_up(t_win, v_win, pos, i_top);
        return landed + 1;
    }

    let mut cur = pos;
    while cur > i_top {
        // Check if a previous swap split the 2x2 block into two real 1x1 eigenvalues.
        if t_win[(cur + 1, cur)] == 0.0 {
            let p1 = move_1x1_up(t_win.reborrow_mut(), v_win.reborrow_mut(), cur, i_top);
            let p2 = move_1x1_up(t_win.reborrow_mut(), v_win.reborrow_mut(), cur + 1, p1 + 1);
            return p2 + 1;
        }
        let n1 = if cur >= 2 && t_win[(cur - 1, cur - 2)] != 0.0 {
            2
        } else {
            1
        };
        let j1 = cur - n1;
        if !dlaexc_swap(t_win.reborrow_mut(), v_win.reborrow_mut(), j1, n1, 2) {
            break;
        }
        cur = j1;
    }
    cur + 2
}

/// Extract eigenvalues of canonical quasi-triangular `t_win[0..limit, 0..limit]` into
/// `(shifts_re, shifts_im)` (writing from index `0`, returning count `<= limit`).
fn extract_window_shifts(
    t_win: MatRef<'_, f64>,
    limit: usize,
    shifts_re: &mut [f64],
    shifts_im: &mut [f64],
) -> usize {
    let mut out = 0_usize;
    let mut i = 0_usize;
    while i < limit && out < shifts_re.len() {
        if i + 1 < limit && t_win[(i + 1, i)] != 0.0 {
            let a = t_win[(i, i)];
            let b = t_win[(i, i + 1)];
            let c = t_win[(i + 1, i)];
            let d = t_win[(i + 1, i + 1)];
            if let Ok(s2) = solve_2x2(a, b, c, d, false)
                && out + 1 < shifts_re.len()
            {
                shifts_re[out] = s2.eig1.re;
                shifts_im[out] = s2.eig1.im;
                shifts_re[out + 1] = s2.eig2.re;
                shifts_im[out + 1] = s2.eig2.im;
                out += 2;
            } else {
                let im = b.abs().sqrt() * c.abs().sqrt();
                shifts_re[out] = a;
                shifts_im[out] = im;
                if out + 1 < shifts_re.len() {
                    shifts_re[out + 1] = a;
                    shifts_im[out + 1] = -im;
                    out += 2;
                } else {
                    out += 1;
                }
            }
            i += 2;
        } else {
            shifts_re[out] = t_win[(i, i)];
            shifts_im[out] = 0.0;
            out += 1;
            i += 1;
        }
    }
    out
}

/// Perform Aggressive Early Deflation (`LAPACK dlaqr3`) on trailing window `kwtop..hi`
/// (`nw = hi - kwtop`, `lo < kwtop < hi`) of active Hessenberg block `H[lo..hi, lo..hi]`.
///
/// Returns `(num_deflated, num_shifts)` where `shifts_re[..num_shifts]` and
/// `shifts_im[..num_shifts]` hold the undeflated window eigenvalues ordered for the next
/// multi-shift QR sweep. If internal window Schur iteration fails on an extreme subnormal
/// input, safely leaves `H` and `Z` untouched and returns `(0, 0)`.
#[allow(
    clippy::too_many_arguments,
    reason = "Internal dlaqr3 driver operates on active indices, optional Z, output shifts, and scoped WorkspaceFrame."
)]
pub(super) fn aggressive_early_deflation(
    mut h: MatMut<'_, f64>,
    z: Option<MatMut<'_, f64>>,
    lo: usize,
    hi: usize,
    nw: usize,
    want_t: bool,
    shifts_re: &mut [f64],
    shifts_im: &mut [f64],
    par: Par,
    frame: WorkspaceFrame<'_>,
) -> Result<(usize, usize)> {
    let n = h.nrows();
    let want_z = z.is_some();
    if nw == 0 || hi <= lo + nw {
        return Ok((0, 0));
    }
    let kwtop = hi - nw;
    let sigma = h[(kwtop, kwtop - 1)];

    let row_min = if want_t || want_z { 0 } else { lo };
    let col_max = if want_t || want_z { n } else { hi };

    if nw == 1 {
        if sigma == 0.0
            || sigma.abs() <= (f64::EPSILON * h[(kwtop, kwtop)].abs()).max(f64::MIN_POSITIVE)
        {
            h[(kwtop, kwtop - 1)] = 0.0;
            return Ok((1, 0));
        }
        shifts_re[0] = h[(kwtop, kwtop)];
        shifts_im[0] = 0.0;
        return Ok((0, 1));
    }

    // Allocate nw x nw `t_win` and `v_win` in workspace frame.
    let (t_slice, frame) = frame.try_alloc::<f64>(nw * nw)?;
    let (v_slice, mut rest_frame) = frame.try_alloc_zeroed::<f64>(nw * nw)?;
    for c in 0..nw {
        v_slice[c * nw + c] = 1.0;
        for r in 0..nw {
            t_slice[c * nw + r] = h[(kwtop + r, kwtop + c)];
        }
    }

    // Compute Real Schur decomposition T_win = V_win^T * H_win * V_win directly inside `WorkspaceFrame`
    // (0 heap allocations even for `nw > DLAHQR_CROSSOVER` at `n >= 590`).
    let schur_ok = if nw <= DLAHQR_CROSSOVER {
        dlahqr_slice(t_slice, Some(v_slice), nw, 0, nw, true).is_ok()
    } else {
        let t_view = MatMut::from_col_major_slice_mut(t_slice, nw, nw)?;
        let v_view = MatMut::from_col_major_slice_mut(v_slice, nw, nw)?;
        schur_qr_driver_in_frame(
            t_view,
            Some(v_view),
            0,
            nw,
            true,
            par,
            rest_frame.reborrow(),
        )
        .is_ok()
    };
    if !schur_ok {
        return Ok((0, 0));
    }

    // 3-zone deflation & block-reordering loop:
    //   [0 .. i_top)     : tested & undeflated
    //   [i_top .. k_bot) : untested
    //   [k_bot .. nw)    : tested & deflated
    let mut i_top = 0_usize;
    let mut k_bot = nw;

    {
        let mut t_win = MatMut::from_col_major_slice_mut(t_slice, nw, nw)?;
        let mut v_win = MatMut::from_col_major_slice_mut(v_slice, nw, nw)?;

        if sigma == 0.0 {
            k_bot = 0;
        }

        while k_bot > i_top {
            let is_pair = k_bot >= i_top + 2 && t_win[(k_bot - 1, k_bot - 2)] != 0.0;
            if !is_pair {
                let idx = k_bot - 1;
                let s_abs = (sigma * v_win[(0, idx)]).abs();
                let mut scale = t_win[(idx, idx)].abs();
                if scale == 0.0 {
                    scale = sigma.abs();
                }
                if s_abs <= (f64::EPSILON * scale).max(f64::MIN_POSITIVE) {
                    k_bot -= 1;
                } else {
                    i_top = trexc_move_block_to_top(
                        t_win.reborrow_mut(),
                        v_win.reborrow_mut(),
                        idx,
                        1,
                        i_top,
                    );
                }
            } else {
                let idx = k_bot - 2;
                let s0 = (sigma * v_win[(0, idx)]).abs();
                let s1 = (sigma * v_win[(0, idx + 1)]).abs();
                let s_max = s0.max(s1);
                let im_est =
                    t_win[(idx, idx + 1)].abs().sqrt() * t_win[(idx + 1, idx)].abs().sqrt();
                let mut scale = t_win[(idx, idx)].abs() + im_est;
                if scale == 0.0 {
                    scale = sigma.abs();
                }
                if s_max <= (f64::EPSILON * scale).max(f64::MIN_POSITIVE) {
                    k_bot -= 2;
                } else {
                    i_top = trexc_move_block_to_top(
                        t_win.reborrow_mut(),
                        v_win.reborrow_mut(),
                        idx,
                        2,
                        i_top,
                    );
                }
            }
        }
    }

    let nd = nw - k_bot;
    let num_shifts = {
        let t_ref = MatRef::from_col_major_slice(t_slice, nw, nw)?;
        extract_window_shifts(t_ref, k_bot, shifts_re, shifts_im)
    };

    // If zero eigenvalues deflated (and spike wasn't already zero), return the exact shifts
    // without spending FLOPs restoring Hessenberg form or updating off-diagonal blocks of H and Z!
    if nd == 0 && sigma != 0.0 {
        return Ok((0, num_shifts));
    }

    // At least one eigenvalue deflated (`nd > 0`): restore `0..k_bot` + spike back to Hessenberg form!
    let new_spike = if k_bot == 0 {
        0.0
    } else if k_bot == 1 {
        sigma * v_slice[0]
    } else {
        // 1. Annihilate spike[1..k_bot] into spike[0] = beta via one Householder reflector P_0.
        let (spike_vec, mut hess_frame) = rest_frame.reborrow().try_alloc::<f64>(k_bot)?;
        for j in 0..k_bot {
            spike_vec[j] = sigma * v_slice[j * nw];
        }
        let (beta0, tau0) = householder_reflector(spike_vec);
        if !beta0.is_finite() || !tau0.is_finite() {
            return Ok((0, num_shifts));
        }

        if tau0 != 0.0 {
            // Left-apply P_0 to t_win[0..k_bot, 0..nw].
            for col in 0..nw {
                let col_slice = &mut t_slice[col * nw..col * nw + k_bot];
                let mut dot = col_slice[0];
                for r in 1..k_bot {
                    dot = spike_vec[r].mul_add(col_slice[r], dot);
                }
                let f = tau0 * dot;
                col_slice[0] -= f;
                for r in 1..k_bot {
                    col_slice[r] = (-f).mul_add(spike_vec[r], col_slice[r]);
                }
            }
            // Right-apply P_0 to t_win[0..k_bot, 0..k_bot].
            for row in 0..k_bot {
                let mut dot = t_slice[row];
                for c in 1..k_bot {
                    dot = t_slice[c * nw + row].mul_add(spike_vec[c], dot);
                }
                let f = tau0 * dot;
                t_slice[row] -= f;
                for c in 1..k_bot {
                    t_slice[c * nw + row] = (-f).mul_add(spike_vec[c], t_slice[c * nw + row]);
                }
            }
            // Right-apply P_0 to v_win[0..nw, 0..k_bot].
            for row in 0..nw {
                let mut dot = v_slice[row];
                for c in 1..k_bot {
                    dot = v_slice[c * nw + row].mul_add(spike_vec[c], dot);
                }
                let f = tau0 * dot;
                v_slice[row] -= f;
                for c in 1..k_bot {
                    v_slice[c * nw + row] = (-f).mul_add(spike_vec[c], v_slice[c * nw + row]);
                }
            }
        }

        // 2. Reduce `t_win[0..k_bot, 0..k_bot]` back to upper Hessenberg form fixing index 0!
        if k_bot > 2 {
            // If k_bot <= 48, fast inline unblocked Hessenberg reduction on t_slice & v_slice directly
            // with zero heap allocations! For larger k_bot, use `reduce_to_hessenberg_in_frame`.
            restore_small_window_hessenberg(t_slice, v_slice, nw, k_bot, &mut hess_frame)?;
        }
        beta0
    };

    // Write restored `t_win` back to `H[kwtop..hi, kwtop..hi]` and `new_spike` to `H[kwtop, kwtop - 1]`.
    for c in 0..nw {
        for r in 0..nw {
            h[(kwtop + r, kwtop + c)] = t_slice[c * nw + r];
        }
    }
    h[(kwtop, kwtop - 1)] = new_spike;

    // Apply `V_win` to off-diagonal blocks of `H` and `Z` via BLAS-3 GEMM!
    let max_rows = (kwtop - row_min)
        .max(col_max - hi)
        .max(if want_z { n } else { 0 });
    if max_rows > 0 {
        let (tmp_buf, mut gemm_frame) = rest_frame.try_alloc::<f64>(max_rows * nw)?;
        let v_ref = MatRef::from_col_major_slice(v_slice, nw, nw)?;

        // 1. Top off-diagonal block H[row_min..kwtop, kwtop..hi] <- H[...] * V_win
        let top_rows = kwtop - row_min;
        if top_rows > 0 {
            let mut tmp_mat =
                MatMut::from_col_major_slice_mut(&mut tmp_buf[..top_rows * nw], top_rows, nw)?;
            let h_top = h.as_ref().submatrix(row_min, kwtop, top_rows, nw)?;
            panel_gemm_with_frame(
                0.0,
                tmp_mat.reborrow_mut(),
                1.0,
                h_top,
                v_ref,
                par,
                gemm_frame.reborrow(),
            )?;
            let mut h_dst = h
                .reborrow_mut()
                .submatrix_mut(row_min, kwtop, top_rows, nw)?;
            h_dst.copy_from(tmp_mat.as_ref())?;
        }

        // 2. Right off-diagonal block H[kwtop..hi, hi..col_max] <- V_win^T * H[...]
        let right_cols = col_max - hi;
        if right_cols > 0 {
            let mut tmp_mat =
                MatMut::from_col_major_slice_mut(&mut tmp_buf[..nw * right_cols], nw, right_cols)?;
            let h_right = h.as_ref().submatrix(kwtop, hi, nw, right_cols)?;
            panel_gemm_with_frame(
                0.0,
                tmp_mat.reborrow_mut(),
                1.0,
                v_ref.transpose(),
                h_right,
                par,
                gemm_frame.reborrow(),
            )?;
            let mut h_dst = h.reborrow_mut().submatrix_mut(kwtop, hi, nw, right_cols)?;
            h_dst.copy_from(tmp_mat.as_ref())?;
        }

        // 3. Orthogonal basis Z[0..n, kwtop..hi] <- Z[...] * V_win
        if let Some(z_mat) = z {
            let mut tmp_mat = MatMut::from_col_major_slice_mut(&mut tmp_buf[..n * nw], n, nw)?;
            let z_sub = z_mat.as_ref().submatrix(0, kwtop, n, nw)?;
            panel_gemm_with_frame(
                0.0,
                tmp_mat.reborrow_mut(),
                1.0,
                z_sub,
                v_ref,
                par,
                gemm_frame,
            )?;
            let mut z_dst = z_mat.submatrix_mut(0, kwtop, n, nw)?;
            z_dst.copy_from(tmp_mat.as_ref())?;
        }
    }

    Ok((nd, num_shifts))
}

/// Zero-allocation in-place Hessenberg restoration on `t_slice[0..k_bot, 0..k_bot]` (leading
/// dimension `nw`), updating trailing window columns `k_bot..nw` of `t_slice` from the left and
/// `v_slice[0..nw, 0..k_bot]` from the right, fixing index `0` so the spike at `(kwtop, kwtop-1)`
/// is invariant.
fn restore_small_window_hessenberg(
    t_slice: &mut [f64],
    v_slice: &mut [f64],
    nw: usize,
    k_bot: usize,
    frame: &mut WorkspaceFrame<'_>,
) -> Result<()> {
    let (work, _) = frame.reborrow().try_alloc::<f64>(nw)?;
    let (v_buf, _) = (work, ());

    with_fma(
        #[inline(always)]
        || -> Result<()> {
            for k in 0..(k_bot - 2) {
                let len = k_bot - (k + 1);
                v_buf[..len].copy_from_slice(&t_slice[k * nw + (k + 1)..k * nw + k_bot]);
                let (beta, tau) =
                    crate::spectral::checked_reflector(householder_reflector(&mut v_buf[..len]))?;
                t_slice[k * nw + k + 1] = beta;
                for r in (k + 2)..k_bot {
                    t_slice[k * nw + r] = 0.0;
                }
                if tau == 0.0 {
                    continue;
                }

                // Left-apply (I - tau v v^T) to t_slice[k+1..k_bot, k+1..nw].
                for col in (k + 1)..nw {
                    let col_data = &mut t_slice[col * nw + (k + 1)..col * nw + k_bot];
                    let mut dot = col_data[0];
                    for r in 1..len {
                        dot = v_buf[r].mul_add(col_data[r], dot);
                    }
                    let f = tau * dot;
                    col_data[0] -= f;
                    for r in 1..len {
                        col_data[r] = (-f).mul_add(v_buf[r], col_data[r]);
                    }
                }

                // Right-apply (I - tau v v^T) to t_slice[0..k_bot, k+1..k_bot].
                for row in 0..k_bot {
                    let mut dot = t_slice[(k + 1) * nw + row];
                    for (c, &vc) in v_buf.iter().enumerate().take(len).skip(1) {
                        dot = t_slice[(k + 1 + c) * nw + row].mul_add(vc, dot);
                    }
                    let f = tau * dot;
                    t_slice[(k + 1) * nw + row] -= f;
                    for (c, &vc) in v_buf.iter().enumerate().take(len).skip(1) {
                        let idx = (k + 1 + c) * nw + row;
                        t_slice[idx] = (-f).mul_add(vc, t_slice[idx]);
                    }
                }

                // Right-apply (I - tau v v^T) to v_slice[0..nw, k+1..k_bot].
                for row in 0..nw {
                    let mut dot = v_slice[(k + 1) * nw + row];
                    for (c, &vc) in v_buf.iter().enumerate().take(len).skip(1) {
                        dot = v_slice[(k + 1 + c) * nw + row].mul_add(vc, dot);
                    }
                    let f = tau * dot;
                    v_slice[(k + 1) * nw + row] -= f;
                    for (c, &vc) in v_buf.iter().enumerate().take(len).skip(1) {
                        let idx = (k + 1 + c) * nw + row;
                        v_slice[idx] = (-f).mul_add(vc, v_slice[idx]);
                    }
                }
            }
            Ok(())
        },
    )
}
