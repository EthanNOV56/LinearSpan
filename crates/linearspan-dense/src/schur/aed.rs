//! Aggressive Early Deflation (`AED`, Braman–Byers–Mathias 2002 Part I / LAPACK `dlaqr3`)
//! and Bai–Demmel adjacent Real Schur block swapping (`dlaexc` + `dlasy2` + `dtrexc`).

use linearspan_blas::{blas1::with_fma, givens_rotation, householder_reflector};
use linearspan_core::{MatMut, MatRef, Par, Result, WorkspaceFrame, l2_norm};

use super::{
    copy_col_major_slice_to_view, copy_view_to_col_major_slice,
    dlahqr::{
        DLAHQR_CROSSOVER, dlahqr_slice, fast_reflector_2, fast_reflector_3, fast_reflector_4,
    },
    fast_shift_2x2, gemm_left_t_in_place, gemm_right_in_place,
    qr_multishift::schur_qr_driver_in_frame,
    solve_2x2,
};

/// Stability factor for accepting an adjacent Real Schur block swap (`LAPACK dlaexc`).
const SWAP_STABILITY_FACTOR: f64 = 20.0;

/// Ordinary magnitude thresholds for inline Frobenius norm inside `dlaexc_swap`.
const NORM_LO: f64 = crate::pow2_f64(-400);
const NORM_HI: f64 = crate::pow2_f64(400);

/// Solve the tiny $n_1 \times n_2$ ($n_1, n_2 \in \{1, 2\}$) continuous Sylvester equation
/// $T_{11} X - X T_{22} = \gamma T_{12}$ via Gaussian elimination with complete pivoting and
/// overflow scaling (`LAPACK dlasy2`).
#[inline(always)]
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

/// Right-multiply contiguous column slice `cols[0..rows, 0..d]` (leading dimension `ld`,
/// `rows <= ld`, `d in {2, 3, 4}`) by `q_loc[0..d, 0..d]` (stride 4) in place.
///
/// Must be called inside `with_fma` so each specialized `d` branch auto-vectorizes across `0..rows`.
#[inline(always)]
fn right_apply_q_loc_col_major(
    cols: &mut [f64],
    ld: usize,
    rows: usize,
    q_loc: &[f64; 16],
    d: usize,
) {
    match d {
        2 => {
            let (c0_all, rest) = cols.split_at_mut(ld);
            let c0 = &mut c0_all[..rows];
            let c1 = &mut rest[..rows];
            let (q00, q10, q01, q11) = (q_loc[0], q_loc[1], q_loc[4], q_loc[5]);
            for (x0, x1) in c0.iter_mut().zip(c1.iter_mut()) {
                let (v0, v1) = (*x0, *x1);
                *x0 = v1.mul_add(q10, v0 * q00);
                *x1 = v1.mul_add(q11, v0 * q01);
            }
        }
        3 => {
            let (c0_all, rest) = cols.split_at_mut(ld);
            let (c1_all, rest) = rest.split_at_mut(ld);
            let c0 = &mut c0_all[..rows];
            let c1 = &mut c1_all[..rows];
            let c2 = &mut rest[..rows];
            let (q00, q10, q20) = (q_loc[0], q_loc[1], q_loc[2]);
            let (q01, q11, q21) = (q_loc[4], q_loc[5], q_loc[6]);
            let (q02, q12, q22) = (q_loc[8], q_loc[9], q_loc[10]);
            for ((x0, x1), x2) in c0.iter_mut().zip(c1.iter_mut()).zip(c2.iter_mut()) {
                let (v0, v1, v2) = (*x0, *x1, *x2);
                *x0 = v2.mul_add(q20, v1.mul_add(q10, v0 * q00));
                *x1 = v2.mul_add(q21, v1.mul_add(q11, v0 * q01));
                *x2 = v2.mul_add(q22, v1.mul_add(q12, v0 * q02));
            }
        }
        _ => {
            let (c0_all, rest) = cols.split_at_mut(ld);
            let (c1_all, rest) = rest.split_at_mut(ld);
            let (c2_all, rest) = rest.split_at_mut(ld);
            let c0 = &mut c0_all[..rows];
            let c1 = &mut c1_all[..rows];
            let c2 = &mut c2_all[..rows];
            let c3 = &mut rest[..rows];
            let (q00, q10, q20, q30) = (q_loc[0], q_loc[1], q_loc[2], q_loc[3]);
            let (q01, q11, q21, q31) = (q_loc[4], q_loc[5], q_loc[6], q_loc[7]);
            let (q02, q12, q22, q32) = (q_loc[8], q_loc[9], q_loc[10], q_loc[11]);
            let (q03, q13, q23, q33) = (q_loc[12], q_loc[13], q_loc[14], q_loc[15]);
            for (((x0, x1), x2), x3) in c0
                .iter_mut()
                .zip(c1.iter_mut())
                .zip(c2.iter_mut())
                .zip(c3.iter_mut())
            {
                let (v0, v1, v2, v3) = (*x0, *x1, *x2, *x3);
                *x0 = v3.mul_add(q30, v2.mul_add(q20, v1.mul_add(q10, v0 * q00)));
                *x1 = v3.mul_add(q31, v2.mul_add(q21, v1.mul_add(q11, v0 * q01)));
                *x2 = v3.mul_add(q32, v2.mul_add(q22, v1.mul_add(q12, v0 * q02)));
                *x3 = v3.mul_add(q33, v2.mul_add(q23, v1.mul_add(q13, v0 * q03)));
            }
        }
    }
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

    with_fma(
        #[inline(always)]
        || {
            // Fast closed-form 1x1 <-> 1x1 Givens swap (`LAPACK dlaexc` N1=1, N2=1).
            if d == 2 {
                let t11 = t_win[(j1, j1)];
                let t12 = t_win[(j1, j1 + 1)];
                let t22 = t_win[(j1 + 1, j1 + 1)];
                let diff = t22 - t11;
                if diff.is_finite() && t11.is_finite() && t12.is_finite() && t22.is_finite() {
                    let (cq, sq, _) = givens_rotation(t12, diff);
                    let peak = t11.abs().max(t12.abs()).max(t22.abs());
                    let thresh =
                        (SWAP_STABILITY_FACTOR * f64::EPSILON * peak).max(f64::MIN_POSITIVE);
                    let err = (-sq).mul_add(cq.mul_add(t11, sq * t12), cq * (sq * t22));
                    if !err.is_finite() || err.abs() > thresh {
                        return false;
                    }
                    let q_loc = [
                        cq, sq, 0.0, 0.0, -sq, cq, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                    ];
                    if let Some(t_data) = t_win.try_as_col_major_slice_mut() {
                        t_data[j1 * nw + j1] = t22;
                        t_data[j1 * nw + j1 + 1] = 0.0;
                        t_data[(j1 + 1) * nw + j1] = t12;
                        t_data[(j1 + 1) * nw + j1 + 1] = t11;
                        for col in (j1 + 2)..nw {
                            let idx = col * nw + j1;
                            let (x, y) = (t_data[idx], t_data[idx + 1]);
                            t_data[idx] = cq.mul_add(x, sq * y);
                            t_data[idx + 1] = cq.mul_add(y, -sq * x);
                        }
                        if j1 > 0 {
                            right_apply_q_loc_col_major(
                                &mut t_data[j1 * nw..(j1 + 2) * nw],
                                nw,
                                j1,
                                &q_loc,
                                2,
                            );
                        }
                    } else {
                        t_win[(j1, j1)] = t22;
                        t_win[(j1 + 1, j1)] = 0.0;
                        t_win[(j1, j1 + 1)] = t12;
                        t_win[(j1 + 1, j1 + 1)] = t11;
                        for col in (j1 + 2)..nw {
                            let (x, y) = (t_win[(j1, col)], t_win[(j1 + 1, col)]);
                            t_win[(j1, col)] = cq.mul_add(x, sq * y);
                            t_win[(j1 + 1, col)] = cq.mul_add(y, -sq * x);
                        }
                        for row in 0..j1 {
                            let (x, y) = (t_win[(row, j1)], t_win[(row, j1 + 1)]);
                            t_win[(row, j1)] = cq.mul_add(x, sq * y);
                            t_win[(row, j1 + 1)] = cq.mul_add(y, -sq * x);
                        }
                    }
                    if let Some(v_data) = v_win.try_as_col_major_slice_mut() {
                        right_apply_q_loc_col_major(
                            &mut v_data[j1 * nw..(j1 + 2) * nw],
                            nw,
                            nw,
                            &q_loc,
                            2,
                        );
                    } else {
                        for row in 0..nw {
                            let (x, y) = (v_win[(row, j1)], v_win[(row, j1 + 1)]);
                            v_win[(row, j1)] = cq.mul_add(x, sq * y);
                            v_win[(row, j1 + 1)] = cq.mul_add(y, -sq * x);
                        }
                    }
                    return true;
                }
            }

            // Extract d x d local block `t_loc` (column-major stride 4).
            let mut t_loc = [0.0_f64; 16];
            let mut flat_for_norm = [0.0_f64; 16];
            let mut peak = 0.0_f64;
            for c in 0..d {
                for r in 0..d {
                    let val = t_win[(j1 + r, j1 + c)];
                    t_loc[c * 4 + r] = val;
                    flat_for_norm[c * d + r] = val;
                    peak = peak.max(val.abs());
                }
            }
            if !peak.is_finite() {
                return false;
            }
            let norm_t = if peak == 0.0 {
                0.0
            } else if (NORM_LO..=NORM_HI).contains(&peak) {
                let mut sq = 0.0_f64;
                for &v in &flat_for_norm[..d * d] {
                    sq = v.mul_add(v, sq);
                }
                sq.sqrt()
            } else {
                l2_norm(&flat_for_norm[..d * d])
            };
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

            // Reflector 0 on w_cols[0][0..d] using inline fast reflectors.
            let tau0 = match d {
                2 => {
                    let Ok((_, tau, v1)) = fast_reflector_2(w_cols[0][0], w_cols[0][1]) else {
                        return false;
                    };
                    w_cols[0][0] = 1.0;
                    w_cols[0][1] = v1;
                    tau
                }
                3 => {
                    let Ok((_, tau, v1, v2)) =
                        fast_reflector_3(w_cols[0][0], w_cols[0][1], w_cols[0][2])
                    else {
                        return false;
                    };
                    w_cols[0][0] = 1.0;
                    w_cols[0][1] = v1;
                    w_cols[0][2] = v2;
                    tau
                }
                _ => {
                    let Ok((_, tau, v1, v2, v3)) =
                        fast_reflector_4(w_cols[0][0], w_cols[0][1], w_cols[0][2], w_cols[0][3])
                    else {
                        return false;
                    };
                    w_cols[0][0] = 1.0;
                    w_cols[0][1] = v1;
                    w_cols[0][2] = v2;
                    w_cols[0][3] = v3;
                    tau
                }
            };
            if tau0 != 0.0 {
                // Q_loc = I_d - tau0 * v0 * v0^T directly.
                for c in 0..d {
                    let f = -tau0 * w_cols[0][c];
                    for r in 0..d {
                        q_loc[c * 4 + r] = f.mul_add(w_cols[0][r], q_loc[c * 4 + r]);
                    }
                }
                if n2 == 2 {
                    let mut dot = 0.0_f64;
                    for k in 0..d {
                        dot = w_cols[0][k].mul_add(w_cols[1][k], dot);
                    }
                    let nf = -tau0 * dot;
                    for k in 0..d {
                        w_cols[1][k] = nf.mul_add(w_cols[0][k], w_cols[1][k]);
                    }
                }
            }

            if n2 == 2 {
                let tau1 = if d == 3 {
                    let Ok((_, tau, v1)) = fast_reflector_2(w_cols[1][1], w_cols[1][2]) else {
                        return false;
                    };
                    w_cols[1][1] = 1.0;
                    w_cols[1][2] = v1;
                    tau
                } else {
                    let Ok((_, tau, v1, v2)) =
                        fast_reflector_3(w_cols[1][1], w_cols[1][2], w_cols[1][3])
                    else {
                        return false;
                    };
                    w_cols[1][1] = 1.0;
                    w_cols[1][2] = v1;
                    w_cols[1][3] = v2;
                    tau
                };
                if tau1 != 0.0 {
                    for r in 0..d {
                        let mut dot = 0.0_f64;
                        for k in 1..d {
                            dot = q_loc[k * 4 + r].mul_add(w_cols[1][k], dot);
                        }
                        let nf = -tau1 * dot;
                        for k in 1..d {
                            q_loc[k * 4 + r] = nf.mul_add(w_cols[1][k], q_loc[k * 4 + r]);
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
            if let Some(t_data) = t_win.try_as_col_major_slice_mut() {
                for c in 0..d {
                    for r in 0..d {
                        t_data[(j1 + c) * nw + (j1 + r)] = t_new[c * 4 + r];
                    }
                }
                for col in (j1 + d)..nw {
                    let col_off = col * nw + j1;
                    let mut old = [0.0_f64; 4];
                    old[..d].copy_from_slice(&t_data[col_off..col_off + d]);
                    for r in 0..d {
                        let mut acc = 0.0_f64;
                        for k in 0..d {
                            acc = q_loc[r * 4 + k].mul_add(old[k], acc);
                        }
                        t_data[col_off + r] = acc;
                    }
                }
                if j1 > 0 {
                    right_apply_q_loc_col_major(
                        &mut t_data[j1 * nw..(j1 + d) * nw],
                        nw,
                        j1,
                        &q_loc,
                        d,
                    );
                }
            } else {
                for c in 0..d {
                    for r in 0..d {
                        t_win[(j1 + r, j1 + c)] = t_new[c * 4 + r];
                    }
                }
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

            if let Some(v_data) = v_win.try_as_col_major_slice_mut() {
                right_apply_q_loc_col_major(&mut v_data[j1 * nw..(j1 + d) * nw], nw, nw, &q_loc, d);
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

            true
        },
    )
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
            if let Ok((r1, i1, r2, i2)) = fast_shift_2x2(a, b, c, d)
                && out + 1 < shifts_re.len()
            {
                shifts_re[out] = r1;
                shifts_im[out] = i1;
                shifts_re[out + 1] = r2;
                shifts_im[out + 1] = i2;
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
    copy_view_to_col_major_slice(h.as_ref().submatrix(kwtop, kwtop, nw, nw)?, t_slice);
    for c in 0..nw {
        v_slice[c * nw + c] = 1.0;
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
            let (work_p0, _) = hess_frame.reborrow().try_alloc::<f64>(nw)?;
            with_fma(
                #[inline(always)]
                || {
                    // Left-apply P_0 to t_win[0..k_bot, 0..nw] (unit-stride along columns).
                    let ntau0 = -tau0;
                    for col in 0..nw {
                        let col_slice = &mut t_slice[col * nw..col * nw + k_bot];
                        let mut dot = col_slice[0];
                        for r in 1..k_bot {
                            dot = spike_vec[r].mul_add(col_slice[r], dot);
                        }
                        let nf = ntau0 * dot;
                        col_slice[0] += nf;
                        for r in 1..k_bot {
                            col_slice[r] = nf.mul_add(spike_vec[r], col_slice[r]);
                        }
                    }
                    // Right-apply P_0 to t_win[0..k_bot, 0..k_bot] via unit-stride column AXPY + GER.
                    work_p0[..k_bot].copy_from_slice(&t_slice[..k_bot]);
                    for (c, &vc) in spike_vec.iter().enumerate().take(k_bot).skip(1) {
                        let col_slice = &t_slice[c * nw..c * nw + k_bot];
                        for (w, &x) in work_p0[..k_bot].iter_mut().zip(col_slice) {
                            *w = vc.mul_add(x, *w);
                        }
                    }
                    for (w, slot) in work_p0[..k_bot].iter_mut().zip(&mut t_slice[..k_bot]) {
                        *w *= ntau0;
                        *slot += *w;
                    }
                    for (c, &vc) in spike_vec.iter().enumerate().take(k_bot).skip(1) {
                        let col_slice = &mut t_slice[c * nw..c * nw + k_bot];
                        for (slot, &w) in col_slice.iter_mut().zip(&work_p0[..k_bot]) {
                            *slot = vc.mul_add(w, *slot);
                        }
                    }
                    // Right-apply P_0 to v_win[0..nw, 0..k_bot] via unit-stride column AXPY + GER.
                    work_p0[..nw].copy_from_slice(&v_slice[..nw]);
                    for (c, &vc) in spike_vec.iter().enumerate().take(k_bot).skip(1) {
                        let col_slice = &v_slice[c * nw..(c + 1) * nw];
                        for (w, &x) in work_p0[..nw].iter_mut().zip(col_slice) {
                            *w = vc.mul_add(x, *w);
                        }
                    }
                    for (w, slot) in work_p0[..nw].iter_mut().zip(&mut v_slice[..nw]) {
                        *w *= ntau0;
                        *slot += *w;
                    }
                    for (c, &vc) in spike_vec.iter().enumerate().take(k_bot).skip(1) {
                        let col_slice = &mut v_slice[c * nw..(c + 1) * nw];
                        for (slot, &w) in col_slice.iter_mut().zip(&work_p0[..nw]) {
                            *slot = vc.mul_add(w, *slot);
                        }
                    }
                },
            );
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
    copy_col_major_slice_to_view(
        t_slice,
        h.reborrow_mut().submatrix_mut(kwtop, kwtop, nw, nw)?,
    );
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
            let h_dst = h
                .reborrow_mut()
                .submatrix_mut(row_min, kwtop, top_rows, nw)?;
            gemm_right_in_place(h_dst, v_ref, tmp_buf, par, gemm_frame.reborrow())?;
        }

        // 2. Right off-diagonal block H[kwtop..hi, hi..col_max] <- V_win^T * H[...]
        let right_cols = col_max - hi;
        if right_cols > 0 {
            let h_dst = h.reborrow_mut().submatrix_mut(kwtop, hi, nw, right_cols)?;
            gemm_left_t_in_place(v_ref, h_dst, tmp_buf, par, gemm_frame.reborrow())?;
        }

        // 3. Orthogonal basis Z[0..n, kwtop..hi] <- Z[...] * V_win
        if let Some(z_mat) = z {
            let z_dst = z_mat.submatrix_mut(0, kwtop, n, nw)?;
            gemm_right_in_place(z_dst, v_ref, tmp_buf, par, gemm_frame)?;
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
    // Note: caller (`aggressive_early_deflation`) already allocated `spike_vec` of length `k_bot <= nw`
    // and budgeted `2 * nw` elements (`aed_hess_restore`) in `qr_multishift_workspace_bytes`;
    // check out a single `nw`-element `work` buffer here and store the reflector tail directly in
    // `t_slice[k * nw + (k + 2) .. k * nw + k_bot]` until applied, then zero it!
    let (work, _) = frame.reborrow().try_alloc::<f64>(nw)?;

    with_fma(
        #[inline(always)]
        || -> Result<()> {
            for k in 0..(k_bot - 2) {
                let len = k_bot - (k + 1);
                let (beta, tau) = {
                    let v_col = &mut t_slice[k * nw + (k + 1)..k * nw + k_bot];
                    crate::spectral::checked_reflector(householder_reflector(v_col))?
                };
                if tau != 0.0 {
                    let ntau = -tau;
                    // Split `t_slice` at column `k + 1` so `v_col` (`t_slice[k*nw+k+1 .. k*nw+k_bot]`)
                    // is borrowed immutably while columns `k + 1 .. nw` are updated in unit-stride!
                    let (left_t, right_t) = t_slice.split_at_mut((k + 1) * nw);
                    let v_tail = &left_t[k * nw + (k + 2)..k * nw + k_bot];

                    // 1. Left-apply (I - tau v v^T) to t_slice[k+1..k_bot, k+1..nw].
                    for col_chunk in right_t[..(nw - (k + 1)) * nw].chunks_exact_mut(nw) {
                        let col_data = &mut col_chunk[(k + 1)..k_bot];
                        let mut dot = col_data[0];
                        for (&vr, &cr) in v_tail.iter().zip(&col_data[1..]) {
                            dot = vr.mul_add(cr, dot);
                        }
                        let nf = ntau * dot;
                        col_data[0] += nf;
                        for (&vr, cr) in v_tail.iter().zip(&mut col_data[1..]) {
                            *cr = nf.mul_add(vr, *cr);
                        }
                    }

                    // 2. Right-apply (I - tau v v^T) to t_slice[0..k_bot, k+1..k_bot] (unit-stride!).
                    work[..k_bot].copy_from_slice(&right_t[..k_bot]);
                    for (c_off, &vc) in v_tail.iter().enumerate() {
                        let col_slice = &right_t[(c_off + 1) * nw..(c_off + 1) * nw + k_bot];
                        for (w, &x) in work[..k_bot].iter_mut().zip(col_slice) {
                            *w = vc.mul_add(x, *w);
                        }
                    }
                    for (w, slot) in work[..k_bot].iter_mut().zip(&mut right_t[..k_bot]) {
                        *w *= ntau;
                        *slot += *w;
                    }
                    for (c_off, &vc) in v_tail.iter().enumerate() {
                        let col_slice = &mut right_t[(c_off + 1) * nw..(c_off + 1) * nw + k_bot];
                        for (slot, &w) in col_slice.iter_mut().zip(&work[..k_bot]) {
                            *slot = vc.mul_add(w, *slot);
                        }
                    }

                    // 3. Right-apply (I - tau v v^T) to v_slice[0..nw, k+1..k_bot] (unit-stride!).
                    let v_right = &mut v_slice[(k + 1) * nw..k_bot * nw];
                    work[..nw].copy_from_slice(&v_right[..nw]);
                    for (c_off, &vc) in v_tail.iter().enumerate() {
                        let col_slice = &v_right[(c_off + 1) * nw..(c_off + 2) * nw];
                        for (w, &x) in work[..nw].iter_mut().zip(col_slice) {
                            *w = vc.mul_add(x, *w);
                        }
                    }
                    for (w, slot) in work[..nw].iter_mut().zip(&mut v_right[..nw]) {
                        *w *= ntau;
                        *slot += *w;
                    }
                    for (c_off, &vc) in v_tail.iter().enumerate() {
                        let col_slice = &mut v_right[(c_off + 1) * nw..(c_off + 2) * nw];
                        for (slot, &w) in col_slice.iter_mut().zip(&work[..nw]) {
                            *slot = vc.mul_add(w, *slot);
                        }
                    }
                    let _ = len;
                }
                t_slice[k * nw + k + 1] = beta;
                t_slice[k * nw + (k + 2)..k * nw + k_bot].fill(0.0);
            }
            Ok(())
        },
    )
}
