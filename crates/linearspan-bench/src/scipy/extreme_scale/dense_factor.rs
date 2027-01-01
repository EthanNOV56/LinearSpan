//! Dual-polarity extreme-scale (`<= 1e-154` and `>= 1e+154`) adversarial verification
//! covering all 98 dense factorization APIs (`Cholesky`, `EquilibratedCholesky`, `Lu`,
//! `EquilibratedLu`, `ColPivQr`, `UnpivotedQr`, `SmallQr`, `GivensQrState`, and dense
//! packed/QR free functions).

#![forbid(unsafe_code)]

use linearspan::{
    Cholesky, CholeskyJitterPolicy, Col, ColPivQr, ColPivQrBuffer, EquilibratedCholesky,
    EquilibratedLu, Error, GivensQrState, Lu, Mat, MatRef, Par, SmallQr, UnpivotedQr,
    UnpivotedQrBuffer, Workspace, blas, cholesky_packed_lower_in_place, frobenius_norm,
    givens_qr_merge_in_place, givens_qr_update_row_in_place, merge_triangular_qr,
    merge_triangular_qr_into, orthonormal_basis, packed_lower_len, scale_upper_col_pow2_in_place,
    trsv_packed_lower_in_place, trsv_packed_lower_t_in_place, update_triangular_qr_panel_in_place,
};

use crate::data::{
    gen_col, gen_dense, gen_invertible, gen_spd, ortho_err, rel_frob_diff_ls, rel_vec_diff,
};
use crate::oracles::{check_bitwise_eq_mat, check_bitwise_eq_slice};

const DENSE_TOL: f64 = 1e-11;

fn err_s(e: Error) -> String {
    e.to_string()
}

fn check_tol(label: &str, scale: f64, err: f64, tol: f64) -> Result<(), String> {
    if !err.is_finite() || err > tol {
        return Err(format!(
            "{label} at scale={scale:e}: err={err:.3e} > tol={tol:.3e}"
        ));
    }
    Ok(())
}

fn check_bitwise_sym(label: &str, scale: f64, m: MatRef<'_, f64>) -> Result<(), String> {
    for j in 0..m.ncols() {
        for i in (j + 1)..m.nrows() {
            if m[(i, j)].to_bits() != m[(j, i)].to_bits() {
                return Err(format!("{label} at scale={scale:e}: asym ({i}, {j})"));
            }
        }
    }
    Ok(())
}

fn check_strict_upper_zero(label: &str, scale: f64, m: MatRef<'_, f64>) -> Result<(), String> {
    for j in 1..m.ncols() {
        for i in 0..j.min(m.nrows()) {
            if m[(i, j)] != 0.0 {
                return Err(format!(
                    "{label} at scale={scale:e}: upper ({i}, {j}) = {:e}",
                    m[(i, j)]
                ));
            }
        }
    }
    Ok(())
}

fn check_strict_lower_zero(label: &str, scale: f64, m: MatRef<'_, f64>) -> Result<(), String> {
    for j in 0..m.ncols() {
        for i in (j + 1)..m.nrows() {
            if m[(i, j)] != 0.0 {
                return Err(format!(
                    "{label} at scale={scale:e}: lower ({i}, {j}) = {:e}",
                    m[(i, j)]
                ));
            }
        }
    }
    Ok(())
}

fn scale_mat(a: MatRef<'_, f64>, s: f64) -> Mat<f64> {
    Mat::from_fn(a.nrows(), a.ncols(), |i, j| a[(i, j)] * s)
}

fn scale_col(v: &[f64], s: f64) -> Col<f64> {
    Col::from_fn(v.len(), |i| v[i] * s)
}

fn rel_scalar(got: f64, want: f64) -> f64 {
    if !got.is_finite() || !want.is_finite() {
        return f64::INFINITY;
    }
    rel_vec_diff(&[got], &[want])
}

/// Verify all 12 `Cholesky` APIs at `1e-200` and `1e+200`.
fn check_cholesky_extreme() -> Result<(), String> {
    let (n, nrhs, m_rows) = (16_usize, 4_usize, 24_usize);
    let a0 = gen_spd(n, 8101);
    let x_true = gen_col(n, 8102);
    let xm_true = gen_dense(n, nrhs, 8103);
    let b0 = blas::gemv(a0.as_ref(), x_true.as_slice()).map_err(err_s)?;
    let bm0 = blas::gemm(a0.as_ref(), xm_true.as_ref(), Par::Seq).map_err(err_s)?;
    let rows0 = gen_dense(m_rows, n, 8104);

    let mut ws = Workspace::new();
    let chol_ref = Cholesky::factor_with_par(a0.as_ref(), Par::Seq).map_err(err_s)?;
    let yl_ref = chol_ref.solve_lower(b0.as_ref()).map_err(err_s)?;
    let ylm_ref = chol_ref.solve_lower_mat(bm0.as_ref()).map_err(err_s)?;
    let mut qf_ref = vec![0.0_f64; m_rows];
    chol_ref
        .row_quad_form_inv_into(rows0.as_ref(), &mut qf_ref, &mut ws)
        .map_err(err_s)?;

    for scale in [1e-200_f64, 1e200_f64] {
        let sqrt_s = scale.sqrt();
        let a_s = scale_mat(a0.as_ref(), scale);
        let b_s = scale_col(b0.as_slice(), scale);
        let bm_s = scale_mat(bm0.as_ref(), scale);
        let rows_s = scale_mat(rows0.as_ref(), scale);

        let chol = Cholesky::factor_with_par(a_s.as_ref(), Par::Seq).map_err(err_s)?;
        let chol_par = Cholesky::factor_with_par(a_s.as_ref(), Par::Threads(2)).map_err(err_s)?;
        if !check_bitwise_eq_mat(chol.lower_factor(), chol_par.lower_factor()) {
            return Err(format!("Cholesky Seq vs Threads(2) at scale={scale:e}"));
        }

        let mut a_ip = a_s.clone();
        Cholesky::factor_in_place(a_ip.as_mut(), Par::Seq, &mut ws).map_err(err_s)?;
        check_strict_upper_zero("Cholesky::factor_in_place", scale, a_ip.as_ref())?;
        let e_ip = rel_frob_diff_ls(a_ip.as_ref(), chol.lower_factor());
        check_tol("Cholesky::factor_in_place", scale, e_ip, 1e-13)?;

        let l_want = scale_mat(chol_ref.lower_factor(), sqrt_s);
        let e_fac = rel_frob_diff_ls(chol.lower_factor(), l_want.as_ref());
        check_tol("Cholesky::factor_with_par scale", scale, e_fac, DENSE_TOL)?;

        let mut x_into = Col::zeros(n);
        chol.solve_into(b_s.as_ref(), x_into.as_mut())
            .map_err(err_s)?;
        let mut x_wf = Col::zeros(n);
        Cholesky::solve_with_factor_into(a_ip.as_ref(), b_s.as_ref(), x_wf.as_mut())
            .map_err(err_s)?;
        let mut x_ref = Col::zeros(n);
        chol.solve_refined_into(a_s.as_ref(), b_s.as_ref(), x_ref.as_mut(), &mut ws)
            .map_err(err_s)?;
        let x_mat = chol.solve_mat(bm_s.as_ref()).map_err(err_s)?;
        let mut xm_into = Mat::zeros(n, nrhs);
        chol.solve_mat_into(bm_s.as_ref(), xm_into.as_mut(), Par::Seq, &mut ws)
            .map_err(err_s)?;

        let y_low = chol.solve_lower(b_s.as_ref()).map_err(err_s)?;
        let x_up = chol.solve_upper_t(y_low.as_ref()).map_err(err_s)?;
        let y_lm = chol.solve_lower_mat(bm_s.as_ref()).map_err(err_s)?;
        let x_um = chol.solve_upper_t_mat(y_lm.as_ref()).map_err(err_s)?;

        let mut qf_s = vec![0.0_f64; m_rows];
        chol.row_quad_form_inv_into(rows_s.as_ref(), &mut qf_s, &mut ws)
            .map_err(err_s)?;

        let yl_want = scale_col(yl_ref.as_slice(), sqrt_s);
        let ylm_want = scale_mat(ylm_ref.as_ref(), sqrt_s);
        let qf_want: Vec<f64> = qf_ref.iter().map(|&v| v * scale).collect();
        let xt = x_true.as_slice();
        let e_all = rel_vec_diff(x_into.as_slice(), xt)
            .max(rel_vec_diff(x_wf.as_slice(), xt))
            .max(rel_vec_diff(x_ref.as_slice(), xt))
            .max(rel_frob_diff_ls(x_mat.as_ref(), xm_true.as_ref()))
            .max(rel_frob_diff_ls(xm_into.as_ref(), xm_true.as_ref()))
            .max(rel_vec_diff(y_low.as_slice(), yl_want.as_slice()))
            .max(rel_vec_diff(x_up.as_slice(), xt))
            .max(rel_frob_diff_ls(y_lm.as_ref(), ylm_want.as_ref()))
            .max(rel_frob_diff_ls(x_um.as_ref(), xm_true.as_ref()))
            .max(rel_vec_diff(&qf_s, &qf_want));
        check_tol("Cholesky solves & quad_form", scale, e_all, DENSE_TOL)?;
    }
    Ok(())
}

/// Verify all 15 `EquilibratedCholesky` APIs at `1e-200` and `1e+200`.
fn check_equilibrated_cholesky_extreme() -> Result<(), String> {
    let (n, nrhs) = (16_usize, 4_usize);
    let a0 = gen_spd(n, 8201);
    let x_true = gen_col(n, 8202);
    let xm_true = gen_dense(n, nrhs, 8203);
    let b0 = blas::gemv(a0.as_ref(), x_true.as_slice()).map_err(err_s)?;
    let bm0 = blas::gemm(a0.as_ref(), xm_true.as_ref(), Par::Seq).map_err(err_s)?;

    let eq_ref =
        EquilibratedCholesky::factor_with_policy(a0.as_ref(), CholeskyJitterPolicy::Strict)
            .map_err(err_s)?;
    let inv_ref = eq_ref.inverse().map_err(err_s)?;
    let ld_ref = eq_ref.log_det();
    let yl_ref = eq_ref.solve_lower(b0.as_ref()).map_err(err_s)?;
    let ylm_ref = eq_ref.solve_lower_mat(bm0.as_ref()).map_err(err_s)?;
    let mut ws = Workspace::new();

    for scale in [1e-200_f64, 1e200_f64] {
        let sqrt_s = scale.sqrt();
        let a_s = scale_mat(a0.as_ref(), scale);
        let b_s = scale_col(b0.as_slice(), scale);
        let bm_s = scale_mat(bm0.as_ref(), scale);

        let eq_p =
            EquilibratedCholesky::factor_with_policy(a_s.as_ref(), CholeskyJitterPolicy::Strict)
                .map_err(err_s)?;
        let eq_pp = EquilibratedCholesky::factor_with_par_and_policy(
            a_s.as_ref(),
            Par::Seq,
            CholeskyJitterPolicy::Strict,
        )
        .map_err(err_s)?;

        let semi_s = Mat::from_fn(2, 2, |_, _| scale);
        let eq_jit = EquilibratedCholesky::factor_with_policy(
            semi_s.as_ref(),
            CholeskyJitterPolicy::default_adaptive(),
        )
        .map_err(err_s)?;
        if eq_jit.applied_jitter() <= 0.0 || !eq_jit.log_det().is_finite() {
            return Err(format!("EquilibratedCholesky jitter at scale={scale:e}"));
        }

        let inv_s = eq_p.inverse().map_err(err_s)?;
        check_bitwise_sym("EquilibratedCholesky::inverse", scale, inv_s.as_ref())?;
        let inv_un = scale_mat(inv_s.as_ref(), scale);
        let ld_s = eq_p.log_det();
        let ld_want = ld_ref + (n as f64) * scale.ln();

        let xm = eq_p.solve_mat(bm_s.as_ref()).map_err(err_s)?;
        let mut xm_in = Mat::zeros(n, nrhs);
        eq_pp
            .solve_mat_into(bm_s.as_ref(), xm_in.as_mut(), Par::Seq, &mut ws)
            .map_err(err_s)?;
        let mut x_ref = Col::zeros(n);
        eq_p.solve_refined_into(a_s.as_ref(), b_s.as_ref(), x_ref.as_mut(), &mut ws)
            .map_err(err_s)?;

        let yl = eq_p.solve_lower(b_s.as_ref()).map_err(err_s)?;
        let mut yl_in = Col::zeros(n);
        eq_pp
            .solve_lower_into(b_s.as_ref(), yl_in.as_mut())
            .map_err(err_s)?;
        let xu = eq_p.solve_upper_t(yl.as_ref()).map_err(err_s)?;
        let mut xu_in = Col::zeros(n);
        eq_pp
            .solve_upper_t_into(yl_in.as_ref(), xu_in.as_mut())
            .map_err(err_s)?;

        let ylm = eq_p.solve_lower_mat(bm_s.as_ref()).map_err(err_s)?;
        let mut ylm_in = Mat::zeros(n, nrhs);
        eq_pp
            .solve_lower_mat_into(bm_s.as_ref(), ylm_in.as_mut(), Par::Seq, &mut ws)
            .map_err(err_s)?;
        let xum = eq_p.solve_upper_t_mat(ylm.as_ref()).map_err(err_s)?;
        let mut xum_in = Mat::zeros(n, nrhs);
        eq_pp
            .solve_upper_t_mat_into(ylm_in.as_ref(), xum_in.as_mut(), Par::Seq, &mut ws)
            .map_err(err_s)?;

        let yl_want = scale_col(yl_ref.as_slice(), sqrt_s);
        let ylm_want = scale_mat(ylm_ref.as_ref(), sqrt_s);
        let xt = x_true.as_slice();
        let e_all = rel_frob_diff_ls(inv_un.as_ref(), inv_ref.as_ref())
            .max(rel_scalar(ld_s, ld_want))
            .max(rel_frob_diff_ls(xm.as_ref(), xm_true.as_ref()))
            .max(rel_frob_diff_ls(xm_in.as_ref(), xm_true.as_ref()))
            .max(rel_vec_diff(x_ref.as_slice(), xt))
            .max(rel_vec_diff(yl.as_slice(), yl_want.as_slice()))
            .max(rel_vec_diff(yl_in.as_slice(), yl.as_slice()))
            .max(rel_vec_diff(xu.as_slice(), xt))
            .max(rel_vec_diff(xu_in.as_slice(), xt))
            .max(rel_frob_diff_ls(ylm.as_ref(), ylm_want.as_ref()))
            .max(rel_frob_diff_ls(ylm_in.as_ref(), ylm.as_ref()))
            .max(rel_frob_diff_ls(xum.as_ref(), xm_true.as_ref()))
            .max(rel_frob_diff_ls(xum_in.as_ref(), xm_true.as_ref()));
        check_tol("EquilibratedCholesky all", scale, e_all, DENSE_TOL)?;
    }
    Ok(())
}

/// Verify all 9 `Lu` APIs at `1e-200` and `1e+200`.
fn check_lu_extreme() -> Result<(), String> {
    let (n, nrhs) = (16_usize, 4_usize);
    let g0 = gen_invertible(n, 8301);
    let a0 = Mat::from_fn(n, n, |i, j| g0[((i + 1) % n, j)]);
    let x_true = gen_col(n, 8302);
    let xm_true = gen_dense(n, nrhs, 8303);
    let b0 = blas::gemv(a0.as_ref(), x_true.as_slice()).map_err(err_s)?;
    let bm0 = blas::gemm(a0.as_ref(), xm_true.as_ref(), Par::Seq).map_err(err_s)?;

    let lu_ref = Lu::factor_with_par(a0.as_ref(), Par::Seq).map_err(err_s)?;
    let inv_ref = lu_ref.inverse().map_err(err_s)?;
    let mut ws = Workspace::new();

    for scale in [1e-200_f64, 1e200_f64] {
        let a_s = scale_mat(a0.as_ref(), scale);
        let b_s = scale_col(b0.as_slice(), scale);
        let bm_s = scale_mat(bm0.as_ref(), scale);

        let lu = Lu::factor_with_par(a_s.as_ref(), Par::Seq).map_err(err_s)?;
        let mut a_ip = a_s.clone();
        let mut perm = vec![0_usize; n];
        let parity =
            Lu::factor_in_place(a_ip.as_mut(), &mut perm, Par::Seq, &mut ws).map_err(err_s)?;
        if parity != lu.parity_sign() || perm != lu.row_permutation() {
            return Err(format!("Lu::factor_in_place perm at scale={scale:e}"));
        }
        let e_fac = rel_frob_diff_ls(a_ip.as_ref(), lu.factors());
        check_tol("Lu::factor_in_place parity", scale, e_fac, 1e-13)?;

        let mut x_in = Col::zeros(n);
        lu.solve_into(b_s.as_ref(), x_in.as_mut()).map_err(err_s)?;
        let mut x_wf = Col::zeros(n);
        Lu::solve_with_factor_into(a_ip.as_ref(), &perm, b_s.as_ref(), x_wf.as_mut())
            .map_err(err_s)?;
        let x_mat = lu.solve_mat(bm_s.as_ref()).map_err(err_s)?;
        let mut xm_in = Mat::zeros(n, nrhs);
        lu.solve_mat_into(bm_s.as_ref(), xm_in.as_mut(), Par::Seq, &mut ws)
            .map_err(err_s)?;
        let mut xm_wf = Mat::zeros(n, nrhs);
        Lu::solve_mat_with_factor_into(
            a_ip.as_ref(),
            &perm,
            bm_s.as_ref(),
            xm_wf.as_mut(),
            Par::Seq,
            &mut ws,
        )
        .map_err(err_s)?;
        let inv_s = lu.inverse().map_err(err_s)?;
        let inv_un = scale_mat(inv_s.as_ref(), scale);

        // `Lu::det`: exact on 1x1 `[-3.25 * scale]` and pivoted 2x2 at `sqrt(scale)`.
        let a1 = Mat::from_col_major_slice(&[-3.25 * scale], 1, 1).map_err(err_s)?;
        let lu1 = Lu::factor_with_par(a1.as_ref(), Par::Seq).map_err(err_s)?;
        let d1 = lu1.det();
        let sqrt_s = scale.sqrt();
        let a2 = Mat::from_row_major_slice(&[0.0, 2.0 * sqrt_s, 3.0 * sqrt_s, sqrt_s], 2, 2)
            .map_err(err_s)?;
        let lu2 = Lu::factor_with_par(a2.as_ref(), Par::Seq).map_err(err_s)?;
        let d2 = lu2.det();

        let xt = x_true.as_slice();
        let e_all = rel_vec_diff(x_in.as_slice(), xt)
            .max(rel_vec_diff(x_wf.as_slice(), xt))
            .max(rel_frob_diff_ls(x_mat.as_ref(), xm_true.as_ref()))
            .max(rel_frob_diff_ls(xm_in.as_ref(), xm_true.as_ref()))
            .max(rel_frob_diff_ls(xm_wf.as_ref(), xm_true.as_ref()))
            .max(rel_frob_diff_ls(inv_un.as_ref(), inv_ref.as_ref()))
            .max(rel_scalar(d1, -3.25 * scale))
            .max(rel_scalar(d2, -6.0 * scale));
        check_tol("Lu all", scale, e_all, DENSE_TOL)?;
    }
    Ok(())
}

/// Verify all 8 `EquilibratedLu` APIs at `1e-200` and `1e+200`, plus a 400-decade graded system.
fn check_equilibrated_lu_extreme() -> Result<(), String> {
    let (n, nrhs) = (16_usize, 4_usize);
    let g0 = gen_invertible(n, 8401);
    let a0 = Mat::from_fn(n, n, |i, j| g0[((i + 1) % n, j)]);
    let x_true = gen_col(n, 8402);
    let xm_true = gen_dense(n, nrhs, 8403);
    let b0 = blas::gemv(a0.as_ref(), x_true.as_slice()).map_err(err_s)?;
    let bm0 = blas::gemm(a0.as_ref(), xm_true.as_ref(), Par::Seq).map_err(err_s)?;

    let eqlu_ref = EquilibratedLu::factor(a0.as_ref()).map_err(err_s)?;
    let inv_ref = eqlu_ref.inverse().map_err(err_s)?;
    let (sgn_ref, ld_ref) = eqlu_ref.log_abs_det();
    let mut ws = Workspace::new();

    for scale in [1e-200_f64, 1e200_f64] {
        let a_s = scale_mat(a0.as_ref(), scale);
        let b_s = scale_col(b0.as_slice(), scale);
        let bm_s = scale_mat(bm0.as_ref(), scale);

        let eqlu = EquilibratedLu::factor(a_s.as_ref()).map_err(err_s)?;
        let eqlu_p = EquilibratedLu::factor_with_par(a_s.as_ref(), Par::Seq).map_err(err_s)?;

        let x = eqlu.solve(b_s.as_ref()).map_err(err_s)?;
        let mut x_in = Col::zeros(n);
        eqlu_p
            .solve_into(b_s.as_ref(), x_in.as_mut())
            .map_err(err_s)?;
        let xm = eqlu.solve_mat(bm_s.as_ref()).map_err(err_s)?;
        let mut xm_in = Mat::zeros(n, nrhs);
        eqlu_p
            .solve_mat_into(bm_s.as_ref(), xm_in.as_mut(), Par::Seq, &mut ws)
            .map_err(err_s)?;
        let inv_s = eqlu.inverse().map_err(err_s)?;
        let inv_un = scale_mat(inv_s.as_ref(), scale);
        let (sgn_s, ld_s) = eqlu.log_abs_det();

        if sgn_s != sgn_ref {
            return Err(format!("EquilibratedLu slogdet sign at scale={scale:e}"));
        }
        let ld_want = ld_ref + (n as f64) * scale.ln();
        let xt = x_true.as_slice();
        let e_all = rel_scalar(ld_s, ld_want)
            .max(rel_vec_diff(x.as_slice(), xt))
            .max(rel_vec_diff(x_in.as_slice(), xt))
            .max(rel_frob_diff_ls(xm.as_ref(), xm_true.as_ref()))
            .max(rel_frob_diff_ls(xm_in.as_ref(), xm_true.as_ref()))
            .max(rel_frob_diff_ls(inv_un.as_ref(), inv_ref.as_ref()));
        check_tol("EquilibratedLu all", scale, e_all, DENSE_TOL)?;
    }

    // 400-decade mixed-row graded 2x2: [[0, 2.5e-200], [4e200, 1.5]], det = -10.
    let a_mix = Mat::from_row_major_slice(&[0.0, 2.5e-200, 4.0e200, 1.5], 2, 2).map_err(err_s)?;
    let eqlu_mix = EquilibratedLu::factor(a_mix.as_ref()).map_err(err_s)?;
    let (sgn_m, ld_m) = eqlu_mix.log_abs_det();
    if sgn_m != -1.0 || (ld_m - 10.0_f64.ln()).abs() > 1e-12 {
        return Err(format!("EquilibratedLu 400-dec slogdet: ({sgn_m}, {ld_m})"));
    }
    let b_mix = Col::from_slice(&[5.0e-200, 4.0e200 + 3.0]);
    let x_mix = eqlu_mix.solve(b_mix.as_ref()).map_err(err_s)?;
    let e_mix = rel_vec_diff(x_mix.as_slice(), &[1.0, 2.0]);
    check_tol("EquilibratedLu 400-dec solve", 1.0, e_mix, 1e-12)?;
    Ok(())
}

/// Verify `ColPivQr` factor*, solve_ls*, hat_diag*, q_cols*, and apply_q* (19 APIs) at `1e±200`.
fn check_colpiv_qr_factor_and_solve_extreme() -> Result<(), String> {
    let (m, p, nrhs) = (24_usize, 8_usize, 8_usize);
    let x0 = gen_dense(m, p, 8501);
    let beta_true = gen_col(p, 8502);
    let bm_true = gen_dense(p, nrhs, 8503);
    let y0 = blas::gemv(x0.as_ref(), beta_true.as_slice()).map_err(err_s)?;
    let ym0 = blas::gemm(x0.as_ref(), bm_true.as_ref(), Par::Seq).map_err(err_s)?;

    let qr_ref = ColPivQr::factor_equilibrated_with_par(x0.as_ref(), Par::Seq).map_err(err_s)?;
    let hat_ref = qr_ref.hat_diag().map_err(err_s)?;
    let mut ws = Workspace::new();
    let mut cp_buf = ColPivQrBuffer::new();

    for scale in [1e-200_f64, 1e200_f64] {
        let x_s = scale_mat(x0.as_ref(), scale);
        let y_s = scale_col(y0.as_slice(), scale);
        let ym_s = scale_mat(ym0.as_ref(), scale);

        let qr_p = ColPivQr::factor_with_par(x_s.as_ref(), Par::Seq).map_err(err_s)?;
        let qr_t = ColPivQr::factor_with_tol(x_s.as_ref(), 1e-12).map_err(err_s)?;
        let qr_tp =
            ColPivQr::factor_with_tol_and_par(x_s.as_ref(), 1e-12, Par::Seq).map_err(err_s)?;
        let qr_ep =
            ColPivQr::factor_equilibrated_with_par(x_s.as_ref(), Par::Seq).map_err(err_s)?;
        let qr_et = ColPivQr::factor_equilibrated_with_tol(x_s.as_ref(), 1e-12).map_err(err_s)?;
        let qr_etp = ColPivQr::factor_equilibrated_with_tol_and_par(x_s.as_ref(), 1e-12, Par::Seq)
            .map_err(err_s)?;

        let mut b_in1 = Col::zeros(p);
        let qr_in: &ColPivQr =
            ColPivQr::factor_into(x_s.as_ref(), None, Par::Seq, &mut cp_buf, &mut ws)
                .map_err(err_s)?;
        qr_in
            .solve_ls_into(y_s.as_ref(), b_in1.as_mut(), &mut ws)
            .map_err(err_s)?;

        let mut b_in2 = Col::zeros(p);
        let qr_ein: &ColPivQr =
            ColPivQr::factor_equilibrated_into(x_s.as_ref(), None, Par::Seq, &mut cp_buf, &mut ws)
                .map_err(err_s)?;
        qr_ein
            .solve_ls_into(y_s.as_ref(), b_in2.as_mut(), &mut ws)
            .map_err(err_s)?;

        let bm_alloc = qr_t.solve_ls_mat(ym_s.as_ref()).map_err(err_s)?;
        let mut bm_into = Mat::zeros(p, nrhs);
        qr_tp
            .solve_ls_mat_into(ym_s.as_ref(), bm_into.as_mut(), Par::Seq, &mut ws)
            .map_err(err_s)?;
        let bm_eq = qr_et.solve_ls_mat(ym_s.as_ref()).map_err(err_s)?;

        let hat = qr_ep.hat_diag().map_err(err_s)?;
        let mut hat_in = vec![0.0_f64; m];
        qr_etp
            .hat_diag_into(&mut hat_in, Par::Seq, &mut ws)
            .map_err(err_s)?;

        let q_thin = qr_p.q_cols(0..p).map_err(err_s)?;
        let mut q_thin_in = Mat::zeros(m, p);
        qr_p.q_cols_into(0..p, q_thin_in.as_mut(), &mut ws)
            .map_err(err_s)?;
        let qy = qr_p.apply_q_left(ym_s.as_ref()).map_err(err_s)?;
        let mut qy_in = Mat::zeros(m, nrhs);
        qr_p.apply_q_left_into(ym_s.as_ref(), qy_in.as_mut(), &mut ws)
            .map_err(err_s)?;
        let qty = qr_p.apply_q_transpose_left(qy.as_ref()).map_err(err_s)?;
        let mut qty_in = Mat::zeros(m, nrhs);
        qr_p.apply_q_transpose_left_into(qy_in.as_ref(), qty_in.as_mut(), &mut ws)
            .map_err(err_s)?;

        let x_perm = Mat::from_fn(m, p, |i, j| x_s[(i, qr_p.pivot_order()[j])]);
        let recon = blas::gemm(q_thin.as_ref(), qr_p.r_factor(), Par::Seq).map_err(err_s)?;

        let bt = beta_true.as_slice();
        let e_all = rel_vec_diff(b_in1.as_slice(), bt)
            .max(rel_vec_diff(b_in2.as_slice(), bt))
            .max(rel_frob_diff_ls(bm_alloc.as_ref(), bm_true.as_ref()))
            .max(rel_frob_diff_ls(bm_eq.as_ref(), bm_true.as_ref()))
            .max(rel_frob_diff_ls(bm_into.as_ref(), bm_true.as_ref()))
            .max(rel_vec_diff(&hat, &hat_ref))
            .max(rel_vec_diff(&hat_in, &hat))
            .max(ortho_err(q_thin.as_ref())?)
            .max(rel_frob_diff_ls(q_thin_in.as_ref(), q_thin.as_ref()))
            .max(rel_frob_diff_ls(recon.as_ref(), x_perm.as_ref()))
            .max(rel_frob_diff_ls(qy_in.as_ref(), qy.as_ref()))
            .max(rel_frob_diff_ls(qty.as_ref(), ym_s.as_ref()))
            .max(rel_frob_diff_ls(qty_in.as_ref(), ym_s.as_ref()));
        check_tol("ColPivQr factor/solve/q", scale, e_all, DENSE_TOL)?;
    }
    Ok(())
}

/// Verify `ColPivQr` inference APIs (`r_inv_transpose`, `solve_x_xtx_inv_contrast*`,
/// `solve_xtx_inv_bilinear*`, `xtx_pinv*`, 8 APIs) across dual-polarity extreme scales.
fn check_colpiv_qr_inference_extreme() -> Result<(), String> {
    let (m, p, nc) = (24_usize, 8_usize, 4_usize);
    let x0 = gen_dense(m, p, 8551);
    let left0 = gen_col(p, 8552);
    let right0 = gen_col(p, 8553);
    let contrasts0 = gen_dense(p, nc, 8554);

    let qr_ref = ColPivQr::factor_equilibrated_with_par(x0.as_ref(), Par::Seq).map_err(err_s)?;
    let xtx_inv_ref = qr_ref.xtx_pinv().map_err(err_s)?;
    let bil_ref = qr_ref
        .solve_xtx_inv_bilinear(left0.as_slice(), right0.as_slice())
        .map_err(err_s)?;
    let con1_ref = qr_ref
        .solve_x_xtx_inv_contrast(left0.as_slice())
        .map_err(err_s)?;
    let mut conm_ref = Mat::zeros(m, nc);
    qr_ref
        .solve_x_xtx_inv_contrasts(contrasts0.as_ref(), conm_ref.as_mut())
        .map_err(err_s)?;
    let mut ws = Workspace::new();

    for scale in [1e-200_f64, 1e200_f64] {
        let x_s = scale_mat(x0.as_ref(), scale);
        let left_s = scale_col(left0.as_slice(), scale);
        let right_s = scale_col(right0.as_slice(), scale);
        let contrasts_s = scale_mat(contrasts0.as_ref(), scale);

        let qr = ColPivQr::factor_equilibrated_with_par(x_s.as_ref(), Par::Seq).map_err(err_s)?;
        let r_inv_t = qr.r_inv_transpose().map_err(err_s)?;
        let r_inv_un = scale_mat(r_inv_t.as_ref(), scale);
        let mtm = blas::gemm(r_inv_un.as_ref().transpose(), r_inv_un.as_ref(), Par::Seq)
            .map_err(err_s)?;

        let bil1 = qr
            .solve_xtx_inv_bilinear(left_s.as_slice(), right_s.as_slice())
            .map_err(err_s)?;
        let bil2 = qr
            .solve_xtx_inv_bilinear_with_ws(left_s.as_slice(), right_s.as_slice(), &mut ws)
            .map_err(err_s)?;

        let con1 = qr
            .solve_x_xtx_inv_contrast(left_s.as_slice())
            .map_err(err_s)?;
        let mut con_m1 = Mat::zeros(m, nc);
        qr.solve_x_xtx_inv_contrasts(contrasts_s.as_ref(), con_m1.as_mut())
            .map_err(err_s)?;
        let mut con_m2 = Mat::zeros(m, nc);
        qr.solve_x_xtx_inv_contrasts_with_ws(
            contrasts_s.as_ref(),
            con_m2.as_mut(),
            Par::Seq,
            &mut ws,
        )
        .map_err(err_s)?;

        let e_inf = rel_frob_diff_ls(mtm.as_ref(), xtx_inv_ref.as_ref())
            .max(rel_scalar(bil1, bil_ref))
            .max(rel_scalar(bil2, bil_ref))
            .max(rel_vec_diff(&con1, &con1_ref))
            .max(rel_frob_diff_ls(con_m1.as_ref(), conm_ref.as_ref()))
            .max(rel_frob_diff_ls(con_m2.as_ref(), conm_ref.as_ref()));
        check_tol("ColPivQr inference", scale, e_inf, DENSE_TOL)?;

        // `(scale * X)^T (scale * X) ~ 1e±400` is unrepresentable in f64: must fail closed.
        let mut pinv_fail = Mat::zeros(p, p);
        if !matches!(qr.xtx_pinv(), Err(Error::NumericalInstability { .. }))
            || !matches!(
                qr.xtx_pinv_into(pinv_fail.as_mut(), Par::Seq, &mut ws),
                Err(Error::NumericalInstability { .. })
            )
            || !matches!(
                qr.solve_xtx_inv_bilinear(left0.as_slice(), right0.as_slice()),
                Err(Error::NumericalInstability { .. })
            )
        {
            return Err(format!(
                "ColPivQr unrepresentable 1e±400 inverse did not fail closed at scale={scale:e}"
            ));
        }
    }

    // Representable squared boundary `1e-154` and `1e+154` for `xtx_pinv` & `xtx_pinv_into`:
    // X0^T X0 = [[1.0, 0.25], [0.25, 1.0625]], exact inverse = [[1.0625, -0.25], [-0.25, 1.0]].
    let inv_s2 = core::f64::consts::FRAC_1_SQRT_2;
    let x_pinv0 = Mat::from_row_major_slice(
        &[
            inv_s2,
            0.25 * inv_s2,
            0.0,
            inv_s2,
            inv_s2,
            0.25 * inv_s2,
            0.0,
            inv_s2,
        ],
        4,
        2,
    )
    .map_err(err_s)?;
    let pinv_exact =
        Mat::from_row_major_slice(&[1.0625, -0.25, -0.25, 1.0], 2, 2).map_err(err_s)?;

    for scale in [1e-154_f64, 1e154_f64] {
        let x_s = scale_mat(x_pinv0.as_ref(), scale);
        let qr = ColPivQr::factor_equilibrated_with_par(x_s.as_ref(), Par::Seq).map_err(err_s)?;
        let pinv = qr.xtx_pinv().map_err(err_s)?;
        let mut pinv_in = Mat::zeros(2, 2);
        qr.xtx_pinv_into(pinv_in.as_mut(), Par::Seq, &mut ws)
            .map_err(err_s)?;

        check_bitwise_sym("ColPivQr::xtx_pinv", scale, pinv.as_ref())?;
        check_bitwise_sym("ColPivQr::xtx_pinv_into", scale, pinv_in.as_ref())?;
        if !check_bitwise_eq_mat(pinv.as_ref(), pinv_in.as_ref()) {
            return Err(format!("ColPivQr::xtx_pinv parity at scale={scale:e}"));
        }
        let pinv_un = Mat::from_fn(2, 2, |i, j| (pinv[(i, j)] * scale) * scale);
        let e_p = rel_frob_diff_ls(pinv_un.as_ref(), pinv_exact.as_ref());
        check_tol("ColPivQr::xtx_pinv", scale, e_p, DENSE_TOL)?;
    }

    // Mixed-column `xtx_pinv`: col 0 at `1e-154`, col 1 at `1e+154`.
    let col_scales = [1e-154_f64, 1e154_f64];
    let x_mix = Mat::from_fn(4, 2, |i, j| x_pinv0[(i, j)] * col_scales[j]);
    let qr_mix = ColPivQr::factor_equilibrated_with_par(x_mix.as_ref(), Par::Seq).map_err(err_s)?;
    let pinv_mix = qr_mix.xtx_pinv().map_err(err_s)?;
    check_bitwise_sym("ColPivQr::xtx_pinv mixed", 1.0, pinv_mix.as_ref())?;
    let pinv_mix_un = Mat::from_fn(2, 2, |i, j| {
        (pinv_mix[(i, j)] * col_scales[i]) * col_scales[j]
    });
    let e_mix = rel_frob_diff_ls(pinv_mix_un.as_ref(), pinv_exact.as_ref());
    check_tol("ColPivQr::xtx_pinv mixed", 1.0, e_mix, DENSE_TOL)?;
    Ok(())
}

/// Verify all 5 `UnpivotedQr` APIs at `1e-200` and `1e+200`.
fn check_unpivoted_qr_extreme() -> Result<(), String> {
    let (m, n, nrhs) = (24_usize, 10_usize, 4_usize);
    let a0 = gen_dense(m, n, 8601);
    let rhs0 = gen_dense(m, nrhs, 8602);
    let uq_ref = UnpivotedQr::factor_with_par(a0.as_ref(), Par::Seq).map_err(err_s)?;
    let mut uq_buf = UnpivotedQrBuffer::new();
    let mut ws = Workspace::new();

    for scale in [1e-200_f64, 1e200_f64] {
        let a_s = scale_mat(a0.as_ref(), scale);
        let rhs_s = scale_mat(rhs0.as_ref(), scale);

        let uq = UnpivotedQr::factor_with_par(a_s.as_ref(), Par::Seq).map_err(err_s)?;
        let uq_in: &UnpivotedQr =
            UnpivotedQr::factor_into(a_s.as_ref(), Par::Seq, &mut uq_buf, &mut ws)
                .map_err(err_s)?;

        let diag_want: Vec<f64> = uq_ref.r_diag_abs().iter().map(|&d| d * scale).collect();
        let mut q_thin = Mat::zeros(m, n);
        uq.q_cols_into(0..n, q_thin.as_mut(), &mut ws)
            .map_err(err_s)?;
        let mut q_null = Mat::zeros(m, m - n);
        uq_in
            .q_cols_into(n..m, q_null.as_mut(), &mut ws)
            .map_err(err_s)?;

        let recon = blas::gemm(q_thin.as_ref(), uq.r_factor(), Par::Seq).map_err(err_s)?;
        let null_proj =
            blas::gemm(q_null.as_ref().transpose(), a0.as_ref(), Par::Seq).map_err(err_s)?;
        let null_err = frobenius_norm(null_proj.as_ref()).map_err(err_s)?
            / frobenius_norm(a0.as_ref()).map_err(err_s)?;

        let mut work_rhs = rhs_s.clone();
        uq.apply_q_left_in_place(work_rhs.as_mut(), &mut ws)
            .map_err(err_s)?;
        let norm_after = frobenius_norm(work_rhs.as_ref()).map_err(err_s)?;
        let norm_before = frobenius_norm(rhs_s.as_ref()).map_err(err_s)?;
        uq_in
            .apply_q_transpose_left_in_place(work_rhs.as_mut(), &mut ws)
            .map_err(err_s)?;

        let e_all = rel_frob_diff_ls(uq_in.r_factor(), uq.r_factor())
            .max(rel_vec_diff(uq.r_diag_abs(), &diag_want))
            .max(ortho_err(q_thin.as_ref())?)
            .max(ortho_err(q_null.as_ref())?)
            .max(null_err)
            .max(rel_frob_diff_ls(recon.as_ref(), a_s.as_ref()))
            .max(rel_scalar(norm_after, norm_before))
            .max(rel_frob_diff_ls(work_rhs.as_ref(), rhs_s.as_ref()));
        check_tol("UnpivotedQr all", scale, e_all, DENSE_TOL)?;
    }
    Ok(())
}

/// Verify all 6 `SmallQr` APIs at `1e-200` and `1e+200`, plus mixed-column equilibration.
fn check_small_qr_extreme() -> Result<(), String> {
    let (m, p, nrhs) = (24_usize, 8_usize, 4_usize);
    let a0 = gen_dense(m, p, 8701);
    let x_true = gen_col(p, 8702);
    let xm_true = gen_dense(p, nrhs, 8703);
    let b0 = blas::gemv(a0.as_ref(), x_true.as_slice()).map_err(err_s)?;
    let bm0 = blas::gemm(a0.as_ref(), xm_true.as_ref(), Par::Seq).map_err(err_s)?;

    let frame_bytes = SmallQr::solve_ls_workspace_bytes(m, p).map_err(err_s)?;
    let mut ws = Workspace::with_capacity_bytes(frame_bytes).map_err(err_s)?;

    for scale in [1e-200_f64, 1e200_f64] {
        let a_s = scale_mat(a0.as_ref(), scale);
        let b_s = scale_col(b0.as_slice(), scale);
        let bm_s = scale_mat(bm0.as_ref(), scale);

        let sqr = SmallQr::factor(a_s.as_ref(), SmallQr::DEFAULT_RANK_TOL).map_err(err_s)?;
        let x1 = sqr.solve_ls(b_s.as_ref()).map_err(err_s)?;
        let mut x2 = Col::zeros(p);
        sqr.solve_ls_into_from_factor(b_s.as_ref(), x2.as_mut(), &mut ws)
            .map_err(err_s)?;
        let mut x3 = Col::zeros(p);
        SmallQr::solve_ls_into(
            a_s.as_ref(),
            b_s.as_ref(),
            SmallQr::DEFAULT_RANK_TOL,
            x3.as_mut(),
            &mut ws,
        )
        .map_err(err_s)?;
        let mut x4 = Col::zeros(p);
        {
            let frame = ws.try_scope(frame_bytes).map_err(err_s)?;
            SmallQr::solve_ls_into_with_frame(
                a_s.as_ref(),
                b_s.as_ref(),
                SmallQr::DEFAULT_RANK_TOL,
                x4.as_mut(),
                frame,
            )
            .map_err(err_s)?;
        }
        let mut xm = Mat::zeros(p, nrhs);
        SmallQr::solve_ls_mat_into(
            a_s.as_ref(),
            bm_s.as_ref(),
            SmallQr::DEFAULT_RANK_TOL,
            xm.as_mut(),
            &mut ws,
        )
        .map_err(err_s)?;

        if !check_bitwise_eq_slice(x1.as_slice(), x2.as_slice())
            || !check_bitwise_eq_slice(x3.as_slice(), x4.as_slice())
        {
            return Err(format!("SmallQr bitwise parity failed at scale={scale:e}"));
        }
        let xt = x_true.as_slice();
        let e_all = rel_vec_diff(x1.as_slice(), xt)
            .max(rel_vec_diff(x3.as_slice(), xt))
            .max(rel_frob_diff_ls(xm.as_ref(), xm_true.as_ref()));
        check_tol("SmallQr all", scale, e_all, DENSE_TOL)?;
    }

    // Mixed-column design spanning `1e-200`, `1.0`, `1e+200` simultaneously.
    let col_sc = [1e-200_f64, 1.0, 1e200];
    let x_mix0 = gen_dense(12, 3, 8710);
    let a_mix = Mat::from_fn(12, 3, |i, j| x_mix0[(i, j)] * col_sc[j]);
    let beta_mix = [1.5e200_f64, -2.25, 0.75e-200];
    let b_mix = Col::from_fn(12, |i| {
        x_mix0[(i, 0)] * 1.5 + x_mix0[(i, 1)] * (-2.25) + x_mix0[(i, 2)] * 0.75
    });
    let sqr_mix = SmallQr::factor(a_mix.as_ref(), SmallQr::DEFAULT_RANK_TOL).map_err(err_s)?;
    let sol_mix = sqr_mix.solve_ls(b_mix.as_ref()).map_err(err_s)?;
    for (j, (&scale_j, &want)) in col_sc.iter().zip(&beta_mix).enumerate() {
        let e_j = rel_scalar(sol_mix[j], want);
        check_tol("SmallQr mixed-column", scale_j, e_j, DENSE_TOL)?;
    }
    Ok(())
}

/// Verify all 6 `GivensQrState` APIs at `1e-200` and `1e+200`.
fn check_givens_qr_state_extreme() -> Result<(), String> {
    let (m, p) = (24_usize, 8_usize);
    let x0 = gen_dense(m, p, 8801);
    let beta_true = gen_col(p, 8802);
    let y0 = blas::gemv(x0.as_ref(), beta_true.as_slice()).map_err(err_s)?;

    for scale in [1e-200_f64, 1e200_f64] {
        let mut gs1 = GivensQrState::new(p).map_err(err_s)?;
        let mut gs2 = GivensQrState::new(p).map_err(err_s)?;
        let mut row_buf = vec![0.0_f64; p];

        for i in 0..m / 2 {
            for (j, slot) in row_buf.iter_mut().enumerate() {
                *slot = x0[(i, j)] * scale;
            }
            gs1.push_row(&row_buf, y0[i] * scale).map_err(err_s)?;
        }
        for i in m / 2..m {
            for (j, slot) in row_buf.iter_mut().enumerate() {
                *slot = x0[(i, j)] * scale;
            }
            let w = 0.25 + 0.5 * ((i % 4) as f64);
            gs2.push_weighted_row(&row_buf, y0[i] * scale, w)
                .map_err(err_s)?;
        }

        let gs_merged: GivensQrState = gs1.merge(&gs2).map_err(err_s)?;
        gs1.merge_in_place(&gs2).map_err(err_s)?;

        let beta1 = gs_merged.solve_ls(1e-12).map_err(err_s)?;
        let mut beta2 = Col::zeros(p);
        gs1.solve_ls_into(1e-12, beta2.as_mut()).map_err(err_s)?;

        let e_b = rel_vec_diff(beta1.as_slice(), beta_true.as_slice());
        check_tol("GivensQrState solve_ls", scale, e_b, DENSE_TOL)?;
        if !check_bitwise_eq_slice(beta1.as_slice(), beta2.as_slice())
            || gs_merged.n_obs() != m
            || gs1.n_obs() != m
        {
            return Err(format!("GivensQrState parity/n_obs at scale={scale:e}"));
        }
        let resid = gs_merged.residual_norm();
        if !resid.is_finite() || resid > 1e-10 * scale {
            return Err(format!(
                "GivensQrState residual_norm at scale={scale:e}: {resid:e}"
            ));
        }
    }
    Ok(())
}

/// Verify the 3 packed lower Cholesky free functions at `1e-200` and `1e+200`.
fn check_packed_cholesky_free_extreme() -> Result<(), String> {
    let n = 18_usize; // Exercises both 4x4 super-panel blocked loop (16) and scalar tail (2).
    let a0 = gen_spd(n, 8901);
    let x_true = gen_col(n, 8902);
    let b0 = blas::gemv(a0.as_ref(), x_true.as_slice()).map_err(err_s)?;
    let plen = packed_lower_len(n).map_err(err_s)?;

    let mut packed_ref = Vec::with_capacity(plen);
    for i in 0..n {
        for j in 0..=i {
            packed_ref.push(a0[(i, j)]);
        }
    }
    cholesky_packed_lower_in_place(n, &mut packed_ref).map_err(err_s)?;
    let mut y_ref = b0.as_slice().to_vec();
    trsv_packed_lower_in_place(n, &packed_ref, &mut y_ref).map_err(err_s)?;

    for scale in [1e-200_f64, 1e200_f64] {
        let sqrt_s = scale.sqrt();
        let mut packed = Vec::with_capacity(plen);
        for i in 0..n {
            for j in 0..=i {
                packed.push(a0[(i, j)] * scale);
            }
        }
        cholesky_packed_lower_in_place(n, &mut packed).map_err(err_s)?;
        let packed_want: Vec<f64> = packed_ref.iter().map(|&v| v * sqrt_s).collect();

        let mut work: Vec<f64> = b0.as_slice().iter().map(|&v| v * scale).collect();
        trsv_packed_lower_in_place(n, &packed, &mut work).map_err(err_s)?;
        let y_want: Vec<f64> = y_ref.iter().map(|&v| v * sqrt_s).collect();
        let e_low = rel_vec_diff(&work, &y_want);

        trsv_packed_lower_t_in_place(n, &packed, &mut work).map_err(err_s)?;
        let e_all = rel_vec_diff(&packed, &packed_want)
            .max(e_low)
            .max(rel_vec_diff(&work, x_true.as_slice()));
        check_tol("packed Cholesky all", scale, e_all, DENSE_TOL)?;
    }
    Ok(())
}

/// Verify the 7 QR/Givens/tpqrt/orthonormal_basis free functions at `1e-200` and `1e+200`.
fn check_qr_free_fns_extreme() -> Result<(), String> {
    let (m, p) = (24_usize, 8_usize);
    let x0 = gen_dense(m, p, 8951);
    let xtx0 = blas::gemm(x0.as_ref().transpose(), x0.as_ref(), Par::Seq).map_err(err_s)?;

    let mut x_rd0 = x0.clone();
    for i in 0..m {
        x_rd0[(i, p - 2)] = 2.0 * x0[(i, 0)] - x0[(i, 1)];
        x_rd0[(i, p - 1)] = 0.0;
    }

    let mut ws = Workspace::new();
    for scale in [1e-200_f64, 1e200_f64] {
        let inv_scale = 1.0 / scale;
        let x_s = scale_mat(x0.as_ref(), scale);
        let x_h1 = x_s.as_ref().subrows(0, m / 2).map_err(err_s)?;
        let x_h2 = x_s.as_ref().subrows(m / 2, m - m / 2).map_err(err_s)?;

        // 1. Blocked *tpqrt merge & panel update.
        let r1 = UnpivotedQr::factor_with_par(x_h1, Par::Seq)
            .map_err(err_s)?
            .r_factor()
            .to_owned_mat();
        let r2 = UnpivotedQr::factor_with_par(x_h2, Par::Seq)
            .map_err(err_s)?
            .r_factor()
            .to_owned_mat();
        let r_m1 = merge_triangular_qr(r1.as_ref(), r2.as_ref()).map_err(err_s)?;
        let mut r_m2 = Mat::zeros(p, p);
        merge_triangular_qr_into(r1.as_ref(), r2.as_ref(), r_m2.as_mut(), &mut ws)
            .map_err(err_s)?;
        let mut r_upd = r1.clone();
        update_triangular_qr_panel_in_place(r_upd.as_mut(), x_h2, &mut ws).map_err(err_s)?;

        if !check_bitwise_eq_mat(r_m1.as_ref(), r_m2.as_ref()) {
            return Err(format!("merge_triangular_qr parity at scale={scale:e}"));
        }
        check_strict_lower_zero("merge_triangular_qr tri", scale, r_m1.as_ref())?;
        check_strict_lower_zero("update_triangular_qr_panel", scale, r_upd.as_ref())?;

        let r_m_un = scale_mat(r_m1.as_ref(), inv_scale);
        let r_u_un = scale_mat(r_upd.as_ref(), inv_scale);
        let g_m =
            blas::gemm(r_m_un.as_ref().transpose(), r_m_un.as_ref(), Par::Seq).map_err(err_s)?;
        let g_u =
            blas::gemm(r_u_un.as_ref().transpose(), r_u_un.as_ref(), Par::Seq).map_err(err_s)?;

        // 2. Givens row updates, merge, and exact power-of-two upper-column scaling.
        let mut g_r1 = Mat::zeros(p, p);
        let mut g_r2 = Mat::zeros(p, p);
        let mut row_buf = vec![0.0_f64; p];
        let mut g_scratch = vec![0.0_f64; p];
        for i in 0..m / 2 {
            for (j, slot) in row_buf.iter_mut().enumerate() {
                *slot = x_s[(i, j)];
            }
            givens_qr_update_row_in_place(g_r1.as_mut(), &row_buf, &mut g_scratch)
                .map_err(err_s)?;
        }
        for i in m / 2..m {
            for (j, slot) in row_buf.iter_mut().enumerate() {
                *slot = x_s[(i, j)];
            }
            givens_qr_update_row_in_place(g_r2.as_mut(), &row_buf, &mut g_scratch)
                .map_err(err_s)?;
        }
        givens_qr_merge_in_place(g_r1.as_mut(), g_r2.as_ref(), &mut g_scratch).map_err(err_s)?;
        check_strict_lower_zero("givens_qr_merge_in_place", scale, g_r1.as_ref())?;
        let g_r_un = scale_mat(g_r1.as_ref(), inv_scale);
        let g_giv =
            blas::gemm(g_r_un.as_ref().transpose(), g_r_un.as_ref(), Par::Seq).map_err(err_s)?;

        let mut g_scaled = g_r1.clone();
        scale_upper_col_pow2_in_place(g_scaled.as_mut(), 3, 10).map_err(err_s)?;
        for i in 0..=3 {
            if g_scaled[(i, 3)].to_bits() != (g_r1[(i, 3)] * 1024.0).to_bits() {
                return Err(format!(
                    "scale_upper_col_pow2_in_place +10 at scale={scale:e} row={i}"
                ));
            }
        }
        scale_upper_col_pow2_in_place(g_scaled.as_mut(), 3, -10).map_err(err_s)?;
        let bad_delta = if scale > 1.0 { 400_i32 } else { -400_i32 };
        if !check_bitwise_eq_mat(g_scaled.as_ref(), g_r1.as_ref())
            || !matches!(
                scale_upper_col_pow2_in_place(g_scaled.as_mut(), 3, bad_delta),
                Err(Error::NumericalInstability { .. })
            )
            || !check_bitwise_eq_mat(g_scaled.as_ref(), g_r1.as_ref())
        {
            return Err(format!(
                "scale_upper_col_pow2_in_place check failed at scale={scale:e}"
            ));
        }

        // 3. `orthonormal_basis` on full-rank and rank-deficient extreme-scale designs.
        let q_full = orthonormal_basis(x_s.as_ref(), 1e-12).map_err(err_s)?;
        let x_rd_s = scale_mat(x_rd0.as_ref(), scale);
        let q_rd = orthonormal_basis(x_rd_s.as_ref(), 1e-12).map_err(err_s)?;
        if q_full.shape() != (m, p) || q_rd.shape() != (m, p - 2) {
            return Err(format!("orthonormal_basis shape at scale={scale:e}"));
        }
        let qtx = blas::gemm(q_full.as_ref().transpose(), x0.as_ref(), Par::Seq).map_err(err_s)?;
        let proj_x = blas::gemm(q_full.as_ref(), qtx.as_ref(), Par::Seq).map_err(err_s)?;
        let qtx_rd =
            blas::gemm(q_rd.as_ref().transpose(), x_rd0.as_ref(), Par::Seq).map_err(err_s)?;
        let proj_rd = blas::gemm(q_rd.as_ref(), qtx_rd.as_ref(), Par::Seq).map_err(err_s)?;

        let e_all = rel_frob_diff_ls(g_m.as_ref(), xtx0.as_ref())
            .max(rel_frob_diff_ls(g_u.as_ref(), xtx0.as_ref()))
            .max(rel_frob_diff_ls(g_giv.as_ref(), xtx0.as_ref()))
            .max(ortho_err(q_full.as_ref())?)
            .max(rel_frob_diff_ls(proj_x.as_ref(), x0.as_ref()))
            .max(ortho_err(q_rd.as_ref())?)
            .max(rel_frob_diff_ls(proj_rd.as_ref(), x_rd0.as_ref()));
        check_tol("QR/Givens/tpqrt free fns", scale, e_all, DENSE_TOL)?;
    }
    Ok(())
}

/// Run dual-polarity extreme-scale (`<= 1e-154` and `>= 1e+154`) adversarial checks across all
/// 98 dense factorization APIs.
pub(super) fn check_dense_factor_extreme_scale() -> Result<(), String> {
    check_cholesky_extreme()?;
    check_equilibrated_cholesky_extreme()?;
    check_lu_extreme()?;
    check_equilibrated_lu_extreme()?;
    check_colpiv_qr_factor_and_solve_extreme()?;
    check_colpiv_qr_inference_extreme()?;
    check_unpivoted_qr_extreme()?;
    check_small_qr_extreme()?;
    check_givens_qr_state_extreme()?;
    check_packed_cholesky_free_extreme()?;
    check_qr_free_fns_extreme()?;
    Ok(())
}
