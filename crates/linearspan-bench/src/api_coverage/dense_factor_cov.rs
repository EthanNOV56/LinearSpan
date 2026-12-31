//! Oracle and benchmark coverage for `Cholesky`, `EquilibratedCholesky`, `Lu`,
//! and `EquilibratedLu` public numerical methods.

use std::hint::black_box;

use faer::Side;
use faer::linalg::solvers::{DenseSolveCore, Solve};
use faer::linalg::triangular_solve::{
    solve_lower_triangular_in_place, solve_upper_triangular_in_place,
};
use linearspan::{
    Cholesky, CholeskyJitterPolicy, Col, EquilibratedCholesky, EquilibratedLu, Error,
    LowRankWoodbury, Lu, Mat, MatRef, Par, Workspace, blas, cholesky_rank1_downdate_in_place,
    cholesky_rank1_update_in_place, cholesky_rank1_workspace_bytes,
};

use crate::bench::Baseline;
use crate::data::{
    col_to_faer_mat, gen_col, gen_dense, gen_invertible, gen_spd, ls_to_faer, rel_frob_diff_ls,
    rel_frob_diff_ls_vs_faer, rel_vec_diff,
};
use crate::timing::pair;

use super::{CovRunner, DENSE_TOL, check_sym, check_tol, col_from_faer, rel_scalar};

fn run_cholesky_variants(runner: &mut CovRunner) -> Result<(), String> {
    let n = 48;
    let k = 6;
    let spd = gen_spd(n, 7201);
    let rhs = gen_col(n, 7202);
    let rhs_mat = gen_dense(n, k, 7203);
    let rows_a = gen_dense(64, n, 7204);

    let spd_f = ls_to_faer(spd.as_ref());
    let rhs_f = col_to_faer_mat(rhs.as_slice());
    let rhs_mat_f = ls_to_faer(rhs_mat.as_ref());
    let llt_f = spd_f
        .llt(Side::Lower)
        .map_err(|e| format!("faer llt: {e:?}"))?;
    let x_f = col_from_faer(&llt_f.solve(&rhs_f));
    let x_mat_f = llt_f.solve(&rhs_mat_f);
    let inv_f = llt_f.inverse();
    let logdet_f: f64 = (0..n).map(|i| 2.0 * llt_f.L()[(i, i)].ln()).sum();

    let mut y_low_f = rhs_f.clone();
    solve_lower_triangular_in_place(llt_f.L(), y_low_f.as_mut(), faer::Par::Seq);
    let mut y_low_mat_f = rhs_mat_f.clone();
    solve_lower_triangular_in_place(llt_f.L(), y_low_mat_f.as_mut(), faer::Par::Seq);
    let mut y_up_f = rhs_f.clone();
    solve_upper_triangular_in_place(llt_f.L().transpose(), y_up_f.as_mut(), faer::Par::Seq);
    let mut y_up_mat_f = rhs_mat_f.clone();
    solve_upper_triangular_in_place(llt_f.L().transpose(), y_up_mat_f.as_mut(), faer::Par::Seq);

    // Cholesky methods.
    let chol = Cholesky::factor(spd.as_ref()).map_err(|e| e.to_string())?;
    let mut ws = Workspace::new();
    let mut x_into = Col::zeros(n);
    chol.solve_into(rhs.as_ref(), x_into.as_mut())
        .map_err(|e| e.to_string())?;
    let mut x_wf = Col::zeros(n);
    Cholesky::solve_with_factor_into(chol.lower_factor(), rhs.as_ref(), x_wf.as_mut())
        .map_err(|e| e.to_string())?;
    let x_mat = chol
        .solve_mat(rhs_mat.as_ref())
        .map_err(|e| e.to_string())?;
    let xl = chol.solve_lower(rhs.as_ref()).map_err(|e| e.to_string())?;
    let xlm = chol
        .solve_lower_mat(rhs_mat.as_ref())
        .map_err(|e| e.to_string())?;
    let xu = chol
        .solve_upper_t(rhs.as_ref())
        .map_err(|e| e.to_string())?;
    let xum = chol
        .solve_upper_t_mat(rhs_mat.as_ref())
        .map_err(|e| e.to_string())?;
    let mut qf_diag = vec![0.0; 64];
    chol.row_quad_form_inv_into(rows_a.as_ref(), &mut qf_diag, &mut ws)
        .map_err(|e| e.to_string())?;

    let rows_f = ls_to_faer(rows_a.as_ref());
    let m_inv_at = &inv_f * rows_f.transpose();
    let qf_ref: Vec<f64> = (0..64)
        .map(|i| (0..n).map(|j| rows_f[(i, j)] * m_inv_at[(j, i)]).sum())
        .collect();

    let e_chol = rel_vec_diff(x_into.as_slice(), &x_f)
        .max(rel_vec_diff(x_wf.as_slice(), &x_f))
        .max(rel_frob_diff_ls_vs_faer(x_mat.as_ref(), x_mat_f.as_ref()))
        .max(rel_vec_diff(xl.as_slice(), &col_from_faer(&y_low_f)))
        .max(rel_frob_diff_ls_vs_faer(xlm.as_ref(), y_low_mat_f.as_ref()))
        .max(rel_vec_diff(xu.as_slice(), &col_from_faer(&y_up_f)))
        .max(rel_frob_diff_ls_vs_faer(xum.as_ref(), y_up_mat_f.as_ref()))
        .max(rel_vec_diff(&qf_diag, &qf_ref));
    check_tol("Cholesky extended", e_chol, DENSE_TOL)?;

    // EquilibratedCholesky methods.
    let eq = EquilibratedCholesky::factor_with_policy(spd.as_ref(), CholeskyJitterPolicy::Strict)
        .map_err(|e| e.to_string())?;
    let eq_def = EquilibratedCholesky::factor(spd.as_ref()).map_err(|e| e.to_string())?;
    let eq_inv = eq.inverse().map_err(|e| e.to_string())?;
    check_sym("EquilibratedCholesky::inverse", eq_inv.as_ref())?;
    let eq_ld = eq.log_det();
    let mut eq_x = Col::zeros(n);
    eq.solve_into(rhs.as_ref(), eq_x.as_mut())
        .map_err(|e| e.to_string())?;
    let eq_xm = eq.solve_mat(rhs_mat.as_ref()).map_err(|e| e.to_string())?;
    let mut eq_xm_in = Mat::zeros(n, k);
    eq.solve_mat_into(rhs_mat.as_ref(), eq_xm_in.as_mut(), Par::Seq, &mut ws)
        .map_err(|e| e.to_string())?;
    let mut eq_ref = Col::zeros(n);
    eq_def
        .solve_refined_into(spd.as_ref(), rhs.as_ref(), eq_ref.as_mut(), &mut ws)
        .map_err(|e| e.to_string())?;

    // Check solve_lower* and solve_upper_t* compose to exact A^{-1} b.
    let eq_l = eq.solve_lower(rhs.as_ref()).map_err(|e| e.to_string())?;
    let mut eq_l_in = Col::zeros(n);
    eq.solve_lower_into(rhs.as_ref(), eq_l_in.as_mut())
        .map_err(|e| e.to_string())?;
    let eq_u = eq.solve_upper_t(eq_l.as_ref()).map_err(|e| e.to_string())?;
    let mut eq_u_in = Col::zeros(n);
    eq.solve_upper_t_into(eq_l_in.as_ref(), eq_u_in.as_mut())
        .map_err(|e| e.to_string())?;

    let eq_lm = eq
        .solve_lower_mat(rhs_mat.as_ref())
        .map_err(|e| e.to_string())?;
    let mut eq_lm_in = Mat::zeros(n, k);
    eq.solve_lower_mat_into(rhs_mat.as_ref(), eq_lm_in.as_mut(), Par::Seq, &mut ws)
        .map_err(|e| e.to_string())?;
    let eq_um = eq
        .solve_upper_t_mat(eq_lm.as_ref())
        .map_err(|e| e.to_string())?;
    let mut eq_um_in = Mat::zeros(n, k);
    eq.solve_upper_t_mat_into(eq_lm_in.as_ref(), eq_um_in.as_mut(), Par::Seq, &mut ws)
        .map_err(|e| e.to_string())?;

    let e_eq = rel_frob_diff_ls_vs_faer(eq_inv.as_ref(), inv_f.as_ref())
        .max(rel_scalar(eq_ld, logdet_f))
        .max(rel_vec_diff(eq_x.as_slice(), &x_f))
        .max(rel_vec_diff(eq_ref.as_slice(), &x_f))
        .max(rel_frob_diff_ls_vs_faer(eq_xm.as_ref(), x_mat_f.as_ref()))
        .max(rel_frob_diff_ls_vs_faer(
            eq_xm_in.as_ref(),
            x_mat_f.as_ref(),
        ))
        .max(rel_vec_diff(eq_u.as_slice(), &x_f))
        .max(rel_vec_diff(eq_u_in.as_slice(), &x_f))
        .max(rel_frob_diff_ls_vs_faer(eq_um.as_ref(), x_mat_f.as_ref()))
        .max(rel_frob_diff_ls_vs_faer(
            eq_um_in.as_ref(),
            x_mat_f.as_ref(),
        ));
    check_tol("EquilibratedCholesky extended", e_eq, DENSE_TOL)?;

    let max_err = e_chol.max(e_eq);
    runner.record_oracle(
        "Dense Cholesky & EquilibratedCholesky all",
        format!("chol={e_chol:.2e}, equil={e_eq:.2e}"),
        max_err,
        DENSE_TOL,
        true,
    );

    if runner.bench_enabled() {
        let (t_ls, t_f) = pair(
            1,
            6,
            8,
            || {
                let c = Cholesky::factor(black_box(spd.as_ref())).map_err(|e| e.to_string())?;
                let ld = c.log_det();
                let s1 = c
                    .solve(black_box(rhs.as_ref()))
                    .map_err(|e| e.to_string())?;
                c.solve_into(black_box(rhs.as_ref()), x_into.as_mut())
                    .map_err(|e| e.to_string())?;
                let s2 = c
                    .solve_mat(black_box(rhs_mat.as_ref()))
                    .map_err(|e| e.to_string())?;
                let sl = c
                    .solve_lower(black_box(rhs.as_ref()))
                    .map_err(|e| e.to_string())?;
                let slm = c
                    .solve_lower_mat(black_box(rhs_mat.as_ref()))
                    .map_err(|e| e.to_string())?;
                let su = c
                    .solve_upper_t(black_box(rhs.as_ref()))
                    .map_err(|e| e.to_string())?;
                let sum = c
                    .solve_upper_t_mat(black_box(rhs_mat.as_ref()))
                    .map_err(|e| e.to_string())?;
                c.row_quad_form_inv_into(black_box(rows_a.as_ref()), &mut qf_diag, &mut ws)
                    .map_err(|e| e.to_string())?;
                black_box((ld, s1, s2, sl, slm, su, sum, &x_into, &qf_diag));
                Ok(())
            },
            || {
                let f = spd_f.llt(Side::Lower).map_err(|e| format!("{e:?}"))?;
                let s1 = f.solve(&rhs_f);
                let s2 = f.solve(&rhs_mat_f);
                black_box((s1, s2));
                Ok(())
            },
        )?;
        runner.record_bench("dense Cholesky methods n=48", t_ls, t_f, Baseline::Faer);

        let (t_ls, t_f) = pair(
            1,
            6,
            4,
            || {
                let e1 = EquilibratedCholesky::factor(black_box(spd.as_ref()))
                    .map_err(|e| e.to_string())?;
                let e2 = EquilibratedCholesky::factor_with_policy(
                    black_box(spd.as_ref()),
                    CholeskyJitterPolicy::Strict,
                )
                .map_err(|e| e.to_string())?;
                let inv = e2.inverse().map_err(|e| e.to_string())?;
                let ld = e2.log_det();
                let s0 = e2
                    .solve(black_box(rhs.as_ref()))
                    .map_err(|e| e.to_string())?;
                e2.solve_into(black_box(rhs.as_ref()), eq_x.as_mut())
                    .map_err(|e| e.to_string())?;
                let sm = e2
                    .solve_mat(black_box(rhs_mat.as_ref()))
                    .map_err(|e| e.to_string())?;
                e2.solve_mat_into(
                    black_box(rhs_mat.as_ref()),
                    eq_xm_in.as_mut(),
                    Par::Seq,
                    &mut ws,
                )
                .map_err(|e| e.to_string())?;
                e1.solve_refined_into(
                    black_box(spd.as_ref()),
                    black_box(rhs.as_ref()),
                    eq_ref.as_mut(),
                    &mut ws,
                )
                .map_err(|e| e.to_string())?;
                let l1 = e2
                    .solve_lower(black_box(rhs.as_ref()))
                    .map_err(|e| e.to_string())?;
                e2.solve_lower_into(black_box(rhs.as_ref()), eq_l_in.as_mut())
                    .map_err(|e| e.to_string())?;
                let lm = e2
                    .solve_lower_mat(black_box(rhs_mat.as_ref()))
                    .map_err(|e| e.to_string())?;
                e2.solve_lower_mat_into(
                    black_box(rhs_mat.as_ref()),
                    eq_lm_in.as_mut(),
                    Par::Seq,
                    &mut ws,
                )
                .map_err(|e| e.to_string())?;
                let u1 = e2.solve_upper_t(l1.as_ref()).map_err(|e| e.to_string())?;
                e2.solve_upper_t_into(eq_l_in.as_ref(), eq_u_in.as_mut())
                    .map_err(|e| e.to_string())?;
                let um = e2
                    .solve_upper_t_mat(lm.as_ref())
                    .map_err(|e| e.to_string())?;
                e2.solve_upper_t_mat_into(eq_lm_in.as_ref(), eq_um_in.as_mut(), Par::Seq, &mut ws)
                    .map_err(|e| e.to_string())?;
                black_box((
                    inv, ld, s0, sm, u1, um, &eq_x, &eq_ref, &eq_xm_in, &eq_u_in, &eq_um_in,
                ));
                Ok(())
            },
            || {
                let f = spd_f.llt(Side::Lower).map_err(|e| format!("{e:?}"))?;
                let inv = f.inverse();
                let s = f.solve(&rhs_mat_f);
                black_box((inv, s));
                Ok(())
            },
        )?;
        runner.record_bench(
            "dense EquilibratedCholesky methods n=48",
            t_ls,
            t_f,
            Baseline::Faer,
        );
    }
    Ok(())
}

fn run_lu_variants(runner: &mut CovRunner) -> Result<(), String> {
    let n = 48;
    let k = 6;
    let a = gen_invertible(n, 7210);
    let rhs = gen_col(n, 7211);
    let rhs_mat = gen_dense(n, k, 7212);

    let a_f = ls_to_faer(a.as_ref());
    let rhs_f = col_to_faer_mat(rhs.as_slice());
    let rhs_mat_f = ls_to_faer(rhs_mat.as_ref());
    let lu_f = a_f.partial_piv_lu();
    let x_f = col_from_faer(&lu_f.solve(&rhs_f));
    let x_mat_f = lu_f.solve(&rhs_mat_f);
    let inv_f = lu_f.inverse();

    let mut ws = Workspace::new();
    let lu = Lu::factor(a.as_ref()).map_err(|e| e.to_string())?;
    let mut x_in = Col::zeros(n);
    lu.solve_into(rhs.as_ref(), x_in.as_mut())
        .map_err(|e| e.to_string())?;
    let x_mat = lu.solve_mat(rhs_mat.as_ref()).map_err(|e| e.to_string())?;
    let mut x_mat_in = Mat::zeros(n, k);
    lu.solve_mat_into(rhs_mat.as_ref(), x_mat_in.as_mut(), Par::Seq, &mut ws)
        .map_err(|e| e.to_string())?;
    let inv = lu.inverse().map_err(|e| e.to_string())?;

    // Lu::factor_in_place + solve_with_factor_into + solve_mat_with_factor_into.
    let mut work = a.clone();
    let mut perm = vec![0usize; n];
    let _parity = Lu::factor_in_place(work.as_mut(), &mut perm, Par::Seq, &mut ws)
        .map_err(|e| e.to_string())?;
    let mut x_wf = Col::zeros(n);
    Lu::solve_with_factor_into(work.as_ref(), &perm, rhs.as_ref(), x_wf.as_mut())
        .map_err(|e| e.to_string())?;
    let mut xm_wf = Mat::zeros(n, k);
    Lu::solve_mat_with_factor_into(
        work.as_ref(),
        &perm,
        rhs_mat.as_ref(),
        xm_wf.as_mut(),
        Par::Seq,
        &mut ws,
    )
    .map_err(|e| e.to_string())?;

    // Lu::det on a moderate 6x6 matrix (no overflow) vs faer determinant.
    let a6 = gen_invertible(6, 7215);
    let lu6 = Lu::factor(a6.as_ref()).map_err(|e| e.to_string())?;
    let det_ls = lu6.det();
    let det_f = ls_to_faer(a6.as_ref()).determinant();

    let e_lu = rel_vec_diff(x_in.as_slice(), &x_f)
        .max(rel_vec_diff(x_wf.as_slice(), &x_f))
        .max(rel_frob_diff_ls_vs_faer(x_mat.as_ref(), x_mat_f.as_ref()))
        .max(rel_frob_diff_ls_vs_faer(
            x_mat_in.as_ref(),
            x_mat_f.as_ref(),
        ))
        .max(rel_frob_diff_ls_vs_faer(xm_wf.as_ref(), x_mat_f.as_ref()))
        .max(rel_frob_diff_ls_vs_faer(inv.as_ref(), inv_f.as_ref()))
        .max(rel_scalar(det_ls, det_f));
    check_tol("Lu extended", e_lu, DENSE_TOL)?;

    // EquilibratedLu full suite (graded matrix with 2^100 row/col scale span).
    let row_sc: Vec<f64> = (0..n)
        .map(|i| 2.0_f64.powi(((i % 13) as i32 - 6) * 10))
        .collect();
    let col_sc: Vec<f64> = (0..n)
        .map(|j| 2.0_f64.powi(((j % 11) as i32 - 5) * 10))
        .collect();
    let a_graded = Mat::from_fn(n, n, |i, j| a[(i, j)] * row_sc[i] * col_sc[j]);
    let eq_lu = EquilibratedLu::factor(a_graded.as_ref()).map_err(|e| e.to_string())?;
    let eq_lu_p =
        EquilibratedLu::factor_with_par(a.as_ref(), Par::Seq).map_err(|e| e.to_string())?;
    let eq_x = eq_lu_p.solve(rhs.as_ref()).map_err(|e| e.to_string())?;
    let mut eq_x_in = Col::zeros(n);
    eq_lu_p
        .solve_into(rhs.as_ref(), eq_x_in.as_mut())
        .map_err(|e| e.to_string())?;
    let eq_xm = eq_lu_p
        .solve_mat(rhs_mat.as_ref())
        .map_err(|e| e.to_string())?;
    let mut eq_xm_in = Mat::zeros(n, k);
    eq_lu_p
        .solve_mat_into(rhs_mat.as_ref(), eq_xm_in.as_mut(), Par::Seq, &mut ws)
        .map_err(|e| e.to_string())?;
    let eq_inv = eq_lu_p.inverse().map_err(|e| e.to_string())?;
    let (eq_sgn, eq_ld) = eq_lu_p.log_abs_det();
    let (lu_sgn, lu_ld) = lu.log_abs_det();

    // Scale x_true inversely by col_sc so b = diag(row_sc) * (A * rhs) has zero input swamping.
    let a_rhs = blas::gemv(a.as_ref(), rhs.as_slice()).map_err(|e| e.to_string())?;
    let rhs_g = Col::from_fn(n, |i| a_rhs[i] * row_sc[i]);
    let x_g = eq_lu.solve(rhs_g.as_ref()).map_err(|e| e.to_string())?;
    let x_g_unscaled: Vec<f64> = (0..n).map(|j| x_g[j] * col_sc[j]).collect();

    let e_eqlu = rel_vec_diff(eq_x.as_slice(), &x_f)
        .max(rel_vec_diff(eq_x_in.as_slice(), &x_f))
        .max(rel_frob_diff_ls_vs_faer(eq_xm.as_ref(), x_mat_f.as_ref()))
        .max(rel_frob_diff_ls_vs_faer(
            eq_xm_in.as_ref(),
            x_mat_f.as_ref(),
        ))
        .max(rel_frob_diff_ls_vs_faer(eq_inv.as_ref(), inv_f.as_ref()))
        .max(rel_scalar(eq_ld, lu_ld))
        .max(rel_vec_diff(&x_g_unscaled, rhs.as_slice()));
    let sign_ok = (eq_sgn - lu_sgn).abs() == 0.0;
    check_tol("EquilibratedLu", e_eqlu, DENSE_TOL)?;

    runner.record_oracle(
        "Dense Lu & EquilibratedLu all",
        format!("lu={e_lu:.2e}, eq_lu={e_eqlu:.2e}, sign={sign_ok}"),
        e_lu.max(e_eqlu),
        DENSE_TOL,
        sign_ok,
    );

    if runner.bench_enabled() {
        let (t_ls, t_f) = pair(
            1,
            6,
            6,
            || {
                let l0 = Lu::factor(black_box(a.as_ref())).map_err(|e| e.to_string())?;
                l0.solve_into(black_box(rhs.as_ref()), x_in.as_mut())
                    .map_err(|e| e.to_string())?;
                let sm = l0
                    .solve_mat(black_box(rhs_mat.as_ref()))
                    .map_err(|e| e.to_string())?;
                l0.solve_mat_into(
                    black_box(rhs_mat.as_ref()),
                    x_mat_in.as_mut(),
                    Par::Seq,
                    &mut ws,
                )
                .map_err(|e| e.to_string())?;
                let inv_m = l0.inverse().map_err(|e| e.to_string())?;
                let d6 = lu6.det();
                work.as_mut()
                    .copy_from(a.as_ref())
                    .map_err(|e| e.to_string())?;
                let p = Lu::factor_in_place(work.as_mut(), &mut perm, Par::Seq, &mut ws)
                    .map_err(|e| e.to_string())?;
                Lu::solve_with_factor_into(
                    work.as_ref(),
                    &perm,
                    black_box(rhs.as_ref()),
                    x_wf.as_mut(),
                )
                .map_err(|e| e.to_string())?;
                Lu::solve_mat_with_factor_into(
                    work.as_ref(),
                    &perm,
                    black_box(rhs_mat.as_ref()),
                    xm_wf.as_mut(),
                    Par::Seq,
                    &mut ws,
                )
                .map_err(|e| e.to_string())?;
                black_box((sm, inv_m, d6, p, &x_in, &x_mat_in, &x_wf, &xm_wf));
                Ok(())
            },
            || {
                let f = a_f.partial_piv_lu();
                let inv_m = f.inverse();
                let s = f.solve(&rhs_mat_f);
                black_box((inv_m, s));
                Ok(())
            },
        )?;
        runner.record_bench("dense Lu methods n=48", t_ls, t_f, Baseline::Faer);

        let (t_ls, t_f) = pair(
            1,
            6,
            6,
            || {
                let e1 =
                    EquilibratedLu::factor(black_box(a.as_ref())).map_err(|e| e.to_string())?;
                let e2 = EquilibratedLu::factor_with_par(black_box(a.as_ref()), Par::Seq)
                    .map_err(|e| e.to_string())?;
                let s = e1
                    .solve(black_box(rhs.as_ref()))
                    .map_err(|e| e.to_string())?;
                e2.solve_into(black_box(rhs.as_ref()), eq_x_in.as_mut())
                    .map_err(|e| e.to_string())?;
                let sm = e2
                    .solve_mat(black_box(rhs_mat.as_ref()))
                    .map_err(|e| e.to_string())?;
                e2.solve_mat_into(
                    black_box(rhs_mat.as_ref()),
                    eq_xm_in.as_mut(),
                    Par::Seq,
                    &mut ws,
                )
                .map_err(|e| e.to_string())?;
                let inv_m = e2.inverse().map_err(|e| e.to_string())?;
                let ld = e2.log_abs_det();
                black_box((s, sm, inv_m, ld, &eq_x_in, &eq_xm_in));
                Ok(())
            },
            || {
                let f = a_f.partial_piv_lu();
                let inv_m = f.inverse();
                let s = f.solve(&rhs_mat_f);
                black_box((inv_m, s));
                Ok(())
            },
        )?;
        runner.record_bench(
            "dense EquilibratedLu methods n=48",
            t_ls,
            t_f,
            Baseline::Faer,
        );
    }
    Ok(())
}

pub(crate) fn run(runner: &mut CovRunner) -> Result<(), String> {
    run_cholesky_variants(runner)?;
    run_cholesky_rank1_variants(runner)?;
    run_lu_variants(runner)?;
    run_woodbury_variants(runner)
}

fn mat_bits(a: MatRef<'_, f64>) -> Vec<u64> {
    let mut out = Vec::with_capacity(a.nrows() * a.ncols());
    for j in 0..a.ncols() {
        for i in 0..a.nrows() {
            out.push(a[(i, j)].to_bits());
        }
    }
    out
}

fn lower_only_ls(a: MatRef<'_, f64>) -> Mat<f64> {
    let n = a.nrows();
    Mat::from_fn(n, n, |i, j| if i >= j { a[(i, j)] } else { 0.0 })
}

fn lower_only_faer(a: faer::MatRef<'_, f64>) -> faer::Mat<f64> {
    let n = a.nrows();
    faer::Mat::from_fn(n, n, |i, j| if i >= j { a[(i, j)] } else { 0.0 })
}

fn run_cholesky_rank1_variants(runner: &mut CovRunner) -> Result<(), String> {
    let n = 64;
    let spd = gen_spd(n, 7250);
    let x_raw = gen_col(n, 7251);
    let inv_sqrt_n = 1.0 / (n as f64).sqrt();
    let x = Col::from_fn(n, |i| x_raw[i] * inv_sqrt_n);
    let alpha_upd = 1.25_f64;
    let alpha_down = 0.45_f64;

    let a_upd = Mat::from_fn(n, n, |i, j| spd[(i, j)] + alpha_upd * x[i] * x[j]);
    let a_down = Mat::from_fn(n, n, |i, j| spd[(i, j)] - alpha_down * x[i] * x[j]);

    let llt_upd_f = ls_to_faer(a_upd.as_ref())
        .llt(Side::Lower)
        .map_err(|e| format!("faer llt upd: {e:?}"))?;
    let llt_down_f = ls_to_faer(a_down.as_ref())
        .llt(Side::Lower)
        .map_err(|e| format!("faer llt down: {e:?}"))?;
    let l_upd_ref_f = lower_only_faer(llt_upd_f.L());
    let l_down_ref_f = lower_only_faer(llt_down_f.L());

    let chol_upd_fresh = Cholesky::factor(a_upd.as_ref()).map_err(|e| e.to_string())?;
    let chol_down_fresh = Cholesky::factor(a_down.as_ref()).map_err(|e| e.to_string())?;

    let mut ws = Workspace::with_capacity_bytes(
        cholesky_rank1_workspace_bytes(n).map_err(|e| e.to_string())?,
    )
    .map_err(|e| e.to_string())?;
    let sentinel = f64::from_bits(f64::NAN.to_bits() | 0x2468);

    // Free functions: cholesky_rank1_update_in_place & cholesky_rank1_downdate_in_place.
    let base_chol = Cholesky::factor(spd.as_ref()).map_err(|e| e.to_string())?;
    let mut l_upd = base_chol.lower_factor().to_owned_mat();
    for j in 0..n {
        for i in 0..j {
            l_upd[(i, j)] = sentinel;
        }
    }
    cholesky_rank1_update_in_place(l_upd.as_mut(), x.as_slice(), alpha_upd, &mut ws)
        .map_err(|e| e.to_string())?;
    let mut upper_ok = true;
    for j in 0..n {
        for i in 0..j {
            upper_ok &= l_upd[(i, j)].to_bits() == sentinel.to_bits();
        }
    }

    let mut l_down = base_chol.lower_factor().to_owned_mat();
    for j in 0..n {
        for i in 0..j {
            l_down[(i, j)] = sentinel;
        }
    }
    cholesky_rank1_downdate_in_place(l_down.as_mut(), x.as_slice(), alpha_down, &mut ws)
        .map_err(|e| e.to_string())?;
    for j in 0..n {
        for i in 0..j {
            upper_ok &= l_down[(i, j)].to_bits() == sentinel.to_bits();
        }
    }

    // Method wrappers: Cholesky::rank1_update_in_place & Cholesky::rank1_downdate_in_place.
    let mut chol_u = Cholesky::factor(spd.as_ref()).map_err(|e| e.to_string())?;
    chol_u
        .rank1_update_in_place(x.as_ref(), alpha_upd, &mut ws)
        .map_err(|e| e.to_string())?;
    let mut chol_d = Cholesky::factor(spd.as_ref()).map_err(|e| e.to_string())?;
    chol_d
        .rank1_downdate_in_place(x.as_ref(), alpha_down, &mut ws)
        .map_err(|e| e.to_string())?;

    // Negative control: indefinite downdate fails closed with 0 mutated bytes.
    let mut chol_neg = Cholesky::factor(spd.as_ref()).map_err(|e| e.to_string())?;
    let before_bits = mat_bits(chol_neg.lower_factor());
    let neg_res = chol_neg.rank1_downdate_in_place(x.as_ref(), 10_000.0, &mut ws);
    let after_bits = mat_bits(chol_neg.lower_factor());
    let neg_ok =
        matches!(neg_res, Err(Error::NotPositiveDefinite { .. })) && before_bits == after_bits;

    let l_upd_lo = lower_only_ls(l_upd.as_ref());
    let l_down_lo = lower_only_ls(l_down.as_ref());
    let e_upd = rel_frob_diff_ls_vs_faer(l_upd_lo.as_ref(), l_upd_ref_f.as_ref())
        .max(rel_frob_diff_ls(
            l_upd_lo.as_ref(),
            chol_upd_fresh.lower_factor(),
        ))
        .max(rel_frob_diff_ls_vs_faer(
            chol_u.lower_factor(),
            l_upd_ref_f.as_ref(),
        ));
    let e_down = rel_frob_diff_ls_vs_faer(l_down_lo.as_ref(), l_down_ref_f.as_ref())
        .max(rel_frob_diff_ls(
            l_down_lo.as_ref(),
            chol_down_fresh.lower_factor(),
        ))
        .max(rel_frob_diff_ls_vs_faer(
            chol_d.lower_factor(),
            l_down_ref_f.as_ref(),
        ));
    let max_err = e_upd.max(e_down);
    check_tol("Cholesky rank-1 update/downdate", max_err, DENSE_TOL)?;

    runner.record_oracle(
        "Dense Cholesky rank-1 update/downdate",
        format!("upd={e_upd:.2e}, down={e_down:.2e}, upper={upper_ok}, neg={neg_ok}"),
        max_err,
        DENSE_TOL,
        upper_ok && neg_ok,
    );

    if runner.bench_enabled() {
        for &(bn, inner) in &[(128_usize, 6_usize), (512, 2)] {
            let spd_n = gen_spd(bn, 7260 + bn as u64);
            let x_raw_n = gen_col(bn, 7270 + bn as u64);
            let inv_s = 1.0 / (bn as f64).sqrt();
            let x_n = Col::from_fn(bn, |i| x_raw_n[i] * inv_s);
            let alpha_n = 0.5_f64;
            let a_upd_n = Mat::from_fn(bn, bn, |i, j| spd_n[(i, j)] + alpha_n * x_n[i] * x_n[j]);

            let spd_nf = ls_to_faer(spd_n.as_ref());
            let a_upd_nf = ls_to_faer(a_upd_n.as_ref());
            let chol_ref = Cholesky::factor(spd_n.as_ref()).map_err(|e| e.to_string())?;
            let mut l_work = chol_ref.lower_factor().to_owned_mat();
            let mut chol_work = Cholesky::factor(spd_n.as_ref()).map_err(|e| e.to_string())?;
            let mut ws_n = Workspace::with_capacity_bytes(
                cholesky_rank1_workspace_bytes(bn).map_err(|e| e.to_string())?,
            )
            .map_err(|e| e.to_string())?;

            // Free functions: rank-1 update+downdate roundtrip vs 2 fresh faer LLTs.
            let (t_free, t_faer) = pair(
                1,
                6,
                inner,
                || {
                    cholesky_rank1_update_in_place(
                        l_work.as_mut(),
                        black_box(x_n.as_slice()),
                        alpha_n,
                        &mut ws_n,
                    )
                    .map_err(|e| e.to_string())?;
                    cholesky_rank1_downdate_in_place(
                        l_work.as_mut(),
                        black_box(x_n.as_slice()),
                        alpha_n,
                        &mut ws_n,
                    )
                    .map_err(|e| e.to_string())?;
                    black_box(&l_work);
                    Ok(())
                },
                || {
                    let f1 = black_box(&a_upd_nf)
                        .llt(Side::Lower)
                        .map_err(|e| format!("{e:?}"))?;
                    let f2 = black_box(&spd_nf)
                        .llt(Side::Lower)
                        .map_err(|e| format!("{e:?}"))?;
                    black_box((f1, f2));
                    Ok(())
                },
            )?;
            let drift_free = rel_frob_diff_ls(l_work.as_ref(), chol_ref.lower_factor());
            check_tol("rank1 free bench roundtrip", drift_free, 1e-11)?;
            runner.record_bench(
                &format!("dense cholesky_rank1 upd+down N={bn} vs faer LLT"),
                t_free,
                t_faer,
                Baseline::Faer,
            );

            // Cholesky methods: rank1_update_in_place + rank1_downdate_in_place vs faer LLT.
            let (t_meth, t_faer_m) = pair(
                1,
                6,
                inner,
                || {
                    chol_work
                        .rank1_update_in_place(black_box(x_n.as_ref()), alpha_n, &mut ws_n)
                        .map_err(|e| e.to_string())?;
                    chol_work
                        .rank1_downdate_in_place(black_box(x_n.as_ref()), alpha_n, &mut ws_n)
                        .map_err(|e| e.to_string())?;
                    black_box(&chol_work);
                    Ok(())
                },
                || {
                    let f1 = black_box(&a_upd_nf)
                        .llt(Side::Lower)
                        .map_err(|e| format!("{e:?}"))?;
                    let f2 = black_box(&spd_nf)
                        .llt(Side::Lower)
                        .map_err(|e| format!("{e:?}"))?;
                    black_box((f1, f2));
                    Ok(())
                },
            )?;
            let drift_meth = rel_frob_diff_ls(chol_work.lower_factor(), chol_ref.lower_factor());
            check_tol("rank1 method bench roundtrip", drift_meth, 1e-11)?;
            runner.record_bench(
                &format!("dense Cholesky::rank1 upd+down N={bn} vs faer LLT"),
                t_meth,
                t_faer_m,
                Baseline::Faer,
            );

            // Paired sanity timing against fresh LinearSpan Cholesky::factor at identical N.
            let (t_r1, t_fresh) = pair(
                1,
                4,
                inner,
                || {
                    chol_work
                        .rank1_update_in_place(black_box(x_n.as_ref()), alpha_n, &mut ws_n)
                        .map_err(|e| e.to_string())?;
                    chol_work
                        .rank1_downdate_in_place(black_box(x_n.as_ref()), alpha_n, &mut ws_n)
                        .map_err(|e| e.to_string())?;
                    black_box(&chol_work);
                    Ok(())
                },
                || {
                    let c1 = Cholesky::factor_with_par(black_box(a_upd_n.as_ref()), Par::Seq)
                        .map_err(|e| e.to_string())?;
                    let c2 = Cholesky::factor_with_par(black_box(spd_n.as_ref()), Par::Seq)
                        .map_err(|e| e.to_string())?;
                    black_box((c1, c2));
                    Ok(())
                },
            )?;
            black_box((t_r1.median_ns, t_fresh.median_ns));
        }
    }
    Ok(())
}

fn run_woodbury_variants(runner: &mut CovRunner) -> Result<(), String> {
    let n = 64;
    let r = 8;
    let k = 5;
    let alpha = 1.75;
    let diag: Vec<f64> = (0..n).map(|i| 0.8 + 0.15 * (i as f64)).collect();
    let b = gen_dense(r, n, 7230);
    let u = gen_dense(n, r, 7231);
    let m_spd = gen_spd(r, 7232);
    let rhs = gen_col(n, 7233);
    let rhs_mat = gen_dense(n, k, 7234);

    // Build dense references for faer 0.23.2 Cholesky.
    let mut h_a =
        blas::gemm(b.as_ref().transpose(), b.as_ref(), Par::Seq).map_err(|e| e.to_string())?;
    blas::mat_scal_in_place(alpha, h_a.as_mut()).map_err(|e| e.to_string())?;
    for (i, &di) in diag.iter().enumerate() {
        h_a[(i, i)] += di;
    }
    let um = blas::gemm(u.as_ref(), m_spd.as_ref(), Par::Seq).map_err(|e| e.to_string())?;
    let mut h_b =
        blas::gemm(um.as_ref(), u.as_ref().transpose(), Par::Seq).map_err(|e| e.to_string())?;
    for (i, &di) in diag.iter().enumerate() {
        h_b[(i, i)] += di;
    }

    let ha_f = ls_to_faer(h_a.as_ref());
    let hb_f = ls_to_faer(h_b.as_ref());
    let rhs_f = col_to_faer_mat(rhs.as_slice());
    let rhs_mat_f = ls_to_faer(rhs_mat.as_ref());

    let llt_a = ha_f
        .llt(Side::Lower)
        .map_err(|e| format!("faer llt H_a: {e:?}"))?;
    let llt_b = hb_f
        .llt(Side::Lower)
        .map_err(|e| format!("faer llt H_b: {e:?}"))?;
    let xa_f = col_from_faer(&llt_a.solve(&rhs_f));
    let xma_f = llt_a.solve(&rhs_mat_f);
    let lda_f: f64 = (0..n).map(|i| 2.0 * llt_a.L()[(i, i)].ln()).sum();
    let xb_f = col_from_faer(&llt_b.solve(&rhs_f));
    let xmb_f = llt_b.solve(&rhs_mat_f);
    let ldb_f: f64 = (0..n).map(|i| 2.0 * llt_b.L()[(i, i)].ln()).sum();

    let wb_a = LowRankWoodbury::factor_low_rank_plus_diag(alpha, b.as_ref(), &diag)
        .map_err(|e| e.to_string())?;
    let wb_ap =
        LowRankWoodbury::factor_low_rank_plus_diag_with_par(alpha, b.as_ref(), &diag, Par::Seq)
            .map_err(|e| e.to_string())?;
    let wb_b = LowRankWoodbury::factor_general(&diag, u.as_ref(), m_spd.as_ref())
        .map_err(|e| e.to_string())?;
    let wb_bp =
        LowRankWoodbury::factor_general_with_par(&diag, u.as_ref(), m_spd.as_ref(), Par::Seq)
            .map_err(|e| e.to_string())?;

    let mut ws = Workspace::with_capacity_bytes(
        wb_a.workspace_bytes()
            .max(
                wb_a.solve_mat_workspace_bytes(k)
                    .map_err(|e| e.to_string())?,
            )
            .max(
                wb_b.solve_mat_workspace_bytes(k)
                    .map_err(|e| e.to_string())?,
            ),
    )
    .map_err(|e| e.to_string())?;

    let xa = wb_a.solve(rhs.as_slice()).map_err(|e| e.to_string())?;
    let mut xa_ip = rhs.as_slice().to_vec();
    wb_ap
        .solve_in_place(&mut xa_ip, &mut ws)
        .map_err(|e| e.to_string())?;
    let xma = wb_a
        .solve_mat(rhs_mat.as_ref())
        .map_err(|e| e.to_string())?;
    let mut xma_in = Mat::zeros(n, k);
    wb_ap
        .solve_mat_into(rhs_mat.as_ref(), xma_in.as_mut(), &mut ws)
        .map_err(|e| e.to_string())?;

    let xb = wb_b.solve(rhs.as_slice()).map_err(|e| e.to_string())?;
    let mut xb_ip = rhs.as_slice().to_vec();
    wb_bp
        .solve_in_place(&mut xb_ip, &mut ws)
        .map_err(|e| e.to_string())?;
    let xmb = wb_b
        .solve_mat(rhs_mat.as_ref())
        .map_err(|e| e.to_string())?;
    let mut xmb_in = Mat::zeros(n, k);
    wb_bp
        .solve_mat_into(rhs_mat.as_ref(), xmb_in.as_mut(), &mut ws)
        .map_err(|e| e.to_string())?;

    let err_a = rel_vec_diff(xa.as_slice(), &xa_f)
        .max(rel_vec_diff(&xa_ip, &xa_f))
        .max(rel_frob_diff_ls_vs_faer(xma.as_ref(), xma_f.as_ref()))
        .max(rel_frob_diff_ls_vs_faer(xma_in.as_ref(), xma_f.as_ref()))
        .max(rel_scalar(wb_a.log_det(), lda_f))
        .max(rel_scalar(wb_ap.log_det(), lda_f));
    let err_b = rel_vec_diff(xb.as_slice(), &xb_f)
        .max(rel_vec_diff(&xb_ip, &xb_f))
        .max(rel_frob_diff_ls_vs_faer(xmb.as_ref(), xmb_f.as_ref()))
        .max(rel_frob_diff_ls_vs_faer(xmb_in.as_ref(), xmb_f.as_ref()))
        .max(rel_scalar(wb_b.log_det(), ldb_f))
        .max(rel_scalar(wb_bp.log_det(), ldb_f));
    let max_err = err_a.max(err_b);
    check_tol("LowRankWoodbury all", max_err, DENSE_TOL)?;

    runner.record_oracle(
        "Dense LowRankWoodbury all",
        format!("lr_diag={err_a:.2e}, general={err_b:.2e}"),
        max_err,
        DENSE_TOL,
        true,
    );

    if runner.bench_enabled() {
        let (t_ls, t_f) = pair(
            1,
            6,
            6,
            || {
                let f1 = LowRankWoodbury::factor_low_rank_plus_diag(
                    black_box(alpha),
                    black_box(b.as_ref()),
                    black_box(&diag),
                )
                .map_err(|e| e.to_string())?;
                let f2 = LowRankWoodbury::factor_low_rank_plus_diag_with_par(
                    black_box(alpha),
                    black_box(b.as_ref()),
                    black_box(&diag),
                    Par::Seq,
                )
                .map_err(|e| e.to_string())?;
                let f3 = LowRankWoodbury::factor_general(
                    black_box(&diag),
                    black_box(u.as_ref()),
                    black_box(m_spd.as_ref()),
                )
                .map_err(|e| e.to_string())?;
                let f4 = LowRankWoodbury::factor_general_with_par(
                    black_box(&diag),
                    black_box(u.as_ref()),
                    black_box(m_spd.as_ref()),
                    Par::Seq,
                )
                .map_err(|e| e.to_string())?;
                let ld = f1.log_det() + f4.log_det();
                let s1 = f1
                    .solve(black_box(rhs.as_slice()))
                    .map_err(|e| e.to_string())?;
                xa_ip.copy_from_slice(rhs.as_slice());
                f2.solve_in_place(&mut xa_ip, &mut ws)
                    .map_err(|e| e.to_string())?;
                let sm = f3
                    .solve_mat(black_box(rhs_mat.as_ref()))
                    .map_err(|e| e.to_string())?;
                f4.solve_mat_into(black_box(rhs_mat.as_ref()), xmb_in.as_mut(), &mut ws)
                    .map_err(|e| e.to_string())?;
                black_box((ld, s1, sm, &xa_ip, &xmb_in));
                Ok(())
            },
            || {
                let fa = ha_f.llt(Side::Lower).map_err(|e| format!("{e:?}"))?;
                let fb = hb_f.llt(Side::Lower).map_err(|e| format!("{e:?}"))?;
                let sa = fa.solve(&rhs_mat_f);
                let sb = fb.solve(&rhs_mat_f);
                black_box((sa, sb));
                Ok(())
            },
        )?;
        runner.record_bench(
            "dense LowRankWoodbury methods n=64 r=8",
            t_ls,
            t_f,
            Baseline::Faer,
        );
    }
    Ok(())
}
