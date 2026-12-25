//! Oracle and benchmark coverage for `Cholesky`, `EquilibratedCholesky`, `Lu`,
//! and `EquilibratedLu` public numerical methods.

use std::hint::black_box;

use faer::Side;
use faer::linalg::solvers::{DenseSolveCore, Solve};
use faer::linalg::triangular_solve::{
    solve_lower_triangular_in_place, solve_upper_triangular_in_place,
};
use linearspan::{
    Cholesky, CholeskyJitterPolicy, Col, EquilibratedCholesky, EquilibratedLu, LowRankWoodbury, Lu,
    Mat, Par, Workspace, blas,
};

use crate::bench::Baseline;
use crate::data::{
    col_to_faer_mat, gen_col, gen_dense, gen_invertible, gen_spd, ls_to_faer,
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
    run_lu_variants(runner)?;
    run_woodbury_variants(runner)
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
