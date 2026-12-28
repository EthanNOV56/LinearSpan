//! Oracle and benchmark coverage for `ColPivQr`, `UnpivotedQr`, `SmallQr`,
//! `GivensQrState`, `WeightedMgsBasis`, `SymEig`, `GenSymEig`, `ThinSvd`,
//! `RealSchur` helpers, matrix equations, and `solve_symmetric_toeplitz`.

use std::hint::black_box;

use faer::Side;
use faer::linalg::solvers::{DenseSolveCore, Solve, SolveLstsq};
use linearspan::{
    Col, ColPivQr, ColPivQrBuffer, GenSymEig, GivensQrState, IndicatorSubspace, Mat, MatRef, Par,
    RealSchur, SmallQr, SymEig, SymEigBuffer, ThinSvd, ThinSvdBuffer, UnpivotedQr,
    UnpivotedQrBuffer, WeightedMgsBasis, WeightedOrthogonalProjector,
    WeightedOrthogonalProjectorView, Workspace, WorkspaceFrame, blas, givens_qr_merge_in_place,
    givens_qr_update_row_in_place, khatri_rao, khatri_rao_into, kronecker, kronecker_into,
    merge_triangular_qr, merge_triangular_qr_into, orthonormal_basis, real_eigenvalues,
    scale_upper_col_pow2_in_place, solve_discrete_lyapunov_into, solve_symmetric_toeplitz,
    update_triangular_qr_panel_in_place, weighted_mgs_project, woodbury_update,
};

use crate::bench::Baseline;
use crate::data::{
    col_to_faer_mat, gen_col, gen_contractive, gen_dense, gen_invertible, gen_spd,
    gen_spd_toeplitz_first_col, gen_symmetric, ls_to_faer, ortho_err, rel_frob_diff_ls,
    rel_frob_diff_ls_vs_faer, rel_vec_diff,
};
use crate::timing::pair;

use super::{CovRunner, DENSE_TOL, check_sym, check_tol, col_from_faer, rel_scalar};

#[allow(
    clippy::too_many_arguments,
    reason = "typed oracle helper checks all six numerical methods on WeightedOrthogonalProjectorView"
)]
fn verify_projector_view(
    view: &WeightedOrthogonalProjectorView<'_>,
    y: &[f64],
    y_mat: MatRef<'_, f64>,
    ex_res_y: &[f64],
    ex_res_ym: faer::MatRef<'_, f64>,
    ws_vec: &mut Workspace,
    ws_mat: &mut Workspace,
    mut rem: WorkspaceFrame<'_>,
) -> Result<f64, String> {
    let (m, k) = y_mat.shape();
    let vp1 = view.project(y).map_err(|e| e.to_string())?;
    let mut vp2 = y.to_vec();
    view.project_in_place(&mut vp2, ws_vec)
        .map_err(|e| e.to_string())?;
    let mut vp3 = y.to_vec();
    view.project_in_place_with_frame(&mut vp3, rem.reborrow())
        .map_err(|e| e.to_string())?;
    let vpm1 = view.project_mat(y_mat).map_err(|e| e.to_string())?;
    let mut vpm2 = Mat::zeros(m, k);
    view.project_mat_into(y_mat, vpm2.as_mut(), ws_mat)
        .map_err(|e| e.to_string())?;
    let mut vpm3 = Mat::zeros(m, k);
    view.project_mat_into_with_frame(y_mat, vpm3.as_mut(), rem.reborrow())
        .map_err(|e| e.to_string())?;
    let mut vpm4 = y_mat.to_owned_mat();
    view.project_mat_in_place(vpm4.as_mut(), ws_mat)
        .map_err(|e| e.to_string())?;
    let mut vpm5 = y_mat.to_owned_mat();
    view.project_mat_in_place_with_frame(vpm5.as_mut(), rem.reborrow())
        .map_err(|e| e.to_string())?;
    Ok(rel_vec_diff(vp1.as_slice(), ex_res_y)
        .max(rel_vec_diff(&vp2, ex_res_y))
        .max(rel_vec_diff(&vp3, ex_res_y))
        .max(rel_frob_diff_ls_vs_faer(vpm1.as_ref(), ex_res_ym))
        .max(rel_frob_diff_ls_vs_faer(vpm2.as_ref(), ex_res_ym))
        .max(rel_frob_diff_ls_vs_faer(vpm3.as_ref(), ex_res_ym))
        .max(rel_frob_diff_ls_vs_faer(vpm4.as_ref(), ex_res_ym))
        .max(rel_frob_diff_ls_vs_faer(vpm5.as_ref(), ex_res_ym)))
}

fn run_qr_and_mgs(runner: &mut CovRunner) -> Result<(), String> {
    let (m, p, k) = (48, 12, 4);
    let x = gen_dense(m, p, 7301);
    let y = gen_col(m, 7302);
    let y_mat = gen_dense(m, k, 7303);
    let left = gen_col(p, 7304);
    let right = gen_col(p, 7305);
    let contrasts = gen_dense(p, k, 7306);

    let x_f = ls_to_faer(x.as_ref());
    let y_f = col_to_faer_mat(y.as_slice());
    let y_mat_f = ls_to_faer(y_mat.as_ref());
    let cpqr_f = x_f.col_piv_qr();
    let beta_f = col_from_faer(&cpqr_f.solve_lstsq(&y_f));
    let beta_mat_f = cpqr_f.solve_lstsq(&y_mat_f);
    let xtx_inv_f = (x_f.transpose() * &x_f)
        .llt(Side::Lower)
        .map_err(|e| format!("xtx llt: {e:?}"))?
        .inverse();

    let mut ws = Workspace::new();
    let mut cp_buf = ColPivQrBuffer::default();
    let qr1 = ColPivQr::factor(x.as_ref()).map_err(|e| e.to_string())?;
    let qr2 = ColPivQr::factor_with_tol(x.as_ref(), 1e-12).map_err(|e| e.to_string())?;
    let qr3 = ColPivQr::factor_with_tol_and_par(x.as_ref(), 1e-12, Par::Seq)
        .map_err(|e| e.to_string())?;
    let qr4 = ColPivQr::factor_equilibrated(x.as_ref()).map_err(|e| e.to_string())?;
    let qr5 =
        ColPivQr::factor_equilibrated_with_tol(x.as_ref(), 1e-12).map_err(|e| e.to_string())?;
    let qr6 =
        ColPivQr::factor_equilibrated_with_par(x.as_ref(), Par::Seq).map_err(|e| e.to_string())?;
    let qr7 = ColPivQr::factor_equilibrated_with_tol_and_par(x.as_ref(), 1e-12, Par::Seq)
        .map_err(|e| e.to_string())?;
    let qr8_b = ColPivQr::factor_into(x.as_ref(), None, Par::Seq, &mut cp_buf, &mut ws)
        .map_err(|e| e.to_string())?
        .solve_ls(y.as_ref())
        .map_err(|e| e.to_string())?;
    let qr9_b =
        ColPivQr::factor_equilibrated_into(x.as_ref(), None, Par::Seq, &mut cp_buf, &mut ws)
            .map_err(|e| e.to_string())?
            .solve_ls(y.as_ref())
            .map_err(|e| e.to_string())?;

    let mut b_in = Col::zeros(p);
    qr1.solve_ls_into(y.as_ref(), b_in.as_mut(), &mut ws)
        .map_err(|e| e.to_string())?;
    let b_mat = qr2
        .solve_ls_mat(y_mat.as_ref())
        .map_err(|e| e.to_string())?;
    let mut b_mat_in = Mat::zeros(p, k);
    qr3.solve_ls_mat_into(y_mat.as_ref(), b_mat_in.as_mut(), Par::Seq, &mut ws)
        .map_err(|e| e.to_string())?;
    let xtx_p = qr4.xtx_pinv().map_err(|e| e.to_string())?;
    let mut xtx_p_in = Mat::zeros(p, p);
    qr5.xtx_pinv_into(xtx_p_in.as_mut(), Par::Seq, &mut ws)
        .map_err(|e| e.to_string())?;
    check_sym("ColPivQr::xtx_pinv_into", xtx_p_in.as_ref())?;
    let hat = qr4.hat_diag().map_err(|e| e.to_string())?;
    let mut hat_in = vec![0.0; m];
    qr6.hat_diag_into(&mut hat_in, Par::Seq, &mut ws)
        .map_err(|e| e.to_string())?;
    let r_inv_t = qr7.r_inv_transpose().map_err(|e| e.to_string())?;
    let r_inv_t_prod = blas::gemm(r_inv_t.as_ref().transpose(), r_inv_t.as_ref(), Par::Seq)
        .map_err(|e| e.to_string())?;
    let bil1 = qr4
        .solve_xtx_inv_bilinear(left.as_slice(), right.as_slice())
        .map_err(|e| e.to_string())?;
    let bil2 = qr4
        .solve_xtx_inv_bilinear_with_ws(left.as_slice(), right.as_slice(), &mut ws)
        .map_err(|e| e.to_string())?;
    let con1 = qr4
        .solve_x_xtx_inv_contrast(left.as_slice())
        .map_err(|e| e.to_string())?;
    let mut con_m1 = Mat::zeros(m, k);
    qr4.solve_x_xtx_inv_contrasts(contrasts.as_ref(), con_m1.as_mut())
        .map_err(|e| e.to_string())?;
    let mut con_m2 = Mat::zeros(m, k);
    qr4.solve_x_xtx_inv_contrasts_with_ws(contrasts.as_ref(), con_m2.as_mut(), Par::Seq, &mut ws)
        .map_err(|e| e.to_string())?;

    // ColPivQr compact-WY Q actions (q_cols[_into], apply_q_left[_into], apply_q_transpose_left[_into]).
    let cp_q_thin = qr1.q_cols(0..p).map_err(|e| e.to_string())?;
    let mut cp_q_in = Mat::zeros(m, p);
    qr1.q_cols_into(0..p, cp_q_in.as_mut(), &mut ws)
        .map_err(|e| e.to_string())?;
    let cp_qy = qr1
        .apply_q_left(y_mat.as_ref())
        .map_err(|e| e.to_string())?;
    let mut cp_qy_in = Mat::zeros(m, k);
    qr1.apply_q_left_into(y_mat.as_ref(), cp_qy_in.as_mut(), &mut ws)
        .map_err(|e| e.to_string())?;
    let cp_qty = qr1
        .apply_q_transpose_left(cp_qy.as_ref())
        .map_err(|e| e.to_string())?;
    let mut cp_qty_in = Mat::zeros(m, k);
    qr1.apply_q_transpose_left_into(cp_qy_in.as_ref(), cp_qty_in.as_mut(), &mut ws)
        .map_err(|e| e.to_string())?;
    let x_perm = Mat::from_fn(m, p, |i, j| x[(i, qr1.pivot_order()[j])]);
    let cp_qr_recon =
        blas::gemm(cp_q_thin.as_ref(), qr1.r_factor(), Par::Seq).map_err(|e| e.to_string())?;

    let left_f = col_to_faer_mat(left.as_slice());
    let right_f = col_to_faer_mat(right.as_slice());
    let bil_f = (left_f.transpose() * &xtx_inv_f * &right_f)[(0, 0)];
    let con1_f = col_from_faer(&(&x_f * &xtx_inv_f * &left_f));
    let conm_f = &x_f * &xtx_inv_f * ls_to_faer(contrasts.as_ref());

    let e_cpqr = rel_vec_diff(b_in.as_slice(), &beta_f)
        .max(rel_vec_diff(qr8_b.as_slice(), &beta_f))
        .max(rel_vec_diff(qr9_b.as_slice(), &beta_f))
        .max(rel_frob_diff_ls_vs_faer(
            b_mat.as_ref(),
            beta_mat_f.as_ref(),
        ))
        .max(rel_frob_diff_ls_vs_faer(
            b_mat_in.as_ref(),
            beta_mat_f.as_ref(),
        ))
        .max(rel_frob_diff_ls_vs_faer(xtx_p.as_ref(), xtx_inv_f.as_ref()))
        .max(rel_frob_diff_ls_vs_faer(
            xtx_p_in.as_ref(),
            xtx_inv_f.as_ref(),
        ))
        .max(rel_vec_diff(&hat, &hat_in))
        .max(rel_frob_diff_ls_vs_faer(
            r_inv_t_prod.as_ref(),
            xtx_inv_f.as_ref(),
        ))
        .max(rel_scalar(bil1, bil_f))
        .max(rel_scalar(bil2, bil_f))
        .max(rel_vec_diff(&con1, &con1_f))
        .max(rel_frob_diff_ls_vs_faer(con_m1.as_ref(), conm_f.as_ref()))
        .max(rel_frob_diff_ls_vs_faer(con_m2.as_ref(), conm_f.as_ref()))
        .max(ortho_err(cp_q_thin.as_ref())?)
        .max(rel_frob_diff_ls(cp_q_in.as_ref(), cp_q_thin.as_ref()))
        .max(rel_frob_diff_ls(cp_qr_recon.as_ref(), x_perm.as_ref()))
        .max(rel_frob_diff_ls(cp_qy_in.as_ref(), cp_qy.as_ref()))
        .max(rel_frob_diff_ls(cp_qty.as_ref(), y_mat.as_ref()))
        .max(rel_frob_diff_ls(cp_qty_in.as_ref(), y_mat.as_ref()));

    // UnpivotedQr::factor_into & q_cols_into.
    let mut uq_buf = UnpivotedQrBuffer::default();
    let uq_owned = UnpivotedQr::factor(x.as_ref()).map_err(|e| e.to_string())?;
    let q_owned = uq_owned.q_cols(0..p).map_err(|e| e.to_string())?;
    let uq_ref = UnpivotedQr::factor_into(x.as_ref(), Par::Seq, &mut uq_buf, &mut ws)
        .map_err(|e| e.to_string())?;
    let mut q_in = Mat::zeros(m, p);
    uq_ref
        .q_cols_into(0..p, q_in.as_mut(), &mut ws)
        .map_err(|e| e.to_string())?;
    let mut q_rhs = y_mat.clone();
    uq_ref
        .apply_q_left_in_place(q_rhs.as_mut(), &mut ws)
        .map_err(|e| e.to_string())?;
    uq_ref
        .apply_q_transpose_left_in_place(q_rhs.as_mut(), &mut ws)
        .map_err(|e| e.to_string())?;
    let e_uqr_base = rel_frob_diff_ls(q_in.as_ref(), q_owned.as_ref())
        .max(ortho_err(q_in.as_ref())?)
        .max(rel_frob_diff_ls(q_rhs.as_ref(), y_mat.as_ref()));

    // Blocked *tpqrt triangular QR merge & triangular+panel update.
    let x_half1 = x.as_ref().subrows(0, m / 2).map_err(|e| e.to_string())?;
    let x_half2 = x
        .as_ref()
        .subrows(m / 2, m - m / 2)
        .map_err(|e| e.to_string())?;
    let r_h1 = UnpivotedQr::factor(x_half1)
        .map_err(|e| e.to_string())?
        .r_factor()
        .to_owned_mat();
    let r_h2 = UnpivotedQr::factor(x_half2)
        .map_err(|e| e.to_string())?
        .r_factor()
        .to_owned_mat();
    let r_merged_owned =
        merge_triangular_qr(r_h1.as_ref(), r_h2.as_ref()).map_err(|e| e.to_string())?;
    let mut r_merged_into = Mat::zeros(p, p);
    merge_triangular_qr_into(
        r_h1.as_ref(),
        r_h2.as_ref(),
        r_merged_into.as_mut(),
        &mut ws,
    )
    .map_err(|e| e.to_string())?;
    let mut r_panel_upd = r_h1.clone();
    update_triangular_qr_panel_in_place(r_panel_upd.as_mut(), x_half2, &mut ws)
        .map_err(|e| e.to_string())?;
    let gram_merged = blas::gemm(
        r_merged_owned.as_ref().transpose(),
        r_merged_owned.as_ref(),
        Par::Seq,
    )
    .map_err(|e| e.to_string())?;
    let gram_panel = blas::gemm(
        r_panel_upd.as_ref().transpose(),
        r_panel_upd.as_ref(),
        Par::Seq,
    )
    .map_err(|e| e.to_string())?;
    let xtx_ls =
        blas::gemm(x.as_ref().transpose(), x.as_ref(), Par::Seq).map_err(|e| e.to_string())?;
    let e_uqr = e_uqr_base
        .max(rel_frob_diff_ls(
            r_merged_into.as_ref(),
            r_merged_owned.as_ref(),
        ))
        .max(rel_frob_diff_ls(gram_merged.as_ref(), xtx_ls.as_ref()))
        .max(rel_frob_diff_ls(gram_panel.as_ref(), xtx_ls.as_ref()));

    // SmallQr::solve_ls_into_from_factor, solve_ls_into_with_frame & solve_ls_mat_into.
    let sqr = SmallQr::factor(x.as_ref(), 1e-12).map_err(|e| e.to_string())?;
    let mut sb_col = Col::zeros(p);
    sqr.solve_ls_into_from_factor(y.as_ref(), sb_col.as_mut(), &mut ws)
        .map_err(|e| e.to_string())?;
    let sqr_frame_bytes = SmallQr::solve_ls_workspace_bytes(m, p).map_err(|e| e.to_string())?;
    let mut sb_frame = Col::zeros(p);
    {
        let frame = ws.try_scope(sqr_frame_bytes).map_err(|e| e.to_string())?;
        SmallQr::solve_ls_into_with_frame(x.as_ref(), y.as_ref(), 1e-12, sb_frame.as_mut(), frame)
            .map_err(|e| e.to_string())?;
    }
    let mut sb_mat = Mat::zeros(p, k);
    SmallQr::solve_ls_mat_into(x.as_ref(), y_mat.as_ref(), 1e-12, sb_mat.as_mut(), &mut ws)
        .map_err(|e| e.to_string())?;
    let e_sqr = rel_vec_diff(sb_col.as_slice(), &beta_f)
        .max(rel_vec_diff(sb_frame.as_slice(), &beta_f))
        .max(rel_frob_diff_ls_vs_faer(
            sb_mat.as_ref(),
            beta_mat_f.as_ref(),
        ));

    // GivensQrState + givens_qr_{update_row,merge}_in_place + scale_upper_col_pow2_in_place.
    let mut gs1 = GivensQrState::new(p).map_err(|e| e.to_string())?;
    let mut gs2 = GivensQrState::new(p).map_err(|e| e.to_string())?;
    let mut row_buf = vec![0.0; p];
    for i in 0..m / 2 {
        for j in 0..p {
            row_buf[j] = x[(i, j)];
        }
        gs1.push_row(&row_buf, y[i]).map_err(|e| e.to_string())?;
    }
    for i in m / 2..m {
        for j in 0..p {
            row_buf[j] = x[(i, j)];
        }
        gs2.push_weighted_row(&row_buf, y[i], 1.0)
            .map_err(|e| e.to_string())?;
    }
    let gs_merged = gs1.merge(&gs2).map_err(|e| e.to_string())?;
    gs1.merge_in_place(&gs2).map_err(|e| e.to_string())?;
    let g_beta1 = gs_merged.solve_ls(1e-12).map_err(|e| e.to_string())?;
    let mut g_beta2 = Col::zeros(p);
    gs1.solve_ls_into(1e-12, g_beta2.as_mut())
        .map_err(|e| e.to_string())?;

    let mut r_up1 = Mat::zeros(p, p);
    let mut r_up2 = Mat::zeros(p, p);
    let mut g_scratch = vec![0.0; p];
    for i in 0..m / 2 {
        for j in 0..p {
            row_buf[j] = x[(i, j)];
        }
        givens_qr_update_row_in_place(r_up1.as_mut(), &row_buf, &mut g_scratch)
            .map_err(|e| e.to_string())?;
    }
    for i in m / 2..m {
        for j in 0..p {
            row_buf[j] = x[(i, j)];
        }
        givens_qr_update_row_in_place(r_up2.as_mut(), &row_buf, &mut g_scratch)
            .map_err(|e| e.to_string())?;
    }
    givens_qr_merge_in_place(r_up1.as_mut(), r_up2.as_ref(), &mut g_scratch)
        .map_err(|e| e.to_string())?;
    let mut r_scaled = r_up1.clone();
    scale_upper_col_pow2_in_place(r_scaled.as_mut(), 0, 2).map_err(|e| e.to_string())?;
    scale_upper_col_pow2_in_place(r_scaled.as_mut(), 0, -2).map_err(|e| e.to_string())?;
    let rtr = blas::gemm(r_up1.as_ref().transpose(), r_up1.as_ref(), Par::Seq)
        .map_err(|e| e.to_string())?;
    let xtx_f = x_f.transpose() * &x_f;
    let e_giv = rel_vec_diff(g_beta1.as_slice(), &beta_f)
        .max(rel_vec_diff(g_beta2.as_slice(), &beta_f))
        .max(rel_frob_diff_ls_vs_faer(rtr.as_ref(), xtx_f.as_ref()))
        .max(rel_frob_diff_ls(r_scaled.as_ref(), r_up1.as_ref()));

    // WeightedMgsBasis + weighted_mgs_project + orthonormal_basis.
    let weights: Vec<f64> = (0..m).map(|i| 0.5 + (i % 5) as f64 * 0.25).collect();
    let mgs =
        WeightedMgsBasis::build(x.as_ref(), Some(&weights), 1e-12).map_err(|e| e.to_string())?;
    let mgs_fr = WeightedMgsBasis::build_full_rank(x.as_ref(), Some(&weights), 1e-12)
        .map_err(|e| e.to_string())?;
    let r_mgs1 = mgs_fr
        .project_residual(y.as_slice())
        .map_err(|e| e.to_string())?;
    let mut r_mgs2 = vec![0.0; m];
    mgs.project_residual_into(y.as_slice(), &mut r_mgs2)
        .map_err(|e| e.to_string())?;
    let mut r_mgs3 = y.as_slice().to_vec();
    mgs.project_residual_in_place(&mut r_mgs3)
        .map_err(|e| e.to_string())?;
    let r_mgs4 = weighted_mgs_project(x.as_ref(), Some(&weights), y.as_slice(), 1e-12)
        .map_err(|e| e.to_string())?;
    let ob = orthonormal_basis(x.as_ref(), 1e-12).map_err(|e| e.to_string())?;

    let sw: Vec<f64> = weights.iter().map(|&w| w.sqrt()).collect();
    let sw_x = faer::Mat::from_fn(m, p, |i, j| sw[i] * x[(i, j)]);
    let sw_y = faer::Mat::from_fn(m, 1, |i, _| sw[i] * y[i]);
    let w_beta = sw_x.col_piv_qr().solve_lstsq(&sw_y);
    let w_fit = &sw_x * &w_beta;
    let w_res_ref: Vec<f64> = (0..m)
        .map(|i| (sw_y[(i, 0)] - w_fit[(i, 0)]) / sw[i])
        .collect();

    let e_mgs = rel_vec_diff(r_mgs1.as_slice(), &w_res_ref)
        .max(rel_vec_diff(&r_mgs2, &w_res_ref))
        .max(rel_vec_diff(&r_mgs3, &w_res_ref))
        .max(rel_vec_diff(r_mgs4.as_slice(), &w_res_ref))
        .max(ortho_err(ob.as_ref())?);

    // WeightedOrthogonalProjector + WeightedOrthogonalProjectorView + IndicatorSubspace (`#36`, `#46`).
    let n_blocks = 6_usize;
    let block_ids: Vec<usize> = (0..m).map(|i| (i * 5 + 1) % n_blocks).collect();
    let wop = WeightedOrthogonalProjector::build(
        m,
        IndicatorSubspace::Partition {
            block_ids: &block_ids,
            num_blocks: n_blocks,
        },
        Some(&weights),
        x.as_ref(),
        None,
    )
    .map_err(|e| e.to_string())?;
    let wop_fr = WeightedOrthogonalProjector::build_full_rank(
        m,
        IndicatorSubspace::Partition {
            block_ids: &block_ids,
            num_blocks: n_blocks,
        },
        Some(&weights),
        x.as_ref(),
        None,
    )
    .map_err(|e| e.to_string())?;
    let r_wop1 = wop.project(y.as_slice()).map_err(|e| e.to_string())?;
    let mut r_wop2 = y.as_slice().to_vec();
    let mut wop_ws =
        Workspace::with_capacity_bytes(wop.workspace_bytes()).map_err(|e| e.to_string())?;
    wop.project_in_place(&mut r_wop2, &mut wop_ws)
        .map_err(|e| e.to_string())?;
    let mut r_wop3 = y.as_slice().to_vec();
    wop_fr
        .project_in_place_with_frame(&mut r_wop3, wop_ws.scope())
        .map_err(|e| e.to_string())?;
    let rm_wop1 = wop.project_mat(y_mat.as_ref()).map_err(|e| e.to_string())?;
    let mut rm_wop2 = Mat::zeros(m, k);
    let mut wop_mws = Workspace::with_capacity_bytes(
        wop.project_mat_workspace_bytes(k)
            .map_err(|e| e.to_string())?,
    )
    .map_err(|e| e.to_string())?;
    wop.project_mat_into(y_mat.as_ref(), rm_wop2.as_mut(), &mut wop_mws)
        .map_err(|e| e.to_string())?;
    let mut rm_wop3 = Mat::zeros(m, k);
    wop_fr
        .project_mat_into_with_frame(y_mat.as_ref(), rm_wop3.as_mut(), wop_mws.scope())
        .map_err(|e| e.to_string())?;
    let mut rm_wop4 = y_mat.clone();
    wop.project_mat_in_place(rm_wop4.as_mut(), &mut wop_mws)
        .map_err(|e| e.to_string())?;
    let mut rm_wop5 = y_mat.clone();
    wop_fr
        .project_mat_in_place_with_frame(rm_wop5.as_mut(), wop_mws.scope())
        .map_err(|e| e.to_string())?;

    let sw_ex = faer::Mat::from_fn(m, n_blocks + p, |i, j| {
        if j < n_blocks {
            if block_ids[i] == j { sw[i] } else { 0.0 }
        } else {
            sw[i] * x[(i, j - n_blocks)]
        }
    });
    let sw_ymat = faer::Mat::from_fn(m, k, |i, j| sw[i] * y_mat[(i, j)]);
    let ex_cpqr = sw_ex.col_piv_qr();
    let ex_fit_y = &sw_ex * ex_cpqr.solve_lstsq(&sw_y);
    let ex_res_y: Vec<f64> = (0..m)
        .map(|i| (sw_y[(i, 0)] - ex_fit_y[(i, 0)]) / sw[i])
        .collect();
    let ex_fit_ym = &sw_ex * ex_cpqr.solve_lstsq(&sw_ymat);
    let ex_res_ym = faer::Mat::from_fn(m, k, |i, j| (sw_ymat[(i, j)] - ex_fit_ym[(i, j)]) / sw[i]);

    let wop_view_bytes = WeightedOrthogonalProjector::build_workspace_bytes(m, n_blocks, p)
        .map_err(|e| e.to_string())?
        + WeightedOrthogonalProjector::mat_project_workspace_bytes(m, p, k)
            .map_err(|e| e.to_string())?
        + WeightedOrthogonalProjector::project_workspace_bytes(p).map_err(|e| e.to_string())?;
    let mut ws_view = Workspace::with_capacity_bytes(wop_view_bytes).map_err(|e| e.to_string())?;
    let e_view1 = {
        let (wop_v, rem) = WeightedOrthogonalProjector::build_into(
            m,
            IndicatorSubspace::Partition {
                block_ids: &block_ids,
                num_blocks: n_blocks,
            },
            Some(&weights),
            x.as_ref(),
            None,
            ws_view.scope(),
        )
        .map_err(|e| e.to_string())?;
        verify_projector_view(
            &wop_v,
            y.as_slice(),
            y_mat.as_ref(),
            &ex_res_y,
            ex_res_ym.as_ref(),
            &mut wop_ws,
            &mut wop_mws,
            rem,
        )?
    };
    let e_view2 = {
        let (wop_vfr, rem_fr) = WeightedOrthogonalProjector::build_full_rank_into(
            m,
            IndicatorSubspace::Partition {
                block_ids: &block_ids,
                num_blocks: n_blocks,
            },
            Some(&weights),
            x.as_ref(),
            None,
            ws_view.scope(),
        )
        .map_err(|e| e.to_string())?;
        verify_projector_view(
            &wop_vfr,
            y.as_slice(),
            y_mat.as_ref(),
            &ex_res_y,
            ex_res_ym.as_ref(),
            &mut wop_ws,
            &mut wop_mws,
            rem_fr,
        )?
    };

    let e_wop = rel_vec_diff(r_wop1.as_slice(), &ex_res_y)
        .max(rel_vec_diff(&r_wop2, &ex_res_y))
        .max(rel_vec_diff(&r_wop3, &ex_res_y))
        .max(rel_frob_diff_ls_vs_faer(
            rm_wop1.as_ref(),
            ex_res_ym.as_ref(),
        ))
        .max(rel_frob_diff_ls_vs_faer(
            rm_wop2.as_ref(),
            ex_res_ym.as_ref(),
        ))
        .max(rel_frob_diff_ls_vs_faer(
            rm_wop3.as_ref(),
            ex_res_ym.as_ref(),
        ))
        .max(rel_frob_diff_ls_vs_faer(
            rm_wop4.as_ref(),
            ex_res_ym.as_ref(),
        ))
        .max(rel_frob_diff_ls_vs_faer(
            rm_wop5.as_ref(),
            ex_res_ym.as_ref(),
        ))
        .max(e_view1)
        .max(e_view2);

    let max_err = e_cpqr
        .max(e_uqr)
        .max(e_sqr)
        .max(e_giv)
        .max(e_mgs)
        .max(e_wop);
    check_tol("QR/Givens/MGS extended", max_err, DENSE_TOL)?;
    runner.record_oracle(
        "Dense QR, GivensQrState & MGS all",
        format!(
            "cpqr={e_cpqr:.2e}, uqr={e_uqr:.2e}, sqr={e_sqr:.2e}, giv={e_giv:.2e}, mgs={e_mgs:.2e}"
        ),
        max_err,
        DENSE_TOL,
        true,
    );

    if runner.bench_enabled() {
        let (t_ls, t_f) = pair(
            1,
            6,
            4,
            || {
                let q1 = ColPivQr::factor(black_box(x.as_ref())).map_err(|e| e.to_string())?;
                let q2 = ColPivQr::factor_with_tol(black_box(x.as_ref()), 1e-12)
                    .map_err(|e| e.to_string())?;
                let q3 = ColPivQr::factor_with_tol_and_par(black_box(x.as_ref()), 1e-12, Par::Seq)
                    .map_err(|e| e.to_string())?;
                let q4 = ColPivQr::factor_equilibrated(black_box(x.as_ref()))
                    .map_err(|e| e.to_string())?;
                let q5 = ColPivQr::factor_equilibrated_with_tol(black_box(x.as_ref()), 1e-12)
                    .map_err(|e| e.to_string())?;
                let q6 = ColPivQr::factor_equilibrated_with_par(black_box(x.as_ref()), Par::Seq)
                    .map_err(|e| e.to_string())?;
                let q7 = ColPivQr::factor_equilibrated_with_tol_and_par(
                    black_box(x.as_ref()),
                    1e-12,
                    Par::Seq,
                )
                .map_err(|e| e.to_string())?;
                let _ = ColPivQr::factor_into(
                    black_box(x.as_ref()),
                    None,
                    Par::Seq,
                    &mut cp_buf,
                    &mut ws,
                )
                .map_err(|e| e.to_string())?;
                let _ = ColPivQr::factor_equilibrated_into(
                    black_box(x.as_ref()),
                    None,
                    Par::Seq,
                    &mut cp_buf,
                    &mut ws,
                )
                .map_err(|e| e.to_string())?;
                q1.solve_ls_into(black_box(y.as_ref()), b_in.as_mut(), &mut ws)
                    .map_err(|e| e.to_string())?;
                let sm = q2
                    .solve_ls_mat(black_box(y_mat.as_ref()))
                    .map_err(|e| e.to_string())?;
                q3.solve_ls_mat_into(
                    black_box(y_mat.as_ref()),
                    b_mat_in.as_mut(),
                    Par::Seq,
                    &mut ws,
                )
                .map_err(|e| e.to_string())?;
                let xp = q4.xtx_pinv().map_err(|e| e.to_string())?;
                q5.xtx_pinv_into(xtx_p_in.as_mut(), Par::Seq, &mut ws)
                    .map_err(|e| e.to_string())?;
                let hd = q4.hat_diag().map_err(|e| e.to_string())?;
                q6.hat_diag_into(&mut hat_in, Par::Seq, &mut ws)
                    .map_err(|e| e.to_string())?;
                let ri = q7.r_inv_transpose().map_err(|e| e.to_string())?;
                let bl1 = q4
                    .solve_xtx_inv_bilinear(left.as_slice(), right.as_slice())
                    .map_err(|e| e.to_string())?;
                let bl2 = q4
                    .solve_xtx_inv_bilinear_with_ws(left.as_slice(), right.as_slice(), &mut ws)
                    .map_err(|e| e.to_string())?;
                let c1 = q4
                    .solve_x_xtx_inv_contrast(left.as_slice())
                    .map_err(|e| e.to_string())?;
                q4.solve_x_xtx_inv_contrasts(contrasts.as_ref(), con_m1.as_mut())
                    .map_err(|e| e.to_string())?;
                q4.solve_x_xtx_inv_contrasts_with_ws(
                    contrasts.as_ref(),
                    con_m2.as_mut(),
                    Par::Seq,
                    &mut ws,
                )
                .map_err(|e| e.to_string())?;
                let cq = q1.q_cols(0..p).map_err(|e| e.to_string())?;
                q1.q_cols_into(0..p, cp_q_in.as_mut(), &mut ws)
                    .map_err(|e| e.to_string())?;
                let cqy = q1
                    .apply_q_left(black_box(y_mat.as_ref()))
                    .map_err(|e| e.to_string())?;
                q1.apply_q_left_into(black_box(y_mat.as_ref()), cp_qy_in.as_mut(), &mut ws)
                    .map_err(|e| e.to_string())?;
                let cqty = q1
                    .apply_q_transpose_left(black_box(y_mat.as_ref()))
                    .map_err(|e| e.to_string())?;
                q1.apply_q_transpose_left_into(
                    black_box(y_mat.as_ref()),
                    cp_qty_in.as_mut(),
                    &mut ws,
                )
                .map_err(|e| e.to_string())?;
                black_box((
                    sm, xp, hd, ri, bl1, bl2, c1, cq, cqy, cqty, &b_in, &b_mat_in, &con_m1,
                    &con_m2, &cp_q_in, &cp_qy_in, &cp_qty_in,
                ));
                Ok(())
            },
            || {
                let f = x_f.col_piv_qr();
                let s = f.solve_lstsq(&y_mat_f);
                black_box(s);
                Ok(())
            },
        )?;
        runner.record_bench(
            "dense ColPivQr all methods 48x12",
            t_ls,
            t_f,
            Baseline::Faer,
        );

        let (t_ls, t_f) = pair(
            1,
            6,
            6,
            || {
                let u0 = UnpivotedQr::factor(black_box(x.as_ref())).map_err(|e| e.to_string())?;
                let qc = u0.q_cols(0..p).map_err(|e| e.to_string())?;
                let u1 =
                    UnpivotedQr::factor_into(black_box(x.as_ref()), Par::Seq, &mut uq_buf, &mut ws)
                        .map_err(|e| e.to_string())?;
                u1.q_cols_into(0..p, q_in.as_mut(), &mut ws)
                    .map_err(|e| e.to_string())?;
                q_rhs
                    .as_mut()
                    .copy_from(y_mat.as_ref())
                    .map_err(|e| e.to_string())?;
                u1.apply_q_left_in_place(q_rhs.as_mut(), &mut ws)
                    .map_err(|e| e.to_string())?;
                u1.apply_q_transpose_left_in_place(q_rhs.as_mut(), &mut ws)
                    .map_err(|e| e.to_string())?;
                sqr.solve_ls_into_from_factor(black_box(y.as_ref()), sb_col.as_mut(), &mut ws)
                    .map_err(|e| e.to_string())?;
                {
                    let frame = ws.try_scope(sqr_frame_bytes).map_err(|e| e.to_string())?;
                    SmallQr::solve_ls_into_with_frame(
                        black_box(x.as_ref()),
                        black_box(y.as_ref()),
                        1e-12,
                        sb_frame.as_mut(),
                        frame,
                    )
                    .map_err(|e| e.to_string())?;
                }
                SmallQr::solve_ls_mat_into(
                    black_box(x.as_ref()),
                    black_box(y_mat.as_ref()),
                    1e-12,
                    sb_mat.as_mut(),
                    &mut ws,
                )
                .map_err(|e| e.to_string())?;
                let rm = merge_triangular_qr(black_box(r_h1.as_ref()), black_box(r_h2.as_ref()))
                    .map_err(|e| e.to_string())?;
                merge_triangular_qr_into(
                    black_box(r_h1.as_ref()),
                    black_box(r_h2.as_ref()),
                    r_merged_into.as_mut(),
                    &mut ws,
                )
                .map_err(|e| e.to_string())?;
                r_panel_upd
                    .as_mut()
                    .copy_from(r_h1.as_ref())
                    .map_err(|e| e.to_string())?;
                update_triangular_qr_panel_in_place(
                    r_panel_upd.as_mut(),
                    black_box(x_half2),
                    &mut ws,
                )
                .map_err(|e| e.to_string())?;
                black_box((
                    qc,
                    rm,
                    &q_in,
                    &q_rhs,
                    &sb_col,
                    &sb_frame,
                    &sb_mat,
                    &r_merged_into,
                    &r_panel_upd,
                ));
                Ok(())
            },
            || {
                let f = x_f.qr();
                let q = f.compute_thin_Q();
                let s = f.solve_lstsq(&y_mat_f);
                black_box((q, s));
                Ok(())
            },
        )?;
        runner.record_bench(
            "dense UnpivotedQr & SmallQr extra 48x12",
            t_ls,
            t_f,
            Baseline::Faer,
        );

        let (t_ls, t_f) = pair(
            1,
            6,
            6,
            || {
                let mut g1 = GivensQrState::new(p).map_err(|e| e.to_string())?;
                let mut g2 = GivensQrState::new(p).map_err(|e| e.to_string())?;
                for i in 0..m / 2 {
                    for j in 0..p {
                        row_buf[j] = x[(i, j)];
                    }
                    g1.push_row(&row_buf, y[i]).map_err(|e| e.to_string())?;
                }
                for i in m / 2..m {
                    for j in 0..p {
                        row_buf[j] = x[(i, j)];
                    }
                    g2.push_weighted_row(&row_buf, y[i], 1.0)
                        .map_err(|e| e.to_string())?;
                }
                let gm: GivensQrState = g1.merge(&g2).map_err(|e| e.to_string())?;
                g1.merge_in_place(&g2).map_err(|e| e.to_string())?;
                let gb1 = gm.solve_ls(1e-12).map_err(|e| e.to_string())?;
                g1.solve_ls_into(1e-12, g_beta2.as_mut())
                    .map_err(|e| e.to_string())?;
                r_up1.as_mut().fill(0.0);
                r_up2.as_mut().fill(0.0);
                givens_qr_update_row_in_place(r_up1.as_mut(), &row_buf, &mut g_scratch)
                    .map_err(|e| e.to_string())?;
                givens_qr_merge_in_place(r_up1.as_mut(), r_up2.as_ref(), &mut g_scratch)
                    .map_err(|e| e.to_string())?;
                scale_upper_col_pow2_in_place(r_up1.as_mut(), 0, 1).map_err(|e| e.to_string())?;
                let mb1 = WeightedMgsBasis::build(black_box(x.as_ref()), Some(&weights), 1e-12)
                    .map_err(|e| e.to_string())?;
                let mb2 =
                    WeightedMgsBasis::build_full_rank(black_box(x.as_ref()), Some(&weights), 1e-12)
                        .map_err(|e| e.to_string())?;
                let mr1 = mb2
                    .project_residual(y.as_slice())
                    .map_err(|e| e.to_string())?;
                mb1.project_residual_into(y.as_slice(), &mut r_mgs2)
                    .map_err(|e| e.to_string())?;
                r_mgs3.copy_from_slice(y.as_slice());
                mb1.project_residual_in_place(&mut r_mgs3)
                    .map_err(|e| e.to_string())?;
                let mr4 = weighted_mgs_project(
                    black_box(x.as_ref()),
                    Some(&weights),
                    y.as_slice(),
                    1e-12,
                )
                .map_err(|e| e.to_string())?;
                let ob1 =
                    orthonormal_basis(black_box(x.as_ref()), 1e-12).map_err(|e| e.to_string())?;
                black_box((gb1, mr1, mr4, ob1, &g_beta2, &r_up1, &r_mgs2, &r_mgs3));
                Ok(())
            },
            || {
                let f = sw_x.col_piv_qr();
                let s = f.solve_lstsq(&sw_y);
                let q = x_f.qr().compute_thin_Q();
                black_box((s, q));
                Ok(())
            },
        )?;
        runner.record_bench("dense GivensQrState & MGS 48x12", t_ls, t_f, Baseline::Faer);

        let (t_ls, t_f) = pair(
            1,
            6,
            4,
            || {
                let p0 = WeightedOrthogonalProjector::build(
                    m,
                    IndicatorSubspace::Partition {
                        block_ids: &block_ids,
                        num_blocks: n_blocks,
                    },
                    Some(&weights),
                    black_box(x.as_ref()),
                    None,
                )
                .map_err(|e| e.to_string())?;
                let p_fr = WeightedOrthogonalProjector::build_full_rank(
                    m,
                    IndicatorSubspace::Partition {
                        block_ids: &block_ids,
                        num_blocks: n_blocks,
                    },
                    Some(&weights),
                    black_box(x.as_ref()),
                    None,
                )
                .map_err(|e| e.to_string())?;
                let pr1 = p0
                    .project(black_box(y.as_slice()))
                    .map_err(|e| e.to_string())?;
                r_wop2.copy_from_slice(y.as_slice());
                p0.project_in_place(&mut r_wop2, &mut wop_ws)
                    .map_err(|e| e.to_string())?;
                r_wop3.copy_from_slice(y.as_slice());
                p_fr.project_in_place_with_frame(&mut r_wop3, wop_ws.scope())
                    .map_err(|e| e.to_string())?;
                let prm = p0
                    .project_mat(black_box(y_mat.as_ref()))
                    .map_err(|e| e.to_string())?;
                p0.project_mat_into(black_box(y_mat.as_ref()), rm_wop2.as_mut(), &mut wop_mws)
                    .map_err(|e| e.to_string())?;
                p_fr.project_mat_into_with_frame(
                    black_box(y_mat.as_ref()),
                    rm_wop3.as_mut(),
                    wop_mws.scope(),
                )
                .map_err(|e| e.to_string())?;
                rm_wop4
                    .as_mut()
                    .copy_from(y_mat.as_ref())
                    .map_err(|e| e.to_string())?;
                p0.project_mat_in_place(rm_wop4.as_mut(), &mut wop_mws)
                    .map_err(|e| e.to_string())?;
                rm_wop5
                    .as_mut()
                    .copy_from(y_mat.as_ref())
                    .map_err(|e| e.to_string())?;
                p_fr.project_mat_in_place_with_frame(rm_wop5.as_mut(), wop_mws.scope())
                    .map_err(|e| e.to_string())?;
                {
                    let (pv1, mut rem1) = WeightedOrthogonalProjector::build_into(
                        m,
                        IndicatorSubspace::Partition {
                            block_ids: &block_ids,
                            num_blocks: n_blocks,
                        },
                        Some(&weights),
                        black_box(x.as_ref()),
                        None,
                        ws_view.scope(),
                    )
                    .map_err(|e| e.to_string())?;
                    let view_ref: &WeightedOrthogonalProjectorView<'_> = &pv1;
                    let vp1 = view_ref
                        .project(black_box(y.as_slice()))
                        .map_err(|e| e.to_string())?;
                    r_wop2.copy_from_slice(y.as_slice());
                    view_ref
                        .project_in_place(&mut r_wop2, &mut wop_ws)
                        .map_err(|e| e.to_string())?;
                    r_wop3.copy_from_slice(y.as_slice());
                    view_ref
                        .project_in_place_with_frame(&mut r_wop3, rem1.reborrow())
                        .map_err(|e| e.to_string())?;
                    let vpm = view_ref
                        .project_mat(black_box(y_mat.as_ref()))
                        .map_err(|e| e.to_string())?;
                    view_ref
                        .project_mat_into(black_box(y_mat.as_ref()), rm_wop2.as_mut(), &mut wop_mws)
                        .map_err(|e| e.to_string())?;
                    view_ref
                        .project_mat_into_with_frame(
                            black_box(y_mat.as_ref()),
                            rm_wop3.as_mut(),
                            rem1.reborrow(),
                        )
                        .map_err(|e| e.to_string())?;
                    rm_wop4
                        .as_mut()
                        .copy_from(y_mat.as_ref())
                        .map_err(|e| e.to_string())?;
                    view_ref
                        .project_mat_in_place(rm_wop4.as_mut(), &mut wop_mws)
                        .map_err(|e| e.to_string())?;
                    rm_wop5
                        .as_mut()
                        .copy_from(y_mat.as_ref())
                        .map_err(|e| e.to_string())?;
                    view_ref
                        .project_mat_in_place_with_frame(rm_wop5.as_mut(), rem1.reborrow())
                        .map_err(|e| e.to_string())?;
                    black_box((
                        pr1, prm, vp1, vpm, &r_wop2, &r_wop3, &rm_wop2, &rm_wop3, &rm_wop4,
                        &rm_wop5,
                    ));
                }
                {
                    let (pv2, mut rem2) = WeightedOrthogonalProjector::build_full_rank_into(
                        m,
                        IndicatorSubspace::Partition {
                            block_ids: &block_ids,
                            num_blocks: n_blocks,
                        },
                        Some(&weights),
                        black_box(x.as_ref()),
                        None,
                        ws_view.scope(),
                    )
                    .map_err(|e| e.to_string())?;
                    r_wop3.copy_from_slice(y.as_slice());
                    pv2.project_in_place_with_frame(&mut r_wop3, rem2.reborrow())
                        .map_err(|e| e.to_string())?;
                    black_box(&r_wop3);
                }
                Ok(())
            },
            || {
                let f = sw_ex.col_piv_qr();
                let s1 = f.solve_lstsq(&sw_y);
                let sm = f.solve_lstsq(&sw_ymat);
                black_box((s1, sm));
                Ok(())
            },
        )?;
        runner.record_bench(
            "dense WeightedOrthogonalProjector 48x(6+12)",
            t_ls,
            t_f,
            Baseline::Faer,
        );
    }
    Ok(())
}

fn run_spectral_svd_and_eqs(runner: &mut CovRunner) -> Result<(), String> {
    let n = 32;
    let k = 4;
    let spd = gen_spd(n, 7320);
    let sym = gen_symmetric(n, 7321);
    let rect = gen_dense(40, 24, 7322);
    let rhs_rect = gen_col(40, 7323);
    let rhs_mat = gen_dense(40, k, 7324);

    let spd_f = ls_to_faer(spd.as_ref());
    let sym_f = ls_to_faer(sym.as_ref());
    let rect_f = ls_to_faer(rect.as_ref());
    let eig_spd_f = spd_f
        .self_adjoint_eigen(Side::Lower)
        .map_err(|e| format!("faer eig: {e:?}"))?;
    let eig_sym_f = sym_f
        .self_adjoint_eigen(Side::Lower)
        .map_err(|e| format!("faer eig sym: {e:?}"))?;

    let mut ws = Workspace::new();
    let mut eig_buf = SymEigBuffer::default();
    let e_spd = SymEig::factor(spd.as_ref()).map_err(|e| e.to_string())?;
    let e_in = SymEig::factor_into(sym.as_ref(), Par::Seq, &mut eig_buf, &mut ws)
        .map_err(|e| e.to_string())?;
    let ev_only1 = SymEig::eigenvalues_only(sym.as_ref()).map_err(|e| e.to_string())?;
    let ev_only2 =
        SymEig::eigenvalues_only_with_par(sym.as_ref(), Par::Seq).map_err(|e| e.to_string())?;
    let mut ev_only3 = vec![0.0_f64; n];
    let mut ev_only4 = vec![0.0_f64; n];
    let ev_bytes =
        SymEig::eigenvalues_only_workspace_bytes(n, Par::Seq).map_err(|e| e.to_string())?;
    let mut ev_ws = Workspace::with_capacity_bytes(ev_bytes).map_err(|e| e.to_string())?;
    SymEig::eigenvalues_only_into(sym.as_ref(), &mut ev_only3, &mut ev_ws)
        .map_err(|e| e.to_string())?;
    SymEig::eigenvalues_only_into_with_par(sym.as_ref(), &mut ev_only4, Par::Seq, &mut ev_ws)
        .map_err(|e| e.to_string())?;
    let proj = e_in.project_psd(0.0).map_err(|e| e.to_string())?;
    let mut np_ip = sym.clone();
    SymEig::nearest_psd_in_place(np_ip.as_mut(), 0.0, &mut ws).map_err(|e| e.to_string())?;
    let np_rf =
        SymEig::nearest_psd_with_rel_floor(sym.as_ref(), 1e-6, 1e-3).map_err(|e| e.to_string())?;
    let mut np_rf_ip = sym.clone();
    SymEig::nearest_psd_with_rel_floor_in_place(np_rf_ip.as_mut(), 1e-6, 1e-3, &mut ws)
        .map_err(|e| e.to_string())?;
    let inv_sqrt = e_spd.inv_sqrt_psd(None).map_err(|e| e.to_string())?;
    let (psd_pi, psd_rank) = e_spd.psd_pinv_with_rank(None).map_err(|e| e.to_string())?;
    let cond = e_spd.condition_number();
    let eff_r = e_spd.effective_rank();
    let part_r = e_spd.participation_ratio();

    // Independent checks from faer eigenvalues/eigenvectors.
    let evs_spd: Vec<f64> = (0..n).map(|i| eig_spd_f.S().column_vector()[i]).collect();
    let cond_ref = evs_spd[n - 1] / evs_spd[0];
    let sum_ev: f64 = evs_spd.iter().sum();
    let sum_sq: f64 = evs_spd.iter().map(|&v| v * v).sum();
    let part_ref = (sum_ev * sum_ev) / sum_sq;
    let entropy: f64 = evs_spd
        .iter()
        .map(|&v| {
            let p = v / sum_ev;
            -p * p.ln()
        })
        .sum();
    let eff_ref = entropy.exp();

    let isq_sq =
        blas::gemm(inv_sqrt.as_ref(), inv_sqrt.as_ref(), Par::Seq).map_err(|e| e.to_string())?;
    let isq_check =
        blas::gemm(isq_sq.as_ref(), spd.as_ref(), Par::Seq).map_err(|e| e.to_string())?;
    let pi_check =
        blas::gemm(psd_pi.as_ref(), spd.as_ref(), Par::Seq).map_err(|e| e.to_string())?;
    let eye_n = Mat::identity(n, n);
    let q_sym = eig_sym_f.U();
    let proj_ref = faer::Mat::from_fn(n, n, |i, j| {
        q_sym[(i, j)] * eig_sym_f.S().column_vector()[j].max(0.0)
    }) * q_sym.transpose();

    check_sym("SymEig::project_psd", proj.as_ref())?;
    check_sym("SymEig::nearest_psd_in_place", np_ip.as_ref())?;
    check_sym("SymEig::inv_sqrt_psd", inv_sqrt.as_ref())?;
    check_sym("SymEig::psd_pinv_with_rank", psd_pi.as_ref())?;

    let evs_sym_ref = sym_f
        .self_adjoint_eigenvalues(Side::Lower)
        .map_err(|e| format!("faer eigvalsh: {e:?}"))?;
    let e_sym = rel_frob_diff_ls_vs_faer(proj.as_ref(), proj_ref.as_ref())
        .max(rel_frob_diff_ls(np_ip.as_ref(), proj.as_ref()))
        .max(rel_frob_diff_ls(np_rf_ip.as_ref(), np_rf.as_ref()))
        .max(rel_frob_diff_ls(isq_check.as_ref(), eye_n.as_ref()))
        .max(rel_frob_diff_ls(pi_check.as_ref(), eye_n.as_ref()))
        .max(rel_scalar(cond, cond_ref))
        .max(rel_scalar(part_r, part_ref))
        .max(rel_scalar(eff_r, eff_ref))
        .max(rel_vec_diff(&ev_only1, &evs_sym_ref))
        .max(rel_vec_diff(&ev_only2, &evs_sym_ref))
        .max(rel_vec_diff(&ev_only3, &evs_sym_ref))
        .max(rel_vec_diff(&ev_only4, &evs_sym_ref));

    // GenSymEig::factor.
    let ge = GenSymEig::factor(sym.as_ref(), spd.as_ref()).map_err(|e| e.to_string())?;
    let av = blas::gemm(sym.as_ref(), ge.eigenvectors(), Par::Seq).map_err(|e| e.to_string())?;
    let bv = blas::gemm(spd.as_ref(), ge.eigenvectors(), Par::Seq).map_err(|e| e.to_string())?;
    let bvl = Mat::from_fn(n, n, |i, j| bv[(i, j)] * ge.eigenvalues()[j]);
    let e_ge = rel_frob_diff_ls(av.as_ref(), bvl.as_ref());

    // ThinSvd full API.
    let mut svd_buf = ThinSvdBuffer::default();
    let svd = ThinSvd::factor_thin(rect.as_ref()).map_err(|e| e.to_string())?;
    let svd_in = ThinSvd::factor_thin_into(rect.as_ref(), Par::Seq, &mut svd_buf, &mut ws)
        .map_err(|e| e.to_string())?;
    let svd_cond = svd.condition_number();
    let s_beta1 = svd
        .solve_ls(rhs_rect.as_ref(), None)
        .map_err(|e| e.to_string())?;
    let mut s_beta2 = Col::zeros(24);
    svd_in
        .solve_ls_into(rhs_rect.as_ref(), None, s_beta2.as_mut(), &mut ws)
        .map_err(|e| e.to_string())?;
    let s_bmat1 = svd
        .solve_ls_mat(rhs_mat.as_ref(), None)
        .map_err(|e| e.to_string())?;
    let mut s_bmat2 = Mat::zeros(24, k);
    svd_in
        .solve_ls_mat_into(rhs_mat.as_ref(), None, s_bmat2.as_mut(), Par::Seq, &mut ws)
        .map_err(|e| e.to_string())?;
    let mut s_ref = Mat::zeros(24, k);
    ThinSvd::solve_ls_refined_into(
        rect.as_ref(),
        rhs_mat.as_ref(),
        None,
        s_ref.as_mut(),
        Par::Seq,
        &mut svd_buf,
        &mut ws,
    )
    .map_err(|e| e.to_string())?;
    let pi1 = svd.pinv(None).map_err(|e| e.to_string())?;
    let mut pi2 = Mat::zeros(24, 40);
    svd.pinv_into(None, pi2.as_mut(), Par::Seq, &mut ws)
        .map_err(|e| e.to_string())?;
    let sv_only1 = ThinSvd::singular_values_only(rect.as_ref()).map_err(|e| e.to_string())?;
    let sv_only2 = ThinSvd::singular_values_only_with_par(rect.as_ref(), Par::Seq)
        .map_err(|e| e.to_string())?;
    let mut sv_only3 = vec![0.0_f64; 24];
    let mut sv_only4 = vec![0.0_f64; 24];
    let sv_bytes = ThinSvd::singular_values_only_workspace_bytes(40, 24, Par::Seq)
        .map_err(|e| e.to_string())?;
    let mut sv_ws = Workspace::with_capacity_bytes(sv_bytes).map_err(|e| e.to_string())?;
    ThinSvd::singular_values_only_into(rect.as_ref(), &mut sv_only3, &mut sv_ws)
        .map_err(|e| e.to_string())?;
    ThinSvd::singular_values_only_into_with_par(rect.as_ref(), &mut sv_only4, Par::Seq, &mut sv_ws)
        .map_err(|e| e.to_string())?;

    let svd_f = rect_f.thin_svd().map_err(|e| format!("faer svd: {e:?}"))?;
    let svals_f = rect_f
        .singular_values()
        .map_err(|e| format!("faer singular_values: {e:?}"))?;
    let cond_svd_f = svd_f.S().column_vector()[0] / svd_f.S().column_vector()[23];
    let beta_svd_f = col_from_faer(
        &rect_f
            .col_piv_qr()
            .solve_lstsq(&col_to_faer_mat(rhs_rect.as_slice())),
    );
    let bmat_svd_f = rect_f
        .col_piv_qr()
        .solve_lstsq(&ls_to_faer(rhs_mat.as_ref()));
    let pi_check_svd =
        blas::gemm(pi1.as_ref(), rect.as_ref(), Par::Seq).map_err(|e| e.to_string())?;
    let eye24 = Mat::identity(24, 24);
    let e_svd = rel_scalar(svd_cond, cond_svd_f)
        .max(rel_vec_diff(s_beta1.as_slice(), &beta_svd_f))
        .max(rel_vec_diff(s_beta2.as_slice(), &beta_svd_f))
        .max(rel_frob_diff_ls_vs_faer(
            s_bmat1.as_ref(),
            bmat_svd_f.as_ref(),
        ))
        .max(rel_frob_diff_ls_vs_faer(
            s_bmat2.as_ref(),
            bmat_svd_f.as_ref(),
        ))
        .max(rel_frob_diff_ls_vs_faer(
            s_ref.as_ref(),
            bmat_svd_f.as_ref(),
        ))
        .max(rel_frob_diff_ls(pi1.as_ref(), pi2.as_ref()))
        .max(rel_frob_diff_ls(pi_check_svd.as_ref(), eye24.as_ref()))
        .max(rel_vec_diff(&sv_only1, &svals_f))
        .max(rel_vec_diff(&sv_only2, &svals_f))
        .max(rel_vec_diff(&sv_only3, &svals_f))
        .max(rel_vec_diff(&sv_only4, &svals_f));

    // Matrix equations, real_eigenvalues & solve_symmetric_toeplitz.
    let ka = gen_dense(5, 4, 7330);
    let kb = gen_dense(3, 4, 7331);
    let kron1 = kronecker(ka.as_ref(), kb.as_ref()).map_err(|e| e.to_string())?;
    let mut kron2 = Mat::zeros(15, 16);
    kronecker_into(ka.as_ref(), kb.as_ref(), kron2.as_mut()).map_err(|e| e.to_string())?;
    let kr1 = khatri_rao(ka.as_ref(), kb.as_ref()).map_err(|e| e.to_string())?;
    let mut kr2 = Mat::zeros(15, 4);
    khatri_rao_into(ka.as_ref(), kb.as_ref(), kr2.as_mut()).map_err(|e| e.to_string())?;
    let mut kron_f = faer::Mat::<f64>::zeros(15, 16);
    faer::linalg::kron::kron(
        kron_f.as_mut(),
        ls_to_faer(ka.as_ref()).as_ref(),
        ls_to_faer(kb.as_ref()).as_ref(),
    );

    let a_c = gen_contractive(16, 7332);
    let q_s = gen_spd(16, 7333);
    let mut lyap_out = Mat::zeros(16, 16);
    solve_discrete_lyapunov_into(
        a_c.as_ref(),
        q_s.as_ref(),
        lyap_out.as_mut(),
        Par::Seq,
        &mut ws,
    )
    .map_err(|e| e.to_string())?;
    check_sym("solve_discrete_lyapunov_into", lyap_out.as_ref())?;
    let ax = blas::gemm(a_c.as_ref(), lyap_out.as_ref(), Par::Seq).map_err(|e| e.to_string())?;
    let axat =
        blas::gemm(ax.as_ref(), a_c.as_ref().transpose(), Par::Seq).map_err(|e| e.to_string())?;
    let lyap_lhs = Mat::from_fn(16, 16, |i, j| lyap_out[(i, j)] - axat[(i, j)]);

    let wa = gen_invertible(12, 7334);
    let wc = gen_invertible(3, 7335);
    let wu = gen_dense(12, 3, 7336);
    let wv = gen_dense(3, 12, 7337);
    let wa_inv = linearspan::Lu::factor(wa.as_ref())
        .and_then(|l| l.inverse())
        .map_err(|e| e.to_string())?;
    let wc_inv = linearspan::Lu::factor(wc.as_ref())
        .and_then(|l| l.inverse())
        .map_err(|e| e.to_string())?;
    let w_upd = woodbury_update(wa_inv.as_ref(), wu.as_ref(), wc_inv.as_ref(), wv.as_ref())
        .map_err(|e| e.to_string())?;
    let uc = blas::gemm(wu.as_ref(), wc.as_ref(), Par::Seq).map_err(|e| e.to_string())?;
    let ucv = blas::gemm(uc.as_ref(), wv.as_ref(), Par::Seq).map_err(|e| e.to_string())?;
    let w_full = blas::mat_add(wa.as_ref(), ucv.as_ref()).map_err(|e| e.to_string())?;
    let w_chk = blas::gemm(w_full.as_ref(), w_upd.as_ref(), Par::Seq).map_err(|e| e.to_string())?;

    let schur_a = gen_dense(16, 16, 7338);
    let reigs = real_eigenvalues(schur_a.as_ref()).map_err(|e| e.to_string())?;
    let schur = RealSchur::factor(schur_a.as_ref()).map_err(|e| e.to_string())?;
    let tr_reig: f64 = reigs.iter().map(|c| c.re).sum();
    let tr_schur: f64 = schur.eigenvalues().iter().map(|c| c.re).sum();

    let t_col = gen_spd_toeplitz_first_col(24, 0.8);
    let t_rhs = gen_col(24, 7339);
    let t_sol = solve_symmetric_toeplitz(&t_col, t_rhs.as_slice()).map_err(|e| e.to_string())?;
    let t_dense = faer::Mat::from_fn(24, 24, |i, j| t_col[i.abs_diff(j)]);
    let t_ref = col_from_faer(
        &t_dense
            .llt(Side::Lower)
            .map_err(|e| format!("toep llt: {e:?}"))?
            .solve(&col_to_faer_mat(t_rhs.as_slice())),
    );

    let e_eqs = rel_frob_diff_ls_vs_faer(kron1.as_ref(), kron_f.as_ref())
        .max(rel_frob_diff_ls(kron1.as_ref(), kron2.as_ref()))
        .max(rel_frob_diff_ls(kr1.as_ref(), kr2.as_ref()))
        .max(rel_frob_diff_ls(lyap_lhs.as_ref(), q_s.as_ref()))
        .max(rel_frob_diff_ls(
            w_chk.as_ref(),
            Mat::identity(12, 12).as_ref(),
        ))
        .max(rel_scalar(tr_reig, tr_schur))
        .max(rel_vec_diff(t_sol.as_slice(), &t_ref));

    let max_err = e_sym.max(e_ge).max(e_svd).max(e_eqs);
    check_tol("Spectral/SVD/MatrixEq extended", max_err, DENSE_TOL)?;
    runner.record_oracle(
        "Dense SymEig, ThinSvd & MatrixEq all",
        format!("sym={e_sym:.2e}, ge={e_ge:.2e}, svd={e_svd:.2e}, eq={e_eqs:.2e}"),
        max_err,
        DENSE_TOL,
        psd_rank == n,
    );

    if runner.bench_enabled() {
        let (t_ls, t_f) = pair(
            1,
            6,
            2,
            || {
                let e0 = SymEig::factor(black_box(spd.as_ref())).map_err(|e| e.to_string())?;
                let ei =
                    SymEig::factor_into(black_box(sym.as_ref()), Par::Seq, &mut eig_buf, &mut ws)
                        .map_err(|e| e.to_string())?;
                let p1 = ei.project_psd(0.0).map_err(|e| e.to_string())?;
                np_ip
                    .as_mut()
                    .copy_from(sym.as_ref())
                    .map_err(|e| e.to_string())?;
                SymEig::nearest_psd_in_place(np_ip.as_mut(), 0.0, &mut ws)
                    .map_err(|e| e.to_string())?;
                let p2 = SymEig::nearest_psd_with_rel_floor(black_box(sym.as_ref()), 1e-6, 1e-3)
                    .map_err(|e| e.to_string())?;
                np_rf_ip
                    .as_mut()
                    .copy_from(sym.as_ref())
                    .map_err(|e| e.to_string())?;
                SymEig::nearest_psd_with_rel_floor_in_place(np_rf_ip.as_mut(), 1e-6, 1e-3, &mut ws)
                    .map_err(|e| e.to_string())?;
                let isq = e0.inv_sqrt_psd(None).map_err(|e| e.to_string())?;
                let ppi = e0.psd_pinv_with_rank(None).map_err(|e| e.to_string())?;
                let metrics = (
                    e0.condition_number(),
                    e0.effective_rank(),
                    e0.participation_ratio(),
                );
                let g0 = GenSymEig::factor(black_box(sym.as_ref()), black_box(spd.as_ref()))
                    .map_err(|e| e.to_string())?;
                let ev1 =
                    SymEig::eigenvalues_only(black_box(sym.as_ref())).map_err(|e| e.to_string())?;
                let ev2 = SymEig::eigenvalues_only_with_par(black_box(sym.as_ref()), Par::Seq)
                    .map_err(|e| e.to_string())?;
                SymEig::eigenvalues_only_into(black_box(sym.as_ref()), &mut ev_only3, &mut ev_ws)
                    .map_err(|e| e.to_string())?;
                SymEig::eigenvalues_only_into_with_par(
                    black_box(sym.as_ref()),
                    &mut ev_only4,
                    Par::Seq,
                    &mut ev_ws,
                )
                .map_err(|e| e.to_string())?;
                black_box((
                    p1, p2, isq, ppi, metrics, g0, ev1, ev2, &ev_only3, &ev_only4, &np_ip,
                    &np_rf_ip,
                ));
                Ok(())
            },
            || {
                let e = spd_f
                    .self_adjoint_eigen(Side::Lower)
                    .map_err(|er| format!("{er:?}"))?;
                black_box(e);
                Ok(())
            },
        )?;
        runner.record_bench(
            "dense SymEig & GenSymEig extra n=32",
            t_ls,
            t_f,
            Baseline::Faer,
        );

        let (t_ls, t_f) = pair(
            1,
            6,
            2,
            || {
                let s0 =
                    ThinSvd::factor_thin(black_box(rect.as_ref())).map_err(|e| e.to_string())?;
                let c0 = s0.condition_number();
                let b0 = s0
                    .solve_ls(black_box(rhs_rect.as_ref()), None)
                    .map_err(|e| e.to_string())?;
                let bm = s0
                    .solve_ls_mat(black_box(rhs_mat.as_ref()), None)
                    .map_err(|e| e.to_string())?;
                let p0 = s0.pinv(None).map_err(|e| e.to_string())?;
                s0.pinv_into(None, pi2.as_mut(), Par::Seq, &mut ws)
                    .map_err(|e| e.to_string())?;
                let si = ThinSvd::factor_thin_into(
                    black_box(rect.as_ref()),
                    Par::Seq,
                    &mut svd_buf,
                    &mut ws,
                )
                .map_err(|e| e.to_string())?;
                si.solve_ls_into(
                    black_box(rhs_rect.as_ref()),
                    None,
                    s_beta2.as_mut(),
                    &mut ws,
                )
                .map_err(|e| e.to_string())?;
                si.solve_ls_mat_into(
                    black_box(rhs_mat.as_ref()),
                    None,
                    s_bmat2.as_mut(),
                    Par::Seq,
                    &mut ws,
                )
                .map_err(|e| e.to_string())?;
                ThinSvd::solve_ls_refined_into(
                    black_box(rect.as_ref()),
                    black_box(rhs_mat.as_ref()),
                    None,
                    s_ref.as_mut(),
                    Par::Seq,
                    &mut svd_buf,
                    &mut ws,
                )
                .map_err(|e| e.to_string())?;
                let sv1 = ThinSvd::singular_values_only(black_box(rect.as_ref()))
                    .map_err(|e| e.to_string())?;
                let sv2 =
                    ThinSvd::singular_values_only_with_par(black_box(rect.as_ref()), Par::Seq)
                        .map_err(|e| e.to_string())?;
                ThinSvd::singular_values_only_into(
                    black_box(rect.as_ref()),
                    &mut sv_only3,
                    &mut sv_ws,
                )
                .map_err(|e| e.to_string())?;
                ThinSvd::singular_values_only_into_with_par(
                    black_box(rect.as_ref()),
                    &mut sv_only4,
                    Par::Seq,
                    &mut sv_ws,
                )
                .map_err(|e| e.to_string())?;
                black_box((
                    c0, b0, bm, p0, sv1, sv2, &sv_only3, &sv_only4, &pi2, &s_beta2, &s_bmat2,
                    &s_ref,
                ));
                Ok(())
            },
            || {
                let s = rect_f.thin_svd().map_err(|e| format!("{e:?}"))?;
                black_box(s);
                Ok(())
            },
        )?;
        runner.record_bench("dense ThinSvd all methods 40x24", t_ls, t_f, Baseline::Faer);

        let schur_f = ls_to_faer(schur_a.as_ref());
        let (t_ls, t_f) = pair(
            1,
            6,
            4,
            || {
                let k1 = kronecker(black_box(ka.as_ref()), black_box(kb.as_ref()))
                    .map_err(|e| e.to_string())?;
                kronecker_into(
                    black_box(ka.as_ref()),
                    black_box(kb.as_ref()),
                    kron2.as_mut(),
                )
                .map_err(|e| e.to_string())?;
                let r1 = khatri_rao(black_box(ka.as_ref()), black_box(kb.as_ref()))
                    .map_err(|e| e.to_string())?;
                khatri_rao_into(black_box(ka.as_ref()), black_box(kb.as_ref()), kr2.as_mut())
                    .map_err(|e| e.to_string())?;
                solve_discrete_lyapunov_into(
                    black_box(a_c.as_ref()),
                    black_box(q_s.as_ref()),
                    lyap_out.as_mut(),
                    Par::Seq,
                    &mut ws,
                )
                .map_err(|e| e.to_string())?;
                let wb = woodbury_update(
                    black_box(wa_inv.as_ref()),
                    black_box(wu.as_ref()),
                    black_box(wc_inv.as_ref()),
                    black_box(wv.as_ref()),
                )
                .map_err(|e| e.to_string())?;
                let re =
                    real_eigenvalues(black_box(schur_a.as_ref())).map_err(|e| e.to_string())?;
                let ts = solve_symmetric_toeplitz(black_box(&t_col), black_box(t_rhs.as_slice()))
                    .map_err(|e| e.to_string())?;
                black_box((k1, r1, wb, re, ts, &kron2, &kr2, &lyap_out));
                Ok(())
            },
            || {
                let ev = schur_f.eigenvalues().map_err(|e| format!("{e:?}"))?;
                let sol = t_dense
                    .llt(Side::Lower)
                    .map_err(|e| format!("{e:?}"))?
                    .solve(&col_to_faer_mat(t_rhs.as_slice()));
                black_box((ev, sol));
                Ok(())
            },
        )?;
        runner.record_bench(
            "dense MatrixEq, real_eigenvalues & Toeplitz",
            t_ls,
            t_f,
            Baseline::Faer,
        );
    }
    Ok(())
}

pub(crate) fn run(runner: &mut CovRunner) -> Result<(), String> {
    run_qr_and_mgs(runner)?;
    run_spectral_svd_and_eqs(runner)
}
