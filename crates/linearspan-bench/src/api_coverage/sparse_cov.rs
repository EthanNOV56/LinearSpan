//! Oracle and benchmark coverage for all remaining `linearspan-sparse` APIs.

use std::hint::black_box;

use faer::Side;
use faer::dyn_stack::{MemBuffer, MemStack};
use faer::linalg::solvers::{DenseSolveCore, Solve};
use faer::sparse::linalg::cholesky::{SymmetricOrdering, factorize_symbolic_cholesky};
use faer::sparse::linalg::colamd::{
    Control as FaerColamdControl, order as faer_colamd_order,
    order_scratch as faer_colamd_order_scratch,
};
use faer::sparse::linalg::lu::{NumericLu, factorize_symbolic_lu};
use faer::sparse::linalg::matmul::sparse_dense_matmul;
use linearspan::{
    BandedCholesky, CscMat, CsrMat, Mat, SparseCholesky, SparseLu, SparseSelInv,
    SymbolicSparseCholesky, SymbolicSparseLu, Workspace, amd_order,
    amd_order_csc_with_dense_factor, amd_order_with_dense_factor, banded_spd_trace_ainv_b,
    colamd_order, colamd_order_csc, solve_banded_spd, solve_spd_cg_op_unpreconditioned_into,
    sparse_spd_trace_ainv_b, sparse_spd_trace_ainv_b_with_workspace, spmm_csr_view_into, spmv_csc,
    spmv_csc_into, spmv_csr, spmv_t_csc_into, spmv_t_csr_into,
};

use crate::bench::Baseline;
use crate::data::{
    build_grid_laplacian_2d, build_grid_laplacian_2d_csr, build_hp_filter_bands,
    build_hp_filter_faer_sparse, col_to_faer_mat, gen_col, gen_dense, ls_to_faer,
    rel_frob_diff_ls_vs_faer, rel_vec_diff,
};
use crate::grid_reference as grid;
use crate::hp_reference::PentaLdl;
use crate::sparse_bench::build_directed_knn_i_minus_rho_w;
use crate::timing::pair;

use super::{BANDED_TOL, CovRunner, DENSE_TOL, PCG_TOL, check_tol, col_from_faer, rel_scalar};

fn run_banded_and_amd(runner: &mut CovRunner) -> Result<(), String> {
    let n = 128;
    let (d0, d1, d2) = build_hp_filter_bands(n, 1600.0);
    let bands: [&[f64]; 3] = [&d0, &d1, &d2];
    let rhs = gen_col(n, 7401);
    let b = rhs.as_slice();

    let bc = BandedCholesky::factor(&bands).map_err(|e| e.to_string())?;
    let logdet_ls = bc.log_det();
    let sol_one = solve_banded_spd(&bands, b).map_err(|e| e.to_string())?;
    let mut sol_ref = vec![0.0_f64; n];
    let mut ws = Workspace::new();
    bc.solve_refined_into(&bands, b, &mut sol_ref, &mut ws)
        .map_err(|e| e.to_string())?;
    let ones = vec![1.0_f64; n];
    let tr_ls = banded_spd_trace_ainv_b(&bc, &[&ones]).map_err(|e| e.to_string())?;

    // Independent faer sparse Cholesky + PentaLdl reference.
    let a_f = build_hp_filter_faer_sparse(n, 1600.0)?;
    let chol_f = a_f
        .sp_cholesky(Side::Lower)
        .map_err(|e| format!("faer hp: {e:?}"))?;
    let x_f = col_from_faer(&chol_f.solve(&col_to_faer_mat(b)));
    let ldl = PentaLdl::factor(bands)?;
    let mut dense = faer::Mat::<f64>::zeros(n, n);
    for i in 0..n {
        dense[(i, i)] = d0[i];
        if i + 1 < n {
            dense[(i + 1, i)] = d1[i];
            dense[(i, i + 1)] = d1[i];
        }
        if i + 2 < n {
            dense[(i + 2, i)] = d2[i];
            dense[(i, i + 2)] = d2[i];
        }
    }
    let llt_dense = dense
        .llt(Side::Lower)
        .map_err(|e| format!("dense hp llt: {e:?}"))?;
    let logdet_f: f64 = (0..n).map(|i| 2.0 * llt_dense.L()[(i, i)].ln()).sum();
    let inv_f = llt_dense.inverse();
    let tr_f: f64 = (0..n).map(|i| inv_f[(i, i)]).sum();

    let e_solve = rel_vec_diff(&sol_one, &x_f);
    let e_ref = rel_vec_diff(&sol_ref, &x_f);
    let e_ld = rel_scalar(logdet_ls, logdet_f);
    let e_tr = rel_scalar(tr_ls, tr_f);
    let max_err = e_solve.max(e_ref).max(e_ld).max(e_tr);
    runner.record_oracle(
        "Sparse BandedCholesky extended",
        format!("solve={e_solve:.2e}, ref={e_ref:.2e}, logdet={e_ld:.2e}, tr={e_tr:.2e}"),
        max_err,
        BANDED_TOL,
        true,
    );

    if runner.bench_enabled() {
        let zeros1 = vec![0.0_f64; n - 1];
        let zeros2 = vec![0.0_f64; n - 2];
        let (t_ls, t_ref) = pair(
            1,
            6,
            8,
            || {
                let s =
                    solve_banded_spd(black_box(&bands), black_box(b)).map_err(|e| e.to_string())?;
                let ld = black_box(&bc).log_det();
                let tr = banded_spd_trace_ainv_b(black_box(&bc), black_box(&[&ones]))
                    .map_err(|e| e.to_string())?;
                black_box(&bc)
                    .solve_refined_into(black_box(&bands), black_box(b), &mut sol_ref, &mut ws)
                    .map_err(|e| e.to_string())?;
                black_box((s, ld, tr, &sol_ref));
                Ok(())
            },
            || {
                let s = ldl.solve(black_box(b))?;
                let tr = ldl.trace([&ones, &zeros1, &zeros2])?;
                black_box((s, tr));
                Ok(())
            },
        )?;
        runner.record_bench(
            "sparse BandedCholesky extended n=128",
            t_ls,
            t_ref,
            Baseline::PentaLdl,
        );
    }

    // AMD ordering variants.
    let (csc, _) = build_grid_laplacian_2d(20, 0.05)?;
    let a = csc.as_view();
    let o1 = amd_order(a.ncols(), a.col_ptr(), a.row_idx()).map_err(|e| e.to_string())?;
    let o2 = amd_order_with_dense_factor(a.ncols(), a.col_ptr(), a.row_idx(), 10.0)
        .map_err(|e| e.to_string())?;
    let o3 = amd_order_csc_with_dense_factor(a, 10.0).map_err(|e| e.to_string())?;
    let (_, _, ref_fill) = grid::amd_with_fill(a)?;
    let s1 = o1
        .estimated_lnz()
        .checked_sub(a.ncols())
        .ok_or("o1 lnz underflow")?;
    let s2 = o2
        .estimated_lnz()
        .checked_sub(a.ncols())
        .ok_or("o2 lnz underflow")?;
    let s3 = o3
        .estimated_lnz()
        .checked_sub(a.ncols())
        .ok_or("o3 lnz underflow")?;
    let _ = grid::check_fill(a, o1.perm(), o1.inv_perm(), s1)?;
    let _ = grid::check_fill(a, o2.perm(), o2.inv_perm(), s2)?;
    let _ = grid::check_fill(a, o3.perm(), o3.inv_perm(), s3)?;
    let ok_amd = s1 == s2 && s2 == s3 && s1 <= ref_fill.saturating_mul(2);
    runner.record_oracle(
        "Sparse AMD order & dense_factor variants",
        format!("strict={s1}, ref_amd={ref_fill}"),
        if ok_amd { 0.0 } else { f64::INFINITY },
        0.0,
        ok_amd,
    );

    if runner.bench_enabled() {
        let (t_ls, t_ref) = pair(
            1,
            6,
            2,
            || {
                let r1 =
                    amd_order(a.ncols(), a.col_ptr(), a.row_idx()).map_err(|e| e.to_string())?;
                let r2 = amd_order_with_dense_factor(a.ncols(), a.col_ptr(), a.row_idx(), 10.0)
                    .map_err(|e| e.to_string())?;
                let r3 = amd_order_csc_with_dense_factor(black_box(a), 10.0)
                    .map_err(|e| e.to_string())?;
                black_box((r1, r2, r3));
                Ok(())
            },
            || {
                let r = grid::amd_with_fill(black_box(a))?;
                black_box(r);
                Ok(())
            },
        )?;
        runner.record_bench("sparse AMD variants 20x20 grid", t_ls, t_ref, Baseline::Amd);
    }
    Ok(())
}

fn run_csc_csr_and_pcg(runner: &mut CovRunner) -> Result<(), String> {
    let side = 16;
    let (csc, csc_f) = build_grid_laplacian_2d(side, 0.05)?;
    let (csr, _) = build_grid_laplacian_2d_csr(side, 0.05)?;
    let n = csc.ncols();
    let rhs = gen_col(n, 7410);
    let b = rhs.as_slice();

    // SparseCholesky::factor_view, log_det, CscMat::solve_spd_cholesky, solve_spd_cg_into,
    // solve_spd_cg_op_unpreconditioned_into, from_symmetric_block_2x2_upper.
    let sc = SparseCholesky::factor_view(csc.as_view()).map_err(|e| e.to_string())?;
    let sc_ld = sc.log_det();
    let x_sc = csc.solve_spd_cholesky(b).map_err(|e| e.to_string())?;
    let mut x_cg = vec![0.0_f64; n];
    let mut ws = Workspace::new();
    let _ = csc
        .solve_spd_cg_into(b, &mut x_cg, 1e-12, 2000, &mut ws)
        .map_err(|e| e.to_string())?;
    let mut x_unpre = vec![0.0_f64; n];
    let _ = solve_spd_cg_op_unpreconditioned_into(
        n,
        |v, out| spmv_csc_into(csc.as_view(), v, out),
        b,
        &mut x_unpre,
        1e-12,
        2000,
        &mut ws,
    )
    .map_err(|e| e.to_string())?;

    let chol_f = csc_f
        .sp_cholesky(Side::Lower)
        .map_err(|e| format!("faer spchol: {e:?}"))?;
    let x_f = col_from_faer(&chol_f.solve(&col_to_faer_mat(b)));

    // Reference log_det via dense faer Cholesky on 16x16 grid (n=256).
    let dense_row = csc.to_dense_row_major().map_err(|e| e.to_string())?;
    let dense_f = faer::Mat::from_fn(n, n, |i, j| dense_row[i * n + j]);
    let llt_f = dense_f
        .llt(Side::Lower)
        .map_err(|e| format!("dense grid llt: {e:?}"))?;
    let logdet_f: f64 = (0..n).map(|i| 2.0 * llt_f.L()[(i, i)].ln()).sum();

    // CscMat::from_symmetric_block_2x2_upper check against explicit dense assembly.
    let a_blk = CscMat::from_triplets(2, 2, &[(0, 0, 4.0), (0, 1, 1.0), (1, 1, 5.0)])
        .map_err(|e| e.to_string())?;
    let b_blk =
        CscMat::from_triplets(2, 2, &[(0, 0, -0.5), (1, 1, 0.25)]).map_err(|e| e.to_string())?;
    let c_blk =
        CscMat::from_triplets(2, 2, &[(0, 0, 6.0), (1, 1, 7.0)]).map_err(|e| e.to_string())?;
    let full_blk = CscMat::from_symmetric_block_2x2_upper(
        a_blk.as_view(),
        b_blk.as_view(),
        Some(c_blk.as_view()),
    )
    .map_err(|e| e.to_string())?;
    let blk_dense = full_blk.to_dense_row_major().map_err(|e| e.to_string())?;
    #[rustfmt::skip]
    let blk_expected = [
        4.0, 1.0, -0.5, 0.0,
        0.0, 5.0,  0.0, 0.25,
        0.0, 0.0,  6.0, 0.0,
        0.0, 0.0,  0.0, 7.0,
    ];
    let e_blk = rel_vec_diff(&blk_dense, &blk_expected);

    // SpMV & SpMM variants (including non-symmetric matrix to exercise transpose paths).
    let asym_csc = CscMat::from_triplets(
        4,
        3,
        &[
            (0, 0, 2.0),
            (2, 0, -1.5),
            (1, 1, 3.0),
            (3, 1, 0.5),
            (0, 2, 4.0),
            (3, 2, -2.0),
        ],
    )
    .map_err(|e| e.to_string())?;
    let asym_csr = CsrMat::new(
        4,
        3,
        vec![0, 2, 3, 4, 6],
        vec![0, 2, 1, 0, 1, 2],
        vec![2.0, 4.0, 3.0, -1.5, 0.5, -2.0],
    )
    .map_err(|e| e.to_string())?;
    let vx = [1.0, -2.0, 3.0];
    let vy = [0.5, -1.0, 2.0, 4.0];
    let mv_csc = spmv_csc(asym_csc.as_view(), &vx).map_err(|e| e.to_string())?;
    let mut mv_csc_in = vec![0.0; 4];
    spmv_csc_into(asym_csc.as_view(), &vx, &mut mv_csc_in).map_err(|e| e.to_string())?;
    let mv_csr = spmv_csr(asym_csr.as_view(), &vx).map_err(|e| e.to_string())?;
    let mut mvt_csc = vec![0.0; 3];
    spmv_t_csc_into(asym_csc.as_view(), &vy, &mut mvt_csc).map_err(|e| e.to_string())?;
    let mut mvt_csr = vec![0.0; 3];
    spmv_t_csr_into(asym_csr.as_view(), &vy, &mut mvt_csr).map_err(|e| e.to_string())?;

    let dense_asym = asym_csc.to_dense_row_major().map_err(|e| e.to_string())?;
    let asym_f = faer::Mat::from_fn(4, 3, |i, j| dense_asym[i * 3 + j]);
    let ref_mv = col_from_faer(&(&asym_f * col_to_faer_mat(&vx)));
    let ref_mvt = col_from_faer(&(asym_f.transpose() * col_to_faer_mat(&vy)));

    // spmm_csr_view_into on 16x16 grid vs faer sparse_dense_matmul.
    let k_cols = 8;
    let b_mat = gen_dense(n, k_cols, 7415);
    let b_f = ls_to_faer(b_mat.as_ref());
    let mut out_view = Mat::zeros(n, k_cols);
    spmm_csr_view_into(csr.as_view(), b_mat.as_ref(), out_view.as_mut())
        .map_err(|e| e.to_string())?;
    let mut out_f = faer::Mat::<f64>::zeros(n, k_cols);
    sparse_dense_matmul(
        out_f.as_mut(),
        faer::Accum::Replace,
        csc_f.as_ref(),
        b_f.as_ref(),
        1.0,
        faer::Par::Seq,
    );

    let e_sc = rel_vec_diff(&x_sc, &x_f)
        .max(rel_scalar(sc_ld, logdet_f))
        .max(e_blk);
    let e_pcg = rel_vec_diff(&x_cg, &x_f).max(rel_vec_diff(&x_unpre, &x_f));
    let e_spmv = rel_vec_diff(&mv_csc, &ref_mv)
        .max(rel_vec_diff(&mv_csc_in, &ref_mv))
        .max(rel_vec_diff(&mv_csr, &ref_mv))
        .max(rel_vec_diff(&mvt_csc, &ref_mvt))
        .max(rel_vec_diff(&mvt_csr, &ref_mvt))
        .max(rel_frob_diff_ls_vs_faer(out_view.as_ref(), out_f.as_ref()));

    check_tol("sparse CSC/CSR/SpMM", e_sc.max(e_spmv), DENSE_TOL)?;
    check_tol("sparse PCG variants", e_pcg, PCG_TOL)?;
    runner.record_oracle(
        "Sparse CSC/CSR/SpMM/PCG extended",
        format!("chol={e_sc:.2e}, pcg={e_pcg:.2e}, spmv/mm={e_spmv:.2e}"),
        e_sc.max(e_pcg).max(e_spmv),
        PCG_TOL,
        true,
    );

    if runner.bench_enabled() {
        let x_f_col = col_to_faer_mat(b);
        let mut y_f = faer::Mat::<f64>::zeros(n, 1);
        let mut y_ls = vec![0.0_f64; n];
        let mut y_t = vec![0.0_f64; n];
        let (t_ls, t_f) = pair(
            1,
            6,
            16,
            || {
                let s1 =
                    spmv_csc(black_box(csc.as_view()), black_box(b)).map_err(|e| e.to_string())?;
                spmv_csc_into(black_box(csc.as_view()), black_box(b), &mut y_ls)
                    .map_err(|e| e.to_string())?;
                let s2 =
                    spmv_csr(black_box(csr.as_view()), black_box(b)).map_err(|e| e.to_string())?;
                spmv_t_csc_into(black_box(csc.as_view()), black_box(b), &mut y_t)
                    .map_err(|e| e.to_string())?;
                spmv_t_csr_into(black_box(csr.as_view()), black_box(b), &mut y_t)
                    .map_err(|e| e.to_string())?;
                spmm_csr_view_into(
                    black_box(csr.as_view()),
                    black_box(b_mat.as_ref()),
                    out_view.as_mut(),
                )
                .map_err(|e| e.to_string())?;
                black_box((s1, s2, &y_ls, &y_t, &out_view));
                Ok(())
            },
            || {
                sparse_dense_matmul(
                    y_f.as_mut(),
                    faer::Accum::Replace,
                    csc_f.as_ref(),
                    x_f_col.as_ref(),
                    1.0,
                    faer::Par::Seq,
                );
                sparse_dense_matmul(
                    out_f.as_mut(),
                    faer::Accum::Replace,
                    csc_f.as_ref(),
                    b_f.as_ref(),
                    1.0,
                    faer::Par::Seq,
                );
                black_box((&y_f, &out_f));
                Ok(())
            },
        )?;
        runner.record_bench("sparse SpMV/SpMM variants 16x16", t_ls, t_f, Baseline::Faer);

        let (t_ls, t_f) = pair(
            1,
            6,
            2,
            || {
                let f = SparseCholesky::factor_view(black_box(csc.as_view()))
                    .map_err(|e| e.to_string())?;
                let ld = f.log_det();
                let s = black_box(&csc)
                    .solve_spd_cholesky(black_box(b))
                    .map_err(|e| e.to_string())?;
                let blk = CscMat::from_symmetric_block_2x2_upper(
                    a_blk.as_view(),
                    b_blk.as_view(),
                    Some(c_blk.as_view()),
                )
                .map_err(|e| e.to_string())?;
                black_box((ld, s, blk));
                Ok(())
            },
            || {
                let f = csc_f
                    .sp_cholesky(Side::Lower)
                    .map_err(|e| format!("{e:?}"))?;
                let s = f.solve(&x_f_col);
                black_box(s);
                Ok(())
            },
        )?;
        runner.record_bench(
            "sparse factor_view+log_det+block2x2",
            t_ls,
            t_f,
            Baseline::Faer,
        );

        let mut pcg_ref = grid::Pcg::new(n);
        let mut y_ref = vec![0.0_f64; n];
        let (t_ls, t_ref) = pair(
            1,
            6,
            2,
            || {
                x_cg.fill(0.0);
                let it1 = black_box(&csc)
                    .solve_spd_cg_into(black_box(b), &mut x_cg, 1e-10, 2000, &mut ws)
                    .map_err(|e| e.to_string())?;
                x_unpre.fill(0.0);
                let it2 = solve_spd_cg_op_unpreconditioned_into(
                    n,
                    |v, out| spmv_csc_into(csc.as_view(), v, out),
                    black_box(b),
                    &mut x_unpre,
                    1e-10,
                    2000,
                    &mut ws,
                )
                .map_err(|e| e.to_string())?;
                black_box((it1, it2, &x_cg, &x_unpre));
                Ok(())
            },
            || {
                y_ref.fill(0.0);
                let it = pcg_ref.solve(csc.as_view(), b, &mut y_ref, 1e-10, 2000)?;
                black_box((it, &y_ref));
                Ok(())
            },
        )?;
        runner.record_bench(
            "sparse PCG csc_into & op_unprecond 16x16",
            t_ls,
            t_ref,
            Baseline::GridPcg,
        );
    }
    Ok(())
}

pub(crate) fn run(runner: &mut CovRunner) -> Result<(), String> {
    run_banded_and_amd(runner)?;
    run_csc_csr_and_pcg(runner)?;
    run_three_phase_cholesky_and_selinv(runner)?;
    run_colamd_and_sparse_lu(runner)
}

fn run_three_phase_cholesky_and_selinv(runner: &mut CovRunner) -> Result<(), String> {
    let side = 12;
    let (csc0, _) = build_grid_laplacian_2d(side, 0.03)?;
    let (csc, csc_f) = build_grid_laplacian_2d(side, 0.09)?;
    let n = csc.ncols();
    let k_rhs = 12;
    let rhs_mat = gen_dense(n, k_rhs, 7421);
    let rhs_f = ls_to_faer(rhs_mat.as_ref());

    let sym = SymbolicSparseCholesky::analyze(csc0.as_view()).map_err(|e| e.to_string())?;
    let sym_df = SymbolicSparseCholesky::analyze_with_dense_factor(csc0.as_view(), 10.0)
        .map_err(|e| e.to_string())?;
    if sym.nnz_l() != sym_df.nnz_l() {
        return Err("SymbolicSparseCholesky default vs dense_factor=10.0 mismatch".to_owned());
    }

    let mut ws = Workspace::new();
    let mut sc = SparseCholesky::factor_with_symbolic(&sym, csc0.as_view(), &mut ws)
        .map_err(|e| e.to_string())?;
    sc.refactor_into(csc.as_view(), &mut ws)
        .map_err(|e| e.to_string())?;

    let sol_mat = sc.solve_mat(rhs_mat.as_ref()).map_err(|e| e.to_string())?;
    let mut sol_mat_in = Mat::zeros(n, k_rhs);
    sc.solve_mat_into(rhs_mat.as_ref(), sol_mat_in.as_mut(), &mut ws)
        .map_err(|e| e.to_string())?;

    let mut selinv = sc.selected_inverse().map_err(|e| e.to_string())?;
    sc.selected_inverse_into(&mut selinv, &mut ws)
        .map_err(|e| e.to_string())?;
    let mut selinv_sym = SparseSelInv::from_symbolic(&sym).map_err(|e| e.to_string())?;
    sc.selected_inverse_into(&mut selinv_sym, &mut ws)
        .map_err(|e| e.to_string())?;
    for j in 0..n {
        if selinv_sym.col_entries(j) != selinv.col_entries(j) {
            return Err(format!("SparseSelInv::from_symbolic mismatch at col {j}"));
        }
    }
    let diag_owned = sc.inverse_diag().map_err(|e| e.to_string())?;
    let mut diag_in = vec![0.0_f64; n];
    sc.inverse_diag_into(&mut diag_in, &mut ws)
        .map_err(|e| e.to_string())?;

    let tr_one = sparse_spd_trace_ainv_b(&sc, csc.as_view()).map_err(|e| e.to_string())?;
    let tr_ws = sparse_spd_trace_ainv_b_with_workspace(&sc, csc0.as_view(), &mut ws)
        .map_err(|e| e.to_string())?;

    // Independent faer sparse + dense references.
    let chol_f = csc_f
        .sp_cholesky(Side::Lower)
        .map_err(|e| format!("faer 3-phase spchol: {e:?}"))?;
    let sol_f = chol_f.solve(&rhs_f);

    let dense_row = csc.to_dense_row_major().map_err(|e| e.to_string())?;
    let dense_f = faer::Mat::from_fn(n, n, |i, j| dense_row[i * n + j]);
    let llt_f = dense_f
        .llt(Side::Lower)
        .map_err(|e| format!("dense 12x12 llt: {e:?}"))?;
    let inv_f = llt_f.inverse();
    let ref_diag: Vec<f64> = (0..n).map(|i| inv_f[(i, i)]).collect();

    let dense0_row = csc0.to_dense_row_major().map_err(|e| e.to_string())?;
    let mut tr_ref = 0.0_f64;
    for i in 0..n {
        for j in 0..n {
            tr_ref += inv_f[(i, j)] * dense0_row[j * n + i];
        }
    }

    let mut max_sel_err = 0.0_f64;
    let mut max_inv_mag = 0.0_f64;
    for i in 0..n {
        max_inv_mag = max_inv_mag.max(inv_f[(i, i)].abs());
    }
    for j in 0..n {
        let (rows, vals) = selinv.col_entries(j).ok_or("missing selinv column")?;
        for (&i, &v) in rows.iter().zip(vals) {
            let mirror = selinv.get(j, i).ok_or("missing symmetric selinv entry")?;
            if v.to_bits() != mirror.to_bits() {
                return Err(format!("SelInv bitwise asymmetry at ({i}, {j})"));
            }
            let diff = (v - inv_f[(i, j)]).abs() / max_inv_mag.max(1.0);
            max_sel_err = max_sel_err.max(diff);
        }
    }

    let e_mat = rel_frob_diff_ls_vs_faer(sol_mat.as_ref(), sol_f.as_ref()).max(
        rel_frob_diff_ls_vs_faer(sol_mat_in.as_ref(), sol_f.as_ref()),
    );
    let e_diag = rel_vec_diff(&diag_owned, &ref_diag).max(rel_vec_diff(&diag_in, &ref_diag));
    let e_tr = rel_scalar(tr_one, n as f64).max(rel_scalar(tr_ws, tr_ref));
    let max_err = e_mat.max(max_sel_err).max(e_diag).max(e_tr);

    check_tol(
        "sparse 3-phase Cholesky + solve_mat + SelInv",
        max_err,
        DENSE_TOL,
    )?;
    runner.record_oracle(
        "Sparse 3-phase Cholesky, solve_mat & SelInv",
        format!(
            "solve_mat={e_mat:.2e}, selinv={max_sel_err:.2e}, diag={e_diag:.2e}, tr={e_tr:.2e}"
        ),
        max_err,
        DENSE_TOL,
        true,
    );

    if runner.bench_enabled() {
        let sym_f = factorize_symbolic_cholesky(
            csc_f.symbolic(),
            Side::Lower,
            SymmetricOrdering::Amd,
            Default::default(),
        )
        .map_err(|e| format!("{e:?}"))?;
        let mut l_vals = vec![0.0_f64; sym_f.len_val()];
        let mut mem = MemBuffer::new(
            sym_f.factorize_numeric_llt_scratch::<f64>(faer::Par::Seq, Default::default()),
        );
        let mut xf_in = rhs_f.clone();

        let (t_ls, t_f) = pair(
            1,
            6,
            2,
            || {
                let s1 = SymbolicSparseCholesky::analyze(black_box(csc0.as_view()))
                    .map_err(|e| e.to_string())?;
                let s2 = SymbolicSparseCholesky::analyze_with_dense_factor(
                    black_box(csc0.as_view()),
                    10.0,
                )
                .map_err(|e| e.to_string())?;
                let mut f =
                    SparseCholesky::factor_with_symbolic(&s1, black_box(csc0.as_view()), &mut ws)
                        .map_err(|e| e.to_string())?;
                f.refactor_into(black_box(csc.as_view()), &mut ws)
                    .map_err(|e| e.to_string())?;
                let xm = f
                    .solve_mat(black_box(rhs_mat.as_ref()))
                    .map_err(|e| e.to_string())?;
                f.solve_mat_into(black_box(rhs_mat.as_ref()), sol_mat_in.as_mut(), &mut ws)
                    .map_err(|e| e.to_string())?;
                black_box((s2, xm, &sol_mat_in));
                Ok(())
            },
            || {
                let sf = factorize_symbolic_cholesky(
                    csc_f.symbolic(),
                    Side::Lower,
                    SymmetricOrdering::Amd,
                    Default::default(),
                )
                .map_err(|e| format!("{e:?}"))?;
                let llt = sf
                    .factorize_numeric_llt(
                        &mut l_vals,
                        csc_f.as_ref(),
                        Side::Lower,
                        Default::default(),
                        faer::Par::Seq,
                        MemStack::new(&mut mem),
                        Default::default(),
                    )
                    .map_err(|e| format!("{e:?}"))?;
                xf_in.copy_from(&rhs_f);
                llt.solve_in_place_with_conj(
                    faer::Conj::No,
                    xf_in.as_mut(),
                    faer::Par::Seq,
                    MemStack::new(&mut mem),
                );
                black_box(&xf_in);
                Ok(())
            },
        )?;
        runner.record_bench(
            "sparse 3-phase Cholesky + solve_mat 12x12",
            t_ls,
            t_f,
            Baseline::Faer,
        );

        let (t_ls, t_f) = pair(
            1,
            6,
            2,
            || {
                let si = black_box(&sc)
                    .selected_inverse()
                    .map_err(|e| e.to_string())?;
                let mut si_sym =
                    SparseSelInv::from_symbolic(black_box(&sym)).map_err(|e| e.to_string())?;
                black_box(&sc)
                    .selected_inverse_into(&mut si_sym, &mut ws)
                    .map_err(|e| e.to_string())?;
                black_box(&sc)
                    .selected_inverse_into(&mut selinv, &mut ws)
                    .map_err(|e| e.to_string())?;
                let d1 = black_box(&sc).inverse_diag().map_err(|e| e.to_string())?;
                black_box(&sc)
                    .inverse_diag_into(&mut diag_in, &mut ws)
                    .map_err(|e| e.to_string())?;
                let t1 = sparse_spd_trace_ainv_b(black_box(&sc), black_box(csc.as_view()))
                    .map_err(|e| e.to_string())?;
                let t2 = sparse_spd_trace_ainv_b_with_workspace(
                    black_box(&sc),
                    black_box(csc0.as_view()),
                    &mut ws,
                )
                .map_err(|e| e.to_string())?;
                black_box((si, si_sym, &selinv, d1, &diag_in, t1, t2));
                Ok(())
            },
            || {
                let llt = dense_f.llt(Side::Lower).map_err(|e| format!("{e:?}"))?;
                let inv = llt.inverse();
                black_box(inv);
                Ok(())
            },
        )?;
        runner.record_bench(
            "sparse SelInv + inverse_diag + trace 12x12",
            t_ls,
            t_f,
            Baseline::Faer,
        );
    }

    Ok(())
}

fn check_bijection(
    label: &str,
    perm: &[usize],
    inv_perm: &[usize],
    n: usize,
) -> Result<(), String> {
    if perm.len() != n || inv_perm.len() != n {
        return Err(format!("{label}: wrong permutation length"));
    }
    for (k, &j) in perm.iter().enumerate() {
        if j >= n || inv_perm[j] != k {
            return Err(format!("{label}: invalid bijection at position {k}"));
        }
    }
    Ok(())
}

fn faer_dense_slogdet(a: &faer::Mat<f64>) -> (i8, f64) {
    let n = a.nrows();
    let lu_f = a.partial_piv_lu();
    let perm_fwd = lu_f.P().arrays().0;
    let mut visited = vec![false; n];
    let mut swaps = 0_usize;
    for i in 0..n {
        if !visited[i] {
            let mut cur = i;
            let mut cycle = 0_usize;
            while !visited[cur] {
                visited[cur] = true;
                cur = perm_fwd[cur];
                cycle += 1;
            }
            if cycle > 1 {
                swaps += cycle - 1;
            }
        }
    }
    let mut sign: i8 = if swaps.is_multiple_of(2) { 1 } else { -1 };
    let mut log_abs = 0.0_f64;
    let u = lu_f.U();
    for i in 0..n {
        let d = u[(i, i)];
        if d < 0.0 {
            sign = -sign;
        }
        log_abs += d.abs().ln();
    }
    (sign, log_abs)
}

fn run_colamd_and_sparse_lu(runner: &mut CovRunner) -> Result<(), String> {
    let n = 144_usize;
    let k_rhs = 8_usize;
    let (a0, a0_f) = build_directed_knn_i_minus_rho_w(n, 5, 0.35, 7450)?;
    let (a1, a1_f) = build_directed_knn_i_minus_rho_w(n, 5, 0.72, 7450)?;

    let rhs = gen_col(n, 7451);
    let rhs_t = gen_col(n, 7452);
    let rhs_mat = gen_dense(n, k_rhs, 7453);
    let b = rhs.as_slice();
    let bt = rhs_t.as_slice();
    let b_f = col_to_faer_mat(b);
    let bt_f = col_to_faer_mat(bt);
    let rhs_mat_f = ls_to_faer(rhs_mat.as_ref());

    // 1. COLAMD ordering (raw CSC + CscView) verified against faer::sparse::linalg::colamd.
    let o_raw = colamd_order(n, n, a0.col_ptr(), a0.row_idx()).map_err(|e| e.to_string())?;
    let o_view = colamd_order_csc(a0.as_view()).map_err(|e| e.to_string())?;
    check_bijection("colamd_order", o_raw.perm(), o_raw.inv_perm(), n)?;
    check_bijection("colamd_order_csc", o_view.perm(), o_view.inv_perm(), n)?;
    if o_raw != o_view {
        return Err("colamd_order vs colamd_order_csc mismatch".to_owned());
    }

    let mut faer_perm = vec![0_usize; n];
    let mut faer_inv = vec![0_usize; n];
    let mut colamd_mem = MemBuffer::new(faer_colamd_order_scratch::<usize>(n, n, a0.nnz()));
    faer_colamd_order(
        &mut faer_perm,
        &mut faer_inv,
        a0_f.symbolic(),
        FaerColamdControl::default(),
        MemStack::new(&mut colamd_mem),
    )
    .map_err(|e| format!("faer colamd: {e:?}"))?;
    check_bijection("faer colamd", &faer_perm, &faer_inv, n)?;

    // 2. SymbolicSparseLu::{analyze, analyze_view, analyze_with_order}.
    let sym_owned = SymbolicSparseLu::analyze(&a0).map_err(|e| e.to_string())?;
    let sym_view = SymbolicSparseLu::analyze_view(a0.as_view()).map_err(|e| e.to_string())?;
    let sym_ord = SymbolicSparseLu::analyze_with_order(a0.as_view(), o_raw.perm())
        .map_err(|e| e.to_string())?;
    if sym_owned != sym_view || sym_owned != sym_ord {
        return Err("SymbolicSparseLu analyze / analyze_view / analyze_with_order mismatch".into());
    }

    // 3. SparseLu::{factor, factor_view, factor_with_pivot_threshold, factor_with_symbolic,
    //    refactor_into, log_abs_det, det_sign, solve, solve_transpose, solve_mat, solve_into,
    //    solve_transpose_into, solve_mat_into}.
    let mut ws = Workspace::new();
    let lu_fac = SparseLu::factor(&a1).map_err(|e| e.to_string())?;
    let lu_view = SparseLu::factor_view(a1.as_view()).map_err(|e| e.to_string())?;
    let lu_thr = SparseLu::factor_with_pivot_threshold(&a1, 1.0).map_err(|e| e.to_string())?;
    let mut lu_refac = SparseLu::factor_with_symbolic(&sym_owned, a0.as_view(), 0.1, &mut ws)
        .map_err(|e| e.to_string())?;
    lu_refac
        .refactor_into(a1.as_view(), 0.1, &mut ws)
        .map_err(|e| e.to_string())?;

    let x_fac = lu_fac.solve(b).map_err(|e| e.to_string())?;
    let x_view = lu_view.solve(b).map_err(|e| e.to_string())?;
    let x_thr = lu_thr.solve(b).map_err(|e| e.to_string())?;
    let x_refac = lu_refac.solve(b).map_err(|e| e.to_string())?;
    let xt_refac = lu_refac.solve_transpose(bt).map_err(|e| e.to_string())?;
    let xm_refac = lu_refac
        .solve_mat(rhs_mat.as_ref())
        .map_err(|e| e.to_string())?;

    let mut x_in = vec![0.0_f64; n];
    lu_refac
        .solve_into(b, &mut x_in, &mut ws)
        .map_err(|e| e.to_string())?;
    let mut xt_in = vec![0.0_f64; n];
    lu_refac
        .solve_transpose_into(bt, &mut xt_in, &mut ws)
        .map_err(|e| e.to_string())?;
    let mut xm_in = Mat::zeros(n, k_rhs);
    lu_refac
        .solve_mat_into(rhs_mat.as_ref(), xm_in.as_mut(), &mut ws)
        .map_err(|e| e.to_string())?;

    let ld_fac = lu_fac.log_abs_det();
    let ld_view = lu_view.log_abs_det();
    let ld_thr = lu_thr.log_abs_det();
    let ld_refac = lu_refac.log_abs_det();
    let sgn_fac = lu_fac.det_sign();
    let sgn_view = lu_view.det_sign();
    let sgn_thr = lu_thr.det_sign();
    let sgn_refac = lu_refac.det_sign();

    // Independent faer sparse LU (solve / solve_transpose / solve_mat) + dense partial_piv_lu
    // (exact log_abs_det & det_sign).
    let lu_f = a1_f.sp_lu().map_err(|e| format!("faer sp_lu: {e:?}"))?;
    let x_f = col_from_faer(&lu_f.solve(&b_f));
    let mut xt_f_mat = bt_f.clone();
    lu_f.solve_transpose_in_place(&mut xt_f_mat);
    let xt_f = col_from_faer(&xt_f_mat);
    let xm_f = lu_f.solve(&rhs_mat_f);

    let dense_row = a1.to_dense_row_major().map_err(|e| e.to_string())?;
    let dense_f = faer::Mat::from_fn(n, n, |i, j| dense_row[i * n + j]);
    let (sgn_ref, ld_ref) = faer_dense_slogdet(&dense_f);

    let e_solve = rel_vec_diff(&x_fac, &x_f)
        .max(rel_vec_diff(&x_view, &x_f))
        .max(rel_vec_diff(&x_thr, &x_f))
        .max(rel_vec_diff(&x_refac, &x_f))
        .max(rel_vec_diff(&x_in, &x_f));
    let e_solvet = rel_vec_diff(&xt_refac, &xt_f).max(rel_vec_diff(&xt_in, &xt_f));
    let e_mat = rel_frob_diff_ls_vs_faer(xm_refac.as_ref(), xm_f.as_ref())
        .max(rel_frob_diff_ls_vs_faer(xm_in.as_ref(), xm_f.as_ref()));
    let e_ld = rel_scalar(ld_fac, ld_ref)
        .max(rel_scalar(ld_view, ld_ref))
        .max(rel_scalar(ld_thr, ld_ref))
        .max(rel_scalar(ld_refac, ld_ref));
    let signs_ok =
        sgn_fac == sgn_ref && sgn_view == sgn_ref && sgn_thr == sgn_ref && sgn_refac == sgn_ref;
    let max_err = e_solve.max(e_solvet).max(e_mat).max(e_ld);

    check_tol("sparse COLAMD + SparseLu", max_err, DENSE_TOL)?;
    runner.record_oracle(
        "Sparse COLAMD & SparseLu (all 18 APIs)",
        format!("solve={e_solve:.2e}, solve_t={e_solvet:.2e}, mat={e_mat:.2e}, logdet={e_ld:.2e}"),
        max_err,
        DENSE_TOL,
        signs_ok,
    );

    if runner.bench_enabled() {
        // Bench 1: COLAMD ordering (colamd_order + colamd_order_csc vs faer colamd::order).
        let (t_ls, t_f) = pair(
            1,
            6,
            4,
            || {
                let r1 = colamd_order(n, n, black_box(a0.col_ptr()), black_box(a0.row_idx()))
                    .map_err(|e| e.to_string())?;
                let r2 = colamd_order_csc(black_box(a0.as_view())).map_err(|e| e.to_string())?;
                black_box((r1, r2));
                Ok(())
            },
            || {
                for _ in 0..2 {
                    faer_colamd_order(
                        &mut faer_perm,
                        &mut faer_inv,
                        black_box(a0_f.symbolic()),
                        FaerColamdControl::default(),
                        MemStack::new(&mut colamd_mem),
                    )
                    .map_err(|e| format!("{e:?}"))?;
                }
                black_box((&faer_perm, &faer_inv));
                Ok(())
            },
        )?;
        runner.record_bench("sparse COLAMD order + csc n=144", t_ls, t_f, Baseline::Faer);

        // Bench 2: SymbolicSparseLu + SparseLu factor/refactor/log_abs_det/det_sign vs faer LU.
        let sym_f = factorize_symbolic_lu(a0_f.symbolic(), Default::default())
            .map_err(|e| format!("{e:?}"))?;
        let mut num_f = NumericLu::<usize, f64>::new();
        let mut fac_mem = MemBuffer::new(
            sym_f.factorize_numeric_lu_scratch::<f64>(faer::Par::Seq, Default::default()),
        );
        let (t_ls, t_f) = pair(
            1,
            6,
            1,
            || {
                let s1 = SymbolicSparseLu::analyze(black_box(&a0)).map_err(|e| e.to_string())?;
                let s2 = SymbolicSparseLu::analyze_view(black_box(a0.as_view()))
                    .map_err(|e| e.to_string())?;
                let s3 = SymbolicSparseLu::analyze_with_order(
                    black_box(a0.as_view()),
                    black_box(o_raw.perm()),
                )
                .map_err(|e| e.to_string())?;
                let f1 = SparseLu::factor(black_box(&a1)).map_err(|e| e.to_string())?;
                let f2 =
                    SparseLu::factor_view(black_box(a1.as_view())).map_err(|e| e.to_string())?;
                let f3 = SparseLu::factor_with_pivot_threshold(black_box(&a1), 1.0)
                    .map_err(|e| e.to_string())?;
                let mut f4 =
                    SparseLu::factor_with_symbolic(&s1, black_box(a0.as_view()), 0.1, &mut ws)
                        .map_err(|e| e.to_string())?;
                f4.refactor_into(black_box(a1.as_view()), 0.1, &mut ws)
                    .map_err(|e| e.to_string())?;
                let ld = f4.log_abs_det();
                let sg = f4.det_sign();
                black_box((s2, s3, f1, f2, f3, ld, sg));
                Ok(())
            },
            || {
                let sf = factorize_symbolic_lu(black_box(a0_f.symbolic()), Default::default())
                    .map_err(|e| format!("{e:?}"))?;
                let lf1 = black_box(&a1_f).sp_lu().map_err(|e| format!("{e:?}"))?;
                let lf2 = sf
                    .factorize_numeric_lu(
                        &mut num_f,
                        black_box(a1_f.as_ref()),
                        faer::Par::Seq,
                        MemStack::new(&mut fac_mem),
                        Default::default(),
                    )
                    .map_err(|e| format!("{e:?}"))?;
                black_box((lf1, lf2));
                Ok(())
            },
        )?;
        runner.record_bench(
            "sparse SymbolicLu + SparseLu factor/refactor",
            t_ls,
            t_f,
            Baseline::Faer,
        );

        // Bench 3: SparseLu solve/solve_transpose/solve_mat (+ *_into) vs faer LuRef solves.
        let mut solve1_mem = MemBuffer::new(sym_f.solve_in_place_scratch::<f64>(1, faer::Par::Seq));
        let mut solve_t_mem =
            MemBuffer::new(sym_f.solve_transpose_in_place_scratch::<f64>(1, faer::Par::Seq));
        let mut solvem_mem =
            MemBuffer::new(sym_f.solve_in_place_scratch::<f64>(k_rhs, faer::Par::Seq));
        let lu_f_ref = sym_f
            .factorize_numeric_lu(
                &mut num_f,
                a1_f.as_ref(),
                faer::Par::Seq,
                MemStack::new(&mut fac_mem),
                Default::default(),
            )
            .map_err(|e| format!("{e:?}"))?;
        let mut xf1 = b_f.clone();
        let mut xft = bt_f.clone();
        let mut xfm = rhs_mat_f.clone();

        let (t_ls, t_f) = pair(
            1,
            6,
            4,
            || {
                let s1 = black_box(&lu_refac)
                    .solve(black_box(b))
                    .map_err(|e| e.to_string())?;
                let s2 = black_box(&lu_refac)
                    .solve_transpose(black_box(bt))
                    .map_err(|e| e.to_string())?;
                let s3 = black_box(&lu_refac)
                    .solve_mat(black_box(rhs_mat.as_ref()))
                    .map_err(|e| e.to_string())?;
                black_box(&lu_refac)
                    .solve_into(black_box(b), &mut x_in, &mut ws)
                    .map_err(|e| e.to_string())?;
                black_box(&lu_refac)
                    .solve_transpose_into(black_box(bt), &mut xt_in, &mut ws)
                    .map_err(|e| e.to_string())?;
                black_box(&lu_refac)
                    .solve_mat_into(black_box(rhs_mat.as_ref()), xm_in.as_mut(), &mut ws)
                    .map_err(|e| e.to_string())?;
                black_box((s1, s2, s3, &x_in, &xt_in, &xm_in));
                Ok(())
            },
            || {
                xf1.copy_from(&b_f);
                lu_f_ref.solve_in_place_with_conj(
                    faer::Conj::No,
                    xf1.as_mut(),
                    faer::Par::Seq,
                    MemStack::new(&mut solve1_mem),
                );
                xft.copy_from(&bt_f);
                lu_f_ref.solve_transpose_in_place_with_conj(
                    faer::Conj::No,
                    xft.as_mut(),
                    faer::Par::Seq,
                    MemStack::new(&mut solve_t_mem),
                );
                xfm.copy_from(&rhs_mat_f);
                lu_f_ref.solve_in_place_with_conj(
                    faer::Conj::No,
                    xfm.as_mut(),
                    faer::Par::Seq,
                    MemStack::new(&mut solvem_mem),
                );
                black_box((&xf1, &xft, &xfm));
                Ok(())
            },
        )?;
        runner.record_bench(
            "sparse SparseLu solve/t/mat (+_into) n=144",
            t_ls,
            t_f,
            Baseline::Faer,
        );
    }

    Ok(())
}
