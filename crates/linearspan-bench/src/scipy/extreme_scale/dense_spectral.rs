//! Dual-polarity extreme-scale (`1e-200` and `1e+200`) verification for dense spectral
//! decompositions (`SymEig`, `GenSymEig`, `ThinSvd`, `RealSchur`, `real_eigenvalues`,
//! `RandomizedSvd`, `RandomizedSymEig`), `LowRankWoodbury` + `woodbury_update`,
//! `WeightedOrthogonalProjector` / `WeightedOrthogonalProjectorView` / `WeightedMgsBasis`,
//! matrix equations, symmetric Toeplitz solvers, and Kronecker / Khatri-Rao products.

#![forbid(unsafe_code)]

use linearspan::{
    Cholesky, Col, ColRef, Complex64, GenSymEig, IndicatorSubspace, LowRankWoodbury, Mat, MatRef,
    Par, RandomizedSvd, RandomizedSvdBuffer, RandomizedSymEig, RandomizedSymEigBuffer, RealSchur,
    SymEig, SymEigBuffer, ThinSvd, ThinSvdBuffer, UnpivotedQr, WeightedMgsBasis,
    WeightedOrthogonalProjector, WeightedOrthogonalProjectorView, Workspace, blas,
    durbin_toeplitz_into, durbin_toeplitz_workspace_bytes, frobenius_norm, khatri_rao,
    khatri_rao_into, kronecker, kronecker_into, l2_norm, real_eigenvalues, solve_discrete_lyapunov,
    solve_discrete_lyapunov_into, solve_discrete_sylvester, solve_symmetric_toeplitz,
    solve_symmetric_toeplitz_into, symmetric_toeplitz_workspace_bytes, weighted_mgs_project,
    woodbury_update,
};

use crate::data::{
    gen_col, gen_contractive, gen_dense, gen_spd, gen_spd_toeplitz_first_col, gen_symmetric,
    ortho_err, rel_frob_diff_ls, rel_vec_diff,
};
use crate::oracles::{check_bitwise_eq_mat, check_bitwise_eq_slice};

fn err_s(e: linearspan::Error) -> String {
    e.to_string()
}

fn scale_mat(a: MatRef<'_, f64>, scale: f64) -> Mat<f64> {
    Mat::from_fn(a.nrows(), a.ncols(), |i, j| a[(i, j)] * scale)
}

fn scale_slice(xs: &[f64], scale: f64) -> Vec<f64> {
    xs.iter().map(|&v| v * scale).collect()
}

fn check_rel(ctx: &str, err: f64, tol: f64) -> Result<(), String> {
    if !err.is_finite() || err > tol {
        return Err(format!("{ctx}: err={err:.3e} > tol={tol:.3e}"));
    }
    Ok(())
}

fn check_scalar_rel(ctx: &str, got: f64, want: f64, tol: f64) -> Result<(), String> {
    if !got.is_finite() || !want.is_finite() {
        return Err(format!("{ctx}: non-finite got={got:e} want={want:e}"));
    }
    let err = if want == 0.0 {
        got.abs()
    } else {
        (got - want).abs() / want.abs().max(f64::MIN_POSITIVE)
    };
    check_rel(ctx, err, tol)
}

fn check_sym_bits(ctx: &str, m: MatRef<'_, f64>) -> Result<(), String> {
    if m.nrows() != m.ncols() {
        return Err(format!("{ctx}: non-square {}x{}", m.nrows(), m.ncols()));
    }
    for j in 0..m.ncols() {
        if !m[(j, j)].is_finite() {
            return Err(format!("{ctx}: non-finite diag ({j},{j})"));
        }
        if m[(j, j)] == 0.0 && m[(j, j)].to_bits() != 0.0_f64.to_bits() {
            return Err(format!("{ctx}: negative zero on diag ({j},{j})"));
        }
        for i in (j + 1)..m.nrows() {
            if !m[(i, j)].is_finite() || m[(i, j)].to_bits() != m[(j, i)].to_bits() {
                return Err(format!("{ctx}: bitwise asymmetry at ({i},{j})"));
            }
        }
    }
    Ok(())
}

fn check_eq_mat_bits(ctx: &str, a: MatRef<'_, f64>, b: MatRef<'_, f64>) -> Result<(), String> {
    if !check_bitwise_eq_mat(a, b) {
        return Err(format!("{ctx}: bitwise matrix mismatch"));
    }
    Ok(())
}

fn check_eq_slice_bits(ctx: &str, a: &[f64], b: &[f64]) -> Result<(), String> {
    if !check_bitwise_eq_slice(a, b) {
        return Err(format!("{ctx}: bitwise slice mismatch"));
    }
    Ok(())
}

fn householder_mat(n: usize) -> Mat<f64> {
    let u: Vec<f64> = (0..n)
        .map(|i| ((i + 1) as f64 * 0.73 + 0.19).sin())
        .collect();
    let un2: f64 = u.iter().map(|&v| v * v).sum();
    Mat::from_fn(n, n, |i, j| f64::from(i == j) - 2.0 * u[i] * u[j] / un2)
}

fn sym_from_spectrum(spectrum: &[f64]) -> Result<Mat<f64>, String> {
    let n = spectrum.len();
    let h = householder_mat(n);
    let hd = Mat::from_fn(n, n, |i, j| h[(i, j)] * spectrum[j]);
    let mut a = blas::gemm(hd.as_ref(), h.as_ref().transpose(), Par::Seq).map_err(err_s)?;
    for j in 0..n {
        for i in (j + 1)..n {
            let avg = 0.5 * (a[(i, j)] + a[(j, i)]);
            a[(i, j)] = avg;
            a[(j, i)] = avg;
        }
    }
    Ok(a)
}

fn build_low_rank_rect(m: usize, n: usize, sigmas: &[f64], seed: u64) -> Result<Mat<f64>, String> {
    let k = sigmas.len();
    let u_q = UnpivotedQr::factor(gen_dense(m, k, seed).as_ref())
        .and_then(|qr| qr.q_cols(0..k))
        .map_err(err_s)?;
    let v_q = UnpivotedQr::factor(gen_dense(n, k, seed + 1).as_ref())
        .and_then(|qr| qr.q_cols(0..k))
        .map_err(err_s)?;
    let us = Mat::from_fn(m, k, |i, j| u_q[(i, j)] * sigmas[j]);
    blas::gemm(us.as_ref(), v_q.as_ref().transpose(), Par::Seq).map_err(err_s)
}

fn build_low_rank_sym(n: usize, evals: &[f64], seed: u64) -> Result<Mat<f64>, String> {
    let k = evals.len();
    let q = UnpivotedQr::factor(gen_dense(n, k, seed).as_ref())
        .and_then(|qr| qr.q_cols(0..k))
        .map_err(err_s)?;
    let qd = Mat::from_fn(n, k, |i, j| q[(i, j)] * evals[j]);
    let mut a = blas::gemm(qd.as_ref(), q.as_ref().transpose(), Par::Seq).map_err(err_s)?;
    for j in 0..n {
        for i in (j + 1)..n {
            let avg = 0.5 * (a[(i, j)] + a[(j, i)]);
            a[(i, j)] = avg;
            a[(j, i)] = avg;
        }
    }
    Ok(a)
}

fn check_symeig_factor_and_stats() -> Result<(), String> {
    let n = 12_usize;
    let spd_base = gen_spd(n, 6341);
    let eig_ref = SymEig::factor(spd_base.as_ref()).map_err(err_s)?;
    let cond_ref = eig_ref.condition_number();
    let erank_ref = eig_ref.effective_rank();
    let pr_ref = eig_ref.participation_ratio();
    let mut eig_buf = SymEigBuffer::new();
    let mut ws = Workspace::new();

    for scale in [1e-200_f64, 1e200_f64] {
        let spd_s = scale_mat(spd_base.as_ref(), scale);
        let eig_seq = SymEig::factor_with_par(spd_s.as_ref(), Par::Seq).map_err(err_s)?;
        let eig_par = SymEig::factor_with_par(spd_s.as_ref(), Par::Threads(2)).map_err(err_s)?;
        let eig_into: &SymEig =
            SymEig::factor_into(spd_s.as_ref(), Par::Threads(2), &mut eig_buf, &mut ws)
                .map_err(err_s)?;

        check_eq_slice_bits(
            "SymEig 1T vs 2T evals",
            eig_seq.eigenvalues(),
            eig_par.eigenvalues(),
        )?;
        check_eq_mat_bits(
            "SymEig 1T vs 2T vecs",
            eig_seq.eigenvectors(),
            eig_par.eigenvectors(),
        )?;
        check_eq_slice_bits(
            "SymEig factor_into evals",
            eig_seq.eigenvalues(),
            eig_into.eigenvalues(),
        )?;
        check_eq_mat_bits(
            "SymEig factor_into vecs",
            eig_seq.eigenvectors(),
            eig_into.eigenvectors(),
        )?;

        check_rel("SymEig ortho", ortho_err(eig_seq.eigenvectors())?, 1e-12)?;
        let want_evals = scale_slice(eig_ref.eigenvalues(), scale);
        check_rel(
            "SymEig scaled evals",
            rel_vec_diff(eig_seq.eigenvalues(), &want_evals),
            1e-12,
        )?;
        let aq = blas::gemm(spd_base.as_ref(), eig_seq.eigenvectors(), Par::Seq).map_err(err_s)?;
        let ql = Mat::from_fn(n, n, |i, j| {
            eig_seq.eigenvectors()[(i, j)] * (eig_seq.eigenvalues()[j] / scale)
        });
        check_rel(
            "SymEig eigenpair residual",
            rel_frob_diff_ls(aq.as_ref(), ql.as_ref()),
            1e-12,
        )?;

        let vals_par_alloc =
            SymEig::eigenvalues_only_with_par(spd_s.as_ref(), Par::Threads(2)).map_err(err_s)?;
        let mut vals_into = vec![0.0_f64; n];
        SymEig::eigenvalues_only_into(spd_s.as_ref(), &mut vals_into, &mut ws).map_err(err_s)?;
        let mut vals_into_par = vec![0.0_f64; n];
        SymEig::eigenvalues_only_into_with_par(
            spd_s.as_ref(),
            &mut vals_into_par,
            Par::Threads(2),
            &mut ws,
        )
        .map_err(err_s)?;
        check_eq_slice_bits("SymEig evals_only into vs 2T", &vals_into, &vals_into_par)?;
        check_rel(
            "SymEig evals_only 2T",
            rel_vec_diff(&vals_par_alloc, &want_evals),
            1e-12,
        )?;
        check_rel(
            "SymEig evals_only into",
            rel_vec_diff(&vals_into, &want_evals),
            1e-12,
        )?;

        check_scalar_rel(
            "SymEig cond_num",
            eig_seq.condition_number(),
            cond_ref,
            1e-12,
        )?;
        check_scalar_rel(
            "SymEig effective_rank",
            eig_seq.effective_rank(),
            erank_ref,
            1e-12,
        )?;
        check_scalar_rel(
            "SymEig participation_ratio",
            eig_seq.participation_ratio(),
            pr_ref,
            1e-12,
        )?;
    }
    Ok(())
}

fn check_symeig_psd_and_matrix_funcs() -> Result<(), String> {
    let n_spd = 8_usize;
    let spd_base = gen_spd(n_spd, 6342);
    let eig_spd_ref = SymEig::factor(spd_base.as_ref()).map_err(err_s)?;
    let sqrt_ref = eig_spd_ref.sqrt_psd().map_err(err_s)?;
    let inv_sqrt_ref = eig_spd_ref.inv_sqrt_psd(None).map_err(err_s)?;
    let (pinv_ref, rank_ref) = eig_spd_ref.psd_pinv_with_rank(None).map_err(err_s)?;

    let ind_base = sym_from_spectrum(&[-2.0_f64, -0.5, 0.25, 1.5, 4.0, 8.0])?;
    let npsd_ref = SymEig::nearest_psd(ind_base.as_ref(), 0.5).map_err(err_s)?;
    let npsd_rel_ref =
        SymEig::nearest_psd_with_rel_floor(ind_base.as_ref(), 0.0, 0.125).map_err(err_s)?;
    let mut ws = Workspace::new();

    for scale in [1e-200_f64, 1e200_f64] {
        let spd_s = scale_mat(spd_base.as_ref(), scale);
        let eig_spd = SymEig::factor(spd_s.as_ref()).map_err(err_s)?;

        let sq_s = eig_spd.sqrt_psd().map_err(err_s)?;
        check_sym_bits("SymEig sqrt_psd", sq_s.as_ref())?;
        check_rel(
            "SymEig sqrt_psd",
            rel_frob_diff_ls(
                sq_s.as_ref(),
                scale_mat(sqrt_ref.as_ref(), scale.sqrt()).as_ref(),
            ),
            1e-12,
        )?;

        let isq_s = eig_spd.inv_sqrt_psd(None).map_err(err_s)?;
        check_sym_bits("SymEig inv_sqrt_psd", isq_s.as_ref())?;
        check_rel(
            "SymEig inv_sqrt_psd",
            rel_frob_diff_ls(
                isq_s.as_ref(),
                scale_mat(inv_sqrt_ref.as_ref(), 1.0 / scale.sqrt()).as_ref(),
            ),
            1e-12,
        )?;

        let (pinv_s, rank_s) = eig_spd.psd_pinv_with_rank(None).map_err(err_s)?;
        if rank_s != rank_ref {
            return Err(format!(
                "SymEig psd_pinv rank mismatch: {rank_s} != {rank_ref}"
            ));
        }
        check_sym_bits("SymEig psd_pinv", pinv_s.as_ref())?;
        check_rel(
            "SymEig psd_pinv",
            rel_frob_diff_ls(
                pinv_s.as_ref(),
                scale_mat(pinv_ref.as_ref(), 1.0 / scale).as_ref(),
            ),
            1e-12,
        )?;

        let ind_s = scale_mat(ind_base.as_ref(), scale);
        let eig_ind = SymEig::factor(ind_s.as_ref()).map_err(err_s)?;
        let proj_psd = eig_ind.project_psd(0.5 * scale).map_err(err_s)?;
        let near_psd = SymEig::nearest_psd(ind_s.as_ref(), 0.5 * scale).map_err(err_s)?;
        let mut near_psd_ip = ind_s.clone();
        SymEig::nearest_psd_in_place(near_psd_ip.as_mut(), 0.5 * scale, &mut ws).map_err(err_s)?;

        check_sym_bits("SymEig project_psd", proj_psd.as_ref())?;
        check_sym_bits("SymEig nearest_psd", near_psd.as_ref())?;
        check_eq_mat_bits(
            "SymEig nearest_psd vs in_place",
            near_psd.as_ref(),
            near_psd_ip.as_ref(),
        )?;
        let want_npsd = scale_mat(npsd_ref.as_ref(), scale);
        check_rel(
            "SymEig project_psd",
            rel_frob_diff_ls(proj_psd.as_ref(), want_npsd.as_ref()),
            1e-12,
        )?;
        check_rel(
            "SymEig nearest_psd",
            rel_frob_diff_ls(near_psd.as_ref(), want_npsd.as_ref()),
            1e-12,
        )?;

        let near_rel =
            SymEig::nearest_psd_with_rel_floor(ind_s.as_ref(), 0.0, 0.125).map_err(err_s)?;
        let mut near_rel_ip = ind_s.clone();
        SymEig::nearest_psd_with_rel_floor_in_place(near_rel_ip.as_mut(), 0.0, 0.125, &mut ws)
            .map_err(err_s)?;
        check_sym_bits("SymEig nearest_psd_rel", near_rel.as_ref())?;
        check_eq_mat_bits(
            "SymEig nearest_psd_rel vs ip",
            near_rel.as_ref(),
            near_rel_ip.as_ref(),
        )?;
        check_rel(
            "SymEig nearest_psd_rel",
            rel_frob_diff_ls(
                near_rel.as_ref(),
                scale_mat(npsd_rel_ref.as_ref(), scale).as_ref(),
            ),
            1e-12,
        )?;
        let eig_rel = SymEig::factor(near_rel.as_ref()).map_err(err_s)?;
        let want_rel_spec = scale_slice(&[1.0, 1.0, 1.0, 1.5, 4.0, 8.0], scale);
        check_rel(
            "SymEig nearest_psd_rel spec",
            rel_vec_diff(eig_rel.eigenvalues(), &want_rel_spec),
            1e-12,
        )?;

        let spd_kept = SymEig::nearest_psd(spd_s.as_ref(), 0.0).map_err(err_s)?;
        check_rel(
            "SymEig nearest_psd SPD",
            rel_frob_diff_ls(spd_kept.as_ref(), spd_s.as_ref()),
            1e-12,
        )?;
    }
    Ok(())
}

fn check_gensymeig() -> Result<(), String> {
    let n = 10_usize;
    let a_base = gen_symmetric(n, 6343);
    let b_base = gen_spd(n, 6344);
    let ref_g = GenSymEig::factor(a_base.as_ref(), b_base.as_ref()).map_err(err_s)?;
    let eye = Mat::from_fn(n, n, |i, j| f64::from(i == j));

    for scale in [1e-200_f64, 1e200_f64] {
        let a_s = scale_mat(a_base.as_ref(), scale);
        let b_s = scale_mat(b_base.as_ref(), scale);

        let g_both = GenSymEig::factor(a_s.as_ref(), b_s.as_ref()).map_err(err_s)?;
        let g_both_par = GenSymEig::factor_with_par(a_s.as_ref(), b_s.as_ref(), Par::Threads(2))
            .map_err(err_s)?;
        check_eq_slice_bits(
            "GenSymEig 1T vs 2T evals",
            g_both.eigenvalues(),
            g_both_par.eigenvalues(),
        )?;
        check_eq_mat_bits(
            "GenSymEig 1T vs 2T vecs",
            g_both.eigenvectors(),
            g_both_par.eigenvectors(),
        )?;
        check_rel(
            "GenSymEig (sA, sB) evals",
            rel_vec_diff(g_both.eigenvalues(), ref_g.eigenvalues()),
            1e-12,
        )?;

        let v_u = scale_mat(g_both.eigenvectors(), scale.sqrt());
        let bv = blas::gemm(b_base.as_ref(), v_u.as_ref(), Par::Seq).map_err(err_s)?;
        let vtbv = blas::gemm(v_u.as_ref().transpose(), bv.as_ref(), Par::Seq).map_err(err_s)?;
        check_rel(
            "GenSymEig B-ortho",
            rel_frob_diff_ls(vtbv.as_ref(), eye.as_ref()),
            1e-11,
        )?;
        let av = blas::gemm(a_base.as_ref(), v_u.as_ref(), Par::Seq).map_err(err_s)?;
        let bvl = Mat::from_fn(n, n, |i, j| bv[(i, j)] * g_both.eigenvalues()[j]);
        check_rel(
            "GenSymEig AV == BVL",
            rel_frob_diff_ls(av.as_ref(), bvl.as_ref()),
            1e-11,
        )?;

        let g_a =
            GenSymEig::factor_with_par(a_s.as_ref(), b_base.as_ref(), Par::Seq).map_err(err_s)?;
        check_rel(
            "GenSymEig (sA, B) evals",
            rel_vec_diff(g_a.eigenvalues(), &scale_slice(ref_g.eigenvalues(), scale)),
            1e-12,
        )?;
        let bv_a = blas::gemm(b_base.as_ref(), g_a.eigenvectors(), Par::Seq).map_err(err_s)?;
        let vtbv_a =
            blas::gemm(g_a.eigenvectors().transpose(), bv_a.as_ref(), Par::Seq).map_err(err_s)?;
        check_rel(
            "GenSymEig (sA, B) B-ortho",
            rel_frob_diff_ls(vtbv_a.as_ref(), eye.as_ref()),
            1e-11,
        )?;
    }
    Ok(())
}

fn check_thin_svd() -> Result<(), String> {
    let (m, n, nrhs) = (20_usize, 8_usize, 3_usize);
    let a_base = gen_dense(m, n, 6345);
    let x_true = gen_col(n, 6346);
    let b_base = blas::gemv(a_base.as_ref(), x_true.as_slice()).map_err(err_s)?;
    let x_mat_true = gen_dense(n, nrhs, 6347);
    let b_mat_base = blas::gemm(a_base.as_ref(), x_mat_true.as_ref(), Par::Seq).map_err(err_s)?;

    let svd_ref = ThinSvd::factor_thin(a_base.as_ref()).map_err(err_s)?;
    let cond_ref = svd_ref.condition_number();
    let pinv_ref = svd_ref.pinv(None).map_err(err_s)?;
    let mut svd_buf = ThinSvdBuffer::new();
    let mut ws = Workspace::new();

    for scale in [1e-200_f64, 1e200_f64] {
        let a_s = scale_mat(a_base.as_ref(), scale);
        let b_s = scale_slice(b_base.as_slice(), scale);
        let b_mat_s = scale_mat(b_mat_base.as_ref(), scale);

        let svd_seq = ThinSvd::factor_thin_with_par(a_s.as_ref(), Par::Seq).map_err(err_s)?;
        let svd_par =
            ThinSvd::factor_thin_with_par(a_s.as_ref(), Par::Threads(2)).map_err(err_s)?;
        let svd_into: &ThinSvd =
            ThinSvd::factor_thin_into(a_s.as_ref(), Par::Threads(2), &mut svd_buf, &mut ws)
                .map_err(err_s)?;

        check_eq_slice_bits(
            "ThinSvd 1T vs 2T svals",
            svd_seq.singular_values(),
            svd_par.singular_values(),
        )?;
        check_eq_slice_bits(
            "ThinSvd factor_into svals",
            svd_seq.singular_values(),
            svd_into.singular_values(),
        )?;
        check_eq_mat_bits("ThinSvd factor_into U", svd_seq.u(), svd_into.u())?;
        check_eq_mat_bits("ThinSvd factor_into V", svd_seq.v(), svd_into.v())?;

        check_rel("ThinSvd U ortho", ortho_err(svd_seq.u())?, 1e-12)?;
        check_rel("ThinSvd V ortho", ortho_err(svd_seq.v())?, 1e-12)?;
        let want_s = scale_slice(svd_ref.singular_values(), scale);
        check_rel(
            "ThinSvd scaled svals",
            rel_vec_diff(svd_seq.singular_values(), &want_s),
            1e-12,
        )?;
        let us = Mat::from_fn(m, n, |i, j| {
            svd_seq.u()[(i, j)] * (svd_seq.singular_values()[j] / scale)
        });
        let recon = blas::gemm(us.as_ref(), svd_seq.v().transpose(), Par::Seq).map_err(err_s)?;
        check_rel(
            "ThinSvd recon",
            rel_frob_diff_ls(recon.as_ref(), a_base.as_ref()),
            1e-12,
        )?;
        check_scalar_rel(
            "ThinSvd cond_num",
            svd_seq.condition_number(),
            cond_ref,
            1e-12,
        )?;

        let sv_par_alloc =
            ThinSvd::singular_values_only_with_par(a_s.as_ref(), Par::Threads(2)).map_err(err_s)?;
        let mut sv_into = vec![0.0_f64; n];
        ThinSvd::singular_values_only_into(a_s.as_ref(), &mut sv_into, &mut ws).map_err(err_s)?;
        let mut sv_into_par = vec![0.0_f64; n];
        ThinSvd::singular_values_only_into_with_par(
            a_s.as_ref(),
            &mut sv_into_par,
            Par::Threads(2),
            &mut ws,
        )
        .map_err(err_s)?;
        check_eq_slice_bits("ThinSvd sv_only into vs 2T", &sv_into, &sv_into_par)?;
        check_rel(
            "ThinSvd sv_only 2T",
            rel_vec_diff(&sv_par_alloc, &want_s),
            1e-12,
        )?;
        check_rel(
            "ThinSvd sv_only into",
            rel_vec_diff(&sv_into, &want_s),
            1e-12,
        )?;

        let mut pinv_s = Mat::zeros(n, m);
        svd_seq
            .pinv_into(None, pinv_s.as_mut(), Par::Seq, &mut ws)
            .map_err(err_s)?;
        check_rel(
            "ThinSvd pinv_into",
            rel_frob_diff_ls(
                pinv_s.as_ref(),
                scale_mat(pinv_ref.as_ref(), 1.0 / scale).as_ref(),
            ),
            1e-12,
        )?;

        let mut x_in = Col::zeros(n);
        svd_seq
            .solve_ls_into(ColRef::from_slice(&b_s), None, x_in.as_mut(), &mut ws)
            .map_err(err_s)?;
        check_rel(
            "ThinSvd solve_ls_into",
            rel_vec_diff(x_in.as_slice(), x_true.as_slice()),
            1e-11,
        )?;

        let xm_alloc = svd_seq
            .solve_ls_mat(b_mat_s.as_ref(), None)
            .map_err(err_s)?;
        let mut xm_into = Mat::zeros(n, nrhs);
        svd_seq
            .solve_ls_mat_into(b_mat_s.as_ref(), None, xm_into.as_mut(), Par::Seq, &mut ws)
            .map_err(err_s)?;
        check_eq_mat_bits(
            "ThinSvd solve_ls_mat vs into",
            xm_alloc.as_ref(),
            xm_into.as_ref(),
        )?;
        check_rel(
            "ThinSvd solve_ls_mat",
            rel_frob_diff_ls(xm_alloc.as_ref(), x_mat_true.as_ref()),
            1e-11,
        )?;

        let mut xm_ref = Mat::zeros(n, nrhs);
        ThinSvd::solve_ls_refined_into(
            a_s.as_ref(),
            b_mat_s.as_ref(),
            None,
            xm_ref.as_mut(),
            Par::Seq,
            &mut svd_buf,
            &mut ws,
        )
        .map_err(err_s)?;
        check_rel(
            "ThinSvd solve_ls_refined_into",
            rel_frob_diff_ls(xm_ref.as_ref(), x_mat_true.as_ref()),
            1e-12,
        )?;
    }
    Ok(())
}

fn sorted_complex(eigs: &[Complex64], inv_scale: f64) -> Vec<(f64, f64)> {
    let mut out: Vec<(f64, f64)> = eigs
        .iter()
        .map(|z| (z.re * inv_scale, z.im * inv_scale))
        .collect();
    out.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.total_cmp(&b.1)));
    out
}

fn check_schur_and_real_eigenvalues() -> Result<(), String> {
    let n = 8_usize;
    let mut t0 = Mat::zeros(n, n);
    // Two standardized 2x2 complex-conjugate blocks + four distinct real eigenvalues.
    t0[(0, 0)] = 1.5;
    t0[(0, 1)] = 2.0;
    t0[(1, 0)] = -2.0;
    t0[(1, 1)] = 1.5;
    t0[(2, 2)] = -1.0;
    t0[(2, 3)] = 0.75;
    t0[(3, 2)] = -0.75;
    t0[(3, 3)] = -1.0;
    t0[(4, 4)] = 3.0;
    t0[(5, 5)] = -2.5;
    t0[(6, 6)] = 0.5;
    t0[(7, 7)] = 4.0;
    for j in 0..n {
        for i in 0..j {
            if !((i == 0 && j == 1) || (i == 2 && j == 3)) {
                t0[(i, j)] = 0.25 * (((i * 3 + j * 5) % 7) as f64 - 3.0);
            }
        }
    }
    let h = householder_mat(n);
    let ht = blas::gemm(h.as_ref(), t0.as_ref(), Par::Seq).map_err(err_s)?;
    let a_base = blas::gemm(ht.as_ref(), h.as_ref().transpose(), Par::Seq).map_err(err_s)?;
    let ref_schur = RealSchur::factor(a_base.as_ref()).map_err(err_s)?;
    let ref_eigs = sorted_complex(ref_schur.eigenvalues(), 1.0);

    for scale in [1e-200_f64, 1e200_f64] {
        let a_s = scale_mat(a_base.as_ref(), scale);
        let schur = RealSchur::factor(a_s.as_ref()).map_err(err_s)?;
        let eigs_only = real_eigenvalues(a_s.as_ref()).map_err(err_s)?;

        check_rel("RealSchur Z ortho", ortho_err(schur.z())?, 1e-12)?;
        let t = schur.t();
        for j in 0..n {
            for i in (j + 2)..n {
                if t[(i, j)] != 0.0 {
                    return Err(format!("RealSchur T non-zero below subdiag at ({i},{j})"));
                }
            }
        }
        let mut complex_blocks = 0_usize;
        for i in 0..(n - 1) {
            if t[(i + 1, i)] != 0.0 {
                if i + 2 < n && t[(i + 2, i + 1)] != 0.0 {
                    return Err(format!("RealSchur adjacent subdiagonals at {i}"));
                }
                let (b, c) = (t[(i, i + 1)], t[(i + 1, i)]);
                let opp_sign = (b > 0.0 && c < 0.0) || (b < 0.0 && c > 0.0);
                if t[(i, i)] != t[(i + 1, i + 1)] || !opp_sign {
                    return Err(format!("RealSchur unstandardized 2x2 block at {i}"));
                }
                complex_blocks += 1;
            }
        }
        if complex_blocks != 2 {
            return Err(format!(
                "RealSchur expected 2 complex blocks, got {complex_blocks}"
            ));
        }

        let t_u = scale_mat(t, 1.0 / scale);
        let zt = blas::gemm(schur.z(), t_u.as_ref(), Par::Seq).map_err(err_s)?;
        let recon = blas::gemm(zt.as_ref(), schur.z().transpose(), Par::Seq).map_err(err_s)?;
        check_rel(
            "RealSchur Z T Z^T == A",
            rel_frob_diff_ls(recon.as_ref(), a_base.as_ref()),
            1e-12,
        )?;

        let got_schur = sorted_complex(schur.eigenvalues(), 1.0 / scale);
        let got_only = sorted_complex(&eigs_only, 1.0 / scale);
        for (idx, ((&r, &gs), &go)) in ref_eigs.iter().zip(&got_schur).zip(&got_only).enumerate() {
            let norm = (r.0 * r.0 + r.1 * r.1).sqrt().max(1.0);
            let ds = ((gs.0 - r.0).powi(2) + (gs.1 - r.1).powi(2)).sqrt() / norm;
            let do_err = ((go.0 - r.0).powi(2) + (go.1 - r.1).powi(2)).sqrt() / norm;
            check_rel(&format!("RealSchur eig[{idx}]"), ds, 1e-11)?;
            check_rel(&format!("real_eigenvalues[{idx}]"), do_err, 1e-11)?;
        }
    }
    Ok(())
}

fn check_randomized_spectral() -> Result<(), String> {
    let (m, n, rank, oversampling, n_power_iters) = (24_usize, 16_usize, 4_usize, 4_usize, 2_usize);
    let sigmas = [10.0_f64, 5.0, 2.0, 1.0];
    let a_svd_base = build_low_rank_rect(m, n, &sigmas, 6352)?;
    let omega_svd = gen_dense(n, rank + oversampling, 6353);

    let ns = 20_usize;
    let sym_evals = [12.0_f64, -7.0, 4.0, -2.0];
    let a_sym_base = build_low_rank_sym(ns, &sym_evals, 6355)?;
    let omega_sym = gen_dense(ns, rank + oversampling, 6356);

    let mut rsvd_buf = RandomizedSvdBuffer::new();
    let mut reig_buf = RandomizedSymEigBuffer::new();
    let mut ws = Workspace::new();

    for scale in [1e-200_f64, 1e200_f64] {
        let a_svd_s = scale_mat(a_svd_base.as_ref(), scale);
        let omega_svd_s = scale_mat(omega_svd.as_ref(), scale);
        let want_s = scale_slice(&sigmas, scale);

        let rsvd = RandomizedSvd::factor(a_svd_s.as_ref(), rank, oversampling, n_power_iters, 6351)
            .map_err(err_s)?;
        let rsvd_into: &RandomizedSvd = RandomizedSvd::factor_into(
            a_svd_s.as_ref(),
            rank,
            oversampling,
            n_power_iters,
            6351,
            Par::Threads(2),
            &mut rsvd_buf,
            &mut ws,
        )
        .map_err(err_s)?;
        let rsvd_om = RandomizedSvd::factor_with_omega(
            a_svd_s.as_ref(),
            omega_svd_s.as_ref(),
            rank,
            n_power_iters,
            Par::Seq,
        )
        .map_err(err_s)?;

        check_eq_slice_bits(
            "RandomizedSvd factor vs into s",
            rsvd.singular_values(),
            rsvd_into.singular_values(),
        )?;
        check_eq_mat_bits("RandomizedSvd factor vs into U", rsvd.u(), rsvd_into.u())?;
        check_eq_mat_bits("RandomizedSvd factor vs into V", rsvd.v(), rsvd_into.v())?;

        for (tag, svd) in [("seeded", &rsvd), ("omega", &rsvd_om)] {
            check_rel(
                &format!("RandomizedSvd {tag} U ortho"),
                ortho_err(svd.u())?,
                1e-12,
            )?;
            check_rel(
                &format!("RandomizedSvd {tag} V ortho"),
                ortho_err(svd.v())?,
                1e-12,
            )?;
            check_rel(
                &format!("RandomizedSvd {tag} svals"),
                rel_vec_diff(svd.singular_values(), &want_s),
                1e-11,
            )?;
            let us = Mat::from_fn(m, rank, |i, j| {
                svd.u()[(i, j)] * (svd.singular_values()[j] / scale)
            });
            let recon = blas::gemm(us.as_ref(), svd.v().transpose(), Par::Seq).map_err(err_s)?;
            check_rel(
                &format!("RandomizedSvd {tag} recon"),
                rel_frob_diff_ls(recon.as_ref(), a_svd_base.as_ref()),
                1e-11,
            )?;
        }

        let a_sym_s = scale_mat(a_sym_base.as_ref(), scale);
        let omega_sym_s = scale_mat(omega_sym.as_ref(), scale);
        let want_e = scale_slice(&sym_evals, scale);

        let reig =
            RandomizedSymEig::factor(a_sym_s.as_ref(), rank, oversampling, n_power_iters, 6354)
                .map_err(err_s)?;
        let reig_into: &RandomizedSymEig = RandomizedSymEig::factor_into(
            a_sym_s.as_ref(),
            rank,
            oversampling,
            n_power_iters,
            6354,
            Par::Threads(2),
            &mut reig_buf,
            &mut ws,
        )
        .map_err(err_s)?;
        let reig_om = RandomizedSymEig::factor_with_omega(
            a_sym_s.as_ref(),
            omega_sym_s.as_ref(),
            rank,
            n_power_iters,
            Par::Seq,
        )
        .map_err(err_s)?;

        check_eq_slice_bits(
            "RandomizedSymEig factor vs into evals",
            reig.eigenvalues(),
            reig_into.eigenvalues(),
        )?;
        check_eq_mat_bits(
            "RandomizedSymEig factor vs into vecs",
            reig.eigenvectors(),
            reig_into.eigenvectors(),
        )?;

        for (tag, eig) in [("seeded", &reig), ("omega", &reig_om)] {
            check_rel(
                &format!("RandomizedSymEig {tag} ortho"),
                ortho_err(eig.eigenvectors())?,
                1e-12,
            )?;
            check_rel(
                &format!("RandomizedSymEig {tag} evals"),
                rel_vec_diff(eig.eigenvalues(), &want_e),
                1e-11,
            )?;
            let av =
                blas::gemm(a_sym_base.as_ref(), eig.eigenvectors(), Par::Seq).map_err(err_s)?;
            let vl = Mat::from_fn(ns, rank, |i, j| {
                eig.eigenvectors()[(i, j)] * (eig.eigenvalues()[j] / scale)
            });
            check_rel(
                &format!("RandomizedSymEig {tag} Ritz"),
                rel_frob_diff_ls(av.as_ref(), vl.as_ref()),
                1e-11,
            )?;
        }
    }
    Ok(())
}

fn check_woodbury() -> Result<(), String> {
    let (n, r, nrhs) = (16_usize, 4_usize, 3_usize);
    let diag_base: Vec<f64> = (0..n).map(|i| 2.0 + 0.25 * (i as f64)).collect();
    let b_base = gen_dense(r, n, 6350);
    let alpha_base = 0.75_f64;
    let m_base = gen_spd(r, 6351);
    let u_base = gen_dense(n, r, 6352);
    let x_true = gen_col(n, 6353);
    let x_mat_true = gen_dense(n, nrhs, 6354);

    let btb = blas::gemm(b_base.as_ref().transpose(), b_base.as_ref(), Par::Seq).map_err(err_s)?;
    let h_lrd_base = Mat::from_fn(n, n, |i, j| {
        alpha_base * btb[(i, j)] + if i == j { diag_base[i] } else { 0.0 }
    });
    let um = blas::gemm(u_base.as_ref(), m_base.as_ref(), Par::Seq).map_err(err_s)?;
    let umut = blas::gemm(um.as_ref(), u_base.as_ref().transpose(), Par::Seq).map_err(err_s)?;
    let h_gen_base = Mat::from_fn(n, n, |i, j| {
        umut[(i, j)] + if i == j { diag_base[i] } else { 0.0 }
    });

    let rhs_lrd_base = blas::gemv(h_lrd_base.as_ref(), x_true.as_slice()).map_err(err_s)?;
    let rhs_lrd_mat_base =
        blas::gemm(h_lrd_base.as_ref(), x_mat_true.as_ref(), Par::Seq).map_err(err_s)?;
    let rhs_gen_base = blas::gemv(h_gen_base.as_ref(), x_true.as_slice()).map_err(err_s)?;
    let rhs_gen_mat_base =
        blas::gemm(h_gen_base.as_ref(), x_mat_true.as_ref(), Par::Seq).map_err(err_s)?;

    let ld_lrd_ref =
        LowRankWoodbury::factor_low_rank_plus_diag(alpha_base, b_base.as_ref(), &diag_base)
            .map_err(err_s)?
            .log_det();
    let ld_gen_ref = LowRankWoodbury::factor_general(&diag_base, u_base.as_ref(), m_base.as_ref())
        .map_err(err_s)?
        .log_det();

    let n_u = 6_usize;
    let a_inv_base = Cholesky::factor(gen_spd(n_u, 6355).as_ref())
        .and_then(|c| c.inverse())
        .map_err(err_s)?;
    let (u1, v1, c1_inv) = (
        gen_dense(n_u, 1, 6356),
        gen_dense(1, n_u, 6357),
        gen_spd(1, 6358),
    );
    let upd1_ref = woodbury_update(
        a_inv_base.as_ref(),
        u1.as_ref(),
        c1_inv.as_ref(),
        v1.as_ref(),
    )
    .map_err(err_s)?;
    let (u2, v2, c2_inv) = (
        gen_dense(n_u, 2, 6359),
        gen_dense(2, n_u, 6360),
        gen_spd(2, 6361),
    );
    let upd2_ref = woodbury_update(
        a_inv_base.as_ref(),
        u2.as_ref(),
        c2_inv.as_ref(),
        v2.as_ref(),
    )
    .map_err(err_s)?;
    let mut ws = Workspace::new();

    for scale in [1e-200_f64, 1e200_f64] {
        let diag_s = scale_slice(&diag_base, scale);
        let b_s = scale_mat(b_base.as_ref(), scale.sqrt());
        let u_s = scale_mat(u_base.as_ref(), scale.sqrt());
        let rhs_lrd_s = scale_slice(rhs_lrd_base.as_slice(), scale);
        let rhs_lrd_mat_s = scale_mat(rhs_lrd_mat_base.as_ref(), scale);
        let rhs_gen_s = scale_slice(rhs_gen_base.as_slice(), scale);
        let rhs_gen_mat_s = scale_mat(rhs_gen_mat_base.as_ref(), scale);

        let w_lrd = LowRankWoodbury::factor_low_rank_plus_diag(alpha_base, b_s.as_ref(), &diag_s)
            .map_err(err_s)?;
        let w_lrd_par = LowRankWoodbury::factor_low_rank_plus_diag_with_par(
            alpha_base * scale,
            b_base.as_ref(),
            &diag_s,
            Par::Threads(2),
        )
        .map_err(err_s)?;
        let w_gen = LowRankWoodbury::factor_general(&diag_s, u_s.as_ref(), m_base.as_ref())
            .map_err(err_s)?;
        let w_gen_par = LowRankWoodbury::factor_general_with_par(
            &diag_s,
            u_s.as_ref(),
            m_base.as_ref(),
            Par::Threads(2),
        )
        .map_err(err_s)?;

        let ld_shift = (n as f64) * scale.ln();
        check_scalar_rel(
            "Woodbury log_det lrd",
            w_lrd.log_det(),
            ld_lrd_ref + ld_shift,
            1e-11,
        )?;
        check_scalar_rel(
            "Woodbury log_det lrd_2T",
            w_lrd_par.log_det(),
            ld_lrd_ref + ld_shift,
            1e-11,
        )?;
        check_scalar_rel(
            "Woodbury log_det gen",
            w_gen.log_det(),
            ld_gen_ref + ld_shift,
            1e-11,
        )?;
        check_scalar_rel(
            "Woodbury log_det gen_2T",
            w_gen_par.log_det(),
            ld_gen_ref + ld_shift,
            1e-11,
        )?;

        let x_lrd = w_lrd.solve(&rhs_lrd_s).map_err(err_s)?;
        let mut x_lrd_ip = rhs_lrd_s.clone();
        w_lrd
            .solve_in_place(&mut x_lrd_ip, &mut ws)
            .map_err(err_s)?;
        check_eq_slice_bits("Woodbury solve vs ip", x_lrd.as_slice(), &x_lrd_ip)?;
        check_rel(
            "Woodbury solve lrd",
            rel_vec_diff(x_lrd.as_slice(), x_true.as_slice()),
            1e-11,
        )?;
        let x_lrd_par = w_lrd_par.solve(&rhs_lrd_s).map_err(err_s)?;
        check_rel(
            "Woodbury solve lrd_2T",
            rel_vec_diff(x_lrd_par.as_slice(), x_true.as_slice()),
            1e-11,
        )?;

        let xm_lrd = w_lrd.solve_mat(rhs_lrd_mat_s.as_ref()).map_err(err_s)?;
        let mut xm_lrd_in = Mat::zeros(n, nrhs);
        w_lrd
            .solve_mat_into(rhs_lrd_mat_s.as_ref(), xm_lrd_in.as_mut(), &mut ws)
            .map_err(err_s)?;
        check_eq_mat_bits(
            "Woodbury solve_mat vs into",
            xm_lrd.as_ref(),
            xm_lrd_in.as_ref(),
        )?;
        check_rel(
            "Woodbury solve_mat lrd",
            rel_frob_diff_ls(xm_lrd.as_ref(), x_mat_true.as_ref()),
            1e-11,
        )?;

        let x_gen = w_gen.solve(&rhs_gen_s).map_err(err_s)?;
        let mut x_gen_ip = rhs_gen_s.clone();
        w_gen_par
            .solve_in_place(&mut x_gen_ip, &mut ws)
            .map_err(err_s)?;
        check_rel(
            "Woodbury solve gen",
            rel_vec_diff(x_gen.as_slice(), x_true.as_slice()),
            1e-11,
        )?;
        check_rel(
            "Woodbury solve_ip gen_2T",
            rel_vec_diff(&x_gen_ip, x_true.as_slice()),
            1e-11,
        )?;
        let xm_gen = w_gen.solve_mat(rhs_gen_mat_s.as_ref()).map_err(err_s)?;
        let mut xm_gen_in = Mat::zeros(n, nrhs);
        w_gen_par
            .solve_mat_into(rhs_gen_mat_s.as_ref(), xm_gen_in.as_mut(), &mut ws)
            .map_err(err_s)?;
        check_rel(
            "Woodbury solve_mat gen",
            rel_frob_diff_ls(xm_gen.as_ref(), x_mat_true.as_ref()),
            1e-11,
        )?;
        check_rel(
            "Woodbury solve_mat_in gen",
            rel_frob_diff_ls(xm_gen_in.as_ref(), x_mat_true.as_ref()),
            1e-11,
        )?;

        let a_inv_s = scale_mat(a_inv_base.as_ref(), scale);
        let c1_inv_s = scale_mat(c1_inv.as_ref(), scale);
        let c2_inv_s = scale_mat(c2_inv.as_ref(), scale);
        let upd1_s = woodbury_update(
            a_inv_s.as_ref(),
            u1.as_ref(),
            c1_inv_s.as_ref(),
            v1.as_ref(),
        )
        .map_err(err_s)?;
        let upd2_s = woodbury_update(
            a_inv_s.as_ref(),
            u2.as_ref(),
            c2_inv_s.as_ref(),
            v2.as_ref(),
        )
        .map_err(err_s)?;
        check_rel(
            "woodbury_update k=1",
            rel_frob_diff_ls(
                upd1_s.as_ref(),
                scale_mat(upd1_ref.as_ref(), scale).as_ref(),
            ),
            1e-11,
        )?;
        check_rel(
            "woodbury_update k=2",
            rel_frob_diff_ls(
                upd2_s.as_ref(),
                scale_mat(upd2_ref.as_ref(), scale).as_ref(),
            ),
            1e-11,
        )?;
    }
    Ok(())
}

fn check_wop_view_and_mat_in_place() -> Result<(), String> {
    let (m, num_blocks, k, nrhs) = (36_usize, 4_usize, 4_usize, 3_usize);
    let block_ids: Vec<usize> = (0..m).map(|i| i % num_blocks).collect();
    let ind = IndicatorSubspace::Partition {
        block_ids: &block_ids,
        num_blocks,
    };
    let w_base: Vec<f64> = (0..m)
        .map(|i| 0.5 + 0.25 * ((i * 3 + 1) % 7) as f64)
        .collect();
    let x_base = gen_dense(m, k, 6362);
    let y_base = gen_col(m, 6363);
    let ym_base = gen_dense(m, nrhs, 6364);

    let p_ref = WeightedOrthogonalProjector::build(m, ind, Some(&w_base), x_base.as_ref(), None)
        .map_err(err_s)?;
    let y_ref = p_ref.project(y_base.as_slice()).map_err(err_s)?;
    let ym_ref = p_ref.project_mat(ym_base.as_ref()).map_err(err_s)?;

    let build_bytes =
        WeightedOrthogonalProjector::build_workspace_bytes(m, num_blocks, k).map_err(err_s)?;
    let proj_bytes = WeightedOrthogonalProjector::project_workspace_bytes(k).map_err(err_s)?;
    let mat_bytes =
        WeightedOrthogonalProjector::mat_project_workspace_bytes(m, k, nrhs).map_err(err_s)?;
    let frame_total = build_bytes + mat_bytes.max(proj_bytes);
    let mut ws_view = Workspace::with_capacity_bytes(frame_total).map_err(err_s)?;
    let mut ws_view_fr = Workspace::with_capacity_bytes(frame_total).map_err(err_s)?;
    let mut ws_op = Workspace::with_capacity_bytes(mat_bytes.max(proj_bytes)).map_err(err_s)?;

    for scale in [1e-200_f64, 1e200_f64] {
        let w_s = scale_slice(&w_base, scale);
        let x_s = scale_mat(x_base.as_ref(), scale);
        let y_s = scale_slice(y_base.as_slice(), scale);
        let ym_s = scale_mat(ym_base.as_ref(), scale);

        let proj = WeightedOrthogonalProjector::build(m, ind, Some(&w_s), x_s.as_ref(), None)
            .map_err(err_s)?;
        let mut ym_own_ip = ym_s.clone();
        proj.project_mat_in_place(ym_own_ip.as_mut(), &mut ws_op)
            .map_err(err_s)?;
        let mut ym_own_fr = ym_s.clone();
        proj.project_mat_in_place_with_frame(ym_own_fr.as_mut(), ws_op.scope())
            .map_err(err_s)?;
        check_eq_mat_bits(
            "WOP mat_in_place vs frame",
            ym_own_ip.as_ref(),
            ym_own_fr.as_ref(),
        )?;

        let (view_raw, mut rem) = WeightedOrthogonalProjector::build_into(
            m,
            ind,
            Some(&w_s),
            x_s.as_ref(),
            None,
            ws_view.scope(),
        )
        .map_err(err_s)?;
        let view: WeightedOrthogonalProjectorView<'_> = view_raw;

        let vp_alloc = view.project(&y_s).map_err(err_s)?;
        let mut vp_ip = y_s.clone();
        view.project_in_place(&mut vp_ip, &mut ws_op)
            .map_err(err_s)?;
        let mut vp_fr = y_s.clone();
        view.project_in_place_with_frame(&mut vp_fr, rem.reborrow())
            .map_err(err_s)?;

        let vpm_alloc = view.project_mat(ym_s.as_ref()).map_err(err_s)?;
        let mut vpm_into = Mat::zeros(m, nrhs);
        view.project_mat_into(ym_s.as_ref(), vpm_into.as_mut(), &mut ws_op)
            .map_err(err_s)?;
        let mut vpm_into_fr = Mat::zeros(m, nrhs);
        view.project_mat_into_with_frame(ym_s.as_ref(), vpm_into_fr.as_mut(), rem.reborrow())
            .map_err(err_s)?;
        let mut vpm_ip = ym_s.clone();
        view.project_mat_in_place(vpm_ip.as_mut(), &mut ws_op)
            .map_err(err_s)?;
        let mut vpm_ip_fr = ym_s.clone();
        view.project_mat_in_place_with_frame(vpm_ip_fr.as_mut(), rem.reborrow())
            .map_err(err_s)?;

        let (view_fr_raw, mut rem_fr) = WeightedOrthogonalProjector::build_full_rank_into(
            m,
            ind,
            Some(&w_s),
            x_s.as_ref(),
            None,
            ws_view_fr.scope(),
        )
        .map_err(err_s)?;
        let view_fr: WeightedOrthogonalProjectorView<'_> = view_fr_raw;
        let mut vfr_ip = y_s.clone();
        view_fr
            .project_in_place_with_frame(&mut vfr_ip, rem_fr.reborrow())
            .map_err(err_s)?;
        let mut vfr_mat_ip = ym_s.clone();
        view_fr
            .project_mat_in_place_with_frame(vfr_mat_ip.as_mut(), rem_fr.reborrow())
            .map_err(err_s)?;

        check_eq_slice_bits("View vec alloc vs ip", vp_alloc.as_slice(), &vp_ip)?;
        check_eq_slice_bits("View vec alloc vs frame", vp_alloc.as_slice(), &vp_fr)?;
        check_eq_slice_bits("View build_into vs fr vec", vp_alloc.as_slice(), &vfr_ip)?;
        check_eq_mat_bits(
            "View mat vs owned ip",
            vpm_alloc.as_ref(),
            ym_own_ip.as_ref(),
        )?;
        check_eq_mat_bits("View mat vs into", vpm_alloc.as_ref(), vpm_into.as_ref())?;
        check_eq_mat_bits(
            "View mat vs into_frame",
            vpm_alloc.as_ref(),
            vpm_into_fr.as_ref(),
        )?;
        check_eq_mat_bits("View mat vs ip", vpm_alloc.as_ref(), vpm_ip.as_ref())?;
        check_eq_mat_bits(
            "View mat vs ip_frame",
            vpm_alloc.as_ref(),
            vpm_ip_fr.as_ref(),
        )?;
        check_eq_mat_bits(
            "View build_fr mat parity",
            vpm_alloc.as_ref(),
            vfr_mat_ip.as_ref(),
        )?;

        check_rel(
            "View project scale",
            rel_vec_diff(vp_alloc.as_slice(), &scale_slice(y_ref.as_slice(), scale)),
            1e-12,
        )?;
        check_rel(
            "View project_mat scale",
            rel_frob_diff_ls(
                vpm_alloc.as_ref(),
                scale_mat(ym_ref.as_ref(), scale).as_ref(),
            ),
            1e-12,
        )?;

        let yp_u = scale_slice(vp_alloc.as_slice(), 1.0 / scale);
        for b in 0..num_blocks {
            let block_dot: f64 = (0..m)
                .filter(|&i| block_ids[i] == b)
                .map(|i| w_base[i] * yp_u[i])
                .sum();
            check_rel("View block W-ortho", block_dot.abs(), 1e-11)?;
        }
        for j in 0..k {
            let col_dot: f64 = (0..m).map(|i| w_base[i] * x_base[(i, j)] * yp_u[i]).sum();
            check_rel("View basis W-ortho", col_dot.abs(), 1e-11)?;
        }
    }
    Ok(())
}

fn check_weighted_mgs() -> Result<(), String> {
    let (m, k) = (24_usize, 4_usize);
    let x_base = gen_dense(m, k, 6365);
    let w_base: Vec<f64> = (0..m)
        .map(|i| 0.5 + 0.125 * ((i * 5 + 1) % 9) as f64)
        .collect();
    let y_base = gen_col(m, 6366);
    let r_ref = weighted_mgs_project(
        x_base.as_ref(),
        Some(&w_base),
        y_base.as_slice(),
        WeightedMgsBasis::DEFAULT_REL_TOL,
    )
    .map_err(err_s)?;

    for scale in [1e-200_f64, 1e200_f64] {
        let x_s = scale_mat(x_base.as_ref(), scale);
        let w_s = scale_slice(&w_base, scale);
        let y_s = scale_slice(y_base.as_slice(), scale);

        let mgs =
            WeightedMgsBasis::build(x_s.as_ref(), Some(&w_s), WeightedMgsBasis::DEFAULT_REL_TOL)
                .map_err(err_s)?;
        let mgs_fr = WeightedMgsBasis::build_full_rank(
            x_s.as_ref(),
            Some(&w_s),
            WeightedMgsBasis::DEFAULT_REL_TOL,
        )
        .map_err(err_s)?;
        if mgs.rank() != k || mgs_fr.rank() != k {
            return Err(format!(
                "WeightedMgsBasis rank mismatch: {} / {}",
                mgs.rank(),
                mgs_fr.rank()
            ));
        }

        let r_alloc = mgs.project_residual(&y_s).map_err(err_s)?;
        let mut r_into = vec![0.0_f64; m];
        mgs_fr
            .project_residual_into(&y_s, &mut r_into)
            .map_err(err_s)?;
        let mut r_ip = y_s.clone();
        mgs.project_residual_in_place(&mut r_ip).map_err(err_s)?;
        let r_one = weighted_mgs_project(
            x_s.as_ref(),
            Some(&w_s),
            &y_s,
            WeightedMgsBasis::DEFAULT_REL_TOL,
        )
        .map_err(err_s)?;

        check_eq_slice_bits("WeightedMgs alloc vs into", r_alloc.as_slice(), &r_into)?;
        check_eq_slice_bits("WeightedMgs alloc vs ip", r_alloc.as_slice(), &r_ip)?;
        check_eq_slice_bits(
            "WeightedMgs vs oneshot",
            r_alloc.as_slice(),
            r_one.as_slice(),
        )?;
        check_rel(
            "WeightedMgs scale",
            rel_vec_diff(r_alloc.as_slice(), &scale_slice(r_ref.as_slice(), scale)),
            1e-12,
        )?;

        let r_u = scale_slice(r_alloc.as_slice(), 1.0 / scale);
        for j in 0..k {
            let dot: f64 = (0..m).map(|i| w_base[i] * x_base[(i, j)] * r_u[i]).sum();
            check_rel("WeightedMgs W-ortho", dot.abs(), 1e-11)?;
        }
    }
    Ok(())
}

fn check_matrix_equations() -> Result<(), String> {
    let n = 8_usize;
    let a_lyap = gen_contractive(n, 6370);
    let q_base = gen_spd(n, 6371);
    let x_lyap_ref = solve_discrete_lyapunov(a_lyap.as_ref(), q_base.as_ref()).map_err(err_s)?;

    let (ms, ns) = (6_usize, 5_usize);
    let a_syl = gen_contractive(ms, 6372);
    let b_syl = gen_contractive(ns, 6373);
    let c_syl_base = gen_dense(ms, ns, 6374);
    let x_syl_ref = solve_discrete_sylvester(a_syl.as_ref(), b_syl.as_ref(), c_syl_base.as_ref())
        .map_err(err_s)?;

    let (m_nc, n_nc) = (5_usize, 4_usize);
    let a_noise = gen_dense(m_nc, m_nc, 6375);
    let b_noise = gen_dense(n_nc, n_nc, 6376);
    let a_nc = Mat::from_fn(m_nc, m_nc, |i, j| {
        (if i == j { 1.4 } else { 0.0 }) + 0.08 * a_noise[(i, j)]
    });
    let b_nc = Mat::from_fn(n_nc, n_nc, |i, j| {
        (if i == j { 1.3 } else { 0.0 }) + 0.08 * b_noise[(i, j)]
    });
    let c_nc_base = gen_dense(m_nc, n_nc, 6377);
    let x_nc_ref = solve_discrete_sylvester(a_nc.as_ref(), b_nc.as_ref(), c_nc_base.as_ref())
        .map_err(err_s)?;
    let mut ws = Workspace::new();

    for scale in [1e-200_f64, 1e200_f64] {
        let q_s = scale_mat(q_base.as_ref(), scale);
        let x_alloc = solve_discrete_lyapunov(a_lyap.as_ref(), q_s.as_ref()).map_err(err_s)?;
        let mut x_into_seq = Mat::zeros(n, n);
        solve_discrete_lyapunov_into(
            a_lyap.as_ref(),
            q_s.as_ref(),
            x_into_seq.as_mut(),
            Par::Seq,
            &mut ws,
        )
        .map_err(err_s)?;
        let mut x_into_par = Mat::zeros(n, n);
        solve_discrete_lyapunov_into(
            a_lyap.as_ref(),
            q_s.as_ref(),
            x_into_par.as_mut(),
            Par::Threads(2),
            &mut ws,
        )
        .map_err(err_s)?;

        check_sym_bits("lyapunov sym", x_alloc.as_ref())?;
        check_sym_bits("lyapunov_into sym", x_into_seq.as_ref())?;
        check_eq_mat_bits(
            "lyapunov_into 1T vs 2T",
            x_into_seq.as_ref(),
            x_into_par.as_ref(),
        )?;
        let want_lyap = scale_mat(x_lyap_ref.as_ref(), scale);
        check_rel(
            "lyapunov scale",
            rel_frob_diff_ls(x_alloc.as_ref(), want_lyap.as_ref()),
            1e-12,
        )?;
        check_rel(
            "lyapunov_into scale",
            rel_frob_diff_ls(x_into_seq.as_ref(), want_lyap.as_ref()),
            1e-12,
        )?;

        let xu = scale_mat(x_alloc.as_ref(), 1.0 / scale);
        let ax = blas::gemm(a_lyap.as_ref(), xu.as_ref(), Par::Seq).map_err(err_s)?;
        let axat = blas::gemm(ax.as_ref(), a_lyap.as_ref().transpose(), Par::Seq).map_err(err_s)?;
        let res = Mat::from_fn(n, n, |i, j| xu[(i, j)] - axat[(i, j)] - q_base[(i, j)]);
        let res_rel = frobenius_norm(res.as_ref()).map_err(err_s)?
            / frobenius_norm(xu.as_ref()).map_err(err_s)?;
        check_rel("lyapunov residual", res_rel, 1e-12)?;

        let c_syl_s = scale_mat(c_syl_base.as_ref(), scale);
        let x_syl = solve_discrete_sylvester(a_syl.as_ref(), b_syl.as_ref(), c_syl_s.as_ref())
            .map_err(err_s)?;
        check_rel(
            "sylvester contractive",
            rel_frob_diff_ls(
                x_syl.as_ref(),
                scale_mat(x_syl_ref.as_ref(), scale).as_ref(),
            ),
            1e-12,
        )?;
        let xsu = scale_mat(x_syl.as_ref(), 1.0 / scale);
        let axs = blas::gemm(a_syl.as_ref(), xsu.as_ref(), Par::Seq).map_err(err_s)?;
        let axsb = blas::gemm(axs.as_ref(), b_syl.as_ref(), Par::Seq).map_err(err_s)?;
        let syl_res = Mat::from_fn(ms, ns, |i, j| {
            xsu[(i, j)] - axsb[(i, j)] - c_syl_base[(i, j)]
        });
        let syl_rel = frobenius_norm(syl_res.as_ref()).map_err(err_s)?
            / frobenius_norm(xsu.as_ref()).map_err(err_s)?;
        check_rel("sylvester residual", syl_rel, 1e-12)?;

        let c_nc_s = scale_mat(c_nc_base.as_ref(), scale);
        let x_nc = solve_discrete_sylvester(a_nc.as_ref(), b_nc.as_ref(), c_nc_s.as_ref())
            .map_err(err_s)?;
        check_rel(
            "sylvester Bartels-Stewart",
            rel_frob_diff_ls(x_nc.as_ref(), scale_mat(x_nc_ref.as_ref(), scale).as_ref()),
            1e-11,
        )?;
    }
    Ok(())
}

fn check_toeplitz() -> Result<(), String> {
    let n = 16_usize;
    let r_base = gen_spd_toeplitz_first_col(n + 1, 0.72);
    let x_true = gen_col(n, 6378);
    let b_base: Vec<f64> = (0..n)
        .map(|i| (0..n).map(|j| r_base[i.abs_diff(j)] * x_true[j]).sum())
        .collect();

    let ws_bytes = symmetric_toeplitz_workspace_bytes(n)
        .map_err(err_s)?
        .max(durbin_toeplitz_workspace_bytes(n).map_err(err_s)?);
    let mut ws = Workspace::with_capacity_bytes(ws_bytes).map_err(err_s)?;

    let mut d_sol_ref = vec![0.0_f64; n];
    let mut d_refl_ref = vec![0.0_f64; n];
    let schur_ref = durbin_toeplitz_into(&r_base, &mut d_sol_ref, Some(&mut d_refl_ref), &mut ws)
        .map_err(err_s)?;

    for scale in [1e-200_f64, 1e200_f64] {
        let r_s = scale_slice(&r_base, scale);
        let b_s = scale_slice(&b_base, scale);

        let x_alloc = solve_symmetric_toeplitz(&r_s[..n], &b_s).map_err(err_s)?;
        let mut x_into = vec![0.0_f64; n];
        solve_symmetric_toeplitz_into(&r_s[..n], &b_s, &mut x_into, &mut ws).map_err(err_s)?;
        check_eq_slice_bits("toeplitz alloc vs into", x_alloc.as_slice(), &x_into)?;
        check_rel(
            "toeplitz solve",
            rel_vec_diff(x_alloc.as_slice(), x_true.as_slice()),
            1e-12,
        )?;

        let mut d_sol_s = vec![0.0_f64; n];
        let mut d_refl_s = vec![0.0_f64; n];
        let schur_s = durbin_toeplitz_into(&r_s, &mut d_sol_s, Some(&mut d_refl_s), &mut ws)
            .map_err(err_s)?;
        check_rel("durbin sol", rel_vec_diff(&d_sol_s, &d_sol_ref), 1e-12)?;
        check_rel(
            "durbin reflections",
            rel_vec_diff(&d_refl_s, &d_refl_ref),
            1e-12,
        )?;
        if !d_refl_s.iter().all(|&k| k.is_finite() && k.abs() < 1.0) {
            return Err(format!(
                "durbin reflection outside (-1, 1) at scale={scale:e}"
            ));
        }
        check_scalar_rel("durbin schur_res", schur_s / scale, schur_ref, 1e-12)?;
        let res: Vec<f64> = (0..n)
            .map(|i| {
                let tx: f64 = (0..n).map(|j| r_base[i.abs_diff(j)] * d_sol_s[j]).sum();
                tx - r_base[i + 1]
            })
            .collect();
        check_rel(
            "durbin T*x == r[1..]",
            l2_norm(&res) / l2_norm(&r_base[1..]),
            1e-12,
        )?;
    }
    Ok(())
}

fn check_kronecker_and_khatri_rao() -> Result<(), String> {
    let (m1, m2, k) = (3_usize, 4_usize, 2_usize);
    let a_base = Mat::from_fn(m1, k, |i, j| {
        let sign = if (i + j).is_multiple_of(2) { 1.0 } else { -1.0 };
        sign * (1.25 + 0.375 * (i as f64) + 0.5 * (j as f64))
    });
    let b_base = Mat::from_fn(m2, k, |i, j| {
        let sign = if (i + 2 * j).is_multiple_of(2) {
            1.0
        } else {
            -1.0
        };
        sign * (1.5 + 0.25 * (i as f64) + 0.625 * (j as f64))
    });
    let kron_ref = kronecker(a_base.as_ref(), b_base.as_ref()).map_err(err_s)?;
    let kr_ref = khatri_rao(a_base.as_ref(), b_base.as_ref()).map_err(err_s)?;

    for scale in [1e-200_f64, 1e200_f64] {
        let a_s = scale_mat(a_base.as_ref(), scale);
        let b_inv = scale_mat(b_base.as_ref(), 1.0 / scale);

        let kron_a = kronecker(a_s.as_ref(), b_base.as_ref()).map_err(err_s)?;
        let mut kron_a_in = Mat::zeros(m1 * m2, k * k);
        kronecker_into(a_s.as_ref(), b_base.as_ref(), kron_a_in.as_mut()).map_err(err_s)?;
        check_eq_mat_bits("kron alloc vs into", kron_a.as_ref(), kron_a_in.as_ref())?;
        check_rel(
            "kron scaled",
            rel_frob_diff_ls(
                kron_a.as_ref(),
                scale_mat(kron_ref.as_ref(), scale).as_ref(),
            ),
            1e-14,
        )?;

        let kr_a = khatri_rao(a_s.as_ref(), b_base.as_ref()).map_err(err_s)?;
        let mut kr_a_in = Mat::zeros(m1 * m2, k);
        khatri_rao_into(a_s.as_ref(), b_base.as_ref(), kr_a_in.as_mut()).map_err(err_s)?;
        check_eq_mat_bits("khatri alloc vs into", kr_a.as_ref(), kr_a_in.as_ref())?;
        check_rel(
            "khatri scaled",
            rel_frob_diff_ls(kr_a.as_ref(), scale_mat(kr_ref.as_ref(), scale).as_ref()),
            1e-14,
        )?;

        let kron_b = kronecker(a_s.as_ref(), b_inv.as_ref()).map_err(err_s)?;
        let mut kron_b_in = Mat::zeros(m1 * m2, k * k);
        kronecker_into(a_s.as_ref(), b_inv.as_ref(), kron_b_in.as_mut()).map_err(err_s)?;
        check_eq_mat_bits("kron opposing parity", kron_b.as_ref(), kron_b_in.as_ref())?;
        check_rel(
            "kron opposing",
            rel_frob_diff_ls(kron_b.as_ref(), kron_ref.as_ref()),
            1e-14,
        )?;

        let kr_b = khatri_rao(a_s.as_ref(), b_inv.as_ref()).map_err(err_s)?;
        let mut kr_b_in = Mat::zeros(m1 * m2, k);
        khatri_rao_into(a_s.as_ref(), b_inv.as_ref(), kr_b_in.as_mut()).map_err(err_s)?;
        check_eq_mat_bits("khatri opposing parity", kr_b.as_ref(), kr_b_in.as_ref())?;
        check_rel(
            "khatri opposing",
            rel_frob_diff_ls(kr_b.as_ref(), kr_ref.as_ref()),
            1e-14,
        )?;
    }
    Ok(())
}

/// Verify dual-polarity extreme-scale (`1e-200` and `1e+200`) numerical invariants across all 75
/// dense spectral, Woodbury, projector, matrix-equation, Toeplitz, and Kronecker/Khatri-Rao APIs.
pub(super) fn check_dense_spectral_extreme_scale() -> Result<(), String> {
    check_symeig_factor_and_stats()?;
    check_symeig_psd_and_matrix_funcs()?;
    check_gensymeig()?;
    check_thin_svd()?;
    check_schur_and_real_eigenvalues()?;
    check_randomized_spectral()?;
    check_woodbury()?;
    check_wop_view_and_mat_in_place()?;
    check_weighted_mgs()?;
    check_matrix_equations()?;
    check_toeplitz()?;
    check_kronecker_and_khatri_rao()?;
    Ok(())
}
