//! Differential oracle suite comparing `linearspan` against `faer 0.23` across BLAS-3,
//! dense decompositions (both QR and Divide-and-Conquer paths), generalized EVD, Real Schur,
//! banded SPD + Takahashi trace, simplicial sparse Cholesky, and Jacobi-PCG, plus an honest
//! local Python/SciPy availability probe.

#![allow(
    clippy::print_stdout,
    reason = "CLI oracle harness prints human-readable differential verification tables to stdout"
)]

use std::process::Command;

use faer::linalg::matmul as faer_matmul;
use faer::linalg::solvers::{DenseSolveCore, Solve, SolveLstsq};
use faer::{Accum, Side};
use linearspan::{
    BandedCholesky, Cholesky, ColPivQr, Complex64, GenSymEig, Lu, Mat, Par, PcgScratch, RealSchur,
    SparseCholesky, SymEig, ThinSvd, Workspace, banded_spd_trace_ainv_b, blas, frobenius_norm,
    l2_norm, solve_spd_cg_into,
};

use crate::data::{
    build_grid_laplacian_2d, build_hp_filter_bands, build_hp_filter_faer_sparse, col_to_faer_mat,
    gen_col, gen_dense, gen_dense_row_major, gen_invertible, gen_spd, gen_symmetric, ls_to_faer,
    ortho_err, rel_frob_diff_ls_vs_faer, rel_vec_diff,
};

pub(crate) struct OracleResult {
    pub(crate) name: &'static str,
    pub(crate) metric: String,
    pub(crate) max_err: f64,
    pub(crate) tol: f64,
    pub(crate) passed: bool,
}

/// f64::max silently ignores a single NaN. Reject any invalid metric.
fn max_error(errors: &[f64]) -> f64 {
    if errors.iter().all(|e| e.is_finite()) {
        errors.iter().copied().fold(0.0, f64::max)
    } else {
        f64::INFINITY
    }
}

fn parallel_metric(comparison: Option<bool>) -> String {
    comparison.map_or_else(String::new, |equal| {
        format!(", Seq vs requested Threads(4) bitwise={equal}")
    })
}

fn check_bitwise_sym(m: linearspan::MatRef<'_, f64>) -> bool {
    for j in 0..m.ncols() {
        for i in (j + 1)..m.nrows() {
            if m[(i, j)].to_bits() != m[(j, i)].to_bits() {
                return false;
            }
        }
    }
    true
}

fn check_bitwise_eq_mat(a: linearspan::MatRef<'_, f64>, b: linearspan::MatRef<'_, f64>) -> bool {
    if a.nrows() != b.nrows() || a.ncols() != b.ncols() {
        return false;
    }
    for j in 0..a.ncols() {
        for i in 0..a.nrows() {
            if a[(i, j)].to_bits() != b[(i, j)].to_bits() {
                return false;
            }
        }
    }
    true
}

fn check_bitwise_eq_slice(a: &[f64], b: &[f64]) -> bool {
    a.len() == b.len()
        && a.iter()
            .zip(b.iter())
            .all(|(x, y)| x.to_bits() == y.to_bits())
}

fn oracle_gemm() -> Result<OracleResult, String> {
    let a = gen_dense(257, 273, 101);
    let b = gen_dense_row_major(273, 263, 102);
    let mut c_seq = Mat::<f64>::zeros(257, 263);
    let mut c_par = Mat::<f64>::zeros_row_major(257, 263);
    let mut ws = Workspace::new();
    blas::gemm_into(
        0.0,
        c_seq.as_mut(),
        1.0,
        a.as_ref(),
        b.as_ref(),
        Par::Seq,
        &mut ws,
    )
    .map_err(|e| format!("gemm seq: {e}"))?;
    blas::gemm_into(
        0.0,
        c_par.as_mut(),
        1.0,
        a.as_ref(),
        b.as_ref(),
        Par::Threads(4),
        &mut ws,
    )
    .map_err(|e| format!("gemm par: {e}"))?;

    let a_f = ls_to_faer(a.as_ref());
    let b_f = ls_to_faer(b.as_ref());
    let mut c_f = faer::Mat::<f64>::zeros(257, 263);
    faer_matmul::matmul(&mut c_f, Accum::Replace, &a_f, &b_f, 1.0, faer::Par::Seq);

    let err_seq = rel_frob_diff_ls_vs_faer(c_seq.as_ref(), c_f.as_ref());
    let det_ok = check_bitwise_eq_mat(c_seq.as_ref(), c_par.as_ref());
    let tol = 1.0e-13;
    Ok(OracleResult {
        name: "GEMM (257x273x263, col/row)",
        metric: format!("rel_frob={err_seq:.2e}{}", parallel_metric(Some(det_ok))),
        max_err: err_seq,
        tol,
        passed: err_seq <= tol && det_ok,
    })
}

fn oracle_syrk_and_gram() -> Result<OracleResult, String> {
    let a = gen_dense_row_major(64, 96, 201);
    let mut c_ls = Mat::<f64>::zeros_row_major(64, 64);
    let mut ws = Workspace::new();
    blas::syrk_into(0.0, c_ls.as_mut(), 1.0, a.as_ref(), Par::Seq, &mut ws)
        .map_err(|e| format!("syrk: {e}"))?;
    let sym_syrk = check_bitwise_sym(c_ls.as_ref());

    let a_f = ls_to_faer(a.as_ref());
    let mut c_f = faer::Mat::<f64>::zeros(64, 64);
    faer_matmul::matmul(
        &mut c_f,
        Accum::Replace,
        &a_f,
        a_f.transpose(),
        1.0,
        faer::Par::Seq,
    );
    let err_syrk = rel_frob_diff_ls_vs_faer(c_ls.as_ref(), c_f.as_ref());

    // Fused weighted Gram X^T diag(w) X (including negative & zero weights).
    let x = gen_dense(200, 16, 202);
    let w = gen_col(200, 203);
    let mut g_ls = Mat::<f64>::zeros(16, 16);
    blas::gram_xtwx_into(g_ls.as_mut(), x.as_ref(), w.as_slice(), Par::Seq, &mut ws)
        .map_err(|e| format!("gram_xtwx: {e}"))?;
    let sym_gram = check_bitwise_sym(g_ls.as_ref());

    let x_f = ls_to_faer(x.as_ref());
    let wx_f = faer::Mat::from_fn(200, 16, |i, j| w[i] * x[(i, j)]);
    let mut g_f = faer::Mat::<f64>::zeros(16, 16);
    faer_matmul::matmul(
        &mut g_f,
        Accum::Replace,
        x_f.transpose(),
        &wx_f,
        1.0,
        faer::Par::Seq,
    );
    let err_gram = rel_frob_diff_ls_vs_faer(g_ls.as_ref(), g_f.as_ref());

    let max_err = max_error(&[err_syrk, err_gram]);
    let tol = 1.0e-13;
    Ok(OracleResult {
        name: "SYRK (64x96 row) & gram_xtwx (200x16)",
        metric: format!(
            "syrk={err_syrk:.2e}, xtwx={err_gram:.2e}, bit_sym={}",
            sym_syrk && sym_gram
        ),
        max_err,
        tol,
        passed: max_err <= tol && sym_syrk && sym_gram,
    })
}

fn oracle_cholesky() -> Result<OracleResult, String> {
    let n = 96;
    let a = gen_spd(n, 301);
    let b = gen_col(n, 302);
    let chol = Cholesky::factor(a.as_ref()).map_err(|e| format!("chol factor: {e}"))?;
    let x_ls = chol
        .solve(b.as_ref())
        .map_err(|e| format!("chol solve: {e}"))?;
    let inv_ls = chol.inverse().map_err(|e| format!("chol inv: {e}"))?;
    let sym_inv = check_bitwise_sym(inv_ls.as_ref());
    let logdet_ls = chol.log_det();

    faer::set_global_parallelism(faer::Par::Seq);
    let a_f = ls_to_faer(a.as_ref());
    let b_f = col_to_faer_mat(b.as_slice());
    let llt_f = a_f
        .llt(Side::Lower)
        .map_err(|e| format!("faer llt: {e:?}"))?;
    let x_f = llt_f.solve(&b_f);
    let x_f_vec: Vec<f64> = (0..n).map(|i| x_f[(i, 0)]).collect();
    let inv_f = llt_f.inverse();
    let l_f = llt_f.L();
    let logdet_f: f64 = (0..n).map(|i| 2.0 * l_f[(i, i)].ln()).sum();

    let err_x = rel_vec_diff(x_ls.as_slice(), &x_f_vec);
    let err_inv = rel_frob_diff_ls_vs_faer(inv_ls.as_ref(), inv_f.as_ref());
    let err_ld = rel_vec_diff(&[logdet_ls], &[logdet_f]);
    let max_err = max_error(&[err_x, err_inv, err_ld]);
    let tol = 1.0e-12;
    Ok(OracleResult {
        name: "Cholesky (n=96, solve/inv/log_det)",
        metric: format!("x={err_x:.2e}, inv={err_inv:.2e}, logdet={err_ld:.2e}, bit_sym={sym_inv}"),
        max_err,
        tol,
        passed: max_err <= tol && sym_inv,
    })
}

fn oracle_lu() -> Result<OracleResult, String> {
    let n = 96;
    let a = gen_invertible(n, 401);
    let b = gen_col(n, 402);
    let lu = Lu::factor(a.as_ref()).map_err(|e| format!("lu factor: {e}"))?;
    let x_ls = lu.solve(b.as_ref()).map_err(|e| format!("lu solve: {e}"))?;
    let (sign_ls, logabs_ls) = lu.log_abs_det();

    faer::set_global_parallelism(faer::Par::Seq);
    let a_f = ls_to_faer(a.as_ref());
    let b_f = col_to_faer_mat(b.as_slice());
    let lu_f = a_f.partial_piv_lu();
    let x_f = lu_f.solve(&b_f);
    let x_f_vec: Vec<f64> = (0..n).map(|i| x_f[(i, 0)]).collect();

    // Compute faer slogdet from permutation parity and U diagonal.
    let perm_fwd = lu_f.P().arrays().0;
    let mut visited = vec![false; n];
    let mut swaps = 0usize;
    for i in 0..n {
        if !visited[i] {
            let mut cur = i;
            let mut cycle = 0usize;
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
    let mut sign_f = if (swaps & 1) == 0 { 1.0_f64 } else { -1.0_f64 };
    let mut logabs_f = 0.0_f64;
    let u_f = lu_f.U();
    for i in 0..n {
        let diag = u_f[(i, i)];
        if diag < 0.0 {
            sign_f = -sign_f;
        }
        logabs_f += diag.abs().ln();
    }

    let err_x = rel_vec_diff(x_ls.as_slice(), &x_f_vec);
    let err_ld = rel_vec_diff(&[logabs_ls], &[logabs_f]);
    let sign_ok = (sign_ls - sign_f).abs() == 0.0;
    let max_err = max_error(&[err_x, err_ld]);
    let tol = 1.0e-12;
    Ok(OracleResult {
        name: "LU (n=96, solve + slogdet)",
        metric: format!("x={err_x:.2e}, logdet={err_ld:.2e}, sign_ok={sign_ok}"),
        max_err,
        tol,
        passed: max_err <= tol && sign_ok,
    })
}

fn oracle_colpiv_qr() -> Result<OracleResult, String> {
    let m = 120;
    let p = 40;
    let x = gen_dense(m, p, 501);
    let y = gen_col(m, 502);
    let qr_ls = ColPivQr::factor_equilibrated(x.as_ref()).map_err(|e| format!("qr: {e}"))?;
    let beta_ls = qr_ls
        .solve_ls(y.as_ref())
        .map_err(|e| format!("qr solve: {e}"))?;

    faer::set_global_parallelism(faer::Par::Seq);
    let x_f = ls_to_faer(x.as_ref());
    let y_f = col_to_faer_mat(y.as_slice());
    let qr_f = x_f.col_piv_qr();
    let beta_f = qr_f.solve_lstsq(&y_f);
    let beta_f_vec: Vec<f64> = (0..p).map(|j| beta_f[(j, 0)]).collect();
    let err_full = rel_vec_diff(beta_ls.as_slice(), &beta_f_vec);

    // Rank-deficient (rank 28 of 40) check: verify exact rank and normal-equation optimality X^T r = 0.
    let left = gen_dense(m, 28, 503);
    let right = gen_dense(28, p, 504);
    let x_def = blas::gemm(left.as_ref(), right.as_ref(), Par::Seq)
        .map_err(|e| format!("rank-def gemm: {e}"))?;
    let qr_def =
        ColPivQr::factor_equilibrated(x_def.as_ref()).map_err(|e| format!("qr def: {e}"))?;
    let beta_def = qr_def
        .solve_ls(y.as_ref())
        .map_err(|e| format!("qr def solve: {e}"))?;
    let fit =
        blas::gemv(x_def.as_ref(), beta_def.as_slice()).map_err(|e| format!("qr def gemv: {e}"))?;
    let resid: Vec<f64> = (0..m).map(|i| y[i] - fit[i]).collect();
    let xtr = blas::gemv_t(x_def.as_ref(), &resid).map_err(|e| format!("qr def xtr: {e}"))?;
    let x_frob = frobenius_norm(x_def.as_ref()).map_err(|e| format!("frob: {e}"))?;
    let opt_err = l2_norm(xtr.as_slice()) / (x_frob * l2_norm(y.as_slice()));

    let max_err = max_error(&[err_full, opt_err]);
    let tol = 1.0e-12;
    Ok(OracleResult {
        name: "ColPivQr (120x40 full & rank-28)",
        metric: format!(
            "full_beta={err_full:.2e}, rank={}, xtr={opt_err:.2e}",
            qr_def.rank()
        ),
        max_err,
        tol,
        passed: max_err <= tol && qr_def.rank() == 28,
    })
}

fn oracle_thin_svd_case(
    name: &'static str,
    m: usize,
    n: usize,
    seed: u64,
    check_par: bool,
) -> Result<OracleResult, String> {
    let a = gen_dense(m, n, seed);
    let svd_ls = ThinSvd::factor_thin_with_par(a.as_ref(), Par::Seq)
        .map_err(|e| format!("svd {m}x{n}: {e}"))?;
    let k = m.min(n);

    let det_ok = if check_par {
        let svd_par = ThinSvd::factor_thin_with_par(a.as_ref(), Par::Threads(4))
            .map_err(|e| format!("svd par {m}x{n}: {e}"))?;
        Some(
            check_bitwise_eq_slice(svd_ls.singular_values(), svd_par.singular_values())
                && check_bitwise_eq_mat(svd_ls.u(), svd_par.u())
                && check_bitwise_eq_mat(svd_ls.v(), svd_par.v()),
        )
    } else {
        None
    };

    faer::set_global_parallelism(faer::Par::Seq);
    let a_f = ls_to_faer(a.as_ref());
    let svd_f = a_f.thin_svd().map_err(|e| format!("faer svd: {e:?}"))?;
    let s_f: Vec<f64> = (0..k).map(|i| svd_f.S().column_vector()[i]).collect();

    let sv_err = rel_vec_diff(svd_ls.singular_values(), &s_f);
    let u_ortho = ortho_err(svd_ls.u())?;
    let v_ortho = ortho_err(svd_ls.v())?;

    // Reconstruct U * diag(S) * V^T
    let u_scaled = Mat::from_fn(m, k, |i, j| {
        svd_ls.u()[(i, j)] * svd_ls.singular_values()[j]
    });
    let recon = blas::gemm(u_scaled.as_ref(), svd_ls.v().transpose(), Par::Seq)
        .map_err(|e| format!("svd recon gemm: {e}"))?;
    let recon_err = rel_frob_diff_ls_vs_faer(recon.as_ref(), a_f.as_ref());

    let max_err = max_error(&[sv_err, u_ortho, v_ortho, recon_err]);
    let tol = 1.0e-12;
    Ok(OracleResult {
        name,
        metric: format!(
            "sv={sv_err:.2e}, recon={recon_err:.2e}, ortho={:.2e}{}",
            max_error(&[u_ortho, v_ortho]),
            parallel_metric(det_ok)
        ),
        max_err,
        tol,
        passed: max_err <= tol && det_ok != Some(false),
    })
}

fn oracle_symeig_case(
    name: &'static str,
    n: usize,
    seed: u64,
    check_par: bool,
) -> Result<OracleResult, String> {
    let a = gen_symmetric(n, seed);
    let eig_ls =
        SymEig::factor_with_par(a.as_ref(), Par::Seq).map_err(|e| format!("symeig {n}: {e}"))?;

    let det_ok = if check_par {
        let eig_par = SymEig::factor_with_par(a.as_ref(), Par::Threads(4))
            .map_err(|e| format!("symeig par {n}: {e}"))?;
        Some(
            check_bitwise_eq_slice(eig_ls.eigenvalues(), eig_par.eigenvalues())
                && check_bitwise_eq_mat(eig_ls.eigenvectors(), eig_par.eigenvectors()),
        )
    } else {
        None
    };

    faer::set_global_parallelism(faer::Par::Seq);
    let a_f = ls_to_faer(a.as_ref());
    let eig_f = a_f
        .self_adjoint_eigen(Side::Lower)
        .map_err(|e| format!("faer symeig: {e:?}"))?;
    let ev_f: Vec<f64> = (0..n).map(|i| eig_f.S().column_vector()[i]).collect();

    let ev_err = rel_vec_diff(eig_ls.eigenvalues(), &ev_f);
    let q_ortho = ortho_err(eig_ls.eigenvectors())?;

    let q_scaled = Mat::from_fn(n, n, |i, j| {
        eig_ls.eigenvectors()[(i, j)] * eig_ls.eigenvalues()[j]
    });
    let recon = blas::gemm(
        q_scaled.as_ref(),
        eig_ls.eigenvectors().transpose(),
        Par::Seq,
    )
    .map_err(|e| format!("symeig recon: {e}"))?;
    let recon_err = rel_frob_diff_ls_vs_faer(recon.as_ref(), a_f.as_ref());

    let max_err = max_error(&[ev_err, q_ortho, recon_err]);
    let tol = 1.0e-12;
    Ok(OracleResult {
        name,
        metric: format!(
            "ev={ev_err:.2e}, recon={recon_err:.2e}, ortho={q_ortho:.2e}{}",
            parallel_metric(det_ok)
        ),
        max_err,
        tol,
        passed: max_err <= tol && det_ok != Some(false),
    })
}

fn oracle_gensymeig() -> Result<OracleResult, String> {
    let n = 64;
    let a = gen_symmetric(n, 701);
    let b = gen_spd(n, 702);
    let ge = GenSymEig::factor(a.as_ref(), b.as_ref()).map_err(|e| format!("gensymeig: {e}"))?;

    // Verify A V = B V Lambda and V^T B V = I.
    let av =
        blas::gemm(a.as_ref(), ge.eigenvectors(), Par::Seq).map_err(|e| format!("ge av: {e}"))?;
    let bv =
        blas::gemm(b.as_ref(), ge.eigenvectors(), Par::Seq).map_err(|e| format!("ge bv: {e}"))?;
    let mut res_sq = 0.0_f64;
    for j in 0..n {
        let lam = ge.eigenvalues()[j];
        for i in 0..n {
            let d = av[(i, j)] - bv[(i, j)] * lam;
            res_sq += d * d;
        }
    }
    let a_frob = frobenius_norm(a.as_ref()).map_err(|e| format!("frob: {e}"))?;
    let res_err = res_sq.sqrt() / a_frob;

    let vtbv = blas::gemm(ge.eigenvectors().transpose(), bv.as_ref(), Par::Seq)
        .map_err(|e| format!("ge vtbv: {e}"))?;
    let mut b_ortho_sq = 0.0_f64;
    for j in 0..n {
        for i in 0..n {
            let d = vtbv[(i, j)] - if i == j { 1.0 } else { 0.0 };
            b_ortho_sq += d * d;
        }
    }
    let b_ortho = b_ortho_sq.sqrt();

    // Independent faer reference via congruence M = L_B^{-1} A L_B^{-T}.
    faer::set_global_parallelism(faer::Par::Seq);
    let a_f = ls_to_faer(a.as_ref());
    let b_f = ls_to_faer(b.as_ref());
    let llt_b = b_f
        .llt(Side::Lower)
        .map_err(|e| format!("faer b llt: {e:?}"))?;
    let mut l_inv = faer::Mat::<f64>::identity(n, n);
    faer::linalg::triangular_solve::solve_lower_triangular_in_place(
        llt_b.L(),
        l_inv.as_mut(),
        faer::Par::Seq,
    );
    let mut tmp = faer::Mat::<f64>::zeros(n, n);
    faer_matmul::matmul(&mut tmp, Accum::Replace, &l_inv, &a_f, 1.0, faer::Par::Seq);
    let mut m_f = faer::Mat::<f64>::zeros(n, n);
    faer_matmul::matmul(
        &mut m_f,
        Accum::Replace,
        &tmp,
        l_inv.transpose(),
        1.0,
        faer::Par::Seq,
    );
    let eig_m = m_f
        .self_adjoint_eigen(Side::Lower)
        .map_err(|e| format!("faer ge eig: {e:?}"))?;
    let ev_f: Vec<f64> = (0..n).map(|i| eig_m.S().column_vector()[i]).collect();
    let ev_err = rel_vec_diff(ge.eigenvalues(), &ev_f);

    let max_err = max_error(&[ev_err, res_err, b_ortho]);
    let tol = 1.0e-12;
    Ok(OracleResult {
        name: "GenSymEig (n=64, AV=BVL & faer ref)",
        metric: format!("ev={ev_err:.2e}, res={res_err:.2e}, B_ortho={b_ortho:.2e}"),
        max_err,
        tol,
        passed: max_err <= tol,
    })
}

fn match_complex_spectra(ls: &[Complex64], faer_ev: &[(f64, f64)]) -> f64 {
    if ls.len() != faer_ev.len()
        || ls.iter().any(|c| !c.re.is_finite() || !c.im.is_finite())
        || faer_ev
            .iter()
            .any(|(re, im)| !re.is_finite() || !im.is_finite())
    {
        return f64::INFINITY;
    }
    let mut used = vec![false; faer_ev.len()];
    let mut max_dist = 0.0_f64;
    for &c in ls {
        let mut best_idx = 0usize;
        let mut best_d = f64::INFINITY;
        for (idx, &(re, im)) in faer_ev.iter().enumerate() {
            if used[idx] {
                continue;
            }
            let d = (c.re - re).hypot(c.im - im);
            if d < best_d {
                best_d = d;
                best_idx = idx;
            }
        }
        if !best_d.is_finite() {
            return f64::INFINITY;
        }
        used[best_idx] = true;
        if best_d > max_dist {
            max_dist = best_d;
        }
    }
    max_dist
}

fn oracle_real_schur() -> Result<OracleResult, String> {
    let n = 48;
    let a = gen_dense(n, n, 801);
    let schur = RealSchur::factor(a.as_ref()).map_err(|e| format!("real schur: {e}"))?;
    let z_ortho = ortho_err(schur.z())?;

    let zt = blas::gemm(schur.z(), schur.t(), Par::Seq).map_err(|e| format!("schur zt: {e}"))?;
    let recon = blas::gemm(zt.as_ref(), schur.z().transpose(), Par::Seq)
        .map_err(|e| format!("schur recon: {e}"))?;
    let a_f = ls_to_faer(a.as_ref());
    let recon_err = rel_frob_diff_ls_vs_faer(recon.as_ref(), a_f.as_ref());

    faer::set_global_parallelism(faer::Par::Seq);
    let ev_f_raw = a_f.eigenvalues().map_err(|e| format!("faer evd: {e:?}"))?;
    let ev_f: Vec<(f64, f64)> = ev_f_raw.iter().map(|c| (c.re, c.im)).collect();
    let scale = frobenius_norm(a.as_ref()).map_err(|e| format!("frob: {e}"))?;
    let ev_err = match_complex_spectra(schur.eigenvalues(), &ev_f) / scale;

    let max_err = max_error(&[z_ortho, recon_err, ev_err]);
    let tol = 1.0e-11;
    Ok(OracleResult {
        name: "RealSchur (n=48, ZTZ^T & faer evd)",
        metric: format!("ev={ev_err:.2e}, recon={recon_err:.2e}, ortho={z_ortho:.2e}"),
        max_err,
        tol,
        passed: max_err <= tol,
    })
}

fn oracle_banded_spd() -> Result<OracleResult, String> {
    let n = 500;
    let lambda = 1600.0;
    let (d0, d1, d2) = build_hp_filter_bands(n, lambda);
    let rhs = gen_col(n, 901);

    let bc = BandedCholesky::factor(&[&d0, &d1, &d2]).map_err(|e| format!("banded factor: {e}"))?;
    let x_ls = bc
        .solve(rhs.as_slice())
        .map_err(|e| format!("banded solve: {e}"))?;

    faer::set_global_parallelism(faer::Par::Seq);
    let a_sp = build_hp_filter_faer_sparse(n, lambda)?;
    let chol_f = a_sp
        .sp_cholesky(Side::Lower)
        .map_err(|e| format!("faer hp sp_cholesky: {e:?}"))?;
    let rhs_f = col_to_faer_mat(rhs.as_slice());
    let x_f = chol_f.solve(&rhs_f);
    let x_f_vec: Vec<f64> = (0..n).map(|i| x_f[(i, 0)]).collect();
    let err_x = rel_vec_diff(&x_ls, &x_f_vec);

    // Exact Takahashi trace check at n = 120 against dense faer inverse trace.
    let nt = 120;
    let (td0, td1, td2) = build_hp_filter_bands(nt, 100.0);
    let bc_t = BandedCholesky::factor(&[&td0, &td1, &td2]).map_err(|e| format!("banded t: {e}"))?;
    let ones = vec![1.0_f64; nt];
    let sub1 = vec![0.25_f64; nt - 1];
    let sub2 = vec![-0.1_f64; nt - 2];
    let tr_ls = banded_spd_trace_ainv_b(&bc_t, &[&ones, &sub1, &sub2])
        .map_err(|e| format!("takahashi trace: {e}"))?;

    let mut a_dense = faer::Mat::<f64>::zeros(nt, nt);
    let mut b_dense = faer::Mat::<f64>::zeros(nt, nt);
    for i in 0..nt {
        a_dense[(i, i)] = td0[i];
        b_dense[(i, i)] = ones[i];
        if i + 1 < nt {
            a_dense[(i + 1, i)] = td1[i];
            a_dense[(i, i + 1)] = td1[i];
            b_dense[(i + 1, i)] = sub1[i];
            b_dense[(i, i + 1)] = sub1[i];
        }
        if i + 2 < nt {
            a_dense[(i + 2, i)] = td2[i];
            a_dense[(i, i + 2)] = td2[i];
            b_dense[(i + 2, i)] = sub2[i];
            b_dense[(i, i + 2)] = sub2[i];
        }
    }
    let inv_a = a_dense
        .llt(Side::Lower)
        .map_err(|e| format!("faer dense hp llt: {e:?}"))?
        .inverse();
    let mut tr_ref = 0.0_f64;
    for i in 0..nt {
        for j in 0..nt {
            tr_ref += inv_a[(i, j)] * b_dense[(j, i)];
        }
    }
    let err_tr = rel_vec_diff(&[tr_ls], &[tr_ref]);

    let max_err = max_error(&[err_x, err_tr]);
    let tol = 1.0e-11;
    Ok(OracleResult {
        name: "Banded SPD (n=500 HP + n=120 Takahashi)",
        metric: format!("solve={err_x:.2e}, trace={err_tr:.2e}"),
        max_err,
        tol,
        passed: max_err <= tol,
    })
}

fn oracle_sparse_cholesky_and_pcg() -> Result<OracleResult, String> {
    let grid = 20;
    let n = grid * grid;
    let (csc_ls, csc_f) = build_grid_laplacian_2d(grid, 0.05)?;
    let rhs = gen_col(n, 1001);

    let sp_chol = SparseCholesky::factor(&csc_ls).map_err(|e| format!("sparse chol: {e}"))?;
    let x_direct = sp_chol
        .solve(rhs.as_slice())
        .map_err(|e| format!("sparse chol solve: {e}"))?;

    let mut x_pcg = vec![0.0_f64; n];
    let mut scratch = PcgScratch::try_with_capacity(n).map_err(|e| format!("PCG scratch: {e}"))?;
    let iters = solve_spd_cg_into(
        csc_ls.as_view(),
        rhs.as_slice(),
        &mut x_pcg,
        1.0e-12,
        2_000,
        &mut scratch,
    )
    .map_err(|e| format!("pcg solve: {e}"))?;

    faer::set_global_parallelism(faer::Par::Seq);
    let chol_f = csc_f
        .sp_cholesky(Side::Lower)
        .map_err(|e| format!("faer grid sp_cholesky: {e:?}"))?;
    let rhs_f = col_to_faer_mat(rhs.as_slice());
    let x_f = chol_f.solve(&rhs_f);
    let x_f_vec: Vec<f64> = (0..n).map(|i| x_f[(i, 0)]).collect();

    let err_direct = rel_vec_diff(&x_direct, &x_f_vec);
    let err_pcg = rel_vec_diff(&x_pcg, &x_f_vec);
    let passed = err_direct <= 1.0e-12 && err_pcg <= 1.0e-10;
    Ok(OracleResult {
        name: "SparseCholesky & PCG (20x20 2D grid)",
        metric: format!(
            "direct={err_direct:.2e} (nnz_L={}), pcg={err_pcg:.2e} ({iters} it)",
            sp_chol.nnz_l()
        ),
        max_err: max_error(&[err_direct, err_pcg]),
        tol: 1.0e-10,
        passed,
    })
}

fn probe_local_scipy() {
    let probe = Command::new("python3")
        .args([
            "-c",
            "import numpy, scipy; print(f'{numpy.__version__} / {scipy.__version__}')",
        ])
        .output();
    match probe {
        Ok(out) if out.status.success() => {
            let ver = String::from_utf8_lossy(&out.stdout);
            println!("Local Python NumPy/SciPy probe: available ({})", ver.trim());
        }
        _ => {
            println!(
                "Local Python NumPy/SciPy probe: skipped (numpy/scipy not installed in local python3; verified against faer 0.23.2 + certified NIST StRD)"
            );
        }
    }
}

pub(crate) fn run_faer_smoke() -> Result<bool, String> {
    let results = [oracle_gemm()?, oracle_cholesky()?];
    let mut all_ok = true;
    for r in &results {
        println!(
            "  [{}] {:<40} {}",
            if r.passed { "PASS" } else { "FAIL" },
            r.name,
            r.metric
        );
        all_ok &= r.passed;
    }
    Ok(all_ok)
}

pub(crate) fn run_faer_oracle_suite() -> Result<Vec<OracleResult>, String> {
    let results = vec![
        oracle_gemm()?,
        oracle_syrk_and_gram()?,
        oracle_cholesky()?,
        oracle_lu()?,
        oracle_colpiv_qr()?,
        oracle_thin_svd_case("ThinSvd QR path (64x48)", 64, 48, 601, false)?,
        oracle_thin_svd_case("ThinSvd D&C path (160x140)", 160, 140, 602, true)?,
        oracle_symeig_case("SymEig QR path (n=64)", 64, 651, false)?,
        oracle_symeig_case("SymEig Cuppen D&C (n=160)", 160, 652, true)?,
        oracle_gensymeig()?,
        oracle_real_schur()?,
        oracle_banded_spd()?,
        oracle_sparse_cholesky_and_pcg()?,
    ];

    println!("\n=== Differential Oracles: linearspan vs faer 0.23 ===");
    println!("{:<42} {:>6}  Metrics", "Test Case", "State");
    for r in &results {
        println!(
            "{:<42} {:>6}  {} (max={:.2e}, tol={:.0e})",
            r.name,
            if r.passed { "PASS" } else { "FAIL" },
            r.metric,
            r.max_err,
            r.tol
        );
    }
    println!();
    probe_local_scipy();
    Ok(results)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn invalid_metric_fails_aggregate() {
        for invalid in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert!(max_error(&[0.0, invalid, 0.0]).is_infinite());
        }
        assert_eq!(max_error(&[1.0, 3.0, 2.0]), 3.0);
    }

    #[test]
    fn parallel_label_requires_comparison() {
        assert!(parallel_metric(None).is_empty());
        assert!(parallel_metric(Some(false)).contains("bitwise=false"));
    }
}
