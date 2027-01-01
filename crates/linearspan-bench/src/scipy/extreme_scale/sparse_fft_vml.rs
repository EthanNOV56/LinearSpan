//! Dual-polarity extreme-scale numerical oracle suite covering all 32 remaining
//! `linearspan-sparse` APIs, all 28 `linearspan-fft` numerical APIs (`<= 1e-154` and
//! `>= 1e+154`), and all 10 `linearspan-vml` `f32` APIs (`<= 1e-20` and `>= 1e+20`).

#![forbid(unsafe_code)]

use linearspan::{
    BandedCholesky, Complex64, CscMat, CsrMat, Error, L2NormAccumulator, Mat, Par, SparseCholesky,
    SparseLu, SparseSelInv, SymbolicSparseCholesky, SymbolicSparseLu, Workspace,
    banded_spd_trace_ainv_b_with_workspace, l2_diff_norm, l2_norm, solve_banded_spd,
    sparse_spd_trace_ainv_b_with_workspace, spmm_csr_into, spmm_csr_view_into, spmv_csc,
    spmv_csc_into, spmv_csr, spmv_csr_into, spmv_t_csc_into, spmv_t_csr_into,
};
use linearspan_fft::{
    DctNorm, DctPlan, FftDirection, FftNorm, FftPlan, RfftPlan, dct2, dct3, fft, idct2, ifft,
    irfft, rfft,
};
use linearspan_vml::{
    VmlError, exp_f32_in_place, exp_f32_into, expm1_f32_in_place, expm1_f32_into, ln_f32_in_place,
    ln_f32_into, log1p_f32_in_place, log1p_f32_into, sqrt_f32_in_place, sqrt_f32_into,
};

fn err_s(e: Error) -> String {
    e.to_string()
}

fn vml_err_s(e: VmlError) -> String {
    e.to_string()
}

fn check_rel_vec(label: &str, got: &[f64], want: &[f64], tol: f64) -> Result<(), String> {
    let diff = l2_diff_norm(got, want).map_err(err_s)?;
    let denom = l2_norm(want);
    if !diff.is_finite() || !denom.is_finite() {
        return Err(format!("{label}: non-finite norm ({diff:e}, {denom:e})"));
    }
    let rel = if denom == 0.0 { diff } else { diff / denom };
    if rel > tol {
        return Err(format!("{label}: rel_l2={rel:e} > tol={tol:e}"));
    }
    Ok(())
}

fn check_rel_complex(
    label: &str,
    got: &[Complex64],
    want: &[Complex64],
    tol: f64,
) -> Result<(), String> {
    let (mut num, mut den) = (L2NormAccumulator::new(), L2NormAccumulator::new());
    for (g, w) in got.iter().zip(want.iter()) {
        if !g.re.is_finite() || !g.im.is_finite() {
            return Err(format!("{label}: non-finite complex ({}, {})", g.re, g.im));
        }
        num.add(g.re - w.re);
        num.add(g.im - w.im);
        den.add(w.re);
        den.add(w.im);
    }
    let (d, b) = (num.finish(), den.finish());
    let rel = if b == 0.0 { d } else { d / b };
    if !rel.is_finite() || rel > tol {
        return Err(format!("{label}: complex rel_l2={rel:e} > tol={tol:e}"));
    }
    Ok(())
}

fn check_rel_split(
    label: &str,
    got_re: &[f64],
    got_im: &[f64],
    want: &[Complex64],
    tol: f64,
) -> Result<(), String> {
    let (mut num, mut den) = (L2NormAccumulator::new(), L2NormAccumulator::new());
    for ((&gr, &gi), w) in got_re.iter().zip(got_im.iter()).zip(want.iter()) {
        if !gr.is_finite() || !gi.is_finite() {
            return Err(format!("{label}: non-finite split ({gr}, {gi})"));
        }
        num.add(gr - w.re);
        num.add(gi - w.im);
        den.add(w.re);
        den.add(w.im);
    }
    let (d, b) = (num.finish(), den.finish());
    let rel = if b == 0.0 { d } else { d / b };
    if !rel.is_finite() || rel > tol {
        return Err(format!("{label}: split rel_l2={rel:e} > tol={tol:e}"));
    }
    Ok(())
}

fn check_rel_scalar(label: &str, got: f64, want: f64, tol: f64) -> Result<(), String> {
    if !got.is_finite() {
        return Err(format!("{label}: non-finite scalar {got}"));
    }
    let diff = (got - want).abs();
    let denom = want.abs();
    let ok = if denom == 0.0 {
        diff <= tol
    } else {
        diff <= tol * denom
    };
    if !ok {
        return Err(format!(
            "{label}: got {got:e}, want {want:e}, diff={diff:e}"
        ));
    }
    Ok(())
}

fn ulp_diff_f32(a: f32, b: f32) -> u32 {
    if a == 0.0 && b == 0.0 {
        return 0;
    }
    let ord = |x: f32| {
        let bits = x.to_bits();
        if (bits & 0x8000_0000) != 0 {
            !bits
        } else {
            bits | 0x8000_0000
        }
    };
    ord(a).abs_diff(ord(b))
}

fn tridiag_csc(n: usize, diag: f64, sub: f64, sup: f64) -> Result<CscMat, String> {
    let mut triplets = Vec::with_capacity(3 * n);
    for i in 0..n {
        triplets.push((i, i, diag));
        if i + 1 < n {
            triplets.push((i + 1, i, sub));
            triplets.push((i, i + 1, sup));
        }
    }
    CscMat::from_triplets(n, n, &triplets).map_err(err_s)
}

fn tridiag_mul_vec(x: &[f64], diag: f64, sub: f64, sup: f64) -> Vec<f64> {
    let n = x.len();
    (0..n)
        .map(|i| {
            let mut v = diag * x[i];
            if i > 0 {
                v += sub * x[i - 1];
            }
            if i + 1 < n {
                v += sup * x[i + 1];
            }
            v
        })
        .collect()
}

fn tridiag_mul_mat(x: &Mat<f64>, diag: f64, sub: f64, sup: f64) -> Mat<f64> {
    let (n, nrhs) = (x.nrows(), x.ncols());
    Mat::from_fn(n, nrhs, |r, c| {
        let mut v = diag * x[(r, c)];
        if r > 0 {
            v += sub * x[(r - 1, c)];
        }
        if r + 1 < n {
            v += sup * x[(r + 1, c)];
        }
        v
    })
}

fn mat_col(m: &Mat<f64>, c: usize) -> Vec<f64> {
    (0..m.nrows()).map(|r| m[(r, c)]).collect()
}

/// Verify `BandedCholesky::log_det`, `banded_spd_trace_ainv_b_with_workspace`,
/// `solve_banded_spd`, and `CscMat::{solve_spd_cg, solve_spd_cg_into, solve_spd_cholesky}`.
fn check_sparse_banded_and_csc() -> Result<(), String> {
    let n = 12_usize;
    let x_true: Vec<f64> = (0..n).map(|i| 1.0 + 0.125 * (i as f64)).collect();
    let bc_u = BandedCholesky::factor(&[&vec![4.0; n], &vec![-1.0; n - 1]]).map_err(err_s)?;
    let ld_u = bc_u.log_det();
    let mut ws = Workspace::new();

    for scale in [1e-200_f64, 1e200_f64] {
        let (d0, d1) = (vec![4.0 * scale; n], vec![-scale; n - 1]);
        let b = tridiag_mul_vec(&x_true, 4.0 * scale, -scale, -scale);

        let bc = BandedCholesky::factor(&[&d0, &d1]).map_err(err_s)?;
        check_rel_scalar(
            "BandedCholesky::log_det",
            bc.log_det(),
            ld_u + (n as f64) * scale.ln(),
            1e-11,
        )?;
        let x_band = solve_banded_spd(&[&d0, &d1], &b).map_err(err_s)?;
        check_rel_vec("solve_banded_spd", &x_band, &x_true, 1e-11)?;
        let tr =
            banded_spd_trace_ainv_b_with_workspace(&bc, &[&d0, &d1], &mut ws).map_err(err_s)?;
        check_rel_scalar(
            "banded_spd_trace_ainv_b_with_workspace",
            tr,
            n as f64,
            1e-11,
        )?;

        let csc: CscMat = tridiag_csc(n, 4.0 * scale, -scale, -scale)?;
        let x_cg = csc.solve_spd_cg(&b, 1e-12, 200).map_err(err_s)?;
        check_rel_vec("CscMat::solve_spd_cg", &x_cg, &x_true, 1e-10)?;

        let mut x_cg_i = vec![0.0; n];
        let _ = csc
            .solve_spd_cg_into(&b, &mut x_cg_i, 1e-12, 200, &mut ws)
            .map_err(err_s)?;
        check_rel_vec("CscMat::solve_spd_cg_into", &x_cg_i, &x_true, 1e-10)?;

        let x_chol = csc.solve_spd_cholesky(&b).map_err(err_s)?;
        check_rel_vec("CscMat::solve_spd_cholesky", &x_chol, &x_true, 1e-11)?;
    }
    Ok(())
}

/// Verify all 10 remaining `SparseCholesky` methods plus `sparse_spd_trace_ainv_b_with_workspace`.
fn check_sparse_cholesky_extreme() -> Result<(), String> {
    let (n, nrhs) = (12_usize, 3_usize);
    let csc_u = tridiag_csc(n, 4.0, -1.0, -1.0)?;
    let sym = SymbolicSparseCholesky::analyze(csc_u.as_view()).map_err(err_s)?;
    let chol_u = SparseCholesky::factor_view(csc_u.as_view()).map_err(err_s)?;
    let (ld_u, diag_u, sel_u) = (
        chol_u.log_det(),
        chol_u.inverse_diag().map_err(err_s)?,
        chol_u.selected_inverse().map_err(err_s)?,
    );
    let x_mat_true = Mat::from_fn(n, nrhs, |r, c| 1.0 + 0.1 * (r as f64) - 0.25 * (c as f64));
    let mut ws = Workspace::new();

    for scale in [1e-200_f64, 1e200_f64] {
        let csc_s = tridiag_csc(n, 4.0 * scale, -scale, -scale)?;
        let chol_v = SparseCholesky::factor_view(csc_s.as_view()).map_err(err_s)?;
        let mut chol_s =
            SparseCholesky::factor_with_symbolic(&sym, csc_s.as_view(), &mut ws).map_err(err_s)?;
        chol_s
            .refactor_into(csc_s.as_view(), &mut ws)
            .map_err(err_s)?;

        if chol_v.log_det().to_bits() != chol_s.log_det().to_bits() {
            return Err(format!("SparseCholesky log_det parity failed at {scale:e}"));
        }
        check_rel_scalar(
            "SparseCholesky::log_det",
            chol_s.log_det(),
            ld_u + (n as f64) * scale.ln(),
            1e-11,
        )?;

        let diag_a = chol_s.inverse_diag().map_err(err_s)?;
        let mut diag_i = vec![0.0; n];
        chol_s
            .inverse_diag_into(&mut diag_i, &mut ws)
            .map_err(err_s)?;
        for i in 0..n {
            if diag_a[i].to_bits() != diag_i[i].to_bits() {
                return Err(format!(
                    "SparseCholesky inverse_diag mismatch at {scale:e} i={i}"
                ));
            }
            check_rel_scalar(
                "SparseCholesky::inverse_diag",
                diag_a[i] * scale,
                diag_u[i],
                1e-11,
            )?;
        }

        let sel_a = chol_s.selected_inverse().map_err(err_s)?;
        let mut sel_i = SparseSelInv::from_symbolic(&sym).map_err(err_s)?;
        chol_s
            .selected_inverse_into(&mut sel_i, &mut ws)
            .map_err(err_s)?;
        if sel_a.values().len() != sel_i.values().len()
            || !sel_a
                .values()
                .iter()
                .zip(sel_i.values())
                .all(|(a, b)| a.to_bits() == b.to_bits())
        {
            return Err(format!(
                "SparseCholesky selected_inverse parity failed at {scale:e}"
            ));
        }
        for (i, &du) in diag_u.iter().enumerate() {
            let d = sel_a
                .get(i, i)
                .ok_or_else(|| format!("missing selinv diag ({i},{i})"))?;
            check_rel_scalar(
                "SparseCholesky::selected_inverse diag",
                d * scale,
                du,
                1e-11,
            )?;
            if i + 1 < n {
                let lo = sel_a
                    .get(i + 1, i)
                    .ok_or_else(|| "missing selinv lo".to_owned())?;
                let hi = sel_a
                    .get(i, i + 1)
                    .ok_or_else(|| "missing selinv hi".to_owned())?;
                if lo.to_bits() != hi.to_bits() {
                    return Err(format!("SparseSelInv asymmetry at {scale:e}"));
                }
                let want = sel_u
                    .get(i + 1, i)
                    .ok_or_else(|| "missing unit selinv".to_owned())?;
                check_rel_scalar(
                    "SparseCholesky::selected_inverse off",
                    lo * scale,
                    want,
                    1e-11,
                )?;
            }
        }

        let b_mat = tridiag_mul_mat(&x_mat_true, 4.0 * scale, -scale, -scale);
        let x_m = chol_s.solve_mat(b_mat.as_ref()).map_err(err_s)?;
        let mut x_mi = Mat::zeros(n, nrhs);
        chol_s
            .solve_mat_into(b_mat.as_ref(), x_mi.as_mut(), &mut ws)
            .map_err(err_s)?;
        for c in 0..nrhs {
            let (gc, gi, wc) = (mat_col(&x_m, c), mat_col(&x_mi, c), mat_col(&x_mat_true, c));
            if !gc.iter().zip(&gi).all(|(a, b)| a.to_bits() == b.to_bits()) {
                return Err(format!(
                    "SparseCholesky solve_mat parity failed at {scale:e}"
                ));
            }
            check_rel_vec("SparseCholesky::solve_mat", &gc, &wc, 1e-11)?;
        }

        let tr = sparse_spd_trace_ainv_b_with_workspace(&chol_s, csc_s.as_view(), &mut ws)
            .map_err(err_s)?;
        check_rel_scalar(
            "sparse_spd_trace_ainv_b_with_workspace",
            tr,
            n as f64,
            1e-11,
        )?;
    }
    Ok(())
}

/// Verify all 7 remaining `SparseLu` methods at dual-polarity extreme scales.
fn check_sparse_lu_extreme() -> Result<(), String> {
    let (n, nrhs) = (12_usize, 3_usize);
    let csc_u = tridiag_csc(n, 5.0, -1.2, 0.7)?;
    let sym_lu = SymbolicSparseLu::analyze(&csc_u).map_err(err_s)?;
    let lu_u = SparseLu::factor_view(csc_u.as_view()).map_err(err_s)?;
    let (ld_u, sgn_u) = (lu_u.log_abs_det(), lu_u.det_sign());
    let x_true: Vec<f64> = (0..n).map(|i| 1.0 + 0.15 * (i as f64)).collect();
    let x_mat_true = Mat::from_fn(n, nrhs, |r, c| 1.0 - 0.1 * (r as f64) + 0.3 * (c as f64));
    let mut ws = Workspace::new();

    for scale in [1e-200_f64, 1e200_f64] {
        let csc_s = tridiag_csc(n, 5.0 * scale, -1.2 * scale, 0.7 * scale)?;
        let lu_v = SparseLu::factor_view(csc_s.as_view()).map_err(err_s)?;
        let lu_p = SparseLu::factor_with_pivot_threshold(&csc_s, 0.5).map_err(err_s)?;
        let mut lu_s = SparseLu::factor_with_symbolic(&sym_lu, csc_s.as_view(), 0.1, &mut ws)
            .map_err(err_s)?;
        lu_s.refactor_into(csc_s.as_view(), 0.1, &mut ws)
            .map_err(err_s)?;

        let ld_want = ld_u + (n as f64) * scale.ln();
        if lu_v.det_sign() != sgn_u || lu_p.det_sign() != sgn_u || lu_s.det_sign() != sgn_u {
            return Err(format!("SparseLu det_sign mismatch at {scale:e}"));
        }
        check_rel_scalar(
            "SparseLu::factor_view det",
            lu_v.log_abs_det(),
            ld_want,
            1e-11,
        )?;
        check_rel_scalar(
            "SparseLu::factor_with_pivot_threshold det",
            lu_p.log_abs_det(),
            ld_want,
            1e-11,
        )?;
        check_rel_scalar(
            "SparseLu::refactor_into det",
            lu_s.log_abs_det(),
            ld_want,
            1e-11,
        )?;

        let b = tridiag_mul_vec(&x_true, 5.0 * scale, -1.2 * scale, 0.7 * scale);
        let b_t = tridiag_mul_vec(&x_true, 5.0 * scale, 0.7 * scale, -1.2 * scale);
        let (mut x_v, mut x_p, mut x_s, mut x_t) =
            (vec![0.0; n], vec![0.0; n], vec![0.0; n], vec![0.0; n]);
        lu_v.solve_into(&b, &mut x_v, &mut ws).map_err(err_s)?;
        lu_p.solve_into(&b, &mut x_p, &mut ws).map_err(err_s)?;
        lu_s.solve_into(&b, &mut x_s, &mut ws).map_err(err_s)?;
        lu_s.solve_transpose_into(&b_t, &mut x_t, &mut ws)
            .map_err(err_s)?;

        check_rel_vec("SparseLu::solve_into (view)", &x_v, &x_true, 1e-11)?;
        check_rel_vec("SparseLu::solve_into (pivot)", &x_p, &x_true, 1e-11)?;
        check_rel_vec("SparseLu::solve_into (symbolic)", &x_s, &x_true, 1e-11)?;
        check_rel_vec("SparseLu::solve_transpose_into", &x_t, &x_true, 1e-11)?;

        let b_mat = tridiag_mul_mat(&x_mat_true, 5.0 * scale, -1.2 * scale, 0.7 * scale);
        let mut x_mat = Mat::zeros(n, nrhs);
        lu_s.solve_mat_into(b_mat.as_ref(), x_mat.as_mut(), &mut ws)
            .map_err(err_s)?;
        for c in 0..nrhs {
            check_rel_vec(
                "SparseLu::solve_mat_into",
                &mat_col(&x_mat, c),
                &mat_col(&x_mat_true, c),
                1e-11,
            )?;
        }
    }
    Ok(())
}

/// Verify all 8 sparse SpMV / SpMM free functions across matrix-scaled, vector-scaled,
/// and cross-balanced (`1e-200 * 1e+200`) extreme scales.
fn check_sparse_spmv_spmm_extreme() -> Result<(), String> {
    let (m, k, ncols) = (4_usize, 5_usize, 3_usize);
    let triplets_u: &[(usize, usize, f64)] = &[
        (0, 0, 2.0),
        (0, 2, -1.5),
        (1, 1, 3.0),
        (1, 4, 0.5),
        (2, 0, -0.5),
        (2, 2, 4.0),
        (2, 3, 1.25),
        (3, 1, -2.0),
        (3, 3, 1.5),
        (3, 4, 3.5),
    ];
    let csr_indptr = vec![0_usize, 2, 4, 7, 10];
    let csr_indices = vec![0_u32, 2, 1, 4, 0, 2, 3, 1, 3, 4];
    let csr_vals_u = vec![2.0, -1.5, 3.0, 0.5, -0.5, 4.0, 1.25, -2.0, 1.5, 3.5];

    let x_u = [1.0_f64, -2.0, 0.5, 3.0, -1.25];
    let z_u = [0.75_f64, -1.5, 2.25, -0.5];
    let b_rm_u: Vec<f64> = (0..k * ncols)
        .map(|i| 0.5 * ((i % 7) as f64) - 1.0)
        .collect();

    let csr_u = CsrMat::new(
        m,
        k,
        csr_indptr.clone(),
        csr_indices.clone(),
        csr_vals_u.clone(),
    )
    .map_err(err_s)?;
    let y_ref_u = spmv_csr(csr_u.as_view(), &x_u).map_err(err_s)?;
    let mut yt_ref_u = vec![0.0; k];
    spmv_t_csr_into(csr_u.as_view(), &z_u, &mut yt_ref_u).map_err(err_s)?;
    let mut c_ref_u = vec![0.0; m * ncols];
    spmm_csr_into(csr_u.as_view(), &b_rm_u, ncols, &mut c_ref_u).map_err(err_s)?;

    for (sa, sx) in [
        (1e-200_f64, 1.0_f64),
        (1e200_f64, 1.0_f64),
        (1.0_f64, 1e-200_f64),
        (1.0_f64, 1e200_f64),
        (1e-200_f64, 1e200_f64),
        (1e200_f64, 1e-200_f64),
    ] {
        let s_out = sa * sx;
        let scaled_t: Vec<(usize, usize, f64)> =
            triplets_u.iter().map(|&(r, c, v)| (r, c, v * sa)).collect();
        let csc = CscMat::from_triplets(m, k, &scaled_t).map_err(err_s)?;
        let csr = CsrMat::new(
            m,
            k,
            csr_indptr.clone(),
            csr_indices.clone(),
            csr_vals_u.iter().map(|&v| v * sa).collect(),
        )
        .map_err(err_s)?;
        let x: Vec<f64> = x_u.iter().map(|&v| v * sx).collect();
        let z: Vec<f64> = z_u.iter().map(|&v| v * sx).collect();
        let y_want: Vec<f64> = y_ref_u.iter().map(|&v| v * s_out).collect();
        let yt_want: Vec<f64> = yt_ref_u.iter().map(|&v| v * s_out).collect();

        let y_csc = spmv_csc(csc.as_view(), &x).map_err(err_s)?;
        let (mut y_csc_i, mut y_csr_i) = (vec![0.0; m], vec![0.0; m]);
        spmv_csc_into(csc.as_view(), &x, &mut y_csc_i).map_err(err_s)?;
        let y_csr = spmv_csr(csr.as_view(), &x).map_err(err_s)?;
        spmv_csr_into(csr.as_view(), &x, &mut y_csr_i).map_err(err_s)?;
        check_rel_vec("spmv_csc", &y_csc, &y_want, 1e-13)?;
        check_rel_vec("spmv_csc_into", &y_csc_i, &y_want, 1e-13)?;
        check_rel_vec("spmv_csr", &y_csr, &y_want, 1e-13)?;
        check_rel_vec("spmv_csr_into", &y_csr_i, &y_want, 1e-13)?;

        let (mut yt_csc, mut yt_csr) = (vec![0.0; k], vec![0.0; k]);
        spmv_t_csc_into(csc.as_view(), &z, &mut yt_csc).map_err(err_s)?;
        spmv_t_csr_into(csr.as_view(), &z, &mut yt_csr).map_err(err_s)?;
        check_rel_vec("spmv_t_csc_into", &yt_csc, &yt_want, 1e-13)?;
        check_rel_vec("spmv_t_csr_into", &yt_csr, &yt_want, 1e-13)?;

        let b_rm: Vec<f64> = b_rm_u.iter().map(|&v| v * sx).collect();
        let c_want: Vec<f64> = c_ref_u.iter().map(|&v| v * s_out).collect();
        let mut c_rm = vec![0.0; m * ncols];
        spmm_csr_into(csr.as_view(), &b_rm, ncols, &mut c_rm).map_err(err_s)?;
        check_rel_vec("spmm_csr_into", &c_rm, &c_want, 1e-13)?;

        let b_mat = Mat::from_fn(k, ncols, |r, c| b_rm[r * ncols + c]);
        let mut c_mat = Mat::zeros(m, ncols);
        spmm_csr_view_into(csr.as_view(), b_mat.as_ref(), c_mat.as_mut()).map_err(err_s)?;
        let c_ref = c_mat.as_ref();
        let c_view: Vec<f64> = (0..m)
            .flat_map(|r| (0..ncols).map(move |c| c_ref[(r, c)]))
            .collect();
        check_rel_vec("spmm_csr_view_into", &c_view, &c_want, 1e-13)?;
    }
    Ok(())
}

/// Verify all 8 complex FFT APIs (`FftPlan` 6 methods + `fft` / `ifft`) at `1e-200` and `1e+200`
/// across both smooth (Stockham, `n = 16`) and prime (Bluestein, `n = 17`) lengths.
fn check_fft_extreme() -> Result<(), String> {
    let mut ws = Workspace::new();
    let ncols = 5_usize;

    for n in [16_usize, 17] {
        let plan = FftPlan::new(n).map_err(err_s)?;
        let x_u: Vec<Complex64> = (0..n)
            .map(|i| Complex64::new(0.25 * (i as f64) - 1.5, -0.2 * (i as f64) + 0.9))
            .collect();
        let y_ref_u = fft(&x_u).map_err(err_s)?;
        let mut y_ortho_u = vec![Complex64::default(); n];
        plan.exec_into(
            FftDirection::Forward,
            FftNorm::Ortho,
            &x_u,
            &mut y_ortho_u,
            &mut ws,
        )
        .map_err(err_s)?;

        for scale in [1e-200_f64, 1e200_f64] {
            let scale_c = |v: &[Complex64]| -> Vec<Complex64> {
                v.iter()
                    .map(|c| Complex64::new(c.re * scale, c.im * scale))
                    .collect()
            };
            let (x_s, y_want, y_ortho_w) = (scale_c(&x_u), scale_c(&y_ref_u), scale_c(&y_ortho_u));

            let y_free = fft(&x_s).map_err(err_s)?;
            let rt_free = ifft(&y_free).map_err(err_s)?;
            check_rel_complex("fft scale-invariance", &y_free, &y_want, 1e-12)?;
            check_rel_complex("ifft(fft) round-trip", &rt_free, &x_s, 1e-12)?;

            let mut out_c = vec![Complex64::default(); n];
            plan.exec_into(
                FftDirection::Forward,
                FftNorm::Backward,
                &x_s,
                &mut out_c,
                &mut ws,
            )
            .map_err(err_s)?;
            check_rel_complex("FftPlan::exec_into", &out_c, &y_want, 1e-12)?;
            plan.exec_in_place(
                FftDirection::Backward,
                FftNorm::Backward,
                &mut out_c,
                &mut ws,
            )
            .map_err(err_s)?;
            check_rel_complex("FftPlan::exec_in_place", &out_c, &x_s, 1e-12)?;

            let in_re: Vec<f64> = x_s.iter().map(|c| c.re).collect();
            let in_im: Vec<f64> = x_s.iter().map(|c| c.im).collect();
            let (mut out_re, mut out_im) = (vec![0.0; n], vec![0.0; n]);
            plan.exec_split_into(
                FftDirection::Forward,
                FftNorm::Backward,
                &in_re,
                &in_im,
                &mut out_re,
                &mut out_im,
                &mut ws,
            )
            .map_err(err_s)?;
            check_rel_split("FftPlan::exec_split_into", &out_re, &out_im, &y_want, 1e-12)?;
            plan.exec_split_in_place(
                FftDirection::Backward,
                FftNorm::Backward,
                &mut out_re,
                &mut out_im,
                &mut ws,
            )
            .map_err(err_s)?;
            check_rel_split(
                "FftPlan::exec_split_in_place",
                &out_re,
                &out_im,
                &x_s,
                1e-12,
            )?;

            let m_in_re = Mat::from_fn(n, ncols, |r, c| in_re[r] * (1.0 + 0.1 * (c as f64)));
            let m_in_im = Mat::from_fn(n, ncols, |r, c| in_im[r] * (1.0 + 0.1 * (c as f64)));
            let (mut m_out_re, mut m_out_im) = (Mat::zeros(n, ncols), Mat::zeros(n, ncols));
            plan.exec_batch_split_into(
                FftDirection::Forward,
                FftNorm::Ortho,
                m_in_re.as_ref(),
                m_in_im.as_ref(),
                m_out_re.as_mut(),
                m_out_im.as_mut(),
                Par::Seq,
                &mut ws,
            )
            .map_err(err_s)?;
            check_rel_split(
                "FftPlan::exec_batch_split_into",
                &mat_col(&m_out_re, 0),
                &mat_col(&m_out_im, 0),
                &y_ortho_w,
                1e-12,
            )?;

            plan.exec_batch_split_in_place(
                FftDirection::Backward,
                FftNorm::Ortho,
                m_out_re.as_mut(),
                m_out_im.as_mut(),
                Par::Seq,
                &mut ws,
            )
            .map_err(err_s)?;
            for c in 0..ncols {
                check_rel_vec(
                    "FftPlan::exec_batch_split_in_place re",
                    &mat_col(&m_out_re, c),
                    &mat_col(&m_in_re, c),
                    1e-12,
                )?;
                check_rel_vec(
                    "FftPlan::exec_batch_split_in_place im",
                    &mat_col(&m_out_im, c),
                    &mat_col(&m_in_im, c),
                    1e-12,
                )?;
            }
        }
    }
    Ok(())
}

/// Verify all 8 real FFT APIs (`RfftPlan` 6 methods + `rfft` / `irfft`) across even, odd-smooth,
/// and odd-Bluestein lengths at `1e-200` and `1e+200`.
fn check_rfft_extreme() -> Result<(), String> {
    let mut ws = Workspace::new();
    let ncols = 5_usize;

    for n in [16_usize, 15, 17] {
        let rplan = RfftPlan::new(n).map_err(err_s)?;
        let clen = rplan.complex_len();
        let x_u: Vec<f64> = (0..n).map(|i| 0.3 * (i as f64) - 1.7).collect();
        let spec_ref_u = rfft(&x_u).map_err(err_s)?;

        for scale in [1e-200_f64, 1e200_f64] {
            let x_s: Vec<f64> = x_u.iter().map(|&v| v * scale).collect();
            let spec_w: Vec<Complex64> = spec_ref_u
                .iter()
                .map(|c| Complex64::new(c.re * scale, c.im * scale))
                .collect();

            let spec_free = rfft(&x_s).map_err(err_s)?;
            let back_free = irfft(&spec_free, n).map_err(err_s)?;
            check_rel_complex("rfft scale-invariance", &spec_free, &spec_w, 1e-12)?;
            check_rel_vec("irfft(rfft) round-trip", &back_free, &x_s, 1e-12)?;

            let mut spec_c = vec![Complex64::default(); clen];
            let mut rt_c = vec![0.0; n];
            rplan
                .rfft_into(FftNorm::Ortho, &x_s, &mut spec_c, &mut ws)
                .map_err(err_s)?;
            rplan
                .irfft_into(FftNorm::Ortho, &spec_c, &mut rt_c, &mut ws)
                .map_err(err_s)?;
            check_rel_vec("RfftPlan::irfft_into(rfft_into)", &rt_c, &x_s, 1e-12)?;

            let (mut sr, mut si, mut rt_s) = (vec![0.0; clen], vec![0.0; clen], vec![0.0; n]);
            rplan
                .rfft_split_into(FftNorm::Backward, &x_s, &mut sr, &mut si, &mut ws)
                .map_err(err_s)?;
            check_rel_split("RfftPlan::rfft_split_into", &sr, &si, &spec_w, 1e-12)?;
            rplan
                .irfft_split_into(FftNorm::Backward, &sr, &si, &mut rt_s, &mut ws)
                .map_err(err_s)?;
            check_rel_vec("RfftPlan::irfft_split_into", &rt_s, &x_s, 1e-12)?;

            let x_mat = Mat::from_fn(n, ncols, |r, c| x_s[r] * (1.0 + 0.1 * (c as f64)));
            let (mut sr_m, mut si_m, mut rt_m) = (
                Mat::zeros(clen, ncols),
                Mat::zeros(clen, ncols),
                Mat::zeros(n, ncols),
            );
            rplan
                .rfft_batch_split_into(
                    FftNorm::Backward,
                    x_mat.as_ref(),
                    sr_m.as_mut(),
                    si_m.as_mut(),
                    Par::Seq,
                    &mut ws,
                )
                .map_err(err_s)?;
            check_rel_split(
                "RfftPlan::rfft_batch_split_into",
                &mat_col(&sr_m, 0),
                &mat_col(&si_m, 0),
                &spec_w,
                1e-12,
            )?;

            rplan
                .irfft_batch_split_into(
                    FftNorm::Backward,
                    sr_m.as_ref(),
                    si_m.as_ref(),
                    rt_m.as_mut(),
                    Par::Seq,
                    &mut ws,
                )
                .map_err(err_s)?;
            for c in 0..ncols {
                check_rel_vec(
                    "RfftPlan::irfft_batch_split_into",
                    &mat_col(&rt_m, c),
                    &mat_col(&x_mat, c),
                    1e-12,
                )?;
            }
        }
    }
    Ok(())
}

/// Verify all 12 DCT APIs (`DctPlan` 9 methods + `dct2`, `dct3`, `idct2`) at `1e-200` and `1e+200`.
fn check_dct_extreme() -> Result<(), String> {
    let mut ws = Workspace::new();
    let ncols = 5_usize;

    for n in [16_usize, 15] {
        let dplan = DctPlan::new(n).map_err(err_s)?;
        let x_u: Vec<f64> = (0..n).map(|i| 0.25 * (i as f64) - 1.3).collect();
        let d2_ref_u = dct2(&x_u, DctNorm::Ortho).map_err(err_s)?;

        for scale in [1e-200_f64, 1e200_f64] {
            let x_s: Vec<f64> = x_u.iter().map(|&v| v * scale).collect();
            let d2_w: Vec<f64> = d2_ref_u.iter().map(|&v| v * scale).collect();

            let y2 = dct2(&x_s, DctNorm::Ortho).map_err(err_s)?;
            let rt_d3 = dct3(&y2, DctNorm::Ortho).map_err(err_s)?;
            let rt_id2 = idct2(&y2, DctNorm::Ortho).map_err(err_s)?;
            check_rel_vec("dct2 scale-invariance", &y2, &d2_w, 1e-12)?;
            check_rel_vec("dct3(dct2) ortho round-trip", &rt_d3, &x_s, 1e-12)?;
            check_rel_vec("idct2(dct2) ortho round-trip", &rt_id2, &x_s, 1e-12)?;

            let (mut out2, mut out3, mut out_id2) = (vec![0.0; n], vec![0.0; n], vec![0.0; n]);
            dplan
                .dct2_into(DctNorm::Ortho, &x_s, &mut out2, &mut ws)
                .map_err(err_s)?;
            check_rel_vec("DctPlan::dct2_into", &out2, &d2_w, 1e-12)?;

            let mut ip2 = x_s.clone();
            dplan
                .dct2_in_place(DctNorm::Ortho, &mut ip2, &mut ws)
                .map_err(err_s)?;
            check_rel_vec("DctPlan::dct2_in_place", &ip2, &d2_w, 1e-12)?;

            dplan
                .dct3_into(DctNorm::Ortho, &out2, &mut out3, &mut ws)
                .map_err(err_s)?;
            check_rel_vec("DctPlan::dct3_into", &out3, &x_s, 1e-12)?;

            dplan
                .dct3_in_place(DctNorm::Ortho, &mut ip2, &mut ws)
                .map_err(err_s)?;
            check_rel_vec("DctPlan::dct3_in_place", &ip2, &x_s, 1e-12)?;

            let y2_bw = dct2(&x_s, DctNorm::Backward).map_err(err_s)?;
            dplan
                .idct2_into(DctNorm::Backward, &y2_bw, &mut out_id2, &mut ws)
                .map_err(err_s)?;
            check_rel_vec("DctPlan::idct2_into", &out_id2, &x_s, 1e-12)?;

            let x_mat = Mat::from_fn(n, ncols, |r, c| x_s[r] * (1.0 + 0.1 * (c as f64)));
            let (mut d2_m, mut d2_ip) = (Mat::zeros(n, ncols), x_mat.clone());
            dplan
                .dct2_batch_into(
                    DctNorm::Ortho,
                    x_mat.as_ref(),
                    d2_m.as_mut(),
                    Par::Seq,
                    &mut ws,
                )
                .map_err(err_s)?;
            dplan
                .dct2_batch_in_place(DctNorm::Ortho, d2_ip.as_mut(), Par::Seq, &mut ws)
                .map_err(err_s)?;
            for c in 0..ncols {
                for r in 0..n {
                    if d2_m[(r, c)].to_bits() != d2_ip[(r, c)].to_bits() {
                        return Err(format!("DctPlan batch in-place parity failed at {scale:e}"));
                    }
                }
            }
            check_rel_vec("DctPlan::dct2_batch_into", &mat_col(&d2_m, 0), &d2_w, 1e-12)?;

            let (mut d3_m, mut id2_m) = (Mat::zeros(n, ncols), Mat::zeros(n, ncols));
            dplan
                .dct3_batch_into(
                    DctNorm::Ortho,
                    d2_m.as_ref(),
                    d3_m.as_mut(),
                    Par::Seq,
                    &mut ws,
                )
                .map_err(err_s)?;
            dplan
                .idct2_batch_into(
                    DctNorm::Ortho,
                    d2_m.as_ref(),
                    id2_m.as_mut(),
                    Par::Seq,
                    &mut ws,
                )
                .map_err(err_s)?;
            for c in 0..ncols {
                let w = mat_col(&x_mat, c);
                check_rel_vec("DctPlan::dct3_batch_into", &mat_col(&d3_m, c), &w, 1e-12)?;
                check_rel_vec("DctPlan::idct2_batch_into", &mat_col(&id2_m, c), &w, 1e-12)?;
            }
        }
    }
    Ok(())
}

/// Verify all 10 `linearspan-vml` `f32` APIs on dual-polarity extreme `f32` inputs
/// (`f32::from_bits(1)`, `f32::MIN_POSITIVE`, `±1e-25_f32`, `±1e25_f32`, `±f32::MAX`)
/// checking `into == in_place` bitwise and `<= 1 ULP` accuracy against `f64` reference.
fn check_vml_f32_extreme() -> Result<(), String> {
    let xs: [f32; 18] = [
        f32::from_bits(1),
        -f32::from_bits(1),
        f32::MIN_POSITIVE,
        -f32::MIN_POSITIVE,
        1e-25_f32,
        -1e-25_f32,
        1e-21_f32,
        -1e-21_f32,
        0.5_f32,
        2.0_f32,
        88.0_f32,
        -88.0_f32,
        1e21_f32,
        -1e21_f32,
        1e25_f32,
        -1e25_f32,
        f32::MAX,
        -f32::MAX,
    ];
    let check_pair = |name: &str, into: &[f32], ip: &[f32]| -> Result<(), String> {
        for i in 0..into.len() {
            if into[i].is_nan() && ip[i].is_nan() {
                continue;
            }
            if into[i].to_bits() != ip[i].to_bits() {
                return Err(format!(
                    "{name}: into[{i}]={:?} != ip[{i}]={:?}",
                    into[i], ip[i]
                ));
            }
        }
        Ok(())
    };

    let mut dst = [0.0_f32; 18];
    let mut ip = xs;
    exp_f32_into(&xs, &mut dst).map_err(vml_err_s)?;
    exp_f32_in_place(&mut ip);
    check_pair("exp_f32", &dst, &ip)?;
    for (i, (&x, &y)) in xs.iter().zip(&dst).enumerate() {
        let ref_y = f64::from(x).exp() as f32;
        if ref_y.is_infinite() {
            if y != f32::INFINITY {
                return Err(format!("exp_f32[{i}] ({x:e}): expected +Inf, got {y:?}"));
            }
        } else if ref_y == 0.0 {
            if y.to_bits() != 0.0_f32.to_bits() {
                return Err(format!("exp_f32[{i}] ({x:e}): expected +0.0, got {y:?}"));
            }
        } else if ulp_diff_f32(y, ref_y) > 1 {
            return Err(format!("exp_f32[{i}] ({x:e}): got {y:e} vs {ref_y:e}"));
        }
    }

    ip = xs;
    expm1_f32_into(&xs, &mut dst).map_err(vml_err_s)?;
    expm1_f32_in_place(&mut ip);
    check_pair("expm1_f32", &dst, &ip)?;
    for (i, (&x, &y)) in xs.iter().zip(&dst).enumerate() {
        let ref_y = f64::from(x).exp_m1() as f32;
        if ref_y.is_infinite() {
            if y != f32::INFINITY {
                return Err(format!("expm1_f32[{i}] ({x:e}): expected +Inf, got {y:?}"));
            }
        } else if ulp_diff_f32(y, ref_y) > 1 {
            return Err(format!("expm1_f32[{i}] ({x:e}): got {y:e} vs {ref_y:e}"));
        }
    }

    ip = xs;
    ln_f32_into(&xs, &mut dst).map_err(vml_err_s)?;
    ln_f32_in_place(&mut ip);
    check_pair("ln_f32", &dst, &ip)?;
    for (i, (&x, &y)) in xs.iter().zip(&dst).enumerate() {
        if x < 0.0 {
            if !y.is_nan() {
                return Err(format!("ln_f32[{i}] ({x:e}): expected NaN, got {y:?}"));
            }
        } else {
            let ref_y = f64::from(x).ln() as f32;
            if !y.is_finite() || ulp_diff_f32(y, ref_y) > 1 {
                return Err(format!("ln_f32[{i}] ({x:e}): got {y:e} vs {ref_y:e}"));
            }
        }
    }

    ip = xs;
    log1p_f32_into(&xs, &mut dst).map_err(vml_err_s)?;
    log1p_f32_in_place(&mut ip);
    check_pair("log1p_f32", &dst, &ip)?;
    for (i, (&x, &y)) in xs.iter().zip(&dst).enumerate() {
        if x < -1.0 {
            if !y.is_nan() {
                return Err(format!("log1p_f32[{i}] ({x:e}): expected NaN, got {y:?}"));
            }
        } else {
            let ref_y = f64::from(x).ln_1p() as f32;
            if !y.is_finite() || ulp_diff_f32(y, ref_y) > 1 {
                return Err(format!("log1p_f32[{i}] ({x:e}): got {y:e} vs {ref_y:e}"));
            }
        }
    }

    ip = xs;
    sqrt_f32_into(&xs, &mut dst).map_err(vml_err_s)?;
    sqrt_f32_in_place(&mut ip);
    check_pair("sqrt_f32", &dst, &ip)?;
    for (i, (&x, &y)) in xs.iter().zip(&dst).enumerate() {
        if x < 0.0 {
            if !y.is_nan() {
                return Err(format!("sqrt_f32[{i}] ({x:e}): expected NaN, got {y:?}"));
            }
        } else {
            let ref_y = f64::from(x).sqrt() as f32;
            if !y.is_finite() || y.to_bits() != x.sqrt().to_bits() || ulp_diff_f32(y, ref_y) > 1 {
                return Err(format!("sqrt_f32[{i}] ({x:e}): got {y:e} vs {ref_y:e}"));
            }
        }
    }
    Ok(())
}

/// Run dual-polarity extreme-scale numerical oracles for all 32 `linearspan-sparse`,
/// 28 `linearspan-fft`, and 10 `linearspan-vml` `f32` APIs.
pub(super) fn check_sparse_fft_vml_extreme_scale() -> Result<(), String> {
    check_sparse_banded_and_csc()?;
    check_sparse_cholesky_extreme()?;
    check_sparse_lu_extreme()?;
    check_sparse_spmv_spmm_extreme()?;
    check_fft_extreme()?;
    check_rfft_extreme()?;
    check_dct_extreme()?;
    check_vml_f32_extreme()?;
    Ok(())
}
