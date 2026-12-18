//! Verify retained outputs or replay owned calls under the table's faer thread setting.
use faer::Side;
use faer::linalg::solvers::{DenseSolveCore, Solve, SolveLstsq};
use linearspan::{Cholesky, Col, Lu, Mat, MatRef, Par, SmallQr, SymEig, ThinSvd, blas};

use crate::data::{
    col_to_faer_mat, gen_col, ls_to_faer, ortho_err, rel_frob_diff_ls_vs_faer, rel_vec_diff,
};

// The timing inputs have random spectra. The tighter clustered-spectrum gate
// is measured independently on dedicated accuracy fixtures.
const DENSE: f64 = 1e-12;

fn check(label: &str, metric: &str, error: f64, limit: f64) -> Result<(), String> {
    if error.is_finite() && error <= limit {
        Ok(())
    } else {
        Err(format!("{label} {metric}: {error:e} (limit {limit:e})"))
    }
}

pub(crate) fn product(
    label: &str,
    a: MatRef<'_, f64>,
    b: faer::MatRef<'_, f64>,
    symmetric: bool,
) -> Result<(), String> {
    check(
        label,
        "relative product error",
        rel_frob_diff_ls_vs_faer(a, b),
        1e-13,
    )?;
    if symmetric {
        if a.nrows() != a.ncols() {
            return Err(format!("{label} expected square product"));
        }
        for j in 0..a.ncols() {
            for i in j + 1..a.nrows() {
                if a[(i, j)].to_bits() != a[(j, i)].to_bits()
                    || b[(i, j)].to_bits() != b[(j, i)].to_bits()
                {
                    return Err(format!("{label} asymmetric at ({i}, {j})"));
                }
            }
        }
    }
    Ok(())
}

pub(crate) fn small_qr(
    x: MatRef<'_, f64>,
    y: &Col<f64>,
    xf: &faer::Mat<f64>,
    yf: &faer::Mat<f64>,
    out: &[f64],
    rhs: &faer::Mat<f64>,
) -> Result<(), String> {
    let owned = SmallQr::factor(x, 1e-12)
        .and_then(|qr| qr.solve_ls(y.as_ref()))
        .map_err(|e| format!("SmallQr: {e}"))?;
    let owned_f = xf.qr().solve_lstsq(yf);
    let xty = blas::gemv(x.transpose(), y.as_slice()).map_err(|e| e.to_string())?;
    for (label, beta, other) in [
        ("SmallQr reuse", out, rhs),
        ("SmallQr owned", owned.as_slice(), &owned_f),
    ] {
        let p = x.ncols();
        if beta.len() != p || other.nrows() < p || other.ncols() != 1 {
            return Err(format!("{label} invalid solution shape"));
        }
        // Only the leading p rows of faer's in-place RHS are coefficients.
        let reference: Vec<_> = (0..p).map(|i| other[(i, 0)]).collect();
        check(label, "coefficients", rel_vec_diff(beta, &reference), DENSE)?;
        for (i, (&actual, &expected)) in beta.iter().zip(&reference).enumerate() {
            if (actual - expected).abs() > DENSE * (1.0 + expected.abs()) {
                return Err(format!("{label} solution mismatch at {i}"));
            }
        }
        for solution in [beta, &reference] {
            let fitted = blas::gemv(x, solution).map_err(|e| e.to_string())?;
            let xt_fit = blas::gemv(x.transpose(), fitted.as_slice()).map_err(|e| e.to_string())?;
            check(
                label,
                "normal equations",
                rel_vec_diff(xt_fit.as_slice(), xty.as_slice()),
                DENSE,
            )?;
        }
    }
    Ok(())
}

pub(crate) fn cholesky_in_place(
    a: MatRef<'_, f64>,
    ls: MatRef<'_, f64>,
    other: faer::MatRef<'_, f64>,
) -> Result<(), String> {
    let n = a.nrows();
    if [
        a.ncols(),
        ls.nrows(),
        ls.ncols(),
        other.nrows(),
        other.ncols(),
    ] != [n; 5]
    {
        return Err("Cholesky factor shape mismatch".into());
    }
    if (0..n).any(|i| ls[(i, i)] <= 0.0 || other[(i, i)] <= 0.0) {
        return Err("Cholesky nonpositive diagonal".into());
    }
    // faer only specifies the lower triangle. LinearSpan also clears the
    // strict upper triangle on a successful in-place factorization.
    if (0..n).any(|j| (0..j).any(|i| ls[(i, j)] != 0.)) {
        return Err("Cholesky did not clear the upper triangle".into());
    }
    let l = Mat::from_fn(n, n, |i, j| if i >= j { ls[(i, j)] } else { 0.0 });
    let lf = faer::Mat::from_fn(n, n, |i, j| if i >= j { other[(i, j)] } else { 0.0 });
    check(
        "Cholesky",
        "lower factor",
        rel_frob_diff_ls_vs_faer(l.as_ref(), lf.as_ref()),
        DENSE,
    )?;
    let recon =
        blas::gemm(l.as_ref(), l.as_ref().transpose(), Par::Seq).map_err(|e| e.to_string())?;
    check(
        "Cholesky",
        "LinearSpan reconstruction",
        rel_frob_diff_ls_vs_faer(recon.as_ref(), ls_to_faer(a).as_ref()),
        DENSE,
    )?;
    check(
        "Cholesky",
        "faer reconstruction",
        rel_frob_diff_ls_vs_faer(a, (&lf * lf.transpose()).as_ref()),
        DENSE,
    )
}

fn solves(
    label: &str,
    a: MatRef<'_, f64>,
    b: &Col<f64>,
    x: Col<f64>,
    xf: faer::Mat<f64>,
) -> Result<(), String> {
    let reference: Vec<_> = (0..xf.nrows()).map(|i| xf[(i, 0)]).collect();
    check(
        label,
        "solution",
        rel_vec_diff(x.as_slice(), &reference),
        DENSE,
    )?;
    for solution in [x.as_slice(), &reference] {
        let ax = blas::gemv(a, solution).map_err(|e| e.to_string())?;
        check(
            label,
            "solve residual",
            rel_vec_diff(ax.as_slice(), b.as_slice()),
            DENSE,
        )?;
    }
    Ok(())
}

pub(crate) fn cholesky(a: MatRef<'_, f64>, af: &faer::Mat<f64>, par: Par) -> Result<(), String> {
    let ls = Cholesky::factor_with_par(a, par).map_err(|e| e.to_string())?;
    let f = af
        .llt(Side::Lower)
        .map_err(|e| format!("faer LLT: {e:?}"))?;
    cholesky_in_place(a, ls.lower_factor(), f.L())?;
    let b = gen_col(a.nrows(), 302);
    let x = ls.solve(b.as_ref()).map_err(|e| e.to_string())?;
    solves("Cholesky", a, &b, x, f.solve(col_to_faer_mat(b.as_slice())))
}

pub(crate) fn lu(a: MatRef<'_, f64>, af: &faer::Mat<f64>, par: Par) -> Result<(), String> {
    let ls = Lu::factor_with_par(a, par).map_err(|e| e.to_string())?;
    let f = af.partial_piv_lu();
    let n = a.nrows();
    let factors = ls.factors();
    let l = Mat::from_fn(n, n, |i, j| {
        if i > j {
            factors[(i, j)]
        } else {
            f64::from(i == j)
        }
    });
    let u = Mat::from_fn(n, n, |i, j| if i <= j { factors[(i, j)] } else { 0.0 });
    let recon = blas::gemm(l.as_ref(), u.as_ref(), Par::Seq).map_err(|e| e.to_string())?;
    let pa = faer::Mat::from_fn(n, n, |i, j| af[(ls.row_permutation()[i], j)]);
    check(
        "LU",
        "LinearSpan reconstruction",
        rel_frob_diff_ls_vs_faer(recon.as_ref(), pa.as_ref()),
        DENSE,
    )?;
    check(
        "LU",
        "faer reconstruction",
        rel_frob_diff_ls_vs_faer(a, f.reconstruct().as_ref()),
        DENSE,
    )?;
    let b = gen_col(n, 402);
    let x = ls.solve(b.as_ref()).map_err(|e| e.to_string())?;
    solves("LU", a, &b, x, f.solve(col_to_faer_mat(b.as_slice())))
}

fn basis(label: &str, q: MatRef<'_, f64>, other: faer::MatRef<'_, f64>) -> Result<(), String> {
    let qf = Mat::from_fn(other.nrows(), other.ncols(), |i, j| other[(i, j)]);
    check(label, "LinearSpan orthogonality", ortho_err(q)?, DENSE)?;
    check(label, "faer orthogonality", ortho_err(qf.as_ref())?, DENSE)
}

fn spectral(
    label: &str,
    a: MatRef<'_, f64>,
    af: &faer::Mat<f64>,
    u: MatRef<'_, f64>,
    s: &[f64],
    v: MatRef<'_, f64>,
    other: faer::Mat<f64>,
) -> Result<(), String> {
    let scaled = Mat::from_fn(u.nrows(), u.ncols(), |i, j| u[(i, j)] * s[j]);
    let recon = blas::gemm(scaled.as_ref(), v.transpose(), Par::Seq).map_err(|e| e.to_string())?;
    check(
        label,
        "LinearSpan reconstruction",
        rel_frob_diff_ls_vs_faer(recon.as_ref(), af.as_ref()),
        DENSE,
    )?;
    check(
        label,
        "faer reconstruction",
        rel_frob_diff_ls_vs_faer(a, other.as_ref()),
        DENSE,
    )
}

pub(crate) fn symeig(a: MatRef<'_, f64>, af: &faer::Mat<f64>, par: Par) -> Result<(), String> {
    let ls = SymEig::factor_with_par(a, par).map_err(|e| e.to_string())?;
    let f = af
        .self_adjoint_eigen(Side::Lower)
        .map_err(|e| format!("faer SymEig: {e:?}"))?;
    let s: Vec<_> = (0..a.nrows()).map(|i| f.S().column_vector()[i]).collect();
    check(
        "SymEig",
        "eigenvalues",
        rel_vec_diff(ls.eigenvalues(), &s),
        DENSE,
    )?;
    let q = ls.eigenvectors();
    basis("SymEig", q, f.U())?;
    spectral("SymEig", a, af, q, ls.eigenvalues(), q, f.reconstruct())
}

pub(crate) fn thin_svd(a: MatRef<'_, f64>, af: &faer::Mat<f64>, par: Par) -> Result<(), String> {
    let ls = ThinSvd::factor_thin_with_par(a, par).map_err(|e| e.to_string())?;
    let f = af.thin_svd().map_err(|e| format!("faer SVD: {e:?}"))?;
    let s: Vec<_> = (0..a.nrows().min(a.ncols()))
        .map(|i| f.S().column_vector()[i])
        .collect();
    check(
        "ThinSvd",
        "singular values",
        rel_vec_diff(ls.singular_values(), &s),
        DENSE,
    )?;
    basis("ThinSvd U", ls.u(), f.U())?;
    basis("ThinSvd V", ls.v(), f.V())?;
    spectral(
        "ThinSvd",
        a,
        af,
        ls.u(),
        ls.singular_values(),
        ls.v(),
        f.reconstruct(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn product_rejects_asymmetry_and_nonfinite_values() {
        let mut a = Mat::zeros(2, 2);
        let mut b = faer::Mat::zeros(2, 2);
        a[(0, 1)] = -0.0;
        assert!(product("Gram", a.as_ref(), b.as_ref(), true).is_err());
        a[(0, 1)] = 0.0;
        b[(0, 1)] = -0.0;
        assert!(product("Gram", a.as_ref(), b.as_ref(), true).is_err());
        b[(0, 1)] = f64::NAN;
        assert!(product("GEMM", a.as_ref(), b.as_ref(), false).is_err());
    }
}
