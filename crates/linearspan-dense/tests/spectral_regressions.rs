//! Public-path regressions for spectral bases, scaling and solves.

use linearspan_blas::gemm;
use linearspan_core::{
    Col, Error, Mat, MatRef, Par, Result, Workspace, frobenius_norm, norm::scale_by_pow2_exp,
};
use linearspan_dense::{ColPivQr, SymEig, SymEigBuffer, ThinSvd, ThinSvdBuffer};

fn same_bits(a: MatRef<'_, f64>, b: MatRef<'_, f64>) {
    assert_eq!(a.shape(), b.shape());
    for j in 0..a.ncols() {
        for i in 0..a.nrows() {
            assert_eq!(a[(i, j)].to_bits(), b[(i, j)].to_bits(), "({i}, {j})");
        }
    }
}

fn orthogonality_defect(q: MatRef<'_, f64>) -> Result<f64> {
    let g = gemm(q.transpose(), q, Par::Seq)?;
    let err = Mat::from_fn(q.ncols(), q.ncols(), |i, j| g[(i, j)] - f64::from(i == j));
    frobenius_norm(err.as_ref())
}

fn reconstruction_error(
    a: MatRef<'_, f64>,
    u: MatRef<'_, f64>,
    d: &[f64],
    v: MatRef<'_, f64>,
) -> Result<f64> {
    let ud = Mat::from_fn(u.nrows(), u.ncols(), |i, j| u[(i, j)] * d[j]);
    let reconstructed = gemm(ud.as_ref(), v.transpose(), Par::Seq)?;
    let err = Mat::from_fn(a.nrows(), a.ncols(), |i, j| {
        a[(i, j)] - reconstructed[(i, j)]
    });
    Ok(frobenius_norm(err.as_ref())? / frobenius_norm(a)?)
}

#[test]
fn isolated_pairs_keep_small_and_large_roots_in_their_original_units() {
    let tiny = f64::from_bits(1);
    let mut out = SymEigBuffer::default();
    let mut ws = Workspace::new();
    for n in [2, 3, 129] {
        let mut a = Mat::zeros(n, n);
        let par = Par::Threads(4);
        for sign in [1., -1.] {
            // The unscaled tangent denominator overflows, even though
            // both eigenvalues are finite. Evaluate the residual in units
            // of MAX to avoid overflowing the norm of the input.
            let x = sign * (f64::MAX * 0.5);
            a[(0, 0)] = x;
            a[(1, 1)] = tiny;
            a[(0, 1)] = x;
            a[(1, 0)] = x;
            let eig = SymEig::factor_into(a.as_ref(), par, &mut out, &mut ws).unwrap();
            let q = eig.eigenvectors();
            let vals = eig.eigenvalues();
            assert!(vals[0] < 0. && vals[n - 1] > 0.);
            for j in [0, n - 1] {
                let lambda = vals[j] / f64::MAX;
                let u = q[(0, j)];
                let v = q[(1, j)];
                assert!((u.hypot(v) - 1.).abs() < 8. * f64::EPSILON);
                assert!((0.5 * sign * (u + v) - lambda * u).abs() < 8. * f64::EPSILON);
                assert!((0.5 * sign * u - lambda * v).abs() < 8. * f64::EPSILON);
            }

            // The determinant is -1. A downward shift would discard the
            // isolated small root before the final rescaling.
            a[(0, 0)] = sign * f64::MAX;
            a[(1, 1)] = 0.;
            a[(0, 1)] = 1.;
            a[(1, 0)] = 1.;
            let eig = SymEig::factor(a.as_ref()).unwrap();
            let index = if sign > 0. { 0 } else { n - 1 };
            assert_eq!(eig.eigenvalues()[index], -sign / f64::MAX);
        }

        let h = 2_f64.powi(-26);
        a[(1, 1)] = tiny;
        a[(0, 1)] = h;
        a[(1, 0)] = h;
        // det=2^-52, and the large root is strictly above 2^1023,
        // so the small root falls just below half a subnormal.
        a[(0, 0)] = 2_f64.powi(1023);
        assert!(matches!(
            SymEig::factor_into(a.as_ref(), par, &mut out, &mut ws),
            Err(Error::NumericalInstability { .. })
        ));
        // The neighboring off-diagonal gives a representable root.
        a[(0, 1)] = h.next_down();
        a[(1, 0)] = h.next_down();
        let f = SymEig::factor_into(a.as_ref(), par, &mut out, &mut ws).unwrap();
        assert_eq!(f.eigenvalues()[n - 2], tiny);
        // With a smaller leading entry the determinant is exactly zero.
        a[(0, 0)] = 2_f64.powi(1022);
        a[(0, 1)] = h;
        a[(1, 0)] = h;
        let f = SymEig::factor_into(a.as_ref(), par, &mut out, &mut ws).unwrap();
        assert_eq!(f.eigenvalues()[n - 2].to_bits(), 0.0_f64.to_bits());
    }
}

#[test]
fn deflation_cannot_hide_overflow_at_the_last_finite_bin() {
    let tiny = f64::from_bits(1);
    for sign in [1., -1.] {
        // Equal diagonals give exact roots ±(MAX ± b). At the
        // overflow midpoint the tie rounds away from MAX.
        let half = 2.0_f64.powi(970);
        let mut a = Mat::from_fn(2, 2, |i, j| if i == j { sign * f64::MAX } else { half });
        assert!(matches!(
            SymEig::factor(a.as_ref()),
            Err(Error::NumericalInstability { .. })
        ));
        a[(1, 0)] = half.next_down();
        a[(0, 1)] = half.next_down();
        let eig = SymEig::factor(a.as_ref()).unwrap();
        assert_eq!(eig.eigenvalues()[usize::from(sign > 0.)], sign * f64::MAX);

        // At these exact binary64 entries the larger magnitude root
        // rounds to MAX. Raising |b| by one ulp takes it past the bin.
        let b = 1.5915490827265473e308_f64;
        a[(0, 0)] = sign * 3.8864926991941657e307;
        a[(1, 1)] = sign * tiny;
        a[(0, 1)] = b;
        a[(1, 0)] = b;
        let eig = SymEig::factor(a.as_ref()).unwrap();
        assert_eq!(eig.eigenvalues()[usize::from(sign > 0.)], sign * f64::MAX);
        a[(0, 1)] = b.next_up();
        a[(1, 0)] = b.next_up();
        assert!(matches!(
            SymEig::factor(a.as_ref()),
            Err(Error::NumericalInstability { .. })
        ));
    }
}

#[test]
fn wide_spectrum_with_repeated_and_zero_modes() {
    // Pair the diagonal entries in a non-monotone order. Every power of
    // two is representable, even when the largest/smallest ratio overflows.
    let scales: Vec<_> = (0..65)
        .map(|i| {
            if i == 0 {
                0.0
            } else {
                2.0_f64.powi(30 * i - 990)
            }
        })
        .collect();
    let a = Mat::from_fn(
        130,
        130,
        |i, j| if i == j { scales[(i * 17) % 65] } else { 0.0 },
    );
    let eig = SymEig::factor(a.as_ref()).unwrap();
    let svd = ThinSvd::factor_thin(a.as_ref()).unwrap();
    for i in 0..130 {
        assert_eq!(eig.eigenvalues()[i], scales[i / 2]);
        assert_eq!(svd.singular_values()[129 - i], scales[i / 2]);
    }
    assert!(orthogonality_defect(eig.eigenvectors()).unwrap() < 1e-12);
    assert!(orthogonality_defect(svd.u()).unwrap() < 1e-12);
    assert!(orthogonality_defect(svd.v()).unwrap() < 1e-12);
}

#[test]
fn interleaved_poles_restore_the_original_basis_across_thread_counts() {
    // A uniform chain has a closed-form spectrum. Its two odd/even-sized
    // children interleave at the merge, so sorting the roots alone is insufficient.
    // A dense Householder similarity preserves that spectrum and makes
    // the back-transformation nontrivial. 257 leaves a partial WY block
    // and uneven column slabs just above the parallel dispatch threshold.
    let n = 257;
    let row_sum = |i: usize| if i == 0 || i == n - 1 { 4.0 } else { 5.0 };
    let h = 2.0 / n as f64;
    let chain = Mat::from_fn(n, n, |i, j| {
        let entry = match i.abs_diff(j) {
            0 => 3.0,
            1 => 1.0,
            _ => 0.0,
        };
        entry - h * (row_sum(i) + row_sum(j)) + h * h * (5 * n - 2) as f64
    });
    let eig = SymEig::factor_with_par(chain.as_ref(), Par::Seq).unwrap();
    let other = SymEig::factor_with_par(chain.as_ref(), Par::Threads(4)).unwrap();
    for (i, &x) in eig.eigenvalues().iter().enumerate() {
        let angle = std::f64::consts::PI * (i + 1) as f64 / (n + 1) as f64;
        assert!((x - (3.0 - 2.0 * angle.cos())).abs() < 1e-12);
        assert_eq!(x.to_bits(), other.eigenvalues()[i].to_bits());
    }
    let q = eig.eigenvectors();
    same_bits(q, other.eigenvectors());
    assert!(orthogonality_defect(q).unwrap() < 1e-12);
    assert!(reconstruction_error(chain.as_ref(), q, eig.eigenvalues(), q).unwrap() < 1e-12);

    // The extra rows must participate in the left reflectors. Transposition
    // places the same requirement on the right basis of a wide matrix.
    let tall = Mat::from_fn(n + 21, n, |i, j| {
        ((i * 239 + j * 31 + i * j * 13 + 7) as f64).sin()
    });
    for a in [tall.as_ref(), tall.as_ref().transpose()] {
        let svd = ThinSvd::factor_thin_with_par(a, Par::Seq).unwrap();
        let other = ThinSvd::factor_thin_with_par(a, Par::Threads(4)).unwrap();
        for (&x, &y) in svd.singular_values().iter().zip(other.singular_values()) {
            assert_eq!(x.to_bits(), y.to_bits());
        }
        same_bits(svd.u(), other.u());
        same_bits(svd.v(), other.v());
        assert!(orthogonality_defect(svd.u()).unwrap() < 1e-12);
        assert!(orthogonality_defect(svd.v()).unwrap() < 1e-12);
        assert!(reconstruction_error(a, svd.u(), svd.singular_values(), svd.v()).unwrap() < 1e-12);
    }
}

#[test]
fn extreme_diagonals_and_rhs_retain_independent_significands() {
    let tiny = f64::from_bits(1);
    let max = f64::MAX;
    let eye = ThinSvd::factor_thin(Mat::identity(2, 2).as_ref()).unwrap();
    let mut backing = [f64::NAN; 14];
    let columns = [
        [max, tiny],
        [1e308, 1e-308],
        [tiny, -max],
        [-1e-300, max],
        [0., 0.],
    ];
    for (j, &[a, b]) in columns.iter().enumerate() {
        backing[j * 3] = a;
        backing[j * 3 + 1] = b;
    }
    let rhs = MatRef::from_strided_slice(&backing, 2, columns.len(), 1, 3).unwrap();
    same_bits(eye.solve_ls_mat(rhs, None).unwrap().as_ref(), rhs);
    let mut ws = linearspan_core::Workspace::new();
    let mut output = Mat::from_fn_row_major(2, columns.len() + 2, |_, _| f64::NAN);
    eye.solve_ls_mat_into(
        rhs,
        None,
        output.as_mut().subcols_mut(1, columns.len()).unwrap(),
        Par::Threads(4),
        &mut ws,
    )
    .unwrap();
    same_bits(output.as_ref().subcols(1, columns.len()).unwrap(), rhs);
    assert!(output[(0, 0)].is_nan() && output[(1, columns.len() + 1)].is_nan());

    for lo in [
        tiny,
        f64::from_bits(31),
        1e-308,
        f64::MIN_POSITIVE,
        1.53e-300,
    ] {
        for hi in [1.12e300, 1e308, max] {
            let a = Mat::from_row_major_slice(&[lo, 0., 0., hi], 2, 2).unwrap();
            let svd = ThinSvd::factor_thin(a.as_ref()).unwrap();
            let eig = SymEig::factor(a.as_ref()).unwrap();
            assert_eq!(svd.singular_values(), &[hi, lo]);
            assert_eq!(eig.eigenvalues(), &[lo, hi]);
            let b = Col::from_slice(&[lo, -hi]);
            let solution = svd.solve_ls(b.as_ref(), Some(0.)).unwrap();
            assert_eq!(solution.as_slice(), &[1., -1.]);
            assert_eq!(
                svd.solve_ls(b.as_ref(), None).unwrap().as_slice(),
                &[0., -1.]
            );
            if lo.recip().is_finite() {
                let pinv = svd.pinv(Some(0.)).unwrap();
                let x = svd
                    .solve_ls(Col::from_slice(&[1., 1.]).as_ref(), Some(0.))
                    .unwrap();
                for (i, d) in [lo, hi].into_iter().enumerate() {
                    let reference = d.recip().to_bits();
                    assert!(pinv[(i, i)].to_bits().abs_diff(reference) <= 1);
                    assert!(x[i].to_bits().abs_diff(reference) <= 1);
                    assert_eq!(pinv[(i, 1 - i)], 0.);
                }
            } else {
                assert!(matches!(
                    svd.pinv(Some(0.)),
                    Err(Error::NumericalInstability { .. })
                ));
            }
        }
    }
}

#[test]
fn extreme_null_projection_and_unrepresentable_components_are_distinct() {
    let tiny = f64::from_bits(1);
    let svd = ThinSvd::factor_thin(Mat::from_fn(2, 2, |_, _| 4e307).as_ref()).unwrap();
    let zero = svd
        .solve_ls(Col::from_slice(&[1e-100, -1e-100]).as_ref(), None)
        .unwrap();
    assert_eq!(zero.as_slice(), &[0., 0.]);
    assert!(matches!(
        svd.solve_ls(Col::from_slice(&[1e-100, 1e-100]).as_ref(), None),
        Err(Error::NumericalInstability { .. })
    ));
    // The only active product is tiny. A huge component in Null(Aᵀ)
    // cannot make that contribution a cancellation of opposite signs.
    let single =
        ThinSvd::factor_thin(Mat::from_row_major_slice(&[2., 0.], 2, 1).unwrap().as_ref()).unwrap();
    assert!(matches!(
        single.solve_ls(Col::from_slice(&[tiny, f64::MAX]).as_ref(), None),
        Err(Error::NumericalInstability { .. })
    ));
    let diag = ThinSvd::factor_thin(
        Mat::from_row_major_slice(&[1., 0., 0., 2.], 2, 2)
            .unwrap()
            .as_ref(),
    )
    .unwrap();
    assert!(matches!(
        diag.solve_ls(Col::from_slice(&[8., tiny]).as_ref(), None),
        Err(Error::NumericalInstability { .. })
    ));
}

fn refined(a: MatRef<'_, f64>, b: MatRef<'_, f64>, tol: Option<f64>, par: Par) -> Result<Mat<f64>> {
    let mut out = Mat::from_fn_row_major(a.ncols(), b.ncols(), |_, _| f64::NAN);
    ThinSvd::solve_ls_refined_into(
        a,
        b,
        tol,
        out.as_mut(),
        par,
        &mut ThinSvdBuffer::default(),
        &mut Workspace::new(),
    )?;
    Ok(out)
}

#[test]
fn refined_svd_handles_equilibrated_polynomials_and_separate_rhs_scales() {
    // The first RHS is Wampler1. Change the coefficients, global design
    // scale and each RHS scale independently of the column equilibration.
    let x = Mat::from_fn(21, 6, |i, j| (i as f64).powi(j as i32));
    let qr = ColPivQr::factor_equilibrated(x.as_ref()).unwrap();
    let exps = qr.col_scale_exponents();
    let betas = [[1.0; 6], [0.5, -1.0, -2.0, 3.0, -0.5, 1.0], [0.0; 6]];
    for (a_shift, b_shifts) in [
        (0, [0, -1000, 0]),
        (-970, [-1000, -5, 0]),
        (980, [1000, 5, 0]),
    ] {
        let a = Mat::from_fn_row_major(21, 6, |i, j| {
            scale_by_pow2_exp(x[(i, j)], a_shift - exps[j])
        });
        let b = Mat::from_fn(21, 3, |i, c| {
            let y = (0..6).map(|j| x[(i, j)] * betas[c][j]).sum();
            scale_by_pow2_exp(y, b_shifts[c])
        });
        let fit = refined(a.as_ref(), b.as_ref(), Some(0.0), Par::Seq).unwrap();
        let other = refined(
            a.to_col_major().as_ref(),
            b.to_row_major().as_ref(),
            None,
            Par::Threads(4),
        )
        .unwrap();
        same_bits(fit.as_ref(), other.as_ref());
        for c in 0..b.ncols() {
            for j in 0..6 {
                let value = scale_by_pow2_exp(fit[(j, c)], a_shift - b_shifts[c] - exps[j]);
                assert!(
                    (value - betas[c][j]).abs() < 1e-12,
                    "col {c}, j {j}, got {value}"
                );
            }
        }
    }
}

#[test]
fn refined_svd_corrects_small_singular_modes_with_orthogonal_noise() {
    // Aᵀ[1,-2,1] = 0 exactly, so the least-squares solution is (3,-1).
    // For d=2^-32 the condition number is about 1e10. The last steps can
    // improve coefficients while both squared residuals round to 6.
    let z = [-1.0, 0.0, 1.0];
    for e in [-16, -24, -32] {
        let d = scale_by_pow2_exp(1.0, e);
        let a = Mat::from_fn(3, 2, |i, j| if j == 0 { 1.0 } else { 1.0 + d * z[i] });
        let b = Mat::from_fn(3, 1, |i, _| 2.0 - d * z[i] + [1.0, -2.0, 1.0][i]);
        let fit = refined(a.as_ref(), b.as_ref(), None, Par::Seq).unwrap();
        assert!((fit[(0, 0)] - 3.0).abs() < 1e-11);
        assert!((fit[(1, 0)] + 1.0).abs() < 1e-11);
    }
}

#[test]
fn refined_svd_preserves_wide_truncated_and_range_sensitive_solutions() {
    let check = |a: Mat<f64>, b: Mat<f64>, tol| {
        let factor = ThinSvd::factor_thin_with_par(a.as_ref(), Par::Seq).unwrap();
        let base = factor.solve_ls_mat(b.as_ref(), tol).unwrap();
        let fit = refined(a.as_ref(), b.as_ref(), tol, Par::Seq).unwrap();
        same_bits(base.as_ref(), fit.as_ref());
    };
    let a = Mat::from_row_major_slice(&[1., 2., 3., 1., 3., 5.], 3, 2).unwrap();
    let b = Mat::from_fn(3, 1, |i, _| (i + 1) as f64);
    check(a.clone(), b.clone(), Some(0.5));
    check(
        Mat::from_fn(2, 3, |i, j| a[(j, i)]),
        Mat::identity(2, 2),
        None,
    );
    check(Mat::from_fn(3, 2, |i, _| i as f64), b.clone(), None);
    check(Mat::zeros(3, 2), b, None);
    // A zero tolerance retains this near-null mode. Default rank deficiency
    // still disallows refinement, and the requested tolerance must survive.
    let tiny = scale_by_pow2_exp(1.0, -70);
    check(
        Mat::from_row_major_slice(&[1., 0., 0., tiny], 2, 2).unwrap(),
        Mat::identity(2, 2),
        Some(0.0),
    );
    let mixed = Mat::from_row_major_slice(&[1e300, f64::from_bits(1)], 2, 1).unwrap();
    check(Mat::identity(2, 2), mixed, None);
    check(Mat::identity(2, 2), Mat::zeros(2, 0), None);
}

#[test]
fn refined_svd_propagates_input_and_ordinary_solve_errors() {
    let a = Mat::identity(2, 2);
    let b = Mat::identity(2, 1);
    let bad = Mat::from_fn(2, 1, |_, _| f64::NAN);
    for (design, rhs, tol) in [
        (&a, &bad, None),
        (&bad, &b, None),
        (&a, &b, Some(f64::INFINITY)),
    ] {
        assert!(matches!(
            refined(design.as_ref(), rhs.as_ref(), tol, Par::Seq),
            Err(Error::NonFiniteInput { .. })
        ));
    }
    assert!(matches!(
        refined(a.as_ref(), b.as_ref(), Some(-1.0), Par::Seq),
        Err(Error::InvalidInput { .. })
    ));
    assert!(matches!(
        refined(a.as_ref(), Mat::zeros(3, 1).as_ref(), None, Par::Seq),
        Err(Error::DimensionMismatch { .. })
    ));
    for (m, n) in [(1, 1), (2, 2)] {
        let mut out = Mat::zeros(m, n);
        assert!(matches!(
            ThinSvd::solve_ls_refined_into(
                a.as_ref(),
                b.as_ref(),
                None,
                out.as_mut(),
                Par::Seq,
                &mut ThinSvdBuffer::default(),
                &mut Workspace::new(),
            ),
            Err(Error::DimensionMismatch { .. })
        ));
    }
    for (v, w) in [(1e300, 1e-300), (1e-300, 1e300)] {
        let a = Mat::from_fn(1, 1, |_, _| v);
        let b = Mat::from_fn(1, 1, |_, _| w);
        assert!(matches!(
            refined(a.as_ref(), b.as_ref(), None, Par::Seq),
            Err(Error::NumericalInstability { .. })
        ));
    }
}
