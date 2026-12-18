//! Public-path regressions for spectral bases, scaling and solves.

use linearspan_blas::gemm;
use linearspan_core::{Col, Error, Mat, MatRef, Par, Result, frobenius_norm};
use linearspan_dense::{SymEig, ThinSvd};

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
