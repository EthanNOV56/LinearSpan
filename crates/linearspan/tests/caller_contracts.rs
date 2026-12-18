//! Small, hand-checkable public API examples for the release caller contracts.

use linearspan::{CsrStorage, Error, MatMut, MatRef, blas};
use linearspan_core::ExactAccumulator;

#[test]
fn arborsum_widens_a_padded_column_tile_without_losing_missing_values() {
    let data = [99., 2., -0., f32::NAN, 99., f32::INFINITY, 3., -4., 99.];
    let tile = MatRef::from_col_major_slice(&data[1..], 4, 2)
        .unwrap()
        .subrows(0, 3)
        .unwrap();
    assert!(std::ptr::eq(tile.as_storage_slice(), &data[1..8]));
    let mut rows = [77.; 9];
    let out = MatMut::from_row_major_slice_mut(&mut rows, 3, 3)
        .unwrap()
        .subcols_mut(0, 2)
        .unwrap();
    blas::transpose_tile_col_to_row_widening(tile, out).unwrap();
    assert_eq!(&rows[..3], &[2., f64::INFINITY, 77.]);
    assert_eq!(rows[3].to_bits(), (-0.0_f64).to_bits());
    assert_eq!(&rows[4..6], &[3., 77.]);
    assert!(rows[6].is_nan());
    assert_eq!(&rows[7..], &[-4., 77.]);
    // The product would overflow if computed before widening.
    assert_eq!(
        linearspan_blas::dot_f32(&[f32::MAX], &[2.]).unwrap(),
        2. * f64::from(f32::MAX)
    );
}

#[test]
fn arborsum_routes_missing_rows_before_multi_output_scoring() {
    let nan = f32::from_bits(0x7fc0_1234);
    let values = [9., 1., nan, f32::NEG_INFINITY, 2., -1., 3.];
    let dataset = CsrStorage::new(
        5,
        3,
        &[10, 11, 14, 16, 16, 17],
        &[0, 0, 1, 2, 0, 2, 1],
        &values,
    )
    .unwrap();
    let batch = dataset.slice_rows(1..5).unwrap();
    assert_eq!(batch.values()[1].to_bits(), nan.to_bits());
    assert_eq!(batch.values()[2], f32::NEG_INFINITY);
    let finite = batch.slice_rows(1..4).unwrap();
    assert_eq!(finite.base_offset(), 14);
    assert!(std::ptr::eq(finite.values(), &values[4..]));
    assert_eq!(finite.row_entries(1), Some((&[][..], &[][..])));

    #[cfg(feature = "sparse")]
    {
        use linearspan::CsrView;
        assert!(matches!(
            CsrView::try_from(batch),
            Err(Error::NonFiniteInput { name, index: 1 }) if name == "values"
        ));
        let x = CsrView::try_from(finite).unwrap();
        assert_eq!(x.base_offset(), 14);
        assert!(std::ptr::eq(x.indptr(), finite.indptr()));
        assert!(std::ptr::eq(x.indices(), finite.indices()));
        assert!(std::ptr::eq(x.values(), finite.values()));
        let empty = CsrView::try_from(batch.slice_rows(0..0).unwrap()).unwrap();
        assert_eq!((empty.nrows(), empty.ncols(), empty.nnz()), (0, 3, 0));
        assert_eq!(x.get_or_zero(0, 1), 0.);
        let mut scores = [f64::NAN; 6];
        linearspan_sparse::spmm_csr_into(x, &[1., 2., 3., 4., 5., 6.], 2, &mut scores).unwrap();
        assert_eq!(scores, [-3., -2., 0., 0., 9., 12.]);

        let weights = MatRef::from_col_major_slice(&[1., 3., 5., 2., 4., 6.], 3, 2).unwrap();
        let mut padded = [77.; 9];
        let out = MatMut::from_strided_slice_mut(&mut padded, 3, 2, 3, 1).unwrap();
        linearspan::sparse::spmm_csr_view_into(x, weights, out).unwrap();
        assert_eq!(padded, [-3., -2., 77., 0., 0., 77., 9., 12., 77.]);
    }
}

#[test]
fn statoxide_group_totals_survive_cancellation_and_failed_updates() {
    let tiny = f64::from_bits(1);
    let mut sum = ExactAccumulator::new();
    for (group, expected) in [
        ([f64::MAX, tiny, -f64::MAX], tiny),
        ([1e100, -3., -1e100], -3.),
    ] {
        sum.reset();
        sum.add_slice(&group).unwrap();
        assert!(matches!(
            sum.add_slice(&[7., f64::INFINITY, f64::NAN]),
            Err(Error::NonFiniteInput { index: 1, .. })
        ));
        assert_eq!(sum.try_finalize().unwrap().to_bits(), expected.to_bits());
    }
}

#[cfg(feature = "dense")]
mod dense {
    use super::{Error, MatMut, MatRef, blas};
    use linearspan::{Cholesky, ColMut, ColRef, Mat, Par, SymEig, Workspace};
    use linearspan_dense::ColPivQr;

    #[test]
    fn statoxide_equilibrated_regression_reports_original_units_and_leverage() {
        // Orthogonal columns 1 and 2^20 * (-1, 0, 1). The residual
        // (1, -2, 1) is orthogonal to both columns.
        let scale = 1_048_576.;
        let design = [1., -scale, 1., 0., 1., scale];
        let x = MatRef::from_row_major_slice(&design, 3, 2).unwrap();
        let mut gram = Mat::zeros(2, 2);
        blas::gram_xtx_into(gram.as_mut(), x, Par::Seq, &mut Workspace::new()).unwrap();
        assert_eq!(gram[(0, 0)], 3.);
        assert_eq!(gram[(1, 1)], 2. * scale * scale);
        assert_eq!(gram[(0, 1)], 0.);
        assert_eq!(gram[(1, 0)].to_bits(), gram[(0, 1)].to_bits());
        let qr = ColPivQr::factor_equilibrated(x).unwrap();
        assert_eq!(qr.rank(), 2);
        let beta = qr.solve_ls(ColRef::from_slice(&[0., 0., 6.])).unwrap();
        assert!((beta[0] - 2.).abs() < 1e-12);
        assert!((beta[1] * scale - 3.).abs() < 1e-12);
        let leverage = qr.hat_diag().unwrap();
        assert_eq!(leverage.len(), 3);
        for (h, expected) in leverage.iter().zip([5. / 6., 1. / 3., 5. / 6.]) {
            assert!((h - expected).abs() < 1e-12);
        }
    }

    #[test]
    fn alfa_covariance_projection_and_risk_budget_newton_step() {
        let mut ws = Workspace::new();
        let mut data = [0.; 4];
        let mut covariance = MatMut::from_row_major_slice_mut(&mut data, 2, 2).unwrap();
        let loadings = MatRef::from_row_major_slice(&[1., 1.], 1, 2).unwrap();
        blas::syrk_plus_diag_into(
            covariance.reborrow_mut(),
            &[1., 1.],
            2.,
            loadings,
            Par::Seq,
            &mut ws,
        )
        .unwrap();
        let sigma = covariance.as_ref();
        assert_eq!(sigma.as_storage_slice(), &[3., 2., 2., 3.]);
        assert_eq!(blas::quad_form(&[1., -1.], sigma).unwrap(), 2.);
        let mut hessian = SymEig::nearest_psd(sigma, 0.).unwrap();
        // At x=(1,1), budgets (1,2), the Hessian is Sigma + diag(1,2)
        // and the negative gradient is budgets - Sigma x = (-4,-3).
        hessian[(0, 0)] += 1.;
        hessian[(1, 1)] += 2.;
        Cholesky::factor_in_place(hessian.as_mut(), Par::Seq, &mut ws).unwrap();
        let mut step = [0.; 2];
        Cholesky::solve_with_factor_into(
            hessian.as_ref(),
            ColRef::from_slice(&[-4., -3.]),
            ColMut::from_slice_mut(&mut step),
        )
        .unwrap();
        assert!((step[0] + 7. / 8.).abs() < 1e-12);
        assert!((step[1] + 1. / 4.).abs() < 1e-12);

        // Shift Sigma by -2I. Clipping eigenvalues (-1,3) leaves
        // 3 times the projector onto the span of (1,1).
        covariance[(0, 0)] -= 2.;
        covariance[(1, 1)] -= 2.;
        assert!(matches!(
            Cholesky::factor(covariance.as_ref()),
            Err(Error::NotPositiveDefinite { .. })
        ));
        let projected = SymEig::nearest_psd(covariance.as_ref(), 0.).unwrap();
        assert_eq!(projected[(0, 1)].to_bits(), projected[(1, 0)].to_bits());
        for value in projected.as_ref().as_storage_slice() {
            assert!((value - 1.5).abs() < 1e-12);
        }
    }
}
