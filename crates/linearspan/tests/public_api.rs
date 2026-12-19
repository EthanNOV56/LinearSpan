//! End-to-end checks of storage, arithmetic and solver interfaces exposed by the facade.
#![forbid(unsafe_code)]

use linearspan::{CsrStorage, Error, ExactAccumulator, MatMut, MatRef, blas};
use linearspan_blas as _;
use linearspan_core as _;
#[cfg(feature = "dense")]
use linearspan_dense as _;
#[cfg(feature = "sparse")]
use linearspan_sparse as _;

#[test]
fn widened_tiles_preserve_padding_signed_zero_and_nonfinite_entries() {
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
        blas::dot_f32(&[f32::MAX], &[2.]).unwrap(),
        2. * f64::from(f32::MAX)
    );
}

#[test]
fn csr_subviews_validate_only_active_values_and_multiply_strided_rhs() {
    let nan = f32::from_bits(0x7fc0_1234);
    let values = [9., 1., nan, f32::NEG_INFINITY, 2., -1., 3.];
    let storage = CsrStorage::new(
        5,
        3,
        &[10, 11, 14, 16, 16, 17],
        &[0, 0, 1, 2, 0, 2, 1],
        &values,
    )
    .unwrap();
    let rows = storage.slice_rows(1..5).unwrap();
    assert_eq!(rows.values()[1].to_bits(), nan.to_bits());
    assert_eq!(rows.values()[2], f32::NEG_INFINITY);
    let finite = rows.slice_rows(1..4).unwrap();
    assert_eq!(finite.base_offset(), 14);
    assert!(std::ptr::eq(finite.values(), &values[4..]));
    assert_eq!(finite.row_entries(1), Some((&[][..], &[][..])));

    #[cfg(feature = "sparse")]
    {
        use linearspan::CsrView;
        assert!(matches!(
            CsrView::try_from(rows),
            Err(Error::NonFiniteInput { name, index: 1 }) if name == "values"
        ));
        let x = CsrView::try_from(finite).unwrap();
        assert_eq!(x.base_offset(), 14);
        assert!(std::ptr::eq(x.indptr(), finite.indptr()));
        assert!(std::ptr::eq(x.indices(), finite.indices()));
        assert!(std::ptr::eq(x.values(), finite.values()));
        let empty = CsrView::try_from(rows.slice_rows(0..0).unwrap()).unwrap();
        assert_eq!((empty.nrows(), empty.ncols(), empty.nnz()), (0, 3, 0));
        assert_eq!(x.get_or_zero(0, 1), 0.);
        let mut product = [f64::NAN; 6];
        linearspan::sparse::spmm_csr_into(x, &[1., 2., 3., 4., 5., 6.], 2, &mut product).unwrap();
        assert_eq!(product, [-3., -2., 0., 0., 9., 12.]);

        let rhs = MatRef::from_col_major_slice(&[1., 3., 5., 2., 4., 6.], 3, 2).unwrap();
        let mut padded = [77.; 9];
        let out = MatMut::from_strided_slice_mut(&mut padded, 3, 2, 3, 1).unwrap();
        linearspan::sparse::spmm_csr_view_into(x, rhs, out).unwrap();
        assert_eq!(padded, [-3., -2., 77., 0., 0., 77., 9., 12., 77.]);
    }
}

#[test]
fn exact_accumulator_rejects_nonfinite_slices_atomically() {
    let tiny = f64::from_bits(1);
    let mut sum = ExactAccumulator::new();
    for (terms, expected) in [
        ([f64::MAX, tiny, -f64::MAX], tiny),
        ([1e100, -3., -1e100], -3.),
    ] {
        sum.reset();
        sum.add_slice(&terms).unwrap();
        assert!(matches!(
            sum.add_slice(&[7., f64::INFINITY, f64::NAN]),
            Err(Error::NonFiniteInput { index: 1, .. })
        ));
        assert_eq!(sum.try_finalize().unwrap().to_bits(), expected.to_bits());
    }
}

#[cfg(feature = "sparse")]
#[test]
fn sparse_cholesky_and_pcg_require_different_parts_of_csc() {
    use linearspan::{CscMat, SparseCholesky, Workspace, solve_spd_cg_into};

    let lower = CscMat::from_triplets(2, 2, &[(0, 0, 4.), (1, 0, 2.), (1, 1, 3.)]).unwrap();
    let b = [6., 5.];
    let direct = SparseCholesky::factor(&lower).unwrap().solve(&b).unwrap();
    let initial = [3., -1.];
    let mut x = initial;
    let mut ws = Workspace::new();
    assert!(matches!(
        solve_spd_cg_into(lower.as_view(), &b, &mut x, 1e-12, 10, &mut ws),
        Err(Error::InvalidInput { .. })
    ));
    assert_eq!(x, initial);
    let full =
        CscMat::from_triplets(2, 2, &[(0, 0, 4.), (1, 0, 2.), (0, 1, 2.), (1, 1, 3.)]).unwrap();
    full.solve_spd_cg_into(&b, &mut x, 1e-12, 10, &mut ws)
        .unwrap();
    for i in 0..2 {
        assert!((direct[i] - 1.).abs() < 1e-13);
        assert!((x[i] - direct[i]).abs() < 1e-11);
    }
}

#[cfg(feature = "sparse")]
#[test]
fn pcg_reports_the_iteration_of_negative_curvature() {
    use linearspan::{CscMat, Workspace};

    let a = CscMat::from_triplets(2, 2, &[(0, 0, 1.), (1, 0, 2.), (0, 1, 2.), (1, 1, 1.)]).unwrap();
    let mut ws = Workspace::new();
    // [1, -1] is a negative eigenvector. The right-hand side
    // [1, 0] gives one positive curvature before the first failure.
    for (b, expected) in [([1., -1.], 0), ([1., 0.], 1)] {
        assert!(matches!(
            a.solve_spd_cg_into(&b, &mut [0.; 2], 1e-12, 10, &mut ws),
            Err(Error::NotPositiveDefinite { pivot_index, pivot_value })
                if pivot_index == expected && pivot_value < 0.
        ));
    }
}

#[cfg(feature = "dense")]
mod dense {
    use super::{Error, MatMut, MatRef, blas};
    use linearspan::{Cholesky, ColPivQr, ColRef, Mat, Par, SymEig, Workspace};

    #[test]
    fn cholesky_and_symmetric_eigenvalues_read_different_triangles() {
        let a = MatRef::from_row_major_slice(&[4., f64::NAN, 2., 3.], 2, 2).unwrap();
        let b = [6., 5.];
        let x = Cholesky::factor(a)
            .unwrap()
            .solve(ColRef::from_slice(&b))
            .unwrap();
        let mut residual = b;
        blas::symv_into(-1., &mut residual, 1., a, x.as_slice()).unwrap();
        assert!(linearspan::l2_norm(&residual) / linearspan::l2_norm(&b) < 1e-13);
        assert!(matches!(
            SymEig::factor(a),
            Err(Error::NonFiniteInput { index: 2, .. })
        ));
        let a = MatRef::from_row_major_slice(&[4., 0., 2., 3.], 2, 2).unwrap();
        let eig = SymEig::factor(a).unwrap();
        // SymEig averages 0 and 2. The characteristic polynomial is λ² − 7λ + 11.
        for (&value, sign) in eig.eigenvalues().iter().zip([-1., 1.]) {
            assert!((value - (7. + sign * 5_f64.sqrt()) / 2.).abs() < 1e-13);
        }
    }

    #[test]
    fn full_row_rank_still_allows_multiple_exact_solutions() {
        let a = MatRef::from_row_major_slice(&[1., 0., 1., 0., 1., 1.], 2, 3).unwrap();
        let qr = ColPivQr::factor_equilibrated(a).unwrap();
        assert!(qr.is_full_rank());
        assert_eq!(qr.rank(), a.nrows());
        assert!(qr.rank() < a.ncols());
        let x = qr.solve_ls(ColRef::from_slice(&[1., 1.])).unwrap();
        assert!((x[0] + x[2] - 1.).abs() < 1e-13);
        assert!((x[1] + x[2] - 1.).abs() < 1e-13);
    }

    #[test]
    fn equilibrated_qr_restores_units_and_projector_diagonal() {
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
    fn diagonal_shift_moves_one_gram_eigenvalue_below_zero() {
        // A rank-one Gram has eigenvectors (1, 1) and (1, -1).
        // A negative diagonal shift makes the second mode indefinite.
        let mut ws = Workspace::new();
        let mut data = [f64::NAN; 4];
        let mut a = MatMut::from_row_major_slice_mut(&mut data, 2, 2).unwrap();
        let x = MatRef::from_row_major_slice(&[1., 1.], 1, 2).unwrap();
        blas::syrk_plus_diag_into(a.reborrow_mut(), &[-1., -1.], 2., x, Par::Seq, &mut ws).unwrap();
        let a = a.as_ref();
        assert_eq!(a.as_storage_slice(), &[1., 2., 2., 1.]);
        assert_eq!(blas::quad_form(&[1., -1.], a).unwrap(), -2.);
        assert!(matches!(
            Cholesky::factor(a),
            Err(Error::NotPositiveDefinite { .. })
        ));
        let projected = SymEig::nearest_psd(a, 0.).unwrap();
        assert_eq!(projected[(0, 1)].to_bits(), projected[(1, 0)].to_bits());
        for value in projected.as_ref().as_storage_slice() {
            assert!((value - 1.5).abs() < 1e-12);
        }
    }
}

#[test]
fn gemm_recovers_cancellation_beyond_binary64() {
    use linearspan::Par;
    let a = MatRef::from_row_major_slice(&[f64::MAX, f64::MAX], 1, 2).unwrap();
    let b = MatRef::from_col_major_slice(&[2., -2.], 2, 1).unwrap();
    assert_eq!(blas::gemm(a, b, Par::Seq).unwrap()[(0, 0)], 0.);
}

#[test]
fn products_reject_unrepresentable_results() {
    let a = MatRef::from_col_major_slice(&[f64::MAX], 1, 1).unwrap();
    let b = MatRef::from_col_major_slice(&[2.], 1, 1).unwrap();
    let out_of_range = |r| matches!(r, Err(Error::NumericalInstability { .. }));
    assert!(out_of_range(blas::gemm(a, b, linearspan::Par::Seq)));
    #[cfg(feature = "dense")]
    {
        assert!(out_of_range(linearspan::dense::kronecker(a, b)));
        assert!(out_of_range(linearspan::dense::khatri_rao(a, b)));
    }
}

#[cfg(feature = "sparse")]
#[test]
fn constant_hp_series_has_zero_cycle() {
    let bands: &[&[f64]] = &[
        &[14401., 72001., 86401., 72001., 14401.],
        &[-28800., -57600., -57600., -28800.],
        &[14400.; 3],
    ];
    let factor = linearspan::BandedCholesky::factor(bands).unwrap();
    let mut x = [0.; 5];
    factor
        .solve_refined_into(bands, &[10.; 5], &mut x, &mut linearspan::Workspace::new())
        .unwrap();
    assert_eq!(x, [10.; 5]);
}

#[test]
fn interleaved_groups_replay_only_uncertain_totals() {
    use linearspan::{NeumaierSum, neumaier_sum};
    let codes = [0, 1, 0, 1, 0, 2, 2, 2];
    let values = [1e100, 3., 1., 4., -1e100, f64::MAX, f64::MAX, -f64::MAX];
    let mut groups = [NeumaierSum::new(); 3];
    for (g, x) in codes.into_iter().zip(values) {
        groups[g].add(x).unwrap();
    }
    let fast = groups.map(|s| s.finish());
    assert_eq!(fast, [None, Some(7.), None]);
    let mut exact = [ExactAccumulator::new(), ExactAccumulator::new()];
    for (g, x) in codes.into_iter().zip(values) {
        if fast[g].is_none() {
            exact[g / 2].add(x);
        }
    }
    let totals = [
        exact[0].try_finalize().unwrap(),
        fast[1].unwrap(),
        exact[1].try_finalize().unwrap(),
    ];
    assert_eq!(totals, [1., 7., f64::MAX]);
    for (g, sum) in groups.iter_mut().enumerate() {
        let terms: Vec<_> = codes
            .into_iter()
            .zip(values)
            .filter_map(|(c, v)| (c == g).then_some(v))
            .collect();
        assert_eq!(neumaier_sum(&terms), Ok(totals[g]));
        sum.reset();
        assert_eq!(sum.finish(), Some(0.));
        sum.add(2.).unwrap();
        for x in [f64::INFINITY, f64::NEG_INFINITY, f64::NAN] {
            assert!(matches!(
                sum.add(x),
                Err(Error::NonFiniteInput { index: 1, .. })
            ));
            assert_eq!(sum.finish(), Some(2.));
        }
        sum.add(-2.).unwrap();
        assert_eq!(sum.finish(), None);
    }
}

#[cfg(feature = "dense")]
#[test]
fn lu_shares_the_exact_signed_result_across_readers_and_clones() {
    use linearspan::{Lu, Mat};
    let d = [1e-5, 1. + f64::EPSILON, -1e5];
    let a = Mat::from_fn(3, 3, |i, j| if i == (j + 1) % 3 { d[j] } else { 0. });
    let lu = Lu::factor(a.as_ref()).unwrap();
    let mut logs = ExactAccumulator::new();
    for x in d {
        logs.add(f64::abs(x).ln());
    }
    let want = (-1., logs.try_finalize().unwrap());
    std::thread::scope(|s| {
        for _ in 0..4 {
            s.spawn(|| assert_eq!(lu.log_abs_det(), want));
        }
    });
    assert_eq!(lu.clone().log_abs_det(), want);
}
