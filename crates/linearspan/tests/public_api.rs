//! End-to-end checks of storage, arithmetic and solver interfaces exposed by the facade.
#![forbid(unsafe_code)]

use linearspan::{CsrStorage, Error, ExactAccumulator, MatMut, MatRef, blas};
use linearspan_blas as _;
use linearspan_core as _;
#[cfg(feature = "dense")]
use linearspan_dense as _;
#[cfg(feature = "fft")]
use linearspan_fft as _;
#[cfg(feature = "sparse")]
use linearspan_sparse as _;
#[cfg(feature = "vml")]
use linearspan_vml as _;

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

#[test]
fn facade_v013_core_and_blas_primitives() {
    use linearspan::{LowRankPlusDiag, Mat, Par, Workspace};

    // CsrStorage::is_empty
    let empty_csr = CsrStorage::new(0, 3, &[0], &[], &[] as &[f64]).unwrap();
    assert!(empty_csr.is_empty());
    let non_empty_csr = CsrStorage::new(1, 2, &[0, 1], &[1], &[3.5_f64]).unwrap();
    assert!(!non_empty_csr.is_empty());

    // #12: compensated_dot recovers catastrophic cancellation
    assert_eq!(
        blas::compensated_dot(&[1e20, 1.0, -1e20], &[1.0, 1.0, 1.0]).unwrap(),
        1.0
    );

    // #13: blocked lower TRMM (L * Z, Z * L^T, L1 * L2)
    let l = MatRef::from_row_major_slice(&[2.0, f64::NAN, 3.0, 4.0], 2, 2).unwrap();
    let z = MatRef::from_row_major_slice(&[1.0, 2.0, 3.0, 4.0], 2, 2).unwrap();
    let mut ws =
        Workspace::with_capacity_bytes(blas::trmm_workspace_bytes(2, 2, Par::Seq).unwrap())
            .unwrap();
    let mut out = Mat::zeros(2, 2);
    blas::trmm_lower_left_into(out.as_mut(), l, z, Par::Seq, &mut ws).unwrap();
    assert_eq!(
        (out[(0, 0)], out[(0, 1)], out[(1, 0)], out[(1, 1)]),
        (2.0, 4.0, 15.0, 22.0)
    );
    let mut z_ip = Mat::from_row_major_slice(&[1.0, 2.0, 3.0, 4.0], 2, 2).unwrap();
    blas::trmm_lower_left_in_place(l, z_ip.as_mut(), Par::Seq, &mut ws).unwrap();
    assert_eq!(z_ip, out);

    let mut rt = Mat::zeros(2, 2);
    blas::trmm_lower_t_right_into(rt.as_mut(), out.as_ref(), l, Par::Seq, &mut ws).unwrap();
    let mut rt_ip = out.clone();
    blas::trmm_lower_t_right_in_place(l, rt_ip.as_mut(), Par::Seq, &mut ws).unwrap();
    assert_eq!(rt_ip, rt);
    assert_eq!(
        (rt[(0, 0)], rt[(0, 1)], rt[(1, 0)], rt[(1, 1)]),
        (4.0, 22.0, 30.0, 133.0)
    );

    let mut ll = Mat::zeros(2, 2);
    blas::trmm_lower_lower_into(ll.as_mut(), l, l, Par::Seq, &mut ws).unwrap();
    assert_eq!(
        (ll[(0, 0)], ll[(0, 1)], ll[(1, 0)], ll[(1, 1)]),
        (4.0, 0.0, 18.0, 16.0)
    );
    let mut ll_ip = Mat::from_row_major_slice(&[2.0, f64::NAN, 3.0, 4.0], 2, 2).unwrap();
    blas::trmm_lower_lower_in_place(l, ll_ip.as_mut(), Par::Seq, &mut ws).unwrap();
    assert_eq!(ll_ip, ll);

    // #14b: LowRankPlusDiag root & blas re-export
    let b = MatRef::from_row_major_slice(&[1.0, 2.0, 3.0, 4.0], 2, 2).unwrap();
    let op_scalar = LowRankPlusDiag::with_scalar_diag(2.0, b, 0.5).unwrap();
    let op_vec = LowRankPlusDiag::with_diag(2.0, b, &[0.5, 1.5]).unwrap();
    let v = [1.0, -1.0];
    let mv_s = op_scalar.matvec(&v).unwrap();
    let mut mv_v = [0.0; 2];
    let mut lr_ws = Workspace::with_capacity_bytes(op_vec.workspace_bytes()).unwrap();
    op_vec.matvec_into(&v, &mut mv_v, &mut lr_ws).unwrap();
    assert_eq!(mv_s.as_slice(), &[-7.5, -12.5]);
    assert_eq!(mv_v, [-7.5, -13.5]);
    assert_eq!(op_scalar.quad_form(&v).unwrap(), 5.0);
    assert_eq!(
        op_vec.quad_form_with_workspace(&v, &mut lr_ws).unwrap(),
        6.0
    );
}

#[cfg(feature = "dense")]
#[test]
fn facade_v013_dense_solvers_and_root_reexports() {
    use linearspan::{
        Col, ColPivQr, ColPivQrBuffer, ColRef, EquilibratedCholesky, GivensQrState, Mat, Par,
        SymEig, SymEigBuffer, ThinSvd, ThinSvdBuffer, UnpivotedQr, UnpivotedQrBuffer,
        WeightedMgsBasis, Workspace, cholesky_packed_lower_in_place, givens_qr_merge_in_place,
        givens_qr_update_row_in_place, khatri_rao, khatri_rao_into, kronecker, kronecker_into,
        orthonormal_basis, packed_lower_len, scale_upper_col_pow2_in_place,
        solve_discrete_lyapunov, solve_discrete_lyapunov_into, solve_discrete_sylvester,
        trsv_packed_lower_in_place, trsv_packed_lower_t_in_place, weighted_mgs_project,
        woodbury_update,
    };

    // #8: UnpivotedQr + UnpivotedQrBuffer::new
    let a = MatRef::from_row_major_slice(&[1.0, 0.0, 0.0, 1.0, 1.0, 1.0], 3, 2).unwrap();
    let mut uqr_buf = UnpivotedQrBuffer::new();
    let mut ws = Workspace::new();
    let uqr = UnpivotedQr::factor_into(a, Par::Seq, &mut uqr_buf, &mut ws).unwrap();
    assert_eq!(uqr.r_diag_abs().len(), 2);
    let q_null = uqr.q_cols(2..3).unwrap();
    assert!((q_null[(0, 0)] + q_null[(2, 0)]).abs() < 1e-14);
    assert!((q_null[(1, 0)] + q_null[(2, 0)]).abs() < 1e-14);
    let mut q_slice = Mat::zeros(3, 1);
    let mut q_ws = Workspace::with_capacity_bytes(uqr.q_cols_workspace_bytes(1).unwrap()).unwrap();
    uqr.q_cols_into(2..3, q_slice.as_mut(), &mut q_ws).unwrap();
    assert_eq!(q_slice, q_null);
    let mut rhs_q = Mat::from_row_major_slice(&[1.0, 2.0, 3.0], 3, 1).unwrap();
    uqr.apply_q_left_in_place(rhs_q.as_mut(), &mut q_ws)
        .unwrap();
    uqr.apply_q_transpose_left_in_place(rhs_q.as_mut(), &mut q_ws)
        .unwrap();
    for (i, want) in [1.0, 2.0, 3.0].into_iter().enumerate() {
        assert!((rhs_q[(i, 0)] - want).abs() < 1e-13);
    }

    // #9: caller-owned triangular Givens update/merge/pow2 scaling + GivensQrState accessors
    let mut r1 = Mat::zeros(2, 2);
    let mut r2 = Mat::zeros(2, 2);
    let mut scratch = [0.0; 2];
    givens_qr_update_row_in_place(r1.as_mut(), &[3.0, 1.0], &mut scratch).unwrap();
    givens_qr_update_row_in_place(r2.as_mut(), &[4.0, 2.0], &mut scratch).unwrap();
    scale_upper_col_pow2_in_place(r2.as_mut(), 1, 1).unwrap();
    givens_qr_merge_in_place(r1.as_mut(), r2.as_ref(), &mut scratch).unwrap();
    assert!((r1[(0, 0)].abs() - 5.0).abs() < 1e-13);
    let mut gs = GivensQrState::new(2).unwrap();
    gs.push_row(&[1.0, 0.0], 2.0).unwrap();
    gs.push_row(&[0.0, 1.0], 3.0).unwrap();
    assert_eq!(gs.augmented_factor().shape(), (3, 3));
    assert_eq!(gs.rhs_projection().shape(), (2, 1));

    // #10: row-packed lower Cholesky and packed triangular solves
    assert_eq!(packed_lower_len(2).unwrap(), 3);
    let mut packed = [4.0, 2.0, 5.0];
    cholesky_packed_lower_in_place(2, &mut packed).unwrap();
    assert_eq!(packed, [2.0, 1.0, 2.0]);
    let mut rhs_p = [2.0, 5.0];
    trsv_packed_lower_in_place(2, &packed, &mut rhs_p).unwrap();
    assert_eq!(rhs_p, [1.0, 2.0]);
    trsv_packed_lower_t_in_place(2, &packed, &mut rhs_p).unwrap();
    assert_eq!(rhs_p, [0.0, 1.0]);

    // #11: EquilibratedCholesky single-triangle solves
    let spd = MatRef::from_row_major_slice(&[4.0, 2.0, 2.0, 5.0], 2, 2).unwrap();
    let eq_chol = EquilibratedCholesky::factor(spd).unwrap();
    let b_col = ColRef::from_slice(&[2.0, 5.0]);
    let y_col = eq_chol.solve_lower(b_col).unwrap();
    let x_col = eq_chol.solve_upper_t(y_col.as_ref()).unwrap();
    assert!((x_col[0] - 0.0).abs() < 1e-14);
    assert!((x_col[1] - 1.0).abs() < 1e-14);
    let mut tmp = Col::zeros(2);
    eq_chol.solve_lower_into(b_col, tmp.as_mut()).unwrap();
    let mut out_col = Col::zeros(2);
    eq_chol
        .solve_upper_t_into(tmp.as_ref(), out_col.as_mut())
        .unwrap();
    assert!((out_col[1] - 1.0).abs() < 1e-14);
    let b_mat = MatRef::from_row_major_slice(&[2.0, 4.0, 5.0, 10.0], 2, 2).unwrap();
    let y_mat = eq_chol.solve_lower_mat(b_mat).unwrap();
    let x_mat = eq_chol.solve_upper_t_mat(y_mat.as_ref()).unwrap();
    let mut y_mat_out = Mat::zeros(2, 2);
    let mut x_mat_out = Mat::zeros(2, 2);
    eq_chol
        .solve_lower_mat_into(b_mat, y_mat_out.as_mut(), Par::Seq, &mut ws)
        .unwrap();
    eq_chol
        .solve_upper_t_mat_into(y_mat_out.as_ref(), x_mat_out.as_mut(), Par::Seq, &mut ws)
        .unwrap();
    assert_eq!(x_mat, x_mat_out);

    // #14a: SymEig::condition_number + SymEigBuffer::new
    let indef = MatRef::from_row_major_slice(&[-2.0, 0.0, 0.0, 3.0], 2, 2).unwrap();
    let mut eig_buf = SymEigBuffer::new();
    let eig = SymEig::factor_into(indef, Par::Seq, &mut eig_buf, &mut ws).unwrap();
    assert!((eig.condition_number() - 1.5).abs() < 1e-14);
    let singular = MatRef::from_row_major_slice(&[0.0, 0.0, 0.0, 5.0], 2, 2).unwrap();
    assert!(
        SymEig::factor(singular)
            .unwrap()
            .condition_number()
            .is_infinite()
    );

    // #14d: WeightedMgsBasis::build_full_rank + root weighted_mgs_project / orthonormal_basis
    let mgs = WeightedMgsBasis::build_full_rank(a, Some(&[1.0, 2.0, 1.0]), 1e-9).unwrap();
    assert_eq!(mgs.rank(), 2);
    let dup = MatRef::from_row_major_slice(&[1.0, 1.0, 2.0, 2.0], 2, 2).unwrap();
    assert!(matches!(
        WeightedMgsBasis::build_full_rank(dup, None, 1e-9),
        Err(Error::SingularMatrix { .. })
    ));
    assert_eq!(orthonormal_basis(a, 1e-12).unwrap().ncols(), 2);
    assert_eq!(
        weighted_mgs_project(a, None, &[1.0, 1.0, 2.0], 1e-9)
            .unwrap()
            .len(),
        3
    );

    // Wave A/B ergonomic additions & root matrix_eq re-exports
    let mut qr_buf = ColPivQrBuffer::new();
    let qr_eq = ColPivQr::factor_equilibrated_with_par(a, Par::Seq).unwrap();
    assert_eq!(qr_eq.rank(), 2);
    let _ = ColPivQr::factor_into(a, None, Par::Seq, &mut qr_buf, &mut ws).unwrap();
    let mut svd_buf = ThinSvdBuffer::new();
    let _ = ThinSvd::factor_thin_into(a, Par::Seq, &mut svd_buf, &mut ws).unwrap();

    let m2 = MatRef::from_row_major_slice(&[0.5, 0.0, 0.0, 0.5], 2, 2).unwrap();
    let eye2 = Mat::identity(2, 2);
    let k = kronecker(m2, eye2.as_ref()).unwrap();
    let mut k_into = Mat::zeros(4, 4);
    kronecker_into(m2, eye2.as_ref(), k_into.as_mut()).unwrap();
    assert_eq!(k, k_into);
    let kr = khatri_rao(m2, eye2.as_ref()).unwrap();
    let mut kr_into = Mat::zeros(4, 2);
    khatri_rao_into(m2, eye2.as_ref(), kr_into.as_mut()).unwrap();
    assert_eq!(kr, kr_into);
    let lyap = solve_discrete_lyapunov(m2, eye2.as_ref()).unwrap();
    let mut lyap_into = Mat::zeros(2, 2);
    solve_discrete_lyapunov_into(m2, eye2.as_ref(), lyap_into.as_mut(), Par::Seq, &mut ws).unwrap();
    assert!((lyap[(0, 0)] - 4.0 / 3.0).abs() < 1e-13);
    assert_eq!(lyap, lyap_into);
    let sylv = solve_discrete_sylvester(m2, m2, eye2.as_ref()).unwrap();
    assert!((sylv[(0, 0)] - 4.0 / 3.0).abs() < 1e-13);
    let u = MatRef::from_row_major_slice(&[1.0, 0.0], 2, 1).unwrap();
    let v = MatRef::from_row_major_slice(&[1.0, 0.0], 1, 2).unwrap();
    let c_inv = MatRef::from_row_major_slice(&[1.0], 1, 1).unwrap();
    let wb = woodbury_update(eye2.as_ref(), u, c_inv, v).unwrap();
    assert!((wb[(0, 0)] - 0.5).abs() < 1e-14);
}

#[cfg(feature = "sparse")]
#[test]
fn facade_v013_sparse_block_2x2_and_root_spmv_reexports() {
    use linearspan::{
        CscMat, CsrMat, amd_order_csc, spmm_csr_into, spmm_csr_view_into, spmv_csc, spmv_csc_into,
        spmv_csr, spmv_csr_into, spmv_t_csc_into, spmv_t_csr_into, strict_lnz_for_order,
    };

    // #14c: CscMat::from_symmetric_block_2x2_upper (both None and Some)
    let a_up = CscMat::from_triplets(2, 2, &[(0, 0, 2.0), (0, 1, -0.5), (1, 1, 3.0)]).unwrap();
    let b = CscMat::from_triplets(2, 2, &[(0, 0, 1.0), (1, 0, 2.0), (1, 1, -1.0)]).unwrap();
    let c_up = CscMat::from_triplets(2, 2, &[(0, 0, -0.5), (0, 1, 0.25), (1, 1, -1.0)]).unwrap();
    let saddle = CscMat::from_symmetric_block_2x2_upper(a_up.as_view(), b.as_view(), None).unwrap();
    let coupled =
        CscMat::from_symmetric_block_2x2_upper(a_up.as_view(), b.as_view(), Some(c_up.as_view()))
            .unwrap();
    let ord_s = amd_order_csc(saddle.as_view()).unwrap();
    let ord_c = amd_order_csc(coupled.as_view()).unwrap();
    assert_eq!(
        strict_lnz_for_order(4, saddle.col_ptr(), saddle.row_idx(), ord_s.perm()).unwrap() + 4,
        ord_s.estimated_lnz()
    );
    assert_eq!(
        strict_lnz_for_order(4, coupled.col_ptr(), coupled.row_idx(), ord_c.perm()).unwrap() + 4,
        ord_c.estimated_lnz()
    );

    // Wave B root spmv_* / spmm_* re-exports
    let y_csc = spmv_csc(b.as_view(), &[1.0, 2.0]).unwrap();
    assert_eq!(y_csc, vec![1.0, 0.0]);
    let mut y_buf = [0.0; 2];
    spmv_csc_into(b.as_view(), &[1.0, 2.0], &mut y_buf).unwrap();
    assert_eq!(y_buf, [1.0, 0.0]);
    let mut yt_buf = [0.0; 2];
    spmv_t_csc_into(b.as_view(), &[1.0, 2.0], &mut yt_buf).unwrap();
    assert_eq!(yt_buf, [5.0, -2.0]);

    let csr = CsrMat::new(2, 2, vec![0, 1, 3], vec![0, 0, 1], vec![1.0, 2.0, -1.0]).unwrap();
    assert_eq!(
        spmv_csr(csr.as_view(), &[1.0, 2.0]).unwrap(),
        vec![1.0, 0.0]
    );
    spmv_csr_into(csr.as_view(), &[1.0, 2.0], &mut y_buf).unwrap();
    assert_eq!(y_buf, [1.0, 0.0]);
    spmv_t_csr_into(csr.as_view(), &[1.0, 2.0], &mut yt_buf).unwrap();
    assert_eq!(yt_buf, [5.0, -2.0]);
    let mut mm_out = [0.0; 4];
    spmm_csr_into(csr.as_view(), &[1.0, 0.0, 0.0, 1.0], 2, &mut mm_out).unwrap();
    assert_eq!(mm_out, [1.0, 0.0, 2.0, -1.0]);
    let eye = MatRef::from_row_major_slice(&[1.0, 0.0, 0.0, 1.0], 2, 2).unwrap();
    let mut mm_view = [0.0; 4];
    spmm_csr_view_into(
        csr.as_view(),
        eye,
        MatMut::from_row_major_slice_mut(&mut mm_view, 2, 2).unwrap(),
    )
    .unwrap();
    assert_eq!(mm_view, mm_out);
}

#[test]
fn facade_v013_batch2_core_and_blas_surfaces() {
    use linearspan::{
        AlignedVec, ColIter, L2NormAccumulator, Mat, RowIter, inf_norm, l1_norm, l2_diff_norm,
        linf_diff_norm, mat_max_abs, max_asymmetry, validate_finite_slice_f32,
        validate_finite_slice_f32_named, weighted_l2_norm,
    };

    // #16a: AlignedVec::{try_resize_with, try_shrink_to_fit}
    let mut av = AlignedVec::<u32, 64>::try_with_capacity(16).unwrap();
    let mut next_id = 10_u32;
    av.try_resize_with(4, || {
        let cur = next_id;
        next_id += 1;
        cur
    })
    .unwrap();
    assert_eq!(av.as_slice(), &[10, 11, 12, 13]);
    av.try_shrink_to_fit().unwrap();
    assert_eq!(av.capacity(), 4);

    // #16b: const MatRef slice accessors, rows_iter/cols_iter, CsrStorage helpers
    let buf = [1.0_f64, 2.0, 3.0, 4.0, 5.0, 6.0];
    let mat = MatRef::from_row_major_slice(&buf, 2, 3).unwrap();
    let mut rows: RowIter<'_, f64> = mat.rows_iter();
    let cols: ColIter<'_, f64> = mat.cols_iter();
    assert_eq!(rows.len(), 2);
    assert_eq!(cols.len(), 3);
    assert_eq!(rows.next_back().unwrap()[(0, 2)], 6.0);

    let csr = CsrStorage::new(2, 3, &[5, 6, 8], &[1, 0, 2], &[2.0_f32, -1.0, 4.0]).unwrap();
    assert_eq!(csr.base_offset(), 5);
    assert_eq!(csr.row_range(1), Some(1..3));
    assert_eq!(csr.get(1, 2), Some(4.0_f32));
    assert_eq!(csr.get(0, 0), None);
    let mut dense_out = [99.0_f64; 6];
    csr.to_dense_row_major_f64_into(&mut dense_out).unwrap();
    assert_eq!(dense_out, [0.0, 2.0, 0.0, -1.0, 0.0, 4.0]);

    // #16c: validate_finite_slice_f32[_named]
    validate_finite_slice_f32(&[1.0_f32, -0.0, f32::MIN_POSITIVE]).unwrap();
    assert!(matches!(
        validate_finite_slice_f32_named("scores", &[1.0_f32, f32::NAN]),
        Err(Error::NonFiniteInput { name, index: 1 }) if name == "scores"
    ));

    // #19 / #17.3: L2NormAccumulator and vector/matrix norms
    let mut acc_a = L2NormAccumulator::new();
    acc_a.add(3e200);
    let mut acc_b = L2NormAccumulator::new();
    acc_b.add_slice(&[4e200]);
    acc_a.merge(acc_b);
    assert!((acc_a.finish() / 5e200 - 1.0).abs() <= 2.0 * f64::EPSILON);
    assert_eq!(inf_norm(&[-3.0, 2.0, 1.0]), 3.0);
    assert_eq!(l1_norm(&[-3.0, 2.0, 1.0]), 6.0);
    assert_eq!(l2_diff_norm(&[1.0, 2.0], &[4.0, 6.0]).unwrap(), 5.0);
    assert_eq!(linf_diff_norm(&[1.0, 2.0], &[4.0, 6.0]).unwrap(), 4.0);
    assert_eq!(weighted_l2_norm(&[3.0, 4.0], &[1.0, 1.0]).unwrap(), 5.0);
    let sq = MatRef::from_row_major_slice(&[1.0, 3.0, -1.0, 2.0], 2, 2).unwrap();
    assert_eq!(mat_max_abs(sq).unwrap(), 3.0);
    assert_eq!(max_asymmetry(sq).unwrap(), 4.0);

    // #17 & #20: checked BLAS-1, tile row->col transpose, mat_ops, and BLAS-2 syr/syr2/trmv/comp_gemv
    let mut v = [1.0, 2.0, 3.0];
    let mut out = [0.0; 3];
    blas::vec_add_in_place(&mut v, &[4.0, 5.0, 6.0]).unwrap();
    assert_eq!(v, [5.0, 7.0, 9.0]);
    blas::vec_sub_in_place(&mut v, &[1.0, 1.0, 1.0]).unwrap();
    assert_eq!(v, [4.0, 6.0, 8.0]);
    blas::vec_add_into(&mut out, &[1.0, 2.0, 3.0], &[3.0, 2.0, 1.0]).unwrap();
    assert_eq!(out, [4.0, 4.0, 4.0]);
    blas::vec_sub_into(&mut out, &[5.0, 4.0, 3.0], &[1.0, 2.0, 3.0]).unwrap();
    assert_eq!(out, [4.0, 2.0, 0.0]);
    blas::scale_into(&mut out, 2.0, &[1.0, -2.0, 3.0]).unwrap();
    assert_eq!(out, [2.0, -4.0, 6.0]);
    blas::hadamard_mul_into(&mut out, &[2.0, 3.0, 4.0], &[5.0, -1.0, 0.5]).unwrap();
    assert_eq!(out, [10.0, -3.0, 2.0]);
    assert_eq!(blas::argmax_abs(&[1.0, -5.0, 5.0]).unwrap(), Some(1));
    blas::xpby(&[1.0, 2.0, 3.0], 2.0, &mut out).unwrap();
    assert_eq!(out, [21.0, -4.0, 7.0]);
    assert_eq!(
        blas::weighted_dot(&[1e20, 1.0, -1e20], &[1.0, 1.0, 1.0], &[1.0, 1.0, 1.0]).unwrap(),
        1.0
    );

    let src_rm = Mat::from_row_major_slice(&[1.0_f32, 2.0, 3.0, 4.0], 2, 2).unwrap();
    let mut dst_cm_f32 = Mat::<f32>::zeros(2, 2);
    let mut dst_cm_f64 = Mat::<f64>::zeros(2, 2);
    blas::transpose_tile_row_to_col(src_rm.as_ref(), dst_cm_f32.as_mut()).unwrap();
    blas::transpose_tile_row_to_col_widening(src_rm.as_ref(), dst_cm_f64.as_mut()).unwrap();
    assert_eq!(dst_cm_f32[(0, 1)], 2.0_f32);
    assert_eq!(dst_cm_f64[(1, 0)], 3.0_f64);

    let a2 = Mat::from_row_major_slice(&[1.0, 2.0, 3.0, 4.0], 2, 2).unwrap();
    let b2 = Mat::from_row_major_slice(&[5.0, 6.0, 7.0, 8.0], 2, 2).unwrap();
    let mut c2 = Mat::zeros(2, 2);
    blas::mat_add_into(c2.as_mut(), a2.as_ref(), b2.as_ref()).unwrap();
    assert_eq!(c2, blas::mat_add(a2.as_ref(), b2.as_ref()).unwrap());
    blas::mat_sub_into(c2.as_mut(), b2.as_ref(), a2.as_ref()).unwrap();
    assert_eq!(c2, blas::mat_sub(b2.as_ref(), a2.as_ref()).unwrap());
    blas::mat_axpy_in_place(2.0, a2.as_ref(), c2.as_mut()).unwrap();
    blas::mat_scal_in_place(0.5, c2.as_mut()).unwrap();
    assert_eq!(c2[(0, 0)], 3.0);
    c2[(0, 1)] = f64::NAN;
    blas::mirror_lower_to_upper_in_place(c2.as_mut()).unwrap();
    assert_eq!(c2[(0, 1)].to_bits(), c2[(1, 0)].to_bits());
    c2[(1, 0)] = f64::NAN;
    blas::mirror_upper_to_lower_in_place(c2.as_mut()).unwrap();
    assert_eq!(c2[(1, 0)].to_bits(), c2[(0, 1)].to_bits());
    assert_eq!(
        blas::frobenius_inner(a2.as_ref(), b2.as_ref()).unwrap(),
        70.0
    );

    let mut sym = Mat::identity(2, 2);
    blas::syr_into(1.0, sym.as_mut(), 2.0, &[1.0, 3.0]).unwrap();
    assert_eq!(sym[(0, 1)].to_bits(), sym[(1, 0)].to_bits());
    blas::syr2_into(1.0, sym.as_mut(), -1.0, &[1.0, 0.0], &[0.0, 2.0]).unwrap();
    assert_eq!(sym[(0, 1)].to_bits(), sym[(1, 0)].to_bits());
    let l_mat = MatRef::from_row_major_slice(&[2.0, f64::NAN, 3.0, 4.0], 2, 2).unwrap();
    let mut tx = [1.0, 2.0];
    blas::trmv_lower_in_place(l_mat, &mut tx).unwrap();
    assert_eq!(tx, [2.0, 11.0]);
    let mut tx_t = [1.0, 2.0];
    blas::trmv_lower_t_in_place(l_mat, &mut tx_t).unwrap();
    assert_eq!(tx_t, [8.0, 8.0]);
    let mut cy = [0.0];
    let ca = MatRef::from_row_major_slice(&[1e20, 1.0, -1e20], 1, 3).unwrap();
    blas::compensated_gemv_into(0.0, &mut cy, 1.0, ca, &[1.0, 1.0, 1.0]).unwrap();
    assert_eq!(cy, [1.0]);
    let mut cyt = [0.0; 3];
    blas::compensated_gemv_t_into(0.0, &mut cyt, 1.0, ca, &[1.0]).unwrap();
    assert_eq!(cyt, [1e20, 1.0, -1e20]);
}

#[cfg(feature = "dense")]
#[test]
fn facade_v013_batch2_dense_psd_refine_quad_and_toeplitz() {
    use linearspan::{
        Cholesky, Col, ColRef, EquilibratedCholesky, SymEig, Workspace, durbin_toeplitz_into,
        durbin_toeplitz_workspace_bytes, solve_symmetric_toeplitz, solve_symmetric_toeplitz_into,
        symmetric_toeplitz_workspace_bytes,
    };

    // #18a: relative-floor PSD projection
    let a = MatRef::from_row_major_slice(&[10.0, 0.0, 0.0, -1.0], 2, 2).unwrap();
    let proj = SymEig::nearest_psd_with_rel_floor(a, 1e-6, 0.1).unwrap();
    assert!((proj[(1, 1)] - 1.0).abs() < 1e-13);
    assert_eq!(proj[(0, 1)].to_bits(), proj[(1, 0)].to_bits());
    let mut proj_ip = a.to_owned_mat();
    let mut ws = Workspace::new();
    SymEig::nearest_psd_with_rel_floor_in_place(proj_ip.as_mut(), 1e-6, 0.1, &mut ws).unwrap();
    assert_eq!(proj_ip, proj);

    // #21a & #21c: Cholesky / EquilibratedCholesky iterative refinement & row_quad_form_inv_into
    let spd = MatRef::from_row_major_slice(&[4.0, 2.0, 2.0, 3.0], 2, 2).unwrap();
    let chol = Cholesky::factor(spd).unwrap();
    let eq_chol = EquilibratedCholesky::factor(spd).unwrap();
    let b = ColRef::from_slice(&[6.0, 5.0]);
    let mut x = Col::zeros(2);
    let mut ref_ws =
        Workspace::with_capacity_bytes(chol.solve_refined_workspace_bytes().unwrap()).unwrap();
    chol.solve_refined_into(spd, b, x.as_mut(), &mut ref_ws)
        .unwrap();
    assert!((x[0] - 1.0).abs() < 1e-14 && (x[1] - 1.0).abs() < 1e-14);
    eq_chol
        .solve_refined_into(spd, b, x.as_mut(), &mut ref_ws)
        .unwrap();
    assert!((x[0] - 1.0).abs() < 1e-14 && (x[1] - 1.0).abs() < 1e-14);

    let rows = MatRef::from_row_major_slice(&[1.0, 0.0, 0.0, 1.0], 2, 2).unwrap();
    let mut qf = [0.0; 2];
    let mut qf_ws =
        Workspace::with_capacity_bytes(chol.row_quad_form_inv_workspace_bytes().unwrap()).unwrap();
    chol.row_quad_form_inv_into(rows, &mut qf, &mut qf_ws)
        .unwrap();
    assert!((qf[0] - 0.375).abs() < 1e-14 && (qf[1] - 0.5).abs() < 1e-14);

    // #22: SPD symmetric Toeplitz & Levinson-Durbin
    let sol = solve_symmetric_toeplitz(&[1.0, 0.5, 0.25], &[0.5, 0.25, 0.125]).unwrap();
    assert!((sol[0] - 0.5).abs() < 1e-14 && sol[1].abs() < 1e-14 && sol[2].abs() < 1e-14);
    let mut sol_into = [0.0; 3];
    let mut toep_ws =
        Workspace::with_capacity_bytes(symmetric_toeplitz_workspace_bytes(3).unwrap()).unwrap();
    solve_symmetric_toeplitz_into(
        &[1.0, 0.5, 0.25],
        &[0.5, 0.25, 0.125],
        &mut sol_into,
        &mut toep_ws,
    )
    .unwrap();
    assert_eq!(sol.as_slice(), &sol_into);

    let mut refl = [0.0; 3];
    let mut durb_ws =
        Workspace::with_capacity_bytes(durbin_toeplitz_workspace_bytes(3).unwrap()).unwrap();
    let err = durbin_toeplitz_into(
        &[1.0, 0.5, 0.25, 0.125],
        &mut sol_into,
        Some(&mut refl),
        &mut durb_ws,
    )
    .unwrap();
    assert!((sol_into[0] - 0.5).abs() < 1e-14);
    assert!((refl[0] - 0.5).abs() < 1e-14 && refl[1].abs() < 1e-14 && refl[2].abs() < 1e-14);
    assert!((err - 0.75).abs() < 1e-14);
}

#[cfg(feature = "sparse")]
#[test]
fn facade_v013_batch2_sparse_into_parts_amd_dense_factor_and_matrix_free_pcg() {
    use linearspan::{
        CscMat, Workspace, amd_order_csc_with_dense_factor, amd_order_with_dense_factor,
        pcg_op_workspace_bytes, solve_spd_cg_op_into, solve_spd_cg_op_unpreconditioned_into,
        spmv_csc_into,
    };

    // #18b: CscMat::into_parts
    let a = CscMat::from_triplets(
        2,
        2,
        &[(0, 0, 4.0), (1, 0, -1.0), (0, 1, -1.0), (1, 1, 3.0)],
    )
    .unwrap();
    let (nr, nc, cp, ri, vals) = a.clone().into_parts();
    assert_eq!(CscMat::new(nr, nc, cp, ri, vals).unwrap(), a);

    // #18c: configurable AMD dense-row factor
    let ord_raw = amd_order_with_dense_factor(2, a.col_ptr(), a.row_idx(), f64::INFINITY).unwrap();
    let ord_csc = amd_order_csc_with_dense_factor(a.as_view(), f64::INFINITY).unwrap();
    assert_eq!(ord_raw, ord_csc);

    // #23: matrix-free SPD PCG (preconditioned & unpreconditioned)
    let mut ws = Workspace::with_capacity_bytes(pcg_op_workspace_bytes(2).unwrap()).unwrap();
    let mut x = [0.0; 2];
    let iters = solve_spd_cg_op_into(
        2,
        |v, out| spmv_csc_into(a.as_view(), v, out),
        |r, z| {
            z[0] = r[0] / 4.0;
            z[1] = r[1] / 3.0;
            Ok(())
        },
        &[2.0, 5.0],
        &mut x,
        1e-12,
        10,
        &mut ws,
    )
    .unwrap();
    assert!(iters <= 2);
    assert!((x[0] - 1.0).abs() < 1e-12 && (x[1] - 2.0).abs() < 1e-12);

    let mut x_unp = [0.0; 2];
    solve_spd_cg_op_unpreconditioned_into(
        2,
        |v, out| spmv_csc_into(a.as_view(), v, out),
        &[2.0, 5.0],
        &mut x_unp,
        1e-12,
        10,
        &mut ws,
    )
    .unwrap();
    assert!((x_unp[0] - 1.0).abs() < 1e-12 && (x_unp[1] - 2.0).abs() < 1e-12);
}

#[cfg(feature = "dense")]
#[test]
fn facade_wave2_tsqr_triangular_merge_and_colpiv_wy_actions() {
    use linearspan::{
        ColPivQr, Mat, Par, UnpivotedQr, Workspace, merge_triangular_qr, merge_triangular_qr_into,
        triangular_qr_merge_workspace_bytes, triangular_qr_panel_workspace_bytes,
        update_triangular_qr_panel_in_place,
    };

    let a1 = Mat::from_row_major_slice(&[3.0, 1.0, 0.0, 2.0, 4.0, 3.0], 3, 2).unwrap();
    let a2 = Mat::from_row_major_slice(&[0.0, 4.0, 0.0, 0.0, -1.0, 2.0], 3, 2).unwrap();
    let r1 = UnpivotedQr::factor(a1.as_ref())
        .unwrap()
        .r_factor()
        .to_owned_mat();
    let r2 = UnpivotedQr::factor(a2.as_ref())
        .unwrap()
        .r_factor()
        .to_owned_mat();

    let r_merged = merge_triangular_qr(r1.as_ref(), r2.as_ref()).unwrap();
    let mut r_into = Mat::zeros(2, 2);
    let mut ws =
        Workspace::with_capacity_bytes(triangular_qr_merge_workspace_bytes(2).unwrap()).unwrap();
    merge_triangular_qr_into(r1.as_ref(), r2.as_ref(), r_into.as_mut(), &mut ws).unwrap();
    assert_eq!(r_merged, r_into);

    let mut r_upd = r1.clone();
    let mut ws_p =
        Workspace::with_capacity_bytes(triangular_qr_panel_workspace_bytes(3, 2).unwrap()).unwrap();
    update_triangular_qr_panel_in_place(r_upd.as_mut(), a2.as_ref(), &mut ws_p).unwrap();
    let g_merge = blas::gemm(r_merged.as_ref().transpose(), r_merged.as_ref(), Par::Seq).unwrap();
    let g_upd = blas::gemm(r_upd.as_ref().transpose(), r_upd.as_ref(), Par::Seq).unwrap();
    for j in 0..2 {
        for i in 0..2 {
            assert!((g_merge[(i, j)] - g_upd[(i, j)]).abs() <= 1e-12);
        }
    }

    let cp = ColPivQr::factor(a1.as_ref()).unwrap();
    let q_full = cp.q_cols(0..3).unwrap();
    let mut q_in = Mat::zeros(3, 3);
    let mut q_ws = Workspace::with_capacity_bytes(cp.q_cols_workspace_bytes(3).unwrap()).unwrap();
    cp.q_cols_into(0..3, q_in.as_mut(), &mut q_ws).unwrap();
    assert_eq!(q_full, q_in);

    let q_a = cp.apply_q_left(a1.as_ref()).unwrap();
    let mut q_a_in = Mat::zeros(3, 2);
    cp.apply_q_left_into(a1.as_ref(), q_a_in.as_mut(), &mut q_ws)
        .unwrap();
    assert_eq!(q_a, q_a_in);
    let roundtrip = cp.apply_q_transpose_left(q_a.as_ref()).unwrap();
    let mut roundtrip_in = Mat::zeros(3, 2);
    cp.apply_q_transpose_left_into(q_a_in.as_ref(), roundtrip_in.as_mut(), &mut q_ws)
        .unwrap();
    for j in 0..2 {
        for i in 0..3 {
            assert!((roundtrip[(i, j)] - a1[(i, j)]).abs() <= 1e-13);
            assert!((roundtrip_in[(i, j)] - a1[(i, j)]).abs() <= 1e-13);
        }
    }
}

#[test]
fn facade_wave3a_gemmt_and_compensated_symv_lower() {
    use linearspan::{Mat, Par, Workspace};

    let sentinel = f64::from_bits(f64::NAN.to_bits() | 0x4242);
    let a = Mat::from_row_major_slice(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], 3, 2).unwrap();
    let b = Mat::from_row_major_slice(&[2.0, -1.0, 3.0, 0.5, 4.0, -2.0], 2, 3).unwrap();
    let full = blas::gemm(a.as_ref(), b.as_ref(), Par::Seq).unwrap();

    let bytes = blas::gemmt_workspace_bytes(3, 2, Par::Seq).unwrap();
    let mut ws = Workspace::with_capacity_bytes(bytes).unwrap();
    let mut c_lo = Mat::from_fn(3, 3, |_, _| sentinel);
    let mut c_up = Mat::from_fn_row_major(3, 3, |_, _| sentinel);

    blas::gemmt_lower_into(
        0.0,
        c_lo.as_mut(),
        1.0,
        a.as_ref(),
        b.as_ref(),
        Par::Seq,
        &mut ws,
    )
    .unwrap();
    blas::gemmt_upper_into_with_frame(
        0.0,
        c_up.as_mut(),
        1.0,
        a.as_ref(),
        b.as_ref(),
        Par::Seq,
        ws.scope(),
    )
    .unwrap();

    for j in 0..3 {
        for i in 0..3 {
            if i >= j {
                assert!((c_lo[(i, j)] - full[(i, j)]).abs() <= 1e-13);
            } else {
                assert_eq!(c_lo[(i, j)].to_bits(), sentinel.to_bits());
            }
            if i <= j {
                assert!((c_up[(i, j)] - full[(i, j)]).abs() <= 1e-13);
            } else {
                assert_eq!(c_up[(i, j)].to_bits(), sentinel.to_bits());
            }
        }
    }

    blas::gemmt_lower_into_with_frame(
        1.0,
        c_lo.as_mut(),
        -1.0,
        a.as_ref(),
        b.as_ref(),
        Par::Seq,
        ws.scope(),
    )
    .unwrap();
    blas::gemmt_upper_into(
        1.0,
        c_up.as_mut(),
        -1.0,
        a.as_ref(),
        b.as_ref(),
        Par::Seq,
        &mut ws,
    )
    .unwrap();
    for j in 0..3 {
        for i in j..3 {
            assert!(c_lo[(i, j)].abs() <= 1e-13);
        }
        for i in 0..=j {
            assert!(c_up[(i, j)].abs() <= 1e-13);
        }
    }

    let sym_data = [
        1e20, sentinel, sentinel, 1.0, 2.0, sentinel, -1e20, 3.0, 4.0,
    ];
    let sym = MatRef::from_row_major_slice(&sym_data, 3, 3).unwrap();
    let mut y = [sentinel; 3];
    blas::compensated_symv_lower_into(0.0, &mut y, 1.0, sym, &[1.0, 1.0, 1.0]).unwrap();
    assert_eq!(y, [1.0, 6.0, -1e20 + 7.0]);
}

#[cfg(feature = "dense")]
#[test]
fn facade_wave3b_values_only_eigenvalues_and_singular_values() {
    use linearspan::{Mat, Par, SymEig, ThinSvd, Workspace};

    // 1. SymEig values-only family vs full factor + atomic error preservation.
    let sym = Mat::from_fn(12, 12, |i, j| {
        let lo = i.min(j);
        let hi = i.max(j);
        if i == j {
            3.0 + (i as f64) * 0.25
        } else {
            (((lo * 13 + hi * 7 + 1) % 19) as f64 - 9.0) * 0.08
        }
    });
    let full_eig = SymEig::factor(sym.as_ref()).unwrap();
    let ev_auto = SymEig::eigenvalues_only(sym.as_ref()).unwrap();
    let ev_seq = SymEig::eigenvalues_only_with_par(sym.as_ref(), Par::Seq).unwrap();
    let ev_par = SymEig::eigenvalues_only_with_par(sym.as_ref(), Par::Threads(4)).unwrap();

    let sym_bytes = SymEig::eigenvalues_only_workspace_bytes(12, Par::Seq).unwrap();
    let mut sym_ws = Workspace::with_capacity_bytes(sym_bytes).unwrap();
    let mut ev_into = vec![0.0; 12];
    let mut ev_into_par = vec![0.0; 12];
    SymEig::eigenvalues_only_into(sym.as_ref(), &mut ev_into, &mut sym_ws).unwrap();
    SymEig::eigenvalues_only_into_with_par(sym.as_ref(), &mut ev_into_par, Par::Seq, &mut sym_ws)
        .unwrap();

    for i in 0..12 {
        assert!((ev_auto[i] - full_eig.eigenvalues()[i]).abs() <= 1e-12);
        assert_eq!(ev_seq[i].to_bits(), ev_par[i].to_bits());
        assert_eq!(ev_seq[i].to_bits(), ev_into[i].to_bits());
        assert_eq!(ev_seq[i].to_bits(), ev_into_par[i].to_bits());
    }

    // Atomic fail-closed semantics on non-finite input and output length mismatch.
    let mut sym_bad = sym.clone();
    sym_bad[(3, 7)] = f64::NAN;
    let sentinel = [-99.0; 12];
    let mut ev_guard = sentinel;
    assert!(matches!(
        SymEig::eigenvalues_only_into(sym_bad.as_ref(), &mut ev_guard, &mut sym_ws),
        Err(Error::NonFiniteInput { .. })
    ));
    assert_eq!(ev_guard, sentinel);
    assert!(matches!(
        SymEig::eigenvalues_only_into(sym.as_ref(), &mut ev_guard[..11], &mut sym_ws),
        Err(Error::DimensionMismatch {
            expected: 12,
            actual: 11,
            ..
        })
    ));

    // 2. ThinSvd values-only family across tall & wide shapes + atomic error preservation.
    for (m, n) in [(16_usize, 10_usize), (10, 16)] {
        let a = Mat::from_fn(m, n, |i, j| {
            let v = (((i * 23 + j * 11 + 5) % 29) as f64 - 14.0) * 0.1;
            if i == j { v + 2.5 } else { v }
        });
        let k = m.min(n);
        let full_svd = ThinSvd::factor_thin(a.as_ref()).unwrap();
        let sv_auto = ThinSvd::singular_values_only(a.as_ref()).unwrap();
        let sv_seq = ThinSvd::singular_values_only_with_par(a.as_ref(), Par::Seq).unwrap();
        let sv_par = ThinSvd::singular_values_only_with_par(a.as_ref(), Par::Threads(4)).unwrap();

        let svd_bytes = ThinSvd::singular_values_only_workspace_bytes(m, n, Par::Seq).unwrap();
        let mut svd_ws = Workspace::with_capacity_bytes(svd_bytes).unwrap();
        let mut sv_into = vec![0.0; k];
        let mut sv_into_par = vec![0.0; k];
        ThinSvd::singular_values_only_into(a.as_ref(), &mut sv_into, &mut svd_ws).unwrap();
        ThinSvd::singular_values_only_into_with_par(
            a.as_ref(),
            &mut sv_into_par,
            Par::Seq,
            &mut svd_ws,
        )
        .unwrap();

        for i in 0..k {
            assert!((sv_auto[i] - full_svd.singular_values()[i]).abs() <= 1e-12);
            assert_eq!(sv_seq[i].to_bits(), sv_par[i].to_bits());
            assert_eq!(sv_seq[i].to_bits(), sv_into[i].to_bits());
            assert_eq!(sv_seq[i].to_bits(), sv_into_par[i].to_bits());
        }

        let mut a_bad = a.clone();
        a_bad[(2, 4)] = f64::INFINITY;
        let mut sv_guard = vec![-77.0; k];
        assert!(matches!(
            ThinSvd::singular_values_only_into(a_bad.as_ref(), &mut sv_guard, &mut svd_ws),
            Err(Error::NonFiniteInput { .. })
        ));
        assert!(sv_guard.iter().all(|&v| v == -77.0));
        assert!(matches!(
            ThinSvd::singular_values_only_into(a.as_ref(), &mut sv_guard[..k - 1], &mut svd_ws),
            Err(Error::DimensionMismatch { .. })
        ));
    }
}

#[cfg(feature = "dense")]
#[test]
fn facade_wave4_low_rank_woodbury_reexport_and_contracts() {
    use linearspan::{Cholesky, ColRef, LowRankWoodbury, Mat, Par, Workspace};

    let diag = [1.5, 2.5, 3.5, 4.5];
    let b = Mat::from_row_major_slice(
        &[
            1.0, -0.5, 0.25, 1.5, //
            -0.25, 1.25, -0.75, 0.5,
        ],
        2,
        4,
    )
    .unwrap();
    let wb1 = LowRankWoodbury::factor_low_rank_plus_diag(1.25, b.as_ref(), &diag).unwrap();
    let wb1_par = linearspan::dense::LowRankWoodbury::factor_low_rank_plus_diag_with_par(
        1.25,
        b.as_ref(),
        &diag,
        Par::Seq,
    )
    .unwrap();
    assert_eq!((wb1.dim(), wb1.rank_dim()), (4, 2));
    assert_eq!(wb1.log_det().to_bits(), wb1_par.log_det().to_bits());

    let mut h1 = blas::gemm(b.as_ref().transpose(), b.as_ref(), Par::Seq).unwrap();
    blas::mat_scal_in_place(1.25, h1.as_mut()).unwrap();
    for (i, &di) in diag.iter().enumerate() {
        h1[(i, i)] += di;
    }
    let chol1 = Cholesky::factor(h1.as_ref()).unwrap();
    assert!((wb1.log_det() - chol1.log_det()).abs() <= 1e-13);

    let rhs = [2.0, -1.0, 3.0, 0.5];
    let x1 = wb1.solve(&rhs).unwrap();
    let mut x1_ip = rhs;
    let mut ws = Workspace::with_capacity_bytes(wb1.workspace_bytes()).unwrap();
    wb1.solve_in_place(&mut x1_ip, &mut ws).unwrap();
    let x1_ref = chol1.solve(ColRef::from_slice(&rhs)).unwrap();
    for i in 0..4 {
        assert!((x1[i] - x1_ref[i]).abs() <= 1e-13);
        assert_eq!(x1[i].to_bits(), x1_ip[i].to_bits());
    }

    // General U M U^T + D with det(M) = 11 != 1 (verifies no spurious + log_det(M)).
    let u = b.as_ref().transpose().to_owned_mat();
    let m = Mat::from_row_major_slice(&[4.0, 1.0, 1.0, 3.0], 2, 2).unwrap();
    let wb2 = LowRankWoodbury::factor_general(&diag, u.as_ref(), m.as_ref()).unwrap();
    let wb2_par =
        LowRankWoodbury::factor_general_with_par(&diag, u.as_ref(), m.as_ref(), Par::Seq).unwrap();
    assert_eq!(wb2.log_det().to_bits(), wb2_par.log_det().to_bits());

    let um = blas::gemm(u.as_ref(), m.as_ref(), Par::Seq).unwrap();
    let mut h2 = blas::gemm(um.as_ref(), u.as_ref().transpose(), Par::Seq).unwrap();
    for (i, &di) in diag.iter().enumerate() {
        h2[(i, i)] += di;
    }
    let chol2 = Cholesky::factor(h2.as_ref()).unwrap();
    assert!((wb2.log_det() - chol2.log_det()).abs() <= 1e-13);

    let rhs_mat =
        Mat::from_row_major_slice(&[2.0, 0.5, -1.0, 1.5, 3.0, -2.0, 0.5, 1.0], 4, 2).unwrap();
    let xm = wb2.solve_mat(rhs_mat.as_ref()).unwrap();
    let mut xm_into = Mat::zeros(4, 2);
    let mut ws_mat =
        Workspace::with_capacity_bytes(wb2.solve_mat_workspace_bytes(2).unwrap()).unwrap();
    wb2.solve_mat_into(rhs_mat.as_ref(), xm_into.as_mut(), &mut ws_mat)
        .unwrap();
    let xm_ref = chol2.solve_mat(rhs_mat.as_ref()).unwrap();
    for j in 0..2 {
        for i in 0..4 {
            assert!((xm[(i, j)] - xm_ref[(i, j)]).abs() <= 1e-13);
            assert_eq!(xm[(i, j)].to_bits(), xm_into[(i, j)].to_bits());
        }
    }
}

#[cfg(feature = "dense")]
#[test]
fn facade_wave4b_weighted_orthogonal_projector_reexport_and_contracts() {
    use linearspan::{
        ColPivQr, ColRef, IndicatorSubspace, Mat, WeightedOrthogonalProjector, Workspace,
    };

    let m = 8_usize;
    let block_ids = [0_usize, 2, 0, 4, 2, 2, 0, 2]; // block 4 is singleton (row 3); blocks 1, 3 empty
    let weights = [1.0, 2.0, 0.5, 3.0, 1.5, 0.75, 2.5, 1.25];
    // Column 1 is piecewise-constant on blocks -> dropped; columns 0 & 2 independent -> basis_rank = 2.
    let basis_cols = Mat::from_fn(m, 3, |i, j| match j {
        0 => (i as f64 + 1.0) * 0.5,
        1 => (block_ids[i] as f64) * 3.0 - 1.0,
        _ => ((i * 3 + 1) as f64).sin(),
    });

    let proj = WeightedOrthogonalProjector::build(
        m,
        IndicatorSubspace::Partition {
            block_ids: &block_ids,
            num_blocks: 5,
        },
        Some(&weights),
        basis_cols.as_ref(),
        None,
    )
    .unwrap();
    let proj_mod = linearspan::dense::WeightedOrthogonalProjector::build(
        m,
        linearspan::dense::IndicatorSubspace::Partition {
            block_ids: &block_ids,
            num_blocks: 5,
        },
        Some(&weights),
        basis_cols.as_ref(),
        Some(1e-18),
    )
    .unwrap();

    assert_eq!(
        (
            proj.dim(),
            proj.indicator_rank(),
            proj.basis_rank(),
            proj.subspace_rank(),
            proj.complement_dim()
        ),
        (8, 3, 2, 5, 3)
    );
    assert_eq!(proj_mod.subspace_rank(), 5);

    let y = [2.0, -1.5, 4.0, 9.0, 0.5, -3.0, 1.25, 2.75];
    let y_perp = proj.project(&y).unwrap();
    assert_eq!(y_perp[3], 0.0); // singleton block row projects to exact 0.0

    let mut y_ip = y;
    let mut ws = Workspace::with_capacity_bytes(proj.workspace_bytes()).unwrap();
    proj.project_in_place(&mut y_ip, &mut ws).unwrap();
    assert_eq!(y_perp.as_slice(), &y_ip);

    // Compare against dense weighted ColPivQr on W^{1/2} [E_active, basis_cols]
    let active_blocks = [0_usize, 2, 4];
    let a_w = Mat::from_fn(m, 6, |i, j| {
        let sw = weights[i].sqrt();
        let v = if j < 3 {
            if block_ids[i] == active_blocks[j] {
                1.0
            } else {
                0.0
            }
        } else {
            basis_cols[(i, j - 3)]
        };
        sw * v
    });
    let y_w: Vec<f64> = (0..m).map(|i| weights[i].sqrt() * y[i]).collect();
    let beta = ColPivQr::factor_equilibrated(a_w.as_ref())
        .unwrap()
        .solve_ls(ColRef::from_slice(&y_w))
        .unwrap();
    let fit_w = blas::gemv(a_w.as_ref(), beta.as_slice()).unwrap();
    for i in 0..m {
        let want = (y_w[i] - fit_w[i]) / weights[i].sqrt();
        assert!((y_perp[i] - want).abs() <= 1e-13);
    }

    let y_mat = Mat::from_fn(m, 2, |i, c| if c == 0 { y[i] } else { -2.0 * y[i] + 1.0 });
    let ym = proj.project_mat(y_mat.as_ref()).unwrap();
    let mut ym_into = Mat::zeros(m, 2);
    let mut ws_mat =
        Workspace::with_capacity_bytes(proj.project_mat_workspace_bytes(2).unwrap()).unwrap();
    proj.project_mat_into(y_mat.as_ref(), ym_into.as_mut(), &mut ws_mat)
        .unwrap();
    for i in 0..m {
        assert!((ym[(i, 0)] - y_perp[i]).abs() <= 1e-14);
        assert_eq!(ym[(i, 0)].to_bits(), ym_into[(i, 0)].to_bits());
        assert_eq!(ym[(i, 1)].to_bits(), ym_into[(i, 1)].to_bits());
    }
}

#[test]
fn facade_wave4_core_and_blas_reexports() {
    use linearspan::{
        Mat, Par, Workspace, dd_add_lanes_in_place, dd_add_sq_lanes_in_place,
        gram_xtx_into_with_frame, gram_xtx_workspace_bytes, pack_row_major_to_stb_tile,
        quick_two_sum, two_prod, two_prod_fma, two_sqr, unpack_stb_tile_to_row_major, with_fma,
    };

    // Core EFT & ExactAccumulator Wave 4 additions.
    let (qh, ql) = quick_two_sum(1e16, 1.375);
    assert_eq!((qh - 1e16) + ql, 1.375);
    let x_e = 1.0 + 2.0_f64.powi(-26);
    let y_e = 1.0 + 2.0_f64.powi(-27);
    assert_eq!(two_prod(x_e, y_e), two_prod_fma(x_e, y_e));
    assert_eq!(two_sqr(x_e), two_prod_fma(x_e, x_e));

    let mut acc = ExactAccumulator::new();
    acc.add_slice_sticky(&[2.0_f64.powi(60), -2.0_f64.powi(60), 1.0]);
    acc.try_add_weighted_u64(0.5, 5).unwrap();
    acc.add_weighted_u64(0.25, 2);
    assert_eq!(acc.finalize_div_u128(4), 1.0);
    assert_eq!(acc.try_finalize_div_u128(4).unwrap(), 1.0);

    let rm = Mat::try_from_elem_row_major(2, 3, -0.0_f64).unwrap();
    assert_eq!(rm[(1, 2)].to_bits(), (-0.0_f64).to_bits());
    let rm2 = rm.as_ref().try_to_owned_row_major().unwrap();
    assert_eq!(rm2, rm);

    // BLAS Wave 4 root re-exports: with_fma, SIMD EFT lanes, STb pack/unpack, gram_xtx frame.
    let fma_val = with_fma(
        #[inline(always)]
        || 2.0_f64.mul_add(3.5, 1.5),
    );
    assert_eq!(fma_val, 8.5);

    let mut sum_hi = [1e16, -1e16, 0.0];
    let mut sum_lo = [0.0; 3];
    dd_add_lanes_in_place(&mut sum_hi, &mut sum_lo, &[1.5, 2.5, 3.0]).unwrap();
    dd_add_lanes_in_place(&mut sum_hi, &mut sum_lo, &[-1e16, 1e16, 0.0]).unwrap();
    assert_eq!(
        [
            sum_hi[0] + sum_lo[0],
            sum_hi[1] + sum_lo[1],
            sum_hi[2] + sum_lo[2]
        ],
        [1.5, 2.5, 3.0]
    );

    let mut sq_hi = [0.0; 3];
    let mut sq_lo = [0.0; 3];
    let mut s_hi = [0.0; 3];
    let mut s_lo = [0.0; 3];
    dd_add_sq_lanes_in_place(
        &mut s_hi,
        &mut s_lo,
        &mut sq_hi,
        &mut sq_lo,
        &[3.0, -4.0, 2.0],
    )
    .unwrap();
    assert_eq!(
        [
            sq_hi[0] + sq_lo[0],
            sq_hi[1] + sq_lo[1],
            sq_hi[2] + sq_lo[2]
        ],
        [9.0, 16.0, 4.0]
    );

    let snan = f64::from_bits(0x7ff0_0000_0000_0123);
    let src = [1.0, snan, -0.0, 4.0, 5.0, 6.0];
    let mut tile = [0.0_f64; 8];
    let pad = 0xdead_beef_cafe_babe_u64;
    pack_row_major_to_stb_tile::<4>(&src, 2, 3, 1, 2, pad, &mut tile).unwrap();
    assert_eq!(tile[0].to_bits(), snan.to_bits());
    assert_eq!(tile[1].to_bits(), (-0.0_f64).to_bits());
    assert_eq!(tile[2].to_bits(), pad);
    let mut dst = [9.0_f64; 6];
    unpack_stb_tile_to_row_major::<4>(&tile, 2, &mut dst, 3, 1, 2).unwrap();
    assert_eq!(dst[0], 9.0);
    assert_eq!(dst[1].to_bits(), snan.to_bits());
    assert_eq!(dst[2].to_bits(), (-0.0_f64).to_bits());
    assert_eq!(dst[4], 5.0);
    assert_eq!(dst[5], 6.0);

    let x_mat = MatRef::from_row_major_slice(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], 3, 2).unwrap();
    let g_bytes = gram_xtx_workspace_bytes(3, 2, Par::Seq).unwrap();
    let mut g_ws = Workspace::with_capacity_bytes(g_bytes).unwrap();
    let mut gram = Mat::zeros(2, 2);
    gram_xtx_into_with_frame(gram.as_mut(), x_mat, Par::Seq, g_ws.scope()).unwrap();
    assert_eq!(gram[(0, 0)], 35.0);
    assert_eq!(gram[(0, 1)].to_bits(), gram[(1, 0)].to_bits());
    assert_eq!(gram[(0, 1)], 44.0);
    assert_eq!(gram[(1, 1)], 56.0);
}

#[cfg(feature = "dense")]
#[test]
fn facade_wave4_projector_view_and_small_qr_frame() {
    use linearspan::{
        Col, ColRef, IndicatorSubspace, Mat, SmallQr, WeightedOrthogonalProjector,
        WeightedOrthogonalProjectorView, Workspace,
    };

    let m = 6_usize;
    let block_ids = [0_usize, 0, 0, 1, 1, 1];
    let weights = [1.0, 2.0, 1.5, 1.0, 0.5, 2.5];
    let basis = Mat::from_fn_row_major(m, 2, |i, j| match j {
        0 => (i as f64) + 0.5,
        _ => ((i * i + 1) as f64) * 0.25,
    });
    let y = [1.0, -2.0, 3.0, 0.5, -1.5, 2.5];
    let y_mat = Mat::from_fn(m, 2, |i, c| if c == 0 { y[i] } else { -y[i] + 1.0 });

    let owned = WeightedOrthogonalProjector::build_full_rank(
        m,
        IndicatorSubspace::Partition {
            block_ids: &block_ids,
            num_blocks: 2,
        },
        Some(&weights),
        basis.as_ref(),
        None,
    )
    .unwrap();
    assert_eq!(owned.basis_rank(), 2);

    let total_bytes = WeightedOrthogonalProjector::build_workspace_bytes(m, 2, 2).unwrap()
        + WeightedOrthogonalProjector::mat_project_workspace_bytes(m, 2, 2).unwrap()
        + WeightedOrthogonalProjector::project_workspace_bytes(2).unwrap();
    let mut ws = Workspace::with_capacity_bytes(total_bytes).unwrap();
    let (view, mut rem): (WeightedOrthogonalProjectorView<'_>, _) =
        WeightedOrthogonalProjector::build_full_rank_into(
            m,
            IndicatorSubspace::Partition {
                block_ids: &block_ids,
                num_blocks: 2,
            },
            Some(&weights),
            basis.as_ref(),
            None,
            ws.scope(),
        )
        .unwrap();
    assert_eq!(view.basis_rank(), owned.basis_rank());
    assert_eq!(view.workspace_bytes(), owned.workspace_bytes());

    let y_owned = owned.project(&y).unwrap();
    let y_view = view.project(&y).unwrap();
    let mut y_ip = y;
    view.project_in_place_with_frame(&mut y_ip, rem.reborrow())
        .unwrap();
    let mut ym_out = Mat::zeros(m, 2);
    view.project_mat_into_with_frame(y_mat.as_ref(), ym_out.as_mut(), rem.reborrow())
        .unwrap();
    for i in 0..m {
        assert_eq!(y_owned[i].to_bits(), y_view[i].to_bits());
        assert_eq!(y_owned[i].to_bits(), y_ip[i].to_bits());
        assert!((ym_out[(i, 0)] - y_owned[i]).abs() <= 1e-14);
    }

    // SmallQr frame-based least squares.
    let design = MatRef::from_col_major_slice(&[1.0, 1.0, 1.0, 0.0, 1.0, 2.0], 3, 2).unwrap();
    let rhs = ColRef::from_slice(&[1.0, 3.0, 5.0]);
    let mut sqr_ws =
        Workspace::with_capacity_bytes(SmallQr::solve_ls_workspace_bytes(3, 2).unwrap()).unwrap();
    let mut beta = Col::zeros(2);
    SmallQr::solve_ls_into_with_frame(design, rhs, 1e-12, beta.as_mut(), sqr_ws.scope()).unwrap();
    assert!((beta[0] - 1.0).abs() <= 1e-13);
    assert!((beta[1] - 2.0).abs() <= 1e-13);
}

#[cfg(feature = "fft")]
#[test]
fn facade_fft_namespaced_smoke() {
    use linearspan::fft::{
        DctNorm, DctPlan, FftDirection, FftNorm, FftPlan, RfftPlan, dct2, dct3, fft, idct2, ifft,
        irfft, next_smooth_len, rfft,
    };
    use linearspan::{Complex64, Mat, Par, Workspace};

    assert_eq!(next_smooth_len(13).unwrap(), 15);
    let mut ws = Workspace::new();

    let signal = [
        Complex64::new(1.0, 0.5),
        Complex64::new(-2.0, 1.25),
        Complex64::new(0.75, -0.5),
        Complex64::new(3.0, -1.0),
        Complex64::new(-0.25, 0.25),
    ];
    let spec = fft(&signal).unwrap();
    let back = ifft(&spec).unwrap();
    for (got, want) in back.iter().zip(signal.iter()) {
        assert!((got.re - want.re).abs() <= 1e-13);
        assert!((got.im - want.im).abs() <= 1e-13);
    }

    let plan = FftPlan::new(5).unwrap();
    let mut out = [Complex64::default(); 5];
    plan.exec_into(
        FftDirection::Forward,
        FftNorm::Backward,
        &signal,
        &mut out,
        &mut ws,
    )
    .unwrap();
    for (a, b) in out.iter().zip(spec.iter()) {
        assert_eq!(a.re.to_bits(), b.re.to_bits());
        assert_eq!(a.im.to_bits(), b.im.to_bits());
    }

    let real_sig = [1.0, -0.5, 2.25, 0.75, -1.5, 0.25];
    let rspec = rfft(&real_sig).unwrap();
    let rback = irfft(&rspec, real_sig.len()).unwrap();
    for (&g, &w) in rback.iter().zip(real_sig.iter()) {
        assert!((g - w).abs() <= 1e-13);
    }
    let rplan = RfftPlan::new(real_sig.len()).unwrap();
    assert_eq!(rplan.complex_len(), 4);

    let d2 = dct2(&real_sig, DctNorm::Ortho).unwrap();
    let d3 = dct3(&d2, DctNorm::Ortho).unwrap();
    let di = idct2(&d2, DctNorm::Ortho).unwrap();
    for ((&g3, &gi), &w) in d3.iter().zip(di.iter()).zip(real_sig.iter()) {
        assert!((g3 - w).abs() <= 1e-13);
        assert!((gi - w).abs() <= 1e-13);
    }
    let dplan = DctPlan::new(real_sig.len()).unwrap();
    let mut batch = Mat::from_fn(real_sig.len(), 2, |r, c| real_sig[r] * (c as f64 + 1.0));
    dplan
        .dct2_batch_in_place(DctNorm::Ortho, batch.as_mut(), Par::Seq, &mut ws)
        .unwrap();
    for r in 0..real_sig.len() {
        assert!((batch[(r, 0)] - d2[r]).abs() <= 1e-13);
    }
}

#[cfg(feature = "vml")]
#[test]
fn facade_vml_namespaced_smoke() {
    use linearspan::vml::{
        VmlError, exp_f32_in_place, exp_f32_into, exp_f64_in_place, exp_f64_into, expm1_f32_into,
        expm1_f64_into, ln_f32_into, ln_f64_into, log1p_f32_into, log1p_f64_into, sqrt_f32_into,
        sqrt_f64_into,
    };

    let xs64 = [0.0_f64, 0.5, 1.0, 4.0];
    let mut dst64 = [0.0_f64; 4];
    exp_f64_into(&xs64, &mut dst64).unwrap();
    assert_eq!(dst64[0], 1.0);
    assert!((dst64[2] - core::f64::consts::E).abs() <= 1e-15);

    let mut ip64 = xs64;
    exp_f64_in_place(&mut ip64);
    for (&p, &d) in ip64.iter().zip(dst64.iter()) {
        assert_eq!(p.to_bits(), d.to_bits());
    }

    expm1_f64_into(&xs64, &mut dst64).unwrap();
    let mut back64 = [0.0_f64; 4];
    log1p_f64_into(&dst64, &mut back64).unwrap();
    for (&b, &x) in back64.iter().zip(xs64.iter()) {
        assert!((b - x).abs() <= 1e-14);
    }

    ln_f64_into(&[1.0, core::f64::consts::E], &mut dst64[..2]).unwrap();
    assert_eq!(dst64[0], 0.0);
    assert!((dst64[1] - 1.0).abs() <= 1e-15);

    sqrt_f64_into(&[0.0, 1.0, 4.0, 9.0], &mut dst64).unwrap();
    assert_eq!(dst64, [0.0, 1.0, 2.0, 3.0]);

    let xs32 = [0.0_f32, 0.5, 1.0, 4.0];
    let mut dst32 = [0.0_f32; 4];
    exp_f32_into(&xs32, &mut dst32).unwrap();
    let mut ip32 = xs32;
    exp_f32_in_place(&mut ip32);
    for (&p, &d) in ip32.iter().zip(dst32.iter()) {
        assert_eq!(p.to_bits(), d.to_bits());
    }
    expm1_f32_into(&xs32, &mut dst32).unwrap();
    let mut back32 = [0.0_f32; 4];
    log1p_f32_into(&dst32, &mut back32).unwrap();
    for (&b, &x) in back32.iter().zip(xs32.iter()) {
        assert!((b - x).abs() <= 1e-6);
    }
    ln_f32_into(&[1.0_f32, 4.0], &mut dst32[..2]).unwrap();
    assert_eq!(dst32[0], 0.0);
    sqrt_f32_into(&[0.0_f32, 1.0, 4.0, 9.0], &mut dst32).unwrap();
    assert_eq!(dst32, [0.0, 1.0, 2.0, 3.0]);

    assert_eq!(
        exp_f64_into(&xs64, &mut dst64[..2]),
        Err(VmlError::LengthMismatch {
            src_len: 4,
            dst_len: 2,
        })
    );
}

#[test]
fn facade_wave8_core_and_blas_reexports() {
    use linearspan::core::exact::sum_triple_products_gradual;
    use linearspan::{
        GemmRhs, Mat, Par, ValidatedMat, ValidatedMatRef, Workspace, dot_gradual,
        gemv_gradual_into, gemv_t_gradual_into, two_prod_fma, two_prod_in_range, two_sqr_fma,
        with_simd,
    };

    // #47: Vec-backed row-major constructors & conversions.
    let rm_vec = Mat::try_from_elem_row_major_vec(2, 3, -0.0_f64).unwrap();
    assert_eq!(rm_vec.shape(), (2, 3));
    assert_eq!(rm_vec[(1, 2)].to_bits(), (-0.0_f64).to_bits());
    let src = Mat::from_row_major_slice(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], 2, 3).unwrap();
    let owned_rm = src.as_ref().to_owned_row_major_vec();
    let try_rm = src.as_ref().try_to_owned_row_major_vec().unwrap();
    assert_eq!(owned_rm, src);
    assert_eq!(try_rm, src);
    assert_eq!(owned_rm.into_vec(), vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);

    // #48/#50: EFT helpers and gradual triple product sum.
    let x = 1.0 + 2.0_f64.powi(-26);
    let y = 1.0 + 2.0_f64.powi(-27);
    assert_eq!(two_sqr_fma(x), two_prod_fma(x, x));
    assert_eq!(two_prod_in_range(x, y), two_prod_fma(x, y));
    let grad_sum = sum_triple_products_gradual([[1e-200, 1e-200, 1.0], [1.5, 2.0, 0.5]]).unwrap();
    assert_eq!(grad_sum, 1.5);
    assert_eq!(
        sum_triple_products_gradual([[1e-200, 1e-200, 1.0]]).unwrap(),
        0.0
    );

    // #50: gradual-underflow BLAS-1/2 and with_simd.
    assert_eq!(dot_gradual(&[1e-200, 2.0], &[1e-200, 3.0]).unwrap(), 6.0);
    assert_eq!(dot_gradual(&[1e-200], &[1e-200]).unwrap(), 0.0);
    let simd_val = with_simd(
        #[inline(always)]
        || 2.0_f64.mul_add(3.0, 4.0),
    );
    assert_eq!(simd_val, 10.0);

    let tiny = 2.0_f64.powi(-600);
    let a_grad = Mat::from_row_major_slice(&[tiny, 2.0, 3.0, tiny], 2, 2).unwrap();
    let mut y_grad = [0.0; 2];
    gemv_gradual_into(0.0, &mut y_grad, 1.0, a_grad.as_ref(), &[tiny, 1.0]).unwrap();
    assert_eq!(y_grad, [2.0, 4.0 * tiny]);
    let mut yt_grad = [0.0; 2];
    gemv_t_gradual_into(0.0, &mut yt_grad, 1.0, a_grad.as_ref(), &[tiny, 1.0]).unwrap();
    assert_eq!(yt_grad, [3.0, 3.0 * tiny]);

    let a_small = Mat::from_row_major_slice(&[tiny, tiny, tiny, tiny], 2, 2).unwrap();
    gemv_gradual_into(0.0, &mut y_grad, 1.0, a_small.as_ref(), &[tiny, tiny]).unwrap();
    assert_eq!(y_grad, [0.0, 0.0]);
    gemv_t_gradual_into(0.0, &mut yt_grad, 1.0, a_small.as_ref(), &[tiny, tiny]).unwrap();
    assert_eq!(yt_grad, [0.0, 0.0]);

    // #51: ValidatedMat, ValidatedMatRef, and GemmRhs.
    fn run_validated_gemm<'b, R: GemmRhs<'b>>(
        a: &ValidatedMatRef<'_, f64>,
        b: R,
        ws: &mut Workspace,
    ) -> Mat<f64> {
        let mut c = Mat::zeros(a.nrows(), 2);
        a.gemm_into(0.0, c.as_mut(), 1.0, b, Par::Seq, ws).unwrap();
        c
    }

    let a_owned = ValidatedMat::new(src.clone()).unwrap();
    assert!(a_owned.is_ordinary());
    assert_eq!(a_owned.shape(), (2, 3));
    let a_val = a_owned.as_validated_ref();
    assert_eq!(a_val.as_mat_ref(), src.as_ref());
    let b_mat = Mat::from_row_major_slice(&[1.0, 0.0, 0.0, 1.0, 1.0, 1.0], 3, 2).unwrap();
    let b_owned = ValidatedMat::new(b_mat.clone()).unwrap();
    let b_val = b_owned.as_validated_ref();

    let mut ws = Workspace::new();
    let c_raw = run_validated_gemm(&a_val, b_mat.as_ref(), &mut ws);
    let c_vref = run_validated_gemm(&a_val, b_val, &mut ws);
    let c_vown = run_validated_gemm(&a_val, &b_owned, &mut ws);
    let mut c_frame = Mat::zeros(2, 2);
    let g_bytes = blas::blas3::gemm_workspace_bytes(2, 2, 3, Par::Seq).unwrap();
    let mut f_ws = Workspace::with_capacity_bytes(g_bytes.max(1024)).unwrap();
    let b_val_ref: &ValidatedMatRef<'_, f64> = &b_val;
    a_val
        .gemm_into_with_frame(
            0.0,
            c_frame.as_mut(),
            1.0,
            b_val_ref,
            Par::Seq,
            f_ws.scope(),
        )
        .unwrap();
    assert_eq!(c_raw, c_vref);
    assert_eq!(c_raw, c_vown);
    assert_eq!(c_raw, c_frame);

    let mut y_v = [0.0; 2];
    a_val
        .gemv_into(0.0, &mut y_v, 1.0, &[1.0, 2.0, 3.0])
        .unwrap();
    let mut y_vg = [0.0; 2];
    a_val
        .gemv_gradual_into(0.0, &mut y_vg, 1.0, &[1.0, 2.0, 3.0])
        .unwrap();
    assert_eq!(y_v, [14.0, 32.0]);
    assert_eq!(y_vg, y_v);
    let mut yt_v = [0.0; 3];
    a_val
        .transpose()
        .gemv_into(0.0, &mut yt_v, 1.0, &[1.0, 2.0])
        .unwrap();
    assert_eq!(yt_v, [9.0, 12.0, 15.0]);

    let mut gx = Mat::zeros(3, 3);
    a_val.gram_xtx_into(gx.as_mut(), Par::Seq, &mut ws).unwrap();
    let mut gx_f = Mat::zeros(3, 3);
    a_val
        .gram_xtx_into_with_frame(gx_f.as_mut(), Par::Seq, f_ws.scope())
        .unwrap();
    assert_eq!(gx, gx_f);
    let mut gxw = Mat::zeros(3, 3);
    a_val
        .gram_xtwx_into(gxw.as_mut(), &[1.0, 2.0], Par::Seq, &mut ws)
        .unwrap();
    assert_eq!(gxw[(0, 1)].to_bits(), gxw[(1, 0)].to_bits());
    assert_eq!(a_owned.into_inner(), src);
}

#[cfg(feature = "dense")]
#[test]
fn facade_wave8_projector_mat_in_place() {
    use linearspan::{IndicatorSubspace, Mat, WeightedOrthogonalProjector, Workspace};

    let m = 8_usize;
    let block_ids = [0_usize, 0, 1, 1, 0, 1, 0, 1];
    let weights = [1.0, 2.0, 1.5, 0.5, 2.5, 1.0, 0.75, 1.25];
    let basis = Mat::from_fn(m, 2, |i, j| match j {
        0 => (i as f64) * 0.5 + 1.0,
        _ => ((i * i + 1) as f64) * 0.25,
    });
    let y_mat = Mat::from_fn(m, 3, |i, c| ((i + 1) * (c + 2)) as f64 * 0.5 - 3.0);

    let proj = WeightedOrthogonalProjector::build(
        m,
        IndicatorSubspace::Partition {
            block_ids: &block_ids,
            num_blocks: 2,
        },
        Some(&weights),
        basis.as_ref(),
        None,
    )
    .unwrap();
    let expected = proj.project_mat(y_mat.as_ref()).unwrap();

    let mut ws = Workspace::with_capacity_bytes(
        WeightedOrthogonalProjector::build_workspace_bytes(m, 2, 2).unwrap()
            + WeightedOrthogonalProjector::mat_project_workspace_bytes(m, 2, 3).unwrap(),
    )
    .unwrap();

    let mut y_ip1 = y_mat.clone();
    proj.project_mat_in_place(y_ip1.as_mut(), &mut ws).unwrap();
    let mut y_ip2 = y_mat.clone();
    proj.project_mat_in_place_with_frame(y_ip2.as_mut(), ws.scope())
        .unwrap();
    assert_eq!(y_ip1, expected);
    assert_eq!(y_ip2, expected);

    let (view, mut rem) = WeightedOrthogonalProjector::build_into(
        m,
        IndicatorSubspace::Partition {
            block_ids: &block_ids,
            num_blocks: 2,
        },
        Some(&weights),
        basis.as_ref(),
        None,
        ws.scope(),
    )
    .unwrap();
    let mut y_vp1 = y_mat.clone();
    let mut ws2 = Workspace::new();
    view.project_mat_in_place(y_vp1.as_mut(), &mut ws2).unwrap();
    let mut y_vp2 = y_mat.clone();
    view.project_mat_in_place_with_frame(y_vp2.as_mut(), rem.reborrow())
        .unwrap();
    assert_eq!(y_vp1, expected);
    assert_eq!(y_vp2, expected);
}

#[cfg(feature = "sparse")]
#[test]
fn facade_wave8_sparse_selinv_from_symbolic() {
    use linearspan::{CscMat, SparseCholesky, SparseSelInv, SymbolicSparseCholesky, Workspace};

    let csc = CscMat::from_triplets(
        4,
        4,
        &[
            (0, 0, 4.0),
            (1, 0, -1.0),
            (1, 1, 4.0),
            (2, 1, -1.0),
            (2, 2, 4.0),
            (3, 2, -1.0),
            (3, 3, 4.0),
        ],
    )
    .unwrap();
    let sym = SymbolicSparseCholesky::analyze(csc.as_view()).unwrap();
    let mut ws = Workspace::new();
    let chol = SparseCholesky::factor_with_symbolic(&sym, csc.as_view(), &mut ws).unwrap();
    let direct = chol.selected_inverse().unwrap();
    let mut prealloc = SparseSelInv::from_symbolic(&sym).unwrap();
    chol.selected_inverse_into(&mut prealloc, &mut ws).unwrap();
    for j in 0..4 {
        assert_eq!(prealloc.col_entries(j), direct.col_entries(j));
    }
}

#[cfg(feature = "vml")]
#[test]
fn facade_wave8_vml_pow_reexports() {
    use linearspan::vml::VmlError;
    use linearspan::{
        pow_f32_in_place, pow_f32_into, pow_f64_in_place, pow_f64_into, pow_scalar_f32_in_place,
        pow_scalar_f32_into, pow_scalar_f64_in_place, pow_scalar_f64_into,
    };

    let b64 = [2.0_f64, 4.0, -3.0, 9.0];
    let e64 = [3.0_f64, 0.5, 2.0, 0.5];
    let mut d64 = [0.0_f64; 4];
    pow_f64_into(&b64, &e64, &mut d64).unwrap();
    let mut ip64 = b64;
    pow_f64_in_place(&mut ip64, &e64).unwrap();
    for ((&g, &p), &w) in d64.iter().zip(&ip64).zip(&[8.0, 2.0, 9.0, 3.0]) {
        assert_eq!(g.to_bits(), p.to_bits());
        assert!((g - w).abs() <= 1e-14);
    }

    let mut sd64 = [0.0_f64; 4];
    pow_scalar_f64_into(&b64, 2.0, &mut sd64).unwrap();
    let mut sip64 = b64;
    pow_scalar_f64_in_place(&mut sip64, 2.0);
    assert_eq!(sd64, [4.0, 16.0, 9.0, 81.0]);
    assert_eq!(sip64, sd64);

    let b32 = [2.0_f32, 4.0, -3.0, 9.0];
    let e32 = [3.0_f32, 0.5, 2.0, 0.5];
    let mut d32 = [0.0_f32; 4];
    pow_f32_into(&b32, &e32, &mut d32).unwrap();
    let mut ip32 = b32;
    pow_f32_in_place(&mut ip32, &e32).unwrap();
    for ((&g, &p), &w) in d32.iter().zip(&ip32).zip(&[8.0_f32, 2.0, 9.0, 3.0]) {
        assert_eq!(g.to_bits(), p.to_bits());
        assert!((g - w).abs() <= 1e-6);
    }

    let mut sd32 = [0.0_f32; 4];
    pow_scalar_f32_into(&b32, 2.0, &mut sd32).unwrap();
    let mut sip32 = b32;
    pow_scalar_f32_in_place(&mut sip32, 2.0);
    assert_eq!(sd32, [4.0_f32, 16.0, 9.0, 81.0]);
    assert_eq!(sip32, sd32);

    assert_eq!(
        pow_f64_into(&b64, &e64[..2], &mut d64),
        Err(VmlError::LengthMismatch {
            src_len: 2,
            dst_len: 4,
        })
    );
}

#[cfg(feature = "sparse")]
#[test]
fn facade_issue56_colamd_and_sparse_lu() {
    use linearspan::{
        ColamdOrder, CscMat, Mat, SparseLu, SymbolicSparseLu, Workspace, colamd_order,
        colamd_order_csc, spmv_csc, spmv_t_csc_into,
    };

    // Nonsymmetric 4x4 matrix with exact determinant det(A) = +107.
    let triplets = [
        (0, 0, 2.0),
        (2, 0, 1.0),
        (0, 1, 1.0),
        (1, 1, 3.0),
        (3, 1, 2.0),
        (1, 2, -1.0),
        (2, 2, 4.0),
        (2, 3, 2.0),
        (3, 3, 5.0),
    ];
    let a = CscMat::from_triplets(4, 4, &triplets).unwrap();

    let ord_raw: ColamdOrder = colamd_order(4, 4, a.col_ptr(), a.row_idx()).unwrap();
    let ord_csc = colamd_order_csc(a.as_view()).unwrap();
    assert_eq!(ord_raw, ord_csc);
    assert_eq!(ord_csc.len(), 4);
    assert!(!ord_csc.is_empty());
    for (k, &p) in ord_csc.perm().iter().enumerate() {
        assert_eq!(ord_csc.inv_perm()[p], k);
    }

    let sym = SymbolicSparseLu::analyze(&a).unwrap();
    let sym_view = SymbolicSparseLu::analyze_view(a.as_view()).unwrap();
    assert_eq!(sym, sym_view);
    assert_eq!(sym.dim(), 4);
    assert_eq!(sym.nnz_a(), a.nnz());
    let sym_id = SymbolicSparseLu::analyze_with_order(a.as_view(), &[0, 1, 2, 3]).unwrap();
    assert_eq!(sym_id.col_perm(), &[0, 1, 2, 3]);
    assert_eq!(sym_id.col_inv_perm(), &[0, 1, 2, 3]);

    let lu_direct = SparseLu::factor(&a).unwrap();
    let lu_view = SparseLu::factor_view(a.as_view()).unwrap();
    let lu_strict = SparseLu::factor_with_pivot_threshold(&a, 1.0).unwrap();
    assert_eq!(lu_direct.dim(), 4);
    assert_eq!(lu_direct.det_sign(), 1);
    assert_eq!(lu_view.det_sign(), 1);
    assert_eq!(lu_strict.det_sign(), 1);
    assert!((lu_direct.log_abs_det() - 107.0_f64.ln()).abs() <= 1e-13);
    assert!((lu_view.log_abs_det() - 107.0_f64.ln()).abs() <= 1e-13);
    assert!((lu_strict.log_abs_det() - 107.0_f64.ln()).abs() <= 1e-13);
    assert!(lu_direct.nnz_l() >= 4 && lu_direct.nnz_u() >= 4);
    assert_eq!(lu_direct.row_perm().len(), 4);
    assert_eq!(lu_direct.col_perm().len(), 4);
    assert_eq!(lu_direct.symbolic(), &sym);

    let ws_bytes = sym
        .factor_workspace_bytes()
        .unwrap()
        .max(sym.solve_workspace_bytes().unwrap())
        .max(sym.solve_mat_workspace_bytes(2).unwrap());
    let mut ws = Workspace::with_capacity_bytes(ws_bytes).unwrap();
    let mut lu = SparseLu::factor_with_symbolic(&sym, a.as_view(), 0.1, &mut ws).unwrap();
    assert!(lu.refactor_workspace_bytes().unwrap() <= ws_bytes);
    assert!(lu.solve_workspace_bytes().unwrap() <= ws_bytes);
    assert!(lu.solve_mat_workspace_bytes(2).unwrap() <= ws_bytes);

    let x_true = [1.0, -2.0, 3.0, -0.5];
    let b = spmv_csc(a.as_view(), &x_true).unwrap();
    let x_sol = lu.solve(&b).unwrap();
    let mut x_into = [0.0; 4];
    lu.solve_into(&b, &mut x_into, &mut ws).unwrap();
    for i in 0..4 {
        assert!((x_sol[i] - x_true[i]).abs() <= 1e-13);
        assert_eq!(x_sol[i].to_bits(), x_into[i].to_bits());
    }

    let mut bt = [0.0; 4];
    spmv_t_csc_into(a.as_view(), &x_true, &mut bt).unwrap();
    let xt_sol = lu.solve_transpose(&bt).unwrap();
    let mut xt_into = [0.0; 4];
    lu.solve_transpose_into(&bt, &mut xt_into, &mut ws).unwrap();
    for i in 0..4 {
        assert!((xt_sol[i] - x_true[i]).abs() <= 1e-13);
        assert_eq!(xt_sol[i].to_bits(), xt_into[i].to_bits());
    }

    let x_true2 = [-1.5, 0.5, 2.0, 4.0];
    let b2 = spmv_csc(a.as_view(), &x_true2).unwrap();
    let rhs_mat = Mat::from_fn(4, 2, |i, j| if j == 0 { b[i] } else { b2[i] });
    let xm = lu.solve_mat(rhs_mat.as_ref()).unwrap();
    let mut xm_into = Mat::zeros(4, 2);
    lu.solve_mat_into(rhs_mat.as_ref(), xm_into.as_mut(), &mut ws)
        .unwrap();
    for i in 0..4 {
        assert!((xm[(i, 0)] - x_true[i]).abs() <= 1e-13);
        assert!((xm[(i, 1)] - x_true2[i]).abs() <= 1e-13);
        assert_eq!(xm[(i, 0)].to_bits(), xm_into[(i, 0)].to_bits());
        assert_eq!(xm[(i, 1)].to_bits(), xm_into[(i, 1)].to_bits());
    }

    // Negate row 0 on the identical CSC pattern: det(A_neg) = -107.
    let triplets_neg = [
        (0, 0, -2.0),
        (2, 0, 1.0),
        (0, 1, -1.0),
        (1, 1, 3.0),
        (3, 1, 2.0),
        (1, 2, -1.0),
        (2, 2, 4.0),
        (2, 3, 2.0),
        (3, 3, 5.0),
    ];
    let a_neg = CscMat::from_triplets(4, 4, &triplets_neg).unwrap();
    lu.refactor_into(a_neg.as_view(), 0.1, &mut ws).unwrap();
    assert_eq!(lu.det_sign(), -1);
    assert!((lu.log_abs_det() - 107.0_f64.ln()).abs() <= 1e-13);
    let b_neg = spmv_csc(a_neg.as_view(), &x_true).unwrap();
    let x_neg = lu.solve(&b_neg).unwrap();
    for (&got, &want) in x_neg.iter().zip(&x_true) {
        assert!((got - want).abs() <= 1e-13);
    }
}

#[cfg(feature = "dense")]
#[test]
fn facade_issue58_cholesky_rank1_and_randomized_decompositions() {
    use linearspan::{
        Cholesky, ColRef, Mat, Par, RandomizedSvd, RandomizedSvdBuffer, RandomizedSymEig,
        RandomizedSymEigBuffer, Workspace, cholesky_rank1_downdate_in_place,
        cholesky_rank1_update_in_place, cholesky_rank1_workspace_bytes,
    };

    // 1. Cholesky rank-1 update/downdate (free functions + Cholesky methods).
    let a =
        Mat::from_row_major_slice(&[4.0, 1.0, 0.5, 1.0, 3.0, -0.5, 0.5, -0.5, 2.5], 3, 3).unwrap();
    let x = [1.0, -0.5, 0.75];
    let alpha = 2.0;
    let a_upd = Mat::from_fn(3, 3, |i, j| a[(i, j)] + alpha * x[i] * x[j]);
    let chol_orig = Cholesky::factor(a.as_ref()).unwrap();
    let chol_upd_ref = Cholesky::factor(a_upd.as_ref()).unwrap();

    let ws_bytes = cholesky_rank1_workspace_bytes(3).unwrap();
    let mut ws = Workspace::with_capacity_bytes(ws_bytes).unwrap();
    let sentinel = f64::from_bits(f64::NAN.to_bits() | 0x5858);
    let mut l_raw = chol_orig.lower_factor().to_owned_mat();
    for j in 0..3 {
        for i in 0..j {
            l_raw[(i, j)] = sentinel;
        }
    }
    cholesky_rank1_update_in_place(l_raw.as_mut(), &x, alpha, &mut ws).unwrap();
    for j in 0..3 {
        for i in 0..j {
            assert_eq!(l_raw[(i, j)].to_bits(), sentinel.to_bits());
        }
        for i in j..3 {
            assert!((l_raw[(i, j)] - chol_upd_ref.lower_factor()[(i, j)]).abs() <= 1e-13);
        }
    }
    cholesky_rank1_downdate_in_place(l_raw.as_mut(), &x, alpha, &mut ws).unwrap();
    for j in 0..3 {
        for i in 0..j {
            assert_eq!(l_raw[(i, j)].to_bits(), sentinel.to_bits());
        }
        for i in j..3 {
            assert!((l_raw[(i, j)] - chol_orig.lower_factor()[(i, j)]).abs() <= 1e-13);
        }
    }

    let mut chol = chol_orig.clone();
    chol.rank1_update_in_place(ColRef::from_slice(&x), alpha, &mut ws)
        .unwrap();
    for j in 0..3 {
        for i in j..3 {
            assert!(
                (chol.lower_factor()[(i, j)] - chol_upd_ref.lower_factor()[(i, j)]).abs() <= 1e-13
            );
        }
    }
    chol.rank1_downdate_in_place(ColRef::from_slice(&x), alpha, &mut ws)
        .unwrap();
    for j in 0..3 {
        for i in j..3 {
            assert!(
                (chol.lower_factor()[(i, j)] - chol_orig.lower_factor()[(i, j)]).abs() <= 1e-13
            );
        }
    }
    let before_fail = chol.lower_factor().to_owned_mat();
    assert!(matches!(
        chol.rank1_downdate_in_place(ColRef::from_slice(&[10.0, 0.0, 0.0]), 1.0, &mut ws),
        Err(Error::NotPositiveDefinite { .. })
    ));
    assert_eq!(chol.lower_factor(), before_fail.as_ref());

    // 2. RandomizedSvd & RandomizedSvdBuffer on exact rank-2 12x8 matrix (singular values 5, 2).
    let inv_sqrt6 = 1.0 / 6.0_f64.sqrt();
    let u0 = |i: usize| if i < 6 { inv_sqrt6 } else { 0.0 };
    let u1 = |i: usize| if i >= 6 { inv_sqrt6 } else { 0.0 };
    let v0 = |j: usize| if j < 4 { 0.5 } else { 0.0 };
    let v1 = |j: usize| if j >= 4 { 0.5 } else { 0.0 };
    let a_rect = Mat::from_fn(12, 8, |i, j| 5.0 * u0(i) * v0(j) + 2.0 * u1(i) * v1(j));

    let rsvd = RandomizedSvd::factor(a_rect.as_ref(), 2, 3, 2, 42).unwrap();
    let rsvd_seq = RandomizedSvd::factor_with_par(a_rect.as_ref(), 2, 3, 2, 42, Par::Seq).unwrap();
    let rsvd_par =
        RandomizedSvd::factor_with_par(a_rect.as_ref(), 2, 3, 2, 42, Par::Threads(2)).unwrap();
    assert_eq!((rsvd.nrows(), rsvd.ncols(), rsvd.rank()), (12, 8, 2));
    assert_eq!(rsvd.u().shape(), (12, 2));
    assert_eq!(rsvd.v().shape(), (8, 2));
    for (i, want) in [5.0, 2.0].into_iter().enumerate() {
        assert!((rsvd.singular_values()[i] - want).abs() <= 1e-12);
        assert_eq!(
            rsvd_seq.singular_values()[i].to_bits(),
            rsvd_par.singular_values()[i].to_bits()
        );
    }

    let mut omega_svd = Mat::zeros(8, 4);
    omega_svd[(0, 0)] = 1.0;
    omega_svd[(4, 1)] = 1.0;
    omega_svd[(1, 2)] = 1.0;
    omega_svd[(5, 3)] = 1.0;
    let rsvd_om =
        RandomizedSvd::factor_with_omega(a_rect.as_ref(), omega_svd.as_ref(), 2, 1, Par::Seq)
            .unwrap();
    assert!((rsvd_om.singular_values()[0] - 5.0).abs() <= 1e-12);
    assert!((rsvd_om.singular_values()[1] - 2.0).abs() <= 1e-12);

    let mut svd_buf = RandomizedSvdBuffer::new();
    let mut r_ws = Workspace::new();
    let rsvd_in = RandomizedSvd::factor_into(
        a_rect.as_ref(),
        2,
        3,
        2,
        42,
        Par::Seq,
        &mut svd_buf,
        &mut r_ws,
    )
    .unwrap();
    for (&got, &want) in rsvd_in
        .singular_values()
        .iter()
        .zip(rsvd_seq.singular_values())
    {
        assert_eq!(got.to_bits(), want.to_bits());
    }

    // 3. RandomizedSymEig & RandomizedSymEigBuffer on exact rank-2 12x12 symmetric matrix (7, -3).
    let a_sym = Mat::from_fn(12, 12, |i, j| 7.0 * u0(i) * u0(j) - 3.0 * u1(i) * u1(j));
    let reig = RandomizedSymEig::factor(a_sym.as_ref(), 2, 3, 2, 99).unwrap();
    let reig_seq =
        RandomizedSymEig::factor_with_par(a_sym.as_ref(), 2, 3, 2, 99, Par::Seq).unwrap();
    let reig_par =
        RandomizedSymEig::factor_with_par(a_sym.as_ref(), 2, 3, 2, 99, Par::Threads(2)).unwrap();
    assert_eq!((reig.dim(), reig.rank()), (12, 2));
    assert_eq!(reig.eigenvectors().shape(), (12, 2));
    for (i, want) in [7.0, -3.0].into_iter().enumerate() {
        assert!((reig.eigenvalues()[i] - want).abs() <= 1e-12);
        assert_eq!(
            reig_seq.eigenvalues()[i].to_bits(),
            reig_par.eigenvalues()[i].to_bits()
        );
    }

    let mut omega_eig = Mat::zeros(12, 4);
    omega_eig[(0, 0)] = 1.0;
    omega_eig[(6, 1)] = 1.0;
    omega_eig[(1, 2)] = 1.0;
    omega_eig[(7, 3)] = 1.0;
    let reig_om =
        RandomizedSymEig::factor_with_omega(a_sym.as_ref(), omega_eig.as_ref(), 2, 1, Par::Seq)
            .unwrap();
    assert!((reig_om.eigenvalues()[0] - 7.0).abs() <= 1e-12);
    assert!((reig_om.eigenvalues()[1] - (-3.0)).abs() <= 1e-12);

    let mut eig_buf = RandomizedSymEigBuffer::new();
    let reig_in = RandomizedSymEig::factor_into(
        a_sym.as_ref(),
        2,
        3,
        2,
        99,
        Par::Seq,
        &mut eig_buf,
        &mut r_ws,
    )
    .unwrap();
    for (&got, &want) in reig_in.eigenvalues().iter().zip(reig_seq.eigenvalues()) {
        assert_eq!(got.to_bits(), want.to_bits());
    }
}

#[cfg(feature = "vml")]
#[test]
fn facade_issue57_vml_namespaced_trig_tanh_erf() {
    use linearspan::vml::{
        VmlError, cos_f32_in_place, cos_f32_into, cos_f64_in_place, cos_f64_into, erf_f32_in_place,
        erf_f32_into, erf_f64_in_place, erf_f64_into, erfc_f32_in_place, erfc_f32_into,
        erfc_f64_in_place, erfc_f64_into, sin_f32_in_place, sin_f32_into, sin_f64_in_place,
        sin_f64_into, sincos_f32_into, sincos_f64_into, tanh_f32_in_place, tanh_f32_into,
        tanh_f64_in_place, tanh_f64_into,
    };

    let xs64 = [0.0_f64, 0.5, -1.0, core::f64::consts::FRAC_PI_2];
    let mut s64 = [0.0_f64; 4];
    let mut c64 = [0.0_f64; 4];
    let mut sc_s64 = [0.0_f64; 4];
    let mut sc_c64 = [0.0_f64; 4];
    sin_f64_into(&xs64, &mut s64).unwrap();
    cos_f64_into(&xs64, &mut c64).unwrap();
    sincos_f64_into(&xs64, &mut sc_s64, &mut sc_c64).unwrap();
    let mut s64_ip = xs64;
    let mut c64_ip = xs64;
    sin_f64_in_place(&mut s64_ip);
    cos_f64_in_place(&mut c64_ip);
    for i in 0..4 {
        assert_eq!(s64[i].to_bits(), s64_ip[i].to_bits());
        assert_eq!(c64[i].to_bits(), c64_ip[i].to_bits());
        assert_eq!(s64[i].to_bits(), sc_s64[i].to_bits());
        assert_eq!(c64[i].to_bits(), sc_c64[i].to_bits());
        assert!((s64[i] - xs64[i].sin()).abs() <= 1e-15);
        assert!((c64[i] - xs64[i].cos()).abs() <= 1e-15);
    }

    let mut t64 = [0.0_f64; 4];
    let mut t64_ip = xs64;
    tanh_f64_into(&xs64, &mut t64).unwrap();
    tanh_f64_in_place(&mut t64_ip);
    for i in 0..4 {
        assert_eq!(t64[i].to_bits(), t64_ip[i].to_bits());
        assert!((t64[i] - xs64[i].tanh()).abs() <= 1e-15);
    }

    let mut erf64 = [0.0_f64; 4];
    let mut erf64_ip = xs64;
    let mut erfc64 = [0.0_f64; 4];
    let mut erfc64_ip = xs64;
    erf_f64_into(&xs64, &mut erf64).unwrap();
    erf_f64_in_place(&mut erf64_ip);
    erfc_f64_into(&xs64, &mut erfc64).unwrap();
    erfc_f64_in_place(&mut erfc64_ip);
    assert_eq!(erf64[0], 0.0);
    assert_eq!(erfc64[0], 1.0);
    assert!((erf64[1] - 0.520_499_877_813_046_5_f64).abs() <= 1e-15);
    for i in 0..4 {
        assert_eq!(erf64[i].to_bits(), erf64_ip[i].to_bits());
        assert_eq!(erfc64[i].to_bits(), erfc64_ip[i].to_bits());
        assert!((erf64[i] + erfc64[i] - 1.0).abs() <= 1e-15);
    }

    let xs32 = [0.0_f32, 0.5, -1.0, core::f32::consts::FRAC_PI_2];
    let mut s32 = [0.0_f32; 4];
    let mut c32 = [0.0_f32; 4];
    let mut sc_s32 = [0.0_f32; 4];
    let mut sc_c32 = [0.0_f32; 4];
    sin_f32_into(&xs32, &mut s32).unwrap();
    cos_f32_into(&xs32, &mut c32).unwrap();
    sincos_f32_into(&xs32, &mut sc_s32, &mut sc_c32).unwrap();
    let mut s32_ip = xs32;
    let mut c32_ip = xs32;
    sin_f32_in_place(&mut s32_ip);
    cos_f32_in_place(&mut c32_ip);
    for i in 0..4 {
        assert_eq!(s32[i].to_bits(), s32_ip[i].to_bits());
        assert_eq!(c32[i].to_bits(), c32_ip[i].to_bits());
        assert_eq!(s32[i].to_bits(), sc_s32[i].to_bits());
        assert_eq!(c32[i].to_bits(), sc_c32[i].to_bits());
        assert!((s32[i] - xs32[i].sin()).abs() <= 1e-6);
        assert!((c32[i] - xs32[i].cos()).abs() <= 1e-6);
    }

    let mut t32 = [0.0_f32; 4];
    let mut t32_ip = xs32;
    tanh_f32_into(&xs32, &mut t32).unwrap();
    tanh_f32_in_place(&mut t32_ip);
    for i in 0..4 {
        assert_eq!(t32[i].to_bits(), t32_ip[i].to_bits());
        assert!((t32[i] - xs32[i].tanh()).abs() <= 1e-6);
    }

    let mut erf32 = [0.0_f32; 4];
    let mut erf32_ip = xs32;
    let mut erfc32 = [0.0_f32; 4];
    let mut erfc32_ip = xs32;
    erf_f32_into(&xs32, &mut erf32).unwrap();
    erf_f32_in_place(&mut erf32_ip);
    erfc_f32_into(&xs32, &mut erfc32).unwrap();
    erfc_f32_in_place(&mut erfc32_ip);
    assert_eq!(erf32[0], 0.0);
    assert_eq!(erfc32[0], 1.0);
    assert!((erf32[1] - 0.520_499_9_f32).abs() <= 1e-6);
    for i in 0..4 {
        assert_eq!(erf32[i].to_bits(), erf32_ip[i].to_bits());
        assert_eq!(erfc32[i].to_bits(), erfc32_ip[i].to_bits());
        assert!((erf32[i] + erfc32[i] - 1.0).abs() <= 1e-6);
    }

    assert_eq!(
        sincos_f64_into(&xs64, &mut sc_s64[..2], &mut sc_c64),
        Err(VmlError::LengthMismatch {
            src_len: 4,
            dst_len: 2,
        })
    );
    assert_eq!(
        sincos_f32_into(&xs32, &mut sc_s32, &mut sc_c32[..3]),
        Err(VmlError::LengthMismatch {
            src_len: 4,
            dst_len: 3,
        })
    );
}

#[cfg(feature = "vml")]
#[test]
fn facade_issue57_vml_namespaced_powi() {
    use linearspan::vml::{
        VmlError, powi_f32, powi_f64, powi_scalar_f32_in_place, powi_scalar_f32_into,
        powi_scalar_f64_in_place, powi_scalar_f64_into,
    };

    assert_eq!(powi_f64(f64::NAN, 0).to_bits(), 1.0_f64.to_bits());
    assert_eq!(powi_f64(2.0, -1074).to_bits(), 1_u64);
    assert_eq!(powi_f64(-1.0, i32::MIN).to_bits(), 1.0_f64.to_bits());
    assert_eq!(powi_f32(f32::NAN, 0).to_bits(), 1.0_f32.to_bits());
    assert_eq!(powi_f32(2.0, -149).to_bits(), 1_u32);
    assert_eq!(powi_f32(-1.0, i32::MIN).to_bits(), 1.0_f32.to_bits());

    let xs64 = [-2.0_f64, -0.5, 0.25, 1.5, 2.0];
    let mut d64 = [0.0_f64; 5];
    let mut ip64 = xs64;
    for exp in [i32::MIN, -2, -1, 0, 1, 2, 3, 5] {
        powi_scalar_f64_into(&xs64, exp, &mut d64).unwrap();
        ip64.copy_from_slice(&xs64);
        powi_scalar_f64_in_place(&mut ip64, exp);
        for i in 0..xs64.len() {
            let s = powi_f64(xs64[i], exp);
            assert_eq!(d64[i].to_bits(), s.to_bits());
            assert_eq!(ip64[i].to_bits(), s.to_bits());
        }
    }

    let xs32 = [-2.0_f32, -0.5, 0.25, 1.5, 2.0];
    let mut d32 = [0.0_f32; 5];
    let mut ip32 = xs32;
    for exp in [i32::MIN, -2, -1, 0, 1, 2, 3, 5] {
        powi_scalar_f32_into(&xs32, exp, &mut d32).unwrap();
        ip32.copy_from_slice(&xs32);
        powi_scalar_f32_in_place(&mut ip32, exp);
        for i in 0..xs32.len() {
            let s = powi_f32(xs32[i], exp);
            assert_eq!(d32[i].to_bits(), s.to_bits());
            assert_eq!(ip32[i].to_bits(), s.to_bits());
        }
    }

    assert_eq!(
        powi_scalar_f64_into(&xs64, 2, &mut d64[..3]),
        Err(VmlError::LengthMismatch {
            src_len: 5,
            dst_len: 3,
        })
    );
    assert_eq!(
        powi_scalar_f32_into(&xs32, -2, &mut d32[..2]),
        Err(VmlError::LengthMismatch {
            src_len: 5,
            dst_len: 2,
        })
    );
}

#[cfg(feature = "dense")]
#[test]
fn facade_issue62_projector_append_and_certified_mgs2() {
    use linearspan::{
        CertifiedMgs2Projector, IndicatorSubspace, Mat, Mgs2ColStatus, WeightedOrthogonalProjector,
        Workspace,
    };

    let dim = 6;
    let block_ids = [0_usize, 0, 0, 1, 1, 1];
    let weights = [1.0, 2.0, 1.5, 1.0, 2.5, 1.25];
    let c0 = [1.0, -1.0, 0.5, 2.0, -0.5, 1.0];
    let c1 = [0.25, 1.5, -2.0, 0.5, 1.0, -1.5];
    let y = [3.0, -1.0, 2.0, 4.0, -2.0, 1.5];

    let ind = IndicatorSubspace::Partition {
        block_ids: &block_ids,
        num_blocks: 2,
    };
    let basis = Mat::from_fn(dim, 2, |i, j| if j == 0 { c0[i] } else { c1[i] });
    let batch =
        WeightedOrthogonalProjector::build(dim, ind, Some(&weights), basis.as_ref(), None).unwrap();

    let mut inc =
        WeightedOrthogonalProjector::with_capacity(dim, ind, Some(&weights), 2, None).unwrap();
    assert_eq!(inc.capacity_cols(), 2);
    assert_eq!(inc.basis_rank(), 0);
    assert_eq!(inc.tolerance().to_bits(), 1e-18_f64.to_bits());

    let ws_bytes = WeightedOrthogonalProjector::append_col_workspace_bytes(dim, 2).unwrap();
    let mut ws = Workspace::with_capacity_bytes(ws_bytes).unwrap();
    assert!(inc.append_col_in_place(&c0, &mut ws).unwrap());
    assert!(inc.append_col_in_place(&c1, &mut ws).unwrap());
    assert_eq!(inc.basis_rank(), batch.basis_rank());

    let y_batch = batch.project(&y).unwrap();
    let y_inc = inc.project(&y).unwrap();
    for (&a, &b) in y_inc.as_slice().iter().zip(y_batch.as_slice()) {
        assert_eq!(a.to_bits(), b.to_bits());
    }

    inc.reset();
    assert_eq!(inc.basis_rank(), 0);
    assert_eq!(inc.capacity_cols(), 2);
    assert!(inc.append_col_in_place_with_frame(&c0, ws.scope()).unwrap());
    assert!(inc.append_col_in_place_with_frame(&c1, ws.scope()).unwrap());
    let y_after_reset = inc.project(&y).unwrap();
    for (&a, &b) in y_after_reset.as_slice().iter().zip(y_batch.as_slice()) {
        assert_eq!(a.to_bits(), b.to_bits());
    }

    let cert_batch =
        CertifiedMgs2Projector::build(dim, Some(&weights), basis.as_ref(), None).unwrap();
    let mut cert = CertifiedMgs2Projector::with_capacity(dim, Some(&weights), 2, None).unwrap();
    let cert_ws_bytes = CertifiedMgs2Projector::append_col_workspace_bytes(dim, 2).unwrap();
    let mut cert_ws = Workspace::with_capacity_bytes(cert_ws_bytes).unwrap();
    let s0 = cert.append_col_in_place(&c0, &mut cert_ws).unwrap();
    let s1 = cert.append_col_in_place(&c1, &mut cert_ws).unwrap();
    assert!(matches!(s0, Mgs2ColStatus::Accepted { basis_col: 0, .. }));
    assert!(matches!(s1, Mgs2ColStatus::Accepted { basis_col: 1, .. }));
    assert_eq!(cert.basis_rank(), cert_batch.basis_rank());
    assert!(cert.orthogonality_defect() < 1e-14);
    assert!(cert.r_inv_norm_bound().is_finite() && cert.r_inv_norm_bound() > 0.0);
    assert_eq!(cert.row_leverage_sq().len(), dim);

    let (yc, delta) = cert.project_certified(&y).unwrap();
    let (yc_batch, delta_batch) = cert_batch.project_certified(&y).unwrap();
    for i in 0..dim {
        assert_eq!(yc[i].to_bits(), yc_batch[i].to_bits());
        assert_eq!(delta[i].to_bits(), delta_batch[i].to_bits());
        assert!(delta[i].is_finite() && delta[i] >= 0.0 && delta[i] < 1e-12);
    }

    cert.reset();
    assert_eq!(cert.basis_rank(), 0);
    let s_zero = cert.append_col_in_place(&[0.0; 6], &mut cert_ws).unwrap();
    assert!(matches!(s_zero, Mgs2ColStatus::RankDeficient { .. }));
}
