#[cfg(not(miri))]
use linearspan_core::{Error, MatMut, Workspace};
use linearspan_core::{Mat, Par};

#[cfg(not(miri))]
use super::update::update_trailing;
use super::{LU_NB, Lu};

#[test]
fn pivot_pairs_preserve_cancellation_swaps_and_signed_zero() {
    // A cyclic shift makes the second pivot swap rows. The first pair
    // covers both signs of zero and a cancellation on the second row.
    let n = LU_NB / 2 + 3;
    let row = |i| (i + 1) % n;
    let mut a = Mat::from_fn(n, n, |i, j| f64::from(i == row(j)));
    a[(row(1), 0)] = 0.25;
    a[(row(2), 0)] = -0.125;
    a[(row(2), 1)] = 0.125;
    for (j, (x, y)) in [(0.25, 0.0625), (-0.0, 0.125), (0.0, -0.0), (0.25, 0.125)]
        .into_iter()
        .enumerate()
    {
        a[(row(0), j + 3)] = x;
        a[(row(1), j + 3)] = y;
        a[(row(2), j + 3)] = -0.0;
    }
    let mut perm = vec![0; n];
    assert!(
        super::ordering::predict(a.try_as_col_major_slice().unwrap(), &mut perm, Par::Seq)
            .is_some()
    );
    let verified = Lu::factor_with_par(a.as_ref(), Par::Seq).unwrap();
    let sign = Lu::factor_in_place(
        a.as_mut(),
        &mut perm,
        Par::Seq,
        &mut linearspan_core::Workspace::new(),
    )
    .unwrap();
    assert_eq!(verified.parity_sign(), sign);
    assert_eq!(verified.row_permutation(), perm);
    for factors in [verified.factors(), a.as_ref()] {
        for (j, expected) in [0.03125_f64, -0.015625, -0.0, 0.0234375]
            .into_iter()
            .enumerate()
        {
            assert_eq!(factors[(2, j + 3)].to_bits(), expected.to_bits());
        }
        assert_eq!(factors[(1, 3)].to_bits(), 0.0_f64.to_bits());
        assert_eq!(factors[(1, 5)].to_bits(), (-0.0_f64).to_bits());
    }
}

#[test]
fn failed_second_pivot_leaves_the_first_update_complete() {
    let n = LU_NB / 2 + 3;
    let mut a = Mat::<f64>::identity(n, n);
    a[(1, 0)] = 2.;
    a[(0, 1)] = 1.;
    a[(1, 1)] = 2.;
    a[(1, n - 1)] = 3.;
    a[(0, n - 1)] = 2.;
    let mut perm = vec![0; n];
    let error = Lu::factor_in_place(
        a.as_mut(),
        &mut perm,
        Par::Seq,
        &mut linearspan_core::Workspace::new(),
    )
    .unwrap_err();
    assert!(
        matches!(error, linearspan_core::Error::SingularMatrix { detail } if detail.ends_with("column 1"))
    );
    assert_eq!(a[(1, 0)], 0.5);
    assert_eq!(a[(0, n - 1)], 3.);
    assert_eq!(a[(1, n - 1)], 0.5);
}

#[test]
fn grouped_updates_reproduce_fused_pivots_and_signed_zero() {
    // Keep every solved coefficient in the first group nonzero. A
    // separately rounded first product here would lose exactly 2^-54.
    let n = 2 * LU_NB + 19;
    let mut a = Mat::from_fn(n, n, |i, j| {
        if i == j {
            1.0
        } else if i < LU_NB && j < LU_NB {
            0.0009765625
        } else {
            0.0
        }
    });
    let delta = 2.0_f64.powi(-27);
    a[(1, 0)] = 1.0 - delta;
    a[(0, LU_NB - 1)] = 1.0 + delta;
    a[(1, LU_NB - 1)] = 1.0 + f64::EPSILON;
    let lu = Lu::factor_with_par(a.as_ref(), Par::Seq).unwrap();
    assert_eq!(lu.factors()[(1, LU_NB - 1)], f64::EPSILON + delta * delta);

    let mut a = Mat::<f64>::identity(n, n);
    a[(2, LU_NB - 2)] = -0.0;
    let lu = Lu::factor_with_par(a.as_ref(), Par::Seq).unwrap();
    assert_eq!(lu.factors()[(2, LU_NB - 2)].to_bits(), (-0.0_f64).to_bits());
}

#[test]
#[cfg(not(miri))]
fn parallel_columns_preserve_permutation_factors_and_padding() {
    let n = 5 * LU_NB + 19;
    let a = Mat::from_fn(n, n, |i, j| {
        let x = ((i * 31 + j * 71 + i * j) % 97) as f64 - 48.0;
        if (i + 103) % n == j { 15.0 } else { x / 1024.0 }
    });
    let lu = Lu::factor_with_par(a.as_ref(), Par::Seq).unwrap();
    let mut data = vec![f64::NAN; (n + 1) * n];
    let mut perm = vec![0; n];
    let mut ws = Workspace::new();
    for t in [2, 3, 4, usize::MAX] {
        // A compact input distributes the swaps on both sides of the
        // panel. A padded view below replays those same swaps in order.
        let compact = Lu::factor_with_par(a.as_ref(), Par::Threads(t)).unwrap();
        assert_eq!(compact.parity_sign(), lu.parity_sign());
        assert_eq!(compact.row_permutation(), lu.row_permutation());
        let mut out = MatMut::from_strided_slice_mut(&mut data, n, n, 1, n + 1).unwrap();
        out.copy_from(a.as_ref()).unwrap();
        let sign =
            Lu::factor_in_place(out.reborrow_mut(), &mut perm, Par::Threads(t), &mut ws).unwrap();
        assert_eq!(sign, lu.parity_sign());
        assert_eq!(perm, lu.row_permutation());
        for j in 0..n {
            for i in 0..n {
                let bits = lu.factors()[(i, j)].to_bits();
                assert_eq!(out[(i, j)].to_bits(), bits);
                assert_eq!(compact.factors()[(i, j)].to_bits(), bits);
            }
        }
        assert!(data.chunks_exact(n + 1).all(|col| col[n].is_nan()));
    }
}

#[test]
#[cfg(not(miri))]
fn subnormal_rounding_can_invalidate_a_dominant_permutation() {
    let n = 2 * LU_NB;
    let row = |i: usize| (i + 1) % n;
    let mut a = Mat::from_fn(n, n, |i, j| if i == row(j) { 1. } else { 0. });
    // Every column is strictly dominant after permutation. In units of
    // the least subnormal each of three entries rounds from 0.6 to 1.
    // Their three later updates take the predicted pivot from 3 to 0.
    for j in 1..=3 {
        a[(row(j), 0)] = -0.3;
        a[(row(4), j)] = 0.6;
    }
    a[(row(0), 4)] = f64::from_bits(2);
    a[(row(4), 4)] = f64::from_bits(3);

    let mut perm = vec![0; n];
    assert_eq!(
        super::ordering::predict(a.try_as_col_major_slice().unwrap(), &mut perm, Par::Seq),
        Some(-1.)
    );
    let mut trial = Mat::from_fn(n, n, |i, j| a[(perm[i], j)]);
    assert!(matches!(
        super::lu_factor_in_place_validated::<true>(
            trial.as_mut(),
            &mut perm,
            Par::Seq,
            &mut Workspace::new()
        ),
        Err(Error::NumericalInstability { .. })
    ));
    let expected = Lu::factor_in_place(
        a.clone().as_mut(),
        &mut perm,
        Par::Seq,
        &mut Workspace::new(),
    )
    .unwrap_err();
    assert!(matches!(expected, Error::SingularMatrix { .. }));
    assert_eq!(
        Lu::factor_with_par(a.as_ref(), Par::Threads(4)).unwrap_err(),
        expected
    );
    a[(row(n - 1), n - 1)] = f64::NAN;
    assert_eq!(
        Lu::factor(a.as_ref()).unwrap_err(),
        Error::NonFiniteInput {
            name: "a".to_owned(),
            index: n * (n - 1),
        }
    );
}

#[test]
#[cfg(not(miri))]
fn lookahead_keeps_global_pivot_offsets_and_error_precedence() {
    let n = 9 * LU_NB + 1;
    let mut a = Mat::<f64>::identity(n, n);
    a[(LU_NB, LU_NB)] = 0.;
    let run = |a: &Mat<f64>, p| Lu::factor_with_par(a.as_ref(), p).unwrap_err();
    let singular = run(&a, Par::Seq);
    assert!(matches!(&singular, Error::SingularMatrix { detail }
        if detail.ends_with(&format!("column {LU_NB}"))));
    assert_eq!(run(&a, Par::Threads(4)), singular);

    // The first slab can see that zero pivot before the last slab
    // discovers overflow solving U. The current solve must win.
    a[(1, 0)] = -1.;
    a[(0, n - 1)] = f64::MAX;
    a[(1, n - 1)] = f64::MAX;
    let overflow = run(&a, Par::Seq);
    assert!(matches!(overflow, Error::NumericalInstability { .. }));
    assert_eq!(run(&a, Par::Threads(4)), overflow);
}

#[test]
#[cfg(not(miri))]
fn slab_failure_order_and_offsets_match_full_width() {
    let rem = 397;
    let n = LU_NB + rem;
    let mut a = Mat::<f64>::identity(n, n);
    a[(LU_NB + 3, LU_NB + 155)] = f64::INFINITY;
    a[(LU_NB, n - 1)] = f64::NAN;
    for with_solve_overflow in [false, true] {
        if with_solve_overflow {
            a[(1, 0)] = -1.0;
            a[(0, n - 1)] = f64::MAX;
            a[(1, n - 1)] = f64::MAX;
        }
        let mut reference = a.clone();
        let expected = update_trailing::<false>(
            reference.as_mut(),
            LU_NB,
            LU_NB,
            Par::Seq,
            &mut Workspace::new(),
        );
        if with_solve_overflow {
            assert!(matches!(expected, Err(Error::NumericalInstability { .. })));
        } else {
            assert_eq!(
                expected,
                Err(Error::NonFiniteInput {
                    name: "c".to_owned(),
                    index: 155 * rem + 3
                })
            );
        }
        for t in [2, 3, 4] {
            let mut work = a.clone();
            let actual = update_trailing::<false>(
                work.as_mut(),
                LU_NB,
                LU_NB,
                Par::Threads(t),
                &mut Workspace::new(),
            );
            assert_eq!(actual, expected);
        }
    }
}

#[test]
fn overflowing_upper_entry_precedes_later_zero_pivot() {
    let n = LU_NB + 31;
    let mut a = Mat::<f64>::identity(n, n);
    a[(1, 0)] = -1.0;
    a[(0, LU_NB - 1)] = f64::MAX;
    a[(1, LU_NB - 1)] = f64::MAX;
    a[(2, 2)] = 0.0;
    assert!(matches!(
        Lu::factor_with_par(a.as_ref(), Par::Seq),
        Err(linearspan_core::Error::NumericalInstability { detail })
            if detail == "LU produced non-finite U entry in row 1"
    ));
}

#[test]
#[cfg(not(miri))]
fn full_tiles_match_the_first_dot_and_signed_zero_on_a_slab_fringe() {
    // A full slab uses four-row tiles. Appending a single column sends
    // the sequential solve through GEMV and only the last parallel slab
    // through that same fallback. Both must agree on all output bits.
    for rem in [384, 385] {
        let n = LU_NB + rem;
        let mut a = Mat::from_fn(n, n, |i, j| {
            if i == j {
                1.0
            } else if i > j && i < LU_NB {
                0.03125
            } else {
                0.0
            }
        });
        let d = 2.0_f64.powi(-27);
        a[(1, 0)] = 1.0 - d;
        a[(0, LU_NB)] = 1.0 + d;
        a[(1, LU_NB)] = 1.0 + f64::EPSILON;
        a[(0, LU_NB + 1)] = -0.0;
        a[(1, LU_NB + 1)] = -0.0;
        let reference = Lu::factor_with_par(a.as_ref(), Par::Seq).unwrap();
        let factors = reference.factors();
        assert_eq!(factors[(1, LU_NB)], f64::EPSILON);
        assert_eq!(factors[(1, LU_NB + 1)].to_bits(), (-0.0_f64).to_bits());
        let mut ws = Workspace::new();
        let mut perm = vec![0; n];
        Lu::factor_in_place(a.as_mut(), &mut perm, Par::Threads(4), &mut ws).unwrap();
        assert_eq!(perm, reference.row_permutation());
        for j in 0..n {
            for i in 0..n {
                assert_eq!(a[(i, j)].to_bits(), factors[(i, j)].to_bits());
            }
        }
    }
}

#[test]
fn input_copy_reports_the_first_bad_column_major_offset() {
    let n = LU_NB + 5;
    let mut a = Mat::<f64>::identity(n, n);
    a[(0, n - 1)] = f64::NAN;
    a[(n - 1, 1)] = f64::NEG_INFINITY;
    for m in [a.as_ref(), a.as_ref().transpose()] {
        let expected = if m.is_col_major() { 2 * n - 1 } else { n - 1 };
        assert!(matches!(Lu::factor_with_par(m,Par::Seq),
            Err(linearspan_core::Error::NonFiniteInput {name,index})
            if name=="a" && index==expected
        ));
    }
}

#[test]
#[cfg(not(miri))]
fn short_predictions_leave_failed_columns_to_the_input_validator() {
    for n in [LU_NB / 2 - 1, LU_NB / 2, LU_NB / 2 + 1, 32] {
        let mut a = Mat::from_fn(n, n, |i, j| f64::from(i == (j + 1) % n));
        let mut order = vec![usize::MAX; n];
        let plan = |m: &Mat<f64>, order: &mut [usize]| {
            super::ordering::predict(m.try_as_col_major_slice().unwrap(), order, Par::Seq)
        };
        assert_eq!(plan(&a, &mut order).is_some(), n >= LU_NB / 2);
        let owned = Lu::factor(a.as_ref()).unwrap();
        for (j, &row) in owned.row_permutation().iter().enumerate() {
            assert_eq!(row, (j + 1) % n);
        }

        // Column one ties. The untouched suffix can still contain
        // plausible row indices from a previous successful trial.
        a[(0, 1)] = 1.;
        order.copy_from_slice(owned.row_permutation());
        assert!(plan(&a, &mut order).is_none());
        if n >= LU_NB / 2 {
            assert_eq!(order[1], usize::MAX);
            assert_eq!(&order[2..], &owned.row_permutation()[2..]);
        }
        let fallback = Lu::factor(a.as_ref()).unwrap();
        let mut immediate = a.clone();
        let sign = Lu::factor_in_place(
            immediate.as_mut(),
            &mut order,
            Par::Seq,
            &mut Workspace::new(),
        )
        .unwrap();
        assert_eq!(fallback.row_permutation(), order);
        assert_eq!(fallback.parity_sign(), sign);
        assert_eq!(
            fallback.factors().as_storage_slice(),
            immediate.as_ref().as_storage_slice()
        );

        a[(3, n - 1)] = f64::NAN;
        assert_eq!(
            Lu::factor(a.as_ref()).unwrap_err(),
            Error::NonFiniteInput {
                name: "a".to_owned(),
                index: n * (n - 1) + 3,
            }
        );
    }
}

#[test]
#[cfg(not(miri))]
fn deferred_columns_match_immediate_pivoting_at_a_partial_panel() {
    // One final column after four full groups forces a partial panel
    // into the last group. The cyclic shift moves every pivot.
    let n = 16 * LU_NB + 1;
    let a = Mat::from_fn(n, n, |i, j| {
        if (j + 17) % n == i {
            1.
        } else {
            let v = (i * 17 + j * 23 + i * j) % 101;
            (v as f64 - 50.) / (128 * n) as f64
        }
    });
    let mut immediate = a.clone();
    let mut perm = vec![0; n];
    let sign = Lu::factor_in_place(
        immediate.as_mut(),
        &mut perm,
        Par::Seq,
        &mut Workspace::new(),
    )
    .unwrap();
    let grouped = Lu::factor_with_par(a.as_ref(), Par::Seq).unwrap();
    assert_eq!(grouped.row_permutation(), perm);
    assert_eq!(grouped.parity_sign(), sign);
    for (&actual, &expected) in grouped
        .factors()
        .as_storage_slice()
        .iter()
        .zip(immediate.as_ref().as_storage_slice())
    {
        assert_eq!(actual.to_bits(), expected.to_bits());
    }
}

#[test]
#[cfg(not(miri))]
fn late_group_replays_a_disputed_dominant_order() {
    let n = 16 * LU_NB + 1;
    let start = 8 * LU_NB;
    let row = |j| (j + 1) % n;
    let mut a = Mat::from_fn(n, n, |i, j| f64::from(i == row(j)));
    for j in start + 1..=start + 3 {
        a[(row(j), start)] = -0.3;
        a[(row(start + 4), j)] = 0.6;
    }
    a[(row(start), start + 4)] = f64::from_bits(2);
    a[(row(start + 4), start + 4)] = f64::from_bits(3);
    let mut perm = vec![0; n];
    assert!(
        super::ordering::predict(a.try_as_col_major_slice().unwrap(), &mut perm, Par::Seq)
            .is_some()
    );
    let err = Lu::factor_with_par(a.as_ref(), Par::Seq).unwrap_err();
    let expected =
        Lu::factor_in_place(a.as_mut(), &mut perm, Par::Seq, &mut Workspace::new()).unwrap_err();
    assert!(matches!(expected, Error::SingularMatrix { .. }));
    assert_eq!(err, expected);
}
