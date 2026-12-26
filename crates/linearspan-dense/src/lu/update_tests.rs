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

#[test]
#[cfg(not(miri))]
fn outer_wide_panel_and_fringe_determinism_across_thread_counts() {
    use linearspan_core::Col;

    for dominant in [true, false] {
        for n in [255_usize, 256, 257, 768, 773] {
            let mut s = 0x51a7_3c91_9abc_def0_u64 ^ ((n as u64) * 4099) ^ u64::from(dominant);
            let mut next = || -> f64 {
                s = s.wrapping_add(0x9e37_79b9_7f4a_7c15);
                let mut z = s;
                z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
                z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
                z ^= z >> 31;
                2.0 * ((z >> 11) as f64 / ((1_u64 << 53) as f64)) - 1.0
            };
            let mut base = Mat::from_fn(n, n, |_, _| next());
            let a = if dominant {
                for j in 0..n {
                    for i in 0..n {
                        base[(i, j)] /= (2 * n) as f64;
                    }
                    base[(j, j)] += 1.0;
                }
                Mat::from_fn(n, n, |i, j| base[((i * 73 + 19) % n, j)])
            } else {
                let shift = (n as f64).sqrt() + 2.0;
                for i in 0..n {
                    base[(i, i)] += shift;
                }
                base
            };
            let b = Col::from_fn(n, |_| next());

            let lu_seq = Lu::factor_with_par(a.as_ref(), Par::Seq).unwrap();
            let x_seq = lu_seq.solve(b.as_ref()).unwrap();

            // Verify factor_in_place matches factor_with_par bit-for-bit on Par::Seq.
            let mut inpl_seq = a.clone();
            let mut perm_seq = vec![0_usize; n];
            let mut ws_seq = Workspace::new();
            let sign_inpl =
                Lu::factor_in_place(inpl_seq.as_mut(), &mut perm_seq, Par::Seq, &mut ws_seq)
                    .unwrap();
            assert_eq!(perm_seq, lu_seq.row_permutation());
            assert_eq!(sign_inpl.to_bits(), lu_seq.parity_sign().to_bits());
            for (&lhs, &rhs) in inpl_seq
                .as_ref()
                .as_storage_slice()
                .iter()
                .zip(lu_seq.factors().as_storage_slice())
            {
                assert_eq!(lhs.to_bits(), rhs.to_bits());
            }

            // Check relative residual ||Ax - b||_inf / (||A||_inf ||x||_inf + ||b||_inf).
            let mut max_res = 0.0_f64;
            let mut max_b = 0.0_f64;
            let mut max_x = 0.0_f64;
            for i in 0..n {
                max_b = max_b.max(b[i].abs());
                max_x = max_x.max(x_seq[i].abs());
                let mut ax = 0.0_f64;
                for j in 0..n {
                    ax = a[(i, j)].mul_add(x_seq[j], ax);
                }
                max_res = max_res.max((ax - b[i]).abs());
            }
            let scale = (n as f64) * max_x + max_b;
            assert!(
                max_res <= 1e-12 * scale,
                "residual too large for dominant={dominant} n={n}: {max_res} / {scale}"
            );

            // Verify 0-ULP bitwise parity across 1T == 2T == 4T == 8T for both owned and in-place.
            for threads in [2_usize, 4, 8] {
                let par = Par::Threads(threads);
                let lu_par = Lu::factor_with_par(a.as_ref(), par).unwrap();
                assert_eq!(lu_par.row_permutation(), lu_seq.row_permutation());
                assert_eq!(
                    lu_par.parity_sign().to_bits(),
                    lu_seq.parity_sign().to_bits()
                );
                for (&lhs, &rhs) in lu_par
                    .factors()
                    .as_storage_slice()
                    .iter()
                    .zip(lu_seq.factors().as_storage_slice())
                {
                    assert_eq!(lhs.to_bits(), rhs.to_bits());
                }
                let x_par = lu_par.solve(b.as_ref()).unwrap();
                for (&lhs, &rhs) in x_par.as_slice().iter().zip(x_seq.as_slice()) {
                    assert_eq!(lhs.to_bits(), rhs.to_bits());
                }

                let mut inpl = a.clone();
                let mut perm = vec![0_usize; n];
                let mut ws = Workspace::new();
                let sign = Lu::factor_in_place(inpl.as_mut(), &mut perm, par, &mut ws).unwrap();
                assert_eq!(perm, lu_seq.row_permutation());
                assert_eq!(sign.to_bits(), lu_seq.parity_sign().to_bits());
                for (&lhs, &rhs) in inpl
                    .as_ref()
                    .as_storage_slice()
                    .iter()
                    .zip(lu_seq.factors().as_storage_slice())
                {
                    assert_eq!(lhs.to_bits(), rhs.to_bits());
                }
            }
        }
    }
}

#[test]
fn solve_lu_col_major_matches_trsv_and_preserves_signed_zero() {
    use linearspan_blas::{trsv_unit_lower_in_place, trsv_upper_in_place};
    use linearspan_core::Col;

    for n in [1_usize, 2, 3, 4, 5, 7, 13, 48, 49] {
        let a = Mat::from_fn(n, n, |i, j| {
            if i == j {
                3.5 + (i % 5) as f64 * 0.25
            } else {
                (((i * 19 + j * 11 + 3) % 29) as f64 - 14.0) / 128.0
            }
        });
        let lu = Lu::factor_with_par(a.as_ref(), Par::Seq).unwrap();
        let b = Col::from_fn(n, |i| {
            if i % 4 == 0 {
                -0.0
            } else if i % 4 == 1 {
                0.0
            } else {
                ((i * 7 + 1) % 13) as f64 - 6.0
            }
        });

        let mut x_fast = Col::zeros(n);
        lu.solve_into(b.as_ref(), x_fast.as_mut()).unwrap();

        let mut x_with_factor = Col::zeros(n);
        Lu::solve_with_factor_into(
            lu.factors(),
            lu.row_permutation(),
            b.as_ref(),
            x_with_factor.as_mut(),
        )
        .unwrap();

        let mut x_ref = vec![0.0_f64; n];
        for (slot, &src_row) in x_ref.iter_mut().zip(lu.row_permutation()) {
            *slot = b[src_row];
        }
        trsv_unit_lower_in_place(lu.factors(), &mut x_ref).unwrap();
        trsv_upper_in_place(lu.factors(), &mut x_ref).unwrap();

        for i in 0..n {
            assert_eq!(x_fast[i].to_bits(), x_ref[i].to_bits());
            assert_eq!(x_with_factor[i].to_bits(), x_ref[i].to_bits());
        }
    }

    // Singular diagonal in solve_with_factor_into must fail closed with SingularMatrix.
    let mut bad_lu = Mat::<f64>::identity(5, 5);
    bad_lu[(2, 2)] = 0.0;
    let perm = [0, 1, 2, 3, 4];
    let rhs = Col::from_fn(5, |i| (i + 1) as f64);
    let mut out = Col::zeros(5);
    assert!(matches!(
        Lu::solve_with_factor_into(bad_lu.as_ref(), &perm, rhs.as_ref(), out.as_mut()),
        Err(Error::SingularMatrix { .. })
    ));
}

#[test]
fn extreme_scale_pivots_use_exact_division_without_underflow_or_overflow() {
    use linearspan_core::Col;

    for scale in [2.0_f64.powi(-1000), 2.0_f64.powi(1000)] {
        let n = 6;
        let a = Mat::from_fn(n, n, |i, j| {
            if i == j {
                scale
            } else if i > j {
                0.25 * scale
            } else {
                0.125 * scale
            }
        });
        let lu = Lu::factor_with_par(a.as_ref(), Par::Seq).unwrap();
        let b = Col::from_fn(n, |i| {
            let mut sum = 0.0_f64;
            for j in 0..n {
                sum += a[(i, j)];
            }
            sum
        });
        let x = lu.solve(b.as_ref()).unwrap();
        for i in 0..n {
            assert!(
                (x[i] - 1.0).abs() <= 1e-13,
                "extreme scale={scale:e} mismatch at {i}: {}",
                x[i]
            );
        }
    }
}

#[test]
fn pooled_lu_mat_recycling_preserves_parity_clone_errors_and_thread_drop() {
    use linearspan_core::Col;

    // Exercise both `< PARALLEL_STAGE_MIN` (64) and `>= PARALLEL_STAGE_MIN` (384) on cold +
    // recycled TLS buffers across dominant, general, and transposed (non-contiguous) inputs.
    for n in [64_usize, 384] {
        let dom = Mat::from_fn(n, n, |i, j| {
            let p = (j * 7 + 13) % n;
            if i == p {
                (n as f64) * 2.0 + (j % 11) as f64
            } else {
                (((i * 17 + j * 13 + 5) % 29) as f64 - 14.0) / 32.0
            }
        });
        let gen_m = Mat::from_fn(n, n, |i, j| {
            if i == j {
                (n as f64).sqrt() + 2.0
            } else {
                (((i * 23 + j * 7 + 11) % 31) as f64 - 15.0) / 16.0
            }
        });
        let b = Col::from_fn(n, |i| ((i * 5 + 3) % 17) as f64 - 8.0);

        // Cold factor + drop primes TLS cache; second call reuses recycled Mat<f64>.
        let cold_dom = Lu::factor_with_par(dom.as_ref(), Par::Seq).unwrap();
        let ref_dom_bits: Vec<u64> = cold_dom
            .factors()
            .as_storage_slice()
            .iter()
            .map(|v| v.to_bits())
            .collect();
        let ref_dom_perm = cold_dom.row_permutation().to_vec();
        let cloned_dom = cold_dom.clone();
        drop(cold_dom);

        // Recycled path on 1T and 4T must be 0-ULP identical to cold path.
        for par in [Par::Seq, Par::Threads(4)] {
            let warm_dom = Lu::factor_with_par(dom.as_ref(), par).unwrap();
            assert_eq!(warm_dom.row_permutation(), ref_dom_perm.as_slice());
            for (&got, &want) in warm_dom
                .factors()
                .as_storage_slice()
                .iter()
                .zip(&ref_dom_bits)
            {
                assert_eq!(got.to_bits(), want);
            }
            drop(warm_dom);
        }

        // Cloned instance remains completely independent after recycling & overwriting cache.
        let x_clone = cloned_dom.solve(b.as_ref()).unwrap();
        let warm_gen = Lu::factor_with_par(gen_m.as_ref(), Par::Threads(4)).unwrap();
        let cold_gen_seq = Lu::factor_with_par(gen_m.as_ref(), Par::Seq).unwrap();
        assert_eq!(warm_gen.row_permutation(), cold_gen_seq.row_permutation());
        for (&lhs, &rhs) in warm_gen
            .factors()
            .as_storage_slice()
            .iter()
            .zip(cold_gen_seq.factors().as_storage_slice())
        {
            assert_eq!(lhs.to_bits(), rhs.to_bits());
        }
        let x_clone_after = cloned_dom.solve(b.as_ref()).unwrap();
        for i in 0..n {
            assert_eq!(x_clone[i].to_bits(), x_clone_after[i].to_bits());
        }

        // Non-contiguous (transposed) input on recycled buffer.
        drop(warm_gen);
        let warm_t = Lu::factor_with_par(gen_m.as_ref().transpose(), Par::Seq).unwrap();
        let x_t = warm_t.solve(b.as_ref()).unwrap();
        assert!(x_t.as_slice().iter().all(|v| v.is_finite()));

        // Non-finite general input on recycled buffer preserves exact first-bad-entry index.
        drop(warm_t);
        let mut bad = gen_m.clone();
        bad[(3, 5)] = f64::NAN;
        let err = Lu::factor_with_par(bad.as_ref(), Par::Threads(4)).unwrap_err();
        assert!(matches!(err, Error::NonFiniteInput { index, .. } if index == 5 * n + 3));

        // Cross-thread send + drop on a fresh worker thread (exercises TLS teardown safely).
        let handle = std::thread::spawn(move || {
            let x_moved = cloned_dom.solve(b.as_ref()).unwrap();
            assert_eq!(x_moved.len(), n);
            drop(cloned_dom);
        });
        handle.join().unwrap();
    }
}
