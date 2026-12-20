//! Regressions for the row and column exponents used by equilibrated solves.

use linearspan_blas::{gemm, gemv};
use linearspan_core::{Col, Error, Mat, Par, Workspace};
use linearspan_dense::{
    Cholesky, CholeskyJitterPolicy, ColPivQr, EquilibratedCholesky, EquilibratedLu, SmallQr,
};

#[test]
fn one_rhs_can_span_the_full_binary64_range() {
    let tiny = f64::from_bits(1);
    let cases = [
        ([1., 1.], [1e300, -1e-300]),
        ([1., 1.], [f64::MAX, tiny]),
        ([1., 1.], [f64::MIN_POSITIVE.next_up(), -f64::MAX]),
        ([16., 0.0625], [f64::MAX, -3. * tiny]),
        ([4., 0.25], [f64::MAX, 9. * tiny]),
    ];
    let mut ws = Workspace::new();
    for (d, rhs) in cases {
        let a = Mat::from_fn(2, 2, |i, j| if i == j { d[i] } else { 0. });
        let b = Col::from_slice(&rhs);
        let expected = [b[0] / d[0], b[1] / d[1]];
        let chol = EquilibratedCholesky::factor(a.as_ref()).unwrap();
        let lu = EquilibratedLu::factor(a.as_ref()).unwrap();
        for x in [
            chol.solve(b.as_ref()).unwrap(),
            lu.solve(b.as_ref()).unwrap(),
        ] {
            assert_eq!(x.as_slice(), &expected);
        }
        let block = Mat::from_fn_row_major(2, 3, |i, j| [b[i], 0., -b[i]][j]);
        let mut out = Mat::from_fn_row_major(2, 3, |_, _| f64::NAN);
        for x in [
            chol.solve_mat(block.as_ref()).unwrap(),
            lu.solve_mat(block.as_ref()).unwrap(),
        ] {
            for i in 0..2 {
                assert_eq!(x[(i, 0)], expected[i]);
                assert_eq!(x[(i, 1)], 0.);
                assert_eq!(x[(i, 2)], -expected[i]);
            }
        }
        chol.solve_mat_into(block.as_ref(), out.as_mut(), Par::Seq, &mut ws)
            .unwrap();
        for i in 0..2 {
            assert_eq!(out[(i, 2)], -expected[i]);
        }
        out.as_mut().fill(f64::NAN);
        lu.solve_mat_into(block.as_ref(), out.as_mut(), Par::Seq, &mut ws)
            .unwrap();
        for i in 0..2 {
            assert_eq!(out[(i, 0)], expected[i]);
        }
    }
}

#[test]
fn use_the_available_exponent_before_two_triangular_divisions() {
    let tiny = f64::from_bits(1);
    let a = Mat::from_row_major_slice(&[0.5, 0., 0., 2.], 2, 2).unwrap();
    let b = Col::from_slice(&[f64::MAX / 2., 2. * tiny]);
    let chol = EquilibratedCholesky::factor(a.as_ref()).unwrap();
    let x = chol.solve(b.as_ref()).unwrap();
    assert!((x[0] / f64::MAX - 1.).abs() < 2. * f64::EPSILON);
    assert_eq!(x[1], tiny);
}

#[test]
fn scaling_preserves_the_lowest_set_bit_before_lu_pivoting() {
    // After row scaling the second entry has the smallest magnitude, but
    // the third entry's odd significand sets the tightest bound.
    let tiny = f64::from_bits(1);
    let rhs = [f64::MAX, 4. * tiny, 9. * tiny];
    let a = Mat::from_row_major_slice(&[0., 2., 0., 0., 0., 0.5, 1., 0., 0.], 3, 3).unwrap();
    let eq = EquilibratedLu::factor(a.as_ref()).unwrap();
    let x = eq.solve(Col::from_slice(&rhs).as_ref()).unwrap();
    assert_eq!(x.as_slice(), &[9. * tiny, f64::MAX / 2., 8. * tiny]);
}

#[test]
fn no_common_shift_still_permits_a_solution() {
    let s = f64::from_bits(1);
    // The odd entries cannot both survive row scaling under any common shift.
    // The last component may underflow at the final rounding.
    let d = [1., 4., 4., 4.];
    let a = Mat::from_fn(4, 4, |i, j| if i == j { d[i] } else { 0. });
    let b = Col::from_slice(&[f64::MAX, 4. * s, 9. * s, s]);
    let block = Mat::from_fn(4, 2, |i, _| b[i]);
    let chol = EquilibratedCholesky::factor(a.as_ref()).unwrap();
    let lu = EquilibratedLu::factor(a.as_ref()).unwrap();
    let answer = [f64::MAX, s, 2. * s, 0.];
    for solve in [chol.solve(b.as_ref()), lu.solve(b.as_ref())] {
        assert_eq!(solve.unwrap().as_slice(), &answer);
    }
    for solve in [chol.solve_mat(block.as_ref()), lu.solve_mat(block.as_ref())] {
        let x = solve.unwrap();
        for i in 0..4 {
            assert_eq!(x[(i, 1)], answer[i]);
        }
    }
}

#[test]
fn keep_intermediate_exponents_through_both_triangular_solves() {
    let s = f64::from_bits(1);
    let h = f64::MAX;
    let t = f64::MIN_POSITIVE * 0.5;
    // The equilibrated solution contains s/2. Column scaling restores it
    // to 2^-52. In the second system forward elimination forms -2*MAX.
    for (a, b, x) in [
        (
            [1., 0., 0., 0., 1., t, 0., 1., -t],
            [h, s, 0.],
            [h, 0., f64::EPSILON],
        ),
        (
            [1., 1., 0., 1., -1., 0., 0., 0., 1.],
            [h, -h, s],
            [0., h, s],
        ),
        // The tiny coupling must survive even with a single active RHS row.
        (
            [1., 0., 0., 0., 1., 0., s, 1., t],
            [1.5, 0., 0.],
            [1.5, 0., -3. * f64::EPSILON],
        ),
        // In this connected system the two large terms cancel exactly.
        (
            [1., 0., 0., 0., 1., 0., 1., -1., t],
            [h, h, s],
            [h, h, 2. * f64::EPSILON],
        ),
    ] {
        let a = Mat::from_row_major_slice(&a, 3, 3).unwrap();
        let lu = EquilibratedLu::factor(a.as_ref()).unwrap();
        let col = Col::from_slice(&b);
        let block = Mat::from_fn_row_major(3, 3, |i, j| [b[i], 0., -b[i]][j]);
        assert_eq!(lu.solve(col.as_ref()).unwrap().as_slice(), &x);
        let mut out = Mat::from_fn_row_major(3, 3, |_, _| f64::NAN);
        lu.solve_mat_into(
            block.as_ref(),
            out.as_mut(),
            Par::Seq,
            &mut Workspace::new(),
        )
        .unwrap();
        for i in 0..3 {
            assert_eq!(out[(i, 0)], x[i]);
            assert_eq!(out[(i, 1)], 0.);
            assert_eq!(out[(i, 2)], -x[i]);
        }
    }
    let d = 0.75 * 2_f64.powi(-50);
    let a = Mat::from_row_major_slice(&[1., 0., 0., d], 2, 2).unwrap();
    let b = Col::from_slice(&[h, s]);
    let chol = EquilibratedCholesky::factor(a.as_ref()).unwrap();
    let x = chol.solve(b.as_ref()).unwrap();
    assert_eq!(x[0], h);
    assert!(x[1].to_bits().abs_diff((s / d).to_bits()) <= 2);
}

#[test]
fn equilibration_must_preserve_off_diagonal_bits() {
    // The first row will be divided by 2^1020. The exact solution to
    // A x = (0, 2^1020) is (-t, 2^1020), however small t is.
    let big = 2_f64.powi(1020);
    let edge = 2_f64.powi(-54);
    let a = Mat::from_row_major_slice(&[big, edge, 0., 1.], 2, 2).unwrap();
    let b = Mat::from_row_major_slice(&[0., big], 2, 1).unwrap();
    let x = EquilibratedLu::factor(a.as_ref())
        .unwrap()
        .solve_mat(b.as_ref())
        .unwrap();
    assert_eq!(x[(0, 0)], -edge);
    assert_eq!(x[(1, 0)], big);
    let check = gemm(a.as_ref(), x.as_ref(), Par::Seq).unwrap();
    assert_eq!(check[(0, 0)], 0.);
    assert_eq!(check[(1, 0)], big);

    for t in [f64::from_bits(1), 2_f64.powi(-200), edge.next_up()] {
        let a = Mat::from_row_major_slice(&[big, t, 0., 1.], 2, 2).unwrap();
        assert!(matches!(
            EquilibratedLu::factor(a.as_ref()),
            Err(Error::NumericalInstability { .. })
        ));
    }
}

#[test]
fn rounding_up_to_the_smallest_normal_is_also_lossy() {
    // Halfway between the largest subnormal and the smallest normal.
    let off = (2. * f64::MIN_POSITIVE).next_down();
    assert_eq!(0.5 * off, f64::MIN_POSITIVE);
    let a = Mat::from_row_major_slice(&[2., off, 0., 1.], 2, 2).unwrap();
    assert!(matches!(
        EquilibratedLu::factor(a.as_ref()),
        Err(Error::NumericalInstability { .. })
    ));
    let a = Mat::from_row_major_slice(&[4., off, off, 1.], 2, 2).unwrap();
    assert!(matches!(
        EquilibratedCholesky::factor(a.as_ref()),
        Err(Error::NumericalInstability { .. })
    ));
}

#[test]
fn check_magnitudes_in_both_triangular_passes() {
    // Centering moves the first RHS entry to one. No individual factor
    // is extreme, but the eleventh product falls below 2^-1074.
    for upper in [false, true] {
        let n = 12;
        let t = 2_f64.powi(-100);
        let a = Mat::from_fn(n, n, |i, j| {
            if i == j {
                1.
            } else if if upper { j == i + 1 } else { i == j + 1 } {
                t
            } else {
                0.
            }
        });
        let start = if upper { n - 1 } else { 0 };
        let b = Col::from_fn(n, |i| if i == start { 2_f64.powi(1023) } else { 0. });
        let block = Mat::from_fn_row_major(n, 2, |i, j| [b[i], -b[i]][j]);
        let lu = EquilibratedLu::factor(a.as_ref()).unwrap();
        let x = lu.solve(b.as_ref()).unwrap();
        let y = lu.solve_mat(block.as_ref()).unwrap();
        let end = n - 1 - start;
        assert_eq!(x[end], -2_f64.powi(-77));
        assert_eq!(y[(end, 0)], x[end]);
        assert_eq!(y[(end, 1)], -x[end]);
    }
}

#[test]
fn later_updates_can_hide_an_earlier_loss_in_only_one_column() {
    let n = 13;
    let q = 2_f64.powi(-100);
    let h = 2_f64.powi(1023);
    // L has a chain of eleven small multipliers. U's final column
    // hides all the small intermediate entries except the one already
    // rounded to zero. Checking only the backward result cannot recover it.
    let a = Mat::from_fn(n, n, |i, j| match (i, j) {
        (11, 12) => q,
        (_, 12) => 1.,
        _ if i == j => 1.,
        _ if i == j + 1 && i < 12 => q,
        _ => 0.,
    });
    let f = EquilibratedLu::factor(a.as_ref()).unwrap();
    let b = Mat::from_fn_row_major(n, 4, |i, j| match (j, i) {
        (0, 12) => h,
        (1, 0 | 12) => h,
        (3, 12) => -h,
        _ => 0.,
    });
    let mut x = Mat::from_fn_row_major(n, 4, |_, _| f64::NAN);
    f.solve_mat_into(b.as_ref(), x.as_mut(), Par::Seq, &mut Workspace::new())
        .unwrap();
    assert_eq!(x[(11, 1)], -2_f64.powi(-77));
    for j in 0..4 {
        let rhs = Col::from_fn(n, |i| b[(i, j)]);
        let v = f.solve(rhs.as_ref()).unwrap();
        for i in 0..n {
            assert_eq!(x[(i, j)], v[i]);
        }
    }
}

#[test]
fn diagonal_solve_and_inverse_use_the_original_divisor() {
    let s = f64::from_bits(1);
    for d in [0.5, 0.5037841796875, 0.75, 1.5, f64::MAX] {
        let a = Mat::from_row_major_slice(&[d, f64::NAN, -0., 1.], 2, 2).unwrap();
        let chol = EquilibratedCholesky::factor(a.as_ref()).unwrap();
        let lu_matrix = Mat::from_row_major_slice(&[d, 0., -0., 1.], 2, 2).unwrap();
        let lu = EquilibratedLu::factor(lu_matrix.as_ref()).unwrap();
        let b = Col::from_slice(&[f64::MAX * d.min(1.), s]);
        let block = Mat::from_fn_row_major(2, 2, |i, j| [b[i], -b[i]][j]);
        for x in [chol.solve(b.as_ref()), lu.solve(b.as_ref())] {
            assert_eq!(x.unwrap()[0], b[0] / d);
        }
        for x in [chol.solve_mat(block.as_ref()), lu.solve_mat(block.as_ref())] {
            assert_eq!(x.unwrap()[(0, 1)], -b[0] / d);
        }
        for inv in [chol.inverse(), lu.inverse()] {
            let x = inv.unwrap();
            assert_eq!(x[(0, 0)], 1. / d);
            assert_eq!(x[(0, 1)].to_bits(), x[(1, 0)].to_bits());
        }
        if d < 1. {
            let overflow = Col::from_slice(&[b[0].next_up(), s]);
            for x in [chol.solve(overflow.as_ref()), lu.solve(overflow.as_ref())] {
                assert!(matches!(x, Err(Error::NumericalInstability { .. })));
            }
        }
    }
    // Adding jitter changes the divisors. A zero on the original diagonal
    // must never enter the direct solve.
    let a = Mat::from_row_major_slice(&[1., f64::NAN, 0., 0.], 2, 2).unwrap();
    let f = EquilibratedCholesky::factor_with_policy(
        a.as_ref(),
        CholeskyJitterPolicy::AdaptiveRelative {
            initial_jitter: 0.25,
            growth: 2.,
            max_retries: 2,
        },
    )
    .unwrap();
    let b = Col::from_slice(&[0., 1.]);
    assert_eq!(f.applied_jitter(), 0.25);
    assert_eq!(f.solve(b.as_ref()).unwrap()[1], 4.);
    assert_eq!(f.inverse().unwrap()[(1, 1)], 4.);
}

#[test]
fn invert_a_chain_whose_intermediate_product_underflows() {
    // The first inverse column ends at (-2^-k)^(n-1) * 2^(2r).
    // The product alone would round to zero. For the SPD chain the
    // relative correction is O(n * 2^(-2k)), below half an ulp here.
    for (k, n, r) in [(300, 5, 500), (200, 7, 500), (120, 11, 400), (35, 32, 80)] {
        let t = 2_f64.powi(-k);
        let first = Col::from_fn(n, |i| f64::from(i == 0));
        let sign = if n % 2 == 1 { 1. } else { -1. };
        let expected = sign * 2_f64.powi(2 * r - (n as i32 - 1) * k);
        let lower = Mat::from_fn(n, n, |i, j| match (i, j) {
            (0, 0) => 2_f64.powi(-2 * r),
            _ if i == j => 1.,
            _ if i == j + 1 => t,
            _ => 0.,
        });
        let lu = EquilibratedLu::factor(lower.as_ref()).unwrap();
        let inv = lu.inverse().unwrap();
        let x = lu.solve(first.as_ref()).unwrap();
        assert_eq!(inv[(n - 1, 0)], expected);
        for i in 0..n {
            assert_eq!(inv[(i, 0)], x[i]);
        }

        let e = |i: usize| if i == 0 || i + 1 == n { -r } else { 0 };
        let spd = Mat::from_fn_row_major(n, n, |i, j| match i.abs_diff(j) {
            0 => 2_f64.powi(2 * e(i)),
            1 => 2_f64.powi(e(i) + e(j) - k),
            _ => 0.,
        });
        let chol = EquilibratedCholesky::factor(spd.as_ref()).unwrap();
        let inv = chol.inverse().unwrap();
        let x = chol.solve(first.as_ref()).unwrap();
        assert_eq!(inv[(n - 1, 0)], expected);
        for i in 0..n {
            assert_eq!(inv[(i, 0)], x[i]);
            for j in 0..i {
                assert_eq!(inv[(i, j)].to_bits(), inv[(j, i)].to_bits());
            }
        }
    }
}

#[test]
fn lu_inverse_applies_the_row_permutation_before_unscaling() {
    // A three-cycle distinguishes P from its transpose.
    let a = Mat::from_row_major_slice(&[0., 8., 2., 0., 0., 0.125, 32., 4., 0.], 3, 3).unwrap();
    let lu = EquilibratedLu::factor(a.as_ref()).unwrap();
    assert_eq!(lu.equilibrated_factor().row_permutation(), &[2, 0, 1]);
    let inv = lu.inverse().unwrap();
    let product = gemm(a.as_ref(), inv.as_ref(), Par::Seq).unwrap();
    for j in 0..3 {
        let b = Col::from_fn(3, |i| f64::from(i == j));
        let x = lu.solve(b.as_ref()).unwrap();
        for i in 0..3 {
            assert_eq!(product[(i, j)], b[i]);
            assert_eq!(inv[(i, j)], x[i]);
        }
    }
}

#[test]
fn keep_the_rhs_until_large_terms_cancel_after_a_pivot() {
    // A common exponent can represent all entries exactly, but applying
    // the two updates separately can turn (t - h) + h into zero.
    let t = 2_f64.powi(-20);
    let a = Mat::from_row_major_slice(&[0., 1., 0., 1., 0., 0., 1., -1., t], 3, 3).unwrap();
    let lu = EquilibratedLu::factor(a.as_ref()).unwrap();
    for exponent in [32, 33, 34, 301, 1023] {
        let h = 2_f64.powi(exponent);
        let b = Col::from_slice(&[h, h, t]);
        assert_eq!(lu.solve(b.as_ref()).unwrap().as_slice(), &[h, h, 1.]);
        let block = Mat::from_fn_row_major(3, 3, |i, j| [b[i], 0., -b[i]][j]);
        let x = lu.solve_mat(block.as_ref()).unwrap();
        for j in 0..3 {
            assert_eq!(x[(2, j)], [1., 0., -1.][j]);
        }
    }
}

#[test]
fn shared_factors_can_retry_wide_solves_after_overflow() {
    let n = 129;
    let a = Mat::from_fn(n, n, |i, j| match (i, j) {
        (1, 2) | (2, 1) => 0.5,
        (2, 2) => 1.25,
        _ if i == j => 1.,
        _ => 0.,
    });
    let chol = EquilibratedCholesky::factor(a.as_ref()).unwrap();
    let lu = EquilibratedLu::factor(a.as_ref()).unwrap();
    let bad = Col::from_fn(n, |i| match i {
        0 => f64::from_bits(1),
        1 => f64::MAX,
        2 => -f64::MAX,
        _ => 0.,
    });
    for failed in [chol.solve(bad.as_ref()), lu.solve(bad.as_ref())] {
        assert!(matches!(failed, Err(Error::NumericalInstability { .. })));
    }
    // Concurrent solves reuse one scratch vector per factor. Distinct
    // right-hand sides must never see another caller's partial solution.
    let run = |scale: f64| {
        let b = Col::from_fn(n, |i| match i {
            0 => f64::MAX,
            1 => scale,
            2 => scale * 0.5,
            _ => 0.,
        });
        for x in [chol.solve(b.as_ref()), lu.solve(b.as_ref())] {
            let x = x.unwrap();
            assert_eq!(x[0], f64::MAX);
            assert_eq!(x[1], scale);
            assert!(x.as_slice()[2..].iter().all(|&v| v == 0.));
        }
    };
    std::thread::scope(|scope| {
        for scale in [2_f64.powi(-900), -1., f64::MIN_POSITIVE, 0.25] {
            scope.spawn(move || run(scale));
        }
    });
}

#[cfg(test)]
fn check_qr(rows: &[f64], b: &[f64], expected: &[f64]) {
    let a = Mat::from_row_major_slice(rows, b.len(), expected.len()).unwrap();
    let b = Col::from_slice(b);
    let mut ws = Workspace::new();
    let mut x = Col::zeros(expected.len());
    let small = SmallQr::factor(a.as_ref(), SmallQr::DEFAULT_RANK_TOL).unwrap();
    let pivot = ColPivQr::factor_equilibrated(a.as_ref()).unwrap();
    SmallQr::solve_ls_into(
        a.as_ref(),
        b.as_ref(),
        SmallQr::DEFAULT_RANK_TOL,
        x.as_mut(),
        &mut ws,
    )
    .unwrap();
    for solved in [
        x,
        small.solve_ls(b.as_ref()).unwrap(),
        pivot.solve_ls(b.as_ref()).unwrap(),
    ] {
        assert_eq!(solved.as_slice(), expected);
    }
}

#[test]
fn equilibrated_qr_projects_the_original_columns_for_every_rhs() {
    // In the first case a21/h is rounded to zero. In the second it is
    // representable, but the tail of the Householder vector can round to zero.
    for (h, t) in [
        (2f64.powi(900), 2f64.powi(-200)),
        (2f64.powi(1023), 2f64.powi(-51)),
    ] {
        let a = Mat::from_row_major_slice(&[h, 0., t, t, 0., 0.], 3, 2).unwrap();
        let qr = ColPivQr::factor_equilibrated(a.as_ref()).unwrap();
        // An irreducible residual in the third row hides a unit error in x2.
        let b = Mat::from_fn_row_major(3, 9, |i, j| if i == 1 { t * (j as f64 - 3.) } else { h });
        let expected = Mat::from_fn(2, 9, |i, j| if i == 0 { 1. } else { j as f64 - 4. });
        let mut ws = Workspace::new();
        let mut out = Mat::from_fn_row_major(4, 11, |_, _| 42.);
        assert_eq!(qr.solve_ls_mat(b.as_ref()).unwrap(), expected);
        for pivoted in [true, false] {
            let window = out.as_mut().submatrix_mut(1, 1, 2, 9).unwrap();
            if pivoted {
                qr.solve_ls_mat_into(b.as_ref(), window, Par::Threads(2), &mut ws)
                    .unwrap();
            } else {
                SmallQr::solve_ls_mat_into(a.as_ref(), b.as_ref(), 0., window, &mut ws).unwrap();
            }
            for j in 0..11 {
                for i in 0..4 {
                    let x = if (1..=2).contains(&i) && (1..=9).contains(&j) {
                        expected[(i - 1, j - 1)]
                    } else {
                        42.
                    };
                    assert_eq!(out[(i, j)], x);
                }
            }
            out.as_mut().fill(42.);
        }
    }
}

#[test]
fn equilibrated_qr_keeps_products_outside_binary64_until_projection() {
    let (h, t, b) = (2f64.powi(100), 2f64.powi(-1000), 2f64.powi(1000));
    // Scaling erases the only row where b is nonzero. The least-squares
    // solution is (2tb,-hb)/(h²+2t²). The dominant coefficient is negative.
    check_qr(
        &[h, t, t, 0., 0., t],
        &[0., b, 0.],
        &[2f64.powi(-199), -2f64.powi(900)],
    );
    check_qr(&[h, t], &[0., b], &[2f64.powi(-200)]);
    let (h, t) = (2f64.powi(900), 2f64.powi(-900));
    // The second equation first receives a contribution of 2^-1100.
    let x = 2f64.powi(-200);
    check_qr(&[h, 0., t, t], &[2f64.powi(700), 0.], &[x, -x]);
    let huge = 2f64.powi(1023);
    check_qr(
        &[h, 0., 0., t, t, 0., 0., 0., 3., 0., 0., 4.],
        &[2f64.powi(700), 0., huge, -0.75 * huge],
        &[x, -x, 0.],
    );
}

#[test]
fn equilibrated_qr_keeps_coefficient_tails_through_cancellation() {
    let (h, t) = (2f64.powi(900), 2f64.powi(-200));
    // In exact arithmetic 3*round(1/3) = 1 - 2^-54.
    let u = 1. / 3.;
    check_qr(&[3. * h, 0., t, t * 2f64.powi(-54)], &[h, u * t], &[u, -u]);
    check_qr(
        &[3. * h, 0., 0., 3. * t, t, 0., 0., 0., 1.],
        &[h, t, 1.],
        &[u, 0., 1.],
    );
    // A <1/4 ulp correction to x2 must propagate to x3 before stopping.
    let v = 1. / 15.;
    let d = t * 2f64.powi(-56);
    check_qr(
        &[h, 0., 0., 0., 15. * h, 0., -v * t, t, d],
        &[h, h, d],
        &[1., v, 14. / 15.],
    );
}

#[test]
fn equilibrated_qr_rounds_across_the_range_boundaries() {
    let (h, t) = (2f64.powi(900), 2f64.powi(-200));
    // |x1| = 2^-175/(h-t), just above the midpoint 2^-1075.
    let z = 2f64.powi(-175);
    check_qr(&[h, 1., t, 1.], &[0., z], &[-f64::from_bits(1), z]);
    // The opposite perturbation gives a nonzero x1 that rounds to zero.
    let a = Mat::from_row_major_slice(&[h, 1., -t, 1.], 2, 2).unwrap();
    let b = Col::from_slice(&[0., z]);
    let mut x = Col::zeros(2);
    for result in [
        SmallQr::factor(a.as_ref(), 0.)
            .unwrap()
            .solve_ls(b.as_ref())
            .map(|_| ()),
        SmallQr::solve_ls_into(
            a.as_ref(),
            b.as_ref(),
            0.,
            x.as_mut(),
            &mut Workspace::new(),
        ),
        ColPivQr::factor_equilibrated(a.as_ref())
            .unwrap()
            .solve_ls(b.as_ref())
            .map(|_| ()),
    ] {
        assert!(matches!(result, Err(Error::NumericalInstability { .. })))
    }
    let d = f64::from_bits(0.8125_f64.to_bits() + 7);
    check_qr(
        &[h, 0., t, d],
        &[0., 2f64.powi(1023) * (2. * d.next_down())],
        &[0., f64::MAX],
    );
}

#[test]
fn equilibrated_qr_uses_active_columns_in_pivot_order() {
    let (h, t, d) = (2f64.powi(900), 1.75 * 2f64.powi(-200), 2f64.powi(-30));
    let a = Mat::from_row_major_slice(&[h, 0., 1.5, t, t, 0., 0., 0., d], 3, 3).unwrap();
    let b = Col::from_slice(&[h, 2. * t, 0.]);
    let qr = ColPivQr::factor_equilibrated(a.as_ref()).unwrap();
    assert_eq!(qr.pivot_order(), &[1, 2, 0]);
    assert_eq!(qr.solve_ls(b.as_ref()).unwrap().as_slice(), &[1., 1., 0.]);
    let wide = Mat::from_row_major_slice(&[h, 0., 0., t, t, 0.], 2, 3).unwrap();
    let qr = ColPivQr::factor_equilibrated(wide.as_ref()).unwrap();
    assert_eq!(qr.rank(), 2);
    let b = Col::from_slice(&[h, 2. * t]);
    assert_eq!(qr.solve_ls(b.as_ref()).unwrap().as_slice(), &[1., 1., 0.]);
}

#[test]
fn equilibrated_cholesky_diagonal_triangular_solves_span_extreme_exponents() {
    let mut ws = Workspace::new();

    // Exact issue #11 example: A = diag(2^-600, 2^600), B = diag(2^-300, 2^300) -> I_2 in both directions.
    let a =
        Mat::from_row_major_slice(&[2_f64.powi(-600), 0.0, 0.0, 2_f64.powi(600)], 2, 2).unwrap();
    let b =
        Mat::from_row_major_slice(&[2_f64.powi(-300), 0.0, 0.0, 2_f64.powi(300)], 2, 2).unwrap();
    let eq = EquilibratedCholesky::factor(a.as_ref()).unwrap();
    let ident = Mat::<f64>::identity(2, 2);

    assert_eq!(eq.solve_lower_mat(b.as_ref()).unwrap(), ident);
    assert_eq!(eq.solve_upper_t_mat(b.as_ref()).unwrap(), ident);

    let mut out_l = Mat::from_fn_row_major(2, 2, |_, _| f64::NAN);
    let mut out_u = Mat::from_fn(2, 2, |_, _| f64::INFINITY);
    eq.solve_lower_mat_into(b.as_ref(), out_l.as_mut(), Par::Seq, &mut ws)
        .unwrap();
    eq.solve_upper_t_mat_into(b.as_ref(), out_u.as_mut(), Par::Seq, &mut ws)
        .unwrap();
    assert_eq!(out_l, ident.to_row_major());
    assert_eq!(out_u, ident);

    for j in 0..2 {
        let col = Col::from_fn(2, |i| b[(i, j)]);
        let want = [f64::from(j == 0), f64::from(j == 1)];
        assert_eq!(eq.solve_lower(col.as_ref()).unwrap().as_slice(), &want);
        assert_eq!(eq.solve_upper_t(col.as_ref()).unwrap().as_slice(), &want);
        let mut v_out = Col::from_slice(&[f64::NAN, f64::NAN]);
        eq.solve_lower_into(col.as_ref(), v_out.as_mut()).unwrap();
        assert_eq!(v_out.as_slice(), &want);
        v_out.as_mut_slice().fill(f64::NAN);
        eq.solve_upper_t_into(col.as_ref(), v_out.as_mut()).unwrap();
        assert_eq!(v_out.as_slice(), &want);
    }

    // Odd and subnormal binary exponents (2^-1074 and 2^-1073) normalized through Scaled::sqrt.
    let sub_even = f64::from_bits(1); // 2^-1074 -> sqrt = 2^-537
    let sub_odd = f64::from_bits(2); // 2^-1073 -> sqrt = sqrt(2) * 2^-537
    let a_sub = Mat::from_row_major_slice(&[sub_even, 0.0, 0.0, sub_odd], 2, 2).unwrap();
    let eq_sub = EquilibratedCholesky::factor(a_sub.as_ref()).unwrap();
    let rhs_sub = Col::from_slice(&[2_f64.powi(-537), 2_f64.sqrt() * 2_f64.powi(-537)]);
    let x_l = eq_sub.solve_lower(rhs_sub.as_ref()).unwrap();
    let x_u = eq_sub.solve_upper_t(rhs_sub.as_ref()).unwrap();
    assert_eq!(x_l[0], 1.0);
    assert_eq!(x_u[0], 1.0);
    assert!((x_l[1] - 1.0).abs() <= 2.0 * f64::EPSILON);
    assert!((x_u[1] - 1.0).abs() <= 2.0 * f64::EPSILON);
}

#[test]
fn equilibrated_cholesky_triangular_solves_match_dense_and_compose_to_full_solve() {
    let mut ws = Workspace::new();

    // 1. Non-diagonal SPD parity vs dense Cholesky across small, blocked, and >128 sizes.
    for n in [3_usize, 17, 65, 131] {
        let g = Mat::from_fn(n, n, |i, j| {
            (((i * 7 + j * 13 + 3) % 29) as f64 - 14.0) * 0.03
        });
        let mut a = gemm(g.as_ref(), g.as_ref().transpose(), Par::Seq).unwrap();
        for i in 0..n {
            a[(i, i)] += (n as f64) * 0.2 + 2.0;
        }

        let dense = Cholesky::factor(a.as_ref()).unwrap();
        let eq = EquilibratedCholesky::factor(a.as_ref()).unwrap();

        let b_vec = Col::from_fn(n, |i| ((i as f64) * 0.41).cos() - 0.3);
        let want_l = dense.solve_lower(b_vec.as_ref()).unwrap();
        let want_u = dense.solve_upper_t(b_vec.as_ref()).unwrap();
        let got_l = eq.solve_lower(b_vec.as_ref()).unwrap();
        let got_u = eq.solve_upper_t(b_vec.as_ref()).unwrap();

        let mut into_l = Col::from_fn(n, |_| f64::NAN);
        let mut into_u = Col::from_fn(n, |_| f64::NAN);
        eq.solve_lower_into(b_vec.as_ref(), into_l.as_mut())
            .unwrap();
        eq.solve_upper_t_into(b_vec.as_ref(), into_u.as_mut())
            .unwrap();

        for i in 0..n {
            assert!((got_l[i] - want_l[i]).abs() <= 1e-13);
            assert!((got_u[i] - want_u[i]).abs() <= 1e-13);
            assert_eq!(got_l[i].to_bits(), into_l[i].to_bits());
            assert_eq!(got_u[i].to_bits(), into_u[i].to_bits());
        }

        // Composition solve_upper_t(solve_lower(b)) == solve(b).
        let composed = eq.solve_upper_t(got_l.as_ref()).unwrap();
        let full = eq.solve(b_vec.as_ref()).unwrap();
        for i in 0..n {
            assert!((composed[i] - full[i]).abs() <= 1e-13);
        }

        // Rectangular (nrhs = 5 and nrhs = 2) and padded strided submatrix RHS & output views.
        for nrhs in [2_usize, 5] {
            let mut b_pad = Mat::from_fn_row_major(n + 2, nrhs + 2, |_, _| f64::NAN);
            for j in 0..nrhs {
                for i in 0..n {
                    b_pad[(i + 1, j + 1)] = ((i + 2 * j + 1) as f64 * 0.17).sin();
                }
            }
            let b_sub = b_pad.as_ref().submatrix(1, 1, n, nrhs).unwrap();
            let want_lm = dense.solve_lower_mat(b_sub).unwrap();
            let want_um = dense.solve_upper_t_mat(b_sub).unwrap();

            let got_lm = eq.solve_lower_mat(b_sub).unwrap();
            let got_um = eq.solve_upper_t_mat(b_sub).unwrap();

            let mut out_pad_rm = Mat::from_fn_row_major(n + 2, nrhs + 2, |_, _| 42.0);
            {
                let sub_out = out_pad_rm.as_mut().submatrix_mut(1, 1, n, nrhs).unwrap();
                eq.solve_lower_mat_into(b_sub, sub_out, Par::Seq, &mut ws)
                    .unwrap();
            }
            let mut out_pad_cm = Mat::from_fn(n + 2, nrhs + 2, |_, _| -42.0);
            {
                let sub_out = out_pad_cm.as_mut().submatrix_mut(1, 1, n, nrhs).unwrap();
                eq.solve_upper_t_mat_into(b_sub, sub_out, Par::Seq, &mut ws)
                    .unwrap();
            }

            let comp_mat = eq.solve_upper_t_mat(got_lm.as_ref()).unwrap();
            let full_mat = eq.solve_mat(b_sub).unwrap();
            for j in 0..nrhs {
                for i in 0..n {
                    assert!((got_lm[(i, j)] - want_lm[(i, j)]).abs() <= 1e-13);
                    assert!((got_um[(i, j)] - want_um[(i, j)]).abs() <= 1e-13);
                    assert!((out_pad_rm[(i + 1, j + 1)] - want_lm[(i, j)]).abs() <= 1e-13);
                    assert!((out_pad_cm[(i + 1, j + 1)] - want_um[(i, j)]).abs() <= 1e-13);
                    assert!((comp_mat[(i, j)] - full_mat[(i, j)]).abs() <= 1e-13);
                }
            }
            assert_eq!(out_pad_rm[(0, 0)], 42.0);
            assert_eq!(out_pad_cm[(0, 0)], -42.0);
        }

        // Empty RHS columns (n x 0).
        let empty_rhs = Mat::<f64>::zeros(n, 0);
        let mut empty_out = Mat::<f64>::zeros(n, 0);
        assert_eq!(
            eq.solve_lower_mat(empty_rhs.as_ref()).unwrap().shape(),
            (n, 0)
        );
        assert_eq!(
            eq.solve_upper_t_mat(empty_rhs.as_ref()).unwrap().shape(),
            (n, 0)
        );
        eq.solve_lower_mat_into(empty_rhs.as_ref(), empty_out.as_mut(), Par::Seq, &mut ws)
            .unwrap();
        eq.solve_upper_t_mat_into(empty_rhs.as_ref(), empty_out.as_mut(), Par::Seq, &mut ws)
            .unwrap();
    }

    // 2. Extreme mixed-scale non-diagonal SPD (600+ decades across rows) + wide multi-column RHS.
    // C = [[4, 1, 0], [1, 4, 1], [0, 1, 4]], D^-1 = diag(2^-500, 1, 2^500).
    let d_inv = [2_f64.powi(-500), 1.0, 2_f64.powi(500)];
    let c_base = [[4.0, 1.0, 0.0], [1.0, 4.0, 1.0], [0.0, 1.0, 4.0]];
    let a_ext = Mat::from_fn(3, 3, |i, j| d_inv[i] * c_base[i][j] * d_inv[j]);
    let eq_ext = EquilibratedCholesky::factor(a_ext.as_ref()).unwrap();
    let l_explicit = eq_ext.lower_factor().unwrap();

    // Multi-RHS columns spanning [2^-250, 0.0, 2^250] plus asymmetric scaling checks.
    let b_ext = Mat::from_fn_row_major(3, 3, |i, j| match j {
        0 => d_inv[i] * (i as f64 + 1.0) * 2_f64.powi(-200),
        1 => 0.0,
        _ => d_inv[i] * (3.0 - i as f64) * 2_f64.powi(200),
    });
    let z_ext = eq_ext.solve_lower_mat(b_ext.as_ref()).unwrap();
    let x_comp = eq_ext.solve_upper_t_mat(z_ext.as_ref()).unwrap();
    let x_full = eq_ext.solve_mat(b_ext.as_ref()).unwrap();
    let b_recon = gemm(l_explicit.as_ref(), z_ext.as_ref(), Par::Seq).unwrap();

    for j in 0..3 {
        for i in 0..3 {
            let b_scale = b_ext[(i, j)].abs().max(1e-300);
            if b_ext[(i, j)] == 0.0 {
                assert_eq!(z_ext[(i, j)], 0.0);
                assert_eq!(x_comp[(i, j)], 0.0);
            } else {
                assert!((b_recon[(i, j)] - b_ext[(i, j)]).abs() <= 1e-13 * b_scale);
            }
            let x_scale = x_full[(i, j)].abs().max(1e-300);
            if x_full[(i, j)] == 0.0 {
                assert_eq!(x_comp[(i, j)], 0.0);
            } else {
                assert!((x_comp[(i, j)] - x_full[(i, j)]).abs() <= 1e-13 * x_scale);
            }
        }
    }

    // Exercise wide path on n = 131 > 128 (`ScaledScratch` path) for both orientations.
    let n_wide = 131;
    let a_wide = Mat::from_fn(n_wide, n_wide, |i, j| match i.abs_diff(j) {
        0 => 4.0,
        1 => 1.0,
        _ => 0.0,
    });
    let eq_wide = EquilibratedCholesky::factor(a_wide.as_ref()).unwrap();
    let b_wide = Mat::from_fn_row_major(n_wide, 2, |i, j| {
        if j == 0 {
            if i == 0 {
                2_f64.powi(900)
            } else if i == 1 {
                2_f64.powi(-900)
            } else {
                0.0
            }
        } else {
            (i % 7 + 1) as f64
        }
    });
    let mut z_wide = Mat::from_fn_row_major(n_wide, 2, |_, _| f64::NAN);
    eq_wide
        .solve_lower_mat_into(b_wide.as_ref(), z_wide.as_mut(), Par::Seq, &mut ws)
        .unwrap();
    let mut x_wide = Mat::from_fn_row_major(n_wide, 2, |_, _| f64::NAN);
    eq_wide
        .solve_upper_t_mat_into(z_wide.as_ref(), x_wide.as_mut(), Par::Seq, &mut ws)
        .unwrap();
    let want_wide = eq_wide.solve_mat(b_wide.as_ref()).unwrap();
    for j in 0..2 {
        for i in 0..n_wide {
            let s = want_wide[(i, j)].abs().max(1e-300);
            assert!((x_wide[(i, j)] - want_wide[(i, j)]).abs() <= 1e-12 * s);
        }
    }
}

#[test]
fn equilibrated_cholesky_jittered_and_fail_closed_triangular_solves_preserve_outputs() {
    let mut ws = Workspace::new();

    // 1. Jittered factor on singular diagonal and rank-deficient matrices.
    let a_sing = Mat::from_row_major_slice(&[1.0, f64::NAN, 0.0, 0.0], 2, 2).unwrap();
    let f_jit = EquilibratedCholesky::factor_with_policy(
        a_sing.as_ref(),
        CholeskyJitterPolicy::AdaptiveRelative {
            initial_jitter: 0.25,
            growth: 2.0,
            max_retries: 2,
        },
    )
    .unwrap();
    // Uniform jitter 0.25 shifts C = diag(1.0, 0.0) to diag(1.25, 0.25) -> L = diag(sqrt(1.25), 0.5).
    let b_jit = Col::from_slice(&[3.0, 1.0]);
    let y_jit = f_jit.solve_lower(b_jit.as_ref()).unwrap();
    assert_eq!(y_jit.as_slice(), &[3.0 / 1.25_f64.sqrt(), 2.0]);
    let x_jit = f_jit.solve_upper_t(y_jit.as_ref()).unwrap();
    assert_eq!(x_jit.as_slice(), &[3.0 / 1.25, 4.0]);
    assert_eq!(x_jit, f_jit.solve(b_jit.as_ref()).unwrap());

    let semi = Mat::from_row_major_slice(&[4e-200, 2.0, 2.0, 1e200], 2, 2).unwrap();
    let f_semi = EquilibratedCholesky::factor_with_policy(
        semi.as_ref(),
        CholeskyJitterPolicy::default_adaptive(),
    )
    .unwrap();
    assert!(f_semi.applied_jitter() > 0.0);
    let l_semi = f_semi.lower_factor().unwrap();
    let rhs_semi = Col::from_slice(&[2e-100, 3e100]);
    let z_semi = f_semi.solve_lower(rhs_semi.as_ref()).unwrap();
    let recon_l = gemv(l_semi.as_ref(), z_semi.as_slice()).unwrap();
    assert!((recon_l[0] - rhs_semi[0]).abs() <= 1e-13 * rhs_semi[0].abs());
    assert!((recon_l[1] - rhs_semi[1]).abs() <= 1e-13 * rhs_semi[1].abs());
    let x_semi = f_semi.solve_upper_t(z_semi.as_ref()).unwrap();
    let want_x_semi = f_semi.solve(rhs_semi.as_ref()).unwrap();
    assert!((x_semi[0] - want_x_semi[0]).abs() <= 1e-13 * want_x_semi[0].abs());
    assert!((x_semi[1] - want_x_semi[1]).abs() <= 1e-13 * want_x_semi[1].abs());
    let u_true = Col::from_slice(&[3e100, 2e-100]);
    let rhs_u = gemv(l_semi.as_ref().transpose(), u_true.as_slice()).unwrap();
    let u_semi = f_semi.solve_upper_t(rhs_u.as_ref()).unwrap();
    assert!((u_semi[0] - u_true[0]).abs() <= 1e-13 * u_true[0].abs());
    assert!((u_semi[1] - u_true[1]).abs() <= 1e-13 * u_true[1].abs());
    let recon_u = gemv(l_semi.as_ref().transpose(), u_semi.as_slice()).unwrap();
    assert!((recon_u[0] - rhs_u[0]).abs() <= 1e-13 * rhs_u[0].abs());
    assert!((recon_u[1] - rhs_u[1]).abs() <= 1e-13 * rhs_u[1].abs());

    // 2. Dimension mismatches and non-finite RHS leave destination buffers unmodified.
    let a2 = Mat::from_row_major_slice(&[4.0, 1.0, 1.0, 3.0], 2, 2).unwrap();
    let eq2 = EquilibratedCholesky::factor(a2.as_ref()).unwrap();
    let mut v_out = Col::from_slice(&[99.0, -99.0]);
    let mut m_out = Mat::from_fn_row_major(2, 2, |_, _| 77.0);
    let m_saved = m_out.clone();

    let bad_col = Col::from_slice(&[1.0, 2.0, 3.0]);
    let mut short_out = Col::from_slice(&[55.0]);
    assert!(matches!(
        eq2.solve_lower(bad_col.as_ref()),
        Err(Error::DimensionMismatch {
            expected: 2,
            actual: 3,
            ..
        })
    ));
    assert!(matches!(
        eq2.solve_upper_t(bad_col.as_ref()),
        Err(Error::DimensionMismatch {
            expected: 2,
            actual: 3,
            ..
        })
    ));
    assert!(matches!(
        eq2.solve_lower_into(bad_col.as_ref(), v_out.as_mut()),
        Err(Error::DimensionMismatch {
            expected: 2,
            actual: 3,
            ..
        })
    ));
    assert!(matches!(
        eq2.solve_upper_t_into(bad_col.as_ref(), v_out.as_mut()),
        Err(Error::DimensionMismatch {
            expected: 2,
            actual: 3,
            ..
        })
    ));
    assert!(matches!(
        eq2.solve_lower_into(Col::from_slice(&[1.0, 2.0]).as_ref(), short_out.as_mut()),
        Err(Error::DimensionMismatch {
            expected: 2,
            actual: 1,
            ..
        })
    ));
    assert!(matches!(
        eq2.solve_upper_t_into(Col::from_slice(&[1.0, 2.0]).as_ref(), short_out.as_mut()),
        Err(Error::DimensionMismatch {
            expected: 2,
            actual: 1,
            ..
        })
    ));

    let bad_rows = Mat::<f64>::zeros(3, 2);
    let bad_out_rows = Mat::<f64>::zeros(3, 2);
    let bad_out_cols = Mat::<f64>::zeros(2, 3);
    let good_b = Mat::<f64>::identity(2, 2);
    assert!(matches!(
        eq2.solve_lower_mat(bad_rows.as_ref()),
        Err(Error::DimensionMismatch {
            expected: 2,
            actual: 3,
            ..
        })
    ));
    assert!(matches!(
        eq2.solve_upper_t_mat(bad_rows.as_ref()),
        Err(Error::DimensionMismatch {
            expected: 2,
            actual: 3,
            ..
        })
    ));
    for res in [
        eq2.solve_lower_mat_into(bad_rows.as_ref(), m_out.as_mut(), Par::Seq, &mut ws),
        eq2.solve_upper_t_mat_into(bad_rows.as_ref(), m_out.as_mut(), Par::Seq, &mut ws),
        eq2.solve_lower_mat_into(
            good_b.as_ref(),
            bad_out_rows.clone().as_mut(),
            Par::Seq,
            &mut ws,
        ),
        eq2.solve_upper_t_mat_into(
            good_b.as_ref(),
            bad_out_cols.clone().as_mut(),
            Par::Seq,
            &mut ws,
        ),
    ] {
        assert!(matches!(res, Err(Error::DimensionMismatch { .. })));
    }

    for bad_val in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let nan_col = Col::from_slice(&[1.0, bad_val]);
        let nan_mat = Mat::from_row_major_slice(&[1.0, 2.0, bad_val, 4.0], 2, 2).unwrap();
        assert_eq!(
            eq2.solve_lower_into(nan_col.as_ref(), v_out.as_mut()),
            Err(Error::NonFiniteInput {
                name: "b".into(),
                index: 1
            })
        );
        assert_eq!(
            eq2.solve_upper_t_into(nan_col.as_ref(), v_out.as_mut()),
            Err(Error::NonFiniteInput {
                name: "b".into(),
                index: 1
            })
        );
        assert_eq!(
            eq2.solve_lower_mat_into(nan_mat.as_ref(), m_out.as_mut(), Par::Seq, &mut ws),
            Err(Error::NonFiniteInput {
                name: "b".into(),
                index: 1
            })
        );
        assert_eq!(
            eq2.solve_upper_t_mat_into(nan_mat.as_ref(), m_out.as_mut(), Par::Seq, &mut ws),
            Err(Error::NonFiniteInput {
                name: "b".into(),
                index: 1
            })
        );
    }
    assert_eq!(v_out.as_slice(), &[99.0, -99.0]);
    assert_eq!(m_out, m_saved);

    // 3. Genuine overflow and full-vector underflow fail closed with NumericalInstability
    //    across BOTH Diagonal and Factored regimes (including multi-column RHS where col 0 is valid)
    //    while preserving `out` completely!
    let a_tiny_diag = Mat::from_row_major_slice(&[2_f64.powi(-600), 0.0, 0.0, 1.0], 2, 2).unwrap();
    let a_tiny_fact = Mat::from_row_major_slice(
        &[
            4.0 * 2_f64.powi(-600),
            2_f64.powi(-300),
            2_f64.powi(-300),
            3.0,
        ],
        2,
        2,
    )
    .unwrap();
    let a_huge_diag =
        Mat::from_row_major_slice(&[2_f64.powi(800), 0.0, 0.0, 2_f64.powi(800)], 2, 2).unwrap();
    let a_huge_fact = Mat::from_row_major_slice(
        &[
            4.0 * 2_f64.powi(800),
            2_f64.powi(800),
            2_f64.powi(800),
            3.0 * 2_f64.powi(800),
        ],
        2,
        2,
    )
    .unwrap();

    let b_ovf_col = Col::from_slice(&[2_f64.powi(800), 1.0]);
    let b_ovf_mat = Mat::from_row_major_slice(&[1.0, 2_f64.powi(800), 1.0, 1.0], 2, 2).unwrap();
    for eq in [
        EquilibratedCholesky::factor(a_tiny_diag.as_ref()).unwrap(),
        EquilibratedCholesky::factor(a_tiny_fact.as_ref()).unwrap(),
    ] {
        assert!(matches!(
            eq.solve_lower_into(b_ovf_col.as_ref(), v_out.as_mut()),
            Err(Error::NumericalInstability { .. })
        ));
        assert!(matches!(
            eq.solve_upper_t_into(b_ovf_col.as_ref(), v_out.as_mut()),
            Err(Error::NumericalInstability { .. })
        ));
        assert!(matches!(
            eq.solve_lower_mat_into(b_ovf_mat.as_ref(), m_out.as_mut(), Par::Seq, &mut ws),
            Err(Error::NumericalInstability { .. })
        ));
        assert!(matches!(
            eq.solve_upper_t_mat_into(b_ovf_mat.as_ref(), m_out.as_mut(), Par::Seq, &mut ws),
            Err(Error::NumericalInstability { .. })
        ));
        assert_eq!(v_out.as_slice(), &[99.0, -99.0]);
        assert_eq!(m_out, m_saved);
    }

    let b_udf_col = Col::from_slice(&[2_f64.powi(-800), -2_f64.powi(-800)]);
    let b_udf_mat = Mat::from_row_major_slice(
        &[2_f64.powi(400), 2_f64.powi(-800), 0.0, -2_f64.powi(-800)],
        2,
        2,
    )
    .unwrap();
    for eq in [
        EquilibratedCholesky::factor(a_huge_diag.as_ref()).unwrap(),
        EquilibratedCholesky::factor(a_huge_fact.as_ref()).unwrap(),
    ] {
        assert!(matches!(
            eq.solve_lower_into(b_udf_col.as_ref(), v_out.as_mut()),
            Err(Error::NumericalInstability { .. })
        ));
        assert!(matches!(
            eq.solve_upper_t_into(b_udf_col.as_ref(), v_out.as_mut()),
            Err(Error::NumericalInstability { .. })
        ));
        assert!(matches!(
            eq.solve_lower_mat_into(b_udf_mat.as_ref(), m_out.as_mut(), Par::Seq, &mut ws),
            Err(Error::NumericalInstability { .. })
        ));
        assert!(matches!(
            eq.solve_upper_t_mat_into(b_udf_mat.as_ref(), m_out.as_mut(), Par::Seq, &mut ws),
            Err(Error::NumericalInstability { .. })
        ));
        assert_eq!(v_out.as_slice(), &[99.0, -99.0]);
        assert_eq!(m_out, m_saved);
    }
}

#[test]
fn equilibrated_cholesky_bidiagonal_amplification_overflow_preserves_outputs() {
    // Regression for bidiagonal SPD factor L_C with ordinary-range entries
    // (`L_C[0,0] = 1`, `L_C[i, i-1] = -1`, `L_C[i, i] = 2^-25` for `1 <= i < 20`,
    // `L_C[i, i] = 1` for `i >= 20`) whose `A = L_C * L_C^T` has `diag_exps == [0; n]`
    // and `wide_coefficients == false`, yet `||L_C^{-1}||_inf ~ 2^475`.
    // With `b = [2^570, 0, ...]` (`shift = -570`), forward/backward substitution
    // reaches `2^1045 > f64::MAX` and must fail closed without clobbering `out`.
    let mut ws = Workspace::new();
    let p = 2_f64.powi(-25);

    for n in [20_usize, 130] {
        let a = Mat::from_fn(n, n, |i, j| {
            let (r, c) = (i.max(j), i.min(j));
            if r == c {
                if r == 0 || r >= 20 { 1.0 } else { 1.0 + p * p }
            } else if r == c + 1 && r < 20 {
                if c == 0 { -1.0 } else { -p }
            } else {
                0.0
            }
        });
        let eq = EquilibratedCholesky::factor(a.as_ref()).unwrap();

        let b_low = Col::from_fn(n, |i| if i == 0 { 2_f64.powi(570) } else { 0.0 });
        let b_up = Col::from_fn(n, |i| if i == 19 { 2_f64.powi(570) } else { 0.0 });

        let mut v_out = Col::from_fn(n, |_| 777.0);
        assert!(matches!(
            eq.solve_lower_into(b_low.as_ref(), v_out.as_mut()),
            Err(Error::NumericalInstability { .. })
        ));
        for &val in v_out.iter() {
            assert_eq!(val.to_bits(), 777.0_f64.to_bits());
        }
        assert!(matches!(
            eq.solve_upper_t_into(b_up.as_ref(), v_out.as_mut()),
            Err(Error::NumericalInstability { .. })
        ));
        for &val in v_out.iter() {
            assert_eq!(val.to_bits(), 777.0_f64.to_bits());
        }

        let b_low_mat = Mat::from_fn_row_major(n, 2, |i, j| {
            if j == 0 {
                f64::from(i == n - 1)
            } else if i == 0 {
                2_f64.powi(570)
            } else {
                0.0
            }
        });
        let b_up_mat = Mat::from_fn_row_major(n, 2, |i, j| {
            if j == 0 {
                f64::from(i == 0)
            } else if i == 19 {
                2_f64.powi(570)
            } else {
                0.0
            }
        });
        for row_major_out in [false, true] {
            let mut m_out = if row_major_out {
                Mat::from_fn_row_major(n, 2, |_, _| 777.0)
            } else {
                Mat::from_fn(n, 2, |_, _| 777.0)
            };
            assert!(matches!(
                eq.solve_lower_mat_into(b_low_mat.as_ref(), m_out.as_mut(), Par::Seq, &mut ws),
                Err(Error::NumericalInstability { .. })
            ));
            for j in 0..2 {
                for i in 0..n {
                    assert_eq!(m_out[(i, j)].to_bits(), 777.0_f64.to_bits());
                }
            }
            assert!(matches!(
                eq.solve_upper_t_mat_into(b_up_mat.as_ref(), m_out.as_mut(), Par::Seq, &mut ws),
                Err(Error::NumericalInstability { .. })
            ));
            for j in 0..2 {
                for i in 0..n {
                    assert_eq!(m_out[(i, j)].to_bits(), 777.0_f64.to_bits());
                }
            }
        }

        // Meanwhile a unit RHS on the exact same ill-conditioned factor succeeds accurately (`2^475 < f64::MAX`).
        let e0 = Col::from_fn(n, |i| f64::from(i == 0));
        let y_ok = eq.solve_lower(e0.as_ref()).unwrap();
        assert_eq!(y_ok[19], 2_f64.powi(475));
    }
}
