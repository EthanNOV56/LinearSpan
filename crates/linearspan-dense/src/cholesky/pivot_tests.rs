use super::{Cholesky, EquilibratedCholesky};
use linearspan_core::{Error, Mat, Par, Workspace, norm::scale_by_pow2_exp};

fn verify(a: &Mat<f64>, expected: Option<f64>) {
    let n = a.nrows();
    let mut ws = Workspace::new();
    let get = |x: &Mat<f64>| x[(n - 1, n - 1)];
    let owned = Cholesky::factor(a.as_ref()).map(|l| l.lower_factor()[(n - 1, n - 1)]);
    let balanced = EquilibratedCholesky::factor(a.as_ref())
        .and_then(|l| l.lower_factor())
        .map(|l| get(&l));
    let mut cm = a.clone();
    let mut rm = a.to_row_major();
    let inplace = Cholesky::factor_in_place(cm.as_mut(), Par::Seq, &mut ws).map(|_| get(&cm));
    let row = Cholesky::factor_in_place(rm.as_mut(), Par::Threads(4), &mut ws).map(|_| get(&rm));
    for result in [owned, balanced, inplace, row] {
        if let Some(d) = expected {
            assert!((result.unwrap() / d - 1.0).abs() <= 4.0 * f64::EPSILON);
        } else {
            assert!(
                matches!(result,Err(Error::NotPositiveDefinite{pivot_index,..}) if pivot_index==n-1),
                "{result:?}"
            );
        }
    }
    if expected.is_some() {
        for j in 0..n {
            for i in 0..j {
                assert_eq!(cm[(i, j)].to_bits(), 0);
                assert_eq!(rm[(i, j)].to_bits(), 0);
            }
        }
    }
}

#[test]
fn minor_sign_survives_layout_scale_and_panel_boundaries() {
    for n in [2, 3, 33, 49, 97] {
        let mut a = Mat::from_fn(n, n, |i, j| {
            if i < j {
                f64::NAN
            } else if (i == j || i == n - 1 && j == 0) && (j == 0 || j == n - 1) {
                2.
            } else {
                f64::from(i == j)
            }
        });
        verify(&a, None);
        if n == 2 {
            continue;
        }
        let at = [0, n / 2, n - 1];
        for e in [0, 400] {
            let shifts = [e, 0, -e];
            for d in [22.0_f64.next_down(), 22., 22.0_f64.next_up()] {
                for (r, &i) in at.iter().enumerate() {
                    for (c, &j) in at[..=r].iter().enumerate() {
                        let entry = if r != c {
                            -11.
                        } else if r == 2 {
                            d
                        } else {
                            22.
                        };
                        a[(i, j)] = scale_by_pow2_exp(entry, shifts[r] + shifts[c]);
                    }
                }
                verify(
                    &a,
                    (d > 22.).then(|| scale_by_pow2_exp((d - 22.).sqrt(), -e)),
                );
            }
        }
    }
}

#[test]
fn a_corrected_diagonal_also_needs_the_mixed_minor() {
    let eps = f64::EPSILON;
    let x = 1. + eps;
    let z = 1. + crate::pow2_f64(-26) + eps;
    let y = 1. + crate::pow2_f64(-25) + 2. * eps;
    for n in [3, 51] {
        let mut a = Mat::identity(n, n);
        let j = n - 2;
        a[(0, 0)] = x;
        a[(j, 0)] = z;
        a[(j, j)] = y;
        a[(j + 1, 0)] = x;
        a[(j + 1, j)] = z;
        a[(j + 1, j + 1)] = 2.;
        verify(&a, Some((2. - x).sqrt()));
        let chol = Cholesky::factor(a.as_ref()).unwrap();
        assert_eq!(chol.lower_factor()[(j + 1, j)], 0.);
        assert!((chol.lower_factor()[(j, j)] / eps - 1.).abs() < 4. * eps);
    }
}

#[test]
fn amplified_roundoff_can_hide_a_singular_pivot_of_ordinary_size() {
    // A=2 B^T B, each row of B is e_i - r e_(i+1).
    for (n, r) in [(3, 65536.), (32, 2.), (52, 2.)] {
        let a = Mat::from_fn(n, n, |i, j| {
            if i == j {
                if i == 0 {
                    2.
                } else if i == n - 1 {
                    2. * r * r
                } else {
                    2. * (1. + r * r)
                }
            } else if i == j + 1 {
                -2. * r
            } else {
                0.
            }
        });
        verify(&a, None);
    }
}

#[test]
fn compact_support_checks_excluded_gradient_in_connected_background() {
    let n = 93;
    let (r, s, t) = (n / 3, 2 * n / 3, n - 1);
    let mut a = Mat::<f64>::identity(n, n);
    for i in 0..n {
        if [r, s, t].contains(&i) {
            continue;
        }
        a[(i.max(r), i.min(r))] = 0.0625;
        a[(i.max(s), i.min(s))] = -0.0625;
    }
    for i in [r, s, t] {
        for j in [r, s, t] {
            if i >= j {
                a[(i, j)] = if i == j { 22. } else { -11. };
            }
        }
    }
    verify(&a, None);
    a[(t, t)] = 22_f64.next_up();
    verify(&a, Some(crate::pow2_f64(-24)));
    a[(t, 0)] = crate::pow2_f64(-23);
    verify(&a, None);
}

#[test]
fn discarded_equilibration_bits_are_reported() {
    let a = Mat::from_row_major_slice(&[f64::MAX, 0., f64::from_bits(1), f64::MAX], 2, 2).unwrap();
    assert!(matches!(
        EquilibratedCholesky::factor(a.as_ref()),
        Err(Error::NumericalInstability { .. })
    ));
}
