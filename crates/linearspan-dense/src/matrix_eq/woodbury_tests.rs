use super::woodbury_update;
use crate::pow2_f64;
use linearspan_core::{Error, Mat};

fn square(entries: [f64; 4]) -> Mat<f64> {
    Mat::from_row_major_slice(&entries, 2, 2).unwrap()
}

fn close(x: f64, reference: f64) {
    assert!(
        (x - reference).abs() <= reference.abs() * 1e-13,
        "{x:e} vs {reference:e}"
    );
}

#[test]
fn same_and_mixed_scales_preserve_both_inverse_directions() {
    let eye = Mat::identity(2, 2);
    for p in [12, 25, 53, 54, 600, 1023] {
        let t = pow2_f64(p);
        for s in [t, 1., 0., 1. / t] {
            let u = square([t, 0., 0., s]);
            let x = woodbury_update(eye.as_ref(), u.as_ref(), eye.as_ref(), eye.as_ref()).unwrap();
            close(x[(0, 0)], 1. / (1. + t));
            close(x[(1, 1)], 1. / (1. + s));
            assert_eq!((x[(0, 1)], x[(1, 0)]), (0., 0.));
        }
    }
}

#[test]
fn accurate_constraints_win_over_cancelling_equations() {
    let eye = Mat::identity(2, 2);
    let v = square([1., 0., 1., 2.]);
    for p in [54, 200, 900] {
        let t = pow2_f64(p);
        let u = square([t, 0., 0., 1.]);
        for trans in [false, true] {
            let (u, v) = if trans {
                (v.as_ref().transpose(), u.as_ref().transpose())
            } else {
                (u.as_ref(), v.as_ref())
            };
            let x = woodbury_update(eye.as_ref(), u, eye.as_ref(), v).unwrap();
            let x = if trans {
                x.as_ref().transpose()
            } else {
                x.as_ref()
            };
            close(x[(0, 0)], 1. / (1. + t));
            assert_eq!(x[(0, 1)], 0.);
            close(x[(1, 0)], -1. / (1. + t) / 3.);
            close(x[(1, 1)], 1. / 3.);
        }
    }
}

#[test]
fn dense_update_recovers_small_nondiagonal_inverse() {
    let b = square([1., 1., 2., 3.]);
    let d = square([1., 1., 1., -1.]);
    let v = square([1., 2., 1., -1.]);
    for p in [54, 300, 900] {
        let t = pow2_f64(p);
        let u = square([t, t, t, -t]);
        // U = t D, hence X = inv(inv(B) + t V). Divide by t before taking the determinant.
        let (a, c, e, f) = (1. + 3. / t, 2. - 1. / t, 1. - 2. / t, -1. + 1. / t);
        let det = a * f - c * e;
        let x = woodbury_update(b.as_ref(), u.as_ref(), d.as_ref(), v.as_ref()).unwrap();
        close(x[(0, 0)], f / det / t);
        close(x[(0, 1)], -c / det / t);
        close(x[(1, 0)], -e / det / t);
        close(x[(1, 1)], a / det / t);
    }
}

#[test]
fn capacitance_retains_the_unrounded_product() {
    let eye = Mat::identity(2, 2);
    let e = pow2_f64(-40);
    let u = square([1. + e, 0., 0., 1.]);
    let v = square([e - 1., 0., 0., 1.]);
    let x = woodbury_update(eye.as_ref(), u.as_ref(), eye.as_ref(), v.as_ref()).unwrap();
    close(x[(0, 0)], 1. / (e * e));
    close(x[(1, 1)], 0.5);
}

#[test]
fn dependent_directions_on_one_coordinate() {
    let b = Mat::identity(3, 3);
    let d = Mat::identity(2, 2);
    for p in [9, 11, 25, 26, 27, 28, 52, 54, 900, 1023] {
        let t = pow2_f64(p);
        let u = Mat::from_row_major_slice(&[t, t, 0., 0., 0., 0.], 3, 2).unwrap();
        for sign in [1., -1.] {
            let v = Mat::from_row_major_slice(&[1., 0., 0., sign, 0., 0.], 2, 3).unwrap();
            let x = woodbury_update(b.as_ref(), u.as_ref(), d.as_ref(), v.as_ref()).unwrap();
            close(x[(0, 0)], if sign < 0. { 1. } else { 0.5 / (0.5 + t) });
            close(x[(1, 1)], 1.);
            close(x[(2, 2)], 1.);
        }
    }
}

#[test]
fn singular_and_unrepresentable_updates_fail_closed() {
    let eye = Mat::identity(2, 2);
    let u = square([-1., 0., 0., 1.]);
    assert!(matches!(
        woodbury_update(eye.as_ref(), u.as_ref(), eye.as_ref(), eye.as_ref()),
        Err(Error::SingularMatrix { .. })
    ));
    let t = pow2_f64(900);
    let u = square([t, 0., 0., 1.]);
    assert!(matches!(
        woodbury_update(eye.as_ref(), u.as_ref(), eye.as_ref(), u.as_ref()),
        Err(Error::NumericalInstability { .. })
    ));
}

#[test]
fn support_solve_must_not_mask_a_singular_capacitance() {
    let eye = Mat::identity(2, 2);
    let d = square([1., 1., 3., 2.]);
    // D = V makes the updated matrix I + U. The first case has a
    // zero column in K, the rest have dependent nonzero columns.
    for u in [
        square([-1., 0., 0., 1.]),
        square([0., 1., 1., 0.]),
        square([-1., 0., pow2_f64(54), 1.]),
    ] {
        for (u, d) in [
            (u.as_ref(), d.as_ref()),
            (u.as_ref().transpose(), d.as_ref().transpose()),
        ] {
            assert!(matches!(
                woodbury_update(eye.as_ref(), u, d, d),
                Err(Error::SingularMatrix { .. })
            ));
        }
    }
}

#[test]
fn compressed_update_needs_an_exact_rank_witness() {
    // The exact update is t - 1 - t = -1, but evaluating the
    // compressed product in binary64 can yield zero instead.
    let b = Mat::identity(2, 2);
    let d = Mat::identity(3, 3);
    let t = pow2_f64(54);
    let u = Mat::from_row_major_slice(&[t, -1., -t, 0., 0., 0.], 2, 3).unwrap();
    let v = Mat::from_row_major_slice(&[1., 0., 1., 0., 1., 0.], 3, 2).unwrap();
    assert!(matches!(
        woodbury_update(b.as_ref(), u.as_ref(), d.as_ref(), v.as_ref()),
        Err(Error::SingularMatrix { .. })
    ));
    let u = Mat::from_row_major_slice(&[t, -0.5, -t, 0., 0., 0.], 2, 3).unwrap();
    let x = woodbury_update(b.as_ref(), u.as_ref(), d.as_ref(), v.as_ref()).unwrap();
    close(x[(0, 0)], 2.);
    close(x[(1, 1)], 1.);
}
