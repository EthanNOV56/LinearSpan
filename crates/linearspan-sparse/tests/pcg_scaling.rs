//! Regression checks for PCG under independent power-of-two changes of units.
#![allow(
    clippy::unwrap_used,
    reason = "fixed fixtures and expected successful solves"
)]

use linearspan_blas as _;
use linearspan_core::{Error, Workspace, l2_norm};
use linearspan_sparse::{CscMat, pcg_workspace_bytes, spmv_csc};

fn p(e: i32) -> f64 {
    if e < -1022 {
        f64::from_bits(1 << (e + 1074))
    } else {
        f64::from_bits(((1023 + e) as u64) << 52)
    }
}

fn system(a: f64, z: f64, d: f64) -> CscMat {
    CscMat::from_triplets(2, 2, &[(0, 0, a), (1, 0, z), (0, 1, z), (1, 1, d)]).unwrap()
}

#[test]
fn mixed_diagonal_cold_and_warm() {
    for diag in [
        [p(800), p(-800)],
        [f64::MAX, p(-1074)],
        [p(-1073), p(-1074)],
        [p(-1000), p(800)],
    ] {
        let a = system(diag[0], 0.0, diag[1]);
        let mut ws = Workspace::with_capacity_bytes(pcg_workspace_bytes(2).unwrap()).unwrap();
        let mut x = [0.; 2];
        assert_eq!(a.solve_spd_cg_into(&diag, &mut x, 1e-12, 1, &mut ws), Ok(1));
        assert_eq!(x, [1.; 2]);
        assert_eq!(a.solve_spd_cg_into(&diag, &mut x, 1e-12, 0, &mut ws), Ok(0));
        assert_eq!(x, [1.; 2]);
        assert_eq!(
            a.solve_spd_cg_into(&[0.; 2], &mut x, 1e-12, 0, &mut ws),
            Ok(0)
        );
        assert_eq!(x, [0.; 2]);
    }
    let a = system(p(-1000), 0., p(800));
    assert_eq!(
        a.solve_spd_cg(&[p(12), p(-200)], 1e-12, 1).unwrap(),
        [p(1012), p(-1000)]
    );
}

#[test]
fn residual_is_checked_in_original_units() {
    let m = p(800);
    let a = system(1. / m, 0., m);
    let mut ws = Workspace::new();
    // ||D r||/||D b|| is near 2^-800 but ||r||/||b||=1/sqrt(2).
    let mut x = [m, 0.];
    assert!(matches!(
        a.solve_spd_cg_into(&[1., 1.], &mut x, 1e-12, 0, &mut ws),
        Err(Error::ConvergenceFailure { iterations: 0, .. })
    ));
    // ||D r||/||D b|| is near 1/sqrt(2), but ||r||/||b|| < 2^-799.
    x = [0., p(-400)];
    assert_eq!(
        a.solve_spd_cg_into(&[p(-400), p(400)], &mut x, 1e-12, 0, &mut ws),
        Ok(0)
    );
    assert_eq!(x, [0., p(-400)]);
}

#[test]
fn coupled_residual_drift_and_cancellation() {
    let mut ws = Workspace::new();
    for e in [80, 200, 800, 1000, 1023] {
        let m = p(e);
        let a = system(m, 0.5, 1. / m);
        let mut x = [0.; 2];
        assert_eq!(
            a.solve_spd_cg_into(&[0., 0.75], &mut x, 1e-12, 3, &mut ws),
            Ok(2)
        );
        assert_eq!(x, [-0.5, m]);
    }
    let u = f64::EPSILON;
    let m = p(800);
    let a = system((1. + u) * m, 0.5, 1. / m);
    let mut x = [1. - u, -2. * m];
    // The first row has exact residual M u², even though a rounded matvec gives 0.
    assert_eq!(((1. + u) * m).mul_add(x[0], 0.5 * x[1]), -m * u * u);
    assert!(matches!(
        a.solve_spd_cg_into(&[0., -1.5], &mut x, 1e-12, 0, &mut ws),
        Err(Error::ConvergenceFailure { iterations: 0, .. })
    ));
}

#[test]
fn underflow_and_true_overflow() {
    let a = system(p(800), 0., p(800));
    assert!(matches!(
        a.solve_spd_cg(&[p(-275), 0.], 1e-12, 1),
        Err(Error::NumericalInstability { .. })
    ));
    assert_eq!(
        a.solve_spd_cg(&[p(-274), 0.], 1e-12, 1).unwrap(),
        [p(-1074), 0.]
    );
    // A large second entry masks the loss of half a quantum in the
    // first component under the normwise tolerance alone.
    for (d, rhs) in [(p(800), [p(-275), 1.]), (2., [p(-1074), p(-1000)])] {
        assert!(matches!(
            system(d, 0., d).solve_spd_cg(&rhs, 1e-12, 1),
            Err(Error::NumericalInstability { .. })
        ));
    }
    let b = system(p(-1074), 0., 1.);
    assert!(matches!(
        b.solve_spd_cg(&[1., 0.], 1e-12, 1),
        Err(Error::NumericalInstability { .. })
    ));
}

#[test]
fn coupled_tridiagonal_random_changes_of_units() {
    let mut state = 0xC73449u64;
    let mut random = || {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
        state
    };
    for n in [3usize, 8, 16, 32, 64, 128] {
        for _ in 0..80 {
            let k = (0..n)
                .map(|_| (random() % 1048) as i32 - 537)
                .collect::<Vec<_>>();
            let y = (0..n)
                .map(|_| ((random() % 7) as f64 + 1.) / 8.)
                .collect::<Vec<_>>();
            let mut trip = Vec::new();
            let mut b = vec![0.; n];
            for j in 0..n {
                trip.push((j, j, p(2 * k[j] + 2)));
                if j + 1 < n {
                    let z = -p(k[j] + k[j + 1]);
                    trip.push((j, j + 1, z));
                    trip.push((j + 1, j, z));
                }
                let mut rhs = 4. * y[j];
                if j > 0 {
                    rhs -= y[j - 1];
                }
                if j + 1 < n {
                    rhs -= y[j + 1];
                }
                b[j] = rhs * p(k[j]);
            }
            let a = CscMat::from_triplets(n, n, &trip).unwrap();
            let x = a.solve_spd_cg(&b, 1e-12, 100).unwrap();
            let ax = spmv_csc(a.as_view(), &x).unwrap();
            let r = b.iter().zip(ax).map(|(&bi, v)| bi - v).collect::<Vec<_>>();
            let rho = l2_norm(&r) / l2_norm(&b);
            assert!(rho <= 1e-12, "n={n} {rho:e}");
        }
    }
}

#[test]
fn rejects_asymmetric_triangles_before_mutating_the_guess() {
    let mut ws = Workspace::new();
    for d in [2., p(800)] {
        for (lower, upper) in [(0., 0.5), (0.5, 0.), (0.5, 0.5_f64.next_up())] {
            let a = CscMat::from_triplets(
                2,
                2,
                &[(0, 0, d), (1, 0, lower), (0, 1, upper), (1, 1, 1. / d)],
            )
            .unwrap();
            let mut x = [1., 2.];
            assert!(matches!(
                a.solve_spd_cg_into(&[0.; 2], &mut x, 1e-12, 0, &mut ws),
                Err(Error::InvalidInput { .. })
            ));
            assert_eq!(x, [1., 2.]);
        }
    }
    let a = system(p(800), 3., p(-800));
    assert!(matches!(
        a.solve_spd_cg(&[p(400), -p(-400)], 1e-12, 5),
        Err(Error::NotPositiveDefinite { .. })
    ));
}
