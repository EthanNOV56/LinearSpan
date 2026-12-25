//! Regression checks for PCG under independent power-of-two changes of units.
#![allow(
    clippy::unwrap_used,
    reason = "fixed fixtures and expected successful solves"
)]

use linearspan_blas as _;
use linearspan_core::{Error, Workspace, l2_norm};
use linearspan_sparse::{
    CscMat, pcg_op_workspace_bytes, pcg_workspace_bytes, solve_spd_cg_op_into,
    solve_spd_cg_op_unpreconditioned_into, spmv_csc, spmv_csc_into,
};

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

#[test]
fn fused_pcg_odd_sizes_extreme_scales_and_matrix_free_parity() {
    for n in [1_usize, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 33, 65] {
        let mut triplets = Vec::with_capacity(3 * n);
        let mut inv_diag = Vec::with_capacity(n);
        for i in 0..n {
            let d = 5.0 + 0.25 * (i as f64);
            inv_diag.push(d.recip());
            triplets.push((i, i, d));
            if i + 1 < n {
                triplets.push((i, i + 1, -1.0));
                triplets.push((i + 1, i, -1.0));
            }
        }
        let a = CscMat::from_triplets(n, n, &triplets).unwrap();
        let x_true: Vec<f64> = (0..n)
            .map(|i| ((i as f64) * 0.41).sin() + 0.25 * ((i as f64) * 0.19).cos())
            .collect();
        let b = spmv_csc(a.as_view(), &x_true).unwrap();

        let ws_bytes = pcg_workspace_bytes(n)
            .unwrap()
            .max(pcg_op_workspace_bytes(n).unwrap());
        let mut ws = Workspace::with_capacity_bytes(ws_bytes).unwrap();

        let mut x_csc = vec![0.0; n];
        let it_csc = a
            .solve_spd_cg_into(&b, &mut x_csc, 1e-12, 500, &mut ws)
            .unwrap();

        let mut x_op = vec![0.0; n];
        let view = a.as_view();
        let it_op = solve_spd_cg_op_into(
            n,
            |v, av| spmv_csc_into(view, v, av),
            |r, z| {
                for ((zi, &ri), &di) in z.iter_mut().zip(r.iter()).zip(inv_diag.iter()) {
                    *zi = ri * di;
                }
                Ok(())
            },
            &b,
            &mut x_op,
            1e-12,
            500,
            &mut ws,
        )
        .unwrap();
        assert_eq!(it_csc, it_op, "n={n}: CSC vs matrix-free iter mismatch");
        for (i, (&u, &v)) in x_csc.iter().zip(&x_op).enumerate() {
            assert!(
                (u - v).abs() <= 1e-13 * v.abs().max(1.0),
                "n={n} i={i}: CSC vs op mismatch {u:e} vs {v:e}"
            );
        }

        // Unpreconditioned specialized path matches identity-preconditioned path bitwise.
        let mut x_unpre = vec![0.0; n];
        let it_unpre = solve_spd_cg_op_unpreconditioned_into(
            n,
            |v, av| spmv_csc_into(view, v, av),
            &b,
            &mut x_unpre,
            1e-12,
            500,
            &mut ws,
        )
        .unwrap();
        let mut x_id = vec![0.0; n];
        let it_id = solve_spd_cg_op_into(
            n,
            |v, av| spmv_csc_into(view, v, av),
            |r, z| {
                z.copy_from_slice(r);
                Ok(())
            },
            &b,
            &mut x_id,
            1e-12,
            500,
            &mut ws,
        )
        .unwrap();
        assert_eq!(
            it_unpre, it_id,
            "n={n}: unprecond vs identity iter mismatch"
        );
        for (i, (&u, &v)) in x_unpre.iter().zip(&x_id).enumerate() {
            assert_eq!(
                u.to_bits(),
                v.to_bits(),
                "n={n} i={i}: unprecond vs identity bit mismatch"
            );
        }
    }

    // Extreme RHS scales (1e-300, 1e300) on an odd-length (n=17) matrix-free & CSC solve.
    let n = 17_usize;
    let mut triplets = Vec::with_capacity(3 * n);
    let mut inv_diag = Vec::with_capacity(n);
    for i in 0..n {
        let d = 6.0 + 0.1 * (i as f64);
        inv_diag.push(d.recip());
        triplets.push((i, i, d));
        if i + 1 < n {
            triplets.push((i, i + 1, -1.0));
            triplets.push((i + 1, i, -1.0));
        }
    }
    let a = CscMat::from_triplets(n, n, &triplets).unwrap();
    let mut ws = Workspace::new();
    for scale in [1e-300, 1e300] {
        let xt: Vec<f64> = (0..n).map(|i| (i as f64 + 1.0) * scale).collect();
        let b = spmv_csc(a.as_view(), &xt).unwrap();
        let mut x_csc = vec![0.0; n];
        a.solve_spd_cg_into(&b, &mut x_csc, 1e-12, 300, &mut ws)
            .unwrap();
        let mut x_op = vec![0.0; n];
        let view = a.as_view();
        solve_spd_cg_op_into(
            n,
            |v, av| spmv_csc_into(view, v, av),
            |r, z| {
                for ((zi, &ri), &di) in z.iter_mut().zip(r.iter()).zip(inv_diag.iter()) {
                    *zi = ri * di;
                }
                Ok(())
            },
            &b,
            &mut x_op,
            1e-12,
            300,
            &mut ws,
        )
        .unwrap();
        for i in 0..n {
            assert!(((x_csc[i] - xt[i]) / xt[i]).abs() <= 1e-11);
            assert!(((x_op[i] - xt[i]) / xt[i]).abs() <= 1e-11);
        }
    }

    // Fused `of_checked_rhs` catches callback NaN/±Inf even at indices where p[i] == 0.0 / r[i] == 0.0.
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let mut x = [0.0; 5];
        assert!(matches!(
            solve_spd_cg_op_into(
                5,
                |p_in, ap_out| {
                    for (dst, &src) in ap_out.iter_mut().zip(p_in) {
                        *dst = 2.0 * src;
                    }
                    ap_out[4] = bad;
                    Ok(())
                },
                |r_in, z_out| {
                    z_out.copy_from_slice(r_in);
                    Ok(())
                },
                &[1.0, 2.0, 3.0, 4.0, 0.0],
                &mut x,
                1e-12,
                10,
                &mut ws,
            ),
            Err(Error::NumericalInstability { .. })
        ));

        x = [0.0; 5];
        assert!(matches!(
            solve_spd_cg_op_into(
                5,
                |p_in, ap_out| {
                    for (dst, &src) in ap_out.iter_mut().zip(p_in) {
                        *dst = 2.0 * src;
                    }
                    Ok(())
                },
                |r_in, z_out| {
                    z_out.copy_from_slice(r_in);
                    z_out[4] = bad;
                    Ok(())
                },
                &[1.0, 2.0, 3.0, 4.0, 0.0],
                &mut x,
                1e-12,
                10,
                &mut ws,
            ),
            Err(Error::NumericalInstability { .. })
        ));
    }

    // Non-positive diagonal takes precedence over an earlier asymmetry and leaves `x` untouched.
    let mixed_bad = CscMat::from_triplets(
        3,
        3,
        &[
            (0, 0, 2.0),
            (1, 0, 0.5),
            (0, 1, 0.25), // asymmetric at (0, 1)
            (1, 1, 3.0),
            (2, 2, -1.0), // non-positive diagonal at j = 2
        ],
    )
    .unwrap();
    let mut x_untouched = [7.0, 8.0, 9.0];
    assert!(matches!(
        mixed_bad.solve_spd_cg_into(&[1.0, 1.0, 1.0], &mut x_untouched, 1e-12, 10, &mut ws),
        Err(Error::NotPositiveDefinite { pivot_index: 2, .. })
    ));
    assert_eq!(x_untouched, [7.0, 8.0, 9.0]);
}
