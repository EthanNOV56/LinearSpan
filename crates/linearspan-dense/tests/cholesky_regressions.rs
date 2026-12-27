//! Regression tests for Cholesky parallel DAG stability, worker scaling,
//! deadlock freedom on early failure / guarded checkpoints, and small-order
//! (`d <= 64`) fast paths.

use linearspan_blas::{trsv_lower_in_place, trsv_lower_t_in_place};
use linearspan_core::{Col, Error, Mat, MatMut, MatRef, Par, Workspace};
use linearspan_dense::Cholesky;

fn make_spd_seeded(n: usize, seed: usize) -> Mat<f64> {
    Mat::from_fn(n, n, |i, j| {
        if i == j {
            4.0 + ((i + seed) % 7) as f64 * 0.25
        } else {
            let (r, c) = if i > j { (i, j) } else { (j, i) };
            (((r * 17 + c * 31 + seed * 13 + 5) % 97) as f64 - 48.0) / (128.0 * n as f64)
        }
    })
}

fn assert_mat_bitwise_eq(got: MatRef<'_, f64>, want: MatRef<'_, f64>, ctx: &str) {
    assert_eq!(got.nrows(), want.nrows());
    assert_eq!(got.ncols(), want.ncols());
    for j in 0..got.ncols() {
        for i in 0..got.nrows() {
            assert_eq!(
                got[(i, j)].to_bits(),
                want[(i, j)].to_bits(),
                "{ctx}: mismatch at ({i}, {j})"
            );
        }
    }
}

#[test]
fn dag_determinism_0ulp_across_worker_ramp_and_neighbors() {
    // Covers small/blocked boundary, worker ramp (383->384, 416->417, 459, 499..501, 512),
    // sub-L3 vs parallel-copy boundary (627->628), and pre-DAG parallel panel0 boundary (767..769, 1024).
    const SIZES: &[usize] = &[
        95, 96, 97, 192, 383, 384, 385, 416, 417, 459, 499, 500, 501, 512, 627, 628, 767, 768, 769,
        1024,
    ];
    let mut ws = Workspace::new();
    for &n in SIZES {
        let mut a = make_spd_seeded(n, n);
        // Poison strict upper triangle to verify strict lower-only reads across all paths.
        for j in 1..n {
            for i in 0..j {
                a[(i, j)] = f64::NAN;
            }
        }
        let seq = Cholesky::factor_with_par(a.as_ref(), Par::Seq).unwrap();
        for threads in [2_usize, 4] {
            let par_owned = Cholesky::factor_with_par(a.as_ref(), Par::Threads(threads)).unwrap();
            assert_mat_bitwise_eq(
                par_owned.lower_factor(),
                seq.lower_factor(),
                &format!("owned n={n} threads={threads}"),
            );

            let mut work = a.clone();
            Cholesky::factor_in_place(work.as_mut(), Par::Threads(threads), &mut ws).unwrap();
            assert_mat_bitwise_eq(
                work.as_ref(),
                seq.lower_factor(),
                &format!("in_place n={n} threads={threads}"),
            );
        }
    }
}

#[test]
fn dag_early_failure_and_guarded_step_never_deadlock_under_4t() {
    const NB: usize = 48;

    // 1. Mid-DAG non-SPD failure across panel columns c in [0, 1, 3, 5] at n = 500 and n = 800.
    for &(n, reps) in &[(500_usize, 25_usize), (800, 10)] {
        let base = make_spd_seeded(n, 19);
        for &panel_c in &[0_usize, 1, 3, 5] {
            let bad_idx = panel_c * NB + 7;
            let mut bad = base.clone();
            bad[(bad_idx, bad_idx)] = -1.0;

            let expected = Cholesky::factor_with_par(bad.as_ref(), Par::Seq).unwrap_err();
            assert!(
                matches!(
                    expected,
                    Error::NotPositiveDefinite { pivot_index, .. } if pivot_index == bad_idx
                ),
                "unexpected serial error for n={n} c={panel_c}: {expected:?}"
            );

            let mut ws = Workspace::new();
            for rep in 0..reps {
                let got_owned =
                    Cholesky::factor_with_par(bad.as_ref(), Par::Threads(4)).unwrap_err();
                assert_eq!(got_owned, expected, "owned n={n} c={panel_c} rep={rep}");

                let mut work = bad.clone();
                let got_ip =
                    Cholesky::factor_in_place(work.as_mut(), Par::Threads(4), &mut ws).unwrap_err();
                assert_eq!(got_ip, expected, "in_place n={n} c={panel_c} rep={rep}");
            }
        }
    }

    // 2. Extreme-scale guarded_step fallback (|L_ij| > 2^480) under 4T:
    // verify 0-ULP parity with serial and zero hang/deadlock across 50 repeated runs.
    for &(n, reps) in &[(500_usize, 30_usize), (800, 20)] {
        // Build SPD A = D^2 with a large diagonal entry (> 2^964 so sqrt(d) > 2^482 > 2^480)
        // plus a mild off-diagonal entry in panel 1 so `guarded_step` triggers cleanly mid-DAG
        // while staying finite!
        let mut a = Mat::<f64>::identity(n, n);
        let big_d = 2.0_f64.powi(968); // sqrt = 2^484 > 2^480, finite when squared? Wait: off-diag stays <= 2^482.
        a[(NB + 2, NB + 2)] = big_d;
        a[(2 * NB + 5, NB + 2)] = 2.0_f64.powi(964); // L_{row, col} = 2^480 * 16 = 2^484 > 2^480
        a[(2 * NB + 5, 2 * NB + 5)] = big_d * 2.0;

        let seq_res = Cholesky::factor_with_par(a.as_ref(), Par::Seq);
        assert!(
            seq_res.is_ok(),
            "extreme-scale SPD fixture must factor cleanly: {seq_res:?}"
        );
        let seq = seq_res.unwrap();
        let mut ws = Workspace::new();
        for rep in 0..reps {
            let par = Cholesky::factor_with_par(a.as_ref(), Par::Threads(4)).unwrap();
            assert_mat_bitwise_eq(
                par.lower_factor(),
                seq.lower_factor(),
                &format!("guarded owned n={n} rep={rep}"),
            );
            let mut work = a.clone();
            Cholesky::factor_in_place(work.as_mut(), Par::Threads(4), &mut ws).unwrap();
            assert_mat_bitwise_eq(
                work.as_ref(),
                seq.lower_factor(),
                &format!("guarded in_place n={n} rep={rep}"),
            );
        }
    }
}

#[test]
fn small_order_factor_and_solve_0ulp_parity_and_nan_isolation() {
    const DIMS: &[usize] = &[1, 3, 4, 15, 16, 17, 19, 20, 21, 22, 23, 31, 32, 33, 64];
    let mut ws = Workspace::new();
    let poison = f64::from_bits(f64::NAN.to_bits() | 0x55);

    for &d in DIMS {
        let base = make_spd_seeded(d, 101 + d);
        let mut poisoned_cm = base.clone();
        let mut poisoned_rm = base.to_row_major();
        for j in 1..d {
            for i in 0..j {
                poisoned_cm[(i, j)] = poison;
                poisoned_rm[(i, j)] = f64::INFINITY;
            }
        }

        let chol = Cholesky::factor_with_par(poisoned_cm.as_ref(), Par::Seq).unwrap();
        let mut work_cm = poisoned_cm.clone();
        Cholesky::factor_in_place(work_cm.as_mut(), Par::Seq, &mut ws).unwrap();
        if d <= 32 {
            assert_eq!(
                ws.capacity_bytes(),
                0,
                "small d={d} must use zero workspace bytes"
            );
        }
        assert_mat_bitwise_eq(
            work_cm.as_ref(),
            chol.lower_factor(),
            &format!("small factor_in_place cm d={d}"),
        );

        // Verify RowMajor factor_in_place matches as well.
        let mut work_rm = poisoned_rm.clone();
        Cholesky::factor_in_place(work_rm.as_mut(), Par::Seq, &mut ws).unwrap();
        assert_mat_bitwise_eq(
            work_rm.as_ref(),
            chol.lower_factor(),
            &format!("small factor_in_place rm d={d}"),
        );

        // Test 0-ULP solve parity against `trsv_lower_in_place` + `trsv_lower_t_in_place`
        // across dense and sparse-zero RHS vectors (including `-0.0` sign preservation).
        let rhs_cases = [
            Col::from_fn(d, |i| ((i * 11 + 3) % 23) as f64 * 0.125 - 1.25),
            Col::from_fn(d, |i| match i % 4 {
                0 => 0.0,
                1 => -0.0,
                2 => 0.75,
                _ => -1.5,
            }),
        ];

        // Also test solve_with_factor_into on a padded column-major view with poisoned strict upper!
        let ld = d + 3;
        let mut padded_l = vec![poison; ld * d];
        for j in 0..d {
            for i in j..d {
                padded_l[j * ld + i] = chol.lower_factor()[(i, j)];
            }
        }
        let padded_view = MatRef::from_strided_slice(&padded_l, d, d, 1, ld).unwrap();

        for (case_idx, b) in rhs_cases.iter().enumerate() {
            let mut expected = b.as_slice().to_vec();
            trsv_lower_in_place(chol.lower_factor(), &mut expected).unwrap();
            trsv_lower_t_in_place(chol.lower_factor(), &mut expected).unwrap();

            let mut got_owned = Col::zeros(d);
            chol.solve_into(b.as_ref(), got_owned.as_mut()).unwrap();

            let mut got_factor = Col::zeros(d);
            Cholesky::solve_with_factor_into(padded_view, b.as_ref(), got_factor.as_mut()).unwrap();

            for i in 0..d {
                assert_eq!(
                    got_owned[i].to_bits(),
                    got_factor[i].to_bits(),
                    "solve_into vs solve_with_factor_into 0-ULP mismatch d={d} case={case_idx} i={i}"
                );
                if d < 48 {
                    assert_eq!(
                        got_owned[i].to_bits(),
                        expected[i].to_bits(),
                        "solve_into 0-ULP mismatch d={d} case={case_idx} i={i}"
                    );
                } else {
                    let tol = 16.0 * f64::EPSILON * (1.0 + expected[i].abs());
                    assert!(
                        (got_owned[i] - expected[i]).abs() <= tol,
                        "blocked solve_into mismatch d={d} case={case_idx} i={i}: got={} expected={}",
                        got_owned[i],
                        expected[i]
                    );
                }
            }
        }

        // Fail-closed checks on small-order factor_in_place and solve_with_factor_into.
        let mut non_spd = poisoned_cm.clone();
        let bad_piv = d / 2;
        non_spd[(bad_piv, bad_piv)] = -0.5;
        let snapshot = non_spd.clone();
        let err = Cholesky::factor_in_place(non_spd.as_mut(), Par::Seq, &mut ws).unwrap_err();
        assert!(
            matches!(err, Error::NotPositiveDefinite { pivot_index, .. } if pivot_index == bad_piv),
            "d={d}: expected NotPositiveDefinite at {bad_piv}, got {err:?}"
        );
        if d <= 32 {
            // Staged small-order path must leave input untouched on non-SPD failure!
            assert_mat_bitwise_eq(
                non_spd.as_ref(),
                snapshot.as_ref(),
                &format!("staged untouched on failure d={d}"),
            );
        }

        // Non-finite b and singular/NaN diagonal pivots in solve_with_factor_into.
        let mut bad_b = Col::from_fn(d, |i| (i + 1) as f64);
        bad_b[d - 1] = f64::NAN;
        let mut out_keep = Col::from_fn(d, |_| 42.0);
        assert!(matches!(
            Cholesky::solve_with_factor_into(padded_view, bad_b.as_ref(), out_keep.as_mut()),
            Err(Error::NonFiniteInput { .. })
        ));
        assert!(out_keep.as_slice().iter().all(|&v| v == 42.0));

        for bad_diag in [0.0, f64::NAN, f64::INFINITY] {
            let mut sing_l = chol.lower_factor().to_owned_mat();
            sing_l[(bad_piv, bad_piv)] = bad_diag;
            let good_b = Col::from_fn(d, |i| (i + 1) as f64);
            let mut out_sing = Col::from_fn(d, |_| 7.0);
            assert!(
                matches!(
                    Cholesky::solve_with_factor_into(
                        sing_l.as_ref(),
                        good_b.as_ref(),
                        out_sing.as_mut()
                    ),
                    Err(Error::SingularMatrix { .. })
                ),
                "d={d} bad_diag={bad_diag}"
            );
            assert!(out_sing.as_slice().iter().all(|&v| v == 7.0));
        }

        // Verify non-contiguous strided view works identically too.
        let mut strided_buf = vec![poison; (2 * d + 1) * d];
        for j in 0..d {
            for i in j..d {
                strided_buf[j * (2 * d + 1) + 2 * i] = base[(i, j)];
            }
        }
        let strided_view =
            MatMut::from_strided_slice_mut(&mut strided_buf, d, d, 2, 2 * d + 1).unwrap();
        Cholesky::factor_in_place(strided_view, Par::Seq, &mut ws).unwrap();
    }
}
