//! Integration tests for `RowMajor` `X` `gram_xtx_into` and `gram_xtwx_into` covering
//! odd/unaligned feature dimensions, padded `NaN`-guarded strides, signed weights,
//! `-0.0` / subnormals, bitwise symmetry, and `1T == NT` determinism.

use linearspan_blas::{gram_xtwx_into, gram_xtx_into};
use linearspan_core::{Error, Mat, Par, Workspace};

fn assert_bitwise_symmetric(m: &Mat<f64>) {
    let n = m.nrows();
    assert_eq!(n, m.ncols());
    for j in 0..n {
        for i in (j + 1)..n {
            assert_eq!(
                m[(i, j)].to_bits(),
                m[(j, i)].to_bits(),
                "asymmetry at ({i}, {j})"
            );
        }
    }
}

#[test]
fn row_major_gram_accuracy_symmetry_and_padded_strides() {
    let widths: &[usize] = if cfg!(miri) {
        &[1, 3, 5, 9, 15, 16]
    } else {
        &[1, 3, 4, 7, 8, 19, 20, 21, 63, 64, 65, 127, 128]
    };
    let mut ws = Workspace::new();

    for &n in widths {
        let k = if cfg!(miri) {
            (64_usize).max(16 * n) + 3
        } else {
            (1024_usize).max(16 * n) + 3
        };
        let ld = n + 3;
        let mut x_pad = Mat::from_fn_row_major(k, ld, |t, j| {
            if j >= n {
                f64::NAN
            } else {
                ((t * 17 + j * 23 + 1) % 71) as f64 / 37.0 - 0.9
            }
        });
        x_pad[(0, 0)] = -0.0;
        x_pad[(1, n - 1)] = f64::from_bits(1);
        let x_rm = x_pad.as_ref().submatrix(0, 0, k, n).unwrap();
        let x_cm = x_rm.to_owned_mat();
        let weights: Vec<f64> = (0..k).map(|t| ((t * 5) % 11) as f64 / 4.0 - 1.25).collect();

        let mut g_rm = Mat::from_fn(n, n, |_, _| f64::NAN);
        let mut g_cm = Mat::from_fn(n, n, |_, _| f64::NAN);
        gram_xtx_into(g_rm.as_mut(), x_rm, Par::Seq, &mut ws).unwrap();
        gram_xtx_into(g_cm.as_mut(), x_cm.as_ref(), Par::Seq, &mut ws).unwrap();
        assert_bitwise_symmetric(&g_rm);
        for j in 0..n {
            for i in 0..n {
                let scale = g_cm[(i, j)].abs().max(1.0);
                assert!(
                    (g_rm[(i, j)] - g_cm[(i, j)]).abs() <= 1e-11 * scale,
                    "gram_xtx mismatch n={n} k={k} ({i},{j}): rm={} cm={}",
                    g_rm[(i, j)],
                    g_cm[(i, j)]
                );
            }
        }

        let mut gw_rm = Mat::from_fn_row_major(n, n, |_, _| f64::NAN);
        let mut gw_cm = Mat::from_fn_row_major(n, n, |_, _| f64::NAN);
        gram_xtwx_into(gw_rm.as_mut(), x_rm, &weights, Par::Seq, &mut ws).unwrap();
        gram_xtwx_into(gw_cm.as_mut(), x_cm.as_ref(), &weights, Par::Seq, &mut ws).unwrap();
        assert_bitwise_symmetric(&gw_rm);
        for j in 0..n {
            for i in 0..n {
                let scale = gw_cm[(i, j)].abs().max(1.0);
                assert!(
                    (gw_rm[(i, j)] - gw_cm[(i, j)]).abs() <= 1e-11 * scale,
                    "gram_xtwx mismatch n={n} k={k} ({i},{j}): rm={} cm={}",
                    gw_rm[(i, j)],
                    gw_cm[(i, j)]
                );
            }
        }
    }
}

#[test]
fn row_major_gram_determinism_across_par_modes_and_fail_closed_nonfinite() {
    let mut ws = Workspace::new();
    let shapes: &[(usize, usize)] = if cfg!(miri) {
        &[(5, 83), (16, 259)]
    } else {
        &[(19, 2_051), (20, 2_053), (64, 4_099), (65, 2_083)]
    };

    for &(n, k) in shapes {
        let x = Mat::from_fn_row_major(k, n, |t, j| {
            ((t * 13 + j * 31 + 7) % 101) as f64 / 53.0 - 0.95
        });
        let w: Vec<f64> = (0..k).map(|t| (t % 17) as f64 / 7.0 - 1.1).collect();

        for weighted in [false, true] {
            let mut eval = |par| {
                let mut out = Mat::from_fn(n, n, |_, _| f64::NAN);
                if weighted {
                    gram_xtwx_into(out.as_mut(), x.as_ref(), &w, par, &mut ws).unwrap();
                } else {
                    gram_xtx_into(out.as_mut(), x.as_ref(), par, &mut ws).unwrap();
                }
                assert_bitwise_symmetric(&out);
                out
            };
            let seq = eval(Par::Seq);
            for par in [Par::Auto, Par::Threads(1), Par::Threads(2), Par::Threads(4)] {
                let got = eval(par);
                for j in 0..n {
                    for i in 0..n {
                        assert_eq!(
                            got[(i, j)].to_bits(),
                            seq[(i, j)].to_bits(),
                            "1T!=NT mismatch n={n} k={k} weighted={weighted} par={par:?} at ({i},{j})"
                        );
                    }
                }
            }
        }
    }

    // Non-finite active inputs fail closed without mutating output.
    let (n, k) = if cfg!(miri) { (5, 81) } else { (19, 1_029) };
    let mut x = Mat::from_fn_row_major(k, n, |_, _| 1.0);
    let mut w = vec![1.0; k];
    let mut out = Mat::from_fn(n, n, |_, _| 42.0);
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        w[k - 1] = bad;
        assert!(matches!(
            gram_xtwx_into(out.as_mut(), x.as_ref(), &w, Par::Seq, &mut ws),
            Err(Error::NonFiniteInput { .. })
        ));
        w[k - 1] = 1.0;
        x[(k - 1, n - 1)] = bad;
        assert!(matches!(
            gram_xtx_into(out.as_mut(), x.as_ref(), Par::Seq, &mut ws),
            Err(Error::NonFiniteInput { .. })
        ));
        assert!(matches!(
            gram_xtwx_into(out.as_mut(), x.as_ref(), &w, Par::Seq, &mut ws),
            Err(Error::NonFiniteInput { .. })
        ));
        x[(k - 1, n - 1)] = 1.0;
        assert!(out.as_ref().as_storage_slice().iter().all(|&v| v == 42.0));
    }
}
