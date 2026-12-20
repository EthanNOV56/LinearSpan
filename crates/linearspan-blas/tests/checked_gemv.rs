//! Differential checks of row-major GEMV including the aligned interior,
//! partial end vectors, inactive inputs and late failures.
#![forbid(unsafe_code)]

use linearspan_blas::{gemv, gemv_into, gemv_t, gemv_t_into};
use linearspan_core::{Error, MatRef};

#[test]
fn checked_rows_certify_each_region_before_committing() {
    const M: usize = 15;
    const LD: usize = 264;
    let poison = f64::from_bits(0x7ff8_0000_0000_00ab);
    let tiny = f64::from_bits(1);
    for n in 256..=259 {
        for off in 0..4 {
            let mut buf = vec![poison; M * LD + 8];
            let start = buf.as_ptr().align_offset(32) + off;
            let data = &mut buf[start..];
            for row in data.as_chunks_mut::<LD>().0 {
                row[..n].fill(1.);
            }
            for beta in [0., 1., -0.75] {
                let mut old = [if beta == 0. { poison } else { 3. }; M];
                if beta != 0. {
                    old[M - 1] = -0.;
                }
                let mut x = vec![1.; n];
                let a = MatRef::from_strided_slice(data, M, n, LD, 1).unwrap();
                let mut out = old;
                gemv_into(beta, &mut out, -0.5, a, &x).unwrap();
                assert_eq!(
                    out,
                    old.map(|v| -0.5 * n as f64 + if beta == 0. { 0. } else { beta * v })
                );
                for (i, j) in [
                    (0, 0),
                    (7, 121),
                    (7, 254),
                    (7, n - 1),
                    (11, n - 1),
                    (M - 1, n - 1),
                ] {
                    for bad in [poison, f64::INFINITY, f64::NEG_INFINITY] {
                        data[i * LD + j] = bad;
                        let a = MatRef::from_strided_slice(data, M, n, LD, 1).unwrap();
                        for trans in [false, true] {
                            out = old;
                            let result = if trans {
                                gemv_t_into(beta, &mut out, 1., a.transpose(), &x)
                            } else {
                                gemv_into(beta, &mut out, 1., a, &x)
                            };
                            assert_eq!(
                                result,
                                Err(Error::NonFiniteInput {
                                    name: "a".into(),
                                    index: if trans { i * n + j } else { j * M + i }
                                })
                            );
                            assert_eq!(out.map(f64::to_bits), old.map(f64::to_bits));
                        }
                        x[j] = -0.;
                        gemv_into(beta, &mut out, 1., a, &x).unwrap();
                        assert_eq!(
                            out,
                            old.map(|v| (n - 1) as f64 + if beta == 0. { 0. } else { beta * v })
                        );
                        x[j] = 1.;
                    }
                    data[i * LD + j] = 1.;
                }
                x[..n - 1].fill(0.);
                let last = (M - 1) * LD + n - 1;
                for (bad, alpha) in [(tiny, 0.5), (f64::MAX, 2.)] {
                    data[last] = bad;
                    let a = MatRef::from_strided_slice(data, M, n, LD, 1).unwrap();
                    out = old;
                    assert!(matches!(
                        gemv_into(beta, &mut out, alpha, a, &x),
                        Err(Error::NumericalInstability { .. })
                    ));
                    assert_eq!(out.map(f64::to_bits), old.map(f64::to_bits));
                }
                data[last] = 1.;
            }
        }
    }
}

#[test]
fn gemv_checks_original_indices_and_logical_size() {
    let data = [1.0, f64::NAN, 1.0, 1.0, f64::INFINITY, 2.0];
    let a = MatRef::from_row_major_slice(&data, 3, 2).unwrap();
    for (x, index) in [([1.0; 3], 2), ([1.0, 1.0, -0.0], 3)] {
        assert_eq!(
            gemv_t(a, &x).unwrap_err(),
            Error::NonFiniteInput {
                name: "a".to_owned(),
                index
            }
        );
    }
    let mut y = [-0.0, 1.0, f64::NAN];
    let bits = y.map(f64::to_bits);
    for (alpha, beta, x, name, index) in [
        (f64::NAN, 1.0, [1.0; 2], "alpha", 0),
        (0.0, f64::INFINITY, [1.0; 2], "beta", 0),
        (1.0, 1.0, [1.0, f64::NAN], "x", 1),
        (0.0, 1.0, [1.0; 2], "y", 2),
    ] {
        assert_eq!(
            gemv_into(beta, &mut y, alpha, a, &x),
            Err(Error::NonFiniteInput {
                name: name.to_owned(),
                index
            })
        );
        assert_eq!(y.map(f64::to_bits), bits);
    }
    let huge = MatRef::from_strided_slice(&[1.0], usize::MAX, 1, 0, 0).unwrap();
    assert!(matches!(
        gemv(huge, &[1.0]),
        Err(Error::InvalidInput { .. })
    ));
    assert!(matches!(
        gemv_t(huge.transpose(), &[1.0]),
        Err(Error::InvalidInput { .. })
    ));
}

#[test]
fn gemv_extreme_neighbor_preserves_the_original_reduction_order() {
    let t = f64::from_bits(1);
    let data = [1e16, 0., 0., 0., -1e16, 1., t, 0., 0., 0., 0., 0.];
    let a = MatRef::from_row_major_slice(&data, 2, 6).unwrap();
    let col = a.to_owned_mat();
    for (view, expected) in [(a, 0.0), (col.as_ref(), 1.0)] {
        let y = gemv(view, &[1.0; 6]).unwrap();
        assert_eq!(y.as_slice(), &[expected, t]);
        let split = gemv(view.row(0).unwrap(), &[1.0; 6]).unwrap();
        assert_eq!(split.as_slice(), &y.as_slice()[..1]);
    }
}

#[test]
fn checked_gemv_covers_col_major_small_shapes_zeros_and_rest_chunks() {
    let poison = f64::from_bits(0x7ff8_0000_0000_00ef);
    let tiny = f64::from_bits(1);
    for (m, n) in [(1, 4), (3, 5), (7, 12), (9, 12), (15, 252)] {
        let ld_row = n + 3;
        let ld_col = m + 3;
        let mut rm_buf = vec![poison; m * ld_row + 4];
        let mut cm_buf = vec![poison; n * ld_col + 4];
        for i in 0..m {
            for j in 0..n {
                let val = if (i + j) % 13 == 0 {
                    0.0
                } else {
                    1.0 + ((i * 5 + j * 3) % 7) as f64 * 0.25
                };
                rm_buf[i * ld_row + j] = val;
                cm_buf[j * ld_col + i] = val;
            }
        }
        let x: Vec<f64> = (0..n).map(|j| 0.5 + (j % 5) as f64 * 0.25).collect();
        for beta in [0.0, 1.0, -0.75] {
            let old: Vec<f64> = (0..m)
                .map(|i| {
                    if beta == 0.0 {
                        poison
                    } else if i + 1 == m {
                        -0.0
                    } else {
                        2.0 + i as f64 * 0.5
                    }
                })
                .collect();
            let a_rm = MatRef::from_strided_slice(&rm_buf, m, n, ld_row, 1).unwrap();
            let a_cm = MatRef::from_strided_slice(&cm_buf, m, n, 1, ld_col).unwrap();

            for view in [a_rm, a_cm] {
                let mut got = old.clone();
                gemv_into(beta, &mut got, -0.5, view, &x).unwrap();
                for i in 0..m {
                    let mut sum = 0.0;
                    for j in 0..n {
                        sum += view[(i, j)] * x[j];
                    }
                    let want = -0.5 * sum + if beta == 0.0 { 0.0 } else { beta * old[i] };
                    assert!(
                        (got[i] - want).abs() <= 1e-11 * want.abs().max(1.0),
                        "m={m} n={n} beta={beta} i={i}: got={} want={want}",
                        got[i]
                    );
                }
            }

            // Plant poison in the 4-element `rest` chunk (when n % 8 == 4), tail, and head.
            let probes = [
                (0, 0),
                (m - 1, n - 1),
                (m / 2, n - 4),
                (m / 2, n.saturating_sub(2)),
            ];
            for (pi, pj) in probes {
                let saved_rm = rm_buf[pi * ld_row + pj];
                let saved_cm = cm_buf[pj * ld_col + pi];
                rm_buf[pi * ld_row + pj] = poison;
                cm_buf[pj * ld_col + pi] = poison;

                let a_rm = MatRef::from_strided_slice(&rm_buf, m, n, ld_row, 1).unwrap();
                let a_cm = MatRef::from_strided_slice(&cm_buf, m, n, 1, ld_col).unwrap();
                for view in [a_rm, a_cm] {
                    let mut out = old.clone();
                    assert_eq!(
                        gemv_into(beta, &mut out, 1.0, view, &x),
                        Err(Error::NonFiniteInput {
                            name: "a".to_owned(),
                            index: pj * m + pi
                        })
                    );
                    assert_eq!(
                        out.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                        old.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
                    );

                    // Transposed call must report index in the caller's original matrix.
                    let mut out_t = old.clone();
                    assert_eq!(
                        gemv_t_into(beta, &mut out_t, 1.0, view.transpose(), &x),
                        Err(Error::NonFiniteInput {
                            name: "a".to_owned(),
                            index: pi * n + pj
                        })
                    );
                    assert_eq!(
                        out_t.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                        old.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
                    );

                    // Zero entry in `x` masks the poisoned column without error.
                    let mut x_masked = x.clone();
                    x_masked[pj] = 0.0;
                    gemv_into(beta, &mut out, 1.0, view, &x_masked).unwrap();
                    assert!(out.iter().all(|v| v.is_finite()));
                }

                // Overflow / underflow in an active entry leaves `y` untouched.
                let mut x_only = vec![0.0; n];
                x_only[pj] = 1.0;
                for (extreme, alpha) in [(tiny, 0.5), (f64::MAX, 2.0)] {
                    rm_buf[pi * ld_row + pj] = extreme;
                    cm_buf[pj * ld_col + pi] = extreme;
                    let a_rm = MatRef::from_strided_slice(&rm_buf, m, n, ld_row, 1).unwrap();
                    let a_cm = MatRef::from_strided_slice(&cm_buf, m, n, 1, ld_col).unwrap();
                    for view in [a_rm, a_cm] {
                        let mut expected_old = old.clone();
                        if beta != 0.0 {
                            expected_old[pi] = -0.0;
                        }
                        let mut out = expected_old.clone();
                        assert!(matches!(
                            gemv_into(beta, &mut out, alpha, view, &x_only),
                            Err(Error::NumericalInstability { .. })
                        ));
                        assert_eq!(
                            out.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                            expected_old.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
                        );
                    }
                }

                rm_buf[pi * ld_row + pj] = saved_rm;
                cm_buf[pj * ld_col + pi] = saved_cm;
            }

            // Non-finite `x` and non-finite `y` (when `beta != 0`) leave `y` untouched.
            let a_rm = MatRef::from_strided_slice(&rm_buf, m, n, ld_row, 1).unwrap();
            let a_cm = MatRef::from_strided_slice(&cm_buf, m, n, 1, ld_col).unwrap();
            let mut x_bad = x.clone();
            x_bad[n - 1] = f64::INFINITY;
            for view in [a_rm, a_cm] {
                let mut out = old.clone();
                assert_eq!(
                    gemv_into(beta, &mut out, 1.0, view, &x_bad),
                    Err(Error::NonFiniteInput {
                        name: "x".to_owned(),
                        index: n - 1
                    })
                );
                assert_eq!(
                    out.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    old.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
                );
            }
            if beta != 0.0 {
                let mut y_bad = old.clone();
                y_bad[m - 1] = poison;
                let y_bits: Vec<u64> = y_bad.iter().map(|v| v.to_bits()).collect();
                for view in [a_rm, a_cm] {
                    assert_eq!(
                        gemv_into(beta, &mut y_bad, 1.0, view, &x),
                        Err(Error::NonFiniteInput {
                            name: "y".to_owned(),
                            index: m - 1
                        })
                    );
                    assert_eq!(
                        y_bad.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                        y_bits
                    );
                }
            }
        }
    }
}
