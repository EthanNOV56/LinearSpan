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
