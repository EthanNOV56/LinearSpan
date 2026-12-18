//! Independent public API regressions inspired by upstream test properties.
#![forbid(unsafe_code)]

use linearspan::blas::gemm_into;
use linearspan::l2_norm;
use linearspan::{Mat, MatRef, Par, Workspace};
use linearspan_blas as _;
use linearspan_core as _;
#[cfg(feature = "sparse")]
use linearspan_sparse as _;

#[test]
fn faer_norm_tracks_exact_binary_scales_across_vector_tails() {
    for scale in [
        0.,
        f64::from_bits(1),
        f64::MIN_POSITIVE,
        1.,
        2f64.powi(1017),
    ] {
        for length in [7, 17, 65, 259] {
            let mut x = vec![0.; length];
            // Four disjoint 3-4-5 pairs give norm 10. Use one pair for the shortest tail.
            let pairs = if length == 7 { 1 } else { 4 };
            for k in 0..pairs {
                x[k] = -3. * scale;
                x[length - 1 - k] = 4. * scale;
            }
            let expected = if pairs == 1 { 5. } else { 10. } * scale;
            let actual = l2_norm(&x);
            assert!(
                (actual - expected).abs() <= 8. * f64::EPSILON * expected,
                "n={length}, scale={scale:e}, got {actual:e}"
            );
        }
    }
}

fn strided_gram(
    row_stride: usize,
    col_stride: usize,
) -> linearspan::Result<(Mat<f64>, bool, bool)> {
    // The logical rows are consecutive arithmetic progressions. Poison unused storage.
    let mut data = [f64::NAN; 128];
    for i in 0..7 {
        for j in 0..9 {
            data[1 + i * row_stride + j * col_stride] = (i + j) as f64;
        }
    }
    let x = MatRef::from_strided_slice(&data[1..], 7, 9, row_stride, col_stride)?;
    let mut out = Mat::zeros(7, 7);
    gemm_into(
        0.,
        out.as_mut(),
        1.,
        x,
        x.transpose(),
        Par::Seq,
        &mut Workspace::new(),
    )?;
    Ok((out, x.is_row_major(), x.transpose().is_col_major()))
}

fn check_gram((out, rows, cols): (Mat<f64>, bool, bool), contiguous: bool) {
    assert_eq!(rows, contiguous);
    assert_eq!(cols, contiguous);
    for i in 0..7 {
        for j in 0..7 {
            assert_eq!(out[(i, j)], (9 * i * j + 36 * (i + j) + 204) as f64);
        }
    }
}

#[test]
fn ndarray_skipped_rows_keep_a_blas_leading_dimension() {
    check_gram(strided_gram(18, 1).unwrap(), true);
}

#[test]
fn ndarray_skipped_columns_require_general_strides() {
    check_gram(strided_gram(18, 2).unwrap(), false);
}

#[cfg(feature = "dense")]
mod dense {
    use linearspan::Mat;
    use linearspan::{Cholesky, ColPivQr, Lu, SymEig, ThinSvd};
    use linearspan_dense as _;
    #[test]
    fn numpy_symmetric_rank_uses_a_strict_relative_cutoff() {
        let ratio = 2f64.powi(-28);
        for scale in [2f64.powi(-996), 2f64.powi(-995), 1., 2f64.powi(996)] {
            let spectrum = [0., scale * ratio, scale, scale * 0.25];
            let a = Mat::from_fn(4, 4, |i, j| if i == j { spectrum[i] } else { 0. });
            let eig = SymEig::factor(a.as_ref()).unwrap();
            let svd = ThinSvd::factor_thin(a.as_ref()).unwrap();
            for (tol, expected) in [(ratio.next_down(), 3), (ratio, 2), (ratio.next_up(), 2)] {
                assert_eq!(svd.rank(Some(tol)).unwrap(), expected);
                // Retaining 2^-1024 would require a nonrepresentable reciprocal.
                if expected == 3 && spectrum[1].recip().is_infinite() {
                    assert!(matches!(
                        eig.psd_pinv_with_rank(Some(tol)),
                        Err(linearspan::Error::NumericalInstability { .. })
                    ));
                    continue;
                }
                let (pinv, rank) = eig.psd_pinv_with_rank(Some(tol)).unwrap();
                assert_eq!(rank, expected);
                for i in 0..4 {
                    close(
                        pinv[(i, i)] * spectrum[i],
                        f64::from(spectrum[i] > 0. && (i != 1 || expected == 3)),
                    );
                }
            }
        }
    }

    fn close(actual: f64, expected: f64) {
        assert!(
            (actual - expected).abs() <= 64. * f64::EPSILON * expected.abs().max(1.),
            "got {actual:e}, expected {expected:e}"
        );
    }

    #[test]
    fn faer_rank_one_thin_svd_reconstructs_tall_and_wide() {
        for (m, n) in [(27, 6), (6, 27)] {
            for scale in [2f64.powi(-980), 1., 2f64.powi(980)] {
                let a = Mat::from_fn(m, n, |i, j| if (i + j) & 1 == 0 { scale } else { -scale });
                let svd = ThinSvd::factor_thin(a.as_ref()).unwrap();
                assert_eq!(svd.rank(None).unwrap(), 1);
                let s = svd.singular_values();
                assert_eq!(s.len(), m.min(n));
                close(s[0] / scale, ((m * n) as f64).sqrt());
                for i in 0..m {
                    for j in 0..n {
                        let value = (0..s.len())
                            .map(|k| svd.u()[(i, k)] * (s[k] / scale) * svd.v()[(j, k)])
                            .sum();
                        close(value, a[(i, j)] / scale);
                    }
                }
            }
        }
    }

    #[test]
    fn numpy_zero_and_partial_rank_follow_a_rectangular_diagonal() {
        for rank in [0, 1, 5, 7] {
            let x = Mat::from_fn(13, 7, |i, j| if i == j + 2 && j < rank { -2. } else { 0. });
            assert_eq!(
                ThinSvd::factor_thin(x.as_ref())
                    .unwrap()
                    .rank(None)
                    .unwrap(),
                rank
            );
            assert_eq!(ColPivQr::factor(x.as_ref()).unwrap().rank(), rank);
        }
    }

    #[test]
    fn numpy_rank_drops_once_per_independent_column_relation() {
        // Distinct Walsh columns are orthogonal on all 32 binary row labels.
        let w = |i: usize, j: usize| {
            if (i & j).count_ones() & 1 == 0 {
                1.
            } else {
                -1.
            }
        };
        for lost in 0..=2 {
            let x = Mat::from_fn(32, 9, |i, j| match j {
                7 if lost >= 1 => w(i, 2) - 3. * w(i, 5),
                8 if lost == 2 => 2. * w(i, 1) + w(i, 6),
                _ => w(i, j),
            });
            assert_eq!(
                ThinSvd::factor_thin(x.as_ref())
                    .unwrap()
                    .rank(None)
                    .unwrap(),
                9 - lost
            );
            assert_eq!(ColPivQr::factor(x.as_ref()).unwrap().rank(), 9 - lost);
        }
    }

    // A = 2I + 11ᵀ. Sherman-Morrison gives A⁻¹ = (I - 11ᵀ/(n+2))/2.
    fn factor(n: usize) -> linearspan::Result<Cholesky> {
        let a = Mat::from_fn(n, n, |i, j| if i == j { 3. } else { 1. });
        Cholesky::factor(a.as_ref())
    }

    #[test]
    fn nalgebra_cholesky_inverse_is_symmetric_and_matches_closed_form() {
        for n in [1, 11, 35] {
            let inv = factor(n).unwrap().inverse().unwrap();
            for i in 0..n {
                for j in 0..n {
                    assert_eq!(inv[(i, j)].to_bits(), inv[(j, i)].to_bits());
                    close(inv[(i, j)], 0.5 * (f64::from(i == j) - 1. / (n + 2) as f64));
                }
            }
        }
    }

    #[test]
    fn nalgebra_cholesky_solves_multiple_centered_rhs() {
        for n in [3, 17, 33] {
            let rhs = Mat::from_fn(n, 5, |i, j| {
                2. * (i as f64 - (n / 2) as f64) + ((n + 2) * j) as f64
            });
            let x = factor(n).unwrap().solve_mat(rhs.as_ref()).unwrap();
            for i in 0..n {
                for j in 0..5 {
                    close(x[(i, j)], (i + j) as f64 - (n / 2) as f64);
                }
            }
        }
    }

    #[test]
    fn ndarray_linalg_signed_determinant_and_principal_root() {
        // Along u the eigenvalue is 9, on its orthogonal complement it is 4.
        let u = [1., -1., -1., 1., -1.];
        let det = 9. * 4f64.powi(4);
        for exponent in [-240, 0, 240] {
            let scale = 2f64.powi(exponent);
            let a = Mat::from_fn(5, 5, |i, j| scale * (4. * f64::from(i == j) + u[i] * u[j]));
            let log_det = det.ln() + 5. * f64::from(exponent) * std::f64::consts::LN_2;
            close(Cholesky::factor(a.as_ref()).unwrap().log_det(), log_det);
            let root = SymEig::factor(a.as_ref()).unwrap().sqrt_psd().unwrap();
            for i in 0..5 {
                for j in 0..5 {
                    assert_eq!(root[(i, j)].to_bits(), root[(j, i)].to_bits());
                    close(
                        root[(i, j)] / scale.sqrt(),
                        2. * f64::from(i == j) + u[i] * u[j] / 5.,
                    );
                }
            }
            for (rows, sign) in [([1, 0, 2, 3, 4], -1.), ([1, 2, 0, 3, 4], 1.)] {
                let permuted = Mat::from_fn(5, 5, |i, j| a[(rows[i], j)]);
                let lu = Lu::factor(permuted.as_ref()).unwrap();
                let (actual_sign, log_abs) = lu.log_abs_det();
                assert_eq!(actual_sign, sign);
                close(log_abs, log_det);
                // At the other scales the determinant overflows or rounds to zero.
                if exponent == 0 {
                    close(lu.det(), sign * det);
                }
            }
        }
    }

    fn layouts(m: usize, n: usize, f: impl Fn(usize, usize) -> f64) -> [Mat<f64>; 2] {
        [Mat::from_fn_row_major(m, n, &f), Mat::from_fn(m, n, &f)]
    }

    #[test]
    fn ndarray_linalg_full_rank_multi_rhs_across_layouts() {
        // The first difference D kills constants. Dᵀ has centered columns.
        let difference = |i, j| f64::from(i == j) - f64::from(i + 1 == j);
        let truth = [
            [1., -1., 0.],
            [0., 1., 2.],
            [-1., 1., -1.],
            [2., 0., 0.],
            [-2., -1., -1.],
        ];
        for (m, n) in [(5, 4), (4, 5)] {
            let tall = m > n;
            let entry = |i, j| {
                if tall {
                    difference(j, i)
                } else {
                    difference(i, j)
                }
            };
            let noise = if tall { [1., -2., 0.5] } else { [0.; 3] };
            let rhs = layouts(m, 3, |i, j| {
                noise[j] + (0..n).map(|k| entry(i, k) * truth[k][j]).sum::<f64>()
            });
            for a in layouts(m, n, entry) {
                let svd = ThinSvd::factor_thin(a.as_ref()).unwrap();
                assert_eq!(svd.rank(None).unwrap(), 4);
                for b in &rhs {
                    let x = svd.solve_ls_mat(b.as_ref(), None).unwrap();
                    assert_eq!((x.nrows(), x.ncols()), (n, 3));
                    for j in 0..3 {
                        let residual =
                            |i| b[(i, j)] - (0..n).map(|k| a[(i, k)] * x[(k, j)]).sum::<f64>();
                        for i in 0..m {
                            close(residual(i), noise[j]);
                        }
                        for k in 0..n {
                            close(x[(k, j)], truth[k][j]);
                            close((0..m).map(|i| a[(i, k)] * residual(i)).sum(), 0.);
                        }
                        if !tall {
                            // Orthogonality to ker D selects the minimum-norm solution.
                            close((0..n).map(|k| x[(k, j)]).sum(), 0.);
                        }
                    }
                }
            }
        }
    }
}
