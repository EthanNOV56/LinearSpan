//! Independent public API regressions inspired by upstream test properties.
#![forbid(unsafe_code)]

use linearspan::blas::{
    compensated_dot, compensated_gemv_into, compensated_gemv_t_into, gemm_into,
    trmm_lower_left_in_place, trmm_lower_left_into, trmm_lower_lower_in_place,
    trmm_lower_lower_into, trmm_lower_t_right_in_place, trmm_lower_t_right_into,
};
use linearspan::l2_norm;
use linearspan::{LowRankPlusDiag, Mat, MatRef, Par, Workspace};
use linearspan_blas as _;
use linearspan_core as _;
#[cfg(feature = "fft")]
use linearspan_fft as _;
#[cfg(feature = "sparse")]
use linearspan_sparse as _;
#[cfg(feature = "vml")]
use linearspan_vml as _;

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

fn walsh_sign(i: usize, j: usize) -> f64 {
    if (i & j).count_ones() & 1 == 0 {
        1.0
    } else {
        -1.0
    }
}

#[test]
fn low_rank_plus_diag_matches_sherman_morrison_and_cancellation_closed_form() {
    // 4 orthonormal rows from 16-point Walsh basis: B B^T = I_4.
    let (k, n) = (4_usize, 16_usize);
    let b = Mat::from_fn(k, n, |r, c| 0.25 * walsh_sign(r + 1, c));
    let eps = 2.0_f64.powi(-40);
    let diag_val = 1.0 + eps;
    let diag_vec = vec![diag_val; n];

    // v lies in row(B) (eigenvalue alpha + diag = eps); u is orthogonal to row(B) (eigenvalue diag).
    let v: Vec<f64> = (0..n).map(|c| 0.25 * walsh_sign(2, c)).collect();
    let u: Vec<f64> = (0..n).map(|c| 0.25 * walsh_sign(7, c)).collect();
    let sum: Vec<f64> = v.iter().zip(&u).map(|(a, b)| a + b).collect();

    let op_scalar = LowRankPlusDiag::with_scalar_diag(-1.0, b.as_ref(), diag_val).unwrap();
    let op_vec = LowRankPlusDiag::with_diag(-1.0, b.as_ref(), &diag_vec).unwrap();
    for op in [&op_scalar, &op_vec] {
        let mv_v = op.matvec(&v).unwrap();
        let mv_u = op.matvec(&u).unwrap();
        let mv_sum = op.matvec(&sum).unwrap();
        for i in 0..n {
            assert!(
                (mv_v[i] - eps * v[i]).abs() <= 16.0 * f64::EPSILON,
                "row-space cancellation at {i}: got {:e}, want {:e}",
                mv_v[i],
                eps * v[i]
            );
            assert!((mv_u[i] - diag_val * u[i]).abs() <= 16.0 * f64::EPSILON);
            assert!((mv_sum[i] - (eps * v[i] + diag_val * u[i])).abs() <= 16.0 * f64::EPSILON);
        }
        let q_v = op.quad_form(&v).unwrap();
        let q_u = op.quad_form(&u).unwrap();
        let q_sum = op.quad_form(&sum).unwrap();
        assert!((q_v - eps).abs() <= 16.0 * f64::EPSILON);
        assert!((q_u - diag_val).abs() <= 16.0 * f64::EPSILON);
        assert!((q_sum - (eps + diag_val)).abs() <= 16.0 * f64::EPSILON);
    }
}

#[test]
fn trmm_lower_variants_match_bidiagonal_closed_form_ignoring_upper_nan() {
    let (m, n) = (72_usize, 19_usize);
    // Exact lower bidiagonal L: L[i, i] = 2, L[i, i - 1] = -1; strict upper poisoned with NaN.
    let l = Mat::from_fn(m, m, |i, j| {
        if i < j {
            f64::NAN
        } else if i == j {
            2.0
        } else if i == j + 1 {
            -1.0
        } else {
            0.0
        }
    });
    let z_left = Mat::from_fn(m, n, |i, j| (i + 2 * j + 1) as f64);
    let z_right = Mat::from_fn(n, m, |i, j| (2 * i + j + 1) as f64);
    let mut ws = Workspace::new();

    let mut out_left = Mat::zeros(m, n);
    trmm_lower_left_into(
        out_left.as_mut(),
        l.as_ref(),
        z_left.as_ref(),
        Par::Seq,
        &mut ws,
    )
    .unwrap();
    let mut ip_left = z_left.clone();
    trmm_lower_left_in_place(l.as_ref(), ip_left.as_mut(), Par::Seq, &mut ws).unwrap();
    for i in 0..m {
        for j in 0..n {
            let want = 2.0 * z_left[(i, j)] - if i > 0 { z_left[(i - 1, j)] } else { 0.0 };
            assert_eq!(out_left[(i, j)], want);
            assert_eq!(ip_left[(i, j)], want);
        }
    }

    let mut out_right = Mat::zeros(n, m);
    trmm_lower_t_right_into(
        out_right.as_mut(),
        z_right.as_ref(),
        l.as_ref(),
        Par::Seq,
        &mut ws,
    )
    .unwrap();
    let mut ip_right = z_right.clone();
    trmm_lower_t_right_in_place(l.as_ref(), ip_right.as_mut(), Par::Seq, &mut ws).unwrap();
    for i in 0..n {
        for j in 0..m {
            let want = 2.0 * z_right[(i, j)] - if j > 0 { z_right[(i, j - 1)] } else { 0.0 };
            assert_eq!(out_right[(i, j)], want);
            assert_eq!(ip_right[(i, j)], want);
        }
    }

    let mut out_ll = Mat::zeros(m, m);
    trmm_lower_lower_into(out_ll.as_mut(), l.as_ref(), l.as_ref(), Par::Seq, &mut ws).unwrap();
    let mut ip_ll = l.clone();
    trmm_lower_lower_in_place(l.as_ref(), ip_ll.as_mut(), Par::Seq, &mut ws).unwrap();
    for i in 0..m {
        for j in 0..m {
            let want = if i == j {
                4.0
            } else if i == j + 1 {
                -4.0
            } else if i == j + 2 {
                1.0
            } else {
                0.0
            };
            assert_eq!(out_ll[(i, j)], want);
            assert_eq!(ip_ll[(i, j)], want);
        }
    }
}

#[test]
fn compensated_dot_and_gemv_survive_catastrophic_cancellation() {
    let a = [
        2.0_f64.powi(80),
        1.0,
        -2.0_f64.powi(80),
        2.0_f64.powi(40),
        0.25,
        -2.0_f64.powi(40),
    ];
    let b = [1.0, 3.0, 1.0, 1.0, 4.0, 1.0];
    assert_eq!(compensated_dot(&a, &b).unwrap(), 4.0);

    let rows = [
        [2.0_f64.powi(70), 1.5, -2.0_f64.powi(70), 0.5],
        [2.0_f64.powi(80), 0.0, 2.25, 0.0],
    ];
    let mat = Mat::from_fn(2, 4, |i, j| rows[i][j]);
    let mat_t = Mat::from_fn(4, 2, |i, j| rows[j][i]);
    let x = [1.0, 2.0, 1.0, 4.0];
    let y0 = [-0.5, 2.0_f64.powi(80)];

    let mut y_gemv = y0;
    compensated_gemv_into(-1.0, &mut y_gemv, 1.0, mat.as_ref(), &x).unwrap();
    assert_eq!(y_gemv, [5.5, 2.25]);

    let mut y_gemv_t = y0;
    compensated_gemv_t_into(-1.0, &mut y_gemv_t, 1.0, mat_t.as_ref(), &x).unwrap();
    assert_eq!(y_gemv_t, [5.5, 2.25]);
}

#[cfg(feature = "dense")]
mod dense {
    use super::walsh_sign;
    use linearspan::{
        Cholesky, Col, ColPivQr, EquilibratedCholesky, Lu, Mat, SymEig, ThinSvd, UnpivotedQr,
        WeightedMgsBasis, Workspace, cholesky_packed_lower_in_place, durbin_toeplitz_into,
        packed_lower_len, solve_symmetric_toeplitz, solve_symmetric_toeplitz_into,
        trsv_packed_lower_in_place, trsv_packed_lower_t_in_place,
    };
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

    #[test]
    fn unpivoted_qr_orthogonal_application_and_nullspace_slices() {
        let mut ws = Workspace::new();
        // Tall 32x8 Walsh matrix with column scales 2^j: exact |R[j, j]| = sqrt(32) * 2^j.
        let (m, n) = (32_usize, 8_usize);
        let a = Mat::from_fn(m, n, |i, j| walsh_sign(i, j + 1) * 2.0_f64.powi(j as i32));
        let qr = UnpivotedQr::factor(a.as_ref()).unwrap();
        let r = qr.r_factor();
        for (j, &diag_abs) in qr.r_diag_abs().iter().enumerate() {
            close(diag_abs, (m as f64).sqrt() * 2.0_f64.powi(j as i32));
        }

        let q_full = qr.q_cols(0..m).unwrap();
        let q_thin = qr.q_cols(0..n).unwrap();
        let q_null = qr.q_cols(n..m).unwrap();
        // Q_thin * R == A and Q_null^T * A == 0.
        for i in 0..m {
            for j in 0..n {
                let rec: f64 = (0..n).map(|k| q_thin[(i, k)] * r[(k, j)]).sum();
                close(rec, a[(i, j)]);
            }
        }
        for c in 0..(m - n) {
            for j in 0..n {
                let col_norm = (m as f64).sqrt() * 2.0_f64.powi(j as i32);
                let dot: f64 = (0..m).map(|i| q_null[(i, c)] * a[(i, j)]).sum();
                close(dot / col_norm, 0.0);
            }
            for c2 in 0..(m - n) {
                let dot: f64 = (0..m).map(|i| q_null[(i, c)] * q_null[(i, c2)]).sum();
                close(dot, f64::from(c == c2));
            }
        }

        // Apply Q and Q^T in place on a multi-RHS matrix and verify explicit parity + round-trip.
        let rhs = Mat::from_fn(m, 5, |i, j| ((i + 1) as f64) * 0.25 - (j as f64));
        let mut q_rhs = rhs.clone();
        qr.apply_q_left_in_place(q_rhs.as_mut(), &mut ws).unwrap();
        let mut qt_rhs = rhs.clone();
        qr.apply_q_transpose_left_in_place(qt_rhs.as_mut(), &mut ws)
            .unwrap();
        let mut roundtrip = q_rhs.clone();
        qr.apply_q_transpose_left_in_place(roundtrip.as_mut(), &mut ws)
            .unwrap();
        for i in 0..m {
            for j in 0..5 {
                let want_q: f64 = (0..m).map(|k| q_full[(i, k)] * rhs[(k, j)]).sum();
                let want_qt: f64 = (0..m).map(|k| q_full[(k, i)] * rhs[(k, j)]).sum();
                close(q_rhs[(i, j)], want_q);
                close(qt_rhs[(i, j)], want_qt);
                close(roundtrip[(i, j)], rhs[(i, j)]);
            }
        }

        // Wide 8x20 matrix: Q * R == A and Q^T * Q == I_8.
        let wide = Mat::from_fn(8, 20, |i, j| walsh_sign(i, j % 8) + 0.1 * (j as f64));
        let qr_w = UnpivotedQr::factor(wide.as_ref()).unwrap();
        let q_w = qr_w.q_cols(0..8).unwrap();
        let r_w = qr_w.r_factor();
        for i in 0..8 {
            for j in 0..20 {
                let rec: f64 = (0..8).map(|k| q_w[(i, k)] * r_w[(k, j)]).sum();
                close(rec, wide[(i, j)]);
            }
        }
    }

    #[test]
    fn packed_cholesky_and_trsv_match_exact_bidiagonal_factor() {
        // Exact lower bidiagonal L: L[i, i] = 2, L[i, i - 1] = -1 -> A = L L^T is tridiagonal.
        for n in [1_usize, 2, 17, 64] {
            let mut packed = vec![0.0_f64; packed_lower_len(n).unwrap()];
            for i in 0..n {
                let row_off = i * (i + 1) / 2;
                packed[row_off + i] = if i == 0 { 4.0 } else { 5.0 };
                if i > 0 {
                    packed[row_off + i - 1] = -2.0;
                }
            }
            cholesky_packed_lower_in_place(n, &mut packed).unwrap();
            for i in 0..n {
                let row_off = i * (i + 1) / 2;
                for j in 0..=i {
                    let want = if i == j {
                        2.0
                    } else if i == j + 1 {
                        -1.0
                    } else {
                        0.0
                    };
                    close(packed[row_off + j], want);
                }
            }

            let truth: Vec<f64> = (0..n).map(|i| i as f64 - 0.5 * n as f64).collect();
            let mut rhs = vec![0.0_f64; n];
            for i in 0..n {
                let diag = if i == 0 { 4.0 } else { 5.0 };
                rhs[i] = diag * truth[i];
                if i > 0 {
                    rhs[i] -= 2.0 * truth[i - 1];
                }
                if i + 1 < n {
                    rhs[i] -= 2.0 * truth[i + 1];
                }
            }
            trsv_packed_lower_in_place(n, &packed, &mut rhs).unwrap();
            trsv_packed_lower_t_in_place(n, &packed, &mut rhs).unwrap();
            for i in 0..n {
                close(rhs[i], truth[i]);
            }
        }
    }

    #[test]
    fn toeplitz_and_durbin_match_kac_murdock_szego_ar1_inverse() {
        // For T[i, j] = rho^|i - j|, T^{-1} is exact tridiagonal and Durbin gives [rho, 0, ..., 0].
        let mut ws = Workspace::new();
        for rho in [-0.9_f64, 0.5, 0.98] {
            let denom = 1.0 - rho * rho;
            for n in [2_usize, 16, 48] {
                let first_col: Vec<f64> = (0..n).map(|k| rho.powi(k as i32)).collect();
                for probe in [0, n / 2, n - 1] {
                    let mut e = vec![0.0_f64; n];
                    e[probe] = 1.0;
                    let x = solve_symmetric_toeplitz(&first_col, &e).unwrap();
                    let mut x_into = vec![0.0_f64; n];
                    solve_symmetric_toeplitz_into(&first_col, &e, &mut x_into, &mut ws).unwrap();
                    for i in 0..n {
                        let want = if i == probe {
                            if probe == 0 || probe + 1 == n {
                                1.0 / denom
                            } else {
                                (1.0 + rho * rho) / denom
                            }
                        } else if i + 1 == probe || probe + 1 == i {
                            -rho / denom
                        } else {
                            0.0
                        };
                        let tol = 1e-10 * want.abs().max(1.0 / denom);
                        assert!(
                            (x[i] - want).abs() <= tol,
                            "rho={rho} n={n} probe={probe} i={i}: got {:e}, want {:e}",
                            x[i],
                            want
                        );
                        assert_eq!(x[i].to_bits(), x_into[i].to_bits());
                    }
                }

                let mut y_durbin = vec![0.0_f64; n - 1];
                let mut refl = vec![0.0_f64; n - 1];
                let schur =
                    durbin_toeplitz_into(&first_col, &mut y_durbin, Some(&mut refl), &mut ws)
                        .unwrap();
                assert!((schur - denom).abs() <= 1e-11);
                for j in 0..(n - 1) {
                    let want = if j == 0 { rho } else { 0.0 };
                    assert!((y_durbin[j] - want).abs() <= 1e-11);
                    assert!((refl[j] - want).abs() <= 1e-11);
                }
            }
        }
    }

    #[test]
    fn cholesky_row_quad_form_inv_matches_sherman_morrison_across_panels() {
        // M = 2I + 11^T -> M^{-1} = 0.5 * (I - 11^T / (n + 2)).
        let (m, n) = (150_usize, 24_usize);
        let chol = factor(n).unwrap();
        let x = Mat::from_fn(m, n, |i, j| (((i * 7 + j * 13) % 19) as f64 - 9.0) * 0.25);
        let mut out = vec![f64::NAN; m];
        let mut ws = Workspace::new();
        chol.row_quad_form_inv_into(x.as_ref(), &mut out, &mut ws)
            .unwrap();
        for i in 0..m {
            let sum: f64 = (0..n).map(|j| x[(i, j)]).sum();
            let sum_sq: f64 = (0..n).map(|j| x[(i, j)] * x[(i, j)]).sum();
            let want = 0.5 * (sum_sq - sum * sum / (n + 2) as f64);
            assert!(
                (out[i] - want).abs() <= 1e-12 * want.abs().max(1.0),
                "row {i}: got {:e}, want {:e}",
                out[i],
                want
            );
        }
    }

    #[test]
    fn cholesky_and_equilibrated_solve_refined_recover_exact_hilbert() {
        let n = 10_usize;
        let scale = 232_792_560.0_f64;
        let a_sym = Mat::from_fn(n, n, |i, j| scale / ((i + j + 1) as f64));
        let truth = [1.0, -2.0, 3.0, -1.0, 2.0, -3.0, 1.0, 0.5, -0.5, 1.0];
        let b = Col::from_fn(n, |i| (0..n).map(|j| a_sym[(i, j)] * truth[j]).sum());
        let a_poisoned = Mat::from_fn(n, n, |i, j| if i < j { f64::NAN } else { a_sym[(i, j)] });

        let chol = Cholesky::factor(a_poisoned.as_ref()).unwrap();
        let mut x_ref = Col::zeros(n);
        let mut ws = Workspace::new();
        chol.solve_refined_into(a_poisoned.as_ref(), b.as_ref(), x_ref.as_mut(), &mut ws)
            .unwrap();
        for i in 0..n {
            assert!(
                (x_ref[i] - truth[i]).abs() <= 1e-12 * truth[i].abs().max(1.0),
                "Cholesky H10 idx {i}: got {:e}, want {:e}",
                x_ref[i],
                truth[i]
            );
        }

        let exps = [-20_i32, -16, -12, -8, -4, 0, 4, 8, 12, 16];
        let a_eq = Mat::from_fn(n, n, |i, j| {
            if i < j {
                f64::NAN
            } else {
                a_sym[(i, j)] * 2.0_f64.powi(exps[i] + exps[j])
            }
        });
        let b_eq = Col::from_fn(n, |i| b[i] * 2.0_f64.powi(exps[i]));
        let eq_chol = EquilibratedCholesky::factor(a_eq.as_ref()).unwrap();
        let mut x_eq_ref = Col::zeros(n);
        eq_chol
            .solve_refined_into(a_eq.as_ref(), b_eq.as_ref(), x_eq_ref.as_mut(), &mut ws)
            .unwrap();
        for i in 0..n {
            let want = truth[i] * 2.0_f64.powi(-exps[i]);
            assert!(
                (x_eq_ref[i] - want).abs() <= 1e-12 * want.abs(),
                "EquilibratedCholesky H10 idx {i}: got {:e}, want {:e}",
                x_eq_ref[i],
                want
            );
        }
    }

    #[test]
    fn nearest_psd_with_rel_floor_enforces_exact_spectral_boundary() {
        let n = 8_usize;
        let inv_sqrt_n = 1.0 / (n as f64).sqrt();
        let eigs = [-5.0_f64, -0.1, 0.0, 1e-4, 0.5, 2.0, 5.0, 10.0];
        let a = Mat::from_fn(n, n, |i, j| {
            (0..n)
                .map(|k| {
                    let hi = walsh_sign(i, k) * inv_sqrt_n;
                    let hj = walsh_sign(j, k) * inv_sqrt_n;
                    hi * eigs[k] * hj
                })
                .sum()
        });

        for (abs_floor, rel_floor, expected_tau) in [(0.0, 0.05, 0.5), (2.0, 0.05, 2.0)] {
            let proj =
                SymEig::nearest_psd_with_rel_floor(a.as_ref(), abs_floor, rel_floor).unwrap();
            for i in 0..n {
                for j in 0..n {
                    assert_eq!(proj[(i, j)].to_bits(), proj[(j, i)].to_bits());
                    let want: f64 = (0..n)
                        .map(|k| {
                            let hi = walsh_sign(i, k) * inv_sqrt_n;
                            let hj = walsh_sign(j, k) * inv_sqrt_n;
                            hi * eigs[k].max(expected_tau) * hj
                        })
                        .sum();
                    close(proj[(i, j)], want);
                }
            }
        }
    }

    #[test]
    fn weighted_mgs_basis_extreme_weights_match_exact_block_orthonormal_basis() {
        // 4 disjoint 4-row blocks with weights spanning 2^-500 .. 2^500 (ratio 2^1000 ~ 10^301).
        let (m, k) = (16_usize, 4_usize);
        let block_exps = [-500_i32, -100, 100, 500];
        let weights: Vec<f64> = (0..m).map(|i| 2.0_f64.powi(block_exps[i / 4])).collect();
        let x = Mat::from_fn(m, k, |i, j| {
            if i / 4 == j {
                walsh_sign(i % 4, 1)
            } else {
                0.0
            }
        });
        let basis = WeightedMgsBasis::build_full_rank(x.as_ref(), Some(&weights), 1e-12).unwrap();
        assert_eq!(basis.rank(), k);
        let q = basis.basis();
        for j in 0..k {
            let expected_mag = 2.0_f64.powi(-(block_exps[j] / 2) - 1);
            for i in 0..m {
                if i / 4 == j {
                    let want = walsh_sign(i % 4, 1) * expected_mag;
                    assert!(
                        (q[(i, j)] - want).abs() <= 16.0 * f64::EPSILON * expected_mag,
                        "basis ({i}, {j}): got {:e}, want {:e}",
                        q[(i, j)],
                        want
                    );
                } else {
                    assert_eq!(q[(i, j)], 0.0);
                }
            }
        }

        // y mixes an aligned Walsh vector (killed by projection) with an orthogonal Walsh vector.
        let y: Vec<f64> = (0..m)
            .map(|i| 3.0 * walsh_sign(i % 4, 1) + 2.0 * walsh_sign(i % 4, 2))
            .collect();
        let resid = basis.project_residual(&y).unwrap();
        for i in 0..m {
            let want = 2.0 * walsh_sign(i % 4, 2);
            close(resid[i], want);
        }
    }

    #[test]
    fn colpiv_qr_ols_helpers_match_scaled_walsh_closed_form() {
        let (m, p) = (32_usize, 6_usize);
        let scales: [f64; 6] = std::array::from_fn(|j| 2.0_f64.powi(-10 + 4 * j as i32));
        let x = Mat::from_fn(m, p, |i, j| walsh_sign(i, j + 1) * scales[j]);
        let qr = ColPivQr::factor_equilibrated(x.as_ref()).unwrap();
        assert_eq!(qr.rank(), p);

        let pinv = qr.xtx_pinv().unwrap();
        for i in 0..p {
            for j in 0..p {
                assert_eq!(pinv[(i, j)].to_bits(), pinv[(j, i)].to_bits());
                let scale = 1.0 / ((m as f64) * scales[i] * scales[j]);
                let want = if i == j { scale } else { 0.0 };
                assert!(
                    (pinv[(i, j)] - want).abs() <= 1e-12 * scale,
                    "xtx_pinv ({i}, {j}): got {:e}, want {:e} (scale {:e})",
                    pinv[(i, j)],
                    want,
                    scale
                );
            }
        }

        let hat = qr.hat_diag().unwrap();
        for &h_i in &hat {
            close(h_i, (p as f64) / (m as f64));
        }

        let left: Vec<f64> = (0..p).map(|j| scales[j] * (j as f64 + 1.0)).collect();
        let right: Vec<f64> = (0..p).map(|j| scales[j] * (2.0 - j as f64)).collect();
        let bilin = qr.solve_xtx_inv_bilinear(&left, &right).unwrap();
        let want_bilin: f64 = (0..p)
            .map(|j| ((j as f64 + 1.0) * (2.0 - j as f64)) / (m as f64))
            .sum();
        close(bilin, want_bilin);

        let contrast = qr.solve_x_xtx_inv_contrast(&left).unwrap();
        for (i, &val) in contrast.iter().enumerate() {
            let want: f64 = (0..p)
                .map(|j| walsh_sign(i, j + 1) * (j as f64 + 1.0) / (m as f64))
                .sum();
            close(val, want);
        }
    }
}

#[cfg(feature = "sparse")]
mod sparse {
    use linearspan::{Workspace, solve_spd_cg_op_into, solve_spd_cg_op_unpreconditioned_into};

    #[test]
    fn matrix_free_pcg_solves_closed_form_1d_laplacian() {
        let n = 64_usize;
        let apply_a = |v: &[f64], out: &mut [f64]| -> linearspan::Result<()> {
            for i in 0..n {
                let mut acc = 3.0 * v[i];
                if i > 0 {
                    acc -= v[i - 1];
                }
                if i + 1 < n {
                    acc -= v[i + 1];
                }
                out[i] = acc;
            }
            Ok(())
        };
        let truth: Vec<f64> = (0..n).map(|i| (i as f64 + 1.0) / (n as f64)).collect();
        let mut b = vec![0.0_f64; n];
        apply_a(&truth, &mut b).unwrap();

        let mut ws = Workspace::new();
        let mut x_pre = vec![0.0_f64; n];
        let iters_pre = solve_spd_cg_op_into(
            n,
            apply_a,
            |r, z| {
                for (zi, &ri) in z.iter_mut().zip(r.iter()) {
                    *zi = ri / 3.0;
                }
                Ok(())
            },
            &b,
            &mut x_pre,
            1e-12,
            500,
            &mut ws,
        )
        .unwrap();
        assert!(iters_pre > 0 && iters_pre <= 500);

        let mut x_unpre = vec![0.0_f64; n];
        let iters_unpre = solve_spd_cg_op_unpreconditioned_into(
            n,
            apply_a,
            &b,
            &mut x_unpre,
            1e-12,
            500,
            &mut ws,
        )
        .unwrap();
        assert!(iters_unpre > 0 && iters_unpre <= 500);

        for i in 0..n {
            assert!(
                (x_pre[i] - truth[i]).abs() <= 1e-11,
                "precond idx {i}: got {:e}, want {:e}",
                x_pre[i],
                truth[i]
            );
            assert!(
                (x_unpre[i] - truth[i]).abs() <= 1e-11,
                "unprecond idx {i}: got {:e}, want {:e}",
                x_unpre[i],
                truth[i]
            );
        }
    }
}
