//! Independent real-valued cases derived from SciPy test properties.
#![forbid(unsafe_code)]

use linearspan as _;
use linearspan_blas as _;
use linearspan_core as _;
#[cfg(feature = "fft")]
use linearspan_fft as _;
#[cfg(feature = "vml")]
use linearspan_vml as _;

#[cfg(feature = "dense")]
mod dense {
    use linearspan::dense::{solve_discrete_lyapunov, solve_discrete_sylvester};
    use linearspan::{Error, GenSymEig, Mat, MatRef, SymEig};
    use linearspan_dense as _;

    #[test]
    fn scipy_strided_eigh_recovers_path_modes() {
        const N: usize = 13;
        let mut data = [f64::NAN; N * 41];
        for i in 0..N {
            for j in 0..N {
                data[1 + 41 * i + 3 * j] = match i.abs_diff(j) {
                    0 => 2.,
                    1 => -1.,
                    _ => 0.,
                };
            }
        }
        let a = MatRef::from_strided_slice(&data[1..], N, N, 41, 3).unwrap();
        let eig = SymEig::factor(a).unwrap();
        let v = eig.eigenvectors();
        for k in 0..N {
            let theta = std::f64::consts::PI * (k + 1) as f64 / (N + 1) as f64;
            assert!((eig.eigenvalues()[k] - (2. - 2. * theta.cos())).abs() < 1e-13);
            let scale = v[(0, k)].signum() * (2. / (N + 1) as f64).sqrt();
            for i in 0..N {
                let expected = scale * ((i + 1) as f64 * theta).sin();
                assert!((v[(i, k)] - expected).abs() < 1e-13, "mode {k}, row {i}");
            }
        }
    }

    #[test]
    fn scipy_generalized_eigh_preserves_repeated_null_space() {
        const N: usize = 7;
        // A = e0 e0^T, B = I + 11^T. The sole nonzero root is (B^-1)[0,0].
        let a = Mat::from_fn(N, N, |i, j| f64::from(i == 0 && j == 0));
        let b = Mat::from_fn(N, N, |i, j| 1. + f64::from(i == j));
        let eig = GenSymEig::factor(a.as_ref(), b.as_ref()).unwrap();
        let v = eig.eigenvectors();
        let sum = |j| (0..N).map(|i| v[(i, j)]).sum::<f64>();
        for k in 0..N {
            let lambda = if k + 1 == N {
                N as f64 / (N + 1) as f64
            } else {
                0.
            };
            assert!((eig.eigenvalues()[k] - lambda).abs() < 1e-13);
            for i in 0..N {
                let av = if i == 0 { v[(0, k)] } else { 0. };
                assert!((av - lambda * (v[(i, k)] + sum(k))).abs() < 1e-13);
                let dot = (0..N).map(|r| v[(r, i)] * v[(r, k)]).sum::<f64>();
                assert!((dot + sum(i) * sum(k) - f64::from(i == k)).abs() < 1e-13);
            }
        }
    }

    #[test]
    fn scipy_discrete_lyapunov_follows_a_nilpotent_shift() {
        // A^9 = 0 despite transient growth. Each term shifts Q down and right.
        let a = Mat::from_fn(9, 9, |i, j| if i == j + 1 { -2. } else { 0. });
        for weight in [-3., 1.] {
            let q = Mat::from_fn(9, 9, |i, j| match (i, j) {
                (0, 1) => 1.,
                (1, 0) => weight,
                _ => 0.,
            });
            let x = solve_discrete_lyapunov(a.as_ref(), q.as_ref()).unwrap();
            for i in 0usize..9 {
                for j in 0usize..9 {
                    let expected = if i.abs_diff(j) == 1 {
                        4f64.powi(i.min(j) as i32) * if i > j { weight } else { 1. }
                    } else {
                        0.
                    };
                    assert_eq!(x[(i, j)], expected);
                    if weight == 1. {
                        assert_eq!(x[(i, j)].to_bits(), x[(j, i)].to_bits());
                    }
                }
            }
        }
    }

    #[test]
    fn scipy_discrete_sylvester_rejects_resonance_for_both_rhs_classes() {
        // The last row of A and first column of B make (X - AXB)[1,0] identically zero.
        let a = Mat::from_col_major_slice(&[0.25, 0., -1., 2.], 2, 2).unwrap();
        let b = Mat::from_col_major_slice(&[0.5, 0., 0., 1., 0., 0., 0., 0., -0.25], 3, 3).unwrap();
        for entry in [0., 1.] {
            // With entry zero, X = e0 e2^T solves the equation nonuniquely.
            let c = Mat::from_fn(2, 3, |i, j| match (i, j) {
                (0, 2) => 17. / 16.,
                (1, 0) => entry,
                _ => 0.,
            });
            assert!(matches!(
                solve_discrete_sylvester(a.as_ref(), b.as_ref(), c.as_ref()),
                Err(Error::SingularMatrix { .. })
            ));
        }
    }
}

#[cfg(feature = "sparse")]
mod sparse {
    use linearspan::{BandedCholesky, CscMat, SparseCholesky};
    use linearspan_sparse as _;

    #[test]
    fn scipy_pentadiagonal_solve_separates_low_and_high_frequencies() {
        // Square the Dirichlet second difference. Only the endpoint diagonals differ.
        const N: usize = 17;
        let mut diag = [6.; N];
        diag[0] = 5.;
        diag[N - 1] = 5.;
        let chol = BandedCholesky::factor(&[&diag, &[-4.; N - 1], &[1.; N - 2]]).unwrap();
        for k in [1, N] {
            let theta = std::f64::consts::PI * k as f64 / (N + 1) as f64;
            let eigenvalue = (2. - 2. * theta.cos()).powi(2);
            let mode = std::array::from_fn::<_, N, _>(|i| (theta * (i + 1) as f64).sin());
            let x = chol.solve(&mode.map(|v| eigenvalue * v)).unwrap();
            for i in 0..N {
                assert!((x[i] - mode[i]).abs() < 1e-11, "mode {k}, row {i}");
            }
        }
    }

    #[test]
    fn scipy_sparse_permutation_restores_disconnected_paths() {
        // Relabel two paths of unequal lengths, then solve for every inverse column.
        let p = |i: usize| (7 * i + 3) % 19;
        let mut entries = Vec::new();
        for i in 0..19 {
            entries.push((p(i), p(i), 2.));
            if i != 0 && i != 8 {
                entries.push((p(i), p(i - 1), -1.));
                entries.push((p(i - 1), p(i), -1.));
            }
        }
        let a = CscMat::from_triplets(19, 19, &entries).unwrap();
        let chol = SparseCholesky::factor(&a).unwrap();
        for j in 0..19 {
            assert_eq!(chol.inv_perm()[chol.perm()[j]], j);
            let (start, end) = if j < 8 { (0, 8) } else { (8, 19) };
            let mut rhs = [0.; 19];
            rhs[p(j)] = (end - start + 1) as f64;
            let x = chol.solve(&rhs).unwrap();
            for i in 0usize..19 {
                let expected = if (start..end).contains(&i) {
                    ((i.min(j) - start + 1) * (end - i.max(j))) as f64
                } else {
                    0.
                };
                assert!((x[p(i)] - expected).abs() < 1e-12, "row {i}, column {j}");
            }
        }
    }
}
