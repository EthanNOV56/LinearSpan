//! Public dense regressions with analytic solution spaces and spectral projectors.
#![forbid(unsafe_code)]

use linearspan as _;
use linearspan_blas as _;
use linearspan_core as _;
#[cfg(feature = "fft")]
use linearspan_fft as _;
#[cfg(feature = "sparse")]
use linearspan_sparse as _;
#[cfg(feature = "vml")]
use linearspan_vml as _;

#[cfg(feature = "dense")]
mod dense {
    use linearspan::{ColPivQr, Mat, MatRef, SymEig, ThinSvd};
    use linearspan_dense as _;

    fn close(actual: f64, expected: f64) {
        assert!(
            (actual - expected).abs() <= 1e-12,
            "got {actual:e}, expected {expected:e}"
        );
    }

    fn product(a: MatRef<'_, f64>, b: MatRef<'_, f64>) -> Mat<f64> {
        assert_eq!(a.ncols(), b.nrows());
        Mat::from_fn(a.nrows(), b.ncols(), |i, j| {
            (0..a.ncols()).map(|k| a[(i, k)] * b[(k, j)]).sum()
        })
    }

    fn same(a: MatRef<'_, f64>, b: MatRef<'_, f64>) {
        assert_eq!(a.shape(), b.shape());
        for j in 0..a.ncols() {
            for i in 0..a.nrows() {
                close(a[(i, j)], b[(i, j)]);
            }
        }
    }

    #[test]
    fn deficient_multi_rhs_separates_basic_and_minimum_norm_solutions() {
        // The first two columns span the design. The remaining columns are
        // 2x-y and x+3y, giving two independent kernel directions.
        let a = Mat::from_fn(6, 4, |i, j| {
            let x = [1., 0., 1., -1., 2., 1.][i];
            let y = [0., 1., 1., 2., 1., -1.][i];
            [x, y, 2. * x - y, x + 3. * y][j]
        });
        // The noise direction is perpendicular to both x and y.
        let b = Mat::from_fn(6, 3, |i, j| {
            let e = [-1., -1., 1., 0., 0., 0.][i];
            [a[(i, 0)], a[(i, 1)] + 2. * e, a[(i, 0)] - a[(i, 1)] - e][j]
        });
        let qr = ColPivQr::factor(a.as_ref()).unwrap();
        let svd = ThinSvd::factor_thin(a.as_ref()).unwrap();
        assert_eq!(qr.rank(), 2);
        assert_eq!(svd.rank(None).unwrap(), 2);
        let basic = qr.solve_ls_mat(b.as_ref()).unwrap();
        let min = svd.solve_ls_mat(b.as_ref(), None).unwrap();
        let fit = product(a.as_ref(), basic.as_ref());
        same(fit.as_ref(), product(a.as_ref(), min.as_ref()).as_ref());
        for j in 0..3 {
            for &i in &qr.pivot_order()[qr.rank()..] {
                assert_eq!(basic[(i, j)], 0.);
            }
            close(-2. * min[(0, j)] + min[(1, j)] + min[(2, j)], 0.);
            close(-min[(0, j)] - 3. * min[(1, j)] + min[(3, j)], 0.);
            let norm_sq = |m: &Mat<f64>| (0..4).map(|i| m[(i, j)].powi(2)).sum::<f64>();
            assert!(norm_sq(&min) < norm_sq(&basic));
            let residual = |i: usize| fit[(i, j)] - b[(i, j)];
            close((0..6).map(|i| residual(i).powi(2)).sum(), [0., 12., 3.][j]);
            for k in 0..4 {
                close((0..6).map(|i| a[(i, k)] * residual(i)).sum(), 0.);
            }
        }
    }

    fn penrose(a: MatRef<'_, f64>, p: MatRef<'_, f64>) {
        let ap = product(a, p);
        let pa = product(p, a);
        same(product(ap.as_ref(), a).as_ref(), a);
        same(product(pa.as_ref(), p).as_ref(), p);
        same(ap.as_ref(), ap.as_ref().transpose());
        same(pa.as_ref(), pa.as_ref().transpose());
    }

    #[test]
    fn signed_and_positive_part_inverses_follow_distinct_spectral_sums() {
        // Walsh modes give exact dyadic matrices, including repeated singular
        // values from opposite signs. The fourth mode is always in the kernel.
        let modes = |s: [f64; 3]| {
            Mat::from_fn(4, 4, |i, j| {
                let sign = |mask| if (i ^ j) & mask == 0 { 1. } else { -1. };
                (s[0] + s[1] * sign(1) + s[2] * sign(2)) * 0.25
            })
        };
        let a = modes([2., -2., 8.]);
        let svd = ThinSvd::factor_thin(a.as_ref()).unwrap();
        assert_eq!(svd.rank(None).unwrap(), 3);
        let signed = svd.pinv(None).unwrap();
        same(signed.as_ref(), modes([0.5, -0.5, 0.125]).as_ref());
        penrose(a.as_ref(), signed.as_ref());

        let eig = SymEig::factor(a.as_ref()).unwrap();
        let (positive, rank) = eig.psd_pinv_with_rank(None).unwrap();
        assert_eq!(rank, 2);
        same(positive.as_ref(), modes([0.5, 0., 0.125]).as_ref());
        penrose(modes([2., 0., 8.]).as_ref(), positive.as_ref());
        for i in 0..4 {
            for j in 0..i {
                assert_eq!(positive[(i, j)].to_bits(), positive[(j, i)].to_bits());
            }
        }
    }

    fn check_pair(q: MatRef<'_, f64>, first: usize, mode: &[f64]) {
        let m = mode.len();
        let n = 2 * m;
        for i in 0..n {
            for j in 0..n {
                let want = if i / m == j / m {
                    mode[i % m] * mode[j % m]
                } else {
                    0.
                };
                close(
                    q[(i, first)] * q[(j, first)] + q[(i, first + 1)] * q[(j, first + 1)],
                    want,
                );
            }
        }
    }

    // A single coefficient limit cannot bound the aggregate error as n grows.
    fn frobenius_error(actual: MatRef<'_, f64>, reference: MatRef<'_, f64>) -> (f64, f64) {
        assert_eq!(actual.shape(), reference.shape());
        let mut diff = 0.;
        let mut norm = 0.;
        for j in 0..reference.ncols() {
            for i in 0..reference.nrows() {
                diff += (actual[(i, j)] - reference[(i, j)]).powi(2);
                norm += reference[(i, j)].powi(2);
            }
        }
        (diff.sqrt(), norm.sqrt())
    }

    fn check_orthogonal(q: MatRef<'_, f64>) {
        let identity = Mat::from_fn(q.ncols(), q.ncols(), |i, j| f64::from(i == j));
        let (error, _) = frobenius_error(product(q.transpose(), q).as_ref(), identity.as_ref());
        assert!(error <= 1e-13, "absolute orthogonality error {error:e}");
    }

    fn check_factor(left: MatRef<'_, f64>, s: &[f64], right: MatRef<'_, f64>, a: MatRef<'_, f64>) {
        let n = s.len();
        check_orthogonal(left);
        let scaled = Mat::from_fn(n, n, |i, j| left[(i, j)] * s[j]);
        let (error, norm) =
            frobenius_error(product(scaled.as_ref(), right.transpose()).as_ref(), a);
        assert!(
            error / norm <= 1e-13,
            "relative reconstruction error {:e}",
            error / norm
        );
    }

    #[test]
    fn weakly_joined_paths_preserve_pair_projectors_across_solver_crossover() {
        // Two identical path Laplacians linked at corresponding vertices.
        // Each cosine mode yields symmetric and antisymmetric copies with
        // eigenvalues lambda and lambda+2t. Their joint projector is block
        // diagonal even if the solver rotates a numerically unresolved pair.
        for m in [16usize, 64] {
            let n = 2 * m;
            let k = m / 2;
            let theta = std::f64::consts::PI * k as f64 / m as f64;
            let mode: Vec<_> = (0..m)
                .map(|i| (2. / m as f64).sqrt() * ((i as f64 + 0.5) * theta).cos())
                .collect();
            for t in [0., 2. * f64::EPSILON, 2f64.powi(-20)] {
                let a = Mat::from_fn(n, n, |i, j| {
                    if i / m != j / m {
                        return if i % m == j % m { -t } else { 0. };
                    }
                    match i.abs_diff(j) {
                        0 => {
                            if i % m == 0 || i % m == m - 1 {
                                1. + t
                            } else {
                                2. + t
                            }
                        }
                        1 => -1.,
                        _ => 0.,
                    }
                });
                let eig = SymEig::factor(a.as_ref()).unwrap();
                let svd = ThinSvd::factor_thin(a.as_ref()).unwrap();
                for l in 0..m {
                    let lambda = 2. - 2. * (std::f64::consts::PI * l as f64 / m as f64).cos();
                    for (r, value) in [lambda, lambda + 2. * t].into_iter().enumerate() {
                        close(eig.eigenvalues()[2 * l + r], value);
                        close(svd.singular_values()[n - 1 - 2 * l - r], value);
                    }
                }
                let q = eig.eigenvectors();
                check_pair(q, 2 * k, &mode);
                check_factor(q, eig.eigenvalues(), q, a.as_ref());
                for side in [svd.u(), svd.v()] {
                    check_pair(side, n - 2 * k - 2, &mode);
                }
                check_factor(svd.u(), svd.singular_values(), svd.v(), a.as_ref());
                check_orthogonal(svd.v());
            }
        }
    }
}
