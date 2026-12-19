use linearspan_blas::gemm;
use linearspan_core::{Complex64, Error, Mat, MatRef, Par, frobenius_norm};

use super::{RealSchur, real_eigenvalues, solve_2x2};
use crate::Lu;

fn verify_schur_invariants(a: MatRef<'_, f64>, schur: &RealSchur, tol: f64) {
    let n = a.nrows();
    assert_eq!(schur.len(), n);
    assert!(!schur.is_empty());
    let z = schur.z();
    let t = schur.t();

    // Measure the residual independently of checked GEMM. Entries of
    // Z^T Z off the diagonal can be smaller than the least subnormal.
    // Keep the exponent through cancellation before rounding for the norm.
    let product = |left: MatRef<'_, f64>, right: MatRef<'_, f64>| {
        Mat::from_fn(n, n, |i, j| {
            let (m, e) = linearspan_core::exact::scaled_triple_sum(
                (0..n).map(|k| [left[(i, k)], right[(k, j)], 1.]),
            )
            .unwrap();
            linearspan_core::norm::scale_by_pow2_exp(m, e)
        })
    };
    // 1. Orthogonality ||Z^T Z - I||_F <= tol.
    let ztz = product(z.transpose(), z);
    let mut ortho_diff = ztz;
    for i in 0..n {
        ortho_diff[(i, i)] -= 1.0;
    }
    let ortho_err = frobenius_norm(ortho_diff.as_ref()).unwrap();
    assert!(
        ortho_err <= tol,
        "orthogonality error ||Z^T Z - I||_F = {ortho_err:e} > {tol:e} (n={n})"
    );

    // 2. Canonical quasi-upper-triangular structure of T.
    let mut i = 0_usize;
    while i < n {
        if i + 1 < n && t[(i + 1, i)] != 0.0 {
            // Must be canonical 2x2 complex block: T[i,i] == T[i+1,i+1] and b, c nonzero with opposite signs
            // (check signum() rather than `b * c < 0.0`, which underflows to -0.0 at 1e-300 / subnormals!).
            assert_eq!(t[(i, i)].to_bits(), t[(i + 1, i + 1)].to_bits());
            assert!(t[(i, i + 1)] != 0.0 && t[(i, i + 1)].signum() != t[(i + 1, i)].signum());
            for r in (i + 2)..n {
                assert_eq!(t[(r, i)], 0.0);
                assert_eq!(t[(r, i + 1)], 0.0);
            }
            i += 2;
        } else {
            for r in (i + 1)..n {
                assert_eq!(t[(r, i)], 0.0);
            }
            i += 1;
        }
    }

    // 3. Backward reconstruction ||A - Z T Z^T||_F / ||A||_F <= tol.
    let zt = product(z, t);
    let ztzt = product(zt.as_ref(), z.transpose());
    let diff = Mat::from_fn(n, n, |r, c| a[(r, c)] - ztzt[(r, c)]);
    let a_norm = frobenius_norm(a).unwrap();
    let rel_err = if a_norm > 0.0 {
        frobenius_norm(diff.as_ref()).unwrap() / a_norm
    } else {
        frobenius_norm(diff.as_ref()).unwrap()
    };
    assert!(
        rel_err <= tol,
        "reconstruction error ||A - Z T Z^T||_F / ||A||_F = {rel_err:e} > {tol:e} (n={n})"
    );

    // 4. Trace == sum(eigenvalues).
    let tr_a: f64 = (0..n).map(|k| a[(k, k)]).sum();
    let sum_re: f64 = schur.eigenvalues().iter().map(|z| z.re).sum();
    let sum_im: f64 = schur.eigenvalues().iter().map(|z| z.im).sum();
    assert!(
        (tr_a - sum_re).abs() <= 10.0 * tol * a_norm.max(1.0),
        "trace mismatch: tr(A)={tr_a}, sum(re)={sum_re}"
    );
    assert!(sum_im.abs() <= 10.0 * tol * a_norm.max(1.0));
}

fn assert_eigs_multiset_close(got: &[Complex64], expected: &[Complex64], tol: f64) {
    assert_eq!(got.len(), expected.len());
    let mut used = vec![false; expected.len()];
    for &g in got {
        let mut best_idx = 0;
        let mut best_dist = f64::INFINITY;
        for (idx, &e) in expected.iter().enumerate() {
            if !used[idx] {
                let d = (g - e).norm();
                if d < best_dist {
                    best_dist = d;
                    best_idx = idx;
                }
            }
        }
        used[best_idx] = true;
        assert!(
            best_dist <= tol,
            "unmatched eigenvalue {g}: closest expected {} at dist {best_dist:e} > {tol:e}",
            expected[best_idx]
        );
    }
}

#[test]
fn dlanv2_canonical_2x2_covers_real_defective_asymmetric_and_complex_blocks() {
    let cases = [
        (2.0_f64, 3.0, 0.0, -1.0), // already upper triangular
        (2.0, 0.0, -4.0, 5.0),     // lower triangular
        (1.0, 1.0, 0.0, 1.0),      // defective Jordan [[1, 1], [0, 1]]
        (3.0, -1.0, 1.0, 1.0),     // non-triangular defective (lambda = 2, 2)
        (2.0, -1e-15, 1e15, 0.0),  // 10^30 scale asymmetry defective
        (4.0, -5.0, 2.0, 0.0),     // skewed complex 2 +- i sqrt(6)
        (0.0, -2.5, 2.5, 0.0),     // pure rotation +- 2.5 i
        (1.5, 2.0, 3.0, -0.5),     // real distinct
    ];
    for (a, b, c, d) in cases {
        let s = solve_2x2(a, b, c, d, true).unwrap();
        assert!((s.cs * s.cs + s.sn * s.sn - 1.0).abs() <= 1e-14);
        // Verify G * M * G^T == M_out
        let m = Mat::from_row_major_slice(&[a, b, c, d], 2, 2).unwrap();
        let g = Mat::from_row_major_slice(&[s.cs, s.sn, -s.sn, s.cs], 2, 2).unwrap();
        let gm = gemm(g.as_ref(), m.as_ref(), Par::Seq).unwrap();
        let gmgt = gemm(gm.as_ref(), g.as_ref().transpose(), Par::Seq).unwrap();
        let out = Mat::from_row_major_slice(&[s.a, s.b, s.c, s.d], 2, 2).unwrap();
        let diff = Mat::from_fn(2, 2, |i, j| gmgt[(i, j)] - out[(i, j)]);
        let norm_m = frobenius_norm(m.as_ref()).unwrap().max(1.0);
        assert!(frobenius_norm(diff.as_ref()).unwrap() <= 1e-14 * norm_m);
        if s.eig1.im == 0.0 {
            assert_eq!(s.c, 0.0);
        } else {
            assert_eq!(s.a.to_bits(), s.d.to_bits());
            assert!(s.b * s.c < 0.0);
        }
    }
}

#[test]
fn small_1x1_2x2_jordan_and_badly_scaled_var_companion_matrices() {
    // n = 1
    let a1 = Mat::from_row_major_slice(&[-3.75], 1, 1).unwrap();
    let s1 = RealSchur::factor(a1.as_ref()).unwrap();
    verify_schur_invariants(a1.as_ref(), &s1, 1e-14);
    assert_eq!(s1.eigenvalues(), &[Complex64::from_real(-3.75)]);
    assert_eq!(
        real_eigenvalues(a1.as_ref()).unwrap(),
        vec![Complex64::from_real(-3.75)]
    );

    // n = 2: real distinct, repeated, complex conjugate, defective Jordan [[1, 1], [0, 1]]
    for (mat_data, expected) in [
        (
            [4.0, 1.0, 2.0, 3.0],
            [Complex64::from_real(2.0), Complex64::from_real(5.0)],
        ),
        (
            [1.0, 1.0, 0.0, 1.0],
            [Complex64::from_real(1.0), Complex64::from_real(1.0)],
        ),
        (
            [3.0, -1.0, 1.0, 1.0],
            [Complex64::from_real(2.0), Complex64::from_real(2.0)],
        ),
        (
            [1.0, -2.0, 2.0, 1.0],
            [Complex64::new(1.0, -2.0), Complex64::new(1.0, 2.0)],
        ),
    ] {
        let m = Mat::from_row_major_slice(&mat_data, 2, 2).unwrap();
        let schur = RealSchur::factor(m.as_ref()).unwrap();
        verify_schur_invariants(m.as_ref(), &schur, 1e-13);
        let got_e = real_eigenvalues(m.as_ref()).unwrap();
        assert_eigs_multiset_close(schur.eigenvalues(), &expected, 1e-13);
        assert_eigs_multiset_close(&got_e, &expected, 1e-13);
    }

    // VAR companion matrices: roots strictly inside (0.8, 0.6 +- 0.5i), on (1.0),
    // and outside (1.25) the unit circle, plus badly scaled state variables (a factor of `1e20`).
    // Polynomial (z - 0.8)(z - 1.0)(z - 1.25)(z^2 - 1.2z + 0.61):
    // roots = 0.8, 1.0, 1.25, 0.6 + 0.5i, 0.6 - 0.5i.
    // Expand:
    // (z - 0.8)(z - 1.25) = z^2 - 2.05 z + 1.0
    // (z^2 - 2.05 z + 1.0)(z - 1.0) = z^3 - 3.05 z^2 + 3.05 z - 1.0
    // Multiply by (z^2 - 1.2 z + 0.61):
    // z^5 + (-3.05 - 1.2) z^4 + (3.05 + 3.66 + 0.61) z^3 + (-1.0 - 3.66 - 1.8605) z^2
    //     + (1.2 + 1.8605) z - 0.61
    // = z^5 - 4.25 z^4 + 7.32 z^3 - 6.5205 z^2 + 3.0605 z - 0.61
    let phi = [4.25_f64, -7.32, 6.5205, -3.0605, 0.61];
    let mut comp = Mat::<f64>::zeros(5, 5);
    for j in 0..5 {
        comp[(0, j)] = phi[j];
    }
    for i in 1..5 {
        comp[(i, i - 1)] = 1.0;
    }
    let schur_c = RealSchur::factor(comp.as_ref()).unwrap();
    verify_schur_invariants(comp.as_ref(), &schur_c, 1e-13);

    // Badly scaled similarity transform D^{-1} * comp * D with D = diag(1, 1e5, 1e10, 1e15, 1e20)
    // where unbalanced QR loses accuracy while Osborne-balanced `real_eigenvalues` stays tight!
    let d_scales = [1.0_f64, 1e5, 1e10, 1e15, 1e20];
    let comp_bad = Mat::from_fn(5, 5, |i, j| comp[(i, j)] * (d_scales[j] / d_scales[i]));
    let eigs_bad = real_eigenvalues(comp_bad.as_ref()).unwrap();
    let expected_roots = [
        Complex64::new(0.6, -0.5),
        Complex64::new(0.6, 0.5),
        Complex64::from_real(0.8),
        Complex64::from_real(1.0),
        Complex64::from_real(1.25),
    ];
    assert_eigs_multiset_close(&eigs_bad, &expected_roots, 1e-12);
}

#[test]
fn orthogonal_rotation_frank_grcar_wilkinson_and_extreme_scales() {
    // 1. Block orthogonal rotation matrix (n = 17: 8 planar rotations + 1 reflection = -1),
    // exercising zero-diagonal cyclic Hessenberg blocks and exceptional shifts!
    let n_rot = 17;
    let mut rot = Mat::<f64>::zeros(n_rot, n_rot);
    for b in 0..8 {
        let theta = 0.23 * ((b + 1) as f64);
        let (c, s) = (theta.cos(), theta.sin());
        rot[(2 * b, 2 * b)] = c;
        rot[(2 * b, 2 * b + 1)] = -s;
        rot[(2 * b + 1, 2 * b)] = s;
        rot[(2 * b + 1, 2 * b + 1)] = c;
    }
    rot[(16, 16)] = -1.0;
    let schur_rot = RealSchur::factor(rot.as_ref()).unwrap();
    verify_schur_invariants(rot.as_ref(), &schur_rot, 1e-13);
    for eig in schur_rot.eigenvalues() {
        assert!((eig.norm() - 1.0).abs() <= 1e-13);
    }

    // 1b. Classic Francis zero-shift trap: cyclic permutation matrices P_12 (even) & P_13 (odd),
    // whose eigenvalues are the exact n-th roots of unity exp(2*pi*i*k/n)!
    for n_cyc in [12_usize, 13_usize] {
        let mut cyc = Mat::<f64>::zeros(n_cyc, n_cyc);
        cyc[(0, n_cyc - 1)] = 1.0;
        for i in 1..n_cyc {
            cyc[(i, i - 1)] = 1.0;
        }
        let schur_cyc = RealSchur::factor(cyc.to_row_major().as_ref()).unwrap();
        verify_schur_invariants(cyc.as_ref(), &schur_cyc, 1e-13);
        let got_cyc = real_eigenvalues(cyc.as_ref()).unwrap();
        let exp_cyc: Vec<Complex64> = (0..n_cyc)
            .map(|k| {
                let ang = 2.0 * core::f64::consts::PI * (k as f64) / (n_cyc as f64);
                Complex64::new(ang.cos(), ang.sin())
            })
            .collect();
        assert_eigs_multiset_close(schur_cyc.eigenvalues(), &exp_cyc, 1e-13);
        assert_eigs_multiset_close(&got_cyc, &exp_cyc, 1e-13);
    }

    // 2. Grcar nonsymmetric matrix (n = 36, subdiagonal -1, diagonal 1, 3 superdiagonals +1:
    // classic highly non-normal complex-spectrum benchmark) + determinant check!
    let n_grcar = 36;
    let grcar = Mat::from_fn(n_grcar, n_grcar, |i, j| {
        if i == j + 1 {
            -1.0
        } else if j >= i && j <= i + 3 {
            1.0
        } else {
            0.0
        }
    });
    let schur_g = RealSchur::factor(grcar.as_ref()).unwrap();
    verify_schur_invariants(grcar.as_ref(), &schur_g, 1e-13);
    let (lu_sign, lu_log_det) = Lu::factor(grcar.as_ref()).unwrap().log_abs_det();
    let eig_log_det: f64 = schur_g.eigenvalues().iter().map(|z| z.norm().ln()).sum();
    let neg_real_cnt = schur_g
        .eigenvalues()
        .iter()
        .filter(|z| z.im == 0.0 && z.re < 0.0)
        .count();
    let eig_sign = if neg_real_cnt % 2 == 0 { 1.0 } else { -1.0 };
    assert_eq!(eig_sign, lu_sign);
    assert!((eig_log_det - lu_log_det).abs() <= 1e-11 * lu_log_det.abs().max(1.0));

    // 3. Frank upper-Hessenberg matrix (n = 16) and Wilkinson nonsymmetric perturbed matrix (n = 50).
    let n_frank = 16;
    let frank = Mat::from_fn(n_frank, n_frank, |i, j| {
        if i > j + 1 {
            0.0
        } else {
            (n_frank - i.max(j)) as f64
        }
    });
    let schur_f = RealSchur::factor(frank.as_ref()).unwrap();
    verify_schur_invariants(frank.as_ref(), &schur_f, 1e-13);

    let n_wilk = 50;
    let wilk = Mat::from_fn(n_wilk, n_wilk, |i, j| {
        let mid = (n_wilk as f64 - 1.0) * 0.5;
        if i == j {
            (i as f64 - mid).abs()
        } else if i == j + 1 {
            1.0
        } else if j == i + 1 {
            -0.85
        } else if j == i + 2 {
            0.25
        } else {
            0.0
        }
    });
    let schur_w = RealSchur::factor(wilk.as_ref()).unwrap();
    verify_schur_invariants(wilk.as_ref(), &schur_w, 1e-13);

    // Compare RealSchur eigenvalues vs Osborne-balanced `real_eigenvalues` on n = 50.
    let ew2 = real_eigenvalues(wilk.as_ref()).unwrap();
    assert_eigs_multiset_close(schur_w.eigenvalues(), &ew2, 1e-11);

    // 4. Extreme scales: 1e-300, 1e300, and deep subnormals f64::from_bits(1).
    for scale in [1e-300_f64, 1e300] {
        let a_ext = Mat::from_row_major_slice(
            &[
                2.0 * scale,
                -3.0 * scale,
                0.5 * scale,
                3.0 * scale,
                2.0 * scale,
                -scale,
                0.0,
                0.0,
                -4.0 * scale,
            ],
            3,
            3,
        )
        .unwrap();
        let s_ext = RealSchur::factor(a_ext.as_ref()).unwrap();
        verify_schur_invariants(a_ext.as_ref(), &s_ext, 1e-13);
        let e_ext = real_eigenvalues(a_ext.as_ref()).unwrap();
        let exp_ext = [
            Complex64::from_real(-4.0 * scale),
            Complex64::new(2.0 * scale, -3.0 * scale),
            Complex64::new(2.0 * scale, 3.0 * scale),
        ];
        assert_eigs_multiset_close(&e_ext, &exp_ext, 1e-13 * scale);
    }

    // Subnormal complex rotation: [[0, -2*min_sub], [2*min_sub, 0]] -> +- 2*min_sub * i!
    let min_sub = f64::from_bits(1);
    let sub_rot =
        Mat::from_row_major_slice(&[0.0, -2.0 * min_sub, 2.0 * min_sub, 0.0], 2, 2).unwrap();
    let s_sub = RealSchur::factor(sub_rot.as_ref()).unwrap();
    verify_schur_invariants(sub_rot.as_ref(), &s_sub, 1e-13);
    assert_eigs_multiset_close(
        s_sub.eigenvalues(),
        &[
            Complex64::new(0.0, -2.0 * min_sub),
            Complex64::new(0.0, 2.0 * min_sub),
        ],
        0.0,
    );

    // Fail-closed validation checks: empty, non-square, NaN/Inf, and eigenvalue overflow.
    assert!(matches!(
        RealSchur::factor(Mat::<f64>::zeros(0, 0).as_ref()),
        Err(Error::InvalidInput { .. })
    ));
    assert!(matches!(
        real_eigenvalues(Mat::<f64>::zeros(2, 3).as_ref()),
        Err(Error::DimensionMismatch { .. })
    ));
    let nan_m = Mat::from_row_major_slice(&[1.0, f64::NAN, 0.0, 1.0], 2, 2).unwrap();
    assert!(matches!(
        RealSchur::factor(nan_m.as_ref()),
        Err(Error::NonFiniteInput { index: 2, .. }) // col-major (0, 1) -> col 1 * 2 + 0 = 2
    ));
    let overflow_eig =
        Mat::from_row_major_slice(&[1.2e308, 1.2e308, 1.2e308, 1.2e308], 2, 2).unwrap();
    assert!(matches!(
        real_eigenvalues(overflow_eig.as_ref()), // lambda = 2.4e308 > f64::MAX
        Err(Error::NumericalInstability { .. })
    ));
}

#[test]
fn unit_changes_preserve_rotations_and_real_pairs() {
    // A^2 = +/-r^2 I. The tiny off-diagonal controls stability.
    for p in [0, 32, 40, 538, 548, 600, 1023] {
        let b = 2.0_f64.powi(p);
        for r in [0.5_f64, 1.0, 2.0] {
            let c = r * r / b;
            for (b, c) in [(b, c), (c, b)] {
                let a = Mat::from_row_major_slice(&[0.0, b, -c, 0.0], 2, 2).unwrap();
                let schur = RealSchur::factor(a.as_ref()).unwrap();
                verify_schur_invariants(a.as_ref(), &schur, 1e-13);
                let pair = [Complex64::new(0.0, r), Complex64::new(0.0, -r)];
                assert_eq!(schur.eigenvalues(), pair);
                assert_eq!(real_eigenvalues(a.as_ref()).unwrap(), pair);
                assert_eq!(schur.t()[(0, 1)], b);
                assert_eq!(schur.t()[(1, 0)], -c);

                let a = Mat::from_row_major_slice(&[0.0, b, c, 0.0], 2, 2).unwrap();
                let schur = RealSchur::factor(a.as_ref()).unwrap();
                verify_schur_invariants(a.as_ref(), &schur, 1e-13);
                let pair = [Complex64::from_real(r), Complex64::from_real(-r)];
                assert_eigs_multiset_close(schur.eigenvalues(), &pair, 0.0);
                assert_eigs_multiset_close(&real_eigenvalues(a.as_ref()).unwrap(), &pair, 0.0);
            }
        }
    }
}

#[test]
fn balanced_cycle_and_isolated_tail_keep_orthogonal_schur_vectors() {
    let im = 0.5 * 3.0_f64.sqrt();
    let expected = [
        Complex64::from_real(2.0),
        Complex64::new(0.5, im),
        Complex64::new(0.5, -im),
    ];
    // A weighted cycle satisfies (A-I)^3=I. Its spectrum survives
    // changes of units, even where individual off-diagonals underflow
    // under a naive shift by the largest exponent.
    for p in [40, 600, 980] {
        let b = 2.0_f64.powi(p);
        let c = b.recip();
        let a =
            Mat::from_row_major_slice(&[1.0, 0.0, b, c, 1.0, 0.0, 0.0, 1.0, 1.0], 3, 3).unwrap();
        for order in [
            [0, 1, 2],
            [0, 2, 1],
            [1, 0, 2],
            [1, 2, 0],
            [2, 1, 0],
            [2, 0, 1],
        ] {
            let m = Mat::from_fn(3, 3, |i, j| a[(order[i], order[j])]);
            let schur = RealSchur::factor(m.as_ref()).unwrap();
            verify_schur_invariants(m.as_ref(), &schur, 1e-13);
            assert_eigs_multiset_close(schur.eigenvalues(), &expected, 1e-13);
            assert_eigs_multiset_close(&real_eigenvalues(m.as_ref()).unwrap(), &expected, 1e-13);
        }
        let m = Mat::from_row_major_slice(&[3.0, 1.0, 2.0, 0.0, 0.0, b, 0.0, -4.0 * c, 0.0], 3, 3)
            .unwrap();
        let s = RealSchur::factor(m.as_ref()).unwrap();
        verify_schur_invariants(m.as_ref(), &s, 1e-13);
        let tail = [
            Complex64::from_real(3.0),
            Complex64::new(0.0, 2.0),
            Complex64::new(0.0, -2.0),
        ];
        assert_eq!(s.eigenvalues(), tail);
        assert_eq!(real_eigenvalues(m.as_ref()).unwrap(), tail);
    }
}

#[test]
fn exact_discriminant_and_unrepresentable_schur_entries() {
    let u = f64::EPSILON;
    // Rounded b*c would make the first pair a double zero. Rounding
    // a-d first would incorrectly erase the second pair's imaginary part.
    for (entries, pair) in [
        (
            [1.0, 1.0 + u, -(1.0 - u), -1.0],
            [Complex64::from_real(u), Complex64::from_real(-u)],
        ),
        (
            [2.0, 1.0, -1.0, u * u],
            [Complex64::new(1.0, u), Complex64::new(1.0, -u)],
        ),
        ([1.0, 1.0, -1.0, -1.0], [Complex64::from_real(0.0); 2]),
    ] {
        let a = Mat::from_row_major_slice(&entries, 2, 2).unwrap();
        let s = RealSchur::factor(a.as_ref()).unwrap();
        verify_schur_invariants(a.as_ref(), &s, 1e-13);
        assert_eigs_multiset_close(s.eigenvalues(), &pair, u * u);
        assert_eigs_multiset_close(&real_eigenvalues(a.as_ref()).unwrap(), &pair, u * u);
    }
    let tiny = f64::from_bits(1);
    let a = Mat::from_row_major_slice(&[0.0, f64::MAX, -tiny, 0.0], 2, 2).unwrap();
    let pair = RealSchur::factor(a.as_ref()).unwrap();
    let im = (f64::MAX * tiny).sqrt();
    let expected = [Complex64::new(0.0, im), Complex64::new(0.0, -im)];
    assert_eq!(pair.eigenvalues(), expected);
    assert_eq!(real_eigenvalues(a.as_ref()).unwrap(), expected);
    assert_eq!(pair.t()[(1, 0)], -tiny);
    // A nonzero root strictly below half a subnormal cannot be stored.
    let a = Mat::from_row_major_slice(&[1.0, tiny, tiny, 0.0], 2, 2).unwrap();
    assert!(matches!(
        RealSchur::factor(a.as_ref()),
        Err(Error::NumericalInstability { .. })
    ));
    assert!(matches!(
        real_eigenvalues(a.as_ref()),
        Err(Error::NumericalInstability { .. })
    ));
    // The roots are representable but a canonical orthogonal block
    // would need a subdiagonal smaller than half a subnormal.
    let a = Mat::from_row_major_slice(&[1.0, 1.0, -0.25, tiny], 2, 2).unwrap();
    assert!(matches!(
        RealSchur::factor(a.as_ref()),
        Err(Error::NumericalInstability { .. })
    ));
    let roots = real_eigenvalues(a.as_ref()).unwrap();
    let im = 0.5_f64.sqrt() * 2.0_f64.powi(-537);
    assert_eq!(roots, [Complex64::new(0.5, im), Complex64::new(0.5, -im)]);
}

#[test]
fn reject_nonfinite_entries_before_permutation_isolation() {
    for x in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let a = Mat::from_row_major_slice(&[1.0, x, 0.0, 2.0], 2, 2).unwrap();
        assert!(matches!(
            RealSchur::factor(a.as_ref()),
            Err(Error::NonFiniteInput { index: 2, .. })
        ));
        assert!(matches!(
            real_eigenvalues(a.as_ref()),
            Err(Error::NonFiniteInput { index: 2, .. })
        ));
    }
}

#[test]
fn subnormal_rounding_is_checked_before_reading_the_schur_block() {
    // det = 2^50 * epsilon^2. The smaller root rounds to exactly
    // one subnormal unit, which any downward shift would erase.
    let b = 2.0_f64.powi(25);
    let large = 2.0_f64.powi(1020);
    let u = f64::EPSILON;
    let a = Mat::from_row_major_slice(
        &[2.0_f64.powi(-970), b * (1.0 + u), b * (1.0 - u), large],
        2,
        2,
    )
    .unwrap();
    let expected = [
        Complex64::from_real(f64::from_bits(1)),
        Complex64::from_real(large),
    ];
    assert_eq!(
        RealSchur::factor(a.as_ref()).unwrap().eigenvalues(),
        expected
    );
    assert_eq!(real_eigenvalues(a.as_ref()).unwrap(), expected);

    // Delta = -2^-53. The small off-diagonal of the canonical
    // orthogonal block would be about 2^22/3 subnormal units.
    let b = 1.5 * 2.0_f64.powi(1000);
    let c = -(2.0_f64 / 3.0).next_up() * 2.0_f64.powi(-1000);
    let a = Mat::from_row_major_slice(&[1.0, b, c, -1.0], 2, 2).unwrap();
    assert!(matches!(
        RealSchur::factor(a.as_ref()),
        Err(Error::NumericalInstability { .. })
    ));
    let im = (0.5 * u).sqrt();
    assert_eq!(
        real_eigenvalues(a.as_ref()).unwrap(),
        [Complex64::new(0.0, im), Complex64::new(0.0, -im)]
    );
}

#[test]
fn isolated_large_value_keeps_subnormal_pair_in_its_own_units() {
    // The roots of the trailing block are (1 +/- sqrt(5))/2 times t.
    // Prematurely rounding t/2 to zero loses one unit in the positive root.
    let t = f64::from_bits(1);
    let a = Mat::from_row_major_slice(&[f64::MAX, 0.0, 0.0, 0.0, t, t, 0.0, t, 0.0], 3, 3).unwrap();
    let expected = [f64::MAX, 2.0 * t, -t].map(Complex64::from_real);
    assert_eq!(
        RealSchur::factor(a.as_ref()).unwrap().eigenvalues(),
        expected
    );
    assert_eq!(real_eigenvalues(a.as_ref()).unwrap(), expected);
}
