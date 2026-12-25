//! Shared regression fixtures for the two direct sparse SPD paths.
#![allow(
    clippy::unwrap_used,
    reason = "fixed lower triangles and expected SPD fixtures"
)]

use linearspan_blas as _;
use linearspan_core::{Error, Mat, Result, Workspace};
use linearspan_sparse::{
    BandedCholesky, CscMat, SparseCholesky, SymbolicSparseCholesky, sparse_spd_trace_ainv_b,
};

fn factors(bands: &[&[f64]]) -> (Result<BandedCholesky>, Result<SparseCholesky>) {
    let n = bands[0].len();
    let mut lower = Vec::new();
    for (k, band) in bands.iter().enumerate() {
        for (j, &x) in band.iter().enumerate() {
            if x != 0.0 {
                lower.push((j + k, j, x));
            }
        }
    }
    let a = CscMat::from_triplets(n, n, &lower).unwrap();
    (BandedCholesky::factor(bands), SparseCholesky::factor(&a))
}

fn reject(bands: &[&[f64]]) {
    let (b, s) = factors(bands);
    assert!(matches!(b, Err(Error::NotPositiveDefinite { .. })), "{b:?}");
    assert!(matches!(s, Err(Error::NotPositiveDefinite { .. })), "{s:?}");
}

#[test]
fn one_ulp_separates_indefinite_singular_and_positive() {
    // The null vector of 33 I - 11 J is (1,1,1). Perturbing its
    // final diagonal by h gives determinant 363 h and final pivot h.
    for gap in [1, 40] {
        for e in [0, 400] {
            let n = 2 * gap + 1;
            let mut bands: Vec<_> = (0..n).map(|i| vec![0.; n - i]).collect();
            bands[0].fill(1.);
            let high = 2f64.powi(e);
            let low = 2f64.powi(-e);
            bands[0][0] = 22. * high * high;
            bands[0][gap] = 22.;
            bands[gap][0] = -11. * high;
            bands[gap][gap] = -11. * low;
            bands[2 * gap][0] = -11.;
            for d in [22f64.next_down(), 22., 22f64.next_up()] {
                bands[0][2 * gap] = d * low * low;
                let refs: Vec<_> = bands.iter().map(Vec::as_slice).collect();
                if d <= 22. {
                    reject(&refs);
                } else {
                    let (b, s) = factors(&refs);
                    let b = b.unwrap();
                    let expected = (363. * (d - 22.)).ln();
                    assert!(
                        (b.factor_entry(n - 1, n - 1) / ((d - 22.).sqrt() * low) - 1.).abs()
                            < 1e-14
                    );
                    assert!((b.log_det() - expected).abs() < 1e-12);
                    assert!((s.unwrap().log_det() - expected).abs() < 1e-12);
                }
            }
        }
    }
}

#[test]
fn rank_one_block_and_long_singular_gram_chain() {
    reject(&[&[2.; 3], &[2.; 2], &[2.]]);
    // A = 2 B^T B with rows e_i - 2 e_(i+1). The null vector
    // (2^31, ..., 2, 1) amplifies errors long before the last step.
    let mut diagonal = [10.; 32];
    diagonal[0] = 2.;
    diagonal[31] = 8.;
    reject(&[&diagonal, &[-4.; 31]]);
}

#[test]
fn tiny_positive_minor_has_exactly_zero_mixed_edge() {
    let eps = f64::EPSILON;
    let x = 1. + eps;
    let y = 1. + 2f64.powi(-25) + 2. * eps;
    let z = 1. + 2f64.powi(-26) + eps;
    // xy-z² = eps². Row 2 matches row 0 up to its diagonal,
    // so division of the rounded residual by L11 is unreliable.
    let (b, s) = factors(&[&[x, y, 2.], &[z, z], &[x]]);
    let b = b.unwrap();
    assert_eq!(b.factor_entry(2, 1), 0.);
    assert!((b.factor_entry(2, 2) - (2. - x).sqrt()).abs() < 1e-15);
    let expected = 2. * eps.ln() + (2. - x).ln();
    assert!((b.log_det() - expected).abs() < 1e-13);
    let s = s.unwrap();
    assert!((s.log_det() - expected).abs() < 1e-13);
    // Undo the symbolic permutation so the fragile pivot comes
    // second in CSC too. The dense pattern stays unchanged.
    let p = s.perm();
    let mut lower = Vec::new();
    for (i, row) in [[x, z, x], [z, y, z], [x, z, 2.]].iter().enumerate() {
        for j in 0..=i {
            lower.push((p[i].max(p[j]), p[i].min(p[j]), row[j]));
        }
    }
    let a = CscMat::from_triplets(3, 3, &lower).unwrap();
    let aligned = SparseCholesky::factor(&a).unwrap();
    assert_eq!(aligned.perm(), p);
    let mut rhs = [0.; 3];
    rhs[p[2]] = 2. - x;
    let solution = aligned.solve(&rhs).unwrap();
    assert!((solution[p[0]] + 1.).abs() < 1e-14);
    assert_eq!(solution[p[1]], 0.);
    assert!((solution[p[2]] - 1.).abs() < 1e-14);

    // 3-phase refactorization, multi-RHS solve_mat, and Takahashi SelInv on the certified factor:
    let sym = SymbolicSparseCholesky::analyze(a.as_view()).unwrap();
    let mut ws = Workspace::new();
    let mut three_phase = SparseCholesky::factor_with_symbolic(&sym, a.as_view(), &mut ws).unwrap();
    three_phase.refactor_into(a.as_view(), &mut ws).unwrap();
    assert_eq!(three_phase.log_det().to_bits(), aligned.log_det().to_bits());

    let rhs_mat = Mat::from_fn(3, 2, |i, j| if j == 0 { rhs[i] } else { 2.0 * rhs[i] });
    let sol_mat = three_phase.solve_mat(rhs_mat.as_ref()).unwrap();
    for i in 0..3 {
        assert!((sol_mat[(i, 0)] - solution[i]).abs() < 1e-14);
        assert!((sol_mat[(i, 1)] - 2.0 * solution[i]).abs() < 1e-14);
    }

    let sel = three_phase.selected_inverse().unwrap();
    for i in 0..3 {
        for j in 0..3 {
            assert_eq!(
                sel.get(i, j).unwrap().to_bits(),
                sel.get(j, i).unwrap().to_bits()
            );
        }
    }
    // Analytic closed-form entries of A^-1 at kappa(A) ~ 10^32 (where CertifiedColumn certified L_21 = 0):
    let inv_22 = 1.0 / (2.0 - x);
    let inv_11 = x / (eps * eps);
    let inv_10 = -z / (eps * eps);
    let inv_00 = y / (eps * eps) + inv_22;
    assert!((sel.get(p[2], p[2]).unwrap() / inv_22 - 1.0).abs() < 1e-14);
    assert!((sel.get(p[2], p[0]).unwrap() / (-inv_22) - 1.0).abs() < 1e-14);
    assert_eq!(sel.get(p[2], p[1]).unwrap(), 0.0);
    assert!((sel.get(p[1], p[1]).unwrap() / inv_11 - 1.0).abs() < 1e-13);
    assert!((sel.get(p[1], p[0]).unwrap() / inv_10 - 1.0).abs() < 1e-13);
    assert!((sel.get(p[0], p[0]).unwrap() / inv_00 - 1.0).abs() < 1e-13);

    let eye3 = CscMat::from_triplets(3, 3, &[(0, 0, 1.0), (1, 1, 1.0), (2, 2, 1.0)]).unwrap();
    let tr_inv = sparse_spd_trace_ainv_b(&three_phase, eye3.as_view()).unwrap();
    let want_tr_inv = inv_00 + inv_11 + inv_22;
    assert!((tr_inv / want_tr_inv - 1.0).abs() < 1e-13);
}

#[test]
fn supernodal_3d_grid_certifies_nondominant_spd_and_fails_closed_on_indefinite_refactor() {
    for side in [12_usize, 13] {
        let n = side * side * side;
        let build_shifted = |diag_val: f64| -> CscMat {
            let mut triplets = Vec::with_capacity(4 * n);
            for z in 0..side {
                for y in 0..side {
                    for x in 0..side {
                        let u = (z * side + y) * side + x;
                        triplets.push((u, u, diag_val));
                        if x + 1 < side {
                            triplets.push((u + 1, u, -1.0));
                        }
                        if y + 1 < side {
                            triplets.push((u + side, u, -1.0));
                        }
                        if z + 1 < side {
                            triplets.push((u + side * side, u, -1.0));
                        }
                    }
                }
            }
            CscMat::from_triplets(n, n, &triplets).unwrap()
        };

        // 1. Positive definite 3D Dirichlet Laplacian without Gershgorin margin (`diag = 6.0`,
        //    interior off-diagonal sum = `6.0`, SPD because Dirichlet boundary conditions raise the
        //    smallest eigenvalue strictly above 0): exercises the non-dominant `PivotProbe` supernodal
        //    BLAS-3 path across both even (`12^3`) and odd (`13^3`) 3D separator geometries.
        let spd_nondom = build_shifted(6.0);
        let fresh = SparseCholesky::factor(&spd_nondom).unwrap();
        let sym = SymbolicSparseCholesky::analyze(spd_nondom.as_view()).unwrap();
        let mut ws = Workspace::new();
        let mut chol =
            SparseCholesky::factor_with_symbolic(&sym, spd_nondom.as_view(), &mut ws).unwrap();
        assert_eq!(chol.log_det().to_bits(), fresh.log_det().to_bits());

        let rhs: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.17).sin() - 0.25).collect();
        let sol = chol.solve(&rhs).unwrap();
        let mut ax = vec![0.0_f64; n];
        for c in 0..n {
            if let Some((rows, vals)) = spd_nondom.col_entries(c) {
                for (&r, &v) in rows.iter().zip(vals) {
                    ax[r] += v * sol[c];
                    if r != c {
                        ax[c] += v * sol[r];
                    }
                }
            }
        }
        let res_sq: f64 = ax.iter().zip(&rhs).map(|(a, b)| (a - b) * (a - b)).sum();
        let rhs_sq: f64 = rhs.iter().map(|b| b * b).sum();
        assert!((res_sq / rhs_sq).sqrt() <= 1e-12);

        // 2. Indefinite shift (`diag = 5.5 > 0`, all diagonals positive, fails mid-elimination Schur
        //    complement): must reject with `NotPositiveDefinite`, invalidate `chol`, and recover
        //    cleanly to `0`-ULP parity on subsequent valid `refactor_into`.
        let indef = build_shifted(5.5);
        assert!(matches!(
            SparseCholesky::factor(&indef),
            Err(Error::NotPositiveDefinite { .. })
        ));
        assert!(matches!(
            chol.refactor_into(indef.as_view(), &mut ws),
            Err(Error::NotPositiveDefinite { .. })
        ));
        assert!(matches!(chol.solve(&rhs), Err(Error::InvalidInput { .. })));
        assert!(matches!(
            chol.selected_inverse(),
            Err(Error::InvalidInput { .. })
        ));

        chol.refactor_into(spd_nondom.as_view(), &mut ws).unwrap();
        assert_eq!(chol.log_det().to_bits(), fresh.log_det().to_bits());
    }
}

#[test]
fn simplicial_2d_neighboring_grids_certify_dominant_nondominant_and_reject_indefinite() {
    for side in [39_usize, 40, 49, 50, 51] {
        let n = side * side;
        let build_2d_dirichlet = |diag_val: f64| -> CscMat {
            let mut triplets = Vec::with_capacity(3 * n);
            for r in 0..side {
                for c in 0..side {
                    let u = r * side + c;
                    triplets.push((u, u, diag_val));
                    if c + 1 < side {
                        triplets.push((u + 1, u, -1.0));
                    }
                    if r + 1 < side {
                        triplets.push((u + side, u, -1.0));
                    }
                }
            }
            CscMat::from_triplets(n, n, &triplets).unwrap()
        };

        let rhs: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.23).cos() + 0.25).collect();
        // `4.05` has strict Gershgorin margin (4-column dominant panel path); `4.0` has zero
        // interior Gershgorin margin (SPD via Dirichlet boundary, exercising `PivotProbe` path).
        let spd_dom = build_2d_dirichlet(4.05);
        let spd_nondom = build_2d_dirichlet(4.0);
        let sym = SymbolicSparseCholesky::analyze(spd_dom.as_view()).unwrap();
        let mut ws = Workspace::new();

        for mat in [&spd_dom, &spd_nondom] {
            let fresh = SparseCholesky::factor(mat).unwrap();
            let mut three_phase =
                SparseCholesky::factor_with_symbolic(&sym, mat.as_view(), &mut ws).unwrap();
            assert_eq!(fresh.log_det().to_bits(), three_phase.log_det().to_bits());
            let sol = fresh.solve(&rhs).unwrap();
            let sol_3p = three_phase.solve(&rhs).unwrap();
            assert_eq!(sol, sol_3p);

            let mut ax = vec![0.0_f64; n];
            for c in 0..n {
                if let Some((rows, vals)) = mat.col_entries(c) {
                    for (&r, &v) in rows.iter().zip(vals) {
                        ax[r] += v * sol[c];
                        if r != c {
                            ax[c] += v * sol[r];
                        }
                    }
                }
            }
            let res_sq: f64 = ax.iter().zip(&rhs).map(|(a, b)| (a - b) * (a - b)).sum();
            let rhs_sq: f64 = rhs.iter().map(|b| b * b).sum();
            assert!((res_sq / rhs_sq).sqrt() <= 1e-12);

            // Positive-diagonal indefinite shift (`diag = 3.5 > 0`, fails mid-elimination Schur
            // complement): must reject with `NotPositiveDefinite` and recover on valid `refactor_into`.
            let indef = build_2d_dirichlet(3.5);
            assert!(matches!(
                three_phase.refactor_into(indef.as_view(), &mut ws),
                Err(Error::NotPositiveDefinite { .. })
            ));
            assert!(matches!(
                three_phase.solve(&rhs),
                Err(Error::InvalidInput { .. })
            ));
            three_phase.refactor_into(mat.as_view(), &mut ws).unwrap();
            assert_eq!(three_phase.log_det().to_bits(), fresh.log_det().to_bits());
        }
    }
}
