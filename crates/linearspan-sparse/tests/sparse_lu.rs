//! Integration tests for [`SparseLu`], [`SymbolicSparseLu`], and [`colamd_order`] /
//! [`colamd_order_csc`] covering nonsymmetric linear systems, symbolic reuse, singularity,
//! pivot-threshold behavior, fail-closed invalidation, exact determinants, and extreme scales.
#![allow(
    clippy::expect_used,
    reason = "integration test fixtures and expected-success checks use expect"
)]

use linearspan_blas as _;
use linearspan_core::norm::scale_by_pow2_exp;
use linearspan_core::{Error, Mat, MatMut, MatRef, Workspace, l2_norm};
use linearspan_sparse::{
    ColamdOrder, CscMat, CscView, SparseLu, SymbolicSparseLu, colamd_order, colamd_order_csc,
    spmv_csc, spmv_t_csc_into,
};

fn rel_residual(a: &CscMat, x: &[f64], b: &[f64]) -> f64 {
    let ax = spmv_csc(a.as_view(), x).expect("spmv_csc");
    let diff: Vec<f64> = ax.iter().zip(b).map(|(u, v)| u - v).collect();
    let denom = l2_norm(b).max(1e-300);
    l2_norm(&diff) / denom
}

fn rel_residual_t(a: &CscMat, x: &[f64], b: &[f64]) -> f64 {
    let mut atx = vec![0.0_f64; a.ncols()];
    spmv_t_csc_into(a.as_view(), x, &mut atx).expect("spmv_t_csc_into");
    let diff: Vec<f64> = atx.iter().zip(b).map(|(u, v)| u - v).collect();
    let denom = l2_norm(b).max(1e-300);
    l2_norm(&diff) / denom
}

/// Build a directed k-nearest-neighbor row-stochastic adjacency matrix `W` on `n` vertices
/// and return `I - rho * W` with identical CSC sparsity pattern for all `rho`.
fn build_directed_knn_i_minus_rho_w(n: usize, k_neighbors: usize, rho: f64) -> CscMat {
    let mut triplets = Vec::with_capacity(n * (k_neighbors + 1));
    let weight = 1.0 / (k_neighbors as f64);
    for i in 0..n {
        triplets.push((i, i, 1.0));
        let mut inserted = 0_usize;
        let mut step = 1_usize;
        while inserted < k_neighbors {
            // Deterministic asymmetric neighbor offset; coprime fallback guarantees termination.
            let offset = if i % 3 == 0 {
                step * 2 + 1
            } else if i % 3 == 1 {
                step * 3 + 2
            } else {
                step * 4 + 1
            };
            let candidate = if step <= n {
                (i + offset) % n
            } else {
                (i + step - n) % n
            };
            if candidate != i
                && !triplets[triplets.len() - inserted..]
                    .iter()
                    .any(|&(_, c, _)| c == candidate)
            {
                triplets.push((i, candidate, -rho * weight));
                inserted += 1;
            }
            step += 1;
        }
    }
    CscMat::from_triplets(n, n, &triplets).expect("valid directed k-NN matrix")
}

/// Reference dense Gaussian elimination with partial pivoting for small `n` (`n <= 24`),
/// returning `(log_abs_det, det_sign, solution)` for `A x = b`.
fn dense_reference_lu(a: &CscMat, b: &[f64]) -> (f64, i8, Vec<f64>) {
    let n = a.nrows();
    assert_eq!(n, a.ncols());
    assert_eq!(n, b.len());
    let mut m = vec![vec![0.0_f64; n]; n];
    for (j, col_window) in a.col_ptr().windows(2).enumerate() {
        for pos in col_window[0]..col_window[1] {
            m[a.row_idx()[pos]][j] += a.values()[pos];
        }
    }
    let mut rhs = b.to_vec();
    let mut sign = 1_i8;
    let mut log_abs_det = 0.0_f64;

    for k in 0..n {
        let mut piv = k;
        let mut best = m[k][k].abs();
        for (i, row) in m.iter().enumerate().skip(k + 1) {
            let v = row[k].abs();
            if v > best {
                best = v;
                piv = i;
            }
        }
        assert!(best > 0.0, "dense reference matrix must be nonsingular");
        if piv != k {
            m.swap(k, piv);
            rhs.swap(k, piv);
            sign = -sign;
        }
        let diag = m[k][k];
        if diag < 0.0 {
            sign = -sign;
        }
        log_abs_det += diag.abs().ln();
        for i in (k + 1)..n {
            let mult = m[i][k] / diag;
            m[i][k] = 0.0;
            for j in (k + 1)..n {
                m[i][j] -= mult * m[k][j];
            }
            rhs[i] -= mult * rhs[k];
        }
    }
    let mut x = vec![0.0_f64; n];
    for k in (0..n).rev() {
        let mut sum = rhs[k];
        for j in (k + 1)..n {
            sum -= m[k][j] * x[j];
        }
        x[k] = sum / m[k][k];
    }
    (log_abs_det, sign, x)
}

fn assert_valid_colamd_order(order: &ColamdOrder, ncols: usize) {
    assert_eq!(order.len(), ncols);
    assert_eq!(order.is_empty(), ncols == 0);
    assert_eq!(order.perm().len(), ncols);
    assert_eq!(order.inv_perm().len(), ncols);
    let mut seen = vec![false; ncols];
    for (k, &orig) in order.perm().iter().enumerate() {
        assert!(orig < ncols, "perm entry out of bounds");
        assert!(!seen[orig], "duplicate column in perm");
        seen[orig] = true;
        assert_eq!(order.inv_perm()[orig], k);
    }
}

#[test]
fn directed_knn_family_symbolic_reuse_and_refactor_across_rhos() {
    let n = 80_usize;
    let k = 5_usize;
    let rhos = [-0.85, -0.5, -0.1, 0.0, 0.15, 0.45, 0.75, 0.92, 0.98];

    let a_init = build_directed_knn_i_minus_rho_w(n, k, rhos[0]);
    let sym = SymbolicSparseLu::analyze(&a_init).expect("symbolic analysis");
    assert_eq!(sym.dim(), n);
    assert_eq!(sym.nnz_a(), a_init.nnz());
    assert_eq!(sym.col_perm().len(), n);
    assert_eq!(sym.col_inv_perm().len(), n);
    for (pos, &orig) in sym.col_perm().iter().enumerate() {
        assert_eq!(sym.col_inv_perm()[orig], pos);
    }

    let k_rhs = 9_usize;
    let ws_bytes = sym
        .factor_workspace_bytes()
        .expect("factor ws")
        .max(sym.solve_workspace_bytes().expect("solve ws"))
        .max(sym.solve_mat_workspace_bytes(k_rhs).expect("solve_mat ws"));
    let mut ws = Workspace::with_capacity_bytes(ws_bytes).expect("workspace alloc");

    let mut lu =
        SparseLu::factor_with_symbolic(&sym, a_init.as_view(), 0.1, &mut ws).expect("initial LU");
    assert_eq!(lu.symbolic(), &sym);
    assert_eq!(lu.dim(), n);
    assert!(lu.nnz_l() >= n);
    assert!(lu.nnz_u() >= n);

    let rhs: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.37).sin() + 0.5).collect();
    let mut rhs_mat = Mat::zeros(n, k_rhs);
    for c in 0..k_rhs {
        for r in 0..n {
            rhs_mat[(r, c)] = ((r as f64) * 0.19 + (c as f64) * 0.71).cos();
        }
    }
    let mut out = vec![0.0_f64; n];
    let mut out_t = vec![0.0_f64; n];
    let mut out_mat = Mat::zeros(n, k_rhs);

    for &rho in &rhos {
        let a = build_directed_knn_i_minus_rho_w(n, k, rho);
        lu.refactor_into(a.as_view(), 0.1, &mut ws)
            .expect("refactor_into");

        lu.solve_into(&rhs, &mut out, &mut ws).expect("solve_into");
        assert!(
            rel_residual(&a, &out, &rhs) < 1e-12,
            "direct solve residual failed at rho={rho}"
        );

        let x_owned = lu.solve(&rhs).expect("solve");
        assert_eq!(x_owned, out);

        lu.solve_transpose_into(&rhs, &mut out_t, &mut ws)
            .expect("solve_transpose_into");
        assert!(
            rel_residual_t(&a, &out_t, &rhs) < 1e-12,
            "transpose solve residual failed at rho={rho}"
        );
        let xt_owned = lu.solve_transpose(&rhs).expect("solve_transpose");
        assert_eq!(xt_owned, out_t);

        lu.solve_mat_into(rhs_mat.as_ref(), out_mat.as_mut(), &mut ws)
            .expect("solve_mat_into");
        for c in 0..k_rhs {
            let b_col: Vec<f64> = (0..n).map(|r| rhs_mat[(r, c)]).collect();
            let x_col: Vec<f64> = (0..n).map(|r| out_mat[(r, c)]).collect();
            assert!(
                rel_residual(&a, &x_col, &b_col) < 1e-12,
                "multi-RHS col {c} residual failed at rho={rho}"
            );
        }

        let fresh = SparseLu::factor(&a).expect("fresh factor");
        assert_eq!(lu.det_sign(), fresh.det_sign());
        assert!(
            (lu.log_abs_det() - fresh.log_abs_det()).abs() < 1e-12,
            "log_abs_det mismatch at rho={rho}: {} vs {}",
            lu.log_abs_det(),
            fresh.log_abs_det()
        );

        if rho == 0.0 {
            assert_eq!(lu.det_sign(), 1);
            assert!(lu.log_abs_det().abs() < 1e-14);
            for (&xi, &bi) in out.iter().zip(&rhs) {
                assert!((xi - bi).abs() < 1e-14);
            }
        }
    }
}

#[test]
fn custom_column_ordering_analyze_with_order_and_validation() {
    let n = 24_usize;
    let a = build_directed_knn_i_minus_rho_w(n, 4, 0.7);
    let rhs: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.41).cos() + 1.2).collect();

    let lu_colamd = SparseLu::factor(&a).expect("colamd LU");
    let x_ref = lu_colamd.solve(&rhs).expect("solve ref");

    let mut ws = Workspace::new();
    let rev_perm: Vec<usize> = (0..n).rev().collect();
    let sym_rev = SymbolicSparseLu::analyze_with_order(a.as_view(), &rev_perm)
        .expect("analyze_with_order reverse");
    assert_eq!(sym_rev.col_perm(), rev_perm.as_slice());
    let lu_rev =
        SparseLu::factor_with_symbolic(&sym_rev, a.as_view(), 0.1, &mut ws).expect("factor rev");
    assert_eq!(lu_rev.det_sign(), lu_colamd.det_sign());
    assert!((lu_rev.log_abs_det() - lu_colamd.log_abs_det()).abs() < 1e-12);
    let x_rev = lu_rev.solve(&rhs).expect("solve rev");
    assert!(rel_residual(&a, &x_rev, &rhs) < 1e-12);
    for (u, v) in x_ref.iter().zip(&x_rev) {
        assert!((u - v).abs() < 1e-11);
    }

    // Invalid custom column permutations.
    assert!(matches!(
        SymbolicSparseLu::analyze_with_order(a.as_view(), &[0, 1, 2]),
        Err(Error::DimensionMismatch { .. })
    ));
    let mut dup_perm: Vec<usize> = (0..n).collect();
    dup_perm[n - 1] = 0;
    assert!(matches!(
        SymbolicSparseLu::analyze_with_order(a.as_view(), &dup_perm),
        Err(Error::InvalidInput { .. })
    ));
    let mut oob_perm: Vec<usize> = (0..n).collect();
    oob_perm[3] = n;
    assert!(matches!(
        SymbolicSparseLu::analyze_with_order(a.as_view(), &oob_perm),
        Err(Error::InvalidInput { .. })
    ));
}

#[test]
fn structural_and_numerical_singularity_detection() {
    // 1. Non-square matrix rejected with DimensionMismatch.
    let rect = CscMat::from_triplets(3, 2, &[(0, 0, 1.0), (1, 1, 2.0)]).expect("rect");
    assert!(matches!(
        SymbolicSparseLu::analyze(&rect),
        Err(Error::DimensionMismatch { .. })
    ));
    assert!(matches!(
        SparseLu::factor(&rect),
        Err(Error::DimensionMismatch { .. })
    ));

    // 2. Identically zero row.
    let zero_row =
        CscMat::from_triplets(3, 3, &[(0, 0, 2.0), (0, 1, 1.0), (2, 2, 3.0)]).expect("zero_row");
    assert!(matches!(
        SparseLu::factor(&zero_row),
        Err(Error::SingularMatrix { .. })
    ));

    // 3. Identically zero column.
    let zero_col =
        CscMat::from_triplets(3, 3, &[(0, 0, 2.0), (1, 0, 1.0), (2, 2, 3.0)]).expect("zero_col");
    assert!(matches!(
        SparseLu::factor(&zero_col),
        Err(Error::SingularMatrix { .. })
    ));

    // 4. Hall-deficient bipartite pattern: columns 0 and 1 both touch only row 0.
    let hall_def =
        CscMat::from_triplets(3, 3, &[(0, 0, 1.0), (0, 1, 2.0), (1, 2, 3.0), (2, 2, 4.0)])
            .expect("hall_def");
    assert!(matches!(
        SparseLu::factor(&hall_def),
        Err(Error::SingularMatrix { .. })
    ));

    // 5. Rank-deficient row-stochastic I - W at rho = 1.0 across dyadic & non-dyadic k.
    for k in [3_usize, 4, 7] {
        let singular_knn = build_directed_knn_i_minus_rho_w(36, k, 1.0);
        assert!(
            matches!(
                SparseLu::factor(&singular_knn),
                Err(Error::SingularMatrix { .. })
            ),
            "expected SingularMatrix for I - W at rho=1.0, k={k}"
        );
    }

    // 6. Numerically rank-deficient dense-in-sparse block (row 2 = row 0 + row 1).
    let rank_def = CscMat::from_triplets(
        4,
        4,
        &[
            (0, 0, 2.0),
            (0, 1, 3.0),
            (0, 2, -1.0),
            (1, 0, -4.0),
            (1, 1, 1.0),
            (1, 2, 5.0),
            (2, 0, -2.0),
            (2, 1, 4.0),
            (2, 2, 4.0),
            (3, 3, 7.0),
        ],
    )
    .expect("rank_def");
    assert!(matches!(
        SparseLu::factor(&rank_def),
        Err(Error::SingularMatrix { .. })
    ));
}

#[test]
fn pivot_tol_behavior_and_invalid_threshold_rejection() {
    // Column 0 has diagonal 0.25 and off-diagonal 1.0 (ratio 0.25).
    // With pivot_tol = 0.1, diagonal 0.25 >= 0.1 * 1.0 is preferred (no row swap on step 0).
    // With pivot_tol = 1.0, strict partial pivoting swaps to row 1 (value 1.0).
    let a = CscMat::from_triplets(
        4,
        4,
        &[
            (0, 0, 0.25),
            (1, 0, 1.0),
            (0, 1, 1.0),
            (1, 1, 0.2),
            (1, 2, 0.7),
            (2, 1, -0.4),
            (2, 2, 0.3),
            (3, 2, 1.2),
            (2, 3, 0.9),
            (3, 3, 0.4),
        ],
    )
    .expect("pivot test matrix");
    let rhs = [1.5, -2.25, 0.75, 3.0];

    let sym_id =
        SymbolicSparseLu::analyze_with_order(a.as_view(), &[0, 1, 2, 3]).expect("identity order");
    let mut ws = Workspace::new();
    let lu_01 = SparseLu::factor_with_symbolic(&sym_id, a.as_view(), 0.1, &mut ws).expect("0.1");
    let lu_10 = SparseLu::factor_with_symbolic(&sym_id, a.as_view(), 1.0, &mut ws).expect("1.0");
    assert_eq!(lu_01.row_perm()[0], 0, "pivot_tol=0.1 should keep diagonal");
    assert_eq!(
        lu_10.row_perm()[0],
        1,
        "pivot_tol=1.0 should pivot to larger off-diagonal"
    );

    let (ref_log, ref_sign, ref_x) = dense_reference_lu(&a, &rhs);
    for tol in [0.1, 0.5, 1.0] {
        let lu = SparseLu::factor_with_pivot_threshold(&a, tol).expect("valid tol");
        assert_eq!(lu.det_sign(), ref_sign);
        assert!((lu.log_abs_det() - ref_log).abs() < 1e-13);
        let x = lu.solve(&rhs).expect("solve");
        assert!(rel_residual(&a, &x, &rhs) < 1e-13);
        for (xi, ri) in x.iter().zip(&ref_x) {
            assert!((xi - ri).abs() < 1e-12);
        }
        let xt = lu.solve_transpose(&rhs).expect("solve_transpose");
        assert!(rel_residual_t(&a, &xt, &rhs) < 1e-13);
    }

    // Invalid pivot_tol values must return Error::InvalidInput across all entry points.
    for bad_tol in [
        0.0,
        -0.0,
        -0.25,
        1.000_000_1,
        1.5,
        f64::NAN,
        f64::INFINITY,
        f64::NEG_INFINITY,
    ] {
        assert!(
            matches!(
                SparseLu::factor_with_pivot_threshold(&a, bad_tol),
                Err(Error::InvalidInput { .. })
            ),
            "expected InvalidInput for pivot_tol={bad_tol}"
        );
        assert!(
            matches!(
                SparseLu::factor_with_symbolic(&sym_id, a.as_view(), bad_tol, &mut ws),
                Err(Error::InvalidInput { .. })
            ),
            "expected InvalidInput in factor_with_symbolic for pivot_tol={bad_tol}"
        );
    }
}

#[test]
fn refactor_pattern_mismatch_preserves_factor_and_mid_factor_failure_invalidates() {
    let n = 16_usize;
    let a_good = build_directed_knn_i_minus_rho_w(n, 4, 0.6);
    let a_recover = build_directed_knn_i_minus_rho_w(n, 4, -0.4);
    let a_singular = build_directed_knn_i_minus_rho_w(n, 4, 1.0);
    let a_wrong_dim = build_directed_knn_i_minus_rho_w(n - 1, 4, 0.6);

    // Different sparsity pattern (same n, extra entry at (0, n - 1) or shifted coordinate).
    let mut extra_triplets = Vec::new();
    for j in 0..n {
        for pos in a_good.col_ptr()[j]..a_good.col_ptr()[j + 1] {
            extra_triplets.push((a_good.row_idx()[pos], j, a_good.values()[pos]));
        }
    }
    // Find a missing (r, c) coordinate to inject an extra nonzero.
    let mut injected = false;
    'outer: for r in 0..n {
        for c in 0..n {
            let start = a_good.col_ptr()[c];
            let end = a_good.col_ptr()[c + 1];
            if !a_good.row_idx()[start..end].contains(&r) {
                extra_triplets.push((r, c, 0.05));
                injected = true;
                break 'outer;
            }
        }
    }
    assert!(injected);
    let a_diff_pattern = CscMat::from_triplets(n, n, &extra_triplets).expect("diff pattern");

    let sym = SymbolicSparseLu::analyze(&a_good).expect("symbolic");
    let mut ws = Workspace::new();
    let mut lu =
        SparseLu::factor_with_symbolic(&sym, a_good.as_view(), 0.1, &mut ws).expect("initial");

    let rhs: Vec<f64> = (0..n).map(|i| (i as f64) * 0.2 + 1.0).collect();
    let x_before = lu.solve(&rhs).expect("solve before");
    let log_det_before = lu.log_abs_det();
    let sign_before = lu.det_sign();
    let nnz_l_before = lu.nnz_l();
    let nnz_u_before = lu.nnz_u();

    // Upfront errors must NOT mutate the existing valid factor.
    assert!(matches!(
        lu.refactor_into(a_wrong_dim.as_view(), 0.1, &mut ws),
        Err(Error::DimensionMismatch { .. })
    ));
    assert!(matches!(
        lu.refactor_into(a_good.as_view(), 0.0, &mut ws),
        Err(Error::InvalidInput { .. })
    ));
    assert!(matches!(
        lu.refactor_into(a_good.as_view(), 1.5, &mut ws),
        Err(Error::InvalidInput { .. })
    ));
    assert!(matches!(
        lu.refactor_into(a_good.as_view(), f64::NAN, &mut ws),
        Err(Error::InvalidInput { .. })
    ));
    assert!(matches!(
        lu.refactor_into(a_diff_pattern.as_view(), 0.1, &mut ws),
        Err(Error::InvalidInput { .. })
    ));

    // Confirm prior valid factorization is completely intact.
    assert_eq!(lu.log_abs_det(), log_det_before);
    assert_eq!(lu.det_sign(), sign_before);
    assert_eq!(lu.nnz_l(), nnz_l_before);
    assert_eq!(lu.nnz_u(), nnz_u_before);
    assert_eq!(lu.solve(&rhs).expect("preserved solve"), x_before);

    // Mid-factor numerical failure on matching pattern MUST invalidate the factor.
    assert!(matches!(
        lu.refactor_into(a_singular.as_view(), 0.1, &mut ws),
        Err(Error::SingularMatrix { .. })
    ));
    assert!(lu.log_abs_det().is_nan());
    assert_eq!(lu.det_sign(), 0);
    assert_eq!(lu.nnz_l(), 0);
    assert_eq!(lu.nnz_u(), 0);

    let sentinel = -777.25_f64;
    let mut out = vec![sentinel; n];
    let rhs_mat = Mat::zeros(n, 2);
    let mut out_mat = Mat::from_fn(n, 2, |_, _| sentinel);
    assert!(matches!(lu.solve(&rhs), Err(Error::InvalidInput { .. })));
    assert!(matches!(
        lu.solve_transpose(&rhs),
        Err(Error::InvalidInput { .. })
    ));
    assert!(matches!(
        lu.solve_mat(rhs_mat.as_ref()),
        Err(Error::InvalidInput { .. })
    ));
    assert!(matches!(
        lu.solve_into(&rhs, &mut out, &mut ws),
        Err(Error::InvalidInput { .. })
    ));
    assert!(out.iter().all(|&v| v == sentinel));
    assert!(matches!(
        lu.solve_transpose_into(&rhs, &mut out, &mut ws),
        Err(Error::InvalidInput { .. })
    ));
    assert!(out.iter().all(|&v| v == sentinel));
    assert!(matches!(
        lu.solve_mat_into(rhs_mat.as_ref(), out_mat.as_mut(), &mut ws),
        Err(Error::InvalidInput { .. })
    ));
    for r in 0..n {
        for c in 0..2 {
            assert_eq!(out_mat[(r, c)], sentinel);
        }
    }

    // Subsequent valid refactor_into restores full functionality.
    lu.refactor_into(a_recover.as_view(), 0.1, &mut ws)
        .expect("recovery refactor");
    assert!(lu.log_abs_det().is_finite());
    assert!(lu.det_sign() == 1 || lu.det_sign() == -1);
    let x_rec = lu.solve(&rhs).expect("recovered solve");
    assert!(rel_residual(&a_recover, &x_rec, &rhs) < 1e-12);
}

#[test]
fn log_abs_det_and_det_sign_exact_and_dense_reference_checks() {
    // 1. Permutation matrices with known cycle parities (even and odd cycles).
    for (perm, expected_sign) in [
        (vec![1, 0], -1_i8),
        (vec![1, 2, 0], 1_i8),
        (vec![1, 2, 3, 0], -1_i8),
        (vec![2, 0, 1, 4, 3, 6, 5], 1_i8),
        (vec![6, 5, 4, 3, 2, 1, 0], -1_i8),
    ] {
        let n = perm.len();
        let triplets: Vec<(usize, usize, f64)> =
            perm.iter().enumerate().map(|(r, &c)| (r, c, 1.0)).collect();
        let p_mat = CscMat::from_triplets(n, n, &triplets).expect("perm mat");
        let lu = SparseLu::factor(&p_mat).expect("perm LU");
        assert_eq!(lu.det_sign(), expected_sign, "perm={perm:?}");
        assert!(lu.log_abs_det().abs() < 1e-14, "perm={perm:?}");
    }

    // 2. Nonsymmetric tridiagonal Toeplitz matrix with exact recurrence det:
    //    D_0 = 1, D_1 = a, D_k = a * D_{k-1} - b * c * D_{k-2}.
    let n_tri = 14_usize;
    let (a_diag, b_sup, c_sub) = (-2.5_f64, 1.3_f64, -0.7_f64);
    let mut tri_triplets = Vec::new();
    for i in 0..n_tri {
        tri_triplets.push((i, i, a_diag));
        if i + 1 < n_tri {
            tri_triplets.push((i, i + 1, b_sup));
            tri_triplets.push((i + 1, i, c_sub));
        }
    }
    let tri = CscMat::from_triplets(n_tri, n_tri, &tri_triplets).expect("tridiag");
    let mut d_prev2 = 1.0_f64;
    let mut d_prev1 = a_diag;
    for _ in 2..=n_tri {
        let d_curr = a_diag * d_prev1 - b_sup * c_sub * d_prev2;
        d_prev2 = d_prev1;
        d_prev1 = d_curr;
    }
    let expected_sign = if d_prev1 > 0.0 { 1 } else { -1 };
    let expected_log = d_prev1.abs().ln();
    let lu_tri = SparseLu::factor(&tri).expect("tridiag LU");
    assert_eq!(lu_tri.det_sign(), expected_sign);
    assert!((lu_tri.log_abs_det() - expected_log).abs() < 1e-12);

    // 3. Zero-diagonal saddle-point / nonsymmetric matrix and forced cancellation check
    //    verified directly against dense Gaussian elimination.
    let cancel_triplets = [
        (0, 0, 1.0),
        (1, 0, 1.0),
        (2, 0, 1.0),
        (0, 1, 1.0),
        (1, 1, 1.0), // exact cancellation after eliminating col 0
        (2, 1, 2.0),
        (3, 1, -1.0),
        (0, 2, 0.5),
        (1, 2, 0.5), // exact cancellation in upper/lower update
        (2, 2, 0.0),
        (3, 2, 3.0),
        (4, 2, 1.5),
        (1, 3, -2.0),
        (2, 3, 1.0),
        (3, 3, 0.0),
        (4, 3, -1.0),
        (0, 4, 2.0),
        (3, 4, 0.5),
        (4, 4, 2.5),
    ];
    let a_cancel = CscMat::from_triplets(5, 5, &cancel_triplets).expect("cancel");
    let rhs_cancel = [1.0, -2.0, 3.5, 0.5, -1.5];
    let (ref_log, ref_sign, ref_x) = dense_reference_lu(&a_cancel, &rhs_cancel);
    let lu_cancel = SparseLu::factor(&a_cancel).expect("cancel LU");
    assert_eq!(lu_cancel.det_sign(), ref_sign);
    assert!((lu_cancel.log_abs_det() - ref_log).abs() < 1e-13);
    let x_cancel = lu_cancel.solve(&rhs_cancel).expect("solve cancel");
    for (u, v) in x_cancel.iter().zip(&ref_x) {
        assert!((u - v).abs() < 1e-12);
    }

    // 4. Deterministic general nonsymmetric sparse matrix (n = 20) vs dense reference.
    let n_gen = 20_usize;
    let mut gen_triplets = Vec::new();
    for i in 0..n_gen {
        let diag = if i % 4 == 0 {
            0.0
        } else if i % 2 == 0 {
            2.2 + 0.1 * (i as f64)
        } else {
            -1.8 - 0.05 * (i as f64)
        };
        if diag != 0.0 {
            gen_triplets.push((i, i, diag));
        }
        gen_triplets.push((i, (i + 1) % n_gen, 1.15 - 0.03 * (i as f64)));
        gen_triplets.push((i, (i + 3) % n_gen, -0.85 + 0.02 * (i as f64)));
        gen_triplets.push(((i + 7) % n_gen, i, 0.65));
    }
    let a_gen = CscMat::from_triplets(n_gen, n_gen, &gen_triplets).expect("gen");
    let rhs_gen: Vec<f64> = (0..n_gen)
        .map(|i| ((i as f64) * 0.61).sin() - 0.3)
        .collect();
    let (ref_log, ref_sign, ref_x) = dense_reference_lu(&a_gen, &rhs_gen);
    let lu_gen = SparseLu::factor(&a_gen).expect("gen LU");
    assert_eq!(lu_gen.det_sign(), ref_sign);
    assert!((lu_gen.log_abs_det() - ref_log).abs() < 1e-12);
    let x_gen = lu_gen.solve(&rhs_gen).expect("gen solve");
    assert!(rel_residual(&a_gen, &x_gen, &rhs_gen) < 1e-12);
    for (u, v) in x_gen.iter().zip(&ref_x) {
        assert!((u - v).abs() < 1e-11);
    }
}

#[test]
fn solve_layouts_zero_rhs_and_validation_leave_out_untouched() {
    let n = 18_usize;
    let a = build_directed_knn_i_minus_rho_w(n, 4, 0.55);
    let lu = SparseLu::factor(&a).expect("factor");
    let mut ws = Workspace::new();

    // Zero RHS returns exact zeros.
    let zero_rhs = vec![0.0_f64; n];
    assert_eq!(lu.solve(&zero_rhs).expect("zero solve"), zero_rhs);
    assert_eq!(
        lu.solve_transpose(&zero_rhs).expect("zero solve_t"),
        zero_rhs
    );

    // Multi-RHS across ncols = 0, 1, 3, 4, 8, 9, 17 in ColMajor, RowMajor, and strided layouts.
    for ncols in [0_usize, 1, 3, 4, 8, 9, 17] {
        let mut b_col_buf = vec![0.0_f64; n * ncols];
        let mut b_row_buf = vec![0.0_f64; n * ncols];
        for c in 0..ncols {
            for r in 0..n {
                let val = ((r as f64) * 0.23 + (c as f64) * 0.47).sin() + 0.1;
                b_col_buf[c * n + r] = val;
                b_row_buf[r * ncols + c] = val;
            }
        }
        let b_col = MatRef::from_col_major_slice(&b_col_buf, n, ncols).expect("b_col");
        let b_row = MatRef::from_row_major_slice(&b_row_buf, n, ncols).expect("b_row");

        let x_owned = lu.solve_mat(b_col).expect("solve_mat");
        assert_eq!(x_owned.nrows(), n);
        assert_eq!(x_owned.ncols(), ncols);

        let mut x_row_buf = vec![0.0_f64; n * ncols];
        let x_row = MatMut::from_row_major_slice_mut(&mut x_row_buf, n, ncols).expect("x_row");
        lu.solve_mat_into(b_row, x_row, &mut ws)
            .expect("solve_mat_into row");

        // Padded strided layout (row_stride = ncols + 2, col_stride = 1).
        let stride = ncols + 2;
        let mut x_strided_buf = vec![-99.0_f64; n * stride];
        {
            let x_strided = MatMut::from_strided_slice_mut(&mut x_strided_buf, n, ncols, stride, 1)
                .expect("x_strided");
            lu.solve_mat_into(b_col, x_strided, &mut ws)
                .expect("solve_mat_into strided");
        }

        for c in 0..ncols {
            let b_c: Vec<f64> = (0..n).map(|r| b_col[(r, c)]).collect();
            let x_c: Vec<f64> = (0..n).map(|r| x_owned[(r, c)]).collect();
            assert!(rel_residual(&a, &x_c, &b_c) < 1e-12);
            for r in 0..n {
                assert!((x_owned[(r, c)] - x_row_buf[r * ncols + c]).abs() < 1e-13);
                assert!((x_owned[(r, c)] - x_strided_buf[r * stride + c]).abs() < 1e-13);
            }
        }
        // Padding columns in strided buffer must remain untouched.
        for r in 0..n {
            for pad in ncols..stride {
                assert_eq!(x_strided_buf[r * stride + pad], -99.0);
            }
        }
    }

    // Non-finite inputs and dimension mismatches must fail closed without touching `out`.
    let sentinel = 1234.5_f64;
    let mut out = vec![sentinel; n];
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let mut bad_rhs = vec![1.0_f64; n];
        bad_rhs[5] = bad;
        assert!(matches!(
            lu.solve_into(&bad_rhs, &mut out, &mut ws),
            Err(Error::NonFiniteInput { .. })
        ));
        assert!(out.iter().all(|&v| v == sentinel));
        assert!(matches!(
            lu.solve_transpose_into(&bad_rhs, &mut out, &mut ws),
            Err(Error::NonFiniteInput { .. })
        ));
        assert!(out.iter().all(|&v| v == sentinel));
    }

    assert!(matches!(
        lu.solve_into(&vec![1.0; n - 1], &mut out, &mut ws),
        Err(Error::DimensionMismatch { .. })
    ));
    assert!(out.iter().all(|&v| v == sentinel));
    let mut wrong_out = vec![sentinel; n + 1];
    assert!(matches!(
        lu.solve_into(&vec![1.0; n], &mut wrong_out, &mut ws),
        Err(Error::DimensionMismatch { .. })
    ));
    assert!(wrong_out.iter().all(|&v| v == sentinel));
}

#[test]
fn zero_by_zero_and_one_by_one_edge_cases() {
    // 0 x 0 empty square matrix.
    let empty_order = colamd_order(0, 0, &[0], &[]).expect("0x0 colamd");
    assert_valid_colamd_order(&empty_order, 0);

    let a0 = CscMat::zeros(0, 0).expect("0x0 csc");
    let order_csc = colamd_order_csc(a0.as_view()).expect("0x0 colamd_csc");
    assert_valid_colamd_order(&order_csc, 0);

    let sym0 = SymbolicSparseLu::analyze(&a0).expect("0x0 sym");
    assert_eq!(sym0.dim(), 0);
    assert_eq!(sym0.nnz_a(), 0);
    assert_eq!(sym0.factor_workspace_bytes().expect("0x0 ws"), 0);
    assert_eq!(sym0.solve_workspace_bytes().expect("0x0 solve ws"), 0);
    assert_eq!(
        sym0.solve_mat_workspace_bytes(4).expect("0x0 solve_mat ws"),
        0
    );

    let mut ws = Workspace::new();
    let mut lu0 = SparseLu::factor(&a0).expect("0x0 LU");
    assert_eq!(lu0.dim(), 0);
    assert_eq!(lu0.nnz_l(), 0);
    assert_eq!(lu0.nnz_u(), 0);
    assert_eq!(lu0.log_abs_det(), 0.0);
    assert_eq!(lu0.det_sign(), 1);
    assert_eq!(lu0.solve(&[]).expect("0x0 solve"), Vec::<f64>::new());
    assert_eq!(
        lu0.solve_transpose(&[]).expect("0x0 solve_t"),
        Vec::<f64>::new()
    );
    let b0 = Mat::zeros(0, 3);
    let x0 = lu0.solve_mat(b0.as_ref()).expect("0x0 solve_mat");
    assert_eq!(x0.nrows(), 0);
    assert_eq!(x0.ncols(), 3);
    lu0.refactor_into(a0.as_view(), 0.1, &mut ws)
        .expect("0x0 refactor");
    assert_eq!(lu0.det_sign(), 1);
    assert_eq!(lu0.log_abs_det(), 0.0);

    // 1 x 1 positive, negative, zero, extreme small, extreme large.
    let a1_neg = CscMat::from_triplets(1, 1, &[(0, 0, -3.5)]).expect("1x1 neg");
    let lu1_neg = SparseLu::factor(&a1_neg).expect("1x1 neg LU");
    assert_eq!(lu1_neg.det_sign(), -1);
    assert!((lu1_neg.log_abs_det() - 3.5_f64.ln()).abs() < 1e-15);
    assert_eq!(lu1_neg.solve(&[7.0]).expect("1x1 solve"), vec![-2.0]);
    assert_eq!(
        lu1_neg.solve_transpose(&[7.0]).expect("1x1 solve_t"),
        vec![-2.0]
    );

    let a1_zero = CscMat::from_triplets(1, 1, &[(0, 0, 0.0)]).expect("1x1 zero");
    assert!(matches!(
        SparseLu::factor(&a1_zero),
        Err(Error::SingularMatrix { .. })
    ));

    let a1_tiny = CscMat::from_triplets(1, 1, &[(0, 0, -2.0e-305)]).expect("1x1 tiny");
    let lu1_tiny = SparseLu::factor(&a1_tiny).expect("1x1 tiny LU");
    assert_eq!(lu1_tiny.det_sign(), -1);
    assert!((lu1_tiny.log_abs_det() - (2.0e-305_f64).ln()).abs() < 1e-12);
    let x1_tiny = lu1_tiny.solve(&[6.0e-305]).expect("1x1 tiny solve");
    assert!((x1_tiny[0] + 3.0).abs() < 1e-14);

    let a1_huge = CscMat::from_triplets(1, 1, &[(0, 0, 4.0e305)]).expect("1x1 huge");
    let lu1_huge = SparseLu::factor(&a1_huge).expect("1x1 huge LU");
    assert_eq!(lu1_huge.det_sign(), 1);
    assert!((lu1_huge.log_abs_det() - (4.0e305_f64).ln()).abs() < 1e-12);
    let x1_huge = lu1_huge.solve(&[1.0e306]).expect("1x1 huge solve");
    assert!((x1_huge[0] - 2.5).abs() < 1e-14);
}

#[test]
fn extreme_scales_subnormals_mixed_decades_and_atomic_overflow_failure() {
    // 1. Uniform 1e-300 and 1e+300 nonsymmetric systems.
    let n = 25_usize;
    let a_base = build_directed_knn_i_minus_rho_w(n, 4, 0.65);
    let lu_base = SparseLu::factor(&a_base).expect("base LU");
    let rhs_base: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.31).sin() + 1.0).collect();
    let x_base = lu_base.solve(&rhs_base).expect("base solve");
    let xt_base = lu_base.solve_transpose(&rhs_base).expect("base solve_t");

    for scale in [1.0e-300_f64, 1.0e300_f64] {
        let mut scaled_triplets = Vec::with_capacity(a_base.nnz());
        for j in 0..n {
            for pos in a_base.col_ptr()[j]..a_base.col_ptr()[j + 1] {
                scaled_triplets.push((a_base.row_idx()[pos], j, a_base.values()[pos] * scale));
            }
        }
        let a_scaled = CscMat::from_triplets(n, n, &scaled_triplets).expect("scaled csc");
        let lu_scaled = SparseLu::factor(&a_scaled).expect("scaled LU");
        assert_eq!(lu_scaled.det_sign(), lu_base.det_sign());
        let expected_log = lu_base.log_abs_det() + (n as f64) * scale.ln();
        assert!(
            (lu_scaled.log_abs_det() - expected_log).abs() <= 1e-11 * expected_log.abs().max(1.0),
            "scale={scale:e}: got {} expected {expected_log}",
            lu_scaled.log_abs_det()
        );

        let rhs_scaled: Vec<f64> = rhs_base.iter().map(|&v| v * scale).collect();
        let x_scaled = lu_scaled.solve(&rhs_scaled).expect("scaled solve");
        let xt_scaled = lu_scaled
            .solve_transpose(&rhs_scaled)
            .expect("scaled solve_t");
        for (u, v) in x_scaled.iter().zip(&x_base) {
            assert!((u - v).abs() < 1e-11 * v.abs().max(1.0));
        }
        for (u, v) in xt_scaled.iter().zip(&xt_base) {
            assert!((u - v).abs() < 1e-11 * v.abs().max(1.0));
        }

        // Multi-RHS solve at extreme scale.
        let mut b_mat = Mat::zeros(n, 5);
        for c in 0..5 {
            for r in 0..n {
                b_mat[(r, c)] = rhs_scaled[r] * (1.0 + 0.1 * (c as f64));
            }
        }
        let x_mat = lu_scaled.solve_mat(b_mat.as_ref()).expect("scaled mat");
        for c in 0..5 {
            let factor = 1.0 + 0.1 * (c as f64);
            for r in 0..n {
                assert!(
                    (x_mat[(r, c)] - x_base[r] * factor).abs()
                        < 1e-11 * (x_base[r] * factor).abs().max(1.0)
                );
            }
        }
    }

    // 2. Subnormal diagonal entries (2^-1050).
    let sub = scale_by_pow2_exp(1.0, -1050);
    assert!(sub > 0.0 && sub < f64::MIN_POSITIVE);
    let a_sub = CscMat::from_triplets(
        3,
        3,
        &[
            (0, 0, sub),
            (1, 1, -2.0 * sub),
            (2, 2, 4.0 * sub),
            (0, 1, 0.5 * sub),
            (1, 2, -sub),
        ],
    )
    .expect("subnormal csc");
    let lu_sub = SparseLu::factor(&a_sub).expect("subnormal LU");
    assert_eq!(lu_sub.det_sign(), -1);
    let expected_sub_log = (-3150.0_f64 + 3.0) * core::f64::consts::LN_2;
    assert!((lu_sub.log_abs_det() - expected_sub_log).abs() < 1e-11);
    let rhs_sub = [1.5 * sub, -3.0 * sub, 4.0 * sub];
    let x_sub = lu_sub.solve(&rhs_sub).expect("subnormal solve");
    // Exact solution: x2 = 1, -2*x1 - 1 = -3 => x1 = 1, x0 + 0.5 = 1.5 => x0 = 1.
    for &xi in &x_sub {
        assert!((xi - 1.0).abs() < 1e-12, "x_sub={x_sub:?}");
    }

    // 3. 600-decade mixed matrix and super-wide diagonal exercising cold wide-exponent fallback.
    let a_mixed = CscMat::from_triplets(
        2,
        2,
        &[
            (0, 0, 1.0e-300),
            (0, 1, 1.0e300),
            (1, 0, 2.0e-300),
            (1, 1, 3.0e300),
        ],
    )
    .expect("mixed 600-decade");
    let lu_mixed = SparseLu::factor(&a_mixed).expect("mixed LU");
    assert_eq!(lu_mixed.det_sign(), 1);
    assert!(lu_mixed.log_abs_det().abs() < 1e-12);
    let x_mixed = lu_mixed.solve(&[2.0, 5.0]).expect("mixed solve");
    assert!((x_mixed[0] - 1.0e300).abs() <= 1.0e286);
    assert!((x_mixed[1] - 1.0e-300).abs() <= 1.0e-314);

    let lo = scale_by_pow2_exp(1.0, -1050);
    let hi = scale_by_pow2_exp(1.0, 1020);
    let a_wide = CscMat::from_triplets(2, 2, &[(0, 0, lo), (1, 1, hi)]).expect("wide diag");
    let lu_wide = SparseLu::factor(&a_wide).expect("wide LU");
    assert_eq!(lu_wide.det_sign(), 1);
    assert!((lu_wide.log_abs_det() - (-30.0 * core::f64::consts::LN_2)).abs() < 1e-12);
    let x_wide = lu_wide
        .solve(&[2.0 * lo, -3.0 * hi])
        .expect("wide diag solve");
    assert!((x_wide[0] - 2.0).abs() < 1e-13);
    assert!((x_wide[1] + 3.0).abs() < 1e-13);

    // 4. Genuine overflow and whole-vector underflow must fail closed and leave `out` untouched.
    let mut ws = Workspace::new();
    let sentinel = 42.5_f64;

    let a_ovf = CscMat::from_triplets(1, 1, &[(0, 0, 1.0e-300)]).expect("ovf");
    let lu_ovf = SparseLu::factor(&a_ovf).expect("ovf LU");
    let mut out1 = [sentinel];
    assert!(matches!(
        lu_ovf.solve_into(&[1.0e100], &mut out1, &mut ws),
        Err(Error::NumericalInstability { .. })
    ));
    assert_eq!(out1[0], sentinel);

    // Atomic multi-RHS commit check: col 0 succeeds, col 1 overflows -> out stays untouched!
    let b_mixed_ovf_buf = [1.0e-300, 1.0e100];
    let b_mixed_ovf = MatRef::from_col_major_slice(&b_mixed_ovf_buf, 1, 2).expect("b_mixed_ovf");
    let mut out_mat_buf = [sentinel, sentinel];
    {
        let out_mat = MatMut::from_col_major_slice_mut(&mut out_mat_buf, 1, 2).expect("out_mat");
        assert!(matches!(
            lu_ovf.solve_mat_into(b_mixed_ovf, out_mat, &mut ws),
            Err(Error::NumericalInstability { .. })
        ));
    }
    assert_eq!(out_mat_buf, [sentinel, sentinel]);

    let a_unf = CscMat::from_triplets(1, 1, &[(0, 0, 1.0e300)]).expect("unf");
    let lu_unf = SparseLu::factor(&a_unf).expect("unf LU");
    assert!(matches!(
        lu_unf.solve_into(&[1.0e-100], &mut out1, &mut ws),
        Err(Error::NumericalInstability { .. })
    ));
    assert_eq!(out1[0], sentinel);
}

#[test]
fn colamd_public_api_rectangular_null_and_unsorted_patterns() {
    // Rectangular with empty (null) columns placed at the end and unsorted/duplicate rows.
    let col_ptr = [0, 3, 3, 5, 5, 8];
    let row_idx = [4, 1, 4, 2, 0, 3, 0, 1];
    let order = colamd_order(5, 5, &col_ptr, &row_idx).expect("colamd unsorted/null");
    assert_valid_colamd_order(&order, 5);
    // Columns 1 and 3 are empty (null) and must appear at the last two positions.
    let tail = &order.perm()[3..5];
    assert!(
        tail.contains(&1) && tail.contains(&3),
        "perm={:?}",
        order.perm()
    );

    // Rectangular CscView via colamd_order_csc.
    let col_ptr_r = [0, 2, 3, 5, 6];
    let row_idx_r = [0, 3, 1, 2, 4, 0];
    let vals_r = [1.0; 6];
    let view_r = CscView::new(5, 4, &col_ptr_r, &row_idx_r, &vals_r).expect("rect view");
    let order_r = colamd_order_csc(view_r).expect("colamd_order_csc rect");
    assert_valid_colamd_order(&order_r, 4);

    // Malformed col_ptr / out-of-bounds row_idx rejected.
    assert!(matches!(
        colamd_order(3, 2, &[0, 2], &[0, 1]),
        Err(Error::DimensionMismatch { .. })
    ));
    assert!(matches!(
        colamd_order(3, 2, &[0, 2, 1], &[0, 1]),
        Err(Error::InvalidInput { .. })
    ));
    assert!(matches!(
        colamd_order(3, 2, &[0, 1, 2], &[0, 3]),
        Err(Error::InvalidInput { .. })
    ));
}

/// Build a 2D 9-point nonsymmetric advection-diffusion matrix on a `side x side` grid
/// with identical CSC sparsity pattern across `(diag_scale, advect)`.
fn build_nonsym_9pt_grid(side: usize, diag_scale: f64, advect: f64) -> CscMat {
    let n = side * side;
    let mut triplets = Vec::with_capacity(9 * n);
    for r in 0..side {
        for c in 0..side {
            let u = r * side + c;
            triplets.push((u, u, 10.5 * diag_scale + 0.01 * ((u % 11) as f64)));
            for dr in [-1_isize, 0, 1] {
                for dc in [-1_isize, 0, 1] {
                    if dr == 0 && dc == 0 {
                        continue;
                    }
                    let nr = r as isize + dr;
                    let nc = c as isize + dc;
                    if nr >= 0 && nr < side as isize && nc >= 0 && nc < side as isize {
                        let v = (nr as usize) * side + (nc as usize);
                        let base = if dr == 0 || dc == 0 { -1.0 } else { -0.25 };
                        let drift = advect * (dr as f64 * 0.35 - dc as f64 * 0.25);
                        triplets.push((u, v, base + drift));
                    }
                }
            }
        }
    }
    CscMat::from_triplets(n, n, &triplets).expect("valid 9-pt grid")
}

#[test]
fn static_refactor_parameter_sweep_wide_supernodes_exact_parity() {
    // 1. 36x36 9-point nonsymmetric PDE grid (n = 1296): generates wide supernodes (`ns > 32`)
    //    exercising static-pivot sub-paneling, BLAS-3 GEMM, and 4-col blocked dense M_s LU.
    let side = 36_usize;
    let n_grid = side * side;
    let a0 = build_nonsym_9pt_grid(side, 1.0, 0.25);
    let rhs_grid: Vec<f64> = (0..n_grid)
        .map(|i| ((i as f64) * 0.17).sin() + 0.5)
        .collect();
    let mut ws = Workspace::new();
    let sym_grid = SymbolicSparseLu::analyze(&a0).expect("analyze 9pt grid");
    let mut lu =
        SparseLu::factor_with_symbolic(&sym_grid, a0.as_view(), 0.1, &mut ws).expect("factor a0");

    for (diag_scale, advect) in [(1.35, 0.45), (0.85, -0.35), (1.15, 0.10)] {
        let a_next = build_nonsym_9pt_grid(side, diag_scale, advect);
        lu.refactor_into(a_next.as_view(), 0.1, &mut ws)
            .expect("static refactor 9pt grid");
        let x = lu.solve(&rhs_grid).expect("solve 9pt");
        let xt = lu.solve_transpose(&rhs_grid).expect("solve_t 9pt");
        assert!(
            rel_residual(&a_next, &x, &rhs_grid) < 1e-12,
            "9pt residual too large for ({diag_scale}, {advect})"
        );
        assert!(
            rel_residual_t(&a_next, &xt, &rhs_grid) < 1e-12,
            "9pt transpose residual too large for ({diag_scale}, {advect})"
        );

        let cold = SparseLu::factor(&a_next).expect("cold 9pt");
        assert_eq!(lu.det_sign(), cold.det_sign());
        let log_err =
            (lu.log_abs_det() - cold.log_abs_det()).abs() / cold.log_abs_det().abs().max(1.0);
        assert!(log_err < 1e-13, "9pt log_abs_det err={log_err:e}");
        assert_eq!(lu.nnz_l(), cold.nnz_l());
        assert_eq!(lu.nnz_u(), cold.nnz_u());
    }

    // 2. Directed k-NN spatial autoregression parameter sweep `rho = 0.35 -> 0.72 -> -0.60 -> 0.15 -> 0.85`.
    let n_knn = 250_usize;
    let a_knn0 = build_directed_knn_i_minus_rho_w(n_knn, 5, 0.35);
    let rhs_knn: Vec<f64> = (0..n_knn)
        .map(|i| ((i as f64) * 0.29).cos() - 0.2)
        .collect();
    let sym_knn = SymbolicSparseLu::analyze(&a_knn0).expect("analyze knn");
    let mut lu_knn = SparseLu::factor_with_symbolic(&sym_knn, a_knn0.as_view(), 0.1, &mut ws)
        .expect("factor knn0");

    for rho in [0.72, -0.60, 0.15, 0.85] {
        let a_next = build_directed_knn_i_minus_rho_w(n_knn, 5, rho);
        lu_knn
            .refactor_into(a_next.as_view(), 0.1, &mut ws)
            .expect("static refactor knn");
        let x = lu_knn.solve(&rhs_knn).expect("solve knn");
        let xt = lu_knn.solve_transpose(&rhs_knn).expect("solve_t knn");
        assert!(
            rel_residual(&a_next, &x, &rhs_knn) < 1e-12,
            "knn rho={rho} residual"
        );
        assert!(
            rel_residual_t(&a_next, &xt, &rhs_knn) < 1e-12,
            "knn rho={rho} transpose residual"
        );

        let cold = SparseLu::factor(&a_next).expect("cold knn");
        assert_eq!(lu_knn.det_sign(), cold.det_sign());
        let log_err =
            (lu_knn.log_abs_det() - cold.log_abs_det()).abs() / cold.log_abs_det().abs().max(1.0);
        assert!(log_err < 1e-13, "knn rho={rho} log_abs_det err={log_err:e}");
    }
}

#[test]
fn static_refactor_cancelled_fill_and_mid_elim_bailout_to_dynamic() {
    let mut ws = Workspace::new();

    // 1. Accidental-cancellation missing-fill bail-out: `rho = 0.0 -> 0.72 -> 0.55` on full
    //    n = 150 directed k-NN CSC pattern (`rho = 0.0` produces zero off-diagonal fill).
    let n_knn = 150_usize;
    let a_072 = build_directed_knn_i_minus_rho_w(n_knn, 5, 0.72);
    let a_055 = build_directed_knn_i_minus_rho_w(n_knn, 5, 0.55);
    let mut vals_zero = vec![0.0_f64; a_072.nnz()];
    for (j, col_win) in a_072.col_ptr().windows(2).enumerate() {
        let (st, en) = (col_win[0], col_win[1]);
        for (dst, &r) in vals_zero[st..en].iter_mut().zip(&a_072.row_idx()[st..en]) {
            if r == j {
                *dst = 1.0;
            }
        }
    }
    let a_zero = CscMat::new(
        n_knn,
        n_knn,
        a_072.col_ptr().to_vec(),
        a_072.row_idx().to_vec(),
        vals_zero,
    )
    .expect("zero-rho same-pattern csc");

    let rhs_knn: Vec<f64> = (0..n_knn)
        .map(|i| ((i as f64) * 0.41).sin() + 0.7)
        .collect();
    let sym_knn = SymbolicSparseLu::analyze(&a_zero).expect("analyze zero-rho");
    let mut lu_knn = SparseLu::factor_with_symbolic(&sym_knn, a_zero.as_view(), 0.1, &mut ws)
        .expect("factor zero-rho");
    assert_eq!(lu_knn.nnz_u(), n_knn);
    let nnz_l_zero = lu_knn.nnz_l();

    // Must detect missing fill and bail out cleanly to dynamic supernodal LU.
    lu_knn
        .refactor_into(a_072.as_view(), 0.1, &mut ws)
        .expect("bail-out refactor 0.0 -> 0.72");
    let x_072 = lu_knn.solve(&rhs_knn).expect("solve 0.72");
    let xt_072 = lu_knn.solve_transpose(&rhs_knn).expect("solve_t 0.72");
    assert!(rel_residual(&a_072, &x_072, &rhs_knn) < 1e-12);
    assert!(rel_residual_t(&a_072, &xt_072, &rhs_knn) < 1e-12);
    let cold_072 = SparseLu::factor(&a_072).expect("cold 0.72");
    assert!(nnz_l_zero < cold_072.nnz_l());
    assert_eq!(lu_knn.nnz_l(), cold_072.nnz_l());
    assert_eq!(lu_knn.nnz_u(), cold_072.nnz_u());
    assert_eq!(lu_knn.det_sign(), cold_072.det_sign());
    assert!(
        (lu_knn.log_abs_det() - cold_072.log_abs_det()).abs()
            <= 1e-13 * cold_072.log_abs_det().abs().max(1.0)
    );

    // Subsequent refactor `0.72 -> 0.55` now hits the static-pivot fast path.
    lu_knn
        .refactor_into(a_055.as_view(), 0.1, &mut ws)
        .expect("static refactor 0.72 -> 0.55");
    let x_055 = lu_knn.solve(&rhs_knn).expect("solve 0.55");
    assert!(rel_residual(&a_055, &x_055, &rhs_knn) < 1e-12);
    let cold_055 = SparseLu::factor(&a_055).expect("cold 0.55");
    assert_eq!(lu_knn.det_sign(), cold_055.det_sign());
    assert!(
        (lu_knn.log_abs_det() - cold_055.log_abs_det()).abs()
            <= 1e-13 * cold_055.log_abs_det().abs().max(1.0)
    );

    // 2. Mid-elimination exact-cancellation fill bail-out on a supernodal (`n = 80`) matrix:
    //    Top-left 4x4 block cancels `U_{2,1}` to exact 0.0 in `a_c0` (`5/10 * 4 == 2.0`),
    //    suppressing fill at `(3, 1)` from `L_{3,2} * U_{2,1}`; `a_c1` sets `(2, 1) = 3.5`
    //    so `U_{2,1} = 1.5` creates fill at `(3, 1)` that static refactor must catch & bail out.
    let n_mid = 80_usize;
    let build_mid_cancel = |a21_val: f64| -> CscMat {
        let mut t = vec![
            (0, 0, 10.0),
            (1, 0, 1.0),
            (2, 0, 5.0),
            (0, 1, 4.0),
            (1, 1, 10.0),
            (2, 1, a21_val),
            (0, 2, 1.0),
            (2, 2, 10.0),
            (3, 2, 3.0),
            (1, 3, 1.0),
            (2, 3, 2.0),
            (3, 3, 10.0),
        ];
        for i in 4..n_mid {
            t.push((i, i, 5.0 + 0.02 * (i as f64)));
            if i + 1 < n_mid {
                t.push((i, i + 1, -1.2));
                t.push((i + 1, i, -0.7));
            }
            if i + 8 < n_mid {
                t.push((i, i + 8, -0.9));
                t.push((i + 8, i, -0.5));
            }
        }
        CscMat::from_triplets(n_mid, n_mid, &t).expect("mid-cancel csc")
    };
    let a_c0 = build_mid_cancel(2.0);
    let a_c1 = build_mid_cancel(3.5);
    let rhs_mid: Vec<f64> = (0..n_mid)
        .map(|i| ((i as f64) * 0.37).sin() - 0.4)
        .collect();
    let sym_mid = SymbolicSparseLu::analyze(&a_c0).expect("analyze mid");
    let mut lu_mid = SparseLu::factor_with_symbolic(&sym_mid, a_c0.as_view(), 0.1, &mut ws)
        .expect("factor mid c0");
    lu_mid
        .refactor_into(a_c1.as_view(), 0.1, &mut ws)
        .expect("mid-cancel bail-out refactor");
    let x_mid = lu_mid.solve(&rhs_mid).expect("solve mid c1");
    let xt_mid = lu_mid.solve_transpose(&rhs_mid).expect("solve_t mid c1");
    assert!(rel_residual(&a_c1, &x_mid, &rhs_mid) < 1e-12);
    assert!(rel_residual_t(&a_c1, &xt_mid, &rhs_mid) < 1e-12);
    let cold_c1 = SparseLu::factor(&a_c1).expect("cold mid c1");
    assert_eq!(lu_mid.det_sign(), cold_c1.det_sign());
    assert!(
        (lu_mid.log_abs_det() - cold_c1.log_abs_det()).abs()
            <= 1e-13 * cold_c1.log_abs_det().abs().max(1.0)
    );
}

#[test]
fn static_refactor_pivot_flip_and_singular_fail_closed() {
    let mut ws = Workspace::new();

    // 1. Pivot-threshold violation on supernodal `10x10` (`n = 100`) grid: shrink paired
    //    diagonals to `1e-6` while setting off-diagonals to `5.0`, forcing Stage 4 bail-out
    //    and dynamic partial re-pivoting.
    let side = 10_usize;
    let n = side * side;
    let build_grid = |flip: bool| -> CscMat {
        let mut t = Vec::with_capacity(5 * n);
        for r in 0..side {
            for c in 0..side {
                let u = r * side + c;
                let flipped_pair_head = flip && c == 1 && (r % 2 == 1);
                let flipped_pair_tail = flip && c == 2 && (r % 2 == 1);
                let diag = if flipped_pair_head || flipped_pair_tail {
                    1.0e-6
                } else {
                    4.8 + 0.03 * ((u % 9) as f64)
                };
                t.push((u, u, diag));
                if c + 1 < side {
                    let (v_ur, v_ru) = if flipped_pair_head {
                        (5.0, 5.0)
                    } else {
                        (-1.25, -0.75)
                    };
                    t.push((u, u + 1, v_ur));
                    t.push((u + 1, u, v_ru));
                }
                if r + 1 < side {
                    t.push((u, u + side, -1.1));
                    t.push((u + side, u, -0.65));
                }
            }
        }
        CscMat::from_triplets(n, n, &t).expect("valid flip grid")
    };

    let a_dom = build_grid(false);
    let a_flip = build_grid(true);
    let rhs: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.23).sin() + 1.0).collect();

    let sym = SymbolicSparseLu::analyze(&a_dom).expect("analyze dom");
    let mut lu =
        SparseLu::factor_with_symbolic(&sym, a_dom.as_view(), 0.1, &mut ws).expect("factor dom");
    lu.refactor_into(a_flip.as_view(), 0.1, &mut ws)
        .expect("pivot-flip bail-out -> dynamic refactor");
    let x_flip = lu.solve(&rhs).expect("solve flip");
    let xt_flip = lu.solve_transpose(&rhs).expect("solve_t flip");
    assert!(rel_residual(&a_flip, &x_flip, &rhs) < 1e-11);
    assert!(rel_residual_t(&a_flip, &xt_flip, &rhs) < 1e-11);
    let cold_flip = SparseLu::factor(&a_flip).expect("cold flip");
    assert_eq!(lu.det_sign(), cold_flip.det_sign());
    assert!(
        (lu.log_abs_det() - cold_flip.log_abs_det()).abs()
            <= 1e-12 * cold_flip.log_abs_det().abs().max(1.0)
    );

    // 2. Singular `rho = 1.0` on supernodal `n = 120` directed k-NN: static refactor must
    //    bail out -> dynamic fails closed with `Error::SingularMatrix`, invalidating `lu`
    //    until a later valid `refactor_into` recovers cleanly.
    let n_s = 120_usize;
    let a_ok = build_directed_knn_i_minus_rho_w(n_s, 5, 0.45);
    let a_sing = build_directed_knn_i_minus_rho_w(n_s, 5, 1.0);
    let a_rec = build_directed_knn_i_minus_rho_w(n_s, 5, 0.65);
    let rhs_s: Vec<f64> = (0..n_s).map(|i| ((i as f64) * 0.19).cos() + 0.5).collect();

    let sym_s = SymbolicSparseLu::analyze(&a_ok).expect("analyze k-NN");
    let mut lu_s =
        SparseLu::factor_with_symbolic(&sym_s, a_ok.as_view(), 0.1, &mut ws).expect("factor ok");
    assert!(matches!(
        lu_s.refactor_into(a_sing.as_view(), 0.1, &mut ws),
        Err(Error::SingularMatrix { .. })
    ));
    assert!(matches!(
        lu_s.solve(&rhs_s),
        Err(Error::InvalidInput { .. })
    ));
    assert!(matches!(
        lu_s.solve_transpose(&rhs_s),
        Err(Error::InvalidInput { .. })
    ));

    lu_s.refactor_into(a_rec.as_view(), 0.1, &mut ws)
        .expect("recover after singular failure");
    let x_rec = lu_s.solve(&rhs_s).expect("solve recovered");
    assert!(rel_residual(&a_rec, &x_rec, &rhs_s) < 1e-12);
    let cold_rec = SparseLu::factor(&a_rec).expect("cold rec");
    assert_eq!(lu_s.det_sign(), cold_rec.det_sign());
    assert!(
        (lu_s.log_abs_det() - cold_rec.log_abs_det()).abs()
            <= 1e-13 * cold_rec.log_abs_det().abs().max(1.0)
    );
}
