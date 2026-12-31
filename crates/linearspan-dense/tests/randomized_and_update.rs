//! Integration tests for Issue #58 dense additions:
//! - Cholesky rank-1 update (`cholesky_rank1_update_in_place`, `Cholesky::rank1_update_in_place`)
//!   and fail-closed backward-Givens downdate (`cholesky_rank1_downdate_in_place`,
//!   `Cholesky::rank1_downdate_in_place`),
//! - `RandomizedSvd` & `RandomizedSvdBuffer`,
//! - `RandomizedSymEig` & `RandomizedSymEigBuffer`.

#![allow(
    clippy::unwrap_used,
    reason = "Integration test fixtures and helpers unwrap known-valid inputs."
)]

use linearspan_blas::gemm;
use linearspan_core::{
    Col, Error, Mat, MatMut, MatRef, Par, Workspace, frobenius_norm, norm::scale_by_pow2_exp,
};
use linearspan_dense::{
    Cholesky, RandomizedSvd, RandomizedSvdBuffer, RandomizedSymEig, RandomizedSymEigBuffer, SymEig,
    ThinSvd, cholesky_rank1_downdate_in_place, cholesky_rank1_update_in_place,
    cholesky_rank1_workspace_bytes,
};

fn build_spd(n: usize) -> Mat<f64> {
    let b = Mat::from_fn(n, n, |i, j| {
        (((i * 19 + j * 37 + 5) % 97) as f64 - 48.0) / 64.0
    });
    let mut a = gemm(b.as_ref(), b.as_ref().transpose(), Par::Seq).unwrap();
    for i in 0..n {
        a[(i, i)] += (n as f64) * 0.25 + 2.0;
    }
    a
}

fn lower_product(l: MatRef<'_, f64>) -> Mat<f64> {
    let n = l.nrows();
    let lower = Mat::from_fn(n, n, |i, j| if i >= j { l[(i, j)] } else { 0.0 });
    gemm(lower.as_ref(), lower.as_ref().transpose(), Par::Seq).unwrap()
}

fn clone_mat(m: MatRef<'_, f64>) -> Mat<f64> {
    Mat::from_fn(m.nrows(), m.ncols(), |i, j| m[(i, j)])
}

fn rel_frob_diff(a: MatRef<'_, f64>, b: MatRef<'_, f64>) -> f64 {
    assert_eq!(a.shape(), b.shape());
    let diff = Mat::from_fn(a.nrows(), a.ncols(), |i, j| a[(i, j)] - b[(i, j)]);
    let num = frobenius_norm(diff.as_ref()).unwrap();
    let den = frobenius_norm(b).unwrap().max(1.0e-300);
    num / den
}

fn ortho_error(q: MatRef<'_, f64>) -> f64 {
    let k = q.ncols();
    let qtq = gemm(q.transpose(), q, Par::Seq).unwrap();
    let err = Mat::from_fn(k, k, |i, j| qtq[(i, j)] - if i == j { 1.0 } else { 0.0 });
    frobenius_norm(err.as_ref()).unwrap()
}

fn assert_mat_bits_eq(got: MatRef<'_, f64>, want: MatRef<'_, f64>, label: &str) {
    assert_eq!(got.shape(), want.shape(), "{label}: shape mismatch");
    for j in 0..got.ncols() {
        for i in 0..got.nrows() {
            assert_eq!(
                got[(i, j)].to_bits(),
                want[(i, j)].to_bits(),
                "{label}: bit mismatch at ({i}, {j})"
            );
        }
    }
}

fn snapshot_bits(m: MatRef<'_, f64>) -> Vec<u64> {
    let mut bits = Vec::with_capacity(m.nrows() * m.ncols());
    for j in 0..m.ncols() {
        for i in 0..m.nrows() {
            bits.push(m[(i, j)].to_bits());
        }
    }
    bits
}

// ============================================================================
// Cholesky Rank-1 Update & Downdate Integration Tests
// ============================================================================

#[test]
fn cholesky_rank1_roundtrip_matches_fresh_factor() {
    let mut ws = Workspace::new();
    for n in [1_usize, 2, 3, 7, 16, 48] {
        let a = build_spd(n);
        let x: Vec<f64> = (0..n)
            .map(|i| (((i * 23 + 7) % 31) as f64 - 15.0) * 0.08)
            .collect();
        let alpha = 2.25;

        let a_plus = Mat::from_fn(n, n, |i, j| a[(i, j)] + alpha * x[i] * x[j]);
        let fresh_orig = Cholesky::factor(a.as_ref()).unwrap();
        let fresh_plus = Cholesky::factor(a_plus.as_ref()).unwrap();

        // Free-function update + downdate roundtrip.
        let mut l = clone_mat(fresh_orig.lower_factor());
        cholesky_rank1_update_in_place(l.as_mut(), &x, alpha, &mut ws).unwrap();
        assert!(
            rel_frob_diff(lower_product(l.as_ref()).as_ref(), a_plus.as_ref()) <= 1.0e-12,
            "update reconstruction mismatch for n={n}"
        );
        assert!(
            rel_frob_diff(l.as_ref(), fresh_plus.lower_factor()) <= 1.0e-12,
            "update factor mismatch vs fresh Cholesky for n={n}"
        );

        cholesky_rank1_downdate_in_place(l.as_mut(), &x, alpha, &mut ws).unwrap();
        assert!(
            rel_frob_diff(lower_product(l.as_ref()).as_ref(), a.as_ref()) <= 1.0e-12,
            "downdate roundtrip reconstruction mismatch for n={n}"
        );
        assert!(
            rel_frob_diff(l.as_ref(), fresh_orig.lower_factor()) <= 1.0e-12,
            "downdate roundtrip factor mismatch vs fresh Cholesky for n={n}"
        );

        // Method-level `Cholesky::rank1_{update,downdate}_in_place` roundtrip.
        let mut chol = Cholesky::factor(a.as_ref()).unwrap();
        let x_col = Col::from_slice(&x);
        chol.rank1_update_in_place(x_col.as_ref(), alpha, &mut ws)
            .unwrap();
        let mut l2 = clone_mat(fresh_orig.lower_factor());
        cholesky_rank1_update_in_place(l2.as_mut(), &x, alpha, &mut ws).unwrap();
        assert_mat_bits_eq(
            chol.lower_factor(),
            l2.as_ref(),
            "Cholesky::rank1_update_in_place bit parity",
        );
        chol.rank1_downdate_in_place(x_col.as_ref(), alpha, &mut ws)
            .unwrap();
        assert!(
            rel_frob_diff(chol.lower_factor(), fresh_orig.lower_factor()) <= 1.0e-12,
            "Cholesky::rank1_downdate_in_place roundtrip mismatch for n={n}"
        );
    }
}

#[test]
fn cholesky_rank1_zero_ulp_layout_parity_and_nan_upper_untouched() {
    let mut ws = Workspace::new();
    let sentinel = f64::from_bits(0xDEAD_BEEF_1234_5678);

    for n in [1_usize, 5, 17, 33] {
        let a = build_spd(n);
        let chol = Cholesky::factor(a.as_ref()).unwrap();
        let l_orig = chol.lower_factor();
        let x: Vec<f64> = (0..n)
            .map(|i| (((i * 17 + 3) % 29) as f64 - 14.0) * 0.05)
            .collect();
        let alpha = 1.75;

        // Column-major with NaN + sentinel poisoned strict upper triangle.
        let mut l_cm = Mat::from_fn(n, n, |i, j| {
            if i >= j {
                l_orig[(i, j)]
            } else if (i + j) % 2 == 0 {
                f64::NAN
            } else {
                sentinel
            }
        });
        // Row-major with identical poisoning.
        let mut l_rm = l_cm.to_row_major();
        // Non-unit strided view (row_stride = 2, col_stride = 2 * (n + 3)).
        let row_stride = 2_usize;
        let col_stride = row_stride * (n + 3);
        let mut backing = vec![f64::NEG_INFINITY; col_stride * n + 5];
        for j in 0..n {
            for i in 0..n {
                backing[j * col_stride + i * row_stride] = l_cm[(i, j)];
            }
        }
        let mut l_strided =
            MatMut::from_strided_slice_mut(&mut backing, n, n, row_stride, col_stride).unwrap();

        let upper_cm_before = snapshot_bits(l_cm.as_ref());

        // Update all three layouts.
        cholesky_rank1_update_in_place(l_cm.as_mut(), &x, alpha, &mut ws).unwrap();
        cholesky_rank1_update_in_place(l_rm.as_mut(), &x, alpha, &mut ws).unwrap();
        cholesky_rank1_update_in_place(l_strided.reborrow_mut(), &x, alpha, &mut ws).unwrap();

        for j in 0..n {
            for i in 0..n {
                if i >= j {
                    assert_eq!(
                        l_cm[(i, j)].to_bits(),
                        l_rm[(i, j)].to_bits(),
                        "update ColMajor vs RowMajor bit mismatch at ({i}, {j}), n={n}"
                    );
                    assert_eq!(
                        l_cm[(i, j)].to_bits(),
                        l_strided[(i, j)].to_bits(),
                        "update ColMajor vs Strided bit mismatch at ({i}, {j}), n={n}"
                    );
                } else {
                    let orig_bits = upper_cm_before[j * n + i];
                    assert_eq!(l_cm[(i, j)].to_bits(), orig_bits);
                    assert_eq!(l_rm[(i, j)].to_bits(), orig_bits);
                    assert_eq!(l_strided[(i, j)].to_bits(), orig_bits);
                }
            }
        }

        // Downdate all three layouts.
        cholesky_rank1_downdate_in_place(l_cm.as_mut(), &x, alpha, &mut ws).unwrap();
        cholesky_rank1_downdate_in_place(l_rm.as_mut(), &x, alpha, &mut ws).unwrap();
        cholesky_rank1_downdate_in_place(l_strided.reborrow_mut(), &x, alpha, &mut ws).unwrap();

        for j in 0..n {
            for i in 0..n {
                if i >= j {
                    assert_eq!(
                        l_cm[(i, j)].to_bits(),
                        l_rm[(i, j)].to_bits(),
                        "downdate ColMajor vs RowMajor bit mismatch at ({i}, {j}), n={n}"
                    );
                    assert_eq!(
                        l_cm[(i, j)].to_bits(),
                        l_strided[(i, j)].to_bits(),
                        "downdate ColMajor vs Strided bit mismatch at ({i}, {j}), n={n}"
                    );
                } else {
                    let orig_bits = upper_cm_before[j * n + i];
                    assert_eq!(l_cm[(i, j)].to_bits(), orig_bits);
                    assert_eq!(l_rm[(i, j)].to_bits(), orig_bits);
                    assert_eq!(l_strided[(i, j)].to_bits(), orig_bits);
                }
            }
        }
    }
}

#[test]
fn cholesky_rank1_downdate_fail_closed_zero_mutated_bytes() {
    let mut ws = Workspace::new();

    // 1. Exact singular boundary: L = I_4, x = [0.5, 0.5, 0.5, 0.5], alpha = 1.0 => ||p||^2 = 1.
    {
        let mut l = Mat::<f64>::identity(4, 4);
        l[(0, 3)] = f64::NAN;
        let before = snapshot_bits(l.as_ref());
        let err = cholesky_rank1_downdate_in_place(l.as_mut(), &[0.5, 0.5, 0.5, 0.5], 1.0, &mut ws)
            .unwrap_err();
        assert!(matches!(
            err,
            Error::NotPositiveDefinite { pivot_index: 3, .. }
        ));
        assert_eq!(snapshot_bits(l.as_ref()), before);
    }

    // 2. 2^-106 boundary overshoot: p_0 = 1 - 2^-53, p_1 = 2^-26 => p_0^2 + p_1^2 = 1 + 2^-106 > 1.
    {
        let mut l = Mat::<f64>::identity(2, 2);
        let before = snapshot_bits(l.as_ref());
        let p0 = 1.0 - scale_by_pow2_exp(1.0, -53);
        let p1 = scale_by_pow2_exp(1.0, -26);
        let err =
            cholesky_rank1_downdate_in_place(l.as_mut(), &[p0, p1], 1.0, &mut ws).unwrap_err();
        assert!(matches!(
            err,
            Error::NotPositiveDefinite { pivot_index: 1, .. }
        ));
        assert_eq!(snapshot_bits(l.as_ref()), before);
    }

    // 3. Subnormal-square overshoot: sum_{k=0..4} 0.5^2 = 1.0, p_4 = 2^-600 => > 1.
    {
        let mut l = Mat::<f64>::identity(6, 6);
        let before = snapshot_bits(l.as_ref());
        let x = [0.5, 0.5, 0.5, 0.5, scale_by_pow2_exp(1.0, -600), 0.0];
        let err = cholesky_rank1_downdate_in_place(l.as_mut(), &x, 1.0, &mut ws).unwrap_err();
        assert!(matches!(err, Error::NotPositiveDefinite { .. }));
        assert_eq!(snapshot_bits(l.as_ref()), before);
    }

    // 4. General SPD matrix downdated beyond SPD via `Cholesky::rank1_downdate_in_place`.
    {
        let a = build_spd(12);
        let mut chol = Cholesky::factor(a.as_ref()).unwrap();
        let before = snapshot_bits(chol.lower_factor());
        let x = Col::from_fn(12, |i| (i as f64 + 1.0) * 10.0);
        let err = chol
            .rank1_downdate_in_place(x.as_ref(), 1.0, &mut ws)
            .unwrap_err();
        assert!(matches!(err, Error::NotPositiveDefinite { .. }));
        assert_eq!(snapshot_bits(chol.lower_factor()), before);
    }
}

#[test]
fn cholesky_rank1_extreme_scales_and_overflow_atomicity() {
    let mut ws = Workspace::new();
    let n = 8;
    let a = build_spd(n);
    let base_chol = Cholesky::factor(a.as_ref()).unwrap();
    let base_l = clone_mat(base_chol.lower_factor());
    let base_x: Vec<f64> = (0..n)
        .map(|i| (((i * 11 + 3) % 19) as f64 - 9.0) * 0.04)
        .collect();

    // Test (L scale, x scale, alpha) combinations spanning 1e±150 and alpha = 1e±300.
    let cases = [
        (1.0e-150_f64, 1.0e-150_f64, 1.5_f64),
        (1.0e150_f64, 1.0e150_f64, 1.5_f64),
        (1.0_f64, 1.0e-150_f64, 1.0e300_f64),
        (1.0_f64, 1.0e150_f64, 1.0e-300_f64),
        (1.0e-150_f64, 1.0_f64, 1.0e-300_f64),
        (1.0e150_f64, 1.0_f64, 1.0e300_f64),
    ];

    for (l_scale, x_scale, alpha) in cases {
        let mut l = Mat::from_fn(n, n, |i, j| {
            if i >= j {
                base_l[(i, j)] * l_scale
            } else {
                0.0
            }
        });
        let l_orig = l.clone();
        let x: Vec<f64> = base_x.iter().map(|&v| v * x_scale).collect();

        cholesky_rank1_update_in_place(l.as_mut(), &x, alpha, &mut ws).unwrap();
        for j in 0..n {
            assert!(l[(j, j)].is_finite() && l[(j, j)] > 0.0);
        }
        cholesky_rank1_downdate_in_place(l.as_mut(), &x, alpha, &mut ws).unwrap();

        // Compare relative to original L (scaled back to O(1) to avoid norm overflow/underflow).
        let inv_scale = 1.0 / l_scale;
        let l_norm = Mat::from_fn(
            n,
            n,
            |i, j| if i >= j { l[(i, j)] * inv_scale } else { 0.0 },
        );
        let l_ref = Mat::from_fn(n, n, |i, j| {
            if i >= j {
                l_orig[(i, j)] * inv_scale
            } else {
                0.0
            }
        });
        assert!(
            rel_frob_diff(l_norm.as_ref(), l_ref.as_ref()) <= 1.0e-12,
            "extreme-scale roundtrip failed for (l_scale={l_scale:e}, x_scale={x_scale:e}, alpha={alpha:e})"
        );
    }

    // Overflow rejection leaves L completely unmodified (`0` mutated bytes).
    let mut l_over = Mat::from_fn(4, 4, |i, j| if i == j { 1.0e300 } else { 0.0 });
    let before = snapshot_bits(l_over.as_ref());
    let err = cholesky_rank1_update_in_place(
        l_over.as_mut(),
        &[1.0e308, 1.0e308, 1.0e308, 1.0e308],
        4.0,
        &mut ws,
    )
    .unwrap_err();
    assert!(matches!(err, Error::NumericalInstability { .. }));
    assert_eq!(snapshot_bits(l_over.as_ref()), before);
    assert!(cholesky_rank1_workspace_bytes(0).unwrap() == 0);
}

// ============================================================================
// RandomizedSvd Integration Tests
// ============================================================================

fn build_decaying_matrix(m: usize, n: usize, true_rank: usize, noise: f64) -> Mat<f64> {
    // Build orthonormal factors via ThinSvd on deterministic pseudo-random matrices.
    let raw_u = Mat::from_fn(m, true_rank, |i, j| {
        (((i * 31 + j * 17 + 7) % 101) as f64 - 50.0) / 50.0
    });
    let raw_v = Mat::from_fn(n, true_rank, |i, j| {
        (((i * 23 + j * 41 + 11) % 103) as f64 - 51.0) / 51.0
    });
    let u_svd = ThinSvd::factor_thin(raw_u.as_ref()).unwrap();
    let v_svd = ThinSvd::factor_thin(raw_v.as_ref()).unwrap();
    let u_orth = u_svd.u();
    let v_orth = v_svd.u();

    let mut a = Mat::zeros(m, n);
    for r in 0..true_rank {
        let sigma = 10.0 * 0.5_f64.powi(r as i32);
        for j in 0..n {
            let vr = sigma * v_orth[(j, r)];
            for i in 0..m {
                a[(i, j)] += u_orth[(i, r)] * vr;
            }
        }
    }
    if noise > 0.0 {
        for j in 0..n {
            for i in 0..m {
                a[(i, j)] += noise * ((((i * 73 + j * 29 + 3) % 97) as f64 - 48.0) / 48.0);
            }
        }
    }
    a
}

fn reconstruct_svd(u: MatRef<'_, f64>, s: &[f64], v: MatRef<'_, f64>) -> Mat<f64> {
    let m = u.nrows();
    let k = s.len();
    let us = Mat::from_fn(m, k, |i, j| u[(i, j)] * s[j]);
    gemm(us.as_ref(), v.transpose(), Par::Seq).unwrap()
}

#[test]
fn randomized_svd_low_rank_and_decaying_tall_and_wide() {
    for (m, n) in [(120_usize, 40_usize), (40, 120)] {
        // 1. Exact low-rank matrix (rank = 6).
        let a_low = build_decaying_matrix(m, n, 6, 0.0);
        let exact_low = ThinSvd::factor_thin(a_low.as_ref()).unwrap();
        let rsvd_low = RandomizedSvd::factor(a_low.as_ref(), 6, 6, 2, 12345).unwrap();

        assert_eq!(rsvd_low.nrows(), m);
        assert_eq!(rsvd_low.ncols(), n);
        assert_eq!(rsvd_low.rank(), 6);
        assert!(ortho_error(rsvd_low.u()) <= 1.0e-13);
        assert!(ortho_error(rsvd_low.v()) <= 1.0e-13);

        let recon_low = reconstruct_svd(rsvd_low.u(), rsvd_low.singular_values(), rsvd_low.v());
        assert!(
            rel_frob_diff(recon_low.as_ref(), a_low.as_ref()) <= 1.0e-12,
            "low-rank {m}x{n} reconstruction error too large"
        );
        for i in 0..6 {
            let s_got = rsvd_low.singular_values()[i];
            let s_ref = exact_low.singular_values()[i];
            assert!(
                (s_got - s_ref).abs() <= 1.0e-12 * s_ref.max(1.0),
                "low-rank {m}x{n} singular value {i} mismatch: got={s_got}, ref={s_ref}"
            );
        }

        // 2. Decaying spectrum with noise tail.
        let a_dec = build_decaying_matrix(m, n, 8, 1.0e-3);
        let exact_dec = ThinSvd::factor_thin(a_dec.as_ref()).unwrap();
        let rsvd_dec = RandomizedSvd::factor(a_dec.as_ref(), 8, 8, 2, 999).unwrap();

        assert!(ortho_error(rsvd_dec.u()) <= 1.0e-13);
        assert!(ortho_error(rsvd_dec.v()) <= 1.0e-13);
        assert!(
            rsvd_dec
                .singular_values()
                .windows(2)
                .all(|w| w[0] >= w[1] && w[1] >= 0.0)
        );

        let recon_dec = reconstruct_svd(rsvd_dec.u(), rsvd_dec.singular_values(), rsvd_dec.v());
        let opt_tail_err = exact_dec.singular_values()[8..]
            .iter()
            .map(|&s| s * s)
            .sum::<f64>()
            .sqrt();
        let got_err = {
            let diff = Mat::from_fn(m, n, |i, j| a_dec[(i, j)] - recon_dec[(i, j)]);
            frobenius_norm(diff.as_ref()).unwrap()
        };
        assert!(
            got_err <= 1.05 * opt_tail_err + 1.0e-12 * frobenius_norm(a_dec.as_ref()).unwrap(),
            "decaying {m}x{n} error {got_err:e} exceeded optimal {opt_tail_err:e}"
        );
    }
}

#[test]
fn randomized_svd_omega_short_circuit_zero_extreme_and_determinism() {
    // 1. `factor_with_omega` (including omega.ncols() > min_dim cap).
    let a = build_decaying_matrix(60, 24, 5, 0.0);
    let omega = Mat::from_fn(24, 12, |i, j| {
        (((i * 17 + j * 31 + 5) % 97) as f64 - 48.0) / 32.0
    });
    let r_omega =
        RandomizedSvd::factor_with_omega(a.as_ref(), omega.as_ref(), 5, 2, Par::Seq).unwrap();
    assert!(ortho_error(r_omega.u()) <= 1.0e-13);
    assert!(ortho_error(r_omega.v()) <= 1.0e-13);
    let recon = reconstruct_svd(r_omega.u(), r_omega.singular_values(), r_omega.v());
    assert!(rel_frob_diff(recon.as_ref(), a.as_ref()) <= 1.0e-12);

    // 2. Full-rank short-circuit matches exact `ThinSvd` truncated to `rank`.
    let exact = ThinSvd::factor_thin(a.as_ref()).unwrap();
    let short = RandomizedSvd::factor(a.as_ref(), 10, 20, 1, 7).unwrap();
    assert_eq!(short.rank(), 10);
    for (&got, &want) in short
        .singular_values()
        .iter()
        .zip(&exact.singular_values()[..10])
    {
        assert_eq!(got.to_bits(), want.to_bits());
    }
    assert_mat_bits_eq(
        short.u(),
        exact.u().subcols(0, 10).unwrap(),
        "short-circuit U",
    );
    assert_mat_bits_eq(
        short.v(),
        exact.v().subcols(0, 10).unwrap(),
        "short-circuit V",
    );

    // 3. Zero matrix and rank-deficient (`actual_rank = 2 < rank = 6 < ell = 10`).
    let zero = Mat::zeros(40, 24);
    let r_zero = RandomizedSvd::factor(zero.as_ref(), 6, 4, 2, 11).unwrap();
    assert!(r_zero.singular_values().iter().all(|&s| s == 0.0));
    assert!(ortho_error(r_zero.u()) <= 1.0e-13);
    assert!(ortho_error(r_zero.v()) <= 1.0e-13);

    let rank2 = build_decaying_matrix(40, 24, 2, 0.0);
    let r_def = RandomizedSvd::factor(rank2.as_ref(), 6, 4, 2, 11).unwrap();
    assert!(ortho_error(r_def.u()) <= 1.0e-13);
    assert!(ortho_error(r_def.v()) <= 1.0e-13);
    assert!(r_def.singular_values()[0] > 1.0);
    assert!(r_def.singular_values()[2..].iter().all(|&s| s <= 1.0e-12));

    // 4. Extreme scales: `1e-300`, `1e300`, and subnormals (`2^-1050`).
    let base = build_decaying_matrix(48, 24, 4, 0.0);
    let base_exact = ThinSvd::factor_thin(base.as_ref()).unwrap();
    for scale in [1.0e-300_f64, 1.0e300_f64] {
        let scaled = Mat::from_fn(48, 24, |i, j| base[(i, j)] * scale);
        let r = RandomizedSvd::factor(scaled.as_ref(), 4, 6, 2, 42).unwrap();
        assert!(ortho_error(r.u()) <= 1.0e-13);
        assert!(ortho_error(r.v()) <= 1.0e-13);
        for (i, (&got, &sv)) in r
            .singular_values()
            .iter()
            .zip(&base_exact.singular_values()[..4])
            .enumerate()
        {
            let expected = sv * scale;
            assert!(
                ((got - expected) / expected).abs() <= 1.0e-11,
                "extreme scale {scale:e} sv[{i}] mismatch: got={got:e}, expected={expected:e}",
            );
        }
    }
    let sub_scale = scale_by_pow2_exp(1.0, -1050);
    let sub_svd_mat = Mat::from_fn(48, 24, |i, j| base[(i, j)] * sub_scale);
    // Exact lossless power-of-two upscaling recovers the ground-truth spectrum of the
    // subnormal-quantized matrix without trailing noise modes underflowing `ThinSvd`.
    let sub_rescaled = Mat::from_fn(48, 24, |i, j| scale_by_pow2_exp(sub_svd_mat[(i, j)], 1050));
    let sub_exact = ThinSvd::factor_thin(sub_rescaled.as_ref()).unwrap();
    let sub_r = RandomizedSvd::factor(sub_svd_mat.as_ref(), 4, 6, 2, 42).unwrap();
    assert!(ortho_error(sub_r.u()) <= 1.0e-13);
    assert!(ortho_error(sub_r.v()) <= 1.0e-13);
    for (i, (&got, &want_up)) in sub_r
        .singular_values()
        .iter()
        .zip(&sub_exact.singular_values()[..4])
        .enumerate()
    {
        let want = scale_by_pow2_exp(want_up, -1050);
        assert!(
            (got - want).abs() <= 4.0 * f64::from_bits(1),
            "subnormal sv[{i}] mismatch: got={got:e}, want={want:e}",
        );
    }

    // 5. `Par::Seq == Par::Threads(4)` bitwise `0`-ULP determinism (tall & wide, plus `factor_into`).
    for (m, n) in [(96_usize, 40_usize), (40, 96)] {
        let mat = build_decaying_matrix(m, n, 6, 1.0e-2);
        let seq = RandomizedSvd::factor_with_par(mat.as_ref(), 6, 6, 2, 2025, Par::Seq).unwrap();
        let par =
            RandomizedSvd::factor_with_par(mat.as_ref(), 6, 6, 2, 2025, Par::Threads(4)).unwrap();

        assert_eq!(
            seq.singular_values()
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>(),
            par.singular_values()
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>(),
            "RandomizedSvd {m}x{n} singular values 1T vs 4T bit mismatch"
        );
        assert_mat_bits_eq(par.u(), seq.u(), "RandomizedSvd U 1T vs 4T");
        assert_mat_bits_eq(par.v(), seq.v(), "RandomizedSvd V 1T vs 4T");

        let mut buf = RandomizedSvdBuffer::new();
        let mut ws = Workspace::new();
        let into = RandomizedSvd::factor_into(
            mat.as_ref(),
            6,
            6,
            2,
            2025,
            Par::Threads(4),
            &mut buf,
            &mut ws,
        )
        .unwrap();
        assert_mat_bits_eq(into.u(), seq.u(), "RandomizedSvd factor_into U vs Seq");
        assert_mat_bits_eq(into.v(), seq.v(), "RandomizedSvd factor_into V vs Seq");
    }
}

// ============================================================================
// RandomizedSymEig Integration Tests
// ============================================================================

fn build_symmetric_with_spectrum(n: usize, evals: &[f64]) -> Mat<f64> {
    let k = evals.len();
    let raw = Mat::from_fn(n, k, |i, j| {
        (((i * 37 + j * 19 + 13) % 101) as f64 - 50.0) / 50.0
    });
    let q_svd = ThinSvd::factor_thin(raw.as_ref()).unwrap();
    let q = q_svd.u();
    let mut a = Mat::zeros(n, n);
    for r in 0..k {
        let lam = evals[r];
        for j in 0..n {
            let v = lam * q[(j, r)];
            for i in 0..n {
                a[(i, j)] += q[(i, r)] * v;
            }
        }
    }
    // Enforce exact bitwise symmetry.
    for j in 0..n {
        for i in (j + 1)..n {
            let avg = 0.5 * (a[(i, j)] + a[(j, i)]);
            a[(i, j)] = avg;
            a[(j, i)] = avg;
        }
    }
    a
}

fn eigenpair_residual(a: MatRef<'_, f64>, u: MatRef<'_, f64>, evals: &[f64]) -> f64 {
    let au = gemm(a, u, Par::Seq).unwrap();
    let u_lam = Mat::from_fn(u.nrows(), u.ncols(), |i, j| u[(i, j)] * evals[j]);
    let diff = Mat::from_fn(u.nrows(), u.ncols(), |i, j| au[(i, j)] - u_lam[(i, j)]);
    frobenius_norm(diff.as_ref()).unwrap() / frobenius_norm(a).unwrap().max(1.0e-300)
}

#[test]
fn randomized_symeig_spd_indefinite_tie_breaking_and_residual() {
    let n = 64;

    // 1. SPD matrix with clear spectral gap.
    let spd_evals = [20.0, 12.0, 7.0, 4.0, 2.0, 1.0, 0.05, 0.02];
    let a_spd = build_symmetric_with_spectrum(n, &spd_evals);
    let exact_spd = SymEig::factor(a_spd.as_ref()).unwrap();
    let r_spd = RandomizedSymEig::factor(a_spd.as_ref(), 6, 8, 2, 101).unwrap();

    assert_eq!(r_spd.dim(), n);
    assert_eq!(r_spd.rank(), 6);
    assert!(ortho_error(r_spd.eigenvectors()) <= 1.0e-13);
    assert!(
        eigenpair_residual(a_spd.as_ref(), r_spd.eigenvectors(), r_spd.eigenvalues()) <= 1.0e-12
    );

    let mut exact_sorted: Vec<f64> = exact_spd.eigenvalues().to_vec();
    exact_sorted.sort_unstable_by(|a, b| b.abs().total_cmp(&a.abs()).then_with(|| b.total_cmp(a)));
    for (i, &want) in exact_sorted.iter().enumerate().take(6) {
        assert!(
            (r_spd.eigenvalues()[i] - want).abs() <= 1.0e-12 * want.abs().max(1.0),
            "SPD eigenvalue[{i}] mismatch: got={}, ref={want}",
            r_spd.eigenvalues()[i],
        );
    }

    // 2. Indefinite matrix with alternating signs and distinct magnitudes.
    let indef_evals = [15.0, -10.0, 6.0, -5.0, 3.0, -2.0, 0.1, -0.05];
    let a_indef = build_symmetric_with_spectrum(n, &indef_evals);
    let r_indef = RandomizedSymEig::factor(a_indef.as_ref(), 6, 8, 2, 202).unwrap();

    assert!(ortho_error(r_indef.eigenvectors()) <= 1.0e-13);
    assert!(
        eigenpair_residual(
            a_indef.as_ref(),
            r_indef.eigenvectors(),
            r_indef.eigenvalues()
        ) <= 1.0e-12
    );

    let expected_order = [15.0, -10.0, 6.0, -5.0, 3.0, -2.0];
    for (i, &want) in expected_order.iter().enumerate() {
        assert!(
            (r_indef.eigenvalues()[i] - want).abs() <= 1.0e-11,
            "indefinite eigenvalue[{i}] mismatch: got={}, expected={want}",
            r_indef.eigenvalues()[i],
        );
    }
    assert!(
        r_indef
            .eigenvalues()
            .windows(2)
            .all(|w| w[0].abs() >= w[1].abs())
    );

    // 3. Exact bitwise `+lambda` before `-lambda` tie-break in both full-rank short-circuit
    //    (`ell == n`) and Rayleigh-Ritz subspace (`ell < n`) paths.
    let diag_tie = Mat::from_fn(24, 24, |i, j| {
        if i != j {
            0.0
        } else {
            match i {
                0 => -5.0,
                1 => 5.0,
                2 => -9.0,
                3 => 9.0,
                _ => 0.0,
            }
        }
    });
    let r_tie_full = RandomizedSymEig::factor(diag_tie.as_ref(), 4, 20, 1, 303).unwrap();
    assert_eq!(r_tie_full.eigenvalues(), &[9.0, -9.0, 5.0, -5.0]);

    let omega_axes = Mat::from_fn(24, 6, |i, j| if i == j { 1.0 } else { 0.0 });
    let r_tie_sub =
        RandomizedSymEig::factor_with_omega(diag_tie.as_ref(), omega_axes.as_ref(), 4, 1, Par::Seq)
            .unwrap();
    assert_eq!(r_tie_sub.eigenvalues(), &[9.0, -9.0, 5.0, -5.0]);
}

#[test]
fn randomized_symeig_omega_short_circuit_extreme_and_determinism() {
    let n = 48;
    let evals = [12.0, -8.0, 5.0, -3.0, 1.5];
    let a = build_symmetric_with_spectrum(n, &evals);

    // 1. `factor_with_omega`.
    let omega = Mat::from_fn(n, 12, |i, j| {
        (((i * 19 + j * 43 + 7) % 101) as f64 - 50.0) / 32.0
    });
    let r_omega =
        RandomizedSymEig::factor_with_omega(a.as_ref(), omega.as_ref(), 5, 2, Par::Seq).unwrap();
    assert!(ortho_error(r_omega.eigenvectors()) <= 1.0e-13);
    assert!(
        eigenpair_residual(a.as_ref(), r_omega.eigenvectors(), r_omega.eigenvalues()) <= 1.0e-12
    );

    // 2. Full-rank short-circuit matches exact `SymEig` ordered by descending |lambda|.
    let exact = SymEig::factor(a.as_ref()).unwrap();
    let short = RandomizedSymEig::factor(a.as_ref(), 8, n, 1, 7).unwrap();
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_unstable_by(|&i, &j| {
        let li = exact.eigenvalues()[i];
        let lj = exact.eigenvalues()[j];
        lj.abs()
            .total_cmp(&li.abs())
            .then_with(|| lj.total_cmp(&li))
            .then_with(|| i.cmp(&j))
    });
    for (col, &src_col) in order.iter().enumerate().take(8) {
        let ev_expected = exact.eigenvalues()[src_col];
        let ev_expected = if ev_expected == 0.0 { 0.0 } else { ev_expected };
        assert_eq!(short.eigenvalues()[col].to_bits(), ev_expected.to_bits());
        for row in 0..n {
            assert_eq!(
                short.eigenvectors()[(row, col)].to_bits(),
                exact.eigenvectors()[(row, src_col)].to_bits()
            );
        }
    }

    // 3. Asymmetric input uses symmetric part `0.5 * (A + A^T)`.
    let a_asym = Mat::from_fn(n, n, |i, j| {
        a[(i, j)]
            + if i < j {
                2.5
            } else if i > j {
                -2.5
            } else {
                0.0
            }
    });
    let r_asym = RandomizedSymEig::factor(a_asym.as_ref(), 5, 8, 2, 55).unwrap();
    assert!(ortho_error(r_asym.eigenvectors()) <= 1.0e-13);
    assert!(eigenpair_residual(a.as_ref(), r_asym.eigenvectors(), r_asym.eigenvalues()) <= 1.0e-12);

    // 4. Extreme scales (`1e-300`, `1e300`, subnormal `2^-1050`).
    for scale in [1.0e-300_f64, 1.0e300_f64] {
        let scaled = Mat::from_fn(n, n, |i, j| a[(i, j)] * scale);
        let r = RandomizedSymEig::factor(scaled.as_ref(), 5, 8, 2, 77).unwrap();
        assert!(ortho_error(r.eigenvectors()) <= 1.0e-13);
        for (i, &ev) in evals.iter().enumerate() {
            let expected = ev * scale;
            assert!(
                ((r.eigenvalues()[i] - expected) / expected).abs() <= 1.0e-11,
                "extreme scale {scale:e} eig[{i}] mismatch: got={:e}, expected={expected:e}",
                r.eigenvalues()[i]
            );
        }
    }
    let sub_scale = scale_by_pow2_exp(1.0, -1050);
    let sub_sym = Mat::from_fn(n, n, |i, j| a[(i, j)] * sub_scale);
    let sub_sym_rescaled = Mat::from_fn(n, n, |i, j| scale_by_pow2_exp(sub_sym[(i, j)], 1050));
    let sub_exact_eig = SymEig::factor(sub_sym_rescaled.as_ref()).unwrap();
    let mut sub_exact_sorted: Vec<f64> = sub_exact_eig.eigenvalues().to_vec();
    sub_exact_sorted
        .sort_unstable_by(|x, y| y.abs().total_cmp(&x.abs()).then_with(|| y.total_cmp(x)));
    let sub_r_eig = RandomizedSymEig::factor(sub_sym.as_ref(), 5, 8, 2, 77).unwrap();
    assert!(ortho_error(sub_r_eig.eigenvectors()) <= 1.0e-13);
    for (i, (&got, &want_up)) in sub_r_eig
        .eigenvalues()
        .iter()
        .zip(&sub_exact_sorted[..5])
        .enumerate()
    {
        let want = scale_by_pow2_exp(want_up, -1050);
        assert!(
            (got - want).abs() <= 4.0 * f64::from_bits(1),
            "subnormal eig[{i}] mismatch: got={got:e}, want={want:e}",
        );
    }

    // 5. `Par::Seq == Par::Threads(4)` bitwise `0`-ULP determinism (`factor_with_par` & `factor_into`).
    let dense_sym = Mat::from_fn(80, 80, |i, j| {
        let lo = i.min(j);
        let hi = i.max(j);
        let v = (((lo * 53 + hi * 17 + 9) % 1009) as f64 - 504.0) / 256.0;
        if i == j {
            if i % 2 == 0 { v + 5.0 } else { -5.0 - v }
        } else {
            v
        }
    });
    let seq =
        RandomizedSymEig::factor_with_par(dense_sym.as_ref(), 8, 8, 2, 404, Par::Seq).unwrap();
    let par = RandomizedSymEig::factor_with_par(dense_sym.as_ref(), 8, 8, 2, 404, Par::Threads(4))
        .unwrap();
    assert_eq!(
        seq.eigenvalues()
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>(),
        par.eigenvalues()
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>(),
        "RandomizedSymEig eigenvalues 1T vs 4T bit mismatch"
    );
    assert_mat_bits_eq(
        par.eigenvectors(),
        seq.eigenvectors(),
        "RandomizedSymEig eigenvectors 1T vs 4T",
    );

    let mut buf = RandomizedSymEigBuffer::new();
    let mut ws = Workspace::new();
    let into = RandomizedSymEig::factor_into(
        dense_sym.as_ref(),
        8,
        8,
        2,
        404,
        Par::Threads(4),
        &mut buf,
        &mut ws,
    )
    .unwrap();
    assert_mat_bits_eq(
        into.eigenvectors(),
        seq.eigenvectors(),
        "RandomizedSymEig factor_into eigenvectors vs Seq",
    );
}
