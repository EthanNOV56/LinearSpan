//! Regression tests for fixed-tree parallel TSQR (`m >> n`), blocked `*tpqrt` triangular QR merge
//! & panel updates, and compact-WY orthogonal actions on `ColPivQr` (#31).
#![forbid(unsafe_code)]

use linearspan_blas::{gemm, gemv};
use linearspan_core::{Error, Mat, MatMut, MatRef, Par, Workspace, frobenius_norm, l2_norm};
use linearspan_dense::{
    ColPivQr, ColPivQrBuffer, UnpivotedQr, merge_triangular_qr, merge_triangular_qr_into,
    triangular_qr_merge_workspace_bytes, triangular_qr_panel_workspace_bytes,
    update_triangular_qr_panel_in_place,
};

fn assert_orthonormal(q: MatRef<'_, f64>, tol: f64, label: &str) {
    let k = q.ncols();
    if k == 0 {
        return;
    }
    let Ok(qtq) = gemm(q.transpose(), q, Par::Seq) else {
        assert_eq!(label, "gemm(Q^T, Q) unexpectedly failed");
        return;
    };
    let mut diff_sq = 0.0_f64;
    for j in 0..k {
        for i in 0..k {
            let want = if i == j { 1.0 } else { 0.0 };
            let d = qtq[(i, j)] - want;
            diff_sq = d.mul_add(d, diff_sq);
        }
    }
    let err = diff_sq.sqrt();
    assert!(
        err <= tol,
        "{label}: ||Q^T Q - I_{k}||_F = {err:e} > {tol:e}"
    );
}

fn assert_mat_bits_eq(a: MatRef<'_, f64>, b: MatRef<'_, f64>, label: &str) {
    assert_eq!(a.shape(), b.shape(), "{label}: shape mismatch");
    for j in 0..a.ncols() {
        for i in 0..a.nrows() {
            assert_eq!(
                a[(i, j)].to_bits(),
                b[(i, j)].to_bits(),
                "{label}: bit mismatch at ({i}, {j}): {:e} vs {:e}",
                a[(i, j)],
                b[(i, j)]
            );
        }
    }
}

#[test]
fn tsqr_fixed_tree_0ulp_determinism_orthogonality_nullspace_and_layouts() {
    // Odd, boundary, and multi-block leaf shapes exercising 4, 8, and 32 leaves.
    for (m, n) in [(2_048, 8), (2_113, 19), (4_097, 33), (10_003, 20)] {
        let padded = Mat::from_fn(m + 2, n + 2, |i, j| {
            if i == 0 || i > m || j == 0 || j > n {
                return f64::NAN;
            }
            let r = i - 1;
            let c = j - 1;
            if c == n / 2 {
                // Interior zero column to verify rank-deficient identity reflectors in TSQR.
                return 0.0;
            }
            let v = (((r * 73 + c * 31 + r * c * 7 + 11) % 509) as f64 - 254.0) / 256.0;
            if r == c { v + 6.0 } else { v }
        });
        let a_sub = padded.as_ref().submatrix(1, 1, m, n).unwrap();
        let a_cm = a_sub.to_owned_mat();
        let a_rm = a_cm.to_row_major();

        let qr_seq = UnpivotedQr::factor_with_par(a_cm.as_ref(), Par::Seq).unwrap();
        let qr_2t = UnpivotedQr::factor_with_par(a_cm.as_ref(), Par::Threads(2)).unwrap();
        let qr_4t = UnpivotedQr::factor_with_par(a_cm.as_ref(), Par::Threads(4)).unwrap();
        let qr_rm = UnpivotedQr::factor_with_par(a_rm.as_ref(), Par::Threads(4)).unwrap();
        let qr_sub = UnpivotedQr::factor_with_par(a_sub, Par::Threads(4)).unwrap();

        assert_eq!(qr_seq.r_diag_abs()[n / 2], 0.0);
        for other in [&qr_2t, &qr_4t, &qr_rm, &qr_sub] {
            assert_mat_bits_eq(
                qr_seq.r_factor(),
                other.r_factor(),
                &format!("TSQR R {m}x{n}"),
            );
        }

        let q_thin = qr_seq.q_cols(0..n).unwrap();
        let q_thin_4t = qr_4t.q_cols(0..n).unwrap();
        assert_mat_bits_eq(
            q_thin.as_ref(),
            q_thin_4t.as_ref(),
            &format!("TSQR Q_thin {m}x{n}"),
        );
        assert_orthonormal(q_thin.as_ref(), 1e-14, &format!("TSQR Q_thin {m}x{n}"));

        let recon = gemm(q_thin.as_ref(), qr_seq.r_factor(), Par::Seq).unwrap();
        let diff = Mat::from_fn(m, n, |i, j| recon[(i, j)] - a_cm[(i, j)]);
        let a_norm = frobenius_norm(a_cm.as_ref()).unwrap();
        let err = frobenius_norm(diff.as_ref()).unwrap();
        assert!(
            err <= 1e-13 * a_norm,
            "TSQR {m}x{n} recon err = {err:e} (||A||_F = {a_norm:e})"
        );

        // Slice straddling leading columns and left-nullspace orthogonal complement.
        let q_straddle = qr_seq.q_cols((n - 3)..(n + 5)).unwrap();
        assert_orthonormal(
            q_straddle.as_ref(),
            1e-14,
            &format!("TSQR q_straddle {m}x{n}"),
        );
        let q_null = qr_seq.q_cols(n..(n + 6)).unwrap();
        assert_orthonormal(q_null.as_ref(), 1e-14, &format!("TSQR q_null {m}x{n}"));
        let at_qnull = gemm(a_cm.as_ref().transpose(), q_null.as_ref(), Par::Seq).unwrap();
        assert!(
            frobenius_norm(at_qnull.as_ref()).unwrap() <= 1e-13 * a_norm,
            "TSQR {m}x{n} nullspace residual too large"
        );

        // Verify Q^T * A == [R; 0] and Q * (Q^T * rhs) == rhs across column- and row-major views.
        let mut ws = Workspace::new();
        let mut qt_a = a_cm.clone();
        qr_seq
            .apply_q_transpose_left_in_place(qt_a.as_mut(), &mut ws)
            .unwrap();
        let top_diff = Mat::from_fn(n, n, |i, j| qt_a[(i, j)] - qr_seq.r_factor()[(i, j)]);
        assert!(frobenius_norm(top_diff.as_ref()).unwrap() <= 1e-13 * a_norm);
        let bot_norm = frobenius_norm(qt_a.as_ref().subrows(n, m - n).unwrap()).unwrap();
        assert!(bot_norm <= 1e-13 * a_norm);

        let rhs = Mat::from_fn_row_major(m, 3, |i, j| ((i * 19 + j * 41) % 113) as f64 - 56.0);
        let mut rhs_work = rhs.clone();
        qr_seq
            .apply_q_left_in_place(rhs_work.as_mut(), &mut ws)
            .unwrap();
        qr_seq
            .apply_q_transpose_left_in_place(rhs_work.as_mut(), &mut ws)
            .unwrap();
        let rt_diff = Mat::from_fn(m, 3, |i, j| rhs_work[(i, j)] - rhs[(i, j)]);
        assert!(
            frobenius_norm(rt_diff.as_ref()).unwrap()
                <= 1e-13 * frobenius_norm(rhs.as_ref()).unwrap()
        );
    }
}

#[test]
fn tsqr_extreme_scales_cross_leaf_mixed_exponents_and_canonical_errors() {
    let (m, n) = (2_100, 6);

    // 1. Uniform extreme scales: deep subnormals (`2^-1071`), `f64::MIN_POSITIVE` (`~2.23e-308`),
    //    `1e-300`, and `1e300`.
    for scale in [f64::from_bits(8), f64::MIN_POSITIVE, 1e-300, 1e300] {
        let a = Mat::from_fn(m, n, |i, j| {
            let v = (((i * 37 + j * 17 + 5) % 97) as f64 - 48.0) / 32.0;
            (if i == j { v + 5.0 } else { v }) * scale
        });
        let qr_seq = UnpivotedQr::factor_with_par(a.as_ref(), Par::Seq).unwrap();
        let qr_4t = UnpivotedQr::factor_with_par(a.as_ref(), Par::Threads(4)).unwrap();
        assert_mat_bits_eq(
            qr_seq.r_factor(),
            qr_4t.r_factor(),
            &format!("TSQR extreme scale {scale:e}"),
        );
        let q_thin = qr_seq.q_cols(0..n).unwrap();
        assert_orthonormal(q_thin.as_ref(), 1e-14, "TSQR extreme Q_thin");

        // At normal extreme scales (`>= f64::MIN_POSITIVE`), R retains all 53 significand bits;
        // at deep subnormal `2^-1071` (`8 * 2^-1074`), R in original units is quantized to the
        // `2^-1074` IEEE-754 subnormal grid (`1 ULP = scale / 8`).
        let rel_tol = if scale >= f64::MIN_POSITIVE {
            1e-13
        } else {
            0.25
        };
        let inv_scale_exp = if scale == f64::from_bits(8) {
            1071
        } else if scale == f64::MIN_POSITIVE {
            1022
        } else {
            0
        };
        for j in 0..n {
            let r_scaled: Vec<f64> = (0..n)
                .map(|i| {
                    if inv_scale_exp != 0 {
                        linearspan_core::norm::scale_by_pow2_exp(
                            qr_seq.r_factor()[(i, j)],
                            inv_scale_exp,
                        )
                    } else {
                        qr_seq.r_factor()[(i, j)] / scale
                    }
                })
                .collect();
            let recon_col = gemv(q_thin.as_ref(), &r_scaled).unwrap();
            let orig_scaled: Vec<f64> = (0..m)
                .map(|i| {
                    if inv_scale_exp != 0 {
                        linearspan_core::norm::scale_by_pow2_exp(a[(i, j)], inv_scale_exp)
                    } else {
                        a[(i, j)] / scale
                    }
                })
                .collect();
            let diff: Vec<f64> = recon_col
                .as_slice()
                .iter()
                .zip(orig_scaled.iter())
                .map(|(x, y)| x - y)
                .collect();
            assert!(l2_norm(&diff) <= rel_tol * l2_norm(&orig_scaled));
        }

        // Extreme-scale apply_q_transpose_left_in_place & apply_q_left_in_place round-trip.
        let mut ws =
            Workspace::with_capacity_bytes(qr_seq.q_cols_workspace_bytes(2).unwrap()).unwrap();
        let cap = ws.capacity_bytes();
        let mut work = a.as_ref().subcols(0, 2).unwrap().to_owned_mat();
        qr_seq
            .apply_q_transpose_left_in_place(work.as_mut(), &mut ws)
            .unwrap();
        qr_seq
            .apply_q_left_in_place(work.as_mut(), &mut ws)
            .unwrap();
        assert_eq!(ws.capacity_bytes(), cap);
        for j in 0..2 {
            for i in [0, 1, 512, 1050, m - 1] {
                let got_s = if inv_scale_exp != 0 {
                    linearspan_core::norm::scale_by_pow2_exp(work[(i, j)], inv_scale_exp)
                } else {
                    work[(i, j)] / scale
                };
                let want_s = if inv_scale_exp != 0 {
                    linearspan_core::norm::scale_by_pow2_exp(a[(i, j)], inv_scale_exp)
                } else {
                    a[(i, j)] / scale
                };
                assert!((got_s - want_s).abs() <= rel_tol.max(1e-12) * want_s.abs().max(1.0));
            }
        }
    }

    // 2. Cross-leaf mixed exponents: leaf 0 has ordinary 1.0 entries, final leaf has 1e290 and
    //    subnormal entries across columns `[1e-260, 1.0, 1e260, ...]`.
    let col_scales = [1e-260, 1.0, 1e260, 1e-150, 1e150, 1.0];
    let mut a_mix = Mat::from_fn(m, n, |i, j| {
        let base = (((i * 29 + j * 13 + 3) % 67) as f64 - 33.0) / 32.0;
        base * col_scales[j]
    });
    a_mix[(m - 3, 5)] = 1e290;
    a_mix[(1, 5)] = f64::from_bits(3);
    let qr_mix_1t = UnpivotedQr::factor_with_par(a_mix.as_ref(), Par::Seq).unwrap();
    let qr_mix_4t = UnpivotedQr::factor_with_par(a_mix.as_ref(), Par::Threads(4)).unwrap();
    assert_mat_bits_eq(
        qr_mix_1t.r_factor(),
        qr_mix_4t.r_factor(),
        "TSQR cross-leaf mixed exponents",
    );
    let q_mix = qr_mix_1t.q_cols(0..n).unwrap();
    assert_orthonormal(q_mix.as_ref(), 1e-14, "TSQR cross-leaf Q_thin");

    // 3. All-zero TSQR matrix: R = 0, Q_thin = [I_n; 0].
    let z = Mat::<f64>::zeros(m, n);
    let qr_z = UnpivotedQr::factor_with_par(z.as_ref(), Par::Threads(4)).unwrap();
    assert_eq!(frobenius_norm(qr_z.r_factor()).unwrap(), 0.0);
    let q_z = qr_z.q_cols(0..n).unwrap();
    for j in 0..n {
        for i in 0..m {
            assert_eq!(q_z[(i, j)], f64::from(i == j));
        }
    }

    // 4. Canonical earliest column-major NonFiniteInput index even when later leaves also contain NaN.
    let mut bad = Mat::from_fn(m, n, |_, _| 1.0);
    bad[(m - 2, 1)] = f64::NAN; // col 1, late leaf -> index m + (m - 2)
    bad[(5, 3)] = f64::INFINITY; // col 3, leaf 0 -> index 3 * m + 5 (later column-major!)
    for par in [Par::Seq, Par::Threads(4)] {
        assert_eq!(
            UnpivotedQr::factor_with_par(bad.as_ref(), par).unwrap_err(),
            Error::NonFiniteInput {
                name: "a".to_owned(),
                index: m + (m - 2),
            }
        );
    }

    // 5. Genuine column norm overflow fails closed with NumericalInstability.
    let huge = Mat::from_fn(m, 2, |_, j| if j == 0 { f64::MAX } else { 1.0 });
    assert!(matches!(
        UnpivotedQr::factor_with_par(huge.as_ref(), Par::Threads(4)),
        Err(Error::NumericalInstability { .. })
    ));
}

#[test]
fn tpqrt_merge_and_panel_update_match_monolithic_qr_and_fail_closed() {
    // 1. Full-rank multi-block n = 45 (> TPQRT_NB = 32) with poisoned strict lower triangles:
    //    every row of R matches monolithic UnpivotedQr up to canonical row sign!
    let (m0, m1, m2, n) = (64, 73, 51, 45);
    let m_tot = m0 + m1 + m2;
    for rank_deficient in [false, true] {
        let a = Mat::from_fn(m_tot, n, |i, j| {
            if rank_deficient && j == 17 {
                return 0.0;
            }
            let v = (((i * 53 + j * 29 + i * j * 3) % 199) as f64 - 99.0) / 64.0;
            if i == j { v + 5.0 } else { v }
        });

        let qr_mono = UnpivotedQr::factor(a.as_ref()).unwrap();
        let r_mono = qr_mono.r_factor();
        let r_mono_norm = frobenius_norm(r_mono).unwrap();
        let ata = gemm(a.as_ref().transpose(), a.as_ref(), Par::Seq).unwrap();
        let ata_norm = frobenius_norm(ata.as_ref()).unwrap();

        let c0 = a.as_ref().subrows(0, m0).unwrap();
        let c1 = a.as_ref().subrows(m0, m1).unwrap();
        let c2 = a.as_ref().subrows(m0 + m1, m2).unwrap();

        let mut r0 = UnpivotedQr::factor(c0).unwrap().r_factor().to_owned_mat();
        let mut r1 = UnpivotedQr::factor(c1).unwrap().r_factor().to_owned_mat();
        let mut r2 = UnpivotedQr::factor(c2).unwrap().r_factor().to_owned_mat();

        // Poison strict lower triangles with NaN to prove they are completely unread!
        for mat in [&mut r0, &mut r1, &mut r2] {
            for j in 0..n {
                for i in (j + 1)..n {
                    mat[(i, j)] = f64::NAN;
                }
            }
        }

        let r01 = merge_triangular_qr(r0.as_ref(), r1.as_ref()).unwrap();
        let mut r_merged = Mat::from_fn(n, n, |_, _| 99.0);
        let mut ws =
            Workspace::with_capacity_bytes(triangular_qr_merge_workspace_bytes(n).unwrap())
                .unwrap();
        merge_triangular_qr_into(r01.as_ref(), r2.as_ref(), r_merged.as_mut(), &mut ws).unwrap();

        let mut r_panel = r0.clone();
        let mut ws_p = Workspace::with_capacity_bytes(
            triangular_qr_panel_workspace_bytes(m1.max(m2), n).unwrap(),
        )
        .unwrap();
        update_triangular_qr_panel_in_place(r_panel.as_mut(), c1, &mut ws_p).unwrap();
        update_triangular_qr_panel_in_place(r_panel.as_mut(), c2, &mut ws_p).unwrap();

        for (label, r_got) in [("tree_merge", &r_merged), ("panel_stream", &r_panel)] {
            for j in 0..n {
                for i in (j + 1)..n {
                    assert_eq!(r_got[(i, j)], 0.0, "{label} strict lower not zeroed");
                }
            }
            if rank_deficient {
                assert_eq!(r_got[(17, 17)], 0.0);
                // Leading full-rank prefix `0..17` still has unique R rows up to sign.
                for i in 0..17 {
                    assert!(
                        (r_got[(i, i)].abs() - r_mono[(i, i)].abs()).abs()
                            <= 1e-12 * r_mono[(i, i)].abs().max(1.0),
                        "{label} prefix diag {i} mismatch"
                    );
                }
            } else {
                // Full-rank R is unique up to row signs across all 45 rows!
                let mut row_signed_diff_sq = 0.0_f64;
                for i in 0..n {
                    let s = if (r_got[(i, i)] >= 0.0) == (r_mono[(i, i)] >= 0.0) {
                        1.0
                    } else {
                        -1.0
                    };
                    for j in i..n {
                        let d = s * r_got[(i, j)] - r_mono[(i, j)];
                        row_signed_diff_sq = d.mul_add(d, row_signed_diff_sq);
                    }
                }
                assert!(
                    row_signed_diff_sq.sqrt() <= 1e-12 * r_mono_norm,
                    "{label} full-rank row-sign-canonical R mismatch"
                );
            }
            let gram = gemm(r_got.as_ref().transpose(), r_got.as_ref(), Par::Seq).unwrap();
            let diff = Mat::from_fn(n, n, |i, j| gram[(i, j)] - ata[(i, j)]);
            assert!(
                frobenius_norm(diff.as_ref()).unwrap() <= 1e-12 * ata_norm,
                "{label} Gram mismatch"
            );
        }
    }

    let mut ws =
        Workspace::with_capacity_bytes(triangular_qr_merge_workspace_bytes(45).unwrap()).unwrap();
    let mut ws_p =
        Workspace::with_capacity_bytes(triangular_qr_panel_workspace_bytes(73, 45).unwrap())
            .unwrap();

    // Regression for `m >= 256` (`NB = 16`) across `17 <= n <= 32` and `33 <= n <= 47`:
    // verifies `triangular_qr_panel_workspace_bytes(m, n)` matches `update_triangular_qr_panel_in_place`
    // with zero workspace growth on pre-sized `Workspace` and succeeds on `Workspace::new()`.
    for (m_big, n_mid) in [(256, 32), (300, 20), (300, 33), (320, 47)] {
        let r_base = Mat::from_fn(n_mid, n_mid, |i, j| {
            if i == j {
                4.0 + (i % 5) as f64 * 0.25
            } else if i < j {
                (((i * 11 + j * 7) % 23) as f64 - 11.0) * 0.05
            } else {
                f64::NAN
            }
        });
        let panel_big = Mat::from_fn(m_big, n_mid, |i, j| {
            (((i * 17 + j * 13 + 3) % 61) as f64 - 30.0) / 32.0
        });

        let mut r_fresh = r_base.clone();
        let mut ws_fresh = Workspace::new();
        update_triangular_qr_panel_in_place(r_fresh.as_mut(), panel_big.as_ref(), &mut ws_fresh)
            .unwrap();

        let exact_bytes = triangular_qr_panel_workspace_bytes(m_big, n_mid).unwrap();
        let mut ws_exact = Workspace::with_capacity_bytes(exact_bytes).unwrap();
        let cap_exact = ws_exact.capacity_bytes();
        let mut r_exact = r_base.clone();
        update_triangular_qr_panel_in_place(r_exact.as_mut(), panel_big.as_ref(), &mut ws_exact)
            .unwrap();
        assert_eq!(
            ws_exact.capacity_bytes(),
            cap_exact,
            "update_triangular_qr_panel_in_place({m_big}x{n_mid}) grew pre-sized workspace"
        );
        assert_mat_bits_eq(
            r_fresh.as_ref(),
            r_exact.as_ref(),
            &format!("panel update {m_big}x{n_mid}"),
        );

        let r_clean = Mat::from_fn(
            n_mid,
            n_mid,
            |i, j| if i <= j { r_base[(i, j)] } else { 0.0 },
        );
        let g_r = gemm(r_clean.as_ref().transpose(), r_clean.as_ref(), Par::Seq).unwrap();
        let g_p = gemm(panel_big.as_ref().transpose(), panel_big.as_ref(), Par::Seq).unwrap();
        let g_got = gemm(r_exact.as_ref().transpose(), r_exact.as_ref(), Par::Seq).unwrap();
        let g_want = Mat::from_fn(n_mid, n_mid, |i, j| g_r[(i, j)] + g_p[(i, j)]);
        let g_diff = Mat::from_fn(n_mid, n_mid, |i, j| g_got[(i, j)] - g_want[(i, j)]);
        assert!(
            frobenius_norm(g_diff.as_ref()).unwrap()
                <= 1e-12 * frobenius_norm(g_want.as_ref()).unwrap()
        );
    }

    // Extreme-scale `[1e-260, 1.0, 1e260]` merge & panel update.
    let scales = [1e-260, 1.0, 1e260];
    let rt_ext = Mat::from_fn(3, 3, |i, j| {
        if i <= j {
            ((i + 1) * (j + 1)) as f64 * scales[j]
        } else {
            f64::NAN
        }
    });
    let rb_ext = Mat::from_fn(3, 3, |i, j| {
        if i == j {
            2.0 * scales[j]
        } else if i < j {
            -0.5 * scales[j]
        } else {
            f64::NAN
        }
    });
    let rm_ext = merge_triangular_qr(rt_ext.as_ref(), rb_ext.as_ref()).unwrap();
    for (j, &s) in scales.iter().enumerate() {
        assert!(rm_ext[(j, j)].is_finite() && rm_ext[(j, j)].abs() > s);
    }

    // Fail-closed untouched destination on DimensionMismatch, NonFiniteInput, and NumericalInstability.
    let sentinel = [77.0_f64; 9];
    let mut dst_buf = sentinel;
    assert!(matches!(
        merge_triangular_qr_into(
            MatRef::from_col_major_slice(&[1.0; 4], 2, 2).unwrap(),
            MatRef::from_col_major_slice(&[1.0; 9], 3, 3).unwrap(),
            MatMut::from_col_major_slice_mut(&mut dst_buf, 3, 3).unwrap(),
            &mut ws,
        ),
        Err(Error::DimensionMismatch { .. })
    ));
    assert_eq!(dst_buf, sentinel);

    let mut bad_upper = Mat::identity(3, 3);
    bad_upper[(0, 2)] = f64::NAN;
    assert_eq!(
        merge_triangular_qr_into(
            bad_upper.as_ref(),
            Mat::identity(3, 3).as_ref(),
            MatMut::from_col_major_slice_mut(&mut dst_buf, 3, 3).unwrap(),
            &mut ws,
        )
        .unwrap_err(),
        Error::NonFiniteInput {
            name: "r_top".to_owned(),
            index: 6,
        }
    );
    assert_eq!(dst_buf, sentinel);

    let over_tri = Mat::from_fn(2, 2, |i, j| if i == j { f64::MAX } else { 0.0 });
    let mut dst2 = [42.0_f64; 4];
    assert!(matches!(
        merge_triangular_qr_into(
            over_tri.as_ref(),
            over_tri.as_ref(),
            MatMut::from_col_major_slice_mut(&mut dst2, 2, 2).unwrap(),
            &mut ws,
        ),
        Err(Error::NumericalInstability { .. })
    ));
    assert_eq!(dst2, [42.0; 4]);

    let mut r_orig = Mat::from_row_major_slice(&[f64::MAX, 0.0, 0.0, 1.0], 2, 2).unwrap();
    let r_orig_copy = r_orig.clone();
    let over_panel = Mat::from_row_major_slice(&[f64::MAX, 0.0], 1, 2).unwrap();
    assert!(matches!(
        update_triangular_qr_panel_in_place(r_orig.as_mut(), over_panel.as_ref(), &mut ws_p),
        Err(Error::NumericalInstability { .. })
    ));
    assert_eq!(r_orig, r_orig_copy);
}

#[test]
fn colpiv_qr_compact_wy_actions_verify_ap_eq_qr_across_all_regimes() {
    // Regimes:
    // 1. Short single-panel direct (24 x 8)
    // 2. Multi-block tall full-rank (110 x 56, > QR_NB = 48)
    // 3. Forced pivoted full-rank (70 x 18, tol_rel = 0.095)
    // 4. Rank-deficient multi-block (96 x 54, rank 50)
    // 5. Wide underdetermined (18 x 34)
    // 6. All-zero matrix (15 x 6)
    // 7. Extreme-scale equilibrated (44 x 10, 600-decade column scales `1e-300..1e300`)
    let cases: &[(usize, usize, &str)] = &[
        (24, 8, "short_direct"),
        (110, 56, "multiblock_full"),
        (70, 18, "forced_pivoted"),
        (96, 54, "rank_def_multiblock"),
        (18, 34, "wide"),
        (15, 6, "zero"),
        (44, 10, "equil_extreme"),
    ];

    let mut reuse_buf = ColPivQrBuffer::new();
    let mut ws = Workspace::new();

    for &(m, p, mode) in cases {
        let k = m.min(p);
        let a = match mode {
            "zero" => Mat::zeros(m, p),
            "rank_def_multiblock" => Mat::from_fn(m, p, |i, j| match j {
                0 | 19 => 0.0,
                52 => (((i * 17 + 3) % 41) as f64 - 20.0) * 0.25,
                53 => -2.0 * ((((i * 17 + 3) % 41) as f64 - 20.0) * 0.25),
                _ => {
                    let v = (((i * 31 + j * 19 + i * j * 5) % 127) as f64 - 63.0) / 32.0;
                    if i == j { v + 4.0 } else { v }
                }
            }),
            "equil_extreme" => Mat::from_fn(m, p, |i, j| {
                let exp = -300.0 + 600.0 * (j as f64) / ((p - 1) as f64);
                let scale = 10.0_f64.powf(exp);
                let v = (((i * 23 + j * 41 + 7) % 89) as f64 - 44.0) / 32.0;
                (if i == j { v + 3.0 } else { v }) * scale
            }),
            _ => Mat::from_fn(m, p, |i, j| {
                let v = (((i * 37 + j * 29 + i * j * 3 + 11) % 151) as f64 - 75.0) / 32.0;
                if i == j { v + 4.5 } else { v }
            }),
        };

        let qr = match mode {
            "forced_pivoted" => ColPivQr::factor_with_tol(a.as_ref(), 0.095).unwrap(),
            "equil_extreme" => ColPivQr::factor_equilibrated(a.as_ref()).unwrap(),
            _ => ColPivQr::factor_into(a.as_ref(), None, Par::Seq, &mut reuse_buf, &mut ws)
                .unwrap()
                .clone(),
        };

        let q_full = qr.q_cols(0..m).unwrap();
        assert_eq!(q_full.shape(), (m, m));
        assert_orthonormal(q_full.as_ref(), 1e-12, mode);

        let q_thin = qr.q_cols(0..k).unwrap();
        let mut q_thin_into = Mat::zeros_row_major(m, k);
        qr.q_cols_into(0..k, q_thin_into.as_mut(), &mut ws).unwrap();
        let q_diff = Mat::from_fn(m, k, |i, j| q_thin[(i, j)] - q_thin_into[(i, j)]);
        assert!(frobenius_norm(q_diff.as_ref()).unwrap() <= 1e-14);

        // Verify A * P == Q_thin * R (or (A * D^-1) * P == Q_thin * \tilde{R} when equilibrated).
        let qr_prod = gemm(q_thin.as_ref(), qr.r_factor(), Par::Seq).unwrap();
        let perm = qr.pivot_order();
        let exps = qr.col_scale_exponents();
        for j in 0..p {
            let orig_col = perm[j];
            let inv_scale = if qr.is_equilibrated() {
                linearspan_core::norm::scale_by_pow2_exp(1.0, -exps[orig_col])
            } else {
                1.0
            };
            let mut col_err_sq = 0.0_f64;
            let mut col_ref_sq = 0.0_f64;
            for i in 0..m {
                let want = a[(i, orig_col)] * inv_scale;
                let d = qr_prod[(i, j)] - want;
                col_err_sq = d.mul_add(d, col_err_sq);
                col_ref_sq = want.mul_add(want, col_ref_sq);
            }
            assert!(
                col_err_sq.sqrt() <= 1e-12 * col_ref_sq.sqrt().max(1.0),
                "{mode} col {j} AP=QR err {:e}",
                col_err_sq.sqrt()
            );
        }

        // Verify apply_q_left[_into] and apply_q_transpose_left[_into] match Q * B and Q^T * B.
        let b = Mat::from_fn(m, 4, |i, j| {
            (((i * 13 + j * 29 + 5) % 71) as f64 - 35.0) * 0.25
        });
        let qb_ref = gemm(q_full.as_ref(), b.as_ref(), Par::Seq).unwrap();
        let qtb_ref = gemm(q_full.as_ref().transpose(), b.as_ref(), Par::Seq).unwrap();

        let qb = qr.apply_q_left(b.as_ref()).unwrap();
        let mut qb_into = Mat::zeros_row_major(m, 4);
        qr.apply_q_left_into(b.as_ref(), qb_into.as_mut(), &mut ws)
            .unwrap();

        let qtb = qr.apply_q_transpose_left(b.as_ref()).unwrap();
        let mut qtb_into = Mat::zeros(m, 4);
        qr.apply_q_transpose_left_into(b.as_ref(), qtb_into.as_mut(), &mut ws)
            .unwrap();

        let b_norm = frobenius_norm(b.as_ref()).unwrap();
        for (got, want) in [
            (&qb, &qb_ref),
            (&qb_into, &qb_ref),
            (&qtb, &qtb_ref),
            (&qtb_into, &qtb_ref),
        ] {
            let d = Mat::from_fn(m, 4, |i, j| got[(i, j)] - want[(i, j)]);
            assert!(frobenius_norm(d.as_ref()).unwrap() <= 1e-12 * b_norm);
        }
    }

    // Extreme-scale RHS (`2^1020` mixed with `f64::from_bits(1)`) and fail-closed untouched `out`.
    let a81 = Mat::from_fn(81, 3, |i, j| {
        if j == 0 {
            1.0
        } else {
            ((i * (j + 1)) % 11) as f64 - 5.0
        }
    });
    let qr81 = ColPivQr::factor(a81.as_ref()).unwrap();
    let p1020 = 2.0_f64.powi(1020);
    let sub1 = f64::from_bits(1);
    let rhs_ext = Mat::from_fn(81, 2, |i, j| {
        if j == 0 {
            (i + 1) as f64
        } else if i < 9 {
            p1020
        } else if i == 80 {
            sub1
        } else {
            0.0
        }
    });
    let mut ws81 = Workspace::with_capacity_bytes(qr81.q_cols_workspace_bytes(2).unwrap()).unwrap();
    let cap81 = ws81.capacity_bytes();
    let mut tmp81 = Mat::zeros(81, 2);
    let mut rt81 = Mat::zeros(81, 2);
    qr81.apply_q_left_into(rhs_ext.as_ref(), tmp81.as_mut(), &mut ws81)
        .unwrap();
    qr81.apply_q_transpose_left_into(tmp81.as_ref(), rt81.as_mut(), &mut ws81)
        .unwrap();
    assert_eq!(ws81.capacity_bytes(), cap81);
    for i in 0..9 {
        assert!((rt81[(i, 1)] - p1020).abs() <= 1e-13 * p1020);
    }

    // Overflowing column 1 leaves `out` completely untouched!
    let rhs_over = Mat::from_fn(81, 2, |i, j| if j == 0 { (i + 1) as f64 } else { f64::MAX });
    let sentinel = Mat::from_fn(81, 2, |i, j| (1000 + i * 2 + j) as f64);
    let mut out_guard = sentinel.clone();
    assert!(matches!(
        qr81.apply_q_left_into(rhs_over.as_ref(), out_guard.as_mut(), &mut ws81),
        Err(Error::NumericalInstability { .. })
    ));
    assert_eq!(out_guard, sentinel);
    assert!(matches!(
        qr81.apply_q_transpose_left_into(rhs_over.as_ref(), out_guard.as_mut(), &mut ws81),
        Err(Error::NumericalInstability { .. })
    ));
    assert_eq!(out_guard, sentinel);
}
