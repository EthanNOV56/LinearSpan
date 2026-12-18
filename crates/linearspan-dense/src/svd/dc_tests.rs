use linearspan_blas::gemm;
use linearspan_core::{Error, Mat, MatMut, MatRef, Par, Workspace, frobenius_norm};

use super::bidiag_svd_dc;
use crate::ThinSvd;
use crate::svd::bidiag_svd_qr;

fn verify_dc_bidiag_against_qr(d_orig: &[f64], e_orig: &[f64], tol: f64) {
    let k = d_orig.len();
    let mut d_dc = d_orig.to_vec();
    let mut e_dc = e_orig.to_vec();
    let mut u_dc = Mat::from_fn(k, k, |i, j| if i == j { 1.0 } else { 0.0 });
    let mut vt_dc = Mat::from_fn(k, k, |i, j| if i == j { 1.0 } else { 0.0 });
    let mut ws = Workspace::new();
    bidiag_svd_dc(
        &mut d_dc,
        &mut e_dc,
        u_dc.as_mut(),
        vt_dc.as_mut(),
        Par::Seq,
        &mut ws,
        &mut Default::default(),
        0,
    )
    .unwrap();

    let mut d_qr = d_orig.to_vec();
    let mut e_qr = e_orig.to_vec();
    let mut u_qr = Mat::from_fn(k, k, |i, j| if i == j { 1.0 } else { 0.0 });
    let mut vt_qr = Mat::from_fn(k, k, |i, j| if i == j { 1.0 } else { 0.0 });
    bidiag_svd_qr(&mut d_qr, &mut e_qr, u_qr.as_mut(), vt_qr.as_mut(), 0).unwrap();

    for idx in 0..k {
        assert!(d_dc[idx] >= 0.0 && d_dc[idx].is_finite());
        if idx + 1 < k {
            assert!(
                d_dc[idx] >= d_dc[idx + 1],
                "k={k}: non-descending sv at {idx}: {} < {}",
                d_dc[idx],
                d_dc[idx + 1]
            );
        }
    }

    let utu = gemm(u_dc.as_ref().transpose(), u_dc.as_ref(), Par::Seq).unwrap();
    let vtv = gemm(vt_dc.as_ref(), vt_dc.as_ref().transpose(), Par::Seq).unwrap();
    let u_err = frobenius_norm(
        Mat::from_fn(k, k, |i, j| utu[(i, j)] - if i == j { 1.0 } else { 0.0 }).as_ref(),
    )
    .unwrap();
    let v_err = frobenius_norm(
        Mat::from_fn(k, k, |i, j| vtv[(i, j)] - if i == j { 1.0 } else { 0.0 }).as_ref(),
    )
    .unwrap();
    assert!(
        u_err <= tol,
        "k={k}: ||U^T U - I||_F = {u_err:.3e} > {tol:.3e}"
    );
    assert!(
        v_err <= tol,
        "k={k}: ||V^T V - I||_F = {v_err:.3e} > {tol:.3e}"
    );

    let b_mat = Mat::from_fn(k, k, |i, j| {
        if i == j {
            d_orig[i]
        } else if i + 1 == j {
            e_orig[i]
        } else {
            0.0
        }
    });
    let b_norm = frobenius_norm(b_mat.as_ref()).unwrap();
    if b_norm > 0.0 {
        let u_sig = Mat::from_fn(k, k, |i, j| u_dc[(i, j)] * d_dc[j]);
        let recon = gemm(u_sig.as_ref(), vt_dc.as_ref(), Par::Seq).unwrap();
        let rel_err =
            frobenius_norm(Mat::from_fn(k, k, |i, j| b_mat[(i, j)] - recon[(i, j)]).as_ref())
                .unwrap()
                / b_norm;
        assert!(
            rel_err <= tol,
            "k={k}: ||B - U S V^T||_F / ||B||_F = {rel_err:.3e} > {tol:.3e}"
        );

        let spec_tol = 1e-12 * b_norm;
        for idx in 0..k {
            let diff = (d_dc[idx] - d_qr[idx]).abs();
            assert!(
                diff <= spec_tol,
                "k={k}, idx={idx}: dc={} vs qr={} (diff={diff:.3e})",
                d_dc[idx],
                d_qr[idx]
            );
        }
    }
}

fn verify_full_thin_svd_vs_qr(a: MatRef<'_, f64>, tol: f64) {
    let m = a.nrows();
    let n = a.ncols();
    let k = m.min(n);
    let svd = ThinSvd::factor_thin_with_par(a, Par::Seq).unwrap();

    let s = svd.singular_values();
    for idx in 0..k {
        assert!(s[idx] >= 0.0 && s[idx].is_finite());
        if idx + 1 < k {
            assert!(s[idx] >= s[idx + 1]);
        }
    }

    let u = svd.u();
    let v = svd.v();
    let utu = gemm(u.transpose(), u, Par::Seq).unwrap();
    let vtv = gemm(v.transpose(), v, Par::Seq).unwrap();
    let u_err = frobenius_norm(
        Mat::from_fn(k, k, |i, j| utu[(i, j)] - if i == j { 1.0 } else { 0.0 }).as_ref(),
    )
    .unwrap();
    let v_err = frobenius_norm(
        Mat::from_fn(k, k, |i, j| vtv[(i, j)] - if i == j { 1.0 } else { 0.0 }).as_ref(),
    )
    .unwrap();
    assert!(u_err <= tol, "{m}x{n}: ||U^T U - I||_F = {u_err:.3e}");
    assert!(v_err <= tol, "{m}x{n}: ||V^T V - I||_F = {v_err:.3e}");

    let a_norm = frobenius_norm(a).unwrap();
    if a_norm > 0.0 {
        let us = Mat::from_fn(m, k, |i, j| u[(i, j)] * s[j]);
        let recon = gemm(us.as_ref(), v.transpose(), Par::Seq).unwrap();
        let rel_err = frobenius_norm(Mat::from_fn(m, n, |i, j| a[(i, j)] - recon[(i, j)]).as_ref())
            .unwrap()
            / a_norm;
        assert!(
            rel_err <= tol,
            "{m}x{n}: ||A - U S V^T||_F / ||A||_F = {rel_err:.3e}"
        );

        // Differential oracle against Wave-1 bidiagonalization + `bidiag_svd_qr` (when `m == n`).
        if m == n {
            let mut work = a.to_owned_mat();
            let mut d_qr = vec![0.0; n];
            let mut e_qr = vec![0.0; n - 1];
            let mut tu = vec![0.0; n];
            let mut tv = vec![0.0; n - 2];
            let mut ws = Workspace::new();
            crate::svd::bidiag::bidiag_reduce_in_place(
                work.as_mut(),
                &mut d_qr,
                &mut e_qr,
                &mut tu,
                &mut tv,
                Par::Seq,
                &mut ws,
                &mut Default::default(),
            )
            .unwrap();
            let empty_u = MatMut::from_col_major_slice_mut(&mut [], 0, 0).unwrap();
            let empty_vt = MatMut::from_col_major_slice_mut(&mut [], 0, 0).unwrap();
            bidiag_svd_qr(&mut d_qr, &mut e_qr, empty_u, empty_vt, 0).unwrap();

            let spec_tol = 1e-12 * a_norm;
            for idx in 0..k {
                let diff = (s[idx] - d_qr[idx]).abs();
                assert!(
                    diff <= spec_tol,
                    "n={n}, idx={idx}: ThinSvd dc={} vs qr={} (diff={diff:.3e})",
                    s[idx],
                    d_qr[idx]
                );
            }
        }
    }
}

#[test]
fn bidiag_svd_dc_matches_qr_across_n128_n160_n224_and_rectangular_shapes() {
    for &n in &[128_usize, 160, 224] {
        let a = Mat::from_fn(n, n, |i, j| {
            ((i as f64 + 1.0) * 0.31 + (j as f64 + 1.0) * 0.57).sin()
                + 0.4 * (((i * 7 + j * 11 + 3) % 43) as f64 - 21.0) * 0.05
                + if i == j { 0.75 } else { 0.0 }
        });
        verify_full_thin_svd_vs_qr(a.as_ref(), 1e-13);

        // Clement-style bidiagonal matrix at `n`.
        let d_bd: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.13).cos()).collect();
        let e_bd: Vec<f64> = (0..(n - 1))
            .map(|i| (((i + 1) * (n - 1 - i)) as f64).sqrt() * 0.02)
            .collect();
        verify_dc_bidiag_against_qr(&d_bd, &e_bd, 1e-13);
    }

    // Moderate rectangular (`170 x 132` and `132 x 170`, ratio < 1.6 -> direct bidiag + D&C)
    // and tall/wide (`260 x 134` and `134 x 260`, ratio >= 1.6 -> QR pre-reduction + D&C!).
    for &(m, n) in &[(170_usize, 132_usize), (260, 134)] {
        let tall = Mat::from_fn(m, n, |i, j| {
            ((i as f64 + 0.5) * 0.19 - (j as f64) * 0.43).sin()
                + 0.35 * ((i * (j + 1) + 5) as f64 * 0.09).cos()
        });
        let wide = tall.as_ref().transpose().to_owned_mat();
        let svd_t = ThinSvd::factor_thin_with_par(tall.as_ref(), Par::Seq).unwrap();
        let svd_w = ThinSvd::factor_thin_with_par(wide.as_ref(), Par::Seq).unwrap();
        verify_full_thin_svd_vs_qr(tall.as_ref(), 1e-13);
        verify_full_thin_svd_vs_qr(wide.as_ref(), 1e-13);
        let norm = frobenius_norm(tall.as_ref()).unwrap();
        for idx in 0..n {
            assert!(
                (svd_t.singular_values()[idx] - svd_w.singular_values()[idx]).abs() <= 1e-12 * norm
            );
        }
    }
}

#[test]
fn bidiag_svd_dc_preserves_orthogonality_on_wilkinson_repeated_and_clustered_spectra() {
    // 1. Wilkinson-like nearly-degenerate bidiagonal matrix at `n = 129, 161`.
    for &n in &[129_usize, 161] {
        let mid = (n / 2) as f64;
        let d_w: Vec<f64> = (0..n).map(|i| (mid - i as f64).abs() + 0.5).collect();
        let e_w = vec![1.0_f64; n - 1];
        verify_dc_bidiag_against_qr(&d_w, &e_w, 1e-13);
    }

    // 2. 10x repeated singular values (including exact 0.0) rotated by distinct left and right
    //    dense Householder transforms (`140 x 140`).
    let n_rep = 140_usize;
    let levels = [
        25.0_f64, 18.0, 12.5, 9.0, 6.0, 4.0, 2.5, 1.5, 1.0, 0.5, 0.25, 0.1, 0.01, 0.0,
    ];
    let mut s_rep = Vec::with_capacity(n_rep);
    for &lv in &levels {
        for _ in 0..10 {
            s_rep.push(lv);
        }
    }
    let u_v: Vec<f64> = (0..n_rep).map(|i| ((i + 1) as f64 * 0.37).sin()).collect();
    let v_v: Vec<f64> = (0..n_rep).map(|i| ((i + 2) as f64 * 0.61).cos()).collect();
    let un2: f64 = u_v.iter().map(|x| x * x).sum();
    let vn2: f64 = v_v.iter().map(|x| x * x).sum();
    let qu = Mat::from_fn(n_rep, n_rep, |i, j| {
        (if i == j { 1.0 } else { 0.0 }) - 2.0 * u_v[i] * u_v[j] / un2
    });
    let qv = Mat::from_fn(n_rep, n_rep, |i, j| {
        (if i == j { 1.0 } else { 0.0 }) - 2.0 * v_v[i] * v_v[j] / vn2
    });
    let qu_s = Mat::from_fn(n_rep, n_rep, |i, j| qu[(i, j)] * s_rep[j]);
    let a_rep = gemm(qu_s.as_ref(), qv.as_ref().transpose(), Par::Seq).unwrap();
    verify_full_thin_svd_vs_qr(a_rep.as_ref(), 1e-13);

    // 3. Tight `1e-12` and `1e-14` singular-value clusters (`136 x 136`).
    let n_cl = 136_usize;
    let mut s_cl = Vec::with_capacity(n_cl);
    for g in 0..17 {
        let base = 20.0 - (g as f64) * 1.1;
        for off in 0..4 {
            s_cl.push(base - (off as f64) * 1.0e-12);
        }
        for off in 0..4 {
            s_cl.push(base - 0.4 - (off as f64) * 1.0e-14);
        }
    }
    let uc: Vec<f64> = (0..n_cl).map(|i| ((i + 1) as f64 * 0.49).cos()).collect();
    let vc: Vec<f64> = (0..n_cl).map(|i| ((i + 4) as f64 * 0.73).sin()).collect();
    let ucn: f64 = uc.iter().map(|x| x * x).sum();
    let vcn: f64 = vc.iter().map(|x| x * x).sum();
    let qu_c = Mat::from_fn(n_cl, n_cl, |i, j| {
        (if i == j { 1.0 } else { 0.0 }) - 2.0 * uc[i] * uc[j] / ucn
    });
    let qv_c = Mat::from_fn(n_cl, n_cl, |i, j| {
        (if i == j { 1.0 } else { 0.0 }) - 2.0 * vc[i] * vc[j] / vcn
    });
    let qu_cs = Mat::from_fn(n_cl, n_cl, |i, j| qu_c[(i, j)] * s_cl[j]);
    let a_cl = gemm(qu_cs.as_ref(), qv_c.as_ref().transpose(), Par::Seq).unwrap();
    verify_full_thin_svd_vs_qr(a_cl.as_ref(), 1e-13);
}

#[test]
fn bidiag_svd_dc_covers_deflation_stress_extreme_scales_determinism_and_validation() {
    let n = 136_usize;

    // 1. Zero off-diagonals (`e = 0`) with negative, zero, and positive diagonals.
    let d_diag: Vec<f64> = (0..n)
        .map(|i| (((i * 17 + 5) % 23) as f64 - 11.0) * 0.9)
        .collect();
    verify_dc_bidiag_against_qr(&d_diag, &vec![0.0_f64; n - 1], 1e-14);

    // 2. All-zero diagonals (`d = 0, e = 1` -> stresses `alpha = 0`, `z_0 = 0` exact zero-mode
    //    nullvector `u_0`, and tiny-`d_i` deflation across every merge level!).
    verify_dc_bidiag_against_qr(&vec![0.0_f64; n], &vec![1.0_f64; n - 1], 1e-13);

    // 3. Zero middle row (`d[n/2] = 0`, `e[n/2] = 0`) inside otherwise dense bidiagonal.
    let mut d_mid0 = vec![2.0_f64; n];
    let mut e_mid0 = vec![1.0_f64; n - 1];
    d_mid0[n / 2] = 0.0;
    e_mid0[n / 2] = 0.0;
    verify_dc_bidiag_against_qr(&d_mid0, &e_mid0, 1e-13);

    // 4. Identity, zero matrix, and rank-deficient (`140 x 132` of rank 24).
    let id = Mat::from_fn(n, n, |i, j| if i == j { 1.0 } else { 0.0 });
    let svd_id = ThinSvd::factor_thin(id.as_ref()).unwrap();
    assert!(
        svd_id
            .singular_values()
            .iter()
            .all(|&v| (v - 1.0).abs() <= 1e-14)
    );
    verify_full_thin_svd_vs_qr(id.as_ref(), 1e-14);

    let z_mat = Mat::<f64>::zeros(n, n);
    let svd_z = ThinSvd::factor_thin(z_mat.as_ref()).unwrap();
    assert_eq!(svd_z.singular_values(), &vec![0.0; n]);
    verify_full_thin_svd_vs_qr(z_mat.as_ref(), 1e-14);

    let lhs_rk = Mat::from_fn(140, 24, |i, j| {
        let base = if i == j { 3.0 } else { 0.0 };
        base + (((i + 1) * (j + 2) + (i % 7) * (j % 5)) as f64 * 0.37).sin()
    });
    let rhs_rk = Mat::from_fn(24, 132, |i, j| {
        let base = if i == j { 3.0 } else { 0.0 };
        base + (((i + 2) * (j + 1) + (i % 5) * (j % 11)) as f64 * 0.29).cos()
    });
    let a_rk24 = gemm(lhs_rk.as_ref(), rhs_rk.as_ref(), Par::Seq).unwrap();
    let svd_rk24 = ThinSvd::factor_thin(a_rk24.as_ref()).unwrap();
    assert_eq!(svd_rk24.rank(Some(1e-10)).unwrap(), 24);
    verify_full_thin_svd_vs_qr(a_rk24.as_ref(), 1e-13);

    // 5. Extreme scales (`1e-300`, `1e300`, `1e308` bounded bidiagonal, subnormal `f64::from_bits(1)`,
    //    and 600-decade multi-scale block-diagonal) at `n = 132`.
    let n_sc = 132_usize;
    let base_b = Mat::from_fn(n_sc, n_sc, |i, j| {
        if i == j {
            0.45 * (1.0 + (i % 5) as f64 * 0.04)
        } else if i + 1 == j {
            0.2
        } else {
            0.0
        }
    });
    let svd_base = ThinSvd::factor_thin_with_par(base_b.as_ref(), Par::Seq).unwrap();
    for &scale in &[1e-300_f64, 1e300, 1e308] {
        let scaled = Mat::from_fn(n_sc, n_sc, |i, j| base_b[(i, j)] * scale);
        let svd_s = ThinSvd::factor_thin_with_par(scaled.as_ref(), Par::Seq).unwrap();
        let u = svd_s.u();
        let v = svd_s.v();
        let utu = gemm(u.transpose(), u, Par::Seq).unwrap();
        let vtv = gemm(v.transpose(), v, Par::Seq).unwrap();
        let u_err = frobenius_norm(
            Mat::from_fn(n_sc, n_sc, |i, j| {
                utu[(i, j)] - if i == j { 1.0 } else { 0.0 }
            })
            .as_ref(),
        )
        .unwrap();
        let v_err = frobenius_norm(
            Mat::from_fn(n_sc, n_sc, |i, j| {
                vtv[(i, j)] - if i == j { 1.0 } else { 0.0 }
            })
            .as_ref(),
        )
        .unwrap();
        assert!(u_err <= 1e-13 && v_err <= 1e-13);
        for idx in 0..n_sc {
            let exp_sv = svd_base.singular_values()[idx] * scale;
            let rel = (svd_s.singular_values()[idx] - exp_sv).abs() / exp_sv;
            assert!(rel <= 1e-12, "scale={scale:e}, idx={idx}: rel={rel:.3e}");
        }
    }

    // Subnormal `f64::from_bits(1)` (`2^-1074`) 128x128 anti-diagonal permutation matrix.
    let min_sub = f64::from_bits(1);
    let a_sub = Mat::from_fn(128, 128, |i, j| if i + j == 127 { min_sub } else { 0.0 });
    let svd_sub = ThinSvd::factor_thin_with_par(a_sub.as_ref(), Par::Seq).unwrap();
    assert!(svd_sub.singular_values().iter().all(|&sv| sv == min_sub));

    // 600-decade multi-scale block-diagonal (`66` modes at `1e300` + `66` modes at `1e-300`).
    let a_multi = Mat::from_fn(132, 132, |i, j| {
        if i < 66 && j < 66 {
            base_b[(i, j)] * 1e300
        } else if i >= 66 && j >= 66 {
            base_b[(i, j)] * 1e-300
        } else {
            0.0
        }
    });
    let svd_multi = ThinSvd::factor_thin_with_par(a_multi.as_ref(), Par::Seq).unwrap();
    assert_eq!(svd_multi.rank(Some(0.0)).unwrap(), 132);
    assert!(svd_multi.singular_values()[0] > 1e299);
    assert!(svd_multi.singular_values()[131] > 1e-301 && svd_multi.singular_values()[131] < 1e-299);

    // True singular-value overflow at `128 x 128` fails closed with `Error::NumericalInstability`.
    let over = Mat::from_fn(128, 128, |_, _| 1.0e308);
    assert!(matches!(
        ThinSvd::factor_thin(over.as_ref()),
        Err(Error::NumericalInstability { .. })
    ));

    // Graded unreduced bidiagonal (`n = 130`, `d_i = 10^{-i}`, `e_i = 0.25 * 10^{-i}`):
    // verifies checking `|z_i| <= tol` before `d_i <= tol` + keeping exact unscaled `d_orig`
    // preserves even the `1e-129` singular value inside a single unreduced D&C tree!
    let d_grad: Vec<f64> = (0..130_i32).map(|i| 10.0_f64.powi(-i)).collect();
    let e_grad: Vec<f64> = (0..129_i32).map(|i| 0.25 * 10.0_f64.powi(-i)).collect();
    verify_dc_bidiag_against_qr(&d_grad, &e_grad, 1e-13);
    let mut d_g_dc = d_grad;
    let mut e_g_dc = e_grad;
    let mut ws_g = Workspace::new();
    bidiag_svd_dc(
        &mut d_g_dc,
        &mut e_g_dc,
        MatMut::from_col_major_slice_mut(&mut [], 0, 0).unwrap(),
        MatMut::from_col_major_slice_mut(&mut [], 0, 0).unwrap(),
        Par::Seq,
        &mut ws_g,
        &mut Default::default(),
        0,
    )
    .unwrap();
    assert!(
        d_g_dc[129] > 1e-130 && d_g_dc[129] < 1e-128,
        "smallest graded singular value lost: {:e}",
        d_g_dc[129]
    );

    // 6. Strict 0-ULP (`to_bits()`) determinism across `Par::Seq`, `Par::Auto`, and `Par::Threads(4)`
    //    at `160 x 160` and tall `280 x 160`.
    for &(m_d, n_d) in &[(160_usize, 160_usize), (280, 160)] {
        let a_det = Mat::from_fn(m_d, n_d, |i, j| {
            ((i as f64 + 1.0) * 0.27 + (j as f64 + 1.0) * 0.41).sin()
                + 0.3 * (((i + 1) * (j + 2)) as f64 * 0.05).cos()
        });
        let s_seq = ThinSvd::factor_thin_with_par(a_det.as_ref(), Par::Seq).unwrap();
        let s_auto = ThinSvd::factor_thin_with_par(a_det.as_ref(), Par::Auto).unwrap();
        let s_t4 = ThinSvd::factor_thin_with_par(a_det.as_ref(), Par::Threads(4)).unwrap();

        for c in 0..n_d {
            assert_eq!(
                s_seq.singular_values()[c].to_bits(),
                s_auto.singular_values()[c].to_bits()
            );
            assert_eq!(
                s_seq.singular_values()[c].to_bits(),
                s_t4.singular_values()[c].to_bits()
            );
            for r in 0..m_d {
                assert_eq!(s_seq.u()[(r, c)].to_bits(), s_auto.u()[(r, c)].to_bits());
                assert_eq!(s_seq.u()[(r, c)].to_bits(), s_t4.u()[(r, c)].to_bits());
            }
            for r in 0..n_d {
                assert_eq!(s_seq.v()[(r, c)].to_bits(), s_auto.v()[(r, c)].to_bits());
                assert_eq!(s_seq.v()[(r, c)].to_bits(), s_t4.v()[(r, c)].to_bits());
            }
        }
    }

    // 7. Validation & singular-values-only `0 x 0` view coverage on `bidiag_svd_dc`.
    let mut ws = Workspace::new();
    assert!(
        bidiag_svd_dc(
            &mut [],
            &mut [],
            MatMut::from_col_major_slice_mut(&mut [], 0, 0).unwrap(),
            MatMut::from_col_major_slice_mut(&mut [], 0, 0).unwrap(),
            Par::Seq,
            &mut ws,
            &mut Default::default(),
            0
        )
        .is_ok()
    );

    let mut d_only: Vec<f64> = (0..70).map(|i| 1.0 + (i as f64) * 0.2).collect();
    let mut e_only = vec![0.35_f64; 69];
    let mut d_only_qr = d_only.clone();
    let mut e_only_qr = e_only.clone();
    bidiag_svd_dc(
        &mut d_only,
        &mut e_only,
        MatMut::from_col_major_slice_mut(&mut [], 0, 0).unwrap(),
        MatMut::from_col_major_slice_mut(&mut [], 0, 0).unwrap(),
        Par::Seq,
        &mut ws,
        &mut Default::default(),
        0,
    )
    .unwrap();
    bidiag_svd_qr(
        &mut d_only_qr,
        &mut e_only_qr,
        MatMut::from_col_major_slice_mut(&mut [], 0, 0).unwrap(),
        MatMut::from_col_major_slice_mut(&mut [], 0, 0).unwrap(),
        0,
    )
    .unwrap();
    for idx in 0..70 {
        assert!((d_only[idx] - d_only_qr[idx]).abs() <= 1e-12);
    }

    let mut d_bad = [1.0, 2.0];
    let mut e_bad = [1.0, 2.0];
    assert!(matches!(
        bidiag_svd_dc(
            &mut d_bad,
            &mut e_bad,
            MatMut::from_col_major_slice_mut(&mut [], 0, 0).unwrap(),
            MatMut::from_col_major_slice_mut(&mut [], 0, 0).unwrap(),
            Par::Seq,
            &mut ws,
            &mut Default::default(),
            0
        ),
        Err(Error::DimensionMismatch { .. })
    ));
    let mut d_nan = [1.0, f64::INFINITY];
    let mut e_ok = [0.5];
    assert!(matches!(
        bidiag_svd_dc(
            &mut d_nan,
            &mut e_ok,
            MatMut::from_col_major_slice_mut(&mut [], 0, 0).unwrap(),
            MatMut::from_col_major_slice_mut(&mut [], 0, 0).unwrap(),
            Par::Seq,
            &mut ws,
            &mut Default::default(),
            0
        ),
        Err(Error::NonFiniteInput { .. })
    ));
}
