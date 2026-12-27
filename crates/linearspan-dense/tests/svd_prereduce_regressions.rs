//! Regression tests for `ThinSvd` tall-skinny and wide QR pre-reduction (`svd_qr_panel_nb`,
//! zero-block-skipping `apply_qr_prereduce_q`, TLS scratch reuse) across neighboring shapes,
//! RowMajor/strided views, extreme scales (`1e±300` & subnormals), and `0`-ULP `1T == 4T`
//! determinism (#38 item 4).
#![forbid(unsafe_code)]

use linearspan_blas::gemm;
use linearspan_core::{Mat, MatRef, Par, Workspace, frobenius_norm};
use linearspan_dense::{ThinSvd, ThinSvdBuffer};

#[allow(clippy::unwrap_used, reason = "Test verification helper.")]
fn verify_svd_accuracy(a: MatRef<'_, f64>, svd: &ThinSvd, label: &str) {
    let (m, n) = a.shape();
    let k = m.min(n);
    let mut us = Mat::<f64>::zeros(m, k);
    for j in 0..k {
        let sj = svd.singular_values()[j];
        for i in 0..m {
            us[(i, j)] = svd.u()[(i, j)] * sj;
        }
    }
    let recon = gemm(us.as_ref(), svd.v().transpose(), Par::Seq).unwrap();
    let diff = Mat::from_fn(m, n, |i, j| a[(i, j)] - recon[(i, j)]);
    let a_norm = frobenius_norm(a).unwrap();
    let rel_err = frobenius_norm(diff.as_ref()).unwrap() / a_norm;
    assert!(
        rel_err <= 1e-13,
        "{label}: ||U S V^T - A||_F / ||A||_F = {rel_err:.3e} > 1e-13"
    );

    let utu = gemm(svd.u().transpose(), svd.u(), Par::Seq).unwrap();
    let vtv = gemm(svd.v().transpose(), svd.v(), Par::Seq).unwrap();
    let mut u_err_sq = 0.0_f64;
    let mut v_err_sq = 0.0_f64;
    for j in 0..k {
        for i in 0..k {
            let du = utu[(i, j)] - f64::from(i == j);
            let dv = vtv[(i, j)] - f64::from(i == j);
            u_err_sq = du.mul_add(du, u_err_sq);
            v_err_sq = dv.mul_add(dv, v_err_sq);
        }
    }
    assert!(
        u_err_sq.sqrt() <= 1e-13,
        "{label}: ||U^T U - I||_F = {:.3e} > 1e-13",
        u_err_sq.sqrt()
    );
    assert!(
        v_err_sq.sqrt() <= 1e-13,
        "{label}: ||V^T V - I||_F = {:.3e} > 1e-13",
        v_err_sq.sqrt()
    );
}

fn assert_svd_bits_eq(lhs: &ThinSvd, rhs: &ThinSvd, label: &str) {
    assert_eq!(lhs.nrows(), rhs.nrows(), "{label}: nrows");
    assert_eq!(lhs.ncols(), rhs.ncols(), "{label}: ncols");
    for (idx, (a, b)) in lhs
        .singular_values()
        .iter()
        .zip(rhs.singular_values().iter())
        .enumerate()
    {
        assert_eq!(a.to_bits(), b.to_bits(), "{label}: s[{idx}] mismatch");
    }
    for (tag, x, y) in [("U", lhs.u(), rhs.u()), ("V", lhs.v(), rhs.v())] {
        assert_eq!(x.shape(), y.shape(), "{label}: {tag} shape");
        for j in 0..x.ncols() {
            for i in 0..x.nrows() {
                assert_eq!(
                    x[(i, j)].to_bits(),
                    y[(i, j)].to_bits(),
                    "{label}: {tag}[({i},{j})] bit mismatch"
                );
            }
        }
    }
}

fn make_rect_matrix(m: usize, n: usize, scale: f64) -> Mat<f64> {
    Mat::from_fn(m, n, |i, j| {
        let v = (((i * 89 + j * 31 + i * j * 13) % 509) as f64 - 254.0) / 512.0;
        let base = if i == j { v + 3.5 } else { v };
        base * scale
    })
}

#[test]
fn thin_svd_tall_and_wide_neighbor_shapes_accuracy_and_determinism() {
    let shapes = [
        (1499_usize, 63_usize),
        (1500, 64),
        (1501, 65),
        (300, 48),
        (300, 49),
        (600, 128),
        (600, 129),
    ];

    let mut buf = ThinSvdBuffer::new();
    let mut ws = Workspace::new();

    for &(m, n) in &shapes {
        // Tall orientation
        let a_tall = make_rect_matrix(m, n, 1.0);
        let seq = ThinSvd::factor_thin_with_par(a_tall.as_ref(), Par::Seq).unwrap();
        let par4 = ThinSvd::factor_thin_with_par(a_tall.as_ref(), Par::Threads(4)).unwrap();
        let into =
            ThinSvd::factor_thin_into(a_tall.as_ref(), Par::Threads(4), &mut buf, &mut ws).unwrap();
        verify_svd_accuracy(a_tall.as_ref(), &seq, &format!("tall {m}x{n}"));
        assert_svd_bits_eq(&seq, &par4, &format!("tall 1T==4T {m}x{n}"));
        assert_svd_bits_eq(&seq, into, &format!("tall owned==into {m}x{n}"));

        // Wide orientation (`n x m`, e.g. `64 x 1500`)
        let a_wide = a_tall.as_ref().transpose().to_owned_mat();
        let w_seq = ThinSvd::factor_thin_with_par(a_wide.as_ref(), Par::Seq).unwrap();
        let w_par4 = ThinSvd::factor_thin_with_par(a_wide.as_ref(), Par::Threads(4)).unwrap();
        verify_svd_accuracy(a_wide.as_ref(), &w_seq, &format!("wide {n}x{m}"));
        assert_svd_bits_eq(&w_seq, &w_par4, &format!("wide 1T==4T {n}x{m}"));
    }
}

#[test]
fn thin_svd_prereduce_row_major_strided_and_extreme_scales() {
    // RowMajor and padded strided view with NaN sentinels outside the active submatrix.
    let (m, n) = (300_usize, 64_usize);
    let a = make_rect_matrix(m, n, 1.0);
    let a_rm = a.to_row_major();
    let padded = Mat::from_fn(m + 2, n + 2, |i, j| {
        if i == 0 || i == m + 1 || j == 0 || j == n + 1 {
            f64::NAN
        } else {
            a[(i - 1, j - 1)]
        }
    });
    let strided = padded.as_ref().submatrix(1, 1, m, n).unwrap();

    let ref_svd = ThinSvd::factor_thin_with_par(a.as_ref(), Par::Seq).unwrap();
    let rm_svd = ThinSvd::factor_thin_with_par(a_rm.as_ref(), Par::Threads(4)).unwrap();
    let strided_svd = ThinSvd::factor_thin_with_par(strided, Par::Threads(4)).unwrap();
    assert_svd_bits_eq(&ref_svd, &rm_svd, "RowMajor 300x64");
    assert_svd_bits_eq(&ref_svd, &strided_svd, "strided 300x64");

    // Extreme scales (`1e-300`, `1e300`) on tall-skinny QR pre-reduction.
    for &scale in &[1e-300_f64, 1e300] {
        let a_ext = make_rect_matrix(300, 64, scale);
        let seq = ThinSvd::factor_thin_with_par(a_ext.as_ref(), Par::Seq).unwrap();
        let par4 = ThinSvd::factor_thin_with_par(a_ext.as_ref(), Par::Threads(4)).unwrap();
        assert_svd_bits_eq(&seq, &par4, &format!("extreme scale={scale:e} 1T==4T"));
        for (i, (&s_ext, &s_ref)) in seq
            .singular_values()
            .iter()
            .zip(ref_svd.singular_values().iter())
            .enumerate()
        {
            let rel = (s_ext / scale - s_ref).abs() / s_ref;
            assert!(rel <= 1e-13, "scale={scale:e} s[{i}] rel={rel:.3e}");
        }
    }

    // Subnormal tall-skinny matrix (`m = 160, n = 49`) — verify exact singular values & determinism.
    let sub = f64::from_bits(1) * 1024.0;
    let a_sub = Mat::from_fn(160, 49, |i, j| {
        if i == j {
            2.0 * sub
        } else if i == j + 49 {
            sub
        } else {
            0.0
        }
    });
    let svd_sub = ThinSvd::factor_thin_with_par(a_sub.as_ref(), Par::Seq).unwrap();
    let svd_sub_par = ThinSvd::factor_thin_with_par(a_sub.as_ref(), Par::Threads(4)).unwrap();
    assert_svd_bits_eq(&svd_sub, &svd_sub_par, "subnormal 160x49 1T==4T");
    let expected_s = (5.0_f64).sqrt() * sub;
    for &sv in svd_sub.singular_values() {
        assert!((sv - expected_s).abs() <= 1e-12 * expected_s);
    }
}
