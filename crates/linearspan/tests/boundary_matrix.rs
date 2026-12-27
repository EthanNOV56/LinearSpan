//! Unified boundary, degenerate-dimension, rank-0, defective-Jordan, non-finite atomicity,
//! and signed-zero verification matrix for LinearSpan v0.1.4.
#![forbid(unsafe_code)]

use linearspan::blas;
use linearspan::{
    Error, Mat, MatRef, Par, Workspace, frobenius_norm, inf_norm, l1_norm, l2_norm, mat_max_abs,
    max_asymmetry,
};
use linearspan_blas as _;
use linearspan_core as _;
#[cfg(feature = "dense")]
use linearspan_dense as _;
#[cfg(feature = "fft")]
use linearspan_fft as _;
#[cfg(feature = "sparse")]
use linearspan_sparse as _;
#[cfg(feature = "vml")]
use linearspan_vml as _;

fn assert_slice_bits_eq(actual: &[f64], expected_bits: &[u64], ctx: &str) {
    assert_eq!(actual.len(), expected_bits.len(), "{ctx}: length mismatch");
    for (i, (&v, &eb)) in actual.iter().zip(expected_bits.iter()).enumerate() {
        assert_eq!(
            v.to_bits(),
            eb,
            "{ctx}: destination modified at index {i} (got {v:?})"
        );
    }
}

fn mat_bits(m: MatRef<'_, f64>) -> Vec<u64> {
    let mut out = Vec::with_capacity(m.nrows() * m.ncols());
    for j in 0..m.ncols() {
        for i in 0..m.nrows() {
            out.push(m[(i, j)].to_bits());
        }
    }
    out
}

fn assert_mat_bits_eq(m: MatRef<'_, f64>, expected_bits: &[u64], ctx: &str) {
    assert_eq!(
        mat_bits(m),
        expected_bits,
        "{ctx}: destination matrix buffer was mutated on error"
    );
}

#[test]
fn core_and_blas_empty_and_degenerate_dimension_matrix() {
    // 1. Core Mat / MatRef / MatMut slicing, splitting, iterators, and norms across
    //    0x0, 0xn, mx0, 1x1, 1xn, nx1.
    let shapes = [(0, 0), (0, 4), (4, 0), (1, 1), (1, 4), (4, 1)];
    for (m, n) in shapes {
        let mut a = Mat::<f64>::from_fn(m, n, |i, j| (i + 2 * j + 1) as f64);
        assert_eq!(a.shape(), (m, n));
        assert_eq!(a.is_empty(), m == 0 || n == 0);

        let v = a.as_ref();
        assert_eq!(v.transpose().shape(), (n, m));
        assert_eq!(v.rows_iter().count(), m);
        assert_eq!(v.cols_iter().count(), n);
        assert_eq!(v.subrows(0, m).unwrap().shape(), (m, n));
        assert_eq!(v.subcols(0, n).unwrap().shape(), (m, n));
        assert_eq!(v.submatrix(0, 0, m, n).unwrap().shape(), (m, n));

        let (top, bot) = v.split_at_row(m / 2).unwrap();
        assert_eq!(top.nrows() + bot.nrows(), m);
        let (left, right) = v.split_at_col(n / 2).unwrap();
        assert_eq!(left.ncols() + right.ncols(), n);

        let (mut mtop, mut mbot) = a.as_mut().split_at_row_mut(m / 2).unwrap();
        assert_eq!(mtop.nrows() + mbot.nrows(), m);
        let _ = (mtop.reborrow_mut(), mbot.reborrow_mut());
        let (ml, mr) = a.as_mut().split_at_col_mut(n / 2).unwrap();
        assert_eq!(ml.ncols() + mr.ncols(), n);

        let fnorm = frobenius_norm(a.as_ref()).unwrap();
        let peak = mat_max_abs(a.as_ref()).unwrap();
        if m == 0 || n == 0 {
            assert_eq!(fnorm, 0.0);
            assert_eq!(peak, 0.0);
        } else {
            assert!(fnorm > 0.0 && fnorm.is_finite());
            assert!(peak > 0.0 && peak.is_finite());
        }
        if m == n {
            assert_eq!(max_asymmetry(a.as_ref()).unwrap(), 0.0);
        }
    }

    assert_eq!(l2_norm(&[]), 0.0);
    assert_eq!(l1_norm(&[]), 0.0);
    assert_eq!(inf_norm(&[]), 0.0);
    assert_eq!(l2_norm(&[-3.0]), 3.0);
    assert_eq!(l1_norm(&[-3.0]), 3.0);
    assert_eq!(inf_norm(&[-3.0]), 3.0);

    // 2. BLAS-1 on empty (len 0) and singleton (len 1).
    assert_eq!(blas::dot(&[], &[]).unwrap(), 0.0);
    blas::axpy(2.0, &[], &mut []).unwrap();
    blas::scal(3.0, &mut []);
    blas::xpby(&[], 0.0, &mut []).unwrap();
    assert_eq!(blas::dot(&[3.0], &[4.0]).unwrap(), 12.0);
    let mut y1 = [5.0];
    blas::axpy(2.0, &[3.0], &mut y1).unwrap();
    assert_eq!(y1, [11.0]);
    blas::scal(0.5, &mut y1);
    assert_eq!(y1, [5.5]);
    blas::xpby(&[2.0], 0.0, &mut y1).unwrap();
    assert_eq!(y1, [2.0]);

    // 3. BLAS-2 on empty and degenerate shapes.
    for (m, n) in shapes {
        let a = Mat::<f64>::from_fn(m, n, |i, j| (i + j + 1) as f64);
        let x = vec![2.0_f64; n];
        let mut y_zero = vec![f64::NAN; m];
        blas::gemv_into(0.0, &mut y_zero, 1.0, a.as_ref(), &x).unwrap();
        let mut y_scale = vec![3.0_f64; m];
        blas::gemv_into(2.0, &mut y_scale, 1.0, a.as_ref(), &x).unwrap();
        for i in 0..m {
            let expected: f64 = (0..n).map(|j| a[(i, j)] * x[j]).sum();
            assert!((y_zero[i] - expected).abs() <= 1e-13);
            assert!((y_scale[i] - (6.0 + expected)).abs() <= 1e-13);
        }

        let xt = vec![2.0_f64; m];
        let mut yt = vec![f64::NAN; n];
        blas::gemv_t_into(0.0, &mut yt, 1.0, a.as_ref(), &xt).unwrap();
        for j in 0..n {
            let expected: f64 = (0..m).map(|i| a[(i, j)] * xt[i]).sum();
            assert!((yt[j] - expected).abs() <= 1e-13);
        }

        let mut g = Mat::<f64>::zeros(m, n);
        blas::ger_into(1.5, &xt, &x, g.as_mut()).unwrap();
        for i in 0..m {
            for j in 0..n {
                assert_eq!(g[(i, j)], 1.5 * xt[i] * x[j]);
            }
        }
    }

    let mut sy0 = [];
    let s0 = Mat::<f64>::zeros(0, 0);
    blas::symv_into(0.0, &mut sy0, 1.0, s0.as_ref(), &[]).unwrap();
    let mut sy1 = [f64::NAN];
    let s1 = Mat::<f64>::from_col_major_slice(&[5.0], 1, 1).unwrap();
    blas::symv_into(0.0, &mut sy1, 2.0, s1.as_ref(), &[3.0]).unwrap();
    assert_eq!(sy1, [30.0]);

    // 4. BLAS-3 on empty inner/outer dims and 1x1 / 1xn / nx1.
    let mut ws = Workspace::new();
    // m x 0 * 0 x n with beta == 0.0 must overwrite NaN-salted C with zeros; beta == 2.5 scales C.
    let a_m0 = Mat::<f64>::zeros(3, 0);
    let b_0n = Mat::<f64>::zeros(0, 4);
    let mut c_nan = Mat::<f64>::from_fn(3, 4, |_, _| f64::NAN);
    blas::gemm_into(
        0.0,
        c_nan.as_mut(),
        1.0,
        a_m0.as_ref(),
        b_0n.as_ref(),
        Par::Seq,
        &mut ws,
    )
    .unwrap();
    for i in 0..3 {
        for j in 0..4 {
            assert_eq!(c_nan[(i, j)], 0.0);
        }
    }
    let mut c_scaled = Mat::<f64>::from_fn(3, 4, |i, j| (i + j + 1) as f64);
    blas::gemm_into(
        2.5,
        c_scaled.as_mut(),
        1.0,
        a_m0.as_ref(),
        b_0n.as_ref(),
        Par::Seq,
        &mut ws,
    )
    .unwrap();
    for i in 0..3 {
        for j in 0..4 {
            assert_eq!(c_scaled[(i, j)], 2.5 * (i + j + 1) as f64);
        }
    }

    // 0x0, 0xk * kxn, mxk * kx0, 1x1, 1x4 * 4x1, 4x1 * 1x4.
    for (m, k, n) in [
        (0, 0, 0),
        (0, 3, 4),
        (3, 4, 0),
        (1, 1, 1),
        (1, 4, 1),
        (4, 1, 4),
    ] {
        let a = Mat::<f64>::from_fn(m, k, |i, j| (i + j + 1) as f64);
        let b = Mat::<f64>::from_fn(k, n, |i, j| (2 * i + j + 1) as f64);
        let mut c = Mat::<f64>::from_fn(m, n, |_, _| f64::NAN);
        blas::gemm_into(
            0.0,
            c.as_mut(),
            1.0,
            a.as_ref(),
            b.as_ref(),
            Par::Seq,
            &mut ws,
        )
        .unwrap();
        for i in 0..m {
            for j in 0..n {
                let expected: f64 = (0..k).map(|p| a[(i, p)] * b[(p, j)]).sum();
                assert!((c[(i, j)] - expected).abs() <= 1e-13);
            }
        }
    }

    // syrk_into & gram_xtx_into on empty and 1D shapes.
    for (n, k) in [(0, 0), (0, 4), (4, 0), (1, 1), (1, 4), (4, 1)] {
        let a = Mat::<f64>::from_fn(n, k, |i, j| (i + j + 1) as f64);
        let mut c = Mat::<f64>::from_fn(n, n, |_, _| f64::NAN);
        blas::syrk_into(0.0, c.as_mut(), 1.0, a.as_ref(), Par::Seq, &mut ws).unwrap();
        for i in 0..n {
            for j in 0..n {
                let expected: f64 = (0..k).map(|p| a[(i, p)] * a[(j, p)]).sum();
                assert!((c[(i, j)] - expected).abs() <= 1e-13);
                assert_eq!(c[(i, j)].to_bits(), c[(j, i)].to_bits());
            }
        }

        let x = Mat::<f64>::from_fn(k, n, |i, j| (i + j + 1) as f64);
        let mut g = Mat::<f64>::from_fn(n, n, |_, _| f64::NAN);
        blas::gram_xtx_into(g.as_mut(), x.as_ref(), Par::Seq, &mut ws).unwrap();
        for i in 0..n {
            for j in 0..n {
                let expected: f64 = (0..k).map(|p| x[(p, i)] * x[(p, j)]).sum();
                assert!((g[(i, j)] - expected).abs() <= 1e-13);
                assert_eq!(g[(i, j)].to_bits(), g[(j, i)].to_bits());
            }
        }
    }

    // trmm_lower_left_into and trsm_lower_left_in_place on 0x0, 0x4, 4x0, 1x1, 1x4.
    for (m, n) in [(0, 0), (0, 4), (4, 0), (1, 1), (1, 4)] {
        let l = Mat::<f64>::from_fn(m, m, |i, j| if i == j { 2.0 } else { 0.0 });
        let z = Mat::<f64>::from_fn(m, n, |i, j| (i + j + 1) as f64);
        let mut out = Mat::<f64>::zeros(m, n);
        blas::trmm_lower_left_into(out.as_mut(), l.as_ref(), z.as_ref(), Par::Seq, &mut ws)
            .unwrap();
        for i in 0..m {
            for j in 0..n {
                assert_eq!(out[(i, j)], 2.0 * z[(i, j)]);
            }
        }
        blas::trsm_lower_left_in_place(l.as_ref(), out.as_mut(), Par::Seq, &mut ws).unwrap();
        for i in 0..m {
            for j in 0..n {
                assert!((out[(i, j)] - z[(i, j)]).abs() <= 1e-14);
            }
        }
    }
}

#[test]
fn blas_nonfinite_injection_and_destination_atomicity() {
    let bad_vals = [f64::NAN, f64::INFINITY, f64::NEG_INFINITY];
    let sentinel_vec = [42.25_f64, -17.5, 3.125, -99.75];
    let sentinel_vec_bits: Vec<u64> = sentinel_vec.iter().map(|v| v.to_bits()).collect();
    let sentinel_mat = Mat::<f64>::from_fn(4, 4, |i, j| 11.25 * (i + 1) as f64 - 3.5 * j as f64);
    let sentinel_mat_bits = mat_bits(sentinel_mat.as_ref());
    let ones = [1.0_f64; 4];
    let ones_mat = Mat::<f64>::from_fn(4, 4, |_, _| 1.0);
    let mut ws = Workspace::new();

    // First (0, 0), middle (2, 1), last (3, 3) in column-major order.
    let dense_positions = [(0, 0), (2, 1), (3, 3)];
    // Lower-triangle positions for symmetric / triangular readers.
    let lower_positions = [(0, 0), (2, 1), (3, 3)];

    for &bad in &bad_vals {
        for &(r, c) in &dense_positions {
            let expected_idx = c * 4 + r;
            let mut a = Mat::<f64>::from_fn(4, 4, |i, j| (i + j + 1) as f64);
            a[(r, c)] = bad;

            // gemv_into
            let mut y = sentinel_vec;
            let err = blas::gemv_into(1.0, &mut y, 1.0, a.as_ref(), &ones).unwrap_err();
            assert!(
                matches!(err, Error::NonFiniteInput { index, .. } if index == expected_idx),
                "gemv_into expected NonFiniteInput at {expected_idx}, got {err:?}"
            );
            assert_slice_bits_eq(&y, &sentinel_vec_bits, "gemv_into");

            // gemv_t_into
            let mut yt = sentinel_vec;
            let err = blas::gemv_t_into(1.0, &mut yt, 1.0, a.as_ref(), &ones).unwrap_err();
            assert!(matches!(err, Error::NonFiniteInput { .. }));
            assert_slice_bits_eq(&yt, &sentinel_vec_bits, "gemv_t_into");

            // gemm_into
            let mut dst = sentinel_mat.clone();
            let err = blas::gemm_into(
                1.0,
                dst.as_mut(),
                1.0,
                a.as_ref(),
                ones_mat.as_ref(),
                Par::Seq,
                &mut ws,
            )
            .unwrap_err();
            assert!(matches!(err, Error::NonFiniteInput { .. }));
            assert_mat_bits_eq(dst.as_ref(), &sentinel_mat_bits, "gemm_into");

            // syrk_into
            let mut dst_syrk = sentinel_mat.clone();
            let err = blas::syrk_into(1.0, dst_syrk.as_mut(), 1.0, a.as_ref(), Par::Seq, &mut ws)
                .unwrap_err();
            assert!(matches!(err, Error::NonFiniteInput { .. }));
            assert_mat_bits_eq(dst_syrk.as_ref(), &sentinel_mat_bits, "syrk_into");

            // gram_xtx_into
            let mut dst_gram = sentinel_mat.clone();
            let err =
                blas::gram_xtx_into(dst_gram.as_mut(), a.as_ref(), Par::Seq, &mut ws).unwrap_err();
            assert!(matches!(err, Error::NonFiniteInput { .. }));
            assert_mat_bits_eq(dst_gram.as_ref(), &sentinel_mat_bits, "gram_xtx_into");

            // mat_add_into & mat_sub_into
            let mut dst_add = sentinel_mat.clone();
            let err =
                blas::mat_add_into(dst_add.as_mut(), a.as_ref(), ones_mat.as_ref()).unwrap_err();
            assert!(matches!(err, Error::NonFiniteInput { .. }));
            assert_mat_bits_eq(dst_add.as_ref(), &sentinel_mat_bits, "mat_add_into");

            let mut dst_sub = sentinel_mat.clone();
            let err =
                blas::mat_sub_into(dst_sub.as_mut(), a.as_ref(), ones_mat.as_ref()).unwrap_err();
            assert!(matches!(err, Error::NonFiniteInput { .. }));
            assert_mat_bits_eq(dst_sub.as_ref(), &sentinel_mat_bits, "mat_sub_into");

            // ger_into rejects non-finite destination `a` (both alpha != 0 and alpha == 0)
            // across column-major and row-major layouts while leaving `a` bitwise unchanged.
            let a_bits = mat_bits(a.as_ref());
            for &alpha in &[1.0, 0.0] {
                let mut a_cm = a.clone();
                let err = blas::ger_into(alpha, &ones, &ones, a_cm.as_mut()).unwrap_err();
                assert!(
                    matches!(err, Error::NonFiniteInput { index, .. } if index == expected_idx),
                    "ger_into(cm, alpha={alpha}) expected NonFiniteInput at {expected_idx}, got {err:?}"
                );
                assert_mat_bits_eq(a_cm.as_ref(), &a_bits, "ger_into(cm)");

                let mut a_rm = a.to_row_major();
                let err = blas::ger_into(alpha, &ones, &ones, a_rm.as_mut()).unwrap_err();
                assert!(
                    matches!(err, Error::NonFiniteInput { index, .. } if index == expected_idx),
                    "ger_into(rm, alpha={alpha}) expected NonFiniteInput at {expected_idx}, got {err:?}"
                );
                assert_mat_bits_eq(a_rm.as_ref(), &a_bits, "ger_into(rm)");
            }
        }

        for &(r, c) in &lower_positions {
            let expected_idx = c * 4 + r;
            let mut l = Mat::<f64>::from_fn(4, 4, |i, j| if i >= j { 2.0 } else { 0.0 });
            l[(r, c)] = bad;

            let mut dst_trmm = sentinel_mat.clone();
            let err = blas::trmm_lower_left_into(
                dst_trmm.as_mut(),
                l.as_ref(),
                ones_mat.as_ref(),
                Par::Seq,
                &mut ws,
            )
            .unwrap_err();
            assert!(matches!(err, Error::NonFiniteInput { .. }));
            assert_mat_bits_eq(dst_trmm.as_ref(), &sentinel_mat_bits, "trmm_lower_left");

            // symv_into rejects non-finite entries in the active lower triangle across
            // column-major and row-major layouts while leaving `y` bitwise unchanged.
            let l_rm = l.to_row_major();
            for &beta in &[0.0, 1.0] {
                for (layout, view) in [("cm", l.as_ref()), ("rm", l_rm.as_ref())] {
                    let mut y = sentinel_vec;
                    let err = blas::symv_into(beta, &mut y, 1.0, view, &ones).unwrap_err();
                    assert!(
                        matches!(err, Error::NonFiniteInput { index, .. } if index == expected_idx),
                        "symv_into({layout}, beta={beta}) expected NonFiniteInput at {expected_idx}, got {err:?}"
                    );
                    assert_slice_bits_eq(&y, &sentinel_vec_bits, "symv_into lower");
                }
            }
        }

        // Vector and scalar positions: first, middle, last across `ger_into`, `symv_into`,
        // `syr_into`, and `trmv_lower_in_place` — all fail closed on non-finite inputs while
        // leaving destinations bitwise untouched.
        let valid_l = Mat::<f64>::from_fn(4, 4, |i, j| if i >= j { 2.0 } else { 0.0 });
        for pos in [0_usize, 2, 3] {
            let mut bad_x = [1.0_f64; 4];
            bad_x[pos] = bad;
            let mut dst_syr = sentinel_mat.clone();
            let err = blas::syr_into(1.0, dst_syr.as_mut(), 1.0, &bad_x).unwrap_err();
            assert!(
                matches!(err, Error::NonFiniteInput { index, .. } if index == pos),
                "syr_into expected NonFiniteInput at {pos}, got {err:?}"
            );
            assert_mat_bits_eq(dst_syr.as_ref(), &sentinel_mat_bits, "syr_into");

            let mut dst_ger_x = sentinel_mat.clone();
            let err = blas::ger_into(1.0, &bad_x, &ones, dst_ger_x.as_mut()).unwrap_err();
            assert!(
                matches!(err, Error::NonFiniteInput { index, .. } if index == pos),
                "ger_into(x) expected NonFiniteInput at {pos}, got {err:?}"
            );
            assert_mat_bits_eq(dst_ger_x.as_ref(), &sentinel_mat_bits, "ger_into(x)");

            let mut dst_ger_y = sentinel_mat.clone();
            let err = blas::ger_into(1.0, &ones, &bad_x, dst_ger_y.as_mut()).unwrap_err();
            assert!(
                matches!(err, Error::NonFiniteInput { index, .. } if index == pos),
                "ger_into(y) expected NonFiniteInput at {pos}, got {err:?}"
            );
            assert_mat_bits_eq(dst_ger_y.as_ref(), &sentinel_mat_bits, "ger_into(y)");

            let mut symv_y = sentinel_vec;
            let err = blas::symv_into(1.0, &mut symv_y, 1.0, valid_l.as_ref(), &bad_x).unwrap_err();
            assert!(
                matches!(err, Error::NonFiniteInput { index, .. } if index == pos),
                "symv_into(x) expected NonFiniteInput at {pos}, got {err:?}"
            );
            assert_slice_bits_eq(&symv_y, &sentinel_vec_bits, "symv_into(x)");

            for &alpha in &[1.0, 0.0] {
                let mut bad_y = sentinel_vec;
                bad_y[pos] = bad;
                let before_y: Vec<u64> = bad_y.iter().map(|v| v.to_bits()).collect();
                let err =
                    blas::symv_into(1.5, &mut bad_y, alpha, valid_l.as_ref(), &ones).unwrap_err();
                assert!(
                    matches!(err, Error::NonFiniteInput { index, .. } if index == pos),
                    "symv_into(y, alpha={alpha}) expected NonFiniteInput at {pos}, got {err:?}"
                );
                assert_slice_bits_eq(&bad_y, &before_y, "symv_into(y)");
            }

            let mut trmv_x = bad_x;
            let before: Vec<u64> = trmv_x.iter().map(|v| v.to_bits()).collect();
            let err = blas::trmv_lower_in_place(valid_l.as_ref(), &mut trmv_x).unwrap_err();
            assert!(
                matches!(err, Error::NonFiniteInput { index, .. } if index == pos),
                "trmv_lower_in_place expected NonFiniteInput at {pos}, got {err:?}"
            );
            assert_slice_bits_eq(&trmv_x, &before, "trmv_lower_in_place");
        }

        // Non-finite scalars in `ger_into` and `symv_into`.
        let mut dst_ger_alpha = sentinel_mat.clone();
        let err = blas::ger_into(bad, &ones, &ones, dst_ger_alpha.as_mut()).unwrap_err();
        assert!(matches!(err, Error::NonFiniteInput { index: 0, .. }));
        assert_mat_bits_eq(
            dst_ger_alpha.as_ref(),
            &sentinel_mat_bits,
            "ger_into(alpha)",
        );

        let mut symv_y_alpha = sentinel_vec;
        let err =
            blas::symv_into(1.0, &mut symv_y_alpha, bad, valid_l.as_ref(), &ones).unwrap_err();
        assert!(matches!(err, Error::NonFiniteInput { index: 0, .. }));
        assert_slice_bits_eq(&symv_y_alpha, &sentinel_vec_bits, "symv_into(alpha)");

        let mut symv_y_beta = sentinel_vec;
        let err = blas::symv_into(bad, &mut symv_y_beta, 1.0, valid_l.as_ref(), &ones).unwrap_err();
        assert!(matches!(err, Error::NonFiniteInput { index: 0, .. }));
        assert_slice_bits_eq(&symv_y_beta, &sentinel_vec_bits, "symv_into(beta)");

        // `symv_into` must still tolerate non-finite entries in the unread strict upper triangle
        // and overwrite non-finite pre-existing `y` entries cleanly when `beta == 0.0`.
        let upper_poison_cm = Mat::<f64>::from_fn(4, 4, |i, j| if i < j { bad } else { 2.0 });
        let upper_poison_rm = upper_poison_cm.to_row_major();
        for view in [upper_poison_cm.as_ref(), upper_poison_rm.as_ref()] {
            let mut y_overwrite = [bad; 4];
            blas::symv_into(0.0, &mut y_overwrite, 1.0, view, &ones).unwrap();
            assert_eq!(y_overwrite, [8.0; 4]);
        }

        // Also exercise the `>= 64`-element AVX2 scan fast path (`10x10`) for both `symv_into`
        // (unread upper-triangle poison vs. active lower-triangle poison) and `ger_into`.
        let ones10 = [1.0_f64; 10];
        let mut sym10_cm = Mat::<f64>::from_fn(10, 10, |i, j| if i < j { bad } else { 1.0 });
        let sym10_rm = sym10_cm.to_row_major();
        for view in [sym10_cm.as_ref(), sym10_rm.as_ref()] {
            let mut y10 = [bad; 10];
            blas::symv_into(0.0, &mut y10, 1.0, view, &ones10).unwrap();
            assert_eq!(y10, [10.0; 10]);
        }
        sym10_cm[(9, 5)] = bad;
        let sym10_bad_rm = sym10_cm.to_row_major();
        let y10_init = [3.5_f64; 10];
        let y10_bits: Vec<u64> = y10_init.iter().map(|v| v.to_bits()).collect();
        for view in [sym10_cm.as_ref(), sym10_bad_rm.as_ref()] {
            let mut y10 = y10_init;
            let err = blas::symv_into(1.0, &mut y10, 1.0, view, &ones10).unwrap_err();
            assert!(
                matches!(err, Error::NonFiniteInput { index: 59, .. }),
                "10x10 symv_into expected NonFiniteInput at 59, got {err:?}"
            );
            assert_slice_bits_eq(&y10, &y10_bits, "10x10 symv_into");
        }
        let mut ger10 = Mat::<f64>::from_fn(10, 10, |_, _| 1.0);
        ger10[(9, 5)] = bad;
        let ger10_bits = mat_bits(ger10.as_ref());
        let err = blas::ger_into(1.0, &ones10, &ones10, ger10.as_mut()).unwrap_err();
        assert!(
            matches!(err, Error::NonFiniteInput { index: 59, .. }),
            "10x10 ger_into expected NonFiniteInput at 59, got {err:?}"
        );
        assert_mat_bits_eq(ger10.as_ref(), &ger10_bits, "10x10 ger_into");
    }
}

#[test]
fn signed_zero_core_and_blas_hygiene() {
    let neg_zeros = [-0.0_f64; 8];
    assert_eq!(l2_norm(&neg_zeros).to_bits(), 0.0_f64.to_bits());
    assert_eq!(l1_norm(&neg_zeros).to_bits(), 0.0_f64.to_bits());
    assert_eq!(inf_norm(&neg_zeros).to_bits(), 0.0_f64.to_bits());

    let mz = Mat::<f64>::from_fn(4, 4, |_, _| -0.0);
    assert_eq!(
        frobenius_norm(mz.as_ref()).unwrap().to_bits(),
        0.0_f64.to_bits()
    );
    assert_eq!(
        mat_max_abs(mz.as_ref()).unwrap().to_bits(),
        0.0_f64.to_bits()
    );
    assert_eq!(
        max_asymmetry(mz.as_ref()).unwrap().to_bits(),
        0.0_f64.to_bits()
    );

    let prod = blas::gemm(mz.as_ref(), mz.as_ref(), Par::Seq).unwrap();
    for i in 0..4 {
        for j in 0..4 {
            assert_eq!(prod[(i, j)], 0.0);
            assert!(prod[(i, j)].is_finite());
        }
    }
}

#[cfg(feature = "dense")]
mod dense_boundaries {
    use linearspan::blas;
    use linearspan::{
        Cholesky, Col, ColMut, ColPivQr, ColRef, EquilibratedCholesky, EquilibratedLu, Error,
        GenSymEig, Lu, Mat, MatRef, Par, RealSchur, SmallQr, SymEig, ThinSvd, UnpivotedQr,
        Workspace, cholesky_packed_lower_in_place, frobenius_norm, packed_lower_len,
        real_eigenvalues, solve_symmetric_toeplitz, solve_symmetric_toeplitz_into,
        trsv_packed_lower_in_place, trsv_packed_lower_t_in_place,
    };

    use super::{assert_mat_bits_eq, assert_slice_bits_eq, mat_bits};

    #[test]
    fn dense_empty_fail_closed_vs_identity_and_degenerate_shapes() {
        // 1. Solvers that must fail closed with Error::InvalidInput on 0x0, 0x3, 3x0.
        for (m, n) in [(0, 0), (0, 3), (3, 0)] {
            let empty = Mat::<f64>::zeros(m, n);
            let e = empty.as_ref();
            assert!(matches!(Lu::factor(e), Err(Error::InvalidInput { .. })));
            assert!(matches!(
                EquilibratedLu::factor(e),
                Err(Error::InvalidInput { .. })
            ));
            assert!(matches!(
                Cholesky::factor(e),
                Err(Error::InvalidInput { .. })
            ));
            assert!(matches!(
                EquilibratedCholesky::factor(e),
                Err(Error::InvalidInput { .. })
            ));
            assert!(matches!(
                ColPivQr::factor(e),
                Err(Error::InvalidInput { .. })
            ));
            assert!(matches!(
                ColPivQr::factor_equilibrated(e),
                Err(Error::InvalidInput { .. })
            ));
            assert!(matches!(
                SmallQr::factor(e, 1e-12),
                Err(Error::InvalidInput { .. })
            ));
            assert!(matches!(
                ThinSvd::factor_thin(e),
                Err(Error::InvalidInput { .. })
            ));
            assert!(matches!(SymEig::factor(e), Err(Error::InvalidInput { .. })));
            assert!(matches!(
                GenSymEig::factor(e, e),
                Err(Error::InvalidInput { .. })
            ));
            assert!(matches!(
                RealSchur::factor(e),
                Err(Error::InvalidInput { .. })
            ));
            assert!(matches!(
                real_eigenvalues(e),
                Err(Error::InvalidInput { .. })
            ));
        }
        assert!(matches!(
            solve_symmetric_toeplitz(&[], &[]),
            Err(Error::InvalidInput { .. })
        ));

        // 2. Dense APIs with valid identity contracts on empty shapes:
        //    UnpivotedQr and packed Cholesky / trsv.
        for (m, n) in [(0, 0), (0, 4), (4, 0)] {
            let empty = Mat::<f64>::zeros(m, n);
            let qr = UnpivotedQr::factor(empty.as_ref()).unwrap();
            assert_eq!(qr.nrows(), m);
            assert_eq!(qr.ncols(), n);
            assert_eq!(qr.r_factor().shape(), (0, n));
            assert!(qr.r_diag_abs().is_empty());
            let q = qr.q_cols(0..m).unwrap();
            assert_eq!(q.shape(), (m, m));
            for i in 0..m {
                for j in 0..m {
                    assert_eq!(q[(i, j)], if i == j { 1.0 } else { 0.0 });
                }
            }
        }
        assert_eq!(packed_lower_len(0).unwrap(), 0);
        cholesky_packed_lower_in_place(0, &mut []).unwrap();
        trsv_packed_lower_in_place(0, &[], &mut []).unwrap();
        trsv_packed_lower_t_in_place(0, &[], &mut []).unwrap();

        // 3. Degenerate 1x1 across all dense solvers.
        let a1 = Mat::<f64>::from_col_major_slice(&[9.0], 1, 1).unwrap();
        let b1 = Mat::<f64>::from_col_major_slice(&[4.0], 1, 1).unwrap();
        let rhs1 = Col::from_slice(&[18.0]);

        let lu1 = Lu::factor(a1.as_ref()).unwrap();
        assert!((lu1.solve(rhs1.as_ref()).unwrap()[0] - 2.0).abs() <= 1e-15);
        let elu1 = EquilibratedLu::factor(a1.as_ref()).unwrap();
        assert!((elu1.solve(rhs1.as_ref()).unwrap()[0] - 2.0).abs() <= 1e-15);

        let ch1 = Cholesky::factor(a1.as_ref()).unwrap();
        assert!((ch1.lower_factor()[(0, 0)] - 3.0).abs() <= 1e-15);
        assert!((ch1.solve(rhs1.as_ref()).unwrap()[0] - 2.0).abs() <= 1e-15);
        let ech1 = EquilibratedCholesky::factor(a1.as_ref()).unwrap();
        assert!((ech1.solve(rhs1.as_ref()).unwrap()[0] - 2.0).abs() <= 1e-15);

        let mut p1 = [9.0];
        cholesky_packed_lower_in_place(1, &mut p1).unwrap();
        assert!((p1[0] - 3.0).abs() <= 1e-15);
        let mut prhs = [18.0];
        trsv_packed_lower_in_place(1, &p1, &mut prhs).unwrap();
        trsv_packed_lower_t_in_place(1, &p1, &mut prhs).unwrap();
        assert!((prhs[0] - 2.0).abs() <= 1e-15);

        let cpqr1 = ColPivQr::factor(a1.as_ref()).unwrap();
        assert_eq!(cpqr1.rank(), 1);
        assert!((cpqr1.solve_ls(rhs1.as_ref()).unwrap()[0] - 2.0).abs() <= 1e-15);
        let uqr1 = UnpivotedQr::factor(a1.as_ref()).unwrap();
        assert!((uqr1.r_diag_abs()[0] - 9.0).abs() <= 1e-15);
        let sqr1 = SmallQr::factor(a1.as_ref(), 1e-12).unwrap();
        assert!((sqr1.solve_ls(rhs1.as_ref()).unwrap()[0] - 2.0).abs() <= 1e-15);

        let svd1 = ThinSvd::factor_thin(a1.as_ref()).unwrap();
        assert!((svd1.singular_values()[0] - 9.0).abs() <= 1e-15);
        let eig1 = SymEig::factor(a1.as_ref()).unwrap();
        assert!((eig1.eigenvalues()[0] - 9.0).abs() <= 1e-15);
        let geig1 = GenSymEig::factor(a1.as_ref(), b1.as_ref()).unwrap();
        assert!((geig1.eigenvalues()[0] - 2.25).abs() <= 1e-15);
        let schur1 = RealSchur::factor(a1.as_ref()).unwrap();
        assert!((schur1.eigenvalues()[0].re - 9.0).abs() <= 1e-15);
        assert_eq!(schur1.eigenvalues()[0].im, 0.0);
        let reig1 = real_eigenvalues(a1.as_ref()).unwrap();
        assert!((reig1[0].re - 9.0).abs() <= 1e-15);
        let toep1 = solve_symmetric_toeplitz(&[9.0], &[18.0]).unwrap();
        assert!((toep1[0] - 2.0).abs() <= 1e-15);

        // 4. Degenerate 1x5 (wide) and 5x1 (tall) shapes.
        let tall = Mat::<f64>::from_col_major_slice(&[1.0, 2.0, 3.0, 4.0, 5.0], 5, 1).unwrap();
        let wide = Mat::<f64>::from_row_major_slice(&[1.0, 2.0, 3.0, 4.0, 5.0], 1, 5).unwrap();
        let norm5 = (55.0_f64).sqrt();

        let cp_tall = ColPivQr::factor(tall.as_ref()).unwrap();
        assert_eq!(cp_tall.rank(), 1);
        let cp_wide = ColPivQr::factor(wide.as_ref()).unwrap();
        assert_eq!(cp_wide.rank(), 1);

        let u_tall = UnpivotedQr::factor(tall.as_ref()).unwrap();
        assert!((u_tall.r_diag_abs()[0] - norm5).abs() <= 1e-13);
        let u_wide = UnpivotedQr::factor(wide.as_ref()).unwrap();
        assert_eq!(u_wide.r_factor().shape(), (1, 5));

        let sq_tall = SmallQr::factor(tall.as_ref(), 1e-12).unwrap();
        let rhs5 = Col::from_slice(&[2.0, 4.0, 6.0, 8.0, 10.0]);
        assert!((sq_tall.solve_ls(rhs5.as_ref()).unwrap()[0] - 2.0).abs() <= 1e-13);
        assert!(matches!(
            SmallQr::factor(wide.as_ref(), 1e-12),
            Err(Error::SingularMatrix { .. })
        ));

        let svd_tall = ThinSvd::factor_thin(tall.as_ref()).unwrap();
        assert!((svd_tall.singular_values()[0] - norm5).abs() <= 1e-13);
        let svd_wide = ThinSvd::factor_thin(wide.as_ref()).unwrap();
        assert!((svd_wide.singular_values()[0] - norm5).abs() <= 1e-13);
    }

    #[test]
    fn rank_zero_all_zero_matrices_across_decompositions() {
        for (m, n) in [(1, 1), (4, 4), (7, 4), (4, 7), (9, 9)] {
            let z = Mat::<f64>::zeros(m, n);
            let k = m.min(n);

            // ColPivQr: rank 0, empty independent columns, zero LS solution.
            let cp = ColPivQr::factor(z.as_ref()).unwrap();
            assert_eq!(cp.rank(), 0);
            assert!(cp.independent_columns().is_empty());
            for i in 0..k {
                for j in 0..n {
                    assert_eq!(cp.r_factor()[(i, j)], 0.0);
                }
            }
            let rhs = Col::from_fn(m, |i| (i + 1) as f64);
            let ls = cp.solve_ls(rhs.as_ref()).unwrap();
            for j in 0..n {
                assert_eq!(ls[j], 0.0);
            }

            // UnpivotedQr: zero R, exact identity Q.
            let uq = UnpivotedQr::factor(z.as_ref()).unwrap();
            for i in 0..k {
                assert_eq!(uq.r_diag_abs()[i], 0.0);
                for j in 0..n {
                    assert_eq!(uq.r_factor()[(i, j)], 0.0);
                }
            }
            let q = uq.q_cols(0..m).unwrap();
            for i in 0..m {
                for j in 0..m {
                    assert_eq!(q[(i, j)], if i == j { 1.0 } else { 0.0 });
                }
            }

            // ThinSvd: all singular values zero, rank 0, orthonormal U and V, zero pinv.
            let svd = ThinSvd::factor_thin(z.as_ref()).unwrap();
            assert_eq!(svd.rank(None).unwrap(), 0);
            assert!(svd.singular_values().iter().all(|&s| s == 0.0));
            let utu = blas::gemm(svd.u().transpose(), svd.u(), Par::Seq).unwrap();
            let vtv = blas::gemm(svd.v().transpose(), svd.v(), Par::Seq).unwrap();
            for i in 0..k {
                for j in 0..k {
                    let id = if i == j { 1.0 } else { 0.0 };
                    assert!((utu[(i, j)] - id).abs() <= 1e-14);
                    assert!((vtv[(i, j)] - id).abs() <= 1e-14);
                }
            }
            let pinv = svd.pinv(None).unwrap();
            assert_eq!(pinv.shape(), (n, m));
            for i in 0..n {
                for j in 0..m {
                    assert_eq!(pinv[(i, j)], 0.0);
                }
            }

            if m == n {
                // SymEig: all zero eigenvalues, orthonormal Q.
                let eig = SymEig::factor(z.as_ref()).unwrap();
                assert!(eig.eigenvalues().iter().all(|&e| e == 0.0));
                let qtq = blas::gemm(eig.eigenvectors().transpose(), eig.eigenvectors(), Par::Seq)
                    .unwrap();
                for i in 0..n {
                    for j in 0..n {
                        let id = if i == j { 1.0 } else { 0.0 };
                        assert!((qtq[(i, j)] - id).abs() <= 1e-14);
                    }
                }

                // RealSchur & real_eigenvalues: zero T, orthonormal Z, all 0+0i eigenvalues.
                let schur = RealSchur::factor(z.as_ref()).unwrap();
                for &ev in schur.eigenvalues() {
                    assert_eq!(ev.re, 0.0);
                    assert_eq!(ev.im, 0.0);
                }
                for i in 0..n {
                    for j in 0..n {
                        assert_eq!(schur.t()[(i, j)], 0.0);
                    }
                }
                let ztz = blas::gemm(schur.z().transpose(), schur.z(), Par::Seq).unwrap();
                for i in 0..n {
                    for j in 0..n {
                        let id = if i == j { 1.0 } else { 0.0 };
                        assert!((ztz[(i, j)] - id).abs() <= 1e-14);
                    }
                }
                let reigs = real_eigenvalues(z.as_ref()).unwrap();
                assert!(reigs.iter().all(|ev| ev.re == 0.0 && ev.im == 0.0));

                // Singular/non-SPD solvers must fail closed on all-zero matrices.
                assert!(matches!(
                    Lu::factor(z.as_ref()),
                    Err(Error::SingularMatrix { .. })
                ));
                assert!(matches!(
                    Cholesky::factor(z.as_ref()),
                    Err(Error::NotPositiveDefinite { .. })
                ));
            }
        }
    }

    fn householder_orthogonal(n: usize, seed: u64) -> Mat<f64> {
        let mut q = Mat::<f64>::identity(n, n);
        let mut state = seed;
        let mut next_f64 = || {
            state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^= z >> 31;
            ((z >> 11) as f64) * (1.0 / ((1_u64 << 53) as f64)) * 2.0 - 1.0
        };

        for _ in 0..n {
            let mut v = vec![0.0_f64; n];
            let mut norm2 = 0.0;
            for vi in &mut v {
                *vi = next_f64();
                norm2 += *vi * *vi;
            }
            if norm2 == 0.0 {
                continue;
            }
            let beta = 2.0 / norm2;
            // Apply Q <- (I - beta v v^T) Q.
            for j in 0..n {
                let mut dot = 0.0;
                for i in 0..n {
                    dot += v[i] * q[(i, j)];
                }
                let s = beta * dot;
                for i in 0..n {
                    q[(i, j)] -= s * v[i];
                }
            }
        }
        q
    }

    fn check_schur_structure(t: MatRef<'_, f64>) {
        let n = t.nrows();
        // Entries strictly below the first subdiagonal must be exact 0.0.
        for j in 0..n {
            for i in (j + 2)..n {
                assert_eq!(
                    t[(i, j)],
                    0.0,
                    "non-zero entry below subdiagonal at ({i}, {j})"
                );
            }
        }
        // No two consecutive subdiagonal entries may both be nonzero.
        for i in 1..(n.saturating_sub(1)) {
            assert!(
                !(t[(i, i - 1)] != 0.0 && t[(i + 1, i)] != 0.0),
                "consecutive nonzero subdiagonals at rows {i} and {}",
                i + 1
            );
        }
    }

    #[test]
    fn defective_jordan_blocks_in_real_schur_and_real_eigenvalues() {
        for &k in &[2_usize, 3, 4, 8] {
            for &lambda in &[0.0_f64, 2.5, -3.0] {
                let j_block = Mat::<f64>::from_fn(k, k, |i, j| {
                    if i == j {
                        lambda
                    } else if j == i + 1 {
                        1.0
                    } else {
                        0.0
                    }
                });

                // (a) Direct upper-triangular Jordan block J_k(lambda).
                let schur = RealSchur::factor(j_block.as_ref()).unwrap();
                check_schur_structure(schur.t());
                let zt = blas::gemm(schur.z(), schur.t(), Par::Seq).unwrap();
                let recon = blas::gemm(zt.as_ref(), schur.z().transpose(), Par::Seq).unwrap();
                let diff = blas::mat_sub(j_block.as_ref(), recon.as_ref()).unwrap();
                let scale = frobenius_norm(j_block.as_ref()).unwrap().max(1.0);
                assert!(
                    frobenius_norm(diff.as_ref()).unwrap() <= 1e-13 * scale,
                    "direct Jordan J_{k}({lambda}) reconstruction residual too large"
                );

                let ztz = blas::gemm(schur.z().transpose(), schur.z(), Par::Seq).unwrap();
                let eye = Mat::<f64>::identity(k, k);
                let orth = blas::mat_sub(ztz.as_ref(), eye.as_ref()).unwrap();
                assert!(frobenius_norm(orth.as_ref()).unwrap() <= 1e-13 * (k as f64));

                for &ev in schur.eigenvalues() {
                    assert!((ev.re - lambda).abs() <= 1e-13);
                    assert!(ev.im.abs() <= 1e-13);
                }
                let reigs = real_eigenvalues(j_block.as_ref()).unwrap();
                assert_eq!(reigs.len(), k);
                for &ev in &reigs {
                    assert!((ev.re - lambda).abs() <= 1e-13);
                    assert!(ev.im.abs() <= 1e-13);
                }

                // (b) Orthogonally similarity-transformed defective block A = Q J_k(lambda) Q^T.
                let q = householder_orthogonal(k, 0x51a7_0000 + (k as u64) * 31 + lambda.to_bits());
                let qj = blas::gemm(q.as_ref(), j_block.as_ref(), Par::Seq).unwrap();
                let a = blas::gemm(qj.as_ref(), q.as_ref().transpose(), Par::Seq).unwrap();

                let schur_a = RealSchur::factor(a.as_ref()).unwrap();
                check_schur_structure(schur_a.t());
                let zta = blas::gemm(schur_a.z(), schur_a.t(), Par::Seq).unwrap();
                let recon_a = blas::gemm(zta.as_ref(), schur_a.z().transpose(), Par::Seq).unwrap();
                let diff_a = blas::mat_sub(a.as_ref(), recon_a.as_ref()).unwrap();
                let norm_a = frobenius_norm(a.as_ref()).unwrap().max(1.0);
                assert!(
                    frobenius_norm(diff_a.as_ref()).unwrap() <= 1e-12 * norm_a,
                    "similar Jordan J_{k}({lambda}) Schur backward error too large"
                );
                let ztza = blas::gemm(schur_a.z().transpose(), schur_a.z(), Par::Seq).unwrap();
                let orth_a = blas::mat_sub(ztza.as_ref(), eye.as_ref()).unwrap();
                assert!(frobenius_norm(orth_a.as_ref()).unwrap() <= 1e-12 * (k as f64));

                // Trace invariant: sum of eigenvalues equals k * lambda to high accuracy even
                // though individual defective eigenvalues perturb by O(eps^(1/k)).
                let trace_re: f64 = schur_a.eigenvalues().iter().map(|ev| ev.re).sum();
                let trace_im: f64 = schur_a.eigenvalues().iter().map(|ev| ev.im).sum();
                let expected_trace = (k as f64) * lambda;
                assert!(
                    (trace_re - expected_trace).abs() <= 1e-11 * expected_trace.abs().max(norm_a),
                    "Jordan J_{k}({lambda}) trace mismatch: got {trace_re}, expected {expected_trace}"
                );
                assert!(trace_im.abs() <= 1e-11 * norm_a);

                let puiseux_bound = 25.0 * f64::EPSILON.powf(1.0 / (k as f64)) * norm_a;
                for &ev in schur_a.eigenvalues() {
                    let dist = ((ev.re - lambda).powi(2) + ev.im.powi(2)).sqrt();
                    assert!(
                        dist <= puiseux_bound,
                        "Jordan J_{k}({lambda}) eigenvalue {ev} exceeded Puiseux bound {puiseux_bound:e}"
                    );
                }

                let reigs_a = real_eigenvalues(a.as_ref()).unwrap();
                assert_eq!(reigs_a.len(), k);
                let rtrace_re: f64 = reigs_a.iter().map(|ev| ev.re).sum();
                assert!(
                    (rtrace_re - expected_trace).abs() <= 1e-11 * expected_trace.abs().max(norm_a)
                );
                for &ev in &reigs_a {
                    let dist = ((ev.re - lambda).powi(2) + ev.im.powi(2)).sqrt();
                    assert!(dist <= puiseux_bound);
                }
            }
        }
    }

    #[test]
    fn dense_nonfinite_injection_and_destination_atomicity() {
        let bad_vals = [f64::NAN, f64::INFINITY, f64::NEG_INFINITY];
        let positions = [(0, 0), (2, 1), (3, 3)];
        let spd = Mat::<f64>::from_fn(4, 4, |i, j| if i == j { 6.0 } else { 0.5 });
        let sentinel = [13.5_f64, -7.25, 0.125, -44.0];
        let sentinel_bits: Vec<u64> = sentinel.iter().map(|v| v.to_bits()).collect();
        let mut ws = Workspace::new();

        let lu = Lu::factor(spd.as_ref()).unwrap();
        let elu = EquilibratedLu::factor(spd.as_ref()).unwrap();
        let chol = Cholesky::factor(spd.as_ref()).unwrap();
        let echol = EquilibratedCholesky::factor(spd.as_ref()).unwrap();
        let qr = ColPivQr::factor(spd.as_ref()).unwrap();
        let uqr = UnpivotedQr::factor(spd.as_ref()).unwrap();

        let mut packed_valid = [6.0, 0.5, 6.0, 0.5, 0.5, 6.0, 0.5, 0.5, 0.5, 6.0];
        cholesky_packed_lower_in_place(4, &mut packed_valid).unwrap();

        for &bad in &bad_vals {
            // Factor-level non-finite rejection at first, middle, last lower-triangle positions.
            for &(r, c) in &positions {
                let mut a = spd.clone();
                a[(r, c)] = bad;
                let ar = a.as_ref();
                let expected_idx = c * 4 + r;

                assert!(matches!(
                    Lu::factor(ar),
                    Err(Error::NonFiniteInput { index, .. }) if index == expected_idx
                ));
                assert!(matches!(
                    EquilibratedLu::factor(ar),
                    Err(Error::NonFiniteInput { index, .. }) if index == expected_idx
                ));
                assert!(matches!(
                    Cholesky::factor(ar),
                    Err(Error::NonFiniteInput { index, .. }) if index == expected_idx
                ));
                assert!(matches!(
                    EquilibratedCholesky::factor(ar),
                    Err(Error::NonFiniteInput { index, .. }) if index == expected_idx
                ));
                assert!(matches!(
                    ColPivQr::factor(ar),
                    Err(Error::NonFiniteInput { index, .. }) if index == expected_idx
                ));
                assert!(matches!(
                    UnpivotedQr::factor(ar),
                    Err(Error::NonFiniteInput { index, .. }) if index == expected_idx
                ));
                assert!(matches!(
                    SmallQr::factor(ar, 1e-12),
                    Err(Error::NonFiniteInput { index, .. }) if index == expected_idx
                ));
                assert!(matches!(
                    ThinSvd::factor_thin(ar),
                    Err(Error::NonFiniteInput { index, .. }) if index == expected_idx
                ));
                assert!(matches!(
                    SymEig::factor(ar),
                    Err(Error::NonFiniteInput { index, .. }) if index == expected_idx
                ));
                assert!(matches!(
                    GenSymEig::factor(ar, spd.as_ref()),
                    Err(Error::NonFiniteInput { index, .. }) if index == expected_idx
                ));
                assert!(matches!(
                    GenSymEig::factor(spd.as_ref(), ar),
                    Err(Error::NonFiniteInput { index, .. }) if index == expected_idx
                ));
                assert!(matches!(
                    RealSchur::factor(ar),
                    Err(Error::NonFiniteInput { index, .. }) if index == expected_idx
                ));
                assert!(matches!(
                    real_eigenvalues(ar),
                    Err(Error::NonFiniteInput { index, .. }) if index == expected_idx
                ));
            }

            // Packed Cholesky leaves buffer bitwise unchanged on NonFiniteInput.
            for pos in [0_usize, 5, 9] {
                let mut p = [6.0, 0.5, 6.0, 0.5, 0.5, 6.0, 0.5, 0.5, 0.5, 6.0];
                p[pos] = bad;
                let before: Vec<u64> = p.iter().map(|v| v.to_bits()).collect();
                let err = cholesky_packed_lower_in_place(4, &mut p).unwrap_err();
                assert!(matches!(err, Error::NonFiniteInput { index, .. } if index == pos));
                assert_slice_bits_eq(&p, &before, "cholesky_packed_lower_in_place");
            }

            // Solve-level non-finite RHS at first, middle, last leaves destination bitwise intact.
            for pos in [0_usize, 2, 3] {
                let mut rhs = [1.0_f64; 4];
                rhs[pos] = bad;
                let rhs_ref = ColRef::from_slice(&rhs);

                let mut out = sentinel;
                assert!(matches!(
                    lu.solve_into(rhs_ref, ColMut::from_slice_mut(&mut out)),
                    Err(Error::NonFiniteInput { index, .. }) if index == pos
                ));
                assert_slice_bits_eq(&out, &sentinel_bits, "Lu::solve_into");

                let mut out = sentinel;
                assert!(matches!(
                    elu.solve_into(rhs_ref, ColMut::from_slice_mut(&mut out)),
                    Err(Error::NonFiniteInput { index, .. }) if index == pos
                ));
                assert_slice_bits_eq(&out, &sentinel_bits, "EquilibratedLu::solve_into");

                let mut out = sentinel;
                assert!(matches!(
                    chol.solve_into(rhs_ref, ColMut::from_slice_mut(&mut out)),
                    Err(Error::NonFiniteInput { index, .. }) if index == pos
                ));
                assert_slice_bits_eq(&out, &sentinel_bits, "Cholesky::solve_into");

                let mut out = sentinel;
                assert!(matches!(
                    echol.solve_into(rhs_ref, ColMut::from_slice_mut(&mut out)),
                    Err(Error::NonFiniteInput { index, .. }) if index == pos
                ));
                assert_slice_bits_eq(&out, &sentinel_bits, "EquilibratedCholesky::solve_into");

                let mut out = sentinel;
                assert!(matches!(
                    qr.solve_ls_into(rhs_ref, ColMut::from_slice_mut(&mut out), &mut ws),
                    Err(Error::NonFiniteInput { index, .. }) if index == pos
                ));
                assert_slice_bits_eq(&out, &sentinel_bits, "ColPivQr::solve_ls_into");

                let mut out_toep = sentinel;
                assert!(matches!(
                    solve_symmetric_toeplitz_into(
                        &[6.0, 0.5, 0.25, 0.125],
                        &rhs,
                        &mut out_toep,
                        &mut ws,
                    ),
                    Err(Error::NonFiniteInput { index, .. }) if index == pos
                ));
                assert_slice_bits_eq(&out_toep, &sentinel_bits, "solve_symmetric_toeplitz_into");

                // trsv_packed_lower[_t]_in_place leaves rhs untouched on NonFiniteInput.
                let mut prhs = [1.0, 2.0, 3.0, 4.0];
                prhs[pos] = bad;
                let before: Vec<u64> = prhs.iter().map(|v| v.to_bits()).collect();
                assert!(matches!(
                    trsv_packed_lower_in_place(4, &packed_valid, &mut prhs),
                    Err(Error::NonFiniteInput { index, .. }) if index == pos
                ));
                assert_slice_bits_eq(&prhs, &before, "trsv_packed_lower_in_place");
                assert!(matches!(
                    trsv_packed_lower_t_in_place(4, &packed_valid, &mut prhs),
                    Err(Error::NonFiniteInput { index, .. }) if index == pos
                ));
                assert_slice_bits_eq(&prhs, &before, "trsv_packed_lower_t_in_place");

                // UnpivotedQr::apply_q_left_in_place leaves rhs untouched on NonFiniteInput.
                let mut qrhs = Mat::<f64>::from_fn(4, 2, |i, j| (i + j + 1) as f64);
                qrhs[(pos, 1)] = bad;
                let before_mat = mat_bits(qrhs.as_ref());
                assert!(matches!(
                    uqr.apply_q_left_in_place(qrhs.as_mut(), &mut ws),
                    Err(Error::NonFiniteInput { .. })
                ));
                assert_mat_bits_eq(qrhs.as_ref(), &before_mat, "apply_q_left_in_place");
            }
        }
    }

    #[test]
    fn dense_solvers_handle_signed_zero_entries_cleanly() {
        let a = Mat::<f64>::from_fn(4, 4, |i, j| if i == j { 4.0 } else { -0.0 });
        let rhs = Col::from_slice(&[8.0, -0.0, 12.0, -0.0]);

        let x_lu = Lu::factor(a.as_ref()).unwrap().solve(rhs.as_ref()).unwrap();
        let x_ch = Cholesky::factor(a.as_ref())
            .unwrap()
            .solve(rhs.as_ref())
            .unwrap();
        let x_qr = ColPivQr::factor(a.as_ref())
            .unwrap()
            .solve_ls(rhs.as_ref())
            .unwrap();
        for (i, &expected) in [2.0, 0.0, 3.0, 0.0].iter().enumerate() {
            assert!((x_lu[i] - expected).abs() <= 1e-15);
            assert!((x_ch[i] - expected).abs() <= 1e-15);
            assert!((x_qr[i] - expected).abs() <= 1e-15);
        }

        let uqr = UnpivotedQr::factor(a.as_ref()).unwrap();
        assert!(uqr.r_diag_abs().iter().all(|&d| (d - 4.0).abs() <= 1e-15));
        let svd = ThinSvd::factor_thin(a.as_ref()).unwrap();
        assert!(
            svd.singular_values()
                .iter()
                .all(|&s| (s - 4.0).abs() <= 1e-15)
        );
        let eig = SymEig::factor(a.as_ref()).unwrap();
        assert!(eig.eigenvalues().iter().all(|&e| (e - 4.0).abs() <= 1e-15));
        let schur = RealSchur::factor(a.as_ref()).unwrap();
        assert!(
            schur
                .eigenvalues()
                .iter()
                .all(|ev| (ev.re - 4.0).abs() <= 1e-15 && ev.im == 0.0)
        );
    }
}

#[cfg(feature = "sparse")]
mod sparse_boundaries {
    use linearspan::{
        BandedCholesky, CscMat, CsrMat, Error, SparseCholesky, Workspace, amd_order,
        solve_spd_cg_op_into, solve_spd_cg_op_unpreconditioned_into, spmm_csr_into, spmv_csc_into,
        spmv_csr_into, spmv_t_csc_into, spmv_t_csr_into,
    };

    use super::assert_slice_bits_eq;

    #[test]
    fn sparse_and_banded_empty_and_degenerate_shapes() {
        // BandedCholesky fails closed on empty bands.
        assert!(matches!(
            BandedCholesky::factor(&[]),
            Err(Error::InvalidInput { .. })
        ));
        assert!(matches!(
            BandedCholesky::factor(&[&[]]),
            Err(Error::InvalidInput { .. })
        ));

        // 1x1 BandedCholesky succeeds.
        let b1 = BandedCholesky::factor(&[&[9.0]]).unwrap();
        assert!((b1.solve(&[18.0]).unwrap()[0] - 2.0).abs() <= 1e-15);

        // SparseCholesky & amd_order succeed on 0x0 and 1x1.
        let csc0 = CscMat::zeros(0, 0).unwrap();
        let sp0 = SparseCholesky::factor(&csc0).unwrap();
        assert!(sp0.solve(&[]).unwrap().is_empty());
        let ord0 = amd_order(0, &[0], &[]).unwrap();
        assert!(ord0.perm().is_empty());

        let csc1 = CscMat::from_triplets(1, 1, &[(0, 0, 4.0)]).unwrap();
        let sp1 = SparseCholesky::factor(&csc1).unwrap();
        assert!((sp1.solve(&[12.0]).unwrap()[0] - 3.0).abs() <= 1e-15);
        let ord1 = amd_order(1, &[0, 1], &[0]).unwrap();
        assert_eq!(ord1.perm(), &[0]);

        // spmv_* and spmm_* across 0x0, 0x4, 4x0, 1x1, 1x4, 4x1.
        for (m, n) in [(0, 0), (0, 4), (4, 0), (1, 1), (1, 4), (4, 1)] {
            let csc = CscMat::zeros(m, n).unwrap();
            let csr = CsrMat::<f64>::zeros(m, n).unwrap();
            let x = vec![1.0_f64; n];
            let mut y = vec![f64::NAN; m];
            spmv_csc_into(csc.as_view(), &x, &mut y).unwrap();
            assert!(y.iter().all(|&v| v == 0.0));
            y.fill(f64::NAN);
            spmv_csr_into(csr.as_view(), &x, &mut y).unwrap();
            assert!(y.iter().all(|&v| v == 0.0));

            let xt = vec![1.0_f64; m];
            let mut yt = vec![f64::NAN; n];
            spmv_t_csc_into(csc.as_view(), &xt, &mut yt).unwrap();
            assert!(yt.iter().all(|&v| v == 0.0));
            yt.fill(f64::NAN);
            spmv_t_csr_into(csr.as_view(), &xt, &mut yt).unwrap();
            assert!(yt.iter().all(|&v| v == 0.0));

            let rhs = vec![1.0_f64; n * 2];
            let mut out = vec![f64::NAN; m * 2];
            spmm_csr_into(csr.as_view(), &rhs, 2, &mut out).unwrap();
            assert!(out.iter().all(|&v| v == 0.0));
        }

        // Matrix-free PCG on n = 0 and n = 1.
        let mut ws = Workspace::new();
        let it0 = solve_spd_cg_op_unpreconditioned_into(
            0,
            |_p, _ap| Ok(()),
            &[],
            &mut [],
            1e-12,
            10,
            &mut ws,
        )
        .unwrap();
        assert_eq!(it0, 0);

        let mut x1 = [0.0];
        let it1 = solve_spd_cg_op_into(
            1,
            |p, ap| {
                ap[0] = 5.0 * p[0];
                Ok(())
            },
            |r, z| {
                z[0] = 0.2 * r[0];
                Ok(())
            },
            &[15.0],
            &mut x1,
            1e-12,
            10,
            &mut ws,
        )
        .unwrap();
        assert!(it1 <= 2);
        assert!((x1[0] - 3.0).abs() <= 1e-14);
    }

    #[test]
    fn sparse_and_banded_nonfinite_injection_leaves_outputs_intact() {
        let bad_vals = [f64::NAN, f64::INFINITY, f64::NEG_INFINITY];
        let sentinel = [7.5_f64, -3.25, 19.0, -0.5];
        let sentinel_bits: Vec<u64> = sentinel.iter().map(|v| v.to_bits()).collect();
        let banded = BandedCholesky::factor(&[&[4.0, 4.0, 4.0, 4.0], &[-1.0, -1.0, -1.0]]).unwrap();
        let csc =
            CscMat::from_triplets(4, 4, &[(0, 0, 4.0), (1, 1, 4.0), (2, 2, 4.0), (3, 3, 4.0)])
                .unwrap();
        let csr = CsrMat::new(
            4,
            4,
            vec![0, 1, 2, 3, 4],
            vec![0, 1, 2, 3],
            vec![4.0, 4.0, 4.0, 4.0],
        )
        .unwrap();
        let mut ws = Workspace::new();

        for &bad in &bad_vals {
            for pos in [0_usize, 2, 3] {
                let mut bad_diag = [4.0, 4.0, 4.0, 4.0];
                bad_diag[pos] = bad;
                assert!(matches!(
                    BandedCholesky::factor(&[&bad_diag, &[-1.0, -1.0, -1.0]]),
                    Err(Error::NonFiniteInput { index, .. }) if index == pos
                ));

                let mut rhs = [1.0_f64; 4];
                rhs[pos] = bad;

                let mut out_b = sentinel;
                assert!(matches!(
                    banded.solve_into(&rhs, &mut out_b),
                    Err(Error::NonFiniteInput { index, .. }) if index == pos
                ));
                assert_slice_bits_eq(&out_b, &sentinel_bits, "BandedCholesky::solve_into");

                let mut out_csc = sentinel;
                assert!(matches!(
                    spmv_csc_into(csc.as_view(), &rhs, &mut out_csc),
                    Err(Error::NonFiniteInput { index, .. }) if index == pos
                ));
                assert_slice_bits_eq(&out_csc, &sentinel_bits, "spmv_csc_into");

                let mut out_csr = sentinel;
                assert!(matches!(
                    spmv_csr_into(csr.as_view(), &rhs, &mut out_csr),
                    Err(Error::NonFiniteInput { index, .. }) if index == pos
                ));
                assert_slice_bits_eq(&out_csr, &sentinel_bits, "spmv_csr_into");

                let mut out_pcg = sentinel;
                assert!(matches!(
                    solve_spd_cg_op_unpreconditioned_into(
                        4,
                        |p, ap| {
                            for i in 0..4 {
                                ap[i] = 4.0 * p[i];
                            }
                            Ok(())
                        },
                        &rhs,
                        &mut out_pcg,
                        1e-12,
                        10,
                        &mut ws,
                    ),
                    Err(Error::NonFiniteInput { index, .. }) if index == pos
                ));
                assert_slice_bits_eq(&out_pcg, &sentinel_bits, "solve_spd_cg_op_into");
            }
        }
    }
}
