//! BLIS-style salt/layout/stride sweeps, unread-triangle `NaN`/`±Inf` poisoning on
//! `trsv_*_in_place` and `trsm_*_in_place`, and padded `MatMut` sentinel preservation
//! (`codeberg_305`).
#![forbid(unsafe_code)]
#![allow(
    clippy::unwrap_used,
    reason = "integration test fixtures have statically valid shapes and finite inputs"
)]

use linearspan_blas::{
    gemm_into, gram_xtwx_into, gram_xtx_into, mat_add_into, mat_sub_into, syrk_into,
    syrk_plus_diag_into, trmm_lower_left_in_place, trmm_lower_left_into, trmm_lower_lower_in_place,
    trmm_lower_lower_into, trmm_lower_t_right_in_place, trmm_lower_t_right_into,
    trsm_lower_left_in_place, trsm_lower_t_left_in_place, trsm_lower_t_right_in_place,
    trsm_unit_lower_left_in_place, trsm_upper_left_in_place, trsm_upper_right_in_place,
    trsm_upper_t_left_in_place, trsv_lower_in_place, trsv_lower_t_in_place,
    trsv_unit_lower_in_place, trsv_upper_in_place, trsv_upper_t_in_place,
};
use linearspan_core::{Mat, MatMut, MatRef, Par, Workspace};

const SENTINEL_BITS: u64 = 0x7ff8_1234_5678_9abc;
const SALTS: [f64; 3] = [f64::NAN, f64::INFINITY, f64::NEG_INFINITY];
const ALPHA_BETA_PAIRS: [(f64, f64); 5] =
    [(0.0, 0.0), (0.0, 1.0), (1.0, 0.0), (-1.0, 0.0), (1.0, -0.5)];

#[derive(Clone, Copy, Debug)]
enum Order {
    C,
    F,
}

const ORDERS: [Order; 2] = [Order::C, Order::F];

/// Backing buffer for a matrix with optional leading/trailing guards and padded leading dimension.
struct MatrixStorage {
    data: Vec<f64>,
    offset: usize,
    nrows: usize,
    ncols: usize,
    row_stride: usize,
    col_stride: usize,
    padded: bool,
}

impl MatrixStorage {
    fn from_fn(
        nrows: usize,
        ncols: usize,
        order: Order,
        padded: bool,
        mut f: impl FnMut(usize, usize) -> f64,
    ) -> Self {
        let sentinel = f64::from_bits(SENTINEL_BITS);
        let pad = if padded { 3 } else { 0 };
        let guard = if padded { 2 } else { 0 };
        let (row_stride, col_stride, body_len) = match order {
            Order::C => {
                let ld = (ncols + pad).max(1);
                (ld, 1, nrows * ld)
            }
            Order::F => {
                let ld = (nrows + pad).max(1);
                (1, ld, ncols * ld)
            }
        };
        let total = body_len + 2 * guard;
        let mut data = vec![sentinel; total];
        for i in 0..nrows {
            for j in 0..ncols {
                data[guard + i * row_stride + j * col_stride] = f(i, j);
            }
        }
        Self {
            data,
            offset: guard,
            nrows,
            ncols,
            row_stride,
            col_stride,
            padded,
        }
    }

    fn as_ref(&self) -> MatRef<'_, f64> {
        MatRef::from_strided_slice(
            &self.data[self.offset..],
            self.nrows,
            self.ncols,
            self.row_stride,
            self.col_stride,
        )
        .unwrap()
    }

    fn as_mut(&mut self) -> MatMut<'_, f64> {
        MatMut::from_strided_slice_mut(
            &mut self.data[self.offset..],
            self.nrows,
            self.ncols,
            self.row_stride,
            self.col_stride,
        )
        .unwrap()
    }

    fn fill_active(&mut self, val: f64) {
        for i in 0..self.nrows {
            for j in 0..self.ncols {
                self.data[self.offset + i * self.row_stride + j * self.col_stride] = val;
            }
        }
    }

    fn assert_sentinels_intact(&self, ctx: &str) {
        if !self.padded {
            return;
        }
        let mut active = vec![false; self.data.len()];
        for i in 0..self.nrows {
            for j in 0..self.ncols {
                active[self.offset + i * self.row_stride + j * self.col_stride] = true;
            }
        }
        for (idx, (&val, &is_active)) in self.data.iter().zip(active.iter()).enumerate() {
            if !is_active {
                assert_eq!(
                    val.to_bits(),
                    SENTINEL_BITS,
                    "{ctx}: padding sentinel corrupted at raw index {idx} (got {:#018x})",
                    val.to_bits()
                );
            }
        }
    }
}

fn assert_mat_close(got: MatRef<'_, f64>, want: MatRef<'_, f64>, tol: f64, ctx: &str) {
    assert_eq!(got.shape(), want.shape(), "{ctx}: shape mismatch");
    for i in 0..got.nrows() {
        for j in 0..got.ncols() {
            let g = got[(i, j)];
            let w = want[(i, j)];
            assert!(
                g.is_finite(),
                "{ctx}: non-finite output at ({i}, {j}): {g:?}"
            );
            let scale = w.abs().max(1.0);
            assert!(
                (g - w).abs() <= tol * scale,
                "{ctx}: mismatch at ({i}, {j}): got={g:e} want={w:e} diff={:e}",
                (g - w).abs()
            );
        }
    }
}

fn assert_bitwise_symmetric(m: MatRef<'_, f64>, ctx: &str) {
    assert_eq!(m.nrows(), m.ncols(), "{ctx}: expected square matrix");
    for i in 0..m.nrows() {
        for j in 0..i {
            assert_eq!(
                m[(i, j)].to_bits(),
                m[(j, i)].to_bits(),
                "{ctx}: asymmetry at ({i}, {j}) vs ({j}, {i})"
            );
        }
    }
}

fn oracle_gemm(
    beta: f64,
    c0: MatRef<'_, f64>,
    alpha: f64,
    a: MatRef<'_, f64>,
    b: MatRef<'_, f64>,
) -> Mat<f64> {
    let m = a.nrows();
    let k = a.ncols();
    let n = b.ncols();
    Mat::from_fn(m, n, |i, j| {
        let mut sum = 0.0;
        if alpha != 0.0 {
            for p in 0..k {
                sum += a[(i, p)] * b[(p, j)];
            }
        }
        let base = if beta == 0.0 { 0.0 } else { beta * c0[(i, j)] };
        base + alpha * sum
    })
}

fn entry_val(i: usize, j: usize, seed: usize) -> f64 {
    let v = ((i * 17 + j * 31 + seed * 7 + 3) % 29) as f64 - 14.0;
    v * 0.125
}

fn make_lower_tri(n: usize, seed: usize, poison_upper: bool, poison_diag: bool) -> Mat<f64> {
    Mat::from_fn(n, n, |i, j| {
        if i < j {
            if poison_upper {
                SALTS[(i + j) % SALTS.len()]
            } else {
                0.0
            }
        } else if i == j {
            if poison_diag {
                SALTS[i % SALTS.len()]
            } else {
                3.0 + ((i + seed) % 5) as f64 * 0.25
            }
        } else {
            (((i * 5 + j * 11 + seed) % 13) as f64 - 6.0) * 0.02
        }
    })
}

fn make_upper_tri(n: usize, seed: usize, poison_lower: bool) -> Mat<f64> {
    Mat::from_fn(n, n, |i, j| {
        if i > j {
            if poison_lower {
                SALTS[(i + j) % SALTS.len()]
            } else {
                0.0
            }
        } else if i == j {
            3.25 + ((i + seed) % 5) as f64 * 0.25
        } else {
            (((i * 7 + j * 3 + seed) % 13) as f64 - 6.0) * 0.02
        }
    })
}

#[test]
fn blis_salt_sweep_gemm_all_eight_layouts_strides_and_empty_k() {
    let mut ws = Workspace::new();
    let shapes = [(5, 7, 6), (19, 17, 21), (5, 0, 6), (0, 0, 0)];

    for &(m, k, n) in &shapes {
        let a_ref = Mat::from_fn(m, k, |i, j| entry_val(i, j, 1));
        let b_ref = Mat::from_fn(k, n, |i, j| entry_val(i, j, 2));
        let c_init = Mat::from_fn(m, n, |i, j| entry_val(i, j, 3));

        for &oa in &ORDERS {
            for &ob in &ORDERS {
                for &oc in &ORDERS {
                    for padded in [false, true] {
                        let a_buf = MatrixStorage::from_fn(m, k, oa, padded, |i, j| a_ref[(i, j)]);
                        let b_buf = MatrixStorage::from_fn(k, n, ob, padded, |i, j| b_ref[(i, j)]);

                        for &(alpha, beta) in &ALPHA_BETA_PAIRS {
                            let want = oracle_gemm(
                                beta,
                                c_init.as_ref(),
                                alpha,
                                a_ref.as_ref(),
                                b_ref.as_ref(),
                            );
                            let salt_list: &[Option<f64>] = if beta == 0.0 {
                                &[Some(SALTS[0]), Some(SALTS[1]), Some(SALTS[2])]
                            } else {
                                &[None]
                            };
                            for &salt in salt_list {
                                let mut c_buf = MatrixStorage::from_fn(m, n, oc, padded, |i, j| {
                                    salt.unwrap_or(c_init[(i, j)])
                                });
                                gemm_into(
                                    beta,
                                    c_buf.as_mut(),
                                    alpha,
                                    a_buf.as_ref(),
                                    b_buf.as_ref(),
                                    Par::Seq,
                                    &mut ws,
                                )
                                .unwrap();
                                let ctx = format!(
                                    "gemm ({m}x{k}x{n}) {oa:?}{ob:?}{oc:?} padded={padded} \
                                     alpha={alpha} beta={beta} salt={salt:?}"
                                );
                                assert_mat_close(c_buf.as_ref(), want.as_ref(), 1e-12, &ctx);
                                c_buf.assert_sentinels_intact(&ctx);
                            }
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn blis_salt_sweep_syrk_gram_and_syrk_plus_diag() {
    let mut ws = Workspace::new();
    let shapes = [(6, 7), (19, 21), (6, 0)];

    for &(n, k) in &shapes {
        let a_ref = Mat::from_fn(n, k, |i, j| entry_val(i, j, 4));
        let x_ref = Mat::from_fn(k, n, |i, j| entry_val(i, j, 5));
        let c_init = Mat::from_fn(n, n, |i, j| {
            let lo = i.min(j);
            let hi = i.max(j);
            entry_val(lo, hi, 6)
        });
        let diag: Vec<f64> = (0..n).map(|i| 0.5 + (i as f64) * 0.25).collect();
        let weights: Vec<f64> = (0..k).map(|i| ((i % 7) as f64 - 3.0) * 0.35).collect();

        for &oa in &ORDERS {
            for &oc in &ORDERS {
                for padded in [false, true] {
                    // 1. syrk_into
                    let a_buf = MatrixStorage::from_fn(n, k, oa, padded, |i, j| a_ref[(i, j)]);
                    for &(alpha, beta) in &ALPHA_BETA_PAIRS {
                        let want = oracle_gemm(
                            beta,
                            c_init.as_ref(),
                            alpha,
                            a_ref.as_ref(),
                            a_ref.as_ref().transpose(),
                        );
                        let salt_list: &[Option<f64>] = if beta == 0.0 {
                            &[Some(SALTS[0]), Some(SALTS[1]), Some(SALTS[2])]
                        } else {
                            &[None]
                        };
                        for &salt in salt_list {
                            let mut c_buf = MatrixStorage::from_fn(n, n, oc, padded, |i, j| {
                                if let Some(s) = salt {
                                    s
                                } else if i < j {
                                    // Unread strict upper triangle when beta != 0.0.
                                    SALTS[(i + j) % SALTS.len()]
                                } else {
                                    c_init[(i, j)]
                                }
                            });
                            syrk_into(
                                beta,
                                c_buf.as_mut(),
                                alpha,
                                a_buf.as_ref(),
                                Par::Seq,
                                &mut ws,
                            )
                            .unwrap();
                            let ctx = format!(
                                "syrk ({n}x{k}) {oa:?}{oc:?} padded={padded} \
                                 alpha={alpha} beta={beta} salt={salt:?}"
                            );
                            assert_mat_close(c_buf.as_ref(), want.as_ref(), 1e-12, &ctx);
                            assert_bitwise_symmetric(c_buf.as_ref(), &ctx);
                            c_buf.assert_sentinels_intact(&ctx);
                        }
                    }

                    // 2. syrk_plus_diag_into (always overwrites destination)
                    let x_buf = MatrixStorage::from_fn(k, n, oa, padded, |i, j| x_ref[(i, j)]);
                    for &scale in &[0.0, 1.0, -1.0, 0.5] {
                        let mut want = oracle_gemm(
                            0.0,
                            c_init.as_ref(),
                            scale,
                            x_ref.as_ref().transpose(),
                            x_ref.as_ref(),
                        );
                        for (i, &di) in diag.iter().enumerate() {
                            want[(i, i)] += di;
                        }
                        for &salt in &SALTS {
                            let mut out = MatrixStorage::from_fn(n, n, oc, padded, |_, _| salt);
                            syrk_plus_diag_into(
                                out.as_mut(),
                                &diag,
                                scale,
                                x_buf.as_ref(),
                                Par::Seq,
                                &mut ws,
                            )
                            .unwrap();
                            let ctx = format!(
                                "syrk_plus_diag ({k}x{n}) {oa:?}{oc:?} padded={padded} \
                                 scale={scale} salt={salt:?}"
                            );
                            assert_mat_close(out.as_ref(), want.as_ref(), 1e-12, &ctx);
                            assert_bitwise_symmetric(out.as_ref(), &ctx);
                            out.assert_sentinels_intact(&ctx);
                        }
                    }

                    // 3. gram_xtx_into
                    let want_xtx = oracle_gemm(
                        0.0,
                        c_init.as_ref(),
                        1.0,
                        x_ref.as_ref().transpose(),
                        x_ref.as_ref(),
                    );
                    for &salt in &SALTS {
                        let mut out = MatrixStorage::from_fn(n, n, oc, padded, |_, _| salt);
                        gram_xtx_into(out.as_mut(), x_buf.as_ref(), Par::Seq, &mut ws).unwrap();
                        let ctx = format!(
                            "gram_xtx ({k}x{n}) {oa:?}{oc:?} padded={padded} salt={salt:?}"
                        );
                        assert_mat_close(out.as_ref(), want_xtx.as_ref(), 1e-12, &ctx);
                        assert_bitwise_symmetric(out.as_ref(), &ctx);
                        out.assert_sentinels_intact(&ctx);
                    }

                    // 4. gram_xtwx_into
                    let wx_ref = Mat::from_fn(k, n, |i, j| weights[i] * x_ref[(i, j)]);
                    let want_xtwx = oracle_gemm(
                        0.0,
                        c_init.as_ref(),
                        1.0,
                        x_ref.as_ref().transpose(),
                        wx_ref.as_ref(),
                    );
                    for &salt in &SALTS {
                        let mut out = MatrixStorage::from_fn(n, n, oc, padded, |_, _| salt);
                        gram_xtwx_into(out.as_mut(), x_buf.as_ref(), &weights, Par::Seq, &mut ws)
                            .unwrap();
                        let ctx = format!(
                            "gram_xtwx ({k}x{n}) {oa:?}{oc:?} padded={padded} salt={salt:?}"
                        );
                        assert_mat_close(out.as_ref(), want_xtwx.as_ref(), 1e-12, &ctx);
                        assert_bitwise_symmetric(out.as_ref(), &ctx);
                        out.assert_sentinels_intact(&ctx);
                    }
                }
            }
        }
    }
}

#[test]
fn blis_salt_sweep_trmm_lower_all_layouts_strides_and_empty_dims() {
    let mut ws = Workspace::new();
    // Covers unblocked (<= 16), multi-level recursive (> TRMM_NB = 16, incl. N-1/N+1), and empty dimensions.
    let shapes: &[(usize, usize)] = if cfg!(miri) {
        &[(5, 6), (35, 7), (5, 0), (0, 5), (0, 0)]
    } else {
        &[(5, 6), (36, 7), (65, 19), (5, 0), (0, 5), (0, 0)]
    };

    for &(m, n) in shapes {
        let l_left_clean = make_lower_tri(m, 1, false, false);
        let l_left_poison = make_lower_tri(m, 1, true, false);
        let l_right_clean = make_lower_tri(n, 2, false, false);
        let l_right_poison = make_lower_tri(n, 2, true, false);
        let l2_clean = make_lower_tri(m, 3, false, false);
        let l2_poison = make_lower_tri(m, 3, true, false);
        let z_ref = Mat::from_fn(m, n, |i, j| entry_val(i, j, 9));
        let dummy_mn = Mat::zeros(m, n);
        let dummy_mm = Mat::zeros(m, m);

        let want_left = oracle_gemm(
            0.0,
            dummy_mn.as_ref(),
            1.0,
            l_left_clean.as_ref(),
            z_ref.as_ref(),
        );
        let want_right = oracle_gemm(
            0.0,
            dummy_mn.as_ref(),
            1.0,
            z_ref.as_ref(),
            l_right_clean.as_ref().transpose(),
        );
        let want_ll = oracle_gemm(
            0.0,
            dummy_mm.as_ref(),
            1.0,
            l_left_clean.as_ref(),
            l2_clean.as_ref(),
        );

        for &ol in &ORDERS {
            for &oz in &ORDERS {
                for &oo in &ORDERS {
                    for padded in [false, true] {
                        let l_buf =
                            MatrixStorage::from_fn(m, m, ol, padded, |i, j| l_left_poison[(i, j)]);
                        let lr_buf =
                            MatrixStorage::from_fn(n, n, ol, padded, |i, j| l_right_poison[(i, j)]);
                        let l2_buf =
                            MatrixStorage::from_fn(m, m, oz, padded, |i, j| l2_poison[(i, j)]);
                        let z_buf = MatrixStorage::from_fn(m, n, oz, padded, |i, j| z_ref[(i, j)]);

                        for &salt in &SALTS {
                            let mut out_mn = MatrixStorage::from_fn(m, n, oo, padded, |_, _| salt);
                            trmm_lower_left_into(
                                out_mn.as_mut(),
                                l_buf.as_ref(),
                                z_buf.as_ref(),
                                Par::Seq,
                                &mut ws,
                            )
                            .unwrap();
                            let ctx = format!(
                                "trmm_lower_left_into ({m}x{n}) {ol:?}{oz:?}{oo:?} padded={padded}"
                            );
                            assert_mat_close(out_mn.as_ref(), want_left.as_ref(), 1e-12, &ctx);
                            out_mn.assert_sentinels_intact(&ctx);

                            out_mn.fill_active(salt);
                            trmm_lower_t_right_into(
                                out_mn.as_mut(),
                                z_buf.as_ref(),
                                lr_buf.as_ref(),
                                Par::Seq,
                                &mut ws,
                            )
                            .unwrap();
                            let ctx = format!(
                                "trmm_lower_t_right_into ({m}x{n}) {ol:?}{oz:?}{oo:?} padded={padded}"
                            );
                            assert_mat_close(out_mn.as_ref(), want_right.as_ref(), 1e-12, &ctx);
                            out_mn.assert_sentinels_intact(&ctx);

                            let mut out_mm = MatrixStorage::from_fn(m, m, oo, padded, |_, _| salt);
                            trmm_lower_lower_into(
                                out_mm.as_mut(),
                                l_buf.as_ref(),
                                l2_buf.as_ref(),
                                Par::Seq,
                                &mut ws,
                            )
                            .unwrap();
                            let ctx = format!(
                                "trmm_lower_lower_into ({m}x{m}) {ol:?}{oz:?}{oo:?} padded={padded}"
                            );
                            assert_mat_close(out_mm.as_ref(), want_ll.as_ref(), 1e-12, &ctx);
                            out_mm.assert_sentinels_intact(&ctx);
                        }
                    }
                }
            }
        }

        // In-place TRMM variants across all 4 layout pairs × padded sentinel preservation.
        for &ol in &ORDERS {
            for &oz in &ORDERS {
                for padded in [false, true] {
                    let l_buf =
                        MatrixStorage::from_fn(m, m, ol, padded, |i, j| l_left_poison[(i, j)]);
                    let lr_buf =
                        MatrixStorage::from_fn(n, n, ol, padded, |i, j| l_right_poison[(i, j)]);

                    let mut z_ip = MatrixStorage::from_fn(m, n, oz, padded, |i, j| z_ref[(i, j)]);
                    trmm_lower_left_in_place(l_buf.as_ref(), z_ip.as_mut(), Par::Seq, &mut ws)
                        .unwrap();
                    let ctx =
                        format!("trmm_lower_left_in_place ({m}x{n}) {ol:?}{oz:?} padded={padded}");
                    assert_mat_close(z_ip.as_ref(), want_left.as_ref(), 1e-12, &ctx);
                    z_ip.assert_sentinels_intact(&ctx);

                    let mut zr_ip = MatrixStorage::from_fn(m, n, oz, padded, |i, j| z_ref[(i, j)]);
                    trmm_lower_t_right_in_place(lr_buf.as_ref(), zr_ip.as_mut(), Par::Seq, &mut ws)
                        .unwrap();
                    let ctx = format!(
                        "trmm_lower_t_right_in_place ({m}x{n}) {ol:?}{oz:?} padded={padded}"
                    );
                    assert_mat_close(zr_ip.as_ref(), want_right.as_ref(), 1e-12, &ctx);
                    zr_ip.assert_sentinels_intact(&ctx);

                    let mut l2_ip =
                        MatrixStorage::from_fn(m, m, oz, padded, |i, j| l2_poison[(i, j)]);
                    trmm_lower_lower_in_place(l_buf.as_ref(), l2_ip.as_mut(), Par::Seq, &mut ws)
                        .unwrap();
                    let ctx =
                        format!("trmm_lower_lower_in_place ({m}x{m}) {ol:?}{oz:?} padded={padded}");
                    assert_mat_close(l2_ip.as_ref(), want_ll.as_ref(), 1e-12, &ctx);
                    l2_ip.assert_sentinels_intact(&ctx);
                }
            }
        }
    }
}

#[test]
fn trsv_ignores_unread_triangle_nan_and_infinities() {
    for n in [1, 7, 17] {
        let l_clean = make_lower_tri(n, 11, false, false);
        let l_poison = make_lower_tri(n, 11, true, false);
        let l_unit_poison = make_lower_tri(n, 11, true, true);
        let u_clean = make_upper_tri(n, 12, false);
        let u_poison = make_upper_tri(n, 12, true);
        let b: Vec<f64> = (0..n)
            .map(|i| 0.5 + ((i * 7 + 1) % 11) as f64 * 0.2)
            .collect();

        for &order in &ORDERS {
            for padded in [false, true] {
                let lc = MatrixStorage::from_fn(n, n, order, padded, |i, j| l_clean[(i, j)]);
                let lp = MatrixStorage::from_fn(n, n, order, padded, |i, j| l_poison[(i, j)]);
                let lup = MatrixStorage::from_fn(n, n, order, padded, |i, j| l_unit_poison[(i, j)]);
                let uc = MatrixStorage::from_fn(n, n, order, padded, |i, j| u_clean[(i, j)]);
                let up = MatrixStorage::from_fn(n, n, order, padded, |i, j| u_poison[(i, j)]);

                // trsv_lower_in_place
                let mut x_clean = b.clone();
                let mut x_poison = b.clone();
                trsv_lower_in_place(lc.as_ref(), &mut x_clean).unwrap();
                trsv_lower_in_place(lp.as_ref(), &mut x_poison).unwrap();
                assert_eq!(
                    x_poison.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    x_clean.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    "trsv_lower n={n} {order:?} padded={padded}"
                );

                // trsv_unit_lower_in_place (diagonal + upper both poisoned)
                let mut x_clean = b.clone();
                let mut x_poison = b.clone();
                trsv_unit_lower_in_place(lc.as_ref(), &mut x_clean).unwrap();
                trsv_unit_lower_in_place(lup.as_ref(), &mut x_poison).unwrap();
                assert_eq!(
                    x_poison.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    x_clean.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    "trsv_unit_lower n={n} {order:?} padded={padded}"
                );

                // trsv_lower_t_in_place
                let mut x_clean = b.clone();
                let mut x_poison = b.clone();
                trsv_lower_t_in_place(lc.as_ref(), &mut x_clean).unwrap();
                trsv_lower_t_in_place(lp.as_ref(), &mut x_poison).unwrap();
                assert_eq!(
                    x_poison.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    x_clean.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    "trsv_lower_t n={n} {order:?} padded={padded}"
                );

                // trsv_upper_in_place
                let mut x_clean = b.clone();
                let mut x_poison = b.clone();
                trsv_upper_in_place(uc.as_ref(), &mut x_clean).unwrap();
                trsv_upper_in_place(up.as_ref(), &mut x_poison).unwrap();
                assert_eq!(
                    x_poison.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    x_clean.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    "trsv_upper n={n} {order:?} padded={padded}"
                );

                // trsv_upper_t_in_place
                let mut x_clean = b.clone();
                let mut x_poison = b.clone();
                trsv_upper_t_in_place(uc.as_ref(), &mut x_clean).unwrap();
                trsv_upper_t_in_place(up.as_ref(), &mut x_poison).unwrap();
                assert_eq!(
                    x_poison.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    x_clean.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    "trsv_upper_t n={n} {order:?} padded={padded}"
                );
            }
        }
    }
}

fn check_trsm_case(
    label: &str,
    orders: (Order, Order),
    mats: (MatRef<'_, f64>, MatRef<'_, f64>),
    b_src: MatRef<'_, f64>,
    ws: &mut Workspace,
    solve: impl Fn(MatRef<'_, f64>, MatMut<'_, f64>, Par, &mut Workspace) -> linearspan_core::Result<()>,
) {
    let (ot, ob) = orders;
    let (t_clean, t_poison) = mats;
    let (nrows, ncols) = b_src.shape();
    let mut x_clean = MatrixStorage::from_fn(nrows, ncols, ob, true, |i, j| b_src[(i, j)]);
    let mut x_poison = MatrixStorage::from_fn(nrows, ncols, ob, true, |i, j| b_src[(i, j)]);
    solve(t_clean, x_clean.as_mut(), Par::Seq, ws).unwrap();
    solve(t_poison, x_poison.as_mut(), Par::Seq, ws).unwrap();
    let ctx = format!("{label} ({nrows}x{ncols}) {ot:?}{ob:?}");
    for i in 0..nrows {
        for j in 0..ncols {
            assert_eq!(
                x_poison.as_ref()[(i, j)].to_bits(),
                x_clean.as_ref()[(i, j)].to_bits(),
                "{ctx}: mismatch at ({i}, {j})"
            );
        }
    }
    x_poison.assert_sentinels_intact(&ctx);
}

#[test]
fn trsm_ignores_unread_triangle_nan_and_infinities_and_preserves_sentinels() {
    let mut ws = Workspace::new();
    // Covers unblocked (7), blocked > TRSM_NB=32 (40), > TRSM_PANEL_MAX=64 (68), and multi-level
    // recursive N-1 / N+1 boundaries (127, 129) across all 4 layout pairs.
    let cases: &[(usize, usize)] = if cfg!(miri) {
        &[(7, 5), (35, 9)]
    } else {
        &[(7, 5), (40, 10), (68, 6), (127, 19), (129, 35)]
    };

    for &(n, nrhs) in cases {
        let l_clean = make_lower_tri(n, 21, false, false);
        let l_poison = make_lower_tri(n, 21, true, false);
        let l_unit_poison = make_lower_tri(n, 21, true, true);
        let u_clean = make_upper_tri(n, 22, false);
        let u_poison = make_upper_tri(n, 22, true);
        let b_left = Mat::from_fn(n, nrhs, |i, j| entry_val(i, j, 23));
        let b_right = Mat::from_fn(nrhs, n, |i, j| entry_val(i, j, 24));

        for &ot in &ORDERS {
            for &ob in &ORDERS {
                let lc = MatrixStorage::from_fn(n, n, ot, true, |i, j| l_clean[(i, j)]);
                let lp = MatrixStorage::from_fn(n, n, ot, true, |i, j| l_poison[(i, j)]);
                let lup = MatrixStorage::from_fn(n, n, ot, true, |i, j| l_unit_poison[(i, j)]);
                let uc = MatrixStorage::from_fn(n, n, ot, true, |i, j| u_clean[(i, j)]);
                let up = MatrixStorage::from_fn(n, n, ot, true, |i, j| u_poison[(i, j)]);

                check_trsm_case(
                    "trsm_lower_left",
                    (ot, ob),
                    (lc.as_ref(), lp.as_ref()),
                    b_left.as_ref(),
                    &mut ws,
                    trsm_lower_left_in_place,
                );
                check_trsm_case(
                    "trsm_unit_lower_left",
                    (ot, ob),
                    (lc.as_ref(), lup.as_ref()),
                    b_left.as_ref(),
                    &mut ws,
                    trsm_unit_lower_left_in_place,
                );
                check_trsm_case(
                    "trsm_lower_t_left",
                    (ot, ob),
                    (lc.as_ref(), lp.as_ref()),
                    b_left.as_ref(),
                    &mut ws,
                    trsm_lower_t_left_in_place,
                );
                check_trsm_case(
                    "trsm_upper_left",
                    (ot, ob),
                    (uc.as_ref(), up.as_ref()),
                    b_left.as_ref(),
                    &mut ws,
                    trsm_upper_left_in_place,
                );
                check_trsm_case(
                    "trsm_upper_t_left",
                    (ot, ob),
                    (uc.as_ref(), up.as_ref()),
                    b_left.as_ref(),
                    &mut ws,
                    trsm_upper_t_left_in_place,
                );
                check_trsm_case(
                    "trsm_lower_t_right",
                    (ot, ob),
                    (lc.as_ref(), lp.as_ref()),
                    b_right.as_ref(),
                    &mut ws,
                    trsm_lower_t_right_in_place,
                );
                check_trsm_case(
                    "trsm_upper_right",
                    (ot, ob),
                    (uc.as_ref(), up.as_ref()),
                    b_right.as_ref(),
                    &mut ws,
                    trsm_upper_right_in_place,
                );
            }
        }
    }
}

#[test]
fn padded_matmut_sentinel_preservation_mat_add_and_mat_sub() {
    for &(m, n) in &[(5, 7), (17, 13), (1, 1), (4, 0), (0, 4)] {
        let a_ref = Mat::from_fn(m, n, |i, j| entry_val(i, j, 31));
        let b_ref = Mat::from_fn(m, n, |i, j| entry_val(i, j, 32));
        let want_add = Mat::from_fn(m, n, |i, j| a_ref[(i, j)] + b_ref[(i, j)]);
        let want_sub = Mat::from_fn(m, n, |i, j| a_ref[(i, j)] - b_ref[(i, j)]);

        for &oa in &ORDERS {
            for &ob in &ORDERS {
                for &oc in &ORDERS {
                    let a_buf = MatrixStorage::from_fn(m, n, oa, true, |i, j| a_ref[(i, j)]);
                    let b_buf = MatrixStorage::from_fn(m, n, ob, true, |i, j| b_ref[(i, j)]);

                    for &salt in &SALTS {
                        let mut out_add = MatrixStorage::from_fn(m, n, oc, true, |_, _| salt);
                        mat_add_into(out_add.as_mut(), a_buf.as_ref(), b_buf.as_ref()).unwrap();
                        let ctx = format!("mat_add_into ({m}x{n}) {oa:?}{ob:?}{oc:?}");
                        assert_mat_close(out_add.as_ref(), want_add.as_ref(), 0.0, &ctx);
                        out_add.assert_sentinels_intact(&ctx);

                        let mut out_sub = MatrixStorage::from_fn(m, n, oc, true, |_, _| salt);
                        mat_sub_into(out_sub.as_mut(), a_buf.as_ref(), b_buf.as_ref()).unwrap();
                        let ctx = format!("mat_sub_into ({m}x{n}) {oa:?}{ob:?}{oc:?}");
                        assert_mat_close(out_sub.as_ref(), want_sub.as_ref(), 0.0, &ctx);
                        out_sub.assert_sentinels_intact(&ctx);
                    }
                }
            }
        }
    }
}
