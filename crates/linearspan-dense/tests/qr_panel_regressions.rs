//! Regression tests for `ColPivQr` tall-panel cliff (`p == QR_NB = 48` & neighbors), `-0.0` and
//! exact-zero dot preservation, rank-deficient and equilibrated designs, and `0`-ULP `1T == 4T`
//! determinism (#38 item 2).
#![forbid(unsafe_code)]

use linearspan_blas::{axpy, blas1::ordered_dot, gemv, householder_reflector};
use linearspan_core::{Col, Mat, MatRef, Par, l2_norm};
use linearspan_dense::ColPivQr;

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

#[allow(clippy::unwrap_used, reason = "Test reference oracle helper.")]
fn reference_individual_qr(a: MatRef<'_, f64>) -> Mat<f64> {
    let (m, p) = a.shape();
    let mut r = a.to_owned_mat();
    let flat = r.try_as_col_major_slice_mut().unwrap();
    for j in 0..p {
        let (left, right) = flat.split_at_mut((j + 1) * m);
        let pivot = &mut left[j * m + j..];
        let (beta, tau) = householder_reflector(pivot);
        if tau != 0.0 {
            let v_tail = &pivot[1..];
            for col in right.chunks_exact_mut(m) {
                let x = &mut col[j..];
                let dot_tail = ordered_dot(v_tail, &x[1..]).unwrap();
                let coeff = tau * (x[0] + dot_tail);
                x[0] -= coeff;
                if !v_tail.is_empty() {
                    axpy(-coeff, v_tail, &mut x[1..]).unwrap();
                }
            }
        }
        pivot[0] = beta;
    }
    r
}

#[test]
fn colpiv_qr_neighbor_panel_shapes_zero_ulp_parity_and_determinism() {
    for &m in &[3999_usize, 4000, 4096] {
        for &p in &[23_usize, 24, 25, 47, 48, 49] {
            // Mix dense entries, `-0.0`, and an orthogonal-like exact-zero dot column (`j == 5`).
            let a = Mat::from_fn(m, p, |i, j| {
                if j == 5 {
                    if i == j {
                        12.0
                    } else if i % 7 == 0 {
                        -0.0
                    } else {
                        0.0
                    }
                } else if (i + j) % 13 == 0 {
                    -0.0
                } else {
                    let v = (((i * 73 + j * 19 + i * j * 7) % 251) as f64 - 125.0) / 1024.0;
                    if i == j { v + 12.0 } else { v }
                }
            });

            let seq = ColPivQr::factor_with_par(a.as_ref(), Par::Seq).unwrap();
            let par4 = ColPivQr::factor_with_par(a.as_ref(), Par::Threads(4)).unwrap();
            assert_eq!(seq.rank(), p, "m={m} p={p}");
            assert_eq!(par4.rank(), p, "m={m} p={p}");
            assert_eq!(seq.pivot_order(), par4.pivot_order(), "m={m} p={p}");
            assert_eq!(
                seq.tolerance().to_bits(),
                par4.tolerance().to_bits(),
                "m={m} p={p}"
            );
            assert_mat_bits_eq(
                seq.r_factor(),
                par4.r_factor(),
                &format!("R 1T==4T {m}x{p}"),
            );

            // For direct unblocked widths (`p <= 8` on tall L2-exceeding panels `m*p >= 32_768`,
            // else `p <= DIRECT_PANEL_MAX = 24`), R matches sequential individual reflectors
            // bit-for-bit (`0`-ULP); above that, compact-WY blocked updates remain backward-stable
            // against the individual reflector oracle.
            let ref_qr = reference_individual_qr(a.as_ref());
            let direct_limit = if m.saturating_mul(p) >= 32_768 {
                8
            } else if cfg!(miri) {
                16
            } else {
                24
            };
            if p <= direct_limit {
                for j in 0..p {
                    for i in 0..=j {
                        assert_eq!(
                            seq.r_factor()[(i, j)].to_bits(),
                            ref_qr[(i, j)].to_bits(),
                            "individual reflector 0-ULP mismatch at ({i}, {j}) for {m}x{p}"
                        );
                    }
                }
            } else {
                for j in 0..p {
                    for i in 0..=j {
                        let got = seq.r_factor()[(i, j)];
                        let want = ref_qr[(i, j)];
                        assert!(
                            (got - want).abs() <= 1e-12 * (1.0 + want.abs()),
                            "compact-WY R mismatch at ({i}, {j}) for {m}x{p}: {got:e} vs {want:e}"
                        );
                    }
                }
            }

            // Verify LS solve accuracy on `1T` and `4T`.
            let beta_true = Col::from_fn(p, |j| ((j as f64) * 0.29 + 0.1).sin());
            let y = gemv(a.as_ref(), beta_true.as_slice()).unwrap();
            let sol_seq = seq.solve_ls(y.as_ref()).unwrap();
            let sol_par = par4.solve_ls(y.as_ref()).unwrap();
            for j in 0..p {
                assert_eq!(
                    sol_seq[j].to_bits(),
                    sol_par[j].to_bits(),
                    "solve_ls 1T==4T {m}x{p} col={j}"
                );
            }
            let diff: Vec<f64> = sol_seq
                .as_slice()
                .iter()
                .zip(beta_true.as_slice().iter())
                .map(|(a, b)| a - b)
                .collect();
            assert!(
                l2_norm(&diff) <= 1e-12 * l2_norm(beta_true.as_slice()),
                "LS accuracy failed for {m}x{p}: {:e}",
                l2_norm(&diff)
            );
        }
    }
}

#[test]
fn colpiv_qr_neighbor_shapes_rank_deficient_and_equilibrated() {
    for &(m, p) in &[(3999_usize, 48_usize), (4000, 48), (4096, 49)] {
        // Rank-deficient: column `p - 1` is `2 * col 0 - 0.5 * col 1`, column `p / 2` is `-0.0`.
        let a_def = Mat::from_fn(m, p, |i, j| {
            let base = |col: usize| {
                let v = (((i * 37 + col * 41 + 11) % 199) as f64 - 99.0) / 512.0;
                if i == col { v + 6.0 } else { v }
            };
            if j == p / 2 {
                -0.0
            } else if j == p - 1 {
                2.0 * base(0) - 0.5 * base(1)
            } else {
                base(j)
            }
        });
        let seq = ColPivQr::factor_with_par(a_def.as_ref(), Par::Seq).unwrap();
        let par4 = ColPivQr::factor_with_par(a_def.as_ref(), Par::Threads(4)).unwrap();
        assert_eq!(seq.rank(), p - 2, "rank-def {m}x{p}");
        assert_eq!(par4.rank(), p - 2, "rank-def {m}x{p}");
        assert_eq!(seq.pivot_order(), par4.pivot_order());
        assert_mat_bits_eq(
            seq.r_factor(),
            par4.r_factor(),
            &format!("rank-def R 1T==4T {m}x{p}"),
        );

        // Equilibrated across wide column scales (`2^-200` .. `2^200`).
        let a_eq = Mat::from_fn(m, p, |i, j| {
            let scale = 2.0_f64.powi(((j as i32) - (p as i32 / 2)) * 8);
            let v = (((i * 53 + j * 29 + 5) % 173) as f64 - 86.0) / 512.0;
            scale * (if i == j { v + 8.0 } else { v })
        });
        let eq_seq = ColPivQr::factor_equilibrated_with_par(a_eq.as_ref(), Par::Seq).unwrap();
        let eq_par =
            ColPivQr::factor_equilibrated_with_par(a_eq.as_ref(), Par::Threads(4)).unwrap();
        assert_eq!(eq_seq.rank(), p, "equilibrated {m}x{p}");
        assert_eq!(eq_seq.pivot_order(), eq_par.pivot_order());
        assert_eq!(eq_seq.col_scale_exponents(), eq_par.col_scale_exponents());
        assert_mat_bits_eq(
            eq_seq.r_factor(),
            eq_par.r_factor(),
            &format!("equilibrated R 1T==4T {m}x{p}"),
        );
    }
}
