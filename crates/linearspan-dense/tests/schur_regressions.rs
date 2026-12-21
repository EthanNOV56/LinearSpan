//! Adversarial, odd-size, extreme-scale, defective/clustered, and determinism regressions for
//! [`RealSchur`] and [`real_eigenvalues`].

use std::hint::black_box;
use std::time::Instant;

use linearspan_blas as _;
use linearspan_core::{
    Complex64, Error, Mat, MatRef, Result, frobenius_norm, norm::scale_by_pow2_exp,
};
use linearspan_dense::{RealSchur, real_eigenvalues};

fn exact_product(left: MatRef<'_, f64>, right: MatRef<'_, f64>) -> Result<Mat<f64>> {
    let m = left.nrows();
    let k_dim = left.ncols();
    let n = right.ncols();
    let mut out = Mat::try_zeros(m, n)?;
    for j in 0..n {
        for i in 0..m {
            let (mant, exp) = linearspan_core::exact::scaled_triple_sum(
                (0..k_dim).map(|k| [left[(i, k)], right[(k, j)], 1.0]),
            )?;
            out[(i, j)] = scale_by_pow2_exp(mant, exp);
        }
    }
    Ok(out)
}

fn schur_ortho_and_recon_errors(a: MatRef<'_, f64>, schur: &RealSchur) -> Result<(f64, f64)> {
    let n = a.nrows();
    let z = schur.z();
    let t = schur.t();

    let mut ztz = exact_product(z.transpose(), z)?;
    for i in 0..n {
        ztz[(i, i)] -= 1.0;
    }
    let ortho_err = frobenius_norm(ztz.as_ref())?;

    let zt = exact_product(z, t)?;
    let recon = exact_product(zt.as_ref(), z.transpose())?;
    let diff = Mat::from_fn(n, n, |r, c| a[(r, c)] - recon[(r, c)]);
    let a_norm = frobenius_norm(a)?;
    let rel_recon = if a_norm > 0.0 {
        frobenius_norm(diff.as_ref())? / a_norm
    } else {
        frobenius_norm(diff.as_ref())?
    };
    Ok((ortho_err, rel_recon))
}

fn assert_quasi_triangular(schur: &RealSchur, n: usize) {
    assert_eq!(schur.len(), n);
    assert!(!schur.is_empty());
    let t = schur.t();
    let mut i = 0_usize;
    while i < n {
        if i + 1 < n && t[(i + 1, i)] != 0.0 {
            assert_eq!(
                t[(i, i)].to_bits(),
                t[(i + 1, i + 1)].to_bits(),
                "2x2 Schur block diagonals differ at {i} (n={n})"
            );
            assert!(
                t[(i, i + 1)] != 0.0 && t[(i, i + 1)].signum() != t[(i + 1, i)].signum(),
                "2x2 Schur block off-diagonals invalid at {i} (n={n})"
            );
            for r in (i + 2)..n {
                assert_eq!(t[(r, i)], 0.0, "nonzero below 2x2 block at ({r}, {i})");
                assert_eq!(
                    t[(r, i + 1)],
                    0.0,
                    "nonzero below 2x2 block at ({r}, {})",
                    i + 1
                );
            }
            i += 2;
        } else {
            for r in (i + 1)..n {
                assert_eq!(t[(r, i)], 0.0, "nonzero below 1x1 block at ({r}, {i})");
            }
            i += 1;
        }
    }
}

fn assert_spectra_close(got: &[Complex64], expected: &[Complex64], tol: f64) {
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
            "unmatched eigenvalue {g}: closest {0} at dist {best_dist:e} > {tol:e}",
            expected[best_idx]
        );
    }
}

fn gen_xorshift_dense(n: usize, seed: u64) -> Mat<f64> {
    let mut s = seed.max(1);
    Mat::from_fn(n, n, |_, _| {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        (s as f64 / u64::MAX as f64) - 0.5
    })
}

fn gen_stable_companion(n: usize, seed: u64) -> Mat<f64> {
    let mut m = Mat::<f64>::zeros(n, n);
    let mut s = seed.max(1);
    let scale = 0.85 / (n as f64);
    for j in 0..n {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        m[(0, j)] = ((s as f64 / u64::MAX as f64) - 0.5) * scale;
    }
    for i in 1..n {
        m[(i, i - 1)] = 1.0;
    }
    m
}

#[test]
fn odd_and_boundary_sizes_random_and_row_major_parity() {
    let sizes = [1_usize, 2, 3, 7, 15, 31, 33, 63, 64, 65, 127, 128, 256];
    for &n in &sizes {
        let a = gen_xorshift_dense(n, 0x9E37_79B9 + n as u64);
        let a_norm = frobenius_norm(a.as_ref()).unwrap().max(1.0);
        let schur_col = RealSchur::factor(a.as_ref()).unwrap();
        assert_quasi_triangular(&schur_col, n);
        let (ortho, recon) = schur_ortho_and_recon_errors(a.as_ref(), &schur_col).unwrap();
        assert!(ortho <= 1e-12 && recon <= 1e-12);

        let vals_only = real_eigenvalues(a.as_ref()).unwrap();
        assert_spectra_close(schur_col.eigenvalues(), &vals_only, 1e-11 * a_norm);

        // Row-major strided input parity and deterministic repeatability.
        let a_row = a.to_row_major();
        let schur_row = RealSchur::factor(a_row.as_ref()).unwrap();
        let schur_col_2 = RealSchur::factor(a.as_ref()).unwrap();
        for j in 0..n {
            for i in 0..n {
                assert_eq!(
                    schur_col.t()[(i, j)].to_bits(),
                    schur_row.t()[(i, j)].to_bits()
                );
                assert_eq!(
                    schur_col.z()[(i, j)].to_bits(),
                    schur_row.z()[(i, j)].to_bits()
                );
                assert_eq!(
                    schur_col.t()[(i, j)].to_bits(),
                    schur_col_2.t()[(i, j)].to_bits()
                );
                assert_eq!(
                    schur_col.z()[(i, j)].to_bits(),
                    schur_col_2.z()[(i, j)].to_bits()
                );
            }
        }
        let vals_only_2 = real_eigenvalues(a_row.as_ref()).unwrap();
        for (x, y) in vals_only.iter().zip(&vals_only_2) {
            assert_eq!(x.re.to_bits(), y.re.to_bits());
            assert_eq!(x.im.to_bits(), y.im.to_bits());
        }
    }
}

#[test]
fn clustered_skew_symmetric_defective_jordan_and_companion_matrices() {
    // 1. Skew-symmetric matrices across odd & blocked sizes (purely imaginary spectrum +- i*omega, 0).
    for n in [7_usize, 33, 65, 128] {
        let raw = gen_xorshift_dense(n, 4242 + n as u64);
        let skew = Mat::from_fn(n, n, |i, j| {
            if i == j {
                0.0
            } else {
                raw[(i, j)] - raw[(j, i)]
            }
        });
        let schur = RealSchur::factor(skew.as_ref()).unwrap();
        assert_quasi_triangular(&schur, n);
        let (ortho, recon) = schur_ortho_and_recon_errors(skew.as_ref(), &schur).unwrap();
        assert!(ortho <= 1e-12 && recon <= 1e-12);
        for eig in schur.eigenvalues() {
            assert!(
                eig.re.abs() <= 1e-12 * (n as f64),
                "skew-symmetric eigenvalue had nonzero real part: {eig} (n={n})"
            );
        }
        let vals = real_eigenvalues(skew.as_ref()).unwrap();
        assert_spectra_close(schur.eigenvalues(), &vals, 1e-12 * (n as f64));
    }

    // 2. Tightly clustered + repeated complex conjugate blocks transformed by orthogonal similarity.
    for n in [31_usize, 64, 127] {
        let mut q = Mat::<f64>::zeros(n, n);
        for i in 0..n {
            q[(i, i)] = 1.0;
        }
        for shift in [1_usize, 3] {
            let v: Vec<f64> = (0..n)
                .map(|i| (((i * 7 + shift * 13) % 19) as f64 - 9.0) / 16.0)
                .collect();
            let v_sq: f64 = v.iter().map(|x| x * x).sum();
            let tau = 2.0 / v_sq;
            for j in 0..n {
                let mut dot = 0.0;
                for i in 0..n {
                    dot += v[i] * q[(i, j)];
                }
                for i in 0..n {
                    q[(i, j)] -= tau * dot * v[i];
                }
            }
        }
        let mut b = Mat::<f64>::zeros(n, n);
        let mut expected = Vec::with_capacity(n);
        let mut idx = 0;
        while idx + 1 < n {
            if idx % 6 == 0 {
                let re = 1.0 + 1e-7 * (idx as f64);
                let im = 0.5 + 1e-7 * (idx as f64);
                b[(idx, idx)] = re;
                b[(idx + 1, idx + 1)] = re;
                b[(idx, idx + 1)] = im;
                b[(idx + 1, idx)] = -im;
                expected.push(Complex64::new(re, im));
                expected.push(Complex64::new(re, -im));
                idx += 2;
            } else {
                let val = -2.0 + 1e-6 * ((idx % 5) as f64);
                b[(idx, idx)] = val;
                expected.push(Complex64::from_real(val));
                idx += 1;
            }
        }
        if idx < n {
            b[(idx, idx)] = 3.25;
            expected.push(Complex64::from_real(3.25));
        }

        // Normal clustered matrix (\kappa(V) = 1): forward eigenvalue error stays O(eps).
        let qb_norm = exact_product(q.as_ref(), b.as_ref()).unwrap();
        let a_norm_clust = exact_product(qb_norm.as_ref(), q.as_ref().transpose()).unwrap();
        let schur_norm = RealSchur::factor(a_norm_clust.as_ref()).unwrap();
        assert_quasi_triangular(&schur_norm, n);
        let (ortho, recon) =
            schur_ortho_and_recon_errors(a_norm_clust.as_ref(), &schur_norm).unwrap();
        assert!(ortho <= 1e-12 && recon <= 1e-12);
        assert_spectra_close(schur_norm.eigenvalues(), &expected, 1e-11);
        let vals_norm = real_eigenvalues(a_norm_clust.as_ref()).unwrap();
        assert_spectra_close(&vals_norm, &expected, 1e-11);

        // Non-normal upper-coupled clustered matrix: verify O(eps) backward reconstruction & orthogonality.
        for c in 0..n {
            for r in 0..c.saturating_sub(1) {
                b[(r, c)] = (((r + 3 * c) % 11) as f64 - 5.0) * 0.05;
            }
        }
        let qb = exact_product(q.as_ref(), b.as_ref()).unwrap();
        let a = exact_product(qb.as_ref(), q.as_ref().transpose()).unwrap();
        let schur = RealSchur::factor(a.as_ref()).unwrap();
        assert_quasi_triangular(&schur, n);
        let (ortho, recon) = schur_ortho_and_recon_errors(a.as_ref(), &schur).unwrap();
        assert!(ortho <= 1e-12 && recon <= 1e-12);
        let vals = real_eigenvalues(a.as_ref()).unwrap();
        assert_eq!(vals.len(), n);
    }

    // 3. Defective Jordan blocks (across direct <= 75 and multishift+AED > 75 sizes).
    for n in [33_usize, 64, 65, 85] {
        let mut j_mat = Mat::<f64>::zeros(n, n);
        for i in 0..n {
            j_mat[(i, i)] = ((i / 4) as f64) * 1.5 - 3.0;
            if i % 4 != 3 && i + 1 < n {
                j_mat[(i, i + 1)] = 1.0;
            }
        }
        let v: Vec<f64> = (0..n).map(|i| ((i % 13) as f64 - 6.0) / 8.0).collect();
        let tau = 2.0 / v.iter().map(|x| x * x).sum::<f64>();
        let mut q = Mat::<f64>::zeros(n, n);
        for i in 0..n {
            q[(i, i)] = 1.0;
        }
        for c in 0..n {
            let dot: f64 = (0..n).map(|r| v[r] * q[(r, c)]).sum();
            for r in 0..n {
                q[(r, c)] -= tau * dot * v[r];
            }
        }
        let qj = exact_product(q.as_ref(), j_mat.as_ref()).unwrap();
        let a = exact_product(qj.as_ref(), q.as_ref().transpose()).unwrap();
        let schur = RealSchur::factor(a.as_ref()).unwrap();
        assert_quasi_triangular(&schur, n);
        let (ortho, recon) = schur_ortho_and_recon_errors(a.as_ref(), &schur).unwrap();
        assert!(ortho <= 1e-12 && recon <= 1e-12);
        let _vals = real_eigenvalues(a.as_ref()).unwrap();
    }

    // 4. Large companion matrices (N = 64, 128) with roots inside the unit disk.
    for n in [64_usize, 128] {
        let comp = gen_stable_companion(n, 9001 + n as u64);
        let schur = RealSchur::factor(comp.as_ref()).unwrap();
        assert_quasi_triangular(&schur, n);
        let (ortho, recon) = schur_ortho_and_recon_errors(comp.as_ref(), &schur).unwrap();
        assert!(ortho <= 1e-12 && recon <= 1e-12);
        let vals = real_eigenvalues(comp.as_ref()).unwrap();
        for eig in &vals {
            assert!(
                eig.norm() < 1.0,
                "stable companion root left unit disk: |{eig}| = {}",
                eig.norm()
            );
        }
        assert_spectra_close(schur.eigenvalues(), &vals, 1e-10);
    }
}

#[test]
fn extreme_scales_across_multishift_and_aed_regimes() {
    for scale in [1e-290_f64, 1e-150, 1e150, 1e290] {
        for n in [33_usize, 65, 85] {
            let base = gen_xorshift_dense(n, 777 + n as u64);
            let scaled = Mat::from_fn(n, n, |i, j| base[(i, j)] * scale);
            let schur_base = RealSchur::factor(base.as_ref()).unwrap();
            let schur_scaled = RealSchur::factor(scaled.as_ref()).unwrap();
            assert_quasi_triangular(&schur_scaled, n);
            let (ortho, recon) =
                schur_ortho_and_recon_errors(scaled.as_ref(), &schur_scaled).unwrap();
            assert!(ortho <= 1e-12 && recon <= 1e-12);
            let expected_scaled: Vec<Complex64> = schur_base
                .eigenvalues()
                .iter()
                .map(|c| Complex64::new(c.re * scale, c.im * scale))
                .collect();
            let norm_s = frobenius_norm(scaled.as_ref()).unwrap();
            assert_spectra_close(schur_scaled.eigenvalues(), &expected_scaled, 1e-11 * norm_s);
            let vals_scaled = real_eigenvalues(scaled.as_ref()).unwrap();
            assert_spectra_close(&vals_scaled, &expected_scaled, 1e-11 * norm_s);
        }
    }

    let mut bad = gen_xorshift_dense(65, 1234);
    bad[(64, 64)] = f64::NAN;
    assert!(matches!(
        RealSchur::factor(bad.as_ref()),
        Err(Error::NonFiniteInput { .. })
    ));
    assert!(matches!(
        real_eigenvalues(bad.as_ref()),
        Err(Error::NonFiniteInput { .. })
    ));
}

#[test]
#[ignore = "manual timing comparison harness for RealSchur and real_eigenvalues"]
#[allow(
    clippy::print_stdout,
    reason = "Manual #[ignore] timing harness prints median latencies for before/after verification."
)]
fn bench_real_schur_and_eigenvalues_sanity() {
    for &(n, reps) in &[(64_usize, 11_usize), (128, 7), (256, 5)] {
        let a = gen_xorshift_dense(n, 580 + n as u64);
        let comp = gen_stable_companion(n, 880 + n as u64);

        let _ = black_box(RealSchur::factor(black_box(a.as_ref())).unwrap());
        let _ = black_box(real_eigenvalues(black_box(a.as_ref())).unwrap());
        let _ = black_box(real_eigenvalues(black_box(comp.as_ref())).unwrap());

        let mut schur_ms = Vec::with_capacity(reps);
        let mut eig_ms = Vec::with_capacity(reps);
        let mut comp_eig_ms = Vec::with_capacity(reps);

        for _ in 0..reps {
            let t0 = Instant::now();
            let s = RealSchur::factor(black_box(a.as_ref())).unwrap();
            black_box(&s);
            schur_ms.push(t0.elapsed().as_secs_f64() * 1e3);

            let t1 = Instant::now();
            let e = real_eigenvalues(black_box(a.as_ref())).unwrap();
            black_box(&e);
            eig_ms.push(t1.elapsed().as_secs_f64() * 1e3);

            let t2 = Instant::now();
            let ec = real_eigenvalues(black_box(comp.as_ref())).unwrap();
            black_box(&ec);
            comp_eig_ms.push(t2.elapsed().as_secs_f64() * 1e3);
        }

        schur_ms.sort_by(f64::total_cmp);
        eig_ms.sort_by(f64::total_cmp);
        comp_eig_ms.sort_by(f64::total_cmp);
        let mid = reps / 2;
        println!(
            "N={n:<3} | RealSchur median={:7.3} ms (min={:7.3}) | real_eigenvalues median={:7.3} ms (min={:7.3}) | companion_eigs median={:7.3} ms (min={:7.3})",
            schur_ms[mid], schur_ms[0], eig_ms[mid], eig_ms[0], comp_eig_ms[mid], comp_eig_ms[0],
        );
    }
}
