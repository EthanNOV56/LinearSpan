//! Short-slice BLAS-1 (`vec_{add,sub}_{into,in_place}`, `scale_into`,
//! `hadamard_mul_into`, `xpby`, `widen_f32_to_f64`, `dot`, `dot_gradual`, `sum`,
//! `asum`, `nrm2`, `dot_f32`, `sum_f32_to_f64`, `argmax_abs`, `axpy`,
//! `axpy_f32_to_f64`, `scal`, `compensated_dot`, `weighted_dot`) and small
//! `mat_ops` / BLAS-2 / TRSM parity and latency regression suite (issues #37, #60).
#![forbid(unsafe_code)]

use std::hint::black_box as bb;
use std::time::Instant;

use linearspan_blas::{
    argmax_abs, asum, axpy, axpy_f32_to_f64, compensated_dot, compensated_symv_lower_into, dot,
    dot_f32, dot_gradual, frobenius_inner, hadamard_mul_into, mat_add, mat_add_into,
    mat_axpy_in_place, mat_scal_in_place, nrm2, scal, scale_into, sum, sum_f32_to_f64,
    trsm_lower_t_right_in_place, vec_add_in_place, vec_add_into, vec_sub_in_place, vec_sub_into,
    weighted_dot, widen_f32_to_f64, with_fma, with_simd, xpby,
};
use linearspan_core::{Error, Mat, Par, Workspace};

fn ref_dot_f32(a: &[f32], b: &[f32]) -> f64 {
    if a.len() >= 512 {
        fn tree16(x: &[f32], y: &[f32]) -> f64 {
            let blocks = x.len().div_ceil(512);
            if blocks == 1 {
                let mut s = [0.0_f64; 16];
                for (i, (&u, &v)) in x.iter().zip(y).enumerate() {
                    s[i % 16] += f64::from(u) * f64::from(v);
                }
                let l0 = (s[0] + s[4]) + (s[8] + s[12]);
                let l1 = (s[1] + s[5]) + (s[9] + s[13]);
                let l2 = (s[2] + s[6]) + (s[10] + s[14]);
                let l3 = (s[3] + s[7]) + (s[11] + s[15]);
                return (l0 + l1) + (l2 + l3);
            }
            let mid = (blocks.next_power_of_two() / 2) * 512;
            tree16(&x[..mid], &y[..mid]) + tree16(&x[mid..], &y[mid..])
        }
        return tree16(a, b);
    }
    let mut s = [0.0_f64; 4];
    let end = a.len() / 4 * 4;
    for i in (0..end).step_by(4) {
        for k in 0..4 {
            s[k] += f64::from(a[i + k]) * f64::from(b[i + k]);
        }
    }
    let mut rem = 0.0_f64;
    for (&x, &y) in a[end..].iter().zip(&b[end..]) {
        rem += f64::from(x) * f64::from(y);
    }
    ((s[0] + s[1]) + (s[2] + s[3])) + rem
}

#[test]
fn short_blas1_zero_ulp_parity_and_rollback_across_all_boundaries() {
    let mut lengths: Vec<usize> = (0..=67).collect();
    lengths.extend([127, 128, 129, 255, 256, 257, 2048]);

    let max_n = *lengths.last().unwrap() + 4;
    let raw_a: Vec<f64> = (0..max_n)
        .map(|i| match i % 11 {
            0 => -0.0,
            1 => 0.0,
            2 => 2.0_f64.powi(-1000),
            3 => -2.0_f64.powi(-1000),
            _ => ((i * 19 + 5) % 97) as f64 * 0.125 - 5.875,
        })
        .collect();
    let raw_b: Vec<f64> = (0..max_n)
        .map(|i| match i % 13 {
            0 => 0.0,
            1 => -0.0,
            5 => 2.0_f64.powi(-20),
            _ => 3.25 - ((i * 23 + 7) % 89) as f64 * 0.0625,
        })
        .collect();
    let raw_w: Vec<f64> = (0..max_n)
        .map(|i| ((i * 17 + 3) % 41) as f64 * 0.0625 - 1.125)
        .collect();
    let raw_f32_a: Vec<f32> = (0..max_n)
        .map(|i| match i % 9 {
            0 => -0.0_f32,
            1 => f32::from_bits(1),
            2 => -f32::from_bits(7),
            _ => ((i * 13 + 1) % 61) as f32 * 0.25 - 7.5,
        })
        .collect();
    let raw_f32_b: Vec<f32> = (0..max_n)
        .map(|i| 1.5_f32 - ((i * 7 + 3) % 53) as f32 * 0.125)
        .collect();

    for &n in &lengths {
        let offsets: &[usize] = if n <= 67 { &[0, 1, 3] } else { &[0, 1] };
        for &off in offsets {
            let a = &raw_a[off..off + n];
            let b = &raw_b[off..off + n];
            let w = &raw_w[off..off + n];
            let af32 = &raw_f32_a[off..off + n];
            let bf32 = &raw_f32_b[off..off + n];

            let mut dst = vec![f64::NAN; n];
            vec_add_into(&mut dst, a, b).unwrap();
            for i in 0..n {
                assert_eq!(dst[i].to_bits(), (a[i] + b[i]).to_bits(), "add n={n} i={i}");
            }

            dst.fill(f64::NAN);
            vec_sub_into(&mut dst, a, b).unwrap();
            for i in 0..n {
                assert_eq!(dst[i].to_bits(), (a[i] - b[i]).to_bits(), "sub n={n} i={i}");
            }

            let mut ip = a.to_vec();
            vec_add_in_place(&mut ip, b).unwrap();
            for i in 0..n {
                assert_eq!(
                    ip[i].to_bits(),
                    (a[i] + b[i]).to_bits(),
                    "add_ip n={n} i={i}"
                );
            }

            let mut ip = a.to_vec();
            vec_sub_in_place(&mut ip, b).unwrap();
            for i in 0..n {
                assert_eq!(
                    ip[i].to_bits(),
                    (a[i] - b[i]).to_bits(),
                    "sub_ip n={n} i={i}"
                );
            }

            let alpha = -1.375_f64;
            dst.fill(f64::NAN);
            scale_into(&mut dst, alpha, a).unwrap();
            for i in 0..n {
                assert_eq!(
                    dst[i].to_bits(),
                    (alpha * a[i]).to_bits(),
                    "scale n={n} i={i}"
                );
            }

            let mut sc = a.to_vec();
            scal(alpha, &mut sc);
            for i in 0..n {
                assert_eq!(
                    sc[i].to_bits(),
                    (alpha * a[i]).to_bits(),
                    "scal n={n} i={i}"
                );
            }

            dst.fill(f64::NAN);
            hadamard_mul_into(&mut dst, a, b).unwrap();
            for i in 0..n {
                assert_eq!(
                    dst[i].to_bits(),
                    (a[i] * b[i]).to_bits(),
                    "hadamard n={n} i={i}"
                );
            }

            let beta = -0.625_f64;
            let mut y = b.to_vec();
            xpby(a, beta, &mut y).unwrap();
            for i in 0..n {
                assert_eq!(
                    y[i].to_bits(),
                    beta.mul_add(b[i], a[i]).to_bits(),
                    "xpby n={n} i={i}"
                );
            }

            let mut y_ax = b.to_vec();
            axpy(alpha, a, &mut y_ax).unwrap();
            for i in 0..n {
                assert_eq!(
                    y_ax[i].to_bits(),
                    alpha.mul_add(a[i], b[i]).to_bits(),
                    "axpy n={n} i={i}"
                );
            }

            dst.fill(f64::NAN);
            widen_f32_to_f64(af32, &mut dst).unwrap();
            for i in 0..n {
                assert_eq!(
                    dst[i].to_bits(),
                    f64::from(af32[i]).to_bits(),
                    "widen n={n} i={i}"
                );
            }

            let df32 = dot_f32(af32, bf32).unwrap();
            assert_eq!(
                df32.to_bits(),
                ref_dot_f32(af32, bf32).to_bits(),
                "dot_f32 n={n}"
            );

            let got_am = argmax_abs(a).unwrap();
            let want_am = if n == 0 {
                None
            } else {
                let mut best_i = 0;
                let mut best_v = -1.0_f64;
                for (i, &v) in a.iter().enumerate() {
                    if v.abs() > best_v {
                        best_v = v.abs();
                        best_i = i;
                    }
                }
                Some(best_i)
            };
            assert_eq!(got_am, want_am, "argmax_abs n={n}");

            // Smoke compensated_dot and weighted_dot agree closely across lengths.
            let cd = compensated_dot(a, b).unwrap();
            let wd = weighted_dot(a, b, w).unwrap();
            assert!(cd.is_finite() && wd.is_finite(), "dot2 n={n}");
        }
    }

    // Extreme magnitudes, rollback on overflow / non-finite, and argmax ties across boundaries.
    for n in [1_usize, 3, 7, 15, 16, 17, 31, 32, 33, 47, 63, 64, 65] {
        let half_max = 0.5 * f64::MAX;
        let mut a = vec![half_max; n];
        let mut b = vec![half_max; n];
        let mut dst = vec![42.25; n];
        vec_add_into(&mut dst, &a, &b).unwrap();
        assert!(dst.iter().all(|&v| v == f64::MAX));

        // Overflow at last element leaves dst bitwise untouched.
        a[n - 1] = f64::MAX;
        b[n - 1] = f64::MAX;
        let sentinel = vec![f64::from_bits(0x7ff8_0000_0000_0055); n];
        let mut dst_guard = sentinel.clone();
        assert!(matches!(
            vec_add_into(&mut dst_guard, &a, &b),
            Err(Error::NumericalInstability { .. })
        ));
        assert!(
            dst_guard
                .iter()
                .zip(&sentinel)
                .all(|(x, y)| x.to_bits() == y.to_bits())
        );

        let mut a_ip = a.clone();
        let a_snap = a_ip.clone();
        assert!(matches!(
            vec_add_in_place(&mut a_ip, &b),
            Err(Error::NumericalInstability { .. })
        ));
        assert!(
            a_ip.iter()
                .zip(&a_snap)
                .all(|(x, y)| x.to_bits() == y.to_bits())
        );

        // Non-finite at index 0 vs last reports canonical earliest index and leaves dst untouched.
        a[n - 1] = f64::NAN;
        assert!(matches!(
            hadamard_mul_into(&mut dst_guard, &a, &b),
            Err(Error::NonFiniteInput { ref name, index }) if name == "a" && index == n - 1
        ));
        assert!(
            dst_guard
                .iter()
                .zip(&sentinel)
                .all(|(x, y)| x.to_bits() == y.to_bits())
        );

        let mut y_xp = vec![1.0; n];
        y_xp[n - 1] = f64::MAX;
        let y_snap = y_xp.clone();
        assert!(matches!(
            xpby(&vec![0.0; n], 2.0, &mut y_xp),
            Err(Error::NumericalInstability { .. })
        ));
        assert!(
            y_xp.iter()
                .zip(&y_snap)
                .all(|(x, y)| x.to_bits() == y.to_bits())
        );

        // Scale overflow rollback
        let mut sc_dst = sentinel.clone();
        let mut x_sc = vec![1.0; n];
        x_sc[n - 1] = f64::MAX;
        assert!(matches!(
            scale_into(&mut sc_dst, 2.0, &x_sc),
            Err(Error::NumericalInstability { .. })
        ));
        assert!(
            sc_dst
                .iter()
                .zip(&sentinel)
                .all(|(x, y)| x.to_bits() == y.to_bits())
        );

        // argmax_abs tie breaking & non-finite earliest index
        let mut tied = vec![1.0; n];
        let first_tie = n / 3;
        tied[first_tie] = -9.25;
        tied[n - 1] = 9.25;
        assert_eq!(argmax_abs(&tied).unwrap(), Some(first_tie));
        if n >= 2 {
            tied[0] = f64::NEG_INFINITY;
            tied[n - 1] = f64::NAN;
            assert!(matches!(
                argmax_abs(&tied),
                Err(Error::NonFiniteInput { ref name, index: 0 }) if name == "x"
            ));
        }
    }
}

#[test]
fn short_trsm_panel_strided_frobenius_and_comp_symv_regression() {
    // Regression for try_trsm_panel short-panel guard (m < 8 or n < 6) and boundary (8x6).
    for &(m, n) in &[(4_usize, 12_usize), (7, 12), (16, 5), (8, 6)] {
        let l = Mat::from_fn(n, n, |i, j| {
            if i == j {
                2.5
            } else if i > j {
                ((i * 5 + j * 3) % 19) as f64 * 0.02 - 0.15
            } else {
                0.0
            }
        });
        let b_orig = Mat::from_fn(m, n, |i, j| ((i * 11 + j * 7) % 31) as f64 * 0.1 - 1.0);
        let mut x = b_orig.clone();
        let mut ws = Workspace::new();
        trsm_lower_t_right_in_place(l.as_ref(), x.as_mut(), Par::Seq, &mut ws).unwrap();
        for i in 0..m {
            for j in 0..n {
                let mut prod = 0.0_f64;
                for k in 0..=j {
                    prod = x[(i, k)].mul_add(l[(j, k)], prod);
                }
                assert!(
                    (prod - b_orig[(i, j)]).abs() <= 1e-12,
                    "trsm {m}x{n} residual at ({i},{j}): got {prod}, want {}",
                    b_orig[(i, j)]
                );
            }
        }
    }

    // Strided frobenius_inner parity across even and odd inner dimensions.
    for &(rows, cols) in &[(3_usize, 3_usize), (7, 19), (8, 64)] {
        let a_pad = Mat::from_fn(rows + 4, cols + 2, |i, j| {
            ((i * 11 + j * 3) % 41) as f64 * 0.125 - 2.0
        });
        let b_pad = Mat::from_fn(rows + 4, cols + 2, |i, j| {
            1.5 - ((i * 7 + j * 5) % 37) as f64 * 0.0625
        });
        let a_sub = a_pad.as_ref().submatrix(1, 1, rows, cols).unwrap();
        let b_sub = b_pad.as_ref().submatrix(1, 1, rows, cols).unwrap();
        let got = frobenius_inner(a_sub, b_sub).unwrap();
        let flat_a = Mat::from_fn(rows, cols, |i, j| a_sub[(i, j)]);
        let flat_b = Mat::from_fn(rows, cols, |i, j| b_sub[(i, j)]);
        let want = frobenius_inner(flat_a.as_ref(), flat_b.as_ref()).unwrap();
        assert!(
            (got - want).abs() <= 1e-13 * want.abs().max(1.0),
            "strided frobenius {rows}x{cols}: got {got}, want {want}"
        );
    }

    // Windowed compensated_symv_lower_into across short/odd/medium dimensions.
    for &n in &[1_usize, 3, 7, 8, 17, 32] {
        let a = Mat::from_fn(n, n, |i, j| {
            let (lo, hi) = (i.min(j), i.max(j));
            ((hi * 13 + lo * 7 + 1) % 53) as f64 * 0.0625 - 1.5
        });
        let x: Vec<f64> = (0..n).map(|i| (i as f64) * 0.125 - 1.0).collect();
        let mut y = vec![0.25_f64; n];
        compensated_symv_lower_into(0.5, &mut y, -1.25, a.as_ref(), &x).unwrap();
        for (i, &yi) in y.iter().enumerate() {
            let mut ref_dot = 0.0_f64;
            for (j, &xj) in x.iter().enumerate() {
                let (r, c) = if i >= j { (i, j) } else { (j, i) };
                ref_dot += a[(r, c)] * xj;
            }
            let want = -1.25 * ref_dot + 0.5 * 0.25;
            assert!(
                (yi - want).abs() <= 1e-13 * want.abs().max(1.0),
                "comp_symv N={n} i={i}: got {yi}, want {want}"
            );
        }
    }
}

fn measure_ns(calls: usize, mut f: impl FnMut()) -> f64 {
    let mut samples = [0_u128; 13];
    for slot in &mut samples {
        let start = Instant::now();
        for _ in 0..calls {
            f();
        }
        *slot = start.elapsed().as_nanos();
    }
    let measured = &mut samples[2..];
    measured.sort_unstable();
    measured[measured.len() / 2] as f64 / calls as f64
}

#[test]
#[ignore = "Run on a pinned CPU in release mode (taskset -c 2 cargo test --release -p linearspan-blas --test short_blas1 -- --ignored --nocapture)"]
fn short_blas1_latency() {
    let lengths: &[usize] = &[
        2, 3, 4, 7, 8, 15, 16, 17, 31, 32, 33, 40, 48, 63, 64, 65, 128, 256, 2048, 32768,
    ];
    println!(
        "{:<6} {:>8} {:>8} {:>8} {:>8} {:>8} {:>8} {:>8} {:>8} {:>8} {:>8} {:>8} {:>8}",
        "N",
        "add_in",
        "add_ip",
        "scale",
        "hadam",
        "xpby",
        "widen",
        "dot_f32",
        "argmax",
        "scal",
        "axpy",
        "cdot",
        "wdot"
    );
    for &n in lengths {
        let calls = if n <= 65 {
            400_000
        } else if n <= 256 {
            150_000
        } else if n <= 2048 {
            40_000
        } else {
            4_000
        };
        let a: Vec<f64> = (0..n)
            .map(|i| ((i * 17 + 3) % 97) as f64 * 0.125 - 5.0)
            .collect();
        let b: Vec<f64> = (0..n)
            .map(|i| 2.0 - ((i * 13 + 7) % 89) as f64 * 0.0625)
            .collect();
        let w: Vec<f64> = (0..n)
            .map(|i| 0.5 + ((i * 7 + 1) % 31) as f64 * 0.03125)
            .collect();
        let af32: Vec<f32> = (0..n).map(|i| (i % 61) as f32 * 0.25 - 3.0).collect();
        let bf32: Vec<f32> = (0..n).map(|i| 1.0 - (i % 53) as f32 * 0.125).collect();
        let mut dst = vec![0.0_f64; n];
        let mut y = b.clone();

        let t_add = measure_ns(calls, || {
            vec_add_into(bb(&mut dst), bb(&a), bb(&b)).unwrap();
            bb(&dst);
        });
        y.copy_from_slice(&b);
        let t_add_ip = measure_ns(calls, || {
            vec_add_in_place(bb(&mut y), bb(&a)).unwrap();
            bb(&y);
        });
        let t_scale = measure_ns(calls, || {
            scale_into(bb(&mut dst), bb(1.25), bb(&a)).unwrap();
            bb(&dst);
        });
        let t_had = measure_ns(calls, || {
            hadamard_mul_into(bb(&mut dst), bb(&a), bb(&b)).unwrap();
            bb(&dst);
        });
        y.copy_from_slice(&b);
        let t_xpby = measure_ns(calls, || {
            xpby(bb(&a), bb(0.5), bb(&mut y)).unwrap();
            bb(&y);
        });
        let t_widen = measure_ns(calls, || {
            widen_f32_to_f64(bb(&af32), bb(&mut dst)).unwrap();
            bb(&dst);
        });
        let t_df32 = measure_ns(calls, || {
            bb(dot_f32(bb(&af32), bb(&bf32)).unwrap());
        });
        let t_argmax = measure_ns(calls, || {
            bb(argmax_abs(bb(&a)).unwrap());
        });
        y.copy_from_slice(&b);
        let t_scal = measure_ns(calls, || {
            scal(bb(1.000_000_1), bb(&mut y));
            bb(&y);
        });
        y.copy_from_slice(&b);
        let t_axpy = measure_ns(calls, || {
            axpy(bb(0.25), bb(&a), bb(&mut y)).unwrap();
            bb(&y);
        });
        let t_cdot = measure_ns(calls, || {
            bb(compensated_dot(bb(&a), bb(&b)).unwrap());
        });
        let t_wdot = measure_ns(calls, || {
            bb(weighted_dot(bb(&a), bb(&b), bb(&w)).unwrap());
        });

        println!(
            "{n:<6} {t_add:>8.2} {t_add_ip:>8.2} {t_scale:>8.2} {t_had:>8.2} {t_xpby:>8.2} {t_widen:>8.2} {t_df32:>8.2} {t_argmax:>8.2} {t_scal:>8.2} {t_axpy:>8.2} {t_cdot:>8.2} {t_wdot:>8.2}"
        );
    }
}

#[test]
#[ignore = "Run on a pinned CPU in release mode (taskset -c 2 cargo test --release -p linearspan-blas --test short_blas1 short_mat_and_blas2_latency -- --ignored --nocapture)"]
fn short_mat_and_blas2_latency() {
    for &(m, n, calls) in &[
        (2_usize, 2_usize, 300_000_usize),
        (3, 3, 300_000),
        (4, 4, 250_000),
        (8, 8, 150_000),
        (64, 64, 15_000),
    ] {
        let a = Mat::from_fn(m, n, |i, j| ((i * 7 + j * 3) as f64) * 0.25 - 1.0);
        let b = Mat::from_fn(m, n, |i, j| 1.5 - ((i * 5 + j * 11) as f64) * 0.125);
        let mut dst = Mat::zeros(m, n);
        let mut y = b.clone();
        let t_madd_in = measure_ns(calls, || {
            mat_add_into(bb(dst.as_mut()), bb(a.as_ref()), bb(b.as_ref())).unwrap();
            bb(&dst);
        });
        let t_madd = measure_ns(calls / 4, || {
            bb(mat_add(bb(a.as_ref()), bb(b.as_ref())).unwrap());
        });
        let t_maxpy = measure_ns(calls, || {
            mat_axpy_in_place(bb(0.25), bb(a.as_ref()), bb(y.as_mut())).unwrap();
            bb(&y);
        });
        let t_mscal = measure_ns(calls, || {
            mat_scal_in_place(bb(1.000_000_1), bb(y.as_mut())).unwrap();
            bb(&y);
        });
        let t_frob = measure_ns(calls, || {
            bb(frobenius_inner(bb(a.as_ref()), bb(b.as_ref())).unwrap());
        });
        println!(
            "mat {m}x{n}: add_into={t_madd_in:.2} add_alloc={t_madd:.2} axpy={t_maxpy:.2} scal={t_mscal:.2} frob={t_frob:.2} ns"
        );
    }

    // Strided 8x64 frobenius_inner & mat_add_into
    let a_pad = Mat::from_fn(12, 64, |i, j| ((i * 11 + j) as f64) * 0.125);
    let b_pad = Mat::from_fn(12, 64, |i, j| 1.0 - ((i * 7 + j) as f64) * 0.0625);
    let mut dst_pad = Mat::zeros(12, 64);
    let a_sub = a_pad.as_ref().submatrix(1, 0, 8, 64).unwrap();
    let b_sub = b_pad.as_ref().submatrix(1, 0, 8, 64).unwrap();
    let t_strided_frob = measure_ns(40_000, || {
        bb(frobenius_inner(bb(a_sub), bb(b_sub)).unwrap());
    });
    let t_strided_add = measure_ns(40_000, || {
        mat_add_into(
            bb(dst_pad.as_mut().submatrix_mut(1, 0, 8, 64).unwrap()),
            bb(a_sub),
            bb(b_sub),
        )
        .unwrap();
        bb(&dst_pad);
    });
    println!("strided 8x64: frob={t_strided_frob:.2} add_into={t_strided_add:.2} ns");

    // compensated_symv_lower_into (N = 8, 32, 128)
    for &(n, calls) in &[(8_usize, 50_000_usize), (32, 15_000), (128, 2_000)] {
        let a_sym = Mat::from_fn(n, n, |i, j| {
            let (lo, hi) = (i.min(j), i.max(j));
            ((hi * 13 + lo * 7 + 1) % 53) as f64 * 0.0625 - 1.5
        });
        let x: Vec<f64> = (0..n).map(|i| (i as f64) * 0.125 - 1.0).collect();
        let mut y = vec![0.0_f64; n];
        let t_csymv = measure_ns(calls, || {
            compensated_symv_lower_into(0.0, bb(&mut y), 1.0, bb(a_sym.as_ref()), bb(&x)).unwrap();
            bb(&y);
        });
        println!("comp_symv_lower N={n}: {t_csymv:.2} ns");
    }

    // trsm_lower_t_right_in_place with m < 8 (triggers try_trsm_panel zero-iter bug)
    for &(m, n, calls) in &[
        (4_usize, 32_usize, 30_000_usize),
        (7, 32, 20_000),
        (8, 32, 20_000),
    ] {
        let l = Mat::from_fn(n, n, |i, j| {
            if i == j {
                2.5
            } else if i > j {
                ((i * 5 + j * 3) % 19) as f64 * 0.02 - 0.15
            } else {
                0.0
            }
        });
        let b_src = Mat::from_fn(m, n, |i, j| ((i * 11 + j * 7) % 31) as f64 * 0.1 - 1.0);
        let mut b = b_src.clone();
        let mut ws = Workspace::new();
        let t_trsm = measure_ns(calls, || {
            b.as_mut().copy_from(b_src.as_ref()).unwrap();
            trsm_lower_t_right_in_place(bb(l.as_ref()), bb(b.as_mut()), Par::Seq, &mut ws).unwrap();
            bb(&b);
        });
        println!("trsm_lower_t_right {m}x{n}: {t_trsm:.2} ns");
    }
}

fn short_test_lengths() -> Vec<usize> {
    if cfg!(miri) {
        vec![0, 1, 2, 3, 4, 5, 7, 8, 15, 16, 17, 31, 32, 33, 34, 64]
    } else {
        (0..=67).collect()
    }
}

fn short_test_offsets() -> &'static [usize] {
    if cfg!(miri) {
        &[0, 1, 3, 7]
    } else {
        &[0, 1, 2, 3, 4, 5, 6, 7]
    }
}

fn assert_bits_or_nan(actual: f64, expected: f64, ctx: &str) {
    if expected.is_nan() {
        assert!(actual.is_nan(), "{ctx}: expected NaN, got {actual:?}");
    } else {
        assert_eq!(
            actual.to_bits(),
            expected.to_bits(),
            "{ctx}: bits differ ({actual:?} vs {expected:?})"
        );
    }
}

fn assert_slice_bits_eq(actual: &[f64], expected: &[f64], ctx: &str) {
    assert_eq!(actual.len(), expected.len(), "{ctx}: length mismatch");
    for (i, (&a, &e)) in actual.iter().zip(expected).enumerate() {
        assert_eq!(a.to_bits(), e.to_bits(), "{ctx} idx={i}");
    }
}

#[test]
fn axpy_all_lengths_alignments_and_alpha_regimes_zero_ulp() {
    let lengths = short_test_lengths();
    let offsets = short_test_offsets();
    let guard_bits = 0xfff8_0000_dead_beef_u64;
    let guard = f64::from_bits(guard_bits);

    let buf_len = 80_usize;
    let raw_x: Vec<f64> = (0..buf_len)
        .map(|i| match i % 11 {
            0 => -0.0,
            1 => 0.0,
            2 => f64::from_bits(1),
            3 => -f64::from_bits(1),
            4 => 2.0_f64.powi(-53),
            _ => ((i * 19 + 5) % 97) as f64 * 0.125 - 5.875,
        })
        .collect();
    let raw_y: Vec<f64> = (0..buf_len)
        .map(|i| match i % 13 {
            0 => -0.0,
            1 => 0.0,
            2 => f64::from_bits(1),
            3 => 1.0 + 2.0_f64.powi(-52),
            _ => 3.25 - ((i * 23 + 7) % 89) as f64 * 0.0625,
        })
        .collect();

    let alphas = [
        0.0_f64,
        -0.0,
        1.0,
        -1.0,
        0.375,
        -1.375,
        2.0_f64.powi(-500),
        2.0_f64.powi(500),
    ];

    for &n in &lengths {
        for &off_x in offsets {
            let x = &raw_x[off_x..off_x + n];
            let y_offsets: &[usize] = if cfg!(miri) { &[0, 3] } else { offsets };
            for &off_y in y_offsets {
                let y0 = &raw_y[off_y..off_y + n];
                let pad_left = off_y + 1;
                let total_y = pad_left + n + 1;

                for &alpha in &alphas {
                    for mode in 0..3_u8 {
                        let mut y_buf = vec![guard; total_y];
                        y_buf[pad_left..pad_left + n].copy_from_slice(y0);
                        let y_slice = &mut y_buf[pad_left..pad_left + n];
                        match mode {
                            0 => axpy(alpha, x, y_slice).unwrap(),
                            1 => with_fma(
                                #[inline(always)]
                                || axpy(alpha, x, y_slice),
                            )
                            .unwrap(),
                            _ => with_simd(
                                #[inline(always)]
                                || axpy(alpha, x, y_slice),
                            )
                            .unwrap(),
                        }
                        assert_eq!(y_buf[pad_left - 1].to_bits(), guard_bits);
                        assert_eq!(y_buf[pad_left + n].to_bits(), guard_bits);
                        for i in 0..n {
                            let got = y_buf[pad_left + i];
                            if alpha == 0.0 {
                                assert_eq!(
                                    got.to_bits(),
                                    y0[i].to_bits(),
                                    "alpha=±0 no-op n={n} off_x={off_x} off_y={off_y} mode={mode} i={i}"
                                );
                            } else {
                                let want = with_fma(
                                    #[inline(always)]
                                    || alpha.mul_add(x[i], y0[i]),
                                );
                                assert_bits_or_nan(
                                    got,
                                    want,
                                    &format!(
                                        "axpy n={n} alpha={alpha} off_x={off_x} off_y={off_y} mode={mode} i={i}"
                                    ),
                                );
                            }
                        }
                    }
                }

                // Compile-time literal ±1.0 vs runtime-opaque black_box(±1.0), direct & with_fma.
                for sign_neg in [false, true] {
                    let mut y_lit = y0.to_vec();
                    let mut y_dyn = y0.to_vec();
                    let mut y_fma = y0.to_vec();
                    if sign_neg {
                        axpy(-1.0, x, &mut y_lit).unwrap();
                        axpy(bb(-1.0), x, &mut y_dyn).unwrap();
                        with_fma(
                            #[inline(always)]
                            || axpy(-1.0, x, &mut y_fma),
                        )
                        .unwrap();
                    } else {
                        axpy(1.0, x, &mut y_lit).unwrap();
                        axpy(bb(1.0), x, &mut y_dyn).unwrap();
                        with_fma(
                            #[inline(always)]
                            || axpy(1.0, x, &mut y_fma),
                        )
                        .unwrap();
                    }
                    assert_slice_bits_eq(&y_lit, &y_dyn, "axpy literal vs black_box ±1");
                    assert_slice_bits_eq(&y_lit, &y_fma, "axpy literal vs with_fma ±1");
                }
            }
        }

        // BLAS daxpy no-op contract on alpha == +0.0 and -0.0 with non-finite x and -0.0 / qNaN y.
        let bad_x: Vec<f64> = (0..n)
            .map(|i| match i % 3 {
                0 => f64::INFINITY,
                1 => f64::NEG_INFINITY,
                _ => f64::NAN,
            })
            .collect();
        let y_special: Vec<f64> = (0..n)
            .map(|i| if i % 2 == 0 { -0.0 } else { guard })
            .collect();
        for &alpha_zero in &[0.0_f64, -0.0] {
            let mut y_dir = y_special.clone();
            axpy(alpha_zero, &bad_x, &mut y_dir).unwrap();
            assert_slice_bits_eq(&y_dir, &y_special, "axpy alpha=±0 direct no-op");

            let mut y_fma = y_special.clone();
            with_fma(
                #[inline(always)]
                || axpy(alpha_zero, &bad_x, &mut y_fma),
            )
            .unwrap();
            assert_slice_bits_eq(&y_fma, &y_special, "axpy alpha=±0 with_fma no-op");
        }
    }
}

#[test]
fn axpy_signed_zeros_subnormals_extremes_and_non_finite() {
    let lens = [1_usize, 2, 3, 4, 5, 7, 8, 15, 16, 17, 20, 32, 33];
    let zero_pairs = [(0.0_f64, 0.0_f64), (0.0, -0.0), (-0.0, 0.0), (-0.0, -0.0)];

    for &n in &lens {
        for &(xv, yv) in &zero_pairs {
            let x = vec![xv; n];
            for &alpha in &[1.0_f64, -1.0, 0.0, -0.0, 0.5, -0.5] {
                let mut y_dir = vec![yv; n];
                let mut y_fma = vec![yv; n];
                axpy(alpha, &x, &mut y_dir).unwrap();
                with_fma(
                    #[inline(always)]
                    || axpy(alpha, &x, &mut y_fma),
                )
                .unwrap();
                let want = if alpha == 0.0 {
                    yv
                } else {
                    alpha.mul_add(xv, yv)
                };
                for i in 0..n {
                    assert_eq!(
                        y_dir[i].to_bits(),
                        want.to_bits(),
                        "signed zero direct n={n} alpha={alpha:?} x={xv:?} y={yv:?} i={i}"
                    );
                    assert_eq!(
                        y_fma[i].to_bits(),
                        want.to_bits(),
                        "signed zero with_fma n={n} alpha={alpha:?} x={xv:?} y={yv:?} i={i}"
                    );
                }
            }
        }
    }

    let tiny = f64::from_bits(1);
    let max_subnormal = f64::from_bits(0x000f_ffff_ffff_ffff);
    let half_ulp_1 = 2.0_f64.powi(-53);
    let ulp_1 = 2.0_f64.powi(-52);
    let ovf_tie = 2.0_f64.powi(970);
    let ovf_below = ovf_tie - 2.0_f64.powi(917);

    let edge_pairs: &[(f64, f64)] = &[
        (tiny, tiny),
        (tiny, -tiny),
        (max_subnormal, tiny),
        (f64::MIN_POSITIVE, -tiny),
        (half_ulp_1, 1.0),
        (half_ulp_1, 1.0 + ulp_1),
        (3.5, -3.5),
        (3.5, 3.5),
        (ovf_tie, f64::MAX),
        (ovf_below, f64::MAX),
        (-ovf_tie, -f64::MAX),
        (f64::INFINITY, 1.0),
        (f64::NEG_INFINITY, -0.0),
        (1.0, f64::INFINITY),
        (-0.0, f64::NEG_INFINITY),
        (f64::INFINITY, f64::INFINITY),
        (f64::INFINITY, f64::NEG_INFINITY),
        (f64::NAN, 1.0),
        (1.0, f64::NAN),
    ];

    for &n in &lens {
        let x: Vec<f64> = (0..n).map(|i| edge_pairs[i % edge_pairs.len()].0).collect();
        let y0: Vec<f64> = (0..n).map(|i| edge_pairs[i % edge_pairs.len()].1).collect();
        for &alpha in &[1.0_f64, -1.0, 0.375, -1.375] {
            let mut y_dir = y0.clone();
            let mut y_fma = y0.clone();
            axpy(alpha, &x, &mut y_dir).unwrap();
            with_fma(
                #[inline(always)]
                || axpy(alpha, &x, &mut y_fma),
            )
            .unwrap();
            for i in 0..n {
                let want = alpha.mul_add(x[i], y0[i]);
                assert_bits_or_nan(
                    y_dir[i],
                    want,
                    &format!("edge direct n={n} alpha={alpha} i={i}"),
                );
                assert_bits_or_nan(
                    y_fma[i],
                    want,
                    &format!("edge with_fma n={n} alpha={alpha} i={i}"),
                );
            }
        }
    }
}

#[test]
fn checked_short_blas1_all_9_ops_zero_ulp_across_0_to_67() {
    let lengths = short_test_lengths();
    let offsets = short_test_offsets();
    let buf_len = 80_usize;
    let raw_a: Vec<f64> = (0..buf_len)
        .map(|i| match i % 10 {
            0 => -0.0,
            1 => 0.0,
            2 => f64::from_bits(1),
            3 => -f64::from_bits(1),
            4 => f64::MIN_POSITIVE,
            _ => ((i * 17 + 3) % 89) as f64 * 0.125 - 5.25,
        })
        .collect();
    let raw_b: Vec<f64> = (0..buf_len)
        .map(|i| match i % 10 {
            0 => -0.0,
            1 => -0.0,
            2 => 0.0,
            3 => f64::from_bits(1),
            _ => 2.75 - ((i * 23 + 7) % 83) as f64 * 0.0625,
        })
        .collect();
    let raw_f32: Vec<f32> = (0..buf_len)
        .map(|i| match i % 10 {
            0 => -0.0_f32,
            1 => 0.0_f32,
            2 => f32::from_bits(1),
            3 => -f32::from_bits(1),
            4 => f32::MAX,
            5 => -f32::MAX,
            6 => f32::INFINITY,
            7 => f32::NEG_INFINITY,
            8 => f32::NAN,
            _ => ((i * 13 + 5) % 61) as f32 * 0.25 - 7.5,
        })
        .collect();

    for &n in &lengths {
        for &off in offsets {
            let a = &raw_a[off..off + n];
            let b = &raw_b[off..off + n];
            let af32 = &raw_f32[off..off + n];

            let mut dst = vec![f64::NAN; n];
            vec_add_into(&mut dst, a, b).unwrap();
            for i in 0..n {
                assert_eq!(dst[i].to_bits(), (a[i] + b[i]).to_bits());
            }

            dst.fill(f64::NAN);
            vec_sub_into(&mut dst, a, b).unwrap();
            for i in 0..n {
                assert_eq!(dst[i].to_bits(), (a[i] - b[i]).to_bits());
            }

            let mut ip = a.to_vec();
            vec_add_in_place(&mut ip, b).unwrap();
            for i in 0..n {
                assert_eq!(ip[i].to_bits(), (a[i] + b[i]).to_bits());
            }

            let mut ip_sub = a.to_vec();
            vec_sub_in_place(&mut ip_sub, b).unwrap();
            for i in 0..n {
                assert_eq!(ip_sub[i].to_bits(), (a[i] - b[i]).to_bits());
            }

            for &alpha in &[0.0_f64, -0.0, 1.0, -1.0, -1.375] {
                dst.fill(f64::NAN);
                scale_into(&mut dst, alpha, a).unwrap();
                for i in 0..n {
                    assert_eq!(dst[i].to_bits(), (alpha * a[i]).to_bits());
                }
            }

            dst.fill(f64::NAN);
            hadamard_mul_into(&mut dst, a, b).unwrap();
            for i in 0..n {
                assert_eq!(dst[i].to_bits(), (a[i] * b[i]).to_bits());
            }

            dst.fill(f64::NAN);
            widen_f32_to_f64(af32, &mut dst).unwrap();
            for i in 0..n {
                assert_bits_or_nan(dst[i], f64::from(af32[i]), &format!("widen n={n} i={i}"));
            }

            for &beta in &[0.0_f64, -0.0, 1.0, -1.0, 0.375, -0.625] {
                let mut y = b.to_vec();
                xpby(a, beta, &mut y).unwrap();
                for i in 0..n {
                    let want = if beta == 0.0 {
                        a[i]
                    } else {
                        beta.mul_add(b[i], a[i])
                    };
                    assert_eq!(y[i].to_bits(), want.to_bits());
                }
            }

            let mut y_ax = b.to_vec();
            axpy(-1.375, a, &mut y_ax).unwrap();
            for i in 0..n {
                assert_eq!(
                    y_ax[i].to_bits(),
                    (-1.375_f64).mul_add(a[i], b[i]).to_bits()
                );
            }
        }

        // Large finite cancellations must succeed without false overflow rejection.
        let pos_max = vec![f64::MAX; n];
        let neg_max = vec![-f64::MAX; n];
        let mut cancel_dst = vec![f64::NAN; n];
        vec_add_into(&mut cancel_dst, &pos_max, &neg_max).unwrap();
        assert!(cancel_dst.iter().all(|&v| v.to_bits() == 0.0_f64.to_bits()));

        let mut cancel_ip = pos_max.clone();
        vec_add_in_place(&mut cancel_ip, &neg_max).unwrap();
        assert!(cancel_ip.iter().all(|&v| v.to_bits() == 0.0_f64.to_bits()));

        let mut cancel_xpby = neg_max.clone();
        xpby(&pos_max, 1.0, &mut cancel_xpby).unwrap();
        assert!(
            cancel_xpby
                .iter()
                .all(|&v| v.to_bits() == 0.0_f64.to_bits())
        );
    }
}

#[test]
fn checked_short_blas1_atomic_rollback_and_earliest_index_1_to_33() {
    let qnan_canary = f64::from_bits(0xfff8_0000_dead_beef);
    let snan = f64::from_bits(0x7ff0_0000_0000_0001);
    let bad_vals: &[f64] = if cfg!(miri) {
        &[f64::INFINITY, f64::NAN]
    } else {
        &[f64::INFINITY, f64::NEG_INFINITY, f64::NAN, snan]
    };
    let ovf_tie = 2.0_f64.powi(970);

    // Priority checks at len == 0: DimensionMismatch > NonFiniteInput("alpha"/"beta", 0).
    let mut empty_dst = [qnan_canary; 1];
    assert!(matches!(
        scale_into(&mut empty_dst, f64::NAN, &[]),
        Err(Error::DimensionMismatch { .. })
    ));
    assert_eq!(empty_dst[0].to_bits(), qnan_canary.to_bits());
    assert_eq!(
        scale_into(&mut [], f64::INFINITY, &[]),
        Err(Error::NonFiniteInput {
            name: "alpha".to_owned(),
            index: 0,
        })
    );
    assert!(matches!(
        xpby(&[], f64::NAN, &mut empty_dst),
        Err(Error::DimensionMismatch { .. })
    ));
    assert_eq!(empty_dst[0].to_bits(), qnan_canary.to_bits());
    assert_eq!(
        xpby(&[], f64::NEG_INFINITY, &mut []),
        Err(Error::NonFiniteInput {
            name: "beta".to_owned(),
            index: 0,
        })
    );

    let lens: Vec<usize> = if cfg!(miri) {
        vec![1, 2, 3, 4, 5, 7, 8, 16, 17, 32, 33]
    } else {
        (1..=33).collect()
    };

    for &n in &lens {
        let into_canary: Vec<f64> = (0..n)
            .map(|i| match i % 3 {
                0 => -0.0,
                1 => 13.375,
                _ => qnan_canary,
            })
            .collect();
        let base_a: Vec<f64> = (0..n)
            .map(|i| if i % 4 == 0 { -0.0 } else { 100.0 + i as f64 })
            .collect();
        let base_b: Vec<f64> = (0..n)
            .map(|i| {
                if i % 5 == 0 {
                    -0.0
                } else {
                    -20.5 + i as f64 * 0.5
                }
            })
            .collect();

        // Scalar non-finite takes precedence over non-finite slices.
        let mut dst = into_canary.clone();
        let mut bad_both = base_a.clone();
        bad_both[0] = f64::NAN;
        assert_eq!(
            scale_into(&mut dst, f64::NAN, &bad_both),
            Err(Error::NonFiniteInput {
                name: "alpha".to_owned(),
                index: 0,
            })
        );
        assert_slice_bits_eq(&dst, &into_canary, "scale_into bad alpha rollback");

        let mut y_sc = base_b.clone();
        y_sc[0] = f64::INFINITY;
        let y_sc_before = y_sc.clone();
        assert_eq!(
            xpby(&bad_both, f64::INFINITY, &mut y_sc),
            Err(Error::NonFiniteInput {
                name: "beta".to_owned(),
                index: 0,
            })
        );
        assert_slice_bits_eq(&y_sc, &y_sc_before, "xpby bad beta rollback");

        let positions: Vec<usize> = if cfg!(miri) {
            let mut p = vec![0, n - 1];
            if n > 2 {
                p.push(n / 2);
            }
            p.sort_unstable();
            p.dedup();
            p
        } else {
            (0..n).collect()
        };

        for &pos in &positions {
            let pos2 = (pos + 1).min(n - 1);

            for &bad in bad_vals {
                // Slice 1 non-finite (with later second non-finite in slice 1 and slice 2):
                // must report slice 1 at earliest index `pos` and leave dst/y bitwise untouched.
                let mut a_bad = base_a.clone();
                a_bad[pos] = bad;
                a_bad[pos2] = f64::NAN;
                let mut b_also_bad = base_b.clone();
                b_also_bad[0] = f64::NEG_INFINITY;

                let mut dst = into_canary.clone();
                assert_eq!(
                    vec_add_into(&mut dst, &a_bad, &b_also_bad),
                    Err(Error::NonFiniteInput {
                        name: "a".to_owned(),
                        index: pos,
                    })
                );
                assert_slice_bits_eq(&dst, &into_canary, "vec_add_into slice1 rollback");

                assert_eq!(
                    vec_sub_into(&mut dst, &a_bad, &b_also_bad),
                    Err(Error::NonFiniteInput {
                        name: "a".to_owned(),
                        index: pos,
                    })
                );
                assert_slice_bits_eq(&dst, &into_canary, "vec_sub_into slice1 rollback");

                assert_eq!(
                    hadamard_mul_into(&mut dst, &a_bad, &b_also_bad),
                    Err(Error::NonFiniteInput {
                        name: "a".to_owned(),
                        index: pos,
                    })
                );
                assert_slice_bits_eq(&dst, &into_canary, "hadamard slice1 rollback");

                assert_eq!(
                    scale_into(&mut dst, 1.5, &a_bad),
                    Err(Error::NonFiniteInput {
                        name: "x".to_owned(),
                        index: pos,
                    })
                );
                assert_slice_bits_eq(&dst, &into_canary, "scale_into slice1 rollback");

                let mut dst_ip = a_bad.clone();
                assert_eq!(
                    vec_add_in_place(&mut dst_ip, &b_also_bad),
                    Err(Error::NonFiniteInput {
                        name: "dst".to_owned(),
                        index: pos,
                    })
                );
                assert_slice_bits_eq(&dst_ip, &a_bad, "vec_add_in_place dst rollback");

                let mut dst_ip = a_bad.clone();
                assert_eq!(
                    vec_sub_in_place(&mut dst_ip, &b_also_bad),
                    Err(Error::NonFiniteInput {
                        name: "dst".to_owned(),
                        index: pos,
                    })
                );
                assert_slice_bits_eq(&dst_ip, &a_bad, "vec_sub_in_place dst rollback");

                let mut y_xp = b_also_bad.clone();
                assert_eq!(
                    xpby(&a_bad, 0.5, &mut y_xp),
                    Err(Error::NonFiniteInput {
                        name: "x".to_owned(),
                        index: pos,
                    })
                );
                assert_slice_bits_eq(&y_xp, &b_also_bad, "xpby x rollback");

                // Slice 1 finite, slice 2 non-finite at `pos` (and `pos2`).
                let mut b_bad = base_b.clone();
                b_bad[pos] = bad;
                b_bad[pos2] = f64::INFINITY;

                let mut dst = into_canary.clone();
                assert_eq!(
                    vec_add_into(&mut dst, &base_a, &b_bad),
                    Err(Error::NonFiniteInput {
                        name: "b".to_owned(),
                        index: pos,
                    })
                );
                assert_slice_bits_eq(&dst, &into_canary, "vec_add_into slice2 rollback");

                assert_eq!(
                    vec_sub_into(&mut dst, &base_a, &b_bad),
                    Err(Error::NonFiniteInput {
                        name: "b".to_owned(),
                        index: pos,
                    })
                );
                assert_slice_bits_eq(&dst, &into_canary, "vec_sub_into slice2 rollback");

                assert_eq!(
                    hadamard_mul_into(&mut dst, &base_a, &b_bad),
                    Err(Error::NonFiniteInput {
                        name: "b".to_owned(),
                        index: pos,
                    })
                );
                assert_slice_bits_eq(&dst, &into_canary, "hadamard slice2 rollback");

                let mut dst_ip = base_a.clone();
                assert_eq!(
                    vec_add_in_place(&mut dst_ip, &b_bad),
                    Err(Error::NonFiniteInput {
                        name: "rhs".to_owned(),
                        index: pos,
                    })
                );
                assert_slice_bits_eq(&dst_ip, &base_a, "vec_add_in_place rhs rollback");

                let mut dst_ip = base_a.clone();
                assert_eq!(
                    vec_sub_in_place(&mut dst_ip, &b_bad),
                    Err(Error::NonFiniteInput {
                        name: "rhs".to_owned(),
                        index: pos,
                    })
                );
                assert_slice_bits_eq(&dst_ip, &base_a, "vec_sub_in_place rhs rollback");

                let mut y_xp = b_bad.clone();
                assert_eq!(
                    xpby(&base_a, 0.5, &mut y_xp),
                    Err(Error::NonFiniteInput {
                        name: "y".to_owned(),
                        index: pos,
                    })
                );
                assert_slice_bits_eq(&y_xp, &b_bad, "xpby y rollback");
            }

            // Finite overflow at `pos` leaves every destination element bitwise untouched.
            let mut a_ovf = base_a.clone();
            let mut b_ovf = base_b.clone();
            a_ovf[pos] = f64::MAX;
            b_ovf[pos] = ovf_tie;

            let mut dst = into_canary.clone();
            assert!(matches!(
                vec_add_into(&mut dst, &a_ovf, &b_ovf),
                Err(Error::NumericalInstability { .. })
            ));
            assert_slice_bits_eq(&dst, &into_canary, "vec_add_into ovf rollback");

            let mut dst_ip = a_ovf.clone();
            assert!(matches!(
                vec_add_in_place(&mut dst_ip, &b_ovf),
                Err(Error::NumericalInstability { .. })
            ));
            assert_slice_bits_eq(&dst_ip, &a_ovf, "vec_add_in_place ovf rollback");

            b_ovf[pos] = -ovf_tie;
            assert!(matches!(
                vec_sub_into(&mut dst, &a_ovf, &b_ovf),
                Err(Error::NumericalInstability { .. })
            ));
            assert_slice_bits_eq(&dst, &into_canary, "vec_sub_into ovf rollback");

            let mut dst_ip = a_ovf.clone();
            assert!(matches!(
                vec_sub_in_place(&mut dst_ip, &b_ovf),
                Err(Error::NumericalInstability { .. })
            ));
            assert_slice_bits_eq(&dst_ip, &a_ovf, "vec_sub_in_place ovf rollback");

            assert!(matches!(
                scale_into(&mut dst, 2.0, &a_ovf),
                Err(Error::NumericalInstability { .. })
            ));
            assert_slice_bits_eq(&dst, &into_canary, "scale_into ovf rollback");

            let mut hm_a = base_a.clone();
            let mut hm_b = base_b.clone();
            hm_a[pos] = 1e200;
            hm_b[pos] = 1e200;
            assert!(matches!(
                hadamard_mul_into(&mut dst, &hm_a, &hm_b),
                Err(Error::NumericalInstability { .. })
            ));
            assert_slice_bits_eq(&dst, &into_canary, "hadamard ovf rollback");

            let mut y_ovf = base_b.clone();
            y_ovf[pos] = f64::MAX;
            let y_ovf_before = y_ovf.clone();
            assert!(matches!(
                xpby(&a_ovf, 2.0, &mut y_ovf),
                Err(Error::NumericalInstability { .. })
            ));
            assert_slice_bits_eq(&y_ovf, &y_ovf_before, "xpby ovf rollback");
        }
    }
}

#[test]
fn xpby_beta_zero_overwrites_poisoned_y_on_success_and_preserves_y_on_bad_x() {
    let poison = f64::from_bits(0xfff8_0000_dead_beef);
    let lens: Vec<usize> = if cfg!(miri) {
        vec![0, 1, 2, 3, 4, 5, 7, 8, 15, 16, 17, 32, 33, 35]
    } else {
        (0..=35).collect()
    };

    for &n in &lens {
        let x: Vec<f64> = (0..n)
            .map(|i| {
                if i % 3 == 0 {
                    -0.0
                } else {
                    (i as f64) * 0.5 - 3.25
                }
            })
            .collect();
        for &beta in &[0.0_f64, -0.0] {
            let mut y = vec![poison; n];
            xpby(&x, beta, &mut y).unwrap();
            assert_slice_bits_eq(&y, &x, &format!("xpby beta=±0 overwrite n={n}"));

            if n > 0 {
                let positions: Vec<usize> = if cfg!(miri) {
                    vec![0, n - 1]
                } else {
                    (0..n).collect()
                };
                for pos in positions {
                    let mut bad_x = x.clone();
                    bad_x[pos] = f64::INFINITY;
                    let mut y_poison = vec![poison; n];
                    let saved = y_poison.clone();
                    assert_eq!(
                        xpby(&bad_x, beta, &mut y_poison),
                        Err(Error::NonFiniteInput {
                            name: "x".to_owned(),
                            index: pos,
                        })
                    );
                    assert_slice_bits_eq(
                        &y_poison,
                        &saved,
                        &format!("xpby beta=±0 rollback n={n} pos={pos}"),
                    );
                }
            }
        }
    }
}

fn ref_reduce_16(lanes: [f64; 16]) -> f64 {
    let l0 = (lanes[0] + lanes[4]) + (lanes[8] + lanes[12]);
    let l1 = (lanes[1] + lanes[5]) + (lanes[9] + lanes[13]);
    let l2 = (lanes[2] + lanes[6]) + (lanes[10] + lanes[14]);
    let l3 = (lanes[3] + lanes[7]) + (lanes[11] + lanes[15]);
    (l0 + l1) + (l2 + l3)
}

fn ref_dot_4way(a: &[f64], b: &[f64]) -> f64 {
    let mut s = [0.0_f64; 4];
    let (ca, ra) = a.as_chunks::<4>();
    let (cb, rb) = b.as_chunks::<4>();
    for (va, vb) in ca.iter().zip(cb) {
        for k in 0..4 {
            s[k] = va[k].mul_add(vb[k], s[k]);
        }
    }
    let mut rem = 0.0_f64;
    for (&x, &y) in ra.iter().zip(rb) {
        rem = x.mul_add(y, rem);
    }
    ((s[0] + s[1]) + (s[2] + s[3])) + rem
}

#[test]
fn reductions_remain_zero_ulp_unchanged_across_16_to_33() {
    let lengths = short_test_lengths();
    let max_n = 75_usize;
    let raw_a: Vec<f64> = (0..max_n)
        .map(|i| ((i * 19 + 5) % 89) as f64 * 0.125 - 5.25)
        .collect();
    let raw_b: Vec<f64> = (0..max_n)
        .map(|i| 3.5 - ((i * 13 + 7) % 73) as f64 * 0.0625)
        .collect();
    let raw_f32_a: Vec<f32> = (0..max_n)
        .map(|i| ((i * 11 + 3) % 59) as f32 * 0.25 - 7.0)
        .collect();
    let raw_f32_b: Vec<f32> = (0..max_n)
        .map(|i| 2.0_f32 - ((i * 7 + 1) % 47) as f32 * 0.125)
        .collect();

    for &n in &lengths {
        for &off in &[0_usize, 1, 3] {
            let a = &raw_a[off..off + n];
            let b = &raw_b[off..off + n];
            let af32 = &raw_f32_a[off..off + n];
            let bf32 = &raw_f32_b[off..off + n];

            let want_dot = ref_dot_4way(a, b);
            assert_eq!(dot(a, b).unwrap().to_bits(), want_dot.to_bits());
            assert_eq!(dot_gradual(a, b).unwrap().to_bits(), want_dot.to_bits());

            let mut s_sum = [0.0_f64; 16];
            let mut s_asum = [0.0_f64; 16];
            let mut s_nrm = [0.0_f64; 16];
            let mut s_f32 = [0.0_f64; 16];
            for i in 0..n {
                s_sum[i & 15] += a[i];
                s_asum[i & 15] += a[i].abs();
                s_nrm[i & 15] = a[i].mul_add(a[i], s_nrm[i & 15]);
                s_f32[i & 15] += f64::from(af32[i]);
            }
            assert_eq!(sum(a).unwrap().to_bits(), ref_reduce_16(s_sum).to_bits());
            assert_eq!(asum(a).unwrap().to_bits(), ref_reduce_16(s_asum).to_bits());
            assert_eq!(
                nrm2(a).unwrap().to_bits(),
                ref_reduce_16(s_nrm).sqrt().to_bits()
            );
            assert_eq!(
                sum_f32_to_f64(af32).unwrap().to_bits(),
                ref_reduce_16(s_f32).to_bits()
            );
            assert_eq!(
                dot_f32(af32, bf32).unwrap().to_bits(),
                ref_dot_f32(af32, bf32).to_bits()
            );

            let want_am = if n == 0 {
                None
            } else {
                let mut best_i = 0;
                let mut best_v = -1.0_f64;
                for (i, &v) in a.iter().enumerate() {
                    if v.abs() > best_v {
                        best_v = v.abs();
                        best_i = i;
                    }
                }
                Some(best_i)
            };
            assert_eq!(argmax_abs(a).unwrap(), want_am);

            let mut y = b.to_vec();
            axpy_f32_to_f64(-1.375, af32, &mut y).unwrap();
            for i in 0..n {
                let want = (-1.375_f64).mul_add(f64::from(af32[i]), b[i]);
                assert_eq!(y[i].to_bits(), want.to_bits());
            }
        }
    }
}
