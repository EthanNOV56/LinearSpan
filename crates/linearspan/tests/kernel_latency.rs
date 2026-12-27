//! Run with --release --features serde,rayon --test kernel_latency -- --ignored --nocapture.
//! Pin serial measurements to one core and the concurrent case to four cores.
#![forbid(unsafe_code)]
#![allow(
    clippy::print_stdout,
    reason = "The ignored latency benchmarks report samples to stdout"
)]

use linearspan::{Mat, Par, Workspace, blas};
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
use std::{hint::black_box as bb, time::Instant};

fn time<T>(name: &str, calls: usize, mut run: impl FnMut() -> T) {
    bb(run());
    let mut samples = [0; 15];
    for t in &mut samples {
        let start = Instant::now();
        for _ in 0..calls {
            bb(run());
        }
        *t = start.elapsed().as_nanos();
    }
    samples.sort_unstable();
    println!("{name} {:.2} ns/call", samples[7] as f64 / calls as f64);
}

#[test]
#[ignore = "pinned release measurements for #3 and #7"]
fn matrix_products() {
    for n in [1, 2, 3, 4, 8, 16, 32, 64, 128, 256] {
        let a = Mat::from_fn(n, n, |i, j| (i + j) as f64 + 0.125);
        let b = Mat::from_fn(n, n, |i, j| (i + j) as f64 + 0.625);
        let (a, b) = (a.as_ref(), b.as_ref());
        let mut out = Mat::zeros(n, n);
        let mut ws = Workspace::new();
        let calls = if n <= 8 {
            100_000
        } else {
            (16_000_000 / n.pow(3)).max(4)
        };
        if n <= 8 {
            time(&format!("gemm_{n}"), calls, || {
                blas::gemm(bb(a), bb(b), Par::Seq).unwrap()
            });
        }
        time(&format!("into_{n}"), calls, || {
            blas::gemm_into(0., bb(out.as_mut()), 1., bb(a), bb(b), Par::Seq, &mut ws).unwrap()
        });
        assert_eq!(
            out[(0, 0)],
            (0..n).map(|k| a[(0, k)] * b[(k, 0)]).sum::<f64>()
        );
    }
}

#[cfg(feature = "dense")]
fn design() -> Mat<f64> {
    let mut s = 42u64;
    let a = Mat::from_fn(100, 100, |_, _| {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        2. * (s as f64 / u64::MAX as f64) - 1.
    });
    Mat::from_fn(100, 100, |i, j| {
        0.5 * (a[(i, j)] + a[(j, i)]) + if i == j { 25. } else { 0. }
    })
}

#[cfg(feature = "dense")]
#[test]
#[ignore = "pinned release measurements for #5"]
fn determinant() {
    use linearspan::Lu;
    println!("Lu size {} bytes", size_of::<Lu>());
    let a = design();
    let factor = || Lu::factor_with_par(bb(a.as_ref()), Par::Seq).unwrap();
    time("factor", 100, factor);
    time("factor_and_read", 100, || bb(factor()).log_abs_det());
    let lu = factor();
    // Each clone has an untouched cache. Exclude cloning and destruction.
    let mut samples = [0; 25];
    for elapsed in &mut samples {
        let fresh = vec![lu.clone(); 64];
        let start = Instant::now();
        for f in &fresh {
            bb(bb(f).log_abs_det());
        }
        *elapsed = start.elapsed().as_nanos();
    }
    samples.sort_unstable();
    println!("first_read {:.2} ns/call", samples[12] as f64 / 64.);
    let (sign, log) = lu.log_abs_det();
    assert_eq!(sign, 1.);
    assert!((log - 320.4159763296495).abs() < 1e-12);
    time("reuse", 10_000, || bb(&lu).log_abs_det());
}

#[cfg(feature = "dense")]
#[test]
#[ignore = "run on four cores for #5"]
fn concurrent() {
    let lu = linearspan::Lu::factor_with_par(design().as_ref(), Par::Seq).unwrap();
    let start = std::sync::Barrier::new(4);
    std::thread::scope(|scope| {
        for _ in 0..4 {
            scope.spawn(|| {
                start.wait();
                time("shared_read", 100_000, || bb(&lu).log_abs_det());
            });
        }
    });
}

#[cfg(feature = "sparse")]
#[test]
#[ignore = "pinned release measurements for #6"]
fn hp_filter() {
    use linearspan::BandedCholesky;
    for n in [250, 10_000] {
        let y: Vec<_> = (0..n).map(|i| 10. + (i as f64 / 8.).sin()).collect();
        for lambda in [0., 1600., 14400.] {
            let mut data = [vec![1.; n], vec![0.; n - 1], vec![0.; n - 2]];
            let d = [1., -2., 1.];
            for j in 0..n - 2 {
                for k in 0..3 {
                    for t in 0..=k {
                        data[k - t][j + t] += lambda * d[k] * d[t];
                    }
                }
            }
            let bands = data.each_ref().map(Vec::as_slice);
            let factor = BandedCholesky::factor(&bands).unwrap();
            let mut out = vec![0.; n];
            let calls = if n == 250 { 500 } else { 20 };
            time(&format!("factor_{n}_{lambda}"), calls, || {
                BandedCholesky::factor(bb(&bands)).unwrap()
            });
            time(&format!("solve_{n}_{lambda}"), calls, || {
                factor.solve_into(bb(&y), bb(&mut out)).unwrap()
            });
            let mut ws = Workspace::new();
            time(&format!("refined_{n}_{lambda}"), calls, || {
                factor
                    .solve_refined_into(&bands, bb(&y), bb(&mut out), &mut ws)
                    .unwrap()
            });
            for (i, &rhs) in y.iter().enumerate() {
                let ax = (i.saturating_sub(2)..(i + 3).min(n))
                    .map(|j| bands[i.abs_diff(j)][i.min(j)] * out[j])
                    .sum::<f64>();
                assert!((ax - rhs).abs() < 1e-9);
            }
        }
    }
}

#[test]
#[ignore = "pinned release measurements for #4"]
fn grouped_sums() {
    use linearspan::{NeumaierSum, neumaier_sum};
    const GROUPS: usize = 64;
    let terms: Vec<_> = (0..8192).map(|i| (i % 17) as f64 - 7.5).collect();
    let codes: Vec<_> = (0..terms.len()).map(|i| i % GROUPS).collect();
    time("slice", 200, || neumaier_sum(bb(&terms)).unwrap());
    time("incremental", 200, || {
        let mut state = NeumaierSum::new();
        for &x in bb(&terms) {
            state.add(x).unwrap();
        }
        state.finish().unwrap()
    });
    let interleaved = || {
        let mut groups = [NeumaierSum::new(); GROUPS];
        for (&x, &g) in bb(&terms).iter().zip(bb(&codes)) {
            groups[g].add(x).unwrap();
        }
        groups.map(|s| s.finish().unwrap())
    };
    time("interleaved", 200, interleaved);
    let mut packed = vec![0.; terms.len()];
    let mut pack_and_sum = || {
        let mut next = std::array::from_fn::<_, GROUPS, _>(|g| g * (terms.len() / GROUPS));
        for (&x, &g) in bb(&terms).iter().zip(bb(&codes)) {
            packed[next[g]] = x;
            next[g] += 1;
        }
        packed
            .as_chunks::<128>()
            .0
            .first_chunk::<GROUPS>()
            .unwrap()
            .each_ref()
            .map(|group| neumaier_sum(group).unwrap())
    };
    time("pack_and_sum", 200, &mut pack_and_sum);
    assert_eq!(interleaved(), pack_and_sum());
}

#[cfg(feature = "dense")]
#[test]
#[ignore = "pinned release measurements for #10"]
fn packed_cholesky_vs_dense() {
    use linearspan::{
        Cholesky, Col, cholesky_packed_lower_in_place, packed_lower_len,
        trsv_packed_lower_in_place, trsv_packed_lower_t_in_place,
    };

    for n in [4, 8, 16] {
        let len = packed_lower_len(n).unwrap();
        let mut packed_src = vec![0.0_f64; len];
        let dense_src = Mat::from_fn(n, n, |i, j| {
            let v = if i == j {
                (n as f64) + 2.0
            } else {
                (((i.min(j) * 7 + i.max(j) * 13 + 1) % 19) as f64 - 9.0) * 0.05
            };
            if i >= j {
                packed_src[i * (i + 1) / 2 + j] = v;
            }
            v
        });
        let rhs_src: Vec<f64> = (0..n).map(|i| (i as f64 + 1.0) * 0.25).collect();
        let rhs_col = Col::from_slice(&rhs_src);
        let mut packed_work = packed_src.clone();
        let mut packed_rhs = rhs_src.clone();
        let mut dense_work = dense_src.clone();
        let mut dense_out = Col::zeros(n);
        let mut ws = Workspace::new();
        let calls = if n <= 8 { 50_000 } else { 10_000 };

        time(&format!("packed_chol_solve_{n}"), calls, || {
            packed_work.copy_from_slice(&packed_src);
            packed_rhs.copy_from_slice(&rhs_src);
            cholesky_packed_lower_in_place(n, bb(&mut packed_work)).unwrap();
            trsv_packed_lower_in_place(n, &packed_work, &mut packed_rhs).unwrap();
            trsv_packed_lower_t_in_place(n, &packed_work, &mut packed_rhs).unwrap();
            packed_rhs[0]
        });
        time(&format!("dense_chol_solve_{n}"), calls, || {
            dense_work.as_mut().copy_from(dense_src.as_ref()).unwrap();
            Cholesky::factor_in_place(bb(dense_work.as_mut()), Par::Seq, &mut ws).unwrap();
            Cholesky::solve_with_factor_into(
                dense_work.as_ref(),
                rhs_col.as_ref(),
                dense_out.as_mut(),
            )
            .unwrap();
            dense_out[0]
        });
        for i in 0..n {
            assert!((packed_rhs[i] - dense_out[i]).abs() < 1e-12);
        }
    }
}

#[test]
#[ignore = "pinned release measurements for #12"]
fn compensated_dot_vs_dot() {
    for len in [8, 64, 4096] {
        let a: Vec<f64> = (0..len)
            .map(|i| ((i * 37 + 5) % 97) as f64 / 48.0 - 1.0)
            .collect();
        let b: Vec<f64> = (0..len)
            .map(|i| ((i * 53 + 11) % 89) as f64 / 44.0 - 1.0)
            .collect();
        let calls = if len <= 64 { 200_000 } else { 5_000 };
        time(&format!("dot_{len}"), calls, || {
            blas::dot(bb(&a), bb(&b)).unwrap()
        });
        time(&format!("compensated_dot_{len}"), calls, || {
            blas::compensated_dot(bb(&a), bb(&b)).unwrap()
        });
        let d0 = blas::dot(&a, &b).unwrap();
        let d1 = blas::compensated_dot(&a, &b).unwrap();
        assert!((d0 - d1).abs() <= 1e-11 * (len as f64));
    }
}

#[test]
#[ignore = "pinned release measurements for #13"]
fn lower_trmm_vs_gemm() {
    for n in [16, 64] {
        let l = Mat::from_fn(n, n, |i, j| {
            if i >= j {
                (((i * 11 + j * 7 + 3) % 23) as f64 - 11.0) * 0.1 + if i == j { 2.0 } else { 0.0 }
            } else {
                0.0
            }
        });
        let z = Mat::from_fn(n, n, |i, j| {
            (((i * 17 + j * 5 + 1) % 29) as f64 - 14.0) * 0.1
        });
        let mut out_trmm = Mat::zeros(n, n);
        let mut out_gemm = Mat::zeros(n, n);
        let mut ws = Workspace::with_capacity_bytes(
            blas::trmm_workspace_bytes(n, n, Par::Seq)
                .unwrap()
                .max(64 * 1024),
        )
        .unwrap();
        let calls = if n == 16 { 5_000 } else { 200 };

        time(&format!("trmm_lower_left_{n}"), calls, || {
            blas::trmm_lower_left_into(
                bb(out_trmm.as_mut()),
                bb(l.as_ref()),
                bb(z.as_ref()),
                Par::Seq,
                &mut ws,
            )
            .unwrap();
            out_trmm[(0, 0)]
        });
        time(&format!("gemm_lower_left_{n}"), calls, || {
            blas::gemm_into(
                0.0,
                bb(out_gemm.as_mut()),
                1.0,
                bb(l.as_ref()),
                bb(z.as_ref()),
                Par::Seq,
                &mut ws,
            )
            .unwrap();
            out_gemm[(0, 0)]
        });
        assert!((out_trmm[(n - 1, n - 1)] - out_gemm[(n - 1, n - 1)]).abs() < 1e-11);

        time(&format!("trmm_lower_t_right_{n}"), calls, || {
            blas::trmm_lower_t_right_into(
                bb(out_trmm.as_mut()),
                bb(z.as_ref()),
                bb(l.as_ref()),
                Par::Seq,
                &mut ws,
            )
            .unwrap();
            out_trmm[(0, 0)]
        });
        time(&format!("gemm_lower_t_right_{n}"), calls, || {
            blas::gemm_into(
                0.0,
                bb(out_gemm.as_mut()),
                1.0,
                bb(z.as_ref()),
                bb(l.as_ref().transpose()),
                Par::Seq,
                &mut ws,
            )
            .unwrap();
            out_gemm[(0, 0)]
        });
        assert!((out_trmm[(n - 1, n - 1)] - out_gemm[(n - 1, n - 1)]).abs() < 1e-11);

        time(&format!("trmm_lower_lower_{n}"), calls, || {
            blas::trmm_lower_lower_into(
                bb(out_trmm.as_mut()),
                bb(l.as_ref()),
                bb(l.as_ref()),
                Par::Seq,
                &mut ws,
            )
            .unwrap();
            out_trmm[(n - 1, 0)]
        });
        time(&format!("gemm_lower_lower_{n}"), calls, || {
            blas::gemm_into(
                0.0,
                bb(out_gemm.as_mut()),
                1.0,
                bb(l.as_ref()),
                bb(l.as_ref()),
                Par::Seq,
                &mut ws,
            )
            .unwrap();
            out_gemm[(n - 1, 0)]
        });
        assert!((out_trmm[(n - 1, 0)] - out_gemm[(n - 1, 0)]).abs() < 1e-11);
    }
}

#[test]
#[ignore = "pinned release measurements for #14b"]
fn low_rank_plus_diag_vs_dense() {
    use linearspan::LowRankPlusDiag;

    let t = 16;
    let n = 256;
    let b = Mat::from_fn(t, n, |i, j| {
        (((i * 31 + j * 13 + 7) % 53) as f64 - 26.0) * 0.05
    });
    let diag: Vec<f64> = (0..n).map(|j| 0.5 + ((j % 11) as f64) * 0.1).collect();
    let v: Vec<f64> = (0..n)
        .map(|j| (((j * 19 + 3) % 41) as f64 - 20.0) * 0.1)
        .collect();
    let op = LowRankPlusDiag::with_diag(1.5, b.as_ref(), &diag).unwrap();

    let mut dense = Mat::zeros(n, n);
    let mut ws = Workspace::new();
    let mut out_lr = vec![0.0_f64; n];
    let mut out_dense = vec![0.0_f64; n];
    let mut lr_ws = Workspace::with_capacity_bytes(op.workspace_bytes()).unwrap();

    blas::syrk_plus_diag_into(dense.as_mut(), &diag, 1.5, b.as_ref(), Par::Seq, &mut ws).unwrap();

    time("low_rank_matvec_16x256", 20_000, || {
        op.matvec_into(bb(&v), bb(&mut out_lr), &mut lr_ws).unwrap();
        out_lr[0]
    });
    time("dense_syrk_and_gemv_16x256", 500, || {
        blas::syrk_plus_diag_into(
            bb(dense.as_mut()),
            &diag,
            1.5,
            bb(b.as_ref()),
            Par::Seq,
            &mut ws,
        )
        .unwrap();
        blas::gemv_into(0.0, bb(&mut out_dense), 1.0, dense.as_ref(), bb(&v)).unwrap();
        out_dense[0]
    });
    for i in 0..n {
        assert!((out_lr[i] - out_dense[i]).abs() < 1e-11);
    }

    let mut q_lr = 0.0;
    let mut q_dense = 0.0;
    time("low_rank_quad_form_16x256", 20_000, || {
        q_lr = op.quad_form_with_workspace(bb(&v), &mut lr_ws).unwrap();
        q_lr
    });
    time("dense_quad_form_16x256", 5_000, || {
        q_dense = blas::quad_form(bb(&v), bb(dense.as_ref())).unwrap();
        q_dense
    });
    assert!((q_lr - q_dense).abs() < 1e-10);
}
