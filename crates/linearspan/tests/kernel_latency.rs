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
#[cfg(feature = "sparse")]
use linearspan_sparse as _;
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
