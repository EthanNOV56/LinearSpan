//! Issue #2 depends on inlining across the BLAS crate boundary.
#![forbid(unsafe_code)]

use std::hint::black_box;
use std::time::Instant;

use linearspan_blas::dot;
use linearspan_core::Error;

fn inputs<const N: usize>() -> ([f64; N], [f64; N]) {
    let a = std::array::from_fn(|i| (i as f64 + 1.) / 7.);
    let b = std::array::from_fn(|i| (1. - i as f64) / 3.);
    (a, b)
}

// Evaluate each FMA chain separately so the compiler sees a different loop.
fn reference(a: &[f64], b: &[f64]) -> f64 {
    let end = a.len() / 4 * 4;
    let lane = |k| (k..end).step_by(4).fold(0., |s, i| a[i].mul_add(b[i], s));
    let tail = (end..a.len()).fold(0., |s, i| a[i].mul_add(b[i], s));
    ((lane(0) + lane(1)) + (lane(2) + lane(3))) + tail
}

#[test]
fn fixed_arrays_match_the_four_way_fma_order() {
    fn check<const N: usize>() {
        let (a, b) = inputs::<N>();
        let got = dot(black_box(&a), black_box(&b)).unwrap();
        assert_eq!(got.to_bits(), reference(&a, &b).to_bits(), "N={N}");
        assert!(matches!(
            dot(&a, &b[1..]),
            Err(Error::DimensionMismatch { expected, actual, .. }) if expected == N && actual == N - 1
        ));
    }
    assert_eq!(
        dot(black_box(&[]), black_box(&[])).unwrap().to_bits(),
        0.0_f64.to_bits()
    );
    check::<1>();
    check::<2>();
    check::<3>();
    check::<4>();
    check::<5>();
    check::<6>();
    check::<7>();
    check::<8>();
    check::<9>();
    check::<15>();
    check::<16>();
    check::<17>();
    check::<31>();
    check::<32>();
    check::<33>();
    check::<63>();
    check::<64>();
    check::<65>();
}

#[test]
#[ignore = "Run on a pinned CPU in release mode, see docs/developer/verification/benchmarks.md"]
fn short_dot_latency() {
    fn measure<const N: usize>() {
        const CALLS: usize = 1_000_000;
        let (a, b) = inputs::<N>();
        let mut samples = [0; 13];
        let mut last = 0.;
        for elapsed in &mut samples {
            let start = Instant::now();
            for _ in 0..CALLS {
                last = black_box(dot(black_box(&a), black_box(&b)).unwrap());
            }
            *elapsed = start.elapsed().as_nanos();
        }
        assert_eq!(last.to_bits(), reference(&a, &b).to_bits(), "N={N}");
        let measured = &mut samples[2..];
        measured.sort_unstable();
        let ns = measured[measured.len() / 2] as f64 / CALLS as f64;
        println!("N={N} ns/call={ns:.6} bits={:016x}", last.to_bits());
    }
    measure::<1>();
    measure::<2>();
    measure::<4>();
    measure::<8>();
    measure::<16>();
    measure::<32>();
}
