//! Paired `#59` finite-slice validation micro-benchmarks (`f64` & `f32`, 1T).
//!
//! Benchmarks `linearspan::core::validate_finite_slice` and
//! `linearspan::core::validate_finite_slice_f32` against idiomatic scalar
//! references (`slice.iter().all(|v| v.is_finite())` on clean slices and
//! `slice.iter().position(|v| !v.is_finite())` on non-finite hits) across
//! short, crossover, odd/unaligned, cache-resident, and DRAM-streaming lengths
//! with strict out-of-timer validation.

#![allow(
    clippy::print_stdout,
    reason = "CLI micro-benchmark harness writes timing tables and TSV rows to stdout"
)]

use std::hint::black_box;
use std::mem::size_of;

use linearspan::Error;
use linearspan::core::{validate_finite_slice, validate_finite_slice_f32};

use crate::bench::fmt_time;
use crate::timing::{Timing, pair};

const WARMUPS: usize = 2;
const SAMPLES: usize = 10;
const HIT_LEN: usize = 1_048_576;

/// `(len, slice_offset, inner_iters)` across short inline, SIMD/ZMM crossover,
/// odd unaligned (`65_537` at offset `1`), cache-resident, and DRAM regimes.
const CLEAN_CASES: &[(usize, usize, usize)] = &[
    (63, 0, 4_000),
    (64, 0, 4_000),
    (127, 0, 2_000),
    (128, 0, 2_000),
    (1_024, 0, 500),
    (16_384, 0, 64),
    (65_536, 0, 24),
    (65_537, 1, 24),
    (262_144, 0, 8),
    (1_048_576, 0, 4),
    (4_194_304, 0, 2),
];

#[derive(Clone, Copy)]
struct ValidateReporter {
    tsv: bool,
}

impl ValidateReporter {
    fn section(self, title: &str) {
        if self.tsv {
            return;
        }
        println!("\n=== {title} ===");
        println!(
            "{:<42} | {:<35} | {:<35} | {:>9} | Notes",
            "Workload", "linearspan med (min) GB/s", "scalar med (min) GB/s", "scalar/ls"
        );
        println!("{}", "-".repeat(146));
    }

    fn row(self, label: &str, ls: &Timing, sc: &Timing, bytes: usize, base: &str, notes: &str) {
        if self.tsv {
            println!(
                "micro\tvalidate\t1\t{label}\ttrue\t{}\t{}\t{}\t{}\t{base}\trequired\t1\tpass\t{}\t{}\t{}\t{}",
                ls.median_ns,
                ls.min_ns,
                sc.median_ns,
                sc.min_ns,
                sc.warmups,
                sc.inner,
                ls.raw(),
                sc.raw(),
            );
            return;
        }
        let gbps = |t: &Timing| format!("{:6.2} GB/s", (bytes as f64) / t.median_ns);
        println!(
            "{:<42} | {:>10} ({:>10}) {:>11} | {:>10} ({:>10}) {:>11} | {:>8.2}x | {notes}",
            label,
            fmt_time(ls.median_ns),
            fmt_time(ls.min_ns),
            gbps(ls),
            fmt_time(sc.median_ns),
            fmt_time(sc.min_ns),
            gbps(sc),
            sc.median_ns / ls.median_ns,
        );
    }
}

fn gen_finite<T: Copy>(len: usize, edges: &[T], fill: impl Fn(f64) -> T) -> Vec<T> {
    (0..len)
        .map(|i| {
            edges.get(i & 15).copied().unwrap_or_else(|| {
                let t = ((i.wrapping_mul(2_654_435_761) >> 8) & 0xFFFF) as f64;
                fill((t - 32_768.0) * 1.25e-3)
            })
        })
        .collect()
}

fn check_err(label: &str, res: linearspan::Result<()>, want: usize) -> Result<(), String> {
    match res {
        Err(Error::NonFiniteInput { index, .. }) if index == want => Ok(()),
        other => Err(format!(
            "{label}: expected NonFiniteInput at {want}, got {other:?}"
        )),
    }
}

fn run_clean<T: Copy>(
    rep: ValidateReporter,
    tag: &str,
    buf: &[T],
    validate_fn: impl Fn(&[T]) -> linearspan::Result<()>,
    is_finite_fn: impl Fn(T) -> bool,
) -> Result<(), String> {
    for &(len, off, inner) in CLEAN_CASES {
        let slice = &buf[off..off + len];
        validate_fn(slice).map_err(|e| format!("{tag} clean len={len}: {e}"))?;
        if !slice.iter().all(|&v| is_finite_fn(v)) {
            return Err(format!("{tag} scalar clean check failed at len={len}"));
        }
        let (t_ls, t_sc) = pair(
            WARMUPS,
            SAMPLES,
            inner,
            || {
                black_box(validate_fn(black_box(slice)).is_ok());
                Ok(())
            },
            || {
                black_box(black_box(slice).iter().all(|&v| is_finite_fn(v)));
                Ok(())
            },
        )?;
        let (label, notes) = if off == 0 {
            (format!("validate_{tag} clean len={len}"), "aligned")
        } else {
            (
                format!("validate_{tag} clean len={len} off={off}"),
                "unaligned off=1",
            )
        };
        rep.row(
            &label,
            &t_ls,
            &t_sc,
            len * size_of::<T>(),
            "scalar-iter-all",
            notes,
        );
    }
    Ok(())
}

fn run_hits<T: Copy>(
    rep: ValidateReporter,
    tag: &str,
    buf: &mut [T],
    cases: &[(&str, usize, T, usize)],
    validate_fn: impl Fn(&[T]) -> linearspan::Result<()>,
    is_finite_fn: impl Fn(T) -> bool,
) -> Result<(), String> {
    for &(kind, idx, bad, inner) in cases {
        let saved = buf[idx];
        buf[idx] = bad;
        let slice = &buf[..HIT_LEN];
        let label = format!("validate_{tag} {kind}_hit idx={idx}");
        let chk = check_err(&label, validate_fn(slice), idx).and_then(|()| {
            if slice.iter().position(|&v| !is_finite_fn(v)) == Some(idx) {
                Ok(())
            } else {
                Err(format!("{label}: scalar position mismatch"))
            }
        });
        let timed = chk.and_then(|()| {
            pair(
                WARMUPS,
                SAMPLES,
                inner,
                || {
                    black_box(validate_fn(black_box(slice)).is_err());
                    Ok(())
                },
                || {
                    black_box(black_box(slice).iter().position(|&v| !is_finite_fn(v)));
                    Ok(())
                },
            )
        });
        buf[idx] = saved;
        let (t_ls, t_sc) = timed?;
        let notes = format!("prefix {} elems", idx + 1);
        rep.row(
            &label,
            &t_ls,
            &t_sc,
            (idx + 1) * size_of::<T>(),
            "scalar-iter-pos",
            &notes,
        );
    }
    Ok(())
}

pub(crate) fn run(tsv: bool) -> Result<(), String> {
    let max_len = CLEAN_CASES
        .iter()
        .map(|&(len, off, _)| len + off)
        .max()
        .unwrap_or(0)
        .max(HIT_LEN);
    let e64 = [
        0.0,
        -0.0,
        f64::from_bits(1),
        -f64::from_bits(1),
        f64::MIN_POSITIVE,
        -f64::MIN_POSITIVE,
        1.0e150,
        -1.0e150,
    ];
    let e32 = [
        0.0_f32,
        -0.0,
        f32::from_bits(1),
        -f32::from_bits(1),
        f32::MIN_POSITIVE,
        -f32::MIN_POSITIVE,
        1.0e25_f32,
        -1.0e25_f32,
    ];
    let mut b64 = gen_finite(max_len, &e64, |v| v);
    let mut b32 = gen_finite(max_len, &e32, |v| v as f32);
    let rep = ValidateReporter { tsv };

    rep.section("Issue #59: validate_finite_slice (f64, clean, 1T)");
    run_clean(rep, "f64", &b64, validate_finite_slice, f64::is_finite)?;

    rep.section("Issue #59: validate_finite_slice_f32 (f32, clean, 1T)");
    run_clean(rep, "f32", &b32, validate_finite_slice_f32, f32::is_finite)?;

    rep.section("Issue #59: Non-Finite Early/Mid/Late Hits (len=1_048_576, 1T)");
    let snan64 = f64::from_bits(0x7FF0_0000_0000_0001);
    let snan32 = f32::from_bits(0x7F80_0001);
    let hits64 = [
        ("early", 3, snan64, 4_000),
        ("mid", HIT_LEN / 2, f64::INFINITY, 6),
        ("late", HIT_LEN - 1, f64::NEG_INFINITY, 4),
    ];
    let hits32 = [
        ("early", 3, snan32, 4_000),
        ("mid", HIT_LEN / 2, f32::INFINITY, 6),
        ("late", HIT_LEN - 1, f32::NAN, 4),
    ];
    run_hits(
        rep,
        "f64",
        &mut b64[..HIT_LEN],
        &hits64,
        validate_finite_slice,
        f64::is_finite,
    )?;
    run_hits(
        rep,
        "f32",
        &mut b32[..HIT_LEN],
        &hits32,
        validate_finite_slice_f32,
        f32::is_finite,
    )
}
