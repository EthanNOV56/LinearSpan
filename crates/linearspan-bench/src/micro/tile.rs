//! Paired `#61` strided matrix tile-transpose micro-benchmarks (`f32`, `f64`, widening, 1T).
//!
//! Benchmarks `64 x P` `f32` `RowMajor -> ColMajor` tiles vs scalar transpose, `ColMajor -> RowMajor`
//! `f32` `ld = 65_536` vs `ld = 65_537` stride resilience into `l1d_tile_row_stride(P)` padded rows
//! at heights `64` and `496`, and `f64` / `f32 -> f64` widening `64 x 32` regression guards.

#![forbid(unsafe_code)]
#![allow(
    clippy::print_stdout,
    reason = "CLI micro-benchmark harness writes timing tables and TSV rows to stdout"
)]

use std::hint::black_box;
use std::mem::size_of;

use linearspan::{Float, MatMut, MatRef, blas};

use crate::bench::fmt_time;
use crate::timing::{Timing, pair};

const WARMUPS: usize = 2;
const SAMPLES: usize = 8;
const RM_TO_CM_WIDTHS: &[usize] = &[1, 3, 5, 7, 8, 12, 15, 16, 17, 24, 32, 33, 48, 64];
const POW2_WIDTHS: &[usize] = &[7, 15, 16, 32, 64];
const POW2_HEIGHTS: &[usize] = &[64, 496];

trait TileElem: Float {
    fn pad() -> Self;
    fn bits(self) -> u64;
}

impl TileElem for f32 {
    fn pad() -> Self {
        Self::from_bits(0xDEAD_BEEF)
    }
    fn bits(self) -> u64 {
        u64::from(self.to_bits())
    }
}

impl TileElem for f64 {
    fn pad() -> Self {
        Self::from_bits(0xFFF8_0000_DEAD_BEEF)
    }
    fn bits(self) -> u64 {
        self.to_bits()
    }
}

#[derive(Clone, Copy)]
struct TileReporter {
    tsv: bool,
}

impl TileReporter {
    fn section(self, title: &str, pow2: bool) {
        if self.tsv {
            return;
        }
        let (a, b, r) = if pow2 {
            ("ld=65536", "ld=65537", "pow2/odd")
        } else {
            ("linearspan", "scalar", "scalar/ls")
        };
        println!("\n=== {title} ===");
        println!(
            "{:<44} | {:<35} | {:<35} | {:>9} | Notes",
            "Workload",
            format!("{a} med (min) GB/s"),
            format!("{b} med (min) GB/s"),
            r
        );
        println!("{}", "-".repeat(150));
    }

    fn row(
        self,
        label: &str,
        (ls, other): (&Timing, &Timing),
        bytes: usize,
        base: &str,
        notes: &str,
    ) {
        if self.tsv {
            println!(
                "micro\ttile\t1\t{label}\ttrue\t{}\t{}\t{}\t{}\t{base}\trequired\t1\tpass\t{}\t{}\t{}\t{}",
                ls.median_ns,
                ls.min_ns,
                other.median_ns,
                other.min_ns,
                other.warmups,
                other.inner,
                ls.raw(),
                other.raw(),
            );
            return;
        }
        let gbps = |t: &Timing| format!("{:6.2} GB/s", (bytes as f64) / t.median_ns);
        let ratio = if base == "ld=65537" {
            ls.median_ns / other.median_ns
        } else {
            other.median_ns / ls.median_ns
        };
        println!(
            "{:<44} | {:>10} ({:>10}) {:>11} | {:>10} ({:>10}) {:>11} | {:>8.2}x | {notes}",
            label,
            fmt_time(ls.median_ns),
            fmt_time(ls.min_ns),
            gbps(ls),
            fmt_time(other.median_ns),
            fmt_time(other.min_ns),
            gbps(other),
            ratio,
        );
    }

    fn bench<T: Float, U: TileElem + From<T>>(
        self,
        (label, notes): (&str, &str),
        src: &[T],
        (h, p, s_st, d_st, inner, rm_to_cm): (usize, usize, usize, usize, usize, bool),
        op: impl Fn(MatRef<'_, T>, MatMut<'_, U>) -> linearspan::Result<()>,
    ) -> Result<(), String> {
        let active = if rm_to_cm { p * d_st } else { h * d_st };
        let (mut dst_ls, mut dst_sc) = (vec![U::pad(); active + 2], vec![U::pad(); active + 2]);
        let (t_ls, t_sc) = pair(
            WARMUPS,
            SAMPLES,
            inner,
            || {
                call_tile(
                    src,
                    &mut dst_ls[1..1 + active],
                    (h, p, s_st, d_st, rm_to_cm),
                    &op,
                )
            },
            || {
                let (s, d) = (black_box(src), black_box(&mut dst_sc[1..1 + active]));
                if rm_to_cm {
                    for c in 0..p {
                        for r in 0..h {
                            d[r + c * d_st] = U::from(s[r * s_st + c]);
                        }
                    }
                } else {
                    for r in 0..h {
                        for c in 0..p {
                            d[r * d_st + c] = U::from(s[r + c * s_st]);
                        }
                    }
                }
                black_box(d);
                Ok(())
            },
        )?;
        check_guarded(label, &dst_ls, &dst_sc[1..1 + active])?;
        let bytes = h * p * (size_of::<T>() + size_of::<U>());
        self.row(label, (&t_ls, &t_sc), bytes, "scalar-transpose", notes);
        Ok(())
    }
}

fn gen_f32(idx: usize) -> f32 {
    match idx & 15 {
        0 => -0.0_f32,
        1 => f32::from_bits(1),
        2 => f32::from_bits(0x8000_0001),
        3 => f32::MIN_POSITIVE,
        _ => (((idx.wrapping_mul(2_654_435_761) >> 8) & 0xFFFF) as f32 - 32_768.0) * 1.25e-3,
    }
}

fn gen_f64(idx: usize) -> f64 {
    match idx & 15 {
        0 => -0.0_f64,
        1 => f64::from_bits(1),
        2 => f64::from_bits(0x8000_0000_0000_0001),
        3 => f64::MIN_POSITIVE,
        _ => (((idx.wrapping_mul(2_654_435_761) >> 8) & 0xFFFF) as f64 - 32_768.0) * 1.25e-3,
    }
}

fn call_tile<T: Float, U: Float>(
    src: &[T],
    dst: &mut [U],
    (h, p, s_st, d_st, rm_to_cm): (usize, usize, usize, usize, bool),
    op: impl Fn(MatRef<'_, T>, MatMut<'_, U>) -> linearspan::Result<()>,
) -> Result<(), String> {
    let e2s = |e: linearspan::Error| e.to_string();
    let (s_rs, s_cs, d_rs, d_cs) = if rm_to_cm {
        (s_st, 1, 1, d_st)
    } else {
        (1, s_st, d_st, 1)
    };
    let s = MatRef::from_strided_slice(black_box(src), h, p, s_rs, s_cs).map_err(e2s)?;
    let d = MatMut::from_strided_slice_mut(black_box(dst), h, p, d_rs, d_cs).map_err(e2s)?;
    op(s, d).map_err(e2s)?;
    black_box(dst);
    Ok(())
}

fn check_guarded<T: TileElem>(label: &str, dst: &[T], expected: &[T]) -> Result<(), String> {
    let sentinel = T::pad().bits();
    if dst[0].bits() != sentinel || dst[dst.len() - 1].bits() != sentinel {
        return Err(format!("{label}: prefix/suffix guard sentinel modified"));
    }
    for (i, (&got, &want)) in dst[1..dst.len() - 1].iter().zip(expected).enumerate() {
        if got.bits() != want.bits() {
            return Err(format!("{label}: 0-ULP or sentinel mismatch at {i}"));
        }
    }
    Ok(())
}

fn run_f32_rm_to_cm(rep: TileReporter) -> Result<(), String> {
    rep.section("#61: transpose_tile_row_to_col f32 64xP (1T)", false);
    let h = 64_usize;
    for &p in RM_TO_CM_WIDTHS {
        let src_rs = blas::l1d_tile_row_stride(p);
        let inner = (240_000 / p.max(8)).clamp(4_000, 30_000);
        let mut src = vec![f32::pad(); h * src_rs];
        for r in 0..h {
            for c in 0..p {
                src[r * src_rs + c] = gen_f32(r * 67 + c * 13 + p);
            }
        }
        let lbl = format!("row_to_col f32 {h}x{p}");
        let note = format!("src_rs={src_rs}, dst_ld={h}");
        rep.bench(
            (&lbl, &note),
            &src,
            (h, p, src_rs, h, inner, true),
            blas::transpose_tile_row_to_col,
        )?;
    }
    Ok(())
}

fn run_f32_cm_to_rm_pow2(rep: TileReporter) -> Result<(), String> {
    rep.section("#61: col_to_row f32 ld=65536 vs 65537 (1T)", true);
    let (ld_p, ld_o, max_h, max_p) = (65_536_usize, 65_537_usize, 496_usize, 64_usize);
    let (mut t_pow2, mut t_odd) = (vec![0.0_f32; ld_p * max_p], vec![0.0_f32; ld_o * max_p]);
    for c in 0..max_p {
        for r in 0..max_h {
            let v = gen_f32(r * 71 + c * 17);
            (t_pow2[r + c * ld_p], t_odd[r + c * ld_o]) = (v, v);
        }
    }
    let op = blas::transpose_tile_col_to_row::<f32>;
    for &h in POW2_HEIGHTS {
        for &p in POW2_WIDTHS {
            let rs = blas::l1d_tile_row_stride(p);
            let active = h * rs;
            let inner = [200, 400, 1_200, 2_500][usize::from(h == 64) * 2 + usize::from(p <= 16)];
            let (mut dp, mut do_) = (vec![f32::pad(); active + 2], vec![f32::pad(); active + 2]);
            let (cp, co) = ((h, p, ld_p, rs, false), (h, p, ld_o, rs, false));
            let (tp, to) = pair(
                WARMUPS,
                SAMPLES,
                inner,
                || call_tile(&t_pow2, &mut dp[1..1 + active], cp, op),
                || call_tile(&t_odd, &mut do_[1..1 + active], co, op),
            )?;
            let mut want = vec![f32::pad(); active];
            for r in 0..h {
                for c in 0..p {
                    want[r * rs + c] = t_pow2[r + c * ld_p];
                }
            }
            let label = format!("col_to_row f32 {h}x{p} ld=65536 vs 65537");
            check_guarded(&label, &dp, &want)?;
            check_guarded(&label, &do_, &want)?;
            let note = format!("pow2/odd={:.3}x, dst_rs={rs}", tp.median_ns / to.median_ns);
            rep.row(
                &label,
                (&tp, &to),
                2 * h * p * size_of::<f32>(),
                "ld=65537",
                &note,
            );
        }
    }
    Ok(())
}

fn run_f64_and_widen_guards(rep: TileReporter) -> Result<(), String> {
    rep.section("#61: f64 & f32->f64 Regression Guards 64x32 (1T)", false);
    let (h, p, rs, inner) = (64_usize, 32_usize, blas::l1d_tile_row_stride(32), 3_000);
    let cm64: Vec<f64> = (0..h * p).map(gen_f64).collect();
    let cm32: Vec<f32> = (0..h * p).map(gen_f32).collect();
    let (mut rm64, mut rm32) = (vec![f64::pad(); h * rs], vec![f32::pad(); h * rs]);
    for r in 0..h {
        for c in 0..p {
            (rm64[r * rs + c], rm32[r * rs + c]) = (cm64[r + c * h], cm32[r + c * h]);
        }
    }
    let (cm, rm) = ((h, p, h, rs, inner, false), (h, p, rs, h, inner, true));
    let (cn, rn) = ("dst_rs=33, padding sentinel", "src_rs=33, dst_ld=64");
    rep.bench(
        ("col_to_row f64 64x32", cn),
        &cm64,
        cm,
        blas::transpose_tile_col_to_row,
    )?;
    rep.bench(
        ("row_to_col f64 64x32", rn),
        &rm64,
        rm,
        blas::transpose_tile_row_to_col,
    )?;
    rep.bench(
        ("col_to_row_widen f32->f64 64x32", cn),
        &cm32,
        cm,
        blas::transpose_tile_col_to_row_widening,
    )?;
    rep.bench(
        ("row_to_col_widen f32->f64 64x32", rn),
        &rm32,
        rm,
        blas::transpose_tile_row_to_col_widening,
    )
}

pub(crate) fn run(tsv: bool) -> Result<(), String> {
    let rep = TileReporter { tsv };
    run_f32_rm_to_cm(rep)?;
    run_f32_cm_to_rm_pow2(rep)?;
    run_f64_and_widen_guards(rep)
}
