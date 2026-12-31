//! Paired `#60` short-slice (`len <= 32`) Level-1 BLAS micro-benchmarks (1T).
//!
//! Measures amortized `ns/call` for `axpy` (`1.0`, `-1.0`, `0.375` direct & `with_fma`-hoisted)
//! and checked BLAS-1 ops (`vec_add_{into,in_place}`, `scale_into`, `hadamard_mul_into`, `xpby`,
//! `widen_f32_to_f64`) vs `faer 0.23.2` and scalar refs, with `0`-ULP and `len = 32` rollback checks.

#![allow(
    clippy::print_stdout,
    reason = "CLI micro-benchmark harness writes timing tables and TSV rows to stdout"
)]

use std::hint::black_box;

use faer::Col;
use linearspan::{Error, blas};

use crate::bench::fmt_time;
use crate::data::gen_col;
use crate::timing::pair;

type Meta = (&'static str, &'static str, &'static str);

const WARMUPS: usize = 2;
const SAMPLES: usize = 8;
const HOIST_BATCH: usize = 1_000;
const AXPY_LENS: &[usize] = &[1, 3, 4, 7, 8, 10, 15, 16, 17, 20, 24, 31, 32, 33, 64];
const OTHER_LENS: &[usize] = &[3, 4, 7, 16, 32, 33, 64];
const FAER_0: Meta = ("faer", "0.23.2", "0-ULP");

#[derive(Clone, Copy)]
struct Bench(bool);

impl Bench {
    fn section(self, title: &str) {
        if !self.0 {
            println!(
                "\n=== {title} ===\nWorkload                                     | linearspan med (min)    | baseline med (min)      |  ref/ls | Baseline\n{}",
                "-".repeat(124)
            );
        }
    }

    fn time(
        self,
        op: &str,
        (n, batch): (usize, usize),
        (base, ver, notes): Meta,
        mut ls: impl FnMut() -> linearspan::Result<()>,
        mut rf: impl FnMut(),
    ) -> Result<(), String> {
        let it = if n <= 16 { 40_000 } else { 20_000 } / batch;
        let rf_ok = || {
            rf();
            Ok(())
        };
        let (a, b) = pair(WARMUPS, SAMPLES, it, || ls().map_err(es), rf_ok)?;
        let (sc, lbl, iters) = (batch as f64, format!("{op} len={n}"), b.inner * batch);
        let [m1, n1, m2, n2] = [a.median_ns, a.min_ns, b.median_ns, b.min_ns].map(|v| v / sc);
        if self.0 {
            let (w, r1, r2) = (b.warmups, a.raw(), b.raw());
            println!(
                "micro\tshort_blas1\t1\t{lbl}\ttrue\t{m1}\t{n1}\t{m2}\t{n2}\t{base}\trequired\t{ver}\tpass\t{w}\t{iters}\t{r1}\t{r2}"
            );
        } else {
            let [s1, s2, s3, s4] = [m1, n1, m2, n2].map(fmt_time);
            println!(
                "{lbl:<44} | {s1:>10} ({s2:>10}) | {s3:>10} ({s4:>10}) | {:>6.2}x | {base} {ver} ({notes})",
                m2 / m1
            );
        }
        Ok(())
    }

    fn axpy<const HOIST: bool>(
        self,
        op: &str,
        alpha: f64,
        (x, y0): (&[f64], &[f64]),
        meta: Meta,
        mut rf: impl FnMut(f64),
    ) -> Result<(), String> {
        let (mut y, batch) = (y0.to_vec(), if HOIST { HOIST_BATCH } else { 1 });
        let ls = || {
            if HOIST {
                blas::with_fma(
                    #[inline(always)]
                    || {
                        (0..HOIST_BATCH).try_for_each(|_| {
                            blas::axpy(black_box(alpha), black_box(x), black_box(y.as_mut_slice()))
                        })
                    },
                )?;
            } else {
                blas::axpy(black_box(alpha), black_box(x), black_box(y.as_mut_slice()))?;
            }
            black_box(&y);
            Ok(())
        };
        self.time(op, (x.len(), batch), meta, ls, || {
            (0..batch).for_each(|_| rf(black_box(alpha)));
        })
    }

    fn axpy_0375<const HOIST: bool>(
        self,
        mode: &str,
        (xs, y0): (&[f64], &[f64]),
        (x_f, y0_f): (&Col<f64>, &Col<f64>),
    ) -> Result<(), String> {
        let (mut yf, mut ys) = (y0_f.clone(), y0.to_vec());
        let (lbl, m1) = (
            format!("axpy alpha=0.375 {mode}"),
            ("faer", "0.23.2", "FMA vs mul+add"),
        );
        self.axpy::<HOIST>(&lbl, 0.375, (xs, y0), m1, |s| {
            zip1(&mut yf, x_f, s, |y, x, s| y + s * x);
            black_box(&yf);
        })?;
        let (lbl_s, m2) = (format!("{lbl} vs_scalar"), ("scalar-mul-add", "1", "0-ULP"));
        self.axpy::<HOIST>(&lbl_s, 0.375, (xs, y0), m2, |s| {
            scalar_axpy(s, black_box(xs), black_box(ys.as_mut_slice()));
            black_box(&ys);
        })
    }

    fn faer_op(
        self,
        op: &str,
        (dst, f): (&mut [f64], &mut Col<f64>),
        mut ls: impl FnMut(&mut [f64]) -> linearspan::Result<()>,
        mut rf: impl FnMut(&mut Col<f64>),
    ) -> Result<(), String> {
        ls(dst).map_err(es)?;
        rf(f);
        check_eq(op, dst, &col_vec(f), None)?;
        let n = dst.len();
        let ls_run = || {
            ls(black_box(&mut *dst))?;
            black_box(&dst);
            Ok(())
        };
        self.time(op, (n, 1), FAER_0, ls_run, || {
            rf(f);
            black_box(&f);
        })
    }
}

fn es(e: Error) -> String {
    e.to_string()
}

fn col(v: &[f64]) -> Col<f64> {
    Col::from_fn(v.len(), |i| v[i])
}

fn col_vec(c: &Col<f64>) -> Vec<f64> {
    (0..c.nrows()).map(|i| c[i]).collect()
}

#[inline(always)]
fn zip1(d: &mut Col<f64>, a: &Col<f64>, s: f64, f: impl Fn(f64, f64, f64) -> f64) {
    faer::zip!(d, a).for_each(|faer::unzip!(o, x)| *o = f(*o, *x, s));
}

fn scalar_axpy(alpha: f64, x: &[f64], y: &mut [f64]) {
    for (yv, &xv) in y.iter_mut().zip(x) {
        *yv = alpha.mul_add(xv, *yv);
    }
}

fn check_eq(tag: &str, got: &[f64], want: &[f64], tol: Option<f64>) -> Result<(), String> {
    if got.len() != want.len() {
        return Err(format!("{tag}: length mismatch"));
    }
    for (i, (&a, &b)) in got.iter().zip(want).enumerate() {
        let ok = tol.map_or(a.to_bits() == b.to_bits(), |t| {
            a.is_finite() && b.is_finite() && (a - b).abs() <= t * a.abs().max(b.abs()).max(1.0)
        });
        if !ok {
            return Err(format!("{tag}[{i}]: {a:e} != {b:e}"));
        }
    }
    Ok(())
}

fn verify_atomic_rollback() -> Result<(), String> {
    const N: usize = 32;
    let (a, mut bad) = (gen_col(N, 9_101), gen_col(N, 9_102).as_slice().to_vec());
    bad[N - 1] = f64::from_bits(0x7ff0_0000_0000_0001);
    let c = f64::from_bits(0xfff8_0000_dead_beef);
    let s0: Vec<_> = (0..N).map(|i| [c, -0.0, 13.375][i % 3]).collect();
    let s1: Vec<_> = (0..N)
        .map(|i| if i & 3 == 0 { -0.0 } else { i as f64 })
        .collect();
    let rb = |r: linearspan::Result<()>, cur: &[f64], orig: &[f64]| match r {
        Err(Error::NonFiniteInput { index: 31, .. }) => check_eq("rollback", cur, orig, None),
        other => Err(format!("rollback@31: got {other:?}")),
    };
    let (mut dst, mut y, xs) = (s0.clone(), s1.clone(), a.as_slice());
    rb(blas::vec_add_into(&mut dst, xs, &bad), &dst, &s0)?;
    rb(blas::scale_into(&mut dst, -1.375, &bad), &dst, &s0)?;
    rb(blas::hadamard_mul_into(&mut dst, xs, &bad), &dst, &s0)?;
    rb(blas::vec_add_in_place(&mut y, &bad), &y, &s1)?;
    rb(blas::xpby(&bad, 0.5, &mut y), &y, &s1)?;
    let (x0, y0) = ([0.0, 0.0, -0.0, -0.0], [0.0, -0.0, 0.0, -0.0]);
    for alpha in [1.0_f64, -1.0_f64] {
        let (mut got, mut want) = (y0, y0);
        blas::axpy(alpha, &x0, &mut got).map_err(es)?;
        scalar_axpy(alpha, &x0, &mut want);
        check_eq("axpy signed-zero", &got, &want, None)?;
    }
    Ok(())
}

fn bench_axpy(b: Bench) -> Result<(), String> {
    b.section("Issue #60: Short-Slice axpy vs faer 0.23.2 & Scalar mul_add (1T, ns/call)");
    for &n in AXPY_LENS {
        let (a_c, b_c) = (gen_col(n, 9_200 + n as u64), gen_col(n, 9_300 + n as u64));
        let (a, y0) = (a_c.as_slice(), b_c.as_slice());
        let xs: Vec<f64> = a.iter().map(|&v| v * 1.0e-6).collect();
        let (a_f, y0_f, x_f) = (col(a), col(y0), col(&xs));

        for &(alpha, tag, sub) in &[(1.0_f64, "1.0", false), (-1.0_f64, "-1.0", true)] {
            let (mut c_ls, mut c_sc, mut c_f) = (y0.to_vec(), y0.to_vec(), y0_f.clone());
            blas::axpy(alpha, a, &mut c_ls).map_err(es)?;
            scalar_axpy(alpha, a, &mut c_sc);
            zip1(
                &mut c_f,
                &a_f,
                0.0,
                |y, x, _| if sub { y - x } else { y + x },
            );
            check_eq("axpy unit scalar", &c_ls, &c_sc, None)?;
            check_eq("axpy unit faer", &c_ls, &col_vec(&c_f), None)?;
            let (mut y_f, lbl) = (y0_f.clone(), format!("axpy alpha={tag}"));
            b.axpy::<false>(&lbl, alpha, (&xs, y0), FAER_0, |_| {
                zip1(
                    &mut y_f,
                    &x_f,
                    0.0,
                    |y, x, _| if sub { y - x } else { y + x },
                );
                black_box(&y_f);
            })?;
        }

        let [mut c_ls, mut c_wf, mut c_sc] = [0; 3].map(|_| y0.to_vec());
        let mut c_f = y0_f.clone();
        blas::axpy(0.375, a, &mut c_ls).map_err(es)?;
        blas::with_fma(
            #[inline(always)]
            || blas::axpy(0.375, a, &mut c_wf),
        )
        .map_err(es)?;
        scalar_axpy(0.375, a, &mut c_sc);
        zip1(&mut c_f, &a_f, 0.375, |y, x, s| y + s * x);
        check_eq("axpy 0.375 direct", &c_ls, &c_sc, None)?;
        check_eq("axpy 0.375 with_fma", &c_wf, &c_sc, None)?;
        check_eq("axpy 0.375 faer", &c_ls, &col_vec(&c_f), Some(1.0e-14))?;
        b.axpy_0375::<false>("direct", (&xs, y0), (&x_f, &y0_f))?;
        b.axpy_0375::<true>("with_fma", (&xs, y0), (&x_f, &y0_f))?;
    }
    Ok(())
}

fn bench_checked_ops(b: Bench) -> Result<(), String> {
    b.section("Issue #60: Checked Short-Slice BLAS-1 Ops (1T, 0-ULP)");
    for &n in OTHER_LENS {
        let (a_c, b_c) = (gen_col(n, 9_400 + n as u64), gen_col(n, 9_500 + n as u64));
        let (a, y0) = (a_c.as_slice(), b_c.as_slice());
        let xs: Vec<f64> = a.iter().map(|&v| v * 1.0e-6).collect();
        let af32: Vec<f32> = a.iter().map(|&v| v as f32).collect();
        let (a_f, y0_f, x_f) = (col(a), col(y0), col(&xs));
        let (mut dst, mut df) = (vec![0.0_f64; n], Col::<f64>::zeros(n));

        b.faer_op(
            "vec_add_into",
            (&mut dst, &mut df),
            |d| blas::vec_add_into(d, black_box(a), black_box(y0)),
            |d| faer::zip!(d, &a_f, &y0_f).for_each(|faer::unzip!(o, x, y)| *o = *x + *y),
        )?;
        let (mut y_ls, mut y_f) = (y0.to_vec(), y0_f.clone());
        b.faer_op(
            "vec_add_in_place",
            (&mut y_ls, &mut y_f),
            |y| blas::vec_add_in_place(y, black_box(xs.as_slice())),
            |y| zip1(y, &x_f, 0.0, |o, x, _| o + x),
        )?;
        b.faer_op(
            "scale_into",
            (&mut dst, &mut df),
            |d| blas::scale_into(d, black_box(-1.375), black_box(a)),
            |d| zip1(d, &a_f, black_box(-1.375), |_, x, s| s * x),
        )?;
        b.faer_op(
            "hadamard_mul_into",
            (&mut dst, &mut df),
            |d| blas::hadamard_mul_into(d, black_box(a), black_box(y0)),
            |d| faer::zip!(d, &a_f, &y0_f).for_each(|faer::unzip!(o, x, y)| *o = *x * *y),
        )?;
        let (mut c_ls, mut y_ls, mut y_f) = (y0.to_vec(), y0.to_vec(), y0_f.clone());
        blas::xpby(a, 0.5, &mut c_ls).map_err(es)?;
        let c_sc: Vec<_> = (0..n).map(|i| 0.5_f64.mul_add(y0[i], a[i])).collect();
        check_eq("xpby fma", &c_ls, &c_sc, None)?;
        b.faer_op(
            "xpby",
            (&mut y_ls, &mut y_f),
            |y| blas::xpby(black_box(a), black_box(0.5), y),
            |y| zip1(y, &a_f, black_box(0.5), |o, x, s| x + s * o),
        )?;
        let (mut d_ref, sl) = (vec![0.0_f64; n], ("slice-baseline", "1", "0-ULP"));
        let w =
            |s: &[f32], d: &mut [f64]| d.iter_mut().zip(s).for_each(|(o, &v)| *o = f64::from(v));
        blas::widen_f32_to_f64(&af32, &mut dst).map_err(es)?;
        w(&af32, &mut d_ref);
        check_eq("widen_f32_to_f64", &dst, &d_ref, None)?;
        let ls_w = || {
            blas::widen_f32_to_f64(black_box(af32.as_slice()), black_box(dst.as_mut_slice()))?;
            black_box(&dst);
            Ok(())
        };
        b.time("widen_f32_to_f64", (n, 1), sl, ls_w, || {
            w(black_box(af32.as_slice()), black_box(d_ref.as_mut_slice()));
            black_box(&d_ref);
        })?;
    }
    Ok(())
}

pub(crate) fn run(tsv: bool) -> Result<(), String> {
    faer::set_global_parallelism(faer::Par::Seq);
    verify_atomic_rollback()?;
    let b = Bench(tsv);
    bench_axpy(b)?;
    bench_checked_ops(b)
}
