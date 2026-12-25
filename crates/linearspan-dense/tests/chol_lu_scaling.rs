//! Scaling, `0`-ULP multi-thread determinism, and canonical error-precedence tests for dense
//! Cholesky and partial-pivoting LU look-ahead / tile-DAG scheduling.
#![forbid(unsafe_code)]

use std::hint::black_box;
use std::io::Write;
use std::time::Instant;

use linearspan_blas as _;
use linearspan_core::{Error, Mat, MatMut, MatRef, Par, Result, Workspace};
use linearspan_dense::{Cholesky, Lu};

struct Rng {
    state: u64,
}

impl Rng {
    const fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn next_sym(&mut self) -> f64 {
        let bits = self.next_u64() >> 11;
        let u01 = (bits as f64) * (1.0 / ((1_u64 << 53) as f64));
        2.0 * u01 - 1.0
    }
}

fn gen_spd_dominant(n: usize, seed: u64) -> Mat<f64> {
    let mut rng = Rng::new(seed);
    let mut a = Mat::<f64>::zeros(n, n);
    let scale = 1.0 / (n as f64).sqrt();
    for j in 0..n {
        for i in (j + 1)..n {
            let v = rng.next_sym() * scale;
            a[(i, j)] = v;
            a[(j, i)] = v;
        }
    }
    for i in 0..n {
        let mut row_abs = 0.0_f64;
        for j in 0..n {
            if i != j {
                row_abs += a[(i, j)].abs();
            }
        }
        a[(i, i)] = row_abs + 2.0;
    }
    a
}

/// SPD matrix that is NOT diagonally dominant (exercises full mirror + pivot probe path).
fn gen_spd_general(n: usize, seed: u64) -> Mat<f64> {
    let mut rng = Rng::new(seed);
    let mut a = Mat::<f64>::zeros(n, n);
    let scale = 1.0 / (n as f64).sqrt();
    for j in 0..n {
        for i in (j + 1)..n {
            let v = rng.next_sym() * scale;
            a[(i, j)] = v;
            a[(j, i)] = v;
        }
    }
    // Shift smaller than 1-norm radius so `dominant()` returns false, while spectrum stays > 1.
    let shift = 2.5;
    for i in 0..n {
        a[(i, i)] = shift + (i % 7) as f64 * 0.05;
    }
    a
}

fn gen_invertible(n: usize, seed: u64) -> Mat<f64> {
    let mut rng = Rng::new(seed);
    let shift = (n as f64).sqrt() + 2.0;
    Mat::from_fn(n, n, |i, j| {
        let v = rng.next_sym();
        if i == j { v + shift } else { v }
    })
}

/// General invertible matrix with off-diagonal permutations forcing heavy row swaps in every panel.
fn gen_pivoted_lu(n: usize, seed: u64) -> Mat<f64> {
    let mut rng = Rng::new(seed);
    let shift = (n as f64).sqrt() + 2.0;
    Mat::from_fn(n, n, |i, j| {
        let v = rng.next_sym();
        let target_row = (j * 7 + n / 3 + 5) % n;
        if i == target_row { v + shift } else { v }
    })
}

fn median_ns(samples: &mut [u128]) -> f64 {
    samples.sort_unstable();
    let mid = samples.len() / 2;
    if samples.len() % 2 == 1 {
        samples[mid] as f64
    } else {
        (samples[mid - 1] as f64 + samples[mid] as f64) * 0.5
    }
}

fn time_op(warmups: usize, runs: usize, mut f: impl FnMut() -> Result<()>) -> Result<(f64, f64)> {
    for _ in 0..warmups {
        f()?;
    }
    let mut samples = Vec::with_capacity(runs);
    for _ in 0..runs {
        let t0 = Instant::now();
        f()?;
        samples.push(t0.elapsed().as_nanos());
    }
    let med = median_ns(&mut samples);
    let min = samples.first().copied().unwrap_or(0) as f64;
    Ok((med, min))
}

#[test]
#[ignore = "manual benchmark probe for before/after multi-thread scaling analysis"]
fn bench_chol_lu_scaling_probe() -> Result<()> {
    let mut out = std::io::stdout();
    let _ = writeln!(
        out,
        "{:<34} | {:>6} | {:>4} | {:>10} | {:>10} | {:>9}",
        "Workload", "N", "Par", "med (ms)", "min (ms)", "GFLOP/s"
    );
    let _ = writeln!(out, "{}", "-".repeat(88));

    let sizes: &[usize] = &[512, 1024, 2048, 4096];
    let threads: &[(Par, &str)] = &[
        (Par::Seq, "1T"),
        (Par::Threads(4), "4T"),
        (Par::Threads(8), "8T"),
    ];

    for &n in sizes {
        let (warmups, runs) = match n {
            512 => (2, 7),
            1024 => (1, 5),
            2048 => (1, 5),
            _ => (1, 3),
        };
        let chol_flops = (n as f64).powi(3) / 3.0;
        let lu_flops = 2.0 * (n as f64).powi(3) / 3.0;

        let spd_dom = gen_spd_dominant(n, 402 + n as u64);
        let spd_gen = gen_spd_general(n, 502 + n as u64);
        let lu_inv = gen_invertible(n, 403 + n as u64);
        let lu_piv = gen_pivoted_lu(n, 603 + n as u64);

        for &(par, tag) in threads {
            if n == 4096 && par == Par::Seq {
                // Keep 4096 1T to 1 warmup + 2 runs so baseline turnaround stays fast.
            }
            let r = if n == 4096 && par == Par::Seq {
                2
            } else {
                runs
            };

            // 1. Cholesky::factor_with_par (dominant, matches bench.rs Regime 3)
            let (med, min) = time_op(warmups, r, || {
                let f = Cholesky::factor_with_par(spd_dom.as_ref(), par)?;
                black_box(&f);
                Ok(())
            })?;
            let _ = writeln!(
                out,
                "{:<34} | {:>6} | {:>4} | {:>10.3} | {:>10.3} | {:>9.2}",
                "Cholesky::factor (dom)",
                n,
                tag,
                med / 1e6,
                min / 1e6,
                chol_flops / med
            );

            // 2. Cholesky::factor_in_place (non-dominant general SPD, warmed Workspace)
            let mut work = spd_gen.clone();
            let mut ws = Workspace::new();
            work.as_mut().copy_from(spd_gen.as_ref())?;
            Cholesky::factor_in_place(work.as_mut(), par, &mut ws)?;
            let (med, min) = time_op(warmups, r, || {
                work.as_mut().copy_from(spd_gen.as_ref())?;
                Cholesky::factor_in_place(work.as_mut(), par, &mut ws)?;
                black_box(&work);
                Ok(())
            })?;
            let _ = writeln!(
                out,
                "{:<34} | {:>6} | {:>4} | {:>10.3} | {:>10.3} | {:>9.2}",
                "Cholesky::in_place (non-dom+copy)",
                n,
                tag,
                med / 1e6,
                min / 1e6,
                chol_flops / med
            );

            // 3. Lu::factor_with_par (gen_invertible, matches bench.rs Regime 3)
            let (med, min) = time_op(warmups, r, || {
                let f = Lu::factor_with_par(lu_inv.as_ref(), par)?;
                black_box(&f);
                Ok(())
            })?;
            let _ = writeln!(
                out,
                "{:<34} | {:>6} | {:>4} | {:>10.3} | {:>10.3} | {:>9.2}",
                "Lu::factor (diag-stable)",
                n,
                tag,
                med / 1e6,
                min / 1e6,
                lu_flops / med
            );

            // 4. Lu::factor_in_place (heavy pivoting, warmed Workspace)
            let mut lwork = lu_piv.clone();
            let mut perm = vec![0_usize; n];
            let mut lws = Workspace::new();
            lwork.as_mut().copy_from(lu_piv.as_ref())?;
            Lu::factor_in_place(lwork.as_mut(), &mut perm, par, &mut lws)?;
            let (med, min) = time_op(warmups, r, || {
                lwork.as_mut().copy_from(lu_piv.as_ref())?;
                let s = Lu::factor_in_place(lwork.as_mut(), &mut perm, par, &mut lws)?;
                black_box((s, &lwork));
                Ok(())
            })?;
            let _ = writeln!(
                out,
                "{:<34} | {:>6} | {:>4} | {:>10.3} | {:>10.3} | {:>9.2}",
                "Lu::in_place (heavy-piv+copy)",
                n,
                tag,
                med / 1e6,
                min / 1e6,
                lu_flops / med
            );
        }
        let _ = writeln!(out, "{}", "-".repeat(88));
    }
    Ok(())
}

fn assert_mat_bits_eq(got: MatRef<'_, f64>, want: MatRef<'_, f64>, ctx: &str) {
    assert_eq!(got.shape(), want.shape(), "{ctx}: shape mismatch");
    for j in 0..got.ncols() {
        for i in 0..got.nrows() {
            assert_eq!(
                got[(i, j)].to_bits(),
                want[(i, j)].to_bits(),
                "{ctx}: bit mismatch at ({i}, {j}): got {:016x} ({:e}), want {:016x} ({:e})",
                got[(i, j)].to_bits(),
                got[(i, j)],
                want[(i, j)].to_bits(),
                want[(i, j)],
            );
        }
    }
}

#[test]
fn cholesky_0ulp_determinism_1t_2t_4t_8t() {
    let pars = [Par::Threads(2), Par::Threads(4), Par::Threads(8)];

    // In release builds test up to 1536; in unoptimized debug builds cap the dense O(N^3) sweep
    // at 1024 + 1536 dominant so `cargo test` finishes quickly while still covering all regimes!
    let orders: &[usize] = &[255, 512, 1023, 1024, 1536];

    for &n in orders {
        let dom = gen_spd_dominant(n, 1_100 + n as u64);
        let seq_dom = Cholesky::factor_with_par(dom.as_ref(), Par::Seq).unwrap();
        for &par in &pars {
            let par_dom = Cholesky::factor_with_par(dom.as_ref(), par).unwrap();
            assert_mat_bits_eq(
                par_dom.lower_factor(),
                seq_dom.lower_factor(),
                &format!("Cholesky::factor (dom) n={n} par={par:?}"),
            );
        }

        // Exercise non-dominant general SPD `factor_in_place` (mirror + probe + zero_strict_upper)
        // across odd and power-of-two sizes up to 1024 (and 1536 in release).
        if n <= 1024 || !cfg!(debug_assertions) {
            let mut spd = gen_spd_general(n, 2_200 + n as u64);
            // Poison strict upper triangle with NaN and signed -0.0 on selected lower off-diagonals.
            if n > 17 {
                spd[(17, 0)] = -0.0;
                spd[(0, 17)] = f64::NAN;
                spd[(3, n - 1)] = f64::INFINITY;
            }
            let mut seq_in_place = spd.clone();
            let mut ws_seq = Workspace::new();
            Cholesky::factor_in_place(seq_in_place.as_mut(), Par::Seq, &mut ws_seq).unwrap();

            for &par in &pars {
                let mut work = spd.clone();
                let mut ws = Workspace::new();
                Cholesky::factor_in_place(work.as_mut(), par, &mut ws).unwrap();
                assert_mat_bits_eq(
                    work.as_ref(),
                    seq_in_place.as_ref(),
                    &format!("Cholesky::factor_in_place (general) n={n} par={par:?}"),
                );
            }
        }
    }

    // Padded column-major (col_stride = n + 5 with NaN padding) and row-major views at n = 515.
    let n = 515;
    let base = gen_spd_general(n, 9_515);
    let ld = n + 5;
    let mut padded_seq = vec![f64::NAN; ld * n];
    for j in 0..n {
        for i in j..n {
            padded_seq[j * ld + i] = base[(i, j)];
        }
    }
    let mut ws_seq = Workspace::new();
    {
        let view_seq = MatMut::from_strided_slice_mut(&mut padded_seq, n, n, 1, ld).unwrap();
        Cholesky::factor_in_place(view_seq, Par::Seq, &mut ws_seq).unwrap();
    }
    let mut row_seq = base.to_row_major();
    Cholesky::factor_in_place(row_seq.as_mut(), Par::Seq, &mut ws_seq).unwrap();

    for &par in &pars {
        let mut padded_par = vec![f64::NAN; ld * n];
        for j in 0..n {
            for i in j..n {
                padded_par[j * ld + i] = base[(i, j)];
            }
        }
        let mut ws = Workspace::new();
        {
            let view_par = MatMut::from_strided_slice_mut(&mut padded_par, n, n, 1, ld).unwrap();
            Cholesky::factor_in_place(view_par, par, &mut ws).unwrap();
        }
        for (idx, (&g, &w)) in padded_par.iter().zip(padded_seq.iter()).enumerate() {
            if w.is_nan() {
                assert!(g.is_nan(), "padding overwritten at {idx} for {par:?}");
            } else {
                assert_eq!(
                    g.to_bits(),
                    w.to_bits(),
                    "padded Cholesky mismatch at {idx}"
                );
            }
        }

        let mut row_par = base.to_row_major();
        Cholesky::factor_in_place(row_par.as_mut(), par, &mut ws).unwrap();
        assert_mat_bits_eq(
            row_par.as_ref(),
            row_seq.as_ref(),
            &format!("Cholesky row-major n={n} par={par:?}"),
        );
    }

    // Multi-window + wide tail-slab (`wb = 54 > 48`, `N >= 5377`) end-to-end 0-ULP check in release builds.
    if !cfg!(debug_assertions) {
        let n_wide = 5381;
        let dom_wide = gen_spd_dominant(n_wide, 5_381);
        let seq_wide = Cholesky::factor_with_par(dom_wide.as_ref(), Par::Seq).unwrap();
        for par in [Par::Threads(4), Par::Threads(8)] {
            let par_wide = Cholesky::factor_with_par(dom_wide.as_ref(), par).unwrap();
            assert_mat_bits_eq(
                par_wide.lower_factor(),
                seq_wide.lower_factor(),
                &format!("Cholesky::factor (multi-window wb>48) n={n_wide} par={par:?}"),
            );
        }
    }
}

#[test]
fn lu_0ulp_determinism_1t_2t_4t_8t() {
    let pars = [Par::Threads(2), Par::Threads(4), Par::Threads(8)];
    // Include `433 = 9 * 48 + 1` to exercise the 1-column fringe slab `solve_rows` AXPY rounding!
    let orders: &[usize] = &[255, 433, 512, 1023, 1024, 1536];

    for &n in orders {
        // 1. General invertible (`Lu::factor_with_par`)
        let inv = gen_invertible(n, 3_300 + n as u64);
        let seq_inv = Lu::factor_with_par(inv.as_ref(), Par::Seq).unwrap();
        for &par in &pars {
            let par_inv = Lu::factor_with_par(inv.as_ref(), par).unwrap();
            assert_eq!(par_inv.row_permutation(), seq_inv.row_permutation());
            assert_eq!(
                par_inv.parity_sign().to_bits(),
                seq_inv.parity_sign().to_bits()
            );
            assert_mat_bits_eq(
                par_inv.factors(),
                seq_inv.factors(),
                &format!("Lu::factor (inv) n={n} par={par:?}"),
            );
        }

        // 2. Heavy off-diagonal row swaps (`Lu::factor_in_place`)
        if n <= 1024 || !cfg!(debug_assertions) {
            let mut piv = gen_pivoted_lu(n, 4_400 + n as u64);
            if n > 23 {
                piv[(23, 0)] = -0.0;
                piv[(11, 5)] = f64::from_bits(7);
            }
            let mut seq_work = piv.clone();
            let mut seq_perm = vec![0_usize; n];
            let mut ws_seq = Workspace::new();
            let seq_sign =
                Lu::factor_in_place(seq_work.as_mut(), &mut seq_perm, Par::Seq, &mut ws_seq)
                    .unwrap();

            for &par in &pars {
                let mut par_work = piv.clone();
                let mut par_perm = vec![0_usize; n];
                let mut ws = Workspace::new();
                let par_sign =
                    Lu::factor_in_place(par_work.as_mut(), &mut par_perm, par, &mut ws).unwrap();
                assert_eq!(par_sign.to_bits(), seq_sign.to_bits());
                assert_eq!(par_perm, seq_perm);
                assert_mat_bits_eq(
                    par_work.as_ref(),
                    seq_work.as_ref(),
                    &format!("Lu::factor_in_place (heavy-piv) n={n} par={par:?}"),
                );
            }
        }
    }

    // 3. Permuted column-dominant (`VERIFY = true` fast path + disputed fallback) & padded stride.
    let n = 533;
    let perm_dom = Mat::from_fn(n, n, |i, j| {
        let r = (i + n / 3) % n;
        if r == j {
            12.0
        } else {
            (((r * 17 + j * 13 + 3) % 61) as f64 - 30.0) / (16.0 * n as f64)
        }
    });
    let seq_dom = Lu::factor_with_par(perm_dom.as_ref(), Par::Seq).unwrap();

    let ld = n + 3;
    let mut padded_seq = vec![f64::NAN; ld * n];
    for j in 0..n {
        for i in 0..n {
            padded_seq[j * ld + i] = perm_dom[(i, j)];
        }
    }
    let mut p_seq = vec![0_usize; n];
    let mut ws_seq = Workspace::new();
    {
        let view = MatMut::from_strided_slice_mut(&mut padded_seq, n, n, 1, ld).unwrap();
        Lu::factor_in_place(view, &mut p_seq, Par::Seq, &mut ws_seq).unwrap();
    }

    for &par in &pars {
        let par_dom = Lu::factor_with_par(perm_dom.as_ref(), par).unwrap();
        assert_eq!(par_dom.row_permutation(), seq_dom.row_permutation());
        assert_eq!(
            par_dom.parity_sign().to_bits(),
            seq_dom.parity_sign().to_bits()
        );
        assert_mat_bits_eq(
            par_dom.factors(),
            seq_dom.factors(),
            &format!("Lu::factor (permuted-dom) n={n} par={par:?}"),
        );

        let mut padded_par = vec![f64::NAN; ld * n];
        for j in 0..n {
            for i in 0..n {
                padded_par[j * ld + i] = perm_dom[(i, j)];
            }
        }
        let mut p_par = vec![0_usize; n];
        let mut ws = Workspace::new();
        {
            let view = MatMut::from_strided_slice_mut(&mut padded_par, n, n, 1, ld).unwrap();
            Lu::factor_in_place(view, &mut p_par, par, &mut ws).unwrap();
        }
        assert_eq!(p_par, p_seq);
        for (&g, &w) in padded_par.iter().zip(padded_seq.iter()) {
            if w.is_nan() {
                assert!(g.is_nan());
            } else {
                assert_eq!(g.to_bits(), w.to_bits());
            }
        }
    }
}

#[test]
fn cholesky_canonical_error_precedence_1t_2t_4t_8t() {
    let pars = [Par::Threads(2), Par::Threads(4), Par::Threads(8)];
    let n = 528; // 11 panels of 48 -> exercises parallel look-ahead + CoopQueue + tail

    let check_all_pars = |a: &Mat<f64>, label: &str| -> Error {
        let mut seq_m = a.clone();
        let mut ws_seq = Workspace::new();
        let want_in_place =
            Cholesky::factor_in_place(seq_m.as_mut(), Par::Seq, &mut ws_seq).unwrap_err();
        let want_owned = Cholesky::factor_with_par(a.as_ref(), Par::Seq).unwrap_err();
        assert_eq!(want_owned, want_in_place, "{label}: owned vs in_place Seq");

        for &par in &pars {
            let got_owned = Cholesky::factor_with_par(a.as_ref(), par).unwrap_err();
            assert_eq!(got_owned, want_owned, "{label}: factor_with_par {par:?}");

            let mut m = a.clone();
            let mut ws = Workspace::new();
            let got_in_place = Cholesky::factor_in_place(m.as_mut(), par, &mut ws).unwrap_err();
            assert_eq!(
                got_in_place, want_in_place,
                "{label}: factor_in_place {par:?}"
            );
        }
        want_owned
    };

    // 1. Multiple NonFiniteInput in lower triangle (earliest col-major lower index wins; upper NaN ignored).
    {
        let mut a = gen_spd_dominant(n, 7_001);
        a[(0, 5)] = f64::NAN; // strict upper -> ignored
        a[(120, 10)] = f64::INFINITY;
        a[(300, 4)] = f64::NAN; // col 4 < col 10 -> must win!
        let err = check_all_pars(&a, "chol_multi_nonfinite");
        assert_eq!(
            err,
            Error::NonFiniteInput {
                name: "a".to_owned(),
                index: 4 * n + 300,
            }
        );
    }

    // 2. Interior look-ahead NotPositiveDefinite (panel 3, col 147) beats later bad pivots (panel 6, col 290).
    {
        let mut a = gen_spd_general(n, 7_002);
        a[(147, 147)] = -2.0;
        a[(290, 290)] = -9.0;
        a[(490, 490)] = 0.0;
        let err = check_all_pars(&a, "chol_interior_npd");
        assert!(
            matches!(
                err,
                Error::NotPositiveDefinite {
                    pivot_index: 147,
                    ..
                }
            ),
            "unexpected err: {err:?}"
        );
    }

    // 3. L21 division overflow (`column_overflow`) at col 97 (panel 2) beats later NPD at col 200 (panel 4).
    {
        let mut a = Mat::<f64>::identity(n, n);
        a[(97, 97)] = 1e-308; // sqrt = 1e-154
        a[(250, 97)] = 1e200; // 1e200 / 1e-154 -> +Inf in L21 col 97!
        a[(200, 200)] = -5.0; // later panel NPD
        let err = check_all_pars(&a, "chol_l21_overflow_before_npd");
        assert!(
            matches!(err, Error::NumericalInstability { ref detail } if detail.contains("97")),
            "unexpected err: {err:?}"
        );
    }

    // 4. Guarded-step (> 2^480) Schur complement overflow in C vs next-panel NPD:
    //    Step 0 produces L21 ~ 1e200 (> 2^480); panel 1 diagonal is still SPD (48 x 48 identity),
    //    while C^{(0)} at col 100 overflows `1.0 - (1e200)^2 = -Inf`!
    {
        let mut a = Mat::<f64>::identity(n, n);
        a[(100, 0)] = 1e200;
        a[(300, 300)] = -10.0;
        let err = check_all_pars(&a, "chol_guarded_c_overflow");
        assert!(
            matches!(err, Error::NonFiniteInput { ref name, .. } if name == "c"),
            "expected guarded C overflow before col 300 NPD, got {err:?}"
        );
    }
}

#[test]
fn lu_canonical_error_precedence_1t_2t_4t_8t() {
    let pars = [Par::Threads(2), Par::Threads(4), Par::Threads(8)];
    let n = 528; // 11 panels of 48

    let check_all_pars = |a: &Mat<f64>, label: &str| -> Error {
        let mut seq_m = a.clone();
        let mut seq_p = vec![0_usize; n];
        let mut ws_seq = Workspace::new();
        let want_in_place =
            Lu::factor_in_place(seq_m.as_mut(), &mut seq_p, Par::Seq, &mut ws_seq).unwrap_err();
        let want_owned = Lu::factor_with_par(a.as_ref(), Par::Seq).unwrap_err();
        assert_eq!(want_owned, want_in_place, "{label}: owned vs in_place Seq");

        for &par in &pars {
            let got_owned = Lu::factor_with_par(a.as_ref(), par).unwrap_err();
            assert_eq!(got_owned, want_owned, "{label}: factor_with_par {par:?}");

            let mut m = a.clone();
            let mut p = vec![0_usize; n];
            let mut ws = Workspace::new();
            let got_in_place = Lu::factor_in_place(m.as_mut(), &mut p, par, &mut ws).unwrap_err();
            assert_eq!(
                got_in_place, want_in_place,
                "{label}: factor_in_place {par:?}"
            );
        }
        want_owned
    };

    // 1. Multiple NonFiniteInput in A (parallel copy + atomic finiteness fold must report earliest col-major index).
    {
        let mut a = gen_invertible(n, 8_001);
        a[(15, 200)] = f64::NAN;
        a[(500, 3)] = f64::NEG_INFINITY; // col 3 < col 200 -> wins!
        let err = check_all_pars(&a, "lu_multi_nonfinite");
        assert_eq!(
            err,
            Error::NonFiniteInput {
                name: "a".to_owned(),
                index: 3 * n + 500,
            }
        );
    }

    // 2. Interior look-ahead SingularMatrix at col 99 (panel 2) beats later SingularMatrix at cols 195, 310.
    {
        let mut a = Mat::<f64>::identity(n, n);
        a[(99, 99)] = 0.0;
        a[(195, 195)] = 0.0;
        a[(310, 310)] = 0.0;
        let err = check_all_pars(&a, "lu_multi_singular");
        assert!(
            matches!(err, Error::SingularMatrix { ref detail } if detail.contains("99")),
            "unexpected err: {err:?}"
        );
    }

    // 3. Step 1 trailing `solve_panel_rows` overflow in a late slab (col 400) MUST beat
    //    Step 2 `SingularMatrix` in critical-path panel 2 (col 98)!
    {
        let mut a = Mat::<f64>::identity(n, n);
        // In panel 1 (cols 48..96), make L[(49, 48)] = -1.0 and U[(48, 400)] = f64::MAX, U[(49, 400)] = f64::MAX
        // so forward-substitution `U[49, 400] -= L[49, 48] * U[48, 400]` overflows to +Inf at step 1!
        a[(48, 48)] = 2.0;
        a[(49, 48)] = -2.0; // multiplier L[49, 48] = -1.0 (no row swap since |2| >= |-2|)
        a[(48, 400)] = f64::MAX;
        a[(49, 400)] = f64::MAX;
        // Meanwhile panel 2 has a zero column at 98! Step 1 overflow MUST win over step 2 singular!
        a[(98, 98)] = 0.0;
        let err = check_all_pars(&a, "lu_step1_trsm_overflow_beats_step2_singular");
        assert!(
            matches!(err, Error::NumericalInstability { .. }),
            "expected step 1 TRSM NumericalInstability before step 2 SingularMatrix, got {err:?}"
        );
    }

    // 4. Same-step `solve_panel_rows` overflow in a LATE slab (col 410) beats `gemm` NonFiniteInput("c")
    //    in an EARLY slab (col 60) at step 0!
    {
        let mut a = Mat::<f64>::identity(n, n);
        a[(0, 0)] = 2.0;
        a[(1, 0)] = 2.0; // L[1, 0] = 1.0
        a[(100, 0)] = 1e200; // L[100, 0] = 0.5e200
        // Early slab 1 (col 60): U[0, 60] = 1e200 stays finite in TRSM, then GEMM overflows C[100, 60]!
        a[(0, 60)] = 1e200;
        // Late slab (col 410): U[0, 410] = f64::MAX, U[1, 410] = -f64::MAX overflows right in TRSM!
        a[(0, 410)] = f64::MAX;
        a[(1, 410)] = -f64::MAX;
        let err = check_all_pars(&a, "lu_same_step_trsm_beats_gemm");
        assert!(
            matches!(err, Error::NumericalInstability { .. }),
            "expected step 0 TRSM NumericalInstability before step 0 GEMM NonFiniteInput, got {err:?}"
        );
    }

    // 5. True same-step (`s = 1`) precedence across distinct `NumericalInstability` stages:
    //    Step 0 (`cols 0..48`) is pure identity and succeeds on every slab.
    //    At step `s = 1` (`cols 48..96`), early slab `c = 2` (col 110) passes `TRSM` (`U[48,110] = MAX`,
    //    `U[49,110] = -MAX` finite) and fails in `GEMM` (`key = (1, 2, 14)`, `"sum of triple products..."`),
    //    while late slab `c = 8` (col 410) fails in `TRSM` (`key = (1, 1, 314)`, `"LU produced non-finite..."`).
    //    Workers claiming `c = 2` first must NOT cut off step `s = 1` before `c = 8` runs!
    {
        let mut a = Mat::<f64>::identity(n, n);
        a[(48, 48)] = 1.0;
        a[(49, 48)] = 1.0; // L[49, 48] = 1.0 (inside panel 1, no row swap)
        a[(150, 48)] = 1.0; // L[150, 48] = 1.0 (below panel 1, no row swap)
        // Early slab `c = 2` (col 110): TRSM stays finite, GEMM overflows `C[150, 110]` at step `s = 1`!
        a[(48, 110)] = f64::MAX;
        a[(150, 110)] = -f64::MAX;
        // Late slab `c = 8` (col 410): TRSM overflows `U[49, 410]` at step `s = 1`!
        a[(48, 410)] = f64::MAX;
        a[(49, 410)] = -f64::MAX;
        let err = check_all_pars(&a, "lu_same_step1_trsm_late_beats_gemm_early");
        assert_eq!(
            err,
            Error::NumericalInstability {
                detail: "LU produced non-finite trailing panel entries".to_owned(),
            }
        );
    }
}
