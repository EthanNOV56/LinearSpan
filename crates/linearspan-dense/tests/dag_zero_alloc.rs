//! Integration test verifying:
//! 1. Strictly `0` heap allocations under `Par::Threads(4)` (warmed `Workspace` + `with_batch`)
//!    for `Cholesky::factor_in_place` (`N = 500, 768`), `Lu::factor_in_place` (`N = 500, 768`),
//!    `SymEig::factor_into` (`N = 400, 600`), `SymEig::eigenvalues_only_into_with_par` (`N = 400, 600`),
//!    and the parked `Mutex`/`Condvar` kernel wait/notify slow path used by `DagSignal::park_until`.
//! 2. `0`-ULP bitwise `1T == 2T == 3T == 4T == 8T` parity across all neighbor crossover dimensions
//!    `[255, 256, 300, 383, 384, 385, 400, 431, 432, 433, 499, 500, 512, 575, 576, 577, 768, 1024]`.
//! 3. Oversubscribed 16-thread stress verification (`Cholesky`, `Lu`, `SymEig`) including
//!    `0`-ULP parity and deterministic fail-closed error precedence on injected `NaN` / non-SPD pivots.
//!
//! Runs inside a single `#[test]` entry point so no concurrent `libtest` worker thread can inject
//! allocations while `CountingAllocator` measures zero-allocation regions.

#![allow(
    clippy::unwrap_used,
    reason = "Integration test helpers unwrap expected solver outcomes."
)]

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::{
    Barrier, Condvar, Mutex,
    atomic::{AtomicUsize, Ordering, fence},
};
use std::time::Duration;

use linearspan_blas as _;
use linearspan_core::{Error, Mat, Par, Workspace};
use linearspan_dense::{Cholesky, Lu, SymEig, SymEigBuffer};

struct CountingAllocator;

static ALLOC_CALLS: AtomicUsize = AtomicUsize::new(0);
static REALLOC_CALLS: AtomicUsize = AtomicUsize::new(0);
static DEALLOC_CALLS: AtomicUsize = AtomicUsize::new(0);
static ALLOC_BYTES: AtomicUsize = AtomicUsize::new(0);

#[global_allocator]
static GLOBAL_ALLOC: CountingAllocator = CountingAllocator;

#[allow(
    unsafe_code,
    reason = "GlobalAlloc implementation required to count heap allocations in zero-alloc tests."
)]
// SAFETY: Delegates every allocator operation directly to `std::alloc::System` while incrementing
// lock-free atomic counters without re-entering the allocator.
unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        ALLOC_CALLS.fetch_add(1, Ordering::Relaxed);
        ALLOC_BYTES.fetch_add(layout.size(), Ordering::Relaxed);
        // SAFETY: Caller upholds `GlobalAlloc::alloc` layout invariants for `System`.
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        ALLOC_CALLS.fetch_add(1, Ordering::Relaxed);
        ALLOC_BYTES.fetch_add(layout.size(), Ordering::Relaxed);
        // SAFETY: Caller upholds `GlobalAlloc::alloc_zeroed` layout invariants for `System`.
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        REALLOC_CALLS.fetch_add(1, Ordering::Relaxed);
        ALLOC_BYTES.fetch_add(new_size, Ordering::Relaxed);
        // SAFETY: Caller upholds `GlobalAlloc::realloc` pointer and layout invariants for `System`.
        unsafe { System.realloc(ptr, layout, new_size) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        DEALLOC_CALLS.fetch_add(1, Ordering::Relaxed);
        // SAFETY: Caller upholds `GlobalAlloc::dealloc` pointer and layout invariants for `System`.
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct AllocSnapshot {
    allocs: usize,
    reallocs: usize,
    deallocs: usize,
    bytes: usize,
}

fn snapshot() -> AllocSnapshot {
    AllocSnapshot {
        allocs: ALLOC_CALLS.load(Ordering::Relaxed),
        reallocs: REALLOC_CALLS.load(Ordering::Relaxed),
        deallocs: DEALLOC_CALLS.load(Ordering::Relaxed),
        bytes: ALLOC_BYTES.load(Ordering::Relaxed),
    }
}

fn make_spd_poisoned(n: usize) -> Mat<f64> {
    let poison = f64::from_bits(f64::NAN.to_bits() | 29);
    let scale = 64.0 * n.max(1) as f64;
    Mat::from_fn(n, n, |i, j| {
        if i < j {
            poison
        } else if i == j {
            3.75 + (i % 7) as f64 * 0.125
        } else {
            (((i * 37 + j * 19 + 5) % 127) as f64 - 63.0) / scale
        }
    })
}

fn make_lu_mat(n: usize) -> Mat<f64> {
    let scale = 32.0 * n.max(1) as f64;
    Mat::from_fn(n, n, |i, j| {
        let pivot_row = (j + n / 3 + 7) % n;
        let base = (((i * 23 + j * 13 + 3) % 97) as f64 - 48.0) / scale;
        if i == pivot_row { base + 5.5 } else { base }
    })
}

fn make_sym_mat(n: usize) -> Mat<f64> {
    Mat::from_fn(n, n, |i, j| {
        let lo = i.min(j);
        let hi = i.max(j);
        let base = (((lo * 53 + hi * 17 + lo * hi * 3) % 997) as f64 - 498.0) / 1024.0;
        if i == j { base + 2.0 } else { base }
    })
}

fn check_parked_signal_zero_alloc() {
    // Mirrors the exact stack-resident `DagSignal::park_until` + `notify_all` slow path
    // (Dekker `SeqCst` fence + `Mutex<usize>` + `Condvar::wait_timeout` + `notify_all`).
    const ROUNDS: usize = 6;
    let epoch = AtomicUsize::new(0);
    let parked = AtomicUsize::new(0);
    let generation = Mutex::new(0_usize);
    let cvar = Condvar::new();
    let stage = AtomicUsize::new(0);
    let ack = AtomicUsize::new(0);
    let start_barrier = Barrier::new(2);
    let end_barrier = Barrier::new(2);

    std::thread::scope(|s| {
        s.spawn(|| {
            start_barrier.wait();
            for r in 1..=ROUNDS {
                parked.fetch_add(1, Ordering::SeqCst);
                fence(Ordering::SeqCst);
                let mut g = generation.lock().unwrap_or_else(|e| e.into_inner());
                let observed = *g;
                while stage.load(Ordering::Acquire) < r && *g == observed {
                    g = cvar
                        .wait_timeout(g, Duration::from_micros(250))
                        .unwrap_or_else(|e| e.into_inner())
                        .0;
                }
                drop(g);
                parked.fetch_sub(1, Ordering::SeqCst);
                ack.store(r, Ordering::Release);
            }
            end_barrier.wait();
        });

        start_barrier.wait();
        let before = snapshot();
        for r in 1..=ROUNDS {
            while parked.load(Ordering::SeqCst) == 0 {
                std::hint::spin_loop();
            }
            stage.store(r, Ordering::Release);
            epoch.fetch_add(1, Ordering::AcqRel);
            fence(Ordering::SeqCst);
            if parked.load(Ordering::SeqCst) != 0 {
                let mut g = generation.lock().unwrap_or_else(|e| e.into_inner());
                *g = g.wrapping_add(1);
                drop(g);
                cvar.notify_all();
            }
            while ack.load(Ordering::Acquire) < r {
                std::hint::spin_loop();
            }
        }
        let after = snapshot();
        assert_eq!(
            after, before,
            "parked Mutex/Condvar wait_timeout + notify_all slow path allocated"
        );
        end_barrier.wait();
    });
}

fn check_parallel_dag_zero_alloc() {
    for n in [500_usize, 768] {
        let chol_src = make_spd_poisoned(n);
        let mut chol_work = Mat::zeros(n, n);
        let mut ws_chol = Workspace::new();

        let lu_src = make_lu_mat(n);
        let mut lu_work = Mat::zeros(n, n);
        let mut perm = vec![0_usize; n];
        let mut ws_lu = Workspace::new();

        Par::Threads(4)
            .with_batch(|batch| -> linearspan_core::Result<()> {
                chol_work.as_mut().copy_from(chol_src.as_ref())?;
                Cholesky::factor_in_place(chol_work.as_mut(), batch, &mut ws_chol)?;
                let cap_chol = ws_chol.capacity_bytes();

                let before_chol = snapshot();
                for _ in 0..2 {
                    ws_chol.reset();
                    chol_work.as_mut().copy_from(chol_src.as_ref())?;
                    Cholesky::factor_in_place(chol_work.as_mut(), batch, &mut ws_chol)?;
                }
                let after_chol = snapshot();
                assert_eq!(
                    after_chol, before_chol,
                    "Cholesky::factor_in_place 4T allocated at n={n}"
                );
                assert_eq!(ws_chol.capacity_bytes(), cap_chol);

                lu_work.as_mut().copy_from(lu_src.as_ref())?;
                Lu::factor_in_place(lu_work.as_mut(), &mut perm, batch, &mut ws_lu)?;
                let cap_lu = ws_lu.capacity_bytes();

                let before_lu = snapshot();
                for _ in 0..2 {
                    ws_lu.reset();
                    lu_work.as_mut().copy_from(lu_src.as_ref())?;
                    Lu::factor_in_place(lu_work.as_mut(), &mut perm, batch, &mut ws_lu)?;
                }
                let after_lu = snapshot();
                assert_eq!(
                    after_lu, before_lu,
                    "Lu::factor_in_place 4T allocated at n={n}"
                );
                assert_eq!(ws_lu.capacity_bytes(), cap_lu);
                Ok(())
            })
            .unwrap();
    }

    for n in [400_usize, 600] {
        let sym_src = make_sym_mat(n);
        let mut eig_buf = SymEigBuffer::default();
        let mut ws_eig = Workspace::new();
        let mut evals = vec![0.0_f64; n];
        let mut ws_vals = Workspace::new();

        Par::Threads(4)
            .with_batch(|batch| -> linearspan_core::Result<()> {
                let _ = SymEig::factor_into(sym_src.as_ref(), batch, &mut eig_buf, &mut ws_eig)?;
                let cap_eig = ws_eig.capacity_bytes();

                let before_eig = snapshot();
                for _ in 0..2 {
                    ws_eig.reset();
                    let _ =
                        SymEig::factor_into(sym_src.as_ref(), batch, &mut eig_buf, &mut ws_eig)?;
                }
                let after_eig = snapshot();
                assert_eq!(
                    after_eig, before_eig,
                    "SymEig::factor_into 4T allocated at n={n}"
                );
                assert_eq!(ws_eig.capacity_bytes(), cap_eig);

                SymEig::eigenvalues_only_into_with_par(
                    sym_src.as_ref(),
                    &mut evals,
                    batch,
                    &mut ws_vals,
                )?;
                let cap_vals = ws_vals.capacity_bytes();

                let before_vals = snapshot();
                for _ in 0..2 {
                    ws_vals.reset();
                    SymEig::eigenvalues_only_into_with_par(
                        sym_src.as_ref(),
                        &mut evals,
                        batch,
                        &mut ws_vals,
                    )?;
                }
                let after_vals = snapshot();
                assert_eq!(
                    after_vals, before_vals,
                    "SymEig::eigenvalues_only_into_with_par 4T allocated at n={n}"
                );
                assert_eq!(ws_vals.capacity_bytes(), cap_vals);
                Ok(())
            })
            .unwrap();
    }
}

fn assert_mat_bits_eq(got: &Mat<f64>, expected: &Mat<f64>, label: &str) {
    assert_eq!(got.shape(), expected.shape(), "{label}: shape mismatch");
    for j in 0..got.ncols() {
        for i in 0..got.nrows() {
            assert_eq!(
                got[(i, j)].to_bits(),
                expected[(i, j)].to_bits(),
                "{label}: bit mismatch at ({i}, {j})"
            );
        }
    }
}

fn check_neighbor_dimension_0ulp_parity() {
    const ORDERS: &[usize] = &[
        255, 256, 300, 383, 384, 385, 400, 431, 432, 433, 499, 500, 512, 575, 576, 577, 768, 1024,
    ];
    const PARS: &[Par] = &[
        Par::Threads(2),
        Par::Threads(3),
        Par::Threads(4),
        Par::Threads(8),
    ];

    let mut ws = Workspace::new();
    let mut eig_buf = SymEigBuffer::default();

    for &n in ORDERS {
        // 1. Cholesky::factor_in_place (with poisoned strict upper triangle)
        let chol_src = make_spd_poisoned(n);
        let mut chol_seq = chol_src.clone();
        ws.reset();
        Cholesky::factor_in_place(chol_seq.as_mut(), Par::Seq, &mut ws).unwrap();

        let mut chol_par = Mat::zeros(n, n);
        for &par in PARS {
            ws.reset();
            chol_par.as_mut().copy_from(chol_src.as_ref()).unwrap();
            Cholesky::factor_in_place(chol_par.as_mut(), par, &mut ws).unwrap();
            assert_mat_bits_eq(&chol_par, &chol_seq, &format!("Cholesky n={n} {par:?}"));
        }

        // 2. Lu::factor_in_place
        let lu_src = make_lu_mat(n);
        let mut lu_seq = lu_src.clone();
        let mut perm_seq = vec![0_usize; n];
        ws.reset();
        let sign_seq =
            Lu::factor_in_place(lu_seq.as_mut(), &mut perm_seq, Par::Seq, &mut ws).unwrap();

        let mut lu_par = Mat::zeros(n, n);
        let mut perm_par = vec![0_usize; n];
        for &par in PARS {
            ws.reset();
            lu_par.as_mut().copy_from(lu_src.as_ref()).unwrap();
            let sign_par =
                Lu::factor_in_place(lu_par.as_mut(), &mut perm_par, par, &mut ws).unwrap();
            assert_eq!(
                sign_par.to_bits(),
                sign_seq.to_bits(),
                "LU sign mismatch n={n} {par:?}"
            );
            assert_eq!(perm_par, perm_seq, "LU perm mismatch n={n} {par:?}");
            assert_mat_bits_eq(&lu_par, &lu_seq, &format!("LU n={n} {par:?}"));
        }

        // 3. SymEig::factor_into & SymEig::eigenvalues_only_into_with_par
        let sym_src = make_sym_mat(n);
        ws.reset();
        let eig_seq_view =
            SymEig::factor_into(sym_src.as_ref(), Par::Seq, &mut eig_buf, &mut ws).unwrap();
        let seq_evals: Vec<u64> = eig_seq_view
            .eigenvalues()
            .iter()
            .map(|v| v.to_bits())
            .collect();
        let seq_evecs = Mat::from_fn(n, n, |i, j| eig_seq_view.eigenvectors()[(i, j)]);

        let mut vals_seq = vec![0.0_f64; n];
        ws.reset();
        SymEig::eigenvalues_only_into_with_par(sym_src.as_ref(), &mut vals_seq, Par::Seq, &mut ws)
            .unwrap();
        let seq_vo_bits: Vec<u64> = vals_seq.iter().map(|v| v.to_bits()).collect();

        let mut vals_par = vec![0.0_f64; n];
        for &par in PARS {
            ws.reset();
            let eig_par_view =
                SymEig::factor_into(sym_src.as_ref(), par, &mut eig_buf, &mut ws).unwrap();
            let par_evals: Vec<u64> = eig_par_view
                .eigenvalues()
                .iter()
                .map(|v| v.to_bits())
                .collect();
            assert_eq!(
                par_evals, seq_evals,
                "SymEig eigenvalues mismatch n={n} {par:?}"
            );
            for j in 0..n {
                for i in 0..n {
                    assert_eq!(
                        eig_par_view.eigenvectors()[(i, j)].to_bits(),
                        seq_evecs[(i, j)].to_bits(),
                        "SymEig eigenvectors mismatch n={n} {par:?} at ({i}, {j})"
                    );
                }
            }

            ws.reset();
            SymEig::eigenvalues_only_into_with_par(sym_src.as_ref(), &mut vals_par, par, &mut ws)
                .unwrap();
            let par_vo_bits: Vec<u64> = vals_par.iter().map(|v| v.to_bits()).collect();
            assert_eq!(
                par_vo_bits, seq_vo_bits,
                "SymEig eigenvalues_only mismatch n={n} {par:?}"
            );
        }
    }
}

fn check_oversubscribed_16_thread_stress_and_error_precedence() {
    // 1. Oversubscribed 16-thread stress: 16 OS threads concurrently driving `Par::Threads(16)`
    //    and `Par::Threads(4)` across Cholesky (500, 768), Lu (500, 768), and SymEig (400, 600).
    let chol500_src = make_spd_poisoned(500);
    let chol768_src = make_spd_poisoned(768);
    let lu500_src = make_lu_mat(500);
    let lu768_src = make_lu_mat(768);
    let sym400_src = make_sym_mat(400);
    let sym600_src = make_sym_mat(600);

    let mut ws_ref = Workspace::new();
    let mut chol500_seq = chol500_src.clone();
    Cholesky::factor_in_place(chol500_seq.as_mut(), Par::Seq, &mut ws_ref).unwrap();
    let mut chol768_seq = chol768_src.clone();
    Cholesky::factor_in_place(chol768_seq.as_mut(), Par::Seq, &mut ws_ref).unwrap();

    let mut lu500_seq = lu500_src.clone();
    let mut perm500_seq = vec![0_usize; 500];
    let sign500_seq =
        Lu::factor_in_place(lu500_seq.as_mut(), &mut perm500_seq, Par::Seq, &mut ws_ref).unwrap();
    let mut lu768_seq = lu768_src.clone();
    let mut perm768_seq = vec![0_usize; 768];
    let sign768_seq =
        Lu::factor_in_place(lu768_seq.as_mut(), &mut perm768_seq, Par::Seq, &mut ws_ref).unwrap();

    let sym400_seq = SymEig::eigenvalues_only_with_par(sym400_src.as_ref(), Par::Seq).unwrap();
    let sym600_seq = SymEig::eigenvalues_only_with_par(sym600_src.as_ref(), Par::Seq).unwrap();

    // 2. Deterministic fail-closed error precedence fixtures (injected non-SPD pivot and NaN).
    let mut chol_non_spd = make_spd_poisoned(500);
    chol_non_spd[(120, 120)] = -1.0;
    chol_non_spd[(240, 240)] = -2.0;
    let chol_non_spd_err =
        Cholesky::factor_in_place(chol_non_spd.clone().as_mut(), Par::Seq, &mut ws_ref)
            .unwrap_err();
    assert!(matches!(
        chol_non_spd_err,
        Error::NotPositiveDefinite {
            pivot_index: 120,
            ..
        }
    ));

    let mut chol_nan = make_spd_poisoned(500);
    chol_nan[(300, 10)] = f64::NAN;
    chol_nan[(450, 200)] = f64::INFINITY;
    let chol_nan_err =
        Cholesky::factor_in_place(chol_nan.clone().as_mut(), Par::Seq, &mut ws_ref).unwrap_err();
    assert_eq!(
        chol_nan_err,
        Error::NonFiniteInput {
            name: "a".to_owned(),
            index: 10 * 500 + 300,
        }
    );

    let mut lu_nan = make_lu_mat(500);
    lu_nan[(250, 15)] = f64::NAN;
    let mut perm_err = vec![0_usize; 500];
    let lu_nan_err = Lu::factor_in_place(
        lu_nan.clone().as_mut(),
        &mut perm_err,
        Par::Seq,
        &mut ws_ref,
    )
    .unwrap_err();

    let mut sym_nan = make_sym_mat(600);
    sym_nan[(400, 12)] = f64::NAN;
    sym_nan[(12, 400)] = f64::NAN;
    let sym_nan_err = SymEig::eigenvalues_only_with_par(sym_nan.as_ref(), Par::Seq).unwrap_err();

    // Verify all 16 concurrent threads under oversubscription.
    let barrier = Barrier::new(16);
    std::thread::scope(|s| {
        for tid in 0..16_usize {
            let par = if tid % 2 == 0 {
                Par::Threads(16)
            } else {
                Par::Threads(4)
            };
            let b = &barrier;
            let c500 = &chol500_src;
            let c500_ref = &chol500_seq;
            let c768 = &chol768_src;
            let c768_ref = &chol768_seq;
            let l500 = &lu500_src;
            let l500_ref = &lu500_seq;
            let p500_ref = &perm500_seq;
            let l768 = &lu768_src;
            let l768_ref = &lu768_seq;
            let p768_ref = &perm768_seq;
            let s400 = &sym400_src;
            let s400_ref = &sym400_seq;
            let s600 = &sym600_src;
            let s600_ref = &sym600_seq;
            let c_bad = &chol_non_spd;
            let c_bad_err = &chol_non_spd_err;
            let c_nan = &chol_nan;
            let c_nan_err = &chol_nan_err;
            let l_nan = &lu_nan;
            let l_nan_err = &lu_nan_err;
            let s_nan = &sym_nan;
            let s_nan_err = &sym_nan_err;

            s.spawn(move || {
                let mut ws = Workspace::new();
                b.wait();
                match tid % 6 {
                    0 => {
                        let mut work = c500.clone();
                        Cholesky::factor_in_place(work.as_mut(), par, &mut ws).unwrap();
                        assert_mat_bits_eq(&work, c500_ref, "oversub Cholesky 500");
                    }
                    1 => {
                        let mut work = c768.clone();
                        Cholesky::factor_in_place(work.as_mut(), par, &mut ws).unwrap();
                        assert_mat_bits_eq(&work, c768_ref, "oversub Cholesky 768");
                    }
                    2 => {
                        let mut work = l500.clone();
                        let mut perm = vec![0_usize; 500];
                        let sign =
                            Lu::factor_in_place(work.as_mut(), &mut perm, par, &mut ws).unwrap();
                        assert_eq!(sign.to_bits(), sign500_seq.to_bits());
                        assert_eq!(&perm, p500_ref);
                        assert_mat_bits_eq(&work, l500_ref, "oversub LU 500");
                    }
                    3 => {
                        let mut work = l768.clone();
                        let mut perm = vec![0_usize; 768];
                        let sign =
                            Lu::factor_in_place(work.as_mut(), &mut perm, par, &mut ws).unwrap();
                        assert_eq!(sign.to_bits(), sign768_seq.to_bits());
                        assert_eq!(&perm, p768_ref);
                        assert_mat_bits_eq(&work, l768_ref, "oversub LU 768");
                    }
                    4 => {
                        let mut vals = vec![0.0_f64; 400];
                        SymEig::eigenvalues_only_into_with_par(
                            s400.as_ref(),
                            &mut vals,
                            par,
                            &mut ws,
                        )
                        .unwrap();
                        for (a, b) in vals.iter().zip(s400_ref.iter()) {
                            assert_eq!(a.to_bits(), b.to_bits());
                        }
                    }
                    _ => {
                        let mut vals = vec![0.0_f64; 600];
                        SymEig::eigenvalues_only_into_with_par(
                            s600.as_ref(),
                            &mut vals,
                            par,
                            &mut ws,
                        )
                        .unwrap();
                        for (a, b) in vals.iter().zip(s600_ref.iter()) {
                            assert_eq!(a.to_bits(), b.to_bits());
                        }
                    }
                }

                // Deterministic fail-closed error checks under oversubscribed parallelism.
                assert_eq!(
                    &Cholesky::factor_in_place(c_bad.clone().as_mut(), par, &mut ws).unwrap_err(),
                    c_bad_err
                );
                assert_eq!(
                    &Cholesky::factor_in_place(c_nan.clone().as_mut(), par, &mut ws).unwrap_err(),
                    c_nan_err
                );
                let mut p_err = vec![0_usize; 500];
                assert_eq!(
                    &Lu::factor_in_place(l_nan.clone().as_mut(), &mut p_err, par, &mut ws)
                        .unwrap_err(),
                    l_nan_err
                );
                assert_eq!(
                    &SymEig::eigenvalues_only_with_par(s_nan.as_ref(), par).unwrap_err(),
                    s_nan_err
                );
            });
        }
    });
}

#[test]
fn dag_zero_alloc_and_parity_suite() {
    check_parked_signal_zero_alloc();
    check_parallel_dag_zero_alloc();
    check_neighbor_dimension_0ulp_parity();
    check_oversubscribed_16_thread_stress_and_error_precedence();
}
