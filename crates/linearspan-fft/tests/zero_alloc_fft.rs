//! Integration test proving strictly `0` heap allocations, reallocations, and deallocations
//! inside repeated `FftPlan`, `RfftPlan`, and `DctPlan` hot loops (`*_into`, `*_in_place`,
//! smooth Stockham, Bailey Four-Step, Bluestein Chirp-Z, even/odd `RFFT`/`IRFFT`, `DCT-II/III`,
//! and batched transforms) after `Workspace` warm-up, measured via a custom `#[global_allocator]`.
//!
//! Run as a standalone test executable (`harness = false`).

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering};

use linearspan_core::{Complex64, Mat, Par, Result, Workspace};
use linearspan_fft::{DctNorm, DctPlan, FftDirection, FftNorm, FftPlan, RfftPlan};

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
// SAFETY: Delegates every allocator call directly to `std::alloc::System` while incrementing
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

#[derive(Debug)]
struct SuiteReport {
    warm_acc: f64,
    hot_acc: f64,
    warmed_cap: usize,
    after_warm_cap: usize,
    after_hot_cap: usize,
    before: AllocSnapshot,
    after: AllocSnapshot,
}

fn run_zero_alloc_suite() -> Result<SuiteReport> {
    const ITERS: usize = if cfg!(miri) { 2 } else { 8 };

    // 1. Smooth Stockham (`N = 60`), Bluestein prime (`N = 31`), and Bailey (`N = 64` under Miri,
    //    `N = 16384` natively) complex plans.
    let smooth_n = 60;
    let prime_n = 31;
    let bailey_n = if cfg!(miri) { 64 } else { 16_384 };

    let smooth_plan = FftPlan::new(smooth_n)?;
    let prime_plan = FftPlan::new(prime_n)?;
    let bailey_plan = FftPlan::new(bailey_n)?;

    let s_in_re: Vec<f64> = (0..smooth_n).map(|i| (i as f64) * 0.1 - 1.5).collect();
    let s_in_im: Vec<f64> = (0..smooth_n).map(|i| -((i % 7) as f64) * 0.2).collect();
    let mut s_out_re = vec![0.0_f64; smooth_n];
    let mut s_out_im = vec![0.0_f64; smooth_n];
    let s_cplx_in: Vec<Complex64> = s_in_re
        .iter()
        .zip(s_in_im.iter())
        .map(|(&r, &i)| Complex64::new(r, i))
        .collect();
    let mut s_cplx_out = vec![Complex64::default(); smooth_n];

    let p_in_re: Vec<f64> = (0..prime_n).map(|i| (i as f64) * 0.15 - 1.0).collect();
    let p_in_im: Vec<f64> = (0..prime_n).map(|i| ((i * 3) % 11) as f64 * 0.1).collect();
    let mut p_out_re = vec![0.0_f64; prime_n];
    let mut p_out_im = vec![0.0_f64; prime_n];

    let b_in_re: Vec<f64> = (0..bailey_n)
        .map(|i| ((i * 7) % 19) as f64 * 0.05)
        .collect();
    let b_in_im: Vec<f64> = (0..bailey_n)
        .map(|i| -(((i * 5) % 17) as f64) * 0.05)
        .collect();
    let mut b_out_re = vec![0.0_f64; bailey_n];
    let mut b_out_im = vec![0.0_f64; bailey_n];

    // 2. RFFT plans: even (`64`), odd `{3, 5}`-smooth (`45`), and odd prime (`31`).
    let rfft_even = RfftPlan::new(64)?;
    let rfft_odd_s = RfftPlan::new(45)?;
    let rfft_odd_p = RfftPlan::new(31)?;

    let r_even_in: Vec<f64> = (0..64).map(|i| (i as f64) * 0.12 - 2.0).collect();
    let mut r_even_re = vec![0.0_f64; rfft_even.complex_len()];
    let mut r_even_im = vec![0.0_f64; rfft_even.complex_len()];
    let mut r_even_back = vec![0.0_f64; 64];

    let r_odds_in: Vec<f64> = (0..45).map(|i| (i as f64) * 0.09 - 1.0).collect();
    let mut r_odds_spec = vec![Complex64::default(); rfft_odd_s.complex_len()];
    let mut r_odds_back = vec![0.0_f64; 45];

    let r_oddp_in: Vec<f64> = (0..31).map(|i| (i as f64) * 0.11 - 1.2).collect();
    let mut r_oddp_spec = vec![Complex64::default(); rfft_odd_p.complex_len()];
    let mut r_oddp_back = vec![0.0_f64; 31];

    // 3. DCT plans: even (`64`) and odd (`45`).
    let dct_even = DctPlan::new(64)?;
    let dct_odd = DctPlan::new(45)?;
    let mut dct_buf = r_even_in.clone();
    let mut dct_out = vec![0.0_f64; 64];
    let mut dct_odd_out = vec![0.0_f64; 45];

    // 4. Batched matrices (`ColMajor` and `RowMajor`; `ncols = 9` under Miri exercises
    //    8-col ZMM + 4-col YMM + 1D tail under strict provenance).
    let batch_n = if cfg!(miri) { 16 } else { 64 };
    let batch_cols = if cfg!(miri) { 9 } else { 13 };
    let batch_plan = FftPlan::new(batch_n)?;
    let batch_rplan = RfftPlan::new(batch_n)?;
    let batch_dplan = DctPlan::new(batch_n)?;

    let bm_re = Mat::from_fn(batch_n, batch_cols, |r, c| {
        ((r * 7 + c * 3) % 23) as f64 * 0.1 - 1.0
    });
    let bm_im = Mat::from_fn(batch_n, batch_cols, |r, c| {
        ((r * 5 + c * 11) % 19) as f64 * 0.1 - 0.8
    });
    let mut bm_cm_re = Mat::<f64>::zeros(batch_n, batch_cols);
    let mut bm_cm_im = Mat::<f64>::zeros(batch_n, batch_cols);
    let mut bm_out_re = Mat::<f64>::zeros_row_major(batch_n, batch_cols);
    let mut bm_out_im = Mat::<f64>::zeros_row_major(batch_n, batch_cols);
    let mut bm_r_re = Mat::<f64>::zeros(batch_rplan.complex_len(), batch_cols);
    let mut bm_r_im = Mat::<f64>::zeros(batch_rplan.complex_len(), batch_cols);
    let mut bm_r_back = Mat::<f64>::zeros(batch_n, batch_cols);
    let mut bm_dct = bm_re.clone();

    // Pre-size single Workspace to the maximum of all plan budgets.
    let max_bytes = smooth_plan
        .workspace_bytes()?
        .max(prime_plan.workspace_bytes()?)
        .max(bailey_plan.workspace_bytes()?)
        .max(rfft_even.workspace_bytes()?)
        .max(rfft_odd_s.workspace_bytes()?)
        .max(rfft_odd_p.workspace_bytes()?)
        .max(dct_even.workspace_bytes()?)
        .max(dct_odd.workspace_bytes()?)
        .max(batch_plan.batch_workspace_bytes(batch_cols, Par::Seq)?)
        .max(batch_rplan.batch_workspace_bytes(batch_cols, Par::Seq)?)
        .max(batch_dplan.batch_workspace_bytes(batch_cols, Par::Seq)?);

    let mut ws = Workspace::with_capacity_bytes(max_bytes)?;
    let warmed_cap = ws.capacity_bytes();

    let mut run_all = |ws: &mut Workspace| -> Result<f64> {
        ws.reset();
        smooth_plan.exec_split_into(
            FftDirection::Forward,
            FftNorm::Backward,
            &s_in_re,
            &s_in_im,
            &mut s_out_re,
            &mut s_out_im,
            ws,
        )?;
        smooth_plan.exec_split_in_place(
            FftDirection::Backward,
            FftNorm::Backward,
            &mut s_out_re,
            &mut s_out_im,
            ws,
        )?;
        smooth_plan.exec_into(
            FftDirection::Forward,
            FftNorm::Ortho,
            &s_cplx_in,
            &mut s_cplx_out,
            ws,
        )?;
        smooth_plan.exec_in_place(FftDirection::Backward, FftNorm::Ortho, &mut s_cplx_out, ws)?;

        prime_plan.exec_split_into(
            FftDirection::Forward,
            FftNorm::Backward,
            &p_in_re,
            &p_in_im,
            &mut p_out_re,
            &mut p_out_im,
            ws,
        )?;
        prime_plan.exec_split_in_place(
            FftDirection::Backward,
            FftNorm::Backward,
            &mut p_out_re,
            &mut p_out_im,
            ws,
        )?;

        bailey_plan.exec_split_into(
            FftDirection::Forward,
            FftNorm::Backward,
            &b_in_re,
            &b_in_im,
            &mut b_out_re,
            &mut b_out_im,
            ws,
        )?;
        bailey_plan.exec_split_in_place(
            FftDirection::Backward,
            FftNorm::Backward,
            &mut b_out_re,
            &mut b_out_im,
            ws,
        )?;

        rfft_even.rfft_split_into(
            FftNorm::Backward,
            &r_even_in,
            &mut r_even_re,
            &mut r_even_im,
            ws,
        )?;
        rfft_even.irfft_split_into(
            FftNorm::Backward,
            &r_even_re,
            &r_even_im,
            &mut r_even_back,
            ws,
        )?;

        rfft_odd_s.rfft_into(FftNorm::Ortho, &r_odds_in, &mut r_odds_spec, ws)?;
        rfft_odd_s.irfft_into(FftNorm::Ortho, &r_odds_spec, &mut r_odds_back, ws)?;

        rfft_odd_p.rfft_into(FftNorm::Backward, &r_oddp_in, &mut r_oddp_spec, ws)?;
        rfft_odd_p.irfft_into(FftNorm::Backward, &r_oddp_spec, &mut r_oddp_back, ws)?;

        dct_buf.copy_from_slice(&r_even_in);
        dct_even.dct2_into(DctNorm::Ortho, &r_even_in, &mut dct_out, ws)?;
        dct_even.idct2_into(DctNorm::Ortho, &dct_out, &mut dct_buf, ws)?;
        dct_even.dct2_in_place(DctNorm::Ortho, &mut dct_buf, ws)?;
        dct_even.dct3_in_place(DctNorm::Ortho, &mut dct_buf, ws)?;

        dct_odd.dct2_into(DctNorm::Backward, &r_odds_in, &mut dct_odd_out, ws)?;
        dct_odd.dct3_into(DctNorm::Backward, &dct_odd_out, &mut r_odds_back, ws)?;

        batch_plan.exec_batch_split_into(
            FftDirection::Forward,
            FftNorm::Backward,
            bm_re.as_ref(),
            bm_im.as_ref(),
            bm_cm_re.as_mut(),
            bm_cm_im.as_mut(),
            Par::Seq,
            ws,
        )?;
        batch_plan.exec_batch_split_in_place(
            FftDirection::Backward,
            FftNorm::Backward,
            bm_cm_re.as_mut(),
            bm_cm_im.as_mut(),
            Par::Seq,
            ws,
        )?;
        batch_plan.exec_batch_split_into(
            FftDirection::Forward,
            FftNorm::Backward,
            bm_re.as_ref(),
            bm_im.as_ref(),
            bm_out_re.as_mut(),
            bm_out_im.as_mut(),
            Par::Seq,
            ws,
        )?;
        batch_plan.exec_batch_split_in_place(
            FftDirection::Backward,
            FftNorm::Backward,
            bm_out_re.as_mut(),
            bm_out_im.as_mut(),
            Par::Seq,
            ws,
        )?;
        batch_rplan.rfft_batch_split_into(
            FftNorm::Backward,
            bm_re.as_ref(),
            bm_r_re.as_mut(),
            bm_r_im.as_mut(),
            Par::Seq,
            ws,
        )?;
        batch_rplan.irfft_batch_split_into(
            FftNorm::Backward,
            bm_r_re.as_ref(),
            bm_r_im.as_ref(),
            bm_r_back.as_mut(),
            Par::Seq,
            ws,
        )?;
        batch_dplan.dct2_batch_into(
            DctNorm::Ortho,
            bm_re.as_ref(),
            bm_dct.as_mut(),
            Par::Seq,
            ws,
        )?;
        batch_dplan.dct2_batch_in_place(DctNorm::Ortho, bm_dct.as_mut(), Par::Seq, ws)?;
        batch_dplan.dct3_batch_into(
            DctNorm::Ortho,
            bm_dct.as_ref(),
            bm_r_back.as_mut(),
            Par::Seq,
            ws,
        )?;
        batch_dplan.idct2_batch_into(
            DctNorm::Ortho,
            bm_dct.as_ref(),
            bm_r_back.as_mut(),
            Par::Seq,
            ws,
        )?;

        Ok(s_out_re[0]
            + p_out_re[0]
            + b_out_re[0]
            + r_even_back[0]
            + r_odds_back[0]
            + r_oddp_back[0]
            + dct_buf[0]
            + bm_cm_re[(0, 0)]
            + bm_out_re[(0, 0)]
            + bm_r_back[(0, 0)])
    };

    // Warm up once.
    let warm_acc = run_all(&mut ws)?;
    let after_warm_cap = ws.capacity_bytes();

    // Hot loop MUST perform strictly 0 allocations, reallocations, or deallocations.
    let before = snapshot();
    let mut hot_acc = 0.0_f64;
    for _ in 0..ITERS {
        hot_acc += run_all(&mut ws)?;
    }
    let after = snapshot();
    let after_hot_cap = ws.capacity_bytes();

    Ok(SuiteReport {
        warm_acc,
        hot_acc,
        warmed_cap,
        after_warm_cap,
        after_hot_cap,
        before,
        after,
    })
}

fn main() {
    let report = run_zero_alloc_suite();
    assert!(
        report.is_ok(),
        "zero_alloc_fft suite returned unexpected error: {report:?}"
    );
    if let Ok(r) = report {
        assert!(r.warm_acc.is_finite());
        assert!(r.hot_acc.is_finite());
        assert_eq!(r.after_warm_cap, r.warmed_cap);
        assert_eq!(r.after_hot_cap, r.warmed_cap);
        assert_eq!(
            r.after.allocs - r.before.allocs,
            0,
            "warmed FFT/RFFT/DCT hot loop performed unexpected heap allocations"
        );
        assert_eq!(
            r.after.reallocs - r.before.reallocs,
            0,
            "warmed FFT/RFFT/DCT hot loop performed unexpected reallocations"
        );
        assert_eq!(
            r.after.deallocs - r.before.deallocs,
            0,
            "warmed FFT/RFFT/DCT hot loop performed unexpected deallocations"
        );
        assert_eq!(r.after.bytes - r.before.bytes, 0);
    }
}
