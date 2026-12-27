//! Standalone zero-allocation verification for Cholesky small-order, blocked,
//! parallel-DAG, and TLS-workspace paths under a `CountingAllocator`.
//!
//! Kept to a single `#[test]` entry point so libtest runs no concurrent worker
//! threads while measuring global allocator counters.

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering};

use linearspan_blas as _;
use linearspan_core::{Col, Mat, Par, Workspace};
use linearspan_dense::Cholesky;

struct CountingAllocator;

static ALLOC_CALLS: AtomicUsize = AtomicUsize::new(0);
static REALLOC_CALLS: AtomicUsize = AtomicUsize::new(0);
static DEALLOC_CALLS: AtomicUsize = AtomicUsize::new(0);

#[global_allocator]
static GLOBAL_ALLOC: CountingAllocator = CountingAllocator;

#[allow(
    unsafe_code,
    reason = "GlobalAlloc implementation required to count heap allocations in zero-alloc tests."
)]
// SAFETY: Delegates directly to `std::alloc::System` while incrementing lock-free atomic counters.
unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        ALLOC_CALLS.fetch_add(1, Ordering::Relaxed);
        // SAFETY: Caller upholds `GlobalAlloc::alloc` layout invariants for `System`.
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        ALLOC_CALLS.fetch_add(1, Ordering::Relaxed);
        // SAFETY: Caller upholds `GlobalAlloc::alloc_zeroed` layout invariants for `System`.
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        REALLOC_CALLS.fetch_add(1, Ordering::Relaxed);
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
struct AllocCounts {
    allocs: usize,
    reallocs: usize,
    deallocs: usize,
}

fn counts() -> AllocCounts {
    AllocCounts {
        allocs: ALLOC_CALLS.load(Ordering::Relaxed),
        reallocs: REALLOC_CALLS.load(Ordering::Relaxed),
        deallocs: DEALLOC_CALLS.load(Ordering::Relaxed),
    }
}

fn make_spd(n: usize) -> Mat<f64> {
    Mat::from_fn(n, n, |i, j| {
        if i == j {
            4.0 + (i % 5) as f64 * 0.25
        } else {
            let (r, c) = if i > j { (i, j) } else { (j, i) };
            (((r * 13 + c * 29 + 7) % 53) as f64 - 26.0) / (128.0 * n as f64)
        }
    })
}

#[test]
fn cholesky_zero_alloc_small_blocked_and_tls_reuse() {
    // 1. Small-order (d <= 32): strictly 0 heap allocations even on the very first call
    // with an empty Workspace, and Workspace remains at 0 capacity.
    for &d in &[1_usize, 15, 16, 17, 19, 20, 21, 22, 23, 31, 32] {
        let src = make_spd(d);
        let rhs = Col::from_fn(d, |i| (i + 1) as f64 * 0.25);
        let chol = Cholesky::factor_with_par(src.as_ref(), Par::Seq).unwrap();
        let mut work = src.clone();
        let mut out = Col::zeros(d);
        let mut ws = Workspace::new();

        for rep in 0..4 {
            work.as_mut().copy_from(src.as_ref()).unwrap();
            let before = counts();
            Cholesky::factor_in_place(work.as_mut(), Par::Seq, &mut ws).unwrap();
            Cholesky::solve_with_factor_into(work.as_ref(), rhs.as_ref(), out.as_mut()).unwrap();
            chol.solve_into(rhs.as_ref(), out.as_mut()).unwrap();
            let after = counts();
            assert_eq!(after, before, "small d={d} rep={rep}");
            assert_eq!(ws.capacity_bytes(), 0, "small d={d} grew workspace");
        }
    }

    // 2. Blocked & DAG orders (n = 33, 64, 384, 500): strictly 0 allocations after 1 warmup call.
    for &n in &[33_usize, 64, 384, 500] {
        let src = make_spd(n);
        let rhs = Col::from_fn(n, |i| (i + 1) as f64 * 0.125);
        let chol = Cholesky::factor_with_par(src.as_ref(), Par::Seq).unwrap();
        let mut work = src.clone();
        let mut out = Col::zeros(n);
        let mut ws = Workspace::new();

        // Warm up workspace once.
        Cholesky::factor_in_place(work.as_mut(), Par::Seq, &mut ws).unwrap();

        for rep in 0..3 {
            work.as_mut().copy_from(src.as_ref()).unwrap();
            let before = counts();
            Cholesky::factor_in_place(work.as_mut(), Par::Seq, &mut ws).unwrap();
            Cholesky::solve_with_factor_into(work.as_ref(), rhs.as_ref(), out.as_mut()).unwrap();
            chol.solve_into(rhs.as_ref(), out.as_mut()).unwrap();
            let after = counts();
            assert_eq!(after, before, "blocked seq n={n} rep={rep}");
        }
    }

    // 3. Owned `Cholesky::factor_with_par` reuses the thread-local Workspace (0 workspace
    // allocations/deallocations after 1 warmup call: only the single `Mat<f64>` output alloc).
    let src_500 = make_spd(500);
    let _warmup = Cholesky::factor_with_par(src_500.as_ref(), Par::Seq).unwrap();
    for rep in 0..3 {
        let before = counts();
        let factor = Cholesky::factor_with_par(src_500.as_ref(), Par::Seq).unwrap();
        let after = counts();
        assert_eq!(
            after.allocs - before.allocs,
            1,
            "owned factor_with_par rep={rep} allocated workspace scratch instead of reusing TLS"
        );
        assert_eq!(after.reallocs, before.reallocs, "unexpected realloc");
        assert_eq!(
            after.deallocs, before.deallocs,
            "owned factor_with_par rep={rep} freed temporary workspace scratch"
        );
        drop(factor);
    }

    // 4. Parallel DAG `factor_in_place` at n = 500 under Par::Threads(4) after warmup:
    // verify the Workspace capacity does not grow and completes cleanly.
    let mut ws_par = Workspace::new();
    let mut work_par = src_500.clone();
    Cholesky::factor_in_place(work_par.as_mut(), Par::Threads(4), &mut ws_par).unwrap();
    let warmed_cap = ws_par.capacity_bytes();
    for _ in 0..3 {
        work_par.as_mut().copy_from(src_500.as_ref()).unwrap();
        Cholesky::factor_in_place(work_par.as_mut(), Par::Threads(4), &mut ws_par).unwrap();
        assert_eq!(ws_par.capacity_bytes(), warmed_cap);
    }
}
