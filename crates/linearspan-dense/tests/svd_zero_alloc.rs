//! Zero-allocation `CountingAllocator` integration test for `ThinSvd::factor_thin_into` and
//! `ThinSvd::singular_values_only_into_with_par` across tall-skinny and wide QR pre-reduced
//! shapes (#38 item 4).
//!
//! Keeps a single `#[test]` entry point so `libtest` executes zero concurrent worker threads
//! while allocator counters are sampled.

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering};

use linearspan_blas::gemm;
use linearspan_core::{Mat, Par, Workspace};
use linearspan_dense::{ThinSvd, ThinSvdBuffer};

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

#[test]
fn thin_svd_factor_and_values_only_zero_alloc() {
    for &(m, n) in &[
        (1499_usize, 63_usize),
        (1500, 64),
        (1501, 65),
        (64, 1500),
        (600, 128),
    ] {
        let a = Mat::from_fn(m, n, |i, j| {
            let v = (((i * 71 + j * 23 + 5) % 307) as f64 - 153.0) / 512.0;
            if i == j { v + 3.0 } else { v }
        });
        let zero = Mat::<f64>::zeros(m, n);

        // 1. `ThinSvd::factor_thin_into` warmed by a zero matrix -> 0 allocs on dense calls.
        let mut buf = ThinSvdBuffer::new();
        let mut ws = Workspace::new();
        ThinSvd::factor_thin_into(zero.as_ref(), Par::Seq, &mut buf, &mut ws).unwrap();
        let before = snapshot();
        for _ in 0..2 {
            let svd = ThinSvd::factor_thin_into(a.as_ref(), Par::Seq, &mut buf, &mut ws).unwrap();
            assert_eq!(svd.singular_values().len(), m.min(n));
        }
        assert_eq!(
            snapshot(),
            before,
            "ThinSvd::factor_thin_into zero-alloc failed for {m}x{n}"
        );

        // Quick orthogonality sanity check (also keeps `linearspan_blas` linked cleanly).
        let svd = ThinSvd::factor_thin_into(a.as_ref(), Par::Seq, &mut buf, &mut ws).unwrap();
        let vtv = gemm(svd.v().transpose(), svd.v(), Par::Seq).unwrap();
        assert!((vtv[(0, 0)] - 1.0).abs() <= 1e-12);

        // 2. `ThinSvd::singular_values_only_into_with_par` first-call zero-alloc via
        // `singular_values_only_workspace_bytes`.
        let k = m.min(n);
        let mut s_out = vec![0.0_f64; k];
        let need = ThinSvd::singular_values_only_workspace_bytes(m, n, Par::Seq).unwrap();
        let mut ws_vo = Workspace::with_capacity_bytes(need).unwrap();
        let before_vo = snapshot();
        ThinSvd::singular_values_only_into_with_par(a.as_ref(), &mut s_out, Par::Seq, &mut ws_vo)
            .unwrap();
        assert_eq!(
            snapshot(),
            before_vo,
            "ThinSvd::singular_values_only_into_with_par first-call zero-alloc failed for {m}x{n}"
        );
        for (sv_vo, sv_full) in s_out.iter().zip(svd.singular_values().iter()) {
            assert!((sv_vo - sv_full).abs() <= 1e-12 * sv_full.max(1.0));
        }
    }
}
