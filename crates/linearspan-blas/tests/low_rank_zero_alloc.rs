//! Standalone zero-allocation integration test for `LowRankPlusDiag` (fused small-`T` `matvec`,
//! blocked-tree certified `quad_form`, and exact fallback) and `RowMajor` tall `gram_xtx_into` /
//! `gram_xtwx_into`.
//!
//! Contains a single `#[test]` so `CountingAllocator` observes strictly this test without
//! concurrent test-harness threads.

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering};

use linearspan_blas::{LowRankPlusDiag, gram_xtwx_into, gram_xtx_into};
use linearspan_core::{Mat, Par, Workspace};

struct CountingAllocator;

static ALLOC_CALLS: AtomicUsize = AtomicUsize::new(0);
static REALLOC_CALLS: AtomicUsize = AtomicUsize::new(0);
static DEALLOC_CALLS: AtomicUsize = AtomicUsize::new(0);
static ALLOC_BYTES: AtomicUsize = AtomicUsize::new(0);

#[global_allocator]
static GLOBAL_ALLOC: CountingAllocator = CountingAllocator;

#[allow(
    unsafe_code,
    reason = "GlobalAlloc implementation required to verify zero heap allocations."
)]
// SAFETY: Delegates every allocator call directly to `std::alloc::System` while updating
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
        // SAFETY: Caller upholds `GlobalAlloc::realloc` invariants for `System`.
        unsafe { System.realloc(ptr, layout, new_size) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        DEALLOC_CALLS.fetch_add(1, Ordering::Relaxed);
        // SAFETY: Caller upholds `GlobalAlloc::dealloc` invariants for `System`.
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
fn low_rank_and_row_major_gram_perform_zero_heap_allocations() {
    const ITERS: usize = if cfg!(miri) { 2 } else { 8 };

    // 1. LowRankPlusDiag fused matvec (T <= 32) and fallback matvec (T > 32), plus quad_form,
    //    across RowMajor and ColMajor B and scalar/vector diagonals.
    let n = if cfg!(miri) { 35 } else { 257 };
    let v: Vec<f64> = (0..n)
        .map(|j| ((j * 7 + 3) % 19) as f64 * 0.1 - 0.9)
        .collect();
    let d_vec: Vec<f64> = (0..n).map(|j| 0.5 + (j % 5) as f64 * 0.2).collect();
    let mut out = vec![0.0_f64; n];

    let ranks: &[usize] = if cfg!(miri) {
        &[1, 16, 33]
    } else {
        &[1, 16, 32, 33, 65]
    };

    for &t_len in ranks {
        let b_cm = Mat::from_fn(t_len, n, |k, j| {
            ((k * 13 + j * 5 + 1) % 29) as f64 * 0.08 - 1.1
        });
        let b_rm = b_cm.to_row_major();

        for view in [b_cm.as_ref(), b_rm.as_ref()] {
            let op_s = LowRankPlusDiag::with_scalar_diag(0.5, view, 1.0).unwrap();
            let op_v = LowRankPlusDiag::with_diag(0.5, view, &d_vec).unwrap();
            let mut ws = Workspace::with_capacity_bytes(op_v.workspace_bytes()).unwrap();
            let cap = ws.capacity_bytes();

            let before = snapshot();
            for _ in 0..ITERS {
                op_s.matvec_into(&v, &mut out, &mut ws).unwrap();
                op_v.matvec_into(&v, &mut out, &mut ws).unwrap();
                let q1 = op_s.quad_form(&v).unwrap();
                let q2 = op_v.quad_form_with_workspace(&v, &mut ws).unwrap();
                assert!(q1.is_finite() && q2.is_finite());
            }
            assert_eq!(
                snapshot(),
                before,
                "LowRankPlusDiag allocated in hot loop for T={t_len}, N={n}"
            );
            assert_eq!(ws.capacity_bytes(), cap);
        }
    }

    // 2. RowMajor X tall gram_xtx_into and gram_xtwx_into reuse warmed Workspace with 0 allocs
    //    and strictly O(p^2) < (n * p / 2) scratch bytes.
    let (k_tall, p_tall) = if cfg!(miri) { (96, 5) } else { (2_051, 21) };
    let x_rm = Mat::from_fn_row_major(k_tall, p_tall, |t, j| {
        ((t * 11 + j * 17) % 41) as f64 * 0.05 - 1.0
    });
    let weights: Vec<f64> = (0..k_tall).map(|t| (t % 9) as f64 * 0.25 - 1.0).collect();
    let mut g_out = Mat::<f64>::zeros(p_tall, p_tall);
    let mut gram_ws = Workspace::new();

    gram_xtx_into(g_out.as_mut(), x_rm.as_ref(), Par::Seq, &mut gram_ws).unwrap();
    gram_xtwx_into(
        g_out.as_mut(),
        x_rm.as_ref(),
        &weights,
        Par::Seq,
        &mut gram_ws,
    )
    .unwrap();
    let cap_gram = gram_ws.capacity_bytes();
    let full_wx_bytes = k_tall * p_tall * core::mem::size_of::<f64>();
    assert!(
        cap_gram < full_wx_bytes / 2,
        "RowMajor tall gram workspace ({cap_gram} B) exceeded half of full X size ({full_wx_bytes} B)"
    );

    let before = snapshot();
    for _ in 0..ITERS {
        gram_xtx_into(g_out.as_mut(), x_rm.as_ref(), Par::Seq, &mut gram_ws).unwrap();
        gram_xtwx_into(
            g_out.as_mut(),
            x_rm.as_ref(),
            &weights,
            Par::Seq,
            &mut gram_ws,
        )
        .unwrap();
    }
    assert_eq!(
        snapshot(),
        before,
        "RowMajor tall Gram allocated in warmed hot loop"
    );
    assert_eq!(gram_ws.capacity_bytes(), cap_gram);
}
