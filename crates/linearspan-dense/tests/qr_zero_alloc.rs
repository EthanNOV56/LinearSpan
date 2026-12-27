//! Zero-allocation `CountingAllocator` integration test for `ColPivQr` (`factor_into`,
//! `q_cols_into`, `apply_q_left_into`, `apply_q_transpose_left_into`) and first-call
//! `SmallQr::solve_ls_workspace_bytes` / `SmallQr::solve_ls_into_with_frame` on both
//! ordinary and extreme-scale (`!ordinary`) inputs (#38 item 2 & #46 §5.3).
//!
//! Keeps a single `#[test]` entry point so `libtest` executes zero concurrent worker threads
//! while allocator counters are sampled.

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering};

use linearspan_blas::gemv;
use linearspan_core::{Col, Mat, Par, Workspace};
use linearspan_dense::{ColPivQr, ColPivQrBuffer, SmallQr};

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
fn qr_colpiv_and_small_qr_first_call_zero_alloc() {
    // 1. `ColPivQr::factor_into` + `q_cols_into` + `apply_q_left_into` + `apply_q_transpose_left_into`
    // across single-panel (`p = 48 == QR_NB`) and multi-panel (`p = 49 > QR_NB`) shapes.
    for &(m, p) in &[(4000_usize, 48_usize), (3999, 49)] {
        let a = Mat::from_fn(m, p, |i, j| {
            let v = (((i * 61 + j * 17 + 9) % 211) as f64 - 105.0) / 512.0;
            if i == j { v + 10.0 } else { v }
        });
        let rhs = Mat::from_fn(m, 4, |i, c| ((i + c * 7) % 31) as f64 / 16.0);
        let mut q_out = Mat::<f64>::zeros(m, p);
        let mut apply_out = Mat::<f64>::zeros(m, 4);

        let mut buf = ColPivQrBuffer::new();
        let mut ws = Workspace::new();
        // Warm up factor + orthogonal workspace.
        let qr = ColPivQr::factor_into(a.as_ref(), None, Par::Seq, &mut buf, &mut ws).unwrap();
        let q_bytes = qr.q_cols_workspace_bytes(p.max(4)).unwrap();
        ws.preallocate(q_bytes).unwrap();
        qr.q_cols_into(0..p, q_out.as_mut(), &mut ws).unwrap();
        qr.apply_q_left_into(rhs.as_ref(), apply_out.as_mut(), &mut ws)
            .unwrap();
        qr.apply_q_transpose_left_into(rhs.as_ref(), apply_out.as_mut(), &mut ws)
            .unwrap();

        let before = snapshot();
        for _ in 0..3 {
            let qr = ColPivQr::factor_into(a.as_ref(), None, Par::Seq, &mut buf, &mut ws).unwrap();
            qr.q_cols_into(0..p, q_out.as_mut(), &mut ws).unwrap();
            qr.apply_q_left_into(rhs.as_ref(), apply_out.as_mut(), &mut ws)
                .unwrap();
            qr.apply_q_transpose_left_into(rhs.as_ref(), apply_out.as_mut(), &mut ws)
                .unwrap();
        }
        assert_eq!(snapshot(), before, "ColPivQr zero-alloc failed for {m}x{p}");
    }

    // 2. First-call `CountingAllocator == 0` for `SmallQr::solve_ls_into` and
    // `SmallQr::solve_ls_into_with_frame` when pre-sized with `solve_ls_workspace_bytes`,
    // plus warmed `SmallQr::solve_ls_mat_into`, verified on BOTH ordinary Gaussian-like
    // AND extreme-scale (`1e-305` / `1e200` `!ordinary`) inputs.
    for &(m, p, nrhs) in &[(32_usize, 6_usize, 3_usize), (64, 12, 4), (100, 16, 2)] {
        // 2a. Ordinary design
        let a_ord = Mat::from_fn(m, p, |i, j| {
            let v = (((i * 29 + j * 13 + 7) % 137) as f64 - 68.0) / 128.0;
            if i == j { v + 4.0 } else { v }
        });
        let beta = Col::from_fn(p, |j| (j as f64 + 1.0) * 0.25);
        let b_ord_col = gemv(a_ord.as_ref(), beta.as_slice()).unwrap();
        let b_ord_mat = Mat::from_fn(m, nrhs, |i, c| b_ord_col[i] * (c as f64 + 1.0));
        let mut x_col = Col::<f64>::zeros(p);
        let mut x_mat = Mat::<f64>::zeros(p, nrhs);

        let ls_bytes = SmallQr::solve_ls_workspace_bytes(m, p).unwrap();
        let mut ws_col = Workspace::with_capacity_bytes(ls_bytes).unwrap();
        let mut ws_mat = Workspace::new();
        SmallQr::solve_ls_mat_into(
            a_ord.as_ref(),
            b_ord_mat.as_ref(),
            SmallQr::DEFAULT_RANK_TOL,
            x_mat.as_mut(),
            &mut ws_mat,
        )
        .unwrap();

        let before = snapshot();
        SmallQr::solve_ls_into(
            a_ord.as_ref(),
            b_ord_col.as_ref(),
            SmallQr::DEFAULT_RANK_TOL,
            x_col.as_mut(),
            &mut ws_col,
        )
        .unwrap();
        {
            let frame = ws_col.try_scope(ls_bytes).unwrap();
            SmallQr::solve_ls_into_with_frame(
                a_ord.as_ref(),
                b_ord_col.as_ref(),
                SmallQr::DEFAULT_RANK_TOL,
                x_col.as_mut(),
                frame,
            )
            .unwrap();
        }
        SmallQr::solve_ls_mat_into(
            a_ord.as_ref(),
            b_ord_mat.as_ref(),
            SmallQr::DEFAULT_RANK_TOL,
            x_mat.as_mut(),
            &mut ws_mat,
        )
        .unwrap();
        assert_eq!(
            snapshot(),
            before,
            "SmallQr ordinary first-call zero-alloc failed for {m}x{p}x{nrhs}"
        );
        for j in 0..p {
            assert!((x_col[j] - beta[j]).abs() <= 1e-11);
        }

        // 2b. Extreme-scale `!ordinary` design (`1e-305` subnormal/near-subnormal mixed with `1e200`
        // in the same column, forcing the wide-projection path on call #1!).
        let a_ext = Mat::from_fn(m, p, |i, j| {
            if i == j {
                1e200
            } else if i == m - 1 && j == 0 {
                1e-305
            } else if i == j + 1 {
                0.5e200
            } else {
                0.0
            }
        });
        let b_ext_col = Col::from_fn(m, |i| if i < p { 1e200 } else { 0.0 });
        let b_ext_mat = Mat::from_fn(
            m,
            nrhs,
            |i, c| {
                if i < p { ((c + 1) as f64) * 1e200 } else { 0.0 }
            },
        );
        let mut ws_ext_col = Workspace::with_capacity_bytes(ls_bytes).unwrap();
        let mut ws_ext_mat = Workspace::new();
        SmallQr::solve_ls_mat_into(
            a_ext.as_ref(),
            b_ext_mat.as_ref(),
            SmallQr::DEFAULT_RANK_TOL,
            x_mat.as_mut(),
            &mut ws_ext_mat,
        )
        .unwrap();

        let before_ext = snapshot();
        SmallQr::solve_ls_into(
            a_ext.as_ref(),
            b_ext_col.as_ref(),
            SmallQr::DEFAULT_RANK_TOL,
            x_col.as_mut(),
            &mut ws_ext_col,
        )
        .unwrap();
        {
            let frame = ws_ext_col.try_scope(ls_bytes).unwrap();
            SmallQr::solve_ls_into_with_frame(
                a_ext.as_ref(),
                b_ext_col.as_ref(),
                SmallQr::DEFAULT_RANK_TOL,
                x_col.as_mut(),
                frame,
            )
            .unwrap();
        }
        SmallQr::solve_ls_mat_into(
            a_ext.as_ref(),
            b_ext_mat.as_ref(),
            SmallQr::DEFAULT_RANK_TOL,
            x_mat.as_mut(),
            &mut ws_ext_mat,
        )
        .unwrap();
        assert_eq!(
            snapshot(),
            before_ext,
            "SmallQr extreme-scale (!ordinary) first-call zero-alloc failed for {m}x{p}x{nrhs}"
        );
        assert!(x_col.as_slice().iter().all(|v| v.is_finite()));
        assert!(
            x_mat
                .as_ref()
                .as_storage_slice()
                .iter()
                .all(|v| v.is_finite())
        );
    }
}
