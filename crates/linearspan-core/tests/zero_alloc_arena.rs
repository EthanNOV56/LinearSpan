//! Integration test proving strictly `0` heap allocations inside repeated `Workspace` and
//! `AlignedVec` hot loops after initial warm-up, measured via a custom `#[global_allocator]`.
//!
//! Run as a standalone test executable. The allocator counts all threads, so a
//! concurrent test harness could add channel allocations to a kernel measurement.

#![allow(
    unused_crate_dependencies,
    reason = "Optional library features (`rayon`, `serde`) are exercised in unit tests rather than this arena allocation test."
)]

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering};

use linearspan_core::arena::{MAX_TLS_WORKSPACE_BYTES, WorkspaceFrame, with_tls_workspace};
use linearspan_core::{
    AlignedVec, Error, ExactAccumulator, MatRef, Workspace, quick_two_sum, two_prod, two_prod_fma,
    two_sqr, validate_finite_mat, validate_finite_slice, validate_finite_slice_f32,
};

struct CountingAllocator;

static ALLOC_CALLS: AtomicUsize = AtomicUsize::new(0);
static REALLOC_CALLS: AtomicUsize = AtomicUsize::new(0);
static DEALLOC_CALLS: AtomicUsize = AtomicUsize::new(0);
static ALLOC_BYTES: AtomicUsize = AtomicUsize::new(0);
static FAIL_REALLOC_ADDR: AtomicUsize = AtomicUsize::new(0);

#[global_allocator]
static GLOBAL_ALLOC: CountingAllocator = CountingAllocator;

#[allow(
    unsafe_code,
    reason = "GlobalAlloc implementation required to count heap allocations in zero-alloc tests."
)]
// SAFETY: Delegates to System except when simulating a failed realloc, which returns
// null and leaves the old allocation untouched. Atomic bookkeeping never allocates.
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
        if ptr.addr() == FAIL_REALLOC_ADDR.load(Ordering::Relaxed) {
            return std::ptr::null_mut();
        }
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

fn simulated_nested_kernel(
    panel: &mut [f64],
    pivots: &mut [usize],
    mut frame: WorkspaceFrame<'_>,
) -> linearspan_core::Result<f64> {
    let n = pivots.len();
    let (work_f32, rest) = frame.reborrow().try_alloc::<f32>(n * 4)?;
    let (marks_u32, _) = rest.try_alloc_zeroed::<u32>(n)?;
    if ((work_f32.as_ptr() as usize) & 63 != 0) || ((marks_u32.as_ptr() as usize) & 63 != 0) {
        return Err(Error::InvalidInput {
            detail: String::from("nested scratch slice not 64B aligned"),
        });
    }

    for i in 0..n {
        marks_u32[i] = (i as u32) ^ 0x5a;
        work_f32[i] = (pivots[i] as f32) + (marks_u32[i] as f32) * 0.25;
        panel[i] += f64::from(work_f32[i]);
    }
    Ok(panel[0] + panel[n - 1])
}

fn simulated_outer_solver_step(
    n: usize,
    iter: usize,
    ws: &mut Workspace,
) -> linearspan_core::Result<f64> {
    ws.reset();
    let total_budget = Workspace::bytes_for::<f64>(n * 8)?
        + Workspace::bytes_for::<usize>(n)?
        + Workspace::bytes_for::<f32>(n * 4)?
        + Workspace::bytes_for::<u32>(n)?;

    let frame = ws.try_scope(total_budget)?;
    let (panel, frame) = frame.try_alloc_zeroed::<f64>(n * 8)?;
    let (pivots, mut frame) = frame.try_alloc::<usize>(n)?;
    if ((panel.as_ptr() as usize) & 63 != 0) || ((pivots.as_ptr() as usize) & 63 != 0) {
        return Err(Error::InvalidInput {
            detail: String::from("outer scratch slice not 64B aligned"),
        });
    }

    for (k, slot) in pivots.iter_mut().enumerate() {
        *slot = (k + iter) & 31;
    }

    // Exercise repeated nested `reborrow()` scopes inside the hot loop.
    let mut checksum = 0.0_f64;
    for _ in 0..4 {
        checksum += simulated_nested_kernel(panel, pivots, frame.reborrow())?;
    }
    Ok(checksum)
}

fn simulated_mixed_integer_step(
    n: usize,
    iter: usize,
    ws: &mut Workspace,
) -> linearspan_core::Result<u64> {
    ws.reset();
    let total_budget = Workspace::bytes_for::<u8>(n + 1)?
        + Workspace::bytes_for::<u16>(n + 1)?
        + Workspace::bytes_for::<i32>(n + 1)?
        + Workspace::bytes_for::<u64>(n + 1)?
        + Workspace::bytes_for::<f64>(n)?;

    let frame = ws.try_scope(total_budget)?;
    let (flags, frame) = frame.try_alloc_zeroed::<u8>(n + 1)?;
    let (bins, frame) = frame.try_alloc::<u16>(n + 1)?;
    let (signed, frame) = frame.try_alloc_zeroed::<i32>(n + 1)?;
    let (keys, mut frame) = frame.try_alloc::<u64>(n + 1)?;

    if (flags.as_ptr().addr() & 63 != 0)
        || (bins.as_ptr().addr() & 63 != 0)
        || (signed.as_ptr().addr() & 63 != 0)
        || (keys.as_ptr().addr() & 63 != 0)
    {
        return Err(Error::InvalidInput {
            detail: String::from("integer scratch slice not 64B aligned"),
        });
    }

    let mut acc = 0_u64;
    for i in 0..=n {
        flags[i] = ((i + iter) & 0xFF) as u8;
        bins[i] = ((i.wrapping_mul(13) + iter) & 0xFFFF) as u16;
        signed[i] = (i as i32) - ((iter & 31) as i32);
        keys[i] = ((bins[i] as u64) << 32) ^ ((signed[i] as u32) as u64) ^ (flags[i] as u64);
    }

    for _ in 0..2 {
        let (vals, _) = frame.reborrow().try_alloc_zeroed::<f64>(n)?;
        if vals.as_ptr().addr() & 63 != 0 {
            return Err(Error::InvalidInput {
                detail: String::from("nested f64 slice not 64B aligned"),
            });
        }
        for i in 0..n {
            vals[i] = f64::from(signed[i]) + f64::from(flags[i]);
            acc = acc.wrapping_add(keys[i] ^ vals[i].to_bits());
        }
    }
    Ok(acc.wrapping_add(keys[n]))
}

#[cfg(test)]
fn main() {
    const HOT_ITERS: usize = if cfg!(miri) { 16 } else { 1_000 };
    const PRE_ITERS: usize = if cfg!(miri) { 8 } else { 250 };

    // 1. Cold `Workspace::new()` performs zero heap allocations on construction.
    let before_new = snapshot();
    let mut ws = Workspace::new();
    let after_new = snapshot();
    assert_eq!(after_new.allocs, before_new.allocs);
    assert_eq!(after_new.reallocs, before_new.reallocs);
    assert_eq!(ws.capacity_bytes(), 0);

    // 2. First warm-up iteration grows the 64B-aligned backing buffer to high-water mark.
    let n = 64;
    let warmup_val = simulated_outer_solver_step(n, 0, &mut ws).unwrap();
    assert!(warmup_val.is_finite());
    let after_warmup = snapshot();
    assert!(
        after_warmup.allocs > after_new.allocs,
        "warm-up must allocate the Workspace backing arena"
    );
    assert_eq!(after_warmup.reallocs, after_new.reallocs);
    let warmed_cap = ws.capacity_bytes();
    assert!(warmed_cap >= 4096);

    // 3. Hot loop (including smaller sizes, exact high-water sizes, `reset()`, multi-slice
    //    `f64`/`f32`/`usize`/`u32` checkouts, and nested `reborrow()` frames) must perform
    //    STRICTLY ZERO heap allocations, reallocations, or deallocations.
    let hot_start = snapshot();
    let mut total = 0.0_f64;
    for iter in 1..=HOT_ITERS {
        let step_n = if iter % 3 == 0 { n / 2 } else { n };
        total += simulated_outer_solver_step(step_n, iter, &mut ws).unwrap();
        let (quick_buf, _) = ws.try_alloc::<f64>(16).unwrap();
        quick_buf[0] = total * 1e-6;
        total += quick_buf[0];
    }
    let hot_end = snapshot();
    assert!(total.is_finite());
    assert_eq!(ws.capacity_bytes(), warmed_cap);
    assert_eq!(
        hot_end.allocs - hot_start.allocs,
        0,
        "warmed Workspace hot loop performed unexpected heap allocations"
    );
    assert_eq!(
        hot_end.reallocs - hot_start.reallocs,
        0,
        "warmed Workspace hot loop performed unexpected reallocations"
    );
    assert_eq!(
        hot_end.deallocs - hot_start.deallocs,
        0,
        "warmed Workspace hot loop performed unexpected deallocations"
    );
    assert_eq!(hot_end.bytes - hot_start.bytes, 0);

    // 4. Pre-allocated `Workspace::with_capacity_bytes` performs zero allocations from iteration 0,
    //    and `AlignedVec` reuse (`clear` + `try_push` + `zero_fill`) performs zero allocations.
    let mut pre_ws = Workspace::with_capacity_bytes(warmed_cap).unwrap();
    let mut avec = AlignedVec::<f64, 64>::try_with_capacity(128).unwrap();
    let pre_start = snapshot();
    for iter in 0..PRE_ITERS {
        total += simulated_outer_solver_step(n, iter, &mut pre_ws).unwrap();
        avec.clear();
        for k in 0..128 {
            avec.try_push((k + iter) as f64).unwrap();
        }
        avec.zero_fill();
    }
    let pre_end = snapshot();
    assert!(total.is_finite());
    assert_eq!(pre_end.allocs - pre_start.allocs, 0);
    assert_eq!(pre_end.reallocs - pre_start.reallocs, 0);
    assert_eq!(pre_end.deallocs - pre_start.deallocs, 0);
    assert_eq!(pre_end.bytes - pre_start.bytes, 0);

    // 5. Refill unused lookup entries without allocating or overwriting index zero.
    let mut table = AlignedVec::<u32, 64>::try_with_capacity(8).unwrap();
    let ptr = table.as_ptr();
    let before_resize = snapshot();
    table.try_resize(8, u32::MAX).unwrap();
    assert_eq!(table.as_slice(), &[u32::MAX; 8]);
    table[0] = 0;
    for _ in 0..PRE_ITERS {
        table[7] = 1;
        table.try_resize(1, 0).unwrap();
        table.try_resize(8, u32::MAX).unwrap();
        assert_eq!(table[0], 0);
        assert_eq!(&table[1..], &[u32::MAX; 7]);
    }
    assert_eq!(snapshot(), before_resize);

    // 6. Reject a real growth request without invalidating the existing buffer.
    FAIL_REALLOC_ADDR.store(ptr.addr(), Ordering::Relaxed);
    let result = table.try_resize(9, 42);
    FAIL_REALLOC_ADDR.store(0, Ordering::Relaxed);
    assert!(matches!(
        result,
        Err(Error::AllocationFailed { align: 64, .. })
    ));
    assert_eq!(table.as_ptr(), ptr);
    assert_eq!(table.capacity(), 8);
    assert_eq!(table[0], 0);
    assert_eq!(&table[1..], &[u32::MAX; 7]);

    // 7. `try_resize_with` within pre-allocated capacity performs zero allocations, and
    //    `try_shrink_to_fit` handles failed realloc, non-empty shrink, tight no-op, and
    //    shrink-to-zero deallocation cleanly with 128B alignment preserved throughout.
    let mut seq = AlignedVec::<u64, 128>::try_with_capacity(16).unwrap();
    assert_eq!(seq.as_ptr().addr() % 128, 0);
    let before_resize_with = snapshot();
    for iter in 0..PRE_ITERS {
        let mut next = iter as u64;
        seq.try_resize_with(1, || 0).unwrap();
        seq[0] = next;
        seq.try_resize_with(16, || {
            next += 3;
            next
        })
        .unwrap();
        assert_eq!(seq[0], iter as u64);
        assert_eq!(seq[15], iter as u64 + 45);
        seq.try_shrink_to_fit().unwrap();
    }
    assert_eq!(snapshot(), before_resize_with);

    seq.truncate(5);
    let pre_shrink_ptr = seq.as_ptr();
    FAIL_REALLOC_ADDR.store(pre_shrink_ptr.addr(), Ordering::Relaxed);
    let failed_shrink = seq.try_shrink_to_fit();
    FAIL_REALLOC_ADDR.store(0, Ordering::Relaxed);
    assert!(matches!(
        failed_shrink,
        Err(Error::AllocationFailed { align: 128, .. })
    ));
    assert_eq!(seq.as_ptr(), pre_shrink_ptr);
    assert_eq!(seq.capacity(), 16);
    assert_eq!(seq.len(), 5);

    let before_mid_shrink = snapshot();
    seq.try_shrink_to_fit().unwrap();
    let after_mid_shrink = snapshot();
    assert_eq!(after_mid_shrink.allocs, before_mid_shrink.allocs);
    assert_eq!(after_mid_shrink.reallocs, before_mid_shrink.reallocs + 1);
    assert_eq!(after_mid_shrink.deallocs, before_mid_shrink.deallocs);
    assert_eq!(seq.capacity(), 5);
    assert_eq!(seq.len(), 5);
    assert_eq!(seq.as_ptr().addr() % 128, 0);
    let last_base = (PRE_ITERS - 1) as u64;
    assert_eq!(
        seq.as_slice(),
        &[
            last_base,
            last_base + 3,
            last_base + 6,
            last_base + 9,
            last_base + 12
        ]
    );

    let before_tight_noop = snapshot();
    seq.try_shrink_to_fit().unwrap();
    assert_eq!(snapshot(), before_tight_noop);

    seq.clear();
    let before_zero_shrink = snapshot();
    seq.try_shrink_to_fit().unwrap();
    let after_zero_shrink = snapshot();
    assert_eq!(after_zero_shrink.allocs, before_zero_shrink.allocs);
    assert_eq!(after_zero_shrink.reallocs, before_zero_shrink.reallocs);
    assert_eq!(after_zero_shrink.deallocs, before_zero_shrink.deallocs + 1);
    assert_eq!(seq.capacity(), 0);
    assert_eq!(seq.len(), 0);
    assert_eq!(seq.as_ptr().addr() % 128, 0);

    // 8. Mixed-type `Workspace` hot loop covering `u8`, `u16`, `i32`, `u64`, and `f64`
    //    with odd/boundary lengths (`64 + 1`), nested `reborrow()`, and `reset()` performs
    //    strictly zero heap allocations after warm-up.
    let mut mixed_ws = Workspace::new();
    let warm_mixed = simulated_mixed_integer_step(64, 0, &mut mixed_ws).unwrap();
    assert_ne!(warm_mixed, 0);
    let mixed_cap = mixed_ws.capacity_bytes();
    assert!(mixed_cap > 0);
    assert_eq!(mixed_cap % 64, 0);

    let mixed_start = snapshot();
    let mut mixed_acc = warm_mixed;
    for iter in 1..=HOT_ITERS {
        let step_n = match iter % 4 {
            0 => 64,
            1 => 63,
            2 => 32,
            _ => 17,
        };
        mixed_acc ^= simulated_mixed_integer_step(step_n, iter, &mut mixed_ws).unwrap();
        let (tail_u8, rest) = mixed_ws.try_alloc_zeroed::<u8>(65).unwrap();
        let (tail_u16, rest) = rest.try_alloc::<u16>(33).unwrap();
        let (tail_i32, rest) = rest.try_alloc_zeroed::<i32>(17).unwrap();
        let (tail_u64, _) = rest.try_alloc::<u64>(9).unwrap();
        assert_eq!(tail_u8.as_ptr().addr() & 63, 0);
        assert_eq!(tail_u16.as_ptr().addr() & 63, 0);
        assert_eq!(tail_i32.as_ptr().addr() & 63, 0);
        assert_eq!(tail_u64.as_ptr().addr() & 63, 0);
        tail_u8[64] = (iter & 0xFF) as u8;
        tail_u16[32] = (iter & 0xFFFF) as u16;
        tail_i32[16] = -(iter as i32);
        tail_u64[8] = u64::from(tail_u8[64]) ^ u64::from(tail_u16[32]) ^ (tail_i32[16] as u64);
        mixed_acc = mixed_acc.wrapping_add(tail_u64[8]);
    }
    let mixed_end = snapshot();
    assert_ne!(mixed_acc, 0);
    assert_eq!(mixed_ws.capacity_bytes(), mixed_cap);
    assert_eq!(
        mixed_end.allocs - mixed_start.allocs,
        0,
        "mixed-integer Workspace hot loop performed unexpected heap allocations"
    );
    assert_eq!(
        mixed_end.reallocs - mixed_start.reallocs,
        0,
        "mixed-integer Workspace hot loop performed unexpected reallocations"
    );
    assert_eq!(
        mixed_end.deallocs - mixed_start.deallocs,
        0,
        "mixed-integer Workspace hot loop performed unexpected deallocations"
    );
    assert_eq!(mixed_end.bytes - mixed_start.bytes, 0);

    // 9. Shared thread-local `with_tls_workspace` pool performs strictly zero heap allocations,
    //    reallocations, or deallocations across repeated hot checkouts once warmed, falls back
    //    cleanly on re-entrant nested borrows, and releases memory back to the allocator when a
    //    call exceeds `MAX_TLS_WORKSPACE_BYTES`.
    let tls_warm_cap = with_tls_workspace(|tls_ws| {
        let _ = simulated_outer_solver_step(n, 0, tls_ws).unwrap();
        tls_ws.capacity_bytes()
    });
    assert!((4096..=MAX_TLS_WORKSPACE_BYTES).contains(&tls_warm_cap));

    let tls_start = snapshot();
    let mut tls_acc = 0.0_f64;
    for iter in 1..=HOT_ITERS {
        let step_n = if iter % 2 == 0 { n } else { n / 2 };
        tls_acc +=
            with_tls_workspace(|tls_ws| simulated_outer_solver_step(step_n, iter, tls_ws).unwrap());
    }
    let tls_end = snapshot();
    assert!(tls_acc.is_finite());
    assert_eq!(
        tls_end.allocs - tls_start.allocs,
        0,
        "warmed with_tls_workspace hot loop performed unexpected heap allocations"
    );
    assert_eq!(
        tls_end.reallocs - tls_start.reallocs,
        0,
        "warmed with_tls_workspace hot loop performed unexpected reallocations"
    );
    assert_eq!(
        tls_end.deallocs - tls_start.deallocs,
        0,
        "warmed with_tls_workspace hot loop performed unexpected deallocations"
    );
    assert_eq!(tls_end.bytes - tls_start.bytes, 0);

    // Re-entrant nested borrow leaves the outer warmed TLS arena intact at `tls_warm_cap`.
    with_tls_workspace(|outer_ws| {
        assert_eq!(outer_ws.capacity_bytes(), tls_warm_cap);
        let (outer_buf, _) = outer_ws.try_alloc_zeroed::<u64>(8).unwrap();
        outer_buf[0] = 0xCAFE_BABE;
        let nested_val = with_tls_workspace(|inner_ws| {
            assert_eq!(inner_ws.capacity_bytes(), 0);
            let (inner_buf, _) = inner_ws.try_alloc_zeroed::<u64>(8).unwrap();
            inner_buf[0] = 0x1234_5678;
            inner_buf[0]
        });
        assert_eq!(nested_val, 0x1234_5678);
        assert_eq!(outer_buf[0], 0xCAFE_BABE);
    });

    // Oversize TLS checkout (> MAX_TLS_WORKSPACE_BYTES) immediately deallocates on scope exit.
    let before_oversize = snapshot();
    with_tls_workspace(|tls_ws| {
        tls_ws.preallocate(MAX_TLS_WORKSPACE_BYTES + 64).unwrap();
        assert!(tls_ws.capacity_bytes() > MAX_TLS_WORKSPACE_BYTES);
    });
    let after_oversize = snapshot();
    assert!(
        after_oversize.deallocs > before_oversize.deallocs,
        "oversize TLS Workspace must deallocate immediately on Drop"
    );
    with_tls_workspace(|tls_ws| {
        assert_eq!(tls_ws.capacity_bytes(), 0);
    });

    // 10. ExactAccumulator weighted/slice/division paths and scalar EFT primitives perform
    //     strictly zero heap allocations.
    let small_vals = [1.0_f64, 1e-16, -1.0, 2.5];
    let large_vals = [1.25_f64; 64];
    let mut exact = ExactAccumulator::new();
    let before_exact = snapshot();
    let mut eft_checksum = 0.0_f64;
    for iter in 0..PRE_ITERS {
        exact.reset();
        exact.add_slice(&small_vals).unwrap();
        exact.add_slice(&large_vals).unwrap();
        exact.add_slice_sticky(&large_vals);
        exact.try_add_weighted_u64(3.5, (iter as u64) + 1).unwrap();
        exact.add_weighted_u64(-1.25, 7);
        let q_narrow = exact.try_finalize_div_u128(19).unwrap();
        let q_wide = exact
            .try_finalize_div_u128((1_u128 << 100) + (iter as u128) + 1)
            .unwrap();
        let (p_hi, p_lo) = two_prod(q_narrow + 1e300, 1e-300);
        let (f_hi, f_lo) = two_prod_fma(p_hi, 1.5);
        let (s_hi, s_lo) = two_sqr(1.0 + (iter as f64) * 1e-6);
        let (q_hi, q_lo) = quick_two_sum(s_hi, s_lo);
        eft_checksum += q_wide + p_lo + f_hi + f_lo + q_hi + q_lo;
    }
    let after_exact = snapshot();
    assert!(eft_checksum.is_finite());
    assert_eq!(
        after_exact, before_exact,
        "ExactAccumulator / scalar EFT hot loop performed unexpected heap allocations"
    );

    // 11. Runtime-dispatched SIMD finiteness validation (`validate_finite_slice`,
    //     `validate_finite_slice_f32`, and `validate_finite_mat` across col-major and row-major
    //     views) performs strictly zero heap allocations across short, medium (`256`), and
    //     multi-block (`4096`) clean inputs.
    let val_f64_32 = [1.25_f64; 32];
    let val_f64_256 = [1.25_f64; 256];
    let val_f64_4096 = vec![1.25_f64; 4096];
    let val_f32_32 = [-0.75_f32; 32];
    let val_f32_256 = [-0.75_f32; 256];
    let val_f32_4096 = vec![-0.75_f32; 4096];
    let mat_col_256 = MatRef::from_col_major_slice(&val_f64_256, 64, 4).unwrap();
    let mat_row_256 = MatRef::from_row_major_slice(&val_f64_256, 64, 4).unwrap();
    let mat_col_4096 = MatRef::from_col_major_slice(&val_f64_4096, 64, 64).unwrap();
    let mat_row_4096 = MatRef::from_row_major_slice(&val_f64_4096, 64, 64).unwrap();

    // Warm up one-time runtime feature detection cache before measuring.
    validate_finite_slice(&val_f64_256).unwrap();
    validate_finite_slice_f32(&val_f32_256).unwrap();

    let before_validate = snapshot();
    for _ in 0..PRE_ITERS {
        validate_finite_slice(&val_f64_32).unwrap();
        validate_finite_slice(&val_f64_256).unwrap();
        validate_finite_slice(&val_f64_4096).unwrap();
        validate_finite_slice_f32(&val_f32_32).unwrap();
        validate_finite_slice_f32(&val_f32_256).unwrap();
        validate_finite_slice_f32(&val_f32_4096).unwrap();
        validate_finite_mat(mat_col_256).unwrap();
        validate_finite_mat(mat_row_256).unwrap();
        validate_finite_mat(mat_col_4096).unwrap();
        validate_finite_mat(mat_row_4096).unwrap();
    }
    let after_validate = snapshot();
    assert_eq!(
        after_validate, before_validate,
        "clean finite slice/matrix validation performed unexpected heap allocations"
    );
}
