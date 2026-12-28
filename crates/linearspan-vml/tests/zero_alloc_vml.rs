//! Integration test proving strictly `0` heap allocations across all 28 public
//! `linearspan-vml` functions after initial warm-up, measured via a custom `#[global_allocator]`.
//!
//! Runs with `harness = false` so the single-threaded process observes only allocations made
//! by the kernels under test.

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering};

use linearspan_vml::{
    VmlError, exp_f32_in_place, exp_f32_into, exp_f64_in_place, exp_f64_into, expm1_f32_in_place,
    expm1_f32_into, expm1_f64_in_place, expm1_f64_into, ln_f32_in_place, ln_f32_into,
    ln_f64_in_place, ln_f64_into, log1p_f32_in_place, log1p_f32_into, log1p_f64_in_place,
    log1p_f64_into, pow_f32_in_place, pow_f32_into, pow_f64_in_place, pow_f64_into,
    pow_scalar_f32_in_place, pow_scalar_f32_into, pow_scalar_f64_in_place, pow_scalar_f64_into,
    sqrt_f32_in_place, sqrt_f32_into, sqrt_f64_in_place, sqrt_f64_into,
};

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
// SAFETY: Delegates directly to `System` while tracking allocation counts atomically.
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

fn main() {
    const N: usize = 71;
    let mut src64 = [0.0_f64; N];
    let mut exp64 = [0.0_f64; N];
    let mut dst64 = [0.0_f64; N];
    let mut buf64 = [0.0_f64; N];
    let mut src32 = [0.0_f32; N];
    let mut exp32 = [0.0_f32; N];
    let mut dst32 = [0.0_f32; N];
    let mut buf32 = [0.0_f32; N];

    for (i, (((s64, e64), s32), e32)) in src64
        .iter_mut()
        .zip(&mut exp64)
        .zip(&mut src32)
        .zip(&mut exp32)
        .enumerate()
    {
        let v = 0.0625 * (i as f64 + 1.0);
        let e = -1.5 + 0.0625 * (i as f64);
        *s64 = v;
        *e64 = e;
        *s32 = v as f32;
        *e32 = e as f32;
    }

    // One warm-up call initializes cached runtime ISA dispatch.
    assert_eq!(exp_f64_into(&src64, &mut dst64), Ok(()));
    assert_eq!(exp_f32_into(&src32, &mut dst32), Ok(()));
    assert_eq!(pow_f64_into(&src64, &exp64, &mut dst64), Ok(()));
    assert_eq!(pow_f32_into(&src32, &exp32, &mut dst32), Ok(()));

    let start = snapshot();

    let iters = if cfg!(miri) { 2 } else { 32 };
    for _ in 0..iters {
        assert_eq!(exp_f64_into(&src64, &mut dst64), Ok(()));
        buf64.copy_from_slice(&src64);
        exp_f64_in_place(&mut buf64);

        assert_eq!(expm1_f64_into(&src64, &mut dst64), Ok(()));
        buf64.copy_from_slice(&src64);
        expm1_f64_in_place(&mut buf64);

        assert_eq!(ln_f64_into(&src64, &mut dst64), Ok(()));
        buf64.copy_from_slice(&src64);
        ln_f64_in_place(&mut buf64);

        assert_eq!(log1p_f64_into(&src64, &mut dst64), Ok(()));
        buf64.copy_from_slice(&src64);
        log1p_f64_in_place(&mut buf64);

        assert_eq!(sqrt_f64_into(&src64, &mut dst64), Ok(()));
        buf64.copy_from_slice(&src64);
        sqrt_f64_in_place(&mut buf64);

        assert_eq!(exp_f32_into(&src32, &mut dst32), Ok(()));
        buf32.copy_from_slice(&src32);
        exp_f32_in_place(&mut buf32);

        assert_eq!(expm1_f32_into(&src32, &mut dst32), Ok(()));
        buf32.copy_from_slice(&src32);
        expm1_f32_in_place(&mut buf32);

        assert_eq!(ln_f32_into(&src32, &mut dst32), Ok(()));
        buf32.copy_from_slice(&src32);
        ln_f32_in_place(&mut buf32);

        assert_eq!(log1p_f32_into(&src32, &mut dst32), Ok(()));
        buf32.copy_from_slice(&src32);
        log1p_f32_in_place(&mut buf32);

        assert_eq!(sqrt_f32_into(&src32, &mut dst32), Ok(()));
        buf32.copy_from_slice(&src32);
        sqrt_f32_in_place(&mut buf32);

        assert_eq!(pow_f64_into(&src64, &exp64, &mut dst64), Ok(()));
        buf64.copy_from_slice(&src64);
        assert_eq!(pow_f64_in_place(&mut buf64, &exp64), Ok(()));

        assert_eq!(pow_f32_into(&src32, &exp32, &mut dst32), Ok(()));
        buf32.copy_from_slice(&src32);
        assert_eq!(pow_f32_in_place(&mut buf32, &exp32), Ok(()));

        for e in [0.0_f64, 1.0, 2.0, 0.5, -2.3] {
            assert_eq!(pow_scalar_f64_into(&src64, e, &mut dst64), Ok(()));
            buf64.copy_from_slice(&src64);
            pow_scalar_f64_in_place(&mut buf64, e);
        }

        for e in [0.0_f32, 1.0, 2.0, 0.5, -2.3] {
            assert_eq!(pow_scalar_f32_into(&src32, e, &mut dst32), Ok(()));
            buf32.copy_from_slice(&src32);
            pow_scalar_f32_in_place(&mut buf32, e);
        }

        assert_eq!(
            exp_f64_into(&src64, &mut dst64[..N - 1]),
            Err(VmlError::LengthMismatch {
                src_len: N,
                dst_len: N - 1,
            })
        );
        assert_eq!(
            pow_f64_into(&src64, &exp64[..N - 1], &mut dst64),
            Err(VmlError::LengthMismatch {
                src_len: N - 1,
                dst_len: N,
            })
        );
        assert_eq!(
            pow_f64_in_place(&mut buf64, &exp64[..N - 1]),
            Err(VmlError::LengthMismatch {
                src_len: N - 1,
                dst_len: N,
            })
        );
    }

    let end = snapshot();
    assert_eq!(
        end, start,
        "VML kernels must perform strictly 0 heap allocations after warm-up: start={start:?}, end={end:?}"
    );
    assert!(dst64[0].is_finite());
    assert!(buf64[0].is_finite());
    assert!(dst32[0].is_finite());
    assert!(buf32[0].is_finite());
}
