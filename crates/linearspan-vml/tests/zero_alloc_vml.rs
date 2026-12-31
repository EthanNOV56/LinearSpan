//! Integration test proving strictly `0` heap allocations across all 56 public
//! `linearspan-vml` functions after initial warm-up, measured via a custom `#[global_allocator]`.
//!
//! Covers normal, odd/tail-length, Payne–Hanek cold-path (`sin`/`cos`/`sincos`), and `erfc`
//! subnormal-tail inputs, as well as fail-closed error paths.
//!
//! Runs with `harness = false` so the single-threaded process observes only allocations made
//! by the kernels under test.

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering};

use linearspan_vml::{
    VmlError, cos_f32_in_place, cos_f32_into, cos_f64_in_place, cos_f64_into, erf_f32_in_place,
    erf_f32_into, erf_f64_in_place, erf_f64_into, erfc_f32_in_place, erfc_f32_into,
    erfc_f64_in_place, erfc_f64_into, exp_f32_in_place, exp_f32_into, exp_f64_in_place,
    exp_f64_into, expm1_f32_in_place, expm1_f32_into, expm1_f64_in_place, expm1_f64_into,
    ln_f32_in_place, ln_f32_into, ln_f64_in_place, ln_f64_into, log1p_f32_in_place, log1p_f32_into,
    log1p_f64_in_place, log1p_f64_into, pow_f32_in_place, pow_f32_into, pow_f64_in_place,
    pow_f64_into, pow_scalar_f32_in_place, pow_scalar_f32_into, pow_scalar_f64_in_place,
    pow_scalar_f64_into, powi_f32, powi_f64, powi_scalar_f32_in_place, powi_scalar_f32_into,
    powi_scalar_f64_in_place, powi_scalar_f64_into, sin_f32_in_place, sin_f32_into,
    sin_f64_in_place, sin_f64_into, sincos_f32_into, sincos_f64_into, sqrt_f32_in_place,
    sqrt_f32_into, sqrt_f64_in_place, sqrt_f64_into, tanh_f32_in_place, tanh_f32_into,
    tanh_f64_in_place, tanh_f64_into,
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
    const COLD_N: usize = 19;
    let mut src64 = [0.0_f64; N];
    let mut exp64 = [0.0_f64; N];
    let mut dst64 = [0.0_f64; N];
    let mut dst64_b = [0.0_f64; N];
    let mut buf64 = [0.0_f64; N];
    let mut src32 = [0.0_f32; N];
    let mut exp32 = [0.0_f32; N];
    let mut dst32 = [0.0_f32; N];
    let mut dst32_b = [0.0_f32; N];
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

    // Odd-length arrays exercising Payne-Hanek cold reduction, special values, and erfc
    // subnormal-tail cold handlers (`(26.5, 27.226]` for `f64`, `(9.125, 10.054]` for `f32`).
    let trig_cold64: [f64; COLD_N] = [
        0.0,
        -0.0,
        f64::from_bits(1),
        0.5,
        -1.25,
        1_048_576.0,
        1_048_577.0,
        -2_097_153.5,
        1e12,
        -1e22,
        1e100,
        -1e200,
        1e300,
        f64::MAX,
        -f64::MAX,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NAN,
        core::f64::consts::FRAC_PI_2,
    ];
    let trig_cold32: [f32; COLD_N] = [
        0.0,
        -0.0,
        f32::from_bits(1),
        0.5,
        -1.25,
        32_768.0,
        32_769.0,
        -65_537.5,
        1e6,
        -1e12,
        1e20,
        -1e28,
        1e35,
        f32::MAX,
        -f32::MAX,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
        core::f32::consts::FRAC_PI_2,
    ];
    let erfc_cold64: [f64; COLD_N] = [
        -10.0,
        -5.9,
        -1.0,
        -0.0,
        0.0,
        0.25,
        0.5,
        2.0,
        6.5,
        26.5,
        26.500_1,
        26.6,
        26.8,
        27.0,
        27.2,
        27.226,
        27.5,
        f64::INFINITY,
        f64::NEG_INFINITY,
    ];
    let erfc_cold32: [f32; COLD_N] = [
        -8.0,
        -3.9,
        -1.0,
        -0.0,
        0.0,
        0.25,
        0.5,
        2.25,
        6.0,
        9.125,
        9.126,
        9.3,
        9.6,
        9.9,
        10.05,
        10.054,
        10.5,
        f32::INFINITY,
        f32::NEG_INFINITY,
    ];
    let mut cold_dst64 = [0.0_f64; COLD_N];
    let mut cold_dst64_b = [0.0_f64; COLD_N];
    let mut cold_buf64 = [0.0_f64; COLD_N];
    let mut cold_dst32 = [0.0_f32; COLD_N];
    let mut cold_dst32_b = [0.0_f32; COLD_N];
    let mut cold_buf32 = [0.0_f32; COLD_N];

    // One warm-up call initializes cached runtime ISA dispatch.
    assert_eq!(exp_f64_into(&src64, &mut dst64), Ok(()));
    assert_eq!(exp_f32_into(&src32, &mut dst32), Ok(()));
    assert_eq!(pow_f64_into(&src64, &exp64, &mut dst64), Ok(()));
    assert_eq!(pow_f32_into(&src32, &exp32, &mut dst32), Ok(()));
    assert_eq!(sincos_f64_into(&src64, &mut dst64, &mut dst64_b), Ok(()));
    assert_eq!(sincos_f32_into(&src32, &mut dst32, &mut dst32_b), Ok(()));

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

        for e in [i32::MIN, -17, -2, -1, 0, 1, 2, 3, 4, 17, i32::MAX] {
            assert_eq!(powi_scalar_f64_into(&src64, e, &mut dst64), Ok(()));
            buf64.copy_from_slice(&src64);
            powi_scalar_f64_in_place(&mut buf64, e);
            assert_eq!(powi_scalar_f32_into(&src32, e, &mut dst32), Ok(()));
            buf32.copy_from_slice(&src32);
            powi_scalar_f32_in_place(&mut buf32, e);
            let s64 = powi_f64(src64[0], e);
            let s32 = powi_f32(src32[0], e);
            assert_eq!(dst64[0].to_bits(), s64.to_bits());
            assert_eq!(dst32[0].to_bits(), s32.to_bits());
        }

        // Phase-3 trig kernels (normal + odd-length + Payne-Hanek cold paths).
        assert_eq!(sin_f64_into(&src64, &mut dst64), Ok(()));
        buf64.copy_from_slice(&src64);
        sin_f64_in_place(&mut buf64);
        assert_eq!(sin_f64_into(&trig_cold64, &mut cold_dst64), Ok(()));
        cold_buf64.copy_from_slice(&trig_cold64);
        sin_f64_in_place(&mut cold_buf64);

        assert_eq!(cos_f64_into(&src64, &mut dst64), Ok(()));
        buf64.copy_from_slice(&src64);
        cos_f64_in_place(&mut buf64);
        assert_eq!(cos_f64_into(&trig_cold64, &mut cold_dst64), Ok(()));
        cold_buf64.copy_from_slice(&trig_cold64);
        cos_f64_in_place(&mut cold_buf64);

        assert_eq!(sincos_f64_into(&src64, &mut dst64, &mut dst64_b), Ok(()));
        assert_eq!(
            sincos_f64_into(&trig_cold64, &mut cold_dst64, &mut cold_dst64_b),
            Ok(())
        );

        assert_eq!(sin_f32_into(&src32, &mut dst32), Ok(()));
        buf32.copy_from_slice(&src32);
        sin_f32_in_place(&mut buf32);
        assert_eq!(sin_f32_into(&trig_cold32, &mut cold_dst32), Ok(()));
        cold_buf32.copy_from_slice(&trig_cold32);
        sin_f32_in_place(&mut cold_buf32);

        assert_eq!(cos_f32_into(&src32, &mut dst32), Ok(()));
        buf32.copy_from_slice(&src32);
        cos_f32_in_place(&mut buf32);
        assert_eq!(cos_f32_into(&trig_cold32, &mut cold_dst32), Ok(()));
        cold_buf32.copy_from_slice(&trig_cold32);
        cos_f32_in_place(&mut cold_buf32);

        assert_eq!(sincos_f32_into(&src32, &mut dst32, &mut dst32_b), Ok(()));
        assert_eq!(
            sincos_f32_into(&trig_cold32, &mut cold_dst32, &mut cold_dst32_b),
            Ok(())
        );

        // Phase-3 tanh kernels.
        assert_eq!(tanh_f64_into(&src64, &mut dst64), Ok(()));
        buf64.copy_from_slice(&src64);
        tanh_f64_in_place(&mut buf64);

        assert_eq!(tanh_f32_into(&src32, &mut dst32), Ok(()));
        buf32.copy_from_slice(&src32);
        tanh_f32_in_place(&mut buf32);

        // Phase-3 erf / erfc kernels (including erfc subnormal-tail cold paths).
        assert_eq!(erf_f64_into(&src64, &mut dst64), Ok(()));
        buf64.copy_from_slice(&src64);
        erf_f64_in_place(&mut buf64);

        assert_eq!(erf_f32_into(&src32, &mut dst32), Ok(()));
        buf32.copy_from_slice(&src32);
        erf_f32_in_place(&mut buf32);

        assert_eq!(erfc_f64_into(&src64, &mut dst64), Ok(()));
        buf64.copy_from_slice(&src64);
        erfc_f64_in_place(&mut buf64);
        assert_eq!(erfc_f64_into(&erfc_cold64, &mut cold_dst64), Ok(()));
        cold_buf64.copy_from_slice(&erfc_cold64);
        erfc_f64_in_place(&mut cold_buf64);

        assert_eq!(erfc_f32_into(&src32, &mut dst32), Ok(()));
        buf32.copy_from_slice(&src32);
        erfc_f32_in_place(&mut buf32);
        assert_eq!(erfc_f32_into(&erfc_cold32, &mut cold_dst32), Ok(()));
        cold_buf32.copy_from_slice(&erfc_cold32);
        erfc_f32_in_place(&mut cold_buf32);

        // Fail-closed length-mismatch error paths must also allocate 0 bytes.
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
        assert_eq!(
            powi_scalar_f64_into(&src64, 3, &mut dst64[..N - 1]),
            Err(VmlError::LengthMismatch {
                src_len: N,
                dst_len: N - 1,
            })
        );
        assert_eq!(
            powi_scalar_f32_into(&src32, -2, &mut dst32[..N - 1]),
            Err(VmlError::LengthMismatch {
                src_len: N,
                dst_len: N - 1,
            })
        );
        assert_eq!(
            sincos_f64_into(&src64, &mut dst64[..N - 1], &mut dst64_b),
            Err(VmlError::LengthMismatch {
                src_len: N,
                dst_len: N - 1,
            })
        );
        assert_eq!(
            sincos_f64_into(&src64, &mut dst64, &mut dst64_b[..N - 1]),
            Err(VmlError::LengthMismatch {
                src_len: N,
                dst_len: N - 1,
            })
        );
        assert_eq!(
            sincos_f32_into(&src32, &mut dst32[..N - 1], &mut dst32_b),
            Err(VmlError::LengthMismatch {
                src_len: N,
                dst_len: N - 1,
            })
        );
        assert_eq!(
            sincos_f32_into(&src32, &mut dst32, &mut dst32_b[..N - 1]),
            Err(VmlError::LengthMismatch {
                src_len: N,
                dst_len: N - 1,
            })
        );
    }

    let end = snapshot();
    assert_eq!(
        end, start,
        "VML kernels must perform strictly 0 heap allocations after warm-up: start={start:?}, end={end:?}"
    );
    assert!(dst64[0].is_finite());
    assert!(dst64_b[0].is_finite());
    assert!(buf64[0].is_finite());
    assert!(cold_dst64[0].is_finite());
    assert!(cold_dst64_b[0].is_finite());
    assert!(cold_buf64[0].is_finite());
    assert!(dst32[0].is_finite());
    assert!(dst32_b[0].is_finite());
    assert!(buf32[0].is_finite());
    assert!(cold_dst32[0].is_finite());
    assert!(cold_dst32_b[0].is_finite());
    assert!(cold_buf32[0].is_finite());
}
