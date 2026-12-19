//! Integration test proving strictly `0` heap allocations, reallocations, and deallocations
//! inside repeated BLAS-1/2/3, compact-WY Householder, and Givens hot loops after `Workspace`
//! warm-up, measured via a custom `#[global_allocator]`.
//!
//! Run as a standalone test executable. The allocator counts all threads, so a
//! concurrent test harness could add channel allocations to a kernel measurement.

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering};

use linearspan_blas::blas3::{syr2k_lower_into, syrk_lower_into};
use linearspan_blas::{
    apply_block_householder_left_in_place, apply_block_householder_transpose_left_in_place,
    apply_givens_cols, apply_givens_rows, build_block_householder_t, gemm_into, gemv_into,
    gemv_t_into, ger_into, givens_rotation, gram_xtwx_into, gram_xtx_into, householder_reflector,
    l1d_tile_row_stride, quad_form, symmetrize_in_place, symv_into, syrk_into, syrk_plus_diag_into,
    trace, transpose_tile_col_to_row, transpose_tile_col_to_row_widening, trsm_lower_left_in_place,
    trsm_lower_t_left_in_place, trsm_lower_t_right_in_place, trsm_unit_lower_left_in_place,
    trsm_upper_left_in_place, trsm_upper_right_in_place, trsm_upper_t_left_in_place,
    trsv_lower_in_place, trsv_lower_t_in_place, trsv_unit_lower_in_place, trsv_upper_in_place,
    trsv_upper_t_in_place,
};
use linearspan_core::{Mat, MatMut, Par, Workspace};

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

#[cfg(test)]
fn main() {
    const ITERS: usize = if cfg!(miri) { 2 } else { 10 };

    // Use m = 72, k = 32, n = 48 (compact under Miri: 24 x 20 x 24) so BOTH blocked BLAS-3 TRSM
    // (`> TRSM_NB = 32`) AND full BLIS-packed AVX2+FMA panels (`min(m, n, k) > 16`, `m*n*k > 4096`)
    // execute inside the zero-allocation hot loop alongside small-matrix fast paths.
    let (m, k, n) = if cfg!(miri) {
        (24, 20, 24)
    } else {
        (72, 32, 48)
    };
    let mut rows = Mat::from_fn_row_major(16, 67, |_, _| 1.);
    rows[(15, 60)] = -0.;
    let a_small = Mat::from_fn(12, 8, |i, j| ((i + j + 1) as f64) * 0.1 - 0.5);
    let b_small = Mat::from_fn(8, 10, |i, j| ((i * 2 + j + 1) as f64) * 0.08 - 0.4);
    let mut c_small = Mat::<f64>::zeros(12, 10);
    let tiny = Mat::from_fn(3, 3, |i, j| (i + j + 1) as f64);
    let mut tiny_out = Mat::<f64>::zeros(3, 3);
    // The two overflowing products cancel, leaving the least subnormal.
    let cancel_a = Mat::from_fn(1, 3, |_, j| [f64::MAX, f64::from_bits(1), -f64::MAX][j]);
    let cancel_b = Mat::from_fn(3, 1, |i, _| [2.0, 1.0, 2.0][i]);
    let mut cancel_out = Mat::<f64>::zeros(1, 1);

    let a = Mat::from_fn(m, k, |i, j| ((i * 3 + j + 1) as f64) * 0.05 - 0.7);
    let b = Mat::from_fn(k, n, |i, j| ((i + j * 2 + 1) as f64) * 0.04 - 0.5);
    let mut c_cm = Mat::<f64>::zeros(m, n);
    let mut c_rm = Mat::<f64>::zeros_row_major(m, n);

    let mut syrk_out = Mat::<f64>::zeros(m, m);
    let mut gram_out = Mat::<f64>::zeros(k, k);
    let mut spd_out = Mat::<f64>::zeros_row_major(k, k);
    let mut xtwx_out = Mat::<f64>::zeros(k, k);
    let diag: Vec<f64> = (0..k).map(|i| 0.5 + i as f64 * 0.1).collect();
    let weights: Vec<f64> = (0..m).map(|i| 1.0 + (i as f64) * 0.02 - 0.3).collect();

    // Well-conditioned lower & upper triangular matrices for TRSM & TRSV.
    let l_mat = Mat::from_fn(m, m, |i, j| {
        if i < j {
            0.0
        } else if i == j {
            4.0 + (i % 4) as f64 * 0.25
        } else {
            ((i + j) % 5) as f64 * 0.01 - 0.02
        }
    });
    let u_mat = l_mat.as_ref().transpose().to_owned_mat();
    let mut rhs_left_cm = Mat::from_fn(m, n, |i, j| ((i + j + 1) as f64) * 0.05);
    let mut rhs_left_rm = rhs_left_cm.to_row_major();
    let mut rhs_right_cm = Mat::from_fn(n, m, |i, j| ((i + j + 1) as f64) * 0.05);
    let mut rhs_right_rm = rhs_right_cm.to_row_major();

    // Compact-WY Householder inputs.
    let mut v_mat = Mat::from_fn(m, k, |i, j| {
        if i > j {
            ((i * 5 + j) as f64).sin() * 0.2
        } else {
            0.0
        }
    });
    let mut taus = vec![0.0_f64; k];
    let mut col_tmp = vec![0.0_f64; m];
    for j in 0..k {
        let len = m - j;
        for (idx, slot) in col_tmp.iter_mut().enumerate().take(len) {
            *slot = ((idx + j + 1) as f64) * 0.1;
        }
        let (_beta, tau) = householder_reflector(&mut col_tmp[..len]);
        taus[j] = tau;
        for idx in 1..len {
            v_mat[(j + idx, j)] = col_tmp[idx];
        }
    }
    let mut t_mat = Mat::<f64>::zeros(k, k);
    let mut c_wy = Mat::from_fn(m, n, |i, j| ((i + j) as f64) * 0.1);

    // BLAS-1/2 & Givens buffers.
    let x_vec: Vec<f64> = (0..k).map(|i| (i as f64) * 0.2 - 0.5).collect();
    let mut y_m = vec![0.0_f64; m];
    let mut y_k = vec![0.0_f64; k];
    let mut ger_mat = Mat::<f64>::zeros(m, k);
    let mut trsv_rhs = vec![1.0_f64; m];
    let mut sym_mat = Mat::from_fn(k, k, |i, j| ((i.min(j) + 1) as f64) * 0.3);
    let big = f64::from_bits((1023 + 400) << 52);
    let extreme = Mat::from_fn(2, 2, |i, j| if i == j { big } else { 0.0 });
    let mut exact_out = Mat::<f64>::zeros_row_major(2, 2);
    let src_f32 = Mat::<f32>::from_fn(16, 8, |i, j| (i * 8 + j) as f32);
    let stride = l1d_tile_row_stride(8);
    let mut tile_f32 = vec![0.0_f32; 16 * stride];
    let mut tile_f64 = vec![0.0_f64; 16 * stride];

    let mut ws = Workspace::new();

    // Closure executing every required kernel once.
    let mut run_all = |ws: &mut Workspace| -> f64 {
        gemm_into(
            0.0,
            tiny_out.as_mut(),
            1.0,
            tiny.as_ref(),
            tiny.as_ref(),
            Par::Seq,
            ws,
        )
        .unwrap();
        assert_eq!(tiny_out[(0, 0)], 14.0);
        gemm_into(
            0.0,
            cancel_out.as_mut(),
            1.0,
            cancel_a.as_ref(),
            cancel_b.as_ref(),
            Par::Seq,
            ws,
        )
        .unwrap();
        assert_eq!(cancel_out[(0, 0)].to_bits(), 1);
        gemm_into(
            0.0,
            c_small.as_mut(),
            1.0,
            a_small.as_ref(),
            b_small.as_ref(),
            Par::Seq,
            ws,
        )
        .unwrap();
        gemm_into(
            0.0,
            c_cm.as_mut(),
            1.0,
            a.as_ref(),
            b.as_ref(),
            Par::Seq,
            ws,
        )
        .unwrap();
        gemm_into(
            0.5,
            c_rm.as_mut(),
            1.0,
            a.as_ref(),
            b.as_ref(),
            Par::Seq,
            ws,
        )
        .unwrap();
        syrk_into(0.0, syrk_out.as_mut(), 1.0, a.as_ref(), Par::Seq, ws).unwrap();
        syrk_lower_into(1.0, syrk_out.as_mut(), -1.0, a.as_ref(), Par::Seq, ws).unwrap();
        syr2k_lower_into(
            1.0,
            syrk_out.as_mut(),
            -1.0,
            v_mat.as_ref(),
            a.as_ref(),
            Par::Seq,
            ws,
        )
        .unwrap();
        gram_xtx_into(gram_out.as_mut(), a.as_ref(), Par::Seq, ws).unwrap();
        // One depth panel with a padded leading dimension.
        gram_xtx_into(
            gram_out.as_mut(),
            a.as_ref().subrows(1, k).unwrap(),
            Par::Seq,
            ws,
        )
        .unwrap();
        syrk_plus_diag_into(spd_out.as_mut(), &diag, 1.0, a.as_ref(), Par::Seq, ws).unwrap();
        gram_xtwx_into(xtwx_out.as_mut(), a.as_ref(), &weights, Par::Seq, ws).unwrap();
        gram_xtx_into(exact_out.as_mut(), extreme.as_ref(), Par::Seq, ws).unwrap();
        gram_xtwx_into(
            exact_out.as_mut(),
            extreme.as_ref(),
            &[1.0 / big, -1.0 / big],
            Par::Seq,
            ws,
        )
        .unwrap();
        assert_eq!(exact_out[(1, 1)], -big);
        assert_eq!(
            quad_form(&[0.0, 1.0 / big], extreme.as_ref()).unwrap(),
            1.0 / big
        );

        trsm_lower_left_in_place(l_mat.as_ref(), rhs_left_cm.as_mut(), Par::Seq, ws).unwrap();
        trsm_unit_lower_left_in_place(l_mat.as_ref(), rhs_left_rm.as_mut(), Par::Seq, ws).unwrap();
        trsm_lower_t_left_in_place(l_mat.as_ref(), rhs_left_cm.as_mut(), Par::Seq, ws).unwrap();
        trsm_upper_left_in_place(u_mat.as_ref(), rhs_left_rm.as_mut(), Par::Seq, ws).unwrap();
        trsm_upper_t_left_in_place(u_mat.as_ref(), rhs_left_cm.as_mut(), Par::Seq, ws).unwrap();
        trsm_lower_t_right_in_place(l_mat.as_ref(), rhs_right_cm.as_mut(), Par::Seq, ws).unwrap();
        trsm_upper_right_in_place(u_mat.as_ref(), rhs_right_rm.as_mut(), Par::Seq, ws).unwrap();

        build_block_householder_t(v_mat.as_ref(), &taus, t_mat.as_mut(), ws).unwrap();
        apply_block_householder_left_in_place(
            v_mat.as_ref(),
            t_mat.as_ref(),
            c_wy.as_mut(),
            Par::Seq,
            ws,
        )
        .unwrap();
        apply_block_householder_transpose_left_in_place(
            v_mat.as_ref(),
            t_mat.as_ref(),
            c_wy.as_mut(),
            Par::Seq,
            ws,
        )
        .unwrap();

        let mut staged = [3.; 16];
        gemv_into(2., &mut staged, -1., rows.as_ref(), &[1.; 67]).unwrap();
        assert_eq!(staged[15], -60.);
        let mut scaled = [f64::NAN; 2];
        gemv_into(0.0, &mut scaled, 1.0, extreme.as_ref(), &[1.0 / big; 2]).unwrap();
        gemv_t_into(1.0, &mut scaled, 1.0, extreme.as_ref(), &[1.0 / big; 2]).unwrap();
        assert_eq!(scaled, [2.0; 2]);
        gemv_into(0.0, &mut y_m, 1.0, a.as_ref(), &x_vec).unwrap();
        gemv_t_into(0.0, &mut y_k, 1.0, a.as_ref(), &y_m).unwrap();
        symv_into(0.0, &mut y_k, 1.0, sym_mat.as_ref(), &x_vec).unwrap();
        let qf = quad_form(&x_vec, sym_mat.as_ref()).unwrap();
        ger_into(0.1, &y_m, &x_vec, ger_mat.as_mut()).unwrap();
        trsv_lower_in_place(l_mat.as_ref(), &mut trsv_rhs).unwrap();
        trsv_unit_lower_in_place(l_mat.as_ref(), &mut trsv_rhs).unwrap();
        trsv_lower_t_in_place(l_mat.as_ref(), &mut trsv_rhs).unwrap();
        trsv_upper_in_place(u_mat.as_ref(), &mut trsv_rhs).unwrap();
        trsv_upper_t_in_place(u_mat.as_ref(), &mut trsv_rhs).unwrap();

        let (gc, gs, _) = givens_rotation(sym_mat[(0, 0)], sym_mat[(1, 0)]);
        apply_givens_rows(sym_mat.as_mut(), 0, 1, gc, gs).unwrap();
        apply_givens_cols(sym_mat.as_mut(), 0, 1, gc, gs).unwrap();
        symmetrize_in_place(sym_mat.as_mut()).unwrap();
        let tr = trace(sym_mat.as_ref()).unwrap();

        let dst32 = MatMut::from_strided_slice_mut(&mut tile_f32, 16, 8, stride, 1).unwrap();
        transpose_tile_col_to_row(src_f32.as_ref(), dst32).unwrap();
        let dst64 = MatMut::from_strided_slice_mut(&mut tile_f64, 16, 8, stride, 1).unwrap();
        transpose_tile_col_to_row_widening(src_f32.as_ref(), dst64).unwrap();

        // Keep RHS magnitudes bounded across repeated inverse solves.
        rhs_left_cm.as_mut().fill(0.25);
        rhs_left_rm.as_mut().fill(0.25);
        rhs_right_cm.as_mut().fill(0.25);
        rhs_right_rm.as_mut().fill(0.25);
        trsv_rhs.fill(0.5);

        c_cm[(0, 0)]
            + c_small[(0, 0)]
            + syrk_out[(0, 0)]
            + gram_out[(0, 0)]
            + spd_out[(0, 0)]
            + xtwx_out[(0, 0)]
            + c_wy[(0, 0)]
            + qf
            + tr
    };

    // 1. Warm up the reusable Workspace once.
    let warmup_sum = run_all(&mut ws);
    assert!(warmup_sum.is_finite());
    let warmed_cap = ws.capacity_bytes();
    assert!(warmed_cap > 0);

    // 2. Repeated hot iterations MUST perform strictly 0 allocs/reallocs/deallocs/bytes.
    let before = snapshot();
    let mut acc = 0.0_f64;
    for _ in 0..ITERS {
        ws.reset();
        // Individual products overflow, but the exact dot is one.
        let a = std::hint::black_box([f64::MAX, f64::MAX, 1.]);
        assert_eq!(linearspan_blas::dot(&a, &[2., -2., 1.]).unwrap(), 1.);
        let mut v = [0.; 513];
        v[0] = 2.0_f64.powi(60);
        v[16] = 1.;
        v[32] = -v[0];
        let ones = std::hint::black_box([1.; 513]);
        assert_eq!(linearspan_blas::dot(&v, &ones).unwrap(), 1.);
        assert_eq!(linearspan_blas::dot(&ones, &ones).unwrap(), 513.);
        acc += run_all(&mut ws);
    }
    let after = snapshot();

    assert!(acc.is_finite());
    assert_eq!(ws.capacity_bytes(), warmed_cap);
    assert_eq!(
        after.allocs - before.allocs,
        0,
        "warmed BLAS hot loop performed unexpected heap allocations"
    );
    assert_eq!(
        after.reallocs - before.reallocs,
        0,
        "warmed BLAS hot loop performed unexpected reallocations"
    );
    assert_eq!(
        after.deallocs - before.deallocs,
        0,
        "warmed BLAS hot loop performed unexpected deallocations"
    );
    assert_eq!(after.bytes - before.bytes, 0);

    // 3. Prove `gram_xtwx_into` uses strictly O(1)-in-n workspace (never allocating an `n x p` wx matrix).
    let tall_n = if cfg!(miri) { 200 } else { 4_000 };
    let tall_p = 8;
    let tall_x = Mat::from_fn(tall_n, tall_p, |i, j| ((i + j) % 13) as f64 * 0.1);
    let tall_w = vec![0.5_f64; tall_n];
    let mut tall_out = Mat::<f64>::zeros(tall_p, tall_p);
    let mut tall_ws = Workspace::new();
    gram_xtwx_into(
        tall_out.as_mut(),
        tall_x.as_ref(),
        &tall_w,
        Par::Seq,
        &mut tall_ws,
    )
    .unwrap();
    let full_wx_bytes = tall_n * tall_p * core::mem::size_of::<f64>();
    assert!(
        tall_ws.capacity_bytes() < full_wx_bytes / 2,
        "gram_xtwx workspace ({} B) must stay strictly below full n*p wx size ({full_wx_bytes} B)",
        tall_ws.capacity_bytes()
    );

    // 4. Both tall Gram variants reuse the same warmed scratch.
    gram_xtx_into(tall_out.as_mut(), tall_x.as_ref(), Par::Seq, &mut tall_ws).unwrap();
    let before = snapshot();
    for _ in 0..ITERS {
        gram_xtx_into(tall_out.as_mut(), tall_x.as_ref(), Par::Seq, &mut tall_ws).unwrap();
        gram_xtwx_into(
            tall_out.as_mut(),
            tall_x.as_ref(),
            &tall_w,
            Par::Seq,
            &mut tall_ws,
        )
        .unwrap();
    }
    assert_eq!(snapshot(), before);

    // 5. Native row-major replacement SYRK reuses warmed buffers.
    let (nr, kr) = if cfg!(miri) { (8, 12) } else { (64, 256) };
    let a_rm = Mat::from_fn_row_major(nr, kr, |i, j| ((i + j) % 17) as f64 * 0.1);
    let mut c_rm = Mat::zeros_row_major(nr, nr);
    syrk_into(0.0, c_rm.as_mut(), 1.0, a_rm.as_ref(), Par::Seq, &mut ws).unwrap();
    let before = snapshot();
    for _ in 0..ITERS {
        syrk_into(0.0, c_rm.as_mut(), 1.0, a_rm.as_ref(), Par::Seq, &mut ws).unwrap();
    }
    assert_eq!(snapshot(), before);

    // Start Rayon before allocating the fixtures so lazy worker initialization
    // does not overlap the process-wide allocation measurements.
    #[cfg(feature = "rayon")]
    Par::Threads(4).with_batch(|_| ());

    // Odd panel lengths exercise the final MR, NR and mirror strips.
    #[cfg(all(feature = "rayon", not(miri)))]
    {
        let (n, k) = (383, 193);
        let x = Mat::from_fn_row_major(k, n, |i, j| ((i * 83 + j * 37) % 251) as f64 / 9. - 13.);
        let diag = vec![0.125; n];
        let mut expected = Mat::zeros_row_major(n, n);
        syrk_plus_diag_into(
            expected.as_mut(),
            &diag,
            -0.7,
            x.as_ref(),
            Par::Seq,
            &mut ws,
        )
        .unwrap();
        for threads in [2, 4, 8] {
            let mut out = Mat::zeros_row_major(n, n);
            Par::Threads(threads).with_batch(|batch| {
                let mut ws = Workspace::new();
                let mut run = || {
                    out.as_mut().fill(f64::NAN);
                    syrk_plus_diag_into(out.as_mut(), &diag, -0.7, x.as_ref(), batch, &mut ws)
                        .unwrap();
                };
                run();
                let warm = snapshot();
                for _ in 0..3 {
                    run();
                }
                assert_eq!(snapshot(), warm);
            });
            for i in 0..n {
                for j in 0..n {
                    assert_eq!(out[(i, j)].to_bits(), expected[(i, j)].to_bits());
                }
            }
        }
    }

    // Match regime 2 in linearspan-bench, including SplitMix64 and signed weights.
    #[cfg(not(miri))]
    {
        fn samples(mut state: u64) -> impl FnMut() -> f64 {
            move || {
                state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
                let mut z = state;
                z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
                z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
                ((z ^ (z >> 31)) >> 11) as f64 / (1_u64 << 52) as f64 - 1.0
            }
        }

        let (n, p) = (50_000, 20);
        let mut draw = samples(301);
        let x = Mat::from_fn(n, p, |_, _| draw());
        let mut draw = samples(302);
        let w = linearspan_core::Col::from_fn(n, |_| draw());
        let mut out = Mat::zeros(p, p);
        let resident = (n * p + n + p * p) * size_of::<f64>();
        let wx = n * p * size_of::<f64>();
        let mut check_gram = |par: Par| {
            // Enter a pre-warmed pool outside the kernel measurement.
            par.with_batch(|batch| {
                let mut ws = Workspace::new();
                let mut run = |ws: &mut Workspace| {
                    gram_xtwx_into(out.as_mut(), x.as_ref(), w.as_slice(), batch, ws).unwrap();
                    std::hint::black_box(&out);
                };
                let cold = snapshot();
                run(&mut ws);
                let warm = snapshot();
                // Cumulative requests bound peak simultaneously live temporary heap,
                // even if a temporary buffer is freed before the kernel returns.
                let requested = warm.bytes - cold.bytes;
                assert!(
                    requested < wx,
                    "{par:?} requested {requested} B vs WX {wx} B"
                );
                let capacity = ws.capacity_bytes();
                assert!(capacity < wx);
                for _ in 0..3 {
                    run(&mut ws);
                }
                assert_eq!(snapshot(), warm);
                assert_eq!(ws.capacity_bytes(), capacity);
                eprintln!(
                    "weighted Gram {par:?} budget={} resident={resident} B WX>={wx} B \
                     peak extra heap<={requested} B workspace={capacity} B warm allocations=0",
                    batch.partition_budget(),
                );
            });
        };
        check_gram(Par::Seq);
        #[cfg(feature = "rayon")]
        check_gram(Par::Threads(4));
    }

    // Exercise both independent submissions and a packed overwrite whose
    // input validation, packing and depth blocks share the caller's batch.
    #[cfg(feature = "rayon")]
    for (n, repeats) in [(129, 96), (272, 3)] {
        let (before, after, identical) = check_parallel_batch(n, repeats).unwrap();
        assert_eq!(before, after, "warmed parallel batch allocated");
        assert!(identical, "batch output differs from sequential bits");
    }
}

// A single test owns the process-wide allocator. Cross several periods
// of Rayon's external submission queue inside one worker entry.
#[cfg(feature = "rayon")]
fn check_parallel_batch(
    n: usize,
    repeats: usize,
) -> linearspan_core::Result<(AllocSnapshot, AllocSnapshot, bool)> {
    use linearspan_blas::blas3::{gemm_into_with_frame, gemm_workspace_bytes};
    let a = Mat::from_fn(n, n, |i, j| ((i * 89 + j * 13) % 257) as f64 / 64.0 - 2.0);
    let mut expected = Mat::zeros(n, n);
    let mut out = Mat::zeros(n, n);
    let mut ws = Workspace::new();
    gemm_into(
        0.,
        expected.as_mut(),
        1.,
        a.as_ref(),
        a.as_ref(),
        Par::Seq,
        &mut ws,
    )?;
    let (before, after) = Par::Threads(4).with_batch(|batch| -> linearspan_core::Result<_> {
        let bytes = gemm_workspace_bytes(n, n, n, batch)?;
        let mut frame_ws = Workspace::with_capacity_bytes(bytes)?;
        let mut run = || -> linearspan_core::Result<()> {
            gemm_into(0., out.as_mut(), 1., a.as_ref(), a.as_ref(), batch, &mut ws)?;
            gemm_into_with_frame(
                0.,
                out.as_mut(),
                1.,
                a.as_ref(),
                a.as_ref(),
                batch,
                frame_ws.scope(),
            )?;
            Ok(())
        };
        run()?;
        let before = snapshot();
        for _ in 0..repeats {
            run()?;
        }
        Ok((before, snapshot()))
    })?;
    let identical =
        (0..n).all(|j| (0..n).all(|i| out[(i, j)].to_bits() == expected[(i, j)].to_bits()));
    Ok((before, after, identical))
}
