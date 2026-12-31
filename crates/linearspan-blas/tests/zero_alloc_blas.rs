//! Integration test proving strictly `0` heap allocations, reallocations, and deallocations
//! inside repeated BLAS-1/2/3, compact-WY Householder, and Givens hot loops after `Workspace`
//! warm-up, measured via a custom `#[global_allocator]`.
//!
//! Run as a standalone test executable. The allocator counts all threads, so a
//! concurrent test harness could add channel allocations to a kernel measurement.

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering};

use linearspan_blas::blas3::{gemm_workspace_bytes, syr2k_lower_into, syrk_lower_into};
use linearspan_blas::{
    LowRankPlusDiag, ValidatedMat, ValidatedMatRef, apply_block_householder_left_in_place,
    apply_block_householder_transpose_left_in_place, apply_givens_cols, apply_givens_rows,
    argmax_abs, asum, axpy_f32_to_f64, build_block_householder_t, compensated_dot,
    compensated_gemv_into, compensated_gemv_t_into, compensated_sym_lower_residual_eft,
    compensated_symv_lower_into, dd_add_lanes_in_place, dd_add_sq_lanes_in_place, dot_f32,
    dot_gradual, frobenius_inner, gemm_into, gemmt_lower_into, gemmt_lower_into_with_frame,
    gemmt_upper_into, gemmt_upper_into_with_frame, gemmt_workspace_bytes, gemv_gradual_into,
    gemv_into, gemv_t_gradual_into, gemv_t_into, ger_into, givens_rotation, gram_xtwx_into,
    gram_xtx_into, gram_xtx_into_with_frame, gram_xtx_workspace_bytes, hadamard_mul_into,
    householder_reflector, l1d_tile_row_stride, mat_add_into, mat_axpy_in_place, mat_scal_in_place,
    mat_sub_into, mirror_lower_to_upper_in_place, mirror_upper_to_lower_in_place, nrm2,
    pack_row_major_to_stb_tile, quad_form, scale_into, sum, sum_f32_to_f64, symmetrize_in_place,
    symv_into, syr_into, syr2_into, syrk_into, syrk_plus_diag_into, trace,
    transpose_tile_col_to_row, transpose_tile_col_to_row_widening, transpose_tile_row_to_col,
    transpose_tile_row_to_col_widening, trmm_lower_left_in_place, trmm_lower_left_into,
    trmm_lower_lower_in_place, trmm_lower_lower_into, trmm_lower_t_right_in_place,
    trmm_lower_t_right_into, trmm_workspace_bytes, trmv_lower_in_place, trmv_lower_t_in_place,
    trsm_lower_left_in_place, trsm_lower_t_left_in_place, trsm_lower_t_right_in_place,
    trsm_unit_lower_left_in_place, trsm_upper_left_in_place, trsm_upper_right_in_place,
    trsm_upper_t_left_in_place, trsv_lower_in_place, trsv_lower_t_in_place,
    trsv_unit_lower_in_place, trsv_upper_in_place, trsv_upper_t_in_place,
    unpack_stb_tile_to_row_major, vec_add_in_place, vec_add_into, vec_sub_in_place, vec_sub_into,
    weighted_dot, with_fma, with_simd, xpby,
};
use linearspan_core::{Execution, Mat, MatMut, Par, Workspace};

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
    let a12 = Mat::from_fn(12, 12, |i, j| ((i * 3 + j + 1) as f64) * 0.07 - 0.4);
    let b12 = Mat::from_fn(12, 12, |i, j| ((i + j * 2 + 1) as f64) * 0.06 - 0.3);
    let mut c12 = Mat::<f64>::zeros(12, 12);
    let mut glo12 = Mat::<f64>::zeros(12, 12);
    let mut gup12 = Mat::<f64>::zeros(12, 12);
    let l32 = Mat::from_fn(32, 32, |i, j| {
        if i < j {
            f64::NAN
        } else if i == j {
            3.0 + (i % 4) as f64 * 0.25
        } else {
            ((i + j) % 5) as f64 * 0.01 - 0.02
        }
    });
    let mut rhs_32x17 = Mat::from_fn(32, 17, |i, j| ((i + j + 1) as f64) * 0.05);
    let z_16x13 = Mat::from_fn(16, 13, |i, j| ((i * 2 + j + 1) as f64) * 0.05 - 0.3);
    let mut out_16x13 = Mat::<f64>::zeros(16, 13);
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
    let src_rm_f32 = Mat::<f32>::from_fn_row_major(8, 16, |i, j| (i * 16 + j) as f32);
    let col_stride = l1d_tile_row_stride(8);
    let mut col_tile_f32 = vec![0.0_f32; 16 * col_stride];
    let mut col_tile_f64 = vec![0.0_f64; 16 * col_stride];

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
            c12.as_mut(),
            1.0,
            a12.as_ref(),
            b12.as_ref(),
            Par::Seq,
            ws,
        )
        .unwrap();
        gemmt_lower_into(
            0.0,
            glo12.as_mut(),
            1.0,
            a12.as_ref(),
            b12.as_ref(),
            Par::Seq,
            ws,
        )
        .unwrap();
        gemmt_upper_into(
            0.0,
            gup12.as_mut(),
            1.0,
            a12.as_ref(),
            b12.as_ref(),
            Par::Seq,
            ws,
        )
        .unwrap();
        rhs_32x17.as_mut().fill(0.25);
        trsm_lower_left_in_place(l32.as_ref(), rhs_32x17.as_mut(), Par::Seq, ws).unwrap();
        trmm_lower_left_into(
            out_16x13.as_mut(),
            l32.as_ref().submatrix(0, 0, 16, 16).unwrap(),
            z_16x13.as_ref(),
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
        let dst_col32 =
            MatMut::from_strided_slice_mut(&mut col_tile_f32, 8, 16, 1, col_stride).unwrap();
        transpose_tile_row_to_col(src_rm_f32.as_ref(), dst_col32).unwrap();
        let dst_col64 =
            MatMut::from_strided_slice_mut(&mut col_tile_f64, 8, 16, 1, col_stride).unwrap();
        transpose_tile_row_to_col_widening(src_rm_f32.as_ref(), dst_col64).unwrap();
        assert_eq!(col_tile_f32[col_stride + 1], 17.0_f32);
        assert_eq!(col_tile_f64[col_stride + 1], 17.0_f64);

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
        // Compensated dot: ordinary Dot2 fast path and exact-replay cancellation/overflow paths.
        assert_eq!(compensated_dot(&ones, &ones).unwrap(), 513.);
        let cancel_short = std::hint::black_box([1e20, 1.0, -1e20]);
        assert_eq!(
            compensated_dot(&cancel_short, &[1.0, 1.0, 1.0]).unwrap(),
            1.0
        );
        assert_eq!(compensated_dot(&a, &[2., -2., 1.]).unwrap(), 1.0);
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

    // 6. All six blocked lower TRMM routines perform zero heap allocations with
    //    `trmm_workspace_bytes`-sized scratch (covering both rectangular and square blocks).
    {
        let (mt, nt) = if cfg!(miri) { (20, 18) } else { (40, 36) };
        let l_left = Mat::from_fn(mt, mt, |i, j| {
            if i < j {
                f64::NAN
            } else if i == j {
                2.0 + (i % 5) as f64 * 0.1
            } else {
                ((i + j) % 7) as f64 * 0.01 - 0.03
            }
        });
        let l_right = Mat::from_fn(nt, nt, |i, j| {
            if i < j {
                f64::NAN
            } else if i == j {
                1.5 + (i % 4) as f64 * 0.1
            } else {
                ((i * 3 + j) % 7) as f64 * 0.01 - 0.03
            }
        });
        let z_orig = Mat::from_fn(mt, nt, |i, j| ((i + j * 2 + 1) % 13) as f64 * 0.05 - 0.3);
        let mut z_out = Mat::<f64>::zeros(mt, nt);
        let mut z_ip = z_orig.clone();
        let mut ll_out = Mat::<f64>::zeros(mt, mt);
        let mut ll_ip = l_left.clone();

        let rect_bytes = trmm_workspace_bytes(mt, nt, Par::Seq).unwrap();
        let sq_bytes = trmm_workspace_bytes(mt, mt, Par::Seq).unwrap();
        let mut rect_ws = Workspace::with_capacity_bytes(rect_bytes).unwrap();
        let mut sq_ws = Workspace::with_capacity_bytes(sq_bytes).unwrap();
        let rect_cap = rect_ws.capacity_bytes();
        let sq_cap = sq_ws.capacity_bytes();

        let before = snapshot();
        for _ in 0..ITERS {
            trmm_lower_left_into(
                z_out.as_mut(),
                l_left.as_ref(),
                z_orig.as_ref(),
                Par::Seq,
                &mut rect_ws,
            )
            .unwrap();
            z_ip.as_mut().copy_from(z_orig.as_ref()).unwrap();
            trmm_lower_left_in_place(l_left.as_ref(), z_ip.as_mut(), Par::Seq, &mut rect_ws)
                .unwrap();

            trmm_lower_t_right_into(
                z_out.as_mut(),
                z_orig.as_ref(),
                l_right.as_ref(),
                Par::Seq,
                &mut rect_ws,
            )
            .unwrap();
            z_ip.as_mut().copy_from(z_orig.as_ref()).unwrap();
            trmm_lower_t_right_in_place(l_right.as_ref(), z_ip.as_mut(), Par::Seq, &mut rect_ws)
                .unwrap();

            trmm_lower_lower_into(
                ll_out.as_mut(),
                l_left.as_ref(),
                l_left.as_ref(),
                Par::Seq,
                &mut sq_ws,
            )
            .unwrap();
            ll_ip.as_mut().copy_from(l_left.as_ref()).unwrap();
            trmm_lower_lower_in_place(l_left.as_ref(), ll_ip.as_mut(), Par::Seq, &mut sq_ws)
                .unwrap();
        }
        assert_eq!(
            snapshot(),
            before,
            "blocked TRMM routines allocated with pre-sized Workspace"
        );
        assert_eq!(rect_ws.capacity_bytes(), rect_cap);
        assert_eq!(sq_ws.capacity_bytes(), sq_cap);
    }

    // 7. `LowRankPlusDiag` matvec and quad_form (scalar & vector diag, fast & exact-cancellation
    //    paths) perform zero heap allocations with `op.workspace_bytes()`-sized scratch.
    {
        let (t_rows, n_cols) = if cfg!(miri) { (20, 12) } else { (72, 24) };
        let b_mat = Mat::from_fn(t_rows, n_cols, |i, j| {
            ((i * 5 + j + 1) % 19) as f64 * 0.05 - 0.4
        });
        let d_vec: Vec<f64> = (0..n_cols).map(|i| 0.25 + i as f64 * 0.1).collect();
        let v_vec: Vec<f64> = (0..n_cols).map(|i| (i as f64) * 0.15 - 0.8).collect();
        let mut out_vec = vec![0.0_f64; n_cols];

        let op_scalar = LowRankPlusDiag::with_scalar_diag(0.75, b_mat.as_ref(), 0.5).unwrap();
        let op_vec = LowRankPlusDiag::with_diag(0.75, b_mat.as_ref(), &d_vec).unwrap();
        let mut lr_ws = Workspace::with_capacity_bytes(op_vec.workspace_bytes()).unwrap();
        let lr_cap = lr_ws.capacity_bytes();

        // Heavy mixed-sign outer cancellation AND intra-row cancellation inside `B * v`,
        // plus `T = 65 > 64` ultra-wide (> 1023-binade) `matvec_into` scratch certification.
        let scale = 1.0e10_f64;
        let b_cancel = Mat::from_fn(2, 2, |i, j| if i == 0 && j == 0 { scale } else { 0.0 });
        let d_cancel = [-scale * scale, 1.0];
        let v_cancel = [1.0, 1.0];
        let op_cancel = LowRankPlusDiag::with_diag(1.0, b_cancel.as_ref(), &d_cancel).unwrap();
        let mut cancel_ws = Workspace::with_capacity_bytes(op_cancel.workspace_bytes()).unwrap();
        let cancel_cap = cancel_ws.capacity_bytes();

        let p80 = f64::from_bits((1023 + 80) << 52);
        let b_intra = Mat::from_fn_row_major(1, 3, |_, j| [p80, 1.0e6, -p80][j]);
        let op_intra = LowRankPlusDiag::with_scalar_diag(1.0, b_intra.as_ref(), 1.0).unwrap();
        let mut intra_ws = Workspace::with_capacity_bytes(op_intra.workspace_bytes()).unwrap();
        let intra_cap = intra_ws.capacity_bytes();

        let p300 = f64::from_bits((1023 + 300) << 52);
        let m300 = f64::from_bits((1023 - 300) << 52);
        let p900 = f64::from_bits((1023 + 900) << 52);
        let m900 = f64::from_bits((1023 - 900) << 52);
        let b_wide65 = Mat::from_fn(65, 2, |k, j| {
            if k == 0 && j == 0 {
                p300
            } else if k == 1 && j == 1 {
                m300
            } else {
                0.0
            }
        });
        let op_wide65 = LowRankPlusDiag::with_scalar_diag(1.0, b_wide65.as_ref(), 0.0).unwrap();
        let mut wide65_ws = Workspace::with_capacity_bytes(op_wide65.workspace_bytes()).unwrap();
        let wide65_cap = wide65_ws.capacity_bytes();
        let mut out_wide65 = [0.0_f64; 2];

        let before = snapshot();
        for _ in 0..ITERS {
            op_scalar
                .matvec_into(&v_vec, &mut out_vec, &mut lr_ws)
                .unwrap();
            let q_s = op_scalar
                .quad_form_with_workspace(&v_vec, &mut lr_ws)
                .unwrap();
            op_vec
                .matvec_into(&v_vec, &mut out_vec, &mut lr_ws)
                .unwrap();
            let q_v = op_vec.quad_form_with_workspace(&v_vec, &mut lr_ws).unwrap();
            let q_c = op_cancel
                .quad_form_with_workspace(&v_cancel, &mut cancel_ws)
                .unwrap();
            let q_intra = op_intra
                .quad_form_with_workspace(&[1.0, 1.0, 1.0], &mut intra_ws)
                .unwrap();
            op_wide65
                .matvec_into(&[p300, m300], &mut out_wide65, &mut wide65_ws)
                .unwrap();
            assert!(q_s.is_finite() && q_v.is_finite());
            assert_eq!(q_c, 1.0);
            assert_eq!(q_intra, 1_000_000_000_003.0);
            assert_eq!(out_wide65, [p900, m900]);
        }
        assert_eq!(
            snapshot(),
            before,
            "LowRankPlusDiag allocated with pre-sized Workspace"
        );
        assert_eq!(lr_ws.capacity_bytes(), lr_cap);
        assert_eq!(cancel_ws.capacity_bytes(), cancel_cap);
        assert_eq!(intra_ws.capacity_bytes(), intra_cap);
        assert_eq!(wide65_ws.capacity_bytes(), wide65_cap);
    }

    // 8. Checked BLAS-1, matrix elementwise/mirroring/Frobenius, and BLAS-2 syr/syr2/trmv/
    //    compensated_gemv routines perform strictly zero heap allocations (including exact replay).
    {
        let nv = if cfg!(miri) { 12 } else { 32 };
        let vx: Vec<f64> = (0..nv).map(|i| (i as f64) * 0.25 - 2.0).collect();
        let vy: Vec<f64> = (0..nv).map(|i| ((i * 3) % 11) as f64 * 0.1 - 0.5).collect();
        let vw: Vec<f64> = (0..nv).map(|i| 1.0 + (i % 5) as f64 * 0.2).collect();
        let mut vdst = vec![0.0_f64; nv];
        let mut vacc = vx.clone();
        let w_cancel_x = [1e20, 1.0, -1e20];
        let w_cancel_y = [1.0, 1.0, 1.0];
        let w_cancel_w = [1.0, 1.0, 1.0];

        let nm = if cfg!(miri) { 8 } else { 16 };
        let ma = Mat::from_fn(nm, nm, |i, j| ((i + j * 2 + 1) % 13) as f64 * 0.1 - 0.6);
        let ma_rm = ma.to_row_major();
        let mb = Mat::from_fn(nm, nm, |i, j| ((i * 3 + j + 1) % 11) as f64 * 0.1 - 0.5);
        let mb_rm = mb.to_row_major();
        let mut mdst = Mat::<f64>::zeros(nm, nm);
        let mut mdst_rm = Mat::<f64>::zeros_row_major(nm, nm);
        let mut msym = ma.clone();
        let n_rem = if cfg!(miri) { 12 } else { 31 };
        let a_rem_rm =
            Mat::from_fn_row_major(n_rem, n_rem, |i, j| ((i * 3 + j + 1) % 17) as f64 * 0.05);
        let b_rem_cm = Mat::from_fn(n_rem, n_rem, |i, j| ((i + j * 5 + 1) % 19) as f64 * 0.04);
        let mut c_rem_rm = Mat::<f64>::zeros_row_major(n_rem, n_rem);
        let mut rem_ws = Workspace::new();
        gemm_into(
            0.0,
            c_rem_rm.as_mut(),
            1.0,
            a_rem_rm.as_ref(),
            b_rem_cm.as_ref(),
            Par::Seq,
            &mut rem_ws,
        )
        .unwrap();
        let rem_ws_cap = rem_ws.capacity_bytes();
        let mut ltri = Mat::from_fn(nm, nm, |i, j| {
            if i < j {
                f64::NAN
            } else if i == j {
                2.0
            } else {
                0.05 * ((i + j) % 5) as f64
            }
        });
        let f_cancel_a = Mat::from_row_major_slice(&[f64::MAX, 1.0, -f64::MAX, 0.0], 2, 2).unwrap();
        let f_cancel_b = Mat::from_row_major_slice(&[2.0, 3.0, 2.0, 1.0], 2, 2).unwrap();

        let sx: Vec<f64> = (0..nm).map(|i| (i as f64) * 0.1 - 0.4).collect();
        let sy: Vec<f64> = (0..nm).map(|i| ((i * 5) % 9) as f64 * 0.1 - 0.3).collect();
        let mut tvec = sx.clone();
        let mut cgemv_y = vec![0.0_f64; nm];
        let cgemv_a = Mat::from_row_major_slice(&[1e20, 1.0, -1e20], 1, 3).unwrap();
        let mut cgemv_cancel_y = [0.0_f64; 1];

        let before = snapshot();
        for _ in 0..ITERS {
            vacc.copy_from_slice(&vx);
            vec_add_in_place(&mut vacc, &vy).unwrap();
            vec_sub_in_place(&mut vacc, &vy).unwrap();
            vec_add_into(&mut vdst, &vx, &vy).unwrap();
            vec_sub_into(&mut vdst, &vx, &vy).unwrap();
            scale_into(&mut vdst, 0.5, &vx).unwrap();
            hadamard_mul_into(&mut vdst, &vx, &vy).unwrap();
            assert!(argmax_abs(&vx).unwrap().is_some());
            xpby(&vx, 0.25, &mut vacc).unwrap();
            let wd = weighted_dot(&vx, &vy, &vw).unwrap();
            let wd_c = weighted_dot(&w_cancel_x, &w_cancel_y, &w_cancel_w).unwrap();
            assert!(wd.is_finite() && wd_c == 1.0);

            mat_add_into(mdst.as_mut(), ma.as_ref(), mb.as_ref()).unwrap();
            mat_add_into(mdst.as_mut(), ma_rm.as_ref(), mb.as_ref()).unwrap();
            mat_sub_into(mdst.as_mut(), ma.as_ref(), mb.as_ref()).unwrap();
            mat_sub_into(mdst_rm.as_mut(), ma.as_ref(), mb_rm.as_ref()).unwrap();
            mat_scal_in_place(0.5, mdst.as_mut()).unwrap();
            mat_axpy_in_place(0.5, ma.as_ref(), mdst.as_mut()).unwrap();
            mat_axpy_in_place(0.25, ma_rm.as_ref(), mdst.as_mut()).unwrap();
            gemm_into(
                0.25,
                c_rem_rm.as_mut(),
                1.0,
                a_rem_rm.as_ref(),
                b_rem_cm.as_ref(),
                Par::Seq,
                &mut rem_ws,
            )
            .unwrap();
            assert_eq!(rem_ws.capacity_bytes(), rem_ws_cap);
            msym[(0, nm - 1)] = f64::NAN;
            mirror_lower_to_upper_in_place(msym.as_mut()).unwrap();
            msym[(nm - 1, 0)] = f64::NAN;
            mirror_upper_to_lower_in_place(msym.as_mut()).unwrap();
            assert_eq!(msym[(nm - 1, 0)].to_bits(), msym[(0, nm - 1)].to_bits());
            let fi = frobenius_inner(ma.as_ref(), mb.as_ref()).unwrap();
            let fi_c = frobenius_inner(f_cancel_a.as_ref(), f_cancel_b.as_ref()).unwrap();
            assert!(fi.is_finite() && fi_c == 3.0);

            syr_into(0.5, msym.as_mut(), 0.25, &sx).unwrap();
            syr2_into(0.5, msym.as_mut(), 0.25, &sx, &sy).unwrap();
            tvec.copy_from_slice(&sx);
            trmv_lower_in_place(ltri.as_ref(), &mut tvec).unwrap();
            tvec.copy_from_slice(&sx);
            trmv_lower_t_in_place(ltri.as_ref(), &mut tvec).unwrap();
            compensated_gemv_into(0.0, &mut cgemv_y, 1.0, ma.as_ref(), &sx).unwrap();
            compensated_gemv_into(0.25, &mut cgemv_y, 0.75, ma_rm.as_ref(), &sx).unwrap();
            compensated_gemv_t_into(0.5, &mut cgemv_y, 1.0, ma.as_ref(), &sy).unwrap();
            compensated_gemv_t_into(0.25, &mut cgemv_y, -0.5, ma_rm.as_ref(), &sy).unwrap();
            compensated_gemv_into(
                0.0,
                &mut cgemv_cancel_y,
                1.0,
                cgemv_a.as_ref(),
                &[1.0, 1.0, 1.0],
            )
            .unwrap();
            assert_eq!(cgemv_cancel_y[0], 1.0);
            // Keep lower matrix non-mutated reference live.
            ltri[(0, nm - 1)] = f64::NAN;
        }
        assert_eq!(
            snapshot(),
            before,
            "checked BLAS-1/2/mat_ops routines performed unexpected heap allocations"
        );
    }

    // 8b. Deterministic Tree-16 BLAS-1 reductions (`sum`, `asum`, `nrm2`, `sum_f32_to_f64`,
    //     long `dot_f32`) and fused `axpy_f32_to_f64` perform strictly 0 heap allocations across
    //     fast, cancelling-overflow, extreme-scale rescaled, and slow-preflight paths.
    {
        let n_t16 = if cfg!(miri) { 520 } else { 1037 };
        let x64: Vec<f64> = (0..n_t16)
            .map(|i| ((i * 29 + 7) % 97) as f64 / 19.0 - 2.5)
            .collect();
        let x64_huge: Vec<f64> = (0..n_t16)
            .map(|i| {
                if i & 1 == 0 {
                    2.0_f64.powi(600)
                } else {
                    -2.0_f64.powi(600)
                }
            })
            .collect();
        let x64_tiny: Vec<f64> = (0..n_t16).map(|_| 2.0_f64.powi(-600)).collect();
        let x64_cancel = [f64::MAX, f64::MAX, -f64::MAX, -f64::MAX, 1.5];
        let x64_max_edge = [f64::MAX, 2.0_f64.powi(997)];
        let xf32: Vec<f32> = (0..n_t16)
            .map(|i| ((i * 17 + 3) % 61) as f32 * 0.25 - 7.5)
            .collect();
        let yf32: Vec<f32> = (0..n_t16)
            .map(|i| 1.25_f32 - ((i * 13 + 5) % 53) as f32 * 0.125)
            .collect();
        let mut y_axpy = x64.clone();

        let before = snapshot();
        for _ in 0..ITERS {
            let s1 = sum(&x64).unwrap();
            let s2 = sum(&x64_cancel).unwrap();
            let a1 = asum(&x64).unwrap();
            let n1 = nrm2(&x64).unwrap();
            let n2 = nrm2(&x64_huge).unwrap();
            let n3 = nrm2(&x64_tiny).unwrap();
            let n4 = nrm2(&x64_max_edge).unwrap();
            let sf = sum_f32_to_f64(&xf32).unwrap();
            let df = dot_f32(&xf32, &yf32).unwrap();
            y_axpy.copy_from_slice(&x64);
            axpy_f32_to_f64(-1.375, &xf32, &mut y_axpy).unwrap();
            let mut y_slow = [-f64::MAX, 1.0, 2.0];
            axpy_f32_to_f64(f64::MAX, &[2.0_f32, 0.0, 0.0], &mut y_slow).unwrap();
            assert!(
                s1.is_finite()
                    && s2 == 1.5
                    && a1.is_finite()
                    && n1.is_finite()
                    && n2.is_finite()
                    && n3.is_finite()
                    && n4 == f64::MAX
                    && sf.is_finite()
                    && df.is_finite()
                    && y_slow[0] == f64::MAX
            );
            std::hint::black_box((&y_axpy, &y_slow));
        }
        assert_eq!(
            snapshot(),
            before,
            "Tree-16 reductions / axpy_f32_to_f64 performed unexpected heap allocations"
        );
    }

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

    // 9. Multi-level recursive TRSM (> 4 * TRSM_NB, N-1 / N+1 odd sizes, and tall rectangular
    //    right-side solves) and recursive TRMM perform strictly 0 allocations after warm-up and
    //    maintain 0-ULP 1T == 4T determinism.
    {
        let (n_rec, nrhs_rec, tall_rows) = if cfg!(miri) {
            (35, 19, 37)
        } else {
            (129, 67, 257)
        };
        let l_rec = Mat::from_fn(n_rec, n_rec, |i, j| {
            if i < j {
                f64::NAN
            } else if i == j {
                3.5 + (i % 5) as f64 * 0.25
            } else {
                (((i * 7 + j * 11) % 13) as f64 - 6.0) * 0.01
            }
        });
        let u_rec = Mat::from_fn(n_rec, n_rec, |i, j| {
            if i > j {
                f64::NEG_INFINITY
            } else {
                l_rec[(j, i)]
            }
        });
        let b_left_orig = Mat::from_fn(n_rec, nrhs_rec, |i, j| {
            (((i * 5 + j * 3) % 17) as f64 - 8.0) * 0.1
        });
        let b_right_orig = Mat::from_fn(tall_rows, n_rec, |i, j| {
            (((i * 3 + j * 7) % 19) as f64 - 9.0) * 0.1
        });
        let mut b_left_work = b_left_orig.clone();
        let mut b_right_work = b_right_orig.clone();
        let mut trmm_out = Mat::<f64>::zeros(n_rec, nrhs_rec);
        let mut rec_ws = Workspace::new();

        let run_rec = |trmm_out: &mut Mat<f64>,
                       b_left_work: &mut Mat<f64>,
                       b_right_work: &mut Mat<f64>,
                       par: Execution<'_>,
                       ws: &mut Workspace| {
            trmm_lower_left_into(
                trmm_out.as_mut(),
                l_rec.as_ref(),
                b_left_orig.as_ref(),
                par,
                ws,
            )
            .unwrap();
            b_left_work
                .as_mut()
                .copy_from(b_left_orig.as_ref())
                .unwrap();
            trsm_lower_left_in_place(l_rec.as_ref(), b_left_work.as_mut(), par, ws).unwrap();
            trsm_upper_left_in_place(u_rec.as_ref(), b_left_work.as_mut(), par, ws).unwrap();
            b_right_work
                .as_mut()
                .copy_from(b_right_orig.as_ref())
                .unwrap();
            trsm_lower_t_right_in_place(l_rec.as_ref(), b_right_work.as_mut(), par, ws).unwrap();
            trsm_upper_right_in_place(u_rec.as_ref(), b_right_work.as_mut(), par, ws).unwrap();
        };

        run_rec(
            &mut trmm_out,
            &mut b_left_work,
            &mut b_right_work,
            Par::Seq.into(),
            &mut rec_ws,
        );
        let expected_left = b_left_work.clone();
        let expected_right = b_right_work.clone();
        let expected_trmm = trmm_out.clone();
        let warm_cap = rec_ws.capacity_bytes();

        let before = snapshot();
        for _ in 0..ITERS {
            run_rec(
                &mut trmm_out,
                &mut b_left_work,
                &mut b_right_work,
                Par::Seq.into(),
                &mut rec_ws,
            );
        }
        assert_eq!(
            snapshot(),
            before,
            "warmed multi-level recursive TRSM/TRMM allocated"
        );
        assert_eq!(rec_ws.capacity_bytes(), warm_cap);

        #[cfg(feature = "rayon")]
        Par::Threads(4).with_batch(|batch| {
            let mut par_ws = Workspace::new();
            run_rec(
                &mut trmm_out,
                &mut b_left_work,
                &mut b_right_work,
                batch,
                &mut par_ws,
            );
            let par_cap = par_ws.capacity_bytes();
            let before_par = snapshot();
            for _ in 0..3 {
                run_rec(
                    &mut trmm_out,
                    &mut b_left_work,
                    &mut b_right_work,
                    batch,
                    &mut par_ws,
                );
            }
            assert_eq!(
                snapshot(),
                before_par,
                "warmed 4T recursive TRSM/TRMM allocated"
            );
            assert_eq!(par_ws.capacity_bytes(), par_cap);
            for j in 0..nrhs_rec {
                for i in 0..n_rec {
                    assert_eq!(
                        b_left_work[(i, j)].to_bits(),
                        expected_left[(i, j)].to_bits()
                    );
                    assert_eq!(trmm_out[(i, j)].to_bits(), expected_trmm[(i, j)].to_bits());
                }
            }
            for j in 0..n_rec {
                for i in 0..tall_rows {
                    assert_eq!(
                        b_right_work[(i, j)].to_bits(),
                        expected_right[(i, j)].to_bits()
                    );
                }
            }
        });
        #[cfg(not(feature = "rayon"))]
        let _ = (&expected_left, &expected_right, &expected_trmm);
    }

    // 10. Native BLIS triangular-output GEMMT (lower & upper, Workspace & WorkspaceFrame,
    //     smaller subproblem reuse, 1T == 4T) and symmetric-lower EFT perform 0 heap allocations.
    {
        let (ng, kg) = if cfg!(miri) { (25, 19) } else { (257, 259) };
        let ga = Mat::from_fn(ng, kg, |i, p| {
            (((i * 7 + p * 3) % 23) as f64 - 11.0) * 0.0625
        });
        let gb = Mat::from_fn(kg, ng, |p, j| {
            (((p * 5 + j * 11) % 29) as f64 - 14.0) * 0.0625
        });
        let sentinel = f64::from_bits(f64::NAN.to_bits() | 0x55aa);
        let mut glo = Mat::from_fn(ng, ng, |_, _| sentinel);
        let mut gup = Mat::from_fn_row_major(ng, ng, |_, _| sentinel);
        let mut gup_cm = Mat::from_fn(ng, ng, |_, _| sentinel);
        let sub_n = if cfg!(miri) { 11 } else { 72 };
        let sub_k = if cfg!(miri) { 9 } else { 33 };

        let gbytes = gemmt_workspace_bytes(ng, kg, Par::Seq).unwrap();
        let mut gws = Workspace::with_capacity_bytes(gbytes).unwrap();
        let mut gfws = Workspace::with_capacity_bytes(gbytes).unwrap();
        let gcap = gws.capacity_bytes();
        let gfcap = gfws.capacity_bytes();

        let sym_lo = Mat::from_fn(ng, ng, |i, j| {
            if i < j {
                sentinel
            } else if i == j {
                4.0 + (i % 7) as f64 * 0.25
            } else {
                (((i * 11 + j * 5) % 19) as f64 - 9.0) * 0.05
            }
        });
        let sym_lo_rm = sym_lo.to_row_major();
        let xv: Vec<f64> = (0..ng).map(|i| (i as f64) * 0.05 - 1.5).collect();
        let bv: Vec<f64> = (0..ng).map(|i| ((i * 3 + 1) % 17) as f64 * 0.25).collect();
        let mut y_sym = vec![0.0_f64; ng];
        let mut r_est = vec![0.0_f64; ng];
        let mut r_mag = vec![0.0_f64; ng];
        let mut r_comp = vec![0.0_f64; ng];
        let sym_cancel = Mat::from_row_major_slice(&[1e20, sentinel, -1e20, 3.0], 2, 2).unwrap();
        let mut y_sym_cancel = [0.0_f64; 2];

        let before = snapshot();
        for _ in 0..ITERS {
            gemmt_lower_into(
                0.0,
                glo.as_mut(),
                1.0,
                ga.as_ref(),
                gb.as_ref(),
                Par::Seq,
                &mut gws,
            )
            .unwrap();
            gemmt_lower_into_with_frame(
                0.5,
                glo.as_mut(),
                -0.25,
                ga.as_ref(),
                gb.as_ref(),
                Par::Seq,
                gfws.scope(),
            )
            .unwrap();
            // Subproblem (`sub_n <= ng`, `sub_k <= kg`) reusing the same pre-sized frame.
            gemmt_lower_into_with_frame(
                1.0,
                glo.as_mut().submatrix_mut(0, 0, sub_n, sub_n).unwrap(),
                -0.5,
                ga.as_ref().submatrix(0, 0, sub_n, sub_k).unwrap(),
                ga.as_ref()
                    .submatrix(0, 0, sub_n, sub_k)
                    .unwrap()
                    .transpose(),
                Par::Seq,
                gfws.scope(),
            )
            .unwrap();
            gemmt_upper_into(
                0.0,
                gup.as_mut(),
                1.0,
                ga.as_ref(),
                gb.as_ref(),
                Par::Seq,
                &mut gws,
            )
            .unwrap();
            gemmt_upper_into_with_frame(
                0.5,
                gup.as_mut(),
                -0.25,
                ga.as_ref(),
                gb.as_ref(),
                Par::Seq,
                gfws.scope(),
            )
            .unwrap();
            gemmt_upper_into_with_frame(
                0.0,
                gup_cm.as_mut(),
                1.0,
                ga.as_ref(),
                gb.as_ref(),
                Par::Seq,
                gfws.scope(),
            )
            .unwrap();
            assert_eq!(glo[(0, ng - 1)].to_bits(), sentinel.to_bits());
            assert_eq!(gup[(ng - 1, 0)].to_bits(), sentinel.to_bits());
            assert_eq!(gup_cm[(ng - 1, 0)].to_bits(), sentinel.to_bits());

            compensated_symv_lower_into(0.0, &mut y_sym, 1.0, sym_lo.as_ref(), &xv).unwrap();
            compensated_symv_lower_into(0.25, &mut y_sym, -0.5, sym_lo_rm.as_ref(), &xv).unwrap();
            compensated_symv_lower_into(
                0.0,
                &mut y_sym_cancel,
                1.0,
                sym_cancel.as_ref(),
                &[1.0, 1.0],
            )
            .unwrap();
            assert_eq!(y_sym_cancel[0], 0.0);
            compensated_sym_lower_residual_eft(
                sym_lo.as_ref(),
                &bv,
                &xv,
                &mut r_est,
                &mut r_mag,
                &mut r_comp,
            )
            .unwrap();
        }
        assert_eq!(
            snapshot(),
            before,
            "gemmt / compensated_symv_lower routines allocated unexpectedly"
        );
        assert_eq!(gws.capacity_bytes(), gcap);
        assert_eq!(gfws.capacity_bytes(), gfcap);

        let glo_seq = glo.clone();
        let gup_cm_seq = gup_cm.clone();
        #[cfg(feature = "rayon")]
        Par::Threads(4).with_batch(|batch| {
            let pbytes = gemmt_workspace_bytes(ng, kg, batch).unwrap();
            let mut pfws = Workspace::with_capacity_bytes(pbytes).unwrap();
            let pfcap = pfws.capacity_bytes();
            let before_p = snapshot();
            for _ in 0..3 {
                gemmt_lower_into_with_frame(
                    0.0,
                    glo.as_mut(),
                    1.0,
                    ga.as_ref(),
                    gb.as_ref(),
                    batch,
                    pfws.scope(),
                )
                .unwrap();
                gemmt_lower_into_with_frame(
                    0.5,
                    glo.as_mut(),
                    -0.25,
                    ga.as_ref(),
                    gb.as_ref(),
                    batch,
                    pfws.scope(),
                )
                .unwrap();
                gemmt_lower_into_with_frame(
                    1.0,
                    glo.as_mut().submatrix_mut(0, 0, sub_n, sub_n).unwrap(),
                    -0.5,
                    ga.as_ref().submatrix(0, 0, sub_n, sub_k).unwrap(),
                    ga.as_ref()
                        .submatrix(0, 0, sub_n, sub_k)
                        .unwrap()
                        .transpose(),
                    batch,
                    pfws.scope(),
                )
                .unwrap();
                gemmt_upper_into_with_frame(
                    0.0,
                    gup_cm.as_mut(),
                    1.0,
                    ga.as_ref(),
                    gb.as_ref(),
                    batch,
                    pfws.scope(),
                )
                .unwrap();
            }
            assert_eq!(
                snapshot(),
                before_p,
                "4T gemmt allocated inside pre-sized frame"
            );
            assert_eq!(pfws.capacity_bytes(), pfcap);
            for j in 0..ng {
                for i in 0..ng {
                    assert_eq!(glo[(i, j)].to_bits(), glo_seq[(i, j)].to_bits());
                    assert_eq!(gup_cm[(i, j)].to_bits(), gup_cm_seq[(i, j)].to_bits());
                }
            }
        });
        #[cfg(not(feature = "rayon"))]
        let _ = (&glo_seq, &gup_cm_seq);
    }

    // 11. Wave 4 BLAS primitives (`with_fma`, `dd_add_lanes_in_place`, `dd_add_sq_lanes_in_place`,
    //     `pack_row_major_to_stb_tile`, `unpack_stb_tile_to_row_major`, and
    //     `gram_xtx_into_with_frame`) perform strictly 0 heap allocations.
    {
        let n_eft = if cfg!(miri) { 17 } else { 137 };
        let eft_x: Vec<f64> = (0..n_eft)
            .map(|i| ((i * 19 + 5) % 83) as f64 * 0.25 - 10.0)
            .collect();
        let mut s_hi = vec![0.0_f64; n_eft];
        let mut s_lo = vec![0.0_f64; n_eft];
        let mut q_hi = vec![0.0_f64; n_eft];
        let mut q_lo = vec![0.0_f64; n_eft];
        const P1022: f64 = f64::from_bits((1023_u64 + 1022) << 52);
        const P970: f64 = f64::from_bits((1023_u64 + 970) << 52);
        let a_edge = -P1022 + P970;

        let stb_rows = if cfg!(miri) { 9 } else { 33 };
        let stb_rs = 20_usize;
        let stb_src: Vec<f64> = (0..stb_rows * stb_rs).map(|i| (i as f64) * 0.125).collect();
        let mut stb_dst = vec![0.0_f64; stb_rows * stb_rs];
        let mut tile4 = vec![0.0_f64; stb_rows * 4];
        let mut tile8 = vec![0.0_f64; stb_rows * 8];
        let mut tile16 = vec![0.0_f64; stb_rows * 16];

        let (gn, gp) = if cfg!(miri) { (64, 16) } else { (1024, 128) };
        let gx = Mat::from_fn_row_major(gn, gp, |i, j| ((i * 7 + j * 11) % 37) as f64 * 0.05 - 0.8);
        let mut gout = Mat::<f64>::zeros(gp, gp);
        let gbytes = gram_xtx_workspace_bytes(gn, gp, Par::Seq).unwrap();
        let mut gframe_ws = Workspace::with_capacity_bytes(gbytes).unwrap();
        let gframe_cap = gframe_ws.capacity_bytes();

        let before = snapshot();
        for _ in 0..ITERS {
            let fma_val = with_fma(
                #[inline(always)]
                || {
                    let mut acc = 0.0_f64;
                    for &v in &eft_x {
                        acc = v.mul_add(v, acc);
                    }
                    acc
                },
            );
            assert!(fma_val.is_finite());

            s_hi.fill(0.0);
            s_lo.fill(0.0);
            q_hi.fill(0.0);
            q_lo.fill(0.0);
            dd_add_lanes_in_place(&mut s_hi, &mut s_lo, &eft_x).unwrap();
            dd_add_sq_lanes_in_place(&mut s_hi, &mut s_lo, &mut q_hi, &mut q_lo, &eft_x).unwrap();
            // Slow top-binade rescue path must also perform 0 heap allocations.
            let mut r_hi = [a_edge];
            let mut r_lo = [0.0];
            dd_add_lanes_in_place(&mut r_hi, &mut r_lo, &[f64::MAX]).unwrap();
            assert_eq!(r_lo[0], -P970);

            pack_row_major_to_stb_tile::<4>(&stb_src, stb_rows, stb_rs, 1, 3, 0, &mut tile4)
                .unwrap();
            unpack_stb_tile_to_row_major::<4>(&tile4, stb_rows, &mut stb_dst, stb_rs, 1, 3)
                .unwrap();
            pack_row_major_to_stb_tile::<8>(&stb_src, stb_rows, stb_rs, 0, 8, 0, &mut tile8)
                .unwrap();
            unpack_stb_tile_to_row_major::<8>(&tile8, stb_rows, &mut stb_dst, stb_rs, 0, 8)
                .unwrap();
            pack_row_major_to_stb_tile::<16>(&stb_src, stb_rows, stb_rs, 2, 16, 0, &mut tile16)
                .unwrap();
            unpack_stb_tile_to_row_major::<16>(&tile16, stb_rows, &mut stb_dst, stb_rs, 2, 16)
                .unwrap();

            gram_xtx_into_with_frame(gout.as_mut(), gx.as_ref(), Par::Seq, gframe_ws.scope())
                .unwrap();
            gram_xtx_into_with_frame(
                gout.as_mut().submatrix_mut(0, 0, 16, 16).unwrap(),
                gx.as_ref().submatrix(0, 0, 32, 16).unwrap(),
                Par::Seq,
                gframe_ws.scope(),
            )
            .unwrap();
        }
        assert_eq!(
            snapshot(),
            before,
            "Wave 4 BLAS primitives performed unexpected heap allocations"
        );
        assert_eq!(gframe_ws.capacity_bytes(), gframe_cap);

        #[cfg(all(feature = "rayon", not(miri)))]
        Par::Threads(2).with_batch(|batch| {
            let pbytes = gram_xtx_workspace_bytes(gn, gp, batch).unwrap();
            let mut pws = Workspace::with_capacity_bytes(pbytes).unwrap();
            let pcap = pws.capacity_bytes();
            let before_p = snapshot();
            for _ in 0..3 {
                gram_xtx_into_with_frame(gout.as_mut(), gx.as_ref(), batch, pws.scope()).unwrap();
            }
            assert_eq!(
                snapshot(),
                before_p,
                "2T gram_xtx_into_with_frame allocated inside pre-sized frame"
            );
            assert_eq!(pws.capacity_bytes(), pcap);
        });
    }

    // 12. Wave 7 direct tall/medium GEMM (`tall_l1_b` & `N = 48 / 64` all layouts), short BLAS-1
    //     (`n = 3..15`), and 16-way `compensated_dot` (`n = 513` / `4099`) perform strictly 0 allocs.
    {
        let (tm, tk, tn) = if cfg!(miri) {
            (64, 16, 16)
        } else {
            (96, 16, 16)
        };
        let a_tall = Mat::from_fn(tm, tk, |i, p| ((i + p) % 13) as f64 * 0.05 - 0.3);
        let b_tall = Mat::from_fn(tk, tn, |p, j| ((p * 2 + j) % 11) as f64 * 0.05 - 0.2);
        let mut c_tall = Mat::<f64>::zeros(tm, tn);

        let mn = if cfg!(miri) { 24 } else { 48 };
        let a_med_cm = Mat::from_fn(mn, mn, |i, p| ((i * 3 + p) % 17) as f64 * 0.04 - 0.3);
        let a_med_rm = a_med_cm.to_row_major();
        let b_med_cm = Mat::from_fn(mn, mn, |p, j| ((p + j * 5) % 19) as f64 * 0.04 - 0.3);
        let b_med_rm = b_med_cm.to_row_major();
        let mut c_med_cm = Mat::<f64>::zeros(mn, mn);
        let mut c_med_rm = Mat::<f64>::zeros_row_major(mn, mn);

        let n_dot = if cfg!(miri) { 129 } else { 4099 };
        let da: Vec<f64> = (0..n_dot)
            .map(|i| ((i * 19 + 5) % 97) as f64 * 0.125 - 6.0)
            .collect();
        let db: Vec<f64> = (0..n_dot)
            .map(|i| ((i * 13 + 7) % 89) as f64 * 0.0625 - 2.75)
            .collect();
        let sx = [1.25_f64; 13];
        let sy = [-0.75_f64; 13];
        let mut sdst = [0.0_f64; 13];
        let mut sy_mut = sy;

        let mut w7_ws = Workspace::new();
        // Warm up workspace once for non-AVX512 hosts.
        gemm_into(
            0.0,
            c_tall.as_mut(),
            1.0,
            a_tall.as_ref(),
            b_tall.as_ref(),
            Par::Seq,
            &mut w7_ws,
        )
        .unwrap();
        gemm_into(
            0.0,
            c_med_cm.as_mut(),
            1.0,
            a_med_cm.as_ref(),
            b_med_rm.as_ref(),
            Par::Seq,
            &mut w7_ws,
        )
        .unwrap();
        gemm_into(
            0.0,
            c_med_rm.as_mut(),
            1.0,
            a_med_rm.as_ref(),
            b_med_cm.as_ref(),
            Par::Seq,
            &mut w7_ws,
        )
        .unwrap();
        let w7_cap = w7_ws.capacity_bytes();

        let before = snapshot();
        for _ in 0..ITERS {
            gemm_into(
                0.0,
                c_tall.as_mut(),
                1.0,
                a_tall.as_ref(),
                b_tall.as_ref(),
                Par::Seq,
                &mut w7_ws,
            )
            .unwrap();
            gemm_into(
                0.0,
                c_med_cm.as_mut(),
                1.0,
                a_med_cm.as_ref(),
                b_med_rm.as_ref(),
                Par::Seq,
                &mut w7_ws,
            )
            .unwrap();
            gemm_into(
                0.0,
                c_med_rm.as_mut(),
                1.0,
                a_med_rm.as_ref(),
                b_med_cm.as_ref(),
                Par::Seq,
                &mut w7_ws,
            )
            .unwrap();
            for len in [3_usize, 7, 13] {
                vec_add_into(&mut sdst[..len], &sx[..len], &sy[..len]).unwrap();
                vec_sub_into(&mut sdst[..len], &sx[..len], &sy[..len]).unwrap();
                scale_into(&mut sdst[..len], 0.5, &sx[..len]).unwrap();
                hadamard_mul_into(&mut sdst[..len], &sx[..len], &sy[..len]).unwrap();
                sy_mut[..len].copy_from_slice(&sy[..len]);
                xpby(&sx[..len], 0.25, &mut sy_mut[..len]).unwrap();
                linearspan_blas::axpy(0.25, &sx[..len], &mut sy_mut[..len]).unwrap();
            }
            let cd = compensated_dot(&da, &db).unwrap();
            assert!(cd.is_finite());
        }
        assert_eq!(
            snapshot(),
            before,
            "Wave 7 hot loops performed unexpected heap allocations"
        );
        assert_eq!(w7_ws.capacity_bytes(), w7_cap);
    }

    // 13. Wave 8 gradual-underflow (`dot_gradual`, `gemv[_t]_gradual_into`), pre-validated
    //     `ValidatedMatRef` (all 7 hot methods + `.transpose()`), and `with_simd` perform
    //     strictly 0 heap allocations after workspace warm-up.
    {
        let (vm, vk, vn) = if cfg!(miri) {
            (16, 12, 10)
        } else {
            (48, 24, 20)
        };
        let va = Mat::from_fn(vm, vk, |i, j| {
            ((i * 5 + j * 3 + 1) % 29) as f64 * 0.05 - 0.6
        });
        let vb = Mat::from_fn(vk, vn, |i, j| {
            ((i * 3 + j * 7 + 1) % 23) as f64 * 0.05 - 0.5
        });
        let va_sub = Mat::from_fn(vm, vk, |_, _| 1e-200);
        let va_val = ValidatedMatRef::new(va.as_ref()).unwrap();
        let va_sub_val = ValidatedMatRef::new(va_sub.as_ref()).unwrap();
        let vb_val = ValidatedMat::new(vb.clone()).unwrap();

        let vx: Vec<f64> = (0..vk).map(|j| (j as f64) * 0.1 - 0.5).collect();
        let vx_tiny = vec![1e-200_f64; vk];
        let vxt: Vec<f64> = (0..vm).map(|i| (i as f64) * 0.05 - 0.4).collect();
        let vw: Vec<f64> = (0..vm).map(|i| 0.5 + (i % 7) as f64 * 0.1).collect();
        let mut vy = vec![0.0_f64; vm];
        let mut vyt = vec![0.0_f64; vk];
        let mut vc = Mat::<f64>::zeros(vm, vn);
        let mut vg = Mat::<f64>::zeros(vk, vk);

        let g_bytes = gemm_workspace_bytes(vm, vn, vk, Par::Seq).unwrap();
        let x_bytes = gram_xtx_workspace_bytes(vm, vk, Par::Seq).unwrap();
        let mut w8_ws = Workspace::with_capacity_bytes(g_bytes.max(x_bytes)).unwrap();
        let mut w8_frame_ws = Workspace::with_capacity_bytes(g_bytes.max(x_bytes)).unwrap();
        va_val
            .gemm_into(0.0, vc.as_mut(), 1.0, &vb_val, Par::Seq, &mut w8_ws)
            .unwrap();
        va_val
            .gram_xtx_into(vg.as_mut(), Par::Seq, &mut w8_ws)
            .unwrap();
        va_val
            .gram_xtwx_into(vg.as_mut(), &vw, Par::Seq, &mut w8_ws)
            .unwrap();
        let w8_cap = w8_ws.capacity_bytes();
        let w8_frame_cap = w8_frame_ws.capacity_bytes();

        let n_grad = if cfg!(miri) { 64 } else { 520 };
        let gd_a = vec![1e-200_f64; n_grad];
        let gd_b = vec![1e-200_f64; n_grad];

        let before = snapshot();
        for _ in 0..ITERS {
            assert_eq!(dot_gradual(&gd_a, &gd_b).unwrap(), 0.0);
            gemv_gradual_into(0.0, &mut vy, 1.0, va_sub.as_ref(), &vx_tiny).unwrap();
            gemv_t_gradual_into(0.0, &mut vyt, 1.0, va_sub.as_ref(), &vxt).unwrap();

            va_val.gemv_into(0.0, &mut vy, 1.0, &vx).unwrap();
            va_val
                .transpose()
                .gemv_into(0.0, &mut vyt, 1.0, &vxt)
                .unwrap();
            va_sub_val
                .gemv_gradual_into(0.0, &mut vy, 1.0, &vx_tiny)
                .unwrap();
            va_val
                .gemm_into(0.0, vc.as_mut(), 1.0, vb.as_ref(), Par::Seq, &mut w8_ws)
                .unwrap();
            va_val
                .gemm_into(0.5, vc.as_mut(), 1.0, &vb_val, Par::Seq, &mut w8_ws)
                .unwrap();
            va_val
                .gemm_into_with_frame(
                    0.0,
                    vc.as_mut(),
                    1.0,
                    vb_val.as_validated_ref(),
                    Par::Seq,
                    w8_frame_ws.scope(),
                )
                .unwrap();
            va_val
                .gram_xtx_into(vg.as_mut(), Par::Seq, &mut w8_ws)
                .unwrap();
            va_val
                .gram_xtx_into_with_frame(vg.as_mut(), Par::Seq, w8_frame_ws.scope())
                .unwrap();
            va_val
                .gram_xtwx_into(vg.as_mut(), &vw, Par::Seq, &mut w8_ws)
                .unwrap();
            let simd_val = with_simd(
                #[inline(always)]
                || vx[0].mul_add(vw[0], 1.0),
            );
            assert!(simd_val.is_finite());
        }
        assert_eq!(
            snapshot(),
            before,
            "Wave 8 validated / gradual / with_simd hot loops performed unexpected heap allocations"
        );
        assert_eq!(w8_ws.capacity_bytes(), w8_cap);
        assert_eq!(w8_frame_ws.capacity_bytes(), w8_frame_cap);
    }

    // 14. Narrow (64x1, 64x3, 64x7, 64x15) and wide (64x16, 64x32, 64x33, 64x64) f32 tile
    //     transposes (`col_to_row` & `row_to_col`) perform strictly 0 heap allocations.
    {
        let widths: &[usize] = &[1, 3, 7, 15, 16, 32, 33, 64];
        let mut cm_srcs = Vec::with_capacity(widths.len());
        let mut rm_bufs = Vec::with_capacity(widths.len());
        let mut cm_bufs = Vec::with_capacity(widths.len());
        for &p in widths {
            let src = Mat::<f32>::from_fn(64, p, |r, c| (r * 65 + c) as f32);
            let rs = l1d_tile_row_stride(p);
            let col_ld = l1d_tile_row_stride(64);
            cm_srcs.push((p, rs, col_ld, src));
            rm_bufs.push(vec![0.0_f32; 64 * rs]);
            cm_bufs.push(vec![0.0_f32; p * col_ld]);
        }

        let before = snapshot();
        for _ in 0..ITERS {
            for (((p, rs, col_ld, src), rm_buf), cm_buf) in
                cm_srcs.iter().zip(&mut rm_bufs).zip(&mut cm_bufs)
            {
                let dst_rm = MatMut::from_strided_slice_mut(rm_buf, 64, *p, *rs, 1).unwrap();
                transpose_tile_col_to_row(src.as_ref(), dst_rm).unwrap();

                let src_rm =
                    linearspan_core::MatRef::from_strided_slice(rm_buf, 64, *p, *rs, 1).unwrap();
                let dst_cm = MatMut::from_strided_slice_mut(cm_buf, 64, *p, 1, *col_ld).unwrap();
                transpose_tile_row_to_col(src_rm, dst_cm).unwrap();
                assert_eq!(cm_buf[(*p - 1) * *col_ld + 63], src[(63, *p - 1)]);
            }
        }
        assert_eq!(
            snapshot(),
            before,
            "narrow/wide f32 tile transposes performed unexpected heap allocations"
        );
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
