//! Integration test proving strictly `0` heap allocations, reallocations, and deallocations
//! inside repeated `linearspan-dense` hot loops after `Workspace` warm-up, measured via a custom
//! `#[global_allocator]`.
//!
//! Run as a standalone test executable. The allocator counts all threads, so a
//! concurrent test harness could add channel allocations to a kernel measurement.

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering};

use linearspan_blas::gemm;
use linearspan_core::{Col, ColMut, ColRef, Mat, MatMut, MatRef, Par, Workspace};
use linearspan_dense::{
    Cholesky, ColPivQr, ColPivQrBuffer, EquilibratedCholesky, EquilibratedLu, GenSymEig,
    GivensQrState, IndicatorSubspace, Lu, RandomizedSvd, RandomizedSvdBuffer, RandomizedSymEig,
    RandomizedSymEigBuffer, SmallQr, SymEig, SymEigBuffer, ThinSvd, ThinSvdBuffer, UnpivotedQr,
    UnpivotedQrBuffer, WeightedMgsBasis, WeightedOrthogonalProjector,
    cholesky_packed_lower_in_place, cholesky_rank1_downdate_in_place,
    cholesky_rank1_update_in_place, cholesky_rank1_workspace_bytes, durbin_toeplitz_into,
    durbin_toeplitz_workspace_bytes, givens_qr_merge_in_place, givens_qr_update_row_in_place,
    khatri_rao_into, kronecker_into, merge_triangular_qr_into, packed_lower_len,
    scale_upper_col_pow2_in_place, solve_discrete_lyapunov_into, solve_symmetric_toeplitz_into,
    symmetric_toeplitz_workspace_bytes, triangular_qr_merge_workspace_bytes,
    triangular_qr_panel_workspace_bytes, trsv_packed_lower_in_place, trsv_packed_lower_t_in_place,
    update_triangular_qr_panel_in_place,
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
    const ITERS: usize = 8;

    // Small packed panels and the row-major Newton factor + solve.
    for n in [7, 31, 32, 48, 64] {
        let src = Mat::from_fn(n, n, |i, j| {
            if i == j {
                2.
            } else {
                ((i + j) % 31 + 1) as f64 / 4096.
            }
        });
        let rhs = Col::from_fn(n, |i| i as f64 / 32.);
        let mut out = Col::zeros(n);
        for mut work in [src.clone(), src.to_row_major()] {
            let mut ws = Workspace::new();
            for rep in 0..=ITERS {
                work.as_mut().copy_from(src.as_ref()).unwrap();
                let before = snapshot();
                Cholesky::factor_in_place(work.as_mut(), Par::Seq, &mut ws).unwrap();
                Cholesky::solve_with_factor_into(work.as_ref(), rhs.as_ref(), out.as_mut())
                    .unwrap();
                if rep > 0 || n <= 32 {
                    assert_eq!(snapshot(), before, "Cholesky n={n}");
                }
            }
        }
    }

    // Include zero -> dense -> clustered -> zero transitions. Each workspace
    // starts empty, so another factor cannot hide a missed scratch reservation.
    let mut eig = SymEigBuffer::default();
    for n in [1, 2, 33, 34, 127, 128, 193] {
        let mut ws = Workspace::new();
        let zero = Mat::zeros(n, n);
        let dense = Mat::from_fn_row_major(n, n, |i, j| {
            ((i.min(j) * 73 + i.max(j) * 19 + i * j * 5) % 1009) as f64 / 1024.0
        });
        let clustered = Mat::from_fn(n, n, |i, j| match i.abs_diff(j) {
            0 => 2.0,
            1 if i.min(j) % 11 != 4 => 1e-9,
            _ => 0.0,
        });
        SymEig::factor_into(zero.as_ref(), Par::Seq, &mut eig, &mut ws).unwrap();
        for panel in [&dense, &clustered, &zero] {
            let before = snapshot();
            let f = SymEig::factor_into(panel.as_ref(), Par::Seq, &mut eig, &mut ws).unwrap();
            assert_eq!(snapshot(), before, "SymEig n={n}");
            assert!(f.eigenvalues().iter().all(|v| v.is_finite()));
        }
    }

    // A hidden low part can decide the sign of a two-by-two root.
    // The original-input check must also fit a warmed zero problem.
    {
        let mut ws = Workspace::new();
        let mut pair = Mat::zeros(2, 2);
        SymEig::factor_into(pair.as_ref(), Par::Seq, &mut eig, &mut ws).unwrap();
        pair[(0, 0)] = 1.;
        pair[(1, 1)] = 1.;
        pair[(0, 1)] = 2.;
        pair[(1, 0)] = 2_f64.powi(-500);
        for par in [Par::Seq, Par::Threads(4)] {
            let before = snapshot();
            let f = SymEig::factor_into(pair.as_ref(), par, &mut eig, &mut ws).unwrap();
            assert_eq!(snapshot(), before, "two-by-two symmetric input check");
            assert_eq!(f.eigenvalues(), [-2_f64.powi(-501), 2.]);
        }
    }

    // A zero warm-up must prepare the exact tridiagonal root check,
    // including the first size that borrows the D&C merge buffers.
    for n in [3, 128, 129] {
        let mut ws = Workspace::new();
        let mut a = Mat::zeros(n, n);
        SymEig::factor_into(a.as_ref(), Par::Seq, &mut eig, &mut ws).unwrap();
        a[(0, 0)] = f64::from_bits(1);
        a[(1, 1)] = f64::from_bits(1);
        for i in 1..3 {
            a[(i - 1, i)] = 1.;
            a[(i, i - 1)] = 1.;
        }
        let before = snapshot();
        let f = SymEig::factor_into(a.as_ref(), Par::Seq, &mut eig, &mut ws).unwrap();
        assert_eq!(snapshot(), before, "tridiagonal range n={n}");
        assert_eq!(f.eigenvalues()[n - 2].to_bits(), 1);
    }

    // The rare original-coordinate solve must also reuse its retained
    // design and scratch after a change between ordinary and wide scaling.
    for p in [2, 3] {
        let h = 2f64.powi(900);
        let t = 2f64.powi(-200);
        let a = Mat::from_fn(p, p, |i, j| match (i, j) {
            (0, 0) => h,
            (1, 0 | 1) => t,
            (2, 2) => 1.,
            _ => 0.,
        });
        let b = Col::from_fn(p, |i| [h, 2. * t, 1.][i]);
        let mut x = Col::zeros(p);
        let mut ws = Workspace::new();
        let mut slot = ColPivQrBuffer::default();
        let small = SmallQr::factor(a.as_ref(), 0.).unwrap();
        let ordinary = Mat::from_fn(p, p, |i, j| if i == j { 1. } else { 0. });
        let mut solve = || {
            ColPivQr::factor_equilibrated_into(
                ordinary.as_ref(),
                None,
                Par::Seq,
                &mut slot,
                &mut ws,
            )
            .unwrap();
            let q =
                ColPivQr::factor_equilibrated_into(a.as_ref(), None, Par::Seq, &mut slot, &mut ws)
                    .unwrap();
            q.solve_ls_into(b.as_ref(), x.as_mut(), &mut ws).unwrap();
            assert!(x.as_slice().iter().all(|&v| v == 1.));
            small
                .solve_ls_into_from_factor(b.as_ref(), x.as_mut(), &mut ws)
                .unwrap();
            assert!(x.as_slice().iter().all(|&v| v == 1.));
            SmallQr::solve_ls_into(a.as_ref(), b.as_ref(), 0., x.as_mut(), &mut ws).unwrap();
            assert!(x.as_slice().iter().all(|&v| v == 1.));
        };
        solve();
        let before = snapshot();
        for _ in 0..ITERS {
            solve();
        }
        assert_eq!(snapshot(), before, "original-coordinate QR p={p}");
    }

    let mut qr = ColPivQrBuffer::default();
    let mut svd = ThinSvdBuffer::default();
    for (m, n) in [
        (1, 1),
        (2, 1),
        (17, 5),
        (5, 17),
        (64, 17),
        (17, 64),
        (65, 17),
        (97, 67),
        (257, 35),
        (130, 128),
        (129, 290),
    ] {
        let zero = Mat::zeros(m, n);
        let dense = Mat::from_fn_row_major(m, n, |i, j| {
            let x = ((i * 211 + j * 37 + i * j * 11) % 1013) as f64 / 4096.0;
            if i == j { x + 4.0 } else { x }
        });
        let rank_one = Mat::from_fn(m, n, |i, j| (((i % 7) + 1) * ((j % 3) + 1)) as f64);
        let mut ws_qr = Workspace::new();
        let mut ws_svd = Workspace::new();
        ColPivQr::factor_into(zero.as_ref(), None, Par::Seq, &mut qr, &mut ws_qr).unwrap();
        ThinSvd::factor_thin_into(zero.as_ref(), Par::Seq, &mut svd, &mut ws_svd).unwrap();
        let mut ws_fit = Workspace::new();
        let mut fit_buf = ThinSvdBuffer::default();
        let rhs = Mat::from_fn(m, 2, |i, j| ((3 * i + j) % 17) as f64);
        let mut fit = Mat::zeros(n, 2);
        ThinSvd::solve_ls_refined_into(
            zero.as_ref(),
            rhs.as_ref(),
            None,
            fit.as_mut(),
            Par::Seq,
            &mut fit_buf,
            &mut ws_fit,
        )
        .unwrap();
        for panel in [&dense, &rank_one, &zero] {
            let before = snapshot();
            let a = panel.as_ref();
            let q =
                ColPivQr::factor_equilibrated_into(a, None, Par::Seq, &mut qr, &mut ws_qr).unwrap();
            assert_eq!(snapshot(), before, "equilibrated QR {m}x{n}");
            assert!(q.rank() <= m.min(n));
            let q = ColPivQr::factor_into(a, None, Par::Seq, &mut qr, &mut ws_qr).unwrap();
            assert_eq!(snapshot(), before, "QR {m}x{n}");
            assert!(q.rank() <= m.min(n));
            let f = ThinSvd::factor_thin_into(a, Par::Seq, &mut svd, &mut ws_svd).unwrap();
            assert_eq!(snapshot(), before, "SVD {m}x{n}");
            assert!(f.singular_values().iter().all(|v| v.is_finite()));
            ThinSvd::solve_ls_refined_into(
                a,
                rhs.as_ref(),
                None,
                fit.as_mut(),
                Par::Seq,
                &mut fit_buf,
                &mut ws_fit,
            )
            .unwrap();
            assert_eq!(snapshot(), before, "refined SVD fit {m}x{n}");
        }
    }

    // Warm on the zero matrix, then take the interleaved triangular
    // path and a full inverse-moment check with dirty scratch.
    for n in [3, 69, 128] {
        let mut ws = Workspace::new();
        let mut a = Mat::zeros(n, n);
        let mut buffer = ThinSvdBuffer::default();
        ThinSvd::factor_thin_into(a.as_ref(), Par::Seq, &mut buffer, &mut ws).unwrap();
        for i in 0..n {
            a[(i, i)] = 1.;
        }
        let j = n / 2;
        a[(j, j)] = f64::from_bits(1);
        a[(j, 0)] = 1.;
        a[(n - 1, j)] = 1.;
        a[(n - 1, 0)] = 1.;
        for contiguous in [false, true] {
            if contiguous {
                for i in 1..n {
                    a[(i, i - 1)] = 0.125;
                }
                a[(j, 0)] = 0.125;
                a[(n - 1, j)] = 0.125;
            }
            for input in [a.as_ref(), a.as_ref().transpose()] {
                let before = snapshot();
                let f = ThinSvd::factor_thin_into(input, Par::Seq, &mut buffer, &mut ws).unwrap();
                assert_eq!(snapshot(), before, "triangular SVD n={n}");
                assert_eq!(f.singular_values()[n - 1], f64::from_bits(1));
            }
        }
    }

    // 1. A shared matrix size large enough for multiple Cholesky and LU panels.
    let n_blk = 103;
    let b_seed = Mat::from_fn(n_blk, n_blk, |i, j| {
        (((i * 5 + j * 11 + 1) % 23) as f64 - 11.0) * 0.03
    });
    let mut spd_src = gemm(b_seed.as_ref(), b_seed.as_ref().transpose(), Par::Seq).unwrap();
    for i in 0..n_blk {
        spd_src[(i, i)] += 8.0;
    }
    let mut spd_work = spd_src.clone();
    let chol_owned = Cholesky::factor_with_par(spd_src.as_ref(), Par::Seq).unwrap();
    let eq_chol = EquilibratedCholesky::factor(spd_src.as_ref()).unwrap();
    let rhs_blk = Col::from_fn(n_blk, |i| ((i as f64) * 0.25).sin() + 0.5);
    let mut sol_blk = Col::<f64>::zeros(n_blk);
    let rhs_mat_blk = Mat::from_fn(n_blk, 4, |i, j| ((i + j + 1) as f64) * 0.1);
    let mut sol_mat_blk = Mat::<f64>::zeros(n_blk, 4);

    // 2. LU first stages 48 × 55 entries in Workspace, then a 48 × 7 tail on the stack.
    let lu_src = Mat::from_fn(n_blk, n_blk, |i, j| {
        let base = (((i * 13 + j * 19 + 3) % 31) as f64 - 15.0) * 0.04;
        if i == j { base + 7.5 } else { base }
    });
    let mut lu_work = lu_src.clone();
    let mut lu_perm = vec![0_usize; n_blk];
    let lu_owned = Lu::factor_with_par(lu_src.as_ref(), Par::Seq).unwrap();
    let before = snapshot();
    let log_det = lu_owned.log_abs_det();
    assert_eq!(snapshot(), before, "first Lu::log_abs_det");
    assert!(log_det.0.abs() == 1.0 && log_det.1.is_finite());
    let eq_lu = EquilibratedLu::factor(lu_src.as_ref()).unwrap();

    // Both stack and factor-owned buffers must be allocation free.
    let big_coupled = Mat::from_fn(129, 129, |i, j| match (i, j) {
        (1, 2) | (2, 1) => 0.5,
        (2, 2) => 1.25,
        _ if i == j => 1.,
        _ => 0.,
    });
    let big_chol = EquilibratedCholesky::factor(big_coupled.as_ref()).unwrap();
    let big_lu = EquilibratedLu::factor(big_coupled.as_ref()).unwrap();
    let big_rhs = Col::from_fn(129, |i| {
        if i == 0 {
            f64::MAX
        } else {
            f64::from_bits(i as u64)
        }
    });
    let mut big_out = Col::zeros(129);
    let unit = Mat::from_row_major_slice(&[1., 0., 0., 0., 1., 0.5, 0., 0.5, 1.25], 3, 3).unwrap();
    let unit_chol = EquilibratedCholesky::factor(unit.as_ref()).unwrap();
    let unit_lu = EquilibratedLu::factor(unit.as_ref()).unwrap();
    let wide_rhs =
        Mat::from_row_major_slice(&[f64::MAX, 0., f64::from_bits(1), 0., 0., 0.], 3, 2).unwrap();
    let mut wide_out = Mat::<f64>::zeros(3, 2);

    // 3. SmallQr design matrix (30 x 5) and RHS.
    let m_qr = 30;
    let p_qr = 5;
    let qr_a = Mat::from_fn(m_qr, p_qr, |i, j| {
        if j == 0 {
            1.0
        } else {
            let t = (i as f64 - 15.0) / 15.0;
            t.powi(j as i32) + 0.1 * ((i * (j + 2)) as f64).cos()
        }
    });
    let qr_b = Col::from_fn(m_qr, |i| 1.5 + 0.3 * (i as f64) + ((i as f64) * 0.4).sin());
    let mut qr_out = Col::<f64>::zeros(p_qr);
    let small_qr_owned = SmallQr::factor(qr_a.as_ref(), SmallQr::DEFAULT_RANK_TOL).unwrap();

    // 3b. ColPivQr blocked + column-equilibrated factorizations & reusable output buffers.
    let colpiv_qr = ColPivQr::factor_equilibrated(qr_a.as_ref()).unwrap();
    let consistent = Col::from_fn(m_qr, |i| qr_a[(i, 0)] + qr_a[(i, 2)]);
    let consistent_mat = Mat::from_fn(m_qr, 3, |i, c| consistent[i] * (c + 1) as f64);
    let qr_b_mat = Mat::from_fn(m_qr, 3, |i, c| qr_b[i] * ((c + 1) as f64) * 0.4);
    let mut qr_out_mat = Mat::<f64>::zeros(p_qr, 3);
    let mut qr_pinv_out = Mat::<f64>::zeros(p_qr, p_qr);
    let mut qr_hat_out = vec![0.0_f64; m_qr];
    let qr_bil_l: Vec<f64> = (0..p_qr).map(|j| (j as f64 + 1.0) * 0.5).collect();
    let qr_bil_r: Vec<f64> = (0..p_qr).map(|j| ((j + 2) as f64).cos()).collect();
    let qr_contrasts = Mat::from_fn(p_qr, 2, |i, c| ((i + c + 1) as f64) * 0.25);
    let mut qr_contrasts_out = Mat::<f64>::zeros(m_qr, 2);

    // 4. WeightedMgsBasis projection.
    let mgs_w: Vec<f64> = (0..m_qr).map(|i| 1.0 + (i % 5) as f64 * 0.2).collect();
    let mgs_basis = WeightedMgsBasis::build(
        qr_a.as_ref(),
        Some(&mgs_w),
        WeightedMgsBasis::DEFAULT_REL_TOL,
    )
    .unwrap();
    let mut mgs_y: Vec<f64> = qr_b.as_slice().to_vec();
    let mut mgs_out = vec![0.0_f64; m_qr];

    // 5. GivensQrState push_row + merge_in_place + solve_ls_into, plus caller-owned
    //    upper-triangular Givens primitives and pow2 column scaling.
    let mut givens_a = GivensQrState::new(p_qr).unwrap();
    let mut givens_b = GivensQrState::new(p_qr).unwrap();
    let mut givens_row = vec![0.0_f64; p_qr];
    let mut givens_sol = Col::<f64>::zeros(p_qr);
    let tri_k = 8;
    let mut tri_r_a = Mat::zeros(tri_k, tri_k);
    let mut tri_r_b = Mat::zeros(tri_k, tri_k);
    let tri_row: Vec<f64> = (0..tri_k).map(|j| ((j + 1) as f64) * 0.5).collect();
    let mut tri_scratch = vec![0.0_f64; tri_k];

    // 5b. UnpivotedQr factor_into + pre-sized Workspace q_cols_into / apply_q_*_in_place.
    let uqr_a = Mat::from_fn(42, 18, |i, j| {
        if i == j {
            3.0
        } else {
            (((i * 19 + j * 7 + 5) % 29) as f64 - 14.0) * 0.05
        }
    });
    let mut uqr_buf = UnpivotedQrBuffer::new();
    let mut uqr_ws = Workspace::new();
    let uqr_owned = UnpivotedQr::factor(uqr_a.as_ref()).unwrap();
    let mut uqr_q_slice = Mat::zeros(42, 10);
    let mut uqr_rhs = Mat::from_fn(42, 6, |i, j| ((i + 3 * j + 1) as f64) * 0.125);
    let mut uqr_q_ws =
        Workspace::with_capacity_bytes(uqr_owned.q_cols_workspace_bytes(10).unwrap()).unwrap();
    let uqr_q_cap = uqr_q_ws.capacity_bytes();
    {
        let before = snapshot();
        uqr_owned
            .q_cols_into(4..14, uqr_q_slice.as_mut(), &mut uqr_q_ws)
            .unwrap();
        uqr_owned
            .apply_q_left_in_place(uqr_rhs.as_mut(), &mut uqr_q_ws)
            .unwrap();
        uqr_owned
            .apply_q_transpose_left_in_place(uqr_rhs.as_mut(), &mut uqr_q_ws)
            .unwrap();
        assert_eq!(
            snapshot(),
            before,
            "first-call UnpivotedQr q_cols_into / apply_q_* allocated"
        );
        assert_eq!(uqr_q_ws.capacity_bytes(), uqr_q_cap);
    }

    // 5c. Row-packed lower Cholesky and packed triangular solves.
    let packed_n = 16;
    let packed_len = packed_lower_len(packed_n).unwrap();
    let mut packed_src = vec![0.0_f64; packed_len];
    for i in 0..packed_n {
        let row_off = i * (i + 1) / 2;
        for j in 0..=i {
            packed_src[row_off + j] = if i == j {
                6.0
            } else {
                (((i * 7 + j * 13 + 1) % 17) as f64 - 8.0) * 0.04
            };
        }
    }
    let mut packed_work = packed_src.clone();
    let mut packed_rhs: Vec<f64> = (0..packed_n).map(|i| (i as f64 + 1.0) * 0.25).collect();

    // 6. Kronecker, Khatri-Rao, and discrete Lyapunov.
    let k_a = Mat::from_row_major_slice(&[1.0, 2.0, 3.0, 4.0], 2, 2).unwrap();
    let k_b = Mat::from_row_major_slice(&[0.5, -1.0, 2.0, 1.5], 2, 2).unwrap();
    let mut kron_out = Mat::<f64>::zeros(4, 4);
    let mut kr_out = Mat::<f64>::zeros(4, 2);

    let lyap_a = Mat::from_row_major_slice(
        &[
            0.65, 0.15, -0.1, 0.05, //
            -0.1, 0.6, 0.12, -0.05, //
            0.05, -0.08, 0.7, 0.1, //
            -0.02, 0.04, -0.06, 0.55,
        ],
        4,
        4,
    )
    .unwrap();
    let lyap_q = Mat::from_row_major_slice(
        &[
            2.0, 0.3, -0.1, 0.05, //
            0.3, 1.5, 0.2, -0.04, //
            -0.1, 0.2, 1.2, 0.1, //
            0.05, -0.04, 0.1, 1.0,
        ],
        4,
        4,
    )
    .unwrap();
    let mut lyap_out = Mat::<f64>::zeros(4, 4);
    let mut lyap_packed = Mat::<f64>::zeros(65, 65);
    let lyap_zero = lyap_packed.clone();
    let lyap_eye = Mat::<f64>::identity(65, 65);

    // 7. SymEig::nearest_psd_in_place (both SPD Cholesky fast path and blocked n = 40 EVD clip path)
    //    and ThinSvd zero-alloc solve_ls_into / solve_ls_mat_into / pinv_into.
    let n_psd = 40;
    let psd_spd_src = Mat::from_fn(n_psd, n_psd, |i, j| if i == j { 1.0 } else { 0.35 });
    let mut psd_spd_work = psd_spd_src.clone();
    let psd_indef_src = Mat::from_fn(n_psd, n_psd, |i, j| {
        let lo = i.min(j);
        let hi = i.max(j);
        if i == j {
            0.5
        } else {
            (((lo * 7 + hi * 11 + 3) % 19) as f64 - 9.0) * 0.25
        }
    });
    let mut psd_indef_work = psd_indef_src.clone();
    let thin_svd = ThinSvd::factor_thin(qr_a.as_ref()).unwrap();
    let mut svd_sol = Col::<f64>::zeros(p_qr);
    let mut svd_sol_mat = Mat::<f64>::zeros(p_qr, 3);
    let mut svd_pinv_out = Mat::<f64>::zeros(p_qr, m_qr);
    let wide = Mat::from_row_major_slice(&[1e308, 0., 0., 1e-308], 2, 2).unwrap();
    let wide_svd = ThinSvd::factor_thin(wide.as_ref()).unwrap();
    let wide_b = Col::from_slice(&[1e308, 1e-308]);
    let mut wide_sol = Col::<f64>::zeros(2);
    let mut wide_pinv = Mat::<f64>::zeros(2, 2);
    let p = |e| linearspan_core::norm::scale_by_pow2_exp(1., e);
    let narrow = Mat::from_col_major_slice(&[p(-200), p(-800), 0.], 3, 1).unwrap();
    let narrow_svd = ThinSvd::factor_thin(narrow.as_ref()).unwrap();
    let narrow_b = Col::from_slice(&[0., p(-600), p(600)]);
    let mut narrow_sol = Col::<f64>::zeros(1);

    // The last four rows form 4 I - 11ᵀ with a single ULP added to
    // A[3,3]. The positive last pivot needs the modular minor check.
    let delicate = Mat::from_fn(51, 51, |i, j| {
        if i.min(j) < 47 {
            f64::from(i == j)
        } else if i != j {
            -1.0
        } else if j == 50 {
            3.0_f64.next_up()
        } else {
            3.0
        }
    });
    let mut delicate_work = delicate.to_row_major();
    let mut ws = Workspace::new();

    let mut run_all = |ws: &mut Workspace| -> f64 {
        // Blocked Cholesky factorization, solve_with_factor_into and owned solves.
        spd_work.as_mut().copy_from(spd_src.as_ref()).unwrap();
        Cholesky::factor_in_place(spd_work.as_mut(), Par::Seq, ws).unwrap();
        Cholesky::solve_with_factor_into(spd_work.as_ref(), rhs_blk.as_ref(), sol_blk.as_mut())
            .unwrap();
        let mut acc = sol_blk[0];
        delicate_work.as_mut().copy_from(delicate.as_ref()).unwrap();
        Cholesky::factor_in_place(delicate_work.as_mut(), Par::Seq, ws).unwrap();
        assert_eq!(delicate_work[(50, 50)], (3.0_f64.next_up() - 3.0).sqrt());
        chol_owned
            .solve_into(rhs_blk.as_ref(), sol_blk.as_mut())
            .unwrap();
        acc += sol_blk[1];
        chol_owned
            .solve_mat_into(rhs_mat_blk.as_ref(), sol_mat_blk.as_mut(), Par::Seq, ws)
            .unwrap();
        acc += sol_mat_blk[(0, 0)];
        eq_chol
            .solve_into(rhs_blk.as_ref(), sol_blk.as_mut())
            .unwrap();
        acc += sol_blk[2];
        eq_chol
            .solve_lower_into(rhs_blk.as_ref(), sol_blk.as_mut())
            .unwrap();
        acc += sol_blk[3];
        eq_chol
            .solve_upper_t_into(rhs_blk.as_ref(), sol_blk.as_mut())
            .unwrap();
        acc += sol_blk[4];
        eq_chol
            .solve_lower_mat_into(rhs_mat_blk.as_ref(), sol_mat_blk.as_mut(), Par::Seq, ws)
            .unwrap();
        acc += sol_mat_blk[(0, 1)];
        eq_chol
            .solve_upper_t_mat_into(rhs_mat_blk.as_ref(), sol_mat_blk.as_mut(), Par::Seq, ws)
            .unwrap();
        acc += sol_mat_blk[(0, 2)];
        big_chol
            .solve_into(big_rhs.as_ref(), big_out.as_mut())
            .unwrap();
        assert_eq!(big_out[128], big_rhs[128]);
        big_chol
            .solve_lower_into(big_rhs.as_ref(), big_out.as_mut())
            .unwrap();
        assert_eq!(big_out[128], big_rhs[128]);
        big_chol
            .solve_upper_t_into(big_rhs.as_ref(), big_out.as_mut())
            .unwrap();
        assert_eq!(big_out[128], big_rhs[128]);
        big_lu
            .solve_into(big_rhs.as_ref(), big_out.as_mut())
            .unwrap();
        assert_eq!(big_out[128], big_rhs[128]);
        unit_chol
            .solve_mat_into(wide_rhs.as_ref(), wide_out.as_mut(), Par::Seq, ws)
            .unwrap();
        assert_eq!(wide_out[(1, 0)].to_bits(), 1);
        wide_out.as_mut().fill(f64::NAN);
        unit_lu
            .solve_mat_into(wide_rhs.as_ref(), wide_out.as_mut(), Par::Seq, ws)
            .unwrap();
        assert_eq!(wide_out[(1, 0)].to_bits(), 1);

        // Blocked LU factorization, solve_with_factor_into and owned solves.
        lu_work.as_mut().copy_from(lu_src.as_ref()).unwrap();
        let sign = Lu::factor_in_place(lu_work.as_mut(), &mut lu_perm, Par::Seq, ws).unwrap();
        Lu::solve_with_factor_into(
            lu_work.as_ref(),
            &lu_perm,
            rhs_blk.as_ref(),
            sol_blk.as_mut(),
        )
        .unwrap();
        acc += sign * sol_blk[0];
        Lu::solve_mat_with_factor_into(
            lu_work.as_ref(),
            &lu_perm,
            rhs_mat_blk.as_ref(),
            sol_mat_blk.as_mut(),
            Par::Seq,
            ws,
        )
        .unwrap();
        acc += sol_mat_blk[(0, 2)];
        assert_eq!(lu_owned.log_abs_det(), log_det);
        lu_owned
            .solve_into(rhs_blk.as_ref(), sol_blk.as_mut())
            .unwrap();
        acc += sol_blk[1];
        lu_owned
            .solve_mat_into(rhs_mat_blk.as_ref(), sol_mat_blk.as_mut(), Par::Seq, ws)
            .unwrap();
        acc += sol_mat_blk[(0, 1)];
        eq_lu
            .solve_into(rhs_blk.as_ref(), sol_blk.as_mut())
            .unwrap();
        acc += sol_blk[3];

        // SmallQr zero-alloc solve_ls_into + solve_ls_mat_into + solve_ls_into_from_factor.
        SmallQr::solve_ls_into(
            qr_a.as_ref(),
            qr_b.as_ref(),
            SmallQr::DEFAULT_RANK_TOL,
            qr_out.as_mut(),
            ws,
        )
        .unwrap();
        acc += qr_out[0];
        SmallQr::solve_ls_mat_into(
            qr_a.as_ref(),
            qr_b_mat.as_ref(),
            SmallQr::DEFAULT_RANK_TOL,
            qr_out_mat.as_mut(),
            ws,
        )
        .unwrap();
        acc += qr_out_mat[(0, 1)];
        small_qr_owned
            .solve_ls_into_from_factor(qr_b.as_ref(), qr_out.as_mut(), ws)
            .unwrap();
        acc += qr_out[1];

        // ColPivQr zero-alloc solve_ls_into, solve_ls_mat_into, xtx_pinv_into, hat_diag_into,
        // solve_xtx_inv_bilinear_with_ws, and solve_x_xtx_inv_contrasts_with_ws.
        colpiv_qr
            .solve_ls_into(qr_b.as_ref(), qr_out.as_mut(), ws)
            .unwrap();
        acc += qr_out[0];
        colpiv_qr
            .solve_ls_mat_into(qr_b_mat.as_ref(), qr_out_mat.as_mut(), Par::Seq, ws)
            .unwrap();
        acc += qr_out_mat[(0, 0)];
        // Nearly consistent RHS trigger exact residual accumulation and refinement.
        colpiv_qr
            .solve_ls_into(consistent.as_ref(), qr_out.as_mut(), ws)
            .unwrap();
        acc += qr_out[0];
        colpiv_qr
            .solve_ls_mat_into(consistent_mat.as_ref(), qr_out_mat.as_mut(), Par::Seq, ws)
            .unwrap();
        acc += qr_out_mat[(0, 0)];
        colpiv_qr
            .xtx_pinv_into(qr_pinv_out.as_mut(), Par::Seq, ws)
            .unwrap();
        acc += qr_pinv_out[(0, 0)];
        colpiv_qr
            .hat_diag_into(&mut qr_hat_out, Par::Seq, ws)
            .unwrap();
        acc += qr_hat_out[0];
        acc += colpiv_qr
            .solve_xtx_inv_bilinear_with_ws(&qr_bil_l, &qr_bil_r, ws)
            .unwrap();
        colpiv_qr
            .solve_x_xtx_inv_contrasts_with_ws(
                qr_contrasts.as_ref(),
                qr_contrasts_out.as_mut(),
                Par::Seq,
                ws,
            )
            .unwrap();
        acc += qr_contrasts_out[(0, 0)];

        // WeightedMgsBasis zero-alloc in-place and out-of-place residual projection.
        mgs_y.copy_from_slice(qr_b.as_slice());
        mgs_basis.project_residual_in_place(&mut mgs_y).unwrap();
        mgs_basis
            .project_residual_into(qr_b.as_slice(), &mut mgs_out)
            .unwrap();
        assert_eq!(mgs_out[0].to_bits(), mgs_y[0].to_bits());
        acc += mgs_y[0] + mgs_out[0];

        // GivensQrState zero-alloc push_row + push_weighted_row + merge_in_place + solve_ls_into.
        givens_a.reset();
        givens_b.reset();
        for i in 0..m_qr {
            for (j, slot) in givens_row.iter_mut().enumerate() {
                *slot = qr_a[(i, j)];
            }
            if i < m_qr / 2 {
                givens_a.push_row(&givens_row, qr_b[i]).unwrap();
            } else {
                givens_b
                    .push_weighted_row(&givens_row, qr_b[i], 1.0)
                    .unwrap();
            }
        }
        givens_a.merge_in_place(&givens_b).unwrap();
        givens_a.solve_ls_into(1e-12, givens_sol.as_mut()).unwrap();
        acc += givens_sol[0];

        // Caller-owned upper-triangular Givens update, merge, and pow2 column scaling.
        tri_r_a.as_mut().fill(0.0);
        tri_r_b.as_mut().fill(0.0);
        givens_qr_update_row_in_place(tri_r_a.as_mut(), &tri_row, &mut tri_scratch).unwrap();
        givens_qr_update_row_in_place(tri_r_b.as_mut(), &tri_row, &mut tri_scratch).unwrap();
        scale_upper_col_pow2_in_place(tri_r_b.as_mut(), 0, 1).unwrap();
        givens_qr_merge_in_place(tri_r_a.as_mut(), tri_r_b.as_ref(), &mut tri_scratch).unwrap();
        acc += tri_r_a[(0, 0)];

        // UnpivotedQr factor_into + q_cols_into + apply_q_left_in_place + apply_q_transpose_left_in_place.
        let uqr =
            UnpivotedQr::factor_into(uqr_a.as_ref(), Par::Seq, &mut uqr_buf, &mut uqr_ws).unwrap();
        uqr.q_cols_into(4..14, uqr_q_slice.as_mut(), &mut uqr_q_ws)
            .unwrap();
        uqr.apply_q_left_in_place(uqr_rhs.as_mut(), &mut uqr_q_ws)
            .unwrap();
        uqr.apply_q_transpose_left_in_place(uqr_rhs.as_mut(), &mut uqr_q_ws)
            .unwrap();
        acc += uqr_q_slice[(0, 0)] + uqr_rhs[(0, 0)];

        // Row-packed lower Cholesky + packed triangular solves.
        packed_work.copy_from_slice(&packed_src);
        cholesky_packed_lower_in_place(packed_n, &mut packed_work).unwrap();
        for (i, slot) in packed_rhs.iter_mut().enumerate() {
            *slot = (i as f64 + 1.0) * 0.25;
        }
        trsv_packed_lower_in_place(packed_n, &packed_work, &mut packed_rhs).unwrap();
        trsv_packed_lower_t_in_place(packed_n, &packed_work, &mut packed_rhs).unwrap();
        acc += packed_rhs[0];

        // Kronecker, Khatri-Rao, and zero-alloc Smith doubling Lyapunov.
        kronecker_into(k_a.as_ref(), k_b.as_ref(), kron_out.as_mut()).unwrap();
        khatri_rao_into(k_a.as_ref(), k_b.as_ref(), kr_out.as_mut()).unwrap();
        solve_discrete_lyapunov_into(
            lyap_a.as_ref(),
            lyap_q.as_ref(),
            lyap_out.as_mut(),
            Par::Seq,
            ws,
        )
        .unwrap();
        acc += kron_out[(0, 0)] + kr_out[(0, 0)] + lyap_out[(0, 0)];
        solve_discrete_lyapunov_into(
            lyap_zero.as_ref(),
            lyap_eye.as_ref(),
            lyap_packed.as_mut(),
            Par::Seq,
            ws,
        )
        .unwrap();
        acc += lyap_packed[(64, 64)];

        // SymEig::nearest_psd_in_place (Cholesky SPD fast path + blocked EVD clip path).
        psd_spd_work
            .as_mut()
            .copy_from(psd_spd_src.as_ref())
            .unwrap();
        SymEig::nearest_psd_in_place(psd_spd_work.as_mut(), 1e-6, ws).unwrap();
        psd_indef_work
            .as_mut()
            .copy_from(psd_indef_src.as_ref())
            .unwrap();
        SymEig::nearest_psd_in_place(psd_indef_work.as_mut(), 1e-4, ws).unwrap();
        acc += psd_spd_work[(0, 1)] + psd_indef_work[(0, 0)];

        // ThinSvd zero-alloc solve_ls_into + solve_ls_mat_into + pinv_into.
        thin_svd
            .solve_ls_into(qr_b.as_ref(), None, svd_sol.as_mut(), ws)
            .unwrap();
        thin_svd
            .solve_ls_mat_into(qr_b_mat.as_ref(), None, svd_sol_mat.as_mut(), Par::Seq, ws)
            .unwrap();
        thin_svd
            .pinv_into(None, svd_pinv_out.as_mut(), Par::Seq, ws)
            .unwrap();
        acc += svd_sol[0] + svd_sol_mat[(0, 0)] + svd_pinv_out[(0, 0)];
        wide_svd
            .solve_ls_into(wide_b.as_ref(), Some(0.), wide_sol.as_mut(), ws)
            .unwrap();
        wide_svd
            .pinv_into(Some(0.), wide_pinv.as_mut(), Par::Seq, ws)
            .unwrap();
        acc += wide_sol[1] + wide_pinv[(0, 0)] * 1e308;
        narrow_svd
            .solve_ls_into(narrow_b.as_ref(), None, narrow_sol.as_mut(), ws)
            .unwrap();
        assert_eq!(narrow_sol[0], p(-1000));

        acc
    };

    // Warm up the reusable Workspace once.
    let warm = run_all(&mut ws);
    assert!(warm.is_finite());
    let warmed_cap = ws.capacity_bytes();
    assert!(warmed_cap > 0);

    // Repeated hot iterations MUST perform strictly 0 allocs/reallocs/deallocs/bytes.
    let before = snapshot();
    let mut total = 0.0_f64;
    for _ in 0..ITERS {
        ws.reset();
        total += run_all(&mut ws);
    }
    let after = snapshot();

    assert!(total.is_finite());
    assert_eq!(ws.capacity_bytes(), warmed_cap);
    assert_eq!(
        after.allocs - before.allocs,
        0,
        "warmed dense hot loop performed unexpected heap allocations"
    );
    assert_eq!(
        after.reallocs - before.reallocs,
        0,
        "warmed dense hot loop performed unexpected reallocations"
    );
    assert_eq!(
        after.deallocs - before.deallocs,
        0,
        "warmed dense hot loop performed unexpected deallocations"
    );
    assert_eq!(after.bytes - before.bytes, 0);

    // Batch 2 dedicated zero-alloc checks with isolated workspaces (no shared scratch hiding).
    {
        // 1. SymEig::nearest_psd_with_rel_floor_in_place (both rel_floor == 0 and rel_floor > 0).
        let psd_n = 12;
        let psd_src = Mat::from_fn(psd_n, psd_n, |i, j| {
            if i == j {
                if i == 0 {
                    10.0
                } else if i == 1 {
                    -0.5
                } else {
                    1e-4
                }
            } else {
                0.02 * ((i + j) % 5) as f64
            }
        });
        let mut psd_work = psd_src.clone();
        let mut psd_ws = Workspace::new();
        SymEig::nearest_psd_with_rel_floor_in_place(psd_work.as_mut(), 1e-6, 0.05, &mut psd_ws)
            .unwrap();
        let psd_cap = psd_ws.capacity_bytes();

        // 2. Cholesky & EquilibratedCholesky solve_refined_into + Cholesky::row_quad_form_inv_into.
        let cn = 16;
        let chol_a = Mat::from_fn(cn, cn, |i, j| {
            if i == j {
                6.0 + (i % 4) as f64 * 0.25
            } else {
                0.05 / (1.0 + i.abs_diff(j) as f64)
            }
        });
        let chol = Cholesky::factor(chol_a.as_ref()).unwrap();
        let eq_chol = EquilibratedCholesky::factor(chol_a.as_ref()).unwrap();
        let chol_b = Col::from_fn(cn, |i| (i as f64 + 1.0) * 0.3 - 1.5);
        let mut chol_x = Col::zeros(cn);
        let mut ref_ws =
            Workspace::with_capacity_bytes(chol.solve_refined_workspace_bytes().unwrap()).unwrap();
        let mut eq_ref_ws =
            Workspace::with_capacity_bytes(eq_chol.solve_refined_workspace_bytes().unwrap())
                .unwrap();
        let ref_cap = ref_ws.capacity_bytes();
        let eq_ref_cap = eq_ref_ws.capacity_bytes();

        let qf_rows = 130;
        let qf_a = Mat::from_fn_row_major(qf_rows, cn, |i, j| ((i + j * 3) % 17) as f64 * 0.05);
        let mut qf_out = vec![0.0_f64; qf_rows];
        let mut qf_ws =
            Workspace::with_capacity_bytes(chol.row_quad_form_inv_workspace_bytes().unwrap())
                .unwrap();
        let qf_cap = qf_ws.capacity_bytes();

        // 3. SPD symmetric Toeplitz & Levinson-Durbin solvers.
        let tp = 24;
        let first_col: Vec<f64> = (0..=tp).map(|k| 0.7_f64.powi(k as i32)).collect();
        let t_rhs: Vec<f64> = (0..tp).map(|i| (i as f64 + 1.0) * 0.1 - 0.5).collect();
        let mut t_sol = vec![0.0_f64; tp];
        let mut t_refl = vec![0.0_f64; tp];
        let mut toep_ws =
            Workspace::with_capacity_bytes(symmetric_toeplitz_workspace_bytes(tp).unwrap())
                .unwrap();
        let mut durb_ws =
            Workspace::with_capacity_bytes(durbin_toeplitz_workspace_bytes(tp).unwrap()).unwrap();
        let toep_cap = toep_ws.capacity_bytes();
        let durb_cap = durb_ws.capacity_bytes();

        let before = snapshot();
        for _ in 0..ITERS {
            psd_work.as_mut().copy_from(psd_src.as_ref()).unwrap();
            SymEig::nearest_psd_with_rel_floor_in_place(psd_work.as_mut(), 1e-6, 0.0, &mut psd_ws)
                .unwrap();
            psd_work.as_mut().copy_from(psd_src.as_ref()).unwrap();
            SymEig::nearest_psd_with_rel_floor_in_place(psd_work.as_mut(), 1e-6, 0.05, &mut psd_ws)
                .unwrap();

            chol.solve_refined_into(
                chol_a.as_ref(),
                chol_b.as_ref(),
                chol_x.as_mut(),
                &mut ref_ws,
            )
            .unwrap();
            eq_chol
                .solve_refined_into(
                    chol_a.as_ref(),
                    chol_b.as_ref(),
                    chol_x.as_mut(),
                    &mut eq_ref_ws,
                )
                .unwrap();
            chol.row_quad_form_inv_into(qf_a.as_ref(), &mut qf_out, &mut qf_ws)
                .unwrap();

            solve_symmetric_toeplitz_into(&first_col[..tp], &t_rhs, &mut t_sol, &mut toep_ws)
                .unwrap();
            let e_some =
                durbin_toeplitz_into(&first_col, &mut t_sol, Some(&mut t_refl), &mut durb_ws)
                    .unwrap();
            let e_none = durbin_toeplitz_into(&first_col, &mut t_sol, None, &mut durb_ws).unwrap();
            assert!(e_some > 0.0 && e_some.to_bits() == e_none.to_bits());
        }
        assert_eq!(
            snapshot(),
            before,
            "Batch 2 dense routines performed unexpected heap allocations"
        );
        assert_eq!(psd_ws.capacity_bytes(), psd_cap);
        assert_eq!(ref_ws.capacity_bytes(), ref_cap);
        assert_eq!(eq_ref_ws.capacity_bytes(), eq_ref_cap);
        assert_eq!(qf_ws.capacity_bytes(), qf_cap);
        assert_eq!(toep_ws.capacity_bytes(), toep_cap);
        assert_eq!(durb_ws.capacity_bytes(), durb_cap);
    }

    // Verify zero-alloc reuse from Mat::zeros warm-up across PAR_GEMV_MIN / PARALLEL_SYMV_MIN
    // and tall QR-prereduced slab WY paths (both Seq and batched 4T).
    {
        let mut eig_buf = SymEigBuffer::default();
        let mut svd_buf = ThinSvdBuffer::default();
        let sym_cases: Vec<(usize, Mat<f64>, Mat<f64>)> = [260, 388]
            .into_iter()
            .map(|n_sym| {
                let zero_sym = Mat::zeros(n_sym, n_sym);
                let dense_sym = Mat::from_fn(n_sym, n_sym, |i, j| {
                    let lo = i.min(j);
                    let hi = i.max(j);
                    (((lo * 73 + hi * 19 + lo * hi * 5) % 1009) as f64 - 504.0) / 1024.0
                });
                (n_sym, zero_sym, dense_sym)
            })
            .collect();
        for (n_sym, zero_sym, dense_sym) in &sym_cases {
            let mut ws_sym = Workspace::new();
            SymEig::factor_into(zero_sym.as_ref(), Par::Seq, &mut eig_buf, &mut ws_sym).unwrap();
            let cap_sym = ws_sym.capacity_bytes();
            let before = snapshot();
            let f = SymEig::factor_into(dense_sym.as_ref(), Par::Seq, &mut eig_buf, &mut ws_sym)
                .unwrap();
            assert_eq!(snapshot(), before, "SymEig n={n_sym} Seq");
            assert_eq!(ws_sym.capacity_bytes(), cap_sym);
            assert!(f.eigenvalues().iter().all(|v| v.is_finite()));
        }

        for (m, n) in [(260, 260), (430, 260)] {
            let zero = Mat::zeros(m, n);
            let dense = Mat::from_fn(m, n, |i, j| {
                let x = ((i * 211 + j * 37 + i * j * 11) % 1013) as f64 / 4096.0;
                if i == j { x + 3.0 } else { x }
            });
            let mut ws_svd = Workspace::new();
            ThinSvd::factor_thin_into(zero.as_ref(), Par::Seq, &mut svd_buf, &mut ws_svd).unwrap();
            let cap_svd = ws_svd.capacity_bytes();
            let before = snapshot();
            let f = ThinSvd::factor_thin_into(dense.as_ref(), Par::Seq, &mut svd_buf, &mut ws_svd)
                .unwrap();
            assert_eq!(snapshot(), before, "ThinSvd {m}x{n} Seq");
            assert_eq!(ws_svd.capacity_bytes(), cap_svd);
            assert!(f.singular_values().iter().all(|v| v.is_finite()));
        }

        #[cfg(feature = "rayon")]
        Par::Threads(4)
            .with_batch(|batch| -> linearspan_core::Result<()> {
                for (n_sym, zero_sym, dense_sym) in &sym_cases {
                    let mut ws_sym = Workspace::new();
                    SymEig::factor_into(zero_sym.as_ref(), batch, &mut eig_buf, &mut ws_sym)?;
                    let cap_sym = ws_sym.capacity_bytes();
                    let before = snapshot();
                    let f =
                        SymEig::factor_into(dense_sym.as_ref(), batch, &mut eig_buf, &mut ws_sym)?;
                    assert_eq!(snapshot(), before, "SymEig n={n_sym} 4T");
                    assert_eq!(ws_sym.capacity_bytes(), cap_sym);
                    assert!(f.eigenvalues().iter().all(|v| v.is_finite()));
                }

                for (m, n) in [(260, 260), (430, 260)] {
                    let zero = Mat::zeros(m, n);
                    let dense = Mat::from_fn(m, n, |i, j| {
                        let x = ((i * 211 + j * 37 + i * j * 11) % 1013) as f64 / 4096.0;
                        if i == j { x + 3.0 } else { x }
                    });
                    let mut ws_svd = Workspace::new();
                    ThinSvd::factor_thin_into(zero.as_ref(), batch, &mut svd_buf, &mut ws_svd)?;
                    let cap_svd = ws_svd.capacity_bytes();
                    let before = snapshot();
                    let f = ThinSvd::factor_thin_into(
                        dense.as_ref(),
                        batch,
                        &mut svd_buf,
                        &mut ws_svd,
                    )?;
                    assert_eq!(snapshot(), before, "ThinSvd {m}x{n} 4T");
                    assert_eq!(ws_svd.capacity_bytes(), cap_svd);
                    assert!(f.singular_values().iter().all(|v| v.is_finite()));
                }
                Ok(())
            })
            .unwrap();
    }

    #[cfg(feature = "rayon")]
    {
        let (before, after, identical) = check_parallel_factor_batch().unwrap();
        assert_eq!(before, after, "warmed parallel batch allocated");
        assert!(identical, "batch output differs from sequential bits");
        check_wave3a_lookahead_dag_zero_alloc();
    }

    check_parallel_determinism();
    check_wave2_tsqr_merge_and_colpiv_q_zero_alloc();
    check_wave3b_values_only_zero_alloc();
    check_lu_fringe_and_wide_panel_zero_alloc();
    check_wave4_projector_and_small_qr_frame_zero_alloc();
    check_issue58_rand_and_chol_update_zero_alloc();
}

#[cfg(test)]
fn check_wave2_tsqr_merge_and_colpiv_q_zero_alloc() {
    const ITERS: usize = 6;

    // 1. Fixed-tree TSQR UnpivotedQr (m = 2100 >> n = 12) zero-alloc factor_into + first-call Q ops.
    {
        let (m, n) = (2_100, 12);
        let zero = Mat::zeros(m, n);
        let dense = Mat::from_fn(m, n, |i, j| {
            let v = (((i * 79 + j * 13 + i * j * 3) % 257) as f64 - 128.0) / 512.0;
            if i == j { v + 4.0 } else { v }
        });
        let mut buf = UnpivotedQrBuffer::new();
        let mut ws_factor = Workspace::new();
        // Warm up on all-zeros, then verify 0 heap allocs on dense and extreme-scale inputs!
        UnpivotedQr::factor_into(zero.as_ref(), Par::Seq, &mut buf, &mut ws_factor).unwrap();
        let cap_factor = ws_factor.capacity_bytes();

        let before = snapshot();
        for _ in 0..ITERS {
            let qr = UnpivotedQr::factor_into(dense.as_ref(), Par::Seq, &mut buf, &mut ws_factor)
                .unwrap();
            assert_eq!(qr.r_diag_abs().len(), n);
        }
        assert_eq!(
            snapshot(),
            before,
            "TSQR factor_into allocated after zero warm-up"
        );
        assert_eq!(ws_factor.capacity_bytes(), cap_factor);

        let qr_owned = UnpivotedQr::factor_with_par(dense.as_ref(), Par::Seq).unwrap();
        let mut q_slice = Mat::zeros(m, 6);
        let mut rhs = Mat::from_fn(m, 4, |i, j| ((i + 5 * j + 1) % 37) as f64 * 0.125);
        let mut ws_q =
            Workspace::with_capacity_bytes(qr_owned.q_cols_workspace_bytes(6).unwrap()).unwrap();
        let cap_q = ws_q.capacity_bytes();

        let before_q = snapshot();
        for _ in 0..ITERS {
            qr_owned
                .q_cols_into(3..9, q_slice.as_mut(), &mut ws_q)
                .unwrap();
            qr_owned
                .apply_q_left_in_place(rhs.as_mut(), &mut ws_q)
                .unwrap();
            qr_owned
                .apply_q_transpose_left_in_place(rhs.as_mut(), &mut ws_q)
                .unwrap();
        }
        assert_eq!(
            snapshot(),
            before_q,
            "TSQR first-call q_cols_into / apply_q_* allocated"
        );
        assert_eq!(ws_q.capacity_bytes(), cap_q);

        // 0-ULP 1T == 2T == 4T determinism on TSQR.
        let qr_2t = UnpivotedQr::factor_with_par(dense.as_ref(), Par::Threads(2)).unwrap();
        let qr_4t = UnpivotedQr::factor_with_par(dense.as_ref(), Par::Threads(4)).unwrap();
        for j in 0..n {
            for i in 0..n {
                assert_eq!(
                    qr_owned.r_factor()[(i, j)].to_bits(),
                    qr_2t.r_factor()[(i, j)].to_bits()
                );
                assert_eq!(
                    qr_owned.r_factor()[(i, j)].to_bits(),
                    qr_4t.r_factor()[(i, j)].to_bits()
                );
            }
        }
    }

    // 2. Blocked *tpqrt merge_triangular_qr_into & update_triangular_qr_panel_in_place
    //    across short (`48x40`, NB=32) and tall (`256x32`, `300x20`, `300x33`, NB=16) panels.
    for (m_p, n) in [(48, 40), (256, 32), (300, 20), (300, 33)] {
        let r1 = Mat::from_fn(n, n, |i, j| {
            if i <= j {
                (i + j + 1) as f64 * 0.1
            } else {
                0.0
            }
        });
        let r2 = Mat::from_fn(n, n, |i, j| {
            if i == j {
                2.5
            } else if i < j {
                ((i * 7 + j * 3) % 19) as f64 * 0.05
            } else {
                0.0
            }
        });
        let panel = Mat::from_fn(m_p, n, |i, j| (((i * 11 + j * 5) % 29) as f64 - 14.0) * 0.1);
        let mut r_out = Mat::zeros(n, n);
        let mut r_upd = r1.clone();
        let mut ws_merge =
            Workspace::with_capacity_bytes(triangular_qr_merge_workspace_bytes(n).unwrap())
                .unwrap();
        let mut ws_panel =
            Workspace::with_capacity_bytes(triangular_qr_panel_workspace_bytes(m_p, n).unwrap())
                .unwrap();
        let cap_m = ws_merge.capacity_bytes();
        let cap_p = ws_panel.capacity_bytes();

        let before = snapshot();
        for _ in 0..ITERS {
            merge_triangular_qr_into(r1.as_ref(), r2.as_ref(), r_out.as_mut(), &mut ws_merge)
                .unwrap();
            r_upd.as_mut().copy_from(r1.as_ref()).unwrap();
            update_triangular_qr_panel_in_place(r_upd.as_mut(), panel.as_ref(), &mut ws_panel)
                .unwrap();
        }
        assert_eq!(
            snapshot(),
            before,
            "tpqrt merge / panel update ({m_p}x{n}) allocated"
        );
        assert_eq!(ws_merge.capacity_bytes(), cap_m);
        assert_eq!(ws_panel.capacity_bytes(), cap_p);
    }

    // 3. ColPivQr compact-WY Q actions: first-call AND cached-reuse zero-alloc across single-panel
    //    neighboring widths (`k = 8, 12, 16, 24, 32, 33, 48`, incl. `2048x32x8`) and multi-panel
    //    (`k = 56, 64`).
    for (m, p, nrhs) in [
        (40, 8, 5),
        (40, 12, 5),
        (64, 16, 8),
        (64, 24, 8),
        (2048, 32, 8),
        (80, 33, 8),
        (80, 48, 8),
        (80, 56, 8),
        (96, 64, 8),
    ] {
        let a = Mat::from_fn(m, p, |i, j| {
            let v = (((i * 17 + j * 29 + 3) % 83) as f64 - 41.0) * 0.05;
            if i == j { v + 3.0 } else { v }
        });
        let qr = ColPivQr::factor_with_par(a.as_ref(), Par::Seq).unwrap();
        let mut q_out = Mat::zeros(m, 8);
        let rhs = Mat::from_fn(m, nrhs, |i, j| ((i + 3 * j + 1) % 23) as f64 * 0.25);
        let mut q_rhs = Mat::zeros(m, nrhs);
        let mut qt_rhs = Mat::zeros(m, nrhs);
        let mut ws_cp =
            Workspace::with_capacity_bytes(qr.q_cols_workspace_bytes(nrhs.max(8)).unwrap())
                .unwrap();
        let cap_cp = ws_cp.capacity_bytes();

        // Uncached very first call + repeated calls must perform strictly 0 heap allocations.
        let before = snapshot();
        for _ in 0..ITERS {
            qr.q_cols_into(2..10, q_out.as_mut(), &mut ws_cp).unwrap();
            qr.apply_q_left_into(rhs.as_ref(), q_rhs.as_mut(), &mut ws_cp)
                .unwrap();
            qr.apply_q_transpose_left_into(q_rhs.as_ref(), qt_rhs.as_mut(), &mut ws_cp)
                .unwrap();
        }
        assert_eq!(
            snapshot(),
            before,
            "ColPivQr {m}x{p}x{nrhs} first-call uncached q_cols_into / apply_q_*_into allocated"
        );
        assert_eq!(ws_cp.capacity_bytes(), cap_cp);

        // Warm up cached single-block `t_factors` via `q_cols(0..1)`, then verify cached reuse
        // path performs strictly 0 heap allocations as well.
        let _ = qr.q_cols(0..1).unwrap();
        let mut ws_cached =
            Workspace::with_capacity_bytes(qr.q_cols_workspace_bytes(nrhs.max(8)).unwrap())
                .unwrap();
        let cap_cached = ws_cached.capacity_bytes();
        let before_cached = snapshot();
        for _ in 0..ITERS {
            qr.q_cols_into(2..10, q_out.as_mut(), &mut ws_cached)
                .unwrap();
            qr.apply_q_left_into(rhs.as_ref(), q_rhs.as_mut(), &mut ws_cached)
                .unwrap();
            qr.apply_q_transpose_left_into(q_rhs.as_ref(), qt_rhs.as_mut(), &mut ws_cached)
                .unwrap();
        }
        assert_eq!(
            snapshot(),
            before_cached,
            "ColPivQr {m}x{p}x{nrhs} cached-reuse q_cols_into / apply_q_*_into allocated"
        );
        assert_eq!(ws_cached.capacity_bytes(), cap_cached);
    }
}

#[cfg(test)]
fn check_parallel_determinism() {
    let assert_mat_bits = |got: linearspan_core::MatRef<'_, f64>,
                           want: linearspan_core::MatRef<'_, f64>,
                           label: &str| {
        assert_eq!(got.shape(), want.shape(), "{label}: shape mismatch");
        for j in 0..got.ncols() {
            for i in 0..got.nrows() {
                assert_eq!(
                    got[(i, j)].to_bits(),
                    want[(i, j)].to_bits(),
                    "{label}: Par::Seq vs Par::Threads(4) bit mismatch at ({i}, {j})"
                );
            }
        }
    };

    // 1. ColPivQr pivoted fallback: tiny/dependent leading columns force column pivoting.
    {
        let (m, p) = (140, 68);
        let a_piv = Mat::from_fn(m, p, |i, j| {
            if j == 0 || j == 1 {
                1e-13 * (i as f64 + 1.0)
            } else {
                let scale = 1.0 + ((p - j) % 7) as f64 * 0.5;
                scale * ((((i * 17 + j * 31 + 5) % 97) as f64 - 48.0) / 64.0)
                    + if i == j { 2.5 } else { 0.0 }
            }
        });
        let b_piv = Col::from_fn(m, |i| ((i * 7 + 3) % 23) as f64 * 0.25 - 2.0);
        let mut ws_seq = Workspace::new();
        let mut ws_par = Workspace::new();
        let mut buf_seq = ColPivQrBuffer::default();
        let mut buf_par = ColPivQrBuffer::default();
        let q_seq =
            ColPivQr::factor_into(a_piv.as_ref(), None, Par::Seq, &mut buf_seq, &mut ws_seq)
                .unwrap();
        let q_par = ColPivQr::factor_into(
            a_piv.as_ref(),
            None,
            Par::Threads(4),
            &mut buf_par,
            &mut ws_par,
        )
        .unwrap();
        let identity_perm: Vec<usize> = (0..p).collect();
        assert_ne!(
            q_seq.pivot_order(),
            identity_perm.as_slice(),
            "ColPivQr fixture must exercise pivoted fallback"
        );
        assert_eq!(q_par.rank(), q_seq.rank());
        assert_eq!(q_par.pivot_order(), q_seq.pivot_order());
        assert_mat_bits(q_par.r_factor(), q_seq.r_factor(), "ColPivQr pivoted R");
        let mut x_seq = Col::zeros(p);
        let mut x_par = Col::zeros(p);
        q_seq
            .solve_ls_into(b_piv.as_ref(), x_seq.as_mut(), &mut ws_seq)
            .unwrap();
        q_par
            .solve_ls_into(b_piv.as_ref(), x_par.as_mut(), &mut ws_par)
            .unwrap();
        assert_eq!(
            x_par
                .as_slice()
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>(),
            x_seq
                .as_slice()
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>(),
            "ColPivQr pivoted solve_ls_into bit mismatch"
        );
    }

    // 2. UnpivotedQr (multi-block NB = 48 + parallel trailing column updates).
    {
        let (m, n) = (192, 72);
        let a_uqr = Mat::from_fn(m, n, |i, j| {
            if i == j {
                3.25
            } else {
                (((i * 23 + j * 13 + 7) % 89) as f64 - 44.0) / 128.0
            }
        });
        let mut ws_seq = Workspace::new();
        let mut ws_par = Workspace::new();
        let mut buf_seq = UnpivotedQrBuffer::new();
        let mut buf_par = UnpivotedQrBuffer::new();
        let u_seq =
            UnpivotedQr::factor_into(a_uqr.as_ref(), Par::Seq, &mut buf_seq, &mut ws_seq).unwrap();
        let u_par =
            UnpivotedQr::factor_into(a_uqr.as_ref(), Par::Threads(4), &mut buf_par, &mut ws_par)
                .unwrap();
        assert_mat_bits(u_par.r_factor(), u_seq.r_factor(), "UnpivotedQr R");
        assert_eq!(
            u_par
                .r_diag_abs()
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>(),
            u_seq
                .r_diag_abs()
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>(),
            "UnpivotedQr r_diag_abs bit mismatch"
        );
        let mut q_seq = Mat::zeros(m, 16);
        let mut q_par = Mat::zeros(m, 16);
        u_seq
            .q_cols_into(0..16, q_seq.as_mut(), &mut ws_seq)
            .unwrap();
        u_par
            .q_cols_into(0..16, q_par.as_mut(), &mut ws_par)
            .unwrap();
        assert_mat_bits(q_par.as_ref(), q_seq.as_ref(), "UnpivotedQr q_cols");
    }

    // 3. GenSymEig (symmetric A, SPD B).
    {
        let n = 64;
        let a_sym = Mat::from_fn(n, n, |i, j| {
            let lo = i.min(j);
            let hi = i.max(j);
            (((lo * 37 + hi * 17 + 3) % 101) as f64 - 50.0) / 64.0
        });
        let b_spd = Mat::from_fn(n, n, |i, j| {
            if i == j {
                8.0 + (i % 5) as f64 * 0.25
            } else {
                let lo = i.min(j);
                let hi = i.max(j);
                (((lo * 19 + hi * 11 + 1) % 29) as f64 - 14.0) / 256.0
            }
        });
        let g_seq = GenSymEig::factor_with_par(a_sym.as_ref(), b_spd.as_ref(), Par::Seq).unwrap();
        let g_par =
            GenSymEig::factor_with_par(a_sym.as_ref(), b_spd.as_ref(), Par::Threads(4)).unwrap();
        assert_eq!(
            g_par
                .eigenvalues()
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>(),
            g_seq
                .eigenvalues()
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>(),
            "GenSymEig eigenvalues bit mismatch"
        );
        assert_mat_bits(
            g_par.eigenvectors(),
            g_seq.eigenvectors(),
            "GenSymEig eigenvectors",
        );
    }

    // 4. solve_discrete_lyapunov_into (64x64 stable A, SPD Q).
    {
        let n = 64;
        let a = Mat::from_fn(n, n, |i, j| {
            if i == j {
                0.4 + (i % 4) as f64 * 0.03
            } else {
                (((i * 11 + j * 7 + 1) % 17) as f64 - 8.0) / (16.0 * n as f64)
            }
        });
        let q = Mat::from_fn(n, n, |i, j| {
            if i == j {
                4.0
            } else {
                let lo = i.min(j);
                let hi = i.max(j);
                (((lo * 13 + hi * 5) % 23) as f64 - 11.0) / 128.0
            }
        });
        let mut out_seq = Mat::zeros(n, n);
        let mut out_par = Mat::zeros(n, n);
        let mut ws_seq = Workspace::new();
        let mut ws_par = Workspace::new();
        solve_discrete_lyapunov_into(
            a.as_ref(),
            q.as_ref(),
            out_seq.as_mut(),
            Par::Seq,
            &mut ws_seq,
        )
        .unwrap();
        solve_discrete_lyapunov_into(
            a.as_ref(),
            q.as_ref(),
            out_par.as_mut(),
            Par::Threads(4),
            &mut ws_par,
        )
        .unwrap();
        assert_mat_bits(
            out_par.as_ref(),
            out_seq.as_ref(),
            "solve_discrete_lyapunov_into",
        );
    }

    // 5. Mat::try_from_fn_with_par (including signed zero preservation).
    {
        let (m, n) = (129, 65);
        let init = |i: usize, j: usize| {
            if i == 7 && j == 13 {
                -0.0
            } else {
                ((i * 19 + j * 37 + 1) % 251) as f64 / 32.0 - 4.0
            }
        };
        let m_seq = Mat::try_from_fn_with_par(m, n, Par::Seq, init).unwrap();
        let m_par = Mat::try_from_fn_with_par(m, n, Par::Threads(4), init).unwrap();
        assert_mat_bits(m_par.as_ref(), m_seq.as_ref(), "Mat::try_from_fn_with_par");
    }
}

#[cfg(feature = "rayon")]
fn check_parallel_factor_batch() -> linearspan_core::Result<(AllocSnapshot, AllocSnapshot, bool)> {
    let n = 257;
    let a = Mat::from_fn(n, n, |i, j| {
        if i == j {
            4.0
        } else {
            ((i.min(j) * 41 + i.max(j) * 11 + i * j) % 997) as f64 / 131_072.
        }
    });
    let mut ws = Workspace::new();
    let mut qr = ColPivQrBuffer::default();
    let mut eig = SymEigBuffer::default();
    let mut svd = ThinSvdBuffer::default();
    // Exercise the shared Cholesky panel pack and its short final strip
    // without increasing the cost of every other decomposition here.
    let panel_n = 389;
    let panel_input = Mat::from_fn(panel_n, panel_n, |i, j| {
        if i == j {
            4.
        } else {
            ((i * j + i + j) % 127) as f64 / 65_536.
        }
    });
    let mut panel_factor = Mat::zeros(panel_n, panel_n);
    // Leave enough columns for an early next panel and a short tail.
    // The row shift forces parallel swap replay on both sides.
    let pivot_n = 9 * 48 + 1;
    let permuted = Mat::from_fn(pivot_n, pivot_n, |i, j| {
        let r = (i + pivot_n / 2) % pivot_n;
        if r == j {
            4.
        } else {
            ((r * j + r + j) % 127) as f64 / 65_536.
        }
    });
    let mut lu_work = Mat::zeros(pivot_n, pivot_n);
    let mut work = Mat::zeros(n, n);
    let rhs = Mat::from_fn(n, 1, |i, _| (i % 17) as f64);
    let mut fit = Mat::zeros(n, 1);
    let mut perm = vec![0; pivot_n];

    // Store bit patterns rather than comparing floating-point values so
    // that a change in signed zeros also fails the determinism check.
    let mut run =
        |p: linearspan_core::Execution<'_>, bits: &mut Vec<u64>| -> linearspan_core::Result<()> {
            bits.clear();
            let mut save = |m: linearspan_core::MatRef<'_, f64>| {
                for j in 0..m.ncols() {
                    for i in 0..m.nrows() {
                        bits.push(m[(i, j)].to_bits());
                    }
                }
            };
            let src = a.as_ref();
            work.as_mut().copy_from(src)?;
            Cholesky::factor_in_place(work.as_mut(), p, &mut ws)?;
            save(work.as_ref());
            panel_factor.as_mut().copy_from(panel_input.as_ref())?;
            Cholesky::factor_in_place(panel_factor.as_mut(), p, &mut ws)?;
            save(panel_factor.as_ref());
            lu_work.as_mut().copy_from(permuted.as_ref())?;
            Lu::factor_in_place(lu_work.as_mut(), &mut perm, p, &mut ws)?;
            save(lu_work.as_ref());
            let q = ColPivQr::factor_into(src, None, p, &mut qr, &mut ws)?;
            save(q.r_factor());
            let e = SymEig::factor_into(src, p, &mut eig, &mut ws)?;
            save(e.eigenvectors());
            let s = ThinSvd::factor_thin_into(src, p, &mut svd, &mut ws)?;
            save(s.u());
            save(s.v());
            bits.extend(perm.iter().map(|&i| i as u64));
            bits.extend(e.eigenvalues().iter().map(|x| x.to_bits()));
            bits.extend(s.singular_values().iter().map(|x| x.to_bits()));
            ThinSvd::solve_ls_refined_into(
                src,
                rhs.as_ref(),
                None,
                fit.as_mut(),
                p,
                &mut svd,
                &mut ws,
            )?;
            bits.extend((0..n).map(|i| fit[(i, 0)].to_bits()));
            Ok(())
        };
    let mut expected = Vec::new();
    run(Par::Seq.into(), &mut expected)?;
    let mut actual = Vec::with_capacity(expected.len());
    let (before, after) = Par::Threads(4).with_batch(|batch| -> linearspan_core::Result<_> {
        run(batch, &mut actual)?;
        let before = snapshot();
        run(batch, &mut actual)?;
        Ok((before, snapshot()))
    })?;
    Ok((before, after, actual == expected))
}

#[cfg(test)]
#[cfg(feature = "rayon")]
fn check_wave3a_lookahead_dag_zero_alloc() {
    let n = 531; // 11 panels + fringe: exercises multi-panel look-ahead ring, CoopQueue, and deferred LU swaps!
    let chol_src = Mat::from_fn(n, n, |i, j| {
        if i == j {
            3.25 + (i % 7) as f64 * 0.05
        } else {
            let lo = i.min(j);
            let hi = i.max(j);
            (((lo * 37 + hi * 19 + 5) % 127) as f64 - 63.0) / 2_048.0
        }
    });
    let lu_src = Mat::from_fn(n, n, |i, j| {
        let target_r = (j * 5 + n / 3 + 7) % n;
        let base = (((i * 23 + j * 13 + 3) % 97) as f64 - 48.0) / 1_024.0;
        if i == target_r { base + 5.5 } else { base }
    });

    let mut chol_seq = chol_src.clone();
    let mut lu_seq = lu_src.clone();
    let mut perm_seq = vec![0_usize; n];
    let mut ws_seq = Workspace::new();
    Cholesky::factor_in_place(chol_seq.as_mut(), Par::Seq, &mut ws_seq).unwrap();
    let sign_seq =
        Lu::factor_in_place(lu_seq.as_mut(), &mut perm_seq, Par::Seq, &mut ws_seq).unwrap();

    for par in [Par::Threads(4), Par::Threads(8)] {
        let mut chol_work = Mat::zeros(n, n);
        let mut lu_work = Mat::zeros(n, n);
        let mut perm = vec![0_usize; n];
        let mut ws_chol = Workspace::new();
        let mut ws_lu = Workspace::new();

        par.with_batch(|batch| -> linearspan_core::Result<()> {
            // Warm up once inside the thread pool batch.
            chol_work.as_mut().copy_from(chol_src.as_ref())?;
            Cholesky::factor_in_place(chol_work.as_mut(), batch, &mut ws_chol)?;
            lu_work.as_mut().copy_from(lu_src.as_ref())?;
            Lu::factor_in_place(lu_work.as_mut(), &mut perm, batch, &mut ws_lu)?;

            let cap_chol = ws_chol.capacity_bytes();
            let cap_lu = ws_lu.capacity_bytes();

            let before = snapshot();
            for _ in 0..3 {
                ws_chol.reset();
                chol_work.as_mut().copy_from(chol_src.as_ref())?;
                Cholesky::factor_in_place(chol_work.as_mut(), batch, &mut ws_chol)?;

                ws_lu.reset();
                lu_work.as_mut().copy_from(lu_src.as_ref())?;
                let sign = Lu::factor_in_place(lu_work.as_mut(), &mut perm, batch, &mut ws_lu)?;
                assert_eq!(sign.to_bits(), sign_seq.to_bits());
            }
            let after = snapshot();
            assert_eq!(
                after, before,
                "Wave 3a look-ahead DAG allocated during warmed {par:?} factor_in_place"
            );
            assert_eq!(ws_chol.capacity_bytes(), cap_chol);
            assert_eq!(ws_lu.capacity_bytes(), cap_lu);
            Ok(())
        })
        .unwrap();

        assert_eq!(perm, perm_seq);
        for j in 0..n {
            for i in 0..n {
                assert_eq!(
                    chol_work[(i, j)].to_bits(),
                    chol_seq[(i, j)].to_bits(),
                    "Cholesky zero-alloc {par:?} bit mismatch at ({i}, {j})"
                );
                assert_eq!(
                    lu_work[(i, j)].to_bits(),
                    lu_seq[(i, j)].to_bits(),
                    "LU zero-alloc {par:?} bit mismatch at ({i}, {j})"
                );
            }
        }
    }
}

#[cfg(test)]
fn check_wave3b_values_only_zero_alloc() {
    // 1. SymEig::eigenvalues_only_into[_with_par]: 1-stage (N = 2, 33, 64) + 2-stage SBR (N = 520).
    for n in [2_usize, 33, 64, 520] {
        let zero = Mat::zeros(n, n);
        let dense = Mat::from_fn(n, n, |i, j| {
            let lo = i.min(j);
            let hi = i.max(j);
            let v = (((lo * 53 + hi * 17 + lo * hi * 3) % 997) as f64 - 498.0) / 512.0;
            if i == j { v + 2.0 } else { v }
        });
        let diag = Mat::from_fn(n, n, |i, j| if i == j { (i as f64) - 5.0 } else { 0.0 });
        let mut out = vec![0.0_f64; n];

        // First-call zero-alloc via eigenvalues_only_workspace_bytes.
        let bytes = SymEig::eigenvalues_only_workspace_bytes(n, Par::Seq).unwrap();
        let mut ws_sized = Workspace::with_capacity_bytes(bytes).unwrap();
        let cap_sized = ws_sized.capacity_bytes();
        let before = snapshot();
        for panel in [&dense, &diag, &zero] {
            SymEig::eigenvalues_only_into_with_par(
                panel.as_ref(),
                &mut out,
                Par::Seq,
                &mut ws_sized,
            )
            .unwrap();
        }
        if n <= 64 {
            // Below auto_factor_par threshold, eigenvalues_only_into is sequential & zero-alloc.
            SymEig::eigenvalues_only_into(dense.as_ref(), &mut out, &mut ws_sized).unwrap();
        }
        assert_eq!(
            snapshot(),
            before,
            "SymEig::eigenvalues_only_into_with_par first-call n={n} allocated"
        );
        assert_eq!(ws_sized.capacity_bytes(), cap_sized);

        // Mat::zeros warm-up -> dense -> diag -> zero with zero allocs.
        let mut ws_warm = Workspace::new();
        SymEig::eigenvalues_only_into_with_par(zero.as_ref(), &mut out, Par::Seq, &mut ws_warm)
            .unwrap();
        let cap_warm = ws_warm.capacity_bytes();
        let before_w = snapshot();
        for panel in [&dense, &diag, &zero] {
            SymEig::eigenvalues_only_into_with_par(
                panel.as_ref(),
                &mut out,
                Par::Seq,
                &mut ws_warm,
            )
            .unwrap();
        }
        assert_eq!(
            snapshot(),
            before_w,
            "SymEig::eigenvalues_only_into_with_par after zero warm-up n={n} allocated"
        );
        assert_eq!(ws_warm.capacity_bytes(), cap_warm);
    }

    // 2. ThinSvd::singular_values_only_into[_with_par]: short (32x17), 1-stage (97x67),
    //    2-stage SBR square (260x260), and tall QR pre-reduce + 2-stage SBR (420x260).
    for (m, n) in [(32_usize, 17_usize), (97, 67), (260, 260), (420, 260)] {
        let k = m.min(n);
        let zero = Mat::zeros(m, n);
        let dense = Mat::from_fn(m, n, |i, j| {
            let v = (((i * 71 + j * 29 + i * j * 7) % 1009) as f64 - 504.0) / 512.0;
            if i == j { v + 3.0 } else { v }
        });
        let mut out = vec![0.0_f64; k];

        // First-call zero-alloc via singular_values_only_workspace_bytes.
        let bytes = ThinSvd::singular_values_only_workspace_bytes(m, n, Par::Seq).unwrap();
        let mut ws_sized = Workspace::with_capacity_bytes(bytes).unwrap();
        let cap_sized = ws_sized.capacity_bytes();
        let before = snapshot();
        for panel in [&dense, &zero, &dense] {
            ThinSvd::singular_values_only_into_with_par(
                panel.as_ref(),
                &mut out,
                Par::Seq,
                &mut ws_sized,
            )
            .unwrap();
        }
        if k <= 67 {
            ThinSvd::singular_values_only_into(dense.as_ref(), &mut out, &mut ws_sized).unwrap();
        }
        assert_eq!(
            snapshot(),
            before,
            "ThinSvd::singular_values_only_into_with_par first-call {m}x{n} allocated"
        );
        assert_eq!(ws_sized.capacity_bytes(), cap_sized);

        // Mat::zeros warm-up -> dense -> zero with zero allocs.
        let mut ws_warm = Workspace::new();
        ThinSvd::singular_values_only_into_with_par(
            zero.as_ref(),
            &mut out,
            Par::Seq,
            &mut ws_warm,
        )
        .unwrap();
        let cap_warm = ws_warm.capacity_bytes();
        let before_w = snapshot();
        for panel in [&dense, &zero, &dense] {
            ThinSvd::singular_values_only_into_with_par(
                panel.as_ref(),
                &mut out,
                Par::Seq,
                &mut ws_warm,
            )
            .unwrap();
        }
        assert_eq!(
            snapshot(),
            before_w,
            "ThinSvd::singular_values_only_into_with_par after zero warm-up {m}x{n} allocated"
        );
        assert_eq!(ws_warm.capacity_bytes(), cap_warm);
    }

    // 3. Parallel batched zero-alloc + 0-ULP 1T == 4T parity on 2-stage SBR values-only paths.
    #[cfg(feature = "rayon")]
    {
        let n_sym = 520;
        let sym = Mat::from_fn(n_sym, n_sym, |i, j| {
            let lo = i.min(j);
            let hi = i.max(j);
            let v = (((lo * 37 + hi * 13 + 5) % 991) as f64 - 495.0) / 512.0;
            if i == j { v + 2.5 } else { v }
        });
        let ev_seq = SymEig::eigenvalues_only_with_par(sym.as_ref(), Par::Seq).unwrap();
        let mut ev_par = vec![0.0_f64; n_sym];
        let mut ws_sym = Workspace::new();
        Par::Threads(4)
            .with_batch(|batch| -> linearspan_core::Result<()> {
                SymEig::eigenvalues_only_into_with_par(
                    Mat::zeros(n_sym, n_sym).as_ref(),
                    &mut ev_par,
                    batch,
                    &mut ws_sym,
                )?;
                let cap = ws_sym.capacity_bytes();
                let before = snapshot();
                SymEig::eigenvalues_only_into_with_par(
                    sym.as_ref(),
                    &mut ev_par,
                    batch,
                    &mut ws_sym,
                )?;
                let after = snapshot();
                assert_eq!(
                    after, before,
                    "SymEig::eigenvalues_only_into_with_par 4T batch n={n_sym} allocated"
                );
                assert_eq!(ws_sym.capacity_bytes(), cap);
                Ok(())
            })
            .unwrap();
        for (idx, (&a, &b)) in ev_seq.iter().zip(&ev_par).enumerate() {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "SymEig values-only 1T vs 4T bit mismatch at {idx}"
            );
        }

        for (m, n) in [(260_usize, 260_usize), (420, 260)] {
            let mat = Mat::from_fn(m, n, |i, j| {
                let v = (((i * 43 + j * 19 + 7) % 977) as f64 - 488.0) / 512.0;
                if i == j { v + 3.0 } else { v }
            });
            let sv_seq = ThinSvd::singular_values_only_with_par(mat.as_ref(), Par::Seq).unwrap();
            let mut sv_par = vec![0.0_f64; m.min(n)];
            let mut ws_svd = Workspace::new();
            Par::Threads(4)
                .with_batch(|batch| -> linearspan_core::Result<()> {
                    ThinSvd::singular_values_only_into_with_par(
                        Mat::zeros(m, n).as_ref(),
                        &mut sv_par,
                        batch,
                        &mut ws_svd,
                    )?;
                    let cap = ws_svd.capacity_bytes();
                    let before = snapshot();
                    ThinSvd::singular_values_only_into_with_par(
                        mat.as_ref(),
                        &mut sv_par,
                        batch,
                        &mut ws_svd,
                    )?;
                    let after = snapshot();
                    assert_eq!(
                        after, before,
                        "ThinSvd::singular_values_only_into_with_par 4T batch {m}x{n} allocated"
                    );
                    assert_eq!(ws_svd.capacity_bytes(), cap);
                    Ok(())
                })
                .unwrap();
            for (idx, (&a, &b)) in sv_seq.iter().zip(&sv_par).enumerate() {
                assert_eq!(
                    a.to_bits(),
                    b.to_bits(),
                    "ThinSvd values-only 1T vs 4T bit mismatch at {m}x{n}[{idx}]"
                );
            }
        }
    }
}

#[cfg(test)]
fn check_lu_fringe_and_wide_panel_zero_alloc() {
    for n in [255_usize, 257, 773] {
        let src = Mat::from_fn(n, n, |i, j| {
            let target_r = (j * 7 + 17) % n;
            let base = (((i * 23 + j * 13 + 3) % 97) as f64 - 48.0) / 1_024.0;
            if i == target_r { base + 5.5 } else { base }
        });
        let rhs = Col::from_fn(n, |i| (((i * 17 + 3) % 31) as f64 - 15.0) / 16.0);
        let lu_owned = Lu::factor_with_par(src.as_ref(), Par::Seq).unwrap();

        let mut work = Mat::zeros(n, n);
        let mut perm = vec![0_usize; n];
        let mut out_seq = Col::zeros(n);
        let mut out_owned = Col::zeros(n);
        let mut ws = Workspace::new();

        // Warm up sequential in-place factor + solve.
        work.as_mut().copy_from(src.as_ref()).unwrap();
        let sign_seq = Lu::factor_in_place(work.as_mut(), &mut perm, Par::Seq, &mut ws).unwrap();
        Lu::solve_with_factor_into(work.as_ref(), &perm, rhs.as_ref(), out_seq.as_mut()).unwrap();
        lu_owned
            .solve_into(rhs.as_ref(), out_owned.as_mut())
            .unwrap();
        let cap_seq = ws.capacity_bytes();

        let before = snapshot();
        for _ in 0..3 {
            ws.reset();
            work.as_mut().copy_from(src.as_ref()).unwrap();
            let sign = Lu::factor_in_place(work.as_mut(), &mut perm, Par::Seq, &mut ws).unwrap();
            assert_eq!(sign.to_bits(), sign_seq.to_bits());
            Lu::solve_with_factor_into(work.as_ref(), &perm, rhs.as_ref(), out_seq.as_mut())
                .unwrap();
            lu_owned
                .solve_into(rhs.as_ref(), out_owned.as_mut())
                .unwrap();
        }
        assert_eq!(snapshot(), before, "Lu sequential hot loop n={n} allocated");
        assert_eq!(ws.capacity_bytes(), cap_seq);
        for i in 0..n {
            assert_eq!(out_seq[i].to_bits(), out_owned[i].to_bits());
        }

        #[cfg(feature = "rayon")]
        {
            let mut work_par = Mat::zeros(n, n);
            let mut perm_par = vec![0_usize; n];
            let mut out_par = Col::zeros(n);
            let mut ws_par = Workspace::new();
            Par::Threads(4)
                .with_batch(|batch| -> linearspan_core::Result<()> {
                    work_par.as_mut().copy_from(src.as_ref())?;
                    Lu::factor_in_place(work_par.as_mut(), &mut perm_par, batch, &mut ws_par)?;
                    let cap_par = ws_par.capacity_bytes();
                    let before_par = snapshot();
                    for _ in 0..2 {
                        ws_par.reset();
                        work_par.as_mut().copy_from(src.as_ref())?;
                        let sign = Lu::factor_in_place(
                            work_par.as_mut(),
                            &mut perm_par,
                            batch,
                            &mut ws_par,
                        )?;
                        assert_eq!(sign.to_bits(), sign_seq.to_bits());
                        Lu::solve_with_factor_into(
                            work_par.as_ref(),
                            &perm_par,
                            rhs.as_ref(),
                            out_par.as_mut(),
                        )?;
                    }
                    let after_par = snapshot();
                    assert_eq!(
                        after_par, before_par,
                        "Lu 4T batch hot loop n={n} allocated"
                    );
                    assert_eq!(ws_par.capacity_bytes(), cap_par);
                    Ok(())
                })
                .unwrap();
            assert_eq!(perm_par, perm);
            for i in 0..n {
                assert_eq!(out_par[i].to_bits(), out_seq[i].to_bits());
            }
        }
    }
}

#[cfg(test)]
fn check_wave4_projector_and_small_qr_frame_zero_alloc() {
    // 1. SmallQr::solve_ls_into_with_frame: ordinary (30x5), extreme-scale diag(1e300, 1e-300),
    //    and subnormal (f64::from_bits(1)) wide-scale 4x4 inside exact solve_ls_workspace_bytes
    //    and single-ws.scope() caller-borrowed slices with CountingAllocator == 0.
    {
        let (m, p) = (30_usize, 5_usize);
        let solve_bytes = SmallQr::solve_ls_workspace_bytes(m, p).unwrap();
        let total = Workspace::bytes_for::<f64>(m * p).unwrap()
            + Workspace::bytes_for::<f64>(m).unwrap()
            + Workspace::bytes_for::<f64>(p).unwrap()
            + solve_bytes;
        let mut ws = Workspace::with_capacity_bytes(total).unwrap();
        let cap = ws.capacity_bytes();

        let before = snapshot();
        for _ in 0..4 {
            let frame = ws.scope();
            let (a_buf, frame) = frame.try_alloc::<f64>(m * p).unwrap();
            let (b_buf, frame) = frame.try_alloc::<f64>(m).unwrap();
            let (out_buf, mut rem) = frame.try_alloc::<f64>(p).unwrap();
            for j in 0..p {
                for i in 0..m {
                    let t = (i as f64 - 15.0) / 15.0;
                    a_buf[j * m + i] = if j == 0 {
                        1.0
                    } else {
                        t.powi(j as i32) + 0.1 * ((i * (j + 2)) as f64).cos()
                    };
                }
            }
            for (i, slot) in b_buf.iter_mut().enumerate() {
                *slot = 1.5 + 0.3 * (i as f64) + ((i as f64) * 0.4).sin();
            }
            SmallQr::solve_ls_into_with_frame(
                MatRef::from_col_major_slice(a_buf, m, p).unwrap(),
                ColRef::from_slice(b_buf),
                SmallQr::DEFAULT_RANK_TOL,
                ColMut::from_slice_mut(out_buf),
                rem.reborrow(),
            )
            .unwrap();
            assert!(out_buf.iter().all(|v| v.is_finite()));
        }
        assert_eq!(
            snapshot(),
            before,
            "SmallQr::solve_ls_into_with_frame ordinary allocated"
        );
        assert_eq!(ws.capacity_bytes(), cap);

        // Extreme-scale diag(1e300, 1e-300).
        let a_ext = Mat::from_row_major_slice(&[1e300, 0.0, 0.0, 1e-300], 2, 2).unwrap();
        let b_ext = Col::from_slice(&[1e300, 1e-300]);
        let mut out_ext = Col::zeros(2);
        let mut ws_ext =
            Workspace::with_capacity_bytes(SmallQr::solve_ls_workspace_bytes(2, 2).unwrap())
                .unwrap();
        let before_ext = snapshot();
        for _ in 0..4 {
            SmallQr::solve_ls_into_with_frame(
                a_ext.as_ref(),
                b_ext.as_ref(),
                1e-12,
                out_ext.as_mut(),
                ws_ext.scope(),
            )
            .unwrap();
            assert_eq!(out_ext.as_slice(), &[1.0, 1.0]);
        }
        assert_eq!(
            snapshot(),
            before_ext,
            "SmallQr::solve_ls_into_with_frame diag(1e300, 1e-300) allocated"
        );

        // Subnormal (f64::from_bits(1)) wide-scale 4x4 exercising wide::scratch_len(4) > 0.
        let tiny = f64::from_bits(1);
        let h = linearspan_core::norm::scale_by_pow2_exp(1.0, 900);
        let a_sub = Mat::from_fn(4, 4, |i, j| match (i, j) {
            (0, 0) => h,
            (1, 0 | 1) => tiny,
            (2, 2) => 1.0,
            (3, 3) => 2.0,
            _ => 0.0,
        });
        let b_sub = Col::from_slice(&[h, 2.0 * tiny, 3.0, 4.0]);
        let mut out_sub = Col::zeros(4);
        let mut ws_sub =
            Workspace::with_capacity_bytes(SmallQr::solve_ls_workspace_bytes(4, 4).unwrap())
                .unwrap();
        let before_sub = snapshot();
        for _ in 0..4 {
            SmallQr::solve_ls_into_with_frame(
                a_sub.as_ref(),
                b_sub.as_ref(),
                0.0,
                out_sub.as_mut(),
                ws_sub.scope(),
            )
            .unwrap();
            assert_eq!(out_sub.as_slice(), &[1.0, 1.0, 3.0, 2.0]);
        }
        assert_eq!(
            snapshot(),
            before_sub,
            "SmallQr::solve_ls_into_with_frame subnormal 4x4 allocated"
        );
    }

    // 2. WeightedOrthogonalProjector::build_into / build_full_rank_into +
    //    WeightedOrthogonalProjectorView::{project_in_place_with_frame, project_mat_into_with_frame}
    //    across ColMajor & RowMajor, k in {0, 1, 4, 7, 8, 9, 37}, all indicator modes, and
    //    single-ws.scope() caller-borrowed slices with CountingAllocator == 0.
    let ids_compact: Vec<usize> = (0..96).map(|i| (i * 5 + 3) % 16).collect();
    let ids_sparse: Vec<usize> = (0..96)
        .map(|i| {
            if i == 0 {
                usize::MAX - 1
            } else {
                (i % 12) * 1_000_003
            }
        })
        .collect();
    let ids_csr: Vec<usize> = (0..620)
        .map(|i| if i < 20 { 280 + i } else { (i - 20) % 280 })
        .collect();

    let cases: [(&str, usize, usize, IndicatorSubspace<'_>); 5] = [
        ("none", 96, 0, IndicatorSubspace::None),
        ("constant", 96, 1, IndicatorSubspace::Constant),
        (
            "compact",
            96,
            16,
            IndicatorSubspace::Partition {
                block_ids: &ids_compact,
                num_blocks: 16,
            },
        ),
        (
            "sparse_max",
            96,
            usize::MAX,
            IndicatorSubspace::Partition {
                block_ids: &ids_sparse,
                num_blocks: usize::MAX,
            },
        ),
        (
            "csr",
            620,
            300,
            IndicatorSubspace::Partition {
                block_ids: &ids_csr,
                num_blocks: 300,
            },
        ),
    ];

    for (label, dim, num_blocks, ind) in cases {
        let weights: Vec<f64> = (0..dim).map(|i| 0.5 + 0.1 * (i % 9) as f64).collect();
        let ncols = 4_usize;
        for &k in &[0_usize, 1, 4, 7, 8, 9, 37] {
            let x_cm = Mat::from_fn(dim, k, |i, j| {
                (((i + 1) * (j + 2) * 11 + j * j * 5) as f64 * 0.19).sin()
                    + if i == j + 25 { 1.25 } else { 0.0 }
            });
            let x_rm = x_cm.to_row_major();
            let total = Workspace::bytes_for::<f64>(dim).unwrap()
                + Workspace::bytes_for::<f64>(dim * ncols).unwrap()
                + Workspace::bytes_for::<f64>(dim * ncols).unwrap()
                + WeightedOrthogonalProjector::build_workspace_bytes(dim, num_blocks, k).unwrap()
                + WeightedOrthogonalProjector::project_workspace_bytes(k)
                    .unwrap()
                    .max(
                        WeightedOrthogonalProjector::mat_project_workspace_bytes(dim, k, ncols)
                            .unwrap(),
                    );
            let mut ws = Workspace::with_capacity_bytes(total).unwrap();
            let cap = ws.capacity_bytes();

            for x_ref in [x_cm.as_ref(), x_rm.as_ref()] {
                let before = snapshot();
                {
                    let frame = ws.scope();
                    let (y_vec, frame) = frame.try_alloc::<f64>(dim).unwrap();
                    let (y_mat, frame) = frame.try_alloc::<f64>(dim * ncols).unwrap();
                    let (out_mat, frame) = frame.try_alloc::<f64>(dim * ncols).unwrap();
                    for (i, slot) in y_vec.iter_mut().enumerate() {
                        *slot = ((i * 13 + 7) as f64 * 0.21).cos();
                    }
                    for (idx, slot) in y_mat.iter_mut().enumerate() {
                        *slot = ((idx * 7 + 3) as f64 * 0.17).sin();
                    }
                    let (view, mut rem) = WeightedOrthogonalProjector::build_full_rank_into(
                        dim,
                        ind,
                        Some(&weights),
                        x_ref,
                        None,
                        frame,
                    )
                    .unwrap();
                    assert_eq!(view.basis_rank(), k);
                    view.project_in_place_with_frame(y_vec, rem.reborrow())
                        .unwrap();
                    view.project_mat_into_with_frame(
                        MatRef::from_col_major_slice(y_mat, dim, ncols).unwrap(),
                        MatMut::from_col_major_slice_mut(out_mat, dim, ncols).unwrap(),
                        rem.reborrow(),
                    )
                    .unwrap();
                    assert!(y_vec.iter().all(|v| v.is_finite()));
                    assert!(out_mat.iter().all(|v| v.is_finite()));
                }
                assert_eq!(
                    snapshot(),
                    before,
                    "WeightedOrthogonalProjector::build_full_rank_into + view apply allocated ({label}, k={k})"
                );
                assert_eq!(ws.capacity_bytes(), cap);

                let before_bi = snapshot();
                {
                    let (view, mut rem) = WeightedOrthogonalProjector::build_into(
                        dim,
                        ind,
                        None,
                        x_ref,
                        None,
                        ws.scope(),
                    )
                    .unwrap();
                    let (y_vec, mut r2) = rem.reborrow().try_alloc::<f64>(dim).unwrap();
                    y_vec.fill(1.25);
                    view.project_in_place_with_frame(y_vec, r2.reborrow())
                        .unwrap();
                }
                assert_eq!(
                    snapshot(),
                    before_bi,
                    "WeightedOrthogonalProjector::build_into allocated ({label}, k={k})"
                );
            }
        }
    }

    // 3. Wave 7 Track 2 zero-alloc coverage across odd/neighbor sizes (N = 31, 33, 63, 65, 127,
    //    129), packed Cholesky + TRSV, Cholesky::solve_refined_into, UnpivotedQrBuffer,
    //    ColPivQrBuffer on tall odd/neighbor designs (50000x19, 50000x21), and
    //    ColPivQr::apply_q_transpose_left_into on 2048x32x8.
    let neighbor_sizes: &[usize] = if cfg!(miri) {
        &[15, 17]
    } else {
        &[31, 33, 63, 65, 127, 129]
    };
    for &n in neighbor_sizes {
        // Cholesky::solve_refined_into (ColMajor + RowMajor) with strict-upper NaN poisoning.
        let a_cm = Mat::from_fn(n, n, |i, j| {
            if i < j {
                f64::NAN
            } else if i == j {
                (n as f64) * 0.5 + 4.0
            } else {
                (((i * 7 + j * 13 + 3) % 19) as f64 - 9.0) * 0.02
            }
        });
        let a_rm = a_cm.to_row_major();
        let rhs = Col::from_fn(n, |i| ((i * 5 + 1) % 17) as f64 * 0.125 - 0.5);
        let chol = Cholesky::factor(a_cm.as_ref()).unwrap();
        let mut ws_ref =
            Workspace::with_capacity_bytes(chol.solve_refined_workspace_bytes().unwrap()).unwrap();
        let cap_ref = ws_ref.capacity_bytes();
        let mut x_ref = Col::zeros(n);
        for view in [a_cm.as_ref(), a_rm.as_ref()] {
            let before = snapshot();
            for _ in 0..3 {
                chol.solve_refined_into(view, rhs.as_ref(), x_ref.as_mut(), &mut ws_ref)
                    .unwrap();
            }
            assert_eq!(
                snapshot(),
                before,
                "Cholesky::solve_refined_into allocated for n={n}"
            );
            assert_eq!(ws_ref.capacity_bytes(), cap_ref);
            assert!(x_ref.as_slice().iter().all(|v| v.is_finite()));
        }

        // Packed Cholesky + forward/backward packed TRSV.
        let plen = packed_lower_len(n).unwrap();
        let mut packed_src = vec![0.0_f64; plen];
        for i in 0..n {
            let off = i * (i + 1) / 2;
            for j in 0..=i {
                packed_src[off + j] = a_cm[(i, j)];
            }
        }
        let mut packed_work = packed_src.clone();
        let mut packed_x = rhs.as_slice().to_vec();
        let before_pk = snapshot();
        for _ in 0..3 {
            packed_work.copy_from_slice(&packed_src);
            packed_x.copy_from_slice(rhs.as_slice());
            cholesky_packed_lower_in_place(n, &mut packed_work).unwrap();
            trsv_packed_lower_in_place(n, &packed_work, &mut packed_x).unwrap();
            trsv_packed_lower_t_in_place(n, &packed_work, &mut packed_x).unwrap();
        }
        assert_eq!(
            snapshot(),
            before_pk,
            "packed Cholesky + TRSV allocated for n={n}"
        );
        assert!(packed_x.iter().all(|v| v.is_finite()));

        // UnpivotedQrBuffer::factor_into on odd/neighbor square matrices.
        let qr_a = Mat::from_fn(n, n, |i, j| {
            if i == j {
                3.0
            } else {
                (((i * 11 + j * 5 + 1) % 23) as f64 - 11.0) * 0.03
            }
        });
        let mut uqr_buf = UnpivotedQrBuffer::new();
        let mut uqr_ws = Workspace::new();
        UnpivotedQr::factor_into(qr_a.as_ref(), Par::Seq, &mut uqr_buf, &mut uqr_ws).unwrap();
        let before_uqr = snapshot();
        for _ in 0..3 {
            let f = UnpivotedQr::factor_into(qr_a.as_ref(), Par::Seq, &mut uqr_buf, &mut uqr_ws)
                .unwrap();
            assert_eq!(f.nrows(), n);
        }
        assert_eq!(
            snapshot(),
            before_uqr,
            "UnpivotedQr::factor_into allocated for n={n}"
        );
    }

    // ColPivQr::apply_q_transpose_left_into (`2048 x 32 x 8`) zero-alloc check.
    {
        let (m, k, nrhs) = if cfg!(miri) {
            (64, 16, 8)
        } else {
            (2048, 32, 8)
        };
        let a = Mat::from_fn(m, k, |i, j| {
            if i == j {
                4.0
            } else {
                (((i * 13 + j * 7 + 5) % 29) as f64 - 14.0) * 0.02
            }
        });
        let rhs = Mat::from_fn(m, nrhs, |i, j| (((i + 3 * j + 1) % 19) as f64 - 9.0) * 0.1);
        let mut out = Mat::zeros(m, nrhs);
        let qr = ColPivQr::factor(a.as_ref()).unwrap();
        let mut ws_qt =
            Workspace::with_capacity_bytes(qr.q_cols_workspace_bytes(nrhs).unwrap()).unwrap();
        // Warm cached compact-WY `T` once via `apply_q_transpose_left_into` (or pre-sized ws).
        qr.apply_q_transpose_left_into(rhs.as_ref(), out.as_mut(), &mut ws_qt)
            .unwrap();
        let cap_qt = ws_qt.capacity_bytes();
        let before = snapshot();
        for _ in 0..4 {
            qr.apply_q_transpose_left_into(rhs.as_ref(), out.as_mut(), &mut ws_qt)
                .unwrap();
        }
        assert_eq!(
            snapshot(),
            before,
            "ColPivQr::apply_q_transpose_left_into 2048x32x8 allocated"
        );
        assert_eq!(ws_qt.capacity_bytes(), cap_qt);
        assert!(
            out.as_ref()
                .as_storage_slice()
                .iter()
                .all(|v| v.is_finite())
        );
    }

    // Tall odd/neighbor ColPivQrBuffer (`50000 x 19` and `50000 x 21`, full-rank and late-col
    // rank-deficient) zero-alloc check.
    #[cfg(not(miri))]
    for p_tall in [19_usize, 21] {
        let m_tall = 50_000_usize;
        let full = Mat::from_fn(m_tall, p_tall, |i, j| {
            let x = (((i * 17 + j * 31 + 7) % 101) as f64 - 50.0) * 0.01;
            if i == j { x + 5.0 } else { x }
        });
        let mut late_def = full.clone();
        for i in 0..m_tall {
            late_def[(i, p_tall - 1)] = late_def[(i, 0)];
        }
        let mut buf = ColPivQrBuffer::new();
        let mut ws_tall = Workspace::new();
        // Warm buffer and workspace on both full-rank and late-column rank-deficient designs.
        ColPivQr::factor_into(full.as_ref(), None, Par::Seq, &mut buf, &mut ws_tall).unwrap();
        ColPivQr::factor_into(late_def.as_ref(), None, Par::Seq, &mut buf, &mut ws_tall).unwrap();
        let before = snapshot();
        let q1 =
            ColPivQr::factor_into(full.as_ref(), None, Par::Seq, &mut buf, &mut ws_tall).unwrap();
        assert_eq!(q1.rank(), p_tall);
        let q2 = ColPivQr::factor_into(late_def.as_ref(), None, Par::Seq, &mut buf, &mut ws_tall)
            .unwrap();
        assert_eq!(q2.rank(), p_tall - 1);
        assert_eq!(
            snapshot(),
            before,
            "ColPivQr::factor_into allocated for 50000x{p_tall}"
        );
    }
}

#[cfg(test)]
fn check_issue58_rand_and_chol_update_zero_alloc() {
    // 1. Cholesky rank-1 update & downdate (`cholesky_rank1_*_in_place` and
    //    `Cholesky::rank1_*_in_place`): pre-sized via `cholesky_rank1_workspace_bytes(n)` AND
    //    warmed via `alpha == 0.0` no-op, across ordinary + `1e±150` scales and ColMajor/RowMajor.
    let chol_sizes: &[usize] = if cfg!(miri) { &[1, 7] } else { &[1, 7, 16, 48] };
    for &n in chol_sizes {
        let base_a = Mat::from_fn(n, n, |i, j| {
            if i == j {
                (n as f64) * 0.5 + 4.0
            } else {
                let lo = i.min(j);
                let hi = i.max(j);
                (((lo * 11 + hi * 7 + 3) % 19) as f64 - 9.0) * 0.02
            }
        });
        let base_chol = Cholesky::factor(base_a.as_ref()).unwrap();
        let base_l = base_chol.lower_factor().to_owned();
        let base_x: Vec<f64> = (0..n)
            .map(|i| (((i * 13 + 5) % 17) as f64 - 8.0) * 0.05)
            .collect();

        for &scale in &[1.0_f64, 1.0e-150, 1.0e150] {
            let l_src_cm = Mat::from_fn(
                n,
                n,
                |i, j| {
                    if i >= j { base_l[(i, j)] * scale } else { 0.0 }
                },
            );
            let l_src_rm = l_src_cm.to_row_major();
            let x_scaled: Vec<f64> = base_x.iter().map(|&v| v * scale).collect();
            let x_col = Col::from_slice(&x_scaled);

            // (a) First-call zero-alloc via `cholesky_rank1_workspace_bytes(n)` for ColMajor & RowMajor.
            let needed = cholesky_rank1_workspace_bytes(n).unwrap();
            let mut ws_sized = Workspace::with_capacity_bytes(needed).unwrap();
            let cap_sized = ws_sized.capacity_bytes();
            let mut l_cm = l_src_cm.clone();
            let mut l_rm = l_src_rm.clone();

            let before = snapshot();
            for _ in 0..4 {
                l_cm.as_mut().copy_from(l_src_cm.as_ref()).unwrap();
                cholesky_rank1_update_in_place(l_cm.as_mut(), &x_scaled, 1.5, &mut ws_sized)
                    .unwrap();
                cholesky_rank1_downdate_in_place(l_cm.as_mut(), &x_scaled, 1.5, &mut ws_sized)
                    .unwrap();

                l_rm.as_mut().copy_from(l_src_rm.as_ref()).unwrap();
                cholesky_rank1_update_in_place(l_rm.as_mut(), &x_scaled, 1.5, &mut ws_sized)
                    .unwrap();
                cholesky_rank1_downdate_in_place(l_rm.as_mut(), &x_scaled, 1.5, &mut ws_sized)
                    .unwrap();
            }
            assert_eq!(
                snapshot(),
                before,
                "cholesky_rank1_*_in_place pre-sized allocated (n={n}, scale={scale:e})"
            );
            assert_eq!(ws_sized.capacity_bytes(), cap_sized);

            // (b) Warmed via `alpha == 0.0` no-op on a fresh `Workspace::new()`.
            let mut ws_noop = Workspace::new();
            l_cm.as_mut().copy_from(l_src_cm.as_ref()).unwrap();
            cholesky_rank1_update_in_place(l_cm.as_mut(), &x_scaled, 0.0, &mut ws_noop).unwrap();
            let cap_noop = ws_noop.capacity_bytes();
            assert!(cap_noop >= needed);

            let before_noop = snapshot();
            for _ in 0..4 {
                l_cm.as_mut().copy_from(l_src_cm.as_ref()).unwrap();
                cholesky_rank1_update_in_place(l_cm.as_mut(), &x_scaled, 0.75, &mut ws_noop)
                    .unwrap();
                cholesky_rank1_downdate_in_place(l_cm.as_mut(), &x_scaled, 0.75, &mut ws_noop)
                    .unwrap();
            }
            assert_eq!(
                snapshot(),
                before_noop,
                "cholesky_rank1_*_in_place after alpha==0 warm-up allocated (n={n}, scale={scale:e})"
            );
            assert_eq!(ws_noop.capacity_bytes(), cap_noop);

            // (c) `Cholesky::rank1_update_in_place` and `Cholesky::rank1_downdate_in_place`
            //     (ordinary scale, since `Cholesky::factor` squares `1e±150` -> `1e±300` which is
            //     also valid!).
            let a_scaled = Mat::from_fn(n, n, |i, j| base_a[(i, j)] * scale * scale);
            if let Ok(mut chol_obj) = Cholesky::factor(a_scaled.as_ref()) {
                let mut ws_obj = Workspace::new();
                chol_obj
                    .rank1_downdate_in_place(x_col.as_ref(), 0.0, &mut ws_obj)
                    .unwrap();
                let cap_obj = ws_obj.capacity_bytes();
                let before_obj = snapshot();
                for _ in 0..4 {
                    chol_obj
                        .rank1_update_in_place(x_col.as_ref(), 1.25, &mut ws_obj)
                        .unwrap();
                    chol_obj
                        .rank1_downdate_in_place(x_col.as_ref(), 1.25, &mut ws_obj)
                        .unwrap();
                }
                assert_eq!(
                    snapshot(),
                    before_obj,
                    "Cholesky::rank1_*_in_place allocated (n={n}, scale={scale:e})"
                );
                assert_eq!(ws_obj.capacity_bytes(), cap_obj);
            }
        }
    }

    // 2. `RandomizedSvd::factor_into`: warmed on `Mat::zeros`, then dense (tall, wide, and
    //    full-rank short-circuit), rank-deficient, and `1e±300` inputs under `Par::Seq` and
    //    `Par::Threads(2).with_batch(...)`.
    let svd_cases: &[(usize, usize, usize, usize, usize)] = if cfg!(miri) {
        &[(24, 14, 4, 4, 1), (14, 24, 4, 4, 1), (10, 8, 5, 5, 1)]
    } else {
        &[
            (96, 40, 8, 6, 2),
            (40, 96, 8, 6, 2),
            (64, 48, 6, 6, 0),
            (24, 20, 10, 12, 1), // ell == min_dim exact short-circuit
        ]
    };

    for &(m, n, rank, oversampling, n_power_iters) in svd_cases {
        let zero = Mat::zeros(m, n);
        let dense = Mat::from_fn(m, n, |i, j| {
            let v = (((i * 37 + j * 19 + i * j * 7) % 1013) as f64 - 506.0) / 512.0;
            if i == j { v + 3.0 } else { v }
        });
        let rank_def = Mat::from_fn(m, n, |i, j| {
            let a1 = ((i % 11) as f64 - 5.0) * 0.25;
            let b1 = ((j % 7) as f64 - 3.0) * 0.5;
            let a2 = ((i * 3 + 1) as f64 * 0.1).sin();
            let b2 = ((j * 5 + 2) as f64 * 0.1).cos();
            a1 * b1 + a2 * b2
        });
        let tiny = Mat::from_fn(m, n, |i, j| dense[(i, j)] * 1.0e-300);
        let huge = Mat::from_fn(m, n, |i, j| dense[(i, j)] * 1.0e300);
        let panels = [&dense, &rank_def, &tiny, &huge, &zero];

        // Sequential zero-alloc after `Mat::zeros` warm-up.
        let mut buf_seq = RandomizedSvdBuffer::new();
        let mut ws_seq = Workspace::new();
        RandomizedSvd::factor_into(
            zero.as_ref(),
            rank,
            oversampling,
            n_power_iters,
            42,
            Par::Seq,
            &mut buf_seq,
            &mut ws_seq,
        )
        .unwrap();
        let cap_seq = ws_seq.capacity_bytes();

        let before = snapshot();
        for panel in panels {
            let f = RandomizedSvd::factor_into(
                panel.as_ref(),
                rank,
                oversampling,
                n_power_iters,
                42,
                Par::Seq,
                &mut buf_seq,
                &mut ws_seq,
            )
            .unwrap();
            assert_eq!(f.rank(), rank);
            assert!(f.singular_values().iter().all(|v| v.is_finite()));
        }
        assert_eq!(
            snapshot(),
            before,
            "RandomizedSvd::factor_into Seq allocated ({m}x{n}, k={rank}, p={oversampling}, q={n_power_iters})"
        );
        assert_eq!(ws_seq.capacity_bytes(), cap_seq);

        // Parallel batched zero-alloc under `Par::Threads(2).with_batch(...)`.
        let mut buf_par = RandomizedSvdBuffer::new();
        let mut ws_par = Workspace::new();
        Par::Threads(2)
            .with_batch(|batch| -> linearspan_core::Result<()> {
                RandomizedSvd::factor_into(
                    zero.as_ref(),
                    rank,
                    oversampling,
                    n_power_iters,
                    42,
                    batch,
                    &mut buf_par,
                    &mut ws_par,
                )?;
                let cap_par = ws_par.capacity_bytes();
                let before_par = snapshot();
                for panel in panels {
                    let f = RandomizedSvd::factor_into(
                        panel.as_ref(),
                        rank,
                        oversampling,
                        n_power_iters,
                        42,
                        batch,
                        &mut buf_par,
                        &mut ws_par,
                    )?;
                    assert_eq!(f.rank(), rank);
                    assert!(f.singular_values().iter().all(|v| v.is_finite()));
                }
                assert_eq!(
                    snapshot(),
                    before_par,
                    "RandomizedSvd::factor_into Threads(2) batch allocated ({m}x{n}, k={rank}, p={oversampling}, q={n_power_iters})"
                );
                assert_eq!(ws_par.capacity_bytes(), cap_par);
                Ok(())
            })
            .unwrap();
    }

    // 3. `RandomizedSymEig::factor_into`: warmed on `Mat::zeros`, then symmetric, asymmetric,
    //    indefinite, and `1e±300` inputs under `Par::Seq` and `Par::Threads(2).with_batch(...)`.
    let eig_cases: &[(usize, usize, usize, usize)] = if cfg!(miri) {
        &[(20, 4, 4, 1), (10, 5, 6, 1)]
    } else {
        &[
            (80, 8, 8, 2),
            (64, 6, 6, 0),
            (20, 10, 12, 1), // ell == n exact short-circuit
        ]
    };

    for &(n, rank, oversampling, n_power_iters) in eig_cases {
        let zero = Mat::zeros(n, n);
        let sym_spd = Mat::from_fn(n, n, |i, j| {
            let lo = i.min(j);
            let hi = i.max(j);
            let v = (((lo * 41 + hi * 17 + 5) % 997) as f64 - 498.0) / 512.0;
            if i == j { v + 5.0 } else { v }
        });
        let asym = Mat::from_fn(n, n, |i, j| {
            let sym_part = sym_spd[(i, j)];
            let skew = if i < j {
                0.35
            } else if i > j {
                -0.35
            } else {
                0.0
            };
            sym_part + skew
        });
        let indef = Mat::from_fn(n, n, |i, j| {
            let lo = i.min(j);
            let hi = i.max(j);
            let v = (((lo * 29 + hi * 53 + 7) % 991) as f64 - 495.0) / 256.0;
            if i == j {
                if i % 2 == 0 { 4.0 + v } else { -4.0 - v }
            } else {
                v
            }
        });
        let tiny = Mat::from_fn(n, n, |i, j| indef[(i, j)] * 1.0e-300);
        let huge = Mat::from_fn(n, n, |i, j| indef[(i, j)] * 1.0e300);
        let panels = [&sym_spd, &asym, &indef, &tiny, &huge, &zero];

        // Sequential zero-alloc after `Mat::zeros` warm-up.
        let mut buf_seq = RandomizedSymEigBuffer::new();
        let mut ws_seq = Workspace::new();
        RandomizedSymEig::factor_into(
            zero.as_ref(),
            rank,
            oversampling,
            n_power_iters,
            77,
            Par::Seq,
            &mut buf_seq,
            &mut ws_seq,
        )
        .unwrap();
        let cap_seq = ws_seq.capacity_bytes();

        let before = snapshot();
        for panel in panels {
            let f = RandomizedSymEig::factor_into(
                panel.as_ref(),
                rank,
                oversampling,
                n_power_iters,
                77,
                Par::Seq,
                &mut buf_seq,
                &mut ws_seq,
            )
            .unwrap();
            assert_eq!(f.rank(), rank);
            assert!(f.eigenvalues().iter().all(|v| v.is_finite()));
        }
        assert_eq!(
            snapshot(),
            before,
            "RandomizedSymEig::factor_into Seq allocated (n={n}, k={rank}, p={oversampling}, q={n_power_iters})"
        );
        assert_eq!(ws_seq.capacity_bytes(), cap_seq);

        // Parallel batched zero-alloc under `Par::Threads(2).with_batch(...)`.
        let mut buf_par = RandomizedSymEigBuffer::new();
        let mut ws_par = Workspace::new();
        Par::Threads(2)
            .with_batch(|batch| -> linearspan_core::Result<()> {
                RandomizedSymEig::factor_into(
                    zero.as_ref(),
                    rank,
                    oversampling,
                    n_power_iters,
                    77,
                    batch,
                    &mut buf_par,
                    &mut ws_par,
                )?;
                let cap_par = ws_par.capacity_bytes();
                let before_par = snapshot();
                for panel in panels {
                    let f = RandomizedSymEig::factor_into(
                        panel.as_ref(),
                        rank,
                        oversampling,
                        n_power_iters,
                        77,
                        batch,
                        &mut buf_par,
                        &mut ws_par,
                    )?;
                    assert_eq!(f.rank(), rank);
                    assert!(f.eigenvalues().iter().all(|v| v.is_finite()));
                }
                assert_eq!(
                    snapshot(),
                    before_par,
                    "RandomizedSymEig::factor_into Threads(2) batch allocated (n={n}, k={rank}, p={oversampling}, q={n_power_iters})"
                );
                assert_eq!(ws_par.capacity_bytes(), cap_par);
                Ok(())
            })
            .unwrap();
    }
}
