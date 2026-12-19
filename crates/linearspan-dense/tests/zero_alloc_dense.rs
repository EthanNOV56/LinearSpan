//! Integration test proving strictly `0` heap allocations, reallocations, and deallocations
//! inside repeated `linearspan-dense` hot loops after `Workspace` warm-up, measured via a custom
//! `#[global_allocator]`.
//!
//! Run as a standalone test executable. The allocator counts all threads, so a
//! concurrent test harness could add channel allocations to a kernel measurement.

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering};

use linearspan_blas::gemm;
use linearspan_core::{Col, Mat, Par, Workspace};
use linearspan_dense::{
    Cholesky, ColPivQr, ColPivQrBuffer, EquilibratedCholesky, EquilibratedLu, GivensQrState, Lu,
    SmallQr, SymEig, SymEigBuffer, ThinSvd, ThinSvdBuffer, WeightedMgsBasis, khatri_rao_into,
    kronecker_into, solve_discrete_lyapunov_into,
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

    // 5. GivensQrState push_row + merge_in_place + solve_ls_into.
    let mut givens_a = GivensQrState::new(p_qr).unwrap();
    let mut givens_b = GivensQrState::new(p_qr).unwrap();
    let mut givens_row = vec![0.0_f64; p_qr];
    let mut givens_sol = Col::<f64>::zeros(p_qr);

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
        big_chol
            .solve_into(big_rhs.as_ref(), big_out.as_mut())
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

        // SmallQr zero-alloc solve_ls_into + solve_ls_into_from_factor.
        SmallQr::solve_ls_into(
            qr_a.as_ref(),
            qr_b.as_ref(),
            SmallQr::DEFAULT_RANK_TOL,
            qr_out.as_mut(),
            ws,
        )
        .unwrap();
        acc += qr_out[0];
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

        // WeightedMgsBasis zero-alloc in-place residual projection.
        mgs_y.copy_from_slice(qr_b.as_slice());
        mgs_basis.project_residual_in_place(&mut mgs_y).unwrap();
        acc += mgs_y[0];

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

    #[cfg(feature = "rayon")]
    {
        let (before, after, identical) = check_parallel_factor_batch().unwrap();
        assert_eq!(before, after, "warmed parallel batch allocated");
        assert!(identical, "batch output differs from sequential bits");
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
