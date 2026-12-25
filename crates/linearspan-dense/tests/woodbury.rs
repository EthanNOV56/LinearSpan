//! Comprehensive numerical, edge-case, fail-closed, Matrix Determinant Lemma, and zero-allocation
//! (`CountingAllocator == 0`) integration tests for [`linearspan_dense::LowRankWoodbury`].
//!
//! All sub-suites run sequentially from a single `#[test]` entry point so libtest spawns no
//! concurrent worker threads that could introduce channel allocations during `CountingAllocator`
//! hot-loop verification.

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering};

use linearspan_blas::{gemm, gemv};
use linearspan_core::{
    ColRef, Error, Mat, MatMut, MatRef, Par, Result, Workspace, frobenius_norm, l2_norm,
};
use linearspan_dense::{Cholesky, LowRankWoodbury};

struct CountingAllocator;

static ALLOC_CALLS: AtomicUsize = AtomicUsize::new(0);
static REALLOC_CALLS: AtomicUsize = AtomicUsize::new(0);
static DEALLOC_CALLS: AtomicUsize = AtomicUsize::new(0);
static ALLOC_BYTES: AtomicUsize = AtomicUsize::new(0);

#[global_allocator]
static GLOBAL_ALLOC: CountingAllocator = CountingAllocator;

#[allow(
    unsafe_code,
    reason = "GlobalAlloc implementation required to verify strictly 0 heap allocations in LowRankWoodbury solve hot loops."
)]
// SAFETY: Delegates every allocator operation directly to `std::alloc::System` while updating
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

fn check(cond: bool, msg: impl Into<String>) -> Result<()> {
    if cond {
        Ok(())
    } else {
        Err(Error::InvalidInput { detail: msg.into() })
    }
}

/// Deterministic splitmix64 PRNG producing repeatable finite values in `[-1.0, 1.0]`.
struct Rng(u64);

impl Rng {
    fn next_f64(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^= z >> 31;
        ((z >> 11) as f64) * (2.0 / ((1_u64 << 53) as f64)) - 1.0
    }

    fn mat(&mut self, nrows: usize, ncols: usize, scale: f64) -> Mat<f64> {
        Mat::from_fn(nrows, ncols, |_, _| self.next_f64() * scale)
    }

    fn spd(&mut self, r: usize, diag_shift: f64, scale: f64) -> Result<Mat<f64>> {
        let g = self.mat(r, r, scale);
        let mut m = gemm(g.as_ref(), g.as_ref().transpose(), Par::Seq)?;
        for i in 0..r {
            m[(i, i)] += diag_shift;
        }
        Ok(m)
    }
}

fn dense_low_rank_plus_diag(alpha: f64, b: MatRef<'_, f64>, diag: &[f64]) -> Result<Mat<f64>> {
    let n = diag.len();
    let mut h = if b.nrows() == 0 || alpha == 0.0 {
        Mat::zeros(n, n)
    } else {
        let btb = gemm(b.transpose(), b, Par::Seq)?;
        Mat::from_fn(n, n, |i, j| alpha * btb[(i, j)])
    };
    for (i, &di) in diag.iter().enumerate() {
        h[(i, i)] += di;
    }
    Ok(h)
}

fn dense_general(diag: &[f64], u: MatRef<'_, f64>, m: MatRef<'_, f64>) -> Result<Mat<f64>> {
    let n = diag.len();
    let mut h = if u.ncols() == 0 {
        Mat::zeros(n, n)
    } else {
        let um = gemm(u, m, Par::Seq)?;
        gemm(um.as_ref(), u.transpose(), Par::Seq)?
    };
    for (i, &di) in diag.iter().enumerate() {
        h[(i, i)] += di;
    }
    Ok(h)
}

fn rel_vec_err(got: &[f64], want: &[f64]) -> Result<f64> {
    check(got.len() == want.len(), "vector length mismatch")?;
    let diff: Vec<f64> = got.iter().zip(want).map(|(&a, &b)| a - b).collect();
    let denom = l2_norm(want);
    Ok(if denom == 0.0 {
        l2_norm(&diff)
    } else {
        l2_norm(&diff) / denom
    })
}

fn rel_mat_err(got: MatRef<'_, f64>, want: MatRef<'_, f64>) -> Result<f64> {
    check(got.shape() == want.shape(), "matrix shape mismatch")?;
    let diff = Mat::from_fn(got.nrows(), got.ncols(), |i, j| got[(i, j)] - want[(i, j)]);
    let denom = frobenius_norm(want)?;
    let num = frobenius_norm(diff.as_ref())?;
    Ok(if denom == 0.0 { num } else { num / denom })
}

fn check_zero_alloc_hot_loops() -> Result<()> {
    const ITERS: usize = 8;
    let mut rng = Rng(0x5eed_0035);

    let diag_mod: Vec<f64> = (0..96).map(|i| 1.0 + (i % 10) as f64).collect();
    let diag_hi: Vec<f64> = (0..96)
        .map(|i| 10.0_f64.powf(-4.0 + 8.0 * (i as f64) / 95.0))
        .collect();
    let diag_ext: Vec<f64> = (0..32).map(|i| 1e-220 * (1.0 + i as f64 * 0.25)).collect();

    let b12 = rng.mat(12, 96, 0.2);
    let b40 = rng.mat(40, 96, 0.15);
    let u16 = rng.mat(96, 16, 0.25);
    let m16 = rng.spd(16, 1.0, 0.4)?;
    let b_ext = rng.mat(6, 32, 1e-110);

    let factors = [
        (
            "empty_n0",
            LowRankWoodbury::factor_low_rank_plus_diag(1.0, Mat::zeros(4, 0).as_ref(), &[])?,
        ),
        (
            "diag_r0",
            LowRankWoodbury::factor_low_rank_plus_diag(2.0, Mat::zeros(0, 96).as_ref(), &diag_mod)?,
        ),
        (
            "diag_alpha0",
            LowRankWoodbury::factor_low_rank_plus_diag(0.0, b12.as_ref(), &diag_mod)?,
        ),
        (
            "cap_r12",
            LowRankWoodbury::factor_low_rank_plus_diag(1.5, b12.as_ref(), &diag_mod)?,
        ),
        (
            "cap_r40_blocked_trsm",
            LowRankWoodbury::factor_low_rank_plus_diag(0.8, b40.as_ref(), &diag_mod)?,
        ),
        (
            "qr_general_kappa_1e8",
            LowRankWoodbury::factor_general(&diag_hi, u16.as_ref(), m16.as_ref())?,
        ),
        (
            "qr_extreme_scale",
            LowRankWoodbury::factor_low_rank_plus_diag(1.0, b_ext.as_ref(), &diag_ext)?,
        ),
    ];

    for (label, factor) in &factors {
        let n = factor.dim();
        let rhs_src: Vec<f64> = (0..n).map(|i| ((i * 7 + 3) as f64 * 0.31).sin()).collect();
        let mut rhs_work = vec![0.0_f64; n];
        let mut ws_vec = Workspace::with_capacity_bytes(factor.workspace_bytes())?;

        // Even the VERY FIRST solve_in_place call on a pre-sized Workspace must allocate 0 bytes.
        for iter in 0..ITERS {
            rhs_work.copy_from_slice(&rhs_src);
            let before = snapshot();
            factor.solve_in_place(&mut rhs_work, &mut ws_vec)?;
            let after = snapshot();
            check(
                after == before,
                format!(
                    "CountingAllocator != 0 in solve_in_place ({label}, iter={iter}): {before:?} -> {after:?}"
                ),
            )?;
        }

        for ncols in [0_usize, 1, 2, 3, 4, 5, 6, 7, 16, 17] {
            let rhs_cm = Mat::from_fn(n, ncols, |i, j| ((i * 11 + j * 5 + 1) as f64).cos());
            let rhs_rm = rhs_cm.to_row_major();
            let mut out_cm = Mat::<f64>::zeros(n, ncols);
            let mut out_rm = Mat::<f64>::from_fn_row_major(n, ncols, |_, _| 0.0);
            let mut ws_mat =
                Workspace::with_capacity_bytes(factor.solve_mat_workspace_bytes(ncols)?)?;

            for iter in 0..ITERS {
                let before = snapshot();
                factor.solve_mat_into(rhs_cm.as_ref(), out_cm.as_mut(), &mut ws_mat)?;
                factor.solve_mat_into(rhs_rm.as_ref(), out_rm.as_mut(), &mut ws_mat)?;
                let after = snapshot();
                check(
                    after == before,
                    format!(
                        "CountingAllocator != 0 in solve_mat_into ({label}, ncols={ncols}, iter={iter}): {before:?} -> {after:?}"
                    ),
                )?;
            }
        }
    }
    Ok(())
}

fn check_validation_and_fail_closed_semantics() -> Result<()> {
    let diag = [2.0, 3.0, 4.0];
    let b = Mat::from_row_major_slice(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], 2, 3)?;
    let u = Mat::from_row_major_slice(&[1.0, 0.5, -1.0, 2.0, 0.25, -0.5], 3, 2)?;
    let m_spd = Mat::from_row_major_slice(&[3.0, 1.0, 1.0, 2.0], 2, 2)?;

    check(
        matches!(
            LowRankWoodbury::factor_low_rank_plus_diag(1.0, b.as_ref(), &[2.0, 3.0]),
            Err(Error::DimensionMismatch {
                expected: 3,
                actual: 2,
                ..
            })
        ),
        "expected DimensionMismatch on diag length",
    )?;
    check(
        matches!(
            LowRankWoodbury::factor_general(&[2.0, 3.0], u.as_ref(), m_spd.as_ref()),
            Err(Error::DimensionMismatch {
                expected: 2,
                actual: 3,
                ..
            })
        ),
        "expected DimensionMismatch on u.nrows",
    )?;
    let m_rect = Mat::zeros(2, 3);
    check(
        matches!(
            LowRankWoodbury::factor_general(&diag, u.as_ref(), m_rect.as_ref()),
            Err(Error::DimensionMismatch { .. })
        ),
        "expected DimensionMismatch on non-square m",
    )?;
    let m_3x3 = Mat::identity(3, 3);
    check(
        matches!(
            LowRankWoodbury::factor_general(&diag, u.as_ref(), m_3x3.as_ref()),
            Err(Error::DimensionMismatch {
                expected: 2,
                actual: 3,
                ..
            })
        ),
        "expected DimensionMismatch on m.nrows != u.ncols",
    )?;

    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        check(
            matches!(
                LowRankWoodbury::factor_low_rank_plus_diag(bad, b.as_ref(), &diag),
                Err(Error::NonFiniteInput { name, index: 0 }) if name == "alpha"
            ),
            "expected NonFiniteInput on alpha",
        )?;
        check(
            matches!(
                LowRankWoodbury::factor_low_rank_plus_diag(1.0, b.as_ref(), &[2.0, bad, 4.0]),
                Err(Error::NonFiniteInput { name, index: 1 }) if name == "diag"
            ),
            "expected NonFiniteInput on diag",
        )?;
        let mut b_bad = b.clone();
        b_bad[(1, 2)] = bad;
        check(
            matches!(
                LowRankWoodbury::factor_low_rank_plus_diag(0.0, b_bad.as_ref(), &diag),
                Err(Error::NonFiniteInput { name, .. }) if name == "b"
            ),
            "expected NonFiniteInput on b even when alpha == 0",
        )?;
        let mut u_bad = u.clone();
        u_bad[(2, 0)] = bad;
        check(
            matches!(
                LowRankWoodbury::factor_general(&diag, u_bad.as_ref(), m_spd.as_ref()),
                Err(Error::NonFiniteInput { name, .. }) if name == "u"
            ),
            "expected NonFiniteInput on u",
        )?;
        let mut m_bad = m_spd.clone();
        m_bad[(0, 1)] = bad;
        check(
            matches!(
                LowRankWoodbury::factor_general(&diag, u.as_ref(), m_bad.as_ref()),
                Err(Error::NonFiniteInput { name, .. }) if name == "m"
            ),
            "expected NonFiniteInput on upper-triangle m",
        )?;
    }

    for neg_alpha in [-1e-16, -0.5, -100.0] {
        check(
            matches!(
                LowRankWoodbury::factor_low_rank_plus_diag(neg_alpha, b.as_ref(), &diag),
                Err(Error::InvalidInput { .. })
            ),
            "expected InvalidInput on alpha < 0",
        )?;
    }

    for bad_d in [0.0, -0.0, -1e-12, -5.0] {
        check(
            matches!(
                LowRankWoodbury::factor_low_rank_plus_diag(1.0, b.as_ref(), &[2.0, bad_d, 4.0]),
                Err(Error::NotPositiveDefinite { pivot_index: 1, .. })
            ),
            "expected NotPositiveDefinite on d_i <= 0",
        )?;
        check(
            matches!(
                LowRankWoodbury::factor_general(&[bad_d, 3.0, 4.0], u.as_ref(), m_spd.as_ref()),
                Err(Error::NotPositiveDefinite { pivot_index: 0, .. })
            ),
            "expected NotPositiveDefinite on d_0 <= 0",
        )?;
    }
    let m_indef = Mat::from_row_major_slice(&[1.0, 2.0, 2.0, 1.0], 2, 2)?;
    check(
        matches!(
            LowRankWoodbury::factor_general(&diag, u.as_ref(), m_indef.as_ref()),
            Err(Error::NotPositiveDefinite { .. })
        ),
        "expected NotPositiveDefinite on indefinite m",
    )?;
    check(
        matches!(
            LowRankWoodbury::factor_general(&[], Mat::zeros(0, 2).as_ref(), m_indef.as_ref()),
            Err(Error::NotPositiveDefinite { .. })
        ),
        "expected NotPositiveDefinite on indefinite m when N == 0",
    )?;

    let wb = LowRankWoodbury::factor_general(&diag, u.as_ref(), m_spd.as_ref())?;
    let mut ws = Workspace::new();
    {
        let (poison, _) = ws.try_alloc::<f64>(16)?;
        poison.fill(f64::NAN);
    }

    check(
        matches!(
            wb.solve(&[1.0, 2.0]),
            Err(Error::DimensionMismatch {
                expected: 3,
                actual: 2,
                ..
            })
        ),
        "expected DimensionMismatch on solve",
    )?;
    check(
        matches!(
            wb.solve(&[1.0, f64::NAN, 3.0]),
            Err(Error::NonFiniteInput { index: 1, .. })
        ),
        "expected NonFiniteInput on solve",
    )?;

    let guard = [7.0, -8.0, 9.0];
    let mut rhs_guard = guard;
    check(
        matches!(
            wb.solve_in_place(&mut rhs_guard[..2], &mut ws),
            Err(Error::DimensionMismatch { .. })
        ),
        "expected DimensionMismatch on solve_in_place",
    )?;
    check(rhs_guard == guard, "rhs_guard modified on shape error")?;

    let mut rhs_nan = [1.0, f64::INFINITY, 3.0];
    check(
        matches!(
            wb.solve_in_place(&mut rhs_nan, &mut ws),
            Err(Error::NonFiniteInput { index: 1, .. })
        ),
        "expected NonFiniteInput on solve_in_place",
    )?;
    check(
        rhs_nan[0] == 1.0 && rhs_nan[2] == 3.0,
        "rhs_nan modified on finiteness error",
    )?;

    let mut out_nan = Mat::from_fn(3, 2, |_, _| f64::NAN);
    let rhs_ok = Mat::from_row_major_slice(&[1.0, 2.0, 3.0, -1.0, 0.5, 1.5], 3, 2)?;
    check(
        matches!(
            wb.solve_mat_into(Mat::zeros(2, 2).as_ref(), out_nan.as_mut(), &mut ws),
            Err(Error::DimensionMismatch { .. })
        ),
        "expected DimensionMismatch on solve_mat_into rhs rows",
    )?;
    check(
        matches!(
            wb.solve_mat_into(rhs_ok.as_ref(), Mat::zeros(3, 3).as_mut(), &mut ws),
            Err(Error::DimensionMismatch { .. })
        ),
        "expected DimensionMismatch on solve_mat_into out cols",
    )?;
    let mut out_preserve = Mat::from_fn(3, 2, |i, j| (i * 10 + j + 1) as f64);
    let out_before = out_preserve.clone();
    let mut rhs_bad_mat = rhs_ok.clone();
    rhs_bad_mat[(2, 1)] = f64::NAN;
    check(
        matches!(
            wb.solve_mat_into(rhs_bad_mat.as_ref(), out_preserve.as_mut(), &mut ws),
            Err(Error::NonFiniteInput { .. })
        ),
        "expected NonFiniteInput on solve_mat_into",
    )?;
    check(
        out_preserve == out_before,
        "out_preserve modified on NonFiniteInput",
    )?;

    wb.solve_mat_into(rhs_ok.as_ref(), out_nan.as_mut(), &mut ws)?;
    let expected_mat = wb.solve_mat(rhs_ok.as_ref())?;
    check(
        rel_mat_err(out_nan.as_ref(), expected_mat.as_ref())? <= 1e-15,
        "NaN-initialized out_nan not cleanly overwritten",
    )
}

fn check_edge_cases_and_strided_views() -> Result<()> {
    let mut ws = Workspace::new();

    let wb_n0_r0 = LowRankWoodbury::factor_low_rank_plus_diag(2.0, Mat::zeros(0, 0).as_ref(), &[])?;
    check(
        (wb_n0_r0.dim(), wb_n0_r0.rank_dim()) == (0, 0) && wb_n0_r0.log_det() == 0.0,
        "N=0, r=0 metadata/log_det",
    )?;
    check(wb_n0_r0.solve(&[])?.is_empty(), "N=0 solve")?;
    wb_n0_r0.solve_in_place(&mut [], &mut ws)?;
    check(
        wb_n0_r0.solve_mat(Mat::zeros(0, 4).as_ref())?.shape() == (0, 4),
        "N=0 solve_mat",
    )?;

    let m3 = Mat::identity(3, 3);
    let wb_n0_r3 = LowRankWoodbury::factor_general(&[], Mat::zeros(0, 3).as_ref(), m3.as_ref())?;
    check(
        (wb_n0_r3.dim(), wb_n0_r3.rank_dim()) == (0, 3) && wb_n0_r3.log_det() == 0.0,
        "N=0, r=3 metadata/log_det",
    )?;

    let diag = [2.0, 0.5, 8.0, 0.25];
    let rhs = [4.0, -1.5, 16.0, 0.75];
    for wb in [
        LowRankWoodbury::factor_low_rank_plus_diag(1.5, Mat::zeros(0, 4).as_ref(), &diag)?,
        LowRankWoodbury::factor_low_rank_plus_diag(
            0.0,
            Mat::from_fn(5, 4, |i, j| (i + j) as f64).as_ref(),
            &diag,
        )?,
        LowRankWoodbury::factor_low_rank_plus_diag(
            -0.0,
            Mat::from_fn(3, 4, |_, _| 9.0).as_ref(),
            &diag,
        )?,
        LowRankWoodbury::factor_general(
            &diag,
            Mat::zeros(4, 0).as_ref(),
            Mat::zeros(0, 0).as_ref(),
        )?,
    ] {
        check(
            (wb.log_det() - 2.0_f64.ln()).abs() <= 1e-15,
            "pure diagonal log_det",
        )?;
        check(
            wb.solve(&rhs)?.as_slice() == [2.0, -3.0, 2.0, 3.0],
            "pure diagonal solve",
        )?;
    }

    let mut rng = Rng(0x2026_1225);
    for (n, r) in [(5_usize, 12_usize), (18, 8)] {
        let diag_v: Vec<f64> = (0..n).map(|i| 0.4 + 0.3 * i as f64).collect();
        let mut b = rng.mat(r, n, 0.8);
        for j in 0..n {
            b[(0, j)] = 0.0;
            for k in 2..(r / 2).max(2) {
                b[(k, j)] = b[(1, j)];
            }
            b[(r - 1, j)] = 1.5 * b[(1, j)] - 0.5 * b[(r / 2, j)];
        }
        let h_dense = dense_low_rank_plus_diag(1.75, b.as_ref(), &diag_v)?;
        let chol = Cholesky::factor(h_dense.as_ref())?;
        let wb = LowRankWoodbury::factor_low_rank_plus_diag(1.75, b.as_ref(), &diag_v)?;
        let y: Vec<f64> = (0..n).map(|i| (i as f64 * 0.7 - 1.2).sin()).collect();
        let x_wb = wb.solve(&y)?;
        let x_ch = chol.solve(ColRef::from_slice(&y))?;
        check(
            rel_vec_err(x_wb.as_slice(), x_ch.as_slice())? <= 1e-13,
            "rank-deficient/r>N solve match",
        )?;
        check(
            (wb.log_det() - chol.log_det()).abs() <= 1e-13 * chol.log_det().abs().max(1.0),
            "rank-deficient/r>N log_det match",
        )?;
    }

    let n = 11;
    let r = 4;
    let diag_s: Vec<f64> = (0..n).map(|i| 1.0 + 0.5 * i as f64).collect();
    let mut b_pad = Mat::from_fn(r + 3, n + 4, |_, _| f64::NAN);
    for i in 0..r {
        for j in 0..n {
            b_pad[(i + 1, j + 2)] = ((i * 7 + j * 3 + 1) as f64 * 0.23).cos();
        }
    }
    let b_sub = b_pad.as_ref().submatrix(1, 2, r, n)?;
    let wb_sub = LowRankWoodbury::factor_low_rank_plus_diag(0.9, b_sub, &diag_s)?;
    let h_sub = dense_low_rank_plus_diag(0.9, b_sub, &diag_s)?;
    let chol_sub = Cholesky::factor(h_sub.as_ref())?;

    let mut rhs_pad = vec![f64::NAN; (n + 2) * 3];
    for j in 0..3 {
        for i in 0..n {
            rhs_pad[j * (n + 2) + (i + 1)] = ((i + 2 * j) as f64 * 0.41).sin();
        }
    }
    let rhs_sub = MatRef::from_strided_slice(&rhs_pad[1..], n, 3, 1, n + 2)?;
    let mut out_pad = vec![77.0_f64; (n + 3) * 3];
    let out_sub = MatMut::from_strided_slice_mut(&mut out_pad[2..], n, 3, 1, n + 3)?;
    wb_sub.solve_mat_into(rhs_sub, out_sub, &mut ws)?;
    let want_sub = chol_sub.solve_mat(rhs_sub)?;
    let got_sub = MatRef::from_strided_slice(&out_pad[2..], n, 3, 1, n + 3)?;
    check(
        rel_mat_err(got_sub, want_sub.as_ref())? <= 1e-13,
        "strided subview solve_mat_into",
    )?;
    for j in 0..3 {
        check(
            out_pad[j * (n + 3)] == 77.0
                && out_pad[j * (n + 3) + 1] == 77.0
                && out_pad[j * (n + 3) + 2 + n] == 77.0,
            "strided padding overwritten",
        )?;
    }

    // Regression test for strided column-major `u` (`u_ld > n`) in `factor_general` across
    // `r % 6 == 0` (`r = 6, 12, 18, 60`) and neighboring `(n, r)` submatrix shapes with
    // NaN-poisoned padding rows/columns, plus 1T vs 4T strided parity.
    let u_big = Mat::<f64>::zeros(20, 6);
    let u_min = u_big.as_ref().submatrix(0, 0, 12, 6)?;
    let m_id6 = Mat::identity(6, 6);
    let wb_min = LowRankWoodbury::factor_general(&[2.0; 12], u_min, m_id6.as_ref())?;
    check(
        (wb_min.log_det() - 12.0 * 2.0_f64.ln()).abs() <= 1e-14,
        "minimal reproducer strided u (n=12, u_ld=20, r=6) log_det",
    )?;

    for &(n_s, r_s) in &[
        (1_usize, 6_usize),
        (7, 6),
        (12, 6),
        (12, 12),
        (19, 18),
        (19, 7),
    ] {
        let diag_u: Vec<f64> = (0..n_s).map(|i| 1.2 + 0.15 * (i % 11) as f64).collect();
        let mut u_pad = Mat::from_fn(n_s + 8, r_s + 3, |_, _| f64::NAN);
        for j in 0..r_s {
            for i in 0..n_s {
                u_pad[(i + 2, j + 1)] = ((i * 5 + j * 3 + 1) as f64 * 0.27).sin() * 0.2;
            }
        }
        let u_sub = u_pad.as_ref().submatrix(2, 1, n_s, r_s)?;
        let u_owned = u_sub.to_owned_mat();
        let mut m_pad = Mat::from_fn(r_s + 4, r_s + 4, |_, _| f64::NAN);
        let m_core = rng.spd(r_s, 0.8, 0.4)?;
        for j in 0..r_s {
            for i in 0..r_s {
                m_pad[(i + 1, j + 2)] = m_core[(i, j)];
            }
        }
        let m_sub = m_pad.as_ref().submatrix(1, 2, r_s, r_s)?;

        let wb_strided = LowRankWoodbury::factor_general(&diag_u, u_sub, m_sub)?;
        let wb_owned = LowRankWoodbury::factor_general(&diag_u, u_owned.as_ref(), m_core.as_ref())?;
        check(
            wb_strided.log_det().to_bits() == wb_owned.log_det().to_bits(),
            format!("strided vs owned factor_general log_det (n={n_s}, r={r_s})"),
        )?;

        let rhs_u = rng.mat(n_s, 5, 1.0);
        let got_u = wb_strided.solve_mat(rhs_u.as_ref())?;
        let want_u = wb_owned.solve_mat(rhs_u.as_ref())?;
        for j in 0..5 {
            for i in 0..n_s {
                check(
                    got_u[(i, j)].to_bits() == want_u[(i, j)].to_bits(),
                    format!("strided vs owned factor_general solve_mat (n={n_s}, r={r_s})"),
                )?;
            }
        }
    }

    // Parallel 4T strided `u` (`u_ld > n`, `r = 60`, `n * r^2 = 8,100,000 >= PAR_FACTOR_WORK_MIN`).
    let (n_p, r_p) = (2250_usize, 60_usize);
    let diag_p: Vec<f64> = (0..n_p).map(|i| 1.0 + 0.04 * (i % 23) as f64).collect();
    let u_pad_p = rng.mat(n_p + 17, r_p, 0.02);
    let u_sub_p = u_pad_p.as_ref().submatrix(5, 0, n_p, r_p)?;
    let m_p = rng.spd(r_p, 1.0, 0.3)?;
    let wb_p_seq =
        LowRankWoodbury::factor_general_with_par(&diag_p, u_sub_p, m_p.as_ref(), Par::Seq)?;
    let wb_p_4t =
        LowRankWoodbury::factor_general_with_par(&diag_p, u_sub_p, m_p.as_ref(), Par::Threads(4))?;
    check(
        wb_p_seq.log_det().to_bits() == wb_p_4t.log_det().to_bits(),
        "parallel 4T strided u (r=60) 0-ULP log_det parity",
    )?;
    Ok(())
}

fn check_matrix_determinant_lemma_non_unit_det_m() -> Result<()> {
    let mut rng = Rng(0xde7_115);
    for &m_scale in &[1e-3_f64, 0.17, 1.0, 7.3, 1e3] {
        for &kappa_d in &[1.0_f64, 50.0, 1e6, 1e8] {
            let n = 48;
            let r = 9;
            let diag: Vec<f64> = (0..n)
                .map(|i| kappa_d.powf((i as f64) / ((n - 1) as f64)))
                .collect();
            let u = rng.mat(n, r, 0.35);
            let m = rng.spd(r, 0.4 * m_scale, m_scale.sqrt())?;
            let det_m_log = Cholesky::factor(m.as_ref())?.log_det();
            if (m_scale - 1.0).abs() > 0.1 {
                check(det_m_log.abs() > 1.0, "expected non-unit det(M)")?;
            }

            let h = dense_general(&diag, u.as_ref(), m.as_ref())?;
            let chol_h = Cholesky::factor(h.as_ref())?;
            let wb = LowRankWoodbury::factor_general(&diag, u.as_ref(), m.as_ref())?;

            let ld_wb = wb.log_det();
            let ld_ref = chol_h.log_det();
            let tol = 1e-11 * ld_ref.abs().max(1.0);
            check(
                (ld_wb - ld_ref).abs() <= tol,
                format!(
                    "Matrix Determinant Lemma mismatch (m_scale={m_scale}, kappa={kappa_d}): wb={ld_wb} vs chol={ld_ref}"
                ),
            )?;
        }
    }
    Ok(())
}

fn check_exactness_grid_vs_dense_cholesky() -> Result<()> {
    let mut rng = Rng(0x4a35_2026);
    let mut ws = Workspace::new();

    let cases = [
        (1_usize, 0_usize, 1.0_f64),
        (1, 1, 1.0),
        (1, 8, 1e8),
        (17, 0, 1e8),
        (17, 5, 1.0),
        (17, 5, 1e4),
        (17, 5, 1e8),
        (64, 16, 100.0),
        (64, 16, 1e8),
        (150, 32, 1e6),
        (150, 64, 1e8),
        (500, 16, 1.0),
        (500, 64, 1e4),
        (500, 64, 1e8),
    ];

    for &(n, r, kappa) in &cases {
        let diag: Vec<f64> = (0..n)
            .map(|i| {
                if n <= 1 {
                    kappa
                } else {
                    let t = ((i * 19 + 7) % n) as f64 / ((n - 1) as f64);
                    kappa.powf(t)
                }
            })
            .collect();

        let scale = 1.0 / (n.max(1) as f64).sqrt();
        let b = rng.mat(r, n, scale);
        let alpha = 2.25;
        let rhs_vec: Vec<f64> = (0..n).map(|_| rng.next_f64()).collect();
        let rhs_mat = rng.mat(n, 4, 1.0);

        let h_a = dense_low_rank_plus_diag(alpha, b.as_ref(), &diag)?;
        let chol_a = Cholesky::factor(h_a.as_ref())?;
        let wb_a = LowRankWoodbury::factor_low_rank_plus_diag(alpha, b.as_ref(), &diag)?;
        check((wb_a.dim(), wb_a.rank_dim()) == (n, r), "Form A shape")?;

        let x_wb = wb_a.solve(&rhs_vec)?;
        let mut x_ip = rhs_vec.clone();
        wb_a.solve_in_place(&mut x_ip, &mut ws)?;
        check(
            x_wb.as_slice() == x_ip.as_slice(),
            "solve vs solve_in_place",
        )?;

        let x_ref = chol_a.solve(ColRef::from_slice(&rhs_vec))?;
        let hx = gemv(h_a.as_ref(), x_wb.as_slice())?;
        let res_a = rel_vec_err(hx.as_slice(), &rhs_vec)?;
        let sol_a = rel_vec_err(x_wb.as_slice(), x_ref.as_slice())?;
        let ld_ref_a = chol_a.log_det();
        let ld_err_a = (wb_a.log_det() - ld_ref_a).abs() / ld_ref_a.abs().max(1.0);
        check(
            res_a <= 1e-12,
            format!("Form A residual N={n} r={r} kappa={kappa}: {res_a:e}"),
        )?;
        check(
            sol_a <= 1e-11,
            format!("Form A sol match N={n} r={r} kappa={kappa}: {sol_a:e}"),
        )?;
        check(
            ld_err_a <= 1e-11,
            format!("Form A log_det N={n} r={r} kappa={kappa}: {ld_err_a:e}"),
        )?;

        let xm_wb = wb_a.solve_mat(rhs_mat.as_ref())?;
        let xm_ref = chol_a.solve_mat(rhs_mat.as_ref())?;
        check(
            rel_mat_err(xm_wb.as_ref(), xm_ref.as_ref())? <= 1e-11,
            format!("Form A solve_mat N={n} r={r} kappa={kappa}"),
        )?;

        let u = rng.mat(n, r, scale);
        let m = if r == 0 {
            Mat::zeros(0, 0)
        } else {
            rng.spd(r, 0.75, 0.6)?
        };
        let h_b = dense_general(&diag, u.as_ref(), m.as_ref())?;
        let chol_b = Cholesky::factor(h_b.as_ref())?;
        let wb_b = LowRankWoodbury::factor_general(&diag, u.as_ref(), m.as_ref())?;

        let xb_wb = wb_b.solve(&rhs_vec)?;
        let xb_ref = chol_b.solve(ColRef::from_slice(&rhs_vec))?;
        let hxb = gemv(h_b.as_ref(), xb_wb.as_slice())?;
        let res_b = rel_vec_err(hxb.as_slice(), &rhs_vec)?;
        let sol_b = rel_vec_err(xb_wb.as_slice(), xb_ref.as_slice())?;
        let ld_ref_b = chol_b.log_det();
        let ld_err_b = (wb_b.log_det() - ld_ref_b).abs() / ld_ref_b.abs().max(1.0);
        check(
            res_b <= 1e-12,
            format!("Form B residual N={n} r={r} kappa={kappa}: {res_b:e}"),
        )?;
        check(
            sol_b <= 1e-11,
            format!("Form B sol match N={n} r={r} kappa={kappa}: {sol_b:e}"),
        )?;
        check(
            ld_err_b <= 1e-11,
            format!("Form B log_det N={n} r={r} kappa={kappa}: {ld_err_b:e}"),
        )?;
    }

    // Adversarial rank-lifting test: r tiny diagonal entries d_i = 1e-8 lifted to O(1) by rank-r B
    // so kappa(D) = 1e8 while kappa(H) = O(1).
    let n = 60;
    let r = 8;
    let mut diag = vec![1.0_f64; n];
    let tiny_pos = [3_usize, 11, 19, 24, 31, 42, 49, 57];
    for &idx in &tiny_pos {
        diag[idx] = 1e-8;
    }
    let mut b = rng.mat(r, n, 0.15);
    for (k, &idx) in tiny_pos.iter().enumerate() {
        b[(k, idx)] += 1.5;
    }
    let rhs: Vec<f64> = (0..n).map(|_| rng.next_f64()).collect();
    let h = dense_low_rank_plus_diag(1.0, b.as_ref(), &diag)?;
    let chol = Cholesky::factor(h.as_ref())?;
    let wb = LowRankWoodbury::factor_low_rank_plus_diag(1.0, b.as_ref(), &diag)?;

    let x_wb = wb.solve(&rhs)?;
    let x_ch = chol.solve(ColRef::from_slice(&rhs))?;
    let hx = gemv(h.as_ref(), x_wb.as_slice())?;
    check(
        rel_vec_err(hx.as_slice(), &rhs)? <= 1e-13,
        "rank-lifting residual",
    )?;
    check(
        rel_vec_err(x_wb.as_slice(), x_ch.as_slice())? <= 1e-13,
        "rank-lifting sol match",
    )?;
    check(
        (wb.log_det() - chol.log_det()).abs() <= 1e-12 * chol.log_det().abs().max(1.0),
        "rank-lifting log_det",
    )
}

fn check_parallel_determinism() -> Result<()> {
    let mut rng = Rng(0x9a4_de7);

    // Exercise sub-threshold `(180, 24)` (`Capacitance` + `StabilizedQr`), neighboring odd sizes
    // `(1999, 31)` and `(2001, 33)` straddling `PAR_W_PACK_MIN_ELEMS = 64_000` above
    // `PAR_FACTOR_WORK_MIN = 1_500_000`, and multi-block odd `(2113, 63)` across `1T == 2T == 4T == 8T`,
    // including row-major `b` and NaN-padded strided subviews.
    for &(n, r, kappas) in &[
        (180_usize, 24_usize, &[4.0_f64, 1e8][..]),
        (1999, 31, &[4.0_f64][..]),
        (2001, 33, &[4.0_f64][..]),
        (2113, 63, &[4.0_f64][..]),
    ] {
        let rhs: Vec<f64> = (0..n).map(|_| rng.next_f64()).collect();
        let rhs_mat = rng.mat(n, 5, 1.0);
        let scale = 1.0 / (n as f64).sqrt();

        for &kappa in kappas {
            let diag: Vec<f64> = (0..n)
                .map(|i| kappa.powf((i as f64) / ((n - 1) as f64)))
                .collect();
            let b = rng.mat(r, n, scale);
            let b_rm = b.to_row_major();
            let u = rng.mat(n, r, scale);
            let m = rng.spd(r, 1.0, 0.4)?;

            let f_seq = LowRankWoodbury::factor_low_rank_plus_diag_with_par(
                1.3,
                b.as_ref(),
                &diag,
                Par::Seq,
            )?;
            let s_seq = f_seq.solve(&rhs)?;
            let g_seq =
                LowRankWoodbury::factor_general_with_par(&diag, u.as_ref(), m.as_ref(), Par::Seq)?;
            let m_seq = g_seq.solve_mat(rhs_mat.as_ref())?;
            let m_rep = g_seq.solve_mat(rhs_mat.as_ref())?;
            check(
                m_seq == m_rep,
                "solve_mat deterministic across repeated calls",
            )?;

            for par_nt in [Par::Threads(2), Par::Threads(4), Par::Threads(8)] {
                let f_nt = LowRankWoodbury::factor_low_rank_plus_diag_with_par(
                    1.3,
                    b.as_ref(),
                    &diag,
                    par_nt,
                )?;
                check(
                    f_seq.log_det().to_bits() == f_nt.log_det().to_bits(),
                    format!("Form A 1T vs {par_nt:?} log_det (N={n}, r={r}, kappa={kappa})"),
                )?;
                let s_nt = f_nt.solve(&rhs)?;
                for (a, b_v) in s_seq.as_slice().iter().zip(s_nt.as_slice()) {
                    check(
                        a.to_bits() == b_v.to_bits(),
                        format!("Form A 1T vs {par_nt:?} solve (N={n}, r={r}, kappa={kappa})"),
                    )?;
                }

                if kappa <= 16.0 {
                    let f_rm_nt = LowRankWoodbury::factor_low_rank_plus_diag_with_par(
                        1.3,
                        b_rm.as_ref(),
                        &diag,
                        par_nt,
                    )?;
                    check(
                        f_seq.log_det().to_bits() == f_rm_nt.log_det().to_bits(),
                        format!("Form A row-major 1T vs {par_nt:?} log_det (N={n}, r={r})"),
                    )?;
                }

                let g_nt = LowRankWoodbury::factor_general_with_par(
                    &diag,
                    u.as_ref(),
                    m.as_ref(),
                    par_nt,
                )?;
                check(
                    g_seq.log_det().to_bits() == g_nt.log_det().to_bits(),
                    format!("Form B 1T vs {par_nt:?} log_det (N={n}, r={r}, kappa={kappa})"),
                )?;
                let m_nt = g_nt.solve_mat(rhs_mat.as_ref())?;
                for j in 0..5 {
                    for i in 0..n {
                        check(
                            m_seq[(i, j)].to_bits() == m_nt[(i, j)].to_bits(),
                            format!(
                                "Form B 1T vs {par_nt:?} solve_mat (N={n}, r={r}, kappa={kappa})"
                            ),
                        )?;
                    }
                }
            }
        }
    }
    Ok(())
}

fn check_multi_rhs_tails_and_overflow_fallbacks() -> Result<()> {
    let mut rng = Rng(0x51a1_2026);

    // 1. Odd / neighboring N, r, and ncols exercising every 8-row W panel tail, 128-row L1d block
    //    boundary, 64-depth FUSED_OUT_KC split (`r = 65 > 64`), and `6/4/2/1` RHS strip tails.
    for &(n, r) in &[
        (19_usize, 1_usize),
        (127, 5),
        (129, 7),
        (257, 31),
        (257, 33),
        (259, 65),
    ] {
        let diag: Vec<f64> = (0..n).map(|i| 0.8 + 0.03 * (i % 29) as f64).collect();
        let scale = 1.0 / (n as f64).sqrt();
        let u = rng.mat(n, r, scale);
        let m = rng.spd(r, 0.9, 0.35)?;
        let wb = LowRankWoodbury::factor_general(&diag, u.as_ref(), m.as_ref())?;
        let mut ws = Workspace::with_capacity_bytes(wb.solve_mat_workspace_bytes(19)?)?;

        for &ncols in &[1_usize, 2, 3, 4, 5, 6, 7, 11, 16, 17, 19] {
            let rhs = rng.mat(n, ncols, 1.0);
            let mut out = Mat::from_fn(n, ncols, |_, _| f64::NAN);
            wb.solve_mat_into(rhs.as_ref(), out.as_mut(), &mut ws)?;

            // Cross-check against independent per-column single-RHS solves and row-major layout.
            for j in 0..ncols {
                let col_rhs: Vec<f64> = (0..n).map(|i| rhs[(i, j)]).collect();
                let want = wb.solve(&col_rhs)?;
                let got: Vec<f64> = (0..n).map(|i| out[(i, j)]).collect();
                check(
                    rel_vec_err(&got, want.as_slice())? <= 1e-13,
                    format!("multi-RHS tail mismatch (N={n}, r={r}, ncols={ncols}, col={j})"),
                )?;
            }

            let rhs_rm = rhs.to_row_major();
            let mut out_rm = Mat::from_fn_row_major(n, ncols, |_, _| f64::NAN);
            wb.solve_mat_into(rhs_rm.as_ref(), out_rm.as_mut(), &mut ws)?;
            check(
                rel_mat_err(out.as_ref(), out_rm.as_ref())? <= 1e-14,
                format!(
                    "col-major vs row-major solve_mat_into mismatch (N={n}, r={r}, ncols={ncols})"
                ),
            )?;
        }
    }

    // 2. Huge finite `|rhs| >= 2^300` (~1e105) seamlessly falls back from the fast window while
    //    genuine `f64::MAX` overflow fails closed with `Error::NumericalInstability`.
    let n = 140;
    let r = 9;
    let diag: Vec<f64> = (0..n).map(|i| 0.5 + 0.02 * (i % 17) as f64).collect();
    let b = rng.mat(r, n, 0.08);
    let wb = LowRankWoodbury::factor_low_rank_plus_diag(1.2, b.as_ref(), &diag)?;

    let rhs_huge = Mat::from_fn(n, 5, |i, j| ((i * 3 + j + 1) as f64).sin() * 1e105);
    let got_huge = wb.solve_mat(rhs_huge.as_ref())?;
    for j in 0..5 {
        let col_rhs: Vec<f64> = (0..n).map(|i| rhs_huge[(i, j)]).collect();
        let want = wb.solve(&col_rhs)?;
        let got: Vec<f64> = (0..n).map(|i| got_huge[(i, j)]).collect();
        check(
            rel_vec_err(&got, want.as_slice())? <= 1e-13,
            "huge finite |rhs| >= 2^300 fallback mismatch",
        )?;
    }

    let rhs_ovf = Mat::from_fn(n, 3, |_, _| 1e308);
    let mut out_ovf = Mat::zeros(n, 3);
    let mut ws_ovf = Workspace::with_capacity_bytes(wb.solve_mat_workspace_bytes(3)?)?;
    check(
        matches!(
            wb.solve_mat_into(rhs_ovf.as_ref(), out_ovf.as_mut(), &mut ws_ovf),
            Err(Error::NumericalInstability { .. })
        ),
        "expected NumericalInstability on genuine solve_mat_into overflow",
    )?;

    // 3. Trailing-block NaN in `rhs` (`row >= 128`, after panel `0..128` has already accumulated
    //    into `t_buf`) reports the exact canonical column-major index, leaves `out` 100%
    //    untouched, and `solve_mat_workspace_bytes(usize::MAX)` fails closed with
    //    `AllocationFailed`.
    let mut rhs_late_nan = rng.mat(n, 8, 1.0);
    rhs_late_nan[(135, 6)] = f64::NAN;
    let mut out_guard = Mat::from_fn(n, 8, |i, j| (i * 100 + j + 7) as f64);
    let out_before = out_guard.clone();
    let mut ws_guard = Workspace::with_capacity_bytes(wb.solve_mat_workspace_bytes(8)?)?;
    check(
        matches!(
            wb.solve_mat_into(rhs_late_nan.as_ref(), out_guard.as_mut(), &mut ws_guard),
            Err(Error::NonFiniteInput { name, index }) if name == "rhs" && index == 6 * n + 135
        ),
        "expected NonFiniteInput with exact canonical index on trailing-panel NaN",
    )?;
    check(
        out_guard == out_before,
        "out mutated on trailing-panel NonFiniteInput",
    )?;
    check(
        matches!(
            wb.solve_mat_workspace_bytes(usize::MAX),
            Err(Error::AllocationFailed { .. })
        ),
        "expected AllocationFailed on overflowing solve_mat_workspace_bytes",
    )?;

    // 4. `NonFiniteInput` on `u` takes precedence over `NotPositiveDefinite` on `m` in
    //    `factor_general`.
    let mut u_nan = rng.mat(12, 3, 0.2);
    u_nan[(9, 2)] = f64::NEG_INFINITY;
    let m_indef = Mat::from_row_major_slice(&[1.0, 2.0, 0.0, 2.0, 1.0, 0.0, 0.0, 0.0, 1.0], 3, 3)?;
    check(
        matches!(
            LowRankWoodbury::factor_general(&[1.5; 12], u_nan.as_ref(), m_indef.as_ref()),
            Err(Error::NonFiniteInput { name, .. }) if name == "u"
        ),
        "expected NonFiniteInput on u before NotPositiveDefinite on m",
    )
}

fn check_permuted_extreme_scale_stabilized_qr() -> Result<()> {
    // Regression test for permuted extreme-scale exponent-shift ordering and intermediate
    // overflow-free unscaling in StabilizedQr:
    // H = diag(1e200, 1 + 1e-200), swaps = [1], inv_sqrt_d = [1e100, 1e-100].
    let diag = [1e200_f64, 1e-200];
    let b = MatRef::from_row_major_slice(&[0.0, 1.0], 1, 2)?;
    let wb = LowRankWoodbury::factor_low_rank_plus_diag(1.0, b, &diag)?;

    let rhs = [0.0_f64, 1e215];
    let expected = [0.0_f64, 1e215];

    // 1. solve & solve_in_place
    let x = wb.solve(&rhs)?;
    check(
        rel_vec_err(x.as_slice(), &expected)? <= 1e-14,
        "permuted extreme-scale solve accuracy",
    )?;
    let mut x_ip = rhs;
    let mut ws = Workspace::with_capacity_bytes(wb.workspace_bytes())?;
    wb.solve_in_place(&mut x_ip, &mut ws)?;
    check(
        rel_vec_err(&x_ip, &expected)? <= 1e-14,
        "permuted extreme-scale solve_in_place accuracy",
    )?;

    // 2. Multi-column RHS covering extreme high/low permuted columns across column-major and
    //    row-major `solve_mat_into` (exercising both `solve_stabilized_qr_slice` and
    //    `solve_stabilized_qr_mat_col`).
    let rhs_rm_valid = [
        0.0_f64, -1e-15, // row 0 -> 0.0, -1e-15 / 1e200 = -1e-215
        1e215, 1e-215, // row 1 -> 1e215 / 1 = 1e215, 1e-215 / 1 = 1e-215
    ];
    let expected_col0 = [0.0_f64, 1e215];
    let expected_col1 = [-1e-215_f64, 1e-215];

    let rhs_mat_rm = MatRef::from_row_major_slice(&rhs_rm_valid, 2, 2)?;
    let mut ws_mat = Workspace::with_capacity_bytes(wb.solve_mat_workspace_bytes(2)?)?;

    let mut out_cm = Mat::<f64>::try_zeros(2, 2)?;
    wb.solve_mat_into(rhs_mat_rm, out_cm.as_mut(), &mut ws_mat)?;
    check(
        rel_vec_err(&[out_cm[(0, 0)], out_cm[(1, 0)]], &expected_col0)? <= 1e-14,
        "permuted extreme-scale col-major col0",
    )?;
    check(
        rel_vec_err(&[out_cm[(0, 1)], out_cm[(1, 1)]], &expected_col1)? <= 1e-14,
        "permuted extreme-scale col-major col1",
    )?;

    let mut out_rm_buf = [f64::NAN; 4];
    let mut out_rm = MatMut::from_row_major_slice_mut(&mut out_rm_buf, 2, 2)?;
    wb.solve_mat_into(rhs_mat_rm, out_rm.reborrow_mut(), &mut ws_mat)?;
    check(
        rel_vec_err(&[out_rm[(0, 0)], out_rm[(1, 0)]], &expected_col0)? <= 1e-14,
        "permuted extreme-scale row-major col0",
    )?;
    check(
        rel_vec_err(&[out_rm[(0, 1)], out_rm[(1, 1)]], &expected_col1)? <= 1e-14,
        "permuted extreme-scale row-major col1",
    )?;

    // 3. Step-4 intermediate-overflow guard when `shift > 0`:
    //    H = diag(1e260 + 1, 1e-260), swaps = [1], inv_sqrt_d = [1e130, 1e-130],
    //    rhs = [1e-150, 1e10] -> shift = +232, shifted e_top[0] ~ 3.3e209 so naive
    //    `e_top[0] * 1e130` would overflow `f64::MAX` before `2^{-232}` unscaling, whereas true
    //    x = [0.0, 1e270] is well inside finite `f64`.
    let wb_wide = LowRankWoodbury::factor_low_rank_plus_diag(
        1.0,
        MatRef::from_row_major_slice(&[1.0, 0.0], 1, 2)?,
        &[1e260_f64, 1e-260],
    )?;
    let x_wide = wb_wide.solve(&[1e-150, 1e10])?;
    check(
        rel_vec_err(x_wide.as_slice(), &[0.0, 1e270])? <= 1e-14,
        "step-4 intermediate-overflow-free unscaling",
    )
}

#[test]
fn woodbury_comprehensive_and_zero_alloc_suite() -> Result<()> {
    check_zero_alloc_hot_loops()?;
    check_validation_and_fail_closed_semantics()?;
    check_edge_cases_and_strided_views()?;
    check_matrix_determinant_lemma_non_unit_det_m()?;
    check_exactness_grid_vs_dense_cholesky()?;
    check_parallel_determinism()?;
    check_multi_rhs_tails_and_overflow_fallbacks()?;
    check_permuted_extreme_scale_stabilized_qr()
}
