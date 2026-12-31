//! Integration test proving strictly 0 heap allocations inside hot-path `*_into` kernels
//! (`BandedCholesky::solve_into`, `SparseCholesky::solve_into`, warm `solve_spd_cg_into`,
//! `spmv_*_into`, and `spmm_csr_into`) under a process-wide `CountingAllocator`.
//!
//! Run as a standalone test executable. The allocator counts all threads, so a
//! concurrent test harness could add channel allocations to a kernel measurement.

#![allow(
    unsafe_code,
    reason = "GlobalAlloc requires an unsafe trait implementation in this integration test binary"
)]
#![allow(
    unused_crate_dependencies,
    reason = "integration test exercises linearspan-sparse public API without directly calling blas"
)]

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering};

use linearspan_core::{MatMut, MatRef, Workspace};
use linearspan_sparse::pcg::{
    pcg_op_workspace_bytes, solve_spd_cg_op_into, solve_spd_cg_op_unpreconditioned_into,
};
use linearspan_sparse::{
    BandedCholesky, CscMat, CsrMat, SparseCholesky, SparseLu, SparseSelInv, SymbolicSparseCholesky,
    SymbolicSparseLu, banded_spd_trace_ainv_b_with_workspace, pcg_workspace_bytes,
    solve_spd_cg_into, sparse_spd_trace_ainv_b_with_workspace, spmm_csr_into, spmm_csr_view_into,
    spmv_csc_into, spmv_csr_into, spmv_t_csc_into, spmv_t_csr_into,
};

struct CountingAllocator;

static ALLOC_COUNT: AtomicUsize = AtomicUsize::new(0);

#[global_allocator]
static GLOBAL: CountingAllocator = CountingAllocator;

// SAFETY: Delegates every allocation/deallocation directly to `std::alloc::System`
// while atomically recording allocation calls.
unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
        // SAFETY: Caller upholds GlobalAlloc layout preconditions; forwarded verbatim to System.
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: Caller upholds GlobalAlloc pointer/layout preconditions; forwarded verbatim to System.
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
        // SAFETY: Caller upholds GlobalAlloc layout preconditions; forwarded verbatim to System.
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
        // SAFETY: Caller upholds GlobalAlloc realloc preconditions; forwarded verbatim to System.
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

fn reset_alloc_count() {
    ALLOC_COUNT.store(0, Ordering::SeqCst);
}

fn alloc_count() -> usize {
    ALLOC_COUNT.load(Ordering::SeqCst)
}

fn check_zero_allocs(label: &str, observed: usize) -> Result<(), String> {
    if observed != 0 {
        return Err(format!(
            "{label} performed {observed} unexpected heap allocation(s)"
        ));
    }
    Ok(())
}

#[cfg(test)]
fn main() -> Result<(), String> {
    // 1. Setup test fixtures (outside measured zero-alloc windows).
    let n = 64;

    // Pentadiagonal SPD banded system (HP filter style)
    let mut d0 = vec![1.0_f64; n];
    let mut d1 = vec![0.0_f64; n - 1];
    let mut d2 = vec![0.0_f64; n - 2];
    let lambda = 1600.0;
    for r in 0..(n - 2) {
        d0[r] += lambda;
        d0[r + 1] += 4.0 * lambda;
        d0[r + 2] += lambda;
        d1[r] -= 2.0 * lambda;
        d1[r + 1] -= 2.0 * lambda;
        d2[r] += lambda;
    }
    let hp_bands: &[&[f64]] = &[&d0, &d1, &d2];
    let banded = BandedCholesky::factor(hp_bands).map_err(|e| e.to_string())?;
    let diagonal = vec![4.0; n];
    let subdiagonal = vec![-1.0; n - 1];
    let tri_bands: &[&[f64]] = &[&diagonal, &subdiagonal];
    let tri = BandedCholesky::factor(tri_bands).map_err(|e| e.to_string())?;

    // Sparse SPD CSC matrix (tridiagonal + off-band links)
    let mut triplets = Vec::with_capacity(5 * n);
    for i in 0..n {
        triplets.push((i, i, 6.0 + 0.1 * (i as f64)));
        if i + 1 < n {
            triplets.push((i, i + 1, -1.0));
            triplets.push((i + 1, i, -1.0));
        }
        if i + 4 < n {
            triplets.push((i, i + 4, -0.25));
            triplets.push((i + 4, i, -0.25));
        }
    }
    let csc = CscMat::from_triplets(n, n, &triplets).map_err(|e| e.to_string())?;
    let sparse_chol = SparseCholesky::factor(&csc).map_err(|e| e.to_string())?;

    // Same simplicial sparsity pattern without strict Gershgorin margin (`diag == 2.50001`,
    // interior off-diagonal sum `== 2.5`) so `refactor_into` transitions from `diag_dominant`
    // 4-column panels to the `PivotProbe` left-looking simplicial path with 0 allocations.
    let nondom_triplets: Vec<(usize, usize, f64)> = triplets
        .iter()
        .map(|&(r, c, v)| (r, c, if r == c { 2.500_01 } else { v }))
        .collect();
    let csc_nondom = CscMat::from_triplets(n, n, &nondom_triplets).map_err(|e| e.to_string())?;

    let scaled_triplets: Vec<(usize, usize, f64)> = triplets
        .iter()
        .map(|&(r, c, v)| (r, c, v * 1e-300))
        .collect();
    let csc_extreme = CscMat::from_triplets(n, n, &scaled_triplets).map_err(|e| e.to_string())?;
    let sparse_chol_extreme = SparseCholesky::factor(&csc_extreme).map_err(|e| e.to_string())?;

    // Sparse CSR matrix (same sparsity pattern)
    let mut indptr = Vec::with_capacity(n + 1);
    let mut indices = Vec::new();
    let mut values = Vec::new();
    indptr.push(0_usize);
    for i in 0..n {
        if i >= 4 {
            indices.push((i - 4) as u32);
            values.push(-0.25_f64);
        }
        if i >= 1 {
            indices.push((i - 1) as u32);
            values.push(-1.0_f64);
        }
        indices.push(i as u32);
        values.push(6.0 + 0.1 * (i as f64));
        if i + 1 < n {
            indices.push((i + 1) as u32);
            values.push(-1.0_f64);
        }
        if i + 4 < n {
            indices.push((i + 4) as u32);
            values.push(-0.25_f64);
        }
        indptr.push(indices.len());
    }
    let csr = CsrMat::new(n, n, indptr, indices, values).map_err(|e| e.to_string())?;

    let rhs: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.23).sin() + 1.0).collect();
    let rhs_extreme: Vec<f64> = rhs.iter().map(|&v| v * 1e-300).collect();
    let mut out = vec![0.0_f64; n];
    let mut work = vec![0.0_f64; n];
    let mut x = vec![0.0_f64; n];
    let bytes = pcg_workspace_bytes(n).map_err(|e| e.to_string())?;
    let mut scratch = Workspace::with_capacity_bytes(bytes).map_err(|e| e.to_string())?;
    let op_bytes = pcg_op_workspace_bytes(n).map_err(|e| e.to_string())?;
    let mut op_ws = Workspace::with_capacity_bytes(op_bytes).map_err(|e| e.to_string())?;
    let inv_diag: Vec<f64> = (0..n).map(|i| 1.0 / (6.0 + 0.1 * (i as f64))).collect();

    let b_ncols = 4;
    let b_dense: Vec<f64> = (0..(n * b_ncols))
        .map(|k| ((k as f64) * 0.17).cos())
        .collect();
    let mut c_dense = vec![0.0_f64; n * b_ncols];

    let b_view = MatRef::from_col_major_slice(&b_dense, n, b_ncols).map_err(|e| e.to_string())?;
    let mut padded = vec![0.; n * (b_ncols + 1)];
    let mut c_view = MatMut::from_strided_slice_mut(&mut padded, n, b_ncols, b_ncols + 1, 1)
        .map_err(|e| e.to_string())?;

    // Warm-up every kernel once before measuring.
    banded
        .solve_into(&rhs, &mut out)
        .map_err(|e| e.to_string())?;
    sparse_chol
        .solve_into(&rhs, &mut out, &mut work)
        .map_err(|e| e.to_string())?;
    sparse_chol_extreme
        .solve_into(&rhs_extreme, &mut out, &mut work)
        .map_err(|e| e.to_string())?;
    let _ = solve_spd_cg_into(csc.as_view(), &rhs, &mut x, 1e-12, 500, &mut scratch)
        .map_err(|e| e.to_string())?;
    spmv_csc_into(csc.as_view(), &rhs, &mut out).map_err(|e| e.to_string())?;
    spmv_t_csc_into(csc.as_view(), &rhs, &mut out).map_err(|e| e.to_string())?;
    spmv_csr_into(csr.as_view(), &rhs, &mut out).map_err(|e| e.to_string())?;
    spmv_t_csr_into(csr.as_view(), &rhs, &mut out).map_err(|e| e.to_string())?;
    spmm_csr_into(csr.as_view(), &b_dense, b_ncols, &mut c_dense).map_err(|e| e.to_string())?;

    spmm_csr_view_into(csr.as_view(), b_view, c_view.reborrow_mut()).map_err(|e| e.to_string())?;

    // 2. Measure strictly 0 heap allocations for each kernel across repeated iterations.
    reset_alloc_count();
    for _ in 0..8 {
        banded
            .solve_into(&rhs, &mut out)
            .map_err(|e| e.to_string())?;
    }
    check_zero_allocs("BandedCholesky::solve_into", alloc_count())?;

    for (label, factor, bands) in [
        ("solve_refined_into (tridiagonal)", &tri, tri_bands),
        ("solve_refined_into (HP)", &banded, hp_bands),
    ] {
        factor
            .solve_refined_into(bands, &rhs, &mut out, &mut scratch)
            .map_err(|e| e.to_string())?;
        reset_alloc_count();
        for _ in 0..8 {
            factor
                .solve_refined_into(bands, &rhs, &mut out, &mut scratch)
                .map_err(|e| e.to_string())?;
        }
        check_zero_allocs(label, alloc_count())?;
    }

    reset_alloc_count();
    for _ in 0..8 {
        sparse_chol
            .solve_into(&rhs, &mut out, &mut work)
            .map_err(|e| e.to_string())?;
        sparse_chol_extreme
            .solve_into(&rhs_extreme, &mut out, &mut work)
            .map_err(|e| e.to_string())?;
    }
    check_zero_allocs("SparseCholesky::solve_into", alloc_count())?;

    // 3-phase refactor_into, solve_mat_into, selected_inverse_into, inverse_diag_into, and
    // sparse_spd_trace_ainv_b_with_workspace (including ordinary <-> extreme 1e-300 transitions).
    let sym_chol = SymbolicSparseCholesky::analyze(csc.as_view()).map_err(|e| e.to_string())?;
    let chol_ws_bytes = sym_chol
        .factor_workspace_bytes()
        .map_err(|e| e.to_string())?
        .max(
            sparse_chol
                .solve_mat_workspace_bytes(b_ncols)
                .map_err(|e| e.to_string())?,
        )
        .max(
            sparse_chol
                .selinv_workspace_bytes()
                .map_err(|e| e.to_string())?,
        );
    let mut chol_ws = Workspace::with_capacity_bytes(chol_ws_bytes).map_err(|e| e.to_string())?;
    let mut reusable_chol =
        SparseCholesky::factor_with_symbolic(&sym_chol, csc.as_view(), &mut chol_ws)
            .map_err(|e| e.to_string())?;
    // Preallocate SparseSelInv directly from symbolic analysis (no throwaway selected_inverse()
    // warmup) so selected_inverse_into achieves strictly 0 heap allocations starting at iter 0.
    let mut selinv_out = SparseSelInv::from_symbolic(&sym_chol).map_err(|e| e.to_string())?;
    let mut inv_diag_out = vec![0.0_f64; n];
    let b_extreme_dense: Vec<f64> = b_dense.iter().map(|&v| v * 1e-300).collect();
    let b_extreme_view =
        MatRef::from_col_major_slice(&b_extreme_dense, n, b_ncols).map_err(|e| e.to_string())?;
    let mut x_mat_buf = vec![0.0_f64; n * b_ncols];

    reset_alloc_count();
    for _ in 0..6 {
        reusable_chol
            .refactor_into(csc.as_view(), &mut chol_ws)
            .map_err(|e| e.to_string())?;
        {
            let x_mat = MatMut::from_col_major_slice_mut(&mut x_mat_buf, n, b_ncols)
                .map_err(|e| e.to_string())?;
            reusable_chol
                .solve_mat_into(b_view, x_mat, &mut chol_ws)
                .map_err(|e| e.to_string())?;
        }
        reusable_chol
            .selected_inverse_into(&mut selinv_out, &mut chol_ws)
            .map_err(|e| e.to_string())?;
        if !matches!(selinv_out.get(0, 0), Some(v) if v > 0.0) {
            return Err("selected_inverse_into did not populate positive diagonal".to_owned());
        }
        reusable_chol
            .inverse_diag_into(&mut inv_diag_out, &mut chol_ws)
            .map_err(|e| e.to_string())?;
        let tr =
            sparse_spd_trace_ainv_b_with_workspace(&reusable_chol, csc.as_view(), &mut chol_ws)
                .map_err(|e| e.to_string())?;
        if (tr - n as f64).abs() > 1e-10 {
            return Err(format!("unexpected sparse trace {tr}"));
        }

        // Transition into non-dominant PivotProbe simplicial path with strictly 0 heap allocations.
        reusable_chol
            .refactor_into(csc_nondom.as_view(), &mut chol_ws)
            .map_err(|e| e.to_string())?;
        reusable_chol
            .solve_into(&rhs, &mut out, &mut work)
            .map_err(|e| e.to_string())?;

        // Transition into extreme 1e-300 scale and back with strictly 0 heap allocations.
        reusable_chol
            .refactor_into(csc_extreme.as_view(), &mut chol_ws)
            .map_err(|e| e.to_string())?;
        {
            let x_mat = MatMut::from_col_major_slice_mut(&mut x_mat_buf, n, b_ncols)
                .map_err(|e| e.to_string())?;
            reusable_chol
                .solve_mat_into(b_extreme_view, x_mat, &mut chol_ws)
                .map_err(|e| e.to_string())?;
        }
        reusable_chol
            .selected_inverse_into(&mut selinv_out, &mut chol_ws)
            .map_err(|e| e.to_string())?;
        if !matches!(selinv_out.get(0, 0), Some(v) if v > 0.0) {
            return Err("selected_inverse_into did not populate positive diagonal".to_owned());
        }
        reusable_chol
            .inverse_diag_into(&mut inv_diag_out, &mut chol_ws)
            .map_err(|e| e.to_string())?;
        let tr_ext = sparse_spd_trace_ainv_b_with_workspace(
            &reusable_chol,
            csc_extreme.as_view(),
            &mut chol_ws,
        )
        .map_err(|e| e.to_string())?;
        if (tr_ext - n as f64).abs() > 1e-10 {
            return Err(format!("unexpected extreme sparse trace {tr_ext}"));
        }
    }
    check_zero_allocs(
        "SparseCholesky::{refactor_into, solve_mat_into, selected_inverse_into, inverse_diag_into} & sparse_spd_trace_ainv_b_with_workspace",
        alloc_count(),
    )?;
    if chol_ws.capacity_bytes() != chol_ws_bytes {
        return Err(format!(
            "chol_ws unexpectedly grew from {chol_ws_bytes} to {}",
            chol_ws.capacity_bytes()
        ));
    }

    reset_alloc_count();
    for _ in 0..8 {
        // A and B are identical, so the trace equals the number of rows.
        let trace = banded_spd_trace_ainv_b_with_workspace(&banded, &[&d0, &d1, &d2], &mut scratch)
            .map_err(|e| e.to_string())?;
        if (trace - n as f64).abs() > 1e-10 {
            return Err(format!("unexpected trace {trace}"));
        }
    }
    check_zero_allocs("banded_spd_trace_ainv_b_with_workspace", alloc_count())?;

    reset_alloc_count();
    let mut total_free_iters = 0_usize;
    for _ in 0..5 {
        x.fill(0.0);
        total_free_iters +=
            solve_spd_cg_into(csc.as_view(), &rhs, &mut x, 1e-12, 500, &mut scratch)
                .map_err(|e| e.to_string())?;
    }
    check_zero_allocs("solve_spd_cg_into", alloc_count())?;
    if total_free_iters == 0 {
        return Err("solve_spd_cg_into unexpectedly executed 0 iterations".to_owned());
    }

    reset_alloc_count();
    let mut total_method_iters = 0_usize;
    for _ in 0..5 {
        x.fill(0.0);
        total_method_iters += csc
            .solve_spd_cg_into(&rhs, &mut x, 1e-12, 500, &mut scratch)
            .map_err(|e| e.to_string())?;
    }
    check_zero_allocs("CscMat::solve_spd_cg_into", alloc_count())?;
    if total_method_iters == 0 {
        return Err("CscMat::solve_spd_cg_into unexpectedly executed 0 iterations".to_owned());
    }

    // Matrix-free PCG (`solve_spd_cg_op_into` and `solve_spd_cg_op_unpreconditioned_into`) must
    // perform 0 heap allocations starting from the very first call on a pre-sized `op_ws`.
    reset_alloc_count();
    let mut total_op_iters = 0_usize;
    let csc_view = csc.as_view();
    for _ in 0..5 {
        x.fill(0.0);
        total_op_iters += solve_spd_cg_op_into(
            n,
            |p, ap| spmv_csc_into(csc_view, p, ap),
            |r, z| {
                for ((zi, &ri), &di) in z.iter_mut().zip(r.iter()).zip(inv_diag.iter()) {
                    *zi = ri * di;
                }
                Ok(())
            },
            &rhs,
            &mut x,
            1e-12,
            500,
            &mut op_ws,
        )
        .map_err(|e| e.to_string())?;
    }
    check_zero_allocs("solve_spd_cg_op_into", alloc_count())?;
    if total_op_iters == 0 || op_ws.capacity_bytes() != op_bytes {
        return Err(format!(
            "solve_spd_cg_op_into unexpected iters={total_op_iters} or capacity={} != {op_bytes}",
            op_ws.capacity_bytes()
        ));
    }

    reset_alloc_count();
    let mut total_unpre_iters = 0_usize;
    for _ in 0..5 {
        x.fill(0.0);
        total_unpre_iters += solve_spd_cg_op_unpreconditioned_into(
            n,
            |v, av| {
                for i in 0..v.len() {
                    let left = if i > 0 { v[i - 1] } else { 0.0 };
                    let right = if i + 1 < v.len() { v[i + 1] } else { 0.0 };
                    av[i] = 4.0 * v[i] - left - right;
                }
                Ok(())
            },
            &rhs,
            &mut x,
            1e-12,
            500,
            &mut op_ws,
        )
        .map_err(|e| e.to_string())?;
    }
    check_zero_allocs("solve_spd_cg_op_unpreconditioned_into", alloc_count())?;
    if total_unpre_iters == 0 || op_ws.capacity_bytes() != op_bytes {
        return Err(format!(
            "solve_spd_cg_op_unpreconditioned_into unexpected iters={total_unpre_iters} or capacity={} != {op_bytes}",
            op_ws.capacity_bytes()
        ));
    }

    reset_alloc_count();
    for _ in 0..8 {
        spmv_csc_into(csc.as_view(), &rhs, &mut out).map_err(|e| e.to_string())?;
    }
    check_zero_allocs("spmv_csc_into", alloc_count())?;

    reset_alloc_count();
    for _ in 0..8 {
        spmv_t_csc_into(csc.as_view(), &rhs, &mut out).map_err(|e| e.to_string())?;
    }
    check_zero_allocs("spmv_t_csc_into", alloc_count())?;

    reset_alloc_count();
    for _ in 0..8 {
        spmv_csr_into(csr.as_view(), &rhs, &mut out).map_err(|e| e.to_string())?;
    }
    check_zero_allocs("spmv_csr_into", alloc_count())?;

    reset_alloc_count();
    for _ in 0..8 {
        spmv_t_csr_into(csr.as_view(), &rhs, &mut out).map_err(|e| e.to_string())?;
    }
    check_zero_allocs("spmv_t_csr_into", alloc_count())?;

    reset_alloc_count();
    for _ in 0..8 {
        spmm_csr_into(csr.as_view(), &b_dense, b_ncols, &mut c_dense).map_err(|e| e.to_string())?;
    }
    check_zero_allocs("spmm_csr_into", alloc_count())?;

    reset_alloc_count();
    for _ in 0..8 {
        spmm_csr_view_into(csr.as_view(), b_view, c_view.reborrow_mut())
            .map_err(|e| e.to_string())?;
    }
    check_zero_allocs("spmm_csr_view_into", alloc_count())?;

    // Verify 0-alloc reuse across W=16 and odd K=17 register-striped SpMM paths,
    // rebased CSR slice_rows SpMV, and odd-size (n=67) fused PCG (CSC + matrix-free).
    for k_wide in [16_usize, 17] {
        let b_wide: Vec<f64> = (0..(n * k_wide))
            .map(|idx| ((idx as f64) * 0.13).sin())
            .collect();
        let mut c_wide = vec![0.0_f64; n * k_wide];
        let b_wide_view =
            MatRef::from_row_major_slice(&b_wide, n, k_wide).map_err(|e| e.to_string())?;
        let mut padded_wide = vec![0.0_f64; n * (k_wide + 2)];
        let mut c_wide_view =
            MatMut::from_strided_slice_mut(&mut padded_wide, n, k_wide, k_wide + 2, 1)
                .map_err(|e| e.to_string())?;

        spmm_csr_into(csr.as_view(), &b_wide, k_wide, &mut c_wide).map_err(|e| e.to_string())?;
        spmm_csr_view_into(csr.as_view(), b_wide_view, c_wide_view.reborrow_mut())
            .map_err(|e| e.to_string())?;

        reset_alloc_count();
        for _ in 0..6 {
            spmm_csr_into(csr.as_view(), &b_wide, k_wide, &mut c_wide)
                .map_err(|e| e.to_string())?;
            spmm_csr_view_into(csr.as_view(), b_wide_view, c_wide_view.reborrow_mut())
                .map_err(|e| e.to_string())?;
        }
        check_zero_allocs("spmm_csr_{into,view_into} K=16/17", alloc_count())?;
    }

    let csr_sub = csr.slice_rows(7..n).map_err(|e| e.to_string())?;
    let mut y_sub = vec![0.0_f64; csr_sub.nrows()];
    spmv_csr_into(csr_sub, &rhs, &mut y_sub).map_err(|e| e.to_string())?;
    reset_alloc_count();
    for _ in 0..8 {
        spmv_csr_into(csr_sub, &rhs, &mut y_sub).map_err(|e| e.to_string())?;
    }
    check_zero_allocs("spmv_csr_into (rebased slice_rows)", alloc_count())?;

    let n_odd = 67_usize;
    let mut odd_trip = Vec::with_capacity(3 * n_odd);
    for i in 0..n_odd {
        odd_trip.push((i, i, 5.0 + 0.05 * (i as f64)));
        if i + 1 < n_odd {
            odd_trip.push((i, i + 1, -1.0));
            odd_trip.push((i + 1, i, -1.0));
        }
    }
    let csc_odd = CscMat::from_triplets(n_odd, n_odd, &odd_trip).map_err(|e| e.to_string())?;
    let inv_diag_odd: Vec<f64> = (0..n_odd)
        .map(|i| 1.0 / (5.0 + 0.05 * (i as f64)))
        .collect();
    let rhs_odd: Vec<f64> = (0..n_odd)
        .map(|i| ((i as f64) * 0.31).cos() + 0.5)
        .collect();
    let mut x_odd = vec![0.0_f64; n_odd];
    let mut odd_ws = Workspace::with_capacity_bytes(
        pcg_workspace_bytes(n_odd)
            .map_err(|e| e.to_string())?
            .max(pcg_op_workspace_bytes(n_odd).map_err(|e| e.to_string())?),
    )
    .map_err(|e| e.to_string())?;

    reset_alloc_count();
    for _ in 0..4 {
        x_odd.fill(0.0);
        let it_csc = solve_spd_cg_into(
            csc_odd.as_view(),
            &rhs_odd,
            &mut x_odd,
            1e-12,
            500,
            &mut odd_ws,
        )
        .map_err(|e| e.to_string())?;
        x_odd.fill(0.0);
        let odd_view = csc_odd.as_view();
        let it_op = solve_spd_cg_op_into(
            n_odd,
            |v, out_v| spmv_csc_into(odd_view, v, out_v),
            |r_v, z_v| {
                for ((zi, &ri), &di) in z_v.iter_mut().zip(r_v.iter()).zip(inv_diag_odd.iter()) {
                    *zi = ri * di;
                }
                Ok(())
            },
            &rhs_odd,
            &mut x_odd,
            1e-12,
            500,
            &mut odd_ws,
        )
        .map_err(|e| e.to_string())?;
        x_odd.fill(0.0);
        let it_unpre = solve_spd_cg_op_unpreconditioned_into(
            n_odd,
            |v, out_v| spmv_csc_into(odd_view, v, out_v),
            &rhs_odd,
            &mut x_odd,
            1e-12,
            500,
            &mut odd_ws,
        )
        .map_err(|e| e.to_string())?;
        if it_csc == 0 || it_op == 0 || it_unpre == 0 {
            return Err("odd-size PCG unexpectedly executed 0 iterations".to_owned());
        }
    }
    check_zero_allocs("odd-size n=67 fused PCG (CSC + matrix-free)", alloc_count())?;

    // Keep all process-wide counting windows in a single test.
    let large = f64::from_bits((1023 + 1000) << 52);
    let tiny = 1.0 / large;
    let csc = CscMat::from_triplets(
        2,
        2,
        &[(0, 0, large), (1, 0, 0.5), (0, 1, 0.5), (1, 1, tiny)],
    )
    .map_err(|e| e.to_string())?;
    let mut scratch =
        Workspace::with_capacity_bytes(pcg_workspace_bytes(2).map_err(|e| e.to_string())?)
            .map_err(|e| e.to_string())?;
    reset_alloc_count();
    for _ in 0..128 {
        let mut x = [0.; 2];
        for limit in [2, 0] {
            let iterations = csc
                .solve_spd_cg_into(&[0., 0.75], &mut x, 1e-12, limit, &mut scratch)
                .map_err(|e| e.to_string())?;
            if iterations != limit || x != [-0.5, large] {
                return Err(format!(
                    "mixed-scale PCG returned {x:?} after {iterations} iterations"
                ));
            }
        }
    }
    check_zero_allocs("mixed scale solve_spd_cg_into", alloc_count())?;

    // Relaxed supernodal BLAS-3 SparseCholesky (odd 3D 13x13x13 grid, N = 2,197): verify strictly 0
    // heap allocations across diagonally-dominant blocked BLAS-3 refactor_into, non-dominant
    // PivotProbe BLAS-3 refactor_into, ordinary <-> 1e-300 extreme-scale transitions, solve_into,
    // solve_mat_into (K = 17), selected_inverse_into, inverse_diag_into, and trace(A^-1 B).
    let side_3d = 13_usize;
    let n_3d = side_3d * side_3d * side_3d;
    let mut trip_3d = Vec::with_capacity(4 * n_3d);
    let mut trip_3d_nondom = Vec::with_capacity(4 * n_3d);
    let mut trip_3d_ext = Vec::with_capacity(4 * n_3d);
    for z in 0..side_3d {
        for y in 0..side_3d {
            for x_coord in 0..side_3d {
                let u = (z * side_3d + y) * side_3d + x_coord;
                let d_dom = 6.05 + 0.001 * ((u % 7) as f64);
                let d_nondom = 6.000_01;
                trip_3d.push((u, u, d_dom));
                trip_3d_nondom.push((u, u, d_nondom));
                trip_3d_ext.push((u, u, d_dom * 1e-300));
                for (cond, v) in [
                    (x_coord + 1 < side_3d, u + 1),
                    (y + 1 < side_3d, u + side_3d),
                    (z + 1 < side_3d, u + side_3d * side_3d),
                ] {
                    if cond {
                        trip_3d.push((v, u, -1.0));
                        trip_3d_nondom.push((v, u, -1.0));
                        trip_3d_ext.push((v, u, -1e-300));
                    }
                }
            }
        }
    }
    let csc_3d = CscMat::from_triplets(n_3d, n_3d, &trip_3d).map_err(|e| e.to_string())?;
    let csc_3d_nondom =
        CscMat::from_triplets(n_3d, n_3d, &trip_3d_nondom).map_err(|e| e.to_string())?;
    let csc_3d_ext = CscMat::from_triplets(n_3d, n_3d, &trip_3d_ext).map_err(|e| e.to_string())?;

    let sym_3d = SymbolicSparseCholesky::analyze(csc_3d.as_view()).map_err(|e| e.to_string())?;
    let k_3d = 17_usize;
    let mut sup_ws = Workspace::new();
    let mut sup_chol = SparseCholesky::factor_with_symbolic(&sym_3d, csc_3d.as_view(), &mut sup_ws)
        .map_err(|e| e.to_string())?;
    let sup_ws_bytes = sym_3d
        .factor_workspace_bytes()
        .map_err(|e| e.to_string())?
        .max(
            sup_chol
                .solve_mat_workspace_bytes(k_3d)
                .map_err(|e| e.to_string())?,
        )
        .max(
            sup_chol
                .selinv_workspace_bytes()
                .map_err(|e| e.to_string())?,
        );
    let mut sup_ws = Workspace::with_capacity_bytes(sup_ws_bytes).map_err(|e| e.to_string())?;
    // Preallocate 3D supernodal SparseSelInv directly from symbolic analysis so
    // selected_inverse_into achieves strictly 0 heap allocations starting at iter 0.
    let mut selinv_3d = SparseSelInv::from_symbolic(&sym_3d).map_err(|e| e.to_string())?;
    let mut inv_diag_3d = vec![0.0_f64; n_3d];
    let rhs_3d: Vec<f64> = (0..n_3d).map(|i| ((i as f64) * 0.19).sin() + 0.5).collect();
    let rhs_3d_ext: Vec<f64> = rhs_3d.iter().map(|&v| v * 1e-300).collect();
    let mut out_3d = vec![0.0_f64; n_3d];
    let mut work_3d = vec![0.0_f64; n_3d];
    let b_3d: Vec<f64> = (0..(n_3d * k_3d))
        .map(|idx| ((idx as f64) * 0.11).cos())
        .collect();
    let b_3d_ext: Vec<f64> = b_3d.iter().map(|&v| v * 1e-300).collect();
    let b_3d_view = MatRef::from_col_major_slice(&b_3d, n_3d, k_3d).map_err(|e| e.to_string())?;
    let b_3d_ext_view =
        MatRef::from_col_major_slice(&b_3d_ext, n_3d, k_3d).map_err(|e| e.to_string())?;
    let mut x_3d_buf = vec![0.0_f64; n_3d * k_3d];

    reset_alloc_count();
    for _ in 0..3 {
        sup_chol
            .refactor_into(csc_3d.as_view(), &mut sup_ws)
            .map_err(|e| e.to_string())?;
        sup_chol
            .solve_into(&rhs_3d, &mut out_3d, &mut work_3d)
            .map_err(|e| e.to_string())?;
        {
            let x_mat = MatMut::from_col_major_slice_mut(&mut x_3d_buf, n_3d, k_3d)
                .map_err(|e| e.to_string())?;
            sup_chol
                .solve_mat_into(b_3d_view, x_mat, &mut sup_ws)
                .map_err(|e| e.to_string())?;
        }
        sup_chol
            .selected_inverse_into(&mut selinv_3d, &mut sup_ws)
            .map_err(|e| e.to_string())?;
        if !matches!(selinv_3d.get(0, 0), Some(v) if v > 0.0) {
            return Err("3D selected_inverse_into did not populate positive diagonal".to_owned());
        }
        sup_chol
            .inverse_diag_into(&mut inv_diag_3d, &mut sup_ws)
            .map_err(|e| e.to_string())?;
        let tr_3d =
            sparse_spd_trace_ainv_b_with_workspace(&sup_chol, csc_3d.as_view(), &mut sup_ws)
                .map_err(|e| e.to_string())?;
        if (tr_3d - n_3d as f64).abs() > 1e-9 {
            return Err(format!("unexpected 3D supernodal trace {tr_3d}"));
        }

        // Non-diagonally-dominant PivotProbe BLAS-3 supernodal path:
        sup_chol
            .refactor_into(csc_3d_nondom.as_view(), &mut sup_ws)
            .map_err(|e| e.to_string())?;
        sup_chol
            .solve_into(&rhs_3d, &mut out_3d, &mut work_3d)
            .map_err(|e| e.to_string())?;

        // Extreme 1e-300 equilibrated supernodal path:
        sup_chol
            .refactor_into(csc_3d_ext.as_view(), &mut sup_ws)
            .map_err(|e| e.to_string())?;
        sup_chol
            .solve_into(&rhs_3d_ext, &mut out_3d, &mut work_3d)
            .map_err(|e| e.to_string())?;
        {
            let x_mat = MatMut::from_col_major_slice_mut(&mut x_3d_buf, n_3d, k_3d)
                .map_err(|e| e.to_string())?;
            sup_chol
                .solve_mat_into(b_3d_ext_view, x_mat, &mut sup_ws)
                .map_err(|e| e.to_string())?;
        }
    }
    check_zero_allocs(
        "3D supernodal SparseCholesky::{refactor_into (dom/nondom/1e-300), solve_into, solve_mat_into, selected_inverse_into, inverse_diag_into}",
        alloc_count(),
    )?;
    if sup_ws.capacity_bytes() != sup_ws_bytes {
        return Err(format!(
            "sup_ws unexpectedly grew from {sup_ws_bytes} to {}",
            sup_ws.capacity_bytes()
        ));
    }

    // Nonsymmetric SparseLu: verify strictly 0 heap allocations across solve_into,
    // solve_transpose_into, solve_mat_into (ColMajor & RowMajor, odd K = 17), and steady-state
    // refactor_into including ordinary <-> 1e-300 <-> 1e300 scale transitions.
    let side_lu = 9_usize;
    let n_lu = side_lu * side_lu;
    let mut lu_trip_ord = Vec::with_capacity(5 * n_lu);
    let mut lu_trip_alt = Vec::with_capacity(5 * n_lu);
    let mut lu_trip_flip = Vec::with_capacity(5 * n_lu);
    let mut lu_trip_tiny = Vec::with_capacity(5 * n_lu);
    let mut lu_trip_huge = Vec::with_capacity(5 * n_lu);
    for r in 0..side_lu {
        for c in 0..side_lu {
            let u = r * side_lu + c;
            let diag = 4.5 + 0.05 * ((u % 7) as f64);
            let diag_alt = 4.2 + 0.07 * ((u % 5) as f64);
            let flip_head = c == 1 && (r % 2 == 1);
            let flip_tail = c == 2 && (r % 2 == 1);
            let diag_flip = if flip_head || flip_tail { 1.0e-4 } else { diag };
            lu_trip_ord.push((u, u, diag));
            lu_trip_alt.push((u, u, diag_alt));
            lu_trip_flip.push((u, u, diag_flip));
            lu_trip_tiny.push((u, u, diag * 1e-300));
            lu_trip_huge.push((u, u, diag * 1e300));
            if c + 1 < side_lu {
                let (f_ur, f_ru) = if flip_head {
                    (5.0, 5.0)
                } else {
                    (-1.35, -0.65)
                };
                lu_trip_ord.push((u, u + 1, -1.35));
                lu_trip_ord.push((u + 1, u, -0.65));
                lu_trip_alt.push((u, u + 1, -1.55));
                lu_trip_alt.push((u + 1, u, -0.45));
                lu_trip_flip.push((u, u + 1, f_ur));
                lu_trip_flip.push((u + 1, u, f_ru));
                lu_trip_tiny.push((u, u + 1, -1.35e-300));
                lu_trip_tiny.push((u + 1, u, -0.65e-300));
                lu_trip_huge.push((u, u + 1, -1.35e300));
                lu_trip_huge.push((u + 1, u, -0.65e300));
            }
            if r + 1 < side_lu {
                lu_trip_ord.push((u, u + side_lu, -1.15));
                lu_trip_ord.push((u + side_lu, u, -0.75));
                lu_trip_alt.push((u, u + side_lu, -1.25));
                lu_trip_alt.push((u + side_lu, u, -0.65));
                lu_trip_flip.push((u, u + side_lu, -1.15));
                lu_trip_flip.push((u + side_lu, u, -0.75));
                lu_trip_tiny.push((u, u + side_lu, -1.15e-300));
                lu_trip_tiny.push((u + side_lu, u, -0.75e-300));
                lu_trip_huge.push((u, u + side_lu, -1.15e300));
                lu_trip_huge.push((u + side_lu, u, -0.75e300));
            }
        }
    }
    let csc_lu_ord = CscMat::from_triplets(n_lu, n_lu, &lu_trip_ord).map_err(|e| e.to_string())?;
    let csc_lu_alt = CscMat::from_triplets(n_lu, n_lu, &lu_trip_alt).map_err(|e| e.to_string())?;
    let csc_lu_flip =
        CscMat::from_triplets(n_lu, n_lu, &lu_trip_flip).map_err(|e| e.to_string())?;
    let csc_lu_tiny =
        CscMat::from_triplets(n_lu, n_lu, &lu_trip_tiny).map_err(|e| e.to_string())?;
    let csc_lu_huge =
        CscMat::from_triplets(n_lu, n_lu, &lu_trip_huge).map_err(|e| e.to_string())?;

    let sym_lu = SymbolicSparseLu::analyze(&csc_lu_ord).map_err(|e| e.to_string())?;
    let k_lu = 17_usize;
    let lu_ws_bytes = sym_lu
        .factor_workspace_bytes()
        .map_err(|e| e.to_string())?
        .max(sym_lu.solve_workspace_bytes().map_err(|e| e.to_string())?)
        .max(
            sym_lu
                .solve_mat_workspace_bytes(k_lu)
                .map_err(|e| e.to_string())?,
        );
    let mut lu_ws = Workspace::with_capacity_bytes(lu_ws_bytes).map_err(|e| e.to_string())?;

    let mut sparse_lu =
        SparseLu::factor_with_symbolic(&sym_lu, csc_lu_ord.as_view(), 0.1, &mut lu_ws)
            .map_err(|e| e.to_string())?;
    let lu_rhs_ord: Vec<f64> = (0..n_lu).map(|i| ((i as f64) * 0.27).sin() + 1.0).collect();
    let lu_rhs_tiny: Vec<f64> = lu_rhs_ord.iter().map(|&v| v * 1e-300).collect();
    let lu_rhs_huge: Vec<f64> = lu_rhs_ord.iter().map(|&v| v * 1e300).collect();
    let mut lu_out = vec![0.0_f64; n_lu];

    let b_lu_col: Vec<f64> = (0..(n_lu * k_lu))
        .map(|idx| ((idx as f64) * 0.13).cos() + 0.25)
        .collect();
    let b_lu_col_tiny: Vec<f64> = b_lu_col.iter().map(|&v| v * 1e-300).collect();
    let b_lu_col_huge: Vec<f64> = b_lu_col.iter().map(|&v| v * 1e300).collect();
    let b_lu_row: Vec<f64> = (0..(n_lu * k_lu))
        .map(|idx| ((idx as f64) * 0.19).sin() - 0.35)
        .collect();
    let b_lu_row_tiny: Vec<f64> = b_lu_row.iter().map(|&v| v * 1e-300).collect();
    let b_lu_row_huge: Vec<f64> = b_lu_row.iter().map(|&v| v * 1e300).collect();
    let mut x_lu_col_buf = vec![0.0_f64; n_lu * k_lu];
    let mut x_lu_row_buf = vec![0.0_f64; n_lu * k_lu];

    let b_lu_col_view =
        MatRef::from_col_major_slice(&b_lu_col, n_lu, k_lu).map_err(|e| e.to_string())?;
    let b_lu_col_tiny_view =
        MatRef::from_col_major_slice(&b_lu_col_tiny, n_lu, k_lu).map_err(|e| e.to_string())?;
    let b_lu_col_huge_view =
        MatRef::from_col_major_slice(&b_lu_col_huge, n_lu, k_lu).map_err(|e| e.to_string())?;
    let b_lu_row_view =
        MatRef::from_row_major_slice(&b_lu_row, n_lu, k_lu).map_err(|e| e.to_string())?;
    let b_lu_row_tiny_view =
        MatRef::from_row_major_slice(&b_lu_row_tiny, n_lu, k_lu).map_err(|e| e.to_string())?;
    let b_lu_row_huge_view =
        MatRef::from_row_major_slice(&b_lu_row_huge, n_lu, k_lu).map_err(|e| e.to_string())?;

    // Verify immediate ordinary -> 1e-300 scale transition on a fresh factor performs 0 heap
    // allocations (confirming row_exps/col_exps are pre-reserved at factor_with_symbolic time).
    reset_alloc_count();
    sparse_lu
        .refactor_into(csc_lu_tiny.as_view(), 0.1, &mut lu_ws)
        .map_err(|e| e.to_string())?;
    check_zero_allocs(
        "SparseLu::refactor_into (first ordinary -> 1e-300 transition)",
        alloc_count(),
    )?;

    // Warm up remaining numeric variants (including pivot-flipping bail-out) so L/U factor
    // buffers reach steady-state capacity.
    sparse_lu
        .refactor_into(csc_lu_alt.as_view(), 0.1, &mut lu_ws)
        .map_err(|e| e.to_string())?;
    sparse_lu
        .refactor_into(csc_lu_flip.as_view(), 0.1, &mut lu_ws)
        .map_err(|e| e.to_string())?;
    sparse_lu
        .refactor_into(csc_lu_huge.as_view(), 0.1, &mut lu_ws)
        .map_err(|e| e.to_string())?;
    sparse_lu
        .refactor_into(csc_lu_ord.as_view(), 0.5, &mut lu_ws)
        .map_err(|e| e.to_string())?;

    // Standalone solve_into / solve_transpose_into / solve_mat_into (ordinary + 1e-300 + 1e300).
    let lu_factor_tiny =
        SparseLu::factor_with_symbolic(&sym_lu, csc_lu_tiny.as_view(), 0.1, &mut lu_ws)
            .map_err(|e| e.to_string())?;
    let lu_factor_huge =
        SparseLu::factor_with_symbolic(&sym_lu, csc_lu_huge.as_view(), 0.1, &mut lu_ws)
            .map_err(|e| e.to_string())?;

    reset_alloc_count();
    for _ in 0..6 {
        sparse_lu
            .solve_into(&lu_rhs_ord, &mut lu_out, &mut lu_ws)
            .map_err(|e| e.to_string())?;
        lu_factor_tiny
            .solve_into(&lu_rhs_tiny, &mut lu_out, &mut lu_ws)
            .map_err(|e| e.to_string())?;
        lu_factor_huge
            .solve_into(&lu_rhs_huge, &mut lu_out, &mut lu_ws)
            .map_err(|e| e.to_string())?;
    }
    check_zero_allocs(
        "SparseLu::solve_into (ordinary + 1e-300 + 1e300)",
        alloc_count(),
    )?;

    reset_alloc_count();
    for _ in 0..6 {
        sparse_lu
            .solve_transpose_into(&lu_rhs_ord, &mut lu_out, &mut lu_ws)
            .map_err(|e| e.to_string())?;
        lu_factor_tiny
            .solve_transpose_into(&lu_rhs_tiny, &mut lu_out, &mut lu_ws)
            .map_err(|e| e.to_string())?;
        lu_factor_huge
            .solve_transpose_into(&lu_rhs_huge, &mut lu_out, &mut lu_ws)
            .map_err(|e| e.to_string())?;
    }
    check_zero_allocs(
        "SparseLu::solve_transpose_into (ordinary + 1e-300 + 1e300)",
        alloc_count(),
    )?;

    reset_alloc_count();
    for _ in 0..4 {
        for (factor, b_col, b_row) in [
            (&sparse_lu, b_lu_col_view, b_lu_row_view),
            (&lu_factor_tiny, b_lu_col_tiny_view, b_lu_row_tiny_view),
            (&lu_factor_huge, b_lu_col_huge_view, b_lu_row_huge_view),
        ] {
            {
                let x_col = MatMut::from_col_major_slice_mut(&mut x_lu_col_buf, n_lu, k_lu)
                    .map_err(|e| e.to_string())?;
                factor
                    .solve_mat_into(b_col, x_col, &mut lu_ws)
                    .map_err(|e| e.to_string())?;
            }
            {
                let x_row = MatMut::from_row_major_slice_mut(&mut x_lu_row_buf, n_lu, k_lu)
                    .map_err(|e| e.to_string())?;
                factor
                    .solve_mat_into(b_row, x_row, &mut lu_ws)
                    .map_err(|e| e.to_string())?;
            }
        }
    }
    check_zero_allocs(
        "SparseLu::solve_mat_into (ColMajor & RowMajor, K=17, ordinary + 1e-300 + 1e300)",
        alloc_count(),
    )?;

    // Steady-state refactor_into cycling static-pivot hits (`ord -> alt -> ord`), pivot-flip
    // bail-out (`ord -> flip -> ord`), and extreme-scale transitions (`1e-300`, `1e300`).
    reset_alloc_count();
    for _ in 0..4 {
        // Static-pivot fast-path hit (`ord -> alt -> ord`).
        sparse_lu
            .refactor_into(csc_lu_alt.as_view(), 0.1, &mut lu_ws)
            .map_err(|e| e.to_string())?;
        sparse_lu
            .solve_into(&lu_rhs_ord, &mut lu_out, &mut lu_ws)
            .map_err(|e| e.to_string())?;

        sparse_lu
            .refactor_into(csc_lu_ord.as_view(), 0.1, &mut lu_ws)
            .map_err(|e| e.to_string())?;
        sparse_lu
            .solve_into(&lu_rhs_ord, &mut lu_out, &mut lu_ws)
            .map_err(|e| e.to_string())?;
        sparse_lu
            .solve_transpose_into(&lu_rhs_ord, &mut lu_out, &mut lu_ws)
            .map_err(|e| e.to_string())?;

        // Pivot-flip bail-out (`ord -> flip`, dynamic fallback) + recovery (`flip -> ord`).
        sparse_lu
            .refactor_into(csc_lu_flip.as_view(), 0.1, &mut lu_ws)
            .map_err(|e| e.to_string())?;
        sparse_lu
            .solve_into(&lu_rhs_ord, &mut lu_out, &mut lu_ws)
            .map_err(|e| e.to_string())?;
        sparse_lu
            .refactor_into(csc_lu_ord.as_view(), 0.5, &mut lu_ws)
            .map_err(|e| e.to_string())?;

        sparse_lu
            .refactor_into(csc_lu_tiny.as_view(), 0.1, &mut lu_ws)
            .map_err(|e| e.to_string())?;
        sparse_lu
            .solve_into(&lu_rhs_tiny, &mut lu_out, &mut lu_ws)
            .map_err(|e| e.to_string())?;
        sparse_lu
            .solve_transpose_into(&lu_rhs_tiny, &mut lu_out, &mut lu_ws)
            .map_err(|e| e.to_string())?;

        sparse_lu
            .refactor_into(csc_lu_huge.as_view(), 0.1, &mut lu_ws)
            .map_err(|e| e.to_string())?;
        sparse_lu
            .solve_into(&lu_rhs_huge, &mut lu_out, &mut lu_ws)
            .map_err(|e| e.to_string())?;
        sparse_lu
            .solve_transpose_into(&lu_rhs_huge, &mut lu_out, &mut lu_ws)
            .map_err(|e| e.to_string())?;

        sparse_lu
            .refactor_into(csc_lu_ord.as_view(), 0.1, &mut lu_ws)
            .map_err(|e| e.to_string())?;
    }
    check_zero_allocs(
        "SparseLu::refactor_into steady state (static hit + pivot-flip bail-out + 1e-300/1e300)",
        alloc_count(),
    )?;
    if lu_ws.capacity_bytes() != lu_ws_bytes {
        return Err(format!(
            "lu_ws unexpectedly grew from {lu_ws_bytes} to {}",
            lu_ws.capacity_bytes()
        ));
    }

    // Cold wide-exponent fallback path on 600-decade mixed matrix must also allocate 0 bytes.
    let csc_lu_wide = CscMat::from_triplets(
        2,
        2,
        &[(0, 0, 1e-300), (0, 1, 1e300), (1, 0, 2e-300), (1, 1, 3e300)],
    )
    .map_err(|e| e.to_string())?;
    let wide_lu = SparseLu::factor(&csc_lu_wide).map_err(|e| e.to_string())?;
    let wide_ws_bytes = wide_lu.solve_workspace_bytes().map_err(|e| e.to_string())?;
    let mut wide_ws = Workspace::with_capacity_bytes(wide_ws_bytes).map_err(|e| e.to_string())?;
    let mut wide_out = [0.0_f64; 2];

    reset_alloc_count();
    for _ in 0..8 {
        wide_lu
            .solve_into(&[2.0, 5.0], &mut wide_out, &mut wide_ws)
            .map_err(|e| e.to_string())?;
        if (wide_out[0] - 1e300).abs() > 1e286 || (wide_out[1] - 1e-300).abs() > 1e-314 {
            return Err(format!("wide SparseLu solve_into mismatch: {wide_out:?}"));
        }
        wide_lu
            .solve_transpose_into(&[3e-300, 4e300], &mut wide_out, &mut wide_ws)
            .map_err(|e| e.to_string())?;
    }
    check_zero_allocs(
        "SparseLu::{solve_into, solve_transpose_into} (600-decade wide fallback)",
        alloc_count(),
    )?;

    Ok(())
}
