//! Comprehensive small-order (`d = 0..65`, focusing on `15..=33`), general-stride/layout,
//! opposite-triangle `NaN`-isolation, extreme-scale/subnormal fallback, and strictly
//! `CountingAllocator == 0` integration tests for triangular BLAS-2/3 (`trmm_*`, `trsm_*`,
//! `trmv_*`, `syr_into`, `syr2_into`).
//!
//! All sub-suites run sequentially from a single `#[test]` entry point so libtest spawns no
//! concurrent worker threads that could introduce channel allocations during `CountingAllocator`
//! hot-loop verification.
#![allow(
    clippy::unwrap_used,
    reason = "integration test fixtures have statically valid shapes and finite inputs"
)]

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering};

use linearspan_blas::{
    syr_into, syr2_into, trmm_lower_left_in_place, trmm_lower_left_into, trmm_lower_lower_in_place,
    trmm_lower_lower_into, trmm_lower_t_right_in_place, trmm_lower_t_right_into,
    trmm_workspace_bytes, trmv_lower_in_place, trmv_lower_t_in_place, trsm_lower_left_in_place,
    trsm_lower_t_left_in_place, trsm_lower_t_right_in_place, trsm_unit_lower_left_in_place,
    trsm_upper_left_in_place, trsm_upper_right_in_place, trsm_upper_t_left_in_place,
    trsv_lower_in_place, trsv_lower_t_in_place, trsv_unit_lower_in_place, trsv_upper_in_place,
    trsv_upper_t_in_place,
};
use linearspan_core::{Error, Mat, MatMut, MatRef, Par, Workspace, norm::scale_by_pow2_exp};

struct CountingAllocator;

static ALLOC_CALLS: AtomicUsize = AtomicUsize::new(0);
static REALLOC_CALLS: AtomicUsize = AtomicUsize::new(0);
static DEALLOC_CALLS: AtomicUsize = AtomicUsize::new(0);
static ALLOC_BYTES: AtomicUsize = AtomicUsize::new(0);

#[global_allocator]
static GLOBAL_ALLOC: CountingAllocator = CountingAllocator;

#[allow(
    unsafe_code,
    reason = "GlobalAlloc implementation required to verify strictly 0 heap allocations in triangular BLAS-2/3 hot loops."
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

fn assert_mat_bits_eq(a: MatRef<'_, f64>, b: MatRef<'_, f64>, ctx: &str) {
    assert_eq!(a.shape(), b.shape(), "{ctx}: shape mismatch");
    for j in 0..a.ncols() {
        for i in 0..a.nrows() {
            assert_eq!(
                a[(i, j)].to_bits(),
                b[(i, j)].to_bits(),
                "{ctx}: bit mismatch at ({i}, {j}) for shape {:?}: {} vs {}",
                a.shape(),
                a[(i, j)],
                b[(i, j)]
            );
        }
    }
}

fn assert_mat_close(a: MatRef<'_, f64>, b: MatRef<'_, f64>, tol: f64, ctx: &str) {
    assert_eq!(a.shape(), b.shape(), "{ctx}: shape mismatch");
    for j in 0..a.ncols() {
        for i in 0..a.nrows() {
            let diff = (a[(i, j)] - b[(i, j)]).abs();
            let scale = 1.0_f64.max(a[(i, j)].abs()).max(b[(i, j)].abs());
            assert!(
                diff <= tol * scale,
                "{ctx}: mismatch at ({i}, {j}) for shape {:?}: {} vs {} (diff={diff:e})",
                a.shape(),
                a[(i, j)],
                b[(i, j)]
            );
        }
    }
}

fn make_lower_poisoned(n: usize, seed: usize) -> Mat<f64> {
    let poisons = [
        f64::NAN,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::from_bits(f64::NAN.to_bits() | 0xbeef),
    ];
    Mat::from_fn(n, n, |i, j| {
        if i < j {
            poisons[(i * 5 + j * 3 + seed) % poisons.len()]
        } else if i == j {
            2.5 + ((i * 7 + seed) % 5) as f64 * 0.25
        } else if (i + j + seed) % 7 == 1 {
            0.0 // exercise zero entries inside ordinary range screen
        } else {
            (((i * 11 + j * 17 + seed * 3) % 29) as f64 - 14.0) / 64.0
        }
    })
}

fn make_dense(m: usize, n: usize, seed: usize) -> Mat<f64> {
    Mat::from_fn(m, n, |i, j| {
        if (i * 3 + j * 5 + seed) % 11 == 1 {
            0.0
        } else {
            (((i * 13 + j * 19 + seed * 7) % 37) as f64 - 18.0) / 16.0
        }
    })
}

fn embed_strided(src: MatRef<'_, f64>, sentinel: f64) -> (Vec<f64>, usize, usize) {
    let (m, n) = src.shape();
    let rs = 2_usize;
    let cs = 2 * m.max(1) + 3;
    let buf_len = 2 + cs * n.max(1) + 4;
    let mut buf = vec![sentinel; buf_len];
    for j in 0..n {
        for i in 0..m {
            buf[1 + i * rs + j * cs] = src[(i, j)];
        }
    }
    (buf, rs, cs)
}

fn assert_padding_intact(buf: &[f64], m: usize, n: usize, rs: usize, cs: usize, sentinel: f64) {
    let mut used = vec![false; buf.len()];
    for j in 0..n {
        for i in 0..m {
            used[1 + i * rs + j * cs] = true;
        }
    }
    for (idx, &v) in buf.iter().enumerate() {
        if !used[idx] {
            assert_eq!(
                v.to_bits(),
                sentinel.to_bits(),
                "strided padding corrupted at idx={idx} for shape ({m}, {n})"
            );
        }
    }
}

fn test_trmm_small_order_parity_and_isolation() {
    let mut ws = Workspace::new();
    let sentinel = f64::from_bits(f64::NAN.to_bits() | 0x51a7);
    let leaf_max: usize = if cfg!(miri) { 16 } else { 32 };
    let sizes: &[usize] = if cfg!(miri) {
        &[0, 1, 2, 8, 15, 16, 17, 20]
    } else {
        &[
            0, 1, 2, 7, 8, 9, 15, 16, 17, 19, 20, 21, 31, 32, 33, 48, 64, 65,
        ]
    };

    for &d in sizes {
        let l_cm = make_lower_poisoned(d, d + 1);
        let l_rm = l_cm.to_row_major();
        let (l_st_buf, l_rs, l_cs) = embed_strided(l_cm.as_ref(), sentinel);
        let l_st = MatRef::from_strided_slice(&l_st_buf[1..], d, d, l_rs, l_cs).unwrap();

        let l2_cm = make_lower_poisoned(d, d + 17);
        let l2_rm = l2_cm.to_row_major();

        for &other in &[d, (d % 11) + 1] {
            let z_left_cm = make_dense(d, other, d + 3);
            let z_left_rm = z_left_cm.to_row_major();
            let (z_st_buf, z_rs, z_cs) = embed_strided(z_left_cm.as_ref(), sentinel);
            let z_left_st =
                MatRef::from_strided_slice(&z_st_buf[1..], d, other, z_rs, z_cs).unwrap();

            // Scalar reference for L * Z
            let mut oracle_left = Mat::zeros(d, other);
            for j in 0..other {
                for i in 0..d {
                    let mut sum = 0.0_f64;
                    for p in 0..=i {
                        sum = l_cm[(i, p)].mul_add(z_left_cm[(p, j)], sum);
                    }
                    oracle_left[(i, j)] = sum;
                }
            }

            let mut out_cm = Mat::from_fn(d, other, |_, _| sentinel);
            trmm_lower_left_into(
                out_cm.as_mut(),
                l_cm.as_ref(),
                z_left_cm.as_ref(),
                Par::Seq,
                &mut ws,
            )
            .unwrap();

            let mut out_rm = Mat::from_fn_row_major(d, other, |_, _| sentinel);
            trmm_lower_left_into(
                out_rm.as_mut(),
                l_rm.as_ref(),
                z_left_rm.as_ref(),
                Par::Threads(4),
                &mut ws,
            )
            .unwrap();

            let (mut out_st_buf, out_rs, out_cs) = embed_strided(out_cm.as_ref(), sentinel);
            out_st_buf.fill(sentinel);
            {
                let out_st =
                    MatMut::from_strided_slice_mut(&mut out_st_buf[1..], d, other, out_rs, out_cs)
                        .unwrap();
                trmm_lower_left_into(out_st, l_st, z_left_st, Par::Seq, &mut ws).unwrap();
            }
            assert_padding_intact(&out_st_buf, d, other, out_rs, out_cs, sentinel);
            let out_st_ref =
                MatRef::from_strided_slice(&out_st_buf[1..], d, other, out_rs, out_cs).unwrap();

            assert_mat_bits_eq(
                out_cm.as_ref(),
                out_rm.as_ref(),
                &format!("trmm_left cm vs rm d={d} n={other}"),
            );
            assert_mat_bits_eq(
                out_cm.as_ref(),
                out_st_ref,
                &format!("trmm_left cm vs strided d={d} n={other}"),
            );
            if d <= leaf_max {
                assert_mat_bits_eq(
                    out_cm.as_ref(),
                    oracle_left.as_ref(),
                    &format!("trmm_left leaf oracle d={d} n={other}"),
                );
            } else {
                assert_mat_close(
                    out_cm.as_ref(),
                    oracle_left.as_ref(),
                    1e-12,
                    &format!("trmm_left blocked oracle d={d} n={other}"),
                );
            }

            // In-place left across CM, RM, strided
            let mut ip_cm = z_left_cm.clone();
            trmm_lower_left_in_place(l_cm.as_ref(), ip_cm.as_mut(), Par::Seq, &mut ws).unwrap();
            let mut ip_rm = z_left_rm.clone();
            trmm_lower_left_in_place(l_rm.as_ref(), ip_rm.as_mut(), Par::Threads(4), &mut ws)
                .unwrap();
            let mut ip_st_buf = z_st_buf.clone();
            {
                let ip_st =
                    MatMut::from_strided_slice_mut(&mut ip_st_buf[1..], d, other, z_rs, z_cs)
                        .unwrap();
                trmm_lower_left_in_place(l_st, ip_st, Par::Seq, &mut ws).unwrap();
            }
            assert_padding_intact(&ip_st_buf, d, other, z_rs, z_cs, sentinel);
            let ip_st_ref =
                MatRef::from_strided_slice(&ip_st_buf[1..], d, other, z_rs, z_cs).unwrap();
            assert_mat_bits_eq(ip_cm.as_ref(), out_cm.as_ref(), "trmm_left_ip cm");
            assert_mat_bits_eq(ip_rm.as_ref(), out_cm.as_ref(), "trmm_left_ip rm");
            assert_mat_bits_eq(ip_st_ref, out_cm.as_ref(), "trmm_left_ip strided");

            // Right transposed: Z_r (other x d) * L^T
            let z_right_cm = make_dense(other, d, d + 9);
            let mut out_r_cm = Mat::from_fn(other, d, |_, _| sentinel);
            trmm_lower_t_right_into(
                out_r_cm.as_mut(),
                z_right_cm.as_ref(),
                l_cm.as_ref(),
                Par::Seq,
                &mut ws,
            )
            .unwrap();
            let mut out_r_rm = Mat::from_fn_row_major(other, d, |_, _| sentinel);
            trmm_lower_t_right_into(
                out_r_rm.as_mut(),
                z_right_cm.to_row_major().as_ref(),
                l_rm.as_ref(),
                Par::Threads(4),
                &mut ws,
            )
            .unwrap();
            let mut ip_r_cm = z_right_cm.clone();
            trmm_lower_t_right_in_place(l_cm.as_ref(), ip_r_cm.as_mut(), Par::Seq, &mut ws)
                .unwrap();
            let mut ip_r_rm = z_right_cm.to_row_major();
            trmm_lower_t_right_in_place(l_rm.as_ref(), ip_r_rm.as_mut(), Par::Threads(4), &mut ws)
                .unwrap();
            assert_mat_bits_eq(out_r_cm.as_ref(), out_r_rm.as_ref(), "trmm_right cm vs rm");
            assert_mat_bits_eq(ip_r_cm.as_ref(), out_r_cm.as_ref(), "trmm_right_ip cm");
            assert_mat_bits_eq(ip_r_rm.as_ref(), out_r_cm.as_ref(), "trmm_right_ip rm");
        }

        // Lower x Lower: L1 * L2 (into & in-place across CM, RM, strided)
        let mut oracle_ll = Mat::zeros(d, d);
        for j in 0..d {
            for i in j..d {
                let mut sum = 0.0_f64;
                for p in j..=i {
                    sum = l_cm[(i, p)].mul_add(l2_cm[(p, j)], sum);
                }
                oracle_ll[(i, j)] = sum;
            }
        }
        let mut ll_cm = Mat::from_fn(d, d, |_, _| sentinel);
        trmm_lower_lower_into(
            ll_cm.as_mut(),
            l_cm.as_ref(),
            l2_cm.as_ref(),
            Par::Seq,
            &mut ws,
        )
        .unwrap();
        let mut ll_rm = Mat::from_fn_row_major(d, d, |_, _| sentinel);
        trmm_lower_lower_into(
            ll_rm.as_mut(),
            l_rm.as_ref(),
            l2_rm.as_ref(),
            Par::Threads(4),
            &mut ws,
        )
        .unwrap();
        let mut ll_ip_cm = l2_cm.clone();
        trmm_lower_lower_in_place(l_cm.as_ref(), ll_ip_cm.as_mut(), Par::Seq, &mut ws).unwrap();
        let mut ll_ip_rm = l2_rm.clone();
        trmm_lower_lower_in_place(l_rm.as_ref(), ll_ip_rm.as_mut(), Par::Threads(4), &mut ws)
            .unwrap();
        let (mut ll_st_buf, ll_rs, ll_cs) = embed_strided(l2_cm.as_ref(), sentinel);
        {
            let ll_st =
                MatMut::from_strided_slice_mut(&mut ll_st_buf[1..], d, d, ll_rs, ll_cs).unwrap();
            trmm_lower_lower_in_place(l_st, ll_st, Par::Seq, &mut ws).unwrap();
        }
        assert_padding_intact(&ll_st_buf, d, d, ll_rs, ll_cs, sentinel);
        let ll_st_ref = MatRef::from_strided_slice(&ll_st_buf[1..], d, d, ll_rs, ll_cs).unwrap();

        assert_mat_bits_eq(ll_cm.as_ref(), ll_rm.as_ref(), "trmm_ll cm vs rm");
        assert_mat_bits_eq(ll_ip_cm.as_ref(), ll_cm.as_ref(), "trmm_ll_ip cm");
        assert_mat_bits_eq(ll_ip_rm.as_ref(), ll_cm.as_ref(), "trmm_ll_ip rm");
        assert_mat_bits_eq(ll_st_ref, ll_cm.as_ref(), "trmm_ll_ip strided");
        if d <= leaf_max {
            assert_mat_bits_eq(
                ll_cm.as_ref(),
                oracle_ll.as_ref(),
                &format!("trmm_ll leaf oracle d={d}"),
            );
        } else {
            assert_mat_close(
                ll_cm.as_ref(),
                oracle_ll.as_ref(),
                1e-12,
                &format!("trmm_ll blocked oracle d={d}"),
            );
        }
        for j in 0..d {
            for i in 0..j {
                assert_eq!(ll_cm[(i, j)].to_bits(), 0);
            }
        }
    }
}

fn solve_trsv_cols(mut b: Mat<f64>, solve_col: impl Fn(&mut [f64])) -> Mat<f64> {
    let (m, n) = b.shape();
    let mut col = vec![0.0_f64; m];
    for j in 0..n {
        for i in 0..m {
            col[i] = b[(i, j)];
        }
        solve_col(&mut col);
        for i in 0..m {
            b[(i, j)] = col[i];
        }
    }
    b
}

fn test_trsm_small_order_parity_and_isolation() {
    let mut ws = Workspace::new();
    let sentinel = f64::from_bits(f64::NAN.to_bits() | 0x7a7a);
    let trsm_leaf: usize = if cfg!(miri) { 16 } else { 32 };
    let sizes: &[usize] = if cfg!(miri) {
        &[0, 1, 2, 8, 15, 16, 17, 20]
    } else {
        &[
            0, 1, 2, 7, 8, 9, 15, 16, 17, 19, 20, 21, 31, 32, 33, 48, 64, 65,
        ]
    };

    for &d in sizes {
        let l_cm = make_lower_poisoned(d, d + 5);
        let l_rm = l_cm.to_row_major();
        let u_cm = l_cm.as_ref().transpose().to_owned_mat();
        let u_rm = u_cm.to_row_major();
        let mut l_unit_cm = l_cm.clone();
        for i in 0..d {
            l_unit_cm[(i, i)] = f64::NAN; // unit diagonal must never read diagonal
        }
        let l_unit_rm = l_unit_cm.to_row_major();
        let (l_st_buf, l_rs, l_cs) = embed_strided(l_cm.as_ref(), sentinel);
        let l_st = MatRef::from_strided_slice(&l_st_buf[1..], d, d, l_rs, l_cs).unwrap();
        let (u_st_buf, u_rs, u_cs) = embed_strided(u_cm.as_ref(), sentinel);
        let u_st = MatRef::from_strided_slice(&u_st_buf[1..], d, d, u_rs, u_cs).unwrap();

        // Exercise both square (d x d, hitting d = 20 > 16 compact path) and narrow/wide RHS.
        let nrhs_list: &[usize] = if d == 20 {
            &[1, 5, 16, 20, 32, 33]
        } else {
            &[d.min(20), (d % 9) + 1]
        };
        for &nrhs in nrhs_list {
            let b_left = make_dense(d, nrhs, d + nrhs + 11);

            // Reference solutions via BLAS-2 trsv (exact column-by-column oracle).
            let ref_ll = solve_trsv_cols(b_left.clone(), |c| {
                trsv_lower_in_place(l_cm.as_ref(), c).unwrap();
            });
            let ref_ll_rm = solve_trsv_cols(b_left.clone(), |c| {
                trsv_lower_in_place(l_rm.as_ref(), c).unwrap();
            });
            let ref_ul = solve_trsv_cols(b_left.clone(), |c| {
                trsv_unit_lower_in_place(l_unit_cm.as_ref(), c).unwrap();
            });
            let ref_ul_rm = solve_trsv_cols(b_left.clone(), |c| {
                trsv_unit_lower_in_place(l_unit_rm.as_ref(), c).unwrap();
            });
            let ref_lt = solve_trsv_cols(b_left.clone(), |c| {
                trsv_lower_t_in_place(l_cm.as_ref(), c).unwrap();
            });
            let ref_u = solve_trsv_cols(b_left.clone(), |c| {
                trsv_upper_in_place(u_cm.as_ref(), c).unwrap();
            });
            let ref_u_rm = solve_trsv_cols(b_left.clone(), |c| {
                trsv_upper_in_place(u_rm.as_ref(), c).unwrap();
            });
            let ref_ut = solve_trsv_cols(b_left.clone(), |c| {
                trsv_upper_t_in_place(u_cm.as_ref(), c).unwrap();
            });

            // 1. Lower left across CM, RM, strided
            let mut s_cm = b_left.clone();
            trsm_lower_left_in_place(l_cm.as_ref(), s_cm.as_mut(), Par::Seq, &mut ws).unwrap();
            let mut s_rm = b_left.to_row_major();
            trsm_lower_left_in_place(l_rm.as_ref(), s_rm.as_mut(), Par::Threads(4), &mut ws)
                .unwrap();
            let (mut s_st_buf, b_rs, b_cs) = embed_strided(b_left.as_ref(), sentinel);
            {
                let s_st = MatMut::from_strided_slice_mut(&mut s_st_buf[1..], d, nrhs, b_rs, b_cs)
                    .unwrap();
                trsm_lower_left_in_place(l_st, s_st, Par::Seq, &mut ws).unwrap();
            }
            assert_padding_intact(&s_st_buf, d, nrhs, b_rs, b_cs, sentinel);
            let s_st_ref = MatRef::from_strided_slice(&s_st_buf[1..], d, nrhs, b_rs, b_cs).unwrap();
            if d <= trsm_leaf {
                assert_mat_bits_eq(
                    s_cm.as_ref(),
                    ref_ll.as_ref(),
                    &format!("trsm_lower_left cm vs trsv d={d} n={nrhs}"),
                );
                let want_rm = if nrhs == 1 { &ref_ll_rm } else { &ref_ll };
                assert_mat_bits_eq(
                    s_rm.as_ref(),
                    want_rm.as_ref(),
                    &format!("trsm_lower_left rm vs trsv d={d} n={nrhs}"),
                );
                assert_mat_bits_eq(
                    s_st_ref,
                    ref_ll.as_ref(),
                    &format!("trsm_lower_left st vs trsv d={d} n={nrhs}"),
                );
            } else {
                assert_mat_close(s_cm.as_ref(), ref_ll.as_ref(), 1e-11, "trsm_lower_left cm");
                assert_mat_close(s_rm.as_ref(), ref_ll.as_ref(), 1e-11, "trsm_lower_left rm");
                assert_mat_close(s_st_ref, ref_ll.as_ref(), 1e-11, "trsm_lower_left st");
            }

            // 2. Unit lower left (poisoned diag + strict upper)
            let mut su_cm = b_left.clone();
            trsm_unit_lower_left_in_place(l_unit_cm.as_ref(), su_cm.as_mut(), Par::Seq, &mut ws)
                .unwrap();
            let mut su_rm = b_left.to_row_major();
            trsm_unit_lower_left_in_place(
                l_unit_rm.as_ref(),
                su_rm.as_mut(),
                Par::Threads(4),
                &mut ws,
            )
            .unwrap();
            if d <= trsm_leaf {
                assert_mat_bits_eq(su_cm.as_ref(), ref_ul.as_ref(), "trsm_unit_lower cm");
                let want_ul_rm = if nrhs == 1 { &ref_ul_rm } else { &ref_ul };
                assert_mat_bits_eq(su_rm.as_ref(), want_ul_rm.as_ref(), "trsm_unit_lower rm");
            } else {
                assert_mat_close(su_cm.as_ref(), ref_ul.as_ref(), 1e-11, "trsm_unit_lower cm");
                assert_mat_close(su_rm.as_ref(), ref_ul.as_ref(), 1e-11, "trsm_unit_lower rm");
            }

            // 3. Lower transpose left: L^T X = B
            let mut slt_cm = b_left.clone();
            trsm_lower_t_left_in_place(l_cm.as_ref(), slt_cm.as_mut(), Par::Seq, &mut ws).unwrap();
            let mut slt_rm = b_left.to_row_major();
            trsm_lower_t_left_in_place(l_rm.as_ref(), slt_rm.as_mut(), Par::Threads(4), &mut ws)
                .unwrap();
            if d <= trsm_leaf {
                assert_mat_bits_eq(slt_cm.as_ref(), ref_lt.as_ref(), "trsm_lower_t_left cm");
                assert_mat_close(
                    slt_rm.as_ref(),
                    ref_lt.as_ref(),
                    1e-13,
                    "trsm_lower_t_left rm",
                );
            } else {
                assert_mat_close(
                    slt_cm.as_ref(),
                    ref_lt.as_ref(),
                    1e-11,
                    "trsm_lower_t_left cm",
                );
                assert_mat_close(
                    slt_rm.as_ref(),
                    ref_lt.as_ref(),
                    1e-11,
                    "trsm_lower_t_left rm",
                );
            }

            // 4. Upper left: U X = B (exercises both direct col-major U and direct row-major U + packed strided U!)
            let mut sup_cm = b_left.clone();
            trsm_upper_left_in_place(u_cm.as_ref(), sup_cm.as_mut(), Par::Seq, &mut ws).unwrap();
            let mut sup_rm = b_left.to_row_major();
            trsm_upper_left_in_place(u_rm.as_ref(), sup_rm.as_mut(), Par::Threads(4), &mut ws)
                .unwrap();
            let (mut sup_st_buf, _, _) = embed_strided(b_left.as_ref(), sentinel);
            {
                let sup_st =
                    MatMut::from_strided_slice_mut(&mut sup_st_buf[1..], d, nrhs, b_rs, b_cs)
                        .unwrap();
                trsm_upper_left_in_place(u_st, sup_st, Par::Seq, &mut ws).unwrap();
            }
            assert_padding_intact(&sup_st_buf, d, nrhs, b_rs, b_cs, sentinel);
            let sup_st_ref =
                MatRef::from_strided_slice(&sup_st_buf[1..], d, nrhs, b_rs, b_cs).unwrap();
            if d <= trsm_leaf {
                assert_mat_bits_eq(sup_cm.as_ref(), ref_u.as_ref(), "trsm_upper_left cm");
                assert_mat_bits_eq(sup_rm.as_ref(), ref_u_rm.as_ref(), "trsm_upper_left rm");
                assert_mat_close(sup_st_ref, ref_u.as_ref(), 1e-13, "trsm_upper_left st");
            } else {
                assert_mat_close(sup_cm.as_ref(), ref_u.as_ref(), 1e-11, "trsm_upper_left cm");
                assert_mat_close(sup_rm.as_ref(), ref_u.as_ref(), 1e-11, "trsm_upper_left rm");
                assert_mat_close(sup_st_ref, ref_u.as_ref(), 1e-11, "trsm_upper_left st");
            }

            // 5. Upper transpose left: U^T X = B
            let mut sut_cm = b_left.clone();
            trsm_upper_t_left_in_place(u_cm.as_ref(), sut_cm.as_mut(), Par::Seq, &mut ws).unwrap();
            let mut sut_rm = b_left.to_row_major();
            trsm_upper_t_left_in_place(u_rm.as_ref(), sut_rm.as_mut(), Par::Threads(4), &mut ws)
                .unwrap();
            assert_mat_close(
                sut_cm.as_ref(),
                ref_ut.as_ref(),
                1e-11,
                "trsm_upper_t_left cm",
            );
            assert_mat_close(
                sut_rm.as_ref(),
                ref_ut.as_ref(),
                1e-11,
                "trsm_upper_t_left rm",
            );

            // 6. Right lower^T: X L^T = B (CM, RM with both CM and RM L, and strided!)
            let b_right = make_dense(nrhs, d, d + nrhs + 23);
            let mut ref_rlt = b_right.clone();
            for j in 0..d {
                let diag = l_cm[(j, j)];
                for i in 0..nrhs {
                    let mut x = ref_rlt[(i, j)];
                    for p in 0..j {
                        x = (-l_cm[(j, p)]).mul_add(ref_rlt[(i, p)], x);
                    }
                    ref_rlt[(i, j)] = x / diag;
                }
            }

            let mut sr_cm = b_right.clone();
            trsm_lower_t_right_in_place(l_cm.as_ref(), sr_cm.as_mut(), Par::Seq, &mut ws).unwrap();
            let mut sr_rm_lcm = b_right.to_row_major();
            trsm_lower_t_right_in_place(l_cm.as_ref(), sr_rm_lcm.as_mut(), Par::Seq, &mut ws)
                .unwrap();
            let mut sr_rm_lrm = b_right.to_row_major();
            trsm_lower_t_right_in_place(
                l_rm.as_ref(),
                sr_rm_lrm.as_mut(),
                Par::Threads(4),
                &mut ws,
            )
            .unwrap();
            if d <= 64 && !cfg!(miri) || d <= 16 {
                assert_mat_bits_eq(sr_cm.as_ref(), ref_rlt.as_ref(), "trsm_right_lt cm");
                assert_mat_bits_eq(sr_rm_lcm.as_ref(), ref_rlt.as_ref(), "trsm_right_lt rm+lcm");
                assert_mat_bits_eq(sr_rm_lrm.as_ref(), ref_rlt.as_ref(), "trsm_right_lt rm+lrm");
            } else {
                assert_mat_close(sr_cm.as_ref(), ref_rlt.as_ref(), 1e-11, "trsm_right_lt cm");
                assert_mat_close(
                    sr_rm_lcm.as_ref(),
                    ref_rlt.as_ref(),
                    1e-11,
                    "trsm_right_lt rm+lcm",
                );
                assert_mat_close(
                    sr_rm_lrm.as_ref(),
                    ref_rlt.as_ref(),
                    1e-11,
                    "trsm_right_lt rm+lrm",
                );
            }

            // 7. Right upper: X U = B (CM, RM with both CM and RM U)
            let mut sru_cm = b_right.clone();
            trsm_upper_right_in_place(u_cm.as_ref(), sru_cm.as_mut(), Par::Seq, &mut ws).unwrap();
            let mut sru_rm_ucm = b_right.to_row_major();
            trsm_upper_right_in_place(u_cm.as_ref(), sru_rm_ucm.as_mut(), Par::Seq, &mut ws)
                .unwrap();
            let mut sru_rm_urm = b_right.to_row_major();
            trsm_upper_right_in_place(u_rm.as_ref(), sru_rm_urm.as_mut(), Par::Threads(4), &mut ws)
                .unwrap();
            assert_mat_close(sru_cm.as_ref(), ref_rlt.as_ref(), 1e-11, "trsm_right_u cm");
            assert_mat_close(
                sru_rm_ucm.as_ref(),
                ref_rlt.as_ref(),
                1e-11,
                "trsm_right_u rm+ucm",
            );
            assert_mat_close(
                sru_rm_urm.as_ref(),
                ref_rlt.as_ref(),
                1e-11,
                "trsm_right_u rm+urm",
            );
        }

        // Singular pivot fail-closed validation across CM, RM, and strided views.
        if d > 0 {
            let bad_idx = d / 2;
            for bad_val in [0.0, -0.0, f64::NAN, f64::INFINITY] {
                let mut l_bad = l_cm.clone();
                l_bad[(bad_idx, bad_idx)] = bad_val;
                let mut b_orig = make_dense(d, 3, d + 41);
                let saved = b_orig.clone();
                for view in [l_bad.as_ref(), l_bad.to_row_major().as_ref()] {
                    assert!(matches!(
                        trsm_lower_left_in_place(view, b_orig.as_mut(), Par::Seq, &mut ws),
                        Err(Error::SingularMatrix { .. })
                    ));
                    assert_mat_bits_eq(b_orig.as_ref(), saved.as_ref(), "singular pivot untouched");
                }
            }
        }
    }
}

fn dot_4way_ref(a: &[f64], b: &[f64]) -> f64 {
    let mut s = [0.0_f64; 4];
    let (ca, ra) = a.as_chunks::<4>();
    let (cb, rb) = b.as_chunks::<4>();
    for (x, y) in ca.iter().zip(cb.iter()) {
        for k in 0..4 {
            s[k] = x[k].mul_add(y[k], s[k]);
        }
    }
    let mut rem = 0.0_f64;
    for (&x, &y) in ra.iter().zip(rb.iter()) {
        rem = x.mul_add(y, rem);
    }
    ((s[0] + s[1]) + (s[2] + s[3])) + rem
}

fn test_trmv_and_syr_small_order_parity_and_isolation() {
    let sentinel = f64::from_bits(f64::NAN.to_bits() | 0x2468);
    let sizes: &[usize] = if cfg!(miri) {
        &[0, 1, 2, 8, 15, 16, 17, 20]
    } else {
        &[
            0, 1, 2, 7, 8, 9, 15, 16, 17, 19, 20, 21, 31, 32, 33, 48, 64, 65,
        ]
    };

    for &d in sizes {
        let l_cm = make_lower_poisoned(d, d + 31);
        let l_rm = l_cm.to_row_major();
        let (l_st_buf, l_rs, l_cs) = embed_strided(l_cm.as_ref(), sentinel);
        let l_st = MatRef::from_strided_slice(&l_st_buf[1..], d, d, l_rs, l_cs).unwrap();

        let x0: Vec<f64> = (0..d)
            .map(|i| {
                if i % 9 == 1 {
                    0.0
                } else {
                    ((i * 11 + 3) as f64 * 0.29).sin()
                }
            })
            .collect();
        let y0: Vec<f64> = (0..d).map(|i| ((i * 7 + 5) as f64 * 0.37).cos()).collect();

        // Exact 4-way dot reference for row-major trmv_lower & col-major trmv_lower_t
        let mut ref_rm_lx = x0.clone();
        for i in (0..d).rev() {
            let row: Vec<f64> = (0..=i).map(|j| l_cm[(i, j)]).collect();
            ref_rm_lx[i] = dot_4way_ref(&row, &ref_rm_lx[..=i]);
        }
        let mut ref_cm_ltx = x0.clone();
        for j in 0..d {
            let col: Vec<f64> = (j..d).map(|i| l_cm[(i, j)]).collect();
            ref_cm_ltx[j] = dot_4way_ref(&col, &ref_cm_ltx[j..d]);
        }

        let mut x_rm = x0.clone();
        trmv_lower_in_place(l_rm.as_ref(), &mut x_rm).unwrap();
        let mut x_cm = x0.clone();
        trmv_lower_in_place(l_cm.as_ref(), &mut x_cm).unwrap();
        let mut x_st = x0.clone();
        trmv_lower_in_place(l_st, &mut x_st).unwrap();
        for i in 0..d {
            assert_eq!(
                x_rm[i].to_bits(),
                ref_rm_lx[i].to_bits(),
                "trmv_lower rm 0-ULP d={d} i={i}"
            );
            assert!((x_cm[i] - ref_rm_lx[i]).abs() <= 1e-13 * (1.0 + ref_rm_lx[i].abs()));
            assert!((x_st[i] - ref_rm_lx[i]).abs() <= 1e-13 * (1.0 + ref_rm_lx[i].abs()));
        }

        let mut xt_cm = x0.clone();
        trmv_lower_t_in_place(l_cm.as_ref(), &mut xt_cm).unwrap();
        let mut xt_cm_repeat = x0.clone();
        trmv_lower_t_in_place(l_cm.as_ref(), &mut xt_cm_repeat).unwrap();
        let mut xt_rm = x0.clone();
        trmv_lower_t_in_place(l_rm.as_ref(), &mut xt_rm).unwrap();
        let mut xt_st = x0.clone();
        trmv_lower_t_in_place(l_st, &mut xt_st).unwrap();
        for i in 0..d {
            assert_eq!(
                xt_cm[i].to_bits(),
                xt_cm_repeat[i].to_bits(),
                "trmv_lower_t cm deterministic d={d} i={i}"
            );
            assert!((xt_cm[i] - ref_cm_ltx[i]).abs() <= 1e-13 * (1.0 + ref_cm_ltx[i].abs()));
            assert!((xt_rm[i] - ref_cm_ltx[i]).abs() <= 1e-13 * (1.0 + ref_cm_ltx[i].abs()));
            assert!((xt_st[i] - ref_cm_ltx[i]).abs() <= 1e-13 * (1.0 + ref_cm_ltx[i].abs()));
        }

        // syr_into and syr2_into with poisoned strict upper triangle across CM and RM
        let mut a1_cm = l_cm.clone();
        let mut a1_rm = l_rm.clone();
        syr_into(0.75, a1_cm.as_mut(), -1.25, &x0).unwrap();
        syr_into(0.75, a1_rm.as_mut(), -1.25, &x0).unwrap();
        assert_mat_bits_eq(a1_cm.as_ref(), a1_rm.as_ref(), "syr_into cm vs rm");
        for i in 0..d {
            for j in 0..d {
                assert_eq!(a1_cm[(i, j)].to_bits(), a1_cm[(j, i)].to_bits());
            }
        }

        let mut a2_cm = l_cm.clone();
        let mut a2_rm = l_rm.clone();
        syr2_into(1.0, a2_cm.as_mut(), 0.5, &x0, &y0).unwrap();
        syr2_into(1.0, a2_rm.as_mut(), 0.5, &x0, &y0).unwrap();
        assert_mat_bits_eq(a2_cm.as_ref(), a2_rm.as_ref(), "syr2_into cm vs rm");
        for i in 0..d {
            for j in 0..d {
                assert_eq!(a2_cm[(i, j)].to_bits(), a2_cm[(j, i)].to_bits());
            }
        }
    }
}

fn test_extreme_scales_subnormals_and_exact_non_finite_indices() {
    let mut ws = Workspace::new();
    let pow2 = |e: i32| scale_by_pow2_exp(1.0, e);
    let subnormal = f64::from_bits(1);

    let sizes: &[usize] = if cfg!(miri) {
        &[2, 16]
    } else {
        &[2, 16, 20, 32, 33]
    };
    for &d in sizes {
        // 1. Mix 0.0 with subnormals (1e-315) and 1e-20 * 1e-310 so fast ordinary screen MUST
        // reject and invoke exact EFT / fail-closed underflow detection without mutating output!
        let l_sub = Mat::from_fn(d, d, |i, j| {
            if i < j {
                f64::NAN
            } else if i == j {
                if i == d - 1 { 1e-20 } else { 1.0 }
            } else {
                0.0
            }
        });
        let mut z_sub = Mat::from_fn(d, d, |i, j| {
            if i == d - 1 && j == d - 1 {
                1e-310
            } else {
                0.0
            }
        });
        let mut out = Mat::from_fn(d, d, |i, j| (i * d + j + 1) as f64);
        let out_saved = out.clone();
        let z_saved = z_sub.clone();

        // 1e-20 * 1e-310 underflows below smallest subnormal -> must return NumericalInstability!
        assert!(matches!(
            trmm_lower_left_into(
                out.as_mut(),
                l_sub.as_ref(),
                z_sub.as_ref(),
                Par::Seq,
                &mut ws
            ),
            Err(Error::NumericalInstability { .. })
        ));
        assert_mat_bits_eq(
            out.as_ref(),
            out_saved.as_ref(),
            "trmm subnormal fail atomic",
        );
        assert!(matches!(
            trmm_lower_left_in_place(l_sub.as_ref(), z_sub.as_mut(), Par::Seq, &mut ws),
            Err(Error::NumericalInstability { .. })
        ));
        assert_mat_bits_eq(
            z_sub.as_ref(),
            z_saved.as_ref(),
            "trmm ip subnormal fail atomic",
        );

        // Same test on trmv_lower_in_place and trmv_lower_t_in_place:
        let mut x_sub = vec![0.0_f64; d];
        x_sub[d - 1] = 1e-310;
        let x_saved = x_sub.clone();
        assert!(matches!(
            trmv_lower_in_place(l_sub.as_ref(), &mut x_sub),
            Err(Error::NumericalInstability { .. })
        ));
        assert_eq!(x_sub, x_saved);
        assert!(matches!(
            trmv_lower_t_in_place(l_sub.as_ref(), &mut x_sub),
            Err(Error::NumericalInstability { .. })
        ));
        assert_eq!(x_sub, x_saved);

        // 2. Exact recovery across 1e±300 (2^±1000) and half-ULP subnormal addition at all orders!
        let mut l_pow = Mat::from_fn(d, d, |i, j| {
            if i < j {
                f64::NAN
            } else if i == j {
                if i == d - 1 { pow2(1000) } else { 1.0 }
            } else {
                0.0
            }
        });
        let mut z_pow = Mat::from_fn(d, d, |i, j| {
            if i == d - 1 && j == d - 1 {
                pow2(-1000)
            } else {
                0.0
            }
        });
        trmm_lower_left_into(
            out.as_mut(),
            l_pow.as_ref(),
            z_pow.as_ref(),
            Par::Seq,
            &mut ws,
        )
        .unwrap();
        assert_eq!(out[(d - 1, d - 1)], 1.0);

        let mut x_pow = vec![0.0_f64; d];
        x_pow[d - 1] = pow2(-1000);
        trmv_lower_in_place(l_pow.as_ref(), &mut x_pow).unwrap();
        assert_eq!(x_pow[d - 1], 1.0);

        // Subnormal half-ULP addition: 0.5 * u + 0.5 * u == u.
        l_pow[(d - 1, d - 1)] = 1.0;
        z_pow[(d - 1, d - 1)] = 0.0;
        l_pow[(0, 0)] = 1.0;
        l_pow[(1, 0)] = 0.5;
        l_pow[(1, 1)] = 0.5;
        z_pow[(0, 0)] = subnormal;
        z_pow[(1, 0)] = subnormal;
        trmm_lower_left_into(
            out.as_mut(),
            l_pow.as_ref(),
            z_pow.as_ref(),
            Par::Seq,
            &mut ws,
        )
        .unwrap();
        assert_eq!(out[(0, 0)], subnormal);
        assert_eq!(out[(1, 0)], subnormal);

        let mut x_half = vec![0.0_f64; d];
        x_half[0] = subnormal;
        x_half[1] = subnormal;
        trmv_lower_in_place(l_pow.as_ref(), &mut x_half).unwrap();
        assert_eq!(x_half[0], subnormal);
        assert_eq!(x_half[1], subnormal);

        // 3. Exact canonical column-major NonFiniteInput index on both CM and RM views!
        let (br, bc) = (d - 1, d / 2);
        let want_idx = bc * d + br;
        let mut l_bad = make_lower_poisoned(d, d + 7);
        l_bad[(br, bc)] = f64::NEG_INFINITY;
        let z_ok = make_dense(d, d, d + 9);
        for view in [l_bad.as_ref(), l_bad.to_row_major().as_ref()] {
            assert_eq!(
                trmm_lower_left_into(out.as_mut(), view, z_ok.as_ref(), Par::Seq, &mut ws),
                Err(Error::NonFiniteInput {
                    name: "l".to_owned(),
                    index: want_idx,
                })
            );
            let mut x_ok = vec![1.0_f64; d];
            assert_eq!(
                trmv_lower_in_place(view, &mut x_ok),
                Err(Error::NonFiniteInput {
                    name: "l".to_owned(),
                    index: want_idx,
                })
            );
            assert_eq!(
                trmv_lower_t_in_place(view, &mut x_ok),
                Err(Error::NonFiniteInput {
                    name: "l".to_owned(),
                    index: want_idx,
                })
            );
        }
    }
}

fn test_zero_alloc_small_and_blocked_triangular_hot_loops() {
    let d_small: usize = if cfg!(miri) { 16 } else { 20 };
    let d_blocked: usize = if cfg!(miri) { 19 } else { 33 };

    // 1. Small orders (d = 20 <= TRMM_NB = 32, <= TRSM_NB = 32): ZERO workspace bytes needed!
    assert_eq!(trmm_workspace_bytes(d_small, d_small, Par::Seq).unwrap(), 0);
    let mut cold_ws = Workspace::new();

    let l_cm = make_lower_poisoned(d_small, 1);
    let l_rm = l_cm.to_row_major();
    let u_cm = l_cm.as_ref().transpose().to_owned_mat();
    let u_rm = u_cm.to_row_major();
    let z_cm = make_dense(d_small, d_small, 2);
    let z_rm = z_cm.to_row_major();
    let mut out_cm = Mat::zeros(d_small, d_small);
    let mut out_rm = Mat::zeros_row_major(d_small, d_small);
    let mut ip_cm = z_cm.clone();
    let mut ip_rm = z_rm.clone();
    let mut ll_cm = l_cm.clone();
    let mut ll_rm = l_rm.clone();
    let x_vec: Vec<f64> = (0..d_small).map(|i| (i + 1) as f64 * 0.1).collect();
    let y_vec: Vec<f64> = (0..d_small).map(|i| (i + 2) as f64 * -0.05).collect();
    let mut tv = x_vec.clone();
    let mut sym_cm = Mat::identity(d_small, d_small);
    let mut sym_rm = Mat::identity(d_small, d_small).to_row_major();

    let before_small = snapshot();
    for _ in 0..4 {
        trmm_lower_left_into(
            out_cm.as_mut(),
            l_cm.as_ref(),
            z_cm.as_ref(),
            Par::Seq,
            &mut cold_ws,
        )
        .unwrap();
        trmm_lower_left_into(
            out_rm.as_mut(),
            l_rm.as_ref(),
            z_rm.as_ref(),
            Par::Seq,
            &mut cold_ws,
        )
        .unwrap();
        ip_cm.as_mut().copy_from(z_cm.as_ref()).unwrap();
        trmm_lower_left_in_place(l_cm.as_ref(), ip_cm.as_mut(), Par::Seq, &mut cold_ws).unwrap();
        ip_rm.as_mut().copy_from(z_rm.as_ref()).unwrap();
        trmm_lower_left_in_place(l_rm.as_ref(), ip_rm.as_mut(), Par::Seq, &mut cold_ws).unwrap();
        trmm_lower_t_right_into(
            out_cm.as_mut(),
            z_cm.as_ref(),
            l_cm.as_ref(),
            Par::Seq,
            &mut cold_ws,
        )
        .unwrap();
        ip_cm.as_mut().copy_from(z_cm.as_ref()).unwrap();
        trmm_lower_t_right_in_place(l_cm.as_ref(), ip_cm.as_mut(), Par::Seq, &mut cold_ws).unwrap();
        trmm_lower_lower_into(
            out_cm.as_mut(),
            l_cm.as_ref(),
            l_cm.as_ref(),
            Par::Seq,
            &mut cold_ws,
        )
        .unwrap();
        ll_cm.as_mut().copy_from(l_cm.as_ref()).unwrap();
        trmm_lower_lower_in_place(l_cm.as_ref(), ll_cm.as_mut(), Par::Seq, &mut cold_ws).unwrap();
        ll_rm.as_mut().copy_from(l_rm.as_ref()).unwrap();
        trmm_lower_lower_in_place(l_rm.as_ref(), ll_rm.as_mut(), Par::Seq, &mut cold_ws).unwrap();

        for b in [&mut ip_cm, &mut ip_rm] {
            b.as_mut().copy_from(z_cm.as_ref()).unwrap();
            trsm_lower_left_in_place(l_cm.as_ref(), b.as_mut(), Par::Seq, &mut cold_ws).unwrap();
            b.as_mut().copy_from(z_cm.as_ref()).unwrap();
            trsm_unit_lower_left_in_place(l_cm.as_ref(), b.as_mut(), Par::Seq, &mut cold_ws)
                .unwrap();
            b.as_mut().copy_from(z_cm.as_ref()).unwrap();
            trsm_lower_t_left_in_place(l_cm.as_ref(), b.as_mut(), Par::Seq, &mut cold_ws).unwrap();
            b.as_mut().copy_from(z_cm.as_ref()).unwrap();
            trsm_upper_left_in_place(u_cm.as_ref(), b.as_mut(), Par::Seq, &mut cold_ws).unwrap();
            b.as_mut().copy_from(z_cm.as_ref()).unwrap();
            trsm_upper_left_in_place(u_rm.as_ref(), b.as_mut(), Par::Seq, &mut cold_ws).unwrap();
            b.as_mut().copy_from(z_cm.as_ref()).unwrap();
            trsm_upper_t_left_in_place(u_cm.as_ref(), b.as_mut(), Par::Seq, &mut cold_ws).unwrap();
            b.as_mut().copy_from(z_cm.as_ref()).unwrap();
            trsm_lower_t_right_in_place(l_cm.as_ref(), b.as_mut(), Par::Seq, &mut cold_ws).unwrap();
            b.as_mut().copy_from(z_cm.as_ref()).unwrap();
            trsm_lower_t_right_in_place(l_rm.as_ref(), b.as_mut(), Par::Seq, &mut cold_ws).unwrap();
            b.as_mut().copy_from(z_cm.as_ref()).unwrap();
            trsm_upper_right_in_place(u_cm.as_ref(), b.as_mut(), Par::Seq, &mut cold_ws).unwrap();
        }

        tv.copy_from_slice(&x_vec);
        trmv_lower_in_place(l_cm.as_ref(), &mut tv).unwrap();
        tv.copy_from_slice(&x_vec);
        trmv_lower_in_place(l_rm.as_ref(), &mut tv).unwrap();
        tv.copy_from_slice(&x_vec);
        trmv_lower_t_in_place(l_cm.as_ref(), &mut tv).unwrap();
        tv.copy_from_slice(&x_vec);
        trmv_lower_t_in_place(l_rm.as_ref(), &mut tv).unwrap();
        syr_into(0.5, sym_cm.as_mut(), 0.25, &x_vec).unwrap();
        syr_into(0.5, sym_rm.as_mut(), 0.25, &x_vec).unwrap();
        syr2_into(0.5, sym_cm.as_mut(), 0.25, &x_vec, &y_vec).unwrap();
        syr2_into(0.5, sym_rm.as_mut(), 0.25, &x_vec, &y_vec).unwrap();
    }
    let after_small = snapshot();
    assert_eq!(cold_ws.capacity_bytes(), 0);
    assert_eq!(
        after_small, before_small,
        "small-order (d={d_small}) triangular hot loop must perform strictly 0 heap allocations"
    );

    // 2. Just above leaf boundary (d = 33 > TRMM_NB / TRSM_NB) with pre-sized Workspace:
    let bytes = trmm_workspace_bytes(d_blocked, d_blocked, Par::Seq).unwrap();
    let mut ws = Workspace::with_capacity_bytes(bytes).unwrap();
    let l_b = make_lower_poisoned(d_blocked, 3);
    let u_b = l_b.as_ref().transpose().to_owned_mat();
    let z_b = make_dense(d_blocked, d_blocked, 4);
    let mut out_b = Mat::zeros(d_blocked, d_blocked);
    let mut ip_b = z_b.clone();

    // Warm up workspace for blocked TRSM as well
    trsm_lower_left_in_place(l_b.as_ref(), ip_b.as_mut(), Par::Seq, &mut ws).unwrap();
    trsm_upper_left_in_place(u_b.as_ref(), ip_b.as_mut(), Par::Seq, &mut ws).unwrap();
    trmm_lower_left_in_place(l_b.as_ref(), ip_b.as_mut(), Par::Seq, &mut ws).unwrap();

    let before_blk = snapshot();
    for _ in 0..3 {
        trmm_lower_left_into(
            out_b.as_mut(),
            l_b.as_ref(),
            z_b.as_ref(),
            Par::Seq,
            &mut ws,
        )
        .unwrap();
        ip_b.as_mut().copy_from(z_b.as_ref()).unwrap();
        trmm_lower_left_in_place(l_b.as_ref(), ip_b.as_mut(), Par::Seq, &mut ws).unwrap();
        trmm_lower_lower_into(
            out_b.as_mut(),
            l_b.as_ref(),
            l_b.as_ref(),
            Par::Seq,
            &mut ws,
        )
        .unwrap();
        ip_b.as_mut().copy_from(z_b.as_ref()).unwrap();
        trsm_lower_left_in_place(l_b.as_ref(), ip_b.as_mut(), Par::Seq, &mut ws).unwrap();
        ip_b.as_mut().copy_from(z_b.as_ref()).unwrap();
        trsm_upper_left_in_place(u_b.as_ref(), ip_b.as_mut(), Par::Seq, &mut ws).unwrap();
    }
    let after_blk = snapshot();
    assert_eq!(
        after_blk, before_blk,
        "blocked (d={d_blocked}) triangular hot loop must perform strictly 0 heap allocations"
    );
}

#[test]
fn triangular_small_order_suite() {
    test_trmm_small_order_parity_and_isolation();
    test_trsm_small_order_parity_and_isolation();
    test_trmv_and_syr_small_order_parity_and_isolation();
    test_extreme_scales_subnormals_and_exact_non_finite_indices();
    test_zero_alloc_small_and_blocked_triangular_hot_loops();
}
