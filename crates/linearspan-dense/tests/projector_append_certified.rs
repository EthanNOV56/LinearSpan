//! Standalone zero-allocation (`CountingAllocator == 0`), `0`-ULP batch-vs-incremental parity,
//! atomic fail-closed error, extreme-scale (`1e-300..1e300`), and certification-bound integration
//! tests for [`linearspan_dense::WeightedOrthogonalProjector`] incremental append/reset and
//! [`linearspan_dense::CertifiedMgs2Projector`].
//!
//! All sub-suites run sequentially from a single `#[test]` entry point so libtest spawns no
//! concurrent worker threads while measuring global allocator counters.

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering};

use linearspan_blas as _;
use linearspan_core::{Error, Mat, MatRef, Result, Workspace};
use linearspan_dense::{
    CertifiedMgs2Projector, IndicatorSubspace, Mgs2ColStatus, WeightedOrthogonalProjector,
};

struct CountingAllocator;

static ALLOC_CALLS: AtomicUsize = AtomicUsize::new(0);
static REALLOC_CALLS: AtomicUsize = AtomicUsize::new(0);
static DEALLOC_CALLS: AtomicUsize = AtomicUsize::new(0);

#[global_allocator]
static GLOBAL_ALLOC: CountingAllocator = CountingAllocator;

#[allow(
    unsafe_code,
    reason = "GlobalAlloc implementation required to verify strictly 0 heap allocations in incremental projector hot loops."
)]
// SAFETY: Delegates every allocator operation directly to `std::alloc::System` while updating
// lock-free atomic counters without re-entering the allocator.
unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        ALLOC_CALLS.fetch_add(1, Ordering::Relaxed);
        // SAFETY: Caller upholds `GlobalAlloc::alloc` layout invariants for `System`.
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        ALLOC_CALLS.fetch_add(1, Ordering::Relaxed);
        // SAFETY: Caller upholds `GlobalAlloc::alloc_zeroed` layout invariants for `System`.
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        REALLOC_CALLS.fetch_add(1, Ordering::Relaxed);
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
struct AllocCounts {
    allocs: usize,
    reallocs: usize,
    deallocs: usize,
}

fn counts() -> AllocCounts {
    AllocCounts {
        allocs: ALLOC_CALLS.load(Ordering::Relaxed),
        reallocs: REALLOC_CALLS.load(Ordering::Relaxed),
        deallocs: DEALLOC_CALLS.load(Ordering::Relaxed),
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

    fn mat_row_major(&mut self, nrows: usize, ncols: usize, scale: f64) -> Result<Mat<f64>> {
        let mut m = Mat::try_zeros_row_major(nrows, ncols)?;
        for i in 0..nrows {
            for j in 0..ncols {
                m[(i, j)] = self.next_f64() * scale;
            }
        }
        Ok(m)
    }

    fn pos_weights(&mut self, len: usize, scale: f64) -> Vec<f64> {
        (0..len).map(|_| (1.5 + self.next_f64()) * scale).collect()
    }

    fn vec(&mut self, len: usize, scale: f64) -> Vec<f64> {
        (0..len).map(|_| self.next_f64() * scale).collect()
    }
}

fn check_slice_bits_eq(got: &[f64], want: &[f64], ctx: &str) -> Result<()> {
    check(
        got.len() == want.len(),
        format!("{ctx}: length mismatch {} != {}", got.len(), want.len()),
    )?;
    for (i, (&g, &w)) in got.iter().zip(want).enumerate() {
        check(
            g.to_bits() == w.to_bits(),
            format!("{ctx}: index {i} differs (got={g:e}, want={w:e})"),
        )?;
    }
    Ok(())
}

fn check_mat_bits_eq(got: MatRef<'_, f64>, want: MatRef<'_, f64>, ctx: &str) -> Result<()> {
    check(
        got.shape() == want.shape(),
        format!(
            "{ctx}: shape mismatch {:?} != {:?}",
            got.shape(),
            want.shape()
        ),
    )?;
    let (m, n) = got.shape();
    for j in 0..n {
        for i in 0..m {
            let g = got[(i, j)];
            let w = want[(i, j)];
            check(
                g.to_bits() == w.to_bits(),
                format!("{ctx}: ({i}, {j}) differs (got={g:e}, want={w:e})"),
            )?;
        }
    }
    Ok(())
}

fn make_partition_blocks(
    dim: usize,
    num_multi: usize,
    with_singletons: bool,
) -> (Vec<usize>, usize) {
    let mut ids = vec![0_usize; dim];
    let mut next_block = 0_usize;
    let mut row = 0_usize;
    if with_singletons && dim >= 4 {
        ids[0] = next_block;
        next_block += 1;
        ids[1] = next_block;
        next_block += 1;
        // Leave one empty block ID between singletons and multi-row blocks.
        next_block += 1;
        row = 2;
    }
    let rem = dim - row;
    let active_multi = num_multi.min(rem / 2).max(1);
    for (k, slot) in ids[row..].iter_mut().enumerate() {
        *slot = next_block + (k % active_multi);
    }
    let total_blocks = next_block + active_multi + 2;
    (ids, total_blocks)
}

struct ParityCase<'a> {
    dim: usize,
    k: usize,
    ind: IndicatorSubspace<'a>,
    weights: Option<&'a [f64]>,
    row_major: bool,
    inject_collinear: bool,
    seed: u64,
}

fn check_wop_zero_ulp_parity(case: &ParityCase<'_>, label: &str) -> Result<()> {
    let mut rng = Rng(case.seed);
    let mut basis = if case.row_major {
        rng.mat_row_major(case.dim, case.k, 2.0)?
    } else {
        rng.mat(case.dim, case.k, 2.0)
    };
    if case.inject_collinear && case.k >= 4 {
        // Column 2 is a linear combination of columns 0 and 1; column k - 1 is identically zero.
        for i in 0..case.dim {
            basis[(i, 2)] = 1.5 * basis[(i, 0)] - 0.75 * basis[(i, 1)];
            basis[(i, case.k - 1)] = 0.0;
        }
    }

    let batch =
        WeightedOrthogonalProjector::build(case.dim, case.ind, case.weights, basis.as_ref(), None)?;
    let mut inc =
        WeightedOrthogonalProjector::with_capacity(case.dim, case.ind, case.weights, case.k, None)?;
    check(
        inc.capacity_cols() == case.k,
        format!("{label}: capacity_cols"),
    )?;
    check(
        inc.tolerance().to_bits() == 1e-18_f64.to_bits(),
        format!("{label}: default tolerance"),
    )?;

    let ws_bytes = WeightedOrthogonalProjector::append_col_workspace_bytes(case.dim, case.k)?;
    let mut ws = Workspace::with_capacity_bytes(ws_bytes)?;
    let mut col_buf = vec![0.0_f64; case.dim];
    let mut accepted_count = 0_usize;

    for j in 0..case.k {
        for (i, slot) in col_buf.iter_mut().enumerate() {
            *slot = basis[(i, j)];
        }
        let accepted = if j % 2 == 0 {
            inc.append_col_in_place(&col_buf, &mut ws)?
        } else {
            inc.append_col_in_place_with_frame(&col_buf, ws.scope())?
        };
        if accepted {
            accepted_count += 1;
        }
        if case.inject_collinear && case.k >= 4 && (j == 2 || j == case.k - 1) {
            check(
                !accepted,
                format!("{label}: expected collinear/zero col {j} rejected"),
            )?;
        }
    }

    check(
        inc.basis_rank() == accepted_count,
        format!("{label}: accepted_count"),
    )?;
    check(
        inc.basis_rank() == batch.basis_rank(),
        format!("{label}: basis_rank"),
    )?;
    check(
        inc.indicator_rank() == batch.indicator_rank(),
        format!("{label}: indicator_rank"),
    )?;
    check(
        inc.complement_dim() == batch.complement_dim(),
        format!("{label}: complement_dim"),
    )?;
    check(
        inc.workspace_bytes() == batch.workspace_bytes(),
        format!("{label}: workspace_bytes"),
    )?;

    let y = rng.vec(case.dim, 3.0);
    let y_batch = batch.project(&y)?;
    let y_inc = inc.project(&y)?;
    check_slice_bits_eq(y_inc.as_slice(), y_batch.as_slice(), label)?;

    let y_mat = rng.mat(case.dim, 5, 2.5);
    let m_batch = batch.project_mat(y_mat.as_ref())?;
    let m_inc = inc.project_mat(y_mat.as_ref())?;
    check_mat_bits_eq(m_inc.as_ref(), m_batch.as_ref(), label)
}

fn suite_wop_zero_ulp_parity() -> Result<()> {
    let (compact_ids, compact_nb) = make_partition_blocks(48, 7, true);
    let (csr_ids, csr_nb) = make_partition_blocks(600, 270, true);
    let mut rng = Rng(0x6201_0001);
    let w48 = rng.pos_weights(48, 1.0);
    let w600 = rng.pos_weights(600, 1.0);

    // Sweep remainder widths (k = 1, 2, 3), exact 4-wide (4), mixed (5, 7), small/large boundary
    // (8, 9, 12), both layouts, unweighted/weighted, and all 4 IndicatorBackend variants.
    for &k in &[1_usize, 2, 3, 4, 5, 7, 8, 9, 12] {
        for &row_major in &[false, true] {
            for (w_label, w_opt) in [("unweighted", None), ("weighted", Some(w48.as_slice()))] {
                let tag = format!("k={k}_rm={row_major}_{w_label}");
                check_wop_zero_ulp_parity(
                    &ParityCase {
                        dim: 48,
                        k,
                        ind: IndicatorSubspace::None,
                        weights: w_opt,
                        row_major,
                        inject_collinear: k >= 5,
                        seed: 0x1000 + (k as u64) * 17,
                    },
                    &format!("none_{tag}"),
                )?;
                check_wop_zero_ulp_parity(
                    &ParityCase {
                        dim: 48,
                        k,
                        ind: IndicatorSubspace::Constant,
                        weights: w_opt,
                        row_major,
                        inject_collinear: k >= 5,
                        seed: 0x2000 + (k as u64) * 19,
                    },
                    &format!("const_{tag}"),
                )?;
                check_wop_zero_ulp_parity(
                    &ParityCase {
                        dim: 48,
                        k,
                        ind: IndicatorSubspace::Partition {
                            block_ids: &compact_ids,
                            num_blocks: compact_nb,
                        },
                        weights: w_opt,
                        row_major,
                        inject_collinear: k >= 5,
                        seed: 0x3000 + (k as u64) * 23,
                    },
                    &format!("compact_{tag}"),
                )?;
            }
        }
    }

    // CSR partition (> 256 multi-row blocks) across k = 1, 3, 4, 9.
    for &k in &[1_usize, 3, 4, 9] {
        for (w_label, w_opt) in [("unweighted", None), ("weighted", Some(w600.as_slice()))] {
            check_wop_zero_ulp_parity(
                &ParityCase {
                    dim: 600,
                    k,
                    ind: IndicatorSubspace::Partition {
                        block_ids: &csr_ids,
                        num_blocks: csr_nb,
                    },
                    weights: w_opt,
                    row_major: k % 2 == 1,
                    inject_collinear: k >= 4,
                    seed: 0x4000 + (k as u64) * 29,
                },
                &format!("csr_k={k}_{w_label}"),
            )?;
        }
    }
    Ok(())
}

fn suite_wop_mixed_extreme_and_reset_retains_qw() -> Result<()> {
    let dim = 24;
    let mut rng = Rng(0x6202_0001);
    let ord_w = rng.pos_weights(dim, 1.0);
    let ext_w = rng.pos_weights(dim, 1e-220);
    let (part_ids, part_nb) = make_partition_blocks(dim, 4, false);

    // Mixed ordinary and extreme-scale columns: ordinary -> 1e250 -> 1e-250 -> ordinary.
    let mut basis = Mat::zeros(dim, 4);
    for i in 0..dim {
        basis[(i, 0)] = rng.next_f64();
        basis[(i, 1)] = rng.next_f64() * 1e250;
        basis[(i, 2)] = rng.next_f64() * 1e-250;
        basis[(i, 3)] = rng.next_f64() * 0.5;
    }
    let y = rng.vec(dim, 1.0);

    for (label, ind, w_opt) in [
        (
            "none_ord_w",
            IndicatorSubspace::None,
            Some(ord_w.as_slice()),
        ),
        (
            "const_ext_w",
            IndicatorSubspace::Constant,
            Some(ext_w.as_slice()),
        ),
        (
            "part_ord_w",
            IndicatorSubspace::Partition {
                block_ids: &part_ids,
                num_blocks: part_nb,
            },
            Some(ord_w.as_slice()),
        ),
    ] {
        let batch = WeightedOrthogonalProjector::build(dim, ind, w_opt, basis.as_ref(), None)?;
        let mut inc = WeightedOrthogonalProjector::with_capacity(dim, ind, w_opt, 4, None)?;
        let ws_bytes = WeightedOrthogonalProjector::append_col_workspace_bytes(dim, 4)?;
        let mut ws = Workspace::with_capacity_bytes(ws_bytes)?;
        let mut col = vec![0.0; dim];
        for j in 0..4 {
            for (i, slot) in col.iter_mut().enumerate() {
                *slot = basis[(i, j)];
            }
            check(
                inc.append_col_in_place(&col, &mut ws)?,
                format!("{label}: col {j} must be accepted"),
            )?;
        }
        check(
            inc.basis_rank() == batch.basis_rank(),
            format!("{label}: basis_rank"),
        )?;
        check_slice_bits_eq(
            inc.project(&y)?.as_slice(),
            batch.project(&y)?.as_slice(),
            label,
        )?;
    }

    // Trigger ordinary_q: true -> false transition with extreme-ratio weights inside safe window
    // and subnormal/huge basis column, then reset() and re-append ordinary columns with 0 allocs
    // and 0 deallocs.
    let mut wide_ord_w = vec![1e30_f64; dim];
    wide_ord_w[0] = 1e-30;
    let mut proj = WeightedOrthogonalProjector::with_capacity(
        dim,
        IndicatorSubspace::None,
        Some(&wide_ord_w),
        3,
        None,
    )?;
    let mut extreme_col = vec![0.0_f64; dim];
    extreme_col[0] = 1.0;
    extreme_col[1] = 1e-200;
    let ord_col0 = rng.vec(dim, 1.0);
    let ord_col1 = rng.vec(dim, 1.0);
    let ws_bytes = WeightedOrthogonalProjector::append_col_workspace_bytes(dim, 3)?
        .max(WeightedOrthogonalProjector::project_workspace_bytes(3)?);
    let mut ws = Workspace::with_capacity_bytes(ws_bytes)?;
    let mut y_ip = y.clone();

    let before = counts();
    let ok_ext = proj.append_col_in_place(&extreme_col, &mut ws)?;
    let ok_0 = proj.append_col_in_place(&ord_col0, &mut ws)?;
    proj.project_in_place(&mut y_ip, &mut ws)?;
    proj.reset();
    let rank_after_reset = proj.basis_rank();
    let cap_after_reset = proj.capacity_cols();
    let ok_r0 = proj.append_col_in_place(&ord_col0, &mut ws)?;
    let ok_r1 = proj.append_col_in_place(&ord_col1, &mut ws)?;
    y_ip.copy_from_slice(&y);
    proj.project_in_place(&mut y_ip, &mut ws)?;
    let after = counts();

    check(ok_ext && ok_0 && ok_r0 && ok_r1, "expected all accepted")?;
    check(rank_after_reset == 0, "reset must zero basis_rank")?;
    check(cap_after_reset == 3, "reset must preserve capacity_cols")?;
    check(
        after == before,
        format!(
            "extreme transition + reset + re-append must perform 0 allocs/reallocs/deallocs: before={before:?}, after={after:?}"
        ),
    )?;

    let ord_mat = Mat::from_fn(
        dim,
        2,
        |i, j| if j == 0 { ord_col0[i] } else { ord_col1[i] },
    );
    let ref_proj = WeightedOrthogonalProjector::build(
        dim,
        IndicatorSubspace::None,
        Some(&wide_ord_w),
        ord_mat.as_ref(),
        None,
    )?;
    check_slice_bits_eq(&y_ip, ref_proj.project(&y)?.as_slice(), "post_reset")
}

struct ZeroAllocCase<'a> {
    label: &'a str,
    dim: usize,
    cap: usize,
    ind: IndicatorSubspace<'a>,
    weights: Option<&'a [f64]>,
}

fn suite_wop_zero_alloc_hot_loops() -> Result<()> {
    let mut rng = Rng(0x6203_0001);
    let (compact_ids, compact_nb) = make_partition_blocks(64, 8, true);
    let (csr_ids, csr_nb) = make_partition_blocks(560, 260, true);
    let w64 = rng.pos_weights(64, 1.0);
    let w560 = rng.pos_weights(560, 1.0);

    let configs = [
        ZeroAllocCase {
            label: "none_small_unw",
            dim: 64,
            cap: 6,
            ind: IndicatorSubspace::None,
            weights: None,
        },
        ZeroAllocCase {
            label: "none_large_w",
            dim: 64,
            cap: 12,
            ind: IndicatorSubspace::None,
            weights: Some(&w64),
        },
        ZeroAllocCase {
            label: "const_large_w",
            dim: 64,
            cap: 12,
            ind: IndicatorSubspace::Constant,
            weights: Some(&w64),
        },
        ZeroAllocCase {
            label: "compact_large_w",
            dim: 64,
            cap: 12,
            ind: IndicatorSubspace::Partition {
                block_ids: &compact_ids,
                num_blocks: compact_nb,
            },
            weights: Some(&w64),
        },
        ZeroAllocCase {
            label: "csr_large_w",
            dim: 560,
            cap: 11,
            ind: IndicatorSubspace::Partition {
                block_ids: &csr_ids,
                num_blocks: csr_nb,
            },
            weights: Some(&w560),
        },
    ];

    for cfg in &configs {
        let mut proj = WeightedOrthogonalProjector::with_capacity(
            cfg.dim,
            cfg.ind,
            cfg.weights,
            cfg.cap,
            None,
        )?;
        let cols: Vec<Vec<f64>> = (0..cfg.cap).map(|_| rng.vec(cfg.dim, 1.5)).collect();
        let y_src = rng.vec(cfg.dim, 2.0);
        let mut y_ip = y_src.clone();
        let y_mat = rng.mat(cfg.dim, 4, 1.0);
        let mut y_mat_out = Mat::zeros(cfg.dim, 4);

        let ws_bytes = WeightedOrthogonalProjector::append_col_workspace_bytes(cfg.dim, cfg.cap)?
            .max(WeightedOrthogonalProjector::project_workspace_bytes(
                cfg.cap,
            )?)
            .max(WeightedOrthogonalProjector::mat_project_workspace_bytes(
                cfg.dim, cfg.cap, 4,
            )?);
        let mut ws = Workspace::with_capacity_bytes(ws_bytes)?;

        let mut all_ok = true;
        let before = counts();
        for cycle in 0..3 {
            proj.reset();
            all_ok &= proj.basis_rank() == 0;
            for (j, col) in cols.iter().enumerate() {
                let ok = if (cycle + j) % 2 == 0 {
                    proj.append_col_in_place(col, &mut ws)?
                } else {
                    proj.append_col_in_place_with_frame(col, ws.scope())?
                };
                all_ok &= ok;
            }
            y_ip.copy_from_slice(&y_src);
            proj.project_in_place(&mut y_ip, &mut ws)?;
            y_ip.copy_from_slice(&y_src);
            proj.project_in_place_with_frame(&mut y_ip, ws.scope())?;
            proj.project_mat_into_with_frame(y_mat.as_ref(), y_mat_out.as_mut(), ws.scope())?;
        }
        let after = counts();
        check(
            all_ok,
            format!("{}: rejected column in hot loop", cfg.label),
        )?;
        check(
            after == before,
            format!(
                "{}: expected 0 heap allocations/reallocs/deallocs: before={before:?}, after={after:?}",
                cfg.label
            ),
        )?;
    }
    Ok(())
}

fn suite_wop_fail_closed_and_atomic() -> Result<()> {
    // 1. with_capacity validation errors.
    check(
        matches!(
            WeightedOrthogonalProjector::with_capacity(
                4,
                IndicatorSubspace::None,
                Some(&[1.0, 2.0]),
                2,
                None
            ),
            Err(Error::DimensionMismatch { .. })
        ),
        "weights length mismatch",
    )?;
    check(
        matches!(
            WeightedOrthogonalProjector::with_capacity(
                4,
                IndicatorSubspace::Partition {
                    block_ids: &[0, 1],
                    num_blocks: 2
                },
                None,
                2,
                None
            ),
            Err(Error::DimensionMismatch { .. })
        ),
        "block_ids length mismatch",
    )?;
    check(
        matches!(
            WeightedOrthogonalProjector::with_capacity(
                4,
                IndicatorSubspace::Partition {
                    block_ids: &[0, 1, 2, 0],
                    num_blocks: 2
                },
                None,
                2,
                None
            ),
            Err(Error::InvalidInput { .. })
        ),
        "block_id out of range",
    )?;
    check(
        matches!(
            WeightedOrthogonalProjector::with_capacity(
                3,
                IndicatorSubspace::None,
                Some(&[1.0, f64::NAN, -1.0]),
                2,
                None
            ),
            Err(Error::NonFiniteInput { index: 1, .. })
        ),
        "non-finite weight precedence",
    )?;
    check(
        matches!(
            WeightedOrthogonalProjector::with_capacity(
                3,
                IndicatorSubspace::None,
                Some(&[1.0, 0.0, 2.0]),
                2,
                None
            ),
            Err(Error::InvalidInput { .. })
        ),
        "non-positive weight",
    )?;
    check(
        matches!(
            WeightedOrthogonalProjector::with_capacity(
                3,
                IndicatorSubspace::None,
                None,
                2,
                Some(f64::INFINITY)
            ),
            Err(Error::NonFiniteInput { .. })
        ),
        "non-finite tol",
    )?;
    check(
        matches!(
            WeightedOrthogonalProjector::with_capacity(
                3,
                IndicatorSubspace::None,
                None,
                2,
                Some(-1e-6)
            ),
            Err(Error::InvalidInput { .. })
        ),
        "negative tol",
    )?;
    check(
        matches!(
            WeightedOrthogonalProjector::with_capacity(
                usize::MAX / 2,
                IndicatorSubspace::None,
                None,
                4,
                None
            ),
            Err(Error::InvalidInput { .. })
        ),
        "byte size overflow",
    )?;

    // 2. Edge cases: dim == 0, max_basis_cols == 0, complement_dim == 0, tol >= 1.0.
    check(
        WeightedOrthogonalProjector::append_col_workspace_bytes(0, 4)? == 0,
        "append ws bytes dim == 0",
    )?;
    check(
        WeightedOrthogonalProjector::append_col_workspace_bytes(16, 0)? == 0,
        "append ws bytes cap == 0",
    )?;
    let mut empty_dim =
        WeightedOrthogonalProjector::with_capacity(0, IndicatorSubspace::None, None, 2, None)?;
    let mut ws = Workspace::new();
    check(
        !empty_dim.append_col_in_place(&[], &mut ws)?,
        "dim == 0 append returns false",
    )?;

    let mut zero_cap =
        WeightedOrthogonalProjector::with_capacity(4, IndicatorSubspace::None, None, 0, None)?;
    check(
        matches!(
            zero_cap.append_col_in_place(&[1.0, 2.0, 3.0, 4.0], &mut ws),
            Err(Error::InvalidInput { .. })
        ),
        "zero cap rejects append",
    )?;

    let mut full_comp =
        WeightedOrthogonalProjector::with_capacity(2, IndicatorSubspace::Constant, None, 2, None)?;
    check(
        full_comp.append_col_in_place(&[1.0, -1.0], &mut ws)?,
        "first col fills complement",
    )?;
    check(full_comp.complement_dim() == 0, "complement_dim == 0")?;
    // complement_dim == 0 with spare logical capacity returns Ok(false) (matching build).
    check(
        !full_comp.append_col_in_place(&[2.0, -1.0], &mut ws)?,
        "saturated complement returns false",
    )?;

    let mut high_tol =
        WeightedOrthogonalProjector::with_capacity(4, IndicatorSubspace::None, None, 2, Some(1.0))?;
    check(
        !high_tol.append_col_in_place(&[1.0, 0.0, 0.0, 0.0], &mut ws)?,
        "tol >= 1.0 returns false",
    )?;

    // 3. Atomic preservation on every error in append_col_in_place[_with_frame].
    let mut proj = WeightedOrthogonalProjector::with_capacity(
        5,
        IndicatorSubspace::Constant,
        Some(&[1.0, 2.0, 1.0, 3.0, 1.5]),
        2,
        None,
    )?;
    let c0 = [1.0, -1.0, 0.5, 2.0, -0.5];
    let c1 = [0.5, 1.5, -2.0, 0.25, 1.0];
    let y = [3.0, -2.0, 1.0, 4.0, -1.5];
    check(proj.append_col_in_place(&c0, &mut ws)?, "accept c0")?;
    let snap_after_c0 = proj.project(&y)?;

    check(
        matches!(
            proj.append_col_in_place(&[1.0, 2.0], &mut ws),
            Err(Error::DimensionMismatch {
                expected: 5,
                actual: 2,
                ..
            })
        ),
        "dim mismatch",
    )?;
    check(
        matches!(
            proj.append_col_in_place(&[1.0, 2.0, f64::NAN, 4.0, 5.0], &mut ws),
            Err(Error::NonFiniteInput { name, index: 2 }) if name == "col"
        ),
        "non-finite col",
    )?;
    let mut tiny_ws = Workspace::new();
    check(
        matches!(
            proj.append_col_in_place_with_frame(&c1, tiny_ws.scope()),
            Err(Error::AllocationFailed { .. })
        ),
        "undersized frame",
    )?;
    check(proj.basis_rank() == 1, "basis_rank untouched after errors")?;
    check_slice_bits_eq(
        proj.project(&y)?.as_slice(),
        snap_after_c0.as_slice(),
        "atomic_after_errors",
    )?;

    // Fill capacity and verify capacity-exhausted InvalidInput leaves state untouched.
    check(proj.append_col_in_place(&c1, &mut ws)?, "accept c1")?;
    let snap_full = proj.project(&y)?;
    check(
        matches!(
            proj.append_col_in_place(&[1.0, 0.0, -1.0, 2.0, 0.5], &mut ws),
            Err(Error::InvalidInput { .. })
        ),
        "capacity exhausted",
    )?;
    check(proj.basis_rank() == 2, "basis_rank untouched at cap")?;
    check_slice_bits_eq(
        proj.project(&y)?.as_slice(),
        snap_full.as_slice(),
        "atomic_after_cap_exhausted",
    )
}

fn verify_cert_invariants(
    cert: &CertifiedMgs2Projector,
    weights: Option<&[f64]>,
    y: &[f64],
    label: &str,
) -> Result<()> {
    let m = cert.dim();
    let r = cert.basis_rank();
    let q = cert.basis();
    let r_fac = cert.r_factor();
    let r_inv = cert.r_inv_factor();
    check(q.shape() == (m, r), format!("{label}: basis shape"))?;
    check(r_fac.shape() == (r, r), format!("{label}: r_factor shape"))?;
    check(
        r_inv.shape() == (r, r),
        format!("{label}: r_inv_factor shape"),
    )?;
    check(
        cert.col_scale_exponents().len() == r,
        format!("{label}: scale_exps"),
    )?;
    check(
        cert.kept_columns().len() == r,
        format!("{label}: kept_columns"),
    )?;
    check(
        cert.row_leverage_sq().len() == m,
        format!("{label}: row_leverage_sq"),
    )?;

    // 1. Check ||Q^T W Q - I_r||_F <= orthogonality_defect().
    let mut gram_err_sq = 0.0_f64;
    for a in 0..r {
        for b in 0..r {
            let mut dot = 0.0_f64;
            for i in 0..m {
                let wi = weights.map_or(1.0, |w| w[i]);
                dot += wi * q[(i, a)] * q[(i, b)];
            }
            let diff = if a == b { dot - 1.0 } else { dot };
            gram_err_sq += diff * diff;
        }
    }
    let gram_err = gram_err_sq.sqrt();
    check(
        gram_err <= cert.orthogonality_defect() + 1e-15,
        format!(
            "{label}: gram_err={gram_err:e} exceeded phi_q={:e}",
            cert.orthogonality_defect()
        ),
    )?;
    check(
        cert.orthogonality_defect() < 1e-13,
        format!(
            "{label}: phi_q too large: {:e}",
            cert.orthogonality_defect()
        ),
    )?;

    // 2. Check R * R_inv ~= I_r and r_inv_norm_bound() >= ||R_inv||_F / sqrt(r).
    if r > 0 {
        let mut z_frob_sq = 0.0_f64;
        for a in 0..r {
            for b in 0..r {
                let mut prod = 0.0_f64;
                for c in 0..r {
                    prod += r_fac[(a, c)] * r_inv[(c, b)];
                }
                let want = if a == b { 1.0 } else { 0.0 };
                check(
                    (prod - want).abs() <= 1e-11,
                    format!("{label}: (R * R_inv)[{a},{b}] = {prod:e} != {want}"),
                )?;
                z_frob_sq += r_inv[(a, b)] * r_inv[(a, b)];
            }
        }
        let lower_spec = z_frob_sq.sqrt() / (r as f64).sqrt();
        check(
            cert.r_inv_norm_bound() >= lower_spec * (1.0 - 1e-12),
            format!(
                "{label}: omega_r={:e} < lower_spec={lower_spec:e}",
                cert.r_inv_norm_bound()
            ),
        )?;
    }

    // 3. Check row_leverage_sq[i] == sum_j Q[i,j]^2 and sum_i w_i * row_leverage_sq[i] ~= r.
    let mut trace_h = 0.0_f64;
    for i in 0..m {
        let mut sq = 0.0_f64;
        for j in 0..r {
            sq += q[(i, j)] * q[(i, j)];
        }
        check(
            (cert.row_leverage_sq()[i] - sq).abs() <= 1e-13 * (1.0 + sq),
            format!("{label}: row_leverage_sq[{i}] mismatch"),
        )?;
        let wi = weights.map_or(1.0, |w| w[i]);
        trace_h += wi * cert.row_leverage_sq()[i];
    }
    check(
        (trace_h - r as f64).abs() <= 1e-12 * (1.0 + r as f64),
        format!("{label}: trace(H)={trace_h} != r={r}"),
    )?;

    // 4. Check certified projection and W-orthogonality of y_perp to Q.
    let (y_perp, delta) = cert.project_certified(y)?;
    let y_plain = cert.project(y)?;
    check_slice_bits_eq(y_perp.as_slice(), y_plain.as_slice(), label)?;
    for (i, &di) in delta.as_slice().iter().enumerate() {
        check(
            di.is_finite() && di >= 0.0,
            format!("{label}: delta[{i}] not finite non-negative: {di}"),
        )?;
    }
    let y_norm = y.iter().map(|v| v * v).sum::<f64>().sqrt();
    for j in 0..r {
        let mut dot = 0.0_f64;
        for i in 0..m {
            let wi = weights.map_or(1.0, |w| w[i]);
            dot += wi * q[(i, j)] * y_perp[i];
        }
        check(
            dot.abs() <= 1e-12 * (1.0 + y_norm),
            format!("{label}: y_perp not W-orthogonal to q_{j}: dot={dot:e}"),
        )?;
    }
    Ok(())
}

fn suite_certified_parity_and_bounds() -> Result<()> {
    let mut rng = Rng(0x6204_0001);
    let dim = 40;
    let weights = rng.pos_weights(dim, 1.0);
    let y = rng.vec(dim, 2.5);
    let y_mat = rng.mat(dim, 6, 2.0);

    for &k in &[5_usize, 11_usize] {
        for (w_label, w_opt) in [("unweighted", None), ("weighted", Some(weights.as_slice()))] {
            let label = format!("cert_k={k}_{w_label}");
            let mut basis = rng.mat(dim, k, 2.0);
            // Inject collinear column at index 2 and exact zero at index k - 1.
            for i in 0..dim {
                basis[(i, 2)] = 2.0 * basis[(i, 0)] - 0.5 * basis[(i, 1)];
                basis[(i, k - 1)] = 0.0;
            }

            let batch = CertifiedMgs2Projector::build(dim, w_opt, basis.as_ref(), None)?;
            check(
                batch.build_col_statuses().len() == k,
                format!("{label}: status count"),
            )?;
            check(
                !batch.build_col_statuses()[2].is_accepted(),
                format!("{label}: col 2 rejected"),
            )?;
            check(
                !batch.build_col_statuses()[k - 1].is_accepted(),
                format!("{label}: col k-1 rejected"),
            )?;

            let mut inc = CertifiedMgs2Projector::with_capacity(dim, w_opt, k, None)?;
            check(inc.capacity_cols() == k, format!("{label}: capacity_cols"))?;
            check(
                inc.tolerance().to_bits() == CertifiedMgs2Projector::DEFAULT_REL_TOL.to_bits(),
                format!("{label}: default tol"),
            )?;
            check(
                inc.build_col_statuses().is_empty(),
                format!("{label}: empty build_col_statuses"),
            )?;

            let ws_bytes = CertifiedMgs2Projector::append_col_workspace_bytes(dim, k)?;
            let mut ws = Workspace::with_capacity_bytes(ws_bytes)?;
            let mut col = vec![0.0; dim];

            for j in 0..k {
                for (i, slot) in col.iter_mut().enumerate() {
                    *slot = basis[(i, j)];
                }
                let st = if j % 2 == 0 {
                    inc.append_col_in_place(&col, &mut ws)?
                } else {
                    inc.append_col_in_place_with_frame(&col, ws.scope())?
                };
                check(
                    st == batch.build_col_statuses()[j],
                    format!("{label}: status mismatch col {j}"),
                )?;
                if j == 2 || j == k - 1 {
                    check(
                        matches!(st, Mgs2ColStatus::RankDeficient { .. }),
                        format!("{label}: expected RankDeficient col {j}"),
                    )?;
                    check(
                        st.residual_norm() >= 0.0 && st.scaled_norm() >= 0.0,
                        format!("{label}: non-negative norms"),
                    )?;
                } else {
                    check(
                        st.is_accepted(),
                        format!("{label}: expected accepted col {j}"),
                    )?;
                    check(
                        st.residual_norm() > 0.0 && st.scaled_norm() > 0.0,
                        format!("{label}: positive norms"),
                    )?;
                    let _ = st.scale_exp();
                }
            }

            check(
                inc.basis_rank() == batch.basis_rank(),
                format!("{label}: basis_rank"),
            )?;
            check(
                inc.complement_dim() == batch.complement_dim(),
                format!("{label}: complement_dim"),
            )?;
            check(
                inc.col_scale_exponents() == batch.col_scale_exponents(),
                format!("{label}: scale_exponents"),
            )?;
            check(
                inc.kept_columns() == batch.kept_columns(),
                format!("{label}: kept_columns"),
            )?;
            check(
                inc.orthogonality_defect().to_bits() == batch.orthogonality_defect().to_bits(),
                format!("{label}: orthogonality_defect"),
            )?;
            check(
                inc.r_inv_norm_bound().to_bits() == batch.r_inv_norm_bound().to_bits(),
                format!("{label}: r_inv_norm_bound"),
            )?;
            check_slice_bits_eq(inc.row_leverage_sq(), batch.row_leverage_sq(), &label)?;
            check_mat_bits_eq(inc.basis(), batch.basis(), &label)?;
            check_mat_bits_eq(inc.r_factor(), batch.r_factor(), &label)?;
            check_mat_bits_eq(inc.r_inv_factor(), batch.r_inv_factor(), &label)?;

            verify_cert_invariants(&inc, w_opt, &y, &label)?;

            // Multi-RHS 0-ULP parity with single-vector project().
            let m_proj = inc.project_mat(y_mat.as_ref())?;
            let mut m_into = Mat::zeros(dim, 6);
            let mat_ws_bytes = inc.project_mat_workspace_bytes(6)?;
            let mut mat_ws = Workspace::with_capacity_bytes(mat_ws_bytes)?;
            inc.project_mat_into(y_mat.as_ref(), m_into.as_mut(), &mut mat_ws)?;
            check_mat_bits_eq(m_into.as_ref(), m_proj.as_ref(), &label)?;
            for c in 0..6 {
                for (i, slot) in col.iter_mut().enumerate() {
                    *slot = y_mat[(i, c)];
                }
                let single = inc.project(&col)?;
                for i in 0..dim {
                    check(
                        m_proj[(i, c)].to_bits() == single[i].to_bits(),
                        format!("{label}: project_mat col {c} row {i} != project"),
                    )?;
                }
            }
        }
    }

    // build_full_rank succeeds on full-rank and fails closed on collinear basis.
    let full = rng.mat(dim, 4, 1.0);
    let cert_fr =
        CertifiedMgs2Projector::build_full_rank(dim, Some(&weights), full.as_ref(), None)?;
    check(cert_fr.basis_rank() == 4, "build_full_rank rank == 4")?;
    let mut dup = full;
    for i in 0..dim {
        dup[(i, 3)] = dup[(i, 0)] + dup[(i, 1)];
    }
    check(
        matches!(
            CertifiedMgs2Projector::build_full_rank(dim, Some(&weights), dup.as_ref(), None),
            Err(Error::SingularMatrix { .. })
        ),
        "build_full_rank rejects collinear",
    )?;

    // Extreme-scale equilibration test (1e-250, 1e250, weighted 1e-200).
    let ext_w = rng.pos_weights(dim, 1e-200);
    let mut ext_basis = Mat::zeros(dim, 3);
    for i in 0..dim {
        ext_basis[(i, 0)] = rng.next_f64() * 1e-250;
        ext_basis[(i, 1)] = rng.next_f64() * 1e250;
        ext_basis[(i, 2)] = rng.next_f64();
    }
    let cert_ext = CertifiedMgs2Projector::build(dim, Some(&ext_w), ext_basis.as_ref(), None)?;
    check(cert_ext.basis_rank() == 3, "extreme basis rank == 3")?;
    check(
        cert_ext.orthogonality_defect().is_finite() && cert_ext.orthogonality_defect() < 1e-13,
        "extreme orthogonality_defect",
    )?;
    check(
        cert_ext.r_inv_norm_bound().is_finite() && cert_ext.r_inv_norm_bound() > 0.0,
        "extreme r_inv_norm_bound",
    )?;
    let (ye, de) = cert_ext.project_certified(&y)?;
    for (&yv, &dv) in ye.as_slice().iter().zip(de.as_slice()) {
        check(yv.is_finite(), "extreme y_perp finite")?;
        check(dv.is_finite() && dv >= 0.0, "extreme delta finite >= 0")?;
    }
    Ok(())
}

fn suite_certified_zero_alloc_and_atomic() -> Result<()> {
    let mut rng = Rng(0x6205_0001);
    let dim = 48;
    let weights = rng.pos_weights(dim, 1.0);
    let y_src = rng.vec(dim, 2.0);
    let y_mat = rng.mat(dim, 5, 1.5);

    for &cap in &[6_usize, 12_usize] {
        for (label, w_opt) in [("unweighted", None), ("weighted", Some(weights.as_slice()))] {
            let mut cert = CertifiedMgs2Projector::with_capacity(dim, w_opt, cap, None)?;
            let cols: Vec<Vec<f64>> = (0..cap).map(|_| rng.vec(dim, 1.5)).collect();
            let mut y_ip = y_src.clone();
            let mut delta_out = vec![0.0; dim];
            let mut mat_out = Mat::zeros(dim, 5);

            let ws_bytes = CertifiedMgs2Projector::append_col_workspace_bytes(dim, cap)?
                .max(CertifiedMgs2Projector::project_workspace_bytes(cap)?)
                .max(CertifiedMgs2Projector::mat_project_workspace_bytes(cap, 5)?);
            let mut ws = Workspace::with_capacity_bytes(ws_bytes)?;

            let mut all_ok = true;
            let before = counts();
            for cycle in 0..3 {
                cert.reset();
                all_ok &= cert.basis_rank() == 0;
                for (j, col) in cols.iter().enumerate() {
                    let st = if (cycle + j) % 2 == 0 {
                        cert.append_col_in_place(col, &mut ws)?
                    } else {
                        cert.append_col_in_place_with_frame(col, ws.scope())?
                    };
                    all_ok &= st.is_accepted();
                }
                y_ip.copy_from_slice(&y_src);
                cert.project_in_place(&mut y_ip, &mut ws)?;
                y_ip.copy_from_slice(&y_src);
                cert.project_in_place_with_frame(&mut y_ip, ws.scope())?;
                y_ip.copy_from_slice(&y_src);
                cert.project_certified_in_place(&mut y_ip, &mut delta_out, &mut ws)?;
                y_ip.copy_from_slice(&y_src);
                cert.project_certified_in_place_with_frame(&mut y_ip, &mut delta_out, ws.scope())?;
                cert.project_mat_into(y_mat.as_ref(), mat_out.as_mut(), &mut ws)?;
                cert.project_mat_into_with_frame(y_mat.as_ref(), mat_out.as_mut(), ws.scope())?;
            }
            let after = counts();
            check(all_ok, format!("cert_{label}_cap={cap}: rejected col"))?;
            check(
                after == before,
                format!(
                    "cert_{label}_cap={cap}: expected 0 heap allocations/reallocs/deallocs: before={before:?}, after={after:?}"
                ),
            )?;
        }
    }

    // Atomic error preservation on CertifiedMgs2Projector.
    let mut cert =
        CertifiedMgs2Projector::with_capacity(5, Some(&[1.0, 2.0, 1.0, 1.5, 2.5]), 2, None)?;
    let c0 = [1.0, -1.0, 0.5, 2.0, -0.5];
    let c1 = [0.25, 1.5, -2.0, 0.5, 1.0];
    let y5 = [3.0, -1.0, 2.0, 4.0, -2.0];
    let mut ws =
        Workspace::with_capacity_bytes(CertifiedMgs2Projector::append_col_workspace_bytes(5, 2)?)?;
    check(
        cert.append_col_in_place(&c0, &mut ws)?.is_accepted(),
        "accept c0",
    )?;
    let snap = cert.project_certified(&y5)?;

    check(
        matches!(
            cert.append_col_in_place(&[1.0, 2.0], &mut ws),
            Err(Error::DimensionMismatch { .. })
        ),
        "cert dim mismatch",
    )?;
    check(
        matches!(
            cert.append_col_in_place(&[1.0, f64::NAN, 0.0, 0.0, 0.0], &mut ws),
            Err(Error::NonFiniteInput { index: 1, .. })
        ),
        "cert non-finite",
    )?;
    let mut tiny = Workspace::new();
    check(
        matches!(
            cert.append_col_in_place_with_frame(&c1, tiny.scope()),
            Err(Error::AllocationFailed { .. })
        ),
        "cert undersized frame",
    )?;
    let mut y5_ip = y5;
    let mut short_delta = [0.0; 3];
    check(
        matches!(
            cert.project_certified_in_place(&mut y5_ip, &mut short_delta, &mut ws),
            Err(Error::DimensionMismatch { .. })
        ),
        "cert delta_out len mismatch",
    )?;
    check_slice_bits_eq(&y5_ip, &y5, "cert_delta_dim_mismatch_atomic")?;

    check(cert.basis_rank() == 1, "cert basis_rank untouched")?;
    let after_err = cert.project_certified(&y5)?;
    check_slice_bits_eq(after_err.0.as_slice(), snap.0.as_slice(), "cert_atomic_y")?;
    check_slice_bits_eq(after_err.1.as_slice(), snap.1.as_slice(), "cert_atomic_d")?;

    check(
        cert.append_col_in_place(&c1, &mut ws)?.is_accepted(),
        "accept c1",
    )?;
    check(
        matches!(
            cert.append_col_in_place(&[1.0, 0.0, -1.0, 0.5, 2.0], &mut ws),
            Err(Error::InvalidInput { .. })
        ),
        "cert capacity exhausted",
    )?;
    check(cert.basis_rank() == 2, "cert basis_rank == 2 at cap")
}

fn pow2_int(exp: i32) -> f64 {
    f64::from_bits(((1023 + exp) as u64) << 52)
}

fn suite_certified_issue63_and_extreme_zero_alloc() -> Result<()> {
    // 1. Issue #63 exact reproducer (m = 64, k = 3, kappa ~ 1e9) across [1e-200..1e160]
    //    with CountingAllocator == 0 on project_certified_in_place (r <= 8 -> 0 ws bytes).
    let m = 64;
    let eps = pow2_int(-30);
    let mut basis = Mat::<f64>::zeros(m, 3);
    for i in 0..m {
        let b0 = 1.0_f64;
        let b1 = if i % 2 == 0 { 1.0 } else { -1.0 };
        let d = match i % 3 {
            0 => eps,
            1 => -eps,
            _ => 0.0,
        };
        basis[(i, 0)] = b0;
        basis[(i, 1)] = b1;
        basis[(i, 2)] = b0 + d;
    }
    let proj = CertifiedMgs2Projector::build_full_rank(m, None, basis.as_ref(), Some(1e-12))?;
    check(proj.workspace_bytes() == 0, "r=3 requires 0 ws bytes")?;

    let mut y_buf = vec![0.0_f64; m];
    let mut d_buf = vec![0.0_f64; m];
    let mut ws = Workspace::new();
    let scales = [1e-200_f64, 1e-180, 1e-154, 1e-150, 1.0, 1e150, 1e154, 1e160];

    let before = counts();
    let mut all_sound = true;
    for &scale in &scales {
        for (i, slot) in y_buf.iter_mut().enumerate() {
            *slot = scale * 1.5 * (basis[(i, 0)] - basis[(i, 2)]);
        }
        proj.project_certified_in_place(&mut y_buf, &mut d_buf, &mut ws)?;
        for (&yi, &di) in y_buf.iter().zip(&d_buf) {
            all_sound &= di.is_finite() && yi.abs() <= di;
        }

        for (i, slot) in y_buf.iter_mut().enumerate() {
            *slot = scale * basis[(i, 0)];
        }
        proj.project_certified_in_place(&mut y_buf, &mut d_buf, &mut ws)?;
        for (&yi, &di) in y_buf.iter().zip(&d_buf) {
            all_sound &= di.is_finite() && yi.abs() <= di;
        }
    }
    let after = counts();
    check(
        all_sound,
        "Issue #63 extreme-scale certified bounds violated",
    )?;
    check(
        after == before,
        format!(
            "Issue #63 project_certified_in_place must perform 0 heap allocs: before={before:?}, after={after:?}"
        ),
    )?;

    // 2. Subnormal y boundary with CountingAllocator == 0.
    let a5 = Mat::from_col_major_slice(&[1.0, 2.0, 3.0, 4.0, 5.0], 5, 1)?;
    let p5 = CertifiedMgs2Projector::build_full_rank(5, None, a5.as_ref(), None)?;
    let s_min = pow2_int(-1022);
    let mut y5 = [s_min, 2.0 * s_min, 3.0 * s_min, 4.0 * s_min, 5.0 * s_min];
    let mut d5 = [0.0_f64; 5];
    let b5 = counts();
    p5.project_certified_in_place(&mut y5, &mut d5, &mut ws)?;
    let a5_cnt = counts();
    check(
        a5_cnt == b5,
        "subnormal project_certified_in_place must allocate 0",
    )?;
    for (i, (&yi, &di)) in y5.iter().zip(&d5).enumerate() {
        check(
            di.is_finite() && yi.abs() <= di,
            format!(
                "subnormal bound violated at {i}: |y|={:e}, d={di:e}",
                yi.abs()
            ),
        )?;
    }

    // 3. Extreme weights (2^-1022, 2^1022) and premature -s_w scaling (2^-900 / 2^-700, 2^900 / 2^700).
    let b4 = Mat::from_col_major_slice(&[1.0, 1.0, 1.0, 1.0], 4, 1)?;
    for (w_exp, y_exp) in [(-1022, 0), (1022, 0), (-900, -700), (900, 700)] {
        let w4 = [pow2_int(w_exp); 4];
        let p4 = CertifiedMgs2Projector::build_full_rank(4, Some(&w4), b4.as_ref(), None)?;
        check(
            p4.r_inv_norm_bound().is_finite() && p4.r_inv_norm_bound() > 0.0,
            format!("omega_r invalid for w_exp={w_exp}"),
        )?;
        let sc = pow2_int(y_exp);
        let y4 = [sc, sc, -2.0 * sc, 0.0];
        let (yp4, d4) = p4.project_certified(&y4)?;
        for i in 0..4 {
            check(
                d4[i].is_finite() && (yp4[i] - y4[i]).abs() <= d4[i],
                format!("extreme weight/y bound violated ({w_exp},{y_exp}) at {i}"),
            )?;
        }
    }

    // 4. Wide weights [2^1020; 16, 2^-1020] build + zero-alloc project_certified_in_place.
    let mut w_wide = vec![pow2_int(1020); 16];
    w_wide.push(pow2_int(-1020));
    let b_wide = Mat::from_fn(17, 1, |_, _| 1.0);
    let p_wide = CertifiedMgs2Projector::build_full_rank(17, Some(&w_wide), b_wide.as_ref(), None)?;
    let mut y_wide = vec![1.0_f64; 17];
    let mut d_wide = vec![0.0_f64; 17];
    let bw = counts();
    p_wide.project_certified_in_place(&mut y_wide, &mut d_wide, &mut ws)?;
    let aw = counts();
    check(
        aw == bw,
        "wide-weight project_certified_in_place must allocate 0",
    )?;
    for (i, (&yi, &di)) in y_wide.iter().zip(&d_wide).enumerate() {
        check(
            di.is_finite() && yi.abs() <= di,
            format!("wide-weight bound violated at {i}"),
        )?;
    }
    Ok(())
}

#[test]
fn projector_append_and_certified_mgs2_suite() -> Result<()> {
    suite_wop_zero_ulp_parity()?;
    suite_wop_mixed_extreme_and_reset_retains_qw()?;
    suite_wop_zero_alloc_hot_loops()?;
    suite_wop_fail_closed_and_atomic()?;
    suite_certified_parity_and_bounds()?;
    suite_certified_zero_alloc_and_atomic()?;
    suite_certified_issue63_and_extreme_zero_alloc()
}
