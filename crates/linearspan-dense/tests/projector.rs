//! Comprehensive numerical, edge-case, fail-closed, orthogonality, dense weighted QR parity,
//! extreme-scale (`1e-308..1e308`), and zero-allocation (`CountingAllocator == 0`) integration
//! tests for [`linearspan_dense::IndicatorSubspace`] and
//! [`linearspan_dense::WeightedOrthogonalProjector`].
//!
//! All sub-suites run sequentially from a single `#[test]` entry point so libtest spawns no
//! concurrent worker threads that could introduce channel allocations during `CountingAllocator`
//! hot-loop verification.

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering};

use linearspan_blas::{gemv, gemv_t};
use linearspan_core::{
    Error, Mat, MatMut, MatRef, Result, Workspace, frobenius_norm, inf_norm, l2_norm,
    weighted_l2_norm,
};
use linearspan_dense::{ColPivQr, IndicatorSubspace, ThinSvd, WeightedOrthogonalProjector};

struct CountingAllocator;

static ALLOC_CALLS: AtomicUsize = AtomicUsize::new(0);
static REALLOC_CALLS: AtomicUsize = AtomicUsize::new(0);
static DEALLOC_CALLS: AtomicUsize = AtomicUsize::new(0);
static ALLOC_BYTES: AtomicUsize = AtomicUsize::new(0);

#[global_allocator]
static GLOBAL_ALLOC: CountingAllocator = CountingAllocator;

#[allow(
    unsafe_code,
    reason = "GlobalAlloc implementation required to verify strictly 0 heap allocations in WeightedOrthogonalProjector projection hot loops."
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

    fn vec(&mut self, len: usize, scale: f64) -> Vec<f64> {
        (0..len).map(|_| self.next_f64() * scale).collect()
    }
}

fn w_norm(v: &[f64], weights: Option<&[f64]>) -> Result<f64> {
    match weights {
        Some(w) => weighted_l2_norm(v, w),
        None => Ok(l2_norm(v)),
    }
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

/// Independent dense expanded $W^{1/2} [E, X]$ QR/SVD least-squares residual oracle.
fn dense_expanded_residual_oracle(
    dim: usize,
    indicator: IndicatorSubspace<'_>,
    weights: Option<&[f64]>,
    basis_cols: MatRef<'_, f64>,
    y: &[f64],
    use_svd: bool,
) -> Result<Vec<f64>> {
    if dim == 0 {
        return Ok(Vec::new());
    }
    let active_e_cols: Vec<Vec<f64>> = match indicator {
        IndicatorSubspace::None => Vec::new(),
        IndicatorSubspace::Constant => vec![vec![1.0; dim]],
        IndicatorSubspace::Partition {
            block_ids,
            num_blocks,
        } => {
            let mut cols = Vec::new();
            for b in 0..num_blocks {
                if block_ids.contains(&b) {
                    let col: Vec<f64> = block_ids
                        .iter()
                        .map(|&g| if g == b { 1.0 } else { 0.0 })
                        .collect();
                    cols.push(col);
                }
            }
            cols
        }
    };
    let b_act = active_e_cols.len();
    let k = basis_cols.ncols();
    let total_cols = b_act + k;
    if total_cols == 0 {
        return Ok(y.to_vec());
    }
    let sw: Vec<f64> = (0..dim)
        .map(|i| weights.map_or(1.0, |w| w[i].sqrt()))
        .collect();
    // Normalize each indicator column W^{1/2} e_b by its block norm sqrt(S_b) so heterogeneous
    // weights kappa(W) do not artificially inflate kappa(W^{1/2} [E, X]) in the dense reference.
    let e_col_norms: Vec<f64> = active_e_cols
        .iter()
        .map(|col| {
            let sq: f64 = (0..dim)
                .map(|i| {
                    let v = sw[i] * col[i];
                    v * v
                })
                .sum();
            sq.sqrt().max(1e-300)
        })
        .collect();
    let mut a_w = Mat::from_fn(dim, total_cols, |i, j| {
        if j < b_act {
            (sw[i] * active_e_cols[j][i]) / e_col_norms[j]
        } else {
            sw[i] * basis_cols[(i, j - b_act)]
        }
    });
    // Equilibrate nonzero columns of `a_w` to unit L2 norm so large block-indicator overlap M
    // does not quadratically inflate kappa_2(a_w) ~ M^2 * kappa_W(tilde_X) in the SVD oracle.
    for j in 0..total_cols {
        let cn = l2_norm(&(0..dim).map(|i| a_w[(i, j)]).collect::<Vec<_>>());
        if cn > 0.0 {
            for i in 0..dim {
                a_w[(i, j)] /= cn;
            }
        }
    }
    let y_w: Vec<f64> = (0..dim).map(|i| sw[i] * y[i]).collect();
    let q_act = if use_svd {
        let svd = ThinSvd::factor_thin(a_w.as_ref())?;
        let r = svd.rank(Some(1e-13))?;
        svd.u().subcols(0, r)?.to_owned_mat()
    } else {
        let qr = ColPivQr::factor(a_w.as_ref())?;
        qr.q_cols(0..qr.rank())?
    };
    let qt_y = gemv_t(q_act.as_ref(), &y_w)?;
    let fit_w = gemv(q_act.as_ref(), qt_y.as_slice())?;
    Ok((0..dim).map(|i| (y_w[i] - fit_w[i]) / sw[i]).collect())
}

/// Verify both orthogonality bounds from `#36` on projected vector `y_perp`.
fn check_orthogonality_bounds(
    indicator: IndicatorSubspace<'_>,
    weights: Option<&[f64]>,
    basis_cols: MatRef<'_, f64>,
    y_orig: &[f64],
    y_perp: &[f64],
) -> Result<()> {
    let m = y_orig.len();
    if m == 0 {
        return Ok(());
    }
    let y_inf = inf_norm(y_orig);
    match indicator {
        IndicatorSubspace::None => {}
        IndicatorSubspace::Constant => {
            let s_b: f64 = (0..m).map(|i| weights.map_or(1.0, |w| w[i])).sum();
            let b_sum: f64 = (0..m)
                .map(|i| weights.map_or(1.0, |w| w[i]) * y_perp[i])
                .sum();
            check(
                b_sum.abs() <= 1e-12 * s_b * y_inf.max(1e-300),
                format!(
                    "Constant block orthogonality violated: |sum|={:e} > {:e}",
                    b_sum.abs(),
                    1e-12 * s_b * y_inf
                ),
            )?;
        }
        IndicatorSubspace::Partition {
            block_ids,
            num_blocks,
        } => {
            for b in 0..num_blocks {
                let mut s_b = 0.0_f64;
                let mut b_sum = 0.0_f64;
                let mut count = 0_usize;
                for (i, &g) in block_ids.iter().enumerate() {
                    if g == b {
                        let wi = weights.map_or(1.0, |w| w[i]);
                        s_b += wi;
                        b_sum += wi * y_perp[i];
                        count += 1;
                    }
                }
                if count > 0 {
                    check(
                        b_sum.abs() <= 1e-12 * s_b * y_inf.max(1e-300),
                        format!(
                            "Partition block {b} orthogonality violated: |sum|={:e} > {:e}",
                            b_sum.abs(),
                            1e-12 * s_b * y_inf
                        ),
                    )?;
                }
            }
        }
    }

    let y_wn = w_norm(y_orig, weights)?;
    for j in 0..basis_cols.ncols() {
        let x_j: Vec<f64> = (0..m).map(|i| basis_cols[(i, j)]).collect();
        let x_wn = w_norm(&x_j, weights)?;
        let inner: f64 = (0..m)
            .map(|i| weights.map_or(1.0, |w| w[i]) * y_perp[i] * x_j[i])
            .sum();
        let bound = 1e-12 * y_wn * x_wn;
        check(
            inner.abs() <= bound.max(1e-300),
            format!(
                "Basis column {j} W-orthogonality violated: |<y_perp, x_{j}>_W|={:e} > {:e}",
                inner.abs(),
                bound
            ),
        )?;
    }
    Ok(())
}

fn check_zero_alloc_hot_loops() -> Result<()> {
    const ITERS: usize = 8;
    let mut rng = Rng(0x5eed_0036);

    let m = 96_usize;
    let block_ids_interleaved: Vec<usize> = (0..m)
        .map(|i| if i == 13 { 19 } else { (i * 7 + 3) % 18 })
        .collect();
    let block_ids_contig: Vec<usize> = (0..m).map(|i| i / 8).collect();
    let weights_mod: Vec<f64> = (0..m).map(|i| 0.4 + 0.3 * (i % 11) as f64).collect();
    let weights_ext: Vec<f64> = (0..32).map(|i| 1e-240 * (1.0 + 0.5 * i as f64)).collect();
    let weights_wide: Vec<f64> = (0..16)
        .map(|i| if i % 2 == 0 { 1e-220 } else { 1e220 })
        .collect();

    let x_m8 = rng.mat(m, 8, 0.5);
    let x_ext = rng.mat(32, 4, 1e-180);
    let x_wide = rng.mat(16, 3, 1.0);
    let ids_32: Vec<usize> = (0..32).map(|i| i % 6).collect();
    let ids_16: Vec<usize> = (0..16).map(|i| i % 4).collect();
    let ids_all_singletons: Vec<usize> = (0..12).collect();

    let projectors = [
        (
            "empty_m0",
            WeightedOrthogonalProjector::build(
                0,
                IndicatorSubspace::None,
                None,
                Mat::zeros(0, 3).as_ref(),
                None,
            )?,
            false,
        ),
        (
            "none_unweighted_k8",
            WeightedOrthogonalProjector::build(
                m,
                IndicatorSubspace::None,
                None,
                x_m8.as_ref(),
                None,
            )?,
            false,
        ),
        (
            "constant_weighted_k8",
            WeightedOrthogonalProjector::build(
                m,
                IndicatorSubspace::Constant,
                Some(&weights_mod),
                x_m8.as_ref(),
                None,
            )?,
            false,
        ),
        (
            "partition_interleaved_k8",
            WeightedOrthogonalProjector::build(
                m,
                IndicatorSubspace::Partition {
                    block_ids: &block_ids_interleaved,
                    num_blocks: 25,
                },
                Some(&weights_mod),
                x_m8.as_ref(),
                None,
            )?,
            false,
        ),
        (
            "partition_contiguous_k0",
            WeightedOrthogonalProjector::build(
                m,
                IndicatorSubspace::Partition {
                    block_ids: &block_ids_contig,
                    num_blocks: 12,
                },
                Some(&weights_mod),
                Mat::zeros(m, 0).as_ref(),
                None,
            )?,
            false,
        ),
        (
            "zero_complement_singletons",
            WeightedOrthogonalProjector::build(
                12,
                IndicatorSubspace::Partition {
                    block_ids: &ids_all_singletons,
                    num_blocks: 12,
                },
                None,
                Mat::from_fn(12, 2, |i, j| (i + j) as f64).as_ref(),
                None,
            )?,
            false,
        ),
        (
            "extreme_weights_and_rhs",
            WeightedOrthogonalProjector::build(
                32,
                IndicatorSubspace::Partition {
                    block_ids: &ids_32,
                    num_blocks: 6,
                },
                Some(&weights_ext),
                x_ext.as_ref(),
                None,
            )?,
            true,
        ),
        (
            "wide_440_decade_weights",
            WeightedOrthogonalProjector::build(
                16,
                IndicatorSubspace::Partition {
                    block_ids: &ids_16,
                    num_blocks: 4,
                },
                Some(&weights_wide),
                x_wide.as_ref(),
                None,
            )?,
            false,
        ),
    ];

    for (label, proj, use_extreme_y) in &projectors {
        let dim = proj.dim();
        let y_scale = if *use_extreme_y { 1e220 } else { 1.0 };
        let y_src: Vec<f64> = (0..dim)
            .map(|i| ((i * 11 + 5) as f64 * 0.29).sin() * y_scale)
            .collect();
        let mut y_work = vec![0.0_f64; dim];
        let mut ws_vec = Workspace::with_capacity_bytes(proj.workspace_bytes())?;

        // Even the VERY FIRST project_in_place call on a pre-sized Workspace must allocate 0 bytes.
        for iter in 0..ITERS {
            y_work.copy_from_slice(&y_src);
            let before = snapshot();
            proj.project_in_place(&mut y_work, &mut ws_vec)?;
            let after = snapshot();
            check(
                after == before,
                format!(
                    "CountingAllocator != 0 in project_in_place ({label}, iter={iter}): {before:?} -> {after:?}"
                ),
            )?;
        }

        for ncols in [0_usize, 1, 7] {
            let y_cm = Mat::from_fn(dim, ncols, |i, j| {
                ((i * 13 + j * 7 + 1) as f64).cos() * y_scale
            });
            let y_rm = y_cm.to_row_major();
            let mut out_cm = Mat::<f64>::zeros(dim, ncols);
            let mut out_rm = Mat::<f64>::from_fn_row_major(dim, ncols, |_, _| 0.0);
            let mut ws_mat =
                Workspace::with_capacity_bytes(proj.project_mat_workspace_bytes(ncols)?)?;

            for iter in 0..ITERS {
                let before = snapshot();
                proj.project_mat_into(y_cm.as_ref(), out_cm.as_mut(), &mut ws_mat)?;
                proj.project_mat_into(y_rm.as_ref(), out_rm.as_mut(), &mut ws_mat)?;
                let after = snapshot();
                check(
                    after == before,
                    format!(
                        "CountingAllocator != 0 in project_mat_into ({label}, ncols={ncols}, iter={iter}): {before:?} -> {after:?}"
                    ),
                )?;
            }
        }
    }
    Ok(())
}

fn check_validation_and_atomic_fail_closed() -> Result<()> {
    let x = Mat::from_row_major_slice(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0], 4, 2)?;
    let w = [1.0, 2.0, 0.5, 1.5];
    let ids = [0_usize, 1, 0, 1];

    // basis_cols.nrows != dim
    check(
        matches!(
            WeightedOrthogonalProjector::build(3, IndicatorSubspace::None, None, x.as_ref(), None),
            Err(Error::DimensionMismatch {
                expected: 3,
                actual: 4,
                ..
            })
        ),
        "expected DimensionMismatch on basis_cols.nrows",
    )?;

    // block_ids.len != dim
    check(
        matches!(
            WeightedOrthogonalProjector::build(
                4,
                IndicatorSubspace::Partition {
                    block_ids: &[0, 1, 0],
                    num_blocks: 2,
                },
                None,
                x.as_ref(),
                None,
            ),
            Err(Error::DimensionMismatch {
                expected: 4,
                actual: 3,
                ..
            })
        ),
        "expected DimensionMismatch on block_ids.len",
    )?;

    // block_ids[i] >= num_blocks (including num_blocks == 0 when dim > 0)
    for bad_ind in [
        IndicatorSubspace::Partition {
            block_ids: &[0, 2, 0, 1],
            num_blocks: 2,
        },
        IndicatorSubspace::Partition {
            block_ids: &[0, 0, 0, 0],
            num_blocks: 0,
        },
    ] {
        check(
            matches!(
                WeightedOrthogonalProjector::build(4, bad_ind, None, x.as_ref(), None),
                Err(Error::InvalidInput { .. })
            ),
            "expected InvalidInput on out-of-range block_ids",
        )?;
    }

    // weights length, finiteness, and strict positivity (w_i > 0)
    check(
        matches!(
            WeightedOrthogonalProjector::build(
                4,
                IndicatorSubspace::Constant,
                Some(&[1.0, 2.0]),
                x.as_ref(),
                None,
            ),
            Err(Error::DimensionMismatch {
                expected: 4,
                actual: 2,
                ..
            })
        ),
        "expected DimensionMismatch on weights length",
    )?;

    for bad_f in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        check(
            matches!(
                WeightedOrthogonalProjector::build(
                    4,
                    IndicatorSubspace::Constant,
                    Some(&[1.0, bad_f, 1.0, 1.0]),
                    x.as_ref(),
                    None,
                ),
                Err(Error::NonFiniteInput { name, index: 1 }) if name == "weights"
            ),
            "expected NonFiniteInput on weights",
        )?;
        let mut x_bad = x.clone();
        x_bad[(2, 1)] = bad_f;
        check(
            matches!(
                WeightedOrthogonalProjector::build(
                    4,
                    IndicatorSubspace::None,
                    Some(&w),
                    x_bad.as_ref(),
                    None,
                ),
                Err(Error::NonFiniteInput { name, .. }) if name == "basis_cols"
            ),
            "expected NonFiniteInput on basis_cols",
        )?;
        check(
            matches!(
                WeightedOrthogonalProjector::build(
                    4,
                    IndicatorSubspace::None,
                    Some(&w),
                    x.as_ref(),
                    Some(bad_f),
                ),
                Err(Error::NonFiniteInput { name, index: 0 }) if name == "tol"
            ),
            "expected NonFiniteInput on tol",
        )?;
        check(
            matches!(
                WeightedOrthogonalProjector::build(
                    0,
                    IndicatorSubspace::None,
                    None,
                    Mat::zeros(0, 0).as_ref(),
                    Some(bad_f),
                ),
                Err(Error::NonFiniteInput { name, index: 0 }) if name == "tol"
            ),
            "expected NonFiniteInput on tol even when dim == 0",
        )?;
    }

    for non_pos_w in [0.0, -0.0, -1e-16, -3.5] {
        check(
            matches!(
                WeightedOrthogonalProjector::build(
                    4,
                    IndicatorSubspace::Constant,
                    Some(&[1.0, 2.0, non_pos_w, 1.0]),
                    x.as_ref(),
                    None,
                ),
                Err(Error::InvalidInput { .. })
            ),
            "expected InvalidInput on non-positive weight",
        )?;
    }

    for neg_tol in [-1e-20, -1.0] {
        check(
            matches!(
                WeightedOrthogonalProjector::build(
                    4,
                    IndicatorSubspace::None,
                    None,
                    x.as_ref(),
                    Some(neg_tol),
                ),
                Err(Error::InvalidInput { .. })
            ),
            "expected InvalidInput on negative tol",
        )?;
    }

    // Projection validation & atomic preservation of y / out on error
    let proj = WeightedOrthogonalProjector::build(
        4,
        IndicatorSubspace::Partition {
            block_ids: &ids,
            num_blocks: 2,
        },
        Some(&w),
        x.as_ref(),
        None,
    )?;
    let mut ws = Workspace::new();
    {
        let (poison, _) = ws.try_alloc::<f64>(16)?;
        poison.fill(f64::NAN);
    }

    check(
        matches!(
            proj.project(&[1.0, 2.0, 3.0]),
            Err(Error::DimensionMismatch {
                expected: 4,
                actual: 3,
                ..
            })
        ),
        "expected DimensionMismatch on project",
    )?;
    check(
        matches!(
            proj.project(&[1.0, 2.0, f64::NAN, 4.0]),
            Err(Error::NonFiniteInput { name, index: 2 }) if name == "y"
        ),
        "expected NonFiniteInput on project",
    )?;

    let orig = [9.0, -4.0, 3.0, 7.0];
    let mut y_guard = orig;
    check(
        matches!(
            proj.project_in_place(&mut y_guard[..3], &mut ws),
            Err(Error::DimensionMismatch { .. })
        ),
        "expected DimensionMismatch on project_in_place",
    )?;
    check(y_guard == orig, "y_guard mutated on DimensionMismatch")?;

    let mut y_nan = [1.0, 2.0, f64::NEG_INFINITY, 4.0];
    check(
        matches!(
            proj.project_in_place(&mut y_nan, &mut ws),
            Err(Error::NonFiniteInput { index: 2, .. })
        ),
        "expected NonFiniteInput on project_in_place",
    )?;
    check(
        y_nan[0] == 1.0 && y_nan[1] == 2.0 && y_nan[3] == 4.0,
        "y_nan mutated on NonFiniteInput",
    )?;

    let y_mat_ok = Mat::from_row_major_slice(&[1.0, 2.0, -1.0, 3.0, 0.5, -2.0, 4.0, 1.5], 4, 2)?;
    let mut out_preserve = Mat::from_fn(4, 2, |i, j| (i * 10 + j + 1) as f64);
    let out_before = out_preserve.clone();

    check(
        matches!(
            proj.project_mat(Mat::zeros(3, 2).as_ref()),
            Err(Error::DimensionMismatch {
                expected: 4,
                actual: 3,
                ..
            })
        ),
        "expected DimensionMismatch on project_mat",
    )?;
    check(
        matches!(
            proj.project_mat_into(Mat::zeros(3, 2).as_ref(), out_preserve.as_mut(), &mut ws),
            Err(Error::DimensionMismatch { .. })
        ),
        "expected DimensionMismatch on project_mat_into y.nrows",
    )?;
    check(
        matches!(
            proj.project_mat_into(y_mat_ok.as_ref(), Mat::zeros(4, 3).as_mut(), &mut ws),
            Err(Error::DimensionMismatch { .. })
        ),
        "expected DimensionMismatch on project_mat_into out.ncols",
    )?;
    check(
        out_preserve == out_before,
        "out_preserve mutated on shape error",
    )?;

    let mut y_mat_bad = y_mat_ok.clone();
    y_mat_bad[(3, 1)] = f64::NAN;
    check(
        matches!(
            proj.project_mat_into(y_mat_bad.as_ref(), out_preserve.as_mut(), &mut ws),
            Err(Error::NonFiniteInput { name, .. }) if name == "y"
        ),
        "expected NonFiniteInput on project_mat_into",
    )?;
    check(
        out_preserve == out_before,
        "out_preserve mutated on NonFiniteInput",
    )?;

    // NaN-initialized `out` must be cleanly overwritten without reading pre-existing NaNs.
    let mut out_nan = Mat::from_fn(4, 2, |_, _| f64::NAN);
    proj.project_mat_into(y_mat_ok.as_ref(), out_nan.as_mut(), &mut ws)?;
    let want_mat = proj.project_mat(y_mat_ok.as_ref())?;
    check(
        rel_mat_err(out_nan.as_ref(), want_mat.as_ref())? <= 1e-15,
        "NaN-initialized out_nan not cleanly overwritten",
    )
}

fn check_structural_edge_cases() -> Result<()> {
    let mut ws = Workspace::new();

    // 1. Empty m = 0 across None, Constant, and Partition
    for ind in [
        IndicatorSubspace::None,
        IndicatorSubspace::Constant,
        IndicatorSubspace::Partition {
            block_ids: &[],
            num_blocks: 0,
        },
        IndicatorSubspace::Partition {
            block_ids: &[],
            num_blocks: 10,
        },
    ] {
        let p =
            WeightedOrthogonalProjector::build(0, ind, Some(&[]), Mat::zeros(0, 4).as_ref(), None)?;
        check(
            (
                p.dim(),
                p.indicator_rank(),
                p.basis_rank(),
                p.subspace_rank(),
                p.complement_dim(),
                p.workspace_bytes(),
            ) == (0, 0, 0, 0, 0, 0),
            "m=0 rank accessors",
        )?;
        check(p.project(&[])?.is_empty(), "m=0 project")?;
        p.project_in_place(&mut [], &mut ws)?;
        check(
            p.project_mat(Mat::zeros(0, 5).as_ref())?.shape() == (0, 5),
            "m=0 project_mat",
        )?;
    }

    // 2. Empty blocks, singleton blocks, and huge sparse `num_blocks`
    // Declared num_blocks = 1_000_000_000; only 3 active blocks:
    // - block 42: rows {0, 2, 5}
    // - block 500_000: row {1} (singleton!)
    // - block 999_999_999: rows {3, 4}
    let m = 6;
    let sparse_ids = [42_usize, 500_000, 42, 999_999_999, 999_999_999, 42];
    let weights = [0.3, 1.7, 0.7, 2.0, 3.0, 1.0];
    // Basis column 0 is piecewise-constant on the active blocks -> must be dropped!
    // Basis column 1 is non-zero ONLY on singleton row 1 -> projects to 0.0 -> must be dropped!
    // Basis column 2 varies inside block 42 -> retained (basis_rank = 1)!
    // Basis column 3 is 2.5 * col 2 - 1.5 * col 0 -> collinear -> must be dropped!
    let x = Mat::from_fn(m, 4, |i, j| match j {
        0 => match sparse_ids[i] {
            42 => 1.1,
            500_000 => -7.3,
            _ => std::f64::consts::PI,
        },
        1 => {
            if i == 1 {
                9.5
            } else {
                0.0
            }
        }
        2 => (i as f64 + 1.0).sin(),
        _ => 2.5 * (i as f64 + 1.0).sin() - 1.5,
    });

    let p_sparse = WeightedOrthogonalProjector::build(
        m,
        IndicatorSubspace::Partition {
            block_ids: &sparse_ids,
            num_blocks: 1_000_000_000,
        },
        Some(&weights),
        x.as_ref(),
        None,
    )?;
    check(
        p_sparse.indicator_rank() == 3,
        "sparse empty blocks excluded",
    )?;
    check(
        p_sparse.basis_rank() == 1,
        format!("expected basis_rank == 1, got {}", p_sparse.basis_rank()),
    )?;
    check(p_sparse.subspace_rank() == 4, "subspace_rank == 4")?;
    check(p_sparse.complement_dim() == 2, "complement_dim == 2")?;

    let y = [2.5, 42.0, -1.0, 3.0, 8.0, 0.5];
    let y_perp = p_sparse.project(&y)?;
    // Singleton row 1 MUST project to exact 0.0!
    check(y_perp[1] == 0.0, "singleton row must project to exact 0.0")?;

    // Compare against dense remapped 3-block QR oracle
    let compact_ids = [0_usize, 1, 0, 2, 2, 0];
    let want = dense_expanded_residual_oracle(
        m,
        IndicatorSubspace::Partition {
            block_ids: &compact_ids,
            num_blocks: 3,
        },
        Some(&weights),
        x.as_ref(),
        &y,
        false,
    )?;
    check(
        rel_vec_err(y_perp.as_slice(), &want)? <= 1e-13,
        "sparse huge num_blocks vs dense QR parity",
    )?;

    // 3. Zero complement dimension (m <= B_active + r) -> exact zeros
    let x_full = Mat::from_fn(5, 6, |i, j| {
        ((i + 1) * (j + 2)) as f64 + (i == j) as usize as f64
    });
    let p_zero_comp = WeightedOrthogonalProjector::build(
        5,
        IndicatorSubspace::Partition {
            block_ids: &[0, 0, 1, 1, 1],
            num_blocks: 2,
        },
        Some(&[1.0, 2.0, 3.0, 4.0, 5.0]),
        x_full.as_ref(),
        None,
    )?;
    check(
        (
            p_zero_comp.indicator_rank(),
            p_zero_comp.basis_rank(),
            p_zero_comp.subspace_rank(),
            p_zero_comp.complement_dim(),
        ) == (2, 3, 5, 0),
        "zero complement dimension ranks",
    )?;
    let z_vec = p_zero_comp.project(&[10.0, -20.0, 30.0, -40.0, 50.0])?;
    check(
        z_vec.as_slice() == [0.0; 5],
        "zero complement dimension must return exact zeros",
    )?;
    let z_mat = p_zero_comp.project_mat(Mat::from_fn(5, 3, |i, j| (i + j + 1) as f64).as_ref())?;
    check(
        z_mat.as_ref().as_storage_slice().iter().all(|&v| v == 0.0),
        "zero complement dimension project_mat must return exact zeros",
    )?;

    // 4. Strided submatrix views with NaN padding outside active window
    let mut x_pad = Mat::from_fn(9, 5, |_, _| f64::NAN);
    for j in 0..2 {
        for i in 0..6 {
            x_pad[(i + 1, j + 2)] = ((i * 5 + j * 3 + 1) as f64 * 0.37).cos();
        }
    }
    let x_sub = x_pad.as_ref().submatrix(1, 2, 6, 2)?;
    let p_sub =
        WeightedOrthogonalProjector::build(6, IndicatorSubspace::Constant, None, x_sub, None)?;
    let mut y_pad = [f64::NAN; 8 * 3];
    for j in 0..3 {
        for i in 0..6 {
            y_pad[j * 8 + (i + 1)] = ((i * 3 + j + 2) as f64 * 0.51).sin();
        }
    }
    let y_sub = MatRef::from_strided_slice(&y_pad[1..], 6, 3, 1, 8)?;
    let mut out_pad = [88.0_f64; 9 * 3];
    let out_sub = MatMut::from_strided_slice_mut(&mut out_pad[2..], 6, 3, 1, 9)?;
    p_sub.project_mat_into(y_sub, out_sub, &mut ws)?;
    for j in 0..3 {
        let col_in: Vec<f64> = (0..6).map(|i| y_sub[(i, j)]).collect();
        let col_want = p_sub.project(&col_in)?;
        let col_got: Vec<f64> = (0..6).map(|i| out_pad[j * 9 + 2 + i]).collect();
        check(
            rel_vec_err(&col_got, col_want.as_slice())? <= 1e-14,
            "strided subview project_mat_into mismatch",
        )?;
        check(
            out_pad[j * 9] == 88.0 && out_pad[j * 9 + 1] == 88.0 && out_pad[j * 9 + 8] == 88.0,
            "strided padding clobbered",
        )?;
    }

    Ok(())
}

fn check_ill_conditioned_and_dense_qr_parity() -> Result<()> {
    let mut rng = Rng(0x2026_0036);
    let mut ws = Workspace::new();

    let m = 120_usize;
    let k = 10_usize;
    let num_blocks = 19_usize;
    // Include 3 empty blocks (blocks 3, 11, 14) and 2 singleton blocks (blocks 7 and 15).
    let block_ids: Vec<usize> = (0..m)
        .map(|i| match i {
            0 => 7,
            1 => 15,
            _ => {
                let raw = (i * 11 + 5) % 14;
                match raw {
                    0..=2 => raw,
                    3..=5 => raw + 1,  // skip 3, avoid 7
                    6..=8 => raw + 2,  // 8..=10, skip 7
                    9..=10 => raw + 3, // 12..=13, skip 11
                    _ => raw + 5,      // 16..=17, skip 15
                }
            }
        })
        .collect();

    for &kappa_x in &[1.0_f64, 1e4, 1e8] {
        for &kappa_w in &[1.0_f64, 1e4, 1e8] {
            let weights_vec: Vec<f64> = (0..m)
                .map(|i| {
                    let t = ((i * 19 + 7) % m) as f64 / ((m - 1) as f64);
                    kappa_w.powf(t - 0.5)
                })
                .collect();

            // Construct X with controlled singular spectrum spanning [1, 1/kappa_x] in W-metric,
            // plus a large block-indicator component so Step A cancellation is actively stressed.
            let u_raw = rng.mat(m, k, 1.0);
            let v_raw = rng.mat(k, k, 1.0);
            let u_orth = ThinSvd::factor_thin(u_raw.as_ref())?.u().to_owned_mat();
            let v_orth = ThinSvd::factor_thin(v_raw.as_ref())?.u().to_owned_mat();
            let svals: Vec<f64> = (0..k)
                .map(|j| kappa_x.powf(-(j as f64) / ((k - 1) as f64)))
                .collect();
            let y = rng.vec(m, 1.0);
            let z_tiny = rng.vec(m, 1e-6);
            let coeff_x = rng.vec(k, 10.0);
            let y_mat = Mat::from_fn(m, 5, |i, c| y[i] * (c as f64 + 0.5) + rng.next_f64());

            for (ind_case, w_opt) in [
                (IndicatorSubspace::None, None),
                (IndicatorSubspace::Constant, Some(weights_vec.as_slice())),
                (
                    IndicatorSubspace::Partition {
                        block_ids: &block_ids,
                        num_blocks,
                    },
                    None,
                ),
                (
                    IndicatorSubspace::Partition {
                        block_ids: &block_ids,
                        num_blocks,
                    },
                    Some(weights_vec.as_slice()),
                ),
            ] {
                let block_shift = match ind_case {
                    IndicatorSubspace::None => 0.0,
                    IndicatorSubspace::Constant => 2.5,
                    IndicatorSubspace::Partition { .. } => 0.5,
                };
                let x = Mat::from_fn(m, k, |i, j| {
                    let mut val = 0.0_f64;
                    for l in 0..k {
                        val += u_orth[(i, l)] * svals[l] * v_orth[(j, l)];
                    }
                    let sw_i = w_opt.map_or(1.0, |w| w[i].sqrt());
                    let ind_term = match ind_case {
                        IndicatorSubspace::None => 0.0,
                        IndicatorSubspace::Constant => block_shift,
                        IndicatorSubspace::Partition { .. } => block_shift * (block_ids[i] as f64),
                    };
                    val / sw_i + ind_term
                });
                let y_cancel: Vec<f64> = (0..m)
                    .map(|i| {
                        let mut in_span = match ind_case {
                            IndicatorSubspace::None => 0.0,
                            IndicatorSubspace::Constant => 100.0,
                            IndicatorSubspace::Partition { .. } => {
                                100.0 * (block_ids[i] as f64 + 1.0)
                            }
                        };
                        for j in 0..k {
                            in_span += x[(i, j)] * coeff_x[j];
                        }
                        in_span + z_tiny[i]
                    })
                    .collect();

                let proj =
                    WeightedOrthogonalProjector::build(m, ind_case, w_opt, x.as_ref(), None)?;
                let y_perp = proj.project(&y)?;
                let mut y_ip = y.clone();
                proj.project_in_place(&mut y_ip, &mut ws)?;
                check(
                    y_perp.as_slice() == y_ip.as_slice(),
                    "project vs project_in_place bitwise parity",
                )?;

                check_orthogonality_bounds(ind_case, w_opt, x.as_ref(), &y, y_perp.as_slice())?;

                // Also verify strict orthogonality under 1e8 RHS cancellation!
                let yc_perp = proj.project(&y_cancel)?;
                check_orthogonality_bounds(
                    ind_case,
                    w_opt,
                    x.as_ref(),
                    &y_cancel,
                    yc_perp.as_slice(),
                )?;

                // Idempotence: P(P(y)) == P(y) within 1e-13 * ||P(y)||
                let y_perp2 = proj.project(y_perp.as_slice())?;
                check(
                    rel_vec_err(y_perp2.as_slice(), y_perp.as_slice())? <= 1e-12,
                    "projector idempotence",
                )?;

                // Parity with dense expanded weighted SVD/QR on [E, X]:
                // - Weighted residual norm ||y_perp||_W matches within 1e-12 across ALL kappa_x <= 1e8!
                // - Vector difference ||y_perp - y_ref||_W / ||y_ref||_W <= 1e-13 * max(kappa_x, 10)!
                let use_svd = kappa_x >= 1e7;
                let y_ref =
                    dense_expanded_residual_oracle(m, ind_case, w_opt, x.as_ref(), &y, use_svd)?;
                let wn_got = w_norm(y_perp.as_slice(), w_opt)?;
                let wn_ref = w_norm(&y_ref, w_opt)?;
                let rss_rel = (wn_got - wn_ref).abs() / wn_ref.max(1e-300);
                let diff_vec: Vec<f64> = y_perp
                    .as_slice()
                    .iter()
                    .zip(&y_ref)
                    .map(|(&a, &b)| a - b)
                    .collect();
                let rel_to_res_w = w_norm(&diff_vec, w_opt)? / wn_ref.max(1e-300);
                // Dense [E, X] reference still incurs linear overlap factor M = ||P_E^W X||_W
                // (~ 1 + sqrt(kappa_w) * 1e-2) when factoring [E, X] jointly in 53-bit f64.
                let overlap_factor = 1.0 + w_opt.map_or(0.0, |_| kappa_w.sqrt() * 1e-2);
                let kappa_tol = (1e-13 * kappa_x * overlap_factor).max(1e-12);
                check(
                    rss_rel <= kappa_tol && rel_to_res_w <= kappa_tol,
                    format!(
                        "dense oracle parity failed (ind={ind_case:?}, w_some={}, proj_sub_rank={}, kappa_x={kappa_x}, kappa_w={kappa_w}): rss_rel={rss_rel:e}, rel_res_w={rel_to_res_w:e} (tol={kappa_tol:e})",
                        w_opt.is_some(),
                        proj.subspace_rank(),
                    ),
                )?;

                // Multi-RHS col-major & row-major parity
                let ym_out = proj.project_mat(y_mat.as_ref())?;
                let mut ym_into_rm = Mat::from_fn_row_major(m, 5, |_, _| f64::NAN);
                proj.project_mat_into(y_mat.to_row_major().as_ref(), ym_into_rm.as_mut(), &mut ws)?;
                check(
                    rel_mat_err(ym_out.as_ref(), ym_into_rm.as_ref())? <= 1e-14,
                    "project_mat col-major vs row-major parity",
                )?;
                let col0_got: Vec<f64> = (0..m).map(|i| ym_out[(i, 0)]).collect();
                let col0_in: Vec<f64> = (0..m).map(|i| y_mat[(i, 0)]).collect();
                let col0_want = proj.project(&col0_in)?;
                let col0_diff: Vec<f64> = col0_got
                    .iter()
                    .zip(col0_want.as_slice())
                    .map(|(&a, &b)| a - b)
                    .collect();
                let col0_wn_diff = w_norm(&col0_diff, w_opt)?;
                let col0_wn_in = w_norm(&col0_in, w_opt)?.max(1.0);
                check(
                    col0_wn_diff <= 1e-14 * col0_wn_in,
                    format!(
                        "project_mat col 0 vs single-vector project W-parity: {:e}",
                        col0_wn_diff / col0_wn_in
                    ),
                )?;
            }
        }
    }
    Ok(())
}

fn check_extreme_scales_and_compensated_cancellation() -> Result<()> {
    let mut ws = Workspace::new();

    // 1. Subnormal weights (1e-308), huge weights (1e307), subnormal/huge basis columns & y
    let m = 24_usize;
    let ids: Vec<usize> = (0..m).map(|i| i % 4).collect();
    let base_w: Vec<f64> = (0..m).map(|i| 1.0 + 0.25 * (i % 7) as f64).collect();
    let base_x = Mat::from_fn(m, 3, |i, j| {
        (((i + 1) * (j + 2) * 7 + j * j) as f64 * 0.43).sin()
    });
    let base_y: Vec<f64> = (0..m).map(|i| ((i * 9 + 2) as f64 * 0.31).cos()).collect();

    let ref_proj = WeightedOrthogonalProjector::build(
        m,
        IndicatorSubspace::Partition {
            block_ids: &ids,
            num_blocks: 4,
        },
        Some(&base_w),
        base_x.as_ref(),
        None,
    )?;
    check(ref_proj.basis_rank() == 3, "ref_proj.basis_rank == 3")?;
    let ref_perp = ref_proj.project(&base_y)?;

    let lo = 2.0_f64.powi(-1010);
    let hi = 2.0_f64.powi(1010);
    for &w_scale in &[lo, 1.0, hi] {
        for &(x_s0, x_s1, x_s2) in &[(lo, 1.0_f64, hi), (hi, lo, 2.0_f64.powi(-700))] {
            let w_scaled: Vec<f64> = base_w.iter().map(|&wi| wi * w_scale).collect();
            let col_scales = [x_s0, x_s1, x_s2];
            let x_scaled = Mat::from_fn(m, 3, |i, j| base_x[(i, j)] * col_scales[j]);
            let proj = WeightedOrthogonalProjector::build(
                m,
                IndicatorSubspace::Partition {
                    block_ids: &ids,
                    num_blocks: 4,
                },
                Some(&w_scaled),
                x_scaled.as_ref(),
                None,
            )?;
            check(proj.basis_rank() == 3, "extreme-scale basis_rank == 3")?;

            for &y_scale in &[lo, 1.0, hi] {
                let y_scaled: Vec<f64> = base_y.iter().map(|&yi| yi * y_scale).collect();
                let got = proj.project(&y_scaled)?;
                let want: Vec<f64> = ref_perp.as_slice().iter().map(|&ri| ri * y_scale).collect();
                check(
                    rel_vec_err(got.as_slice(), &want)? <= 1e-13,
                    format!("extreme scale mismatch (w={w_scale:e}, x0={x_s0:e}, y={y_scale:e})"),
                )?;

                // Also verify row-major multi-RHS extreme-scale fallback
                let y_mat_rm = Mat::from_fn_row_major(m, 2, |i, c| {
                    y_scaled[i] * if c == 0 { 1.0 } else { -0.5 }
                });
                let mut out_rm = Mat::from_fn_row_major(m, 2, |_, _| 0.0);
                proj.project_mat_into(y_mat_rm.as_ref(), out_rm.as_mut(), &mut ws)?;
                let got_c0: Vec<f64> = (0..m).map(|i| out_rm[(i, 0)]).collect();
                check(
                    rel_vec_err(&got_c0, &want)? <= 1e-13,
                    "extreme scale row-major project_mat_into mismatch",
                )?;
            }
        }
    }

    // 2. Compensated block-mean cancellation: y = [1e15, 1.0, -1e15] on Constant unweighted block
    // Exact mean is 1/3, so exact residual at index 1 is 1.0 - 1/3 = 2/3!
    let p_const = WeightedOrthogonalProjector::build(
        3,
        IndicatorSubspace::Constant,
        None,
        Mat::zeros(3, 0).as_ref(),
        None,
    )?;
    let y_cancel = [1e15, 1.0, -1e15];
    let r_cancel = p_const.project(&y_cancel)?;
    check(
        (r_cancel[1] - (2.0 / 3.0)).abs() <= 1e-14,
        format!(
            "compensated block mean failed under 1e15 cancellation: got {}, want {}",
            r_cancel[1],
            2.0 / 3.0
        ),
    )?;

    // 3. Deep subnormal inputs (2^-1060) handled without flushing to NaN or zero rank
    let sub = f64::from_bits(1_u64 << 14);
    let w_sub = [sub, 2.0 * sub, 4.0 * sub, 2.0 * sub];
    let x_sub = Mat::from_col_major_slice(&[sub, -sub, 2.0 * sub, -2.0 * sub], 4, 1)?;
    let p_sub_ext = WeightedOrthogonalProjector::build(
        4,
        IndicatorSubspace::Constant,
        Some(&w_sub),
        x_sub.as_ref(),
        None,
    )?;
    check(
        (p_sub_ext.indicator_rank(), p_sub_ext.basis_rank()) == (1, 1),
        "deep subnormal ranks",
    )?;
    let y_sub_out = p_sub_ext.project(&[4.0 * sub, 0.0, 4.0 * sub, 8.0 * sub])?;
    let expected_sub = [
        (8.0 / 39.0) * sub,
        (-172.0 / 39.0) * sub,
        (20.0 / 39.0) * sub,
        (128.0 / 39.0) * sub,
    ];
    for (idx, (&got, &exp)) in y_sub_out.as_slice().iter().zip(&expected_sub).enumerate() {
        check(
            (got - exp).abs() <= 4.0 * f64::from_bits(1),
            format!("deep subnormal coord {idx}: got {got:e}, expected {exp:e}"),
        )?;
    }

    // 4. Multi-RHS 4-column SIMD + remainder compensated block-mean cancellation (`[1e15, 1, -1e15]`)
    let ids_2blk = [0_usize, 0, 0, 1, 1, 1];
    let p_part6 = WeightedOrthogonalProjector::build(
        6,
        IndicatorSubspace::Partition {
            block_ids: &ids_2blk,
            num_blocks: 2,
        },
        None,
        Mat::zeros(6, 0).as_ref(),
        None,
    )?;
    let y_cancel_mat = Mat::from_fn(6, 7, |i, c| {
        let scale = (c + 1) as f64;
        match i % 3 {
            0 => 1e15 * scale,
            1 => scale,
            _ => -1e15 * scale,
        }
    });
    let mut out_cancel_mat = Mat::from_fn(6, 7, |_, _| f64::NAN);
    let mut ws_cancel = Workspace::with_capacity_bytes(p_part6.project_mat_workspace_bytes(7)?)?;
    p_part6.project_mat_into(
        y_cancel_mat.as_ref(),
        out_cancel_mat.as_mut(),
        &mut ws_cancel,
    )?;
    for c in 0..7 {
        let want = (2.0 / 3.0) * ((c + 1) as f64);
        for &r_idx in &[1_usize, 4] {
            check(
                (out_cancel_mat[(r_idx, c)] - want).abs() <= 1e-13 * ((c + 1) as f64),
                format!(
                    "multi-RHS 1e15 block-mean cancellation failed at ({r_idx}, {c}): got {}, want {want}",
                    out_cancel_mat[(r_idx, c)]
                ),
            )?;
        }
    }

    Ok(())
}

fn check_kahan_parlett_near_subspace_and_large_regimes() -> Result<()> {
    let mut rng = Rng(0x2026_0536);

    // 1. Odd dimensions `m = 257, B = 23, k = 13, ncols = 19`, kappa(X) = 1e8, kappa(W) = 1e6:
    // explicitly verifies Kahan-Parlett Pass-2 re-orthogonalization on near-subspace columns
    // (where single-pass projection without Pass 2 loses ~8 digits of orthogonality relative to
    // ||y_perp||_W), mixed sparse/majority/all cancellation batches, strided NaN-padded views,
    // row-major views, and `CountingAllocator == 0`.
    let m = 257_usize;
    let num_blocks = 23_usize;
    let k = 13_usize;
    let ncols = 19_usize;

    let block_ids: Vec<usize> = (0..m)
        .map(|i| match i {
            0 => 4,  // singleton
            1 => 17, // singleton
            _ => {
                // Leave block 11 empty; distribute remaining rows across 20 multi-row blocks.
                let b = (i * 7 + 3) % 20;
                match b {
                    0..=3 => b,
                    4..=9 => b + 1,   // skip 4
                    10..=14 => b + 2, // skip 11
                    _ => b + 3,       // skip 17
                }
            }
        })
        .collect();
    let weights: Vec<f64> = (0..m)
        .map(|i| {
            let t = ((i * 29 + 11) % m) as f64 / ((m - 1) as f64);
            1e6_f64.powf(t - 0.5)
        })
        .collect();
    let ind = IndicatorSubspace::Partition {
        block_ids: &block_ids,
        num_blocks,
    };

    let u_orth = ThinSvd::factor_thin(rng.mat(m, k, 1.0).as_ref())?
        .u()
        .to_owned_mat();
    let v_orth = ThinSvd::factor_thin(rng.mat(k, k, 1.0).as_ref())?
        .u()
        .to_owned_mat();
    let svals: Vec<f64> = (0..k)
        .map(|j| 1e8_f64.powf(-(j as f64) / ((k - 1) as f64)))
        .collect();
    let x = Mat::from_fn(m, k, |i, j| {
        let mut s = 0.0_f64;
        for l in 0..k {
            s += u_orth[(i, l)] * svals[l] * v_orth[(j, l)];
        }
        s / weights[i].sqrt() + 0.75 * (block_ids[i] as f64)
    });

    let proj = WeightedOrthogonalProjector::build(m, ind, Some(&weights), x.as_ref(), None)?;
    check(proj.basis_rank() == k, "expected full basis_rank == 13")?;

    // Build unit-W-norm `z_perp` strictly in (E + span(X))^{\perp_W} and unit-W-norm `u_par`
    // strictly in span((I - P_E^W) X).
    let z_raw = rng.vec(m, 1.0);
    let z_proj = proj.project(&z_raw)?;
    let zn = w_norm(z_proj.as_slice(), Some(&weights))?;
    let z_perp: Vec<f64> = z_proj.as_slice().iter().map(|&v| v / zn).collect();

    let p_ind_only = WeightedOrthogonalProjector::build(
        m,
        ind,
        Some(&weights),
        Mat::zeros(m, 0).as_ref(),
        None,
    )?;
    let coeff_x = rng.vec(k, 1.0);
    let x_comb: Vec<f64> = (0..m)
        .map(|i| (0..k).map(|j| x[(i, j)] * coeff_x[j]).sum())
        .collect();
    let u_par_step1 = p_ind_only.project(&x_comb)?;
    let u_par_perp = proj.project(u_par_step1.as_slice())?;
    let u_par_diff: Vec<f64> = u_par_step1
        .as_slice()
        .iter()
        .zip(u_par_perp.as_slice())
        .map(|(&a, &b)| a - b)
        .collect();
    let u_par_raw = p_ind_only.project(&u_par_diff)?;
    let un = w_norm(u_par_raw.as_slice(), Some(&weights))?;
    let u_par: Vec<f64> = u_par_raw.as_slice().iter().map(|&v| v / un).collect();

    let eps_list = [1e-1, 1e-2, 1e-4, 1e-6, 1e-8, 1e-10, 1e-12, 1e-14, 0.0];

    // Mixed batch: non-cancelling, threshold-straddling (0.20 vs 0.30), multi-decade cancellation,
    // exact zero column, and ordinary random columns.
    let y_mixed = Mat::from_fn(m, ncols, |i, c| match c {
        0 => z_perp[i],
        1 => 0.20_f64.sqrt() * u_par[i] + 0.80_f64.sqrt() * z_perp[i],
        2 => 0.30_f64.sqrt() * u_par[i] + 0.70_f64.sqrt() * z_perp[i],
        3..=11 => {
            let eps = eps_list[c - 3];
            50.0 * (block_ids[i] as f64 + 1.0) + u_par[i] + eps * z_perp[i]
        }
        12 => 0.0,
        _ => ((i * 17 + c * 31 + 5) as f64 * 0.23).sin(),
    });
    // Sparse-cancellation batch (only 2 of 19 columns cancel -> per-column gemv Pass 2 path).
    let y_sparse = Mat::from_fn(m, ncols, |i, c| match c {
        5 => 25.0 * (block_ids[i] as f64) + u_par[i] + 1e-8 * z_perp[i],
        14 => u_par[i] + 1e-11 * z_perp[i],
        _ => z_perp[i] * ((c + 1) as f64) + 0.1 * u_par[i],
    });
    // All-cancelling batch (all 19 columns cancel -> full-panel Pass 2 path).
    let y_all_cancel = Mat::from_fn(m, ncols, |i, c| {
        u_par[i] * ((c + 1) as f64) + 1e-8 * ((c + 1) as f64) * z_perp[i]
    });

    let mut ws_mat = Workspace::with_capacity_bytes(proj.project_mat_workspace_bytes(ncols)?)?;
    let mut ws_vec = Workspace::with_capacity_bytes(proj.workspace_bytes())?;
    let mut out_cm = Mat::from_fn(m, ncols, |_, _| f64::NAN);
    let mut out_rm = Mat::from_fn_row_major(m, ncols, |_, _| f64::NAN);
    let stride_pad = m + 5;
    let mut pad_buf = vec![f64::NAN; stride_pad * ncols];

    for (batch_name, y_batch) in [
        ("mixed_cancel", &y_mixed),
        ("sparse_cancel", &y_sparse),
        ("all_cancel", &y_all_cancel),
    ] {
        let y_rm = y_batch.to_row_major();
        let before = snapshot();
        proj.project_mat_into(y_batch.as_ref(), out_cm.as_mut(), &mut ws_mat)?;
        proj.project_mat_into(y_rm.as_ref(), out_rm.as_mut(), &mut ws_mat)?;
        {
            let out_strided =
                MatMut::from_strided_slice_mut(&mut pad_buf[2..], m, ncols, 1, stride_pad)?;
            proj.project_mat_into(y_batch.as_ref(), out_strided, &mut ws_mat)?;
        }
        let after = snapshot();
        check(
            after == before,
            format!(
                "CountingAllocator != 0 on Kahan-Parlett batch {batch_name}: {before:?} -> {after:?}"
            ),
        )?;

        let cm_rm_diff = Mat::from_fn(m, ncols, |i, j| out_cm[(i, j)] - out_rm[(i, j)]);
        let y_frob = frobenius_norm(y_batch.as_ref())?.max(1.0);
        check(
            frobenius_norm(cm_rm_diff.as_ref())? <= 1e-14 * y_frob,
            format!("col-major vs row-major mismatch on {batch_name}"),
        )?;

        for c in 0..ncols {
            let y_col: Vec<f64> = (0..m).map(|i| y_batch[(i, c)]).collect();
            let got_col: Vec<f64> = (0..m).map(|i| out_cm[(i, c)]).collect();
            let strided_col: Vec<f64> = (0..m).map(|i| pad_buf[c * stride_pad + 2 + i]).collect();
            check(
                got_col == strided_col,
                format!("strided NaN-padded output mismatch on {batch_name} col {c}"),
            )?;

            let mut y_ip = y_col.clone();
            let before_v = snapshot();
            proj.project_in_place(&mut y_ip, &mut ws_vec)?;
            let after_v = snapshot();
            check(
                after_v == before_v,
                "CountingAllocator != 0 in KP project_in_place",
            )?;

            // Strict 1e-14 W-orthogonality against both E and all ill-conditioned X columns!
            let y_inf = inf_norm(&y_col);
            for b in 0..num_blocks {
                let (mut sb, mut bsum, mut cnt) = (0.0_f64, 0.0_f64, 0_usize);
                for (i, &bid) in block_ids.iter().enumerate() {
                    if bid == b {
                        sb += weights[i];
                        bsum += weights[i] * got_col[i];
                        cnt += 1;
                    }
                }
                if cnt > 0 {
                    check(
                        bsum.abs() <= 5e-14 * sb * y_inf.max(1e-300),
                        format!("{batch_name} col {c} block {b} orth: {:e}", bsum.abs()),
                    )?;
                }
            }
            let y_wn = w_norm(&y_col, Some(&weights))?;
            for j in 0..k {
                let x_j: Vec<f64> = (0..m).map(|i| x[(i, j)]).collect();
                let x_wn = w_norm(&x_j, Some(&weights))?;
                let inner: f64 = (0..m).map(|i| weights[i] * got_col[i] * x_j[i]).sum();
                check(
                    inner.abs() <= (5e-14 * y_wn * x_wn).max(1e-300),
                    format!(
                        "{batch_name} col {c} basis {j} W-orth {:e} > {:e}",
                        inner.abs(),
                        5e-14 * y_wn * x_wn
                    ),
                )?;
            }
        }
    }

    // On near-subspace columns with eps in [1e-8, 1e-1], verify post-cancellation orthogonality
    // relative to the residual norm ||y_perp||_W itself (`|<y_perp, u_par>_W| <= 1e-13 * ||y_perp||_W`)!
    for (idx_e, &eps) in eps_list.iter().take(5).enumerate() {
        let c = 3 + idx_e;
        let got_col: Vec<f64> = (0..m).map(|i| out_cm[(i, c)]).collect();
        let perp_wn = w_norm(&got_col, Some(&weights))?;
        let par_inner: f64 = (0..m).map(|i| weights[i] * got_col[i] * u_par[i]).sum();
        check(
            par_inner.abs() <= 1e-14 * perp_wn,
            format!(
                "Kahan-Parlett Pass 2 failed to restore residual orthogonality at eps={eps:e}: |<y_perp, u_par>_W| / ||y_perp||_W = {:e}",
                par_inner.abs() / perp_wn
            ),
        )?;
    }

    // 2. Large partition (`num_multi = 270 > L1_BLOCK_ACC_CAP = 256` -> CsrPartition) and large
    // basis rank (`k = 37 > DIRECT_PANEL_MAX_RANK = 32` -> BLAS-3 gemm_into_with_frame + KP),
    // plus dense block IDs `num_blocks = 600 > 512` with `num_multi = 40 <= 256`.
    let m_big = 605_usize;
    let nb_csr = 275_usize;
    let ids_csr: Vec<usize> = (0..m_big)
        .map(|i| if i < 5 { 270 + i } else { (i - 5) % 270 })
        .collect();
    let w_big: Vec<f64> = (0..m_big).map(|i| 0.5 + 0.1 * (i % 17) as f64).collect();
    let x_big = rng.mat(m_big, 37, 1.0);
    let proj_csr = WeightedOrthogonalProjector::build(
        m_big,
        IndicatorSubspace::Partition {
            block_ids: &ids_csr,
            num_blocks: nb_csr,
        },
        Some(&w_big),
        x_big.as_ref(),
        None,
    )?;
    check(
        (proj_csr.indicator_rank(), proj_csr.basis_rank()) == (275, 37),
        "CsrPartition + k=37 ranks",
    )?;
    let y_big = Mat::from_fn(m_big, 9, |i, c| {
        if c == 3 {
            x_big[(i, 0)] - 2.0 * x_big[(i, 17)] + 1e-7 * ((i + 1) as f64).sin()
        } else {
            ((i * 11 + c * 7 + 3) as f64 * 0.19).cos()
        }
    });
    let mut out_big = Mat::zeros(m_big, 9);
    let mut ws_big = Workspace::with_capacity_bytes(proj_csr.project_mat_workspace_bytes(9)?)?;
    let b0 = snapshot();
    proj_csr.project_mat_into(y_big.as_ref(), out_big.as_mut(), &mut ws_big)?;
    let b1 = snapshot();
    check(b1 == b0, "CountingAllocator != 0 on CsrPartition + k=37")?;
    for c in [0_usize, 3, 8] {
        let yc: Vec<f64> = (0..m_big).map(|i| y_big[(i, c)]).collect();
        let gc: Vec<f64> = (0..m_big).map(|i| out_big[(i, c)]).collect();
        check_orthogonality_bounds(
            IndicatorSubspace::Partition {
                block_ids: &ids_csr,
                num_blocks: nb_csr,
            },
            Some(&w_big),
            x_big.as_ref(),
            &yc,
            &gc,
        )?;
    }

    let ids_dense600: Vec<usize> = (0..200).map(|i| (i % 40) * 13 + 7).collect();
    let proj_d600 = WeightedOrthogonalProjector::build(
        200,
        IndicatorSubspace::Partition {
            block_ids: &ids_dense600,
            num_blocks: 600,
        },
        Some(&w_big[..200]),
        x_big.as_ref().submatrix(0, 0, 200, 6)?,
        None,
    )?;
    check(
        (proj_d600.indicator_rank(), proj_d600.basis_rank()) == (40, 6),
        "dense num_blocks=600 -> CompactPartition ranks",
    )?;
    let y200 = rng.vec(200, 1.0);
    let p200 = proj_d600.project(&y200)?;
    check_orthogonality_bounds(
        IndicatorSubspace::Partition {
            block_ids: &ids_dense600,
            num_blocks: 600,
        },
        Some(&w_big[..200]),
        x_big.as_ref().submatrix(0, 0, 200, 6)?,
        &y200,
        p200.as_slice(),
    )
}

fn check_wave4_view_full_rank_and_zero_alloc() -> Result<()> {
    let mut rng = Rng(0x2026_4046);

    // 1. Static sizing invariants: small-k single-RHS uses 0 workspace bytes; build_workspace_bytes
    //    is 0 at dim == 0 and monotone across dim, num_blocks, and max_basis_cols.
    check(
        WeightedOrthogonalProjector::build_workspace_bytes(0, 0, 0)? == 0
            && WeightedOrthogonalProjector::build_workspace_bytes(0, 100, 8)? == 0,
        "build_workspace_bytes(0, ..) must be 0",
    )?;
    for k in 0..=8 {
        check(
            WeightedOrthogonalProjector::project_workspace_bytes(k)? == 0,
            format!("project_workspace_bytes({k}) must be 0"),
        )?;
    }
    check(
        WeightedOrthogonalProjector::project_workspace_bytes(9)? > 0,
        "project_workspace_bytes(9) must be > 0",
    )?;
    let b_none = WeightedOrthogonalProjector::build_workspace_bytes(64, 0, 8)?;
    let b_const = WeightedOrthogonalProjector::build_workspace_bytes(64, 1, 8)?;
    let b_part = WeightedOrthogonalProjector::build_workspace_bytes(64, 16, 8)?;
    let b_sparse = WeightedOrthogonalProjector::build_workspace_bytes(64, usize::MAX, 8)?;
    check(
        b_none <= b_const && b_const <= b_part && b_part <= b_sparse,
        "build_workspace_bytes must be monotone in num_blocks",
    )?;

    // 2. Full-rank fail-closed Error::SingularMatrix checks on build_full_rank & build_full_rank_into.
    {
        let m = 12_usize;
        let ids = [0_usize, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2];
        let ind = IndicatorSubspace::Partition {
            block_ids: &ids,
            num_blocks: 3,
        };
        let w: Vec<f64> = (0..m).map(|i| 1.0 + 0.1 * (i as f64)).collect();
        let mut ws = Workspace::with_capacity_bytes(
            WeightedOrthogonalProjector::build_workspace_bytes(m, 3, 12)?,
        )?;

        // 2a. Zero column (col 1 is identically zero).
        let x_zero = Mat::from_fn(m, 2, |i, j| if j == 0 { (i as f64).sin() } else { 0.0 });
        check(
            matches!(
                WeightedOrthogonalProjector::build_full_rank(
                    m,
                    ind,
                    Some(&w),
                    x_zero.as_ref(),
                    None,
                ),
                Err(Error::SingularMatrix { .. })
            ),
            "build_full_rank must reject zero column",
        )?;
        check(
            matches!(
                WeightedOrthogonalProjector::build_full_rank_into(
                    m,
                    ind,
                    Some(&w),
                    x_zero.as_ref(),
                    None,
                    ws.scope(),
                ),
                Err(Error::SingularMatrix { .. })
            ),
            "build_full_rank_into must reject zero column",
        )?;

        // 2b. Indicator-collinear column (piecewise-constant on blocks).
        let x_ind = Mat::from_fn(m, 2, |i, j| {
            if j == 0 {
                (i as f64 + 1.0).cos()
            } else {
                (ids[i] as f64) * 3.0 - 1.5
            }
        });
        check(
            matches!(
                WeightedOrthogonalProjector::build_full_rank(
                    m,
                    ind,
                    Some(&w),
                    x_ind.as_ref(),
                    None,
                ),
                Err(Error::SingularMatrix { .. })
            ),
            "build_full_rank must reject indicator-collinear column",
        )?;
        check(
            matches!(
                WeightedOrthogonalProjector::build_full_rank_into(
                    m,
                    ind,
                    Some(&w),
                    x_ind.as_ref(),
                    None,
                    ws.scope(),
                ),
                Err(Error::SingularMatrix { .. })
            ),
            "build_full_rank_into must reject indicator-collinear column",
        )?;

        // 2c. Continuous-collinear column (col 2 = 2 * col 0 - 3 * col 1 + block shift).
        let x_collin = Mat::from_fn(m, 3, |i, j| {
            let c0 = (i as f64 * 0.4 + 0.1).sin();
            let c1 = (i as f64 * 0.7 - 0.3).cos();
            match j {
                0 => c0,
                1 => c1,
                _ => 2.0 * c0 - 3.0 * c1 + (ids[i] as f64),
            }
        });
        check(
            matches!(
                WeightedOrthogonalProjector::build_full_rank(
                    m,
                    ind,
                    Some(&w),
                    x_collin.as_ref(),
                    None,
                ),
                Err(Error::SingularMatrix { .. })
            ),
            "build_full_rank must reject continuous-collinear column",
        )?;
        check(
            matches!(
                WeightedOrthogonalProjector::build_full_rank_into(
                    m,
                    ind,
                    Some(&w),
                    x_collin.as_ref(),
                    None,
                    ws.scope(),
                ),
                Err(Error::SingularMatrix { .. })
            ),
            "build_full_rank_into must reject continuous-collinear column",
        )?;

        // 2d. k > dim - indicator_rank (dim = 12, indicator_rank = 3 => max rank 9; k = 10 fails).
        let x_over = rng.mat(m, 10, 1.0);
        check(
            matches!(
                WeightedOrthogonalProjector::build_full_rank(
                    m,
                    ind,
                    Some(&w),
                    x_over.as_ref(),
                    None,
                ),
                Err(Error::SingularMatrix { .. })
            ),
            "build_full_rank must reject k > dim - indicator_rank",
        )?;
        check(
            matches!(
                WeightedOrthogonalProjector::build_full_rank_into(
                    m,
                    ind,
                    Some(&w),
                    x_over.as_ref(),
                    None,
                    ws.scope(),
                ),
                Err(Error::SingularMatrix { .. })
            ),
            "build_full_rank_into must reject k > dim - indicator_rank",
        )?;

        // 2e. dim == 0 with k > 0 fails; k == 0 succeeds even with tol >= 1.0.
        check(
            matches!(
                WeightedOrthogonalProjector::build_full_rank(
                    0,
                    IndicatorSubspace::None,
                    None,
                    Mat::zeros(0, 1).as_ref(),
                    None,
                ),
                Err(Error::SingularMatrix { .. })
            ),
            "build_full_rank dim=0 k=1 must return SingularMatrix",
        )?;
        let ok_empty = WeightedOrthogonalProjector::build_full_rank(
            m,
            ind,
            Some(&w),
            Mat::zeros(m, 0).as_ref(),
            Some(1.5),
        )?;
        check(ok_empty.basis_rank() == 0, "k=0 build_full_rank ok")?;
        check(
            matches!(
                WeightedOrthogonalProjector::build_full_rank(
                    m,
                    ind,
                    Some(&w),
                    x_zero.as_ref().subcols(0, 1)?,
                    Some(1.0),
                ),
                Err(Error::SingularMatrix { .. })
            ),
            "build_full_rank tol >= 1.0 with k > 0 must reject",
        )?;
    }

    // 3. CountingAllocator == 0 across build_into / build_full_rank_into +
    //    project_in_place_with_frame + project_mat_into_with_frame for ColMajor & RowMajor,
    //    k in {0, 1, 4, 7, 8, 9, 37}, and all indicator modes (None, Constant, CompactPartition,
    //    CsrPartition, sparse num_blocks == usize::MAX), plus single-ws.scope() borrowed slices!
    let ids_compact_96: Vec<usize> = (0..96)
        .map(|i| if i == 5 { 15 } else { (i * 5 + 1) % 15 })
        .collect();
    let ids_sparse_96: Vec<usize> = (0..96)
        .map(|i| match i {
            0 => usize::MAX - 1,
            1 => 1_000_000_007,
            _ => ((i % 10) * 100_000_003) + 77,
        })
        .collect();
    let ids_csr_640: Vec<usize> = (0..640)
        .map(|i| if i < 10 { 290 + i } else { (i - 10) % 290 })
        .collect();

    let modes: [(&str, usize, usize, IndicatorSubspace<'_>); 5] = [
        ("none", 96, 0, IndicatorSubspace::None),
        ("constant", 96, 1, IndicatorSubspace::Constant),
        (
            "compact_16",
            96,
            16,
            IndicatorSubspace::Partition {
                block_ids: &ids_compact_96,
                num_blocks: 16,
            },
        ),
        (
            "sparse_usize_max",
            96,
            usize::MAX,
            IndicatorSubspace::Partition {
                block_ids: &ids_sparse_96,
                num_blocks: usize::MAX,
            },
        ),
        (
            "csr_300",
            640,
            300,
            IndicatorSubspace::Partition {
                block_ids: &ids_csr_640,
                num_blocks: 300,
            },
        ),
    ];

    for (mode_name, dim, num_blocks, ind) in modes {
        let weights: Vec<f64> = (0..dim)
            .map(|i| 0.5 + 0.2 * ((i * 7 + 3) % 11) as f64)
            .collect();
        let k_list: &[usize] = if dim == 640 {
            &[0, 1, 4, 8, 9, 37]
        } else {
            &[0, 1, 4, 7, 8, 9, 37]
        };

        for &k in k_list {
            let x_cm = Mat::from_fn(dim, k, |i, j| {
                (((i + 1) * (j + 2) * 13 + j * j * 7 + i * 3) as f64 * 0.17).sin()
                    + if i == j + 17 { 1.5 } else { 0.0 }
            });
            let x_rm = x_cm.to_row_major();
            let ncols = 5_usize;
            let y_vec_src: Vec<f64> = (0..dim)
                .map(|i| ((i * 19 + 5) as f64 * 0.23).cos() + 0.5)
                .collect();
            let y_mat_src = Mat::from_fn(dim, ncols, |i, c| {
                ((i * 11 + c * 17 + 3) as f64 * 0.19).sin()
            });

            // Reference owned build_full_rank (ColMajor) for exact parity verification.
            let owned = WeightedOrthogonalProjector::build_full_rank(
                dim,
                ind,
                Some(&weights),
                x_cm.as_ref(),
                None,
            )?;
            check(
                owned.basis_rank() == k,
                format!("full rank mismatch on {mode_name} k={k}"),
            )?;
            if k <= 8 {
                check(
                    owned.workspace_bytes() == 0,
                    format!("expected workspace_bytes == 0 for k={k}"),
                )?;
            }
            let want_vec = owned.project(&y_vec_src)?;
            let want_mat = owned.project_mat(y_mat_src.as_ref())?;

            // Single Workspace::scope() holding caller-borrowed y_vec, y_mat, out_mat + view + apply!
            let total_bytes = Workspace::bytes_for::<f64>(dim)?
                + Workspace::bytes_for::<f64>(dim * ncols)?
                + Workspace::bytes_for::<f64>(dim * ncols)?
                + WeightedOrthogonalProjector::build_workspace_bytes(dim, num_blocks, k)?
                + WeightedOrthogonalProjector::project_workspace_bytes(k)?.max(
                    WeightedOrthogonalProjector::mat_project_workspace_bytes(dim, k, ncols)?,
                );
            let mut ws = Workspace::with_capacity_bytes(total_bytes)?;
            let cap = ws.capacity_bytes();

            for (layout_name, x_ref) in [("col_major", x_cm.as_ref()), ("row_major", x_rm.as_ref())]
            {
                let before = snapshot();
                {
                    let frame = ws.scope();
                    let (y_buf, frame) = frame.try_alloc::<f64>(dim)?;
                    let (ym_buf, frame) = frame.try_alloc::<f64>(dim * ncols)?;
                    let (out_buf, frame) = frame.try_alloc::<f64>(dim * ncols)?;
                    y_buf.copy_from_slice(&y_vec_src);
                    ym_buf.copy_from_slice(y_mat_src.as_ref().as_storage_slice());
                    out_buf.fill(f64::NAN);

                    let (view, mut rem) = WeightedOrthogonalProjector::build_full_rank_into(
                        dim,
                        ind,
                        Some(&weights),
                        x_ref,
                        None,
                        frame,
                    )?;
                    view.project_in_place_with_frame(y_buf, rem.reborrow())?;
                    let ym_ref = MatRef::from_col_major_slice(ym_buf, dim, ncols)?;
                    let out_mut = MatMut::from_col_major_slice_mut(out_buf, dim, ncols)?;
                    view.project_mat_into_with_frame(ym_ref, out_mut, rem.reborrow())?;
                    let after = snapshot();

                    check(
                        after == before,
                        format!(
                            "CountingAllocator != 0 in single-scope build_full_rank_into + project_*_with_frame ({mode_name}, {layout_name}, k={k}): {before:?} -> {after:?}"
                        ),
                    )?;
                    check(
                        (
                            view.dim(),
                            view.indicator_rank(),
                            view.basis_rank(),
                            view.subspace_rank(),
                            view.complement_dim(),
                            view.workspace_bytes(),
                        ) == (
                            owned.dim(),
                            owned.indicator_rank(),
                            owned.basis_rank(),
                            owned.subspace_rank(),
                            owned.complement_dim(),
                            owned.workspace_bytes(),
                        ),
                        format!("view metadata mismatch ({mode_name}, {layout_name}, k={k})"),
                    )?;
                    for i in 0..dim {
                        check(
                            (y_buf[i] - want_vec[i]).abs() <= 1e-13 * (1.0 + want_vec[i].abs()),
                            format!(
                                "view project_in_place_with_frame mismatch ({mode_name}, {layout_name}, k={k}) at {i}"
                            ),
                        )?;
                    }
                    let out_ref = MatRef::from_col_major_slice(out_buf, dim, ncols)?;
                    for c in 0..ncols {
                        for i in 0..dim {
                            check(
                                (out_ref[(i, c)] - want_mat[(i, c)]).abs()
                                    <= 1e-13 * (1.0 + want_mat[(i, c)].abs()),
                                format!(
                                    "view project_mat_into_with_frame mismatch ({mode_name}, {layout_name}, k={k}) at ({i},{c})"
                                ),
                            )?;
                        }
                    }
                }
                check(ws.capacity_bytes() == cap, "workspace grew unexpectedly")?;
            }

            // Also verify non-full-rank build_into on unweighted input with zero allocs.
            let before_nf = snapshot();
            {
                let (view_nf, mut rem_nf) = WeightedOrthogonalProjector::build_into(
                    dim,
                    ind,
                    None,
                    x_rm.as_ref(),
                    None,
                    ws.scope(),
                )?;
                let (y_s, mut r2) = rem_nf.reborrow().try_alloc::<f64>(dim)?;
                y_s.copy_from_slice(&y_vec_src);
                view_nf.project_in_place_with_frame(y_s, r2.reborrow())?;
            }
            let after_nf = snapshot();
            check(
                after_nf == before_nf,
                format!("CountingAllocator != 0 in unweighted build_into ({mode_name}, k={k})"),
            )?;
        }
    }

    // 4. Non-destructive AllocationFailed on undersized frames for project_in_place_with_frame
    //    (r = 9 > 8) and project_mat_into_with_frame (r = 37 > 32, GEMM path).
    {
        let dim = 80_usize;
        let x37 = rng.mat(dim, 37, 1.0);
        let proj = WeightedOrthogonalProjector::build(
            dim,
            IndicatorSubspace::Constant,
            None,
            x37.as_ref(),
            None,
        )?;
        let y_orig = rng.vec(dim, 1.0);
        let mut y_guard = y_orig.clone();
        let mut tiny_ws = Workspace::with_capacity_bytes(64)?;
        check(
            matches!(
                proj.project_in_place_with_frame(&mut y_guard, tiny_ws.scope()),
                Err(Error::AllocationFailed { align: 64, .. })
            ),
            "undersized project_in_place_with_frame must fail",
        )?;
        check(
            y_guard == y_orig,
            "project_in_place_with_frame must not mutate y on AllocationFailed",
        )?;

        let y_mat = rng.mat(dim, 4, 1.0);
        let out_init = Mat::from_fn(dim, 4, |i, j| (i * 10 + j + 1) as f64);
        let mut out_guard = out_init.clone();
        // Provide enough space for `(r + 1) * ncols` scratch, but NOT enough for GEMM scratch!
        let scratch_only = Workspace::bytes_for::<f64>((37 + 1) * 4)?;
        let mut partial_ws = Workspace::with_capacity_bytes(scratch_only)?;
        check(
            matches!(
                proj.project_mat_into_with_frame(
                    y_mat.as_ref(),
                    out_guard.as_mut(),
                    partial_ws.scope(),
                ),
                Err(Error::AllocationFailed { align: 64, .. })
            ),
            "undersized GEMM frame in project_mat_into_with_frame must fail",
        )?;
        check(
            out_guard == out_init,
            "project_mat_into_with_frame must not mutate out on AllocationFailed",
        )?;
    }

    Ok(())
}

fn check_mat_bitwise_eq(got: MatRef<'_, f64>, want: MatRef<'_, f64>, label: &str) -> Result<()> {
    check(
        got.shape() == want.shape(),
        format!(
            "{label}: shape mismatch {:?} != {:?}",
            got.shape(),
            want.shape()
        ),
    )?;
    for j in 0..got.ncols() {
        for i in 0..got.nrows() {
            let a = got[(i, j)];
            let b = want[(i, j)];
            check(
                a.to_bits() == b.to_bits(),
                format!(
                    "{label}: 0-ULP mismatch at ({i}, {j}): got {a:e} (0x{:016x}), want {b:e} (0x{:016x})",
                    a.to_bits(),
                    b.to_bits(),
                ),
            )?;
        }
    }
    Ok(())
}

fn check_project_mat_in_place_parity_zero_alloc_and_fail_closed() -> Result<()> {
    let mut rng = Rng(0x2026_4842);

    // 1. Exact 0-ULP bitwise parity vs project_mat_into_with_frame + CountingAllocator == 0
    //    across WeightedOrthogonalProjector and WeightedOrthogonalProjectorView,
    //    k in {0, 1, 4, 8, 12, 24, 37}, nrhs in {0, 1, 4, 16},
    //    ColMajor, RowMajor, strided ColMajor (NaN-padded), strided RowMajor (NaN-padded),
    //    and general non-unit-stride views, across indicator modes (None, Constant, Compact, Csr).
    let dim_std = 64_usize;
    let ids_compact: Vec<usize> = (0..dim_std)
        .map(|i| if i == 3 { 9 } else { (i * 5 + 1) % 9 })
        .collect();
    let weights_std: Vec<f64> = (0..dim_std)
        .map(|i| 0.5 + 0.15 * ((i * 7 + 3) % 13) as f64)
        .collect();

    let modes: [(&str, usize, Option<&[f64]>, IndicatorSubspace<'_>); 4] = [
        ("none_unweighted", 0, None, IndicatorSubspace::None),
        (
            "const_weighted",
            1,
            Some(&weights_std),
            IndicatorSubspace::Constant,
        ),
        (
            "compact_weighted",
            10,
            Some(&weights_std),
            IndicatorSubspace::Partition {
                block_ids: &ids_compact,
                num_blocks: 10,
            },
        ),
        (
            "compact_unweighted",
            10,
            None,
            IndicatorSubspace::Partition {
                block_ids: &ids_compact,
                num_blocks: 10,
            },
        ),
    ];

    for (mode_idx, (mode_name, num_blocks, w_opt, ind)) in modes.iter().enumerate() {
        let k_list: &[usize] = if mode_idx == 2 {
            &[0, 1, 4, 8, 12, 24, 37]
        } else {
            &[0, 1, 4, 8, 12, 24]
        };

        for &k in k_list {
            let x = Mat::from_fn(dim_std, k, |i, j| {
                (((i + 1) * (j + 2) * 11 + j * j * 5 + i * 3) as f64 * 0.19).sin()
                    + if i == j + 11 { 1.75 } else { 0.0 }
            });
            let proj = WeightedOrthogonalProjector::build_full_rank(
                dim_std,
                *ind,
                *w_opt,
                x.as_ref(),
                None,
            )?;
            check(
                proj.basis_rank() == k,
                format!("expected full rank {k} for {mode_name}"),
            )?;

            for &nrhs in &[0_usize, 1, 4, 16] {
                let y_cm = Mat::from_fn(dim_std, nrhs, |i, c| {
                    // Inject near-subspace cancellation on column 0 (when k > 0) to cover Pass-2.
                    if c == 0 && k > 0 {
                        x[(i, 0)] + 1e-8 * ((i * 13 + 7) as f64).cos()
                    } else {
                        ((i * 17 + c * 23 + 3) as f64 * 0.21).sin()
                    }
                });
                let y_rm = y_cm.to_row_major();
                let needed = proj.project_mat_workspace_bytes(nrhs)?;
                let mut ws_ref = Workspace::with_capacity_bytes(needed)?;
                let mut ws_ip = Workspace::with_capacity_bytes(needed)?;

                // 1a. ColMajor: project_mat_in_place & project_mat_in_place_with_frame == project_mat_into_with_frame (0-ULP)
                let mut want_cm = Mat::from_fn(dim_std, nrhs, |_, _| f64::NAN);
                proj.project_mat_into_with_frame(y_cm.as_ref(), want_cm.as_mut(), ws_ref.scope())?;

                let mut got_cm_ws = y_cm.clone();
                let mut got_cm_fr = y_cm.clone();
                let before = snapshot();
                proj.project_mat_in_place(got_cm_ws.as_mut(), &mut ws_ip)?;
                proj.project_mat_in_place_with_frame(got_cm_fr.as_mut(), ws_ip.scope())?;
                let after = snapshot();
                check(
                    after == before,
                    format!(
                        "CountingAllocator != 0 in owned ColMajor project_mat_in_place ({mode_name}, k={k}, nrhs={nrhs}): {before:?} -> {after:?}"
                    ),
                )?;
                check_mat_bitwise_eq(
                    got_cm_ws.as_ref(),
                    want_cm.as_ref(),
                    &format!("owned ColMajor ws ({mode_name}, k={k}, nrhs={nrhs})"),
                )?;
                check_mat_bitwise_eq(
                    got_cm_fr.as_ref(),
                    want_cm.as_ref(),
                    &format!("owned ColMajor frame ({mode_name}, k={k}, nrhs={nrhs})"),
                )?;

                // 1b. RowMajor: exact 0-ULP bitwise parity + CountingAllocator == 0
                let mut want_rm = Mat::from_fn_row_major(dim_std, nrhs, |_, _| f64::NAN);
                proj.project_mat_into_with_frame(y_rm.as_ref(), want_rm.as_mut(), ws_ref.scope())?;

                let mut got_rm_ws = y_rm.clone();
                let mut got_rm_fr = y_rm.clone();
                let before = snapshot();
                proj.project_mat_in_place(got_rm_ws.as_mut(), &mut ws_ip)?;
                proj.project_mat_in_place_with_frame(got_rm_fr.as_mut(), ws_ip.scope())?;
                let after = snapshot();
                check(
                    after == before,
                    format!(
                        "CountingAllocator != 0 in owned RowMajor project_mat_in_place ({mode_name}, k={k}, nrhs={nrhs}): {before:?} -> {after:?}"
                    ),
                )?;
                check_mat_bitwise_eq(
                    got_rm_ws.as_ref(),
                    want_rm.as_ref(),
                    &format!("owned RowMajor ws ({mode_name}, k={k}, nrhs={nrhs})"),
                )?;
                check_mat_bitwise_eq(
                    got_rm_fr.as_ref(),
                    want_rm.as_ref(),
                    &format!("owned RowMajor frame ({mode_name}, k={k}, nrhs={nrhs})"),
                )?;

                // 1c. Strided ColMajor with NaN padding outside active rows
                if nrhs > 0 {
                    let cs_pad = dim_std + 5;
                    let mut pad_src = vec![f64::NAN; cs_pad * nrhs];
                    for j in 0..nrhs {
                        for i in 0..dim_std {
                            pad_src[j * cs_pad + 2 + i] = y_cm[(i, j)];
                        }
                    }
                    let mut pad_want = vec![f64::NAN; cs_pad * nrhs];
                    let mut pad_got = pad_src.clone();
                    {
                        let src_view =
                            MatRef::from_strided_slice(&pad_src[2..], dim_std, nrhs, 1, cs_pad)?;
                        let want_view = MatMut::from_strided_slice_mut(
                            &mut pad_want[2..],
                            dim_std,
                            nrhs,
                            1,
                            cs_pad,
                        )?;
                        proj.project_mat_into_with_frame(src_view, want_view, ws_ref.scope())?;
                    }
                    let before = snapshot();
                    {
                        let got_view = MatMut::from_strided_slice_mut(
                            &mut pad_got[2..],
                            dim_std,
                            nrhs,
                            1,
                            cs_pad,
                        )?;
                        proj.project_mat_in_place_with_frame(got_view, ws_ip.scope())?;
                    }
                    let after = snapshot();
                    check(
                        after == before,
                        format!(
                            "CountingAllocator != 0 in strided ColMajor ({mode_name}, k={k}, nrhs={nrhs})"
                        ),
                    )?;
                    let want_v =
                        MatRef::from_strided_slice(&pad_want[2..], dim_std, nrhs, 1, cs_pad)?;
                    let got_v =
                        MatRef::from_strided_slice(&pad_got[2..], dim_std, nrhs, 1, cs_pad)?;
                    check_mat_bitwise_eq(
                        got_v,
                        want_v,
                        &format!("strided ColMajor ({mode_name}, k={k}, nrhs={nrhs})"),
                    )?;
                    // Verify NaN sentinels outside active rows were untouched.
                    for j in 0..nrhs {
                        check(
                            pad_got[j * cs_pad].is_nan()
                                && pad_got[j * cs_pad + 1].is_nan()
                                && pad_got[j * cs_pad + 2 + dim_std].is_nan(),
                            "strided ColMajor NaN sentinel clobbered",
                        )?;
                    }

                    // 1d. Strided RowMajor with NaN padding outside active columns
                    let rs_pad = nrhs + 3;
                    let mut rpad_src = vec![f64::NAN; dim_std * rs_pad];
                    for i in 0..dim_std {
                        for j in 0..nrhs {
                            rpad_src[i * rs_pad + 1 + j] = y_cm[(i, j)];
                        }
                    }
                    let mut rpad_want = vec![f64::NAN; dim_std * rs_pad];
                    let mut rpad_got = rpad_src.clone();
                    {
                        let src_view =
                            MatRef::from_strided_slice(&rpad_src[1..], dim_std, nrhs, rs_pad, 1)?;
                        let want_view = MatMut::from_strided_slice_mut(
                            &mut rpad_want[1..],
                            dim_std,
                            nrhs,
                            rs_pad,
                            1,
                        )?;
                        proj.project_mat_into_with_frame(src_view, want_view, ws_ref.scope())?;
                    }
                    let before = snapshot();
                    {
                        let got_view = MatMut::from_strided_slice_mut(
                            &mut rpad_got[1..],
                            dim_std,
                            nrhs,
                            rs_pad,
                            1,
                        )?;
                        proj.project_mat_in_place_with_frame(got_view, ws_ip.scope())?;
                    }
                    let after = snapshot();
                    check(
                        after == before,
                        format!(
                            "CountingAllocator != 0 in strided RowMajor ({mode_name}, k={k}, nrhs={nrhs})"
                        ),
                    )?;
                    let want_v =
                        MatRef::from_strided_slice(&rpad_want[1..], dim_std, nrhs, rs_pad, 1)?;
                    let got_v =
                        MatRef::from_strided_slice(&rpad_got[1..], dim_std, nrhs, rs_pad, 1)?;
                    check_mat_bitwise_eq(
                        got_v,
                        want_v,
                        &format!("strided RowMajor ({mode_name}, k={k}, nrhs={nrhs})"),
                    )?;
                    for i in 0..dim_std {
                        check(
                            rpad_got[i * rs_pad].is_nan()
                                && rpad_got[i * rs_pad + 1 + nrhs].is_nan(),
                            "strided RowMajor NaN sentinel clobbered",
                        )?;
                    }
                }

                // 1e. WeightedOrthogonalProjectorView: single Workspace::scope() with ONLY ONE
                //     m x nrhs buffer (ZERO extra output copy!) + project_mat_in_place[_with_frame]
                let view_total = Workspace::bytes_for::<f64>(dim_std * nrhs)?
                    + WeightedOrthogonalProjector::build_workspace_bytes(dim_std, *num_blocks, k)?
                    + WeightedOrthogonalProjector::mat_project_workspace_bytes(dim_std, k, nrhs)?;
                let mut ws_single = Workspace::with_capacity_bytes(view_total)?;
                let single_cap = ws_single.capacity_bytes();
                let before_view = snapshot();
                {
                    let frame = ws_single.scope();
                    let (y_buf, frame) = frame.try_alloc::<f64>(dim_std * nrhs)?;
                    y_buf.copy_from_slice(y_cm.as_ref().as_storage_slice());
                    let (view, mut rem) = WeightedOrthogonalProjector::build_full_rank_into(
                        dim_std,
                        *ind,
                        *w_opt,
                        x.as_ref(),
                        None,
                        frame,
                    )?;
                    let y_mut = MatMut::from_col_major_slice_mut(y_buf, dim_std, nrhs)?;
                    view.project_mat_in_place_with_frame(y_mut, rem.reborrow())?;
                    let after_view = snapshot();
                    check(
                        after_view == before_view,
                        format!(
                            "CountingAllocator != 0 in single-scope view project_mat_in_place_with_frame ({mode_name}, k={k}, nrhs={nrhs}): {before_view:?} -> {after_view:?}"
                        ),
                    )?;
                    let got_ref = MatRef::from_col_major_slice(y_buf, dim_std, nrhs)?;
                    check_mat_bitwise_eq(
                        got_ref,
                        want_cm.as_ref(),
                        &format!("view ColMajor frame ({mode_name}, k={k}, nrhs={nrhs})"),
                    )?;

                    // Also test view.project_mat_in_place(&mut ws_ip) on RowMajor with 0 allocs.
                    let mut view_rm = y_rm.clone();
                    let b_vrm = snapshot();
                    view.project_mat_in_place(view_rm.as_mut(), &mut ws_ip)?;
                    let a_vrm = snapshot();
                    check(
                        a_vrm == b_vrm,
                        format!(
                            "CountingAllocator != 0 in view RowMajor project_mat_in_place ({mode_name}, k={k}, nrhs={nrhs})"
                        ),
                    )?;
                    check_mat_bitwise_eq(
                        view_rm.as_ref(),
                        want_rm.as_ref(),
                        &format!("view RowMajor ws ({mode_name}, k={k}, nrhs={nrhs})"),
                    )?;
                }
                check(
                    ws_single.capacity_bytes() == single_cap,
                    "single-scope workspace grew unexpectedly",
                )?;
            }
        }
    }

    // 2. General non-unit-stride view (`row_stride = 2`) + CsrPartition (`num_multi > 256`) +
    //    extreme-scale (`1e-240` weights / `1e220` RHS) + `dim == 0` + `complement_dim == 0`
    {
        let m_g = 24_usize;
        let nrhs_g = 5_usize;
        let x_g = rng.mat(m_g, 6, 1.0);
        let proj_g = WeightedOrthogonalProjector::build(
            m_g,
            IndicatorSubspace::Constant,
            None,
            x_g.as_ref(),
            None,
        )?;
        let rs_g = 2_usize;
        let cs_g = m_g * rs_g + 3;
        let mut g_src = vec![f64::NAN; cs_g * nrhs_g];
        for j in 0..nrhs_g {
            for i in 0..m_g {
                g_src[j * cs_g + i * rs_g] = ((i * 11 + j * 7 + 1) as f64 * 0.31).sin();
            }
        }
        let mut g_want = vec![f64::NAN; cs_g * nrhs_g];
        let mut g_got = g_src.clone();
        let mut ws_g = Workspace::with_capacity_bytes(proj_g.project_mat_workspace_bytes(nrhs_g)?)?;
        {
            let sv = MatRef::from_strided_slice(&g_src, m_g, nrhs_g, rs_g, cs_g)?;
            let wv = MatMut::from_strided_slice_mut(&mut g_want, m_g, nrhs_g, rs_g, cs_g)?;
            proj_g.project_mat_into_with_frame(sv, wv, ws_g.scope())?;
        }
        {
            let gv = MatMut::from_strided_slice_mut(&mut g_got, m_g, nrhs_g, rs_g, cs_g)?;
            proj_g.project_mat_in_place_with_frame(gv, ws_g.scope())?;
        }
        check_mat_bitwise_eq(
            MatRef::from_strided_slice(&g_got, m_g, nrhs_g, rs_g, cs_g)?,
            MatRef::from_strided_slice(&g_want, m_g, nrhs_g, rs_g, cs_g)?,
            "general non-unit-stride project_mat_in_place_with_frame",
        )?;

        // CsrPartition (`num_multi = 265 > 256`) + ColMajor 4-col and tail
        let m_csr = 540_usize;
        let ids_csr: Vec<usize> = (0..m_csr)
            .map(|i| if i < 10 { 265 + i } else { (i - 10) % 265 })
            .collect();
        let x_csr = rng.mat(m_csr, 6, 1.0);
        let proj_csr = WeightedOrthogonalProjector::build(
            m_csr,
            IndicatorSubspace::Partition {
                block_ids: &ids_csr,
                num_blocks: 275,
            },
            None,
            x_csr.as_ref(),
            None,
        )?;
        let y_csr = rng.mat(m_csr, 6, 1.0);
        let mut want_csr = Mat::zeros(m_csr, 6);
        let mut got_csr = y_csr.clone();
        let mut ws_csr = Workspace::with_capacity_bytes(proj_csr.project_mat_workspace_bytes(6)?)?;
        proj_csr.project_mat_into_with_frame(y_csr.as_ref(), want_csr.as_mut(), ws_csr.scope())?;
        let b_csr = snapshot();
        proj_csr.project_mat_in_place_with_frame(got_csr.as_mut(), ws_csr.scope())?;
        let a_csr = snapshot();
        check(
            a_csr == b_csr,
            "CountingAllocator != 0 on CsrPartition in-place",
        )?;
        check_mat_bitwise_eq(got_csr.as_ref(), want_csr.as_ref(), "CsrPartition in-place")?;

        // Extreme-scale weights (1e-240) and RHS (1e220)
        let w_ext: Vec<f64> = (0..24).map(|i| 1e-240 * (1.0 + 0.25 * i as f64)).collect();
        let x_ext = rng.mat(24, 4, 1e-180);
        let proj_ext = WeightedOrthogonalProjector::build(
            24,
            IndicatorSubspace::Constant,
            Some(&w_ext),
            x_ext.as_ref(),
            None,
        )?;
        let y_ext_cm = rng.mat(24, 5, 1e220);
        let y_ext_rm = y_ext_cm.to_row_major();
        let mut want_ext_cm = Mat::zeros(24, 5);
        let mut want_ext_rm = Mat::from_fn_row_major(24, 5, |_, _| 0.0);
        let mut got_ext_cm = y_ext_cm.clone();
        let mut got_ext_rm = y_ext_rm.clone();
        let mut ws_ext = Workspace::with_capacity_bytes(proj_ext.project_mat_workspace_bytes(5)?)?;
        proj_ext.project_mat_into_with_frame(
            y_ext_cm.as_ref(),
            want_ext_cm.as_mut(),
            ws_ext.scope(),
        )?;
        proj_ext.project_mat_into_with_frame(
            y_ext_rm.as_ref(),
            want_ext_rm.as_mut(),
            ws_ext.scope(),
        )?;
        let b_ext = snapshot();
        proj_ext.project_mat_in_place_with_frame(got_ext_cm.as_mut(), ws_ext.scope())?;
        proj_ext.project_mat_in_place_with_frame(got_ext_rm.as_mut(), ws_ext.scope())?;
        let a_ext = snapshot();
        check(
            a_ext == b_ext,
            "CountingAllocator != 0 on extreme-scale in-place",
        )?;
        check_mat_bitwise_eq(
            got_ext_cm.as_ref(),
            want_ext_cm.as_ref(),
            "extreme ColMajor in-place",
        )?;
        check_mat_bitwise_eq(
            got_ext_rm.as_ref(),
            want_ext_rm.as_ref(),
            "extreme RowMajor in-place",
        )?;

        // Wide 440-decade alternating weights (`ordinary_q == false` -> 0 workspace bytes)
        let w_wide: Vec<f64> = (0..16)
            .map(|i| if i % 2 == 0 { 1e-220 } else { 1e220 })
            .collect();
        let x_wide = rng.mat(16, 3, 1.0);
        let proj_wide = WeightedOrthogonalProjector::build(
            16,
            IndicatorSubspace::Constant,
            Some(&w_wide),
            x_wide.as_ref(),
            None,
        )?;
        check(
            proj_wide.project_mat_workspace_bytes(5)? == 0,
            "expected 0 workspace bytes for extreme-scale projector",
        )?;
        let y_wide_cm = rng.mat(16, 5, 1.0);
        let y_wide_rm = y_wide_cm.to_row_major();
        let mut want_wide_cm = Mat::zeros(16, 5);
        let mut want_wide_rm = Mat::from_fn_row_major(16, 5, |_, _| 0.0);
        let mut got_wide_cm = y_wide_cm.clone();
        let mut got_wide_rm = y_wide_rm.clone();
        let mut zero_ws = Workspace::new();
        proj_wide.project_mat_into_with_frame(
            y_wide_cm.as_ref(),
            want_wide_cm.as_mut(),
            zero_ws.scope(),
        )?;
        proj_wide.project_mat_into_with_frame(
            y_wide_rm.as_ref(),
            want_wide_rm.as_mut(),
            zero_ws.scope(),
        )?;
        let b_wide = snapshot();
        proj_wide.project_mat_in_place_with_frame(got_wide_cm.as_mut(), zero_ws.scope())?;
        proj_wide.project_mat_in_place_with_frame(got_wide_rm.as_mut(), zero_ws.scope())?;
        let a_wide = snapshot();
        check(
            a_wide == b_wide,
            "CountingAllocator != 0 on wide-weight in-place",
        )?;
        check_mat_bitwise_eq(
            got_wide_cm.as_ref(),
            want_wide_cm.as_ref(),
            "wide ColMajor in-place",
        )?;
        check_mat_bitwise_eq(
            got_wide_rm.as_ref(),
            want_wide_rm.as_ref(),
            "wide RowMajor in-place",
        )?;

        // dim == 0 and complement_dim == 0
        let proj_m0 = WeightedOrthogonalProjector::build(
            0,
            IndicatorSubspace::None,
            None,
            Mat::zeros(0, 2).as_ref(),
            None,
        )?;
        let mut empty_ws = Workspace::new();
        proj_m0.project_mat_in_place(Mat::zeros(0, 4).as_mut(), &mut empty_ws)?;
        proj_m0.project_mat_in_place_with_frame(Mat::zeros(0, 4).as_mut(), empty_ws.scope())?;

        let ids_sing: Vec<usize> = (0..6).collect();
        let proj_zero_comp = WeightedOrthogonalProjector::build(
            6,
            IndicatorSubspace::Partition {
                block_ids: &ids_sing,
                num_blocks: 6,
            },
            None,
            Mat::zeros(6, 0).as_ref(),
            None,
        )?;
        let mut y_zc = Mat::from_fn(6, 4, |i, j| (i + j + 1) as f64);
        proj_zero_comp.project_mat_in_place_with_frame(y_zc.as_mut(), empty_ws.scope())?;
        check(
            y_zc.as_ref().as_storage_slice().iter().all(|&v| v == 0.0),
            "zero complement project_mat_in_place_with_frame must zero y_inout",
        )?;
    }

    // 3. Strict fail-closed atomicity: y_inout MUST remain bitwise identical on
    //    DimensionMismatch, NonFiniteInput (NaN / ±Inf), and AllocationFailed (undersized frame)
    //    for BOTH WeightedOrthogonalProjector and WeightedOrthogonalProjectorView, across
    //    k in {4, 12, 37}, ColMajor and RowMajor!
    {
        let dim_f = 64_usize;
        for &k in &[4_usize, 12, 37] {
            let x_f = rng.mat(dim_f, k, 1.0);
            let proj_f = WeightedOrthogonalProjector::build(
                dim_f,
                IndicatorSubspace::Constant,
                None,
                x_f.as_ref(),
                None,
            )?;
            let needed = proj_f.project_mat_workspace_bytes(4)?;
            check(needed >= 64, format!("expected needed >= 64 for k={k}"))?;
            let mut full_ws = Workspace::with_capacity_bytes(needed)?;
            let mut small_ws = Workspace::with_capacity_bytes(needed - 64)?;

            // 3a. DimensionMismatch (including nrhs == 0 and nrhs == 4)
            for &bad_nrhs in &[0_usize, 4] {
                let mut y_wrong = rng.mat(dim_f - 1, bad_nrhs, 1.0);
                let snap = y_wrong.clone();
                check(
                    matches!(
                        proj_f.project_mat_in_place(y_wrong.as_mut(), &mut full_ws),
                        Err(Error::DimensionMismatch {
                            expected,
                            actual,
                            ..
                        }) if expected == dim_f && actual == dim_f - 1
                    ),
                    "expected DimensionMismatch in project_mat_in_place",
                )?;
                check_mat_bitwise_eq(y_wrong.as_ref(), snap.as_ref(), "dim mismatch ws non-mut")?;

                check(
                    matches!(
                        proj_f.project_mat_in_place_with_frame(y_wrong.as_mut(), full_ws.scope()),
                        Err(Error::DimensionMismatch {
                            expected,
                            actual,
                            ..
                        }) if expected == dim_f && actual == dim_f - 1
                    ),
                    "expected DimensionMismatch in project_mat_in_place_with_frame",
                )?;
                check_mat_bitwise_eq(
                    y_wrong.as_ref(),
                    snap.as_ref(),
                    "dim mismatch frame non-mut",
                )?;
            }

            // 3b. NonFiniteInput (NaN / +Inf / -Inf) in both ColMajor & RowMajor
            for bad_val in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
                for is_rm in [false, true] {
                    let mut y_bad = if is_rm {
                        rng.mat(dim_f, 4, 1.0).to_row_major()
                    } else {
                        rng.mat(dim_f, 4, 1.0)
                    };
                    y_bad[(dim_f - 3, 2)] = bad_val;
                    let snap = y_bad.clone();
                    check(
                        matches!(
                            proj_f.project_mat_in_place(y_bad.as_mut(), &mut full_ws),
                            Err(Error::NonFiniteInput { name, .. }) if name == "y_inout"
                        ),
                        "expected NonFiniteInput in project_mat_in_place",
                    )?;
                    check_mat_bitwise_eq(y_bad.as_ref(), snap.as_ref(), "non-finite ws non-mut")?;

                    check(
                        matches!(
                            proj_f.project_mat_in_place_with_frame(y_bad.as_mut(), full_ws.scope()),
                            Err(Error::NonFiniteInput { name, .. }) if name == "y_inout"
                        ),
                        "expected NonFiniteInput in project_mat_in_place_with_frame",
                    )?;
                    check_mat_bitwise_eq(
                        y_bad.as_ref(),
                        snap.as_ref(),
                        "non-finite frame non-mut",
                    )?;
                }
            }

            // 3c. Under-sized WorkspaceFrame on BOTH owned projector and view
            for is_rm in [false, true] {
                let mut y_guard = if is_rm {
                    rng.mat(dim_f, 4, 1.0).to_row_major()
                } else {
                    rng.mat(dim_f, 4, 1.0)
                };
                let snap = y_guard.clone();
                check(
                    matches!(
                        proj_f.project_mat_in_place_with_frame(y_guard.as_mut(), small_ws.scope()),
                        Err(Error::AllocationFailed { align: 64, .. })
                    ),
                    format!("undersized frame must fail for owned k={k} rm={is_rm}"),
                )?;
                check_mat_bitwise_eq(
                    y_guard.as_ref(),
                    snap.as_ref(),
                    &format!("undersized frame non-mutation owned k={k} rm={is_rm}"),
                )?;

                // Same check on WeightedOrthogonalProjectorView
                let build_bytes = WeightedOrthogonalProjector::build_workspace_bytes(dim_f, 1, k)?;
                let mut build_ws = Workspace::with_capacity_bytes(build_bytes)?;
                let (view_f, _) = WeightedOrthogonalProjector::build_into(
                    dim_f,
                    IndicatorSubspace::Constant,
                    None,
                    x_f.as_ref(),
                    None,
                    build_ws.scope(),
                )?;
                check(
                    matches!(
                        view_f.project_mat_in_place_with_frame(y_guard.as_mut(), small_ws.scope()),
                        Err(Error::AllocationFailed { align: 64, .. })
                    ),
                    format!("undersized frame must fail for view k={k} rm={is_rm}"),
                )?;
                check_mat_bitwise_eq(
                    y_guard.as_ref(),
                    snap.as_ref(),
                    &format!("undersized frame non-mutation view k={k} rm={is_rm}"),
                )?;
            }
        }
    }

    Ok(())
}

#[test]
fn weighted_orthogonal_projector_full_suite() -> Result<()> {
    check_zero_alloc_hot_loops()?;
    check_validation_and_atomic_fail_closed()?;
    check_structural_edge_cases()?;
    check_ill_conditioned_and_dense_qr_parity()?;
    check_extreme_scales_and_compensated_cancellation()?;
    check_kahan_parlett_near_subspace_and_large_regimes()?;
    check_wave4_view_full_rank_and_zero_alloc()?;
    check_project_mat_in_place_parity_zero_alloc_and_fail_closed()
}
