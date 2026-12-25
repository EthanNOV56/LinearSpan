//! Pure-safe BLIS 64-byte aligned panel packing parameterized across ISA microkernel
//! geometries (`(MR, NR) = (8, 6)` on `x86_64` AVX2, `(8, 4)` on `aarch64` NEON, and
//! arbitrary const-generic `(TILE_MR, TILE_NR)`), fused weighted Gram packing (`O(1)` in `n`,
//! zero `n x p` `wx` allocation), cache-blocking geometry, and deterministic output-slab
//! partitioning.
//!
//! Contains strictly zero `unsafe` code. All buffers come from [`linearspan_core::WorkspaceFrame`] 64-byte
//! aligned slices or stack micro-tiles.

#[cfg(feature = "rayon")]
use std::sync::Mutex;

use linearspan_core::{MatMut, MatRef, Par, Result};
#[cfg(feature = "rayon")]
use linearspan_core::{WorkspaceFrame, auto_gemm_par, execute_chunks, in_outer_rayon_worker};

/// Active ISA microkernel row register tile (`2` AVX2 `__m256d` vectors on `x86_64` or
/// `4` NEON `float64x2_t` vectors on `aarch64` = `8` `f64` lanes).
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
pub(crate) const MR: usize = 8;
#[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
pub(crate) const MR: usize = 4;

/// Active ISA microkernel column register tile (`6` columns -> `12` YMM accumulators on
/// `x86_64` AVX2; `4` columns -> `16` 128-bit `v0..v31` accumulators on `aarch64` NEON).
#[cfg(target_arch = "x86_64")]
pub(crate) const NR: usize = 6;
#[cfg(not(target_arch = "x86_64"))]
pub(crate) const NR: usize = 4;

/// Full rectangular BLIS evaluation (`0 <= global_i < m`, `0 <= global_j < n`).
pub(crate) const TRI_NONE: u8 = 0;
/// Lower-triangular BLIS evaluation (`global_i >= global_j`).
pub(crate) const TRI_LOWER: u8 = 1;
/// Upper-triangular BLIS evaluation (`global_i <= global_j`).
pub(crate) const TRI_UPPER: u8 = 2;

/// Returns `true` when every entry of an `mr_tile x nr_tile` micro-tile at global top-left
/// `(gi0, gj0)` lies inside the active output region selected by `MODE`.
#[inline]
#[must_use]
pub(crate) const fn tile_is_full_rect<const MODE: u8>(
    gi0: usize,
    gj0: usize,
    mr_tile: usize,
    nr_tile: usize,
) -> bool {
    match MODE {
        TRI_LOWER => gi0 + 1 >= gj0 + nr_tile,
        TRI_UPPER => gi0 + mr_tile <= gj0 + 1,
        _ => true,
    }
}

/// Active local row range `ir_start..ir_end` (stepped by `TILE_MR`) within an `mc`-row `ic` panel
/// starting at global row `gi_ic_min`, against a `jr` strip `[gj_jr_min, gj_jr_min + nr_tile)`.
#[inline]
#[must_use]
pub(crate) const fn tri_ir_bounds<const MODE: u8, const TILE_MR: usize>(
    gi_ic_min: usize,
    mc: usize,
    gj_jr_min: usize,
    nr_tile: usize,
) -> (usize, usize) {
    let ir_start = if MODE == TRI_LOWER {
        (gj_jr_min.saturating_sub(gi_ic_min) / TILE_MR) * TILE_MR
    } else {
        0
    };
    let ir_end = if MODE == TRI_UPPER {
        let lim = (gj_jr_min + nr_tile).saturating_sub(gi_ic_min);
        if lim < mc { lim } else { mc }
    } else {
        mc
    };
    (ir_start, ir_end)
}

// An 8-row and a 6-column strip of this depth take 28 KiB together.
// Kept fixed as a compile-time reduction constant so Par::Seq, 1T == NT,
// and scalar vs SIMD remain 0-ULP bit-identical across all machines.
pub(crate) use super::PRODUCT_DEPTH as KC;

/// Portable L2/L3 cache byte defaults used when runtime cache topology is unavailable.
#[cfg(not(miri))]
const DEFAULT_L2_BYTES: usize = 512 * 1024;
#[cfg(not(miri))]
const DEFAULT_L3_BYTES: usize = 8 * 1024 * 1024;

/// Analytical bounds for cache-derived L2 panel height `MC` (multiple of `2 * MR = 16`)
/// and L3 panel width `NC` (multiple of `NR = 6`).
///
/// Per Goto & van de Geijn (2008) and BLIS (Low et al., 2016), the packed `A` panel
/// (`MC * KC * sizeof(f64)`) must fit within BOTH ~50% of per-thread L2 cache AND the
/// L1 data TLB working set (~64 4 KiB pages = 256 KiB, capping `MC` at `128` for `KC = 256`).
#[cfg(not(miri))]
pub(crate) const MC_MIN: usize = 64;
#[cfg(not(miri))]
pub(crate) const MC_MAX: usize = 128;
#[cfg(not(miri))]
pub(crate) const NC_MIN: usize = 384;
#[cfg(not(miri))]
pub(crate) const NC_MAX: usize = 1536;

#[cfg(miri)]
pub(crate) const MC_MIN: usize = 16;
#[cfg(miri)]
pub(crate) const NC_MIN: usize = 24;
#[cfg(all(miri, feature = "rayon"))]
pub(crate) const NC_MAX: usize = 24;

/// Maximum leading dimension / outer extent for unpacked compact streaming kernels
/// (bounded to limit L1d/TLB stride conflict misses independently of L2 capacity).
#[cfg(all(not(miri), target_arch = "x86_64"))]
pub(crate) const STREAM_DIM_MAX: usize = 256;
#[cfg(all(miri, target_arch = "x86_64"))]
pub(crate) const STREAM_DIM_MAX: usize = 32;

/// Derive BLIS cache-blocking `(MC, NC)` for an arbitrary `(mr, nr)` microkernel tile from
/// per-thread L2 and shared L3 capacities for the fixed reduction depth [`KC`].
///
/// - Packed `A` (`MC * KC * 8` bytes) targets ~50% of per-thread L2, rounded down to a
///   multiple of `2 * mr` and clamped to `[MC_MIN, MC_MAX]`.
/// - Packed `B` (`KC * NC * 8` bytes) targets ~25% of shared L3, rounded down to a
///   multiple of `nr` and clamped to `[NC_MIN, NC_MAX]`.
#[cfg(not(miri))]
#[must_use]
pub(crate) const fn derive_blocking_for(
    mr: usize,
    nr: usize,
    l2_bytes: Option<usize>,
    l3_bytes: Option<usize>,
) -> (usize, usize) {
    let elem_col_bytes = KC * size_of::<f64>();
    let l2 = match l2_bytes {
        Some(v) if v > 0 => v,
        _ => DEFAULT_L2_BYTES,
    };
    let l3 = match l3_bytes {
        Some(v) if v > 0 => v,
        _ => DEFAULT_L3_BYTES,
    };
    let mc_unit = 2 * mr;
    let mc_min = MC_MIN.div_ceil(mc_unit) * mc_unit;
    let mc_max = (MC_MAX / mc_unit) * mc_unit;
    let mc_raw = (l2 / 2) / elem_col_bytes;
    let mc_aligned = (mc_raw / mc_unit) * mc_unit;
    let mc = if mc_aligned < mc_min {
        mc_min
    } else if mc_aligned > mc_max {
        mc_max
    } else {
        mc_aligned
    };

    let nc_min = NC_MIN.div_ceil(nr) * nr;
    let nc_max = (NC_MAX / nr) * nr;
    let nc_raw = (l3 / 4) / elem_col_bytes;
    let nc_aligned = (nc_raw / nr) * nr;
    let nc = if nc_aligned < nc_min {
        nc_min
    } else if nc_aligned > nc_max {
        nc_max
    } else {
        nc_aligned
    };
    (mc, nc)
}

/// Derive BLIS cache-blocking `(MC, NC)` for the active target `(MR, NR)` microkernel tile.
#[cfg(not(miri))]
#[must_use]
pub(crate) const fn derive_blocking(
    l2_bytes: Option<usize>,
    l3_bytes: Option<usize>,
) -> (usize, usize) {
    derive_blocking_for(MR, NR, l2_bytes, l3_bytes)
}

#[cfg(not(miri))]
#[inline]
fn detect_arch_cache_sizes() -> (Option<usize>, Option<usize>) {
    #[cfg(target_arch = "x86_64")]
    {
        super::x86_avx2_direct::detect_cache_sizes()
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        (None, None)
    }
}

/// Process-wide cached `(MC, NC)` blocking derived from architectural cache capacities.
#[inline]
#[must_use]
pub(crate) fn cache_blocking() -> (usize, usize) {
    #[cfg(miri)]
    {
        (MC_MIN, NC_MIN)
    }
    #[cfg(not(miri))]
    {
        static BLOCKING: std::sync::OnceLock<(usize, usize)> = std::sync::OnceLock::new();
        *BLOCKING.get_or_init(|| {
            let (l2, l3) = detect_arch_cache_sizes();
            derive_blocking(l2, l3)
        })
    }
}

/// Active cache-derived L2 panel height `MC`.
#[inline]
#[must_use]
pub(crate) fn mc() -> usize {
    cache_blocking().0
}

/// Maximum outer dimension for zero-pack direct register-tiled small GEMM / SYRK.
#[cfg(target_arch = "x86_64")]
pub(crate) const DIRECT_SMALL_DIM_MAX: usize = 32;

/// Maximum inner reduction dimension `k` for zero-pack direct register-tiled small GEMM / SYRK.
#[cfg(target_arch = "x86_64")]
pub(crate) const DIRECT_SMALL_K_MAX: usize = MICRO_KC;

/// Minimum FMA count per worker for a full-depth rectangular panel.
#[cfg(all(feature = "rayon", not(miri)))]
const MIN_PAR_SLAB_FMAS: u128 = 420_000;
#[cfg(all(feature = "rayon", miri))]
const MIN_PAR_SLAB_FMAS: u128 = 1;

/// Production crossover per worker for triangular and shallow products.
/// Direct Gram uses this cutoff even when only one worker is available.
#[cfg(any(feature = "rayon", target_arch = "x86_64"))]
pub(super) const SYRK_SLAB_FMAS: usize = 1_600_000;

/// Maximum `m * n * k` work volume using the direct/stack small-matrix fast path without
/// touching `Workspace` panel allocation.
pub(crate) const SMALL_MNK_MAX: usize = 4_096;

/// Dimension threshold `min(m, n, k) <= 16` activating the small-matrix fast path.
pub(crate) const SMALL_DIM_MAX: usize = 16;

/// Stack micro-panel reduction sub-chunk (`8 * 64 * 8 = 4 KiB` for `A`, `6 * 64 * 8 = 3 KiB`
/// for `B`). Divides `KC` evenly so YMM accumulators stay live across the entire `KC` block
/// and produce 0-ULP identical results to full BLIS workspace packing.
#[cfg(not(miri))]
pub(crate) const MICRO_KC: usize = 64;
#[cfg(miri)]
pub(crate) const MICRO_KC: usize = 16;

/// Maximum number of disjoint parallel output slabs allocated on the stack when `rayon` is active.
#[cfg(feature = "rayon")]
const MAX_PAR_SLABS: usize = if cfg!(miri) { 4 } else { 32 };

/// Minimum slab width (at least one `MR = 8` strip, `>= 4` scalar slab width) per parallel worker.
#[cfg(feature = "rayon")]
const MIN_PAR_SLAB_WIDTH: usize = 8;

/// Returns `true` when `(m, n, k)` should bypass full BLIS `Workspace` panel packing in `gemm`.
#[inline]
#[must_use]
pub(crate) const fn is_small_gemm(m: usize, n: usize, k: usize) -> bool {
    m.saturating_mul(n).saturating_mul(k) <= SMALL_MNK_MAX
        || (m <= SMALL_DIM_MAX || n <= SMALL_DIM_MAX || k <= SMALL_DIM_MAX)
}

/// Returns `true` when a symmetric `n x n` rank-`k` update (`syrk` / `gram_xtwx`) should run
/// via the stack small-matrix fast path without `Workspace` packing.
#[inline]
#[must_use]
pub(crate) const fn is_small_symmetric(n: usize, k: usize) -> bool {
    n.saturating_mul(n).saturating_mul(k) <= SMALL_MNK_MAX || n <= SMALL_DIM_MAX
}

/// Round `len` up to the next multiple of `TILE`.
#[inline]
#[must_use]
pub(crate) const fn round_up_tile<const TILE: usize>(len: usize) -> usize {
    len.div_ceil(TILE) * TILE
}

/// Round `m` up to the next multiple of [`MR`].
#[cfg(target_arch = "x86_64")]
#[inline]
#[must_use]
pub(crate) const fn round_up_mr(m: usize) -> usize {
    round_up_tile::<MR>(m)
}

/// Round `n` up to the next multiple of [`NR`].
#[cfg(feature = "rayon")]
#[inline]
#[must_use]
pub(crate) const fn round_up_nr(n: usize) -> usize {
    round_up_tile::<NR>(n)
}

/// Required `f64` elements for a packed panel of `extent x kc` tiled by `TILE`.
#[inline]
#[must_use]
pub(crate) const fn packed_panel_elems<const TILE: usize>(extent: usize, kc: usize) -> usize {
    round_up_tile::<TILE>(extent) * kc
}

/// Required `f64` elements for a packed `mc x kc` `A` panel (`round_up_tile::<MR>(mc) * kc`).
#[inline]
#[must_use]
pub(crate) const fn packed_a_elems(mc: usize, kc: usize) -> usize {
    packed_panel_elems::<MR>(mc, kc)
}

/// Required `f64` elements for a packed `kc x nc` `B` panel (`round_up_tile::<NR>(nc) * kc`).
#[inline]
#[must_use]
pub(crate) const fn packed_b_elems(nc: usize, kc: usize) -> usize {
    packed_panel_elems::<NR>(nc, kc)
}

/// Elements of `f64` scratch required by a single sequential BLIS slab of shape `(m, n, k)`
/// for an arbitrary `(mr, nr)` microkernel tile and `(mc_cap, nc_cap)` blocking bounds.
#[inline]
#[must_use]
pub(crate) const fn slab_scratch_elems_for(
    mr: usize,
    nr: usize,
    mc_cap: usize,
    nc_cap: usize,
    m: usize,
    n: usize,
    k: usize,
) -> usize {
    if m == 0 || n == 0 || k == 0 {
        return 0;
    }
    let mc = if m < mc_cap { m } else { mc_cap };
    let nc = if n < nc_cap { n } else { nc_cap };
    let kc = if k < KC { k } else { KC };
    let pa = mc.div_ceil(mr) * mr * kc;
    let pb = nc.div_ceil(nr) * nr * kc;
    // Every slab starts at a fresh cache line even with odd reduction depths.
    (pa + pb).next_multiple_of(8)
}

/// Elements of `f64` scratch required by a single sequential BLIS slab of shape `(m, n, k)`
/// on the active target `(MR, NR)` microkernel tile.
#[inline]
#[must_use]
pub(crate) fn blis_single_slab_scratch_elems(m: usize, n: usize, k: usize) -> usize {
    let (mc_cap, nc_cap) = cache_blocking();
    slab_scratch_elems_for(MR, NR, mc_cap, nc_cap, m, n, k)
}

/// Scale or zero only the entries of `c` inside `MODE` (`TRI_NONE`, `TRI_LOWER`, `TRI_UPPER`),
/// leaving any strict opposite triangle unread and untouched.
pub(crate) fn scale_or_zero_mode<const MODE: u8>(
    mut c: MatMut<'_, f64>,
    row_off: usize,
    col_off: usize,
    beta: f64,
) {
    if MODE == TRI_NONE {
        scale_or_zero_mat(c, beta);
        return;
    }
    if c.is_empty() || beta == 1.0 {
        return;
    }
    let (m, n) = (c.nrows(), c.ncols());
    for j in 0..n {
        let gj = col_off + j;
        let (r0, r1) = if MODE == TRI_LOWER {
            (gj.saturating_sub(row_off).min(m), m)
        } else if gj < row_off {
            (0, 0)
        } else {
            (0, (gj - row_off + 1).min(m))
        };
        if r0 >= r1 {
            continue;
        }
        if let Some(col_s) = c.col_slice_mut(r0, j, r1 - r0) {
            if beta == 0.0 {
                col_s.fill(0.0);
            } else {
                for v in col_s {
                    *v *= beta;
                }
            }
        } else if beta == 0.0 {
            for i in r0..r1 {
                c[(i, j)] = 0.0;
            }
        } else {
            for i in r0..r1 {
                c[(i, j)] *= beta;
            }
        }
    }
}

/// Scale every element of `c` in place by `beta`, or overwrite with `0.0` when `beta == 0.0`
/// without reading pre-existing entries (`NaN`-safe).
pub(crate) fn scale_or_zero_mat(mut c: MatMut<'_, f64>, beta: f64) {
    if c.is_empty() || beta == 1.0 {
        return;
    }
    if beta == 0.0 {
        c.fill(0.0);
        return;
    }
    if let Some(flat) = c.try_as_col_major_slice_mut() {
        for v in flat {
            *v *= beta;
        }
        return;
    }
    if let Some(flat) = c.try_as_row_major_slice_mut() {
        for v in flat {
            *v *= beta;
        }
        return;
    }
    let nrows = c.nrows();
    let ncols = c.ncols();
    if c.row_stride() <= c.col_stride() {
        for j in 0..ncols {
            for i in 0..nrows {
                c[(i, j)] *= beta;
            }
        }
    } else {
        for i in 0..nrows {
            for j in 0..ncols {
                c[(i, j)] *= beta;
            }
        }
    }
}

/// Mirror the strict lower triangle (`i > j`) of a square matrix onto its strict upper triangle
/// (`j < i`) so `m[(i, j)].to_bits() == m[(j, i)].to_bits()` for all `i, j`.
#[inline]
pub(crate) fn mirror_lower_to_upper(m: &mut MatMut<'_, f64>) {
    let n = m.nrows();
    if let Some(flat) = m.try_as_col_major_slice_mut() {
        // Stream two cache lines per destination column. The leading
        // columns own the source rectangle below this diagonal block.
        const WIDTH: usize = 16;
        for j in (0..n).step_by(WIDTH) {
            let end = (j + WIDTH).min(n);
            let (leading, trailing) = flat.split_at_mut(end * n);
            for src in j..end {
                for dst in src + 1..end {
                    leading[dst * n + src] = leading[src * n + dst];
                }
            }
            if end == n {
                break;
            }
            let source = &leading[j * n..];
            for (i, col) in trailing.chunks_exact_mut(n).enumerate() {
                for (r, value) in col[j..j + WIDTH].iter_mut().enumerate() {
                    *value = source[r * n + end + i];
                }
            }
        }
        return;
    }
    if let Some(flat) = m.try_as_row_major_slice_mut() {
        for j in 0..n {
            for i in (j + 1)..n {
                flat[j * n + i] = flat[i * n + j];
            }
        }
        return;
    }
    for j in 0..n {
        for i in (j + 1)..n {
            let v = m[(i, j)];
            m[(j, i)] = v;
        }
    }
}

/// Resolve the number of disjoint parallel output slabs for a BLIS BLAS-3 kernel, gating both
/// `Par::Auto` and explicit `Par::Threads(t)` by [`MIN_PAR_SLAB_FMAS`] per slab.
#[cfg(feature = "rayon")]
#[inline]
#[must_use]
pub(crate) fn resolve_blis_par_slabs(
    m: usize,
    n: usize,
    k: usize,
    symmetric_lower: bool,
    par: Par,
    split_dim: usize,
) -> usize {
    let min_work = if !cfg!(miri) && (symmetric_lower || k < 96) {
        SYRK_SLAB_FMAS as u128
    } else {
        MIN_PAR_SLAB_FMAS
    };
    resolve_slab_count(m, n, k, symmetric_lower, par, split_dim, min_work)
}

#[cfg(feature = "rayon")]
pub(crate) fn resolve_lower_slabs(n: usize, k: usize, par: Par, split_dim: usize) -> usize {
    // A lower-only update counts just its active cells. Balanced cuts
    // make the shallow steps between Cholesky panels worth parallelizing.
    // Keep the threshold independent of k for a monotone scratch bound.
    let min_work = if cfg!(miri) { 1 } else { 320_000 };
    resolve_slab_count(n, n, k, true, par, split_dim, min_work)
}

#[cfg(feature = "rayon")]
fn resolve_slab_count(
    m: usize,
    n: usize,
    k: usize,
    symmetric_lower: bool,
    par: Par,
    split_dim: usize,
    per_worker: u128,
) -> usize {
    if split_dim < 2 * MIN_PAR_SLAB_WIDTH
        || matches!(par, Par::Seq | Par::Threads(0 | 1))
        || in_outer_rayon_worker()
    {
        return 1;
    }
    let work_fmas = if symmetric_lower {
        ((n as u128).saturating_mul((n as u128).saturating_add(1)) / 2).saturating_mul(k as u128)
    } else {
        (m as u128)
            .saturating_mul(n as u128)
            .saturating_mul(k as u128)
    };
    let max_by_work = (work_fmas / per_worker).min(MAX_PAR_SLABS as u128) as usize;
    if max_by_work <= 1 {
        return 1;
    }
    if par == Par::Auto && auto_gemm_par(m, k, n) == Par::Seq {
        return 1;
    }
    let desired = par.partition_budget().min(MAX_PAR_SLABS);
    let max_useful = split_dim / MIN_PAR_SLAB_WIDTH;
    desired.min(max_useful).min(max_by_work).max(1)
}

/// End of a contiguous slab. For a lower triangle, the first `r` rows
/// contain `r(r+1)/2` entries; for an upper triangle, the first `c` columns
/// contain `c(c+1)/2` entries. The nearest cumulative work to `w` occurs
/// at `floor(sqrt(2w))`, since the midpoint of two successive triangular
/// numbers is a half-square.
#[cfg(feature = "rayon")]
fn slab_end(
    dim: usize,
    part: usize,
    parts: usize,
    split_cols: bool,
    mode: u8,
    start: usize,
) -> usize {
    if part == parts {
        return dim;
    }
    let n = dim as u128;
    let p = parts as u128;
    let target = if mode != TRI_NONE {
        let from_end = (mode == TRI_LOWER) == split_cols;
        let i = if from_end { parts - part } else { part } as u128;
        let twice = n * (n + 1);
        // Divide first to avoid overflow even for a usize::MAX dimension.
        let count = ((twice / p) * i + (twice % p) * i / p).isqrt() as usize;
        if from_end { dim - count } else { count }
    } else {
        (n * part as u128 / p) as usize
    };
    let tile = if split_cols { NR } else { MR };
    let cut = ((target as u128 + (tile / 2) as u128) / tile as u128) * tile as u128;
    cut.clamp((start + 1) as u128, (dim - (parts - part)) as u128) as usize
}

/// Maximum slab span across `parts` disjoint slabs produced by [`slab_end`].
#[cfg(feature = "rayon")]
#[must_use]
pub(crate) fn max_par_slab_len<const MODE: u8>(
    dim: usize,
    parts: usize,
    split_cols: bool,
) -> usize {
    let mut start = 0_usize;
    let mut max_len = 0_usize;
    for part in 1..=parts {
        let end = slab_end(dim, part, parts, split_cols, MODE, start);
        max_len = max_len.max(end - start);
        start = end;
    }
    max_len
}

/// Owned disjoint output slab + per-slab 64B-aligned scratch slice handed to a Rayon worker.
#[cfg(feature = "rayon")]
struct BlisParSlab<'a> {
    mat: MatMut<'a, f64>,
    row_off: usize,
    col_off: usize,
    scratch: &'a mut [f64],
}

/// Partition `out` along columns (if column-major) or rows (if row-major) into `num_slabs`
/// disjoint slabs backed by `frame` and run `kernel` deterministically across workers.
#[cfg(feature = "rayon")]
pub(crate) fn run_blis_par_slabs<const MODE: u8>(
    out: MatMut<'_, f64>,
    par: Par,
    num_slabs: usize,
    per_slab: usize,
    frame: WorkspaceFrame<'_>,
    kernel: impl Fn(MatMut<'_, f64>, usize, usize, &mut [f64]) + Sync,
) -> Result<()> {
    let split_cols = out.is_col_major();
    let split_dim = if split_cols { out.ncols() } else { out.nrows() };
    let (all_scratch, _) = frame.try_alloc::<f64>(per_slab * num_slabs)?;
    let mut slabs: [Mutex<Option<BlisParSlab<'_>>>; MAX_PAR_SLABS] =
        [const { Mutex::new(None) }; MAX_PAR_SLABS];

    let mut mat_rem = out;
    let mut s_rem = all_scratch;
    let mut offset = 0_usize;
    for (idx, slot) in slabs.iter_mut().enumerate().take(num_slabs) {
        let len = slab_end(split_dim, idx + 1, num_slabs, split_cols, MODE, offset) - offset;
        let (mat_part, mat_next) = if split_cols {
            mat_rem.split_at_col_mut(len)?
        } else {
            mat_rem.split_at_row_mut(len)?
        };
        mat_rem = mat_next;
        let (s_part, s_next) = s_rem.split_at_mut(per_slab);
        s_rem = s_next;
        let (row_off, col_off) = if split_cols { (0, offset) } else { (offset, 0) };
        *slot.get_mut().unwrap_or_else(|e| e.into_inner()) = Some(BlisParSlab {
            mat: mat_part,
            row_off,
            col_off,
            scratch: s_part,
        });
        offset += len;
    }

    execute_chunks(par, num_slabs, 1, |start, end| {
        for slot in &slabs[start..end] {
            let item = slot.lock().unwrap_or_else(|e| e.into_inner()).take();
            if let Some(slab) = item {
                kernel(slab.mat, slab.row_off, slab.col_off, slab.scratch);
            }
        }
    });
    Ok(())
}

/// Each task owns entire columns or packed strips. Workers can share
/// the remaining work even when one core is busy. The order in which
/// they claim tasks never changes the reduction for a single entry.
#[cfg(any(feature = "rayon", target_arch = "x86_64"))]
pub(super) fn distribute_strips<T: Send>(
    data: &mut [T],
    width: usize,
    par: Par,
    count: usize,
    job: impl Fn(&mut [T], usize) + Sync,
) {
    share_tasks(
        data.chunks_mut(width).enumerate(),
        par,
        count,
        || (),
        |part, i, ()| job(part, i),
    );
}

/// Pack 16-row strips into two contiguous 8-row micro-panels (`[0..depth]` then `[depth..2*depth]`).
#[cfg(all(feature = "simd", target_arch = "x86_64"))]
pub(super) fn pack_overwrite_strips(
    packed: &mut [f64],
    a: &[f64],
    lda: usize,
    depth: usize,
    par: Par,
    count: usize,
) {
    let fill = |out: &mut [f64], strip: usize, range: std::ops::Range<usize>| {
        let lanes = out.as_chunks_mut::<MR>().0;
        for p in range {
            let start = p * lda + strip * 16;
            let col = a[start..start + 16].as_chunks::<MR>().0;
            lanes[p] = col[0];
            lanes[depth + p] = col[1];
        }
    };
    let span = 16 * depth;
    if count == 1 {
        const WIDTH: usize = 32;
        for head in (0..depth).step_by(WIDTH) {
            let end = (head + WIDTH).min(depth);
            for (strip, out) in packed.chunks_exact_mut(span).enumerate() {
                fill(out, strip, head..end);
            }
        }
    } else {
        distribute_strips(packed, span, par, count, |out, strip| {
            fill(out, strip, 0..depth);
        });
    }
}

/// Keep full strips for complete rounds. Split an incomplete final
/// round into half strips, down to the three-column kernel width.
/// The output has at least one full strip, so rows * width fits.
/// Resolve the preferred register tile once per worker and panel, outside
/// the queue lock. A migrated worker can finish with either tile shape.
#[cfg(any(target_arch = "x86_64", test))]
pub(super) fn distribute_columns(
    data: &mut [f64],
    rows: usize,
    par: Par,
    count: usize,
    wide: impl Fn() -> bool + Sync,
    job: impl Fn(&mut [f64], usize, bool) + Sync,
) {
    if count == 1 {
        return job(data, 0, wide());
    }
    let n = data.len() / rows;
    // Aim for at least eight strips per worker, capping queue traffic
    // for wide products. A short strip uses the 16 x 3 kernel.
    let half = NR / 2;
    let unit = if n < 8 * NR * count { half } else { NR };
    let width = n.div_ceil(count * 128).next_multiple_of(unit);
    let boundary = n - n % (width * count);
    let tail_width = (width / 2).max(half);
    let (full, tail) = data.split_at_mut(boundary * rows);
    let chunks = full
        .chunks_mut(width * rows)
        .enumerate()
        .map(|(j, s)| (j * width, s));
    let last = tail
        .chunks_mut(tail_width * rows)
        .enumerate()
        .map(|(j, s)| (boundary + j * tail_width, s));
    // A queue of three-column jobs always uses tall tiles.
    let select = || width >= NR && wide();
    share_tasks(chunks.chain(last), par, count, select, job);
}

#[cfg(any(feature = "rayon", target_arch = "x86_64", test))]
fn share_tasks<'a, T: Send + 'a, Hint: Copy>(
    tasks: impl Iterator<Item = (usize, &'a mut [T])> + Send,
    par: Par,
    count: usize,
    select: impl Fn() -> Hint + Sync,
    job: impl Fn(&mut [T], usize, Hint) + Sync,
) {
    if count == 1 {
        let hint = select();
        for (i, part) in tasks {
            job(part, i, hint);
        }
        return;
    }
    let queue = std::sync::Mutex::new(tasks);
    linearspan_core::execute_chunks(par, count, 1, |_, _| {
        let hint = select();
        loop {
            let task = queue.lock().unwrap_or_else(|e| e.into_inner()).next();
            let Some((i, part)) = task else {
                break;
            };
            job(part, i, hint);
        }
    });
}

/// Share one packed left panel for full symmetric overwrites fitting a
/// single depth block. Lower-only and accumulating updates retain their
/// original output orientation and packing.
pub(super) fn run_syrk_packed(
    out: MatMut<'_, f64>,
    a: MatRef<'_, f64>,
    mirror_upper: bool,
    overwrite: bool,
    par: Par,
    ws: &mut dyn crate::blas3::PackingScratch,
    kernel: impl Fn(MatMut<'_, f64>, usize, usize, (&mut [f64], Option<&[f64]>)) + Sync,
) -> Result<()> {
    let k = a.ncols();
    #[cfg(not(feature = "rayon"))]
    let _ = (a, overwrite);
    #[cfg(feature = "rayon")]
    let mut out = out;
    #[cfg(feature = "rayon")]
    let (mc_cap, nc_cap) = cache_blocking();
    #[cfg(feature = "rayon")]
    if mirror_upper
        && overwrite
        && (mc_cap.max(2 * MC_MIN)..=nc_cap).contains(&a.nrows())
        && k <= KC
        && let Some(flat) = out.try_as_col_major_slice_mut()
    {
        let n = a.nrows();
        let workers = resolve_blis_par_slabs(n, n, k, true, par, n);
        if workers > 1 {
            return shared_syrk(flat, a, par, workers, ws, kernel);
        }
    }
    run_symmetric_lower_packed(out, k, mirror_upper, par, ws, |m, i, j, s| {
        kernel(m, i, j, (s, None))
    })
}

/// Queue whole NR strips from the heavy end of the triangle. A late
/// worker can pick up a smaller strip without delaying a whole slab.
#[cfg(feature = "rayon")]
fn shared_syrk(
    flat: &mut [f64],
    a: MatRef<'_, f64>,
    par: Par,
    workers: usize,
    ws: &mut dyn crate::blas3::PackingScratch,
    kernel: impl Fn(MatMut<'_, f64>, usize, usize, (&mut [f64], Option<&[f64]>)) + Sync,
) -> Result<()> {
    let (n, k) = (a.nrows(), a.ncols());
    const TASKS: usize = 64;
    let width = round_up_nr(n.div_ceil(TASKS.min(16 * workers)));
    let size = packed_a_elems(n, k);
    let stride = packed_b_elems(width, k).next_multiple_of(8);
    // The full left panel and narrow worker panels fit in the original
    // budget of one MC x KC and one NC x KC block per worker.
    let total = size + workers * stride;
    let (scratch, _) = ws.packing_frame(total)?.try_alloc::<f64>(total)?;
    let (left, local) = scratch.split_at_mut(size);
    // The pack, update and mirror phases need one external pool entry.
    // In an existing batch the active policy already carries the budget.
    par.with_batch(|batch| {
        batch.run(|_| {
            distribute_strips(left, MR * k, par, workers, |dst, strip| {
                let row = strip * MR;
                pack_a_micro::<MR>(a, row, (n - row).min(MR), 0, k, dst);
            });

            let mut tasks = [const { None }; TASKS];
            let mut rest = MatMut::from_col_major_slice_mut(flat, n, n)?;
            for slot in tasks.iter_mut().take(n.div_ceil(width)) {
                let len = width.min(rest.ncols());
                let (block, tail) = rest.split_at_col_mut(len)?;
                *slot = Some(block);
                rest = tail;
            }
            let queue = Mutex::new(tasks.iter_mut().flatten().enumerate());
            distribute_strips(local, stride, par, workers, |scratch, _| {
                loop {
                    let task = queue.lock().unwrap_or_else(|e| e.into_inner()).next();
                    let Some((index, block)) = task else { break };
                    kernel(
                        block.reborrow_mut(),
                        0,
                        index * width,
                        (scratch, Some(left)),
                    );
                }
            });
            mirror_columns(flat, n, par, workers);
            Ok(())
        })
    })
}

/// Split each packed column at its diagonal. The lower suffixes are shared
/// read-only, and each worker gets exclusive upper prefixes. Reverse the
/// destination order to process the longest columns first.
#[cfg(feature = "rayon")]
fn mirror_columns(flat: &mut [f64], n: usize, par: Par, workers: usize) {
    let mut lower = [&[][..]; NC_MAX];
    let mut upper: [&mut [f64]; NC_MAX] = std::array::from_fn(|_| &mut [][..]);
    for (i, col) in flat.chunks_exact_mut(n).enumerate() {
        let (dst, src) = col.split_at_mut(i);
        lower[i] = src;
        upper[n - 1 - i] = dst;
    }
    const WIDTH: usize = 24;
    distribute_strips(&mut upper[..n], WIDTH, par, workers, |columns, _| {
        for start in (0..columns[0].len()).step_by(32) {
            for dst in columns.iter_mut() {
                let j = dst.len();
                if j <= start {
                    break;
                }
                for (i, slot) in dst[start..j.min(start + 32)].iter_mut().enumerate() {
                    *slot = lower[start + i][j - start - i];
                }
            }
        }
    });
}

/// Shared parallel/sequential driver running a packed BLIS lower-triangle kernel across slabs
/// and optionally mirroring the lower triangle to exact bitwise symmetry.
pub(crate) fn run_symmetric_lower_packed(
    mut out: MatMut<'_, f64>,
    k: usize,
    mirror_upper: bool,
    par: Par,
    ws: &mut dyn crate::blas3::PackingScratch,
    slab_fn: impl Fn(MatMut<'_, f64>, usize, usize, &mut [f64]) + Sync,
) -> Result<()> {
    let n = out.nrows();
    #[cfg(feature = "rayon")]
    {
        let split_dim = if out.is_col_major() || out.is_row_major() {
            n
        } else {
            0
        };
        let num_slabs = if mirror_upper {
            resolve_blis_par_slabs(n, n, k, true, par, split_dim)
        } else {
            resolve_lower_slabs(n, k, par, split_dim)
        };
        if num_slabs > 1 {
            let per_slab = blis_single_slab_scratch_elems(n, n, k);
            let frame = ws.packing_frame(per_slab * num_slabs)?;
            run_blis_par_slabs::<TRI_LOWER>(
                out.reborrow_mut(),
                par,
                num_slabs,
                per_slab,
                frame,
                slab_fn,
            )?;
            if mirror_upper {
                mirror_lower_to_upper(&mut out);
            }
            return Ok(());
        }
    }

    #[cfg(not(feature = "rayon"))]
    let _ = par;

    let per_slab = blis_single_slab_scratch_elems(n, n, k);
    let frame = ws.packing_frame(per_slab)?;
    let (scratch, _) = frame.try_alloc::<f64>(per_slab)?;
    slab_fn(out.reborrow_mut(), 0, 0, scratch);
    if mirror_upper {
        mirror_lower_to_upper(&mut out);
    }
    Ok(())
}

/// Maximum column width `n` for L1d-resident stack-packed `B` (`n <= 48, k <= MICRO_KC`),
/// allowing tall column-major `A` (`lda > 2 * mc_cap`) to stream directly without packing `A`.
#[cfg(all(not(miri), target_arch = "x86_64"))]
pub(super) const TALL_L1_B_COLS_MAX: usize = 48;
#[cfg(all(miri, target_arch = "x86_64"))]
pub(super) const TALL_L1_B_COLS_MAX: usize = 24;

/// Direct right-hand (`B`) column-major streaming descriptor when `B` does not require `NR`
/// panel packing.
#[derive(Clone, Copy)]
pub(super) struct DirectRight<'a> {
    pub(super) data: &'a [f64],
    pub(super) stride: usize,
}

impl<'a> DirectRight<'a> {
    #[inline]
    pub(super) fn select_col_major(
        c: &MatMut<'_, f64>,
        m: usize,
        b: MatRef<'a, f64>,
    ) -> Option<Self> {
        let (mc_cap, nc_cap) = cache_blocking();
        let col_c = c.is_col_major() && (c.nrows() <= 1 || c.row_stride() == 1);
        if !col_c {
            return None;
        }
        b.try_strided_col_major().and_then(|(data, ldb)| {
            (m <= mc_cap || ldb.saturating_mul(b.ncols().min(nc_cap)) <= nc_cap * KC)
                .then_some(Self { data, stride: ldb })
        })
    }
}

/// Direct left-hand (`A`) streaming descriptor when `A` has unit-stride columns (`row_stride == 1`)
/// and `C` is column-major (`row_stride == 1`).
#[cfg(target_arch = "x86_64")]
#[derive(Clone, Copy)]
pub(super) struct DirectLeft<'a> {
    pub(super) data: &'a [f64],
    pub(super) stride: usize,
    pub(super) tall_l1_b: bool,
}

/// Layout-aware packing-elimination plan for column-major `C` (after transposing row-major `C` via
/// $C^\top \leftarrow \beta C^\top + \alpha B^\top A^\top$).
#[cfg(target_arch = "x86_64")]
#[derive(Clone, Copy)]
pub(super) struct DirectPlan<'a> {
    pub(super) left: Option<DirectLeft<'a>>,
    pub(super) right: Option<DirectRight<'a>>,
}

#[cfg(target_arch = "x86_64")]
impl<'a> DirectPlan<'a> {
    #[inline]
    pub(super) fn select(c: &MatMut<'_, f64>, a: MatRef<'a, f64>, b: MatRef<'a, f64>) -> Self {
        Self::select_mode::<TRI_NONE>(c, a, b)
    }

    pub(super) fn select_mode<const MODE: u8>(
        c: &MatMut<'_, f64>,
        a: MatRef<'a, f64>,
        b: MatRef<'a, f64>,
    ) -> Self {
        let mc_cap = cache_blocking().0;
        let col_c = c.is_col_major() && (c.nrows() <= 1 || c.row_stride() == 1);
        let right = DirectRight::select_col_major(c, a.nrows(), b);
        let max_kc = a.ncols().min(KC);

        let left = if col_c {
            a.try_strided_col_major().and_then(|(data, lda)| {
                // Distinct 64B cache sets visited per column step `lda` in a 4 KiB/way (512 f64)
                // VIPT L1d cache: `sets = 512 / gcd(lda, 512)`. When `B` also streams unpacked
                // across multiple `NR` strips, pack `A` whenever `max_kc` exceeds 8 ways (`32 KiB`)
                // across those active sets (`8 * sets`) to prevent L1d set-associative thrashing.
                let l1d_sets = 1_usize << (9 - lda.trailing_zeros().min(9));
                let l1d_conflict_free =
                    right.is_none() || b.ncols() <= 2 * NR || max_kc <= 8 * l1d_sets;
                if a.nrows().is_multiple_of(MR)
                    && lda.is_multiple_of(MR)
                    && lda <= 2 * mc_cap
                    && l1d_conflict_free
                {
                    Some(DirectLeft {
                        data,
                        stride: lda,
                        tall_l1_b: false,
                    })
                } else if MODE == TRI_NONE
                    && lda > 2 * mc_cap
                    && b.ncols() <= TALL_L1_B_COLS_MAX
                    && a.ncols() <= MICRO_KC
                {
                    Some(DirectLeft {
                        data,
                        stride: lda,
                        tall_l1_b: true,
                    })
                } else {
                    None
                }
            })
        } else {
            None
        };

        // When `tall_l1_b` is active (`lda > 2 * mc_cap`, e.g. `(4096x32)*(32x32)`), `B` (`<= 64x48`)
        // is packed once into a compact L1d stack buffer so `jr` can run as the inner loop.
        if left.is_some_and(|l| l.tall_l1_b) {
            return Self { left, right: None };
        }
        Self { left, right }
    }
}

/// Compute effective `(max_mc, max_nc)` panel caps fitting strictly within `scratch_len`
/// (guaranteeing transposed row-major `C` calls never exceed caller `WorkspaceFrame` budgets).
#[cfg(target_arch = "x86_64")]
#[inline]
pub(super) fn effective_panel_caps(
    m: usize,
    n: usize,
    max_kc: usize,
    scratch_len: usize,
    plan: DirectPlan<'_>,
) -> (usize, usize) {
    let (mc_cap, nc_cap) = cache_blocking();
    let max_mc = if plan.left.is_none() {
        m.min(mc_cap)
    } else {
        0
    };
    if plan.right.is_some() {
        return (max_mc, n.min(nc_cap));
    }
    let avail_strips = scratch_len / max_kc.max(1);
    let b_strips_cap = avail_strips.saturating_sub(round_up_mr(max_mc)) / NR * NR;
    (max_mc, n.min(nc_cap.min(b_strips_cap.max(NR))))
}

impl<'a> DirectRight<'a> {
    #[inline]
    pub(super) fn columns(
        self,
        start: usize,
        width: usize,
        p0: usize,
        kc: usize,
    ) -> [&'a [f64]; NR] {
        std::array::from_fn(|j| {
            let offset = (start + j.min(width - 1)) * self.stride + p0;
            &self.data[offset..offset + kc]
        })
    }
}

/// Pack a single `mr_rem x kc` (`mr_rem <= TILE_MR`) micro-panel of
/// `a[r0..r0 + mr_rem, k0..k0 + kc]` into `dst[..TILE_MR * kc]` with zero-padded remainder lanes.
#[inline]
pub(crate) fn pack_a_micro<const TILE_MR: usize>(
    a: MatRef<'_, f64>,
    r0: usize,
    mr_rem: usize,
    k0: usize,
    kc: usize,
    dst: &mut [f64],
) {
    let strip = &mut dst[..TILE_MR * kc];
    if mr_rem == TILE_MR {
        if let Some((data, lda)) = a.try_strided_col_major() {
            for (p, chunk) in strip.as_chunks_mut::<TILE_MR>().0.iter_mut().enumerate() {
                let col_off = (k0 + p) * lda + r0;
                chunk.copy_from_slice(&data[col_off..col_off + TILE_MR]);
            }
            return;
        }
        if let Some((data, lda)) = a.try_strided_row_major() {
            let rows: [&[f64]; TILE_MR] = std::array::from_fn(|d| {
                let off = (r0 + d) * lda + k0;
                &data[off..off + kc]
            });
            for (p, chunk) in strip.as_chunks_mut::<TILE_MR>().0.iter_mut().enumerate() {
                for (slot, row_s) in chunk.iter_mut().zip(rows.iter()) {
                    *slot = row_s[p];
                }
            }
            return;
        }

        for (p, chunk) in strip.as_chunks_mut::<TILE_MR>().0.iter_mut().enumerate() {
            let kp = k0 + p;
            for (d, slot) in chunk.iter_mut().enumerate() {
                *slot = a[(r0 + d, kp)];
            }
        }
        return;
    }

    if mr_rem == 0 {
        strip.fill(0.0);
        return;
    }
    if let Some((data, lda)) = a.try_strided_col_major() {
        for (p, chunk) in strip.as_chunks_mut::<TILE_MR>().0.iter_mut().enumerate() {
            let col_off = (k0 + p) * lda + r0;
            chunk[..mr_rem].copy_from_slice(&data[col_off..col_off + mr_rem]);
            chunk[mr_rem..].fill(0.0);
        }
        return;
    }
    if let Some((data, lda)) = a.try_strided_row_major() {
        strip.fill(0.0);
        let chunks = strip.as_chunks_mut::<TILE_MR>().0;
        for d in 0..mr_rem {
            let row_s = &data[(r0 + d) * lda + k0..(r0 + d) * lda + k0 + kc];
            for (chunk, &val) in chunks.iter_mut().zip(row_s.iter()) {
                chunk[d] = val;
            }
        }
        return;
    }

    for (p, chunk) in strip.as_chunks_mut::<TILE_MR>().0.iter_mut().enumerate() {
        let kp = k0 + p;
        for (d, slot) in chunk.iter_mut().enumerate() {
            *slot = if d < mr_rem { a[(r0 + d, kp)] } else { 0.0 };
        }
    }
}

/// Pack a single `mr_rem x kc` (`mr_rem <= 8`) micro-panel into `dst[..8 * kc]`.
#[cfg(target_arch = "x86_64")]
#[inline]
pub(crate) fn pack_a_micro_8(
    a: MatRef<'_, f64>,
    r0: usize,
    mr_rem: usize,
    k0: usize,
    kc: usize,
    dst: &mut [f64],
) {
    pack_a_micro::<8>(a, r0, mr_rem, k0, kc, dst);
}

/// Pack an `mc x kc` block `a[r0..r0 + mc, k0..k0 + kc]` into contiguous `TILE_MR` micro-panels.
#[inline]
pub(crate) fn pack_a_panel_tiled<const TILE_MR: usize>(
    a: MatRef<'_, f64>,
    r0: usize,
    mc: usize,
    k0: usize,
    kc: usize,
    dst: &mut [f64],
) {
    let mut ir = 0_usize;
    let mut strip_off = 0_usize;
    let step = TILE_MR * kc;
    while ir < mc {
        let mr_rem = (mc - ir).min(TILE_MR);
        pack_a_micro::<TILE_MR>(
            a,
            r0 + ir,
            mr_rem,
            k0,
            kc,
            &mut dst[strip_off..strip_off + step],
        );
        ir += TILE_MR;
        strip_off += step;
    }
}

/// Pack an `mc x kc` block `a[r0..r0 + mc, k0..k0 + kc]` for the active target [`MR`].
pub(crate) fn pack_a_panel(
    a: MatRef<'_, f64>,
    r0: usize,
    mc: usize,
    k0: usize,
    kc: usize,
    dst: &mut [f64],
) {
    pack_a_panel_tiled::<MR>(a, r0, mc, k0, kc, dst);
}

/// Pack a single `kc x nr_rem` (`nr_rem <= TILE_NR`) micro-panel of
/// `b[k0..k0 + kc, c0..c0 + nr_rem]` into `dst[..TILE_NR * kc]` with zero-padded remainder lanes.
#[inline]
pub(crate) fn pack_b_micro<const TILE_NR: usize>(
    b: MatRef<'_, f64>,
    k0: usize,
    kc: usize,
    c0: usize,
    nr_rem: usize,
    dst: &mut [f64],
) {
    let strip = &mut dst[..TILE_NR * kc];
    if nr_rem == TILE_NR {
        if let Some((data, ldb)) = b.try_strided_row_major() {
            for (p, chunk) in strip.as_chunks_mut::<TILE_NR>().0.iter_mut().enumerate() {
                let row_off = (k0 + p) * ldb + c0;
                chunk.copy_from_slice(&data[row_off..row_off + TILE_NR]);
            }
            return;
        }
        if let Some((data, ldb)) = b.try_strided_col_major() {
            let cols: [&[f64]; TILE_NR] = std::array::from_fn(|d| {
                let off = (c0 + d) * ldb + k0;
                &data[off..off + kc]
            });
            for (p, chunk) in strip.as_chunks_mut::<TILE_NR>().0.iter_mut().enumerate() {
                for (slot, col_s) in chunk.iter_mut().zip(cols.iter()) {
                    *slot = col_s[p];
                }
            }
            return;
        }

        for (p, chunk) in strip.as_chunks_mut::<TILE_NR>().0.iter_mut().enumerate() {
            let kp = k0 + p;
            for (d, slot) in chunk.iter_mut().enumerate() {
                *slot = b[(kp, c0 + d)];
            }
        }
        return;
    }

    if nr_rem == 0 {
        strip.fill(0.0);
        return;
    }
    if let Some((data, ldb)) = b.try_strided_row_major() {
        for (p, chunk) in strip.as_chunks_mut::<TILE_NR>().0.iter_mut().enumerate() {
            let row_off = (k0 + p) * ldb + c0;
            chunk[..nr_rem].copy_from_slice(&data[row_off..row_off + nr_rem]);
            chunk[nr_rem..].fill(0.0);
        }
        return;
    }
    if let Some((data, ldb)) = b.try_strided_col_major() {
        strip.fill(0.0);
        let chunks = strip.as_chunks_mut::<TILE_NR>().0;
        for d in 0..nr_rem {
            let col_s = &data[(c0 + d) * ldb + k0..(c0 + d) * ldb + k0 + kc];
            for (chunk, &val) in chunks.iter_mut().zip(col_s.iter()) {
                chunk[d] = val;
            }
        }
        return;
    }

    for (p, chunk) in strip.as_chunks_mut::<TILE_NR>().0.iter_mut().enumerate() {
        let kp = k0 + p;
        for (d, slot) in chunk.iter_mut().enumerate() {
            *slot = if d < nr_rem { b[(kp, c0 + d)] } else { 0.0 };
        }
    }
}

/// Pack a single `kc x nr_rem` (`nr_rem <= 6`) micro-panel into `dst[..6 * kc]`.
#[cfg(target_arch = "x86_64")]
#[inline]
pub(crate) fn pack_b_micro_6(
    b: MatRef<'_, f64>,
    k0: usize,
    kc: usize,
    c0: usize,
    nr_rem: usize,
    dst: &mut [f64],
) {
    pack_b_micro::<6>(b, k0, kc, c0, nr_rem, dst);
}

/// Pack a `kc x nc` block `b[k0..k0 + kc, c0..c0 + nc]` into contiguous `TILE_NR` micro-panels.
#[inline]
pub(crate) fn pack_b_panel_tiled<const TILE_NR: usize>(
    b: MatRef<'_, f64>,
    k0: usize,
    kc: usize,
    c0: usize,
    nc: usize,
    dst: &mut [f64],
) {
    let mut jr = 0_usize;
    let mut strip_off = 0_usize;
    let step = TILE_NR * kc;
    while jr < nc {
        let nr_rem = (nc - jr).min(TILE_NR);
        pack_b_micro::<TILE_NR>(
            b,
            k0,
            kc,
            c0 + jr,
            nr_rem,
            &mut dst[strip_off..strip_off + step],
        );
        jr += TILE_NR;
        strip_off += step;
    }
}

/// Pack a `kc x nc` block `b[k0..k0 + kc, c0..c0 + nc]` for the active target [`NR`].
pub(crate) fn pack_b_panel(
    b: MatRef<'_, f64>,
    k0: usize,
    kc: usize,
    c0: usize,
    nc: usize,
    dst: &mut [f64],
) {
    pack_b_panel_tiled::<NR>(b, k0, kc, c0, nc, dst);
}

/// Pack a single `kc x nr_rem` (`nr_rem <= TILE_NR`) fused weighted micro-panel multiplying
/// `weights[k0 + p] * x[k0 + p, c0..c0 + nr_rem]` on the fly into `dst[..TILE_NR * kc]`, avoiding
/// any `n x p` intermediate `wx` allocation and supporting arbitrary signed weights.
#[inline]
pub(crate) fn pack_b_weighted_micro<const TILE_NR: usize>(
    x: MatRef<'_, f64>,
    weights: &[f64],
    k0: usize,
    kc: usize,
    c0: usize,
    nr_rem: usize,
    dst: &mut [f64],
) {
    let strip = &mut dst[..TILE_NR * kc];
    let w_slice = &weights[k0..k0 + kc];

    if nr_rem == TILE_NR {
        if let Some((data, ldx)) = x.try_strided_row_major() {
            for ((p, chunk), &w) in strip
                .as_chunks_mut::<TILE_NR>()
                .0
                .iter_mut()
                .enumerate()
                .zip(w_slice.iter())
            {
                let row_off = (k0 + p) * ldx + c0;
                let row_s = &data[row_off..row_off + TILE_NR];
                for (slot, &xv) in chunk.iter_mut().zip(row_s.iter()) {
                    *slot = w * xv;
                }
            }
            return;
        }
        if let Some((data, ldx)) = x.try_strided_col_major() {
            let cols: [&[f64]; TILE_NR] = std::array::from_fn(|d| {
                let off = (c0 + d) * ldx + k0;
                &data[off..off + kc]
            });
            for ((p, chunk), &w) in strip
                .as_chunks_mut::<TILE_NR>()
                .0
                .iter_mut()
                .enumerate()
                .zip(w_slice.iter())
            {
                for (slot, col_s) in chunk.iter_mut().zip(cols.iter()) {
                    *slot = w * col_s[p];
                }
            }
            return;
        }

        for ((p, chunk), &w) in strip
            .as_chunks_mut::<TILE_NR>()
            .0
            .iter_mut()
            .enumerate()
            .zip(w_slice.iter())
        {
            let kp = k0 + p;
            for (d, slot) in chunk.iter_mut().enumerate() {
                *slot = w * x[(kp, c0 + d)];
            }
        }
        return;
    }

    if nr_rem == 0 {
        strip.fill(0.0);
        return;
    }
    if let Some((data, ldx)) = x.try_strided_row_major() {
        for ((p, chunk), &w) in strip
            .as_chunks_mut::<TILE_NR>()
            .0
            .iter_mut()
            .enumerate()
            .zip(w_slice.iter())
        {
            let row_off = (k0 + p) * ldx + c0;
            let row_s = &data[row_off..row_off + nr_rem];
            for (slot, &xv) in chunk[..nr_rem].iter_mut().zip(row_s.iter()) {
                *slot = w * xv;
            }
            chunk[nr_rem..].fill(0.0);
        }
        return;
    }
    if let Some((data, ldx)) = x.try_strided_col_major() {
        strip.fill(0.0);
        let chunks = strip.as_chunks_mut::<TILE_NR>().0;
        for d in 0..nr_rem {
            let col_s = &data[(c0 + d) * ldx + k0..(c0 + d) * ldx + k0 + kc];
            for ((chunk, &xv), &w) in chunks.iter_mut().zip(col_s.iter()).zip(w_slice.iter()) {
                chunk[d] = w * xv;
            }
        }
        return;
    }

    for ((p, chunk), &w) in strip
        .as_chunks_mut::<TILE_NR>()
        .0
        .iter_mut()
        .enumerate()
        .zip(w_slice.iter())
    {
        let kp = k0 + p;
        for (d, slot) in chunk.iter_mut().enumerate() {
            *slot = if d < nr_rem { w * x[(kp, c0 + d)] } else { 0.0 };
        }
    }
}

/// Pack a single `kc x nr_rem` (`nr_rem <= 6`) fused weighted micro-panel into `dst[..6 * kc]`.
#[cfg(target_arch = "x86_64")]
#[inline]
pub(crate) fn pack_b_weighted_micro_6(
    x: MatRef<'_, f64>,
    weights: &[f64],
    k0: usize,
    kc: usize,
    c0: usize,
    nr_rem: usize,
    dst: &mut [f64],
) {
    pack_b_weighted_micro::<6>(x, weights, k0, kc, c0, nr_rem, dst);
}

/// Pack weighted columns `weights[k0 + p] * x[k0 + p, c0..c0 + nc]` fused on the fly into
/// contiguous `TILE_NR` micro-panels inside `dst[..round_up_tile::<TILE_NR>(nc) * kc]`.
#[inline]
pub(crate) fn pack_b_weighted_panel_tiled<const TILE_NR: usize>(
    x: MatRef<'_, f64>,
    weights: &[f64],
    k0: usize,
    kc: usize,
    c0: usize,
    nc: usize,
    dst: &mut [f64],
) {
    let mut jr = 0_usize;
    let mut strip_off = 0_usize;
    let step = TILE_NR * kc;
    while jr < nc {
        let nr_rem = (nc - jr).min(TILE_NR);
        pack_b_weighted_micro::<TILE_NR>(
            x,
            weights,
            k0,
            kc,
            c0 + jr,
            nr_rem,
            &mut dst[strip_off..strip_off + step],
        );
        jr += TILE_NR;
        strip_off += step;
    }
}

/// Pack weighted columns `weights[k0 + p] * x[k0 + p, c0..c0 + nc]` for the active target [`NR`].
pub(crate) fn pack_b_weighted_panel(
    x: MatRef<'_, f64>,
    weights: &[f64],
    k0: usize,
    kc: usize,
    c0: usize,
    nc: usize,
    dst: &mut [f64],
) {
    pack_b_weighted_panel_tiled::<NR>(x, weights, k0, kc, c0, nc, dst);
}

#[cfg(test)]
mod tests {
    use linearspan_core::{Mat, MatRef};

    use super::{
        KC, MC_MIN, MR, NC_MIN, NR, blis_single_slab_scratch_elems, cache_blocking, pack_a_panel,
        pack_a_panel_tiled, pack_b_panel, pack_b_panel_tiled, pack_b_weighted_panel,
        pack_b_weighted_panel_tiled, packed_a_elems, packed_b_elems, packed_panel_elems,
        slab_scratch_elems_for,
    };
    #[cfg(not(miri))]
    use super::{MC_MAX, NC_MAX, derive_blocking, derive_blocking_for};

    #[test]
    fn cache_derived_blocking_respects_bounds_alignment_and_monotonicity() {
        let (mc, nc) = cache_blocking();
        assert_eq!(mc % (2 * MR), 0);
        assert_eq!(nc % NR, 0);
        assert!(mc <= nc);
        #[cfg(miri)]
        assert_eq!((mc, nc), (MC_MIN, NC_MIN));

        #[cfg(not(miri))]
        {
            assert!((MC_MIN..=MC_MAX).contains(&mc));
            assert!((NC_MIN..=NC_MAX).contains(&nc));

            let fallback = derive_blocking(None, None);
            assert_eq!(fallback, derive_blocking(Some(0), Some(0)));
            assert!((MC_MIN..=MC_MAX).contains(&fallback.0));
            assert!((NC_MIN..=NC_MAX).contains(&fallback.1));
            assert_eq!(fallback.0 % (2 * MR), 0);
            assert_eq!(fallback.1 % NR, 0);

            // Monotonic with cache sizes and clamped cleanly across all ISA (MR, NR) geometries.
            for &(t_mr, t_nr, mid_nc) in &[(4, 4, 1024), (8, 4, 1024), (8, 6, 1020), (16, 6, 1020)]
            {
                let tiny = derive_blocking_for(t_mr, t_nr, Some(64 * 1024), Some(1024 * 1024));
                let small_l2 =
                    derive_blocking_for(t_mr, t_nr, Some(256 * 1024), Some(4 * 1024 * 1024));
                let mid = derive_blocking_for(t_mr, t_nr, Some(512 * 1024), Some(8 * 1024 * 1024));
                let large =
                    derive_blocking_for(t_mr, t_nr, Some(4 * 1024 * 1024), Some(64 * 1024 * 1024));
                assert_eq!(tiny, (MC_MIN, NC_MIN));
                assert!(tiny.0 <= small_l2.0 && small_l2.0 <= mid.0 && mid.0 <= large.0);
                assert!(tiny.1 <= small_l2.1 && small_l2.1 <= mid.1 && mid.1 <= large.1);
                assert_eq!(large, (MC_MAX, NC_MAX));
                assert_eq!(mid, (128, mid_nc));
                assert_eq!(mid.0 % (2 * t_mr), 0);
                assert_eq!(mid.1 % t_nr, 0);
            }
        }
    }

    #[test]
    fn column_queue_visits_each_column_once_across_rounds_and_tails() {
        let rows = 3;
        for n in [
            17, 47, 48, 49, 191, 192, 193, 197, 383, 512, 769, 1024, 1643,
        ] {
            for workers in [1, 2, 3, 4, 6, 8] {
                let mut data = vec![-1.; n * rows];
                let par = linearspan_core::Par::Threads(workers);
                use std::sync::atomic::{AtomicUsize, Ordering};
                let decisions = AtomicUsize::new(0);
                let has_six = workers == 1 || n >= 8 * NR * workers;
                super::distribute_columns(
                    &mut data,
                    rows,
                    par,
                    workers,
                    || {
                        decisions.fetch_add(1, Ordering::Relaxed);
                        true
                    },
                    |part, first, wide| {
                        assert_eq!(wide, has_six);
                        assert_eq!(part.len() % rows, 0);
                        for (i, cell) in part.iter_mut().enumerate() {
                            assert_eq!(*cell, -1.);
                            *cell = (first * rows + i) as f64;
                        }
                    },
                );
                assert_eq!(
                    decisions.load(Ordering::Relaxed),
                    if has_six { par.partition_budget() } else { 0 }
                );
                assert!(data.iter().enumerate().all(|(index, &v)| v == index as f64));
            }
        }
    }

    #[test]
    #[cfg(feature = "rayon")]
    fn slab_boundaries_cover_both_layouts_and_balance_triangular_work() {
        for n in [16, 31, 61, 131, 257, 513, 1024, usize::MAX] {
            for parts in 2..=super::MAX_PAR_SLABS.min(n / super::MIN_PAR_SLAB_WIDTH) {
                for cols in [false, true] {
                    for mode in [super::TRI_NONE, super::TRI_LOWER, super::TRI_UPPER] {
                        let mut start = 0;
                        for part in 1..=parts {
                            let end = super::slab_end(n, part, parts, cols, mode, start);
                            assert!(start < end && end <= n);
                            if n == 1024 && parts == 4 {
                                let len = end - start;
                                let from_end = (mode == super::TRI_LOWER) == cols;
                                let area = if mode == super::TRI_NONE {
                                    len * n
                                } else if from_end {
                                    len * (2 * n + 1 - start - end) / 2
                                } else {
                                    len * (start + end + 1) / 2
                                };
                                let target = if mode != super::TRI_NONE {
                                    n * (n + 1) / 2
                                } else {
                                    n * n
                                } / parts;
                                assert!(area.abs_diff(target) <= n * MR);
                                if part < parts {
                                    assert_eq!(end % if cols { NR } else { MR }, 0);
                                }
                            }
                            start = end;
                        }
                        assert_eq!(start, n);
                    }
                }
            }
        }
    }

    #[test]
    fn scratch_stride_keeps_every_slab_cache_line_aligned() {
        let (mc_cap, nc_cap) = cache_blocking();
        for (m, n, k) in [(23, 17, 21), (257, 131, 17), (1024, 1024, 257)] {
            let raw =
                packed_a_elems(m.min(mc_cap), k.min(KC)) + packed_b_elems(n.min(nc_cap), k.min(KC));
            let stride = blis_single_slab_scratch_elems(m, n, k);
            assert_eq!(stride % 8, 0);
            assert!((raw..raw + 8).contains(&stride));
        }
    }

    #[test]
    fn weighted_gram_ignores_unused_single_row_stride() {
        let x = MatRef::from_strided_slice(&[1.; 7], 1, 7, usize::MAX, 1).unwrap();
        let mut out = Mat::zeros(7, 7);
        crate::blas3::gram_xtwx_into(
            out.as_mut(),
            x,
            &[1.],
            linearspan_core::Par::Seq,
            &mut linearspan_core::Workspace::new(),
        )
        .unwrap();
        for i in 0..7 {
            for j in 0..7 {
                assert_eq!(out[(i, j)].to_bits(), 1.0_f64.to_bits());
            }
        }
    }

    #[test]
    fn pack_a_and_b_panels_match_exact_elements_and_zero_pad_across_all_layouts() {
        let (full_m, full_k, full_n) = (23, 19, 21);
        let a_cm = Mat::from_fn(full_m, full_k, |i, j| ((i * 7 + j * 3) as f64) * 0.25 - 2.0);
        let a_rm = a_cm.to_row_major();
        let a_t = a_cm.as_ref().transpose().to_owned_mat();

        // Non-unit strided view (`row_stride = 2, col_stride = 2 * full_m`) to cover fallback.
        let mut a_strided_buf = vec![0.0_f64; 2 * full_m * 2 * full_k];
        for j in 0..full_k {
            for i in 0..full_m {
                a_strided_buf[i * 2 + j * (2 * full_m)] = a_cm[(i, j)];
            }
        }
        let a_strided =
            MatRef::from_strided_slice(&a_strided_buf, full_m, full_k, 2, 2 * full_m).unwrap();

        let (r0, mc, k0, kc) = (2, 19, 3, 13);
        let mut buf_a = vec![f64::NAN; packed_a_elems(mc, kc)];
        for av in [
            a_cm.as_ref(),
            a_rm.as_ref(),
            a_t.as_ref().transpose(),
            a_strided,
        ] {
            buf_a.fill(f64::NAN);
            pack_a_panel(av, r0, mc, k0, kc, &mut buf_a);
            let num_strips = mc.div_ceil(MR);
            for s in 0..num_strips {
                for p in 0..kc {
                    for d in 0..MR {
                        let got = buf_a[(s * kc + p) * MR + d];
                        let lr = s * MR + d;
                        let want = if lr < mc {
                            a_cm[(r0 + lr, k0 + p)]
                        } else {
                            0.0
                        };
                        assert_eq!(got.to_bits(), want.to_bits());
                    }
                }
            }
        }

        let b_cm = Mat::from_fn(full_k, full_n, |i, j| {
            ((i * 5 + j * 11) as f64) * 0.125 - 1.5
        });
        let b_rm = b_cm.to_row_major();
        let b_t = b_cm.as_ref().transpose().to_owned_mat();
        let mut b_strided_buf = vec![0.0_f64; 2 * full_k * 2 * full_n];
        for j in 0..full_n {
            for i in 0..full_k {
                b_strided_buf[i * 2 + j * (2 * full_k)] = b_cm[(i, j)];
            }
        }
        let b_strided =
            MatRef::from_strided_slice(&b_strided_buf, full_k, full_n, 2, 2 * full_k).unwrap();

        let (c0, nc) = (2, 16);
        let weights: Vec<f64> = (0..full_k).map(|k| (k as f64) * 0.5 - 4.25).collect();
        let mut buf_b = vec![f64::NAN; packed_b_elems(nc, kc)];
        let mut buf_bw = vec![f64::NAN; packed_b_elems(nc, kc)];

        for bv in [
            b_cm.as_ref(),
            b_rm.as_ref(),
            b_t.as_ref().transpose(),
            b_strided,
        ] {
            buf_b.fill(f64::NAN);
            pack_b_panel(bv, k0, kc, c0, nc, &mut buf_b);
            buf_bw.fill(f64::NAN);
            pack_b_weighted_panel(bv, &weights, k0, kc, c0, nc, &mut buf_bw);

            let num_strips = nc.div_ceil(NR);
            for s in 0..num_strips {
                for p in 0..kc {
                    let w = weights[k0 + p];
                    for d in 0..NR {
                        let got = buf_b[(s * kc + p) * NR + d];
                        let got_w = buf_bw[(s * kc + p) * NR + d];
                        let lc = s * NR + d;
                        let (want, want_w) = if lc < nc {
                            let val = b_cm[(k0 + p, c0 + lc)];
                            (val, w * val)
                        } else {
                            (0.0, 0.0)
                        };
                        assert_eq!(got.to_bits(), want.to_bits());
                        assert_eq!(got_w.to_bits(), want_w.to_bits());
                    }
                }
            }
        }

        let (mc_cap, nc_cap) = cache_blocking();
        assert_eq!(blis_single_slab_scratch_elems(0, 10, 10), 0);
        assert_eq!(
            blis_single_slab_scratch_elems(19, 16, 13),
            (packed_a_elems(19.min(mc_cap), 13.min(KC))
                + packed_b_elems(16.min(nc_cap), 13.min(KC)))
            .next_multiple_of(8)
        );

        // Verify parameterized `(TILE_MR, TILE_NR)` packing across `(8, 4)` (NEON), `(8, 6)` (AVX2),
        // and `(4, 4)` (scalar) geometries on strided and transposed views.
        fn verify_geometry<const TMR: usize, const TNR: usize>(
            a_cm: &Mat<f64>,
            b_cm: &Mat<f64>,
            weights: &[f64],
        ) {
            let (r0, mc, k0, kc, c0, nc) = (1, 17, 2, 11, 1, 15);
            let mut pa = vec![f64::NAN; packed_panel_elems::<TMR>(mc, kc)];
            let mut pb = vec![f64::NAN; packed_panel_elems::<TNR>(nc, kc)];
            let mut pbw = vec![f64::NAN; packed_panel_elems::<TNR>(nc, kc)];
            let a_rm = a_cm.to_row_major();
            let b_rm = b_cm.to_row_major();
            for av in [a_cm.as_ref(), a_rm.as_ref()] {
                pa.fill(f64::NAN);
                pack_a_panel_tiled::<TMR>(av, r0, mc, k0, kc, &mut pa);
                for s in 0..mc.div_ceil(TMR) {
                    for p in 0..kc {
                        for d in 0..TMR {
                            let lr = s * TMR + d;
                            let want = if lr < mc {
                                a_cm[(r0 + lr, k0 + p)]
                            } else {
                                0.0
                            };
                            assert_eq!(pa[(s * kc + p) * TMR + d].to_bits(), want.to_bits());
                        }
                    }
                }
            }
            for bv in [b_cm.as_ref(), b_rm.as_ref()] {
                pb.fill(f64::NAN);
                pbw.fill(f64::NAN);
                pack_b_panel_tiled::<TNR>(bv, k0, kc, c0, nc, &mut pb);
                pack_b_weighted_panel_tiled::<TNR>(bv, weights, k0, kc, c0, nc, &mut pbw);
                for s in 0..nc.div_ceil(TNR) {
                    for p in 0..kc {
                        let w = weights[k0 + p];
                        for d in 0..TNR {
                            let lc = s * TNR + d;
                            let (want, want_w) = if lc < nc {
                                let v = b_cm[(k0 + p, c0 + lc)];
                                (v, w * v)
                            } else {
                                (0.0, 0.0)
                            };
                            assert_eq!(pb[(s * kc + p) * TNR + d].to_bits(), want.to_bits());
                            assert_eq!(pbw[(s * kc + p) * TNR + d].to_bits(), want_w.to_bits());
                        }
                    }
                }
            }
            let scratch = slab_scratch_elems_for(TMR, TNR, 128, 384, mc, nc, kc);
            assert_eq!(scratch % 8, 0);
            assert_eq!(scratch, (pa.len() + pb.len()).next_multiple_of(8));
        }

        verify_geometry::<4, 4>(&a_cm, &b_cm, &weights);
        verify_geometry::<8, 4>(&a_cm, &b_cm, &weights);
        verify_geometry::<8, 6>(&a_cm, &b_cm, &weights);
        verify_geometry::<16, 6>(&a_cm, &b_cm, &weights);
    }
}
