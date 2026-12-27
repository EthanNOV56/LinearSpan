//! Pure-safe BLIS triangular region helpers, output scaling/mirroring, direct-streaming
//! layout plans (`DirectPlan`, `DirectLeft`, `DirectRight`), and deterministic parallel
//! output-slab execution.
//!
//! Contains strictly zero `unsafe` code.
#![forbid(unsafe_code)]

#[cfg(feature = "rayon")]
use std::sync::Mutex;

use linearspan_core::{MatMut, MatRef, Par, Result};
#[cfg(feature = "rayon")]
use linearspan_core::{WorkspaceFrame, auto_gemm_par, execute_chunks, in_outer_rayon_worker};

#[cfg(any(feature = "rayon", target_arch = "x86_64"))]
use super::packing::MR;
#[cfg(target_arch = "x86_64")]
use super::packing::{
    DIRECT_SMALL_DIM_MAX, DIRECT_SMALL_K_MAX, MICRO_KC, is_small_gemm, is_small_symmetric,
    packed_panel_elems, round_up_mr, round_up_tile,
};
use super::packing::{KC, NR, blis_single_slab_scratch_elems, cache_blocking};
#[cfg(feature = "rayon")]
use super::packing::{MC_MIN, NC_MAX, pack_a_micro, packed_a_elems, packed_b_elems, round_up_nr};
#[cfg(target_arch = "x86_64")]
use super::stream::{is_ordinary_c_mode, is_ordinary_mat_fast};

/// Full rectangular BLIS evaluation (`0 <= global_i < m`, `0 <= global_j < n`).
pub(super) const TRI_NONE: u8 = 0;
/// Lower-triangular BLIS evaluation (`global_i >= global_j`).
pub(super) const TRI_LOWER: u8 = 1;
/// Upper-triangular BLIS evaluation (`global_i <= global_j`).
pub(super) const TRI_UPPER: u8 = 2;

/// Returns `true` when every entry of an `mr_tile x nr_tile` micro-tile at global top-left
/// `(gi0, gj0)` lies inside the active output region selected by `MODE`.
#[inline]
#[must_use]
pub(super) const fn tile_is_full_rect<const MODE: u8>(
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
pub(super) const fn tri_ir_bounds<const MODE: u8, const TILE_MR: usize>(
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

/// Minimum FMA count per worker for a full-depth rectangular panel.
#[cfg(all(feature = "rayon", not(miri)))]
const MIN_PAR_SLAB_FMAS: u128 = 420_000;
#[cfg(all(feature = "rayon", miri))]
const MIN_PAR_SLAB_FMAS: u128 = 1;

/// Production crossover per worker for triangular and shallow products.
/// Direct Gram uses this cutoff even when only one worker is available.
#[cfg(any(feature = "rayon", target_arch = "x86_64"))]
pub(super) const SYRK_SLAB_FMAS: usize = 1_600_000;

/// Maximum number of disjoint parallel output slabs allocated on the stack when `rayon` is active.
#[cfg(feature = "rayon")]
const MAX_PAR_SLABS: usize = if cfg!(miri) { 4 } else { 32 };

/// Minimum slab width (at least one `MR = 8` strip, `>= 4` scalar slab width) per parallel worker.
#[cfg(feature = "rayon")]
const MIN_PAR_SLAB_WIDTH: usize = 8;

/// Scale or zero only the entries of `c` inside `MODE` (`TRI_NONE`, `TRI_LOWER`, `TRI_UPPER`),
/// leaving any strict opposite triangle unread and untouched.
pub(super) fn scale_or_zero_mode<const MODE: u8>(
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
pub(super) fn scale_or_zero_mat(mut c: MatMut<'_, f64>, beta: f64) {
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
pub(super) fn mirror_lower_to_upper(m: &mut MatMut<'_, f64>) {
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
pub(super) fn resolve_blis_par_slabs(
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
pub(super) fn resolve_lower_slabs(n: usize, k: usize, par: Par, split_dim: usize) -> usize {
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
pub(super) fn max_par_slab_len<const MODE: u8>(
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
pub(super) fn run_blis_par_slabs<const MODE: u8>(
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

/// Parallel lower-to-upper mirroring for contiguous column-major square matrices within `NC_MAX`,
/// falling back cleanly to [`mirror_lower_to_upper`] for smaller, larger, or non-contiguous views.
#[cfg(all(feature = "rayon", target_arch = "x86_64"))]
pub(super) fn mirror_columns_par(m: &mut MatMut<'_, f64>, par: Par, workers: usize) {
    let n = m.nrows();
    if workers > 1
        && (128..=NC_MAX).contains(&n)
        && let Some(flat) = m.try_as_col_major_slice_mut()
    {
        mirror_columns(flat, n, par, workers);
        return;
    }
    mirror_lower_to_upper(m);
}

/// Phase-shift padding (`2 KiB = 32` L1d sets) between `pack_a` and `pack_b` on `x86_64` AVX-512
/// so `pack_b` lands at L1d set `32` instead of aliasing page-aligned `A`/`B`/`C`/`pack_a`.
#[cfg(target_arch = "x86_64")]
pub(super) const L1D_PHASE_PAD_F64: usize = if cfg!(miri) { 0 } else { 256 };

/// Per-worker L1d set-skew padding (`512 B = 8` L1d sets) between adjacent worker scratch buffers.
#[cfg(all(feature = "rayon", target_arch = "x86_64"))]
const WORKER_B_SKEW_F64: usize = if cfg!(miri) { 0 } else { 64 };

/// Maximum stack-allocated dynamic column/row tasks for shared-panel `16 x 8` parallel BLIS.
#[cfg(all(feature = "rayon", target_arch = "x86_64"))]
const MAX_COL_TASKS_512: usize = 64;

/// Borrow `8` consecutive unit-stride columns starting at `(i_base, j_base)` with length `len`.
#[cfg(target_arch = "x86_64")]
#[inline]
pub(super) fn with_col_slices_8_mut<R>(
    c: &mut MatMut<'_, f64>,
    i_base: usize,
    j_base: usize,
    len: usize,
    f: impl FnOnce([&mut [f64]; 8]) -> R,
) -> Option<R> {
    if !c.is_col_major() || j_base.checked_add(8).is_none_or(|end| end > c.ncols()) {
        return None;
    }
    let (_, rest) = c.reborrow_mut().split_at_col_mut(j_base).ok()?;
    let (mut left4, mut right4) = rest.split_at_col_mut(4).ok()?;
    let [c0, c1, c2, c3] = left4.col_slices_4_mut(i_base, 0, len)?;
    let [c4, c5, c6, c7] = right4.col_slices_4_mut(i_base, 0, len)?;
    Some(f([c0, c1, c2, c3, c4, c5, c6, c7]))
}

/// Active local row range `(r0, r1)` within an `mr_tile`-row tile at global top-left `(gi0, gj)`.
#[cfg(target_arch = "x86_64")]
#[inline]
pub(super) fn active_col_rows<const MODE: u8>(
    gi0: usize,
    gj: usize,
    mr_tile: usize,
) -> (usize, usize) {
    match MODE {
        TRI_LOWER => (gj.saturating_sub(gi0), mr_tile),
        TRI_UPPER => {
            if gj < gi0 {
                (1, 0)
            } else {
                (0, (gj - gi0 + 1).min(mr_tile))
            }
        }
        _ => (0, mr_tile),
    }
}

/// Portable first-principles BLAS-3 512-bit roofline packing-amortization predicate (layout-symmetric).
#[cfg(target_arch = "x86_64")]
#[inline]
#[must_use]
pub(super) fn use_avx512_blas3_for(
    m: usize,
    n: usize,
    k: usize,
    symmetric: bool,
    heavy_license: bool,
) -> bool {
    const MIN_LIGHT: u128 = 16_384;
    const MIN_HEAVY: u128 = 262_144;
    let min_k = if heavy_license { 32 } else { 16 };
    if k < min_k {
        return false;
    }
    let floor = if heavy_license { MIN_HEAVY } else { MIN_LIGHT };
    if symmetric {
        if is_small_symmetric(n, k)
            || (n <= DIRECT_SMALL_DIM_MAX && k <= DIRECT_SMALL_K_MAX)
            || n < 64
        {
            return false;
        }
        let (nu, ku) = (n as u128, k as u128);
        let work_fmas = (nu.saturating_mul(nu.saturating_add(1)) / 2).saturating_mul(ku);
        return work_fmas >= floor
            && 5_u128.saturating_mul(nu + 1).saturating_mul(ku)
                > 112_u128
                    .saturating_mul(ku)
                    .saturating_add(192_u128.saturating_mul(nu));
    }
    if is_small_gemm(m, n, k)
        || (m <= DIRECT_SMALL_DIM_MAX && n <= DIRECT_SMALL_DIM_MAX && k <= DIRECT_SMALL_K_MAX)
        || m < 16
        || n < 16
    {
        return false;
    }
    let (mu, nu, ku) = (m as u128, n as u128, k as u128);
    let mn = mu.saturating_mul(nu);
    let work_fmas = mn.saturating_mul(ku);
    if work_fmas < floor {
        return false;
    }
    let pad_mn = (round_up_tile::<16>(m) as u128)
        .saturating_mul(nu)
        .max((round_up_tile::<16>(n) as u128).saturating_mul(mu));
    12_u128.saturating_mul(work_fmas)
        > 7_u128
            .saturating_mul(pad_mn)
            .saturating_mul(ku)
            .saturating_add(42_u128.saturating_mul(mu + nu).saturating_mul(ku))
            .saturating_add(192_u128.saturating_mul(mn))
}

/// Effective `(max_mc, max_nc)` panel caps for `16 x 8` AVX-512 fitting inside `scratch_len`.
#[cfg(target_arch = "x86_64")]
#[inline]
pub(super) fn effective_panel_caps_512(
    (mc_cap, nc_cap): (usize, usize),
    m: usize,
    n: usize,
    max_kc: usize,
    scratch_len: usize,
) -> (usize, usize) {
    let max_mc = m.min(mc_cap);
    let pa_cap = packed_panel_elems::<16>(max_mc, max_kc).next_multiple_of(8);
    let b_rem = scratch_len.saturating_sub(pa_cap + L1D_PHASE_PAD_F64);
    let b_cap = ((b_rem / max_kc.max(1)) / 8 * 8).max(8);
    (max_mc, n.min(nc_cap.min(b_cap)))
}

/// Interior full `16 x 8` rectangle subrange `(rect0, rect1)` within `ir0..ir1` for `MODE`.
#[cfg(target_arch = "x86_64")]
#[inline]
pub(super) fn tri_rect_bounds_16x8<const MODE: u8>(
    gi_ic: usize,
    gj_jr: usize,
    ir0: usize,
    ir1: usize,
) -> (usize, usize) {
    let (r0, r1) = match MODE {
        TRI_LOWER => (
            round_up_tile::<16>((gj_jr + 7).saturating_sub(gi_ic)).max(ir0),
            (ir1 / 16) * 16,
        ),
        TRI_UPPER => (ir0, ((gj_jr + 1).saturating_sub(gi_ic).min(ir1) / 16) * 16),
        _ => (ir0, (ir1 / 16) * 16),
    };
    if r0 < r1 { (r0, r1) } else { (ir0, ir0) }
}

/// Monotone sequential `f64` scratch size for `16 x 8` AVX-512 BLIS with `L1D_PHASE_PAD_F64`.
#[cfg(target_arch = "x86_64")]
#[inline]
#[must_use]
pub(super) fn seq_scratch_elems_512(
    mc_cap: usize,
    nc_cap: usize,
    m: usize,
    n: usize,
    k: usize,
) -> usize {
    if m == 0 || n == 0 || k == 0 {
        return 0;
    }
    let max_kc = k.min(KC);
    let primary = {
        let pa = packed_panel_elems::<16>(m.min(mc_cap), max_kc).next_multiple_of(8);
        let pb = packed_panel_elems::<8>(n.min(nc_cap), max_kc).next_multiple_of(8);
        (pa + L1D_PHASE_PAD_F64 + pb).next_multiple_of(8)
    };
    let transposed_min = {
        let pa = packed_panel_elems::<16>(n.min(mc_cap), max_kc).next_multiple_of(8);
        let pb = packed_panel_elems::<8>(m.min(8), max_kc).next_multiple_of(8);
        (pa + L1D_PHASE_PAD_F64 + pb).next_multiple_of(8)
    };
    primary.max(transposed_min)
}

/// Exact monotone `f64` scratch upper bound for `16 x 8` AVX-512 BLIS.
#[cfg(target_arch = "x86_64")]
#[inline]
#[must_use]
pub(super) fn avx512_scratch_elems_for(
    m: usize,
    n: usize,
    k: usize,
    par: Par,
    symmetric: bool,
    (mc_cap, nc_cap): (usize, usize),
) -> usize {
    if (symmetric && is_small_symmetric(n, k)) || (!symmetric && is_small_gemm(m, n, k)) {
        return 0;
    }
    #[cfg(feature = "rayon")]
    {
        let workers = if symmetric {
            resolve_lower_slabs(n, k, par, n)
        } else {
            resolve_blis_par_slabs(m, n, k, false, par, m.max(n))
        };
        par_shared_avx512_elems(m, n, k, mc_cap, nc_cap, workers)
    }
    #[cfg(not(feature = "rayon"))]
    {
        let _ = par;
        seq_scratch_elems_512(mc_cap, nc_cap, m, n, k)
    }
}

/// Verify all unpacked submatrices of `a`, `b`, and active `c` (when `beta != 0`) are ordinary
/// before the very first write in fused checked AVX-512 BLIS.
#[cfg(target_arch = "x86_64")]
#[inline]
pub(super) fn check_unpacked_ordinary_512<const MODE: u8>(
    a: MatRef<'_, f64>,
    b: MatRef<'_, f64>,
    c: MatRef<'_, f64>,
    beta: f64,
    (max_mc, max_nc, max_kc): (usize, usize, usize),
) -> bool {
    let (m, n, k) = (c.nrows(), c.ncols(), a.ncols());
    let sub_ok = |mat: MatRef<'_, f64>, r0, c0, mr, nc| matches!(mat.submatrix(r0, c0, mr, nc), Ok(s) if is_ordinary_mat_fast(s));
    (max_nc >= n || sub_ok(b, 0, max_nc, max_kc, n - max_nc))
        && (max_kc >= k || sub_ok(b, max_kc, 0, k - max_kc, n))
        && (max_mc >= m || sub_ok(a, max_mc, 0, m - max_mc, max_kc))
        && (max_kc >= k || sub_ok(a, 0, max_kc, m, k - max_kc))
        && (beta == 0.0 || is_ordinary_c_mode::<MODE>(c))
}

/// Resolve `(split_cols, workers)` for `16 x 8` AVX-512 parallel BLIS dispatch.
#[cfg(all(feature = "rayon", target_arch = "x86_64"))]
#[inline]
pub(super) fn resolve_avx512_workers(
    c: &MatMut<'_, f64>,
    orig_m: usize,
    orig_n: usize,
    k: usize,
    symmetric: bool,
    par: Par,
) -> (bool, usize) {
    let split_cols = c.is_col_major();
    let split_dim = if split_cols {
        c.ncols()
    } else if c.is_row_major() {
        c.nrows()
    } else {
        0
    };
    let workers = if symmetric {
        resolve_lower_slabs(orig_n, k, par, split_dim)
    } else {
        resolve_blis_par_slabs(orig_m, orig_n, k, false, par, split_dim)
    };
    (split_cols, workers)
}

/// Runtime `(task_nc, b_worker_cols, a_shared_rows, shared_a_elems, worker_b_stride, total)` for
/// shared-`pack_a` + column-slab (`TRI_NONE`: 1 slab/worker for L2 `shared_a` pinning;
/// `TRI_LOWER`/`TRI_UPPER`: `4 * workers` dynamic tasks) `16 x 8` parallel BLIS.
#[cfg(all(feature = "rayon", target_arch = "x86_64"))]
#[inline]
pub(super) fn par_shared_col_layout_512(
    m: usize,
    n: usize,
    k: usize,
    mc_cap: usize,
    nc_cap: usize,
    workers: usize,
    tri: bool,
) -> (usize, usize, usize, usize, usize, usize) {
    let max_kc = k.min(KC);
    let raw_tasks = if tri { 4 * workers } else { workers };
    let target_tasks = raw_tasks.min(MAX_COL_TASKS_512).min(n.div_ceil(8)).max(1);
    let task_nc = round_up_tile::<8>(n.div_ceil(target_tasks));
    let b_worker_cols = task_nc.min(nc_cap);
    let a_shared_cap = if cfg!(miri) {
        MC_MIN
    } else {
        2 * workers * mc_cap
    };
    let a_shared_rows = round_up_tile::<16>(m).min(a_shared_cap);
    let shared_a_elems = (a_shared_rows * max_kc).next_multiple_of(8);
    let worker_b_stride =
        packed_panel_elems::<8>(b_worker_cols, max_kc).next_multiple_of(8) + WORKER_B_SKEW_F64;
    let total =
        (shared_a_elems + L1D_PHASE_PAD_F64 + workers * worker_b_stride).next_multiple_of(8);
    (
        task_nc,
        b_worker_cols,
        a_shared_rows,
        shared_a_elems,
        worker_b_stride,
        total,
    )
}

/// Runtime `(task_mc, a_worker_rows, b_shared_cols, shared_b_elems, worker_a_stride, total)` for
/// shared-`pack_b` + row-slab `16 x 8` parallel BLIS (un-transposed row-major outputs).
#[cfg(all(feature = "rayon", target_arch = "x86_64"))]
#[inline]
pub(super) fn par_shared_row_layout_512(
    m: usize,
    n: usize,
    k: usize,
    mc_cap: usize,
    nc_cap: usize,
    workers: usize,
    tri: bool,
) -> (usize, usize, usize, usize, usize, usize) {
    let max_kc = k.min(KC);
    let raw_tasks = if tri { 4 * workers } else { workers };
    let target_tasks = raw_tasks.min(MAX_COL_TASKS_512).min(m.div_ceil(16)).max(1);
    let task_mc = round_up_tile::<16>(m.div_ceil(target_tasks));
    let a_worker_rows = task_mc.min(mc_cap);
    let b_shared_cap = if cfg!(miri) {
        MC_MIN
    } else {
        2 * workers * mc_cap
    };
    let b_shared_cols = round_up_tile::<8>(n).min(b_shared_cap).max(8);
    let shared_b_elems = (b_shared_cols * max_kc).next_multiple_of(8);
    let worker_a_stride =
        packed_panel_elems::<16>(a_worker_rows, max_kc).next_multiple_of(8) + WORKER_B_SKEW_F64;
    let total =
        (shared_b_elems + L1D_PHASE_PAD_F64 + workers * worker_a_stride).next_multiple_of(8);
    let _ = nc_cap;
    (
        task_mc,
        a_worker_rows,
        b_shared_cols,
        shared_b_elems,
        worker_a_stride,
        total,
    )
}

/// Monotone `f64` scratch upper bound covering sequential and shared-panel
/// parallel `16 x 8` AVX-512 BLIS across all `(m, n, k, workers)`.
#[cfg(all(feature = "rayon", target_arch = "x86_64"))]
#[inline]
#[must_use]
pub(super) fn par_shared_avx512_elems(
    m: usize,
    n: usize,
    k: usize,
    mc_cap: usize,
    nc_cap: usize,
    workers: usize,
) -> usize {
    let seq = seq_scratch_elems_512(mc_cap, nc_cap, m, n, k);
    if workers <= 1 || m == 0 || n == 0 || k == 0 {
        return seq;
    }
    let max_kc = k.min(KC);
    let shared_cap = if cfg!(miri) {
        MC_MIN
    } else {
        2 * workers * mc_cap
    };
    let col_budget = |rows: usize, cols: usize| {
        let a_rows = round_up_tile::<16>(rows).min(shared_cap);
        let shared_a = (a_rows * max_kc).next_multiple_of(8);
        let b_cols = round_up_tile::<8>(cols)
            .saturating_add(8 * workers)
            .min(workers.saturating_mul(nc_cap));
        (shared_a + L1D_PHASE_PAD_F64 + b_cols * max_kc + workers * WORKER_B_SKEW_F64)
            .next_multiple_of(8)
    };
    let row_budget = {
        let b_cols = round_up_tile::<8>(n).min(shared_cap).max(8);
        let shared_b = (b_cols * max_kc).next_multiple_of(8);
        let a_rows = round_up_tile::<16>(m)
            .saturating_add(16 * workers)
            .min(workers.saturating_mul(mc_cap));
        (shared_b + L1D_PHASE_PAD_F64 + a_rows * max_kc + workers * WORKER_B_SKEW_F64)
            .next_multiple_of(8)
    };
    seq.max(col_budget(m, n))
        .max(col_budget(n, m))
        .max(row_budget)
}

#[cfg(all(feature = "rayon", target_arch = "x86_64"))]
type SharedTaskSlot<'a> = Mutex<Option<(usize, MatMut<'a, f64>)>>;
#[cfg(all(feature = "rayon", target_arch = "x86_64"))]
type SlabSlot<'a> = Mutex<Option<(usize, usize, &'a mut [f64])>>;

/// Pure-safe 2-phase shared-panel parallel `16 x 8` BLIS executor (`SPLIT_COLS = true`: shared
/// `pack_a` + column slabs; `SPLIT_COLS = false`: shared `pack_b` + row slabs).
///
/// Reuses any active [`Par::with_batch`] scope without collapsing to sequential execution and
/// preserves exact `0`-ULP `1T == NT` parity across `p0 = 0, KC, 2*KC, ...`.
#[cfg(all(feature = "rayon", target_arch = "x86_64"))]
#[allow(
    clippy::too_many_arguments,
    reason = "Pure-safe shared-panel BLIS orchestrator keeps dimensions and phase callbacks explicit."
)]
pub(super) fn run_shared_par_16x8<const MODE: u8, const SPLIT_COLS: bool>(
    out: MatMut<'_, f64>,
    k: usize,
    (mc_cap, nc_cap): (usize, usize),
    par: Par,
    workers: usize,
    scratch: &mut [f64],
    pack_shared: impl Fn(usize, usize, usize, usize, &mut [f64]) + Send + Sync,
    compute_task: impl Fn(
        (usize, usize, bool),
        (usize, usize),
        (usize, &mut MatMut<'_, f64>),
        &[f64],
        &mut [f64],
    ) + Send
    + Sync,
) -> Result<()> {
    use std::sync::atomic::{AtomicUsize, Ordering};

    let (m, n) = (out.nrows(), out.ncols());
    let tri = MODE != TRI_NONE;
    let (task_step, _, shared_span, shared_elems, worker_stride, _) = if SPLIT_COLS {
        par_shared_col_layout_512(m, n, k, mc_cap, nc_cap, workers, tri)
    } else {
        par_shared_row_layout_512(m, n, k, mc_cap, nc_cap, workers, tri)
    };
    let (shared_panel, rest) = scratch.split_at_mut(shared_elems);
    let workers_all = &mut rest[L1D_PHASE_PAD_F64..L1D_PHASE_PAD_F64 + workers * worker_stride];

    let outer_dim = if SPLIT_COLS { n } else { m };
    let shared_dim = if SPLIT_COLS { m } else { n };
    let actual_tasks = outer_dim.div_ceil(task_step).min(MAX_COL_TASKS_512);
    let mut tasks: [SharedTaskSlot<'_>; MAX_COL_TASKS_512] =
        [const { Mutex::new(None) }; MAX_COL_TASKS_512];
    let (mut mat_rem, mut offset) = (out, 0_usize);
    for (idx, slot) in tasks.iter_mut().enumerate().take(actual_tasks) {
        let len = if idx + 1 == actual_tasks {
            outer_dim - offset
        } else {
            task_step.min(outer_dim - offset)
        };
        let (part, next) = if SPLIT_COLS {
            mat_rem.split_at_col_mut(len)?
        } else {
            mat_rem.split_at_row_mut(len)?
        };
        mat_rem = next;
        *slot.get_mut().unwrap_or_else(|e| e.into_inner()) = Some((offset, part));
        offset += len;
    }

    par.with_batch(|batch| {
        batch.run(|_| {
            let strip_unit = if SPLIT_COLS { 16 } else { 8 };
            for p0 in (0..k).step_by(KC) {
                let (kc, first_k) = ((k - p0).min(KC), p0 == 0);
                let s_step = strip_unit * kc;
                for blk in (0..shared_dim).step_by(shared_span) {
                    let span = (shared_dim - blk).min(shared_span);
                    let num_strips = span.div_ceil(strip_unit);
                    let active_shared = &mut shared_panel[..num_strips * s_step];
                    distribute_strips(active_shared, s_step, par, workers, |dst, strip| {
                        let s0 = blk + strip * strip_unit;
                        let s_len = (blk + span - s0).min(strip_unit);
                        pack_shared(p0, kc, s0, s_len, dst);
                    });

                    let next = AtomicUsize::new(0);
                    let shared_ro: &[f64] = active_shared;
                    let w_pool = Mutex::new(workers_all.chunks_exact_mut(worker_stride));
                    execute_chunks(par, workers, 1, |_, _| {
                        let Some(local_buf) =
                            w_pool.lock().unwrap_or_else(|e| e.into_inner()).next()
                        else {
                            return;
                        };
                        loop {
                            let idx = next.fetch_add(1, Ordering::Relaxed);
                            if idx >= actual_tasks {
                                break;
                            }
                            let reverse = if SPLIT_COLS {
                                MODE == TRI_UPPER
                            } else {
                                MODE == TRI_LOWER
                            };
                            let t_idx = if reverse { actual_tasks - 1 - idx } else { idx };
                            let mut guard = tasks[t_idx].lock().unwrap_or_else(|e| e.into_inner());
                            if let Some((t_off, ref mut c_task)) = *guard {
                                compute_task(
                                    (p0, kc, first_k),
                                    (blk, span),
                                    (t_off, c_task),
                                    shared_ro,
                                    local_buf,
                                );
                            }
                        }
                    });
                }
            }
        });
    });
    Ok(())
}

/// Fused checked `TRI_NONE` (`SPLIT_COLS = true`) shared-`pack_a` parallel `16 x 8` BLIS driver:
/// inside ONE persistent [`Par::with_batch`] scope, Phase 0 packs `p0 = 0` `shared_a` + `local_b`
/// with fused ordinary-range validation and checks all remaining unpacked submatrices before ANY
/// write to `out`. Returns `Ok(false)` (leaving `out` bitwise untouched) if any active entry is
/// non-ordinary.
#[cfg(all(feature = "rayon", target_arch = "x86_64"))]
#[allow(
    clippy::too_many_arguments,
    reason = "Pure-safe fused checked shared-panel BLIS orchestrator keeps phase callbacks explicit."
)]
pub(super) fn run_shared_par_checked_16x8(
    out: MatMut<'_, f64>,
    k: usize,
    (mc_cap, nc_cap): (usize, usize),
    par: Par,
    workers: usize,
    scratch: &mut [f64],
    phase0_worker: impl Fn(
        usize,
        usize,
        usize,
        &mut [f64],
        Option<(usize, &MatMut<'_, f64>, &mut [f64])>,
    ) -> bool
    + Send
    + Sync,
    pack_shared: impl Fn(usize, usize, usize, usize, &mut [f64]) + Send + Sync,
    compute_task: impl Fn(
        (usize, usize, bool),
        (usize, usize),
        (usize, &mut MatMut<'_, f64>),
        &[f64],
        &mut [f64],
        bool,
    ) + Send
    + Sync,
) -> Result<bool> {
    use std::sync::atomic::{AtomicBool, Ordering};

    let (m, n) = (out.nrows(), out.ncols());
    let (task_step, _, shared_span, shared_elems, worker_stride, _) =
        par_shared_col_layout_512(m, n, k, mc_cap, nc_cap, workers, false);
    let (shared_panel, rest) = scratch.split_at_mut(shared_elems);
    let workers_all = &mut rest[L1D_PHASE_PAD_F64..L1D_PHASE_PAD_F64 + workers * worker_stride];

    let actual_tasks = n.div_ceil(task_step).min(workers);
    let mut tasks: [SharedTaskSlot<'_>; MAX_PAR_SLABS] =
        [const { Mutex::new(None) }; MAX_PAR_SLABS];
    let (mut mat_rem, mut offset) = (out, 0_usize);
    for (idx, slot) in tasks.iter_mut().enumerate().take(actual_tasks) {
        let len = if idx + 1 == actual_tasks {
            n - offset
        } else {
            task_step.min(n - offset)
        };
        let (part, next) = mat_rem.split_at_col_mut(len)?;
        mat_rem = next;
        *slot.get_mut().unwrap_or_else(|e| e.into_inner()) = Some((offset, part));
        offset += len;
    }

    let ok = par.with_batch(|batch| {
        batch.run(|_| {
            let all_ok = AtomicBool::new(true);
            {
                let (kc0, span0) = (k.min(KC), m.min(shared_span));
                let (num_strips0, s_step0) = (span0.div_ceil(16), 16 * kc0);
                let mut s_parts: [SlabSlot<'_>; MAX_PAR_SLABS] =
                    [const { Mutex::new(None) }; MAX_PAR_SLABS];
                let mut l_parts: [Mutex<Option<&mut [f64]>>; MAX_PAR_SLABS] =
                    [const { Mutex::new(None) }; MAX_PAR_SLABS];
                let (mut s_rem, mut l_rem) = (
                    &mut shared_panel[..num_strips0 * s_step0],
                    &mut workers_all[..],
                );
                let (base_s, extra_s, mut s_off) =
                    (num_strips0 / workers, num_strips0 % workers, 0);
                for w in 0..workers {
                    let sc = base_s + usize::from(w < extra_s);
                    let (sp, sn) = s_rem.split_at_mut(sc * s_step0);
                    s_rem = sn;
                    *s_parts[w].get_mut().unwrap_or_else(|e| e.into_inner()) =
                        Some((s_off, sc, sp));
                    s_off += sc;
                    let (lp, ln) = l_rem.split_at_mut(worker_stride);
                    l_rem = ln;
                    *l_parts[w].get_mut().unwrap_or_else(|e| e.into_inner()) = Some(lp);
                }
                execute_chunks(par, workers, 1, |w_start, w_end| {
                    for w in w_start..w_end {
                        let (Some((s0, sc, sb)), Some(lb)) = (
                            s_parts[w].lock().unwrap_or_else(|e| e.into_inner()).take(),
                            l_parts[w].lock().unwrap_or_else(|e| e.into_inner()).take(),
                        ) else {
                            continue;
                        };
                        let w_ok = if w < actual_tasks {
                            let guard = tasks[w].lock().unwrap_or_else(|e| e.into_inner());
                            guard.as_ref().is_none_or(|(t_off, c_task)| {
                                phase0_worker(w, s0, sc, sb, Some((*t_off, c_task, lb)))
                            })
                        } else {
                            phase0_worker(w, s0, sc, sb, None)
                        };
                        if !w_ok {
                            all_ok.store(false, Ordering::Relaxed);
                        }
                    }
                });
            }
            if !all_ok.load(Ordering::Acquire) {
                return false;
            }
            for p0 in (0..k).step_by(KC) {
                let (kc, first_k, s_step) = ((k - p0).min(KC), p0 == 0, 16 * (k - p0).min(KC));
                for blk in (0..m).step_by(shared_span) {
                    let span = (m - blk).min(shared_span);
                    let active_shared = &mut shared_panel[..span.div_ceil(16) * s_step];
                    let prepacked = p0 == 0 && blk == 0;
                    if !prepacked {
                        distribute_strips(active_shared, s_step, par, workers, |dst, strip| {
                            let s0 = blk + strip * 16;
                            pack_shared(p0, kc, s0, (blk + span - s0).min(16), dst);
                        });
                    }
                    let shared_ro: &[f64] = active_shared;
                    let mut l_parts: [Mutex<Option<&mut [f64]>>; MAX_PAR_SLABS] =
                        [const { Mutex::new(None) }; MAX_PAR_SLABS];
                    let mut l_rem = &mut workers_all[..];
                    for slot in l_parts.iter_mut().take(workers) {
                        let (lp, ln) = l_rem.split_at_mut(worker_stride);
                        l_rem = ln;
                        *slot.get_mut().unwrap_or_else(|e| e.into_inner()) = Some(lp);
                    }
                    execute_chunks(par, actual_tasks, 1, |w_start, w_end| {
                        for w in w_start..w_end {
                            let Some(lb) =
                                l_parts[w].lock().unwrap_or_else(|e| e.into_inner()).take()
                            else {
                                continue;
                            };
                            let mut guard = tasks[w].lock().unwrap_or_else(|e| e.into_inner());
                            if let Some((t_off, ref mut c_task)) = *guard {
                                compute_task(
                                    (p0, kc, first_k),
                                    (blk, span),
                                    (t_off, c_task),
                                    shared_ro,
                                    lb,
                                    prepacked,
                                );
                            }
                        }
                    });
                }
            }
            true
        })
    });
    Ok(ok)
}

/// Shared parallel/sequential driver running a packed BLIS lower-triangle kernel across slabs
/// and optionally mirroring the lower triangle to exact bitwise symmetry.
pub(super) fn run_symmetric_lower_packed(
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

#[cfg(test)]
mod tests {
    #[cfg(feature = "rayon")]
    use super::MR;
    use super::NR;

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
}
