//! Pure-safe Level-3 BLAS matrix-matrix multiplication, symmetric rank-$k$ updates, Gram
//! matrices, bitwise symmetrization, and exact compensated trace kernels.
//!
//! All scalar reference kernels use `f64::mul_add` with fixed cache-blocking constants so
//! sequential and parallel (`Par::Auto` / `Par::Threads`) executions are bit-for-bit (`0`-ULP)
//! identical, perform strictly `0` heap allocations after [`Workspace`] warm-up, handle
//! arbitrary strided [`MatRef`]/[`MatMut`] layouts without copying full inputs, and produce
//! bitwise-symmetric outputs for full symmetric updates.

#[cfg(feature = "rayon")]
use std::sync::Mutex;

use linearspan_core::{
    Error, ExactAccumulator, Execution, Mat, MatMut, MatRef, Par, Result, Workspace,
    WorkspaceFrame, validate_finite_slice_named, validate_square_mat,
};
#[cfg(feature = "rayon")]
use linearspan_core::{auto_gemm_par, execute_chunks, in_outer_rayon_worker};

use crate::simd::{PRODUCT_DEPTH, gemm_dispatch, gram_xtwx_dispatch, syrk_dispatch};

/// Row/column/depth cache-blocking dimensions for the pure-safe `4 x 4` `f64::mul_add`
/// scalar reference kernels (compact under Miri to keep test runs fast).
#[cfg(not(miri))]
const MC: usize = 64;
#[cfg(miri)]
const MC: usize = 16;

#[cfg(not(miri))]
const NC: usize = 64;
#[cfg(miri)]
const NC: usize = 16;

#[cfg(not(miri))]
const KC: usize = 64;
#[cfg(miri)]
const KC: usize = 16;

/// Maximum number of disjoint parallel output slabs allocated on the stack when `rayon`
/// parallelism is active.
#[cfg(feature = "rayon")]
const MAX_PAR_SLABS: usize = if cfg!(miri) { 4 } else { 32 };

/// Minimum slab width (rows or columns) per parallel worker slab.
#[cfg(feature = "rayon")]
const MIN_PAR_SLAB_WIDTH: usize = 4;

/// Conservative condition-number ceiling for fast Neumaier `trace` pass before exact resum.
const TRACE_MAX_FAST_COND: f64 = 1e6;

/// Owned disjoint output slab + per-slab scratch slice handed to a single Rayon worker.
#[cfg(feature = "rayon")]
struct ParSlab<'a> {
    mat: MatMut<'a, f64>,
    row_off: usize,
    col_off: usize,
    scratch: &'a mut [f64],
}

/// Partition `out` along columns (if column-major) or rows (if row-major) into `num_slabs`
/// disjoint [`ParSlab`]s backed by a single [`WorkspaceFrame`] checkout and run `kernel`
/// deterministically across workers via [`execute_chunks`].
#[cfg(feature = "rayon")]
fn run_par_slabs(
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
    let mut slabs: [Mutex<Option<ParSlab<'_>>>; MAX_PAR_SLABS] =
        [const { Mutex::new(None) }; MAX_PAR_SLABS];

    let base = split_dim / num_slabs;
    let rem = split_dim % num_slabs;
    let mut mat_rem = out;
    let mut s_rem = all_scratch;
    let mut offset = 0_usize;
    for (idx, slot) in slabs.iter_mut().enumerate().take(num_slabs) {
        let len = base + usize::from(idx < rem);
        let (mat_part, mat_next) = if split_cols {
            mat_rem.split_at_col_mut(len)?
        } else {
            mat_rem.split_at_row_mut(len)?
        };
        mat_rem = mat_next;
        let (s_part, s_next) = s_rem.split_at_mut(per_slab);
        s_rem = s_next;
        let (row_off, col_off) = if split_cols { (0, offset) } else { (offset, 0) };
        *slot.get_mut().unwrap_or_else(|e| e.into_inner()) = Some(ParSlab {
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

#[inline]
const fn round_up_4(n: usize) -> usize {
    n.div_ceil(4) * 4
}

/// Elements of `f64` scratch required by a single sequential slab of `gemm` / `syrk` / `gram_xtwx`.
#[inline]
const fn single_slab_scratch_elems(m: usize, n: usize, k: usize) -> usize {
    if m == 0 || n == 0 || k == 0 {
        return 0;
    }
    let mc = if m < MC { m } else { MC };
    let nc = if n < NC { n } else { NC };
    let kc = if k < KC { k } else { KC };
    (round_up_4(mc) * kc + round_up_4(nc) * kc).next_multiple_of(8)
}

/// Resolve the number of disjoint parallel slabs for a BLAS-3 kernel of shape `(m, n, k)`.
#[inline]
fn resolve_par_slabs(m: usize, n: usize, k: usize, par: Par, split_dim: usize) -> usize {
    #[cfg(not(feature = "rayon"))]
    {
        let _ = (m, n, k, par, split_dim);
        1
    }
    #[cfg(feature = "rayon")]
    {
        if split_dim < 2 * MIN_PAR_SLAB_WIDTH
            || matches!(par, Par::Seq | Par::Threads(0 | 1))
            || in_outer_rayon_worker()
        {
            return 1;
        }
        if par == Par::Auto && auto_gemm_par(m, k, n) == Par::Seq {
            return 1;
        }
        let desired = par.partition_budget().min(MAX_PAR_SLABS);
        let max_useful = split_dim / MIN_PAR_SLAB_WIDTH;
        desired.min(max_useful).max(1)
    }
}

/// Sufficient 64-byte aligned scratch capacity for [`super::gemm_into_with_frame`]
/// with output shape `m × n` and reduction depth `k`. Covers scalar and SIMD kernels,
/// both output layouts and the parallel slabs selected by `par`.
///
/// Blocked LU in `linearspan-dense` reserves this many bytes alongside its panel copy.
///
/// # Errors
///
/// Returns [`Error::AllocationFailed`] if the byte budget overflows.
pub fn gemm_workspace_bytes<'exec>(
    m: usize,
    n: usize,
    k: usize,
    par: impl Into<Execution<'exec>>,
) -> Result<usize> {
    if m == 0 || n == 0 || k == 0 {
        return Ok(0);
    }
    par.into().run(|par| {
        let scalar = single_slab_scratch_elems(m, n, k) * resolve_par_slabs(m, n, k, par, m.max(n));
        let simd = crate::simd::simd_scratch_elems(m, n, k, par, false);
        Workspace::bytes_for::<f64>(scalar.max(simd))
    })
}

/// Sufficient aligned scratch for [`super::syrk_lower_into_with_frame`] for all
/// orders up to `n` and depths up to `k` with the same parallelism and worker
/// context. StatOxide's blocked Cholesky reserves this once alongside its original
/// diagonal and pivot monitoring buffers.
///
/// # Errors
/// Returns [`Error::AllocationFailed`] if the byte budget overflows.
pub fn syrk_lower_workspace_bytes<'exec>(
    n: usize,
    k: usize,
    par: impl Into<Execution<'exec>>,
) -> Result<usize> {
    if n == 0 || k == 0 {
        return Ok(0);
    }
    par.into().run(|par| {
        let scalar = single_slab_scratch_elems(n, n, k) * resolve_par_slabs(n, n, k, par, n);
        let simd = crate::simd::simd_scratch_elems(n, n, k, par, true);
        Workspace::bytes_for::<f64>(scalar.max(simd))
    })
}

/// Scale every element of `c` in place by `beta`, or overwrite with `0.0` when `beta == 0.0`
/// without reading pre-existing entries (safe against `NaN`/`±Inf` in uninitialized buffers).
fn scale_or_zero_mat(mut c: MatMut<'_, f64>, beta: f64) {
    if c.is_empty() || beta == 1.0 {
        return;
    }
    if beta == 0.0 {
        c.fill(0.0);
        return;
    }
    if let Some(flat) = c.try_as_col_major_slice_mut() {
        crate::simd::scal_dispatch(beta, flat);
        return;
    }
    if let Some(flat) = c.try_as_row_major_slice_mut() {
        crate::simd::scal_dispatch(beta, flat);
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

/// Mirror the strict lower triangle (`i > j`) of a square matrix onto its strict upper
/// triangle (`j < i`) so `m[(i, j)].to_bits() == m[(j, i)].to_bits()` for all `i, j`.
#[inline]
fn mirror_lower_to_upper(m: &mut MatMut<'_, f64>) {
    let n = m.nrows();
    for j in 0..n {
        for i in (j + 1)..n {
            let v = m[(i, j)];
            m[(j, i)] = v;
        }
    }
}

/// Pack `a[r0..r0 + mr, k0..k0 + kc]` into contiguous 4-row-interleaved strips:
/// for strip `s = 0..mr.div_ceil(4)` and `p = 0..kc`,
/// `dst[(s * kc + p) * 4 + d] = a[(r0 + s*4 + d, k0 + p)]` (zero-padded for tail rows).
fn pack_rows_4(a: MatRef<'_, f64>, r0: usize, mr: usize, k0: usize, kc: usize, dst: &mut [f64]) {
    let mut r = 0_usize;
    let mut strip_off = 0_usize;
    while r + 4 <= mr {
        let g0 = r0 + r;
        let g1 = g0 + 1;
        let g2 = g0 + 2;
        let g3 = g0 + 3;
        let strip = &mut dst[strip_off..strip_off + 4 * kc];
        for (p, chunk) in strip.as_chunks_mut::<4>().0.iter_mut().enumerate() {
            let kp = k0 + p;
            chunk[0] = a[(g0, kp)];
            chunk[1] = a[(g1, kp)];
            chunk[2] = a[(g2, kp)];
            chunk[3] = a[(g3, kp)];
        }
        r += 4;
        strip_off += 4 * kc;
    }
    if r < mr {
        let rem = mr - r;
        let strip = &mut dst[strip_off..strip_off + 4 * kc];
        for (p, chunk) in strip.as_chunks_mut::<4>().0.iter_mut().enumerate() {
            let kp = k0 + p;
            chunk[0] = a[(r0 + r, kp)];
            chunk[1] = if rem > 1 { a[(r0 + r + 1, kp)] } else { 0.0 };
            chunk[2] = if rem > 2 { a[(r0 + r + 2, kp)] } else { 0.0 };
            chunk[3] = 0.0;
        }
    }
}

/// Pack weighted columns `w[k0 + p] * x[k0 + p, c0..c0 + nr]` fused on the fly into contiguous
/// 4-column-interleaved strips (zero `n x p` `wx` matrix allocation).
fn pack_weighted_cols_4(
    x: MatRef<'_, f64>,
    weights: &[f64],
    k0: usize,
    kc: usize,
    c0: usize,
    nr: usize,
    dst: &mut [f64],
) {
    let mut c = 0_usize;
    let mut strip_off = 0_usize;
    while c + 4 <= nr {
        let g0 = c0 + c;
        let g1 = g0 + 1;
        let g2 = g0 + 2;
        let g3 = g0 + 3;
        let strip = &mut dst[strip_off..strip_off + 4 * kc];
        for (p, chunk) in strip.as_chunks_mut::<4>().0.iter_mut().enumerate() {
            let kp = k0 + p;
            let w = weights[kp];
            chunk[0] = w * x[(kp, g0)];
            chunk[1] = w * x[(kp, g1)];
            chunk[2] = w * x[(kp, g2)];
            chunk[3] = w * x[(kp, g3)];
        }
        c += 4;
        strip_off += 4 * kc;
    }
    if c < nr {
        let rem = nr - c;
        let strip = &mut dst[strip_off..strip_off + 4 * kc];
        for (p, chunk) in strip.as_chunks_mut::<4>().0.iter_mut().enumerate() {
            let kp = k0 + p;
            let w = weights[kp];
            chunk[0] = w * x[(kp, c0 + c)];
            chunk[1] = if rem > 1 {
                w * x[(kp, c0 + c + 1)]
            } else {
                0.0
            };
            chunk[2] = if rem > 2 {
                w * x[(kp, c0 + c + 2)]
            } else {
                0.0
            };
            chunk[3] = 0.0;
        }
    }
}

/// Core 4x4 `f64::mul_add` register-blocked microkernel over packed `pa` (`4 * kc`) and
/// `pb` (`4 * kc`) strips, returning `acc[di][dj]` for `0 <= di < 4`, `0 <= dj < 4`.
#[inline(always)]
fn microkernel_4x4(pa: &[f64], pb: &[f64]) -> [[f64; 4]; 4] {
    let mut c00 = 0.0_f64;
    let mut c01 = 0.0_f64;
    let mut c02 = 0.0_f64;
    let mut c03 = 0.0_f64;
    let mut c10 = 0.0_f64;
    let mut c11 = 0.0_f64;
    let mut c12 = 0.0_f64;
    let mut c13 = 0.0_f64;
    let mut c20 = 0.0_f64;
    let mut c21 = 0.0_f64;
    let mut c22 = 0.0_f64;
    let mut c23 = 0.0_f64;
    let mut c30 = 0.0_f64;
    let mut c31 = 0.0_f64;
    let mut c32 = 0.0_f64;
    let mut c33 = 0.0_f64;

    let (ca, _) = pa.as_chunks::<4>();
    let (cb, _) = pb.as_chunks::<4>();
    for (av, bv) in ca.iter().zip(cb.iter()) {
        let a0 = av[0];
        let a1 = av[1];
        let a2 = av[2];
        let a3 = av[3];
        let b0 = bv[0];
        let b1 = bv[1];
        let b2 = bv[2];
        let b3 = bv[3];

        c00 = a0.mul_add(b0, c00);
        c01 = a0.mul_add(b1, c01);
        c02 = a0.mul_add(b2, c02);
        c03 = a0.mul_add(b3, c03);

        c10 = a1.mul_add(b0, c10);
        c11 = a1.mul_add(b1, c11);
        c12 = a1.mul_add(b2, c12);
        c13 = a1.mul_add(b3, c13);

        c20 = a2.mul_add(b0, c20);
        c21 = a2.mul_add(b1, c21);
        c22 = a2.mul_add(b2, c22);
        c23 = a2.mul_add(b3, c23);

        c30 = a3.mul_add(b0, c30);
        c31 = a3.mul_add(b1, c31);
        c32 = a3.mul_add(b2, c32);
        c33 = a3.mul_add(b3, c33);
    }

    [
        [c00, c01, c02, c03],
        [c10, c11, c12, c13],
        [c20, c21, c22, c23],
        [c30, c31, c32, c33],
    ]
}

#[inline]
fn commit_entry(slot: &mut f64, val: f64, alpha: f64, beta: f64, first_k: bool) {
    if first_k && beta == 0.0 {
        *slot = alpha * val;
    } else if first_k && beta != 1.0 {
        *slot = alpha.mul_add(val, beta * *slot);
    } else {
        *slot = alpha.mul_add(val, *slot);
    }
}

/// Commit a `(mr_tile x nr_tile)` (`<= 4 x 4`) accumulator tile into `c[i_base.., j_base..]`.
#[inline]
#[allow(
    clippy::too_many_arguments,
    reason = "Internal microkernel epilogue avoids extra struct allocation in hot loops."
)]
fn commit_tile_rect(
    c: &mut MatMut<'_, f64>,
    i_base: usize,
    j_base: usize,
    mr_tile: usize,
    nr_tile: usize,
    acc: &[[f64; 4]; 4],
    alpha: f64,
    beta: f64,
    first_k: bool,
) {
    for dj in 0..nr_tile {
        for (di, acc_row) in acc.iter().enumerate().take(mr_tile) {
            commit_entry(
                &mut c[(i_base + di, j_base + dj)],
                acc_row[dj],
                alpha,
                beta,
                first_k,
            );
        }
    }
}

/// Commit only the lower-triangle (`global_i >= global_j`) entries of a `(mr_tile x nr_tile)`
/// accumulator tile into `c[i_base.., j_base..]`.
#[inline]
#[allow(
    clippy::too_many_arguments,
    reason = "Internal lower-triangle microkernel epilogue avoids extra struct allocation in hot loops."
)]
fn commit_tile_lower(
    c: &mut MatMut<'_, f64>,
    i_base: usize,
    j_base: usize,
    row_offset: usize,
    col_offset: usize,
    mr_tile: usize,
    nr_tile: usize,
    acc: &[[f64; 4]; 4],
    alpha: f64,
    beta: f64,
    first_k: bool,
) {
    let gi0 = row_offset + i_base;
    let gj0 = col_offset + j_base;
    if gi0 >= gj0 + nr_tile - 1 {
        commit_tile_rect(
            c, i_base, j_base, mr_tile, nr_tile, acc, alpha, beta, first_k,
        );
        return;
    }
    for dj in 0..nr_tile {
        let gj = gj0 + dj;
        for (di, acc_row) in acc.iter().enumerate().take(mr_tile) {
            if gi0 + di >= gj {
                commit_entry(
                    &mut c[(i_base + di, j_base + dj)],
                    acc_row[dj],
                    alpha,
                    beta,
                    first_k,
                );
            }
        }
    }
}

/// Sequential blocked `4 x 4` `f64::mul_add` GEMM over a single output slab `c_slab`.
#[allow(
    clippy::too_many_arguments,
    reason = "Internal slab kernel keeps hot parameters in registers with zero allocation."
)]
fn gemm_slab_seq(
    beta: f64,
    mut c_slab: MatMut<'_, f64>,
    alpha: f64,
    a: MatRef<'_, f64>,
    b: MatRef<'_, f64>,
    row_off: usize,
    col_off: usize,
    scratch: &mut [f64],
) {
    let m = c_slab.nrows();
    let n = c_slab.ncols();
    let k = a.ncols();
    if m == 0 || n == 0 {
        return;
    }
    if k == 0 || alpha == 0.0 {
        scale_or_zero_mat(c_slab, beta);
        return;
    }

    // Keep the same FMA chain as SIMD. Share the slab between the
    // packed operands, in whole four-lane strips of this depth.
    let depth = k.min(PRODUCT_DEPTH);
    let width = (scratch.len() / depth) & !3;
    if width < 8 {
        // A pair of strips would exceed this small matrix's budget.
        for j in 0..n {
            for i in 0..m {
                let slot = &mut c_slab[(i, j)];
                for p0 in (0..k).step_by(PRODUCT_DEPTH) {
                    let mut sum = 0.0;
                    for p in p0..p0 + (k - p0).min(PRODUCT_DEPTH) {
                        sum = a[(row_off + i, p)].mul_add(b[(p, col_off + j)], sum);
                    }
                    commit_entry(slot, sum, alpha, beta, p0 == 0);
                }
            }
        }
        return;
    }
    // Reserve half the strips for each factor, then lend unused
    // space to the other. Both limits are positive since width >= 8.
    let half = (width / 2) & !3;
    let max_mc = m.min(MC).min(width - round_up_4(n.min(half)));
    let max_nc = n.min(NC).min(width - round_up_4(max_mc));
    let pa_cap = round_up_4(max_mc) * depth;
    let pb_cap = round_up_4(max_nc) * depth;
    let (pack_a, rest) = scratch.split_at_mut(pa_cap);
    let pack_b = &mut rest[..pb_cap];

    let mut j0 = 0_usize;
    while j0 < n {
        let nc = (n - j0).min(max_nc);
        let mut p0 = 0_usize;
        while p0 < k {
            let kc = (k - p0).min(PRODUCT_DEPTH);
            let first_k = p0 == 0;
            pack_rows_4(b.transpose(), col_off + j0, nc, p0, kc, pack_b);

            let mut i0 = 0_usize;
            while i0 < m {
                let mc = (m - i0).min(max_mc);
                pack_rows_4(a, row_off + i0, mc, p0, kc, pack_a);

                let mut jr = 0_usize;
                let mut b_strip = 0_usize;
                while jr < nc {
                    let nr_tile = (nc - jr).min(4);
                    let pb = &pack_b[b_strip..b_strip + 4 * kc];

                    let mut ir = 0_usize;
                    let mut a_strip = 0_usize;
                    while ir < mc {
                        let mr_tile = (mc - ir).min(4);
                        let pa = &pack_a[a_strip..a_strip + 4 * kc];
                        let acc = microkernel_4x4(pa, pb);
                        commit_tile_rect(
                            &mut c_slab,
                            i0 + ir,
                            j0 + jr,
                            mr_tile,
                            nr_tile,
                            &acc,
                            alpha,
                            beta,
                            first_k,
                        );
                        ir += 4;
                        a_strip += 4 * kc;
                    }
                    jr += 4;
                    b_strip += 4 * kc;
                }
                i0 += mc;
            }
            p0 += kc;
        }
        j0 += nc;
    }
}

/// Shared sequential lower-triangle (`global_i >= global_j`) blocked `4 x 4` `f64::mul_add`
/// kernel serving both `syrk` ($A A^\top$) and fused `gram_xtwx` ($X^\top \operatorname{diag}(w) X$).
#[allow(
    clippy::too_many_arguments,
    reason = "Internal lower-triangle slab kernel keeps hot parameters in registers with zero allocation."
)]
fn symmetric_lower_slab_seq(
    beta: f64,
    mut c_slab: MatMut<'_, f64>,
    alpha: f64,
    k: usize,
    row_off: usize,
    col_off: usize,
    scratch: &mut [f64],
    pack_a_fn: impl Fn(usize, usize, usize, usize, &mut [f64]),
    pack_b_fn: impl Fn(usize, usize, usize, usize, &mut [f64]),
) {
    let m = c_slab.nrows();
    let n = c_slab.ncols();
    if m == 0 || n == 0 || k == 0 {
        return;
    }

    let max_mc = m.min(MC);
    let max_nc = n.min(NC);
    let max_kc = k.min(KC);
    let pa_cap = round_up_4(max_mc) * max_kc;
    let pb_cap = round_up_4(max_nc) * max_kc;
    let (pack_a, rest) = scratch.split_at_mut(pa_cap);
    let pack_b = &mut rest[..pb_cap];

    let mut j0 = 0_usize;
    while j0 < n {
        let nc = (n - j0).min(NC);
        let gj_block_start = col_off + j0;
        if row_off + m <= gj_block_start {
            break;
        }
        let mut p0 = 0_usize;
        while p0 < k {
            let kc = (k - p0).min(KC);
            let first_k = p0 == 0;
            pack_b_fn(gj_block_start, nc, p0, kc, pack_b);

            let mut i0 = 0_usize;
            while i0 < m {
                let mc = (m - i0).min(MC);
                let gi_block_end = row_off + i0 + mc;
                if gi_block_end <= gj_block_start {
                    i0 += mc;
                    continue;
                }
                pack_a_fn(row_off + i0, mc, p0, kc, pack_a);

                let mut jr = 0_usize;
                let mut b_strip = 0_usize;
                while jr < nc {
                    let nr_tile = (nc - jr).min(4);
                    let gj_tile = gj_block_start + jr;
                    if gi_block_end <= gj_tile {
                        break;
                    }
                    let pb = &pack_b[b_strip..b_strip + 4 * kc];

                    let mut ir = 0_usize;
                    let mut a_strip = 0_usize;
                    while ir < mc {
                        let mr_tile = (mc - ir).min(4);
                        if row_off + i0 + ir + mr_tile > gj_tile {
                            let pa = &pack_a[a_strip..a_strip + 4 * kc];
                            let acc = microkernel_4x4(pa, pb);
                            commit_tile_lower(
                                &mut c_slab,
                                i0 + ir,
                                j0 + jr,
                                row_off,
                                col_off,
                                mr_tile,
                                nr_tile,
                                &acc,
                                alpha,
                                beta,
                                first_k,
                            );
                        }
                        ir += 4;
                        a_strip += 4 * kc;
                    }
                    jr += 4;
                    b_strip += 4 * kc;
                }
                i0 += mc;
            }
            p0 += kc;
        }
        j0 += nc;
    }
}

/// Shared parallel/sequential driver computing the lower triangle of a symmetric `n x n`
/// output via `slab_fn` and optionally mirroring the result to exact bitwise symmetry.
fn run_symmetric_lower(
    mirror_upper: bool,
    mut out: MatMut<'_, f64>,
    k: usize,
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
        let num_slabs = resolve_par_slabs(n, n, k, par, split_dim);
        if num_slabs > 1 {
            let per_slab = single_slab_scratch_elems(n, n, k);
            let frame = ws.packing_frame(per_slab * num_slabs)?;
            run_par_slabs(out.reborrow_mut(), par, num_slabs, per_slab, frame, slab_fn)?;
            if mirror_upper {
                mirror_lower_to_upper(&mut out);
            }
            return Ok(());
        }
    }

    #[cfg(not(feature = "rayon"))]
    let _ = par;

    let per_slab = single_slab_scratch_elems(n, n, k);
    let frame = ws.packing_frame(per_slab)?;
    let (scratch, _) = frame.try_alloc::<f64>(per_slab)?;
    slab_fn(out.reborrow_mut(), 0, 0, scratch);
    if mirror_upper {
        mirror_lower_to_upper(&mut out);
    }
    Ok(())
}

/// Pure-safe `f64::mul_add` scalar reference GEMM using a pre-scoped [`WorkspaceFrame`].
///
/// Exposed `pub(crate)` as the differential oracle for Wave 1B AVX2+FMA microkernels and
/// for zero-alloc nested workspace callers (such as compact-WY Householder panel apply).
pub(crate) fn gemm_scalar_into_with_frame(
    beta: f64,
    c: MatMut<'_, f64>,
    alpha: f64,
    a: MatRef<'_, f64>,
    b: MatRef<'_, f64>,
    par: Par,
    frame: WorkspaceFrame<'_>,
) -> Result<()> {
    let m = c.nrows();
    let n = c.ncols();
    let k = a.ncols();
    if m == 0 || n == 0 {
        return Ok(());
    }
    if k == 0 || alpha == 0.0 {
        scale_or_zero_mat(c, beta);
        return Ok(());
    }

    #[cfg(feature = "rayon")]
    {
        let split_cols = c.is_col_major();
        let split_rows = !split_cols && c.is_row_major();
        let split_dim = if split_cols {
            n
        } else if split_rows {
            m
        } else {
            0
        };
        let num_slabs = resolve_par_slabs(m, n, k, par, split_dim);
        if num_slabs > 1 {
            let per_slab = single_slab_scratch_elems(m, n, k);
            return run_par_slabs(
                c,
                par,
                num_slabs,
                per_slab,
                frame,
                |c_part, r_off, c_off, s| {
                    gemm_slab_seq(beta, c_part, alpha, a, b, r_off, c_off, s);
                },
            );
        }
    }

    #[cfg(not(feature = "rayon"))]
    let _ = par;

    let per_slab = single_slab_scratch_elems(m, n, k);
    let (scratch, _) = frame.try_alloc::<f64>(per_slab)?;
    gemm_slab_seq(beta, c, alpha, a, b, 0, 0, scratch);
    Ok(())
}

/// Pure-safe `f64::mul_add` scalar reference GEMM.
pub(crate) fn gemm_scalar_into(
    beta: f64,
    c: MatMut<'_, f64>,
    alpha: f64,
    a: MatRef<'_, f64>,
    b: MatRef<'_, f64>,
    par: Par,
    ws: &mut Workspace,
) -> Result<()> {
    let m = c.nrows();
    let n = c.ncols();
    let k = a.ncols();
    if m == 0 || n == 0 {
        return Ok(());
    }
    if k == 0 || alpha == 0.0 {
        scale_or_zero_mat(c, beta);
        return Ok(());
    }
    let bytes = gemm_workspace_bytes(m, n, k, par)?;
    let frame = ws.try_scope(bytes)?;
    gemm_scalar_into_with_frame(beta, c, alpha, a, b, par, frame)
}

/// Pure-safe `f64::mul_add` scalar reference SYRK ($C \leftarrow \beta C + \alpha A A^\top$,
/// bitwise symmetric).
pub(crate) fn syrk_scalar_into(
    beta: f64,
    c: MatMut<'_, f64>,
    alpha: f64,
    a: MatRef<'_, f64>,
    par: Par,
    ws: &mut dyn crate::blas3::PackingScratch,
) -> Result<()> {
    rank_update_scalar(beta, c, alpha, a, None, true, par, ws)
}

pub(crate) fn syrk_lower_scalar_into(
    beta: f64,
    c: MatMut<'_, f64>,
    alpha: f64,
    a: MatRef<'_, f64>,
    par: Par,
    ws: &mut dyn crate::blas3::PackingScratch,
) -> Result<()> {
    rank_update_scalar(beta, c, alpha, a, None, false, par, ws)
}

pub(crate) fn syr2k_lower_scalar_into(
    beta: f64,
    c: MatMut<'_, f64>,
    alpha: f64,
    a: MatRef<'_, f64>,
    b: MatRef<'_, f64>,
    par: Par,
    ws: &mut Workspace,
) -> Result<()> {
    rank_update_scalar(beta, c, alpha, a, Some(b), false, par, ws)
}

#[allow(
    clippy::too_many_arguments,
    reason = "Shared SYRK and SYR2K parameters plus the upper triangle policy."
)]
fn rank_update_scalar(
    beta: f64,
    c: MatMut<'_, f64>,
    alpha: f64,
    a: MatRef<'_, f64>,
    b: Option<MatRef<'_, f64>>,
    mirror_upper: bool,
    par: Par,
    ws: &mut dyn crate::blas3::PackingScratch,
) -> Result<()> {
    let k = a.ncols();
    if c.nrows() == 0 {
        return Ok(());
    }
    if k == 0 || alpha == 0.0 {
        super::scale_or_zero_symmetric(c, beta, mirror_upper);
        return Ok(());
    }
    run_symmetric_lower(
        mirror_upper,
        c,
        k,
        par,
        ws,
        |mut c_part, r_off, c_off, scratch| {
            let mut update = |scale, left, right| {
                symmetric_lower_slab_seq(
                    scale,
                    c_part.reborrow_mut(),
                    alpha,
                    k,
                    r_off,
                    c_off,
                    scratch,
                    |r0, mr, p0, kc, dst| pack_rows_4(left, r0, mr, p0, kc, dst),
                    |c0, nr, p0, kc, dst| pack_rows_4(right, c0, nr, p0, kc, dst),
                );
            };
            update(beta, a, b.unwrap_or(a));
            if let Some(b) = b {
                update(1.0, b, a);
            }
        },
    )
}

/// Pure-safe `f64::mul_add` scalar reference fused weighted Gram ($X^\top \operatorname{diag}(w) X$,
/// zero `n x p` `wx` matrix allocation, bitwise symmetric).
pub(crate) fn gram_xtwx_scalar_into(
    mut out: MatMut<'_, f64>,
    x: MatRef<'_, f64>,
    weights: &[f64],
    par: Par,
    ws: &mut Workspace,
) -> Result<()> {
    let p = out.nrows();
    let n = x.nrows();
    if p == 0 {
        return Ok(());
    }
    if n == 0 {
        out.fill(0.0);
        return Ok(());
    }

    run_symmetric_lower(true, out, n, par, ws, |o_part, r_off, c_off, scratch| {
        symmetric_lower_slab_seq(
            0.0,
            o_part,
            1.0,
            n,
            r_off,
            c_off,
            scratch,
            |r0, mr, t0, kc, dst| pack_rows_4(x.transpose(), r0, mr, t0, kc, dst),
            |c0, nr, t0, kc, dst| pack_weighted_cols_4(x, weights, t0, kc, c0, nr, dst),
        );
    })
}

/// Compute general matrix-matrix multiplication $C \leftarrow \beta C + \alpha A B$ in place
/// using a reusable 64-byte aligned [`Workspace`] (`0` heap allocations after warm-up).
///
/// Supports column-major, row-major, transposed and strided views. With
/// `beta == 0.0`, the update overwrites `c` without reading its old entries.
/// With `alpha == 0.0`, it scales `c` without reading entries of `a` or `b`.
/// Shapes must still agree and both coefficients must be finite.
///
/// # Examples
///
/// ```
/// use linearspan_blas::gemm_into;
/// use linearspan_core::{Error, Mat, MatRef, Par, Workspace};
///
/// let a = MatRef::from_row_major_slice(&[2., -1.], 2, 1)?;
/// let b = MatRef::from_row_major_slice(&[3.], 1, 1)?;
/// let mut c = Mat::from_row_major_slice(&[f64::NAN, f64::INFINITY], 2, 1)?;
/// let mut ws = Workspace::new();
///
/// // Overwrite the buffer, then accumulate a second product into it.
/// gemm_into(0., c.as_mut(), 1., a, b, Par::Seq, &mut ws)?;
/// assert_eq!([c[(0, 0)], c[(1, 0)]], [6., -3.]);
/// gemm_into(1., c.as_mut(), 2., a, b, Par::Seq, &mut ws)?;
/// assert_eq!([c[(0, 0)], c[(1, 0)]], [18., -9.]);
///
/// // Only the existing output contributes when alpha is zero.
/// let unused = MatRef::from_row_major_slice(&[f64::NAN], 1, 1)?;
/// gemm_into(-1., c.as_mut(), 0., a, unused, Par::Seq, &mut ws)?;
/// assert_eq!([c[(0, 0)], c[(1, 0)]], [-18., 9.]);
/// # Ok::<(), Error>(())
/// ```
///
/// # Errors
///
/// Returns [`Error::DimensionMismatch`] unless `a`, `b` and `c` have shapes
/// `m × k`, `k × n` and `m × n`, respectively. Returns [`Error::InvalidInput`]
/// if a logical factor byte count overflows `usize`, [`Error::NonFiniteInput`]
/// for non-finite coefficients or active entries, or [`Error::AllocationFailed`]
/// if workspace growth fails. Extreme active inputs use exact accumulation
/// of all products including `beta*C`. A nonzero result rounding to zero or
/// a result rounding to infinity returns [`Error::NumericalInstability`]
/// before any write to `c`.
#[inline(always)]
pub fn gemm_into<'exec>(
    beta: f64,
    mut c: MatMut<'_, f64>,
    alpha: f64,
    a: MatRef<'_, f64>,
    b: MatRef<'_, f64>,
    par: impl Into<Execution<'exec>>,
    ws: &mut Workspace,
) -> Result<()> {
    let par = par.into();
    if super::try_gemm_overwrite(beta, &mut c, alpha, a, b) {
        return Ok(());
    }
    par.run(|par| gemm_general(beta, c, alpha, a, b, par, ws))
}

fn gemm_general(
    beta: f64,
    c: MatMut<'_, f64>,
    alpha: f64,
    a: MatRef<'_, f64>,
    b: MatRef<'_, f64>,
    par: Par,
    ws: &mut Workspace,
) -> Result<()> {
    super::checked_gemm(beta, c, alpha, a, b, par, ws, |c, ws| {
        gemm_dispatch(beta, c, alpha, a, b, par, ws)
    })
}

/// Compute the matrix product $C = A B$, returning a newly allocated 64-byte aligned
/// column-major [`Mat<f64>`]. Extreme inputs use the exact fallback in [`gemm_into`].
///
/// # Errors
///
/// Returns [`Error::NumericalInstability`] for out-of-range results.
///
/// Returns [`Error::InvalidInput`] if a logical factor byte count overflows `usize`.
/// Returns [`Error::NonFiniteInput`] for non-finite coefficients or active entries.
///
/// Returns [`Error::DimensionMismatch`] if `a.ncols() != b.nrows()`, or
/// [`Error::InvalidInput`] / [`Error::AllocationFailed`] if allocation fails.
pub fn gemm<'exec>(
    a: MatRef<'_, f64>,
    b: MatRef<'_, f64>,
    par: impl Into<Execution<'exec>>,
) -> Result<Mat<f64>> {
    if a.ncols() != b.nrows() {
        return Err(Error::DimensionMismatch {
            context: "gemm inner dimension (a.ncols vs b.nrows)".to_owned(),
            expected: a.ncols(),
            actual: b.nrows(),
        });
    }
    super::check_factor_size(a)?;
    super::check_factor_size(b)?;
    let mut out = Mat::<f64>::try_zeros(a.nrows(), b.ncols())?;
    let mut ws = Workspace::new();
    gemm_into(0.0, out.as_mut(), 1.0, a, b, par, &mut ws)?;
    Ok(out)
}

/// Compute the symmetric rank-$k$ update $C \leftarrow \beta C + \alpha A A^\top$ in place
/// with exact bitwise symmetry (`c[(i, j)].to_bits() == c[(j, i)].to_bits()`) and strictly `0`
/// heap allocations after [`Workspace`] warm-up.
///
/// When `beta != 0.0`, reads the lower triangle ($i \ge j$) of `c` and mirrors the updated
/// lower triangle onto the upper triangle. When `beta == 0.0`, overwrites `c` cleanly without
/// reading pre-existing `NaN`/`±Inf` entries.
///
/// # Errors
///
/// Returns [`Error::InvalidInput`] if a logical factor byte count overflows `usize`.
/// Returns [`Error::NonFiniteInput`] for non-finite coefficients or active entries.
/// Ignores `a` when `alpha == 0` and reads only the active lower triangle of `c`.
///
/// Returns [`Error::DimensionMismatch`] if `c` is not square or `a.nrows() != c.nrows()`, or
/// [`Error::AllocationFailed`] if workspace growth fails.
#[inline(always)]
pub fn syrk_into<'exec>(
    beta: f64,
    mut c: MatMut<'_, f64>,
    alpha: f64,
    a: MatRef<'_, f64>,
    par: impl Into<Execution<'exec>>,
    ws: &mut Workspace,
) -> Result<()> {
    let par = par.into();
    if crate::simd::try_overwrite(beta, &mut c, alpha, a, None) {
        return Ok(());
    }
    par.run(|par| syrk_general(beta, c, alpha, a, par, ws))
}

fn syrk_general(
    beta: f64,
    c: MatMut<'_, f64>,
    alpha: f64,
    a: MatRef<'_, f64>,
    par: Par,
    ws: &mut Workspace,
) -> Result<()> {
    super::lower::validate_syrk(c.as_ref(), a)?;
    super::lower::validate_lower_inputs(beta, c.as_ref(), alpha, a, None)?;
    syrk_dispatch(beta, c, alpha, a, par, ws)
}

/// The factors passed the ordinary-range check. A product with either
/// zero sign contributes +0 to a +0 accumulator, so each pair of strips
/// can start at the later of its two nonzero prefixes. All surviving
/// terms follow the same single KC block as scalar and SIMD SYRK.
fn compact_gram(
    data: &[f64],
    ld: usize,
    k: usize,
    n: usize,
    out: &mut [f64],
    ws: &mut dyn crate::blas3::PackingScratch,
) -> Result<()> {
    let blocks = n.div_ceil(4);
    let elems = blocks * 4 * k;
    let (pack, _) = ws.packing_frame(elems)?.try_alloc::<f64>(elems)?;
    crate::blas1::with_fma(
        #[inline(always)]
        || {
            let mut start = [0; NC / 4];
            for (idx, panel) in pack.as_chunks_mut::<4>().0.chunks_exact_mut(k).enumerate() {
                super::compact::load(panel, &data[idx * 4 * ld..], ld, (n - idx * 4).min(4));
                start[idx] = panel
                    .iter()
                    .position(|row| row.iter().fold(false, |ok, &v| ok | (v != 0.)))
                    .unwrap_or(k);
            }
            for r in 0..blocks {
                for c in 0..=r {
                    let first = start[r].max(start[c]);
                    let a = &pack[4 * (r * k + first)..4 * (r * k + k)];
                    let b = &pack[4 * (c * k + first)..4 * (c * k + k)];
                    let acc = microkernel_4x4(b, a);
                    if r * 4 + 4 <= n {
                        for (j, line) in acc.iter().enumerate() {
                            let col = c * 4 + j;
                            let offset = col * n + r * 4;
                            out[offset..offset + 4].copy_from_slice(line);
                            for (i, &value) in line.iter().enumerate() {
                                out[(r * 4 + i) * n + col] = value;
                            }
                        }
                    } else {
                        for (j, line) in acc.iter().enumerate().take(n - c * 4) {
                            let col = c * 4 + j;
                            for (i, &value) in line.iter().enumerate().take(n - r * 4) {
                                let row = r * 4 + i;
                                out[col * n + row] = value;
                                out[row * n + col] = value;
                            }
                        }
                    }
                }
            }
        },
    );
    Ok(())
}

/// Sufficient 64-byte aligned scratch capacity for [`gram_xtx_into_with_frame`] across all
/// sample counts up to `nrows` and feature widths up to `ncols` with the same parallelism and
/// worker context.
///
/// Monotonically bounds scalar SYRK, compact single-panel Gram, AVX2/AVX-512/NEON BLIS SYRK,
/// and direct sample-partitioned tall-skinny Gram (`GramAvx2`) for both column-major and
/// row-major inputs.
///
/// # Errors
///
/// Returns [`Error::AllocationFailed`] if the byte budget overflows `usize` or `isize::MAX`.
pub fn gram_xtx_workspace_bytes<'exec>(
    nrows: usize,
    ncols: usize,
    par: impl Into<Execution<'exec>>,
) -> Result<usize> {
    if nrows == 0 || ncols == 0 {
        return Ok(0);
    }
    par.into().run(|par| {
        let scalar = single_slab_scratch_elems(ncols, ncols, nrows)
            * resolve_par_slabs(ncols, ncols, nrows, par, ncols);
        let compact = round_up_4(ncols.min(NC)) * nrows.min(KC);
        let simd = crate::simd::simd_scratch_elems(ncols, ncols, nrows, par, true);
        let direct = crate::simd::gram_direct_scratch_elems(ncols, nrows, par);
        Workspace::bytes_for::<f64>(scalar.max(compact).max(simd).max(direct))
    })
}

fn gram_xtx_into_scratch<'exec>(
    mut out: MatMut<'_, f64>,
    x: MatRef<'_, f64>,
    par: Execution<'exec>,
    ws: &mut dyn crate::blas3::PackingScratch,
) -> Result<()> {
    let p = validate_square_mat(out.as_ref())?;
    if x.ncols() != p {
        return Err(Error::DimensionMismatch {
            context: "gram_xtx x.ncols vs out.nrows".to_owned(),
            expected: p,
            actual: x.ncols(),
        });
    }
    super::check_factor_size(x)?;
    // Only the long symmetric overwrite checks the full product range.
    // Leave compact calls on their usual validation and dispatch path.
    if x.nrows() >= 256 && crate::simd::try_overwrite(0., &mut out, 1., x.transpose(), None) {
        return Ok(());
    }
    if !crate::products::ordinary_matrix("x", x, false)? {
        return crate::products::exact_gram(out, x, None);
    }
    // Each dimension fits a single cache panel. Above the stack-only
    // range the existing SYRK scratch covers one shared pack of X.
    let k = x.nrows();
    if k > 16
        && p > 16
        && k <= KC
        && p <= NC
        && let Some((src, ld)) = x.try_strided_col_major()
        && let Some(dst) = out.try_as_col_major_slice_mut()
    {
        return par.run(|_| compact_gram(src, ld, k, p, dst, ws));
    }
    par.run(|par| syrk_dispatch(0.0, out, 1.0, x.transpose(), par, ws))
}

pub(crate) fn gram_xtx_prevalidated_scratch<'exec>(
    mut out: MatMut<'_, f64>,
    x: MatRef<'_, f64>,
    is_ordinary: bool,
    par: Execution<'exec>,
    ws: &mut dyn crate::blas3::PackingScratch,
) -> Result<()> {
    let p = validate_square_mat(out.as_ref())?;
    if x.ncols() != p {
        return Err(Error::DimensionMismatch {
            context: "gram_xtx x.ncols vs out.nrows".to_owned(),
            expected: p,
            actual: x.ncols(),
        });
    }
    if !is_ordinary {
        return crate::products::exact_gram(out, x, None);
    }
    if x.nrows() >= 256 && crate::simd::try_overwrite(0., &mut out, 1., x.transpose(), None) {
        return Ok(());
    }
    let k = x.nrows();
    if k > 16
        && p > 16
        && k <= KC
        && p <= NC
        && let Some((src, ld)) = x.try_strided_col_major()
        && let Some(dst) = out.try_as_col_major_slice_mut()
    {
        return par.run(|_| compact_gram(src, ld, k, p, dst, ws));
    }
    par.run(|par| syrk_dispatch(0.0, out, 1.0, x.transpose(), par, ws))
}

/// Compute the symmetric Gram matrix $\text{out} \leftarrow X^\top X$ in place with exact
/// bitwise symmetry and strictly `0` heap allocations after [`Workspace`] warm-up.
///
/// # Errors
///
/// Returns [`Error::InvalidInput`] if a logical factor byte count overflows `usize`.
/// Returns [`Error::NonFiniteInput`] for non-finite coefficients or active entries.
///
/// Returns [`Error::DimensionMismatch`] if `out` is not square or `x.ncols() != out.nrows()`,
/// or [`Error::AllocationFailed`] if workspace growth fails.
/// Returns [`Error::NumericalInstability`] when an extreme-scale entry
/// would overflow or a nonzero value would round to zero. On that error
/// the output can be partially written.
pub fn gram_xtx_into<'exec>(
    out: MatMut<'_, f64>,
    x: MatRef<'_, f64>,
    par: impl Into<Execution<'exec>>,
    ws: &mut Workspace,
) -> Result<()> {
    gram_xtx_into_scratch(out, x, par.into(), ws)
}

/// Compute the symmetric Gram matrix $\text{out} \leftarrow X^\top X$ in place as in
/// [`gram_xtx_into`] using a caller-provided [`WorkspaceFrame`] (`0` heap allocations).
///
/// Reserve [`gram_xtx_workspace_bytes`] bytes for `frame` using the maximum `(nrows, ncols)` and
/// matching parallelism policy; any smaller `(nrows' <= nrows, ncols' <= ncols)` subproblem fits
/// inside the same frame.
///
/// # Errors
///
/// Checks the same shapes and inputs as [`gram_xtx_into`]. Returns [`Error::AllocationFailed`]
/// without modifying `out` if `frame` cannot fit the selected kernel's scratch buffer.
pub fn gram_xtx_into_with_frame<'exec>(
    out: MatMut<'_, f64>,
    x: MatRef<'_, f64>,
    par: impl Into<Execution<'exec>>,
    mut frame: WorkspaceFrame<'_>,
) -> Result<()> {
    gram_xtx_into_scratch(out, x, par.into(), &mut frame)
}

/// Compute the symmetric low-rank-plus-diagonal covariance matrix
/// $\text{out} \leftarrow \operatorname{diag}(d) + \text{scale} \cdot B^\top B$ in place
/// (native row-major or column-major `b` and `out`), with exact bitwise symmetry and strictly
/// `0` heap allocations after [`Workspace`] warm-up.
///
/// # Errors
///
/// Returns [`Error::InvalidInput`] if a logical factor byte count overflows `usize`.
/// Returns [`Error::NonFiniteInput`] for non-finite coefficients or active entries.
/// Ignores `b` when `scale == 0`.
///
/// Returns [`Error::DimensionMismatch`] if `out` is not square, `b.ncols() != out.nrows()`,
/// or `diag.len() != out.nrows()`, or [`Error::AllocationFailed`] if workspace growth fails.
pub fn syrk_plus_diag_into<'exec>(
    mut out: MatMut<'_, f64>,
    diag: &[f64],
    scale: f64,
    b: MatRef<'_, f64>,
    par: impl Into<Execution<'exec>>,
    ws: &mut Workspace,
) -> Result<()> {
    let n = validate_square_mat(out.as_ref())?;
    if b.ncols() != n {
        return Err(Error::DimensionMismatch {
            context: "syrk_plus_diag b.ncols vs out.nrows".to_owned(),
            expected: n,
            actual: b.ncols(),
        });
    }
    if diag.len() != n {
        return Err(Error::DimensionMismatch {
            context: "syrk_plus_diag diag length".to_owned(),
            expected: n,
            actual: diag.len(),
        });
    }
    super::check_factor_size(b)?;
    validate_finite_slice_named("scale", &[scale])?;
    validate_finite_slice_named("diag", diag)?;
    if scale != 0.0 {
        super::validate_active("b", b)?;
    }
    if n == 0 {
        return Ok(());
    }
    par.into()
        .run(|par| syrk_dispatch(0.0, out.reborrow_mut(), scale, b.transpose(), par, ws))?;
    for (i, &di) in diag.iter().enumerate() {
        out[(i, i)] += di;
    }
    Ok(())
}

/// Compute the symmetric weighted Gram matrix $\text{out} \leftarrow X^\top \operatorname{diag}(w) X$
/// in place using fused cache-blocked accumulation with **zero `n x p` `wx` matrix allocation**
/// and exact bitwise symmetry.
///
/// Supports arbitrary finite weights (positive, zero, or negative) without taking square roots.
/// Performs strictly `0` heap allocations after [`Workspace`] warm-up.
///
/// # Errors
///
/// Returns [`Error::InvalidInput`] if a logical factor byte count overflows `usize`.
///
/// Returns [`Error::DimensionMismatch`] if `out` is not square, `x.ncols() != out.nrows()`,
/// or `weights.len() != x.nrows()`; [`Error::NonFiniteInput`] if `weights` or `x` contains
/// `NaN` or infinite entries; or [`Error::AllocationFailed`] if workspace growth fails.
/// Returns [`Error::NumericalInstability`] when an extreme-scale entry
/// would overflow or a nonzero value would round to zero. On that error
/// the output can be partially written.
pub fn gram_xtwx_into<'exec>(
    out: MatMut<'_, f64>,
    x: MatRef<'_, f64>,
    weights: &[f64],
    par: impl Into<Execution<'exec>>,
    ws: &mut Workspace,
) -> Result<()> {
    let p = validate_square_mat(out.as_ref())?;
    if x.ncols() != p {
        return Err(Error::DimensionMismatch {
            context: "gram_xtwx x.ncols vs out.nrows".to_owned(),
            expected: p,
            actual: x.ncols(),
        });
    }
    if weights.len() != x.nrows() {
        return Err(Error::DimensionMismatch {
            context: "gram_xtwx weights length".to_owned(),
            expected: x.nrows(),
            actual: weights.len(),
        });
    }
    super::check_factor_size(x)?;
    let ordinary_w = crate::products::ordinary_slice("weights", weights)?;
    let ordinary_x = crate::products::ordinary_matrix("x", x, false)?;
    if !(ordinary_w && ordinary_x) {
        return crate::products::exact_gram(out, x, Some(weights));
    }
    par.into()
        .run(|par| gram_xtwx_dispatch(out, x, weights, par, ws))
}

/// Symmetrize a square matrix in place by averaging each off-diagonal pair `(m[(i, j)], m[(j, i)])`
/// without overflowing near `f64::MAX` or flushing subnormals, guaranteeing exact bitwise
/// symmetry (`m[(i, j)].to_bits() == m[(j, i)].to_bits()`).
///
/// # Errors
///
/// Returns [`Error::DimensionMismatch`] if `m` is not square or
/// [`Error::NonFiniteInput`] if an entry is non-finite.
pub fn symmetrize_in_place(mut m: MatMut<'_, f64>) -> Result<()> {
    let n = validate_square_mat(m.as_ref())?;
    super::validate_active("m", m.as_ref())?;
    for j in 0..n {
        for i in (j + 1)..n {
            let a = m[(i, j)];
            let b = m[(j, i)];
            let avg = if a == b {
                a
            } else if a.abs() <= 1.0e300 && b.abs() <= 1.0e300 {
                0.5 * (a + b)
            } else {
                0.5 * a + 0.5 * b
            };
            m[(i, j)] = avg;
            m[(j, i)] = avg;
        }
    }
    Ok(())
}

/// Compute the matrix trace $\sum_i M_{ii}$ of a square matrix with zero heap allocations
/// using fast Neumaier compensated summation and automatic fallback to the exact 2176-bit
/// [`ExactAccumulator`] under catastrophic cancellation or intermediate overflow.
///
/// # Errors
///
/// Returns [`Error::DimensionMismatch`] if `m` is not square, [`Error::NonFiniteInput`] if
/// any diagonal entry is `NaN` or infinite, or [`Error::NumericalInstability`] if the exact
/// trace overflows `f64::MAX`.
pub fn trace(m: MatRef<'_, f64>) -> Result<f64> {
    let n = validate_square_mat(m)?;
    if n == 0 {
        return Ok(0.0);
    }

    let mut sum = 0.0_f64;
    let mut comp = 0.0_f64;
    let mut abs_sum = 0.0_f64;
    for i in 0..n {
        let x = m[(i, i)];
        if !x.is_finite() {
            return Err(Error::NonFiniteInput {
                name: "m".to_owned(),
                index: i * n + i,
            });
        }
        abs_sum += x.abs();
        let t = sum + x;
        if sum.abs() >= x.abs() {
            comp += (sum - t) + x;
        } else {
            comp += (x - t) + sum;
        }
        sum = t;
    }

    let total = sum + comp;
    let gamma = (n as f64) * f64::EPSILON;
    let needs_exact = !total.is_finite()
        || !abs_sum.is_finite()
        || (abs_sum > 0.0
            && (total == 0.0
                || gamma >= 0.5
                || abs_sum >= total.abs() * TRACE_MAX_FAST_COND
                || (gamma * gamma) * abs_sum >= total.abs() * 1e-15));
    if !needs_exact {
        return Ok(total);
    }

    let mut exact = ExactAccumulator::new();
    for i in 0..n {
        exact.add(m[(i, i)]);
    }
    exact.try_finalize()
}

#[cfg(test)]
mod tests {
    use linearspan_core::{Error, Mat, MatMut, MatRef, Par, Workspace};

    use super::{
        gemm, gemm_into, gram_xtwx_into, gram_xtx_into, symmetrize_in_place, syrk_into,
        syrk_plus_diag_into, trace,
    };

    fn assert_bitwise_symmetric(m: MatRef<'_, f64>) {
        assert_eq!(m.nrows(), m.ncols());
        for i in 0..m.nrows() {
            for j in (i + 1)..m.ncols() {
                assert_eq!(
                    m[(i, j)].to_bits(),
                    m[(j, i)].to_bits(),
                    "asymmetry at ({i}, {j})"
                );
            }
        }
    }

    fn assert_mat_close(a: MatRef<'_, f64>, b: MatRef<'_, f64>, tol: f64) {
        assert_eq!(a.shape(), b.shape());
        for i in 0..a.nrows() {
            for j in 0..a.ncols() {
                assert!(
                    (a[(i, j)] - b[(i, j)]).abs() <= tol,
                    "mismatch at ({i}, {j}): {} vs {}",
                    a[(i, j)],
                    b[(i, j)]
                );
            }
        }
    }

    #[test]
    fn gemm_rounds_at_the_same_depth_with_packed_and_direct_inputs() {
        let depth = crate::simd::PRODUCT_DEPTH;
        let big = 2.0_f64.powi(60);
        let mut ws = Workspace::new();
        for (m, n) in [(1, 1), (13, 19)] {
            for (cancel_at, expected) in [(depth / 4, 1.0_f64), (depth, 0.0)] {
                // One FMA chain keeps the final unit. Starting a fresh
                // chain at -big rounds away the unit before cancellation.
                let k = cancel_at + 2;
                let a = Mat::from_fn(m, k, |_, p| match p {
                    0 => big,
                    _ if p == cancel_at => -big,
                    _ if p == cancel_at + 1 => 1.0,
                    _ => 0.0,
                });
                let b = Mat::from_fn(k, n, |_, _| 1.0);
                let mut c = Mat::from_fn(m, n, |_, _| f64::NAN);
                let capacity = super::single_slab_scratch_elems(m, n, k) * size_of::<f64>();
                super::gemm_scalar_into_with_frame(
                    0.0,
                    c.as_mut(),
                    1.0,
                    a.as_ref(),
                    b.as_ref(),
                    Par::Seq,
                    ws.try_scope(capacity).unwrap(),
                )
                .unwrap();
                let check = |values: &Mat<f64>| {
                    for x in values.as_ref().as_storage_slice() {
                        assert_eq!(x.to_bits(), expected.to_bits(), "{m}x{n}x{k}");
                    }
                };
                check(&c);
                c.try_as_col_major_slice_mut().unwrap().fill(f64::NAN);
                gemm_into(
                    0.0,
                    c.as_mut(),
                    1.0,
                    a.as_ref(),
                    b.as_ref(),
                    Par::Seq,
                    &mut ws,
                )
                .unwrap();
                check(&c);
            }
        }
    }

    #[test]
    fn gemm_covers_all_layout_combos_transposes_strided_and_beta_zero_nan() {
        let (m, k, n) = (17, 19, 13);
        let a_cm = Mat::from_fn(m, k, |i, j| ((i * 5 + j * 3) as f64) * 0.1 - 1.5);
        let b_cm = Mat::from_fn(k, n, |i, j| ((i * 2 + j * 7) as f64) * 0.05 - 0.8);
        let a_rm = a_cm.to_row_major();
        let b_rm = b_cm.to_row_major();
        let a_t_src = a_cm.as_ref().transpose().to_owned_mat();
        let b_t_src = b_cm.as_ref().transpose().to_owned_mat();

        let mut a_pad = Mat::from_fn(m + 4, k + 4, |_, _| f64::NAN);
        for i in 0..m {
            for j in 0..k {
                a_pad[(i + 2, j + 1)] = a_cm[(i, j)];
            }
        }
        let a_sub = a_pad.as_ref().submatrix(2, 1, m, k).unwrap();

        let expected = Mat::from_fn(m, n, |i, j| {
            let mut s = 0.0_f64;
            for p in 0..k {
                s = a_cm[(i, p)].mul_add(b_cm[(p, j)], s);
            }
            s
        });

        let a_views = [
            a_cm.as_ref(),
            a_rm.as_ref(),
            a_t_src.as_ref().transpose(),
            a_sub,
        ];
        let b_views = [b_cm.as_ref(), b_rm.as_ref(), b_t_src.as_ref().transpose()];

        let mut ws = Workspace::new();
        for &av in &a_views {
            for &bv in &b_views {
                let prod = gemm(av, bv, Par::Seq).unwrap();
                assert_mat_close(prod.as_ref(), expected.as_ref(), 1e-11);

                let mut c_rm = Mat::from_fn_row_major(m, n, |_, _| f64::NAN);
                gemm_into(0.0, c_rm.as_mut(), 1.5, av, bv, Par::Seq, &mut ws).unwrap();
                for i in 0..m {
                    for j in 0..n {
                        assert!((c_rm[(i, j)] - 1.5 * expected[(i, j)]).abs() <= 1e-11);
                    }
                }
            }
        }

        let mut c_pad = Mat::from_fn(m + 3, n + 3, |i, j| (i + j) as f64);
        let c_orig = c_pad.clone();
        let c_sub = c_pad.as_mut().submatrix_mut(1, 2, m, n).unwrap();
        gemm_into(
            -0.25,
            c_sub,
            2.0,
            a_rm.as_ref(),
            b_cm.as_ref(),
            Par::Seq,
            &mut ws,
        )
        .unwrap();
        for i in 0..m {
            for j in 0..n {
                let want = -0.25 * c_orig[(i + 1, j + 2)] + 2.0 * expected[(i, j)];
                assert!((c_pad[(i + 1, j + 2)] - want).abs() <= 1e-11);
            }
        }
    }

    #[test]
    fn compact_gram_keeps_syrk_order_with_shifted_zero_prefixes() {
        let mut ws = Workspace::new();
        let shapes: &[(usize, usize)] = if cfg!(miri) {
            &[(17, 17)]
        } else {
            &[(17, 19), (32, 32), (37, 31), (49, 51), (64, 64)]
        };
        for &(k, n) in shapes {
            let mut padded = Mat::from_fn(k + 3, n, |_, _| f64::NAN);
            for j in 0..n {
                for i in 0..k {
                    padded[(1 + i, j)] = if i < j || (8..12).contains(&j) {
                        if i % 2 == 0 { 0. } else { -0. }
                    } else {
                        ((i * 7 + j * 3) % 17) as f64 / 13. - 0.5
                    };
                }
            }
            let x = padded.as_ref().subrows(1, k).unwrap();
            let mut got = Mat::from_fn(n, n, |_, _| f64::NAN);
            let mut reference = got.clone();
            syrk_into(0., reference.as_mut(), 1., x.transpose(), Par::Seq, &mut ws).unwrap();
            gram_xtx_into(got.as_mut(), x, Par::Seq, &mut ws).unwrap();
            for j in 0..n {
                for i in 0..n {
                    assert_eq!(got[(i, j)].to_bits(), reference[(i, j)].to_bits());
                }
            }
            assert_bitwise_symmetric(got.as_ref());
        }
    }

    #[test]
    fn syrk_gram_xtx_syrk_plus_diag_and_gram_xtwx_are_exact_and_bitwise_symmetric() {
        let mut ws = Workspace::new();
        let (n, p) = (25, 11);
        let x_cm = Mat::from_fn(n, p, |i, j| ((i * 7 + j * 3) as f64) * 0.07 - 1.1);
        let x_rm = x_cm.to_row_major();
        let weights: Vec<f64> = (0..n).map(|i| (i as f64) * 0.25 - 2.0).collect();

        let xtx_ref = gemm(x_cm.as_ref().transpose(), x_cm.as_ref(), Par::Seq).unwrap();
        let mut g_cm = Mat::from_fn(p, p, |_, _| f64::NAN);
        let mut g_rm = Mat::from_fn_row_major(p, p, |_, _| f64::NAN);
        gram_xtx_into(g_cm.as_mut(), x_cm.as_ref(), Par::Seq, &mut ws).unwrap();
        gram_xtx_into(g_rm.as_mut(), x_rm.as_ref(), Par::Seq, &mut ws).unwrap();
        assert_bitwise_symmetric(g_cm.as_ref());
        assert_bitwise_symmetric(g_rm.as_ref());
        assert_mat_close(g_cm.as_ref(), xtx_ref.as_ref(), 1e-11);
        assert_mat_close(g_rm.as_ref(), xtx_ref.as_ref(), 1e-11);

        let base_sym = Mat::from_fn(p, p, |i, j| (i.min(j) + 1) as f64 * 0.5);
        let mut c_syrk = base_sym.clone();
        syrk_into(
            0.5,
            c_syrk.as_mut(),
            -2.0,
            x_cm.as_ref().transpose(),
            Par::Seq,
            &mut ws,
        )
        .unwrap();
        assert_bitwise_symmetric(c_syrk.as_ref());
        for i in 0..p {
            for j in 0..p {
                let want = 0.5 * base_sym[(i, j)] - 2.0 * xtx_ref[(i, j)];
                assert!((c_syrk[(i, j)] - want).abs() <= 1e-11);
            }
        }

        let diag: Vec<f64> = (0..p).map(|i| 0.1 + (i as f64) * 0.3).collect();
        let mut cov_rm = Mat::from_fn_row_major(p, p, |_, _| f64::NAN);
        let mut cov_cm = Mat::from_fn(p, p, |_, _| f64::NAN);
        syrk_plus_diag_into(
            cov_rm.as_mut(),
            &diag,
            0.75,
            x_rm.as_ref(),
            Par::Seq,
            &mut ws,
        )
        .unwrap();
        syrk_plus_diag_into(
            cov_cm.as_mut(),
            &diag,
            0.75,
            x_cm.as_ref(),
            Par::Seq,
            &mut ws,
        )
        .unwrap();
        assert_bitwise_symmetric(cov_rm.as_ref());
        assert_bitwise_symmetric(cov_cm.as_ref());
        for i in 0..p {
            for j in 0..p {
                let want = 0.75 * xtx_ref[(i, j)] + if i == j { diag[i] } else { 0.0 };
                assert!((cov_rm[(i, j)] - want).abs() <= 1e-11);
                assert!((cov_cm[(i, j)] - want).abs() <= 1e-11);
            }
        }

        let wx = Mat::from_fn(n, p, |i, j| weights[i] * x_cm[(i, j)]);
        let xtwx_ref = gemm(x_cm.as_ref().transpose(), wx.as_ref(), Par::Seq).unwrap();
        let mut gw_cm = Mat::from_fn(p, p, |_, _| f64::NAN);
        let mut gw_rm = Mat::from_fn_row_major(p, p, |_, _| f64::NAN);
        gram_xtwx_into(gw_cm.as_mut(), x_cm.as_ref(), &weights, Par::Seq, &mut ws).unwrap();
        gram_xtwx_into(gw_rm.as_mut(), x_rm.as_ref(), &weights, Par::Seq, &mut ws).unwrap();
        assert_bitwise_symmetric(gw_cm.as_ref());
        assert_bitwise_symmetric(gw_rm.as_ref());
        assert_mat_close(gw_cm.as_ref(), xtwx_ref.as_ref(), 1e-11);
        assert_mat_close(gw_rm.as_ref(), xtwx_ref.as_ref(), 1e-11);

        let mut bad_w = weights.clone();
        bad_w[3] = f64::INFINITY;
        assert!(matches!(
            gram_xtwx_into(gw_cm.as_mut(), x_cm.as_ref(), &bad_w, Par::Seq, &mut ws),
            Err(Error::NonFiniteInput { index: 3, .. })
        ));
    }

    #[test]
    fn symmetrize_and_trace_handle_extreme_scales_cancellation_and_errors() {
        let min_sub = f64::from_bits(1);
        let mut huge = Mat::from_fn(2, 2, |i, j| match (i, j) {
            (0, 1) => 1.2e308,
            (1, 0) => 1.4e308,
            _ => 0.0,
        });
        symmetrize_in_place(huge.as_mut()).unwrap();
        assert_bitwise_symmetric(huge.as_ref());
        assert!(((huge[(0, 1)] - 1.3e308) / 1.3e308).abs() <= 1e-15);

        let mut sub = Mat::from_fn(2, 2, |i, j| if i == j { 0.0 } else { min_sub });
        symmetrize_in_place(sub.as_mut()).unwrap();
        assert_eq!(sub[(0, 1)], min_sub);
        assert_eq!(sub[(1, 0)], min_sub);

        let mut cancel = Mat::<f64>::zeros(3, 3);
        cancel[(0, 0)] = 1e308;
        cancel[(1, 1)] = min_sub;
        cancel[(2, 2)] = -1e308;
        assert_eq!(trace(cancel.as_ref()).unwrap(), min_sub);

        let mut inter = Mat::<f64>::zeros(3, 3);
        inter[(0, 0)] = f64::MAX;
        inter[(1, 1)] = f64::MAX;
        inter[(2, 2)] = -f64::MAX;
        assert_eq!(trace(inter.as_ref()).unwrap(), f64::MAX);

        let mut over = Mat::<f64>::zeros(2, 2);
        over[(0, 0)] = f64::MAX;
        over[(1, 1)] = f64::MAX;
        assert!(matches!(
            trace(over.as_ref()),
            Err(Error::NumericalInstability { .. })
        ));

        let rect = Mat::<f64>::zeros(2, 3);
        assert!(matches!(
            trace(rect.as_ref()),
            Err(Error::DimensionMismatch { .. })
        ));
        let mut non_fin = Mat::<f64>::zeros(2, 2);
        non_fin[(1, 1)] = f64::NAN;
        assert!(matches!(
            trace(non_fin.as_ref()),
            Err(Error::NonFiniteInput { index: 3, .. })
        ));
        let mut buf = [0.0; 6];
        let rect_mut = MatMut::from_col_major_slice_mut(&mut buf, 2, 3).unwrap();
        assert!(matches!(
            symmetrize_in_place(rect_mut),
            Err(Error::DimensionMismatch { .. })
        ));
    }

    #[test]
    fn par_seq_matches_par_auto_and_par_threads_bitwise_zero_ulp() {
        let mut ws = Workspace::new();
        let (m, k, n) = (35, 31, 29);
        let a = Mat::from_fn(m, k, |i, j| ((i * 11 + j * 5) as f64) * 0.03 - 1.2);
        let b = Mat::from_fn(k, n, |i, j| ((i * 3 + j * 13) as f64) * 0.04 - 0.9);
        let w: Vec<f64> = (0..m).map(|i| (i as f64) * 0.1 - 1.5).collect();

        for row_major in [false, true] {
            let mut c_seq = if row_major {
                Mat::zeros_row_major(m, n)
            } else {
                Mat::zeros(m, n)
            };
            let mut c_auto = c_seq.clone();
            let mut c_t4 = c_seq.clone();

            gemm_into(
                0.0,
                c_seq.as_mut(),
                1.0,
                a.as_ref(),
                b.as_ref(),
                Par::Seq,
                &mut ws,
            )
            .unwrap();
            gemm_into(
                0.0,
                c_auto.as_mut(),
                1.0,
                a.as_ref(),
                b.as_ref(),
                Par::Auto,
                &mut ws,
            )
            .unwrap();
            gemm_into(
                0.0,
                c_t4.as_mut(),
                1.0,
                a.as_ref(),
                b.as_ref(),
                Par::Threads(4),
                &mut ws,
            )
            .unwrap();
            for i in 0..m {
                for j in 0..n {
                    assert_eq!(c_seq[(i, j)].to_bits(), c_auto[(i, j)].to_bits());
                    assert_eq!(c_seq[(i, j)].to_bits(), c_t4[(i, j)].to_bits());
                }
            }
        }

        let mut s_seq = Mat::<f64>::zeros(m, m);
        let mut s_t4 = Mat::<f64>::zeros(m, m);
        syrk_into(0.0, s_seq.as_mut(), 1.0, a.as_ref(), Par::Seq, &mut ws).unwrap();
        syrk_into(
            0.0,
            s_t4.as_mut(),
            1.0,
            a.as_ref(),
            Par::Threads(4),
            &mut ws,
        )
        .unwrap();
        assert_bitwise_symmetric(s_t4.as_ref());
        for i in 0..m {
            for j in 0..m {
                assert_eq!(s_seq[(i, j)].to_bits(), s_t4[(i, j)].to_bits());
            }
        }

        let mut gw_seq = Mat::<f64>::zeros(k, k);
        let mut gw_t4 = Mat::<f64>::zeros(k, k);
        gram_xtwx_into(gw_seq.as_mut(), a.as_ref(), &w, Par::Seq, &mut ws).unwrap();
        gram_xtwx_into(gw_t4.as_mut(), a.as_ref(), &w, Par::Threads(4), &mut ws).unwrap();
        assert_bitwise_symmetric(gw_t4.as_ref());
        for i in 0..k {
            for j in 0..k {
                assert_eq!(gw_seq[(i, j)].to_bits(), gw_t4[(i, j)].to_bits());
            }
        }

        #[cfg(all(feature = "rayon", not(miri)))]
        {
            let big_a = Mat::from_fn(64, 8000, |i, j| ((i + j) % 17) as f64 * 0.01 - 0.08);
            let big_b = Mat::from_fn(8000, 64, |i, j| ((i * 3 + j) % 19) as f64 * 0.01 - 0.09);
            let mut out_seq = Mat::<f64>::zeros(64, 64);
            let mut out_auto = Mat::<f64>::zeros(64, 64);
            gemm_into(
                0.0,
                out_seq.as_mut(),
                1.0,
                big_a.as_ref(),
                big_b.as_ref(),
                Par::Seq,
                &mut ws,
            )
            .unwrap();
            gemm_into(
                0.0,
                out_auto.as_mut(),
                1.0,
                big_a.as_ref(),
                big_b.as_ref(),
                Par::Auto,
                &mut ws,
            )
            .unwrap();
            for i in 0..64 {
                for j in 0..64 {
                    assert_eq!(out_seq[(i, j)].to_bits(), out_auto[(i, j)].to_bits());
                }
            }
        }
    }

    #[test]
    fn gram_xtx_and_xtwx_row_major_tall_skinny_match_col_major_and_fail_closed() {
        let widths: &[usize] = if cfg!(miri) {
            &[5, 15, 16]
        } else {
            &[15, 16, 17, 31, 32, 33, 48, 63, 64, 65, 96, 128]
        };
        let k = if cfg!(miri) { 131 } else { 1_543 };
        let w: Vec<f64> = (0..k).map(|t| ((t * 7) % 19) as f64 / 9.0 - 1.0).collect();
        let mut ws = Workspace::new();

        for &p in widths {
            let stride = p + 5;
            let mut raw = vec![f64::NAN; k * stride];
            for t in 0..k {
                for j in 0..p {
                    raw[t * stride + j] = ((t * 13 + j * 29) % 97) as f64 / 53.0 - 0.9;
                }
            }
            let x_rm = MatRef::from_strided_slice(&raw, k, p, stride, 1).unwrap();
            let x_cm = x_rm.to_owned_mat();

            let mut ref_xtx = Mat::from_fn(p, p, |_, _| f64::NAN);
            let mut ref_xtwx = Mat::from_fn(p, p, |_, _| f64::NAN);
            super::syrk_scalar_into(
                0.0,
                ref_xtx.as_mut(),
                1.0,
                x_cm.as_ref().transpose(),
                Par::Seq,
                &mut ws,
            )
            .unwrap();
            super::gram_xtwx_scalar_into(ref_xtwx.as_mut(), x_cm.as_ref(), &w, Par::Seq, &mut ws)
                .unwrap();

            let tol = (k as f64) * f64::EPSILON * 8.0;
            for out_rm in [false, true] {
                let mut g_rm = if out_rm {
                    Mat::from_fn_row_major(p, p, |_, _| f64::NAN)
                } else {
                    Mat::from_fn(p, p, |_, _| f64::NAN)
                };
                let mut gw_rm = g_rm.clone();
                gram_xtx_into(g_rm.as_mut(), x_rm, Par::Seq, &mut ws).unwrap();
                gram_xtwx_into(gw_rm.as_mut(), x_rm, &w, Par::Seq, &mut ws).unwrap();
                assert_bitwise_symmetric(g_rm.as_ref());
                assert_bitwise_symmetric(gw_rm.as_ref());
                assert_mat_close(g_rm.as_ref(), ref_xtx.as_ref(), tol);
                assert_mat_close(gw_rm.as_ref(), ref_xtwx.as_ref(), tol);

                #[cfg(all(feature = "rayon", not(miri)))]
                for par in [Par::Auto, Par::Threads(2), Par::Threads(4)] {
                    let mut g_par = if out_rm {
                        Mat::from_fn_row_major(p, p, |_, _| f64::NAN)
                    } else {
                        Mat::from_fn(p, p, |_, _| f64::NAN)
                    };
                    let mut gw_par = g_par.clone();
                    gram_xtx_into(g_par.as_mut(), x_rm, par, &mut ws).unwrap();
                    gram_xtwx_into(gw_par.as_mut(), x_rm, &w, par, &mut ws).unwrap();
                    assert_bitwise_symmetric(g_par.as_ref());
                    assert_bitwise_symmetric(gw_par.as_ref());
                    for i in 0..p {
                        for j in 0..p {
                            assert_eq!(g_par[(i, j)].to_bits(), g_rm[(i, j)].to_bits());
                            assert_eq!(gw_par[(i, j)].to_bits(), gw_rm[(i, j)].to_bits());
                        }
                    }
                }
            }
        }

        // Fail-closed non-finite rejection on row-major tall input leaves `out` untouched.
        let p = 17;
        let mut bad = Mat::from_fn_row_major(k, p, |t, j| ((t + j) % 7) as f64 * 0.25);
        let mut out = Mat::from_fn(p, p, |i, j| (i * p + j) as f64 + 1.0);
        let saved = out.clone();
        for bad_val in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            bad[(k - 1, p - 1)] = bad_val;
            assert!(matches!(
                gram_xtx_into(out.as_mut(), bad.as_ref(), Par::Threads(4), &mut ws),
                Err(Error::NonFiniteInput { .. })
            ));
            assert_eq!(out, saved);
            assert!(matches!(
                gram_xtwx_into(out.as_mut(), bad.as_ref(), &w, Par::Threads(4), &mut ws),
                Err(Error::NonFiniteInput { .. })
            ));
            assert_eq!(out, saved);
        }
    }

    #[test]
    fn gram_xtx_with_frame_covers_gram_avx2_subshapes_determinism_and_undersized_rollback() {
        use super::{gram_xtx_into_with_frame, gram_xtx_workspace_bytes};

        let mut ws = Workspace::new();
        let (max_n, max_p) = if cfg!(miri) { (64, 19) } else { (1024, 128) };
        let sub_shapes: &[(usize, usize)] = if cfg!(miri) {
            &[(0, 0), (0, 5), (17, 19), (64, 16), (64, 19)]
        } else {
            &[(0, 0), (0, 5), (17, 19), (64, 64), (512, 64), (1024, 128)]
        };

        let pars: &[Par] = if cfg!(all(feature = "rayon", not(miri))) {
            &[Par::Seq, Par::Threads(2), Par::Threads(4)]
        } else {
            &[Par::Seq]
        };

        for &par in pars {
            let max_bytes = gram_xtx_workspace_bytes(max_n, max_p, par).unwrap();
            let mut frame_ws = Workspace::with_capacity_bytes(max_bytes).unwrap();
            for &(n, p) in sub_shapes {
                let x_cm = Mat::from_fn(n, p, |i, j| ((i * 7 + j * 13) % 31) as f64 * 0.0625 - 0.9);
                let x_rm = x_cm.to_row_major();
                for xv in [x_cm.as_ref(), x_rm.as_ref()] {
                    let mut got = Mat::from_fn(p, p, |_, _| f64::NAN);
                    let mut seq_ref = Mat::from_fn(p, p, |_, _| f64::NAN);
                    gram_xtx_into_with_frame(got.as_mut(), xv, par, frame_ws.scope()).unwrap();
                    gram_xtx_into(seq_ref.as_mut(), xv, Par::Seq, &mut ws).unwrap();
                    assert_bitwise_symmetric(got.as_ref());
                    for j in 0..p {
                        for i in 0..p {
                            assert_eq!(
                                got[(i, j)].to_bits(),
                                seq_ref[(i, j)].to_bits(),
                                "gram_xtx_into_with_frame parity mismatch n={n} p={p} par={par:?}"
                            );
                        }
                    }
                }
            }
        }

        // Non-destructive failure on genuinely under-sized frame leaves `out` untouched.
        let (un, up) = if cfg!(miri) { (24, 24) } else { (64, 64) };
        let x_u = Mat::from_fn(un, up, |i, j| ((i + j) % 13) as f64 * 0.1);
        let mut out_u = Mat::from_fn(up, up, |i, j| (i * up + j + 1) as f64);
        let saved_u = out_u.clone();
        let req = gram_xtx_workspace_bytes(un, up, Par::Seq).unwrap();
        assert!(req >= 64);
        let mut tiny_ws = Workspace::with_capacity_bytes(0).unwrap();
        assert!(matches!(
            gram_xtx_into_with_frame(out_u.as_mut(), x_u.as_ref(), Par::Seq, tiny_ws.scope()),
            Err(Error::AllocationFailed { .. })
        ));
        assert_eq!(out_u, saved_u);

        // Tight frame (`bytes - 64`) either succeeds cleanly via SYRK fallback or fails without
        // writing any entry of `out`.
        let mut tight_ws = Workspace::with_capacity_bytes(req - 64).unwrap();
        let res =
            gram_xtx_into_with_frame(out_u.as_mut(), x_u.as_ref(), Par::Seq, tight_ws.scope());
        if res.is_err() {
            assert!(matches!(res, Err(Error::AllocationFailed { .. })));
            assert_eq!(out_u, saved_u);
        } else {
            assert_bitwise_symmetric(out_u.as_ref());
        }
    }
}
