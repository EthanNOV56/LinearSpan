//! Fixed binary-tree Tall-Skinny Householder QR (`TSQR`) and blocked triangular-pentagonal
//! Householder QR merge primitives (`dtpqrt` / `dtpmqrt`).
//!
//! # Mathematical Structure
//!
//! 1. **Fixed-tree TSQR (`m >> n`):** Partitions an $m \times n$ tall-skinny matrix into a
//!    deterministic power-of-two count $L$ of 8-row-aligned row panels determined solely by
//!    $(m, n)$ (independent of thread count `par`). Each leaf panel $A_b$ ($m_b \times n$) is
//!    factored in L2-resident cache into $(V_b^{\text{leaf}}, T_b^{\text{leaf}}, R_b^{(0)})$, and
//!    the $L$ upper-triangular $n \times n$ factors are reduced bottom-up through a fixed binary
//!    tree of $L - 1$ structured `dtpqrt` merges $(W_{\text{node}}, T_{\text{node}})$. Because
//!    neither leaf boundaries, per-column power-of-two shifts, nor tree topology depend on the
//!    worker count, `Par::Seq`, `Par::Threads(2)`, `Par::Threads(4)`, and `Par::Auto` yield
//!    `0`-ULP bitwise identical factors and orthogonal actions $Q = Q_{\text{leaves}} Q_{\text{tree}}$.
//! 2. **Blocked triangular-pentagonal QR merge (`dtpqrt` / `dtpmqrt`):** Combines an $n \times n$
//!    upper-triangular factor $R_{\text{top}}$ with either a second $n \times n$ upper-triangular
//!    factor $R_{\text{bot}}$ ([`super::merge_triangular_qr_into`]) or a dense $m \times n$ row
//!    panel ([`super::update_triangular_qr_panel_in_place`]) using compact-WY block reflectors
//!    $V = \begin{bmatrix} I_k \\ W \end{bmatrix}$ and BLAS-3 trailing updates.

use core::ops::Range;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};

use linearspan_blas::blas1::{ordered_dot, with_fma};
use linearspan_blas::blas2::gemv_panel_into;
use linearspan_blas::blas3::{gemm_into_with_frame, gemm_workspace_bytes};
use linearspan_blas::{axpy, transpose_tile_col_to_row};
use linearspan_core::{
    Error, Mat, MatMut, MatRef, Par, Result, Workspace, WorkspaceFrame, execute_chunks,
    validate_finite_mat_named,
};

use super::tpqrt::{
    TPQRT_NB, tpmqrt_apply_rows_in_place, tpmqrt_scratch_bytes, tpqrt_panel_scratch_bytes,
    tpqrt_tri_tri_full_t,
};
use super::unpivoted::{APPLY_STACK_ROWS, column_pow2_shift, copy_input, factor_unpivoted_panel};
use crate::reuse::{resize, resize_mat};
use crate::{ilog2_floor_pos, pow2_f64, scale_by_pow2_exp};

/// Maximum column count `n` eligible for fixed-tree TSQR inside [`super::UnpivotedQr`].
pub(super) const TSQR_MAX_COLS: usize = 128;

/// Minimum row count `m` for automatic TSQR dispatch.
#[cfg(not(miri))]
const TSQR_MIN_ROWS: usize = 2_048;
#[cfg(miri)]
const TSQR_MIN_ROWS: usize = 128;

/// Target L2-resident `f64` element count per TSQR leaf (`40,960 * 8 = 320 KiB`).
const TSQR_LEAF_TARGET_ELEMS: usize = 40_960;

/// Compact-WY block width inside TSQR leaves (`<= 16` keeps stack staging tiny and L1-hot).
pub(super) const TSQR_LEAF_NB: usize = 16;

/// Maximum worker frames split concurrently across TSQR leaf chunks.
const MAX_TSQR_WORKERS: usize = 32;

/// Nonnegative binary64 magnitude bit bounds `[2^-400, 2^401)` within which every entry is finite
/// and `column_pow2_shift(min_exp, max_exp)` is identically `0`.
pub(super) const UNSHIFTED_LO_BITS: u64 = pow2_f64(-400).to_bits();
pub(super) const UNSHIFTED_HI_EXCL_BITS: u64 = pow2_f64(401).to_bits();

/// Stored internal tree factors for a fixed binary-tree TSQR decomposition.
#[derive(Debug, Clone, Default)]
pub(super) struct TsqrFactors {
    /// `0` when standard flat QR was used; power-of-two leaf count `L >= 4` when TSQR was used.
    pub(super) num_leaves: usize,
    /// `(L - 1)` internal tree merge nodes `(top_row, bot_row)` in bottom-up level order.
    pub(super) nodes: Vec<(usize, usize)>,
    /// `n x ((L - 1) * n)` column-major upper-triangular merge reflectors `W_node`.
    pub(super) tree_w: Mat<f64>,
    /// `n x ((L - 1) * n)` column-major upper-triangular compact-WY factors `T_node`.
    pub(super) tree_t: Mat<f64>,
}

/// Borrowed TSQR factor view passed to orthogonal `Q` and `Q^T` application kernels.
#[derive(Clone, Copy)]
pub(super) struct TsqrView<'a> {
    pub(super) m: usize,
    pub(super) n: usize,
    pub(super) qr_mat: &'a Mat<f64>,
    pub(super) t_factors: &'a Mat<f64>,
    pub(super) tsqr: &'a TsqrFactors,
}

struct MinMaxJob<'a> {
    b_start: usize,
    b_end: usize,
    qr_chunk: &'a mut [f64],
    min_chunk: &'a mut [f64],
    max_chunk: &'a mut [f64],
}

struct LeafFactorJob<'a, 'ws> {
    b_start: usize,
    b_end: usize,
    qr_chunk: &'a mut [f64],
    t_chunk: MatMut<'a, f64>,
    r_chunk: &'a mut [f64],
    w_frame: WorkspaceFrame<'ws>,
}

#[inline]
fn tsqr_workers(par: Par, num_leaves: usize) -> usize {
    par.partition_budget()
        .min(num_leaves)
        .clamp(1, MAX_TSQR_WORKERS)
}

/// Return the deterministic power-of-two TSQR leaf count `L >= 4` for an `m x n` matrix, or `0`
/// when standard blocked compact-WY QR should run instead.
#[inline]
pub(super) fn tsqr_leaf_count(m: usize, n: usize) -> usize {
    if n == 0
        || n > TSQR_MAX_COLS
        || m < TSQR_MIN_ROWS
        || m < 8_usize.saturating_mul(n)
        || m.saturating_mul(n) < 65_536
    {
        return 0;
    }
    let min_leaf_rows = (4 * n).max(64);
    if m < 4 * min_leaf_rows {
        return 0;
    }
    let target_rows = (TSQR_LEAF_TARGET_ELEMS / n).max(min_leaf_rows);
    let max_leaves = (m / min_leaf_rows).min(512);
    let raw = m.div_ceil(target_rows).clamp(4, max_leaves);
    let pow2 = raw.next_power_of_two();
    if pow2 <= max_leaves { pow2 } else { pow2 / 2 }
}

/// Deterministic 8-row-aligned row partition `start..end` for leaf `b` of `num_leaves`.
///
/// Aligning `start` (and `end - start` for leaves `0..num_leaves - 1`) to multiples of `8` rows
/// guarantees that `start * n * 8` bytes and every column offset inside leaves `0..num_leaves - 1`
/// fall on 64-byte cache-line boundaries for arbitrary (including odd) `n`.
#[inline]
pub(super) fn leaf_row_range(m: usize, num_leaves: usize, b: usize) -> Range<usize> {
    let blocks8 = m / 8;
    if blocks8 >= num_leaves {
        let base = blocks8 / num_leaves;
        let rem = blocks8 % num_leaves;
        let start = (b * base + b.min(rem)) * 8;
        let end = if b + 1 == num_leaves {
            m
        } else {
            ((b + 1) * base + (b + 1).min(rem)) * 8
        };
        start..end
    } else {
        let base = m / num_leaves;
        let rem = m % num_leaves;
        let start = b * base + b.min(rem);
        let len = base + usize::from(b < rem);
        start..(start + len)
    }
}

#[inline]
fn max_leaf_rows(m: usize, num_leaves: usize) -> usize {
    let r_first = leaf_row_range(m, num_leaves, 0).len();
    let r_last = leaf_row_range(m, num_leaves, num_leaves - 1).len();
    r_first.max(r_last)
}

#[inline]
fn leaf_worker_scratch_bytes(max_m_b: usize, n: usize) -> Result<usize> {
    let leaf_nb = n.min(TSQR_LEAF_NB);
    if n <= leaf_nb || leaf_nb == 0 {
        return Ok(0);
    }
    let overflow = || Error::AllocationFailed {
        bytes: usize::MAX,
        align: 64,
    };
    let mut max_step = 0_usize;
    for b0 in (0..n).step_by(leaf_nb) {
        let kb = (n - b0).min(leaf_nb);
        let b1 = b0 + kb;
        if b1 < n {
            let trail = n - b1;
            let rows = max_m_b - b0;
            let w_bytes = Workspace::bytes_for::<f64>(kb.saturating_mul(trail))?;
            let gemm1 = gemm_workspace_bytes(kb, trail, rows - kb, Par::Seq)?;
            let gemm2 = gemm_workspace_bytes(rows - kb, trail, kb, Par::Seq)?;
            let step = w_bytes
                .checked_mul(2)
                .and_then(|b| b.checked_add(gemm1.max(gemm2)))
                .ok_or_else(overflow)?;
            max_step = max_step.max(step);
        }
    }
    Ok(max_step)
}

/// Workspace byte budget required by [`compute_tsqr`] across both ordinary and extreme-scale paths.
pub(super) fn tsqr_factor_workspace_bytes(
    m: usize,
    n: usize,
    num_leaves: usize,
    par: Par,
) -> Result<usize> {
    let overflow = || Error::AllocationFailed {
        bytes: usize::MAX,
        align: 64,
    };
    let nn = n.checked_mul(n).ok_or_else(overflow)?;
    let leaf_r_elems = num_leaves.checked_mul(nn).ok_or_else(overflow)?;
    let leaf_r_bytes = Workspace::bytes_for::<f64>(leaf_r_elems)?;

    let workers = tsqr_workers(par, num_leaves);
    let per_worker = leaf_worker_scratch_bytes(max_leaf_rows(m, num_leaves), n)?;
    let worker_bytes = per_worker.checked_mul(workers).ok_or_else(overflow)?;

    // Extreme-scale min/max scan uses `2 * num_leaves * n` f64s before leaf factorization.
    let minmax_elems = num_leaves
        .checked_mul(n)
        .and_then(|v| v.checked_mul(2))
        .ok_or_else(overflow)?;
    let minmax_bytes = Workspace::bytes_for::<f64>(minmax_elems)?;

    // Tree merge uses `tpqrt_panel_scratch_bytes(n, n, TPQRT_NB)` sequentially after workers end.
    let tree_merge_bytes = tpqrt_panel_scratch_bytes(n, n, TPQRT_NB.min(n))?;

    let phase_leaf = leaf_r_bytes
        .checked_add(worker_bytes.max(tree_merge_bytes))
        .ok_or_else(overflow)?;
    Ok(phase_leaf.max(minmax_bytes))
}

/// Build the `k x k` upper-triangular compact-WY factor `T` for a contiguous column-major panel
/// (`k <= TSQR_LEAF_NB`) using fixed stack scratch (`0` [`Workspace`] bytes).
fn build_col_major_t_small(
    v: MatRef<'_, f64>,
    taus: &[f64],
    mut t_out: MatMut<'_, f64>,
) -> Result<()> {
    let k = taus.len();
    let m = v.nrows();
    let (v_flat, v_stride) = v
        .try_strided_col_major()
        .ok_or_else(|| Error::InvalidInput {
            detail: "internal TSQR leaf panel is not column-major".to_owned(),
        })?;
    let mut z_buf = [0.0_f64; TSQR_LEAF_NB];

    for (j, &tau_j) in taus.iter().enumerate() {
        for i in (j + 1)..k {
            t_out[(i, j)] = 0.0;
        }
        t_out[(j, j)] = tau_j;
        if j == 0 {
            continue;
        }
        if tau_j == 0.0 {
            for r in 0..j {
                t_out[(r, j)] = 0.0;
            }
            continue;
        }

        let z = &mut z_buf[..j];
        for (r, zr) in z.iter_mut().enumerate() {
            *zr = -tau_j * v_flat[r * v_stride + j];
        }
        let tail_len = m - j - 1;
        if tail_len > 0 {
            let v_bot_left = v.submatrix(j + 1, 0, tail_len, j)?;
            let v_tail = &v_flat[j * v_stride + j + 1..j * v_stride + m];
            gemv_panel_into(1.0, z, -tau_j, v_bot_left.transpose(), v_tail)?;
        }

        with_fma(
            #[inline(always)]
            || {
                for r in 0..j {
                    let mut sum = 0.0_f64;
                    for (c, &zc) in z.iter().enumerate().skip(r) {
                        sum = t_out[(r, c)].mul_add(zc, sum);
                    }
                    t_out[(r, j)] = sum;
                }
            },
        );
    }
    Ok(())
}

/// Apply `(I - V T^T V^T)` from the left to column-major `c` using a scoped [`WorkspaceFrame`].
fn apply_wy_transpose_with_frame(
    v: MatRef<'_, f64>,
    t: MatRef<'_, f64>,
    mut c: MatMut<'_, f64>,
    frame: WorkspaceFrame<'_>,
) -> Result<()> {
    let k = t.nrows();
    let n = c.ncols();
    if k == 0 || n == 0 {
        return Ok(());
    }
    let tail_rows = v.nrows() - k;
    let w_elems = k * n;
    let (w, rest) = frame.try_alloc::<f64>(w_elems)?;
    let (packed, mut gemm_frame) = rest.try_alloc::<f64>(w_elems)?;

    transpose_tile_col_to_row(
        c.as_ref().subrows(0, k)?,
        MatMut::from_row_major_slice_mut(w, k, n)?,
    )?;
    with_fma(
        #[inline(always)]
        || {
            for r in 0..k {
                let (head, tail) = w.split_at_mut((r + 1) * n);
                let dst = &mut head[r * n..];
                for i in 0..(k - 1 - r) {
                    let coeff = v[(r + 1 + i, r)];
                    let src = &tail[i * n..(i + 1) * n];
                    for (d, &s) in dst.iter_mut().zip(src.iter()) {
                        *d = coeff.mul_add(s, *d);
                    }
                }
            }
        },
    );

    if tail_rows > 0 {
        transpose_tile_col_to_row(
            MatRef::from_col_major_slice(w, n, k)?,
            MatMut::from_row_major_slice_mut(packed, n, k)?,
        )?;
        gemm_into_with_frame(
            1.0,
            MatMut::from_col_major_slice_mut(packed, k, n)?,
            1.0,
            v.subrows(k, tail_rows)?.transpose(),
            c.as_ref().subrows(k, tail_rows)?,
            Par::Seq,
            gemm_frame.reborrow(),
        )?;
        transpose_tile_col_to_row(
            MatRef::from_col_major_slice(packed, k, n)?,
            MatMut::from_row_major_slice_mut(w, k, n)?,
        )?;
    }

    let tmp = &mut packed[..n];
    with_fma(
        #[inline(always)]
        || {
            for r in (0..k).rev() {
                tmp.fill(0.0);
                for p in 0..=r {
                    let coeff = t[(p, r)];
                    let src = &w[p * n..(p + 1) * n];
                    for (d, &s) in tmp.iter_mut().zip(src.iter()) {
                        *d = coeff.mul_add(s, *d);
                    }
                }
                w[r * n..(r + 1) * n].copy_from_slice(tmp);
            }
        },
    );

    if tail_rows > 0 {
        gemm_into_with_frame(
            1.0,
            c.reborrow_mut().subrows_mut(k, tail_rows)?,
            -1.0,
            v.subrows(k, tail_rows)?,
            MatRef::from_row_major_slice(w, k, n)?,
            Par::Seq,
            gemm_frame.reborrow(),
        )?;
    }

    with_fma(
        #[inline(always)]
        || {
            for r in (0..k).rev() {
                let (head, tail) = w.split_at_mut(r * n);
                let dst = &mut tail[..n];
                for p in 0..r {
                    let coeff = v[(r, p)];
                    let src = &head[p * n..(p + 1) * n];
                    for (d, &s) in dst.iter_mut().zip(src.iter()) {
                        *d = coeff.mul_add(s, *d);
                    }
                }
            }
        },
    );

    transpose_tile_col_to_row(
        MatRef::from_col_major_slice(w, n, k)?,
        MatMut::from_row_major_slice_mut(packed, n, k)?,
    )?;
    for (j, src) in packed.chunks_exact(k).enumerate() {
        let dst = c
            .col_slice_mut(0, j, k)
            .ok_or_else(|| Error::InvalidInput {
                detail: "internal TSQR trailing column is not contiguous".to_owned(),
            })?;
        for (out, &sum) in dst.iter_mut().zip(src.iter()) {
            *out -= sum;
        }
    }
    Ok(())
}

/// Factor one contiguous `m_b x n` column-major TSQR leaf panel in place, populate `leaf_t`
/// (`leaf_nb x n`), and write its clean `n x n` upper-triangular factor into `leaf_r_out`.
fn factor_tsqr_leaf(
    leaf_qr: &mut [f64],
    m_b: usize,
    n: usize,
    mut leaf_t: MatMut<'_, f64>,
    leaf_r_out: &mut [f64],
    mut frame: WorkspaceFrame<'_>,
) -> Result<()> {
    let leaf_nb = leaf_t.nrows();
    let mut taus_buf = [0.0_f64; TSQR_MAX_COLS];
    let taus = &mut taus_buf[..n];
    {
        let mut leaf_mat = MatMut::from_col_major_slice_mut(leaf_qr, m_b, n)?;
        let mut b0 = 0_usize;
        while b0 < n {
            let kb = (n - b0).min(leaf_nb);
            let b1 = b0 + kb;
            let sub = leaf_mat
                .reborrow_mut()
                .submatrix_mut(b0, b0, m_b - b0, n - b0)?;
            let (mut panel, mut trailing) = sub.split_at_col_mut(kb)?;
            factor_unpivoted_panel(panel.reborrow_mut(), &mut taus[b0..b1], Par::Seq)?;
            let mut t_blk = leaf_t.reborrow_mut().submatrix_mut(0, b0, kb, kb)?;
            build_col_major_t_small(panel.as_ref(), &taus[b0..b1], t_blk.reborrow_mut())?;
            if b1 < n {
                apply_wy_transpose_with_frame(
                    panel.as_ref(),
                    t_blk.as_ref(),
                    trailing.reborrow_mut(),
                    frame.reborrow(),
                )?;
            }
            b0 = b1;
        }
    }

    leaf_r_out.fill(0.0);
    for j in 0..n {
        leaf_r_out[j * n..j * n + j + 1].copy_from_slice(&leaf_qr[j * m_b..j * m_b + j + 1]);
    }
    Ok(())
}

/// Copy `a[r0..r1, 0..n]` into column-major `leaf_qr` (`m_b x n`), checking whether every entry is
/// either `0.0` or inside `[2^-400, 2^401)` and returning `(all_unshifted, col_nonzero_mask)`.
fn copy_leaf_and_check_unshifted(
    a: MatRef<'_, f64>,
    r0: usize,
    m_b: usize,
    leaf_qr: &mut [f64],
) -> Result<(bool, u128)> {
    let n = a.ncols();
    let mut nz_mask = 0_u128;
    let mut all_in_window = true;

    if let Some((src, cs)) = a.try_strided_col_major() {
        for (j, dst_col) in leaf_qr.chunks_exact_mut(m_b).enumerate() {
            let src_col = &src[j * cs + r0..j * cs + r0 + m_b];
            let mut col_nz = 0_u64;
            for (d, &v) in dst_col.iter_mut().zip(src_col.iter()) {
                *d = v;
                let bits = v.to_bits() & 0x7fff_ffff_ffff_ffff;
                col_nz |= bits;
                if bits != 0 && !(UNSHIFTED_LO_BITS..UNSHIFTED_HI_EXCL_BITS).contains(&bits) {
                    all_in_window = false;
                }
            }
            if col_nz != 0 {
                nz_mask |= 1_u128 << j;
            }
        }
        return Ok((all_in_window, nz_mask));
    }

    let sub = a.subrows(r0, m_b)?;
    let dst_mat = MatMut::from_col_major_slice_mut(leaf_qr, m_b, n)?;
    copy_input(sub, dst_mat)?;
    for (j, dst_col) in leaf_qr.chunks_exact(m_b).enumerate() {
        let mut col_nz = 0_u64;
        for &v in dst_col {
            let bits = v.to_bits() & 0x7fff_ffff_ffff_ffff;
            col_nz |= bits;
            if bits != 0 && !(UNSHIFTED_LO_BITS..UNSHIFTED_HI_EXCL_BITS).contains(&bits) {
                all_in_window = false;
            }
        }
        if col_nz != 0 {
            nz_mask |= 1_u128 << j;
        }
    }
    Ok((all_in_window, nz_mask))
}

/// Populate the deterministic bottom-up level-order `(top_row, bot_row)` node table for `L` leaves.
fn fill_tree_topology(m: usize, num_leaves: usize, nodes: &mut [(usize, usize)]) {
    let mut active = [0_usize; 512];
    for (b, slot) in active[..num_leaves].iter_mut().enumerate() {
        *slot = leaf_row_range(m, num_leaves, b).start;
    }
    let mut cur = num_leaves;
    let mut node_idx = 0_usize;
    while cur > 1 {
        let pairs = cur / 2;
        for p in 0..pairs {
            let top = active[2 * p];
            let bot = active[2 * p + 1];
            nodes[node_idx] = (top, bot);
            active[p] = top;
            node_idx += 1;
        }
        cur = pairs;
    }
}

/// Cold fallback for TSQR when any entry of `a` lies outside `[2^-400, 2^401)` or is non-finite.
#[cold]
fn compute_tsqr_extreme_fallback(
    a: MatRef<'_, f64>,
    num_leaves: usize,
    par: Par,
    qr_flat: &mut [f64],
    col_shifts: &mut [i32],
    col_nonzero: &mut [bool],
    ws: &mut Workspace,
) -> Result<bool> {
    validate_finite_mat_named("a", a)?;
    let (m, n) = a.shape();

    let minmax_elems = num_leaves * n * 2;
    {
        let frame = ws.try_scope(Workspace::bytes_for::<f64>(minmax_elems)?)?;
        let (minmax_buf, _) = frame.try_alloc::<f64>(minmax_elems)?;
        let (mins_all, maxs_all) = minmax_buf.split_at_mut(num_leaves * n);
        mins_all.fill(f64::INFINITY);
        maxs_all.fill(0.0);

        let workers = tsqr_workers(par, num_leaves);
        if workers <= 1 {
            for b in 0..num_leaves {
                let r = leaf_row_range(m, num_leaves, b);
                let m_b = r.len();
                let leaf_qr = &mut qr_flat[r.start * n..r.end * n];
                copy_input(
                    a.subrows(r.start, m_b)?,
                    MatMut::from_col_major_slice_mut(leaf_qr, m_b, n)?,
                )?;
                let b_min = &mut mins_all[b * n..(b + 1) * n];
                let b_max = &mut maxs_all[b * n..(b + 1) * n];
                for (j, col) in leaf_qr.chunks_exact(m_b).enumerate() {
                    let mut lo = f64::INFINITY;
                    let mut hi = 0.0_f64;
                    for &v in col {
                        let av = v.abs();
                        if av != 0.0 {
                            lo = lo.min(av);
                            hi = hi.max(av);
                        }
                    }
                    b_min[j] = lo;
                    b_max[j] = hi;
                }
            }
        } else {
            let mut qr_rem: &mut [f64] = &mut *qr_flat;
            let mut min_rem: &mut [f64] = &mut *mins_all;
            let mut max_rem: &mut [f64] = &mut *maxs_all;
            let err = Mutex::new(Ok(()));
            {
                let mut jobs: [Mutex<Option<MinMaxJob<'_>>>; MAX_TSQR_WORKERS] =
                    [const { Mutex::new(None) }; MAX_TSQR_WORKERS];
                let base = num_leaves / workers;
                let rem = num_leaves % workers;
                for (w_idx, slot) in jobs.iter_mut().enumerate().take(workers) {
                    let b_start = w_idx * base + w_idx.min(rem);
                    let b_cnt = base + usize::from(w_idx < rem);
                    let b_end = b_start + b_cnt;
                    let row_start = leaf_row_range(m, num_leaves, b_start).start;
                    let row_end = leaf_row_range(m, num_leaves, b_end - 1).end;
                    let qr_len = (row_end - row_start) * n;
                    let (qr_chunk, qr_rest) = qr_rem.split_at_mut(qr_len);
                    let (min_chunk, min_rest) = min_rem.split_at_mut(b_cnt * n);
                    let (max_chunk, max_rest) = max_rem.split_at_mut(b_cnt * n);
                    qr_rem = qr_rest;
                    min_rem = min_rest;
                    max_rem = max_rest;
                    *slot.get_mut().unwrap_or_else(|e| e.into_inner()) = Some(MinMaxJob {
                        b_start,
                        b_end,
                        qr_chunk,
                        min_chunk,
                        max_chunk,
                    });
                }
                execute_chunks(par, workers, 1, |w_start, w_end| {
                    for job in &jobs[w_start..w_end] {
                        if let Some(MinMaxJob {
                            b_start,
                            b_end,
                            qr_chunk,
                            min_chunk,
                            max_chunk,
                        }) = job.lock().unwrap_or_else(|e| e.into_inner()).take()
                        {
                            let base_row = leaf_row_range(m, num_leaves, b_start).start;
                            for b in b_start..b_end {
                                let r = leaf_row_range(m, num_leaves, b);
                                let m_b = r.len();
                                let local_off = (r.start - base_row) * n;
                                let leaf_qr = &mut qr_chunk[local_off..local_off + m_b * n];
                                let res = a.subrows(r.start, m_b).and_then(|sub| {
                                    MatMut::from_col_major_slice_mut(leaf_qr, m_b, n)
                                        .and_then(|dst| copy_input(sub, dst))
                                });
                                if let Err(e) = res {
                                    *err.lock().unwrap_or_else(|p| p.into_inner()) = Err(e);
                                    return;
                                }
                                let loc_b = b - b_start;
                                let b_min = &mut min_chunk[loc_b * n..(loc_b + 1) * n];
                                let b_max = &mut max_chunk[loc_b * n..(loc_b + 1) * n];
                                for (j, col) in leaf_qr.chunks_exact(m_b).enumerate() {
                                    let mut lo = f64::INFINITY;
                                    let mut hi = 0.0_f64;
                                    for &v in col {
                                        let av = v.abs();
                                        if av != 0.0 {
                                            lo = lo.min(av);
                                            hi = hi.max(av);
                                        }
                                    }
                                    b_min[j] = lo;
                                    b_max[j] = hi;
                                }
                            }
                        }
                    }
                });
            }
            err.into_inner().unwrap_or_else(|e| e.into_inner())?;
        }

        let mut any_nonzero = false;
        for j in 0..n {
            let mut min_abs = f64::INFINITY;
            let mut max_abs = 0.0_f64;
            for b in 0..num_leaves {
                min_abs = min_abs.min(mins_all[b * n + j]);
                max_abs = max_abs.max(maxs_all[b * n + j]);
            }
            if max_abs == 0.0 {
                col_nonzero[j] = false;
                col_shifts[j] = 0;
            } else {
                any_nonzero = true;
                col_nonzero[j] = true;
                col_shifts[j] =
                    column_pow2_shift(ilog2_floor_pos(min_abs), ilog2_floor_pos(max_abs));
            }
        }
        if !any_nonzero {
            return Ok(false);
        }
    }

    // Apply per-column power-of-two shifts to the already-copied leaf panels.
    if col_shifts.iter().any(|&s| s != 0) {
        for b in 0..num_leaves {
            let r = leaf_row_range(m, num_leaves, b);
            let m_b = r.len();
            let leaf_qr = &mut qr_flat[r.start * n..r.end * n];
            for (j, col) in leaf_qr.chunks_exact_mut(m_b).enumerate() {
                let shift = col_shifts[j];
                if shift != 0 {
                    if (-1022..=1023).contains(&shift) {
                        let mult = pow2_f64(shift);
                        for v in col.iter_mut() {
                            *v *= mult;
                        }
                    } else {
                        for v in col.iter_mut() {
                            *v = scale_by_pow2_exp(*v, shift);
                        }
                    }
                }
            }
        }
    }
    Ok(true)
}

/// Factor pre-copied (and already shifted) TSQR leaves across `par` workers into `leaf_r_all`.
fn factor_precopied_leaves(
    shape: (usize, usize, usize),
    par: Par,
    qr_flat: &mut [f64],
    mut t_factors: MatMut<'_, f64>,
    leaf_r_all: &mut [f64],
    mut worker_frame: WorkspaceFrame<'_>,
    per_worker_bytes: usize,
) -> Result<()> {
    let (m, n, num_leaves) = shape;
    let nn = n * n;
    let workers = tsqr_workers(par, num_leaves);
    if workers <= 1 {
        for b in 0..num_leaves {
            let r = leaf_row_range(m, num_leaves, b);
            let m_b = r.len();
            let leaf_qr = &mut qr_flat[r.start * n..r.end * n];
            let leaf_t = t_factors.reborrow_mut().subcols_mut(b * n, n)?;
            let leaf_r = &mut leaf_r_all[b * nn..(b + 1) * nn];
            factor_tsqr_leaf(leaf_qr, m_b, n, leaf_t, leaf_r, worker_frame.reborrow())?;
        }
        return Ok(());
    }

    let mut jobs: [Mutex<Option<LeafFactorJob<'_, '_>>>; MAX_TSQR_WORKERS] =
        [const { Mutex::new(None) }; MAX_TSQR_WORKERS];
    let base = num_leaves / workers;
    let rem = num_leaves % workers;
    let mut qr_rem = qr_flat;
    let mut r_rem = leaf_r_all;
    for (w_idx, slot) in jobs.iter_mut().enumerate().take(workers) {
        let b_start = w_idx * base + w_idx.min(rem);
        let b_cnt = base + usize::from(w_idx < rem);
        let b_end = b_start + b_cnt;
        let row_start = leaf_row_range(m, num_leaves, b_start).start;
        let row_end = leaf_row_range(m, num_leaves, b_end - 1).end;
        let (qr_chunk, qr_rest) = qr_rem.split_at_mut((row_end - row_start) * n);
        let (t_chunk, t_rest) = t_factors.split_at_col_mut(b_cnt * n)?;
        let (r_chunk, r_rest) = r_rem.split_at_mut(b_cnt * nn);
        let (w_frame, f_rest) = worker_frame.try_split_bytes(per_worker_bytes)?;
        qr_rem = qr_rest;
        t_factors = t_rest;
        r_rem = r_rest;
        worker_frame = f_rest;
        *slot.get_mut().unwrap_or_else(|e| e.into_inner()) = Some(LeafFactorJob {
            b_start,
            b_end,
            qr_chunk,
            t_chunk,
            r_chunk,
            w_frame,
        });
    }

    let err = Mutex::new(Ok(()));
    execute_chunks(par, workers, 1, |w_start, w_end| {
        for job in &jobs[w_start..w_end] {
            if let Some(LeafFactorJob {
                b_start,
                b_end,
                qr_chunk,
                mut t_chunk,
                r_chunk,
                mut w_frame,
            }) = job.lock().unwrap_or_else(|e| e.into_inner()).take()
            {
                let base_row = leaf_row_range(m, num_leaves, b_start).start;
                for b in b_start..b_end {
                    let loc_b = b - b_start;
                    let r = leaf_row_range(m, num_leaves, b);
                    let m_b = r.len();
                    let local_off = (r.start - base_row) * n;
                    let leaf_qr = &mut qr_chunk[local_off..local_off + m_b * n];
                    let res = t_chunk
                        .reborrow_mut()
                        .subcols_mut(loc_b * n, n)
                        .and_then(|leaf_t| {
                            factor_tsqr_leaf(
                                leaf_qr,
                                m_b,
                                n,
                                leaf_t,
                                &mut r_chunk[loc_b * nn..(loc_b + 1) * nn],
                                w_frame.reborrow(),
                            )
                        });
                    if let Err(e) = res {
                        *err.lock().unwrap_or_else(|p| p.into_inner()) = Err(e);
                        return;
                    }
                }
            }
        }
    });
    err.into_inner().unwrap_or_else(|e| e.into_inner())
}

/// Execute fixed binary-tree TSQR for an `m x n` (`m >> n`) matrix into pre-sized [`super::UnpivotedQr`]
/// buffers with `0`-ULP `1T == 2T == 4T` determinism and `0` heap allocations after warm-up.
#[allow(
    clippy::too_many_arguments,
    reason = "Internal TSQR driver operates directly on UnpivotedQrBuffer's pre-allocated storage fields."
)]
pub(super) fn compute_tsqr(
    a: MatRef<'_, f64>,
    num_leaves: usize,
    par: Par,
    qr_mat: &mut Mat<f64>,
    r_mat: &mut Mat<f64>,
    t_factors: &mut Mat<f64>,
    r_diag_abs: &mut Vec<f64>,
    tsqr: &mut TsqrFactors,
    col_shifts: &mut Vec<i32>,
    col_nonzero: &mut Vec<bool>,
    ws: &mut Workspace,
    reusable: bool,
) -> Result<()> {
    let (m, n) = a.shape();
    let leaf_nb = n.min(TSQR_LEAF_NB);
    let num_nodes = num_leaves - 1;

    let total_ws_bytes = tsqr_factor_workspace_bytes(m, n, num_leaves, par)?;
    if reusable {
        ws.preallocate(total_ws_bytes)?;
    }

    resize_mat(qr_mat, m, n)?;
    resize_mat(r_mat, n, n)?;
    resize_mat(t_factors, leaf_nb, num_leaves * n)?;
    resize(r_diag_abs, n, 0.0)?;
    tsqr.num_leaves = num_leaves;
    resize(&mut tsqr.nodes, num_nodes, (0, 0))?;
    resize_mat(&mut tsqr.tree_w, n, num_nodes * n)?;
    resize_mat(&mut tsqr.tree_t, n, num_nodes * n)?;
    resize(col_shifts, n, 0)?;
    resize(col_nonzero, n, false)?;

    fill_tree_topology(m, num_leaves, &mut tsqr.nodes);

    let qr_flat = qr_mat
        .try_as_col_major_slice_mut()
        .ok_or_else(|| Error::InvalidInput {
            detail: "internal TSQR working matrix is not column-major".to_owned(),
        })?;

    let nn = n * n;
    let per_worker_bytes = leaf_worker_scratch_bytes(max_leaf_rows(m, num_leaves), n)?;
    let workers = tsqr_workers(par, num_leaves);

    // Optimistic single-pass L2-resident copy + unshifted window screen + leaf QR factorization,
    // keeping `(leaf_r_all, rest_frame)` live through the binary tree reduction whenever every
    // entry lies inside the ordinary `[2^-400, 2^401)` unshifted window.
    let needs_fallback = AtomicBool::new(false);
    let mut nz_union = 0_u128;

    {
        let frame = ws.try_scope(total_ws_bytes)?;
        let (leaf_r_all, mut rest_frame) = frame.try_alloc::<f64>(num_leaves * nn)?;

        if workers <= 1 {
            for b in 0..num_leaves {
                let r = leaf_row_range(m, num_leaves, b);
                let m_b = r.len();
                let leaf_qr = &mut qr_flat[r.start * n..r.end * n];
                let (in_win, mask) = copy_leaf_and_check_unshifted(a, r.start, m_b, leaf_qr)?;
                if !in_win {
                    needs_fallback.store(true, Ordering::Relaxed);
                    break;
                }
                nz_union |= mask;
                let leaf_t = t_factors.as_mut().subcols_mut(b * n, n)?;
                let leaf_r = &mut leaf_r_all[b * nn..(b + 1) * nn];
                factor_tsqr_leaf(leaf_qr, m_b, n, leaf_t, leaf_r, rest_frame.reborrow())?;
            }
        } else {
            let worker_frame = rest_frame.reborrow();
            let mut jobs: [Mutex<Option<LeafFactorJob<'_, '_>>>; MAX_TSQR_WORKERS] =
                [const { Mutex::new(None) }; MAX_TSQR_WORKERS];
            let mut masks = [0_u128; MAX_TSQR_WORKERS];
            let base = num_leaves / workers;
            let rem = num_leaves % workers;
            let mut qr_rem: &mut [f64] = &mut *qr_flat;
            let mut t_rem = t_factors.as_mut();
            let mut r_rem: &mut [f64] = &mut *leaf_r_all;
            let mut f_rem = worker_frame;
            for (w_idx, slot) in jobs.iter_mut().enumerate().take(workers) {
                let b_start = w_idx * base + w_idx.min(rem);
                let b_cnt = base + usize::from(w_idx < rem);
                let b_end = b_start + b_cnt;
                let row_start = leaf_row_range(m, num_leaves, b_start).start;
                let row_end = leaf_row_range(m, num_leaves, b_end - 1).end;
                let (qr_chunk, qr_rest) = qr_rem.split_at_mut((row_end - row_start) * n);
                let (t_chunk, t_rest) = t_rem.split_at_col_mut(b_cnt * n)?;
                let (r_chunk, r_rest) = r_rem.split_at_mut(b_cnt * nn);
                let (w_frame, f_rest) = f_rem.try_split_bytes(per_worker_bytes)?;
                qr_rem = qr_rest;
                t_rem = t_rest;
                r_rem = r_rest;
                f_rem = f_rest;
                *slot.get_mut().unwrap_or_else(|e| e.into_inner()) = Some(LeafFactorJob {
                    b_start,
                    b_end,
                    qr_chunk,
                    t_chunk,
                    r_chunk,
                    w_frame,
                });
            }

            let err = Mutex::new(Ok(()));
            let masks_mutex: [Mutex<u128>; MAX_TSQR_WORKERS] =
                [const { Mutex::new(0) }; MAX_TSQR_WORKERS];
            execute_chunks(par, workers, 1, |w_start, w_end| {
                for w_idx in w_start..w_end {
                    if let Some(LeafFactorJob {
                        b_start,
                        b_end,
                        qr_chunk,
                        mut t_chunk,
                        r_chunk,
                        mut w_frame,
                    }) = jobs[w_idx].lock().unwrap_or_else(|e| e.into_inner()).take()
                    {
                        let base_row = leaf_row_range(m, num_leaves, b_start).start;
                        let mut local_mask = 0_u128;
                        for b in b_start..b_end {
                            if needs_fallback.load(Ordering::Relaxed) {
                                break;
                            }
                            let loc_b = b - b_start;
                            let r = leaf_row_range(m, num_leaves, b);
                            let m_b = r.len();
                            let local_off = (r.start - base_row) * n;
                            let leaf_qr = &mut qr_chunk[local_off..local_off + m_b * n];
                            let chk = copy_leaf_and_check_unshifted(a, r.start, m_b, leaf_qr);
                            let (in_win, mask) = match chk {
                                Ok(pair) => pair,
                                Err(e) => {
                                    *err.lock().unwrap_or_else(|p| p.into_inner()) = Err(e);
                                    return;
                                }
                            };
                            if !in_win {
                                needs_fallback.store(true, Ordering::Relaxed);
                                break;
                            }
                            local_mask |= mask;
                            let res = t_chunk.reborrow_mut().subcols_mut(loc_b * n, n).and_then(
                                |leaf_t| {
                                    factor_tsqr_leaf(
                                        leaf_qr,
                                        m_b,
                                        n,
                                        leaf_t,
                                        &mut r_chunk[loc_b * nn..(loc_b + 1) * nn],
                                        w_frame.reborrow(),
                                    )
                                },
                            );
                            if let Err(e) = res {
                                *err.lock().unwrap_or_else(|p| p.into_inner()) = Err(e);
                                return;
                            }
                        }
                        *masks_mutex[w_idx].lock().unwrap_or_else(|e| e.into_inner()) = local_mask;
                    }
                }
            });
            err.into_inner().unwrap_or_else(|e| e.into_inner())?;
            for (w_idx, slot) in masks_mutex.iter().enumerate().take(workers) {
                masks[w_idx] = *slot.lock().unwrap_or_else(|e| e.into_inner());
                nz_union |= masks[w_idx];
            }
        }

        if !needs_fallback.load(Ordering::Relaxed) {
            col_shifts.fill(0);
            for (j, slot) in col_nonzero.iter_mut().enumerate() {
                *slot = ((nz_union >> j) & 1) != 0;
            }
            if nz_union == 0 {
                r_mat.as_mut().fill(0.0);
                t_factors.as_mut().fill(0.0);
                tsqr.tree_w.as_mut().fill(0.0);
                tsqr.tree_t.as_mut().fill(0.0);
                r_diag_abs.fill(0.0);
                return Ok(());
            }
            return reduce_tree_and_commit_r(
                (n, num_leaves),
                leaf_r_all,
                rest_frame,
                tsqr,
                r_mat,
                r_diag_abs,
                (col_shifts, col_nonzero),
            );
        }
    }

    let any_nonzero =
        compute_tsqr_extreme_fallback(a, num_leaves, par, qr_flat, col_shifts, col_nonzero, ws)?;
    if !any_nonzero {
        r_mat.as_mut().fill(0.0);
        t_factors.as_mut().fill(0.0);
        tsqr.tree_w.as_mut().fill(0.0);
        tsqr.tree_t.as_mut().fill(0.0);
        r_diag_abs.fill(0.0);
        return Ok(());
    }

    let frame = ws.try_scope(total_ws_bytes)?;
    let (leaf_r_all, mut rest_frame) = frame.try_alloc::<f64>(num_leaves * nn)?;
    factor_precopied_leaves(
        (m, n, num_leaves),
        par,
        qr_flat,
        t_factors.as_mut(),
        leaf_r_all,
        rest_frame.reborrow(),
        per_worker_bytes,
    )?;
    reduce_tree_and_commit_r(
        (n, num_leaves),
        leaf_r_all,
        rest_frame,
        tsqr,
        r_mat,
        r_diag_abs,
        (col_shifts, col_nonzero),
    )
}

/// Execute the fixed bottom-up binary tree reduction over `leaf_r_all[0..num_leaves * n * n]`
/// inside the same live [`WorkspaceFrame`] scope and unscale the root `R` into `r_mat`.
fn reduce_tree_and_commit_r(
    shape: (usize, usize),
    leaf_r_all: &mut [f64],
    mut merge_frame: WorkspaceFrame<'_>,
    tsqr: &mut TsqrFactors,
    r_mat: &mut Mat<f64>,
    r_diag_abs: &mut [f64],
    scale_meta: (&[i32], &[bool]),
) -> Result<()> {
    let (n, num_leaves) = shape;
    let (col_shifts, col_nonzero) = scale_meta;
    let nn = n * n;
    let mut cur = num_leaves;
    let mut node_idx = 0_usize;
    while cur > 1 {
        let pairs = cur / 2;
        for p in 0..pairs {
            let left_off = (2 * p) * nn;
            let (_, after_left) = leaf_r_all.split_at_mut(left_off);
            let (left_slice, from_right) = after_left.split_at_mut(nn);
            let right_buf = &mut from_right[..nn];

            let mut w_node = tsqr.tree_w.as_mut().subcols_mut(node_idx * n, n)?;
            let mut t_node = tsqr.tree_t.as_mut().subcols_mut(node_idx * n, n)?;
            tpqrt_tri_tri_full_t(
                left_slice,
                right_buf,
                n,
                w_node.reborrow_mut(),
                t_node.reborrow_mut(),
                merge_frame.reborrow(),
            )?;
            if p != 2 * p {
                let (dst_part, src_part) = leaf_r_all.split_at_mut(left_off);
                dst_part[p * nn..(p + 1) * nn].copy_from_slice(&src_part[..nn]);
            }
            node_idx += 1;
        }
        cur = pairs;
    }

    r_mat.as_mut().fill(0.0);
    let r_flat = r_mat
        .try_as_col_major_slice_mut()
        .ok_or_else(|| Error::InvalidInput {
            detail: "internal TSQR R matrix is not column-major".to_owned(),
        })?;
    unscale_and_validate_upper_r(&leaf_r_all[..nn], r_flat, n, col_shifts, col_nonzero)?;
    for (j, slot) in r_diag_abs.iter_mut().enumerate() {
        *slot = r_mat[(j, j)].abs();
    }
    Ok(())
}

fn unscale_and_validate_upper_r(
    raw_r: &[f64],
    dst_r: &mut [f64],
    n: usize,
    col_shifts: &[i32],
    col_nonzero: &[bool],
) -> Result<()> {
    for j in 0..n {
        let src_col = &raw_r[j * n..j * n + j + 1];
        let dst_col = &mut dst_r[j * n..j * n + j + 1];
        let unscale = col_shifts[j].saturating_neg();
        let mut any_nz_r = false;
        if unscale == 0 {
            for (&raw, dst) in src_col.iter().zip(dst_col.iter_mut()) {
                if !raw.is_finite() {
                    return Err(Error::NumericalInstability {
                        detail: format!("QR merge produced non-finite R entry at col {j}"),
                    });
                }
                if raw != 0.0 {
                    any_nz_r = true;
                }
                *dst = raw;
            }
        } else {
            for (&raw, dst) in src_col.iter().zip(dst_col.iter_mut()) {
                if !raw.is_finite() {
                    return Err(Error::NumericalInstability {
                        detail: format!("QR merge produced non-finite R entry at col {j}"),
                    });
                }
                let val = scale_by_pow2_exp(raw, unscale);
                if !val.is_finite() {
                    return Err(Error::NumericalInstability {
                        detail: format!("QR merge R entry overflowed finite f64 at col {j}"),
                    });
                }
                if val != 0.0 {
                    any_nz_r = true;
                }
                *dst = val;
            }
        }
        if col_nonzero[j] && !any_nz_r {
            return Err(Error::NumericalInstability {
                detail: format!("QR merge nonzero column {j} underflowed to zero in R"),
            });
        }
    }
    Ok(())
}

/// Workspace byte budget for [`super::UnpivotedQr::q_cols_into`] and `apply_q_*_in_place` on a
/// TSQR-factored `m x n` matrix.
pub(super) fn tsqr_q_cols_workspace_bytes(
    m: usize,
    n: usize,
    leaf_nb: usize,
    num_leaves: usize,
    ncols: usize,
) -> Result<usize> {
    if ncols == 0 || n == 0 || leaf_nb == 0 {
        return Ok(0);
    }
    let max_m_b = max_leaf_rows(m, num_leaves);
    let mut max_bytes =
        linearspan_blas::block_householder_workspace_bytes(max_m_b, leaf_nb, ncols, Par::Seq)?;
    max_bytes = max_bytes.max(tpmqrt_scratch_bytes(n, n, ncols)?);
    if m > APPLY_STACK_ROWS {
        max_bytes = max_bytes.max(Workspace::bytes_for::<f64>(m)?);
    }
    Ok(max_bytes)
}

/// Apply TSQR `Q` (`transpose == false`) or `Q^T` (`transpose == true`) in place via compact-WY
/// leaf and binary-tree blocks.
pub(super) fn tsqr_apply_blocks_raw(
    view: TsqrView<'_>,
    mut c: MatMut<'_, f64>,
    transpose: bool,
    ws: &mut Workspace,
) -> Result<()> {
    let TsqrView {
        m,
        n,
        qr_mat,
        t_factors,
        tsqr,
    } = view;
    let nrhs = c.ncols();
    if nrhs == 0 || n == 0 {
        return Ok(());
    }
    let num_leaves = tsqr.num_leaves;
    let leaf_nb = t_factors.nrows();
    let qr_flat = qr_mat
        .try_as_col_major_slice()
        .ok_or_else(|| Error::InvalidInput {
            detail: "internal TSQR working matrix is not column-major".to_owned(),
        })?;

    if transpose {
        // 1. Apply Q_leaves^T across each leaf panel.
        for b in 0..num_leaves {
            let r = leaf_row_range(m, num_leaves, b);
            let m_b = r.len();
            let leaf_v = MatRef::from_col_major_slice(&qr_flat[r.start * n..r.end * n], m_b, n)?;
            let leaf_t = t_factors.as_ref().subcols(b * n, n)?;
            let mut c_leaf = c.reborrow_mut().subrows_mut(r.start, m_b)?;
            let num_blocks = n.div_ceil(leaf_nb);
            for blk in 0..num_blocks {
                let b0 = blk * leaf_nb;
                let kb = (n - b0).min(leaf_nb);
                let v_blk = leaf_v.submatrix(b0, b0, m_b - b0, kb)?;
                let t_blk = leaf_t.submatrix(0, b0, kb, kb)?;
                let c_sub = c_leaf.reborrow_mut().subrows_mut(b0, m_b - b0)?;
                linearspan_blas::apply_block_householder_transpose_left_in_place(
                    v_blk,
                    t_blk,
                    c_sub,
                    Par::Seq,
                    ws,
                )?;
            }
        }
        // 2. Apply Q_tree^T in forward bottom-up tree order.
        let tree_bytes = tpmqrt_scratch_bytes(n, n, nrhs)?;
        let mut frame = ws.try_scope(tree_bytes)?;
        for (node_idx, &(top_row, bot_row)) in tsqr.nodes.iter().enumerate() {
            let w_node = tsqr.tree_w.as_ref().subcols(node_idx * n, n)?;
            let t_node = tsqr.tree_t.as_ref().subcols(node_idx * n, n)?;
            tpmqrt_apply_rows_in_place(
                w_node,
                t_node,
                c.reborrow_mut(),
                (top_row, bot_row),
                true,
                frame.reborrow(),
            )?;
        }
    } else {
        // 1. Apply Q_tree in reverse top-down tree order (root -> leaves).
        {
            let tree_bytes = tpmqrt_scratch_bytes(n, n, nrhs)?;
            let mut frame = ws.try_scope(tree_bytes)?;
            for (node_idx, &(top_row, bot_row)) in tsqr.nodes.iter().enumerate().rev() {
                let w_node = tsqr.tree_w.as_ref().subcols(node_idx * n, n)?;
                let t_node = tsqr.tree_t.as_ref().subcols(node_idx * n, n)?;
                tpmqrt_apply_rows_in_place(
                    w_node,
                    t_node,
                    c.reborrow_mut(),
                    (top_row, bot_row),
                    false,
                    frame.reborrow(),
                )?;
            }
        }
        // 2. Apply Q_leaves across each leaf panel.
        for b in 0..num_leaves {
            let r = leaf_row_range(m, num_leaves, b);
            let m_b = r.len();
            let leaf_v = MatRef::from_col_major_slice(&qr_flat[r.start * n..r.end * n], m_b, n)?;
            let leaf_t = t_factors.as_ref().subcols(b * n, n)?;
            let mut c_leaf = c.reborrow_mut().subrows_mut(r.start, m_b)?;
            let num_blocks = n.div_ceil(leaf_nb);
            for blk in (0..num_blocks).rev() {
                let b0 = blk * leaf_nb;
                let kb = (n - b0).min(leaf_nb);
                let v_blk = leaf_v.submatrix(b0, b0, m_b - b0, kb)?;
                let t_blk = leaf_t.submatrix(0, b0, kb, kb)?;
                let c_sub = c_leaf.reborrow_mut().subrows_mut(b0, m_b - b0)?;
                linearspan_blas::apply_block_householder_left_in_place(
                    v_blk,
                    t_blk,
                    c_sub,
                    Par::Seq,
                    ws,
                )?;
            }
        }
    }
    Ok(())
}

/// Extract columns `range` of `Q` for a TSQR-factored [`super::UnpivotedQr`] into `out`.
pub(super) fn tsqr_q_cols_into(
    view: TsqrView<'_>,
    range: Range<usize>,
    mut out: MatMut<'_, f64>,
    ws: &mut Workspace,
) -> Result<()> {
    let width = range.end - range.start;
    out.fill(0.0);
    for c in 0..width {
        out[(range.start + c, c)] = 1.0;
    }
    if width == 0 || view.n == 0 {
        return Ok(());
    }
    tsqr_apply_blocks_raw(view, out, false, ws)
}

/// Single-column reflector application (`0` [`Workspace`] bytes) for extreme-scale TSQR `apply_q_*`.
pub(super) fn tsqr_apply_single_column_reflectors(
    view: TsqrView<'_>,
    col: &mut [f64],
    transpose: bool,
) -> Result<()> {
    let TsqrView {
        m,
        n,
        qr_mat,
        t_factors,
        tsqr,
    } = view;
    let num_leaves = tsqr.num_leaves;
    let leaf_nb = t_factors.nrows();
    let qr_flat = qr_mat
        .try_as_col_major_slice()
        .ok_or_else(|| Error::InvalidInput {
            detail: "internal TSQR working matrix is not column-major".to_owned(),
        })?;
    let w_flat = tsqr
        .tree_w
        .try_as_col_major_slice()
        .ok_or_else(|| Error::InvalidInput {
            detail: "internal TSQR tree_w matrix is not column-major".to_owned(),
        })?;

    if transpose {
        for b in 0..num_leaves {
            let r = leaf_row_range(m, num_leaves, b);
            let m_b = r.len();
            let leaf_flat = &qr_flat[r.start * n..r.end * n];
            for j in 0..n {
                let tau = t_factors[(j % leaf_nb, b * n + j)];
                if tau != 0.0 {
                    let v_tail = &leaf_flat[j * m_b + j + 1..(j + 1) * m_b];
                    super::apply_householder_to_slice(tau, v_tail, &mut col[r.start + j..r.end])?;
                }
            }
        }
        for (node_idx, &(top_row, bot_row)) in tsqr.nodes.iter().enumerate() {
            let node_w = &w_flat[node_idx * n * n..(node_idx + 1) * n * n];
            for j in 0..n {
                let tau = tsqr.tree_t[(j, node_idx * n + j)];
                if tau != 0.0 {
                    let w_col = &node_w[j * n..j * n + j + 1];
                    let dot = ordered_dot(w_col, &col[bot_row..bot_row + j + 1])?;
                    let coeff = tau * (col[top_row + j] + dot);
                    col[top_row + j] -= coeff;
                    axpy(-coeff, w_col, &mut col[bot_row..bot_row + j + 1])?;
                }
            }
        }
    } else {
        for (node_idx, &(top_row, bot_row)) in tsqr.nodes.iter().enumerate().rev() {
            let node_w = &w_flat[node_idx * n * n..(node_idx + 1) * n * n];
            for j in (0..n).rev() {
                let tau = tsqr.tree_t[(j, node_idx * n + j)];
                if tau != 0.0 {
                    let w_col = &node_w[j * n..j * n + j + 1];
                    let dot = ordered_dot(w_col, &col[bot_row..bot_row + j + 1])?;
                    let coeff = tau * (col[top_row + j] + dot);
                    col[top_row + j] -= coeff;
                    axpy(-coeff, w_col, &mut col[bot_row..bot_row + j + 1])?;
                }
            }
        }
        for b in 0..num_leaves {
            let r = leaf_row_range(m, num_leaves, b);
            let m_b = r.len();
            let leaf_flat = &qr_flat[r.start * n..r.end * n];
            for j in (0..n).rev() {
                let tau = t_factors[(j % leaf_nb, b * n + j)];
                if tau != 0.0 {
                    let v_tail = &leaf_flat[j * m_b + j + 1..(j + 1) * m_b];
                    super::apply_householder_to_slice(tau, v_tail, &mut col[r.start + j..r.end])?;
                }
            }
        }
    }
    Ok(())
}
