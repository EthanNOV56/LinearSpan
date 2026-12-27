//! Owned ([`IndicatorBackend::build`]) and zero-allocation workspace-backed
//! ([`IndicatorRef::build_into`]) partition-indicator subspace builders, including stack-count
//! fast paths (`num_blocks <= 512`), dense-ID CSR construction, and in-place $O(m \log m)$ arena
//! heapsort for arbitrarily large sparse `num_blocks` (up to `usize::MAX`).

#![forbid(unsafe_code)]

use linearspan_core::{
    Error, ExactAccumulator, Result, Workspace, WorkspaceFrame, exact::scaled_triple_sum, two_sum,
};

use crate::{ilog2_floor_pos, scale_by_pow2_exp};

use super::indicator::{BlockStat, IndicatorBackend, IndicatorRef};
use super::{IndicatorSubspace, L1_BLOCK_ACC_CAP, SINGLETON_BLOCK, add_ws_bytes};

/// Stack block-counting fast-path limit (`512 * 8 B = 4 KiB`, zero temporary heap allocations).
const STACK_COUNT_CAP: usize = 512;

/// Static singleton tag slice for `dim == 1` zero-allocation `Constant` / single-row partitions.
const SINGLETON_ONE: &[u16] = &[SINGLETON_BLOCK];

#[derive(Clone, Copy)]
struct PartitionSummary {
    active_blocks: usize,
    num_multi: usize,
    total_multi_rows: usize,
    single_full_block: bool,
}

#[inline]
fn block_stat_from_ordinary_sum(s_hi: f64, s_lo: f64) -> BlockStat {
    let (s_hi, s_lo) = two_sum(s_hi, s_lo);
    let e = ilog2_floor_pos(s_hi);
    BlockStat {
        s_hi,
        s_lo,
        den_mant: scale_by_pow2_exp(s_hi, -e) + scale_by_pow2_exp(s_lo, -e),
        den_exp: e,
    }
}

#[inline]
fn block_stat_unweighted(count: usize) -> BlockStat {
    let c = count as f64;
    let e = ilog2_floor_pos(c);
    BlockStat {
        s_hi: c,
        s_lo: 0.0,
        den_mant: scale_by_pow2_exp(c, -e),
        den_exp: e,
    }
}

fn block_weight_stats(
    rows: impl Iterator<Item = usize> + Clone,
    count: usize,
    w_hat: Option<&[f64]>,
    ordinary_weights: bool,
) -> Result<BlockStat> {
    let Some(w) = w_hat else {
        return Ok(block_stat_unweighted(count));
    };
    if ordinary_weights {
        let (mut s_hi, mut s_lo) = (0.0_f64, 0.0_f64);
        for i in rows {
            let (s, e) = two_sum(s_hi, w[i]);
            s_hi = s;
            s_lo += e;
        }
        return Ok(block_stat_from_ordinary_sum(s_hi, s_lo));
    }
    let shift = -rows
        .clone()
        .map(|i| ilog2_floor_pos(w[i]))
        .fold(i32::MIN, i32::max);
    let mut acc = ExactAccumulator::new();
    for i in rows.clone() {
        acc.add(scale_by_pow2_exp(w[i], shift));
    }
    let s_hi = acc.try_finalize()?;
    acc.add(-s_hi);
    let s_lo = acc.finalize();
    let (den_mant, den_exp) = scaled_triple_sum(rows.map(|i| [w[i], 1.0, 1.0]))?;
    Ok(BlockStat {
        s_hi,
        s_lo,
        den_mant,
        den_exp,
    })
}

/// In-place $O(n \log n)$ max-heapsort on parallel `(bids, rows)` slices ordered lexicographically
/// by `(bid, row)` (`0` heap allocations, deterministic ascending row order).
fn heapsort_bid_row(bids: &mut [usize], rows: &mut [usize]) {
    let n = bids.len();
    #[inline]
    fn sift_down(bids: &mut [usize], rows: &mut [usize], mut root: usize, end: usize) {
        while root * 2 + 1 < end {
            let left = root * 2 + 1;
            let right = left + 1;
            let mut largest = if (bids[left], rows[left]) > (bids[root], rows[root]) {
                left
            } else {
                root
            };
            if right < end && (bids[right], rows[right]) > (bids[largest], rows[largest]) {
                largest = right;
            }
            if largest == root {
                break;
            }
            bids.swap(root, largest);
            rows.swap(root, largest);
            root = largest;
        }
    }
    for start in (0..n / 2).rev() {
        sift_down(bids, rows, start, n);
    }
    for end in (1..n).rev() {
        bids.swap(0, end);
        rows.swap(0, end);
        sift_down(bids, rows, 0, end);
    }
}

fn summarize_counts(dim: usize, counts: &[usize]) -> PartitionSummary {
    let (mut active_blocks, mut num_multi, mut total_multi_rows) = (0_usize, 0_usize, 0_usize);
    let mut single_full_block = false;
    for &c in counts {
        if c > 0 {
            active_blocks += 1;
            single_full_block |= c == dim && dim >= 2;
            if c >= 2 {
                num_multi += 1;
                total_multi_rows += c;
            }
        }
    }
    PartitionSummary {
        active_blocks,
        num_multi,
        total_multi_rows,
        single_full_block,
    }
}

fn summarize_sorted_bids(dim: usize, sort_bids: &[usize]) -> PartitionSummary {
    let (mut active_blocks, mut num_multi, mut total_multi_rows, mut start) = (0, 0, 0, 0);
    while start < dim {
        let b = sort_bids[start];
        let mut end = start + 1;
        while end < dim && sort_bids[end] == b {
            end += 1;
        }
        active_blocks += 1;
        if end - start >= 2 {
            num_multi += 1;
            total_multi_rows += end - start;
        }
        start = end;
    }
    PartitionSummary {
        active_blocks,
        num_multi,
        total_multi_rows,
        single_full_block: active_blocks == 1 && total_multi_rows == dim && dim >= 2,
    }
}

/// Convert `counts` in place to compact multi-block IDs (`0..num_multi` or `SINGLETON_BLOCK`) and
/// return per-multi-block counts.
fn remap_counts_compact(counts: &mut [usize]) -> [usize; L1_BLOCK_ACC_CAP] {
    let mut multi_counts = [0_usize; L1_BLOCK_ACC_CAP];
    let mut idx = 0_usize;
    for slot in counts.iter_mut() {
        let c = *slot;
        if c >= 2 {
            *slot = idx;
            multi_counts[idx] = c;
            idx += 1;
        } else {
            *slot = usize::from(SINGLETON_BLOCK);
        }
    }
    multi_counts
}

#[allow(
    clippy::too_many_arguments,
    reason = "Shared compact-partition initializer writes directly into owned or workspace slices."
)]
fn fill_compact_slices(
    dim: usize,
    block_ids: &[usize],
    map_block: impl Fn(usize) -> u16,
    multi_counts: &[usize],
    w_hat: Option<&[f64]>,
    ordinary_weights: bool,
    compact_id: &mut [u16],
    stats: &mut [f64],
) -> Result<()> {
    let num_multi = multi_counts.len();
    if let Some(w) = w_hat
        && ordinary_weights
    {
        let (mut s_hi, mut s_lo) = ([0.0_f64; L1_BLOCK_ACC_CAP], [0.0_f64; L1_BLOCK_ACC_CAP]);
        for ((slot, &bid), &wi) in compact_id.iter_mut().zip(block_ids).zip(w) {
            let cid = map_block(bid);
            *slot = cid;
            if cid != SINGLETON_BLOCK {
                let b = usize::from(cid);
                let (s, e) = two_sum(s_hi[b], wi);
                s_hi[b] = s;
                s_lo[b] += e;
            }
        }
        for b in 0..num_multi {
            block_stat_from_ordinary_sum(s_hi[b], s_lo[b]).write_at(stats, b);
        }
        return Ok(());
    }
    for (slot, &bid) in compact_id.iter_mut().zip(block_ids) {
        *slot = map_block(bid);
    }
    for (b, &cnt) in multi_counts.iter().enumerate() {
        let st = match w_hat {
            Some(w) => {
                let rows = (0..dim).filter(|&i| usize::from(compact_id[i]) == b);
                block_weight_stats(rows, cnt, Some(w), false)?
            }
            None => block_stat_unweighted(cnt),
        };
        st.write_at(stats, b);
    }
    Ok(())
}

/// Convert `counts` in place to `multi_id` (`0..num_multi` or `usize::MAX`), scatter rows into
/// `(block_rows, singleton_rows)` via `cursor`, and compute per-block weight stats.
#[allow(
    clippy::too_many_arguments,
    reason = "Shared CSR initializer populates pre-allocated owned or workspace slices without allocation."
)]
fn fill_csr_from_counts_in_place(
    block_ids: &[usize],
    counts_as_multi_id: &mut [usize],
    cursor: &mut [usize],
    block_offsets: &mut [usize],
    block_rows: &mut [usize],
    singleton_rows: &mut [usize],
    stats: &mut [f64],
    w_hat: Option<&[f64]>,
    ordinary_weights: bool,
) -> Result<()> {
    let num_multi = cursor.len();
    block_offsets[0] = 0;
    let mut mb = 0_usize;
    for slot in counts_as_multi_id.iter_mut() {
        let c = *slot;
        if c >= 2 {
            *slot = mb;
            cursor[mb] = block_offsets[mb];
            block_offsets[mb + 1] = block_offsets[mb] + c;
            mb += 1;
        } else {
            *slot = usize::MAX;
        }
    }
    let mut s_pos = 0_usize;
    for (row, &bid) in block_ids.iter().enumerate() {
        let id = counts_as_multi_id[bid];
        if id == usize::MAX {
            singleton_rows[s_pos] = row;
            s_pos += 1;
        } else {
            block_rows[cursor[id]] = row;
            cursor[id] += 1;
        }
    }
    for b in 0..num_multi {
        let rows = &block_rows[block_offsets[b]..block_offsets[b + 1]];
        block_weight_stats(rows.iter().copied(), rows.len(), w_hat, ordinary_weights)?
            .write_at(stats, b);
    }
    Ok(())
}

fn fill_sparse_compact(
    dim: usize,
    sort_bids: &[usize],
    sort_rows: &[usize],
    w_hat: Option<&[f64]>,
    ordinary_weights: bool,
    compact_id: &mut [u16],
    stats: &mut [f64],
) -> Result<()> {
    compact_id.fill(SINGLETON_BLOCK);
    let (mut b_idx, mut start) = (0_usize, 0_usize);
    while start < dim {
        let b = sort_bids[start];
        let mut end = start + 1;
        while end < dim && sort_bids[end] == b {
            end += 1;
        }
        if end - start >= 2 {
            let tag = b_idx as u16;
            let rows = &sort_rows[start..end];
            for &r in rows {
                compact_id[r] = tag;
            }
            block_weight_stats(rows.iter().copied(), rows.len(), w_hat, ordinary_weights)?
                .write_at(stats, b_idx);
            b_idx += 1;
        }
        start = end;
    }
    Ok(())
}

#[allow(
    clippy::too_many_arguments,
    reason = "Shared sparse CSR initializer writes directly into owned or workspace slices."
)]
fn fill_sparse_csr(
    dim: usize,
    sort_bids: &[usize],
    sort_rows: &[usize],
    w_hat: Option<&[f64]>,
    ordinary_weights: bool,
    block_offsets: &mut [usize],
    block_rows: &mut [usize],
    singleton_rows: &mut [usize],
    stats: &mut [f64],
) -> Result<()> {
    block_offsets[0] = 0;
    let (mut s_pos, mut m_pos, mut b_idx, mut start) = (0_usize, 0_usize, 0_usize, 0_usize);
    while start < dim {
        let b = sort_bids[start];
        let mut end = start + 1;
        while end < dim && sort_bids[end] == b {
            end += 1;
        }
        let len = end - start;
        if len == 1 {
            singleton_rows[s_pos] = sort_rows[start];
            s_pos += 1;
        } else {
            let rows = &sort_rows[start..end];
            block_rows[m_pos..m_pos + len].copy_from_slice(rows);
            block_offsets[b_idx + 1] = m_pos + len;
            block_weight_stats(rows.iter().copied(), len, w_hat, ordinary_weights)?
                .write_at(stats, b_idx);
            m_pos += len;
            b_idx += 1;
        }
        start = end;
    }
    singleton_rows.sort_unstable();
    Ok(())
}

impl IndicatorBackend {
    pub(super) fn build(
        dim: usize,
        indicator: IndicatorSubspace<'_>,
        w_hat: Option<&[f64]>,
        ordinary_weights: bool,
    ) -> Result<(Self, usize)> {
        debug_assert!(dim > 0);
        match indicator {
            IndicatorSubspace::None => Ok((Self::Empty, 0)),
            IndicatorSubspace::Constant => Self::build_constant(dim, w_hat, ordinary_weights),
            IndicatorSubspace::Partition {
                block_ids,
                num_blocks,
            } => {
                if num_blocks <= STACK_COUNT_CAP {
                    let mut counts = [0_usize; STACK_COUNT_CAP];
                    for &bid in block_ids {
                        counts[bid] += 1;
                    }
                    return Self::build_from_counts(
                        dim,
                        block_ids,
                        &mut counts[..num_blocks],
                        w_hat,
                        ordinary_weights,
                    );
                }
                if num_blocks <= dim.saturating_mul(4).max(1024) {
                    let mut counts = vec![0_usize; num_blocks];
                    for &bid in block_ids {
                        counts[bid] += 1;
                    }
                    return Self::build_from_counts(
                        dim,
                        block_ids,
                        &mut counts,
                        w_hat,
                        ordinary_weights,
                    );
                }
                Self::build_partition_sparse_ids(dim, block_ids, w_hat, ordinary_weights)
            }
        }
    }

    fn build_constant(
        dim: usize,
        w_hat: Option<&[f64]>,
        ordinary_weights: bool,
    ) -> Result<(Self, usize)> {
        if dim == 1 {
            return Ok((
                Self::CompactPartition {
                    compact_id: vec![SINGLETON_BLOCK],
                    stats: Vec::new(),
                },
                1,
            ));
        }
        Ok((
            Self::Constant(block_weight_stats(0..dim, dim, w_hat, ordinary_weights)?),
            1,
        ))
    }

    fn build_from_counts(
        dim: usize,
        block_ids: &[usize],
        counts: &mut [usize],
        w_hat: Option<&[f64]>,
        ordinary_weights: bool,
    ) -> Result<(Self, usize)> {
        let sum = summarize_counts(dim, counts);
        if sum.single_full_block || dim == 1 {
            return Self::build_constant(dim, w_hat, ordinary_weights);
        }
        if sum.num_multi <= L1_BLOCK_ACC_CAP {
            let multi_counts = remap_counts_compact(counts);
            let mut compact_id = vec![SINGLETON_BLOCK; dim];
            let mut stats = vec![0.0_f64; sum.num_multi * 4];
            fill_compact_slices(
                dim,
                block_ids,
                |b| counts[b] as u16,
                &multi_counts[..sum.num_multi],
                w_hat,
                ordinary_weights,
                &mut compact_id,
                &mut stats,
            )?;
            return Ok((
                Self::CompactPartition { compact_id, stats },
                sum.active_blocks,
            ));
        }

        let mut cursor = vec![0_usize; sum.num_multi];
        let mut block_offsets = vec![0_usize; sum.num_multi + 1];
        let mut block_rows = vec![0_usize; sum.total_multi_rows];
        let mut singleton_rows = vec![0_usize; dim - sum.total_multi_rows];
        let mut stats = vec![0.0_f64; sum.num_multi * 4];
        fill_csr_from_counts_in_place(
            block_ids,
            counts,
            &mut cursor,
            &mut block_offsets,
            &mut block_rows,
            &mut singleton_rows,
            &mut stats,
            w_hat,
            ordinary_weights,
        )?;
        Ok((
            Self::CsrPartition {
                singleton_rows,
                block_offsets,
                block_rows,
                stats,
            },
            sum.active_blocks,
        ))
    }

    fn build_partition_sparse_ids(
        dim: usize,
        block_ids: &[usize],
        w_hat: Option<&[f64]>,
        ordinary_weights: bool,
    ) -> Result<(Self, usize)> {
        let mut sort_bids = block_ids.to_vec();
        let mut sort_rows: Vec<usize> = (0..dim).collect();
        heapsort_bid_row(&mut sort_bids, &mut sort_rows);

        let sum = summarize_sorted_bids(dim, &sort_bids);
        if sum.single_full_block || dim == 1 {
            return Self::build_constant(dim, w_hat, ordinary_weights);
        }
        if sum.num_multi <= L1_BLOCK_ACC_CAP {
            let mut compact_id = vec![SINGLETON_BLOCK; dim];
            let mut stats = vec![0.0_f64; sum.num_multi * 4];
            fill_sparse_compact(
                dim,
                &sort_bids,
                &sort_rows,
                w_hat,
                ordinary_weights,
                &mut compact_id,
                &mut stats,
            )?;
            return Ok((
                Self::CompactPartition { compact_id, stats },
                sum.active_blocks,
            ));
        }

        let mut block_offsets = vec![0_usize; sum.num_multi + 1];
        let mut block_rows = vec![0_usize; sum.total_multi_rows];
        let mut singleton_rows = vec![0_usize; dim - sum.total_multi_rows];
        let mut stats = vec![0.0_f64; sum.num_multi * 4];
        fill_sparse_csr(
            dim,
            &sort_bids,
            &sort_rows,
            w_hat,
            ordinary_weights,
            &mut block_offsets,
            &mut block_rows,
            &mut singleton_rows,
            &mut stats,
        )?;
        Ok((
            Self::CsrPartition {
                singleton_rows,
                block_offsets,
                block_rows,
                stats,
            },
            sum.active_blocks,
        ))
    }
}

impl<'a> IndicatorRef<'a> {
    /// Persistent workspace byte budget for an indicator backend with `dim` coordinates and up to
    /// `num_blocks` declared blocks (`0` for `None`, `1` for `Constant`). Monotone in both args.
    pub(super) fn persist_workspace_bytes(dim: usize, num_blocks: usize) -> Result<usize> {
        if dim == 0 || num_blocks == 0 {
            return Ok(0);
        }
        if num_blocks == 1 {
            return Workspace::bytes_for::<f64>(4);
        }
        let max_multi = (dim / 2).min(num_blocks);
        let stat_elems = max_multi.checked_mul(4).ok_or(Error::AllocationFailed {
            bytes: usize::MAX,
            align: 64,
        })?;
        let stats_bytes = Workspace::bytes_for::<f64>(stat_elems)?;
        if max_multi <= L1_BLOCK_ACC_CAP {
            add_ws_bytes(Workspace::bytes_for::<u16>(dim)?, stats_bytes)
        } else {
            let rows_bytes = Workspace::bytes_for::<usize>(dim)?;
            let off_bytes = Workspace::bytes_for::<usize>(max_multi + 1)?;
            add_ws_bytes(add_ws_bytes(rows_bytes, off_bytes)?, stats_bytes)
        }
    }

    /// Transient build scratch byte budget for `IndicatorRef::build_into` (reclaimed on return).
    pub(super) fn transient_workspace_bytes(dim: usize, num_blocks: usize) -> Result<usize> {
        if dim == 0 || num_blocks <= STACK_COUNT_CAP {
            return Ok(0);
        }
        let eff = num_blocks.min(dim.saturating_mul(4).max(1024));
        let half = Workspace::bytes_for::<usize>(eff)?;
        add_ws_bytes(half, half)
    }

    /// Build a borrowed [`IndicatorRef`] directly inside `frame` (`0` heap allocations),
    /// returning `(indicator_ref, indicator_rank, remainder_frame)` with all transient scratch
    /// reclaimed.
    pub(super) fn build_into(
        dim: usize,
        indicator: IndicatorSubspace<'_>,
        w_hat: Option<&[f64]>,
        ordinary_weights: bool,
        frame: WorkspaceFrame<'a>,
    ) -> Result<(Self, usize, WorkspaceFrame<'a>)> {
        debug_assert!(dim > 0);
        match indicator {
            IndicatorSubspace::None => Ok((Self::Empty, 0, frame)),
            IndicatorSubspace::Constant => {
                let (ind, rank) = Self::build_constant_no_alloc(dim, w_hat, ordinary_weights)?;
                Ok((ind, rank, frame))
            }
            IndicatorSubspace::Partition {
                block_ids,
                num_blocks,
            } => {
                if num_blocks <= STACK_COUNT_CAP {
                    let mut counts = [0_usize; STACK_COUNT_CAP];
                    for &bid in block_ids {
                        counts[bid] += 1;
                    }
                    let mut cursor_stack = [0_usize; STACK_COUNT_CAP];
                    return Self::build_from_counts_into(
                        dim,
                        block_ids,
                        &mut counts[..num_blocks],
                        Some(&mut cursor_stack),
                        w_hat,
                        ordinary_weights,
                        frame,
                        None,
                    );
                }
                let persist_bytes = Self::persist_workspace_bytes(dim, num_blocks)?;
                let (persist_frame, mut scratch_frame) = frame.try_split_bytes(persist_bytes)?;
                let (ind, rank) = if num_blocks <= dim.saturating_mul(4).max(1024) {
                    let (counts, sf) = scratch_frame
                        .reborrow()
                        .try_alloc_zeroed::<usize>(num_blocks)?;
                    for &bid in block_ids {
                        counts[bid] += 1;
                    }
                    let (ind, rank, _) = Self::build_from_counts_into(
                        dim,
                        block_ids,
                        counts,
                        None,
                        w_hat,
                        ordinary_weights,
                        persist_frame,
                        Some(sf),
                    )?;
                    (ind, rank)
                } else {
                    Self::build_partition_sparse_into(
                        dim,
                        block_ids,
                        w_hat,
                        ordinary_weights,
                        persist_frame,
                        scratch_frame.reborrow(),
                    )?
                };
                Ok((ind, rank, scratch_frame))
            }
        }
    }

    fn build_constant_no_alloc(
        dim: usize,
        w_hat: Option<&[f64]>,
        ordinary_weights: bool,
    ) -> Result<(Self, usize)> {
        if dim == 1 {
            return Ok((
                Self::CompactPartition {
                    compact_id: SINGLETON_ONE,
                    stats: &[],
                },
                1,
            ));
        }
        Ok((
            Self::Constant(block_weight_stats(0..dim, dim, w_hat, ordinary_weights)?),
            1,
        ))
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "Shared workspace partition builder unifies stack-count and dense-ID paths."
    )]
    fn build_from_counts_into(
        dim: usize,
        block_ids: &[usize],
        counts: &mut [usize],
        cursor_stack: Option<&mut [usize]>,
        w_hat: Option<&[f64]>,
        ordinary_weights: bool,
        frame: WorkspaceFrame<'a>,
        scratch_for_cursor: Option<WorkspaceFrame<'_>>,
    ) -> Result<(Self, usize, WorkspaceFrame<'a>)> {
        let sum = summarize_counts(dim, counts);
        if sum.single_full_block || dim == 1 {
            let (ind, rank) = Self::build_constant_no_alloc(dim, w_hat, ordinary_weights)?;
            return Ok((ind, rank, frame));
        }
        if sum.num_multi <= L1_BLOCK_ACC_CAP {
            let multi_counts = remap_counts_compact(counts);
            let (compact_id, frame) = frame.try_alloc::<u16>(dim)?;
            let (stats, frame) = frame.try_alloc::<f64>(sum.num_multi * 4)?;
            fill_compact_slices(
                dim,
                block_ids,
                |b| counts[b] as u16,
                &multi_counts[..sum.num_multi],
                w_hat,
                ordinary_weights,
                compact_id,
                stats,
            )?;
            let (compact_imm, stats_imm): (&'a [u16], &'a [f64]) = (compact_id, stats);
            return Ok((
                Self::CompactPartition {
                    compact_id: compact_imm,
                    stats: stats_imm,
                },
                sum.active_blocks,
                frame,
            ));
        }

        let (rows_storage, frame) = frame.try_alloc::<usize>(dim)?;
        let (block_offsets, frame) = frame.try_alloc::<usize>(sum.num_multi + 1)?;
        let (stats, frame) = frame.try_alloc::<f64>(sum.num_multi * 4)?;
        let cursor = match (cursor_stack, scratch_for_cursor) {
            (Some(buf), _) => &mut buf[..sum.num_multi],
            (None, Some(sf)) => sf.try_alloc::<usize>(sum.num_multi)?.0,
            (None, None) => {
                return Err(Error::AllocationFailed {
                    bytes: Workspace::bytes_for::<usize>(sum.num_multi)?,
                    align: 64,
                });
            }
        };
        {
            let (block_rows, singleton_rows) = rows_storage.split_at_mut(sum.total_multi_rows);
            fill_csr_from_counts_in_place(
                block_ids,
                counts,
                cursor,
                block_offsets,
                block_rows,
                singleton_rows,
                stats,
                w_hat,
                ordinary_weights,
            )?;
        }
        let rows_imm: &'a [usize] = rows_storage;
        let (off_imm, stats_imm): (&'a [usize], &'a [f64]) = (block_offsets, stats);
        Ok((
            Self::CsrPartition {
                singleton_rows: &rows_imm[sum.total_multi_rows..],
                block_offsets: off_imm,
                block_rows: &rows_imm[..sum.total_multi_rows],
                stats: stats_imm,
            },
            sum.active_blocks,
            frame,
        ))
    }

    fn build_partition_sparse_into(
        dim: usize,
        block_ids: &[usize],
        w_hat: Option<&[f64]>,
        ordinary_weights: bool,
        persist_frame: WorkspaceFrame<'a>,
        scratch_frame: WorkspaceFrame<'_>,
    ) -> Result<(Self, usize)> {
        let (sort_bids, sf) = scratch_frame.try_alloc::<usize>(dim)?;
        let (sort_rows, _) = sf.try_alloc::<usize>(dim)?;
        for (i, &bid) in block_ids.iter().enumerate() {
            sort_bids[i] = bid;
            sort_rows[i] = i;
        }
        heapsort_bid_row(sort_bids, sort_rows);

        let sum = summarize_sorted_bids(dim, sort_bids);
        if sum.single_full_block || dim == 1 {
            return Self::build_constant_no_alloc(dim, w_hat, ordinary_weights);
        }

        if sum.num_multi <= L1_BLOCK_ACC_CAP {
            let (compact_id, pf) = persist_frame.try_alloc::<u16>(dim)?;
            let (stats, _) = pf.try_alloc::<f64>(sum.num_multi * 4)?;
            fill_sparse_compact(
                dim,
                sort_bids,
                sort_rows,
                w_hat,
                ordinary_weights,
                compact_id,
                stats,
            )?;
            let (compact_imm, stats_imm): (&'a [u16], &'a [f64]) = (compact_id, stats);
            return Ok((
                Self::CompactPartition {
                    compact_id: compact_imm,
                    stats: stats_imm,
                },
                sum.active_blocks,
            ));
        }

        let (rows_storage, pf) = persist_frame.try_alloc::<usize>(dim)?;
        let (block_offsets, pf) = pf.try_alloc::<usize>(sum.num_multi + 1)?;
        let (stats, _) = pf.try_alloc::<f64>(sum.num_multi * 4)?;
        {
            let (block_rows, singleton_rows) = rows_storage.split_at_mut(sum.total_multi_rows);
            fill_sparse_csr(
                dim,
                sort_bids,
                sort_rows,
                w_hat,
                ordinary_weights,
                block_offsets,
                block_rows,
                singleton_rows,
                stats,
            )?;
        }
        let rows_imm: &'a [usize] = rows_storage;
        let (off_imm, stats_imm): (&'a [usize], &'a [f64]) = (block_offsets, stats);
        Ok((
            Self::CsrPartition {
                singleton_rows: &rows_imm[sum.total_multi_rows..],
                block_offsets: off_imm,
                block_rows: &rows_imm[..sum.total_multi_rows],
                stats: stats_imm,
            },
            sum.active_blocks,
        ))
    }
}
