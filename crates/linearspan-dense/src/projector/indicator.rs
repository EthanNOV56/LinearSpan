//! 106-bit partition-indicator subspace backend (`(I - P_{\mathcal{E}}^W)`), supporting L1d-hot
//! sequential 4-column `[f64; 4]` SIMD `two_sum` streaming, CSR large-partition gather/scatter,
//! and zero-allocation extreme-scale `scaled_triple_sum` fallback.

#![forbid(unsafe_code)]

use linearspan_blas::blas1::with_fma;
use linearspan_core::{
    ExactAccumulator, MatMut, MatRef, Result, exact::scaled_triple_sum, two_sum,
};

use crate::{ilog2_floor_pos, scale_by_pow2_exp};

use super::{
    IndicatorSubspace, L1_BLOCK_ACC_CAP, SINGLETON_BLOCK, all_in_safe_range_slice, dd_acc_4x,
    dd_acc_opt, dd_div_f64, sub_scaled_value, weighted_sq_fast,
};

/// Stack block-counting fast-path limit (`512 * 4 B = 2 KiB`, zero temporary heap allocations).
const STACK_COUNT_CAP: usize = 512;

#[derive(Debug, Clone, Copy)]
pub(super) struct BlockStat {
    pub(super) s_hi: f64,
    pub(super) s_lo: f64,
    pub(super) den_mant: f64,
    pub(super) den_exp: i32,
}

#[derive(Debug, Clone)]
pub(super) enum IndicatorBackend {
    Empty,
    Constant(BlockStat),
    /// Sequential-stream partition for `stats.len() <= L1_BLOCK_ACC_CAP` (`256` multi-row blocks).
    /// `compact_id[i]` is `0..stats.len()` for multi-row blocks or `SINGLETON_BLOCK` for
    /// singletons.
    CompactPartition {
        compact_id: Vec<u16>,
        stats: Vec<BlockStat>,
    },
    /// CSR partition for `stats.len() > L1_BLOCK_ACC_CAP`.
    CsrPartition {
        singleton_rows: Vec<usize>,
        block_offsets: Vec<usize>,
        block_rows: Vec<usize>,
        stats: Vec<BlockStat>,
    },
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
                    return Self::build_partition_stack(
                        dim,
                        block_ids,
                        num_blocks,
                        w_hat,
                        ordinary_weights,
                    );
                }
                if num_blocks <= dim.saturating_mul(4).max(1024) {
                    return Self::build_partition_dense_ids(
                        dim,
                        block_ids,
                        num_blocks,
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
        let st = Self::block_weight_stats(0..dim, dim, w_hat, ordinary_weights)?;
        Ok((Self::Constant(st), 1))
    }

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

    pub(super) fn block_weight_stats(
        rows: impl Iterator<Item = usize> + Clone,
        count: usize,
        w_hat: Option<&[f64]>,
        ordinary_weights: bool,
    ) -> Result<BlockStat> {
        let Some(w) = w_hat else {
            return Ok(Self::block_stat_unweighted(count));
        };
        if ordinary_weights {
            let (mut s_hi, mut s_lo) = (0.0_f64, 0.0_f64);
            for i in rows {
                let (s, e) = two_sum(s_hi, w[i]);
                s_hi = s;
                s_lo += e;
            }
            return Ok(Self::block_stat_from_ordinary_sum(s_hi, s_lo));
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

    fn build_partition_stack(
        dim: usize,
        block_ids: &[usize],
        num_blocks: usize,
        w_hat: Option<&[f64]>,
        ordinary_weights: bool,
    ) -> Result<(Self, usize)> {
        let mut counts = [0_usize; STACK_COUNT_CAP];
        for &bid in block_ids {
            counts[bid] += 1;
        }
        let mut multi_id = [SINGLETON_BLOCK; STACK_COUNT_CAP];
        let mut multi_counts = [0_usize; L1_BLOCK_ACC_CAP];
        let mut active_blocks = 0_usize;
        let mut num_multi = 0_usize;
        let mut single_full_block = false;
        for (b, &c) in counts[..num_blocks].iter().enumerate() {
            if c > 0 {
                active_blocks += 1;
                if c == dim && dim >= 2 {
                    single_full_block = true;
                }
                if c >= 2 {
                    if num_multi < L1_BLOCK_ACC_CAP {
                        multi_id[b] = num_multi as u16;
                        multi_counts[num_multi] = c;
                    }
                    num_multi += 1;
                }
            }
        }
        if single_full_block {
            return Self::build_constant(dim, w_hat, ordinary_weights);
        }
        if num_multi > L1_BLOCK_ACC_CAP {
            return Self::build_partition_csr_from_counts(
                dim,
                block_ids,
                &counts[..num_blocks],
                active_blocks,
                w_hat,
                ordinary_weights,
            );
        }
        Self::build_compact_from_map(
            dim,
            block_ids,
            |b| multi_id[b],
            &multi_counts[..num_multi],
            active_blocks,
            w_hat,
            ordinary_weights,
        )
    }

    fn build_partition_dense_ids(
        dim: usize,
        block_ids: &[usize],
        num_blocks: usize,
        w_hat: Option<&[f64]>,
        ordinary_weights: bool,
    ) -> Result<(Self, usize)> {
        let mut counts = vec![0_usize; num_blocks];
        for &bid in block_ids {
            counts[bid] += 1;
        }
        let mut active_blocks = 0_usize;
        let mut num_multi = 0_usize;
        let mut single_full_block = false;
        for &c in &counts {
            if c > 0 {
                active_blocks += 1;
                if c == dim && dim >= 2 {
                    single_full_block = true;
                }
                if c >= 2 {
                    num_multi += 1;
                }
            }
        }
        if single_full_block {
            return Self::build_constant(dim, w_hat, ordinary_weights);
        }
        if num_multi <= L1_BLOCK_ACC_CAP {
            let mut multi_id = vec![SINGLETON_BLOCK; num_blocks];
            let mut multi_counts = [0_usize; L1_BLOCK_ACC_CAP];
            let mut idx = 0_usize;
            for (b, &c) in counts.iter().enumerate() {
                if c >= 2 {
                    multi_id[b] = idx as u16;
                    multi_counts[idx] = c;
                    idx += 1;
                }
            }
            return Self::build_compact_from_map(
                dim,
                block_ids,
                |b| multi_id[b],
                &multi_counts[..num_multi],
                active_blocks,
                w_hat,
                ordinary_weights,
            );
        }
        Self::build_partition_csr_from_counts(
            dim,
            block_ids,
            &counts,
            active_blocks,
            w_hat,
            ordinary_weights,
        )
    }

    fn build_compact_from_map(
        dim: usize,
        block_ids: &[usize],
        map_block: impl Fn(usize) -> u16,
        multi_counts: &[usize],
        active_blocks: usize,
        w_hat: Option<&[f64]>,
        ordinary_weights: bool,
    ) -> Result<(Self, usize)> {
        let num_multi = multi_counts.len();
        let mut compact_id = Vec::with_capacity(dim);
        let mut stats = Vec::with_capacity(num_multi);

        if let Some(w) = w_hat {
            if ordinary_weights {
                let mut s_hi = [0.0_f64; L1_BLOCK_ACC_CAP];
                let mut s_lo = [0.0_f64; L1_BLOCK_ACC_CAP];
                for (&bid, &wi) in block_ids.iter().zip(w) {
                    let cid = map_block(bid);
                    compact_id.push(cid);
                    if cid != SINGLETON_BLOCK {
                        let b = usize::from(cid);
                        let (s, e) = two_sum(s_hi[b], wi);
                        s_hi[b] = s;
                        s_lo[b] += e;
                    }
                }
                for b in 0..num_multi {
                    stats.push(Self::block_stat_from_ordinary_sum(s_hi[b], s_lo[b]));
                }
            } else {
                for &bid in block_ids {
                    compact_id.push(map_block(bid));
                }
                for (b, &cnt) in multi_counts.iter().enumerate() {
                    let rows = (0..dim).filter(|&i| usize::from(compact_id[i]) == b);
                    stats.push(Self::block_weight_stats(
                        rows,
                        cnt,
                        Some(w),
                        ordinary_weights,
                    )?);
                }
            }
        } else {
            for &bid in block_ids {
                compact_id.push(map_block(bid));
            }
            for &cnt in multi_counts {
                stats.push(Self::block_stat_unweighted(cnt));
            }
        }

        Ok((Self::CompactPartition { compact_id, stats }, active_blocks))
    }

    fn build_partition_csr_from_counts(
        dim: usize,
        block_ids: &[usize],
        counts: &[usize],
        active_blocks: usize,
        w_hat: Option<&[f64]>,
        ordinary_weights: bool,
    ) -> Result<(Self, usize)> {
        let mut multi_id = vec![usize::MAX; counts.len()];
        let mut num_multi = 0_usize;
        let mut block_offsets = Vec::new();
        block_offsets.push(0);
        for (b, &c) in counts.iter().enumerate() {
            if c >= 2 {
                multi_id[b] = num_multi;
                num_multi += 1;
                block_offsets.push(block_offsets[num_multi - 1] + c);
            }
        }
        let total_multi_rows = *block_offsets.last().unwrap_or(&0);
        let mut singleton_rows = Vec::with_capacity(dim - total_multi_rows);
        let mut block_rows = vec![0_usize; total_multi_rows];
        let mut cursor = block_offsets[..num_multi].to_vec();
        for (row, &bid) in block_ids.iter().enumerate() {
            let mb = multi_id[bid];
            if mb == usize::MAX {
                singleton_rows.push(row);
            } else {
                block_rows[cursor[mb]] = row;
                cursor[mb] += 1;
            }
        }
        let mut stats = Vec::with_capacity(num_multi);
        for b in 0..num_multi {
            let rows = &block_rows[block_offsets[b]..block_offsets[b + 1]];
            stats.push(Self::block_weight_stats(
                rows.iter().copied(),
                rows.len(),
                w_hat,
                ordinary_weights,
            )?);
        }
        Ok((
            Self::CsrPartition {
                singleton_rows,
                block_offsets,
                block_rows,
                stats,
            },
            active_blocks,
        ))
    }

    fn build_partition_sparse_ids(
        dim: usize,
        block_ids: &[usize],
        w_hat: Option<&[f64]>,
        ordinary_weights: bool,
    ) -> Result<(Self, usize)> {
        let mut pairs: Vec<(usize, usize)> = block_ids
            .iter()
            .copied()
            .enumerate()
            .map(|(i, b)| (b, i))
            .collect();
        pairs.sort_by_key(|&(b, _)| b);

        let mut singleton_rows = Vec::new();
        let mut block_offsets = vec![0_usize];
        let mut block_rows = Vec::new();
        let mut active_blocks = 0_usize;

        let mut start = 0;
        while start < pairs.len() {
            let b = pairs[start].0;
            let mut end = start + 1;
            while end < pairs.len() && pairs[end].0 == b {
                end += 1;
            }
            active_blocks += 1;
            if end - start == 1 {
                singleton_rows.push(pairs[start].1);
            } else {
                block_rows.extend(pairs[start..end].iter().map(|&(_, r)| r));
                block_offsets.push(block_rows.len());
            }
            start = end;
        }
        singleton_rows.sort_unstable();

        if active_blocks == 1 && singleton_rows.is_empty() {
            return Self::build_constant(dim, w_hat, ordinary_weights);
        }

        let num_multi = block_offsets.len().saturating_sub(1);
        let mut stats = Vec::with_capacity(num_multi);
        for b in 0..num_multi {
            let rows = &block_rows[block_offsets[b]..block_offsets[b + 1]];
            stats.push(Self::block_weight_stats(
                rows.iter().copied(),
                rows.len(),
                w_hat,
                ordinary_weights,
            )?);
        }
        if num_multi <= L1_BLOCK_ACC_CAP {
            let mut compact_id = vec![SINGLETON_BLOCK; dim];
            for b in 0..num_multi {
                let tag = b as u16;
                for &r in &block_rows[block_offsets[b]..block_offsets[b + 1]] {
                    compact_id[r] = tag;
                }
            }
            return Ok((Self::CompactPartition { compact_id, stats }, active_blocks));
        }

        Ok((
            Self::CsrPartition {
                singleton_rows,
                block_offsets,
                block_rows,
                stats,
            },
            active_blocks,
        ))
    }

    #[inline(always)]
    fn apply_rows_2x(
        w_hat: Option<&[f64]>,
        v: &mut [f64],
        len: usize,
        row_at: impl Fn(usize) -> usize,
        st: BlockStat,
    ) {
        let (mut hi, mut lo) = ([0.0_f64; 2], [0.0_f64; 2]);
        let mut k = 0;
        while k + 2 <= len {
            let (r0, r1) = (row_at(k), row_at(k + 1));
            dd_acc_opt(&mut hi[0], &mut lo[0], w_hat.map(|w| w[r0]), v[r0]);
            dd_acc_opt(&mut hi[1], &mut lo[1], w_hat.map(|w| w[r1]), v[r1]);
            k += 2;
        }
        if k < len {
            let r0 = row_at(k);
            dd_acc_opt(&mut hi[0], &mut lo[0], w_hat.map(|w| w[r0]), v[r0]);
        }
        let (nh, eh) = two_sum(hi[0], hi[1]);
        let mu = dd_div_f64(nh, lo[0] + lo[1] + eh, st.s_hi, st.s_lo);
        for idx in 0..len {
            v[row_at(idx)] -= mu;
        }
    }

    /// Apply `(I - P_{\mathcal{E}}^W)` in place on ordinary `v` and simultaneously return
    /// $\|v_{\text{after}}\|_{\hat{W}}^2$ in a single fused pass.
    pub(super) fn apply_slice_fast_with_norm(&self, w_hat: Option<&[f64]>, v: &mut [f64]) -> f64 {
        match self {
            Self::Empty => weighted_sq_fast(w_hat, v),
            Self::Constant(st) => with_fma(
                #[inline(always)]
                || {
                    let len = v.len();
                    let (mut hi, mut lo) = ([0.0_f64; 2], [0.0_f64; 2]);
                    let mut k = 0;
                    if let Some(w) = w_hat {
                        while k + 2 <= len {
                            dd_acc_opt(&mut hi[0], &mut lo[0], Some(w[k]), v[k]);
                            dd_acc_opt(&mut hi[1], &mut lo[1], Some(w[k + 1]), v[k + 1]);
                            k += 2;
                        }
                        if k < len {
                            dd_acc_opt(&mut hi[0], &mut lo[0], Some(w[k]), v[k]);
                        }
                    } else {
                        while k + 2 <= len {
                            dd_acc_opt(&mut hi[0], &mut lo[0], None, v[k]);
                            dd_acc_opt(&mut hi[1], &mut lo[1], None, v[k + 1]);
                            k += 2;
                        }
                        if k < len {
                            dd_acc_opt(&mut hi[0], &mut lo[0], None, v[k]);
                        }
                    }
                    let (nh, eh) = two_sum(hi[0], hi[1]);
                    let mu = dd_div_f64(nh, lo[0] + lo[1] + eh, st.s_hi, st.s_lo);
                    let mut lanes = [0.0_f64; 4];
                    let mut tail = 0.0_f64;
                    if let Some(w) = w_hat {
                        let (wc, wr) = w.as_chunks::<4>();
                        let (vc, vr) = v.as_chunks_mut::<4>();
                        for (wi, vi) in wc.iter().zip(vc) {
                            for l in 0..4 {
                                let val = vi[l] - mu;
                                vi[l] = val;
                                lanes[l] = (wi[l] * val).mul_add(val, lanes[l]);
                            }
                        }
                        for (&wi, vi) in wr.iter().zip(vr) {
                            let val = *vi - mu;
                            *vi = val;
                            tail = (wi * val).mul_add(val, tail);
                        }
                    } else {
                        let (vc, vr) = v.as_chunks_mut::<4>();
                        for vi in vc {
                            for l in 0..4 {
                                let val = vi[l] - mu;
                                vi[l] = val;
                                lanes[l] = val.mul_add(val, lanes[l]);
                            }
                        }
                        for vi in vr {
                            let val = *vi - mu;
                            *vi = val;
                            tail = val.mul_add(val, tail);
                        }
                    }
                    ((lanes[0] + lanes[1]) + (lanes[2] + lanes[3])) + tail
                },
            ),
            Self::CompactPartition { compact_id, stats } => {
                Self::apply_compact_slice_with_norm(compact_id, stats, w_hat, v)
            }
            Self::CsrPartition {
                singleton_rows,
                block_offsets,
                block_rows,
                stats,
            } => {
                for &r in singleton_rows {
                    v[r] = 0.0;
                }
                for (b, &st) in stats.iter().enumerate() {
                    let rows = &block_rows[block_offsets[b]..block_offsets[b + 1]];
                    Self::apply_rows_2x(w_hat, v, rows.len(), |k| rows[k], st);
                }
                weighted_sq_fast(w_hat, v)
            }
        }
    }

    #[inline(never)]
    fn apply_compact_slice_with_norm(
        compact_id: &[u16],
        stats: &[BlockStat],
        w_hat: Option<&[f64]>,
        v: &mut [f64],
    ) -> f64 {
        with_fma(
            #[inline(always)]
            || {
                let mut hi = [0.0_f64; L1_BLOCK_ACC_CAP];
                let mut lo = [0.0_f64; L1_BLOCK_ACC_CAP];
                if let Some(w) = w_hat {
                    for ((&cid, &wi), &vi) in compact_id.iter().zip(w).zip(v.iter()) {
                        if cid != SINGLETON_BLOCK {
                            let b = usize::from(cid);
                            let (s, e) = two_sum(hi[b], wi * vi);
                            hi[b] = s;
                            lo[b] += e;
                        }
                    }
                } else {
                    for (&cid, &vi) in compact_id.iter().zip(v.iter()) {
                        if cid != SINGLETON_BLOCK {
                            let b = usize::from(cid);
                            let (s, e) = two_sum(hi[b], vi);
                            hi[b] = s;
                            lo[b] += e;
                        }
                    }
                }
                let mut mu = [0.0_f64; L1_BLOCK_ACC_CAP];
                for (b, st) in stats.iter().enumerate() {
                    mu[b] = dd_div_f64(hi[b], lo[b], st.s_hi, st.s_lo);
                }
                let mut sq = 0.0_f64;
                if let Some(w) = w_hat {
                    for ((&cid, &wi), slot) in compact_id.iter().zip(w).zip(v.iter_mut()) {
                        let val = if cid == SINGLETON_BLOCK {
                            0.0
                        } else {
                            *slot - mu[usize::from(cid)]
                        };
                        *slot = val;
                        sq = (wi * val).mul_add(val, sq);
                    }
                } else {
                    for (&cid, slot) in compact_id.iter().zip(v.iter_mut()) {
                        let val = if cid == SINGLETON_BLOCK {
                            0.0
                        } else {
                            *slot - mu[usize::from(cid)]
                        };
                        *slot = val;
                        sq = val.mul_add(val, sq);
                    }
                }
                sq
            },
        )
    }

    pub(super) fn apply_slice(
        &self,
        w_hat: Option<&[f64]>,
        ordinary_weights: bool,
        v: &mut [f64],
    ) -> Result<()> {
        if ordinary_weights && all_in_safe_range_slice(v) {
            let _ = self.apply_slice_fast_with_norm(w_hat, v);
            return Ok(());
        }
        match self {
            Self::Empty => Ok(()),
            Self::Constant(st) => Self::apply_extreme_rows(v, 0..v.len(), w_hat, *st),
            Self::CompactPartition { compact_id, stats } => {
                for (i, &cid) in compact_id.iter().enumerate() {
                    if cid == SINGLETON_BLOCK {
                        v[i] = 0.0;
                    }
                }
                let m = v.len();
                for (b, &st) in stats.iter().enumerate() {
                    let rows = (0..m).filter(|&i| usize::from(compact_id[i]) == b);
                    Self::apply_extreme_rows(v, rows, w_hat, st)?;
                }
                Ok(())
            }
            Self::CsrPartition {
                singleton_rows,
                block_offsets,
                block_rows,
                stats,
            } => {
                for &r in singleton_rows {
                    v[r] = 0.0;
                }
                for (b, &st) in stats.iter().enumerate() {
                    let rows = &block_rows[block_offsets[b]..block_offsets[b + 1]];
                    Self::apply_extreme_rows(v, rows.iter().copied(), w_hat, st)?;
                }
                Ok(())
            }
        }
    }

    #[cold]
    fn extreme_mu(
        vals: impl Iterator<Item = (usize, f64)>,
        w_hat: Option<&[f64]>,
        st: BlockStat,
    ) -> Result<Option<(f64, i64)>> {
        let (nm, ne) = scaled_triple_sum(vals.map(|(i, y)| [w_hat.map_or(1.0, |w| w[i]), y, 1.0]))?;
        Ok((nm != 0.0).then(|| (nm / st.den_mant, i64::from(ne) - i64::from(st.den_exp))))
    }

    #[cold]
    fn apply_extreme_rows(
        v: &mut [f64],
        rows: impl Iterator<Item = usize> + Clone,
        w_hat: Option<&[f64]>,
        st: BlockStat,
    ) -> Result<()> {
        if let Some((mm, me)) = Self::extreme_mu(rows.clone().map(|i| (i, v[i])), w_hat, st)? {
            for i in rows {
                v[i] = sub_scaled_value(v[i], mm, me)?;
            }
        }
        Ok(())
    }

    #[cold]
    pub(super) fn apply_mat_col_extreme(
        &self,
        w_hat: Option<&[f64]>,
        mat: &mut MatMut<'_, f64>,
        j: usize,
    ) -> Result<()> {
        let m = mat.nrows();
        match self {
            Self::Empty => Ok(()),
            Self::Constant(st) => {
                if let Some((mm, me)) =
                    Self::extreme_mu((0..m).map(|i| (i, mat[(i, j)])), w_hat, *st)?
                {
                    for i in 0..m {
                        mat[(i, j)] = sub_scaled_value(mat[(i, j)], mm, me)?;
                    }
                }
                Ok(())
            }
            Self::CompactPartition { compact_id, stats } => {
                for (i, &cid) in compact_id.iter().enumerate() {
                    if cid == SINGLETON_BLOCK {
                        mat[(i, j)] = 0.0;
                    }
                }
                for (b, &st) in stats.iter().enumerate() {
                    let rows = (0..m).filter(|&i| usize::from(compact_id[i]) == b);
                    if let Some((mm, me)) =
                        Self::extreme_mu(rows.clone().map(|i| (i, mat[(i, j)])), w_hat, st)?
                    {
                        for i in rows {
                            mat[(i, j)] = sub_scaled_value(mat[(i, j)], mm, me)?;
                        }
                    }
                }
                Ok(())
            }
            Self::CsrPartition {
                singleton_rows,
                block_offsets,
                block_rows,
                stats,
            } => {
                for &r in singleton_rows {
                    mat[(r, j)] = 0.0;
                }
                for (b, &st) in stats.iter().enumerate() {
                    let rows = &block_rows[block_offsets[b]..block_offsets[b + 1]];
                    if let Some((mm, me)) =
                        Self::extreme_mu(rows.iter().map(|&i| (i, mat[(i, j)])), w_hat, st)?
                    {
                        for &i in rows {
                            mat[(i, j)] = sub_scaled_value(mat[(i, j)], mm, me)?;
                        }
                    }
                }
                Ok(())
            }
        }
    }

    /// Project 4 ordinary column slices directly from `src` into `dst` (without pre-copying `dst`),
    /// returning `(orig_sq, tilde_sq)` in 2 sequential AVX2 streams.
    #[inline(never)]
    pub(super) fn project_4cols_from_to(
        &self,
        w_hat: Option<&[f64]>,
        src: [&[f64]; 4],
        dst: [&mut [f64]; 4],
        compute_orig_sq: bool,
    ) -> ([f64; 4], [f64; 4]) {
        let m = src[0].len();
        match self {
            Self::Empty => with_fma(
                #[inline(always)]
                || {
                    let [s0, s1, s2, s3] = src;
                    let [d0, d1, d2, d3] = dst;
                    let mut sq = [0.0_f64; 4];
                    for i in 0..m {
                        let x = [s0[i], s1[i], s2[i], s3[i]];
                        (d0[i], d1[i], d2[i], d3[i]) = (x[0], x[1], x[2], x[3]);
                        let wi = w_hat.map_or(1.0, |w| w[i]);
                        for c in 0..4 {
                            sq[c] = (wi * x[c]).mul_add(x[c], sq[c]);
                        }
                    }
                    (if compute_orig_sq { sq } else { [0.0; 4] }, sq)
                },
            ),
            Self::Constant(st) => with_fma(
                #[inline(always)]
                || {
                    let [s0, s1, s2, s3] = src;
                    let [d0, d1, d2, d3] = dst;
                    let (mut hi, mut lo) = ([0.0_f64; 4], [0.0_f64; 4]);
                    let mut orig_sq = [0.0_f64; 4];
                    for i in 0..m {
                        let x = [s0[i], s1[i], s2[i], s3[i]];
                        let wx = match w_hat {
                            Some(w) => {
                                let wi = w[i];
                                [wi * x[0], wi * x[1], wi * x[2], wi * x[3]]
                            }
                            None => x,
                        };
                        if compute_orig_sq {
                            for c in 0..4 {
                                orig_sq[c] = wx[c].mul_add(x[c], orig_sq[c]);
                            }
                        }
                        dd_acc_4x(&mut hi, &mut lo, wx);
                    }
                    let mu = [0, 1, 2, 3].map(|c| dd_div_f64(hi[c], lo[c], st.s_hi, st.s_lo));
                    let mut tilde_sq = [0.0_f64; 4];
                    for i in 0..m {
                        let tx = [s0[i] - mu[0], s1[i] - mu[1], s2[i] - mu[2], s3[i] - mu[3]];
                        (d0[i], d1[i], d2[i], d3[i]) = (tx[0], tx[1], tx[2], tx[3]);
                        let wi = w_hat.map_or(1.0, |w| w[i]);
                        for c in 0..4 {
                            tilde_sq[c] = (wi * tx[c]).mul_add(tx[c], tilde_sq[c]);
                        }
                    }
                    (orig_sq, tilde_sq)
                },
            ),
            Self::CompactPartition { compact_id, stats } => with_fma(
                #[inline(always)]
                || {
                    let [s0, s1, s2, s3] = src;
                    let [d0, d1, d2, d3] = dst;
                    let mut hi = [[0.0_f64; 4]; L1_BLOCK_ACC_CAP];
                    let mut lo = [[0.0_f64; 4]; L1_BLOCK_ACC_CAP];
                    let mut orig_sq = [0.0_f64; 4];
                    for i in 0..m {
                        let x = [s0[i], s1[i], s2[i], s3[i]];
                        let wx = match w_hat {
                            Some(w) => {
                                let wi = w[i];
                                [wi * x[0], wi * x[1], wi * x[2], wi * x[3]]
                            }
                            None => x,
                        };
                        if compute_orig_sq {
                            for c in 0..4 {
                                orig_sq[c] = wx[c].mul_add(x[c], orig_sq[c]);
                            }
                        }
                        let cid = compact_id[i];
                        if cid != SINGLETON_BLOCK {
                            let b = usize::from(cid);
                            dd_acc_4x(&mut hi[b], &mut lo[b], wx);
                        }
                    }
                    let mut mu = [[0.0_f64; 4]; L1_BLOCK_ACC_CAP];
                    for (b, st) in stats.iter().enumerate() {
                        for c in 0..4 {
                            mu[b][c] = dd_div_f64(hi[b][c], lo[b][c], st.s_hi, st.s_lo);
                        }
                    }
                    let mut tilde_sq = [0.0_f64; 4];
                    for i in 0..m {
                        let cid = compact_id[i];
                        let tx = if cid == SINGLETON_BLOCK {
                            [0.0; 4]
                        } else {
                            let mub = mu[usize::from(cid)];
                            [
                                s0[i] - mub[0],
                                s1[i] - mub[1],
                                s2[i] - mub[2],
                                s3[i] - mub[3],
                            ]
                        };
                        (d0[i], d1[i], d2[i], d3[i]) = (tx[0], tx[1], tx[2], tx[3]);
                        let wi = w_hat.map_or(1.0, |w| w[i]);
                        for c in 0..4 {
                            tilde_sq[c] = (wi * tx[c]).mul_add(tx[c], tilde_sq[c]);
                        }
                    }
                    (orig_sq, tilde_sq)
                },
            ),
            Self::CsrPartition {
                singleton_rows,
                block_offsets,
                block_rows,
                stats,
            } => with_fma(
                #[inline(always)]
                || {
                    let [s0, s1, s2, s3] = src;
                    let [d0, d1, d2, d3] = dst;
                    let orig_sq = if compute_orig_sq {
                        [
                            weighted_sq_fast(w_hat, s0),
                            weighted_sq_fast(w_hat, s1),
                            weighted_sq_fast(w_hat, s2),
                            weighted_sq_fast(w_hat, s3),
                        ]
                    } else {
                        [0.0; 4]
                    };
                    d0.copy_from_slice(s0);
                    d1.copy_from_slice(s1);
                    d2.copy_from_slice(s2);
                    d3.copy_from_slice(s3);
                    for &r in singleton_rows {
                        (d0[r], d1[r], d2[r], d3[r]) = (0.0, 0.0, 0.0, 0.0);
                    }
                    for (b, &st) in stats.iter().enumerate() {
                        let rows = &block_rows[block_offsets[b]..block_offsets[b + 1]];
                        let (mut hi, mut lo) = ([0.0_f64; 4], [0.0_f64; 4]);
                        for &r in rows {
                            let x = [d0[r], d1[r], d2[r], d3[r]];
                            let wx = match w_hat {
                                Some(w) => {
                                    let wr = w[r];
                                    [wr * x[0], wr * x[1], wr * x[2], wr * x[3]]
                                }
                                None => x,
                            };
                            dd_acc_4x(&mut hi, &mut lo, wx);
                        }
                        let mu = [0, 1, 2, 3].map(|c| dd_div_f64(hi[c], lo[c], st.s_hi, st.s_lo));
                        for &r in rows {
                            d0[r] -= mu[0];
                            d1[r] -= mu[1];
                            d2[r] -= mu[2];
                            d3[r] -= mu[3];
                        }
                    }
                    let tilde_sq = [
                        weighted_sq_fast(w_hat, d0),
                        weighted_sq_fast(w_hat, d1),
                        weighted_sq_fast(w_hat, d2),
                        weighted_sq_fast(w_hat, d3),
                    ];
                    (orig_sq, tilde_sq)
                },
            ),
        }
    }

    /// Project an ordinary matrix `y` into `out` and write $\|\tilde{y}_c\|_{\hat{W}}^2$ into
    /// `tilde_sq_out` (`0` heap allocations). When both `y` and `out` are column-major, streams
    /// `y -> out` directly without an intermediate `out.copy_from(y)` pass.
    pub(super) fn project_mat_ordinary_into(
        &self,
        w_hat: Option<&[f64]>,
        y: MatRef<'_, f64>,
        mut out: MatMut<'_, f64>,
        mut tilde_sq_out: Option<&mut [f64]>,
    ) -> Result<()> {
        let (m, ncols) = y.shape();
        if m == 0 || ncols == 0 {
            return Ok(());
        }
        if let Some((y_data, y_cs)) = y.try_strided_col_major()
            && out.is_col_major()
        {
            let full4 = (ncols / 4) * 4;
            let mut c0 = 0_usize;
            while c0 < full4 {
                let s0 = &y_data[c0 * y_cs..c0 * y_cs + m];
                let s1 = &y_data[(c0 + 1) * y_cs..(c0 + 1) * y_cs + m];
                let s2 = &y_data[(c0 + 2) * y_cs..(c0 + 2) * y_cs + m];
                let s3 = &y_data[(c0 + 3) * y_cs..(c0 + 3) * y_cs + m];
                if let Some(dst4) = out.reborrow_mut().col_slices_4_mut(0, c0, m) {
                    let (_, tsq) = self.project_4cols_from_to(w_hat, [s0, s1, s2, s3], dst4, false);
                    if let Some(sq_out) = tilde_sq_out.as_deref_mut() {
                        sq_out[c0..c0 + 4].copy_from_slice(&tsq);
                    }
                }
                c0 += 4;
            }
            for c in full4..ncols {
                let src_c = &y_data[c * y_cs..c * y_cs + m];
                if let Some(dst_c) = out.reborrow_mut().col_slice_mut(0, c, m) {
                    dst_c.copy_from_slice(src_c);
                    let tsq = self.apply_slice_fast_with_norm(w_hat, dst_c);
                    if let Some(sq_out) = tilde_sq_out.as_deref_mut() {
                        sq_out[c] = tsq;
                    }
                }
            }
            return Ok(());
        }

        out.copy_from(y)?;
        self.apply_mat_strided_ordinary(w_hat, &mut out);
        if let Some(sq_out) = tilde_sq_out {
            for (c, slot) in sq_out.iter_mut().enumerate().take(ncols) {
                let mut sum = 0.0_f64;
                for i in 0..m {
                    let v = out[(i, c)];
                    sum = (w_hat.map_or(1.0, |w| w[i]) * v).mul_add(v, sum);
                }
                *slot = sum;
            }
        }
        Ok(())
    }

    fn apply_mat_rows_4x(
        w_hat: Option<&[f64]>,
        mat: &mut MatMut<'_, f64>,
        rows: impl Iterator<Item = usize> + Clone,
        st: BlockStat,
    ) {
        let ncols = mat.ncols();
        let mut j0 = 0;
        while j0 < ncols {
            let kb = (ncols - j0).min(4);
            let (mut hi, mut lo) = ([0.0_f64; 4], [0.0_f64; 4]);
            for r_idx in rows.clone() {
                let wr = w_hat.map(|w| w[r_idx]);
                for c in 0..kb {
                    dd_acc_opt(&mut hi[c], &mut lo[c], wr, mat[(r_idx, j0 + c)]);
                }
            }
            let mu = [0, 1, 2, 3].map(|c| {
                if c < kb {
                    dd_div_f64(hi[c], lo[c], st.s_hi, st.s_lo)
                } else {
                    0.0
                }
            });
            for r_idx in rows.clone() {
                for (c, &muc) in mu[..kb].iter().enumerate() {
                    mat[(r_idx, j0 + c)] -= muc;
                }
            }
            j0 += kb;
        }
    }

    pub(super) fn apply_mat_strided_ordinary(
        &self,
        w_hat: Option<&[f64]>,
        mat: &mut MatMut<'_, f64>,
    ) {
        let (m, ncols) = mat.shape();
        match self {
            Self::Empty => {}
            Self::Constant(st) => Self::apply_mat_rows_4x(w_hat, mat, 0..m, *st),
            Self::CompactPartition { compact_id, stats } => {
                let mut j0 = 0_usize;
                while j0 < ncols {
                    let kb = (ncols - j0).min(4);
                    let mut hi = [[0.0_f64; 4]; L1_BLOCK_ACC_CAP];
                    let mut lo = [[0.0_f64; 4]; L1_BLOCK_ACC_CAP];
                    for (i, &cid) in compact_id.iter().enumerate() {
                        if cid != SINGLETON_BLOCK {
                            let b = usize::from(cid);
                            let wr = w_hat.map(|w| w[i]);
                            for c in 0..kb {
                                dd_acc_opt(&mut hi[b][c], &mut lo[b][c], wr, mat[(i, j0 + c)]);
                            }
                        }
                    }
                    let mut mu = [[0.0_f64; 4]; L1_BLOCK_ACC_CAP];
                    for (b, st) in stats.iter().enumerate() {
                        for c in 0..kb {
                            mu[b][c] = dd_div_f64(hi[b][c], lo[b][c], st.s_hi, st.s_lo);
                        }
                    }
                    for (i, &cid) in compact_id.iter().enumerate() {
                        if cid == SINGLETON_BLOCK {
                            for c in 0..kb {
                                mat[(i, j0 + c)] = 0.0;
                            }
                        } else {
                            let mub = mu[usize::from(cid)];
                            for (c, &muc) in mub[..kb].iter().enumerate() {
                                mat[(i, j0 + c)] -= muc;
                            }
                        }
                    }
                    j0 += kb;
                }
            }
            Self::CsrPartition {
                singleton_rows,
                block_offsets,
                block_rows,
                stats,
            } => {
                for &r_idx in singleton_rows {
                    for j in 0..ncols {
                        mat[(r_idx, j)] = 0.0;
                    }
                }
                for (b, &st) in stats.iter().enumerate() {
                    let rows = &block_rows[block_offsets[b]..block_offsets[b + 1]];
                    Self::apply_mat_rows_4x(w_hat, mat, rows.iter().copied(), st);
                }
            }
        }
    }
}
