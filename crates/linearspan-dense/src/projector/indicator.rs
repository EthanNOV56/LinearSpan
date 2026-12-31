//! 106-bit partition-indicator subspace backend (`(I - P_{\mathcal{E}}^W)`): storage types
//! ([`IndicatorBackend`], [`IndicatorRef`]) and apply kernels supporting L1d-hot sequential
//! 4-column `[f64; 4]` SIMD `two_sum` streaming (both column-major and direct row-major),
//! CSR large-partition gather/scatter, and extreme-scale `scaled_triple_sum` fallback.

#![forbid(unsafe_code)]

use linearspan_blas::blas1::with_fma;
use linearspan_core::{MatMut, MatRef, Result, exact::scaled_triple_sum, two_sum};

use super::{
    L1_BLOCK_ACC_CAP, SINGLETON_BLOCK, all_in_safe_range_slice, dd_acc_4x, dd_acc_opt, dd_div_f64,
    sub_scaled_value, weighted_sq_fast_inner,
};

#[derive(Debug, Clone, Copy)]
pub(super) struct BlockStat {
    pub(super) s_hi: f64,
    pub(super) s_lo: f64,
    pub(super) den_mant: f64,
    pub(super) den_exp: i32,
}

impl BlockStat {
    #[inline(always)]
    pub(super) fn read_at(buf: &[f64], b: usize) -> Self {
        let base = b * 4;
        Self {
            s_hi: buf[base],
            s_lo: buf[base + 1],
            den_mant: buf[base + 2],
            den_exp: buf[base + 3] as i32,
        }
    }

    #[inline(always)]
    pub(super) fn write_at(self, buf: &mut [f64], b: usize) {
        let base = b * 4;
        buf[base] = self.s_hi;
        buf[base + 1] = self.s_lo;
        buf[base + 2] = self.den_mant;
        buf[base + 3] = f64::from(self.den_exp);
    }
}

#[derive(Debug, Clone)]
pub(super) enum IndicatorBackend {
    Empty,
    Constant(BlockStat),
    /// Sequential-stream partition for `num_multi <= L1_BLOCK_ACC_CAP` (`256` multi-row blocks).
    CompactPartition {
        compact_id: Vec<u16>,
        /// Flat `4 * num_multi` `[s_hi, s_lo, den_mant, f64::from(den_exp)]` entries.
        stats: Vec<f64>,
    },
    /// CSR partition for `num_multi > L1_BLOCK_ACC_CAP`.
    CsrPartition {
        singleton_rows: Vec<usize>,
        block_offsets: Vec<usize>,
        block_rows: Vec<usize>,
        /// Flat `4 * num_multi` `[s_hi, s_lo, den_mant, f64::from(den_exp)]` entries.
        stats: Vec<f64>,
    },
}

#[derive(Debug, Clone, Copy)]
pub(super) enum IndicatorRef<'a> {
    Empty,
    Constant(BlockStat),
    CompactPartition {
        compact_id: &'a [u16],
        stats: &'a [f64],
    },
    CsrPartition {
        singleton_rows: &'a [usize],
        block_offsets: &'a [usize],
        block_rows: &'a [usize],
        stats: &'a [f64],
    },
}

impl IndicatorBackend {
    #[inline]
    pub(super) fn as_ref(&self) -> IndicatorRef<'_> {
        match self {
            Self::Empty => IndicatorRef::Empty,
            Self::Constant(st) => IndicatorRef::Constant(*st),
            Self::CompactPartition { compact_id, stats } => {
                IndicatorRef::CompactPartition { compact_id, stats }
            }
            Self::CsrPartition {
                singleton_rows,
                block_offsets,
                block_rows,
                stats,
            } => IndicatorRef::CsrPartition {
                singleton_rows,
                block_offsets,
                block_rows,
                stats,
            },
        }
    }
}

impl IndicatorRef<'_> {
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

    /// Inner fused `(I - P_{\mathcal{E}}^W)` + $\|v_{\text{after}}\|_{\hat{W}}^2$ intended to
    /// run inside an enclosing `with_fma` block.
    #[inline(always)]
    fn apply_slice_fast_with_norm_inner(self, w_hat: Option<&[f64]>, v: &mut [f64]) -> f64 {
        match self {
            Self::Empty => weighted_sq_fast_inner(w_hat, v),
            Self::Constant(st) => {
                let len = v.len();
                let (mut hi, mut lo) = ([0.0_f64; 2], [0.0_f64; 2]);
                let mut k = 0;
                while k + 2 <= len {
                    dd_acc_opt(&mut hi[0], &mut lo[0], w_hat.map(|w| w[k]), v[k]);
                    dd_acc_opt(&mut hi[1], &mut lo[1], w_hat.map(|w| w[k + 1]), v[k + 1]);
                    k += 2;
                }
                if k < len {
                    dd_acc_opt(&mut hi[0], &mut lo[0], w_hat.map(|w| w[k]), v[k]);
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
            }
            Self::CompactPartition { compact_id, stats } => {
                let (mut hi, mut lo) = ([0.0_f64; L1_BLOCK_ACC_CAP], [0.0_f64; L1_BLOCK_ACC_CAP]);
                for (i, (&cid, &vi)) in compact_id.iter().zip(v.iter()).enumerate() {
                    if cid != SINGLETON_BLOCK {
                        let b = usize::from(cid);
                        let term = match w_hat {
                            Some(w) => w[i] * vi,
                            None => vi,
                        };
                        let (s, e) = two_sum(hi[b], term);
                        hi[b] = s;
                        lo[b] += e;
                    }
                }
                let mut mu = [0.0_f64; L1_BLOCK_ACC_CAP];
                let num_multi = stats.len() / 4;
                for b in 0..num_multi {
                    let st = BlockStat::read_at(stats, b);
                    mu[b] = dd_div_f64(hi[b], lo[b], st.s_hi, st.s_lo);
                }
                let mut sq = 0.0_f64;
                for (i, (&cid, slot)) in compact_id.iter().zip(v.iter_mut()).enumerate() {
                    let val = if cid == SINGLETON_BLOCK {
                        0.0
                    } else {
                        *slot - mu[usize::from(cid)]
                    };
                    *slot = val;
                    let wi = w_hat.map_or(1.0, |w| w[i]);
                    sq = (wi * val).mul_add(val, sq);
                }
                sq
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
                let num_multi = stats.len() / 4;
                for b in 0..num_multi {
                    let st = BlockStat::read_at(stats, b);
                    let rows = &block_rows[block_offsets[b]..block_offsets[b + 1]];
                    Self::apply_rows_2x(w_hat, v, rows.len(), |k| rows[k], st);
                }
                weighted_sq_fast_inner(w_hat, v)
            }
        }
    }

    /// Apply `(I - P_{\mathcal{E}}^W)` in place on ordinary `v` and simultaneously return
    /// $\|v_{\text{after}}\|_{\hat{W}}^2$ in a single fused pass.
    #[inline(never)]
    pub(super) fn apply_slice_fast_with_norm(self, w_hat: Option<&[f64]>, v: &mut [f64]) -> f64 {
        with_fma(
            #[inline(always)]
            || self.apply_slice_fast_with_norm_inner(w_hat, v),
        )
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
    fn apply_extreme_with<C: ?Sized>(
        self,
        w_hat: Option<&[f64]>,
        m: usize,
        ctx: &mut C,
        get: impl Fn(&C, usize) -> f64,
        set: impl Fn(&mut C, usize, f64),
    ) -> Result<()> {
        match self {
            Self::Empty => Ok(()),
            Self::Constant(st) => {
                if let Some((mm, me)) =
                    Self::extreme_mu((0..m).map(|i| (i, get(ctx, i))), w_hat, st)?
                {
                    for i in 0..m {
                        let val = sub_scaled_value(get(ctx, i), mm, me)?;
                        set(ctx, i, val);
                    }
                }
                Ok(())
            }
            Self::CompactPartition { compact_id, stats } => {
                for (i, &cid) in compact_id.iter().enumerate() {
                    if cid == SINGLETON_BLOCK {
                        set(ctx, i, 0.0);
                    }
                }
                for b in 0..(stats.len() / 4) {
                    let st = BlockStat::read_at(stats, b);
                    let rows = (0..m).filter(|&i| usize::from(compact_id[i]) == b);
                    if let Some((mm, me)) =
                        Self::extreme_mu(rows.clone().map(|i| (i, get(ctx, i))), w_hat, st)?
                    {
                        for i in rows {
                            let val = sub_scaled_value(get(ctx, i), mm, me)?;
                            set(ctx, i, val);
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
                    set(ctx, r, 0.0);
                }
                for b in 0..(stats.len() / 4) {
                    let st = BlockStat::read_at(stats, b);
                    let rows = &block_rows[block_offsets[b]..block_offsets[b + 1]];
                    if let Some((mm, me)) =
                        Self::extreme_mu(rows.iter().map(|&i| (i, get(ctx, i))), w_hat, st)?
                    {
                        for &i in rows {
                            let val = sub_scaled_value(get(ctx, i), mm, me)?;
                            set(ctx, i, val);
                        }
                    }
                }
                Ok(())
            }
        }
    }

    pub(super) fn apply_slice(
        self,
        w_hat: Option<&[f64]>,
        ordinary_weights: bool,
        v: &mut [f64],
    ) -> Result<()> {
        if ordinary_weights && all_in_safe_range_slice(v) {
            let _ = self.apply_slice_fast_with_norm(w_hat, v);
            return Ok(());
        }
        let m = v.len();
        self.apply_extreme_with(w_hat, m, v, |s, i| s[i], |s, i, val| s[i] = val)
    }

    #[cold]
    pub(super) fn apply_mat_col_extreme(
        self,
        w_hat: Option<&[f64]>,
        mat: &mut MatMut<'_, f64>,
        j: usize,
    ) -> Result<()> {
        let m = mat.nrows();
        self.apply_extreme_with(w_hat, m, mat, |s, i| s[(i, j)], |s, i, val| s[(i, j)] = val)
    }

    #[inline(always)]
    fn project_4cols_impl(
        self,
        w_hat: Option<&[f64]>,
        m: usize,
        load_row: impl Fn(usize) -> [f64; 4],
        dst: [&mut [f64]; 4],
        compute_orig_sq: bool,
    ) -> ([f64; 4], [f64; 4]) {
        let [d0, d1, d2, d3] = dst;
        match self {
            Self::Empty => {
                let mut sq = [0.0_f64; 4];
                for i in 0..m {
                    let x = load_row(i);
                    (d0[i], d1[i], d2[i], d3[i]) = (x[0], x[1], x[2], x[3]);
                    let wi = w_hat.map_or(1.0, |w| w[i]);
                    for c in 0..4 {
                        sq[c] = (wi * x[c]).mul_add(x[c], sq[c]);
                    }
                }
                (if compute_orig_sq { sq } else { [0.0; 4] }, sq)
            }
            Self::Constant(st) => {
                let (mut hi, mut lo, mut orig_sq) = ([0.0_f64; 4], [0.0_f64; 4], [0.0_f64; 4]);
                for i in 0..m {
                    let x = load_row(i);
                    let wx = match w_hat {
                        Some(w) => [w[i] * x[0], w[i] * x[1], w[i] * x[2], w[i] * x[3]],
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
                    let x = load_row(i);
                    let tx = [x[0] - mu[0], x[1] - mu[1], x[2] - mu[2], x[3] - mu[3]];
                    (d0[i], d1[i], d2[i], d3[i]) = (tx[0], tx[1], tx[2], tx[3]);
                    let wi = w_hat.map_or(1.0, |w| w[i]);
                    for c in 0..4 {
                        tilde_sq[c] = (wi * tx[c]).mul_add(tx[c], tilde_sq[c]);
                    }
                }
                (orig_sq, tilde_sq)
            }
            Self::CompactPartition { compact_id, stats } => {
                let mut hi = [[0.0_f64; 4]; L1_BLOCK_ACC_CAP];
                let mut lo = [[0.0_f64; 4]; L1_BLOCK_ACC_CAP];
                let mut orig_sq = [0.0_f64; 4];
                for i in 0..m {
                    let x = load_row(i);
                    let wx = match w_hat {
                        Some(w) => [w[i] * x[0], w[i] * x[1], w[i] * x[2], w[i] * x[3]],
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
                for b in 0..(stats.len() / 4) {
                    let st = BlockStat::read_at(stats, b);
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
                        let x = load_row(i);
                        let mub = mu[usize::from(cid)];
                        [x[0] - mub[0], x[1] - mub[1], x[2] - mub[2], x[3] - mub[3]]
                    };
                    (d0[i], d1[i], d2[i], d3[i]) = (tx[0], tx[1], tx[2], tx[3]);
                    let wi = w_hat.map_or(1.0, |w| w[i]);
                    for c in 0..4 {
                        tilde_sq[c] = (wi * tx[c]).mul_add(tx[c], tilde_sq[c]);
                    }
                }
                (orig_sq, tilde_sq)
            }
            Self::CsrPartition {
                singleton_rows,
                block_offsets,
                block_rows,
                stats,
            } => {
                let mut orig_sq = [0.0_f64; 4];
                for i in 0..m {
                    let x = load_row(i);
                    (d0[i], d1[i], d2[i], d3[i]) = (x[0], x[1], x[2], x[3]);
                    if compute_orig_sq {
                        let wi = w_hat.map_or(1.0, |w| w[i]);
                        for c in 0..4 {
                            orig_sq[c] = (wi * x[c]).mul_add(x[c], orig_sq[c]);
                        }
                    }
                }
                for &r in singleton_rows {
                    (d0[r], d1[r], d2[r], d3[r]) = (0.0, 0.0, 0.0, 0.0);
                }
                for b in 0..(stats.len() / 4) {
                    let st = BlockStat::read_at(stats, b);
                    let rows = &block_rows[block_offsets[b]..block_offsets[b + 1]];
                    let (mut hi, mut lo) = ([0.0_f64; 4], [0.0_f64; 4]);
                    for &r in rows {
                        let x = [d0[r], d1[r], d2[r], d3[r]];
                        let wx = match w_hat {
                            Some(w) => [w[r] * x[0], w[r] * x[1], w[r] * x[2], w[r] * x[3]],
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
                    weighted_sq_fast_inner(w_hat, d0),
                    weighted_sq_fast_inner(w_hat, d1),
                    weighted_sq_fast_inner(w_hat, d2),
                    weighted_sq_fast_inner(w_hat, d3),
                ];
                (orig_sq, tilde_sq)
            }
        }
    }

    /// Exact single-column lane projection equivalent to [`Self::project_4cols_impl`] (bit-for-bit
    /// identical reduction order in `i` for every indicator backend), writing `(I - P_{\mathcal{E}}^W) x`
    /// into `dst` and returning `(orig_sq, tilde_sq)`.
    #[inline(always)]
    fn project_1col_build_impl(
        self,
        w_hat: Option<&[f64]>,
        m: usize,
        load: impl Fn(usize) -> f64,
        dst: &mut [f64],
    ) -> (f64, f64) {
        match self {
            Self::Empty => {
                let mut sq = 0.0_f64;
                for (i, slot) in dst.iter_mut().enumerate().take(m) {
                    let x = load(i);
                    *slot = x;
                    let wi = w_hat.map_or(1.0, |w| w[i]);
                    sq = (wi * x).mul_add(x, sq);
                }
                (sq, sq)
            }
            Self::Constant(st) => {
                let (mut hi, mut lo, mut orig_sq) = (0.0_f64, 0.0_f64, 0.0_f64);
                for i in 0..m {
                    let x = load(i);
                    let wx = match w_hat {
                        Some(w) => w[i] * x,
                        None => x,
                    };
                    orig_sq = wx.mul_add(x, orig_sq);
                    let (s, e) = two_sum(hi, wx);
                    hi = s;
                    lo += e;
                }
                let mu = dd_div_f64(hi, lo, st.s_hi, st.s_lo);
                let mut tilde_sq = 0.0_f64;
                for (i, slot) in dst.iter_mut().enumerate().take(m) {
                    let tx = load(i) - mu;
                    *slot = tx;
                    let wi = w_hat.map_or(1.0, |w| w[i]);
                    tilde_sq = (wi * tx).mul_add(tx, tilde_sq);
                }
                (orig_sq, tilde_sq)
            }
            Self::CompactPartition { compact_id, stats } => {
                let mut hi = [0.0_f64; L1_BLOCK_ACC_CAP];
                let mut lo = [0.0_f64; L1_BLOCK_ACC_CAP];
                let mut orig_sq = 0.0_f64;
                for (i, &cid) in compact_id.iter().enumerate() {
                    let x = load(i);
                    let wx = match w_hat {
                        Some(w) => w[i] * x,
                        None => x,
                    };
                    orig_sq = wx.mul_add(x, orig_sq);
                    if cid != SINGLETON_BLOCK {
                        let b = usize::from(cid);
                        let (s, e) = two_sum(hi[b], wx);
                        hi[b] = s;
                        lo[b] += e;
                    }
                }
                let mut mu = [0.0_f64; L1_BLOCK_ACC_CAP];
                for b in 0..(stats.len() / 4) {
                    let st = BlockStat::read_at(stats, b);
                    mu[b] = dd_div_f64(hi[b], lo[b], st.s_hi, st.s_lo);
                }
                let mut tilde_sq = 0.0_f64;
                for (i, (&cid, slot)) in compact_id.iter().zip(dst.iter_mut()).enumerate() {
                    let tx = if cid == SINGLETON_BLOCK {
                        0.0
                    } else {
                        load(i) - mu[usize::from(cid)]
                    };
                    *slot = tx;
                    let wi = w_hat.map_or(1.0, |w| w[i]);
                    tilde_sq = (wi * tx).mul_add(tx, tilde_sq);
                }
                (orig_sq, tilde_sq)
            }
            Self::CsrPartition {
                singleton_rows,
                block_offsets,
                block_rows,
                stats,
            } => {
                let mut orig_sq = 0.0_f64;
                for (i, slot) in dst.iter_mut().enumerate().take(m) {
                    let x = load(i);
                    *slot = x;
                    let wi = w_hat.map_or(1.0, |w| w[i]);
                    orig_sq = (wi * x).mul_add(x, orig_sq);
                }
                for &r in singleton_rows {
                    dst[r] = 0.0;
                }
                for b in 0..(stats.len() / 4) {
                    let st = BlockStat::read_at(stats, b);
                    let rows = &block_rows[block_offsets[b]..block_offsets[b + 1]];
                    let (mut hi, mut lo) = (0.0_f64, 0.0_f64);
                    for &r in rows {
                        let x = dst[r];
                        let wx = match w_hat {
                            Some(w) => w[r] * x,
                            None => x,
                        };
                        let (s, e) = two_sum(hi, wx);
                        hi = s;
                        lo += e;
                    }
                    let mu = dd_div_f64(hi, lo, st.s_hi, st.s_lo);
                    for &r in rows {
                        dst[r] -= mu;
                    }
                }
                let tilde_sq = weighted_sq_fast_inner(w_hat, dst);
                (orig_sq, tilde_sq)
            }
        }
    }

    /// Project a single ordinary column slice `src` directly into `dst` with exact `0`-ULP parity
    /// against each lane of [`Self::project_4cols_from_to`], returning `(orig_sq, tilde_sq)`.
    #[inline(never)]
    pub(super) fn project_1col_build_from_to(
        self,
        w_hat: Option<&[f64]>,
        src: &[f64],
        dst: &mut [f64],
    ) -> (f64, f64) {
        let m = src.len();
        with_fma(
            #[inline(always)]
            || {
                self.project_1col_build_impl(
                    w_hat,
                    m,
                    #[inline(always)]
                    |i| src[i],
                    dst,
                )
            },
        )
    }

    /// Project a single column `col` of a strided row-major buffer directly into `dst` with exact
    /// `0`-ULP parity against [`Self::project_1col_build_from_to`].
    #[inline(never)]
    fn project_1col_build_row_major_into(
        self,
        w_hat: Option<&[f64]>,
        src: &[f64],
        row_stride: usize,
        col: usize,
        dst: &mut [f64],
    ) -> (f64, f64) {
        let m = dst.len();
        with_fma(
            #[inline(always)]
            || {
                self.project_1col_build_impl(
                    w_hat,
                    m,
                    #[inline(always)]
                    |i| src[i * row_stride + col],
                    dst,
                )
            },
        )
    }

    /// Project column `col` of an arbitrary-layout ordinary matrix `mat` directly into `dst` with
    /// exact `0`-ULP parity against [`Self::project_1col_build_from_to`].
    pub(super) fn project_1col_build_mat_col_into(
        self,
        w_hat: Option<&[f64]>,
        mat: MatRef<'_, f64>,
        col: usize,
        dst: &mut [f64],
    ) -> (f64, f64) {
        let m = dst.len();
        if let Some((data, cs)) = mat.try_strided_col_major() {
            return self.project_1col_build_from_to(w_hat, &data[col * cs..col * cs + m], dst);
        }
        if let Some((data, rs)) = mat.try_strided_row_major() {
            return self.project_1col_build_row_major_into(w_hat, data, rs, col, dst);
        }
        with_fma(
            #[inline(always)]
            || {
                self.project_1col_build_impl(
                    w_hat,
                    m,
                    #[inline(always)]
                    |i| mat[(i, col)],
                    dst,
                )
            },
        )
    }

    /// Project 4 ordinary column-major slices directly from `src` into `dst` (without pre-copying
    /// `dst`), returning `(orig_sq, tilde_sq)` in 2 sequential AVX2 streams.
    #[inline(never)]
    pub(super) fn project_4cols_from_to(
        self,
        w_hat: Option<&[f64]>,
        src: [&[f64]; 4],
        dst: [&mut [f64]; 4],
        compute_orig_sq: bool,
    ) -> ([f64; 4], [f64; 4]) {
        let m = src[0].len();
        let [s0, s1, s2, s3] = src;
        with_fma(
            #[inline(always)]
            || {
                self.project_4cols_impl(
                    w_hat,
                    m,
                    #[inline(always)]
                    |i| [s0[i], s1[i], s2[i], s3[i]],
                    dst,
                    compute_orig_sq,
                )
            },
        )
    }

    /// Project 4 contiguous columns `j0..j0 + 4` of a strided row-major source buffer directly
    /// into column-major `dst` slices (`0` intermediate copy), returning `(orig_sq, tilde_sq)`.
    #[inline(never)]
    pub(super) fn project_4cols_row_major_into(
        self,
        w_hat: Option<&[f64]>,
        src: &[f64],
        row_stride: usize,
        j0: usize,
        dst: [&mut [f64]; 4],
        compute_orig_sq: bool,
    ) -> ([f64; 4], [f64; 4]) {
        let m = dst[0].len();
        with_fma(
            #[inline(always)]
            || {
                self.project_4cols_impl(
                    w_hat,
                    m,
                    #[inline(always)]
                    |i| {
                        let row = &src[i * row_stride + j0..i * row_stride + j0 + 4];
                        [row[0], row[1], row[2], row[3]]
                    },
                    dst,
                    compute_orig_sq,
                )
            },
        )
    }

    /// Project an ordinary matrix `y` into `out` and write $\|\tilde{y}_c\|_{\hat{W}}^2$ into
    /// `tilde_sq_out` (`0` heap allocations). Streams `y -> out` directly without an intermediate
    /// `out.copy_from(y)` pass when `out` is column-major and `y` is strided column- or row-major.
    pub(super) fn project_mat_ordinary_into(
        self,
        w_hat: Option<&[f64]>,
        y: MatRef<'_, f64>,
        mut out: MatMut<'_, f64>,
        mut tilde_sq_out: Option<&mut [f64]>,
    ) -> Result<()> {
        let (m, ncols) = y.shape();
        if m == 0 || ncols == 0 {
            return Ok(());
        }
        if out.is_col_major()
            && (y.try_strided_col_major().is_some() || y.try_strided_row_major().is_some())
        {
            let full4 = (ncols / 4) * 4;
            let mut c0 = 0_usize;
            while c0 < full4 {
                if let Some(dst4) = out.reborrow_mut().col_slices_4_mut(0, c0, m) {
                    let (_, tsq) = if let Some((yd, cs)) = y.try_strided_col_major() {
                        let cols = [0, 1, 2, 3].map(|k| &yd[(c0 + k) * cs..(c0 + k) * cs + m]);
                        self.project_4cols_from_to(w_hat, cols, dst4, false)
                    } else if let Some((yd, rs)) = y.try_strided_row_major() {
                        self.project_4cols_row_major_into(w_hat, yd, rs, c0, dst4, false)
                    } else {
                        ([0.0; 4], [0.0; 4])
                    };
                    if let Some(sq_out) = tilde_sq_out.as_deref_mut() {
                        sq_out[c0..c0 + 4].copy_from_slice(&tsq);
                    }
                }
                c0 += 4;
            }
            for c in full4..ncols {
                if let Some(dst_c) = out.reborrow_mut().col_slice_mut(0, c, m) {
                    if let Some((yd, cs)) = y.try_strided_col_major() {
                        dst_c.copy_from_slice(&yd[c * cs..c * cs + m]);
                    } else if let Some((yd, rs)) = y.try_strided_row_major() {
                        for (i, slot) in dst_c.iter_mut().enumerate() {
                            *slot = yd[i * rs + c];
                        }
                    }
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

    /// Project 4 ordinary column-major slices **in place** inside a single `with_fma` block,
    /// returning `tilde_sq` with exact `0`-ULP bitwise parity against [`Self::project_4cols_from_to`].
    #[inline(never)]
    fn project_4cols_in_place(self, w_hat: Option<&[f64]>, dst: [&mut [f64]; 4]) -> [f64; 4] {
        let [d0, d1, d2, d3] = dst;
        let m = d0.len();
        with_fma(
            #[inline(always)]
            || match self {
                Self::Empty => {
                    let mut sq = [0.0_f64; 4];
                    for i in 0..m {
                        let x = [d0[i], d1[i], d2[i], d3[i]];
                        let wi = w_hat.map_or(1.0, |w| w[i]);
                        for c in 0..4 {
                            sq[c] = (wi * x[c]).mul_add(x[c], sq[c]);
                        }
                    }
                    sq
                }
                Self::Constant(st) => {
                    let (mut hi, mut lo) = ([0.0_f64; 4], [0.0_f64; 4]);
                    for i in 0..m {
                        let x = [d0[i], d1[i], d2[i], d3[i]];
                        let wx = match w_hat {
                            Some(w) => [w[i] * x[0], w[i] * x[1], w[i] * x[2], w[i] * x[3]],
                            None => x,
                        };
                        dd_acc_4x(&mut hi, &mut lo, wx);
                    }
                    let mu = [0, 1, 2, 3].map(|c| dd_div_f64(hi[c], lo[c], st.s_hi, st.s_lo));
                    let mut tilde_sq = [0.0_f64; 4];
                    for i in 0..m {
                        let tx = [d0[i] - mu[0], d1[i] - mu[1], d2[i] - mu[2], d3[i] - mu[3]];
                        (d0[i], d1[i], d2[i], d3[i]) = (tx[0], tx[1], tx[2], tx[3]);
                        let wi = w_hat.map_or(1.0, |w| w[i]);
                        for c in 0..4 {
                            tilde_sq[c] = (wi * tx[c]).mul_add(tx[c], tilde_sq[c]);
                        }
                    }
                    tilde_sq
                }
                Self::CompactPartition { compact_id, stats } => {
                    let mut hi = [[0.0_f64; 4]; L1_BLOCK_ACC_CAP];
                    let mut lo = [[0.0_f64; 4]; L1_BLOCK_ACC_CAP];
                    for i in 0..m {
                        let x = [d0[i], d1[i], d2[i], d3[i]];
                        let wx = match w_hat {
                            Some(w) => [w[i] * x[0], w[i] * x[1], w[i] * x[2], w[i] * x[3]],
                            None => x,
                        };
                        let cid = compact_id[i];
                        if cid != SINGLETON_BLOCK {
                            let b = usize::from(cid);
                            dd_acc_4x(&mut hi[b], &mut lo[b], wx);
                        }
                    }
                    let mut mu = [[0.0_f64; 4]; L1_BLOCK_ACC_CAP];
                    for b in 0..(stats.len() / 4) {
                        let st = BlockStat::read_at(stats, b);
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
                                d0[i] - mub[0],
                                d1[i] - mub[1],
                                d2[i] - mub[2],
                                d3[i] - mub[3],
                            ]
                        };
                        (d0[i], d1[i], d2[i], d3[i]) = (tx[0], tx[1], tx[2], tx[3]);
                        let wi = w_hat.map_or(1.0, |w| w[i]);
                        for c in 0..4 {
                            tilde_sq[c] = (wi * tx[c]).mul_add(tx[c], tilde_sq[c]);
                        }
                    }
                    tilde_sq
                }
                Self::CsrPartition {
                    singleton_rows,
                    block_offsets,
                    block_rows,
                    stats,
                } => {
                    for &r in singleton_rows {
                        (d0[r], d1[r], d2[r], d3[r]) = (0.0, 0.0, 0.0, 0.0);
                    }
                    for b in 0..(stats.len() / 4) {
                        let st = BlockStat::read_at(stats, b);
                        let rows = &block_rows[block_offsets[b]..block_offsets[b + 1]];
                        let (mut hi, mut lo) = ([0.0_f64; 4], [0.0_f64; 4]);
                        for &r in rows {
                            let x = [d0[r], d1[r], d2[r], d3[r]];
                            let wx = match w_hat {
                                Some(w) => [w[r] * x[0], w[r] * x[1], w[r] * x[2], w[r] * x[3]],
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
                    [
                        weighted_sq_fast_inner(w_hat, d0),
                        weighted_sq_fast_inner(w_hat, d1),
                        weighted_sq_fast_inner(w_hat, d2),
                        weighted_sq_fast_inner(w_hat, d3),
                    ]
                }
            },
        )
    }

    /// Project an ordinary matrix `y_inout` **in place** and write $\|\tilde{y}_c\|_{\hat{W}}^2$
    /// into `tilde_sq_out` (`0` heap allocations, `0` extra matrix copy), preserving exact `0`-ULP
    /// bitwise parity with [`Self::project_mat_ordinary_into`].
    pub(super) fn project_mat_ordinary_in_place(
        self,
        w_hat: Option<&[f64]>,
        mut y_inout: MatMut<'_, f64>,
        mut tilde_sq_out: Option<&mut [f64]>,
    ) {
        let (m, ncols) = y_inout.shape();
        if m == 0 || ncols == 0 {
            return;
        }
        if matches!(self, Self::Empty) && tilde_sq_out.is_none() {
            return;
        }
        if y_inout.is_col_major() {
            let full4 = (ncols / 4) * 4;
            let mut c0 = 0_usize;
            while c0 < full4 {
                if let Some(dst4) = y_inout.reborrow_mut().col_slices_4_mut(0, c0, m) {
                    let tsq = self.project_4cols_in_place(w_hat, dst4);
                    if let Some(sq_out) = tilde_sq_out.as_deref_mut() {
                        sq_out[c0..c0 + 4].copy_from_slice(&tsq);
                    }
                }
                c0 += 4;
            }
            for c in full4..ncols {
                if let Some(dst_c) = y_inout.reborrow_mut().col_slice_mut(0, c, m) {
                    let tsq = self.apply_slice_fast_with_norm(w_hat, dst_c);
                    if let Some(sq_out) = tilde_sq_out.as_deref_mut() {
                        sq_out[c] = tsq;
                    }
                }
            }
            return;
        }

        self.apply_mat_strided_ordinary(w_hat, &mut y_inout);
        if let Some(sq_out) = tilde_sq_out {
            for (c, slot) in sq_out.iter_mut().enumerate().take(ncols) {
                let mut sum = 0.0_f64;
                for i in 0..m {
                    let v = y_inout[(i, c)];
                    sum = (w_hat.map_or(1.0, |w| w[i]) * v).mul_add(v, sum);
                }
                *slot = sum;
            }
        }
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
        self,
        w_hat: Option<&[f64]>,
        mat: &mut MatMut<'_, f64>,
    ) {
        let (m, ncols) = mat.shape();
        match self {
            Self::Empty => {}
            Self::Constant(st) => Self::apply_mat_rows_4x(w_hat, mat, 0..m, st),
            Self::CompactPartition { compact_id, stats } => {
                let num_multi = stats.len() / 4;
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
                    for b in 0..num_multi {
                        let st = BlockStat::read_at(stats, b);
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
                for b in 0..(stats.len() / 4) {
                    let st = BlockStat::read_at(stats, b);
                    let rows = &block_rows[block_offsets[b]..block_offsets[b + 1]];
                    Self::apply_mat_rows_4x(w_hat, mat, rows.iter().copied(), st);
                }
            }
        }
    }
}
