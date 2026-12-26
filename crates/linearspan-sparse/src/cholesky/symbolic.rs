//! Reusable symbolic analysis ([`SymbolicSparseCholesky`]) for sparse Cholesky factorization
//! ($P D A D P^\top = L L^\top$), including adaptive roofline selection between 4-column exact
//! simplicial panels and relaxed supernodal BLAS-3 panels.

use std::sync::Arc;

use linearspan_blas::blas3::{
    gemm_workspace_bytes, gemmt_workspace_bytes, syrk_lower_workspace_bytes,
};
use linearspan_core::minor::{CertifiedColumn, PivotProbe};
use linearspan_core::norm::scale_by_pow2_exp;
use linearspan_core::{Error, Par, Result, Workspace};

use crate::amd::{
    DEFAULT_AMD_DENSE_FACTOR, NONE, SymbolicCholesky, lower_symbolic_with_dense_factor,
    resolve_dense_threshold,
};
use crate::csc::CscView;
use crate::{filled_vec, neumaier_add, reserve_len};

/// Maximum columns per relaxed supernode (`256`), keeping each `n_s × n_s` diagonal block `L_11`
/// strictly L2-cache resident (`<= 512 KiB`) while preserving wide AVX2+FMA BLAS-3 panels (`32 × MR`)
/// and bounded `Workspace` `mmap` footprint.
pub(crate) const MAX_SUPER_COLS: usize = 256;

/// Strip width for non-contiguous frontal Schur-complement assembly (`72 = 12 * NR`, an exact
/// multiple of the 6-column AVX2 GEMM microkernel that keeps `contrib_buf <= m_d * 72` L2-resident
/// alongside packed `A`/`B` panels while cutting workspace page-fault footprint).
pub(crate) const CONTRIB_STRIP_NB: usize = 72;

/// High-bit tag in `sn_init_off` distinguishing off-diagonal `L_21` entries (`loc_c * m_s + off_r`)
/// assembled directly inside `l21_buf` from diagonal-block `L_11` entries (`loc_c * n_s + loc_r`).
pub(crate) const L21_INIT_TAG: u32 = 0x8000_0000;

/// Maximum run descriptors cached on the stack (`64 * 8 = 512` bytes) for AVX2 slice-vectorized
/// `L_21` row-run subtraction across 3D separator subfaces.
pub(crate) const MAX_STACK_RUNS: usize = 64;

/// Compress strictly increasing local row indices `rel` into `(dst_start, run_len)` contiguous
/// spans if `rel` decomposes into at most `MAX_STACK_RUNS` intervals.
#[inline(always)]
pub(crate) fn encode_row_runs(
    rel: &[u32],
    runs: &mut [(u32, u32); MAX_STACK_RUNS],
) -> Option<usize> {
    let len = rel.len();
    let mut n_runs = 0_usize;
    let mut i = 0_usize;
    while i < len {
        if n_runs == MAX_STACK_RUNS {
            return None;
        }
        let r0 = rel[i];
        let mut end = i + 1;
        while end < len && rel[end] == r0 + (end - i) as u32 {
            end += 1;
        }
        runs[n_runs] = (r0, (end - i) as u32);
        n_runs += 1;
        i = end;
    }
    Some(n_runs)
}

/// Minimum expectation-weighted column height ($\sum_j c_j^2 / \operatorname{nnz}(L)$) where
/// dense frontal BLAS-3 panels outperform 4-column simplicial elimination (`>= 72` keeps 1D/2D
/// grids such as `50 × 50` and small $10^3$ 3D grids on L1-resident 4-column simplicial panels
/// while activating automatically on $12^3+$, $16^3$, $24^3$, $32^3+$ 3D grids and high-fill
/// FEM/2D systems).
const MIN_FLOPS_PER_NNZ: u128 = 72;

/// Minimum total elimination work ($\sum_j c_j^2$) required before activating dense frontal
/// supernodal scratch buffers.
const MIN_SUPERNODAL_COL_SQ: u128 = 4_000_000;

/// Portable roofline crossover predicate derived strictly from symbolic factor column lengths.
#[inline]
#[must_use]
pub(crate) fn should_use_supernodal(nnz_l: usize, sum_col_sq: u128) -> bool {
    nnz_l > 0
        && sum_col_sq >= MIN_SUPERNODAL_COL_SQ
        && sum_col_sq >= MIN_FLOPS_PER_NNZ.saturating_mul(nnz_l as u128)
}

/// Maximum retained thread-local symbolic scratch capacity (`4 MiB`).
const MAX_SYM_SCRATCH_BYTES: usize = 4 * 1024 * 1024;

#[derive(Default)]
struct SymbolicScratch {
    lower_starts: Vec<usize>,
    fund_bounds: Vec<usize>,
    col_to_fund: Vec<u32>,
    child_head: Vec<u32>,
    child_next: Vec<u32>,
    stamp: Vec<u32>,
    stamp_tag: u32,
}

impl SymbolicScratch {
    fn capacity_bytes(&self) -> usize {
        (self.lower_starts.capacity() + self.fund_bounds.capacity()) * size_of::<usize>()
            + (self.col_to_fund.capacity()
                + self.child_head.capacity()
                + self.child_next.capacity()
                + self.stamp.capacity())
                * size_of::<u32>()
    }

    #[inline]
    fn next_stamp(&mut self) -> u32 {
        if self.stamp_tag == u32::MAX {
            self.stamp.fill(0);
            self.stamp_tag = 1;
        } else {
            self.stamp_tag += 1;
        }
        self.stamp_tag
    }
}

fn with_symbolic_scratch<R>(f: impl FnOnce(&mut SymbolicScratch) -> Result<R>) -> Result<R> {
    std::thread_local! {
        static CACHE: core::cell::RefCell<SymbolicScratch> =
            core::cell::RefCell::new(SymbolicScratch::default());
    }
    struct Trim<'a>(&'a mut SymbolicScratch);
    impl Drop for Trim<'_> {
        fn drop(&mut self) {
            if self.0.capacity_bytes() > MAX_SYM_SCRATCH_BYTES {
                *self.0 = SymbolicScratch::default();
            }
        }
    }
    CACHE.with(|cell| {
        if let Ok(mut guard) = cell.try_borrow_mut() {
            let clean = Trim(&mut guard);
            f(clean.0)
        } else {
            let mut tmp = SymbolicScratch::default();
            f(&mut tmp)
        }
    })
}

/// Fast index of the first entry `>= col` in a sorted CSC column row list.
#[inline(always)]
pub(crate) fn lower_offset(rows: &[usize], col: usize) -> usize {
    if rows.len() <= 8 {
        let mut off = 0;
        while off < rows.len() && rows[off] < col {
            off += 1;
        }
        off
    } else {
        rows.partition_point(|&r| r < col)
    }
}

#[inline(always)]
fn lower_offset_u32(rows: &[u32], col: u32) -> usize {
    if rows.len() <= 8 {
        let mut off = 0;
        while off < rows.len() && rows[off] < col {
            off += 1;
        }
        off
    } else {
        rows.partition_point(|&r| r < col)
    }
}

/// Borrow the exact sorted off-diagonal row list $\mathcal{R}_S = \mathcal{L}_{s_1 - 1} \setminus \{s_1 - 1\}$
/// of a connected-subtree supernode $S = [s_0, s_1)$ directly from compressed `l_row_idx` with
/// zero duplicate row storage.
#[inline]
#[must_use]
pub(crate) fn sn_off_rows<'a>(
    row_starts: &[usize],
    l_col_ptr: &[usize],
    l_row_idx: &'a [u32],
    s1: usize,
) -> &'a [u32] {
    let root = s1 - 1;
    let m_s = (l_col_ptr[root + 1] - l_col_ptr[root]).saturating_sub(1);
    let r_start = row_starts[root] + 1;
    &l_row_idx[r_start..r_start + m_s]
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SupernodalPolicy {
    Auto,
    #[cfg(test)]
    ForceSupernodal,
    #[cfg(test)]
    ForceSimplicial,
}

/// Fast exact-CSC extraction descriptor for one fundamental supernode segment $[f_0, f_1)$ inside
/// its enclosing relaxed supernode $S = [s_0, s_1)$.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ExtractRun {
    pub(crate) f_start: u32,
    pub(crate) f_end: u32,
    pub(crate) rel_offset: u32,
    pub(crate) in_diag_len: u32,
    pub(crate) rel_len: u32,
    pub(crate) tail_contiguous: bool,
}

/// Precomputed relaxed supernodal symbolic structure attached to [`SymbolicInner`].
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct SupernodalSymbolic {
    pub(crate) n_super: usize,
    pub(crate) sn_col_ptr: Vec<usize>,
    pub(crate) col_to_sn: Vec<u32>,
    pub(crate) sn_l21_offset: Vec<usize>,
    pub(crate) sn_init_off: Vec<u32>,
    pub(crate) max_front_elems: usize,
    pub(crate) peak_l21_elems: usize,
    pub(crate) max_contrib_elems: usize,
    pub(crate) max_front_height: usize,
    pub(crate) max_front_width: usize,
    pub(crate) blas_factor_ws_bytes: usize,
    pub(crate) sn_extract_ptr: Vec<u32>,
    pub(crate) extract_runs: Vec<ExtractRun>,
    pub(crate) extract_rel_rows: Vec<u32>,
}

#[inline]
fn add_ws_bytes(a: usize, b: usize) -> Result<usize> {
    a.checked_add(b)
        .filter(|&s| s <= isize::MAX as usize)
        .ok_or(Error::AllocationFailed {
            bytes: usize::MAX,
            align: 64,
        })
}

/// CHOLMOD / Ashcraft–Grimes integer relaxation test for merging adjacent connected-subtree
/// supernodes `[a_start, b_start)` and `[b_start, b_end)` into `[a_start, b_end)`.
#[inline]
fn should_merge_supernodes(a_start: usize, b_end: usize, l_col_ptr: &[usize]) -> bool {
    let n_ab = b_end - a_start;
    if n_ab > MAX_SUPER_COLS {
        return false;
    }
    let m_b = (l_col_ptr[b_end] - l_col_ptr[b_end - 1]).saturating_sub(1);
    let diag_lower = n_ab.saturating_mul(n_ab + 1) / 2;
    let stored_lower = diag_lower.saturating_add(n_ab.saturating_mul(m_b));
    let true_nnz = l_col_ptr[b_end] - l_col_ptr[a_start];
    if stored_lower <= true_nnz {
        return true;
    }
    let zeros = (stored_lower - true_nnz) as u128;
    let stored = stored_lower as u128;
    if n_ab <= 8 {
        zeros * 4 <= stored * 3 // <= 75% zeros across full 8-row AVX2 register panels (2x2x2 3D leaf cells)
    } else if n_ab <= 16 {
        zeros * 5 <= stored * 2 // <= 40% zeros for 9..16 microkernel tiles
    } else if n_ab <= 48 {
        zeros * 5 <= stored // <= 20% zeros up to 48-column right-TRSM leaf panels
    } else {
        zeros * 10 <= stored // <= 10% zeros for 49..256 wide fronts
    }
}

impl SupernodalSymbolic {
    /// Exact [`Workspace`] byte budget for zero-allocation supernodal `refactor_into`.
    pub(crate) fn factor_workspace_bytes(&self, n: usize, lower_nnz: usize) -> Result<usize> {
        let b_cvals = Workspace::bytes_for::<f64>(lower_nnz)?;
        let b_orig_diag = Workspace::bytes_for::<f64>(n)?;
        let b_front = Workspace::bytes_for::<f64>(self.max_front_elems)?;
        let b_l21 = Workspace::bytes_for::<f64>(self.peak_l21_elems)?;
        let b_contrib = Workspace::bytes_for::<f64>(self.max_contrib_elems)?;
        let b_row_map = Workspace::bytes_for::<u32>(n)?;
        let b_rel_rows = Workspace::bytes_for::<u32>(self.max_front_height)?;
        let b_desc_meta = Workspace::bytes_for::<u32>(self.n_super.saturating_mul(3))?;
        let b_exps = Workspace::bytes_for::<u32>(n)?;

        let mut total = add_ws_bytes(b_cvals, b_orig_diag)?;
        total = add_ws_bytes(total, b_front)?;
        total = add_ws_bytes(total, b_l21)?;
        total = add_ws_bytes(total, b_contrib)?;
        total = add_ws_bytes(total, b_row_map)?;
        total = add_ws_bytes(total, b_rel_rows)?;
        total = add_ws_bytes(total, b_desc_meta)?;
        total = add_ws_bytes(total, b_exps)?;
        add_ws_bytes(total, self.blas_factor_ws_bytes)
    }

    /// Construct relaxed supernodes, statically precomputed multifrontal $L_{21}$ stack offsets,
    /// sequential per-supernode input scatter offsets, and per-supernode exact-CSC extraction runs.
    #[allow(
        clippy::too_many_arguments,
        reason = "symbolic builder consumes disjoint precomputed arrays and reuses scratch buffer"
    )]
    pub(crate) fn build(
        n: usize,
        parent: &[usize],
        l_col_ptr: &[usize],
        row_starts: &[usize],
        l_row_idx: &[u32],
        fund_bounds_usize: &[usize],
        c_col_ptr: &[usize],
        c_row_idx: &[u32],
        row_map_scratch: &mut [usize],
    ) -> Result<Self> {
        let n_fund = fund_bounds_usize.len().saturating_sub(1);
        if n == 0 || n_fund == 0 {
            return Ok(Self {
                n_super: 0,
                sn_col_ptr: filled_vec(1, 0)?,
                col_to_sn: Vec::new(),
                sn_l21_offset: Vec::new(),
                sn_init_off: Vec::new(),
                max_front_elems: 0,
                peak_l21_elems: 0,
                max_contrib_elems: 0,
                max_front_height: 0,
                max_front_width: 0,
                blas_factor_ws_bytes: 0,
                sn_extract_ptr: filled_vec(1, 0)?,
                extract_runs: Vec::new(),
                extract_rel_rows: Vec::new(),
            });
        }

        let _ = u32::try_from(n).map_err(|_| Error::NumericalInstability {
            detail: "matrix dimension exceeded u32::MAX".to_owned(),
        })?;

        // 1. Split any giant fundamental supernode (> MAX_SUPER_COLS) into `MAX_SUPER_COLS`
        //    connected-subtree panels and run postorder relaxed amalgamation.
        let mut stack: Vec<(usize, usize)> = Vec::new();
        reserve_len(&mut stack, n_fund + n / MAX_SUPER_COLS + 1)?;
        for f in 0..n_fund {
            let f0 = fund_bounds_usize[f];
            let f1 = fund_bounds_usize[f + 1];
            let mut chunk_start = f0;
            while chunk_start < f1 {
                let cur_end = (chunk_start + MAX_SUPER_COLS).min(f1);
                let mut cur_start = chunk_start;
                while let Some(&(prev_start, prev_end)) = stack.last() {
                    debug_assert_eq!(prev_end, cur_start);
                    let p = parent[prev_end - 1];
                    if p >= cur_start
                        && p < cur_end
                        && should_merge_supernodes(prev_start, cur_end, l_col_ptr)
                    {
                        cur_start = prev_start;
                        stack.pop();
                    } else {
                        break;
                    }
                }
                stack.push((cur_start, cur_end));
                chunk_start = cur_end;
            }
        }

        let n_super = stack.len();
        let mut sn_col_ptr = filled_vec(n_super + 1, 0_usize)?;
        let mut col_to_sn = filled_vec(n, 0_u32)?;
        for (s, &(s0, s1)) in stack.iter().enumerate() {
            sn_col_ptr[s] = s0;
            let s_u32 = u32::try_from(s).map_err(|_| Error::NumericalInstability {
                detail: "supernode count exceeded u32::MAX".to_owned(),
            })?;
            for slot in &mut col_to_sn[s0..s1] {
                *slot = s_u32;
            }
        }
        sn_col_ptr[n_super] = n;

        // 2. Statically schedule off-diagonal blocks `L_21^{(s)}` (`m_s × n_s`) using an exact
        //    coalescing interval free-list over lifetimes `[s, last_anc(s)]`, recycling dead
        //    descendant blocks even when an earlier leaf has a long-range edge to a root separator.
        let mut sn_l21_offset = filled_vec(n_super, 0_usize)?;
        let mut l21_len = filled_vec(n_super, 0_usize)?;
        let mut die_head = filled_vec(n_super, u32::MAX)?;
        let mut die_next = filled_vec(n_super, u32::MAX)?;
        let mut max_front_elems = 0_usize;
        let mut max_front_height = 0_usize;
        let mut max_front_width = 0_usize;
        let mut max_off_rows = 0_usize;
        let mut max_desc_m = 0_usize;
        let mut max_desc_n = 0_usize;

        for s in 0..n_super {
            let s0 = sn_col_ptr[s];
            let s1 = sn_col_ptr[s + 1];
            let n_s = s1 - s0;
            let r_s = sn_off_rows(row_starts, l_col_ptr, l_row_idx, s1);
            let m_s = r_s.len();
            let h_s = n_s
                .checked_add(m_s)
                .ok_or_else(|| Error::NumericalInstability {
                    detail: "supernode panel height overflowed usize".to_owned(),
                })?;
            let diag_elems = n_s
                .checked_mul(n_s)
                .ok_or_else(|| Error::NumericalInstability {
                    detail: "supernode diagonal block size overflowed usize".to_owned(),
                })?;
            let _ = Workspace::bytes_for::<f64>(diag_elems)?;

            max_front_elems = max_front_elems.max(diag_elems);
            max_front_height = max_front_height.max(h_s);
            max_front_width = max_front_width.max(n_s);
            max_off_rows = max_off_rows.max(m_s);

            if m_s > 0 {
                max_desc_m = max_desc_m.max(m_s);
                max_desc_n = max_desc_n.max(n_s);
                let elems = m_s
                    .checked_mul(n_s)
                    .ok_or_else(|| Error::NumericalInstability {
                        detail: "supernode off-diagonal block size overflowed usize".to_owned(),
                    })?;
                if elems >= (L21_INIT_TAG as usize) {
                    return Err(Error::NumericalInstability {
                        detail: "supernode off-diagonal block exceeded L21_INIT_TAG".to_owned(),
                    });
                }
                l21_len[s] = elems;
                let last_anc = col_to_sn[r_s[m_s - 1] as usize] as usize;
                die_next[s] = die_head[last_anc];
                die_head[last_anc] = s as u32;
            }
        }

        let mut free_spans: Vec<(usize, usize)> = Vec::new(); // sorted by `start`: `(start, len)`
        reserve_len(&mut free_spans, 64)?;
        let mut l21_top = 0_usize;
        let mut peak_l21_elems = 0_usize;

        for s in 0..n_super {
            // Allocate `s`'s `L_21^{(s)}` slot BEFORE reclaiming descendants dying at `s` so
            // `l21_buf[sn_l21_offset[s]..]` is strictly disjoint from all live descendants `d < s`.
            let need = l21_len[s];
            if need > 0 {
                let mut best: Option<(usize, usize)> = None;
                for (i, &(_, len)) in free_spans.iter().enumerate() {
                    if len >= need && best.is_none_or(|(_, b_len)| len < b_len) {
                        best = Some((i, len));
                        if len == need {
                            break;
                        }
                    }
                }
                if let Some((i, len)) = best {
                    let start = free_spans[i].0;
                    sn_l21_offset[s] = start;
                    if len == need {
                        free_spans.remove(i);
                    } else {
                        free_spans[i] = (start + need, len - need);
                    }
                } else {
                    sn_l21_offset[s] = l21_top;
                    l21_top =
                        l21_top
                            .checked_add(need)
                            .ok_or_else(|| Error::NumericalInstability {
                                detail: "supernodal L21 arena size overflowed usize".to_owned(),
                            })?;
                    peak_l21_elems = peak_l21_elems.max(l21_top);
                }
            }

            // Reclaim all descendants `d < s` whose final update completed during `s`'s assembly.
            let mut d_die = die_head[s];
            while d_die != u32::MAX {
                let d = d_die as usize;
                d_die = die_next[d];
                let mut start = sn_l21_offset[d];
                let mut len = l21_len[d];
                let idx = free_spans.partition_point(|&(st, _)| st < start);
                if idx < free_spans.len() && start + len == free_spans[idx].0 {
                    len += free_spans[idx].1;
                    free_spans.remove(idx);
                }
                if idx > 0 && free_spans[idx - 1].0 + free_spans[idx - 1].1 == start {
                    free_spans[idx - 1].1 += len;
                    start = free_spans[idx - 1].0;
                    len = free_spans[idx - 1].1;
                    if start + len == l21_top {
                        l21_top = start;
                        free_spans.pop();
                    }
                } else if start + len == l21_top {
                    l21_top = start;
                } else {
                    free_spans.insert(idx, (start, len));
                }
            }
        }
        let _ = Workspace::bytes_for::<f64>(peak_l21_elems)?;
        let max_contrib_w = max_desc_m.min(max_front_width).min(CONTRIB_STRIP_NB);
        let max_contrib_elems = max_desc_m.saturating_mul(max_contrib_w);
        let _ = Workspace::bytes_for::<f64>(max_contrib_elems)?;

        // 3 & 4. Combined per-supernode pass building `sn_init_off` and exact-CSC `extract_runs`
        //        so `row_map_scratch` is populated once per supernode and reused in O(1) per row.
        let lower_nnz = c_row_idx.len();
        if max_front_elems >= (L21_INIT_TAG as usize) {
            return Err(Error::NumericalInstability {
                detail: "supernode diagonal block exceeded L21_INIT_TAG".to_owned(),
            });
        }
        let mut sn_init_off = filled_vec(lower_nnz, 0_u32)?;
        let mut sn_extract_ptr = filled_vec(n_super + 1, 0_u32)?;
        let mut extract_runs = Vec::new();
        reserve_len(&mut extract_runs, n_fund + n / MAX_SUPER_COLS + 1)?;
        let mut extract_rel_rows: Vec<u32> = Vec::new();

        let mut f_idx = 0_usize;
        let mut seg_start = fund_bounds_usize[0];
        for s in 0..n_super {
            let s0 = sn_col_ptr[s];
            let s1 = sn_col_ptr[s + 1];
            let n_s = s1 - s0;
            let r_s = sn_off_rows(row_starts, l_col_ptr, l_row_idx, s1);
            let m_s = r_s.len();

            for (idx, &r) in r_s.iter().enumerate() {
                row_map_scratch[r as usize] = idx;
            }
            for lo in s0..s1 {
                let loc_c = lo - s0;
                for pos in c_col_ptr[lo]..c_col_ptr[lo + 1] {
                    let hi = c_row_idx[pos] as usize;
                    sn_init_off[pos] = if hi < s1 {
                        (loc_c * n_s + (hi - s0)) as u32
                    } else {
                        ((loc_c * m_s + row_map_scratch[hi]) as u32) | L21_INIT_TAG
                    };
                }
            }

            while f_idx < n_fund && seg_start < s1 {
                let f0_orig = fund_bounds_usize[f_idx];
                let f1_orig = fund_bounds_usize[f_idx + 1];
                let seg_end = f1_orig.min(s1);
                let tail_contiguous = seg_end == s1;
                let w_f_orig = f1_orig - f0_orig;
                let col_len_f0 = l_col_ptr[f0_orig + 1] - l_col_ptr[f0_orig];
                let m_f_orig = col_len_f0 - w_f_orig;
                let rel_offset = u32::try_from(extract_rel_rows.len()).map_err(|_| {
                    Error::NumericalInstability {
                        detail: "extract_rel_rows offset exceeded u32::MAX".to_owned(),
                    }
                })?;
                let mut in_diag_len = 0_u32;

                if !tail_contiguous && m_f_orig > 0 {
                    let target_len = extract_rel_rows.len() + m_f_orig;
                    reserve_len(&mut extract_rel_rows, target_len)?;
                    let f_off_rows = &l_row_idx
                        [row_starts[f0_orig] + w_f_orig..row_starts[f0_orig] + col_len_f0];
                    for &r_u32 in f_off_rows {
                        let r = r_u32 as usize;
                        let local_r = if r < s1 {
                            in_diag_len += 1;
                            r - s0
                        } else {
                            let idx = row_map_scratch[r];
                            if r_s.get(idx) != Some(&r_u32) {
                                return Err(Error::NumericalInstability {
                                    detail: format!(
                                        "missing exact off-diagonal row {r} in relaxed supernode {s}"
                                    ),
                                });
                            }
                            idx
                        };
                        extract_rel_rows.push(local_r as u32);
                    }
                }

                extract_runs.push(ExtractRun {
                    f_start: seg_start as u32,
                    f_end: seg_end as u32,
                    rel_offset,
                    in_diag_len,
                    rel_len: if tail_contiguous { 0 } else { m_f_orig as u32 },
                    tail_contiguous,
                });
                if seg_end == f1_orig {
                    f_idx += 1;
                    seg_start = fund_bounds_usize[f_idx];
                } else {
                    seg_start = seg_end;
                }
            }
            sn_extract_ptr[s + 1] =
                u32::try_from(extract_runs.len()).map_err(|_| Error::NumericalInstability {
                    detail: "extract_runs length exceeded u32::MAX".to_owned(),
                })?;
        }

        // 5. Tight monotonic BLAS-3 scratch byte budgets for numeric factorization & multi-RHS solve.
        let max_p1 = max_desc_m.min(max_front_width);
        let ws_desc_gemmt = gemmt_workspace_bytes(max_p1, max_desc_n, Par::Seq)?;
        let ws_desc_gemm = gemm_workspace_bytes(max_desc_m, max_p1, max_desc_n, Par::Seq)?;
        let ws_pan_gemmt = gemmt_workspace_bytes(max_front_width, max_front_width, Par::Seq)?;
        let ws_pan_syrk = syrk_lower_workspace_bytes(max_front_width, max_front_width, Par::Seq)?;
        let ws_diag_gemm =
            gemm_workspace_bytes(max_front_width, max_front_width, max_front_width, Par::Seq)?;
        let ws_pan_gemm =
            gemm_workspace_bytes(max_off_rows, max_front_width, max_front_width, Par::Seq)?;
        let blas_factor_ws_bytes = ws_desc_gemmt
            .max(ws_desc_gemm)
            .max(ws_pan_gemmt)
            .max(ws_pan_syrk)
            .max(ws_diag_gemm)
            .max(ws_pan_gemm);

        Ok(Self {
            n_super,
            sn_col_ptr,
            col_to_sn,
            sn_l21_offset,
            sn_init_off,
            max_front_elems,
            peak_l21_elems,
            max_contrib_elems,
            max_front_height,
            max_front_width,
            blas_factor_ws_bytes,
            sn_extract_ptr,
            extract_runs,
            extract_rel_rows,
        })
    }
}

#[derive(Debug, PartialEq, Eq)]
pub(crate) struct SymbolicInner {
    pub(crate) n: usize,
    pub(crate) perm: Vec<usize>,
    pub(crate) inv_perm: Vec<usize>,
    pub(crate) parent: Vec<usize>,
    pub(crate) l_col_ptr: Vec<usize>,
    pub(crate) row_starts: Vec<usize>,
    pub(crate) l_row_idx: Vec<u32>,
    pub(crate) base_widths: Vec<u8>,
    pub(crate) panels: Vec<usize>,
    pub(crate) lower_col_ptr: Vec<usize>,
    pub(crate) lower_row_idx: Vec<u32>,
    pub(crate) c_col_ptr: Vec<usize>,
    pub(crate) c_row_idx: Vec<u32>,
    pub(crate) c_map: Vec<u32>,
    pub(crate) supernodal: Option<SupernodalSymbolic>,
}

/// Look up an already-extracted exact CSC factor entry $L_{i, j}$ (`i >= j, j < s0`) from
/// `l_values` on the cold `PivotProbe::verify` certification path.
#[cold]
pub(crate) fn lookup_exact_l_entry(
    sym: &SymbolicInner,
    l_values: &[f64],
    i: usize,
    j: usize,
) -> f64 {
    if i < j {
        return 0.0;
    }
    let col_len = sym.l_col_ptr[j + 1] - sym.l_col_ptr[j];
    let r_start = sym.row_starts[j];
    let rows = &sym.l_row_idx[r_start..r_start + col_len];
    let Ok(off) = rows.binary_search(&(i as u32)) else {
        return 0.0;
    };
    l_values[sym.l_col_ptr[j] + off]
}

/// Certify strict diagonal dominance of the scaled symmetric matrix $C = P D A D P^\top$ from its
/// lower-triangle entries in $O(n + \operatorname{nnz}(A))$ time using `radii` scratch.
#[inline]
pub(crate) fn certify_scaled_diag_dominant(
    n: usize,
    c_col_ptr: &[usize],
    c_row_idx: &[u32],
    c_values: &[f64],
    orig_diag: &[f64],
    radii: &mut [f64],
) -> bool {
    if n > (1 << 20) {
        return false;
    }
    let min_diag = scale_by_pow2_exp(1.0, -128);
    let max_val = scale_by_pow2_exp(1.0, 128);
    let min_off = scale_by_pow2_exp(1.0, -256);

    for &d in &orig_diag[..n] {
        if !(min_diag..=max_val).contains(&d) {
            return false;
        }
    }
    radii[..n].fill(0.0);
    for col in 0..n {
        for pos in c_col_ptr[col]..c_col_ptr[col + 1] {
            let row = c_row_idx[pos] as usize;
            if row != col {
                let v = c_values[pos].abs();
                if v != 0.0 && !(min_off..=max_val).contains(&v) {
                    return false;
                }
                radii[col] += v;
                radii[row] += v;
            }
        }
    }
    let margin = 1.0 - (1.0 / 65_536.0);
    for k in 0..n {
        let bound = orig_diag[k] * margin;
        if !radii[k].is_finite() || radii[k] > bound {
            return false;
        }
    }
    true
}

/// Construct a concrete witness vector $v \in \mathbb{R}^{k+1}$ ($v_k = 1$) via backward
/// substitution $\tilde{L}_{0..k, 0..k}^\top v_{0..k} = -\tilde{L}_{k, 0..k}^\top$ and certify
/// $v^\top C_{0..=k, 0..=k} v < 0$ directly on the original scaled matrix $C$ with a rigorous
/// Higham §3.1 floating-point rounding bound when a large (`> MAX_ORDER`) connected component
/// exceeds the CRT minor budget.
#[cold]
fn certify_indefinite_witness(
    sym: &SymbolicInner,
    l_values_before: &[f64],
    l11: &[f64],
    s0: usize,
    n_s: usize,
    k: usize,
    c_values: &[f64],
) -> bool {
    let Ok(mut v) = filled_vec(k + 1, 0.0_f64) else {
        return false;
    };
    v[k] = 1.0;

    let col_k = k - s0;
    for c in (0..col_k).rev() {
        let j = s0 + c;
        let col_slice = &l11[c * n_s..(c + 1) * n_s];
        let l_jj = col_slice[c];
        if !l_jj.is_finite() || l_jj <= 0.0 {
            return false;
        }
        let mut sum = 0.0_f64;
        for r in (c + 1)..=col_k {
            sum = col_slice[r].mul_add(v[s0 + r], sum);
        }
        if !sum.is_finite() {
            return false;
        }
        v[j] = -sum / l_jj;
        if !v[j].is_finite() {
            return false;
        }
    }

    for j in (0..s0).rev() {
        let start = sym.l_col_ptr[j];
        let col_len = sym.l_col_ptr[j + 1] - start;
        let vals = &l_values_before[start..start + col_len];
        let rows = &sym.l_row_idx[sym.row_starts[j]..sym.row_starts[j] + col_len];
        let l_jj = vals[0];
        if !l_jj.is_finite() || l_jj <= 0.0 {
            return false;
        }
        let mut sum = 0.0_f64;
        for (&r_u32, &l_rj) in rows[1..].iter().zip(&vals[1..]) {
            let r = r_u32 as usize;
            if r > k {
                break;
            }
            sum = l_rj.mul_add(v[r], sum);
        }
        if !sum.is_finite() {
            return false;
        }
        v[j] = -sum / l_jj;
        if !v[j].is_finite() {
            return false;
        }
    }

    let mut sum_q = 0.0_f64;
    let mut comp_q = 0.0_f64;
    let mut abs_sum = 0.0_f64;
    let mut terms = 0_usize;
    for lo in 0..=k {
        let v_lo = v[lo];
        if v_lo == 0.0 {
            continue;
        }
        for pos in sym.c_col_ptr[lo]..sym.c_col_ptr[lo + 1] {
            let hi = sym.c_row_idx[pos] as usize;
            if hi > k {
                continue;
            }
            let v_hi = v[hi];
            if v_hi == 0.0 {
                continue;
            }
            let coeff = if hi == lo {
                c_values[pos]
            } else {
                2.0 * c_values[pos]
            };
            let term = coeff * (v_lo * v_hi);
            neumaier_add(&mut sum_q, &mut comp_q, term);
            abs_sum += term.abs();
            terms += 1;
        }
    }
    let q = sum_q + comp_q;
    let err_bound = (terms.saturating_add(4) as f64) * f64::EPSILON * abs_sum;
    q.is_finite() && err_bound.is_finite() && q < -err_bound
}

/// Cold certification handler when a simplicial left-looking pivot triggers `PivotProbe::suspect()`.
#[cold]
#[allow(
    clippy::too_many_arguments,
    reason = "cold minor-certification helper inspects original CSC and completed left-looking columns"
)]
pub(crate) fn verify_suspect_simplicial_pivot(
    sym: &SymbolicInner,
    l_values_before: &[f64],
    k: usize,
    d: f64,
    diag_k: f64,
    l_kk: f64,
    check_pivot: f64,
    scaled: bool,
    scale_exps: &[i32],
    c_values: &[f64],
    base_probe: PivotProbe,
    state: &mut PivotProbe,
) -> Result<Option<CertifiedColumn>> {
    verify_suspect_supernode_pivot(
        sym,
        l_values_before,
        &[],
        &[],
        k,
        k + 1,
        1,
        0,
        &[],
        k,
        d,
        diag_k,
        l_kk,
        check_pivot,
        scaled,
        scale_exps,
        c_values,
        base_probe,
        state,
    )
}

/// Cold certification handler when a supernodal pivot triggers `PivotProbe::suspect()`.
#[cold]
#[allow(
    clippy::too_many_arguments,
    reason = "cold minor-certification helper inspects original CSC and partial supernodal buffers"
)]
pub(crate) fn verify_suspect_supernode_pivot(
    sym: &SymbolicInner,
    l_values_before: &[f64],
    l11: &[f64],
    l21: &[f64],
    s0: usize,
    s1: usize,
    n_s: usize,
    m_s: usize,
    r_s_slice: &[u32],
    k: usize,
    d: f64,
    diag_k: f64,
    l_kk: f64,
    check_pivot: f64,
    scaled: bool,
    scale_exps: &[i32],
    c_values: &[f64],
    base_probe: PivotProbe,
    state: &mut PivotProbe,
) -> Result<Option<CertifiedColumn>> {
    let get = |i: usize, j: usize| {
        let (hi, lo) = (i.max(j), i.min(j));
        let target = hi as u32;
        (sym.c_col_ptr[lo]..sym.c_col_ptr[lo + 1])
            .find(|&pos| sym.c_row_idx[pos] == target)
            .map_or(0.0, |pos| c_values[pos])
    };
    let factor_lookup = |ri: usize, cj: usize| -> f64 {
        if cj < s0 {
            lookup_exact_l_entry(sym, l_values_before, ri, cj)
        } else {
            let loc_c = cj - s0;
            if ri < s1 {
                l11[loc_c * n_s + (ri - s0)]
            } else {
                let Ok(off) = r_s_slice.binary_search(&(ri as u32)) else {
                    return 0.0;
                };
                l21[loc_c * m_s + off]
            }
        }
    };
    let unscale_neg_pivot = || {
        let exp_orig = if scaled {
            scale_exps.get(sym.perm[k]).copied().unwrap_or(0)
        } else {
            0
        };
        let unscaled = scale_by_pow2_exp(d, -2 * exp_orig);
        if unscaled.is_finite() && unscaled <= 0.0 {
            unscaled
        } else {
            d.min(0.0)
        }
    };
    let cert = state.verify(k, l_kk, get, factor_lookup).map_err(|err| {
        if (d < 0.0 && matches!(err, Error::NotPositiveDefinite { .. }))
            || (d <= 0.0
                && matches!(err, Error::NumericalInstability { .. })
                && certify_indefinite_witness(sym, l_values_before, l11, s0, n_s, k, c_values))
        {
            Error::NotPositiveDefinite {
                pivot_index: k,
                pivot_value: unscale_neg_pivot(),
            }
        } else {
            err
        }
    })?;
    if cert.is_none() && d > 0.0 && check_pivot == 0.0 {
        *state = base_probe;
        state.finish(diag_k, l_kk);
    }
    Ok(cert)
}

/// Extract exact structural Cholesky entries of supernode `s` directly from L1/L2-hot `l11` and
/// `l21` into `l_values` with branch-free inner loops.
#[allow(
    clippy::too_many_arguments,
    reason = "exact-CSC extraction borrows split L11/L21 slices and precomputed run descriptors"
)]
#[inline(always)]
pub(crate) fn extract_supernode_to_exact_csc(
    sym: &SymbolicInner,
    runs: &[ExtractRun],
    extract_rel_rows: &[u32],
    s0: usize,
    n_s: usize,
    m_s: usize,
    l11: &[f64],
    l21: &[f64],
    l_values: &mut [f64],
) {
    for run in runs {
        let f0 = run.f_start as usize;
        let f1 = run.f_end as usize;
        if run.tail_contiguous {
            for (off, &dst_start) in sym.l_col_ptr[f0..f1].iter().enumerate() {
                let loc_c = (f0 - s0) + off;
                let diag_len = n_s - loc_c;
                l_values[dst_start..dst_start + diag_len]
                    .copy_from_slice(&l11[loc_c * n_s + loc_c..(loc_c + 1) * n_s]);
                if m_s > 0 {
                    l_values[dst_start + diag_len..dst_start + diag_len + m_s]
                        .copy_from_slice(&l21[loc_c * m_s..(loc_c + 1) * m_s]);
                }
            }
        } else {
            let rel_off = run.rel_offset as usize;
            let in_diag = run.in_diag_len as usize;
            let rel_len = run.rel_len as usize;
            let rel_in_11 = &extract_rel_rows[rel_off..rel_off + in_diag];
            let rel_in_21 = &extract_rel_rows[rel_off + in_diag..rel_off + rel_len];
            for j in f0..f1 {
                let loc_c = j - s0;
                let l11_col = &l11[loc_c * n_s..(loc_c + 1) * n_s];
                let dst_start = sym.l_col_ptr[j];
                let diag_band = f1 - j;
                l_values[dst_start..dst_start + diag_band]
                    .copy_from_slice(&l11_col[loc_c..loc_c + diag_band]);
                let mid = dst_start + diag_band + in_diag;
                for (dst, &r_loc) in l_values[dst_start + diag_band..mid]
                    .iter_mut()
                    .zip(rel_in_11)
                {
                    *dst = l11_col[r_loc as usize];
                }
                if !rel_in_21.is_empty() {
                    let l21_col = &l21[loc_c * m_s..(loc_c + 1) * m_s];
                    for (dst, &r_off) in l_values[mid..sym.l_col_ptr[j + 1]]
                        .iter_mut()
                        .zip(rel_in_21)
                    {
                        *dst = l21_col[r_off as usize];
                    }
                }
            }
        }
    }
}

/// Reusable symbolic analysis for sparse Cholesky factorization ($P D A D P^\top = L L^\top$).
///
/// Precomputes the Approximate Minimum Degree (AMD) fill-reducing permutation, postordered
/// elimination tree, exact supernode panel boundaries, compressed factor row indices,
/// topological row-panel elimination schedule, and permuted scatter map from strictly the lower
/// triangle (`row >= col`) of a square [`CscView`].
///
/// Cloning `SymbolicSparseCholesky` is $O(1)$ (`Arc`-backed) with zero buffer copies, so one
/// symbolic factor can be shared freely across repeated [`super::SparseCholesky::factor_with_symbolic`]
/// and [`super::SparseCholesky::refactor_into`] calls.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SymbolicSparseCholesky {
    pub(crate) inner: Arc<SymbolicInner>,
}

impl SymbolicSparseCholesky {
    /// Analyze the lower-triangle (`row >= col`) sparsity pattern of a square [`CscView`] using
    /// the default SuiteSparse `AMD_DENSE` threshold multiplier (`dense_factor = 10.0`).
    ///
    /// Numeric values in `pattern` are ignored beyond [`CscView`] finiteness validation, so
    /// structural pattern matrices (including zero or indefinite values on the target sparsity
    /// pattern) are accepted.
    ///
    /// # Errors
    ///
    /// Propagates dimension, allocation, or symbolic nonzero overflow errors from
    /// [`Self::analyze_with_dense_factor`].
    #[inline]
    pub fn analyze(pattern: CscView<'_, f64>) -> Result<Self> {
        Self::analyze_with_dense_factor(pattern, DEFAULT_AMD_DENSE_FACTOR)
    }

    /// Analyze the lower-triangle (`row >= col`) sparsity pattern of a square [`CscView`] with a
    /// configurable AMD dense-vertex deferral multiplier `dense_factor` ($\alpha \ge 0$, or
    /// `f64::INFINITY` to disable dense-vertex deferral).
    ///
    /// # Errors
    ///
    /// Returns:
    /// - [`Error::DimensionMismatch`] if `pattern` is not square,
    /// - [`Error::NonFiniteInput`] if `dense_factor` is `NaN`,
    /// - [`Error::InvalidInput`] if `dense_factor < 0.0`,
    /// - [`Error::AllocationFailed`] if symbolic buffer allocation fails, or
    /// - [`Error::NumericalInstability`] if symbolic factor nonzero counts overflow `usize`.
    pub fn analyze_with_dense_factor(pattern: CscView<'_, f64>, dense_factor: f64) -> Result<Self> {
        Self::analyze_with_policy(pattern, dense_factor, SupernodalPolicy::Auto)
    }

    pub(crate) fn analyze_with_policy(
        pattern: CscView<'_, f64>,
        dense_factor: f64,
        policy: SupernodalPolicy,
    ) -> Result<Self> {
        let n = pattern.nrows();
        if pattern.ncols() != n {
            return Err(Error::DimensionMismatch {
                context: "SymbolicSparseCholesky matrix must be square".to_owned(),
                expected: n,
                actual: pattern.ncols(),
            });
        }
        if n > (usize::MAX >> 2) || n >= (u32::MAX as usize) {
            return Err(Error::AllocationFailed {
                bytes: usize::MAX,
                align: align_of::<usize>(),
            });
        }
        let dense_threshold = resolve_dense_threshold(n, dense_factor)?;

        with_symbolic_scratch(|scratch| {
            let col_ptr = pattern.col_ptr();
            let row_idx = pattern.row_idx();

            let mut lower_col_ptr = filled_vec(n + 1, 0_usize)?;
            scratch.lower_starts.clear();
            reserve_len(&mut scratch.lower_starts, n)?;
            let mut lower_nnz = 0_usize;
            for col in 0..n {
                let start = col_ptr[col];
                let end = col_ptr[col + 1];
                let off = lower_offset(&row_idx[start..end], col);
                let lower_start = start + off;
                scratch.lower_starts.push(lower_start);
                lower_nnz = lower_nnz.checked_add(end - lower_start).ok_or_else(|| {
                    Error::NumericalInstability {
                        detail: "lower-triangle nnz overflowed usize".to_owned(),
                    }
                })?;
                lower_col_ptr[col + 1] = lower_nnz;
            }
            let _ = u32::try_from(lower_nnz).map_err(|_| Error::NumericalInstability {
                detail: "lower-triangle nnz exceeded u32::MAX".to_owned(),
            })?;

            let mut lower_row_idx = Vec::new();
            reserve_len(&mut lower_row_idx, lower_nnz)?;
            for col in 0..n {
                for &r in &row_idx[scratch.lower_starts[col]..col_ptr[col + 1]] {
                    lower_row_idx.push(r as u32);
                }
            }

            let SymbolicCholesky {
                perm,
                inv_perm,
                parent,
                l_col_ptr,
            } = lower_symbolic_with_dense_factor(
                n,
                |col| {
                    let rows = &lower_row_idx[lower_col_ptr[col]..lower_col_ptr[col + 1]];
                    let col32 = col as u32;
                    &rows[usize::from(rows.first() == Some(&col32))..]
                },
                dense_threshold,
            )?;

            let mut base_widths = filled_vec(n, 1_u8)?;
            for j in (0..n.saturating_sub(1)).rev() {
                if parent[j] == j + 1
                    && l_col_ptr[j + 1] - l_col_ptr[j] == (l_col_ptr[j + 2] - l_col_ptr[j + 1]) + 1
                {
                    base_widths[j] = (base_widths[j + 1] + 1).min(4);
                }
            }

            let mut row_starts = Vec::new();
            reserve_len(&mut row_starts, n)?;
            scratch.fund_bounds.clear();
            reserve_len(&mut scratch.fund_bounds, n + 1)?;
            scratch.fund_bounds.push(0);
            let mut unique = 0_usize;
            let mut sum_col_sq = 0_u128;
            for (j, (&width, col)) in base_widths.iter().zip(l_col_ptr.windows(2)).enumerate() {
                let col_len = col[1] - col[0];
                row_starts.push(unique);
                if width > 1 {
                    unique += 1;
                } else {
                    unique += col_len;
                    scratch.fund_bounds.push(j + 1);
                }
                let c = col_len as u128;
                sum_col_sq += c * c;
            }

            let nnz_l = l_col_ptr[n];
            let use_supernodal = match policy {
                SupernodalPolicy::Auto => should_use_supernodal(nnz_l, sum_col_sq),
                #[cfg(test)]
                SupernodalPolicy::ForceSupernodal => true,
                #[cfg(test)]
                SupernodalPolicy::ForceSimplicial => false,
            };

            // Permute input lower triangle into lower-CSC (`lo -> hi`) in one unified pass for both
            // left-looking simplicial 4-column panels and relaxed supernodal BLAS-3 panels.
            let counts = &mut scratch.lower_starts[..n];
            counts.fill(0);
            for orig_col in 0..n {
                let pcol = inv_perm[orig_col];
                for &orig_row in
                    &lower_row_idx[lower_col_ptr[orig_col]..lower_col_ptr[orig_col + 1]]
                {
                    let prow = inv_perm[orig_row as usize];
                    counts[prow.min(pcol)] += 1;
                }
            }

            let mut c_col_ptr = filled_vec(n + 1, 0_usize)?;
            for k in 0..n {
                c_col_ptr[k + 1] = c_col_ptr[k] + counts[k];
            }
            let mut c_row_idx = filled_vec(lower_nnz, 0_u32)?;
            let mut c_map = filled_vec(lower_nnz, 0_u32)?;
            counts.copy_from_slice(&c_col_ptr[..n]);

            for orig_col in 0..n {
                let pcol = inv_perm[orig_col];
                let start = lower_col_ptr[orig_col];
                let end = lower_col_ptr[orig_col + 1];
                for (idx, &orig_row) in lower_row_idx[start..end].iter().enumerate() {
                    let prow = inv_perm[orig_row as usize];
                    let lo = prow.min(pcol);
                    let hi = prow.max(pcol);
                    let pos = counts[lo];
                    c_row_idx[pos] = hi as u32;
                    c_map[start + idx] = pos as u32;
                    counts[lo] = pos + 1;
                }
            }

            // Build compressed `l_row_idx` bottom-up over fundamental supernodes `0..n_fund`
            // (copying the first child's already-sorted suffix via `copy_within` and stamping only
            // additional children + original entries).
            let mut l_row_idx = filled_vec(unique, 0_u32)?;
            let n_fund = scratch.fund_bounds.len() - 1;
            scratch.col_to_fund.clear();
            reserve_len(&mut scratch.col_to_fund, n)?;
            scratch.col_to_fund.resize(n, 0);
            for f in 0..n_fund {
                let f_u32 = f as u32;
                for slot in
                    &mut scratch.col_to_fund[scratch.fund_bounds[f]..scratch.fund_bounds[f + 1]]
                {
                    *slot = f_u32;
                }
            }

            scratch.child_head.clear();
            reserve_len(&mut scratch.child_head, n_fund)?;
            scratch.child_head.resize(n_fund, u32::MAX);
            scratch.child_next.clear();
            reserve_len(&mut scratch.child_next, n_fund)?;
            scratch.child_next.resize(n_fund, u32::MAX);
            for f in 0..n_fund {
                let root = scratch.fund_bounds[f + 1] - 1;
                let p = parent[root];
                if p != NONE {
                    let pf = scratch.col_to_fund[p] as usize;
                    scratch.child_next[f] = scratch.child_head[pf];
                    scratch.child_head[pf] = f as u32;
                }
            }

            if scratch.stamp.len() < n {
                reserve_len(&mut scratch.stamp, n)?;
                scratch.stamp.resize(n, 0);
            }
            for f in 0..n_fund {
                let tag = scratch.next_stamp();
                let f0 = scratch.fund_bounds[f];
                let f1 = scratch.fund_bounds[f + 1];
                let f1_u32 = f1 as u32;
                let w_f = f1 - f0;
                let col_len_f0 = l_col_ptr[f0 + 1] - l_col_ptr[f0];
                let r_base = row_starts[f0];
                for k in 0..w_f {
                    l_row_idx[r_base + k] = (f0 + k) as u32;
                }
                let mut cursor = r_base + w_f;
                let mut ch = scratch.child_head[f];
                let mut first_copy_len = 0_usize;
                if ch != u32::MAX {
                    let c = ch as usize;
                    let c0 = scratch.fund_bounds[c];
                    let w_c = scratch.fund_bounds[c + 1] - c0;
                    let c_end = row_starts[c0] + (l_col_ptr[c0 + 1] - l_col_ptr[c0]);
                    let c_off = &l_row_idx[row_starts[c0] + w_c..c_end];
                    let start_ge = row_starts[c0] + w_c + lower_offset_u32(c_off, f1_u32);
                    let copy_len = c_end - start_ge;
                    if copy_len > 0 {
                        l_row_idx.copy_within(start_ge..c_end, cursor);
                        first_copy_len = copy_len;
                        if scratch.child_next[c] != u32::MAX || c_col_ptr[f1] > c_col_ptr[f0] {
                            for &r in &l_row_idx[cursor..cursor + copy_len] {
                                scratch.stamp[r as usize] = tag;
                            }
                        }
                        cursor += copy_len;
                    }
                    ch = scratch.child_next[c];
                }
                while ch != u32::MAX {
                    let c = ch as usize;
                    let c0 = scratch.fund_bounds[c];
                    let w_c = scratch.fund_bounds[c + 1] - c0;
                    let c_end = row_starts[c0] + (l_col_ptr[c0 + 1] - l_col_ptr[c0]);
                    let start_ge = {
                        let c_off = &l_row_idx[row_starts[c0] + w_c..c_end];
                        row_starts[c0] + w_c + lower_offset_u32(c_off, f1_u32)
                    };
                    for pos in start_ge..c_end {
                        let r = l_row_idx[pos];
                        let ru = r as usize;
                        if scratch.stamp[ru] != tag {
                            scratch.stamp[ru] = tag;
                            l_row_idx[cursor] = r;
                            cursor += 1;
                        }
                    }
                    ch = scratch.child_next[c];
                }
                for lo in f0..f1 {
                    for &hi in &c_row_idx[c_col_ptr[lo]..c_col_ptr[lo + 1]] {
                        if hi >= f1_u32 {
                            let hiu = hi as usize;
                            if scratch.stamp[hiu] != tag {
                                scratch.stamp[hiu] = tag;
                                l_row_idx[cursor] = hi;
                                cursor += 1;
                            }
                        }
                    }
                }
                if cursor != r_base + col_len_f0 {
                    return Err(Error::NumericalInstability {
                        detail: format!(
                            "symbolic supernode row count mismatch at block {f}: expected {}, wrote {}",
                            col_len_f0,
                            cursor - r_base
                        ),
                    });
                }
                if cursor > r_base + w_f + first_copy_len {
                    let off_slice = &mut l_row_idx[r_base + w_f..cursor];
                    if !off_slice.is_sorted() {
                        off_slice.sort_unstable();
                    }
                }
            }

            let supernodal = if use_supernodal {
                Some(SupernodalSymbolic::build(
                    n,
                    &parent,
                    &l_col_ptr,
                    &row_starts,
                    &l_row_idx,
                    &scratch.fund_bounds,
                    &c_col_ptr,
                    &c_row_idx,
                    &mut scratch.lower_starts[..n],
                )?)
            } else {
                None
            };

            let mut panels = Vec::new();
            reserve_len(&mut panels, n + 1)?;
            let mut first = 0_usize;
            while first < n {
                panels.push(first);
                first += usize::from(base_widths[first]);
            }
            panels.push(n);

            Ok(Self {
                inner: Arc::new(SymbolicInner {
                    n,
                    perm,
                    inv_perm,
                    parent,
                    l_col_ptr,
                    row_starts,
                    l_row_idx,
                    base_widths,
                    panels,
                    lower_col_ptr,
                    lower_row_idx,
                    c_col_ptr,
                    c_row_idx,
                    c_map,
                    supernodal,
                }),
            })
        })
    }

    /// Exact [`Workspace`] byte capacity required for zero-allocation numeric factorization
    /// in [`super::SparseCholesky::factor_with_symbolic`] and
    /// [`super::SparseCholesky::refactor_into`].
    ///
    /// # Errors
    ///
    /// Returns [`Error::AllocationFailed`] if the workspace byte sum overflows `isize::MAX`.
    pub fn factor_workspace_bytes(&self) -> Result<usize> {
        let n = self.inner.n;
        let lower_nnz = self.inner.lower_row_idx.len();
        if let Some(ref sn) = self.inner.supernodal {
            return sn.factor_workspace_bytes(n, lower_nnz);
        }
        let b_cvals = Workspace::bytes_for::<f64>(lower_nnz)?;
        let b_diag = Workspace::bytes_for::<f64>(n)?;
        let b_work =
            Workspace::bytes_for::<f64>(n.checked_mul(4).ok_or(Error::AllocationFailed {
                bytes: usize::MAX,
                align: 64,
            })?)?;
        let b_meta =
            Workspace::bytes_for::<u32>(n.checked_mul(3).ok_or(Error::AllocationFailed {
                bytes: usize::MAX,
                align: 64,
            })?)?;
        let b_exps = Workspace::bytes_for::<u32>(n)?;
        let mut total = add_ws_bytes(b_cvals, b_diag)?;
        total = add_ws_bytes(total, b_work)?;
        total = add_ws_bytes(total, b_meta)?;
        add_ws_bytes(total, b_exps)
    }

    /// Matrix dimension `n`.
    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        self.inner.n
    }

    /// Returns `true` if `n == 0`.
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.inner.n == 0
    }

    /// Exact number of stored nonzeros in the lower-triangular Cholesky factor $L$
    /// (including the $n$ diagonal entries).
    #[inline]
    #[must_use]
    pub fn nnz_l(&self) -> usize {
        self.inner.l_col_ptr[self.inner.n]
    }

    /// Fill-reducing permutation of length `n` (`(P A P^T)_{k, m} = A_{perm[k], perm[m]}`).
    #[inline]
    #[must_use]
    pub fn perm(&self) -> &[usize] {
        &self.inner.perm
    }

    /// Inverse permutation of length `n` (`inv_perm[perm[k]] == k`).
    #[inline]
    #[must_use]
    pub fn inv_perm(&self) -> &[usize] {
        &self.inner.inv_perm
    }

    /// CSC column pointers of $L$ (length `n + 1`, with `col_ptr()[n] == nnz_l()`).
    #[inline]
    #[must_use]
    pub fn col_ptr(&self) -> &[usize] {
        &self.inner.l_col_ptr
    }

    /// Postordered elimination tree of $P A P^\top$ (`parent()[k] > k`, or `usize::MAX` for roots).
    #[inline]
    #[must_use]
    pub fn parent(&self) -> &[usize] {
        &self.inner.parent
    }
}

#[cfg(test)]
mod tests {
    use super::{MAX_SYM_SCRATCH_BYTES, SymbolicSparseCholesky, with_symbolic_scratch};
    use crate::csc::CscMat;

    fn build_2d(g: usize) -> CscMat {
        let n = g * g;
        let mut triplets = Vec::with_capacity(5 * n);
        for y in 0..g {
            for x in 0..g {
                let u = y * g + x;
                triplets.push((u, u, 4.5));
                if x + 1 < g {
                    let v = u + 1;
                    triplets.push((u, v, -1.0));
                    triplets.push((v, u, -1.0));
                }
                if y + 1 < g {
                    let v = u + g;
                    triplets.push((u, v, -1.0));
                    triplets.push((v, u, -1.0));
                }
            }
        }
        CscMat::from_triplets(n, n, &triplets).unwrap()
    }

    fn build_3d(d: usize) -> CscMat {
        let n = d * d * d;
        let mut triplets = Vec::with_capacity(7 * n);
        for z in 0..d {
            for y in 0..d {
                for x in 0..d {
                    let u = (z * d + y) * d + x;
                    triplets.push((u, u, 6.5));
                    if x + 1 < d {
                        let v = u + 1;
                        triplets.push((u, v, -1.0));
                        triplets.push((v, u, -1.0));
                    }
                    if y + 1 < d {
                        let v = u + d;
                        triplets.push((u, v, -1.0));
                        triplets.push((v, u, -1.0));
                    }
                    if z + 1 < d {
                        let v = u + d * d;
                        triplets.push((u, v, -1.0));
                        triplets.push((v, u, -1.0));
                    }
                }
            }
        }
        CscMat::from_triplets(n, n, &triplets).unwrap()
    }

    #[test]
    fn symbolic_tls_and_factor_ws_fit_caps_for_2d_50x50_and_3d_24_cubed() {
        let ws_cap = linearspan_core::arena::MAX_TLS_WORKSPACE_BYTES;
        for (label, mat) in [
            ("2d_50x50", build_2d(50)),
            ("3d_16x16x16", build_3d(16)),
            ("3d_24x24x24", build_3d(24)),
        ] {
            let sym = SymbolicSparseCholesky::analyze(mat.as_view()).unwrap();
            let sym_bytes = with_symbolic_scratch(|s| Ok(s.capacity_bytes())).unwrap();
            let ws_bytes = sym.factor_workspace_bytes().unwrap();
            assert!(
                (1..=MAX_SYM_SCRATCH_BYTES).contains(&sym_bytes),
                "{label}: SymbolicScratch={sym_bytes} > {MAX_SYM_SCRATCH_BYTES}"
            );
            assert!(
                ws_bytes <= ws_cap,
                "{label}: factor_workspace_bytes={ws_bytes} > {ws_cap}"
            );
        }

        // Oversize symbolic scratch (> 4 MiB) trims back to 0 on Drop.
        with_symbolic_scratch(|s| {
            s.stamp.reserve_exact(MAX_SYM_SCRATCH_BYTES / 4 + 64);
            Ok(())
        })
        .unwrap();
        let after_trim = with_symbolic_scratch(|s| Ok(s.capacity_bytes())).unwrap();
        assert_eq!(after_trim, 0);
    }
}
