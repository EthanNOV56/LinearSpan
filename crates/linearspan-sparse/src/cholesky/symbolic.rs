//! Reusable symbolic analysis ([`SymbolicSparseCholesky`]) for sparse Cholesky factorization
//! ($P D A D P^\top = L L^\top$), including adaptive roofline selection between 4-column exact
//! simplicial panels and relaxed supernodal BLAS-3 panels.

use std::sync::Arc;

use linearspan_blas::blas3::{
    gemm_workspace_bytes, gemmt_workspace_bytes, syrk_lower_workspace_bytes,
};
use linearspan_core::{Error, Par, Result, Workspace};

use crate::amd::{
    DEFAULT_AMD_DENSE_FACTOR, NONE, SymbolicCholesky, lower_symbolic_with_dense_factor,
    resolve_dense_threshold,
};
use crate::csc::CscView;
use crate::{filled_vec, reserve_len};

/// Maximum columns per relaxed supernode (`256`), keeping 3D separators wide enough for peak
/// AVX2+FMA BLAS-3 throughput (`32 × MR`) while bounding the active `front_buf` (`<= 3.3 MiB` at
/// $32^3$, L3-resident) and `Workspace` `mmap` page-fault footprint.
pub(crate) const MAX_SUPER_COLS: usize = 256;

/// Strip width for non-contiguous frontal Schur-complement assembly (`contrib_buf <= m_d * 64`,
/// keeping `contrib_buf` L2-cache resident at every matrix order).
pub(crate) const CONTRIB_STRIP_NB: usize = 64;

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

/// Borrow the exact sorted off-diagonal row list $\mathcal{R}_S = \mathcal{L}_{s_1 - 1} \setminus \{s_1 - 1\}$
/// of a connected-subtree supernode $S = [s_0, s_1)$ directly from compressed `l_row_idx` with
/// zero duplicate row storage.
#[inline]
#[must_use]
pub(crate) fn sn_off_rows<'a>(
    row_starts: &[usize],
    l_col_ptr: &[usize],
    l_row_idx: &'a [usize],
    s1: usize,
) -> &'a [usize] {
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
    if n_ab <= 4 {
        zeros * 5 <= stored * 4 // <= 80% zeros for 2..4 SIMD register panels
    } else if n_ab <= 16 {
        zeros * 5 <= stored * 2 // <= 40% zeros for 8..16 microkernel tiles
    } else if n_ab <= 48 {
        zeros * 5 <= stored // <= 20% zeros for <= 48 panels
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
        l_row_idx: &[usize],
        fund_bounds_usize: &[usize],
        c_col_ptr: &[usize],
        c_row_idx: &[usize],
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
            let panel_elems = h_s
                .checked_mul(n_s)
                .ok_or_else(|| Error::NumericalInstability {
                    detail: "supernode dense panel size overflowed usize".to_owned(),
                })?;
            let _ = Workspace::bytes_for::<f64>(panel_elems)?;

            max_front_elems = max_front_elems.max(panel_elems);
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
                l21_len[s] = elems;
                let last_anc = col_to_sn[r_s[m_s - 1]] as usize;
                die_next[s] = die_head[last_anc];
                die_head[last_anc] = s as u32;
            }
        }

        let mut free_spans: Vec<(usize, usize)> = Vec::new(); // sorted by `start`: `(start, len)`
        reserve_len(&mut free_spans, 64)?;
        let mut l21_top = 0_usize;
        let mut peak_l21_elems = 0_usize;

        for s in 0..n_super {
            // Reclaim all descendants `d < s` whose final update completed during `s`'s assembly.
            let mut d_die = die_head[s];
            while d_die != u32::MAX {
                let d = d_die as usize;
                d_die = die_next[d];
                let mut start = sn_l21_offset[d];
                let mut len = l21_len[d];
                let idx = free_spans.partition_point(|&(st, _)| st < start);
                // Coalesce with right neighbor if contiguous.
                if idx < free_spans.len() && start + len == free_spans[idx].0 {
                    len += free_spans[idx].1;
                    free_spans.remove(idx);
                }
                // Coalesce with left neighbor if contiguous, else insert at `idx`.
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

            let need = l21_len[s];
            if need > 0 {
                // Best-fit search across active coalesced free intervals (`free_spans` stays tiny).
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
        }
        let _ = Workspace::bytes_for::<f64>(peak_l21_elems)?;
        let max_contrib_w = max_desc_m.min(max_front_width).min(CONTRIB_STRIP_NB);
        let max_contrib_elems = max_desc_m.saturating_mul(max_contrib_w);
        let _ = Workspace::bytes_for::<f64>(max_contrib_elems)?;

        // 3. Direct sequential input scatter offset table `sn_init_off` aligned 1:1 with lower-CSC
        //    `c_col_ptr[s0]..c_col_ptr[s1]` (`c_row_idx[pos] = hi >= lo`).
        let lower_nnz = c_row_idx.len();
        let _ = u32::try_from(max_front_elems).map_err(|_| Error::NumericalInstability {
            detail: "supernode panel size exceeded u32::MAX".to_owned(),
        })?;
        let mut sn_init_off = filled_vec(lower_nnz, 0_u32)?;
        for s in 0..n_super {
            let s0 = sn_col_ptr[s];
            let s1 = sn_col_ptr[s + 1];
            let n_s = s1 - s0;
            let r_s = sn_off_rows(row_starts, l_col_ptr, l_row_idx, s1);
            let h_s = n_s + r_s.len();

            for (idx, &r) in r_s.iter().enumerate() {
                row_map_scratch[r] = n_s + idx;
            }
            for lo in s0..s1 {
                let loc_c = lo - s0;
                for pos in c_col_ptr[lo]..c_col_ptr[lo + 1] {
                    let hi = c_row_idx[pos];
                    let loc_r = if hi < s1 {
                        hi - s0
                    } else {
                        row_map_scratch[hi]
                    };
                    sn_init_off[pos] = (loc_c * h_s + loc_r) as u32;
                }
            }
        }

        // 4. Per-supernode exact-CSC extraction descriptors (`sn_extract_ptr[s]..sn_extract_ptr[s+1]`)
        //    so each supernode extracts directly from L1/L2-hot `front_buf` into `l_values`.
        let mut sn_extract_ptr = filled_vec(n_super + 1, 0_u32)?;
        let mut extract_runs = Vec::new();
        reserve_len(&mut extract_runs, n_fund + n / MAX_SUPER_COLS + 1)?;
        let mut extract_rel_rows: Vec<u32> = Vec::new();

        for f in 0..n_fund {
            let f0_orig = fund_bounds_usize[f];
            let f1_orig = fund_bounds_usize[f + 1];
            let w_f_orig = f1_orig - f0_orig;
            let col_len_f0 = l_col_ptr[f0_orig + 1] - l_col_ptr[f0_orig];
            let m_f_orig = col_len_f0 - w_f_orig;

            let mut seg_start = f0_orig;
            while seg_start < f1_orig {
                let s = col_to_sn[seg_start] as usize;
                let s0 = sn_col_ptr[s];
                let s1 = sn_col_ptr[s + 1];
                let seg_end = f1_orig.min(s1);
                let n_s = s1 - s0;
                let tail_contiguous = seg_end == s1;
                let rel_offset = u32::try_from(extract_rel_rows.len()).map_err(|_| {
                    Error::NumericalInstability {
                        detail: "extract_rel_rows offset exceeded u32::MAX".to_owned(),
                    }
                })?;

                if !tail_contiguous && m_f_orig > 0 {
                    let target_len = extract_rel_rows.len() + m_f_orig;
                    reserve_len(&mut extract_rel_rows, target_len)?;
                    let f_off_rows = &l_row_idx
                        [row_starts[f0_orig] + w_f_orig..row_starts[f0_orig] + col_len_f0];
                    let s_off_rows = sn_off_rows(row_starts, l_col_ptr, l_row_idx, s1);
                    let mut s_cursor = 0_usize;
                    for &r in f_off_rows {
                        let local_r = if r < s1 {
                            r - s0
                        } else {
                            while s_cursor < s_off_rows.len() && s_off_rows[s_cursor] < r {
                                s_cursor += 1;
                            }
                            if s_off_rows.get(s_cursor) != Some(&r) {
                                return Err(Error::NumericalInstability {
                                    detail: format!(
                                        "missing exact off-diagonal row {r} in relaxed supernode {s}"
                                    ),
                                });
                            }
                            let pos = n_s + s_cursor;
                            s_cursor += 1;
                            pos
                        };
                        extract_rel_rows.push(local_r as u32);
                    }
                }

                extract_runs.push(ExtractRun {
                    f_start: seg_start as u32,
                    f_end: seg_end as u32,
                    rel_offset,
                    rel_len: if tail_contiguous { 0 } else { m_f_orig as u32 },
                    tail_contiguous,
                });
                sn_extract_ptr[s + 1] =
                    u32::try_from(extract_runs.len()).map_err(|_| Error::NumericalInstability {
                        detail: "extract_runs length exceeded u32::MAX".to_owned(),
                    })?;
                seg_start = seg_end;
            }
        }
        for s in 0..n_super {
            if sn_extract_ptr[s + 1] < sn_extract_ptr[s] {
                sn_extract_ptr[s + 1] = sn_extract_ptr[s];
            }
        }

        // 5. Tight monotonic BLAS-3 scratch byte budgets for numeric factorization & multi-RHS solve.
        let max_p1 = max_desc_m.min(max_front_width);
        let ws_desc_gemmt = gemmt_workspace_bytes(max_p1, max_desc_n, Par::Seq)?;
        let ws_desc_gemm = gemm_workspace_bytes(max_desc_m, max_p1, max_desc_n, Par::Seq)?;
        let ws_pan_gemmt = gemmt_workspace_bytes(max_front_width, max_front_width, Par::Seq)?;
        let ws_pan_syrk = syrk_lower_workspace_bytes(max_front_width, max_front_width, Par::Seq)?;
        let ws_pan_gemm =
            gemm_workspace_bytes(max_off_rows, max_front_width, max_front_width, Par::Seq)?;
        let blas_factor_ws_bytes = ws_desc_gemmt
            .max(ws_desc_gemm)
            .max(ws_pan_gemmt)
            .max(ws_pan_syrk)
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
    pub(crate) l_row_idx: Vec<usize>,
    pub(crate) base_widths: Vec<u8>,
    pub(crate) panels: Vec<usize>,
    pub(crate) row_panel_ptr: Vec<usize>,
    pub(crate) row_panels: Vec<usize>,
    pub(crate) lower_col_ptr: Vec<usize>,
    pub(crate) lower_row_idx: Vec<usize>,
    pub(crate) c_col_ptr: Vec<usize>,
    pub(crate) c_row_idx: Vec<usize>,
    pub(crate) c_map: Vec<usize>,
    pub(crate) supernodal: Option<SupernodalSymbolic>,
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
        if n > (usize::MAX >> 2) {
            return Err(Error::AllocationFailed {
                bytes: usize::MAX,
                align: align_of::<usize>(),
            });
        }
        let dense_threshold = resolve_dense_threshold(n, dense_factor)?;

        let col_ptr = pattern.col_ptr();
        let row_idx = pattern.row_idx();

        let mut lower_col_ptr = filled_vec(n + 1, 0_usize)?;
        let mut lower_starts = filled_vec(n, 0_usize)?;
        let mut lower_nnz = 0_usize;
        for col in 0..n {
            let start = col_ptr[col];
            let end = col_ptr[col + 1];
            let rows = &row_idx[start..end];
            let off = if rows.first() == Some(&col) {
                0
            } else {
                rows.partition_point(|&r| r < col)
            };
            let lower_start = start + off;
            lower_starts[col] = lower_start;
            lower_nnz = lower_nnz.checked_add(end - lower_start).ok_or_else(|| {
                Error::NumericalInstability {
                    detail: "lower-triangle nnz overflowed usize".to_owned(),
                }
            })?;
            lower_col_ptr[col + 1] = lower_nnz;
        }

        let mut lower_row_idx = filled_vec(lower_nnz, 0_usize)?;
        for col in 0..n {
            let src = &row_idx[lower_starts[col]..col_ptr[col + 1]];
            let dst = &mut lower_row_idx[lower_col_ptr[col]..lower_col_ptr[col + 1]];
            dst.copy_from_slice(src);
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
                &rows[usize::from(rows.first() == Some(&col))..]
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
        let mut unique = 0_usize;
        let mut sum_col_sq = 0_u128;
        for (&width, col) in base_widths.iter().zip(l_col_ptr.windows(2)) {
            let col_len = col[1] - col[0];
            row_starts.push(unique);
            unique += if width > 1 { 1 } else { col_len };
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

        // Permute input lower triangle into lower-CSC (`lo -> hi`, supernodal) or upper-CSC
        // (`hi -> lo`, up-looking simplicial) in a single pass with zero extra transposes.
        let mut counts = lower_starts;
        counts.fill(0);
        if use_supernodal {
            for orig_col in 0..n {
                let pcol = inv_perm[orig_col];
                for &orig_row in
                    &lower_row_idx[lower_col_ptr[orig_col]..lower_col_ptr[orig_col + 1]]
                {
                    let prow = inv_perm[orig_row];
                    counts[prow.min(pcol)] += 1;
                }
            }
        } else {
            for orig_col in 0..n {
                let pcol = inv_perm[orig_col];
                for &orig_row in
                    &lower_row_idx[lower_col_ptr[orig_col]..lower_col_ptr[orig_col + 1]]
                {
                    let prow = inv_perm[orig_row];
                    counts[prow.max(pcol)] += 1;
                }
            }
        }

        let mut c_col_ptr = filled_vec(n + 1, 0_usize)?;
        for k in 0..n {
            c_col_ptr[k + 1] = c_col_ptr[k] + counts[k];
        }
        let mut c_row_idx = filled_vec(lower_nnz, 0_usize)?;
        let mut c_map = filled_vec(lower_nnz, 0_usize)?;
        let mut write = counts;
        write.copy_from_slice(&c_col_ptr[..n]);

        if use_supernodal {
            for orig_col in 0..n {
                let pcol = inv_perm[orig_col];
                let start = lower_col_ptr[orig_col];
                let end = lower_col_ptr[orig_col + 1];
                for (idx, &orig_row) in lower_row_idx[start..end].iter().enumerate() {
                    let prow = inv_perm[orig_row];
                    let lo = prow.min(pcol);
                    let hi = prow.max(pcol);
                    let pos = write[lo];
                    c_row_idx[pos] = hi;
                    c_map[start + idx] = pos;
                    write[lo] = pos + 1;
                }
            }
        } else {
            for orig_col in 0..n {
                let pcol = inv_perm[orig_col];
                let start = lower_col_ptr[orig_col];
                let end = lower_col_ptr[orig_col + 1];
                for (idx, &orig_row) in lower_row_idx[start..end].iter().enumerate() {
                    let prow = inv_perm[orig_row];
                    let lo = prow.min(pcol);
                    let hi = prow.max(pcol);
                    let pos = write[hi];
                    c_row_idx[pos] = lo;
                    c_map[start + idx] = pos;
                    write[hi] = pos + 1;
                }
            }
        }

        let mut l_row_idx = filled_vec(unique, 0_usize)?;

        let (row_panel_ptr, row_panels, supernodal) = if use_supernodal {
            let mut fund_bounds = Vec::new();
            reserve_len(&mut fund_bounds, n + 1)?;
            fund_bounds.push(0);
            for (j, &w) in base_widths.iter().enumerate() {
                if w == 1 {
                    fund_bounds.push(j + 1);
                }
            }
            let n_fund = fund_bounds.len() - 1;
            let mut col_to_fund = filled_vec(n, 0_u32)?;
            for f in 0..n_fund {
                let f_u32 = u32::try_from(f).map_err(|_| Error::NumericalInstability {
                    detail: "fundamental supernode count exceeded u32::MAX".to_owned(),
                })?;
                for slot in &mut col_to_fund[fund_bounds[f]..fund_bounds[f + 1]] {
                    *slot = f_u32;
                }
            }

            let mut child_head = filled_vec(n_fund, u32::MAX)?;
            let mut child_next = filled_vec(n_fund, u32::MAX)?;
            for f in 0..n_fund {
                let root = fund_bounds[f + 1] - 1;
                let p = parent[root];
                if p != NONE {
                    let pf = col_to_fund[p] as usize;
                    child_next[f] = child_head[pf];
                    child_head[pf] = f as u32;
                }
            }

            let mut scratch_n = write;
            scratch_n.fill(0);
            for f in 0..n_fund {
                let tag = f + 1;
                let f0 = fund_bounds[f];
                let f1 = fund_bounds[f + 1];
                let w_f = f1 - f0;
                let col_len_f0 = l_col_ptr[f0 + 1] - l_col_ptr[f0];
                let r_base = row_starts[f0];
                for k in 0..w_f {
                    l_row_idx[r_base + k] = f0 + k;
                }
                let mut cursor = r_base + w_f;
                for lo in f0..f1 {
                    for &hi in &c_row_idx[c_col_ptr[lo]..c_col_ptr[lo + 1]] {
                        if hi >= f1 && scratch_n[hi] != tag {
                            scratch_n[hi] = tag;
                            l_row_idx[cursor] = hi;
                            cursor += 1;
                        }
                    }
                }
                let mut ch = child_head[f];
                while ch != u32::MAX {
                    let c = ch as usize;
                    let c0 = fund_bounds[c];
                    let c1 = fund_bounds[c + 1];
                    let w_c = c1 - c0;
                    let col_len_c0 = l_col_ptr[c0 + 1] - l_col_ptr[c0];
                    let start_ge = {
                        let c_off = &l_row_idx[row_starts[c0] + w_c..row_starts[c0] + col_len_c0];
                        c_off.partition_point(|&r| r < f1)
                    };
                    for pos in (row_starts[c0] + w_c + start_ge)..(row_starts[c0] + col_len_c0) {
                        let r = l_row_idx[pos];
                        if scratch_n[r] != tag {
                            scratch_n[r] = tag;
                            l_row_idx[cursor] = r;
                            cursor += 1;
                        }
                    }
                    ch = child_next[c];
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
                let off_slice = &mut l_row_idx[r_base + w_f..cursor];
                if !off_slice.is_sorted() {
                    off_slice.sort_unstable();
                }
            }

            let sn = SupernodalSymbolic::build(
                n,
                &parent,
                &l_col_ptr,
                &row_starts,
                &l_row_idx,
                &fund_bounds,
                &c_col_ptr,
                &c_row_idx,
                &mut scratch_n,
            )?;
            (Vec::new(), Vec::new(), Some(sn))
        } else {
            let mut col_write = write;
            col_write.copy_from_slice(&l_col_ptr[..n]);
            let mut visited = filled_vec(n, 0_usize)?;
            let mut reach_stack = filled_vec(n, 0_usize)?;
            let strict_lnz = nnz_l.saturating_sub(n);
            let mut row_panel_ptr = filled_vec(n + 1, 0_usize)?;
            let mut row_panels = Vec::new();
            reserve_len(&mut row_panels, strict_lnz)?;

            for k in 0..n {
                let tag = k + 1;
                visited[k] = tag;
                let mut top = n;
                for &i in &c_row_idx[c_col_ptr[k]..c_col_ptr[k + 1]] {
                    if i != k {
                        let mut path_len = 0_usize;
                        let mut r = i;
                        while r != NONE && visited[r] != tag {
                            reach_stack[path_len] = r;
                            path_len += 1;
                            visited[r] = tag;
                            r = parent[r];
                        }
                        top -= path_len;
                        reach_stack.copy_within(..path_len, top);
                    }
                }
                let mut reach = &reach_stack[top..];
                while let Some(&j) = reach.first() {
                    let width = usize::from(base_widths[j]).min(reach.len());
                    let used = match width {
                        4 if reach[1] == j + 1 && reach[2] == j + 2 && reach[3] == j + 3 => 4,
                        3 if reach[1] == j + 1 && reach[2] == j + 2 => 3,
                        2 if reach[1] == j + 1 => 2,
                        _ => 1,
                    };
                    row_panels.push((j << 2) | (used - 1));
                    for offset in 0..used {
                        let col = j + offset;
                        let pos = col_write[col];
                        l_row_idx[row_starts[col] + (pos - l_col_ptr[col])] = k;
                        col_write[col] = pos + 1;
                    }
                    reach = &reach[used..];
                }
                row_panel_ptr[k + 1] = row_panels.len();
                let k_pos = col_write[k];
                l_row_idx[row_starts[k] + (k_pos - l_col_ptr[k])] = k;
                col_write[k] = k_pos + 1;
            }
            row_panels.shrink_to_fit();

            for (j, &written) in col_write.iter().enumerate() {
                if written != l_col_ptr[j + 1] {
                    return Err(Error::NumericalInstability {
                        detail: format!(
                            "symbolic Cholesky column count mismatch at column {j}: expected {}, wrote {}",
                            l_col_ptr[j + 1] - l_col_ptr[j],
                            written - l_col_ptr[j]
                        ),
                    });
                }
            }
            (row_panel_ptr, row_panels, None)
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
                row_panel_ptr,
                row_panels,
                lower_col_ptr,
                lower_row_idx,
                c_col_ptr,
                c_row_idx,
                c_map,
                supernodal,
            }),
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
        let b_x = Workspace::bytes_for::<f64>(n)?;
        let b_usize = Workspace::bytes_for::<usize>(n)?;
        let b_exps = Workspace::bytes_for::<u32>(n)?;
        b_cvals
            .checked_add(b_x)
            .and_then(|s| s.checked_add(b_usize))
            .and_then(|s| s.checked_add(b_exps))
            .ok_or(Error::AllocationFailed {
                bytes: usize::MAX,
                align: 64,
            })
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
