//! Gu–Eisenstat (1995) Divide-and-Conquer upper bidiagonal Singular Value Decomposition with
//! exact deflation, shifted difference-of-squares rational secular root finding, Löwner orthogonal
//! left/right singular-vector reconstruction, and half-block BLAS-3 `gemm_into_with_frame` updates
//! (`LAPACK dbdsdc` / `dlasd1`–`dlasd4` equivalent).
//!
//! Dispatched automatically by [`super::ThinSvd`] whenever $\min(m, n) \ge 128$, delegating leaf
//! subproblems ($k \le 32$) to [`super::bidiag_svd_qr`].

use linearspan_blas::{
    apply_givens_cols, apply_givens_rows, blas1::transpose_tile_col_to_row,
    blas3::gemm_into_with_frame, givens_rotation,
};
use linearspan_core::{
    Error, Mat, MatMut, Par, Result, Workspace, WorkspaceFrame, l2_norm,
    validate_finite_slice_named,
};

use super::qr_iter::bidiag_svd_qr;
use super::secular::{SvdSecularRoot, solve_and_reconstruct_svd_secular};
use crate::{centered_spectrum_shift, ilog2_floor_pos, scale_by_pow2_exp};

/// Dimension threshold (`min(m, n) >= 128`) at which [`super::ThinSvd`] dispatches to bidiagonal D&C.
pub(crate) const SVD_DC_THRESHOLD: usize = 128;

/// Keep isolated blocks and graded recursive subproblems on QR up to this size.
const DC_LEAF: usize = 32;

// A graded block can have a tiny singular value even with no tiny entries.
// Use the forward and reverse Demmel–Kahan bounds before subdividing again.
fn use_qr_leaf(d: &[f64], e: &[f64]) -> bool {
    let n = d.len();
    if n <= 8 {
        return true;
    }
    if n > DC_LEAF {
        return false;
    }
    let hi = d.iter().chain(e).map(|v| v.abs()).fold(0.0, f64::max);
    let threshold = hi * ((n as f64) * f64::EPSILON).sqrt();
    let mut mu = d[0].abs();
    let mut lam = d[n - 1].abs();
    for j in 0..n - 1 {
        if mu.min(lam) <= threshold {
            return true;
        }
        mu = d[j + 1].abs() * (mu / (mu + e[j].abs()));
        lam = d[n - 2 - j].abs() * (lam / (lam + e[n - 2 - j].abs()));
    }
    mu.min(lam) <= threshold
}

/// Sparsity support of an active left basis column (`i >= 1`) in $U_{\text{work}}$ (all zero on
/// removed middle row `m = n1`), enabling half-block BLAS-3 GEMMs on `0..n1` and `(m + 1)..k`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum UOrigin {
    /// Nonzero strictly in top rows `0..n1` (`U_1`).
    Top,
    /// Nonzero in `0..n1` and `(m + 1)..k` (zero on row `m`) after Givens deflation.
    Dense,
    /// Nonzero strictly in bottom rows `(m + 1)..k` (`U_2`).
    Bot,
}

impl UOrigin {
    #[inline]
    const fn merge(self, other: Self) -> Self {
        match (self, other) {
            (Self::Top, Self::Top) => Self::Top,
            (Self::Bot, Self::Bot) => Self::Bot,
            _ => Self::Dense,
        }
    }
}

/// Sparsity support of an active right basis row in $V_{\text{work}}^\top$, enabling half-block
/// BLAS-3 GEMMs on left columns `0..=n1` and right columns `(n1 + 1)..k`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum VOrigin {
    /// Nonzero strictly in left columns `0..=n1` (`V_1^T`).
    Top,
    /// Nonzero across `0..k` after Givens deflation between a `Top` and a `Bot` row.
    Dense,
    /// Nonzero strictly in right columns `(n1 + 1)..k` (`V_2^T`).
    Bot,
}

impl VOrigin {
    #[inline]
    const fn merge(self, other: Self) -> Self {
        match (self, other) {
            (Self::Top, Self::Top) => Self::Top,
            (Self::Bot, Self::Bot) => Self::Bot,
            _ => Self::Dense,
        }
    }
}

/// Positive-pole (`i >= 1`) arrowhead entry tracked through merge-sorting and `dlasd2` deflation.
#[derive(Debug, Clone, Copy)]
struct PosPoleEntry {
    d: f64,
    d_orig: f64,
    z: f64,
    z_orig: f64,
    slot: usize,
    u_origin: UOrigin,
    v_origin: VOrigin,
}

// Swap a pair as contiguous columns, including when a child basis
// has the parent's leading dimension. For V use a transposed view.
fn swap_basis(mut a: MatMut<'_, f64>, i: usize, j: usize) -> Result<()> {
    let rows = a.nrows();
    if rows == 0 {
        return Ok(());
    }
    if a.is_col_major() {
        let (mut left, mut right) = a.reborrow_mut().split_at_col_mut(j)?;
        if let (Some(x), Some(y)) = (
            left.col_slice_mut(0, i, rows),
            right.col_slice_mut(0, 0, rows),
        ) {
            x.swap_with_slice(y);
            return Ok(());
        }
    }
    for r in 0..rows {
        let tmp = a[(r, i)];
        a[(r, i)] = a[(r, j)];
        a[(r, j)] = tmp;
    }
    Ok(())
}

/// Canonicalize `-0.0 -> +0.0` and sort singular values `d` **descending**
/// ($\sigma_0 \ge \sigma_1 \ge \dots \ge \sigma_{k-1} \ge 0$), permuting columns of `u` and rows
/// of `vt` in lockstep (`0` heap allocations).
pub(super) fn sort_svd_descending_in_place(
    d: &mut [f64],
    mut u: MatMut<'_, f64>,
    mut vt: MatMut<'_, f64>,
) -> Result<()> {
    let k = d.len();
    // A mixed-range block may have no lossless downward shift.
    // QR and D&C both pass here, even with no unscaling step.
    for val in d.iter_mut() {
        if !val.is_finite() {
            return Err(Error::NumericalInstability {
                detail: "bidiagonal SVD produced a non-finite singular value".to_owned(),
            });
        }
        if *val == 0.0 {
            *val = 0.0;
        }
    }
    if k <= 1 || d.windows(2).all(|w| w[0] >= w[1]) {
        return Ok(());
    }
    for i in 0..(k - 1) {
        let mut max_idx = i;
        let mut max_val = d[i];
        for (j, &dj) in d.iter().enumerate().skip(i + 1) {
            if dj > max_val {
                max_val = dj;
                max_idx = j;
            }
        }
        if max_idx != i {
            d.swap(i, max_idx);
            swap_basis(u.reborrow_mut(), i, max_idx)?;
            swap_basis(vt.reborrow_mut().transpose_mut(), i, max_idx)?;
        }
    }
    Ok(())
}

// Fork once along each path. Larger merges distribute secular
// columns and matrix products over the full thread budget.
const FORK_MIN: usize = 224;
const FORK_RANGE: core::ops::Range<usize> = FORK_MIN..2 * FORK_MIN;

#[derive(Default)]
pub(crate) struct DcScratch {
    primary: BranchScratch,
    sibling: BranchScratch,
}

impl DcScratch {
    pub(super) fn prepare(&mut self, n: usize, par: Par) -> Result<()> {
        if self.primary.rotations.len() < n {
            self.primary.prepare(n)?;
        }
        // A forked right child has strictly fewer than FORK_MIN columns.
        let width = (n / 2).min(FORK_MIN);
        if parallel_children(n, par) && self.sibling.rotations.len() < width {
            self.sibling.prepare(width)?;
        }
        Ok(())
    }
}

fn parallel_children(n: usize, par: Par) -> bool {
    cfg!(feature = "rayon") && n >= FORK_MIN && par.partition_budget() > 1
}

/// All children finish before their parent begins merging.
#[derive(Default)]
struct BranchScratch {
    rotations: Vec<(f64, f64)>,
    merge: MergeScratch,
}

#[derive(Default)]
struct MergeScratch {
    merged_pos: Vec<PosPoleEntry>,
    active_pos: Vec<PosPoleEntry>,
    deflated: Vec<(f64, usize)>,
    u_perm_idx: Vec<usize>,
    v_slots: Vec<usize>,
    v_origins: Vec<VOrigin>,
    v_perm_idx: Vec<usize>,

    d_orig_arr: Vec<f64>,
    z_orig_arr: Vec<f64>,
    d_arr: Vec<f64>,
    z_arr: Vec<f64>,
    u_rows: Vec<usize>,
    v_rows: Vec<usize>,
    sigma_scaled: Vec<f64>,
    u0_col: Vec<f64>,
    v_col: Vec<f64>,
    u_col: Vec<f64>,
    poles: Vec<f64>,
    z_sec: Vec<f64>,
    weights: Vec<f64>,
    roots: Vec<SvdSecularRoot>,
    z_hat: Vec<f64>,
}

impl BranchScratch {
    fn prepare(&mut self, n: usize) -> Result<()> {
        use crate::reuse::{reserve, resize};

        let m = &mut self.merge;
        reserve(&mut m.merged_pos, n)?;
        reserve(&mut m.active_pos, n)?;
        reserve(&mut m.deflated, n)?;
        reserve(&mut m.u_perm_idx, n)?;
        reserve(&mut m.v_slots, n)?;
        reserve(&mut m.v_origins, n)?;
        reserve(&mut m.v_perm_idx, n)?;

        resize(&mut m.d_orig_arr, n, 0.0)?;
        resize(&mut m.z_orig_arr, n, 0.0)?;
        resize(&mut m.d_arr, n, 0.0)?;
        resize(&mut m.z_arr, n, 0.0)?;
        resize(&mut m.u_rows, n, 0)?;
        resize(&mut m.v_rows, n, 0)?;
        resize(&mut m.sigma_scaled, n, 0.0)?;
        resize(&mut m.u0_col, n, 0.0)?;
        resize(&mut m.v_col, n, 0.0)?;
        resize(&mut m.u_col, n, 0.0)?;
        reserve(&mut m.poles, n)?;
        reserve(&mut m.z_sec, n)?;
        reserve(&mut m.weights, n)?;
        reserve(&mut m.roots, n)?;
        resize(&mut m.z_hat, n, 0.0)?;
        resize(&mut self.rotations, n, (1.0, 0.0))?;
        Ok(())
    }
}

/// Recursively compute singular values `d[0..k]` (sorted descending) and square orthogonal factors
/// `u_out` ($k \times k$, $U$) and `vt_out` ($k \times k$, $V^\top$) of an already-equilibrated
/// upper bidiagonal matrix $B = \operatorname{bidiag}(d, e)$.
#[allow(
    clippy::too_many_arguments,
    reason = "Parent rotations survive recursion independently of the merge storage."
)]
fn bidiag_svd_dc_rec(
    d: &mut [f64],
    e: &mut [f64],
    mut u_out: MatMut<'_, f64>,
    mut vt_out: MatMut<'_, f64>,
    par: Par,
    mut frame: WorkspaceFrame<'_>,
    scratch: &mut MergeScratch,
    rotations: &mut [(f64, f64)],
    mut sibling: Option<&mut BranchScratch>,
) -> Result<()> {
    let k = d.len();
    if use_qr_leaf(d, e) {
        for i in 0..k {
            u_out[(i, i)] = 1.0;
            vt_out[(i, i)] = 1.0;
        }
        return bidiag_svd_qr(d, e, u_out, vt_out);
    }

    // Remove middle row `m = k / 2` (`n1 = m`, `n2 = k - m - 1`).
    let m = k / 2;
    let n1 = m;
    let n2 = k - m - 1;
    let alpha = d[m];
    let beta = e[m];
    let e_couple = e[n1 - 1];
    e[n1 - 1] = 0.0;
    e[m] = 0.0;

    // 1. Reduce `n1 x (n1 + 1)` top block `B_top = [B_1, e_couple * e_{n1}]` to `[B_1_tilde, 0]`
    //    in `n1` right Givens rotations (`B_top * R_0 = [B_1_tilde, 0]`).
    // Keep parent rotations in the prefix across both children.
    // Along a path the prefixes total less than k.
    let (r0_cs, tail) = rotations.split_at_mut(n1);
    r0_cs.fill((1.0, 0.0));
    {
        let d1 = &mut d[0..n1];
        let e1 = &mut e[0..(n1 - 1)];
        let mut bulge = e_couple;
        for j in (0..n1).rev() {
            if bulge == 0.0 {
                break;
            }
            let (c, s, r) = givens_rotation(d1[j], bulge);
            d1[j] = r;
            r0_cs[j] = (c, s);
            if j > 0 {
                bulge = -s * e1[j - 1];
                e1[j - 1] *= c;
            }
        }
    }

    // 2. Recursively solve square `n1 x n1` `B_1_tilde` and `n2 x n2` `B_2`.
    // Both basis blocks were cleared at the root. The siblings write
    // disjoint rectangles, leaving every other entry zero for this merge.
    {
        let (d1, drest) = d.split_at_mut(n1);
        let d2 = &mut drest[1..];
        let (e1, erest) = e.split_at_mut(n1 - 1);
        let e2 = &mut erest[2..];

        // Give independent children disjoint factor views and pieces of
        // the square merge workspace which the parent has not yet used.
        let split = if sibling.is_some()
            && FORK_RANGE.contains(&k)
            && u_out.is_col_major()
            && vt_out.is_row_major()
        {
            let left = crate::spectral::merge_bytes(n1, n1, 2, Par::Seq)?;
            let right = crate::spectral::merge_bytes(n2, n2, 2, Par::Seq)?;
            (left.saturating_add(right) <= frame.remaining_bytes()).then_some(left)
        } else {
            None
        };
        if let (Some(bytes), Some(other)) = (split, sibling.as_deref_mut()) {
            let (u_l, u_r) = u_out.reborrow_mut().split_at_col_mut(m + 1)?;
            let u1 = u_l.submatrix_mut(0, 1, n1, n1)?;
            let u2 = u_r.subrows_mut(m + 1, n2)?;
            let (vt_l, vt_r) = vt_out.reborrow_mut().split_at_row_mut(m + 1)?;
            let vt1 = vt_l.submatrix_mut(1, 0, n1, n1)?;
            let vt2 = vt_r.subcols_mut(m + 1, n2)?;
            let (f1, f2) = frame.reborrow().try_split_bytes(bytes)?;
            let mut jobs = [
                (d1, e1, u1, vt1, f1, &mut *scratch, tail),
                (
                    d2,
                    e2,
                    u2,
                    vt2,
                    f2,
                    &mut other.merge,
                    other.rotations.as_mut_slice(),
                ),
            ];
            crate::spectral::parallel_segments(par, &mut jobs, 2, |_, group| {
                for (d, e, u, v, f, m, r) in group {
                    bidiag_svd_dc_rec(
                        d,
                        e,
                        u.reborrow_mut(),
                        v.reborrow_mut(),
                        Par::Seq,
                        f.reborrow(),
                        m,
                        r,
                        None,
                    )?;
                }
                Ok(())
            })?;
        } else {
            bidiag_svd_dc_rec(
                d1,
                e1,
                u_out.reborrow_mut().submatrix_mut(0, 1, n1, n1)?,
                vt_out.reborrow_mut().submatrix_mut(1, 0, n1, n1)?,
                par,
                frame.reborrow(),
                scratch,
                tail,
                sibling.as_deref_mut(),
            )?;
            bidiag_svd_dc_rec(
                d2,
                e2,
                u_out.reborrow_mut().submatrix_mut(m + 1, m + 1, n2, n2)?,
                vt_out.reborrow_mut().submatrix_mut(m + 1, m + 1, n2, n2)?,
                par,
                frame.reborrow(),
                scratch,
                tail,
                sibling,
            )?;
        }
    }
    vt_out[(0, n1)] = 1.0;
    {
        // Row 0 holds the null direction. Rotating columns commutes with
        // the row permutation that put the first child into rows 1..=n1.
        let vt1 = vt_out.reborrow_mut().submatrix_mut(0, 0, n1 + 1, n1 + 1)?;
        let rotate = |mut basis: MatMut<'_, f64>| -> Result<()> {
            for (j, &(c, s)) in r0_cs.iter().enumerate() {
                if c != 1.0 || s != 0.0 {
                    apply_givens_cols(basis.reborrow_mut(), j, n1, c, -s)?;
                }
            }
            Ok(())
        };
        // Rotate contiguous columns in the idle merge buffer. Skip packing
        // short or mostly inactive chains.
        if n1 >= 96
            && vt1.is_row_major()
            && r0_cs.iter().filter(|&&(c, s)| c != 1.0 || s != 0.0).count() > n1 / 2
        {
            let side = n1 + 1;
            let (packed, _) = frame.reborrow().try_alloc::<f64>(side * side)?;
            let mut cols = MatMut::from_col_major_slice_mut(packed, side, side)?;
            transpose_tile_col_to_row(
                vt1.as_ref().transpose(),
                cols.reborrow_mut().transpose_mut(),
            )?;
            rotate(cols.reborrow_mut())?;
            transpose_tile_col_to_row(cols.as_ref(), vt1)?;
        } else {
            rotate(vt1)?;
        }
    }
    let d_orig_arr = &mut scratch.d_orig_arr[..k];
    d_orig_arr[0] = 0.0;
    let z_orig_arr = &mut scratch.z_orig_arr[..k];
    let d_arr = &mut scratch.d_arr[..k];
    let z_arr = &mut scratch.z_arr[..k];
    u_out[(m, 0)] = 1.0;
    for slot in 0..=n1 {
        z_orig_arr[slot] = alpha * vt_out[(slot, n1)];
    }
    for slot in (m + 1)..k {
        z_orig_arr[slot] = beta * vt_out[(slot, m + 1)];
    }
    d_orig_arr[1..=n1].copy_from_slice(&d[..n1]);
    d_orig_arr[(m + 1)..].copy_from_slice(&d[(m + 1)..]);
    d_arr.copy_from_slice(d_orig_arr);
    z_arr.copy_from_slice(z_orig_arr);

    // Exact power-of-two scaling of `(d_arr, z_arr)` into `[0.0, 2.0)`.
    let mut scale_max = 0.0_f64;
    for i in 0..k {
        scale_max = scale_max.max(d_arr[i]).max(z_arr[i].abs());
    }
    if scale_max == 0.0 {
        d.fill(0.0);
        return Ok(());
    }
    let scale_shift = -ilog2_floor_pos(scale_max);
    for i in 0..k {
        d_arr[i] = scale_by_pow2_exp(d_arr[i], scale_shift);
        z_arr[i] = scale_by_pow2_exp(z_arr[i], scale_shift);
    }
    let tol = 8.0 * f64::EPSILON * scale_by_pow2_exp(scale_max, scale_shift);

    // 4. Merge the two descending child spectra (`1..=n1` and `(n1 + 1)..k`) into ascending pole
    //    order in O(k) by reading both ranges backwards.
    let merged_pos = &mut scratch.merged_pos;
    merged_pos.clear();
    let (mut p1, mut p2) = (n1, n2);
    while p1 > 0 && p2 > 0 {
        let s1 = p1;
        let s2 = n1 + p2;
        if d_orig_arr[s1] <= d_orig_arr[s2] {
            merged_pos.push(PosPoleEntry {
                d: d_arr[s1],
                d_orig: d_orig_arr[s1],
                z: z_arr[s1],
                z_orig: z_orig_arr[s1],
                slot: s1,
                u_origin: UOrigin::Top,
                v_origin: VOrigin::Top,
            });
            p1 -= 1;
        } else {
            merged_pos.push(PosPoleEntry {
                d: d_arr[s2],
                d_orig: d_orig_arr[s2],
                z: z_arr[s2],
                z_orig: z_orig_arr[s2],
                slot: s2,
                u_origin: UOrigin::Bot,
                v_origin: VOrigin::Bot,
            });
            p2 -= 1;
        }
    }
    while p1 > 0 {
        let s1 = p1;
        merged_pos.push(PosPoleEntry {
            d: d_arr[s1],
            d_orig: d_orig_arr[s1],
            z: z_arr[s1],
            z_orig: z_orig_arr[s1],
            slot: s1,
            u_origin: UOrigin::Top,
            v_origin: VOrigin::Top,
        });
        p1 -= 1;
    }
    while p2 > 0 {
        let s2 = n1 + p2;
        merged_pos.push(PosPoleEntry {
            d: d_arr[s2],
            d_orig: d_orig_arr[s2],
            z: z_arr[s2],
            z_orig: z_orig_arr[s2],
            slot: s2,
            u_origin: UOrigin::Bot,
            v_origin: VOrigin::Bot,
        });
        p2 -= 1;
    }

    // 5. `dlasd2` exact deflation across positive poles:
    //    - Check tiny `|z_i| <= tol` FIRST so already-decoupled tiny singular values retain their
    //      exact unscaled `d_orig` without being zeroed!
    //    - Next check `d_i <= tol` (when `|z_i| > tol`): merge `z_i` into `z_0` via right Givens
    //      on `vt_out` rows `(0, slot)` and deflate singular value `0.0`.
    //    - Next check `|c * s * (d_curr - d_prev)| <= tol`: Givens-deflate on both `u_out` cols
    //      and `vt_out` rows.
    let mut z0 = z_arr[0];
    let mut z0_orig = z_orig_arr[0];
    let mut v0_origin = VOrigin::Top;
    let active_pos = &mut scratch.active_pos;
    active_pos.clear();
    let deflated = &mut scratch.deflated;
    deflated.clear();

    for mut item in merged_pos.drain(..) {
        if item.z.abs() <= tol {
            deflated.push((item.d_orig, item.slot));
            continue;
        }
        if item.d <= tol {
            let (c_g, s_g, r) = givens_rotation(z0, item.z);
            z0 = r;
            z0_orig = c_g.mul_add(z0_orig, s_g * item.z_orig);
            apply_givens_rows(vt_out.reborrow_mut(), 0, item.slot, c_g, s_g)?;
            v0_origin = v0_origin.merge(item.v_origin);
            deflated.push((0.0, item.slot));
            continue;
        }
        if let Some(prev) = active_pos.pop() {
            let (c_g, s_g, r) = givens_rotation(item.z, prev.z);
            let off_err = (c_g * s_g * (item.d - prev.d)).abs();
            if off_err <= tol {
                apply_givens_cols(u_out.reborrow_mut(), prev.slot, item.slot, c_g, -s_g)?;
                apply_givens_rows(vt_out.reborrow_mut(), prev.slot, item.slot, c_g, -s_g)?;
                let c2 = c_g * c_g;
                let s2 = s_g * s_g;
                let d_def_orig = c2 * prev.d_orig + s2 * item.d_orig;
                let d_surv = s2 * prev.d + c2 * item.d;
                let d_surv_orig = s2 * prev.d_orig + c2 * item.d_orig;
                deflated.push((d_def_orig, prev.slot));

                item.d = d_surv;
                item.d_orig = d_surv_orig;
                item.z = r;
                item.z_orig = c_g.mul_add(item.z_orig, s_g * prev.z_orig);
                item.u_origin = prev.u_origin.merge(item.u_origin);
                item.v_origin = prev.v_origin.merge(item.v_origin);
                active_pos.push(item);
            } else {
                active_pos.push(prev);
                active_pos.push(item);
            }
        } else {
            active_pos.push(item);
        }
    }

    // When all `i >= 1` poles deflated (`active_pos.is_empty()`), `M` is strictly diagonal with
    // `(0, 0) = z0_orig`, so slot `0` deflates directly with exact unscaled singular value `|z0_orig|`!
    let z0_active = z0.abs() > tol;
    if active_pos.is_empty() {
        if z0_orig < 0.0 {
            negate_col(u_out.reborrow_mut(), 0);
        }
        deflated.push((z0_orig.abs(), 0));
    }

    let p_pos = active_pos.len();
    let p = if p_pos == 0 { 0 } else { 1 + p_pos };

    if p == 0 {
        for &(d_def, slot) in deflated.iter() {
            d[slot] = d_def;
        }
    } else {
        // Build `p x p` left (`s_u_cols[:, j]`) and right (`s_v_cols[:, j]`) secular singular
        // vectors plus scaled singular values `sigma_scaled[0..p]`.
        let u_perm_idx = &mut scratch.u_perm_idx;
        u_perm_idx.clear();
        for (idx, item) in active_pos.iter().enumerate() {
            if item.u_origin == UOrigin::Top {
                u_perm_idx.push(idx);
            }
        }
        let u_k_top = u_perm_idx.len();
        for (idx, item) in active_pos.iter().enumerate() {
            if item.u_origin == UOrigin::Dense {
                u_perm_idx.push(idx);
            }
        }
        let u_k_top_dense = u_perm_idx.len();
        for (idx, item) in active_pos.iter().enumerate() {
            if item.u_origin == UOrigin::Bot {
                u_perm_idx.push(idx);
            }
        }

        let v_slots = &mut scratch.v_slots;
        v_slots.clear();
        let v_origins = &mut scratch.v_origins;
        v_origins.clear();
        v_slots.push(0_usize);
        v_origins.push(v0_origin);
        for item in active_pos.iter() {
            v_slots.push(item.slot);
            v_origins.push(item.v_origin);
        }

        let v_perm_idx = &mut scratch.v_perm_idx;
        v_perm_idx.clear();
        for (idx, &orig) in v_origins.iter().enumerate() {
            if orig == VOrigin::Top {
                v_perm_idx.push(idx);
            }
        }
        let v_k_top = v_perm_idx.len();
        for (idx, &orig) in v_origins.iter().enumerate() {
            if orig == VOrigin::Dense {
                v_perm_idx.push(idx);
            }
        }
        let v_k_top_dense = v_perm_idx.len();
        for (idx, &orig) in v_origins.iter().enumerate() {
            if orig == VOrigin::Bot {
                v_perm_idx.push(idx);
            }
        }

        // Write normalized vectors in partitioned row order and descending
        // root order, so later GEMMs consume the secular matrices directly.
        let u_rows = &mut scratch.u_rows[..p];
        u_rows[0] = 0;
        let v_rows = &mut scratch.v_rows[..p];
        for (p_row, &act_idx) in u_perm_idx.iter().enumerate() {
            u_rows[1 + act_idx] = 1 + p_row;
        }
        for (p_row, &act_idx) in v_perm_idx.iter().enumerate() {
            v_rows[act_idx] = p_row;
        }
        let (frame, _) = frame.try_split_bytes(crate::spectral::merge_bytes(k, p, 2, par)?)?;
        let (su_storage, frame) = frame.try_alloc::<f64>(p * p)?;
        let (sv_storage, frame) = frame.try_alloc::<f64>(p * p)?;
        let (perm_storage, mut gemm_frame) = frame.try_alloc::<f64>(k * k)?;
        let sigma_scaled = &mut scratch.sigma_scaled[..p];

        // The zero pole joins the secular solve only when its weight is active.
        let poles = &mut scratch.poles;
        let z_sec = &mut scratch.z_sec;
        poles.clear();
        z_sec.clear();
        if z0_active {
            poles.push(0.0);
            z_sec.push(z0);
        }
        for item in active_pos.iter() {
            poles.push(item.d);
            z_sec.push(item.z);
        }
        let roots = &mut scratch.roots;
        let z_hat = &mut scratch.z_hat[..poles.len()];
        solve_and_reconstruct_svd_secular(
            poles,
            z_sec,
            roots,
            par,
            z_hat,
            perm_storage,
            &mut scratch.weights,
        )?;
        if z0_active {
            crate::spectral::secular_columns(
                par,
                p,
                su_storage,
                sv_storage,
                perm_storage,
                |start, u_cols, v_cols, work| {
                    let (u_col, v_col) = work[..2 * p].split_at_mut(p);
                    for (idx, (left, right)) in u_cols
                        .chunks_exact_mut(p)
                        .zip(v_cols.chunks_exact_mut(p))
                        .enumerate()
                    {
                        let root_j = roots[p - 1 - start - idx];
                        for i in 0..p {
                            v_col[i] = -z_hat[i] / root_j.diff_sq_from_pole(poles, i);
                        }
                        u_col[0] = -1.0;
                        for i in 1..p {
                            u_col[i] = poles[i] * v_col[i];
                        }
                        let vn = l2_norm(v_col);
                        let un = l2_norm(u_col);
                        if vn == 0.0 || !vn.is_finite() || un == 0.0 || !un.is_finite() {
                            return Err(Error::NumericalInstability {
                                detail:
                                    "bidiag_svd_dc secular singular-vector normalization failed"
                                        .to_owned(),
                            });
                        }
                        for i in 0..p {
                            right[v_rows[i]] = v_col[i] / vn;
                            left[u_rows[i]] = u_col[i] / un;
                        }
                    }
                    Ok(())
                },
            )?;
            for (slot, root) in sigma_scaled.iter_mut().zip(roots.iter()) {
                *slot = root.sigma;
            }
        } else {
            // `|z_0| <= tol` with `p_pos >= 1`: exact zero mode `sigma_0 = 0.0` paired with
            // `p_pos` positive secular roots on `active_pos`, with Gu-Eisenstat-orthogonal left
            // nullvector `u_0 = normalize([-1, z_hat_1 / d_1, ..., z_hat_{p-1} / d_{p-1}])`.
            let mut s_u = MatMut::from_col_major_slice_mut(su_storage, p, p)?;
            let mut s_v = MatMut::from_col_major_slice_mut(sv_storage, p, p)?;
            s_v.reborrow_mut().col_mut(p - 1)?.fill(0.0);
            let u0_col = &mut scratch.u0_col[..p];
            u0_col[0] = -1.0;
            for i in 0..p_pos {
                u0_col[1 + i] = z_hat[i] / poles[i];
            }
            let u0_norm = l2_norm(u0_col);
            if u0_norm == 0.0 || !u0_norm.is_finite() {
                return Err(Error::NumericalInstability {
                    detail: "bidiag_svd_dc zero-mode left singular vector normalization failed"
                        .to_owned(),
                });
            }
            s_v[(v_rows[0], p - 1)] = 1.0;
            for i in 0..p {
                s_u[(u_rows[i], p - 1)] = u0_col[i] / u0_norm;
            }
            sigma_scaled[0] = 0.0;

            let v_col = &mut scratch.v_col[..p];
            let u_col = &mut scratch.u_col[..p];
            for (r, &root_r) in roots.iter().enumerate() {
                let j = 1 + r;
                v_col[0] = 0.0;
                u_col[0] = -1.0;
                for i in 0..p_pos {
                    let vi = -z_hat[i] / root_r.diff_sq_from_pole(poles, i);
                    v_col[1 + i] = vi;
                    u_col[1 + i] = poles[i] * vi;
                }
                let vn = l2_norm(v_col);
                let un = l2_norm(u_col);
                if vn == 0.0 || !vn.is_finite() || un == 0.0 || !un.is_finite() {
                    return Err(Error::NumericalInstability {
                        detail: "bidiag_svd_dc positive secular vector normalization failed"
                            .to_owned(),
                    });
                }
                for i in 0..p {
                    s_v[(v_rows[i], p - 1 - j)] = v_col[i] / vn;
                    s_u[(u_rows[i], p - 1 - j)] = u_col[i] / un;
                }
                sigma_scaled[j] = root_r.sigma;
            }
        }

        for j in 0..p {
            d[j] = scale_by_pow2_exp(sigma_scaled[p - 1 - j], -scale_shift);
        }

        let s_u = MatMut::from_col_major_slice_mut(su_storage, p, p)?;
        let s_v = MatMut::from_col_major_slice_mut(sv_storage, p, p)?;
        // Half-block BLAS-3 GEMM for `U_merged[:, 0..p] = U_active * S_U`:
        // - Row `m` (`n1`) comes strictly from slot `0` (`u_out[(m, 0)] == 1.0`),
        // - Rows `0..n1` multiply `Top + Dense` positive columns,
        // - Rows `(m + 1)..k` multiply `Dense + Bot` positive columns.
        {
            let mut u_perm = MatMut::from_col_major_slice_mut(perm_storage, k, k)?;
            for (off, &(d_def, src)) in deflated.iter().enumerate() {
                d[p + off] = d_def;
                u_perm
                    .reborrow_mut()
                    .col_mut(p + off)?
                    .copy_from(u_out.as_ref().col(src)?)?;
            }
            for (p_col, &pos_idx) in u_perm_idx.iter().enumerate() {
                let src_col = active_pos[pos_idx].slot;
                let start = if p_col < u_k_top_dense { 0 } else { m + 1 };
                let end = if p_col < u_k_top { n1 } else { k };
                u_perm
                    .reborrow_mut()
                    .submatrix_mut(start, p_col, end - start, 1)?
                    .copy_from(u_out.as_ref().submatrix(start, src_col, end - start, 1)?)?;
            }
            for j in p..k {
                u_out
                    .reborrow_mut()
                    .col_mut(j)?
                    .copy_from(u_perm.as_ref().col(j)?)?;
            }
            if u_k_top_dense == 0 || u_k_top == p_pos {
                u_out.reborrow_mut().subcols_mut(0, p)?.fill(0.0);
            }
            for j in 0..p {
                u_out[(m, j)] = s_u[(0, j)];
            }
            if u_k_top_dense > 0 {
                let lhs = u_perm.as_ref().submatrix(0, 0, n1, u_k_top_dense)?;
                let rhs = s_u.as_ref().subrows(1, u_k_top_dense)?;
                let dst = u_out.reborrow_mut().submatrix_mut(0, 0, n1, p)?;
                gemm_into_with_frame(0.0, dst, 1.0, lhs, rhs, par, gemm_frame.reborrow())?;
            }
            let u_k_dense_bot = p_pos - u_k_top;
            if u_k_dense_bot > 0 {
                let lhs = u_perm
                    .as_ref()
                    .submatrix(m + 1, u_k_top, n2, u_k_dense_bot)?;
                let rhs = s_u.as_ref().subrows(1 + u_k_top, u_k_dense_bot)?;
                let dst = u_out.reborrow_mut().submatrix_mut(m + 1, 0, n2, p)?;
                gemm_into_with_frame(0.0, dst, 1.0, lhs, rhs, par, gemm_frame.reborrow())?;
            }
        }

        // The U products have finished. Reuse the permutation buffer
        // for rows of VT and multiply transposed views in column-major order.
        let mut vt_perm = MatMut::from_row_major_slice_mut(perm_storage, k, k)?;
        for (off, &(_, src)) in deflated.iter().enumerate() {
            vt_perm
                .reborrow_mut()
                .row_mut(p + off)?
                .copy_from(vt_out.as_ref().row(src)?)?;
        }
        for (p_idx, &act_idx) in v_perm_idx.iter().enumerate() {
            let src_row = v_slots[act_idx];
            let start = if p_idx < v_k_top_dense { 0 } else { m + 1 };
            let end = if p_idx < v_k_top { m + 1 } else { k };
            vt_perm
                .reborrow_mut()
                .submatrix_mut(p_idx, start, 1, end - start)?
                .copy_from(vt_out.as_ref().submatrix(src_row, start, 1, end - start)?)?;
        }
        for j in p..k {
            vt_out
                .reborrow_mut()
                .row_mut(j)?
                .copy_from(vt_perm.as_ref().row(j)?)?;
        }
        if v_k_top_dense == 0 || v_k_top == p {
            vt_out.reborrow_mut().subrows_mut(0, p)?.fill(0.0);
        }
        if v_k_top_dense > 0 {
            let rhs = s_v.as_ref().subrows(0, v_k_top_dense)?;
            let lhs = vt_perm.as_ref().submatrix(0, 0, v_k_top_dense, n1 + 1)?;
            let dst = vt_out.reborrow_mut().submatrix_mut(0, 0, p, n1 + 1)?;
            gemm_into_with_frame(
                0.0,
                dst.transpose_mut(),
                1.0,
                lhs.transpose(),
                rhs,
                par,
                gemm_frame.reborrow(),
            )?;
        }
        let v_k_dense_bot = p - v_k_top;
        if v_k_dense_bot > 0 {
            let rhs = s_v.as_ref().subrows(v_k_top, v_k_dense_bot)?;
            let lhs = vt_perm
                .as_ref()
                .submatrix(v_k_top, n1 + 1, v_k_dense_bot, n2)?;
            let dst = vt_out.reborrow_mut().submatrix_mut(0, n1 + 1, p, n2)?;
            gemm_into_with_frame(
                0.0,
                dst.transpose_mut(),
                1.0,
                lhs.transpose(),
                rhs,
                par,
                gemm_frame.reborrow(),
            )?;
        }
    }

    sort_svd_descending_in_place(d, u_out, vt_out)
}

/// Negate column `col` of `u` (`u.nrows() > 0`).
#[inline]
fn negate_col(mut u: MatMut<'_, f64>, col: usize) {
    for r in 0..u.nrows() {
        let v = -u[(r, col)];
        u[(r, col)] = if v == 0.0 { 0.0 } else { v };
    }
}

/// Negate row `row` of `vt` (`vt.ncols() > 0`).
#[inline]
fn negate_row(mut vt: MatMut<'_, f64>, row: usize) {
    for c in 0..vt.ncols() {
        let v = -vt[(row, c)];
        vt[(row, c)] = if v == 0.0 { 0.0 } else { v };
    }
}

/// Compute all singular values and (optionally) accumulated left/right singular vectors of an
/// upper bidiagonal matrix $B \in \mathbb{R}^{k \times k}$ (`d` of length `k`, superdiagonal `e`
/// of length `k - 1`) via Gu–Eisenstat Divide-and-Conquer (`LAPACK dbdsdc`-equivalent).
///
/// - Non-empty outputs receive the singular vectors of B directly. A tall
///   `u` is zero-padded. The caller applies Householder reflectors afterwards.
/// - On return, `d` contains non-negative singular values sorted **descending**
///   ($\sigma_0 \ge \sigma_1 \ge \dots \ge \sigma_{k-1} \ge 0$) and `e` is zeroed.
pub(crate) fn bidiag_svd_dc(
    d: &mut [f64],
    e: &mut [f64],
    mut u: MatMut<'_, f64>,
    mut vt: MatMut<'_, f64>,
    par: Par,
    ws: &mut Workspace,
    scratch: &mut DcScratch,
) -> Result<()> {
    let k = d.len();
    let want_u = u.nrows() > 0 || u.ncols() > 0;
    let want_vt = vt.nrows() > 0 || vt.ncols() > 0;

    if k == 0 {
        if !e.is_empty() {
            return Err(Error::DimensionMismatch {
                context: "bidiag_svd_dc superdiagonal length".to_owned(),
                expected: 0,
                actual: e.len(),
            });
        }
        if want_u {
            return Err(Error::DimensionMismatch {
                context: "bidiag_svd_dc u.ncols".to_owned(),
                expected: 0,
                actual: u.ncols(),
            });
        }
        if want_vt {
            return Err(Error::DimensionMismatch {
                context: "bidiag_svd_dc vt.nrows".to_owned(),
                expected: 0,
                actual: vt.nrows(),
            });
        }
        return Ok(());
    }
    if e.len() != k - 1 {
        return Err(Error::DimensionMismatch {
            context: "bidiag_svd_dc superdiagonal length".to_owned(),
            expected: k - 1,
            actual: e.len(),
        });
    }
    if want_u && u.ncols() != k {
        return Err(Error::DimensionMismatch {
            context: "bidiag_svd_dc u.ncols".to_owned(),
            expected: k,
            actual: u.ncols(),
        });
    }
    if want_vt && vt.nrows() != k {
        return Err(Error::DimensionMismatch {
            context: "bidiag_svd_dc vt.nrows".to_owned(),
            expected: k,
            actual: vt.nrows(),
        });
    }

    validate_finite_slice_named("d", d)?;
    validate_finite_slice_named("e", e)?;

    if want_u && u.nrows() < k {
        return Err(Error::DimensionMismatch {
            context: "bidiag_svd_dc u.nrows".to_owned(),
            expected: k,
            actual: u.nrows(),
        });
    }
    if want_vt && vt.ncols() != k {
        return Err(Error::DimensionMismatch {
            context: "bidiag_svd_dc vt.ncols".to_owned(),
            expected: k,
            actual: vt.ncols(),
        });
    }
    // D&C shifts the first child by one column (one row in VT).
    // Clear each full basis once, then seed only the actual QR blocks.
    if want_u {
        u.fill(0.0);
    }
    if want_vt {
        vt.fill(0.0);
    }
    if k <= DC_LEAF {
        for i in 0..k {
            if want_u {
                u[(i, i)] = 1.0;
            }
            if want_vt {
                vt[(i, i)] = 1.0;
            }
        }
        return bidiag_svd_qr(d, e, u, vt);
    }

    let mut l_end = 0_usize;
    while l_end < k {
        let l = l_end;
        let mut hi = l;
        while hi + 1 < k && e[hi] != 0.0 {
            hi += 1;
        }
        let b_len = hi - l + 1;

        if b_len <= DC_LEAF {
            for i in l..=hi {
                if want_u {
                    u[(i, i)] = 1.0;
                }
                if want_vt {
                    vt[(i, i)] = 1.0;
                }
            }
        }
        if b_len == 1 {
            if d[l] < 0.0 {
                d[l] = -d[l];
                if want_u && u.nrows() > 0 {
                    negate_col(u.reborrow_mut(), l);
                } else if want_vt && vt.ncols() > 0 {
                    negate_row(vt.reborrow_mut(), l);
                }
            } else if d[l] == 0.0 {
                d[l] = 0.0;
            }
            l_end = l + 1;
            continue;
        }

        if b_len <= DC_LEAF {
            let u_sub = if want_u {
                u.reborrow_mut().submatrix_mut(l, l, b_len, b_len)?
            } else {
                MatMut::from_col_major_slice_mut(&mut [], 0, 0)?
            };
            let vt_sub = if want_vt {
                vt.reborrow_mut().submatrix_mut(l, l, b_len, b_len)?
            } else {
                MatMut::from_col_major_slice_mut(&mut [], 0, 0)?
            };
            bidiag_svd_qr(&mut d[l..=hi], &mut e[l..hi], u_sub, vt_sub)?;
            l_end = hi + 1;
            continue;
        }

        // Local exact power-of-two equilibration of isolated unreduced bidiagonal block `l..=hi`.
        let mut bnorm = 0.0_f64;
        let mut min_exp = i32::MAX;
        let mut max_exp = i32::MIN;
        for &dv in &d[l..=hi] {
            let av = dv.abs();
            if av > 0.0 {
                bnorm = bnorm.max(av);
                let ex = ilog2_floor_pos(av);
                min_exp = min_exp.min(ex);
                max_exp = max_exp.max(ex);
            }
        }
        for &ev in &e[l..hi] {
            let av = ev.abs();
            if av > 0.0 {
                bnorm = bnorm.max(av);
                let ex = ilog2_floor_pos(av);
                min_exp = min_exp.min(ex);
                max_exp = max_exp.max(ex);
            }
        }
        if bnorm == 0.0 {
            for ev in &mut e[l..hi] {
                *ev = 0.0;
            }
            l_end = hi + 1;
            continue;
        }

        let blk_shift = centered_spectrum_shift(min_exp, max_exp);
        if blk_shift != 0 {
            for dv in &mut d[l..=hi] {
                *dv = scale_by_pow2_exp(*dv, blk_shift);
            }
            for ev in &mut e[l..hi] {
                *ev = scale_by_pow2_exp(*ev, blk_shift);
            }
        }

        scratch.prepare(b_len, par)?;
        let frame = ws.try_scope(crate::spectral::merge_bytes(b_len, b_len, 2, par)?)?;
        let sibling = parallel_children(b_len, par).then_some(&mut scratch.sibling);
        if want_u && want_vt {
            bidiag_svd_dc_rec(
                &mut d[l..=hi],
                &mut e[l..hi],
                u.reborrow_mut().submatrix_mut(l, l, b_len, b_len)?,
                vt.reborrow_mut().submatrix_mut(l, l, b_len, b_len)?,
                par,
                frame,
                &mut scratch.primary.merge,
                &mut scratch.primary.rotations,
                sibling,
            )?;
        } else {
            let mut u_blk = Mat::<f64>::try_zeros(b_len, b_len)?;
            let mut vt_blk = Mat::<f64>::try_zeros_row_major(b_len, b_len)?;
            bidiag_svd_dc_rec(
                &mut d[l..=hi],
                &mut e[l..hi],
                u_blk.as_mut(),
                vt_blk.as_mut(),
                par,
                frame,
                &mut scratch.primary.merge,
                &mut scratch.primary.rotations,
                sibling,
            )?;
            if want_u {
                u.reborrow_mut()
                    .submatrix_mut(l, l, b_len, b_len)?
                    .copy_from(u_blk.as_ref())?;
            }
            if want_vt {
                vt.reborrow_mut()
                    .submatrix_mut(l, l, b_len, b_len)?
                    .copy_from(vt_blk.as_ref())?;
            }
        }
        if blk_shift != 0 {
            for dv in &mut d[l..=hi] {
                let unscaled = scale_by_pow2_exp(*dv, -blk_shift);
                if !unscaled.is_finite() {
                    return Err(Error::NumericalInstability {
                        detail: "bidiag_svd_dc singular value overflowed during block unscaling"
                            .to_owned(),
                    });
                }
                *dv = unscaled;
            }
        }

        l_end = hi + 1;
    }

    sort_svd_descending_in_place(d, u, vt)
}

#[cfg(test)]
mod tests {
    use linearspan_core::{Mat, Par, Workspace};
    #[test]
    fn graded_recursive_leaves_preserve_tiny_singular_values() {
        // All entries are O(1), but the smallest singular value decays as
        // 8^-n. A normwise residual cannot distinguish its loss from rounding.
        let mut ws = Workspace::new();
        for n in 9..=32 {
            let mut d = vec![0.125; n];
            let mut e = vec![1.0; n - 1];
            let mut u = Mat::zeros(n, n);
            let mut vt = Mat::zeros(n, n);
            let mut scratch = super::BranchScratch::default();
            scratch.prepare(n).unwrap();
            super::bidiag_svd_dc_rec(
                &mut d,
                &mut e,
                u.as_mut(),
                vt.as_mut(),
                Par::Seq,
                ws.try_scope(crate::spectral::merge_bytes(n, n, 2, Par::Seq).unwrap())
                    .unwrap(),
                &mut scratch.merge,
                &mut scratch.rotations,
                None,
            )
            .unwrap();
            // |det B| = product(sigma_i) exactly for this triangular B.
            let ratio = d.iter().product::<f64>() / 0.125_f64.powi(n as i32);
            assert!((ratio - 1.0).abs() < 1e-12, "n={n}, det ratio={ratio}");
        }
    }
}
