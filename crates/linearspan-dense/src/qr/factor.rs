//! Blocked BLAS-3 compact-WY unpivoted fast path, Drmač–Bujanović column-pivoted Householder QR,
//! and exact power-of-two column equilibration for [`ColPivQr`].

use linearspan_blas::{
    apply_block_householder_transpose_left_in_place, block_householder_workspace_bytes,
    build_block_householder_t, dot, gemv_t_into, householder_reflector, trsv_upper_in_place,
};
use linearspan_core::{
    Error, Mat, MatMut, MatRef, Par, Result, Workspace, l2_norm, validate_finite_mat_named,
    validate_non_empty_mat,
};

use super::{ColPivQr, ColPivQrBuffer, QR_NB, apply_householder_to_slice, default_rel_tol};
use crate::reuse::{resize, resize_mat};
use crate::{centered_spectrum_shift, exceeds_rel_threshold, ilog2_floor_pos, scale_by_pow2_exp};

/// Exponent threshold outside which un-equilibrated [`ColPivQr::factor`] applies an exact uniform
/// global power-of-two pre-shift so near-`f64::MAX` (`1e308`) and subnormal (`f64::from_bits(1)`)
/// matrices never overflow Euclidean norms or underflow BLAS-2/3 inner products.
const GLOBAL_SHIFT_EXP_THRESH: i32 = 450;

/// Minimum relative diagonal conditioning ratio required to accept the blocked unpivoted fast path.
const BLOCKED_FAST_MIN_RATIO: f64 = 1e-8;

fn norm_bytes(p: usize) -> Result<usize> {
    Workspace::bytes_for::<f64>(p)?
        .checked_mul(2)
        .ok_or(Error::AllocationFailed {
            bytes: usize::MAX,
            align: 64,
        })
}

// Norms, the separation screen and the WY build/apply phases never overlap.
// Each WY build uses at most p doubles for a column-major panel.
fn prepare_workspace(m: usize, p: usize, par: Par, ws: &mut Workspace) -> Result<()> {
    let mut bytes = norm_bytes(p)?;
    if m >= p {
        for end in (QR_NB..p).step_by(QR_NB) {
            bytes = bytes.max(block_householder_workspace_bytes(
                m - (end - QR_NB),
                QR_NB,
                p - end,
                par,
            )?);
        }
    }
    ws.preallocate(bytes)
}

/// Validate a non-negative finite relative tolerance parameter.
#[inline]
fn validate_rel_tol(name: &str, tol_rel: f64) -> Result<()> {
    if !tol_rel.is_finite() {
        return Err(Error::NonFiniteInput {
            name: name.to_owned(),
            index: 0,
        });
    }
    if tol_rel < 0.0 {
        return Err(Error::InvalidInput {
            detail: format!("`{name}` must be non-negative, got {tol_rel}"),
        });
    }
    Ok(())
}

/// The owned QR copy has unit row stride even when a later panel skips earlier rows.
fn factor_unpivoted_panel_col_major(mut panel: MatMut<'_, f64>, taus: &mut [f64]) -> Result<()> {
    let rows = panel.nrows();
    let noncontiguous = || Error::InvalidInput {
        detail: "internal ColPivQr panel column is not contiguous".to_owned(),
    };
    for (j, tau_slot) in taus.iter_mut().enumerate() {
        let (mut left, mut right) = panel.reborrow_mut().split_at_col_mut(j + 1)?;
        let col_j = left
            .col_slice_mut(j, j, rows - j)
            .ok_or_else(noncontiguous)?;
        let (beta, tau) = householder_reflector(col_j);
        if !beta.is_finite() || !tau.is_finite() {
            return Err(Error::NumericalInstability {
                detail: format!("ColPivQr blocked panel reflector failed at local column {j}"),
            });
        }
        *tau_slot = tau;
        let v_tail = &col_j[1..];
        if tau != 0.0 {
            // A four-column transposed GEMV uses the same four-lane reduction
            // as four separate dots. Update each group while its data are hot.
            let grouped = if v_tail.len() >= 256 {
                right.ncols() / 4 * 4
            } else {
                0
            };
            for col in (0..grouped).step_by(4) {
                let group = right.as_ref().submatrix(j + 1, col, v_tail.len(), 4)?;
                let mut dots = [0.0; 4];
                gemv_t_into(0.0, &mut dots, 1.0, group, v_tail)?;
                for (offset, value) in dots.into_iter().enumerate() {
                    let x = right
                        .col_slice_mut(j, col + offset, rows - j)
                        .ok_or_else(noncontiguous)?;
                    super::apply_householder_with_dot(tau, v_tail, x, value)?;
                }
            }
            for c in grouped..right.ncols() {
                let rem_col = right
                    .col_slice_mut(j, c, rows - j)
                    .ok_or_else(noncontiguous)?;
                apply_householder_to_slice(tau, v_tail, rem_col)?;
            }
        }
        col_j[0] = beta;
    }
    Ok(())
}

/// Populate compact-WY block factors `t_factors[0..kb, b0..b0+kb]` across all blocks of `0..k`.
fn build_all_compact_wy_blocks(
    qr: MatRef<'_, f64>,
    taus: &[f64],
    mut t_factors: MatMut<'_, f64>,
    ws: &mut Workspace,
) -> Result<()> {
    let m = qr.nrows();
    let k = taus.len();
    let mut b0 = 0_usize;
    while b0 < k {
        let kb = (k - b0).min(QR_NB);
        let v_blk = qr.submatrix(b0, b0, m - b0, kb)?;
        let t_blk = t_factors.reborrow_mut().submatrix_mut(0, b0, kb, kb)?;
        build_block_householder_t(v_blk, &taus[b0..b0 + kb], t_blk, ws)?;
        b0 += kb;
    }
    Ok(())
}

/// Scale a finite QR design by a common power of two. Return the exponent
/// needed to recover the original, or None for an all-zero design.
pub(crate) fn scale_design(qr: &mut Mat<f64>) -> Result<Option<i32>> {
    let flat = qr
        .try_as_col_major_slice_mut()
        .ok_or_else(|| Error::InvalidInput {
            detail: "internal QR copy is not column-major".to_owned(),
        })?;
    let hi = flat.iter().fold(0.0_f64, |v, x| v.max(x.abs()));
    if hi == 0.0 {
        return Ok(None);
    }
    let high = ilog2_floor_pos(hi);
    if (-GLOBAL_SHIFT_EXP_THRESH..=GLOBAL_SHIFT_EXP_THRESH).contains(&high) {
        return Ok(Some(0));
    }
    let low = flat
        .iter()
        .filter(|&&x| x != 0.0)
        .fold(f64::INFINITY, |v, x| v.min(x.abs()));
    let low = ilog2_floor_pos(low);
    let shift = if high - low <= 1022 {
        -high
    } else {
        centered_spectrum_shift(low, high)
    };
    if low + shift < -1022
        && shift < 0
        && flat
            .iter()
            .any(|&x| scale_by_pow2_exp(scale_by_pow2_exp(x, shift), -shift) != x)
    {
        // No headroom justifies losing a nonzero direction at zero tolerance.
        return Ok(Some(0));
    }
    for v in flat {
        *v = scale_by_pow2_exp(*v, shift);
    }
    Ok(Some(-shift))
}

/// Column-pivoted QR shared with the thin-basis constructor. Only the basis
/// can stop at the first rejected diagonal. A full QR must still form R.
pub(crate) fn factor_pivoted_columns(
    qr: &mut Mat<f64>,
    taus: &mut [f64],
    mut permutation: Option<&mut [usize]>,
    stop_tol: Option<f64>,
    ws: &mut Workspace,
) -> Result<usize> {
    let (m, p) = qr.shape();
    let k = m.min(p);
    let mut first = 0.0;
    let tol3z = f64::EPSILON.sqrt();

    let frame = ws.try_scope(norm_bytes(p)?)?;
    let (cur_norms, frame) = frame.try_alloc::<f64>(p)?;
    let (orig_norms, _) = frame.try_alloc::<f64>(p)?;

    {
        let qr_flat = qr
            .try_as_col_major_slice_mut()
            .ok_or_else(|| Error::InvalidInput {
                detail: "internal ColPivQr matrix is not column-major".to_owned(),
            })?;

        for j in 0..p {
            let cn = l2_norm(&qr_flat[j * m..(j + 1) * m]);
            if !cn.is_finite() {
                return Err(Error::NumericalInstability {
                    detail: format!("ColPivQr column {j} Euclidean norm overflowed"),
                });
            }
            cur_norms[j] = cn;
            orig_norms[j] = cn;
        }

        for (j, tau_slot) in taus.iter_mut().enumerate().take(k) {
            let mut piv_col = j;
            let mut max_norm = cur_norms[j];
            for (c, &cn) in cur_norms.iter().enumerate().skip(j + 1) {
                if cn > max_norm {
                    max_norm = cn;
                    piv_col = c;
                }
            }

            if piv_col != j {
                let (left, right) = qr_flat.split_at_mut(piv_col * m);
                let col_j = &mut left[j * m..(j + 1) * m];
                let col_p = &mut right[..m];
                col_j.swap_with_slice(col_p);
                if let Some(order) = &mut permutation {
                    order.swap(j, piv_col);
                }
                cur_norms.swap(j, piv_col);
                orig_norms.swap(j, piv_col);
            }

            let (left, right) = qr_flat.split_at_mut((j + 1) * m);
            let col_j = &mut left[j * m + j..(j + 1) * m];
            let (beta, tau) = householder_reflector(col_j);
            if !beta.is_finite() || !tau.is_finite() {
                return Err(Error::NumericalInstability {
                    detail: format!("ColPivQr Householder reflector failed at step {j}"),
                });
            }
            if let Some(tol) = stop_tol {
                if j == 0 {
                    first = beta.abs();
                }
                if !exceeds_rel_threshold(beta.abs(), tol, first) {
                    return Ok(j);
                }
            }
            *tau_slot = tau;
            let v_tail = &col_j[1..];

            for (offset, rem_col) in right.chunks_exact_mut(m).enumerate() {
                let c = j + 1 + offset;
                apply_householder_to_slice(tau, v_tail, &mut rem_col[j..])?;
                // Even an identity reflector removes row j from the
                // active subproblem. Downdate the norms in either case.

                // Drmač–Bujanović (LAPACK `dlaqp2`) cancellation-guarded column norm downdate.
                if j + 1 >= m {
                    cur_norms[c] = 0.0;
                    orig_norms[c] = 0.0;
                } else if cur_norms[c] != 0.0 {
                    let ratio = (rem_col[j].abs() / cur_norms[c]).min(1.0);
                    let temp = (1.0 - ratio) * (1.0 + ratio);
                    let scale_ratio = if orig_norms[c] > 0.0 {
                        cur_norms[c] / orig_norms[c]
                    } else {
                        0.0
                    };
                    let temp2 = temp * scale_ratio * scale_ratio;
                    if temp2 <= tol3z {
                        let exact = l2_norm(&rem_col[j + 1..]);
                        if !exact.is_finite() {
                            return Err(Error::NumericalInstability {
                                detail: format!(
                                    "ColPivQr tail norm recomputation overflowed at col {c}"
                                ),
                            });
                        }
                        cur_norms[c] = exact;
                        orig_norms[c] = exact;
                    } else {
                        cur_norms[c] *= temp.sqrt();
                    }
                }
            }
            col_j[0] = beta;
        }
    }

    Ok(k)
}

// The diagonal test alone misses, for example, R = [[1, M], [0, 1]].
// The distance from column i to the span of *all* other columns equals
// 1 / ||row_i(R^-1)||_2. A pivot chosen against any subset has at least
// that distance. Bound the inverse row 1-norms by back substitution with
// absolute coefficients. See docs/NUMERICS.md for the block inequality.
fn separated_columns(qr: MatRef<'_, f64>, tol: f64, ws: &mut Workspace) -> Result<bool> {
    if tol == 0.0 {
        return Ok(true);
    }
    let (m, p) = qr.shape();
    let flat = qr
        .try_as_col_major_slice()
        .ok_or_else(|| Error::InvalidInput {
            detail: "internal QR copy is not column-major".to_owned(),
        })?;
    let (bounds, _) = ws.try_alloc::<f64>(p)?;
    let mut largest_sq = 0.0_f64;
    bounds.fill(1.0);
    for j in (0..p).rev() {
        let col = &flat[j * m..j * m + j + 1];
        let norm_sq = dot(col, col)?;
        if !norm_sq.is_finite() {
            return Ok(false);
        }
        largest_sq = largest_sq.max(norm_sq);
        let d = bounds[j] / col[j].abs();
        bounds[j] = d;
        for (dst, &value) in bounds[..j].iter_mut().zip(col) {
            *dst += value.abs() * d;
        }
    }
    // Leave headroom for rounding. A failed screen always invokes pivoting,
    // never a direct rank reduction. Zero tolerance was handled above.
    let margin = (10.0 * tol) * largest_sq.sqrt();
    if !margin.is_finite() || margin == 0.0 {
        return Ok(false);
    }
    if bounds.iter().all(|&d| d * margin < 1.0) {
        return Ok(true);
    }

    // Scalar absolute-value substitution can overestimate growth on dense
    // designs. Account for cancellation *inside* each diagonal block by
    // solving for one inverse column at a time. No full inverse is stored.
    const BLOCK: usize = 128;
    if p <= BLOCK {
        return Ok(false);
    }
    let mut col = [0.0; BLOCK];
    let mut local = [0.0; BLOCK];
    bounds.fill(1.0);
    let mut end = p;
    while end != 0 {
        let start = end.saturating_sub(BLOCK);
        let width = end - start;
        local[..width].fill(0.0);
        for j in 0..width {
            let x = &mut col[..=j];
            x[..j].fill(0.0);
            x[j] = 1.0;
            let diag = qr.submatrix(start, start, j + 1, j + 1)?;
            trsv_upper_in_place(diag, x)?;
            let weight = bounds[start + j];
            for (dst, &value) in local.iter_mut().zip(x.iter()) {
                *dst += value.abs() * weight;
            }
        }
        for (j, &d) in (start..end).zip(&local[..width]) {
            if !d.is_finite() || d * margin >= 1.0 {
                return Ok(false);
            }
            let top = &flat[j * m..j * m + start];
            for (dst, &value) in bounds[..start].iter_mut().zip(top) {
                *dst += value.abs() * d;
            }
        }
        end = start;
    }
    Ok(true)
}

impl ColPivQr {
    // Return whether any entry was nonzero and whether scaling round-tripped exactly.
    fn prepare_scaled_matrix(&mut self, a: MatRef<'_, f64>) -> Result<(bool, bool)> {
        let m = a.nrows();
        let scaled = &mut self.qr;
        let col_exps = &mut self.col_exps;
        scaled.as_mut().copy_from(a)?;
        let flat = scaled
            .try_as_col_major_slice_mut()
            .ok_or_else(|| Error::InvalidInput {
                detail: "internal ColPivQr matrix is not column-major".to_owned(),
            })?;

        if self.equilibrated {
            let mut any_nonzero = false;
            let mut lossless = true;
            for (j, exp_slot) in col_exps.iter_mut().enumerate() {
                let col_slice = &mut flat[j * m..(j + 1) * m];
                let col_max = col_slice.iter().fold(0.0_f64, |v, x| v.max(x.abs()));
                if col_max == 0.0 {
                    *exp_slot = 0;
                    continue;
                }
                any_nonzero = true;
                let e_max = ilog2_floor_pos(col_max);
                if (-1022..=1023).contains(&-e_max) {
                    let multiplier = crate::pow2_f64(-e_max);
                    for x in col_slice.iter_mut() {
                        *x *= multiplier;
                    }
                } else {
                    for x in col_slice.iter_mut() {
                        *x = scale_by_pow2_exp(*x, -e_max);
                    }
                }
                let unit_norm = l2_norm(col_slice);
                if !unit_norm.is_finite() || unit_norm == 0.0 {
                    return Err(Error::NumericalInstability {
                        detail: format!(
                            "ColPivQr::factor_equilibrated column {j} norm failed ({unit_norm})"
                        ),
                    });
                }
                let e_norm = ilog2_floor_pos(unit_norm);
                let total_exp = e_max.saturating_add(e_norm);
                // Scale the original values once. Reusing the intermediate
                // column here could round a subnormal entry a second time.
                if let Some(src) = a.col(j)?.try_as_col_major_slice()
                    && (-1022..=1022).contains(&total_exp)
                {
                    let multiplier = crate::pow2_f64(-total_exp);
                    let undo = crate::pow2_f64(total_exp);
                    for (dst, &x) in col_slice.iter_mut().zip(src) {
                        *dst = x * multiplier;
                        lossless &= *dst * undo == x;
                    }
                } else {
                    for (i, dst) in col_slice.iter_mut().enumerate() {
                        let x = a[(i, j)];
                        *dst = scale_by_pow2_exp(x, -total_exp);
                        lossless &= scale_by_pow2_exp(*dst, total_exp) == x;
                    }
                }
                *exp_slot = total_exp;
            }
            return Ok((any_nonzero, lossless));
        }

        let exponent = scale_design(scaled)?;
        col_exps.fill(exponent.unwrap_or(0));
        Ok((exponent.is_some(), true))
    }

    fn try_blocked_unpivoted(
        &mut self,
        tol_rel: f64,
        par: Par,
        ws: &mut Workspace,
    ) -> Result<Option<f64>> {
        let qr = &mut self.qr;
        let (m, p) = qr.shape();
        let t_factors = &mut self.t_factors;
        let taus = &mut self.taus;
        let mut b0 = 0_usize;
        while b0 < p {
            let kb = (p - b0).min(QR_NB);
            let b1 = b0 + kb;
            let sub_rows = m - b0;

            {
                let sub = qr.as_mut().submatrix_mut(b0, b0, sub_rows, p - b0)?;
                let (mut panel, mut trailing) = sub.split_at_col_mut(kb)?;
                factor_unpivoted_panel_col_major(panel.reborrow_mut(), &mut taus[b0..b1])?;

                let t_blk = t_factors.as_mut().submatrix_mut(0, b0, kb, kb)?;
                build_block_householder_t(panel.as_ref(), &taus[b0..b1], t_blk, ws)?;

                if b1 < p {
                    let t_blk_ref = t_factors.as_ref().submatrix(0, b0, kb, kb)?;
                    apply_block_householder_transpose_left_in_place(
                        panel.as_ref(),
                        t_blk_ref,
                        trailing.reborrow_mut(),
                        par,
                        ws,
                    )?;
                }
            }
            b0 = b1;
        }

        let mut max_diag = 0.0_f64;
        let mut min_diag = f64::INFINITY;
        for i in 0..p {
            let d = qr[(i, i)].abs();
            if !d.is_finite() {
                return Ok(None);
            }
            max_diag = max_diag.max(d);
            min_diag = min_diag.min(d);
        }
        let fast_ratio = BLOCKED_FAST_MIN_RATIO.max(10.0 * tol_rel);
        if max_diag > 0.0
            && min_diag > fast_ratio * max_diag
            && separated_columns(qr.as_ref(), tol_rel, ws)?
        {
            Ok(Some(max_diag))
        } else {
            Ok(None)
        }
    }

    fn factor_pivoted(&mut self, tol_rel: f64, ws: &mut Workspace) -> Result<f64> {
        let qr = &mut self.qr;
        let k = self.taus.len();
        factor_pivoted_columns(qr, &mut self.taus, Some(&mut self.col_perm), None, ws)?;

        let mut max_diag = 0.0_f64;
        for i in 0..k {
            let d = qr[(i, i)].abs();
            if !d.is_finite() {
                return Err(Error::NumericalInstability {
                    detail: format!("ColPivQr produced non-finite R[{i}, {i}]"),
                });
            }
            max_diag = max_diag.max(d);
        }
        let effective_tol = tol_rel * max_diag;
        if !effective_tol.is_finite() {
            return Err(Error::NumericalInstability {
                detail: "ColPivQr absolute rank threshold overflowed".to_owned(),
            });
        }
        let mut rank = 0_usize;
        if max_diag > 0.0 {
            for i in 0..k {
                if exceeds_rel_threshold(qr[(i, i)].abs(), tol_rel, max_diag) {
                    rank = i + 1;
                } else {
                    break;
                }
            }
        }

        build_all_compact_wy_blocks(qr.as_ref(), &self.taus, self.t_factors.as_mut(), ws)?;
        self.rank = rank;
        Ok(effective_tol)
    }

    fn extract_clean_r(&mut self, scaled_tol: f64) -> f64 {
        let qr = self.qr.as_ref();
        let col_exps = &self.col_exps;
        let equilibrated = self.equilibrated;
        let rank = self.rank;
        let r_mat = &mut self.r_mat;
        let (k, p) = r_mat.shape();
        for j in 0..k {
            for i in j + 1..k {
                r_mat[(i, j)] = 0.0;
            }
        }

        // For un-equilibrated factorizations that applied a uniform global shift `g`, restore the
        // true unscaled `R` and `effective_tol` whenever all entries remain finite and active
        // pivots remain strictly nonzero.
        let uniform_exp = if !equilibrated && !col_exps.is_empty() {
            col_exps[0]
        } else {
            0
        };

        if uniform_exp != 0 {
            let mut can_unscale = true;
            for j in 0..p {
                for i in 0..=j.min(k - 1) {
                    let v = scale_by_pow2_exp(qr[(i, j)], uniform_exp);
                    if !v.is_finite() {
                        can_unscale = false;
                        break;
                    }
                    r_mat[(i, j)] = v;
                }
                if !can_unscale {
                    break;
                }
            }
            if can_unscale && (rank == 0 || r_mat[(rank - 1, rank - 1)] != 0.0) {
                let unscaled_tol = scale_by_pow2_exp(scaled_tol, uniform_exp);
                if unscaled_tol.is_finite() {
                    return unscaled_tol;
                }
            }
        }

        for j in 0..p {
            for i in 0..=j.min(k - 1) {
                r_mat[(i, j)] = qr[(i, j)];
            }
        }
        scaled_tol
    }
}

impl ColPivQrBuffer {
    pub(super) fn compute(
        &mut self,
        a: MatRef<'_, f64>,
        tol: Option<f64>,
        par: Par,
        equilibrated: bool,
        ws: &mut Workspace,
        reusable: bool,
    ) -> Result<()> {
        validate_non_empty_mat(a)?;
        validate_finite_mat_named("a", a)?;
        let (m, p) = a.shape();
        let k = m.min(p);
        let tol_rel = tol.unwrap_or_else(|| default_rel_tol(m, p));
        validate_rel_tol("tol_rel", tol_rel)?;
        if reusable {
            prepare_workspace(m, p, par, ws)?;
        }

        let out = &mut self.output;
        if let Some(design) = out.scaled_design.take() {
            self.spare = design;
        }
        resize_mat(&mut out.qr, m, p)?;
        resize_mat(&mut out.r_mat, k, p)?;
        resize_mat(&mut out.t_factors, QR_NB.min(k), k)?;
        resize(&mut out.taus, k, 0.)?;
        resize(&mut out.col_perm, p, 0)?;
        resize(&mut out.col_exps, p, 0)?;
        for (j, col) in out.col_perm.iter_mut().enumerate() {
            *col = j;
        }
        out.nrows = m;
        out.ncols = p;
        out.equilibrated = equilibrated;
        out.rank = 0;
        out.effective_tol = 0.0;

        let (nonzero, lossless) = out.prepare_scaled_matrix(a)?;
        let keep_design = equilibrated && lossless && m >= p;
        if m >= p && (reusable || (keep_design && nonzero)) {
            resize_mat(&mut self.spare, m, p)?;
        } else if m < p {
            // A wide design can neither take the blocked path nor use refinement.
            self.spare = Mat::default();
        }
        if !nonzero {
            out.r_mat.as_mut().fill(0.);
            out.t_factors.as_mut().fill(0.);
            out.taus.fill(0.);
            return Ok(());
        }

        let blocked = if m >= p {
            if keep_design {
                self.spare.as_mut().copy_from(out.qr.as_ref())?;
            }
            out.try_blocked_unpivoted(tol_rel, par, ws)?
        } else {
            None
        };
        let scaled_tol = if let Some(max_diag) = blocked {
            out.rank = p;
            tol_rel * max_diag
        } else {
            if m >= p {
                if keep_design {
                    // Preserve the original column order for possible refinement.
                    out.qr.as_mut().copy_from(self.spare.as_ref())?;
                } else {
                    // The immutable input remains available if the separation test fails.
                    out.prepare_scaled_matrix(a)?;
                }
            }
            out.factor_pivoted(tol_rel, ws)?
        };
        out.effective_tol = out.extract_clean_r(scaled_tol);
        if keep_design && out.rank == p {
            out.scaled_design = Some(core::mem::take(&mut self.spare));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::{ColPivQr, ColPivQrBuffer, Mat, Par, QR_NB, Workspace};
    use linearspan_core::Col;

    fn assert_same_factor(got: &ColPivQr, expected: &ColPivQr) {
        assert_eq!(got.rank, expected.rank);
        assert_eq!(got.col_perm, expected.col_perm);
        assert_eq!(got.col_exps, expected.col_exps);
        assert_eq!(
            got.effective_tol.to_bits(),
            expected.effective_tol.to_bits()
        );
        assert_eq!(got.scaled_design, expected.scaled_design);
        assert_eq!(got.taus, expected.taus);
        for (left, right) in [
            (&got.qr, &expected.qr),
            (&got.r_mat, &expected.r_mat),
            (&got.t_factors, &expected.t_factors),
        ] {
            assert_eq!(left.shape(), right.shape());
            let bits = |a: &Mat<f64>| {
                a.try_as_col_major_slice()
                    .unwrap()
                    .iter()
                    .map(|x| x.to_bits())
                    .collect::<Vec<_>>()
            };
            assert_eq!(bits(left), bits(right));
        }
    }

    #[test]
    fn equilibrated_subnormal_scaling_rounds_once_and_disables_lossy_refinement() {
        // The original values have e_max=1, e_norm=2. Dividing the final
        // entry by 2 and then by 4 gives 0. A single division by 8 gives 1 ulp.
        let a = Mat::from_fn(17, 1, |i, _| if i < 16 { 2.0 } else { f64::from_bits(5) });
        let mut qr = ColPivQr::factor_equilibrated(a.as_ref()).unwrap();
        assert!(qr.scaled_design.is_none());
        assert_eq!(qr.col_scale_exponents(), &[3]);
        assert_eq!(qr.prepare_scaled_matrix(a.as_ref()).unwrap(), (true, false));
        assert_eq!(qr.qr[(16, 0)].to_bits(), 1);
    }

    #[test]
    fn rejected_panel_replays_global_and_lossy_column_scaling() {
        // A zero last column forces pivoting after the first reflector has
        // overwritten the input copy. Neither case keeps a refinement matrix.
        let scale = crate::pow2_f64(600);
        for equilibrated in [false, true] {
            let a = Mat::from_fn_row_major(5, 3, |i, j| match (i, j) {
                (1, 0) => scale,
                (0, 1) => 1.5 * scale,
                (4, 0) if equilibrated => f64::from_bits(1),
                _ => 0.0,
            });
            let mut slot = ColPivQrBuffer::default();
            slot.compute(
                a.as_ref(),
                None,
                Par::Seq,
                equilibrated,
                &mut Workspace::new(),
                false,
            )
            .unwrap();
            assert_eq!(slot.spare.shape(), (0, 0));
            let qr = slot.output;
            assert_eq!(qr.rank, 2);
            assert_eq!(qr.col_perm, [1, 0, 2]);
            assert_eq!(qr.qr[(0, 0)], 1.5);
            assert_eq!(qr.qr[(1, 1)], 1.0);
            assert_eq!(qr.taus, [0.0; 3]);
        }
    }

    #[test]
    #[cfg(not(miri))]
    fn tall_panel_matches_individual_reflectors_and_reuses_staging() {
        for m in [256, 257, 264, 16_417] {
            let p = 13;
            let input = Mat::from_fn(m + 2, p + 2, |i, j| {
                if i == 0 || j == 0 {
                    return f64::NAN;
                }
                let value = ((i * 79 + j * 5 + i * j * 71) % 257) as f64 - 128.;
                value / 1024. + if i == j { 16. } else { 0. }
            });
            let a = input.as_ref().submatrix(1, 1, m, p).unwrap();
            let mut reference = a.to_owned_mat();
            let flat = reference.try_as_col_major_slice_mut().unwrap();
            for j in 0..p {
                let (left, right) = flat.split_at_mut((j + 1) * m);
                let pivot = &mut left[j * m + j..];
                let (beta, tau) = super::householder_reflector(pivot);
                for col in right.chunks_exact_mut(m) {
                    super::apply_householder_to_slice(tau, &pivot[1..], &mut col[j..]).unwrap();
                }
                pivot[0] = beta;
            }
            let expected = ColPivQr::factor_with_par(a, Par::Seq).unwrap();
            for (got, want) in expected
                .qr
                .try_as_col_major_slice()
                .unwrap()
                .iter()
                .zip(flat)
            {
                assert_eq!(got.to_bits(), want.to_bits());
            }
            let parallel = ColPivQr::factor_with_par(a, Par::Threads(4)).unwrap();
            assert_same_factor(&parallel, &expected);
            let mut slot = ColPivQrBuffer::default();
            let mut ws = Workspace::new();
            let zero = Mat::<f64>::zeros(m, p);
            ColPivQr::factor_into(zero.as_ref(), None, Par::Seq, &mut slot, &mut ws).unwrap();
            let cap = ws.capacity_bytes();
            let scaled =
                ColPivQr::factor_equilibrated_into(a, None, Par::Threads(4), &mut slot, &mut ws)
                    .unwrap();
            assert!(scaled.scaled_design.is_some());
            let got = ColPivQr::factor_into(a, None, Par::Seq, &mut slot, &mut ws).unwrap();
            assert_same_factor(got, &expected);
            assert_eq!(ws.capacity_bytes(), cap);
        }
    }

    #[test]
    fn rolling_qr_reuses_zero_warmup_across_panels_layouts_and_ranks() {
        let mut slot = ColPivQrBuffer::default();
        let mut ws = Workspace::new();
        let n = QR_NB + 3;
        for (m, p) in [(n + 7, n), (n, n + 7), (n, n)] {
            let zero = Mat::zeros(m, p);
            ColPivQr::factor_into(zero.as_ref(), None, Par::Seq, &mut slot, &mut ws).unwrap();
            let capacity = ws.capacity_bytes();
            let padded = Mat::from_fn_row_major(m + 2, p + 2, |i, j| {
                if i == j {
                    2.
                } else {
                    ((i * 31 + j * 7) % 19) as f64 / 1024.
                }
            });
            let full = padded.as_ref().submatrix(1, 1, m, p).unwrap();
            let deficient = Mat::from_fn(m, p, |i, j| if j == 0 { 0. } else { full[(i, j)] });
            for (a, eq, par) in [
                (full, true, Par::Seq),
                (deficient.as_ref(), false, Par::Seq),
                (zero.as_ref(), true, Par::Seq),
                (full, false, Par::Threads(2)),
                (full, true, Par::Auto),
            ] {
                let got = if eq {
                    ColPivQr::factor_equilibrated_into(a, None, par, &mut slot, &mut ws).unwrap()
                } else {
                    ColPivQr::factor_into(a, None, par, &mut slot, &mut ws).unwrap()
                };
                let expected = if eq {
                    ColPivQr::factor_equilibrated_with_tol_and_par(
                        a,
                        super::default_rel_tol(m, p),
                        Par::Seq,
                    )
                } else {
                    ColPivQr::factor_with_par(a, Par::Seq)
                }
                .unwrap();
                assert_same_factor(got, &expected);
                if par == Par::Seq {
                    assert_eq!(ws.capacity_bytes(), capacity);
                }
            }
        }
    }

    #[test]
    fn rolling_qr_retries_after_validation_and_late_failure() {
        let mut slot = ColPivQrBuffer::default();
        let mut ws = Workspace::new();
        let tiny = crate::pow2_f64(-32);
        let a = Mat::from_row_major_slice(&[1., 3., 0., tiny], 2, 2).unwrap();
        let b = Col::from_slice(&[5., 2. * tiny]);
        let invalid = Mat::from_row_major_slice(&[1., f64::NAN, 0., 2.], 2, 2).unwrap();
        for attempt in 0..3 {
            match attempt {
                0 => {}
                1 => assert!(
                    ColPivQr::factor_into(invalid.as_ref(), None, Par::Seq, &mut slot, &mut ws)
                        .is_err()
                ),
                _ => assert!(matches!(
                    ColPivQr::factor_into(a.as_ref(), Some(f64::MAX), Par::Seq, &mut slot, &mut ws),
                    Err(linearspan_core::Error::NumericalInstability { .. })
                )),
            }
            let qr = ColPivQr::factor_equilibrated_into(
                a.as_ref(),
                Some(0.),
                Par::Seq,
                &mut slot,
                &mut ws,
            )
            .unwrap();
            assert_eq!(qr.pivot_order(), &[1, 0]);
            assert!(qr.scaled_design.is_some());
            let mut x = Col::zeros(2);
            qr.solve_ls_into(b.as_ref(), x.as_mut(), &mut ws).unwrap();
            assert!((x[0] + 1.).abs() < 1e-12 && (x[1] - 2.).abs() < 1e-12);
        }
        let lossy = Mat::from_row_major_slice(&[1e300, 0., f64::from_bits(1), 1.], 2, 2).unwrap();
        let qr =
            ColPivQr::factor_equilibrated_into(lossy.as_ref(), None, Par::Seq, &mut slot, &mut ws)
                .unwrap();
        assert_eq!(qr.rank(), 2);
        assert!(qr.scaled_design.is_none());
    }

    #[test]
    fn identity_reflector_still_removes_the_pivot_row_from_trailing_norms() {
        // The first reflector is the identity. Removing row 0 still changes
        // the trailing norms from (9, 1) to (0, 1) and requires a column swap.
        let a = Mat::from_row_major_slice(&[10., 9., 0., 0., 0., 1., 0., 0., 0.], 3, 3).unwrap();
        let qr = ColPivQr::factor(a.as_ref()).unwrap();
        assert_eq!(qr.rank(), 2);
        let basis = crate::orthonormal_basis(a.as_ref(), 1e-12).unwrap();
        assert_eq!(basis.shape(), (3, 2));
        assert_eq!(qr.pivot_order(), &[0, 2, 1]);
        let b = linearspan_core::Col::from_slice(&[10., 2., 0.]);
        let x = qr.solve_ls(b.as_ref()).unwrap();
        assert_eq!(x.as_slice(), &[1., 0., 2.]);
        assert_eq!(qr.hat_diag().unwrap(), &[1., 1., 0.]);
        let g = qr.xtx_pinv().unwrap();
        assert!((g[(0, 0)] - 0.01).abs() < 1e-17);
        assert_eq!(g[(1, 1)], 0.0);
        assert_eq!(g[(2, 2)], 1.0);
    }

    #[test]
    fn qr_zero_tolerance_retains_directions_across_wide_exponent_spans() {
        for (hi, lo) in [
            (crate::pow2_f64(500), crate::pow2_f64(-600)),
            (crate::pow2_f64(1023), f64::from_bits(3)),
        ] {
            let a = Mat::from_row_major_slice(&[hi, 0., 0., lo], 2, 2).unwrap();
            let qr = ColPivQr::factor_with_tol(a.as_ref(), 0.0).unwrap();
            assert_eq!(qr.rank(), 2);
            assert_eq!(qr.r_factor()[(1, 1)], lo);
            assert_eq!(crate::orthonormal_basis(a.as_ref(), 0.).unwrap().ncols(), 2);
            assert_eq!(ColPivQr::factor(a.as_ref()).unwrap().rank(), 1);
        }
        let a = Mat::from_row_major_slice(&[2., 0., 0., 1.], 2, 2).unwrap();
        assert!(matches!(
            ColPivQr::factor_with_tol(a.as_ref(), f64::MAX),
            Err(linearspan_core::Error::NumericalInstability { .. })
        ));
    }

    #[test]
    fn unit_diagonals_can_hide_nearly_dependent_columns() {
        // For columns (1,0) and (M,1) the CPQR pivot ratio is 1/(M²+1).
        let a = Mat::from_row_major_slice(&[1., 1024., 0., 1.], 2, 2).unwrap();
        for (tol, rank) in [
            (0.0, 2),
            (crate::pow2_f64(-21), 2),
            (crate::pow2_f64(-20), 1),
        ] {
            let qr = ColPivQr::factor_with_tol(a.as_ref(), tol).unwrap();
            assert_eq!(qr.rank(), rank);
            if rank == 1 {
                assert_eq!(qr.independent_columns(), &[1]);
            }
        }
        let a = Mat::from_row_major_slice(&[1., 1e16, 0., 1.], 2, 2).unwrap();
        assert_eq!(ColPivQr::factor(a.as_ref()).unwrap().rank(), 1);
        let n = 60;
        // R^-1 has entries 2^(j-i-1) above the diagonal.
        let k = Mat::from_fn(n, n, |i, j| {
            if i == j {
                1.
            } else if i < j {
                -1.
            } else {
                0.
            }
        });
        assert_eq!(ColPivQr::factor(k.as_ref()).unwrap().rank(), n - 1);

        // A single signed probe of either triangular solve can cancel here.
        let m = crate::pow2_f64(19);
        let a = Mat::from_row_major_slice(
            &[
                1.,
                -1.,
                2. * m,
                -4. * m,
                0.,
                1.,
                -m,
                2. * m,
                0.,
                0.,
                1.,
                -1.,
                0.,
                0.,
                0.,
                1.,
            ],
            4,
            4,
        )
        .unwrap();
        assert_eq!(
            ColPivQr::factor_with_tol(a.as_ref(), crate::pow2_f64(-32))
                .unwrap()
                .rank(),
            3
        );
    }

    #[test]
    fn block_screen_retains_cancellation_and_rejects_true_growth() {
        let n = 145;
        let mut ws = linearspan_core::Workspace::new();
        // The inverse of the unit upper triangle of ones is bidiagonal.
        // Dropping signs before substitution would instead give 2^(n-1).
        for (off, separated) in [(1., true), (-1., false)] {
            let r = Mat::from_fn(n, n, |i, j| {
                if i == j {
                    1.
                } else if i < j {
                    off
                } else {
                    0.
                }
            });
            assert_eq!(
                super::separated_columns(r.as_ref(), 1e-12, &mut ws).unwrap(),
                separated
            );
        }
    }

    #[test]
    fn padded_panels_reconstruct_extreme_scale_design_deterministically() {
        let p = QR_NB + 7;
        let m = p + 31;
        for scale in [1e-308, 1e300] {
            let a = Mat::from_fn_row_major(m, p, |i, j| {
                let offset = ((i * 17 + j * 13 + i * j) % 37) as f64 - 18.0;
                scale * (offset / 512.0 + if i == j { 2.0 } else { 0.0 })
            });
            let qr = ColPivQr::factor_with_par(a.as_ref(), Par::Seq).unwrap();
            let repeat = ColPivQr::factor_with_par(a.as_ref(), Par::Auto).unwrap();
            assert_eq!(qr.rank(), p);
            assert!(qr.pivot_order().iter().copied().eq(0..p));

            // Build thin Q independently from the individual stored reflectors.
            let mut q = Mat::from_fn(m, p, |i, j| if i == j { 1.0 } else { 0.0 });
            for r in (0..p).rev() {
                assert_eq!(qr.taus[r].to_bits(), repeat.taus[r].to_bits());
                for j in 0..p {
                    let dot =
                        (r + 1..m).fold(q[(r, j)], |sum, i| qr.qr[(i, r)].mul_add(q[(i, j)], sum));
                    let coeff = qr.taus[r] * dot;
                    q[(r, j)] -= coeff;
                    for i in r + 1..m {
                        q[(i, j)] -= coeff * qr.qr[(i, r)];
                    }
                }
            }
            let mut residual = 0.0;
            let mut norm = 0.0;
            for j in 0..p {
                for i in 0..m {
                    assert_eq!(qr.qr[(i, j)].to_bits(), repeat.qr[(i, j)].to_bits());
                    let approx = (0..=j).fold(0.0, |sum, r| {
                        q[(i, r)].mul_add(qr.r_mat[(r, j)] / scale, sum)
                    });
                    let target = a[(i, j)] / scale;
                    residual += (approx - target).powi(2);
                    norm += target * target;
                }
                for i in 0..=j {
                    let gram = (0..m).fold(0.0, |sum, r| q[(r, i)].mul_add(q[(r, j)], sum));
                    let target = if i == j { 1.0 } else { 0.0 };
                    assert!((gram - target).abs() < 1e-13);
                }
            }
            assert!((residual / norm).sqrt() < 1e-13);
        }
    }

    #[test]
    fn near_dependent_final_panel_falls_back_to_pivoting() {
        let p = QR_NB + 3;
        let mut a = Mat::from_fn(p + 7, p, |i, j| if i == j { 1.0 } else { 0.0 });
        a[(p - 2, p - 2)] = 1e-14;
        a[(p + 3, p - 2)] = 1e-14;
        let qr = ColPivQr::factor_with_tol(a.as_ref(), 1e-12).unwrap();
        assert_eq!(qr.rank(), p - 1);
        assert_eq!(qr.pivot_order()[p - 1], p - 2);
    }
}
