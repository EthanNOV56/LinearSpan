//! Blocked BLAS-3 compact-WY unpivoted fast path, Drmač–Bujanović column-pivoted Householder QR,
//! and exact power-of-two column equilibration for [`ColPivQr`].

use linearspan_blas::{
    apply_block_householder_transpose_left_in_place, build_block_householder_t,
    householder_reflector,
};
use linearspan_core::{
    Error, Mat, MatMut, MatRef, Par, Result, Workspace, l2_norm, validate_finite_mat_named,
    validate_non_empty_mat,
};

use super::{ColPivQr, QR_NB, apply_householder_to_slice};
use crate::{ilog2_floor_pos, scale_by_pow2_exp};

/// Exponent threshold outside which un-equilibrated [`ColPivQr::factor`] applies an exact uniform
/// global power-of-two pre-shift so near-`f64::MAX` (`1e308`) and subnormal (`f64::from_bits(1)`)
/// matrices never overflow Euclidean norms or underflow BLAS-2/3 inner products.
const GLOBAL_SHIFT_EXP_THRESH: i32 = 450;

/// Minimum relative diagonal conditioning ratio required to accept the blocked unpivoted fast path.
const BLOCKED_FAST_MIN_RATIO: f64 = 1e-8;

struct BlockedQrRaw {
    qr: Mat<f64>,
    t_factors: Mat<f64>,
    taus: Vec<f64>,
    max_diag: f64,
}

struct PivotedQrRaw {
    qr: Mat<f64>,
    t_factors: Mat<f64>,
    taus: Vec<f64>,
    col_perm: Vec<usize>,
    rank: usize,
    effective_tol: f64,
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

/// Factor an `(m - b0) x kb` column-major panel `panel_flat` (leading dimension `ld = m - b0`)
/// in place without column pivoting, writing `taus[0..kb]`.
fn factor_unpivoted_panel_col_major(
    panel_flat: &mut [f64],
    ld: usize,
    kb: usize,
    taus: &mut [f64],
) -> Result<()> {
    for (j, tau_slot) in taus.iter_mut().enumerate().take(kb) {
        let (left, right) = panel_flat.split_at_mut((j + 1) * ld);
        let col_j = &mut left[j * ld + j..(j + 1) * ld];
        let (beta, tau) = householder_reflector(col_j);
        if !beta.is_finite() || !tau.is_finite() {
            return Err(Error::NumericalInstability {
                detail: format!("ColPivQr blocked panel reflector failed at local column {j}"),
            });
        }
        *tau_slot = tau;
        let v_tail = &col_j[1..];
        if tau != 0.0 {
            for rem_col in right.chunks_exact_mut(ld) {
                apply_householder_to_slice(tau, v_tail, &mut rem_col[j..])?;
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

impl ColPivQr {
    fn prepare_scaled_matrix(
        a: MatRef<'_, f64>,
        equilibrate_cols: bool,
    ) -> Result<(Mat<f64>, Vec<i32>, bool)> {
        let m = a.nrows();
        let p = a.ncols();
        let mut scaled = Mat::<f64>::try_zeros(m, p)?;
        let mut col_exps = vec![0_i32; p];
        let flat = scaled
            .try_as_col_major_slice_mut()
            .ok_or_else(|| Error::InvalidInput {
                detail: "internal ColPivQr matrix is not column-major".to_owned(),
            })?;

        if equilibrate_cols {
            let mut any_nonzero = false;
            for (j, exp_slot) in col_exps.iter_mut().enumerate() {
                let col_slice = &mut flat[j * m..(j + 1) * m];
                let mut col_max = 0.0_f64;
                for (i, dst) in col_slice.iter_mut().enumerate() {
                    let v = a[(i, j)];
                    let av = v.abs();
                    if av > col_max {
                        col_max = av;
                    }
                    *dst = v;
                }
                if col_max == 0.0 {
                    *exp_slot = 0;
                    continue;
                }
                any_nonzero = true;
                let e_max = ilog2_floor_pos(col_max);
                for dst in col_slice.iter_mut() {
                    *dst = scale_by_pow2_exp(*dst, -e_max);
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
                if e_norm != 0 {
                    for (i, dst) in col_slice.iter_mut().enumerate() {
                        *dst = scale_by_pow2_exp(a[(i, j)], -total_exp);
                    }
                }
                *exp_slot = total_exp;
            }
            return Ok((scaled, col_exps, any_nonzero));
        }

        // Un-equilibrated mode: preserve exact relative column norms; apply a uniform global
        // power-of-two pre-shift only when max_abs lies outside [2^-450, 2^450].
        let mut max_abs = 0.0_f64;
        for j in 0..p {
            let col_slice = &mut flat[j * m..(j + 1) * m];
            for (i, dst) in col_slice.iter_mut().enumerate() {
                let v = a[(i, j)];
                let av = v.abs();
                if av > max_abs {
                    max_abs = av;
                }
                *dst = v;
            }
        }
        if max_abs == 0.0 {
            return Ok((scaled, col_exps, false));
        }
        let max_exp = ilog2_floor_pos(max_abs);
        if !(-GLOBAL_SHIFT_EXP_THRESH..=GLOBAL_SHIFT_EXP_THRESH).contains(&max_exp) {
            col_exps.fill(max_exp);
            for dst in flat.iter_mut() {
                *dst = scale_by_pow2_exp(*dst, -max_exp);
            }
        }
        Ok((scaled, col_exps, true))
    }

    fn try_blocked_unpivoted(
        scaled_a: MatRef<'_, f64>,
        tol_rel: f64,
        par: Par,
        ws: &mut Workspace,
    ) -> Result<Option<BlockedQrRaw>> {
        let m = scaled_a.nrows();
        let p = scaled_a.ncols();
        if m < p {
            return Ok(None);
        }

        let mut qr = Mat::<f64>::try_zeros(m, p)?;
        qr.as_mut().copy_from(scaled_a)?;
        let nb_cap = QR_NB.min(p);
        let mut t_factors = Mat::<f64>::try_zeros(nb_cap, p)?;
        let mut taus = vec![0.0_f64; p];

        let mut b0 = 0_usize;
        while b0 < p {
            let kb = (p - b0).min(QR_NB);
            let b1 = b0 + kb;
            let sub_rows = m - b0;

            {
                let sub = qr.as_mut().submatrix_mut(b0, b0, sub_rows, p - b0)?;
                let (mut panel, mut trailing) = sub.split_at_col_mut(kb)?;
                if let Some(panel_flat) = panel.try_as_col_major_slice_mut() {
                    if b0 == 0 {
                        factor_unpivoted_panel_col_major(
                            panel_flat,
                            sub_rows,
                            kb,
                            &mut taus[b0..b1],
                        )?;
                    } else {
                        Self::factor_unpivoted_panel_strided(
                            panel.reborrow_mut(),
                            &mut taus[b0..b1],
                        )?;
                    }
                } else {
                    Self::factor_unpivoted_panel_strided(panel.reborrow_mut(), &mut taus[b0..b1])?;
                }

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
        if max_diag > 0.0 && min_diag > fast_ratio * max_diag {
            Ok(Some(BlockedQrRaw {
                qr,
                t_factors,
                taus,
                max_diag,
            }))
        } else {
            Ok(None)
        }
    }

    fn factor_unpivoted_panel_strided(mut panel: MatMut<'_, f64>, taus: &mut [f64]) -> Result<()> {
        let rows = panel.nrows();
        let kb = panel.ncols();
        let mut col_buf = vec![0.0_f64; rows];
        for (j, tau_slot) in taus.iter_mut().enumerate().take(kb) {
            let len = rows - j;
            let buf = &mut col_buf[..len];
            for (off, slot) in buf.iter_mut().enumerate() {
                *slot = panel[(j + off, j)];
            }
            let (beta, tau) = householder_reflector(buf);
            if !beta.is_finite() || !tau.is_finite() {
                return Err(Error::NumericalInstability {
                    detail: format!("ColPivQr panel reflector failed at local column {j}"),
                });
            }
            *tau_slot = tau;
            panel[(j, j)] = beta;
            for (off, &v) in buf[1..].iter().enumerate() {
                panel[(j + 1 + off, j)] = v;
            }
            if tau != 0.0 {
                let v_tail = &buf[1..];
                for col in (j + 1)..kb {
                    let mut dot_val = panel[(j, col)];
                    for (off, &vt) in v_tail.iter().enumerate() {
                        dot_val = vt.mul_add(panel[(j + 1 + off, col)], dot_val);
                    }
                    let coeff = tau * dot_val;
                    panel[(j, col)] -= coeff;
                    for (off, &vt) in v_tail.iter().enumerate() {
                        panel[(j + 1 + off, col)] = (-coeff).mul_add(vt, panel[(j + 1 + off, col)]);
                    }
                }
            }
        }
        Ok(())
    }

    fn factor_pivoted(mut qr: Mat<f64>, tol_rel: f64, ws: &mut Workspace) -> Result<PivotedQrRaw> {
        let m = qr.nrows();
        let p = qr.ncols();
        let k = m.min(p);
        let tol3z = f64::EPSILON.sqrt();

        let mut col_perm: Vec<usize> = (0..p).collect();
        let mut cur_norms = vec![0.0_f64; p];
        let mut orig_norms = vec![0.0_f64; p];
        let mut taus = vec![0.0_f64; k];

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
                    col_perm.swap(j, piv_col);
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
                *tau_slot = tau;
                let v_tail = &col_j[1..];

                if tau != 0.0 {
                    for (offset, rem_col) in right.chunks_exact_mut(m).enumerate() {
                        let c = j + 1 + offset;
                        apply_householder_to_slice(tau, v_tail, &mut rem_col[j..])?;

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
                } else if j + 1 >= m {
                    for c in (j + 1)..p {
                        cur_norms[c] = 0.0;
                        orig_norms[c] = 0.0;
                    }
                }
                col_j[0] = beta;
            }
        }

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
        let mut rank = 0_usize;
        if max_diag > 0.0 {
            for i in 0..k {
                if qr[(i, i)].abs() > effective_tol {
                    rank = i + 1;
                } else {
                    break;
                }
            }
        }

        let mut t_factors = Mat::<f64>::try_zeros(QR_NB.min(k), k)?;
        build_all_compact_wy_blocks(qr.as_ref(), &taus, t_factors.as_mut(), ws)?;

        Ok(PivotedQrRaw {
            qr,
            t_factors,
            taus,
            col_perm,
            rank,
            effective_tol,
        })
    }

    fn extract_clean_r(
        qr: MatRef<'_, f64>,
        rank: usize,
        scaled_tol: f64,
        col_exps: &[i32],
        equilibrated: bool,
    ) -> Result<(Mat<f64>, f64)> {
        let m = qr.nrows();
        let p = qr.ncols();
        let k = m.min(p);
        let mut r_mat = Mat::<f64>::try_zeros(k, p)?;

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
                    return Ok((r_mat, unscaled_tol));
                }
            }
            r_mat.as_mut().fill(0.0);
        }

        for j in 0..p {
            for i in 0..=j.min(k - 1) {
                r_mat[(i, j)] = qr[(i, j)];
            }
        }
        Ok((r_mat, scaled_tol))
    }

    pub(super) fn factor_impl(
        a: MatRef<'_, f64>,
        tol_rel: f64,
        par: Par,
        equilibrated: bool,
    ) -> Result<Self> {
        validate_non_empty_mat(a)?;
        validate_finite_mat_named("a", a)?;
        validate_rel_tol("tol_rel", tol_rel)?;

        let m = a.nrows();
        let p = a.ncols();
        let k = m.min(p);

        let (scaled_a, col_exps, any_nonzero) = Self::prepare_scaled_matrix(a, equilibrated)?;
        if !any_nonzero {
            let r_mat = Mat::<f64>::try_zeros(k, p)?;
            let t_factors = Mat::<f64>::try_zeros(QR_NB.min(k), k)?;
            return Ok(Self {
                qr: scaled_a,
                scaled_design: None,
                r_mat,
                t_factors,
                taus: vec![0.0_f64; k],
                col_perm: (0..p).collect(),
                col_exps,
                equilibrated,
                nrows: m,
                ncols: p,
                rank: 0,
                effective_tol: 0.0,
            });
        }

        let mut ws = Workspace::new();
        if let Some(BlockedQrRaw {
            qr,
            t_factors,
            taus,
            max_diag,
        }) = Self::try_blocked_unpivoted(scaled_a.as_ref(), tol_rel, par, &mut ws)?
        {
            let scaled_tol = tol_rel * max_diag;
            let (r_mat, effective_tol) =
                Self::extract_clean_r(qr.as_ref(), p, scaled_tol, &col_exps, equilibrated)?;
            return Ok(Self {
                qr,
                scaled_design: equilibrated.then_some(scaled_a).filter(|scaled| {
                    col_exps.iter().enumerate().all(|(j, &exp)| {
                        (0..m).all(|i| scale_by_pow2_exp(scaled[(i, j)], exp) == a[(i, j)])
                    })
                }),
                r_mat,
                t_factors,
                taus,
                col_perm: (0..p).collect(),
                col_exps,
                equilibrated,
                nrows: m,
                ncols: p,
                rank: p,
                effective_tol,
            });
        }

        let PivotedQrRaw {
            qr,
            t_factors,
            taus,
            col_perm,
            rank,
            effective_tol: scaled_tol,
        } = Self::factor_pivoted(scaled_a, tol_rel, &mut ws)?;
        let (r_mat, effective_tol) =
            Self::extract_clean_r(qr.as_ref(), rank, scaled_tol, &col_exps, equilibrated)?;

        // Pivoting consumed the scaled input. Reconstruct only for full column rank.
        let mut scaled_design = None;
        if equilibrated && rank == p {
            let mut scaled = Mat::<f64>::try_zeros(m, p)?;
            let mut lossless = true;
            for (j, &exp) in col_exps.iter().enumerate() {
                for i in 0..m {
                    let v = scale_by_pow2_exp(a[(i, j)], -exp);
                    scaled[(i, j)] = v;
                    lossless &= scale_by_pow2_exp(v, exp) == a[(i, j)];
                }
            }
            scaled_design = lossless.then_some(scaled);
        }
        Ok(Self {
            scaled_design,
            qr,
            r_mat,
            t_factors,
            taus,
            col_perm,
            col_exps,
            equilibrated,
            nrows: m,
            ncols: p,
            rank,
            effective_tol,
        })
    }
}
