//! Positive-semidefinite spectral projections (`project_psd`, `nearest_psd*`,
//! `nearest_psd_with_rel_floor*`) and matrix functions (`sqrt_psd`, `inv_sqrt_psd`,
//! `psd_pinv_with_rank`) on [`SymEig`].

use linearspan_blas::blas3::{syrk_lower_into_with_frame, syrk_lower_workspace_bytes};
use linearspan_blas::{axpy, blas1::ordered_dot, syrk_into};
use linearspan_core::{
    Error, Mat, MatMut, MatRef, Par, Result, Workspace, auto_gemm_par, validate_finite_mat_named,
};

use super::dc::{SYMEIG_DC_THRESHOLD, merge_view_bytes, tridiag_eig_dc_with_frame};
use super::tridiag::{
    SYMEIG_NB, accumulate_q_frame_bytes, accumulate_tridiag_q_with_frame,
    tridiag_reduce_frame_bytes, tridiag_reduce_with_frame,
};
use super::{SymEig, scale_by_pow2_i64, sturm, symmetric_avg, tridiag_eig_qr};
use crate::spectral::internal_error;
use crate::{
    exceeds_rel_threshold, ilog2_floor_pos, scale_by_pow2_exp, validate_non_empty_square_mat,
};

#[inline]
fn clean_zero(v: f64) -> f64 {
    if v == 0.0 { 0.0 } else { v }
}

/// Validate an optional relative tolerance `tol` (`None` -> `default_rel`).
#[inline]
fn resolve_opt_rel_tol(name: &str, tol: Option<f64>, default_rel: f64) -> Result<f64> {
    match tol {
        Some(t) => {
            if !t.is_finite() {
                return Err(Error::NonFiniteInput {
                    name: name.to_owned(),
                    index: 0,
                });
            }
            if t < 0.0 {
                return Err(Error::InvalidInput {
                    detail: format!("`{name}` must be non-negative, got {t}"),
                });
            }
            Ok(clean_zero(t))
        }
        None => Ok(default_rel),
    }
}

/// Validate a required non-negative finite scalar floor parameter (`>= 0.0`).
#[inline]
fn validate_nonneg_finite_param(context: &str, name: &str, val: f64) -> Result<f64> {
    if !val.is_finite() {
        return Err(Error::NonFiniteInput {
            name: name.to_owned(),
            index: 0,
        });
    }
    if val < 0.0 {
        return Err(Error::InvalidInput {
            detail: format!("{context} requires {name} >= 0.0, got {val}"),
        });
    }
    Ok(clean_zero(val))
}

/// Compute $\tau = \max(\text{abs\_floor},\, \text{rel\_floor} \cdot \max(\lambda_{\max}, 0))$
/// without silent overflow or unrepresentable positive-floor underflow.
#[inline]
fn effective_psd_floor(
    context: &str,
    abs_floor: f64,
    rel_floor: f64,
    lam_max_pos: f64,
) -> Result<f64> {
    if rel_floor == 0.0 || lam_max_pos <= 0.0 {
        return Ok(abs_floor);
    }
    let rel_term = rel_floor * lam_max_pos;
    if !rel_term.is_finite() {
        return Err(Error::NumericalInstability {
            detail: format!(
                "{context}: relative eigenvalue floor rel_floor * lambda_max overflowed finite f64"
            ),
        });
    }
    if rel_term == 0.0 && abs_floor == 0.0 {
        return Err(Error::NumericalInstability {
            detail: format!(
                "{context}: positive relative eigenvalue floor rel_floor * lambda_max underflowed to zero"
            ),
        });
    }
    Ok(abs_floor.max(rel_term))
}

/// Compute exponent-centered square-root weights `out_roots[k] = sqrt(diag[k]) * 2^{half_shift}`
/// for non-negative `diag`, returning `(unscale_exp, all_normal)` where
/// `unscale_exp = -2 * i64::from(half_shift)` and `all_normal` indicates whether every positive
/// squared product stays strictly inside normal `f64` (`[2^-1016, 2^1012]`, `<= 610`-decade spread)
/// so BLAS-3 `syrk_lower` can run without subnormal underflow.
fn fill_centered_sqrt_weights(diag: &[f64], out_roots: &mut [f64]) -> (i64, bool) {
    let mut min_half = i32::MAX;
    let mut max_half = i32::MIN;
    for &dk in diag {
        if dk > 0.0 {
            let h = ilog2_floor_pos(dk).div_euclid(2);
            min_half = min_half.min(h);
            max_half = max_half.max(h);
        }
    }
    if max_half == i32::MIN {
        out_roots.fill(0.0);
        return (0, true);
    }

    let ideal_shift = -((min_half + max_half) / 2);
    let hi_cap = 505 - max_half;
    let lo_cap = -508 - min_half;
    let all_normal = lo_cap <= hi_cap;
    let half_shift = if all_normal {
        ideal_shift.clamp(lo_cap, hi_cap)
    } else {
        hi_cap
    };

    for (slot, &dk) in out_roots.iter_mut().zip(diag.iter()) {
        if dk > 0.0 {
            let e_k = ilog2_floor_pos(dk);
            let m_k = scale_by_pow2_exp(dk, -e_k);
            let h_k = e_k.div_euclid(2);
            let odd_scale = if e_k.rem_euclid(2) == 1 {
                core::f64::consts::SQRT_2
            } else {
                1.0
            };
            *slot = scale_by_pow2_exp(m_k.sqrt() * odd_scale, h_k + half_shift);
        } else {
            *slot = 0.0;
        }
    }
    (-2 * i64::from(half_shift), all_normal)
}

/// Symmetrize `m` in place using overflow-safe off-diagonal averaging with `+0.0` normalization
/// and exact bitwise symmetry (`m[(i, j)].to_bits() == m[(j, i)].to_bits()`).
#[inline]
fn symmetrize_clean_in_place(mut m: MatMut<'_, f64>) {
    let n = m.nrows();
    for j in 0..n {
        m[(j, j)] = clean_zero(m[(j, j)]);
        for i in (j + 1)..n {
            let v = clean_zero(symmetric_avg(m[(i, j)], m[(j, i)]));
            m[(i, j)] = v;
            m[(j, i)] = v;
        }
    }
}

/// Copy a column-major `n x n` buffer `src` into `dst`.
#[inline]
fn commit_col_major_to_mat(src: &[f64], n: usize, mut dst: MatMut<'_, f64>) {
    if let Some(flat) = dst.try_as_col_major_slice_mut() {
        flat.copy_from_slice(&src[..n * n]);
    } else {
        for j in 0..n {
            for i in 0..n {
                dst[(i, j)] = src[j * n + i];
            }
        }
    }
}

/// Zero-allocation in-place column-major lower-triangle Cholesky SPD check (`A = L L^T`),
/// returning `true` iff every pivot of `a_col_major` (`n x n`) is finite and strictly positive.
fn certify_spd_col_major_in_place(a_col_major: &mut [f64], n: usize) -> Result<bool> {
    for j in 0..n {
        let mut sum_sq = 0.0_f64;
        for k in 0..j {
            let l_jk = a_col_major[k * n + j];
            sum_sq = l_jk.mul_add(l_jk, sum_sq);
        }
        let diag = a_col_major[j * n + j] - sum_sq;
        if !diag.is_finite() || diag <= 0.0 {
            return Ok(false);
        }
        let l_jj = diag.sqrt();
        if !l_jj.is_finite() || l_jj <= 0.0 {
            return Ok(false);
        }
        a_col_major[j * n + j] = l_jj;

        if j + 1 < n {
            let (prev_cols, rest_cols) = a_col_major.split_at_mut(j * n);
            let dst_tail = &mut rest_cols[j + 1..n];
            for k in 0..j {
                let l_jk = prev_cols[k * n + j];
                if l_jk != 0.0 {
                    axpy(-l_jk, &prev_cols[k * n + j + 1..(k + 1) * n], dst_tail)?;
                }
            }
            for v in dst_tail.iter_mut() {
                *v /= l_jj;
                if !v.is_finite() {
                    return Ok(false);
                }
            }
        }
    }
    Ok(true)
}

/// Exact [`Workspace`] byte footprint required by [`SymEig::nearest_psd_in_place`] and
/// [`SymEig::nearest_psd_with_rel_floor_in_place`] for an $n \times n$ matrix across the
/// Cholesky SPD shortcut, blocked BLAS-3 tridiagonalization, Cuppen D&C / Wilkinson QR, and
/// BLAS-3 `syrk_lower` reconstruction.
fn nearest_psd_workspace_bytes(n: usize) -> Result<usize> {
    let overflow = || Error::AllocationFailed {
        bytes: usize::MAX,
        align: 64,
    };
    let nn = n.checked_mul(n).ok_or_else(overflow)?;
    let panel_elems = n.checked_mul(SYMEIG_NB).ok_or_else(overflow)?;
    let mat_bytes = Workspace::bytes_for::<f64>(nn)?;
    let w_panel_bytes = Workspace::bytes_for::<f64>(panel_elems)?;
    let vec_bytes = Workspace::bytes_for::<f64>(n)?;

    // Persistent across EVD + reconstruction: `work_buf` (n*n), `q_buf` (n*n), and 4 vectors (`d`, `e`, `taus`, `p`).
    let persistent = mat_bytes
        .checked_mul(2)
        .and_then(|b| b.checked_add(vec_bytes.checked_mul(4)?))
        .ok_or_else(overflow)?;

    // Transient `scratch` high-water mark across disjoint sub-phases:
    // 1) Symmetrization staging: `sym_buf` (n*n).
    // 2) Blocked tridiagonalization: `w_panel` (n * SYMEIG_NB) + `tridiag_reduce_frame_bytes(n)`.
    let tridiag_transient = w_panel_bytes
        .checked_add(tridiag_reduce_frame_bytes(n)?)
        .ok_or_else(overflow)?;
    // 3) Cuppen D&C (`n >= SYMEIG_DC_THRESHOLD`): `merge_view_bytes(n) + merge_bytes(n, n, 1, Seq)`.
    let dc_transient = if n >= SYMEIG_DC_THRESHOLD {
        merge_view_bytes(n)?
            .checked_add(crate::spectral::merge_bytes(n, n, 1, Par::Seq)?)
            .ok_or_else(overflow)?
    } else {
        0
    };
    // 4) Compact-WY Q accumulation (`reduced = true` or graded QR fallback `reduced = false`).
    let wy_transient = accumulate_q_frame_bytes(n, true)?.max(accumulate_q_frame_bytes(n, false)?);
    // 5) Exact Sturm leading-minor certification when `n >= 128` (`3 * words(n)` i64s).
    let sturm_transient = if n >= SYMEIG_DC_THRESHOLD {
        let words = n
            .checked_mul(2101)
            .map(|bits| bits.div_ceil(30) + 4)
            .and_then(|w| w.checked_mul(3))
            .ok_or_else(overflow)?;
        Workspace::bytes_for::<i64>(words)?
    } else {
        0
    };
    // 6) BLAS-3 `syrk_lower_into_with_frame` reconstruction.
    let syrk_transient = syrk_lower_workspace_bytes(n, n, Par::Seq)?;

    let peak_transient = mat_bytes
        .max(tridiag_transient)
        .max(dc_transient)
        .max(wy_transient)
        .max(sturm_transient)
        .max(syrk_transient);

    persistent.checked_add(peak_transient).ok_or_else(overflow)
}

/// Shared zero-allocation in-place PSD cone projection onto
/// $\{S \succeq \tau I\}$ with $\tau = \max(\text{abs\_floor},\, \text{rel\_floor} \cdot \max(\lambda_{\max}, 0))$
/// on pre-validated finite `n x n` `a_mut` and validated non-negative finite floors.
///
/// Stages all intermediate work inside `ws` so any error leaves `a_mut` completely unmodified.
fn nearest_psd_core_in_place(
    context: &str,
    mut a_mut: MatMut<'_, f64>,
    abs_floor: f64,
    rel_floor: f64,
    ws: &mut Workspace,
) -> Result<()> {
    let n = a_mut.nrows();
    if n == 1 {
        let a00 = a_mut[(0, 0)];
        let tau = effective_psd_floor(context, abs_floor, rel_floor, a00.max(0.0))?;
        let v = clean_zero(a00.max(tau));
        a_mut[(0, 0)] = v;
        return Ok(());
    }

    // Reserve the deterministic maximum Workspace footprint for dimension `n` up front so a
    // Workspace warmed on the fast path never reallocates if a later iteration hits EVD.
    let total_ws_bytes = nearest_psd_workspace_bytes(n)?;
    let frame = ws.try_scope(total_ws_bytes)?;
    let nn = n * n;
    let (work_buf, f1) = frame.try_alloc::<f64>(nn)?;
    let (q_buf, f2) = f1.try_alloc::<f64>(nn)?;
    let (d_buf, f3) = f2.try_alloc::<f64>(n)?;
    let (e_buf, f4) = f3.try_alloc::<f64>(n)?;
    let (taus_buf, f5) = f4.try_alloc::<f64>(n)?;
    let (p_buf, mut scratch) = f5.try_alloc::<f64>(n)?;

    let (scaling, global_shift) = {
        let scaling = {
            let (sym_buf, _) = scratch.reborrow().try_alloc::<f64>(nn)?;

            // Step 1: Build bitwise-symmetric average in `sym_buf` in L1-friendly 32x32 tiles
            // without mutating `a_mut` yet. Defer exponent extraction until after the scan.
            let mut max_abs = 0.0_f64;
            let mut min_nonzero = f64::INFINITY;
            let mut min_diag = f64::INFINITY;
            const STRIPE: usize = 32;
            for start in (0..n).step_by(STRIPE) {
                let end = n.min(start + STRIPE);
                for j in 0..end {
                    if j >= start {
                        let djj = clean_zero(a_mut[(j, j)]);
                        min_diag = min_diag.min(djj);
                        let adjj = djj.abs();
                        if (adjj != 0.0) & (adjj < min_nonzero) {
                            min_nonzero = adjj;
                        }
                        if adjj > max_abs {
                            max_abs = adjj;
                        }
                        sym_buf[j * n + j] = djj;
                    }
                    for i in start.max(j + 1)..end {
                        let v = clean_zero(symmetric_avg(a_mut[(i, j)], a_mut[(j, i)]));
                        let av = v.abs();
                        if (av != 0.0) & (av < min_nonzero) {
                            min_nonzero = av;
                        }
                        if av > max_abs {
                            max_abs = av;
                        }
                        sym_buf[j * n + i] = v;
                        sym_buf[i * n + j] = v;
                    }
                }
            }

            if max_abs == 0.0 {
                a_mut.fill(0.0);
                if abs_floor > 0.0 {
                    for i in 0..n {
                        a_mut[(i, i)] = abs_floor;
                    }
                }
                return Ok(());
            }

            let min_exp = ilog2_floor_pos(min_nonzero);
            let max_exp = ilog2_floor_pos(max_abs);

            // Step 2: Fast Gershgorin + O(n^3 / 6) shifted Cholesky SPD certificate when `rel_floor == 0.0`.
            // When `rel_floor > 0.0`, `tau` depends on `lambda_max`, so full EVD runs directly.
            if rel_floor == 0.0 && min_diag > abs_floor {
                let eq_shift = -ilog2_floor_pos(max_abs);
                if min_exp + eq_shift >= -960 {
                    let mu_eq = scale_by_pow2_exp(abs_floor, eq_shift);
                    if mu_eq.is_finite() {
                        let nf_eps = (n as f64) * f64::EPSILON;
                        let mut gershgorin_certified = true;
                        let mut norm_inf_eq = 0.0_f64;
                        for i in 0..n {
                            let dii = scale_by_pow2_exp(sym_buf[i * n + i], eq_shift);
                            let mut off_sum = 0.0_f64;
                            for j in 0..n {
                                if j != i {
                                    off_sum +=
                                        scale_by_pow2_exp(sym_buf[j * n + i].abs(), eq_shift);
                                }
                            }
                            let row_norm = dii.abs() + off_sum;
                            norm_inf_eq = norm_inf_eq.max(row_norm);
                            let gersh_lo = dii - (1.0 + nf_eps) * off_sum;
                            let gersh_req = mu_eq + 2.0 * nf_eps * row_norm;
                            if !gersh_lo.is_finite()
                                || !gersh_req.is_finite()
                                || gersh_lo <= gersh_req
                            {
                                gershgorin_certified = false;
                            }
                        }
                        if gershgorin_certified {
                            commit_col_major_to_mat(sym_buf, n, a_mut);
                            return Ok(());
                        }

                        // Shifted Cholesky SPD certificate on `\tilde{A} - (\tilde{\mu} + \delta) I`,
                        // where `\delta = 8 n eps ||\tilde{A}||_\infty` dominates Wilkinson's backward
                        // error bound so Cholesky success certifies `\lambda_{\min}(A) > abs_floor`.
                        let margin = 8.0 * nf_eps * norm_inf_eq;
                        let total_shift = mu_eq + margin;
                        if total_shift.is_finite() {
                            let mut diag_ok = true;
                            for j in 0..n {
                                let d_shifted =
                                    scale_by_pow2_exp(sym_buf[j * n + j], eq_shift) - total_shift;
                                if d_shifted <= 0.0 {
                                    diag_ok = false;
                                    break;
                                }
                                work_buf[j * n + j] = d_shifted;
                                for i in (j + 1)..n {
                                    work_buf[j * n + i] =
                                        scale_by_pow2_exp(sym_buf[j * n + i], eq_shift);
                                }
                            }
                            if diag_ok && certify_spd_col_major_in_place(work_buf, n)? {
                                commit_col_major_to_mat(sym_buf, n, a_mut);
                                return Ok(());
                            }
                        }
                    }
                }
            }

            let scaling = sturm::Scaling::new(a_mut.as_ref(), min_exp, max_exp);
            let shift = scaling.shift();
            if shift == 0 {
                for j in 0..n {
                    work_buf[j * n + j..j * n + n].copy_from_slice(&sym_buf[j * n + j..j * n + n]);
                }
            } else {
                for j in 0..n {
                    for i in j..n {
                        work_buf[j * n + i] = scale_by_pow2_exp(sym_buf[j * n + i], shift);
                    }
                }
            }
            scaling
        };

        // Step 3: Zero-allocation BLAS-3 tridiagonalization + Cuppen D&C (`n >= 128`) or
        // Wilkinson QR (`n < 128`) + BLAS-3 compact-WY basis accumulation inside `scratch`.
        let use_dc = n >= SYMEIG_DC_THRESHOLD && !scaling.use_qr();
        let e_slice = &mut e_buf[..n - 1];
        let taus_slice = &mut taus_buf[..n.saturating_sub(2)];

        {
            let (w_panel, tridiag_frame) = scratch.reborrow().try_alloc::<f64>(n * SYMEIG_NB)?;
            let work_mat = MatMut::from_col_major_slice_mut(work_buf, n, n)?;
            tridiag_reduce_with_frame(
                work_mat,
                d_buf,
                e_slice,
                taus_slice,
                w_panel,
                p_buf,
                tridiag_frame,
            )
            .map_err(internal_error)?;
        }

        let global_shift = scaling.restore_pairs(d_buf, e_slice, taus_slice);
        if use_dc {
            let q_mat = MatMut::from_col_major_slice_mut(q_buf, n, n)?;
            tridiag_eig_dc_with_frame(d_buf, e_slice, q_mat, scratch.reborrow())
                .map_err(internal_error)?;
        }
        {
            let work_ref = MatRef::from_col_major_slice(work_buf, n, n)?;
            let q_mat = MatMut::from_col_major_slice_mut(q_buf, n, n)?;
            accumulate_tridiag_q_with_frame(
                work_ref,
                taus_slice,
                q_mat,
                use_dc,
                scratch.reborrow(),
            )
            .map_err(internal_error)?;
        }
        if !use_dc {
            let q_mat = MatMut::from_col_major_slice_mut(q_buf, n, n)?;
            tridiag_eig_qr(d_buf, e_slice, q_mat).map_err(internal_error)?;
        }
        (scaling, global_shift)
    };

    if scaling.restore(d_buf, global_shift, scratch.reborrow())? {
        let retained = d_buf.iter().filter(|&&x| x != 0.0).count();
        if retained < n {
            crate::spectral_rank::check_rank(a_mut.as_ref(), true, retained, work_buf, p_buf)?;
        }
    }

    let tau = effective_psd_floor(context, abs_floor, rel_floor, d_buf[n - 1].max(0.0))?;

    // If every true eigenvalue already satisfies `lam >= tau`, preserve the exact symmetrized entries.
    if d_buf[0] >= tau {
        symmetrize_clean_in_place(a_mut);
        return Ok(());
    }

    let mut max_d = 0.0_f64;
    for lam in d_buf.iter_mut() {
        let c = (*lam).max(tau);
        *lam = c;
        max_d = max_d.max(c);
    }
    if max_d == 0.0 {
        a_mut.fill(0.0);
        return Ok(());
    }

    let (unscale_exp, all_normal) = fill_centered_sqrt_weights(d_buf, p_buf);
    if all_normal {
        // Pack only the `r_pos` strictly positive clipped columns (`root > 0.0`) contiguously into
        // `work_buf` (`n x r_pos`) and reconstruct the lower triangle into `q_buf` via BLAS-3
        // `syrk_lower_into_with_frame` (halving FLOPs again when negative modes clip to `0.0`).
        let mut r_pos = 0_usize;
        for (k, &root) in p_buf.iter().enumerate() {
            if root > 0.0 {
                let src_off = k * n;
                let dst_off = r_pos * n;
                for i in 0..n {
                    work_buf[dst_off + i] = q_buf[src_off + i] * root;
                }
                r_pos += 1;
            }
        }
        let w_pos = MatRef::from_col_major_slice(&work_buf[..n * r_pos], n, r_pos)?;
        let out_mat = MatMut::from_col_major_slice_mut(q_buf, n, n)?;
        syrk_lower_into_with_frame(0.0, out_mat, 1.0, w_pos, Par::Seq, scratch)?;

        for j in 0..n {
            for i in j..n {
                let val = scale_by_pow2_i64(q_buf[j * n + i], unscale_exp).clamp(-max_d, max_d);
                if !val.is_finite() {
                    return Err(Error::NumericalInstability {
                        detail: format!("{context} reconstruction overflowed finite f64"),
                    });
                }
                let clean = clean_zero(val);
                q_buf[j * n + i] = clean;
                q_buf[i * n + j] = clean;
            }
        }
    } else {
        // Cold >610-decade spectrum (`lo_cap > hi_cap`): use exact `scaled_triple_sum` so
        // subnormal positive modes coexist accurately alongside near-`f64::MAX` modes.
        for (k, &root) in p_buf.iter().enumerate() {
            let q_col_off = k * n;
            for i in 0..n {
                work_buf[i * n + k] = q_buf[q_col_off + i] * root;
            }
        }
        for j in 0..n {
            let w_row_j = &work_buf[j * n..(j + 1) * n];
            for i in j..n {
                let w_row_i = &work_buf[i * n..(i + 1) * n];
                let (mant, exp) = linearspan_core::exact::scaled_triple_sum(
                    w_row_i.iter().zip(w_row_j).map(|(&a, &b)| [a, b, 1.0]),
                )?;
                let val =
                    scale_by_pow2_i64(mant, i64::from(exp) + unscale_exp).clamp(-max_d, max_d);
                if !val.is_finite() {
                    return Err(Error::NumericalInstability {
                        detail: format!("{context} reconstruction overflowed finite f64"),
                    });
                }
                let clean = clean_zero(val);
                q_buf[j * n + i] = clean;
                q_buf[i * n + j] = clean;
            }
        }
    }
    commit_col_major_to_mat(q_buf, n, a_mut);
    Ok(())
}

impl SymEig {
    /// Reconstruct a bitwise-symmetric PSD matrix $Q \operatorname{diag}(d) Q^\top$ from finite
    /// non-negative spectral weights `diag` (`len == self.len()`), equilibrating extreme scales so
    /// subnormal spectra avoid double-quantization and near-`f64::MAX` bounded spectra never
    /// overflow from unit-vector rounding.
    fn reconstruct_nonneg_diag(&self, diag: &[f64]) -> Result<Mat<f64>> {
        let n = self.len();
        let mut out = Mat::<f64>::try_zeros(n, n)?;
        let max_d = diag.iter().copied().fold(0.0_f64, f64::max);
        if max_d == 0.0 {
            return Ok(out);
        }
        if !max_d.is_finite() {
            return Err(Error::NumericalInstability {
                detail: "SymEig spectral reconstruction weight overflowed finite f64 range"
                    .to_owned(),
            });
        }

        let mut roots = vec![0.0_f64; n];
        let (unscale_exp, all_normal) = fill_centered_sqrt_weights(diag, &mut roots);
        let r_pos = roots.iter().filter(|&&r| r > 0.0).count();
        if r_pos == 0 {
            return Ok(out);
        }
        if all_normal {
            let par = auto_gemm_par(n, r_pos, n);
            let mut ws = Workspace::new();
            let mut w = Mat::<f64>::try_zeros(n, r_pos)?;
            let mut col = 0_usize;
            for (j, &root) in roots.iter().enumerate() {
                if root > 0.0 {
                    for i in 0..n {
                        w[(i, col)] = self.eigenvectors[(i, j)] * root;
                    }
                    col += 1;
                }
            }
            syrk_into(0.0, out.as_mut(), 1.0, w.as_ref(), par, &mut ws)?;

            for j in 0..n {
                for i in j..n {
                    let val = scale_by_pow2_i64(out[(i, j)], unscale_exp).clamp(-max_d, max_d);
                    if !val.is_finite() {
                        return Err(Error::NumericalInstability {
                            detail: "SymEig spectral reconstruction overflowed finite f64 range"
                                .to_owned(),
                        });
                    }
                    let clean = clean_zero(val);
                    out[(i, j)] = clean;
                    out[(j, i)] = clean;
                }
            }
        } else {
            let mut wt_buf = vec![0.0_f64; n * r_pos];
            let mut col = 0_usize;
            for (j, &root) in roots.iter().enumerate() {
                if root > 0.0 {
                    for i in 0..n {
                        wt_buf[i * r_pos + col] = self.eigenvectors[(i, j)] * root;
                    }
                    col += 1;
                }
            }
            for j in 0..n {
                let w_row_j = &wt_buf[j * r_pos..(j + 1) * r_pos];
                for i in j..n {
                    let w_row_i = &wt_buf[i * r_pos..(i + 1) * r_pos];
                    let (mant, exp) = linearspan_core::exact::scaled_triple_sum(
                        w_row_i.iter().zip(w_row_j).map(|(&a, &b)| [a, b, 1.0]),
                    )?;
                    let val =
                        scale_by_pow2_i64(mant, i64::from(exp) + unscale_exp).clamp(-max_d, max_d);
                    if !val.is_finite() {
                        return Err(Error::NumericalInstability {
                            detail: "SymEig spectral reconstruction overflowed finite f64 range"
                                .to_owned(),
                        });
                    }
                    let clean = clean_zero(val);
                    out[(i, j)] = clean;
                    out[(j, i)] = clean;
                }
            }
        }
        Ok(out)
    }

    /// Reconstruct the Frobenius-nearest symmetric matrix in $\{S \succeq \mu I\}$
    /// ($\mu = \text{min\_eig} \ge 0$) directly from an already-computed [`SymEig`] factorization
    /// by clamping eigenvalues below `min_eig` ($Q \operatorname{diag}(\max(\lambda_i, \mu)) Q^\top$).
    ///
    /// Guarantees exact bitwise symmetry (`out[(i, j)].to_bits() == out[(j, i)].to_bits()`).
    /// When starting from an unfactored matrix, prefer [`Self::nearest_psd`] or
    /// [`Self::nearest_psd_in_place`] to exploit the $O(n^3 / 6)$ Cholesky SPD certificate shortcut.
    ///
    /// # Errors
    ///
    /// Returns [`Error::NonFiniteInput`] if `min_eig` is non-finite, [`Error::InvalidInput`] if
    /// `min_eig < 0.0`, or [`Error::AllocationFailed`] / [`Error::NumericalInstability`].
    pub fn project_psd(&self, min_eig: f64) -> Result<Mat<f64>> {
        let min_eig = validate_nonneg_finite_param("SymEig::project_psd", "min_eig", min_eig)?;
        let clipped: Vec<f64> = self
            .eigenvalues
            .iter()
            .map(|&lam| lam.max(min_eig))
            .collect();
        self.reconstruct_nonneg_diag(&clipped)
    }

    /// Project a square matrix `a` (symmetrized as $\frac{1}{2}(A + A^\top)$) onto the positive
    /// semidefinite cone $\{S \succeq \mu I\}$ ($\mu = \text{min\_eig} \ge 0$), using a fast
    /// $O(n^2)$ Gershgorin + $O(n^3 / 6)$ [`crate::Cholesky`] SPD certificate shortcut before
    /// falling back to full symmetric eigendecomposition.
    ///
    /// Guarantees exact bitwise symmetry (`out[(i, j)].to_bits() == out[(j, i)].to_bits()`).
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidInput`] if `a` is empty or `min_eig < 0.0`,
    /// [`Error::DimensionMismatch`] if `a` is not square, [`Error::NonFiniteInput`] if `a` or
    /// `min_eig` is non-finite, [`Error::ConvergenceFailure`] if EVD fallback fails to converge,
    /// or [`Error::AllocationFailed`] / [`Error::NumericalInstability`].
    pub fn nearest_psd(a: MatRef<'_, f64>, min_eig: f64) -> Result<Mat<f64>> {
        let n = validate_non_empty_square_mat("SymEig::nearest_psd", a)?;
        validate_finite_mat_named("a", a)?;
        let min_eig = validate_nonneg_finite_param("SymEig::nearest_psd", "min_eig", min_eig)?;
        let mut out = Mat::<f64>::try_zeros(n, n)?;
        out.as_mut().copy_from(a)?;
        let mut ws = Workspace::new();
        nearest_psd_core_in_place("SymEig::nearest_psd", out.as_mut(), min_eig, 0.0, &mut ws)?;
        Ok(out)
    }

    /// Project `a_mut` **in place** onto the positive semidefinite cone $\{S \succeq \mu I\}$
    /// ($\mu = \text{min\_eig} \ge 0$) using a reusable 64-byte aligned [`Workspace`] (`0` heap
    /// allocations after warm-up across both the SPD shortcut and the full EVD clipping path).
    ///
    /// 1. Forms the overflow-safe symmetric part $\frac{1}{2}(A + A^\top)$ without mutating
    ///    `a_mut` until success is certified (leaving `a_mut` unmodified on any error).
    /// 2. Checks an $O(n^2)$ rounding-safe Gershgorin lower-bound certificate; if inconclusive and
    ///    every diagonal exceeds `min_eig`, attempts an $O(n^3 / 6)$ shifted
    ///    [`crate::Cholesky`] SPD certificate on an equilibrated workspace copy of
    ///    $A - (\mu + \delta) I$. When certified, commits the exact symmetrized entries to `a_mut`
    ///    without eigenvector reconstruction roundoff.
    /// 3. Otherwise executes zero-allocation BLAS-3 tridiagonalization + Cuppen D&C (`n >= 128`)
    ///    or Wilkinson QR (`n < 128`) inside `ws`, commits the exact symmetrized entries if
    ///    $\lambda_{\min} \ge \mu$, or reconstructs $Q \operatorname{diag}(\max(\lambda_i, \mu)) Q^\top$
    ///    via compact-support BLAS-3 `syrk_lower` with exact bitwise symmetry.
    ///
    /// # Errors
    ///
    /// Same error conditions as [`Self::nearest_psd`]. All errors leave `a_mut` unmodified.
    pub fn nearest_psd_in_place(
        a_mut: MatMut<'_, f64>,
        min_eig: f64,
        ws: &mut Workspace,
    ) -> Result<()> {
        validate_non_empty_square_mat("SymEig::nearest_psd_in_place", a_mut.as_ref())?;
        validate_finite_mat_named("a", a_mut.as_ref())?;
        let min_eig =
            validate_nonneg_finite_param("SymEig::nearest_psd_in_place", "min_eig", min_eig)?;
        nearest_psd_core_in_place("SymEig::nearest_psd_in_place", a_mut, min_eig, 0.0, ws)
    }

    /// Project a square matrix `a` (symmetrized as $\frac{1}{2}(A + A^\top)$) onto the positive
    /// semidefinite cone $\{S \succeq \tau I\}$ with combined absolute and relative spectral floor
    ///
    /// $$\tau = \max\!\left(\text{abs\_floor},\; \text{rel\_floor} \cdot \max(\lambda_{\max}, 0)\right)$$
    ///
    /// for finite `abs_floor >= 0.0` and finite `rel_floor >= 0.0`.
    ///
    /// - When `rel_floor == 0.0`, exploits the same $O(n^2)$ Gershgorin and $O(n^3 / 6)$ shifted
    ///   [`crate::Cholesky`] SPD certificate fast path as [`Self::nearest_psd`].
    /// - When `rel_floor > 0.0`, computes the full spectrum to determine $\lambda_{\max}$ and
    ///   lifts every eigenvalue below $\tau$ (including small positive eigenvalues
    ///   $0 < \lambda_i < \tau$) to $\tau$.
    /// - When all eigenvalues satisfy $\lambda_i \le 0$, $\max(\lambda_{\max}, 0) = 0$ so
    ///   $\tau = \text{abs\_floor}$.
    /// - Guarantees exact bitwise symmetry (`out[(i, j)].to_bits() == out[(j, i)].to_bits()`).
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidInput`] if `a` is empty, `abs_floor < 0.0`, or `rel_floor < 0.0`,
    /// [`Error::DimensionMismatch`] if `a` is not square, [`Error::NonFiniteInput`] if `a`,
    /// `abs_floor`, or `rel_floor` is non-finite, [`Error::ConvergenceFailure`] if tridiagonal QR
    /// fails to converge, [`Error::AllocationFailed`] on allocation failure, or
    /// [`Error::NumericalInstability`] if $\text{rel\_floor} \cdot \max(\lambda_{\max}, 0)$
    /// overflows `f64::MAX`, underflows to `0.0` when `abs_floor == 0.0` and
    /// `rel_floor * max(lambda_max, 0.0) > 0`, or if spectral reconstruction overflows.
    pub fn nearest_psd_with_rel_floor(
        a: MatRef<'_, f64>,
        abs_floor: f64,
        rel_floor: f64,
    ) -> Result<Mat<f64>> {
        let n = validate_non_empty_square_mat("SymEig::nearest_psd_with_rel_floor", a)?;
        validate_finite_mat_named("a", a)?;
        let abs_floor = validate_nonneg_finite_param(
            "SymEig::nearest_psd_with_rel_floor",
            "abs_floor",
            abs_floor,
        )?;
        let rel_floor = validate_nonneg_finite_param(
            "SymEig::nearest_psd_with_rel_floor",
            "rel_floor",
            rel_floor,
        )?;
        let mut out = Mat::<f64>::try_zeros(n, n)?;
        out.as_mut().copy_from(a)?;
        let mut ws = Workspace::new();
        nearest_psd_core_in_place(
            "SymEig::nearest_psd_with_rel_floor",
            out.as_mut(),
            abs_floor,
            rel_floor,
            &mut ws,
        )?;
        Ok(out)
    }

    /// Project `a_mut` **in place** onto the positive semidefinite cone $\{S \succeq \tau I\}$
    /// with combined absolute and relative spectral floor
    /// $\tau = \max(\text{abs\_floor},\, \text{rel\_floor} \cdot \max(\lambda_{\max}, 0))$ using a
    /// reusable 64-byte aligned [`Workspace`] (`0` heap allocations after warm-up).
    ///
    /// Preserves the $O(n^2)$ Gershgorin and $O(n^3 / 6)$ shifted [`crate::Cholesky`] SPD fast
    /// path when `rel_floor == 0.0`, guarantees exact bitwise symmetry on output, and leaves
    /// `a_mut` completely unmodified if any validation or numerical error occurs.
    ///
    /// # Errors
    ///
    /// Same error conditions as [`Self::nearest_psd_with_rel_floor`]. All errors leave `a_mut`
    /// unmodified.
    pub fn nearest_psd_with_rel_floor_in_place(
        a_mut: MatMut<'_, f64>,
        abs_floor: f64,
        rel_floor: f64,
        ws: &mut Workspace,
    ) -> Result<()> {
        validate_non_empty_square_mat(
            "SymEig::nearest_psd_with_rel_floor_in_place",
            a_mut.as_ref(),
        )?;
        validate_finite_mat_named("a", a_mut.as_ref())?;
        let abs_floor = validate_nonneg_finite_param(
            "SymEig::nearest_psd_with_rel_floor_in_place",
            "abs_floor",
            abs_floor,
        )?;
        let rel_floor = validate_nonneg_finite_param(
            "SymEig::nearest_psd_with_rel_floor_in_place",
            "rel_floor",
            rel_floor,
        )?;
        nearest_psd_core_in_place(
            "SymEig::nearest_psd_with_rel_floor_in_place",
            a_mut,
            abs_floor,
            rel_floor,
            ws,
        )
    }

    /// Symmetric positive-semidefinite matrix square root
    /// $A^{1/2} = Q \operatorname{diag}\!\left(\sqrt{\max(\lambda_i, 0)}\right) Q^\top$.
    ///
    /// Guarantees exact bitwise symmetry (`out[(i, j)].to_bits() == out[(j, i)].to_bits()`).
    ///
    /// # Errors
    ///
    /// Returns [`Error::AllocationFailed`] on allocation failure or
    /// [`Error::NumericalInstability`] on non-finite overflow.
    pub fn sqrt_psd(&self) -> Result<Mat<f64>> {
        let roots: Vec<f64> = self
            .eigenvalues
            .iter()
            .map(|&ev| ev.max(0.0).sqrt())
            .collect();
        self.reconstruct_nonneg_diag(&roots)
    }

    /// Compute $Q_r \operatorname{diag}(f(\lambda)) Q_r^\top$ bitwise-symmetrically from positive
    /// retained factor roots `col_roots` (`W[:, k] = Q[:, k] * col_roots[k]`, each scaled by
    /// `2^{q_shift}`) and unscale by `2^{-2 * q_shift}`.
    fn reconstruct_from_shifted_roots(
        &self,
        col_roots: &[f64],
        unscale_exp: i64,
        op_name: &str,
    ) -> Result<Mat<f64>> {
        let n = self.len();
        let mut wt_buf = vec![0.0_f64; n * n];
        for (k, &rk) in col_roots.iter().enumerate() {
            if rk != 0.0 {
                for i in 0..n {
                    wt_buf[i * n + k] = self.eigenvectors[(i, k)] * rk;
                }
            }
        }

        let mut out = Mat::<f64>::try_zeros(n, n)?;
        let mut any_nonzero = false;
        for j in 0..n {
            let w_row_j = &wt_buf[j * n..(j + 1) * n];
            for i in j..n {
                let w_row_i = &wt_buf[i * n..(i + 1) * n];
                let raw = ordered_dot(w_row_i, w_row_j)?;
                let val = scale_by_pow2_i64(raw, unscale_exp);
                if !val.is_finite() {
                    return Err(Error::NumericalInstability {
                        detail: format!("{op_name} overflowed finite f64 range"),
                    });
                }
                let clean = clean_zero(val);
                if clean != 0.0 {
                    any_nonzero = true;
                }
                out[(i, j)] = clean;
                out[(j, i)] = clean;
            }
        }
        if !any_nonzero {
            return Err(Error::NumericalInstability {
                detail: format!("{op_name} underflowed to zero"),
            });
        }
        Ok(out)
    }

    /// Symmetric generalized inverse square root
    /// $A^{+1/2} = Q \operatorname{diag}(d_0, \dots, d_{n-1}) Q^\top$, where
    /// $d_i = \lambda_i^{-1/2}$ for $\lambda_i > \tau_{\text{rel}} \cdot \max(\lambda_{\max}, 0)$
    /// and $d_i = 0$ otherwise.
    ///
    /// Splits $\lambda_i^{-1/2} = \lambda_i^{-1/4} \cdot \lambda_i^{-1/4}$ so `600`-decade spectra
    /// (`diag(1e300, 1e-300)`) retain full 53-bit precision across every retained mode without
    /// premature subnormal flushing. When `tol` is `None`, defaults to
    /// $\tau_{\text{rel}} = n \cdot \varepsilon_{\text{mach}}$. Guarantees exact bitwise symmetry.
    ///
    /// # Errors
    ///
    /// Returns [`Error::NonFiniteInput`] if `tol` is non-finite, [`Error::InvalidInput`] if
    /// `tol < 0.0`, [`Error::AllocationFailed`] on allocation failure, or
    /// [`Error::NumericalInstability`] if $\lambda_i^{-1/2}$ overflows `f64::MAX`.
    pub fn inv_sqrt_psd(&self, tol: Option<f64>) -> Result<Mat<f64>> {
        let n = self.len();
        let rel = resolve_opt_rel_tol("tol", tol, (n as f64) * f64::EPSILON)?;
        let lam_max = self.eigenvalues.last().copied().unwrap_or(0.0).max(0.0);
        if lam_max == 0.0 {
            return Mat::<f64>::try_zeros(n, n);
        }

        let mut first_retained = None;
        for (idx, &lam) in self.eigenvalues.iter().enumerate() {
            if exceeds_rel_threshold(lam, rel, lam_max) {
                first_retained = Some(idx);
                break;
            }
        }
        let Some(r_start) = first_retained else {
            return Mat::<f64>::try_zeros(n, n);
        };

        let q_max = (-ilog2_floor_pos(self.eigenvalues[r_start])).div_euclid(4);
        let q_min = (-ilog2_floor_pos(self.eigenvalues[n - 1])).div_euclid(4);
        let q_shift = -(q_min + q_max) / 2;

        let mut col_roots = vec![0.0_f64; n];
        for idx in r_start..n {
            let lam = self.eigenvalues[idx];
            if lam > 0.0 {
                let e_k = ilog2_floor_pos(lam);
                let m_k = scale_by_pow2_exp(lam, -e_k);
                let neg_ek = -e_k;
                let q_k = neg_ek.div_euclid(4);
                let rem_k = neg_ek.rem_euclid(4);
                let frac_pow2 = match rem_k {
                    0 => 1.0,
                    1 => core::f64::consts::SQRT_2.sqrt(),
                    2 => core::f64::consts::SQRT_2,
                    _ => core::f64::consts::SQRT_2 * core::f64::consts::SQRT_2.sqrt(),
                };
                let mant_quarter = frac_pow2 / m_k.sqrt().sqrt();
                col_roots[idx] = scale_by_pow2_exp(mant_quarter, q_k + q_shift);
            }
        }

        self.reconstruct_from_shifted_roots(
            &col_roots,
            -2 * i64::from(q_shift),
            "SymEig::inv_sqrt_psd",
        )
    }

    /// Compute the symmetric positive-semidefinite pseudoinverse and retained numerical rank
    /// `(A^+, rank)` where $A^+ = \sum_{\lambda_i > \tau} \lambda_i^{-1} q_i q_i^\top$ and
    /// $\tau = \tau_{\text{rel}} \cdot \max(\lambda_{\max}, 0)$.
    ///
    /// Splits $\lambda_i^{-1} = \lambda_i^{-1/2} \cdot \lambda_i^{-1/2}$ across $W W^\top$ so
    /// `600`-decade spectra (`diag(1e300, 1e-300)`) retain full 53-bit precision across every mode.
    /// When `tol` is `None`, defaults to $\tau_{\text{rel}} = n \cdot \varepsilon_{\text{mach}}$.
    /// Guarantees exact bitwise symmetry (`pinv[(i, j)].to_bits() == pinv[(j, i)].to_bits()`).
    ///
    /// # Errors
    ///
    /// Returns [`Error::NonFiniteInput`] if `tol` is non-finite, [`Error::InvalidInput`] if
    /// `tol < 0.0`, [`Error::AllocationFailed`] on allocation failure, or
    /// [`Error::NumericalInstability`] if $A^+$ overflows `f64::MAX` or underflows to zero when
    /// `rank > 0`.
    pub fn psd_pinv_with_rank(&self, tol: Option<f64>) -> Result<(Mat<f64>, usize)> {
        let n = self.len();
        let rel = resolve_opt_rel_tol("tol", tol, (n as f64) * f64::EPSILON)?;
        let lam_max = self.eigenvalues.last().copied().unwrap_or(0.0).max(0.0);
        if lam_max == 0.0 {
            return Ok((Mat::<f64>::try_zeros(n, n)?, 0));
        }

        let mut first_retained = None;
        for (idx, &lam) in self.eigenvalues.iter().enumerate() {
            if exceeds_rel_threshold(lam, rel, lam_max) {
                first_retained = Some(idx);
                break;
            }
        }
        let Some(r_start) = first_retained else {
            return Ok((Mat::<f64>::try_zeros(n, n)?, 0));
        };

        let rank = n - r_start;
        let q_max = (-ilog2_floor_pos(self.eigenvalues[r_start])).div_euclid(2);
        let q_min = (-ilog2_floor_pos(self.eigenvalues[n - 1])).div_euclid(2);
        let ideal_shift = -(q_min + q_max) / 2;
        let hi_cap = 490 - q_max;
        let lo_cap = -505 - q_min;
        let q_shift = if lo_cap <= hi_cap {
            ideal_shift.clamp(lo_cap, hi_cap)
        } else {
            hi_cap
        };

        let mut col_roots = vec![0.0_f64; n];
        for idx in r_start..n {
            let lam = self.eigenvalues[idx];
            if lam > 0.0 {
                let e_k = ilog2_floor_pos(lam);
                let m_k = scale_by_pow2_exp(lam, -e_k);
                let neg_ek = -e_k;
                let q_k = neg_ek.div_euclid(2);
                let odd_factor = if neg_ek.rem_euclid(2) == 1 {
                    core::f64::consts::SQRT_2
                } else {
                    1.0
                };
                let mant_half = odd_factor / m_k.sqrt();
                col_roots[idx] = scale_by_pow2_exp(mant_half, q_k + q_shift);
            }
        }

        let out = self.reconstruct_from_shifted_roots(
            &col_roots,
            -2 * i64::from(q_shift),
            "SymEig::psd_pinv_with_rank",
        )?;
        Ok((out, rank))
    }
}

#[cfg(test)]
mod tests {
    use linearspan_blas::gemm;
    use linearspan_core::{Error, Mat, MatRef, Par, Workspace};

    use super::{SymEig, nearest_psd_workspace_bytes};

    fn assert_bitwise_symmetric(m: MatRef<'_, f64>) {
        assert_eq!(m.nrows(), m.ncols());
        for j in 0..m.ncols() {
            if m[(j, j)] == 0.0 {
                assert_eq!(m[(j, j)].to_bits(), 0.0_f64.to_bits());
            }
            for i in (j + 1)..m.nrows() {
                assert_eq!(
                    m[(i, j)].to_bits(),
                    m[(j, i)].to_bits(),
                    "asymmetry at ({i}, {j})"
                );
            }
        }
    }

    fn assert_mat_bits_eq(a: MatRef<'_, f64>, b: MatRef<'_, f64>) {
        assert_eq!(a.shape(), b.shape());
        for j in 0..a.ncols() {
            for i in 0..a.nrows() {
                assert_eq!(
                    a[(i, j)].to_bits(),
                    b[(i, j)].to_bits(),
                    "mismatch at ({i}, {j})"
                );
            }
        }
    }

    fn dense_from_spectrum(spectrum: &[f64]) -> Mat<f64> {
        let n = spectrum.len();
        let u: Vec<f64> = (0..n)
            .map(|i| ((i + 1) as f64 * 0.71 + 0.15).sin())
            .collect();
        let un2: f64 = u.iter().map(|x| x * x).sum();
        let q = Mat::from_fn(n, n, |i, j| f64::from(i == j) - 2.0 * u[i] * u[j] / un2);
        let q_lam = Mat::from_fn(n, n, |i, j| q[(i, j)] * spectrum[j]);
        gemm(q_lam.as_ref(), q.as_ref().transpose(), Par::Seq).unwrap()
    }

    #[test]
    fn nearest_psd_with_rel_floor_zero_matches_nearest_psd_bitwise_including_cholesky_fast_path() {
        let mut ws1 = Workspace::new();
        let mut ws2 = Workspace::new();

        // 1. 24x24 asymmetric correlated SPD matrix (exercises Cholesky SPD fast path).
        let spd_asym = Mat::from_fn(24, 24, |i, j| {
            if i == j {
                1.0
            } else if i < j {
                0.35
            } else {
                0.45
            }
        });
        // 2. Indefinite dense matrix (exercises EVD clipping path).
        let indef = dense_from_spectrum(&[-2.5, -0.1, 0.0, 1.5, 8.0]);
        // 3. 1x1 negative & positive matrices.
        let m1_neg = Mat::from_row_major_slice(&[-3.0], 1, 1).unwrap();
        let m1_pos = Mat::from_row_major_slice(&[5.0], 1, 1).unwrap();

        for a in [&spd_asym, &indef, &m1_neg, &m1_pos] {
            for abs_floor in [0.0, 1e-6, 0.5] {
                let expected = SymEig::nearest_psd(a.as_ref(), abs_floor).unwrap();
                let got_pos0 =
                    SymEig::nearest_psd_with_rel_floor(a.as_ref(), abs_floor, 0.0).unwrap();
                let got_neg0 =
                    SymEig::nearest_psd_with_rel_floor(a.as_ref(), abs_floor, -0.0).unwrap();
                assert_bitwise_symmetric(got_pos0.as_ref());
                assert_mat_bits_eq(got_pos0.as_ref(), expected.as_ref());
                assert_mat_bits_eq(got_neg0.as_ref(), expected.as_ref());

                let mut in1 = a.clone();
                let mut in2 = a.clone();
                SymEig::nearest_psd_in_place(in1.as_mut(), abs_floor, &mut ws1).unwrap();
                SymEig::nearest_psd_with_rel_floor_in_place(in2.as_mut(), abs_floor, 0.0, &mut ws2)
                    .unwrap();
                assert_mat_bits_eq(in1.as_ref(), in2.as_ref());
            }
        }
    }

    #[test]
    fn nearest_psd_with_rel_floor_lifts_negative_and_small_positive_modes_to_tau() {
        // Dense 5x5 matrix with both negative AND small positive eigenvalues:
        // spectrum = [-3.0, 0.0, 1e-4, 2.0, 100.0], lambda_max = 100.0.
        let spectrum = [-3.0_f64, 0.0, 1e-4, 2.0, 100.0];
        let mut a = dense_from_spectrum(&spectrum);
        // Perturb strict upper/lower asymmetrically with zero net average so symmetrization is also tested.
        a[(0, 1)] += 0.125;
        a[(1, 0)] -= 0.125;

        // Case A: rel_floor dominates (`abs_floor = 1e-3`, `rel_floor = 1e-2` -> `tau = max(1e-3, 1.0) = 1.0`).
        // Lifts -3.0, 0.0, and positive 1e-4 up to 1.0 while keeping 2.0 and 100.0!
        let cap = nearest_psd_workspace_bytes(5).unwrap();
        let mut ws = Workspace::with_capacity_bytes(cap).unwrap();
        let mut a_in_place = a.clone();
        SymEig::nearest_psd_with_rel_floor_in_place(a_in_place.as_mut(), 1e-3, 1e-2, &mut ws)
            .unwrap();
        assert_eq!(ws.capacity_bytes(), cap);
        assert_bitwise_symmetric(a_in_place.as_ref());

        let alloc = SymEig::nearest_psd_with_rel_floor(a.as_ref(), 1e-3, 1e-2).unwrap();
        assert_mat_bits_eq(a_in_place.as_ref(), alloc.as_ref());

        let eig_a = SymEig::factor(a_in_place.as_ref()).unwrap();
        let expected_a = [1.0_f64, 1.0, 1.0, 2.0, 100.0];
        for (&got, &exp) in eig_a.eigenvalues().iter().zip(&expected_a) {
            assert!((got - exp).abs() <= 1e-12, "got {got}, expected {exp}");
        }
        assert!((eig_a.condition_number() - 100.0).abs() <= 1e-10);

        // Case B: abs_floor dominates (`abs_floor = 5.0`, `rel_floor = 1e-2` -> `tau = max(5.0, 1.0) = 5.0`).
        let proj_b = SymEig::nearest_psd_with_rel_floor(a.as_ref(), 5.0, 1e-2).unwrap();
        assert_bitwise_symmetric(proj_b.as_ref());
        let eig_b = SymEig::factor(proj_b.as_ref()).unwrap();
        for (&got, &exp) in eig_b.eigenvalues().iter().zip(&[5.0, 5.0, 5.0, 5.0, 100.0]) {
            assert!((got - exp).abs() <= 1e-12, "got {got}, expected {exp}");
        }

        // Case C: strictly SPD matrix that ALREADY satisfies `lambda_min >= tau` preserves exact
        // symmetrized entries without eigenvector reconstruction roundoff!
        let spd_hi = dense_from_spectrum(&[4.0, 7.0, 10.0]);
        let mut spd_asym = spd_hi.clone();
        spd_asym[(0, 2)] += 0.25;
        spd_asym[(2, 0)] -= 0.25;
        let spd_proj = SymEig::nearest_psd_with_rel_floor(spd_asym.as_ref(), 1.0, 0.25).unwrap();
        assert_bitwise_symmetric(spd_proj.as_ref());
        for j in 0..3 {
            for i in 0..3 {
                let sym_ij = 0.5 * (spd_asym[(i, j)] + spd_asym[(j, i)]);
                assert_eq!(spd_proj[(i, j)].to_bits(), sym_ij.to_bits());
            }
        }

        // Case D: `rel_floor >= 1.0` (`rel_floor = 1.5`, `tau = 150.0`) projects onto `150.0 * I`.
        let proj_d = SymEig::nearest_psd_with_rel_floor(a.as_ref(), 0.0, 1.5).unwrap();
        assert_bitwise_symmetric(proj_d.as_ref());
        for j in 0..5 {
            for i in 0..5 {
                let want = if i == j { 150.0 } else { 0.0 };
                assert!((proj_d[(i, j)] - want).abs() <= 1e-11);
            }
        }
    }

    #[test]
    fn nearest_psd_with_rel_floor_all_nonpositive_and_extreme_scales() {
        // 1. All-nonpositive spectra (`max(lambda_max, 0.0) == 0.0` -> `tau == abs_floor`, even for huge rel_floor).
        let neg_def = dense_from_spectrum(&[-12.0, -5.0, -1.0]);
        for (mat, abs_floor) in [
            (&neg_def, 0.0_f64),
            (&neg_def, 0.75),
            (&Mat::<f64>::zeros(4, 4), 0.0),
            (&Mat::<f64>::zeros(4, 4), 2.5),
            (&Mat::from_row_major_slice(&[-4.0], 1, 1).unwrap(), 1.25),
        ] {
            let got = SymEig::nearest_psd_with_rel_floor(mat.as_ref(), abs_floor, 1.0e250).unwrap();
            assert_bitwise_symmetric(got.as_ref());
            for j in 0..mat.ncols() {
                for i in 0..mat.nrows() {
                    let want = if i == j { abs_floor } else { 0.0 };
                    assert!((got[(i, j)] - want).abs() <= 1e-13);
                }
            }
        }

        // 2. Extreme normal scales (`1e-200`, `1e200`, and `2^-980`).
        for &scale in &[1.0e-200_f64, 1.0e200, crate::pow2_f64(-980)] {
            let base = dense_from_spectrum(&[-2.0, 1.0e-4, 8.0]);
            let scaled = Mat::from_fn(3, 3, |i, j| base[(i, j)] * scale);
            let out = SymEig::nearest_psd_with_rel_floor(scaled.as_ref(), 0.0, 0.125).unwrap();
            assert_bitwise_symmetric(out.as_ref());
            let eig = SymEig::factor(out.as_ref()).unwrap();
            // tau = 0.125 * (8.0 * scale) = 1.0 * scale -> spectrum becomes [scale, scale, 8 * scale].
            assert!(((eig.eigenvalues()[0] - scale) / scale).abs() <= 1e-12);
            assert!(((eig.eigenvalues()[1] - scale) / scale).abs() <= 1e-12);
            assert!(((eig.eigenvalues()[2] - 8.0 * scale) / (8.0 * scale)).abs() <= 1e-12);
            assert!((eig.condition_number() - 8.0).abs() <= 1e-11);
        }

        // Deep subnormal `3x3` exact dyadic diagonal `diag(-2 * 2^-1050, 2^-1050, 8 * 2^-1050)`
        // with `rel_floor = 0.25` -> `tau = 2 * 2^-1050`, lifting both `-2 * 2^-1050` and
        // positive `2^-1050` up to `2 * 2^-1050`.
        let s_sub = f64::from_bits(1_u64 << 24);
        let sub_3x3 = Mat::from_row_major_slice(
            &[
                -2.0 * s_sub,
                0.0,
                0.0,
                0.0,
                s_sub,
                0.0,
                0.0,
                0.0,
                8.0 * s_sub,
            ],
            3,
            3,
        )
        .unwrap();
        let sub_3x3_out = SymEig::nearest_psd_with_rel_floor(sub_3x3.as_ref(), 0.0, 0.25).unwrap();
        assert_bitwise_symmetric(sub_3x3_out.as_ref());
        assert_eq!(sub_3x3_out[(0, 0)].to_bits(), (2.0 * s_sub).to_bits());
        assert_eq!(sub_3x3_out[(1, 1)].to_bits(), (2.0 * s_sub).to_bits());
        assert_eq!(sub_3x3_out[(2, 2)].to_bits(), (8.0 * s_sub).to_bits());

        // Subnormal pair `diag(-16 * 2^-1074, 16 * 2^-1074)` with `rel_floor = 0.25` -> `diag(4 * 2^-1074, 16 * 2^-1074)`.
        let u = f64::from_bits(1);
        let sub_mat = Mat::from_row_major_slice(&[-16.0 * u, 0.0, 0.0, 16.0 * u], 2, 2).unwrap();
        let sub_out = SymEig::nearest_psd_with_rel_floor(sub_mat.as_ref(), 0.0, 0.25).unwrap();
        assert_bitwise_symmetric(sub_out.as_ref());
        assert_eq!(sub_out[(0, 0)].to_bits(), (4.0 * u).to_bits());
        assert_eq!(sub_out[(1, 1)].to_bits(), (16.0 * u).to_bits());
    }

    #[test]
    fn nearest_psd_with_rel_floor_fails_closed_preserving_asymmetric_input_buffer() {
        let mut ws = Workspace::new();

        // Asymmetric input buffer so even premature in-place symmetrization on error would be caught!
        let asym_huge =
            Mat::from_row_major_slice(&[1.0e200, 3.0e199, -1.0e199, 2.0e200], 2, 2).unwrap();

        // 1. `rel_floor * lambda_max` overflow (`1e200 * ~2e200 > f64::MAX`) -> NumericalInstability, `buf` untouched!
        let mut buf = asym_huge.clone();
        assert!(matches!(
            SymEig::nearest_psd_with_rel_floor_in_place(buf.as_mut(), 0.0, 1.0e200, &mut ws),
            Err(Error::NumericalInstability { .. })
        ));
        assert_mat_bits_eq(buf.as_ref(), asym_huge.as_ref());
        assert!(matches!(
            SymEig::nearest_psd_with_rel_floor(asym_huge.as_ref(), 0.0, 1.0e200),
            Err(Error::NumericalInstability { .. })
        ));

        // 1x1 `rel_floor * lambda_max` overflow also preserves `buf` untouched.
        let one_huge = Mat::from_row_major_slice(&[1.0e200], 1, 1).unwrap();
        let mut buf1 = one_huge.clone();
        assert!(matches!(
            SymEig::nearest_psd_with_rel_floor_in_place(buf1.as_mut(), 0.0, 1.0e200, &mut ws),
            Err(Error::NumericalInstability { .. })
        ));
        assert_mat_bits_eq(buf1.as_ref(), one_huge.as_ref());

        // 2. Unrepresentable positive relative floor underflow (`1e-300 * 1e-50 -> 0.0` with `abs_floor == 0.0`)
        //    fails closed preserving `buf`, while `abs_floor = 1e-305 > 0` dominates cleanly!
        let asym_tiny =
            Mat::from_row_major_slice(&[-1.0e-300, 2.0e-301, 0.0, 1.0e-300], 2, 2).unwrap();
        let mut buf_tiny = asym_tiny.clone();
        assert!(matches!(
            SymEig::nearest_psd_with_rel_floor_in_place(buf_tiny.as_mut(), 0.0, 1.0e-50, &mut ws),
            Err(Error::NumericalInstability { .. })
        ));
        assert_mat_bits_eq(buf_tiny.as_ref(), asym_tiny.as_ref());

        let dominated =
            SymEig::nearest_psd_with_rel_floor(asym_tiny.as_ref(), 1.0e-305, 1.0e-50).unwrap();
        assert_bitwise_symmetric(dominated.as_ref());

        // 3. Negative / non-finite floors, non-square, empty, and non-finite matrix entries fail closed preserving `buf`.
        let asym_ord = Mat::from_row_major_slice(&[2.0, 3.0, 1.0, 4.0], 2, 2).unwrap();
        for (abs_f, rel_f, is_nonfinite, bad_name) in [
            (f64::NAN, 0.0, true, "abs_floor"),
            (f64::INFINITY, 0.0, true, "abs_floor"),
            (f64::NEG_INFINITY, 0.0, true, "abs_floor"),
            (0.0, f64::NAN, true, "rel_floor"),
            (0.0, f64::INFINITY, true, "rel_floor"),
            (0.0, f64::NEG_INFINITY, true, "rel_floor"),
            (-1.0e-9, 0.0, false, ""),
            (0.0, -1.0e-9, false, ""),
        ] {
            let mut b = asym_ord.clone();
            let res =
                SymEig::nearest_psd_with_rel_floor_in_place(b.as_mut(), abs_f, rel_f, &mut ws);
            assert_mat_bits_eq(b.as_ref(), asym_ord.as_ref());
            if is_nonfinite {
                assert!(matches!(
                    res,
                    Err(Error::NonFiniteInput { name, index: 0 }) if name == bad_name
                ));
            } else {
                assert!(matches!(res, Err(Error::InvalidInput { .. })));
            }
        }

        let empty = Mat::<f64>::zeros(0, 0);
        assert!(matches!(
            SymEig::nearest_psd_with_rel_floor(empty.as_ref(), 0.0, 0.0),
            Err(Error::InvalidInput { .. })
        ));
        let rect = Mat::<f64>::zeros(2, 3);
        assert!(matches!(
            SymEig::nearest_psd_with_rel_floor(rect.as_ref(), 0.0, 0.0),
            Err(Error::DimensionMismatch { .. })
        ));
        let mut with_nan = asym_ord.clone();
        with_nan[(1, 0)] = f64::NAN;
        let snap_nan = with_nan.clone();
        assert!(matches!(
            SymEig::nearest_psd_with_rel_floor_in_place(with_nan.as_mut(), 0.0, 0.1, &mut ws),
            Err(Error::NonFiniteInput { name, index: 1 }) if name == "a"
        ));
        assert_mat_bits_eq(with_nan.as_ref(), snap_nan.as_ref());
    }
}
