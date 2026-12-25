//! Precomputation (`WeightedOrthogonalProjector::build`): single-pass weight centering, 4-column
//! `[f64; 4]` SIMD `two_sum` Step-A block projection, two-pass weighted MGS via `gemv_panel_into`,
//! fused `(Q, Q_W)` normalization, and extreme-scale `1e-308..1e308` fallback.

#![forbid(unsafe_code)]

use linearspan_blas::{blas1::with_fma, blas2::gemv_panel_into, hadamard_mul_into};
use linearspan_core::{
    Error, Mat, MatRef, Result, Workspace, exact::scaled_triple_sum, validate_finite_mat_named,
    validate_finite_slice_named,
};

use crate::qr_small::validate_tolerance;
use crate::{centered_spectrum_shift, ilog2_floor_pos, scale_by_pow2_exp};

use super::{
    DEFAULT_REL_SQ_TOL, IndicatorBackend, IndicatorSubspace, NOISE_SQ_FLOOR, ScaledSq,
    WeightedOrthogonalProjector, all_in_safe_range_mat, all_in_safe_range_slice, check_mat_bytes,
    dim_mismatch, in_safe_range, in_safe_weight_range, scaled_sq_from_hint_or_exact,
    sub_scaled_prod, weighted_norm_sq,
};

impl WeightedOrthogonalProjector {
    /// Build a reusable weighted orthogonal complement projector for ambient dimension `dim` ($m$),
    /// optional indicator subspace `indicator`, optional strictly positive weights `weights`
    /// ($w_i > 0$), dense basis columns `basis_cols` ($m \times k$), and optional relative
    /// squared-norm collinearity drop threshold `tol` ($\tau \ge 0$, defaulting to $10^{-18}$).
    ///
    /// Columns whose post-orthogonalization squared weighted norm satisfies
    /// $\|q_j\|_W^2 \le \tau \|\tilde{x}_j\|_W^2$ (or $\|\tilde{x}_j\|_W^2 == 0$) are dropped.
    ///
    /// # Errors
    ///
    /// Returns:
    /// - [`Error::DimensionMismatch`] if `basis_cols.nrows() != dim`, `weights` has length
    ///   `!= dim`, or `IndicatorSubspace::Partition` has `block_ids.len() != dim`,
    /// - [`Error::NonFiniteInput`] if `weights`, `basis_cols`, or `tol` contains `NaN` or infinite
    ///   values,
    /// - [`Error::InvalidInput`] if any `weights[i] <= 0.0`, `tol < 0.0`, any
    ///   `block_ids[i] >= num_blocks`, or `basis_cols` byte size overflows `usize`,
    /// - [`Error::AllocationFailed`] or [`Error::NumericalInstability`] on allocation or extreme
    ///   numerical range failure.
    pub fn build(
        dim: usize,
        indicator: IndicatorSubspace<'_>,
        weights: Option<&[f64]>,
        basis_cols: MatRef<'_, f64>,
        tol: Option<f64>,
    ) -> Result<Self> {
        check_mat_bytes("WeightedOrthogonalProjector::build basis_cols", basis_cols)?;
        if basis_cols.nrows() != dim {
            return Err(dim_mismatch(
                "WeightedOrthogonalProjector::build basis_cols.nrows",
                dim,
                basis_cols.nrows(),
            ));
        }
        if let IndicatorSubspace::Partition {
            block_ids,
            num_blocks,
        } = indicator
        {
            if block_ids.len() != dim {
                return Err(dim_mismatch(
                    "WeightedOrthogonalProjector::build block_ids length",
                    dim,
                    block_ids.len(),
                ));
            }
            for (i, &bid) in block_ids.iter().enumerate() {
                if bid >= num_blocks {
                    return Err(Error::InvalidInput {
                        detail: format!(
                            "WeightedOrthogonalProjector::build block_ids[{i}] = {bid} out of range for num_blocks = {num_blocks}"
                        ),
                    });
                }
            }
        }

        let (w_hat, ordinary_weights) = Self::prepare_weights(dim, weights)?;

        // Fused range + finiteness scan: every entry inside `in_safe_range` is finite and lies in
        // `[2^-150, 2^150) U {0}`; only out-of-window matrices need `validate_finite_mat_named`.
        let basis_safe = all_in_safe_range_mat(basis_cols);
        if !basis_safe {
            validate_finite_mat_named("basis_cols", basis_cols)?;
        }

        let tau = match tol {
            Some(t) => {
                validate_tolerance("tol", t)?;
                t
            }
            None => DEFAULT_REL_SQ_TOL,
        };

        if dim == 0 {
            return Self::empty_basis(0, 0, IndicatorBackend::Empty, None, true);
        }

        let (ind_backend, indicator_rank) =
            IndicatorBackend::build(dim, indicator, w_hat.as_deref(), ordinary_weights)?;

        let k = basis_cols.ncols();
        let max_basis_rank = (dim - indicator_rank).min(k);
        if max_basis_rank == 0 || tau >= 1.0 {
            return Self::empty_basis(dim, indicator_rank, ind_backend, w_hat, ordinary_weights);
        }

        if ordinary_weights && basis_safe {
            return Self::build_ordinary_fast(
                dim,
                indicator_rank,
                max_basis_rank,
                ind_backend,
                w_hat,
                basis_cols,
                tau,
            );
        }

        Self::build_general(
            dim,
            indicator_rank,
            max_basis_rank,
            ind_backend,
            w_hat,
            ordinary_weights,
            basis_cols,
            tau,
        )
    }

    /// Validate `weights` (preserving `NonFiniteInput` precedence ahead of `InvalidInput` on
    /// `<= 0.0`) and losslessly center binary exponents by a global power of two.
    fn prepare_weights(dim: usize, weights: Option<&[f64]>) -> Result<(Option<Vec<f64>>, bool)> {
        let Some(w) = weights else {
            return Ok((None, true));
        };
        if w.len() != dim {
            return Err(dim_mismatch(
                "WeightedOrthogonalProjector::build weights length",
                dim,
                w.len(),
            ));
        }
        if dim == 0 {
            return Ok((None, true));
        }

        // Single-pass scan for finite strictly positive normal weights (`0.0 < wi < +inf` and
        // normal exponent `1..=2046`). Any failure falls back to exact ordered error reporting.
        let (all_pos_normal, min_exp_bits, max_exp_bits) = with_fma(
            #[inline(always)]
            || {
                let mut ok = true;
                let mut min_eb = u32::MAX;
                let mut max_eb = 0_u32;
                for &wi in w {
                    let bits = wi.to_bits();
                    let sign = bits >> 63;
                    let eb = ((bits >> 52) & 0x7ff) as u32;
                    let normal_pos = (sign == 0) & (1..0x7ff).contains(&eb);
                    ok &= normal_pos;
                    min_eb = min_eb.min(eb);
                    max_eb = max_eb.max(eb);
                }
                (ok, min_eb, max_eb)
            },
        );

        if all_pos_normal {
            let min_e = (min_exp_bits as i32) - 1023;
            let max_e = (max_exp_bits as i32) - 1023;
            let w_shift = centered_spectrum_shift(min_e, max_e);
            if w_shift == 0 {
                let ord = min_e >= -120 && max_e < 120;
                return Ok((Some(w.to_vec()), ord));
            }
            let mut scaled_w = Vec::with_capacity(dim);
            let mut ord = true;
            for &wi in w {
                let sw = scale_by_pow2_exp(wi, w_shift);
                ord &= in_safe_weight_range(sw);
                scaled_w.push(sw);
            }
            return Ok((Some(scaled_w), ord));
        }

        validate_finite_slice_named("weights", w)?;
        let (mut min_e, mut max_e) = (i32::MAX, i32::MIN);
        for (i, &wi) in w.iter().enumerate() {
            if wi <= 0.0 {
                return Err(Error::InvalidInput {
                    detail: format!(
                        "WeightedOrthogonalProjector::build requires strictly positive weights, got {wi} at index {i}"
                    ),
                });
            }
            let e = ilog2_floor_pos(wi);
            (min_e, max_e) = (min_e.min(e), max_e.max(e));
        }
        let w_shift = centered_spectrum_shift(min_e, max_e);
        let mut scaled_w = Vec::with_capacity(dim);
        let mut ord = true;
        for &wi in w {
            let sw = scale_by_pow2_exp(wi, w_shift);
            ord &= in_safe_weight_range(sw);
            scaled_w.push(sw);
        }
        Ok((Some(scaled_w), ord))
    }

    /// Fast ordinary builder (`ordinary_weights && all_in_safe_range_mat(basis_cols)`):
    /// processes Step-A block-indicator projection 4 basis columns at a time (sharing `w_hat` and
    /// `compact_id` loads once per 4 columns and computing `orig_sq` + `tilde_sq` in registers),
    /// then runs two-pass MGS + block polish + single-pass fused `(Q, Q_W)` normalization.
    fn build_ordinary_fast(
        dim: usize,
        indicator_rank: usize,
        max_basis_rank: usize,
        ind_backend: IndicatorBackend,
        w_hat: Option<Vec<f64>>,
        basis_cols: MatRef<'_, f64>,
        tau: f64,
    ) -> Result<Self> {
        let k = basis_cols.ncols();
        let noise_tol = tau.min(NOISE_SQ_FLOOR);
        let init_cap_cols = max_basis_rank.min(32);

        let mut cols_q: Vec<f64> = Vec::new();
        Self::reserve_col(&mut cols_q, dim * init_cap_cols)?;
        let mut cols_qw: Vec<f64> = Vec::new();
        if w_hat.is_some() {
            Self::reserve_col(&mut cols_qw, dim * init_cap_cols)?;
        }

        let slab_cap = k.min(4);
        let mut slab_buf = vec![0.0_f64; dim * slab_cap];
        let mut raw_slab = if basis_cols.try_strided_col_major().is_none() {
            vec![0.0_f64; dim * slab_cap]
        } else {
            Vec::new()
        };
        let mut coeff = vec![0.0_f64; max_basis_rank];
        let mut cols_safe = true;
        let mut kept_rank = 0_usize;

        let mut j0 = 0_usize;
        while j0 < k && kept_rank < max_basis_rank {
            let kb = (k - j0).min(4);
            let mut orig_hints = [0.0_f64; 4];
            let mut tilde_hints = [0.0_f64; 4];

            if kb == 4 {
                let (s0, s1, s2, s3) =
                    if let Some((b_data, b_cs)) = basis_cols.try_strided_col_major() {
                        (
                            &b_data[j0 * b_cs..j0 * b_cs + dim],
                            &b_data[(j0 + 1) * b_cs..(j0 + 1) * b_cs + dim],
                            &b_data[(j0 + 2) * b_cs..(j0 + 2) * b_cs + dim],
                            &b_data[(j0 + 3) * b_cs..(j0 + 3) * b_cs + dim],
                        )
                    } else {
                        for c in 0..4 {
                            let dst = &mut raw_slab[c * dim..(c + 1) * dim];
                            for (i, slot) in dst.iter_mut().enumerate() {
                                *slot = basis_cols[(i, j0 + c)];
                            }
                        }
                        let (r0, rest) = raw_slab.split_at(dim);
                        let (r1, rest) = rest.split_at(dim);
                        let (r2, r3) = rest.split_at(dim);
                        (r0, r1, r2, r3)
                    };
                let (d0, rest) = slab_buf.split_at_mut(dim);
                let (d1, rest) = rest.split_at_mut(dim);
                let (d2, d3) = rest.split_at_mut(dim);
                (orig_hints, tilde_hints) = ind_backend.project_4cols_from_to(
                    w_hat.as_deref(),
                    [s0, s1, s2, s3],
                    [d0, d1, d2, d3],
                    true,
                );
            } else {
                for c in 0..kb {
                    let v_col = &mut slab_buf[c * dim..(c + 1) * dim];
                    if let Some((b_data, b_cs)) = basis_cols.try_strided_col_major() {
                        v_col.copy_from_slice(&b_data[(j0 + c) * b_cs..(j0 + c) * b_cs + dim]);
                    } else {
                        for (i, slot) in v_col.iter_mut().enumerate() {
                            *slot = basis_cols[(i, j0 + c)];
                        }
                    }
                    orig_hints[c] = super::weighted_sq_fast(w_hat.as_deref(), v_col);
                    tilde_hints[c] =
                        ind_backend.apply_slice_fast_with_norm(w_hat.as_deref(), v_col);
                }
            }

            for c in 0..kb {
                if kept_rank == max_basis_rank {
                    break;
                }
                let j = j0 + c;
                let v = &mut slab_buf[c * dim..(c + 1) * dim];
                // Because `basis_cols` is in `[2^-150, 2^150) U {0}` and `w_hat` is in
                // `[2^-120, 2^120)`, any nonzero input column has `orig_hints[c] >= 2^-420`.
                if orig_hints[c] == 0.0 {
                    continue;
                }
                let orig_sq = ScaledSq::from_mant_exp(orig_hints[c], 0);
                let tilde_sq =
                    scaled_sq_from_hint_or_exact(tilde_hints[c], w_hat.as_deref(), true, v)?;
                if tilde_sq.mant == 0.0 || (tau > 0.0 && tilde_sq.le_scaled(noise_tol, orig_sq)) {
                    continue;
                }

                let q_sq = if kept_rank > 0 {
                    for _pass in 0..2 {
                        if cols_safe && all_in_safe_range_slice(v) {
                            let q_p = MatRef::from_col_major_slice(&cols_q, dim, kept_rank)?;
                            let qw_p = if w_hat.is_some() {
                                MatRef::from_col_major_slice(&cols_qw, dim, kept_rank)?
                            } else {
                                q_p
                            };
                            let c_slice = &mut coeff[..kept_rank];
                            gemv_panel_into(0.0, c_slice, 1.0, qw_p.transpose(), v)?;
                            gemv_panel_into(1.0, v, -1.0, q_p, c_slice)?;
                        } else {
                            Self::orthogonalize_col_exact(
                                &cols_q,
                                dim,
                                kept_rank,
                                w_hat.as_deref(),
                                v,
                            )?;
                        }
                    }
                    if all_in_safe_range_slice(v) {
                        let q_hint = ind_backend.apply_slice_fast_with_norm(w_hat.as_deref(), v);
                        scaled_sq_from_hint_or_exact(q_hint, w_hat.as_deref(), true, v)?
                    } else {
                        ind_backend.apply_slice(w_hat.as_deref(), true, v)?;
                        weighted_norm_sq(w_hat.as_deref(), true, v)?
                    }
                } else {
                    tilde_sq
                };

                if q_sq.mant == 0.0
                    || q_sq.le_scaled(tau, tilde_sq)
                    || (tau > 0.0 && q_sq.le_scaled(noise_tol, orig_sq))
                {
                    continue;
                }

                cols_safe = Self::append_normalized_col(
                    j,
                    dim,
                    v,
                    q_sq,
                    w_hat.as_deref(),
                    cols_safe,
                    &mut cols_q,
                    &mut cols_qw,
                )?;
                kept_rank += 1;
            }
            j0 += kb;
        }

        Self::finish_projector(
            dim,
            indicator_rank,
            kept_rank,
            ind_backend,
            w_hat,
            true,
            cols_safe,
            cols_q,
            cols_qw,
        )
    }

    /// General extreme-scale builder handling arbitrary `1e-308..1e308` weights and basis columns
    /// via per-column lossless power-of-two exponent centering and `scaled_triple_sum`.
    #[allow(
        clippy::too_many_arguments,
        reason = "Internal extreme-scale builder shares pre-validated subspace parameters with build()."
    )]
    fn build_general(
        dim: usize,
        indicator_rank: usize,
        max_basis_rank: usize,
        ind_backend: IndicatorBackend,
        w_hat: Option<Vec<f64>>,
        ordinary_weights: bool,
        basis_cols: MatRef<'_, f64>,
        tau: f64,
    ) -> Result<Self> {
        let k = basis_cols.ncols();
        let noise_tol = tau.min(NOISE_SQ_FLOOR);
        let init_cap_cols = max_basis_rank.min(32);
        let mut cols_q: Vec<f64> = Vec::new();
        Self::reserve_col(&mut cols_q, dim * init_cap_cols)?;
        let mut cols_qw: Vec<f64> = Vec::new();
        if w_hat.is_some() && ordinary_weights {
            Self::reserve_col(&mut cols_qw, dim * init_cap_cols)?;
        }

        let mut cols_safe = ordinary_weights;
        let mut v = vec![0.0_f64; dim];
        let mut coeff = vec![0.0_f64; max_basis_rank];
        let mut kept_rank = 0_usize;

        for j in 0..k {
            if kept_rank == max_basis_rank {
                break;
            }
            let mut min_e = i32::MAX;
            let mut max_e = i32::MIN;
            for (i, slot) in v.iter_mut().enumerate() {
                let xij = basis_cols[(i, j)];
                *slot = xij;
                if xij != 0.0 {
                    let e = ilog2_floor_pos(xij);
                    min_e = min_e.min(e);
                    max_e = max_e.max(e);
                }
            }
            if min_e > max_e {
                continue;
            }
            let col_shift = centered_spectrum_shift(min_e, max_e);
            if col_shift != 0 {
                for slot in &mut v {
                    *slot = scale_by_pow2_exp(*slot, col_shift);
                }
            }

            let orig_sq = weighted_norm_sq(w_hat.as_deref(), ordinary_weights, &v)?;
            if orig_sq.mant == 0.0 {
                continue;
            }

            ind_backend.apply_slice(w_hat.as_deref(), ordinary_weights, &mut v)?;

            let tilde_sq = weighted_norm_sq(w_hat.as_deref(), ordinary_weights, &v)?;
            if tilde_sq.mant == 0.0 || (tau > 0.0 && tilde_sq.le_scaled(noise_tol, orig_sq)) {
                continue;
            }

            if kept_rank > 0 {
                for _pass in 0..2 {
                    if cols_safe && all_in_safe_range_slice(&v) {
                        let q_p = MatRef::from_col_major_slice(&cols_q, dim, kept_rank)?;
                        let qw_p = if w_hat.is_some() {
                            MatRef::from_col_major_slice(&cols_qw, dim, kept_rank)?
                        } else {
                            q_p
                        };
                        let c = &mut coeff[..kept_rank];
                        gemv_panel_into(0.0, c, 1.0, qw_p.transpose(), &v)?;
                        gemv_panel_into(1.0, &mut v, -1.0, q_p, c)?;
                    } else {
                        Self::orthogonalize_col_exact(
                            &cols_q,
                            dim,
                            kept_rank,
                            w_hat.as_deref(),
                            &mut v,
                        )?;
                    }
                }
                ind_backend.apply_slice(w_hat.as_deref(), ordinary_weights, &mut v)?;
            }

            let q_sq = weighted_norm_sq(w_hat.as_deref(), ordinary_weights, &v)?;
            if q_sq.mant == 0.0
                || q_sq.le_scaled(tau, tilde_sq)
                || (tau > 0.0 && q_sq.le_scaled(noise_tol, orig_sq))
            {
                continue;
            }

            cols_safe = Self::append_normalized_col(
                j,
                dim,
                &mut v,
                q_sq,
                w_hat.as_deref(),
                cols_safe,
                &mut cols_q,
                &mut cols_qw,
            )?;
            kept_rank += 1;
        }

        Self::finish_projector(
            dim,
            indicator_rank,
            kept_rank,
            ind_backend,
            w_hat,
            ordinary_weights,
            cols_safe,
            cols_q,
            cols_qw,
        )
    }

    #[cold]
    fn orthogonalize_col_exact(
        cols_q: &[f64],
        dim: usize,
        kept_rank: usize,
        w_hat: Option<&[f64]>,
        v: &mut [f64],
    ) -> Result<()> {
        for l in 0..kept_rank {
            let q_l = &cols_q[l * dim..(l + 1) * dim];
            let (am, ae) =
                scaled_triple_sum((0..dim).map(|i| [w_hat.map_or(1.0, |w| w[i]), q_l[i], v[i]]))?;
            if am != 0.0 {
                for (vi, &qi) in v.iter_mut().zip(q_l.iter()) {
                    *vi = sub_scaled_prod(*vi, am, ae, qi)?;
                }
            }
        }
        Ok(())
    }

    /// Normalize `v` by `sqrt(q_sq)` and append to `cols_q` (and `cols_qw` when weighted and in
    /// ordinary range), fusing scaling, `hadamard_mul`, and `in_safe_range` verification.
    #[allow(
        clippy::too_many_arguments,
        reason = "Internal column-commit helper updates Q, Q_W, and range flags atomically."
    )]
    fn append_normalized_col(
        j: usize,
        dim: usize,
        v: &mut [f64],
        q_sq: ScaledSq,
        w_hat: Option<&[f64]>,
        cols_safe: bool,
        cols_q: &mut Vec<f64>,
        cols_qw: &mut Vec<f64>,
    ) -> Result<bool> {
        let (root_mant, half_exp) = q_sq.sqrt_parts();
        let v_safe = all_in_safe_range_slice(v);
        let fast_div = (-400..=400).contains(&half_exp) && v_safe;

        if fast_div {
            let inv_norm = 1.0 / scale_by_pow2_exp(root_mant, half_exp as i32);
            if inv_norm.is_finite() && inv_norm > 0.0 {
                Self::reserve_col(cols_q, dim)?;
                let q_start = cols_q.len();
                if let Some(w) = w_hat
                    && cols_safe
                {
                    Self::reserve_col(cols_qw, dim)?;
                    let qw_start = cols_qw.len();
                    let (ok, mut safe) = with_fma(
                        #[inline(always)]
                        || {
                            let mut finite_ok = true;
                            let mut range_ok = true;
                            for (&vi, &wi) in v.iter().zip(w) {
                                let qi = vi * inv_norm;
                                let qwi = wi * qi;
                                finite_ok &= qi.is_finite() & ((qi != 0.0) | (vi == 0.0));
                                range_ok &= in_safe_range(qi) & in_safe_range(qwi);
                                cols_q.push(qi);
                                cols_qw.push(qwi);
                            }
                            (finite_ok, range_ok)
                        },
                    );
                    if !ok {
                        cols_q.truncate(q_start);
                        cols_qw.truncate(qw_start);
                    } else {
                        safe &= cols_safe;
                        if !safe {
                            cols_qw.clear();
                        }
                        return Ok(safe);
                    }
                } else {
                    let (ok, mut safe) = with_fma(
                        #[inline(always)]
                        || {
                            let mut finite_ok = true;
                            let mut range_ok = true;
                            for &vi in v.iter() {
                                let qi = vi * inv_norm;
                                finite_ok &= qi.is_finite() & ((qi != 0.0) | (vi == 0.0));
                                range_ok &= in_safe_range(qi);
                                cols_q.push(qi);
                            }
                            (finite_ok, range_ok)
                        },
                    );
                    if !ok {
                        cols_q.truncate(q_start);
                    } else {
                        safe &= cols_safe;
                        if !safe {
                            cols_qw.clear();
                        }
                        return Ok(safe);
                    }
                }
            }
        }

        let mut q_col_safe = cols_safe;
        for slot in v.iter_mut() {
            let qi = if *slot == 0.0 {
                0.0
            } else {
                let ev = ilog2_floor_pos(*slot);
                let q = scale_by_pow2_exp(*slot, -ev) / root_mant;
                let net = (i64::from(ev) - half_exp).clamp(-1076, 1024) as i32;
                scale_by_pow2_exp(q, net)
            };
            if !qi.is_finite() || (qi == 0.0 && *slot != 0.0) {
                return Err(Self::norm_range_err(j));
            }
            q_col_safe &= in_safe_range(qi);
            *slot = qi;
        }

        Self::reserve_col(cols_q, dim)?;
        cols_q.extend_from_slice(v);

        if let Some(w) = w_hat {
            if q_col_safe {
                Self::reserve_col(cols_qw, dim)?;
                let start = cols_qw.len();
                cols_qw.resize(start + dim, 0.0);
                hadamard_mul_into(&mut cols_qw[start..start + dim], w, v)?;
                q_col_safe &= all_in_safe_range_slice(&cols_qw[start..start + dim]);
                if !q_col_safe {
                    cols_qw.clear();
                }
            } else {
                cols_qw.clear();
            }
        }
        Ok(q_col_safe)
    }

    #[cold]
    fn norm_range_err(j: usize) -> Error {
        Error::NumericalInstability {
            detail: format!(
                "WeightedOrthogonalProjector::build normalized basis column {j} outside representable f64 range"
            ),
        }
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "Internal constructor packages validated basis buffers and workspace metadata."
    )]
    fn finish_projector(
        dim: usize,
        indicator_rank: usize,
        basis_rank: usize,
        indicator: IndicatorBackend,
        w_hat: Option<Vec<f64>>,
        ordinary_weights: bool,
        cols_safe: bool,
        cols_q: Vec<f64>,
        cols_qw: Vec<f64>,
    ) -> Result<Self> {
        let complement_dim = dim - (indicator_rank + basis_rank);
        let q_mat = Mat::from_col_major_vec(cols_q, dim, basis_rank)?;
        let qw_mat = if w_hat.is_some() && cols_safe && basis_rank > 0 {
            Some(Mat::from_col_major_vec(cols_qw, dim, basis_rank)?)
        } else {
            None
        };
        let ws_bytes = if basis_rank == 0 || complement_dim == 0 || !cols_safe {
            0
        } else {
            Workspace::bytes_for::<f64>(basis_rank)?
        };

        Ok(Self {
            dim,
            indicator_rank,
            basis_rank,
            ws_bytes,
            indicator,
            w_hat,
            ordinary_weights,
            ordinary_q: cols_safe,
            q_mat,
            qw_mat,
        })
    }

    fn empty_basis(
        dim: usize,
        indicator_rank: usize,
        indicator: IndicatorBackend,
        w_hat: Option<Vec<f64>>,
        ordinary_weights: bool,
    ) -> Result<Self> {
        Ok(Self {
            dim,
            indicator_rank,
            basis_rank: 0,
            ws_bytes: 0,
            indicator,
            w_hat,
            ordinary_weights,
            ordinary_q: ordinary_weights,
            q_mat: Mat::try_zeros(dim, 0)?,
            qw_mat: None,
        })
    }

    #[inline]
    fn reserve_col(buf: &mut Vec<f64>, elems: usize) -> Result<()> {
        buf.try_reserve(elems).map_err(|_| Error::AllocationFailed {
            bytes: (buf.len() + elems).saturating_mul(size_of::<f64>()),
            align: align_of::<f64>(),
        })
    }
}
