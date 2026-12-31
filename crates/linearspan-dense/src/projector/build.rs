//! Precomputation (`build`, `build_full_rank`, `build_into`, `build_full_rank_into`): single-pass
//! weight centering, direct 4-column `[f64; 4]` SIMD `two_sum` Step-A block projection (both
//! column-major and row-major with zero `raw_slab` copy), hoisted small-$k$ (`k <= 8`) single-
//! `with_fma` two-pass weighted MGS, slice-based fused `(Q, Q_W)` normalization, and extreme-scale
//! `1e-308..1e308` fallback.

#![forbid(unsafe_code)]

use linearspan_blas::{blas1::with_fma, blas2::gemv_panel_into, hadamard_mul_into};
use linearspan_core::{
    Error, Mat, MatRef, Result, WorkspaceFrame, exact::scaled_triple_sum,
    validate_finite_mat_named, validate_finite_slice_named,
};

use crate::qr_small::validate_tolerance;
use crate::{centered_spectrum_shift, ilog2_floor_pos, scale_by_pow2_exp};

use super::{
    DEFAULT_REL_SQ_TOL, IndicatorBackend, IndicatorRef, IndicatorSubspace, NOISE_SQ_FLOOR,
    ProjectorRef, SMALL_MGS_MAX_RANK, ScaledSq, WeightedOrthogonalProjector,
    WeightedOrthogonalProjectorView, all_in_safe_range_mat, all_in_safe_range_slice,
    check_mat_bytes, dim_mismatch, in_safe_range, in_safe_weight_range, mgs_pass_const,
    scaled_sq_from_hint_or_exact, single_project_workspace_bytes_for, sub_scaled_prod,
    weighted_norm_sq,
};

#[derive(Clone, Copy)]
pub(super) struct ValidatedWeights {
    w_shift: i32,
    ordinary: bool,
    copy_verbatim: bool,
}

#[derive(Clone, Copy)]
enum SmallMgsStatus {
    Done,
    DoneOutOfRange,
    NeedPass2Exact,
    NeedBothExact,
}

#[inline(never)]
fn mgs_pass_small_build_fma(
    r: usize,
    qw_buf: &[f64],
    q_buf: &[f64],
    dim: usize,
    v: &mut [f64],
) -> (bool, bool) {
    #[inline(always)]
    fn pass<const L: usize>(qw: &[f64], q: &[f64], dim: usize, v: &mut [f64]) -> (bool, bool) {
        let (_, c_ok, v_ok) = mgs_pass_const::<L, true>(qw, q, dim, v);
        (c_ok, v_ok)
    }
    with_fma(
        #[inline(always)]
        || match r {
            1 => pass::<1>(qw_buf, q_buf, dim, v),
            2 => pass::<2>(qw_buf, q_buf, dim, v),
            3 => pass::<3>(qw_buf, q_buf, dim, v),
            4 => pass::<4>(qw_buf, q_buf, dim, v),
            5 => pass::<5>(qw_buf, q_buf, dim, v),
            6 => pass::<6>(qw_buf, q_buf, dim, v),
            7 => pass::<7>(qw_buf, q_buf, dim, v),
            8 => pass::<8>(qw_buf, q_buf, dim, v),
            _ => (false, false),
        },
    )
}

/// Small-rank ($1 \le r \le 8$) two-pass MGS + Step-A indicator polish returning
/// `(status, q_hint)`.
#[inline(never)]
fn mgs2_small_and_polish(
    q_buf: &[f64],
    qw_buf: &[f64],
    dim: usize,
    kept_rank: usize,
    ind_ref: IndicatorRef<'_>,
    w_hat: Option<&[f64]>,
    v: &mut [f64],
) -> (SmallMgsStatus, f64) {
    if !(1..=SMALL_MGS_MAX_RANK).contains(&kept_rank) {
        return (SmallMgsStatus::NeedBothExact, 0.0);
    }
    for pass in 0..2 {
        let (c_ok, v_ok) = mgs_pass_small_build_fma(kept_rank, qw_buf, q_buf, dim, v);
        if !c_ok {
            let st = if pass == 0 {
                SmallMgsStatus::NeedBothExact
            } else {
                SmallMgsStatus::NeedPass2Exact
            };
            return (st, 0.0);
        }
        if !v_ok {
            let st = if pass == 0 {
                SmallMgsStatus::NeedPass2Exact
            } else {
                SmallMgsStatus::DoneOutOfRange
            };
            return (st, 0.0);
        }
    }
    (
        SmallMgsStatus::Done,
        ind_ref.apply_slice_fast_with_norm(w_hat, v),
    )
}

#[cold]
fn singular_col_err(detail: String) -> Error {
    Error::SingularMatrix { detail }
}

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
        Self::build_owned(dim, indicator, weights, basis_cols, tol, false)
    }

    /// Build a reusable weighted orthogonal complement projector requiring full column rank of
    /// `(I - P_{\mathcal{E}}^W) X` across all `basis_cols.ncols()` columns.
    ///
    /// Shares identical input validation precedence with [`Self::build`], but fails closed
    /// immediately with [`Error::SingularMatrix`] on the earliest column $j$ that is zero-variance,
    /// collinear with $\mathcal{E}$, collinear with $\mathcal{E} + \operatorname{span}(X_{:, 0..j})$,
    /// or exceeds the available complement dimension $m - B_{\text{active}}$.
    ///
    /// On `Ok(proj)`, `proj.basis_rank() == basis_cols.ncols()` is guaranteed.
    ///
    /// # Errors
    ///
    /// Returns all validation/allocation errors of [`Self::build`], plus
    /// [`Error::SingularMatrix`] if any basis column fails the full-rank criterion.
    pub fn build_full_rank(
        dim: usize,
        indicator: IndicatorSubspace<'_>,
        weights: Option<&[f64]>,
        basis_cols: MatRef<'_, f64>,
        tol: Option<f64>,
    ) -> Result<Self> {
        Self::build_owned(dim, indicator, weights, basis_cols, tol, true)
    }

    /// Build a zero-allocation borrowed [`WeightedOrthogonalProjectorView`] directly inside a
    /// pre-sized [`WorkspaceFrame`], returning `(view, remainder_frame)` with all transient build
    /// scratch reclaimed.
    ///
    /// Pre-size `frame` to at least [`Self::build_workspace_bytes`]`(dim, num_blocks, basis_cols.ncols())`
    /// bytes (plus any downstream [`Self::project_workspace_bytes`] or
    /// [`Self::mat_project_workspace_bytes`] budget for subsequent projections using
    /// `remainder_frame.reborrow()`).
    ///
    /// # Errors
    ///
    /// Returns all validation/numerical errors of [`Self::build`], or
    /// [`Error::AllocationFailed`] if `frame` lacks sufficient capacity.
    pub fn build_into<'a>(
        dim: usize,
        indicator: IndicatorSubspace<'_>,
        weights: Option<&[f64]>,
        basis_cols: MatRef<'_, f64>,
        tol: Option<f64>,
        frame: WorkspaceFrame<'a>,
    ) -> Result<(WeightedOrthogonalProjectorView<'a>, WorkspaceFrame<'a>)> {
        Self::build_view(dim, indicator, weights, basis_cols, tol, false, frame)
    }

    /// Build a zero-allocation borrowed [`WeightedOrthogonalProjectorView`] inside `frame`,
    /// failing closed immediately with [`Error::SingularMatrix`] if any column of
    /// `(I - P_{\mathcal{E}}^W) X` is zero-variance or collinear (combining the semantics of
    /// [`Self::build_full_rank`] and [`Self::build_into`]).
    ///
    /// # Errors
    ///
    /// Returns all validation/numerical errors of [`Self::build_full_rank`], or
    /// [`Error::AllocationFailed`] if `frame` lacks sufficient capacity.
    pub fn build_full_rank_into<'a>(
        dim: usize,
        indicator: IndicatorSubspace<'_>,
        weights: Option<&[f64]>,
        basis_cols: MatRef<'_, f64>,
        tol: Option<f64>,
        frame: WorkspaceFrame<'a>,
    ) -> Result<(WeightedOrthogonalProjectorView<'a>, WorkspaceFrame<'a>)> {
        Self::build_view(dim, indicator, weights, basis_cols, tol, true, frame)
    }

    fn validate_inputs(
        context: &str,
        dim: usize,
        indicator: IndicatorSubspace<'_>,
        weights: Option<&[f64]>,
        basis_cols: MatRef<'_, f64>,
        tol: Option<f64>,
    ) -> Result<(Option<ValidatedWeights>, bool, f64)> {
        check_mat_bytes(context, basis_cols)?;
        if basis_cols.nrows() != dim {
            return Err(dim_mismatch(
                &format!("{context} basis_cols.nrows"),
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
                    &format!("{context} block_ids length"),
                    dim,
                    block_ids.len(),
                ));
            }
            for (i, &bid) in block_ids.iter().enumerate() {
                if bid >= num_blocks {
                    return Err(Error::InvalidInput {
                        detail: format!(
                            "{context} block_ids[{i}] = {bid} out of range for num_blocks = {num_blocks}"
                        ),
                    });
                }
            }
        }

        let w_meta = Self::validate_weights(context, dim, weights)?;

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

        Ok((w_meta, basis_safe, tau))
    }

    /// Validate `weights` (preserving `NonFiniteInput` precedence ahead of `InvalidInput` on
    /// `<= 0.0`) and compute the lossless power-of-two shift before any heap/workspace allocation.
    pub(super) fn validate_weights(
        context: &str,
        dim: usize,
        weights: Option<&[f64]>,
    ) -> Result<Option<ValidatedWeights>> {
        let Some(w) = weights else {
            return Ok(None);
        };
        if w.len() != dim {
            return Err(dim_mismatch(
                &format!("{context} weights length"),
                dim,
                w.len(),
            ));
        }
        if dim == 0 {
            return Ok(None);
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
            let ord = min_e.saturating_add(w_shift) >= -120 && max_e.saturating_add(w_shift) < 120;
            return Ok(Some(ValidatedWeights {
                w_shift,
                ordinary: ord,
                copy_verbatim: w_shift == 0,
            }));
        }

        validate_finite_slice_named("weights", w)?;
        let (mut min_e, mut max_e) = (i32::MAX, i32::MIN);
        for (i, &wi) in w.iter().enumerate() {
            if wi <= 0.0 {
                return Err(Error::InvalidInput {
                    detail: format!(
                        "{context} requires strictly positive weights, got {wi} at index {i}"
                    ),
                });
            }
            let e = ilog2_floor_pos(wi);
            (min_e, max_e) = (min_e.min(e), max_e.max(e));
        }
        let w_shift = centered_spectrum_shift(min_e, max_e);
        Ok(Some(ValidatedWeights {
            w_shift,
            ordinary: false,
            copy_verbatim: false,
        }))
    }

    pub(super) fn fill_scaled_weights(w: &[f64], meta: ValidatedWeights, dst: &mut [f64]) -> bool {
        if meta.copy_verbatim {
            dst.copy_from_slice(w);
            return meta.ordinary;
        }
        let mut ord = true;
        for (slot, &wi) in dst.iter_mut().zip(w) {
            let sw = scale_by_pow2_exp(wi, meta.w_shift);
            ord &= in_safe_weight_range(sw);
            *slot = sw;
        }
        ord
    }

    fn build_owned(
        dim: usize,
        indicator: IndicatorSubspace<'_>,
        weights: Option<&[f64]>,
        basis_cols: MatRef<'_, f64>,
        tol: Option<f64>,
        require_full_rank: bool,
    ) -> Result<Self> {
        let context = if require_full_rank {
            "WeightedOrthogonalProjector::build_full_rank"
        } else {
            "WeightedOrthogonalProjector::build"
        };
        let (w_meta, basis_safe, tau) =
            Self::validate_inputs(context, dim, indicator, weights, basis_cols, tol)?;
        let k = basis_cols.ncols();

        if dim == 0 {
            if require_full_rank && k > 0 {
                return Err(singular_col_err(format!(
                    "{context}: basis has {k} columns but dim == 0"
                )));
            }
            return Self::empty_basis(0, 0, IndicatorBackend::Empty, None, true, tau);
        }

        let (w_hat, ordinary_weights) = match (weights, w_meta) {
            (Some(w), Some(meta)) => {
                let mut buf = Self::alloc_zero_vec(dim)?;
                let ord = Self::fill_scaled_weights(w, meta, &mut buf);
                (Some(buf), ord)
            }
            _ => (None, true),
        };

        let (ind_backend, indicator_rank) =
            IndicatorBackend::build(dim, indicator, w_hat.as_deref(), ordinary_weights)?;

        let avail = dim - indicator_rank;
        if require_full_rank && k > avail {
            return Err(singular_col_err(format!(
                "{context}: basis has {k} columns exceeding complement capacity {avail} (dim={dim}, indicator_rank={indicator_rank})"
            )));
        }
        if require_full_rank && k > 0 && tau >= 1.0 {
            return Err(singular_col_err(format!(
                "{context}: relative squared-norm tolerance tol={tau} >= 1.0 rejects column 0"
            )));
        }

        let max_basis_rank = avail.min(k);
        if max_basis_rank == 0 || tau >= 1.0 {
            return Self::empty_basis(
                dim,
                indicator_rank,
                ind_backend,
                w_hat,
                ordinary_weights,
                tau,
            );
        }

        let q_elems = dim
            .checked_mul(max_basis_rank)
            .ok_or(Error::AllocationFailed {
                bytes: usize::MAX,
                align: align_of::<f64>(),
            })?;
        let mut cols_q = Self::alloc_zero_vec(q_elems)?;
        let mut cols_qw = if w_hat.is_some() && ordinary_weights {
            Self::alloc_zero_vec(q_elems)?
        } else {
            Vec::new()
        };
        let mut coeff_stack = [0.0_f64; SMALL_MGS_MAX_RANK];
        let mut coeff_heap = if max_basis_rank > SMALL_MGS_MAX_RANK {
            Self::alloc_zero_vec(max_basis_rank)?
        } else {
            Vec::new()
        };
        let coeff: &mut [f64] = if max_basis_rank <= SMALL_MGS_MAX_RANK {
            &mut coeff_stack[..max_basis_rank]
        } else {
            &mut coeff_heap
        };

        let ind_ref = ind_backend.as_ref();
        let (kept_rank, cols_safe) = if ordinary_weights && basis_safe {
            let mut slab_buf = Self::alloc_zero_vec(dim * k.min(4))?;
            let qw_opt = if w_hat.is_some() {
                Some(cols_qw.as_mut_slice())
            } else {
                None
            };
            Self::build_ordinary_fast_core(
                dim,
                max_basis_rank,
                ind_ref,
                w_hat.as_deref(),
                basis_cols,
                tau,
                require_full_rank,
                &mut cols_q,
                qw_opt,
                &mut slab_buf,
                coeff,
            )?
        } else {
            let mut v_buf = Self::alloc_zero_vec(dim)?;
            let qw_opt = if w_hat.is_some() && ordinary_weights {
                Some(cols_qw.as_mut_slice())
            } else {
                None
            };
            Self::build_general_core(
                dim,
                max_basis_rank,
                ind_ref,
                w_hat.as_deref(),
                ordinary_weights,
                basis_cols,
                tau,
                require_full_rank,
                &mut cols_q,
                qw_opt,
                &mut v_buf,
                coeff,
            )?
        };

        cols_q.truncate(kept_rank * dim);
        if w_hat.is_some() && cols_safe && kept_rank > 0 {
            cols_qw.truncate(kept_rank * dim);
        } else {
            cols_qw.clear();
        }

        Self::finish_projector(
            dim,
            indicator_rank,
            kept_rank,
            tau,
            ind_backend,
            w_hat,
            ordinary_weights,
            cols_safe,
            cols_q,
            cols_qw,
        )
    }

    fn build_view<'a>(
        dim: usize,
        indicator: IndicatorSubspace<'_>,
        weights: Option<&[f64]>,
        basis_cols: MatRef<'_, f64>,
        tol: Option<f64>,
        require_full_rank: bool,
        frame: WorkspaceFrame<'a>,
    ) -> Result<(WeightedOrthogonalProjectorView<'a>, WorkspaceFrame<'a>)> {
        let context = if require_full_rank {
            "WeightedOrthogonalProjector::build_full_rank_into"
        } else {
            "WeightedOrthogonalProjector::build_into"
        };
        let (w_meta, basis_safe, tau) =
            Self::validate_inputs(context, dim, indicator, weights, basis_cols, tol)?;
        let k = basis_cols.ncols();

        if dim == 0 {
            if require_full_rank && k > 0 {
                return Err(singular_col_err(format!(
                    "{context}: basis has {k} columns but dim == 0"
                )));
            }
            let view = WeightedOrthogonalProjectorView {
                inner: ProjectorRef {
                    dim: 0,
                    indicator_rank: 0,
                    basis_rank: 0,
                    ws_bytes: 0,
                    indicator: IndicatorRef::Empty,
                    w_hat: None,
                    ordinary_weights: true,
                    ordinary_q: true,
                    q_flat: &[],
                    qw_flat: None,
                },
            };
            return Ok((view, frame));
        }

        let (w_hat, ordinary_weights, frame): (Option<&'a [f64]>, bool, WorkspaceFrame<'a>) =
            match (weights, w_meta) {
                (Some(w), Some(meta)) => {
                    let (w_buf, next) = frame.try_alloc::<f64>(dim)?;
                    let ord = Self::fill_scaled_weights(w, meta, w_buf);
                    let w_imm: &'a [f64] = w_buf;
                    (Some(w_imm), ord, next)
                }
                _ => (None, true, frame),
            };

        let (ind_ref, indicator_rank, frame) =
            IndicatorRef::build_into(dim, indicator, w_hat, ordinary_weights, frame)?;

        let avail = dim - indicator_rank;
        if require_full_rank && k > avail {
            return Err(singular_col_err(format!(
                "{context}: basis has {k} columns exceeding complement capacity {avail} (dim={dim}, indicator_rank={indicator_rank})"
            )));
        }
        if require_full_rank && k > 0 && tau >= 1.0 {
            return Err(singular_col_err(format!(
                "{context}: relative squared-norm tolerance tol={tau} >= 1.0 rejects column 0"
            )));
        }

        let max_basis_rank = avail.min(k);
        if max_basis_rank == 0 || tau >= 1.0 {
            let view = WeightedOrthogonalProjectorView {
                inner: ProjectorRef {
                    dim,
                    indicator_rank,
                    basis_rank: 0,
                    ws_bytes: 0,
                    indicator: ind_ref,
                    w_hat,
                    ordinary_weights,
                    ordinary_q: ordinary_weights,
                    q_flat: &[],
                    qw_flat: None,
                },
            };
            return Ok((view, frame));
        }

        let q_elems = dim
            .checked_mul(max_basis_rank)
            .ok_or(Error::AllocationFailed {
                bytes: usize::MAX,
                align: 64,
            })?;
        let (q_buf, frame) = frame.try_alloc::<f64>(q_elems)?;
        let (mut qw_buf_opt, mut rem_frame) = if w_hat.is_some() && ordinary_weights {
            let (qw, rem) = frame.try_alloc::<f64>(q_elems)?;
            (Some(qw), rem)
        } else {
            (None, frame)
        };

        let (kept_rank, cols_safe) = if ordinary_weights && basis_safe {
            let scratch = rem_frame.reborrow();
            let (slab_buf, scratch) = scratch.try_alloc::<f64>(dim * k.min(4))?;
            let mut coeff_stack = [0.0_f64; SMALL_MGS_MAX_RANK];
            let coeff = if max_basis_rank <= SMALL_MGS_MAX_RANK {
                &mut coeff_stack[..max_basis_rank]
            } else {
                scratch.try_alloc::<f64>(max_basis_rank)?.0
            };
            Self::build_ordinary_fast_core(
                dim,
                max_basis_rank,
                ind_ref,
                w_hat,
                basis_cols,
                tau,
                require_full_rank,
                q_buf,
                qw_buf_opt.as_deref_mut(),
                slab_buf,
                coeff,
            )?
        } else {
            let scratch = rem_frame.reborrow();
            let (v_buf, scratch) = scratch.try_alloc::<f64>(dim)?;
            let mut coeff_stack = [0.0_f64; SMALL_MGS_MAX_RANK];
            let coeff = if max_basis_rank <= SMALL_MGS_MAX_RANK {
                &mut coeff_stack[..max_basis_rank]
            } else {
                scratch.try_alloc::<f64>(max_basis_rank)?.0
            };
            Self::build_general_core(
                dim,
                max_basis_rank,
                ind_ref,
                w_hat,
                ordinary_weights,
                basis_cols,
                tau,
                require_full_rank,
                q_buf,
                qw_buf_opt.as_deref_mut(),
                v_buf,
                coeff,
            )?
        };

        let complement_dim = dim - (indicator_rank + kept_rank);
        let ws_bytes = single_project_workspace_bytes_for(kept_rank, complement_dim, cols_safe)?;
        let q_imm: &'a [f64] = q_buf;
        let q_flat: &'a [f64] = &q_imm[..kept_rank * dim];
        let qw_flat: Option<&'a [f64]> = if w_hat.is_some() && cols_safe && kept_rank > 0 {
            qw_buf_opt.map(|b| {
                let imm: &'a [f64] = b;
                &imm[..kept_rank * dim]
            })
        } else {
            None
        };

        let view = WeightedOrthogonalProjectorView {
            inner: ProjectorRef {
                dim,
                indicator_rank,
                basis_rank: kept_rank,
                ws_bytes,
                indicator: ind_ref,
                w_hat,
                ordinary_weights,
                ordinary_q: cols_safe,
                q_flat,
                qw_flat,
            },
        };
        Ok((view, rem_frame))
    }

    /// Shared single-column Step-B ordinary MGS2 + post-MGS polish + collinearity test +
    /// normalization helper used by both batch `build` and incremental `append_col_in_place` to
    /// guarantee unconditional `0`-ULP bit-for-bit parity.
    #[allow(
        clippy::too_many_arguments,
        reason = "Shared build/append single-column Step-B kernel takes explicit pre-sized slices without heap allocation."
    )]
    pub(super) fn finish_step_b_ordinary_col(
        col_idx: usize,
        dim: usize,
        kept_rank: usize,
        cols_safe: bool,
        ind_ref: IndicatorRef<'_>,
        w_hat: Option<&[f64]>,
        tau: f64,
        require_full_rank: bool,
        orig_hint: f64,
        tilde_hint: f64,
        v: &mut [f64],
        q_buf: &mut [f64],
        qw_buf: Option<&mut [f64]>,
        coeff: &mut [f64],
    ) -> Result<Option<bool>> {
        // Because `basis_cols` is in `[2^-150, 2^150) U {0}` and `w_hat` is in
        // `[2^-120, 2^120)`, any nonzero input column has `orig_hint >= 2^-420`.
        if orig_hint == 0.0 {
            if require_full_rank {
                return Err(singular_col_err(format!(
                    "WeightedOrthogonalProjector::build_full_rank column {col_idx} is identically zero"
                )));
            }
            return Ok(None);
        }
        let noise_tol = tau.min(NOISE_SQ_FLOOR);
        let orig_sq = ScaledSq::from_mant_exp(orig_hint, 0);
        let tilde_sq = scaled_sq_from_hint_or_exact(tilde_hint, w_hat, true, v)?;
        if tilde_sq.mant == 0.0 || (tau > 0.0 && tilde_sq.le_scaled(noise_tol, orig_sq)) {
            if require_full_rank {
                return Err(singular_col_err(format!(
                    "WeightedOrthogonalProjector::build_full_rank column {col_idx} lies in the indicator subspace"
                )));
            }
            return Ok(None);
        }

        let q_sq = if kept_rank > 0 {
            if cols_safe && kept_rank <= SMALL_MGS_MAX_RANK {
                let q_active = &q_buf[..kept_rank * dim];
                let qw_active = match qw_buf.as_deref() {
                    Some(qw) => &qw[..kept_rank * dim],
                    None => q_active,
                };
                let (status, q_hint) =
                    mgs2_small_and_polish(q_active, qw_active, dim, kept_rank, ind_ref, w_hat, v);
                match status {
                    SmallMgsStatus::Done => scaled_sq_from_hint_or_exact(q_hint, w_hat, true, v)?,
                    SmallMgsStatus::DoneOutOfRange => {
                        ind_ref.apply_slice(w_hat, true, v)?;
                        weighted_norm_sq(w_hat, true, v)?
                    }
                    SmallMgsStatus::NeedPass2Exact => {
                        Self::orthogonalize_col_exact(q_active, dim, kept_rank, w_hat, v)?;
                        ind_ref.apply_slice(w_hat, true, v)?;
                        weighted_norm_sq(w_hat, true, v)?
                    }
                    SmallMgsStatus::NeedBothExact => {
                        for _ in 0..2 {
                            Self::orthogonalize_col_exact(q_active, dim, kept_rank, w_hat, v)?;
                        }
                        ind_ref.apply_slice(w_hat, true, v)?;
                        weighted_norm_sq(w_hat, true, v)?
                    }
                }
            } else {
                let q_active = &q_buf[..kept_rank * dim];
                for _pass in 0..2 {
                    if cols_safe && all_in_safe_range_slice(v) {
                        let q_p = MatRef::from_col_major_slice(q_active, dim, kept_rank)?;
                        let qw_p = match qw_buf.as_deref() {
                            Some(qw) => MatRef::from_col_major_slice(
                                &qw[..kept_rank * dim],
                                dim,
                                kept_rank,
                            )?,
                            None => q_p,
                        };
                        let c_slice = &mut coeff[..kept_rank];
                        gemv_panel_into(0.0, c_slice, 1.0, qw_p.transpose(), v)?;
                        gemv_panel_into(1.0, v, -1.0, q_p, c_slice)?;
                    } else {
                        Self::orthogonalize_col_exact(q_active, dim, kept_rank, w_hat, v)?;
                    }
                }
                if all_in_safe_range_slice(v) {
                    let q_hint = ind_ref.apply_slice_fast_with_norm(w_hat, v);
                    scaled_sq_from_hint_or_exact(q_hint, w_hat, true, v)?
                } else {
                    ind_ref.apply_slice(w_hat, true, v)?;
                    weighted_norm_sq(w_hat, true, v)?
                }
            }
        } else {
            tilde_sq
        };

        if q_sq.mant == 0.0
            || q_sq.le_scaled(tau, tilde_sq)
            || (tau > 0.0 && q_sq.le_scaled(noise_tol, orig_sq))
        {
            if require_full_rank {
                return Err(singular_col_err(format!(
                    "WeightedOrthogonalProjector::build_full_rank column {col_idx} is collinear with prior subspace"
                )));
            }
            return Ok(None);
        }

        let dst_start = kept_rank * dim;
        let q_dst = &mut q_buf[dst_start..dst_start + dim];
        let qw_dst = if cols_safe {
            qw_buf.map(|b| &mut b[dst_start..dst_start + dim])
        } else {
            None
        };
        let new_cols_safe =
            Self::write_normalized_col(col_idx, v, q_sq, w_hat, cols_safe, q_dst, qw_dst)?;
        Ok(Some(new_cols_safe))
    }

    /// Shared single-column general/extreme-scale orthogonalization step (`centered_spectrum_shift`
    /// with exact `scaled_triple_sum` fallback) used by both `build_general_core` and
    /// `append_col_in_place`.
    #[allow(
        clippy::too_many_arguments,
        reason = "Shared build/append single-column extreme-scale kernel takes explicit pre-sized slices."
    )]
    pub(super) fn finish_general_col(
        col_idx: usize,
        dim: usize,
        kept_rank: usize,
        cols_safe: bool,
        ind_ref: IndicatorRef<'_>,
        w_hat: Option<&[f64]>,
        ordinary_weights: bool,
        tau: f64,
        require_full_rank: bool,
        min_e: i32,
        max_e: i32,
        v: &mut [f64],
        q_buf: &mut [f64],
        qw_buf: Option<&mut [f64]>,
        coeff: &mut [f64],
    ) -> Result<Option<bool>> {
        if min_e > max_e {
            if require_full_rank {
                return Err(singular_col_err(format!(
                    "WeightedOrthogonalProjector::build_full_rank column {col_idx} is identically zero"
                )));
            }
            return Ok(None);
        }
        let col_shift = centered_spectrum_shift(min_e, max_e);
        if col_shift != 0 {
            for slot in v.iter_mut() {
                *slot = scale_by_pow2_exp(*slot, col_shift);
            }
        }

        let noise_tol = tau.min(NOISE_SQ_FLOOR);
        let orig_sq = weighted_norm_sq(w_hat, ordinary_weights, v)?;
        if orig_sq.mant == 0.0 {
            if require_full_rank {
                return Err(singular_col_err(format!(
                    "WeightedOrthogonalProjector::build_full_rank column {col_idx} is identically zero"
                )));
            }
            return Ok(None);
        }

        ind_ref.apply_slice(w_hat, ordinary_weights, v)?;

        let tilde_sq = weighted_norm_sq(w_hat, ordinary_weights, v)?;
        if tilde_sq.mant == 0.0 || (tau > 0.0 && tilde_sq.le_scaled(noise_tol, orig_sq)) {
            if require_full_rank {
                return Err(singular_col_err(format!(
                    "WeightedOrthogonalProjector::build_full_rank column {col_idx} lies in the indicator subspace"
                )));
            }
            return Ok(None);
        }

        if kept_rank > 0 {
            let q_active = &q_buf[..kept_rank * dim];
            for _pass in 0..2 {
                if cols_safe && all_in_safe_range_slice(v) {
                    let q_p = MatRef::from_col_major_slice(q_active, dim, kept_rank)?;
                    let qw_p = match qw_buf.as_deref() {
                        Some(qw) => {
                            MatRef::from_col_major_slice(&qw[..kept_rank * dim], dim, kept_rank)?
                        }
                        None => q_p,
                    };
                    let c = &mut coeff[..kept_rank];
                    gemv_panel_into(0.0, c, 1.0, qw_p.transpose(), v)?;
                    gemv_panel_into(1.0, v, -1.0, q_p, c)?;
                } else {
                    Self::orthogonalize_col_exact(q_active, dim, kept_rank, w_hat, v)?;
                }
            }
            ind_ref.apply_slice(w_hat, ordinary_weights, v)?;
        }

        let q_sq = weighted_norm_sq(w_hat, ordinary_weights, v)?;
        if q_sq.mant == 0.0
            || q_sq.le_scaled(tau, tilde_sq)
            || (tau > 0.0 && q_sq.le_scaled(noise_tol, orig_sq))
        {
            if require_full_rank {
                return Err(singular_col_err(format!(
                    "WeightedOrthogonalProjector::build_full_rank column {col_idx} is collinear with prior subspace"
                )));
            }
            return Ok(None);
        }

        let dst_start = kept_rank * dim;
        let q_dst = &mut q_buf[dst_start..dst_start + dim];
        let qw_dst = if cols_safe {
            qw_buf.map(|b| &mut b[dst_start..dst_start + dim])
        } else {
            None
        };
        let new_cols_safe =
            Self::write_normalized_col(col_idx, v, q_sq, w_hat, cols_safe, q_dst, qw_dst)?;
        Ok(Some(new_cols_safe))
    }

    /// Shared fast ordinary builder (`ordinary_weights && all_in_safe_range_mat(basis_cols)`):
    /// streams Step-A block-indicator projection 4 columns at a time (directly from both
    /// column-major and row-major `basis_cols` with zero intermediate copy), runs hoisted
    /// small-$k$ (`kept_rank <= 8`) single-`with_fma` MGS2 + polish (or `gemv_panel_into` for
    /// larger ranks), and writes normalized `(Q, Q_W)` columns directly into pre-sized slices.
    #[allow(
        clippy::too_many_arguments,
        reason = "Shared owned/workspace ordinary builder core takes explicit pre-sized buffers to avoid heap allocation."
    )]
    fn build_ordinary_fast_core(
        dim: usize,
        max_basis_rank: usize,
        ind_ref: IndicatorRef<'_>,
        w_hat: Option<&[f64]>,
        basis_cols: MatRef<'_, f64>,
        tau: f64,
        require_full_rank: bool,
        q_buf: &mut [f64],
        mut qw_buf: Option<&mut [f64]>,
        slab_buf: &mut [f64],
        coeff: &mut [f64],
    ) -> Result<(usize, bool)> {
        let k = basis_cols.ncols();
        let mut cols_safe = true;
        let mut kept_rank = 0_usize;

        let mut j0 = 0_usize;
        while j0 < k && (kept_rank < max_basis_rank || require_full_rank) {
            let kb = (k - j0).min(4);
            let mut orig_hints = [0.0_f64; 4];
            let mut tilde_hints = [0.0_f64; 4];

            if kb == 4 {
                let (d0, rest) = slab_buf.split_at_mut(dim);
                let (d1, rest) = rest.split_at_mut(dim);
                let (d2, rest) = rest.split_at_mut(dim);
                let d3 = &mut rest[..dim];
                if let Some((b_data, b_cs)) = basis_cols.try_strided_col_major() {
                    let s0 = &b_data[j0 * b_cs..j0 * b_cs + dim];
                    let s1 = &b_data[(j0 + 1) * b_cs..(j0 + 1) * b_cs + dim];
                    let s2 = &b_data[(j0 + 2) * b_cs..(j0 + 2) * b_cs + dim];
                    let s3 = &b_data[(j0 + 3) * b_cs..(j0 + 3) * b_cs + dim];
                    (orig_hints, tilde_hints) = ind_ref.project_4cols_from_to(
                        w_hat,
                        [s0, s1, s2, s3],
                        [d0, d1, d2, d3],
                        true,
                    );
                } else if let Some((b_data, b_rs)) = basis_cols.try_strided_row_major() {
                    (orig_hints, tilde_hints) = ind_ref.project_4cols_row_major_into(
                        w_hat,
                        b_data,
                        b_rs,
                        j0,
                        [d0, d1, d2, d3],
                        true,
                    );
                } else {
                    for (c, dst_c) in [d0, d1, d2, d3].into_iter().enumerate() {
                        (orig_hints[c], tilde_hints[c]) = ind_ref.project_1col_build_mat_col_into(
                            w_hat,
                            basis_cols,
                            j0 + c,
                            dst_c,
                        );
                    }
                }
            } else {
                for c in 0..kb {
                    let v_col = &mut slab_buf[c * dim..(c + 1) * dim];
                    (orig_hints[c], tilde_hints[c]) =
                        ind_ref.project_1col_build_mat_col_into(w_hat, basis_cols, j0 + c, v_col);
                }
            }

            for c in 0..kb {
                let j = j0 + c;
                if kept_rank == max_basis_rank {
                    if require_full_rank {
                        return Err(singular_col_err(format!(
                            "WeightedOrthogonalProjector::build_full_rank column {j} exceeds complement dimension"
                        )));
                    }
                    break;
                }
                let v = &mut slab_buf[c * dim..(c + 1) * dim];
                if let Some(new_cols_safe) = Self::finish_step_b_ordinary_col(
                    j,
                    dim,
                    kept_rank,
                    cols_safe,
                    ind_ref,
                    w_hat,
                    tau,
                    require_full_rank,
                    orig_hints[c],
                    tilde_hints[c],
                    v,
                    q_buf,
                    qw_buf.as_deref_mut(),
                    coeff,
                )? {
                    cols_safe = new_cols_safe;
                    kept_rank += 1;
                }
            }
            j0 += kb;
        }

        Ok((kept_rank, cols_safe))
    }

    /// Shared extreme-scale builder handling arbitrary `1e-308..1e308` weights and basis columns
    /// via per-column lossless power-of-two exponent centering and `scaled_triple_sum`.
    #[allow(
        clippy::too_many_arguments,
        reason = "Shared owned/workspace extreme-scale builder core takes explicit pre-sized buffers."
    )]
    fn build_general_core(
        dim: usize,
        max_basis_rank: usize,
        ind_ref: IndicatorRef<'_>,
        w_hat: Option<&[f64]>,
        ordinary_weights: bool,
        basis_cols: MatRef<'_, f64>,
        tau: f64,
        require_full_rank: bool,
        q_buf: &mut [f64],
        mut qw_buf: Option<&mut [f64]>,
        v: &mut [f64],
        coeff: &mut [f64],
    ) -> Result<(usize, bool)> {
        let k = basis_cols.ncols();
        let mut cols_safe = ordinary_weights;
        let mut kept_rank = 0_usize;

        for j in 0..k {
            if kept_rank == max_basis_rank {
                if require_full_rank {
                    return Err(singular_col_err(format!(
                        "WeightedOrthogonalProjector::build_full_rank column {j} exceeds complement dimension"
                    )));
                }
                break;
            }
            if ordinary_weights {
                let col_safe = if let Some((b_data, b_cs)) = basis_cols.try_strided_col_major() {
                    all_in_safe_range_slice(&b_data[j * b_cs..j * b_cs + dim])
                } else {
                    (0..dim).all(|i| in_safe_range(basis_cols[(i, j)]))
                };
                if col_safe {
                    let (orig_hint, tilde_hint) =
                        ind_ref.project_1col_build_mat_col_into(w_hat, basis_cols, j, v);
                    if let Some(new_cols_safe) = Self::finish_step_b_ordinary_col(
                        j,
                        dim,
                        kept_rank,
                        cols_safe,
                        ind_ref,
                        w_hat,
                        tau,
                        require_full_rank,
                        orig_hint,
                        tilde_hint,
                        v,
                        q_buf,
                        qw_buf.as_deref_mut(),
                        coeff,
                    )? {
                        cols_safe = new_cols_safe;
                        kept_rank += 1;
                    }
                    continue;
                }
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
            if let Some(new_cols_safe) = Self::finish_general_col(
                j,
                dim,
                kept_rank,
                cols_safe,
                ind_ref,
                w_hat,
                ordinary_weights,
                tau,
                require_full_rank,
                min_e,
                max_e,
                v,
                q_buf,
                qw_buf.as_deref_mut(),
                coeff,
            )? {
                cols_safe = new_cols_safe;
                kept_rank += 1;
            }
        }

        Ok((kept_rank, cols_safe))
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

    /// Normalize `v` by `sqrt(q_sq)` directly into pre-sized slices `q_dst` (and optional `qw_dst`
    /// when weighted and in ordinary range), fusing scaling, weighting, and `in_safe_range` checks
    /// with zero `Vec::push` capacity branches.
    fn write_normalized_col(
        j: usize,
        v: &[f64],
        q_sq: ScaledSq,
        w_hat: Option<&[f64]>,
        cols_safe: bool,
        q_dst: &mut [f64],
        mut qw_dst: Option<&mut [f64]>,
    ) -> Result<bool> {
        let (root_mant, half_exp) = q_sq.sqrt_parts();
        let v_safe = all_in_safe_range_slice(v);
        let fast_div = (-400..=400).contains(&half_exp) && v_safe;

        if fast_div {
            let inv_norm = 1.0 / scale_by_pow2_exp(root_mant, half_exp as i32);
            if inv_norm.is_finite() && inv_norm > 0.0 {
                if let Some(w) = w_hat
                    && let Some(qw_col) = qw_dst.as_deref_mut()
                    && cols_safe
                {
                    let (ok, safe) = with_fma(
                        #[inline(always)]
                        || {
                            let mut finite_ok = true;
                            let mut range_ok = true;
                            for (((&vi, &wi), q_slot), qw_slot) in
                                v.iter().zip(w).zip(q_dst.iter_mut()).zip(qw_col.iter_mut())
                            {
                                let qi = vi * inv_norm;
                                let qwi = wi * qi;
                                finite_ok &= qi.is_finite() & ((qi != 0.0) | (vi == 0.0));
                                range_ok &= in_safe_range(qi) & in_safe_range(qwi);
                                *q_slot = qi;
                                *qw_slot = qwi;
                            }
                            (finite_ok, range_ok)
                        },
                    );
                    if ok {
                        return Ok(safe);
                    }
                } else {
                    let (ok, safe) = with_fma(
                        #[inline(always)]
                        || {
                            let mut finite_ok = true;
                            let mut range_ok = true;
                            for (&vi, q_slot) in v.iter().zip(q_dst.iter_mut()) {
                                let qi = vi * inv_norm;
                                finite_ok &= qi.is_finite() & ((qi != 0.0) | (vi == 0.0));
                                range_ok &= in_safe_range(qi);
                                *q_slot = qi;
                            }
                            (finite_ok, range_ok)
                        },
                    );
                    if ok {
                        return Ok(cols_safe && safe);
                    }
                }
            }
        }

        let mut q_col_safe = cols_safe;
        for (&vi, q_slot) in v.iter().zip(q_dst.iter_mut()) {
            let qi = if vi == 0.0 {
                0.0
            } else {
                let ev = ilog2_floor_pos(vi);
                let q = scale_by_pow2_exp(vi, -ev) / root_mant;
                let net = (i64::from(ev) - half_exp).clamp(-1076, 1024) as i32;
                scale_by_pow2_exp(q, net)
            };
            if !qi.is_finite() || (qi == 0.0 && vi != 0.0) {
                return Err(Self::norm_range_err(j));
            }
            q_col_safe &= in_safe_range(qi);
            *q_slot = qi;
        }

        if let Some(w) = w_hat
            && q_col_safe
            && let Some(qw_col) = qw_dst
        {
            hadamard_mul_into(qw_col, w, q_dst)?;
            q_col_safe &= all_in_safe_range_slice(qw_col);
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
        rel_sq_tol: f64,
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
        let ws_bytes = single_project_workspace_bytes_for(basis_rank, complement_dim, cols_safe)?;

        Ok(Self {
            dim,
            indicator_rank,
            basis_rank,
            basis_cap: basis_rank,
            ws_bytes,
            rel_sq_tol,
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
        rel_sq_tol: f64,
    ) -> Result<Self> {
        Ok(Self {
            dim,
            indicator_rank,
            basis_rank: 0,
            basis_cap: 0,
            ws_bytes: 0,
            rel_sq_tol,
            indicator,
            w_hat,
            ordinary_weights,
            ordinary_q: ordinary_weights,
            q_mat: Mat::try_zeros(dim, 0)?,
            qw_mat: None,
        })
    }

    #[inline]
    pub(super) fn alloc_zero_vec(elems: usize) -> Result<Vec<f64>> {
        let mut buf = Vec::new();
        buf.try_reserve_exact(elems)
            .map_err(|_| Error::AllocationFailed {
                bytes: elems.saturating_mul(size_of::<f64>()),
                align: align_of::<f64>(),
            })?;
        buf.resize(elems, 0.0);
        Ok(buf)
    }
}
