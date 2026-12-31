//! Zero-allocation $O(m \cdot r)$ incremental single-column basis expansion for
//! [`WeightedOrthogonalProjector`] (`with_capacity`, `append_col_in_place`,
//! `append_col_in_place_with_frame`) with unconditional `0`-ULP bit-for-bit parity against batch
//! [`WeightedOrthogonalProjector::build`] and atomic fail-closed validation.

#![forbid(unsafe_code)]

use linearspan_core::{Error, Mat, Result, Workspace, WorkspaceFrame, validate_finite_slice_named};

use crate::ilog2_floor_pos;
use crate::qr_small::validate_tolerance;

use super::{
    DEFAULT_REL_SQ_TOL, IndicatorBackend, IndicatorSubspace, SMALL_MGS_MAX_RANK,
    WeightedOrthogonalProjector, add_ws_bytes, all_in_safe_range_slice, dim_mismatch,
    single_project_workspace_bytes_for,
};

impl WeightedOrthogonalProjector {
    /// Pre-allocate an empty weighted orthogonal complement projector (`basis_rank() == 0`) for
    /// ambient dimension `dim` ($m$), indicator subspace `indicator`, optional strictly positive
    /// weights `weights` ($w_i > 0$), reserved dense basis column capacity `max_basis_cols`, and
    /// optional relative squared-norm collinearity drop threshold `tol` ($\tau \ge 0$, defaulting
    /// to $10^{-18}$).
    ///
    /// Precomputes the centered weight table and 106-bit partition-indicator statistics once and
    /// pre-allocates column-major storage for up to `min(dim - indicator_rank, max_basis_cols)`
    /// orthonormal basis vectors so subsequent [`Self::append_col_in_place`] and
    /// [`Self::append_col_in_place_with_frame`] calls perform strictly `0` heap allocations across
    /// up to `max_basis_cols` accepted columns.
    ///
    /// # Errors
    ///
    /// Returns:
    /// - [`Error::DimensionMismatch`] if `weights` has length `!= dim` or
    ///   `IndicatorSubspace::Partition` has `block_ids.len() != dim`,
    /// - [`Error::NonFiniteInput`] if `weights` or `tol` contains `NaN` or infinite values,
    /// - [`Error::InvalidInput`] if any `weights[i] <= 0.0`, `tol < 0.0`, any
    ///   `block_ids[i] >= num_blocks`, or `dim * min(dim, max_basis_cols)` byte size overflows
    ///   `usize`,
    /// - [`Error::AllocationFailed`] if buffer allocation fails.
    pub fn with_capacity(
        dim: usize,
        indicator: IndicatorSubspace<'_>,
        weights: Option<&[f64]>,
        max_basis_cols: usize,
        tol: Option<f64>,
    ) -> Result<Self> {
        let context = "WeightedOrthogonalProjector::with_capacity";
        if let IndicatorSubspace::Partition { block_ids, .. } = indicator
            && block_ids.len() != dim
        {
            return Err(dim_mismatch(
                &format!("{context} block_ids length"),
                dim,
                block_ids.len(),
            ));
        }
        if let Some(w) = weights
            && w.len() != dim
        {
            return Err(dim_mismatch(
                &format!("{context} weights length"),
                dim,
                w.len(),
            ));
        }

        let bounded_cols = dim.min(max_basis_cols);
        dim.checked_mul(bounded_cols)
            .and_then(|elems| elems.checked_mul(size_of::<f64>()))
            .ok_or_else(|| Error::InvalidInput {
                detail: format!(
                    "{context}: basis storage byte count overflows usize (dim = {dim}, max_basis_cols = {max_basis_cols})"
                ),
            })?;

        if let IndicatorSubspace::Partition {
            block_ids,
            num_blocks,
        } = indicator
        {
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
        let tau = match tol {
            Some(t) => {
                validate_tolerance("tol", t)?;
                t
            }
            None => DEFAULT_REL_SQ_TOL,
        };

        if dim == 0 {
            return Ok(Self {
                dim: 0,
                indicator_rank: 0,
                basis_rank: 0,
                basis_cap: max_basis_cols,
                ws_bytes: 0,
                rel_sq_tol: tau,
                indicator: IndicatorBackend::Empty,
                w_hat: None,
                ordinary_weights: true,
                ordinary_q: true,
                q_mat: Mat::try_zeros(0, 0)?,
                qw_mat: None,
            });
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
        let phys_cap = if tau >= 1.0 {
            0
        } else {
            avail.min(max_basis_cols)
        };
        let q_mat = Mat::try_zeros(dim, phys_cap)?;
        let qw_mat = if w_hat.is_some() && ordinary_weights && phys_cap > 0 {
            Some(Mat::try_zeros(dim, phys_cap)?)
        } else {
            None
        };

        Ok(Self {
            dim,
            indicator_rank,
            basis_rank: 0,
            basis_cap: max_basis_cols,
            ws_bytes: 0,
            rel_sq_tol: tau,
            indicator: ind_backend,
            w_hat,
            ordinary_weights,
            ordinary_q: ordinary_weights,
            q_mat,
            qw_mat,
        })
    }

    /// Orthogonalize a single candidate column `col` (length `dim`) against
    /// $\mathcal{E} + \operatorname{span}(Q)$ in $O(m \cdot r)$ time and append it to the active
    /// $W$-orthonormal basis if its post-projection squared weighted norm exceeds the collinearity
    /// threshold, performing strictly `0` heap allocations once `ws` holds at least
    /// [`Self::append_col_workspace_bytes`]`(self.dim(), self.capacity_cols())` bytes.
    ///
    /// Returns `Ok(true)` if `col` was accepted (`self.basis_rank()` increments by `1`), or
    /// `Ok(false)` if `col` was rejected as zero, collinear with $\mathcal{E} + \operatorname{span}(Q)$,
    /// or `self.complement_dim() == 0`.
    ///
    /// Calling `with_capacity(dim, indicator, weights, k, tol)` followed by `k` sequential calls to
    /// `append_col_in_place` on `col_0, ..., col_{k-1}` is guaranteed `0`-ULP bit-identical to
    /// [`Self::build`]`(dim, indicator, weights, [col_0, ..., col_{k-1}], tol)`.
    ///
    /// # Errors
    ///
    /// Returns:
    /// - [`Error::DimensionMismatch`] if `col.len() != self.dim()`,
    /// - [`Error::NonFiniteInput`] if `col` contains `NaN` or infinite values,
    /// - [`Error::InvalidInput`] if `self.basis_rank() >= self.capacity_cols()` (reserved basis
    ///   capacity exhausted),
    /// - [`Error::AllocationFailed`] if `ws` cannot reserve the required scratch space,
    /// - [`Error::NumericalInstability`] if normalization overflows or underflows representable `f64`.
    ///
    /// Every error leaves `self` 100% atomically untouched.
    pub fn append_col_in_place(&mut self, col: &[f64], ws: &mut Workspace) -> Result<bool> {
        let col_safe = self.validate_append_col(col)?;
        if self.dim == 0 || self.complement_dim() == 0 || self.rel_sq_tol >= 1.0 {
            return Ok(false);
        }
        let needed = Self::step_append_workspace_bytes(self.dim, self.basis_rank)?;
        let frame = ws.try_scope(needed)?;
        self.append_col_validated_with_frame(col, col_safe, frame)
    }

    /// Orthogonalize and conditionally append `col` in $O(m \cdot r)$ time using a pre-sized
    /// [`WorkspaceFrame`] (`frame.reborrow()`) with strictly `0` heap allocations.
    ///
    /// Shares the exact `0`-ULP semantics and atomic error guarantees of
    /// [`Self::append_col_in_place`]; fails closed with [`Error::AllocationFailed`] without
    /// mutating `self` if `frame.remaining_bytes()` is insufficient.
    ///
    /// # Errors
    ///
    /// Returns all errors of [`Self::append_col_in_place`], including [`Error::AllocationFailed`]
    /// if `frame` lacks sufficient remaining capacity.
    pub fn append_col_in_place_with_frame(
        &mut self,
        col: &[f64],
        frame: WorkspaceFrame<'_>,
    ) -> Result<bool> {
        let col_safe = self.validate_append_col(col)?;
        if self.dim == 0 || self.complement_dim() == 0 || self.rel_sq_tol >= 1.0 {
            return Ok(false);
        }
        self.append_col_validated_with_frame(col, col_safe, frame)
    }

    #[inline]
    fn step_append_workspace_bytes(dim: usize, basis_rank: usize) -> Result<usize> {
        let v_bytes = Workspace::bytes_for::<f64>(dim)?;
        if basis_rank <= SMALL_MGS_MAX_RANK {
            Ok(v_bytes)
        } else {
            add_ws_bytes(v_bytes, Workspace::bytes_for::<f64>(basis_rank)?)
        }
    }

    fn validate_append_col(&self, col: &[f64]) -> Result<bool> {
        if col.len() != self.dim {
            return Err(dim_mismatch(
                "WeightedOrthogonalProjector::append_col_in_place col length",
                self.dim,
                col.len(),
            ));
        }
        let col_safe = all_in_safe_range_slice(col);
        if !col_safe {
            validate_finite_slice_named("col", col)?;
        }
        if self.basis_rank >= self.basis_cap {
            return Err(Error::InvalidInput {
                detail: format!(
                    "WeightedOrthogonalProjector::append_col_in_place capacity exhausted (basis_rank = {}, capacity_cols = {})",
                    self.basis_rank, self.basis_cap
                ),
            });
        }
        Ok(col_safe)
    }

    fn append_col_validated_with_frame(
        &mut self,
        col: &[f64],
        col_safe: bool,
        frame: WorkspaceFrame<'_>,
    ) -> Result<bool> {
        let dim = self.dim;
        let kept_rank = self.basis_rank;
        let (v, frame) = frame.try_alloc::<f64>(dim)?;
        let mut coeff_stack = [0.0_f64; SMALL_MGS_MAX_RANK];
        let coeff: &mut [f64] = if kept_rank <= SMALL_MGS_MAX_RANK {
            &mut coeff_stack[..kept_rank]
        } else {
            frame.try_alloc::<f64>(kept_rank)?.0
        };

        let ind_ref = self.indicator.as_ref();
        let w_hat = self.w_hat.as_deref();
        let cols_safe = self.ordinary_q;
        let Some(q_buf) = self.q_mat.try_as_col_major_slice_mut() else {
            return Err(Error::InvalidInput {
                detail: "WeightedOrthogonalProjector internal basis storage must be column-major"
                    .to_owned(),
            });
        };
        let qw_buf = self
            .qw_mat
            .as_mut()
            .and_then(Mat::try_as_col_major_slice_mut);

        let accepted = if self.ordinary_weights && col_safe {
            let (orig_hint, tilde_hint) = ind_ref.project_1col_build_from_to(w_hat, col, v);
            Self::finish_step_b_ordinary_col(
                kept_rank,
                dim,
                kept_rank,
                cols_safe,
                ind_ref,
                w_hat,
                self.rel_sq_tol,
                false,
                orig_hint,
                tilde_hint,
                v,
                q_buf,
                qw_buf,
                coeff,
            )?
        } else {
            let mut min_e = i32::MAX;
            let mut max_e = i32::MIN;
            for (slot, &x) in v.iter_mut().zip(col) {
                *slot = x;
                if x != 0.0 {
                    let e = ilog2_floor_pos(x);
                    min_e = min_e.min(e);
                    max_e = max_e.max(e);
                }
            }
            Self::finish_general_col(
                kept_rank,
                dim,
                kept_rank,
                cols_safe,
                ind_ref,
                w_hat,
                self.ordinary_weights,
                self.rel_sq_tol,
                false,
                min_e,
                max_e,
                v,
                q_buf,
                qw_buf,
                coeff,
            )?
        };

        if let Some(new_cols_safe) = accepted {
            let new_rank = kept_rank + 1;
            let new_complement_dim = dim - (self.indicator_rank + new_rank);
            let new_ws_bytes =
                single_project_workspace_bytes_for(new_rank, new_complement_dim, new_cols_safe)?;
            self.basis_rank = new_rank;
            self.ordinary_q = new_cols_safe;
            self.ws_bytes = new_ws_bytes;
            Ok(true)
        } else {
            Ok(false)
        }
    }
}
