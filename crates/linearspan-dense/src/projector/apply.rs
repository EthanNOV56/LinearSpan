//! Single-vector (`project`, `project_in_place`, `project_in_place_with_frame`) and multi-RHS
//! (`project_mat`, `project_mat_into`, `project_mat_into_with_frame`, `project_mat_in_place`,
//! `project_mat_in_place_with_frame`) evaluation shared across [`WeightedOrthogonalProjector`] and
//! [`WeightedOrthogonalProjectorView`] via [`ProjectorRef`], with hoisted single-`with_fma`
//! small-$r$ ($r \le 8$) apply, zero-packing L1d-blocked `with_fma` panel kernels ($r \le 32$),
//! Kahan-Parlett adaptive re-orthogonalization, and zero-allocation extreme-scale fallback.

#![forbid(unsafe_code)]

use linearspan_blas::{
    blas1::with_fma,
    blas2::gemv_panel_into,
    blas3::{gemm_into_with_frame, gemm_workspace_bytes},
};
use linearspan_core::{
    Col, Error, Mat, MatMut, MatRef, Par, Result, Workspace, WorkspaceFrame,
    exact::scaled_triple_sum, validate_finite_mat_named, validate_finite_slice_named,
};

use super::{
    DIRECT_PANEL_MAX_RANK, PANEL_ROW_BLK, ProjectorRef, SMALL_MGS_MAX_RANK,
    WeightedOrthogonalProjector, WeightedOrthogonalProjectorView, all_in_safe_range_mat,
    all_in_safe_range_slice, check_mat_bytes, dim_mismatch, mgs_pass_const,
    needs_kahan_parlett_pass2, sub_scaled_prod,
};

#[derive(Clone, Copy)]
enum SmallApplyStatus {
    OutOfRange,
    Finite,
    NeedFiniteCheck,
    Overflow,
}

#[inline(never)]
fn mgs_pass_small_apply_fma(
    r: usize,
    qw_flat: &[f64],
    q_flat: &[f64],
    dim: usize,
    y: &mut [f64],
) -> (f64, bool, bool) {
    #[inline(always)]
    fn pass<const L: usize>(qw: &[f64], q: &[f64], dim: usize, y: &mut [f64]) -> (f64, bool, bool) {
        let (c, c_ok, y_ok) = mgs_pass_const::<L, false>(qw, q, dim, y);
        (sq_norm_short(&c), c_ok, y_ok)
    }
    with_fma(
        #[inline(always)]
        || match r {
            1 => pass::<1>(qw_flat, q_flat, dim, y),
            2 => pass::<2>(qw_flat, q_flat, dim, y),
            3 => pass::<3>(qw_flat, q_flat, dim, y),
            4 => pass::<4>(qw_flat, q_flat, dim, y),
            5 => pass::<5>(qw_flat, q_flat, dim, y),
            6 => pass::<6>(qw_flat, q_flat, dim, y),
            7 => pass::<7>(qw_flat, q_flat, dim, y),
            8 => pass::<8>(qw_flat, q_flat, dim, y),
            _ => (0.0, false, false),
        },
    )
}

impl ProjectorRef<'_> {
    pub(super) fn project(&self, y: &[f64]) -> Result<Col<f64>> {
        let m = self.dim;
        if y.len() != m {
            return Err(dim_mismatch(
                "WeightedOrthogonalProjector::project y length",
                m,
                y.len(),
            ));
        }
        let y_safe = all_in_safe_range_slice(y);
        if !y_safe {
            validate_finite_slice_named("y", y)?;
        }
        let mut out = Col::<f64>::try_zeros(m)?;
        out.as_mut_slice().copy_from_slice(y);
        let mut ws = Workspace::with_capacity_bytes(self.ws_bytes)?;
        self.project_validated_in_place_with_frame(out.as_mut_slice(), y_safe, ws.scope())?;
        Ok(out)
    }

    pub(super) fn project_in_place(&self, y: &mut [f64], ws: &mut Workspace) -> Result<()> {
        if self.ws_bytes == 0 {
            return self.project_in_place_with_frame(y, ws.scope());
        }
        let m = self.dim;
        if y.len() != m {
            return Err(dim_mismatch(
                "WeightedOrthogonalProjector::project_in_place y length",
                m,
                y.len(),
            ));
        }
        let y_safe = all_in_safe_range_slice(y);
        if !y_safe {
            validate_finite_slice_named("y", y)?;
        }
        let frame = ws.try_scope(self.ws_bytes)?;
        self.project_validated_in_place_with_frame(y, y_safe, frame)
    }

    pub(super) fn project_in_place_with_frame(
        &self,
        y: &mut [f64],
        frame: WorkspaceFrame<'_>,
    ) -> Result<()> {
        let m = self.dim;
        if y.len() != m {
            return Err(dim_mismatch(
                "WeightedOrthogonalProjector::project_in_place y length",
                m,
                y.len(),
            ));
        }
        if m == 0 {
            return Ok(());
        }
        if self.complement_dim() == 0 {
            if !all_in_safe_range_slice(y) {
                validate_finite_slice_named("y", y)?;
            }
            y.fill(0.0);
            return Ok(());
        }
        if self.ordinary_q && self.basis_rank <= SMALL_MGS_MAX_RANK {
            match self.project_slice_small_rank(y) {
                SmallApplyStatus::Finite => return Ok(()),
                SmallApplyStatus::NeedFiniteCheck => return Self::check_finite_slice(y),
                SmallApplyStatus::Overflow => {
                    return Err(Error::NumericalInstability {
                        detail:
                            "WeightedOrthogonalProjector projection overflowed finite f64 range"
                                .to_owned(),
                    });
                }
                SmallApplyStatus::OutOfRange => {
                    validate_finite_slice_named("y", y)?;
                    return self.project_slice_extreme(y);
                }
            }
        }
        let y_safe = all_in_safe_range_slice(y);
        if !y_safe {
            validate_finite_slice_named("y", y)?;
        }
        self.project_validated_in_place_with_frame(y, y_safe, frame)
    }

    fn project_validated_in_place_with_frame(
        &self,
        y: &mut [f64],
        y_safe: bool,
        frame: WorkspaceFrame<'_>,
    ) -> Result<()> {
        let m = self.dim;
        if m == 0 {
            return Ok(());
        }
        if self.complement_dim() == 0 {
            y.fill(0.0);
            return Ok(());
        }
        let r = self.basis_rank;
        if r == 0 {
            if self.ordinary_weights && y_safe {
                let sq = self.indicator.apply_slice_fast_with_norm(self.w_hat, y);
                if sq.is_finite() {
                    return Ok(());
                }
                return Self::check_finite_slice(y);
            }
            self.indicator
                .apply_slice(self.w_hat, self.ordinary_weights, y)?;
            return Self::check_finite_slice(y);
        }

        if self.ordinary_q && y_safe {
            if r <= SMALL_MGS_MAX_RANK {
                return match self.project_slice_small_rank(y) {
                    SmallApplyStatus::Finite => Ok(()),
                    SmallApplyStatus::NeedFiniteCheck => Self::check_finite_slice(y),
                    SmallApplyStatus::Overflow => Err(Error::NumericalInstability {
                        detail:
                            "WeightedOrthogonalProjector projection overflowed finite f64 range"
                                .to_owned(),
                    }),
                    SmallApplyStatus::OutOfRange => self.project_slice_extreme(y),
                };
            }
            let (coeff, _) = frame.try_alloc::<f64>(r)?;
            return self.project_slice_ordinary_with_coeff(y, coeff);
        }

        self.project_slice_extreme(y)
    }

    /// Small-rank fast path for `basis_rank <= 8` (`0` workspace bytes):
    /// performs range check (without mutating `y` on failure) + Step-A indicator projection +
    /// Pass-1 `Q_W^T y` / `y -= Q c_1` + Kahan-Parlett check + conditional Pass-2 + polish.
    #[inline(never)]
    fn project_slice_small_rank(&self, y: &mut [f64]) -> SmallApplyStatus {
        if !all_in_safe_range_slice(y) {
            return SmallApplyStatus::OutOfRange;
        }
        let tilde_sq = self.indicator.apply_slice_fast_with_norm(self.w_hat, y);
        let r = self.basis_rank;
        if r == 0 {
            return if tilde_sq.is_finite() {
                SmallApplyStatus::Finite
            } else {
                SmallApplyStatus::NeedFiniteCheck
            };
        }
        if !(1..=SMALL_MGS_MAX_RANK).contains(&r) {
            return SmallApplyStatus::OutOfRange;
        }
        let q_flat = self.q_flat;
        let qw_flat = self.qw_flat.unwrap_or(q_flat);
        let dim = self.dim;
        let (c1_sq, c1_ok, y1_ok) = mgs_pass_small_apply_fma(r, qw_flat, q_flat, dim, y);
        if !c1_ok || !y1_ok {
            return SmallApplyStatus::Overflow;
        }
        let col_zero = tilde_sq == 0.0 && c1_sq == 0.0 && y.iter().all(|&v| v == 0.0);
        if !needs_kahan_parlett_pass2(c1_sq, tilde_sq, col_zero) {
            return SmallApplyStatus::Finite;
        }
        let (_, c2_ok, y2_ok) = mgs_pass_small_apply_fma(r, qw_flat, q_flat, dim, y);
        if !c2_ok || !y2_ok {
            return SmallApplyStatus::Overflow;
        }
        let sq2 = self.indicator.apply_slice_fast_with_norm(self.w_hat, y);
        if sq2.is_finite() {
            SmallApplyStatus::Finite
        } else {
            SmallApplyStatus::NeedFiniteCheck
        }
    }

    fn project_slice_ordinary_with_coeff(&self, y: &mut [f64], coeff: &mut [f64]) -> Result<()> {
        let m = self.dim;
        let r = self.basis_rank;
        let q_ref = MatRef::from_col_major_slice(self.q_flat, m, r)?;
        let qw_ref = MatRef::from_col_major_slice(self.qw_flat.unwrap_or(self.q_flat), m, r)?;
        let tilde_sq = self.indicator.apply_slice_fast_with_norm(self.w_hat, y);
        gemv_panel_into(0.0, coeff, 1.0, qw_ref.transpose(), y)?;
        gemv_panel_into(1.0, y, -1.0, q_ref, coeff)?;

        let c1_sq = sq_norm_short(coeff);
        let col_zero = tilde_sq == 0.0 && c1_sq == 0.0 && y.iter().all(|&v| v == 0.0);
        if needs_kahan_parlett_pass2(c1_sq, tilde_sq, col_zero) {
            gemv_panel_into(0.0, coeff, 1.0, qw_ref.transpose(), y)?;
            gemv_panel_into(1.0, y, -1.0, q_ref, coeff)?;
            let _ = self.indicator.apply_slice_fast_with_norm(self.w_hat, y);
        }
        Self::check_finite_slice(y)
    }

    #[cold]
    fn project_slice_extreme(&self, y: &mut [f64]) -> Result<()> {
        let m = self.dim;
        let r = self.basis_rank;
        let q_flat = self.q_flat;
        self.indicator
            .apply_slice(self.w_hat, self.ordinary_weights, y)?;
        for _pass in 0..2 {
            for l in 0..r {
                let q_l = &q_flat[l * m..(l + 1) * m];
                let (am, ae) = scaled_triple_sum(
                    (0..m).map(|i| [self.w_hat.map_or(1.0, |w| w[i]), q_l[i], y[i]]),
                )?;
                if am != 0.0 {
                    for (yi, &qi) in y.iter_mut().zip(q_l.iter()) {
                        *yi = sub_scaled_prod(*yi, am, ae, qi)?;
                    }
                }
            }
        }
        Self::check_finite_slice(y)
    }

    #[inline]
    fn check_finite_slice(y: &[f64]) -> Result<()> {
        let ok = with_fma(
            #[inline(always)]
            || y.iter().fold(true, |acc, v| acc & v.is_finite()),
        );
        if ok {
            Ok(())
        } else {
            Err(Error::NumericalInstability {
                detail: "WeightedOrthogonalProjector projection overflowed finite f64 range"
                    .to_owned(),
            })
        }
    }

    pub(super) fn project_mat(&self, y: MatRef<'_, f64>) -> Result<Mat<f64>> {
        let m = self.dim;
        if y.nrows() != m {
            return Err(dim_mismatch(
                "WeightedOrthogonalProjector::project_mat y rows",
                m,
                y.nrows(),
            ));
        }
        check_mat_bytes("WeightedOrthogonalProjector::project_mat y", y)?;
        let y_safe = all_in_safe_range_mat(y);
        if !y_safe {
            validate_finite_mat_named("y", y)?;
        }
        let ncols = y.ncols();
        let mut out = Mat::<f64>::try_zeros(m, ncols)?;
        let mut ws = Workspace::with_capacity_bytes(self.project_mat_workspace_bytes(ncols)?)?;
        self.project_mat_validated_into_with_frame(y, y_safe, out.as_mut(), ws.scope())?;
        Ok(out)
    }

    pub(super) fn project_mat_into(
        &self,
        y: MatRef<'_, f64>,
        out: MatMut<'_, f64>,
        ws: &mut Workspace,
    ) -> Result<()> {
        let y_safe = self.validate_project_mat_args(y, out.as_ref())?;
        let needed = self.project_mat_workspace_bytes(y.ncols())?;
        let frame = ws.try_scope(needed)?;
        self.project_mat_validated_into_with_frame(y, y_safe, out, frame)
    }

    pub(super) fn project_mat_into_with_frame(
        &self,
        y: MatRef<'_, f64>,
        out: MatMut<'_, f64>,
        frame: WorkspaceFrame<'_>,
    ) -> Result<()> {
        let y_safe = self.validate_project_mat_args(y, out.as_ref())?;
        self.project_mat_validated_into_with_frame(y, y_safe, out, frame)
    }

    pub(super) fn project_mat_in_place(
        &self,
        y_inout: MatMut<'_, f64>,
        ws: &mut Workspace,
    ) -> Result<()> {
        let y_safe = self.validate_project_mat_in_place_args(y_inout.as_ref())?;
        let needed = self.project_mat_workspace_bytes(y_inout.ncols())?;
        let frame = ws.try_scope(needed)?;
        self.project_mat_validated_in_place_with_frame(y_inout, y_safe, frame)
    }

    pub(super) fn project_mat_in_place_with_frame(
        &self,
        y_inout: MatMut<'_, f64>,
        frame: WorkspaceFrame<'_>,
    ) -> Result<()> {
        let y_safe = self.validate_project_mat_in_place_args(y_inout.as_ref())?;
        let needed = self.project_mat_workspace_bytes(y_inout.ncols())?;
        if frame.remaining_bytes() < needed {
            return Err(Error::AllocationFailed {
                bytes: needed,
                align: 64,
            });
        }
        self.project_mat_validated_in_place_with_frame(y_inout, y_safe, frame)
    }

    fn validate_project_mat_args(&self, y: MatRef<'_, f64>, out: MatRef<'_, f64>) -> Result<bool> {
        let m = self.dim;
        let ncols = y.ncols();
        if y.nrows() != m {
            return Err(dim_mismatch(
                "WeightedOrthogonalProjector::project_mat_into y rows",
                m,
                y.nrows(),
            ));
        }
        if out.nrows() != m {
            return Err(dim_mismatch(
                "WeightedOrthogonalProjector::project_mat_into out rows",
                m,
                out.nrows(),
            ));
        }
        if out.ncols() != ncols {
            return Err(dim_mismatch(
                "WeightedOrthogonalProjector::project_mat_into out cols",
                ncols,
                out.ncols(),
            ));
        }
        check_mat_bytes("WeightedOrthogonalProjector::project_mat_into y", y)?;
        let y_safe = all_in_safe_range_mat(y);
        if !y_safe {
            validate_finite_mat_named("y", y)?;
        }
        Ok(y_safe)
    }

    fn validate_project_mat_in_place_args(&self, y_inout: MatRef<'_, f64>) -> Result<bool> {
        let m = self.dim;
        if y_inout.nrows() != m {
            return Err(dim_mismatch(
                "WeightedOrthogonalProjector::project_mat_in_place y_inout rows",
                m,
                y_inout.nrows(),
            ));
        }
        check_mat_bytes(
            "WeightedOrthogonalProjector::project_mat_in_place y_inout",
            y_inout,
        )?;
        let y_safe = all_in_safe_range_mat(y_inout);
        if !y_safe {
            validate_finite_mat_named("y_inout", y_inout)?;
        }
        Ok(y_safe)
    }

    fn project_mat_validated_into_with_frame(
        &self,
        y: MatRef<'_, f64>,
        y_safe: bool,
        mut out: MatMut<'_, f64>,
        frame: WorkspaceFrame<'_>,
    ) -> Result<()> {
        let m = self.dim;
        let ncols = y.ncols();
        if m == 0 || ncols == 0 {
            return Ok(());
        }
        if self.complement_dim() == 0 {
            out.fill(0.0);
            return Ok(());
        }

        let r = self.basis_rank;
        if r == 0 && self.ordinary_weights && y_safe {
            self.indicator
                .project_mat_ordinary_into(self.w_hat, y, out.reborrow_mut(), None)?;
            return Self::check_finite_mat(out.as_ref(), "project_mat_into");
        }

        if r > 0 && self.ordinary_q && y_safe {
            let use_direct = r <= DIRECT_PANEL_MAX_RANK && out.is_col_major();
            let scratch_elems = r
                .checked_add(1)
                .and_then(|rp| rp.checked_mul(ncols))
                .ok_or(Error::AllocationFailed {
                    bytes: usize::MAX,
                    align: 64,
                })?;
            let (scratch, gf) = frame.try_alloc::<f64>(scratch_elems)?;
            // Non-destructive capacity check BEFORE Step A mutates `out`.
            if !use_direct {
                let gemm_need = gemm_workspace_bytes(r, ncols, m, Par::Seq)?
                    .max(gemm_workspace_bytes(m, ncols, r, Par::Seq)?);
                if gf.remaining_bytes() < gemm_need {
                    return Err(Error::AllocationFailed {
                        bytes: gemm_need,
                        align: 64,
                    });
                }
            }
            let (tilde_sq, coeff_buf) = scratch.split_at_mut(ncols);

            // Step A: 4-column AVX2 `two_sum` block projection `y -> out` + `tilde_sq` norms.
            self.indicator.project_mat_ordinary_into(
                self.w_hat,
                y,
                out.reborrow_mut(),
                Some(tilde_sq),
            )?;

            return self.project_mat_q_in_place_with_coeff(
                use_direct,
                &mut out,
                tilde_sq,
                coeff_buf,
                gf,
                "project_mat_into",
            );
        }

        // Extreme-scale fallback: project column-by-column using zero heap allocations.
        self.project_mat_extreme_fallback(y, out)
    }

    fn project_mat_validated_in_place_with_frame(
        &self,
        mut y_inout: MatMut<'_, f64>,
        y_safe: bool,
        frame: WorkspaceFrame<'_>,
    ) -> Result<()> {
        let m = self.dim;
        let ncols = y_inout.ncols();
        if m == 0 || ncols == 0 {
            return Ok(());
        }
        if self.complement_dim() == 0 {
            y_inout.fill(0.0);
            return Ok(());
        }

        let r = self.basis_rank;
        if r == 0 && self.ordinary_weights && y_safe {
            self.indicator
                .project_mat_ordinary_in_place(self.w_hat, y_inout.reborrow_mut(), None);
            return Self::check_finite_mat(y_inout.as_ref(), "project_mat_in_place");
        }

        if r > 0 && self.ordinary_q && y_safe {
            let use_direct = r <= DIRECT_PANEL_MAX_RANK && y_inout.is_col_major();
            let scratch_elems = r
                .checked_add(1)
                .and_then(|rp| rp.checked_mul(ncols))
                .ok_or(Error::AllocationFailed {
                    bytes: usize::MAX,
                    align: 64,
                })?;
            let (scratch, gf) = frame.try_alloc::<f64>(scratch_elems)?;
            if !use_direct {
                let gemm_need = gemm_workspace_bytes(r, ncols, m, Par::Seq)?
                    .max(gemm_workspace_bytes(m, ncols, r, Par::Seq)?);
                if gf.remaining_bytes() < gemm_need {
                    return Err(Error::AllocationFailed {
                        bytes: gemm_need,
                        align: 64,
                    });
                }
            }
            let (tilde_sq, coeff_buf) = scratch.split_at_mut(ncols);

            // Step A: in-place 4-column AVX2 `two_sum` block projection + `tilde_sq` norms.
            self.indicator.project_mat_ordinary_in_place(
                self.w_hat,
                y_inout.reborrow_mut(),
                Some(tilde_sq),
            );

            return self.project_mat_q_in_place_with_coeff(
                use_direct,
                &mut y_inout,
                tilde_sq,
                coeff_buf,
                gf,
                "project_mat_in_place",
            );
        }

        // Extreme-scale fallback: project column-by-column in place using zero heap allocations.
        self.project_mat_extreme_in_place(y_inout, "project_mat_in_place")
    }

    fn project_mat_q_in_place_with_coeff(
        &self,
        use_direct: bool,
        out: &mut MatMut<'_, f64>,
        tilde_sq: &mut [f64],
        coeff_buf: &mut [f64],
        mut gf: WorkspaceFrame<'_>,
        op: &'static str,
    ) -> Result<()> {
        let m = self.dim;
        let r = self.basis_rank;
        let ncols = out.ncols();

        // Step B Pass 1: C_1 = Q_W^T * out, out -= Q * C_1.
        let mut pass1_finite =
            self.apply_q_panel_pass(use_direct, out, coeff_buf, gf.reborrow())?;

        // Kahan-Parlett per-column cancellation check (`||c_1||_2^2 > 0.25 ||tilde_y||_W^2`).
        let mut cancel_count = 0_usize;
        for (c, tsq_slot) in tilde_sq.iter_mut().enumerate() {
            let tsq = *tsq_slot;
            let c_slice = &coeff_buf[c * r..(c + 1) * r];
            let c1_sq = sq_norm_short(c_slice);
            let col_zero = tsq == 0.0 && c1_sq == 0.0 && Self::is_col_zero(out.as_ref(), c);
            if needs_kahan_parlett_pass2(c1_sq, tsq, col_zero) {
                *tsq_slot = -1.0; // tag column `c` for Pass-2 re-orthogonalization
                cancel_count += 1;
            }
        }

        if cancel_count > 0 {
            if !out.is_col_major()
                || (ncols >= 8 && cancel_count * 2 >= ncols)
                || cancel_count == ncols
            {
                let _ = self.apply_q_panel_pass(use_direct, out, coeff_buf, gf.reborrow())?;
                self.indicator.apply_mat_strided_ordinary(self.w_hat, out);
                pass1_finite = false;
            } else {
                let q_ref = MatRef::from_col_major_slice(self.q_flat, m, r)?;
                let qw_ref =
                    MatRef::from_col_major_slice(self.qw_flat.unwrap_or(self.q_flat), m, r)?;
                let c_tmp = &mut coeff_buf[..r];
                for (c, &tag) in tilde_sq.iter().enumerate() {
                    if tag < 0.0
                        && let Some(col) = out.reborrow_mut().col_slice_mut(0, c, m)
                    {
                        gemv_panel_into(0.0, c_tmp, 1.0, qw_ref.transpose(), col)?;
                        gemv_panel_into(1.0, col, -1.0, q_ref, c_tmp)?;
                        let _ = self.indicator.apply_slice_fast_with_norm(self.w_hat, col);
                        pass1_finite &= with_fma(
                            #[inline(always)]
                            || col.iter().fold(true, |ok, v| ok & v.is_finite()),
                        );
                    }
                }
            }
        }

        if use_direct && pass1_finite {
            return Ok(());
        }
        Self::check_finite_mat(out.as_ref(), op)
    }

    fn apply_q_panel_pass(
        &self,
        use_direct: bool,
        out: &mut MatMut<'_, f64>,
        coeff_buf: &mut [f64],
        mut gf: WorkspaceFrame<'_>,
    ) -> Result<bool> {
        let m = self.dim;
        let r = self.basis_rank;
        let ncols = out.ncols();
        if use_direct {
            let q_flat = self.q_flat;
            let qw_flat = self.qw_flat.unwrap_or(q_flat);
            panel_qwt_mul_col_major(qw_flat, m, r, out.as_ref(), coeff_buf);
            let finite = panel_sub_q_mul_col_major(q_flat, m, r, coeff_buf, out);
            return Ok(finite);
        }

        let q_ref = MatRef::from_col_major_slice(self.q_flat, m, r)?;
        let qw_ref = MatRef::from_col_major_slice(self.qw_flat.unwrap_or(self.q_flat), m, r)?;
        let mut coeff_mat = MatMut::from_col_major_slice_mut(coeff_buf, r, ncols)?;
        gemm_into_with_frame(
            0.0,
            coeff_mat.reborrow_mut(),
            1.0,
            qw_ref.transpose(),
            out.as_ref(),
            Par::Seq,
            gf.reborrow(),
        )?;
        gemm_into_with_frame(
            1.0,
            out.reborrow_mut(),
            -1.0,
            q_ref,
            coeff_mat.as_ref(),
            Par::Seq,
            gf.reborrow(),
        )?;
        Ok(false)
    }

    #[cold]
    fn is_col_zero(out: MatRef<'_, f64>, col: usize) -> bool {
        let m = out.nrows();
        if let Some((data, cs)) = out.try_strided_col_major() {
            return data[col * cs..col * cs + m].iter().all(|&v| v == 0.0);
        }
        (0..m).all(|i| out[(i, col)] == 0.0)
    }

    #[cold]
    fn project_mat_extreme_fallback(
        &self,
        y: MatRef<'_, f64>,
        mut out: MatMut<'_, f64>,
    ) -> Result<()> {
        out.copy_from(y)?;
        self.project_mat_extreme_in_place(out, "project_mat_into")
    }

    #[cold]
    fn project_mat_extreme_in_place(
        &self,
        mut out: MatMut<'_, f64>,
        op: &'static str,
    ) -> Result<()> {
        let m = self.dim;
        let ncols = out.ncols();
        if out.is_col_major() {
            for j in 0..ncols {
                if let Some(col) = out.reborrow_mut().col_slice_mut(0, j, m) {
                    self.project_slice_extreme(col)?;
                }
            }
            return Ok(());
        }
        let r = self.basis_rank;
        let q_flat = self.q_flat;
        for j in 0..ncols {
            self.indicator
                .apply_mat_col_extreme(self.w_hat, &mut out, j)?;
            for _pass in 0..2 {
                for l in 0..r {
                    let q_l = &q_flat[l * m..(l + 1) * m];
                    let (am, ae) = scaled_triple_sum(
                        (0..m).map(|i| [self.w_hat.map_or(1.0, |w| w[i]), q_l[i], out[(i, j)]]),
                    )?;
                    if am != 0.0 {
                        for (i, &qi) in q_l.iter().enumerate() {
                            out[(i, j)] = sub_scaled_prod(out[(i, j)], am, ae, qi)?;
                        }
                    }
                }
            }
        }
        Self::check_finite_mat(out.as_ref(), op)
    }

    #[inline]
    fn check_finite_mat(out: MatRef<'_, f64>, op: &'static str) -> Result<()> {
        validate_finite_mat_named("out", out).map_err(|_| Error::NumericalInstability {
            detail: format!("WeightedOrthogonalProjector::{op} overflowed finite f64 range"),
        })
    }
}

impl WeightedOrthogonalProjector {
    /// Project `y` onto the $W$-orthogonal complement $(\mathcal{E} + \operatorname{span}(X))^{\perp_W}$,
    /// returning a newly allocated 64-byte aligned [`Col<f64>`].
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`] if `y.len() != self.dim()`,
    /// [`Error::NonFiniteInput`] if `y` contains `NaN` or infinite values, or
    /// [`Error::AllocationFailed`] / [`Error::NumericalInstability`] on allocation or numerical
    /// range failure.
    pub fn project(&self, y: &[f64]) -> Result<Col<f64>> {
        self.as_projector_ref().project(y)
    }

    /// Project `y` **in place** onto $(\mathcal{E} + \operatorname{span}(X))^{\perp_W}$ in
    /// $O(m r)$ time, performing strictly `0` heap allocations once `ws` holds at least
    /// [`Self::workspace_bytes`] bytes (`0` bytes when `basis_rank <= 8`).
    ///
    /// Validates length, finiteness, and workspace capacity before mutating `y`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`] if `y.len() != self.dim()`,
    /// [`Error::NonFiniteInput`] if `y` contains `NaN` or infinite values,
    /// [`Error::AllocationFailed`] if `ws` cannot reserve [`Self::workspace_bytes`] bytes, or
    /// [`Error::NumericalInstability`] if the projected output overflows finite `f64`.
    pub fn project_in_place(&self, y: &mut [f64], ws: &mut Workspace) -> Result<()> {
        self.as_projector_ref().project_in_place(y, ws)
    }

    /// Project `y` **in place** onto $(\mathcal{E} + \operatorname{span}(X))^{\perp_W}$ using a
    /// pre-sized [`WorkspaceFrame`] with strictly `0` heap allocations.
    ///
    /// Pre-size `frame` to at least [`Self::workspace_bytes`] (or
    /// [`Self::project_workspace_bytes`]`(max_basis_cols)`) bytes; requires `0` bytes when
    /// `basis_rank <= 8`. Validates length, finiteness, and capacity before mutating `y`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`], [`Error::NonFiniteInput`],
    /// [`Error::AllocationFailed`], or [`Error::NumericalInstability`].
    pub fn project_in_place_with_frame(
        &self,
        y: &mut [f64],
        frame: WorkspaceFrame<'_>,
    ) -> Result<()> {
        self.as_projector_ref()
            .project_in_place_with_frame(y, frame)
    }

    /// Project every column of an $m \times \text{ncols}$ matrix `y` onto
    /// $(\mathcal{E} + \operatorname{span}(X))^{\perp_W}$, returning a newly allocated 64-byte
    /// aligned column-major [`Mat<f64>`].
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`] if `y.nrows() != self.dim()`,
    /// [`Error::NonFiniteInput`] if `y` contains `NaN` or infinite values,
    /// [`Error::InvalidInput`] on matrix byte-size overflow, or
    /// [`Error::AllocationFailed`] / [`Error::NumericalInstability`] on allocation or overflow
    /// failure.
    pub fn project_mat(&self, y: MatRef<'_, f64>) -> Result<Mat<f64>> {
        self.as_projector_ref().project_mat(y)
    }

    /// Project every column of `y` into `out` using L1d-blocked direct panel kernels ($r \le 32$)
    /// or BLAS-3 GEMM ($r > 32$), performing strictly `0` heap allocations once `ws` holds at
    /// least [`Self::project_mat_workspace_bytes`]`(y.ncols())` bytes.
    ///
    /// Pre-existing entries in `out` (including `NaN` values in uninitialized buffers) are
    /// overwritten without being read. Shape, finiteness, and workspace capacity errors leave
    /// `out` unmodified.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`] if `y.nrows() != self.dim()` or
    /// `out.shape() != y.shape()`, [`Error::NonFiniteInput`] if `y` contains `NaN` or infinite
    /// values, [`Error::InvalidInput`] on logical byte-size overflow,
    /// [`Error::AllocationFailed`] if `ws` cannot reserve scratch space, or
    /// [`Error::NumericalInstability`] if the projected output overflows finite `f64`.
    pub fn project_mat_into(
        &self,
        y: MatRef<'_, f64>,
        out: MatMut<'_, f64>,
        ws: &mut Workspace,
    ) -> Result<()> {
        self.as_projector_ref().project_mat_into(y, out, ws)
    }

    /// Project every column of `y` into `out` using a pre-sized [`WorkspaceFrame`] with strictly
    /// `0` heap allocations.
    ///
    /// Allows callers to borrow `y` and `out` from the same [`Workspace::scope`] while passing a
    /// disjoint remainder frame sized to at least
    /// [`Self::project_mat_workspace_bytes`]`(y.ncols())` (or
    /// [`Self::mat_project_workspace_bytes`]`(dim, max_basis_cols, y.ncols())`). Shape,
    /// finiteness, and capacity checks execute before any write to `out`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`], [`Error::NonFiniteInput`], [`Error::InvalidInput`],
    /// [`Error::AllocationFailed`], or [`Error::NumericalInstability`].
    pub fn project_mat_into_with_frame(
        &self,
        y: MatRef<'_, f64>,
        out: MatMut<'_, f64>,
        frame: WorkspaceFrame<'_>,
    ) -> Result<()> {
        self.as_projector_ref()
            .project_mat_into_with_frame(y, out, frame)
    }

    /// Project every column of `y_inout` **in place** using L1d-blocked direct panel kernels
    /// ($r \le 32$, column-major) or BLAS-3 GEMM ($r > 32$ or non-column-major) with zero extra
    /// $m \times \text{ncols}$ output buffer, performing strictly `0` heap allocations once `ws`
    /// holds at least [`Self::project_mat_workspace_bytes`]`(y_inout.ncols())` bytes.
    ///
    /// Requires the exact same scratch budget as [`Self::project_mat_into`]
    /// ([`Self::project_mat_workspace_bytes`]`(y_inout.ncols())`). Preserves exact `0`-ULP bitwise
    /// parity with [`Self::project_mat_into`] across column-major, row-major, and strided views.
    /// Shape, byte-size overflow, finiteness, and workspace capacity checks execute before any
    /// write to `y_inout`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`] if `y_inout.nrows() != self.dim()`,
    /// [`Error::NonFiniteInput`] if `y_inout` contains `NaN` or infinite values,
    /// [`Error::InvalidInput`] on logical byte-size overflow, [`Error::AllocationFailed`] if `ws`
    /// cannot reserve scratch space, or [`Error::NumericalInstability`] if the projected output
    /// overflows finite `f64`.
    pub fn project_mat_in_place(&self, y_inout: MatMut<'_, f64>, ws: &mut Workspace) -> Result<()> {
        self.as_projector_ref().project_mat_in_place(y_inout, ws)
    }

    /// Project every column of `y_inout` **in place** using a pre-sized [`WorkspaceFrame`] with
    /// zero extra $m \times \text{ncols}$ output copy and strictly `0` heap allocations.
    ///
    /// Requires the exact same scratch budget as [`Self::project_mat_into_with_frame`]: pre-size
    /// `frame` to at least [`Self::project_mat_workspace_bytes`]`(y_inout.ncols())` (or static
    /// upper bound [`Self::mat_project_workspace_bytes`]`(dim, max_basis_cols, y_inout.ncols())`).
    /// Preserves exact `0`-ULP bitwise parity with [`Self::project_mat_into_with_frame`] across
    /// column-major, row-major, and strided views. Shape, byte-size overflow, finiteness, and
    /// frame capacity checks all execute before any write to `y_inout`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`], [`Error::NonFiniteInput`], [`Error::InvalidInput`],
    /// [`Error::AllocationFailed`], or [`Error::NumericalInstability`].
    pub fn project_mat_in_place_with_frame(
        &self,
        y_inout: MatMut<'_, f64>,
        frame: WorkspaceFrame<'_>,
    ) -> Result<()> {
        self.as_projector_ref()
            .project_mat_in_place_with_frame(y_inout, frame)
    }
}

impl WeightedOrthogonalProjectorView<'_> {
    /// Project `y` onto $(\mathcal{E} + \operatorname{span}(X))^{\perp_W}$, returning a newly
    /// allocated 64-byte aligned [`Col<f64>`].
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`], [`Error::NonFiniteInput`],
    /// [`Error::AllocationFailed`], or [`Error::NumericalInstability`].
    pub fn project(&self, y: &[f64]) -> Result<Col<f64>> {
        self.inner.project(y)
    }

    /// Project `y` **in place** onto $(\mathcal{E} + \operatorname{span}(X))^{\perp_W}$ using a
    /// reusable [`Workspace`] (`0` heap allocations after warm-up; `0` bytes when
    /// `basis_rank <= 8`).
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`], [`Error::NonFiniteInput`],
    /// [`Error::AllocationFailed`], or [`Error::NumericalInstability`].
    pub fn project_in_place(&self, y: &mut [f64], ws: &mut Workspace) -> Result<()> {
        self.inner.project_in_place(y, ws)
    }

    /// Project `y` **in place** onto $(\mathcal{E} + \operatorname{span}(X))^{\perp_W}$ using a
    /// pre-sized [`WorkspaceFrame`] (typically `rem_frame.reborrow()` returned by
    /// [`WeightedOrthogonalProjector::build_into`]) with strictly `0` heap allocations.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`], [`Error::NonFiniteInput`],
    /// [`Error::AllocationFailed`], or [`Error::NumericalInstability`].
    pub fn project_in_place_with_frame(
        &self,
        y: &mut [f64],
        frame: WorkspaceFrame<'_>,
    ) -> Result<()> {
        self.inner.project_in_place_with_frame(y, frame)
    }

    /// Project every column of `y` onto $(\mathcal{E} + \operatorname{span}(X))^{\perp_W}$,
    /// returning a newly allocated 64-byte aligned column-major [`Mat<f64>`].
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`], [`Error::NonFiniteInput`], [`Error::InvalidInput`],
    /// [`Error::AllocationFailed`], or [`Error::NumericalInstability`].
    pub fn project_mat(&self, y: MatRef<'_, f64>) -> Result<Mat<f64>> {
        self.inner.project_mat(y)
    }

    /// Project every column of `y` into `out` using a reusable [`Workspace`] (`0` heap
    /// allocations once `ws` holds at least [`Self::project_mat_workspace_bytes`]`(y.ncols())`).
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`], [`Error::NonFiniteInput`], [`Error::InvalidInput`],
    /// [`Error::AllocationFailed`], or [`Error::NumericalInstability`].
    pub fn project_mat_into(
        &self,
        y: MatRef<'_, f64>,
        out: MatMut<'_, f64>,
        ws: &mut Workspace,
    ) -> Result<()> {
        self.inner.project_mat_into(y, out, ws)
    }

    /// Project every column of `y` into `out` using a pre-sized [`WorkspaceFrame`] (typically
    /// `rem_frame.reborrow()` returned by [`WeightedOrthogonalProjector::build_into`]) with
    /// strictly `0` heap allocations.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`], [`Error::NonFiniteInput`], [`Error::InvalidInput`],
    /// [`Error::AllocationFailed`], or [`Error::NumericalInstability`].
    pub fn project_mat_into_with_frame(
        &self,
        y: MatRef<'_, f64>,
        out: MatMut<'_, f64>,
        frame: WorkspaceFrame<'_>,
    ) -> Result<()> {
        self.inner.project_mat_into_with_frame(y, out, frame)
    }

    /// Project every column of `y_inout` **in place** using a reusable [`Workspace`] with zero
    /// extra $m \times \text{ncols}$ output buffer (`0` heap allocations once `ws` holds at least
    /// [`Self::project_mat_workspace_bytes`]`(y_inout.ncols())` bytes).
    ///
    /// Requires the exact same scratch budget as [`Self::project_mat_into`] and preserves exact
    /// `0`-ULP bitwise parity with it across column-major, row-major, and strided views. All
    /// shape, byte-size overflow, finiteness, and capacity checks precede any write to `y_inout`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`], [`Error::NonFiniteInput`], [`Error::InvalidInput`],
    /// [`Error::AllocationFailed`], or [`Error::NumericalInstability`].
    pub fn project_mat_in_place(&self, y_inout: MatMut<'_, f64>, ws: &mut Workspace) -> Result<()> {
        self.inner.project_mat_in_place(y_inout, ws)
    }

    /// Project every column of `y_inout` **in place** using a pre-sized [`WorkspaceFrame`]
    /// (typically `rem_frame.reborrow()` returned by [`WeightedOrthogonalProjector::build_into`])
    /// with zero extra $m \times \text{ncols}$ output copy and strictly `0` heap allocations.
    ///
    /// Requires the exact same scratch budget as [`Self::project_mat_into_with_frame`]: pre-size
    /// `frame` to at least [`Self::project_mat_workspace_bytes`]`(y_inout.ncols())` (or static
    /// upper bound [`WeightedOrthogonalProjector::mat_project_workspace_bytes`]`(dim,
    /// max_basis_cols, y_inout.ncols())`). All shape, byte-size overflow, finiteness, and frame
    /// capacity checks execute before any write to `y_inout`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`], [`Error::NonFiniteInput`], [`Error::InvalidInput`],
    /// [`Error::AllocationFailed`], or [`Error::NumericalInstability`].
    pub fn project_mat_in_place_with_frame(
        &self,
        y_inout: MatMut<'_, f64>,
        frame: WorkspaceFrame<'_>,
    ) -> Result<()> {
        self.inner.project_mat_in_place_with_frame(y_inout, frame)
    }
}

#[inline(always)]
fn sq_norm_short(xs: &[f64]) -> f64 {
    let mut s = 0.0_f64;
    for &x in xs {
        s = x.mul_add(x, s);
    }
    s
}

/// Zero-packing L1d-blocked `coeff = Q_W^T * out` (`r x ncols`, column-major `coeff[c * r + p]`),
/// tiling `PANEL_ROW_BLK` rows (`128` rows = `1 KiB/col`) with a `2 x 4` `[f64; 4]` register tile
/// (8 YMM accumulators, zero spills, zero packing copies).
#[inline(never)]
fn panel_qwt_mul_col_major(
    qw_flat: &[f64],
    m: usize,
    r: usize,
    out: MatRef<'_, f64>,
    coeff: &mut [f64],
) {
    let ncols = out.ncols();
    coeff[..r * ncols].fill(0.0);
    let Some((out_data, out_cs)) = out.try_strided_col_major() else {
        return;
    };

    with_fma(
        #[inline(always)]
        || {
            let full_c = (ncols / 4) * 4;
            let mut r0 = 0_usize;
            while r0 < m {
                let len = (m - r0).min(PANEL_ROW_BLK);

                let mut c0 = 0_usize;
                while c0 < full_c {
                    let s0 = &out_data[c0 * out_cs + r0..c0 * out_cs + r0 + len];
                    let s1 = &out_data[(c0 + 1) * out_cs + r0..(c0 + 1) * out_cs + r0 + len];
                    let s2 = &out_data[(c0 + 2) * out_cs + r0..(c0 + 2) * out_cs + r0 + len];
                    let s3 = &out_data[(c0 + 3) * out_cs + r0..(c0 + 3) * out_cs + r0 + len];
                    let (s0c, s0r) = s0.as_chunks::<4>();
                    let (s1c, s1r) = s1.as_chunks::<4>();
                    let (s2c, s2r) = s2.as_chunks::<4>();
                    let (s3c, s3r) = s3.as_chunks::<4>();
                    let sc_len = s0c.len().min(s1c.len()).min(s2c.len()).min(s3c.len());

                    let mut p = 0_usize;
                    while p + 2 <= r {
                        let v0 = &qw_flat[p * m + r0..p * m + r0 + len];
                        let v1 = &qw_flat[(p + 1) * m + r0..(p + 1) * m + r0 + len];
                        let (v0c, v0r) = v0.as_chunks::<4>();
                        let (v1c, v1r) = v1.as_chunks::<4>();
                        let nc = sc_len.min(v0c.len()).min(v1c.len());

                        let mut a00 = [0.0_f64; 4];
                        let mut a01 = [0.0_f64; 4];
                        let mut a02 = [0.0_f64; 4];
                        let mut a03 = [0.0_f64; 4];
                        let mut a10 = [0.0_f64; 4];
                        let mut a11 = [0.0_f64; 4];
                        let mut a12 = [0.0_f64; 4];
                        let mut a13 = [0.0_f64; 4];

                        for idx in 0..nc {
                            let (x0, x1) = (v0c[idx], v1c[idx]);
                            let y0 = s0c[idx];
                            for lane in 0..4 {
                                a00[lane] = x0[lane].mul_add(y0[lane], a00[lane]);
                                a10[lane] = x1[lane].mul_add(y0[lane], a10[lane]);
                            }
                            let y1 = s1c[idx];
                            for lane in 0..4 {
                                a01[lane] = x0[lane].mul_add(y1[lane], a01[lane]);
                                a11[lane] = x1[lane].mul_add(y1[lane], a11[lane]);
                            }
                            let y2 = s2c[idx];
                            for lane in 0..4 {
                                a02[lane] = x0[lane].mul_add(y2[lane], a02[lane]);
                                a12[lane] = x1[lane].mul_add(y2[lane], a12[lane]);
                            }
                            let y3 = s3c[idx];
                            for lane in 0..4 {
                                a03[lane] = x0[lane].mul_add(y3[lane], a03[lane]);
                                a13[lane] = x1[lane].mul_add(y3[lane], a13[lane]);
                            }
                        }

                        let mut t00 = (a00[0] + a00[1]) + (a00[2] + a00[3]);
                        let mut t01 = (a01[0] + a01[1]) + (a01[2] + a01[3]);
                        let mut t02 = (a02[0] + a02[1]) + (a02[2] + a02[3]);
                        let mut t03 = (a03[0] + a03[1]) + (a03[2] + a03[3]);
                        let mut t10 = (a10[0] + a10[1]) + (a10[2] + a10[3]);
                        let mut t11 = (a11[0] + a11[1]) + (a11[2] + a11[3]);
                        let mut t12 = (a12[0] + a12[1]) + (a12[2] + a12[3]);
                        let mut t13 = (a13[0] + a13[1]) + (a13[2] + a13[3]);
                        for idx in 0..v0r.len() {
                            let (x0, x1) = (v0r[idx], v1r[idx]);
                            t00 = x0.mul_add(s0r[idx], t00);
                            t01 = x0.mul_add(s1r[idx], t01);
                            t02 = x0.mul_add(s2r[idx], t02);
                            t03 = x0.mul_add(s3r[idx], t03);
                            t10 = x1.mul_add(s0r[idx], t10);
                            t11 = x1.mul_add(s1r[idx], t11);
                            t12 = x1.mul_add(s2r[idx], t12);
                            t13 = x1.mul_add(s3r[idx], t13);
                        }
                        coeff[c0 * r + p] += t00;
                        coeff[c0 * r + p + 1] += t10;
                        coeff[(c0 + 1) * r + p] += t01;
                        coeff[(c0 + 1) * r + p + 1] += t11;
                        coeff[(c0 + 2) * r + p] += t02;
                        coeff[(c0 + 2) * r + p + 1] += t12;
                        coeff[(c0 + 3) * r + p] += t03;
                        coeff[(c0 + 3) * r + p + 1] += t13;
                        p += 2;
                    }
                    if p < r {
                        let v0 = &qw_flat[p * m + r0..p * m + r0 + len];
                        let (v0c, v0r) = v0.as_chunks::<4>();
                        let nc = sc_len.min(v0c.len());
                        let mut a0 = [0.0_f64; 4];
                        let mut a1 = [0.0_f64; 4];
                        let mut a2 = [0.0_f64; 4];
                        let mut a3 = [0.0_f64; 4];
                        for idx in 0..nc {
                            let x0 = v0c[idx];
                            let (y0, y1, y2, y3) = (s0c[idx], s1c[idx], s2c[idx], s3c[idx]);
                            for lane in 0..4 {
                                a0[lane] = x0[lane].mul_add(y0[lane], a0[lane]);
                                a1[lane] = x0[lane].mul_add(y1[lane], a1[lane]);
                                a2[lane] = x0[lane].mul_add(y2[lane], a2[lane]);
                                a3[lane] = x0[lane].mul_add(y3[lane], a3[lane]);
                            }
                        }
                        let mut t0 = (a0[0] + a0[1]) + (a0[2] + a0[3]);
                        let mut t1 = (a1[0] + a1[1]) + (a1[2] + a1[3]);
                        let mut t2 = (a2[0] + a2[1]) + (a2[2] + a2[3]);
                        let mut t3 = (a3[0] + a3[1]) + (a3[2] + a3[3]);
                        for idx in 0..v0r.len() {
                            let x0 = v0r[idx];
                            t0 = x0.mul_add(s0r[idx], t0);
                            t1 = x0.mul_add(s1r[idx], t1);
                            t2 = x0.mul_add(s2r[idx], t2);
                            t3 = x0.mul_add(s3r[idx], t3);
                        }
                        coeff[c0 * r + p] += t0;
                        coeff[(c0 + 1) * r + p] += t1;
                        coeff[(c0 + 2) * r + p] += t2;
                        coeff[(c0 + 3) * r + p] += t3;
                    }
                    c0 += 4;
                }

                for c in full_c..ncols {
                    let s = &out_data[c * out_cs + r0..c * out_cs + r0 + len];
                    let (sc, sr_tail) = s.as_chunks::<4>();
                    let mut p = 0_usize;
                    while p + 2 <= r {
                        let v0 = &qw_flat[p * m + r0..p * m + r0 + len];
                        let v1 = &qw_flat[(p + 1) * m + r0..(p + 1) * m + r0 + len];
                        let (v0c, v0r) = v0.as_chunks::<4>();
                        let (v1c, v1r) = v1.as_chunks::<4>();
                        let nc = sc.len().min(v0c.len()).min(v1c.len());
                        let mut a0 = [0.0_f64; 4];
                        let mut a1 = [0.0_f64; 4];
                        for idx in 0..nc {
                            let (x0, x1, y) = (v0c[idx], v1c[idx], sc[idx]);
                            for lane in 0..4 {
                                a0[lane] = x0[lane].mul_add(y[lane], a0[lane]);
                                a1[lane] = x1[lane].mul_add(y[lane], a1[lane]);
                            }
                        }
                        let mut t0 = (a0[0] + a0[1]) + (a0[2] + a0[3]);
                        let mut t1 = (a1[0] + a1[1]) + (a1[2] + a1[3]);
                        for idx in 0..v0r.len() {
                            t0 = v0r[idx].mul_add(sr_tail[idx], t0);
                            t1 = v1r[idx].mul_add(sr_tail[idx], t1);
                        }
                        coeff[c * r + p] += t0;
                        coeff[c * r + p + 1] += t1;
                        p += 2;
                    }
                    if p < r {
                        let v0 = &qw_flat[p * m + r0..p * m + r0 + len];
                        let (v0c, v0r) = v0.as_chunks::<4>();
                        let nc = sc.len().min(v0c.len());
                        let mut a0 = [0.0_f64; 4];
                        for idx in 0..nc {
                            let (x0, y) = (v0c[idx], sc[idx]);
                            for lane in 0..4 {
                                a0[lane] = x0[lane].mul_add(y[lane], a0[lane]);
                            }
                        }
                        let mut t0 = (a0[0] + a0[1]) + (a0[2] + a0[3]);
                        for idx in 0..v0r.len() {
                            t0 = v0r[idx].mul_add(sr_tail[idx], t0);
                        }
                        coeff[c * r + p] += t0;
                    }
                }

                r0 += len;
            }
        },
    );
}

/// Zero-packing L1d-blocked `out -= Q * coeff` using an `8 x 4` (`2` `[f64; 4]` row chunks by `4`
/// RHS columns) register tile so `out` is read once and written once across all `r` basis columns,
/// returning `true` iff every updated `out` entry is finite.
#[inline(never)]
fn panel_sub_q_mul_col_major(
    q_flat: &[f64],
    m: usize,
    r: usize,
    coeff: &[f64],
    out: &mut MatMut<'_, f64>,
) -> bool {
    let ncols = out.ncols();
    with_fma(
        #[inline(always)]
        || {
            let mut all_finite = true;
            let full_c = (ncols / 4) * 4;
            let mut r0 = 0_usize;
            while r0 < m {
                let len = (m - r0).min(PANEL_ROW_BLK);

                let mut c0 = 0_usize;
                while c0 < full_c {
                    let Some([d0, d1, d2, d3]) = out.col_slices_4_mut(r0, c0, len) else {
                        return false;
                    };
                    let cf0 = &coeff[c0 * r..(c0 + 1) * r];
                    let cf1 = &coeff[(c0 + 1) * r..(c0 + 2) * r];
                    let cf2 = &coeff[(c0 + 2) * r..(c0 + 3) * r];
                    let cf3 = &coeff[(c0 + 3) * r..(c0 + 4) * r];

                    let (d0c, d0r) = d0.as_chunks_mut::<4>();
                    let (d1c, d1r) = d1.as_chunks_mut::<4>();
                    let (d2c, d2r) = d2.as_chunks_mut::<4>();
                    let (d3c, d3r) = d3.as_chunks_mut::<4>();
                    let nc = d0c.len().min(d1c.len()).min(d2c.len()).min(d3c.len());

                    let mut idx = 0_usize;
                    while idx + 2 <= nc {
                        let mut a00 = d0c[idx];
                        let mut a01 = d1c[idx];
                        let mut a02 = d2c[idx];
                        let mut a03 = d3c[idx];
                        let mut a10 = d0c[idx + 1];
                        let mut a11 = d1c[idx + 1];
                        let mut a12 = d2c[idx + 1];
                        let mut a13 = d3c[idx + 1];

                        let q_off = r0 + idx * 4;
                        for p in 0..r {
                            let base = p * m + q_off;
                            let q_slice = &q_flat[base..base + 8];
                            let q0 = [q_slice[0], q_slice[1], q_slice[2], q_slice[3]];
                            let q1 = [q_slice[4], q_slice[5], q_slice[6], q_slice[7]];
                            let (w0, w1, w2, w3) = (-cf0[p], -cf1[p], -cf2[p], -cf3[p]);
                            for lane in 0..4 {
                                a00[lane] = w0.mul_add(q0[lane], a00[lane]);
                                a01[lane] = w1.mul_add(q0[lane], a01[lane]);
                                a02[lane] = w2.mul_add(q0[lane], a02[lane]);
                                a03[lane] = w3.mul_add(q0[lane], a03[lane]);
                                a10[lane] = w0.mul_add(q1[lane], a10[lane]);
                                a11[lane] = w1.mul_add(q1[lane], a11[lane]);
                                a12[lane] = w2.mul_add(q1[lane], a12[lane]);
                                a13[lane] = w3.mul_add(q1[lane], a13[lane]);
                            }
                        }

                        for lane in 0..4 {
                            all_finite &= a00[lane].is_finite()
                                & a01[lane].is_finite()
                                & a02[lane].is_finite()
                                & a03[lane].is_finite()
                                & a10[lane].is_finite()
                                & a11[lane].is_finite()
                                & a12[lane].is_finite()
                                & a13[lane].is_finite();
                        }
                        d0c[idx] = a00;
                        d1c[idx] = a01;
                        d2c[idx] = a02;
                        d3c[idx] = a03;
                        d0c[idx + 1] = a10;
                        d1c[idx + 1] = a11;
                        d2c[idx + 1] = a12;
                        d3c[idx + 1] = a13;
                        idx += 2;
                    }
                    if idx < nc {
                        let mut a0 = d0c[idx];
                        let mut a1 = d1c[idx];
                        let mut a2 = d2c[idx];
                        let mut a3 = d3c[idx];
                        let q_off = r0 + idx * 4;
                        for p in 0..r {
                            let base = p * m + q_off;
                            let qs = &q_flat[base..base + 4];
                            let q0 = [qs[0], qs[1], qs[2], qs[3]];
                            let (w0, w1, w2, w3) = (-cf0[p], -cf1[p], -cf2[p], -cf3[p]);
                            for lane in 0..4 {
                                a0[lane] = w0.mul_add(q0[lane], a0[lane]);
                                a1[lane] = w1.mul_add(q0[lane], a1[lane]);
                                a2[lane] = w2.mul_add(q0[lane], a2[lane]);
                                a3[lane] = w3.mul_add(q0[lane], a3[lane]);
                            }
                        }
                        for lane in 0..4 {
                            all_finite &= a0[lane].is_finite()
                                & a1[lane].is_finite()
                                & a2[lane].is_finite()
                                & a3[lane].is_finite();
                        }
                        d0c[idx] = a0;
                        d1c[idx] = a1;
                        d2c[idx] = a2;
                        d3c[idx] = a3;
                    }
                    let tail_off = r0 + nc * 4;
                    for t in 0..d0r.len() {
                        let (mut s0, mut s1, mut s2, mut s3) = (d0r[t], d1r[t], d2r[t], d3r[t]);
                        for p in 0..r {
                            let qp = q_flat[p * m + tail_off + t];
                            s0 = (-cf0[p]).mul_add(qp, s0);
                            s1 = (-cf1[p]).mul_add(qp, s1);
                            s2 = (-cf2[p]).mul_add(qp, s2);
                            s3 = (-cf3[p]).mul_add(qp, s3);
                        }
                        all_finite &=
                            s0.is_finite() & s1.is_finite() & s2.is_finite() & s3.is_finite();
                        (d0r[t], d1r[t], d2r[t], d3r[t]) = (s0, s1, s2, s3);
                    }
                    c0 += 4;
                }

                for c in full_c..ncols {
                    let Some(dc_slice) = out.col_slice_mut(r0, c, len) else {
                        return false;
                    };
                    let cf = &coeff[c * r..(c + 1) * r];
                    let (dc, dr_tail) = dc_slice.as_chunks_mut::<4>();
                    for (idx, acc) in dc.iter_mut().enumerate() {
                        let mut a = *acc;
                        let q_off = r0 + idx * 4;
                        for (p, &cp) in cf.iter().enumerate() {
                            let base = p * m + q_off;
                            let qs = &q_flat[base..base + 4];
                            let w = -cp;
                            for lane in 0..4 {
                                a[lane] = w.mul_add(qs[lane], a[lane]);
                            }
                        }
                        for &val in &a {
                            all_finite &= val.is_finite();
                        }
                        *acc = a;
                    }
                    let tail_off = r0 + dc.len() * 4;
                    for (t, slot) in dr_tail.iter_mut().enumerate() {
                        let mut s = *slot;
                        for (p, &cp) in cf.iter().enumerate() {
                            s = (-cp).mul_add(q_flat[p * m + tail_off + t], s);
                        }
                        all_finite &= s.is_finite();
                        *slot = s;
                    }
                }

                r0 += len;
            }
            all_finite
        },
    )
}
