//! Small-batch zero-allocation Householder QR ([`SmallQr`]), thin orthonormal column-space
//! bases ([`orthonormal_basis`]), two-pass weighted Modified Gram-Schmidt projection
//! ([`WeightedMgsBasis`], [`weighted_mgs_project`]), and caller-owned / incremental Givens QR
//! ([`GivensQrState`], [`givens_qr_update_row_in_place`], [`givens_qr_merge_in_place`],
//! [`scale_upper_col_pow2_in_place`]).
//!
//! All hot-path routines (`SmallQr::solve_ls_into`, `WeightedMgsBasis::project_residual_in_place`,
//! `givens_qr_update_row_in_place`, `givens_qr_merge_in_place`, `scale_upper_col_pow2_in_place`,
//! `GivensQrState::push_row`, `GivensQrState::merge_in_place`, and `GivensQrState::solve_ls_into`)
//! perform strictly `0` heap allocations after warm-up and are 100% pure safe Rust.

mod givens;
pub use givens::{
    GivensQrState, givens_qr_merge_in_place, givens_qr_update_row_in_place,
    scale_upper_col_pow2_in_place,
};
mod panel;
pub(crate) use panel::{
    apply as apply_short, factor_packed, project_packed, reflector as short_reflector,
    solve_packed_upper,
};
mod scaling;
pub(crate) use scaling::ordinary_design;

use linearspan_blas::{apply_block_householder_left_in_place, build_block_householder_t};
use linearspan_core::{
    Col, ColMut, ColRef, Error, Mat, MatMut, MatRef, Result, Workspace, WorkspaceFrame,
    auto_gemm_par, validate_finite_mat_named, validate_finite_slice_named, validate_non_empty_mat,
};

pub use crate::qr::weighted::{WeightedMgsBasis, weighted_mgs_project};
use crate::qr::{factor_pivoted_columns, rhs_shift, scale_design, wide};
use crate::reuse::resize;
use crate::scaled::Scaled;

// Keep short sums in the serial-compensation range of core::l2_norm.
pub(crate) const SHORT_ROWS: usize = 64;

// Both operands are nonnegative. Ordering them explicitly gives the
// error-free FastTwoSum step used in l2_norm with no data-dependent
// branch. Each caller still accumulates the errors in observation order.
#[inline(always)]
fn add_square(sum: f64, value: f64) -> (f64, f64) {
    let sq = value * value;
    let hi = if sum > sq { sum } else { sq };
    let lo = if sum < sq { sum } else { sq };
    let next = sum + sq;
    (next, (hi - next) + lo)
}

/// Block size for compact-WY accumulation in [`orthonormal_basis`].
#[cfg(not(miri))]
const WY_NB: usize = 32;
#[cfg(miri)]
const WY_NB: usize = 16;

#[cold]
fn invalid_tolerance_err(name: &str, tol: f64) -> Error {
    if !tol.is_finite() {
        Error::NonFiniteInput {
            name: name.to_owned(),
            index: 0,
        }
    } else {
        Error::InvalidInput {
            detail: format!("`{name}` must be non-negative, got {tol}"),
        }
    }
}

/// Validate a non-negative finite tolerance parameter.
#[inline(always)]
pub(crate) fn validate_tolerance(name: &str, tol: f64) -> Result<()> {
    if !tol.is_finite() || tol < 0.0 {
        return Err(invalid_tolerance_err(name, tol));
    }
    Ok(())
}

#[cold]
fn dim_mismatch_err(context: &str, suffix: &str, expected: usize, actual: usize) -> Error {
    Error::DimensionMismatch {
        context: format!("{context} {suffix}"),
        expected,
        actual,
    }
}

#[cold]
fn underdetermined_err(m: usize, p: usize) -> Error {
    Error::SingularMatrix {
        detail: format!("SmallQr requires full column rank (nrows={m} must be >= ncols={p})"),
    }
}

#[cold]
fn rank_non_finite_err(j: usize) -> Error {
    Error::NumericalInstability {
        detail: format!("SmallQr diagonal R[{j}, {j}] is non-finite"),
    }
}

#[cold]
fn rank_zero_diag_err() -> Error {
    Error::SingularMatrix {
        detail: "SmallQr factor has identically zero R diagonal".to_owned(),
    }
}

#[cold]
fn rank_deficient_err(j: usize, d: f64, rank_tol: f64) -> Error {
    Error::SingularMatrix {
        detail: format!(
            "SmallQr rank-deficient at column {j}: |R[{j},{j}]| = {d:.3e} <= {rank_tol:.3e}"
        ),
    }
}

/// Column-equilibrated small-batch Householder QR solver with strict fail-closed full-rank
/// threshold $|R_{jj}| \le \text{tol} \cdot \max_k |R_{kk}| \cdot \sqrt{m}$.
///
/// Designed for high-frequency rolling/cross-sectional multivariate regressions and linear tree
/// leaves where `SmallQr::solve_ls_into` runs $10^5\text{--}10^6$ solves inside a reusable
/// [`Workspace`] with strictly `0` heap allocations after warm-up.
///
/// When a nonzero entry scales to the smallest normal number or below, the factor
/// retains the original design for projection. The one-shot solve borrows it.
///
/// Each response is scaled independently. The solver skips a downward shift
/// that would lose a bit of the input. If restoring a computed nonzero
/// coefficient would round it to zero, the solve returns
/// [`Error::NumericalInstability`] even when another coefficient is representable.
#[derive(Debug, Clone)]
pub struct SmallQr {
    /// Column-major `m x p` factor storing upper-triangular `R` on/above diagonal and Householder
    /// reflector tails strictly below diagonal.
    qr: Mat<f64>,
    original: Option<Mat<f64>>,
    columns: Vec<Column>,
}

#[derive(Debug, Clone, Copy, Default)]
struct Column {
    tau: f64,
    /// Input column norm represented as scale * 2^exp.
    scale: f64,
    exp: i32,
}

#[derive(Debug, Clone, Copy)]
struct SolveLsLayout {
    ordinary: bool,
    a_elems: usize,
    panel_len: usize,
    extra: usize,
    bytes: usize,
}

impl SmallQr {
    /// Default strict relative rank tolerance (`1e-10`) matching rolling/cross-sectional OLS
    /// callers (`|R[j,j]| <= tol * max_diag * sqrt(m)`).
    pub const DEFAULT_RANK_TOL: f64 = 1e-10;

    /// Factor `a` ($m \times p$, $m \ge p$) using column-equilibrated Householder QR with strict
    /// full-column-rank threshold `|R[j, j]| <= tol * max_diag * sqrt(m)`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidInput`] if `a` is empty or `tol < 0.0`, [`Error::NonFiniteInput`]
    /// if `a` or `tol` has non-finite entries, [`Error::SingularMatrix`] if `m < p`, any column
    /// has zero norm, or any diagonal $|R_{jj}|$ fails the strict rank threshold, or
    /// [`Error::AllocationFailed`] / [`Error::NumericalInstability`] on allocation or overflow.
    pub fn factor(a: MatRef<'_, f64>, tol: f64) -> Result<Self> {
        validate_non_empty_mat(a)?;
        let ordinary = scaling::ordinary_design(a)?;
        validate_tolerance("tol", tol)?;

        let m = a.nrows();
        let p = a.ncols();
        if m < p {
            return Err(Error::SingularMatrix {
                detail: format!(
                    "SmallQr requires full column rank (nrows={m} must be >= ncols={p})"
                ),
            });
        }

        let mut qr = Mat::<f64>::try_zeros(m, p)?;
        let mut columns = Vec::new();
        resize(&mut columns, p, Column::default())?;

        let qr_flat = qr
            .try_as_col_major_slice_mut()
            .ok_or_else(|| Error::InvalidInput {
                detail: "internal SmallQr matrix is not column-major".to_owned(),
            })?;
        let wide = scaling::equilibrate(a, ordinary, qr_flat, &mut |j, scale, exp| {
            columns[j].scale = scale;
            columns[j].exp = exp;
        })?;
        panel::factor(m, p, qr_flat, Some(&mut columns))?;
        Self::check_rank_diag(qr_flat, m, p, tol)?;

        let original = if wide {
            let mut matrix = Mat::try_zeros(m, p)?;
            matrix.as_mut().copy_from(a)?;
            Some(matrix)
        } else {
            None
        };
        Ok(Self {
            qr,
            original,
            columns,
        })
    }

    #[inline(always)]
    fn check_rank_diag(work_a: &[f64], m: usize, p: usize, tol: f64) -> Result<()> {
        let mut max_diag = 0.0_f64;
        for j in 0..p {
            let d = work_a[j * m + j].abs();
            if !d.is_finite() {
                return Err(rank_non_finite_err(j));
            }
            if d > max_diag {
                max_diag = d;
            }
        }
        if max_diag <= 0.0 {
            return Err(rank_zero_diag_err());
        }
        let rank_tol = tol * max_diag * (m as f64).sqrt();
        for j in 0..p {
            let d = work_a[j * m + j].abs();
            if d <= rank_tol {
                return Err(rank_deficient_err(j, d, rank_tol));
            }
        }
        Ok(())
    }

    /// Number of rows $m$ of the factored design matrix.
    #[inline]
    #[must_use]
    pub const fn nrows(&self) -> usize {
        self.qr.nrows()
    }

    /// Number of columns $p$ of the factored design matrix.
    #[inline]
    #[must_use]
    pub const fn ncols(&self) -> usize {
        self.qr.ncols()
    }

    /// View of the $p \times p$ column-equilibrated upper-triangular factor $R$.
    #[inline]
    #[must_use]
    pub fn r_factor(&self) -> MatRef<'_, f64> {
        // `self.qr` has `m >= p`, so `subrows(0, p)` is guaranteed in bounds.
        let p = self.qr.ncols();
        match self.qr.as_ref().subrows(0, p) {
            Ok(r) => r,
            Err(_) => self.qr.as_ref(),
        }
    }

    /// Solve $\min_\beta \|A \beta - b\|_2$ using this precomputed factorization.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`], [`Error::NonFiniteInput`],
    /// [`Error::AllocationFailed`], or [`Error::NumericalInstability`].
    pub fn solve_ls(&self, b: ColRef<'_, f64>) -> Result<Col<f64>> {
        let mut out = Col::<f64>::try_zeros(self.ncols())?;
        let mut ws = Workspace::new();
        self.solve_ls_into_from_factor(b, out.as_mut(), &mut ws)?;
        Ok(out)
    }

    /// Solve $\min_\beta \|A \beta - b\|_2$ into `out` from this precomputed factorization using
    /// a reusable [`Workspace`] (`0` heap allocations after warm-up).
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`], [`Error::NonFiniteInput`],
    /// [`Error::AllocationFailed`], or [`Error::NumericalInstability`].
    pub fn solve_ls_into_from_factor(
        &self,
        b: ColRef<'_, f64>,
        mut out: ColMut<'_, f64>,
        ws: &mut Workspace,
    ) -> Result<()> {
        let m = self.nrows();
        let p = self.ncols();
        if b.len() != m {
            return Err(Error::DimensionMismatch {
                context: "SmallQr::solve_ls_into_from_factor rhs length".to_owned(),
                expected: m,
                actual: b.len(),
            });
        }
        if out.len() != p {
            return Err(Error::DimensionMismatch {
                context: "SmallQr::solve_ls_into_from_factor out length".to_owned(),
                expected: p,
                actual: out.len(),
            });
        }
        validate_finite_slice_named("b", b.as_slice())?;

        if let Some(a) = &self.original {
            let scratch = ws.try_alloc::<f64>(wide::scratch_len(p)?)?.0;
            return wide::Projection {
                a: a.as_ref(),
                qr: self.qr.as_ref(),
                rank: p,
            }
            .solve(b.as_mat(), out.as_mat_mut(), scratch, &|j| {
                (
                    j,
                    Scaled::new(self.columns[j].scale, i64::from(self.columns[j].exp)),
                )
            });
        }
        let Some(shift) = rhs_shift(b.as_slice().iter().copied(), true) else {
            out.as_mut_slice().fill(0.);
            return Ok(());
        };

        // The owned solve starts with an empty workspace. Keep its short
        // response on the stack to avoid a second allocation.
        let mut short = [0.; SHORT_ROWS];
        let rhs = if m <= SHORT_ROWS {
            &mut short[..m]
        } else {
            ws.try_alloc::<f64>(m)?.0
        };
        crate::qr::copy_rhs_slice(b.as_slice(), shift, rhs);

        let qr_flat = self
            .qr
            .try_as_col_major_slice()
            .ok_or_else(|| Error::InvalidInput {
                detail: "internal SmallQr matrix is not column-major".to_owned(),
            })?;
        project_packed(qr_flat, self.columns.iter().map(|column| column.tau), rhs)?;
        let out = out.as_mut_slice();
        out.copy_from_slice(&rhs[..p]);
        panel::solve(
            qr_flat,
            m,
            out,
            self.columns.iter().map(|c| (c.scale, c.exp)),
            shift,
            "solve_ls_into_from_factor",
        )
    }

    /// Returns the exact 64-byte aligned [`Workspace`] capacity in bytes required by
    /// [`Self::solve_ls_into_with_frame`] (and [`Self::solve_ls_into`]) for an $m \times p$
    /// design matrix across both ordinary and extreme-scale (`1e-308..1e308`) inputs.
    ///
    /// Returns `Ok(0)` when `m == 0 || p == 0`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::AllocationFailed`] if the required byte budget overflows addressable
    /// [`Workspace`] limits.
    pub fn solve_ls_workspace_bytes(m: usize, p: usize) -> Result<usize> {
        if m == 0 || p == 0 {
            return Ok(0);
        }
        let panel_len =
            m.checked_mul(p)
                .and_then(|mp| mp.checked_add(m))
                .ok_or(Error::AllocationFailed {
                    bytes: usize::MAX,
                    align: 64,
                })?;
        let wide_len = wide::scratch_len(p)?;
        Workspace::bytes_for::<f64>(panel_len)?
            .checked_add(Workspace::bytes_for::<f64>(p)?)
            .and_then(|s| s.checked_add(Workspace::bytes_for::<u32>(p).ok()?))
            .and_then(|s| s.checked_add(Workspace::bytes_for::<u32>(1).ok()?))
            .and_then(|s| s.checked_add(Workspace::bytes_for::<f64>(wide_len).ok()?))
            .filter(|&s| s <= isize::MAX as usize)
            .ok_or(Error::AllocationFailed {
                bytes: usize::MAX,
                align: 64,
            })
    }

    /// Factor `a` ($m \times p$, $m \ge p$) and solve $\min_\beta \|A \beta - b\|_2$ into `out`
    /// inside a reusable [`Workspace`] with strictly `0` heap allocations after warm-up.
    ///
    /// Enforces strict column-equilibrated full rank: rejects `|R[j, j]| <= tol * max_diag * sqrt(m)`
    /// with [`Error::SingularMatrix`].
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidInput`], [`Error::DimensionMismatch`], [`Error::NonFiniteInput`],
    /// [`Error::SingularMatrix`], [`Error::AllocationFailed`], or [`Error::NumericalInstability`].
    pub fn solve_ls_into(
        a: MatRef<'_, f64>,
        b: ColRef<'_, f64>,
        tol: f64,
        mut out: ColMut<'_, f64>,
        ws: &mut Workspace,
    ) -> Result<()> {
        let Some(layout) = Self::prepare_solve_ls_mat(
            "SmallQr::solve_ls_mat_into",
            a,
            b.as_mat(),
            tol,
            out.as_mat(),
        )?
        else {
            return Ok(());
        };
        let frame = ws.try_scope(layout.bytes)?;
        Self::solve_ls_mat_core(a, b.as_mat(), tol, out.as_mat_mut(), layout, frame)
    }

    /// Factor `a` ($m \times p$, $m \ge p$) and solve $\min_\beta \|A \beta - b\|_2$ into `out`
    /// using a pre-sized [`WorkspaceFrame`] with strictly `0` heap allocations.
    ///
    /// Unlike [`Self::solve_ls_into`], accepting a [`WorkspaceFrame`] allows callers to borrow
    /// `a`, `b`, and `out` from the same [`Workspace::scope`] while passing a disjoint remainder
    /// frame (`frame.reborrow()`). Pre-size `frame` to at least
    /// [`Self::solve_ls_workspace_bytes`]`(a.nrows(), a.ncols())` bytes.
    ///
    /// Enforces strict column-equilibrated full rank: rejects
    /// `|R[j, j]| <= tol * max_diag * sqrt(m)` with [`Error::SingularMatrix`]. All scratch
    /// capacity checks precede any mutation of `out`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidInput`], [`Error::DimensionMismatch`], [`Error::NonFiniteInput`],
    /// [`Error::SingularMatrix`], [`Error::AllocationFailed`] (if `frame` has insufficient
    /// capacity), or [`Error::NumericalInstability`].
    pub fn solve_ls_into_with_frame(
        a: MatRef<'_, f64>,
        b: ColRef<'_, f64>,
        tol: f64,
        mut out: ColMut<'_, f64>,
        frame: WorkspaceFrame<'_>,
    ) -> Result<()> {
        let Some(layout) = Self::prepare_solve_ls_mat(
            "SmallQr::solve_ls_into_with_frame",
            a,
            b.as_mat(),
            tol,
            out.as_mat(),
        )?
        else {
            return Ok(());
        };
        if frame.remaining_bytes() < layout.bytes {
            return Err(Error::AllocationFailed {
                bytes: layout.bytes,
                align: 64,
            });
        }
        Self::solve_ls_mat_core(a, b.as_mat(), tol, out.as_mat_mut(), layout, frame)
    }

    /// Factor `a` ($m \times p$, $m \ge p$) and solve $\min_X \|A X - B\|_F$ into `out` inside a
    /// reusable [`Workspace`] with strictly `0` heap allocations after warm-up.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidInput`], [`Error::DimensionMismatch`], [`Error::NonFiniteInput`],
    /// [`Error::SingularMatrix`], [`Error::AllocationFailed`], or [`Error::NumericalInstability`].
    pub fn solve_ls_mat_into(
        a: MatRef<'_, f64>,
        b: MatRef<'_, f64>,
        tol: f64,
        out: MatMut<'_, f64>,
        ws: &mut Workspace,
    ) -> Result<()> {
        let Some(layout) =
            Self::prepare_solve_ls_mat("SmallQr::solve_ls_mat_into", a, b, tol, out.as_ref())?
        else {
            return Ok(());
        };
        let frame = ws.try_scope(layout.bytes)?;
        Self::solve_ls_mat_core(a, b, tol, out, layout, frame)
    }

    #[inline(always)]
    fn prepare_solve_ls_mat(
        context: &str,
        a: MatRef<'_, f64>,
        b: MatRef<'_, f64>,
        tol: f64,
        out: MatRef<'_, f64>,
    ) -> Result<Option<SolveLsLayout>> {
        validate_non_empty_mat(a)?;
        validate_tolerance("tol", tol)?;
        let m = a.nrows();
        let p = a.ncols();
        let nrhs = b.ncols();
        if b.nrows() != m {
            return Err(dim_mismatch_err(context, "rhs rows", m, b.nrows()));
        }
        if out.nrows() != p {
            return Err(dim_mismatch_err(context, "out rows", p, out.nrows()));
        }
        if out.ncols() != nrhs {
            return Err(dim_mismatch_err(context, "out cols", nrhs, out.ncols()));
        }
        let ordinary = scaling::ordinary_design(a)?;
        validate_finite_mat_named("b", b)?;
        if m < p {
            return Err(underdetermined_err(m, p));
        }
        if nrhs == 0 {
            return Ok(None);
        }

        let a_elems = m.checked_mul(p).ok_or(Error::AllocationFailed {
            bytes: usize::MAX,
            align: 64,
        })?;
        let b_elems = m.checked_mul(nrhs).ok_or(Error::AllocationFailed {
            bytes: usize::MAX,
            align: 64,
        })?;
        let panel_len = a_elems
            .checked_add(b_elems)
            .ok_or(Error::AllocationFailed {
                bytes: usize::MAX,
                align: 64,
            })?;
        let extra = if ordinary { 0 } else { wide::scratch_len(p)? };
        let bytes = Workspace::bytes_for::<f64>(panel_len)?
            .checked_add(Workspace::bytes_for::<f64>(p)?)
            .and_then(|s| s.checked_add(Workspace::bytes_for::<f64>(extra).ok()?))
            .and_then(|s| s.checked_add(Workspace::bytes_for::<u32>(p).ok()?))
            .and_then(|s| s.checked_add(Workspace::bytes_for::<u32>(nrhs).ok()?))
            .filter(|&s| s <= isize::MAX as usize)
            .ok_or(Error::AllocationFailed {
                bytes: usize::MAX,
                align: 64,
            })?;

        Ok(Some(SolveLsLayout {
            ordinary,
            a_elems,
            panel_len,
            extra,
            bytes,
        }))
    }

    #[cold]
    #[inline(never)]
    fn solve_ls_mat_wide(
        a: MatRef<'_, f64>,
        b: MatRef<'_, f64>,
        tol: f64,
        out: MatMut<'_, f64>,
        work_a: &mut [f64],
        scaling: (&[f64], &[u32]),
        scratch: &mut [f64],
    ) -> Result<()> {
        let (m, p) = a.shape();
        panel::factor(m, p, work_a, None)?;
        Self::check_rank_diag(work_a, m, p, tol)?;
        let (scales, col_exps_u32) = scaling;
        wide::Projection {
            a,
            qr: MatRef::from_col_major_slice(work_a, m, p)?,
            rank: p,
        }
        .solve(b, out, scratch, &|j| {
            (j, Scaled::new(scales[j], i64::from(col_exps_u32[j] as i32)))
        })
    }

    #[inline(always)]
    fn solve_ls_mat_core(
        a: MatRef<'_, f64>,
        b: MatRef<'_, f64>,
        tol: f64,
        mut out: MatMut<'_, f64>,
        layout: SolveLsLayout,
        frame: WorkspaceFrame<'_>,
    ) -> Result<()> {
        let m = a.nrows();
        let p = a.ncols();
        let nrhs = b.ncols();
        let (panel, frame) = frame.try_alloc::<f64>(layout.panel_len)?;
        let (work_a, work_b) = panel.split_at_mut(layout.a_elems);
        let (scales, frame) = frame.try_alloc::<f64>(p)?;
        let (col_exps_u32, frame) = frame.try_alloc::<u32>(p)?;
        let (rhs_shifts_u32, frame) = frame.try_alloc::<u32>(nrhs)?;

        if scaling::equilibrate(a, layout.ordinary, work_a, &mut |j, scale, exp| {
            scales[j] = scale;
            col_exps_u32[j] = exp as u32;
        })? {
            let scratch = frame.try_alloc::<f64>(layout.extra)?.0;
            return Self::solve_ls_mat_wide(
                a,
                b,
                tol,
                out,
                work_a,
                (scales, col_exps_u32),
                scratch,
            );
        }
        // A contiguous response can be scaled as it is packed. Keep
        // strided input in the original workspace-first order.
        for (j, rhs) in work_b.chunks_exact_mut(m).enumerate() {
            let shift = if let Some((src, stride)) = b.try_strided_col_major() {
                let start = j * stride;
                let src = &src[start..start + m];
                let shift = rhs_shift(src.iter().copied(), true).unwrap_or(0);
                crate::qr::copy_rhs_slice(src, shift, rhs);
                shift
            } else {
                scaling::copy_column(b, j, rhs);
                let shift = rhs_shift(rhs.iter().copied(), true).unwrap_or(0);
                scaling::shift_column(rhs, shift);
                shift
            };
            rhs_shifts_u32[j] = shift as u32;
        }

        panel::factor(m, p, panel, None)?;
        let (work_a, work_b) = panel.split_at_mut(layout.a_elems);
        Self::check_rank_diag(work_a, m, p, tol)?;
        for (j, rhs) in work_b.chunks_exact_mut(m).enumerate() {
            let sol = &mut rhs[..p];
            panel::solve(
                work_a,
                m,
                sol,
                scales
                    .iter()
                    .zip(col_exps_u32.iter())
                    .map(|(&scale, &exp)| (scale, exp as i32)),
                rhs_shifts_u32[j] as i32,
                "solve_ls_mat_into",
            )?;
            for (i, &x) in sol.iter().enumerate() {
                out[(i, j)] = x;
            }
        }
        Ok(())
    }
}

/// Compute a thin orthonormal column basis $Q \in \mathbb{R}^{m \times r}$ ($r \le \min(m, n)$)
/// spanning the numerical column space of `a` via column-pivoted Householder QR with compact-WY
/// BLAS-3 basis accumulation.
///
/// Pivoted diagonal entries satisfying $|R_{jj}| \le \text{tol} \cdot |R_{00}|$ are treated as
/// numerically dependent and truncated (returning an $m \times 0$ matrix when `a` is identically
/// zero). Pass `tol = 0.0` to retain all nonzero independent directions.
///
/// Guarantees $\|Q^\top Q - I_r\|_F \le O(r \varepsilon_{\text{mach}})$.
///
/// # Errors
///
/// Returns [`Error::InvalidInput`] if `a` is empty or `tol < 0.0`, [`Error::NonFiniteInput`] if
/// `a` or `tol` contains non-finite values, or [`Error::AllocationFailed`] /
/// [`Error::NumericalInstability`] on allocation or overflow failure.
pub fn orthonormal_basis(a: MatRef<'_, f64>, tol: f64) -> Result<Mat<f64>> {
    validate_non_empty_mat(a)?;
    validate_finite_mat_named("a", a)?;
    validate_tolerance("tol", tol)?;

    let m = a.nrows();
    let n = a.ncols();
    let k = m.min(n);

    let mut qr = Mat::<f64>::try_zeros(m, n)?;
    qr.as_mut().copy_from(a)?;
    if scale_design(&mut qr)?.is_none() {
        return Mat::<f64>::try_zeros(m, 0);
    }
    let mut taus = vec![0.0_f64; k];
    let mut ws = Workspace::new();
    let rank = factor_pivoted_columns(
        &mut qr,
        &mut taus,
        None,
        tol,
        linearspan_core::Par::Seq,
        &mut ws,
    )?;

    if rank == 0 {
        return Mat::<f64>::try_zeros(m, 0);
    }

    // Accumulate thin Q = H_0 H_1 ... H_{rank-1} [I_rank; 0] backwards using compact-WY blocks.
    let mut q = Mat::<f64>::try_zeros(m, rank)?;
    for i in 0..rank {
        q[(i, i)] = 1.0;
    }

    let par = auto_gemm_par(m, rank, rank);
    let mut t_mat = Mat::<f64>::try_zeros(WY_NB.min(rank), WY_NB.min(rank))?;

    let mut b1 = rank;
    while b1 > 0 {
        let b0 = b1.saturating_sub(WY_NB);
        let kb = b1 - b0;
        let v_blk = qr.as_ref().submatrix(b0, b0, m - b0, kb)?;
        let mut t_blk = t_mat.as_mut().submatrix_mut(0, 0, kb, kb)?;
        build_block_householder_t(v_blk, &taus[b0..b1], t_blk.reborrow_mut(), &mut ws)?;
        let q_sub = q.as_mut().submatrix_mut(b0, b0, m - b0, rank - b0)?;
        apply_block_householder_left_in_place(v_blk, t_blk.as_ref(), q_sub, par, &mut ws)?;
        b1 = b0;
    }

    Ok(q)
}

#[cfg(test)]
mod tests {
    use linearspan_blas::{gemm, gemv};
    use linearspan_core::{Col, Error, Mat, Par, Workspace, frobenius_norm, l2_norm};

    use super::{SmallQr, WeightedMgsBasis, orthonormal_basis, weighted_mgs_project};

    #[test]
    fn small_qr_recovers_exact_ols_handles_column_scaling_and_rejects_rank_deficiency() {
        let m = 40;
        let p = 5;
        // Columns spanning 12 orders of magnitude to verify column equilibration.
        let col_scales = [1.0, 1e6, 1e-6, 1e3, 1e-3];
        let a = Mat::from_fn(m, p, |i, j| {
            let t = (i as f64 + 1.0) / (m as f64);
            let base = if j == 0 {
                1.0
            } else {
                t.powi(j as i32) + 0.1 * ((i * (j + 2)) as f64).sin()
            };
            base * col_scales[j]
        });
        let beta_true = Col::from_slice(&[2.5, -1.5e-6, 3.2e6, -0.7e-3, 1.1e3]);
        let y_clean = gemv(a.as_ref(), beta_true.as_slice()).unwrap();

        let mut ws = Workspace::new();
        let mut out = Col::<f64>::zeros(p);
        SmallQr::solve_ls_into(
            a.as_ref(),
            y_clean.as_ref(),
            SmallQr::DEFAULT_RANK_TOL,
            out.as_mut(),
            &mut ws,
        )
        .unwrap();

        for j in 0..p {
            let rel = (out[j] - beta_true[j]).abs() / beta_true[j].abs().max(1.0);
            assert!(rel <= 1e-11, "col {j}: rel={rel:.3e}");
        }

        // Owned factor + reusable solve matches one-shot solve_ls_into.
        let qr = SmallQr::factor(a.as_ref(), SmallQr::DEFAULT_RANK_TOL).unwrap();
        let out2 = qr.solve_ls(y_clean.as_ref()).unwrap();
        for j in 0..p {
            assert!((out2[j] - out[j]).abs() <= 1e-13 * out[j].abs().max(1.0));
        }

        // Strict rank-deficiency rejection (col 2 = 2 * col 0 - 3 * col 1).
        let rank_def = Mat::from_fn(12, 3, |i, j| match j {
            0 => 1.0,
            1 => i as f64,
            _ => 2.0 - 3.0 * (i as f64),
        });
        let rhs_12 = Col::from_fn(12, |i| (i as f64) * 0.5);
        let mut out3 = Col::<f64>::zeros(3);
        assert!(matches!(
            SmallQr::solve_ls_into(
                rank_def.as_ref(),
                rhs_12.as_ref(),
                SmallQr::DEFAULT_RANK_TOL,
                out3.as_mut(),
                &mut ws,
            ),
            Err(Error::SingularMatrix { .. })
        ));
    }

    #[test]
    fn small_qr_matches_prescaled_blas_across_layouts_and_short_tails() {
        use crate::{pow2_f64, qr::apply_householder_to_slice};
        use linearspan_blas::{householder_reflector, trsv_upper_in_place};
        use linearspan_core::MatRef;

        let mut ws = Workspace::new();
        for m in 1..=super::SHORT_ROWS + 1 {
            let p = m.min(4 + m % 4);
            let scale = |j: usize| [pow2_f64(-120), pow2_f64(199), 1., 2.][j % 4];
            let entry = |i: usize, j: usize| {
                if i == j {
                    1.75
                } else if (i + j).is_multiple_of(3) {
                    -0.
                } else {
                    ((i * 17 + j * 11 + 3) as f64).sin() * 0.125
                }
            };
            let a = Mat::from_fn(m, p, |i, j| entry(i, j) * scale(j));
            let rows = Mat::from_fn_row_major(m, p, |i, j| a[(i, j)]);
            // The diagonal determines each pre-scale exactly. Both RHS
            // columns have zero exponent shift.
            let b = Mat::from_fn_row_major(m, 2, |i, j| 1. + ((i + j) % 8) as f64 / 8.);
            let mut reference = Mat::from_fn(m, p, entry);
            let panel = reference.try_as_col_major_slice_mut().unwrap();
            let mut norms = Vec::new();
            for col in panel.chunks_exact_mut(m) {
                let norm = l2_norm(col);
                norms.push(norm);
                for x in col {
                    *x /= norm;
                }
            }
            let mut rhs = Mat::from_fn(m, 2, |i, j| b[(i, j)]);
            let rhs = rhs.try_as_col_major_slice_mut().unwrap();
            for j in 0..p {
                let (left, right) = panel.split_at_mut((j + 1) * m);
                let pivot = &mut left[j * m + j..];
                let (beta, tau) = householder_reflector(pivot);
                for col in right.chunks_exact_mut(m).chain(rhs.chunks_exact_mut(m)) {
                    apply_householder_to_slice(tau, &pivot[1..], &mut col[j..]).unwrap();
                }
                pivot[0] = beta;
            }
            let r = MatRef::from_strided_slice(panel, p, p, 1, m).unwrap();
            for y in rhs.chunks_exact_mut(m) {
                trsv_upper_in_place(r, &mut y[..p]).unwrap();
            }
            let padded = Mat::from_fn(m + 2, p, |i, j| {
                if (1..=m).contains(&i) {
                    a[(i - 1, j)]
                } else {
                    f64::NAN
                }
            });
            let padded_rows = Mat::from_fn_row_major(m, p + 2, |i, j| {
                if (1..=p).contains(&j) {
                    a[(i, j - 1)]
                } else {
                    f64::NAN
                }
            });
            for design in [
                a.as_ref(),
                rows.as_ref(),
                padded.as_ref().subrows(1, m).unwrap(),
                padded_rows.as_ref().subcols(1, p).unwrap(),
            ] {
                let mut out = Mat::<f64>::zeros_row_major(p, 2);
                SmallQr::solve_ls_mat_into(design, b.as_ref(), 1e-12, out.as_mut(), &mut ws)
                    .unwrap();
                let factor = SmallQr::factor(design, 1e-12).unwrap();
                for k in 0..2 {
                    let y = Col::from_fn(m, |i| b[(i, k)]);
                    let got = factor.solve_ls(y.as_ref()).unwrap();
                    for j in 0..p {
                        let expected = rhs[k * m + j] / norms[j] / scale(j);
                        assert_eq!(got[j].to_bits(), expected.to_bits(), "owned {m}x{p}");
                        assert_eq!(out[(j, k)].to_bits(), expected.to_bits(), "reuse {m}x{p}");
                    }
                }
            }
        }
    }

    #[test]
    fn packed_groups_match_strided_responses_across_extreme_shifts() {
        let mut ws = Workspace::new();
        for (m, p) in [(11, 8), (19, 9), (27, 14), (64, 31)] {
            let rows = Mat::from_fn_row_major(m, p, |i, j| {
                if i == j {
                    1.
                } else if i + 1 == j {
                    -0.125
                } else {
                    -0.
                }
            });
            let columns = Mat::from_fn(m, p, |i, j| rows[(i, j)]);
            let mut rhs = Mat::from_fn(m + 2, 4, |i, j| {
                if i == 0 || i == m + 1 {
                    return f64::NAN;
                }
                let x = 1. + (i % 5) as f64;
                match j {
                    0 => x * crate::pow2_f64(1010),
                    1 => x * f64::from_bits(1 << 18),
                    2 => -0.,
                    _ => -x,
                }
            });
            let packed = rhs.as_ref().subrows(1, m).unwrap();
            let strided = Mat::from_fn_row_major(m, 4, |i, j| packed[(i, j)]);
            let mut expected = Mat::zeros(p, 4);
            SmallQr::solve_ls_mat_into(
                columns.as_ref(),
                strided.as_ref(),
                1e-12,
                expected.as_mut(),
                &mut ws,
            )
            .unwrap();
            let mut actual = Mat::zeros_row_major(p, 4);
            SmallQr::solve_ls_mat_into(rows.as_ref(), packed, 1e-12, actual.as_mut(), &mut ws)
                .unwrap();
            let factor = SmallQr::factor(rows.as_ref(), 1e-12).unwrap();
            for j in 0..4 {
                let y = Col::from_fn(m, |i| packed[(i, j)]);
                let owned = factor.solve_ls(y.as_ref()).unwrap();
                for i in 0..p {
                    assert_eq!(expected[(i, j)].to_bits(), actual[(i, j)].to_bits());
                    if j == 2 {
                        // Solving from a factor short-circuits a zero response
                        // to +0. The fused solve retains its sign on this R.
                        assert_eq!(actual[(i, j)].to_bits(), (-0.0_f64).to_bits());
                        assert_eq!(owned[i].to_bits(), 0);
                    } else {
                        assert_eq!(expected[(i, j)].to_bits(), owned[i].to_bits());
                    }
                }
            }
            rhs[(m, 1)] = f64::INFINITY;
            rhs[(1, 2)] = f64::NAN;
            let result = SmallQr::solve_ls_mat_into(
                rows.as_ref(),
                rhs.as_ref().subrows(1, m).unwrap(),
                1e-12,
                actual.as_mut(),
                &mut ws,
            );
            assert!(matches!(
                result,
                Err(Error::NonFiniteInput { name, index }) if name == "b" && index == 2 * m - 1
            ));
        }
    }

    #[test]
    fn small_qr_preserves_individual_rhs_bits_and_rounds_coefficients_once() {
        let tiny = f64::from_bits(1);
        let mut ws = Workspace::new();
        // Every system is diagonal, so one correctly rounded division is
        // an independent oracle, even at a subnormal boundary.
        for (d, rhs) in [
            ([1e300, 1e-300], [1e300, 1e-300]),
            ([1., 1.], [f64::MAX, tiny]),
            ([f64::MAX, 3. * tiny], [f64::MAX, tiny]),
            ([f64::MAX, 9. * tiny], [f64::MAX, 5. * tiny]),
            ([1.5 * crate::pow2_f64(1023), 1.], [2.0_f64.next_up(), 1.]),
            ([0.75, 1.], [f64::MAX * 0.75, tiny]),
        ] {
            let a = Mat::from_fn_row_major(2, 2, |i, j| if i == j { d[i] } else { 0. });
            let factor = SmallQr::factor(a.as_ref(), 1e-12).unwrap();
            let b = Mat::from_fn_row_major(2, 3, |i, j| [rhs[i], -rhs[i], d[i]][j]);
            let mut out = Mat::zeros(2, 3);
            SmallQr::solve_ls_mat_into(a.as_ref(), b.as_ref(), 1e-12, out.as_mut(), &mut ws)
                .unwrap();
            for j in 0..3 {
                let y = Col::from_slice(&[b[(0, j)], b[(1, j)]]);
                let x = factor.solve_ls(y.as_ref()).unwrap();
                let mut single = Col::zeros(2);
                SmallQr::solve_ls_into(a.as_ref(), y.as_ref(), 1e-12, single.as_mut(), &mut ws)
                    .unwrap();
                for i in 0..2 {
                    let want = b[(i, j)] / d[i];
                    assert!(want.is_finite() && want != 0.);
                    assert_eq!(out[(i, j)], want, "batch {d:?}, {rhs:?}, {j}");
                    assert_eq!(single[i], want, "single {d:?}, {rhs:?}, {j}");
                    assert_eq!(x[i], want, "factor {d:?}, {rhs:?}, {j}");
                }
            }
        }
    }

    #[test]
    fn small_qr_rejects_one_lost_nonzero_coefficient() {
        let a = Mat::from_row_major_slice(&[1., 0., 0., 2.], 2, 2).unwrap();
        let factor = SmallQr::factor(a.as_ref(), 1e-12).unwrap();
        let tiny = f64::from_bits(1);
        let mut ws = Workspace::new();
        let mut out = Col::zeros(2);
        for sign in [1., -1.] {
            let y = Col::from_slice(&[1., sign * tiny]);
            assert!(matches!(
                factor.solve_ls(y.as_ref()),
                Err(Error::NumericalInstability { .. })
            ));
            assert!(matches!(
                SmallQr::solve_ls_into(a.as_ref(), y.as_ref(), 1e-12, out.as_mut(), &mut ws),
                Err(Error::NumericalInstability { .. })
            ));
            let y = Col::from_slice(&[1., sign * 3. * tiny]);
            assert_eq!(factor.solve_ls(y.as_ref()).unwrap()[1], sign * 2. * tiny);
        }
    }

    #[test]
    fn small_qr_keeps_inclusive_rank_cutoff_and_canonical_input_error() {
        let mut a = Mat::from_fn_row_major(4, 4, |i, j| if i == j { 1. } else { 0. });
        let b = Col::from_slice(&[1., -1., 3., -2.]);
        let mut out = Col::<f64>::zeros(4);
        let mut ws = Workspace::new();
        let mut solve = |design: linearspan_core::MatRef<'_, f64>, tol| {
            SmallQr::solve_ls_into(design, b.as_ref(), tol, out.as_mut(), &mut ws)
        };
        let below = 0.5_f64.next_down();
        SmallQr::factor(a.as_ref(), below).unwrap();
        solve(a.as_ref(), below).unwrap();
        assert!(matches!(
            SmallQr::factor(a.as_ref(), 0.5),
            Err(Error::SingularMatrix { .. })
        ));
        assert!(matches!(
            solve(a.as_ref(), 0.5),
            Err(Error::SingularMatrix { .. })
        ));
        a[(0, 3)] = f64::NAN;
        a[(2, 1)] = f64::INFINITY;
        let err = Error::NonFiniteInput {
            name: "a".to_owned(),
            index: 6,
        };
        assert_eq!(SmallQr::factor(a.as_ref(), 0.).unwrap_err(), err);
        assert_eq!(solve(a.as_ref(), 0.).unwrap_err(), err);
    }

    #[test]
    fn orthonormal_basis_produces_orthonormal_columns_and_truncates_rank_deficiency() {
        let m = 50;
        let n = 12;
        let a_full = Mat::from_fn(m, n, |i, j| {
            let t = (i as f64 + 0.5) / (m as f64);
            ((j as f64 + 1.0) * core::f64::consts::PI * t).sin()
                + 0.25 * (((i * (j + 2) + j * j) as f64) * 0.37).cos()
        });
        let q = orthonormal_basis(a_full.as_ref(), 1e-12).unwrap();
        assert_eq!(q.shape(), (m, n));

        // ||Q^T Q - I||_F <= 1e-13.
        let qtq = gemm(q.as_ref().transpose(), q.as_ref(), Par::Seq).unwrap();
        let eye_err = Mat::from_fn(n, n, |i, j| qtq[(i, j)] - if i == j { 1.0 } else { 0.0 });
        assert!(frobenius_norm(eye_err.as_ref()).unwrap() <= 1e-13);

        // ||A - Q (Q^T A)||_F / ||A||_F <= 1e-13.
        let qta = gemm(q.as_ref().transpose(), a_full.as_ref(), Par::Seq).unwrap();
        let proj = gemm(q.as_ref(), qta.as_ref(), Par::Seq).unwrap();
        let span_err = Mat::from_fn(m, n, |i, j| a_full[(i, j)] - proj[(i, j)]);
        assert!(
            frobenius_norm(span_err.as_ref()).unwrap() / frobenius_norm(a_full.as_ref()).unwrap()
                <= 1e-13
        );

        // Rank-3 matrix embedded in 30 x 6 (with 3 collinear columns) returns exactly 3 columns.
        let a_rank3 = Mat::from_fn(30, 6, |i, j| {
            let c0 = 1.0;
            let c1 = (i as f64) * 0.1;
            let c2 = ((i as f64) * 0.3).sin();
            match j {
                0 => c0,
                1 => c1,
                2 => c2,
                3 => 2.0 * c0 - c1,
                4 => c1 + 3.0 * c2,
                _ => 0.0,
            }
        });
        let q3 = orthonormal_basis(a_rank3.as_ref(), 1e-12).unwrap();
        assert_eq!(q3.shape(), (30, 3));
        let q3tq3 = gemm(q3.as_ref().transpose(), q3.as_ref(), Par::Seq).unwrap();
        let err3 = Mat::from_fn(3, 3, |i, j| q3tq3[(i, j)] - if i == j { 1.0 } else { 0.0 });
        assert!(frobenius_norm(err3.as_ref()).unwrap() <= 1e-14);

        // Zero matrix returns m x 0.
        let zeros = Mat::<f64>::zeros(8, 4);
        assert_eq!(
            orthonormal_basis(zeros.as_ref(), 1e-12).unwrap().shape(),
            (8, 0)
        );
    }

    #[test]
    fn weighted_mgs_enforces_weighted_orthogonality_and_idempotence() {
        let m = 35;
        let k = 4;
        // Include an exact collinear 4th column (col 3 = 2*col 0 - col 1).
        let x = Mat::from_fn(m, k, |i, j| {
            let c0 = 1.0;
            let c1 = (i as f64) * 0.2 - 3.0;
            let c2 = ((i as f64) * 0.35).cos();
            match j {
                0 => c0,
                1 => c1,
                2 => c2,
                _ => 2.0 * c0 - c1,
            }
        });
        let weights: Vec<f64> = (0..m).map(|i| 0.5 + ((i % 7) as f64) * 0.4).collect();
        let basis = WeightedMgsBasis::build(
            x.as_ref(),
            Some(&weights),
            WeightedMgsBasis::DEFAULT_REL_TOL,
        )
        .unwrap();
        assert_eq!(basis.rank(), 3);
        assert_eq!(basis.kept_columns(), &[0, 1, 2]);

        // Verify Q^T W Q == I_3 to <= 1e-14.
        let q = basis.basis();
        for a in 0..3 {
            for b in 0..3 {
                let mut dot_w = 0.0_f64;
                for i in 0..m {
                    dot_w += weights[i] * q[(i, a)] * q[(i, b)];
                }
                let expected = if a == b { 1.0 } else { 0.0 };
                assert!((dot_w - expected).abs() <= 1e-14);
            }
        }

        // Weighted projection residuals satisfy X^T W e == 0 and projection is idempotent.
        let y: Vec<f64> = (0..m)
            .map(|i| ((i * 5 + 1) as f64).sin() * 3.0 + 1.5)
            .collect();
        let resid = weighted_mgs_project(
            x.as_ref(),
            Some(&weights),
            &y,
            WeightedMgsBasis::DEFAULT_REL_TOL,
        )
        .unwrap();
        for j in 0..k {
            let mut xw_e = 0.0_f64;
            for i in 0..m {
                xw_e += weights[i] * x[(i, j)] * resid[i];
            }
            assert!(xw_e.abs() <= 1e-12, "col {j}: x^T W e = {xw_e:.3e}");
        }
        let resid2 = basis.project_residual(resid.as_slice()).unwrap();
        for i in 0..m {
            assert!((resid2[i] - resid[i]).abs() <= 1e-14);
        }
    }

    #[test]
    fn qr_small_extreme_scales_subnormals_and_fail_closed_underflow() {
        // 1. Near-f64::MAX well-conditioned rank-2 matrix (`1e308` columns).
        let a_max = Mat::from_row_major_slice(
            &[
                1e308, 0.0, //
                1e308, 1e308, //
                1e308, -1e308, //
                1e308, 0.5e308,
            ],
            4,
            2,
        )
        .unwrap();
        let b_max = Col::from_slice(&[0.5e308, 0.0, 1.0e308, 0.25e308]); // x_true = [0.5, -0.5]
        let mut ws = Workspace::new();
        let mut out_max = Col::<f64>::zeros(2);
        SmallQr::solve_ls_into(
            a_max.as_ref(),
            b_max.as_ref(),
            SmallQr::DEFAULT_RANK_TOL,
            out_max.as_mut(),
            &mut ws,
        )
        .unwrap();
        assert!((out_max[0] - 0.5).abs() <= 1e-14);
        assert!((out_max[1] + 0.5).abs() <= 1e-14);

        let qr_max = SmallQr::factor(a_max.as_ref(), SmallQr::DEFAULT_RANK_TOL).unwrap();
        let out_max2 = qr_max.solve_ls(b_max.as_ref()).unwrap();
        assert!((out_max2[0] - 0.5).abs() <= 1e-14);
        assert!((out_max2[1] + 0.5).abs() <= 1e-14);

        // `orthonormal_basis` handles both `1e308` and deep subnormals (`f64::from_bits(1)`).
        let q_max = orthonormal_basis(a_max.as_ref(), 1e-12).unwrap();
        assert_eq!(q_max.shape(), (4, 2));
        let qtq_max = gemm(q_max.as_ref().transpose(), q_max.as_ref(), Par::Seq).unwrap();
        for i in 0..2 {
            for j in 0..2 {
                let exp = if i == j { 1.0 } else { 0.0 };
                assert!((qtq_max[(i, j)] - exp).abs() <= 1e-14);
            }
        }

        let s = f64::from_bits(1);
        let a_sub = Mat::from_row_major_slice(
            &[
                s,
                0.0, //
                s,
                s, //
                s,
                -s, //
                s,
                2.0 * s,
            ],
            4,
            2,
        )
        .unwrap();
        let q_sub = orthonormal_basis(a_sub.as_ref(), 1e-12).unwrap();
        assert_eq!(q_sub.shape(), (4, 2));
        let qtq_sub = gemm(q_sub.as_ref().transpose(), q_sub.as_ref(), Par::Seq).unwrap();
        for i in 0..2 {
            for j in 0..2 {
                let exp = if i == j { 1.0 } else { 0.0 };
                assert!((qtq_sub[(i, j)] - exp).abs() <= 1e-14);
            }
        }

        // `WeightedMgsBasis` preserves full rank 2 on `1e308` columns (never silently drops).
        let mgs_max =
            WeightedMgsBasis::build(a_max.as_ref(), None, WeightedMgsBasis::DEFAULT_REL_TOL)
                .unwrap();
        assert_eq!(mgs_max.rank(), 2);
        assert_eq!(mgs_max.kept_columns(), &[0, 1]);

        // 2. Unrepresentable underflow fails closed in `SmallQr` (both paths), while genuine
        // zero least-squares (`b` orthogonal to `col(A)`) returns `Ok([0.0, 0.0])`.
        let a_huge = Mat::from_row_major_slice(&[1e300, 0.0, 0.0, 1e300], 2, 2).unwrap();
        let b_tiny = Col::from_slice(&[1e-300, -1e-300]);
        assert!(matches!(
            SmallQr::solve_ls_into(
                a_huge.as_ref(),
                b_tiny.as_ref(),
                SmallQr::DEFAULT_RANK_TOL,
                out_max.as_mut(),
                &mut ws,
            ),
            Err(Error::NumericalInstability { .. })
        ));
        let qr_huge = SmallQr::factor(a_huge.as_ref(), SmallQr::DEFAULT_RANK_TOL).unwrap();
        assert!(matches!(
            qr_huge.solve_ls(b_tiny.as_ref()),
            Err(Error::NumericalInstability { .. })
        ));

        let a_ortho = Mat::from_row_major_slice(&[1.0, 0.0, 0.0, 1.0, 0.0, 0.0], 3, 2).unwrap();
        let b_perp = Col::from_slice(&[0.0, 0.0, 5.0]);
        SmallQr::solve_ls_into(
            a_ortho.as_ref(),
            b_perp.as_ref(),
            SmallQr::DEFAULT_RANK_TOL,
            out_max.as_mut(),
            &mut ws,
        )
        .unwrap();
        assert_eq!(out_max.as_slice(), &[0.0, 0.0]);
    }

    #[test]
    fn small_qr_solve_ls_with_frame_sizing_extreme_and_non_destructive() {
        use linearspan_core::{ColMut, ColRef, MatRef};

        assert_eq!(SmallQr::solve_ls_workspace_bytes(0, 5).unwrap(), 0);
        assert_eq!(SmallQr::solve_ls_workspace_bytes(5, 0).unwrap(), 0);
        assert!(matches!(
            SmallQr::solve_ls_workspace_bytes(usize::MAX, 2),
            Err(Error::AllocationFailed { align: 64, .. })
        ));

        // Ordinary design with caller-borrowed A, b, out inside a single Workspace::scope().
        let (m, p) = (25, 5);
        let solve_bytes = SmallQr::solve_ls_workspace_bytes(m, p).unwrap();
        let total_bytes = Workspace::bytes_for::<f64>(m * p).unwrap()
            + Workspace::bytes_for::<f64>(m).unwrap()
            + Workspace::bytes_for::<f64>(p).unwrap()
            + solve_bytes;
        let mut ws = Workspace::with_capacity_bytes(total_bytes).unwrap();
        let mut ref_ws = Workspace::new();

        let frame = ws.scope();
        let (a_buf, frame) = frame.try_alloc::<f64>(m * p).unwrap();
        let (b_buf, frame) = frame.try_alloc::<f64>(m).unwrap();
        let (out_buf, mut rem) = frame.try_alloc::<f64>(p).unwrap();
        for j in 0..p {
            for i in 0..m {
                let t = (i as f64 + 1.0) / (m as f64);
                a_buf[j * m + i] = if j == 0 {
                    1.0
                } else {
                    t.powi(j as i32) + 0.1 * ((i * (j + 2)) as f64).sin()
                };
            }
        }
        for (i, slot) in b_buf.iter_mut().enumerate() {
            *slot = 1.0 + 0.25 * (i as f64) + ((i as f64) * 0.3).cos();
        }
        let a_ref = MatRef::from_col_major_slice(a_buf, m, p).unwrap();
        let b_ref = ColRef::from_slice(b_buf);
        let mut ref_out = Col::<f64>::zeros(p);
        SmallQr::solve_ls_into(
            a_ref,
            b_ref,
            SmallQr::DEFAULT_RANK_TOL,
            ref_out.as_mut(),
            &mut ref_ws,
        )
        .unwrap();

        SmallQr::solve_ls_into_with_frame(
            a_ref,
            b_ref,
            SmallQr::DEFAULT_RANK_TOL,
            ColMut::from_slice_mut(out_buf),
            rem.reborrow(),
        )
        .unwrap();
        for j in 0..p {
            assert_eq!(out_buf[j].to_bits(), ref_out[j].to_bits());
        }

        // Non-destructive failure when frame is strictly smaller than needed.
        let mut out_guard = Col::from_slice(&[7.0; 5]);
        let mut tiny_ws = Workspace::with_capacity_bytes(64).unwrap();
        assert!(matches!(
            SmallQr::solve_ls_into_with_frame(
                a_ref,
                b_ref,
                SmallQr::DEFAULT_RANK_TOL,
                out_guard.as_mut(),
                tiny_ws.scope(),
            ),
            Err(Error::AllocationFailed { align: 64, .. })
        ));
        assert_eq!(out_guard.as_slice(), &[7.0; 5]);

        // Extreme-scale diag(1e300, 1e-300) and p=4 wide-scale subnormal design in exact frame.
        let tiny = f64::from_bits(1);
        let a_ext = Mat::from_row_major_slice(&[1e300, 0.0, 0.0, 1e-300], 2, 2).unwrap();
        let b_ext = Col::from_slice(&[1e300, 1e-300]);
        let mut out_ext = Col::zeros(2);
        let mut ws_ext =
            Workspace::with_capacity_bytes(SmallQr::solve_ls_workspace_bytes(2, 2).unwrap())
                .unwrap();
        SmallQr::solve_ls_into_with_frame(
            a_ext.as_ref(),
            b_ext.as_ref(),
            1e-12,
            out_ext.as_mut(),
            ws_ext.scope(),
        )
        .unwrap();
        assert_eq!(out_ext.as_slice(), &[1.0, 1.0]);

        // p = 4 exercises wide::scratch_len(4) > 0 with subnormal + huge entries.
        let h = crate::pow2_f64(900);
        let a_wide = Mat::from_fn(4, 4, |i, j| match (i, j) {
            (0, 0) => h,
            (1, 0 | 1) => tiny,
            (2, 2) => 1.0,
            (3, 3) => 2.0,
            _ => 0.0,
        });
        let b_wide = Col::from_slice(&[h, 2.0 * tiny, 3.0, 4.0]);
        let mut out_wide = Col::zeros(4);
        let wide_bytes = SmallQr::solve_ls_workspace_bytes(4, 4).unwrap();
        let mut ws_wide = Workspace::with_capacity_bytes(wide_bytes).unwrap();
        SmallQr::solve_ls_into_with_frame(
            a_wide.as_ref(),
            b_wide.as_ref(),
            0.0,
            out_wide.as_mut(),
            ws_wide.scope(),
        )
        .unwrap();
        assert_eq!(out_wide.as_slice(), &[1.0, 1.0, 3.0, 2.0]);
    }
}
