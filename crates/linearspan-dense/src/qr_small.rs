//! Small-batch zero-allocation Householder QR ([`SmallQr`]), thin orthonormal column-space
//! bases ([`orthonormal_basis`]), two-pass weighted Modified Gram-Schmidt projection
//! ([`WeightedMgsBasis`], [`weighted_mgs_project`]), and incremental/mergeable Givens QR
//! ([`GivensQrState`]).
//!
//! All hot-path routines (`SmallQr::solve_ls_into`, `WeightedMgsBasis::project_residual_in_place`,
//! `GivensQrState::push_row`, `GivensQrState::merge_in_place`, and `GivensQrState::solve_ls_into`)
//! perform strictly `0` heap allocations after warm-up and are 100% pure safe Rust.

mod panel;
pub(crate) use panel::{
    apply as apply_short, factor_packed, project_packed, reflector as short_reflector,
    solve_packed_upper,
};
mod scaling;
pub(crate) use scaling::ordinary_design;

use linearspan_blas::givens::apply_givens_pair;
use linearspan_blas::{
    apply_block_householder_left_in_place, build_block_householder_t, givens_rotation,
    trsv_upper_in_place,
};
use linearspan_core::{
    Col, ColMut, ColRef, Error, Mat, MatMut, MatRef, Result, Workspace, auto_gemm_par,
    validate_finite_mat_named, validate_finite_slice_named, validate_non_empty_mat,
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

/// Validate a non-negative finite tolerance parameter.
#[inline]
pub(crate) fn validate_tolerance(name: &str, tol: f64) -> Result<()> {
    if !tol.is_finite() {
        return Err(Error::NonFiniteInput {
            name: name.to_owned(),
            index: 0,
        });
    }
    if tol < 0.0 {
        return Err(Error::InvalidInput {
            detail: format!("`{name}` must be non-negative, got {tol}"),
        });
    }
    Ok(())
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
        let wide = scaling::equilibrate(a, ordinary, qr_flat, |j, scale, exp| {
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

    fn check_rank_diag(work_a: &[f64], m: usize, p: usize, tol: f64) -> Result<()> {
        let mut max_diag = 0.0_f64;
        for j in 0..p {
            let d = work_a[j * m + j].abs();
            if !d.is_finite() {
                return Err(Error::NumericalInstability {
                    detail: format!("SmallQr diagonal R[{j}, {j}] is non-finite"),
                });
            }
            if d > max_diag {
                max_diag = d;
            }
        }
        if max_diag <= 0.0 {
            return Err(Error::SingularMatrix {
                detail: "SmallQr factor has identically zero R diagonal".to_owned(),
            });
        }
        let rank_tol = tol * max_diag * (m as f64).sqrt();
        for j in 0..p {
            let d = work_a[j * m + j].abs();
            if d <= rank_tol {
                return Err(Error::SingularMatrix {
                    detail: format!(
                        "SmallQr rank-deficient at column {j}: |R[{j},{j}]| = {d:.3e} <= {rank_tol:.3e}"
                    ),
                });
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
            .solve(b.as_mat(), out.as_mat_mut(), scratch, |j| {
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
        Self::solve_ls_mat_into(a, b.as_mat(), tol, out.as_mat_mut(), ws)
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
        mut out: MatMut<'_, f64>,
        ws: &mut Workspace,
    ) -> Result<()> {
        validate_non_empty_mat(a)?;
        validate_tolerance("tol", tol)?;
        let m = a.nrows();
        let p = a.ncols();
        let nrhs = b.ncols();
        if b.nrows() != m {
            return Err(Error::DimensionMismatch {
                context: "SmallQr::solve_ls_mat_into rhs rows".to_owned(),
                expected: m,
                actual: b.nrows(),
            });
        }
        if out.nrows() != p {
            return Err(Error::DimensionMismatch {
                context: "SmallQr::solve_ls_mat_into out rows".to_owned(),
                expected: p,
                actual: out.nrows(),
            });
        }
        if out.ncols() != nrhs {
            return Err(Error::DimensionMismatch {
                context: "SmallQr::solve_ls_mat_into out cols".to_owned(),
                expected: nrhs,
                actual: out.ncols(),
            });
        }
        let ordinary = scaling::ordinary_design(a)?;
        validate_finite_mat_named("b", b)?;
        if m < p {
            return Err(Error::SingularMatrix {
                detail: format!(
                    "SmallQr requires full column rank (nrows={m} must be >= ncols={p})"
                ),
            });
        }
        if nrhs == 0 {
            return Ok(());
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
            .ok_or(Error::AllocationFailed {
                bytes: usize::MAX,
                align: 64,
            })?;

        let frame = ws.try_scope(bytes)?;
        let (panel, frame) = frame.try_alloc::<f64>(panel_len)?;
        let (work_a, work_b) = panel.split_at_mut(a_elems);
        let (scales, frame) = frame.try_alloc::<f64>(p)?;
        let (col_exps_u32, frame) = frame.try_alloc::<u32>(p)?;
        let (rhs_shifts_u32, frame) = frame.try_alloc::<u32>(nrhs)?;

        if scaling::equilibrate(a, ordinary, work_a, |j, scale, exp| {
            scales[j] = scale;
            col_exps_u32[j] = exp as u32;
        })? {
            panel::factor(m, p, work_a, None)?;
            Self::check_rank_diag(work_a, m, p, tol)?;
            let scratch = frame.try_alloc::<f64>(extra)?.0;
            return wide::Projection {
                a,
                qr: MatRef::from_col_major_slice(work_a, m, p)?,
                rank: p,
            }
            .solve(b, out, scratch, |j| {
                (j, Scaled::new(scales[j], i64::from(col_exps_u32[j] as i32)))
            });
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
        let (work_a, work_b) = panel.split_at_mut(a_elems);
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

/// Incremental Givens-QR least-squares state maintaining a row-major $(p + 1) \times (p + 1)$
/// upper-triangular augmented factor $R_{\text{aug}} = \begin{pmatrix} R & z \\ 0 & \rho \end{pmatrix}$
/// for stacked observations $[X, y]$.
///
/// Supports:
/// - $O(p^2)$ in-place row updates via [`Self::push_row`] and [`Self::push_weighted_row`] with
///   strictly `0` heap allocations;
/// - associative, subtraction-free $\approx \frac{2}{3} p^3$ merging of two upper-triangular
///   states via [`Self::merge_in_place`] / [`Self::merge`] (enabling sliding-window two-stack
///   rolling OLS and parallel chunk reduction);
/// - strictly `0`-allocation triangular back-substitution via [`Self::solve_ls_into`].
#[derive(Debug, Clone)]
pub struct GivensQrState {
    /// Row-major `(p + 1) x (p + 1)` upper-triangular augmented QR factor `[R, z; 0, rho]`.
    r_aug: Vec<f64>,
    /// Reusable length-`(p + 1)` row scratch buffer for zero-allocation `push_row` / `merge_in_place`.
    scratch: Vec<f64>,
    /// Number of predictor columns `p`.
    ncols: usize,
    /// Number of pushed/merged rows.
    n_obs: usize,
}

impl GivensQrState {
    /// Create an empty incremental Givens-QR state for `ncols` predictors ($p \ge 1$).
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidInput`] if `ncols == 0` or `(ncols + 1)^2` overflows `usize`.
    pub fn new(ncols: usize) -> Result<Self> {
        if ncols == 0 {
            return Err(Error::InvalidInput {
                detail: "GivensQrState::new requires ncols >= 1".to_owned(),
            });
        }
        let d = ncols.checked_add(1).ok_or_else(|| Error::InvalidInput {
            detail: format!("GivensQrState ncols ({ncols}) + 1 overflows usize"),
        })?;
        let r_len = d.checked_mul(d).ok_or_else(|| Error::InvalidInput {
            detail: format!("GivensQrState augmented dimension ({d} x {d}) overflows usize"),
        })?;
        Ok(Self {
            r_aug: vec![0.0_f64; r_len],
            scratch: vec![0.0_f64; d],
            ncols,
            n_obs: 0,
        })
    }

    /// Reset the state to zero observations while retaining allocated buffers (`0` allocations).
    #[inline]
    pub fn reset(&mut self) {
        self.r_aug.fill(0.0);
        self.n_obs = 0;
    }

    /// Number of predictor columns $p$.
    #[inline]
    #[must_use]
    pub const fn ncols(&self) -> usize {
        self.ncols
    }

    /// Total number of observation rows absorbed via pushes and merges.
    #[inline]
    #[must_use]
    pub const fn n_obs(&self) -> usize {
        self.n_obs
    }

    /// Zero-copy view of the $p \times p$ upper-triangular factor $R$.
    #[inline]
    #[must_use]
    pub fn r_factor(&self) -> MatRef<'_, f64> {
        let p = self.ncols;
        let d = p + 1;
        match MatRef::from_strided_slice(&self.r_aug, p, p, d, 1) {
            Ok(v) => v,
            Err(_) => MatRef::from_strided_slice(&[], 0, 0, 1, 1)
                .unwrap_or_else(|_| ColRef::from_slice(&[]).as_mat()),
        }
    }

    /// Residual Euclidean norm $|\rho| = \|y - X \hat{\beta}\|_2$ when full-rank.
    #[inline]
    #[must_use]
    pub fn residual_norm(&self) -> f64 {
        let p = self.ncols;
        let d = p + 1;
        self.r_aug[p * d + p].abs()
    }

    /// Residual sum of squares $\text{RSS} = \rho^2 = \|y - X \hat{\beta}\|_2^2$.
    #[inline]
    #[must_use]
    pub fn rss(&self) -> f64 {
        let rho = self.residual_norm();
        rho * rho
    }

    /// Rotate `self.scratch[start_col..d]` into `self.r_aug` in place using overflow-safe Givens
    /// rotations.
    fn rotate_scratch_in_place(&mut self, start_col: usize) {
        let d = self.ncols + 1;
        for k in start_col..d {
            let vk = self.scratch[k];
            if vk == 0.0 {
                continue;
            }
            let row_k = &mut self.r_aug[k * d..(k + 1) * d];
            let (c, s, r_kk) = givens_rotation(row_k[k], vk);
            row_k[k] = r_kk;
            for j in (k + 1)..d {
                (row_k[j], self.scratch[j]) = apply_givens_pair(c, s, row_k[j], self.scratch[j]);
            }
        }
    }

    /// Push a single unweighted observation row `(x_row, y)` into the upper-triangular factor in
    /// $O(p^2)$ time with strictly `0` heap allocations.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`] if `x_row.len() != self.ncols()`, or
    /// [`Error::NonFiniteInput`] if `x_row` or `y` contains non-finite values.
    pub fn push_row(&mut self, x_row: &[f64], y: f64) -> Result<()> {
        let p = self.ncols;
        if x_row.len() != p {
            return Err(Error::DimensionMismatch {
                context: "GivensQrState::push_row x_row length".to_owned(),
                expected: p,
                actual: x_row.len(),
            });
        }
        validate_finite_slice_named("x_row", x_row)?;
        if !y.is_finite() {
            return Err(Error::NonFiniteInput {
                name: "y".to_owned(),
                index: 0,
            });
        }
        self.scratch[..p].copy_from_slice(x_row);
        self.scratch[p] = y;
        self.rotate_scratch_in_place(0);
        self.n_obs += 1;
        Ok(())
    }

    /// Push a single weighted observation row `(sqrt(w) * x_row, sqrt(w) * y)` with $w \ge 0$ in
    /// $O(p^2)$ time with strictly `0` heap allocations.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`] if `x_row.len() != self.ncols()`,
    /// [`Error::InvalidInput`] if `weight < 0.0`, or [`Error::NonFiniteInput`] if `x_row`, `y`,
    /// or `weight` is non-finite.
    pub fn push_weighted_row(&mut self, x_row: &[f64], y: f64, weight: f64) -> Result<()> {
        let p = self.ncols;
        if x_row.len() != p {
            return Err(Error::DimensionMismatch {
                context: "GivensQrState::push_weighted_row x_row length".to_owned(),
                expected: p,
                actual: x_row.len(),
            });
        }
        validate_finite_slice_named("x_row", x_row)?;
        if !y.is_finite() {
            return Err(Error::NonFiniteInput {
                name: "y".to_owned(),
                index: 0,
            });
        }
        if !weight.is_finite() {
            return Err(Error::NonFiniteInput {
                name: "weight".to_owned(),
                index: 0,
            });
        }
        if weight < 0.0 {
            return Err(Error::InvalidInput {
                detail: format!(
                    "GivensQrState::push_weighted_row weight must be >= 0, got {weight}"
                ),
            });
        }
        if weight == 0.0 {
            return Ok(());
        }
        let sw = weight.sqrt();
        for (dst, &xi) in self.scratch[..p].iter_mut().zip(x_row.iter()) {
            let scaled = sw * xi;
            if !scaled.is_finite() {
                return Err(Error::NumericalInstability {
                    detail: "GivensQrState::push_weighted_row scaled x_row overflowed f64"
                        .to_owned(),
                });
            }
            *dst = scaled;
        }
        let sy = sw * y;
        if !sy.is_finite() {
            return Err(Error::NumericalInstability {
                detail: "GivensQrState::push_weighted_row scaled y overflowed f64".to_owned(),
            });
        }
        self.scratch[p] = sy;
        self.rotate_scratch_in_place(0);
        self.n_obs += 1;
        Ok(())
    }

    /// Associatively merge `other`'s upper-triangular augmented factor into `self` in place via
    /// band-aware Givens rotations ($\approx \frac{2}{3} p^3$ flops, strictly `0` heap
    /// allocations).
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`] if `self.ncols() != other.ncols()`.
    pub fn merge_in_place(&mut self, other: &Self) -> Result<()> {
        if self.ncols != other.ncols {
            return Err(Error::DimensionMismatch {
                context: "GivensQrState::merge_in_place ncols".to_owned(),
                expected: self.ncols,
                actual: other.ncols,
            });
        }
        if other.n_obs == 0 {
            return Ok(());
        }
        let d = self.ncols + 1;
        for r in 0..d {
            let row_start = r * d;
            let mut any_nz = false;
            for j in r..d {
                let val = other.r_aug[row_start + j];
                self.scratch[j] = val;
                if val != 0.0 {
                    any_nz = true;
                }
            }
            if any_nz {
                self.rotate_scratch_in_place(r);
            }
        }
        self.n_obs = self.n_obs.saturating_add(other.n_obs);
        Ok(())
    }

    /// Return a new [`GivensQrState`] equal to the associative merge of `self` and `other`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`] if `self.ncols() != other.ncols()`.
    pub fn merge(&self, other: &Self) -> Result<Self> {
        let mut merged = self.clone();
        merged.merge_in_place(other)?;
        Ok(merged)
    }

    /// Solve $R \beta = z$ into `out` with strictly `0` heap allocations.
    ///
    /// Fails closed with [`Error::SingularMatrix`] if fewer than `p` observations have been
    /// absorbed or if any diagonal entry satisfies $|R_{jj}| \le \text{tol} \cdot \max_k |R_{kk}|$.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidInput`] if `tol < 0.0`, [`Error::NonFiniteInput`] if `tol` is
    /// non-finite, [`Error::DimensionMismatch`] if `out.len() != self.ncols()`,
    /// [`Error::SingularMatrix`] if rank-deficient, or [`Error::NumericalInstability`] on
    /// overflow.
    pub fn solve_ls_into(&self, tol: f64, mut out: ColMut<'_, f64>) -> Result<()> {
        validate_tolerance("tol", tol)?;
        let p = self.ncols;
        let d = p + 1;
        if out.len() != p {
            return Err(Error::DimensionMismatch {
                context: "GivensQrState::solve_ls_into out length".to_owned(),
                expected: p,
                actual: out.len(),
            });
        }
        if self.n_obs < p {
            return Err(Error::SingularMatrix {
                detail: format!(
                    "GivensQrState has only {} observation(s), fewer than ncols={p}",
                    self.n_obs
                ),
            });
        }

        let mut max_diag = 0.0_f64;
        for j in 0..p {
            let diag = self.r_aug[j * d + j].abs();
            if !diag.is_finite() {
                return Err(Error::NumericalInstability {
                    detail: format!("GivensQrState diagonal R[{j},{j}] is non-finite"),
                });
            }
            if diag > max_diag {
                max_diag = diag;
            }
        }
        if max_diag <= 0.0 {
            return Err(Error::SingularMatrix {
                detail: "GivensQrState R diagonal is identically zero".to_owned(),
            });
        }
        let thresh = tol * max_diag;
        for j in 0..p {
            let diag = self.r_aug[j * d + j].abs();
            if diag <= thresh {
                return Err(Error::SingularMatrix {
                    detail: format!(
                        "GivensQrState rank-deficient at column {j}: |R[{j},{j}]| = {diag:.3e} <= {thresh:.3e}"
                    ),
                });
            }
        }

        let out_slice = out.as_mut_slice();
        for (i, slot) in out_slice.iter_mut().enumerate() {
            *slot = self.r_aug[i * d + p];
        }
        let had_nonzero_z = out_slice.iter().any(|&v| v != 0.0);
        trsv_upper_in_place(self.r_factor(), out_slice)?;
        if out_slice.iter().any(|v| !v.is_finite()) {
            return Err(Error::NumericalInstability {
                detail: "GivensQrState::solve_ls_into produced non-finite solution".to_owned(),
            });
        }
        if had_nonzero_z && !out_slice.iter().any(|&v| v != 0.0) {
            return Err(Error::NumericalInstability {
                detail: "GivensQrState::solve_ls_into underflowed to zero".to_owned(),
            });
        }
        Ok(())
    }

    /// Solve $R \beta = z$ and return a newly allocated 64-byte aligned [`Col<f64>`].
    ///
    /// # Errors
    ///
    /// Propagates errors from [`Self::solve_ls_into`] or [`Error::AllocationFailed`].
    pub fn solve_ls(&self, tol: f64) -> Result<Col<f64>> {
        let mut out = Col::<f64>::try_zeros(self.ncols)?;
        self.solve_ls_into(tol, out.as_mut())?;
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use linearspan_blas::{gemm, gemv};
    use linearspan_core::{Col, Error, Mat, Par, Workspace, frobenius_norm, l2_norm};

    use super::{
        GivensQrState, SmallQr, WeightedMgsBasis, orthonormal_basis, weighted_mgs_project,
    };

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
    fn givens_qr_push_and_merge_match_batch_qr_to_1e_12() {
        let m = 80;
        let p = 6;
        let a = Mat::from_fn(m, p, |i, j| {
            if j == 0 {
                1.0
            } else {
                let t = ((i as f64) - 40.0) / 40.0;
                t.powi(j as i32) + 0.15 * ((i * (j + 1)) as f64).sin()
            }
        });
        let beta_true = Col::from_slice(&[1.2, -0.8, 0.45, -0.3, 0.2, 0.1]);
        let noise: Vec<f64> = (0..m).map(|i| 0.05 * ((i * 11 + 3) as f64).cos()).collect();
        let y_clean = gemv(a.as_ref(), beta_true.as_slice()).unwrap();
        let y = Col::from_fn(m, |i| y_clean[i] + noise[i]);

        // Batch reference via SmallQr.
        let mut ws = Workspace::new();
        let mut beta_batch = Col::<f64>::zeros(p);
        SmallQr::solve_ls_into(
            a.as_ref(),
            y.as_ref(),
            SmallQr::DEFAULT_RANK_TOL,
            beta_batch.as_mut(),
            &mut ws,
        )
        .unwrap();
        let fitted = gemv(a.as_ref(), beta_batch.as_slice()).unwrap();
        let true_resid: Vec<f64> = (0..m).map(|i| y[i] - fitted[i]).collect();
        let batch_rss = l2_norm(&true_resid).powi(2);

        // 1. Sequential push_row over all m rows.
        let mut seq_state = GivensQrState::new(p).unwrap();
        let mut row = vec![0.0_f64; p];
        for i in 0..m {
            for (j, slot) in row.iter_mut().enumerate() {
                *slot = a[(i, j)];
            }
            seq_state.push_row(&row, y[i]).unwrap();
        }
        assert_eq!(seq_state.n_obs(), m);
        let beta_seq = seq_state.solve_ls(1e-12).unwrap();
        for j in 0..p {
            assert!(
                (beta_seq[j] - beta_batch[j]).abs() <= 1e-12,
                "seq push mismatch at {j}: {} vs {}",
                beta_seq[j],
                beta_batch[j]
            );
        }
        assert!((seq_state.rss() - batch_rss).abs() <= 1e-12);

        // 2. Two-stack split & associative merge across 3 disjoint chunks.
        let mut s1 = GivensQrState::new(p).unwrap();
        let mut s2 = GivensQrState::new(p).unwrap();
        let mut s3 = GivensQrState::new(p).unwrap();
        for i in 0..m {
            for (j, slot) in row.iter_mut().enumerate() {
                *slot = a[(i, j)];
            }
            if i < 23 {
                s1.push_row(&row, y[i]).unwrap();
            } else if i < 57 {
                s2.push_row(&row, y[i]).unwrap();
            } else {
                s3.push_row(&row, y[i]).unwrap();
            }
        }
        let mut merged = s1.merge(&s2).unwrap();
        merged.merge_in_place(&s3).unwrap();
        assert_eq!(merged.n_obs(), m);
        let beta_merged = merged.solve_ls(1e-12).unwrap();
        for j in 0..p {
            assert!(
                (beta_merged[j] - beta_batch[j]).abs() <= 1e-12,
                "merged mismatch at {j}: {} vs {}",
                beta_merged[j],
                beta_batch[j]
            );
        }
        assert!((merged.rss() - batch_rss).abs() <= 1e-12);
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

        // 3. `GivensQrState::push_weighted_row` overflow fails closed atomically without mutating
        // state, and `solve_ls_into` fails closed on unrepresentable underflow.
        let mut g_ovf = GivensQrState::new(2).unwrap();
        assert!(matches!(
            g_ovf.push_weighted_row(&[1e200, 1.0], 1.0, 1e300),
            Err(Error::NumericalInstability { .. })
        ));
        assert_eq!(g_ovf.n_obs(), 0);

        let mut g_udf = GivensQrState::new(2).unwrap();
        g_udf.push_row(&[1e300, 0.0], 1e-300).unwrap();
        g_udf.push_row(&[0.0, 1e300], -1e-300).unwrap();
        assert!(matches!(
            g_udf.solve_ls(1e-12),
            Err(Error::NumericalInstability { .. })
        ));
    }
}
