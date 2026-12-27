//! Rank-revealing column-pivoted Householder QR factorization ([`ColPivQr`]) with an automatic
//! blocked BLAS-3 compact-WY unpivoted fast path, Drmač–Bujanović column-norm downdating, exact
//! power-of-two column equilibration, a bitwise-symmetric pivoted Gram inverse, $O(m r^2)$ compact-WY
//! leverage diagonal (`hat_diag`), and condition-preserving contrast score projections.

mod compact;
mod factor;
pub(crate) use factor::{factor_pivoted_columns, scale_design};
mod orthogonal;
mod panel_wy;
mod refine;
mod solve;
mod tpqrt;
mod tsqr;
mod unpivoted;
pub(crate) mod wide;
pub(crate) use solve::{copy_rhs_slice, rhs_shift};
pub use tpqrt::{
    merge_triangular_qr, merge_triangular_qr_into, triangular_qr_merge_workspace_bytes,
    triangular_qr_panel_workspace_bytes, update_triangular_qr_panel_in_place,
};
pub use unpivoted::{UnpivotedQr, UnpivotedQrBuffer};
pub(crate) mod weighted;

use std::sync::OnceLock;

use linearspan_blas::{axpy, blas1::ordered_dot};
use linearspan_core::{Execution, Mat, MatRef, Par, Result, Workspace, auto_factor_par};

/// Maximum block size for BLAS-3 compact-WY Householder panels in [`ColPivQr`].
#[cfg(not(miri))]
const QR_NB: usize = 48;
#[cfg(miri)]
const QR_NB: usize = 16;

/// Default relative rank threshold $\max(m, p) \cdot \varepsilon_{\text{mach}}$.
#[inline]
fn default_rel_tol(nrows: usize, ncols: usize) -> f64 {
    (nrows.max(ncols) as f64) * f64::EPSILON
}

/// Apply single Householder reflector $H = I - \tau v v^\top$ ($v_0 = 1$, tail in `v_tail`) in
/// place to `x` (`x.len() == v_tail.len() + 1`).
#[inline]
pub(crate) fn apply_householder_to_slice(tau: f64, v_tail: &[f64], x: &mut [f64]) -> Result<()> {
    if tau == 0.0 || x.is_empty() {
        return Ok(());
    }
    let dot_tail = ordered_dot(v_tail, &x[1..])?;
    apply_householder_with_dot(tau, v_tail, x, dot_tail)
}

#[inline]
fn apply_householder_with_dot(
    tau: f64,
    v_tail: &[f64],
    x: &mut [f64],
    dot_tail: f64,
) -> Result<()> {
    let Some((x0, x_tail)) = x.split_first_mut() else {
        return Ok(());
    };
    let coeff = tau * (*x0 + dot_tail);
    *x0 -= coeff;
    if !x_tail.is_empty() {
        axpy(-coeff, v_tail, x_tail)?;
    }
    Ok(())
}

/// Rank-revealing QR factorization ($A \Pi = Q R$) with an automatic blocked BLAS-3 compact-WY
/// fast path, Drmač–Bujanović column-norm downdating, and optional power-of-two column
/// equilibration.
///
/// - Full-column-rank equilibrated factors retain an additional `m × p` matrix (8mp bytes)
///   for one step of residual refinement on nearly consistent systems, provided scaling
///   keeps nonzero entries above the smallest normal number. When scaling brings
///   an entry to that boundary or below, the factor retains the original matrix
///   instead and uses its active columns for projection, including at reduced rank.
/// - For $m \ge p$ the blocked fast path checks finite diagonals and requires
///   $\min_i |R_{ii}| > \max(10^{-8}, 10 \tau_{\text{rel}}) \max_i |R_{ii}|$.
///   At positive tolerance it also estimates whether columns remain separated
///   after pivoting, using upper bounds on the row norms of $R^{-1}$.
///   An inconclusive estimate selects the pivoted path.
/// - For a single panel the factor stores only the reflectors until
///   a block operation (e.g. `hat_diag`) first builds the compact-WY factors.
///   Subsequent operations reuse these blocks, including across threads.
/// - Whenever $m < p$, rank deficiency, zero columns, or ill-conditioning is detected, executes
///   full column-pivoted Householder QR with Drmač–Bujanović cancellation-guarded norm downdates.
/// - Rank-deficient least-squares systems (`solve_ls`, `solve_ls_mat`) follow the basic pivoted
///   solution convention (setting the $p - r$ dependent columns to `0.0`, matching LINPACK
///   `dqrdc2` and R `lm.fit`).
#[derive(Debug, Clone)]
pub struct ColPivQr {
    /// Column-major `m x p` factor storing scaled upper-triangular `\tilde{R}` on/above diagonal
    /// and unit-lower-trapezoidal Householder reflector tails strictly below diagonal.
    qr: Mat<f64>,
    /// In original column order, with the representation chosen at factorization.
    design: Option<Design>,
    /// Clean `k x p` (`k = min(m, p)`) upper-triangular factor `R` (strict lower triangle zeroed).
    r_mat: Mat<f64>,
    /// Compact-WY blocks. Single panels form T on the first block
    /// operation. Reusable buffers retain the allocation across factorizations.
    t_factors: OnceLock<Mat<f64>>,
    /// Householder scalar factors `\tau_0, ..., \tau_{k-1}`.
    taus: Vec<f64>,
    /// Forward column permutation `\pi`: column `j` of pivoted `A \Pi` is column `col_perm[j]` of `A`.
    col_perm: Vec<usize>,
    /// Per-column power-of-two scaling exponents `c_j` (`A[:, j] = 2^{c_j} \tilde{A}[:, j]`).
    col_exps: Vec<i32>,
    /// Whether per-column power-of-two equilibration (`factor_equilibrated*`) was requested.
    equilibrated: bool,
    nrows: usize,
    ncols: usize,
    rank: usize,
    effective_tol: f64,
}

#[derive(Clone, Debug, PartialEq)]
enum Design {
    Scaled(Mat<f64>),
    Original(Mat<f64>),
}

impl Design {
    fn into_matrix(self) -> Mat<f64> {
        match self {
            Self::Scaled(a) | Self::Original(a) => a,
        }
    }
}

/// Reusable factor and staging storage for repeated [`ColPivQr`] factorizations
/// of matrices with the same shape.
///
/// Start with [`Self::new`] or [`Default::default`]. Only a successful [`ColPivQr::factor_into`]
/// or [`ColPivQr::factor_equilibrated_into`] exposes a factor. Clone that factor
/// explicitly if it must survive the next factorization.
///
/// To avoid allocation in a loop, warm up the operations you plan to use.
/// A single panel can solve a vector from its reflectors alone. The first
/// block operation, such as [`ColPivQr::hat_diag`], may allocate compact-WY
/// factors. The buffer reuses that allocation on later factorizations of the same shape.
pub struct ColPivQrBuffer {
    output: ColPivQr,
    // On reuse, reclaim the previous design matrix before preparing the next one.
    spare: Mat<f64>,
    // Per-column squared norms for Pythagorean early-abort screening in `try_blocked_unpivoted`.
    col_sq: Vec<f64>,
}

impl ColPivQrBuffer {
    /// Creates an empty reusable buffer with no initial heap allocation.
    #[inline]
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}

impl core::fmt::Debug for ColPivQrBuffer {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("ColPivQrBuffer").finish_non_exhaustive()
    }
}

impl Default for ColPivQrBuffer {
    fn default() -> Self {
        Self {
            output: ColPivQr {
                qr: Mat::default(),
                design: None,
                r_mat: Mat::default(),
                t_factors: OnceLock::new(),
                taus: Vec::new(),
                col_perm: Vec::new(),
                col_exps: Vec::new(),
                equilibrated: false,
                nrows: 0,
                ncols: 0,
                rank: 0,
                effective_tol: 0.0,
            },
            spare: Mat::default(),
            col_sq: Vec::new(),
        }
    }
}

impl ColPivQr {
    /// Factor an already scaled or unscaled matrix without column equilibration.
    /// Pass `Some(tol)` for an explicit relative rank tolerance (for example,
    /// when factoring an already reduced triangular factor), or `None` for the
    /// default `max(m, p) * f64::EPSILON`.
    ///
    /// Reuse the same buffer and workspace across repeated factorizations.
    /// With [`Par::Seq`], one successful call (even on zeros) prepares all
    /// factorization paths for that shape. The workspace is immediately
    /// available for solves.
    ///
    /// # Errors
    ///
    /// Same errors as [`Self::factor_with_tol_and_par`]. On failure the caller
    /// can retry directly with the same buffer and workspace.
    pub fn factor_into<'r, 'exec>(
        a: MatRef<'_, f64>,
        tol: Option<f64>,
        par: impl Into<Execution<'exec>>,
        out: &'r mut ColPivQrBuffer,
        ws: &mut Workspace,
    ) -> Result<&'r Self> {
        par.into()
            .run(|par| out.compute(a, tol, par, false, ws, true))?;
        Ok(&out.output)
    }

    /// Factor with power-of-two column equilibration and the tolerance convention
    /// of [`Self::factor_into`]. Use this for unscaled matrices; callers whose
    /// columns are already scaled can use [`Self::factor_into`] to avoid
    /// redundant equilibration. Both variants share buffer and workspace capacity.
    ///
    /// # Errors
    ///
    /// Same errors as [`Self::factor_equilibrated_with_tol_and_par`]. Retry
    /// with the same buffer and workspace after any failure.
    pub fn factor_equilibrated_into<'r, 'exec>(
        a: MatRef<'_, f64>,
        tol: Option<f64>,
        par: impl Into<Execution<'exec>>,
        out: &'r mut ColPivQrBuffer,
        ws: &mut Workspace,
    ) -> Result<&'r Self> {
        par.into()
            .run(|par| out.compute(a, tol, par, true, ws, true))?;
        Ok(&out.output)
    }

    fn factor_impl(a: MatRef<'_, f64>, tol_rel: f64, par: Par, equilibrated: bool) -> Result<Self> {
        let mut out = ColPivQrBuffer::default();
        let (m, p) = a.shape();
        linearspan_core::arena::with_tls_workspace(|ws| {
            let mut run = |par| out.compute(a, Some(tol_rel), par, equilibrated, ws, false);
            // Repeated column updates and WY products share one pool entry.
            // Small designs have few parallel panels to amortize it.
            if par.partition_budget() > 1 && m >= p && p >= 4 && m.saturating_mul(p) >= 131_072 {
                par.with_batch(|batch| batch.run(run))
            } else {
                run(par)
            }
        })?;
        Ok(out.output)
    }

    /// Factor `a` ($m \times p$) with default relative rank tolerance
    /// $\max(m, p) \cdot \varepsilon_{\text{mach}}$ and automatic parallelism dispatch.
    ///
    /// # Errors
    ///
    /// Returns [`linearspan_core::Error::InvalidInput`] if `a` is empty,
    /// [`linearspan_core::Error::NonFiniteInput`] if `a` contains non-finite values, or
    /// [`linearspan_core::Error::AllocationFailed`] / [`linearspan_core::Error::NumericalInstability`].
    pub fn factor(a: MatRef<'_, f64>) -> Result<Self> {
        let tol_rel = default_rel_tol(a.nrows(), a.ncols());
        Self::factor_with_tol_and_par(a, tol_rel, auto_factor_par(a.nrows(), a.ncols()))
    }

    /// Factor `a` ($m \times p$) with an explicit relative rank tolerance `tol_rel`
    /// ($\tau_{\text{eff}} = \text{tol\_rel} \cdot \max_i |R_{ii}|$) and automatic parallelism.
    ///
    /// # Errors
    ///
    /// Returns [`linearspan_core::Error::InvalidInput`] if `a` is empty or `tol_rel < 0.0`,
    /// [`linearspan_core::Error::NonFiniteInput`] if `a` or `tol_rel` contains non-finite values,
    /// or [`linearspan_core::Error::AllocationFailed`] / [`linearspan_core::Error::NumericalInstability`].
    pub fn factor_with_tol(a: MatRef<'_, f64>, tol_rel: f64) -> Result<Self> {
        Self::factor_with_tol_and_par(a, tol_rel, auto_factor_par(a.nrows(), a.ncols()))
    }

    /// Factor `a` ($m \times p$) with default relative rank tolerance and explicit parallelism
    /// policy `par`.
    ///
    /// # Errors
    ///
    /// Returns [`linearspan_core::Error::InvalidInput`] if `a` is empty,
    /// [`linearspan_core::Error::NonFiniteInput`] if `a` contains non-finite values, or
    /// [`linearspan_core::Error::AllocationFailed`] / [`linearspan_core::Error::NumericalInstability`].
    pub fn factor_with_par(a: MatRef<'_, f64>, par: Par) -> Result<Self> {
        let tol_rel = default_rel_tol(a.nrows(), a.ncols());
        Self::factor_with_tol_and_par(a, tol_rel, par)
    }

    /// Factor `a` ($m \times p$) with explicit relative rank tolerance `tol_rel` and explicit
    /// parallelism policy `par`.
    ///
    /// # Errors
    ///
    /// Returns [`linearspan_core::Error::InvalidInput`] if `a` is empty or `tol_rel < 0.0`,
    /// [`linearspan_core::Error::NonFiniteInput`] if `a` or `tol_rel` contains non-finite values,
    /// or [`linearspan_core::Error::AllocationFailed`] / [`linearspan_core::Error::NumericalInstability`].
    pub fn factor_with_tol_and_par(a: MatRef<'_, f64>, tol_rel: f64, par: Par) -> Result<Self> {
        Self::factor_impl(a, tol_rel, par, false)
    }

    /// Factor `a` ($m \times p$) with power-of-two column equilibration
    /// $D = \operatorname{diag}(2^{c_0}, \dots, 2^{c_{p-1}})$. Rank selection
    /// uses the scaled columns. Solves and contrast projections account for $D$.
    ///
    /// A power-of-two shift preserves normal significands. A very small entry
    /// in the same column as a large one can become subnormal or round to zero.
    /// In that case least-squares solves use the retained original columns. The
    /// reported rank, pivot order and $R$ still describe the scaled design.
    ///
    /// Zero-norm columns retain unit scale ($2^0 = 1$) so rank-deficient and rank-0 design
    /// matrices factor cleanly without division by zero.
    ///
    /// # Errors
    ///
    /// Returns [`linearspan_core::Error::InvalidInput`] if `a` is empty,
    /// [`linearspan_core::Error::NonFiniteInput`] if `a` contains non-finite values, or
    /// [`linearspan_core::Error::AllocationFailed`] / [`linearspan_core::Error::NumericalInstability`].
    pub fn factor_equilibrated(a: MatRef<'_, f64>) -> Result<Self> {
        let tol_rel = default_rel_tol(a.nrows(), a.ncols());
        Self::factor_equilibrated_with_tol_and_par(
            a,
            tol_rel,
            auto_factor_par(a.nrows(), a.ncols()),
        )
    }

    /// Factor `a` ($m \times p$) with power-of-two column equilibration and explicit
    /// relative rank tolerance `tol_rel`.
    ///
    /// # Errors
    ///
    /// Returns [`linearspan_core::Error::InvalidInput`] if `a` is empty or `tol_rel < 0.0`,
    /// [`linearspan_core::Error::NonFiniteInput`] if `a` or `tol_rel` contains non-finite values,
    /// or [`linearspan_core::Error::AllocationFailed`] / [`linearspan_core::Error::NumericalInstability`].
    pub fn factor_equilibrated_with_tol(a: MatRef<'_, f64>, tol_rel: f64) -> Result<Self> {
        Self::factor_equilibrated_with_tol_and_par(
            a,
            tol_rel,
            auto_factor_par(a.nrows(), a.ncols()),
        )
    }

    /// Factor `a` ($m \times p$) with power-of-two column equilibration, default relative rank
    /// tolerance $\max(m, p) \cdot \varepsilon_{\text{mach}}$, and explicit parallelism policy `par`.
    ///
    /// # Errors
    ///
    /// Returns [`linearspan_core::Error::InvalidInput`] if `a` is empty,
    /// [`linearspan_core::Error::NonFiniteInput`] if `a` contains non-finite values, or
    /// [`linearspan_core::Error::AllocationFailed`] / [`linearspan_core::Error::NumericalInstability`].
    pub fn factor_equilibrated_with_par(a: MatRef<'_, f64>, par: Par) -> Result<Self> {
        let tol_rel = default_rel_tol(a.nrows(), a.ncols());
        Self::factor_equilibrated_with_tol_and_par(a, tol_rel, par)
    }

    /// Factor `a` ($m \times p$) with power-of-two column equilibration, explicit relative
    /// rank tolerance `tol_rel`, and explicit parallelism policy `par`.
    ///
    /// # Errors
    ///
    /// Returns [`linearspan_core::Error::InvalidInput`] if `a` is empty or `tol_rel < 0.0`,
    /// [`linearspan_core::Error::NonFiniteInput`] if `a` or `tol_rel` contains non-finite values,
    /// or [`linearspan_core::Error::AllocationFailed`] / [`linearspan_core::Error::NumericalInstability`].
    pub fn factor_equilibrated_with_tol_and_par(
        a: MatRef<'_, f64>,
        tol_rel: f64,
        par: Par,
    ) -> Result<Self> {
        Self::factor_impl(a, tol_rel, par, true)
    }

    /// Number of rows $m$ of the factored matrix.
    #[inline]
    #[must_use]
    pub const fn nrows(&self) -> usize {
        self.nrows
    }

    /// Number of columns $p$ of the factored matrix.
    #[inline]
    #[must_use]
    pub const fn ncols(&self) -> usize {
        self.ncols
    }

    /// Numerical rank $r \le \min(m, p)$ determined from the diagonal of $R$.
    /// Singular-value truncation in [`crate::ThinSvd`] can give a different rank.
    #[inline]
    #[must_use]
    pub const fn rank(&self) -> usize {
        self.rank
    }

    /// Returns `true` when the estimated rank equals the smaller dimension.
    ///
    /// A wide matrix can have full row rank and multiple least-squares
    /// solutions. To check for unique coefficients at the chosen tolerance,
    /// compare [`Self::rank`] with [`Self::ncols`].
    #[inline]
    #[must_use]
    pub const fn is_full_rank(&self) -> bool {
        let min_dim = if self.nrows < self.ncols {
            self.nrows
        } else {
            self.ncols
        };
        self.rank == min_dim
    }

    /// Effective absolute diagonal threshold applied to $|R_{ii}|$ for rank detection.
    #[inline]
    #[must_use]
    pub const fn tolerance(&self) -> f64 {
        self.effective_tol
    }

    /// Returns `true` if constructed via [`Self::factor_equilibrated`] (or its `_with_*` variants).
    #[inline]
    #[must_use]
    pub const fn is_equilibrated(&self) -> bool {
        self.equilibrated
    }

    /// Column pivot permutation $\pi$: `pivot_order()[j]` is the original column index placed at
    /// pivoted position `j`.
    #[inline]
    #[must_use]
    pub fn pivot_order(&self) -> &[usize] {
        &self.col_perm
    }

    /// Original column indices of the `rank()` linearly independent columns selected by pivoting.
    #[inline]
    #[must_use]
    pub fn independent_columns(&self) -> &[usize] {
        &self.col_perm[..self.rank]
    }

    /// Clean $\min(m, p) \times p$ upper-triangular factor $R$ (strict lower triangle zeroed).
    ///
    /// For [`Self::factor_equilibrated`], returns the column-equilibrated upper-triangular factor
    /// $\tilde{R}$ satisfying $(A D^{-1}) \Pi = Q \tilde{R}$ where $D = \operatorname{diag}(2^{c_j})$
    /// is given by [`Self::col_scale_exponents`].
    #[inline]
    #[must_use]
    pub fn r_factor(&self) -> MatRef<'_, f64> {
        self.r_mat.as_ref()
    }

    /// Per-column exponents $c_j$ in original order. Entry $(i,j)$ of the
    /// working design is $2^{-c_j} A_{ij}$ rounded to binary64.
    #[inline]
    #[must_use]
    pub fn col_scale_exponents(&self) -> &[i32] {
        &self.col_exps
    }
}

#[cfg(test)]
mod tests {
    use linearspan_blas::{gemm, gemv};
    use linearspan_core::{Col, Error, Mat, Par, Workspace, frobenius_norm, l2_norm};

    use super::ColPivQr;

    #[test]
    #[cfg(not(miri))]
    fn long_direct_panel_applies_compact_blocks_in_both_directions() {
        let (m, p) = (4097, 13);
        for dependent in [false, true] {
            let x = Mat::from_fn_row_major(m, p, |i, j| {
                let freq = if dependent && j == p / 2 { 1 } else { j + 1 };
                (core::f64::consts::PI * (i as f64 + 0.5) * freq as f64 / m as f64).cos()
            });
            let qr = ColPivQr::factor(x.as_ref()).unwrap();
            let rank = p - usize::from(dependent);
            assert_eq!(qr.rank(), rank);
            assert!(qr.t_factors.get().is_none());
            assert!(qr.wy(&mut Workspace::new()).unwrap().nrows() < rank);
            let rhs = x.as_ref().subcols(0, 8).unwrap();
            let solution = qr.solve_ls_mat(rhs).unwrap();
            let fit = gemm(x.as_ref(), solution.as_ref(), Par::Seq).unwrap();
            for j in 0..8 {
                for i in 0..m {
                    assert!((fit[(i, j)] - rhs[(i, j)]).abs() < 2e-12);
                }
            }
            let h = qr.hat_diag().unwrap();
            let mut h_ws = vec![0.; m];
            qr.hat_diag_into(&mut h_ws, Par::Seq, &mut Workspace::new())
                .unwrap();
            for i in 0..m {
                let expected = (0..p)
                    .filter(|&j| !dependent || j != p / 2)
                    .map(|j| x[(i, j)].powi(2))
                    .sum::<f64>()
                    * (2. / m as f64);
                assert!((h[i] - expected).abs() < 1e-14);
                assert!((h_ws[i] - expected).abs() < 1e-14);
            }
        }
    }

    #[test]
    fn blocked_fast_path_and_pivoted_path_match_on_well_conditioned_tall_design() {
        let m = 130;
        let p = 56; // > QR_NB (48) so multi-block compact-WY runs
        let x = Mat::from_fn(m, p, |i, j| {
            let t = (i as f64 + 0.5) / (m as f64);
            let freq = (j + 1) as f64;
            (freq * t * core::f64::consts::PI).cos()
                + if i == j { 2.5 } else { 0.0 }
                + 0.05 * (((i * 7 + j * 13) % 19) as f64 - 9.0)
        });
        let true_beta = Col::from_fn(p, |j| ((j as f64) * 0.37).sin() - 0.25);
        let y_clean_vec = gemv(x.as_ref(), true_beta.as_slice()).unwrap();
        let y = Col::from_fn(m, |i| y_clean_vec[i] + 1e-3 * ((i as f64) * 0.9).cos());

        let qr_blk = ColPivQr::factor_with_par(x.as_ref(), Par::Seq).unwrap();
        assert_eq!(qr_blk.rank(), p);
        assert!(qr_blk.is_full_rank());
        assert_eq!(qr_blk.pivot_order(), &(0..p).collect::<Vec<_>>()[..]);

        // tol_rel = 0.095 -> 10 * tol_rel = 0.95 forces full column-pivoted QR on the exact same matrix.
        let qr_piv = ColPivQr::factor_with_tol(x.as_ref(), 0.095).unwrap();
        assert_eq!(qr_piv.rank(), p);

        let b_blk = qr_blk.solve_ls(y.as_ref()).unwrap();
        let b_piv = qr_piv.solve_ls(y.as_ref()).unwrap();
        let diff: Vec<f64> = b_blk
            .as_slice()
            .iter()
            .zip(b_piv.as_slice().iter())
            .map(|(a, b)| a - b)
            .collect();
        assert!(
            l2_norm(&diff) <= 1e-12 * l2_norm(b_blk.as_slice()),
            "blocked vs pivoted LS diff = {:e}",
            l2_norm(&diff)
        );

        let b_wide = Mat::from_fn(m, 10, |i, c| y[i] * (c as f64 + 1.0) * 0.3 + (i % 5) as f64);
        let sol_wide_blk = qr_blk.solve_ls_mat(b_wide.as_ref()).unwrap();
        let sol_wide_piv = qr_piv.solve_ls_mat(b_wide.to_row_major().as_ref()).unwrap();
        for c in 0..10 {
            for j in 0..p {
                assert!((sol_wide_blk[(j, c)] - sol_wide_piv[(j, c)]).abs() <= 1e-11);
            }
        }

        let h_blk = qr_blk.hat_diag().unwrap();
        let h_piv = qr_piv.hat_diag().unwrap();
        let mut h_ws = vec![0.0_f64; m];
        let mut ws = Workspace::new();
        qr_blk.hat_diag_into(&mut h_ws, Par::Seq, &mut ws).unwrap();
        let xtx_inv = qr_blk.xtx_pinv().unwrap();
        let x_xtx_inv = gemm(x.as_ref(), xtx_inv.as_ref(), Par::Seq).unwrap();
        let hat_full = gemm(x_xtx_inv.as_ref(), x.as_ref().transpose(), Par::Seq).unwrap();
        let h_sum: f64 = h_blk.iter().sum();
        assert!((h_sum - p as f64).abs() <= 1e-11);
        for i in 0..m {
            assert!((h_blk[i] - hat_full[(i, i)]).abs() <= 1e-12);
            assert!((h_blk[i] - h_piv[i]).abs() <= 1e-12);
            assert!((h_blk[i] - h_ws[i]).abs() <= 1e-14);
        }

        let pinv_piv = qr_piv.xtx_pinv().unwrap();
        for j in 0..p {
            for i in 0..p {
                assert_eq!(xtx_inv[(i, j)].to_bits(), xtx_inv[(j, i)].to_bits());
                assert_eq!(pinv_piv[(i, j)].to_bits(), pinv_piv[(j, i)].to_bits());
                assert!((xtx_inv[(i, j)] - pinv_piv[(i, j)]).abs() <= 1e-11);
            }
        }

        let r_inv_t = qr_piv.r_inv_transpose().unwrap();
        let mtm = gemm(r_inv_t.as_ref().transpose(), r_inv_t.as_ref(), Par::Seq).unwrap();
        for j in 0..p {
            for i in 0..p {
                assert!((mtm[(i, j)] - xtx_inv[(i, j)]).abs() <= 1e-11);
            }
        }

        let left: Vec<f64> = (0..p).map(|j| ((j + 1) as f64) * 0.2 - 1.5).collect();
        let right: Vec<f64> = (0..p).map(|j| ((j * 3 + 2) as f64).cos()).collect();
        let bil = qr_piv.solve_xtx_inv_bilinear(&left, &right).unwrap();
        let xtx_inv_r = gemv(xtx_inv.as_ref(), &right).unwrap();
        let bil_ref: f64 = left.iter().zip(xtx_inv_r.iter()).map(|(a, b)| a * b).sum();
        assert!((bil - bil_ref).abs() <= 1e-11 * bil_ref.abs().max(1.0));

        let contrasts = Mat::from_fn(p, 4, |i, c| ((i * 5 + c * 3 + 1) as f64).sin());
        let mut z_out = Mat::<f64>::zeros(m, 4);
        qr_piv
            .solve_x_xtx_inv_contrasts(contrasts.as_ref(), z_out.as_mut())
            .unwrap();
        let z_ref = gemm(x_xtx_inv.as_ref(), contrasts.as_ref(), Par::Seq).unwrap();
        for c in 0..4 {
            let z_single = qr_piv
                .solve_x_xtx_inv_contrast(&(0..p).map(|r| contrasts[(r, c)]).collect::<Vec<_>>())
                .unwrap();
            for i in 0..m {
                assert!((z_out[(i, c)] - z_ref[(i, c)]).abs() <= 1e-11);
                assert!((z_single[i] - z_out[(i, c)]).abs() <= 1e-14);
            }
        }
    }

    #[test]
    fn rank_deficient_collinear_rank_zero_and_underdetermined_contracts() {
        let m = 12;
        let x_col = Mat::from_fn(m, 4, |i, j| {
            let c0 = 1.0;
            let c2 = (i as f64 - 5.5) * 0.4;
            match j {
                0 => c0,
                1 => 0.0,
                2 => c2,
                3 => 2.0 * c0 - 3.0 * c2,
                _ => 0.0,
            }
        });
        let y = Col::from_fn(m, |i| 4.0 - 1.5 * (i as f64 - 5.5) * 0.4);
        let qr = ColPivQr::factor(x_col.as_ref()).unwrap();
        assert_eq!(qr.rank(), 2);
        assert!(!qr.is_full_rank());
        assert_eq!(qr.independent_columns().len(), 2);

        let beta = qr.solve_ls(y.as_ref()).unwrap();
        let dep_cols = &qr.pivot_order()[2..];
        for &dc in dep_cols {
            assert_eq!(beta[dc], 0.0);
        }
        let fitted = gemv(x_col.as_ref(), beta.as_slice()).unwrap();
        for i in 0..m {
            assert!((fitted[i] - y[i]).abs() <= 1e-12);
        }

        let pinv = qr.xtx_pinv().unwrap();
        for j in 0..4 {
            for i in 0..4 {
                assert_eq!(pinv[(i, j)].to_bits(), pinv[(j, i)].to_bits());
            }
        }
        let xp = gemm(x_col.as_ref(), pinv.as_ref(), Par::Seq).unwrap();
        let hat = gemm(xp.as_ref(), x_col.as_ref().transpose(), Par::Seq).unwrap();
        let h_diag = qr.hat_diag().unwrap();
        for i in 0..m {
            assert!((h_diag[i] - hat[(i, i)]).abs() <= 1e-12);
        }

        assert!(matches!(
            qr.r_inv_transpose(),
            Err(Error::SingularMatrix { .. })
        ));
        assert!(matches!(
            qr.solve_xtx_inv_bilinear(&[1.0; 4], &[1.0; 4]),
            Err(Error::SingularMatrix { .. })
        ));
        assert!(matches!(
            qr.solve_x_xtx_inv_contrast(&[1.0; 4]),
            Err(Error::SingularMatrix { .. })
        ));

        let zero_mat = Mat::<f64>::zeros(7, 3);
        let qr_zero = ColPivQr::factor(zero_mat.as_ref()).unwrap();
        assert_eq!(qr_zero.rank(), 0);
        assert!(!qr_zero.is_full_rank());
        assert_eq!(qr_zero.hat_diag().unwrap(), vec![0.0; 7]);
        let sol_z = qr_zero
            .solve_ls(Col::from_slice(&[1.0; 7]).as_ref())
            .unwrap();
        assert_eq!(sol_z.as_slice(), &[0.0; 3]);
        let pinv_z = qr_zero.xtx_pinv().unwrap();
        assert_eq!(frobenius_norm(pinv_z.as_ref()).unwrap(), 0.0);

        let a_under = Mat::from_fn(4, 7, |i, j| {
            ((i * 5 + j * 3 + 1) as f64).sin() + if i == j { 2.0 } else { 0.0 }
        });
        let b_under = Col::from_slice(&[1.2, -0.7, 2.3, 0.5]);
        let qr_under = ColPivQr::factor(a_under.as_ref()).unwrap();
        assert_eq!(qr_under.rank(), 4);
        assert!(qr_under.is_full_rank());
        let x_under = qr_under.solve_ls(b_under.as_ref()).unwrap();
        let nonzeros = x_under.as_slice().iter().filter(|&&v| v != 0.0).count();
        assert!(nonzeros <= 4);
        let ax = gemv(a_under.as_ref(), x_under.as_slice()).unwrap();
        for i in 0..4 {
            assert!((ax[i] - b_under[i]).abs() <= 1e-12);
        }
    }

    #[test]
    fn lauchli_hilbert_equilibrated_extreme_scales_and_fail_closed_underflow() {
        let p_l = 6;
        let mu = 1e-7_f64;
        let lauchli = Mat::from_fn(p_l + 1, p_l, |i, j| {
            if i == 0 {
                1.0
            } else if i - 1 == j {
                mu
            } else {
                0.0
            }
        });
        let true_x = Col::from_fn(p_l, |j| (j + 1) as f64);
        let b_l = gemv(lauchli.as_ref(), true_x.as_slice()).unwrap();
        let qr_l = ColPivQr::factor(lauchli.as_ref()).unwrap();
        assert_eq!(qr_l.rank(), p_l);
        let sol_l = qr_l.solve_ls(b_l.as_ref()).unwrap();
        for j in 0..p_l {
            assert!(
                (sol_l[j] - true_x[j]).abs() <= 1e-8 * true_x[j],
                "Lauchli mismatch at {j}: got {} expected {}",
                sol_l[j],
                true_x[j]
            );
        }

        let n_h = 7;
        let hilb = Mat::from_fn(n_h, n_h, |i, j| 1.0 / ((i + j + 1) as f64));
        let x_h = Col::from_slice(&[1.0; 7]);
        let b_h = gemv(hilb.as_ref(), x_h.as_slice()).unwrap();
        let qr_h = ColPivQr::factor(hilb.as_ref()).unwrap();
        let sol_h = qr_h.solve_ls(b_h.as_ref()).unwrap();
        for j in 0..n_h {
            assert!((sol_h[j] - 1.0).abs() <= 1e-7);
        }

        let mixed = Mat::from_row_major_slice(
            &[
                1e-300, 1.0, 1e300, //
                2e-300, -1.0, 1e300, //
                -1e-300, 2.0, 3e300, //
                3e-300, 0.5, -2e300,
            ],
            4,
            3,
        )
        .unwrap();
        let true_beta_mix = [2e300_f64, -3.5_f64, 1.25e-300_f64];
        let y_mix = Col::from_fn(4, |i| {
            mixed[(i, 0)] * true_beta_mix[0]
                + mixed[(i, 1)] * true_beta_mix[1]
                + mixed[(i, 2)] * true_beta_mix[2]
        });
        let qr_eq = ColPivQr::factor_equilibrated(mixed.as_ref()).unwrap();
        assert_eq!(qr_eq.rank(), 3);
        assert!(qr_eq.is_equilibrated());
        let sol_mix = qr_eq.solve_ls(y_mix.as_ref()).unwrap();
        for j in 0..3 {
            assert!(
                (sol_mix[j] - true_beta_mix[j]).abs() <= 1e-13 * true_beta_mix[j].abs(),
                "equilibrated mixed-scale col {j}: got {:e} expected {:e}",
                sol_mix[j],
                true_beta_mix[j]
            );
        }

        let min_sub = f64::from_bits(1);
        let sub_grid = [[1.0_f64, 0.0], [1.0, 1.0], [2.0, -1.0], [1.0, 2.0]];
        let a_sub = Mat::from_fn(4, 2, |i, j| sub_grid[i][j] * min_sub);
        let b_sub = Col::from_fn(4, |i| (2.0 * sub_grid[i][0] - sub_grid[i][1]) * min_sub);
        let qr_sub = ColPivQr::factor(a_sub.as_ref()).unwrap();
        assert_eq!(qr_sub.rank(), 2);
        let sol_sub = qr_sub.solve_ls(b_sub.as_ref()).unwrap();
        assert!((sol_sub[0] - 2.0).abs() <= 1e-13);
        assert!((sol_sub[1] + 1.0).abs() <= 1e-13);
        let h_sub = qr_sub.hat_diag().unwrap();
        assert!((h_sub.iter().sum::<f64>() - 2.0).abs() <= 1e-13);

        let base_4x2 = [[1.0_f64, 0.0], [1.0, 1.0], [1.0, -1.0], [1.0, 0.5]];
        for scale in [1e-300_f64, 1e300, 1e308] {
            let a_ext = Mat::from_fn(4, 2, |i, j| base_4x2[i][j] * scale);
            let b_ext = Col::from_fn(4, |i| 0.5 * (base_4x2[i][0] - base_4x2[i][1]) * scale);
            let qr_ext = ColPivQr::factor(a_ext.as_ref()).unwrap();
            assert_eq!(qr_ext.rank(), 2);
            let sol_ext = qr_ext.solve_ls(b_ext.as_ref()).unwrap();
            assert!((sol_ext[0] - 0.5).abs() <= 1e-13);
            assert!((sol_ext[1] + 0.5).abs() <= 1e-13);
            let h_ext = qr_ext.hat_diag().unwrap();
            assert!((h_ext.iter().sum::<f64>() - 2.0).abs() <= 1e-13);
        }

        let a_huge = Mat::from_row_major_slice(&[1e300, 0.0, 0.0, 1e300], 2, 2).unwrap();
        let b_tiny = Col::from_slice(&[1e-300, -1e-300]);
        let qr_huge = ColPivQr::factor(a_huge.as_ref()).unwrap();
        assert!(matches!(
            qr_huge.solve_ls(b_tiny.as_ref()),
            Err(Error::NumericalInstability { .. })
        ));
        assert!(matches!(
            qr_huge.xtx_pinv(),
            Err(Error::NumericalInstability { .. })
        ));
        assert!(matches!(
            qr_huge.solve_xtx_inv_bilinear(&[1.0, 0.0], &[1.0, 0.0]),
            Err(Error::NumericalInstability { .. })
        ));
        assert!(matches!(
            qr_huge.solve_x_xtx_inv_contrast(&[1e-100, 0.0]),
            Err(Error::NumericalInstability { .. })
        ));

        let wampler_x = Mat::from_fn(21, 6, |i, j| (i as f64).powi(j as i32));
        let wampler_y = Col::from_fn(21, |i| (0..6).map(|j| (i as f64).powi(j)).sum());
        let qr_wamp = ColPivQr::factor_equilibrated(wampler_x.to_row_major().as_ref()).unwrap();
        let beta_wamp = qr_wamp.solve_ls(wampler_y.as_ref()).unwrap();
        for j in 0..6 {
            assert!(
                (beta_wamp[j] - 1.0).abs() <= 1e-10,
                "NIST Wampler1 col {j}: got {} expected 1.0",
                beta_wamp[j]
            );
        }

        let a_part = Mat::from_row_major_slice(&[1e300, 0.0, 0.0, 1.0], 2, 2).unwrap();
        let qr_part = ColPivQr::factor_equilibrated(a_part.as_ref()).unwrap();
        let sol_part = qr_part
            .solve_ls(Col::from_slice(&[1e-100, 1.0]).as_ref())
            .unwrap();
        assert_eq!(sol_part.as_slice(), &[0.0, 1.0]);

        let qr_id2 = ColPivQr::factor(Mat::identity(2, 2).as_ref()).unwrap();
        let tiny_1070 = crate::scale_by_pow2_exp(1.0, -1070);
        let wide_vec = [tiny_1070, 1024.0];
        let bil_wide = qr_id2.solve_xtx_inv_bilinear(&wide_vec, &wide_vec).unwrap();
        assert_eq!(bil_wide, 1_048_576.0);
    }

    #[test]
    fn equilibrated_rhs_preserves_subnormal_bits_across_full_exponent_span() {
        // With a -3 shift, 1 rounds to zero and 5 rounds to 1 in units of 2^-1074.
        let factors = [1.0, 9.0, 8.0, -9.0, 17.0, -1.0, 3.0, 16.0];
        let mut ws = Workspace::new();
        for (bits, exp) in [(1, 1020), (1, 1023), (5, 1023)] {
            let tiny = f64::from_bits(bits);
            let big = crate::pow2_f64(exp);
            let a = Mat::from_row_major_slice(&[tiny, 0.0, 0.0, big], 2, 2).unwrap();
            let qr = ColPivQr::factor_equilibrated(a.as_ref()).unwrap();
            let b = Mat::from_fn(2, factors.len(), |i, j| {
                if i == 0 { tiny * factors[j] } else { big }
            });
            let wide = qr.solve_ls_mat(b.as_ref()).unwrap();
            let mut out = Mat::zeros(2, factors.len());
            qr.solve_ls_mat_into(b.as_ref(), out.as_mut(), Par::Seq, &mut ws)
                .unwrap();
            let mut single = Col::zeros(2);
            for (j, &factor) in factors.iter().enumerate() {
                let rhs = Col::from_slice(&[tiny * factor, big]);
                let x = qr.solve_ls(rhs.as_ref()).unwrap();
                qr.solve_ls_into(rhs.as_ref(), single.as_mut(), &mut ws)
                    .unwrap();
                assert_eq!(x.as_slice(), &[factor, 1.0]);
                assert_eq!(single.as_slice(), &[factor, 1.0]);
                assert_eq!([wide[(0, j)], wide[(1, j)]], [factor, 1.0]);
                assert_eq!([out[(0, j)], out[(1, j)]], [factor, 1.0]);
            }
        }
    }

    #[test]
    fn ordinary_refinement_keeps_column_order_for_full_rank_designs() {
        let tiny = crate::pow2_f64(-32);
        let a = Mat::from_row_major_slice(&[1.0, 3.0, 0.0, tiny], 2, 2).unwrap();
        let qr = ColPivQr::factor_equilibrated(a.as_ref()).unwrap();
        assert_eq!(qr.col_perm, [1, 0]);
        let super::Design::Scaled(scaled) = qr.design.as_ref().unwrap() else {
            panic!("unexpected unscaled design")
        };
        assert_eq!(scaled[(0, 0)], 1.0);
        assert_eq!(scaled[(0, 1)], 1.5);
        let b = Col::from_slice(&[5.0, 2.0 * tiny]);
        let x = qr.solve_ls(b.as_ref()).unwrap();
        assert!((x[0] + 1.0).abs() < 1e-12 && (x[1] - 2.0).abs() < 1e-12);
        assert!(ColPivQr::factor(a.as_ref()).unwrap().design.is_none());
        let deficient = Mat::from_fn(3, 2, |i, _| i as f64);
        assert!(
            ColPivQr::factor_equilibrated(deficient.as_ref())
                .unwrap()
                .design
                .is_none()
        );
    }

    #[test]
    fn equilibrated_refinement_handles_extreme_scales_and_wide_rhs() {
        let beta = [0.5, -1.0, -2.0, 3.0, -0.5, 1.0];
        let x = Mat::from_fn(21, 6, |i, j| (i as f64).powi(j as i32));
        let shifts = [-1000, -900, -100, 0, 5, 200, 800, 1000];
        let b = Mat::from_fn(21, shifts.len(), |i, c| {
            let value = (0..6).map(|j| x[(i, j)] * beta[j]).sum();
            crate::scale_by_pow2_exp(value, shifts[c])
        });
        let qr = ColPivQr::factor_equilibrated(x.as_ref()).unwrap();
        let wide = qr.solve_ls_mat(b.as_ref()).unwrap();
        let mut ws = Workspace::new();
        let mut out = Mat::zeros(6, shifts.len());
        qr.solve_ls_mat_into(b.as_ref(), out.as_mut(), Par::Seq, &mut ws)
            .unwrap();
        for (c, &shift) in shifts.iter().enumerate() {
            for (j, &expected) in beta.iter().enumerate() {
                for value in [wide[(j, c)], out[(j, c)]] {
                    let got = crate::scale_by_pow2_exp(value, -shift);
                    assert!(
                        (got - expected).abs() <= 1e-10 * expected.abs(),
                        "shift {shift}, j {j}: {got}"
                    );
                }
            }
        }
    }

    #[test]
    fn buffer_new_and_factor_equilibrated_with_par_match_default_entry_points() {
        let a = Mat::from_row_major_slice(&[1.0, 1e6, 2.0, 3e6, 3.0, 4e6], 3, 2).unwrap();
        let b = Col::from_slice(&[1e6 + 1.0, 3e6 + 2.0, 4e6 + 3.0]);
        let qr_par = ColPivQr::factor_equilibrated_with_par(a.as_ref(), Par::Seq).unwrap();
        let qr_def = ColPivQr::factor_equilibrated(a.as_ref()).unwrap();
        assert_eq!(qr_par.rank(), qr_def.rank());
        assert_eq!(qr_par.pivot_order(), qr_def.pivot_order());
        assert_eq!(qr_par.col_scale_exponents(), qr_def.col_scale_exponents());
        assert_eq!(
            qr_par.solve_ls(b.as_ref()).unwrap().as_slice(),
            qr_def.solve_ls(b.as_ref()).unwrap().as_slice()
        );

        let mut buf = super::ColPivQrBuffer::new();
        let mut ws = Workspace::new();
        let qr_buf =
            ColPivQr::factor_equilibrated_into(a.as_ref(), None, Par::Seq, &mut buf, &mut ws)
                .unwrap();
        assert_eq!(qr_buf.rank(), qr_par.rank());
        assert_eq!(
            qr_buf.solve_ls(b.as_ref()).unwrap().as_slice(),
            qr_par.solve_ls(b.as_ref()).unwrap().as_slice()
        );
    }
}
