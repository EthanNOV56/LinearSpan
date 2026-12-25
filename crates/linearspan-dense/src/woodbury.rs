//! Reusable factored symmetric positive-definite low-rank-plus-diagonal Woodbury solver
//! ([`LowRankWoodbury`]) and exact Matrix Determinant Lemma evaluation.
//!
//! Factors structured $N \times N$ symmetric positive-definite systems in $O(N r^2 + r^3)$ time:
//! - [`LowRankWoodbury::factor_low_rank_plus_diag`]: $H = D + \alpha B^\top B$ ($D \succ 0$, $\alpha \ge 0$, $B \in \mathbb{R}^{r \times N}$).
//! - [`LowRankWoodbury::factor_general`]: $H = D + U M U^\top$ ($D \succ 0$, $U \in \mathbb{R}^{N \times r}$, $M \in \mathbb{R}^{r \times r}$ SPD),
//!   reducing $M = L_M L_M^\top$ via [`Cholesky`] and forming $V = L_M^\top U^\top$ without inverting $M$.
//!
//! ## Algorithms & Numerical Stability
//!
//! - **Fast BLAS-3 Capacitance Cholesky** ($\kappa(D) \le 1024$ and $\max_k S_{kk} \le 1024$ in
//!   ordinary `f64` scales): forms $S = I_r + \alpha B D^{-1} B^\top \succeq I_r$, factors
//!   $S = L_S L_S^\top$, and solves $H x = y$ via $W = D^{-1} B^\top$ in $O(N r + r^2)$ time
//!   with zero dense $N \times N$ allocation.
//! - **Stabilized Top-$\min(r, N)$-Swap Split Compact-WY Projection** (high-contrast $\kappa(D)$
//!   up to $10^8$ and extreme scales): swaps the $\min(r, N)$ smallest diagonal entries into the
//!   leading Householder pivot positions and factors $[D_P^{-1/2} V_P^\top; I_r] = Q R$
//!   ($Q = I - Y T Y^\top$), recovering $x = D^{-1/2} e_{\text{top}}$ from the orthogonal
//!   least-squares residual without $O(\kappa(D))$ capacitance subtraction cancellation.
//! - **Exact Matrix Determinant Lemma**: $\ln \det(H) = \sum_{i=0}^{N-1} \ln d_i + \ln \det(S)$,
//!   accumulated inside a single 2176-bit [`ExactAccumulator`] (never adding $+\ln\det(M)$, which
//!   is already absorbed into $V = L_M^\top U^\top$).

#![forbid(unsafe_code)]

mod capacitance;
mod qr;
mod solve_mat;

use linearspan_blas::{
    blas2::gemv_panel_into,
    blas3::{gemm_into_with_frame, gemm_workspace_bytes},
    gemm_into, trsv_lower_in_place, trsv_lower_t_in_place,
};
use linearspan_core::{
    Col, Error, ExactAccumulator, Mat, MatMut, MatRef, Par, Result, Workspace, WorkspaceFrame,
    auto_factor_par, auto_gemm_par, validate_finite_mat_named, validate_finite_slice_named,
};

use crate::cholesky::Cholesky;

use self::qr::StabilizedQrFactors;

/// Maximum diagonal contrast and capacitance diagonal entry using the 2-pass BLAS-3 capacitance
/// Cholesky fast path (`<= 3` decimal digits of potential cancellation out of 16, guaranteeing
/// `< 1e-13` accuracy before switching to the stabilized orthogonal-projector path).
pub(super) const CAPACITANCE_FAST_MAX_RATIO: f64 = 1024.0;

/// Panel block width for blocked Householder QR construction and $r \times r$ blocked triangular
/// multi-RHS solves.
#[cfg(not(miri))]
pub(super) const WOODBURY_PANEL_NB: usize = 32;
#[cfg(miri)]
pub(super) const WOODBURY_PANEL_NB: usize = 16;

/// Minimum FLOP-proportional work units (`work_mult * N * r^2`, where `work_mult = 1` for
/// `D + alpha * B^T * B` and `2` for `D + U * M * U^T`) and sample count (`N > CAP_GRAM_SAMPLE_KC`)
/// before dispatching fused sample-block capacitance reduction across multiple worker threads.
const PAR_FACTOR_WORK_MIN: u128 = 1_500_000;

#[inline]
fn effective_factor_par(n: usize, r: usize, work_mult: u128, par: Par) -> Par {
    if n <= capacitance::CAP_GRAM_SAMPLE_KC {
        return Par::Seq;
    }
    let work = work_mult
        .saturating_mul(n as u128)
        .saturating_mul(r as u128)
        .saturating_mul(r as u128);
    if work < PAR_FACTOR_WORK_MIN {
        Par::Seq
    } else {
        par
    }
}

/// Ordinary binary64 magnitude bounds `[2^-150, 2^150)` keeping every intermediate product normal
/// and well clear of overflow or subnormal rounding.
const SAFE_FIRST_BITS: u64 = (1023 - 150) << 52;
const SAFE_END_BITS: u64 = (1023 + 150) << 52;

#[inline]
pub(super) const fn in_safe_range(v: f64) -> bool {
    let bits = v.to_bits() & (u64::MAX >> 1);
    (bits == 0) | (bits.wrapping_sub(SAFE_FIRST_BITS) < SAFE_END_BITS - SAFE_FIRST_BITS)
}

#[inline]
pub(super) fn all_in_safe_range_slice(xs: &[f64]) -> bool {
    xs.iter().fold(true, |ok, &v| ok & in_safe_range(v))
}

pub(super) fn all_in_safe_range_mat(a: MatRef<'_, f64>) -> bool {
    if a.is_empty() {
        return true;
    }
    if let Some(flat) = a.try_as_col_major_slice() {
        return all_in_safe_range_slice(flat);
    }
    if let Some(flat) = a.try_as_row_major_slice() {
        return all_in_safe_range_slice(flat);
    }
    for j in 0..a.ncols() {
        for i in 0..a.nrows() {
            if !in_safe_range(a[(i, j)]) {
                return false;
            }
        }
    }
    true
}

#[inline]
fn check_mat_bytes(context: &str, a: MatRef<'_, f64>) -> Result<()> {
    a.nrows()
        .checked_mul(a.ncols())
        .and_then(|elems| elems.checked_mul(size_of::<f64>()))
        .ok_or_else(|| Error::InvalidInput {
            detail: format!("{context}: matrix byte count overflows usize"),
        })?;
    Ok(())
}

#[inline]
fn dim_mismatch(context: &str, expected: usize, actual: usize) -> Error {
    Error::DimensionMismatch {
        context: context.to_owned(),
        expected,
        actual,
    }
}

#[inline]
pub(super) fn gemm_seq(
    beta: f64,
    dst: MatMut<'_, f64>,
    alpha: f64,
    lhs: MatRef<'_, f64>,
    rhs: MatRef<'_, f64>,
    frame: &mut WorkspaceFrame<'_>,
) -> Result<()> {
    gemm_into_with_frame(beta, dst, alpha, lhs, rhs, Par::Seq, frame.reborrow())
}

#[inline]
pub(super) fn gemm_set(
    dst: MatMut<'_, f64>,
    lhs: MatRef<'_, f64>,
    rhs: MatRef<'_, f64>,
    frame: &mut WorkspaceFrame<'_>,
) -> Result<()> {
    gemm_seq(0.0, dst, 1.0, lhs, rhs, frame)
}

#[inline]
pub(super) fn gemm_sub(
    dst: MatMut<'_, f64>,
    lhs: MatRef<'_, f64>,
    rhs: MatRef<'_, f64>,
    frame: &mut WorkspaceFrame<'_>,
) -> Result<()> {
    gemm_seq(1.0, dst, -1.0, lhs, rhs, frame)
}

#[inline]
pub(super) fn add_ws_bytes(a: usize, b: usize) -> Result<usize> {
    a.checked_add(b)
        .filter(|&sum| sum <= isize::MAX as usize)
        .ok_or(Error::AllocationFailed {
            bytes: usize::MAX,
            align: 64,
        })
}

struct DiagSummary {
    min: f64,
    max: f64,
    safe: bool,
    log_det: ExactAccumulator,
}

/// Fast single-pass diagonal validator for positive ordinary-range diagonals (`d_i > 0` with both
/// `d_i` and `1.0 / d_i` inside `[2^-150, 2^150)`), returning `(DiagSummary, inv_diag)` without
/// redundant divisions or separate finiteness scans. Returns `None` on any non-finite,
/// non-positive, or extreme-scale entry so the caller falls back to exact canonical diagnostics.
fn try_fast_positive_diag(diag: &[f64]) -> Option<(DiagSummary, Vec<f64>)> {
    if !diag
        .iter()
        .fold(true, |ok, &di| ok & (di > 0.0) & in_safe_range(di))
    {
        return None;
    }
    let mut inv_diag = Vec::with_capacity(diag.len());
    let mut min = f64::INFINITY;
    let mut max = 0.0_f64;
    let mut log_det = ExactAccumulator::new();
    for &di in diag {
        let inv_d = 1.0 / di;
        if !in_safe_range(inv_d) {
            return None;
        }
        min = min.min(di);
        max = max.max(di);
        log_det.add(di.ln());
        inv_diag.push(inv_d);
    }
    Some((
        DiagSummary {
            min,
            max,
            safe: true,
            log_det,
        },
        inv_diag,
    ))
}

/// Validate positive diagonal `d_i > 0` (after finiteness check) and accumulate $\sum_i \ln d_i$.
fn validate_positive_diag(diag: &[f64]) -> Result<DiagSummary> {
    let mut min = f64::INFINITY;
    let mut max = 0.0_f64;
    let mut safe = true;
    let mut log_det = ExactAccumulator::new();
    for (i, &di) in diag.iter().enumerate() {
        if di <= 0.0 {
            return Err(Error::NotPositiveDefinite {
                pivot_index: i,
                pivot_value: di,
            });
        }
        min = min.min(di);
        max = max.max(di);
        safe &= in_safe_range(di) & in_safe_range(1.0 / di);
        log_det.add(di.ln());
    }
    Ok(DiagSummary {
        min,
        max,
        safe,
        log_det,
    })
}

#[derive(Debug, Clone)]
enum WoodburyBackend {
    Diagonal {
        diag: Vec<f64>,
    },
    Capacitance {
        alpha: f64,
        inv_diag: Vec<f64>,
        w_mat: Mat<f64>,
        chol_s: Cholesky,
    },
    StabilizedQr(StabilizedQrFactors),
}

/// Reusable factored solver for symmetric positive-definite low-rank-plus-diagonal systems
/// $H = D + \alpha B^\top B$ and $H = D + U M U^\top$ ($D = \operatorname{diag}(d) \succ 0$,
/// $\alpha \ge 0$, $M \in \mathbb{R}^{r \times r}$ SPD).
///
/// Factors the $r \times r$ capacitance structure once in $O(N r^2 + r^3)$ time without forming
/// the dense $N \times N$ matrix $H$, evaluates the exact Matrix Determinant Lemma
/// [`Self::log_det`], and supports repeated $O(N r + r^2)$ single-vector ([`Self::solve_in_place`])
/// and BLAS-3 multi-RHS ([`Self::solve_mat_into`]) solves with strictly `0` heap allocations on a
/// pre-sized [`Workspace`].
///
/// # Examples
///
/// ```
/// use linearspan_core::{MatRef, Workspace};
/// use linearspan_dense::LowRankWoodbury;
///
/// // H = diag([2.0, 3.0, 4.0]) + 0.5 * B^T * B, with B of shape 2 x 3.
/// let diag = [2.0, 3.0, 4.0];
/// let b = MatRef::from_row_major_slice(&[1.0, -1.0, 2.0, 0.5, 1.5, -0.5], 2, 3)?;
/// let factor = LowRankWoodbury::factor_low_rank_plus_diag(0.5, b, &diag)?;
///
/// let rhs = [3.0, 1.0, -2.0];
/// let x = factor.solve(&rhs)?;
///
/// let mut x_in_place = rhs;
/// let mut ws = Workspace::with_capacity_bytes(factor.workspace_bytes())?;
/// factor.solve_in_place(&mut x_in_place, &mut ws)?;
/// assert_eq!(x.as_slice(), &x_in_place);
/// assert!(factor.log_det() > (2.0_f64.ln() + 3.0_f64.ln() + 4.0_f64.ln()));
/// # Ok::<(), linearspan_core::Error>(())
/// ```
#[derive(Debug, Clone)]
pub struct LowRankWoodbury {
    dim: usize,
    rank_dim: usize,
    ws_bytes: usize,
    log_det: f64,
    backend: WoodburyBackend,
}

enum CapStage {
    Done { w_mat: Mat<f64>, chol_s: Cholesky },
    FallbackQr,
}

impl LowRankWoodbury {
    #[inline]
    fn from_stabilized_qr(
        dim: usize,
        rank_dim: usize,
        ws_bytes: usize,
        log_det: f64,
        qr_factors: StabilizedQrFactors,
    ) -> Self {
        Self {
            dim,
            rank_dim,
            ws_bytes,
            log_det,
            backend: WoodburyBackend::StabilizedQr(qr_factors),
        }
    }

    #[inline]
    fn from_capacitance(
        dim: usize,
        rank_dim: usize,
        alpha: f64,
        log_det: f64,
        inv_diag: Vec<f64>,
        w_mat: Mat<f64>,
        chol_s: Cholesky,
    ) -> Result<Self> {
        Ok(Self {
            dim,
            rank_dim,
            ws_bytes: Workspace::bytes_for::<f64>(rank_dim)?,
            log_det,
            backend: WoodburyBackend::Capacitance {
                alpha,
                inv_diag,
                w_mat,
                chol_s,
            },
        })
    }

    fn finish_capacitance_stage(
        n: usize,
        log_det: &mut ExactAccumulator,
        mut s_mat: Mat<f64>,
        w_src: capacitance::WScratch<'_>,
        par: Par,
    ) -> Result<CapStage> {
        let r = s_mat.nrows();
        let mut max_s_diag = 1.0_f64;
        for k in 0..r {
            s_mat[(k, k)] += 1.0;
            max_s_diag = max_s_diag.max(s_mat[(k, k)]);
        }
        if max_s_diag > CAPACITANCE_FAST_MAX_RATIO {
            return Ok(CapStage::FallbackQr);
        }
        let chol_par = if auto_factor_par(r, r) == Par::Seq {
            Par::Seq
        } else {
            par
        };
        let Ok(chol_s) = Cholesky::factor_with_par(s_mat.as_ref(), chol_par) else {
            return Ok(CapStage::FallbackQr);
        };
        let w_mat = capacitance::materialize_w_from_scratch(w_src, n, r, par)?;
        let l_s = chol_s.lower_factor();
        for k in 0..r {
            let ln_l = l_s[(k, k)].ln();
            log_det.add(ln_l);
            log_det.add(ln_l);
        }
        Ok(CapStage::Done { w_mat, chol_s })
    }

    /// Factor $H = \operatorname{diag}(\text{diag}) + \alpha B^\top B$ for positive diagonal
    /// `diag` ($d_i > 0$), non-negative scalar `alpha` ($\alpha \ge 0$), and $r \times N$ low-rank
    /// factor `b` with automatic parallelism dispatch.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`] if `diag.len() != b.ncols()`,
    /// [`Error::NonFiniteInput`] if `alpha`, `diag`, or `b` contains `NaN` or infinite values,
    /// [`Error::InvalidInput`] if `alpha < 0.0` or `b`'s byte count overflows `usize`,
    /// [`Error::NotPositiveDefinite`] if any `diag[i] <= 0.0`, or
    /// [`Error::AllocationFailed`] / [`Error::NumericalInstability`] on allocation or numerical
    /// range failure.
    pub fn factor_low_rank_plus_diag(alpha: f64, b: MatRef<'_, f64>, diag: &[f64]) -> Result<Self> {
        let par = auto_gemm_par(b.nrows(), b.nrows(), b.ncols());
        Self::factor_low_rank_plus_diag_with_par(alpha, b, diag, par)
    }

    /// Factor $H = \operatorname{diag}(\text{diag}) + \alpha B^\top B$ with an explicit parallelism
    /// policy `par`.
    ///
    /// # Errors
    ///
    /// Same error conditions as [`Self::factor_low_rank_plus_diag`].
    pub fn factor_low_rank_plus_diag_with_par(
        alpha: f64,
        b: MatRef<'_, f64>,
        diag: &[f64],
        par: Par,
    ) -> Result<Self> {
        check_mat_bytes("LowRankWoodbury::factor_low_rank_plus_diag b", b)?;
        let r = b.nrows();
        let n = b.ncols();
        if diag.len() != n {
            return Err(dim_mismatch(
                "LowRankWoodbury::factor_low_rank_plus_diag diag length",
                n,
                diag.len(),
            ));
        }
        validate_finite_slice_named("alpha", &[alpha])?;

        if n > 0
            && r > 0
            && alpha > 0.0
            && in_safe_range(alpha)
            && let Some((mut d_info, inv_diag)) = try_fast_positive_diag(diag)
        {
            if d_info.max <= CAPACITANCE_FAST_MAX_RATIO * d_info.min {
                let eff_par = effective_factor_par(n, r, 1, par);
                let stage = capacitance::with_owned_woodbury_scratch(|ws| {
                    capacitance::try_capacitance_from_b(
                        alpha,
                        b,
                        &inv_diag,
                        eff_par,
                        ws,
                        |s_mat, w_tiles| {
                            Self::finish_capacitance_stage(
                                n,
                                &mut d_info.log_det,
                                s_mat,
                                w_tiles,
                                eff_par,
                            )
                            .map(Some)
                        },
                    )
                })?;
                match stage {
                    Some(CapStage::Done { w_mat, chol_s }) => {
                        return Self::from_capacitance(
                            n,
                            r,
                            alpha,
                            d_info.log_det.finalize(),
                            inv_diag,
                            w_mat,
                            chol_s,
                        );
                    }
                    Some(CapStage::FallbackQr) => {
                        return qr::build_stabilized_qr(
                            diag,
                            d_info.log_det,
                            alpha,
                            b.transpose(),
                            par,
                        );
                    }
                    None => {}
                }
            }
            validate_finite_mat_named("b", b)?;
            return qr::build_stabilized_qr(diag, d_info.log_det, alpha, b.transpose(), par);
        }

        validate_finite_slice_named("diag", diag)?;
        validate_finite_mat_named("b", b)?;
        if alpha < 0.0 {
            return Err(Error::InvalidInput {
                detail: format!(
                    "LowRankWoodbury::factor_low_rank_plus_diag requires alpha >= 0.0, got {alpha}"
                ),
            });
        }
        let d_info = validate_positive_diag(diag)?;
        if n == 0 || r == 0 || alpha == 0.0 {
            return Ok(Self {
                dim: n,
                rank_dim: r,
                ws_bytes: 0,
                log_det: d_info.log_det.finalize(),
                backend: WoodburyBackend::Diagonal {
                    diag: diag.to_vec(),
                },
            });
        }
        Self::factor_unified_x(diag, d_info, alpha, b.transpose(), par)
    }

    /// Factor $H = \operatorname{diag}(\text{diag}) + U M U^\top$ for positive diagonal `diag`
    /// ($d_i > 0$), $N \times r$ factor `u`, and $r \times r$ symmetric positive-definite coupling
    /// matrix `m` with automatic parallelism dispatch.
    ///
    /// Reduces $M = L_M L_M^\top$ via [`Cholesky::factor`] (reading the lower triangle of `m` after
    /// validating finiteness of all entries) and forms $V = L_M^\top U^\top \in \mathbb{R}^{r \times N}$
    /// without inverting $M$, so $S = I_r + V D^{-1} V^\top \succeq I_r$ and
    /// $\ln \det(H) = \sum_{i=0}^{N-1} \ln d_i + \ln \det(S)$.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`] if `u.nrows() != diag.len()`, `m` is not square, or
    /// `m.nrows() != u.ncols()`, [`Error::NonFiniteInput`] if `diag`, `u`, or `m` contains `NaN` or
    /// infinite values, [`Error::NotPositiveDefinite`] if any `diag[i] <= 0.0` or `m` is not SPD,
    /// [`Error::InvalidInput`] on matrix byte-size overflow, or
    /// [`Error::AllocationFailed`] / [`Error::NumericalInstability`] on allocation or numerical
    /// range failure.
    pub fn factor_general(diag: &[f64], u: MatRef<'_, f64>, m: MatRef<'_, f64>) -> Result<Self> {
        let par = auto_gemm_par(u.nrows(), u.ncols(), u.ncols());
        Self::factor_general_with_par(diag, u, m, par)
    }

    /// Factor $H = \operatorname{diag}(\text{diag}) + U M U^\top$ with an explicit parallelism
    /// policy `par`.
    ///
    /// # Errors
    ///
    /// Same error conditions as [`Self::factor_general`].
    pub fn factor_general_with_par(
        diag: &[f64],
        u: MatRef<'_, f64>,
        m: MatRef<'_, f64>,
        par: Par,
    ) -> Result<Self> {
        check_mat_bytes("LowRankWoodbury::factor_general u", u)?;
        check_mat_bytes("LowRankWoodbury::factor_general m", m)?;
        let n = diag.len();
        let r = u.ncols();
        if u.nrows() != n {
            return Err(dim_mismatch(
                "LowRankWoodbury::factor_general u.nrows",
                n,
                u.nrows(),
            ));
        }
        if m.nrows() != m.ncols() {
            return Err(dim_mismatch(
                "LowRankWoodbury::factor_general m (must be square)",
                m.nrows(),
                m.ncols(),
            ));
        }
        if m.nrows() != r {
            return Err(dim_mismatch(
                "LowRankWoodbury::factor_general m.nrows",
                r,
                m.nrows(),
            ));
        }

        if n > 0
            && r > 0
            && let Some((mut d_info, inv_diag)) = try_fast_positive_diag(diag)
            && d_info.max <= CAPACITANCE_FAST_MAX_RATIO * d_info.min
        {
            validate_finite_mat_named("m", m)?;
            let chol_par = if auto_factor_par(r, r) == Par::Seq {
                Par::Seq
            } else {
                par
            };
            let chol_m = match Cholesky::factor_with_par(m, chol_par) {
                Ok(c) => c,
                Err(err) => {
                    validate_finite_mat_named("u", u)?;
                    return Err(err);
                }
            };
            let l_m = chol_m.lower_factor();
            let eff_par = effective_factor_par(n, r, 2, par);
            let stage = capacitance::with_owned_woodbury_scratch(|ws| {
                capacitance::try_capacitance_general(
                    u,
                    l_m,
                    &inv_diag,
                    eff_par,
                    ws,
                    |s_mat, w_tiles| {
                        Self::finish_capacitance_stage(
                            n,
                            &mut d_info.log_det,
                            s_mat,
                            w_tiles,
                            eff_par,
                        )
                        .map(Some)
                    },
                )
            })?;
            match stage {
                Some(CapStage::Done { w_mat, chol_s }) => {
                    return Self::from_capacitance(
                        n,
                        r,
                        1.0,
                        d_info.log_det.finalize(),
                        inv_diag,
                        w_mat,
                        chol_s,
                    );
                }
                Some(CapStage::FallbackQr) => {
                    let mut vt = Mat::<f64>::try_zeros(n, r)?;
                    capacitance::with_owned_woodbury_scratch(|ws| {
                        gemm_into(0.0, vt.as_mut(), 1.0, u, l_m, eff_par, ws)
                    })?;
                    return qr::build_stabilized_qr(diag, d_info.log_det, 1.0, vt.as_ref(), par);
                }
                None => {}
            }
            validate_finite_mat_named("u", u)?;
            let mut vt = Mat::<f64>::try_zeros(n, r)?;
            let mm_par = effective_factor_par(n, r, 1, par);
            capacitance::with_owned_woodbury_scratch(|ws| {
                gemm_into(0.0, vt.as_mut(), 1.0, u, l_m, mm_par, ws)
            })?;
            return Self::factor_unified_x(diag, d_info, 1.0, vt.as_ref(), par);
        }

        validate_finite_slice_named("diag", diag)?;
        validate_finite_mat_named("u", u)?;
        validate_finite_mat_named("m", m)?;
        let d_info = validate_positive_diag(diag)?;

        if r == 0 {
            return Ok(Self {
                dim: n,
                rank_dim: 0,
                ws_bytes: 0,
                log_det: d_info.log_det.finalize(),
                backend: WoodburyBackend::Diagonal {
                    diag: diag.to_vec(),
                },
            });
        }

        // Factor M = L_M * L_M^T even when N == 0 so non-SPD M always fails closed.
        let chol_par = if auto_factor_par(r, r) == Par::Seq {
            Par::Seq
        } else {
            par
        };
        let chol_m = Cholesky::factor_with_par(m, chol_par)?;
        if n == 0 {
            return Ok(Self {
                dim: 0,
                rank_dim: r,
                ws_bytes: 0,
                log_det: 0.0,
                backend: WoodburyBackend::Diagonal { diag: Vec::new() },
            });
        }

        // Form V^T = U * L_M in R^{N x r} so V^T * V = U * L_M * L_M^T * U^T = U * M * U^T.
        let mut vt = Mat::<f64>::try_zeros(n, r)?;
        let mm_par = effective_factor_par(n, r, 1, par);
        capacitance::with_owned_woodbury_scratch(|ws| {
            gemm_into(0.0, vt.as_mut(), 1.0, u, chol_m.lower_factor(), mm_par, ws)
        })?;

        Self::factor_unified_x(diag, d_info, 1.0, vt.as_ref(), par)
    }

    fn factor_unified_x(
        diag: &[f64],
        mut d_info: DiagSummary,
        alpha: f64,
        x: MatRef<'_, f64>,
        par: Par,
    ) -> Result<Self> {
        let (n, r) = x.shape();
        if d_info.safe
            && in_safe_range(alpha)
            && d_info.max <= CAPACITANCE_FAST_MAX_RATIO * d_info.min
            && all_in_safe_range_mat(x)
        {
            let weights: Vec<f64> = diag.iter().map(|&di| alpha / di).collect();
            if all_in_safe_range_slice(&weights) {
                let inv_diag: Vec<f64> = diag.iter().map(|&di| 1.0 / di).collect();
                let eff_par = effective_factor_par(n, r, 1, par);
                let stage = capacitance::with_owned_woodbury_scratch(|ws| {
                    capacitance::try_capacitance_from_b(
                        alpha,
                        x.transpose(),
                        &inv_diag,
                        eff_par,
                        ws,
                        |s_mat, w_tiles| {
                            Self::finish_capacitance_stage(
                                n,
                                &mut d_info.log_det,
                                s_mat,
                                w_tiles,
                                eff_par,
                            )
                            .map(Some)
                        },
                    )
                })?;
                if let Some(CapStage::Done { w_mat, chol_s }) = stage {
                    return Self::from_capacitance(
                        n,
                        r,
                        alpha,
                        d_info.log_det.finalize(),
                        inv_diag,
                        w_mat,
                        chol_s,
                    );
                }
            }
        }

        qr::build_stabilized_qr(diag, d_info.log_det, alpha, x, par)
    }

    /// Symmetric system dimension $N$.
    #[inline]
    #[must_use]
    pub const fn dim(&self) -> usize {
        self.dim
    }

    /// Low-rank factor dimension $r$.
    #[inline]
    #[must_use]
    pub const fn rank_dim(&self) -> usize {
        self.rank_dim
    }

    /// Exact Matrix Determinant Lemma log-determinant
    /// $\ln \det(H) = \sum_{i=0}^{N-1} \ln d_i + \ln \det(I_r + V D^{-1} V^\top)$ (`0.0` when
    /// $N == 0$).
    #[inline]
    #[must_use]
    pub const fn log_det(&self) -> f64 {
        self.log_det
    }

    /// Required 64-byte aligned [`Workspace`] capacity in bytes for [`Self::solve_in_place`]
    /// ($O(r)$ scratch space; `0` when $N == 0$, $r == 0$, or $\alpha == 0$).
    #[inline]
    #[must_use]
    pub const fn workspace_bytes(&self) -> usize {
        self.ws_bytes
    }

    /// Required 64-byte aligned [`Workspace`] capacity in bytes for [`Self::solve_mat_into`] on an
    /// $N \times \text{ncols}$ right-hand side ($O(r \cdot \text{ncols})$ plus bounded BLAS-3 tile
    /// packing scratch; `0` when $N == 0$, $\text{ncols} == 0$, $r == 0$, or $\alpha == 0$).
    ///
    /// # Errors
    ///
    /// Returns [`Error::AllocationFailed`] if `r * ncols` overflows addressable [`Workspace`]
    /// limits.
    pub fn solve_mat_workspace_bytes(&self, ncols: usize) -> Result<usize> {
        let n = self.dim;
        let r = self.rank_dim;
        if n == 0 || ncols == 0 {
            return Ok(0);
        }
        if matches!(self.backend, WoodburyBackend::Diagonal { .. }) {
            return Ok(0);
        }
        let rn = r.checked_mul(ncols).ok_or(Error::AllocationFailed {
            bytes: usize::MAX,
            align: 64,
        })?;
        let block_bytes = Workspace::bytes_for::<f64>(rn)?;
        let g_max = gemm_workspace_bytes(r, ncols, n, Par::Seq)?.max(gemm_workspace_bytes(
            n,
            ncols,
            r,
            Par::Seq,
        )?);
        match &self.backend {
            WoodburyBackend::Diagonal { .. } => Ok(0),
            WoodburyBackend::Capacitance { .. } => {
                let pack_b = Workspace::bytes_for::<f64>(8 * n.min(solve_mat::WT_RHS_ROW_BLK))?;
                let fast_g = g_max.max(pack_b);
                let tail_bytes = if r > WOODBURY_PANEL_NB {
                    let stage_b = Workspace::bytes_for::<f64>(WOODBURY_PANEL_NB * ncols)?;
                    let trsm_g = gemm_workspace_bytes(r, ncols, WOODBURY_PANEL_NB, Par::Seq)?;
                    fast_g.max(add_ws_bytes(stage_b, trsm_g)?)
                } else {
                    fast_g
                };
                add_ws_bytes(block_bytes, tail_bytes)
            }
            WoodburyBackend::StabilizedQr { .. } => {
                let three_blocks =
                    add_ws_bytes(add_ws_bytes(block_bytes, block_bytes)?, block_bytes)?;
                let g3 = gemm_workspace_bytes(r, ncols, r, Par::Seq)?;
                add_ws_bytes(three_blocks, g_max.max(g3))
            }
        }
    }

    /// Solve $H x = \text{rhs}$ for a single right-hand side slice of length $N$, returning a
    /// newly allocated 64-byte aligned [`Col<f64>`].
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`] if `rhs.len() != self.dim()`,
    /// [`Error::NonFiniteInput`] if `rhs` contains `NaN` or infinite values, or
    /// [`Error::AllocationFailed`] / [`Error::NumericalInstability`] on allocation or overflow
    /// failure.
    pub fn solve(&self, rhs: &[f64]) -> Result<Col<f64>> {
        let n = self.dim;
        if rhs.len() != n {
            return Err(dim_mismatch(
                "LowRankWoodbury::solve rhs length",
                n,
                rhs.len(),
            ));
        }
        validate_finite_slice_named("rhs", rhs)?;
        let mut out = Col::<f64>::try_zeros(n)?;
        out.as_mut_slice().copy_from_slice(rhs);
        let mut ws = Workspace::with_capacity_bytes(self.ws_bytes)?;
        self.solve_validated_in_place(out.as_mut_slice(), &mut ws)?;
        Ok(out)
    }

    /// Solve $H x = \text{rhs}$ **in place** in $O(N r + r^2)$ time using `ws` for the $O(r)$
    /// low-rank intermediate, performing strictly `0` heap allocations once `ws` holds at least
    /// [`Self::workspace_bytes`] bytes.
    ///
    /// Validates shape, finiteness, and workspace capacity before mutating `rhs`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`] if `rhs.len() != self.dim()`,
    /// [`Error::NonFiniteInput`] if `rhs` contains `NaN` or infinite values,
    /// [`Error::AllocationFailed`] if `ws` cannot reserve [`Self::workspace_bytes`] bytes, or
    /// [`Error::NumericalInstability`] if the solution overflows `f64::MAX`.
    pub fn solve_in_place(&self, rhs: &mut [f64], ws: &mut Workspace) -> Result<()> {
        let n = self.dim;
        if rhs.len() != n {
            return Err(dim_mismatch(
                "LowRankWoodbury::solve_in_place rhs length",
                n,
                rhs.len(),
            ));
        }
        validate_finite_slice_named("rhs", rhs)?;
        self.solve_validated_in_place(rhs, ws)
    }

    fn solve_validated_in_place(&self, rhs: &mut [f64], ws: &mut Workspace) -> Result<()> {
        let n = self.dim;
        if n == 0 {
            return Ok(());
        }
        match &self.backend {
            WoodburyBackend::Diagonal { diag } => {
                for (&yi, &di) in rhs.iter().zip(diag) {
                    if !(yi / di).is_finite() {
                        return Err(Error::NumericalInstability {
                            detail: "LowRankWoodbury diagonal solve overflowed finite f64 range"
                                .to_owned(),
                        });
                    }
                }
                for (yi, &di) in rhs.iter_mut().zip(diag) {
                    *yi /= di;
                }
                Ok(())
            }
            WoodburyBackend::Capacitance {
                alpha,
                inv_diag,
                w_mat,
                chol_s,
            } => {
                let r = self.rank_dim;
                let frame = ws.try_scope(self.ws_bytes)?;
                let (t, _) = frame.try_alloc::<f64>(r)?;
                gemv_panel_into(0.0, t, 1.0, w_mat.as_ref().transpose(), rhs)?;
                let l_s = chol_s.lower_factor();
                trsv_lower_in_place(l_s, t)?;
                trsv_lower_t_in_place(l_s, t)?;
                for (yi, &inv_d) in rhs.iter_mut().zip(inv_diag) {
                    *yi *= inv_d;
                }
                gemv_panel_into(1.0, rhs, -*alpha, w_mat.as_ref(), t)?;
                if !rhs.iter().fold(true, |ok, v| ok & v.is_finite()) {
                    return Err(Error::NumericalInstability {
                        detail: "LowRankWoodbury::solve_in_place overflowed finite f64 range"
                            .to_owned(),
                    });
                }
                Ok(())
            }
            WoodburyBackend::StabilizedQr(qr_factors) => {
                let r = self.rank_dim;
                let frame = ws.try_scope(self.ws_bytes)?;
                let (bot, frame) = frame.try_alloc::<f64>(r)?;
                let (w, frame) = frame.try_alloc::<f64>(r)?;
                let (tw, _) = frame.try_alloc::<f64>(r)?;
                qr::solve_stabilized_qr_slice(rhs, qr_factors, bot, w, tw)
            }
        }
    }

    /// Solve $H X = \text{rhs}$ for an $N \times \text{ncols}$ right-hand side matrix, returning a
    /// newly allocated 64-byte aligned column-major [`Mat<f64>`].
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`] if `rhs.nrows() != self.dim()`,
    /// [`Error::NonFiniteInput`] if `rhs` contains `NaN` or infinite values,
    /// [`Error::InvalidInput`] on logical byte-size overflow, or
    /// [`Error::AllocationFailed`] / [`Error::NumericalInstability`] on allocation or overflow
    /// failure.
    pub fn solve_mat(&self, rhs: MatRef<'_, f64>) -> Result<Mat<f64>> {
        let n = self.dim;
        if rhs.nrows() != n {
            return Err(dim_mismatch(
                "LowRankWoodbury::solve_mat rhs rows",
                n,
                rhs.nrows(),
            ));
        }
        check_mat_bytes("LowRankWoodbury::solve_mat rhs", rhs)?;
        let ncols = rhs.ncols();
        let mut out = Mat::<f64>::try_zeros(n, ncols)?;
        let mut ws = Workspace::with_capacity_bytes(self.solve_mat_workspace_bytes(ncols)?)?;
        self.solve_mat_into(rhs, out.as_mut(), &mut ws)?;
        Ok(out)
    }

    /// Solve $H X = \text{rhs}$ into `out` using BLAS-3 matrix products and triangular solves,
    /// performing strictly `0` heap allocations once `ws` holds at least
    /// [`Self::solve_mat_workspace_bytes`]`(rhs.ncols())` bytes.
    ///
    /// Pre-existing entries in `out` (including `NaN` values in uninitialized buffers) are
    /// overwritten without being read. Shape, finiteness, and workspace capacity errors leave
    /// `out` unmodified.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`] if `rhs.nrows() != self.dim()` or
    /// `out.shape() != rhs.shape()`, [`Error::NonFiniteInput`] if `rhs` contains `NaN` or infinite
    /// values, [`Error::InvalidInput`] on logical byte-size overflow,
    /// [`Error::AllocationFailed`] if `ws` cannot reserve scratch space, or
    /// [`Error::NumericalInstability`] if the solution overflows `f64::MAX`.
    pub fn solve_mat_into(
        &self,
        rhs: MatRef<'_, f64>,
        mut out: MatMut<'_, f64>,
        ws: &mut Workspace,
    ) -> Result<()> {
        let n = self.dim;
        let ncols = rhs.ncols();
        if rhs.nrows() != n {
            return Err(dim_mismatch(
                "LowRankWoodbury::solve_mat_into rhs rows",
                n,
                rhs.nrows(),
            ));
        }
        if out.nrows() != n {
            return Err(dim_mismatch(
                "LowRankWoodbury::solve_mat_into out rows",
                n,
                out.nrows(),
            ));
        }
        if out.ncols() != ncols {
            return Err(dim_mismatch(
                "LowRankWoodbury::solve_mat_into out cols",
                ncols,
                out.ncols(),
            ));
        }
        check_mat_bytes("LowRankWoodbury::solve_mat_into rhs", rhs)?;
        if n == 0 || ncols == 0 {
            return validate_finite_mat_named("rhs", rhs);
        }

        let needed = self.solve_mat_workspace_bytes(ncols)?;
        let frame = match ws.try_scope(needed) {
            Ok(f) => f,
            Err(alloc_err) => {
                validate_finite_mat_named("rhs", rhs)?;
                return Err(alloc_err);
            }
        };

        match &self.backend {
            WoodburyBackend::Diagonal { diag } => {
                validate_finite_mat_named("rhs", rhs)?;
                for j in 0..ncols {
                    for (i, &di) in diag.iter().enumerate() {
                        if !(rhs[(i, j)] / di).is_finite() {
                            return Err(Error::NumericalInstability {
                                detail: "LowRankWoodbury diagonal solve_mat_into overflowed f64"
                                    .to_owned(),
                            });
                        }
                    }
                }
                for j in 0..ncols {
                    for (i, &di) in diag.iter().enumerate() {
                        out[(i, j)] = rhs[(i, j)] / di;
                    }
                }
                Ok(())
            }
            WoodburyBackend::Capacitance {
                alpha,
                inv_diag,
                w_mat,
                chol_s,
            } => solve_mat::solve_capacitance_mat_into(
                *alpha,
                inv_diag,
                w_mat.as_ref(),
                chol_s.lower_factor(),
                rhs,
                out,
                frame,
            ),
            WoodburyBackend::StabilizedQr(qr_factors) => {
                validate_finite_mat_named("rhs", rhs)?;
                qr::solve_stabilized_qr_mat_into(qr_factors, rhs, out, frame)
            }
        }
    }
}
