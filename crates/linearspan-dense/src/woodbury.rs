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
//!   ordinary `f64` scales): forms $S = I_r + \alpha B D^{-1} B^\top \succeq I_r$ via fused
//!   [`linearspan_blas::gram_xtwx_into`], factors $S = L_S L_S^\top$, and solves $H x = y$ via
//!   $W = D^{-1} B^\top$ in $O(N r + r^2)$ time with zero dense $N \times N$ allocation.
//! - **Stabilized Top-$\min(r, N)$-Swap Split Compact-WY Projection** (high-contrast $\kappa(D)$
//!   up to $10^8$ and extreme scales): swaps the $\min(r, N)$ smallest diagonal entries into the
//!   leading Householder pivot positions and factors $[D_P^{-1/2} V_P^\top; I_r] = Q R$
//!   ($Q = I - Y T Y^\top$), recovering $x = D^{-1/2} e_{\text{top}}$ from the orthogonal
//!   least-squares residual without $O(\kappa(D))$ capacitance subtraction cancellation.
//! - **Exact Matrix Determinant Lemma**: $\ln \det(H) = \sum_{i=0}^{N-1} \ln d_i + \ln \det(S)$,
//!   accumulated inside a single 2176-bit [`ExactAccumulator`] (never adding $+\ln\det(M)$, which
//!   is already absorbed into $V = L_M^\top U^\top$).

#![forbid(unsafe_code)]

use linearspan_blas::{
    apply_block_householder_transpose_left_in_place,
    blas2::gemv_panel_into,
    blas3::{gemm_into_with_frame, gemm_workspace_bytes},
    build_block_householder_t, gemm_into, gram_xtwx_into, hadamard_mul_into, householder_reflector,
    transpose_tile_row_to_col, trsv_lower_in_place, trsv_lower_t_in_place,
};
use linearspan_core::{
    Col, Error, ExactAccumulator, Mat, MatMut, MatRef, Par, Result, Workspace, WorkspaceFrame,
    auto_factor_par, auto_gemm_par, validate_finite_mat_named, validate_finite_slice_named,
};

use crate::cholesky::Cholesky;
use crate::{centered_rhs_shift, ilog2_floor_pos, scale_by_pow2_exp};

/// Maximum diagonal contrast and capacitance diagonal entry using the 2-pass BLAS-3 capacitance
/// Cholesky fast path (`<= 3` decimal digits of potential cancellation out of 16, guaranteeing
/// `< 1e-13` accuracy before switching to the stabilized orthogonal-projector path).
const CAPACITANCE_FAST_MAX_RATIO: f64 = 1024.0;

/// Panel block width for blocked Householder QR construction and $r \times r$ blocked triangular
/// multi-RHS solves.
#[cfg(not(miri))]
const WOODBURY_PANEL_NB: usize = 32;
#[cfg(miri)]
const WOODBURY_PANEL_NB: usize = 16;

/// Ordinary binary64 magnitude bounds `[2^-150, 2^150)` keeping every intermediate product normal
/// and well clear of overflow or subnormal rounding.
const SAFE_FIRST_BITS: u64 = (1023 - 150) << 52;
const SAFE_END_BITS: u64 = (1023 + 150) << 52;

#[inline]
const fn in_safe_range(v: f64) -> bool {
    let bits = v.to_bits() & (u64::MAX >> 1);
    (bits == 0) | (bits.wrapping_sub(SAFE_FIRST_BITS) < SAFE_END_BITS - SAFE_FIRST_BITS)
}

#[inline]
fn all_in_safe_range_slice(xs: &[f64]) -> bool {
    xs.iter().fold(true, |ok, &v| ok & in_safe_range(v))
}

fn all_in_safe_range_mat(a: MatRef<'_, f64>) -> bool {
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
fn gemm_seq(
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
fn gemm_set(
    dst: MatMut<'_, f64>,
    lhs: MatRef<'_, f64>,
    rhs: MatRef<'_, f64>,
    frame: &mut WorkspaceFrame<'_>,
) -> Result<()> {
    gemm_seq(0.0, dst, 1.0, lhs, rhs, frame)
}

#[inline]
fn gemm_sub(
    dst: MatMut<'_, f64>,
    lhs: MatRef<'_, f64>,
    rhs: MatRef<'_, f64>,
    frame: &mut WorkspaceFrame<'_>,
) -> Result<()> {
    gemm_seq(1.0, dst, -1.0, lhs, rhs, frame)
}

#[inline]
fn add_ws_bytes(a: usize, b: usize) -> Result<usize> {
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

/// Compute `inv_sqrt_d * sqrt_alpha * x_ij` choosing the overflow/underflow-safe grouping.
#[inline]
fn scaled_factor_entry(inv_sqrt_d: f64, sqrt_alpha: f64, x_ij: f64) -> Result<f64> {
    if x_ij == 0.0 {
        return Ok(0.0);
    }
    let combined = inv_sqrt_d * sqrt_alpha;
    let val = if combined.is_finite() && combined != 0.0 {
        combined * x_ij
    } else {
        let left = inv_sqrt_d * x_ij;
        if left.is_finite() && left != 0.0 {
            left * sqrt_alpha
        } else {
            inv_sqrt_d * (sqrt_alpha * x_ij)
        }
    };
    if !val.is_finite() {
        return Err(Error::NumericalInstability {
            detail: "LowRankWoodbury scaled factor D^{-1/2} V^T overflowed finite f64 range"
                .to_owned(),
        });
    }
    Ok(val)
}

/// Compute $2^{\text{shift}} \cdot a \cdot b$ by multiplying unit-normalized significands in
/// $(-4, -1] \cup [1, 4)$ and applying the exact net binary exponent once, preventing intermediate
/// overflow or premature subnormal underflow on extreme-scale `StabilizedQr` solves.
#[inline]
fn mul_pow2_safe(a: f64, b: f64, shift: i32) -> f64 {
    if a == 0.0 || b == 0.0 {
        return a * b;
    }
    let ea = ilog2_floor_pos(a.abs());
    let eb = ilog2_floor_pos(b.abs());
    let prod = scale_by_pow2_exp(a, -ea) * scale_by_pow2_exp(b, -eb);
    let net = i64::from(shift) + i64::from(ea) + i64::from(eb);
    scale_by_pow2_exp(
        prod,
        net.clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32,
    )
}

/// Multiply an $r \times r$ upper-triangular matrix `t` (or its transpose) by vector `x` into `out`
/// (`out <- T * x` when `!TRANS`, `out <- T^T * x` when `TRANS`) without reading pre-existing `out`.
#[inline]
fn upper_tri_mv_into<const TRANS: bool>(t: MatRef<'_, f64>, x: &[f64], out: &mut [f64]) {
    let r = t.nrows();
    if TRANS {
        for j in 0..r {
            let mut sum = 0.0_f64;
            for i in 0..=j {
                sum = t[(i, j)].mul_add(x[i], sum);
            }
            out[j] = sum;
        }
    } else {
        out.fill(0.0);
        for (j, &xj) in x.iter().enumerate() {
            if xj != 0.0 {
                for (i, slot) in out[..=j].iter_mut().enumerate() {
                    *slot = t[(i, j)].mul_add(xj, *slot);
                }
            }
        }
    }
}

/// Solve $L L^\top X = B$ in place on a column-major $r \times \text{ncols}$ matrix `b` using L1
/// `trsv` leaves and BLAS-3 `gemm_into_with_frame` off-diagonal updates (`0` heap allocations).
fn llt_solve_col_major_with_frame(
    l: MatRef<'_, f64>,
    mut b: MatMut<'_, f64>,
    frame: WorkspaceFrame<'_>,
) -> Result<()> {
    let r = l.nrows();
    let ncols = b.ncols();
    if r == 0 || ncols == 0 {
        return Ok(());
    }
    if r <= WOODBURY_PANEL_NB
        && let Some(flat) = b.reborrow_mut().try_as_col_major_slice_mut()
    {
        for col in flat.chunks_exact_mut(r) {
            trsv_lower_in_place(l, col)?;
            trsv_lower_t_in_place(l, col)?;
        }
        return Ok(());
    }

    let (stage, mut gf) = frame.try_alloc::<f64>(WOODBURY_PANEL_NB * ncols)?;

    // Forward blocked solve: L * Y = B
    for b0 in (0..r).step_by(WOODBURY_PANEL_NB) {
        let kb = (r - b0).min(WOODBURY_PANEL_NB);
        let l_diag = l.submatrix(b0, b0, kb, kb)?;
        let rem = r - (b0 + kb);
        {
            let mut b_pan = b.reborrow_mut().subrows_mut(b0, kb)?;
            for col_idx in 0..ncols {
                if let Some(col_slice) = b_pan.reborrow_mut().col_slice_mut(0, col_idx, kb) {
                    trsv_lower_in_place(l_diag, col_slice)?;
                    if rem > 0 {
                        stage[col_idx * kb..(col_idx + 1) * kb].copy_from_slice(col_slice);
                    }
                }
            }
        }
        if rem > 0 {
            let b_top = MatRef::from_col_major_slice(&stage[..kb * ncols], kb, ncols)?;
            let b_bot = b.reborrow_mut().subrows_mut(b0 + kb, rem)?;
            gemm_sub(b_bot, l.submatrix(b0 + kb, b0, rem, kb)?, b_top, &mut gf)?;
        }
    }

    // Backward blocked solve: L^T * X = Y
    let mut b_end = r;
    while b_end > 0 {
        let kb = b_end.min(WOODBURY_PANEL_NB);
        let b0 = b_end - kb;
        let l_diag = l.submatrix(b0, b0, kb, kb)?;
        {
            let mut b_pan = b.reborrow_mut().subrows_mut(b0, kb)?;
            for col_idx in 0..ncols {
                if let Some(col_slice) = b_pan.reborrow_mut().col_slice_mut(0, col_idx, kb) {
                    trsv_lower_t_in_place(l_diag, col_slice)?;
                    if b0 > 0 {
                        stage[col_idx * kb..(col_idx + 1) * kb].copy_from_slice(col_slice);
                    }
                }
            }
        }
        if b0 > 0 {
            let b_pan = MatRef::from_col_major_slice(&stage[..kb * ncols], kb, ncols)?;
            let b_prefix = b.reborrow_mut().subrows_mut(0, b0)?;
            gemm_sub(
                b_prefix,
                l.submatrix(b0, 0, kb, b0)?.transpose(),
                b_pan,
                &mut gf,
            )?;
        }
        b_end = b0;
    }
    Ok(())
}

/// Write `out[i, j] = scale[i] * rhs[i, j]` across arbitrary layouts without reading pre-existing
/// `out` entries.
fn write_row_scaled_mat(
    scale: &[f64],
    rhs: MatRef<'_, f64>,
    mut out: MatMut<'_, f64>,
) -> Result<()> {
    let (nrows, ncols) = rhs.shape();
    if let Some((src, src_ld)) = rhs.try_strided_col_major()
        && out.is_col_major()
    {
        for j in 0..ncols {
            if let Some(dst_col) = out.reborrow_mut().col_slice_mut(0, j, nrows) {
                let src_col = &src[j * src_ld..j * src_ld + nrows];
                hadamard_mul_into(dst_col, scale, src_col)?;
            }
        }
        return Ok(());
    }
    for j in 0..ncols {
        for (i, &si) in scale.iter().enumerate() {
            out[(i, j)] = si * rhs[(i, j)];
        }
    }
    Ok(())
}

/// Scale row `i` of `mat` in place by `scale[i]`, returning `true` iff every scaled entry lies in
/// the ordinary binary64 product window `[2^-150, 2^150)`.
fn scale_mat_rows_in_place(mat: &mut MatMut<'_, f64>, scale: &[f64]) -> bool {
    let ncols = mat.ncols();
    let mut safe = true;
    for j in 0..ncols {
        for (i, &si) in scale.iter().enumerate() {
            let v = mat[(i, j)] * si;
            mat[(i, j)] = v;
            safe &= in_safe_range(v);
        }
    }
    safe
}

/// Build column-major $W = D^{-1} X \in \mathbb{R}^{N \times r}$ using cache-tiled transpose when
/// `x` is row-major and vectorized `hadamard_mul_into` when `x` is column-major.
fn build_row_scaled_col_major(inv_diag: &[f64], x: MatRef<'_, f64>) -> Result<Mat<f64>> {
    let (n, r) = x.shape();
    let mut w = Mat::<f64>::try_zeros(n, r)?;
    if let Some((src, src_ld)) = x.try_strided_col_major()
        && let Some(dst) = w.try_as_col_major_slice_mut()
    {
        for (j, dst_col) in dst.chunks_exact_mut(n).enumerate() {
            let src_col = &src[j * src_ld..j * src_ld + n];
            hadamard_mul_into(dst_col, inv_diag, src_col)?;
        }
        return Ok(w);
    }
    if x.is_row_major() && !x.is_col_major() {
        transpose_tile_row_to_col(x, w.as_mut())?;
        if let Some(dst) = w.try_as_col_major_slice_mut() {
            for dst_col in dst.chunks_exact_mut(n) {
                for (slot, &inv_d) in dst_col.iter_mut().zip(inv_diag) {
                    *slot *= inv_d;
                }
            }
            return Ok(w);
        }
    }
    for j in 0..r {
        for (i, &inv_d) in inv_diag.iter().enumerate() {
            w[(i, j)] = inv_d * x[(i, j)];
        }
    }
    Ok(w)
}

#[derive(Debug, Clone)]
struct StabilizedQrFactors {
    swaps: Vec<usize>,
    inv_sqrt_d: Vec<f64>,
    y_top: Mat<f64>,
    y_bot: Mat<f64>,
    t_mat: Mat<f64>,
    ordinary_factors: bool,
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

impl LowRankWoodbury {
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
        let mut ws = Workspace::new();
        let mm_par = if auto_gemm_par(n, r, r) == Par::Seq {
            Par::Seq
        } else {
            par
        };
        gemm_into(
            0.0,
            vt.as_mut(),
            1.0,
            u,
            chol_m.lower_factor(),
            mm_par,
            &mut ws,
        )?;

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
        let single_r_bytes = Workspace::bytes_for::<f64>(r)?;

        if d_info.safe
            && in_safe_range(alpha)
            && d_info.max <= CAPACITANCE_FAST_MAX_RATIO * d_info.min
            && all_in_safe_range_mat(x)
        {
            let weights: Vec<f64> = diag.iter().map(|&di| alpha / di).collect();
            if all_in_safe_range_slice(&weights) {
                let mut s_mat = Mat::<f64>::try_zeros(r, r)?;
                let mut ws = Workspace::new();
                let gram_par = if auto_gemm_par(r, n, r) == Par::Seq {
                    Par::Seq
                } else {
                    par
                };
                gram_xtwx_into(s_mat.as_mut(), x, &weights, gram_par, &mut ws)?;
                let mut max_s_diag = 1.0_f64;
                for k in 0..r {
                    s_mat[(k, k)] += 1.0;
                    max_s_diag = max_s_diag.max(s_mat[(k, k)]);
                }
                let chol_par = if auto_factor_par(r, r) == Par::Seq {
                    Par::Seq
                } else {
                    par
                };
                if max_s_diag <= CAPACITANCE_FAST_MAX_RATIO
                    && let Ok(chol_s) = Cholesky::factor_with_par(s_mat.as_ref(), chol_par)
                {
                    let inv_diag: Vec<f64> = diag.iter().map(|&di| 1.0 / di).collect();
                    let w_mat = build_row_scaled_col_major(&inv_diag, x)?;
                    let l_s = chol_s.lower_factor();
                    for k in 0..r {
                        let ln_l = l_s[(k, k)].ln();
                        d_info.log_det.add(ln_l);
                        d_info.log_det.add(ln_l);
                    }
                    return Ok(Self {
                        dim: n,
                        rank_dim: r,
                        ws_bytes: single_r_bytes,
                        log_det: d_info.log_det.finalize(),
                        backend: WoodburyBackend::Capacitance {
                            alpha,
                            inv_diag,
                            w_mat,
                            chol_s,
                        },
                    });
                }
            }
        }

        Self::build_stabilized_qr(diag, d_info.log_det, alpha, x, par)
    }

    fn build_stabilized_qr(
        diag: &[f64],
        mut log_det_acc: ExactAccumulator,
        alpha: f64,
        x: MatRef<'_, f64>,
        par: Par,
    ) -> Result<Self> {
        let (n, r) = x.shape();
        let r_bytes = Workspace::bytes_for::<f64>(r)?;
        let ws_bytes = add_ws_bytes(add_ws_bytes(r_bytes, r_bytes)?, r_bytes)?;

        // Swap the min(r, N) smallest diagonal entries into the leading Householder pivot rows.
        let k_piv = r.min(n);
        let mut row_order: Vec<usize> = (0..n).collect();
        let mut swaps = Vec::with_capacity(k_piv);
        for k in 0..k_piv {
            let mut best = k;
            let mut best_val = diag[row_order[k]];
            for idx in (k + 1)..n {
                let cand = diag[row_order[idx]];
                if cand < best_val {
                    best_val = cand;
                    best = idx;
                }
            }
            swaps.push(best);
            row_order.swap(k, best);
        }

        let mut inv_sqrt_d = Vec::with_capacity(n);
        for &orig_i in &row_order {
            inv_sqrt_d.push(1.0 / diag[orig_i].sqrt());
        }

        let m_aug = n.checked_add(r).ok_or_else(|| Error::InvalidInput {
            detail: "LowRankWoodbury augmented row count (N + r) overflows usize".to_owned(),
        })?;
        let mut a_aug = Mat::<f64>::try_zeros(m_aug, r)?;
        let sqrt_alpha = alpha.sqrt();
        for j in 0..r {
            for (i, &orig_i) in row_order.iter().enumerate() {
                a_aug[(i, j)] = scaled_factor_entry(inv_sqrt_d[i], sqrt_alpha, x[(orig_i, j)])?;
            }
            a_aug[(n + j, j)] = 1.0;
        }

        // Panel-blocked Householder QR of the (N + r) x r augmented matrix.
        let mut taus = vec![0.0_f64; r];
        let mut r_diag = vec![0.0_f64; r];
        let mut ws = Workspace::new();
        let panel_cap = WOODBURY_PANEL_NB.min(r);
        let mut t_panel = Mat::<f64>::try_zeros(panel_cap, panel_cap)?;

        for b0 in (0..r).step_by(WOODBURY_PANEL_NB) {
            let kb = (r - b0).min(WOODBURY_PANEL_NB);
            let b_end = b0 + kb;
            for j in b0..b_end {
                let active_rows = m_aug - j;
                let (beta, tau) = {
                    let mut col_view = a_aug.as_mut().submatrix_mut(j, j, active_rows, 1)?;
                    let col_slice = col_view.try_as_col_major_slice_mut().ok_or_else(|| {
                        Error::InvalidInput {
                            detail: "expected column-major augmented QR buffer".to_owned(),
                        }
                    })?;
                    householder_reflector(col_slice)
                };
                if !beta.is_finite() || !tau.is_finite() || beta == 0.0 {
                    return Err(Error::NumericalInstability {
                        detail: format!(
                            "LowRankWoodbury augmented QR pivot {j} overflowed or vanished"
                        ),
                    });
                }
                r_diag[j] = beta;
                taus[j] = tau;

                if j + 1 < b_end && tau != 0.0 {
                    let rem_cols = b_end - (j + 1);
                    let (left_part, right_part) = a_aug
                        .as_mut()
                        .subrows_mut(j, active_rows)?
                        .split_at_col_mut(j + 1)?;
                    let v_col = left_part.as_ref().submatrix(0, j, active_rows, 1)?;
                    let v_slice =
                        v_col
                            .try_as_col_major_slice()
                            .ok_or_else(|| Error::InvalidInput {
                                detail: "expected contiguous reflector column".to_owned(),
                            })?;
                    let mut trail = right_part.subcols_mut(0, rem_cols)?;
                    let mut dots = [0.0_f64; WOODBURY_PANEL_NB];
                    gemv_panel_into(
                        0.0,
                        &mut dots[..rem_cols],
                        tau,
                        trail.as_ref().transpose(),
                        v_slice,
                    )?;
                    for (c, &dc) in dots[..rem_cols].iter().enumerate() {
                        if dc != 0.0
                            && let Some(col_dst) =
                                trail.reborrow_mut().col_slice_mut(0, c, active_rows)
                        {
                            for (dst, &vi) in col_dst.iter_mut().zip(v_slice) {
                                *dst = (-dc).mul_add(vi, *dst);
                            }
                        }
                    }
                }
            }

            if b_end < r {
                let panel_rows = m_aug - b0;
                let v_panel = a_aug.as_ref().submatrix(b0, b0, panel_rows, kb)?;
                let mut t_sub = t_panel.as_mut().submatrix_mut(0, 0, kb, kb)?;
                build_block_householder_t(
                    v_panel,
                    &taus[b0..b_end],
                    t_sub.reborrow_mut(),
                    &mut ws,
                )?;
                let trail_cols = r - b_end;
                let (v_part, c_trail) = a_aug
                    .as_mut()
                    .submatrix_mut(b0, b0, panel_rows, kb + trail_cols)?
                    .split_at_col_mut(kb)?;
                apply_block_householder_transpose_left_in_place(
                    v_part.as_ref(),
                    t_sub.as_ref(),
                    c_trail,
                    par,
                    &mut ws,
                )?;
            }
        }

        let mut t_mat = Mat::<f64>::try_zeros(r, r)?;
        build_block_householder_t(a_aug.as_ref(), &taus, t_mat.as_mut(), &mut ws)?;
        for j in 0..r {
            for i in 0..j {
                a_aug[(i, j)] = 0.0;
            }
            a_aug[(j, j)] = 1.0;
        }
        let mut y_top = Mat::<f64>::try_zeros(n, r)?;
        y_top.as_mut().copy_from(a_aug.as_ref().subrows(0, n)?)?;
        let mut y_bot = Mat::<f64>::try_zeros(r, r)?;
        y_bot.as_mut().copy_from(a_aug.as_ref().subrows(n, r)?)?;

        let ordinary_factors = all_in_safe_range_slice(&inv_sqrt_d)
            && all_in_safe_range_mat(y_top.as_ref())
            && all_in_safe_range_mat(y_bot.as_ref())
            && all_in_safe_range_mat(t_mat.as_ref());

        for &rd in &r_diag {
            let ln_r = rd.abs().ln();
            log_det_acc.add(ln_r);
            log_det_acc.add(ln_r);
        }

        Ok(Self {
            dim: n,
            rank_dim: r,
            ws_bytes,
            log_det: log_det_acc.finalize(),
            backend: WoodburyBackend::StabilizedQr(StabilizedQrFactors {
                swaps,
                inv_sqrt_d,
                y_top,
                y_bot,
                t_mat,
                ordinary_factors,
            }),
        })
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
                let tail_bytes = if r > WOODBURY_PANEL_NB {
                    let stage_b = Workspace::bytes_for::<f64>(WOODBURY_PANEL_NB * ncols)?;
                    let trsm_g = gemm_workspace_bytes(r, ncols, WOODBURY_PANEL_NB, Par::Seq)?;
                    g_max.max(add_ws_bytes(stage_b, trsm_g)?)
                } else {
                    g_max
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
                if rhs.iter().any(|v| !v.is_finite()) {
                    return Err(Error::NumericalInstability {
                        detail: "LowRankWoodbury::solve_in_place overflowed finite f64 range"
                            .to_owned(),
                    });
                }
                Ok(())
            }
            WoodburyBackend::StabilizedQr(qr) => {
                let r = self.rank_dim;
                let frame = ws.try_scope(self.ws_bytes)?;
                let (bot, frame) = frame.try_alloc::<f64>(r)?;
                let (w, frame) = frame.try_alloc::<f64>(r)?;
                let (tw, _) = frame.try_alloc::<f64>(r)?;
                Self::solve_stabilized_qr_slice(rhs, qr, bot, w, tw)
            }
        }
    }

    fn solve_stabilized_qr_slice(
        rhs: &mut [f64],
        qr: &StabilizedQrFactors,
        bot: &mut [f64],
        w: &mut [f64],
        tw: &mut [f64],
    ) -> Result<()> {
        let n = rhs.len();
        let r = qr.y_bot.nrows();

        for (k, &piv) in qr.swaps.iter().enumerate() {
            rhs.swap(k, piv);
        }
        let shift = if qr.ordinary_factors && all_in_safe_range_slice(rhs) {
            0
        } else {
            let mut min_exp = i32::MAX;
            let mut max_exp = i32::MIN;
            for (&yi, &isd) in rhs.iter().zip(&qr.inv_sqrt_d) {
                if yi != 0.0 {
                    let e = ilog2_floor_pos(yi.abs()).saturating_add(ilog2_floor_pos(isd));
                    min_exp = min_exp.min(e);
                    max_exp = max_exp.max(e);
                }
            }
            if min_exp > max_exp {
                for (k, &piv) in qr.swaps.iter().enumerate().rev() {
                    rhs.swap(k, piv);
                }
                return Ok(());
            }
            centered_rhs_shift(min_exp, max_exp)
        };
        if shift == 0 {
            for (yi, &isd) in rhs.iter_mut().zip(&qr.inv_sqrt_d) {
                *yi *= isd;
            }
        } else {
            for (yi, &isd) in rhs.iter_mut().zip(&qr.inv_sqrt_d) {
                *yi = mul_pow2_safe(*yi, isd, shift);
            }
        }

        let (y_top, y_bot, t_mat) = (qr.y_top.as_ref(), qr.y_bot.as_ref(), qr.t_mat.as_ref());
        // 1. Apply Q^T = I - Y * T^T * Y^T to [rhs; 0_r].
        gemv_panel_into(0.0, w, 1.0, y_top.transpose(), rhs)?;
        upper_tri_mv_into::<true>(t_mat, w, tw);
        gemv_panel_into(1.0, rhs, -1.0, y_top, tw)?;
        gemv_panel_into(0.0, bot, -1.0, y_bot, tw)?;

        // 2. Zero the leading r components of the (N + r) transformed vector.
        if n >= r {
            rhs[..r].fill(0.0);
        } else {
            rhs.fill(0.0);
            bot[..(r - n)].fill(0.0);
        }

        // 3. Apply Q = I - Y * T * Y^T to [rhs; bot], recovering the top N rows.
        gemv_panel_into(0.0, w, 1.0, y_bot.transpose(), bot)?;
        if n > r {
            gemv_panel_into(1.0, w, 1.0, y_top.subrows(r, n - r)?.transpose(), &rhs[r..])?;
        }
        upper_tri_mv_into::<false>(t_mat, w, tw);
        gemv_panel_into(1.0, rhs, -1.0, y_top, tw)?;

        // 4. Unscale by D_P^{-1/2} (and undo power-of-two shift) then undo pivot swaps.
        let mut all_finite = true;
        if shift == 0 {
            for (yi, &isd) in rhs.iter_mut().zip(&qr.inv_sqrt_d) {
                *yi *= isd;
                all_finite &= yi.is_finite();
            }
        } else {
            for (yi, &isd) in rhs.iter_mut().zip(&qr.inv_sqrt_d) {
                *yi = mul_pow2_safe(*yi, isd, -shift);
                all_finite &= yi.is_finite();
            }
        }
        for (k, &piv) in qr.swaps.iter().enumerate().rev() {
            rhs.swap(k, piv);
        }
        if !all_finite {
            return Err(Error::NumericalInstability {
                detail: "LowRankWoodbury::solve_in_place overflowed finite f64 range".to_owned(),
            });
        }
        Ok(())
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
        validate_finite_mat_named("rhs", rhs)?;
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
        validate_finite_mat_named("rhs", rhs)?;
        if n == 0 || ncols == 0 {
            return Ok(());
        }

        let needed = self.solve_mat_workspace_bytes(ncols)?;
        let frame = ws.try_scope(needed)?;

        match &self.backend {
            WoodburyBackend::Diagonal { diag } => {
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
            } => {
                let r = self.rank_dim;
                let (t_buf, mut gf) = frame.try_alloc::<f64>(r * ncols)?;
                let mut t_mat = MatMut::from_col_major_slice_mut(t_buf, r, ncols)?;
                gemm_set(
                    t_mat.reborrow_mut(),
                    w_mat.as_ref().transpose(),
                    rhs,
                    &mut gf,
                )?;
                llt_solve_col_major_with_frame(
                    chol_s.lower_factor(),
                    t_mat.reborrow_mut(),
                    gf.reborrow(),
                )?;
                write_row_scaled_mat(inv_diag, rhs, out.reborrow_mut())?;
                gemm_seq(
                    1.0,
                    out.reborrow_mut(),
                    -*alpha,
                    w_mat.as_ref(),
                    t_mat.as_ref(),
                    &mut gf,
                )?;
                validate_finite_mat_named("out", out.as_ref()).map_err(|_| {
                    Error::NumericalInstability {
                        detail: "LowRankWoodbury::solve_mat_into overflowed finite f64 range"
                            .to_owned(),
                    }
                })
            }
            WoodburyBackend::StabilizedQr(qr) => {
                let r = self.rank_dim;
                let rn = r * ncols;
                let (bot_buf, frame) = frame.try_alloc::<f64>(rn)?;
                let (w_buf, frame) = frame.try_alloc::<f64>(rn)?;
                let (tw_buf, mut gf) = frame.try_alloc::<f64>(rn)?;

                if qr.ordinary_factors && all_in_safe_range_mat(rhs) {
                    out.copy_from(rhs)?;
                    Self::swap_mat_rows(&mut out, &qr.swaps, false);
                    if scale_mat_rows_in_place(&mut out, &qr.inv_sqrt_d) {
                        let mut bot_m = MatMut::from_col_major_slice_mut(bot_buf, r, ncols)?;
                        let mut w_m = MatMut::from_col_major_slice_mut(w_buf, r, ncols)?;
                        let mut tw_m = MatMut::from_col_major_slice_mut(tw_buf, r, ncols)?;
                        let (yt, yb, tm) =
                            (qr.y_top.as_ref(), qr.y_bot.as_ref(), qr.t_mat.as_ref());

                        // 1. Q^T = I - Y * T^T * Y^T on [out; 0_r].
                        gemm_set(w_m.reborrow_mut(), yt.transpose(), out.as_ref(), &mut gf)?;
                        gemm_set(tw_m.reborrow_mut(), tm.transpose(), w_m.as_ref(), &mut gf)?;
                        gemm_sub(out.reborrow_mut(), yt, tw_m.as_ref(), &mut gf)?;
                        gemm_seq(0.0, bot_m.reborrow_mut(), -1.0, yb, tw_m.as_ref(), &mut gf)?;

                        // 2. Zero the leading r rows of [out; bot_m].
                        if n >= r {
                            out.reborrow_mut().subrows_mut(0, r)?.fill(0.0);
                        } else {
                            out.reborrow_mut().fill(0.0);
                            bot_m.reborrow_mut().subrows_mut(0, r - n)?.fill(0.0);
                        }

                        // 3. Q = I - Y * T * Y^T on [out; bot_m], recovering top N rows.
                        gemm_set(w_m.reborrow_mut(), yb.transpose(), bot_m.as_ref(), &mut gf)?;
                        if n > r {
                            let y_tail = yt.subrows(r, n - r)?.transpose();
                            let out_tail = out.as_ref().subrows(r, n - r)?;
                            gemm_seq(1.0, w_m.reborrow_mut(), 1.0, y_tail, out_tail, &mut gf)?;
                        }
                        gemm_set(tw_m.reborrow_mut(), tm, w_m.as_ref(), &mut gf)?;
                        gemm_sub(out.reborrow_mut(), yt, tw_m.as_ref(), &mut gf)?;

                        // 4. Unscale by D_P^{-1/2} and undo pivot swaps.
                        scale_mat_rows_in_place(&mut out, &qr.inv_sqrt_d);
                        Self::swap_mat_rows(&mut out, &qr.swaps, true);
                        return validate_finite_mat_named("out", out.as_ref()).map_err(|_| {
                            Error::NumericalInstability {
                                detail: "LowRankWoodbury::solve_mat_into overflowed finite f64"
                                    .to_owned(),
                            }
                        });
                    }
                }

                // Extreme-scale fallback: solve each column with power-of-two exponent shifting.
                out.copy_from(rhs)?;
                if out.is_col_major() {
                    for j in 0..ncols {
                        if let Some(col) = out.reborrow_mut().col_slice_mut(0, j, n) {
                            Self::solve_stabilized_qr_slice(
                                col,
                                qr,
                                &mut bot_buf[..r],
                                &mut w_buf[..r],
                                &mut tw_buf[..r],
                            )?;
                        }
                    }
                    return Ok(());
                }
                for j in 0..ncols {
                    Self::solve_stabilized_qr_mat_col(
                        &mut out,
                        j,
                        qr,
                        &mut bot_buf[..r],
                        &mut w_buf[..r],
                        &mut tw_buf[..r],
                    )?;
                }
                Ok(())
            }
        }
    }

    fn swap_mat_rows(mat: &mut MatMut<'_, f64>, swaps: &[usize], reverse: bool) {
        let ncols = mat.ncols();
        let mut swap_pair = |k: usize, piv: usize| {
            if k != piv {
                for j in 0..ncols {
                    let a = mat[(k, j)];
                    mat[(k, j)] = mat[(piv, j)];
                    mat[(piv, j)] = a;
                }
            }
        };
        if reverse {
            for (k, &piv) in swaps.iter().enumerate().rev() {
                swap_pair(k, piv);
            }
        } else {
            for (k, &piv) in swaps.iter().enumerate() {
                swap_pair(k, piv);
            }
        }
    }

    #[cold]
    fn solve_stabilized_qr_mat_col(
        out: &mut MatMut<'_, f64>,
        col_idx: usize,
        qr: &StabilizedQrFactors,
        bot: &mut [f64],
        w: &mut [f64],
        tw: &mut [f64],
    ) -> Result<()> {
        let n = out.nrows();
        let (y_top, y_bot, t_mat) = (qr.y_top.as_ref(), qr.y_bot.as_ref(), qr.t_mat.as_ref());
        let r = y_bot.nrows();

        let swap_elem = |out_m: &mut MatMut<'_, f64>, k: usize, piv: usize| {
            if k != piv {
                let a = out_m[(k, col_idx)];
                out_m[(k, col_idx)] = out_m[(piv, col_idx)];
                out_m[(piv, col_idx)] = a;
            }
        };
        for (k, &piv) in qr.swaps.iter().enumerate() {
            swap_elem(out, k, piv);
        }

        let mut min_exp = i32::MAX;
        let mut max_exp = i32::MIN;
        for (i, &isd) in qr.inv_sqrt_d.iter().enumerate() {
            let yi = out[(i, col_idx)];
            if yi != 0.0 {
                let e = ilog2_floor_pos(yi.abs()).saturating_add(ilog2_floor_pos(isd));
                min_exp = min_exp.min(e);
                max_exp = max_exp.max(e);
            }
        }
        if min_exp > max_exp {
            for (k, &piv) in qr.swaps.iter().enumerate().rev() {
                swap_elem(out, k, piv);
            }
            return Ok(());
        }
        let shift = centered_rhs_shift(min_exp, max_exp);
        for (i, &isd) in qr.inv_sqrt_d.iter().enumerate() {
            out[(i, col_idx)] = mul_pow2_safe(out[(i, col_idx)], isd, shift);
        }
        let sub_y_top = |out_m: &mut MatMut<'_, f64>, coeff: &[f64]| {
            for (k, &twk) in coeff.iter().enumerate() {
                if twk != 0.0 {
                    for i in 0..n {
                        out_m[(i, col_idx)] = (-twk).mul_add(y_top[(i, k)], out_m[(i, col_idx)]);
                    }
                }
            }
        };

        for (k, wk) in w.iter_mut().enumerate() {
            *wk = (0..n).fold(0.0_f64, |acc, i| {
                y_top[(i, k)].mul_add(out[(i, col_idx)], acc)
            });
        }
        upper_tri_mv_into::<true>(t_mat, w, tw);
        sub_y_top(out, tw);
        gemv_panel_into(0.0, bot, -1.0, y_bot, tw)?;

        for i in 0..r.min(n) {
            out[(i, col_idx)] = 0.0;
        }
        if r > n {
            bot[..(r - n)].fill(0.0);
        }

        gemv_panel_into(0.0, w, 1.0, y_bot.transpose(), bot)?;
        if n > r {
            for (k, wk) in w.iter_mut().enumerate() {
                *wk = (r..n).fold(*wk, |acc, i| y_top[(i, k)].mul_add(out[(i, col_idx)], acc));
            }
        }
        upper_tri_mv_into::<false>(t_mat, w, tw);
        sub_y_top(out, tw);

        let mut all_finite = true;
        for (i, &isd) in qr.inv_sqrt_d.iter().enumerate() {
            let v = mul_pow2_safe(out[(i, col_idx)], isd, -shift);
            out[(i, col_idx)] = v;
            all_finite &= v.is_finite();
        }
        for (k, &piv) in qr.swaps.iter().enumerate().rev() {
            swap_elem(out, k, piv);
        }
        if !all_finite {
            return Err(Error::NumericalInstability {
                detail: "LowRankWoodbury::solve_mat_into overflowed finite f64 range".to_owned(),
            });
        }
        Ok(())
    }
}
