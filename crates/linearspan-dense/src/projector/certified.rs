//! Strict non-FMA IEEE-754 unconditional two-pass weighted Modified Gram-Schmidt projector
//! ([`CertifiedMgs2Projector`], [`Mgs2ColStatus`]) with incremental a-posteriori certification
//! metadata ($R$, $\widehat{Z} \approx R^{-1}$, $\omega_R \ge \|R^{-1}\|_2$,
//! $\phi_Q \ge \|Q^\top W Q - I_r\|_F$, and per-row leverage norms $\|Q_{i, :}\|_2^2$).
//!
//! Guarantees `0`-ULP bit-for-bit reproducibility across `x86_64` (SSE2 / AVX2 / AVX-512),
//! `aarch64` (NEON), scalar `--no-default-features`, and all operating systems, with zero FMA
//! contraction and zero OS `libm` calls.

#![forbid(unsafe_code)]

use linearspan_core::{
    Error, Mat, MatRef, Result, Workspace, WorkspaceFrame, two_sum, validate_finite_mat_named,
    validate_finite_slice_named,
};

use crate::qr_small::validate_tolerance;
use crate::{ilog2_floor_pos, pow2_f64, scale_by_pow2_exp};

use super::certified_apply::{
    dot_4col_non_fma_4lane, dot2_1col_preweighted_fast, norm_w_non_fma_safe, precompute_wk_lo_fast,
    sub_q_coeff_strip_tiled, sub_q_coeff_strip_tiled_abs_sum,
};
use super::{SMALL_MGS_MAX_RANK, add_ws_bytes, check_mat_bytes, dim_mismatch};

/// Binary64 unit roundoff $u = 2^{-53}$.
pub(super) const U_F64: f64 = pow2_f64(-53);

/// Smallest positive binary64 subnormal $2^{-1074}$.
pub(super) const SUBNORMAL_MIN: f64 = f64::from_bits(1);

/// Veltkamp-Dekker splitting constant $2^{27} + 1$.
const DEKKER_SPLIT: f64 = 134_217_729.0;

/// Strict-normal operand range `[2^-300, 2^300]` where all products `w_i * q_k * q_j` lie in
/// `[2^-900, 2^900]` and branchless Dekker `TwoProd` is mathematically exact with zero overflow
/// or subnormal rounding.
const DOT2_FAST_MIN: f64 = pow2_f64(-300);
const DOT2_FAST_MAX: f64 = pow2_f64(300);

/// Strict-normal `hypot` fast-path range `[2^-450, 2^450]` where `a^2 + b^2 in [2^-900, 2^901]`.
const HYPOT_FAST_LO: f64 = pow2_f64(-450);
const HYPOT_FAST_HI: f64 = pow2_f64(450);
const HYPOT_FAST_GUARD: f64 = 1.0 / (1.0 - 4.0 * U_F64);

/// Pure non-FMA outward-rounded upper bound `>= sqrt(a^2 + b^2)` for `a >= 0.0`, `b >= 0.0`,
/// free of intermediate overflow/underflow and OS `libm` calls.
#[inline(always)]
fn hypot_non_fma_upper(a: f64, b: f64) -> f64 {
    let hi = a.max(b);
    let lo = a.min(b);
    if lo == 0.0 && hi.is_finite() {
        return hi;
    }
    if (HYPOT_FAST_LO..=HYPOT_FAST_HI).contains(&hi) {
        (a * a + b * b).sqrt() * HYPOT_FAST_GUARD
    } else {
        hypot_non_fma_upper_cold(a, b)
    }
}

#[cold]
#[inline(never)]
fn hypot_non_fma_upper_cold(a: f64, b: f64) -> f64 {
    if !a.is_finite() || !b.is_finite() {
        return f64::INFINITY;
    }
    let hi = a.max(b);
    let lo = a.min(b);
    if hi == 0.0 {
        return 0.0;
    }
    if lo == 0.0 {
        return hi;
    }
    let t = lo / hi;
    let scaled = (hi * (1.0 + t * t).sqrt()) / (1.0 - 6.0 * U_F64);
    if hi < f64::MIN_POSITIVE {
        scaled + 2.0 * SUBNORMAL_MIN
    } else {
        scaled
    }
}

/// Outward-rounded norm inflation `>= val * factor` that remains strictly sound even when `val`
/// is a positive subnormal (where multiplicative scaling alone can round down by `0.5 * ULP`).
#[inline]
pub(super) fn inflate_norm_upper(val: f64, factor: f64) -> f64 {
    if val == 0.0 {
        return 0.0;
    }
    let scaled = val * factor;
    if val < f64::MIN_POSITIVE {
        scaled + 2.0 * SUBNORMAL_MIN
    } else {
        scaled
    }
}

/// Higham's error factor $\gamma_n = \frac{n u}{1 - n u}$ ($+\infty$ when $n u \ge 1$).
#[inline]
pub(super) fn gamma(n: usize) -> f64 {
    let nu = (n as f64) * U_F64;
    if nu >= 1.0 {
        f64::INFINITY
    } else {
        nu / (1.0 - nu)
    }
}

/// Maximum rounding depth of [`dot_non_fma_4lane`] on vectors of length `m`.
#[inline]
pub(super) const fn dot_rounding_depth(m: usize, weighted: bool) -> usize {
    (m / 4) + (m % 4) + 2 + if weighted { 1 } else { 0 }
}

/// Pure non-FMA Veltkamp-Dekker 26/27-bit split of a normal binary64 operand.
#[inline(always)]
fn dekker_split(x: f64) -> (f64, f64) {
    let c = DEKKER_SPLIT * x;
    let hi = c - (c - x);
    let lo = x - hi;
    (hi, lo)
}

/// Pure non-FMA Veltkamp-Dekker `TwoProd` for operands strictly inside safe exponent range.
#[inline(always)]
pub(super) fn dekker_two_prod_in_range(a: f64, b: f64) -> (f64, f64) {
    let hi = a * b;
    let (a_hi, a_lo) = dekker_split(a);
    let (b_hi, b_lo) = dekker_split(b);
    let err1 = hi - a_hi * b_hi;
    let err2 = err1 - a_lo * b_hi;
    let err3 = err2 - a_hi * b_lo;
    let lo = (a_lo * b_lo - err3) + 0.0;
    (hi, lo)
}

/// Pure non-FMA Veltkamp-Dekker `TwoProd` with exact power-of-two scaling fallback for
/// extreme exponents and subnormals.
#[inline]
fn two_prod_non_fma(a: f64, b: f64) -> (f64, f64) {
    let ea = ((a.to_bits() >> 52) & 0x7ff) as u32;
    let eb = ((b.to_bits() >> 52) & 0x7ff) as u32;
    if ea.wrapping_sub(28) <= 1990
        && eb.wrapping_sub(28) <= 1990
        && (ea + eb).wrapping_sub(1078) <= 1989
    {
        return dekker_two_prod_in_range(a, b);
    }
    two_prod_non_fma_cold(a, b)
}

#[cold]
#[inline(never)]
fn two_prod_non_fma_cold(a: f64, b: f64) -> (f64, f64) {
    if a == 0.0 || b == 0.0 {
        return (a * b, 0.0);
    }
    let hi = a * b;
    if !hi.is_finite() {
        return (hi, -hi);
    }
    let sa = ilog2_floor_pos(a);
    let sb = ilog2_floor_pos(b);
    let ta = scale_by_pow2_exp(a, -sa);
    let tb = scale_by_pow2_exp(b, -sb);
    let (_, p_lo) = dekker_two_prod_in_range(ta, tb);
    let s = sa + sb;
    if s >= -1022 {
        let lo = if p_lo == 0.0 {
            0.0
        } else {
            scale_by_pow2_exp(p_lo, s)
        };
        (hi, lo)
    } else {
        (hi, 0.0)
    }
}

/// Pure non-FMA Ogita-Rump-Oishi `Dot2` returning `(approx_val, abs_term_sum)` for
/// `init_hi + sum_i w_i * u_i * v_i` (cold extreme-exponent fallback & reference).
#[cold]
#[inline(never)]
fn dot2_weighted_non_fma(u: &[f64], v: &[f64], w_hat: Option<&[f64]>, init_hi: f64) -> (f64, f64) {
    let mut s_hi = init_hi;
    let mut s_lo = 0.0_f64;
    let mut abs_sum = init_hi.abs();
    if let Some(w) = w_hat {
        for ((&wi, &ui), &vi) in w.iter().zip(u).zip(v) {
            let (wu_hi, wu_lo) = two_prod_non_fma(wi, ui);
            let (wp_hi, wp_lo1) = two_prod_non_fma(wu_hi, vi);
            let wp_lo = wp_lo1 + wu_lo * vi;
            let (ns, e) = two_sum(s_hi, wp_hi);
            s_hi = ns;
            s_lo += e + wp_lo;
            abs_sum += wp_hi.abs();
        }
    } else {
        for (&ui, &vi) in u.iter().zip(v) {
            let (p_hi, p_lo) = two_prod_non_fma(ui, vi);
            let (ns, e) = two_sum(s_hi, p_hi);
            s_hi = ns;
            s_lo += e + p_lo;
            abs_sum += p_hi.abs();
        }
    }
    (s_hi + s_lo, abs_sum)
}

/// Compute lossless power-of-two column equilibration exponent `e_k` such that
/// $\tilde{b} = 2^{e_k} b$, returning `(e_k, is_zero, is_lossless)`.
fn choose_col_pow2_exp(col: &[f64]) -> (i32, bool, bool) {
    let mut e_min = i32::MAX;
    let mut e_max = i32::MIN;
    for &x in col {
        if x != 0.0 {
            let e = ilog2_floor_pos(x);
            if e < e_min {
                e_min = e;
            }
            if e > e_max {
                e_max = e;
            }
        }
    }
    if e_min > e_max {
        return (0, true, true);
    }
    let e_lo = if e_min < -1022 { 0 } else { -1022 - e_min };
    let e_hi = 380 - e_max;
    if e_lo <= e_hi {
        ((-e_max).clamp(e_lo, e_hi), false, true)
    } else {
        (e_hi, false, false)
    }
}

fn try_alloc_vec<T: Clone>(len: usize, val: T) -> Result<Vec<T>> {
    let mut v = Vec::new();
    v.try_reserve_exact(len)
        .map_err(|_| Error::AllocationFailed {
            bytes: len.saturating_mul(size_of::<T>()),
            align: align_of::<T>(),
        })?;
    v.resize(len, val);
    Ok(v)
}

fn try_vec_with_capacity<T>(cap: usize) -> Result<Vec<T>> {
    let mut v = Vec::new();
    v.try_reserve_exact(cap)
        .map_err(|_| Error::AllocationFailed {
            bytes: cap.saturating_mul(size_of::<T>()),
            align: align_of::<T>(),
        })?;
    Ok(v)
}

/// Validate strictly positive finite weights and compute lossless even power-of-two shift
/// $W \mapsto \hat{W} = 2^{2 s_w} W$.
fn build_scaled_weights(
    context: &str,
    dim: usize,
    weights: Option<&[f64]>,
) -> Result<(i32, Option<Vec<f64>>)> {
    let Some(w) = weights else {
        return Ok((0, None));
    };
    if w.len() != dim {
        return Err(dim_mismatch(
            &format!("{context} weights length"),
            dim,
            w.len(),
        ));
    }
    if dim == 0 {
        return Ok((0, None));
    }
    validate_finite_slice_named("weights", w)?;
    let mut min_ew = i32::MAX;
    let mut max_ew = i32::MIN;
    for (i, &wi) in w.iter().enumerate() {
        if wi <= 0.0 {
            return Err(Error::InvalidInput {
                detail: format!(
                    "{context} requires strictly positive weights, got {wi} at index {i}"
                ),
            });
        }
        let e = ilog2_floor_pos(wi);
        if e < min_ew {
            min_ew = e;
        }
        if e > max_ew {
            max_ew = e;
        }
    }
    let s_w = if min_ew >= -200 && max_ew <= 200 {
        0
    } else {
        let sum_e = i64::from(min_ew) + i64::from(max_ew);
        -(sum_e.div_euclid(4)) as i32
    };
    let mut w_hat = try_alloc_vec(dim, 0.0_f64)?;
    if s_w == 0 {
        w_hat.copy_from_slice(w);
    } else {
        let shift = 2 * s_w;
        for (slot, &wi) in w_hat.iter_mut().zip(w) {
            let sw = scale_by_pow2_exp(wi, shift);
            if !sw.is_finite() || sw < f64::MIN_POSITIVE {
                return Err(Error::NumericalInstability {
                    detail: format!(
                        "{context}: weight dynamic range exceeds representable normal f64 span"
                    ),
                });
            }
            *slot = sw;
        }
    }
    Ok((s_w, Some(w_hat)))
}

/// Outcome of orthogonalizing a single candidate basis column in [`CertifiedMgs2Projector`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Mgs2ColStatus {
    /// Column was accepted into the $W$-orthonormal basis at zero-based index `basis_col`
    /// ($0 \le \text{basis\_col} < r$) with equilibrated diagonal entry `diag_r` ($R_{k, k} > 0$).
    Accepted {
        /// Zero-based column index in [`CertifiedMgs2Projector::basis`] ($Q$) and
        /// [`CertifiedMgs2Projector::r_factor`] ($R$).
        basis_col: usize,
        /// Post-orthogonalization residual $W$-norm $R_{k, k} = \|v^{(2)}\|_W > 0$ of
        /// $\tilde{b} = 2^{\text{scale\_exp}} b$.
        diag_r: f64,
        /// Pre-orthogonalization equilibrated column $W$-norm $\|\tilde{b}\|_W > 0$.
        scaled_norm: f64,
        /// Exact power-of-two equilibration exponent $e_k$ ($\tilde{b} = 2^{e_k} b$).
        scale_exp: i32,
    },
    /// Column was rejected as zero, numerically collinear
    /// ($R_{k, k} \le \tau_{\text{rel}} \|\tilde{b}\|_W$), or exceeding ambient space dimension
    /// ($r == m$), leaving projector state unchanged.
    RankDeficient {
        /// Post-orthogonalization residual $W$-norm $\|v^{(2)}\|_W \ge 0$ in equilibrated
        /// coordinates.
        residual_norm: f64,
        /// Pre-orthogonalization equilibrated column $W$-norm $\|\tilde{b}\|_W \ge 0$ (`0.0` if
        /// input was zero).
        scaled_norm: f64,
        /// Exact power-of-two equilibration exponent $e_k$ (`0` if input was zero).
        scale_exp: i32,
    },
}

impl Mgs2ColStatus {
    /// Returns `true` iff this status is [`Self::Accepted`].
    #[inline]
    #[must_use]
    pub const fn is_accepted(&self) -> bool {
        matches!(self, Self::Accepted { .. })
    }

    /// Post-orthogonalization residual $W$-norm (`diag_r` when accepted, `residual_norm` when
    /// rejected).
    #[inline]
    #[must_use]
    pub const fn residual_norm(&self) -> f64 {
        match *self {
            Self::Accepted { diag_r, .. } => diag_r,
            Self::RankDeficient { residual_norm, .. } => residual_norm,
        }
    }

    /// Pre-orthogonalization equilibrated column $W$-norm $\|\tilde{b}\|_W$.
    #[inline]
    #[must_use]
    pub const fn scaled_norm(&self) -> f64 {
        match *self {
            Self::Accepted { scaled_norm, .. } | Self::RankDeficient { scaled_norm, .. } => {
                scaled_norm
            }
        }
    }

    /// Exact power-of-two equilibration exponent $e_k$.
    #[inline]
    #[must_use]
    pub const fn scale_exp(&self) -> i32 {
        match *self {
            Self::Accepted { scale_exp, .. } | Self::RankDeficient { scale_exp, .. } => scale_exp,
        }
    }
}

/// Strict non-FMA IEEE-754 unconditional two-pass weighted Modified Gram-Schmidt projector with
/// incremental a-posteriori certification metadata ($R$, $\widehat{Z} \approx R^{-1}$,
/// $\omega_R \ge \|R^{-1}\|_2$, $\phi_Q \ge \|Q^\top W Q - I_r\|_F$, per-row leverage norms
/// $\|Q_{i, :}\|_2^2$, and non-asymptotic componentwise residual error bounds $\delta_i$).
///
/// Guarantees `0`-ULP bit-for-bit reproducibility across `x86_64` (SSE2 / AVX2 / AVX-512),
/// `aarch64` (NEON), scalar `--no-default-features`, and all operating systems, with zero FMA
/// contraction and zero OS `libm` calls.
#[derive(Debug, Clone)]
pub struct CertifiedMgs2Projector {
    dim: usize,
    basis_rank: usize,
    basis_cap: usize,
    candidate_count: usize,
    rel_tol: f64,
    ws_bytes: usize,
    weight_half_exp: i32,
    w_hat: Option<Vec<f64>>,
    /// Column-major `dim x phys_cap` basis $Q$ in caller's $W$-metric ($Q^\top W Q \approx I_r$).
    q_mat: Mat<f64>,
    /// Column-major `dim x phys_cap` internal basis $\hat{Q} = 2^{-s_w} Q$ when
    /// `weight_half_exp != 0` (`None` when `weight_half_exp == 0`, where $\hat{Q} == Q$).
    q_hat_mat: Option<Mat<f64>>,
    /// Column-major `dim x phys_cap` pre-weighted internal basis $\hat{Q}_W = \hat{W} \hat{Q}$
    /// when weighted (`None` when unweighted).
    qw_hat_mat: Option<Mat<f64>>,
    /// Column-major `phys_cap x phys_cap` upper-triangular factor $R$ ($B D_{\text{eq}} \approx Q R$).
    r_mat: Mat<f64>,
    /// Column-major `phys_cap x phys_cap` upper-triangular approximate inverse $\widehat{Z} \approx R^{-1}$.
    r_inv_mat: Mat<f64>,
    scale_exps: Vec<i32>,
    kept_cols: Vec<usize>,
    build_statuses: Vec<Mgs2ColStatus>,
    /// Certified upper bound on `||hat_W^{1/2} 1||_2 = sqrt(sum_i hat_w_i)` (retained across reset).
    w_hat_sum_sqrt: f64,
    /// `true` iff `w_hat` is `None` or every `hat_w_i in [2^-300, 2^300]` (retained across reset).
    w_hat_dot2_fast: bool,
    /// `true` iff every nonzero entry of active `hat_Q[:, 0..r]` lies in `[2^-300, 2^300]`.
    q_hat_dot2_fast: bool,
    q_row_sq: Vec<f64>,
    q_hat_row_bound: Vec<f64>,
    e_row_bound: Vec<f64>,
    phi_q: f64,
    r_frob_hat: f64,
    z_frob_hat: f64,
    omega_r_hat: f64,
    omega_r: f64,
    eps_r_hat: f64,
}

impl CertifiedMgs2Projector {
    /// Default relative residual norm collinearity threshold (`1e-9`, corresponding to squared
    /// ratio `1e-18`).
    pub const DEFAULT_REL_TOL: f64 = 1e-9;

    /// Build a certified strict non-FMA two-pass weighted MGS2 projector for ambient dimension
    /// `dim` ($m$), optional strictly positive weights `weights`, dense basis columns `basis_cols`
    /// ($m \times k$), and optional relative residual norm threshold `rel_tol` (default
    /// [`Self::DEFAULT_REL_TOL`]).
    ///
    /// Columns whose post-orthogonalization residual norm satisfies
    /// $\|v^{(2)}\|_W \le \tau_{\text{rel}} \|\tilde{b}\|_W$ (or zero / exceeding `dim`) are
    /// recorded as [`Mgs2ColStatus::RankDeficient`] in [`Self::build_col_statuses`] and skipped.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`], [`Error::NonFiniteInput`], [`Error::InvalidInput`],
    /// [`Error::AllocationFailed`], or [`Error::NumericalInstability`].
    pub fn build(
        dim: usize,
        weights: Option<&[f64]>,
        basis_cols: MatRef<'_, f64>,
        rel_tol: Option<f64>,
    ) -> Result<Self> {
        Self::build_inner(dim, weights, basis_cols, rel_tol, false)
    }

    /// Build a certified strict non-FMA two-pass weighted MGS2 projector requiring full column
    /// rank across all `basis_cols.ncols()` columns.
    ///
    /// Fails closed immediately with [`Error::SingularMatrix`] on the earliest column that is
    /// zero, numerically collinear with prior columns, or exceeds `dim`.
    ///
    /// # Errors
    ///
    /// Returns all validation/numerical errors of [`Self::build`], plus [`Error::SingularMatrix`]
    /// if any candidate column is rejected as rank-deficient.
    pub fn build_full_rank(
        dim: usize,
        weights: Option<&[f64]>,
        basis_cols: MatRef<'_, f64>,
        rel_tol: Option<f64>,
    ) -> Result<Self> {
        Self::build_inner(dim, weights, basis_cols, rel_tol, true)
    }

    fn build_inner(
        dim: usize,
        weights: Option<&[f64]>,
        basis_cols: MatRef<'_, f64>,
        rel_tol: Option<f64>,
        require_full_rank: bool,
    ) -> Result<Self> {
        let context = if require_full_rank {
            "CertifiedMgs2Projector::build_full_rank"
        } else {
            "CertifiedMgs2Projector::build"
        };
        check_mat_bytes(context, basis_cols)?;
        if basis_cols.nrows() != dim {
            return Err(dim_mismatch(
                &format!("{context} basis_cols.nrows"),
                dim,
                basis_cols.nrows(),
            ));
        }
        let (s_w, w_hat) = build_scaled_weights(context, dim, weights)?;
        validate_finite_mat_named("basis_cols", basis_cols)?;
        let tau = match rel_tol {
            Some(t) => {
                validate_tolerance("rel_tol", t)?;
                t
            }
            None => Self::DEFAULT_REL_TOL,
        };

        let k = basis_cols.ncols();
        let mut proj = Self::alloc_empty(context, dim, s_w, w_hat, k, tau)?;
        proj.build_statuses = try_vec_with_capacity(k)?;

        if k > 0 {
            let ws_need = Self::append_col_workspace_bytes(dim, k)?;
            let mut ws = Workspace::with_capacity_bytes(ws_need)?;
            let strided_cm = basis_cols.try_strided_col_major();
            let mut col_tmp = if strided_cm.is_some() {
                Vec::new()
            } else {
                try_alloc_vec(dim, 0.0_f64)?
            };

            for j in 0..k {
                let col_slice: &[f64] = if let Some((data, cs)) = strided_cm {
                    if dim == 0 {
                        &[]
                    } else {
                        &data[j * cs..j * cs + dim]
                    }
                } else {
                    for (i, slot) in col_tmp.iter_mut().enumerate() {
                        *slot = basis_cols[(i, j)];
                    }
                    &col_tmp
                };
                let status = proj.append_col_in_place(col_slice, &mut ws)?;
                if require_full_rank && !status.is_accepted() {
                    return Err(Error::SingularMatrix {
                        detail: format!(
                            "{context}: column {j} is rank-deficient (residual_norm = {:.3e}, scaled_norm = {:.3e})",
                            status.residual_norm(),
                            status.scaled_norm()
                        ),
                    });
                }
                proj.build_statuses.push(status);
            }
        }

        proj.basis_cap = proj.basis_rank;
        Ok(proj)
    }

    /// Pre-allocate an empty certified strict non-FMA MGS2 projector (`basis_rank() == 0`) for
    /// ambient dimension `dim`, optional strictly positive weights `weights`, reserved dense basis
    /// column capacity `max_basis_cols`, and optional relative residual norm threshold `rel_tol`
    /// (default [`Self::DEFAULT_REL_TOL`]).
    ///
    /// Subsequent [`Self::append_col_in_place`] and [`Self::append_col_in_place_with_frame`] calls
    /// perform strictly `0` heap allocations across up to `max_basis_cols` accepted columns.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`], [`Error::NonFiniteInput`], [`Error::InvalidInput`],
    /// [`Error::AllocationFailed`], or [`Error::NumericalInstability`].
    pub fn with_capacity(
        dim: usize,
        weights: Option<&[f64]>,
        max_basis_cols: usize,
        rel_tol: Option<f64>,
    ) -> Result<Self> {
        let context = "CertifiedMgs2Projector::with_capacity";
        let (s_w, w_hat) = build_scaled_weights(context, dim, weights)?;
        let tau = match rel_tol {
            Some(t) => {
                validate_tolerance("rel_tol", t)?;
                t
            }
            None => Self::DEFAULT_REL_TOL,
        };
        Self::alloc_empty(context, dim, s_w, w_hat, max_basis_cols, tau)
    }

    fn alloc_empty(
        context: &str,
        dim: usize,
        weight_half_exp: i32,
        w_hat: Option<Vec<f64>>,
        max_basis_cols: usize,
        rel_tol: f64,
    ) -> Result<Self> {
        let phys_cap = dim.min(max_basis_cols);
        dim.checked_mul(phys_cap)
            .and_then(|e| e.checked_mul(size_of::<f64>()))
            .ok_or_else(|| Error::InvalidInput {
                detail: format!("{context}: basis matrix byte count overflows usize"),
            })?;
        phys_cap
            .checked_mul(phys_cap)
            .and_then(|e| e.checked_mul(size_of::<f64>()))
            .ok_or_else(|| Error::InvalidInput {
                detail: format!("{context}: triangular factor byte count overflows usize"),
            })?;

        let q_mat = Mat::try_zeros(dim, phys_cap)?;
        let q_hat_mat = if weight_half_exp != 0 {
            Some(Mat::try_zeros(dim, phys_cap)?)
        } else {
            None
        };
        let qw_hat_mat = if w_hat.is_some() {
            Some(Mat::try_zeros(dim, phys_cap)?)
        } else {
            None
        };
        let r_mat = Mat::try_zeros(phys_cap, phys_cap)?;
        let r_inv_mat = Mat::try_zeros(phys_cap, phys_cap)?;
        let scale_exps = try_vec_with_capacity(phys_cap)?;
        let kept_cols = try_vec_with_capacity(phys_cap)?;
        let q_row_sq = try_alloc_vec(dim, 0.0_f64)?;
        let q_hat_row_bound = try_alloc_vec(dim, 0.0_f64)?;
        let e_row_bound = try_alloc_vec(dim, 0.0_f64)?;
        let (w_hat_sum_sqrt, w_hat_dot2_fast) = if dim == 0 {
            (0.0, true)
        } else if let Some(w) = w_hat.as_deref() {
            let mut acc = 0.0_f64;
            let mut fast = true;
            for &wi in w {
                acc = hypot_non_fma_upper(acc, wi.sqrt());
                fast &= (DOT2_FAST_MIN..=DOT2_FAST_MAX).contains(&wi);
            }
            (acc / (1.0 - 2.0 * U_F64), fast)
        } else {
            ((dim as f64).sqrt() / (1.0 - 2.0 * U_F64), true)
        };

        Ok(Self {
            dim,
            basis_rank: 0,
            basis_cap: max_basis_cols,
            candidate_count: 0,
            rel_tol,
            ws_bytes: 0,
            weight_half_exp,
            w_hat,
            q_mat,
            q_hat_mat,
            qw_hat_mat,
            r_mat,
            r_inv_mat,
            scale_exps,
            kept_cols,
            build_statuses: Vec::new(),
            w_hat_sum_sqrt,
            w_hat_dot2_fast,
            q_hat_dot2_fast: true,
            q_row_sq,
            q_hat_row_bound,
            e_row_bound,
            phi_q: 0.0,
            r_frob_hat: 0.0,
            z_frob_hat: 0.0,
            omega_r_hat: 0.0,
            omega_r: 0.0,
            eps_r_hat: 0.0,
        })
    }

    /// Reset `basis_rank` to `0` and clear incremental certification accumulators in $O(m)$ time
    /// with `0` heap allocations or deallocations, retaining `dim`, `weights`, `tolerance`, and
    /// `capacity_cols`.
    pub fn reset(&mut self) {
        self.basis_rank = 0;
        self.candidate_count = 0;
        self.ws_bytes = 0;
        self.scale_exps.clear();
        self.kept_cols.clear();
        self.build_statuses.clear();
        self.q_hat_dot2_fast = true;
        self.q_row_sq.fill(0.0);
        self.q_hat_row_bound.fill(0.0);
        self.e_row_bound.fill(0.0);
        self.phi_q = 0.0;
        self.r_frob_hat = 0.0;
        self.z_frob_hat = 0.0;
        self.omega_r_hat = 0.0;
        self.omega_r = 0.0;
        self.eps_r_hat = 0.0;
    }

    /// Monotone 64-byte aligned [`Workspace`] capacity in bytes required by
    /// [`Self::append_col_in_place`] and [`Self::append_col_in_place_with_frame`] for ambient
    /// dimension `dim` and reserved capacity up to `max_basis_cols`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::AllocationFailed`] if the byte budget overflows addressable [`Workspace`]
    /// limits.
    pub fn append_col_workspace_bytes(dim: usize, max_basis_cols: usize) -> Result<usize> {
        if dim == 0 || max_basis_cols == 0 {
            return Ok(0);
        }
        let r_cap = dim.min(max_basis_cols);
        let v_bytes = Workspace::bytes_for::<f64>(dim)?;
        let vv_bytes = add_ws_bytes(v_bytes, v_bytes)?;
        let h_bytes = if r_cap <= SMALL_MGS_MAX_RANK {
            0
        } else {
            let one = Workspace::bytes_for::<f64>(r_cap)?;
            add_ws_bytes(one, one)?
        };
        add_ws_bytes(vv_bytes, h_bytes)
    }

    fn current_append_workspace_bytes(&self) -> Result<usize> {
        if self.dim == 0 {
            return Ok(0);
        }
        let v_bytes = Workspace::bytes_for::<f64>(self.dim)?;
        let vv_bytes = add_ws_bytes(v_bytes, v_bytes)?;
        let h_bytes = if self.basis_rank <= SMALL_MGS_MAX_RANK {
            0
        } else {
            let one = Workspace::bytes_for::<f64>(self.basis_rank)?;
            add_ws_bytes(one, one)?
        };
        add_ws_bytes(vv_bytes, h_bytes)
    }

    /// Orthogonalize a single candidate column `col` (length `dim`) against $\operatorname{span}(Q)$
    /// via unconditional strict non-FMA two-pass weighted MGS2 and conditionally append it to the
    /// active basis and certification metadata in $O(m r + r^2)$ time with strictly `0` heap
    /// allocations once `ws` holds at least
    /// [`Self::append_col_workspace_bytes`]`(self.dim(), self.capacity_cols())` bytes.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`] if `col.len() != self.dim()`,
    /// [`Error::NonFiniteInput`] if `col` contains `NaN` or infinite values,
    /// [`Error::InvalidInput`] if `self.basis_rank() >= self.capacity_cols()`,
    /// [`Error::AllocationFailed`] if `ws` cannot reserve scratch space, or
    /// [`Error::NumericalInstability`] on unrepresentable overflow/underflow. Every error leaves
    /// `self` 100% atomically unchanged.
    pub fn append_col_in_place(
        &mut self,
        col: &[f64],
        ws: &mut Workspace,
    ) -> Result<Mgs2ColStatus> {
        self.validate_append_args(col)?;
        let needed = self.current_append_workspace_bytes()?;
        let frame = ws.try_scope(needed)?;
        self.append_col_validated_with_frame(col, frame)
    }

    /// Orthogonalize and conditionally append `col` in $O(m r + r^2)$ time using a pre-sized
    /// [`WorkspaceFrame`] with strictly `0` heap allocations.
    ///
    /// Shares the exact semantics and atomic fail-closed guarantees of
    /// [`Self::append_col_in_place`].
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`], [`Error::NonFiniteInput`], [`Error::InvalidInput`],
    /// [`Error::AllocationFailed`], or [`Error::NumericalInstability`].
    pub fn append_col_in_place_with_frame(
        &mut self,
        col: &[f64],
        frame: WorkspaceFrame<'_>,
    ) -> Result<Mgs2ColStatus> {
        self.validate_append_args(col)?;
        let needed = self.current_append_workspace_bytes()?;
        if frame.remaining_bytes() < needed {
            return Err(Error::AllocationFailed {
                bytes: needed,
                align: 64,
            });
        }
        self.append_col_validated_with_frame(col, frame)
    }

    fn validate_append_args(&self, col: &[f64]) -> Result<()> {
        if col.len() != self.dim {
            return Err(dim_mismatch(
                "CertifiedMgs2Projector::append_col_in_place col length",
                self.dim,
                col.len(),
            ));
        }
        validate_finite_slice_named("col", col)?;
        if self.basis_rank >= self.basis_cap {
            return Err(Error::InvalidInput {
                detail: format!(
                    "CertifiedMgs2Projector::append_col_in_place capacity exhausted (basis_rank = {}, capacity_cols = {})",
                    self.basis_rank, self.basis_cap
                ),
            });
        }
        Ok(())
    }

    fn append_col_validated_with_frame(
        &mut self,
        col: &[f64],
        frame: WorkspaceFrame<'_>,
    ) -> Result<Mgs2ColStatus> {
        let m = self.dim;
        let r = self.basis_rank;
        if m == 0 {
            self.candidate_count += 1;
            return Ok(Mgs2ColStatus::RankDeficient {
                residual_norm: 0.0,
                scaled_norm: 0.0,
                scale_exp: 0,
            });
        }

        let (v, frame) = frame.try_alloc::<f64>(m)?;
        let (v_sum_abs, frame) = frame.try_alloc::<f64>(m)?;
        let mut h1_stack = [0.0_f64; SMALL_MGS_MAX_RANK];
        let mut h2_stack = [0.0_f64; SMALL_MGS_MAX_RANK];
        let (h1, h2): (&mut [f64], &mut [f64]) = if r <= SMALL_MGS_MAX_RANK {
            (&mut h1_stack[..r], &mut h2_stack[..r])
        } else {
            let (h1_buf, frame) = frame.try_alloc::<f64>(r)?;
            let (h2_buf, _) = frame.try_alloc::<f64>(r)?;
            (h1_buf, h2_buf)
        };

        let (e_k, is_zero, is_lossless) = choose_col_pow2_exp(col);
        if is_zero {
            self.candidate_count += 1;
            return Ok(Mgs2ColStatus::RankDeficient {
                residual_norm: 0.0,
                scaled_norm: 0.0,
                scale_exp: 0,
            });
        }

        for (slot, &x) in v.iter_mut().zip(col) {
            let sx = scale_by_pow2_exp(x, e_k);
            if !sx.is_finite() || (!is_lossless && x != 0.0 && sx == 0.0) {
                return Err(Error::NumericalInstability {
                    detail: "CertifiedMgs2Projector column equilibration exceeded representable f64 range"
                        .to_owned(),
                });
            }
            *slot = sx;
        }

        let (norm0_hat, _, _) = norm_w_non_fma_safe(v, self.w_hat.as_deref())?;
        let scaled_norm = scale_by_pow2_exp(norm0_hat, -self.weight_half_exp);
        if !norm0_hat.is_finite() || !scaled_norm.is_finite() {
            return Err(Error::NumericalInstability {
                detail: "CertifiedMgs2Projector equilibrated column norm overflowed finite f64"
                    .to_owned(),
            });
        }
        if scaled_norm == 0.0 || r >= m {
            self.candidate_count += 1;
            return Ok(Mgs2ColStatus::RankDeficient {
                residual_norm: 0.0,
                scaled_norm,
                scale_exp: e_k,
            });
        }

        let norm1_hat = if r > 0 {
            let q_hat_flat = self.q_hat_flat();
            let qw_hat_flat = self.qw_hat_flat();
            let w_hat_ref = self.w_hat.as_deref();

            linearspan_blas::with_simd(
                #[inline(always)]
                || -> Result<f64> {
                    // Pass 1: h1 = hat_Q_W^T v^(0), v^(1) = v^(0) - hat_Q h1,
                    // v_sum_abs[i] = |v^(0)_i| + |v^(1)_i|.
                    dot_4col_non_fma_4lane(
                        qw_hat_flat,
                        m,
                        v,
                        h1,
                        "CertifiedMgs2Projector Pass-1 inner product overflowed finite f64",
                    )?;
                    sub_q_coeff_strip_tiled_abs_sum(
                        q_hat_flat,
                        m,
                        v,
                        v_sum_abs,
                        h1,
                        "CertifiedMgs2Projector Pass-1 residual overflowed finite f64",
                    )?;
                    let (n1, _, _) = norm_w_non_fma_safe(v, w_hat_ref)?;
                    if !n1.is_finite() {
                        return Err(Error::NumericalInstability {
                            detail: "CertifiedMgs2Projector Pass-1 norm overflowed finite f64"
                                .to_owned(),
                        });
                    }

                    // Pass 2 (unconditional): h2 = hat_Q_W^T v^(1), v^(2) = v^(1) - hat_Q h2.
                    dot_4col_non_fma_4lane(
                        qw_hat_flat,
                        m,
                        v,
                        h2,
                        "CertifiedMgs2Projector Pass-2 inner product overflowed finite f64",
                    )?;
                    sub_q_coeff_strip_tiled(
                        q_hat_flat,
                        m,
                        v,
                        h2,
                        "CertifiedMgs2Projector Pass-2 residual overflowed finite f64",
                    )?;
                    Ok(n1)
                },
            )?
        } else {
            norm0_hat
        };

        let (r_kk_hat, prescale_exp, div_denom) = norm_w_non_fma_safe(v, self.w_hat.as_deref())?;
        let diag_r = scale_by_pow2_exp(r_kk_hat, -self.weight_half_exp);
        if !r_kk_hat.is_finite() || !diag_r.is_finite() {
            return Err(Error::NumericalInstability {
                detail: "CertifiedMgs2Projector residual norm overflowed finite f64".to_owned(),
            });
        }
        if r_kk_hat <= self.rel_tol * norm0_hat || diag_r == 0.0 {
            self.candidate_count += 1;
            return Ok(Mgs2ColStatus::RankDeficient {
                residual_norm: diag_r,
                scaled_norm,
                scale_exp: e_k,
            });
        }

        // Write normalized column into inactive slot `r` (past active `0..r`) and validate
        // finiteness before committing any observable state change.
        let s_w = self.weight_half_exp;
        let col_start = r * m;
        let col_end = col_start + m;
        let mut col_dot2_fast = true;
        {
            let q_slice =
                self.q_mat
                    .try_as_col_major_slice_mut()
                    .ok_or_else(|| Error::InvalidInput {
                        detail:
                            "CertifiedMgs2Projector internal Q buffer layout invariant violated"
                                .to_owned(),
                    })?;
            let q_dst = &mut q_slice[col_start..col_end];
            let mut q_hat_dst = self
                .q_hat_mat
                .as_mut()
                .and_then(|mat| mat.try_as_col_major_slice_mut())
                .map(|s| &mut s[col_start..col_end]);
            let mut qw_hat_dst = self
                .qw_hat_mat
                .as_mut()
                .and_then(|mat| mat.try_as_col_major_slice_mut())
                .map(|s| &mut s[col_start..col_end]);
            let w_hat_ref = self.w_hat.as_deref();

            for (i, &vi) in v.iter().enumerate() {
                let num = if prescale_exp == 0 {
                    vi
                } else {
                    scale_by_pow2_exp(vi, -prescale_exp)
                };
                let q_hat_i = num / div_denom;
                let q_i = if s_w == 0 {
                    q_hat_i
                } else {
                    scale_by_pow2_exp(q_hat_i, s_w)
                };
                if !q_hat_i.is_finite() || !q_i.is_finite() || (q_hat_i != 0.0 && q_i == 0.0) {
                    return Err(Error::NumericalInstability {
                        detail:
                            "CertifiedMgs2Projector normalized basis entry exceeded representable f64 range"
                                .to_owned(),
                    });
                }
                let qha = q_hat_i.abs();
                col_dot2_fast &= qha == 0.0 || (DOT2_FAST_MIN..=DOT2_FAST_MAX).contains(&qha);
                q_dst[i] = q_i;
                if let Some(qh) = q_hat_dst.as_deref_mut() {
                    qh[i] = q_hat_i;
                }
                if let (Some(w), Some(qwh)) = (w_hat_ref, qw_hat_dst.as_deref_mut()) {
                    let qwh_i = w[i] * q_hat_i;
                    if !qwh_i.is_finite() {
                        return Err(Error::NumericalInstability {
                            detail:
                                "CertifiedMgs2Projector weighted basis entry overflowed finite f64"
                                    .to_owned(),
                        });
                    }
                    qwh[i] = qwh_i;
                }
            }
        }

        // Write column `r` of upper-triangular `R` (inactive slot) and check finiteness.
        for j in 0..r {
            let r_jr = scale_by_pow2_exp(h1[j] + h2[j], -s_w);
            if !r_jr.is_finite() {
                return Err(Error::NumericalInstability {
                    detail: "CertifiedMgs2Projector upper-triangular R entry overflowed finite f64"
                        .to_owned(),
                });
            }
            self.r_mat[(j, r)] = r_jr;
        }
        self.r_mat[(r, r)] = diag_r;

        let (h1_norm_raw, _, _) = norm_w_non_fma_safe(h1, None)?;
        let (h2_norm_raw, _, _) = norm_w_non_fma_safe(h2, None)?;
        let next_ws = Self::project_workspace_bytes(r + 1)?;

        // --- Commit barrier: no fallible operations beyond this point ---
        self.q_hat_dot2_fast &= col_dot2_fast;
        self.commit_certification_column(
            r,
            diag_r,
            r_kk_hat,
            norm0_hat,
            norm1_hat,
            h1_norm_raw,
            h2_norm_raw,
            v_sum_abs,
            v,
        );
        self.scale_exps.push(e_k);
        self.kept_cols.push(self.candidate_count);
        self.candidate_count += 1;
        self.basis_rank = r + 1;
        self.ws_bytes = next_ws;

        Ok(Mgs2ColStatus::Accepted {
            basis_col: r,
            diag_r,
            scaled_norm,
            scale_exp: e_k,
        })
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "Incremental commit updates R^{-1}, phi_Q, eps_R_hat, and per-row bounds from validated pass scalars."
    )]
    fn commit_certification_column(
        &mut self,
        r: usize,
        diag_r: f64,
        r_kk_hat: f64,
        norm0_hat: f64,
        norm1_hat: f64,
        h1_norm_raw: f64,
        h2_norm_raw: f64,
        v_sum_abs: &[f64],
        wk_lo_scratch: &mut [f64],
    ) {
        let m = self.dim;
        let r_new = r + 1;
        let s_w = self.weight_half_exp;

        // 1. Incremental O(r^2) back-substitution for column `r` of Z ≈ R^{-1} and scale-free
        //    hat-coordinate Frobenius norms ||hat_R||_F, ||hat_Z||_F, omega_R_hat >= ||hat_R^{-1}||_2.
        self.r_inv_mat[(r, r)] = 1.0 / diag_r;
        for i in (0..r).rev() {
            let mut acc = 0.0_f64;
            for j in (i + 1)..=r {
                acc += self.r_mat[(i, j)] * self.r_inv_mat[(j, r)];
            }
            self.r_inv_mat[(i, r)] = -acc / self.r_mat[(i, i)];
        }
        for i in 0..r_new {
            let r_hat_ir = scale_by_pow2_exp(self.r_mat[(i, r)], s_w);
            let z_hat_ir = scale_by_pow2_exp(self.r_inv_mat[(i, r)], -s_w);
            self.r_frob_hat = hypot_non_fma_upper(self.r_frob_hat, r_hat_ir.abs());
            self.z_frob_hat = hypot_non_fma_upper(self.z_frob_hat, z_hat_ir.abs());
        }
        let eta_r = (gamma(r_new) * self.r_frob_hat * self.z_frob_hat) / (1.0 - 4.0 * U_F64);
        let omega_hat = if eta_r < 1.0 && eta_r.is_finite() {
            self.z_frob_hat / ((1.0 - eta_r) * (1.0 - 4.0 * U_F64))
        } else {
            f64::INFINITY
        };
        self.omega_r_hat = if omega_hat.is_nan() {
            f64::INFINITY
        } else {
            omega_hat
        };
        let omega_scaled = scale_by_pow2_exp(self.omega_r_hat, s_w);
        self.omega_r = if omega_scaled.is_finite()
            && self.omega_r_hat > 0.0
            && omega_scaled < f64::MIN_POSITIVE
        {
            omega_scaled + SUBNORMAL_MIN
        } else {
            omega_scaled
        };

        // 2. Incremental O(m * r) orthogonality defect phi_Q >= ||Q^T W Q - I||_F via Dot2.
        let phi_prev = self.phi_q;
        let g_m2 = gamma(m + 2);
        let g_err_factor = g_m2 * g_m2 + 3.0 * (U_F64 * U_F64);
        let m_denom = (1.0 - (m as f64) * U_F64).max(1e-300);
        let dot2_sub_guard = 0.5 * (m as f64) * SUBNORMAL_MIN;
        let w_hat_ref = self.w_hat.as_deref();
        let q_hat_flat = match &self.q_hat_mat {
            Some(mat) => mat.as_ref().as_storage_slice(),
            None => self.q_mat.as_ref().as_storage_slice(),
        };
        let qw_hat_flat = match &self.qw_hat_mat {
            Some(mat) => mat.as_ref().as_storage_slice(),
            None => q_hat_flat,
        };
        let q_hat_k = &q_hat_flat[r * m..(r + 1) * m];
        let qw_hat_k = &qw_hat_flat[r * m..(r + 1) * m];
        let mut phi = self.phi_q;
        let inv_1m2u = 1.0 / (1.0 - 2.0 * U_F64);
        if self.w_hat_dot2_fast && self.q_hat_dot2_fast {
            linearspan_blas::with_simd(
                #[inline(always)]
                || {
                    let wk_lo_opt = if let Some(w) = w_hat_ref {
                        precompute_wk_lo_fast(w, q_hat_k, wk_lo_scratch);
                        Some(&*wk_lo_scratch)
                    } else {
                        None
                    };
                    for j in 0..r {
                        let q_hat_j = &q_hat_flat[j * m..(j + 1) * m];
                        let (g_jk, m_jk) =
                            dot2_1col_preweighted_fast(q_hat_j, qw_hat_k, wk_lo_opt, 0.0);
                        let g_bar = (g_jk.abs() + g_err_factor * (m_jk / m_denom) + dot2_sub_guard)
                            * inv_1m2u;
                        phi = hypot_non_fma_upper(phi, g_bar);
                        phi = hypot_non_fma_upper(phi, g_bar);
                    }
                    let (g_kk, m_kk) =
                        dot2_1col_preweighted_fast(q_hat_k, qw_hat_k, wk_lo_opt, -1.0);
                    let g_kk_bar =
                        (g_kk.abs() + g_err_factor * (m_kk / m_denom) + dot2_sub_guard) * inv_1m2u;
                    phi = hypot_non_fma_upper(phi, g_kk_bar);
                },
            );
        } else {
            for j in 0..r {
                let q_hat_j = &q_hat_flat[j * m..(j + 1) * m];
                let (g_jk, m_jk) = dot2_weighted_non_fma(q_hat_j, q_hat_k, w_hat_ref, 0.0);
                let g_bar =
                    (g_jk.abs() + g_err_factor * (m_jk / m_denom) + dot2_sub_guard) * inv_1m2u;
                phi = hypot_non_fma_upper(phi, g_bar);
                phi = hypot_non_fma_upper(phi, g_bar);
            }
            let (g_kk, m_kk) = dot2_weighted_non_fma(q_hat_k, q_hat_k, w_hat_ref, -1.0);
            let g_kk_bar =
                (g_kk.abs() + g_err_factor * (m_kk / m_denom) + dot2_sub_guard) * inv_1m2u;
            phi = hypot_non_fma_upper(phi, g_kk_bar);
        }
        self.phi_q = if phi.is_nan() { f64::INFINITY } else { phi };

        // 3. Incremental backward reconstruction bounds eps_R_hat >= ||hat_W^{1/2} E_R||_F and
        //    per-row bounds e_row_bound[i] >= ||E_R[i, :]||_2, q_hat_row_bound[i] >= ||hat_Q[i, :]||_2.
        let d_dot = dot_rounding_depth(m, self.w_hat.is_some());
        let norm_inf = 1.0 / (1.0 - ((d_dot + 4) as f64) * U_F64).max(1e-300);
        let r_inf = 1.0 / (1.0 - ((r + 3) as f64) * U_F64).max(1e-300);
        let h1_norm_hat = inflate_norm_upper(h1_norm_raw, r_inf);
        let h2_norm_hat = inflate_norm_upper(h2_norm_raw, r_inf);
        let h_sum_norm_hat = h1_norm_hat + h2_norm_hat;
        let norm0_hat_up = inflate_norm_upper(norm0_hat, norm_inf);
        let norm1_hat_up = inflate_norm_upper(norm1_hat, norm_inf);
        let sq_1_phi = (1.0 + phi_prev).sqrt();
        let sq_1_phi_new = (1.0 + self.phi_q).sqrt();
        let gk = gamma(r);
        let gk1 = gamma(r_new);
        let sub_guard_row = SUBNORMAL_MIN * (r_kk_hat + (r as f64));
        let inv_1m8u = 1.0 / (1.0 - 8.0 * U_F64);

        let eps_rk_hat = (gk * norm0_hat_up
            + gk * norm1_hat_up
            + sq_1_phi * (((r as f64).sqrt() * gk1 + U_F64) * h_sum_norm_hat)
            + (U_F64 * sq_1_phi_new * r_kk_hat + sub_guard_row * self.w_hat_sum_sqrt))
            * inv_1m8u;
        self.eps_r_hat = hypot_non_fma_upper(self.eps_r_hat, eps_rk_hat);

        let q_k = &self.q_mat.as_ref().as_storage_slice()[r * m..(r + 1) * m];
        let q_hat_k = match &self.q_hat_mat {
            Some(mat) => &mat.as_ref().as_storage_slice()[r * m..(r + 1) * m],
            None => q_k,
        };
        let e_row_bound = &mut self.e_row_bound[..m];
        let q_hat_row_bound = &mut self.q_hat_row_bound[..m];
        let q_row_sq = &mut self.q_row_sq[..m];
        let v_scale = if r == 0 { 0.0 } else { gk };
        let q_prev_scale = (gk1 + U_F64) * h_sum_norm_hat;
        let q_cur_scale = U_F64 * r_kk_hat;
        linearspan_blas::with_simd(
            #[inline(always)]
            || {
                let (ec, er) = e_row_bound.as_chunks_mut::<4>();
                let (qc, qr) = q_hat_row_bound.as_chunks_mut::<4>();
                let (sc, sr) = q_row_sq.as_chunks_mut::<4>();
                let (qkc, qkr) = q_k.as_chunks::<4>();
                let (qhkc, qhkr) = q_hat_k.as_chunks::<4>();
                let (vc, vr) = v_sum_abs.as_chunks::<4>();
                for (((((ev, qv), sv), qkv), qhkv), vv) in ec
                    .iter_mut()
                    .zip(qc.iter_mut())
                    .zip(sc.iter_mut())
                    .zip(qkc)
                    .zip(qhkc)
                    .zip(vc)
                {
                    let qa = [qhkv[0].abs(), qhkv[1].abs(), qhkv[2].abs(), qhkv[3].abs()];
                    let e_ik = [
                        (v_scale * vv[0]
                            + q_prev_scale * qv[0]
                            + q_cur_scale * qa[0]
                            + sub_guard_row)
                            * inv_1m8u,
                        (v_scale * vv[1]
                            + q_prev_scale * qv[1]
                            + q_cur_scale * qa[1]
                            + sub_guard_row)
                            * inv_1m8u,
                        (v_scale * vv[2]
                            + q_prev_scale * qv[2]
                            + q_cur_scale * qa[2]
                            + sub_guard_row)
                            * inv_1m8u,
                        (v_scale * vv[3]
                            + q_prev_scale * qv[3]
                            + q_cur_scale * qa[3]
                            + sub_guard_row)
                            * inv_1m8u,
                    ];
                    let he = [
                        ev[0].max(e_ik[0]),
                        ev[1].max(e_ik[1]),
                        ev[2].max(e_ik[2]),
                        ev[3].max(e_ik[3]),
                    ];
                    let hq = [
                        qv[0].max(qa[0]),
                        qv[1].max(qa[1]),
                        qv[2].max(qa[2]),
                        qv[3].max(qa[3]),
                    ];
                    let mut all_fast = true;
                    for l in 0..4 {
                        all_fast &= (he[l] == 0.0
                            || (HYPOT_FAST_LO..=HYPOT_FAST_HI).contains(&he[l]))
                            && (hq[l] == 0.0 || (HYPOT_FAST_LO..=HYPOT_FAST_HI).contains(&hq[l]));
                    }
                    if all_fast {
                        *ev = [
                            (ev[0] * ev[0] + e_ik[0] * e_ik[0]).sqrt() * HYPOT_FAST_GUARD,
                            (ev[1] * ev[1] + e_ik[1] * e_ik[1]).sqrt() * HYPOT_FAST_GUARD,
                            (ev[2] * ev[2] + e_ik[2] * e_ik[2]).sqrt() * HYPOT_FAST_GUARD,
                            (ev[3] * ev[3] + e_ik[3] * e_ik[3]).sqrt() * HYPOT_FAST_GUARD,
                        ];
                        *qv = [
                            (qv[0] * qv[0] + qa[0] * qa[0]).sqrt() * HYPOT_FAST_GUARD,
                            (qv[1] * qv[1] + qa[1] * qa[1]).sqrt() * HYPOT_FAST_GUARD,
                            (qv[2] * qv[2] + qa[2] * qa[2]).sqrt() * HYPOT_FAST_GUARD,
                            (qv[3] * qv[3] + qa[3] * qa[3]).sqrt() * HYPOT_FAST_GUARD,
                        ];
                    } else {
                        for l in 0..4 {
                            ev[l] = hypot_non_fma_upper_cold(ev[l], e_ik[l]);
                            qv[l] = hypot_non_fma_upper_cold(qv[l], qa[l]);
                        }
                    }
                    *sv = [
                        sv[0] + qkv[0] * qkv[0],
                        sv[1] + qkv[1] * qkv[1],
                        sv[2] + qkv[2] * qkv[2],
                        sv[3] + qkv[3] * qkv[3],
                    ];
                }
                for (((((ei, qi), si), &qki), &qhki), &vi) in er
                    .iter_mut()
                    .zip(qr.iter_mut())
                    .zip(sr.iter_mut())
                    .zip(qkr)
                    .zip(qhkr)
                    .zip(vr)
                {
                    let qa = qhki.abs();
                    let e_ik =
                        (v_scale * vi + q_prev_scale * *qi + q_cur_scale * qa + sub_guard_row)
                            * inv_1m8u;
                    *ei = hypot_non_fma_upper(*ei, e_ik);
                    *qi = hypot_non_fma_upper(*qi, qa);
                    *si += qki * qki;
                }
            },
        );
    }

    /// Ambient vector space dimension $m$.
    #[inline]
    #[must_use]
    pub const fn dim(&self) -> usize {
        self.dim
    }

    /// Number of accepted $W$-orthonormal basis columns $r$.
    #[inline]
    #[must_use]
    pub const fn basis_rank(&self) -> usize {
        self.basis_rank
    }

    /// Dimension of the $W$-orthogonal complement $m - r$.
    #[inline]
    #[must_use]
    pub const fn complement_dim(&self) -> usize {
        self.dim - self.basis_rank
    }

    /// Maximum number of accepted dense basis columns reserved without reallocation.
    #[inline]
    #[must_use]
    pub const fn capacity_cols(&self) -> usize {
        self.basis_cap
    }

    /// Relative residual norm collinearity drop threshold $\tau_{\text{rel}} \ge 0$.
    #[inline]
    #[must_use]
    pub const fn tolerance(&self) -> f64 {
        self.rel_tol
    }

    /// Required 64-byte aligned [`Workspace`] capacity in bytes for [`Self::project_in_place`],
    /// [`Self::project_in_place_with_frame`], [`Self::project_certified_in_place`], and
    /// [`Self::project_certified_in_place_with_frame`] (`0` when `basis_rank <= 8`).
    #[inline]
    #[must_use]
    pub const fn workspace_bytes(&self) -> usize {
        self.ws_bytes
    }

    /// Required 64-byte aligned [`Workspace`] capacity in bytes for [`Self::project_mat_into`] and
    /// [`Self::project_mat_into_with_frame`] on an $m \times \text{ncols}$ target matrix (`0` when
    /// `dim == 0`, `ncols == 0`, or `basis_rank <= 8`).
    ///
    /// # Errors
    ///
    /// Returns [`Error::AllocationFailed`] if the byte budget overflows addressable [`Workspace`]
    /// limits.
    pub fn project_mat_workspace_bytes(&self, ncols: usize) -> Result<usize> {
        if self.dim == 0 || ncols == 0 || self.basis_rank <= SMALL_MGS_MAX_RANK {
            return Ok(0);
        }
        Self::mat_project_workspace_bytes(self.basis_rank, ncols)
    }

    /// Static upper-bound [`Workspace`] capacity in bytes required by single-vector projection
    /// methods for any projector with `basis_rank <= max_basis_cols` (`0` when
    /// `max_basis_cols <= 8`).
    ///
    /// # Errors
    ///
    /// Returns [`Error::AllocationFailed`] if the byte budget overflows addressable [`Workspace`]
    /// limits.
    pub fn project_workspace_bytes(max_basis_cols: usize) -> Result<usize> {
        if max_basis_cols <= SMALL_MGS_MAX_RANK {
            return Ok(0);
        }
        Workspace::bytes_for::<f64>(max_basis_cols)
    }

    /// Static monotone upper-bound [`Workspace`] capacity in bytes required by multi-RHS
    /// projection methods for any projector with `basis_rank <= max_basis_cols` and `ncols`
    /// target columns (`0` when `max_basis_cols <= 8` or `ncols == 0`).
    ///
    /// # Errors
    ///
    /// Returns [`Error::AllocationFailed`] if the byte budget overflows addressable [`Workspace`]
    /// limits.
    pub fn mat_project_workspace_bytes(max_basis_cols: usize, ncols: usize) -> Result<usize> {
        if max_basis_cols <= SMALL_MGS_MAX_RANK || ncols == 0 {
            return Ok(0);
        }
        let kb = ncols.min(4);
        let acc_elems = max_basis_cols
            .checked_mul(kb * 4)
            .ok_or(Error::AllocationFailed {
                bytes: usize::MAX,
                align: 64,
            })?;
        let c_elems = max_basis_cols
            .checked_mul(kb)
            .ok_or(Error::AllocationFailed {
                bytes: usize::MAX,
                align: 64,
            })?;
        let acc_bytes = Workspace::bytes_for::<f64>(acc_elems)?;
        let c_bytes = Workspace::bytes_for::<f64>(c_elems)?;
        add_ws_bytes(acc_bytes, c_bytes)
    }

    /// Active $m \times r$ $W$-orthonormal basis $Q$ ($Q^\top W Q \approx I_r$).
    #[inline]
    #[must_use]
    pub fn basis(&self) -> MatRef<'_, f64> {
        let view = self.q_mat.as_ref();
        view.subcols(0, self.basis_rank).unwrap_or(view)
    }

    /// Active $r \times r$ upper-triangular factor $R$ satisfying $B D_{\text{eq}} \approx Q R$.
    #[inline]
    #[must_use]
    pub fn r_factor(&self) -> MatRef<'_, f64> {
        let view = self.r_mat.as_ref();
        view.submatrix(0, 0, self.basis_rank, self.basis_rank)
            .unwrap_or(view)
    }

    /// Active $r \times r$ upper-triangular approximate inverse $\widehat{Z} \approx R^{-1}$.
    #[inline]
    #[must_use]
    pub fn r_inv_factor(&self) -> MatRef<'_, f64> {
        let view = self.r_inv_mat.as_ref();
        view.submatrix(0, 0, self.basis_rank, self.basis_rank)
            .unwrap_or(view)
    }

    /// Accepted column power-of-two equilibration exponents $e_0, \dots, e_{r-1}$
    /// ($D_{\text{eq}} = \operatorname{diag}(2^{e_k})$).
    #[inline]
    #[must_use]
    pub fn col_scale_exponents(&self) -> &[i32] {
        &self.scale_exps
    }

    /// Zero-based sequential indices of accepted candidate columns since construction or last
    /// [`Self::reset`].
    #[inline]
    #[must_use]
    pub fn kept_columns(&self) -> &[usize] {
        &self.kept_cols
    }

    /// Per-column [`Mgs2ColStatus`] outcomes recorded for the initial batch [`Self::build`] or
    /// [`Self::build_full_rank`] columns (empty when constructed via [`Self::with_capacity`] or
    /// after [`Self::reset`]).
    #[inline]
    #[must_use]
    pub fn build_col_statuses(&self) -> &[Mgs2ColStatus] {
        &self.build_statuses
    }

    /// Certified upper bound $\omega_R \ge \|R^{-1}\|_2$ (`0.0` when `basis_rank() == 0`).
    #[inline]
    #[must_use]
    pub const fn r_inv_norm_bound(&self) -> f64 {
        self.omega_r
    }

    /// Certified upper bound $\phi_Q \ge \|Q^\top W Q - I_r\|_F$ (`0.0` when `basis_rank() == 0`).
    #[inline]
    #[must_use]
    pub const fn orthogonality_defect(&self) -> f64 {
        self.phi_q
    }

    /// Per-row squared Euclidean leverage norms `q_row_sq[i] = sum_{j=0..r} Q[i, j]^2`
    /// (length `dim`).
    #[inline]
    #[must_use]
    pub fn row_leverage_sq(&self) -> &[f64] {
        &self.q_row_sq
    }

    #[inline]
    pub(super) fn w_hat(&self) -> Option<&[f64]> {
        self.w_hat.as_deref()
    }

    #[inline]
    pub(super) const fn w_hat_sum_sqrt(&self) -> f64 {
        self.w_hat_sum_sqrt
    }

    #[inline]
    pub(super) fn q_hat_flat(&self) -> &[f64] {
        match &self.q_hat_mat {
            Some(mat) => mat.as_ref().as_storage_slice(),
            None => self.q_mat.as_ref().as_storage_slice(),
        }
    }

    #[inline]
    pub(super) fn qw_hat_flat(&self) -> &[f64] {
        match &self.qw_hat_mat {
            Some(mat) => mat.as_ref().as_storage_slice(),
            None => self.q_hat_flat(),
        }
    }

    #[inline]
    pub(super) fn q_hat_row_bound(&self) -> &[f64] {
        &self.q_hat_row_bound
    }

    #[inline]
    pub(super) fn e_row_bound(&self) -> &[f64] {
        &self.e_row_bound
    }

    #[inline]
    pub(super) const fn eps_r_hat(&self) -> f64 {
        self.eps_r_hat
    }

    #[inline]
    pub(super) const fn omega_r_hat(&self) -> f64 {
        self.omega_r_hat
    }
}

#[cfg(test)]
mod tests {
    #![allow(
        clippy::unwrap_used,
        clippy::expect_used,
        reason = "Unit tests unwrap validated fixtures."
    )]
    use super::*;

    fn assert_projectors_bit_identical(a: &CertifiedMgs2Projector, b: &CertifiedMgs2Projector) {
        assert_eq!(a.dim(), b.dim());
        assert_eq!(a.basis_rank(), b.basis_rank());
        assert_eq!(a.complement_dim(), b.complement_dim());
        assert_eq!(a.col_scale_exponents(), b.col_scale_exponents());
        assert_eq!(a.kept_columns(), b.kept_columns());
        assert_eq!(
            a.r_inv_norm_bound().to_bits(),
            b.r_inv_norm_bound().to_bits()
        );
        assert_eq!(
            a.orthogonality_defect().to_bits(),
            b.orthogonality_defect().to_bits()
        );
        assert_eq!(a.row_leverage_sq().len(), b.row_leverage_sq().len());
        for (&la, &lb) in a.row_leverage_sq().iter().zip(b.row_leverage_sq()) {
            assert_eq!(la.to_bits(), lb.to_bits());
        }
        let (qa, qb) = (a.basis(), b.basis());
        assert_eq!(qa.shape(), qb.shape());
        for j in 0..qa.ncols() {
            for i in 0..qa.nrows() {
                assert_eq!(qa[(i, j)].to_bits(), qb[(i, j)].to_bits());
            }
        }
        let (ra, rb) = (a.r_factor(), b.r_factor());
        let (za, zb) = (a.r_inv_factor(), b.r_inv_factor());
        for j in 0..ra.ncols() {
            for i in 0..ra.nrows() {
                assert_eq!(ra[(i, j)].to_bits(), rb[(i, j)].to_bits());
                assert_eq!(za[(i, j)].to_bits(), zb[(i, j)].to_bits());
            }
        }
    }

    fn exact_qtwq_frob_defect(proj: &CertifiedMgs2Projector, weights: Option<&[f64]>) -> f64 {
        let q = proj.basis();
        let (m, r) = q.shape();
        let mut sum_sq = 0.0_f64;
        for j in 0..r {
            for k in 0..r {
                let mut acc = linearspan_core::ExactAccumulator::new();
                if j == k {
                    acc.add(-1.0);
                }
                for i in 0..m {
                    let (p_hi, p_lo) = two_prod_non_fma(q[(i, j)], q[(i, k)]);
                    if let Some(w) = weights {
                        let wi = w[i];
                        let (wp_hi, wp_lo1) = two_prod_non_fma(wi, p_hi);
                        let (wp_lo2, wp_lo3) = two_prod_non_fma(wi, p_lo);
                        acc.add(wp_hi);
                        acc.add(wp_lo1);
                        acc.add(wp_lo2);
                        acc.add(wp_lo3);
                    } else {
                        acc.add(p_hi);
                        acc.add(p_lo);
                    }
                }
                let diff = acc.finalize();
                sum_sq += diff * diff;
            }
        }
        sum_sq.sqrt()
    }

    #[test]
    fn build_matches_incremental_append_0ulp_unweighted_weighted_and_collinear() {
        let m = 37;
        let k = 11;
        let mut raw = Mat::<f64>::zeros(m, k);
        for j in 0..k {
            for i in 0..m {
                raw[(i, j)] = if j == 4 {
                    1.5 * raw[(i, 0)] - 0.75 * raw[(i, 2)]
                } else if j == 7 {
                    0.0
                } else {
                    (((i + 1) * (j + 2)) as f64 * 0.37).sin()
                        + 0.25 * (((i + 3) + 5 * j) as f64 * 0.19).cos()
                };
            }
        }
        let weights: Vec<f64> = (0..m)
            .map(|i| 0.35 + ((i * 7 + 1) % 13) as f64 * 0.2)
            .collect();

        for w_opt in [None, Some(weights.as_slice())] {
            let batch = CertifiedMgs2Projector::build(m, w_opt, raw.as_ref(), None).unwrap();
            assert_eq!(batch.basis_rank(), k - 2);
            assert_eq!(batch.build_col_statuses().len(), k);
            assert!(!batch.build_col_statuses()[4].is_accepted());
            assert!(!batch.build_col_statuses()[7].is_accepted());
            assert_eq!(batch.kept_columns(), &[0, 1, 2, 3, 5, 6, 8, 9, 10]);

            let mut inc = CertifiedMgs2Projector::with_capacity(m, w_opt, k, None).unwrap();
            assert!(inc.build_col_statuses().is_empty());
            let mut ws = Workspace::with_capacity_bytes(
                CertifiedMgs2Projector::append_col_workspace_bytes(m, k).unwrap(),
            )
            .unwrap();
            for j in 0..k {
                let col: Vec<f64> = (0..m).map(|i| raw[(i, j)]).collect();
                let st = inc.append_col_in_place(&col, &mut ws).unwrap();
                assert_eq!(st, batch.build_col_statuses()[j]);
            }
            assert_projectors_bit_identical(&batch, &inc);

            // Reset and replay with frame reproduces 0-ULP identical state.
            inc.reset();
            assert_eq!(inc.basis_rank(), 0);
            assert_eq!(inc.orthogonality_defect(), 0.0);
            assert_eq!(inc.r_inv_norm_bound(), 0.0);
            assert!(inc.row_leverage_sq().iter().all(|&v| v == 0.0));
            for j in 0..k {
                let col: Vec<f64> = (0..m).map(|i| raw[(i, j)]).collect();
                let st = inc
                    .append_col_in_place_with_frame(&col, ws.scope())
                    .unwrap();
                assert_eq!(st, batch.build_col_statuses()[j]);
            }
            assert_projectors_bit_identical(&batch, &inc);

            // Verify soundness of phi_Q and R * Z ≈ I.
            let emp_phi = exact_qtwq_frob_defect(&batch, w_opt);
            assert!(
                batch.orthogonality_defect() >= emp_phi * (1.0 - 1e-12),
                "phi_q={} < emp_phi={emp_phi}",
                batch.orthogonality_defect()
            );
            assert!(batch.orthogonality_defect() < 1e-13);
            let r_f = batch.r_factor();
            let z_f = batch.r_inv_factor();
            let r = batch.basis_rank();
            for i in 0..r {
                for j in 0..r {
                    let mut s = 0.0;
                    for t in 0..r {
                        s += r_f[(i, t)] * z_f[(t, j)];
                    }
                    let expected = if i == j { 1.0 } else { 0.0 };
                    assert!((s - expected).abs() < 1e-12);
                }
            }
            // Verify R^{-1} 2-norm <= omega_r via power iteration on Z^T Z (lower bound on ||R^{-1}||_2).
            let mut u = vec![1.0 / (r as f64).sqrt(); r];
            for _ in 0..30 {
                let mut zu = vec![0.0; r];
                for i in 0..r {
                    for j in i..r {
                        zu[i] += z_f[(i, j)] * u[j];
                    }
                }
                let mut ztzu = vec![0.0; r];
                for j in 0..r {
                    for i in 0..=j {
                        ztzu[j] += z_f[(i, j)] * zu[i];
                    }
                }
                let nrm = norm_w_non_fma_safe(&ztzu, None).unwrap().0;
                for (dst, &val) in u.iter_mut().zip(&ztzu) {
                    *dst = val / nrm;
                }
            }
            let mut zu = vec![0.0; r];
            for i in 0..r {
                for j in i..r {
                    zu[i] += z_f[(i, j)] * u[j];
                }
            }
            let rinv_est = norm_w_non_fma_safe(&zu, None).unwrap().0;
            assert!(
                batch.r_inv_norm_bound() >= rinv_est * (1.0 - 1e-12),
                "omega_r={} < ||R^{{-1}}||_2 est={rinv_est}",
                batch.r_inv_norm_bound()
            );
        }
    }

    #[test]
    fn extreme_scales_wide_intra_column_and_extreme_weights_parity() {
        // 1. Mixed 1e-300 and 1e300 columns.
        let m = 12;
        let k = 4;
        let mut x = Mat::<f64>::zeros(m, k);
        for j in 0..k {
            let sc = if j % 2 == 0 { 1e-300 } else { 1e300 };
            for i in 0..m {
                x[(i, j)] = sc * (((i + 1) * (j + 3)) as f64 * 0.41).cos();
            }
        }
        let batch = CertifiedMgs2Projector::build(m, None, x.as_ref(), None).unwrap();
        let mut inc = CertifiedMgs2Projector::with_capacity(m, None, k, None).unwrap();
        let mut ws = Workspace::with_capacity_bytes(
            CertifiedMgs2Projector::append_col_workspace_bytes(m, k).unwrap(),
        )
        .unwrap();
        for j in 0..k {
            let col: Vec<f64> = (0..m).map(|i| x[(i, j)]).collect();
            assert!(
                inc.append_col_in_place(&col, &mut ws)
                    .unwrap()
                    .is_accepted()
            );
        }
        assert_projectors_bit_identical(&batch, &inc);
        assert!(batch.orthogonality_defect() < 1e-14);

        // 2. Wide intra-column dynamic range `[1e300, 1e-50]` preserves full rank 2.
        let wide = Mat::from_col_major_slice(&[1e300, 0.0, 0.0, 0.0, 1e300, 1e-50, 0.0, 0.0], 4, 2)
            .unwrap();
        let p_wide =
            CertifiedMgs2Projector::build_full_rank(4, None, wide.as_ref(), Some(0.0)).unwrap();
        assert_eq!(p_wide.basis_rank(), 2);
        assert!(p_wide.orthogonality_defect() < 1e-14);

        // 3. Extreme weights `1e-250` with even power-of-two shift.
        let w_ext: Vec<f64> = (0..m).map(|i| 1e-250 * (1.0 + (i % 5) as f64)).collect();
        let x_ord = Mat::from_fn(m, 3, |i, j| (((i + 2) * (j + 1)) as f64 * 0.61).sin());
        let batch_w = CertifiedMgs2Projector::build(m, Some(&w_ext), x_ord.as_ref(), None).unwrap();
        let mut inc_w = CertifiedMgs2Projector::with_capacity(m, Some(&w_ext), 3, None).unwrap();
        for j in 0..3 {
            let col: Vec<f64> = (0..m).map(|i| x_ord[(i, j)]).collect();
            assert!(
                inc_w
                    .append_col_in_place(&col, &mut ws)
                    .unwrap()
                    .is_accepted()
            );
        }
        assert_projectors_bit_identical(&batch_w, &inc_w);
        assert!(batch_w.orthogonality_defect() < 1e-14);
        assert!(batch_w.r_inv_norm_bound().is_finite() && batch_w.r_inv_norm_bound() > 1e120);
    }

    #[test]
    fn atomic_fail_closed_validation_leaves_state_bitwise_unchanged() {
        let mut proj = CertifiedMgs2Projector::with_capacity(4, None, 2, None).unwrap();
        let mut ws = Workspace::with_capacity_bytes(
            CertifiedMgs2Projector::append_col_workspace_bytes(4, 2).unwrap(),
        )
        .unwrap();
        assert!(
            proj.append_col_in_place(&[1.0, 0.0, 0.0, 0.0], &mut ws)
                .unwrap()
                .is_accepted()
        );
        let snap = proj.clone();

        // Wrong length.
        assert!(matches!(
            proj.append_col_in_place(&[1.0, 2.0], &mut ws),
            Err(Error::DimensionMismatch {
                expected: 4,
                actual: 2,
                ..
            })
        ));
        assert_projectors_bit_identical(&proj, &snap);

        // Non-finite input.
        assert!(matches!(
            proj.append_col_in_place(&[0.0, f64::NAN, 1.0, 0.0], &mut ws),
            Err(Error::NonFiniteInput { index: 1, .. })
        ));
        assert_projectors_bit_identical(&proj, &snap);

        // Undersized frame.
        let mut tiny_ws = Workspace::new();
        assert!(matches!(
            proj.append_col_in_place_with_frame(&[0.0, 1.0, 0.0, 0.0], tiny_ws.scope()),
            Err(Error::AllocationFailed { .. })
        ));
        assert_projectors_bit_identical(&proj, &snap);

        // Accept second column to fill capacity, then third fails closed atomically.
        assert!(
            proj.append_col_in_place(&[0.0, 1.0, 0.0, 0.0], &mut ws)
                .unwrap()
                .is_accepted()
        );
        let snap2 = proj.clone();
        assert!(matches!(
            proj.append_col_in_place(&[0.0, 0.0, 1.0, 0.0], &mut ws),
            Err(Error::InvalidInput { .. })
        ));
        assert_projectors_bit_identical(&proj, &snap2);

        // Full-rank builder rejects collinear column with SingularMatrix.
        let dep = Mat::from_col_major_slice(&[1.0, 2.0, 3.0, 2.0, 4.0, 6.0], 3, 2).unwrap();
        assert!(matches!(
            CertifiedMgs2Projector::build_full_rank(3, None, dep.as_ref(), None),
            Err(Error::SingularMatrix { .. })
        ));
    }

    #[test]
    fn hypot_upper_and_dot2_wide_weights_and_init_abs_sum() {
        // 1. hypot_non_fma_upper exactness and outward soundness across full f64 range.
        assert_eq!(hypot_non_fma_upper(0.0, 0.0), 0.0);
        assert_eq!(hypot_non_fma_upper(3.5, 0.0), 3.5);
        assert_eq!(hypot_non_fma_upper(0.0, 3.5), 3.5);
        let h_34 = hypot_non_fma_upper(3.0, 4.0);
        assert!(h_34 >= 5.0 && (h_34 - 5.0) <= 1e-14);
        let tiny_norm = pow2_f64(-545);
        let h_tiny = hypot_non_fma_upper(tiny_norm, tiny_norm);
        assert!(h_tiny.is_finite() && h_tiny >= tiny_norm * std::f64::consts::SQRT_2);
        let h_sub = hypot_non_fma_upper(SUBNORMAL_MIN, SUBNORMAL_MIN);
        assert!(h_sub.is_finite() && h_sub >= 2.0 * SUBNORMAL_MIN);
        let h_big = hypot_non_fma_upper(pow2_f64(1020), pow2_f64(1020));
        assert!(h_big.is_finite() && h_big >= pow2_f64(1020) * std::f64::consts::SQRT_2);
        assert!(hypot_non_fma_upper(f64::INFINITY, 1.0).is_infinite());

        // 2. dot2_weighted_non_fma includes |init_hi| in abs_sum and preserves wide-weight products.
        let u_unit = [0.6, 0.8];
        let (val_unw, abs_unw) = dot2_weighted_non_fma(&u_unit, &u_unit, None, -1.0);
        assert!(val_unw.abs() < 1e-15);
        assert!(
            abs_unw >= 1.0 + 0.6 * 0.6 + 0.8 * 0.8 - 1e-15,
            "abs_sum={abs_unw} must include |init_hi| = 1.0"
        );

        let mut w_wide = vec![pow2_f64(1020); 16];
        w_wide.push(pow2_f64(-1020));
        let u_small = vec![pow2_f64(-538); 17];
        let (val_wide, abs_wide) =
            dot2_weighted_non_fma(&u_small, &u_small, Some(&w_wide), -pow2_f64(-52));
        // 16 * 2^1020 * (2^-538)^2 = 16 * 2^-56 = 2^-52; subtracting 2^-52 leaves exact 0.0.
        assert_eq!(val_wide, 0.0);
        assert!(
            abs_wide >= 2.0 * pow2_f64(-52) * (1.0 - 1e-15),
            "abs_wide={abs_wide:e} dropped wide-weight terms or init_hi"
        );

        // 3. norm_w_non_fma_safe handles wide weights without spurious NumericalInstability.
        let ones = vec![1.0_f64; 17];
        let (nrm_wide, exp_wide, denom_wide) = norm_w_non_fma_safe(&ones, Some(&w_wide)).unwrap();
        assert_eq!(nrm_wide, pow2_f64(512));
        assert_eq!(exp_wide, 510);
        assert_eq!(denom_wide, 4.0);

        // 4. Wide-weight projector builds and certifies cleanly.
        let b_wide = Mat::from_fn(17, 1, |_, _| 1.0);
        let p_wide =
            CertifiedMgs2Projector::build_full_rank(17, Some(&w_wide), b_wide.as_ref(), None)
                .unwrap();
        assert!(p_wide.orthogonality_defect() < 1e-14);
        assert!(p_wide.r_inv_norm_bound().is_finite() && p_wide.r_inv_norm_bound() > 0.0);
        let (yp_w, dp_w) = p_wide.project_certified(&ones).unwrap();
        for i in 0..17 {
            assert!(dp_w[i].is_finite() && yp_w[i].abs() <= dp_w[i]);
        }
    }

    #[test]
    fn scale_free_metadata_survives_eps_rk_and_extreme_weight_boundaries() {
        // 1. eps_rk underflow reproducer: w = [2^-970; 8], 2-col basis with kappa ~ 2^25.
        let m = 8;
        let w_970 = vec![pow2_f64(-970); m];
        let mut b_ill = Mat::<f64>::zeros(m, 2);
        b_ill[(0, 0)] = 1.0;
        b_ill[(0, 1)] = 1.0;
        b_ill[(1, 1)] = pow2_f64(-25);
        let p_970 =
            CertifiedMgs2Projector::build_full_rank(m, Some(&w_970), b_ill.as_ref(), Some(1e-12))
                .unwrap();
        assert!(p_970.eps_r_hat() > 0.0 && p_970.eps_r_hat().is_finite());
        assert!(p_970.r_inv_norm_bound().is_finite() && p_970.r_inv_norm_bound() > 0.0);
        let y_970 = [1.0, pow2_f64(-25), 2.5, -1.5, 0.25, -0.75, 1.25, -2.0];
        let y_970_exact = [0.0, 0.0, 2.5, -1.5, 0.25, -0.75, 1.25, -2.0];
        let (yp_970, dp_970) = p_970.project_certified(&y_970).unwrap();
        for i in 0..m {
            assert!(dp_970[i].is_finite(), "delta[{i}] not finite");
            assert!(
                (yp_970[i] - y_970_exact[i]).abs() <= dp_970[i],
                "bound violated at {i}: err={:e} > delta={:e}",
                (yp_970[i] - y_970_exact[i]).abs(),
                dp_970[i]
            );
        }

        // 2. Extreme weights w = [2^1022; 4] and w = [2^-1022; 4]: finite omega_r and delta_out.
        let b4 =
            Mat::from_col_major_slice(&[1.0, 1.0, 1.0, 1.0, 1.0, -1.0, 1.0, -1.0], 4, 2).unwrap();
        let y4 = [3.0, 1.0, -1.0, 1.0];
        // b4 span has mean 1.0 on even indices and 1.0 on odd indices:
        // even entries [3, -1] -> mean 1.0 -> resid [2, -2]; odd entries [1, 1] -> resid [0, 0].
        let y4_exact = [2.0, 0.0, -2.0, 0.0];
        for exp in [-1022_i32, 1022_i32] {
            let w_ext = vec![pow2_f64(exp); 4];
            let p_ext = CertifiedMgs2Projector::build_full_rank(4, Some(&w_ext), b4.as_ref(), None)
                .unwrap();
            assert!(
                p_ext.r_inv_norm_bound().is_finite() && p_ext.r_inv_norm_bound() > 0.0,
                "omega_r invalid at weight exp={exp}: {:e}",
                p_ext.r_inv_norm_bound()
            );
            assert!(p_ext.orthogonality_defect() < 1e-13);
            let (yp, dp) = p_ext.project_certified(&y4).unwrap();
            for i in 0..4 {
                assert!(dp[i].is_finite(), "delta[{i}] not finite at exp={exp}");
                assert!(
                    (yp[i] - y4_exact[i]).abs() <= dp[i],
                    "bound violated at exp={exp}, i={i}: err={:e} > delta={:e}",
                    (yp[i] - y4_exact[i]).abs(),
                    dp[i]
                );
            }
        }
    }
}
