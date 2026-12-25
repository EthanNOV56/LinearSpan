//! Reusable weighted orthogonal complement projector ([`IndicatorSubspace`],
//! [`WeightedOrthogonalProjector`]) onto $(\operatorname{span}(E) + \operatorname{span}(X))^{\perp_W}$.
//!
//! Precomputes a $W$-orthonormal basis $Q \in \mathbb{R}^{m \times r}$ spanning
//! $(I - P_{\mathcal{E}}^W) X$ in $O(m k^2)$ time without materializing $[E, X] \in \mathbb{R}^{m \times (B + k)}$,
//! via 106-bit partition-indicator projection and two-pass weighted Modified Gram-Schmidt with
//! relative squared-norm collinearity drop ($\|q_j\|_W^2 \le \tau \|\tilde{x}_j\|_W^2$, default
//! $\tau = 10^{-18}$), then evaluates single-vector and BLAS-3 multi-RHS projections in $O(m r)$
//! time per vector with `0` heap allocations on a pre-sized [`Workspace`].

#![forbid(unsafe_code)]

mod apply;
mod build;
mod indicator;

use linearspan_blas::{blas1::with_fma, blas3::gemm_workspace_bytes};
use linearspan_core::{
    Error, Mat, MatRef, Par, Result, Workspace, exact::scaled_triple_sum, two_sum,
};

use crate::{ilog2_floor_pos, pow2_f64, scale_by_pow2_exp};

use self::indicator::IndicatorBackend;

/// Default relative squared-norm collinearity drop threshold ($\tau = 10^{-18}$).
const DEFAULT_REL_SQ_TOL: f64 = 1e-18;

/// Machine-epsilon squared floor factor ($64 \varepsilon_{\text{mach}}^2$) guarding against
/// amplifying pure rounding residuals when an input column lies in $\operatorname{span}(E)$ up to
/// 1--2 ULPs of binary64 rounding noise.
const NOISE_SQ_FLOOR: f64 = 64.0 * f64::EPSILON * f64::EPSILON;

/// Kahan-Parlett squared-norm projection fraction $1 - \theta^2 = 0.25$ ($\theta = \sqrt{3}/2 \approx 0.866$).
///
/// Whenever Pass 1 removes more than $25\%$ of $\|\tilde{y}\|_W^2$ ($\|c_1\|_2^2 > 0.25 \|\tilde{y}\|_W^2$,
/// equivalent to $\|y^{(1)}\|_W < 0.866 \|\tilde{y}\|_W$), Pass 2 re-orthogonalization executes to
/// restore full $O(\varepsilon_{\text{mach}})$ $W$-orthogonality.
const KP_CANCEL_FRAC: f64 = 0.25;

/// Maximum basis rank $r$ handled by the zero-packing L1d-resident direct `with_fma` panel kernel
/// (`32 * 128 * 8 B = 32 KiB` per row strip); larger ranks dispatch to blocked BLAS-3 GEMM.
const DIRECT_PANEL_MAX_RANK: usize = 32;

/// Row strip height for direct zero-packing `Q_W^T * Y` and `Y -= Q * C` panel updates (`1 KiB/col`).
const PANEL_ROW_BLK: usize = 128;

/// Maximum multi-row partition blocks accumulated in the L1d-resident stack tile (`16 KiB` for 4 cols).
const L1_BLOCK_ACC_CAP: usize = 256;

/// Sentinel compact block tag marking singleton partition coordinates (which project to exact `0.0`).
const SINGLETON_BLOCK: u16 = u16::MAX;

/// Ordinary binary64 magnitude bounds `[2^-150, 2^150)` keeping every triple product and block
/// reduction normal and well clear of overflow or subnormal rounding.
const SAFE_FIRST_BITS: u64 = (1023 - 150) << 52;
const SAFE_END_BITS: u64 = (1023 + 150) << 52;

/// Weight window `[2^-120, 2^120)` after global power-of-two centering so $w_i q_{i, j} y_i$
/// remains strictly inside normal `f64` across all ordinary `y` vectors.
const SAFE_W_FIRST_BITS: u64 = (1023 - 120) << 52;
const SAFE_W_END_BITS: u64 = (1023 + 120) << 52;

/// Note that every value satisfying `in_safe_range` has exponent `< 150 < 1024` and is therefore
/// guaranteed finite (`!is_nan() && !is_infinite()`).
#[inline(always)]
const fn in_safe_range(v: f64) -> bool {
    let bits = v.to_bits() & (u64::MAX >> 1);
    (bits == 0) | (bits.wrapping_sub(SAFE_FIRST_BITS) < SAFE_END_BITS - SAFE_FIRST_BITS)
}

#[inline(always)]
const fn in_safe_weight_range(v: f64) -> bool {
    let bits = v.to_bits() & (u64::MAX >> 1);
    bits.wrapping_sub(SAFE_W_FIRST_BITS) < SAFE_W_END_BITS - SAFE_W_FIRST_BITS
}

#[inline]
fn all_in_safe_range_slice(xs: &[f64]) -> bool {
    with_fma(
        #[inline(always)]
        || xs.iter().fold(true, |ok, &v| ok & in_safe_range(v)),
    )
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
    let (nrows, ncols) = a.shape();
    if let Some((data, cs)) = a.try_strided_col_major() {
        return with_fma(
            #[inline(always)]
            || {
                for j in 0..ncols {
                    let col = &data[j * cs..j * cs + nrows];
                    if !col.iter().fold(true, |ok, &v| ok & in_safe_range(v)) {
                        return false;
                    }
                }
                true
            },
        );
    }
    if let Some((data, rs)) = a.try_strided_row_major() {
        return with_fma(
            #[inline(always)]
            || {
                for i in 0..nrows {
                    let row = &data[i * rs..i * rs + ncols];
                    if !row.iter().fold(true, |ok, &v| ok & in_safe_range(v)) {
                        return false;
                    }
                }
                true
            },
        );
    }
    for j in 0..ncols {
        for i in 0..nrows {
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
fn add_ws_bytes(a: usize, b: usize) -> Result<usize> {
    a.checked_add(b)
        .filter(|&sum| sum <= isize::MAX as usize)
        .ok_or(Error::AllocationFailed {
            bytes: usize::MAX,
            align: 64,
        })
}

/// Divide double-double `(num_hi + num_lo)` by `(den_hi + den_lo)` (`den_hi > 0`), renormalizing
/// `(num_hi, num_lo)` first so post-cancellation low limbs retain full 53-bit quotient precision.
#[inline]
fn dd_div_f64(num_hi: f64, num_lo: f64, den_hi: f64, den_lo: f64) -> f64 {
    let (nh, nl) = two_sum(num_hi, num_lo);
    let q0 = nh / den_hi;
    if !q0.is_finite() {
        return q0;
    }
    let r_hi = (-q0).mul_add(den_hi, nh);
    let r = (-q0).mul_add(den_lo, r_hi + nl);
    q0 + r / den_hi
}

/// Accumulate `val` (or `w * val` when `w_opt` is `Some(w)`) into a compensated `(hi, lo)` pair
/// using branchless Knuth `two_sum`.
#[inline(always)]
fn dd_acc_opt(hi: &mut f64, lo: &mut f64, w_opt: Option<f64>, val: f64) {
    let p = match w_opt {
        Some(w) => w * val,
        None => val,
    };
    let (s, e) = two_sum(*hi, p);
    *hi = s;
    *lo += e;
}

/// Accumulate 4 pre-weighted column values simultaneously into 4-lane `(hi, lo)` pairs via
/// branchless Knuth `two_sum` (vectorizes to packed 256-bit `vaddpd`/`vsubpd` inside `with_fma`).
#[inline(always)]
fn dd_acc_4x(hi: &mut [f64; 4], lo: &mut [f64; 4], p: [f64; 4]) {
    for lane in 0..4 {
        let (s, e) = two_sum(hi[lane], p[lane]);
        hi[lane] = s;
        lo[lane] += e;
    }
}

/// Non-negative squared norm represented as `mant * 2^exp` with `mant == 0.0` or `1.0 <= mant < 2.0`.
#[derive(Clone, Copy, Debug)]
struct ScaledSq {
    mant: f64,
    exp: i64,
}

impl ScaledSq {
    const ZERO: Self = Self { mant: 0.0, exp: 0 };

    #[inline]
    fn from_mant_exp(mant: f64, exp: i32) -> Self {
        if mant <= 0.0 {
            return Self::ZERO;
        }
        let shift = ilog2_floor_pos(mant);
        Self {
            mant: scale_by_pow2_exp(mant, -shift),
            exp: i64::from(exp) + i64::from(shift),
        }
    }

    /// Return `true` iff `self <= factor * ref_sq` (`factor >= 0.0`) with zero underflow/overflow.
    #[inline]
    fn le_scaled(self, factor: f64, ref_sq: Self) -> bool {
        if self.mant == 0.0 || ref_sq.mant == 0.0 {
            return true;
        }
        if factor <= 0.0 {
            return false;
        }
        let f = Self::from_mant_exp(factor, 0);
        let mut prod_m = f.mant * ref_sq.mant;
        let mut prod_e = f.exp + ref_sq.exp;
        if prod_m >= 2.0 {
            prod_m *= 0.5;
            prod_e += 1;
        }
        (self.exp, self.mant) <= (prod_e, prod_m)
    }

    /// Return `(root_mant, half_exp)` with `1.0 <= root_mant < 2.0` such that
    /// $\sqrt{\text{self}} = \text{root\_mant} \cdot 2^{\text{half\_exp}}$.
    #[inline]
    fn sqrt_parts(self) -> (f64, i64) {
        let odd = self.exp.rem_euclid(2);
        let half_exp = self.exp.div_euclid(2);
        let root_mant = scale_by_pow2_exp(self.mant, odd as i32).sqrt();
        let adj = ilog2_floor_pos(root_mant);
        (
            scale_by_pow2_exp(root_mant, -adj),
            half_exp + i64::from(adj),
        )
    }
}

/// Fast 4-lane `with_fma` weighted squared norm $\sum_i \hat{w}_i v_i^2$ for non-negative terms.
#[inline]
fn weighted_sq_fast(w_hat: Option<&[f64]>, v: &[f64]) -> f64 {
    with_fma(
        #[inline(always)]
        || {
            let mut lanes = [0.0_f64; 4];
            let mut tail = 0.0_f64;
            if let Some(w) = w_hat {
                let (wc, wr) = w.as_chunks::<4>();
                let (vc, vr) = v.as_chunks::<4>();
                for (wi, vi) in wc.iter().zip(vc) {
                    for k in 0..4 {
                        lanes[k] = (wi[k] * vi[k]).mul_add(vi[k], lanes[k]);
                    }
                }
                for (&wi, &vi) in wr.iter().zip(vr) {
                    tail = (wi * vi).mul_add(vi, tail);
                }
            } else {
                let (vc, vr) = v.as_chunks::<4>();
                for vi in vc {
                    for k in 0..4 {
                        lanes[k] = vi[k].mul_add(vi[k], lanes[k]);
                    }
                }
                for &vi in vr {
                    tail = vi.mul_add(vi, tail);
                }
            }
            ((lanes[0] + lanes[1]) + (lanes[2] + lanes[3])) + tail
        },
    )
}

/// Convert a fast ordinary squared norm `sq_hint` into an overflow/underflow-free [`ScaledSq`],
/// falling back to exact `scaled_triple_sum` only if `sq_hint` underflowed below $2^{-900}$ or
/// overflowed finite `f64`.
#[inline]
fn scaled_sq_from_hint_or_exact(
    sq_hint: f64,
    w_hat: Option<&[f64]>,
    ordinary_weights: bool,
    v: &[f64],
) -> Result<ScaledSq> {
    if ordinary_weights && sq_hint > pow2_f64(-900) && sq_hint.is_finite() {
        return Ok(ScaledSq::from_mant_exp(sq_hint, 0));
    }
    if sq_hint == 0.0 && v.iter().all(|&vi| vi == 0.0) {
        return Ok(ScaledSq::ZERO);
    }
    weighted_norm_sq_exact(w_hat, v)
}

/// Compute $\|v\|_{\hat{W}}^2$ via exact exponent-tracked [`scaled_triple_sum`].
fn weighted_norm_sq_exact(w_hat: Option<&[f64]>, v: &[f64]) -> Result<ScaledSq> {
    if v.iter().all(|&vi| vi == 0.0) {
        return Ok(ScaledSq::ZERO);
    }
    let (mant, exp) = scaled_triple_sum(
        v.iter()
            .enumerate()
            .map(|(i, &vi)| [w_hat.map_or(1.0, |w| w[i]), vi, vi]),
    )?;
    Ok(ScaledSq::from_mant_exp(mant, exp))
}

/// Compute $\|v\|_{\hat{W}}^2$ as an overflow- and underflow-free [`ScaledSq`].
#[inline]
fn weighted_norm_sq(w_hat: Option<&[f64]>, ordinary_weights: bool, v: &[f64]) -> Result<ScaledSq> {
    let hint = if ordinary_weights {
        weighted_sq_fast(w_hat, v)
    } else {
        f64::NAN
    };
    scaled_sq_from_hint_or_exact(hint, w_hat, ordinary_weights, v)
}

/// Test whether Pass-1 coefficient norm `c1_sq` indicates cancellation relative to `tilde_sq`
/// under the Kahan-Parlett criterion ($\|y^{(1)}\|_W < \theta \|\tilde{y}\|_W$,
/// $1 - \theta^2 = 0.25$).
#[inline(always)]
fn needs_kahan_parlett_pass2(c1_sq: f64, tilde_sq: f64, col_is_zero: bool) -> bool {
    if col_is_zero {
        return false;
    }
    if !tilde_sq.is_finite() || tilde_sq <= pow2_f64(-900) || !c1_sq.is_finite() {
        return true;
    }
    c1_sq > KP_CANCEL_FRAC * tilde_sq
}

/// Subtract `term_mant * 2^term_exp` from `yi`, scaling by `1/4` near `f64::MAX` so representable
/// differences never suffer intermediate overflow.
#[inline]
fn sub_scaled_value(yi: f64, term_mant: f64, term_exp: i64) -> Result<f64> {
    if term_mant == 0.0 {
        return Ok(yi);
    }
    if term_exp > 1025 {
        return Err(Error::NumericalInstability {
            detail: "WeightedOrthogonalProjector projection term overflowed finite f64 range"
                .to_owned(),
        });
    }
    let res = if term_exp >= 1020 || yi.abs() >= pow2_f64(1020) {
        let t_quarter = scale_by_pow2_exp(term_mant, (term_exp - 2).clamp(-1076, 1024) as i32);
        scale_by_pow2_exp(yi * 0.25 - t_quarter, 2)
    } else {
        let t = scale_by_pow2_exp(term_mant, term_exp.clamp(-1076, 1024) as i32);
        yi - t
    };
    if !res.is_finite() {
        return Err(Error::NumericalInstability {
            detail: "WeightedOrthogonalProjector projection overflowed finite f64 range".to_owned(),
        });
    }
    Ok(res)
}

#[inline]
fn sub_scaled_prod(yi: f64, alpha_mant: f64, alpha_exp: i32, qi: f64) -> Result<f64> {
    if alpha_mant == 0.0 || qi == 0.0 {
        return Ok(yi);
    }
    let eq = ilog2_floor_pos(qi);
    let prod_m = alpha_mant * scale_by_pow2_exp(qi, -eq);
    let net_exp = i64::from(alpha_exp) + i64::from(eq);
    sub_scaled_value(yi, prod_m, net_exp)
}

/// Structured indicator subspace $\mathcal{E} \subseteq \mathbb{R}^m$ projected out ahead of the
/// dense basis columns in [`WeightedOrthogonalProjector`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IndicatorSubspace<'a> {
    /// Empty indicator subspace ($\mathcal{E} = \{0\}$); projects only onto the $W$-orthogonal
    /// complement of `basis_cols`.
    None,
    /// One-dimensional constant subspace $\mathcal{E} = \operatorname{span}(\mathbf{1}_m)$
    /// (equivalent to a single partition block across all $m$ coordinates).
    Constant,
    /// Piecewise-constant partition indicator subspace $\mathcal{E} = \operatorname{span}(E)$ for
    /// $E \in \{0, 1\}^{m \times B}$, where coordinate $i$ belongs to block
    /// `block_ids[i] < num_blocks`.
    Partition {
        /// Zero-based block index for each coordinate $i \in \{0, \dots, m - 1\}$.
        block_ids: &'a [usize],
        /// Total declared block count $B$ (empty blocks with zero assigned coordinates are allowed
        /// and do not contribute to [`WeightedOrthogonalProjector::indicator_rank`]).
        num_blocks: usize,
    },
}

/// Reusable weighted orthogonal complement projector onto
/// $(\mathcal{E} + \operatorname{span}(X))^{\perp_W}$ under the diagonal inner product
/// $\langle u, v \rangle_W = \sum_{i=0}^{m-1} w_i u_i v_i$ ($w_i > 0$, or $W = I_m$ when
/// unweighted).
///
/// Precomputes the active block-indicator weights and a $W$-orthonormal basis
/// $Q \in \mathbb{R}^{m \times r}$ for $\operatorname{span}((I - P_{\mathcal{E}}^W) X)$ once in
/// $O(m k^2)$ time without materializing an expanded $m \times (B + k)$ matrix, then evaluates
/// single-vector ([`Self::project_in_place`]) and BLAS-3 multi-RHS ([`Self::project_mat_into`])
/// projections in $O(m r)$ time per vector with strictly `0` heap allocations on a pre-sized
/// [`Workspace`].
///
/// # Examples
///
/// ```
/// use linearspan_core::{MatRef, Workspace};
/// use linearspan_dense::{IndicatorSubspace, WeightedOrthogonalProjector};
///
/// let block_ids = [0_usize, 0, 1, 1, 1];
/// let weights = [1.0, 2.0, 1.0, 1.0, 2.0];
/// let basis = MatRef::from_col_major_slice(&[1.0, -1.0, 0.0, 1.0, -1.0], 5, 1)?;
/// let proj = WeightedOrthogonalProjector::build(
///     5,
///     IndicatorSubspace::Partition {
///         block_ids: &block_ids,
///         num_blocks: 2,
///     },
///     Some(&weights),
///     basis,
///     None,
/// )?;
/// assert_eq!(proj.indicator_rank(), 2);
/// assert_eq!(proj.basis_rank(), 1);
/// assert_eq!(proj.complement_dim(), 2);
///
/// let y = [3.0, 5.0, -1.0, 2.0, 4.0];
/// let y_perp = proj.project(&y)?;
/// let mut y_ip = y;
/// let mut ws = Workspace::with_capacity_bytes(proj.workspace_bytes())?;
/// proj.project_in_place(&mut y_ip, &mut ws)?;
/// assert_eq!(y_perp.as_slice(), &y_ip);
/// # Ok::<(), linearspan_core::Error>(())
/// ```
#[derive(Debug, Clone)]
pub struct WeightedOrthogonalProjector {
    dim: usize,
    indicator_rank: usize,
    basis_rank: usize,
    ws_bytes: usize,
    indicator: IndicatorBackend,
    w_hat: Option<Vec<f64>>,
    ordinary_weights: bool,
    ordinary_q: bool,
    /// Column-major `dim x basis_rank` matrix $Q$ satisfying $Q^\top \hat{W} Q = I_r$ and
    /// $Q \perp_{\hat{W}} \mathcal{E}$.
    q_mat: Mat<f64>,
    /// Pre-weighted column-major `dim x basis_rank` matrix $Q_W = \hat{W} Q$ when `w_hat` is
    /// `Some` and `ordinary_q` holds (`None` when unweighted, where $Q_W = Q$).
    qw_mat: Option<Mat<f64>>,
}

impl WeightedOrthogonalProjector {
    /// Ambient vector space dimension $m$.
    #[inline]
    #[must_use]
    pub const fn dim(&self) -> usize {
        self.dim
    }

    /// Active non-empty indicator subspace dimension $B_{\text{active}}$.
    #[inline]
    #[must_use]
    pub const fn indicator_rank(&self) -> usize {
        self.indicator_rank
    }

    /// Number of $W$-orthonormal basis columns $r \le k$ retained in $\mathcal{E}^{\perp_W}$.
    #[inline]
    #[must_use]
    pub const fn basis_rank(&self) -> usize {
        self.basis_rank
    }

    /// Total projected subspace dimension $B_{\text{active}} + r \le m$.
    #[inline]
    #[must_use]
    pub const fn subspace_rank(&self) -> usize {
        self.indicator_rank + self.basis_rank
    }

    /// Dimension of the $W$-orthogonal complement $m - (B_{\text{active}} + r)$.
    #[inline]
    #[must_use]
    pub const fn complement_dim(&self) -> usize {
        self.dim - (self.indicator_rank + self.basis_rank)
    }

    /// Required 64-byte aligned [`Workspace`] capacity in bytes for [`Self::project_in_place`]
    /// ($O(r)$ scratch space; `0` when `basis_rank == 0` or `complement_dim == 0`).
    #[inline]
    #[must_use]
    pub const fn workspace_bytes(&self) -> usize {
        self.ws_bytes
    }

    /// Required 64-byte aligned [`Workspace`] capacity in bytes for [`Self::project_mat_into`] on
    /// an $m \times \text{ncols}$ target matrix ($O(r \cdot \text{ncols})$ plus bounded BLAS-3 tile
    /// packing scratch; `0` when $m == 0$, $\text{ncols} == 0$, `basis_rank == 0`, or
    /// `complement_dim == 0`).
    ///
    /// # Errors
    ///
    /// Returns [`Error::AllocationFailed`] if `basis_rank * ncols` overflows addressable
    /// [`Workspace`] limits.
    pub fn project_mat_workspace_bytes(&self, ncols: usize) -> Result<usize> {
        let m = self.dim;
        let r = self.basis_rank;
        if m == 0 || ncols == 0 || r == 0 || self.complement_dim() == 0 || !self.ordinary_q {
            return Ok(0);
        }
        let r_plus = r
            .checked_add(1)
            .and_then(|rp| rp.checked_mul(ncols))
            .ok_or(Error::AllocationFailed {
                bytes: usize::MAX,
                align: 64,
            })?;
        let coeff_bytes = Workspace::bytes_for::<f64>(r_plus)?;
        let g_max = gemm_workspace_bytes(r, ncols, m, Par::Seq)?.max(gemm_workspace_bytes(
            m,
            ncols,
            r,
            Par::Seq,
        )?);
        add_ws_bytes(coeff_bytes, g_max)
    }
}
