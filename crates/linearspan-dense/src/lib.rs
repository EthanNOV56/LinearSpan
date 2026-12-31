#![doc = include_str!("../README.md")]
#![forbid(unsafe_code)]
#![cfg_attr(
    not(test),
    deny(
        unreachable_pub,
        unused_crate_dependencies,
        clippy::expect_used,
        clippy::unwrap_used,
        clippy::print_stdout,
        clippy::print_stderr,
        clippy::unused_self,
        clippy::allow_attributes_without_reason,
    )
)]

pub mod cholesky;
mod dag_sync;
mod equilibration;
pub mod lu;
pub mod matrix_eq;
pub mod projector;
pub mod qr;
pub mod qr_small;
pub mod randomized;
mod reuse;
mod scaled;
pub mod schur;
mod spectral;
mod spectral_rank;
pub mod svd;
pub mod symeig;
pub mod toeplitz;
pub mod woodbury;

pub use cholesky::{
    Cholesky, CholeskyJitterPolicy, EquilibratedCholesky, cholesky_packed_lower_in_place,
    cholesky_rank1_downdate_in_place, cholesky_rank1_update_in_place,
    cholesky_rank1_workspace_bytes, packed_lower_len, trsv_packed_lower_in_place,
    trsv_packed_lower_t_in_place,
};
pub use lu::{EquilibratedLu, Lu};
pub use matrix_eq::{
    khatri_rao, khatri_rao_into, kronecker, kronecker_into, solve_discrete_lyapunov,
    solve_discrete_lyapunov_into, solve_discrete_sylvester, woodbury_update,
};
pub use projector::{
    CertifiedMgs2Projector, IndicatorSubspace, Mgs2ColStatus, WeightedOrthogonalProjector,
    WeightedOrthogonalProjectorView,
};
pub use qr::{
    ColPivQr, ColPivQrBuffer, UnpivotedQr, UnpivotedQrBuffer, merge_triangular_qr,
    merge_triangular_qr_into, triangular_qr_merge_workspace_bytes,
    triangular_qr_panel_workspace_bytes, update_triangular_qr_panel_in_place,
};
pub use qr_small::{
    GivensQrState, SmallQr, WeightedMgsBasis, givens_qr_merge_in_place,
    givens_qr_update_row_in_place, orthonormal_basis, scale_upper_col_pow2_in_place,
    weighted_mgs_project,
};
pub use randomized::{
    RandomizedSvd, RandomizedSvdBuffer, RandomizedSymEig, RandomizedSymEigBuffer,
};
pub use schur::{RealSchur, real_eigenvalues};
pub use svd::{ThinSvd, ThinSvdBuffer};
pub use symeig::{GenSymEig, SymEig, SymEigBuffer};
pub use toeplitz::{
    durbin_toeplitz_into, durbin_toeplitz_workspace_bytes, solve_symmetric_toeplitz,
    solve_symmetric_toeplitz_into, symmetric_toeplitz_workspace_bytes,
};
pub use woodbury::LowRankWoodbury;

use linearspan_core::{Error, MatRef, Result};

/// Exact normal IEEE-754 power of two $2^{\text{exp}}$ for `-1022 <= exp <= 1023`.
#[inline]
pub(crate) const fn pow2_f64(exp: i32) -> f64 {
    f64::from_bits(((1023 + exp) as u64) << 52)
}

// QR and SVD refinement both require products that can be accumulated
// without rounding. A product of two binary64 values has up to 106 bits.
// If its leading bit lies below 2^-969, the low limb might lose bits below
// 2^-1074. Abandon the optional correction in that case or on overflow.
#[inline]
fn add_exact_product(sum: &mut linearspan_core::ExactAccumulator, a: f64, b: f64) -> Option<()> {
    if a == 0.0 || b == 0.0 {
        return Some(());
    }
    let (hi, lo) = linearspan_core::two_prod(a, b);
    if !hi.is_finite() || !lo.is_finite() || hi.abs() < pow2_f64(-969) {
        return None;
    }
    sum.add(hi);
    sum.add(lo);
    Some(())
}

pub(crate) use linearspan_core::norm::{pow2_exponent as ilog2_floor_pos, scale_by_pow2_exp};

/// Compute an optimal power-of-two shift for an equilibrated RHS whose nonzero binary exponents
/// lie in `[min_exp, max_exp]`, centering the active exponent window around `0` while retaining
/// upward headroom (`max_exp + shift <= 800`) during triangular solves.
#[inline]
pub(crate) fn centered_rhs_shift(min_exp: i32, max_exp: i32) -> i32 {
    let mid = (i64::from(min_exp) + i64::from(max_exp)) / 2;
    let upper_cap = 800_i64 - i64::from(max_exp);
    (-mid)
        .min(upper_cap)
        .clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32
}

/// Compute an exact power-of-two equilibration exponent shift for eigensolvers and SVD whose
/// nonzero entry binary exponents span `[min_exp, max_exp]`:
///
/// - Returns `0` when `[min_exp, max_exp]` already sits inside `[-400, 400]` (zero scaling passes
///   on ordinary matrices).
/// - Otherwise centers `[min_exp + shift, max_exp + shift]` around `0`, clamped so
///   `max_exp + shift <= 985` (`>= 38` bits of summation headroom below `f64::MAX`) and
///   `min_exp + shift >= -1005` whenever `max_exp - min_exp <= 1990` (keeping ultra-wide
///   `600`-decade multi-scale matrices such as `diag(1e300, 1e-300)` strictly inside normal `f64`
///   with all 53 mantissa bits intact).
#[inline]
pub(crate) fn centered_spectrum_shift(min_exp: i32, max_exp: i32) -> i32 {
    if min_exp >= -400 && max_exp <= 400 {
        return 0;
    }
    let mid = (i64::from(min_exp) + i64::from(max_exp)) / 2;
    let hi_cap = 985_i64 - i64::from(max_exp);
    let lo_cap = -1005_i64 - i64::from(min_exp);
    let s = if lo_cap <= hi_cap {
        (-mid).clamp(lo_cap, hi_cap)
    } else {
        // With a wider span, a nonzero rounded subnormal may still
        // have lost most of its significand. Never push a normal entry
        // below the normal range or shift an existing subnormal down.
        let lossless = (-1022_i64 - i64::from(min_exp)).min(0);
        hi_cap.max(lossless)
    };
    s.clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32
}

/// Test whether `val > rel * max_val` for `val > 0.0`, `max_val > 0.0`, and `rel >= 0.0` using
/// canonical normalized binary64 `(exponent, mantissa)` pairs so ultra-wide `600`-decade spectra
/// never underflow `rel * max_val` or `val / max_val`.
#[inline]
pub(crate) fn exceeds_rel_threshold(val: f64, rel: f64, max_val: f64) -> bool {
    if val <= 0.0 || max_val <= 0.0 {
        return false;
    }
    if rel == 0.0 {
        return true;
    }
    let e_val = i64::from(ilog2_floor_pos(val));
    let m_val = scale_by_pow2_exp(val, -(e_val as i32));

    let e_rel = ilog2_floor_pos(rel);
    let m_rel = scale_by_pow2_exp(rel, -e_rel);
    let e_max = ilog2_floor_pos(max_val);
    let m_max = scale_by_pow2_exp(max_val, -e_max);

    let mut m_thr = m_rel * m_max;
    let mut e_thr = i64::from(e_rel) + i64::from(e_max);
    if m_thr >= 2.0 {
        m_thr *= 0.5;
        e_thr += 1;
    }
    (e_val, m_val) > (e_thr, m_thr)
}

/// Validate that `a` is non-empty and square, returning its dimension `n`.
#[inline]
pub(crate) fn validate_non_empty_square_mat(context: &str, a: MatRef<'_, f64>) -> Result<usize> {
    if a.is_empty() {
        return Err(Error::InvalidInput {
            detail: format!(
                "{context}: matrix must be non-empty, got {}x{}",
                a.nrows(),
                a.ncols()
            ),
        });
    }
    if a.nrows() != a.ncols() {
        return Err(Error::DimensionMismatch {
            context: format!("{context} (must be square)"),
            expected: a.nrows(),
            actual: a.ncols(),
        });
    }
    Ok(a.nrows())
}

/// Validate that every entry in the lower triangle ($i \ge j$) of a square matrix `a` is finite,
/// reporting the deterministic earliest column-major linear offset `j * n + i`.
pub(crate) fn validate_finite_lower_mat_named(name: &str, a: MatRef<'_, f64>) -> Result<()> {
    let n = a.nrows();
    for j in 0..n {
        for i in j..n {
            if !a[(i, j)].is_finite() {
                return Err(Error::NonFiniteInput {
                    name: name.to_owned(),
                    index: j * n + i,
                });
            }
        }
    }
    Ok(())
}
