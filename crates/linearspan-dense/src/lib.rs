//! Layer-2 safe pure-Rust dense matrix decompositions, eigensolvers, and matrix equations
//! for LinearSpan.
//!
//! `linearspan-dense` permanently enforces `#![forbid(unsafe_code)]` and is an independent
//! sibling of `linearspan-sparse`. See `docs/developer/specifications/dense.md` for the
//! Caller-First MVP specification covering Cholesky, LU, Blocked/ColPiv/Small/Givens QR,
//! Thin & Divide-and-Conquer SVD, Symmetric & Generalized Symmetric-Definite EVD, Real Schur
//! nonsymmetric eigenvalues, and discrete Lyapunov/Sylvester/Woodbury/Kronecker solvers.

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
pub mod lu;
pub mod matrix_eq;
pub mod qr;
pub mod qr_small;
pub mod schur;
pub mod svd;
pub mod symeig;

pub use cholesky::{Cholesky, CholeskyJitterPolicy, EquilibratedCholesky};
pub use lu::{EquilibratedLu, Lu};
pub use matrix_eq::{
    khatri_rao, khatri_rao_into, kronecker, kronecker_into, solve_discrete_lyapunov,
    solve_discrete_lyapunov_into, solve_discrete_sylvester, woodbury_update,
};
pub use qr::ColPivQr;
pub use qr_small::{
    GivensQrState, SmallQr, WeightedMgsBasis, orthonormal_basis, weighted_mgs_project,
};
pub use schur::{RealSchur, real_eigenvalues};
pub use svd::ThinSvd;
pub use symeig::{GenSymEig, SymEig};

use linearspan_core::{Error, MatRef, Result};

/// Exact normal IEEE-754 power of two $2^{\text{exp}}$ for `-1022 <= exp <= 1023`.
#[inline]
pub(crate) const fn pow2_f64(exp: i32) -> f64 {
    f64::from_bits(((1023 + exp) as u64) << 52)
}

/// Exact integer binary exponent $\lfloor \log_2 v \rfloor \in [-1074, 1023]$ for any strictly
/// positive finite `f64` (including IEEE-754 subnormals down to `f64::from_bits(1)`).
#[inline]
pub(crate) const fn ilog2_floor_pos(v: f64) -> i32 {
    let bits = v.to_bits();
    let exp_bits = ((bits >> 52) & 0x7ff) as i32;
    if exp_bits > 0 {
        exp_bits - 1023
    } else {
        // Subnormal: value = frac * 2^-1074, highest set bit position is `63 - leading_zeros()`.
        (63 - bits.leading_zeros() as i32) - 1074
    }
}

/// Exact IEEE-754 single-rounding `ldexp(v, exp)` = $v \cdot 2^{\text{exp}}$ in pure safe Rust
/// across the full binary64 domain (normals and subnormals, zero double-rounding into subnormals).
#[inline]
pub(crate) fn scale_by_pow2_exp(mut v: f64, mut exp: i32) -> f64 {
    if v == 0.0 || !v.is_finite() || exp == 0 {
        return v;
    }
    let mut bits = v.to_bits();
    let sign_bit = bits & (1_u64 << 63);
    if ((bits >> 52) & 0x7ff) == 0 {
        // Normalize subnormal input cleanly before bit-level exponent adjustment.
        v *= pow2_f64(54);
        exp = exp.saturating_sub(54);
        bits = v.to_bits();
    }
    let ev = (((bits >> 52) & 0x7ff) as i32) - 1023;
    let target = i64::from(ev) + i64::from(exp);
    if target > 1023 {
        return f64::INFINITY.copysign(v);
    }
    if target < -1075 {
        return 0.0_f64.copysign(v);
    }
    let frac = bits & ((1_u64 << 52) - 1);
    if target >= -1022 {
        let biased = (target + 1023) as u64;
        f64::from_bits(sign_bit | (biased << 52) | frac)
    } else {
        // `-1075 <= target <= -1023`: assemble at minimum normal exponent (`2^-1022`, zero
        // rounding) and multiply once by `2^(target + 1022)` for single-rounded subnormal output.
        let min_norm = f64::from_bits(sign_bit | (1_u64 << 52) | frac);
        min_norm * pow2_f64((target + 1022) as i32)
    }
}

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
        // Ultra-wide `(1990, 2097]`-bit span (e.g. `diag(1e308, f64::from_bits(1))`): maximize top
        // headroom without flushing `min_exp` below `2^-1074`.
        let lo_sub = -1074_i64 - i64::from(min_exp);
        let hi_hard = 1023_i64 - i64::from(max_exp);
        hi_cap.max(lo_sub).min(hi_hard)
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

#[cfg(test)]
mod tests {
    use super::{ilog2_floor_pos, scale_by_pow2_exp};

    #[test]
    fn pow2_exponent_helpers_cover_subnormals_and_max_range() {
        let min_sub = f64::from_bits(1);
        assert_eq!(ilog2_floor_pos(min_sub), -1074);
        assert_eq!(ilog2_floor_pos(f64::MIN_POSITIVE), -1022);
        assert_eq!(ilog2_floor_pos(1.0), 0);
        assert_eq!(ilog2_floor_pos(3.75), 1);
        assert_eq!(ilog2_floor_pos(f64::MAX), 1023);

        assert_eq!(scale_by_pow2_exp(min_sub, 1074), 1.0);
        assert_eq!(scale_by_pow2_exp(1.0, -1074), min_sub);
        assert_eq!(scale_by_pow2_exp(1.5, 1000) * 2.0_f64.powi(-1000), 1.5);
        assert_eq!(scale_by_pow2_exp(f64::MAX, -2097), f64::from_bits(2));
        assert!(scale_by_pow2_exp(1.0, 2000).is_infinite());
        assert_eq!(
            scale_by_pow2_exp(-1.0, -2500).to_bits(),
            (-0.0_f64).to_bits()
        );

        // Single-rounding subnormal entry regression: no double-rounding at target = -1025.
        let v_sr = 0.5 + 11.0 * 2.0_f64.powi(-53);
        assert_eq!(
            scale_by_pow2_exp(v_sr, -1024).to_bits(),
            0x0002_0000_0000_0001_u64
        );
        // Exact tie-to-even at target = -1075.
        assert_eq!(scale_by_pow2_exp(1.0, -1075), 0.0);
        assert_eq!(
            scale_by_pow2_exp(1.0 + f64::EPSILON, -1075),
            f64::from_bits(1)
        );
    }
}
