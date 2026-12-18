//! Binary diagonal congruence transforms shared by the two direct SPD solvers.
//!
//! For C = D A D with D[i,i] = 2^e[i], C y = 2^s D b and x = 2^-s D y.
//! A sparse permutation applies to C *after* scaling. Keep all exponents in
//! the original coordinates, including when unpermuting the solution.

use linearspan_core::norm::{pow2_exponent, scale_by_pow2_exp};
use linearspan_core::{Error, ExactAccumulator, Result, two_prod};

use crate::filled_vec;

pub(crate) const SCALE_EXP_THRESHOLD: i32 = 400;

/// Scan every exponent, including very small entries next to ordinary ones.
/// Signed zeros need no scaling. A non-finite exponent also takes this path
/// so a solver can cheaply defer the detailed error scan.
#[inline]
pub(crate) fn needs_scaling(values: &[f64]) -> bool {
    const FIRST: u32 = (1023 - SCALE_EXP_THRESHOLD) as u32;
    values.iter().fold(false, |wide, v| {
        let exponent = (v.abs().to_bits() >> 52) as u32;
        wide | ((*v != 0.0) & (exponent.wrapping_sub(FIRST) > 2 * SCALE_EXP_THRESHOLD as u32))
    })
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct SymmetricScale {
    shifts: Vec<i32>,
}

impl SymmetricScale {
    /// Use a power of two near the reciprocal square root, so 1 <= Cii < 4.
    pub(crate) fn from_diagonal(n: usize, diag: impl Fn(usize) -> f64) -> Result<Self> {
        let mut shifts = filled_vec(n, 0_i32)?;
        for (i, shift) in shifts.iter_mut().enumerate() {
            let d = diag(i);
            if !d.is_finite() || d <= 0.0 {
                return Err(Error::NotPositiveDefinite {
                    pivot_index: i,
                    pivot_value: d,
                });
            }
            *shift = -pow2_exponent(d).div_euclid(2);
        }
        Ok(Self { shifts })
    }

    #[inline]
    pub(crate) fn is_active(&self) -> bool {
        !self.shifts.is_empty()
    }

    #[inline]
    pub(crate) fn exp(&self, i: usize) -> i32 {
        self.shifts.get(i).copied().unwrap_or(0)
    }

    #[inline]
    pub(crate) fn entry(&self, i: usize, j: usize, value: f64) -> Result<f64> {
        checked_scale(value, self.exp(i) + self.exp(j))
    }

    pub(crate) fn log_det_correction(&self) -> f64 {
        let sum: f64 = self.shifts.iter().map(|&e| f64::from(e)).sum();
        -2.0 * core::f64::consts::LN_2 * sum
    }

    pub(crate) fn rhs_shift(&self, b: &[f64]) -> Result<i32> {
        common_shift(b.iter().enumerate().map(|(i, &v)| (v, self.exp(i))))
    }
}

/// Center the range of pre-scaled entries, preserving every significant
/// bit of the RHS and optional PCG initial guess. The least set bit may be
/// 52 places below the leading bit. Preserve those bits even in a subnormal output.
pub(crate) fn common_shift(values: impl Iterator<Item = (f64, i32)>) -> Result<i32> {
    let mut lowest_bit = i32::MAX;
    let mut min = i32::MAX;
    let mut max = i32::MIN;
    for (v, offset) in values {
        if v == 0.0 {
            continue;
        }
        let e = pow2_exponent(v);
        let high = e + offset;
        // The biased exponent of a number in [1,2) is odd. Thus a
        // power of two contributes exactly 52 trailing zeros here.
        let mantissa = scale_by_pow2_exp(v.abs(), -e).to_bits();
        lowest_bit = lowest_bit.min(high - 52 + mantissa.trailing_zeros() as i32);
        min = min.min(high);
        max = max.max(high);
    }
    if max == i32::MIN {
        return Ok(0);
    }
    let lo = -1074 - lowest_bit;
    let hi = 1023 - max;
    if lo > hi {
        return Err(Error::NumericalInstability {
            detail: "SPD input has no exact common binary scale".to_owned(),
        });
    }
    Ok((-(min + max).div_euclid(2)).clamp(lo, hi))
}

/// Input transforms must be reversible. In particular, nonzero subnormal
/// results may already have lost low bits even if they have not flushed to zero.
#[inline]
pub(crate) fn checked_scale(v: f64, shift: i32) -> Result<f64> {
    let scaled = scale_by_pow2_exp(v, shift);
    if !scaled.is_finite()
        || (scaled.abs() < f64::MIN_POSITIVE && scale_by_pow2_exp(scaled, -shift) != v)
    {
        return Err(Error::NumericalInstability {
            detail: "SPD input cannot be scaled without losing bits".to_owned(),
        });
    }
    Ok(scaled)
}

/// A final store may round to a subnormal. Reject an unrepresentable
/// nonzero component even if every other component is representable.
#[inline]
pub(crate) fn checked_solution(value: f64, shift: i32) -> Result<f64> {
    let out = scale_by_pow2_exp(value, shift);
    if !out.is_finite() || (out == 0.0 && value != 0.0) {
        return Err(Error::NumericalInstability {
            detail: "SPD solution component is outside the representable range".to_owned(),
        });
    }
    Ok(out)
}

/// Evaluate a delicate 2-by-2 Schur complement in the original matrix.
/// This formula is valid for a single elimination, never for a general
/// trailing pivot after several columns have been eliminated.
pub(crate) fn second_cholesky_diagonal(x: f64, y: f64, z: f64) -> Option<f64> {
    if x <= 0.0 || y <= 0.0 {
        return None;
    }
    if z == 0.0 {
        return Some(y.sqrt());
    }
    let (ex, ey, ez) = (pow2_exponent(x), pow2_exponent(y), pow2_exponent(z));
    let diff = 2 * ez - ex - ey;
    if diff >= 2 {
        return None;
    }
    if diff < -55 {
        return Some(y.sqrt());
    }
    // Products of normalized mantissas cannot overflow or underflow.
    // Their rounded high parts are monotone. On a tie, the exact low
    // parts decide the sign of xy-z², even for a gap of one bit in 106.
    let a = scale_by_pow2_exp(x, -ex);
    let b = scale_by_pow2_exp(y, -ey);
    let c = scale_by_pow2_exp(z, -ez);
    let (p, pe) = two_prod(a, b);
    let (q, qe) = two_prod(c, scale_by_pow2_exp(c, diff));
    if (p, pe) <= (q, qe) {
        return None;
    }
    let mut delta = ExactAccumulator::new();
    for term in [p, pe, -q, -qe] {
        delta.add(term);
    }
    let d = delta.finalize() / a;
    // Take the square root before restoring the exponent. The pivot
    // itself may underflow even though the diagonal of L is representable.
    Some(scale_by_pow2_exp(
        scale_by_pow2_exp(d, ey.rem_euclid(2)).sqrt(),
        ey.div_euclid(2),
    ))
}

/// A non-positive principal minor rules out SPD independently of ordering.
pub(crate) fn positive_minor(x: f64, y: f64, z: f64) -> bool {
    second_cholesky_diagonal(x, y, z).is_some()
}

#[cfg(test)]
mod tests {
    use super::{
        SymmetricScale, checked_scale, checked_solution, positive_minor, second_cholesky_diagonal,
    };
    use linearspan_core::norm::scale_by_pow2_exp;

    #[test]
    fn exact_bit_window_uses_the_last_significant_bit() {
        let u = f64::from_bits(1);
        let wide = [f64::MAX, 3.0 * u];
        let unit = SymmetricScale::default();
        assert_eq!(unit.rhs_shift(&wide).unwrap(), 0);
        assert!(checked_scale(3.0 * u, -1).is_err());
        assert!(checked_solution(u, -1).is_err());
        assert_eq!(checked_solution(3.0 * u, -1).unwrap(), 2.0 * u);
        let s = SymmetricScale::from_diagonal(2, |i| [u, f64::MAX][i]).unwrap();
        assert!(s.rhs_shift(&wide).is_err());
        let b = [u, f64::MAX];
        let shift = s.rhs_shift(&b).unwrap();
        for (i, &v) in b.iter().enumerate() {
            let k = s.exp(i) + shift;
            let y = checked_scale(v, k).unwrap();
            assert_eq!(scale_by_pow2_exp(y, -k), v);
            assert!((1.0..4.0).contains(&s.entry(i, i, v).unwrap()));
        }
    }

    #[test]
    fn determinant_sign_survives_product_rounding_and_extreme_scales() {
        let eps = f64::EPSILON;
        let x = 1.0 + eps;
        let y = 1.0 + 2.0_f64.powi(-25) + 2.0 * eps;
        let z = 1.0 + 2.0_f64.powi(-26) + eps;
        // The two products round to the same value, but xy-z² = eps².
        assert_eq!(x * y, z * z);
        for e in [-800, 0, 800] {
            let s = second_cholesky_diagonal(scale_by_pow2_exp(x, e), scale_by_pow2_exp(y, -e), z)
                .unwrap();
            assert!((s / scale_by_pow2_exp(eps / x.sqrt(), -e / 2) - 1.0).abs() <= 2.0 * eps);
        }
        assert!(!positive_minor(1.0, 1.0 + 2.0 * eps, 1.0 + eps));
        assert!(!positive_minor(2., 2., 2.));
        assert!(!positive_minor(f64::MAX, f64::MAX, f64::MAX));
    }
}
