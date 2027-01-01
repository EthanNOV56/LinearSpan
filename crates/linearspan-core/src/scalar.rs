//! Sealed floating-point scalar traits and zero-dependency `Complex64` eigenvalue pairs.

use core::fmt;
use core::ops::{Add, Div, Mul, Neg, Sub};

use crate::arena::Zeroable;
use crate::norm::{pow2_exponent, scale_by_pow2_exp};

mod sealed {
    pub trait Sealed {}
    impl Sealed for f32 {}
    impl Sealed for f64 {}
}

/// Sealed trait implemented strictly for IEEE-754 real floating-point scalars (`f32` and `f64`).
pub trait Float:
    Copy + Default + PartialOrd + fmt::Debug + Send + Sync + Zeroable + 'static + sealed::Sealed
{
    /// Additive identity (`0.0`).
    const ZERO: Self;
    /// Multiplicative identity (`1.0`).
    const ONE: Self;

    /// Convert to `f64` without precision loss.
    fn to_f64(self) -> f64;

    /// Return `true` if neither `NaN` nor infinite.
    fn is_finite_val(self) -> bool;
}

impl Float for f32 {
    const ZERO: Self = 0.0;
    const ONE: Self = 1.0;

    #[inline]
    fn to_f64(self) -> f64 {
        f64::from(self)
    }

    #[inline]
    fn is_finite_val(self) -> bool {
        self.is_finite()
    }
}

impl Float for f64 {
    const ZERO: Self = 0.0;
    const ONE: Self = 1.0;

    #[inline]
    fn to_f64(self) -> f64 {
        self
    }

    #[inline]
    fn is_finite_val(self) -> bool {
        self.is_finite()
    }
}

/// Lightweight, zero-dependency 64-bit complex scalar (`re + i * im`).
///
/// Primarily used to represent conjugate eigenvalue pairs returned by real nonsymmetric
/// eigendecompositions (Real Schur / Hessenberg–Francis QR) without pulling `num-complex`
/// or complex matrix generics into the core workspace.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Complex64 {
    /// Real component.
    pub re: f64,
    /// Imaginary component.
    pub im: f64,
}

const _: () = assert!(
    core::mem::size_of::<Complex64>() == 16
        && core::mem::align_of::<Complex64>() == 8
        && core::mem::offset_of!(Complex64, re) == 0
        && core::mem::offset_of!(Complex64, im) == 8
);

impl Complex64 {
    /// Construct a complex number `re + i * im`.
    #[inline]
    #[must_use]
    pub const fn new(re: f64, im: f64) -> Self {
        Self { re, im }
    }

    /// Construct a purely real value `re + 0i`.
    #[inline]
    #[must_use]
    pub const fn from_real(re: f64) -> Self {
        Self { re, im: 0.0 }
    }

    /// Complex conjugate `re - i * im`.
    #[inline]
    #[must_use]
    pub const fn conj(self) -> Self {
        Self {
            re: self.re,
            im: -self.im,
        }
    }

    /// Overflow- and underflow-safe Euclidean modulus $\sqrt{\text{re}^2 + \text{im}^2}$.
    #[inline]
    #[must_use]
    pub fn norm(self) -> f64 {
        crate::l2_norm(&[self.re, self.im])
    }

    /// Return `true` if both real and imaginary components are finite.
    #[inline]
    #[must_use]
    pub fn is_finite(self) -> bool {
        self.re.is_finite() && self.im.is_finite()
    }
}

impl fmt::Display for Complex64 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.im.is_sign_negative() {
            write!(f, "{}-{}i", self.re, self.im.abs())
        } else {
            write!(f, "{}+{}i", self.re, self.im)
        }
    }
}

impl Neg for Complex64 {
    type Output = Self;

    #[inline]
    fn neg(self) -> Self {
        Self::new(-self.re, -self.im)
    }
}

impl Add for Complex64 {
    type Output = Self;

    #[inline]
    fn add(self, rhs: Self) -> Self {
        Self::new(self.re + rhs.re, self.im + rhs.im)
    }
}

impl Sub for Complex64 {
    type Output = Self;

    #[inline]
    fn sub(self, rhs: Self) -> Self {
        Self::new(self.re - rhs.re, self.im - rhs.im)
    }
}

impl Mul for Complex64 {
    type Output = Self;

    #[inline]
    fn mul(self, rhs: Self) -> Self {
        Self::new(
            self.re * rhs.re - self.im * rhs.im,
            self.re * rhs.im + self.im * rhs.re,
        )
    }
}

#[inline]
fn eval_quotient_term(x: f64, y: f64, r_m: f64, e_r: i32, denom_m: f64, e_d: i32) -> f64 {
    if x == 0.0 && (y == 0.0 || r_m == 0.0) {
        return 0.0;
    }
    if y == 0.0 || r_m == 0.0 {
        let ex = pow2_exponent(x);
        let xm = scale_by_pow2_exp(x, -ex);
        return scale_by_pow2_exp(xm / denom_m, ex - e_d);
    }
    let ey = pow2_exponent(y);
    let ym = scale_by_pow2_exp(y, -ey);
    let pm = ym * r_m;
    let e2 = ey + e_r - e_d;
    if x == 0.0 {
        return scale_by_pow2_exp(pm / denom_m, e2);
    }
    let ex = pow2_exponent(x);
    let xm = scale_by_pow2_exp(x, -ex);
    let e1 = ex - e_d;
    let e_hi = e1.max(e2);
    let t1 = if e_hi - e1 > 100 {
        0.0
    } else {
        scale_by_pow2_exp(xm, e1 - e_hi)
    };
    let t2 = if e_hi - e2 > 100 {
        0.0
    } else {
        scale_by_pow2_exp(pm, e2 - e_hi)
    };
    scale_by_pow2_exp((t1 + t2) / denom_m, e_hi)
}

#[cold]
fn div_special(a: Complex64, b: Complex64) -> Complex64 {
    if a.re.is_nan() || a.im.is_nan() || b.re.is_nan() || b.im.is_nan() {
        return Complex64::new(f64::NAN, f64::NAN);
    }
    if b.re == 0.0 && b.im == 0.0 {
        let inf = f64::INFINITY.copysign(b.re);
        return Complex64::new(inf * a.re, inf * a.im);
    }
    if !a.is_finite() && b.is_finite() {
        let ar = if a.re.is_infinite() {
            1.0_f64.copysign(a.re)
        } else {
            0.0_f64.copysign(a.re)
        };
        let ai = if a.im.is_infinite() {
            1.0_f64.copysign(a.im)
        } else {
            0.0_f64.copysign(a.im)
        };
        let hr = b.re * 0.5;
        let hi = b.im * 0.5;
        return Complex64::new(
            f64::INFINITY * (ar * hr + ai * hi),
            f64::INFINITY * (ai * hr - ar * hi),
        );
    }
    if a.is_finite() && !b.is_finite() {
        let br = if b.re.is_infinite() {
            1.0_f64.copysign(b.re)
        } else {
            0.0_f64.copysign(b.re)
        };
        let bi = if b.im.is_infinite() {
            1.0_f64.copysign(b.im)
        } else {
            0.0_f64.copysign(b.im)
        };
        let hr = a.re * 0.5;
        let hi = a.im * 0.5;
        return Complex64::new(0.0 * (hr * br + hi * bi), 0.0 * (hi * br - hr * bi));
    }
    Complex64::new(f64::NAN, f64::NAN)
}

#[cold]
fn div_scaled(a: Complex64, b: Complex64) -> Complex64 {
    if b.re.abs() >= b.im.abs() {
        let ed = pow2_exponent(b.re);
        let dm = scale_by_pow2_exp(b.re, -ed);
        let (rm, er, denom_m) = if b.im == 0.0 {
            (0.0, 0, dm)
        } else {
            let en = pow2_exponent(b.im);
            let nm = scale_by_pow2_exp(b.im, -en);
            let rm = nm / dm;
            let er = en - ed;
            let denom_m = dm + scale_by_pow2_exp(nm * rm, 2 * er);
            (rm, er, denom_m)
        };
        Complex64::new(
            eval_quotient_term(a.re, a.im, rm, er, denom_m, ed),
            eval_quotient_term(a.im, -a.re, rm, er, denom_m, ed),
        )
    } else {
        let ed = pow2_exponent(b.im);
        let dm = scale_by_pow2_exp(b.im, -ed);
        let (rm, er, denom_m) = if b.re == 0.0 {
            (0.0, 0, dm)
        } else {
            let en = pow2_exponent(b.re);
            let nm = scale_by_pow2_exp(b.re, -en);
            let rm = nm / dm;
            let er = en - ed;
            let denom_m = dm + scale_by_pow2_exp(nm * rm, 2 * er);
            (rm, er, denom_m)
        };
        Complex64::new(
            eval_quotient_term(a.im, a.re, rm, er, denom_m, ed),
            eval_quotient_term(-a.re, a.im, rm, er, denom_m, ed),
        )
    }
}

impl Div for Complex64 {
    type Output = Self;

    #[inline]
    fn div(self, rhs: Self) -> Self {
        if !self.is_finite() || !rhs.is_finite() || (rhs.re == 0.0 && rhs.im == 0.0) {
            return div_special(self, rhs);
        }
        const SAFE_LO: f64 = f64::from_bits(((1023 - 250) as u64) << 52);
        const SAFE_HI: f64 = f64::from_bits(((1023 + 250) as u64) << 52);
        let in_safe = |v: f64| {
            let a = v.abs();
            a == 0.0 || (SAFE_LO..=SAFE_HI).contains(&a)
        };
        if in_safe(self.re) && in_safe(self.im) && in_safe(rhs.re) && in_safe(rhs.im) {
            // Fast Smith's division when all nonzero components sit inside [2^-250, 2^250].
            if rhs.re.abs() >= rhs.im.abs() {
                let r = rhs.im / rhs.re;
                let denom = rhs.re + rhs.im * r;
                return Self::new(
                    (self.re + self.im * r) / denom,
                    (self.im - self.re * r) / denom,
                );
            }
            let r = rhs.re / rhs.im;
            let denom = rhs.im + rhs.re * r;
            return Self::new(
                (self.re * r + self.im) / denom,
                (self.im * r - self.re) / denom,
            );
        }
        div_scaled(self, rhs)
    }
}

#[cfg(test)]
mod tests {
    use super::{Complex64, Float};

    #[test]
    fn float_trait_covers_f32_and_f64() {
        assert_eq!(f32::ZERO.to_f64(), 0.0);
        assert_eq!(f32::ONE.to_f64(), 1.0);
        assert!(1.5_f32.is_finite_val());
        assert!(!f32::NAN.is_finite_val());
        assert_eq!(f64::ONE.to_f64(), 1.0);
        assert!(!f64::INFINITY.is_finite_val());
    }

    #[test]
    fn complex64_arithmetic_and_smith_division() {
        let a = Complex64::new(3.0, 4.0);
        assert_eq!(a.norm(), 5.0);
        assert_eq!(a.conj(), Complex64::new(3.0, -4.0));
        let b = Complex64::new(1.0, -2.0);
        assert_eq!(a + b, Complex64::new(4.0, 2.0));
        assert_eq!(a - b, Complex64::new(2.0, 6.0));
        assert_eq!(a * b, Complex64::new(11.0, -2.0));
        // Extreme scale division must remain finite via power-of-two prescaled Baudin–Smith.
        let big = Complex64::new(3e200, 4e200);
        let q = big / Complex64::new(1e200, 0.0);
        assert!((q.re - 3.0).abs() <= 1e-15);
        assert!((q.im - 4.0).abs() <= 1e-15);

        let q1 = Complex64::new(1e308, 0.0) / Complex64::new(1e308, 1e308);
        assert!((q1.re - 0.5).abs() <= 2.0 * f64::EPSILON);
        assert!((q1.im + 0.5).abs() <= 2.0 * f64::EPSILON);

        let q2 = Complex64::new(1e308, 1e308) / Complex64::new(1e308, 1e308);
        assert!((q2.re - 1.0).abs() <= 2.0 * f64::EPSILON);
        assert!(q2.im.abs() <= 2.0 * f64::EPSILON);

        let q3 = Complex64::new(1.0, 1.0) / Complex64::new(1e308, 1e308);
        assert!((q3.re - 1e-308).abs() <= 1e-322);
        assert_eq!(q3.im, 0.0);

        let q4 = Complex64::new(0.0, 1e-200) / Complex64::new(1e-100, 1e-250);
        assert!((q4.re / 1e-250 - 1.0).abs() <= 4.0 * f64::EPSILON);
        assert!((q4.im / 1e-100 - 1.0).abs() <= 4.0 * f64::EPSILON);

        let q5 = Complex64::new(1e-300, 1e-300) / Complex64::new(1e-300, 1e-300);
        assert!((q5.re - 1.0).abs() <= 2.0 * f64::EPSILON);
        assert!(q5.im.abs() <= 2.0 * f64::EPSILON);

        // Imaginary-dominant denominator at extreme scales:
        // (0 + 1e-200 i) / (1e-250 + 1e-100 i) = (1e-100 + 1e-250 i) / (1 + 1e-300).
        let q6 = Complex64::new(0.0, 1e-200) / Complex64::new(1e-250, 1e-100);
        assert!((q6.re / 1e-100 - 1.0).abs() <= 4.0 * f64::EPSILON);
        assert!((q6.im / 1e-250 - 1.0).abs() <= 4.0 * f64::EPSILON);

        // Standard O(1), zero, NaN, and Inf cases.
        let q_ord = Complex64::new(1.0, 2.0) / Complex64::new(3.0, -4.0);
        assert!((q_ord.re + 0.2).abs() <= 2.0 * f64::EPSILON);
        assert!((q_ord.im - 0.4).abs() <= 2.0 * f64::EPSILON);
        assert_eq!(
            Complex64::new(0.0, 0.0) / Complex64::new(1e308, 1e308),
            Complex64::new(0.0, 0.0)
        );
        let q_zero_div = Complex64::new(0.0, 0.0) / Complex64::new(0.0, 0.0);
        assert!(q_zero_div.re.is_nan() && q_zero_div.im.is_nan());
        let q_fin_zero = Complex64::new(1.0, 1.0) / Complex64::new(0.0, 0.0);
        assert!(q_fin_zero.re.is_infinite() && q_fin_zero.im.is_infinite());
        let q_nan = Complex64::new(f64::NAN, 1.0) / Complex64::new(1.0, 1.0);
        assert!(q_nan.re.is_nan() && q_nan.im.is_nan());
        let q_fin_inf = Complex64::new(1e308, 1e308) / Complex64::new(f64::INFINITY, f64::INFINITY);
        assert_eq!(q_fin_inf, Complex64::new(0.0, 0.0));
    }
}
