//! Sealed floating-point scalar traits and zero-dependency `Complex64` eigenvalue pairs.

use core::fmt;
use core::ops::{Add, Div, Mul, Neg, Sub};

use crate::arena::Zeroable;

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

impl Div for Complex64 {
    type Output = Self;

    #[inline]
    fn div(self, rhs: Self) -> Self {
        // Smith's overflow-resistant complex division.
        if rhs.re.abs() >= rhs.im.abs() {
            let r = rhs.im / rhs.re;
            let denom = rhs.re + rhs.im * r;
            Self::new(
                (self.re + self.im * r) / denom,
                (self.im - self.re * r) / denom,
            )
        } else {
            let r = rhs.re / rhs.im;
            let denom = rhs.im + rhs.re * r;
            Self::new(
                (self.re * r + self.im) / denom,
                (self.im * r - self.re) / denom,
            )
        }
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
        // Extreme scale division must remain finite via Smith's formula.
        let big = Complex64::new(3e200, 4e200);
        let q = big / Complex64::new(1e200, 0.0);
        assert!((q.re - 3.0).abs() <= 1e-15);
        assert!((q.im - 4.0).abs() <= 1e-15);
    }
}
