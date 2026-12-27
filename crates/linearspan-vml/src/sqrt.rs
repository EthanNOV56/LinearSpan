//! Vectorized IEEE-754 exact `sqrt` kernels (`f64` & `f32`, `0.0 ULP`).
//!
//! Lowers directly to hardware square-root instructions (`vsqrtpd`/`vsqrtps`, `fsqrt`, or
//! scalar `f64::sqrt`/`f32::sqrt`), preserving IEEE-754-2019 exact rounding, `-0.0`,
//! subnormals, `+Inf`, and `qNaN` for negatives and `NaN`s.

use crate::error::{Result, check_len};
use crate::simd::{
    SimdFloat, UnaryF32Op, UnaryF64Op, dispatch_f32_in_place, dispatch_f32_into,
    dispatch_f64_in_place, dispatch_f64_into,
};

#[derive(Clone, Copy)]
pub(crate) struct SqrtF64Op;

#[derive(Clone, Copy)]
pub(crate) struct SqrtF32Op;

impl UnaryF64Op for SqrtF64Op {
    const UNROLL_4X: bool = true;

    #[inline(always)]
    fn eval<V: SimdFloat<Scalar = f64, ScalarBits = u64>>(self, x: V) -> V {
        x.sqrt()
    }
}

impl UnaryF32Op for SqrtF32Op {
    const UNROLL_4X: bool = true;

    #[inline(always)]
    fn eval<V: SimdFloat<Scalar = f32, ScalarBits = u32>>(self, x: V) -> V {
        x.sqrt()
    }
}

/// Compute `sqrt(x)` for each `f64` element of `src` and write results into `dst` (`0.0 ULP`).
///
/// # Errors
///
/// Returns [`crate::VmlError::LengthMismatch`] without modifying `dst` if
/// `src.len() != dst.len()`.
///
/// # Examples
///
/// ```
/// use linearspan_vml::sqrt_f64_into;
///
/// let src = [-0.0_f64, 4.0, -1.0];
/// let mut dst = [0.0_f64; 3];
/// sqrt_f64_into(&src, &mut dst)?;
/// assert_eq!(dst[0].to_bits(), (-0.0_f64).to_bits());
/// assert_eq!(dst[1], 2.0);
/// assert!(dst[2].is_nan());
/// # Ok::<(), linearspan_vml::VmlError>(())
/// ```
#[inline]
pub fn sqrt_f64_into(src: &[f64], dst: &mut [f64]) -> Result<()> {
    check_len(src.len(), dst.len())?;
    dispatch_f64_into(src, dst, SqrtF64Op);
    Ok(())
}

/// Compute `sqrt(x)` in place for each `f64` element of `buf` (`0.0 ULP`).
///
/// # Examples
///
/// ```
/// use linearspan_vml::sqrt_f64_in_place;
///
/// let mut buf = [0.0_f64, 9.0];
/// sqrt_f64_in_place(&mut buf);
/// assert_eq!(buf, [0.0, 3.0]);
/// ```
#[inline]
pub fn sqrt_f64_in_place(buf: &mut [f64]) {
    dispatch_f64_in_place(buf, SqrtF64Op);
}

/// Compute `sqrt(x)` for each `f32` element of `src` and write results into `dst` (`0.0 ULP`).
///
/// # Errors
///
/// Returns [`crate::VmlError::LengthMismatch`] without modifying `dst` if
/// `src.len() != dst.len()`.
///
/// # Examples
///
/// ```
/// use linearspan_vml::sqrt_f32_into;
///
/// let src = [-0.0_f32, 4.0, -1.0];
/// let mut dst = [0.0_f32; 3];
/// sqrt_f32_into(&src, &mut dst)?;
/// assert_eq!(dst[0].to_bits(), (-0.0_f32).to_bits());
/// assert_eq!(dst[1], 2.0);
/// assert!(dst[2].is_nan());
/// # Ok::<(), linearspan_vml::VmlError>(())
/// ```
#[inline]
pub fn sqrt_f32_into(src: &[f32], dst: &mut [f32]) -> Result<()> {
    check_len(src.len(), dst.len())?;
    dispatch_f32_into(src, dst, SqrtF32Op);
    Ok(())
}

/// Compute `sqrt(x)` in place for each `f32` element of `buf` (`0.0 ULP`).
///
/// # Examples
///
/// ```
/// use linearspan_vml::sqrt_f32_in_place;
///
/// let mut buf = [0.0_f32, 9.0];
/// sqrt_f32_in_place(&mut buf);
/// assert_eq!(buf, [0.0, 3.0]);
/// ```
#[inline]
pub fn sqrt_f32_in_place(buf: &mut [f32]) {
    dispatch_f32_in_place(buf, SqrtF32Op);
}
