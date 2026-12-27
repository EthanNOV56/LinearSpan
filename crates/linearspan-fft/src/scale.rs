//! Fused finiteness + peak-magnitude scanning, exact power-of-two equilibration for extreme
//! IEEE-754 scales (`1e-308` subnormals to `1e308`), and non-mutating fail-closed output commits.

use linearspan_core::norm::{pow2_exponent, scale_by_pow2_exp};
use linearspan_core::{
    Complex64, Error, MatRef, Result, validate_finite_mat_named, validate_finite_slice_named,
};

/// Lower bound of the zero-overhead ordinary-scale fast path ($2^{-900}$).
pub(crate) const LO_SAFE: f64 = f64::from_bits((1023 - 900) << 52);

/// Upper bound of the zero-overhead ordinary-scale fast path ($2^{+900}$).
pub(crate) const HI_SAFE: f64 = f64::from_bits((1023 + 900) << 52);

/// Classification of an input vector's peak magnitude for transform equilibration.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ScaleMode {
    /// Every effective input element is identically zero (`±0.0`).
    Zero,
    /// Peak magnitude lies inside `[LO_SAFE, HI_SAFE]` — execute directly with zero scaling.
    Direct,
    /// Peak magnitude lies outside `[LO_SAFE, HI_SAFE]` — pre-scale by `2^-exp`, apply
    /// normalization in working units, and post-scale by `2^+exp` before committing.
    Scaled(i32),
}

impl ScaleMode {
    /// Classify a finite, non-negative peak magnitude `max_abs`.
    #[inline]
    #[must_use]
    pub(crate) fn from_max_abs(max_abs: f64) -> Self {
        if max_abs == 0.0 {
            Self::Zero
        } else if (LO_SAFE..=HI_SAFE).contains(&max_abs) {
            Self::Direct
        } else {
            Self::Scaled(pow2_exponent(max_abs))
        }
    }
}

/// Fused finiteness check and Chebyshev peak scan over a real slice.
///
/// Reports the exact earliest zero-based index on `NaN` / `±Inf` via [`Error::NonFiniteInput`].
#[inline]
pub(crate) fn scan_finite_slice_max_abs(name: &str, values: &[f64]) -> Result<f64> {
    let mut all_finite = true;
    let mut p0 = 0.0_f64;
    let mut p1 = 0.0_f64;
    let mut p2 = 0.0_f64;
    let mut p3 = 0.0_f64;
    let (chunks, tail) = values.as_chunks::<4>();
    for c in chunks {
        all_finite &= c[0].is_finite() & c[1].is_finite() & c[2].is_finite() & c[3].is_finite();
        p0 = p0.max(c[0].abs());
        p1 = p1.max(c[1].abs());
        p2 = p2.max(c[2].abs());
        p3 = p3.max(c[3].abs());
    }
    let mut peak = p0.max(p1).max(p2.max(p3));
    for &v in tail {
        all_finite &= v.is_finite();
        peak = peak.max(v.abs());
    }
    if !all_finite {
        validate_finite_slice_named(name, values)?;
    }
    Ok(peak)
}

/// Fused finiteness check and peak scan over a split-complex pair `(re, im)`.
#[inline]
pub(crate) fn scan_finite_split_max_abs(re: &[f64], im: &[f64]) -> Result<f64> {
    let mr = scan_finite_slice_max_abs("in_re", re)?;
    let mi = scan_finite_slice_max_abs("in_im", im)?;
    Ok(mr.max(mi))
}

/// Fused finiteness check and peak scan over an interleaved `&[Complex64]` slice.
#[inline]
pub(crate) fn scan_finite_complex_max_abs(name: &str, values: &[Complex64]) -> Result<f64> {
    let mut all_finite = true;
    let mut peak = 0.0_f64;
    for c in values {
        all_finite &= c.re.is_finite() & c.im.is_finite();
        peak = peak.max(c.re.abs()).max(c.im.abs());
    }
    if !all_finite {
        for (index, c) in values.iter().enumerate() {
            if !c.re.is_finite() || !c.im.is_finite() {
                return Err(Error::NonFiniteInput {
                    name: name.to_owned(),
                    index,
                });
            }
        }
    }
    Ok(peak)
}

/// Validate finiteness of an entire `MatRef` (reporting canonical column-major index on error).
#[inline]
pub(crate) fn validate_finite_mat_checked(name: &str, m: MatRef<'_, f64>) -> Result<()> {
    validate_finite_mat_named(name, m)
}

/// Compute the peak absolute value of column `col` of an already-validated finite `MatRef`.
#[inline]
#[must_use]
pub(crate) fn col_max_abs_finite(m: MatRef<'_, f64>, col: usize) -> f64 {
    let nrows = m.nrows();
    if let Some((data, cs)) = m.try_strided_col_major() {
        let slice = &data[col * cs..col * cs + nrows];
        let mut peak = 0.0_f64;
        for &v in slice {
            peak = peak.max(v.abs());
        }
        return peak;
    }
    let mut peak = 0.0_f64;
    for r in 0..nrows {
        peak = peak.max(m[(r, col)].abs());
    }
    peak
}

/// Pre-scale a finite slice by `2^(-exp)` into `dst` with zero mantissa rounding.
#[inline]
pub(crate) fn prescale_slice(src: &[f64], dst: &mut [f64], exp: i32) {
    let shift = -exp;
    for (d, &s) in dst.iter_mut().zip(src.iter()) {
        *d = scale_by_pow2_exp(s, shift);
    }
}

/// Post-scale a staging buffer in place by `2^(+exp)` and verify neither overflow nor total
/// underflow occurred (from a nonzero input).
///
/// Must be called on a scratch buffer **before** committing to caller outputs so any error
/// leaves caller outputs 100% untouched.
#[inline]
pub(crate) fn postscale_and_check_real(buf: &mut [f64], exp: i32) -> Result<()> {
    let mut max_out = 0.0_f64;
    for v in buf.iter_mut() {
        let scaled = scale_by_pow2_exp(*v, exp);
        if !scaled.is_finite() {
            return Err(Error::NumericalInstability {
                detail: "FFT output magnitude overflows f64::MAX".to_owned(),
            });
        }
        max_out = max_out.max(scaled.abs());
        *v = scaled;
    }
    if max_out == 0.0 {
        return Err(Error::NumericalInstability {
            detail: "transform output underflowed identically to zero from nonzero input"
                .to_owned(),
        });
    }
    Ok(())
}

/// Post-scale split-complex staging buffers in place by `2^(+exp)` and verify neither overflow
/// nor total underflow occurred (from a nonzero input).
///
/// Must be called on scratch buffers **before** committing to caller outputs so any error
/// leaves caller outputs 100% untouched.
#[inline]
pub(crate) fn postscale_and_check_split(re: &mut [f64], im: &mut [f64], exp: i32) -> Result<()> {
    let mut max_out = 0.0_f64;
    for (vr, vi) in re.iter_mut().zip(im.iter_mut()) {
        let sr = scale_by_pow2_exp(*vr, exp);
        let si = scale_by_pow2_exp(*vi, exp);
        if !sr.is_finite() || !si.is_finite() {
            return Err(Error::NumericalInstability {
                detail: "FFT output magnitude overflows f64::MAX".to_owned(),
            });
        }
        max_out = max_out.max(sr.abs()).max(si.abs());
        *vr = sr;
        *vi = si;
    }
    if max_out == 0.0 {
        return Err(Error::NumericalInstability {
            detail: "transform output underflowed identically to zero from nonzero input"
                .to_owned(),
        });
    }
    Ok(())
}

/// Validate that a slice length matches the expected plan length.
#[inline]
pub(crate) fn check_len(context: &str, expected: usize, actual: usize) -> Result<()> {
    if actual != expected {
        return Err(Error::DimensionMismatch {
            context: context.to_owned(),
            expected,
            actual,
        });
    }
    Ok(())
}

/// Checked addition of two workspace byte budgets, returning `AllocationFailed` on overflow.
#[inline]
pub(crate) fn checked_add_bytes(a: usize, b: usize) -> Result<usize> {
    a.checked_add(b).ok_or(Error::AllocationFailed {
        bytes: usize::MAX,
        align: 64,
    })
}

/// Checked multiplication of a workspace byte budget by a count, returning `AllocationFailed`
/// on overflow.
#[inline]
pub(crate) fn checked_mul_bytes(a: usize, n: usize) -> Result<usize> {
    a.checked_mul(n).ok_or(Error::AllocationFailed {
        bytes: usize::MAX,
        align: 64,
    })
}

#[cfg(test)]
mod tests {
    use linearspan_core::Error;

    use super::{
        HI_SAFE, LO_SAFE, ScaleMode, postscale_and_check_real, postscale_and_check_split,
        prescale_slice, scan_finite_slice_max_abs,
    };

    #[test]
    fn scale_mode_classification_and_subnormal_roundtrip() {
        assert_eq!(ScaleMode::from_max_abs(0.0), ScaleMode::Zero);
        assert_eq!(ScaleMode::from_max_abs(1.0), ScaleMode::Direct);
        assert_eq!(ScaleMode::from_max_abs(LO_SAFE), ScaleMode::Direct);
        assert_eq!(ScaleMode::from_max_abs(HI_SAFE), ScaleMode::Direct);
        assert_eq!(
            ScaleMode::from_max_abs(f64::from_bits(1)),
            ScaleMode::Scaled(-1074)
        );
        assert_eq!(ScaleMode::from_max_abs(1e308), ScaleMode::Scaled(1023));

        let src = [f64::from_bits(1), -f64::from_bits(3), 0.0];
        let mut dst = [0.0; 3];
        prescale_slice(&src, &mut dst, -1074);
        assert_eq!(dst, [1.0, -3.0, 0.0]);
        postscale_and_check_real(&mut dst, -1074).unwrap();
        assert_eq!(dst, src);
    }

    #[test]
    fn fail_closed_overflow_underflow_and_non_finite_index() {
        assert_eq!(
            scan_finite_slice_max_abs("sig", &[1.0, 2.0, f64::NAN, f64::INFINITY]),
            Err(Error::NonFiniteInput {
                name: "sig".to_owned(),
                index: 2,
            })
        );

        let mut big = [4.0, 0.0];
        assert!(matches!(
            postscale_and_check_real(&mut big, 1023),
            Err(Error::NumericalInstability { .. })
        ));

        let mut tiny_re = [0.25, 0.25];
        let mut tiny_im = [0.0, 0.0];
        assert!(matches!(
            postscale_and_check_split(&mut tiny_re, &mut tiny_im, -1074),
            Err(Error::NumericalInstability { .. })
        ));
    }
}
