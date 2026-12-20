//! Fail-closed input validation for slices, matrix dimensions, and finite numeric entries.

use crate::error::{Error, Result};
use crate::mat::MatRef;

/// Validate that every element in `values` is finite (`!is_nan() && !is_infinite()`).
///
/// # Errors
///
/// Returns [`Error::NonFiniteInput`] at the earliest zero-based offending index.
#[inline]
pub fn validate_finite_slice(values: &[f64]) -> Result<()> {
    validate_finite_slice_named("values", values)
}

/// Validate that every element in `values` is finite, tagging any diagnostic with `name`.
///
/// # Errors
///
/// Returns [`Error::NonFiniteInput`] at the earliest zero-based offending index.
#[inline]
pub fn validate_finite_slice_named(name: &str, values: &[f64]) -> Result<()> {
    // Keep the common clean scan vectorizable. A second pass on error
    // preserves the precise index, including distinct NaN payloads.
    if all_finite(values) {
        return Ok(());
    }
    for (index, &val) in values.iter().enumerate() {
        if !val.is_finite() {
            return Err(Error::NonFiniteInput {
                name: name.to_owned(),
                index,
            });
        }
    }
    Ok(())
}

#[inline]
fn all_finite(values: &[f64]) -> bool {
    values.iter().fold(true, |ok, x| ok & x.is_finite())
}

/// Validate that every `f32` element in `values` is finite (`!is_nan() && !is_infinite()`).
///
/// # Errors
///
/// Returns [`Error::NonFiniteInput`] at the earliest zero-based offending index.
#[inline]
pub fn validate_finite_slice_f32(values: &[f32]) -> Result<()> {
    validate_finite_slice_f32_named("values", values)
}

/// Validate that every `f32` element in `values` is finite, tagging any diagnostic with `name`.
///
/// # Errors
///
/// Returns [`Error::NonFiniteInput`] at the earliest zero-based offending index.
#[inline]
pub fn validate_finite_slice_f32_named(name: &str, values: &[f32]) -> Result<()> {
    if all_finite_f32(values) {
        return Ok(());
    }
    for (index, &val) in values.iter().enumerate() {
        if !val.is_finite() {
            return Err(Error::NonFiniteInput {
                name: name.to_owned(),
                index,
            });
        }
    }
    Ok(())
}

#[inline]
fn all_finite_f32(values: &[f32]) -> bool {
    values.iter().fold(true, |ok, x| ok & x.is_finite())
}

/// Validate that every element of matrix `a` is finite (`!is_nan() && !is_infinite()`).
///
/// Reports the deterministic earliest zero-based **column-major** linear offset
/// `col * nrows + row`, independent of `a`'s physical memory layout or strides.
///
/// # Errors
///
/// Returns [`Error::InvalidInput`] if the logical element count overflows and
/// [`Error::NonFiniteInput`] at the earliest column-major offending index.
#[inline]
pub fn validate_finite_mat(a: MatRef<'_, f64>) -> Result<()> {
    validate_finite_mat_named("matrix", a)
}

/// Validate that every element of matrix `a` is finite, tagging any diagnostic with `name`.
///
/// Uses a fast contiguous unit-stride scan whenever `a` is flat column-major or row-major,
/// falling back on error to canonical column-major order so the reported linear offset
/// `col * nrows + row` is strictly deterministic across all layouts.
///
/// # Errors
///
/// Returns [`Error::InvalidInput`] if the logical element count overflows and
/// [`Error::NonFiniteInput`] at the earliest column-major offending index.
pub fn validate_finite_mat_named(name: &str, a: MatRef<'_, f64>) -> Result<()> {
    if a.is_empty() {
        return Ok(());
    }
    let (nrows, ncols) = a.shape();
    nrows
        .checked_mul(ncols)
        .ok_or_else(|| Error::InvalidInput {
            detail: "matrix element count overflows usize".to_owned(),
        })?;
    if let Some(col_slice) = a.try_as_col_major_slice() {
        return validate_finite_slice_named(name, col_slice);
    }
    if let Some((data, stride)) = a.try_strided_col_major() {
        for j in 0..ncols {
            let start = j * stride;
            validate_finite_slice_named(name, &data[start..start + nrows]).map_err(|error| {
                match error {
                    Error::NonFiniteInput { name, index } => Error::NonFiniteInput {
                        name,
                        index: j * nrows + index,
                    },
                    other => other,
                }
            })?;
        }
        return Ok(());
    }
    let clean = if let Some(flat) = a.try_as_row_major_slice() {
        all_finite(flat)
    } else if let Some((data, stride)) = a.try_strided_row_major() {
        (0..nrows).all(|i| all_finite(&data[i * stride..i * stride + ncols]))
    } else {
        false
    };
    if clean {
        return Ok(());
    }
    // A zero stride broadcasts a single row or column. Its first
    // occurrence determines the canonical offset of any error.
    let cols = if a.col_stride() == 0 { 1 } else { ncols };
    let rows = if a.row_stride() == 0 { 1 } else { nrows };
    for j in 0..cols {
        for i in 0..rows {
            if !a[(i, j)].is_finite() {
                return Err(Error::NonFiniteInput {
                    name: name.to_owned(),
                    index: j * nrows + i,
                });
            }
        }
    }
    Ok(())
}

/// Validate that matrix `a` has at least one row and at least one column.
///
/// # Errors
///
/// Returns [`Error::InvalidInput`] if `a.nrows() == 0 || a.ncols() == 0`.
#[inline]
pub fn validate_non_empty_mat(a: MatRef<'_, f64>) -> Result<()> {
    if a.is_empty() {
        return Err(Error::InvalidInput {
            detail: format!("matrix must be non-empty, got {}x{}", a.nrows(), a.ncols()),
        });
    }
    Ok(())
}

/// Validate that matrix `a` is square (`a.nrows() == a.ncols()`) and return its dimension `n`.
///
/// Call [`validate_non_empty_mat`] as well when `0x0` matrices must be rejected.
///
/// # Errors
///
/// Returns [`Error::DimensionMismatch`] if `a.nrows() != a.ncols()`.
#[inline]
pub fn validate_square_mat(a: MatRef<'_, f64>) -> Result<usize> {
    if a.nrows() != a.ncols() {
        return Err(Error::DimensionMismatch {
            context: "square matrix".to_owned(),
            expected: a.nrows(),
            actual: a.ncols(),
        });
    }
    Ok(a.nrows())
}

/// Validate that `nrows * ncols` does not overflow `usize` and equals `len`, returning the
/// checked element count `nrows * ncols`.
///
/// # Errors
///
/// Returns [`Error::InvalidInput`] if `nrows * ncols` overflows `usize`, or
/// [`Error::DimensionMismatch`] if `len != nrows * ncols`.
#[inline]
pub fn check_slice_shape(len: usize, nrows: usize, ncols: usize) -> Result<usize> {
    let expected = nrows
        .checked_mul(ncols)
        .ok_or_else(|| Error::InvalidInput {
            detail: format!("matrix dimensions ({nrows} x {ncols}) overflow usize"),
        })?;
    if len != expected {
        return Err(Error::DimensionMismatch {
            context: "matrix slice shape".to_owned(),
            expected,
            actual: len,
        });
    }
    Ok(expected)
}

#[cfg(test)]
mod tests {
    use super::{
        check_slice_shape, validate_finite_mat, validate_finite_mat_named, validate_finite_slice,
        validate_finite_slice_f32, validate_finite_slice_f32_named, validate_finite_slice_named,
        validate_non_empty_mat, validate_square_mat,
    };
    use crate::{Error, MatRef};

    #[test]
    fn finite_slice_validation_reports_earliest_index() {
        assert!(validate_finite_slice(&[]).is_ok());
        assert!(validate_finite_slice(&[0.0, -0.0, f64::MAX, f64::from_bits(1)]).is_ok());
        assert_eq!(
            validate_finite_slice(&[1.0, f64::NAN, f64::INFINITY]),
            Err(Error::NonFiniteInput {
                name: "values".to_owned(),
                index: 1,
            })
        );
        assert_eq!(
            validate_finite_slice_named("weights", &[1.0, 2.0, f64::NEG_INFINITY]),
            Err(Error::NonFiniteInput {
                name: "weights".to_owned(),
                index: 2,
            })
        );
    }

    #[test]
    fn finite_slice_f32_validation_reports_earliest_index() {
        assert!(validate_finite_slice_f32(&[]).is_ok());
        assert!(
            validate_finite_slice_f32(&[0.0_f32, -0.0_f32, f32::MAX, f32::MIN, f32::from_bits(1),])
                .is_ok()
        );
        assert_eq!(
            validate_finite_slice_f32(&[1.0_f32, f32::NAN, f32::INFINITY]),
            Err(Error::NonFiniteInput {
                name: "values".to_owned(),
                index: 1,
            })
        );
        assert_eq!(
            validate_finite_slice_f32_named("weights", &[1.0_f32, 2.0, f32::INFINITY, f32::NAN]),
            Err(Error::NonFiniteInput {
                name: "weights".to_owned(),
                index: 2,
            })
        );
        assert_eq!(
            validate_finite_slice_f32_named("scores", &[f32::NEG_INFINITY, 0.0]),
            Err(Error::NonFiniteInput {
                name: "scores".to_owned(),
                index: 0,
            })
        );
    }

    #[test]
    fn finite_mat_validation_is_layout_invariant_column_major_offset() {
        // Matrix:
        // [ 1.0,  NaN ]
        // [ Inf,  4.0 ]
        // Column-major offsets: (0,0)->0, (1,0)->1 (Inf), (0,1)->2 (NaN), (1,1)->3.
        // Earliest column-major offending index is ALWAYS 1, regardless of layout!
        let col_data = [1.0, f64::INFINITY, f64::NAN, 4.0];
        let row_data = [1.0, f64::NAN, f64::INFINITY, 4.0];
        let col_view = MatRef::from_col_major_slice(&col_data, 2, 2).unwrap();
        let row_view = MatRef::from_row_major_slice(&row_data, 2, 2).unwrap();

        assert_eq!(
            validate_finite_mat(col_view),
            Err(Error::NonFiniteInput {
                name: "matrix".to_owned(),
                index: 1,
            })
        );
        assert_eq!(
            validate_finite_mat(row_view),
            Err(Error::NonFiniteInput {
                name: "matrix".to_owned(),
                index: 1,
            })
        );
        assert_eq!(
            validate_finite_mat_named("x", row_view),
            Err(Error::NonFiniteInput {
                name: "x".to_owned(),
                index: 1,
            })
        );

        let clean = MatRef::from_row_major_slice(&[1.0, 2.0, 3.0, 4.0], 2, 2).unwrap();
        assert!(validate_finite_mat(clean).is_ok());
        let empty = MatRef::<f64>::from_col_major_slice(&[], 0, 3).unwrap();
        assert!(validate_finite_mat(empty).is_ok());
    }

    #[test]
    fn finite_validation_skips_padding_and_checks_broadcast_offsets() {
        let data = [1., 2., f64::NAN, 3., 4.];
        for strides in [(1, 3), (3, 1)] {
            let a = MatRef::from_strided_slice(&data, 2, 2, strides.0, strides.1).unwrap();
            validate_finite_mat(a).unwrap();
            let mut bad = data;
            bad[3] = f64::NEG_INFINITY;
            bad[1] = f64::NAN;
            let a = MatRef::from_strided_slice(&bad, 2, 2, strides.0, strides.1).unwrap();
            assert!(matches!(
                validate_finite_mat(a),
                Err(Error::NonFiniteInput { index: 1, .. })
            ));
        }
        let a = MatRef::from_strided_slice(&[2.0], usize::MAX, 2, 0, 0).unwrap();
        assert!(matches!(
            validate_finite_mat(a),
            Err(Error::InvalidInput { .. })
        ));
        let b = MatRef::from_strided_slice(&[1., f64::INFINITY], 37, 2, 0, 1).unwrap();
        assert!(matches!(
            validate_finite_mat(b),
            Err(Error::NonFiniteInput { index: 37, .. })
        ));
    }

    #[test]
    fn non_empty_square_and_shape_checks_fail_closed() {
        let empty_r = MatRef::<f64>::from_col_major_slice(&[], 0, 2).unwrap();
        let empty_c = MatRef::<f64>::from_col_major_slice(&[], 2, 0).unwrap();
        assert!(matches!(
            validate_non_empty_mat(empty_r),
            Err(Error::InvalidInput { .. })
        ));
        assert!(matches!(
            validate_non_empty_mat(empty_c),
            Err(Error::InvalidInput { .. })
        ));

        let rect_data = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let rect = MatRef::from_col_major_slice(&rect_data, 2, 3).unwrap();
        assert!(validate_non_empty_mat(rect).is_ok());
        assert_eq!(
            validate_square_mat(rect),
            Err(Error::DimensionMismatch {
                context: "square matrix".to_owned(),
                expected: 2,
                actual: 3,
            })
        );

        let sq_data = [1.0, 2.0, 3.0, 4.0];
        let sq = MatRef::from_col_major_slice(&sq_data, 2, 2).unwrap();
        assert_eq!(validate_square_mat(sq).unwrap(), 2);

        let empty_sq = MatRef::<f64>::from_col_major_slice(&[], 0, 0).unwrap();
        assert_eq!(validate_square_mat(empty_sq).unwrap(), 0);

        assert_eq!(check_slice_shape(6, 2, 3).unwrap(), 6);
        assert_eq!(check_slice_shape(0, 0, usize::MAX).unwrap(), 0);
        assert!(matches!(
            check_slice_shape(5, 2, 3),
            Err(Error::DimensionMismatch {
                expected: 6,
                actual: 5,
                ..
            })
        ));
        assert!(matches!(
            check_slice_shape(0, usize::MAX, 2),
            Err(Error::InvalidInput { .. })
        ));
    }
}
