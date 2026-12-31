//! Fail-closed input validation for slices, matrix dimensions, and finite numeric entries.

#[cfg(all(feature = "simd", target_arch = "aarch64"))]
mod simd_neon;
#[cfg(all(feature = "simd", target_arch = "x86_64"))]
mod simd_x86;

use crate::error::{Error, Result};
use crate::mat::MatRef;

const F64_ABS_MASK: u64 = 0x7FFF_FFFF_FFFF_FFFF;
const F64_INF_BITS: u64 = 0x7FF0_0000_0000_0000;
const F32_ABS_MASK: u32 = 0x7FFF_FFFF;
const F32_INF_BITS: u32 = 0x7F80_0000;

/// Portable 512-byte (`8` cache-line) crossover below which inline branchless integer-bit
/// validation avoids outlined call, capability-probe, and `x86_64` `vzeroupper` overhead.
const SIMD_VALIDATE_F64_MIN: usize = 64;
const SIMD_VALIDATE_F32_MIN: usize = 128;

#[cfg(not(miri))]
const BLOCK_F64: usize = 512;
#[cfg(miri)]
const BLOCK_F64: usize = 64;

#[cfg(not(miri))]
const BLOCK_F32: usize = 1024;
#[cfg(miri)]
const BLOCK_F32: usize = 128;

#[inline(always)]
const fn is_finite_bits_f64(v: f64) -> bool {
    (v.to_bits() & F64_ABS_MASK) < F64_INF_BITS
}

#[inline(always)]
const fn is_finite_bits_f32(v: f32) -> bool {
    (v.to_bits() & F32_ABS_MASK) < F32_INF_BITS
}

#[cold]
#[inline(never)]
fn err_non_finite(name: &str, index: usize) -> Error {
    Error::NonFiniteInput {
        name: name.to_owned(),
        index,
    }
}

#[cold]
#[inline(never)]
fn err_first_non_finite_f64(name: &str, values: &[f64]) -> Error {
    err_non_finite(name, find_non_finite_in_block_f64(values, 0))
}

#[cold]
#[inline(never)]
fn err_first_non_finite_f32(name: &str, values: &[f32]) -> Error {
    err_non_finite(name, find_non_finite_in_block_f32(values, 0))
}

#[inline(always)]
fn find_non_finite_in_block_f64(block: &[f64], base: usize) -> usize {
    for (off, &v) in block.iter().enumerate() {
        if !is_finite_bits_f64(v) {
            return base + off;
        }
    }
    base
}

#[inline(always)]
fn find_non_finite_in_block_f32(block: &[f32], base: usize) -> usize {
    for (off, &v) in block.iter().enumerate() {
        if !is_finite_bits_f32(v) {
            return base + off;
        }
    }
    base
}

#[inline(always)]
fn all_finite_short_f64(values: &[f64]) -> bool {
    values
        .iter()
        .fold(true, |ok, &v| ok & is_finite_bits_f64(v))
}

#[inline(always)]
fn all_finite_short_f32(values: &[f32]) -> bool {
    values
        .iter()
        .fold(true, |ok, &v| ok & is_finite_bits_f32(v))
}

fn first_non_finite_blocked_scalar_f64(values: &[f64]) -> Option<usize> {
    for (b_idx, block) in values.chunks(BLOCK_F64).enumerate() {
        if !all_finite_short_f64(block) {
            return Some(find_non_finite_in_block_f64(block, b_idx * BLOCK_F64));
        }
    }
    None
}

fn first_non_finite_blocked_scalar_f32(values: &[f32]) -> Option<usize> {
    for (b_idx, block) in values.chunks(BLOCK_F32).enumerate() {
        if !all_finite_short_f32(block) {
            return Some(find_non_finite_in_block_f32(block, b_idx * BLOCK_F32));
        }
    }
    None
}

#[inline(never)]
fn first_non_finite_long_f64(values: &[f64]) -> Option<usize> {
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    if let Some(res) = simd_x86::try_first_non_finite_f64(values) {
        return res;
    }
    #[cfg(all(feature = "simd", target_arch = "aarch64"))]
    if let Some(res) = simd_neon::try_first_non_finite_f64(values) {
        return res;
    }
    first_non_finite_blocked_scalar_f64(values)
}

#[inline(never)]
fn first_non_finite_long_f32(values: &[f32]) -> Option<usize> {
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    if let Some(res) = simd_x86::try_first_non_finite_f32(values) {
        return res;
    }
    #[cfg(all(feature = "simd", target_arch = "aarch64"))]
    if let Some(res) = simd_neon::try_first_non_finite_f32(values) {
        return res;
    }
    first_non_finite_blocked_scalar_f32(values)
}

#[inline]
fn first_non_finite_f64(values: &[f64]) -> Option<usize> {
    if values.len() < SIMD_VALIDATE_F64_MIN {
        if all_finite_short_f64(values) {
            None
        } else {
            Some(find_non_finite_in_block_f64(values, 0))
        }
    } else {
        first_non_finite_long_f64(values)
    }
}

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
    if values.len() < SIMD_VALIDATE_F64_MIN {
        if all_finite_short_f64(values) {
            return Ok(());
        }
        return Err(err_first_non_finite_f64(name, values));
    }
    match first_non_finite_long_f64(values) {
        None => Ok(()),
        Some(index) => Err(err_non_finite(name, index)),
    }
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
    if values.len() < SIMD_VALIDATE_F32_MIN {
        if all_finite_short_f32(values) {
            return Ok(());
        }
        return Err(err_first_non_finite_f32(name, values));
    }
    match first_non_finite_long_f32(values) {
        None => Ok(()),
        Some(index) => Err(err_non_finite(name, index)),
    }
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
            if let Some(i) = first_non_finite_f64(&data[start..start + nrows]) {
                return Err(err_non_finite(name, j * nrows + i));
            }
        }
        return Ok(());
    }
    let clean = if let Some(flat) = a.try_as_row_major_slice() {
        first_non_finite_f64(flat).is_none()
    } else if let Some((data, stride)) = a.try_strided_row_major() {
        (0..nrows).all(|i| first_non_finite_f64(&data[i * stride..i * stride + ncols]).is_none())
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
            if !is_finite_bits_f64(a[(i, j)]) {
                return Err(err_non_finite(name, j * nrows + i));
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
        BLOCK_F32, BLOCK_F64, check_slice_shape, first_non_finite_blocked_scalar_f32,
        first_non_finite_blocked_scalar_f64, validate_finite_mat, validate_finite_mat_named,
        validate_finite_slice, validate_finite_slice_f32, validate_finite_slice_f32_named,
        validate_finite_slice_named, validate_non_empty_mat, validate_square_mat,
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

    #[test]
    fn finite_slice_f64_ieee754_edge_values_and_low_bit_snans() {
        let clean_edges = [
            0.0_f64,
            -0.0_f64,
            f64::from_bits(1),
            f64::from_bits(0x8000_0000_0000_0001),
            f64::from_bits(0x000F_FFFF_FFFF_FFFF),
            f64::from_bits(0x800F_FFFF_FFFF_FFFF),
            f64::from_bits(0x0000_0000_FFFF_FFFF),
            f64::from_bits(0x0000_0001_0000_0000),
            f64::MIN_POSITIVE,
            -f64::MIN_POSITIVE,
            1.0_f64,
            -1.0_f64,
            f64::MAX,
            f64::MIN,
        ];
        assert!(validate_finite_slice(&clean_edges).is_ok());

        let long_len = 3 * BLOCK_F64 + 13;
        let mut long_clean: Vec<f64> = (0..long_len)
            .map(|i| clean_edges[i % clean_edges.len()])
            .collect();
        assert!(validate_finite_slice(&long_clean).is_ok());

        let non_finite_patterns = [
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::from_bits(0x7FF8_0000_0000_0000),
            f64::from_bits(0xFFF8_0000_0000_0000),
            f64::from_bits(0xFFFF_FFFF_FFFF_FFFF),
            f64::from_bits(0x7FF0_0000_0000_0001),
            f64::from_bits(0xFFF0_0000_0000_0001),
            f64::from_bits(0x7FF0_0000_FFFF_FFFF),
            f64::from_bits(0xFFF0_0000_FFFF_FFFF),
            f64::from_bits(0x7FF7_FFFF_FFFF_FFFF),
        ];

        for (k, &bad) in non_finite_patterns.iter().enumerate() {
            let mut short = clean_edges;
            let idx = k % short.len();
            short[idx] = bad;
            assert_eq!(
                validate_finite_slice_named("short_f64", &short),
                Err(Error::NonFiniteInput {
                    name: "short_f64".to_owned(),
                    index: idx,
                })
            );

            let long_idx = BLOCK_F64 + k * 11 + 3;
            let saved = long_clean[long_idx];
            long_clean[long_idx] = bad;
            assert_eq!(
                validate_finite_slice_named("long_f64", &long_clean),
                Err(Error::NonFiniteInput {
                    name: "long_f64".to_owned(),
                    index: long_idx,
                })
            );
            long_clean[long_idx] = saved;
        }
    }

    #[test]
    fn finite_slice_f32_ieee754_edge_values_and_low_bit_snans() {
        let clean_edges = [
            0.0_f32,
            -0.0_f32,
            f32::from_bits(1),
            f32::from_bits(0x8000_0001),
            f32::from_bits(0x007F_FFFF),
            f32::from_bits(0x807F_FFFF),
            f32::MIN_POSITIVE,
            -f32::MIN_POSITIVE,
            1.0_f32,
            -1.0_f32,
            f32::MAX,
            f32::MIN,
        ];
        assert!(validate_finite_slice_f32(&clean_edges).is_ok());

        let long_len = 3 * BLOCK_F32 + 21;
        let mut long_clean: Vec<f32> = (0..long_len)
            .map(|i| clean_edges[i % clean_edges.len()])
            .collect();
        assert!(validate_finite_slice_f32(&long_clean).is_ok());

        let non_finite_patterns = [
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::from_bits(0x7FC0_0000),
            f32::from_bits(0xFFC0_0000),
            f32::from_bits(0xFFFF_FFFF),
            f32::from_bits(0x7F80_0001),
            f32::from_bits(0xFF80_0001),
            f32::from_bits(0x7FBF_FFFF),
            f32::from_bits(0xFFBF_FFFF),
        ];

        for (k, &bad) in non_finite_patterns.iter().enumerate() {
            let mut short = clean_edges;
            let idx = k % short.len();
            short[idx] = bad;
            assert_eq!(
                validate_finite_slice_f32_named("short_f32", &short),
                Err(Error::NonFiniteInput {
                    name: "short_f32".to_owned(),
                    index: idx,
                })
            );

            let long_idx = BLOCK_F32 + k * 23 + 5;
            let saved = long_clean[long_idx];
            long_clean[long_idx] = bad;
            assert_eq!(
                validate_finite_slice_f32_named("long_f32", &long_clean),
                Err(Error::NonFiniteInput {
                    name: "long_f32".to_owned(),
                    index: long_idx,
                })
            );
            long_clean[long_idx] = saved;
        }
    }

    #[test]
    fn finite_slice_f64_lengths_lanes_unaligned_and_block_edges() {
        let bad_cycle = [
            f64::from_bits(0x7FF0_0000_0000_0001),
            f64::from_bits(0xFFF0_0000_0000_0001),
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::NAN,
        ];
        #[cfg(miri)]
        const LENGTHS: &[usize] = &[
            0, 1, 2, 3, 4, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129, 191, 192,
            193, 255, 256, 257, 259,
        ];
        #[cfg(not(miri))]
        const LENGTHS: &[usize] = &[
            0, 1, 2, 3, 4, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129, 191, 192,
            193, 255, 256, 257, 259, 511, 512, 513, 1023, 1024, 1025, 2047, 2048, 2049, 4095, 4096,
            4097,
        ];

        let max_len = LENGTHS.iter().copied().max().unwrap();
        let mut buf = vec![1.5_f64; max_len + 16];

        for align_off in 0..16 {
            let sub_len = (2 * BLOCK_F64 + 17).min(max_len);
            let s = &mut buf[align_off..align_off + sub_len];
            assert!(validate_finite_slice(s).is_ok());
            for pos in [
                0,
                align_off % sub_len,
                BLOCK_F64 - 1,
                BLOCK_F64,
                sub_len - 1,
            ] {
                s[pos] = bad_cycle[align_off % bad_cycle.len()];
                assert_eq!(
                    validate_finite_slice(s),
                    Err(Error::NonFiniteInput {
                        name: "values".to_owned(),
                        index: pos,
                    })
                );
                assert_eq!(first_non_finite_blocked_scalar_f64(s), Some(pos));
                s[pos] = 1.5_f64;
            }
        }

        for &len in LENGTHS {
            let align_off = len % 16;
            let s = &mut buf[align_off..align_off + len];
            assert!(validate_finite_slice(s).is_ok());
            assert_eq!(first_non_finite_blocked_scalar_f64(s), None);
            if len == 0 {
                continue;
            }

            let lane_cap = if len == 193 { 64 } else { 16 };
            let mut offsets: Vec<usize> = (0..len.min(lane_cap)).collect();
            offsets.push(len / 2);
            offsets.push(len - 1);
            for edge in [BLOCK_F64 - 1, BLOCK_F64, BLOCK_F64 + 1] {
                if edge < len {
                    offsets.push(edge);
                }
            }
            for &pos in &offsets {
                s[pos] = bad_cycle[(pos + len) % bad_cycle.len()];
                assert_eq!(
                    validate_finite_slice(s),
                    Err(Error::NonFiniteInput {
                        name: "values".to_owned(),
                        index: pos,
                    })
                );
                assert_eq!(first_non_finite_blocked_scalar_f64(s), Some(pos));
                s[pos] = 1.5_f64;
            }
        }
    }

    #[test]
    fn finite_slice_f32_lengths_lanes_unaligned_and_block_edges() {
        let bad_cycle = [
            f32::from_bits(0x7F80_0001),
            f32::from_bits(0xFF80_0001),
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NAN,
        ];
        #[cfg(miri)]
        const LENGTHS: &[usize] = &[
            0, 1, 2, 3, 4, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129, 191, 192,
            193, 255, 256, 257, 259,
        ];
        #[cfg(not(miri))]
        const LENGTHS: &[usize] = &[
            0, 1, 2, 3, 4, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129, 191, 192,
            193, 255, 256, 257, 259, 511, 512, 513, 1023, 1024, 1025, 2047, 2048, 2049, 4095, 4096,
            4097,
        ];

        let max_len = LENGTHS.iter().copied().max().unwrap();
        let mut buf = vec![-2.25_f32; max_len + 16];

        for align_off in 0..16 {
            let sub_len = (2 * BLOCK_F32 + 19).min(max_len);
            let s = &mut buf[align_off..align_off + sub_len];
            assert!(validate_finite_slice_f32(s).is_ok());
            for pos in [
                0,
                align_off % sub_len,
                BLOCK_F32 - 1,
                BLOCK_F32,
                sub_len - 1,
            ] {
                s[pos] = bad_cycle[align_off % bad_cycle.len()];
                assert_eq!(
                    validate_finite_slice_f32(s),
                    Err(Error::NonFiniteInput {
                        name: "values".to_owned(),
                        index: pos,
                    })
                );
                assert_eq!(first_non_finite_blocked_scalar_f32(s), Some(pos));
                s[pos] = -2.25_f32;
            }
        }

        for &len in LENGTHS {
            let align_off = len % 16;
            let s = &mut buf[align_off..align_off + len];
            assert!(validate_finite_slice_f32(s).is_ok());
            assert_eq!(first_non_finite_blocked_scalar_f32(s), None);
            if len == 0 {
                continue;
            }

            let lane_cap = if len == 257 { 64 } else { 16 };
            let mut offsets: Vec<usize> = (0..len.min(lane_cap)).collect();
            offsets.push(len / 2);
            offsets.push(len - 1);
            for edge in [BLOCK_F32 - 1, BLOCK_F32, BLOCK_F32 + 1] {
                if edge < len {
                    offsets.push(edge);
                }
            }
            for &pos in &offsets {
                s[pos] = bad_cycle[(pos + len) % bad_cycle.len()];
                assert_eq!(
                    validate_finite_slice_f32(s),
                    Err(Error::NonFiniteInput {
                        name: "values".to_owned(),
                        index: pos,
                    })
                );
                assert_eq!(first_non_finite_blocked_scalar_f32(s), Some(pos));
                s[pos] = -2.25_f32;
            }
        }
    }

    #[test]
    fn finite_slice_multi_hit_preserves_earliest_index() {
        let len64 = 2 * BLOCK_F64 + 19;
        let mut v64 = vec![0.5_f64; len64];
        let pairs64 = [
            (0, 1),
            (3, 10),
            (2, 27),
            (27, 34),
            (19, len64 - 1),
            (BLOCK_F64 - 3, BLOCK_F64 - 1),
            (BLOCK_F64 - 5, BLOCK_F64 + 5),
            (7, 7 + BLOCK_F64),
        ];
        for (a, b) in pairs64 {
            v64[a] = f64::from_bits(0x7FF0_0000_0000_0001);
            v64[b] = f64::NEG_INFINITY;
            assert_eq!(
                validate_finite_slice_named("multi_f64", &v64),
                Err(Error::NonFiniteInput {
                    name: "multi_f64".to_owned(),
                    index: a,
                })
            );
            v64[a] = 0.5_f64;
            v64[b] = 0.5_f64;
        }

        let len32 = 2 * BLOCK_F32 + 23;
        let mut v32 = vec![0.5_f32; len32];
        let pairs32 = [
            (0, 1),
            (5, 12),
            (4, 53),
            (53, 66),
            (31, len32 - 1),
            (BLOCK_F32 - 3, BLOCK_F32 - 1),
            (BLOCK_F32 - 5, BLOCK_F32 + 5),
            (9, 9 + BLOCK_F32),
        ];
        for (a, b) in pairs32 {
            v32[a] = f32::from_bits(0x7F80_0001);
            v32[b] = f32::INFINITY;
            assert_eq!(
                validate_finite_slice_f32_named("multi_f32", &v32),
                Err(Error::NonFiniteInput {
                    name: "multi_f32".to_owned(),
                    index: a,
                })
            );
            v32[a] = 0.5_f32;
            v32[b] = 0.5_f32;
        }
    }

    #[test]
    fn finite_mat_simd_large_layouts_and_strided_padding() {
        let snan = f64::from_bits(0x7FF0_0000_0000_0001);
        let clean_vals = [0.0_f64, -0.0_f64, f64::from_bits(1), f64::MAX, -42.0_f64];

        for &(nrows, ncols) in &[(131_usize, 17_usize), (17_usize, 131_usize)] {
            let mut col_data = vec![0.0_f64; nrows * ncols];
            let mut row_data = vec![0.0_f64; nrows * ncols];
            for j in 0..ncols {
                for i in 0..nrows {
                    let v = clean_vals[(i * 7 + j * 13) % clean_vals.len()];
                    col_data[j * nrows + i] = v;
                    row_data[i * ncols + j] = v;
                }
            }
            let col_clean = MatRef::from_col_major_slice(&col_data, nrows, ncols).unwrap();
            let row_clean = MatRef::from_row_major_slice(&row_data, nrows, ncols).unwrap();
            assert!(validate_finite_mat(col_clean).is_ok());
            assert!(validate_finite_mat(row_clean).is_ok());

            // (r1, c1) precedes (r2, c2) in row-major memory (r1 < r2, c1 > c2), while
            // (r2, c2) precedes (r1, c1) in canonical column-major order.
            let (r1, c1) = (2, ncols - 2);
            let (r2, c2) = (nrows - 3, 3);
            let expected_index = c2 * nrows + r2;
            assert!(expected_index < c1 * nrows + r1);

            col_data[c1 * nrows + r1] = f64::INFINITY;
            col_data[c2 * nrows + r2] = snan;
            row_data[r1 * ncols + c1] = f64::INFINITY;
            row_data[r2 * ncols + c2] = snan;

            let col_dirty = MatRef::from_col_major_slice(&col_data, nrows, ncols).unwrap();
            let row_dirty = MatRef::from_row_major_slice(&row_data, nrows, ncols).unwrap();
            assert_eq!(
                validate_finite_mat_named("a", col_dirty),
                Err(Error::NonFiniteInput {
                    name: "a".to_owned(),
                    index: expected_index,
                })
            );
            assert_eq!(
                validate_finite_mat_named("a", row_dirty),
                Err(Error::NonFiniteInput {
                    name: "a".to_owned(),
                    index: expected_index,
                })
            );
        }

        // Strided column-major with sNaN in inactive padding must pass, and active sNaN must
        // report canonical column-major index `j * nrows + i`.
        let (nrows_c, ncols_c) = (131_usize, 5_usize);
        let col_stride = nrows_c + 5;
        let mut strided_col = vec![snan; ncols_c * col_stride];
        for j in 0..ncols_c {
            for i in 0..nrows_c {
                strided_col[j * col_stride + i] = clean_vals[(i + j) % clean_vals.len()];
            }
        }
        let view_col =
            MatRef::from_strided_slice(&strided_col, nrows_c, ncols_c, 1, col_stride).unwrap();
        assert!(validate_finite_mat(view_col).is_ok());

        let (bad_r, bad_c) = (129, 3);
        strided_col[bad_c * col_stride + bad_r] = snan;
        let view_col_bad =
            MatRef::from_strided_slice(&strided_col, nrows_c, ncols_c, 1, col_stride).unwrap();
        assert_eq!(
            validate_finite_mat_named("scol", view_col_bad),
            Err(Error::NonFiniteInput {
                name: "scol".to_owned(),
                index: bad_c * nrows_c + bad_r,
            })
        );

        // Strided row-major with sNaN in inactive padding must pass, and active sNaN must
        // report canonical column-major index `j * nrows + i`.
        let (nrows_r, ncols_r) = (5_usize, 131_usize);
        let row_stride = ncols_r + 5;
        let mut strided_row = vec![snan; nrows_r * row_stride];
        for i in 0..nrows_r {
            for j in 0..ncols_r {
                strided_row[i * row_stride + j] = clean_vals[(i + j) % clean_vals.len()];
            }
        }
        let view_row =
            MatRef::from_strided_slice(&strided_row, nrows_r, ncols_r, row_stride, 1).unwrap();
        assert!(validate_finite_mat(view_row).is_ok());

        let (bad_r2, bad_c2) = (4, 129);
        strided_row[bad_r2 * row_stride + bad_c2] = snan;
        let view_row_bad =
            MatRef::from_strided_slice(&strided_row, nrows_r, ncols_r, row_stride, 1).unwrap();
        assert_eq!(
            validate_finite_mat_named("srow", view_row_bad),
            Err(Error::NonFiniteInput {
                name: "srow".to_owned(),
                index: bad_c2 * nrows_r + bad_r2,
            })
        );
    }
}
