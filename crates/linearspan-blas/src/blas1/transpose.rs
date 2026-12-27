//! L1d-conflict-free bidirectional blocked tile transpose kernels.

use linearspan_core::{Error, Float, MatMut, MatRef, Result};

/// Row strip height for blocked column-to-row tile transpose so active destination rows and
/// 4-column source strips stay resident in L1d.
#[cfg(not(miri))]
const TRANSPOSE_ROW_TILE: usize = 64;
#[cfg(miri)]
const TRANSPOSE_ROW_TILE: usize = 16;

/// Compute an L1d-conflict-free row stride for a row-major transpose tile of width `ncols`.
///
/// Multiples of 8 (`>= 8`) are padded by `+1` element (`64 -> 65`) so consecutive rows spread
/// across L1d sets and avoid 4 KiB store-forwarding aliasing during column-to-row tile
/// transposes.
#[inline]
#[must_use]
pub const fn l1d_tile_row_stride(ncols: usize) -> usize {
    if ncols >= 8 && (ncols & 7) == 0 {
        ncols + 1
    } else {
        ncols
    }
}

#[inline]
fn check_tile_shape(
    (src_rows, src_cols): (usize, usize),
    (dst_rows, dst_cols): (usize, usize),
    context: &str,
) -> Result<()> {
    if src_rows != dst_rows {
        return Err(Error::DimensionMismatch {
            context: format!("{context} nrows"),
            expected: src_rows,
            actual: dst_rows,
        });
    }
    if src_cols != dst_cols {
        return Err(Error::DimensionMismatch {
            context: format!("{context} ncols"),
            expected: src_cols,
            actual: dst_cols,
        });
    }
    Ok(())
}

/// Shared blocked 4-column tile layout-transpose engine copying `dst[(r, c)] = convert(src[(r, c)])`.
fn transpose_tile_col_to_row_impl<T: Float, U: Float>(
    src: MatRef<'_, T>,
    mut dst: MatMut<'_, U>,
    context: &str,
    convert: impl Fn(T) -> U + Copy,
) -> Result<()> {
    check_tile_shape(src.shape(), dst.shape(), context)?;
    let nrows = src.nrows();
    let ncols = src.ncols();
    if nrows == 0 || ncols == 0 {
        return Ok(());
    }

    if let Some((src_data, ld)) = src.try_strided_col_major()
        && dst.is_row_major()
    {
        if let Some(res) = crate::simd::try_transpose_col_to_row_simd(
            src_data, ld, nrows, ncols, &mut dst, convert,
        ) {
            return res;
        }
        // A tile borrows four output rows once. No inter-row padding is writable.
        let end = nrows / 4 * 4;
        // Limit each pass to 128 source columns, so successive row tiles
        // reuse cache lines even for very wide matrices.
        for start in (0..ncols).step_by(128) {
            let ncols = (ncols - start).min(128);
            let src_data = &src_data[start * ld..];
            for r in (0..end).step_by(4) {
                let Some(rows) = dst.row_slices_4_mut(r, start, ncols) else {
                    return Err(Error::InvalidInput {
                        detail: "invalid tile row span".into(),
                    });
                };
                let d = rows.map(|row| row.as_chunks_mut::<4>());
                let body = ncols / 4 * 4;
                for c in (0..body).step_by(4) {
                    let base = r + c * ld;
                    let x0 = &src_data[base..base + 4];
                    let x1 = &src_data[base + ld..base + ld + 4];
                    let x2 = &src_data[base + 2 * ld..base + 2 * ld + 4];
                    let x3 = &src_data[base + 3 * ld..base + 3 * ld + 4];
                    for j in 0..4 {
                        d[j].0[c / 4] = [
                            convert(x0[j]),
                            convert(x1[j]),
                            convert(x2[j]),
                            convert(x3[j]),
                        ];
                    }
                }
                for (t, c) in (body..ncols).enumerate() {
                    let base = r + c * ld;
                    for j in 0..4 {
                        d[j].1[t] = convert(src_data[base + j]);
                    }
                }
            }
        }
        for r in end..nrows {
            for c in 0..ncols {
                dst[(r, c)] = convert(src_data[r + ld * c]);
            }
        }
        return Ok(());
    }

    // Cache-blocked general strided fallback (handles non-unit-stride or already-row-major views).
    let mut r0 = 0_usize;
    while r0 < nrows {
        let r_end = (r0 + TRANSPOSE_ROW_TILE).min(nrows);
        let mut c0 = 0_usize;
        while c0 < ncols {
            let c_end = (c0 + 8).min(ncols);
            for r in r0..r_end {
                for c in c0..c_end {
                    dst[(r, c)] = convert(src[(r, c)]);
                }
            }
            c0 = c_end;
        }
        r0 = r_end;
    }
    Ok(())
}

/// Convert a `(nrows, ncols)` column-major tile `src` into row-major layout in `dst`
/// (`dst[(r, c)] = src[(r, c)]`) using L1d-friendly 4-column blocked strips.
///
/// Works for both `f32` and `f64`, zero-copy strided column-major subviews (such as
/// `src.subrows(row_start, tile_rows)`), and L1d-conflict-free padded row-major destination
/// views constructed with [`l1d_tile_row_stride`]. Performs zero heap allocations.
///
/// # Errors
///
/// Returns [`Error::DimensionMismatch`] if `src.shape() != dst.shape()`.
pub fn transpose_tile_col_to_row<T: Float>(src: MatRef<'_, T>, dst: MatMut<'_, T>) -> Result<()> {
    transpose_tile_col_to_row_impl(src, dst, "transpose_tile_col_to_row", |v| v)
}

/// Convert a `(nrows, ncols)` column-major tile `src` of `f32` or `f64` into a row-major `f64`
/// tile `dst` (`dst[(r, c)] = src[(r, c)].to_f64()`) in a single fused L1d-friendly 4-column
/// blocked pass.
///
/// Designed for zero-allocation stack/workspace row-tile staging (using
/// [`l1d_tile_row_stride`] on `dst` to prevent L1d set conflicts on multiples of 8).
/// Performs zero heap allocations.
///
/// # Errors
///
/// Returns [`Error::DimensionMismatch`] if `src.shape() != dst.shape()`.
pub fn transpose_tile_col_to_row_widening<T: Float>(
    src: MatRef<'_, T>,
    dst: MatMut<'_, f64>,
) -> Result<()> {
    transpose_tile_col_to_row_impl(
        src,
        dst,
        "transpose_tile_col_to_row_widening",
        Float::to_f64,
    )
}

/// Convert a `(nrows, ncols)` row-major tile `src` into column-major layout in `dst`
/// (`dst[(r, c)] = src[(r, c)]`) using L1d-friendly 4-row by 4-column blocked strips.
///
/// Works for both `f32` and `f64`, zero-copy strided row-major subviews, and L1d-padded
/// column-major destination views without modifying inter-column or inter-row padding.
/// Performs zero heap allocations.
///
/// # Errors
///
/// Returns [`Error::DimensionMismatch`] if `src.shape() != dst.shape()`.
pub fn transpose_tile_row_to_col<T: Float>(src: MatRef<'_, T>, dst: MatMut<'_, T>) -> Result<()> {
    check_tile_shape(src.shape(), dst.shape(), "transpose_tile_row_to_col")?;
    transpose_tile_col_to_row_impl(
        src.transpose(),
        dst.transpose_mut(),
        "transpose_tile_row_to_col",
        |v| v,
    )
}

/// Convert a `(nrows, ncols)` row-major tile `src` of `f32` or `f64` into a column-major `f64`
/// tile `dst` (`dst[(r, c)] = src[(r, c)].to_f64()`) in a single fused L1d-friendly blocked pass.
///
/// Designed for zero-allocation stack/workspace column-tile staging without modifying padding
/// outside the active span. Performs zero heap allocations.
///
/// # Errors
///
/// Returns [`Error::DimensionMismatch`] if `src.shape() != dst.shape()`.
pub fn transpose_tile_row_to_col_widening<T: Float>(
    src: MatRef<'_, T>,
    dst: MatMut<'_, f64>,
) -> Result<()> {
    check_tile_shape(
        src.shape(),
        dst.shape(),
        "transpose_tile_row_to_col_widening",
    )?;
    transpose_tile_col_to_row_impl(
        src.transpose(),
        dst.transpose_mut(),
        "transpose_tile_row_to_col_widening",
        Float::to_f64,
    )
}

#[cfg(test)]
mod tests {
    use linearspan_core::{Error, Mat, MatMut, MatRef};

    use super::{
        l1d_tile_row_stride, transpose_tile_col_to_row, transpose_tile_col_to_row_widening,
        transpose_tile_row_to_col, transpose_tile_row_to_col_widening,
    };

    #[test]
    fn padded_tile_respects_exact_storage_spans_at_block_edges() {
        let shapes: &[(usize, usize)] = if cfg!(miri) {
            &[(4, 5), (5, 1), (7, 129)]
        } else {
            &[
                (1, 1),
                (2, 7),
                (4, 4),
                (4, 5),
                (5, 1),
                (63, 127),
                (64, 128),
                (65, 129),
                (67, 261),
            ]
        };
        for &(m, n) in shapes {
            let (ld, stride) = (m + 5, n + 3);
            let src_len = (n - 1) * ld + m;
            let dst_len = (m - 1) * stride + n;
            let mut input = vec![f32::NAN; src_len + 1];
            let mut output = vec![77.0; dst_len + 2];
            let mut expected = output.clone();
            for r in 0..m {
                for c in 0..n {
                    let x = match (r * n + c) % 29 {
                        0 => -0.0,
                        1 => f32::from_bits(0x7fc0_0123),
                        2 => f32::from_bits(1),
                        3 => f32::NEG_INFINITY,
                        4 => f32::INFINITY,
                        _ => (r * n + c) as f32,
                    };
                    input[1 + r + c * ld] = x;
                    expected[1 + r * stride + c] = f64::from(x);
                }
            }
            let src = MatRef::from_strided_slice(&input[1..], m, n, 1, ld).unwrap();
            let dst =
                MatMut::from_strided_slice_mut(&mut output[1..=dst_len], m, n, stride, 1).unwrap();
            transpose_tile_col_to_row_widening(src, dst).unwrap();
            // A floating-point cast may canonicalize a NaN. Copies of
            // the same width must preserve every payload and sign bit.
            for (got, want) in output.iter().zip(expected) {
                assert!(got.to_bits() == want.to_bits() || (got.is_nan() && want.is_nan()));
            }
            let mut copy = vec![77.0_f32; dst_len + 2];
            let dst =
                MatMut::from_strided_slice_mut(&mut copy[1..=dst_len], m, n, stride, 1).unwrap();
            transpose_tile_col_to_row(src, dst).unwrap();
            for (pos, got) in copy.iter().enumerate() {
                let index = pos.saturating_sub(1);
                let (r, c) = (index / stride, index % stride);
                let want = if pos > 0 && r < m && c < n {
                    input[1 + r + c * ld]
                } else {
                    77.0
                };
                assert_eq!(got.to_bits(), want.to_bits());
            }
        }
    }

    #[test]
    fn transpose_tile_col_to_row_handles_f32_f64_padded_strides_and_subrows() {
        assert_eq!(l1d_tile_row_stride(0), 0);
        assert_eq!(l1d_tile_row_stride(7), 7);
        assert_eq!(l1d_tile_row_stride(8), 9);
        assert_eq!(l1d_tile_row_stride(15), 15);
        assert_eq!(l1d_tile_row_stride(64), 65);

        // Strided subrows slice of a larger column-major f32 matrix -> padded row-major f64 tile
        // and same-type f32 tile.
        let full_rows = 80;
        for ncols in [1, 3, 4, 7, 8, 13, 16] {
            let full_f32 = Mat::<f32>::from_fn(full_rows, ncols, |r, c| (r * 31 + c + 1) as f32);
            let sub = full_f32.as_ref().subrows(5, 67).unwrap();
            let stride = l1d_tile_row_stride(ncols);

            let mut buf_f32 = vec![-1.0_f32; 67 * stride];
            let dst_f32 =
                MatMut::from_strided_slice_mut(&mut buf_f32, 67, ncols, stride, 1).unwrap();
            transpose_tile_col_to_row(sub, dst_f32).unwrap();
            for r in 0..67 {
                for c in 0..ncols {
                    assert_eq!(buf_f32[r * stride + c], sub[(r, c)]);
                }
            }

            let mut buf_f64 = vec![f64::NAN; 67 * stride];
            let dst_f64 =
                MatMut::from_strided_slice_mut(&mut buf_f64, 67, ncols, stride, 1).unwrap();
            transpose_tile_col_to_row_widening(sub, dst_f64).unwrap();
            for r in 0..67 {
                for c in 0..ncols {
                    assert_eq!(buf_f64[r * stride + c], f64::from(sub[(r, c)]));
                }
            }
        }

        // Packed f64 and general-strided fallback.
        let src_f64 = Mat::<f64>::from_fn(9, 11, |r, c| (r as f64) * 0.5 - (c as f64));
        let mut dst_rm = Mat::<f64>::zeros_row_major(9, 11);
        transpose_tile_col_to_row(src_f64.as_ref(), dst_rm.as_mut()).unwrap();
        assert_eq!(dst_rm.as_ref(), src_f64.as_ref());

        // Transposed input exercises general strided path.
        let mut dst_t = Mat::<f64>::zeros(11, 9);
        transpose_tile_col_to_row(src_f64.as_ref().transpose(), dst_t.as_mut()).unwrap();
        assert_eq!(dst_t.as_ref(), src_f64.as_ref().transpose());

        // Empty and shape mismatches fail cleanly.
        let empty = MatRef::<f64>::from_col_major_slice(&[], 0, 4).unwrap();
        let mut empty_dst = Mat::<f64>::zeros_row_major(0, 4);
        transpose_tile_col_to_row(empty, empty_dst.as_mut()).unwrap();

        let mut bad_rows = Mat::<f64>::zeros_row_major(8, 11);
        assert!(matches!(
            transpose_tile_col_to_row(src_f64.as_ref(), bad_rows.as_mut()),
            Err(Error::DimensionMismatch { .. })
        ));
        let mut bad_cols = Mat::<f64>::zeros_row_major(9, 10);
        assert!(matches!(
            transpose_tile_col_to_row(src_f64.as_ref(), bad_cols.as_mut()),
            Err(Error::DimensionMismatch { .. })
        ));
    }

    #[test]
    fn transpose_tile_row_to_col_and_widening_match_strided_padded_and_empty_views() {
        let shapes: &[(usize, usize)] = if cfg!(miri) {
            &[(0, 4), (4, 0), (4, 5), (5, 1), (129, 7)]
        } else {
            &[
                (0, 0),
                (0, 5),
                (3, 0),
                (1, 1),
                (2, 7),
                (4, 4),
                (4, 5),
                (5, 1),
                (64, 65),
                (129, 65),
            ]
        };

        for &(m, n) in shapes {
            if m == 0 || n == 0 {
                let src32 = Mat::<f32>::zeros_row_major(m, n);
                let mut dst32 = Mat::<f32>::zeros(m, n);
                let mut dst64 = Mat::<f64>::zeros(m, n);
                transpose_tile_row_to_col(src32.as_ref(), dst32.as_mut()).unwrap();
                transpose_tile_row_to_col_widening(src32.as_ref(), dst64.as_mut()).unwrap();
                continue;
            }
            let src_stride = l1d_tile_row_stride(n) + 2;
            let dst_ld = l1d_tile_row_stride(m) + 3;
            let src_len = (m - 1) * src_stride + n;
            let dst_len = (n - 1) * dst_ld + m;
            let mut input = vec![f32::NAN; src_len + 2];
            let mut out_widen = vec![-55.0_f64; dst_len + 2];
            let mut want_widen = out_widen.clone();
            let mut out_same = vec![-55.0_f32; dst_len + 2];

            for r in 0..m {
                for c in 0..n {
                    let val = match (r * n + c) % 19 {
                        0 => -0.0_f32,
                        1 => f32::from_bits(1),
                        2 => f32::from_bits(0x7fc0_0456),
                        _ => ((r * 31 + c * 7) as f32) * 0.25 - 10.0,
                    };
                    input[1 + r * src_stride + c] = val;
                    want_widen[1 + r + c * dst_ld] = f64::from(val);
                }
            }

            let src = MatRef::from_strided_slice(&input[1..=src_len], m, n, src_stride, 1).unwrap();
            let dst_w =
                MatMut::from_strided_slice_mut(&mut out_widen[1..=dst_len], m, n, 1, dst_ld)
                    .unwrap();
            transpose_tile_row_to_col_widening(src, dst_w).unwrap();
            for (got, want) in out_widen.iter().zip(&want_widen) {
                assert!(got.to_bits() == want.to_bits() || (got.is_nan() && want.is_nan()));
            }

            let dst_s = MatMut::from_strided_slice_mut(&mut out_same[1..=dst_len], m, n, 1, dst_ld)
                .unwrap();
            transpose_tile_row_to_col(src, dst_s).unwrap();
            for (pos, got) in out_same.iter().enumerate() {
                let idx = pos.saturating_sub(1);
                let (c, r) = (idx / dst_ld, idx % dst_ld);
                let want = if pos > 0 && pos <= dst_len && r < m && c < n {
                    input[1 + r * src_stride + c]
                } else {
                    -55.0_f32
                };
                assert_eq!(got.to_bits(), want.to_bits());
            }
        }

        // General non-unit-stride fallback + exact caller dimension mismatch diagnostics.
        let full = Mat::<f64>::from_fn(6, 8, |r, c| (r * 10 + c) as f64);
        let strided_src =
            MatRef::from_strided_slice(full.try_as_col_major_slice().unwrap(), 3, 4, 2, 12)
                .unwrap();
        let mut col_dst = Mat::<f64>::zeros(3, 4);
        transpose_tile_row_to_col(strided_src, col_dst.as_mut()).unwrap();
        for r in 0..3 {
            for c in 0..4 {
                assert_eq!(col_dst[(r, c)], strided_src[(r, c)]);
            }
        }

        let mut bad_rows = Mat::<f64>::zeros(5, 4);
        assert!(matches!(
            transpose_tile_row_to_col(strided_src, bad_rows.as_mut()),
            Err(Error::DimensionMismatch {
                ref context,
                expected: 3,
                actual: 5,
            }) if context == "transpose_tile_row_to_col nrows"
        ));
        let mut bad_cols = Mat::<f64>::zeros(3, 6);
        assert!(matches!(
            transpose_tile_row_to_col_widening(strided_src, bad_cols.as_mut()),
            Err(Error::DimensionMismatch {
                ref context,
                expected: 4,
                actual: 6,
            }) if context == "transpose_tile_row_to_col_widening ncols"
        ));
    }
}
