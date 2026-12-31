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

#[cold]
#[inline(never)]
fn err_tile_dim(
    context: &'static str,
    axis: &'static str,
    expected: usize,
    actual: usize,
) -> Error {
    Error::DimensionMismatch {
        context: format!("{context} {axis}"),
        expected,
        actual,
    }
}

#[inline(always)]
fn check_tile_shape(
    (src_rows, src_cols): (usize, usize),
    (dst_rows, dst_cols): (usize, usize),
    context: &'static str,
) -> Result<()> {
    if src_rows != dst_rows {
        return Err(err_tile_dim(context, "nrows", src_rows, dst_rows));
    }
    if src_cols != dst_cols {
        return Err(err_tile_dim(context, "ncols", src_cols, dst_cols));
    }
    Ok(())
}

#[inline]
fn scalar_strip_cap<U: Float>(dst_rs: usize) -> usize {
    let rs_bytes = dst_rs.saturating_mul(core::mem::size_of::<U>());
    if rs_bytes >= 4096 && (rs_bytes & 4095) == 0 {
        4
    } else if rs_bytes >= 2048 && (rs_bytes & 2047) == 0 {
        8
    } else {
        16
    }
}

/// Pure-safe 4-column micro-strip transpose over `H` (`4`, `8`, or `16`) destination rows.
/// Consuming all `H` contiguous rows per 4-column source strip avoids L1d cache-set thrashing
/// at power-of-two `ld` (`4096`, `65536`) while preserving exact `0`-ULP bit patterns.
#[inline]
fn transpose_strip_scalar_hoisted<const H: usize, T: Float, U: Float>(
    src_base: &[T],
    ld: usize,
    ncols: usize,
    dst_base: &mut [U],
    dst_rs: usize,
    convert: impl Fn(T) -> U + Copy,
) {
    let nblk = ncols / 4;
    let body = nblk * 4;
    for blk in 0..nblk {
        let c0 = blk * 4;
        let base = c0 * ld;
        let (s0, _) = src_base[base..base + H].as_chunks::<4>();
        let (s1, _) = src_base[base + ld..base + ld + H].as_chunks::<4>();
        let (s2, _) = src_base[base + 2 * ld..base + 2 * ld + H].as_chunks::<4>();
        let (s3, _) = src_base[base + 3 * ld..base + 3 * ld + H].as_chunks::<4>();
        for b in 0..(H / 4) {
            let (x0, x1, x2, x3) = (&s0[b], &s1[b], &s2[b], &s3[b]);
            for sub in 0..4 {
                let row_off = (b * 4 + sub) * dst_rs + c0;
                dst_base[row_off..row_off + 4].copy_from_slice(&[
                    convert(x0[sub]),
                    convert(x1[sub]),
                    convert(x2[sub]),
                    convert(x3[sub]),
                ]);
            }
        }
    }
    for c in body..ncols {
        let col = &src_base[c * ld..c * ld + H];
        for (j, &val) in col.iter().enumerate() {
            dst_base[j * dst_rs + c] = convert(val);
        }
    }
}

/// Pure-safe scalar reference column-to-row tile transpose operating on hoisted strided slices.
fn transpose_col_to_row_scalar<T: Float, U: Float>(
    src_data: &[T],
    ld: usize,
    (nrows, ncols): (usize, usize),
    dst_data: &mut [U],
    dst_rs: usize,
    convert: impl Fn(T) -> U + Copy,
) {
    let cap = scalar_strip_cap::<U>(dst_rs);
    let col_step = ncols.min(128);
    let r4 = nrows & !3;
    let mut start = 0_usize;
    while start < ncols {
        let blk_cols = (ncols - start).min(col_step);
        let src_panel = &src_data[start * ld..];
        let mut r = 0_usize;
        if cap >= 16 {
            while r + 16 <= r4 {
                transpose_strip_scalar_hoisted::<16, T, U>(
                    &src_panel[r..],
                    ld,
                    blk_cols,
                    &mut dst_data[r * dst_rs + start..],
                    dst_rs,
                    convert,
                );
                r += 16;
            }
        }
        if cap >= 8 {
            while r + 8 <= r4 {
                transpose_strip_scalar_hoisted::<8, T, U>(
                    &src_panel[r..],
                    ld,
                    blk_cols,
                    &mut dst_data[r * dst_rs + start..],
                    dst_rs,
                    convert,
                );
                r += 8;
            }
        }
        while r + 4 <= r4 {
            transpose_strip_scalar_hoisted::<4, T, U>(
                &src_panel[r..],
                ld,
                blk_cols,
                &mut dst_data[r * dst_rs + start..],
                dst_rs,
                convert,
            );
            r += 4;
        }
        start += blk_cols;
    }
    let rem = nrows - r4;
    if rem > 0 {
        for c in 0..ncols {
            let col = &src_data[r4 + c * ld..r4 + c * ld + rem];
            for (j, &val) in col.iter().enumerate() {
                dst_data[(r4 + j) * dst_rs + c] = convert(val);
            }
        }
    }
}

/// Shared blocked tile layout-transpose engine copying `dst[(r, c)] = convert(src[(r, c)])`.
/// Caller must have already verified `src.shape() == dst.shape()`.
#[inline]
fn transpose_tile_col_to_row_unchecked<T: Float, U: Float>(
    src: MatRef<'_, T>,
    mut dst: MatMut<'_, U>,
    convert: impl Fn(T) -> U + Copy,
) -> Result<()> {
    let nrows = src.nrows();
    let ncols = src.ncols();
    if nrows == 0 || ncols == 0 {
        return Ok(());
    }

    if let Some((src_data, ld)) = src.try_strided_col_major() {
        if crate::simd::try_transpose_col_to_row_simd(
            src_data,
            ld,
            (nrows, ncols),
            &mut dst,
            convert,
        )? {
            return Ok(());
        }
        if let Some((dst_data, dst_rs)) = dst.try_strided_row_major_mut() {
            transpose_col_to_row_scalar(src_data, ld, (nrows, ncols), dst_data, dst_rs, convert);
            return Ok(());
        }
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
/// (`dst[(r, c)] = src[(r, c)]`) using L1d-friendly 4-column blocked micro-strips.
///
/// Works for both `f32` and `f64`, zero-copy strided column-major subviews (such as
/// [`MatRef::from_strided_slice`] or `src.subrows(row_start, tile_rows)`), and
/// L1d-conflict-free padded row-major destination views constructed with
/// [`l1d_tile_row_stride`]. Performs zero heap allocations and preserves all IEEE-754 bit
/// patterns (`±0.0`, subnormals, `±Inf`, and quiet/signaling `NaN` payloads).
///
/// # Examples
///
/// ```
/// use linearspan_blas::{
///     l1d_tile_row_stride, transpose_tile_col_to_row, transpose_tile_col_to_row_widening,
/// };
/// use linearspan_core::{Error, MatMut, MatRef};
///
/// // Zero-copy strided column-major f32 view over a larger (ld = 64) table, staging an
/// // 8 x 8 tile into an L1d-conflict-free padded row-major stack buffer.
/// let (nrows, ncols, ld) = (8, 8, 64);
/// let mut table = vec![0.0_f32; ncols * ld];
/// for c in 0..ncols {
///     for r in 0..nrows {
///         table[r + c * ld] = (r * 10 + c) as f32;
///     }
/// }
/// let src = MatRef::from_strided_slice(&table, nrows, ncols, 1, ld)?;
/// let stride = l1d_tile_row_stride(ncols); // 9 avoids L1d set conflicts on multiples of 8
///
/// let mut tile_f32 = [0.0_f32; 8 * 9];
/// let dst_f32 = MatMut::from_strided_slice_mut(&mut tile_f32, nrows, ncols, stride, 1)?;
/// transpose_tile_col_to_row(src, dst_f32)?;
/// assert_eq!(tile_f32[3 * stride + 5], 35.0_f32);
///
/// let mut tile_f64 = [0.0_f64; 8 * 9];
/// let dst_f64 = MatMut::from_strided_slice_mut(&mut tile_f64, nrows, ncols, stride, 1)?;
/// transpose_tile_col_to_row_widening(src, dst_f64)?;
/// assert_eq!(tile_f64[3 * stride + 5], 35.0_f64);
/// # Ok::<(), Error>(())
/// ```
///
/// # Errors
///
/// Returns [`Error::DimensionMismatch`] if `src.shape() != dst.shape()`.
#[inline]
pub fn transpose_tile_col_to_row<T: Float>(src: MatRef<'_, T>, dst: MatMut<'_, T>) -> Result<()> {
    check_tile_shape(src.shape(), dst.shape(), "transpose_tile_col_to_row")?;
    transpose_tile_col_to_row_unchecked(src, dst, |v| v)
}

/// Convert a `(nrows, ncols)` column-major tile `src` of `f32` or `f64` into a row-major `f64`
/// tile `dst` (`dst[(r, c)] = src[(r, c)].to_f64()`) in a single fused L1d-friendly 4-column
/// blocked pass.
///
/// On AVX-512, AVX2, and NEON hosts, `f32 -> f64` widening loads tiles directly into SIMD
/// registers, widens in-register, transposes, and stores contiguous `f64` rows with zero
/// intermediate buffer. Designed for zero-allocation stack/workspace row-tile staging (using
/// [`MatRef::from_strided_slice`] on `src` and [`l1d_tile_row_stride`] on `dst`).
///
/// # Errors
///
/// Returns [`Error::DimensionMismatch`] if `src.shape() != dst.shape()`.
#[inline]
pub fn transpose_tile_col_to_row_widening<T: Float>(
    src: MatRef<'_, T>,
    dst: MatMut<'_, f64>,
) -> Result<()> {
    check_tile_shape(
        src.shape(),
        dst.shape(),
        "transpose_tile_col_to_row_widening",
    )?;
    transpose_tile_col_to_row_unchecked(src, dst, Float::to_f64)
}

/// Convert a `(nrows, ncols)` row-major tile `src` into column-major layout in `dst`
/// (`dst[(r, c)] = src[(r, c)]`) using L1d-friendly 4-row by 4-column blocked micro-strips.
///
/// Works for both `f32` and `f64`, zero-copy strided row-major subviews, and L1d-padded
/// column-major destination views without modifying inter-column or inter-row padding.
/// Performs zero heap allocations.
///
/// # Errors
///
/// Returns [`Error::DimensionMismatch`] if `src.shape() != dst.shape()`.
#[inline]
pub fn transpose_tile_row_to_col<T: Float>(src: MatRef<'_, T>, dst: MatMut<'_, T>) -> Result<()> {
    check_tile_shape(src.shape(), dst.shape(), "transpose_tile_row_to_col")?;
    transpose_tile_col_to_row_unchecked(src.transpose(), dst.transpose_mut(), |v| v)
}

/// Convert a `(nrows, ncols)` row-major tile `src` of `f32` or `f64` into a column-major `f64`
/// tile `dst` (`dst[(r, c)] = src[(r, c)].to_f64()`) in a single fused L1d-friendly blocked pass.
///
/// On AVX-512, AVX2, and NEON hosts, `f32 -> f64` widening fuses load, in-register conversion,
/// transpose, and contiguous `f64` column stores with zero intermediate buffer. Performs zero
/// heap allocations without modifying padding outside the active span.
///
/// # Errors
///
/// Returns [`Error::DimensionMismatch`] if `src.shape() != dst.shape()`.
#[inline]
pub fn transpose_tile_row_to_col_widening<T: Float>(
    src: MatRef<'_, T>,
    dst: MatMut<'_, f64>,
) -> Result<()> {
    check_tile_shape(
        src.shape(),
        dst.shape(),
        "transpose_tile_row_to_col_widening",
    )?;
    transpose_tile_col_to_row_unchecked(src.transpose(), dst.transpose_mut(), Float::to_f64)
}

#[cold]
#[inline(never)]
fn err_stb_invalid(detail: String) -> Error {
    Error::InvalidInput { detail }
}

#[cold]
#[inline(never)]
fn err_stb_dim(context: &'static str, expected: usize, actual: usize) -> Error {
    Error::DimensionMismatch {
        context: context.to_owned(),
        expected,
        actual,
    }
}

#[inline]
fn validate_stb_geometry<const B: usize>(
    nrows: usize,
    row_stride: usize,
    c0: usize,
    b_len: usize,
    context: &'static str,
) -> Result<(usize, usize)> {
    if !matches!(B, 4 | 8 | 16) {
        return Err(err_stb_invalid(format!(
            "{context}: unsupported STb tile width B={B} (expected 4, 8, or 16)"
        )));
    }
    if b_len > B {
        return Err(err_stb_invalid(format!(
            "{context}: b_len ({b_len}) exceeds tile width B ({B})"
        )));
    }
    let c_end = c0
        .checked_add(b_len)
        .ok_or_else(|| err_stb_invalid(format!("{context}: c0 + b_len overflows usize")))?;
    if c_end > row_stride {
        return Err(err_stb_invalid(format!(
            "{context}: column span {c0}..{c_end} exceeds row_stride ({row_stride})"
        )));
    }
    let tile_len = nrows
        .checked_mul(B)
        .ok_or_else(|| err_stb_invalid(format!("{context}: nrows * B overflows usize")))?;
    let min_rm_len = if nrows == 0 {
        0
    } else {
        (nrows - 1)
            .checked_mul(row_stride)
            .and_then(|base| base.checked_add(c_end))
            .ok_or_else(|| err_stb_invalid(format!("{context}: row-major span overflows usize")))?
    };
    Ok((tile_len, min_rm_len))
}

#[inline]
fn pack_row_major_to_stb_scalar<const B: usize>(
    src: &[f64],
    nrows: usize,
    row_stride: usize,
    c0: usize,
    b_len: usize,
    pad_bits: u64,
    dst_tile: &mut [f64],
) {
    let (dst_rows, _) = dst_tile[..nrows * B].as_chunks_mut::<B>();
    if b_len == B {
        let (quads, rem) = dst_rows.as_chunks_mut::<4>();
        for (g, q) in quads.iter_mut().enumerate() {
            let base = g * 4 * row_stride + c0;
            for (k, d_row) in q.iter_mut().enumerate() {
                d_row.copy_from_slice(&src[base + k * row_stride..base + k * row_stride + B]);
            }
        }
        let r0 = quads.len() * 4;
        for (k, d_row) in rem.iter_mut().enumerate() {
            let base = (r0 + k) * row_stride + c0;
            d_row.copy_from_slice(&src[base..base + B]);
        }
        return;
    }
    let pad_row = [f64::from_bits(pad_bits); B];
    for (r, d_row) in dst_rows.iter_mut().enumerate() {
        let base = r * row_stride + c0;
        d_row[..b_len].copy_from_slice(&src[base..base + b_len]);
        d_row[b_len..B].copy_from_slice(&pad_row[b_len..B]);
    }
}

#[inline]
fn unpack_stb_to_row_major_scalar<const B: usize>(
    src_tile: &[f64],
    nrows: usize,
    dst: &mut [f64],
    row_stride: usize,
    c0: usize,
    b_len: usize,
) {
    let (src_rows, _) = src_tile[..nrows * B].as_chunks::<B>();
    if b_len == B {
        let (quads, rem) = src_rows.as_chunks::<4>();
        for (g, q) in quads.iter().enumerate() {
            let base = g * 4 * row_stride + c0;
            for (k, s_row) in q.iter().enumerate() {
                dst[base + k * row_stride..base + k * row_stride + B].copy_from_slice(s_row);
            }
        }
        let r0 = quads.len() * 4;
        for (k, s_row) in rem.iter().enumerate() {
            let base = (r0 + k) * row_stride + c0;
            dst[base..base + B].copy_from_slice(s_row);
        }
        return;
    }
    for (r, s_row) in src_rows.iter().enumerate() {
        let base = r * row_stride + c0;
        dst[base..base + b_len].copy_from_slice(&s_row[..b_len]);
    }
}

/// Pack a `(nrows, b_len)` column strip starting at column `c0` from row-major `src` (with row
/// stride `row_stride`) into a contiguous `STb` tile `dst_tile` of fixed lane width `B`
/// (`B ∈ {4, 8, 16}`), filling inactive tail lanes `b_len..B` with raw `pad_bits`.
///
/// Moves raw 64-bit bit patterns without floating-point conversion, preserving signaling and quiet
/// `NaN` payloads, `-0.0`, `±Inf`, and subnormals bit-for-bit across scalar, AVX2, AVX-512, and
/// AArch64 NEON backends. Performs strictly `0` heap allocations and leaves `dst_tile` completely
/// untouched on any error.
///
/// # Examples
///
/// ```
/// use linearspan_blas::{pack_row_major_to_stb_tile, unpack_stb_tile_to_row_major};
/// use linearspan_core::Error;
///
/// let src = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]; // 2 x 3 row-major
/// let mut tile = [0.0_f64; 2 * 4];
/// let pad = f64::to_bits(-0.0);
/// pack_row_major_to_stb_tile::<4>(&src, 2, 3, 1, 2, pad, &mut tile)?;
/// assert_eq!(tile[0], 2.0);
/// assert_eq!(tile[1], 3.0);
/// assert_eq!(tile[2].to_bits(), pad);
///
/// let mut dst = [9.0_f64; 6];
/// unpack_stb_tile_to_row_major::<4>(&tile, 2, &mut dst, 3, 1, 2)?;
/// assert_eq!(dst, [9.0, 2.0, 3.0, 9.0, 5.0, 6.0]);
/// # Ok::<(), Error>(())
/// ```
///
/// # Errors
///
/// Returns [`Error::InvalidInput`] if `B ∉ {4, 8, 16}`, `b_len > B`, `c0 + b_len > row_stride`,
/// or any span calculation overflows `usize`; or [`Error::DimensionMismatch`] if `src` or
/// `dst_tile` is shorter than the active span.
#[inline]
pub fn pack_row_major_to_stb_tile<const B: usize>(
    src: &[f64],
    nrows: usize,
    row_stride: usize,
    c0: usize,
    b_len: usize,
    pad_bits: u64,
    dst_tile: &mut [f64],
) -> Result<()> {
    let (tile_len, min_rm_len) =
        validate_stb_geometry::<B>(nrows, row_stride, c0, b_len, "pack_row_major_to_stb_tile")?;
    if src.len() < min_rm_len {
        return Err(err_stb_dim(
            "pack_row_major_to_stb_tile src length",
            min_rm_len,
            src.len(),
        ));
    }
    if dst_tile.len() < tile_len {
        return Err(err_stb_dim(
            "pack_row_major_to_stb_tile dst_tile length",
            tile_len,
            dst_tile.len(),
        ));
    }
    if nrows == 0 {
        return Ok(());
    }
    if b_len == 0 {
        let pad_row = [f64::from_bits(pad_bits); B];
        for row in dst_tile[..tile_len].as_chunks_mut::<B>().0 {
            row.copy_from_slice(&pad_row);
        }
        return Ok(());
    }
    if crate::simd::try_pack_row_major_to_stb_simd::<B>(
        src, nrows, row_stride, c0, b_len, pad_bits, dst_tile,
    ) {
        return Ok(());
    }
    pack_row_major_to_stb_scalar::<B>(src, nrows, row_stride, c0, b_len, pad_bits, dst_tile);
    Ok(())
}

/// Unpack the active `(nrows, b_len)` lanes from a contiguous `STb` tile `src_tile` of fixed lane
/// width `B` (`B ∈ {4, 8, 16}`) back into columns `c0..c0 + b_len` of row-major `dst` (with row
/// stride `row_stride`), leaving tail lanes `b_len..B` ignored and all elements outside
/// `0..nrows × c0..c0 + b_len` untouched.
///
/// Moves raw 64-bit bit patterns without floating-point conversion, preserving signaling and quiet
/// `NaN` payloads, `-0.0`, `±Inf`, and subnormals bit-for-bit across scalar, AVX2, AVX-512, and
/// AArch64 NEON backends. Performs strictly `0` heap allocations and leaves `dst` completely
/// untouched on any error.
///
/// # Errors
///
/// Returns [`Error::InvalidInput`] if `B ∉ {4, 8, 16}`, `b_len > B`, `c0 + b_len > row_stride`,
/// or any span calculation overflows `usize`; or [`Error::DimensionMismatch`] if `src_tile` or
/// `dst` is shorter than the active span.
#[inline]
pub fn unpack_stb_tile_to_row_major<const B: usize>(
    src_tile: &[f64],
    nrows: usize,
    dst: &mut [f64],
    row_stride: usize,
    c0: usize,
    b_len: usize,
) -> Result<()> {
    let (tile_len, min_rm_len) =
        validate_stb_geometry::<B>(nrows, row_stride, c0, b_len, "unpack_stb_tile_to_row_major")?;
    if src_tile.len() < tile_len {
        return Err(err_stb_dim(
            "unpack_stb_tile_to_row_major src_tile length",
            tile_len,
            src_tile.len(),
        ));
    }
    if dst.len() < min_rm_len {
        return Err(err_stb_dim(
            "unpack_stb_tile_to_row_major dst length",
            min_rm_len,
            dst.len(),
        ));
    }
    if nrows == 0 || b_len == 0 {
        return Ok(());
    }
    if crate::simd::try_unpack_stb_to_row_major_simd::<B>(
        src_tile, nrows, dst, row_stride, c0, b_len,
    ) {
        return Ok(());
    }
    unpack_stb_to_row_major_scalar::<B>(src_tile, nrows, dst, row_stride, c0, b_len);
    Ok(())
}

#[cfg(test)]
mod tests {
    use linearspan_core::{Error, Mat, MatMut, MatRef};

    use super::{
        l1d_tile_row_stride, transpose_col_to_row_scalar, transpose_tile_col_to_row,
        transpose_tile_col_to_row_widening, transpose_tile_row_to_col,
        transpose_tile_row_to_col_widening,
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

    fn special_f32(idx: usize) -> f32 {
        match idx % 13 {
            0 => 0.0_f32,
            1 => -0.0_f32,
            2 => f32::from_bits(1),
            3 => f32::from_bits(0x8000_0001),
            4 => f32::MIN_POSITIVE,
            5 => f32::MAX,
            6 => f32::INFINITY,
            7 => f32::NEG_INFINITY,
            8 => f32::from_bits(0x7fc0_0123),
            9 => f32::from_bits(0xffc0_0456),
            10 => f32::from_bits(0x7f80_0123),
            11 => f32::from_bits(0xff80_0456),
            _ => ((idx as f32) * 0.375) - 7.5,
        }
    }

    fn special_f64(idx: usize) -> f64 {
        match idx % 13 {
            0 => 0.0_f64,
            1 => -0.0_f64,
            2 => f64::from_bits(1),
            3 => f64::from_bits(0x8000_0000_0000_0001),
            4 => f64::MIN_POSITIVE,
            5 => f64::MAX,
            6 => f64::INFINITY,
            7 => f64::NEG_INFINITY,
            8 => f64::from_bits(0x7ff8_0000_0000_0123),
            9 => f64::from_bits(0xfff8_0000_0000_0456),
            10 => f64::from_bits(0x7ff0_0000_0000_0123),
            _ => ((idx as f64) * 0.375) - 7.5,
        }
    }

    #[test]
    fn transpose_tile_simd_matches_scalar_zero_ulp_all_shapes_and_special_bits() {
        let mut shapes: Vec<(usize, usize)> = Vec::new();
        if cfg!(miri) {
            for m in 0..=5 {
                for n in 0..=5 {
                    shapes.push((m, n));
                }
            }
            shapes.extend_from_slice(&[(8, 8), (16, 8), (8, 17), (17, 9)]);
        } else {
            for m in 0..=17 {
                for n in 0..=17 {
                    shapes.push((m, n));
                }
            }
            for &p in &[
                1_usize, 3, 5, 7, 8, 9, 12, 15, 16, 17, 20, 30, 32, 33, 48, 63, 64, 65,
            ] {
                shapes.push((64, p));
                shapes.push((p, 64));
            }
            shapes.extend_from_slice(&[(8, 32), (32, 8), (16, 32), (33, 17), (48, 30), (65, 65)]);
        }

        let guard32 = f32::from_bits(0x7fc0_5a5a);
        let guard64 = f64::from_bits(0x7ff8_0000_5a5a_5a5a);

        for &(m, n) in &shapes {
            if m == 0 || n == 0 {
                let s32 = Mat::<f32>::zeros(m, n);
                let mut d32 = Mat::<f32>::zeros_row_major(m, n);
                let mut d64 = Mat::<f64>::zeros_row_major(m, n);
                transpose_tile_col_to_row(s32.as_ref(), d32.as_mut()).unwrap();
                transpose_tile_col_to_row_widening(s32.as_ref(), d64.as_mut()).unwrap();
                transpose_tile_row_to_col(d32.as_ref(), s32.as_ref().to_owned_mat().as_mut())
                    .unwrap();
                continue;
            }
            let src_off = (m + n) % 3;
            let dst_off = (m * 3 + n) % 3;
            let ld = m + 3;
            let rs = l1d_tile_row_stride(n) + 2;
            let src_span = (n - 1) * ld + m;
            let dst_span = (m - 1) * rs + n;

            // f64 -> f64 (col_to_row + row_to_col)
            let mut in64 = vec![f64::from_bits(0x7ff0_0000_0000_cafe); src_off + src_span + 3];
            for c in 0..n {
                for r in 0..m {
                    in64[src_off + r + c * ld] = special_f64(r * 37 + c * 11);
                }
            }
            let src64 = MatRef::from_strided_slice(&in64[src_off..src_off + src_span], m, n, 1, ld)
                .unwrap();
            let mut got64 = vec![guard64; dst_off + dst_span + 3];
            let mut ref64 = got64.clone();
            {
                let dst = MatMut::from_strided_slice_mut(
                    &mut got64[dst_off..dst_off + dst_span],
                    m,
                    n,
                    rs,
                    1,
                )
                .unwrap();
                transpose_tile_col_to_row(src64, dst).unwrap();
            }
            {
                let mut dst = MatMut::from_strided_slice_mut(
                    &mut ref64[dst_off..dst_off + dst_span],
                    m,
                    n,
                    rs,
                    1,
                )
                .unwrap();
                let (sdata, sld) = src64.try_strided_col_major().unwrap();
                let (ddata, drs) = dst.try_strided_row_major_mut().unwrap();
                transpose_col_to_row_scalar(sdata, sld, (m, n), ddata, drs, |v| v);
            }
            for (g, w) in got64.iter().zip(&ref64) {
                assert_eq!(g.to_bits(), w.to_bits());
            }

            // Round-trip row_to_col on f64 (preserving exact NaN bits & padding sentinels)
            let rm64 = MatRef::from_strided_slice(&got64[dst_off..dst_off + dst_span], m, n, rs, 1)
                .unwrap();
            let mut rt64 = vec![guard64; src_off + src_span + 3];
            {
                let dst = MatMut::from_strided_slice_mut(
                    &mut rt64[src_off..src_off + src_span],
                    m,
                    n,
                    1,
                    ld,
                )
                .unwrap();
                transpose_tile_row_to_col(rm64, dst).unwrap();
            }
            for c in 0..n {
                for r in 0..m {
                    assert_eq!(
                        rt64[src_off + r + c * ld].to_bits(),
                        in64[src_off + r + c * ld].to_bits()
                    );
                }
            }
            assert_eq!(rt64[src_off + src_span].to_bits(), guard64.to_bits());

            // f32 -> f32 and fused widening f32 -> f64 (col_to_row + row_to_col)
            let mut in32 = vec![f32::from_bits(0x7f80_beef); src_off + src_span + 3];
            for c in 0..n {
                for r in 0..m {
                    in32[src_off + r + c * ld] = special_f32(r * 29 + c * 13);
                }
            }
            let src32 = MatRef::from_strided_slice(&in32[src_off..src_off + src_span], m, n, 1, ld)
                .unwrap();

            let mut got32 = vec![guard32; dst_off + dst_span + 3];
            let mut ref32 = got32.clone();
            {
                let dst = MatMut::from_strided_slice_mut(
                    &mut got32[dst_off..dst_off + dst_span],
                    m,
                    n,
                    rs,
                    1,
                )
                .unwrap();
                transpose_tile_col_to_row(src32, dst).unwrap();
            }
            {
                let mut dst = MatMut::from_strided_slice_mut(
                    &mut ref32[dst_off..dst_off + dst_span],
                    m,
                    n,
                    rs,
                    1,
                )
                .unwrap();
                let (sdata, sld) = src32.try_strided_col_major().unwrap();
                let (ddata, drs) = dst.try_strided_row_major_mut().unwrap();
                transpose_col_to_row_scalar(sdata, sld, (m, n), ddata, drs, |v| v);
            }
            for (g, w) in got32.iter().zip(&ref32) {
                assert_eq!(g.to_bits(), w.to_bits());
            }

            let mut got_w = vec![guard64; dst_off + dst_span + 3];
            let mut ref_w = got_w.clone();
            {
                let dst = MatMut::from_strided_slice_mut(
                    &mut got_w[dst_off..dst_off + dst_span],
                    m,
                    n,
                    rs,
                    1,
                )
                .unwrap();
                transpose_tile_col_to_row_widening(src32, dst).unwrap();
            }
            {
                let mut dst = MatMut::from_strided_slice_mut(
                    &mut ref_w[dst_off..dst_off + dst_span],
                    m,
                    n,
                    rs,
                    1,
                )
                .unwrap();
                let (sdata, sld) = src32.try_strided_col_major().unwrap();
                let (ddata, drs) = dst.try_strided_row_major_mut().unwrap();
                transpose_col_to_row_scalar(sdata, sld, (m, n), ddata, drs, f64::from);
            }
            for (g, w) in got_w.iter().zip(&ref_w) {
                assert!(g.to_bits() == w.to_bits() || (g.is_nan() && w.is_nan()));
            }
            assert_eq!(got_w[dst_off + dst_span].to_bits(), guard64.to_bits());

            // Row-to-col widening f32 -> f64
            let rm32 = MatRef::from_strided_slice(&got32[dst_off..dst_off + dst_span], m, n, rs, 1)
                .unwrap();
            let mut got_rw = vec![guard64; src_off + src_span + 3];
            {
                let dst = MatMut::from_strided_slice_mut(
                    &mut got_rw[src_off..src_off + src_span],
                    m,
                    n,
                    1,
                    ld,
                )
                .unwrap();
                transpose_tile_row_to_col_widening(rm32, dst).unwrap();
            }
            for c in 0..n {
                for r in 0..m {
                    let g = got_rw[src_off + r + c * ld];
                    let w = f64::from(in32[src_off + r + c * ld]);
                    assert!(g.to_bits() == w.to_bits() || (g.is_nan() && w.is_nan()));
                }
            }
            assert_eq!(got_rw[src_off + src_span].to_bits(), guard64.to_bits());
        }
    }

    #[test]
    fn transpose_tile_pow2_stride_65536_vs_65537_correctness() {
        let strides: &[usize] = if cfg!(miri) {
            &[64, 65]
        } else {
            &[4096, 65_536, 65_537]
        };
        let shapes: &[(usize, usize)] = if cfg!(miri) {
            &[(8, 8), (16, 8), (5, 7), (17, 15)]
        } else {
            &[
                (8, 8),
                (16, 8),
                (8, 32),
                (17, 13),
                (64, 7),
                (64, 16),
                (64, 32),
                (64, 33),
                (64, 64),
            ]
        };

        let canary32 = f32::from_bits(0xDEAD_BEEF);
        let canary64 = f64::from_bits(0xFFF8_0000_DEAD_BEEF);
        for &ld in strides {
            for &(m, n) in shapes {
                let len = (n - 1) * ld + m;
                let mut src_f64 = vec![f64::NAN; len];
                let mut src_f32 = vec![f32::NAN; len];
                for c in 0..n {
                    for r in 0..m {
                        src_f64[r + c * ld] = special_f64(r * 19 + c * 5);
                        src_f32[r + c * ld] = special_f32(r * 17 + c * 7);
                    }
                }
                let rs = l1d_tile_row_stride(n);
                let mut dst_f64 = vec![canary64; m * rs];
                let mut dst_f32 = vec![canary32; m * rs];
                let mut dst_w = vec![canary64; m * rs];
                let view64 = MatRef::from_strided_slice(&src_f64, m, n, 1, ld).unwrap();
                let view32 = MatRef::from_strided_slice(&src_f32, m, n, 1, ld).unwrap();
                transpose_tile_col_to_row(
                    view64,
                    MatMut::from_strided_slice_mut(&mut dst_f64, m, n, rs, 1).unwrap(),
                )
                .unwrap();
                transpose_tile_col_to_row(
                    view32,
                    MatMut::from_strided_slice_mut(&mut dst_f32, m, n, rs, 1).unwrap(),
                )
                .unwrap();
                transpose_tile_col_to_row_widening(
                    view32,
                    MatMut::from_strided_slice_mut(&mut dst_w, m, n, rs, 1).unwrap(),
                )
                .unwrap();

                for r in 0..m {
                    for c in 0..n {
                        assert_eq!(dst_f64[r * rs + c].to_bits(), src_f64[r + c * ld].to_bits());
                        assert_eq!(dst_f32[r * rs + c].to_bits(), src_f32[r + c * ld].to_bits());
                        let gw = dst_w[r * rs + c];
                        let ww = f64::from(src_f32[r + c * ld]);
                        assert!(gw.to_bits() == ww.to_bits() || (gw.is_nan() && ww.is_nan()));
                    }
                    for c in n..rs {
                        assert_eq!(dst_f64[r * rs + c].to_bits(), canary64.to_bits());
                        assert_eq!(dst_f32[r * rs + c].to_bits(), canary32.to_bits());
                        assert_eq!(dst_w[r * rs + c].to_bits(), canary64.to_bits());
                    }
                }

                // Destination power-of-two col_stride (row_to_col into strided col-major table).
                let mut dst_col64 = vec![canary64; len];
                let rm64 = MatRef::from_strided_slice(&dst_f64, m, n, rs, 1).unwrap();
                transpose_tile_row_to_col(
                    rm64,
                    MatMut::from_strided_slice_mut(&mut dst_col64, m, n, 1, ld).unwrap(),
                )
                .unwrap();
                let mut dst_col32 = vec![canary32; len];
                let rm32 = MatRef::from_strided_slice(&dst_f32, m, n, rs, 1).unwrap();
                transpose_tile_row_to_col(
                    rm32,
                    MatMut::from_strided_slice_mut(&mut dst_col32, m, n, 1, ld).unwrap(),
                )
                .unwrap();
                for c in 0..n {
                    for r in 0..m {
                        assert_eq!(
                            dst_col64[r + c * ld].to_bits(),
                            src_f64[r + c * ld].to_bits()
                        );
                        assert_eq!(
                            dst_col32[r + c * ld].to_bits(),
                            src_f32[r + c * ld].to_bits()
                        );
                    }
                }
            }
        }
    }

    fn verify_stb_for_width<const B: usize>() {
        use super::{
            pack_row_major_to_stb_scalar, pack_row_major_to_stb_tile, unpack_stb_tile_to_row_major,
            unpack_stb_to_row_major_scalar,
        };

        let nrows_list: &[usize] = if cfg!(miri) {
            &[0, 1, 3, 4, 7, 17]
        } else {
            &[0, 1, 3, 4, 7, 17, 65]
        };
        let strides: &[usize] = if cfg!(miri) {
            &[B, B + 5, 64]
        } else {
            &[B, B + 5, 64, 65, 4096]
        };
        let pad_bits = 0x7ff0_0000_0000_0123_u64; // signaling NaN sentinel
        let guard = f64::from_bits(0xfff8_0000_dead_beef);

        for &nrows in nrows_list {
            for &row_stride in strides {
                if row_stride < B {
                    continue;
                }
                let c0_list: &[usize] = if row_stride > B {
                    &[0, 1, row_stride - B]
                } else {
                    &[0]
                };
                for &c0 in c0_list {
                    for b_len in 0..=B {
                        if c0 + b_len > row_stride {
                            continue;
                        }
                        let min_rm = if nrows == 0 {
                            0
                        } else {
                            (nrows - 1) * row_stride + c0 + b_len
                        };
                        let tile_len = nrows * B;
                        let mut src = vec![guard; min_rm];
                        for r in 0..nrows {
                            for c in 0..b_len {
                                src[r * row_stride + c0 + c] = special_f64(r * 31 + c * 13 + b_len);
                            }
                        }

                        // Tight exact-length slices + trailing guard verification.
                        let mut tile_got = vec![guard; tile_len + 3];
                        let mut tile_ref = vec![guard; tile_len + 3];
                        pack_row_major_to_stb_tile::<B>(
                            &src,
                            nrows,
                            row_stride,
                            c0,
                            b_len,
                            pad_bits,
                            &mut tile_got,
                        )
                        .unwrap();
                        if nrows > 0 && b_len == 0 {
                            for v in &mut tile_ref[..tile_len] {
                                *v = f64::from_bits(pad_bits);
                            }
                        } else if nrows > 0 {
                            pack_row_major_to_stb_scalar::<B>(
                                &src,
                                nrows,
                                row_stride,
                                c0,
                                b_len,
                                pad_bits,
                                &mut tile_ref,
                            );
                        }
                        for (g, w) in tile_got.iter().zip(&tile_ref) {
                            assert_eq!(
                                g.to_bits(),
                                w.to_bits(),
                                "pack B={B} nrows={nrows} rs={row_stride} c0={c0} b_len={b_len}"
                            );
                        }

                        // Unpack round-trip preserves exact bit patterns and untouched guards.
                        let mut dst_got = vec![guard; min_rm + 2];
                        let mut dst_ref = vec![guard; min_rm + 2];
                        unpack_stb_tile_to_row_major::<B>(
                            &tile_got[..tile_len],
                            nrows,
                            &mut dst_got[..min_rm],
                            row_stride,
                            c0,
                            b_len,
                        )
                        .unwrap();
                        if nrows > 0 && b_len > 0 {
                            unpack_stb_to_row_major_scalar::<B>(
                                &tile_got[..tile_len],
                                nrows,
                                &mut dst_ref[..min_rm],
                                row_stride,
                                c0,
                                b_len,
                            );
                        }
                        for (g, w) in dst_got.iter().zip(&dst_ref) {
                            assert_eq!(
                                g.to_bits(),
                                w.to_bits(),
                                "unpack B={B} nrows={nrows} rs={row_stride} c0={c0} b_len={b_len}"
                            );
                        }
                        for r in 0..nrows {
                            for c in 0..b_len {
                                assert_eq!(
                                    dst_got[r * row_stride + c0 + c].to_bits(),
                                    src[r * row_stride + c0 + c].to_bits()
                                );
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn stb_pack_unpack_bit_exact_and_fail_closed() {
        use super::{pack_row_major_to_stb_tile, unpack_stb_tile_to_row_major};

        verify_stb_for_width::<4>();
        verify_stb_for_width::<8>();
        verify_stb_for_width::<16>();

        // Fail-closed validation leaves destination buffers untouched.
        let mut dst = [42.0_f64; 16];
        let saved = dst;
        assert!(matches!(
            pack_row_major_to_stb_tile::<3>(&[1.0; 16], 2, 4, 0, 3, 0, &mut dst),
            Err(Error::InvalidInput { .. })
        ));
        assert!(matches!(
            unpack_stb_tile_to_row_major::<5>(&[1.0; 16], 2, &mut dst, 4, 0, 4),
            Err(Error::InvalidInput { .. })
        ));
        assert!(matches!(
            pack_row_major_to_stb_tile::<4>(&[1.0; 16], 2, 8, 0, 5, 0, &mut dst),
            Err(Error::InvalidInput { .. })
        ));
        assert!(matches!(
            pack_row_major_to_stb_tile::<4>(&[1.0; 16], 2, 4, 2, 3, 0, &mut dst),
            Err(Error::InvalidInput { .. })
        ));
        assert!(matches!(
            pack_row_major_to_stb_tile::<4>(&[1.0; 16], usize::MAX, 4, 0, 4, 0, &mut dst),
            Err(Error::InvalidInput { .. })
        ));
        assert!(matches!(
            pack_row_major_to_stb_tile::<4>(&[1.0; 16], 2, 4, usize::MAX, 1, 0, &mut dst),
            Err(Error::InvalidInput { .. })
        ));
        assert!(matches!(
            pack_row_major_to_stb_tile::<4>(&[1.0; 7], 2, 4, 0, 4, 0, &mut dst),
            Err(Error::DimensionMismatch {
                expected: 8,
                actual: 7,
                ..
            })
        ));
        assert!(matches!(
            pack_row_major_to_stb_tile::<4>(&[1.0; 8], 2, 4, 0, 4, 0, &mut dst[..7]),
            Err(Error::DimensionMismatch {
                expected: 8,
                actual: 7,
                ..
            })
        ));
        assert!(matches!(
            unpack_stb_tile_to_row_major::<4>(&[1.0; 7], 2, &mut dst, 4, 0, 4),
            Err(Error::DimensionMismatch {
                expected: 8,
                actual: 7,
                ..
            })
        ));
        assert!(matches!(
            unpack_stb_tile_to_row_major::<4>(&[1.0; 8], 2, &mut dst[..7], 4, 0, 4),
            Err(Error::DimensionMismatch {
                expected: 8,
                actual: 7,
                ..
            })
        ));
        assert_eq!(dst, saved);
    }
}
