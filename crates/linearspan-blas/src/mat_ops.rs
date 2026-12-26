//! Checked elementwise matrix operations, triangle mirroring, and compensated
//! Frobenius inner products over arbitrary strided [`MatRef`] and [`MatMut`] views.
//!
//! All in-place and `*_into` operations perform zero heap allocations, validate
//! matching dimensions, input finiteness, and output representability before
//! writing any destination entry, and preserve destination buffers untouched on
//! error.

use linearspan_core::exact::sum_triple_products;
use linearspan_core::{
    Error, Mat, MatMut, MatRef, Result, two_sum, validate_finite_mat_named,
    validate_finite_slice_named, validate_square_mat,
};

use crate::blas1::with_fma;
use crate::blas3::check_factor_size;
use crate::simd::{
    add_slices_dispatch, axpy_dispatch, mirror_lower_to_upper_fast, scal_dispatch, scan_fast_path,
    sub_slices_dispatch, try_axpy_mixed_avx2, try_checked_binary_slices_simd,
    try_commit_binary_mixed_avx2, try_dot2_4way_parts_avx2, try_dot2_strided_avx2,
    try_fused_binary_alloc_avx2, try_slice_exp_lt_avx2, try_slices_exp_lt2_avx2,
};

/// Mask clearing the IEEE-754 binary64 sign bit.
const ABS_MASK: u64 = 0x7fff_ffff_ffff_ffff;

/// Biased exponent ceiling `2046` (`|v| < 2^1023 <= 0.5 * f64::MAX`): any two operands below this
/// exponent ceiling are finite and their sum or difference cannot overflow `f64::MAX`.
const ADD_SAFE_EXP: u32 = 2046;

/// Biased exponent ceiling `2045` (`|v| < 2^1022 <= 0.25 * f64::MAX`).
const QUARTER_MAX_EXP: u32 = 2045;

/// Biased exponent ceiling `1534` (`|v| < 2^511`).
const MUL_SAFE_EXP: u32 = 1534;

/// Magnitude bits of $2^{510}$: for $|\alpha| \le 2^{510}$, $|x| < 2^{511}$, and
/// $|y| < 2^{1022}$, $|\alpha x + y| < 2^{1021} + 2^{1022} < \text{f64::MAX}$.
const SQRT_HALF_MAX_BITS: u64 = 0x5fd0_0000_0000_0000;

/// Magnitude bits of $1.0$ (`2^0`).
const ONE_BITS: u64 = 0x3ff0_0000_0000_0000;

#[derive(Clone, Copy)]
enum BinaryOp {
    Add,
    Sub,
}

impl BinaryOp {
    #[inline(always)]
    fn apply(self, a: f64, b: f64) -> f64 {
        match self {
            Self::Add => a + b,
            Self::Sub => a - b,
        }
    }

    #[inline(always)]
    const fn is_sub(self) -> bool {
        matches!(self, Self::Sub)
    }

    #[inline(always)]
    const fn name(self) -> &'static str {
        match self {
            Self::Add => "mat_add",
            Self::Sub => "mat_sub",
        }
    }
}

#[inline]
fn validate_same_shape(
    op: &str,
    lhs_name: &str,
    lhs: (usize, usize),
    rhs_name: &str,
    rhs: (usize, usize),
) -> Result<()> {
    if lhs.0 != rhs.0 {
        return Err(Error::DimensionMismatch {
            context: format!("{op} {lhs_name}.nrows vs {rhs_name}.nrows"),
            expected: lhs.0,
            actual: rhs.0,
        });
    }
    if lhs.1 != rhs.1 {
        return Err(Error::DimensionMismatch {
            context: format!("{op} {lhs_name}.ncols vs {rhs_name}.ncols"),
            expected: lhs.1,
            actual: rhs.1,
        });
    }
    Ok(())
}

#[inline]
fn slice_exp_lt(values: &[f64], exp_limit: u32) -> bool {
    if let Some(ok) = try_slice_exp_lt_avx2(values, exp_limit) {
        return ok;
    }
    let max_bits = u64::from(exp_limit) << 52;
    values
        .iter()
        .fold(true, |ok, &v| ok & ((v.to_bits() & ABS_MASK) < max_bits))
}

#[inline]
fn slices_exp_lt2(a: &[f64], exp_a: u32, b: &[f64], exp_b: u32) -> bool {
    if let Some(ok) = try_slices_exp_lt2_avx2(a, exp_a, b, exp_b) {
        return ok;
    }
    let lim_a = u64::from(exp_a) << 52;
    let lim_b = u64::from(exp_b) << 52;
    a.iter().zip(b).fold(true, |ok, (&va, &vb)| {
        ok & ((va.to_bits() & ABS_MASK) < lim_a) & ((vb.to_bits() & ABS_MASK) < lim_b)
    })
}

/// Returns `true` when every entry of `a` has biased exponent strictly `< exp_limit` (`<= 2047`).
/// Scans backwards so leading columns/rows stay cache-warm for the subsequent forward commit.
#[inline]
fn mat_exp_lt(a: MatRef<'_, f64>, exp_limit: u32) -> bool {
    if a.is_empty() {
        return true;
    }
    if let Some(flat) = a.try_as_col_major_slice() {
        return slice_exp_lt(flat, exp_limit);
    }
    if let Some(flat) = a.try_as_row_major_slice() {
        return slice_exp_lt(flat, exp_limit);
    }
    if let Some((data, cs)) = a.try_strided_col_major() {
        let nrows = a.nrows();
        return (0..a.ncols())
            .rev()
            .all(|j| slice_exp_lt(&data[j * cs..j * cs + nrows], exp_limit));
    }
    if let Some((data, rs)) = a.try_strided_row_major() {
        let ncols = a.ncols();
        return (0..a.nrows())
            .rev()
            .all(|i| slice_exp_lt(&data[i * rs..i * rs + ncols], exp_limit));
    }
    let max_bits = u64::from(exp_limit) << 52;
    let cols = if a.col_stride() == 0 { 1 } else { a.ncols() };
    let rows = if a.row_stride() == 0 { 1 } else { a.nrows() };
    for j in 0..cols {
        for i in 0..rows {
            if (a[(i, j)].to_bits() & ABS_MASK) >= max_bits {
                return false;
            }
        }
    }
    true
}

/// Zipped backward dual-matrix exponent check keeping the head of BOTH `a` and `b` hot in L1/L2/L3.
#[inline]
fn mats_exp_lt2(a: MatRef<'_, f64>, exp_a: u32, b: MatRef<'_, f64>, exp_b: u32) -> bool {
    if a.is_empty() {
        return true;
    }
    if let (Some(sa), Some(sb)) = (a.try_as_col_major_slice(), b.try_as_col_major_slice()) {
        return slices_exp_lt2(sa, exp_a, sb, exp_b);
    }
    if let (Some(sa), Some(sb)) = (a.try_as_row_major_slice(), b.try_as_row_major_slice()) {
        return slices_exp_lt2(sa, exp_a, sb, exp_b);
    }
    if let (Some((da, csa)), Some((db, csb))) =
        (a.try_strided_col_major(), b.try_strided_col_major())
    {
        let nrows = a.nrows();
        return (0..a.ncols()).rev().all(|j| {
            slices_exp_lt2(
                &da[j * csa..j * csa + nrows],
                exp_a,
                &db[j * csb..j * csb + nrows],
                exp_b,
            )
        });
    }
    if let (Some((da, rsa)), Some((db, rsb))) =
        (a.try_strided_row_major(), b.try_strided_row_major())
    {
        let ncols = a.ncols();
        return (0..a.nrows()).rev().all(|i| {
            slices_exp_lt2(
                &da[i * rsa..i * rsa + ncols],
                exp_a,
                &db[i * rsb..i * rsb + ncols],
                exp_b,
            )
        });
    }
    mat_exp_lt(a, exp_a) && mat_exp_lt(b, exp_b)
}

#[cold]
fn preflight_binary_slow(a: MatRef<'_, f64>, b: MatRef<'_, f64>, op: BinaryOp) -> Result<()> {
    validate_finite_mat_named("a", a)?;
    validate_finite_mat_named("b", b)?;
    let cols = if a.col_stride() == 0 && b.col_stride() == 0 {
        1
    } else {
        a.ncols()
    };
    let rows = if a.row_stride() == 0 && b.row_stride() == 0 {
        1
    } else {
        a.nrows()
    };
    for j in 0..cols {
        for i in 0..rows {
            if !op.apply(a[(i, j)], b[(i, j)]).is_finite() {
                return Err(Error::NumericalInstability {
                    detail: format!("{} entry overflowed f64::MAX", op.name()),
                });
            }
        }
    }
    Ok(())
}

#[inline]
fn preflight_binary(a: MatRef<'_, f64>, b: MatRef<'_, f64>, op: BinaryOp) -> Result<()> {
    if mats_exp_lt2(a, ADD_SAFE_EXP, b, ADD_SAFE_EXP) {
        return Ok(());
    }
    preflight_binary_slow(a, b, op)
}

#[inline]
fn commit_binary_slices(dst: &mut [f64], a: &[f64], b: &[f64], op: BinaryOp) {
    match op {
        BinaryOp::Add => add_slices_dispatch(dst, a, b),
        BinaryOp::Sub => sub_slices_dispatch(dst, a, b),
    }
}

fn commit_binary(mut dst: MatMut<'_, f64>, a: MatRef<'_, f64>, b: MatRef<'_, f64>, op: BinaryOp) {
    if dst.is_empty() {
        return;
    }
    if let (Some(d), Some(sa), Some(sb)) = (
        dst.try_as_col_major_slice_mut(),
        a.try_as_col_major_slice(),
        b.try_as_col_major_slice(),
    ) {
        commit_binary_slices(d, sa, sb, op);
        return;
    }
    if let (Some(d), Some(sa), Some(sb)) = (
        dst.try_as_row_major_slice_mut(),
        a.try_as_row_major_slice(),
        b.try_as_row_major_slice(),
    ) {
        commit_binary_slices(d, sa, sb, op);
        return;
    }
    let (nrows, ncols) = dst.shape();
    if dst.is_col_major()
        && let (Some((da, csa)), Some((db, csb))) =
            (a.try_strided_col_major(), b.try_strided_col_major())
    {
        for j in 0..ncols {
            let sa = &da[j * csa..j * csa + nrows];
            let sb = &db[j * csb..j * csb + nrows];
            if let Some(dcol) = dst.col_slice_mut(0, j, nrows) {
                commit_binary_slices(dcol, sa, sb, op);
            } else {
                for i in 0..nrows {
                    dst[(i, j)] = op.apply(sa[i], sb[i]);
                }
            }
        }
        return;
    }
    if dst.is_row_major()
        && let (Some((da, rsa)), Some((db, rsb))) =
            (a.try_strided_row_major(), b.try_strided_row_major())
    {
        for i in 0..nrows {
            let sa = &da[i * rsa..i * rsa + ncols];
            let sb = &db[i * rsb..i * rsb + ncols];
            if let Some(drow) = dst.row_slice_mut(i, 0, ncols) {
                commit_binary_slices(drow, sa, sb, op);
            } else {
                for j in 0..ncols {
                    dst[(i, j)] = op.apply(sa[j], sb[j]);
                }
            }
        }
        return;
    }
    if try_commit_binary_mixed_avx2(&mut dst, a, b, op.is_sub()) {
        return;
    }
    if dst.row_stride() <= dst.col_stride() {
        for j in 0..ncols {
            for i in 0..nrows {
                dst[(i, j)] = op.apply(a[(i, j)], b[(i, j)]);
            }
        }
    } else {
        for i in 0..nrows {
            for j in 0..ncols {
                dst[(i, j)] = op.apply(a[(i, j)], b[(i, j)]);
            }
        }
    }
}

#[inline]
fn flat_checked_binary<const SUB: bool>(d: &mut [f64], sa: &[f64], sb: &[f64]) -> bool {
    if let Some(ok) = try_checked_binary_slices_simd::<SUB>(d, sa, sb) {
        return ok;
    }
    #[cfg(all(feature = "simd", target_arch = "aarch64"))]
    {
        if !slices_exp_lt2(sa, ADD_SAFE_EXP, sb, ADD_SAFE_EXP) {
            return false;
        }
        if SUB {
            sub_slices_dispatch(d, sa, sb);
        } else {
            add_slices_dispatch(d, sa, sb);
        }
        true
    }
    #[cfg(not(all(feature = "simd", target_arch = "aarch64")))]
    {
        const ADD_LIM: u64 = (ADD_SAFE_EXP as u64) << 52;
        let ok = sa.iter().zip(sb).fold(true, |acc, (&u, &v)| {
            acc & ((u.to_bits() & ABS_MASK) < ADD_LIM) & ((v.to_bits() & ABS_MASK) < ADD_LIM)
        });
        if !ok {
            return false;
        }
        let n = d.len().min(sa.len()).min(sb.len());
        let (cd, rd) = d[..n].as_chunks_mut::<4>();
        let (ca, ra) = sa[..n].as_chunks::<4>();
        let (cb, rb) = sb[..n].as_chunks::<4>();
        for ((dc, x), y) in cd.iter_mut().zip(ca).zip(cb) {
            if SUB {
                dc[0] = x[0] - y[0];
                dc[1] = x[1] - y[1];
                dc[2] = x[2] - y[2];
                dc[3] = x[3] - y[3];
            } else {
                dc[0] = x[0] + y[0];
                dc[1] = x[1] + y[1];
                dc[2] = x[2] + y[2];
                dc[3] = x[3] + y[3];
            }
        }
        for ((dv, &x), &y) in rd.iter_mut().zip(ra).zip(rb) {
            *dv = if SUB { x - y } else { x + y };
        }
        true
    }
}

#[inline]
fn try_flat_binary_into<const SUB: bool>(
    dst: &mut MatMut<'_, f64>,
    a: MatRef<'_, f64>,
    b: MatRef<'_, f64>,
) -> Option<bool> {
    if let (Some(d), Some(sa), Some(sb)) = (
        dst.try_as_col_major_slice_mut(),
        a.try_as_col_major_slice(),
        b.try_as_col_major_slice(),
    ) {
        return Some(flat_checked_binary::<SUB>(d, sa, sb));
    }
    if let (Some(d), Some(sa), Some(sb)) = (
        dst.try_as_row_major_slice_mut(),
        a.try_as_row_major_slice(),
        b.try_as_row_major_slice(),
    ) {
        return Some(flat_checked_binary::<SUB>(d, sa, sb));
    }
    None
}

fn mat_binary_alloc(a: MatRef<'_, f64>, b: MatRef<'_, f64>, op: BinaryOp) -> Result<Mat<f64>> {
    validate_same_shape(op.name(), "a", a.shape(), "b", b.shape())?;
    check_factor_size(a)?;
    if a.is_empty() {
        return Mat::<f64>::try_zeros(a.nrows(), a.ncols());
    }
    if let (Some(sa), Some(sb)) = (a.try_as_col_major_slice(), b.try_as_col_major_slice()) {
        let mut out = Mat::<f64>::try_zeros(a.nrows(), a.ncols())?;
        if let Some(d) = out.try_as_col_major_slice_mut() {
            match try_fused_binary_alloc_avx2(d, sa, sb, op.is_sub()) {
                Some(true) => return Ok(out),
                Some(false) => {}
                None => {
                    let mut ok = true;
                    for ((dst_v, &x), &y) in d.iter_mut().zip(sa).zip(sb) {
                        let r = op.apply(x, y);
                        ok &= r.is_finite();
                        *dst_v = r;
                    }
                    if ok {
                        return Ok(out);
                    }
                }
            }
        }
        preflight_binary_slow(a, b, op)?;
        commit_binary(out.as_mut(), a, b, op);
        return Ok(out);
    }
    preflight_binary(a, b, op)?;
    let mut out = Mat::<f64>::try_zeros(a.nrows(), a.ncols())?;
    commit_binary(out.as_mut(), a, b, op);
    Ok(out)
}

/// Compute the checked elementwise matrix sum $D \leftarrow A + B$ into `dst` with
/// zero heap allocations.
///
/// Pre-existing entries in `dst` (including `NaN` or `±Inf` in uninitialized scratch
/// buffers) are not read and are overwritten on success. If any validation check fails,
/// `dst` is left completely unmodified.
///
/// # Examples
///
/// ```
/// use linearspan_blas::mat_add_into;
/// use linearspan_core::Mat;
///
/// let a = Mat::from_fn(2, 2, |i, j| (i + j) as f64);
/// let b = Mat::from_fn_row_major(2, 2, |i, j| 10.0 * (i * 2 + j + 1) as f64);
/// let mut dst = Mat::from_fn(2, 2, |_, _| f64::NAN);
/// mat_add_into(dst.as_mut(), a.as_ref(), b.as_ref())?;
/// assert_eq!(dst[(0, 0)], 10.0);
/// assert_eq!(dst[(1, 1)], 42.0);
/// # Ok::<(), linearspan_core::Error>(())
/// ```
///
/// # Errors
///
/// Returns [`Error::DimensionMismatch`] if `a`, `b`, and `dst` do not share identical
/// `(nrows, ncols)` dimensions, [`Error::InvalidInput`] if the logical matrix byte count
/// overflows `usize`, [`Error::NonFiniteInput`] at the earliest canonical column-major
/// offset in `a` then `b`, or [`Error::NumericalInstability`] if any sum `a[(i, j)] + b[(i, j)]`
/// overflows `f64::MAX`.
pub fn mat_add_into(
    mut dst: MatMut<'_, f64>,
    a: MatRef<'_, f64>,
    b: MatRef<'_, f64>,
) -> Result<()> {
    validate_same_shape("mat_add_into", "a", a.shape(), "b", b.shape())?;
    validate_same_shape("mat_add_into", "a", a.shape(), "dst", dst.shape())?;
    check_factor_size(a)?;
    if dst.is_empty() {
        return Ok(());
    }
    match try_flat_binary_into::<false>(&mut dst, a, b) {
        Some(true) => return Ok(()),
        Some(false) => {
            preflight_binary_slow(a, b, BinaryOp::Add)?;
            commit_binary(dst, a, b, BinaryOp::Add);
            return Ok(());
        }
        None => {}
    }
    preflight_binary(a, b, BinaryOp::Add)?;
    commit_binary(dst, a, b, BinaryOp::Add);
    Ok(())
}

/// Allocate and return the checked elementwise matrix sum $A + B$.
///
/// # Examples
///
/// ```
/// use linearspan_blas::mat_add;
/// use linearspan_core::{Error, Mat};
///
/// let a = Mat::from_fn(2, 3, |i, j| (i + j) as f64);
/// let b = Mat::from_fn(2, 3, |_, _| 1.5);
/// let sum = mat_add(a.as_ref(), b.as_ref())?;
/// assert_eq!(sum[(1, 2)], 4.5);
///
/// let huge = Mat::from_fn(1, 1, |_, _| f64::MAX);
/// assert!(matches!(
///     mat_add(huge.as_ref(), huge.as_ref()),
///     Err(Error::NumericalInstability { .. })
/// ));
/// # Ok::<(), Error>(())
/// ```
///
/// # Errors
///
/// Returns [`Error::DimensionMismatch`] if `a.shape() != b.shape()`,
/// [`Error::InvalidInput`] if the logical byte count overflows `usize`,
/// [`Error::NonFiniteInput`] at the earliest canonical column-major offset in `a` then `b`,
/// [`Error::NumericalInstability`] if any entry overflows `f64::MAX`, or
/// [`Error::AllocationFailed`] if output allocation fails.
pub fn mat_add(a: MatRef<'_, f64>, b: MatRef<'_, f64>) -> Result<Mat<f64>> {
    mat_binary_alloc(a, b, BinaryOp::Add)
}

/// Compute the checked elementwise matrix difference $D \leftarrow A - B$ into `dst` with
/// zero heap allocations.
///
/// Pre-existing entries in `dst` (including `NaN` or `±Inf` in uninitialized scratch
/// buffers) are not read and are overwritten on success. If any validation check fails,
/// `dst` is left completely unmodified.
///
/// # Examples
///
/// ```
/// use linearspan_blas::mat_sub_into;
/// use linearspan_core::Mat;
///
/// let a = Mat::from_fn(2, 2, |i, j| 10.0 * (i + j + 1) as f64);
/// let b = Mat::from_fn(2, 2, |i, j| (i + j + 1) as f64);
/// let mut dst = Mat::from_fn(2, 2, |_, _| f64::NAN);
/// mat_sub_into(dst.as_mut(), a.as_ref(), b.as_ref())?;
/// assert_eq!(dst[(0, 0)], 9.0);
/// assert_eq!(dst[(1, 1)], 27.0);
/// # Ok::<(), linearspan_core::Error>(())
/// ```
///
/// # Errors
///
/// Returns [`Error::DimensionMismatch`] if `a`, `b`, and `dst` do not share identical
/// `(nrows, ncols)` dimensions, [`Error::InvalidInput`] if the logical matrix byte count
/// overflows `usize`, [`Error::NonFiniteInput`] at the earliest canonical column-major
/// offset in `a` then `b`, or [`Error::NumericalInstability`] if any difference
/// `a[(i, j)] - b[(i, j)]` overflows `f64::MAX`.
pub fn mat_sub_into(
    mut dst: MatMut<'_, f64>,
    a: MatRef<'_, f64>,
    b: MatRef<'_, f64>,
) -> Result<()> {
    validate_same_shape("mat_sub_into", "a", a.shape(), "b", b.shape())?;
    validate_same_shape("mat_sub_into", "a", a.shape(), "dst", dst.shape())?;
    check_factor_size(a)?;
    if dst.is_empty() {
        return Ok(());
    }
    match try_flat_binary_into::<true>(&mut dst, a, b) {
        Some(true) => return Ok(()),
        Some(false) => {
            preflight_binary_slow(a, b, BinaryOp::Sub)?;
            commit_binary(dst, a, b, BinaryOp::Sub);
            return Ok(());
        }
        None => {}
    }
    preflight_binary(a, b, BinaryOp::Sub)?;
    commit_binary(dst, a, b, BinaryOp::Sub);
    Ok(())
}

/// Allocate and return the checked elementwise matrix difference $A - B$.
///
/// # Examples
///
/// ```
/// use linearspan_blas::mat_sub;
/// use linearspan_core::Mat;
///
/// let a = Mat::from_fn(2, 2, |i, j| 5.0 + (i + j) as f64);
/// let b = Mat::from_fn(2, 2, |_, _| 2.0);
/// let diff = mat_sub(a.as_ref(), b.as_ref())?;
/// assert_eq!(diff[(0, 0)], 3.0);
/// assert_eq!(diff[(1, 1)], 5.0);
/// # Ok::<(), linearspan_core::Error>(())
/// ```
///
/// # Errors
///
/// Returns [`Error::DimensionMismatch`] if `a.shape() != b.shape()`,
/// [`Error::InvalidInput`] if the logical byte count overflows `usize`,
/// [`Error::NonFiniteInput`] at the earliest canonical column-major offset in `a` then `b`,
/// [`Error::NumericalInstability`] if any entry overflows `f64::MAX`, or
/// [`Error::AllocationFailed`] if output allocation fails.
pub fn mat_sub(a: MatRef<'_, f64>, b: MatRef<'_, f64>) -> Result<Mat<f64>> {
    mat_binary_alloc(a, b, BinaryOp::Sub)
}

/// Update `y` in place via $Y \leftarrow \alpha X + Y$ using fused multiply-add with
/// zero heap allocations.
///
/// Validates matching dimensions, input finiteness across `alpha`, `x`, and `y`, and
/// result finiteness across all entries before writing any element of `y`. When
/// `alpha == 0.0`, `x` and `y` are still validated to be finite and `y` is left unchanged.
///
/// # Examples
///
/// ```
/// use linearspan_blas::mat_axpy_in_place;
/// use linearspan_core::Mat;
///
/// let x = Mat::from_fn(2, 2, |i, j| (i + j + 1) as f64);
/// let mut y = Mat::from_fn(2, 2, |_, _| 10.0);
/// mat_axpy_in_place(-2.0, x.as_ref(), y.as_mut())?;
/// assert_eq!(y[(0, 0)], 8.0);
/// assert_eq!(y[(1, 1)], 4.0);
/// # Ok::<(), linearspan_core::Error>(())
/// ```
///
/// # Errors
///
/// Returns [`Error::DimensionMismatch`] if `x.shape() != y.shape()`,
/// [`Error::InvalidInput`] if the logical byte count overflows `usize`,
/// [`Error::NonFiniteInput`] if `alpha` or any entry of `x` or `y` is non-finite
/// (reporting canonical column-major offsets), or [`Error::NumericalInstability`] if any
/// updated entry overflows `f64::MAX`.
pub fn mat_axpy_in_place(alpha: f64, x: MatRef<'_, f64>, mut y: MatMut<'_, f64>) -> Result<()> {
    validate_same_shape("mat_axpy_in_place", "x", x.shape(), "y", y.shape())?;
    check_factor_size(x)?;
    validate_finite_slice_named("alpha", &[alpha])?;
    if y.is_empty() {
        return Ok(());
    }

    let alpha_abs_bits = alpha.to_bits() & ABS_MASK;
    let safe_fast = if alpha_abs_bits <= ONE_BITS {
        mats_exp_lt2(x, QUARTER_MAX_EXP, y.as_ref(), QUARTER_MAX_EXP)
    } else if alpha_abs_bits <= SQRT_HALF_MAX_BITS {
        mats_exp_lt2(x, MUL_SAFE_EXP, y.as_ref(), QUARTER_MAX_EXP)
    } else {
        false
    };
    if !safe_fast {
        validate_finite_mat_named("x", x)?;
        validate_finite_mat_named("y", y.as_ref())?;
        if alpha != 0.0 {
            let y_ref = y.as_ref();
            let (nrows, ncols) = y_ref.shape();
            let ok = with_fma(|| {
                for j in 0..ncols {
                    for i in 0..nrows {
                        if !alpha.mul_add(x[(i, j)], y_ref[(i, j)]).is_finite() {
                            return false;
                        }
                    }
                }
                true
            });
            if !ok {
                return Err(Error::NumericalInstability {
                    detail: "mat_axpy_in_place entry overflowed f64::MAX".to_owned(),
                });
            }
        }
    }

    if alpha == 0.0 {
        return Ok(());
    }
    if let (Some(sx), Some(sy)) = (x.try_as_col_major_slice(), y.try_as_col_major_slice_mut()) {
        axpy_dispatch(alpha, sx, sy);
        return Ok(());
    }
    if let (Some(sx), Some(sy)) = (x.try_as_row_major_slice(), y.try_as_row_major_slice_mut()) {
        axpy_dispatch(alpha, sx, sy);
        return Ok(());
    }
    let (nrows, ncols) = y.shape();
    if y.is_col_major()
        && let Some((dx, csx)) = x.try_strided_col_major()
    {
        if y.col_slice_mut(0, ncols - 1, nrows).is_some() {
            for j in 0..ncols {
                let sx = &dx[j * csx..j * csx + nrows];
                if let Some(sy) = y.col_slice_mut(0, j, nrows) {
                    axpy_dispatch(alpha, sx, sy);
                }
            }
        } else {
            with_fma(
                #[inline(always)]
                || {
                    for j in 0..ncols {
                        let sx = &dx[j * csx..j * csx + nrows];
                        for (i, &xv) in sx.iter().enumerate() {
                            y[(i, j)] = alpha.mul_add(xv, y[(i, j)]);
                        }
                    }
                },
            );
        }
        return Ok(());
    }
    if y.is_row_major()
        && let Some((dx, rsx)) = x.try_strided_row_major()
    {
        if y.row_slice_mut(nrows - 1, 0, ncols).is_some() {
            for i in 0..nrows {
                let sx = &dx[i * rsx..i * rsx + ncols];
                if let Some(sy) = y.row_slice_mut(i, 0, ncols) {
                    axpy_dispatch(alpha, sx, sy);
                }
            }
        } else {
            with_fma(
                #[inline(always)]
                || {
                    for i in 0..nrows {
                        let sx = &dx[i * rsx..i * rsx + ncols];
                        for (j, &xv) in sx.iter().enumerate() {
                            y[(i, j)] = alpha.mul_add(xv, y[(i, j)]);
                        }
                    }
                },
            );
        }
        return Ok(());
    }
    if try_axpy_mixed_avx2(alpha, x, &mut y) {
        return Ok(());
    }
    let col_order = y.row_stride() <= y.col_stride();
    with_fma(|| {
        if col_order {
            for j in 0..ncols {
                for i in 0..nrows {
                    y[(i, j)] = alpha.mul_add(x[(i, j)], y[(i, j)]);
                }
            }
        } else {
            for i in 0..nrows {
                for j in 0..ncols {
                    y[(i, j)] = alpha.mul_add(x[(i, j)], y[(i, j)]);
                }
            }
        }
    });
    Ok(())
}

/// Scale `a` in place via $A \leftarrow \alpha A$ with zero heap allocations.
///
/// Validates input finiteness across `alpha` and `a` as well as product finiteness
/// across all entries before mutating `a`.
///
/// # Examples
///
/// ```
/// use linearspan_blas::mat_scal_in_place;
/// use linearspan_core::Mat;
///
/// let mut a = Mat::from_fn(2, 2, |i, j| (i * 2 + j + 1) as f64);
/// mat_scal_in_place(0.5, a.as_mut())?;
/// assert_eq!(a[(0, 0)], 0.5);
/// assert_eq!(a[(1, 1)], 2.0);
/// # Ok::<(), linearspan_core::Error>(())
/// ```
///
/// # Errors
///
/// Returns [`Error::InvalidInput`] if the logical byte count overflows `usize`,
/// [`Error::NonFiniteInput`] if `alpha` or any entry of `a` is non-finite (reporting
/// canonical column-major offsets), or [`Error::NumericalInstability`] if any scaled
/// entry overflows `f64::MAX`.
pub fn mat_scal_in_place(alpha: f64, mut a: MatMut<'_, f64>) -> Result<()> {
    check_factor_size(a.as_ref())?;
    validate_finite_slice_named("alpha", &[alpha])?;
    if a.is_empty() {
        return Ok(());
    }

    let alpha_abs_bits = alpha.to_bits() & ABS_MASK;
    let safe_a_exp = if alpha_abs_bits <= ONE_BITS {
        2047_u32
    } else {
        // alpha_biased is in 1023..=2046, so |alpha| < 2^(alpha_biased - 1022).
        // Requiring biased exponent < (3068 - alpha_biased) (|a| < 2^(2045 - alpha_biased))
        // guarantees |alpha * a| < 2^1023 < f64::MAX.
        (3068 - (alpha_abs_bits >> 52)) as u32
    };
    if !mat_exp_lt(a.as_ref(), safe_a_exp) {
        let a_ref = a.as_ref();
        validate_finite_mat_named("a", a_ref)?;
        for j in 0..a_ref.ncols() {
            for i in 0..a_ref.nrows() {
                if !(alpha * a_ref[(i, j)]).is_finite() {
                    return Err(Error::NumericalInstability {
                        detail: "mat_scal_in_place entry overflowed f64::MAX".to_owned(),
                    });
                }
            }
        }
    }

    if alpha == 1.0 {
        return Ok(());
    }
    if let Some(sa) = a.try_as_col_major_slice_mut() {
        scal_dispatch(alpha, sa);
        return Ok(());
    }
    if let Some(sa) = a.try_as_row_major_slice_mut() {
        scal_dispatch(alpha, sa);
        return Ok(());
    }
    let (nrows, ncols) = a.shape();
    if a.is_col_major() {
        for j in 0..ncols {
            if let Some(col) = a.col_slice_mut(0, j, nrows) {
                scal_dispatch(alpha, col);
            } else {
                for i in 0..nrows {
                    a[(i, j)] *= alpha;
                }
            }
        }
        return Ok(());
    }
    if a.is_row_major() {
        for i in 0..nrows {
            if let Some(row) = a.row_slice_mut(i, 0, ncols) {
                scal_dispatch(alpha, row);
            } else {
                for j in 0..ncols {
                    a[(i, j)] *= alpha;
                }
            }
        }
        return Ok(());
    }
    if a.row_stride() <= a.col_stride() {
        for j in 0..ncols {
            for i in 0..nrows {
                a[(i, j)] *= alpha;
            }
        }
    } else {
        for i in 0..nrows {
            for j in 0..ncols {
                a[(i, j)] *= alpha;
            }
        }
    }
    Ok(())
}

/// Mirror the lower triangle ($i \ge j$) of a square matrix onto its strict upper
/// triangle ($i < j$) in place so `a[(i, j)].to_bits() == a[(j, i)].to_bits()`.
///
/// Validates only the active lower triangle ($i \ge j$) before modifying `a`; any
/// pre-existing `NaN` or infinite values in the strict upper triangle ($i < j$) are
/// ignored and overwritten on success, or preserved untouched if validation fails.
///
/// # Examples
///
/// ```
/// use linearspan_blas::mirror_lower_to_upper_in_place;
/// use linearspan_core::Mat;
///
/// let mut a = Mat::from_fn(2, 2, |i, j| match (i, j) {
///     (0, 1) => f64::NAN,
///     (1, 0) => -3.5,
///     (i, _) => (i + 1) as f64,
/// });
/// mirror_lower_to_upper_in_place(a.as_mut())?;
/// assert_eq!(a[(0, 1)].to_bits(), a[(1, 0)].to_bits());
/// assert_eq!(a[(0, 1)], -3.5);
/// # Ok::<(), linearspan_core::Error>(())
/// ```
///
/// # Errors
///
/// Returns [`Error::DimensionMismatch`] if `a` is not square,
/// [`Error::InvalidInput`] if the logical byte count overflows `usize`, or
/// [`Error::NonFiniteInput`] at the earliest canonical column-major offset `j * n + i`
/// in the lower triangle ($i \ge j$) that is `NaN` or infinite.
pub fn mirror_lower_to_upper_in_place(mut a: MatMut<'_, f64>) -> Result<()> {
    let n = validate_square_mat(a.as_ref())?;
    check_factor_size(a.as_ref())?;
    let a_ref = a.as_ref();
    if !scan_fast_path::<false>(a_ref, true) {
        for j in 0..n {
            let col_tail = a_ref.submatrix(j, j, n - j, 1)?;
            validate_finite_mat_named("a", col_tail).map_err(|err| match err {
                Error::NonFiniteInput { name, index } => Error::NonFiniteInput {
                    name,
                    index: j * n + j + index,
                },
                other => other,
            })?;
        }
    }
    mirror_lower_to_upper_fast(&mut a);
    Ok(())
}

/// Mirror the upper triangle ($i \le j$) of a square matrix onto its strict lower
/// triangle ($i > j$) in place so `a[(i, j)].to_bits() == a[(j, i)].to_bits()`.
///
/// Validates only the active upper triangle ($i \le j$) before modifying `a`; any
/// pre-existing `NaN` or infinite values in the strict lower triangle ($i > j$) are
/// ignored and overwritten on success, or preserved untouched if validation fails.
///
/// # Examples
///
/// ```
/// use linearspan_blas::mirror_upper_to_lower_in_place;
/// use linearspan_core::Mat;
///
/// let mut a = Mat::from_fn(2, 2, |i, j| match (i, j) {
///     (0, 1) => 4.25,
///     (1, 0) => f64::NAN,
///     (i, _) => (i + 1) as f64,
/// });
/// mirror_upper_to_lower_in_place(a.as_mut())?;
/// assert_eq!(a[(1, 0)].to_bits(), a[(0, 1)].to_bits());
/// assert_eq!(a[(1, 0)], 4.25);
/// # Ok::<(), linearspan_core::Error>(())
/// ```
///
/// # Errors
///
/// Returns [`Error::DimensionMismatch`] if `a` is not square,
/// [`Error::InvalidInput`] if the logical byte count overflows `usize`, or
/// [`Error::NonFiniteInput`] at the earliest canonical column-major offset `j * n + i`
/// in the upper triangle ($i \le j$) that is `NaN` or infinite.
pub fn mirror_upper_to_lower_in_place(a: MatMut<'_, f64>) -> Result<()> {
    let n = validate_square_mat(a.as_ref())?;
    check_factor_size(a.as_ref())?;
    let a_ref = a.as_ref();
    if !scan_fast_path::<false>(a_ref.transpose(), true) {
        for j in 0..n {
            let col_head = a_ref.submatrix(0, j, j + 1, 1)?;
            validate_finite_mat_named("a", col_head).map_err(|err| match err {
                Error::NonFiniteInput { name, index } => Error::NonFiniteInput {
                    name,
                    index: j * n + index,
                },
                other => other,
            })?;
        }
    }
    let mut at = a.transpose_mut();
    mirror_lower_to_upper_fast(&mut at);
    Ok(())
}

#[inline(always)]
fn dot2_step(s: &mut f64, c: &mut f64, m: &mut f64, x: f64, y: f64) {
    let p = x * y;
    let ep = x.mul_add(y, -p);
    let t = *s + p;
    let v = t - *s;
    let es = (*s - (t - v)) + (p - v);
    *s = t;
    *c += ep + es;
    *m += p.abs();
}

#[inline(always)]
fn merge_dot2(left: (f64, f64), right: (f64, f64)) -> (f64, f64) {
    let s = left.0 + right.0;
    let v = s - left.0;
    let e = (left.0 - (s - v)) + (right.0 - v);
    (s, (left.1 + right.1) + e)
}

struct Dot2Accum {
    s: [f64; 4],
    c: [f64; 4],
    m: [f64; 4],
    tail_lane: usize,
}

impl Dot2Accum {
    #[inline(always)]
    const fn new() -> Self {
        Self {
            s: [0.0; 4],
            c: [0.0; 4],
            m: [0.0; 4],
            tail_lane: 0,
        }
    }

    #[inline(always)]
    fn add_slices(&mut self, a: &[f64], b: &[f64]) {
        let (chunks_a, rem_a) = a.as_chunks::<4>();
        let (chunks_b, rem_b) = b.as_chunks::<4>();
        for (ca, cb) in chunks_a.iter().zip(chunks_b) {
            for k in 0..4 {
                dot2_step(&mut self.s[k], &mut self.c[k], &mut self.m[k], ca[k], cb[k]);
            }
        }
        for (&x, &y) in rem_a.iter().zip(rem_b) {
            let lane = self.tail_lane;
            self.tail_lane = (lane + 1) & 3;
            dot2_step(
                &mut self.s[lane],
                &mut self.c[lane],
                &mut self.m[lane],
                x,
                y,
            );
        }
    }

    #[inline(always)]
    fn finish(self) -> ((f64, f64), f64) {
        let l01 = merge_dot2((self.s[0], self.c[0]), (self.s[1], self.c[1]));
        let l23 = merge_dot2((self.s[2], self.c[2]), (self.s[3], self.c[3]));
        let merged = merge_dot2(l01, l23);
        let mag = (self.m[0] + self.m[1]) + (self.m[2] + self.m[3]);
        (merged, mag)
    }
}

fn dot2_matrix(a: MatRef<'_, f64>, b: MatRef<'_, f64>) -> ((f64, f64), f64) {
    let mut acc = Dot2Accum::new();
    if let (Some(sa), Some(sb)) = (a.try_as_col_major_slice(), b.try_as_col_major_slice()) {
        acc.add_slices(sa, sb);
        return acc.finish();
    }
    if let (Some(sa), Some(sb)) = (a.try_as_row_major_slice(), b.try_as_row_major_slice()) {
        acc.add_slices(sa, sb);
        return acc.finish();
    }
    let (nrows, ncols) = a.shape();
    if let (Some((da, csa)), Some((db, csb))) =
        (a.try_strided_col_major(), b.try_strided_col_major())
    {
        for j in 0..ncols {
            acc.add_slices(&da[j * csa..j * csa + nrows], &db[j * csb..j * csb + nrows]);
        }
        return acc.finish();
    }
    if let (Some((da, rsa)), Some((db, rsb))) =
        (a.try_strided_row_major(), b.try_strided_row_major())
    {
        for i in 0..nrows {
            acc.add_slices(&da[i * rsa..i * rsa + ncols], &db[i * rsb..i * rsb + ncols]);
        }
        return acc.finish();
    }

    const TILE: usize = 32;
    for j0 in (0..ncols).step_by(TILE) {
        let j_end = (j0 + TILE).min(ncols);
        for i0 in (0..nrows).step_by(TILE) {
            let i_end = (i0 + TILE).min(nrows);
            for j in j0..j_end {
                let mut i = i0;
                while i + 4 <= i_end {
                    dot2_step(
                        &mut acc.s[0],
                        &mut acc.c[0],
                        &mut acc.m[0],
                        a[(i, j)],
                        b[(i, j)],
                    );
                    dot2_step(
                        &mut acc.s[1],
                        &mut acc.c[1],
                        &mut acc.m[1],
                        a[(i + 1, j)],
                        b[(i + 1, j)],
                    );
                    dot2_step(
                        &mut acc.s[2],
                        &mut acc.c[2],
                        &mut acc.m[2],
                        a[(i + 2, j)],
                        b[(i + 2, j)],
                    );
                    dot2_step(
                        &mut acc.s[3],
                        &mut acc.c[3],
                        &mut acc.m[3],
                        a[(i + 3, j)],
                        b[(i + 3, j)],
                    );
                    i += 4;
                }
                while i < i_end {
                    let lane = acc.tail_lane;
                    acc.tail_lane = (lane + 1) & 3;
                    dot2_step(
                        &mut acc.s[lane],
                        &mut acc.c[lane],
                        &mut acc.m[lane],
                        a[(i, j)],
                        b[(i, j)],
                    );
                    i += 1;
                }
            }
        }
    }
    acc.finish()
}

fn disjoint_zero_support(a: MatRef<'_, f64>, b: MatRef<'_, f64>) -> bool {
    if let (Some(sa), Some(sb)) = (a.try_as_col_major_slice(), b.try_as_col_major_slice()) {
        return sa
            .iter()
            .zip(sb)
            .fold(true, |ok, (&x, &y)| ok & ((x == 0.0) | (y == 0.0)));
    }
    if let (Some(sa), Some(sb)) = (a.try_as_row_major_slice(), b.try_as_row_major_slice()) {
        return sa
            .iter()
            .zip(sb)
            .fold(true, |ok, (&x, &y)| ok & ((x == 0.0) | (y == 0.0)));
    }
    for j in 0..a.ncols() {
        for i in 0..a.nrows() {
            if a[(i, j)] != 0.0 && b[(i, j)] != 0.0 {
                return false;
            }
        }
    }
    true
}

fn frobenius_inner_fast(a: MatRef<'_, f64>, b: MatRef<'_, f64>, len: usize) -> Option<f64> {
    // Keep per-lane step count strictly below 2^26 so `steps * f64::EPSILON < 2^-26`.
    if len >= 268_435_440 {
        return None;
    }
    let simd_res = if let (Some(sa), Some(sb)) =
        (a.try_as_col_major_slice(), b.try_as_col_major_slice())
    {
        try_dot2_4way_parts_avx2(sa, sb)
    } else if let (Some(sa), Some(sb)) = (a.try_as_row_major_slice(), b.try_as_row_major_slice()) {
        try_dot2_4way_parts_avx2(sa, sb)
    } else if let (Some((da, csa)), Some((db, csb))) =
        (a.try_strided_col_major(), b.try_strided_col_major())
    {
        try_dot2_strided_avx2(da, csa, db, csb, a.ncols(), a.nrows())
    } else if let (Some((da, rsa)), Some((db, rsb))) =
        (a.try_strided_row_major(), b.try_strided_row_major())
    {
        try_dot2_strided_avx2(da, rsa, db, rsb, a.nrows(), a.ncols())
    } else {
        None
    };
    let ((sum, comp), mag) = simd_res.unwrap_or_else(|| {
        with_fma(
            #[inline(always)]
            || dot2_matrix(a, b),
        )
    });
    let (total, rem) = two_sum(sum, comp);

    const MIN: f64 = f64::from_bits((1023 - 900) << 52);
    const MAX: f64 = f64::from_bits((1023 + 960) << 52);
    let abs_total = total.abs();
    if (MIN..=MAX).contains(&abs_total) {
        let steps = (len / 4 + 4) as f64;
        let eps = steps * f64::EPSILON;
        let eb = 4.0 * (eps * eps) * mag + (len as f64) * f64::from_bits(1);
        let half_up = 0.5 * (total.next_up() - total);
        let half_down = 0.5 * (total - total.next_down());
        // Certify that the exact real inner product cannot reach or cross either
        // adjacent IEEE-754 midpoint, guaranteeing 0-ULP agreement across all layouts.
        if eb <= 0.25 * half_up.min(half_down) && eb < half_up - rem && eb < half_down + rem {
            return Some(total);
        }
    }
    if total == 0.0 && mag == 0.0 && disjoint_zero_support(a, b) {
        return Some(0.0);
    }
    None
}

#[cold]
fn recover_frobenius_inner(a: MatRef<'_, f64>, b: MatRef<'_, f64>) -> Result<f64> {
    validate_finite_mat_named("a", a)?;
    validate_finite_mat_named("b", b)?;
    let (nrows, ncols) = a.shape();
    sum_triple_products(
        (0..ncols).flat_map(|j| (0..nrows).map(move |i| [a[(i, j)], b[(i, j)], 1.0])),
    )
}

/// Compute the Frobenius inner product $\langle A, B \rangle_F = \operatorname{tr}(A^\top B) = \sum_{i,j} A_{ij} B_{ij}$
/// over arbitrary strided [`MatRef`] views with zero heap allocations.
///
/// Evaluates $\operatorname{tr}(A B)$ directly without allocating $A B$ via
/// `frobenius_inner(a, b.transpose())`. Empty matrices (`0 × n` or `m × 0`) return `Ok(0.0)`.
///
/// The fast pass runs a four-lane Ogita–Rump–Oishi `Dot2` accumulation across contiguous,
/// strided, or L1-tiled views and checks an explicit midpoint distance bound so accepted
/// fast results match the single-rounded exact binary64 sum to `0` ULP independent of
/// memory layout. Whenever cancellation, intermediate product overflow or underflow,
/// midpoint proximity, or non-finite entries prevent fast certification, the routine
/// validates `a` then `b` and replays the products once in fixed stack storage via
/// [`sum_triple_products`].
///
/// # Examples
///
/// ```
/// use linearspan_blas::{frobenius_inner, gemm, trace};
/// use linearspan_core::{Error, Mat, Par};
///
/// // Cancelling intermediate product overflow recovers the exact finite remainder:
/// let a = Mat::from_fn(3, 1, |i, _| [f64::MAX, 1.0, -f64::MAX][i]);
/// let b = Mat::from_fn(3, 1, |i, _| [2.0, 1.0, 2.0][i]);
/// assert_eq!(frobenius_inner(a.as_ref(), b.as_ref())?, 1.0);
///
/// // Rectangular trace(A * B) == frobenius_inner(A, B^T) to 0 ULP without allocating A * B:
/// let lhs = Mat::from_fn(2, 3, |i, j| (i * 3 + j + 1) as f64 * 0.5);
/// let rhs = Mat::from_fn(3, 2, |i, j| (i * 2 + j) as f64 - 1.25);
/// let prod = gemm(lhs.as_ref(), rhs.as_ref(), Par::Seq)?;
/// assert_eq!(
///     frobenius_inner(lhs.as_ref(), rhs.as_ref().transpose())?.to_bits(),
///     trace(prod.as_ref())?.to_bits(),
/// );
/// # Ok::<(), Error>(())
/// ```
///
/// # Errors
///
/// Returns [`Error::DimensionMismatch`] if `a.shape() != b.shape()`,
/// [`Error::InvalidInput`] if the logical byte count overflows `usize`,
/// [`Error::NonFiniteInput`] at the earliest canonical column-major offset in `a` then `b`
/// (including `NaN * 0.0` and `±Inf * 0.0`), or [`Error::NumericalInstability`] if the
/// exact inner product overflows `f64::MAX` or is mathematically nonzero yet underflows
/// to `0.0`.
pub fn frobenius_inner(a: MatRef<'_, f64>, b: MatRef<'_, f64>) -> Result<f64> {
    validate_same_shape("frobenius_inner", "a", a.shape(), "b", b.shape())?;
    check_factor_size(a)?;
    if a.is_empty() {
        return Ok(0.0);
    }
    let len = a.nrows() * a.ncols();
    if let Some(val) = frobenius_inner_fast(a, b, len) {
        return Ok(val);
    }
    recover_frobenius_inner(a, b)
}

#[cfg(test)]
mod tests {
    use linearspan_core::exact::sum_triple_products;
    use linearspan_core::{Error, Mat, MatMut, MatRef, Par};

    use crate::blas3::{gemm, trace};

    use super::{
        frobenius_inner, mat_add, mat_add_into, mat_axpy_in_place, mat_scal_in_place, mat_sub,
        mat_sub_into, mirror_lower_to_upper_in_place, mirror_upper_to_lower_in_place,
    };

    fn assert_mat_bits_eq(a: MatRef<'_, f64>, b: MatRef<'_, f64>) {
        assert_eq!(a.shape(), b.shape());
        for j in 0..a.ncols() {
            for i in 0..a.nrows() {
                assert_eq!(
                    a[(i, j)].to_bits(),
                    b[(i, j)].to_bits(),
                    "bit mismatch at ({i}, {j}): {} vs {}",
                    a[(i, j)],
                    b[(i, j)]
                );
            }
        }
    }

    fn assert_slice_bits_eq(a: &[f64], b: &[f64]) {
        assert_eq!(a.len(), b.len());
        for (idx, (&x, &y)) in a.iter().zip(b).enumerate() {
            assert_eq!(x.to_bits(), y.to_bits(), "slice bit mismatch at {idx}");
        }
    }

    fn assert_bitwise_symmetric(a: MatRef<'_, f64>) {
        assert_eq!(a.nrows(), a.ncols());
        for j in 0..a.ncols() {
            for i in (j + 1)..a.nrows() {
                assert_eq!(
                    a[(i, j)].to_bits(),
                    a[(j, i)].to_bits(),
                    "asymmetry at ({i}, {j})"
                );
            }
        }
    }

    #[test]
    fn elementwise_add_sub_axpy_and_scal_match_across_all_layouts_and_edge_shapes() {
        for (m, n) in [(0, 0), (0, 4), (4, 0), (1, 1), (1, 7), (7, 1), (17, 13)] {
            let a_cm = Mat::from_fn(m, n, |i, j| ((i * 7 + j * 3) as f64) * 0.25 - 2.0);
            let b_cm = Mat::from_fn(m, n, |i, j| ((i * 5 + j * 11) as f64) * 0.125 + 0.75);
            let a_rm = a_cm.to_row_major();
            let b_rm = b_cm.to_row_major();
            let a_t_src = a_cm.as_ref().transpose().to_owned_mat();
            let b_t_src = b_cm.as_ref().transpose().to_owned_mat();

            let mut a_pad = Mat::from_fn(m + 3, n + 2, |_, _| f64::NAN);
            let mut b_pad = Mat::from_fn_row_major(m + 2, n + 3, |_, _| f64::INFINITY);
            for j in 0..n {
                for i in 0..m {
                    a_pad[(i + 1, j + 1)] = a_cm[(i, j)];
                    b_pad[(i + 1, j + 2)] = b_cm[(i, j)];
                }
            }
            let a_sub = a_pad.as_ref().submatrix(1, 1, m, n).unwrap();
            let b_sub = b_pad.as_ref().submatrix(1, 2, m, n).unwrap();

            let rs = 2_usize;
            let cs = m * rs + 3;
            let buf_len = if m == 0 || n == 0 {
                0
            } else {
                (m - 1) * rs + (n - 1) * cs + 1
            };
            let mut a_gen_buf = vec![f64::NAN; buf_len];
            let mut b_gen_buf = vec![f64::NEG_INFINITY; buf_len];
            for j in 0..n {
                for i in 0..m {
                    a_gen_buf[i * rs + j * cs] = a_cm[(i, j)];
                    b_gen_buf[i * rs + j * cs] = b_cm[(i, j)];
                }
            }
            let a_gen = MatRef::from_strided_slice(&a_gen_buf, m, n, rs, cs).unwrap();
            let b_gen = MatRef::from_strided_slice(&b_gen_buf, m, n, rs, cs).unwrap();

            let want_add = Mat::from_fn(m, n, |i, j| a_cm[(i, j)] + b_cm[(i, j)]);
            let want_sub = Mat::from_fn(m, n, |i, j| a_cm[(i, j)] - b_cm[(i, j)]);

            let a_views = [
                a_cm.as_ref(),
                a_rm.as_ref(),
                a_t_src.as_ref().transpose(),
                a_sub,
                a_gen,
            ];
            let b_views = [
                b_cm.as_ref(),
                b_rm.as_ref(),
                b_t_src.as_ref().transpose(),
                b_sub,
                b_gen,
            ];

            let got_add = mat_add(a_cm.as_ref(), b_rm.as_ref()).unwrap();
            let got_sub = mat_sub(a_rm.as_ref(), b_sub).unwrap();
            assert_mat_bits_eq(got_add.as_ref(), want_add.as_ref());
            assert_mat_bits_eq(got_sub.as_ref(), want_sub.as_ref());

            for &av in &a_views {
                for &bv in &b_views {
                    let mut dst_cm = Mat::from_fn(m, n, |_, _| f64::NAN);
                    mat_add_into(dst_cm.as_mut(), av, bv).unwrap();
                    assert_mat_bits_eq(dst_cm.as_ref(), want_add.as_ref());

                    let mut dst_rm = Mat::from_fn_row_major(m, n, |_, _| f64::INFINITY);
                    mat_sub_into(dst_rm.as_mut(), av, bv).unwrap();
                    assert_mat_bits_eq(dst_rm.as_ref(), want_sub.as_ref());

                    let mut dst_pad = Mat::from_fn(m + 2, n + 2, |_, _| f64::NAN);
                    let sub_mut = dst_pad.as_mut().submatrix_mut(1, 1, m, n).unwrap();
                    mat_add_into(sub_mut, av, bv).unwrap();
                    assert_mat_bits_eq(
                        dst_pad.as_ref().submatrix(1, 1, m, n).unwrap(),
                        want_add.as_ref(),
                    );

                    let mut dst_gen_buf = vec![f64::NAN; buf_len];
                    let dst_gen =
                        MatMut::from_strided_slice_mut(&mut dst_gen_buf, m, n, rs, cs).unwrap();
                    mat_sub_into(dst_gen, av, bv).unwrap();
                    let dst_gen_ref =
                        MatRef::from_strided_slice(&dst_gen_buf, m, n, rs, cs).unwrap();
                    assert_mat_bits_eq(dst_gen_ref, want_sub.as_ref());
                }
            }

            // mat_axpy_in_place across col-major, row-major, padded subviews, and non-unit strided views.
            let alpha = -1.75_f64;
            let mut want_axpy = b_cm.clone();
            mat_axpy_in_place(alpha, a_cm.as_ref(), want_axpy.as_mut()).unwrap();

            for &xv in &a_views {
                let mut y_rm = b_rm.clone();
                mat_axpy_in_place(alpha, xv, y_rm.as_mut()).unwrap();
                assert_mat_bits_eq(y_rm.as_ref(), want_axpy.as_ref());

                let mut y_pad = Mat::from_fn_row_major(m + 2, n + 3, |_, _| f64::NAN);
                for j in 0..n {
                    for i in 0..m {
                        y_pad[(i + 1, j + 1)] = b_cm[(i, j)];
                    }
                }
                mat_axpy_in_place(alpha, xv, y_pad.as_mut().submatrix_mut(1, 1, m, n).unwrap())
                    .unwrap();
                assert_mat_bits_eq(
                    y_pad.as_ref().submatrix(1, 1, m, n).unwrap(),
                    want_axpy.as_ref(),
                );

                let mut y_gen_buf = b_gen_buf.clone();
                let y_gen = MatMut::from_strided_slice_mut(&mut y_gen_buf, m, n, rs, cs).unwrap();
                mat_axpy_in_place(alpha, xv, y_gen).unwrap();
                let y_gen_ref = MatRef::from_strided_slice(&y_gen_buf, m, n, rs, cs).unwrap();
                assert_mat_bits_eq(y_gen_ref, want_axpy.as_ref());
            }

            // alpha == 0.0 leaves y bitwise unchanged (including -0.0).
            let mut y_zero = Mat::from_fn(m, n, |i, j| if (i + j) % 2 == 0 { -0.0 } else { 3.5 });
            let y_zero_orig = y_zero.clone();
            mat_axpy_in_place(0.0, a_cm.as_ref(), y_zero.as_mut()).unwrap();
            assert_mat_bits_eq(y_zero.as_ref(), y_zero_orig.as_ref());

            // mat_scal_in_place across layouts and edge scale factors.
            let scale = -0.375_f64;
            let want_scal = Mat::from_fn(m, n, |i, j| a_cm[(i, j)] * scale);
            let mut s_cm = a_cm.clone();
            let mut s_rm = a_rm.clone();
            mat_scal_in_place(scale, s_cm.as_mut()).unwrap();
            mat_scal_in_place(scale, s_rm.as_mut()).unwrap();
            assert_mat_bits_eq(s_cm.as_ref(), want_scal.as_ref());
            assert_mat_bits_eq(s_rm.as_ref(), want_scal.as_ref());

            let mut s_pad = Mat::from_fn(m + 2, n + 2, |_, _| f64::NAN);
            for j in 0..n {
                for i in 0..m {
                    s_pad[(i + 1, j + 1)] = a_cm[(i, j)];
                }
            }
            mat_scal_in_place(scale, s_pad.as_mut().submatrix_mut(1, 1, m, n).unwrap()).unwrap();
            assert_mat_bits_eq(
                s_pad.as_ref().submatrix(1, 1, m, n).unwrap(),
                want_scal.as_ref(),
            );

            let mut s_gen_buf = a_gen_buf.clone();
            let s_gen = MatMut::from_strided_slice_mut(&mut s_gen_buf, m, n, rs, cs).unwrap();
            mat_scal_in_place(scale, s_gen).unwrap();
            let s_gen_ref = MatRef::from_strided_slice(&s_gen_buf, m, n, rs, cs).unwrap();
            assert_mat_bits_eq(s_gen_ref, want_scal.as_ref());

            let mut s_one = a_cm.clone();
            mat_scal_in_place(1.0, s_one.as_mut()).unwrap();
            assert_mat_bits_eq(s_one.as_ref(), a_cm.as_ref());
        }

        // Near-MAX non-overflowing boundary cases (slow preflight + commit).
        let half_max = 0.5 * f64::MAX;
        let a_big = Mat::from_fn(2, 2, |i, j| if i == j { f64::MAX } else { half_max });
        let b_big = Mat::from_fn(2, 2, |i, j| if i == j { -f64::MAX } else { half_max });
        let sum_big = mat_add(a_big.as_ref(), b_big.as_ref()).unwrap();
        assert_eq!(sum_big[(0, 0)], 0.0);
        assert_eq!(sum_big[(0, 1)], f64::MAX);

        // Single-rounded FMA `2 * MAX - MAX == MAX` succeeds in mat_axpy_in_place.
        let x_max = Mat::from_fn(1, 1, |_, _| f64::MAX);
        let mut y_neg_max = Mat::from_fn(1, 1, |_, _| -f64::MAX);
        mat_axpy_in_place(2.0, x_max.as_ref(), y_neg_max.as_mut()).unwrap();
        assert_eq!(y_neg_max[(0, 0)], f64::MAX);

        // Exact power-of-two scaling at f64::MAX and subnormal boundaries.
        let mut sub_mat = Mat::from_fn(1, 3, |_, j| match j {
            0 => half_max,
            1 => f64::from_bits(2),
            _ => f64::from_bits(1),
        });
        mat_scal_in_place(2.0, sub_mat.as_mut()).unwrap();
        assert_eq!(sub_mat[(0, 0)], f64::MAX);
        assert_eq!(sub_mat[(0, 1)], f64::from_bits(4));
        assert_eq!(sub_mat[(0, 2)], f64::from_bits(2));
        mat_scal_in_place(0.25, sub_mat.as_mut()).unwrap();
        assert_eq!(sub_mat[(0, 1)], f64::from_bits(1));
        assert_eq!(sub_mat[(0, 2)], 0.0);
    }

    #[test]
    fn atomic_fail_closed_preserves_outputs_bitwise_on_overflow_non_finite_and_mismatch() {
        // Overflow at the very last entry (2, 2) must leave dst / y / a 100% bitwise untouched.
        let mut a = Mat::from_fn(3, 3, |i, j| (i + j + 1) as f64);
        let mut b = Mat::from_fn(3, 3, |i, j| (i * 2 + j + 1) as f64);
        a[(2, 2)] = f64::MAX;
        b[(2, 2)] = f64::MAX;

        let mut dst_buf = [
            f64::from_bits(0x7ff8_0000_0000_0042),
            -0.0,
            123.5,
            f64::INFINITY,
            -99.25,
            f64::from_bits(1),
            42.0,
            -1e100,
            7.75,
        ];
        let snap = dst_buf;
        let dst = MatMut::from_col_major_slice_mut(&mut dst_buf, 3, 3).unwrap();
        assert!(matches!(
            mat_add_into(dst, a.as_ref(), b.as_ref()),
            Err(Error::NumericalInstability { .. })
        ));
        assert_slice_bits_eq(&dst_buf, &snap);
        assert!(matches!(
            mat_add(a.as_ref(), b.as_ref()),
            Err(Error::NumericalInstability { .. })
        ));

        let mut b_neg = b.clone();
        b_neg[(2, 2)] = -f64::MAX;
        let dst = MatMut::from_col_major_slice_mut(&mut dst_buf, 3, 3).unwrap();
        assert!(matches!(
            mat_sub_into(dst, a.as_ref(), b_neg.as_ref()),
            Err(Error::NumericalInstability { .. })
        ));
        assert_slice_bits_eq(&dst_buf, &snap);
        assert!(matches!(
            mat_sub(a.as_ref(), b_neg.as_ref()),
            Err(Error::NumericalInstability { .. })
        ));

        // mat_axpy_in_place late overflow leaves y untouched.
        let mut y_buf = [1.0, -0.0, 2.5, -3.5, 4.0, 5.0, -6.0, 7.0, 8.0];
        let y_snap = y_buf;
        let y_mut = MatMut::from_col_major_slice_mut(&mut y_buf, 3, 3).unwrap();
        assert!(matches!(
            mat_axpy_in_place(2.0, a.as_ref(), y_mut),
            Err(Error::NumericalInstability { .. })
        ));
        assert_slice_bits_eq(&y_buf, &y_snap);

        // mat_scal_in_place late overflow leaves a untouched.
        let mut s_buf = [1.0, 2.0, -0.0, 4.0, 5.0, 6.0, 7.0, 8.0, f64::MAX];
        let s_snap = s_buf;
        let s_mut = MatMut::from_col_major_slice_mut(&mut s_buf, 3, 3).unwrap();
        assert!(matches!(
            mat_scal_in_place(2.0, s_mut),
            Err(Error::NumericalInstability { .. })
        ));
        assert_slice_bits_eq(&s_buf, &s_snap);

        // Non-finite inputs report deterministic canonical column-major offsets (col * nrows + row)
        // regardless of row-major vs column-major storage, and preserve outputs bitwise.
        let mut bad_rm = Mat::from_fn_row_major(3, 3, |i, j| (i + j) as f64);
        bad_rm[(1, 2)] = f64::NAN; // canonical column-major offset = 2 * 3 + 1 = 7
        let ok_mat = Mat::from_fn(3, 3, |_, _| 1.0);

        let dst = MatMut::from_col_major_slice_mut(&mut dst_buf, 3, 3).unwrap();
        assert!(matches!(
            mat_add_into(dst, bad_rm.as_ref(), ok_mat.as_ref()),
            Err(Error::NonFiniteInput { ref name, index: 7 }) if name == "a"
        ));
        assert_slice_bits_eq(&dst_buf, &snap);

        let dst = MatMut::from_col_major_slice_mut(&mut dst_buf, 3, 3).unwrap();
        assert!(matches!(
            mat_sub_into(dst, ok_mat.as_ref(), bad_rm.as_ref()),
            Err(Error::NonFiniteInput { ref name, index: 7 }) if name == "b"
        ));
        assert_slice_bits_eq(&dst_buf, &snap);

        // alpha == 0.0 still rejects non-finite x, y, and alpha in mat_axpy_in_place / mat_scal_in_place.
        let y_mut = MatMut::from_col_major_slice_mut(&mut y_buf, 3, 3).unwrap();
        assert!(matches!(
            mat_axpy_in_place(0.0, bad_rm.as_ref(), y_mut),
            Err(Error::NonFiniteInput { ref name, index: 7 }) if name == "x"
        ));
        assert_slice_bits_eq(&y_buf, &y_snap);

        let mut bad_y_buf = y_snap;
        bad_y_buf[5] = f64::NEG_INFINITY;
        let bad_y_snap = bad_y_buf;
        let bad_y = MatMut::from_col_major_slice_mut(&mut bad_y_buf, 3, 3).unwrap();
        assert!(matches!(
            mat_axpy_in_place(0.0, ok_mat.as_ref(), bad_y),
            Err(Error::NonFiniteInput { ref name, index: 5 }) if name == "y"
        ));
        assert_slice_bits_eq(&bad_y_buf, &bad_y_snap);

        let y_mut = MatMut::from_col_major_slice_mut(&mut y_buf, 3, 3).unwrap();
        assert!(matches!(
            mat_axpy_in_place(f64::NAN, ok_mat.as_ref(), y_mut),
            Err(Error::NonFiniteInput { ref name, index: 0 }) if name == "alpha"
        ));
        assert_slice_bits_eq(&y_buf, &y_snap);

        let mut bad_s_buf = [1.0, 2.0, 3.0, f64::INFINITY];
        let bad_s_snap = bad_s_buf;
        let bad_s = MatMut::from_col_major_slice_mut(&mut bad_s_buf, 2, 2).unwrap();
        assert!(matches!(
            mat_scal_in_place(0.0, bad_s),
            Err(Error::NonFiniteInput { ref name, index: 3 }) if name == "a"
        ));
        assert_slice_bits_eq(&bad_s_buf, &bad_s_snap);

        let bad_s = MatMut::from_col_major_slice_mut(&mut bad_s_buf, 2, 2).unwrap();
        assert!(matches!(
            mat_scal_in_place(1.0, bad_s),
            Err(Error::NonFiniteInput { ref name, index: 3 }) if name == "a"
        ));
        assert_slice_bits_eq(&bad_s_buf, &bad_s_snap);

        let s_mut = MatMut::from_col_major_slice_mut(&mut s_buf, 3, 3).unwrap();
        assert!(matches!(
            mat_scal_in_place(f64::INFINITY, s_mut),
            Err(Error::NonFiniteInput { ref name, index: 0 }) if name == "alpha"
        ));
        assert_slice_bits_eq(&s_buf, &s_snap);

        // Shape mismatches fail closed before touching outputs.
        let rect = Mat::zeros(2, 3);
        let dst = MatMut::from_col_major_slice_mut(&mut dst_buf, 3, 3).unwrap();
        assert!(matches!(
            mat_add_into(dst, ok_mat.as_ref(), rect.as_ref()),
            Err(Error::DimensionMismatch { .. })
        ));
        let dst = MatMut::from_col_major_slice_mut(&mut dst_buf[..6], 2, 3).unwrap();
        assert!(matches!(
            mat_sub_into(dst, ok_mat.as_ref(), ok_mat.as_ref()),
            Err(Error::DimensionMismatch { .. })
        ));
        let y_mut = MatMut::from_col_major_slice_mut(&mut y_buf, 3, 3).unwrap();
        assert!(matches!(
            mat_axpy_in_place(1.0, rect.as_ref(), y_mut),
            Err(Error::DimensionMismatch { .. })
        ));
        assert_slice_bits_eq(&y_buf, &y_snap);

        // Broadcast view with overflowing logical byte count fails closed with InvalidInput.
        let unit = [1.0_f64];
        let huge_rows = usize::MAX / 4;
        let broadcast = MatRef::from_strided_slice(&unit, huge_rows, 2, 0, 0).unwrap();
        assert!(matches!(
            mat_add(broadcast, broadcast),
            Err(Error::InvalidInput { .. })
        ));
    }

    #[test]
    fn triangle_mirroring_enforces_bitwise_symmetry_and_ignores_poisoned_opposite_triangle() {
        for n in [0_usize, 1, 2, 5, 19] {
            let val = |i: usize, j: usize| -> f64 {
                if (i + j).is_multiple_of(5) {
                    -0.0
                } else if (i + j).is_multiple_of(7) {
                    f64::from_bits(1)
                } else {
                    ((i * 13 + j * 3) as f64) * 0.5 - 4.0
                }
            };

            // Lower -> Upper across col-major, row-major, and padded strided subview,
            // with NaN / ±Inf poisoning the strict upper triangle (i < j).
            let mut low_cm = Mat::from_fn(n, n, |i, j| {
                if i < j {
                    if (i + j) % 2 == 0 {
                        f64::NAN
                    } else {
                        f64::INFINITY
                    }
                } else {
                    val(i, j)
                }
            });
            let mut low_rm = low_cm.to_row_major();
            let mut low_pad = Mat::from_fn(n + 2, n + 3, |_, _| f64::NEG_INFINITY);
            for j in 0..n {
                for i in 0..n {
                    low_pad[(i + 1, j + 2)] = low_cm[(i, j)];
                }
            }

            mirror_lower_to_upper_in_place(low_cm.as_mut()).unwrap();
            mirror_lower_to_upper_in_place(low_rm.as_mut()).unwrap();
            mirror_lower_to_upper_in_place(low_pad.as_mut().submatrix_mut(1, 2, n, n).unwrap())
                .unwrap();

            assert_bitwise_symmetric(low_cm.as_ref());
            assert_mat_bits_eq(low_cm.as_ref(), low_rm.as_ref());
            assert_mat_bits_eq(
                low_cm.as_ref(),
                low_pad.as_ref().submatrix(1, 2, n, n).unwrap(),
            );
            for j in 0..n {
                for i in j..n {
                    assert_eq!(low_cm[(i, j)].to_bits(), val(i, j).to_bits());
                    assert_eq!(low_cm[(j, i)].to_bits(), val(i, j).to_bits());
                }
            }

            // Upper -> Lower with NaN / ±Inf poisoning the strict lower triangle (i > j).
            let mut up_cm = Mat::from_fn(n, n, |i, j| {
                if i > j {
                    if (i + j) % 2 == 0 {
                        f64::NAN
                    } else {
                        f64::NEG_INFINITY
                    }
                } else {
                    val(j, i)
                }
            });
            let mut up_rm = up_cm.to_row_major();
            mirror_upper_to_lower_in_place(up_cm.as_mut()).unwrap();
            mirror_upper_to_lower_in_place(up_rm.as_mut()).unwrap();
            assert_bitwise_symmetric(up_cm.as_ref());
            assert_mat_bits_eq(up_cm.as_ref(), up_rm.as_ref());
            assert_mat_bits_eq(up_cm.as_ref(), low_cm.as_ref());
        }

        // Non-finite entry in the active source triangle fails closed with canonical
        // column-major index and leaves the entire buffer (including poisoned entries) untouched.
        let mut buf_l = [
            1.0,
            2.0,
            3.0, // col 0: rows 0..3 (active lower)
            f64::NAN,
            4.0,
            5.0, // col 1: row 0 poisoned upper (ignored!), rows 1..3 active
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::NAN, // col 2: rows 0..2 poisoned upper, row 2 (index 8) active diagonal NaN!
        ];
        let snap_l = buf_l;
        let m_l = MatMut::from_col_major_slice_mut(&mut buf_l, 3, 3).unwrap();
        assert!(matches!(
            mirror_lower_to_upper_in_place(m_l),
            Err(Error::NonFiniteInput { ref name, index: 8 }) if name == "a"
        ));
        assert_slice_bits_eq(&buf_l, &snap_l);

        // Same check on row-major storage: non-finite at (2, 1) -> canonical offset 1 * 3 + 2 = 5.
        let mut rm_l = Mat::from_fn_row_major(3, 3, |i, j| if i < j { f64::NAN } else { 1.0 });
        rm_l[(2, 1)] = f64::INFINITY;
        let rm_snap: Vec<u64> = rm_l
            .as_ref()
            .try_as_row_major_slice()
            .unwrap()
            .iter()
            .map(|x| x.to_bits())
            .collect();
        assert!(matches!(
            mirror_lower_to_upper_in_place(rm_l.as_mut()),
            Err(Error::NonFiniteInput { ref name, index: 5 }) if name == "a"
        ));
        let rm_after: Vec<u64> = rm_l
            .as_ref()
            .try_as_row_major_slice()
            .unwrap()
            .iter()
            .map(|x| x.to_bits())
            .collect();
        assert_eq!(rm_after, rm_snap);

        // Upper -> Lower source triangle validation at (1, 2) -> canonical offset 2 * 3 + 1 = 7.
        let mut rm_u = Mat::from_fn_row_major(3, 3, |i, j| if i > j { f64::NAN } else { 2.0 });
        rm_u[(1, 2)] = f64::NAN;
        let rm_u_snap: Vec<u64> = rm_u
            .as_ref()
            .try_as_row_major_slice()
            .unwrap()
            .iter()
            .map(|x| x.to_bits())
            .collect();
        assert!(matches!(
            mirror_upper_to_lower_in_place(rm_u.as_mut()),
            Err(Error::NonFiniteInput { ref name, index: 7 }) if name == "a"
        ));
        let rm_u_after: Vec<u64> = rm_u
            .as_ref()
            .try_as_row_major_slice()
            .unwrap()
            .iter()
            .map(|x| x.to_bits())
            .collect();
        assert_eq!(rm_u_after, rm_u_snap);

        // Non-square views fail closed with DimensionMismatch.
        let mut rect_buf = [1.0; 6];
        let rect = MatMut::from_col_major_slice_mut(&mut rect_buf, 2, 3).unwrap();
        assert!(matches!(
            mirror_lower_to_upper_in_place(rect),
            Err(Error::DimensionMismatch { .. })
        ));
        let rect = MatMut::from_col_major_slice_mut(&mut rect_buf, 3, 2).unwrap();
        assert!(matches!(
            mirror_upper_to_lower_in_place(rect),
            Err(Error::DimensionMismatch { .. })
        ));
    }

    #[test]
    fn frobenius_inner_matches_trace_zero_ulp_recovers_cancellation_overflow_and_fails_closed() {
        // Exact issue #20 acceptance tests:
        // 1. Cancelling intermediate overflow `[[MAX], [1], [-MAX]] · [[2], [1], [2]] == 1.0`.
        let a_over = Mat::from_fn(3, 1, |i, _| [f64::MAX, 1.0, -f64::MAX][i]);
        let b_over = Mat::from_fn(3, 1, |i, _| [2.0, 1.0, 2.0][i]);
        assert_eq!(
            frobenius_inner(a_over.as_ref(), b_over.as_ref()).unwrap(),
            1.0
        );
        let a_row_over = Mat::from_fn_row_major(1, 3, |_, j| [f64::MAX, -f64::MAX, 3.0][j]);
        let b_row_over = Mat::from_fn(1, 3, |_, _| 1.0);
        assert_eq!(
            frobenius_inner(a_row_over.as_ref(), b_row_over.as_ref()).unwrap(),
            3.0
        );

        // 2. Rectangular `A` (2x3) and `B^T` (2x3) match `trace(A * B)` to 0 ULP without allocating A * B.
        let a_rect = Mat::from_fn(2, 3, |i, j| ((i * 5 + j * 3) as f64) * 0.25 - 1.125);
        let b_rect = Mat::from_fn(3, 2, |i, j| ((i * 7 + j * 2) as f64) * 0.5 - 2.25);
        let ab = gemm(a_rect.as_ref(), b_rect.as_ref(), Par::Seq).unwrap();
        let want_trace = trace(ab.as_ref()).unwrap();
        let got_frob = frobenius_inner(a_rect.as_ref(), b_rect.as_ref().transpose()).unwrap();
        assert_eq!(got_frob.to_bits(), want_trace.to_bits());

        // 3. 0-ULP agreement with `sum_triple_products` across all layouts and shapes
        //    (including > 32x32 crossing L1 tile boundaries).
        for (m, n) in [
            (0, 0),
            (0, 5),
            (5, 0),
            (1, 1),
            (1, 9),
            (9, 1),
            (2, 3),
            (17, 19),
            (37, 41),
        ] {
            let a_cm = Mat::from_fn(m, n, |i, j| {
                let t = (i * 17 + j * 31 + 3) as f64;
                (t * 0.137).sin() * 12.5
            });
            let b_cm = Mat::from_fn(m, n, |i, j| {
                let t = (i * 23 + j * 11 + 5) as f64;
                (t * 0.271).cos() * 8.75
            });
            let oracle = if m == 0 || n == 0 {
                0.0
            } else {
                let (a_r, b_r) = (a_cm.as_ref(), b_cm.as_ref());
                sum_triple_products(
                    (0..n).flat_map(move |j| (0..m).map(move |i| [a_r[(i, j)], b_r[(i, j)], 1.0])),
                )
                .unwrap()
            };

            let a_rm = a_cm.to_row_major();
            let b_rm = b_cm.to_row_major();
            let a_t_src = a_cm.as_ref().transpose().to_owned_mat();
            let b_t_src = b_cm.as_ref().transpose().to_owned_mat();

            let mut a_pad_cm = Mat::from_fn(m + 3, n + 2, |_, _| f64::NAN);
            let mut b_pad_rm = Mat::from_fn_row_major(m + 2, n + 3, |_, _| f64::NAN);
            for j in 0..n {
                for i in 0..m {
                    a_pad_cm[(i + 1, j + 1)] = a_cm[(i, j)];
                    b_pad_rm[(i + 1, j + 2)] = b_cm[(i, j)];
                }
            }
            let a_sub_cm = a_pad_cm.as_ref().submatrix(1, 1, m, n).unwrap();
            let b_sub_rm = b_pad_rm.as_ref().submatrix(1, 2, m, n).unwrap();

            let rs = 2_usize;
            let cs = m * rs + 2;
            let buf_len = if m == 0 || n == 0 {
                0
            } else {
                (m - 1) * rs + (n - 1) * cs + 1
            };
            let mut a_gen_buf = vec![f64::NAN; buf_len];
            let mut b_gen_buf = vec![f64::INFINITY; buf_len];
            for j in 0..n {
                for i in 0..m {
                    a_gen_buf[i * rs + j * cs] = a_cm[(i, j)];
                    b_gen_buf[i * rs + j * cs] = b_cm[(i, j)];
                }
            }
            let a_gen = MatRef::from_strided_slice(&a_gen_buf, m, n, rs, cs).unwrap();
            let b_gen = MatRef::from_strided_slice(&b_gen_buf, m, n, rs, cs).unwrap();

            let a_views = [
                a_cm.as_ref(),
                a_rm.as_ref(),
                a_t_src.as_ref().transpose(),
                a_sub_cm,
                a_gen,
            ];
            let b_views = [
                b_cm.as_ref(),
                b_rm.as_ref(),
                b_t_src.as_ref().transpose(),
                b_sub_rm,
                b_gen,
            ];

            for &av in &a_views {
                for &bv in &b_views {
                    let got = frobenius_inner(av, bv).unwrap();
                    assert_eq!(
                        got.to_bits(),
                        oracle.to_bits(),
                        "0-ULP mismatch for shape {m}x{n}: got {got} vs oracle {oracle}"
                    );
                }
            }
        }

        // 4. Heavy cancellation (`[1e20, 1, -1e20]`, stride-4 same-lane, and extreme `[1e100, 1e-100, -1e100]`).
        let c1 = Mat::from_fn(3, 1, |i, _| [1e20, 1.0, -1e20][i]);
        let ones3 = Mat::from_fn(3, 1, |_, _| 1.0);
        assert_eq!(frobenius_inner(c1.as_ref(), ones3.as_ref()).unwrap(), 1.0);

        let lane_cancel = [1e20, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, -1e20];
        let lc_cm = MatRef::from_col_major_slice(&lane_cancel, 3, 3).unwrap();
        let lc_rm = MatRef::from_row_major_slice(&lane_cancel, 3, 3).unwrap();
        let ones33 = Mat::from_fn(3, 3, |_, _| 1.0);
        assert_eq!(frobenius_inner(lc_cm, ones33.as_ref()).unwrap(), 1.0);
        assert_eq!(frobenius_inner(lc_rm, ones33.as_ref()).unwrap(), 1.0);

        let deep_cancel = Mat::from_fn(1, 3, |_, j| [1e100, 1e-100, -1e100][j]);
        let ones13 = Mat::from_fn(1, 3, |_, _| 1.0);
        assert_eq!(
            frobenius_inner(deep_cancel.as_ref(), ones13.as_ref()).unwrap(),
            1e-100
        );

        // 5. Exact binary64 half-ULP midpoint tie resolution matches single-rounded exact sum.
        let half_ulp = f64::from_bits(((1023 - 53) as u64) << 52);
        let nudge = f64::from_bits(((1023 - 100) as u64) << 52);
        let tie_plus = Mat::from_fn(1, 3, |_, j| [1.0, half_ulp, nudge][j]);
        let tie_exact = Mat::from_fn(1, 3, |_, j| [1.0, half_ulp, 0.0][j]);
        assert_eq!(
            frobenius_inner(tie_plus.as_ref(), ones13.as_ref())
                .unwrap()
                .to_bits(),
            (1.0_f64.next_up()).to_bits()
        );
        assert_eq!(
            frobenius_inner(tie_exact.as_ref(), ones13.as_ref())
                .unwrap()
                .to_bits(),
            1.0_f64.to_bits()
        );

        // 6. Subnormals, disjoint zero supports (including -0.0), cancelling underflow, and fatal underflow.
        let min_sub = f64::from_bits(1);
        let sub_a = Mat::from_fn(2, 1, |i, _| if i == 0 { min_sub } else { 2.0 * min_sub });
        let sub_b = Mat::from_fn(2, 1, |_, _| 1.0);
        assert_eq!(
            frobenius_inner(sub_a.as_ref(), sub_b.as_ref()).unwrap(),
            3.0 * min_sub
        );

        let disj_a = Mat::from_fn(2, 2, |i, j| if i == j { -0.0 } else { 5.0 });
        let disj_b = Mat::from_fn(2, 2, |i, j| if i == j { 7.0 } else { 0.0 });
        let z = frobenius_inner(disj_a.as_ref(), disj_b.as_ref()).unwrap();
        assert_eq!(z.to_bits(), 0.0_f64.to_bits());

        let tiny_a = Mat::from_fn(1, 2, |_, _| 1e-200);
        let tiny_cancel = Mat::from_fn(1, 2, |_, j| if j == 0 { 1e-200 } else { -1e-200 });
        assert_eq!(
            frobenius_inner(tiny_a.as_ref(), tiny_cancel.as_ref())
                .unwrap()
                .to_bits(),
            0.0_f64.to_bits()
        );
        assert!(matches!(
            frobenius_inner(tiny_a.as_ref(), tiny_a.as_ref()),
            Err(Error::NumericalInstability { .. })
        ));

        // 7. Non-finite operands (including NaN * 0.0 and ±Inf * 0.0), genuine overflow,
        //    shape mismatch, and logical byte-count overflow.
        let zero22 = Mat::zeros(2, 2);
        let mut nan_rm = Mat::zeros_row_major(2, 2);
        nan_rm[(0, 1)] = f64::NAN; // canonical column-major offset = 1 * 2 + 0 = 2
        assert!(matches!(
            frobenius_inner(nan_rm.as_ref(), zero22.as_ref()),
            Err(Error::NonFiniteInput { ref name, index: 2 }) if name == "a"
        ));
        let mut inf_rm = Mat::zeros_row_major(2, 2);
        inf_rm[(1, 0)] = f64::INFINITY; // canonical column-major offset = 0 * 2 + 1 = 1
        assert!(matches!(
            frobenius_inner(zero22.as_ref(), inf_rm.as_ref()),
            Err(Error::NonFiniteInput { ref name, index: 1 }) if name == "b"
        ));

        let gen_over_a = Mat::from_fn(2, 1, |_, _| f64::MAX);
        let gen_over_b = Mat::from_fn(2, 1, |_, _| 1.0);
        assert!(matches!(
            frobenius_inner(gen_over_a.as_ref(), gen_over_b.as_ref()),
            Err(Error::NumericalInstability { .. })
        ));

        assert!(matches!(
            frobenius_inner(Mat::zeros(2, 3).as_ref(), Mat::zeros(3, 2).as_ref()),
            Err(Error::DimensionMismatch { .. })
        ));

        let unit = [1.0_f64];
        let broadcast = MatRef::from_strided_slice(&unit, usize::MAX / 4, 2, 0, 0).unwrap();
        assert!(matches!(
            frobenius_inner(broadcast, broadcast),
            Err(Error::InvalidInput { .. })
        ));
    }
}
