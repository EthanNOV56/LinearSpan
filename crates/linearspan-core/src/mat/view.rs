//! Pure-safe non-layout-generic strided dense matrix views ([`MatRef`] and [`MatMut`]).

use core::fmt;
use core::ops::{Index, IndexMut};

use crate::error::{Error, Result};
use crate::mat::Mat;
use crate::scalar::Float;
use crate::validate::check_slice_shape;

#[inline]
const fn gcd_usize(mut a: usize, mut b: usize) -> usize {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a
}

/// Validates strided bounds for a non-empty `(nrows, ncols)` view and returns the minimum
/// slice length required to cover every valid coordinate `(i, j)`.
#[inline]
fn validate_strided_span(
    data_len: usize,
    nrows: usize,
    ncols: usize,
    row_stride: usize,
    col_stride: usize,
) -> Result<usize> {
    if nrows == 0 || ncols == 0 {
        return Ok(0);
    }
    let max_row = (nrows - 1)
        .checked_mul(row_stride)
        .ok_or_else(|| Error::InvalidInput {
            detail: format!(
                "strided view row offset overflows usize (nrows={nrows}, row_stride={row_stride})"
            ),
        })?;
    let max_col = (ncols - 1)
        .checked_mul(col_stride)
        .ok_or_else(|| Error::InvalidInput {
            detail: format!(
                "strided view column offset overflows usize (ncols={ncols}, col_stride={col_stride})"
            ),
        })?;
    let max_off = max_row
        .checked_add(max_col)
        .ok_or_else(|| Error::InvalidInput {
            detail: "strided view maximum offset overflows usize".to_owned(),
        })?;
    let min_len = max_off.checked_add(1).ok_or_else(|| Error::InvalidInput {
        detail: "strided view required buffer length overflows usize".to_owned(),
    })?;
    if data_len < min_len {
        return Err(Error::DimensionMismatch {
            context: "strided matrix view buffer length".to_owned(),
            expected: min_len,
            actual: data_len,
        });
    }
    Ok(min_len)
}

/// Ensures no two distinct coordinates `(i1, j1) != (i2, j2)` in `0..nrows x 0..ncols` map
/// to the same element offset, preventing mutable aliasing inside [`MatMut`].
#[inline]
fn validate_non_aliasing_strides(
    nrows: usize,
    ncols: usize,
    row_stride: usize,
    col_stride: usize,
) -> Result<()> {
    if nrows > 1 && row_stride == 0 {
        return Err(Error::InvalidInput {
            detail: format!("mutable strided view with nrows={nrows} cannot have row_stride == 0"),
        });
    }
    if ncols > 1 && col_stride == 0 {
        return Err(Error::InvalidInput {
            detail: format!("mutable strided view with ncols={ncols} cannot have col_stride == 0"),
        });
    }
    if nrows > 1 && ncols > 1 {
        let g = gcd_usize(row_stride, col_stride);
        if (col_stride / g) < nrows && (row_stride / g) < ncols {
            return Err(Error::InvalidInput {
                detail: format!(
                    "mutable strided view ({nrows}x{ncols}, row_stride={row_stride}, col_stride={col_stride}) has overlapping elements"
                ),
            });
        }
    }
    Ok(())
}

#[inline]
fn validate_submatrix_bounds(
    self_nrows: usize,
    self_ncols: usize,
    row_start: usize,
    col_start: usize,
    nrows: usize,
    ncols: usize,
) -> Result<()> {
    if row_start
        .checked_add(nrows)
        .is_none_or(|end| end > self_nrows)
    {
        return Err(Error::InvalidInput {
            detail: format!(
                "submatrix row range {row_start}..+{nrows} out of bounds for nrows={self_nrows}"
            ),
        });
    }
    if col_start
        .checked_add(ncols)
        .is_none_or(|end| end > self_ncols)
    {
        return Err(Error::InvalidInput {
            detail: format!(
                "submatrix col range {col_start}..+{ncols} out of bounds for ncols={self_ncols}"
            ),
        });
    }
    Ok(())
}

#[inline]
const fn is_col_major_strides(
    nrows: usize,
    ncols: usize,
    row_stride: usize,
    col_stride: usize,
) -> bool {
    nrows == 0
        || ncols == 0
        || ((row_stride == 1 || nrows == 1) && (ncols <= 1 || col_stride >= nrows))
}

#[inline]
const fn is_row_major_strides(
    nrows: usize,
    ncols: usize,
    row_stride: usize,
    col_stride: usize,
) -> bool {
    nrows == 0
        || ncols == 0
        || ((col_stride == 1 || ncols == 1) && (nrows <= 1 || row_stride >= ncols))
}

#[inline]
const fn contiguous_col_major_len(
    nrows: usize,
    ncols: usize,
    row_stride: usize,
    col_stride: usize,
) -> Option<usize> {
    if nrows == 0 || ncols == 0 {
        Some(0)
    } else if nrows == 1 && ncols == 1 {
        Some(1)
    } else if ncols == 1 && row_stride == 1 {
        Some(nrows)
    } else if nrows == 1 && col_stride == 1 {
        Some(ncols)
    } else if row_stride == 1 && col_stride == nrows {
        Some(nrows * ncols)
    } else {
        None
    }
}

#[inline]
const fn contiguous_row_major_len(
    nrows: usize,
    ncols: usize,
    row_stride: usize,
    col_stride: usize,
) -> Option<usize> {
    if nrows == 0 || ncols == 0 {
        Some(0)
    } else if nrows == 1 && ncols == 1 {
        Some(1)
    } else if nrows == 1 && col_stride == 1 {
        Some(ncols)
    } else if ncols == 1 && row_stride == 1 {
        Some(nrows)
    } else if col_stride == 1 && row_stride == ncols {
        Some(nrows * ncols)
    } else {
        None
    }
}

/// Non-layout-generic immutable strided 2D matrix view over `&'a [T]`.
///
/// Supports column-major, row-major, transposed, and arbitrarily strided submatrix views
/// through a single uniform type `(nrows, ncols, row_stride, col_stride)` in 100% safe Rust.
/// `MatRef<'a, T>` implements `Copy`, `Clone`, `Send`, and `Sync` for all `T: Float`.
#[derive(Clone, Copy)]
pub struct MatRef<'a, T: Float> {
    data: &'a [T],
    nrows: usize,
    ncols: usize,
    row_stride: usize,
    col_stride: usize,
}

impl<'a, T: Float> MatRef<'a, T> {
    /// Internal constructor for already-validated owned buffers.
    #[inline]
    pub(crate) const fn from_raw_parts_safe(
        data: &'a [T],
        nrows: usize,
        ncols: usize,
        row_stride: usize,
        col_stride: usize,
    ) -> Self {
        Self {
            data: if nrows == 0 || ncols == 0 { &[] } else { data },
            nrows,
            ncols,
            row_stride,
            col_stride,
        }
    }

    /// Internal constructor for a contiguous `len x 1` column view.
    #[inline]
    pub(crate) const fn from_col_unchecked(data: &'a [T]) -> Self {
        let len = data.len();
        Self {
            data,
            nrows: len,
            ncols: 1,
            row_stride: 1,
            col_stride: len,
        }
    }

    /// Creates a zero-copy column-major matrix view over `data` (`row_stride = 1`, `col_stride = nrows`).
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidInput`] if `nrows * ncols` overflows `usize`, or
    /// [`Error::DimensionMismatch`] if `data.len() != nrows * ncols`.
    pub fn from_col_major_slice(data: &'a [T], nrows: usize, ncols: usize) -> Result<Self> {
        check_slice_shape(data.len(), nrows, ncols)?;
        Ok(Self::from_raw_parts_safe(data, nrows, ncols, 1, nrows))
    }

    /// Creates a zero-copy row-major matrix view over `data` (`row_stride = ncols`, `col_stride = 1`).
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidInput`] if `nrows * ncols` overflows `usize`, or
    /// [`Error::DimensionMismatch`] if `data.len() != nrows * ncols`.
    pub fn from_row_major_slice(data: &'a [T], nrows: usize, ncols: usize) -> Result<Self> {
        check_slice_shape(data.len(), nrows, ncols)?;
        Ok(Self::from_raw_parts_safe(data, nrows, ncols, ncols, 1))
    }

    /// Creates a validated zero-copy strided matrix view over `data`.
    ///
    /// Element `(i, j)` maps to `data[i * row_stride + j * col_stride]`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidInput`] on offset overflow or [`Error::DimensionMismatch`] if
    /// `data.len()` is smaller than the minimum span required to cover `(nrows - 1, ncols - 1)`.
    pub fn from_strided_slice(
        data: &'a [T],
        nrows: usize,
        ncols: usize,
        row_stride: usize,
        col_stride: usize,
    ) -> Result<Self> {
        let min_len = validate_strided_span(data.len(), nrows, ncols, row_stride, col_stride)?;
        Ok(Self {
            data: &data[..min_len],
            nrows,
            ncols,
            row_stride,
            col_stride,
        })
    }

    /// Returns the number of rows.
    #[inline]
    #[must_use]
    pub const fn nrows(&self) -> usize {
        self.nrows
    }

    /// Returns the number of columns.
    #[inline]
    #[must_use]
    pub const fn ncols(&self) -> usize {
        self.ncols
    }

    /// Returns `(nrows, ncols)`.
    #[inline]
    #[must_use]
    pub const fn shape(&self) -> (usize, usize) {
        (self.nrows, self.ncols)
    }

    /// Returns the element stride between consecutive rows.
    #[inline]
    #[must_use]
    pub const fn row_stride(&self) -> usize {
        self.row_stride
    }

    /// Returns the element stride between consecutive columns.
    #[inline]
    #[must_use]
    pub const fn col_stride(&self) -> usize {
        self.col_stride
    }

    /// Returns `true` if `nrows == 0 || ncols == 0`.
    #[inline]
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.nrows == 0 || self.ncols == 0
    }

    /// Returns `true` if columns are stored contiguously with non-overlapping column spans
    /// (`(row_stride == 1 || nrows == 1)` and `(ncols <= 1 || col_stride >= nrows)`, or empty).
    #[inline]
    #[must_use]
    pub const fn is_col_major(&self) -> bool {
        is_col_major_strides(self.nrows, self.ncols, self.row_stride, self.col_stride)
    }

    /// Returns `true` if rows are stored contiguously with non-overlapping row spans
    /// (`(col_stride == 1 || ncols == 1)` and `(nrows <= 1 || row_stride >= ncols)`, or empty).
    #[inline]
    #[must_use]
    pub const fn is_row_major(&self) -> bool {
        is_row_major_strides(self.nrows, self.ncols, self.row_stride, self.col_stride)
    }

    /// Returns the element at `(row, col)`, or `None` if out of bounds.
    #[inline]
    #[must_use]
    pub fn get(&self, row: usize, col: usize) -> Option<T> {
        if row >= self.nrows || col >= self.ncols {
            return None;
        }
        let idx = row * self.row_stride + col * self.col_stride;
        self.data.get(idx).copied()
    }

    /// Reborrows this view with a shorter lifetime.
    #[inline]
    #[must_use]
    pub const fn reborrow(&self) -> MatRef<'_, T> {
        *self
    }

    /// Returns the zero-copy logical transpose of this view (swapping dimensions and strides).
    #[inline]
    #[must_use]
    pub const fn transpose(self) -> Self {
        Self {
            data: self.data,
            nrows: self.ncols,
            ncols: self.nrows,
            row_stride: self.col_stride,
            col_stride: self.row_stride,
        }
    }

    /// Returns a zero-copy submatrix view covering `row_start..row_start + nrows` and
    /// `col_start..col_start + ncols`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidInput`] if either range exceeds the parent view bounds.
    pub fn submatrix(
        self,
        row_start: usize,
        col_start: usize,
        nrows: usize,
        ncols: usize,
    ) -> Result<Self> {
        validate_submatrix_bounds(self.nrows, self.ncols, row_start, col_start, nrows, ncols)?;
        if nrows == 0 || ncols == 0 {
            return Ok(Self {
                data: &[],
                nrows,
                ncols,
                row_stride: self.row_stride,
                col_stride: self.col_stride,
            });
        }
        let start = row_start * self.row_stride + col_start * self.col_stride;
        let span = (nrows - 1) * self.row_stride + (ncols - 1) * self.col_stride + 1;
        Ok(Self {
            data: &self.data[start..start + span],
            nrows,
            ncols,
            row_stride: self.row_stride,
            col_stride: self.col_stride,
        })
    }

    /// Returns a zero-copy subview covering rows `row_start..row_start + nrows`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidInput`] if the row range is out of bounds.
    #[inline]
    pub fn subrows(self, row_start: usize, nrows: usize) -> Result<Self> {
        self.submatrix(row_start, 0, nrows, self.ncols)
    }

    /// Returns a zero-copy subview covering columns `col_start..col_start + ncols`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidInput`] if the column range is out of bounds.
    #[inline]
    pub fn subcols(self, col_start: usize, ncols: usize) -> Result<Self> {
        self.submatrix(0, col_start, self.nrows, ncols)
    }

    /// Returns row `row` as a zero-copy `1 x ncols` view.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidInput`] if `row >= self.nrows()`.
    #[inline]
    pub fn row(self, row: usize) -> Result<Self> {
        if row >= self.nrows {
            return Err(Error::InvalidInput {
                detail: format!("row index {row} out of bounds for nrows={}", self.nrows),
            });
        }
        self.submatrix(row, 0, 1, self.ncols)
    }

    /// Returns column `col` as a zero-copy `nrows x 1` view.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidInput`] if `col >= self.ncols()`.
    #[inline]
    pub fn col(self, col: usize) -> Result<Self> {
        if col >= self.ncols {
            return Err(Error::InvalidInput {
                detail: format!("col index {col} out of bounds for ncols={}", self.ncols),
            });
        }
        self.submatrix(0, col, self.nrows, 1)
    }

    /// Splits this view vertically at column `mid` into `(0..mid, mid..ncols)`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidInput`] if `mid > self.ncols()`.
    #[inline]
    pub fn split_at_col(self, mid: usize) -> Result<(Self, Self)> {
        if mid > self.ncols {
            return Err(Error::InvalidInput {
                detail: format!("split column {mid} exceeds ncols={}", self.ncols),
            });
        }
        Ok((self.subcols(0, mid)?, self.subcols(mid, self.ncols - mid)?))
    }

    /// Splits this view horizontally at row `mid` into `(0..mid, mid..nrows)`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidInput`] if `mid > self.nrows()`.
    #[inline]
    pub fn split_at_row(self, mid: usize) -> Result<(Self, Self)> {
        if mid > self.nrows {
            return Err(Error::InvalidInput {
                detail: format!("split row {mid} exceeds nrows={}", self.nrows),
            });
        }
        Ok((self.subrows(0, mid)?, self.subrows(mid, self.nrows - mid)?))
    }

    /// Returns the physical span from the first through the last element of this
    /// view, or an empty slice for an empty view. Excludes any trailing padding.
    ///
    /// Strided dataset views can index this slice at
    /// `row * row_stride + col * col_stride`. Interior gaps can contain padding
    /// or elements of the parent matrix outside the logical submatrix.
    /// Use [`Self::try_as_row_major_slice`] or [`Self::try_as_col_major_slice`]
    /// when only packed matrix entries are acceptable.
    #[inline]
    #[must_use]
    pub const fn as_storage_slice(self) -> &'a [T] {
        if self.is_empty() {
            return &[];
        }
        // Constructors validate this span. A split MatMut can retain additional
        // padding at the end of its first block when reborrowed as a MatRef.
        let last = (self.nrows - 1) * self.row_stride + (self.ncols - 1) * self.col_stride;
        self.data.split_at(last + 1).0
    }

    /// Returns a contiguous flat column-major slice of length `nrows * ncols` if this view is
    /// packed without padding in column-major order.
    #[inline]
    #[must_use]
    pub const fn try_as_col_major_slice(self) -> Option<&'a [T]> {
        match contiguous_col_major_len(self.nrows, self.ncols, self.row_stride, self.col_stride) {
            Some(len) if len <= self.data.len() => Some(self.data.split_at(len).0),
            _ => None,
        }
    }

    /// Returns a contiguous flat row-major slice of length `nrows * ncols` if this view is
    /// packed without padding in row-major order.
    #[inline]
    #[must_use]
    pub const fn try_as_row_major_slice(self) -> Option<&'a [T]> {
        match contiguous_row_major_len(self.nrows, self.ncols, self.row_stride, self.col_stride) {
            Some(len) if len <= self.data.len() => Some(self.data.split_at(len).0),
            _ => None,
        }
    }

    /// Returns `(backing_slice, col_stride)` when columns are unit-strided and non-overlapping
    /// (`self.is_col_major()`), enabling zero-overhead strided column-major kernel loops where
    /// column `j` (`0..nrows`) resides at `&backing_slice[j * col_stride .. j * col_stride + nrows]`.
    #[inline]
    #[must_use]
    pub const fn try_strided_col_major(self) -> Option<(&'a [T], usize)> {
        if self.is_empty() {
            Some((&[], 0))
        } else if self.is_col_major() {
            Some((self.data, self.col_stride))
        } else {
            None
        }
    }

    /// Returns `(backing_slice, row_stride)` when rows are unit-strided and non-overlapping
    /// (`self.is_row_major()`), enabling zero-overhead strided row-major kernel loops where
    /// row `i` (`0..ncols`) resides at `&backing_slice[i * row_stride .. i * row_stride + ncols]`.
    #[inline]
    #[must_use]
    pub const fn try_strided_row_major(self) -> Option<(&'a [T], usize)> {
        if self.is_empty() {
            Some((&[], 0))
        } else if self.is_row_major() {
            Some((self.data, self.row_stride))
        } else {
            None
        }
    }

    /// Copies this view into a newly allocated 64-byte aligned column-major [`Mat<T>`].
    #[must_use]
    pub fn to_owned_mat(self) -> Mat<T> {
        let mut out = Mat::<T>::zeros(self.nrows, self.ncols);
        if self.is_empty() {
            return out;
        }
        if let Some(src) = self.try_as_col_major_slice()
            && let Some(dst) = out.try_as_col_major_slice_mut()
        {
            dst.copy_from_slice(src);
            return out;
        }
        for j in 0..self.ncols {
            for i in 0..self.nrows {
                out[(i, j)] = self[(i, j)];
            }
        }
        out
    }

    /// Fallibly copies this view into a newly allocated 64-byte aligned row-major [`Mat<T>`].
    ///
    /// Because this allocates a 64-byte aligned [`AlignedVec`](crate::AlignedVec), calling
    /// [`Mat::into_vec`] afterward performs an $O(mn)$ copy. Use
    /// [`Self::try_to_owned_row_major_vec`] for $O(1)$ zero-copy [`Mat::into_vec`] ownership
    /// transfer.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidInput`] if `nrows * ncols` overflows `usize`, or
    /// [`Error::AllocationFailed`] if heap allocation fails.
    pub fn try_to_owned_row_major(self) -> Result<Mat<T>> {
        let mut out = Mat::<T>::try_zeros_row_major(self.nrows, self.ncols)?;
        if let Some(dst) = out.try_as_row_major_slice_mut() {
            crate::mat::owned::copy_view_to_row_major_slice(self, dst);
        }
        Ok(out)
    }

    /// Copies this view into a newly allocated 64-byte aligned row-major [`Mat<T>`].
    ///
    /// Because this allocates a 64-byte aligned [`AlignedVec`](crate::AlignedVec), calling
    /// [`Mat::into_vec`] afterward performs an $O(mn)$ copy. Use [`Self::to_owned_row_major_vec`]
    /// for $O(1)$ zero-copy [`Mat::into_vec`] ownership transfer.
    ///
    /// # Panics
    ///
    /// Panics if `nrows * ncols` overflows `usize` or if memory allocation fails, matching
    /// [`Self::to_owned_mat`]. Use [`Self::try_to_owned_row_major`] for fail-closed handling.
    #[must_use]
    pub fn to_owned_row_major(self) -> Mat<T> {
        let mut out = Mat::<T>::zeros_row_major(self.nrows, self.ncols);
        if let Some(dst) = out.try_as_row_major_slice_mut() {
            crate::mat::owned::copy_view_to_row_major_slice(self, dst);
        }
        out
    }

    /// Fallibly copies this view into a `Vec`-backed row-major [`Mat<T>`] so [`Mat::into_vec`]
    /// transfers ownership in $O(1)$ with zero copying.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidInput`] if `nrows * ncols` overflows `usize`, or
    /// [`Error::AllocationFailed`] if heap allocation fails.
    pub fn try_to_owned_row_major_vec(self) -> Result<Mat<T>> {
        crate::mat::owned::try_copy_view_to_row_major_vec(self)
    }

    /// Copies this view into a `Vec`-backed row-major [`Mat<T>`] so [`Mat::into_vec`] transfers
    /// ownership in $O(1)$ with zero copying.
    ///
    /// # Panics
    ///
    /// Panics if `nrows * ncols` overflows `usize` or if memory allocation fails, matching
    /// [`Self::to_owned_row_major`]. Use [`Self::try_to_owned_row_major_vec`] for fail-closed
    /// handling.
    #[must_use]
    pub fn to_owned_row_major_vec(self) -> Mat<T> {
        crate::mat::owned::copy_view_to_row_major_vec(self)
    }
}

impl<T: Float> Index<(usize, usize)> for MatRef<'_, T> {
    type Output = T;

    #[inline]
    fn index(&self, (row, col): (usize, usize)) -> &Self::Output {
        assert!(
            row < self.nrows && col < self.ncols,
            "matrix index ({row}, {col}) out of bounds for {}x{} view",
            self.nrows,
            self.ncols
        );
        &self.data[row * self.row_stride + col * self.col_stride]
    }
}

impl<T: Float> PartialEq for MatRef<'_, T> {
    fn eq(&self, other: &Self) -> bool {
        if self.nrows != other.nrows || self.ncols != other.ncols {
            return false;
        }
        if self.is_empty() {
            return true;
        }
        if let (Some(a), Some(b)) = (
            self.try_as_col_major_slice(),
            other.try_as_col_major_slice(),
        ) {
            return a == b;
        }
        if let (Some(a), Some(b)) = (
            self.try_as_row_major_slice(),
            other.try_as_row_major_slice(),
        ) {
            return a == b;
        }
        for j in 0..self.ncols {
            for i in 0..self.nrows {
                if self[(i, j)] != other[(i, j)] {
                    return false;
                }
            }
        }
        true
    }
}

impl<T: Float> fmt::Debug for MatRef<'_, T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MatRef")
            .field("nrows", &self.nrows)
            .field("ncols", &self.ncols)
            .field("row_stride", &self.row_stride)
            .field("col_stride", &self.col_stride)
            .finish()
    }
}

/// Non-layout-generic mutable strided 2D matrix view over `&'a mut [T]`.
///
/// Enforces non-aliasing stride invariants on construction and provides 100% safe disjoint
/// column splits (for column-major views) and row splits (for row-major views).
/// `MatMut<'a, T>` is `Send` for all `T: Float`.
pub struct MatMut<'a, T: Float> {
    data: &'a mut [T],
    nrows: usize,
    ncols: usize,
    row_stride: usize,
    col_stride: usize,
}

impl<'a, T: Float> MatMut<'a, T> {
    /// Internal constructor for already-validated owned mutable buffers.
    #[inline]
    pub(crate) const fn from_raw_parts_safe_mut(
        data: &'a mut [T],
        nrows: usize,
        ncols: usize,
        row_stride: usize,
        col_stride: usize,
    ) -> Self {
        Self {
            data: if nrows == 0 || ncols == 0 {
                &mut []
            } else {
                data
            },
            nrows,
            ncols,
            row_stride,
            col_stride,
        }
    }

    /// Internal constructor for a contiguous mutable `len x 1` column view.
    #[inline]
    pub(crate) const fn from_col_unchecked_mut(data: &'a mut [T]) -> Self {
        let len = data.len();
        Self {
            data,
            nrows: len,
            ncols: 1,
            row_stride: 1,
            col_stride: len,
        }
    }

    /// Creates a zero-copy mutable column-major matrix view over `data`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidInput`] on `nrows * ncols` overflow or
    /// [`Error::DimensionMismatch`] if `data.len() != nrows * ncols`.
    pub fn from_col_major_slice_mut(data: &'a mut [T], nrows: usize, ncols: usize) -> Result<Self> {
        check_slice_shape(data.len(), nrows, ncols)?;
        Ok(Self::from_raw_parts_safe_mut(data, nrows, ncols, 1, nrows))
    }

    /// Creates a zero-copy mutable row-major matrix view over `data`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidInput`] on `nrows * ncols` overflow or
    /// [`Error::DimensionMismatch`] if `data.len() != nrows * ncols`.
    pub fn from_row_major_slice_mut(data: &'a mut [T], nrows: usize, ncols: usize) -> Result<Self> {
        check_slice_shape(data.len(), nrows, ncols)?;
        Ok(Self::from_raw_parts_safe_mut(data, nrows, ncols, ncols, 1))
    }

    /// Creates a validated non-aliasing mutable strided matrix view over `data`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidInput`] if offsets overflow `usize` or if any two distinct
    /// coordinates `(i1, j1) != (i2, j2)` alias the same slot; returns
    /// [`Error::DimensionMismatch`] if `data.len()` is smaller than the required span.
    pub fn from_strided_slice_mut(
        data: &'a mut [T],
        nrows: usize,
        ncols: usize,
        row_stride: usize,
        col_stride: usize,
    ) -> Result<Self> {
        let min_len = validate_strided_span(data.len(), nrows, ncols, row_stride, col_stride)?;
        validate_non_aliasing_strides(nrows, ncols, row_stride, col_stride)?;
        Ok(Self {
            data: &mut data[..min_len],
            nrows,
            ncols,
            row_stride,
            col_stride,
        })
    }

    /// Returns the number of rows.
    #[inline]
    #[must_use]
    pub const fn nrows(&self) -> usize {
        self.nrows
    }

    /// Returns the number of columns.
    #[inline]
    #[must_use]
    pub const fn ncols(&self) -> usize {
        self.ncols
    }

    /// Returns `(nrows, ncols)`.
    #[inline]
    #[must_use]
    pub const fn shape(&self) -> (usize, usize) {
        (self.nrows, self.ncols)
    }

    /// Returns the element stride between consecutive rows.
    #[inline]
    #[must_use]
    pub const fn row_stride(&self) -> usize {
        self.row_stride
    }

    /// Returns the element stride between consecutive columns.
    #[inline]
    #[must_use]
    pub const fn col_stride(&self) -> usize {
        self.col_stride
    }

    /// Returns `true` if `nrows == 0 || ncols == 0`.
    #[inline]
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.nrows == 0 || self.ncols == 0
    }

    /// Returns `true` if columns are stored contiguously with non-overlapping column spans
    /// (`(row_stride == 1 || nrows == 1)` and `(ncols <= 1 || col_stride >= nrows)`, or empty).
    #[inline]
    #[must_use]
    pub const fn is_col_major(&self) -> bool {
        is_col_major_strides(self.nrows, self.ncols, self.row_stride, self.col_stride)
    }

    /// Returns `true` if rows are stored contiguously with non-overlapping row spans
    /// (`(col_stride == 1 || ncols == 1)` and `(nrows <= 1 || row_stride >= ncols)`, or empty).
    #[inline]
    #[must_use]
    pub const fn is_row_major(&self) -> bool {
        is_row_major_strides(self.nrows, self.ncols, self.row_stride, self.col_stride)
    }

    /// Returns the element at `(row, col)`, or `None` if out of bounds.
    #[inline]
    #[must_use]
    pub fn get(&self, row: usize, col: usize) -> Option<T> {
        self.as_ref().get(row, col)
    }

    /// Returns a mutable reference to the element at `(row, col)`, or `None` if out of bounds.
    #[inline]
    #[must_use]
    pub fn get_mut(&mut self, row: usize, col: usize) -> Option<&mut T> {
        if row >= self.nrows || col >= self.ncols {
            return None;
        }
        let idx = row * self.row_stride + col * self.col_stride;
        self.data.get_mut(idx)
    }

    /// Borrows this mutable view immutably as a [`MatRef`].
    #[inline]
    #[must_use]
    pub const fn as_ref(&self) -> MatRef<'_, T> {
        MatRef {
            data: self.data,
            nrows: self.nrows,
            ncols: self.ncols,
            row_stride: self.row_stride,
            col_stride: self.col_stride,
        }
    }

    /// Reborrows this mutable view immutably as a [`MatRef`].
    #[inline]
    #[must_use]
    pub const fn reborrow(&self) -> MatRef<'_, T> {
        self.as_ref()
    }

    /// Reborrows this mutable view with a shorter lifetime.
    #[inline]
    #[must_use]
    pub const fn reborrow_mut(&mut self) -> MatMut<'_, T> {
        MatMut {
            data: self.data,
            nrows: self.nrows,
            ncols: self.ncols,
            row_stride: self.row_stride,
            col_stride: self.col_stride,
        }
    }

    /// Returns the zero-copy mutable logical transpose of this view.
    #[inline]
    #[must_use]
    pub const fn transpose_mut(self) -> Self {
        Self {
            data: self.data,
            nrows: self.ncols,
            ncols: self.nrows,
            row_stride: self.col_stride,
            col_stride: self.row_stride,
        }
    }

    /// Returns a zero-copy mutable submatrix view covering `row_start..row_start + nrows` and
    /// `col_start..col_start + ncols`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidInput`] if either range exceeds the parent view bounds.
    pub fn submatrix_mut(
        self,
        row_start: usize,
        col_start: usize,
        nrows: usize,
        ncols: usize,
    ) -> Result<Self> {
        validate_submatrix_bounds(self.nrows, self.ncols, row_start, col_start, nrows, ncols)?;
        if nrows == 0 || ncols == 0 {
            return Ok(Self {
                data: &mut [],
                nrows,
                ncols,
                row_stride: self.row_stride,
                col_stride: self.col_stride,
            });
        }
        let start = row_start * self.row_stride + col_start * self.col_stride;
        let span = (nrows - 1) * self.row_stride + (ncols - 1) * self.col_stride + 1;
        Ok(Self {
            data: &mut self.data[start..start + span],
            nrows,
            ncols,
            row_stride: self.row_stride,
            col_stride: self.col_stride,
        })
    }

    /// Returns a zero-copy mutable subview covering rows `row_start..row_start + nrows`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidInput`] if the row range is out of bounds.
    #[inline]
    pub fn subrows_mut(self, row_start: usize, nrows: usize) -> Result<Self> {
        let ncols = self.ncols;
        self.submatrix_mut(row_start, 0, nrows, ncols)
    }

    /// Returns a zero-copy mutable subview covering columns `col_start..col_start + ncols`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidInput`] if the column range is out of bounds.
    #[inline]
    pub fn subcols_mut(self, col_start: usize, ncols: usize) -> Result<Self> {
        let nrows = self.nrows;
        self.submatrix_mut(0, col_start, nrows, ncols)
    }

    /// Returns mutable row `row` as a zero-copy `1 x ncols` view.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidInput`] if `row >= self.nrows()`.
    #[inline]
    pub fn row_mut(self, row: usize) -> Result<Self> {
        if row >= self.nrows {
            return Err(Error::InvalidInput {
                detail: format!("row index {row} out of bounds for nrows={}", self.nrows),
            });
        }
        let ncols = self.ncols;
        self.submatrix_mut(row, 0, 1, ncols)
    }

    /// Returns mutable column `col` as a zero-copy `nrows x 1` view.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidInput`] if `col >= self.ncols()`.
    #[inline]
    pub fn col_mut(self, col: usize) -> Result<Self> {
        if col >= self.ncols {
            return Err(Error::InvalidInput {
                detail: format!("col index {col} out of bounds for ncols={}", self.ncols),
            });
        }
        let nrows = self.nrows;
        self.submatrix_mut(0, col, nrows, 1)
    }

    /// Returns a contiguous shared column-major slice if packed without padding.
    #[inline]
    #[must_use]
    pub fn try_as_col_major_slice(&self) -> Option<&[T]> {
        self.as_ref().try_as_col_major_slice()
    }

    /// Returns a contiguous mutable column-major slice if packed without padding.
    #[inline]
    #[must_use]
    pub fn try_as_col_major_slice_mut(&mut self) -> Option<&mut [T]> {
        let len =
            contiguous_col_major_len(self.nrows, self.ncols, self.row_stride, self.col_stride)?;
        self.data.get_mut(..len)
    }

    /// Returns a contiguous shared row-major slice if packed without padding.
    #[inline]
    #[must_use]
    pub fn try_as_row_major_slice(&self) -> Option<&[T]> {
        self.as_ref().try_as_row_major_slice()
    }

    /// Returns a contiguous mutable row-major slice if packed without padding.
    #[inline]
    #[must_use]
    pub fn try_as_row_major_slice_mut(&mut self) -> Option<&mut [T]> {
        let len =
            contiguous_row_major_len(self.nrows, self.ncols, self.row_stride, self.col_stride)?;
        self.data.get_mut(..len)
    }

    #[doc(hidden)]
    #[inline]
    #[must_use]
    pub fn try_strided_row_major_mut(&mut self) -> Option<(&mut [T], usize)> {
        if self.is_empty() {
            Some((&mut [], 0))
        } else if self.is_row_major() {
            Some((self.data, self.row_stride))
        } else {
            None
        }
    }

    /// Returns a contiguous mutable slice covering `row_start..row_start + len` of column `col`
    /// when unit-strided (`row_stride == 1 || len <= 1`), without allocating or exposing inter-column gaps.
    #[inline]
    #[must_use]
    pub fn col_slice_mut(&mut self, row_start: usize, col: usize, len: usize) -> Option<&mut [T]> {
        if col >= self.ncols
            || row_start
                .checked_add(len)
                .is_none_or(|end| end > self.nrows)
        {
            return None;
        }
        if len == 0 {
            return Some(&mut []);
        }
        if self.row_stride == 1 || len == 1 {
            let start = row_start * self.row_stride + col * self.col_stride;
            self.data.get_mut(start..start + len)
        } else {
            None
        }
    }

    /// Returns a contiguous mutable slice covering `col_start..col_start + len` of row `row`
    /// when unit-strided (`col_stride == 1 || len <= 1`), without allocating or exposing inter-row gaps.
    #[inline]
    #[must_use]
    pub fn row_slice_mut(&mut self, row: usize, col_start: usize, len: usize) -> Option<&mut [T]> {
        if row >= self.nrows
            || col_start
                .checked_add(len)
                .is_none_or(|end| end > self.ncols)
        {
            return None;
        }
        if len == 0 {
            return Some(&mut []);
        }
        if self.col_stride == 1 || len == 1 {
            let start = row * self.row_stride + col_start * self.col_stride;
            self.data.get_mut(start..start + len)
        } else {
            None
        }
    }

    /// Borrows `4` disjoint contiguous column segments `row_start..row_start + len` for columns
    /// `col_start..col_start + 4` simultaneously on any column-major (packed or strided) view.
    #[doc(hidden)]
    #[inline]
    #[must_use]
    pub fn col_slices_4_mut(
        &mut self,
        row_start: usize,
        col_start: usize,
        len: usize,
    ) -> Option<[&mut [T]; 4]> {
        if !self.is_col_major()
            || col_start.checked_add(4).is_none_or(|end| end > self.ncols)
            || row_start
                .checked_add(len)
                .is_none_or(|end| end > self.nrows)
        {
            return None;
        }
        if len == 0 {
            return Some([&mut [], &mut [], &mut [], &mut []]);
        }
        let cs = self.col_stride;
        let base = col_start * cs + row_start;
        let rem = self.data.get_mut(base..)?;
        let (c0, rem) = rem.split_at_mut_checked(cs)?;
        let (c1, rem) = rem.split_at_mut_checked(cs)?;
        let (c2, rem) = rem.split_at_mut_checked(cs)?;
        let c3 = rem.get_mut(..len)?;
        Some([&mut c0[..len], &mut c1[..len], &mut c2[..len], c3])
    }

    /// Borrows `6` disjoint contiguous column segments `row_start..row_start + len` for columns
    /// `col_start..col_start + 6` simultaneously on any column-major (packed or strided) view.
    #[doc(hidden)]
    #[inline]
    #[must_use]
    pub fn col_slices_6_mut(
        &mut self,
        row_start: usize,
        col_start: usize,
        len: usize,
    ) -> Option<[&mut [T]; 6]> {
        if !self.is_col_major()
            || col_start.checked_add(6).is_none_or(|end| end > self.ncols)
            || row_start
                .checked_add(len)
                .is_none_or(|end| end > self.nrows)
        {
            return None;
        }
        if len == 0 {
            return Some([&mut [], &mut [], &mut [], &mut [], &mut [], &mut []]);
        }
        let cs = self.col_stride;
        let base = col_start * cs + row_start;
        let rem = self.data.get_mut(base..)?;
        let (c0, rem) = rem.split_at_mut_checked(cs)?;
        let (c1, rem) = rem.split_at_mut_checked(cs)?;
        let (c2, rem) = rem.split_at_mut_checked(cs)?;
        let (c3, rem) = rem.split_at_mut_checked(cs)?;
        let (c4, rem) = rem.split_at_mut_checked(cs)?;
        let c5 = rem.get_mut(..len)?;
        Some([
            &mut c0[..len],
            &mut c1[..len],
            &mut c2[..len],
            &mut c3[..len],
            &mut c4[..len],
            c5,
        ])
    }

    /// Borrows `4` disjoint contiguous row segments `col_start..col_start + len` for rows
    /// `row_start..row_start + 4` simultaneously on any row-major (packed or strided) view.
    #[doc(hidden)]
    #[inline]
    #[must_use]
    pub fn row_slices_4_mut(
        &mut self,
        row_start: usize,
        col_start: usize,
        len: usize,
    ) -> Option<[&mut [T]; 4]> {
        if !self.is_row_major()
            || row_start.checked_add(4).is_none_or(|end| end > self.nrows)
            || col_start
                .checked_add(len)
                .is_none_or(|end| end > self.ncols)
        {
            return None;
        }
        if len == 0 {
            return Some([&mut [], &mut [], &mut [], &mut []]);
        }
        let rs = self.row_stride;
        let base = row_start * rs + col_start;
        let rem = self.data.get_mut(base..)?;
        let (r0, rem) = rem.split_at_mut_checked(rs)?;
        let (r1, rem) = rem.split_at_mut_checked(rs)?;
        let (r2, rem) = rem.split_at_mut_checked(rs)?;
        let r3 = rem.get_mut(..len)?;
        Some([&mut r0[..len], &mut r1[..len], &mut r2[..len], r3])
    }

    /// Borrows `8` disjoint contiguous row segments `col_start..col_start + len` for rows
    /// `row_start..row_start + 8` simultaneously on any row-major (packed or strided) view.
    #[doc(hidden)]
    #[inline]
    #[must_use]
    pub fn row_slices_8_mut(
        &mut self,
        row_start: usize,
        col_start: usize,
        len: usize,
    ) -> Option<[&mut [T]; 8]> {
        if !self.is_row_major()
            || row_start.checked_add(8).is_none_or(|end| end > self.nrows)
            || col_start
                .checked_add(len)
                .is_none_or(|end| end > self.ncols)
        {
            return None;
        }
        if len == 0 {
            return Some([
                &mut [],
                &mut [],
                &mut [],
                &mut [],
                &mut [],
                &mut [],
                &mut [],
                &mut [],
            ]);
        }
        let rs = self.row_stride;
        let base = row_start * rs + col_start;
        let rem = self.data.get_mut(base..)?;
        let (r0, rem) = rem.split_at_mut_checked(rs)?;
        let (r1, rem) = rem.split_at_mut_checked(rs)?;
        let (r2, rem) = rem.split_at_mut_checked(rs)?;
        let (r3, rem) = rem.split_at_mut_checked(rs)?;
        let (r4, rem) = rem.split_at_mut_checked(rs)?;
        let (r5, rem) = rem.split_at_mut_checked(rs)?;
        let (r6, rem) = rem.split_at_mut_checked(rs)?;
        let r7 = rem.get_mut(..len)?;
        Some([
            &mut r0[..len],
            &mut r1[..len],
            &mut r2[..len],
            &mut r3[..len],
            &mut r4[..len],
            &mut r5[..len],
            &mut r6[..len],
            r7,
        ])
    }

    #[inline]
    fn empty_like(&self, nrows: usize, ncols: usize) -> Self {
        Self {
            data: &mut [],
            nrows,
            ncols,
            row_stride: self.row_stride,
            col_stride: self.col_stride,
        }
    }

    /// Splits a column-major mutable view into two disjoint mutable column blocks
    /// `(0..mid, mid..ncols)` in 100% safe Rust.
    ///
    /// Works on both packed column-major views and row-sliced strided column-major views
    /// (`row_stride == 1 && col_stride >= nrows`).
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidInput`] if `mid > self.ncols()` or if `!self.is_col_major()`.
    pub fn split_at_col_mut(self, mid: usize) -> Result<(Self, Self)> {
        if mid > self.ncols {
            return Err(Error::InvalidInput {
                detail: format!(
                    "split_at_col_mut: mid ({mid}) exceeds ncols ({})",
                    self.ncols
                ),
            });
        }
        if !self.is_col_major() {
            return Err(Error::InvalidInput {
                detail: format!(
                    "split_at_col_mut requires a column-major view (got row_stride={}, col_stride={}, nrows={})",
                    self.row_stride, self.col_stride, self.nrows
                ),
            });
        }
        if self.is_empty() {
            return Ok((
                self.empty_like(self.nrows, mid),
                self.empty_like(self.nrows, self.ncols - mid),
            ));
        }
        if mid == 0 {
            let empty_left = self.empty_like(self.nrows, 0);
            return Ok((empty_left, self));
        }
        if mid == self.ncols {
            let empty_right = self.empty_like(self.nrows, 0);
            return Ok((self, empty_right));
        }
        let split_offset = mid * self.col_stride;
        let data_len = self.data.len();
        let (left_data, right_data) = self.data.split_at_mut_checked(split_offset).ok_or_else(
            || Error::InvalidInput {
                detail: format!(
                    "split_at_col_mut: split offset {split_offset} exceeds buffer len {data_len}"
                ),
            },
        )?;
        let left = Self {
            data: left_data,
            nrows: self.nrows,
            ncols: mid,
            row_stride: self.row_stride,
            col_stride: self.col_stride,
        };
        let right = Self {
            data: right_data,
            nrows: self.nrows,
            ncols: self.ncols - mid,
            row_stride: self.row_stride,
            col_stride: self.col_stride,
        };
        Ok((left, right))
    }

    /// Splits a row-major mutable view into two disjoint mutable row blocks
    /// `(0..mid, mid..nrows)` in 100% safe Rust.
    ///
    /// Works on both packed row-major views and column-sliced strided row-major views
    /// (`col_stride == 1 && row_stride >= ncols`).
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidInput`] if `mid > self.nrows()` or if `!self.is_row_major()`.
    pub fn split_at_row_mut(self, mid: usize) -> Result<(Self, Self)> {
        if mid > self.nrows {
            return Err(Error::InvalidInput {
                detail: format!(
                    "split_at_row_mut: mid ({mid}) exceeds nrows ({})",
                    self.nrows
                ),
            });
        }
        if !self.is_row_major() {
            return Err(Error::InvalidInput {
                detail: format!(
                    "split_at_row_mut requires a row-major view (got row_stride={}, col_stride={}, ncols={})",
                    self.row_stride, self.col_stride, self.ncols
                ),
            });
        }
        if self.is_empty() {
            return Ok((
                self.empty_like(mid, self.ncols),
                self.empty_like(self.nrows - mid, self.ncols),
            ));
        }
        if mid == 0 {
            let empty_top = self.empty_like(0, self.ncols);
            return Ok((empty_top, self));
        }
        if mid == self.nrows {
            let empty_bot = self.empty_like(0, self.ncols);
            return Ok((self, empty_bot));
        }
        let split_offset = mid * self.row_stride;
        let data_len = self.data.len();
        let (top_data, bot_data) = self.data.split_at_mut_checked(split_offset).ok_or_else(
            || Error::InvalidInput {
                detail: format!(
                    "split_at_row_mut: split offset {split_offset} exceeds buffer len {data_len}"
                ),
            },
        )?;
        let top = Self {
            data: top_data,
            nrows: mid,
            ncols: self.ncols,
            row_stride: self.row_stride,
            col_stride: self.col_stride,
        };
        let bot = Self {
            data: bot_data,
            nrows: self.nrows - mid,
            ncols: self.ncols,
            row_stride: self.row_stride,
            col_stride: self.col_stride,
        };
        Ok((top, bot))
    }

    /// Overwrites every entry of this view with `val`.
    pub fn fill(&mut self, val: T) {
        if self.is_empty() {
            return;
        }
        if let Some(slice) = self.try_as_col_major_slice_mut() {
            slice.fill(val);
            return;
        }
        if let Some(slice) = self.try_as_row_major_slice_mut() {
            slice.fill(val);
            return;
        }
        if self.row_stride <= self.col_stride {
            for j in 0..self.ncols {
                for i in 0..self.nrows {
                    self[(i, j)] = val;
                }
            }
        } else {
            for i in 0..self.nrows {
                for j in 0..self.ncols {
                    self[(i, j)] = val;
                }
            }
        }
    }

    /// Copies all entries from `src` into `self`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`] if shapes do not match.
    pub fn copy_from(&mut self, src: MatRef<'_, T>) -> Result<()> {
        if self.nrows != src.nrows() {
            return Err(Error::DimensionMismatch {
                context: "MatMut::copy_from rows".to_owned(),
                expected: self.nrows,
                actual: src.nrows(),
            });
        }
        if self.ncols != src.ncols() {
            return Err(Error::DimensionMismatch {
                context: "MatMut::copy_from cols".to_owned(),
                expected: self.ncols,
                actual: src.ncols(),
            });
        }
        if self.is_empty() {
            return Ok(());
        }
        if let (Some(dst), Some(s)) = (
            self.try_as_col_major_slice_mut(),
            src.try_as_col_major_slice(),
        ) {
            dst.copy_from_slice(s);
            return Ok(());
        }
        if let (Some(dst), Some(s)) = (
            self.try_as_row_major_slice_mut(),
            src.try_as_row_major_slice(),
        ) {
            dst.copy_from_slice(s);
            return Ok(());
        }
        if self.row_stride <= self.col_stride {
            for j in 0..self.ncols {
                for i in 0..self.nrows {
                    self[(i, j)] = src[(i, j)];
                }
            }
        } else {
            for i in 0..self.nrows {
                for j in 0..self.ncols {
                    self[(i, j)] = src[(i, j)];
                }
            }
        }
        Ok(())
    }

    /// Copies this mutable view into a newly allocated 64-byte aligned column-major [`Mat<T>`].
    #[must_use]
    pub fn to_owned_mat(&self) -> Mat<T> {
        self.as_ref().to_owned_mat()
    }
}

impl<T: Float> Index<(usize, usize)> for MatMut<'_, T> {
    type Output = T;

    #[inline]
    fn index(&self, (row, col): (usize, usize)) -> &Self::Output {
        assert!(
            row < self.nrows && col < self.ncols,
            "matrix index ({row}, {col}) out of bounds for {}x{} mutable view",
            self.nrows,
            self.ncols
        );
        &self.data[row * self.row_stride + col * self.col_stride]
    }
}

impl<T: Float> IndexMut<(usize, usize)> for MatMut<'_, T> {
    #[inline]
    fn index_mut(&mut self, (row, col): (usize, usize)) -> &mut Self::Output {
        assert!(
            row < self.nrows && col < self.ncols,
            "matrix index ({row}, {col}) out of bounds for {}x{} mutable view",
            self.nrows,
            self.ncols
        );
        &mut self.data[row * self.row_stride + col * self.col_stride]
    }
}

impl<T: Float> PartialEq for MatMut<'_, T> {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.as_ref() == other.as_ref()
    }
}

impl<T: Float> fmt::Debug for MatMut<'_, T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MatMut")
            .field("nrows", &self.nrows)
            .field("ncols", &self.ncols)
            .field("row_stride", &self.row_stride)
            .field("col_stride", &self.col_stride)
            .finish()
    }
}

#[cfg(test)]
mod tests {
    use super::{MatMut, MatRef};
    use crate::Error;

    fn assert_copy<T: Copy>() {}
    fn assert_send<T: Send>() {}
    fn assert_sync<T: Sync>() {}

    #[test]
    fn storage_slice_bounds_strided_subviews_and_split_reborrows() {
        let mut data = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0];
        let view = MatRef::from_strided_slice(&data, 2, 2, 5, 2).unwrap();
        assert_eq!(view.as_storage_slice(), &data[..8]);
        assert_eq!(view.transpose().as_storage_slice(), &data[..8]);
        assert_eq!(view.col(1).unwrap().as_storage_slice(), &data[2..8]);
        assert!(view.subrows(1, 0).unwrap().as_storage_slice().is_empty());

        let padded = MatMut::from_strided_slice_mut(&mut data, 3, 2, 4, 1).unwrap();
        let (top, bottom) = padded.split_at_row_mut(2).unwrap();
        assert_eq!(
            top.as_ref().as_storage_slice(),
            &[0.0, 1.0, 2.0, 3.0, 4.0, 5.0]
        );
        assert_eq!(bottom.as_ref().as_storage_slice(), &[8.0, 9.0]);
    }

    #[test]
    fn mat_views_traits_transpose_submatrix_and_slices() {
        assert_copy::<MatRef<'_, f64>>();
        assert_send::<MatRef<'_, f64>>();
        assert_sync::<MatRef<'_, f64>>();
        assert_send::<MatMut<'_, f64>>();
        assert_copy::<MatRef<'_, f32>>();
        assert_send::<MatMut<'_, f32>>();

        // Logical 2x3 matrix:
        // [ 1, 2, 3 ]
        // [ 4, 5, 6 ]
        let col_buf = [1.0_f64, 4.0, 2.0, 5.0, 3.0, 6.0];
        let row_buf = [1.0_f64, 2.0, 3.0, 4.0, 5.0, 6.0];
        let cm = MatRef::from_col_major_slice(&col_buf, 2, 3).unwrap();
        let rm = MatRef::from_row_major_slice(&row_buf, 2, 3).unwrap();

        assert_eq!(cm, rm);
        assert!(cm.is_col_major() && !cm.is_row_major());
        assert!(rm.is_row_major() && !rm.is_col_major());
        assert_eq!(cm.try_as_col_major_slice(), Some(col_buf.as_slice()));
        assert_eq!(cm.try_as_row_major_slice(), None);
        assert_eq!(rm.try_as_row_major_slice(), Some(row_buf.as_slice()));
        assert_eq!(rm.try_as_col_major_slice(), None);

        // Transpose swaps layout properties without copying.
        let cm_t = cm.transpose();
        assert_eq!(cm_t.shape(), (3, 2));
        assert!(cm_t.is_row_major());
        assert_eq!(cm_t.try_as_row_major_slice(), Some(col_buf.as_slice()));
        assert_eq!(cm_t[(2, 1)], 6.0);
        assert_eq!(cm_t.get(3, 0), None);

        // Submatrix, row, col views.
        let sub = cm.submatrix(0, 1, 2, 2).unwrap();
        assert_eq!(sub.shape(), (2, 2));
        assert_eq!(sub[(0, 0)], 2.0);
        assert_eq!(sub[(1, 1)], 6.0);
        assert_eq!(sub.try_as_col_major_slice(), Some(&col_buf[2..6]));

        // Row-sliced col-major view is still `is_col_major` and each column is contiguous!
        let sub_row = cm.subrows(1, 1).unwrap();
        assert_eq!(sub_row.shape(), (1, 3));
        assert_eq!(sub_row[(0, 0)], 4.0);
        assert_eq!(sub_row[(0, 2)], 6.0);
        assert_eq!(sub_row.try_as_col_major_slice(), None);

        let col1 = cm.col(1).unwrap();
        assert_eq!(col1.shape(), (2, 1));
        assert_eq!(col1.try_as_col_major_slice(), Some(&[2.0, 5.0][..]));

        let row1 = rm.row(1).unwrap();
        assert_eq!(row1.shape(), (1, 3));
        assert_eq!(row1.try_as_row_major_slice(), Some(&[4.0, 5.0, 6.0][..]));

        let owned = rm.to_owned_mat();
        assert_eq!(owned.as_ref(), cm);
        assert_eq!(owned.as_ref(), rm);
    }

    #[test]
    fn mat_mut_safe_disjoint_column_and_row_splits() {
        // 4x5 col-major matrix, row-sliced to middle 2 rows (rows 1..3), then split by col!
        let mut buf: Vec<f64> = (0..20).map(|x| x as f64).collect();
        {
            let full = MatMut::from_col_major_slice_mut(&mut buf, 4, 5).unwrap();
            let sub = full.subrows_mut(1, 2).unwrap();
            assert!(sub.is_col_major());
            assert_eq!(sub.try_as_col_major_slice(), None);

            let (mut left, mut right) = sub.split_at_col_mut(2).unwrap();
            assert_eq!(left.shape(), (2, 2));
            assert_eq!(right.shape(), (2, 3));
            left[(0, 0)] = -1.0;
            left[(1, 1)] = -2.0;
            right[(0, 0)] = 100.0;
            right[(1, 2)] = 200.0;

            // Boundary splits at 0 and ncols succeed without touching data.
            let (l0, r0) = left.reborrow_mut().split_at_col_mut(0).unwrap();
            assert_eq!(l0.shape(), (2, 0));
            assert_eq!(r0.shape(), (2, 2));
            let (l_end, r_end) = right.reborrow_mut().split_at_col_mut(3).unwrap();
            assert_eq!(l_end.shape(), (2, 3));
            assert_eq!(r_end.shape(), (2, 0));
        }
        let check = MatRef::from_col_major_slice(&buf, 4, 5).unwrap();
        assert_eq!(check[(1, 0)], -1.0);
        assert_eq!(check[(2, 1)], -2.0);
        assert_eq!(check[(1, 2)], 100.0);
        assert_eq!(check[(2, 4)], 200.0);
        // Untouched rows 0 and 3 remain intact.
        assert_eq!(check[(0, 0)], 0.0);
        assert_eq!(check[(3, 4)], 19.0);

        // 5x4 row-major matrix, col-sliced to cols 1..3, then split by row!
        let mut rbuf: Vec<f64> = (0..20).map(|x| x as f64).collect();
        {
            let full = MatMut::from_row_major_slice_mut(&mut rbuf, 5, 4).unwrap();
            let sub = full.subcols_mut(1, 2).unwrap();
            assert!(sub.is_row_major());
            let (mut top, mut bot) = sub.split_at_row_mut(2).unwrap();
            assert_eq!(top.shape(), (2, 2));
            assert_eq!(bot.shape(), (3, 2));
            top[(1, 1)] = -9.0;
            bot[(2, 0)] = 99.0;
        }
        let rcheck = MatRef::from_row_major_slice(&rbuf, 5, 4).unwrap();
        assert_eq!(rcheck[(1, 2)], -9.0);
        assert_eq!(rcheck[(4, 1)], 99.0);
        assert_eq!(rcheck[(0, 0)], 0.0);
    }

    #[test]
    fn strided_validation_rejects_overflow_oob_and_mutable_aliasing() {
        let mut buf = [0.0_f64; 16];
        // Buffer too short.
        assert!(matches!(
            MatRef::from_strided_slice(&buf[..5], 2, 3, 1, 3),
            Err(Error::DimensionMismatch {
                expected: 8,
                actual: 5,
                ..
            })
        ));
        // Offset overflow.
        assert!(matches!(
            MatRef::from_strided_slice(&buf, usize::MAX, 2, 2, 1),
            Err(Error::InvalidInput { .. })
        ));
        // Mutable aliasing rejected: zero stride for multi-row/col, and GCD collision (4x3, rs=2, cs=3).
        assert!(matches!(
            MatMut::from_strided_slice_mut(&mut buf, 2, 2, 0, 1),
            Err(Error::InvalidInput { .. })
        ));
        assert!(matches!(
            MatMut::from_strided_slice_mut(&mut buf, 2, 2, 2, 2),
            Err(Error::InvalidInput { .. })
        ));
        assert!(matches!(
            MatMut::from_strided_slice_mut(&mut buf, 4, 3, 2, 3),
            Err(Error::InvalidInput { .. })
        ));
        // Non-aliasing 3x3 with rs=2, cs=3 (offsets 0,3,6; 2,5,8; 4,7,10) is accepted!
        assert!(MatMut::from_strided_slice_mut(&mut buf, 3, 3, 2, 3).is_ok());

        // Splitting wrong layout fails closed.
        let mut cm_buf = [0.0_f64; 6];
        let cm = MatMut::from_col_major_slice_mut(&mut cm_buf, 2, 3).unwrap();
        assert!(matches!(
            cm.split_at_row_mut(1),
            Err(Error::InvalidInput { .. })
        ));
        let rm = MatMut::from_row_major_slice_mut(&mut cm_buf, 2, 3).unwrap();
        assert!(matches!(
            rm.split_at_col_mut(1),
            Err(Error::InvalidInput { .. })
        ));

        // copy_from & fill across col-major, row-major, and strided views.
        let mut dst_buf = [0.0_f64; 12];
        let mut dst = MatMut::from_strided_slice_mut(&mut dst_buf, 2, 2, 2, 6).unwrap();
        let src_buf = [1.0_f64, 2.0, 3.0, 4.0];
        let src = MatRef::from_row_major_slice(&src_buf, 2, 2).unwrap();
        dst.copy_from(src).unwrap();
        assert_eq!(dst.as_ref(), src);
        dst.fill(-5.0);
        assert_eq!(dst[(0, 0)], -5.0);
        assert_eq!(dst[(1, 1)], -5.0);
        // Untouched padding slots remain 0.0.
        assert_eq!(dst_buf[1], 0.0);
        assert_eq!(dst_buf[3], 0.0);
    }

    #[test]
    fn one_dimensional_views_support_consistent_layout_and_splits() {
        use crate::{ColMut, Mat};

        // 1. `n x 1` column view from `ColMut::as_mat_mut` supports `split_at_row_mut`.
        let mut col_buf = [1.0_f64, 2.0, 3.0, 4.0, 5.0];
        {
            let mut col_mut = ColMut::from_slice_mut(&mut col_buf);
            let mut mat = col_mut.as_mat_mut();
            assert!(mat.is_col_major());
            assert!(mat.is_row_major());
            assert!(mat.try_as_col_major_slice_mut().is_some());
            assert!(mat.try_as_row_major_slice_mut().is_some());
            let (mut top, mut bot) = mat.split_at_row_mut(2).unwrap();
            assert_eq!(top.shape(), (2, 1));
            assert_eq!(bot.shape(), (3, 1));
            top[(1, 0)] = 20.0;
            bot[(2, 0)] = 50.0;
        }
        assert_eq!(col_buf, [1.0, 20.0, 3.0, 4.0, 50.0]);

        // 2. `1 x n` row view from a row-major `Mat` supports `split_at_col_mut`.
        let mut rm = Mat::from_fn_row_major(3, 4, |i, j| (i * 10 + j) as f64);
        {
            let mut row1 = rm.as_mut().row_mut(1).unwrap();
            assert!(row1.is_row_major());
            assert!(row1.is_col_major());
            assert!(row1.try_as_row_major_slice_mut().is_some());
            assert!(row1.try_as_col_major_slice_mut().is_some());
            let (mut left, mut right) = row1.split_at_col_mut(2).unwrap();
            assert_eq!(left.shape(), (1, 2));
            assert_eq!(right.shape(), (1, 2));
            left[(0, 0)] = -10.0;
            right[(0, 1)] = -13.0;
        }
        assert_eq!(rm[(1, 0)], -10.0);
        assert_eq!(rm[(1, 3)], -13.0);
        assert_eq!(rm[(0, 0)], 0.0);
        assert_eq!(rm[(2, 3)], 23.0);

        // 3. Strided `n x 1` column of row-major `Mat` supports `split_at_row_mut` (not col-major),
        //    and strided `1 x n` row of col-major `Mat` supports `split_at_col_mut` (not row-major).
        {
            let col2 = rm.as_mut().col_mut(2).unwrap();
            assert!(col2.is_row_major());
            assert!(!col2.is_col_major());
            assert_eq!(col2.try_as_col_major_slice(), None);
            assert_eq!(col2.try_as_row_major_slice(), None);
            let (mut top, mut bot) = col2.split_at_row_mut(1).unwrap();
            top[(0, 0)] = 100.0;
            bot[(1, 0)] = 200.0;
        }
        assert_eq!(rm[(0, 2)], 100.0);
        assert_eq!(rm[(2, 2)], 200.0);

        let mut cm = Mat::from_fn(3, 4, |i, j| (i * 10 + j) as f64);
        {
            let row2 = cm.as_mut().row_mut(2).unwrap();
            assert!(row2.is_col_major());
            assert!(!row2.is_row_major());
            let (mut left, mut right) = row2.split_at_col_mut(2).unwrap();
            left[(0, 1)] = 300.0;
            right[(0, 0)] = 400.0;
        }
        assert_eq!(cm[(2, 1)], 300.0);
        assert_eq!(cm[(2, 2)], 400.0);

        // 4. Zero-stride broadcast `MatRef` views (1 x n with cs=0, n x 1 with rs=0) return false
        //    for both `is_col_major` and `is_row_major`.
        let one = [42.0_f64];
        let bcast_row = MatRef::from_strided_slice(&one, 1, 4, 0, 0).unwrap();
        assert!(!bcast_row.is_col_major());
        assert!(!bcast_row.is_row_major());
        assert_eq!(bcast_row.try_as_col_major_slice(), None);
        assert_eq!(bcast_row.try_as_row_major_slice(), None);

        let bcast_col = MatRef::from_strided_slice(&one, 4, 1, 0, 0).unwrap();
        assert!(!bcast_col.is_col_major());
        assert!(!bcast_col.is_row_major());
        assert_eq!(bcast_col.try_as_col_major_slice(), None);
        assert_eq!(bcast_col.try_as_row_major_slice(), None);
    }

    #[test]
    fn strided_multi_col_and_multi_row_slice_helpers_preserve_gaps() {
        let mut buf = vec![-1.0_f64; 12 * 8];
        {
            let mut full = MatMut::from_col_major_slice_mut(&mut buf, 12, 8).unwrap();
            let mut sub = full.reborrow_mut().submatrix_mut(2, 1, 8, 6).unwrap();
            assert_eq!(sub.as_ref().try_strided_col_major().unwrap().1, 12);
            assert!(sub.as_ref().try_strided_row_major().is_none());

            let cols6 = sub.col_slices_6_mut(1, 0, 5).unwrap();
            for (j, col) in cols6.into_iter().enumerate() {
                for (i, slot) in col.iter_mut().enumerate() {
                    *slot = (j * 10 + i) as f64;
                }
            }
            let cols4 = sub.col_slices_4_mut(0, 2, 2).unwrap();
            cols4[0][0] = 100.0;
            cols4[3][1] = 200.0;
            sub.col_slice_mut(6, 5, 2)
                .unwrap()
                .copy_from_slice(&[77.0, 88.0]);
        }
        let check = MatRef::from_col_major_slice(&buf, 12, 8).unwrap();
        assert_eq!(check[(3, 1)], 0.0);
        assert_eq!(check[(7, 6)], 54.0);
        assert_eq!(check[(2, 3)], 100.0);
        assert_eq!(check[(3, 6)], 200.0);
        assert_eq!(check[(8, 6)], 77.0);
        assert_eq!(check[(9, 6)], 88.0);
        // Padding outside submatrix (rows 0..2, 10..12, cols 0 and 7) untouched.
        assert_eq!(check[(0, 1)], -1.0);
        assert_eq!(check[(11, 6)], -1.0);
        assert_eq!(check[(3, 0)], -1.0);
        assert_eq!(check[(3, 7)], -1.0);

        let mut rbuf = vec![-2.0_f64; 10 * 9];
        {
            let mut full = MatMut::from_row_major_slice_mut(&mut rbuf, 10, 9).unwrap();
            let mut sub = full.reborrow_mut().submatrix_mut(1, 2, 8, 6).unwrap();
            assert_eq!(sub.as_ref().try_strided_row_major().unwrap().1, 9);
            assert!(sub.as_ref().try_strided_col_major().is_none());

            let rows8 = sub.row_slices_8_mut(0, 1, 4).unwrap();
            for (i, row) in rows8.into_iter().enumerate() {
                for (j, slot) in row.iter_mut().enumerate() {
                    *slot = (i * 10 + j) as f64;
                }
            }
            let rows4 = sub.row_slices_4_mut(4, 0, 1).unwrap();
            rows4[3][0] = 333.0;
            sub.row_slice_mut(0, 5, 1).unwrap()[0] = 444.0;
        }
        let rcheck = MatRef::from_row_major_slice(&rbuf, 10, 9).unwrap();
        assert_eq!(rcheck[(1, 3)], 0.0);
        assert_eq!(rcheck[(8, 6)], 73.0);
        assert_eq!(rcheck[(8, 2)], 333.0);
        assert_eq!(rcheck[(1, 7)], 444.0);
        assert_eq!(rcheck[(0, 3)], -2.0);
        assert_eq!(rcheck[(9, 3)], -2.0);
        assert_eq!(rcheck[(1, 0)], -2.0);
        assert_eq!(rcheck[(1, 8)], -2.0);
    }

    #[test]
    #[should_panic(expected = "out of bounds")]
    fn submatrix_index_checks_logical_bounds_not_backing_slice() {
        let data = [1.0_f64; 16];
        let full = MatRef::from_col_major_slice(&data, 4, 4).unwrap();
        let sub = full.submatrix(0, 0, 2, 2).unwrap();
        // Offset 2*1 + 0*4 = 2 lies inside `sub.data` (len 6) but outside logical nrows=2.
        let _ = sub[(2, 0)];
    }

    #[test]
    fn to_owned_row_major_handles_packed_strided_blocked_empty_and_errors() {
        use crate::{Layout, Mat};

        // 1. Packed row-major view.
        let rbuf = [1.0_f64, 2.0, 3.0, 4.0, 5.0, 6.0];
        let rm_view = MatRef::from_row_major_slice(&rbuf, 2, 3).unwrap();
        let owned_rm = rm_view.to_owned_row_major();
        assert_eq!(owned_rm.layout(), Layout::RowMajor);
        assert_eq!(
            owned_rm.try_as_row_major_slice().unwrap().as_ptr().addr() % 64,
            0
        );
        assert_eq!(owned_rm.as_ref(), rm_view);
        assert_eq!(rm_view.try_to_owned_row_major().unwrap(), owned_rm);

        // 2. Strided row-major view (column-sliced submatrix).
        let big_rm = Mat::from_fn_row_major(5, 7, |i, j| (i * 100 + j) as f64);
        let sub_rm = big_rm.as_ref().submatrix(1, 2, 3, 4).unwrap();
        assert!(sub_rm.is_row_major());
        assert_eq!(sub_rm.try_as_row_major_slice(), None);
        let owned_sub_rm = sub_rm.try_to_owned_row_major().unwrap();
        assert_eq!(owned_sub_rm.layout(), Layout::RowMajor);
        assert_eq!(owned_sub_rm.as_ref(), sub_rm);

        // 3. Large column-major view (> 64x64 to cover 64x64 cache-blocked tiles & remainder).
        let (rows, cols) = if cfg!(miri) { (9, 11) } else { (70, 69) };
        let cm = Mat::from_fn(rows, cols, |i, j| (i * 1000 + j) as f64);
        let owned_from_cm = cm.as_ref().to_owned_row_major();
        assert_eq!(owned_from_cm.layout(), Layout::RowMajor);
        assert_eq!(
            owned_from_cm
                .try_as_row_major_slice()
                .unwrap()
                .as_ptr()
                .addr()
                % 64,
            0
        );
        assert_eq!(owned_from_cm.as_ref(), cm.as_ref());

        // 4. General strided and broadcast views + bit-exact -0.0 / NaN preservation.
        let nan_bits = 0x7ff8_0000_0000_0456_u64;
        let special = [-0.0_f64, f64::from_bits(nan_bits), 3.0, -4.0];
        let cm_sp = MatRef::from_col_major_slice(&special, 2, 2).unwrap();
        let rm_sp = cm_sp.to_owned_row_major();
        assert_eq!(rm_sp[(0, 0)].to_bits(), (-0.0_f64).to_bits());
        assert_eq!(rm_sp[(1, 0)].to_bits(), nan_bits);
        assert_eq!(rm_sp[(0, 1)].to_bits(), 3.0_f64.to_bits());
        assert_eq!(rm_sp[(1, 1)].to_bits(), (-4.0_f64).to_bits());

        let one = [9.5_f64];
        let bcast = MatRef::from_strided_slice(&one, 3, 4, 0, 0).unwrap();
        let owned_bcast = bcast.try_to_owned_row_major().unwrap();
        assert_eq!(owned_bcast.layout(), Layout::RowMajor);
        assert_eq!(owned_bcast.as_ref(), bcast);

        // 5. Empty views and fail-closed overflow / OOM on huge broadcast views.
        let empty = MatRef::<f64>::from_row_major_slice(&[], 0, 5).unwrap();
        let owned_empty = empty.try_to_owned_row_major().unwrap();
        assert_eq!(owned_empty.layout(), Layout::RowMajor);
        assert_eq!(owned_empty.shape(), (0, 5));

        let ovf_view = MatRef::from_strided_slice(&one, usize::MAX, 2, 0, 0).unwrap();
        assert!(matches!(
            ovf_view.try_to_owned_row_major(),
            Err(Error::InvalidInput { .. })
        ));
        let oom_view = MatRef::from_strided_slice(&one, usize::MAX, 1, 0, 0).unwrap();
        assert!(matches!(
            oom_view.try_to_owned_row_major(),
            Err(Error::AllocationFailed { .. })
        ));
    }

    #[test]
    fn to_owned_row_major_vec_handles_layouts_errors_and_zero_copy_into_vec() {
        use crate::{Layout, Mat};

        // 1. Packed row-major view -> O(1) zero-copy `into_vec()`.
        let rbuf = [1.0_f64, 2.0, 3.0, 4.0, 5.0, 6.0];
        let rm_view = MatRef::from_row_major_slice(&rbuf, 2, 3).unwrap();
        let owned_rm = rm_view.to_owned_row_major_vec();
        assert_eq!(owned_rm.layout(), Layout::RowMajor);
        assert!(owned_rm.as_ref().is_row_major());
        assert_eq!(owned_rm.as_ref(), rm_view);
        let rm_ptr = owned_rm.try_as_row_major_slice().unwrap().as_ptr();
        let rm_vec = owned_rm.into_vec();
        assert_eq!(rm_vec.as_ptr(), rm_ptr);
        assert_eq!(rm_vec, rbuf);

        let try_rm = rm_view.try_to_owned_row_major_vec().unwrap();
        let try_rm_ptr = try_rm.try_as_row_major_slice().unwrap().as_ptr();
        let try_rm_vec = try_rm.into_vec();
        assert_eq!(try_rm_vec.as_ptr(), try_rm_ptr);
        assert_eq!(try_rm_vec, rbuf);

        // 2. Strided row-major view (column-sliced submatrix).
        let big_rm = Mat::from_fn_row_major(5, 7, |i, j| (i * 100 + j) as f64);
        let sub_rm = big_rm.as_ref().submatrix(1, 2, 3, 4).unwrap();
        assert!(sub_rm.is_row_major());
        assert_eq!(sub_rm.try_as_row_major_slice(), None);
        for owned_sub in [
            sub_rm.to_owned_row_major_vec(),
            sub_rm.try_to_owned_row_major_vec().unwrap(),
        ] {
            assert_eq!(owned_sub.layout(), Layout::RowMajor);
            assert!(owned_sub.as_ref().is_row_major());
            assert_eq!(owned_sub.as_ref(), sub_rm);
            let sptr = owned_sub.try_as_row_major_slice().unwrap().as_ptr();
            let svec = owned_sub.into_vec();
            assert_eq!(svec.as_ptr(), sptr);
            assert_eq!(svec.len(), 12);
        }

        // 3. Large column-major view (> 64x64 to exercise cache-blocked tiles & remainder).
        let (rows, cols) = if cfg!(miri) { (9, 11) } else { (70, 69) };
        let cm = Mat::from_fn(rows, cols, |i, j| (i * 1000 + j) as f64);
        for owned_cm in [
            cm.as_ref().to_owned_row_major_vec(),
            cm.as_ref().try_to_owned_row_major_vec().unwrap(),
        ] {
            assert_eq!(owned_cm.layout(), Layout::RowMajor);
            assert!(owned_cm.as_ref().is_row_major());
            assert_eq!(owned_cm.as_ref(), cm.as_ref());
            let cptr = owned_cm.try_as_row_major_slice().unwrap().as_ptr();
            let cvec = owned_cm.into_vec();
            assert_eq!(cvec.as_ptr(), cptr);
            assert_eq!(cvec.len(), rows * cols);
        }

        // 4. Bit-exact -0.0 / NaN preservation and broadcast views.
        let nan_bits = 0x7ff8_0000_0000_0456_u64;
        let special = [-0.0_f64, f64::from_bits(nan_bits), 3.0, -4.0];
        let cm_sp = MatRef::from_col_major_slice(&special, 2, 2).unwrap();
        let rm_sp = cm_sp.to_owned_row_major_vec();
        assert_eq!(rm_sp[(0, 0)].to_bits(), (-0.0_f64).to_bits());
        assert_eq!(rm_sp[(1, 0)].to_bits(), nan_bits);
        assert_eq!(rm_sp[(0, 1)].to_bits(), 3.0_f64.to_bits());
        assert_eq!(rm_sp[(1, 1)].to_bits(), (-4.0_f64).to_bits());

        let one = [9.5_f64];
        let bcast = MatRef::from_strided_slice(&one, 3, 4, 0, 0).unwrap();
        let owned_bcast = bcast.try_to_owned_row_major_vec().unwrap();
        assert_eq!(owned_bcast.layout(), Layout::RowMajor);
        assert_eq!(owned_bcast.as_ref(), bcast);
        let bptr = owned_bcast.try_as_row_major_slice().unwrap().as_ptr();
        let bvec = owned_bcast.into_vec();
        assert_eq!(bvec.as_ptr(), bptr);
        assert_eq!(bvec, vec![9.5_f64; 12]);

        // 5. Empty views and fail-closed overflow / OOM on huge broadcast views.
        let empty = MatRef::<f64>::from_row_major_slice(&[], 0, 5).unwrap();
        let owned_empty = empty.try_to_owned_row_major_vec().unwrap();
        assert_eq!(owned_empty.layout(), Layout::RowMajor);
        assert!(owned_empty.as_ref().is_row_major());
        assert_eq!(owned_empty.shape(), (0, 5));
        assert!(owned_empty.try_as_row_major_slice().unwrap().is_empty());
        let evec = owned_empty.into_vec();
        assert!(evec.is_empty());
        assert_eq!(evec.capacity(), 0);

        let ovf_view = MatRef::from_strided_slice(&one, usize::MAX, 2, 0, 0).unwrap();
        assert!(matches!(
            ovf_view.try_to_owned_row_major_vec(),
            Err(Error::InvalidInput { .. })
        ));
        let oom_view = MatRef::from_strided_slice(&one, usize::MAX, 1, 0, 0).unwrap();
        assert!(matches!(
            oom_view.try_to_owned_row_major_vec(),
            Err(Error::AllocationFailed { .. })
        ));
    }

    #[test]
    fn try_strided_row_major_mut_handles_contiguous_strided_col_major_and_empty() {
        // 1. Contiguous row-major view.
        let mut rm_buf = [1.0_f32, 2.0, 3.0, 4.0, 5.0, 6.0];
        let mut rm = MatMut::from_row_major_slice_mut(&mut rm_buf, 2, 3).unwrap();
        {
            let (data, rs) = rm.try_strided_row_major_mut().unwrap();
            assert_eq!(rs, 3);
            assert_eq!(data.len(), 6);
            data[rs + 2] = 99.0;
        }
        assert_eq!(rm[(1, 2)], 99.0);

        // 2. Strided row-major view with L1d-padded row stride (`ncols = 8`, `row_stride = 9`).
        let sentinel = f32::from_bits(0xDEAD_BEEF);
        let mut padded = [sentinel; 3 * 9];
        let mut strided = MatMut::from_strided_slice_mut(&mut padded, 3, 8, 9, 1).unwrap();
        {
            let (data, rs) = strided.try_strided_row_major_mut().unwrap();
            assert_eq!(rs, 9);
            for r in 0..3 {
                for c in 0..8 {
                    data[r * rs + c] = (r * 10 + c) as f32;
                }
            }
        }
        assert_eq!(strided[(2, 7)], 27.0);
        for r in 0..3 {
            assert_eq!(padded[r * 9 + 8].to_bits(), sentinel.to_bits());
        }

        // 3. Non-degenerate column-major view returns `None`.
        let mut cm_buf = [0.0_f32; 6];
        let mut cm = MatMut::from_col_major_slice_mut(&mut cm_buf, 2, 3).unwrap();
        assert!(cm.try_strided_row_major_mut().is_none());

        // 4. Empty views return `Some((&mut [], 0))`.
        let mut empty_r = MatMut::<f32>::from_row_major_slice_mut(&mut [], 0, 4).unwrap();
        assert!(matches!(
            empty_r.try_strided_row_major_mut(),
            Some((s, 0)) if s.is_empty()
        ));
        let mut empty_c = MatMut::<f32>::from_col_major_slice_mut(&mut [], 4, 0).unwrap();
        assert!(matches!(
            empty_c.try_strided_row_major_mut(),
            Some((s, 0)) if s.is_empty()
        ));
    }
}
