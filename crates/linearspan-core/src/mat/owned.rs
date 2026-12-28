//! Dual-layout owned dense matrix ([`Mat`]) defaulting to 64-byte aligned column-major storage,
//! with zero-copy row-major/column-major `Vec<T>` interop and optional finite-validated `serde`.

use core::fmt;
use core::ops::{Index, IndexMut};

use crate::arena::AlignedVec;
use crate::error::{Error, Result};
use crate::layout::Layout;
use crate::mat::view::{MatMut, MatRef};
use crate::scalar::Float;
use crate::validate::check_slice_shape;

/// Backing storage for [`Mat`]: 64-byte aligned by default, or zero-copy owned `Vec<T>`.
enum MatStorage<T: Float> {
    Aligned(AlignedVec<T, 64>),
    Vec(Vec<T>),
}

impl<T: Float> MatStorage<T> {
    #[inline]
    fn as_slice(&self) -> &[T] {
        match self {
            Self::Aligned(v) => v.as_slice(),
            Self::Vec(v) => v.as_slice(),
        }
    }

    #[inline]
    fn as_mut_slice(&mut self) -> &mut [T] {
        match self {
            Self::Aligned(v) => v.as_mut_slice(),
            Self::Vec(v) => v.as_mut_slice(),
        }
    }
}

impl<T: Float> Clone for MatStorage<T> {
    fn clone(&self) -> Self {
        match self {
            Self::Aligned(v) => match v.try_clone() {
                Ok(cloned) => Self::Aligned(cloned),
                Err(_) => Self::Vec(v.as_slice().to_vec()),
            },
            Self::Vec(v) => Self::Vec(v.clone()),
        }
    }
}

/// Owned dense matrix supporting both [`Layout::ColMajor`] (default, 64-byte aligned) and
/// [`Layout::RowMajor`] storage with zero-copy `Vec<T>` constructors and views.
pub struct Mat<T: Float> {
    storage: MatStorage<T>,
    nrows: usize,
    ncols: usize,
    layout: Layout,
}

impl<T: Float> Mat<T> {
    fn alloc_zeroed_storage(nrows: usize, ncols: usize) -> MatStorage<T> {
        assert!(
            nrows.checked_mul(ncols).is_some(),
            "matrix dimensions ({nrows} x {ncols}) overflow usize"
        );
        let len = nrows * ncols;
        match AlignedVec::<T, 64>::try_zeroed(len) {
            Ok(buf) => MatStorage::Aligned(buf),
            Err(_) => MatStorage::Vec(vec![T::ZERO; len]),
        }
    }

    fn try_alloc_zeroed_storage(nrows: usize, ncols: usize) -> Result<MatStorage<T>> {
        let len = nrows
            .checked_mul(ncols)
            .ok_or_else(|| Error::InvalidInput {
                detail: format!("matrix dimensions ({nrows} x {ncols}) overflow usize"),
            })?;
        let buf = AlignedVec::<T, 64>::try_zeroed(len)?;
        Ok(MatStorage::Aligned(buf))
    }

    /// Allocates a 64-byte aligned zero-initialized column-major `nrows x ncols` matrix.
    ///
    /// # Panics
    ///
    /// Panics if `nrows * ncols` overflows `usize` or if memory allocation fails.
    /// Use [`Self::try_zeros`] for fallible allocation.
    #[must_use]
    pub fn zeros(nrows: usize, ncols: usize) -> Self {
        Self {
            storage: Self::alloc_zeroed_storage(nrows, ncols),
            nrows,
            ncols,
            layout: Layout::ColMajor,
        }
    }

    /// Fallibly allocates a 64-byte aligned zero-initialized column-major `nrows x ncols` matrix.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidInput`] if `nrows * ncols` overflows `usize`, or
    /// [`Error::AllocationFailed`] if heap allocation fails.
    pub fn try_zeros(nrows: usize, ncols: usize) -> Result<Self> {
        Ok(Self {
            storage: Self::try_alloc_zeroed_storage(nrows, ncols)?,
            nrows,
            ncols,
            layout: Layout::ColMajor,
        })
    }

    /// Allocates a 64-byte aligned zero-initialized row-major `nrows x ncols` matrix.
    ///
    /// # Panics
    ///
    /// Panics if `nrows * ncols` overflows `usize` or if memory allocation fails.
    /// Use [`Self::try_zeros_row_major`] for fallible allocation.
    #[must_use]
    pub fn zeros_row_major(nrows: usize, ncols: usize) -> Self {
        Self {
            storage: Self::alloc_zeroed_storage(nrows, ncols),
            nrows,
            ncols,
            layout: Layout::RowMajor,
        }
    }

    /// Fallibly allocates a 64-byte aligned zero-initialized row-major `nrows x ncols` matrix.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidInput`] if `nrows * ncols` overflows `usize`, or
    /// [`Error::AllocationFailed`] if heap allocation fails.
    pub fn try_zeros_row_major(nrows: usize, ncols: usize) -> Result<Self> {
        Ok(Self {
            storage: Self::try_alloc_zeroed_storage(nrows, ncols)?,
            nrows,
            ncols,
            layout: Layout::RowMajor,
        })
    }

    /// Fallibly allocates a 64-byte aligned row-major `nrows x ncols` matrix filled with `val`.
    ///
    /// Uses OS zero-page allocation when `val` is exact positive zero (`+0.0`), and performs a
    /// single aligned allocation and fill otherwise (preserving `-0.0` and any `NaN` payload).
    ///
    /// Because this constructor allocates a 64-byte aligned [`AlignedVec`], calling
    /// [`Self::into_vec`] afterward performs an $O(mn)$ copy. Use
    /// [`Self::try_from_elem_row_major_vec`] when you need $O(1)$ zero-copy ownership transfer
    /// via [`Self::into_vec`].
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidInput`] if `nrows * ncols` overflows `usize`, or
    /// [`Error::AllocationFailed`] if the byte size exceeds allocator limits or allocation fails.
    pub fn try_from_elem_row_major(nrows: usize, ncols: usize, val: T) -> Result<Self> {
        let len = nrows
            .checked_mul(ncols)
            .ok_or_else(|| Error::InvalidInput {
                detail: format!("matrix dimensions ({nrows} x {ncols}) overflow usize"),
            })?;
        let buf = if val.to_f64().to_bits() == 0 {
            AlignedVec::<T, 64>::try_zeroed(len)?
        } else {
            let mut buf = AlignedVec::<T, 64>::try_with_capacity(len)?;
            buf.try_resize(len, val)?;
            buf
        };
        Ok(Self {
            storage: MatStorage::Aligned(buf),
            nrows,
            ncols,
            layout: Layout::RowMajor,
        })
    }

    /// Fallibly allocates a `Vec`-backed row-major `nrows x ncols` matrix filled with `value`.
    ///
    /// Preserves exact bit patterns (including `-0.0` and `NaN` payloads) and enables $O(1)$
    /// zero-copy ownership transfer via [`Self::into_vec`]. Use [`Self::try_from_elem_row_major`]
    /// instead when 64-byte SIMD alignment is required.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidInput`] if `nrows * ncols` overflows `usize`, or
    /// [`Error::AllocationFailed`] if the byte size exceeds allocator limits or allocation fails.
    pub fn try_from_elem_row_major_vec(nrows: usize, ncols: usize, value: T) -> Result<Self> {
        let len = nrows
            .checked_mul(ncols)
            .ok_or_else(|| Error::InvalidInput {
                detail: format!("matrix dimensions ({nrows} x {ncols}) overflow usize"),
            })?;
        let mut buf = Vec::new();
        buf.try_reserve_exact(len)
            .map_err(|_| Error::AllocationFailed {
                bytes: len.saturating_mul(core::mem::size_of::<T>()),
                align: core::mem::align_of::<T>(),
            })?;
        buf.resize(len, value);
        Ok(Self {
            storage: MatStorage::Vec(buf),
            nrows,
            ncols,
            layout: Layout::RowMajor,
        })
    }

    /// Build a 64-byte aligned column-major matrix with independent entries.
    ///
    /// On success, `f(row, col)` runs exactly once per entry, in unspecified
    /// order. A panic in `f` propagates to the caller. Pass a [`crate::Par`]
    /// policy or the token supplied by [`crate::Par::with_batch`].
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidInput`] on shape overflow or
    /// [`Error::AllocationFailed`] if the allocation fails.
    ///
    /// # Examples
    ///
    /// ```
    /// use linearspan_core::{Mat, Par};
    /// let a = Mat::try_from_fn_with_par(2, 3, Par::Auto, |i, j| (10 * i + j) as f64)?;
    /// assert_eq!(a[(1, 2)], 12.0);
    /// # Ok::<(), linearspan_core::Error>(())
    /// ```
    pub fn try_from_fn_with_par<'exec>(
        nrows: usize,
        ncols: usize,
        par: impl Into<crate::Execution<'exec>>,
        f: impl Fn(usize, usize) -> T + Sync,
    ) -> Result<Self> {
        Ok(Self {
            storage: MatStorage::Aligned(AlignedVec::try_init_columns(
                nrows,
                ncols,
                par.into(),
                f,
            )?),
            nrows,
            ncols,
            layout: Layout::ColMajor,
        })
    }

    /// Creates a 64-byte aligned column-major `nrows x ncols` matrix populated by `f(i, j)`.
    ///
    /// # Panics
    ///
    /// Panics if `nrows * ncols` overflows `usize` or if memory allocation fails.
    /// Use [`Self::try_from_fn_with_par`] for fallible allocation.
    #[must_use]
    pub fn from_fn(nrows: usize, ncols: usize, mut f: impl FnMut(usize, usize) -> T) -> Self {
        let mut out = Self::zeros(nrows, ncols);
        let data = out.storage.as_mut_slice();
        for j in 0..ncols {
            let col_base = j * nrows;
            for i in 0..nrows {
                data[col_base + i] = f(i, j);
            }
        }
        out
    }

    /// Creates a 64-byte aligned row-major `nrows x ncols` matrix populated by `f(i, j)`.
    ///
    /// # Panics
    ///
    /// Panics if `nrows * ncols` overflows `usize` or if memory allocation fails.
    #[must_use]
    pub fn from_fn_row_major(
        nrows: usize,
        ncols: usize,
        mut f: impl FnMut(usize, usize) -> T,
    ) -> Self {
        let mut out = Self::zeros_row_major(nrows, ncols);
        let data = out.storage.as_mut_slice();
        for i in 0..nrows {
            let row_base = i * ncols;
            for j in 0..ncols {
                data[row_base + j] = f(i, j);
            }
        }
        out
    }

    /// Creates a 64-byte aligned column-major `nrows x ncols` identity matrix (`1.0` on diagonal,
    /// `0.0` elsewhere).
    ///
    /// # Panics
    ///
    /// Panics if `nrows * ncols` overflows `usize` or if memory allocation fails.
    #[must_use]
    pub fn identity(nrows: usize, ncols: usize) -> Self {
        let mut out = Self::zeros(nrows, ncols);
        let k = nrows.min(ncols);
        for i in 0..k {
            out[(i, i)] = T::ONE;
        }
        out
    }

    /// Copies a column-major slice into a 64-byte aligned column-major `Mat<T>`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidInput`] on `nrows * ncols` overflow,
    /// [`Error::DimensionMismatch`] if `data.len() != nrows * ncols`, or
    /// [`Error::AllocationFailed`] on allocation failure.
    pub fn from_col_major_slice(data: &[T], nrows: usize, ncols: usize) -> Result<Self> {
        check_slice_shape(data.len(), nrows, ncols)?;
        let mut out = Self::try_zeros(nrows, ncols)?;
        out.storage.as_mut_slice().copy_from_slice(data);
        Ok(out)
    }

    /// Copies a row-major slice into a 64-byte aligned row-major `Mat<T>`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidInput`] on `nrows * ncols` overflow,
    /// [`Error::DimensionMismatch`] if `data.len() != nrows * ncols`, or
    /// [`Error::AllocationFailed`] on allocation failure.
    pub fn from_row_major_slice(data: &[T], nrows: usize, ncols: usize) -> Result<Self> {
        check_slice_shape(data.len(), nrows, ncols)?;
        let mut out = Self::try_zeros_row_major(nrows, ncols)?;
        out.storage.as_mut_slice().copy_from_slice(data);
        Ok(out)
    }

    /// Takes ownership of a column-major `Vec<T>` in $O(1)$ with zero copying.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidInput`] on `nrows * ncols` overflow or
    /// [`Error::DimensionMismatch`] if `data.len() != nrows * ncols`.
    pub fn from_col_major_vec(data: Vec<T>, nrows: usize, ncols: usize) -> Result<Self> {
        check_slice_shape(data.len(), nrows, ncols)?;
        Ok(Self {
            storage: MatStorage::Vec(data),
            nrows,
            ncols,
            layout: Layout::ColMajor,
        })
    }

    /// Takes ownership of a row-major `Vec<T>` in $O(1)$ with zero copying.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidInput`] on `nrows * ncols` overflow or
    /// [`Error::DimensionMismatch`] if `data.len() != nrows * ncols`.
    pub fn from_row_major_vec(data: Vec<T>, nrows: usize, ncols: usize) -> Result<Self> {
        check_slice_shape(data.len(), nrows, ncols)?;
        Ok(Self {
            storage: MatStorage::Vec(data),
            nrows,
            ncols,
            layout: Layout::RowMajor,
        })
    }

    /// Consumes this matrix and returns its flat backing buffer in its current [`Self::layout`].
    ///
    /// Performs zero copies in $O(1)$ when the matrix was constructed via
    /// [`Self::from_col_major_vec`], [`Self::from_row_major_vec`],
    /// [`Self::try_from_elem_row_major_vec`], [`MatRef::to_owned_row_major_vec`], or
    /// [`MatRef::try_to_owned_row_major_vec`], and copies in $O(mn)$ when backed by a 64-byte
    /// aligned [`AlignedVec`].
    #[inline]
    #[must_use]
    pub fn into_vec(self) -> Vec<T> {
        match self.storage {
            MatStorage::Aligned(v) => v.as_slice().to_vec(),
            MatStorage::Vec(v) => v,
        }
    }

    /// Returns the physical contiguous storage layout of this matrix.
    #[inline]
    #[must_use]
    pub const fn layout(&self) -> Layout {
        self.layout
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

    /// Returns `true` if `nrows == 0 || ncols == 0`.
    #[inline]
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.nrows == 0 || self.ncols == 0
    }

    /// Borrows this matrix as a zero-copy strided [`MatRef`].
    #[inline]
    #[must_use]
    pub fn as_ref(&self) -> MatRef<'_, T> {
        let (rs, cs) = match self.layout {
            Layout::ColMajor => (1, self.nrows),
            Layout::RowMajor => (self.ncols, 1),
        };
        MatRef::from_raw_parts_safe(self.storage.as_slice(), self.nrows, self.ncols, rs, cs)
    }

    /// Borrows this matrix mutably as a zero-copy strided [`MatMut`].
    #[inline]
    #[must_use]
    pub fn as_mut(&mut self) -> MatMut<'_, T> {
        let (rs, cs) = match self.layout {
            Layout::ColMajor => (1, self.nrows),
            Layout::RowMajor => (self.ncols, 1),
        };
        MatMut::from_raw_parts_safe_mut(self.storage.as_mut_slice(), self.nrows, self.ncols, rs, cs)
    }

    /// Returns a contiguous flat column-major slice if this matrix is logically packed in
    /// column-major order (always `Some` for [`Layout::ColMajor`] or 1D/empty matrices).
    #[inline]
    #[must_use]
    pub fn try_as_col_major_slice(&self) -> Option<&[T]> {
        self.as_ref().try_as_col_major_slice()
    }

    /// Returns a contiguous mutable column-major slice if logically packed in column-major order.
    #[inline]
    #[must_use]
    pub fn try_as_col_major_slice_mut(&mut self) -> Option<&mut [T]> {
        if self.is_empty() || self.layout == Layout::ColMajor || self.nrows == 1 || self.ncols == 1
        {
            Some(self.storage.as_mut_slice())
        } else {
            None
        }
    }

    /// Returns a contiguous flat row-major slice if this matrix is logically packed in
    /// row-major order (always `Some` for [`Layout::RowMajor`] or 1D/empty matrices).
    #[inline]
    #[must_use]
    pub fn try_as_row_major_slice(&self) -> Option<&[T]> {
        self.as_ref().try_as_row_major_slice()
    }

    /// Returns a contiguous mutable row-major slice if logically packed in row-major order.
    #[inline]
    #[must_use]
    pub fn try_as_row_major_slice_mut(&mut self) -> Option<&mut [T]> {
        if self.is_empty() || self.layout == Layout::RowMajor || self.nrows == 1 || self.ncols == 1
        {
            Some(self.storage.as_mut_slice())
        } else {
            None
        }
    }

    /// Returns a 64-byte aligned column-major copy of this matrix.
    #[must_use]
    pub fn to_col_major(&self) -> Self {
        let mut out = Self::zeros(self.nrows, self.ncols);
        if self.is_empty() {
            return out;
        }
        if let Some(src) = self.try_as_col_major_slice() {
            out.storage.as_mut_slice().copy_from_slice(src);
            return out;
        }
        let src = self.storage.as_slice();
        let dst = out.storage.as_mut_slice();
        for i in 0..self.nrows {
            let row_base = i * self.ncols;
            for j in 0..self.ncols {
                dst[j * self.nrows + i] = src[row_base + j];
            }
        }
        out
    }

    /// Returns a 64-byte aligned row-major copy of this matrix.
    #[must_use]
    pub fn to_row_major(&self) -> Self {
        let mut out = Self::zeros_row_major(self.nrows, self.ncols);
        if self.is_empty() {
            return out;
        }
        if let Some(src) = self.try_as_row_major_slice() {
            out.storage.as_mut_slice().copy_from_slice(src);
            return out;
        }
        let src = self.storage.as_slice();
        let dst = out.storage.as_mut_slice();
        for j in 0..self.ncols {
            let col_base = j * self.nrows;
            for i in 0..self.nrows {
                dst[i * self.ncols + j] = src[col_base + i];
            }
        }
        out
    }

    /// Returns the element at `(row, col)`, or `None` if out of bounds.
    #[inline]
    #[must_use]
    pub fn get(&self, row: usize, col: usize) -> Option<T> {
        if row >= self.nrows || col >= self.ncols {
            return None;
        }
        let idx = self.linear_index(row, col);
        self.storage.as_slice().get(idx).copied()
    }

    /// Returns a mutable reference to the element at `(row, col)`, or `None` if out of bounds.
    #[inline]
    #[must_use]
    pub fn get_mut(&mut self, row: usize, col: usize) -> Option<&mut T> {
        if row >= self.nrows || col >= self.ncols {
            return None;
        }
        let idx = self.linear_index(row, col);
        self.storage.as_mut_slice().get_mut(idx)
    }

    #[inline]
    const fn linear_index(&self, row: usize, col: usize) -> usize {
        match self.layout {
            Layout::ColMajor => col * self.nrows + row,
            Layout::RowMajor => row * self.ncols + col,
        }
    }
}

/// Copies an arbitrary strided [`MatRef`] into a packed row-major destination slice of length
/// `src.nrows() * src.ncols()`.
pub(super) fn copy_view_to_row_major_slice<T: Float>(src: MatRef<'_, T>, dst: &mut [T]) {
    let nrows = src.nrows();
    let ncols = src.ncols();
    if nrows == 0 || ncols == 0 {
        return;
    }
    if let Some(packed) = src.try_as_row_major_slice() {
        dst.copy_from_slice(packed);
        return;
    }
    if let Some((data, row_stride)) = src.try_strided_row_major() {
        for i in 0..nrows {
            let src_row = &data[i * row_stride..i * row_stride + ncols];
            let dst_row = &mut dst[i * ncols..(i + 1) * ncols];
            dst_row.copy_from_slice(src_row);
        }
        return;
    }
    const TILE: usize = 64;
    let mut i0 = 0;
    while i0 < nrows {
        let i_end = (i0 + TILE).min(nrows);
        let mut j0 = 0;
        while j0 < ncols {
            let j_end = (j0 + TILE).min(ncols);
            for i in i0..i_end {
                let dst_row = &mut dst[i * ncols + j0..i * ncols + j_end];
                for (dj, slot) in dst_row.iter_mut().enumerate() {
                    *slot = src[(i, j0 + dj)];
                }
            }
            j0 = j_end;
        }
        i0 = i_end;
    }
}

/// Fallibly copies an arbitrary strided [`MatRef`] into a `Vec`-backed row-major [`Mat<T>`].
pub(super) fn try_copy_view_to_row_major_vec<T: Float>(src: MatRef<'_, T>) -> Result<Mat<T>> {
    let nrows = src.nrows();
    let ncols = src.ncols();
    let len = nrows
        .checked_mul(ncols)
        .ok_or_else(|| Error::InvalidInput {
            detail: format!("matrix dimensions ({nrows} x {ncols}) overflow usize"),
        })?;
    let mut buf = Vec::new();
    buf.try_reserve_exact(len)
        .map_err(|_| Error::AllocationFailed {
            bytes: len.saturating_mul(core::mem::size_of::<T>()),
            align: core::mem::align_of::<T>(),
        })?;
    if len > 0 {
        if let Some(packed) = src.try_as_row_major_slice() {
            buf.extend_from_slice(packed);
        } else if let Some((data, row_stride)) = src.try_strided_row_major() {
            for i in 0..nrows {
                buf.extend_from_slice(&data[i * row_stride..i * row_stride + ncols]);
            }
        } else {
            buf.resize(len, T::ZERO);
            copy_view_to_row_major_slice(src, &mut buf);
        }
    }
    Ok(Mat {
        storage: MatStorage::Vec(buf),
        nrows,
        ncols,
        layout: Layout::RowMajor,
    })
}

/// Copies an arbitrary strided [`MatRef`] into a `Vec`-backed row-major [`Mat<T>`].
pub(super) fn copy_view_to_row_major_vec<T: Float>(src: MatRef<'_, T>) -> Mat<T> {
    let nrows = src.nrows();
    let ncols = src.ncols();
    assert!(
        nrows.checked_mul(ncols).is_some(),
        "matrix dimensions ({nrows} x {ncols}) overflow usize"
    );
    let len = nrows * ncols;
    let buf = if len == 0 {
        Vec::new()
    } else if let Some(packed) = src.try_as_row_major_slice() {
        packed.to_vec()
    } else if let Some((data, row_stride)) = src.try_strided_row_major() {
        let mut buf = Vec::with_capacity(len);
        for i in 0..nrows {
            buf.extend_from_slice(&data[i * row_stride..i * row_stride + ncols]);
        }
        buf
    } else {
        let mut buf = vec![T::ZERO; len];
        copy_view_to_row_major_slice(src, &mut buf);
        buf
    };
    Mat {
        storage: MatStorage::Vec(buf),
        nrows,
        ncols,
        layout: Layout::RowMajor,
    }
}

impl<T: Float> Clone for Mat<T> {
    #[inline]
    fn clone(&self) -> Self {
        Self {
            storage: self.storage.clone(),
            nrows: self.nrows,
            ncols: self.ncols,
            layout: self.layout,
        }
    }
}

impl<T: Float> Default for Mat<T> {
    #[inline]
    fn default() -> Self {
        Self::zeros(0, 0)
    }
}

impl<T: Float> PartialEq for Mat<T> {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.as_ref() == other.as_ref()
    }
}

impl<T: Float> fmt::Debug for Mat<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Mat")
            .field("nrows", &self.nrows)
            .field("ncols", &self.ncols)
            .field("layout", &self.layout)
            .finish()
    }
}

impl<T: Float> Index<(usize, usize)> for Mat<T> {
    type Output = T;

    #[inline]
    fn index(&self, (row, col): (usize, usize)) -> &Self::Output {
        assert!(
            row < self.nrows && col < self.ncols,
            "matrix index ({row}, {col}) out of bounds for {}x{} matrix",
            self.nrows,
            self.ncols
        );
        let idx = self.linear_index(row, col);
        &self.storage.as_slice()[idx]
    }
}

impl<T: Float> IndexMut<(usize, usize)> for Mat<T> {
    #[inline]
    fn index_mut(&mut self, (row, col): (usize, usize)) -> &mut Self::Output {
        assert!(
            row < self.nrows && col < self.ncols,
            "matrix index ({row}, {col}) out of bounds for {}x{} matrix",
            self.nrows,
            self.ncols
        );
        let idx = self.linear_index(row, col);
        &mut self.storage.as_mut_slice()[idx]
    }
}

#[cfg(feature = "serde")]
mod serde_impl {
    use serde::{Deserialize, Deserializer, Serialize, Serializer};

    use super::Mat;
    use crate::mat::MatRef;
    use crate::validate::{
        check_slice_shape, validate_finite_mat_named, validate_finite_slice_named,
    };

    /// Canonical finite-validated row-major wire format `(nrows, ncols, row_major_data)` for
    /// [`Mat<f64>`], matching downstream statistical model serialization contracts.
    impl Serialize for Mat<f64> {
        fn serialize<S>(&self, serializer: S) -> core::result::Result<S::Ok, S::Error>
        where
            S: Serializer,
        {
            validate_finite_mat_named("mat", self.as_ref()).map_err(serde::ser::Error::custom)?;
            let row_data: Vec<f64> = if let Some(row_slice) = self.try_as_row_major_slice() {
                row_slice.to_vec()
            } else {
                let mut out = Vec::with_capacity(self.nrows.saturating_mul(self.ncols));
                let view = self.as_ref();
                for i in 0..self.nrows {
                    for j in 0..self.ncols {
                        out.push(view[(i, j)]);
                    }
                }
                out
            };
            (self.nrows, self.ncols, row_data).serialize(serializer)
        }
    }

    /// Finite- and shape-validated deserializer for [`Mat<f64>`] producing a 64-byte aligned
    /// column-major matrix from the canonical `(nrows, ncols, row_major_data)` tuple.
    impl<'de> Deserialize<'de> for Mat<f64> {
        fn deserialize<D>(deserializer: D) -> core::result::Result<Self, D::Error>
        where
            D: Deserializer<'de>,
        {
            let (nrows, ncols, data) = <(usize, usize, Vec<f64>)>::deserialize(deserializer)?;
            check_slice_shape(data.len(), nrows, ncols).map_err(serde::de::Error::custom)?;
            validate_finite_slice_named("data", &data).map_err(serde::de::Error::custom)?;
            let row_view = MatRef::from_row_major_slice(&data, nrows, ncols)
                .map_err(serde::de::Error::custom)?;
            Ok(row_view.to_owned_mat())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::Mat;
    use crate::{Error, Layout};

    fn assert_send_sync<T: Send + Sync>() {}

    #[test]
    fn aligned_constructor_covers_each_entry_once_and_handles_empty_shapes() {
        use crate::Par;
        use std::sync::atomic::{AtomicUsize, Ordering};

        for par in [Par::Seq, Par::Threads(3), Par::Threads(usize::MAX)] {
            let calls = AtomicUsize::new(0);
            let a = Mat::try_from_fn_with_par(11, 17, par, |i, j| {
                calls.fetch_add(1, Ordering::Relaxed);
                (i + j * 11) as f64
            })
            .unwrap();
            assert_eq!(calls.into_inner(), 11 * 17);
            let data = a.try_as_col_major_slice().unwrap();
            assert!(data.as_ptr().addr().is_multiple_of(64));
            for (i, &x) in data.iter().enumerate() {
                assert_eq!(x, i as f64);
            }
            par.with_batch(|batch| {
                let b = Mat::try_from_fn_with_par(11, 17, batch, |i, j| a[(i, j)]).unwrap();
                assert_eq!(b.try_as_col_major_slice(), Some(data));
            });
            for (m, n) in [(usize::MAX, 0), (0, usize::MAX)] {
                let empty =
                    Mat::<f32>::try_from_fn_with_par(m, n, par, |_, _| unreachable!()).unwrap();
                assert_eq!(empty.shape(), (m, n));
            }
        }
        assert!(matches!(
            Mat::<f64>::try_from_fn_with_par(usize::MAX, 2, Par::Seq, |_, _| unreachable!()),
            Err(Error::InvalidInput { .. })
        ));
        assert!(matches!(
            Mat::<f64>::try_from_fn_with_par(usize::MAX, 1, Par::Seq, |_, _| unreachable!()),
            Err(Error::AllocationFailed { .. })
        ));
    }

    #[test]
    fn aligned_constructor_propagates_initializer_unwind() {
        for par in [crate::Par::Seq, crate::Par::Threads(3)] {
            let result = std::panic::catch_unwind(|| {
                Mat::try_from_fn_with_par(11, 17, par, |i, j| {
                    assert_ne!((i, j), (1, 6));
                    1.0_f32
                })
            });
            assert!(result.is_err());
        }
    }

    #[test]
    fn dual_layout_mat_alignment_zero_copy_and_conversions() {
        assert_send_sync::<Mat<f64>>();
        assert_send_sync::<Mat<f32>>();

        let cm = Mat::<f64>::zeros(5, 4);
        assert_eq!(cm.layout(), Layout::ColMajor);
        assert_eq!(cm.shape(), (5, 4));
        assert_eq!(
            cm.try_as_col_major_slice().unwrap().as_ptr() as usize % 64,
            0
        );
        assert_eq!(cm.try_as_row_major_slice(), None);

        let rm = Mat::<f64>::zeros_row_major(5, 4);
        assert_eq!(rm.layout(), Layout::RowMajor);
        assert_eq!(
            rm.try_as_row_major_slice().unwrap().as_ptr() as usize % 64,
            0
        );
        assert_eq!(rm.try_as_col_major_slice(), None);
        assert_eq!(cm, rm);

        let id = Mat::<f64>::identity(3, 4);
        assert_eq!(id[(0, 0)], 1.0);
        assert_eq!(id[(1, 1)], 1.0);
        assert_eq!(id[(2, 2)], 1.0);
        assert_eq!(id[(0, 3)], 0.0);

        let a_cm = Mat::from_fn(2, 3, |i, j| (i * 10 + j) as f64);
        let a_rm = Mat::from_fn_row_major(2, 3, |i, j| (i * 10 + j) as f64);
        assert_eq!(a_cm, a_rm);
        assert_eq!(a_cm.to_row_major(), a_rm);
        assert_eq!(a_cm.to_row_major().layout(), Layout::RowMajor);
        assert_eq!(a_rm.to_col_major(), a_cm);
        assert_eq!(a_rm.to_col_major().layout(), Layout::ColMajor);

        // Zero-copy Vec roundtrips preserve allocation pointer.
        let rvec = vec![1.0_f64, 2.0, 3.0, 4.0, 5.0, 6.0];
        let rptr = rvec.as_ptr();
        let mat_r = Mat::from_row_major_vec(rvec, 2, 3).unwrap();
        assert_eq!(mat_r.try_as_row_major_slice().unwrap().as_ptr(), rptr);
        assert_eq!(mat_r[(1, 2)], 6.0);
        let rback = mat_r.into_vec();
        assert_eq!(rback.as_ptr(), rptr);

        let cvec = vec![1.0_f64, 4.0, 2.0, 5.0, 3.0, 6.0];
        let cptr = cvec.as_ptr();
        let mat_c = Mat::from_col_major_vec(cvec, 2, 3).unwrap();
        assert_eq!(mat_c.try_as_col_major_slice().unwrap().as_ptr(), cptr);
        assert_eq!(mat_c[(1, 2)], 6.0);
        let cback = mat_c.into_vec();
        assert_eq!(cback.as_ptr(), cptr);

        // Overflow and shape mismatch fail closed.
        assert!(matches!(
            Mat::<f64>::try_zeros(usize::MAX, 2),
            Err(Error::InvalidInput { .. })
        ));
        assert!(matches!(
            Mat::from_col_major_slice(&[1.0_f64, 2.0], 2, 2),
            Err(Error::DimensionMismatch {
                expected: 4,
                actual: 2,
                ..
            })
        ));
    }

    #[test]
    #[should_panic(expected = "overflow usize")]
    fn zeros_panics_cleanly_on_dimension_overflow() {
        let _ = Mat::<f64>::zeros(usize::MAX, 2);
    }

    #[test]
    #[should_panic(expected = "overflow usize")]
    fn zeros_row_major_panics_cleanly_on_dimension_overflow() {
        let _ = Mat::<f64>::zeros_row_major(usize::MAX, 2);
    }

    #[test]
    fn try_from_elem_row_major_handles_alignment_signed_zero_nan_and_errors() {
        // Exact +0.0 fast path (f64 and f32).
        let z64 = Mat::<f64>::try_from_elem_row_major(4, 5, 0.0).unwrap();
        assert_eq!(z64.layout(), Layout::RowMajor);
        assert_eq!(z64.shape(), (4, 5));
        let zs64 = z64.try_as_row_major_slice().unwrap();
        assert_eq!(zs64.as_ptr().addr() % 64, 0);
        assert!(zs64.iter().all(|v| v.to_bits() == 0));

        let z32 = Mat::<f32>::try_from_elem_row_major(3, 4, 0.0).unwrap();
        assert_eq!(z32.layout(), Layout::RowMajor);
        assert_eq!(
            z32.try_as_row_major_slice().unwrap().as_ptr().addr() % 64,
            0
        );
        assert!(
            z32.try_as_row_major_slice()
                .unwrap()
                .iter()
                .all(|v| v.to_bits() == 0)
        );

        // Negative zero must preserve sign bit (must not take the zero-page path).
        let nz64 = Mat::<f64>::try_from_elem_row_major(3, 5, -0.0).unwrap();
        assert_eq!(nz64.layout(), Layout::RowMajor);
        assert!(
            nz64.try_as_row_major_slice()
                .unwrap()
                .iter()
                .all(|v| v.to_bits() == (-0.0_f64).to_bits())
        );

        let nz32 = Mat::<f32>::try_from_elem_row_major(2, 3, -0.0).unwrap();
        assert!(
            nz32.try_as_row_major_slice()
                .unwrap()
                .iter()
                .all(|v| v.to_bits() == (-0.0_f32).to_bits())
        );

        // Nonzero and custom NaN bit patterns preserved bit-for-bit.
        let filled = Mat::<f64>::try_from_elem_row_major(5, 3, 3.25).unwrap();
        assert_eq!(filled.layout(), Layout::RowMajor);
        assert_eq!(
            filled.try_as_row_major_slice().unwrap().as_ptr().addr() % 64,
            0
        );
        assert!(
            filled
                .try_as_row_major_slice()
                .unwrap()
                .iter()
                .all(|&v| v == 3.25)
        );

        let payload = f64::from_bits(0x7ff8_0000_0000_0123);
        let nans = Mat::<f64>::try_from_elem_row_major(2, 2, payload).unwrap();
        assert!(
            nans.try_as_row_major_slice()
                .unwrap()
                .iter()
                .all(|v| v.to_bits() == payload.to_bits())
        );

        // Empty shapes succeed with zero allocations.
        for (m, n) in [(0, 0), (0, usize::MAX), (usize::MAX, 0)] {
            let empty = Mat::<f64>::try_from_elem_row_major(m, n, 7.0).unwrap();
            assert_eq!(empty.layout(), Layout::RowMajor);
            assert_eq!(empty.shape(), (m, n));
            assert!(empty.is_empty());
        }

        // Dimension overflow and excessive allocation fail closed.
        assert!(matches!(
            Mat::<f64>::try_from_elem_row_major(usize::MAX, 2, 1.0),
            Err(Error::InvalidInput { .. })
        ));
        assert!(matches!(
            Mat::<f64>::try_from_elem_row_major(usize::MAX, 1, 1.0),
            Err(Error::AllocationFailed { .. })
        ));
        assert!(matches!(
            Mat::<f64>::try_from_elem_row_major(usize::MAX, 1, 0.0),
            Err(Error::AllocationFailed { .. })
        ));
    }

    #[test]
    fn try_from_elem_row_major_vec_preserves_contents_errors_and_zero_copy_into_vec() {
        // Exact contents, layout, and O(1) zero-copy pointer preservation for f64 and f32.
        let mat64 = Mat::<f64>::try_from_elem_row_major_vec(4, 5, 3.25).unwrap();
        assert_eq!(mat64.layout(), Layout::RowMajor);
        assert!(mat64.as_ref().is_row_major());
        assert_eq!(mat64.shape(), (4, 5));
        let slice64 = mat64.try_as_row_major_slice().unwrap();
        assert_eq!(slice64.len(), 20);
        assert!(slice64.iter().all(|&v| v == 3.25));
        let ptr64 = slice64.as_ptr();
        let vec64 = mat64.into_vec();
        assert_eq!(vec64.as_ptr(), ptr64);
        assert_eq!(vec64.len(), 20);
        assert!(vec64.iter().all(|&v| v == 3.25));

        let mat32 = Mat::<f32>::try_from_elem_row_major_vec(3, 4, -2.5).unwrap();
        assert_eq!(mat32.layout(), Layout::RowMajor);
        assert!(mat32.as_ref().is_row_major());
        let ptr32 = mat32.try_as_row_major_slice().unwrap().as_ptr();
        let vec32 = mat32.into_vec();
        assert_eq!(vec32.as_ptr(), ptr32);
        assert!(vec32.iter().all(|&v| v == -2.5));

        // +0.0, -0.0, and custom NaN payload bit-exactness.
        let z64 = Mat::<f64>::try_from_elem_row_major_vec(2, 3, 0.0).unwrap();
        assert!(
            z64.try_as_row_major_slice()
                .unwrap()
                .iter()
                .all(|v| v.to_bits() == 0)
        );
        let nz64 = Mat::<f64>::try_from_elem_row_major_vec(2, 3, -0.0).unwrap();
        let nz_ptr = nz64.try_as_row_major_slice().unwrap().as_ptr();
        let nz_vec = nz64.into_vec();
        assert_eq!(nz_vec.as_ptr(), nz_ptr);
        assert!(nz_vec.iter().all(|v| v.to_bits() == (-0.0_f64).to_bits()));

        let payload = f64::from_bits(0x7ff8_0000_0000_0123);
        let nans = Mat::<f64>::try_from_elem_row_major_vec(2, 2, payload).unwrap();
        let nan_ptr = nans.try_as_row_major_slice().unwrap().as_ptr();
        let nan_vec = nans.into_vec();
        assert_eq!(nan_vec.as_ptr(), nan_ptr);
        assert!(nan_vec.iter().all(|v| v.to_bits() == payload.to_bits()));

        // Empty shapes succeed without allocating.
        for (m, n) in [(0, 0), (0, usize::MAX), (usize::MAX, 0)] {
            let empty = Mat::<f64>::try_from_elem_row_major_vec(m, n, 7.0).unwrap();
            assert_eq!(empty.layout(), Layout::RowMajor);
            assert!(empty.as_ref().is_row_major());
            assert_eq!(empty.shape(), (m, n));
            assert!(empty.is_empty());
            assert!(empty.try_as_row_major_slice().unwrap().is_empty());
            let evec = empty.into_vec();
            assert!(evec.is_empty());
            assert_eq!(evec.capacity(), 0);
        }

        // Dimension overflow and excessive allocation fail closed identically to aligned variant.
        assert!(matches!(
            Mat::<f64>::try_from_elem_row_major_vec(usize::MAX, 2, 1.0),
            Err(Error::InvalidInput { .. })
        ));
        assert!(matches!(
            Mat::<f64>::try_from_elem_row_major_vec(usize::MAX, 1, 1.0),
            Err(Error::AllocationFailed { .. })
        ));
    }

    #[cfg(feature = "serde")]
    mod serde_tests {
        use core::fmt;

        use serde::de::{self, SeqAccess, Visitor};
        use serde::ser::{self, SerializeSeq, SerializeTuple};
        use serde::{Deserialize, Deserializer, Serialize, Serializer};

        use super::Mat;
        use crate::Layout;

        #[derive(Debug, Clone)]
        struct TestSerdeError(String);

        impl fmt::Display for TestSerdeError {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str(&self.0)
            }
        }

        impl std::error::Error for TestSerdeError {}

        impl ser::Error for TestSerdeError {
            fn custom<T: fmt::Display>(msg: T) -> Self {
                Self(msg.to_string())
            }
        }

        impl de::Error for TestSerdeError {
            fn custom<T: fmt::Display>(msg: T) -> Self {
                Self(msg.to_string())
            }
        }

        /// Tiny zero-dependency in-memory serde value tree for roundtrip & rejection testing.
        #[derive(Debug, Clone, PartialEq)]
        enum Val {
            U64(u64),
            F64(f64),
            Seq(Vec<Val>),
        }

        struct ValSerializer;

        struct ValSeqSerializer {
            items: Vec<Val>,
        }

        impl SerializeSeq for ValSeqSerializer {
            type Ok = Val;
            type Error = TestSerdeError;

            fn serialize_element<T: ?Sized + Serialize>(
                &mut self,
                value: &T,
            ) -> Result<(), Self::Error> {
                self.items.push(value.serialize(ValSerializer)?);
                Ok(())
            }

            fn end(self) -> Result<Self::Ok, Self::Error> {
                Ok(Val::Seq(self.items))
            }
        }

        impl SerializeTuple for ValSeqSerializer {
            type Ok = Val;
            type Error = TestSerdeError;

            fn serialize_element<T: ?Sized + Serialize>(
                &mut self,
                value: &T,
            ) -> Result<(), Self::Error> {
                self.items.push(value.serialize(ValSerializer)?);
                Ok(())
            }

            fn end(self) -> Result<Self::Ok, Self::Error> {
                Ok(Val::Seq(self.items))
            }
        }

        impl Serializer for ValSerializer {
            type Ok = Val;
            type Error = TestSerdeError;
            type SerializeSeq = ValSeqSerializer;
            type SerializeTuple = ValSeqSerializer;
            type SerializeTupleStruct = ser::Impossible<Val, TestSerdeError>;
            type SerializeTupleVariant = ser::Impossible<Val, TestSerdeError>;
            type SerializeMap = ser::Impossible<Val, TestSerdeError>;
            type SerializeStruct = ser::Impossible<Val, TestSerdeError>;
            type SerializeStructVariant = ser::Impossible<Val, TestSerdeError>;

            fn serialize_bool(self, _v: bool) -> Result<Val, TestSerdeError> {
                Err(ser::Error::custom("unsupported"))
            }
            fn serialize_i8(self, _v: i8) -> Result<Val, TestSerdeError> {
                Err(ser::Error::custom("unsupported"))
            }
            fn serialize_i16(self, _v: i16) -> Result<Val, TestSerdeError> {
                Err(ser::Error::custom("unsupported"))
            }
            fn serialize_i32(self, _v: i32) -> Result<Val, TestSerdeError> {
                Err(ser::Error::custom("unsupported"))
            }
            fn serialize_i64(self, _v: i64) -> Result<Val, TestSerdeError> {
                Err(ser::Error::custom("unsupported"))
            }
            fn serialize_u8(self, v: u8) -> Result<Val, TestSerdeError> {
                Ok(Val::U64(u64::from(v)))
            }
            fn serialize_u16(self, v: u16) -> Result<Val, TestSerdeError> {
                Ok(Val::U64(u64::from(v)))
            }
            fn serialize_u32(self, v: u32) -> Result<Val, TestSerdeError> {
                Ok(Val::U64(u64::from(v)))
            }
            fn serialize_u64(self, v: u64) -> Result<Val, TestSerdeError> {
                Ok(Val::U64(v))
            }
            fn serialize_f32(self, v: f32) -> Result<Val, TestSerdeError> {
                Ok(Val::F64(f64::from(v)))
            }
            fn serialize_f64(self, v: f64) -> Result<Val, TestSerdeError> {
                Ok(Val::F64(v))
            }
            fn serialize_char(self, _v: char) -> Result<Val, TestSerdeError> {
                Err(ser::Error::custom("unsupported"))
            }
            fn serialize_str(self, _v: &str) -> Result<Val, TestSerdeError> {
                Err(ser::Error::custom("unsupported"))
            }
            fn serialize_bytes(self, _v: &[u8]) -> Result<Val, TestSerdeError> {
                Err(ser::Error::custom("unsupported"))
            }
            fn serialize_none(self) -> Result<Val, TestSerdeError> {
                Err(ser::Error::custom("unsupported"))
            }
            fn serialize_some<T: ?Sized + Serialize>(self, _v: &T) -> Result<Val, TestSerdeError> {
                Err(ser::Error::custom("unsupported"))
            }
            fn serialize_unit(self) -> Result<Val, TestSerdeError> {
                Err(ser::Error::custom("unsupported"))
            }
            fn serialize_unit_struct(self, _name: &'static str) -> Result<Val, TestSerdeError> {
                Err(ser::Error::custom("unsupported"))
            }
            fn serialize_unit_variant(
                self,
                _name: &'static str,
                _idx: u32,
                _var: &'static str,
            ) -> Result<Val, TestSerdeError> {
                Err(ser::Error::custom("unsupported"))
            }
            fn serialize_newtype_struct<T: ?Sized + Serialize>(
                self,
                _name: &'static str,
                _v: &T,
            ) -> Result<Val, TestSerdeError> {
                Err(ser::Error::custom("unsupported"))
            }
            fn serialize_newtype_variant<T: ?Sized + Serialize>(
                self,
                _name: &'static str,
                _idx: u32,
                _var: &'static str,
                _v: &T,
            ) -> Result<Val, TestSerdeError> {
                Err(ser::Error::custom("unsupported"))
            }
            fn serialize_seq(
                self,
                len: Option<usize>,
            ) -> Result<Self::SerializeSeq, TestSerdeError> {
                Ok(ValSeqSerializer {
                    items: Vec::with_capacity(len.unwrap_or(0)),
                })
            }
            fn serialize_tuple(self, len: usize) -> Result<Self::SerializeTuple, TestSerdeError> {
                Ok(ValSeqSerializer {
                    items: Vec::with_capacity(len),
                })
            }
            fn serialize_tuple_struct(
                self,
                _name: &'static str,
                _len: usize,
            ) -> Result<Self::SerializeTupleStruct, TestSerdeError> {
                Err(ser::Error::custom("unsupported"))
            }
            fn serialize_tuple_variant(
                self,
                _name: &'static str,
                _idx: u32,
                _var: &'static str,
                _len: usize,
            ) -> Result<Self::SerializeTupleVariant, TestSerdeError> {
                Err(ser::Error::custom("unsupported"))
            }
            fn serialize_map(
                self,
                _len: Option<usize>,
            ) -> Result<Self::SerializeMap, TestSerdeError> {
                Err(ser::Error::custom("unsupported"))
            }
            fn serialize_struct(
                self,
                _name: &'static str,
                _len: usize,
            ) -> Result<Self::SerializeStruct, TestSerdeError> {
                Err(ser::Error::custom("unsupported"))
            }
            fn serialize_struct_variant(
                self,
                _name: &'static str,
                _idx: u32,
                _var: &'static str,
                _len: usize,
            ) -> Result<Self::SerializeStructVariant, TestSerdeError> {
                Err(ser::Error::custom("unsupported"))
            }
        }

        struct ValSeqAccess {
            iter: std::vec::IntoIter<Val>,
        }

        impl<'de> SeqAccess<'de> for ValSeqAccess {
            type Error = TestSerdeError;

            fn next_element_seed<T: de::DeserializeSeed<'de>>(
                &mut self,
                seed: T,
            ) -> Result<Option<T::Value>, Self::Error> {
                match self.iter.next() {
                    Some(v) => seed.deserialize(v).map(Some),
                    None => Ok(None),
                }
            }
        }

        impl<'de> Deserializer<'de> for Val {
            type Error = TestSerdeError;

            fn deserialize_any<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, Self::Error> {
                match self {
                    Self::U64(n) => visitor.visit_u64(n),
                    Self::F64(x) => visitor.visit_f64(x),
                    Self::Seq(items) => visitor.visit_seq(ValSeqAccess {
                        iter: items.into_iter(),
                    }),
                }
            }

            serde::forward_to_deserialize_any! {
                bool i8 i16 i32 i64 i128 u8 u16 u32 u64 u128 f32 f64 char str string
                bytes byte_buf option unit unit_struct newtype_struct seq tuple
                tuple_struct map struct enum identifier ignored_any
            }
        }

        #[test]
        fn serde_mat_roundtrips_and_rejects_malformed_payloads() {
            let m_cm = Mat::from_fn(2, 3, |i, j| (i * 3 + j + 1) as f64);
            let m_rm = Mat::from_fn_row_major(2, 3, |i, j| (i * 3 + j + 1) as f64);

            let wire_cm = m_cm.serialize(ValSerializer).unwrap();
            let wire_rm = m_rm.serialize(ValSerializer).unwrap();
            assert_eq!(wire_cm, wire_rm);

            let back = Mat::<f64>::deserialize(wire_cm).unwrap();
            assert_eq!(back, m_cm);
            assert_eq!(back.layout(), Layout::ColMajor);

            // Empty matrices roundtrip cleanly.
            let empty = Mat::<f64>::zeros(0, 3);
            let empty_wire = empty.serialize(ValSerializer).unwrap();
            let empty_back = Mat::<f64>::deserialize(empty_wire).unwrap();
            assert_eq!(empty_back.shape(), (0, 3));

            // Serialization rejects non-finite entries.
            let mut bad = Mat::<f64>::zeros(2, 2);
            bad[(1, 0)] = f64::NAN;
            assert!(bad.serialize(ValSerializer).is_err());
            bad[(1, 0)] = f64::INFINITY;
            assert!(bad.serialize(ValSerializer).is_err());

            // Deserialization rejects non-finite entries.
            let nan_wire = Val::Seq(vec![
                Val::U64(1),
                Val::U64(2),
                Val::Seq(vec![Val::F64(1.0), Val::F64(f64::NAN)]),
            ]);
            assert!(Mat::<f64>::deserialize(nan_wire).is_err());

            let inf_wire = Val::Seq(vec![
                Val::U64(1),
                Val::U64(2),
                Val::Seq(vec![Val::F64(1.0), Val::F64(f64::NEG_INFINITY)]),
            ]);
            assert!(Mat::<f64>::deserialize(inf_wire).is_err());

            // Deserialization rejects shape/length mismatch.
            let mismatch_wire = Val::Seq(vec![
                Val::U64(2),
                Val::U64(2),
                Val::Seq(vec![Val::F64(1.0), Val::F64(2.0), Val::F64(3.0)]),
            ]);
            assert!(Mat::<f64>::deserialize(mismatch_wire).is_err());

            // Deserialization rejects usize multiplication overflow.
            let overflow_wire = Val::Seq(vec![
                Val::U64(usize::MAX as u64),
                Val::U64(2),
                Val::Seq(vec![]),
            ]);
            assert!(Mat::<f64>::deserialize(overflow_wire).is_err());
        }
    }
}
