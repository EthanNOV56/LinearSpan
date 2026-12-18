//! Compressed Sparse Row (CSR) zero-copy views and owned containers.
//!
//! `CsrView` and `CsrMat` interpret `indptr` **relative to `indptr[0]`**, enabling O(1)
//! zero-copy row slicing (`slice_rows`) without mutating or copying the row-pointer array.

use core::ops::Range;

use linearspan_core::{CsrStorage, Error, Float, Result, csr::CsrBuffers};

/// Zero-copy Compressed Sparse Row (CSR) view over borrowed slices.
///
/// Row pointers in `indptr` are interpreted **relative to `indptr[0]`**: for row `i`,
/// the non-zero column indices and values reside at
/// `(indptr[i] - indptr[0])..(indptr[i + 1] - indptr[0])` inside `indices` and `values`.
/// This allows [`CsrView::slice_rows`] to slice any contiguous row range in O(1) time
/// without allocating or rewriting `indptr`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CsrView<'a, T: Float> {
    storage: CsrStorage<'a, T>,
}

fn validate_values<T: Float>(values: &[T]) -> Result<()> {
    if let Some(index) = values.iter().position(|value| !value.is_finite_val()) {
        return Err(Error::NonFiniteInput {
            name: "values".to_owned(),
            index,
        });
    }
    Ok(())
}

/// Turn an ArborSum dataset batch into a numerical view without copying it
/// or repeating the structural checks performed by [`CsrStorage`].
///
/// Only the values of the selected rows are scanned. A non-finite value
/// returns [`Error::NonFiniteInput`] with an index relative to this slice.
///
/// ```
/// use linearspan_core::CsrStorage;
/// use linearspan_sparse::CsrView;
///
/// # fn main() -> linearspan_core::Result<()> {
/// let data = CsrStorage::new(2, 3, &[8, 9, 10], &[0, 2], &[f32::NAN, 4.0])?;
/// let batch = CsrView::try_from(data.slice_rows(1..2)?)?;
/// assert_eq!(batch.base_offset(), 9);
/// assert_eq!(batch.get_or_zero(0, 2), 4.0);
/// # Ok(()) }
/// ```
impl<'a, T: Float> TryFrom<CsrStorage<'a, T>> for CsrView<'a, T> {
    type Error = Error;

    fn try_from(storage: CsrStorage<'a, T>) -> Result<Self> {
        validate_values(storage.values())?;
        Ok(Self { storage })
    }
}

impl<'a, T: Float> CsrView<'a, T> {
    /// Construct a validated zero-copy CSR view.
    ///
    /// # Errors
    ///
    /// Returns an error if:
    /// - `nrows + 1` overflows or `indptr.len() != nrows + 1`,
    /// - `indptr` is not monotonically non-decreasing,
    /// - `indices.len()` or `values.len()` does not match `indptr[nrows] - indptr[0]`,
    /// - any column index is `>= ncols`,
    /// - column indices within any row are not strictly increasing, or
    /// - any value in `values` is `NaN` or infinite.
    pub fn new(
        nrows: usize,
        ncols: usize,
        indptr: &'a [usize],
        indices: &'a [u32],
        values: &'a [T],
    ) -> Result<Self> {
        CsrStorage::new(nrows, ncols, indptr, indices, values)?.try_into()
    }

    /// Number of rows in this view.
    #[inline]
    #[must_use]
    pub const fn nrows(&self) -> usize {
        self.storage.nrows()
    }

    /// Number of columns in this view.
    #[inline]
    #[must_use]
    pub const fn ncols(&self) -> usize {
        self.storage.ncols()
    }

    /// Number of explicitly stored entries in this view.
    #[inline]
    #[must_use]
    pub const fn nnz(&self) -> usize {
        self.storage.nnz()
    }

    /// Returns `true` if either dimension is zero.
    #[inline]
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.nrows() == 0 || self.ncols() == 0
    }

    /// Raw row-pointer slice (length `nrows + 1`), interpreted relative to `indptr()[0]`.
    #[inline]
    #[must_use]
    pub const fn indptr(&self) -> &'a [usize] {
        self.storage.indptr()
    }

    /// Base offset `indptr()[0]` subtracted from all entries of `indptr()`.
    #[inline]
    #[must_use]
    pub fn base_offset(&self) -> usize {
        self.storage.base_offset()
    }

    /// Column indices for all stored entries in this view.
    #[inline]
    #[must_use]
    pub const fn indices(&self) -> &'a [u32] {
        self.storage.indices()
    }

    /// Values for all stored entries in this view.
    #[inline]
    #[must_use]
    pub const fn values(&self) -> &'a [T] {
        self.storage.values()
    }

    /// Borrow the `(column_indices, values)` slices for `row`, or `None` if `row >= nrows`.
    #[inline]
    #[must_use]
    pub fn row_entries(&self, row: usize) -> Option<(&'a [u32], &'a [T])> {
        self.storage.row_entries(row)
    }

    /// Zero-copy O(1) row-range slice preserving relative-`indptr` semantics.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidInput`] if `row_range.start > row_range.end` or
    /// `row_range.end > self.nrows()`.
    pub fn slice_rows(&self, row_range: Range<usize>) -> Result<Self> {
        Ok(Self {
            storage: self.storage.slice_rows(row_range)?,
        })
    }

    /// Binary-search lookup of an explicitly stored entry at `(row, col)`.
    ///
    /// Returns `Some(value)` if `(row, col)` is explicitly stored, or `None` if it is
    /// an implicit zero or out of bounds.
    #[inline]
    #[must_use]
    pub fn get(&self, row: usize, col: usize) -> Option<T> {
        if row >= self.nrows() || col >= self.ncols() {
            return None;
        }
        let col_u32 = u32::try_from(col).ok()?;
        let (row_indices, row_values) = self.row_entries(row)?;
        let pos = row_indices.binary_search(&col_u32).ok()?;
        row_values.get(pos).copied()
    }

    /// Lookup entry `(row, col)`, returning `T::ZERO` for implicit zeros (or out-of-bounds).
    #[inline]
    #[must_use]
    pub fn get_or_zero(&self, row: usize, col: usize) -> T {
        self.get(row, col).unwrap_or(T::ZERO)
    }

    /// Materialize this view as an owned [`CsrMat`] with `indptr` rebased to start at `0`.
    #[must_use]
    pub fn to_owned_mat(&self) -> CsrMat<T> {
        CsrMat {
            buffers: self.storage.into(),
        }
    }
}

/// Owned Compressed Sparse Row (CSR) matrix container.
///
/// Shares the exact relative-`indptr` invariant of [`CsrView`] and exposes O(1) views via
/// [`CsrMat::as_view`] and [`CsrMat::slice_rows`].
#[derive(Debug, Clone, PartialEq)]
pub struct CsrMat<T: Float> {
    buffers: CsrBuffers<T>,
}

impl<T: Float> CsrMat<T> {
    /// Construct a validated owned CSR matrix from raw buffers.
    ///
    /// # Errors
    ///
    /// Enforces all structural, bounds, ordering, and finiteness invariants of [`CsrView::new`].
    pub fn new(
        nrows: usize,
        ncols: usize,
        indptr: Vec<usize>,
        indices: Vec<u32>,
        values: Vec<T>,
    ) -> Result<Self> {
        let buffers = CsrBuffers::new(nrows, ncols, indptr, indices, values)?;
        validate_values(buffers.as_storage().values())?;
        Ok(Self { buffers })
    }

    /// Construct an all-zero CSR matrix with shape `(nrows, ncols)` and `nnz == 0`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidInput`] if `nrows + 1` overflows `usize`,
    /// or [`Error::AllocationFailed`] if the pointer array cannot be allocated.
    pub fn zeros(nrows: usize, ncols: usize) -> Result<Self> {
        let len = nrows.checked_add(1).ok_or_else(|| Error::InvalidInput {
            detail: "CSR row count overflows usize when adding 1".to_owned(),
        })?;
        Self::new(
            nrows,
            ncols,
            crate::filled_vec(len, 0)?,
            Vec::new(),
            Vec::new(),
        )
    }

    /// Borrow this matrix as a zero-copy [`CsrView`].
    #[inline]
    #[must_use]
    pub fn as_view(&self) -> CsrView<'_, T> {
        CsrView {
            storage: self.buffers.as_storage(),
        }
    }

    /// Number of rows.
    #[inline]
    #[must_use]
    pub const fn nrows(&self) -> usize {
        self.buffers.as_storage().nrows()
    }

    /// Number of columns.
    #[inline]
    #[must_use]
    pub const fn ncols(&self) -> usize {
        self.buffers.as_storage().ncols()
    }

    /// Number of explicitly stored entries.
    #[inline]
    #[must_use]
    pub fn nnz(&self) -> usize {
        self.buffers.as_storage().nnz()
    }

    /// Returns `true` if either dimension is zero.
    #[inline]
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.nrows() == 0 || self.ncols() == 0
    }

    /// Raw row-pointer slice (length `nrows + 1`).
    #[inline]
    #[must_use]
    pub fn indptr(&self) -> &[usize] {
        self.buffers.as_storage().indptr()
    }

    /// Column indices slice.
    #[inline]
    #[must_use]
    pub fn indices(&self) -> &[u32] {
        self.buffers.as_storage().indices()
    }

    /// Stored values slice.
    #[inline]
    #[must_use]
    pub fn values(&self) -> &[T] {
        self.buffers.as_storage().values()
    }

    /// Borrow `(column_indices, values)` for `row`, or `None` if `row >= nrows`.
    #[inline]
    #[must_use]
    pub fn row_entries(&self, row: usize) -> Option<(&[u32], &[T])> {
        self.as_view().row_entries(row)
    }

    /// Zero-copy O(1) row-range slice.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidInput`] if `row_range` is invalid or out of bounds.
    pub fn slice_rows(&self, row_range: Range<usize>) -> Result<CsrView<'_, T>> {
        self.as_view().slice_rows(row_range)
    }

    /// Binary-search lookup of an explicitly stored entry at `(row, col)`.
    #[inline]
    #[must_use]
    pub fn get(&self, row: usize, col: usize) -> Option<T> {
        self.as_view().get(row, col)
    }

    /// Lookup entry `(row, col)`, returning `T::ZERO` for implicit zeros.
    #[inline]
    #[must_use]
    pub fn get_or_zero(&self, row: usize, col: usize) -> T {
        self.as_view().get_or_zero(row, col)
    }
}

#[cfg(test)]
mod tests {
    use super::{CsrMat, CsrView};
    use linearspan_core::Error;

    #[test]
    fn csr_relative_offset_slice_rows_and_nested_slicing() {
        // 4x5 matrix:
        // row 0: (0, 1.0), (3, 2.0)
        // row 1: empty
        // row 2: (1, -3.5), (2, 4.0), (4, 5.5)
        // row 3: (0, 6.0), (4, 7.0)
        let indptr = vec![0, 2, 2, 5, 7];
        let indices = vec![0, 3, 1, 2, 4, 0, 4];
        let values = vec![1.0_f64, 2.0, -3.5, 4.0, 5.5, 6.0, 7.0];

        let mat = CsrMat::new(4, 5, indptr, indices, values).unwrap();
        assert_eq!(mat.nrows(), 4);
        assert_eq!(mat.ncols(), 5);
        assert_eq!(mat.nnz(), 7);
        assert_eq!(mat.get(0, 3), Some(2.0));
        assert_eq!(mat.get(0, 1), None);
        assert_eq!(mat.get_or_zero(0, 1), 0.0);
        assert_eq!(mat.get(1, 0), None);
        assert_eq!(mat.get(4, 0), None);
        assert_eq!(mat.get(0, 5), None);

        // Slice rows 1..4 -> base_offset == 2 (non-zero!)
        let sub = mat.slice_rows(1..4).unwrap();
        assert_eq!(sub.nrows(), 3);
        assert_eq!(sub.ncols(), 5);
        assert_eq!(sub.nnz(), 5);
        assert_eq!(sub.base_offset(), 2);
        assert_eq!(sub.indptr(), &[2, 2, 5, 7]);
        assert_eq!(sub.row_entries(0), Some((&[][..], &[][..])));
        assert_eq!(
            sub.row_entries(1),
            Some((&[1, 2, 4][..], &[-3.5, 4.0, 5.5][..]))
        );
        assert_eq!(sub.row_entries(2), Some((&[0, 4][..], &[6.0, 7.0][..])));
        assert_eq!(sub.get(1, 2), Some(4.0));
        assert_eq!(sub.get_or_zero(1, 3), 0.0);
        assert_eq!(sub.get(2, 4), Some(7.0));

        // Nested O(1) slice: rows 1..3 of `sub` == rows 2..4 of `mat`
        let nested = sub.slice_rows(1..3).unwrap();
        assert_eq!(nested.nrows(), 2);
        assert_eq!(nested.nnz(), 5);
        assert_eq!(nested.base_offset(), 2);
        assert_eq!(nested.get(0, 1), Some(-3.5));
        assert_eq!(nested.get(1, 0), Some(6.0));

        // Direct construction from externally sliced relative indptr
        let ext = CsrView::new(
            2,
            5,
            &[2, 5, 7],
            &[1, 2, 4, 0, 4],
            &[-3.5, 4.0, 5.5, 6.0, 7.0],
        )
        .unwrap();
        assert_eq!(ext, nested);

        // Materialized owned matrix rebases indptr to 0
        let owned = ext.to_owned_mat();
        assert_eq!(owned.indptr(), &[0, 3, 5]);
        assert_eq!(owned.get(0, 4), Some(5.5));
        assert_eq!(owned.get(1, 4), Some(7.0));

        // Empty row slice is valid and has nnz == 0
        let empty = sub.slice_rows(2..2).unwrap();
        assert_eq!(empty.nrows(), 0);
        assert_eq!(empty.nnz(), 0);
        assert!(empty.is_empty());
        assert_eq!(empty.indptr(), &[5]);
    }

    #[test]
    fn csr_supports_f32_views() {
        let view = CsrView::new(2, 3, &[10, 11, 13], &[2, 0, 2], &[1.5_f32, -2.0, 0.25]).unwrap();
        assert_eq!(view.get(0, 2), Some(1.5_f32));
        assert_eq!(view.get_or_zero(0, 0), 0.0_f32);
        assert_eq!(view.get(1, 0), Some(-2.0_f32));
        let sub = view.slice_rows(1..2).unwrap();
        assert_eq!(sub.base_offset(), 11);
        assert_eq!(sub.get(0, 2), Some(0.25_f32));
    }

    #[test]
    fn csr_rejects_invalid_structures_and_non_finite_values() {
        // Wrong indptr len
        assert!(matches!(
            CsrView::new(2, 2, &[0, 1], &[0], &[1.0_f64]),
            Err(Error::DimensionMismatch {
                expected: 3,
                actual: 2,
                ..
            })
        ));
        // Decreasing indptr
        assert!(matches!(
            CsrView::new(2, 2, &[0, 2, 1], &[0], &[1.0_f64]),
            Err(Error::InvalidInput { .. })
        ));
        // Duplicate / unsorted column indices
        assert!(matches!(
            CsrView::new(1, 3, &[0, 2], &[1, 1], &[1.0_f64, 2.0]),
            Err(Error::InvalidInput { .. })
        ));
        assert!(matches!(
            CsrView::new(1, 3, &[0, 2], &[2, 0], &[1.0_f64, 2.0]),
            Err(Error::InvalidInput { .. })
        ));
        // Column out of bounds
        assert!(matches!(
            CsrView::new(1, 2, &[0, 1], &[2], &[1.0_f64]),
            Err(Error::InvalidInput { .. })
        ));
        // Non-finite value
        assert!(matches!(
            CsrView::new(1, 2, &[0, 2], &[0, 1], &[1.0_f64, f64::NAN]),
            Err(Error::NonFiniteInput { index: 1, .. })
        ));
        // Invalid slice range
        let mat = CsrMat::<f64>::zeros(3, 3).unwrap();
        assert!(matches!(
            mat.slice_rows(core::ops::Range { start: 2, end: 1 }),
            Err(Error::InvalidInput { .. })
        ));
        assert!(matches!(
            mat.slice_rows(0..4),
            Err(Error::InvalidInput { .. })
        ));
    }

    #[test]
    fn first_nonfinite_offset_is_relative_to_the_values_slice() {
        fn check<T: linearspan_core::Float>(bad: T) {
            let values = [T::ONE, T::ZERO, bad, bad];
            let ptr = [15, 16, 16, 19];
            let cols = [0, 0, 1, 2];
            assert!(matches!(
                CsrView::new(3, 3, &ptr, &cols, &values),
                Err(Error::NonFiniteInput { index: 2, .. })
            ));
            assert!(matches!(
                CsrMat::new(3, 3, ptr.to_vec(), cols.to_vec(), values.to_vec()),
                Err(Error::NonFiniteInput { index: 2, .. })
            ));
        }
        for value in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            check(value);
        }
        for value in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            check(value);
        }
    }
}
