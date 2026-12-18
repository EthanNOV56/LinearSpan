//! Structurally validated CSR storage for ArborSum datasets (core specification §1).

use crate::{Error, Float, Result};
use core::ops::Range;

/// Borrowed CSR storage that preserves every value bit, including missing-data
/// markers. Numerical callers must separately validate finiteness.
/// Row pointers are relative to the first pointer, so slices need no rebasing.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CsrStorage<'a, T: Float> {
    nrows: usize,
    ncols: usize,
    indptr: &'a [usize],
    indices: &'a [u32],
    values: &'a [T],
}

impl<'a, T: Float> CsrStorage<'a, T> {
    /// Construct a validated zero-copy CSR view.
    ///
    /// # Errors
    ///
    /// Returns an error if:
    /// - `nrows + 1` overflows or `indptr.len() != nrows + 1`,
    /// - `indptr` is not monotonically non-decreasing,
    /// - `indices.len()` or `values.len()` does not match `indptr[nrows] - indptr[0]`,
    /// - any column index is `>= ncols`,
    /// - column indices within any row are not strictly increasing.
    pub fn new(
        nrows: usize,
        ncols: usize,
        indptr: &'a [usize],
        indices: &'a [u32],
        values: &'a [T],
    ) -> Result<Self> {
        let expected_indptr_len = nrows.checked_add(1).ok_or_else(|| Error::InvalidInput {
            detail: "CSR row count overflows usize when adding 1".to_owned(),
        })?;
        if indptr.len() != expected_indptr_len {
            return Err(Error::DimensionMismatch {
                context: "CSR indptr length".to_owned(),
                expected: expected_indptr_len,
                actual: indptr.len(),
            });
        }

        for (row, pair) in indptr.windows(2).enumerate() {
            if pair[1] < pair[0] {
                return Err(Error::InvalidInput {
                    detail: format!("CSR indptr decreases at row {row}"),
                });
            }
        }

        // The length check guarantees both endpoints and monotonicity
        // bounds every relative row range by nnz.
        let base = indptr[0];
        let nnz = indptr[nrows] - base;
        if indices.len() != nnz {
            return Err(Error::DimensionMismatch {
                context: "CSR indices length".to_owned(),
                expected: nnz,
                actual: indices.len(),
            });
        }
        if values.len() != nnz {
            return Err(Error::DimensionMismatch {
                context: "CSR values length".to_owned(),
                expected: nnz,
                actual: values.len(),
            });
        }

        for (row, pair) in indptr.windows(2).enumerate() {
            let mut prev_col = None;
            for &col in &indices[pair[0] - base..pair[1] - base] {
                let col_usize = usize::try_from(col).map_err(|_| Error::InvalidInput {
                    detail: format!("CSR column index {col} cannot be represented as usize"),
                })?;
                if col_usize >= ncols {
                    return Err(Error::InvalidInput {
                        detail: format!(
                            "CSR column index {col_usize} out of bounds for ncols={ncols} in row {row}"
                        ),
                    });
                }
                if let Some(prev) = prev_col
                    && col <= prev
                {
                    return Err(Error::InvalidInput {
                        detail: format!(
                            "CSR column indices in row {row} are not strictly increasing: {prev} followed by {col}"
                        ),
                    });
                }
                prev_col = Some(col);
            }
        }

        Ok(Self {
            nrows,
            ncols,
            indptr,
            indices,
            values,
        })
    }

    /// Number of rows in this view.
    #[inline]
    #[must_use]
    pub const fn nrows(&self) -> usize {
        self.nrows
    }

    /// Number of columns in this view.
    #[inline]
    #[must_use]
    pub const fn ncols(&self) -> usize {
        self.ncols
    }

    /// Number of explicitly stored entries in this view.
    #[inline]
    #[must_use]
    pub const fn nnz(&self) -> usize {
        self.values.len()
    }

    /// Raw row-pointer slice (length `nrows + 1`), interpreted relative to `indptr()[0]`.
    #[inline]
    #[must_use]
    pub const fn indptr(&self) -> &'a [usize] {
        self.indptr
    }

    /// Base offset `indptr()[0]` subtracted from all entries of `indptr()`.
    #[inline]
    #[must_use]
    pub fn base_offset(&self) -> usize {
        self.indptr[0]
    }

    /// Column indices for all stored entries in this view.
    #[inline]
    #[must_use]
    pub const fn indices(&self) -> &'a [u32] {
        self.indices
    }

    /// Values for all stored entries in this view.
    #[inline]
    #[must_use]
    pub const fn values(&self) -> &'a [T] {
        self.values
    }

    /// Borrow the `(column_indices, values)` slices for `row`, or `None` if `row >= nrows`.
    #[inline]
    #[must_use]
    pub fn row_entries(&self, row: usize) -> Option<(&'a [u32], &'a [T])> {
        if row >= self.nrows {
            return None;
        }
        let entries = self.entry_range(row..row + 1);
        Some((&self.indices[entries.clone()], &self.values[entries]))
    }

    // Callers check the row bounds. Construction guarantees monotone
    // offsets and precisely matching lengths for both entry slices.
    fn entry_range(&self, rows: Range<usize>) -> Range<usize> {
        let base = self.base_offset();
        self.indptr[rows.start] - base..self.indptr[rows.end] - base
    }

    /// Zero-copy O(1) row-range slice preserving relative-`indptr` semantics.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidInput`] if `row_range.start > row_range.end` or
    /// `row_range.end > self.nrows()`.
    pub fn slice_rows(&self, row_range: Range<usize>) -> Result<Self> {
        if row_range.start > row_range.end || row_range.end > self.nrows {
            return Err(Error::InvalidInput {
                detail: format!(
                    "invalid row range {}..{} for CSR matrix with {} rows",
                    row_range.start, row_range.end, self.nrows
                ),
            });
        }
        let entries = self.entry_range(row_range.clone());
        Ok(Self {
            nrows: row_range.len(),
            ncols: self.ncols,
            indptr: &self.indptr[row_range.start..=row_range.end],
            indices: &self.indices[entries.clone()],
            values: &self.values[entries],
        })
    }
}

/// Validated backing buffers for `linearspan_sparse::CsrMat`. Keeping the
/// buffers private lets the sparse crate borrow storage in constant time.
#[derive(Debug, Clone, PartialEq)]
pub struct CsrBuffers<T: Float> {
    nrows: usize,
    ncols: usize,
    indptr: Vec<usize>,
    indices: Vec<u32>,
    values: Vec<T>,
}

impl<T: Float> CsrBuffers<T> {
    /// Adopt buffers after checking the structure with [`CsrStorage::new`].
    ///
    /// # Errors
    ///
    /// Returns the structural errors of [`CsrStorage::new`].
    pub fn new(
        nrows: usize,
        ncols: usize,
        indptr: Vec<usize>,
        indices: Vec<u32>,
        values: Vec<T>,
    ) -> Result<Self> {
        CsrStorage::new(nrows, ncols, &indptr, &indices, &values)?;
        Ok(Self {
            nrows,
            ncols,
            indptr,
            indices,
            values,
        })
    }

    /// Borrow the validated buffers without rescanning them.
    #[must_use]
    pub const fn as_storage(&self) -> CsrStorage<'_, T> {
        CsrStorage {
            nrows: self.nrows,
            ncols: self.ncols,
            indptr: self.indptr.as_slice(),
            indices: self.indices.as_slice(),
            values: self.values.as_slice(),
        }
    }
}

impl<T: Float> From<CsrStorage<'_, T>> for CsrBuffers<T> {
    /// Copy a validated slice with pointers rebased to zero for `CsrView::to_owned_mat`.
    fn from(storage: CsrStorage<'_, T>) -> Self {
        let base = storage.base_offset();
        Self {
            nrows: storage.nrows,
            ncols: storage.ncols,
            indptr: storage.indptr.iter().map(|&p| p - base).collect(),
            indices: storage.indices.to_vec(),
            values: storage.values.to_vec(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{CsrStorage, Error, Float};

    fn check_payloads<T: Float, B: Eq + core::fmt::Debug>(values: &[T], bits: fn(T) -> B) {
        let pointers = [7, 8, 9, 9, 13, 14];
        let columns = [0, 0, 1, 2, 3, 4, 0];
        let storage = CsrStorage::new(5, 6, &pointers, &columns, values).unwrap();
        let nested = storage.slice_rows(1..5).unwrap().slice_rows(1..3).unwrap();
        assert_eq!((nested.nrows(), nested.ncols(), nested.nnz()), (2, 6, 4));
        assert_eq!(nested.base_offset(), 9);
        assert!(core::ptr::eq(nested.indptr(), &pointers[2..=4]));
        assert!(core::ptr::eq(nested.indices(), &columns[2..6]));
        assert!(core::ptr::eq(nested.values(), &values[2..6]));
        assert_eq!(nested.row_entries(0), Some((&[][..], &[][..])));
        let (cols, row) = nested.row_entries(1).unwrap();
        assert_eq!(cols, &[1, 2, 3, 4]);
        assert_eq!(row.len(), 4);
        for (&actual, &expected) in row.iter().zip(&values[2..6]) {
            assert_eq!(bits(actual), bits(expected));
        }
        assert_eq!(nested.row_entries(usize::MAX), None);
        let empty = nested.slice_rows(2..2).unwrap().slice_rows(0..0).unwrap();
        assert_eq!(
            (empty.nrows(), empty.nnz(), empty.base_offset()),
            (0, 0, 13)
        );
        assert!(empty.row_entries(0).is_none());
        assert!(empty.slice_rows(0..1).is_err());
    }

    #[test]
    fn nested_dataset_slices_preserve_payloads() {
        check_payloads(
            &[
                1.,
                2.,
                -0.,
                f32::from_bits(0xffc0_1234),
                f32::INFINITY,
                f32::NEG_INFINITY,
                3.,
            ],
            f32::to_bits,
        );
        check_payloads(
            &[
                1.,
                2.,
                -0.,
                f64::from_bits(0x7ff8_1234_0000_0001),
                f64::INFINITY,
                f64::NEG_INFINITY,
                3.,
            ],
            f64::to_bits,
        );
    }

    #[test]
    fn structure_checks_are_independent_of_values() {
        type View<'a> = CsrStorage<'a, f64>;
        assert!(matches!(
            View::new(usize::MAX, 1, &[], &[], &[]),
            Err(Error::InvalidInput { .. })
        ));
        assert!(matches!(
            View::new(0, 0, &[], &[], &[]),
            Err(Error::DimensionMismatch { .. })
        ));
        assert!(View::new(2, 1, &[7, 9, 8], &[0], &[f64::NAN]).is_err());
        assert!(View::new(1, 1, &[7, 8], &[], &[1.]).is_err());
        assert!(View::new(1, 1, &[7, 8], &[0], &[]).is_err());
        for columns in [[1, 1], [1, 0], [0, 2]] {
            assert!(View::new(1, 2, &[7, 9], &columns, &[f64::NAN, 1.]).is_err());
        }
        let empty = View::new(0, 0, &[usize::MAX], &[], &[]).unwrap();
        assert_eq!(empty.slice_rows(0..0).unwrap().base_offset(), usize::MAX);
    }
}
