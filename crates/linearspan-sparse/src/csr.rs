//! Compressed Sparse Row (CSR) zero-copy views and owned containers.
//!
//! `CsrView` and `CsrMat` interpret `indptr` **relative to `indptr[0]`**, enabling O(1)
//! zero-copy row slicing (`slice_rows`) without mutating or copying the row-pointer array.

use core::ops::Range;

use linearspan_core::{Error, Float, Result};

/// Zero-copy Compressed Sparse Row (CSR) view over borrowed slices.
///
/// Row pointers in `indptr` are interpreted **relative to `indptr[0]`**: for row `i`,
/// the non-zero column indices and values reside at
/// `(indptr[i] - indptr[0])..(indptr[i + 1] - indptr[0])` inside `indices` and `values`.
/// This allows [`CsrView::slice_rows`] to slice any contiguous row range in O(1) time
/// without allocating or rewriting `indptr`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CsrView<'a, T: Float> {
    nrows: usize,
    ncols: usize,
    indptr: &'a [usize],
    indices: &'a [u32],
    values: &'a [T],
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

        let base = *indptr.first().ok_or_else(|| Error::InvalidInput {
            detail: "CSR indptr cannot be empty".to_owned(),
        })?;
        for row in 0..nrows {
            let cur = indptr
                .get(row)
                .copied()
                .ok_or_else(|| Error::InvalidInput {
                    detail: "CSR indptr index out of bounds".to_owned(),
                })?;
            let next = indptr
                .get(row + 1)
                .copied()
                .ok_or_else(|| Error::InvalidInput {
                    detail: "CSR indptr index out of bounds".to_owned(),
                })?;
            if next < cur {
                return Err(Error::InvalidInput {
                    detail: format!(
                        "CSR indptr is not non-decreasing at row {row}: {cur} > {next}"
                    ),
                });
            }
        }

        let last = *indptr.last().ok_or_else(|| Error::InvalidInput {
            detail: "CSR indptr cannot be empty".to_owned(),
        })?;
        let nnz = last.checked_sub(base).ok_or_else(|| Error::InvalidInput {
            detail: "CSR indptr end offset precedes base offset".to_owned(),
        })?;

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

        for row in 0..nrows {
            let start = indptr
                .get(row)
                .and_then(|&p| p.checked_sub(base))
                .ok_or_else(|| Error::InvalidInput {
                    detail: "CSR indptr offset underflow".to_owned(),
                })?;
            let end = indptr
                .get(row + 1)
                .and_then(|&p| p.checked_sub(base))
                .ok_or_else(|| Error::InvalidInput {
                    detail: "CSR indptr offset underflow".to_owned(),
                })?;

            let row_indices = indices.get(start..end).ok_or_else(|| Error::InvalidInput {
                detail: "CSR row index slice out of bounds".to_owned(),
            })?;
            let row_values = values.get(start..end).ok_or_else(|| Error::InvalidInput {
                detail: "CSR row value slice out of bounds".to_owned(),
            })?;

            let mut prev_col: Option<u32> = None;
            for (offset, (&col, &val)) in row_indices.iter().zip(row_values.iter()).enumerate() {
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
                if !val.is_finite_val() {
                    return Err(Error::NonFiniteInput {
                        name: "values".to_owned(),
                        index: start + offset,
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

    /// Returns `true` if either dimension is zero.
    #[inline]
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.nrows == 0 || self.ncols == 0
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
        self.indptr.first().copied().unwrap_or(0)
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
        let base = *self.indptr.first()?;
        let start = self.indptr.get(row)?.checked_sub(base)?;
        let end = self.indptr.get(row + 1)?.checked_sub(base)?;
        Some((self.indices.get(start..end)?, self.values.get(start..end)?))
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
        let base = self.base_offset();
        let indptr = self
            .indptr
            .get(row_range.start..=row_range.end)
            .ok_or_else(|| Error::InvalidInput {
                detail: "CSR row slice exceeds indptr length".to_owned(),
            })?;
        let val_start = indptr
            .first()
            .and_then(|&p| p.checked_sub(base))
            .ok_or_else(|| Error::InvalidInput {
                detail: "CSR indptr start offset underflow".to_owned(),
            })?;
        let val_end = indptr
            .last()
            .and_then(|&p| p.checked_sub(base))
            .ok_or_else(|| Error::InvalidInput {
                detail: "CSR indptr end offset underflow".to_owned(),
            })?;
        let indices = self
            .indices
            .get(val_start..val_end)
            .ok_or_else(|| Error::InvalidInput {
                detail: "CSR indices slice out of bounds".to_owned(),
            })?;
        let values = self
            .values
            .get(val_start..val_end)
            .ok_or_else(|| Error::InvalidInput {
                detail: "CSR values slice out of bounds".to_owned(),
            })?;

        Ok(Self {
            nrows: row_range.end - row_range.start,
            ncols: self.ncols,
            indptr,
            indices,
            values,
        })
    }

    /// Binary-search lookup of an explicitly stored entry at `(row, col)`.
    ///
    /// Returns `Some(value)` if `(row, col)` is explicitly stored, or `None` if it is
    /// an implicit zero or out of bounds.
    #[inline]
    #[must_use]
    pub fn get(&self, row: usize, col: usize) -> Option<T> {
        if row >= self.nrows || col >= self.ncols {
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
        let base = self.base_offset();
        let indptr = self.indptr.iter().map(|&p| p - base).collect();
        CsrMat {
            nrows: self.nrows,
            ncols: self.ncols,
            indptr,
            indices: self.indices.to_vec(),
            values: self.values.to_vec(),
        }
    }
}

/// Owned Compressed Sparse Row (CSR) matrix container.
///
/// Shares the exact relative-`indptr` invariant of [`CsrView`] and exposes O(1) views via
/// [`CsrMat::as_view`] and [`CsrMat::slice_rows`].
#[derive(Debug, Clone, PartialEq)]
pub struct CsrMat<T: Float> {
    nrows: usize,
    ncols: usize,
    indptr: Vec<usize>,
    indices: Vec<u32>,
    values: Vec<T>,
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
        let _ = CsrView::new(nrows, ncols, &indptr, &indices, &values)?;
        Ok(Self {
            nrows,
            ncols,
            indptr,
            indices,
            values,
        })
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
        Ok(Self {
            nrows,
            ncols,
            indptr: crate::filled_vec(len, 0)?,
            indices: Vec::new(),
            values: Vec::new(),
        })
    }

    /// Borrow this matrix as a zero-copy [`CsrView`].
    #[inline]
    #[must_use]
    pub fn as_view(&self) -> CsrView<'_, T> {
        CsrView {
            nrows: self.nrows,
            ncols: self.ncols,
            indptr: &self.indptr,
            indices: &self.indices,
            values: &self.values,
        }
    }

    /// Number of rows.
    #[inline]
    #[must_use]
    pub const fn nrows(&self) -> usize {
        self.nrows
    }

    /// Number of columns.
    #[inline]
    #[must_use]
    pub const fn ncols(&self) -> usize {
        self.ncols
    }

    /// Number of explicitly stored entries.
    #[inline]
    #[must_use]
    pub fn nnz(&self) -> usize {
        self.values.len()
    }

    /// Returns `true` if either dimension is zero.
    #[inline]
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.nrows == 0 || self.ncols == 0
    }

    /// Raw row-pointer slice (length `nrows + 1`).
    #[inline]
    #[must_use]
    pub fn indptr(&self) -> &[usize] {
        &self.indptr
    }

    /// Column indices slice.
    #[inline]
    #[must_use]
    pub fn indices(&self) -> &[u32] {
        &self.indices
    }

    /// Stored values slice.
    #[inline]
    #[must_use]
    pub fn values(&self) -> &[T] {
        &self.values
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
}
