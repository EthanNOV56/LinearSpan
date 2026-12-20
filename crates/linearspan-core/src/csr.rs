//! Structurally validated zero-copy CSR storage preserving arbitrary floating-point payloads.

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
    pub const fn base_offset(&self) -> usize {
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

    /// Return the relative entry range `start..end` into [`Self::indices`] and [`Self::values`]
    /// for `row`, or `None` if `row >= self.nrows()`.
    #[inline]
    #[must_use]
    pub const fn row_range(&self, row: usize) -> Option<Range<usize>> {
        if row >= self.nrows {
            return None;
        }
        let base = self.base_offset();
        Some((self.indptr[row] - base)..(self.indptr[row + 1] - base))
    }

    /// Borrow the `(column_indices, values)` slices for `row`, or `None` if `row >= nrows`.
    #[inline]
    #[must_use]
    pub fn row_entries(&self, row: usize) -> Option<(&'a [u32], &'a [T])> {
        let entries = self.row_range(row)?;
        Some((&self.indices[entries.clone()], &self.values[entries]))
    }

    /// Binary-search lookup of an explicitly stored entry at `(row, col)`.
    ///
    /// Returns `Some(value)` preserving the exact stored bit pattern (including `NaN` payloads
    /// and signed zeros) when `(row, col)` is explicitly stored, or `None` if it is an implicit
    /// zero or out of bounds.
    #[inline]
    #[must_use]
    pub fn get(&self, row: usize, col: usize) -> Option<T> {
        if row >= self.nrows || col >= self.ncols {
            return None;
        }
        let target = u32::try_from(col).ok()?;
        let (cols, vals) = self.row_entries(row)?;
        let pos = cols.binary_search(&target).ok()?;
        vals.get(pos).copied()
    }

    /// Scatter this CSR storage into a caller-provided row-major `f64` dense buffer of length
    /// `nrows * ncols`, widening stored entries with [`Float::to_f64`] and filling all omitted
    /// entries with `+0.0`.
    ///
    /// Performs zero heap allocations and leaves `dst` unmodified on validation error.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidInput`] if `nrows * ncols` overflows `usize`, or
    /// [`Error::DimensionMismatch`] if `dst.len() != nrows * ncols`.
    pub fn to_dense_row_major_f64_into(&self, dst: &mut [f64]) -> Result<()> {
        crate::validate::check_slice_shape(dst.len(), self.nrows, self.ncols)?;
        if self.is_empty() {
            return Ok(());
        }
        dst.fill(0.0);
        for row in 0..self.nrows {
            if let Some((cols, vals)) = self.row_entries(row) {
                let row_offset = row * self.ncols;
                for (&col, &val) in cols.iter().zip(vals.iter()) {
                    dst[row_offset + (col as usize)] = val.to_f64();
                }
            }
        }
        Ok(())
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
#[doc(hidden)]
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
        assert!(empty.is_empty());
        assert_eq!(empty.slice_rows(0..0).unwrap().base_offset(), usize::MAX);
        let empty_cols = View::new(2, 0, &[3, 3, 3], &[], &[]).unwrap();
        assert!(empty_cols.is_empty());
        let non_empty = View::new(1, 2, &[0, 0], &[], &[]).unwrap();
        assert!(!non_empty.is_empty());
    }

    #[test]
    fn row_range_get_and_to_dense_row_major_f64_into_handle_nonzero_base_and_errors() {
        const PTRS: [usize; 5] = [10, 12, 12, 14, 15];
        const COLS: [u32; 5] = [0, 2, 1, 3, 2];
        const VALS: [f32; 5] = [1.5, -0.0, f32::NAN, 4.25, f32::NEG_INFINITY];

        let full = CsrStorage::new(4, 4, &PTRS, &COLS, &VALS).unwrap();
        assert_eq!(full.base_offset(), 10);
        assert_eq!(full.row_range(0), Some(0..2));
        assert_eq!(full.row_range(1), Some(2..2));
        assert_eq!(full.row_range(2), Some(2..4));
        assert_eq!(full.row_range(3), Some(4..5));
        assert_eq!(full.row_range(4), None);

        // Sliced view with nonzero base_offset == 12.
        let sub = full.slice_rows(1..4).unwrap();
        assert_eq!(sub.base_offset(), 12);
        assert_eq!(sub.row_range(0), Some(0..0));
        assert_eq!(sub.row_range(1), Some(0..2));
        assert_eq!(sub.row_range(2), Some(2..3));
        assert_eq!(sub.row_range(3), None);

        // Binary-search get hits, misses, out-of-bounds, and > u32::MAX column.
        assert_eq!(sub.get(0, 0), None);
        assert!(sub.get(1, 1).unwrap().is_nan());
        assert_eq!(sub.get(1, 3), Some(4.25));
        assert_eq!(sub.get(1, 2), None);
        assert_eq!(sub.get(2, 2), Some(f32::NEG_INFINITY));
        assert_eq!(sub.get(3, 0), None);
        assert_eq!(sub.get(0, 4), None);
        assert_eq!(sub.get(0, usize::MAX), None);

        // Const evaluation of base_offset and row_range.
        const C_SUB: CsrStorage<'static, f32> = CsrStorage {
            nrows: 3,
            ncols: 4,
            indptr: &[12, 12, 14, 15],
            indices: &[1, 3, 2],
            values: &[f32::NAN, 4.25, f32::NEG_INFINITY],
        };
        const C_BASE: usize = C_SUB.base_offset();
        const C_RANGE: Option<core::ops::Range<usize>> = C_SUB.row_range(1);
        assert_eq!(C_BASE, 12);
        assert_eq!(C_RANGE, Some(0..2));

        let mut dense = [99.0_f64; 12];
        sub.to_dense_row_major_f64_into(&mut dense).unwrap();
        // Row 0 of sub: all implicit +0.0
        for &v in &dense[0..4] {
            assert_eq!(v.to_bits(), 0.0_f64.to_bits());
        }
        // Row 1 of sub: (1, 1)=NaN, (1, 3)=4.25, others +0.0
        assert_eq!(dense[4].to_bits(), 0.0_f64.to_bits());
        assert!(dense[5].is_nan());
        assert_eq!(dense[6].to_bits(), 0.0_f64.to_bits());
        assert_eq!(dense[7], 4.25);
        // Row 2 of sub: (2, 2)=-Inf, others +0.0
        assert_eq!(dense[8].to_bits(), 0.0_f64.to_bits());
        assert_eq!(dense[9].to_bits(), 0.0_f64.to_bits());
        assert_eq!(dense[10], f64::NEG_INFINITY);
        assert_eq!(dense[11].to_bits(), 0.0_f64.to_bits());

        // Preserves exact f64 NaN payload & -0.0 in to_dense_row_major_f64_into.
        let custom_nan = f64::from_bits(0x7ff8_0000_0000_1234);
        let f64_vals = [-0.0_f64, custom_nan];
        let f64_csr = CsrStorage::new(1, 3, &[5, 7], &[0, 2], &f64_vals).unwrap();
        let mut f64_dense = [7.0_f64; 3];
        f64_csr.to_dense_row_major_f64_into(&mut f64_dense).unwrap();
        assert_eq!(f64_dense[0].to_bits(), (-0.0_f64).to_bits());
        assert_eq!(f64_dense[1].to_bits(), 0.0_f64.to_bits());
        assert_eq!(f64_dense[2].to_bits(), custom_nan.to_bits());

        // Shape mismatch leaves dst untouched; overflow fails closed with InvalidInput.
        let mut sentinel = [42.0_f64; 5];
        assert!(matches!(
            sub.to_dense_row_major_f64_into(&mut sentinel),
            Err(Error::DimensionMismatch {
                expected: 12,
                actual: 5,
                ..
            })
        ));
        assert_eq!(sentinel, [42.0; 5]);

        let huge = CsrStorage::<f64>::new(2, usize::MAX, &[0, 0, 0], &[], &[]).unwrap();
        assert!(matches!(
            huge.to_dense_row_major_f64_into(&mut []),
            Err(Error::InvalidInput { .. })
        ));

        let empty = CsrStorage::<f64>::new(0, 5, &[3], &[], &[]).unwrap();
        empty.to_dense_row_major_f64_into(&mut []).unwrap();
    }
}
