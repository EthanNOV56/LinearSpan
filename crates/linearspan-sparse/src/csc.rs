//! Compressed Sparse Column (CSC) zero-copy views and owned containers.

use linearspan_core::{Error, Float, Result};

use crate::{SparseCholesky, validate_finite_slice};

/// Zero-copy Compressed Sparse Column (CSC) view over borrowed slices.
///
/// Column `j` stores strictly increasing row indices in `row_idx[col_ptr[j]..col_ptr[j + 1]]`
/// paired with finite values in `values[col_ptr[j]..col_ptr[j + 1]]`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CscView<'a, T: Float> {
    nrows: usize,
    ncols: usize,
    col_ptr: &'a [usize],
    row_idx: &'a [usize],
    values: &'a [T],
}

impl<'a, T: Float> CscView<'a, T> {
    /// Construct a validated zero-copy CSC view.
    ///
    /// # Errors
    ///
    /// Returns an error if:
    /// - `ncols + 1` overflows or `col_ptr.len() != ncols + 1`,
    /// - `col_ptr[0] != 0` or `col_ptr` is not monotonically non-decreasing,
    /// - `row_idx.len()` or `values.len()` does not match `col_ptr[ncols]`,
    /// - any row index is `>= nrows`,
    /// - row indices within any column are not strictly increasing, or
    /// - any value in `values` is `NaN` or infinite.
    pub fn new(
        nrows: usize,
        ncols: usize,
        col_ptr: &'a [usize],
        row_idx: &'a [usize],
        values: &'a [T],
    ) -> Result<Self> {
        let expected_ptr_len = ncols.checked_add(1).ok_or_else(|| Error::InvalidInput {
            detail: "CSC column count overflows usize when adding 1".to_owned(),
        })?;
        if col_ptr.len() != expected_ptr_len {
            return Err(Error::DimensionMismatch {
                context: "CSC col_ptr length".to_owned(),
                expected: expected_ptr_len,
                actual: col_ptr.len(),
            });
        }
        let first = *col_ptr.first().ok_or_else(|| Error::InvalidInput {
            detail: "CSC col_ptr cannot be empty".to_owned(),
        })?;
        if first != 0 {
            return Err(Error::InvalidInput {
                detail: format!("CSC col_ptr[0] must be 0, got {first}"),
            });
        }

        for col in 0..ncols {
            let cur = col_ptr
                .get(col)
                .copied()
                .ok_or_else(|| Error::InvalidInput {
                    detail: "CSC col_ptr index out of bounds".to_owned(),
                })?;
            let next = col_ptr
                .get(col + 1)
                .copied()
                .ok_or_else(|| Error::InvalidInput {
                    detail: "CSC col_ptr index out of bounds".to_owned(),
                })?;
            if next < cur {
                return Err(Error::InvalidInput {
                    detail: format!(
                        "CSC col_ptr is not non-decreasing at column {col}: {cur} > {next}"
                    ),
                });
            }
        }

        let nnz = *col_ptr.last().ok_or_else(|| Error::InvalidInput {
            detail: "CSC col_ptr cannot be empty".to_owned(),
        })?;
        if row_idx.len() != nnz {
            return Err(Error::DimensionMismatch {
                context: "CSC row_idx length".to_owned(),
                expected: nnz,
                actual: row_idx.len(),
            });
        }
        if values.len() != nnz {
            return Err(Error::DimensionMismatch {
                context: "CSC values length".to_owned(),
                expected: nnz,
                actual: values.len(),
            });
        }

        for col in 0..ncols {
            let start = col_ptr
                .get(col)
                .copied()
                .ok_or_else(|| Error::InvalidInput {
                    detail: "CSC col_ptr index out of bounds".to_owned(),
                })?;
            let end = col_ptr
                .get(col + 1)
                .copied()
                .ok_or_else(|| Error::InvalidInput {
                    detail: "CSC col_ptr index out of bounds".to_owned(),
                })?;

            let col_rows = row_idx.get(start..end).ok_or_else(|| Error::InvalidInput {
                detail: "CSC row_idx slice out of bounds".to_owned(),
            })?;
            let col_vals = values.get(start..end).ok_or_else(|| Error::InvalidInput {
                detail: "CSC values slice out of bounds".to_owned(),
            })?;

            let mut prev_row: Option<usize> = None;
            for (offset, (&row, &val)) in col_rows.iter().zip(col_vals.iter()).enumerate() {
                if row >= nrows {
                    return Err(Error::InvalidInput {
                        detail: format!(
                            "CSC row index {row} out of bounds for nrows={nrows} in column {col}"
                        ),
                    });
                }
                if let Some(prev) = prev_row
                    && row <= prev
                {
                    return Err(Error::InvalidInput {
                        detail: format!(
                            "CSC row indices in column {col} are not strictly increasing: {prev} followed by {row}"
                        ),
                    });
                }
                if !val.is_finite_val() {
                    return Err(Error::NonFiniteInput {
                        name: "values".to_owned(),
                        index: start + offset,
                    });
                }
                prev_row = Some(row);
            }
        }

        Ok(Self {
            nrows,
            ncols,
            col_ptr,
            row_idx,
            values,
        })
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
    pub const fn nnz(&self) -> usize {
        self.values.len()
    }

    /// Returns `true` if either dimension is zero.
    #[inline]
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.nrows == 0 || self.ncols == 0
    }

    /// Column-pointer slice (length `ncols + 1`).
    #[inline]
    #[must_use]
    pub const fn col_ptr(&self) -> &'a [usize] {
        self.col_ptr
    }

    /// Row-index slice (length `nnz`).
    #[inline]
    #[must_use]
    pub const fn row_idx(&self) -> &'a [usize] {
        self.row_idx
    }

    /// Stored values slice (length `nnz`).
    #[inline]
    #[must_use]
    pub const fn values(&self) -> &'a [T] {
        self.values
    }

    /// Borrow `(row_indices, values)` for `col`, or `None` if `col >= ncols`.
    #[inline]
    #[must_use]
    pub fn col_entries(&self, col: usize) -> Option<(&'a [usize], &'a [T])> {
        if col >= self.ncols {
            return None;
        }
        let start = *self.col_ptr.get(col)?;
        let end = *self.col_ptr.get(col + 1)?;
        Some((self.row_idx.get(start..end)?, self.values.get(start..end)?))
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
        let (rows, vals) = self.col_entries(col)?;
        let pos = rows.binary_search(&row).ok()?;
        vals.get(pos).copied()
    }

    /// Lookup entry `(row, col)`, returning `T::ZERO` for implicit zeros (or out-of-bounds).
    #[inline]
    #[must_use]
    pub fn get_or_zero(&self, row: usize, col: usize) -> T {
        self.get(row, col).unwrap_or(T::ZERO)
    }

    /// Materialize this sparse matrix into a dense column-major buffer of length `nrows * ncols`.
    ///
    /// Entry `(row, col)` is placed at index `col * nrows + row`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidInput`] if `nrows * ncols` overflows `usize`,
    /// or [`Error::AllocationFailed`] if the dense buffer cannot be allocated.
    pub fn to_dense_col_major(&self) -> Result<Vec<T>> {
        let len = self
            .nrows
            .checked_mul(self.ncols)
            .ok_or_else(|| Error::InvalidInput {
                detail: format!(
                    "dense buffer size {}x{} overflows usize",
                    self.nrows, self.ncols
                ),
            })?;
        let mut out = crate::filled_vec(len, T::ZERO)?;
        for col in 0..self.ncols {
            let col_offset = col * self.nrows;
            if let Some((rows, vals)) = self.col_entries(col) {
                for (&row, &val) in rows.iter().zip(vals.iter()) {
                    if let Some(slot) = out.get_mut(col_offset + row) {
                        *slot = val;
                    }
                }
            }
        }
        Ok(out)
    }

    /// Materialize this sparse matrix into a dense row-major buffer of length `nrows * ncols`.
    ///
    /// Entry `(row, col)` is placed at index `row * ncols + col`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidInput`] if `nrows * ncols` overflows `usize`,
    /// or [`Error::AllocationFailed`] if the dense buffer cannot be allocated.
    pub fn to_dense_row_major(&self) -> Result<Vec<T>> {
        let len = self
            .nrows
            .checked_mul(self.ncols)
            .ok_or_else(|| Error::InvalidInput {
                detail: format!(
                    "dense buffer size {}x{} overflows usize",
                    self.nrows, self.ncols
                ),
            })?;
        let mut out = crate::filled_vec(len, T::ZERO)?;
        for col in 0..self.ncols {
            if let Some((rows, vals)) = self.col_entries(col) {
                for (&row, &val) in rows.iter().zip(vals.iter()) {
                    if let Some(slot) = out.get_mut(row * self.ncols + col) {
                        *slot = val;
                    }
                }
            }
        }
        Ok(out)
    }
}

/// Owned `f64` Compressed Sparse Column (CSC) matrix container.
#[derive(Debug, Clone, PartialEq)]
pub struct CscMat {
    nrows: usize,
    ncols: usize,
    col_ptr: Vec<usize>,
    row_idx: Vec<usize>,
    values: Vec<f64>,
}

impl CscMat {
    /// Construct a validated owned CSC matrix from raw buffers.
    ///
    /// # Errors
    ///
    /// Enforces all structural, bounds, ordering, and finiteness invariants of [`CscView::new`].
    pub fn new(
        nrows: usize,
        ncols: usize,
        col_ptr: Vec<usize>,
        row_idx: Vec<usize>,
        values: Vec<f64>,
    ) -> Result<Self> {
        let _ = CscView::new(nrows, ncols, &col_ptr, &row_idx, &values)?;
        Ok(Self {
            nrows,
            ncols,
            col_ptr,
            row_idx,
            values,
        })
    }

    /// Construct an all-zero CSC matrix with shape `(nrows, ncols)` and `nnz == 0`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidInput`] if `ncols + 1` overflows `usize`,
    /// or [`Error::AllocationFailed`] if the pointer array cannot be allocated.
    pub fn zeros(nrows: usize, ncols: usize) -> Result<Self> {
        let len = ncols.checked_add(1).ok_or_else(|| Error::InvalidInput {
            detail: "CSC column count overflows usize when adding 1".to_owned(),
        })?;
        Ok(Self {
            nrows,
            ncols,
            col_ptr: crate::filled_vec(len, 0)?,
            row_idx: Vec::new(),
            values: Vec::new(),
        })
    }

    /// Construct an owned CSC matrix from `(row, col, value)` triplets.
    ///
    /// Duplicate `(row, col)` coordinates are summed deterministically in their original
    /// input order. Explicit zero entries (including duplicates that sum to `0.0`) are
    /// retained in the sparsity pattern.
    ///
    /// # Errors
    ///
    /// Returns:
    /// - [`Error::InvalidInput`] if `ncols + 1` overflows or any triplet coordinate is out of bounds,
    /// - [`Error::AllocationFailed`] if the column pointer array cannot be allocated,
    /// - [`Error::NonFiniteInput`] if any triplet value is `NaN` or infinite, or
    /// - [`Error::NumericalInstability`] if summing duplicate triplets overflows to a non-finite value.
    pub fn from_triplets(
        nrows: usize,
        ncols: usize,
        triplets: &[(usize, usize, f64)],
    ) -> Result<Self> {
        if triplets.is_empty() {
            return Self::zeros(nrows, ncols);
        }
        let ptr_len = ncols.checked_add(1).ok_or_else(|| Error::InvalidInput {
            detail: "CSC column count overflows usize when adding 1".to_owned(),
        })?;

        for (index, &(row, col, val)) in triplets.iter().enumerate() {
            if row >= nrows || col >= ncols {
                return Err(Error::InvalidInput {
                    detail: format!(
                        "triplet {index} has out-of-bounds index ({row}, {col}) for shape ({nrows}, {ncols})"
                    ),
                });
            }
            if !val.is_finite() {
                return Err(Error::NonFiniteInput {
                    name: "triplets".to_owned(),
                    index,
                });
            }
        }

        let mut col_ptr = crate::filled_vec(ptr_len, 0_usize)?;
        let mut sorted = triplets.to_vec();
        // `sort_by_key` is guaranteed stable, preserving exact input order for duplicate keys.
        sorted.sort_by_key(|&(row, col, _)| (col, row));

        let mut row_idx = Vec::with_capacity(sorted.len());
        let mut values = Vec::with_capacity(sorted.len());

        let mut iter = sorted.into_iter();
        if let Some((mut cur_row, mut cur_col, mut cur_val)) = iter.next() {
            for (row, col, val) in iter {
                if row == cur_row && col == cur_col {
                    cur_val += val;
                    if !cur_val.is_finite() {
                        return Err(Error::NumericalInstability {
                            detail: format!(
                                "summing duplicate triplets at ({cur_row}, {cur_col}) overflowed"
                            ),
                        });
                    }
                } else {
                    if let Some(count) = col_ptr.get_mut(cur_col + 1) {
                        *count += 1;
                    }
                    row_idx.push(cur_row);
                    values.push(cur_val);
                    cur_row = row;
                    cur_col = col;
                    cur_val = val;
                }
            }
            if let Some(count) = col_ptr.get_mut(cur_col + 1) {
                *count += 1;
            }
            row_idx.push(cur_row);
            values.push(cur_val);
        }

        let mut running = 0_usize;
        for slot in &mut col_ptr {
            running += *slot;
            *slot = running;
        }

        Ok(Self {
            nrows,
            ncols,
            col_ptr,
            row_idx,
            values,
        })
    }

    /// Borrow this matrix as a zero-copy [`CscView`].
    #[inline]
    #[must_use]
    pub fn as_view(&self) -> CscView<'_, f64> {
        CscView {
            nrows: self.nrows,
            ncols: self.ncols,
            col_ptr: &self.col_ptr,
            row_idx: &self.row_idx,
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

    /// Column-pointer slice (length `ncols + 1`).
    #[inline]
    #[must_use]
    pub fn col_ptr(&self) -> &[usize] {
        &self.col_ptr
    }

    /// Row-index slice (length `nnz`).
    #[inline]
    #[must_use]
    pub fn row_idx(&self) -> &[usize] {
        &self.row_idx
    }

    /// Stored values slice (length `nnz`).
    #[inline]
    #[must_use]
    pub fn values(&self) -> &[f64] {
        &self.values
    }

    /// Borrow `(row_indices, values)` for `col`, or `None` if `col >= ncols`.
    #[inline]
    #[must_use]
    pub fn col_entries(&self, col: usize) -> Option<(&[usize], &[f64])> {
        self.as_view().col_entries(col)
    }

    /// Binary-search lookup of an explicitly stored entry at `(row, col)`.
    #[inline]
    #[must_use]
    pub fn get(&self, row: usize, col: usize) -> Option<f64> {
        self.as_view().get(row, col)
    }

    /// Lookup entry `(row, col)`, returning `0.0` for implicit zeros.
    #[inline]
    #[must_use]
    pub fn get_or_zero(&self, row: usize, col: usize) -> f64 {
        self.as_view().get_or_zero(row, col)
    }

    /// Materialize this sparse matrix into a dense column-major `Vec<f64>` of length `nrows * ncols`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidInput`] if `nrows * ncols` overflows `usize`,
    /// or [`Error::AllocationFailed`] if the dense buffer cannot be allocated.
    pub fn to_dense_col_major(&self) -> Result<Vec<f64>> {
        self.as_view().to_dense_col_major()
    }

    /// Materialize this sparse matrix into a dense row-major `Vec<f64>` of length `nrows * ncols`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidInput`] if `nrows * ncols` overflows `usize`,
    /// or [`Error::AllocationFailed`] if the dense buffer cannot be allocated.
    pub fn to_dense_row_major(&self) -> Result<Vec<f64>> {
        self.as_view().to_dense_row_major()
    }

    /// Solve a symmetric positive definite linear system $A x = b$ via AMD-ordered
    /// simplicial sparse Cholesky factorization ($P D A D P^\top = L L^\top$).
    ///
    /// Only the lower triangular part (`row >= col`) of `self` is accessed, so both
    /// full symmetric and lower-triangular CSC matrices are accepted identically.
    ///
    /// For solving multiple right-hand sides against the same matrix, factor once with
    /// [`SparseCholesky::factor`] and reuse [`SparseCholesky::solve_into`].
    ///
    /// # Errors
    ///
    /// Returns:
    /// - [`Error::DimensionMismatch`] if `self` is not square or `b.len() != self.nrows()`,
    /// - [`Error::NonFiniteInput`] if `b` contains `NaN` or infinite values,
    /// - [`Error::NotPositiveDefinite`] if `self` is not strictly positive definite, or
    /// - [`Error::NumericalInstability`] if factorization or back-substitution overflows.
    pub fn solve_spd_cholesky(&self, b: &[f64]) -> Result<Vec<f64>> {
        let n = self.nrows();
        if self.ncols() != n {
            return Err(Error::DimensionMismatch {
                context: "CscMat::solve_spd_cholesky matrix must be square".to_owned(),
                expected: n,
                actual: self.ncols(),
            });
        }
        if b.len() != n {
            return Err(Error::DimensionMismatch {
                context: "CscMat::solve_spd_cholesky right-hand side b".to_owned(),
                expected: n,
                actual: b.len(),
            });
        }
        validate_finite_slice(b, "b")?;

        let chol = SparseCholesky::factor(self)?;
        chol.solve(b)
    }
}

#[cfg(test)]
mod tests {
    use super::{CscMat, CscView};
    use linearspan_core::Error;

    #[test]
    fn csc_from_triplets_deterministic_duplicate_summing_and_dense_conversion() {
        let triplets = [
            (2, 1, 3.0),
            (0, 0, 1.0),
            (0, 0, 2.5),
            (1, 2, -4.0),
            (0, 0, 0.5),
            (2, 1, 1.25),
            (0, 2, 7.0),
        ];
        let mat = CscMat::from_triplets(3, 3, &triplets).unwrap();
        assert_eq!(mat.nrows(), 3);
        assert_eq!(mat.ncols(), 3);
        assert_eq!(mat.nnz(), 4);
        assert_eq!(mat.col_ptr(), &[0, 1, 2, 4]);
        assert_eq!(mat.row_idx(), &[0, 2, 0, 1]);
        assert_eq!(mat.values(), &[4.0, 4.25, 7.0, -4.0]);

        assert_eq!(mat.get(0, 0), Some(4.0));
        assert_eq!(mat.get(2, 1), Some(4.25));
        assert_eq!(mat.get(0, 2), Some(7.0));
        assert_eq!(mat.get(1, 2), Some(-4.0));
        assert_eq!(mat.get(1, 0), None);
        assert_eq!(mat.get_or_zero(1, 0), 0.0);

        let col_major = mat.to_dense_col_major().unwrap();
        assert_eq!(
            col_major,
            vec![
                4.0, 0.0, 0.0, // col 0
                0.0, 0.0, 4.25, // col 1
                7.0, -4.0, 0.0, // col 2
            ]
        );
        let row_major = mat.to_dense_row_major().unwrap();
        assert_eq!(
            row_major,
            vec![
                4.0, 0.0, 7.0, // row 0
                0.0, 0.0, -4.0, // row 1
                0.0, 4.25, 0.0, // row 2
            ]
        );
    }

    #[test]
    fn csc_duplicate_order_is_deterministic_under_non_associative_floats() {
        // (1e16 + 1.0) + (-1e16) == 0.0 while (1e16 + (-1e16)) + 1.0 == 1.0
        let a = CscMat::from_triplets(1, 1, &[(0, 0, 1e16), (0, 0, 1.0), (0, 0, -1e16)]).unwrap();
        let b = CscMat::from_triplets(1, 1, &[(0, 0, 1e16), (0, 0, -1e16), (0, 0, 1.0)]).unwrap();
        assert_eq!(a.get(0, 0), Some(0.0));
        assert_eq!(b.get(0, 0), Some(1.0));
    }

    #[test]
    fn csc_rejects_invalid_inputs_and_overflow() {
        assert!(matches!(
            CscMat::from_triplets(2, 2, &[(2, 0, 1.0)]),
            Err(Error::InvalidInput { .. })
        ));
        assert!(matches!(
            CscMat::from_triplets(2, 2, &[(0, 2, 1.0)]),
            Err(Error::InvalidInput { .. })
        ));
        assert!(matches!(
            CscMat::from_triplets(2, 2, &[(0, 0, 1.0), (1, 1, f64::INFINITY)]),
            Err(Error::NonFiniteInput { index: 1, .. })
        ));
        assert!(matches!(
            CscMat::from_triplets(1, 1, &[(0, 0, 1e308), (0, 0, 1e308)]),
            Err(Error::NumericalInstability { .. })
        ));
        // Non-zero col_ptr[0]
        assert!(matches!(
            CscView::new(2, 1, &[1, 1], &[], &[] as &[f64]),
            Err(Error::InvalidInput { .. })
        ));
        // Unsorted rows in column
        assert!(matches!(
            CscView::new(3, 1, &[0, 2], &[2, 1], &[1.0_f64, 2.0]),
            Err(Error::InvalidInput { .. })
        ));
    }
}
