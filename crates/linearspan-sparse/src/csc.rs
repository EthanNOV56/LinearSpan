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

    /// Construct the upper-triangular `(n + m) × (n + m)` CSC representation
    ///
    /// ```text
    /// [ A_upper  B^T     ]
    /// [    0     C_upper ]
    /// ```
    ///
    /// of the symmetric `2 × 2` block matrix
    ///
    /// ```text
    /// [ A   B^T ]
    /// [ B   C   ]
    /// ```
    ///
    /// from an `n × n` upper-triangular block `a_upper`, an `m × n` off-diagonal block `b`, and
    /// an optional `m × m` upper-triangular block `c_upper` (`None` represents a zero `m × m`
    /// lower-right block).
    ///
    /// Finite numeric values from `a_upper`, `b`, and `c_upper` are preserved verbatim: columns
    /// `0..n` hold `a_upper`, and columns `n..n + m` hold `b^T` in rows `0..n` followed by
    /// `c_upper` (when present) in rows `n..n + m`, with strictly increasing row indices and no
    /// duplicates in every column. Because [`crate::amd_order_csc`] and
    /// [`crate::strict_lnz_for_order`] symmetrize their input sparsity pattern, passing the
    /// returned matrix produces identical fill-reducing permutations and symbolic nonzero counts
    /// to assembling the full symmetric block matrix.
    ///
    /// Boundary cases with `n == 0`, `m == 0`, empty blocks, or zero-nnz columns are supported.
    ///
    /// # Errors
    ///
    /// Returns:
    /// - [`Error::DimensionMismatch`] if `a_upper` is not square
    ///   (`a_upper.nrows() != a_upper.ncols()`), if `b.ncols() != a_upper.nrows()`, if `c_upper`
    ///   is `Some(c)` and `(c.nrows(), c.ncols()) != (b.nrows(), b.nrows())`, or if any input
    ///   view has inconsistent slice lengths,
    /// - [`Error::InvalidInput`] if `n + m`, `n + m + 1`, or the combined nonzero count
    ///   overflows `usize`, if `a_upper` or `c_upper` contains any lower-triangular entry
    ///   (`row > col`), or if any input view violates CSC offset monotonicity, row bounds, or
    ///   strictly increasing per-column row-index invariants,
    /// - [`Error::NonFiniteInput`] if any entry of `a_upper`, `b`, or `c_upper` is `NaN` or
    ///   infinite, or
    /// - [`Error::AllocationFailed`] if any output or scratch buffer cannot be allocated.
    pub fn from_symmetric_block_2x2_upper(
        a_upper: CscView<'_, f64>,
        b: CscView<'_, f64>,
        c_upper: Option<CscView<'_, f64>>,
    ) -> Result<Self> {
        let n = a_upper.nrows();
        if a_upper.ncols() != n {
            return Err(Error::DimensionMismatch {
                context: "CscMat::from_symmetric_block_2x2_upper a_upper must be square".to_owned(),
                expected: n,
                actual: a_upper.ncols(),
            });
        }
        if b.ncols() != n {
            return Err(Error::DimensionMismatch {
                context: "CscMat::from_symmetric_block_2x2_upper off-diagonal block b column count"
                    .to_owned(),
                expected: n,
                actual: b.ncols(),
            });
        }
        let m = b.nrows();
        if let Some(c) = c_upper {
            if c.nrows() != m {
                return Err(Error::DimensionMismatch {
                    context: "CscMat::from_symmetric_block_2x2_upper c_upper row count".to_owned(),
                    expected: m,
                    actual: c.nrows(),
                });
            }
            if c.ncols() != m {
                return Err(Error::DimensionMismatch {
                    context: "CscMat::from_symmetric_block_2x2_upper c_upper column count"
                        .to_owned(),
                    expected: m,
                    actual: c.ncols(),
                });
            }
        }

        let dim = n.checked_add(m).ok_or_else(|| Error::InvalidInput {
            detail: format!("symmetric block matrix dimension {n} + {m} overflows usize"),
        })?;
        let ptr_len = dim.checked_add(1).ok_or_else(|| Error::InvalidInput {
            detail: "symmetric block matrix column count overflows usize when adding 1".to_owned(),
        })?;

        let a_nnz = validate_block_view_ptrs(a_upper, "a_upper")?;
        let b_nnz = validate_block_view_ptrs(b, "b")?;
        let c_nnz = match c_upper {
            Some(c) => validate_block_view_ptrs(c, "c_upper")?,
            None => 0,
        };
        let total_nnz = a_nnz
            .checked_add(b_nnz)
            .and_then(|ab| ab.checked_add(c_nnz))
            .ok_or_else(|| Error::InvalidInput {
                detail: format!(
                    "symmetric block matrix nonzero count {a_nnz} + {b_nnz} + {c_nnz} overflows usize"
                ),
            })?;

        validate_upper_block_entries(a_upper, n, "a_upper")?;
        if let Some(c) = c_upper {
            validate_upper_block_entries(c, m, "c_upper")?;
        }

        let mut col_ptr = crate::filled_vec(ptr_len, 0_usize)?;
        col_ptr[..=n].copy_from_slice(a_upper.col_ptr());

        let b_col_ptr = b.col_ptr();
        let b_row_idx = b.row_idx();
        let b_values = b.values();
        for col in 0..n {
            let start = b_col_ptr[col];
            let end = b_col_ptr[col + 1];
            let mut prev_row: Option<usize> = None;
            for (offset, (&row, &val)) in b_row_idx[start..end]
                .iter()
                .zip(&b_values[start..end])
                .enumerate()
            {
                if row >= m {
                    return Err(Error::InvalidInput {
                        detail: format!(
                            "b row index {row} out of bounds for nrows={m} in column {col}"
                        ),
                    });
                }
                if let Some(prev) = prev_row
                    && row <= prev
                {
                    return Err(Error::InvalidInput {
                        detail: format!(
                            "b row indices in column {col} are not strictly increasing: {prev} followed by {row}"
                        ),
                    });
                }
                if !val.is_finite() {
                    return Err(Error::NonFiniteInput {
                        name: "b".to_owned(),
                        index: start + offset,
                    });
                }
                prev_row = Some(row);
                col_ptr[n + 1 + row] += 1;
            }
        }

        if let Some(c) = c_upper
            && c_nnz > 0
        {
            let c_col_ptr = c.col_ptr();
            for j in 0..m {
                col_ptr[n + 1 + j] += c_col_ptr[j + 1] - c_col_ptr[j];
            }
        }

        let mut running = a_nnz;
        for slot in &mut col_ptr[n + 1..] {
            running += *slot;
            *slot = running;
        }

        let mut row_idx = crate::filled_vec(total_nnz, 0_usize)?;
        let mut values = crate::filled_vec(total_nnz, 0.0_f64)?;

        if a_nnz > 0 {
            row_idx[..a_nnz].copy_from_slice(a_upper.row_idx());
            values[..a_nnz].copy_from_slice(a_upper.values());
        }

        let write_cursor = if b_nnz > 0 {
            let mut cursor = crate::filled_vec(m, 0_usize)?;
            cursor.copy_from_slice(&col_ptr[n..dim]);
            // Iterating columns of `b` in strictly increasing order writes each column
            // `n + row` of `B^T` with strictly increasing row indices in `0..n` and zero
            // duplicates, leaving `cursor[j]` positioned right before the `C_upper` suffix.
            for col in 0..n {
                let start = b_col_ptr[col];
                let end = b_col_ptr[col + 1];
                for (&row, &val) in b_row_idx[start..end].iter().zip(&b_values[start..end]) {
                    let pos = cursor[row];
                    row_idx[pos] = col;
                    values[pos] = val;
                    cursor[row] = pos + 1;
                }
            }
            Some(cursor)
        } else {
            None
        };

        if let Some(c) = c_upper
            && c_nnz > 0
        {
            let c_col_ptr = c.col_ptr();
            let c_row_idx = c.row_idx();
            let c_values = c.values();
            for j in 0..m {
                let c_start = c_col_ptr[j];
                let c_end = c_col_ptr[j + 1];
                if c_start == c_end {
                    continue;
                }
                let dst_start = match write_cursor.as_ref() {
                    Some(cursor) => cursor[j],
                    None => col_ptr[n + j],
                };
                for (offset, (&row, &val)) in c_row_idx[c_start..c_end]
                    .iter()
                    .zip(&c_values[c_start..c_end])
                    .enumerate()
                {
                    row_idx[dst_start + offset] = n + row;
                    values[dst_start + offset] = val;
                }
            }
        }

        Ok(Self {
            nrows: dim,
            ncols: dim,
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

    /// Consume this matrix and return its raw owned components
    /// `(nrows, ncols, col_ptr, row_idx, values)` in $O(1)$ without copying or reallocating.
    ///
    /// The returned tuple matches the argument order of [`Self::new`], where:
    /// - `nrows` and `ncols` are the matrix dimensions,
    /// - `col_ptr` has length `ncols + 1` with `col_ptr[0] == 0` and non-decreasing offsets,
    /// - `row_idx` has length `col_ptr[ncols]` with strictly increasing in-bounds row indices
    ///   within each column, and
    /// - `values` has length `col_ptr[ncols]` containing finite `f64` entries.
    ///
    /// # Examples
    ///
    /// ```
    /// use linearspan_sparse::CscMat;
    ///
    /// let mat = CscMat::from_triplets(2, 2, &[(0, 0, 4.0), (1, 0, -1.0), (1, 1, 3.0)])?;
    /// let (nrows, ncols, col_ptr, row_idx, values) = mat.clone().into_parts();
    /// assert_eq!((nrows, ncols), (2, 2));
    /// assert_eq!(col_ptr, vec![0, 2, 3]);
    /// assert_eq!(row_idx, vec![0, 1, 1]);
    /// assert_eq!(values, vec![4.0, -1.0, 3.0]);
    /// assert_eq!(CscMat::new(nrows, ncols, col_ptr, row_idx, values)?, mat);
    /// # Ok::<(), linearspan_core::Error>(())
    /// ```
    #[inline]
    #[must_use]
    pub fn into_parts(self) -> (usize, usize, Vec<usize>, Vec<usize>, Vec<f64>) {
        (
            self.nrows,
            self.ncols,
            self.col_ptr,
            self.row_idx,
            self.values,
        )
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

/// Validate structural CSC pointer/slice lengths for symmetric block-builder inputs.
fn validate_block_view_ptrs(view: CscView<'_, f64>, label: &str) -> Result<usize> {
    let ncols = view.ncols();
    let expected_ptr_len = ncols.checked_add(1).ok_or_else(|| Error::InvalidInput {
        detail: format!("{label} column count overflows usize when adding 1"),
    })?;
    let col_ptr = view.col_ptr();
    if col_ptr.len() != expected_ptr_len {
        return Err(Error::DimensionMismatch {
            context: format!("{label} col_ptr length"),
            expected: expected_ptr_len,
            actual: col_ptr.len(),
        });
    }
    let first = *col_ptr.first().ok_or_else(|| Error::InvalidInput {
        detail: format!("{label} col_ptr cannot be empty"),
    })?;
    if first != 0 {
        return Err(Error::InvalidInput {
            detail: format!("{label} col_ptr[0] must be 0, got {first}"),
        });
    }
    for col in 0..ncols {
        let cur = col_ptr[col];
        let next = col_ptr[col + 1];
        if next < cur {
            return Err(Error::InvalidInput {
                detail: format!(
                    "{label} col_ptr is not non-decreasing at column {col}: {cur} > {next}"
                ),
            });
        }
    }
    let nnz = col_ptr[ncols];
    if view.row_idx().len() != nnz {
        return Err(Error::DimensionMismatch {
            context: format!("{label} row_idx length"),
            expected: nnz,
            actual: view.row_idx().len(),
        });
    }
    if view.values().len() != nnz {
        return Err(Error::DimensionMismatch {
            context: format!("{label} values length"),
            expected: nnz,
            actual: view.values().len(),
        });
    }
    Ok(nnz)
}

/// Validate upper-triangular (`row <= col`), strictly increasing, in-bounds, finite entries.
fn validate_upper_block_entries(view: CscView<'_, f64>, dim: usize, label: &str) -> Result<()> {
    let col_ptr = view.col_ptr();
    let row_idx = view.row_idx();
    let values = view.values();
    for col in 0..dim {
        let start = col_ptr[col];
        let end = col_ptr[col + 1];
        let mut prev_row: Option<usize> = None;
        for (offset, (&row, &val)) in row_idx[start..end]
            .iter()
            .zip(&values[start..end])
            .enumerate()
        {
            if row >= dim {
                return Err(Error::InvalidInput {
                    detail: format!(
                        "{label} row index {row} out of bounds for nrows={dim} in column {col}"
                    ),
                });
            }
            if row > col {
                return Err(Error::InvalidInput {
                    detail: format!(
                        "{label} contains lower-triangular entry ({row}, {col}); expected row <= col"
                    ),
                });
            }
            if let Some(prev) = prev_row
                && row <= prev
            {
                return Err(Error::InvalidInput {
                    detail: format!(
                        "{label} row indices in column {col} are not strictly increasing: {prev} followed by {row}"
                    ),
                });
            }
            if !val.is_finite() {
                return Err(Error::NonFiniteInput {
                    name: label.to_owned(),
                    index: start + offset,
                });
            }
            prev_row = Some(row);
        }
    }
    Ok(())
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

    #[test]
    fn csc_from_symmetric_block_2x2_upper_preserves_values_with_and_without_c() {
        let subnormal = f64::MIN_POSITIVE / 4.0;
        // 4x4 upper-triangular A with a zero-nnz column (col 1), an explicit 0.0,
        // a subnormal value, and a large finite value.
        let a_upper = CscMat::from_triplets(
            4,
            4,
            &[
                (0, 0, 2.5),
                (0, 2, -1.25),
                (2, 2, 0.0),
                (1, 3, subnormal),
                (3, 3, 1e150),
            ],
        )
        .unwrap();
        // 3x4 off-diagonal block B with an empty row (row 1) and an empty column (col 2).
        let b = CscMat::from_triplets(
            3,
            4,
            &[
                (0, 0, 1.0),
                (2, 0, -3.5),
                (0, 1, 4.25),
                (2, 3, 7.5),
                (0, 3, -0.5),
            ],
        )
        .unwrap();
        // 3x3 upper-triangular C with diagonal, strict upper, and empty column (col 1).
        let c_upper =
            CscMat::from_triplets(3, 3, &[(0, 0, -0.25), (0, 2, 3.25), (2, 2, -1.5)]).unwrap();

        // Case 1: c_upper = None (saddle-point zero lower-right block).
        let saddle =
            CscMat::from_symmetric_block_2x2_upper(a_upper.as_view(), b.as_view(), None).unwrap();
        assert_eq!(saddle.nrows(), 7);
        assert_eq!(saddle.ncols(), 7);
        assert_eq!(saddle.nnz(), a_upper.nnz() + b.nnz());
        let _ = CscView::new(
            saddle.nrows(),
            saddle.ncols(),
            saddle.col_ptr(),
            saddle.row_idx(),
            saddle.values(),
        )
        .unwrap();
        for row in 0..7 {
            for col in 0..7 {
                let expected = if row < 4 && col < 4 {
                    a_upper.get(row, col)
                } else if row < 4 && col >= 4 {
                    b.get(col - 4, row)
                } else {
                    None
                };
                assert_eq!(
                    saddle.get(row, col).map(f64::to_bits),
                    expected.map(f64::to_bits),
                    "saddle mismatch at ({row}, {col})"
                );
            }
        }
        assert_eq!(saddle.col_entries(5), Some((&[][..], &[][..])));
        assert_eq!(
            saddle.col_entries(4),
            Some((&[0_usize, 1, 3][..], &[1.0_f64, 4.25, -0.5][..]))
        );

        // Case 2: c_upper = Some(...) (regularized / general symmetric 2x2 block).
        let general = CscMat::from_symmetric_block_2x2_upper(
            a_upper.as_view(),
            b.as_view(),
            Some(c_upper.as_view()),
        )
        .unwrap();
        assert_eq!(general.nrows(), 7);
        assert_eq!(general.ncols(), 7);
        assert_eq!(general.nnz(), a_upper.nnz() + b.nnz() + c_upper.nnz());
        let _ = CscView::new(
            general.nrows(),
            general.ncols(),
            general.col_ptr(),
            general.row_idx(),
            general.values(),
        )
        .unwrap();
        for row in 0..7 {
            for col in 0..7 {
                let expected = if row < 4 && col < 4 {
                    a_upper.get(row, col)
                } else if row < 4 && col >= 4 {
                    b.get(col - 4, row)
                } else if row >= 4 && col >= 4 {
                    c_upper.get(row - 4, col - 4)
                } else {
                    None
                };
                assert_eq!(
                    general.get(row, col).map(f64::to_bits),
                    expected.map(f64::to_bits),
                    "general mismatch at ({row}, {col})"
                );
            }
        }
        // Column 4 concatenates B^T rows [0, 1, 3] with shifted C row [4].
        assert_eq!(
            general.col_entries(4),
            Some((&[0_usize, 1, 3, 4][..], &[1.0_f64, 4.25, -0.5, -0.25][..]))
        );
        // Column 5 has empty row 1 of B and empty col 1 of C.
        assert_eq!(general.col_entries(5), Some((&[][..], &[][..])));
        // Column 6 concatenates B^T rows [0, 3] with shifted C rows [4, 6].
        assert_eq!(
            general.col_entries(6),
            Some((&[0_usize, 3, 4, 6][..], &[-3.5_f64, 7.5, 3.25, -1.5][..]))
        );
    }

    #[test]
    fn csc_from_symmetric_block_2x2_upper_handles_empty_and_boundary_shapes() {
        // n = 0, m = 0 (with None and Some(0x0))
        let empty_0 = CscMat::zeros(0, 0).unwrap();
        for c in [None, Some(empty_0.as_view())] {
            let mat =
                CscMat::from_symmetric_block_2x2_upper(empty_0.as_view(), empty_0.as_view(), c)
                    .unwrap();
            assert_eq!(mat.nrows(), 0);
            assert_eq!(mat.ncols(), 0);
            assert_eq!(mat.nnz(), 0);
            assert_eq!(mat.col_ptr(), &[0]);
        }

        // n = 0, m = 3 (both c_upper = None and c_upper = Some(c))
        let b_0cols = CscMat::zeros(3, 0).unwrap();
        let mat_n0_none =
            CscMat::from_symmetric_block_2x2_upper(empty_0.as_view(), b_0cols.as_view(), None)
                .unwrap();
        assert_eq!(mat_n0_none.nrows(), 3);
        assert_eq!(mat_n0_none.ncols(), 3);
        assert_eq!(mat_n0_none.nnz(), 0);
        assert_eq!(mat_n0_none.col_ptr(), &[0, 0, 0, 0]);

        let c_3x3 = CscMat::from_triplets(3, 3, &[(0, 0, 2.0), (0, 2, -1.0), (2, 2, 4.0)]).unwrap();
        let mat_n0_c = CscMat::from_symmetric_block_2x2_upper(
            empty_0.as_view(),
            b_0cols.as_view(),
            Some(c_3x3.as_view()),
        )
        .unwrap();
        assert_eq!(mat_n0_c, c_3x3);

        // n = 3, m = 0
        let a = CscMat::from_triplets(3, 3, &[(0, 0, 1.0), (0, 2, -2.0), (2, 2, 3.0)]).unwrap();
        let b_0rows = CscMat::zeros(0, 3).unwrap();
        for c in [None, Some(empty_0.as_view())] {
            let mat_m0 =
                CscMat::from_symmetric_block_2x2_upper(a.as_view(), b_0rows.as_view(), c).unwrap();
            assert_eq!(mat_m0, a);
        }

        // Empty A (nnz = 0) with non-empty B and c_upper = None
        let a_zero = CscMat::zeros(3, 3).unwrap();
        let b = CscMat::from_triplets(2, 3, &[(0, 2, 5.0), (1, 0, -1.0), (1, 2, 2.0)]).unwrap();
        let mat_empty_a =
            CscMat::from_symmetric_block_2x2_upper(a_zero.as_view(), b.as_view(), None).unwrap();
        assert_eq!(mat_empty_a.nrows(), 5);
        assert_eq!(mat_empty_a.ncols(), 5);
        assert_eq!(mat_empty_a.nnz(), 3);
        assert_eq!(mat_empty_a.col_ptr(), &[0, 0, 0, 0, 1, 3]);
        assert_eq!(mat_empty_a.row_idx(), &[2, 0, 2]);
        assert_eq!(mat_empty_a.values(), &[5.0, -1.0, 2.0]);

        // Non-empty A and C with empty B (nnz = 0): exercises b_nnz == 0 + c_nnz > 0 path.
        let b_zero = CscMat::zeros(2, 3).unwrap();
        let c_2x2 =
            CscMat::from_triplets(2, 2, &[(0, 0, -1.0), (0, 1, 0.5), (1, 1, -2.0)]).unwrap();
        let mat_block_diag = CscMat::from_symmetric_block_2x2_upper(
            a.as_view(),
            b_zero.as_view(),
            Some(c_2x2.as_view()),
        )
        .unwrap();
        assert_eq!(mat_block_diag.nrows(), 5);
        assert_eq!(mat_block_diag.ncols(), 5);
        assert_eq!(mat_block_diag.nnz(), a.nnz() + c_2x2.nnz());
        assert_eq!(mat_block_diag.col_ptr(), &[0, 1, 1, 3, 4, 6]);
        assert_eq!(mat_block_diag.row_idx(), &[0, 0, 2, 3, 3, 4]);
        assert_eq!(mat_block_diag.values(), &[1.0, -2.0, 3.0, -1.0, 0.5, -2.0]);
    }

    #[test]
    fn csc_from_symmetric_block_2x2_upper_rejects_invalid_inputs_and_overflow() {
        let a_rect = CscMat::zeros(2, 3).unwrap();
        let b_2x2 = CscMat::zeros(2, 2).unwrap();
        assert!(matches!(
            CscMat::from_symmetric_block_2x2_upper(a_rect.as_view(), b_2x2.as_view(), None),
            Err(Error::DimensionMismatch {
                expected: 2,
                actual: 3,
                ..
            })
        ));

        let a_3x3 = CscMat::zeros(3, 3).unwrap();
        assert!(matches!(
            CscMat::from_symmetric_block_2x2_upper(a_3x3.as_view(), b_2x2.as_view(), None),
            Err(Error::DimensionMismatch {
                expected: 3,
                actual: 2,
                ..
            })
        ));

        // Mismatched or non-square c_upper dimensions.
        let b_2x3 = CscMat::zeros(2, 3).unwrap();
        let c_3x3 = CscMat::zeros(3, 3).unwrap();
        let c_2x3 = CscMat::zeros(2, 3).unwrap();
        assert!(matches!(
            CscMat::from_symmetric_block_2x2_upper(
                a_3x3.as_view(),
                b_2x3.as_view(),
                Some(c_3x3.as_view())
            ),
            Err(Error::DimensionMismatch {
                expected: 2,
                actual: 3,
                ..
            })
        ));
        assert!(matches!(
            CscMat::from_symmetric_block_2x2_upper(
                a_3x3.as_view(),
                b_2x3.as_view(),
                Some(c_2x3.as_view())
            ),
            Err(Error::DimensionMismatch {
                expected: 2,
                actual: 3,
                ..
            })
        ));

        // Lower-triangular entry in a_upper or c_upper must be rejected.
        let a_lower = CscMat::from_triplets(3, 3, &[(0, 0, 1.0), (2, 1, 0.5)]).unwrap();
        let b_1x3 = CscMat::zeros(1, 3).unwrap();
        assert!(matches!(
            CscMat::from_symmetric_block_2x2_upper(a_lower.as_view(), b_1x3.as_view(), None),
            Err(Error::InvalidInput { .. })
        ));
        let c_lower = CscMat::from_triplets(2, 2, &[(0, 0, 1.0), (1, 0, -0.5)]).unwrap();
        assert!(matches!(
            CscMat::from_symmetric_block_2x2_upper(
                a_3x3.as_view(),
                b_2x3.as_view(),
                Some(c_lower.as_view())
            ),
            Err(Error::InvalidInput { .. })
        ));

        // Defense-in-depth: non-finite values in a_upper, b, or c_upper fail closed.
        let a_nan = CscView {
            nrows: 2,
            ncols: 2,
            col_ptr: &[0, 1, 2],
            row_idx: &[0, 1],
            values: &[1.0, f64::NAN],
        };
        assert!(matches!(
            CscMat::from_symmetric_block_2x2_upper(a_nan, b_2x2.as_view(), None),
            Err(Error::NonFiniteInput { name, index: 1 }) if name == "a_upper"
        ));

        let a_valid = CscMat::zeros(2, 2).unwrap();
        let b_inf = CscView {
            nrows: 2,
            ncols: 2,
            col_ptr: &[0, 1, 2],
            row_idx: &[0, 1],
            values: &[2.0, f64::NEG_INFINITY],
        };
        assert!(matches!(
            CscMat::from_symmetric_block_2x2_upper(a_valid.as_view(), b_inf, None),
            Err(Error::NonFiniteInput { name, index: 1 }) if name == "b"
        ));

        let c_nan = CscView {
            nrows: 2,
            ncols: 2,
            col_ptr: &[0, 1, 2],
            row_idx: &[0, 1],
            values: &[2.0, f64::NAN],
        };
        assert!(matches!(
            CscMat::from_symmetric_block_2x2_upper(a_valid.as_view(), b_2x2.as_view(), Some(c_nan)),
            Err(Error::NonFiniteInput { name, index: 1 }) if name == "c_upper"
        ));

        // Defense-in-depth: unsorted/duplicate rows in b fail closed with InvalidInput.
        let b_unsorted = CscView {
            nrows: 3,
            ncols: 2,
            col_ptr: &[0, 2, 2],
            row_idx: &[2, 1],
            values: &[1.0, 2.0],
        };
        assert!(matches!(
            CscMat::from_symmetric_block_2x2_upper(a_valid.as_view(), b_unsorted, None),
            Err(Error::InvalidInput { .. })
        ));

        // usize::MAX dimension overflows (n + m and n + m + 1) and oversized allocation.
        let a_1x1 = CscMat::zeros(1, 1).unwrap();
        let b_max = CscView::new(usize::MAX, 1, &[0, 0], &[], &[]).unwrap();
        assert!(matches!(
            CscMat::from_symmetric_block_2x2_upper(a_1x1.as_view(), b_max, None),
            Err(Error::InvalidInput { .. })
        ));

        let b_max_m1 = CscView::new(usize::MAX - 1, 1, &[0, 0], &[], &[]).unwrap();
        assert!(matches!(
            CscMat::from_symmetric_block_2x2_upper(a_1x1.as_view(), b_max_m1, None),
            Err(Error::InvalidInput { .. })
        ));

        let a_0x0 = CscMat::zeros(0, 0).unwrap();
        let b_max_0 = CscView::new(usize::MAX, 0, &[0], &[], &[]).unwrap();
        assert!(matches!(
            CscMat::from_symmetric_block_2x2_upper(a_0x0.as_view(), b_max_0, None),
            Err(Error::InvalidInput { .. })
        ));

        let b_huge = CscView::new(usize::MAX - 2, 1, &[0, 0], &[], &[]).unwrap();
        assert!(matches!(
            CscMat::from_symmetric_block_2x2_upper(a_1x1.as_view(), b_huge, None),
            Err(Error::AllocationFailed { .. })
        ));
    }

    #[test]
    fn csc_into_parts_is_zero_copy_and_roundtrips_through_new() {
        let mat = CscMat::from_triplets(
            3,
            4,
            &[(2, 0, -1.5), (0, 0, 4.0), (1, 2, 2.25), (0, 3, 7.0)],
        )
        .unwrap();
        let expected = mat.clone();
        let ptr_col_ptr = mat.col_ptr().as_ptr();
        let ptr_row_idx = mat.row_idx().as_ptr();
        let ptr_values = mat.values().as_ptr();

        let (nrows, ncols, col_ptr, row_idx, values) = mat.into_parts();
        assert_eq!((nrows, ncols), (3, 4));
        assert_eq!(col_ptr.as_ptr(), ptr_col_ptr);
        assert_eq!(row_idx.as_ptr(), ptr_row_idx);
        assert_eq!(values.as_ptr(), ptr_values);
        assert_eq!(col_ptr, &[0, 2, 2, 3, 4]);
        assert_eq!(row_idx, &[0, 2, 1, 0]);
        assert_eq!(values, &[4.0, -1.5, 2.25, 7.0]);

        let rebuilt = CscMat::new(nrows, ncols, col_ptr, row_idx, values).unwrap();
        assert_eq!(rebuilt, expected);
        assert_eq!(rebuilt.col_ptr().as_ptr(), ptr_col_ptr);
        assert_eq!(rebuilt.row_idx().as_ptr(), ptr_row_idx);
        assert_eq!(rebuilt.values().as_ptr(), ptr_values);

        // Empty 0 x 0 and zero-nnz rectangular cases round-trip cleanly.
        for (r, c) in [(0, 0), (3, 0), (0, 2)] {
            let empty = CscMat::zeros(r, c).unwrap();
            let expected_empty = empty.clone();
            let empty_ptr = empty.col_ptr().as_ptr();
            let (nr, nc, cp, ri, vals) = empty.into_parts();
            assert_eq!((nr, nc), (r, c));
            assert_eq!(cp.as_ptr(), empty_ptr);
            assert_eq!(cp, vec![0; c + 1]);
            assert!(ri.is_empty());
            assert!(vals.is_empty());
            assert_eq!(CscMat::new(nr, nc, cp, ri, vals).unwrap(), expected_empty);
        }
    }
}
