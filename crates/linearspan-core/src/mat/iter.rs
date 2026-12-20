//! Zero-copy row and column iterators over [`MatRef`].

use core::iter::FusedIterator;

use crate::mat::MatRef;
use crate::scalar::Float;

#[inline]
fn row_view<'a, T: Float>(mat: MatRef<'a, T>, row: usize) -> MatRef<'a, T> {
    let ncols = mat.ncols();
    if ncols == 0 {
        return MatRef::from_raw_parts_safe(&[], 1, 0, mat.row_stride(), mat.col_stride());
    }
    let start = row * mat.row_stride();
    let span = (ncols - 1) * mat.col_stride() + 1;
    let slice = &mat.as_storage_slice()[start..start + span];
    MatRef::from_raw_parts_safe(slice, 1, ncols, mat.row_stride(), mat.col_stride())
}

#[inline]
fn col_view<'a, T: Float>(mat: MatRef<'a, T>, col: usize) -> MatRef<'a, T> {
    let nrows = mat.nrows();
    if nrows == 0 {
        return MatRef::from_raw_parts_safe(&[], 0, 1, mat.row_stride(), mat.col_stride());
    }
    let start = col * mat.col_stride();
    let span = (nrows - 1) * mat.row_stride() + 1;
    let slice = &mat.as_storage_slice()[start..start + span];
    MatRef::from_raw_parts_safe(slice, nrows, 1, mat.row_stride(), mat.col_stride())
}

/// Zero-copy iterator over the rows of a [`MatRef`], yielding each row as a `1 x ncols`
/// [`MatRef`] view.
///
/// Works uniformly across column-major, row-major, transposed, and strided submatrix views
/// without requiring trailing padding after the final row.
#[derive(Debug, Clone)]
pub struct RowIter<'a, T: Float> {
    mat: MatRef<'a, T>,
    front: usize,
    back: usize,
}

impl<'a, T: Float> Iterator for RowIter<'a, T> {
    type Item = MatRef<'a, T>;

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        if self.front >= self.back {
            return None;
        }
        let row = self.front;
        self.front += 1;
        Some(row_view(self.mat, row))
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        let rem = self.back - self.front;
        (rem, Some(rem))
    }

    #[inline]
    fn count(self) -> usize {
        self.back - self.front
    }

    #[inline]
    fn nth(&mut self, n: usize) -> Option<Self::Item> {
        let rem = self.back - self.front;
        if n >= rem {
            self.front = self.back;
            return None;
        }
        let row = self.front + n;
        self.front = row + 1;
        Some(row_view(self.mat, row))
    }
}

impl<T: Float> DoubleEndedIterator for RowIter<'_, T> {
    #[inline]
    fn next_back(&mut self) -> Option<Self::Item> {
        if self.front >= self.back {
            return None;
        }
        self.back -= 1;
        Some(row_view(self.mat, self.back))
    }

    #[inline]
    fn nth_back(&mut self, n: usize) -> Option<Self::Item> {
        let rem = self.back - self.front;
        if n >= rem {
            self.back = self.front;
            return None;
        }
        self.back -= n + 1;
        Some(row_view(self.mat, self.back))
    }
}

impl<T: Float> ExactSizeIterator for RowIter<'_, T> {
    #[inline]
    fn len(&self) -> usize {
        self.back - self.front
    }
}

impl<T: Float> FusedIterator for RowIter<'_, T> {}

/// Zero-copy iterator over the columns of a [`MatRef`], yielding each column as an `nrows x 1`
/// [`MatRef`] view.
///
/// Works uniformly across column-major, row-major, transposed, and strided submatrix views
/// without requiring trailing padding after the final column.
#[derive(Debug, Clone)]
pub struct ColIter<'a, T: Float> {
    mat: MatRef<'a, T>,
    front: usize,
    back: usize,
}

impl<'a, T: Float> Iterator for ColIter<'a, T> {
    type Item = MatRef<'a, T>;

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        if self.front >= self.back {
            return None;
        }
        let col = self.front;
        self.front += 1;
        Some(col_view(self.mat, col))
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        let rem = self.back - self.front;
        (rem, Some(rem))
    }

    #[inline]
    fn count(self) -> usize {
        self.back - self.front
    }

    #[inline]
    fn nth(&mut self, n: usize) -> Option<Self::Item> {
        let rem = self.back - self.front;
        if n >= rem {
            self.front = self.back;
            return None;
        }
        let col = self.front + n;
        self.front = col + 1;
        Some(col_view(self.mat, col))
    }
}

impl<T: Float> DoubleEndedIterator for ColIter<'_, T> {
    #[inline]
    fn next_back(&mut self) -> Option<Self::Item> {
        if self.front >= self.back {
            return None;
        }
        self.back -= 1;
        Some(col_view(self.mat, self.back))
    }

    #[inline]
    fn nth_back(&mut self, n: usize) -> Option<Self::Item> {
        let rem = self.back - self.front;
        if n >= rem {
            self.back = self.front;
            return None;
        }
        self.back -= n + 1;
        Some(col_view(self.mat, self.back))
    }
}

impl<T: Float> ExactSizeIterator for ColIter<'_, T> {
    #[inline]
    fn len(&self) -> usize {
        self.back - self.front
    }
}

impl<T: Float> FusedIterator for ColIter<'_, T> {}

impl<'a, T: Float> MatRef<'a, T> {
    /// Returns a zero-copy double-ended iterator over all rows as `1 x ncols` [`MatRef`] views.
    #[inline]
    #[must_use]
    pub const fn rows_iter(self) -> RowIter<'a, T> {
        let back = self.nrows();
        RowIter {
            mat: self,
            front: 0,
            back,
        }
    }

    /// Returns a zero-copy double-ended iterator over all columns as `nrows x 1` [`MatRef`] views.
    #[inline]
    #[must_use]
    pub const fn cols_iter(self) -> ColIter<'a, T> {
        let back = self.ncols();
        ColIter {
            mat: self,
            front: 0,
            back,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{ColIter, MatRef, RowIter};

    #[test]
    fn strided_unpadded_subviews_iterate_without_trailing_padding() {
        // 4x3 column-major matrix sliced to top 2 rows -> 2x3 view with row_stride=1, col_stride=4
        // and physical span len == 10 (no trailing padding after final column's last entry).
        let col_buf = [
            1.0_f64, 2.0, 99.0, 99.0, // col 0
            3.0, 4.0, 99.0, 99.0, // col 1
            5.0, 6.0, // col 2 (no trailing padding!)
        ];
        let sub = MatRef::from_strided_slice(&col_buf, 2, 3, 1, 4).unwrap();
        assert_eq!(sub.as_storage_slice().len(), 10);

        let cols: Vec<&[f64]> = sub
            .cols_iter()
            .map(|c| c.try_as_col_major_slice().unwrap())
            .collect();
        assert_eq!(
            cols,
            vec![&[1.0, 2.0][..], &[3.0, 4.0][..], &[5.0, 6.0][..]]
        );

        let rows: Vec<Vec<f64>> = sub
            .rows_iter()
            .map(|r| (0..r.ncols()).map(|j| r[(0, j)]).collect())
            .collect();
        assert_eq!(rows, vec![vec![1.0, 3.0, 5.0], vec![2.0, 4.0, 6.0]]);

        // 3x4 row-major matrix sliced to left 2 columns -> 3x2 view with row_stride=4, col_stride=1
        // and physical span len == 10 (no trailing padding after final row).
        let row_buf = [
            10.0_f32, 20.0, 99.0, 99.0, // row 0
            30.0, 40.0, 99.0, 99.0, // row 1
            50.0, 60.0, // row 2 (no trailing padding!)
        ];
        let rsub = MatRef::from_strided_slice(&row_buf, 3, 2, 4, 1).unwrap();
        let row_slices: Vec<&[f32]> = rsub
            .rows_iter()
            .map(|r| r.try_as_row_major_slice().unwrap())
            .collect();
        assert_eq!(
            row_slices,
            vec![&[10.0, 20.0][..], &[30.0, 40.0][..], &[50.0, 60.0][..]]
        );
        let col_vals: Vec<Vec<f32>> = rsub
            .cols_iter()
            .map(|c| (0..c.nrows()).map(|i| c[(i, 0)]).collect())
            .collect();
        assert_eq!(
            col_vals,
            vec![vec![10.0, 30.0, 50.0], vec![20.0, 40.0, 60.0]]
        );
    }

    #[test]
    fn double_ended_exact_size_fused_clone_and_nth() {
        let data = [
            1.0_f64, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0,
        ];
        let mat = MatRef::from_row_major_slice(&data, 4, 3).unwrap();

        let mut rows: RowIter<'_, f64> = mat.rows_iter();
        let cloned = rows.clone();
        assert_eq!(rows.len(), 4);
        assert_eq!(rows.size_hint(), (4, Some(4)));
        assert_eq!(
            rows.next().unwrap().try_as_row_major_slice(),
            Some(&[1.0, 2.0, 3.0][..])
        );
        assert_eq!(
            rows.next_back().unwrap().try_as_row_major_slice(),
            Some(&[10.0, 11.0, 12.0][..])
        );
        assert_eq!(rows.len(), 2);
        assert_eq!(
            rows.next_back().unwrap().try_as_row_major_slice(),
            Some(&[7.0, 8.0, 9.0][..])
        );
        assert_eq!(
            rows.next().unwrap().try_as_row_major_slice(),
            Some(&[4.0, 5.0, 6.0][..])
        );
        assert_eq!(rows.len(), 0);
        assert!(rows.next().is_none());
        assert!(rows.next_back().is_none());
        assert!(rows.next().is_none());

        let mut skip_rows = cloned.clone();
        assert_eq!(
            skip_rows.nth(1).unwrap().try_as_row_major_slice(),
            Some(&[4.0, 5.0, 6.0][..])
        );
        assert_eq!(
            skip_rows.nth_back(1).unwrap().try_as_row_major_slice(),
            Some(&[7.0, 8.0, 9.0][..])
        );
        assert!(skip_rows.nth(1).is_none());
        assert!(skip_rows.nth_back(1).is_none());
        assert_eq!(cloned.count(), 4);

        let mut cols: ColIter<'_, f64> = mat.cols_iter();
        let cloned_c = cols.clone();
        assert_eq!(cols.len(), 3);
        assert_eq!(cols.nth(1).unwrap()[(2, 0)], 8.0);
        assert_eq!(cols.len(), 1);
        assert_eq!(cols.next_back().unwrap()[(3, 0)], 12.0);
        assert!(cols.next().is_none());
        assert!(cols.nth(5).is_none());
        assert!(cols.nth_back(5).is_none());
        assert_eq!(cloned_c.len(), 3);
        let _ = format!("{cols:?}");
    }

    #[test]
    fn empty_and_const_slice_accessors() {
        const EMPTY_DATA: [f64; 0] = [];
        const EMPTY_REF: MatRef<'static, f64> =
            MatRef::from_raw_parts_safe(&EMPTY_DATA, 0, 3, 1, 0);
        const EMPTY_SLICE: Option<&'static [f64]> = EMPTY_REF.try_as_col_major_slice();
        const EMPTY_ROW_SLICE: Option<&'static [f64]> = EMPTY_REF.try_as_row_major_slice();
        assert_eq!(EMPTY_SLICE, Some(&[][..]));
        assert_eq!(EMPTY_ROW_SLICE, Some(&[][..]));

        const PACKED_DATA: [f64; 4] = [1.0, 2.0, 3.0, 4.0];
        const PACKED_COL: MatRef<'static, f64> =
            MatRef::from_raw_parts_safe(&PACKED_DATA, 2, 2, 1, 2);
        const PACKED_SLICE: Option<&'static [f64]> = PACKED_COL.try_as_col_major_slice();
        assert_eq!(PACKED_SLICE, Some(&[1.0, 2.0, 3.0, 4.0][..]));

        let empty_rows = MatRef::<f64>::from_col_major_slice(&[], 0, 3).unwrap();
        assert_eq!(empty_rows.rows_iter().len(), 0);
        assert!(empty_rows.rows_iter().next().is_none());
        assert_eq!(empty_rows.cols_iter().len(), 3);
        for c in empty_rows.cols_iter() {
            assert_eq!(c.shape(), (0, 1));
        }

        let empty_cols = MatRef::<f64>::from_row_major_slice(&[], 3, 0).unwrap();
        assert_eq!(empty_cols.cols_iter().len(), 0);
        assert!(empty_cols.cols_iter().next().is_none());
        assert_eq!(empty_cols.rows_iter().len(), 3);
        for r in empty_cols.rows_iter() {
            assert_eq!(r.shape(), (1, 0));
        }
    }
}
