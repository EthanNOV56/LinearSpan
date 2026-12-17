//! Memory layout descriptors for dense matrices and views.

/// Contiguous storage order for owned matrices and dense views.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Layout {
    /// Column-major (Fortran) order: `row_stride == 1`, `col_stride >= nrows`.
    ///
    /// Default layout for newly constructed owned matrices and LAPACK-style factorizations.
    ColMajor,
    /// Row-major (C / NumPy) order: `col_stride == 1`, `row_stride >= ncols`.
    ///
    /// Native zero-copy layout for row-oriented market panels, covariance buffers, and NumPy arrays.
    RowMajor,
}
