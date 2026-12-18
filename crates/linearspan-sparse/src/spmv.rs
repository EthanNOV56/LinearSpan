//! Sparse matrix-vector (SpMV) and sparse matrix-matrix (SpMM) kernels.
//!
//! All `*_into` entry points perform strictly zero heap allocations, validate dimensions
//! and input finiteness before mutating the output buffer, and reject non-finite overflow
//! with [`Error::NumericalInstability`].

use linearspan_core::{Error, Float, Result};

use crate::csc::CscView;
use crate::csr::CsrView;
use crate::validate_finite_slice;

fn verify_finite_output(values: &[f64], context: &str) -> Result<()> {
    for (index, &val) in values.iter().enumerate() {
        if !val.is_finite() {
            return Err(Error::NumericalInstability {
                detail: format!("{context} produced non-finite output at index {index}"),
            });
        }
    }
    Ok(())
}

/// Compute `y = A * x` for a CSC sparse matrix view into a pre-allocated output slice.
///
/// Performs zero heap allocations.
///
/// # Errors
///
/// Returns:
/// - [`Error::DimensionMismatch`] if `x.len() != a.ncols()` or `y.len() != a.nrows()`,
/// - [`Error::NonFiniteInput`] if `x` contains `NaN` or infinite values, or
/// - [`Error::NumericalInstability`] if accumulation overflows to a non-finite value.
pub fn spmv_csc_into<T: Float>(a: CscView<'_, T>, x: &[f64], y: &mut [f64]) -> Result<()> {
    if x.len() != a.ncols() {
        return Err(Error::DimensionMismatch {
            context: "spmv_csc input vector x".to_owned(),
            expected: a.ncols(),
            actual: x.len(),
        });
    }
    if y.len() != a.nrows() {
        return Err(Error::DimensionMismatch {
            context: "spmv_csc output vector y".to_owned(),
            expected: a.nrows(),
            actual: y.len(),
        });
    }
    validate_finite_slice(x, "x")?;

    y.fill(0.0);
    for (col, &xj) in x.iter().enumerate() {
        if xj == 0.0 {
            continue;
        }
        if let Some((rows, vals)) = a.col_entries(col) {
            for (&row, &val) in rows.iter().zip(vals.iter()) {
                if let Some(slot) = y.get_mut(row) {
                    *slot = val.to_f64().mul_add(xj, *slot);
                }
            }
        }
    }

    verify_finite_output(y, "spmv_csc")
}

/// Compute `y = A * x` for a CSC sparse matrix view, returning a newly allocated `Vec<f64>`.
///
/// # Errors
///
/// Returns [`Error::AllocationFailed`] if the output cannot be allocated and
/// propagates all validation and numerical errors from [`spmv_csc_into`].
pub fn spmv_csc<T: Float>(a: CscView<'_, T>, x: &[f64]) -> Result<Vec<f64>> {
    let mut y = crate::filled_vec(a.nrows(), 0.0_f64)?;
    spmv_csc_into(a, x, &mut y)?;
    Ok(y)
}

/// Compute `y = A^T * x` for a CSC sparse matrix view into a pre-allocated output slice.
///
/// Performs zero heap allocations.
///
/// # Errors
///
/// Returns:
/// - [`Error::DimensionMismatch`] if `x.len() != a.nrows()` or `y.len() != a.ncols()`,
/// - [`Error::NonFiniteInput`] if `x` contains `NaN` or infinite values, or
/// - [`Error::NumericalInstability`] if accumulation overflows to a non-finite value.
pub fn spmv_t_csc_into<T: Float>(a: CscView<'_, T>, x: &[f64], y: &mut [f64]) -> Result<()> {
    if x.len() != a.nrows() {
        return Err(Error::DimensionMismatch {
            context: "spmv_t_csc input vector x".to_owned(),
            expected: a.nrows(),
            actual: x.len(),
        });
    }
    if y.len() != a.ncols() {
        return Err(Error::DimensionMismatch {
            context: "spmv_t_csc output vector y".to_owned(),
            expected: a.ncols(),
            actual: y.len(),
        });
    }
    validate_finite_slice(x, "x")?;

    for (col, y_slot) in y.iter_mut().enumerate() {
        let mut acc = 0.0_f64;
        if let Some((rows, vals)) = a.col_entries(col) {
            for (&row, &val) in rows.iter().zip(vals.iter()) {
                if let Some(&xr) = x.get(row) {
                    acc = val.to_f64().mul_add(xr, acc);
                }
            }
        }
        if !acc.is_finite() {
            return Err(Error::NumericalInstability {
                detail: format!("spmv_t_csc produced non-finite output at index {col}"),
            });
        }
        *y_slot = acc;
    }

    Ok(())
}

/// Compute `y = A * x` for a CSR sparse matrix view into a pre-allocated output slice.
///
/// Performs zero heap allocations.
///
/// # Errors
///
/// Returns:
/// - [`Error::DimensionMismatch`] if `x.len() != a.ncols()` or `y.len() != a.nrows()`,
/// - [`Error::NonFiniteInput`] if `x` contains `NaN` or infinite values, or
/// - [`Error::NumericalInstability`] if accumulation overflows to a non-finite value.
pub fn spmv_csr_into<T: Float>(a: CsrView<'_, T>, x: &[f64], y: &mut [f64]) -> Result<()> {
    if x.len() != a.ncols() {
        return Err(Error::DimensionMismatch {
            context: "spmv_csr input vector x".to_owned(),
            expected: a.ncols(),
            actual: x.len(),
        });
    }
    if y.len() != a.nrows() {
        return Err(Error::DimensionMismatch {
            context: "spmv_csr output vector y".to_owned(),
            expected: a.nrows(),
            actual: y.len(),
        });
    }
    validate_finite_slice(x, "x")?;

    for (row, y_slot) in y.iter_mut().enumerate() {
        let mut acc = 0.0_f64;
        if let Some((cols, vals)) = a.row_entries(row) {
            for (&col, &val) in cols.iter().zip(vals.iter()) {
                let col_usize = usize::try_from(col).map_err(|_| Error::InvalidInput {
                    detail: format!("CSR column index {col} cannot be represented as usize"),
                })?;
                if let Some(&xc) = x.get(col_usize) {
                    acc = val.to_f64().mul_add(xc, acc);
                }
            }
        }
        if !acc.is_finite() {
            return Err(Error::NumericalInstability {
                detail: format!("spmv_csr produced non-finite output at index {row}"),
            });
        }
        *y_slot = acc;
    }

    Ok(())
}

/// Compute `y = A * x` for a CSR sparse matrix view, returning a newly allocated `Vec<f64>`.
///
/// # Errors
///
/// Returns [`Error::AllocationFailed`] if the output cannot be allocated and
/// propagates all validation and numerical errors from [`spmv_csr_into`].
pub fn spmv_csr<T: Float>(a: CsrView<'_, T>, x: &[f64]) -> Result<Vec<f64>> {
    let mut y = crate::filled_vec(a.nrows(), 0.0_f64)?;
    spmv_csr_into(a, x, &mut y)?;
    Ok(y)
}

/// Compute `y = A^T * x` for a CSR sparse matrix view into a pre-allocated output slice.
///
/// Performs zero heap allocations.
///
/// # Errors
///
/// Returns:
/// - [`Error::DimensionMismatch`] if `x.len() != a.nrows()` or `y.len() != a.ncols()`,
/// - [`Error::NonFiniteInput`] if `x` contains `NaN` or infinite values, or
/// - [`Error::NumericalInstability`] if accumulation overflows to a non-finite value.
pub fn spmv_t_csr_into<T: Float>(a: CsrView<'_, T>, x: &[f64], y: &mut [f64]) -> Result<()> {
    if x.len() != a.nrows() {
        return Err(Error::DimensionMismatch {
            context: "spmv_t_csr input vector x".to_owned(),
            expected: a.nrows(),
            actual: x.len(),
        });
    }
    if y.len() != a.ncols() {
        return Err(Error::DimensionMismatch {
            context: "spmv_t_csr output vector y".to_owned(),
            expected: a.ncols(),
            actual: y.len(),
        });
    }
    validate_finite_slice(x, "x")?;

    y.fill(0.0);
    for (row, &xi) in x.iter().enumerate() {
        if xi == 0.0 {
            continue;
        }
        if let Some((cols, vals)) = a.row_entries(row) {
            for (&col, &val) in cols.iter().zip(vals.iter()) {
                let col_usize = usize::try_from(col).map_err(|_| Error::InvalidInput {
                    detail: format!("CSR column index {col} cannot be represented as usize"),
                })?;
                if let Some(slot) = y.get_mut(col_usize) {
                    *slot = val.to_f64().mul_add(xi, *slot);
                }
            }
        }
    }

    verify_finite_output(y, "spmv_t_csr")
}

/// Compute `C = A * B` where `A` is CSR (`m x k`), `B` is flat row-major (`k x n`),
/// and `C` is flat row-major (`m x n`).
///
/// Performs zero heap allocations.
///
/// # Errors
///
/// Returns:
/// - [`Error::InvalidInput`] if `k * n` or `m * n` overflows `usize`,
/// - [`Error::DimensionMismatch`] if `b_row_major.len() != a.ncols() * b_ncols` or
///   `out_row_major.len() != a.nrows() * b_ncols`,
/// - [`Error::NonFiniteInput`] if `b_row_major` contains `NaN` or infinite values, or
/// - [`Error::NumericalInstability`] if accumulation overflows to a non-finite value.
pub fn spmm_csr_into<T: Float>(
    a: CsrView<'_, T>,
    b_row_major: &[f64],
    b_ncols: usize,
    out_row_major: &mut [f64],
) -> Result<()> {
    let expected_b = a
        .ncols()
        .checked_mul(b_ncols)
        .ok_or_else(|| Error::InvalidInput {
            detail: "spmm_csr input matrix B size overflows usize".to_owned(),
        })?;
    let expected_out = a
        .nrows()
        .checked_mul(b_ncols)
        .ok_or_else(|| Error::InvalidInput {
            detail: "spmm_csr output matrix C size overflows usize".to_owned(),
        })?;
    if b_row_major.len() != expected_b {
        return Err(Error::DimensionMismatch {
            context: "spmm_csr input matrix B".to_owned(),
            expected: expected_b,
            actual: b_row_major.len(),
        });
    }
    if out_row_major.len() != expected_out {
        return Err(Error::DimensionMismatch {
            context: "spmm_csr output matrix C".to_owned(),
            expected: expected_out,
            actual: out_row_major.len(),
        });
    }
    validate_finite_slice(b_row_major, "b_row_major")?;

    out_row_major.fill(0.0);
    if b_ncols == 0 {
        return Ok(());
    }

    for row in 0..a.nrows() {
        let out_start = row * b_ncols;
        let out_end = out_start + b_ncols;
        let Some(out_row) = out_row_major.get_mut(out_start..out_end) else {
            continue;
        };
        if let Some((cols, vals)) = a.row_entries(row) {
            for (&col, &val) in cols.iter().zip(vals.iter()) {
                let col_usize = usize::try_from(col).map_err(|_| Error::InvalidInput {
                    detail: format!("CSR column index {col} cannot be represented as usize"),
                })?;
                let b_start = col_usize * b_ncols;
                let b_end = b_start + b_ncols;
                let vf = val.to_f64();
                if let Some(b_row) = b_row_major.get(b_start..b_end) {
                    for (dst, &bv) in out_row.iter_mut().zip(b_row.iter()) {
                        *dst = vf.mul_add(bv, *dst);
                    }
                }
            }
        }
    }

    verify_finite_output(out_row_major, "spmm_csr")
}

#[cfg(test)]
mod tests {
    use super::{
        spmm_csr_into, spmv_csc, spmv_csc_into, spmv_csr, spmv_csr_into, spmv_t_csc_into,
        spmv_t_csr_into,
    };
    use crate::csc::CscMat;
    use crate::csr::CsrMat;
    use linearspan_core::Error;

    #[test]
    fn spmv_and_transpose_match_dense_across_csr_and_csc() {
        // 3x4 matrix:
        // [ 2.0,  0.0, -1.0,  3.0 ]
        // [ 0.0,  0.0,  0.0,  0.0 ]
        // [-4.0,  5.0,  0.0,  1.5 ]
        let csc = CscMat::from_triplets(
            3,
            4,
            &[
                (0, 0, 2.0),
                (0, 2, -1.0),
                (0, 3, 3.0),
                (2, 0, -4.0),
                (2, 1, 5.0),
                (2, 3, 1.5),
            ],
        )
        .unwrap();
        let csr = CsrMat::new(
            3,
            4,
            vec![0, 3, 3, 6],
            vec![0, 2, 3, 0, 1, 3],
            vec![2.0_f64, -1.0, 3.0, -4.0, 5.0, 1.5],
        )
        .unwrap();

        let x = [1.5, -2.0, 4.0, 0.5];
        let expected_y = [
            2.0 * 1.5 - 1.0 * 4.0 + 3.0 * 0.5,
            0.0,
            -4.0 * 1.5 + 5.0 * (-2.0) + 1.5 * 0.5,
        ];

        let y_csc = spmv_csc(csc.as_view(), &x).unwrap();
        let y_csr = spmv_csr(csr.as_view(), &x).unwrap();
        for i in 0..3 {
            assert!((y_csc[i] - expected_y[i]).abs() <= 1e-14);
            assert!((y_csr[i] - expected_y[i]).abs() <= 1e-14);
        }

        // Sliced CSR view with nonzero indptr[0]
        let sub_csr = csr.slice_rows(1..3).unwrap();
        let mut y_sub = [99.0; 2];
        spmv_csr_into(sub_csr, &x, &mut y_sub).unwrap();
        assert!((y_sub[0] - expected_y[1]).abs() <= 1e-14);
        assert!((y_sub[1] - expected_y[2]).abs() <= 1e-14);

        // Transpose y_t = A^T * u
        let u = [3.0, -7.0, 2.0];
        let expected_yt = [
            2.0 * 3.0 + (-4.0) * 2.0,
            5.0 * 2.0,
            -3.0,
            3.0 * 3.0 + 1.5 * 2.0,
        ];
        let mut yt_csc = [0.0; 4];
        let mut yt_csr = [0.0; 4];
        spmv_t_csc_into(csc.as_view(), &u, &mut yt_csc).unwrap();
        spmv_t_csr_into(csr.as_view(), &u, &mut yt_csr).unwrap();
        for j in 0..4 {
            assert!((yt_csc[j] - expected_yt[j]).abs() <= 1e-14);
            assert!((yt_csr[j] - expected_yt[j]).abs() <= 1e-14);
        }
    }

    #[test]
    fn spmm_csr_matches_column_by_column_spmv() {
        let csr = CsrMat::new(
            3,
            3,
            vec![0, 2, 3, 5],
            vec![0, 2, 1, 0, 2],
            vec![1.0_f32, -2.0, 3.0, 0.5, 4.0],
        )
        .unwrap();
        // B is 3x2 row-major
        let b = [1.0, 2.0, -3.0, 4.0, 5.0, -1.0];
        let mut c = [0.0; 6];
        spmm_csr_into(csr.as_view(), &b, 2, &mut c).unwrap();

        let col0 = spmv_csr(csr.as_view(), &[1.0, -3.0, 5.0]).unwrap();
        let col1 = spmv_csr(csr.as_view(), &[2.0, 4.0, -1.0]).unwrap();
        for r in 0..3 {
            assert!((c[r * 2] - col0[r]).abs() <= 1e-14);
            assert!((c[r * 2 + 1] - col1[r]).abs() <= 1e-14);
        }
    }

    #[test]
    fn spmv_rejects_bad_dims_non_finite_and_overflow_without_mutating_y() {
        let csc = CscMat::from_triplets(2, 2, &[(0, 0, 1e308), (1, 1, 2.0)]).unwrap();
        let mut y = [42.0, 43.0];

        assert!(matches!(
            spmv_csc_into(csc.as_view(), &[1.0], &mut y),
            Err(Error::DimensionMismatch {
                expected: 2,
                actual: 1,
                ..
            })
        ));
        assert_eq!(y, [42.0, 43.0]);

        assert!(matches!(
            spmv_csc_into(csc.as_view(), &[1.0, f64::NAN], &mut y),
            Err(Error::NonFiniteInput { index: 1, .. })
        ));
        assert_eq!(y, [42.0, 43.0]);

        assert!(matches!(
            spmv_csc_into(csc.as_view(), &[10.0, 1.0], &mut y),
            Err(Error::NumericalInstability { .. })
        ));
    }
}
