//! Sparse matrix-vector (SpMV) and sparse matrix-matrix (SpMM) kernels.
//!
//! All `*_into` entry points perform strictly zero heap allocations, validate dimensions
//! and input finiteness before mutating the output buffer, and reject non-finite overflow
//! with [`Error::NumericalInstability`].

use linearspan_blas::blas1::with_fma;
use linearspan_core::{Error, Float, MatMut, MatRef, Result, validate_finite_mat_named};

use crate::csc::CscView;
use crate::csr::CsrView;
use crate::validate_finite_slice;

#[cold]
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

// Branchless IEEE-754 finiteness probe for use inside `with_fma`:
// `v * 0.0` is `±0.0` for every finite binary64 value (including subnormals and
// `±f64::MAX`) and `NaN` for `±Inf`/`NaN`, and `NaN` is absorbing under `+`.
#[inline(always)]
fn finite_probe(v: f64) -> f64 {
    v * 0.0
}

// Two independent 4-wide (`ymm`) accumulators vectorize cleanly without SLP
// lane shuffling or register spilling.
#[inline(always)]
fn all_finite_slice_fast(values: &[f64]) -> bool {
    let mut c0 = [0.0_f64; 4];
    let mut c1 = [0.0_f64; 4];
    let (chunks, rem) = values.as_chunks::<8>();
    for chunk in chunks {
        for k in 0..4 {
            c0[k] += finite_probe(chunk[k]);
            c1[k] += finite_probe(chunk[k + 4]);
        }
    }
    let mut tail = 0.0_f64;
    for &v in rem {
        tail += finite_probe(v);
    }
    let s0 = (c0[0] + c0[1]) + (c0[2] + c0[3]);
    let s1 = (c1[0] + c1[1]) + (c1[2] + c1[3]);
    ((s0 + s1) + tail).is_finite()
}

#[inline(always)]
fn accumulate_finite_check<const W: usize>(sums: &[f64; W], chk: &mut [f64; 4]) {
    if W >= 4 {
        let (chunks, rem) = sums.as_chunks::<4>();
        for c in chunks {
            for k in 0..4 {
                chk[k] += finite_probe(c[k]);
            }
        }
        for &v in rem {
            chk[0] += finite_probe(v);
        }
    } else {
        for &v in sums {
            chk[0] += finite_probe(v);
        }
    }
}

#[derive(Copy, Clone, Eq, PartialEq)]
enum CheckedKernelStatus {
    Ok,
    NonFiniteInput,
    NonFiniteOutput,
}

// Register-lean ordered FMA gather for CSR and CSC-transpose.
// Keeps every row strictly in its original sequential FMA order
// `acc = v.to_f64().mul_add(x[idx], acc)` from `0.0` with zero stack spills
// so the out-of-order engine overlaps independent rows automatically.
// When `CHECK_FINITE` is true, output finiteness is tracked in a single FP
// register via `acc - acc`, eliminating the second full pass over `y`.
#[inline(always)]
fn gather_rows<T: Float, I: Copy, const CHECK_FINITE: bool>(
    ptr: &[usize],
    indices: &[I],
    values: &[T],
    index: impl Fn(I) -> usize,
    x: &[f64],
    y: &mut [f64],
) -> bool {
    let nnz = values.len().min(indices.len());
    let values = &values[..nnz];
    let indices = &indices[..nnz];
    let base = ptr[0];
    let mut p0 = 0_usize;
    let mut chk = 0.0_f64;

    if base == 0 {
        for (slot, &p1) in y.iter_mut().zip(&ptr[1..]) {
            let mut acc = 0.0_f64;
            for (&v, &i) in values[p0..p1].iter().zip(&indices[p0..p1]) {
                acc = v.to_f64().mul_add(x[index(i)], acc);
            }
            *slot = acc;
            if CHECK_FINITE {
                chk += finite_probe(acc);
            }
            p0 = p1;
        }
    } else {
        for (slot, &end_raw) in y.iter_mut().zip(&ptr[1..]) {
            let p1 = end_raw - base;
            let mut acc = 0.0_f64;
            for (&v, &i) in values[p0..p1].iter().zip(&indices[p0..p1]) {
                acc = v.to_f64().mul_add(x[index(i)], acc);
            }
            *slot = acc;
            if CHECK_FINITE {
                chk += finite_probe(acc);
            }
            p0 = p1;
        }
    }

    if CHECK_FINITE { chk.is_finite() } else { true }
}

fn gather_checked<T: Float, I: Copy>(
    ptr: &[usize],
    indices: &[I],
    values: &[T],
    index: impl Fn(I) -> usize,
    x: &[f64],
    y: &mut [f64],
    context: &str,
) -> Result<()> {
    let y_ref = &mut *y;
    let status = with_fma(
        #[inline(always)]
        move || {
            if !all_finite_slice_fast(x) {
                return CheckedKernelStatus::NonFiniteInput;
            }
            if y_ref.is_empty() {
                return CheckedKernelStatus::Ok;
            }
            if gather_rows::<T, I, true>(ptr, indices, values, index, x, y_ref) {
                CheckedKernelStatus::Ok
            } else {
                CheckedKernelStatus::NonFiniteOutput
            }
        },
    );
    match status {
        CheckedKernelStatus::Ok => Ok(()),
        CheckedKernelStatus::NonFiniteInput => validate_finite_slice(x, "x"),
        CheckedKernelStatus::NonFiniteOutput => verify_finite_output(y, context),
    }
}

// PCG checks dimensions once and checks curvature or the residual immediately
// after applying the matrix. Its validated symmetric CSC also represents Aᵀ.
pub(crate) fn gather_csc<T: Float>(a: CscView<'_, T>, x: &[f64], y: &mut [f64]) {
    if y.is_empty() {
        return;
    }
    with_fma(
        #[inline(always)]
        move || {
            let _ =
                gather_rows::<T, usize, false>(a.col_ptr(), a.row_idx(), a.values(), |i| i, x, y);
        },
    );
}

#[inline(always)]
fn dot_csc_row(vals: &[f64], rows: &[usize], x: &[f64]) -> f64 {
    let mut acc = 0.0_f64;
    for (&v, &i) in vals.iter().zip(rows) {
        acc = v.mul_add(x[i], acc);
    }
    acc
}

// Fused symmetric CSC SpMV (`y = A * x`) + 4-way dot product `x^T y` for
// ordinary-scale PCG iterations. Matches `gather_csc` followed by `dot_4way`
// bitwise (exact sequential FMA per row and exact 4-lane + tail reduction)
// while keeping only one row live in registers at a time (zero stack spills).
pub(crate) fn gather_csc_and_dot(a: CscView<'_, f64>, x: &[f64], y: &mut [f64]) -> f64 {
    if y.is_empty() {
        return 0.0;
    }
    let ptr = a.col_ptr();
    let indices = a.row_idx();
    let values = a.values();
    let nnz = values.len().min(indices.len());
    let values = &values[..nnz];
    let indices = &indices[..nnz];

    with_fma(
        #[inline(always)]
        move || gather_csc_and_dot_inner(ptr, indices, values, x, y),
    )
}

#[inline(always)]
fn gather_csc_and_dot_inner(
    ptr: &[usize],
    indices: &[usize],
    values: &[f64],
    x: &[f64],
    y: &mut [f64],
) -> f64 {
    let mut p0 = ptr[0];
    let mut s0 = 0.0_f64;
    let mut s1 = 0.0_f64;
    let mut s2 = 0.0_f64;
    let mut s3 = 0.0_f64;

    let (y_chunks, y_rem) = y.as_chunks_mut::<4>();
    let (x_chunks, x_rem) = x.as_chunks::<4>();
    let (ptr_chunks, ptr_rem) = ptr[1..].as_chunks::<4>();
    for ((y4, x4), p4) in y_chunks.iter_mut().zip(x_chunks).zip(ptr_chunks) {
        let p1 = p4[0];
        let a0 = dot_csc_row(&values[p0..p1], &indices[p0..p1], x);
        y4[0] = a0;
        s0 = x4[0].mul_add(a0, s0);

        let p2 = p4[1];
        let a1 = dot_csc_row(&values[p1..p2], &indices[p1..p2], x);
        y4[1] = a1;
        s1 = x4[1].mul_add(a1, s1);

        let p3 = p4[2];
        let a2 = dot_csc_row(&values[p2..p3], &indices[p2..p3], x);
        y4[2] = a2;
        s2 = x4[2].mul_add(a2, s2);

        let p4_end = p4[3];
        let a3 = dot_csc_row(&values[p3..p4_end], &indices[p3..p4_end], x);
        y4[3] = a3;
        s3 = x4[3].mul_add(a3, s3);

        p0 = p4_end;
    }

    let mut rem = 0.0_f64;
    for ((slot, &xi), &p1) in y_rem.iter_mut().zip(x_rem).zip(ptr_rem) {
        let acc = dot_csc_row(&values[p0..p1], &indices[p0..p1], x);
        *slot = acc;
        rem = xi.mul_add(acc, rem);
        p0 = p1;
    }
    ((s0 + s1) + (s2 + s3)) + rem
}

fn scatter_checked<T: Float, I: Copy>(
    ptr: &[usize],
    indices: &[I],
    values: &[T],
    index: impl Fn(I) -> usize,
    x: &[f64],
    y: &mut [f64],
    context: &str,
) -> Result<()> {
    let status = with_fma(
        #[inline(always)]
        || {
            if !all_finite_slice_fast(x) {
                return CheckedKernelStatus::NonFiniteInput;
            }
            y.fill(0.0);
            let base = ptr[0];
            for (&xj, pair) in x.iter().zip(ptr.windows(2)) {
                if xj != 0.0 {
                    let range = pair[0] - base..pair[1] - base;
                    for (&v, &i) in values[range.clone()].iter().zip(&indices[range]) {
                        let slot = &mut y[index(i)];
                        *slot = v.to_f64().mul_add(xj, *slot);
                    }
                }
            }
            if all_finite_slice_fast(y) {
                CheckedKernelStatus::Ok
            } else {
                CheckedKernelStatus::NonFiniteOutput
            }
        },
    );
    match status {
        CheckedKernelStatus::Ok => Ok(()),
        CheckedKernelStatus::NonFiniteInput => validate_finite_slice(x, "x"),
        CheckedKernelStatus::NonFiniteOutput => verify_finite_output(y, context),
    }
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
    scatter_checked(
        a.col_ptr(),
        a.row_idx(),
        a.values(),
        |i| i,
        x,
        y,
        "spmv_csc",
    )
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
    gather_checked(
        a.col_ptr(),
        a.row_idx(),
        a.values(),
        |i| i,
        x,
        y,
        "spmv_t_csc",
    )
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
    gather_checked(
        a.indptr(),
        a.indices(),
        a.values(),
        |i| i as usize,
        x,
        y,
        "spmv_csr",
    )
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
    scatter_checked(
        a.indptr(),
        a.indices(),
        a.values(),
        |i| i as usize,
        x,
        y,
        "spmv_t_csr",
    )
}

/// Compute `C = A * B` where `A` is CSR (`m x k`), `B` is flat row-major (`k x n`),
/// and `C` is flat row-major (`m x n`). For strided operands use [`spmm_csr_view_into`].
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
    let out_ref = &mut *out_row_major;
    let status = with_fma(
        #[inline(always)]
        move || {
            if !all_finite_slice_fast(b_row_major) {
                return CheckedKernelStatus::NonFiniteInput;
            }
            if out_ref.is_empty() {
                return CheckedKernelStatus::Ok;
            }
            if spmm_packed_rows(a, b_row_major, b_ncols, b_ncols, out_ref) {
                CheckedKernelStatus::Ok
            } else {
                CheckedKernelStatus::NonFiniteOutput
            }
        },
    );
    match status {
        CheckedKernelStatus::Ok => Ok(()),
        CheckedKernelStatus::NonFiniteInput => validate_finite_slice(b_row_major, "b_row_major"),
        CheckedKernelStatus::NonFiniteOutput => verify_finite_output(out_row_major, "spmm_csr"),
    }
}

/// Compute `out = A B` for ArborSum multi-output scoring (sparse specification §1.2).
///
/// `B` and `out` may independently be row-major, column-major or strided.
/// Padding is neither read nor written. Successful calls allocate no memory.
/// For packed row-major slices, see [`spmm_csr_into`].
///
/// # Errors
///
/// Before writing output, rejects shape mismatches with [`Error::DimensionMismatch`],
/// overflowing logical sizes with [`Error::InvalidInput`], and non-finite entries
/// in `B` with [`Error::NonFiniteInput`] at the first logical column-major index.
/// If arithmetic overflows, returns [`Error::NumericalInstability`] after computation.
pub fn spmm_csr_view_into<T: Float>(
    a: CsrView<'_, T>,
    b: MatRef<'_, f64>,
    out: MatMut<'_, f64>,
) -> Result<()> {
    for (context, expected, actual) in [
        ("spmm_csr B rows", a.ncols(), b.nrows()),
        ("spmm_csr output rows", a.nrows(), out.nrows()),
        ("spmm_csr output columns", b.ncols(), out.ncols()),
    ] {
        if expected != actual {
            return Err(Error::DimensionMismatch {
                context: context.to_owned(),
                expected,
                actual,
            });
        }
    }
    // A read-only broadcast view can have more logical entries than its span.
    if b.nrows().checked_mul(b.ncols()).is_none() || out.nrows().checked_mul(out.ncols()).is_none()
    {
        return Err(Error::InvalidInput {
            detail: "spmm_csr matrix size overflows usize".to_owned(),
        });
    }
    let fast_b_finite = if let Some(flat) = b
        .try_as_row_major_slice()
        .or_else(|| b.try_as_col_major_slice())
    {
        with_fma(
            #[inline(always)]
            || all_finite_slice_fast(flat),
        )
    } else {
        false
    };
    if !fast_b_finite {
        validate_finite_mat_named("b", b)?;
    }
    spmm_validated(a, b, out)
}

// Register-striped accumulation for a contiguous row of `B` (`b.col_stride() == 1`).
// Each lane retains exact sequential CSR FMA order from `0.0`.
#[inline(always)]
fn score_strip_unit<T: Float, const W: usize>(
    cols: &[u32],
    vals: &[T],
    b_data: &[f64],
    b_rs: usize,
    first: usize,
    dst: &mut [f64],
    chk: &mut [f64; 4],
) {
    let mut sums = [0.0_f64; W];
    for (&col, &value) in cols.iter().zip(vals) {
        let v = value.to_f64();
        let start = col as usize * b_rs + first;
        let weights = &b_data[start..start + W];
        for (sum, &weight) in sums.iter_mut().zip(weights) {
            *sum = v.mul_add(weight, *sum);
        }
    }
    dst.copy_from_slice(&sums);
    accumulate_finite_check(&sums, chk);
}

#[inline(always)]
fn score_row_unit_slices<T: Float>(
    cols: &[u32],
    vals: &[T],
    b_data: &[f64],
    b_rs: usize,
    ncols: usize,
    dst_row: &mut [f64],
    chk: &mut [f64; 4],
) {
    let mut j = 0;
    while ncols - j >= 16 {
        score_strip_unit::<T, 16>(cols, vals, b_data, b_rs, j, &mut dst_row[j..j + 16], chk);
        j += 16;
    }
    let rem = ncols - j;
    if rem == 0 {
        return;
    }
    if rem >= 8 {
        score_strip_unit::<T, 8>(cols, vals, b_data, b_rs, j, &mut dst_row[j..j + 8], chk);
        j += 8;
    }
    if ncols - j >= 4 {
        score_strip_unit::<T, 4>(cols, vals, b_data, b_rs, j, &mut dst_row[j..j + 4], chk);
        j += 4;
    }
    if ncols - j >= 2 {
        score_strip_unit::<T, 2>(cols, vals, b_data, b_rs, j, &mut dst_row[j..j + 2], chk);
        j += 2;
    }
    if ncols - j == 1 {
        score_strip_unit::<T, 1>(cols, vals, b_data, b_rs, j, &mut dst_row[j..j + 1], chk);
    }
}

#[inline(always)]
fn spmm_packed_rows<T: Float>(
    a: CsrView<'_, T>,
    b_data: &[f64],
    b_rs: usize,
    ncols: usize,
    out_flat: &mut [f64],
) -> bool {
    let ptr = a.indptr();
    let indices = a.indices();
    let values = a.values();
    let nnz = values.len().min(indices.len());
    let indices = &indices[..nnz];
    let values = &values[..nnz];
    let base = ptr[0];
    let mut p0 = 0_usize;
    let mut chk = [0.0_f64; 4];

    for (out_row, &end_raw) in out_flat.chunks_exact_mut(ncols).zip(&ptr[1..]) {
        let p1 = end_raw - base;
        let cols = &indices[p0..p1];
        let vals = &values[p0..p1];
        score_row_unit_slices(cols, vals, b_data, b_rs, ncols, out_row, &mut chk);
        p0 = p1;
    }
    ((chk[0] + chk[1]) + (chk[2] + chk[3])).is_finite()
}

// Layout-specialized strip kernel for strided `B` and/or strided `out`.
// `B_UNIT_COL` and `OUT_UNIT_COL` are hoisted outside the entire CSR row loop.
#[inline(always)]
#[allow(
    clippy::too_many_arguments,
    reason = "Internal register-striped kernel takes hoisted strides and buffers explicitly to keep branches outside the CSR row loop."
)]
fn score_strip_strided<
    T: Float,
    const W: usize,
    const B_UNIT_COL: bool,
    const OUT_UNIT_COL: bool,
>(
    cols: &[u32],
    vals: &[T],
    b_data: &[f64],
    b_rs: usize,
    b_cs: usize,
    out: &mut MatMut<'_, f64>,
    row: usize,
    first: usize,
    chk: &mut [f64; 4],
) {
    let mut sums = [0.0_f64; W];
    for (&col, &value) in cols.iter().zip(vals) {
        let v = value.to_f64();
        let start = col as usize * b_rs + first * b_cs;
        if B_UNIT_COL {
            let weights = &b_data[start..start + W];
            for (sum, &weight) in sums.iter_mut().zip(weights) {
                *sum = v.mul_add(weight, *sum);
            }
        } else {
            for (j, sum) in sums.iter_mut().enumerate() {
                *sum = v.mul_add(b_data[start + j * b_cs], *sum);
            }
        }
    }
    if OUT_UNIT_COL {
        if let Some(dst) = out.row_slice_mut(row, first, W) {
            dst.copy_from_slice(&sums);
        } else {
            for (j, sum) in sums.into_iter().enumerate() {
                out[(row, first + j)] = sum;
            }
        }
    } else {
        for (j, sum) in sums.into_iter().enumerate() {
            out[(row, first + j)] = sum;
        }
    }
    accumulate_finite_check(&sums, chk);
}

#[inline(always)]
fn spmm_strided_rows<T: Float, const B_UNIT_COL: bool, const OUT_UNIT_COL: bool>(
    a: CsrView<'_, T>,
    b: MatRef<'_, f64>,
    out: &mut MatMut<'_, f64>,
) -> bool {
    let ptr = a.indptr();
    let indices = a.indices();
    let values = a.values();
    let nnz = values.len().min(indices.len());
    let indices = &indices[..nnz];
    let values = &values[..nnz];
    let base = ptr[0];
    let b_data = b.as_storage_slice();
    let b_rs = b.row_stride();
    let b_cs = b.col_stride();
    let ncols = b.ncols();
    let mut p0 = 0_usize;
    let mut chk = [0.0_f64; 4];

    for (row, &end_raw) in ptr[1..].iter().enumerate() {
        let p1 = end_raw - base;
        let cols = &indices[p0..p1];
        let vals = &values[p0..p1];
        if B_UNIT_COL
            && OUT_UNIT_COL
            && let Some(dst_row) = out.row_slice_mut(row, 0, ncols)
        {
            score_row_unit_slices(cols, vals, b_data, b_rs, ncols, dst_row, &mut chk);
            p0 = p1;
            continue;
        }
        let mut j = 0;
        while ncols - j >= 16 {
            score_strip_strided::<T, 16, B_UNIT_COL, OUT_UNIT_COL>(
                cols, vals, b_data, b_rs, b_cs, out, row, j, &mut chk,
            );
            j += 16;
        }
        let rem = ncols - j;
        if rem != 0 {
            if rem >= 8 {
                score_strip_strided::<T, 8, B_UNIT_COL, OUT_UNIT_COL>(
                    cols, vals, b_data, b_rs, b_cs, out, row, j, &mut chk,
                );
                j += 8;
            }
            if ncols - j >= 4 {
                score_strip_strided::<T, 4, B_UNIT_COL, OUT_UNIT_COL>(
                    cols, vals, b_data, b_rs, b_cs, out, row, j, &mut chk,
                );
                j += 4;
            }
            if ncols - j >= 2 {
                score_strip_strided::<T, 2, B_UNIT_COL, OUT_UNIT_COL>(
                    cols, vals, b_data, b_rs, b_cs, out, row, j, &mut chk,
                );
                j += 2;
            }
            if ncols - j == 1 {
                score_strip_strided::<T, 1, B_UNIT_COL, OUT_UNIT_COL>(
                    cols, vals, b_data, b_rs, b_cs, out, row, j, &mut chk,
                );
            }
        }
        p0 = p1;
    }
    ((chk[0] + chk[1]) + (chk[2] + chk[3])).is_finite()
}

fn spmm_validated<T: Float>(
    a: CsrView<'_, T>,
    b: MatRef<'_, f64>,
    mut out: MatMut<'_, f64>,
) -> Result<()> {
    if out.is_empty() {
        return Ok(());
    }
    let b_unit_col = b.col_stride() == 1;
    let out_unit_col = out.col_stride() == 1;
    let all_finite = with_fma(
        #[inline(always)]
        || {
            if b_unit_col && let Some(out_flat) = out.try_as_row_major_slice_mut() {
                return spmm_packed_rows(
                    a,
                    b.as_storage_slice(),
                    b.row_stride(),
                    b.ncols(),
                    out_flat,
                );
            }
            match (b_unit_col, out_unit_col) {
                (true, true) => spmm_strided_rows::<T, true, true>(a, b, &mut out),
                (true, false) => spmm_strided_rows::<T, true, false>(a, b, &mut out),
                (false, true) => spmm_strided_rows::<T, false, true>(a, b, &mut out),
                (false, false) => spmm_strided_rows::<T, false, false>(a, b, &mut out),
            }
        },
    );
    if all_finite {
        return Ok(());
    }
    if let Some(packed) = out.try_as_row_major_slice() {
        return verify_finite_output(packed, "spmm_csr");
    }
    validate_finite_mat_named("out", out.as_ref()).map_err(|err| Error::NumericalInstability {
        detail: format!("spmm_csr produced non-finite output: {err}"),
    })
}

#[cfg(test)]
mod tests {
    use super::{
        spmm_csr_into, spmm_csr_view_into, spmv_csc, spmv_csc_into, spmv_csr, spmv_csr_into,
        spmv_t_csc_into, spmv_t_csr_into,
    };
    use crate::csc::CscMat;
    use crate::csr::CsrMat;
    use linearspan_core::{Error, MatMut, MatRef};

    #[test]
    fn gather_and_scatter_keep_fma_order_for_rebased_rows_and_csc_columns() {
        use crate::{CscView, CsrView};
        let e = f64::EPSILON;
        let tiny = f64::from_bits(1);
        let values = [-1., 1. + e, tiny, -0., -1., 1. + e];
        let csr = CsrView::new(4, 4, &[93, 95, 95, 97, 99], &[0, 1, 0, 3, 0, 1], &values).unwrap();
        let csc = CscView::new(4, 4, &[0, 2, 2, 4, 6], &[0, 1, 0, 3, 0, 1], &values).unwrap();
        let x = [1., 1. - e, 0.5, 1.];
        let mut y = [f64::NAN; 6];
        for transpose in [false, true] {
            let mut expected = [0.; 4];
            for i in 0..4 {
                let (indices, vals) = csr.row_entries(i).unwrap();
                for (&j, &v) in indices.iter().zip(vals) {
                    let (k, l) = if transpose {
                        (j as usize, i)
                    } else {
                        (i, j as usize)
                    };
                    expected[k] = v.mul_add(x[l], expected[k]);
                }
            }
            for column_storage in [true, false] {
                let slots = &mut y[1..5];
                match (column_storage, transpose) {
                    (true, false) => spmv_t_csc_into(csc, &x, slots),
                    (true, true) => spmv_csc_into(csc, &x, slots),
                    (false, false) => spmv_csr_into(csr, &x, slots),
                    (false, true) => spmv_t_csr_into(csr, &x, slots),
                }
                .unwrap();
                assert_eq!(
                    std::array::from_fn::<_, 4, _>(|i| slots[i].to_bits()),
                    expected.map(f64::to_bits)
                );
                assert!(y[0].is_nan() && y[5].is_nan());
            }
            if !transpose {
                assert_eq!(expected[0], -e * e);
            }
        }
    }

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

    #[test]
    fn spmm_csr_preserves_fused_order_across_panels_strides_and_broadcasts() {
        let eps = f64::EPSILON;
        let values = [-1., 1. + eps, -0., f64::from_bits(1), 2.];
        let a = crate::CsrView::new(3, 4, &[91, 93, 93, 96], &[0, 1, 0, 2, 3], &values).unwrap();
        for n in 1..=25 {
            for (rs, cs) in [(n, 1), (1, 5), (2 * n + 3, 2), (1, 0), (0, 0)] {
                let mut data = vec![f64::NAN; 3 * rs + (n - 1) * cs + 1];
                for i in 0..4 {
                    for j in 0..n {
                        data[i * rs + j * cs] = match i {
                            0 => 1.,
                            1 => 1. - eps,
                            2 => -1.,
                            _ => j as f64 / 11.,
                        };
                    }
                }
                let b = MatRef::from_strided_slice(&data, 4, n, rs, cs).unwrap();
                for (ors, ocs) in [(n, 1), (n + 2, 1), (1, 4), (2 * n + 1, 2)] {
                    let len = 2 * ors + (n - 1) * ocs + 1;
                    let mut buf = vec![77.; len + 2];
                    let mut expected = buf.clone();
                    let out =
                        MatMut::from_strided_slice_mut(&mut buf[1..=len], 3, n, ors, ocs).unwrap();
                    spmm_csr_view_into(a, b, out).unwrap();
                    for i in 0..3 {
                        let (indices, values) = a.row_entries(i).unwrap();
                        for j in 0..n {
                            expected[1 + i * ors + j * ocs] = indices
                                .iter()
                                .zip(values)
                                .fold(0., |s, (&k, &v)| v.mul_add(b[(k as usize, j)], s));
                        }
                    }
                    for (got, want) in buf.iter().zip(expected) {
                        assert_eq!(got.to_bits(), want.to_bits());
                    }
                }
            }
        }
    }

    #[test]
    fn spmm_independent_layouts_preserve_padding() {
        let a = CsrMat::new(2, 3, vec![7, 9, 10], vec![0, 2, 1], vec![2., -1., 3.]).unwrap();
        for (rs, cs) in [(2, 1), (1, 3), (4, 1), (5, 2)] {
            let mut data = [f64::NAN; 14];
            for i in 0..3 {
                for j in 0..2 {
                    data[i * rs + j * cs] = (i * 2 + j + 1) as f64;
                }
            }
            let b = MatRef::from_strided_slice(&data, 3, 2, rs, cs).unwrap();
            for (out_rs, out_cs) in [(2, 1), (1, 2), (4, 1), (5, 2)] {
                let mut output = [77.; 9];
                let out =
                    MatMut::from_strided_slice_mut(&mut output, 2, 2, out_rs, out_cs).unwrap();
                spmm_csr_view_into(a.as_view(), b, out).unwrap();
                let mut expected = [77.; 9];
                expected[0] = -3.;
                expected[out_cs] = -2.;
                expected[out_rs] = 9.;
                expected[out_rs + out_cs] = 12.;
                assert_eq!(output, expected);
            }
        }
    }

    #[test]
    fn spmm_input_errors_leave_output_unchanged() {
        let a = CsrMat::<f64>::zeros(1, 3).unwrap();
        let mut scores = [7.; 3];
        let mut out = MatMut::from_strided_slice_mut(&mut scores, 1, 2, 1, 2).unwrap();
        let data = [1., f64::INFINITY, 2., 3., f64::NAN, 4.];
        let b = MatRef::from_row_major_slice(&data, 3, 2).unwrap();
        assert!(matches!(
            spmm_csr_view_into(a.as_view(), b, out.reborrow_mut()),
            Err(Error::NonFiniteInput { index: 2, .. })
        ));
        for bad in [b.transpose(), b.subcols(0, 1).unwrap()] {
            assert!(matches!(
                spmm_csr_view_into(a.as_view(), bad, out.reborrow_mut()),
                Err(Error::DimensionMismatch { .. })
            ));
        }
        let huge = CsrMat::<f64>::zeros(1, usize::MAX).unwrap();
        let broadcast = MatRef::from_strided_slice(&[1.], usize::MAX, 2, 0, 0).unwrap();
        assert!(matches!(
            spmm_csr_view_into(huge.as_view(), broadcast, out),
            Err(Error::InvalidInput { .. })
        ));
        assert!(matches!(
            spmm_csr_into(a.as_view(), &data, 2, &mut scores[..2]),
            Err(Error::NonFiniteInput { index: 1, .. })
        ));
        assert_eq!(scores, [7.; 3]);
    }

    #[test]
    fn spmm_view_handles_empty_inner_dimension_and_arithmetic_overflow() {
        let empty = CsrMat::<f64>::zeros(2, 0).unwrap();
        let mut scores = [7.; 4];
        let mut out = MatMut::from_col_major_slice_mut(&mut scores, 2, 2).unwrap();
        let b = MatRef::from_row_major_slice(&[], 0, 2).unwrap();
        spmm_csr_view_into(empty.as_view(), b, out.reborrow_mut()).unwrap();
        assert_eq!(out.as_ref().as_storage_slice(), &[0.; 4]);
        let a = CsrMat::new(2, 1, vec![0, 1, 1], vec![0], vec![f64::MAX]).unwrap();
        let b = MatRef::from_row_major_slice(&[1., 2.], 1, 2).unwrap();
        assert!(matches!(
            spmm_csr_view_into(a.as_view(), b, out),
            Err(Error::NumericalInstability { .. })
        ));
    }
}
