//! Level-2 BLAS matrix-vector kernels with layout-aware unit-stride dispatch, zero-allocation
//! `*_into` / `*_in_place` entry points, and fail-closed validation.

mod comp_gemv;
mod syr_trmv;

pub use comp_gemv::{
    compensated_gemv_into, compensated_gemv_t_into, compensated_sym_lower_residual_eft,
    compensated_symv_lower_into,
};
pub use syr_trmv::{syr_into, syr2_into, trmv_lower_in_place, trmv_lower_t_in_place};

use linearspan_core::{
    Col, Error, MatMut, MatRef, Result,
    exact::{sum_triple_products, sum_triple_products_gradual},
    validate_finite_mat_named, validate_finite_slice_named, validate_square_mat,
};

use crate::blas1::{axpy_slice, scal};
use crate::products::{
    bounded_gradual, bounded_gradual_matrix, bounded_gradual_slice, matrix_bounded_gradual_fast,
    ordinary, ordinary_matrix, ordinary_slice,
};
use crate::simd::dot_dispatch;

#[inline]
fn check_gemv<const T: bool>(a: MatRef<'_, f64>, x_len: usize, y_len: Option<usize>) -> Result<()> {
    let (m, n) = if T { (a.ncols(), a.nrows()) } else { a.shape() };
    if x_len != n {
        return Err(Error::DimensionMismatch {
            context: if T {
                "gemv_t x length"
            } else {
                "gemv x length"
            }
            .to_owned(),
            expected: n,
            actual: x_len,
        });
    }
    if let Some(len) = y_len
        && len != m
    {
        return Err(Error::DimensionMismatch {
            context: if T {
                "gemv_t y length"
            } else {
                "gemv y length"
            }
            .to_owned(),
            expected: m,
            actual: len,
        });
    }
    crate::blas3::check_factor_size(a)
}

/// Internal GEMV for validated solver panels. Intermediates may round to
/// zero before the solver adds a pivot or the head of a reflector.
/// The caller is responsible for the range of the completed operation.
///
/// # Errors
///
/// Returns a shape error on mismatched dimensions or logical size overflow.
#[doc(hidden)]
#[inline]
pub fn gemv_panel_into(
    beta: f64,
    y: &mut [f64],
    alpha: f64,
    op: MatRef<'_, f64>,
    x: &[f64],
) -> Result<()> {
    check_gemv::<false>(op, x.len(), Some(y.len()))?;
    gemv_impl(beta, y, alpha, op, x)
}

/// Internal `y <- beta * y + alpha * A * x` assuming dimensions are already validated.
pub(crate) fn gemv_impl(
    beta: f64,
    y: &mut [f64],
    alpha: f64,
    a: MatRef<'_, f64>,
    x: &[f64],
) -> Result<()> {
    let m = a.nrows();
    let n = a.ncols();
    if m == 0 {
        return Ok(());
    }
    if n == 0 || alpha == 0.0 {
        if beta == 0.0 {
            y.fill(0.0);
        } else if beta != 1.0 {
            scal(beta, y);
        }
        return Ok(());
    }

    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    if crate::simd::try_gemv_avx512(beta, y, alpha, a, x)
        || crate::simd::try_gemv_avx2(beta, y, alpha, a, x)
    {
        return Ok(());
    }
    #[cfg(all(feature = "simd", target_arch = "aarch64"))]
    if crate::simd::try_gemv_neon(beta, y, alpha, a, x) {
        return Ok(());
    }

    if a.is_row_major() {
        if let Some(flat) = a.try_as_row_major_slice() {
            for (yi, row) in y.iter_mut().zip(flat.chunks_exact(n)) {
                let acc = dot_dispatch(row, x);
                *yi = if beta == 0.0 {
                    alpha * acc
                } else if beta == 1.0 {
                    alpha.mul_add(acc, *yi)
                } else {
                    alpha.mul_add(acc, beta * *yi)
                };
            }
            return Ok(());
        }
        for (i, yi) in y.iter_mut().enumerate() {
            let row_view = a.row(i)?;
            let acc = if let Some(row) = row_view.try_as_row_major_slice() {
                dot_dispatch(row, x)
            } else {
                let mut sum = 0.0_f64;
                for (j, &xj) in x.iter().enumerate() {
                    sum = a[(i, j)].mul_add(xj, sum);
                }
                sum
            };
            *yi = if beta == 0.0 {
                alpha * acc
            } else if beta == 1.0 {
                alpha.mul_add(acc, *yi)
            } else {
                alpha.mul_add(acc, beta * *yi)
            };
        }
        return Ok(());
    }

    if beta == 0.0 {
        y.fill(0.0);
    } else if beta != 1.0 {
        scal(beta, y);
    }

    if a.is_col_major() {
        if let Some(flat) = a.try_as_col_major_slice() {
            for (&xj, col) in x.iter().zip(flat.chunks_exact(m)) {
                let axj = alpha * xj;
                if axj != 0.0 {
                    axpy_slice(axj, col, y);
                }
            }
            return Ok(());
        }
        for (j, &xj) in x.iter().enumerate() {
            let axj = alpha * xj;
            if axj == 0.0 {
                continue;
            }
            let col_view = a.col(j)?;
            if let Some(col) = col_view.try_as_col_major_slice() {
                axpy_slice(axj, col, y);
            } else {
                for (i, yi) in y.iter_mut().enumerate() {
                    *yi = axj.mul_add(a[(i, j)], *yi);
                }
            }
        }
        return Ok(());
    }

    // General strided fallback: traverse in cache-friendly stride order.
    gemv_strided(y, alpha, a, x, a.row_stride() <= a.col_stride());
    Ok(())
}

fn gemv_strided(y: &mut [f64], alpha: f64, a: MatRef<'_, f64>, x: &[f64], by_column: bool) {
    if by_column {
        for (j, &xj) in x.iter().enumerate() {
            let axj = alpha * xj;
            if axj != 0.0 {
                for (i, yi) in y.iter_mut().enumerate() {
                    *yi = axj.mul_add(a[(i, j)], *yi);
                }
            }
        }
    } else {
        for (i, yi) in y.iter_mut().enumerate() {
            let mut sum = 0.0_f64;
            for (j, &xj) in x.iter().enumerate() {
                if xj != 0.0 {
                    sum = a[(i, j)].mul_add(xj, sum);
                }
            }
            *yi = alpha.mul_add(sum, *yi);
        }
    }
}

// Scan the original view so even transposed calls report the caller's
// column-major index. Only an exact zero in x can mask a poisoned entry.
fn gemv_matrix<const T: bool>(a: MatRef<'_, f64>, x: &[f64]) -> Result<bool> {
    if !x.contains(&0.0) {
        return ordinary_matrix("a", a, false);
    }
    if crate::simd::scan_fast_path::<true>(a, false) {
        return Ok(true);
    }
    let mut clean = true;
    for j in 0..a.ncols() {
        for i in 0..a.nrows() {
            let v = a[(i, j)];
            if x[if T { i } else { j }] == 0.0 {
                clean &= v.is_finite();
                continue;
            }
            if !v.is_finite() {
                return Err(Error::NonFiniteInput {
                    name: "a".to_owned(),
                    index: j * a.nrows() + i,
                });
            }
            clean &= ordinary(v);
        }
    }
    Ok(clean)
}

fn gemv_checked<const T: bool>(
    beta: f64,
    y: &mut [f64],
    alpha: f64,
    a: MatRef<'_, f64>,
    x: &[f64],
) -> Result<()> {
    validate_finite_slice_named("alpha", &[alpha])?;
    validate_finite_slice_named("beta", &[beta])?;
    let op = if T { a.transpose() } else { a };
    if y.is_empty() || x.is_empty() || alpha == 0.0 {
        if beta != 0.0 {
            validate_finite_slice_named("y", y)?;
            if beta != 1.0 {
                for &v in y.iter() {
                    let z = beta * v;
                    if !z.is_finite() || (v != 0.0 && z == 0.0) {
                        return Err(Error::NumericalInstability {
                            detail: "GEMV scaled entry outside f64 range".to_owned(),
                        });
                    }
                }
            }
        }
        return gemv_impl(beta, y, alpha, op, x);
    }

    // Three ordinary factors have no product bits below 2^-996.
    let ordinary_scalars = ordinary(alpha) && ordinary(beta);
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    if ordinary_scalars && crate::simd::try_checked_gemv(beta, y, alpha, op, x) {
        return Ok(());
    }
    let common = ordinary_slice("x", x)? && ordinary_scalars;
    let matrix = gemv_matrix::<T>(a, x)?;
    let output = beta == 0.0 || ordinary_slice("y", y)?;
    if common && matrix && output {
        return gemv_impl(beta, y, alpha, op, x);
    }

    // Preflight only exceptional rows. Recompute them on commit so a late
    // range error leaves y intact without allocating a temporary vector.
    gemv_exceptional_fallback::<false>(beta, y, alpha, op, x, common, matrix)
}

/// Shared atomic preflight + commit fallback for strict (`GRADUAL = false`) and
/// gradual-underflow (`GRADUAL = true`) GEMV rows whose active operands leave the
/// single-pass SIMD range or contain `x[j] == 0.0`-masked non-finite matrix entries.
pub(crate) fn gemv_exceptional_fallback<const GRADUAL: bool>(
    beta: f64,
    y: &mut [f64],
    alpha: f64,
    op: MatRef<'_, f64>,
    x: &[f64],
    common: bool,
    matrix: bool,
) -> Result<()> {
    let in_range = |v: f64| {
        if GRADUAL {
            bounded_gradual(v)
        } else {
            ordinary(v)
        }
    };
    let exceptional = |i: usize, old: f64| {
        let safe = |(j, &v): (usize, &f64)| v == 0.0 || in_range(op[(i, j)]);
        if common && in_range(old) && (matrix || x.iter().enumerate().all(safe)) {
            return None;
        }
        let terms = x
            .iter()
            .enumerate()
            .filter(|&(_, &v)| v != 0.0)
            .map(|(j, &v)| [op[(i, j)], v, alpha]);
        let iter = terms.chain((beta != 0.0).then_some([beta, old, 1.0]));
        Some(if GRADUAL {
            sum_triple_products_gradual(iter)
        } else {
            sum_triple_products(iter)
        })
    };
    for (i, v) in y.iter().enumerate() {
        if let Some(value) = exceptional(i, if beta == 0.0 { 0.0 } else { *v }) {
            value?;
        }
    }
    // A single-row subview may acquire a new layout. Keep the original
    // dispatch so another row cannot change this row's FMA order.
    let by_column = op.is_col_major() || op.row_stride() <= op.col_stride();
    for (i, v) in y.iter_mut().enumerate() {
        let old = if beta == 0.0 { 0.0 } else { *v };
        if let Some(value) = exceptional(i, old) {
            *v = value?;
        } else if op.is_row_major() {
            // Preserve the lane positions when a zero in x masks a
            // non-finite entry. A packed dot would evaluate 0 * NaN.
            let mut lanes = [0.; 5];
            let end = x.len() / 4 * 4;
            for (j, &xj) in x.iter().enumerate() {
                if xj != 0. {
                    let lane = if j < end { j % 4 } else { 4 };
                    lanes[lane] = op[(i, j)].mul_add(xj, lanes[lane]);
                }
            }
            let sum = ((lanes[0] + lanes[1]) + (lanes[2] + lanes[3])) + lanes[4];
            *v = if beta == 0. {
                alpha * sum
            } else {
                alpha.mul_add(sum, beta * old)
            };
        } else {
            *v = if beta == 0.0 { 0.0 } else { beta * old };
            gemv_strided(std::slice::from_mut(v), alpha, op.row(i)?, x, by_column);
        }
    }
    Ok(())
}

// Upper-only gradual matrix scan preserving canonical column-major indices and x[j] == 0.0 masking.
fn gemv_gradual_matrix<const T: bool>(a: MatRef<'_, f64>, x: &[f64]) -> Result<bool> {
    if !x.contains(&0.0) {
        return bounded_gradual_matrix("a", a);
    }
    if matrix_bounded_gradual_fast(a) {
        return Ok(true);
    }
    let mut clean = true;
    for j in 0..a.ncols() {
        for i in 0..a.nrows() {
            let v = a[(i, j)];
            if x[if T { i } else { j }] == 0.0 {
                clean &= v.is_finite();
                continue;
            }
            if !v.is_finite() {
                return Err(Error::NonFiniteInput {
                    name: "a".to_owned(),
                    index: j * a.nrows() + i,
                });
            }
            clean &= bounded_gradual(v);
        }
    }
    Ok(clean)
}

fn gemv_gradual_checked<const T: bool>(
    beta: f64,
    y: &mut [f64],
    alpha: f64,
    a: MatRef<'_, f64>,
    x: &[f64],
) -> Result<()> {
    validate_finite_slice_named("alpha", &[alpha])?;
    validate_finite_slice_named("beta", &[beta])?;
    let op = if T { a.transpose() } else { a };
    if y.is_empty() || x.is_empty() || alpha == 0.0 {
        if beta != 0.0 {
            validate_finite_slice_named("y", y)?;
            if beta != 1.0 {
                for &v in y.iter() {
                    let z = beta * v;
                    if !z.is_finite() {
                        return Err(Error::NumericalInstability {
                            detail: "GEMV scaled entry overflowed f64 range".to_owned(),
                        });
                    }
                }
            }
        }
        return gemv_impl(beta, y, alpha, op, x);
    }

    let bounded_scalars = bounded_gradual(alpha) && bounded_gradual(beta);
    let common = bounded_gradual_slice("x", x)? && bounded_scalars;
    let matrix = gemv_gradual_matrix::<T>(a, x)?;
    let output = beta == 0.0 || bounded_gradual_slice("y", y)?;
    if common && matrix && output {
        return gemv_impl(beta, y, alpha, op, x);
    }
    gemv_exceptional_fallback::<true>(beta, y, alpha, op, x, common, matrix)
}

/// Compute $y \leftarrow \beta y + \alpha A x$ in place with layout-aware unit-stride dispatch
/// and strictly zero heap allocations.
///
/// When `beta == 0.0`, pre-existing entries in `y` (including `NaN` or `±Inf` from an
/// uninitialized scratch buffer) are overwritten without multiplying by `0.0`.
///
/// # Errors
///
/// Returns [`Error::DimensionMismatch`] if `x.len() != a.ncols()` or `y.len() != a.nrows()`.
/// Returns [`Error::InvalidInput`] on logical size overflow, [`Error::NonFiniteInput`] for
/// non-finite active inputs, or [`Error::NumericalInstability`] on an out-of-range result.
/// Zero entries of `x` mask the corresponding matrix terms. Errors leave `y` unchanged.
pub fn gemv_into(
    beta: f64,
    y: &mut [f64],
    alpha: f64,
    a: MatRef<'_, f64>,
    x: &[f64],
) -> Result<()> {
    check_gemv::<false>(a, x.len(), Some(y.len()))?;
    gemv_checked::<false>(beta, y, alpha, a, x)
}

/// Compute $y = A x$, returning a newly allocated 64-byte aligned [`Col<f64>`].
///
/// # Errors
///
/// Returns [`Error::DimensionMismatch`] if `x.len() != a.ncols()` or
/// [`Error::AllocationFailed`] if allocation fails.
/// Returns [`Error::InvalidInput`] on logical size overflow, [`Error::NonFiniteInput`] for
/// non-finite active inputs, or [`Error::NumericalInstability`] on an out-of-range result.
pub fn gemv(a: MatRef<'_, f64>, x: &[f64]) -> Result<Col<f64>> {
    check_gemv::<false>(a, x.len(), None)?;
    let mut y = Col::<f64>::try_zeros(a.nrows())?;
    gemv_checked::<false>(0.0, y.as_mut_slice(), 1.0, a, x)?;
    Ok(y)
}

/// Compute $y \leftarrow \beta y + \alpha A^\top x$ in place with layout-aware unit-stride
/// dispatch and strictly zero heap allocations.
///
/// When `beta == 0.0`, pre-existing entries in `y` (including `NaN` or `±Inf`) are overwritten
/// without multiplying by `0.0`.
///
/// # Errors
///
/// Returns [`Error::DimensionMismatch`] if `x.len() != a.nrows()` or `y.len() != a.ncols()`.
/// Returns [`Error::InvalidInput`] on logical size overflow, [`Error::NonFiniteInput`] for
/// non-finite active inputs, or [`Error::NumericalInstability`] on an out-of-range result.
/// Zero entries of `x` mask the corresponding matrix terms. Errors leave `y` unchanged.
pub fn gemv_t_into(
    beta: f64,
    y: &mut [f64],
    alpha: f64,
    a: MatRef<'_, f64>,
    x: &[f64],
) -> Result<()> {
    check_gemv::<true>(a, x.len(), Some(y.len()))?;
    gemv_checked::<true>(beta, y, alpha, a, x)
}

/// Compute $y = A^\top x$, returning a newly allocated 64-byte aligned [`Col<f64>`].
///
/// # Errors
///
/// Returns [`Error::DimensionMismatch`] if `x.len() != a.nrows()` or
/// [`Error::AllocationFailed`] if allocation fails.
/// Returns [`Error::InvalidInput`] on logical size overflow, [`Error::NonFiniteInput`] for
/// non-finite active inputs, or [`Error::NumericalInstability`] on an out-of-range result.
pub fn gemv_t(a: MatRef<'_, f64>, x: &[f64]) -> Result<Col<f64>> {
    check_gemv::<true>(a, x.len(), None)?;
    let mut y = Col::<f64>::try_zeros(a.ncols())?;
    gemv_checked::<true>(0.0, y.as_mut_slice(), 1.0, a, x)?;
    Ok(y)
}

/// Compute $y \leftarrow \beta y + \alpha A x$ in place with IEEE-754 gradual underflow,
/// layout-aware unit-stride dispatch, and strictly zero heap allocations.
///
/// Unlike [`gemv_into`], which rejects nonzero rows that round to zero via
/// [`Error::NumericalInstability`], `gemv_gradual_into` allows subnormal and underflowing
/// entries (`|v| < 2^280`) to run directly in a single full-speed SIMD pass, while still
/// failing closed on non-finite active inputs ([`Error::NonFiniteInput`]) and genuine
/// overflow beyond `f64::MAX` ([`Error::NumericalInstability`]) without mutating `y`.
///
/// When `beta == 0.0`, pre-existing entries in `y` (including `NaN` or `±Inf`) are
/// overwritten without multiplying by `0.0`. Zero entries of `x` mask the corresponding
/// columns of `a`.
///
/// # Errors
///
/// Returns [`Error::DimensionMismatch`] if `x.len() != a.ncols()` or `y.len() != a.nrows()`,
/// [`Error::InvalidInput`] on logical size overflow, [`Error::NonFiniteInput`] for
/// non-finite active inputs, or [`Error::NumericalInstability`] if any row overflows
/// `f64::MAX`. Errors leave `y` unchanged.
pub fn gemv_gradual_into(
    beta: f64,
    y: &mut [f64],
    alpha: f64,
    a: MatRef<'_, f64>,
    x: &[f64],
) -> Result<()> {
    check_gemv::<false>(a, x.len(), Some(y.len()))?;
    gemv_gradual_checked::<false>(beta, y, alpha, a, x)
}

/// Compute $y \leftarrow \beta y + \alpha A^\top x$ in place with IEEE-754 gradual
/// underflow, layout-aware unit-stride dispatch, and strictly zero heap allocations.
///
/// Matches [`gemv_gradual_into`] on the transposed operator $A^\top$: subnormal and
/// underflowing inputs (`|v| < 2^280`) run directly in a single SIMD pass, while non-finite
/// active inputs and genuine overflow beyond `f64::MAX` fail closed without mutating `y`.
///
/// # Errors
///
/// Returns [`Error::DimensionMismatch`] if `x.len() != a.nrows()` or `y.len() != a.ncols()`,
/// [`Error::InvalidInput`] on logical size overflow, [`Error::NonFiniteInput`] for
/// non-finite active inputs, or [`Error::NumericalInstability`] if any row overflows
/// `f64::MAX`. Errors leave `y` unchanged.
pub fn gemv_t_gradual_into(
    beta: f64,
    y: &mut [f64],
    alpha: f64,
    a: MatRef<'_, f64>,
    x: &[f64],
) -> Result<()> {
    check_gemv::<true>(a, x.len(), Some(y.len()))?;
    gemv_gradual_checked::<true>(beta, y, alpha, a, x)
}

#[inline]
fn validate_finite_full_mat(name: &str, a: MatRef<'_, f64>) -> Result<()> {
    if a.is_empty() || crate::simd::scan_fast_path::<false>(a, false) {
        return Ok(());
    }
    validate_finite_mat_named(name, a)
}

#[inline]
fn validate_finite_lower_mat(name: &str, a: MatRef<'_, f64>) -> Result<()> {
    if a.is_empty() || crate::simd::scan_fast_path::<false>(a, true) {
        return Ok(());
    }
    let n = a.nrows();
    if let Some((data, ld)) = a.try_strided_col_major() {
        for j in 0..n {
            let start = j * ld + j;
            validate_finite_slice_named(name, &data[start..start + (n - j)]).map_err(|err| {
                match err {
                    Error::NonFiniteInput { name, index } => Error::NonFiniteInput {
                        name,
                        index: j * n + j + index,
                    },
                    other => other,
                }
            })?;
        }
        return Ok(());
    }
    if let Some((data, rs)) = a.try_strided_row_major() {
        let clean = (0..n).all(|i| {
            data[i * rs..=i * rs + i]
                .iter()
                .fold(true, |ok, v| ok & v.is_finite())
        });
        if clean {
            return Ok(());
        }
    }
    for j in 0..n {
        for i in j..n {
            if !a[(i, j)].is_finite() {
                return Err(Error::NonFiniteInput {
                    name: name.to_owned(),
                    index: j * n + i,
                });
            }
        }
    }
    Ok(())
}

/// Compute symmetric matrix-vector product $y \leftarrow \beta y + \alpha A x$ in place with
/// strictly zero heap allocations.
///
/// Reads **only the lower triangle** ($i \ge j$) of `a_sym` so both lower-triangular-only and
/// fully populated symmetric matrices produce identical results without touching the strict
/// upper triangle. When `beta == 0.0`, pre-existing values in `y` (including `NaN` or `±Inf`)
/// are overwritten cleanly without multiplying by `0.0`.
///
/// # Errors
///
/// Returns [`Error::DimensionMismatch`] if `a_sym` is not square or `x.len()` / `y.len()`
/// do not match `a_sym.nrows()`, [`Error::InvalidInput`] on logical size overflow, or
/// [`Error::NonFiniteInput`] if `alpha`, `beta`, active `x`, the active lower triangle of
/// `a_sym` (when `alpha != 0.0`), or `y` (when `beta != 0.0`) contains `NaN` or `±Inf`.
/// Errors leave `y` unchanged.
pub fn symv_into(
    beta: f64,
    y: &mut [f64],
    alpha: f64,
    a_sym: MatRef<'_, f64>,
    x: &[f64],
) -> Result<()> {
    let n = validate_square_mat(a_sym)?;
    if x.len() != n {
        return Err(Error::DimensionMismatch {
            context: "symv x length".to_owned(),
            expected: n,
            actual: x.len(),
        });
    }
    if y.len() != n {
        return Err(Error::DimensionMismatch {
            context: "symv y length".to_owned(),
            expected: n,
            actual: y.len(),
        });
    }
    crate::blas3::check_factor_size(a_sym)?;
    validate_finite_slice_named("alpha", &[alpha])?;
    validate_finite_slice_named("beta", &[beta])?;
    if n == 0 {
        return Ok(());
    }
    if alpha != 0.0 {
        validate_finite_slice_named("x", x)?;
        validate_finite_lower_mat("a_sym", a_sym)?;
    }
    if beta != 0.0 {
        validate_finite_slice_named("y", y)?;
    }
    symv_impl(beta, y, alpha, a_sym, x)
}

/// Contribution of the first k lower columns of an n × n symmetric
/// matrix to the product with x. SymEig passes a column-major n × k
/// panel, including all entries below its leading square. Overwrite y.
#[doc(hidden)]
pub fn symv_lower_panel_into(y: &mut [f64], panel: MatRef<'_, f64>, x: &[f64]) -> Result<()> {
    if panel.ncols() > panel.nrows() || !panel.is_col_major() {
        return Err(Error::InvalidInput {
            detail: "SYMV requires a column-major panel with at least as many rows as columns"
                .to_owned(),
        });
    }
    symv_impl(0.0, y, 1.0, panel, x)
}

// The only rectangular input is a column-major panel. Keep the square
// row-major and general strided paths unchanged.
fn symv_impl(
    beta: f64,
    y: &mut [f64],
    alpha: f64,
    a_sym: MatRef<'_, f64>,
    x: &[f64],
) -> Result<()> {
    let n = a_sym.nrows();
    if x.len() != n {
        return Err(Error::DimensionMismatch {
            context: "symv x length".to_owned(),
            expected: n,
            actual: x.len(),
        });
    }
    if y.len() != n {
        return Err(Error::DimensionMismatch {
            context: "symv y length".to_owned(),
            expected: n,
            actual: y.len(),
        });
    }
    if n == 0 {
        return Ok(());
    }

    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    if crate::simd::try_symv_lower_avx512(beta, y, alpha, a_sym, x)
        || crate::simd::try_symv_lower_avx2(beta, y, alpha, a_sym, x)
    {
        return Ok(());
    }

    if beta == 0.0 {
        y.fill(0.0);
    } else if beta != 1.0 {
        scal(beta, y);
    }
    if alpha == 0.0 {
        return Ok(());
    }

    if a_sym.is_col_major() {
        for j in 0..a_sym.ncols() {
            let xj = x[j];
            let axj = alpha * xj;
            let col_view = a_sym.col(j)?;
            if let Some(col) = col_view.try_as_col_major_slice() {
                y[j] = axj.mul_add(col[j], y[j]);
                if j + 1 < n {
                    let tail = &col[j + 1..n];
                    if axj != 0.0 {
                        axpy_slice(axj, tail, &mut y[j + 1..n]);
                    }
                    let dot_tail = dot_dispatch(tail, &x[j + 1..n]);
                    y[j] = alpha.mul_add(dot_tail, y[j]);
                }
            } else {
                y[j] = axj.mul_add(a_sym[(j, j)], y[j]);
                let mut sum = 0.0_f64;
                for i in (j + 1)..n {
                    let a_ij = a_sym[(i, j)];
                    y[i] = axj.mul_add(a_ij, y[i]);
                    sum = a_ij.mul_add(x[i], sum);
                }
                y[j] = alpha.mul_add(sum, y[j]);
            }
        }
        return Ok(());
    }

    if a_sym.is_row_major() {
        for i in 0..n {
            let xi = x[i];
            let axi = alpha * xi;
            let row_view = a_sym.row(i)?;
            if let Some(row) = row_view.try_as_row_major_slice() {
                let prefix = &row[..i];
                let dot_pre = dot_dispatch(prefix, &x[..i]);
                y[i] = alpha.mul_add(row[i].mul_add(xi, dot_pre), y[i]);
                if axi != 0.0 && i > 0 {
                    axpy_slice(axi, prefix, &mut y[..i]);
                }
            } else {
                let mut sum = a_sym[(i, i)] * xi;
                for j in 0..i {
                    let a_ij = a_sym[(i, j)];
                    sum = a_ij.mul_add(x[j], sum);
                    y[j] = axi.mul_add(a_ij, y[j]);
                }
                y[i] = alpha.mul_add(sum, y[i]);
            }
        }
        return Ok(());
    }

    // General strided fallback (lower triangle i >= j).
    for j in 0..n {
        let axj = alpha * x[j];
        y[j] = axj.mul_add(a_sym[(j, j)], y[j]);
        let mut sum = 0.0_f64;
        for i in (j + 1)..n {
            let a_ij = a_sym[(i, j)];
            y[i] = axj.mul_add(a_ij, y[i]);
            sum = a_ij.mul_add(x[i], sum);
        }
        y[j] = alpha.mul_add(sum, y[j]);
    }
    Ok(())
}

/// Compute the symmetric quadratic form $v^\top M v$ with strictly zero heap allocations.
///
/// Reads **only the lower triangle** ($i \ge j$) of `m` via
/// $\sum_i M_{ii} v_i^2 + 2 \sum_{i > j} v_i M_{ij} v_j$, so both lower-triangular-only and
/// fully populated symmetric matrices work identically without inspecting the strict upper
/// triangle.
///
/// # Errors
///
/// Returns [`Error::DimensionMismatch`] for incompatible shapes, [`Error::InvalidInput`]
/// for a logical size overflow, [`Error::NonFiniteInput`] for a non-finite vector
/// or lower triangle, or [`Error::NumericalInstability`] if an extreme-scale
/// result overflows or a nonzero form rounds to zero.
pub fn quad_form(v: &[f64], m: MatRef<'_, f64>) -> Result<f64> {
    let n = validate_square_mat(m)?;
    if v.len() != n {
        return Err(Error::DimensionMismatch {
            context: "quad_form vector length".to_owned(),
            expected: n,
            actual: v.len(),
        });
    }
    if n == 0 {
        return Ok(0.0);
    }

    crate::blas3::check_factor_size(m)?;
    let ordinary_v = crate::products::ordinary_slice("v", v)?;
    let ordinary_m = crate::products::ordinary_matrix("m", m, true)?;
    if !(ordinary_v && ordinary_m) {
        return crate::products::exact_quadratic(v, m);
    }

    let mut diag_sum = 0.0_f64;
    let mut off_sum = 0.0_f64;

    if m.is_col_major() {
        for j in 0..n {
            let vj = v[j];
            let col_view = m.col(j)?;
            if let Some(col) = col_view.try_as_col_major_slice() {
                diag_sum = (vj * vj).mul_add(col[j], diag_sum);
                if j + 1 < n {
                    let tail_dot = dot_dispatch(&col[j + 1..n], &v[j + 1..n]);
                    off_sum = vj.mul_add(tail_dot, off_sum);
                }
            } else {
                diag_sum = (vj * vj).mul_add(m[(j, j)], diag_sum);
                let mut sum = 0.0_f64;
                for i in (j + 1)..n {
                    sum = m[(i, j)].mul_add(v[i], sum);
                }
                off_sum = vj.mul_add(sum, off_sum);
            }
        }
    } else if m.is_row_major() {
        for i in 0..n {
            let vi = v[i];
            let row_view = m.row(i)?;
            if let Some(row) = row_view.try_as_row_major_slice() {
                diag_sum = (vi * vi).mul_add(row[i], diag_sum);
                if i > 0 {
                    let pre_dot = dot_dispatch(&row[..i], &v[..i]);
                    off_sum = vi.mul_add(pre_dot, off_sum);
                }
            } else {
                diag_sum = (vi * vi).mul_add(m[(i, i)], diag_sum);
                let mut sum = 0.0_f64;
                for j in 0..i {
                    sum = m[(i, j)].mul_add(v[j], sum);
                }
                off_sum = vi.mul_add(sum, off_sum);
            }
        }
    } else {
        for j in 0..n {
            let vj = v[j];
            diag_sum = (vj * vj).mul_add(m[(j, j)], diag_sum);
            let mut sum = 0.0_f64;
            for i in (j + 1)..n {
                sum = m[(i, j)].mul_add(v[i], sum);
            }
            off_sum = vj.mul_add(sum, off_sum);
        }
    }

    Ok(2.0_f64.mul_add(off_sum, diag_sum))
}

/// Perform the rank-1 outer-product update $A \leftarrow A + \alpha x y^\top$ in place with
/// layout-aware unit-stride dispatch and strictly zero heap allocations.
///
/// # Errors
///
/// Returns [`Error::DimensionMismatch`] if `x.len() != a.nrows()` or `y.len() != a.ncols()`,
/// [`Error::InvalidInput`] on logical size overflow, or [`Error::NonFiniteInput`] if `alpha`,
/// active `x` / `y` (when `alpha != 0.0`), or `a` contains `NaN` or `±Inf`. Errors leave `a`
/// unchanged.
pub fn ger_into(alpha: f64, x: &[f64], y: &[f64], mut a: MatMut<'_, f64>) -> Result<()> {
    let m = a.nrows();
    let n = a.ncols();
    if x.len() != m {
        return Err(Error::DimensionMismatch {
            context: "ger x length".to_owned(),
            expected: m,
            actual: x.len(),
        });
    }
    if y.len() != n {
        return Err(Error::DimensionMismatch {
            context: "ger y length".to_owned(),
            expected: n,
            actual: y.len(),
        });
    }
    crate::blas3::check_factor_size(a.as_ref())?;
    validate_finite_slice_named("alpha", &[alpha])?;
    if m == 0 || n == 0 {
        return Ok(());
    }
    if alpha != 0.0 {
        validate_finite_slice_named("x", x)?;
        validate_finite_slice_named("y", y)?;
    }
    validate_finite_full_mat("a", a.as_ref())?;
    if alpha == 0.0 {
        return Ok(());
    }

    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    if crate::simd::try_ger_avx512(alpha, x, y, &mut a)
        || crate::simd::try_ger_avx2(alpha, x, y, &mut a)
    {
        return Ok(());
    }

    if a.is_col_major() {
        if let Some(flat) = a.try_as_col_major_slice_mut() {
            for (&yj, col) in y.iter().zip(flat.chunks_exact_mut(m)) {
                let ayj = alpha * yj;
                if ayj != 0.0 {
                    axpy_slice(ayj, x, col);
                }
            }
            return Ok(());
        }
        let mut rem = a;
        for &yj in y {
            let (mut col_view, next) = rem.split_at_col_mut(1)?;
            rem = next;
            let ayj = alpha * yj;
            if ayj == 0.0 {
                continue;
            }
            if let Some(col) = col_view.try_as_col_major_slice_mut() {
                axpy_slice(ayj, x, col);
            } else {
                for (i, &xi) in x.iter().enumerate() {
                    col_view[(i, 0)] = ayj.mul_add(xi, col_view[(i, 0)]);
                }
            }
        }
        return Ok(());
    }

    if a.is_row_major() {
        if let Some(flat) = a.try_as_row_major_slice_mut() {
            for (&xi, row) in x.iter().zip(flat.chunks_exact_mut(n)) {
                let axi = alpha * xi;
                if axi != 0.0 {
                    axpy_slice(axi, y, row);
                }
            }
            return Ok(());
        }
        let mut rem = a;
        for &xi in x {
            let (mut row_view, next) = rem.split_at_row_mut(1)?;
            rem = next;
            let axi = alpha * xi;
            if axi == 0.0 {
                continue;
            }
            if let Some(row) = row_view.try_as_row_major_slice_mut() {
                axpy_slice(axi, y, row);
            } else {
                for (j, &yj) in y.iter().enumerate() {
                    row_view[(0, j)] = axi.mul_add(yj, row_view[(0, j)]);
                }
            }
        }
        return Ok(());
    }

    // General strided fallback.
    if a.row_stride() <= a.col_stride() {
        for (j, &yj) in y.iter().enumerate() {
            let ayj = alpha * yj;
            if ayj != 0.0 {
                for (i, &xi) in x.iter().enumerate() {
                    a[(i, j)] = ayj.mul_add(xi, a[(i, j)]);
                }
            }
        }
    } else {
        for (i, &xi) in x.iter().enumerate() {
            let axi = alpha * xi;
            if axi != 0.0 {
                for (j, &yj) in y.iter().enumerate() {
                    a[(i, j)] = axi.mul_add(yj, a[(i, j)]);
                }
            }
        }
    }
    Ok(())
}

/// Validate that all diagonal pivots of a square triangular matrix are finite and nonzero.
#[inline]
pub(crate) fn validate_triangular_pivots(tri: MatRef<'_, f64>, context: &str) -> Result<()> {
    let n = tri.nrows();
    for i in 0..n {
        let diag = tri[(i, i)];
        if !diag.is_finite() || diag == 0.0 {
            return Err(Error::SingularMatrix {
                detail: format!("{context}: zero or non-finite pivot {diag} at index {i}"),
            });
        }
    }
    Ok(())
}

// A column starts at j * ld, including a padded view. Solve four
// entries in substitution order, then sweep their common tail once.
// A zero entry skips its column, including any poisoned elements.
fn solve_columns<const LOWER: bool>(data: &[f64], ld: usize, unit_diag: bool, b: &mut [f64]) {
    crate::blas1::with_fma(
        #[inline(always)]
        || {
            let n = b.len();
            let index = |i| if LOWER { i } else { n - 1 - i };
            let mut i = 0;
            while i + 4 <= n {
                let cols: [&[f64]; 4] = core::array::from_fn(|k| &data[index(i + k) * ld..][..n]);
                let mut coeff = [0.0_f64; 4];
                for k in 0..4 {
                    let j = index(i + k);
                    let mut v = b[j];
                    for p in 0..k {
                        if coeff[p] != 0.0 {
                            v = coeff[p].mul_add(cols[p][j], v);
                        }
                    }
                    if !unit_diag {
                        v /= cols[k][j];
                    }
                    b[j] = v;
                    coeff[k] = -v;
                }
                let tail = if LOWER { i + 4..n } else { 0..n - i - 4 };
                let [c0, c1, c2, c3] = cols.map(|col| &col[tail.clone()]);
                let out = &mut b[tail];
                if coeff.iter().all(|&x| x != 0.0) {
                    for (j, y) in out.iter_mut().enumerate() {
                        let v = coeff[0].mul_add(c0[j], *y);
                        let v = coeff[1].mul_add(c1[j], v);
                        let v = coeff[2].mul_add(c2[j], v);
                        *y = coeff[3].mul_add(c3[j], v);
                    }
                } else {
                    for (x, col) in coeff.into_iter().zip([c0, c1, c2, c3]) {
                        if x != 0.0 {
                            crate::simd::axpy_scalar_4way(x, col, out);
                        }
                    }
                }
                i += 4;
            }
            // At most three entries remain. No column extends beyond them.
            for k in i..n {
                let j = index(k);
                let col = &data[j * ld..][..n];
                if !unit_diag {
                    b[j] /= col[j];
                }
                let x = -b[j];
                if x != 0.0 {
                    let tail = if LOWER { j + 1..n } else { 0..j };
                    for r in tail {
                        b[r] = x.mul_add(col[r], b[r]);
                    }
                }
            }
        },
    );
}

/// Internal forward substitution $L x = b$ (optionally unit-diagonal) assuming dimensions and
/// pivots are already validated.
pub(crate) fn trsv_lower_validated(
    l: MatRef<'_, f64>,
    unit_diag: bool,
    b: &mut [f64],
) -> Result<()> {
    let n = l.nrows();
    if n == 0 {
        return Ok(());
    }

    if let Some((data, ld)) = l.try_strided_col_major() {
        solve_columns::<true>(data, ld, unit_diag, b);
        return Ok(());
    }

    if l.is_row_major() {
        for i in 0..n {
            let row_view = l.row(i)?;
            if let Some(row) = row_view.try_as_row_major_slice() {
                if i > 0 {
                    b[i] -= dot_dispatch(&row[..i], &b[..i]);
                }
                if !unit_diag {
                    b[i] /= row[i];
                }
            } else {
                let mut sum = 0.0_f64;
                for j in 0..i {
                    sum = l[(i, j)].mul_add(b[j], sum);
                }
                b[i] -= sum;
                if !unit_diag {
                    b[i] /= l[(i, i)];
                }
            }
        }
        return Ok(());
    }

    // General strided fallback.
    if l.row_stride() <= l.col_stride() {
        for j in 0..n {
            if !unit_diag {
                b[j] /= l[(j, j)];
            }
            let xj = b[j];
            if xj != 0.0 {
                for i in (j + 1)..n {
                    b[i] = (-xj).mul_add(l[(i, j)], b[i]);
                }
            }
        }
    } else {
        for i in 0..n {
            let mut sum = 0.0_f64;
            for j in 0..i {
                sum = l[(i, j)].mul_add(b[j], sum);
            }
            b[i] -= sum;
            if !unit_diag {
                b[i] /= l[(i, i)];
            }
        }
    }
    Ok(())
}

/// Internal backward substitution $U x = b$ assuming dimensions and pivots are already validated.
pub(crate) fn trsv_upper_validated(u: MatRef<'_, f64>, b: &mut [f64]) -> Result<()> {
    let n = u.nrows();
    if n == 0 {
        return Ok(());
    }

    if let Some((data, ld)) = u.try_strided_col_major() {
        solve_columns::<false>(data, ld, false, b);
        return Ok(());
    }

    if u.is_row_major() {
        for i in (0..n).rev() {
            let row_view = u.row(i)?;
            if let Some(row) = row_view.try_as_row_major_slice() {
                if i + 1 < n {
                    b[i] -= dot_dispatch(&row[i + 1..n], &b[i + 1..n]);
                }
                b[i] /= row[i];
            } else {
                let mut sum = 0.0_f64;
                for j in (i + 1)..n {
                    sum = u[(i, j)].mul_add(b[j], sum);
                }
                b[i] -= sum;
                b[i] /= u[(i, i)];
            }
        }
        return Ok(());
    }

    // General strided fallback.
    if u.row_stride() <= u.col_stride() {
        for j in (0..n).rev() {
            b[j] /= u[(j, j)];
            let xj = b[j];
            if xj != 0.0 {
                for i in 0..j {
                    b[i] = (-xj).mul_add(u[(i, j)], b[i]);
                }
            }
        }
    } else {
        for i in (0..n).rev() {
            let mut sum = 0.0_f64;
            for j in (i + 1)..n {
                sum = u[(i, j)].mul_add(b[j], sum);
            }
            b[i] -= sum;
            b[i] /= u[(i, i)];
        }
    }
    Ok(())
}

/// Solve the lower-triangular system $L x = b$ in place (overwriting `b` with $x$).
///
/// Reads only the lower triangle ($i \ge j$) of `l`. All diagonal pivots are validated before
/// mutating `b`. Performs strictly zero heap allocations.
///
/// # Errors
///
/// Returns [`Error::DimensionMismatch`] if `l` is not square or `b.len() != l.nrows()`, or
/// [`Error::SingularMatrix`] if any diagonal entry of `l` is zero or non-finite.
pub fn trsv_lower_in_place(l: MatRef<'_, f64>, b: &mut [f64]) -> Result<()> {
    let n = validate_square_mat(l)?;
    if b.len() != n {
        return Err(Error::DimensionMismatch {
            context: "trsv_lower rhs length".to_owned(),
            expected: n,
            actual: b.len(),
        });
    }
    validate_triangular_pivots(l, "trsv_lower")?;
    trsv_lower_validated(l, false, b)
}

/// Solve the unit-lower-triangular system $L x = b$ in place (implicit diagonal $L_{ii} = 1$).
///
/// Reads only the strictly lower triangle ($i > j$) of `l` (never inspects the diagonal or
/// upper triangle). Performs strictly zero heap allocations.
///
/// # Errors
///
/// Returns [`Error::DimensionMismatch`] if `l` is not square or `b.len() != l.nrows()`.
pub fn trsv_unit_lower_in_place(l: MatRef<'_, f64>, b: &mut [f64]) -> Result<()> {
    let n = validate_square_mat(l)?;
    if b.len() != n {
        return Err(Error::DimensionMismatch {
            context: "trsv_unit_lower rhs length".to_owned(),
            expected: n,
            actual: b.len(),
        });
    }
    trsv_lower_validated(l, true, b)
}

/// Solve the transposed lower-triangular system $L^\top x = b$ in place (overwriting `b`
/// with $x$).
///
/// Reads only the lower triangle ($i \ge j$) of `l` via zero-copy transpose. All diagonal
/// pivots are validated before mutating `b`. Performs strictly zero heap allocations.
///
/// # Errors
///
/// Returns [`Error::DimensionMismatch`] if `l` is not square or `b.len() != l.nrows()`, or
/// [`Error::SingularMatrix`] if any diagonal entry of `l` is zero or non-finite.
pub fn trsv_lower_t_in_place(l: MatRef<'_, f64>, b: &mut [f64]) -> Result<()> {
    let n = validate_square_mat(l)?;
    if b.len() != n {
        return Err(Error::DimensionMismatch {
            context: "trsv_lower_t rhs length".to_owned(),
            expected: n,
            actual: b.len(),
        });
    }
    validate_triangular_pivots(l, "trsv_lower_t")?;
    trsv_upper_validated(l.transpose(), b)
}

/// Solve the upper-triangular system $U x = b$ in place (overwriting `b` with $x$).
///
/// Reads only the upper triangle ($i \le j$) of `u`. All diagonal pivots are validated before
/// mutating `b`. Performs strictly zero heap allocations.
///
/// # Errors
///
/// Returns [`Error::DimensionMismatch`] if `u` is not square or `b.len() != u.nrows()`, or
/// [`Error::SingularMatrix`] if any diagonal entry of `u` is zero or non-finite.
pub fn trsv_upper_in_place(u: MatRef<'_, f64>, b: &mut [f64]) -> Result<()> {
    let n = validate_square_mat(u)?;
    if b.len() != n {
        return Err(Error::DimensionMismatch {
            context: "trsv_upper rhs length".to_owned(),
            expected: n,
            actual: b.len(),
        });
    }
    validate_triangular_pivots(u, "trsv_upper")?;
    trsv_upper_validated(u, b)
}

/// Solve the transposed upper-triangular system $U^\top x = b$ in place (overwriting `b`
/// with $x$).
///
/// Reads only the upper triangle ($i \le j$) of `u` via zero-copy transpose. All diagonal
/// pivots are validated before mutating `b`. Performs strictly zero heap allocations.
///
/// # Errors
///
/// Returns [`Error::DimensionMismatch`] if `u` is not square or `b.len() != u.nrows()`, or
/// [`Error::SingularMatrix`] if any diagonal entry of `u` is zero or non-finite.
pub fn trsv_upper_t_in_place(u: MatRef<'_, f64>, b: &mut [f64]) -> Result<()> {
    let n = validate_square_mat(u)?;
    if b.len() != n {
        return Err(Error::DimensionMismatch {
            context: "trsv_upper_t rhs length".to_owned(),
            expected: n,
            actual: b.len(),
        });
    }
    validate_triangular_pivots(u, "trsv_upper_t")?;
    trsv_lower_validated(u.transpose(), false, b)
}

#[cfg(test)]
mod tests {
    use linearspan_core::{Error, Mat, MatMut, MatRef};

    use super::{
        gemv, gemv_gradual_into, gemv_into, gemv_t, gemv_t_gradual_into, gemv_t_into, ger_into,
        quad_form, symv_into, trsv_lower_in_place, trsv_lower_t_in_place, trsv_unit_lower_in_place,
        trsv_upper_in_place, trsv_upper_t_in_place,
    };

    #[test]
    fn zero_coefficients_skip_poisoned_inputs_across_layouts() {
        let poison = Mat::from_fn(5, 5, |_, _| f64::NAN);
        for a in [poison.as_ref(), poison.as_ref().transpose()] {
            let mut y = [f64::INFINITY; 5];
            gemv_into(-0.0, &mut y, 0.0, a, &[f64::INFINITY; 5]).unwrap();
            assert_eq!(y, [0.0; 5]);
            y.fill(2.0);
            symv_into(-1.5, &mut y, -0.0, a, &[f64::NAN; 5]).unwrap();
            assert_eq!(y, [-3.0; 5]);
        }

        // GEMV skips exact zeros only. GER still skips underflowed coefficients.
        // Cover both the four-column block and the remaining column.
        let a = Mat::from_fn(5, 5, |_, j| match j {
            1 => f64::NAN,
            4 => f64::INFINITY,
            _ => 2.0,
        });
        let x = [1.0, -0.0, 1.0, 1.0, f64::from_bits(1)];
        let mut y = [f64::NAN; 5];
        assert_eq!(
            gemv_into(0.0, &mut y, 0.5, a.as_ref(), &x),
            Err(Error::NonFiniteInput {
                name: "a".to_owned(),
                index: 20
            })
        );
        let mut masked = x;
        masked[4] = 0.0;
        gemv_into(0.0, &mut y, 0.5, a.as_ref(), &masked).unwrap();
        assert_eq!(y, [3.0; 5]);

        let mut cm = Mat::from_fn(5, 5, |_, _| -0.0);
        let mut rm = cm.to_row_major();
        assert_eq!(
            ger_into(0.5, &[f64::INFINITY; 5], &x, cm.as_mut()),
            Err(Error::NonFiniteInput {
                name: "x".to_owned(),
                index: 0,
            })
        );
        assert_eq!(
            ger_into(0.5, &x, &[f64::INFINITY; 5], rm.as_mut()),
            Err(Error::NonFiniteInput {
                name: "y".to_owned(),
                index: 0,
            })
        );
        // Zero alpha skips inactive x/y when destination A is finite, preserving -0.0 bits.
        ger_into(0.0, &[f64::INFINITY; 5], &[f64::NAN; 5], cm.as_mut()).unwrap();
        ger_into(0.0, &[f64::NAN; 5], &[f64::INFINITY; 5], rm.as_mut()).unwrap();
        // Underflowed coefficients (`0.5 * f64::from_bits(1) == 0.0`) still skip column/row updates.
        ger_into(0.5, &[1.0; 5], &x, cm.as_mut()).unwrap();
        ger_into(0.5, &x, &[1.0; 5], rm.as_mut()).unwrap();
        for j in [1, 4] {
            for i in 0..5 {
                assert_eq!(cm[(i, j)].to_bits(), (-0.0_f64).to_bits());
                assert_eq!(rm[(j, i)].to_bits(), (-0.0_f64).to_bits());
            }
        }
    }

    #[test]
    fn gemv_checks_the_last_tile_before_publishing_any_rows() {
        let mut a = Mat::from_fn_row_major(16, 67, |_, _| 1.);
        let x = [1.; 67];
        let mut y = [3.; 16];
        a[(15, 60)] = -0.;
        gemv_into(2., &mut y, -1., a.as_ref(), &x).unwrap();
        assert_eq!(y[..15], [-61.; 15]);
        assert_eq!(y[15], -60.);
        a[(15, 60)] = f64::INFINITY;
        let old = y;
        assert!(matches!(
            gemv_into(2., &mut y, -1., a.as_ref(), &x),
            Err(Error::NonFiniteInput { index: 975, .. })
        ));
        assert_eq!(y, old);
    }

    #[test]
    fn gemv_masking_does_not_reorder_the_remaining_terms() {
        let big = 2.0_f64.powi(60);
        let x = [1., 1., 1., -0.];
        for masked in [0., f64::MAX, f64::NAN, f64::NEG_INFINITY] {
            let a = Mat::from_fn(3, 4, |_, j| [big, 1., -big, masked][j]);
            for matrix in [&a, &a.to_row_major()] {
                assert_eq!(gemv(matrix.as_ref(), &x).unwrap().as_slice(), &[0.; 3]);
                assert_eq!(
                    gemv_t(matrix.as_ref().transpose(), &x).unwrap().as_slice(),
                    &[0.; 3]
                );
            }
        }
    }

    #[test]
    fn gemv_recovers_underflow_and_checks_the_final_range_before_writes() {
        let p = |e| linearspan_core::norm::scale_by_pow2_exp(1., e);
        let d = Mat::from_fn(2, 2, |i, j| match (i, j) {
            (0, 0) => p(1023),
            (1, 1) => 1.,
            _ => 0.,
        });
        for a in [d.as_ref(), d.as_ref().transpose()] {
            let mut y = [f64::NAN; 2];
            gemv_into(0., &mut y, p(-600), a, &[p(-600), 0.]).unwrap();
            assert_eq!(y, [p(-177), 0.]);
        }

        let t = f64::from_bits(1);
        let a = Mat::from_fn(3, 2, |_, j| if j == 0 { 2.0 } else { f64::NAN });
        let mut y = [f64::NAN; 3];
        gemv_into(0.0, &mut y, 0.5, a.as_ref(), &[t, -0.0]).unwrap();
        assert_eq!(y, [t; 3]);
        gemv_t_into(0.5, &mut y, 0.25, a.as_ref().transpose(), &[t, 0.0]).unwrap();
        assert_eq!(y, [t; 3]);

        for (alpha, last) in [(0.5, t), (2.0, f64::MAX)] {
            let mut scaled = [1., last];
            assert!(matches!(
                gemv_into(alpha, &mut scaled, 0., d.as_ref(), &[f64::NAN; 2]),
                Err(Error::NumericalInstability { .. })
            ));
            assert_eq!(scaled, [1., last]);
            let a = Mat::from_fn(3, 1, |i, _| if i == 2 { last } else { 1.0 });
            y = [f64::NAN, -0.0, 7.0];
            let old = y.map(f64::to_bits);
            assert!(matches!(
                gemv_into(0.0, &mut y, alpha, a.as_ref(), &[1.0]),
                Err(Error::NumericalInstability { .. })
            ));
            assert_eq!(y.map(f64::to_bits), old);
        }
    }

    #[test]
    fn lower_panel_uses_only_the_requested_columns_and_their_full_tails() {
        use super::symv_lower_panel_into;
        use crate::simd::{axpy_scalar_4way, dot_scalar_4way};

        let n = 75;
        let storage = Mat::from_fn(n + 3, n, |i, j| {
            if i <= j {
                f64::NAN
            } else {
                ((i * 23 + j * 31) % 113) as f64 / 56.0 - 1.0
            }
        });
        let a = storage.as_ref().subrows(1, n).unwrap();
        let mut x = (0..n).map(|i| (i as f64 - 30.0) / 7.0).collect::<Vec<_>>();
        x[12] = -0.0;
        x[17] = f64::from_bits(1);
        let mut y = vec![f64::NAN; n];
        for k in [0, 1, 3, 4, 6, 7, 8, 9, 20, n] {
            let panel = a.subcols(0, k).unwrap();
            let mut want = vec![0.0; n];
            for j in 0..k {
                let col = panel.col(j).unwrap().try_as_col_major_slice().unwrap();
                want[j] = x[j].mul_add(col[j], want[j]);
                if j + 1 < n {
                    want[j] += dot_scalar_4way(&col[j + 1..], &x[j + 1..]);
                    axpy_scalar_4way(x[j], &col[j + 1..], &mut want[j + 1..]);
                }
            }
            y.fill(f64::NAN);
            symv_lower_panel_into(&mut y, panel, &x).unwrap();
            assert!(
                y.iter().zip(want).all(|(v, w)| v.to_bits() == w.to_bits()),
                "k={k}"
            );
        }
        let panel = a.subcols(0, 8).unwrap();
        assert!(symv_into(0.0, &mut y, 1.0, panel, &x).is_err());
        assert!(symv_lower_panel_into(&mut y, a.subrows(0, n - 1).unwrap(), &x).is_err());
        assert!(symv_lower_panel_into(&mut y, a.transpose(), &x).is_err());
        assert!(symv_lower_panel_into(&mut y[..n - 1], panel, &x).is_err());
        assert!(symv_lower_panel_into(&mut y, panel, &x[..n - 1]).is_err());
    }

    #[test]
    fn symv_reduces_the_full_column_tail_before_adding_the_diagonal() {
        for (diag, magnitude) in [(f64::MAX, f64::MAX), (1.0, 1e16)] {
            let mut a = Mat::from_fn(5, 5, |_, _| 0.0);
            a[(0, 0)] = diag;
            a[(1, 0)] = magnitude;
            a[(4, 0)] = -magnitude;
            let mut y = [f64::NAN; 5];
            symv_into(0.0, &mut y, 1.0, a.as_ref(), &[1.0; 5]).unwrap();
            let expected = [diag, magnitude, 0.0, 0.0, -magnitude];
            assert_eq!(y.map(f64::to_bits), expected.map(f64::to_bits));
        }
    }

    #[test]
    fn symv_does_not_scale_empty_partial_sums_by_infinity() {
        let a = Mat::from_fn(5, 5, |_, _| 1.0);
        let mut y = [f64::NAN; 5];
        let old = y.map(f64::to_bits);
        assert_eq!(
            symv_into(0.0, &mut y, f64::INFINITY, a.as_ref(), &[1.0; 5]),
            Err(Error::NonFiniteInput {
                name: "alpha".to_owned(),
                index: 0,
            })
        );
        assert_eq!(y.map(f64::to_bits), old);
        super::symv_impl(0.0, &mut y, f64::INFINITY, a.as_ref(), &[1.0; 5]).unwrap();
        assert_eq!(y, [f64::INFINITY; 5]);
    }

    #[test]
    fn gemv_row_blocks_and_remaining_rows_share_one_reduction_order() {
        for (row, expected) in [
            (&[1e16, -1e16, 1.0, 1.0][..], 2.0),
            (&[f64::MAX, -f64::MAX, f64::MAX, -f64::MAX][..], 0.0),
            (&[1e16, 0.0, 0.0, 0.0, -1e16, 1.0][..], 0.0),
        ] {
            let a = Mat::from_fn_row_major(5, row.len(), |_, j| row[j]);
            let mut y = [f64::NAN; 5];
            gemv_into(0.0, &mut y, 1.0, a.as_ref(), &[1.0; 6][..row.len()]).unwrap();
            assert_eq!(y, [expected; 5]);
        }
    }

    #[test]
    fn gemv_and_gemv_t_match_across_all_layouts_and_beta_zero_nan() {
        let a_cm = Mat::from_fn(5, 7, |i, j| ((i * 3 + j) as f64) * 0.5 - 2.0);
        let a_rm = a_cm.to_row_major();
        // Strided submatrix embedded in a padded matrix containing NaNs outside bounds.
        let mut padded = Mat::from_fn(9, 11, |_, _| f64::NAN);
        for i in 0..5 {
            for j in 0..7 {
                padded[(i + 2, j + 3)] = a_cm[(i, j)];
            }
        }
        let a_sub = padded.as_ref().submatrix(2, 3, 5, 7).unwrap();
        // Non-unit-stride both ways.
        let mut strided_buf = vec![f64::NAN; 5 * 14 + 7 * 2];
        for i in 0..5 {
            for j in 0..7 {
                strided_buf[i * 14 + j * 2] = a_cm[(i, j)];
            }
        }
        let a_gen = MatRef::from_strided_slice(&strided_buf, 5, 7, 14, 2).unwrap();

        let x = [1.0, -2.0, 0.5, 3.0, -1.5, 2.25, 0.75];
        let expected: Vec<f64> = (0..5)
            .map(|i| (0..7).map(|j| a_cm[(i, j)] * x[j]).sum())
            .collect();

        for view in [a_cm.as_ref(), a_rm.as_ref(), a_sub, a_gen] {
            let y_alloc = gemv(view, &x).unwrap();
            for i in 0..5 {
                assert!((y_alloc[i] - expected[i]).abs() <= 1e-12);
            }

            // beta == 0.0 must overwrite pre-existing NaNs cleanly.
            let mut y = [f64::NAN; 5];
            gemv_into(0.0, &mut y, 2.0, view, &x).unwrap();
            for i in 0..5 {
                assert!((y[i] - 2.0 * expected[i]).abs() <= 1e-12);
            }

            // General alpha/beta accumulation.
            let y0 = [1.0, 2.0, -1.0, 0.5, 3.0];
            let mut y_acc = y0;
            gemv_into(-0.5, &mut y_acc, 1.5, view, &x).unwrap();
            for i in 0..5 {
                let want = -0.5 * y0[i] + 1.5 * expected[i];
                assert!((y_acc[i] - want).abs() <= 1e-12);
            }
        }

        // gemv_t across all layouts.
        let u = [0.5, -1.0, 2.0, 1.5, -0.25];
        let expected_t: Vec<f64> = (0..7)
            .map(|j| (0..5).map(|i| a_cm[(i, j)] * u[i]).sum())
            .collect();
        for view in [a_cm.as_ref(), a_rm.as_ref(), a_sub, a_gen] {
            let yt_alloc = gemv_t(view, &u).unwrap();
            let mut yt_nan = [f64::NAN; 7];
            gemv_t_into(0.0, &mut yt_nan, 1.0, view, &u).unwrap();
            for j in 0..7 {
                assert!((yt_alloc[j] - expected_t[j]).abs() <= 1e-12);
                assert!((yt_nan[j] - expected_t[j]).abs() <= 1e-12);
            }
        }

        // Empty matrices and mismatch errors.
        let empty = MatRef::<f64>::from_col_major_slice(&[], 3, 0).unwrap();
        let mut y_e = [f64::NAN; 3];
        gemv_into(0.0, &mut y_e, 1.0, empty, &[]).unwrap();
        assert_eq!(y_e, [0.0; 3]);
        assert!(matches!(
            gemv(a_cm.as_ref(), &[1.0, 2.0]),
            Err(Error::DimensionMismatch { .. })
        ));
        assert!(matches!(
            gemv_t_into(0.0, &mut [0.0; 7], 1.0, a_cm.as_ref(), &[1.0]),
            Err(Error::DimensionMismatch { .. })
        ));
    }

    #[test]
    fn symv_and_quad_form_read_only_lower_triangle_across_layouts() {
        let n = 6;
        let full_cm = Mat::from_fn(n, n, |i, j| {
            let lo = i.min(j) as f64;
            let hi = i.max(j) as f64;
            (lo + 1.0) * 0.5 + hi * 0.25 + if i == j { 3.0 } else { -0.3 }
        });
        // Corrupt strict upper triangle with NaN to prove only lower triangle is read.
        let mut lower_only_cm = full_cm.clone();
        for j in 0..n {
            for i in 0..j {
                lower_only_cm[(i, j)] = f64::NAN;
            }
        }
        let lower_only_rm = lower_only_cm.to_row_major();
        let mut strided_buf = vec![f64::NAN; n * 16 + n * 2];
        for i in 0..n {
            for j in 0..=i {
                strided_buf[i * 16 + j * 2] = full_cm[(i, j)];
            }
        }
        let lower_strided = MatRef::from_strided_slice(&strided_buf, n, n, 16, 2).unwrap();

        let x = [1.0, -2.0, 0.5, 3.0, -1.0, 2.0];
        let ax = gemv(full_cm.as_ref(), &x).unwrap();
        let ref_quad: f64 = x.iter().zip(ax.iter()).map(|(xi, axi)| xi * axi).sum();

        for view in [
            full_cm.as_ref(),
            lower_only_cm.as_ref(),
            lower_only_rm.as_ref(),
            lower_strided,
        ] {
            let mut y = [f64::NAN; 6];
            symv_into(0.0, &mut y, 1.0, view, &x).unwrap();
            for i in 0..n {
                assert!((y[i] - ax[i]).abs() <= 1e-12);
            }

            let q = quad_form(&x, view).unwrap();
            assert!((q - ref_quad).abs() <= 1e-12);
        }

        // Accumulating beta != 0.
        let mut y_acc = [1.0; 6];
        symv_into(2.0, &mut y_acc, -0.5, lower_only_rm.as_ref(), &x).unwrap();
        for i in 0..n {
            assert!((y_acc[i] - (2.0 - 0.5 * ax[i])).abs() <= 1e-12);
        }
    }

    #[test]
    fn ger_into_works_on_col_major_row_major_and_strided_views() {
        let base = Mat::from_fn(4, 5, |i, j| (i + j) as f64);
        let x = [1.5, -2.0, 0.5, 3.0];
        let y = [-1.0, 2.0, 0.0, 4.0, -0.5];
        let alpha = -1.25;

        let mut cm = base.clone();
        let mut rm = base.to_row_major();
        let mut sbuf = vec![0.0_f64; 4 * 12 + 5 * 2];
        for i in 0..4 {
            for j in 0..5 {
                sbuf[i * 12 + j * 2] = base[(i, j)];
            }
        }
        let sview = MatMut::from_strided_slice_mut(&mut sbuf, 4, 5, 12, 2).unwrap();

        ger_into(alpha, &x, &y, cm.as_mut()).unwrap();
        ger_into(alpha, &x, &y, rm.as_mut()).unwrap();
        ger_into(alpha, &x, &y, sview).unwrap();

        for i in 0..4 {
            for j in 0..5 {
                let want = base[(i, j)] + alpha * x[i] * y[j];
                assert!((cm[(i, j)] - want).abs() <= 1e-13);
                assert!((rm[(i, j)] - want).abs() <= 1e-13);
                assert!((sbuf[i * 12 + j * 2] - want).abs() <= 1e-13);
            }
        }
    }

    #[test]
    fn trsv_column_blocks_preserve_fma_order_and_skip_zero_coefficients() {
        for n in 1..=25 {
            let ld = n + 3;
            for (lower, unit) in [(true, true), (true, false), (false, false)] {
                let index = |i| if lower { i } else { n - 1 - i };
                let mut data = vec![f64::NAN; ld * n];
                let mut rhs = vec![0.; n];
                // The first two solved entries are signed zeros. Poison the
                // corresponding columns, both within and beyond the block.
                for k in 0..n {
                    let j = index(k);
                    rhs[j] = match k {
                        0 => 0.0,
                        1 => -0.0,
                        _ => (j + 1) as f64 / 7.0,
                    };
                    if !unit {
                        data[j * ld + j] = (k + 5) as f64 / 3.;
                    }
                    if k >= 2 {
                        for r in k + 1..n {
                            data[j * ld + index(r)] = (j + r) as f64 / 29. - 0.75;
                        }
                    }
                }
                let tri = MatRef::from_strided_slice(&data, n, n, 1, ld).unwrap();
                let mut want = rhs.clone();
                for k in 0..n {
                    let j = index(k);
                    if !unit {
                        want[j] /= tri[(j, j)];
                    }
                    if want[j] != 0. {
                        for r in k + 1..n {
                            let i = index(r);
                            want[i] = (-want[j]).mul_add(tri[(i, j)], want[i]);
                        }
                    }
                }
                if unit {
                    trsv_unit_lower_in_place(tri, &mut rhs).unwrap();
                } else if lower {
                    trsv_lower_in_place(tri, &mut rhs).unwrap();
                } else {
                    trsv_upper_in_place(tri, &mut rhs).unwrap();
                }
                for (actual, expected) in rhs.iter().zip(want) {
                    assert_eq!(actual.to_bits(), expected.to_bits());
                }
            }
        }
    }

    #[test]
    fn trsv_all_five_directions_across_layouts_and_singular_fail_closed() {
        let n = 6;
        let l_full = Mat::from_fn(n, n, |i, j| {
            if i < j {
                0.0
            } else if i == j {
                2.0 + (i as f64) * 0.5
            } else {
                ((i + j) as f64) * 0.25 - 0.6
            }
        });
        let u_full = l_full.as_ref().transpose().to_owned_mat();

        // Corrupt unused opposite triangles with NaN to prove isolation.
        let mut l_cm = l_full.clone();
        let mut u_cm = u_full.clone();
        for i in 0..n {
            for j in 0..n {
                if i < j {
                    l_cm[(i, j)] = f64::NAN;
                }
                if i > j {
                    u_cm[(i, j)] = f64::NAN;
                }
            }
        }
        let l_rm = l_cm.to_row_major();
        let u_rm = u_cm.to_row_major();

        let x_true = [1.0, -2.5, 0.75, 4.0, -1.25, 3.5];

        // 1. L x = b
        let b_l = gemv(l_full.as_ref(), &x_true).unwrap();
        for l_view in [l_cm.as_ref(), l_rm.as_ref()] {
            let mut sol = b_l.as_slice().to_vec();
            trsv_lower_in_place(l_view, &mut sol).unwrap();
            for i in 0..n {
                assert!((sol[i] - x_true[i]).abs() <= 1e-12);
            }
        }

        // 2. Unit L x = b (corrupt diagonal with NaN too).
        let mut l_unit_full = l_full.clone();
        let mut l_unit_nan = l_cm.clone();
        for i in 0..n {
            l_unit_full[(i, i)] = 1.0;
            l_unit_nan[(i, i)] = f64::NAN;
        }
        let l_unit_rm = l_unit_nan.to_row_major();
        let b_ul = gemv(l_unit_full.as_ref(), &x_true).unwrap();
        for l_view in [l_unit_nan.as_ref(), l_unit_rm.as_ref()] {
            let mut sol = b_ul.as_slice().to_vec();
            trsv_unit_lower_in_place(l_view, &mut sol).unwrap();
            for i in 0..n {
                assert!((sol[i] - x_true[i]).abs() <= 1e-12);
            }
        }

        // 3. L^T x = b
        let b_lt = gemv_t(l_full.as_ref(), &x_true).unwrap();
        for l_view in [l_cm.as_ref(), l_rm.as_ref()] {
            let mut sol = b_lt.as_slice().to_vec();
            trsv_lower_t_in_place(l_view, &mut sol).unwrap();
            for i in 0..n {
                assert!((sol[i] - x_true[i]).abs() <= 1e-12);
            }
        }

        // 4. U x = b
        let b_u = gemv(u_full.as_ref(), &x_true).unwrap();
        for u_view in [u_cm.as_ref(), u_rm.as_ref()] {
            let mut sol = b_u.as_slice().to_vec();
            trsv_upper_in_place(u_view, &mut sol).unwrap();
            for i in 0..n {
                assert!((sol[i] - x_true[i]).abs() <= 1e-12);
            }
        }

        // 5. U^T x = b
        let b_ut = gemv_t(u_full.as_ref(), &x_true).unwrap();
        for u_view in [u_cm.as_ref(), u_rm.as_ref()] {
            let mut sol = b_ut.as_slice().to_vec();
            trsv_upper_t_in_place(u_view, &mut sol).unwrap();
            for i in 0..n {
                assert!((sol[i] - x_true[i]).abs() <= 1e-12);
            }
        }

        // Singular (zero or non-finite pivot) fails closed WITHOUT mutating rhs!
        let mut sing = l_full.clone();
        sing[(4, 4)] = 0.0;
        let orig = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let mut rhs = orig;
        assert!(matches!(
            trsv_lower_in_place(sing.as_ref(), &mut rhs),
            Err(Error::SingularMatrix { .. })
        ));
        assert_eq!(rhs, orig);

        sing[(4, 4)] = f64::NAN;
        assert!(matches!(
            trsv_lower_t_in_place(sing.as_ref(), &mut rhs),
            Err(Error::SingularMatrix { .. })
        ));
        assert_eq!(rhs, orig);
    }

    #[test]
    fn gemv_gradual_handles_underflow_masking_nan_overwrite_and_atomic_overflow() {
        let tiny = f64::from_bits(1);
        // Case 1 & 2: tiny active coordinates (1e-165, 1e-200) and mixed normal + underflowing rows
        // across ColMajor and RowMajor layouts, plus beta == 0.0 NaN overwrite.
        let a_cm = Mat::from_fn(4, 3, |i, j| match i {
            0 => 1e-200,
            1 => 1e-165,
            2 => {
                if j == 0 {
                    2.0
                } else {
                    1e-200
                }
            }
            _ => {
                if j == 0 {
                    0.5
                } else if j == 1 {
                    -0.5
                } else {
                    1e-170
                }
            }
        });
        let a_rm = a_cm.to_row_major();
        let x_tiny = [1e-200, 1e-200, 1e-200];
        let x_mix = [1.0, 1.0, 1e-170];
        for view in [a_cm.as_ref(), a_rm.as_ref()] {
            let mut y = [f64::NAN; 4];
            gemv_gradual_into(0.0, &mut y, 1.0, view, &x_tiny).unwrap();
            assert_eq!(y[0], 0.0);
            assert_eq!(y[1], 0.0);
            assert_eq!(y[2], 2e-200);
            assert_eq!(y[3], 0.0);

            y = [f64::INFINITY; 4];
            gemv_gradual_into(0.0, &mut y, 1.0, view, &x_mix).unwrap();
            assert_eq!(y[0], 2e-200);
            assert_eq!(y[1], 2e-165);
            assert_eq!(y[2], 2.0);
            assert_eq!(y[3], 0.0);

            // Transposed gradual GEMV with beta == 0.0 overwriting NaN.
            let mut yt = [f64::NAN; 3];
            gemv_t_gradual_into(0.0, &mut yt, 1.0, view, &[1e-200; 4]).unwrap();
            assert_eq!(yt[0], 2.0 * 1e-200 + 0.5 * 1e-200);
            assert_eq!(yt[1], -0.5 * 1e-200);
            assert_eq!(yt[2], 0.0);
        }

        // alpha == 0.0 allows beta * y gradual underflow, but rejects beta * y overflow atomically.
        let mut y_scale = [tiny, 2.0, -tiny, 4.0];
        gemv_gradual_into(0.5, &mut y_scale, 0.0, a_cm.as_ref(), &[f64::NAN; 3]).unwrap();
        assert_eq!(y_scale, [0.0, 1.0, 0.0, 2.0]);
        let mut y_ovf_scale = [1.0, 2.0, 3.0, f64::MAX];
        let saved_scale = y_ovf_scale;
        assert!(matches!(
            gemv_gradual_into(2.0, &mut y_ovf_scale, 0.0, a_cm.as_ref(), &[1.0; 3]),
            Err(Error::NumericalInstability { .. })
        ));
        assert_eq!(y_ovf_scale, saved_scale);

        // x[j] == 0.0 masks a NaN column in A, while active NaN fails closed without mutating y.
        let mut masked = Mat::from_fn(3, 3, |_, _| 1.0);
        masked[(1, 1)] = f64::NAN;
        for view in [masked.as_ref(), masked.to_row_major().as_ref()] {
            let mut y = [f64::NAN; 3];
            gemv_gradual_into(0.0, &mut y, 1.0, view, &[2.0, 0.0, 3.0]).unwrap();
            assert_eq!(y, [5.0; 3]);
            let saved = y;
            assert_eq!(
                gemv_gradual_into(0.0, &mut y, 1.0, view, &[2.0, 1.0, 3.0]),
                Err(Error::NonFiniteInput {
                    name: "a".to_owned(),
                    index: 4,
                })
            );
            assert_eq!(y, saved);
        }

        // Case 3: late-row overflow (f64::MAX / 1e308) fails closed atomically leaving y intact.
        let mut extreme = Mat::from_fn(4, 2, |i, _| if i < 3 { 1e-200 } else { f64::MAX });
        for view in [extreme.as_ref(), extreme.to_row_major().as_ref()] {
            let mut y = [7.0, 8.0, 9.0, 10.0];
            let saved = y;
            assert!(matches!(
                gemv_gradual_into(1.0, &mut y, 1.0, view, &[1.0, 2.0]),
                Err(Error::NumericalInstability { .. })
            ));
            assert_eq!(y, saved);
        }
        // Cancelling overflow + gradual underflow in extreme fallback succeeds.
        extreme[(3, 0)] = f64::MAX;
        extreme[(3, 1)] = -f64::MAX;
        let mut y_can = [0.0; 4];
        gemv_gradual_into(0.0, &mut y_can, 2.0, extreme.as_ref(), &[1.0, 1.0]).unwrap();
        assert_eq!(y_can[3], 0.0);
        // Active NaN/±Inf in x, alpha, beta, y fail closed without mutating y.
        let mut y_bad = [1.0, 2.0, 3.0, 4.0];
        let saved_bad = y_bad;
        assert_eq!(
            gemv_gradual_into(
                0.0,
                &mut y_bad,
                1.0,
                extreme.as_ref(),
                &[1.0, f64::INFINITY]
            ),
            Err(Error::NonFiniteInput {
                name: "x".to_owned(),
                index: 1,
            })
        );
        assert_eq!(y_bad, saved_bad);
    }
}
