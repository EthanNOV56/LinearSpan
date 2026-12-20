//! Symmetric rank-1/rank-2 matrix updates ([`syr_into`], [`syr2_into`]) and in-place
//! lower-triangular matrix-vector products ([`trmv_lower_in_place`], [`trmv_lower_t_in_place`]).

use linearspan_core::{
    Error, MatMut, MatRef, Result, exact::sum_triple_products, validate_finite_slice_named,
    validate_square_mat,
};

use crate::blas1::{axpy_slice, with_fma};
use crate::blas3::check_factor_size;
use crate::products::{ordinary, ordinary_matrix, ordinary_slice};
use crate::simd::dot_dispatch;

fn mirror_lower_onto_upper_unchecked(mut a: MatMut<'_, f64>) {
    let n = a.nrows();
    for j in 0..n {
        for i in (j + 1)..n {
            a[(j, i)] = a[(i, j)];
        }
    }
}

fn scale_lower_and_mirror(beta: f64, mut a: MatMut<'_, f64>, safe_beta_a: bool) -> Result<()> {
    let n = a.nrows();
    if beta == 0.0 {
        a.fill(0.0);
        return Ok(());
    }
    if !safe_beta_a && beta != 1.0 {
        for j in 0..n {
            for i in j..n {
                let old = a[(i, j)];
                let scaled = beta * old;
                if !scaled.is_finite() || (old != 0.0 && scaled == 0.0) {
                    return Err(Error::NumericalInstability {
                        detail: "symmetric matrix scaling outside finite f64 range".to_owned(),
                    });
                }
            }
        }
    }
    for j in 0..n {
        if beta != 1.0 {
            a[(j, j)] *= beta;
        }
        for i in (j + 1)..n {
            let val = if beta == 1.0 {
                a[(i, j)]
            } else {
                beta * a[(i, j)]
            };
            a[(i, j)] = val;
            a[(j, i)] = val;
        }
    }
    Ok(())
}

#[cold]
fn exact_syr(beta: f64, mut a: MatMut<'_, f64>, alpha: f64, x: &[f64]) -> Result<()> {
    let n = a.nrows();
    for commit in [false, true] {
        for j in 0..n {
            for i in j..n {
                if (alpha == 0.0 || x[i] == 0.0 || x[j] == 0.0) && beta != 0.0 && a[(i, j)] == 0.0 {
                    if commit {
                        let v = beta * a[(i, j)];
                        a[(i, j)] = v;
                        a[(j, i)] = v;
                    }
                    continue;
                }
                let rank1 = (alpha != 0.0).then_some([alpha, x[i], x[j]]);
                let old = (beta != 0.0).then(|| [beta, a[(i, j)], 1.0]);
                let val = sum_triple_products(rank1.into_iter().chain(old))?;
                if commit {
                    a[(i, j)] = val;
                    a[(j, i)] = val;
                }
            }
        }
    }
    Ok(())
}

#[cold]
fn exact_syr2(beta: f64, mut a: MatMut<'_, f64>, alpha: f64, x: &[f64], y: &[f64]) -> Result<()> {
    let n = a.nrows();
    for commit in [false, true] {
        for j in 0..n {
            for i in j..n {
                let both_zero =
                    alpha == 0.0 || ((x[i] == 0.0 || y[j] == 0.0) && (y[i] == 0.0 || x[j] == 0.0));
                if both_zero && beta != 0.0 && a[(i, j)] == 0.0 {
                    if commit {
                        let v = beta * a[(i, j)];
                        a[(i, j)] = v;
                        a[(j, i)] = v;
                    }
                    continue;
                }
                let rank2 = (alpha != 0.0)
                    .then_some([[alpha, x[i], y[j]], [alpha, y[i], x[j]]])
                    .into_iter()
                    .flatten();
                let old = (beta != 0.0).then(|| [beta, a[(i, j)], 1.0]);
                let val = sum_triple_products(rank2.chain(old))?;
                if commit {
                    a[(i, j)] = val;
                    a[(j, i)] = val;
                }
            }
        }
    }
    Ok(())
}

/// Perform the symmetric rank-1 update $A \leftarrow \beta A + \alpha x x^\top$ in place with
/// strictly `0` heap allocations and exact bitwise symmetry (`a[(i, j)].to_bits() == a[(j, i)].to_bits()`).
///
/// When `beta != 0.0`, reads only the lower triangle ($i \ge j$) of `a` (ignoring pre-existing
/// entries strictly above the diagonal) and mirrors the updated lower triangle bitwise onto the
/// upper triangle. When `beta == 0.0`, overwrites `a` without inspecting pre-existing entries.
///
/// # Examples
///
/// ```
/// use linearspan_blas::blas2::syr_into;
/// use linearspan_core::{Error, Mat};
///
/// let mut a = Mat::from_row_major_slice(&[1.0, f64::NAN, 2.0, 4.0], 2, 2)?;
/// syr_into(1.0, a.as_mut(), 2.0, &[1.0, -1.0])?;
/// assert_eq!(a[(0, 0)], 3.0);
/// assert_eq!(a[(1, 0)], 0.0);
/// assert_eq!(a[(0, 1)].to_bits(), a[(1, 0)].to_bits());
/// assert_eq!(a[(1, 1)], 6.0);
/// # Ok::<(), Error>(())
/// ```
///
/// # Errors
///
/// Returns [`Error::DimensionMismatch`] if `a` is not square or `x.len() != a.nrows()`,
/// [`Error::InvalidInput`] on logical matrix size overflow, [`Error::NonFiniteInput`] if `beta`,
/// `alpha`, active `x`, or the active lower triangle of `a` contains `NaN` or `±Inf`, or
/// [`Error::NumericalInstability`] on overflow or unrepresentable nonzero underflow (leaving `a`
/// unmodified).
pub fn syr_into(beta: f64, mut a: MatMut<'_, f64>, alpha: f64, x: &[f64]) -> Result<()> {
    let n = validate_square_mat(a.as_ref())?;
    if x.len() != n {
        return Err(Error::DimensionMismatch {
            context: "syr_into x length".to_owned(),
            expected: n,
            actual: x.len(),
        });
    }
    check_factor_size(a.as_ref())?;
    validate_finite_slice_named("beta", &[beta])?;
    validate_finite_slice_named("alpha", &[alpha])?;
    if n == 0 {
        return Ok(());
    }

    let active = alpha != 0.0;
    let ord_x = if active {
        ordinary_slice("x", x)?
    } else {
        true
    };
    let ord_a = if beta != 0.0 {
        ordinary_matrix("a", a.as_ref(), true)?
    } else {
        true
    };
    let safe_beta_a = beta == 0.0 || (ordinary(beta) && ord_a);
    if !active {
        return scale_lower_and_mirror(beta, a, safe_beta_a);
    }
    if !(ordinary(alpha) && ord_x && safe_beta_a) {
        return exact_syr(beta, a, alpha, x);
    }

    with_fma(
        #[inline(always)]
        || {
            if a.is_col_major() {
                for j in 0..n {
                    let xj = x[j];
                    if let Some(col) = a.col_slice_mut(j, j, n - j) {
                        if beta == 0.0 {
                            for (dst, &xi) in col.iter_mut().zip(&x[j..n]) {
                                *dst = alpha * (xi * xj);
                            }
                        } else if beta == 1.0 {
                            for (dst, &xi) in col.iter_mut().zip(&x[j..n]) {
                                *dst = alpha.mul_add(xi * xj, *dst);
                            }
                        } else {
                            for (dst, &xi) in col.iter_mut().zip(&x[j..n]) {
                                *dst = alpha.mul_add(xi * xj, beta * *dst);
                            }
                        }
                    } else {
                        for (offset, &xi) in x[j..n].iter().enumerate() {
                            let i = j + offset;
                            let prod = xi * xj;
                            a[(i, j)] = if beta == 0.0 {
                                alpha * prod
                            } else if beta == 1.0 {
                                alpha.mul_add(prod, a[(i, j)])
                            } else {
                                alpha.mul_add(prod, beta * a[(i, j)])
                            };
                        }
                    }
                }
            } else {
                for i in 0..n {
                    let xi = x[i];
                    if let Some(row) = a.row_slice_mut(i, 0, i + 1) {
                        if beta == 0.0 {
                            for (dst, &xj) in row.iter_mut().zip(&x[..=i]) {
                                *dst = alpha * (xi * xj);
                            }
                        } else if beta == 1.0 {
                            for (dst, &xj) in row.iter_mut().zip(&x[..=i]) {
                                *dst = alpha.mul_add(xi * xj, *dst);
                            }
                        } else {
                            for (dst, &xj) in row.iter_mut().zip(&x[..=i]) {
                                *dst = alpha.mul_add(xi * xj, beta * *dst);
                            }
                        }
                    } else {
                        for (j, &xj) in x[..=i].iter().enumerate() {
                            let prod = xi * xj;
                            a[(i, j)] = if beta == 0.0 {
                                alpha * prod
                            } else if beta == 1.0 {
                                alpha.mul_add(prod, a[(i, j)])
                            } else {
                                alpha.mul_add(prod, beta * a[(i, j)])
                            };
                        }
                    }
                }
            }
        },
    );
    mirror_lower_onto_upper_unchecked(a);
    Ok(())
}

/// Perform the symmetric rank-2 update $A \leftarrow \beta A + \alpha (x y^\top + y x^\top)$ in
/// place with strictly `0` heap allocations and exact bitwise symmetry
/// (`a[(i, j)].to_bits() == a[(j, i)].to_bits()`).
///
/// Evaluates each lower-triangular entry $(i, j)$ ($i \ge j$) once and mirrors its exact bit
/// pattern to $(j, i)$, avoiding `1`-ULP FMA asymmetry between $x_i y_j + y_i x_j$ and
/// $x_j y_i + y_j x_i$. When `beta != 0.0`, reads only the lower triangle of `a`; when
/// `beta == 0.0`, overwrites `a` without inspecting pre-existing entries.
///
/// # Examples
///
/// ```
/// use linearspan_blas::blas2::syr2_into;
/// use linearspan_core::{Error, Mat};
///
/// let mut a = Mat::from_row_major_slice(&[4.0, 1.0, 1.0, 5.0], 2, 2)?;
/// syr2_into(1.0, a.as_mut(), -1.0, &[1.0, 2.0], &[0.5, -1.0])?;
/// assert_eq!(a[(0, 0)], 3.0);
/// assert_eq!(a[(1, 0)], 1.0);
/// assert_eq!(a[(0, 1)].to_bits(), a[(1, 0)].to_bits());
/// assert_eq!(a[(1, 1)], 9.0);
/// # Ok::<(), Error>(())
/// ```
///
/// # Errors
///
/// Returns [`Error::DimensionMismatch`] if `a` is not square or `x.len()` / `y.len()` differs
/// from `a.nrows()`, [`Error::InvalidInput`] on logical matrix size overflow,
/// [`Error::NonFiniteInput`] if `beta`, `alpha`, active `x`/`y`, or the active lower triangle of
/// `a` contains `NaN` or `±Inf`, or [`Error::NumericalInstability`] on overflow or
/// unrepresentable nonzero underflow (leaving `a` unmodified).
pub fn syr2_into(
    beta: f64,
    mut a: MatMut<'_, f64>,
    alpha: f64,
    x: &[f64],
    y: &[f64],
) -> Result<()> {
    let n = validate_square_mat(a.as_ref())?;
    if x.len() != n {
        return Err(Error::DimensionMismatch {
            context: "syr2_into x length".to_owned(),
            expected: n,
            actual: x.len(),
        });
    }
    if y.len() != n {
        return Err(Error::DimensionMismatch {
            context: "syr2_into y length".to_owned(),
            expected: n,
            actual: y.len(),
        });
    }
    check_factor_size(a.as_ref())?;
    validate_finite_slice_named("beta", &[beta])?;
    validate_finite_slice_named("alpha", &[alpha])?;
    if n == 0 {
        return Ok(());
    }

    let active = alpha != 0.0;
    let (ord_x, ord_y) = if active {
        (ordinary_slice("x", x)?, ordinary_slice("y", y)?)
    } else {
        (true, true)
    };
    let ord_a = if beta != 0.0 {
        ordinary_matrix("a", a.as_ref(), true)?
    } else {
        true
    };
    let safe_beta_a = beta == 0.0 || (ordinary(beta) && ord_a);
    if !active {
        return scale_lower_and_mirror(beta, a, safe_beta_a);
    }
    if !(ordinary(alpha) && ord_x && ord_y && safe_beta_a) {
        return exact_syr2(beta, a, alpha, x, y);
    }

    with_fma(
        #[inline(always)]
        || {
            if a.is_col_major() {
                for j in 0..n {
                    let xj = x[j];
                    let yj = y[j];
                    if let Some(col) = a.col_slice_mut(j, j, n - j) {
                        if beta == 0.0 {
                            for (dst, (&xi, &yi)) in
                                col.iter_mut().zip(x[j..n].iter().zip(&y[j..n]))
                            {
                                *dst = alpha * xi.mul_add(yj, yi * xj);
                            }
                        } else if beta == 1.0 {
                            for (dst, (&xi, &yi)) in
                                col.iter_mut().zip(x[j..n].iter().zip(&y[j..n]))
                            {
                                *dst = alpha.mul_add(xi.mul_add(yj, yi * xj), *dst);
                            }
                        } else {
                            for (dst, (&xi, &yi)) in
                                col.iter_mut().zip(x[j..n].iter().zip(&y[j..n]))
                            {
                                *dst = alpha.mul_add(xi.mul_add(yj, yi * xj), beta * *dst);
                            }
                        }
                    } else {
                        for (offset, (&xi, &yi)) in x[j..n].iter().zip(&y[j..n]).enumerate() {
                            let i = j + offset;
                            let cross = xi.mul_add(yj, yi * xj);
                            a[(i, j)] = if beta == 0.0 {
                                alpha * cross
                            } else if beta == 1.0 {
                                alpha.mul_add(cross, a[(i, j)])
                            } else {
                                alpha.mul_add(cross, beta * a[(i, j)])
                            };
                        }
                    }
                }
            } else {
                for i in 0..n {
                    let xi = x[i];
                    let yi = y[i];
                    if let Some(row) = a.row_slice_mut(i, 0, i + 1) {
                        if beta == 0.0 {
                            for (dst, (&xj, &yj)) in
                                row.iter_mut().zip(x[..=i].iter().zip(&y[..=i]))
                            {
                                *dst = alpha * xi.mul_add(yj, yi * xj);
                            }
                        } else if beta == 1.0 {
                            for (dst, (&xj, &yj)) in
                                row.iter_mut().zip(x[..=i].iter().zip(&y[..=i]))
                            {
                                *dst = alpha.mul_add(xi.mul_add(yj, yi * xj), *dst);
                            }
                        } else {
                            for (dst, (&xj, &yj)) in
                                row.iter_mut().zip(x[..=i].iter().zip(&y[..=i]))
                            {
                                *dst = alpha.mul_add(xi.mul_add(yj, yi * xj), beta * *dst);
                            }
                        }
                    } else {
                        for (j, (&xj, &yj)) in x[..=i].iter().zip(&y[..=i]).enumerate() {
                            let cross = xi.mul_add(yj, yi * xj);
                            a[(i, j)] = if beta == 0.0 {
                                alpha * cross
                            } else if beta == 1.0 {
                                alpha.mul_add(cross, a[(i, j)])
                            } else {
                                alpha.mul_add(cross, beta * a[(i, j)])
                            };
                        }
                    }
                }
            }
        },
    );
    mirror_lower_onto_upper_unchecked(a);
    Ok(())
}

#[cold]
fn exact_trmv_lower<const TRANS: bool>(l: MatRef<'_, f64>, x: &mut [f64]) -> Result<()> {
    let n = x.len();
    for commit in [false, true] {
        if !TRANS {
            for i in (0..n).rev() {
                let val = sum_triple_products(
                    (0..=i)
                        .filter(|&j| x[j] != 0.0)
                        .map(|j| [l[(i, j)], x[j], 1.0]),
                )?;
                if commit {
                    x[i] = val;
                }
            }
        } else {
            for j in 0..n {
                let val = sum_triple_products(
                    (j..n)
                        .filter(|&i| x[i] != 0.0)
                        .map(|i| [l[(i, j)], x[i], 1.0]),
                )?;
                if commit {
                    x[j] = val;
                }
            }
        }
    }
    Ok(())
}

/// Compute the lower-triangular matrix-vector product $x \leftarrow L x$ in place with strictly
/// `0` heap allocations.
///
/// Reads **only the lower triangle** ($i \ge j$) of `l`, ignoring any uninitialized or non-finite
/// entries strictly above the diagonal ($i < j$). Validates dimensions, finiteness of the lower
/// triangle of `l` and `x`, and representability before modifying `x`.
///
/// # Examples
///
/// ```
/// use linearspan_blas::blas2::trmv_lower_in_place;
/// use linearspan_core::{Error, MatRef};
///
/// let l_data = [2.0, f64::NAN, 3.0, 4.0];
/// let l = MatRef::from_row_major_slice(&l_data, 2, 2)?;
/// let mut x = [1.0, 2.0];
/// trmv_lower_in_place(l, &mut x)?;
/// assert_eq!(x, [2.0, 11.0]);
/// # Ok::<(), Error>(())
/// ```
///
/// # Errors
///
/// Returns [`Error::DimensionMismatch`] if `l` is not square or `x.len() != l.nrows()`,
/// [`Error::InvalidInput`] on logical matrix size overflow, [`Error::NonFiniteInput`] if the
/// lower triangle of `l` or `x` contains `NaN` or `±Inf`, or [`Error::NumericalInstability`] on
/// overflow or unrepresentable nonzero underflow (leaving `x` unmodified).
pub fn trmv_lower_in_place(l: MatRef<'_, f64>, x: &mut [f64]) -> Result<()> {
    let n = validate_square_mat(l)?;
    if x.len() != n {
        return Err(Error::DimensionMismatch {
            context: "trmv_lower_in_place x length".to_owned(),
            expected: n,
            actual: x.len(),
        });
    }
    check_factor_size(l)?;
    if n == 0 {
        return Ok(());
    }

    let ord_l = ordinary_matrix("l", l, true)?;
    let ord_x = ordinary_slice("x", x)?;
    if !(ord_l && ord_x) {
        return exact_trmv_lower::<false>(l, x);
    }

    if let Some((data, rs)) = l.try_strided_row_major() {
        for i in (0..n).rev() {
            x[i] = dot_dispatch(&data[i * rs..i * rs + i + 1], &x[..=i]);
        }
        return Ok(());
    }
    if let Some((data, cs)) = l.try_strided_col_major() {
        for j in (0..n).rev() {
            let col = &data[j * cs + j..j * cs + n];
            let xj = x[j];
            x[j] = xj * col[0];
            if xj != 0.0 && j + 1 < n {
                axpy_slice(xj, &col[1..], &mut x[j + 1..n]);
            }
        }
        return Ok(());
    }

    with_fma(
        #[inline(always)]
        || {
            for i in (0..n).rev() {
                let mut acc = 0.0_f64;
                for (j, &xj) in x[..=i].iter().enumerate() {
                    acc = l[(i, j)].mul_add(xj, acc);
                }
                x[i] = acc;
            }
        },
    );
    Ok(())
}

/// Compute the transposed lower-triangular matrix-vector product $x \leftarrow L^\top x$ in place
/// with strictly `0` heap allocations.
///
/// Reads **only the lower triangle** ($i \ge j$) of `l`, ignoring any uninitialized or non-finite
/// entries strictly above the diagonal ($i < j$). Validates dimensions, finiteness of the lower
/// triangle of `l` and `x`, and representability before modifying `x`.
///
/// # Examples
///
/// ```
/// use linearspan_blas::blas2::trmv_lower_t_in_place;
/// use linearspan_core::{Error, MatRef};
///
/// let l_data = [2.0, f64::NAN, 3.0, 4.0];
/// let l = MatRef::from_row_major_slice(&l_data, 2, 2)?;
/// let mut x = [1.0, 2.0];
/// trmv_lower_t_in_place(l, &mut x)?;
/// assert_eq!(x, [8.0, 8.0]);
/// # Ok::<(), Error>(())
/// ```
///
/// # Errors
///
/// Returns [`Error::DimensionMismatch`] if `l` is not square or `x.len() != l.nrows()`,
/// [`Error::InvalidInput`] on logical matrix size overflow, [`Error::NonFiniteInput`] if the
/// lower triangle of `l` or `x` contains `NaN` or `±Inf`, or [`Error::NumericalInstability`] on
/// overflow or unrepresentable nonzero underflow (leaving `x` unmodified).
pub fn trmv_lower_t_in_place(l: MatRef<'_, f64>, x: &mut [f64]) -> Result<()> {
    let n = validate_square_mat(l)?;
    if x.len() != n {
        return Err(Error::DimensionMismatch {
            context: "trmv_lower_t_in_place x length".to_owned(),
            expected: n,
            actual: x.len(),
        });
    }
    check_factor_size(l)?;
    if n == 0 {
        return Ok(());
    }

    let ord_l = ordinary_matrix("l", l, true)?;
    let ord_x = ordinary_slice("x", x)?;
    if !(ord_l && ord_x) {
        return exact_trmv_lower::<true>(l, x);
    }

    if let Some((data, cs)) = l.try_strided_col_major() {
        for j in 0..n {
            x[j] = dot_dispatch(&data[j * cs + j..j * cs + n], &x[j..n]);
        }
        return Ok(());
    }
    if let Some((data, rs)) = l.try_strided_row_major() {
        for i in 0..n {
            let row = &data[i * rs..i * rs + i + 1];
            let xi = x[i];
            if xi != 0.0 && i > 0 {
                axpy_slice(xi, &row[..i], &mut x[..i]);
            }
            x[i] = xi * row[i];
        }
        return Ok(());
    }

    with_fma(
        #[inline(always)]
        || {
            for j in 0..n {
                let mut acc = 0.0_f64;
                for (offset, &xi) in x[j..n].iter().enumerate() {
                    acc = l[(j + offset, j)].mul_add(xi, acc);
                }
                x[j] = acc;
            }
        },
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use linearspan_core::{Error, Mat, MatMut, MatRef, norm::scale_by_pow2_exp};

    use super::{syr_into, syr2_into, trmv_lower_in_place, trmv_lower_t_in_place};
    use crate::gemv;

    fn bits_vec(xs: &[f64]) -> Vec<u64> {
        xs.iter().map(|x| x.to_bits()).collect()
    }

    fn mat_bits(a: MatRef<'_, f64>) -> Vec<u64> {
        let mut out = Vec::with_capacity(a.nrows() * a.ncols());
        for j in 0..a.ncols() {
            for i in 0..a.nrows() {
                out.push(a[(i, j)].to_bits());
            }
        }
        out
    }

    #[test]
    fn issue_20_worked_examples_trmv_and_syr2() {
        // Worked TRMV example: L = [[2, NaN], [3, 4]], x = [1, 2] -> [2, 11] and [8, 8].
        let l_rm = [2.0, f64::NAN, 3.0, 4.0];
        let l_cm = [2.0, 3.0, f64::INFINITY, 4.0];
        for l in [
            MatRef::from_row_major_slice(&l_rm, 2, 2).unwrap(),
            MatRef::from_col_major_slice(&l_cm, 2, 2).unwrap(),
        ] {
            let mut x1 = [1.0, 2.0];
            trmv_lower_in_place(l, &mut x1).unwrap();
            assert_eq!(x1, [2.0, 11.0]);

            let mut x2 = [1.0, 2.0];
            trmv_lower_t_in_place(l, &mut x2).unwrap();
            assert_eq!(x2, [8.0, 8.0]);
        }

        // Worked SYR2 example: `syr2_into(1.0, a.as_mut(), -1.0, &u, &v)` matches
        // `A - (u v^T + v u^T)` with exact bitwise symmetry.
        let u = [1.3, -2.7, 0.45, 3.1];
        let v = [-0.8, 1.9, 2.35, -1.15];
        let base = Mat::from_fn(4, 4, |i, j| {
            let lo = i.min(j) as f64;
            let hi = i.max(j) as f64;
            1.5 + 0.3 * lo - 0.7 * hi
        });
        let mut a = base.clone();
        syr2_into(1.0, a.as_mut(), -1.0, &u, &v).unwrap();
        for i in 0..4 {
            for j in 0..4 {
                assert_eq!(a[(i, j)].to_bits(), a[(j, i)].to_bits());
                let want = base[(i, j)] - (u[i] * v[j] + v[i] * u[j]);
                assert!((a[(i, j)] - want).abs() <= 1e-14);
            }
        }
    }

    #[test]
    fn syr_and_syr2_enforce_bitwise_symmetry_and_layout_parity_with_poisoned_upper() {
        // Choose fractional values where `xi.mul_add(yj, yi * xj)` != `xj.mul_add(yi, yj * xi)`
        // so naive two-triangle evaluation would violate bitwise symmetry!
        for n in [0_usize, 1, 2, 5, 19] {
            let x: Vec<f64> = (0..n)
                .map(|i| 0.1 * ((i * 7 + 3) as f64).sin() + 1.0 / ((i + 3) as f64))
                .collect();
            let y: Vec<f64> = (0..n)
                .map(|i| 0.3 * ((i * 11 + 1) as f64).cos() - 1.0 / ((i + 5) as f64))
                .collect();

            for beta in [0.0, 1.0, -0.75] {
                for alpha in [0.0, 1.0, -1.35] {
                    let make_init = |i: usize, j: usize| {
                        if beta == 0.0 {
                            f64::NAN
                        } else if i < j {
                            // Poison strict upper triangle when beta != 0.
                            f64::NAN
                        } else {
                            ((i * 3 + j * 5 + 1) as f64) * 0.125
                        }
                    };

                    let mut cm1 = Mat::from_fn(n, n, make_init);
                    let mut rm1 = Mat::from_fn_row_major(n, n, make_init);
                    let mut strided_buf1 = vec![f64::NAN; (2 * n + 3) * (2 * n + 3)];
                    for j in 0..n {
                        for i in 0..n {
                            strided_buf1[(1 + 2 * i) * (2 * n + 3) + (1 + 2 * j)] = make_init(i, j);
                        }
                    }

                    syr_into(beta, cm1.as_mut(), alpha, &x).unwrap();
                    syr_into(beta, rm1.as_mut(), alpha, &x).unwrap();
                    {
                        let st1 = MatMut::from_strided_slice_mut(
                            &mut strided_buf1[(2 * n + 4)..],
                            n,
                            n,
                            2 * (2 * n + 3),
                            2,
                        )
                        .unwrap();
                        syr_into(beta, st1, alpha, &x).unwrap();
                    }
                    let st1_ref = MatRef::from_strided_slice(
                        &strided_buf1[(2 * n + 4)..],
                        n,
                        n,
                        2 * (2 * n + 3),
                        2,
                    )
                    .unwrap();

                    for i in 0..n {
                        for j in 0..n {
                            assert_eq!(cm1[(i, j)].to_bits(), cm1[(j, i)].to_bits());
                            assert_eq!(cm1[(i, j)].to_bits(), rm1[(i, j)].to_bits());
                            assert_eq!(cm1[(i, j)].to_bits(), st1_ref[(i, j)].to_bits());
                        }
                    }

                    // Now test `syr2_into` across all three layouts.
                    let mut cm2 = Mat::from_fn(n, n, make_init);
                    let mut rm2 = Mat::from_fn_row_major(n, n, make_init);
                    let mut strided_buf2 = vec![f64::NAN; (2 * n + 3) * (2 * n + 3)];
                    for j in 0..n {
                        for i in 0..n {
                            strided_buf2[(1 + 2 * i) * (2 * n + 3) + (1 + 2 * j)] = make_init(i, j);
                        }
                    }

                    syr2_into(beta, cm2.as_mut(), alpha, &x, &y).unwrap();
                    syr2_into(beta, rm2.as_mut(), alpha, &x, &y).unwrap();
                    {
                        let st2 = MatMut::from_strided_slice_mut(
                            &mut strided_buf2[(2 * n + 4)..],
                            n,
                            n,
                            2 * (2 * n + 3),
                            2,
                        )
                        .unwrap();
                        syr2_into(beta, st2, alpha, &x, &y).unwrap();
                    }
                    let st2_ref = MatRef::from_strided_slice(
                        &strided_buf2[(2 * n + 4)..],
                        n,
                        n,
                        2 * (2 * n + 3),
                        2,
                    )
                    .unwrap();

                    for i in 0..n {
                        for j in 0..n {
                            assert_eq!(cm2[(i, j)].to_bits(), cm2[(j, i)].to_bits());
                            assert_eq!(cm2[(i, j)].to_bits(), rm2[(i, j)].to_bits());
                            assert_eq!(cm2[(i, j)].to_bits(), st2_ref[(i, j)].to_bits());
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn trmv_lower_and_lower_t_ignore_poisoned_upper_across_all_layouts() {
        for n in [0_usize, 1, 2, 4, 17, 35] {
            let l_clean = Mat::from_fn(n, n, |i, j| {
                if i < j {
                    0.0
                } else {
                    (((i * 5 + j * 3 + 2) as f64) * 0.41).cos() + if i == j { 1.5 } else { 0.0 }
                }
            });
            let l_poison_cm =
                Mat::from_fn(n, n, |i, j| if i < j { f64::NAN } else { l_clean[(i, j)] });
            let l_poison_rm = l_poison_cm.to_row_major();
            let mut strided_buf = vec![f64::NAN; (2 * n + 3) * (2 * n + 3)];
            for j in 0..n {
                for i in j..n {
                    strided_buf[(1 + 2 * i) * (2 * n + 3) + (1 + 2 * j)] = l_clean[(i, j)];
                }
            }
            let l_strided =
                MatRef::from_strided_slice(&strided_buf[(2 * n + 4)..], n, n, 2 * (2 * n + 3), 2)
                    .unwrap();

            let x0: Vec<f64> = (0..n).map(|i| ((i * 9 + 1) as f64 * 0.37).sin()).collect();
            let want_lx = gemv(l_clean.as_ref(), &x0).unwrap();
            let want_ltx = gemv(l_clean.as_ref().transpose(), &x0).unwrap();

            for view in [l_poison_cm.as_ref(), l_poison_rm.as_ref(), l_strided] {
                let mut x = x0.clone();
                trmv_lower_in_place(view, &mut x).unwrap();
                for i in 0..n {
                    assert!(
                        (x[i] - want_lx[i]).abs() <= 1e-13,
                        "trmv_lower n={n} i={i}: {} vs {}",
                        x[i],
                        want_lx[i]
                    );
                }

                let mut xt = x0.clone();
                trmv_lower_t_in_place(view, &mut xt).unwrap();
                for i in 0..n {
                    assert!(
                        (xt[i] - want_ltx[i]).abs() <= 1e-13,
                        "trmv_lower_t n={n} i={i}: {} vs {}",
                        xt[i],
                        want_ltx[i]
                    );
                }
            }
        }
    }

    #[test]
    fn extreme_scales_cancelling_overflow_and_atomic_error_preservation() {
        let pow2 = |e: i32| scale_by_pow2_exp(1.0, e);

        // 1. Super-MAX cancellation in `syr_into` (`-2 * MAX + 2 * 2^1024 = 2^972`)
        // and `syr2_into` (`2 * MAX + (0 * 0 + (-MAX) * 2) = 0.0`).
        let mut a1 = Mat::from_row_major_slice(&[f64::MAX], 1, 1).unwrap();
        syr_into(-2.0, a1.as_mut(), 2.0, &[pow2(512)]).unwrap();
        assert_eq!(a1[(0, 0)], pow2(972));

        let mut a2 = Mat::from_row_major_slice(&[0.0, f64::NAN, f64::MAX, 3.0], 2, 2).unwrap();
        syr2_into(2.0, a2.as_mut(), 1.0, &[2.0, 0.0], &[0.0, -f64::MAX]).unwrap();
        assert_eq!(a2[(0, 0)], 0.0);
        assert_eq!(a2[(1, 0)], 0.0);
        assert_eq!(a2[(0, 1)].to_bits(), a2[(1, 0)].to_bits());
        assert_eq!(a2[(1, 1)], 6.0);

        // 2. Super-MAX cancellation in `trmv_lower_in_place` and `trmv_lower_t_in_place`.
        let l3 = Mat::from_row_major_slice(
            &[
                1.0,
                f64::NAN,
                f64::NAN, //
                0.0,
                1.0,
                f64::NAN, //
                f64::MAX,
                -f64::MAX,
                3.0,
            ],
            3,
            3,
        )
        .unwrap();
        let mut x3 = [2.0, 2.0, 1.0];
        trmv_lower_in_place(l3.as_ref(), &mut x3).unwrap();
        assert_eq!(x3, [2.0, 2.0, 3.0]);

        let l3_t = Mat::from_row_major_slice(
            &[
                f64::MAX,
                f64::NAN,
                f64::NAN, //
                -f64::MAX,
                1.0,
                f64::NAN, //
                3.0,
                0.0,
                1.0,
            ],
            3,
            3,
        )
        .unwrap();
        let mut xt3 = [2.0, 2.0, 1.0];
        trmv_lower_t_in_place(l3_t.as_ref(), &mut xt3).unwrap();
        assert_eq!(xt3, [3.0, 2.0, 1.0]);

        // 3. Atomic preservation on late-entry overflow, underflow, dimension mismatch, and NaN.
        let mut dst = Mat::from_row_major_slice(&[1.0, 2.0, 2.0, f64::MAX], 2, 2).unwrap();
        let dst_before = mat_bits(dst.as_ref());
        assert!(matches!(
            syr_into(1.0, dst.as_mut(), 1.0, &[1.0, f64::MAX]),
            Err(Error::NumericalInstability { .. })
        ));
        assert_eq!(mat_bits(dst.as_ref()), dst_before);

        assert!(matches!(
            syr2_into(1.0, dst.as_mut(), 1.0, &[1.0, f64::MAX], &[1.0, 2.0]),
            Err(Error::NumericalInstability { .. })
        ));
        assert_eq!(mat_bits(dst.as_ref()), dst_before);

        assert!(matches!(
            syr_into(1.0, dst.as_mut(), 1.0, &[1.0]),
            Err(Error::DimensionMismatch { .. })
        ));
        assert!(matches!(
            syr2_into(1.0, dst.as_mut(), 1.0, &[1.0, 2.0], &[1.0]),
            Err(Error::DimensionMismatch { .. })
        ));
        assert_eq!(
            syr_into(1.0, dst.as_mut(), 1.0, &[1.0, f64::NAN]),
            Err(Error::NonFiniteInput {
                name: "x".to_owned(),
                index: 1,
            })
        );
        assert_eq!(mat_bits(dst.as_ref()), dst_before);

        let mut x_ovf = [1.0, f64::MAX];
        let x_before = bits_vec(&x_ovf);
        let l_ovf = Mat::from_row_major_slice(&[2.0, f64::NAN, 1.0, 2.0], 2, 2).unwrap();
        assert!(matches!(
            trmv_lower_in_place(l_ovf.as_ref(), &mut x_ovf),
            Err(Error::NumericalInstability { .. })
        ));
        assert_eq!(bits_vec(&x_ovf), x_before);
        assert!(matches!(
            trmv_lower_t_in_place(l_ovf.as_ref(), &mut x_ovf),
            Err(Error::NumericalInstability { .. })
        ));
        assert_eq!(bits_vec(&x_ovf), x_before);

        // Non-finite lower-triangle entry in `l` fails with canonical column-major index.
        let l_bad = Mat::from_row_major_slice(&[1.0, 0.0, f64::NEG_INFINITY, 2.0], 2, 2).unwrap();
        assert_eq!(
            trmv_lower_in_place(l_bad.as_ref(), &mut x_ovf),
            Err(Error::NonFiniteInput {
                name: "l".to_owned(),
                index: 1,
            })
        );
        assert_eq!(bits_vec(&x_ovf), x_before);
    }
}
