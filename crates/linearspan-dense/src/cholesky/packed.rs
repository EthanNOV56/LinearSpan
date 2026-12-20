//! In-place Cholesky factorization and triangular solves for row-packed lower-triangular storage.
//!
//! An `n x n` lower-triangular matrix is stored row by row in a contiguous slice of length
//! `n * (n + 1) / 2`, where entry `(i, j)` for `0 <= j <= i < n` resides at linear index
//! `i * (i + 1) / 2 + j`. Every active row prefix `L[i, 0..=i]` is unit-stride contiguous,
//! allowing row-wise Cholesky–Banachiewicz factorization, forward substitution (`L x = b`), and
//! column-oriented backward substitution (`L^T x = b`) to stream contiguous slices with zero
//! heap allocations.

use linearspan_blas::blas1::with_fma;
use linearspan_core::{Error, Result, validate_finite_slice_named};

use super::cholesky_pivot;

/// Return the exact storage length `n * (n + 1) / 2` for a row-packed `n x n` lower triangle.
///
/// Entry `(i, j)` with `0 <= j <= i < n` resides at linear index `i * (i + 1) / 2 + j`.
/// Divides the even factor before multiplying so dimensions whose packed count fits in `usize`
/// never fail from premature `n * (n + 1)` overflow.
///
/// # Examples
///
/// ```
/// use linearspan_dense::cholesky::packed_lower_len;
///
/// assert_eq!(packed_lower_len(0)?, 0);
/// assert_eq!(packed_lower_len(1)?, 1);
/// assert_eq!(packed_lower_len(4)?, 10);
/// assert!(packed_lower_len(usize::MAX).is_err());
/// # Ok::<(), linearspan_core::Error>(())
/// ```
///
/// # Errors
///
/// Returns [`Error::InvalidInput`] if `n * (n + 1) / 2` overflows `usize`.
#[inline]
pub fn packed_lower_len(n: usize) -> Result<usize> {
    let len = if n & 1 == 0 {
        (n >> 1).checked_mul(n + 1)
    } else {
        n.checked_mul((n >> 1) + 1)
    };
    len.ok_or_else(|| Error::InvalidInput {
        detail: "packed lower-triangular matrix length overflows usize".to_owned(),
    })
}

#[inline(always)]
fn subtract_dot_4way(init: f64, a: &[f64], b: &[f64]) -> f64 {
    let mut s0 = init;
    let mut s1 = 0.0_f64;
    let mut s2 = 0.0_f64;
    let mut s3 = 0.0_f64;
    let (ca, ra) = a.as_chunks::<4>();
    let (cb, rb) = b.as_chunks::<4>();
    for (xa, xb) in ca.iter().zip(cb) {
        s0 = (-xa[0]).mul_add(xb[0], s0);
        s1 = (-xa[1]).mul_add(xb[1], s1);
        s2 = (-xa[2]).mul_add(xb[2], s2);
        s3 = (-xa[3]).mul_add(xb[3], s3);
    }
    for (&x, &y) in ra.iter().zip(rb) {
        s0 = (-x).mul_add(y, s0);
    }
    (s0 + s1) + (s2 + s3)
}

#[inline(always)]
fn axpy_4way(alpha: f64, x: &[f64], y: &mut [f64]) {
    let (cx, rx) = x.as_chunks::<4>();
    let (cy, ry) = y.as_chunks_mut::<4>();
    for (xa, ya) in cx.iter().zip(cy) {
        ya[0] = alpha.mul_add(xa[0], ya[0]);
        ya[1] = alpha.mul_add(xa[1], ya[1]);
        ya[2] = alpha.mul_add(xa[2], ya[2]);
        ya[3] = alpha.mul_add(xa[3], ya[3]);
    }
    for (&xv, yv) in rx.iter().zip(ry) {
        *yv = alpha.mul_add(xv, *yv);
    }
}

fn validate_packed_trsv(
    context: &str,
    n: usize,
    packed_lower: &[f64],
    rhs: &[f64],
) -> Result<usize> {
    let expected = packed_lower_len(n)?;
    if packed_lower.len() != expected {
        return Err(Error::DimensionMismatch {
            context: format!("{context} packed_lower length"),
            expected,
            actual: packed_lower.len(),
        });
    }
    if rhs.len() != n {
        return Err(Error::DimensionMismatch {
            context: format!("{context} rhs length"),
            expected: n,
            actual: rhs.len(),
        });
    }
    validate_finite_slice_named("packed_lower", packed_lower)?;
    validate_finite_slice_named("rhs", rhs)?;

    let mut row_offset = 0_usize;
    for i in 0..n {
        if packed_lower[row_offset + i] == 0.0 {
            return Err(Error::SingularMatrix {
                detail: format!("zero diagonal pivot at index {i} in {context}"),
            });
        }
        row_offset += i + 1;
    }
    Ok(expected)
}

/// Factor a symmetric positive definite `n x n` matrix `A = L L^T` **in place** in row-packed
/// lower-triangular storage (`i * (i + 1) / 2 + j` for `0 <= j <= i < n`).
///
/// Validates dimensions and finiteness of all `n * (n + 1) / 2` entries before modifying
/// `packed_lower`. An empty dimension `n == 0` with an empty slice returns `Ok(())`. Performs
/// strictly zero heap allocations on success.
///
/// # Examples
///
/// ```
/// use linearspan_dense::cholesky::cholesky_packed_lower_in_place;
///
/// let mut packed = [4.0, 2.0, 5.0];
/// cholesky_packed_lower_in_place(2, &mut packed)?;
/// assert_eq!(packed, [2.0, 1.0, 2.0]);
/// # Ok::<(), linearspan_core::Error>(())
/// ```
///
/// # Errors
///
/// Returns [`Error::InvalidInput`] if `n * (n + 1) / 2` overflows `usize`,
/// [`Error::DimensionMismatch`] if `packed_lower.len() != n * (n + 1) / 2`,
/// [`Error::NonFiniteInput`] at the earliest `NaN` or infinite entry in `packed_lower` (leaving
/// `packed_lower` untouched), [`Error::NotPositiveDefinite`] if a zero or negative pivot is
/// encountered, or [`Error::NumericalInstability`] if an off-diagonal division overflows.
pub fn cholesky_packed_lower_in_place(n: usize, packed_lower: &mut [f64]) -> Result<()> {
    let expected = packed_lower_len(n)?;
    if packed_lower.len() != expected {
        return Err(Error::DimensionMismatch {
            context: "cholesky_packed_lower_in_place packed_lower length".to_owned(),
            expected,
            actual: packed_lower.len(),
        });
    }
    validate_finite_slice_named("packed_lower", packed_lower)?;
    if n == 0 {
        return Ok(());
    }

    with_fma(
        #[inline(always)]
        || {
            let mut row_offset = 0_usize;
            for i in 0..n {
                let (prev_rows, rest) = packed_lower.split_at_mut(row_offset);
                let row_i = &mut rest[..=i];

                let mut prev_offset = 0_usize;
                for j in 0..i {
                    let row_j = &prev_rows[prev_offset..prev_offset + j + 1];
                    let acc = subtract_dot_4way(row_i[j], &row_i[..j], &row_j[..j]);
                    let l_ij = acc / row_j[j];
                    if !l_ij.is_finite() {
                        return Err(Error::NumericalInstability {
                            detail: "packed Cholesky entry overflowed during pivot division"
                                .to_owned(),
                        });
                    }
                    row_i[j] = l_ij;
                    prev_offset += j + 1;
                }

                let diag = subtract_dot_4way(row_i[i], &row_i[..i], &row_i[..i]);
                row_i[i] = cholesky_pivot(diag, i)?;
                row_offset += i + 1;
            }
            Ok(())
        },
    )
}

/// Solve the lower-triangular system `L x = b` **in place** using a row-packed lower factor
/// (`i * (i + 1) / 2 + j` for `0 <= j <= i < n`), overwriting `rhs` with `x`.
///
/// Validates slice lengths, finiteness of `packed_lower` and `rhs`, and non-singularity of all
/// `n` diagonal pivots before modifying `rhs`. When `n == 0` and both slices are empty, returns
/// `Ok(())`. Performs strictly zero heap allocations on success.
///
/// # Examples
///
/// ```
/// use linearspan_dense::cholesky::trsv_packed_lower_in_place;
///
/// let factor = [2.0, 1.0, 2.0];
/// let mut rhs = [2.0, 5.0];
/// trsv_packed_lower_in_place(2, &factor, &mut rhs)?;
/// assert_eq!(rhs, [1.0, 2.0]);
/// # Ok::<(), linearspan_core::Error>(())
/// ```
///
/// # Errors
///
/// Returns [`Error::InvalidInput`] if `n * (n + 1) / 2` overflows `usize`,
/// [`Error::DimensionMismatch`] if `packed_lower.len() != n * (n + 1) / 2` or `rhs.len() != n`,
/// [`Error::NonFiniteInput`] if `packed_lower` or `rhs` contains a non-finite entry,
/// [`Error::SingularMatrix`] if any diagonal entry of `packed_lower` is zero (all leaving `rhs`
/// untouched), or [`Error::NumericalInstability`] if an intermediate or solved entry overflows.
pub fn trsv_packed_lower_in_place(n: usize, packed_lower: &[f64], rhs: &mut [f64]) -> Result<()> {
    validate_packed_trsv("trsv_packed_lower_in_place", n, packed_lower, rhs)?;
    if n == 0 {
        return Ok(());
    }

    let finite = with_fma(
        #[inline(always)]
        || {
            let mut offset = 0_usize;
            for i in 0..n {
                let row = &packed_lower[offset..offset + i + 1];
                let acc = subtract_dot_4way(rhs[i], &row[..i], &rhs[..i]);
                let xi = acc / row[i];
                if !xi.is_finite() {
                    return false;
                }
                rhs[i] = xi;
                offset += i + 1;
            }
            true
        },
    );
    if !finite {
        return Err(Error::NumericalInstability {
            detail: "trsv_packed_lower_in_place overflowed to a non-finite value".to_owned(),
        });
    }
    Ok(())
}

/// Solve the transposed lower-triangular system `L^T x = b` **in place** using a row-packed
/// lower factor (`i * (i + 1) / 2 + j` for `0 <= j <= i < n`), overwriting `rhs` with `x`.
///
/// Validates slice lengths, finiteness of `packed_lower` and `rhs`, and non-singularity of all
/// `n` diagonal pivots before modifying `rhs`. When `n == 0` and both slices are empty, returns
/// `Ok(())`. Performs strictly zero heap allocations on success.
///
/// # Examples
///
/// ```
/// use linearspan_dense::cholesky::{
///     cholesky_packed_lower_in_place, trsv_packed_lower_in_place, trsv_packed_lower_t_in_place,
/// };
///
/// let mut factor = [4.0, 2.0, 5.0];
/// cholesky_packed_lower_in_place(2, &mut factor)?;
/// let mut x = [2.0, 5.0];
/// trsv_packed_lower_in_place(2, &factor, &mut x)?;
/// trsv_packed_lower_t_in_place(2, &factor, &mut x)?;
/// assert_eq!(x, [0.0, 1.0]);
/// # Ok::<(), linearspan_core::Error>(())
/// ```
///
/// # Errors
///
/// Returns [`Error::InvalidInput`] if `n * (n + 1) / 2` overflows `usize`,
/// [`Error::DimensionMismatch`] if `packed_lower.len() != n * (n + 1) / 2` or `rhs.len() != n`,
/// [`Error::NonFiniteInput`] if `packed_lower` or `rhs` contains a non-finite entry,
/// [`Error::SingularMatrix`] if any diagonal entry of `packed_lower` is zero (all leaving `rhs`
/// untouched), or [`Error::NumericalInstability`] if an intermediate or solved entry overflows.
pub fn trsv_packed_lower_t_in_place(n: usize, packed_lower: &[f64], rhs: &mut [f64]) -> Result<()> {
    let mut offset = validate_packed_trsv("trsv_packed_lower_t_in_place", n, packed_lower, rhs)?;
    if n == 0 {
        return Ok(());
    }

    let finite = with_fma(
        #[inline(always)]
        || {
            for i in (0..n).rev() {
                offset -= i + 1;
                let row = &packed_lower[offset..offset + i + 1];
                let xi = rhs[i] / row[i];
                if !xi.is_finite() {
                    return false;
                }
                rhs[i] = xi;
                if xi != 0.0 && i > 0 {
                    axpy_4way(-xi, &row[..i], &mut rhs[..i]);
                }
            }
            true
        },
    );
    if !finite {
        return Err(Error::NumericalInstability {
            detail: "trsv_packed_lower_t_in_place overflowed to a non-finite value".to_owned(),
        });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use linearspan_core::{ColRef, Error, Mat, frobenius_norm, l2_norm};

    use super::{
        cholesky_packed_lower_in_place, packed_lower_len, trsv_packed_lower_in_place,
        trsv_packed_lower_t_in_place,
    };
    use crate::Cholesky;

    #[test]
    fn worked_two_by_two_factor_and_triangular_solves_are_exact() {
        let mut factor = [4.0, 2.0, 5.0];
        cholesky_packed_lower_in_place(2, &mut factor).unwrap();
        assert_eq!(factor, [2.0, 1.0, 2.0]);

        let mut z = [2.0, 5.0];
        trsv_packed_lower_in_place(2, &factor, &mut z).unwrap();
        assert_eq!(z, [1.0, 2.0]);

        let mut x = z;
        trsv_packed_lower_t_in_place(2, &factor, &mut x).unwrap();
        assert_eq!(x, [0.0, 1.0]);
    }

    #[test]
    fn seeded_spd_systems_match_dense_cholesky_across_orders() {
        fn next_unit(state: &mut u64) -> f64 {
            *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = *state;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^= z >> 31;
            ((z >> 11) as f64) * 2.0_f64.powi(-52) - 1.0
        }

        let orders: &[usize] = if cfg!(miri) {
            &[1, 2, 3, 4, 5, 7, 8, 9, 16, 32]
        } else {
            &[
                1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23,
                24, 25, 26, 27, 28, 29, 30, 31, 32, 45,
            ]
        };
        let mut seed = 0x5eed_cafe_1234_9876_u64;

        for &n in orders {
            for shift in [1.0, 1e-4] {
                let b_mat = Mat::from_fn(n, n, |_, _| next_unit(&mut seed));
                let a = Mat::from_fn(n, n, |i, j| {
                    let mut sum = if i == j { shift * (n as f64) } else { 0.0 };
                    for k in 0..n {
                        sum += b_mat[(i, k)] * b_mat[(j, k)];
                    }
                    sum
                });
                let rhs: Vec<f64> = (0..n).map(|_| next_unit(&mut seed)).collect();

                let mut packed = Vec::with_capacity(packed_lower_len(n).unwrap());
                for i in 0..n {
                    for j in 0..=i {
                        packed.push(a[(i, j)]);
                    }
                }

                cholesky_packed_lower_in_place(n, &mut packed).unwrap();
                let dense = Cholesky::factor(a.as_ref()).unwrap();
                let dense_l = dense.lower_factor();

                let mut packed_l_mat = Mat::<f64>::zeros(n, n);
                let mut offset = 0_usize;
                for i in 0..n {
                    for j in 0..=i {
                        packed_l_mat[(i, j)] = packed[offset + j];
                    }
                    offset += i + 1;
                }
                let kappa_l = if shift >= 1.0 { 10.0 } else { 1e3 };
                let kappa_a = kappa_l * kappa_l;

                // Reconstruction residual ||L L^T - A||_F / ||A||_F at machine precision,
                // plus condition-scaled forward parity against dense Cholesky.
                let a_norm = frobenius_norm(a.as_ref()).unwrap();
                let recon_diff = Mat::from_fn(n, n, |i, j| {
                    let mut s = 0.0;
                    for k in 0..=i.min(j) {
                        s += packed_l_mat[(i, k)] * packed_l_mat[(j, k)];
                    }
                    s - a[(i, j)]
                });
                let recon_err = frobenius_norm(recon_diff.as_ref()).unwrap() / a_norm;
                assert!(
                    recon_err <= 1e-14,
                    "n={n} shift={shift} recon_err={recon_err:e}"
                );

                let l_norm = frobenius_norm(dense_l).unwrap();
                let diff_l = Mat::from_fn(n, n, |i, j| packed_l_mat[(i, j)] - dense_l[(i, j)]);
                let rel_l = frobenius_norm(diff_l.as_ref()).unwrap() / l_norm;
                assert!(
                    rel_l <= 1e-14 * kappa_l,
                    "n={n} shift={shift} rel_l={rel_l:e}"
                );

                let want_z = dense.solve_lower(ColRef::from_slice(&rhs)).unwrap();
                let mut got_z = rhs.clone();
                trsv_packed_lower_in_place(n, &packed, &mut got_z).unwrap();
                let diff_z: Vec<f64> = got_z
                    .iter()
                    .zip(want_z.as_slice())
                    .map(|(g, w)| g - w)
                    .collect();
                assert!(
                    l2_norm(&diff_z) <= 1e-14 * kappa_l * l2_norm(want_z.as_slice()).max(1.0),
                    "n={n} shift={shift}"
                );
                let res_z: Vec<f64> = (0..n)
                    .map(|i| {
                        let mut lz_i = 0.0;
                        for j in 0..=i {
                            lz_i += packed_l_mat[(i, j)] * got_z[j];
                        }
                        lz_i - rhs[i]
                    })
                    .collect();
                assert!(
                    l2_norm(&res_z) <= 1e-14 * (l_norm * l2_norm(&got_z) + l2_norm(&rhs)),
                    "n={n} shift={shift}"
                );

                let want_u = dense.solve_upper_t(ColRef::from_slice(&rhs)).unwrap();
                let mut got_u = rhs.clone();
                trsv_packed_lower_t_in_place(n, &packed, &mut got_u).unwrap();
                let diff_u: Vec<f64> = got_u
                    .iter()
                    .zip(want_u.as_slice())
                    .map(|(g, w)| g - w)
                    .collect();
                assert!(
                    l2_norm(&diff_u) <= 1e-14 * kappa_l * l2_norm(want_u.as_slice()).max(1.0),
                    "n={n} shift={shift}"
                );
                let res_u: Vec<f64> = (0..n)
                    .map(|i| {
                        let mut ltu_i = 0.0;
                        for j in i..n {
                            ltu_i += packed_l_mat[(j, i)] * got_u[j];
                        }
                        ltu_i - rhs[i]
                    })
                    .collect();
                assert!(
                    l2_norm(&res_u) <= 1e-14 * (l_norm * l2_norm(&got_u) + l2_norm(&rhs)),
                    "n={n} shift={shift}"
                );

                // Full SPD solve L L^T x = rhs and backward residual ||A x - rhs||_2.
                let mut x = got_z;
                trsv_packed_lower_t_in_place(n, &packed, &mut x).unwrap();
                let want_x = dense.solve(ColRef::from_slice(&rhs)).unwrap();
                let diff_x: Vec<f64> = x
                    .iter()
                    .zip(want_x.as_slice())
                    .map(|(g, w)| g - w)
                    .collect();
                let x_norm = l2_norm(&x);
                assert!(
                    l2_norm(&diff_x) <= 1e-13 * kappa_a * x_norm.max(1.0),
                    "n={n} shift={shift}"
                );

                let residual: Vec<f64> = (0..n)
                    .map(|i| {
                        let mut ax_i = 0.0;
                        for j in 0..n {
                            ax_i += a[(i, j)] * x[j];
                        }
                        ax_i - rhs[i]
                    })
                    .collect();
                let bwd_err = l2_norm(&residual) / (a_norm * x_norm + l2_norm(&rhs));
                assert!(bwd_err <= 1e-14, "n={n} shift={shift} bwd_err={bwd_err:e}");
            }
        }
    }

    #[test]
    fn empty_dimensions_length_overflow_and_mismatched_slices_fail_closed() {
        assert_eq!(packed_lower_len(0).unwrap(), 0);
        assert_eq!(packed_lower_len(1).unwrap(), 1);
        assert_eq!(packed_lower_len(2).unwrap(), 3);
        assert_eq!(packed_lower_len(32).unwrap(), 528);

        // Empty n = 0 succeeds only when slices are also empty.
        cholesky_packed_lower_in_place(0, &mut []).unwrap();
        trsv_packed_lower_in_place(0, &[], &mut []).unwrap();
        trsv_packed_lower_t_in_place(0, &[], &mut []).unwrap();

        let mut extra = [1.0];
        assert!(matches!(
            cholesky_packed_lower_in_place(0, &mut extra),
            Err(Error::DimensionMismatch {
                expected: 0,
                actual: 1,
                ..
            })
        ));
        assert_eq!(extra, [1.0]);
        assert!(matches!(
            trsv_packed_lower_in_place(0, &extra, &mut []),
            Err(Error::DimensionMismatch {
                expected: 0,
                actual: 1,
                ..
            })
        ));
        assert!(matches!(
            trsv_packed_lower_t_in_place(0, &[], &mut extra),
            Err(Error::DimensionMismatch {
                expected: 0,
                actual: 1,
                ..
            })
        ));
        assert_eq!(extra, [1.0]);

        // Overflow checks, including boundary where n * (n + 1) overflows usize on 64-bit
        // while n * (n + 1) / 2 fits.
        #[cfg(target_pointer_width = "64")]
        {
            let boundary = 1_usize << 32;
            assert_eq!(
                packed_lower_len(boundary).unwrap(),
                (1_usize << 31) * (boundary + 1)
            );
            assert!(matches!(
                packed_lower_len(1_usize << 33),
                Err(Error::InvalidInput { .. })
            ));
        }
        for huge in [usize::MAX - 1, usize::MAX] {
            assert!(matches!(
                packed_lower_len(huge),
                Err(Error::InvalidInput { .. })
            ));
            assert!(matches!(
                cholesky_packed_lower_in_place(huge, &mut []),
                Err(Error::InvalidInput { .. })
            ));
            assert!(matches!(
                trsv_packed_lower_in_place(huge, &[], &mut []),
                Err(Error::InvalidInput { .. })
            ));
            assert!(matches!(
                trsv_packed_lower_t_in_place(huge, &[], &mut []),
                Err(Error::InvalidInput { .. })
            ));
        }

        // Wrong packed_lower and rhs lengths preserve caller buffers.
        let mut short = [4.0, 2.0];
        assert!(matches!(
            cholesky_packed_lower_in_place(2, &mut short),
            Err(Error::DimensionMismatch {
                expected: 3,
                actual: 2,
                ..
            })
        ));
        assert_eq!(short, [4.0, 2.0]);

        let factor = [2.0, 1.0, 2.0];
        let mut rhs3 = [1.0, 2.0, 3.0];
        assert!(matches!(
            trsv_packed_lower_in_place(2, &short, &mut [1.0, 2.0]),
            Err(Error::DimensionMismatch {
                expected: 3,
                actual: 2,
                ..
            })
        ));
        assert!(matches!(
            trsv_packed_lower_in_place(2, &factor, &mut rhs3),
            Err(Error::DimensionMismatch {
                expected: 2,
                actual: 3,
                ..
            })
        ));
        assert!(matches!(
            trsv_packed_lower_t_in_place(2, &factor, &mut rhs3),
            Err(Error::DimensionMismatch {
                expected: 2,
                actual: 3,
                ..
            })
        ));
        assert_eq!(rhs3, [1.0, 2.0, 3.0]);
    }

    #[test]
    fn nonpositive_pivots_singular_diagonals_nonfinite_and_overflow_fail_closed() {
        // Subnormal positive 1x1 pivot succeeds.
        let mut tiny_spd = [f64::from_bits(1)];
        cholesky_packed_lower_in_place(1, &mut tiny_spd).unwrap();
        assert_eq!(tiny_spd, [2.0_f64.powi(-537)]);

        // Zero and negative pivots at leading and trailing positions report exact pivot_index.
        for (input, expected_idx, expected_val) in [
            ([0.0, 1.0, 2.0], 0, 0.0),
            ([-0.0, 1.0, 2.0], 0, 0.0),
            ([-4.0, 1.0, 2.0], 0, -4.0),
            ([4.0, 2.0, 1.0], 1, 0.0),
            ([4.0, 3.0, 2.0], 1, -0.25),
        ] {
            let mut buf = input;
            assert_eq!(
                cholesky_packed_lower_in_place(2, &mut buf),
                Err(Error::NotPositiveDefinite {
                    pivot_index: expected_idx,
                    pivot_value: expected_val,
                })
            );
        }

        // Zero diagonal pivots in trsv fail before modifying rhs; zero off-diagonals succeed.
        let mut diag_only = [2.0, 0.0, 4.0, 0.0, 0.0, 5.0];
        let mut rhs = [6.0, 8.0, 15.0];
        trsv_packed_lower_in_place(3, &diag_only, &mut rhs).unwrap();
        assert_eq!(rhs, [3.0, 2.0, 3.0]);
        trsv_packed_lower_t_in_place(3, &diag_only, &mut rhs).unwrap();
        assert_eq!(rhs, [1.5, 0.5, 0.6]);

        for (zero_diag_pos, diag_idx) in [(0, 0), (1, 2), (2, 5)] {
            for zero in [0.0, -0.0] {
                diag_only = [2.0, 1.0, 4.0, -1.0, 0.5, 5.0];
                diag_only[diag_idx] = zero;
                let orig_rhs = [3.0, -2.0, 7.0];
                let mut b1 = orig_rhs;
                let mut b2 = orig_rhs;
                assert!(
                    matches!(
                        trsv_packed_lower_in_place(3, &diag_only, &mut b1),
                        Err(Error::SingularMatrix { .. })
                    ),
                    "pos={zero_diag_pos}"
                );
                assert_eq!(b1, orig_rhs);
                assert!(
                    matches!(
                        trsv_packed_lower_t_in_place(3, &diag_only, &mut b2),
                        Err(Error::SingularMatrix { .. })
                    ),
                    "pos={zero_diag_pos}"
                );
                assert_eq!(b2, orig_rhs);
            }
        }

        // Non-finite inputs fail before any buffer mutation, reporting earliest index and
        // `packed_lower` before `rhs`.
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            for idx in 0..6 {
                let mut base = [4.0, 1.0, 4.0, 0.5, 0.5, 4.0];
                base[idx] = bad;
                let snapshot = base.map(f64::to_bits);
                assert_eq!(
                    cholesky_packed_lower_in_place(3, &mut base),
                    Err(Error::NonFiniteInput {
                        name: "packed_lower".to_owned(),
                        index: idx,
                    })
                );
                assert_eq!(base.map(f64::to_bits), snapshot);

                let mut zero_rhs = [0.0; 3];
                assert_eq!(
                    trsv_packed_lower_in_place(3, &base, &mut zero_rhs),
                    Err(Error::NonFiniteInput {
                        name: "packed_lower".to_owned(),
                        index: idx,
                    })
                );
                assert_eq!(zero_rhs, [0.0; 3]);
                assert_eq!(
                    trsv_packed_lower_t_in_place(3, &base, &mut [f64::NAN; 3]),
                    Err(Error::NonFiniteInput {
                        name: "packed_lower".to_owned(),
                        index: idx,
                    })
                );
            }
            for r_idx in 0..3 {
                let clean = [2.0, 1.0, 2.0, 0.5, 0.5, 2.0];
                let mut bad_rhs = [1.0; 3];
                bad_rhs[r_idx] = bad;
                let snap = bad_rhs.map(f64::to_bits);
                assert_eq!(
                    trsv_packed_lower_in_place(3, &clean, &mut bad_rhs),
                    Err(Error::NonFiniteInput {
                        name: "rhs".to_owned(),
                        index: r_idx,
                    })
                );
                assert_eq!(bad_rhs.map(f64::to_bits), snap);
                assert_eq!(
                    trsv_packed_lower_t_in_place(3, &clean, &mut bad_rhs),
                    Err(Error::NonFiniteInput {
                        name: "rhs".to_owned(),
                        index: r_idx,
                    })
                );
                assert_eq!(bad_rhs.map(f64::to_bits), snap);
            }
        }

        // Off-diagonal Cholesky division overflow and trsv forward/backward overflows fail closed.
        let mut chol_overflow = [f64::from_bits(1), 1e300, 1e308];
        assert!(matches!(
            cholesky_packed_lower_in_place(2, &mut chol_overflow),
            Err(Error::NumericalInstability { .. })
        ));

        let tiny_diag = [1e-20, 1.0, 1.0];
        assert!(matches!(
            trsv_packed_lower_in_place(2, &tiny_diag, &mut [1e300, 1.0]),
            Err(Error::NumericalInstability { .. })
        ));
        let tiny_last = [1.0, 1.0, 1e-20];
        assert!(matches!(
            trsv_packed_lower_t_in_place(2, &tiny_last, &mut [1.0, 1e300]),
            Err(Error::NumericalInstability { .. })
        ));
        let huge_off = [1.0, 1e200, 1.0];
        assert!(matches!(
            trsv_packed_lower_in_place(2, &huge_off, &mut [1e200, -1e308]),
            Err(Error::NumericalInstability { .. })
        ));
        assert!(matches!(
            trsv_packed_lower_t_in_place(2, &huge_off, &mut [1.0, -1e200]),
            Err(Error::NumericalInstability { .. })
        ));
    }
}
