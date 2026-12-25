//! Compensated matrix-vector multiplication ([`compensated_gemv_into`],
//! [`compensated_gemv_t_into`]) combining four-lane Ogita–Rump–Oishi `Dot2` accumulation with
//! exact fixed-point triple-product replay on heavy cancellation or extreme scales.

use linearspan_core::{
    Error, MatRef, Result, exact::sum_triple_products, validate_finite_slice_named,
};

use crate::blas1::with_fma;
use crate::products::{ordinary, ordinary_matrix, ordinary_slice};

#[inline(always)]
fn dot2_scaled_step(s: &mut f64, c: &mut f64, m: &mut f64, alpha: f64, a_ij: f64, x_j: f64) {
    let p = a_ij * x_j;
    let ep = a_ij.mul_add(x_j, -p);
    let (q, eq) = if alpha == 1.0 {
        (p, ep)
    } else {
        let q_hi = alpha * p;
        let q_lo1 = alpha.mul_add(p, -q_hi);
        (q_hi, alpha.mul_add(ep, q_lo1))
    };
    let t = *s + q;
    let v = t - *s;
    let es = (*s - (t - v)) + (q - v);
    *s = t;
    *c += eq + es;
    *m += q.abs();
}

#[inline(always)]
fn merge_dot2(left: (f64, f64), right: (f64, f64)) -> (f64, f64) {
    let s = left.0 + right.0;
    let v = s - left.0;
    let e = (left.0 - (s - v)) + (right.0 - v);
    (s, (left.1 + right.1) + e)
}

#[inline(always)]
fn dot2_row_slice(row: &[f64], alpha: f64, x: &[f64], beta: f64, old_yi: f64) -> (f64, f64) {
    let mut s = [0.0_f64; 4];
    let mut c = [0.0_f64; 4];
    let mut m = [0.0_f64; 4];

    let (chunks_a, rem_a) = row.as_chunks::<4>();
    let (chunks_x, rem_x) = x.as_chunks::<4>();
    for (ca, cx) in chunks_a.iter().zip(chunks_x) {
        for k in 0..4 {
            dot2_scaled_step(&mut s[k], &mut c[k], &mut m[k], alpha, ca[k], cx[k]);
        }
    }
    for (k, (&aij, &xj)) in rem_a.iter().zip(rem_x).enumerate() {
        dot2_scaled_step(&mut s[k], &mut c[k], &mut m[k], alpha, aij, xj);
    }

    let l01 = merge_dot2((s[0], c[0]), (s[1], c[1]));
    let l23 = merge_dot2((s[2], c[2]), (s[3], c[3]));
    let (mut sum, mut comp) = merge_dot2(l01, l23);
    let mut mag = (m[0] + m[1]) + (m[2] + m[3]);

    if beta != 0.0 {
        dot2_scaled_step(&mut sum, &mut comp, &mut mag, 1.0, beta, old_yi);
    }
    (sum + comp, mag)
}

#[inline(always)]
fn dot2_row_strided(
    op: MatRef<'_, f64>,
    i: usize,
    alpha: f64,
    x: &[f64],
    beta: f64,
    old_yi: f64,
) -> (f64, f64) {
    let mut s = [0.0_f64; 4];
    let mut c = [0.0_f64; 4];
    let mut m = [0.0_f64; 4];

    let n = x.len();
    let chunks = n / 4;
    for blk in 0..chunks {
        let base = blk * 4;
        for k in 0..4 {
            dot2_scaled_step(
                &mut s[k],
                &mut c[k],
                &mut m[k],
                alpha,
                op[(i, base + k)],
                x[base + k],
            );
        }
    }
    let rem_base = chunks * 4;
    for k in 0..(n - rem_base) {
        let j = rem_base + k;
        dot2_scaled_step(&mut s[k], &mut c[k], &mut m[k], alpha, op[(i, j)], x[j]);
    }

    let l01 = merge_dot2((s[0], c[0]), (s[1], c[1]));
    let l23 = merge_dot2((s[2], c[2]), (s[3], c[3]));
    let (mut sum, mut comp) = merge_dot2(l01, l23);
    let mut mag = (m[0] + m[1]) + (m[2] + m[3]);

    if beta != 0.0 {
        dot2_scaled_step(&mut sum, &mut comp, &mut mag, 1.0, beta, old_yi);
    }
    (sum + comp, mag)
}

fn eval_row_fast(
    op: MatRef<'_, f64>,
    row_major: Option<(&[f64], usize)>,
    i: usize,
    alpha: f64,
    x: &[f64],
    beta: f64,
    old_yi: f64,
) -> Option<f64> {
    let n = x.len();
    let (total, mag) = with_fma(
        #[inline(always)]
        || {
            if let Some((data, rs)) = row_major {
                dot2_row_slice(&data[i * rs..i * rs + n], alpha, x, beta, old_yi)
            } else {
                dot2_row_strided(op, i, alpha, x, beta, old_yi)
            }
        },
    );

    const MIN: f64 = f64::from_bits((1023 - 900) << 52);
    const MAX: f64 = f64::from_bits((1023 + 960) << 52);
    const COND_POW2: f64 = f64::from_bits((1023 + 44) << 52);
    const COND_GEN: f64 = f64::from_bits((1023 + 42) << 52);

    let alpha_is_pow2 = (alpha.to_bits() & ((1_u64 << 52) - 1)) == 0;
    let cond_scale = if alpha_is_pow2 { COND_POW2 } else { COND_GEN };
    let abs_total = total.abs();
    let steps = (n / 4 + 5) as f64;
    if (MIN..=MAX).contains(&abs_total)
        && steps < 67_108_864.0
        && (steps * steps) * mag <= cond_scale * abs_total
    {
        return Some(total);
    }

    if total == 0.0 && mag == 0.0 && (beta == 0.0 || old_yi == 0.0) {
        let all_zero_terms = if let Some((data, rs)) = row_major {
            data[i * rs..i * rs + n]
                .iter()
                .zip(x)
                .all(|(&aij, &xj)| aij == 0.0 || xj == 0.0)
        } else {
            (0..n).all(|j| op[(i, j)] == 0.0 || x[j] == 0.0)
        };
        if all_zero_terms {
            return Some(0.0);
        }
    }
    None
}

#[cold]
fn eval_row_exact(
    op: MatRef<'_, f64>,
    i: usize,
    alpha: f64,
    x: &[f64],
    beta: f64,
    old_yi: f64,
) -> Result<f64> {
    let terms = x.iter().enumerate().map(|(j, &xj)| [alpha, op[(i, j)], xj]);
    let old = (beta != 0.0).then_some([beta, old_yi, 1.0]);
    sum_triple_products(terms.chain(old))
}

fn compensated_gemv_checked<const TRANS: bool>(
    beta: f64,
    y: &mut [f64],
    alpha: f64,
    a: MatRef<'_, f64>,
    x: &[f64],
) -> Result<()> {
    super::check_gemv::<TRANS>(a, x.len(), Some(y.len()))?;
    validate_finite_slice_named("beta", &[beta])?;
    validate_finite_slice_named("alpha", &[alpha])?;

    // Validate all entries of `a` (canonical column-major index) and `x` up front so even
    // `NaN * 0.0` or `±Inf * 0.0` fails closed with `Error::NonFiniteInput`.
    let ord_a = ordinary_matrix("a", a, false)?;
    let ord_x = ordinary_slice("x", x)?;
    let ord_y = if beta != 0.0 {
        ordinary_slice("y", y)?
    } else {
        true
    };

    if y.is_empty() {
        return Ok(());
    }
    if x.is_empty() || alpha == 0.0 {
        if beta == 0.0 {
            y.fill(0.0);
            return Ok(());
        }
        if beta != 1.0 {
            for &yi in y.iter() {
                let z = beta * yi;
                if !z.is_finite() || (yi != 0.0 && z == 0.0) {
                    return Err(Error::NumericalInstability {
                        detail: "compensated GEMV scaled destination outside finite f64 range"
                            .to_owned(),
                    });
                }
            }
            for yi in y.iter_mut() {
                *yi *= beta;
            }
        }
        return Ok(());
    }

    let op = if TRANS { a.transpose() } else { a };
    let all_ordinary =
        ordinary(alpha) && ord_a && ord_x && (beta == 0.0 || (ordinary(beta) && ord_y));

    if !all_ordinary {
        for commit in [false, true] {
            for (i, yi) in y.iter_mut().enumerate() {
                let old = if beta == 0.0 { 0.0 } else { *yi };
                let val = eval_row_exact(op, i, alpha, x, beta, old)?;
                if commit {
                    *yi = val;
                }
            }
        }
        return Ok(());
    }

    if crate::simd::try_compensated_gemv_avx2(op, alpha, x, beta, y, |i, old| {
        eval_row_exact(op, i, alpha, x, beta, old)
    })? {
        return Ok(());
    }

    let row_major = op.try_strided_row_major();
    for (i, yi) in y.iter_mut().enumerate() {
        let old = if beta == 0.0 { 0.0 } else { *yi };
        *yi = match eval_row_fast(op, row_major, i, alpha, x, beta, old) {
            Some(val) => val,
            None => eval_row_exact(op, i, alpha, x, beta, old)?,
        };
    }
    Ok(())
}

/// Compute $y \leftarrow \beta y + \alpha A x$ in place using compensated `Dot2` accumulation and
/// exact triple-product replay on heavy cancellation or extreme scales, with strictly `0` heap
/// allocations.
///
/// Shares the exact `(beta, y, alpha, a, x)` parameter order of [`super::gemv_into`]. When
/// `beta == 0.0`, pre-existing entries in `y` (including `NaN` or `±Inf`) are overwritten without
/// multiplying by `0.0`. Unlike [`super::gemv_into`], every entry of `a` and `x` is validated up
/// front so `NaN * 0.0` and `±Inf * 0.0` always fail closed with [`Error::NonFiniteInput`], and
/// cancellation across both $A x$ and $\beta y$ (e.g. $\alpha (A x)_i + \beta y_i$ cancelling
/// leading digits or intermediate overflows) is recovered accurately.
///
/// # Examples
///
/// ```
/// use linearspan_blas::blas2::compensated_gemv_into;
/// use linearspan_core::{Error, MatRef};
///
/// let row = [1e20, 1.0, -1e20];
/// let a = MatRef::from_row_major_slice(&row, 1, 3)?;
/// let mut y = [f64::NAN];
/// compensated_gemv_into(0.0, &mut y, 1.0, a, &[1.0, 1.0, 1.0])?;
/// assert_eq!(y, [1.0]);
/// # Ok::<(), Error>(())
/// ```
///
/// # Errors
///
/// Returns [`Error::DimensionMismatch`] if `x.len() != a.ncols()` or `y.len() != a.nrows()`,
/// [`Error::InvalidInput`] on logical matrix size overflow, [`Error::NonFiniteInput`] if `beta`,
/// `alpha`, `a`, `x`, or (when `beta != 0.0`) `y` contains `NaN` or `±Inf`, or
/// [`Error::NumericalInstability`] if an exact output entry overflows `f64::MAX` or is
/// mathematically nonzero yet underflows to `0.0` (leaving `y` unmodified).
pub fn compensated_gemv_into(
    beta: f64,
    y: &mut [f64],
    alpha: f64,
    a: MatRef<'_, f64>,
    x: &[f64],
) -> Result<()> {
    compensated_gemv_checked::<false>(beta, y, alpha, a, x)
}

/// Compute $y \leftarrow \beta y + \alpha A^\top x$ in place using compensated `Dot2` accumulation
/// and exact triple-product replay on heavy cancellation or extreme scales, with strictly `0` heap
/// allocations.
///
/// Shares the exact `(beta, y, alpha, a, x)` parameter order of [`super::gemv_t_into`]. When
/// `beta == 0.0`, pre-existing entries in `y` are overwritten without multiplying by `0.0`.
/// Non-finite entries in `a` always report the caller's canonical column-major index in `a`.
///
/// # Examples
///
/// ```
/// use linearspan_blas::blas2::compensated_gemv_t_into;
/// use linearspan_core::{Error, MatRef};
///
/// let col = [1e20, 1.0, -1e20];
/// let a = MatRef::from_col_major_slice(&col, 3, 1)?;
/// let mut y = [f64::NAN];
/// compensated_gemv_t_into(0.0, &mut y, 1.0, a, &[1.0, 1.0, 1.0])?;
/// assert_eq!(y, [1.0]);
/// # Ok::<(), Error>(())
/// ```
///
/// # Errors
///
/// Returns [`Error::DimensionMismatch`] if `x.len() != a.nrows()` or `y.len() != a.ncols()`,
/// [`Error::InvalidInput`] on logical matrix size overflow, [`Error::NonFiniteInput`] if `beta`,
/// `alpha`, `a`, `x`, or (when `beta != 0.0`) `y` contains `NaN` or `±Inf`, or
/// [`Error::NumericalInstability`] if an exact output entry overflows `f64::MAX` or is
/// mathematically nonzero yet underflows to `0.0` (leaving `y` unmodified).
pub fn compensated_gemv_t_into(
    beta: f64,
    y: &mut [f64],
    alpha: f64,
    a: MatRef<'_, f64>,
    x: &[f64],
) -> Result<()> {
    compensated_gemv_checked::<true>(beta, y, alpha, a, x)
}

#[cfg(test)]
mod tests {
    use linearspan_core::{Error, Mat, MatRef, norm::scale_by_pow2_exp};

    use super::{compensated_gemv_into, compensated_gemv_t_into};
    use crate::compensated_dot;

    fn bits_vec(xs: &[f64]) -> Vec<u64> {
        xs.iter().map(|x| x.to_bits()).collect()
    }

    #[test]
    fn issue_20_row_and_beta_y_cancellation_and_super_max_recovery() {
        // 1. Worked case from #20: `[1e20, 1.0, -1e20] · [1.0, 1.0, 1.0] == 1.0` across layouts.
        let a_rm = Mat::from_row_major_slice(
            &[
                1e20, 1.0, -1e20, //
                0.0, 1e20, 3.5, //
            ],
            2,
            3,
        )
        .unwrap();
        let a_cm = Mat::from_fn(2, 3, |i, j| a_rm[(i, j)]);
        for a in [a_rm.as_ref(), a_cm.as_ref()] {
            // Row 0 cancels within `A x`; Row 1 cancels `alpha * (A x)_1` against `beta * y_1`!
            let mut y = [999.0, 1e20];
            compensated_gemv_into(-1.0, &mut y, 1.0, a, &[1.0, 1.0, 1.0]).unwrap();
            assert_eq!(y[0], 1.0 - 999.0);
            assert_eq!(y[1], 3.5);

            // `beta == 0.0` ignores pre-existing `NaN` / `±Inf` in `y`.
            let mut y_dirty = [f64::NAN, f64::INFINITY];
            compensated_gemv_into(0.0, &mut y_dirty, 1.0, a, &[1.0, 1.0, 1.0]).unwrap();
            assert_eq!(y_dirty[0], 1.0);
            assert_eq!(y_dirty[1], 1e20 + 3.5);
        }

        // Transposed `compensated_gemv_t_into` on `A^T` produces bitwise-identical outputs.
        let at_cm = Mat::from_fn(3, 2, |i, j| a_rm[(j, i)]);
        let at_rm = at_cm.to_row_major();
        for at in [at_cm.as_ref(), at_rm.as_ref()] {
            let mut y = [999.0, 1e20];
            compensated_gemv_t_into(-1.0, &mut y, 1.0, at, &[1.0, 1.0, 1.0]).unwrap();
            assert_eq!(y, [1.0 - 999.0, 3.5]);
        }

        // 2. Non-power-of-two `alpha` (`0.3` and `3.0`) + `Dot2` low-limb product recovery:
        // `3.0 * ((1 + 2^-27)^2 - (1 + 2^-26)) == 3.0 * 2^-54`.
        let d = scale_by_pow2_exp(1.0, -27);
        let two_d = scale_by_pow2_exp(1.0, -26);
        let a_low = Mat::from_row_major_slice(&[1.0 + d, -1.0, -two_d], 1, 3).unwrap();
        let mut y_low = [0.0];
        compensated_gemv_into(0.0, &mut y_low, 3.0, a_low.as_ref(), &[1.0 + d, 1.0, 1.0]).unwrap();
        assert_eq!(y_low[0], 3.0 * scale_by_pow2_exp(1.0, -54));

        // 3. Super-`f64::MAX` cancelling overflow (`2 * MAX + 7.0 - 2 * MAX == 7.0`) and
        // `alpha * (A x) + beta * y` super-`MAX` cancellation (`2 * MAX - 2 * MAX + 5 == 5`).
        let a_max = Mat::from_row_major_slice(
            &[
                f64::MAX,
                3.5,
                -f64::MAX, //
                f64::MAX,
                2.5,
                0.0,
            ],
            2,
            3,
        )
        .unwrap();
        let mut y_max = [0.0, f64::MAX];
        compensated_gemv_into(-2.0, &mut y_max, 2.0, a_max.as_ref(), &[1.0, 1.0, 1.0]).unwrap();
        assert_eq!(y_max, [7.0, 5.0]);

        // 4. Intermediate `A * x` underflow rescued by large `alpha` (`2^1000 * 2^-550 * 2^-549
        // + 2^1000 * 2^-1000 * 2^-99 == 2^-98`, where naive `A * x` flushes both terms to `0.0`).
        let a_tiny = Mat::from_row_major_slice(
            &[scale_by_pow2_exp(1.0, -550), scale_by_pow2_exp(1.0, -1000)],
            1,
            2,
        )
        .unwrap();
        let x_tiny = [scale_by_pow2_exp(1.0, -549), scale_by_pow2_exp(1.0, -99)];
        let mut y_tiny = [0.0];
        compensated_gemv_into(
            0.0,
            &mut y_tiny,
            scale_by_pow2_exp(1.0, 1000),
            a_tiny.as_ref(),
            &x_tiny,
        )
        .unwrap();
        assert_eq!(y_tiny[0], scale_by_pow2_exp(1.0, -98));
    }

    #[test]
    fn bitwise_layout_parity_with_compensated_dot_and_empty_shapes() {
        for (m, n) in [
            (0_usize, 0_usize),
            (0, 4),
            (3, 0),
            (1, 1),
            (7, 19),
            (13, 33),
        ] {
            let a_cm = Mat::from_fn(m, n, |i, j| {
                (((i * 7 + j * 11 + 3) as f64) * 0.47).sin() * 10.0 - 0.125 * (j as f64)
            });
            let a_rm = a_cm.to_row_major();
            let mut pad_buf = vec![f64::NAN; (2 * m + 3) * (2 * n + 3)];
            for j in 0..n {
                for i in 0..m {
                    pad_buf[(1 + 2 * i) * (2 * n + 3) + (1 + 2 * j)] = a_cm[(i, j)];
                }
            }
            let a_st =
                MatRef::from_strided_slice(&pad_buf[(2 * n + 4)..], m, n, 2 * (2 * n + 3), 2)
                    .unwrap();

            let x: Vec<f64> = (0..n).map(|j| ((j * 5 + 1) as f64 * 0.31).cos()).collect();
            let xt: Vec<f64> = (0..m).map(|i| ((i * 3 + 2) as f64 * 0.59).sin()).collect();

            // At `alpha = 1.0, beta = 0.0`, every row matches `compensated_dot` bit-for-bit!
            let mut y_cm = vec![-1.0_f64; m];
            let mut y_rm = vec![-1.0_f64; m];
            let mut y_st = vec![-1.0_f64; m];
            compensated_gemv_into(0.0, &mut y_cm, 1.0, a_cm.as_ref(), &x).unwrap();
            compensated_gemv_into(0.0, &mut y_rm, 1.0, a_rm.as_ref(), &x).unwrap();
            compensated_gemv_into(0.0, &mut y_st, 1.0, a_st, &x).unwrap();
            assert_eq!(bits_vec(&y_cm), bits_vec(&y_rm));
            assert_eq!(bits_vec(&y_cm), bits_vec(&y_st));

            for (i, &got) in y_cm.iter().enumerate() {
                let row: Vec<f64> = (0..n).map(|j| a_cm[(i, j)]).collect();
                let want = compensated_dot(&row, &x).unwrap();
                assert_eq!(got.to_bits(), want.to_bits());
            }

            // Transposed parity across layouts.
            let mut yt_cm = vec![2.5_f64; n];
            let mut yt_rm = vec![2.5_f64; n];
            let mut yt_st = vec![2.5_f64; n];
            compensated_gemv_t_into(-0.75, &mut yt_cm, 1.3, a_cm.as_ref(), &xt).unwrap();
            compensated_gemv_t_into(-0.75, &mut yt_rm, 1.3, a_rm.as_ref(), &xt).unwrap();
            compensated_gemv_t_into(-0.75, &mut yt_st, 1.3, a_st, &xt).unwrap();
            assert_eq!(bits_vec(&yt_cm), bits_vec(&yt_rm));
            assert_eq!(bits_vec(&yt_cm), bits_vec(&yt_st));
        }
    }

    #[test]
    fn fail_closed_nan_times_zero_dimensions_and_atomic_overflow_underflow() {
        let mut y = [12.0, -34.0];
        let y_before = bits_vec(&y);

        // `NaN * 0.0` in `a` or `x` MUST fail closed with `NonFiniteInput` (unlike uncompensated
        // `gemv_into`), reporting canonical column-major index on `a` for both normal & transposed!
        let mut a_nan = Mat::from_row_major_slice(&[1.0, 2.0, f64::NAN, 4.0], 2, 2).unwrap();
        // `(1, 0)` has canonical column-major index `0 * 2 + 1 = 1`.
        assert_eq!(
            compensated_gemv_into(1.0, &mut y, 1.0, a_nan.as_ref(), &[0.0, 1.0]),
            Err(Error::NonFiniteInput {
                name: "a".to_owned(),
                index: 1,
            })
        );
        assert_eq!(
            compensated_gemv_t_into(1.0, &mut y, 1.0, a_nan.as_ref(), &[1.0, 0.0]),
            Err(Error::NonFiniteInput {
                name: "a".to_owned(),
                index: 1,
            })
        );
        assert_eq!(bits_vec(&y), y_before);

        a_nan[(1, 0)] = 0.0;
        assert_eq!(
            compensated_gemv_into(1.0, &mut y, 1.0, a_nan.as_ref(), &[f64::NAN, 1.0]),
            Err(Error::NonFiniteInput {
                name: "x".to_owned(),
                index: 0,
            })
        );
        assert_eq!(bits_vec(&y), y_before);

        // Non-finite `y` rejected when `beta != 0.0`, ignored when `beta == 0.0`.
        let clean = Mat::from_row_major_slice(&[1.0, 2.0, 3.0, 4.0], 2, 2).unwrap();
        let mut y_nan = [1.0, f64::NAN];
        assert_eq!(
            compensated_gemv_into(1.0, &mut y_nan, 1.0, clean.as_ref(), &[1.0, 1.0]),
            Err(Error::NonFiniteInput {
                name: "y".to_owned(),
                index: 1,
            })
        );

        // Late-row overflow (`row 0` fits, `row 1` overflows `MAX * 2`) preserves `y` atomically!
        let a_ovf = Mat::from_row_major_slice(&[1.0, 2.0, f64::MAX, 0.0], 2, 2).unwrap();
        assert!(matches!(
            compensated_gemv_into(1.0, &mut y, 1.0, a_ovf.as_ref(), &[2.0, 1.0]),
            Err(Error::NumericalInstability { .. })
        ));
        assert_eq!(bits_vec(&y), y_before);

        // Late-row nonzero subnormal underflow (`row 0` fits, `row 1` has `2^-1074 * 0.5 -> 0`)
        // preserves `y` atomically!
        let u = f64::from_bits(1);
        let a_udf = Mat::from_row_major_slice(&[1.0, 2.0, u, 0.0], 2, 2).unwrap();
        assert!(matches!(
            compensated_gemv_into(0.0, &mut y, 1.0, a_udf.as_ref(), &[0.5, 0.0]),
            Err(Error::NumericalInstability { .. })
        ));
        assert_eq!(bits_vec(&y), y_before);

        // Dimension mismatches leave `y` untouched.
        assert!(matches!(
            compensated_gemv_into(1.0, &mut y, 1.0, clean.as_ref(), &[1.0]),
            Err(Error::DimensionMismatch { .. })
        ));
        assert!(matches!(
            compensated_gemv_t_into(1.0, &mut y, 1.0, clean.as_ref(), &[1.0, 2.0, 3.0]),
            Err(Error::DimensionMismatch { .. })
        ));
        assert_eq!(bits_vec(&y), y_before);
    }
}
