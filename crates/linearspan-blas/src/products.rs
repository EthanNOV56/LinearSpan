//! Range checks and rare exact reductions shared by quadratic and Gram forms.

use linearspan_core::{
    Error, MatMut, MatRef, Result, exact::sum_triple_products, validate_finite_slice_named,
};

// Each nonzero factor has at most 52 fraction bits. The lowest possible
// product bit is at -3*(280+52) = -996 and even 2^64 terms sum below
// 2^(3*280+64) = 2^904. Normal-range products need no exponent splitting.
pub(crate) const FIRST: u64 = (1023 - 280) << 52;
pub(crate) const END: u64 = (1023 + 280) << 52;
pub(crate) const GRADUAL_EXP_LIMIT: u32 = 1023 + 280;

#[inline]
pub(crate) fn ordinary(v: f64) -> bool {
    let bits = v.to_bits() & (u64::MAX >> 1);
    (bits == 0) | (bits.wrapping_sub(FIRST) < END - FIRST)
}

/// Upper-only magnitude bound (`|v| < 2^280`, `biased_exp < 1303`) certifying that
/// finite operands (including `0.0`, subnormals, and `1e-200`) cannot overflow in
/// triple-product GEMV (`|beta * y_i + alpha * sum A_{ij} x_j| < 2^905 << f64::MAX`)
/// while permitting IEEE-754 gradual underflow in a single SIMD pass.
#[inline]
pub(crate) const fn bounded_gradual(v: f64) -> bool {
    (v.to_bits() & (u64::MAX >> 1)) < END
}

#[inline]
pub(crate) fn slice_bounded_gradual(data: &[f64]) -> bool {
    crate::simd::try_slice_exp_lt_avx2(data, GRADUAL_EXP_LIMIT)
        .unwrap_or_else(|| data.iter().fold(true, |ok, &x| ok & bounded_gradual(x)))
}

pub(crate) fn bounded_gradual_slice(name: &str, data: &[f64]) -> Result<bool> {
    let bounded = slice_bounded_gradual(data);
    if !bounded {
        validate_finite_slice_named(name, data)?;
    }
    Ok(bounded)
}

/// Fast SIMD-backed upper-only scan for contiguous or unit-strided matrices.
pub(crate) fn matrix_bounded_gradual_fast(a: MatRef<'_, f64>) -> bool {
    if a.is_empty() {
        return true;
    }
    if let Some(flat) = a
        .try_as_col_major_slice()
        .or_else(|| a.try_as_row_major_slice())
    {
        return slice_bounded_gradual(flat);
    }
    if let Some((data, stride)) = a.try_strided_col_major() {
        return (0..a.ncols())
            .all(|j| slice_bounded_gradual(&data[j * stride..j * stride + a.nrows()]));
    }
    if let Some((data, stride)) = a.try_strided_row_major() {
        return (0..a.nrows())
            .all(|i| slice_bounded_gradual(&data[i * stride..i * stride + a.ncols()]));
    }
    false
}

/// Scan all live entries of `a` for `|v| < 2^280`, validating finiteness in canonical
/// column-major order before any write when an out-of-range or non-finite entry exists.
pub(crate) fn bounded_gradual_matrix(name: &str, a: MatRef<'_, f64>) -> Result<bool> {
    if matrix_bounded_gradual_fast(a) {
        return Ok(true);
    }
    let mut bounded = true;
    for j in 0..a.ncols() {
        for i in 0..a.nrows() {
            let x = a[(i, j)];
            if !x.is_finite() {
                return Err(Error::NonFiniteInput {
                    name: name.to_owned(),
                    index: j * a.nrows() + i,
                });
            }
            bounded &= bounded_gradual(x);
        }
    }
    Ok(bounded)
}

pub(crate) fn ordinary_slice(name: &str, data: &[f64]) -> Result<bool> {
    let ordinary = crate::simd::try_ordinary_slice(data)
        .unwrap_or_else(|| data.iter().fold(true, |ok, &x| ok & ordinary(x)));
    if !ordinary {
        validate_finite_slice_named(name, data)?;
    }
    Ok(ordinary)
}

/// Scan only live entries, validating the whole input before any write.
pub(crate) fn ordinary_matrix(name: &str, a: MatRef<'_, f64>, lower: bool) -> Result<bool> {
    if a.is_empty() || crate::simd::scan_fast_path::<true>(a, lower) {
        return Ok(true);
    }
    let mut normal = true;
    for j in 0..a.ncols() {
        let first = if lower { j } else { 0 };
        for i in first..a.nrows() {
            let x = a[(i, j)];
            if !x.is_finite() {
                return Err(Error::NonFiniteInput {
                    name: name.to_owned(),
                    index: j * a.nrows() + i,
                });
            }
            normal &= ordinary(x);
        }
    }
    Ok(normal)
}

/// Signed weights require exact cancellation even when an individual
/// term exceeds f64::MAX. Each output dot uses fixed-size stack storage.
pub(crate) fn exact_gram(
    mut out: MatMut<'_, f64>,
    x: MatRef<'_, f64>,
    weights: Option<&[f64]>,
) -> Result<()> {
    for j in 0..x.ncols() {
        for i in j..x.ncols() {
            let value = sum_triple_products(
                (0..x.nrows()).map(|r| [x[(r, i)], x[(r, j)], weights.map_or(1.0, |w| w[r])]),
            )?;
            out[(i, j)] = value;
            out[(j, i)] = value;
        }
    }
    Ok(())
}

pub(crate) fn exact_quadratic(v: &[f64], m: MatRef<'_, f64>) -> Result<f64> {
    // Symmetric off-diagonals occur twice. Doubling an operand first could overflow.
    sum_triple_products(
        (0..v.len()).flat_map(|j| (0..v.len()).map(move |i| [v[i], m[(i.max(j), i.min(j))], v[j]])),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{gram_xtwx_into, gram_xtx_into, quad_form};
    use linearspan_core::{Mat, Par, Workspace, norm::scale_by_pow2_exp};

    fn pow2(e: i32) -> f64 {
        scale_by_pow2_exp(1.0, e)
    }

    #[test]
    fn range_scan_checks_magnitudes_tails_and_active_entries_only() {
        for (bits, expected) in [
            (0, Ok(true)),
            (1, Ok(false)),
            (FIRST - 1, Ok(false)),
            (FIRST, Ok(true)),
            (END - 1, Ok(true)),
            (END, Ok(false)),
            (f64::MAX.to_bits(), Ok(false)),
            (f64::INFINITY.to_bits(), Err(())),
            (f64::NAN.to_bits(), Err(())),
        ] {
            for sign in [0, 1 << 63] {
                let v = f64::from_bits(bits | sign);
                assert_eq!(ordinary_slice("v", &[1.0, v]).map_err(|_| ()), expected);
                for &(r, c) in &[(6, 2), (8, 8)] {
                    let mut data = [f64::NAN; 100];
                    for j in 0..9 {
                        for i in j..9 {
                            data[1 + j * 11 + i] = if (i, j) == (r, c) { v } else { 1.0 };
                        }
                    }
                    let a = MatRef::from_strided_slice(&data[1..], 9, 9, 1, 11).unwrap();
                    let b = a.to_owned_mat().to_row_major();
                    for view in [a, b.as_ref()] {
                        assert_eq!(
                            ordinary_matrix("m", view, true),
                            expected.map_err(|()| {
                                Error::NonFiniteInput {
                                    name: "m".into(),
                                    index: 9 * c + r,
                                }
                            })
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn quadratic_cancels_beyond_binary64_and_keeps_the_last_subnormal() {
        for (x, y) in [(-600, 800), (600, -800)] {
            let a = Mat::from_fn(1, 1, |_, _| pow2(y));
            assert_eq!(quad_form(&[pow2(x)], a.as_ref()), Ok(pow2(2 * x + y)));
        }
        let u = f64::from_bits(1);
        let v = [f64::MAX, f64::MAX, pow2(-512)];
        let mut d = [f64::NAN; 24];
        for (i, value) in [
            (0, f64::MAX),
            (2, 0.0),
            (4, 0.0),
            (11, -f64::MAX),
            (13, 0.0),
            (22, pow2(-50)),
        ] {
            d[i] = value;
        }
        let a = MatRef::from_strided_slice(&d, 3, 3, 2, 9).unwrap();
        assert_eq!(quad_form(&v, a), Ok(u));
        assert_eq!(quad_form(&[f64::MAX, f64::MAX, 0.0], a), Ok(0.0));
        let b = Mat::from_fn(2, 2, |i, j| if i > j { f64::MAX } else { 0.0 });
        assert_eq!(quad_form(&[1.0, 0.5], b.as_ref()), Ok(f64::MAX));
        let mut bad = d;
        bad[4] = f64::INFINITY;
        bad[11] = f64::NAN;
        let a = MatRef::from_strided_slice(&bad, 3, 3, 2, 9).unwrap();
        assert_eq!(
            quad_form(&v, a),
            Err(Error::NonFiniteInput {
                name: "m".into(),
                index: 2
            })
        );
        assert_eq!(
            quad_form(&[f64::MAX, 0.0, f64::NAN], a),
            Err(Error::NonFiniteInput {
                name: "v".into(),
                index: 2
            })
        );
    }

    #[test]
    fn weighted_gram_keeps_small_cross_terms_in_both_column_orders() {
        let mut ws = Workspace::new();
        let shapes = if cfg!(miri) {
            &[(3, 2)][..]
        } else {
            &[(3, 2), (1023, 4), (1024, 8), (1025, 20)]
        };
        for &(n, p) in shapes {
            let mut w = vec![0.0; n];
            w[0] = 1.0;
            w[n - 1] = pow2(-800);
            for rev in [false, true] {
                let col = |j: usize| (j % 2) ^ usize::from(rev);
                let x = Mat::from_fn(n, p, |i, j| {
                    if i == 0 {
                        if col(j) == 0 { 1.0 } else { 0.0 }
                    } else if i == n - 1 {
                        pow2(if col(j) == 0 { -300 } else { 600 })
                    } else {
                        0.0
                    }
                });
                let mut out = Mat::from_fn(p, p, |_, _| f64::NAN);
                for view in [x.as_ref(), x.to_row_major().as_ref()] {
                    gram_xtwx_into(out.as_mut(), view, &w, Par::Seq, &mut ws).unwrap();
                    for i in 0..p {
                        for j in 0..p {
                            let want = [1.0, pow2(-500), pow2(400)][col(i) + col(j)];
                            assert_eq!(out[(i, j)].to_bits(), want.to_bits());
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn signed_gram_checks_inputs_before_writing_and_rejects_unrepresentable_entries() {
        let mut ws = Workspace::new();
        let mut out = Mat::from_fn(2, 2, |_, _| 99.0);
        let mut x = Mat::from_fn(3, 2, |i, j| if i < 2 { f64::MAX } else { (j + 1) as f64 });
        let w = [f64::MAX, -f64::MAX, 1.0];
        x[(2, 1)] = f64::NAN;
        assert_eq!(
            gram_xtwx_into(out.as_mut(), x.as_ref(), &w, Par::Seq, &mut ws),
            Err(Error::NonFiniteInput {
                name: "x".into(),
                index: 5
            })
        );
        assert!(out.as_ref().as_storage_slice().iter().all(|&x| x == 99.0));
        x[(2, 1)] = 2.0;
        gram_xtwx_into(out.as_mut(), x.as_ref(), &w, Par::Seq, &mut ws).unwrap();
        assert_eq!(out.as_ref().as_storage_slice(), &[1.0, 2.0, 2.0, 4.0]);
        for v in [f64::MAX, f64::from_bits(1)] {
            let a = Mat::from_fn(1, 1, |_, _| v);
            let mut c = Mat::zeros(1, 1);
            assert!(matches!(
                gram_xtx_into(c.as_mut(), a.as_ref(), Par::Seq, &mut ws),
                Err(Error::NumericalInstability { .. })
            ));
            assert!(matches!(
                quad_form(&[v], a.as_ref()),
                Err(Error::NumericalInstability { .. })
            ));
        }
    }

    #[test]
    fn gradual_range_scan_accepts_subnormals_and_rejects_large_or_non_finite() {
        for (bits, expected) in [
            (0, Ok(true)),
            (1, Ok(true)),
            (FIRST - 1, Ok(true)),
            (FIRST, Ok(true)),
            (END - 1, Ok(true)),
            (END, Ok(false)),
            (f64::MAX.to_bits(), Ok(false)),
            (f64::INFINITY.to_bits(), Err(())),
            (f64::NAN.to_bits(), Err(())),
        ] {
            for sign in [0, 1 << 63] {
                let v = f64::from_bits(bits | sign);
                let mut slice = [1.0; 24];
                slice[19] = v;
                assert_eq!(bounded_gradual_slice("v", &slice).map_err(|_| ()), expected);
                let mut m = Mat::from_fn(4, 5, |_, _| 1e-200);
                m[(2, 3)] = v;
                for view in [m.as_ref(), m.to_row_major().as_ref()] {
                    assert_eq!(
                        bounded_gradual_matrix("m", view),
                        expected.map_err(|()| Error::NonFiniteInput {
                            name: "m".into(),
                            index: 3 * 4 + 2,
                        })
                    );
                }
            }
        }
    }
}
