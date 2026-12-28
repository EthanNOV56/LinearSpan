//! Checked SIMD-accelerated multi-lane double-double error-free transformation (EFT) accumulators.
//!
//! Provides zero-allocation, `0`-ULP cross-ISA identical lane-wise double-double accumulation
//! (`dd_add_lanes_in_place`) and fused value-plus-square double-double accumulation
//! (`dd_add_sq_lanes_in_place`) for streaming sufficient statistics and residual tracking.

use linearspan_core::{Error, Result, two_sum, validate_finite_slice_named};

/// Biased exponent ceiling `2044` (`|v| < 2^1021`), guaranteeing zero intermediate overflow across
/// both `two_sum(sum_hi[i], x[i])` and `two_sum(s, sum_lo[i] + e)`.
const DD_ADD_SAFE_EXP: u32 = 2044;

/// Biased exponent ceiling `1533` (`|x| < 2^510`), guaranteeing `x^2 < 2^1020` and zero
/// intermediate overflow across `two_sqr(x[i])` and double-double square accumulation.
const DD_SQ_X_SAFE_EXP: u32 = 1533;

#[cold]
#[inline(never)]
fn err_dim_mismatch(context: &'static str, expected: usize, actual: usize) -> Error {
    Error::DimensionMismatch {
        context: context.to_owned(),
        expected,
        actual,
    }
}

#[cold]
#[inline(never)]
fn err_instability(detail: &'static str) -> Error {
    Error::NumericalInstability {
        detail: detail.to_owned(),
    }
}

#[inline(always)]
fn check_len(expected: usize, actual: usize, context: &'static str) -> Result<()> {
    if expected != actual {
        return Err(err_dim_mismatch(context, expected, actual));
    }
    Ok(())
}

#[inline(always)]
fn slice_exp_lt(s: &[f64], exp_limit: u32) -> bool {
    crate::simd::try_slice_exp_lt_avx2(s, exp_limit).unwrap_or_else(|| {
        let lim = u64::from(exp_limit) << 52;
        s.iter().fold(true, |acc, &v| {
            acc & ((v.to_bits() & (u64::MAX >> 1)) < lim)
        })
    })
}

#[inline(always)]
fn slices_exp_lt2(a: &[f64], ea: u32, b: &[f64], eb: u32) -> bool {
    crate::simd::try_slices_exp_lt2_avx2(a, ea, b, eb).unwrap_or_else(|| {
        let la = u64::from(ea) << 52;
        let lb = u64::from(eb) << 52;
        a.iter().zip(b).fold(true, |acc, (&u, &v)| {
            acc & ((u.to_bits() & (u64::MAX >> 1)) < la) & ((v.to_bits() & (u64::MAX >> 1)) < lb)
        })
    })
}

/// Knuth `TwoSum` with exact power-of-two (`0.25` / `4.0`) rescue for top-binade inputs where
/// `s = a + b` is finite but `s - a` overflows `f64::MAX` by at most 1 ULP.
#[inline(always)]
fn safe_two_sum(a: f64, b: f64) -> Option<(f64, f64)> {
    let (s, e) = two_sum(a, b);
    if !s.is_finite() {
        return None;
    }
    if e.is_finite() {
        return Some((s, e));
    }
    let (qs, qe) = two_sum(a * 0.25, b * 0.25);
    let rs = qs * 4.0;
    let re = qe * 4.0;
    (rs.is_finite() && re.is_finite()).then_some((rs, re))
}

#[inline(always)]
fn dd_add_lane_checked(hi: f64, lo: f64, x: f64) -> Option<(f64, f64)> {
    let (s, e) = safe_two_sum(hi, x)?;
    let lo_e = lo + e;
    if !lo_e.is_finite() {
        return None;
    }
    safe_two_sum(s, lo_e)
}

#[inline(always)]
fn dd_add_sq_lane_checked(
    hi: f64,
    lo: f64,
    sq_hi: f64,
    sq_lo: f64,
    x: f64,
) -> Option<((f64, f64), (f64, f64))> {
    let sum = dd_add_lane_checked(hi, lo, x)?;
    let p_hi = x * x;
    if !p_hi.is_finite() {
        return None;
    }
    let p_lo = x.mul_add(x, -p_hi);
    if !p_lo.is_finite() {
        return None;
    }
    let (qs, qe) = safe_two_sum(sq_hi, p_hi)?;
    let q_lo_sum = (qe + p_lo) + sq_lo;
    if !q_lo_sum.is_finite() {
        return None;
    }
    let sq = safe_two_sum(qs, q_lo_sum)?;
    Some((sum, sq))
}

#[inline]
fn dd_add_lanes_scalar(sum_hi: &mut [f64], sum_lo: &mut [f64], x: &[f64]) {
    crate::blas1::with_fma(
        #[inline(always)]
        || {
            for ((hi, lo), &xi) in sum_hi.iter_mut().zip(sum_lo.iter_mut()).zip(x.iter()) {
                let (s, e) = two_sum(*hi, xi);
                (*hi, *lo) = two_sum(s, *lo + e);
            }
        },
    );
}

#[inline]
fn dd_add_sq_lanes_scalar(
    sum_hi: &mut [f64],
    sum_lo: &mut [f64],
    sq_hi: &mut [f64],
    sq_lo: &mut [f64],
    x: &[f64],
) {
    crate::blas1::with_fma(
        #[inline(always)]
        || {
            for ((((hi, lo), qhi), qlo), &xi) in sum_hi
                .iter_mut()
                .zip(sum_lo.iter_mut())
                .zip(sq_hi.iter_mut())
                .zip(sq_lo.iter_mut())
                .zip(x.iter())
            {
                let (s, e) = two_sum(*hi, xi);
                (*hi, *lo) = two_sum(s, *lo + e);

                let p_hi = xi * xi;
                let p_lo = xi.mul_add(xi, -p_hi);
                let (qs, qe) = two_sum(*qhi, p_hi);
                (*qhi, *qlo) = two_sum(qs, (qe + p_lo) + *qlo);
            }
        },
    );
}

#[cold]
#[inline(never)]
fn dd_add_lanes_slow(sum_hi: &mut [f64], sum_lo: &mut [f64], x: &[f64]) -> Result<()> {
    validate_finite_slice_named("sum_hi", sum_hi)?;
    validate_finite_slice_named("sum_lo", sum_lo)?;
    validate_finite_slice_named("x", x)?;
    let ok = crate::blas1::with_fma(
        #[inline(always)]
        || {
            for ((&hi, &lo), &xi) in sum_hi.iter().zip(sum_lo.iter()).zip(x.iter()) {
                if dd_add_lane_checked(hi, lo, xi).is_none() {
                    return false;
                }
            }
            for ((hi, lo), &xi) in sum_hi.iter_mut().zip(sum_lo.iter_mut()).zip(x.iter()) {
                if let Some((nh, nl)) = dd_add_lane_checked(*hi, *lo, xi) {
                    *hi = nh;
                    *lo = nl;
                }
            }
            true
        },
    );
    if !ok {
        return Err(err_instability("dd_add_lanes_in_place entry overflows f64"));
    }
    Ok(())
}

#[cold]
#[inline(never)]
fn dd_add_sq_lanes_slow(
    sum_hi: &mut [f64],
    sum_lo: &mut [f64],
    sq_hi: &mut [f64],
    sq_lo: &mut [f64],
    x: &[f64],
) -> Result<()> {
    validate_finite_slice_named("sum_hi", sum_hi)?;
    validate_finite_slice_named("sum_lo", sum_lo)?;
    validate_finite_slice_named("sq_hi", sq_hi)?;
    validate_finite_slice_named("sq_lo", sq_lo)?;
    validate_finite_slice_named("x", x)?;
    let ok = crate::blas1::with_fma(
        #[inline(always)]
        || {
            for ((((&hi, &lo), &qhi), &qlo), &xi) in sum_hi
                .iter()
                .zip(sum_lo.iter())
                .zip(sq_hi.iter())
                .zip(sq_lo.iter())
                .zip(x.iter())
            {
                if dd_add_sq_lane_checked(hi, lo, qhi, qlo, xi).is_none() {
                    return false;
                }
            }
            for ((((hi, lo), qhi), qlo), &xi) in sum_hi
                .iter_mut()
                .zip(sum_lo.iter_mut())
                .zip(sq_hi.iter_mut())
                .zip(sq_lo.iter_mut())
                .zip(x.iter())
            {
                if let Some(((nh, nl), (nqh, nql))) =
                    dd_add_sq_lane_checked(*hi, *lo, *qhi, *qlo, xi)
                {
                    *hi = nh;
                    *lo = nl;
                    *qhi = nqh;
                    *qlo = nql;
                }
            }
            true
        },
    );
    if !ok {
        return Err(err_instability(
            "dd_add_sq_lanes_in_place entry overflows f64",
        ));
    }
    Ok(())
}

/// Accumulate `x[i]` into each independent double-double accumulator lane `(sum_hi[i], sum_lo[i])`
/// in place using Knuth's error-free `TwoSum` transformation.
///
/// Each lane updates via:
/// - `(s, e) = two_sum(sum_hi[i], x[i])`
/// - `(sum_hi[i], sum_lo[i]) = two_sum(s, sum_lo[i] + e)`
///
/// Guarantees `0`-ULP bitwise parity across scalar (`--no-default-features`), AVX2+FMA, AVX-512,
/// and AArch64 NEON backends, performs strictly `0` heap allocations, and fails atomically before
/// mutating any output element on dimension mismatch, non-finite input, or genuine overflow.
/// Top-binade inputs whose mathematical sum fits in `f64` are rescued via exact power-of-two
/// scaling (`0.25` / `4.0`).
///
/// # Examples
///
/// ```
/// use linearspan_blas::dd_add_lanes_in_place;
/// use linearspan_core::Error;
///
/// let mut hi = [1e16, -1e16];
/// let mut lo = [0.0, 0.0];
/// dd_add_lanes_in_place(&mut hi, &mut lo, &[1.0, 2.0])?;
/// dd_add_lanes_in_place(&mut hi, &mut lo, &[-1e16, 1e16])?;
/// assert_eq!(hi[0] + lo[0], 1.0);
/// assert_eq!(hi[1] + lo[1], 2.0);
/// # Ok::<(), Error>(())
/// ```
///
/// # Errors
///
/// Returns [`Error::DimensionMismatch`] if `sum_hi.len() != x.len()` or `sum_lo.len() != x.len()`,
/// [`Error::NonFiniteInput`] at the earliest non-finite entry in `sum_hi`, `sum_lo`, then `x`,
/// or [`Error::NumericalInstability`] if any lane overflows `f64::MAX`.
#[inline]
pub fn dd_add_lanes_in_place(sum_hi: &mut [f64], sum_lo: &mut [f64], x: &[f64]) -> Result<()> {
    let n = x.len();
    check_len(n, sum_hi.len(), "dd_add_lanes_in_place sum_hi length")?;
    check_len(n, sum_lo.len(), "dd_add_lanes_in_place sum_lo length")?;
    if n == 0 {
        return Ok(());
    }
    if let Some(ok) =
        crate::simd::try_checked_dd_add_lanes_avx512(sum_hi, sum_lo, x, DD_ADD_SAFE_EXP)
    {
        return if ok {
            Ok(())
        } else {
            dd_add_lanes_slow(sum_hi, sum_lo, x)
        };
    }
    let fast_ok = slices_exp_lt2(sum_hi, DD_ADD_SAFE_EXP, sum_lo, DD_ADD_SAFE_EXP)
        && slice_exp_lt(x, DD_ADD_SAFE_EXP);
    if !fast_ok {
        return dd_add_lanes_slow(sum_hi, sum_lo, x);
    }
    if crate::simd::try_dd_add_lanes_simd(sum_hi, sum_lo, x) {
        return Ok(());
    }
    dd_add_lanes_scalar(sum_hi, sum_lo, x);
    Ok(())
}

/// Simultaneously accumulate `x[i]` into `(sum_hi[i], sum_lo[i])` and `x[i]^2` into
/// `(sq_hi[i], sq_lo[i])` across independent double-double lanes in a single pass over `x`.
///
/// Each lane updates via:
/// - `(s, e) = two_sum(sum_hi[i], x[i])`; `(sum_hi[i], sum_lo[i]) = two_sum(s, sum_lo[i] + e)`
/// - `(p_hi, p_lo) = (x[i] * x[i], x[i].mul_add(x[i], -p_hi))`
/// - `(qs, qe) = two_sum(sq_hi[i], p_hi)`; `(sq_hi[i], sq_lo[i]) = two_sum(qs, (qe + p_lo) + sq_lo[i])`
///
/// Guarantees `0`-ULP bitwise parity across scalar (`--no-default-features`), AVX2+FMA, AVX-512,
/// and AArch64 NEON backends, performs strictly `0` heap allocations, and fails atomically before
/// mutating any output element on dimension mismatch, non-finite input, or genuine overflow.
///
/// # Examples
///
/// ```
/// use linearspan_blas::dd_add_sq_lanes_in_place;
/// use linearspan_core::Error;
///
/// let mut sum_hi = [0.0; 2];
/// let mut sum_lo = [0.0; 2];
/// let mut sq_hi = [0.0; 2];
/// let mut sq_lo = [0.0; 2];
/// dd_add_sq_lanes_in_place(&mut sum_hi, &mut sum_lo, &mut sq_hi, &mut sq_lo, &[3.0, -4.0])?;
/// dd_add_sq_lanes_in_place(&mut sum_hi, &mut sum_lo, &mut sq_hi, &mut sq_lo, &[-3.0, 4.0])?;
/// assert_eq!(sum_hi[0] + sum_lo[0], 0.0);
/// assert_eq!(sq_hi[0] + sq_lo[0], 18.0);
/// assert_eq!(sq_hi[1] + sq_lo[1], 32.0);
/// # Ok::<(), Error>(())
/// ```
///
/// # Errors
///
/// Returns [`Error::DimensionMismatch`] if any mutable slice length differs from `x.len()`,
/// [`Error::NonFiniteInput`] at the earliest non-finite entry in parameter order (`sum_hi`,
/// `sum_lo`, `sq_hi`, `sq_lo`, then `x`), or [`Error::NumericalInstability`] if any sum or
/// squared update overflows `f64::MAX`.
#[inline]
pub fn dd_add_sq_lanes_in_place(
    sum_hi: &mut [f64],
    sum_lo: &mut [f64],
    sq_hi: &mut [f64],
    sq_lo: &mut [f64],
    x: &[f64],
) -> Result<()> {
    let n = x.len();
    check_len(n, sum_hi.len(), "dd_add_sq_lanes_in_place sum_hi length")?;
    check_len(n, sum_lo.len(), "dd_add_sq_lanes_in_place sum_lo length")?;
    check_len(n, sq_hi.len(), "dd_add_sq_lanes_in_place sq_hi length")?;
    check_len(n, sq_lo.len(), "dd_add_sq_lanes_in_place sq_lo length")?;
    if n == 0 {
        return Ok(());
    }
    let fast_ok = slices_exp_lt2(sum_hi, DD_ADD_SAFE_EXP, sum_lo, DD_ADD_SAFE_EXP)
        && slices_exp_lt2(sq_hi, DD_ADD_SAFE_EXP, sq_lo, DD_ADD_SAFE_EXP)
        && slice_exp_lt(x, DD_SQ_X_SAFE_EXP);
    if !fast_ok {
        return dd_add_sq_lanes_slow(sum_hi, sum_lo, sq_hi, sq_lo, x);
    }
    if crate::simd::try_dd_add_sq_lanes_simd(sum_hi, sum_lo, sq_hi, sq_lo, x) {
        return Ok(());
    }
    dd_add_sq_lanes_scalar(sum_hi, sum_lo, sq_hi, sq_lo, x);
    Ok(())
}

#[cfg(test)]
mod tests {
    use linearspan_core::Error;

    use super::{
        dd_add_lanes_in_place, dd_add_lanes_scalar, dd_add_sq_lanes_in_place,
        dd_add_sq_lanes_scalar,
    };

    #[test]
    fn dd_add_and_sq_lanes_match_scalar_oracle_zero_ulp_across_lengths_and_offsets() {
        let lens: &[usize] = if cfg!(miri) {
            &[0, 1, 3, 4, 7, 8, 16, 17, 128, 129]
        } else {
            &[
                0, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 127, 128, 129, 257,
            ]
        };
        let offsets: &[usize] = if cfg!(miri) {
            &[0, 1, 3, 7]
        } else {
            &[0, 1, 2, 3, 4, 5, 6, 7]
        };
        let max_n = *lens.last().unwrap();
        let make_val = |i: usize, salt: usize| match (i + salt) % 17 {
            0 => 0.0,
            1 => -0.0,
            2 => f64::from_bits(1),
            3 => -f64::from_bits(1),
            4 => 1e16,
            5 => -1e16,
            6 => 1e-16,
            7 => 2.0_f64.powi(-400),
            8 => 2.0_f64.powi(200),
            _ => (((i * 19 + salt * 7) % 101) as f64) * 0.375 - 18.5,
        };

        let raw_hi: Vec<f64> = (0..max_n + 8).map(|i| make_val(i, 1)).collect();
        let raw_lo: Vec<f64> = (0..max_n + 8).map(|i| make_val(i, 3) * 1e-16).collect();
        let raw_qhi: Vec<f64> = (0..max_n + 8).map(|i| make_val(i, 5).abs()).collect();
        let raw_qlo: Vec<f64> = (0..max_n + 8).map(|i| make_val(i, 7) * 1e-16).collect();
        let raw_x: Vec<f64> = (0..max_n + 8).map(|i| make_val(i, 11)).collect();

        for &off in offsets {
            for &n in lens {
                let mut got_hi = raw_hi[off..off + n].to_vec();
                let mut got_lo = raw_lo[off..off + n].to_vec();
                let mut ref_hi = got_hi.clone();
                let mut ref_lo = got_lo.clone();
                let x = &raw_x[off..off + n];

                dd_add_lanes_in_place(&mut got_hi, &mut got_lo, x).unwrap();
                dd_add_lanes_scalar(&mut ref_hi, &mut ref_lo, x);
                for i in 0..n {
                    assert_eq!(
                        got_hi[i].to_bits(),
                        ref_hi[i].to_bits(),
                        "add hi off={off} n={n} i={i}"
                    );
                    assert_eq!(
                        got_lo[i].to_bits(),
                        ref_lo[i].to_bits(),
                        "add lo off={off} n={n} i={i}"
                    );
                }

                let mut got_hi2 = raw_hi[off..off + n].to_vec();
                let mut got_lo2 = raw_lo[off..off + n].to_vec();
                let mut got_qhi = raw_qhi[off..off + n].to_vec();
                let mut got_qlo = raw_qlo[off..off + n].to_vec();
                let mut ref_hi2 = got_hi2.clone();
                let mut ref_lo2 = got_lo2.clone();
                let mut ref_qhi = got_qhi.clone();
                let mut ref_qlo = got_qlo.clone();

                dd_add_sq_lanes_in_place(&mut got_hi2, &mut got_lo2, &mut got_qhi, &mut got_qlo, x)
                    .unwrap();
                dd_add_sq_lanes_scalar(&mut ref_hi2, &mut ref_lo2, &mut ref_qhi, &mut ref_qlo, x);
                for i in 0..n {
                    assert_eq!(
                        got_hi2[i].to_bits(),
                        ref_hi2[i].to_bits(),
                        "sq sum_hi off={off} n={n} i={i}"
                    );
                    assert_eq!(
                        got_lo2[i].to_bits(),
                        ref_lo2[i].to_bits(),
                        "sq sum_lo off={off} n={n} i={i}"
                    );
                    assert_eq!(
                        got_qhi[i].to_bits(),
                        ref_qhi[i].to_bits(),
                        "sq sq_hi off={off} n={n} i={i}"
                    );
                    assert_eq!(
                        got_qlo[i].to_bits(),
                        ref_qlo[i].to_bits(),
                        "sq sq_lo off={off} n={n} i={i}"
                    );
                }
            }
        }
    }

    #[test]
    fn dd_add_lanes_rescues_top_binade_and_rejects_errors_atomically() {
        // Top-binade rescue: `s = a + b = 1.5 * 2^1023` is finite, but raw `s - a` overflows
        // `f64::MAX`, producing `NaN` without exact 0.25 / 4.0 power-of-two rescaling.
        // Construct exact powers of two via IEEE-754 bits so Miri `f64::powi` fuzzing cannot
        // perturb the test's exact bit expectations.
        let pow2 = |k: i32| f64::from_bits(((1023 + k) as u64) << 52);
        let a_edge = -pow2(1022) + pow2(970);
        let mut hi = [a_edge, 1.0];
        let mut lo = [0.0, 0.0];
        dd_add_lanes_in_place(&mut hi, &mut lo, &[f64::MAX, 2.0]).unwrap();
        assert_eq!(hi[0], 1.5 * pow2(1023));
        assert_eq!(lo[0], -pow2(970));
        assert_eq!(hi[1], 3.0);
        assert_eq!(lo[1], 0.0);

        // True overflow leaves every lane untouched.
        let mut hi_ov = [1.0, f64::MAX];
        let mut lo_ov = [0.5, 0.0];
        assert!(matches!(
            dd_add_lanes_in_place(&mut hi_ov, &mut lo_ov, &[2.0, f64::MAX]),
            Err(Error::NumericalInstability { .. })
        ));
        assert_eq!(hi_ov, [1.0, f64::MAX]);
        assert_eq!(lo_ov, [0.5, 0.0]);

        // Square overflow leaves all four mutable buffers untouched.
        let mut shi = [1.0, 2.0];
        let mut slo = [0.0, 0.0];
        let mut qhi = [3.0, 4.0];
        let mut qlo = [0.0, 0.0];
        assert!(matches!(
            dd_add_sq_lanes_in_place(&mut shi, &mut slo, &mut qhi, &mut qlo, &[1.0, 1e200]),
            Err(Error::NumericalInstability { .. })
        ));
        assert_eq!(
            (shi, slo, qhi, qlo),
            ([1.0, 2.0], [0.0, 0.0], [3.0, 4.0], [0.0, 0.0])
        );

        // Non-finite input diagnostics follow parameter order and preserve outputs.
        let mut bad_lo = [0.0, f64::NAN];
        assert!(matches!(
            dd_add_lanes_in_place(&mut shi, &mut bad_lo, &[1.0, f64::INFINITY]),
            Err(Error::NonFiniteInput { ref name, index: 1 }) if name == "sum_lo"
        ));
        assert_eq!(shi, [1.0, 2.0]);

        let mut bad_qhi = [0.0, f64::NEG_INFINITY];
        assert!(matches!(
            dd_add_sq_lanes_in_place(&mut shi, &mut slo, &mut bad_qhi, &mut qlo, &[1.0, f64::NAN]),
            Err(Error::NonFiniteInput { ref name, index: 1 }) if name == "sq_hi"
        ));
        assert_eq!(shi, [1.0, 2.0]);

        // Dimension mismatch checks precede any value inspection.
        assert!(matches!(
            dd_add_lanes_in_place(&mut [f64::NAN], &mut [0.0, 0.0], &[1.0, 2.0]),
            Err(Error::DimensionMismatch {
                expected: 2,
                actual: 1,
                ..
            })
        ));
        assert!(matches!(
            dd_add_sq_lanes_in_place(
                &mut [0.0; 2],
                &mut [0.0; 2],
                &mut [0.0; 2],
                &mut [0.0; 1],
                &[1.0, 2.0],
            ),
            Err(Error::DimensionMismatch {
                expected: 2,
                actual: 1,
                ..
            })
        ));
    }
}
