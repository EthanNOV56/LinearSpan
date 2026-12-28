//! Column equilibration shared by the owned and workspace factorizations.

use linearspan_blas::blas1::with_fma;
use linearspan_core::{Error, MatRef, Result, l2_norm, validate_finite_mat_named};

use crate::{ilog2_floor_pos, pow2_f64, scale_by_pow2_exp};

// A single range check also validates finiteness for short inputs.
// In all other cases retain the canonical column-major error index.
pub(crate) fn ordinary_design(a: MatRef<'_, f64>) -> Result<bool> {
    if a.nrows() <= super::SHORT_ROWS {
        let ordinary = if let Some(flat) = a
            .try_as_col_major_slice()
            .or_else(|| a.try_as_row_major_slice())
        {
            ordinary_slice(flat)
        } else if let Some((data, stride)) = a.try_strided_col_major() {
            (0..a.ncols()).all(|j| ordinary_slice(&data[j * stride..j * stride + a.nrows()]))
        } else if let Some((data, stride)) = a.try_strided_row_major() {
            (0..a.nrows()).all(|i| ordinary_slice(&data[i * stride..i * stride + a.ncols()]))
        } else {
            false
        };
        if ordinary {
            return Ok(true);
        }
    }
    validate_finite_mat_named("a", a)?;
    Ok(false)
}

// Exclude padding from both the bounds check and norm calculation.
fn ordinary_slice(flat: &[f64]) -> bool {
    with_fma(
        #[inline(always)]
        || {
            // Magnitudes occupy the low 63 bits. Inspect the sign of
            // each difference, combining them before a single test.
            // The sign bit of -v excludes either zero from the low
            // range failure. NaNs and infinities fail the high test.
            let lo = pow2_f64(-200).to_bits();
            let hi = pow2_f64(200).to_bits();
            let flags = flat.iter().fold(0_u64, |flags, x| {
                let v = x.abs().to_bits();
                let tiny = v.wrapping_sub(lo) & v.wrapping_neg();
                flags | tiny | (hi - 1).wrapping_sub(v)
            });
            flags >> 63 == 0
        },
    )
}

#[inline]
pub(super) fn copy_column(a: MatRef<'_, f64>, j: usize, dst: &mut [f64]) {
    if let Some((flat, stride)) = a.try_strided_col_major() {
        let start = j * stride;
        dst.copy_from_slice(&flat[start..start + dst.len()]);
    } else {
        for (i, x) in dst.iter_mut().enumerate() {
            *x = a[(i, j)];
        }
    }
}

// A normal power-of-two multiplier has the same single rounding, including
// at the subnormal boundary, as scale_by_pow2_exp.
#[inline]
pub(super) fn shift_column(col: &mut [f64], exp: i32) {
    if (-1022..=1023).contains(&exp) {
        let scale = pow2_f64(exp);
        for x in col {
            *x *= scale;
        }
    } else {
        for x in col {
            *x = scale_by_pow2_exp(*x, exp);
        }
    }
}

// Divide by a shared ordinary column norm with both corrections fused.
// The numerator is zero or has magnitude in [2^-200, 2^200), and norm
// lies in [2^-200, 2^203]. All nonzero intermediates stay normal.
//
// For u = 2^-53, the initial product has relative error < 3u. Correcting
// once leaves < 7u² relative error before rounding, so near is one of the
// two floats bracketing x/norm. Let D be the 53-bit significand of norm.
// In units of the spacing of these floats the gap from near to x/norm
// is k/D with integer 0 <= k < D. Thus the second fused residual is exact
// (significand k). The correction moves by (k/D) * (norm * reciprocal)
// before rounding. It cannot cross the midpoint: |1 - norm * reciprocal|
// < u and 2k*u <= |2k - D| since D <= 2^53 - 1 and 2k != D (binary
// division of two binary64 inputs cannot give an exact midpoint).
// Subtracting x in the residual keeps the sign when x is zero.
#[inline(always)]
fn corrected_div(x: f64, norm: f64, reciprocal: f64) -> f64 {
    if !cfg!(feature = "simd") {
        return x / norm;
    }
    let approx = x * reciprocal;
    let near = approx.mul_add(norm, -x).mul_add(-reciprocal, approx);
    near.mul_add(norm, -x).mul_add(-reciprocal, near)
}

// Process independent columns together, preserving the row order of each
// compensated sum. For ordinary_design the nonzero entries after the
// reference pre-scaling lie between 2^-400 and 2^400. Even the low bits
// of rounded squares are normal (>= 2^-852), with at most 64 terms.
// Binary scaling thus commutes with each sum, sqrt and final division.
#[inline(always)]
fn pack_group<const ROW: bool, const W: usize>(
    a: MatRef<'_, f64>,
    start: usize,
    qr: &mut [f64],
    save: &mut dyn FnMut(usize, f64, i32),
) -> bool {
    let m = a.nrows();
    let stride = a.row_stride();
    let src = a.as_storage_slice();
    // Avoid bounds checks for unused column slices on row-major input.
    let cols: [&[f64]; W] = if ROW {
        [&[]; W]
    } else {
        std::array::from_fn(|k| {
            &src[(start + k) * a.col_stride()..(start + k) * a.col_stride() + m]
        })
    };
    let mut sums = [0.; W];
    let mut errors = [0.; W];
    for i in 0..m {
        let row: [f64; W] = if ROW {
            let row = &src[i * stride + start..i * stride + start + W];
            std::array::from_fn(|k| row[k])
        } else {
            std::array::from_fn(|k| cols[k][i])
        };
        for k in 0..W {
            let x = row[k];
            let (sum, err) = super::add_square(sums[k], x);
            sums[k] = sum;
            errors[k] += err;
        }
    }
    let norms: [f64; W] = std::array::from_fn(|k| (sums[k] + errors[k]).sqrt());
    if norms.contains(&0.) {
        return false;
    }
    // Split the norm itself, avoiding a separate peak reduction. Its
    // mantissa lies in [1, 2), within restore's [1, 2*sqrt(m)] contract.
    let inv = norms.map(|d| 1. / d);
    for (k, &norm) in norms.iter().enumerate() {
        let exp = ilog2_floor_pos(norm);
        save(start + k, norm * pow2_f64(-exp), exp);
    }
    // A full row-major group supplies four adjacent entries
    // at a time. Apply all four corrected divisions before scattering
    // into the packed columns. The norm trees and quotients are the
    // same as for a column-major design.
    let scatter = ROW && W >= 4;
    if scatter {
        let (first, rest) = qr[start * m..(start + 4) * m].split_at_mut(m);
        let (second, rest) = rest.split_at_mut(m);
        let (third, fourth) = rest.split_at_mut(m);
        for i in 0..m {
            let row = &src[i * stride + start..i * stride + start + 4];
            let z: [f64; 4] = std::array::from_fn(|k| corrected_div(row[k], norms[k], inv[k]));
            [first[i], second[i], third[i], fourth[i]] = z;
        }
    }
    for (k, dst) in qr[start * m..(start + W) * m]
        .chunks_exact_mut(m)
        .enumerate()
        .skip(if scatter { 4 } else { 0 })
    {
        let norm = norms[k];
        let reciprocal = inv[k];
        if ROW {
            for (i, x) in dst.iter_mut().enumerate() {
                *x = corrected_div(src[i * stride + start + k], norm, reciprocal);
            }
        } else {
            for (x, &v) in dst.iter_mut().zip(cols[k]) {
                *x = corrected_div(v, norm, reciprocal);
            }
        }
    }
    true
}

#[inline(always)]
fn pack<const ROW: bool>(
    a: MatRef<'_, f64>,
    qr: &mut [f64],
    save: &mut dyn FnMut(usize, f64, i32),
) -> bool {
    // Keep the last group together so a lone trailing column shares
    // its serial norm pass with the preceding four columns. Splitting
    // earlier groups at four leaves two to five columns (or one if
    // the entire design has one column).
    let mut j = 0;
    while j + 6 <= a.ncols() {
        if !pack_group::<ROW, 4>(a, j, qr, save) {
            return false;
        }
        j += 4;
    }
    match a.ncols() - j {
        1 => pack_group::<ROW, 1>(a, j, qr, save),
        2 => pack_group::<ROW, 2>(a, j, qr, save),
        3 => pack_group::<ROW, 3>(a, j, qr, save),
        4 => pack_group::<ROW, 4>(a, j, qr, save),
        5 => pack_group::<ROW, 5>(a, j, qr, save),
        _ => true,
    }
}

#[inline(never)]
fn pack_col_major_fma(
    a: MatRef<'_, f64>,
    qr: &mut [f64],
    save: &mut dyn FnMut(usize, f64, i32),
) -> bool {
    with_fma(
        #[inline(always)]
        || pack::<false>(a, qr, save),
    )
}

#[inline(never)]
fn pack_row_major_fma(
    a: MatRef<'_, f64>,
    qr: &mut [f64],
    save: &mut dyn FnMut(usize, f64, i32),
) -> bool {
    with_fma(
        #[inline(always)]
        || pack::<true>(a, qr, save),
    )
}

pub(super) fn equilibrate(
    a: MatRef<'_, f64>,
    ordinary: bool,
    qr: &mut [f64],
    save: &mut dyn FnMut(usize, f64, i32),
) -> Result<bool> {
    if ordinary {
        let ok = if a.is_col_major() {
            pack_col_major_fma(a, qr, save)
        } else {
            pack_row_major_fma(a, qr, save)
        };
        if ok {
            return Ok(false);
        }
    }

    let mut wide = false;
    // Also replay on a zero column to report the first offending index.
    for (j, col) in qr.chunks_exact_mut(a.nrows()).enumerate() {
        copy_column(a, j, col);
        let peak = col.iter().fold(0.0_f64, |acc, x| acc.max(x.abs()));
        if peak == 0. {
            return Err(Error::SingularMatrix {
                detail: format!("SmallQr column {j} is identically zero"),
            });
        }
        let exp = ilog2_floor_pos(peak);
        shift_column(col, -exp);
        let norm = l2_norm(col);
        if !norm.is_finite() || norm == 0. {
            return Err(Error::NumericalInstability {
                detail: format!("SmallQr column {j} unit norm failed ({norm})"),
            });
        }
        // The largest shifted magnitude lies in [1, 2), so division by
        // this norm cannot overflow.
        for (i, v) in col.iter_mut().enumerate() {
            *v /= norm;
            wide |= v.abs() <= f64::MIN_POSITIVE && a[(i, j)] != 0.;
        }
        save(j, norm, exp);
    }
    Ok(wide)
}

#[cfg(test)]
mod tests {
    use super::{corrected_div, ordinary_design, pow2_f64};
    use linearspan_core::MatRef;

    #[test]
    fn ordinary_range_checks_zeros_and_finite_limits() {
        for (x, expected) in [
            (0., true),
            (-0., true),
            (f64::from_bits(1), false),
            (pow2_f64(-200).next_down(), false),
            (pow2_f64(-200), true),
            (pow2_f64(200).next_down(), true),
            (pow2_f64(200), false),
            (f64::MAX, false),
        ] {
            for i in 0..19 {
                let mut values = [1.; 19];
                values[i] = -x;
                let a = MatRef::from_col_major_slice(&values, 19, 1).unwrap();
                assert_eq!(ordinary_design(a).unwrap(), expected);
            }
        }
    }

    #[test]
    fn corrected_division_rounds_on_both_sides_of_a_midpoint() {
        // For these significands X, D the residue (2^54 * X) mod D
        // is either 1 or D-1. The exact quotient misses the midpoint by
        // just 1/(2D) ulps. A plain reciprocal multiply fails the first.
        for (x, d) in [
            (0x3ffa_aaaa_aaaa_aaa8, 0x3fff_ffff_ffff_fffd),
            (0x3ff6_6666_6666_6663, 0x3fff_ffff_ffff_fffb),
        ] {
            for exponent in [-200, -1, 0, 1, 199] {
                let scale = pow2_f64(exponent);
                let x = f64::from_bits(x) * scale;
                let norm = f64::from_bits(d) * scale;
                for n in [0., -0., x, -x, norm, -norm, pow2_f64(-200)] {
                    let got = corrected_div(n, norm, 1. / norm);
                    assert_eq!(got.to_bits(), (n / norm).to_bits());
                }
            }
        }
    }
}
