//! Column equilibration shared by the owned and workspace factorizations.

use linearspan_blas::blas1::with_fma;
use linearspan_core::{Error, MatRef, Result, l2_norm, two_sum, validate_finite_mat_named};

use crate::{ilog2_floor_pos, pow2_f64, scale_by_pow2_exp};

// A single range check also validates finiteness for packed, short inputs.
// In all other cases retain the canonical column-major error index.
pub(super) fn ordinary_design(a: MatRef<'_, f64>) -> Result<bool> {
    if a.nrows() <= super::SHORT_ROWS
        && let Some(flat) = a
            .try_as_col_major_slice()
            .or_else(|| a.try_as_row_major_slice())
    {
        let ordinary = with_fma(
            #[inline(always)]
            || {
                flat.iter().fold(true, |ok, x| {
                    let v = x.abs();
                    ok & ((v == 0.) | ((v >= pow2_f64(-200)) & (v < pow2_f64(200))))
                })
            },
        );
        if ordinary {
            return Ok(true);
        }
    }
    validate_finite_mat_named("a", a)?;
    Ok(false)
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

// Process independent columns together, preserving the row order of each
// compensated sum. two_sum recovers the same exact addition error as the
// Neumaier step in l2_norm. For ordinary_design the nonzero entries after
// pre-scaling lie between 2^-400 and 2^400. Even the low bits of rounded
// squares are normal (>= 2^-852), and there are at most 64 terms. Hence
// binary scaling commutes with each sum, sqrt and final division. Keep
// the original exponent and scaled norm for undoing the solve.
#[inline(always)]
fn pack_group<const ROW: bool, const W: usize>(
    a: MatRef<'_, f64>,
    start: usize,
    qr: &mut [f64],
    scales: &mut [f64],
    exps: &mut [u32],
) -> bool {
    let (m, p) = a.shape();
    let src = a.as_storage_slice();
    let cols: [&[f64]; W] = std::array::from_fn(|k| &src[(start + k) * m..(start + k + 1) * m]);
    let mut sums = [0.; W];
    let mut errors = [0.; W];
    let mut peaks = [0.; W];
    for i in 0..m {
        let row: [f64; W] = if ROW {
            let row = &src[i * p + start..i * p + start + W];
            std::array::from_fn(|k| row[k])
        } else {
            std::array::from_fn(|k| cols[k][i])
        };
        for k in 0..W {
            let x = row[k];
            if x.abs() > peaks[k] {
                peaks[k] = x.abs();
            }
            let (sum, err) = two_sum(sums[k], x * x);
            sums[k] = sum;
            errors[k] += err;
        }
    }
    let mut norms = [0.; W];
    for k in 0..W {
        if peaks[k] == 0. {
            return false;
        }
        let exp = ilog2_floor_pos(peaks[k]);
        norms[k] = (sums[k] + errors[k]).sqrt();
        scales[start + k] = norms[k] * pow2_f64(-exp);
        exps[start + k] = exp as u32;
    }
    for (k, dst) in qr[start * m..(start + W) * m]
        .chunks_exact_mut(m)
        .enumerate()
    {
        let norm = norms[k];
        if ROW {
            for (i, x) in dst.iter_mut().enumerate() {
                *x = src[i * p + start + k] / norm;
            }
        } else {
            for (x, &v) in dst.iter_mut().zip(cols[k]) {
                *x = v / norm;
            }
        }
    }
    true
}

#[inline(always)]
fn pack<const ROW: bool>(
    a: MatRef<'_, f64>,
    qr: &mut [f64],
    scales: &mut [f64],
    exps: &mut [u32],
) -> bool {
    let mut j = 0;
    while j + 4 <= a.ncols() {
        if !pack_group::<ROW, 4>(a, j, qr, scales, exps) {
            return false;
        }
        j += 4;
    }
    for k in j..a.ncols() {
        if !pack_group::<ROW, 1>(a, k, qr, scales, exps) {
            return false;
        }
    }
    true
}

pub(super) fn equilibrate(
    a: MatRef<'_, f64>,
    ordinary: bool,
    qr: &mut [f64],
    scales: &mut [f64],
    exps: &mut [u32],
) -> Result<()> {
    if ordinary
        && with_fma(
            #[inline(always)]
            || {
                if a.is_col_major() {
                    pack::<false>(a, qr, scales, exps)
                } else {
                    pack::<true>(a, qr, scales, exps)
                }
            },
        )
    {
        return Ok(());
    }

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
        for v in col {
            *v /= norm;
        }
        scales[j] = norm;
        exps[j] = exp as u32;
    }
    Ok(())
}
