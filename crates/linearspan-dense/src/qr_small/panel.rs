//! Unpivoted QR on packed columns. In one-shot solves the RHS columns
//! follow the design so each reflector updates a single trailing panel.

use linearspan_blas::{axpy, blas1::with_fma, householder_reflector};
use linearspan_core::{Error, Result};

use super::{Column, SHORT_ROWS};
use crate::{pow2_f64, qr::apply_householder_to_slice, scale_by_pow2_exp};

// Small QR panels and thin SVD use only beta, tau and the tail.
// The caller owns the first entry. A short column permits
// a single compensated pass without a separate peak scan. For <=64 terms
// the guard implies 2^-400 < max(|x|) < 2^400, so both l2_norm and the BLAS
// reflector use their unscaled arithmetic. Replay all other cases in BLAS.
#[inline(always)]
pub(crate) fn reflector(col: &mut [f64]) -> (f64, f64) {
    if col.len() > SHORT_ROWS || col.len() <= 1 {
        return householder_reflector(col);
    }
    let alpha = col[0];
    let tail = &mut col[1..];
    if tail.iter().all(|&v| v == 0.) {
        return (alpha, 0.);
    }
    let mut sum = alpha * alpha;
    let mut err = 0.;
    for &v in tail.iter() {
        let (s, e) = super::add_square(sum, v);
        sum = s;
        err += e;
    }
    if !(pow2_f64(-740)..pow2_f64(740)).contains(&sum) {
        return householder_reflector(col);
    }
    let beta = -(sum + err).sqrt().copysign(alpha);
    let tau = (beta - alpha) / beta;
    let inv = 1. / (alpha - beta);
    for x in tail {
        *x *= inv;
    }
    (beta, tau)
}

// Called within one with_fma dispatch for the whole panel. Keep BLAS
// dot's four-way reduction tree and axpy's zero-coefficient semantics.
#[inline(always)]
pub(crate) fn apply(tau: f64, tail: &[f64], col: &mut [f64]) -> Result<()> {
    if col.len() > SHORT_ROWS {
        return apply_householder_to_slice(tau, tail, col);
    }
    let (head, dst) = col.split_at_mut(1);
    let (blocks, rem) = dst.as_chunks::<4>();
    let (v_blocks, v_rem) = tail.as_chunks::<4>();
    let mut dot = [0.; 4];
    for (x, v) in blocks.iter().zip(v_blocks) {
        for k in 0..4 {
            dot[k] = v[k].mul_add(x[k], dot[k]);
        }
    }
    let mut last = 0.;
    for (&v, &x) in v_rem.iter().zip(rem) {
        last = v.mul_add(x, last);
    }
    let total = ((dot[0] + dot[1]) + (dot[2] + dot[3])) + last;
    let coeff = tau * (head[0] + total);
    head[0] -= coeff;
    if coeff != 0. {
        for (x, &v) in dst.iter_mut().zip(tail) {
            *x = (-coeff).mul_add(v, *x);
        }
    }
    Ok(())
}

pub(super) fn factor(
    m: usize,
    p: usize,
    panel: &mut [f64],
    mut columns: Option<&mut [Column]>,
) -> Result<()> {
    factor_packed(m, p, panel, |j, beta, tau| {
        if !beta.is_finite() || !tau.is_finite() {
            return Err(Error::NumericalInstability {
                detail: format!("SmallQr Householder reflector failed at column {j}"),
            });
        }
        if let Some(columns) = columns.as_deref_mut() {
            columns[j].tau = tau;
        }
        Ok(true)
    })?;
    Ok(())
}

// ColPivQr may reject a diagonal prefix and replay with pivoting.
// Both factorizations use the same ordered updates on packed data.
pub(crate) fn factor_packed(
    m: usize,
    p: usize,
    panel: &mut [f64],
    mut accept: impl FnMut(usize, f64, f64) -> Result<bool>,
) -> Result<bool> {
    with_fma(
        #[inline(always)]
        || {
            let mut trailing = panel;
            for j in 0..p {
                let (pivot, rest) = trailing.split_at_mut(m);
                trailing = rest;
                let pivot = &mut pivot[j..];
                let (beta, tau) = reflector(pivot);
                if !accept(j, beta, tau)? {
                    return Ok(false);
                }
                pivot[0] = beta;
                if tau != 0. {
                    for col in trailing.chunks_exact_mut(m) {
                        apply(tau, &pivot[1..], &mut col[j..])?;
                    }
                }
            }
            Ok(true)
        },
    )
}

pub(crate) fn project_packed(
    qr: &[f64],
    taus: impl Iterator<Item = f64>,
    rhs: &mut [f64],
) -> Result<()> {
    with_fma(
        #[inline(always)]
        || {
            for (j, (tau, col)) in taus.zip(qr.chunks_exact(rhs.len())).enumerate() {
                if tau != 0. {
                    apply(tau, &col[j + 1..], &mut rhs[j..])?;
                }
            }
            Ok(())
        },
    )
}

// Both rank screens have already checked the active pivots. Fuse short
// column updates within a single FMA dispatch in the same order as TRSV.
pub(crate) fn solve_packed_upper(qr: &[f64], m: usize, sol: &mut [f64]) -> Result<()> {
    with_fma(
        #[inline(always)]
        || {
            for j in (0..sol.len()).rev() {
                let col = &qr[j * m..j * m + j + 1];
                sol[j] /= col[j];
                let x = sol[j];
                if x != 0. && j != 0 {
                    if m <= SHORT_ROWS {
                        for (dst, &v) in sol[..j].iter_mut().zip(col) {
                            *dst = (-x).mul_add(v, *dst);
                        }
                    } else {
                        axpy(-x, &col[..j], &mut sol[..j])?;
                    }
                }
            }
            Ok(())
        },
    )
}

// Restore x * 2^shift / scale. Divide last so a subnormal coefficient
// is rounded just once. A split scale satisfies 1 <= scale <= 2 sqrt(m)
// (< 2^33 on a 64-bit machine). If the result is representable and
// nonzero, the shifted numerator has exponent in [-1075, 1056].
// Thus moving both operands up or down by 64 bits makes both normal.
#[inline]
fn restore(x: f64, scale: f64, shift: i32) -> f64 {
    let numerator = if (-1022..=1023).contains(&shift) {
        x * pow2_f64(shift)
    } else {
        scale_by_pow2_exp(x, shift)
    };
    if numerator.is_normal() || x == 0. {
        return numerator / scale;
    }
    let adjust = if numerator.is_finite() { 64 } else { -64 };
    scale_by_pow2_exp(x, shift + adjust) / (scale * pow2_f64(adjust))
}

pub(super) fn solve(
    qr: &[f64],
    m: usize,
    sol: &mut [f64],
    scaling: impl Iterator<Item = (f64, i32)>,
    rhs_shift: i32,
    op: &'static str,
) -> Result<()> {
    solve_packed_upper(qr, m, sol)?;
    for (x, (scale, exp)) in sol.iter_mut().zip(scaling) {
        let shift = -exp - rhs_shift;
        let value = restore(*x, scale, shift);
        if !value.is_finite() {
            return Err(Error::NumericalInstability {
                detail: format!("SmallQr::{op} produced non-finite solution"),
            });
        }
        if value == 0. && *x != 0. {
            return Err(Error::NumericalInstability {
                detail: format!("SmallQr::{op} underflowed to zero"),
            });
        }
        *x = value;
    }
    Ok(())
}
