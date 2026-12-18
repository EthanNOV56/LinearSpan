//! One correction in equilibrated, pivoted coordinates for nearly consistent systems.

use linearspan_core::{Error, ExactAccumulator, MatRef, Result, l2_norm, two_prod};

use super::{ColPivQr, default_rel_tol};
use crate::{pow2_f64, scale_by_pow2_exp};

impl ColPivQr {
    pub(super) fn refinement_len(&self) -> Result<usize> {
        if self.scaled_design.is_none() {
            return Ok(0);
        }
        self.nrows
            .checked_add(self.ncols)
            .ok_or(Error::AllocationFailed {
                bytes: usize::MAX,
                align: 64,
            })
    }

    pub(super) fn refine_column(
        &self,
        b: MatRef<'_, f64>,
        col: usize,
        shift: i32,
        rhs: &mut [f64],
        scratch: &mut [f64],
    ) {
        let Some(a) = &self.scaled_design else { return };
        let (y, tail) = rhs.split_at_mut(self.ncols);
        let (residual, candidate) = scratch.split_at_mut(self.nrows);
        for (i, dst) in residual.iter_mut().enumerate() {
            *dst = scale_by_pow2_exp(b[(i, col)], shift);
            if !dst.is_finite() || scale_by_pow2_exp(*dst, -shift) != b[(i, col)] {
                return;
            }
        }
        let norm = l2_norm(residual);
        let tail_norm = l2_norm(tail);
        if !tail_norm.is_finite()
            || !norm.is_finite()
            || norm == 0.0
            || tail_norm > norm * default_rel_tol(self.nrows, self.ncols)
        {
            return;
        }

        // Accumulate b and both product components together. Rounding A*y before
        // subtraction would lose the low bits needed to correct a small residual.
        let residual_norm = |x: &[f64], out: &mut [f64]| -> Option<f64> {
            for (i, dst) in out.iter_mut().enumerate() {
                let mut sum = ExactAccumulator::new();
                sum.add(scale_by_pow2_exp(b[(i, col)], shift));
                for (&value, &j) in x.iter().zip(&self.col_perm) {
                    let entry = a[(i, j)];
                    if value == 0.0 || entry == 0.0 {
                        continue;
                    }
                    let (hi, lo) = two_prod(-entry, value);
                    // A product can carry 106 significant bits. Conservatively
                    // skip if its least significant bit might lie below 2^-1074.
                    if !hi.is_finite() || !lo.is_finite() || hi.abs() < pow2_f64(-969) {
                        return None;
                    }
                    sum.add(hi);
                    sum.add(lo);
                }
                *dst = sum.finalize_checked()?;
            }
            let norm = l2_norm(out);
            norm.is_finite().then_some(norm)
        };

        let Some(before) = residual_norm(y, residual) else {
            return;
        };
        if before == 0.0 || self.solve_scaled_column(residual).is_err() {
            return;
        }
        for (j, dst) in candidate.iter_mut().enumerate() {
            *dst = y[j] + residual[j];
            let exp = -self.col_exps[self.col_perm[j]] - shift;
            for v in [y[j], *dst] {
                let unscaled = scale_by_pow2_exp(v, exp);
                if !unscaled.is_finite() || scale_by_pow2_exp(unscaled, -exp) != v {
                    return;
                }
            }
        }
        if residual_norm(candidate, residual).is_some_and(|after| after < before) {
            y.copy_from_slice(candidate);
        }
    }
}
