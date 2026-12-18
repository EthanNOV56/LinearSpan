//! Extreme-scale SVD products. A single shift can erase a right-hand
//! side or a retained singular direction before the divisions cancel.

use linearspan_core::{
    MatMut, MatRef, Result,
    exact::{scaled_triple_sum, sum_scaled_triple_products},
};

use super::{ThinSvd, ilog2_floor_pos, scale_by_pow2_exp};

impl ThinSvd {
    // Splitting the reciprocal between U and V can leave fewer than the
    // full significand bits for their product. The two extreme values
    // suffice because the singular values are sorted and positive to rank.
    pub(super) fn needs_split_exponents(&self, rank: usize) -> bool {
        let hi = ilog2_floor_pos(self.s[0]);
        let lo = ilog2_floor_pos(self.s[rank - 1]);
        hi - lo > 1900 || lo < -1022 || hi > 1020
    }

    /// Resolve x = V Σ^-1 Uᵀ b one column at a time. Projection sums are
    /// exact before rounding the normalized mantissa. Division then takes
    /// place on numbers of order one. The final sum rounds directly to
    /// binary64, including for a subnormal result.
    pub(super) fn solve_separate_exponents(
        &self,
        b: MatRef<'_, f64>,
        col: usize,
        modes: &mut [f64],
        exponents: &mut [f64],
        out: &mut MatMut<'_, f64>,
    ) -> Result<()> {
        // The former RHS scratch has m entries and rank <= m. Reusing it
        // for small signed integers is exact and needs no additional space.
        let exponents = &mut exponents[..modes.len()];
        // If b is in Null(Aᵀ), the computed U can still leave projection
        // noise. Never use the norm of a large, unrelated RHS component
        // to discard an isolated small term. Require cancellation in each
        // dot product, and an entire result below half a subnormal ULP.
        let rank_bits = modes.len().next_power_of_two().ilog2() as i32;
        let mut null_noise = modes.len() < self.nrows;
        for (j, (q, e)) in modes.iter_mut().zip(exponents.iter_mut()).enumerate() {
            let (y, ey) =
                scaled_triple_sum((0..self.nrows).map(|i| [self.u[(i, j)], b[(i, col)], 1.0]))?;
            let es = ilog2_floor_pos(self.s[j]);
            *q = y / scale_by_pow2_exp(self.s[j], -es);
            *e = f64::from(ey - es);
            if null_noise && y != 0.0 {
                // |V_ij| <= 2, |q| < 2. Bound every row by 4 r 2^max(e).
                null_noise = ey - es + rank_bits <= -1077;
                if null_noise {
                    let (total, et) = scaled_triple_sum(
                        (0..self.nrows).map(|i| [self.u[(i, j)].abs(), b[(i, col)].abs(), 1.0]),
                    )?;
                    let noise = (8.0 * self.nrows as f64 * f64::EPSILON).min(0.25);
                    null_noise = scale_by_pow2_exp(y.abs(), ey - et) <= noise * total;
                }
            }
        }
        if null_noise {
            for i in 0..self.ncols {
                out[(i, col)] = 0.0;
            }
            return Ok(());
        }
        for i in 0..self.ncols {
            out[(i, col)] = sum_scaled_triple_products(
                modes
                    .iter()
                    .enumerate()
                    .map(|(j, &q)| ([self.v[(i, j)], q, 1.0], exponents[j] as i32)),
            )?;
        }
        Ok(())
    }

    pub(super) fn pinv_separate_exponents(
        &self,
        rank: usize,
        out: &mut MatMut<'_, f64>,
    ) -> Result<()> {
        for col in 0..self.nrows {
            for row in 0..self.ncols {
                out[(row, col)] = sum_scaled_triple_products((0..rank).map(|j| {
                    let e = ilog2_floor_pos(self.s[j]);
                    let inv = scale_by_pow2_exp(self.s[j], -e).recip();
                    ([self.v[(row, j)], self.u[(col, j)], inv], -e)
                }))?;
            }
        }
        Ok(())
    }
}
