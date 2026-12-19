//! Extreme-scale SVD products. A single shift can erase a right-hand
//! side or a retained singular direction before the divisions cancel.

use linearspan_core::{
    MatMut, MatRef, Result,
    exact::{scaled_triple_sum, sum_scaled_triple_products, sum_triple_products},
};

use super::{ThinSvd, ilog2_floor_pos, scale_by_pow2_exp};

// Both U^T and V have row norms at most one up to roundoff. Thus
// sum |a_ij x_j| <= ||a_i||_2 sqrt(n) max |x_j|. Screen for a result
// near the rounding noise of n FMAs, then retry just that row. The
// projection window ensures even exact cancellation leaves either
// zero or a representable result. A rounded nonzero can lose terms too.
pub(super) fn project(a: MatRef<'_, f64>, x: &[f64], y: &mut [f64]) -> Result<()> {
    linearspan_blas::blas2::gemv_panel_into(0., y, 1., a, x)?;
    let peak = x.iter().fold(0.0_f64, |p, v| p.max(v.abs()));
    let n = x.len() as f64;
    let guard = 8. * f64::EPSILON * n * n.sqrt() * peak;
    for (i, value) in y.iter_mut().enumerate() {
        if value.abs() <= guard {
            *value = sum_triple_products(x.iter().enumerate().filter_map(|(j, &v)| {
                let u = a[(i, j)];
                (v != 0. && u != 0.).then_some([u, v, 1.])
            }))?;
        }
    }
    Ok(())
}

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
                    // Large terms can cancel *exactly*, leaving a small
                    // isolated product. A bound based on their total
                    // would incorrectly discard that contribution.
                    let noise = (8.0 * self.nrows as f64 * f64::EPSILON).min(0.25);
                    null_noise = (0..self.nrows).all(|i| {
                        let u = self.u[(i, j)].abs();
                        let v = b[(i, col)].abs();
                        if u == 0. || v == 0. {
                            return true;
                        }
                        // A lower bound on the size of each active product.
                        let floor = ilog2_floor_pos(u) + ilog2_floor_pos(v);
                        scale_by_pow2_exp(y.abs(), ey - floor) <= noise
                    });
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

fn overflow() -> linearspan_core::Error {
    linearspan_core::Error::NumericalInstability {
        detail: "ThinSvd::factor_thin singular value overflowed finite f64 range".to_owned(),
    }
}

// Undo both powers of two at once, including within QR leaves.
#[inline]
pub(super) fn restore(v: f64, shift: i32) -> Result<f64> {
    let result = scale_by_pow2_exp(v, -shift);
    if !result.is_finite() {
        return Err(overflow());
    }
    Ok(result)
}

// Round each terminal 2x2 root in the original units. Avoid a
// second rounding after a subnormal intermediate.
#[inline]
pub(super) fn restore_pair(entries: [f64; 3], s0: f64, s1: f64, shift: i32) -> Result<(f64, f64)> {
    let mut large = scale_by_pow2_exp(s0, -shift);
    let mut small = scale_by_pow2_exp(s1, -shift);
    // The first normal binade still has subnormal spacing. At
    // either limit the ordinary formulas may cross a midpoint.
    let low = 2.0 * f64::MIN_POSITIVE;
    if large.abs() >= f64::MAX / 2. || large.abs() < low {
        large = extreme_root(entries, shift, true)?.copysign(s0);
    }
    if (s1.abs() < low || small.abs() < low) && entries[0] != 0.0 && entries[2] != 0.0 {
        small = extreme_root(entries, shift, false)?.copysign(s1);
    }
    if !large.is_finite() || !small.is_finite() {
        return Err(overflow());
    }
    Ok((large, small))
}

// For either root of a 2x2 block, compare candidate rounding midpoints
// t with the exact sign of the characteristic polynomial
// P(t) = (sigma_max² - t²)(sigma_min² - t²)
//      = f² h² - t²(f² + g² + h²) + t⁴.
// The smaller root cannot exceed either diagonal magnitude. The larger
// lies between the largest entry magnitude and twice that magnitude.
#[cold]
fn extreme_root(entries: [f64; 3], shift: i32, larger: bool) -> Result<f64> {
    // Use the larger of original and scaled units. The entries are
    // then exact, and midpoints near overflow fit as two addends.
    let [f, g, h] = entries.map(|x| scale_by_pow2_exp(x.abs(), (-shift).max(0)));
    let largest = f.max(g).max(h);
    if !largest.is_finite() {
        return Err(overflow());
    }
    let shift = shift.max(0);
    let (left, right) = if larger {
        (
            scale_by_pow2_exp(largest, -shift),
            scale_by_pow2_exp(largest, 1 - shift),
        )
    } else {
        (0.0, scale_by_pow2_exp(f.min(h), -shift))
    };
    // Positive bit patterns are ordered. Test half an ULP above k
    // (also for MAX), breaking exact ties toward the even neighbor.
    let (mut lo, mut hi) = (left.to_bits(), right.to_bits());
    while lo < hi {
        let k = lo + (hi - lo) / 2;
        let v = f64::from_bits(k);
        let half = ilog2_floor_pos(v.max(f64::MIN_POSITIVE)) - 53 + shift;
        // Half a minimum subnormal is not representable. For that
        // spacing use x+y = 2t and evaluate 16 P(t) instead.
        let extra = i32::from(half < -1074);
        let x = scale_by_pow2_exp(v, shift + extra);
        let y = scale_by_pow2_exp(1.0, half + extra);
        let weight = 1 << (2 * extra);
        let terms = core::iter::repeat_n([f, f, h, h], weight * weight).chain(
            [x, y].into_iter().flat_map(|p| {
                [x, y].into_iter().flat_map(move |q| {
                    [f, g, h]
                        .into_iter()
                        .flat_map(move |a| core::iter::repeat_n([p, q, -a, a], weight))
                        .chain([[p, q, x, x], [p, q, x, y], [p, q, y, x], [p, q, y, y]])
                })
            }),
        );
        let (sign, _) = linearspan_core::exact::scaled_quadruple_sum(terms)?;
        let above = if larger { sign < 0. } else { sign > 0. };
        if above || (sign == 0. && k & 1 != 0) {
            lo = k + 1;
        } else {
            hi = k;
        }
    }
    Ok(f64::from_bits(lo))
}

#[cfg(test)]
mod tests {
    use super::ThinSvd;
    use linearspan_core::{Col, Mat, norm::scale_by_pow2_exp};

    #[test]
    fn right_basis_projection_checks_nonzero_cancellation_too() {
        // A valid SVD with a dyadic orthogonal right basis. Holding the
        // factors fixed isolates the final product from factorization error.
        let svd = ThinSvd {
            nrows: 4,
            ncols: 4,
            u: Mat::from_fn(4, 4, |i, j| f64::from(i == j)),
            v: Mat::from_fn(4, 4, |i, j| {
                if (i & j).count_ones().is_multiple_of(2) {
                    0.5
                } else {
                    -0.5
                }
            }),
            s: vec![1.; 4],
        };
        for e in [60, 600, 1000] {
            let large = scale_by_pow2_exp(1., e);
            let b = Col::from_slice(&[large, 1., -large, 1.]);
            let x = svd.solve_ls(b.as_ref(), None).unwrap();
            assert_eq!(x.as_slice(), &[1., -1., large, large]);
        }
    }
}
