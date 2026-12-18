//! A posteriori correction for a complete least-squares problem. The design
//! is available during this call and never becomes part of the stored SVD.

use linearspan_core::{Error, ExactAccumulator, Execution, MatMut, MatRef, Result, Workspace};

use super::{ThinSvd, ThinSvdBuffer, resolve_opt_rel_tol};
use crate::{add_exact_product, ilog2_floor_pos, scale_by_pow2_exp};

// A normal result of a power-of-two shift preserves the entire input.
// Losses in an optional step leave the last accepted solution intact.
fn shifted(value: f64, shift: i32) -> Option<f64> {
    let scaled = scale_by_pow2_exp(value, shift);
    (value == 0.0 || scaled.is_normal()).then_some(scaled)
}

fn split(mut acc: ExactAccumulator) -> Option<(f64, f64)> {
    let hi = acc.finalize_checked()?;
    acc.add(-hi);
    Some((hi, acc.finalize_checked()?))
}

// For t = A(x_new - x), the drop in squared residual is
// ||r||² - ||r - t||² = 2 rᵀ t - tᵀ t. This avoids subtracting two almost
// equal costs, and the uncertainty shrinks with the displacement t.
#[derive(Default)]
struct CostChange {
    drop: ExactAccumulator,
    scale: ExactAccumulator,
}

impl CostChange {
    fn add(&mut self, (rh, rl): (f64, f64), (th, tl): (f64, f64)) -> Option<()> {
        for r in [rh, rl] {
            add_exact_product(&mut self.drop, 2.0 * r, th)?;
            add_exact_product(&mut self.drop, 2.0 * r, tl)?;
        }
        add_exact_product(&mut self.drop, -th, th)?;
        add_exact_product(&mut self.drop, -2.0 * th, tl)?;
        add_exact_product(&mut self.drop, -tl, tl)?;
        self.scale.add((rh * th).abs());
        self.scale.add(th * th);
        Some(())
    }

    fn decreases(&self) -> Option<bool> {
        // With u = EPSILON / 2, each split misses at most u² of its input.
        // Subnormal remainders are exact multiples of 2^-1074. The products
        // of the two-part values are summed exactly, so the absolute error
        // before final rounding is bounded by
        // (2u² + u⁴) sum_i (2 |r_i t_i| + t_i²).
        // The high parts estimate each magnitude to O(u). Use a conservative
        // 64u² margin on their sum to cover that and both final roundings.
        let margin = 16.0 * f64::EPSILON * f64::EPSILON * self.scale.finalize_checked()?;
        Some(self.drop.finalize_checked()? > margin)
    }
}

impl ThinSvd {
    /// Factor `a` and fit all columns of `b` for StatOxide's ill-conditioned
    /// regressions (dense specification §1.4). For an `m × n` design, supply
    /// `m × nrhs` observations and an `n × nrhs` output, including for a single RHS.
    /// Reuse `buf` and `ws` for allocation-free solves after warm-up on this shape.
    ///
    /// The initial solution uses [`Self::solve_ls_mat_into`]'s minimum-norm
    /// convention and tolerance. Wide designs and designs that lose columns
    /// under either `tol` or the default rank test keep this solution unchanged.
    /// For full column rank, each RHS can take up to four corrections from
    /// the residual and gradient of the original design. The step uses the SVD
    /// without forming the Gram matrix. It costs an additional O(m n + n²) per
    /// RHS and O(m + n) reusable scratch. No copy of `a` is retained for solves.
    ///
    /// A correction that exceeds the working range or fails to demonstrate
    /// a decrease in squared residual ends refinement of that RHS at its last
    /// accepted solution. An exact fit or an unchanged candidate also stops
    /// the iteration. There is no separate gradient tolerance. A smaller
    /// residual does not guarantee smaller coefficient errors for a poorly
    /// conditioned design. Use [`Self::solve_ls_mat_into`] for repeated solves
    /// from a factorization alone.
    ///
    /// # Errors
    ///
    /// Propagates the dimension, input, allocation and numerical errors of
    /// [`Self::factor_thin_into`] and [`Self::solve_ls_mat_into`], including
    /// overflow or underflow of the initial solve.
    pub fn solve_ls_refined_into<'exec>(
        a: MatRef<'_, f64>,
        b: MatRef<'_, f64>,
        tol: Option<f64>,
        mut out: MatMut<'_, f64>,
        par: impl Into<Execution<'exec>>,
        buf: &mut ThinSvdBuffer,
        ws: &mut Workspace,
    ) -> Result<()> {
        let (m, n) = a.shape();
        Self::check_ls_buffers(m, n, b, &out)?;
        let rel = resolve_opt_rel_tol("tol", tol, m, n)?;
        let svd = Self::factor_thin_into(a, par, buf, ws)?;
        let rank = svd.rank(Some(rel))?;

        // Warm both phases even for a rank-zero first window. The ordinary
        // solve takes three individually aligned slices, unlike refinement.
        let len = if m < n {
            0
        } else {
            m.checked_mul(2)
                .and_then(|v| v.checked_add(n.checked_mul(4)?))
                .ok_or(Error::AllocationFailed {
                    bytes: usize::MAX,
                    align: 64,
                })?
        };
        ws.preallocate(
            svd.ls_workspace_bytes()?
                .max(Workspace::bytes_for::<f64>(len)?),
        )?;
        svd.solve_ls_validated(b, rank, out.reborrow_mut(), ws)?;
        if rank < n || svd.rank(None)? < n {
            return Ok(());
        }

        let (scratch, _) = ws.try_alloc::<f64>(len)?;
        for col in 0..b.ncols() {
            let rhs = b.col(col)?;
            let mut dst = out.reborrow_mut().col_mut(col)?;
            for _ in 0..4 {
                let Some(candidate) = svd.correction(a, rhs, &dst, scratch) else {
                    break;
                };
                for (j, &xj) in candidate.iter().enumerate() {
                    dst[(j, 0)] = xj;
                }
            }
        }
        Ok(())
    }

    fn correction<'a>(
        &self,
        a: MatRef<'_, f64>,
        b: MatRef<'_, f64>,
        out: &MatMut<'_, f64>,
        scratch: &'a mut [f64],
    ) -> Option<&'a [f64]> {
        let (m, n) = a.shape();
        let peak = (0..m).fold(0.0_f64, |p, i| p.max(b[(i, 0)].abs()));
        if peak == 0.0 {
            return None;
        }
        // Normalize design and RHS separately, so A' x' = b' uses
        // x' = 2^(b_shift - a_shift) x even at extreme absolute scales.
        let a_shift = -ilog2_floor_pos(self.s[0]);
        let b_shift = -ilog2_floor_pos(peak);
        let x_shift = b_shift - a_shift;
        let (r_hi, rest) = scratch.split_at_mut(m);
        let (r_lo, rest) = rest.split_at_mut(m);
        let (g_hi, rest) = rest.split_at_mut(n);
        let (g_lo, rest) = rest.split_at_mut(n);
        let (modes, x) = rest.split_at_mut(n);
        for (j, xj) in x.iter_mut().enumerate() {
            *xj = shifted(out[(j, 0)], x_shift)?;
        }

        for i in 0..m {
            let mut acc = ExactAccumulator::new();
            acc.add(shifted(b[(i, 0)], b_shift)?);
            for (j, &xj) in x.iter().enumerate() {
                add_exact_product(&mut acc, -shifted(a[(i, j)], a_shift)?, xj)?;
            }
            (r_hi[i], r_lo[i]) = split(acc)?;
        }
        if r_hi.iter().all(|&ri| ri == 0.0) {
            return None;
        }

        // The gradient g = Aᵀ(b - Ax) vanishes at the optimum even with noise.
        // Keep both parts of r and g through the Vᵀ projection. A single
        // rounded residual can erase the signal in a small singular mode.
        for j in 0..n {
            let mut acc = ExactAccumulator::new();
            for i in 0..m {
                let entry = shifted(a[(i, j)], a_shift)?;
                add_exact_product(&mut acc, entry, r_hi[i])?;
                add_exact_product(&mut acc, entry, r_lo[i])?;
            }
            (g_hi[j], g_lo[j]) = split(acc)?;
        }
        // Apply V Σ^-2 Vᵀ as a preconditioner. All singular directions
        // passed both rank checks. Never invert a truncated direction.
        for (k, mode) in modes.iter_mut().enumerate() {
            let mut acc = ExactAccumulator::new();
            for j in 0..n {
                add_exact_product(&mut acc, self.v[(j, k)], g_hi[j])?;
                add_exact_product(&mut acc, self.v[(j, k)], g_lo[j])?;
            }
            let s = shifted(self.s[k], a_shift)?;
            let z = acc.finalize_checked()?;
            *mode = z / s / s;
            if z != 0.0 && !mode.is_normal() {
                return None;
            }
        }
        let mut changed = false;
        for (j, xj) in x.iter_mut().enumerate() {
            let mut acc = ExactAccumulator::new();
            acc.add(*xj);
            for (k, &q) in modes.iter().enumerate() {
                add_exact_product(&mut acc, self.v[(j, k)], q)?;
            }
            let next = acc.finalize_checked()?;
            changed |= *xj != next;
            *xj = next;
        }
        if !changed {
            return None;
        }

        // Use the actual rounded candidate, including the rounding of x + dx.
        // Accumulate both products so no low bits of x_new - x are lost.
        let mut change = CostChange::default();
        for i in 0..m {
            let mut displacement = ExactAccumulator::new();
            for (j, &next) in x.iter().enumerate() {
                let old = shifted(out[(j, 0)], x_shift)?;
                if next != old {
                    let entry = shifted(a[(i, j)], a_shift)?;
                    add_exact_product(&mut displacement, entry, next)?;
                    add_exact_product(&mut displacement, -entry, old)?;
                }
            }
            change.add((r_hi[i], r_lo[i]), split(displacement)?)?;
        }
        if !change.decreases()? {
            return None;
        }
        for xj in x.iter_mut() {
            *xj = shifted(*xj, -x_shift)?;
        }
        Some(x)
    }
}

#[cfg(test)]
mod tests {
    use super::CostChange;
    use crate::pow2_f64;

    #[test]
    fn cost_change_detects_sub_ulp_drops_and_rejects_ambiguous_signs() {
        // The high parts alone would indicate no change when t = 2r.
        // Here (1 + lo)^2 and (-1 + lo)^2 round to the same binary64.
        let lo = pow2_f64(-70);
        assert_eq!((1.0 + lo).powi(2), (-1.0 + lo).powi(2));
        for (low, accepted) in [
            (lo, true),
            (-lo, false),
            (0.0, false),
            (pow2_f64(-104), false),
        ] {
            let mut cost = CostChange::default();
            cost.add((1.0, low), (2.0, 0.0)).unwrap();
            assert_eq!(cost.decreases(), Some(accepted));
        }

        // An isolated tiny movement can still be certified even with large noise.
        let mut cost = CostChange::default();
        cost.add((1.0, 0.0), (pow2_f64(-130), 0.0)).unwrap();
        assert_eq!(cost.decreases(), Some(true));
        let mut cost = CostChange::default();
        assert!(cost.add((1.0, 0.0), (pow2_f64(-600), 0.0)).is_none());
    }
}
