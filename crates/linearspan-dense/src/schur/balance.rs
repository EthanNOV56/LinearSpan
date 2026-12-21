//! Permutation isolation and exact binary scaling for the active Schur block.

use crate::{centered_spectrum_shift, ilog2_floor_pos, scale_by_pow2_exp};
use linearspan_core::Mat;

/// Maximum iterative sweeps in Osborne power-of-two diagonal balancing.
const MAX_OSBORNE_SWEEPS: usize = 30;

/// Minimum reduction factor (`0.95`, matching LAPACK `dgebal`) required to accept a balancing step.
const OSBORNE_ACCEPT_FACTOR: f64 = 0.95;

/// Swap rows `i` and `j` and columns `i` and `j` of `h` across `0..n` (exact permutation
/// similarity transformation $P^\top H P$).
fn symmetric_perm_swap(h: &mut Mat<f64>, i: usize, j: usize) {
    if i == j {
        return;
    }
    let n = h.nrows();
    for col in 0..n {
        let tmp = h[(i, col)];
        h[(i, col)] = h[(j, col)];
        h[(j, col)] = tmp;
    }
    for row in 0..n {
        let tmp = h[(row, i)];
        h[(row, i)] = h[(row, j)];
        h[(row, j)] = tmp;
    }
}

pub(super) fn upper_hessenberg(h: &Mat<f64>, lo: usize, hi: usize) -> bool {
    (lo..hi).all(|j| (j + 2..hi).all(|i| h[(i, j)] == 0.0))
}

fn short_blocks(h: &Mat<f64>, lo: usize, hi: usize) -> bool {
    upper_hessenberg(h, lo, hi)
        && (lo + 2..hi).all(|i| h[(i, i - 1)] == 0.0 || h[(i - 1, i - 2)] == 0.0)
}

pub(crate) struct Balance {
    pub(super) perm: Vec<usize>,
    pub(super) powers: Vec<i32>,
}

impl Balance {
    pub(crate) fn new() -> Self {
        Self {
            perm: Vec::new(),
            powers: Vec::new(),
        }
    }

    pub(super) fn reset(&mut self, n: usize) -> linearspan_core::Result<()> {
        crate::reuse::resize(&mut self.perm, n, 0)?;
        for (idx, slot) in self.perm.iter_mut().enumerate() {
            *slot = idx;
        }
        crate::reuse::resize(&mut self.powers, n, 0)?;
        self.powers.fill(0);
        Ok(())
    }
}

/// Isolate zero-off-diagonal rows/columns via permutation similarity and balance the irreducible
/// core `ilo..ihi` in place via exact power-of-two diagonal similarity (`LAPACK dgebal`).
///
/// Every accepted update preserves all input mantissa bits, including subnormals.
pub(super) fn osborne_balance_in_place(
    h: &mut Mat<f64>,
    mut balance: Option<&mut Balance>,
) -> (usize, usize) {
    let n = h.nrows();
    let mut ilo = 0_usize;
    let mut ihi = n;

    // Exactly separated pairs do not need a nonorthogonal similarity.
    if short_blocks(h, 0, n) {
        return (ilo, ihi);
    }
    // Phase 1a: Deflate rows in `ilo..ihi` whose off-diagonal entries in `ilo..ihi` are all zero.
    loop {
        let mut isolated_row = None;
        for i in (ilo..ihi).rev() {
            let all_zero = (ilo..ihi).all(|j| j == i || h[(i, j)] == 0.0);
            if all_zero {
                isolated_row = Some(i);
                break;
            }
        }
        if let Some(r_idx) = isolated_row {
            symmetric_perm_swap(h, r_idx, ihi - 1);
            if let Some(b) = balance.as_deref_mut() {
                b.perm.swap(r_idx, ihi - 1);
            }
            ihi -= 1;
            if ihi <= ilo + 1 {
                return (ilo, ihi);
            }
        } else {
            break;
        }
    }

    // Phase 1b: Deflate columns in `ilo..ihi` whose off-diagonal entries in `ilo..ihi` are all zero.
    loop {
        let mut isolated_col = None;
        for j in ilo..ihi {
            let all_zero = (ilo..ihi).all(|i| i == j || h[(i, j)] == 0.0);
            if all_zero {
                isolated_col = Some(j);
                break;
            }
        }
        if let Some(c_idx) = isolated_col {
            symmetric_perm_swap(h, c_idx, ilo);
            if let Some(b) = balance.as_deref_mut() {
                b.perm.swap(c_idx, ilo);
            }
            ilo += 1;
            if ihi <= ilo + 1 {
                return (ilo, ihi);
            }
        } else {
            break;
        }
    }

    // Phase 2. Normalize row and column sums separately before
    // comparing their exponents. This also covers ratios above f64::MAX.
    if ihi <= ilo + 2 {
        return (ilo, ihi);
    }
    for _ in 0..MAX_OSBORNE_SWEEPS {
        let mut changed = false;
        for i in ilo..ihi {
            let range_and_norm = |row: bool| {
                let value = |k: usize| {
                    if row {
                        h[(i, k)].abs()
                    } else {
                        h[(k, i)].abs()
                    }
                };
                let mut lo = i32::MAX;
                let mut hi = i32::MIN;
                for k in ilo..ihi {
                    if i != k && value(k) != 0.0 {
                        let e = ilog2_floor_pos(value(k));
                        lo = lo.min(e);
                        hi = hi.max(e);
                    }
                }
                if hi == i32::MIN {
                    return None;
                }
                let norm: f64 = (ilo..ihi)
                    .filter(|&k| k != i)
                    .map(|k| scale_by_pow2_exp(value(k), -hi))
                    .sum();
                Some((lo, hi, norm))
            };
            let (Some((cl, ch, cn)), Some((rl, rh, rn))) =
                (range_and_norm(false), range_and_norm(true))
            else {
                continue;
            };
            // Keep every finite nonzero exactly representable. A subnormal
            // component may be enlarged, but is never shifted down.
            let lower = (rh - 1023).max((-1022 - cl).min(0));
            let upper = (1023 - ch).min((rl + 1022).max(0));
            let mut f = ((rh + ilog2_floor_pos(rn)) - (ch + ilog2_floor_pos(cn))).div_euclid(2);
            let ref_exp = (ch + f).max(rh - f);
            if scale_by_pow2_exp(cn, ch + f - ref_exp + 1) < scale_by_pow2_exp(rn, rh - f - ref_exp)
            {
                f += 1;
            }
            f = f.clamp(lower, upper);
            let e = ch.max(rh);
            let old = scale_by_pow2_exp(cn, ch - e) + scale_by_pow2_exp(rn, rh - e);
            let new = scale_by_pow2_exp(cn, ch + f - e) + scale_by_pow2_exp(rn, rh - f - e);
            if f != 0 && new < OSBORNE_ACCEPT_FACTOR * old {
                changed = true;
                if let Some(b) = balance.as_deref_mut() {
                    b.powers[i] += f;
                }
                for k in ilo..ihi {
                    if k != i {
                        h[(k, i)] = scale_by_pow2_exp(h[(k, i)], f);
                        h[(i, k)] = scale_by_pow2_exp(h[(i, k)], -f);
                    }
                }
            }
        }
        if !changed {
            break;
        }
    }
    (ilo, ihi)
}

/// Center the nonzero spectrum without losing any input bits, even
/// when the data include both f64::MAX and the least subnormal.
pub(super) fn prescale(h: &mut Mat<f64>, lo: usize, hi: usize) -> i32 {
    let mut min = i32::MAX;
    let mut max = i32::MIN;
    for j in lo..hi {
        for i in lo..hi {
            if h[(i, j)] != 0.0 {
                let e = ilog2_floor_pos(h[(i, j)]);
                min = min.min(e);
                max = max.max(e);
            }
        }
    }
    if max == i32::MIN {
        return 0;
    }
    let shift = centered_spectrum_shift(min, max);
    // The direct 1x1 and 2x2 solvers already handle large exponents.
    // Shifting them down could erase a small, representable root from
    // cancellation in the determinant even when every input survives.
    if shift < 0 && short_blocks(h, lo, hi) {
        return 0;
    }
    if shift != 0 {
        for j in lo..hi {
            for i in lo..hi {
                h[(i, j)] = scale_by_pow2_exp(h[(i, j)], shift);
            }
        }
    }
    shift
}
