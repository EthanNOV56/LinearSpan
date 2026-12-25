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
            let (col_stats, row_stats) = if let Some(flat) = h.as_ref().try_as_col_major_slice() {
                let accum = |mut lo: i32, mut hi: i32, mut norm: f64, v: f64| {
                    let a = v.abs();
                    if a != 0.0 {
                        let e = ilog2_floor_pos(a);
                        lo = lo.min(e);
                        if hi == i32::MIN {
                            hi = e;
                            norm = scale_by_pow2_exp(a, -e);
                        } else if e <= hi {
                            norm += scale_by_pow2_exp(a, -hi);
                        } else {
                            norm = scale_by_pow2_exp(norm, hi - e) + scale_by_pow2_exp(a, -e);
                            hi = e;
                        }
                    }
                    (lo, hi, norm)
                };
                let col_slice = &flat[i * n + ilo..i * n + ihi];
                let mut cl = i32::MAX;
                let mut ch = i32::MIN;
                let mut cn = 0.0_f64;
                for (off, &v) in col_slice.iter().enumerate() {
                    if ilo + off != i {
                        (cl, ch, cn) = accum(cl, ch, cn, v);
                    }
                }
                let mut rl = i32::MAX;
                let mut rh = i32::MIN;
                let mut rn = 0.0_f64;
                if ch != i32::MIN {
                    for k in ilo..ihi {
                        if k != i {
                            (rl, rh, rn) = accum(rl, rh, rn, flat[k * n + i]);
                        }
                    }
                }
                (
                    (ch != i32::MIN).then_some((cl, ch, cn)),
                    (rh != i32::MIN).then_some((rl, rh, rn)),
                )
            } else {
                let range_and_norm = |row: bool| {
                    let mut lo = i32::MAX;
                    let mut hi = i32::MIN;
                    let mut norm = 0.0_f64;
                    for k in ilo..ihi {
                        if i == k {
                            continue;
                        }
                        let a = if row {
                            h[(i, k)].abs()
                        } else {
                            h[(k, i)].abs()
                        };
                        if a != 0.0 {
                            let e = ilog2_floor_pos(a);
                            lo = lo.min(e);
                            if hi == i32::MIN {
                                hi = e;
                                norm = scale_by_pow2_exp(a, -e);
                            } else if e <= hi {
                                norm += scale_by_pow2_exp(a, -hi);
                            } else {
                                norm = scale_by_pow2_exp(norm, hi - e) + scale_by_pow2_exp(a, -e);
                                hi = e;
                            }
                        }
                    }
                    (hi != i32::MIN).then_some((lo, hi, norm))
                };
                (range_and_norm(false), range_and_norm(true))
            };
            let (Some((cl, ch, cn)), Some((rl, rh, rn))) = (col_stats, row_stats) else {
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
    const ABS_MASK: u64 = 0x7fff_ffff_ffff_ffff;
    let mut min_bits = u64::MAX;
    let mut max_bits = 0_u64;
    let n = h.nrows();
    if let Some(flat) = h.as_ref().try_as_col_major_slice() {
        for j in lo..hi {
            for &v in &flat[j * n + lo..j * n + hi] {
                let b = v.to_bits() & ABS_MASK;
                if b != 0 {
                    min_bits = min_bits.min(b);
                    max_bits = max_bits.max(b);
                }
            }
        }
    } else {
        for j in lo..hi {
            for i in lo..hi {
                let b = h[(i, j)].to_bits() & ABS_MASK;
                if b != 0 {
                    min_bits = min_bits.min(b);
                    max_bits = max_bits.max(b);
                }
            }
        }
    }
    if max_bits == 0 {
        return 0;
    }
    let min = ilog2_floor_pos(f64::from_bits(min_bits));
    let max = ilog2_floor_pos(f64::from_bits(max_bits));
    let shift = centered_spectrum_shift(min, max);
    // The direct 1x1 and 2x2 solvers already handle large exponents.
    // Shifting them down could erase a small, representable root from
    // cancellation in the determinant even when every input survives.
    if shift < 0 && short_blocks(h, lo, hi) {
        return 0;
    }
    if shift != 0 {
        if let Some(flat) = h.as_mut().try_as_col_major_slice_mut() {
            for j in lo..hi {
                for slot in &mut flat[j * n + lo..j * n + hi] {
                    *slot = scale_by_pow2_exp(*slot, shift);
                }
            }
        } else {
            for j in lo..hi {
                for i in lo..hi {
                    h[(i, j)] = scale_by_pow2_exp(h[(i, j)], shift);
                }
            }
        }
    }
    shift
}
