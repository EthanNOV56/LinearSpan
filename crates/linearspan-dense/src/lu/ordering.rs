//! Verified static row ordering for a permuted column-dominant matrix.
use std::sync::Mutex;

use linearspan_blas::blas1::with_fma;
use linearspan_core::{Par, execute_chunks};

use super::LU_NB;

// A strictly dominant column has an entry above half the 1-norm.
// Floating-point comparison only proposes an order. An infinite or
// NaN sum selects nothing, so the ordinary input validator runs.
#[inline(always)]
fn candidate(col: &[f64]) -> Option<usize> {
    const LANES: usize = 16;
    let mut sums = [0.; LANES];
    let (blocks, tail) = col.as_chunks::<LANES>();
    for b in blocks {
        for i in 0..LANES {
            sums[i] += b[i].abs();
        }
    }
    let tail_sum = tail.iter().map(|v| v.abs()).sum::<f64>();
    let half = (sums.iter().sum::<f64>() + tail_sum) * 0.5;
    // A candidate must belong to a lane whose sum also exceeds half.
    // The converse need not hold. Test the entry itself before proposing
    // a row and still verify every pivot during factorization.
    if tail_sum > half {
        return tail
            .iter()
            .position(|x| x.abs() > half)
            .map(|i| blocks.len() * LANES + i);
    }
    let lane = sums.iter().position(|&v| v > half)?;
    blocks
        .iter()
        .position(|b| b[lane].abs() > half)
        .map(|i| i * LANES + lane)
}

// Mark each visited destination by adding n. The index slice itself
// fits in isize::MAX bytes, so every marked index fits in usize.
// A chain entering a previous cycle or its own middle is not bijective.
// Failed proposals are overwritten by ordinary partial pivoting.
fn parity(order: &mut [usize]) -> Option<f64> {
    let n = order.len();
    if order.iter().any(|&row| row >= n) {
        return None;
    }
    let mut sign = 1.;
    for start in 0..n {
        if order[start] >= n {
            continue;
        }
        let mut j = start;
        sign = -sign;
        while order[j] < n {
            let next = order[j];
            order[j] += n;
            sign = -sign;
            j = next;
        }
        if j != start {
            return None;
        }
    }
    for row in order {
        *row -= n;
    }
    Some(sign)
}

/// Propose a bijective row permutation for an owned input copy. Skip
/// the full scan when the first column lacks an off-diagonal candidate.
/// The output permutation also serves as the planning buffer.
pub(super) fn predict(src: &[f64], order: &mut [usize], par: Par) -> Option<f64> {
    let n = order.len();
    // Once half a panel is active, folding a verified row permutation
    // into the copy can pay for the scan even without a Schur update.
    if n < LU_NB / 2 || candidate(&src[..n])? == 0 {
        return None;
    }
    let scan = |data: &[f64], indices: &mut [usize]| {
        with_fma(
            #[inline(always)]
            || {
                for (slot, col) in indices.iter_mut().zip(data.chunks_exact(n)) {
                    *slot = candidate(col).unwrap_or(usize::MAX);
                    // The sentinel already forces parity() to reject this
                    // proposal. The unused suffix is overwritten on replay.
                    if *slot == usize::MAX {
                        break;
                    }
                }
            },
        );
    };
    let workers = par.partition_budget().min(32);
    if n < super::update::PARALLEL_STAGE_MIN || workers == 1 {
        scan(src, order);
    } else {
        let width = n.div_ceil(2 * workers);
        let tasks = Mutex::new(src.chunks(n * width).zip(order.chunks_mut(width)));
        let next = || tasks.lock().unwrap_or_else(|e| e.into_inner()).next();
        execute_chunks(par, workers, 1, |_, _| {
            while let Some((input, output)) = next() {
                scan(input, output);
            }
        });
    }
    parity(order)
}

#[cfg(test)]
mod tests {
    use super::{candidate, parity};

    #[test]
    fn a_dominant_lane_still_needs_a_dominant_entry() {
        let mut col = [0.; 103];
        for i in 0..col.len() {
            col[i] = -1.;
            assert_eq!(candidate(&col), Some(i));
            col[i] = 0.;
        }
        // Same lane and then same short tail. Neither pair may pick a row.
        for (i, j) in [(1, 81), (96, 102)] {
            col[i] = 1.;
            col[j] = -1.;
            assert_eq!(candidate(&col), None);
            col[i] = f64::NAN;
            assert_eq!(candidate(&col), None);
            col[i] = f64::INFINITY;
            assert_eq!(candidate(&col), None);
            col[i] = 0.;
            col[j] = 0.;
        }
    }

    #[test]
    fn cycles_restore_indices_and_reject_collisions() {
        for (mut order, expected) in [
            ([1, 2, 0, 3, 4], 1.),
            ([1, 0, 4, 2, 3], -1.),
            ([0, 1, 2, 3, 4], 1.),
        ] {
            let original = order;
            assert_eq!(parity(&mut order), Some(expected));
            assert_eq!(order, original);
        }
        for mut invalid in [[1, 1, 2], [1, 0, 1], [1, usize::MAX, 0]] {
            assert_eq!(parity(&mut invalid), None);
        }
    }
}
