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
    let mut sums = [0.; 8];
    let (blocks, tail) = col.as_chunks::<8>();
    for b in blocks {
        for i in 0..8 {
            sums[i] += b[i].abs();
        }
    }
    let half = (sums.iter().sum::<f64>() + tail.iter().map(|v| v.abs()).sum::<f64>()) * 0.5;
    col.iter().position(|v| v.abs() > half)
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

fn columns<T: Send>(
    par: Par,
    n: usize,
    src: &[f64],
    dst: &mut [T],
    f: impl Fn(&[f64], &mut [T]) + Sync,
) {
    let workers = par.partition_budget().min(32);
    if n < 4 * LU_NB || workers == 1 {
        f(src, dst);
        return;
    }
    let width = n.div_ceil(2 * workers);
    let stride = dst.len() / n;
    let tasks = Mutex::new(src.chunks(n * width).zip(dst.chunks_mut(stride * width)));
    let next = || tasks.lock().unwrap_or_else(|e| e.into_inner()).next();
    execute_chunks(par, workers, 1, |_, _| {
        while let Some((input, output)) = next() {
            f(input, output);
        }
    });
}

/// Fold a bijective row permutation into the owned input copy. Skip
/// the full scan when the first column lacks an off-diagonal candidate.
/// The output permutation also serves as the planning buffer.
pub(super) fn prepare(src: &[f64], dst: &mut [f64], order: &mut [usize], par: Par) -> Option<f64> {
    let n = order.len();
    if n < 2 * LU_NB || candidate(&src[..n])? == 0 {
        return None;
    }
    columns(par, n, src, order, |data, indices| {
        with_fma(
            #[inline(always)]
            || {
                for (slot, col) in indices.iter_mut().zip(data.chunks_exact(n)) {
                    *slot = candidate(col).unwrap_or(usize::MAX);
                }
            },
        );
    });
    let sign = parity(order)?;
    columns(par, n, src, dst, |data, out| {
        for (col, target) in data.chunks_exact(n).zip(out.chunks_exact_mut(n)) {
            for (to, &i) in target.iter_mut().zip(order.iter()) {
                *to = col[i];
            }
        }
    });
    Some(sign)
}

#[cfg(test)]
mod tests {
    use super::parity;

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
