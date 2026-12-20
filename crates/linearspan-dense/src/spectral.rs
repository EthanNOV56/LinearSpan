//! Scratch storage and disjoint work shared by the two dense spectral factorizations.

use linearspan_blas::blas3::gemm_workspace_bytes;
use linearspan_blas::{
    apply_block_householder_left_in_place, block_householder_workspace_bytes,
    build_block_householder_t,
};
use linearspan_core::{Error, MatMut, MatRef, Par, Result, Workspace, execute_chunks};
use std::sync::Mutex;

const MAX_PARTS: usize = 8;
// SVD and small thread pools wait for a full secular panel.
pub(crate) const MIN_SECULAR_COLS: usize = 192;

// The input was already checked. In an exponent range too wide to
// scale down, even the norm of a finite column can overflow. Stop
// before a bad reflector can contaminate a panel or either basis.
#[inline]
pub(crate) fn checked_reflector((beta, tau): (f64, f64)) -> Result<(f64, f64)> {
    if beta.is_finite() && tau.is_finite() {
        Ok((beta, tau))
    } else {
        Err(Error::NumericalInstability {
            detail: "non-finite Householder reflector during spectral reduction".to_owned(),
        })
    }
}

// Only use after the original matrix has passed input validation.
// A non-finite argument reported by a nested kernel was generated here.
pub(crate) fn internal_error(error: Error) -> Error {
    match error {
        Error::NonFiniteInput { name, index } => Error::NumericalInstability {
            detail: format!("non-finite spectral intermediate {name}[{index}]"),
        },
        other => other,
    }
}

/// Smallest nonzero magnitude and largest magnitude of a matrix
/// already checked for finiteness. All-zero matrices return (infinity, 0).
pub(crate) fn magnitude_bounds(a: MatRef<'_, f64>) -> (f64, f64) {
    // Only the smallest nonzero and largest magnitudes determine the
    // exponent window. Defer exponent extraction until after the scan.
    let mut min_nonzero = f64::INFINITY;
    let mut max_abs = 0.0_f64;
    let inspect = |value: f64, lo: &mut f64, hi: &mut f64| {
        let magnitude = value.abs();
        if (magnitude != 0.0) & (magnitude < *lo) {
            *lo = magnitude;
        }
        if magnitude > *hi {
            *hi = magnitude;
        }
    };
    if let Some(packed) = a
        .try_as_col_major_slice()
        .or_else(|| a.try_as_row_major_slice())
    {
        // Independent magnitude ranges on validated input. Reduce
        // extrema once per matrix, keeping zero out of the lower bound.
        let (rows, tail) = packed.as_chunks::<8>();
        let mut lo = [f64::INFINITY; 8];
        let mut hi = [0.0; 8];
        for row in rows {
            for i in 0..8 {
                inspect(row[i], &mut lo[i], &mut hi[i]);
            }
        }
        min_nonzero = lo.into_iter().fold(min_nonzero, f64::min);
        max_abs = hi.into_iter().fold(max_abs, f64::max);
        for &x in tail {
            inspect(x, &mut min_nonzero, &mut max_abs);
        }
    } else {
        for j in 0..a.ncols() {
            for i in 0..a.nrows() {
                inspect(a[(i, j)], &mut min_nonzero, &mut max_abs);
            }
        }
    }
    (min_nonzero, max_abs)
}

/// Evaluate one side of a shifted secular root. The two sides have opposite
/// signs, so keep them separate until the caller combines their sums.
#[inline]
pub(crate) fn secular_terms(
    shifted: &[f64],
    weights: &[f64],
    tau: f64,
    squared: Option<(&[f64], f64)>,
) -> (f64, f64) {
    let weights = &weights[..shifted.len()];
    // Deflation discards tiny couplings before either solver normalizes
    // its weights. With z a remaining weight and d a signed gap, reuse
    // r = z/d to accumulate z*r and r². For SVD, d is the factored
    // difference of squares, preserving the shifted distance to a pole.
    // Four fixed lanes shorten the same-sign sums for all thread budgets.
    let poles = squared.map_or(shifted, |(poles, _)| &poles[..shifted.len()]);
    linearspan_blas::blas1::with_fma(
        #[inline(always)]
        || {
            let gap = |x: f64, pole: f64| {
                let d = x - tau;
                match squared {
                    Some((_, sigma)) => d * (pole + sigma),
                    None => d,
                }
            };
            let (shifts, shifts_tail) = shifted.as_chunks::<4>();
            let (weights, weights_tail) = weights.as_chunks::<4>();
            let (poles, poles_tail) = poles.as_chunks::<4>();
            let mut value = [0.0; 4];
            let mut derivative = [0.0; 4];
            for ((x, z), d) in shifts.iter().zip(weights).zip(poles) {
                for i in 0..4 {
                    let ratio = z[i] / gap(x[i], d[i]);
                    value[i] = ratio.mul_add(z[i], value[i]);
                    derivative[i] = ratio.mul_add(ratio, derivative[i]);
                }
            }
            let sum = |a: [f64; 4]| (a[0] + a[1]) + (a[2] + a[3]);
            let (mut value, mut derivative) = (sum(value), sum(derivative));
            for ((&x, &z), &d) in shifts_tail.iter().zip(weights_tail).zip(poles_tail) {
                let ratio = z / gap(x, d);
                value = ratio.mul_add(z, value);
                derivative = ratio.mul_add(ratio, derivative);
            }
            (value, derivative)
        },
    )
}

fn parts(par: Par) -> usize {
    if cfg!(feature = "rayon") {
        par.partition_budget().min(MAX_PARTS)
    } else {
        1
    }
}

/// Split paired, column-major secular outputs without splitting any reduction.
/// The permutation workspace is available as disjoint temporary storage before
/// child vectors are gathered for the half-block GEMMs.
pub(crate) fn secular_columns<T: Send>(
    par: Par,
    min_columns: usize,
    columns: usize,
    mut first: &mut [T],
    mut second: &mut [f64],
    mut scratch: &mut [f64],
    op: impl Fn(usize, &mut [T], &mut [f64], &mut [f64]) -> Result<()> + Sync,
) -> Result<()> {
    let count = parts(par);
    if columns < min_columns || count == 1 {
        return op(0, first, second, scratch);
    }
    let rows_first = first.len() / columns;
    let rows_second = second.len() / columns;
    let temporary = scratch.len() / count;
    let mut jobs = [const { None }; MAX_PARTS];
    let mut start = 0;
    for (idx, job) in jobs[..count].iter_mut().enumerate() {
        let width = columns / count + usize::from(idx < columns % count);
        let (a, next_a) = first.split_at_mut(width * rows_first);
        let (b, next_b) = second.split_at_mut(width * rows_second);
        let (tmp, next_tmp) = scratch.split_at_mut(temporary);
        *job = Some((start, a, b, tmp));
        (first, second, scratch) = (next_a, next_b, next_tmp);
        start += width;
    }
    parallel_segments(par, &mut jobs[..count], 2, |_, group| {
        for (start, a, b, tmp) in group.iter_mut().flatten() {
            op(*start, a, b, tmp)?;
        }
        Ok(())
    })
}

/// Each D&C merge stages its permuted child basis in an n-square buffer, keeps
/// one or two active-square secular matrices, then performs half-height GEMMs.
/// U and V reuse the same permutation buffer in separate passes.
pub(crate) fn merge_bytes(n: usize, active: usize, sides: usize, par: Par) -> Result<usize> {
    let overflow = || Error::AllocationFailed {
        bytes: usize::MAX,
        align: 64,
    };
    let perm = Workspace::bytes_for::<f64>(n.checked_mul(n).ok_or_else(overflow)?)?;
    let secular = Workspace::bytes_for::<f64>(active.checked_mul(active).ok_or_else(overflow)?)?;
    let gemm = gemm_workspace_bytes(n / 2 + 1, active, active, par)?;
    secular
        .checked_mul(sides)
        .and_then(|b| b.checked_add(perm))
        .and_then(|b| b.checked_add(gemm))
        .ok_or_else(overflow)
}

/// Hand independent outputs to workers. Each output keeps its complete
/// reduction in the serial order. Report errors in ascending output order.
pub(crate) fn parallel_segments<T: Send>(
    par: Par,
    output: &mut [T],
    min_len: usize,
    op: impl Fn(usize, &mut [T]) -> Result<()> + Sync,
) -> Result<()> {
    let parts = parts(par);
    if parts == 1 || output.len() < min_len {
        return op(0, output);
    }
    let width = output.len().div_ceil(parts).max(1);
    // A short list can already contain partitioned jobs. Rounding two
    // jobs up to four would serialize four jobs on a two-worker pool.
    let width = if width > 1 && output.len() > MAX_PARTS {
        width.next_multiple_of(4)
    } else {
        width
    };
    let count = output.len().div_ceil(width);
    // Each lock is acquired by exactly one worker. The split borrows and the
    // result slots stay on the caller's stack, even inside the panel loop.
    let mut slots: [Mutex<(&mut [T], Result<()>)>; MAX_PARTS] =
        [const { Mutex::new((&mut [], Ok(()))) }; MAX_PARTS];
    for (slot, chunk) in slots.iter_mut().zip(output.chunks_mut(width)) {
        slot.get_mut().unwrap_or_else(|err| err.into_inner()).0 = chunk;
    }
    execute_chunks(par, count, 1, |start, end| {
        for (offset, slot) in slots[start..end].iter().enumerate() {
            let mut job = slot.lock().unwrap_or_else(|err| err.into_inner());
            job.1 = op((start + offset) * width, job.0);
        }
    });
    for slot in slots.into_iter().take(count) {
        slot.into_inner().unwrap_or_else(|err| err.into_inner()).1?;
    }
    Ok(())
}

// A 1024 x 192 basis slab occupies 1.5 MiB. Walk all blocks of one slab
// while it is hot. Cap both the working set and each worker's packing space.
const WY_SLAB: usize = 192;

/// Precompute triangular factors only if there are multiple slabs or workers.
pub(crate) fn slab_wy(n: usize, par: Par) -> bool {
    n >= 2 * WY_SLAB || (n >= 256 && parts(par) > 1)
}

/// Per-slab storage reused for every block and both singular vector bases.
#[derive(Default)]
pub(crate) struct WyScratch([Workspace; MAX_PARTS]);

impl WyScratch {
    /// Allocate per-partition scratch on the caller's thread before
    /// borrowing distinct slabs. Used even on a zero-input warmup.
    pub(crate) fn prepare(&mut self, rows: usize, n: usize, nb: usize, par: Par) -> Result<usize> {
        let nworkers = parts(par).min(n.div_ceil(64)).max(1);
        let width = n.div_ceil(nworkers).min(WY_SLAB);
        let capacity = block_householder_workspace_bytes(rows, nb.min(rows), width, Par::Seq)?;
        for worker in &mut self.0[..nworkers] {
            worker.preallocate(capacity)?;
        }
        Ok(nworkers)
    }

    /// Apply a sequence of compact-WY blocks to a dense reduced basis. All worker
    /// slabs share the same precomputed triangular factors, and each worker walks
    /// every block of its own columns before returning to the pool.
    pub(crate) fn apply(
        &mut self,
        factors: MatRef<'_, f64>,
        taus: &[f64],
        basis: MatMut<'_, f64>,
        nb: usize,
        par: Par,
        ws: &mut Workspace,
    ) -> Result<()> {
        let rows = basis.nrows();
        let n = basis.ncols();
        if nb == 0 {
            return Err(Error::InvalidInput {
                detail: "compact-WY block width must be positive".to_owned(),
            });
        }
        if n == 0 || taus.is_empty() {
            return Ok(());
        }
        let blocks = taus.len().div_ceil(nb);
        let nworkers = self.prepare(rows, n, nb, par)?;
        let overflow = || Error::AllocationFailed {
            bytes: usize::MAX,
            align: 64,
        };
        let (buf, _) = ws.try_alloc::<f64>(nb.checked_mul(taus.len()).ok_or_else(overflow)?)?;
        let mut triangular = MatMut::from_col_major_slice_mut(buf, nb, taus.len())?;
        for idx in 0..blocks {
            let start = idx * nb;
            let kb = nb.min(taus.len() - start);
            let v = factors.submatrix(start, start, rows - start, kb)?;
            let t = triangular.reborrow_mut().submatrix_mut(0, start, kb, kb)?;
            build_block_householder_t(v, &taus[start..start + kb], t, &mut self.0[0])?;
        }
        let triangular = triangular.as_ref();
        self.apply_precomputed_with_workers(
            factors,
            triangular,
            taus.len(),
            basis,
            nb,
            nworkers,
            par,
        )
    }

    /// Apply a sequence of already-built compact-WY triangular blocks (`triangular` of shape
    /// `nb x k`, where `k = triangular.ncols()`) to `basis` in cache-hot column slabs.
    pub(crate) fn apply_precomputed(
        &mut self,
        factors: MatRef<'_, f64>,
        triangular: MatRef<'_, f64>,
        basis: MatMut<'_, f64>,
        nb: usize,
        par: Par,
    ) -> Result<()> {
        let rows = basis.nrows();
        let n = basis.ncols();
        let k = triangular.ncols();
        if nb == 0 {
            return Err(Error::InvalidInput {
                detail: "compact-WY block width must be positive".to_owned(),
            });
        }
        if n == 0 || k == 0 {
            return Ok(());
        }
        let nworkers = self.prepare(rows, n, nb, par)?;
        self.apply_precomputed_with_workers(factors, triangular, k, basis, nb, nworkers, par)
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "Shared internal slab runner takes precomputed factors, basis, and worker count."
    )]
    fn apply_precomputed_with_workers(
        &mut self,
        factors: MatRef<'_, f64>,
        triangular: MatRef<'_, f64>,
        k: usize,
        basis: MatMut<'_, f64>,
        nb: usize,
        nworkers: usize,
        par: Par,
    ) -> Result<()> {
        let rows = basis.nrows();
        let n = basis.ncols();
        let blocks = k.div_ceil(nb);
        let mut splits = [const { None }; MAX_PARTS];
        let mut remaining = basis;
        for (idx, (slot, worker)) in splits[..nworkers]
            .iter_mut()
            .zip(self.0.iter_mut())
            .enumerate()
        {
            let width = n / nworkers + usize::from(idx < n % nworkers);
            let (slab, tail) = remaining.split_at_col_mut(width)?;
            *slot = Some((slab, worker));
            remaining = tail;
        }
        parallel_segments(par, &mut splits[..nworkers], 2, |_, group| {
            for (part, worker) in group.iter_mut().flatten() {
                for col in (0..part.ncols()).step_by(WY_SLAB) {
                    let width = (part.ncols() - col).min(WY_SLAB);
                    let mut tile = part.reborrow_mut().subcols_mut(col, width)?;
                    for idx in (0..blocks).rev() {
                        let start = idx * nb;
                        let kb = nb.min(k - start);
                        let v = factors.submatrix(start, start, rows - start, kb)?;
                        let t = triangular.submatrix(0, start, kb, kb)?;
                        let slab = tile.reborrow_mut().subrows_mut(start, rows - start)?;
                        apply_block_householder_left_in_place(v, t, slab, Par::Seq, worker)?;
                    }
                }
            }
            Ok(())
        })
    }
}

#[cfg(test)]
mod tests {
    use super::{Error, Par, Workspace, merge_bytes};
    use crate::{svd::bidiag_svd_dc, symeig::tridiag_eig_dc};
    use linearspan_core::Mat;

    #[test]
    fn symmetric_secular_value_and_derivative_match_dyadic_sums_on_both_sides() {
        // With gaps ±2^(i-60) and |z_i| = 2^(i-46), each derivative
        // term is 2^28 and each value is ±2^(i-32). Start at a pole
        // shifted to zero and cover every lane and scalar remainder.
        let z: [_; 15] = std::array::from_fn(|i| {
            let magnitude = crate::pow2_f64(i as i32 - 46);
            if i % 2 == 0 { magnitude } else { -magnitude }
        });
        for sign in [-1.0, 1.0] {
            let tau = -sign * crate::pow2_f64(-60);
            let shifted: [_; 15] =
                std::array::from_fn(|i| tau + sign * crate::pow2_f64(i as i32 - 60));
            for k in 0..=z.len() {
                let (value, derivative) = super::secular_terms(&shifted[..k], &z[..k], tau, None);
                assert_eq!(
                    value,
                    sign * ((1_u32 << k) - 1) as f64 * crate::pow2_f64(-32)
                );
                assert_eq!(derivative, k as f64 * crate::pow2_f64(28));
            }
        }
    }

    #[test]
    fn svd_secular_terms_keep_factored_gaps_in_all_lanes_and_tails() {
        // sigma rounds back to the unit pole. Only the shift carries
        // the gap there. A difference of rounded squares would be zero.
        for sign in [-1., 1.] {
            let tau = -sign * crate::pow2_f64(-84);
            let sigma = 1. + tau;
            let (value, derivative) = super::secular_terms(&[0.], &[1.], tau, Some((&[1.], sigma)));
            assert_eq!(value, sign * crate::pow2_f64(83));
            assert_eq!(derivative, crate::pow2_f64(166));

            // At the other poles tau is below half an ulp of each
            // dyadic offset x. With |z| = |x(2+x)| every derivative
            // is one. These products and their sums are all exact.
            let shifted: [_; 15] = std::array::from_fn(|i| sign * crate::pow2_f64(i as i32 - 28));
            let poles = shifted.map(|x| 1. + x);
            let weights = shifted.map(|x| (2. * x + x * x).abs());
            let mut expected = 0.;
            for k in 0..=shifted.len() {
                let (value, derivative) = super::secular_terms(
                    &shifted[..k],
                    &weights[..k],
                    tau,
                    Some((&poles[..k], sigma)),
                );
                assert_eq!(value, expected);
                assert_eq!(derivative, k as f64);
                if let Some(w) = weights.get(k) {
                    expected += sign * w;
                }
            }
        }
    }

    #[test]
    fn wy_reuses_slab_storage_for_partial_blocks_and_smaller_bases() {
        // Each panel consists of coordinate reflections. A second pass
        // reverses every sign without relying on a floating-point tolerance.
        let n = 257;
        let mut scratch = super::WyScratch::default();
        let mut ws = Workspace::new();
        let mut warm = [0; super::MAX_PARTS];
        let mut capacity = 0;
        for rows in [n + 21, n - 1] {
            let factors = Mat::zeros(rows, n);
            let taus = vec![2.0; rows.min(n)];
            let mut basis = Mat::from_fn(rows, n, |i, j| (i * n + j + 1) as f64);
            for pass in 0..2 {
                ws.try_alloc::<f64>(capacity / 8).unwrap().0.fill(f64::NAN);
                scratch
                    .apply(
                        factors.as_ref(),
                        &taus,
                        basis.as_mut(),
                        32,
                        Par::Threads(4),
                        &mut ws,
                    )
                    .unwrap();
                let sizes = scratch.0.each_ref().map(Workspace::capacity_bytes);
                if capacity == 0 {
                    warm = sizes;
                    capacity = ws.capacity_bytes();
                } else {
                    assert_eq!(warm, sizes);
                    assert_eq!(capacity, ws.capacity_bytes());
                }
                for j in 0..n {
                    for i in 0..rows {
                        let sign = if pass == 0 && i < taus.len() {
                            -1.0
                        } else {
                            1.0
                        };
                        assert_eq!(basis[(i, j)], sign * (i * n + j + 1) as f64);
                    }
                }
            }
        }
    }

    #[test]
    fn merge_scratch_reuses_dirty_storage_without_growing() {
        assert!(matches!(
            merge_bytes(usize::MAX, 1, 1, Par::Seq),
            Err(Error::AllocationFailed { .. })
        ));
        assert!(matches!(
            merge_bytes(1, usize::MAX, 2, Par::Seq),
            Err(Error::AllocationFailed { .. })
        ));
        let n = 193;
        let par = Par::Threads(4);
        for sides in [1, 2] {
            let bytes = merge_bytes(n, n, sides, par).unwrap();
            let mut ws = Workspace::with_capacity_bytes(bytes).unwrap();
            let capacity = ws.capacity_bytes();
            for m in [n, 128, n - 1] {
                ws.try_alloc::<f64>(capacity / 8).unwrap().0.fill(f64::NAN);
                let mut d = vec![2.0; m];
                let mut e = vec![0.5; m - 1];
                let mut q = Mat::zeros(m, m);
                if sides == 1 {
                    tridiag_eig_dc(
                        &mut d,
                        &mut e,
                        q.as_mut(),
                        par,
                        &mut ws,
                        &mut Default::default(),
                    )
                    .unwrap();
                } else {
                    // Force an exact null direction at the top-level split.
                    d[m / 2] = 0.0;
                    let mut v = Mat::zeros(m, m);
                    bidiag_svd_dc(
                        &mut d,
                        &mut e,
                        q.as_mut(),
                        v.as_mut().transpose_mut(),
                        par,
                        &mut ws,
                        &mut Default::default(),
                        0,
                    )
                    .unwrap();
                    assert_eq!(d[m - 1], 0.0);
                    assert!((0..m).all(|i| (0..m).all(|j| v[(i, j)].is_finite())));
                }
                assert!((0..m).all(|i| (0..m).all(|j| q[(i, j)].is_finite())));
                assert_eq!(ws.capacity_bytes(), capacity);
            }
        }
    }
}
