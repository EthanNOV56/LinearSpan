//! Single QR panels with the same rank screen as the blocked path.

use linearspan_blas::{
    blas1::{dot_4way, with_fma},
    trsv_upper_in_place,
};
use linearspan_core::{Error, Mat, MatRef, Par, Result, Workspace};

use super::ColPivQr;
use crate::qr_small::{SHORT_ROWS, factor_packed};

impl ColPivQr {
    pub(super) fn try_direct(&mut self, fast_ratio: f64, par: Par) -> Result<Option<f64>> {
        let mut max_diag = 0.0_f64;
        let mut min_diag = f64::INFINITY;
        if !short(self.nrows, self.ncols) {
            let accepted = super::factor::factor_unpivoted_panel_col_major(
                self.qr.as_mut(),
                &mut self.taus,
                &mut min_diag,
                &mut max_diag,
                fast_ratio,
                par,
            )?;
            return Ok(accepted.then_some(max_diag));
        }
        let m = self.nrows;
        let panel = self
            .qr
            .try_as_col_major_slice_mut()
            .ok_or_else(|| Error::InvalidInput {
                detail: "internal QR copy is not column-major".to_owned(),
            })?;
        let accepted = factor_packed(m, self.ncols, panel, |j, beta, tau| {
            if !beta.is_finite() || !tau.is_finite() {
                return Err(Error::NumericalInstability {
                    detail: format!("ColPivQr blocked panel reflector failed at local column {j}"),
                });
            }
            max_diag = max_diag.max(beta.abs());
            min_diag = min_diag.min(beta.abs());
            if max_diag == 0. || min_diag <= fast_ratio * max_diag {
                return Ok(false);
            }
            self.taus[j] = tau;
            Ok(true)
        })?;
        Ok(accepted.then_some(max_diag))
    }
}

// The diagonal test alone misses, for example, R = [[1, M], [0, 1]].
// The distance from column i to the span of *all* other columns equals
// 1 / ||row_i(R^-1)||_2. A pivot chosen against any subset has at least
// that distance. Bound the inverse row 1-norms by back substitution with
// absolute coefficients. See docs/developer/architecture/numerics.md for the block inequality.
pub(super) fn separated_columns(qr: MatRef<'_, f64>, tol: f64, ws: &mut Workspace) -> Result<bool> {
    if tol == 0.0 {
        return Ok(true);
    }
    let (m, p) = qr.shape();
    let flat = qr
        .try_as_col_major_slice()
        .ok_or_else(|| Error::InvalidInput {
            detail: "internal QR copy is not column-major".to_owned(),
        })?;
    // For a short panel, first try to prove the same test without
    // divisions. Let d be the smallest diagonal magnitude. With entries
    // bounded by 2d each backward step grows the remaining upper bound
    // B by at most 4 (exactly B + 2d * B/d = 3B before rounding).
    // After at most 15 steps every divided bound is below 2^31 / d.
    // Each column norm is at most 8d before rounding, hence margin is
    // below 2^7 * tol * d. Their product is below 1/2 for tol <= 2^-39.
    // The exponent guards keep the norms, divisions and margin normal.
    // A failed guard still runs the original ordered substitution.
    if p <= 16 && m <= SHORT_ROWS && (crate::pow2_f64(-450)..=crate::pow2_f64(-39)).contains(&tol) {
        let mut min_diag = f64::INFINITY;
        let mut peak = 0_i64;
        for j in 0..p {
            let col = &flat[j * m..j * m + j + 1];
            min_diag = min_diag.min(col[j].abs());
            for &x in col {
                peak = peak.max(x.abs().to_bits() as i64);
            }
        }
        let max = f64::from_bits(peak as u64);
        if min_diag >= crate::pow2_f64(-450) && max < crate::pow2_f64(450) && max <= 2. * min_diag {
            return Ok(true);
        }
    }
    let mut short = [1.; super::QR_NB];
    let bounds = if p <= short.len() {
        &mut short[..p]
    } else {
        let (large, _) = ws.try_alloc::<f64>(p)?;
        large.fill(1.);
        large
    };
    let mut largest_sq = 0.0_f64;
    for j in (0..p).rev() {
        let col = &flat[j * m..j * m + j + 1];
        let Some(norm_sq) = dot_4way(col, col)? else {
            return Ok(false);
        };
        largest_sq = largest_sq.max(norm_sq);
        let d = bounds[j] / col[j].abs();
        bounds[j] = d;
        for (dst, &value) in bounds[..j].iter_mut().zip(col) {
            *dst += value.abs() * d;
        }
    }
    // Leave headroom for rounding. A failed screen always invokes pivoting,
    // never a direct rank reduction. Zero tolerance was handled above.
    let margin = (10.0 * tol) * largest_sq.sqrt();
    if !margin.is_finite() || margin == 0.0 {
        return Ok(false);
    }
    if bounds.iter().all(|&d| d * margin < 1.0) {
        return Ok(true);
    }

    // Scalar absolute-value substitution can overestimate growth on dense
    // designs. Account for cancellation *inside* each diagonal block by
    // solving for one inverse column at a time. No full inverse is stored.
    const BLOCK: usize = 128;
    if p <= BLOCK {
        return Ok(false);
    }
    let mut col = [0.0; BLOCK];
    let mut local = [0.0; BLOCK];
    bounds.fill(1.0);
    let mut end = p;
    while end != 0 {
        let start = end.saturating_sub(BLOCK);
        let width = end - start;
        local[..width].fill(0.0);
        for j in 0..width {
            let x = &mut col[..=j];
            x[..j].fill(0.0);
            x[j] = 1.0;
            let diag = qr.submatrix(start, start, j + 1, j + 1)?;
            trsv_upper_in_place(diag, x)?;
            let weight = bounds[start + j];
            for (dst, &value) in local.iter_mut().zip(x.iter()) {
                *dst += value.abs() * weight;
            }
        }
        for (j, &d) in (start..end).zip(&local[..width]) {
            if !d.is_finite() || d * margin >= 1.0 {
                return Ok(false);
            }
            let top = &flat[j * m..j * m + start];
            for (dst, &value) in bounds[..start].iter_mut().zip(top) {
                *dst += value.abs() * d;
            }
        }
        end = start;
    }
    Ok(true)
}

// Only single panels need no T during factorization. The row limit
// matches the serial compensated norm used by the shared reflectors.
pub(super) fn short(m: usize, p: usize) -> bool {
    m <= SHORT_ROWS && p <= super::QR_NB
}

// Guaranteed unshifted and strictly inside the diagonal pre-screen:
// min |Aij| / max |Aij| >= 2^-27 > 0.5 * BLOCKED_FAST_MIN_RATIO.
// 2^-14 is the smallest power-of-two lower cutoff for upper limit
// 2^13 that works even for a single row. Outside this range, retain
// the full scan, including canonical non-finite diagnostics.
pub(super) fn unshifted(a: MatRef<'_, f64>) -> bool {
    if let Some(flat) = a
        .try_as_col_major_slice()
        .or_else(|| a.try_as_row_major_slice())
    {
        return unshifted_slice(flat);
    }
    if let Some((data, stride)) = a.try_strided_col_major() {
        return (0..a.ncols()).all(|j| unshifted_slice(&data[j * stride..j * stride + a.nrows()]));
    }
    if let Some((data, stride)) = a.try_strided_row_major() {
        return (0..a.nrows()).all(|i| unshifted_slice(&data[i * stride..i * stride + a.ncols()]));
    }
    false
}

fn unshifted_slice(flat: &[f64]) -> bool {
    // Nonnegative binary64 bit patterns are ordered. A subtraction
    // sets the sign bit iff the value falls outside the indicated bound.
    with_fma(
        #[inline(always)]
        || {
            let lo = crate::pow2_f64(-14).to_bits();
            let hi = crate::pow2_f64(13).to_bits();
            let flags = flat.iter().fold(0u64, |flags, x| {
                let v = x.abs().to_bits();
                flags | v.wrapping_sub(lo) | (hi - 1).wrapping_sub(v)
            });
            flags >> 63 == 0
        },
    )
}

// The owned unshifted path can initialize R directly after factorization.
pub(super) fn owned_r(qr: MatRef<'_, f64>, par: Par) -> Result<Mat<f64>> {
    let (m, p) = qr.shape();
    let flat = qr
        .try_as_col_major_slice()
        .ok_or_else(|| Error::InvalidInput {
            detail: "internal QR copy is not column-major".to_owned(),
        })?;
    Mat::try_from_fn_with_par(
        m.min(p),
        p,
        par,
        |i, j| {
            if i <= j { flat[j * m + i] } else { 0. }
        },
    )
}

// Prove both that scale_design needs no power-of-two shift and
// that its diagonal pre-screen permits unpivoted QR. Any failure
// returns to the full scan, including canonical non-finite diagnostics.
pub(super) fn peak_screen(a: MatRef<'_, f64>, par: Par, ratio: f64, limit: i32) -> bool {
    let Some((flat, stride)) = a.try_strided_col_major() else {
        return false;
    };
    let (m, p) = a.shape();
    let first = peak(&flat[..m]);
    let upper = crate::pow2_f64(limit + 1);
    if !(crate::pow2_f64(-limit)..upper).contains(&first) {
        return false;
    }
    let threshold = (0.5 * ratio) * first;
    let root = (m as f64).sqrt();
    let clean = |start: usize, end: usize| {
        (start..end).all(|j| {
            let col_max = peak(&flat[j * stride..j * stride + m]);
            col_max < upper && col_max * root > threshold
        })
    };
    if m.saturating_mul(p) < 131_072 || par.partition_budget() == 1 {
        return clean(1, p);
    }
    use std::sync::atomic::{AtomicBool, Ordering};
    let passed = AtomicBool::new(true);
    linearspan_core::execute_chunks(par, p - 1, 1, |first, last| {
        if !clean(1 + first, 1 + last) {
            passed.store(false, Ordering::Relaxed);
        }
    });
    passed.into_inner()
}

// Binary64 magnitudes are ordered as nonnegative integers, including
// subnormals. Every infinity and NaN sorts above every finite magnitude.
pub(super) fn peak(col: &[f64]) -> f64 {
    with_fma(
        #[inline(always)]
        || {
            let bits = col
                .iter()
                .fold(0_i64, |max, v| max.max(v.abs().to_bits() as i64));
            f64::from_bits(bits as u64)
        },
    )
}

#[cfg(test)]
mod tests {
    use linearspan_blas::householder_reflector;
    use linearspan_core::{Col, Error, Mat, Par, Workspace};

    use super::{ColPivQr, unshifted};
    use crate::ColPivQrBuffer;

    #[test]
    #[cfg(not(miri))]
    fn tall_peak_screen_checks_strided_columns_and_preserves_error_order() {
        let (m, p) = (8193, 17);
        let mut padded = Mat::from_fn(
            m + 2,
            p,
            |i, _| if i == 0 || i == m + 1 { f64::NAN } else { 1. },
        );
        let upper = crate::pow2_f64(451);
        for v in [
            1.,
            0.,
            -0.,
            f64::from_bits(1),
            upper.next_down(),
            upper,
            -upper,
            f64::NAN,
            -f64::NAN,
            f64::NEG_INFINITY,
        ] {
            padded[(m, p - 1)] = v;
            let input = padded.as_ref().submatrix(1, 0, m, p).unwrap();
            for par in [Par::Seq, Par::Threads(4)] {
                assert_eq!(super::peak_screen(input, par, 1e-8, 450), v.abs() < upper);
            }
        }
        padded[(m, 0)] = f64::NAN;
        padded[(1, 1)] = f64::INFINITY;
        let input = padded.as_ref().submatrix(1, 0, m, p).unwrap();
        for par in [Par::Seq, Par::Threads(4)] {
            assert_eq!(
                ColPivQr::factor_with_tol_and_par(input, f64::NAN, par).unwrap_err(),
                Error::NonFiniteInput {
                    name: "a".to_owned(),
                    index: m - 1
                }
            );
        }
    }

    #[test]
    #[cfg(not(miri))]
    fn blocked_qr_matches_row_major_for_unshifted_panels_and_pivoted_restart() {
        let (m, p) = (521, 253);
        for duplicate in [false, true] {
            let padded = Mat::from_fn(m + 2, p, |i, j| {
                if i == 0 || i > m {
                    return f64::NAN;
                }
                let j = if duplicate && j == p - 1 { 0 } else { j };
                let noise = ((i * 79 + j * 5 + i * j * 71) % 257) as f64 - 128.;
                noise / 16384. + if i == j + 1 { 2. } else { 0. }
            });
            let a = padded.as_ref().submatrix(1, 0, m, p).unwrap();
            let row = a.to_owned_mat().to_row_major();
            let expected = ColPivQr::factor_with_par(row.as_ref(), Par::Seq).unwrap();
            let got = ColPivQr::factor_with_par(a, Par::Threads(4)).unwrap();
            assert_eq!(got.rank, p - usize::from(duplicate));
            assert_eq!(got.rank, expected.rank);
            assert_eq!(got.col_perm, expected.col_perm);
            assert_eq!(
                got.effective_tol.to_bits(),
                expected.effective_tol.to_bits()
            );
            for (out, reference) in [(&got.qr, &expected.qr), (&got.r_mat, &expected.r_mat)] {
                for j in 0..p {
                    for i in 0..out.nrows() {
                        assert_eq!(out[(i, j)].to_bits(), reference[(i, j)].to_bits());
                    }
                }
            }
        }
    }

    #[test]
    fn packed_bounds_preserve_scale_and_canonical_diagnostics() {
        let low = crate::pow2_f64(-14);
        let high = crate::pow2_f64(13);
        for value in [
            low,
            -low,
            high.next_down(),
            -high.next_down(),
            low.next_down(),
            high,
            -high,
            0.,
            -0.,
            f64::NAN,
            f64::INFINITY,
        ] {
            let mut a = Mat::from_fn_row_major(7, 3, |_, _| 1.);
            a[(6, 2)] = value;
            assert_eq!(unshifted(a.as_ref()), (low..high).contains(&value.abs()));
            assert_eq!(
                unshifted(a.as_ref().transpose()),
                (low..high).contains(&value.abs())
            );
            let padded = Mat::from_fn_row_major(7, 5, |i, j| {
                if (1..4).contains(&j) {
                    a[(i, j - 1)]
                } else {
                    f64::NAN
                }
            });
            let view = padded.as_ref().subcols(1, 3).unwrap();
            assert_eq!(unshifted(view), unshifted(a.as_ref()));
            assert_eq!(unshifted(view.transpose()), unshifted(a.as_ref()));
            if !value.is_finite() {
                a[(0, 2)] = value;
                a[(6, 1)] = value;
                assert_eq!(
                    ColPivQr::factor(a.as_ref()).unwrap_err(),
                    Error::NonFiniteInput {
                        name: "a".to_owned(),
                        index: 13
                    }
                );
            }
        }
    }

    #[test]
    fn short_separation_bound_matches_full_substitution_at_its_limits() {
        for shift in [-450, 0, 448] {
            let d = crate::pow2_f64(shift);
            let r = Mat::from_fn(65, 16, |i, j| match i.cmp(&j) {
                core::cmp::Ordering::Less => -2. * d,
                core::cmp::Ordering::Equal => d,
                core::cmp::Ordering::Greater => 0.,
            });
            let short = r.as_ref().subrows(0, 16).unwrap().to_owned_mat();
            for tol in [crate::pow2_f64(-450), crate::pow2_f64(-39)] {
                for matrix in [&short, &r] {
                    assert!(
                        super::separated_columns(matrix.as_ref(), tol, &mut Workspace::new())
                            .unwrap()
                    );
                }
            }
        }
    }

    #[test]
    fn direct_panel_matches_blas_reflectors_and_ordered_updates() {
        for (m, p) in [(5, 1), (17, 5), (32, 16), (64, super::super::QR_NB)] {
            let a = Mat::from_fn(m, p, |i, j| {
                let x = ((i * 43 + j * 127 + i * j * 9 + 101) % 193) as f64 / 193. - 0.5;
                if i == j { x + 8. } else { x }
            });
            let qr = ColPivQr::factor(a.as_ref()).unwrap();
            assert!(qr.pivot_order().iter().copied().eq(0..p));
            assert!(qr.t_factors.get().is_none());
            let mut expected = a.clone();
            let mut rest = expected.try_as_col_major_slice_mut().unwrap();
            for j in 0..p {
                let (pivot, tail) = rest.split_at_mut(m);
                rest = tail;
                let (beta, tau) = householder_reflector(&mut pivot[j..]);
                assert_eq!(qr.taus[j].to_bits(), tau.to_bits());
                pivot[j] = beta;
                for col in rest.chunks_exact_mut(m) {
                    super::super::apply_householder_to_slice(tau, &pivot[j + 1..], &mut col[j..])
                        .unwrap();
                }
            }
            for i in 0..m {
                for j in 0..p {
                    assert_eq!(qr.qr[(i, j)].to_bits(), expected[(i, j)].to_bits());
                }
            }
        }
    }

    #[test]
    fn concurrent_first_block_reads_share_the_installed_factor() {
        let a = Mat::from_fn(21, 6, |i, j| if i == j { 2. } else { 1. });
        let reference = ColPivQr::factor(a.as_ref()).unwrap().hat_diag().unwrap();
        let qr = ColPivQr::factor(a.as_ref()).unwrap();
        assert!(qr.t_factors.get().is_none());
        let start = std::sync::Barrier::new(4);
        std::thread::scope(|scope| {
            for _ in 0..4 {
                scope.spawn(|| {
                    start.wait();
                    assert_eq!(qr.hat_diag().unwrap(), reference);
                    let cached = qr.wy(&mut Workspace::new()).unwrap();
                    assert!(std::ptr::eq(cached, qr.t_factors.get().unwrap()));
                });
            }
        });
    }

    #[test]
    fn blocks_materialize_once_and_refresh_after_buffer_reuse() {
        let (m, p) = (21, 6);
        let a = Mat::from_fn(m, p, |i, j| {
            ((31 * i + 47 * j + i * j) % 53) as f64 + if i == j { 88. } else { 0. }
        });
        let mut b = a.clone();
        for i in 0..m {
            b[(i, 0)] = a[(i, 3)];
        }
        let zero = Mat::zeros(m, p);
        let y = Col::from_fn(m, |i| i as f64 - 7.);
        let rhs = Mat::from_fn_row_major(m, 8, |i, j| y[i] * (j + 1) as f64);
        let mut slot = ColPivQrBuffer::default();
        let mut ws = Workspace::new();
        for (step, input) in [&a, &b, &zero, &a].into_iter().enumerate() {
            let qr =
                ColPivQr::factor_into(input.as_ref(), None, Par::Seq, &mut slot, &mut ws).unwrap();
            let reference = ColPivQr::factor(input.as_ref()).unwrap();
            assert_eq!(
                qr.solve_ls(y.as_ref()).unwrap(),
                reference.solve_ls(y.as_ref()).unwrap()
            );
            assert_eq!(qr.t_factors.get().is_some(), step != 0);
            assert_eq!(
                qr.solve_ls_mat(rhs.as_ref()).unwrap(),
                reference.solve_ls_mat(rhs.as_ref()).unwrap()
            );
            let cached = qr.t_factors.get().unwrap();
            assert_eq!(qr.hat_diag().unwrap(), reference.hat_diag().unwrap());
            assert!(std::ptr::eq(cached, qr.wy(&mut ws).unwrap()));
            assert_eq!(cached, reference.wy(&mut ws).unwrap());
        }
    }
}
