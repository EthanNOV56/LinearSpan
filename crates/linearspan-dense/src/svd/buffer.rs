//! Thin SVD storage and dispatch. All work is oriented tall, including wide inputs.
use linearspan_blas::{blas3::gemm_workspace_bytes, block_householder_workspace_bytes};
use linearspan_core::{
    Error, Mat, MatRef, Par, Result, Workspace, auto_factor_par, validate_finite_mat_named,
};

use super::bidiag::{
    BIDIAG_NB, PanelScratch, SVD_QR_NB, UNBLOCKED_COLS, accumulate_bidiag_uv, apply_qr_prereduce_q,
    bidiag_reduce_in_place, blocked_qr_prereduce,
};
use super::{
    SVD_DC_THRESHOLD, ThinSvd, bidiag_svd_dc, bidiag_svd_qr, dc::DcScratch, should_qr_prereduce,
};
use crate::{
    centered_spectrum_shift, ilog2_floor_pos,
    reuse::{resize, resize_mat},
    scale_by_pow2_exp,
    spectral::{WyScratch, merge_bytes, slab_wy},
};

/// Reusable output and scratch for [`ThinSvd::factor_thin_into`].
/// Reuse the buffer across matrices of the same shape, even when their
/// numerical ranks differ. A new factorization replaces both bases.
pub struct ThinSvdBuffer {
    pub(super) factor: ThinSvd,
    scratch: Scratch,
}

impl Default for ThinSvdBuffer {
    fn default() -> Self {
        Self {
            factor: ThinSvd {
                u: Mat::default(),
                v: Mat::default(),
                s: Vec::new(),
                nrows: 0,
                ncols: 0,
            },
            scratch: Scratch::default(),
        }
    }
}

impl core::fmt::Debug for ThinSvdBuffer {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("ThinSvdBuffer").finish_non_exhaustive()
    }
}

#[derive(Default)]
struct Scratch {
    work: Mat<f64>,
    t: Mat<f64>,
    r: Mat<f64>,
    e: Vec<f64>,
    tau_u: Vec<f64>,
    tau_v: Vec<f64>,
    panel: PanelScratch,
    dc: DcScratch,
    wy: WyScratch,
}

// Every unreduced block has a nonzero superdiagonal minor of order
// size - 1. Its nullity is therefore exactly one if any diagonal is
// zero, and zero otherwise. Check the original matrix only on a drop
// from this rank, including a mode lost before final unscaling.
fn bidiagonal_rank(d: &[f64], e: &[f64]) -> usize {
    let mut rank = d.len();
    if d.contains(&0.0) {
        let mut singular = false;
        for (i, &v) in d.iter().enumerate() {
            singular |= v == 0.0;
            if i == e.len() || e[i] == 0.0 {
                rank -= usize::from(singular);
                singular = false;
            }
        }
    }
    rank
}

impl Scratch {
    // Reserve the largest of the sequential phases. The hot path and the zero
    // warmup use the same reduction dimensions and inner parallelism policy.
    fn prepare(&mut self, m: usize, n: usize, par: Par, ws: &mut Workspace) -> Result<Par> {
        if m <= crate::qr_small::SHORT_ROWS {
            // The direct path works in the outputs. Only rank verification
            // after unscaling needs the caller's workspace (n <= SHORT_ROWS).
            ws.preallocate(Workspace::bytes_for::<f64>(n * n + n)?)?;
            return Ok(par);
        }
        resize_mat(&mut self.work, m, n)?;
        resize(&mut self.e, n - 1, 0.0)?;
        resize(&mut self.tau_u, n, 0.0)?;
        resize(&mut self.tau_v, n.saturating_sub(2), 0.0)?;
        let mut bytes = 0;
        let (rows, inner) = if should_qr_prereduce(m, n) {
            let nb = n.min(SVD_QR_NB);
            resize_mat(&mut self.t, nb, n)?;
            resize_mat(&mut self.r, n, n)?;
            bytes = block_householder_workspace_bytes(m, nb, n, par)?;
            (
                n,
                match par {
                    Par::Seq | Par::Threads(0 | 1) => Par::Seq,
                    Par::Auto => auto_factor_par(n, n),
                    Par::Threads(t) => Par::Threads(t),
                },
            )
        } else {
            (m, par)
        };
        self.panel.prepare(rows, n)?;
        if n > UNBLOCKED_COLS {
            bytes = bytes.max(gemm_workspace_bytes(
                rows - BIDIAG_NB,
                n - BIDIAG_NB,
                BIDIAG_NB,
                inner,
            )?);
        }
        if n >= SVD_DC_THRESHOLD {
            self.dc.prepare(n, inner)?;
            bytes = bytes.max(merge_bytes(n, n, 2, inner)?);
        }
        if n >= SVD_DC_THRESHOLD && slab_wy(n, inner) {
            self.wy.prepare(rows, n, BIDIAG_NB, inner)?;
            bytes = bytes.max(Workspace::bytes_for::<f64>(BIDIAG_NB * n)?);
        } else {
            bytes = bytes.max(block_householder_workspace_bytes(
                rows,
                n.min(BIDIAG_NB),
                n,
                inner,
            )?);
            // With a full-width left block U has no trailing GEMM on
            // square inputs, but V still has one row below its n-2 reflectors.
            if n > 2 {
                bytes = bytes.max(block_householder_workspace_bytes(
                    n - 1,
                    (n - 2).min(BIDIAG_NB),
                    if n >= SVD_DC_THRESHOLD { n } else { n - 1 },
                    inner,
                )?);
            }
        }
        ws.preallocate(bytes)?;
        Ok(inner)
    }

    fn factor(
        &mut self,
        f: &mut ThinSvd,
        par: Par,
        inner: Par,
        ws: &mut Workspace,
        shift: i32,
    ) -> Result<usize> {
        let (m, n) = self.work.as_ref().shape();
        let (mut u, mut v) = if f.nrows >= f.ncols {
            (f.u.as_mut(), f.v.as_mut())
        } else {
            (f.v.as_mut(), f.u.as_mut())
        };
        let qr = should_qr_prereduce(m, n);
        let work = if qr {
            blocked_qr_prereduce(
                self.work.as_mut(),
                self.t.as_mut(),
                &mut self.tau_u,
                self.r.as_mut(),
                par,
                ws,
            )?;
            &mut self.r
        } else {
            &mut self.work
        };
        bidiag_reduce_in_place(
            work.as_mut(),
            &mut f.s,
            &mut self.e,
            &mut self.tau_u,
            &mut self.tau_v,
            inner,
            ws,
            &mut self.panel,
        )?;
        let rank = bidiagonal_rank(&f.s, &self.e);
        let reduced = n >= SVD_DC_THRESHOLD;
        let mut left = u.reborrow_mut().subrows_mut(0, work.nrows())?;
        if reduced {
            let (diag, edge) = self.panel.save_bidiagonal(&f.s, &self.e);
            bidiag_svd_dc(
                &mut f.s,
                &mut self.e,
                left.reborrow_mut(),
                v.reborrow_mut().transpose_mut(),
                inner,
                ws,
                &mut self.dc,
                shift,
            )?;
            // Deflation during a merge can produce a numerical zero
            // even for a representable root. Resolve that ambiguity
            // with QR on the saved bidiagonal before checking rank.
            if rank != 0 && f.s[rank - 1] == 0.0 {
                f.s.copy_from_slice(diag);
                self.e.copy_from_slice(edge);
                left.fill(0.);
                v.fill(0.);
                for i in 0..n {
                    left[(i, i)] = 1.;
                    v[(i, i)] = 1.;
                }
                bidiag_svd_qr(
                    &mut f.s,
                    &mut self.e,
                    left.reborrow_mut(),
                    v.reborrow_mut().transpose_mut(),
                    shift,
                )?;
            }
        }
        accumulate_bidiag_uv(
            work.as_ref(),
            &self.tau_u,
            &self.tau_v,
            left.reborrow_mut(),
            v.reborrow_mut(),
            reduced,
            inner,
            ws,
            &mut self.wy,
        )?;
        if !reduced {
            bidiag_svd_qr(&mut f.s, &mut self.e, left, v.transpose_mut(), shift)?;
        }
        if qr {
            apply_qr_prereduce_q(self.work.as_ref(), self.t.as_ref(), u, par, ws)?;
        }
        Ok(rank)
    }
}

impl ThinSvdBuffer {
    pub(super) fn compute(
        &mut self,
        a: MatRef<'_, f64>,
        par: Par,
        ws: &mut Workspace,
        reuse: bool,
    ) -> Result<()> {
        let (m, n) = a.shape();
        if a.is_empty() {
            return Err(Error::InvalidInput {
                detail: format!("ThinSvd::factor_thin: matrix must be non-empty, got {m}x{n}"),
            });
        }
        validate_finite_mat_named("a", a)?;
        let k = m.min(n);
        let f = &mut self.factor;
        resize_mat(&mut f.u, m, k)?;
        resize_mat(&mut f.v, n, k)?;
        resize(&mut f.s, k, 0.0)?;
        f.nrows = m;
        f.ncols = n;
        if m == 1 && n == 1 {
            let val = a[(0, 0)];
            f.u[(0, 0)] = if val < 0.0 { -1.0 } else { 1.0 };
            f.v[(0, 0)] = 1.0;
            f.s[0] = val.abs();
            return Ok(());
        }
        let tall = if m >= n { a } else { a.transpose() };
        let (smallest, largest) = crate::spectral::magnitude_bounds(tall);
        if largest == 0.0 {
            f.u.as_mut().fill(0.0);
            f.v.as_mut().fill(0.0);
            f.s.fill(0.0);
            for i in 0..k {
                f.u[(i, i)] = 1.0;
                f.v[(i, i)] = 1.0;
            }
            if reuse {
                self.scratch.prepare(tall.nrows(), k, par, ws)?;
            }
            return Ok(());
        }
        let scratch = &mut self.scratch;
        let direct = tall.nrows() <= crate::qr_small::SHORT_ROWS;
        let inner = if direct && !reuse {
            par
        } else {
            scratch.prepare(tall.nrows(), k, par, ws)?
        };
        let (left, right) = if m >= n {
            (&mut f.u, &mut f.v)
        } else {
            (&mut f.v, &mut f.u)
        };
        let target = if direct {
            &mut *left
        } else {
            &mut scratch.work
        };
        let shift = centered_spectrum_shift(ilog2_floor_pos(smallest), ilog2_floor_pos(largest));
        if shift == 0 {
            if tall.is_row_major() {
                linearspan_blas::blas1::transpose_tile_col_to_row(
                    tall.transpose(),
                    target.as_mut().transpose_mut(),
                )?;
            } else {
                target.as_mut().copy_from(tall)?;
            }
        } else {
            for j in 0..k {
                for i in 0..tall.nrows() {
                    target[(i, j)] = scale_by_pow2_exp(tall[(i, j)], shift);
                }
            }
        }
        let rank = if direct {
            let e = &mut [0.; crate::qr_small::SHORT_ROWS][..k - 1];
            super::bidiag::reduce_short(left.as_mut(), right.as_mut(), &mut f.s, e).and_then(|()| {
                let rank = bidiagonal_rank(&f.s, e);
                bidiag_svd_qr(
                    &mut f.s,
                    e,
                    left.as_mut(),
                    right.as_mut().transpose_mut(),
                    shift,
                )?;
                Ok(rank)
            })
        } else {
            scratch.factor(f, par, inner, ws, shift)
        }
        // The caller's matrix passed validation before scaling. Any
        // non-finite operand seen by an inner kernel was generated here.
        .map_err(|err| match err {
            Error::NonFiniteInput { .. } => Error::NumericalInstability {
                detail: "ThinSvd::factor_thin produced a non-finite intermediate".to_owned(),
            },
            other => other,
        })?;
        let lost_mode = rank != 0 && f.s[rank - 1] == 0.0;
        if lost_mode && direct {
            crate::spectral_rank::check_unscaled_spectrum(a, false, &f.s, ws)?;
        } else if lost_mode {
            // Reflectors are no longer needed. The tall copy contains at least k² entries.
            let basis =
                scratch
                    .work
                    .try_as_col_major_slice_mut()
                    .ok_or_else(|| Error::InvalidInput {
                        detail: "ThinSvd requires column-major scratch".to_owned(),
                    })?;
            let retained = f.s.iter().filter(|&&v| v != 0.0).count();
            crate::spectral_rank::check_rank(
                a,
                false,
                retained,
                &mut basis[..k * k],
                &mut scratch.tau_u,
            )?;
        }
        validate_finite_mat_named("u", f.u.as_ref()).map_err(|_| Error::NumericalInstability {
            detail: "ThinSvd::factor_thin produced non-finite U entries".to_owned(),
        })?;
        validate_finite_mat_named("v", f.v.as_ref()).map_err(|_| Error::NumericalInstability {
            detail: "ThinSvd::factor_thin produced non-finite V entries".to_owned(),
        })?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::{ThinSvd, ThinSvdBuffer};
    use linearspan_core::{Error, Mat, MatRef, Par, Workspace};

    fn compare(a: MatRef<'_, f64>, par: Par, out: &mut ThinSvdBuffer, ws: &mut Workspace) {
        let expected = ThinSvd::factor_thin_with_par(a, par).unwrap();
        let got = ThinSvd::factor_thin_into(a, par, out, ws).unwrap();
        assert_eq!((got.nrows(), got.ncols()), a.shape());
        for (x, y) in [(got.u(), expected.u()), (got.v(), expected.v())] {
            assert_eq!(x.shape(), y.shape());
            for j in 0..x.ncols() {
                for i in 0..x.nrows() {
                    assert_eq!(x[(i, j)].to_bits(), y[(i, j)].to_bits());
                }
            }
        }
        for (x, y) in got.singular_values().iter().zip(expected.singular_values()) {
            assert_eq!(x.to_bits(), y.to_bits());
        }
    }

    #[test]
    fn reusable_bases_survive_layout_rank_and_dispatch_changes() {
        let mut out = ThinSvdBuffer::default();
        let tail = crate::svd::bidiag::UNBLOCKED_COLS;
        for (m, n, par) in [
            (1, 1, Par::Seq),
            (8, 8, Par::Seq),
            (32, 32, Par::Threads(2)),
            (38, 61, Par::Auto),
            (64, 1, Par::Seq),
            (2, 64, Par::Seq),
            (64, 11, Par::Seq),
            (65, 11, Par::Seq),
            (tail + 3, tail, Par::Seq),
            (tail + 1, tail + 4, Par::Threads(2)),
            (tail - 1, tail + 2, Par::Seq),
            (204, 128, Par::Seq),
            (128, 205, Par::Threads(2)),
        ] {
            let mut ws = Workspace::new();
            let zero = Mat::zeros(m, n);
            compare(zero.as_ref(), par, &mut out, &mut ws);
            let capacity = ws.capacity_bytes();
            let padded = Mat::from_fn_row_major(m + 2, n + 3, |i, j| {
                (((i * 971 + j * 37 + i * j * 11) % 1009) as f64 - 504.0) / 509.
            });
            let a = padded.as_ref().submatrix(1, 1, m, n).unwrap();
            compare(a, par, &mut out, &mut ws);
            let split = Mat::from_fn(m, n, |i, j| if i == j && i % 3 != 0 { 1.0 } else { 0.0 });
            compare(split.as_ref(), par, &mut out, &mut ws);
            compare(a, par, &mut out, &mut ws);
            compare(zero.as_ref(), par, &mut out, &mut ws);
            assert_eq!(capacity, ws.capacity_bytes());
        }
    }

    #[cfg(feature = "rayon")]
    #[test]
    fn forked_children_reuse_dirty_workspace_and_preserve_both_bases() {
        let n = crate::svd::bidiag::PAR_GEMV_MIN + 5;
        let m = n + 3;
        let par = Par::Threads(3);
        let mut ws = Workspace::new();
        let mut out = ThinSvdBuffer::default();
        ThinSvd::factor_thin_into(Mat::zeros(m, n).as_ref(), par, &mut out, &mut ws).unwrap();
        let bytes = ws.capacity_bytes();
        let dense = Mat::from_fn_row_major(m, n, |i, j| {
            (((i * 971 + j * 37 + i * j * 11) % 1009) as f64 - 504.0) / 509.
        });
        let split = Mat::from_fn(m, n, |i, j| if i == j && i % 3 != 0 { -1.0 } else { 0.0 });
        for a in [&dense, &split, &dense] {
            ws.try_alloc::<f64>(bytes / 8).unwrap().0.fill(f64::NAN);
            let seq = ThinSvd::factor_thin_with_par(a.as_ref(), Par::Seq).unwrap();
            let threaded = ThinSvd::factor_thin_into(a.as_ref(), par, &mut out, &mut ws).unwrap();
            assert_eq!(ws.capacity_bytes(), bytes);
            for (x, y) in [
                (seq.singular_values(), threaded.singular_values()),
                (seq.u().as_storage_slice(), threaded.u().as_storage_slice()),
                (seq.v().as_storage_slice(), threaded.v().as_storage_slice()),
            ] {
                assert_eq!(x.len(), y.len());
                for (&lhs, &rhs) in x.iter().zip(y) {
                    assert_eq!(lhs.to_bits(), rhs.to_bits());
                }
            }
        }
    }

    #[test]
    fn finite_range_failure_does_not_mask_input_errors_or_poison_reuse() {
        // A minimum subnormal rules out scaling the whole matrix down.
        // Exercise short, square, panel and QR pre-reduction paths.
        let tiny = f64::from_bits(1);
        let mut out = ThinSvdBuffer::default();
        let mut ws = Workspace::new();
        for (m, n) in [(2, 2), (65, 65), (145, 145), (65, 34), (34, 65)] {
            let mut a = Mat::zeros(m, n);
            a[(0, 0)] = f64::MAX;
            a[(1, 1)] = tiny;
            // Overflow either the first column norm or the singular
            // value of a finite upper bidiagonal block.
            for pos in [(1, 0), (0, 1)] {
                a[pos] = f64::MAX;
                let par = Par::Threads(2);
                assert!(matches!(
                    ThinSvd::factor_thin_with_par(a.as_ref(), Par::Seq),
                    Err(Error::NumericalInstability { .. })
                ));
                assert!(matches!(
                    ThinSvd::factor_thin_into(a.as_ref(), par, &mut out, &mut ws),
                    Err(Error::NumericalInstability { .. })
                ));
                a[(1, 1)] = f64::INFINITY;
                let err =
                    ThinSvd::factor_thin_into(a.as_ref(), par, &mut out, &mut ws).unwrap_err();
                assert_eq!(
                    err,
                    Error::NonFiniteInput {
                        name: "a".to_owned(),
                        index: m + 1
                    }
                );
                a[(1, 1)] = tiny;
                a[pos] = 0.;
                let good = ThinSvd::factor_thin_into(a.as_ref(), par, &mut out, &mut ws).unwrap();
                assert_eq!(&good.singular_values()[..2], &[f64::MAX, tiny]);
            }
        }
    }

    #[test]
    fn mixed_scale_modes_round_once_and_only_true_loss_fails() {
        let mut out = ThinSvdBuffer::default();
        let mut ws = Workspace::new();
        // sqrt(3) rounds down. Its successor is just above the
        // half-subnormal boundary when the smaller diagonal is one
        // unit, or the 1.5-unit boundary when it is three.
        let ratio = 3_f64.sqrt();
        for n in [2, 65, 128] {
            let mut a = Mat::zeros(n, n);
            for (i, j) in [(0, 1), (1, 0)] {
                for scale in [1.0, 2_f64.powi(1021)] {
                    a[(i, i)] = -scale;
                    for (units, factor, result) in [
                        (1, ratio.next_up(), None),
                        (1, ratio, Some(1)),
                        (3, ratio, Some(2)),
                        (3, ratio.next_up(), Some(1)),
                        (0, ratio.next_up(), Some(0)),
                    ] {
                        a[(0, 1)] = -factor * scale;
                        a[(j, j)] = f64::from_bits(units);
                        let svd =
                            ThinSvd::factor_thin_into(a.as_ref(), Par::Seq, &mut out, &mut ws);
                        match result {
                            None => assert!(matches!(svd, Err(Error::NumericalInstability { .. }))),
                            Some(bits) => {
                                assert_eq!(svd.unwrap().singular_values()[1].to_bits(), bits)
                            }
                        }
                    }
                }
            }
        }
        // In scaled coordinates the smaller root is below the
        // minimum subnormal, but its original magnitude is normal.
        let mut a = Mat::zeros(2, 2);
        a[(0, 0)] = 2_f64.powi(200);
        a[(0, 1)] = 2_f64.powi(1000);
        a[(1, 1)] = 2_f64.powi(-100);
        let svd = ThinSvd::factor_thin_with_par(a.as_ref(), Par::Seq).unwrap();
        assert_eq!(svd.singular_values()[1], 2_f64.powi(-900));
    }

    #[test]
    fn last_binade_checks_both_sides_of_the_overflow_midpoint() {
        let scale = 2_f64.powi(1023);
        // With f = 2^1023, the adjacent binary64 ratios below and
        // above the overflow threshold straddle (MAX + 2^970)/f
        // after taking the larger root. A structural zero must give
        // the same overflow decision as a tiny nonzero second root.
        let ratio = 3_f64.sqrt();
        for h in [0.0, -f64::from_bits(1)] {
            for sign in [-1.0, 1.0] {
                let mut a = Mat::zeros(2, 2);
                a[(0, 0)] = -sign * scale;
                a[(0, 1)] = sign * ratio.next_down() * scale;
                a[(1, 1)] = h;
                let svd = ThinSvd::factor_thin_with_par(a.as_ref(), Par::Seq).unwrap();
                assert_eq!(svd.singular_values(), &[f64::MAX, h.abs()]);
                a[(0, 1)] = sign * ratio * scale;
                assert!(matches!(
                    ThinSvd::factor_thin_with_par(a.as_ref(), Par::Seq),
                    Err(Error::NumericalInstability { .. })
                ));
            }
        }
    }

    #[test]
    fn two_equal_minimum_normals_straddle_the_first_rounding_midpoint() {
        // The roots are sqrt(d²+(u/2)²) ± u/2. The common shift
        // above d is positive even though it is far smaller than u.
        let d = f64::MIN_POSITIVE;
        let u = f64::from_bits(1);
        let a = Mat::from_row_major_slice(&[d, u, 0., d], 2, 2).unwrap();
        let svd = ThinSvd::factor_thin_with_par(a.as_ref(), Par::Seq).unwrap();
        assert_eq!(svd.singular_values(), &[d.next_up(), d]);
    }

    #[test]
    fn coupled_blocks_detect_modes_lost_during_qr_or_merging() {
        // x = (2,-1,1,-1,...) gives ||A x|| = |last| with ||x||>2.
        // Every diagonal is nonzero exactly when last is nonzero.
        for n in [3, 65, 128] {
            let mut a = Mat::from_fn(n, n, |i, j| f64::from(i == j || i + 1 == j));
            a[(0, 0)] = 2_f64.powi(1020);
            a[(0, 1)] = 2_f64.powi(1021);
            a[(n - 1, n - 1)] = f64::from_bits(1);
            assert!(matches!(
                ThinSvd::factor_thin_with_par(a.as_ref(), Par::Seq),
                Err(Error::NumericalInstability { .. })
            ));
            a[(n - 1, n - 1)] = 0.;
            let svd = ThinSvd::factor_thin_with_par(a.as_ref(), Par::Seq).unwrap();
            assert_eq!(svd.singular_values()[n - 1], 0.);
        }
    }

    #[test]
    fn retry_after_invalid_input_overflow_and_unrepresentable_mode() {
        let mut out = ThinSvdBuffer::default();
        let mut ws = Workspace::new();
        let valid = Mat::identity(2, 3);
        for values in [
            [f64::NAN; 6],
            [f64::MAX; 6],
            [2.0, 1.0, 0.0, 1.0, 1.0, 0.0].map(|x| x * f64::from_bits(1)),
        ] {
            let a = Mat::from_row_major_slice(&values, 2, 3).unwrap();
            let err =
                ThinSvd::factor_thin_into(a.as_ref(), Par::Seq, &mut out, &mut ws).unwrap_err();
            if values[0].is_nan() {
                assert!(matches!(err, Error::NonFiniteInput { .. }));
            } else {
                assert!(matches!(err, Error::NumericalInstability { .. }));
            }
            compare(valid.as_ref(), Par::Seq, &mut out, &mut ws);
        }
    }
}
