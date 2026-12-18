//! Level-3 BLAS matrix-matrix kernels (`gemm`, `syrk`, `gram_xtx`, `syrk_plus_diag`, fused
//! zero-copy `gram_xtwx`, all-direction blocked `trsm`, `symmetrize_in_place`, and exact
//! compensated `trace`).

use linearspan_core::{
    Error, Execution, MatMut, MatRef, Result, Workspace, WorkspaceFrame,
    validate_finite_slice_named,
};

mod compact;
mod gemm;
mod lower;
mod trsm;

pub(crate) use lower::scale_or_zero_symmetric;
pub use lower::{syr2k_lower_into, syrk_lower_into, syrk_lower_into_with_frame};

pub use gemm::{
    gemm, gemm_into, gemm_workspace_bytes, gram_xtwx_into, gram_xtx_into, symmetrize_in_place,
    syrk_into, syrk_lower_workspace_bytes, syrk_plus_diag_into, trace,
};
pub(crate) use gemm::{
    gemm_scalar_into, gemm_scalar_into_with_frame, gram_xtwx_scalar_into, syr2k_lower_scalar_into,
    syrk_lower_scalar_into, syrk_scalar_into,
};
pub use trsm::{
    trsm_llt_left_in_place, trsm_lower_left_in_place, trsm_lower_t_left_in_place,
    trsm_lower_t_right_in_place, trsm_unit_lower_left_in_place, trsm_upper_left_in_place,
    trsm_upper_right_in_place, trsm_upper_t_left_in_place,
};

/// Obtain scratch only once the kernel has selected its packing strategy.
/// The driver's single try_alloc checks the entire slab budget before any writes.
pub(crate) trait PackingScratch {
    fn packing_frame(&mut self, elems: usize) -> Result<WorkspaceFrame<'_>>;
}

impl PackingScratch for Workspace {
    fn packing_frame(&mut self, elems: usize) -> Result<WorkspaceFrame<'_>> {
        self.try_scope(Self::bytes_for::<f64>(elems)?)
    }
}

impl PackingScratch for WorkspaceFrame<'_> {
    fn packing_frame(&mut self, _: usize) -> Result<WorkspaceFrame<'_>> {
        Ok(self.reborrow())
    }
}

#[inline]
fn validate_active(name: &str, a: MatRef<'_, f64>) -> Result<()> {
    if crate::simd::scan_fast_path::<false>(a, false) {
        return Ok(());
    }
    linearspan_core::validate_finite_mat_named(name, a)
}

#[inline]
pub(crate) fn check_factor_size(a: MatRef<'_, f64>) -> Result<()> {
    a.nrows()
        .checked_mul(a.ncols())
        .and_then(|len| len.checked_mul(size_of::<f64>()))
        .ok_or_else(|| Error::InvalidInput {
            detail: "BLAS factor byte count overflows usize".to_owned(),
        })?;
    Ok(())
}

#[cfg(all(feature = "simd", target_arch = "x86_64", feature = "rayon"))]
fn scan_workers(a: MatRef<'_, f64>, b: MatRef<'_, f64>, par: linearspan_core::Par) -> usize {
    use linearspan_core::{Par, auto_gemm_par};
    if matches!(par, Par::Seq | Par::Threads(0 | 1)) {
        return 1;
    }
    let (m, n, k) = (a.nrows(), b.ncols(), a.ncols());
    let entries = k.saturating_mul(m.saturating_add(n));
    if m.min(n) < 48
        || k < 96
        || entries < 32_768
        || (par == Par::Auto && auto_gemm_par(m, k, n) == Par::Seq)
    {
        return 1;
    }
    let budget = par.partition_budget().min(32);
    // Use 128 KiB per scan when all three dimensions are at least 96
    // and the caller has a budget of at least four workers.
    let grain = if budget >= 4 && m.min(n) >= 96 {
        16_384
    } else {
        32_768
    };
    budget.min(entries / grain)
}

/// Inspect both operands in one parallel pass. On any failure the
/// canonical validators still select the first argument and logical index.
/// No output may be written until every worker has returned.
#[cfg(all(feature = "simd", target_arch = "x86_64", feature = "rayon"))]
fn clean_factors(
    a: MatRef<'_, f64>,
    b: MatRef<'_, f64>,
    par: linearspan_core::Par,
    count: usize,
) -> bool {
    use linearspan_core::execute_chunks;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    // A long scan should not wait for one slow worker. Start with one
    // range per worker, then claim bounded chunks of roughly 128 KiB.
    // Visit the first columns last so a following pack can reuse them.
    let entries = a
        .ncols()
        .saturating_mul(a.nrows().saturating_add(b.ncols()));
    let pieces = if entries / count >= 65_536 {
        (entries / 16_384).min(64 * count)
    } else {
        count
    };
    let next = AtomicUsize::new(count);
    let clean = AtomicBool::new(true);
    execute_chunks(par, count, 1, |mut start, mut end| {
        loop {
            let part = |x: MatRef<'_, f64>| {
                let x = if x.is_row_major() { x.transpose() } else { x };
                let width = x.ncols() / pieces;
                let extra = x.ncols() % pieces;
                let offset = |i: usize| width * i + i.min(extra);
                let (lo, hi) = if pieces == count {
                    (offset(start), offset(end))
                } else {
                    (offset(pieces - end), offset(pieces - start))
                };
                lo == hi
                    || x.subcols(lo, hi - lo)
                        .is_ok_and(|v| crate::simd::scan_fast_path::<false>(v, false))
            };
            if !part(a) || !part(b) {
                clean.store(false, Ordering::Relaxed);
                break;
            }
            if pieces == count {
                break;
            }
            start = next.fetch_add(1, Ordering::Relaxed);
            if start >= pieces {
                break;
            }
            end = start + 1;
        }
    });
    clean.load(Ordering::Relaxed)
}

#[inline]
fn checked_gemm<'c>(
    beta: f64,
    c: MatMut<'c, f64>,
    alpha: f64,
    a: MatRef<'_, f64>,
    b: MatRef<'_, f64>,
    par: linearspan_core::Par,
    dispatch: impl FnOnce(MatMut<'c, f64>) -> Result<()> + Send,
) -> Result<()> {
    if a.ncols() != b.nrows() {
        return Err(Error::DimensionMismatch {
            context: "gemm inner dimension (a.ncols vs b.nrows)".to_owned(),
            expected: a.ncols(),
            actual: b.nrows(),
        });
    }
    if c.nrows() != a.nrows() {
        return Err(Error::DimensionMismatch {
            context: "gemm output rows".to_owned(),
            expected: a.nrows(),
            actual: c.nrows(),
        });
    }
    if c.ncols() != b.ncols() {
        return Err(Error::DimensionMismatch {
            context: "gemm output cols".to_owned(),
            expected: b.ncols(),
            actual: c.ncols(),
        });
    }
    check_factor_size(a)?;
    check_factor_size(b)?;
    validate_finite_slice_named("alpha", &[alpha])?;
    validate_finite_slice_named("beta", &[beta])?;
    if c.is_empty() {
        return Ok(());
    }
    #[cfg(not(all(feature = "simd", target_arch = "x86_64", feature = "rayon")))]
    let _ = par;
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    let c = {
        let mut c = c;
        if par == linearspan_core::Par::Seq
            && alpha == 1.
            && beta == 0.
            && crate::simd::try_checked_stream(&mut c, a, b)
        {
            return Ok(());
        }
        c
    };
    if alpha != 0.0 && a.ncols() != 0 {
        let validate = || {
            validate_active("a", a)?;
            validate_active("b", b)
        };
        #[cfg(all(feature = "simd", target_arch = "x86_64", feature = "rayon"))]
        if beta == 0.0 {
            let count = scan_workers(a, b, par);
            if count > 1 {
                // One pool entry covers validation, packing and all KC
                // updates. An existing batch keeps its original budget.
                return par.with_batch(|batch| {
                    batch.run(|_| {
                        if !clean_factors(a, b, par, count) {
                            validate()?;
                        }
                        dispatch(c)
                    })
                });
            }
        }
        validate()?;
    }
    if beta != 0.0 {
        validate_active("c", c.as_ref())?;
    }
    dispatch(c)
}

/// Compute `C = beta * C + alpha * A * B` as in [`gemm_into`] using a caller-provided
/// frame. Blocked LU in `linearspan-dense` keeps a panel copy in the same workspace
/// and passes the disjoint remainder here. Reserve [`gemm_workspace_bytes`] bytes for
/// the frame using the same dimensions and parallelism policy.
///
/// # Errors
///
/// Checks the same active inputs and logical sizes as [`gemm_into`].
/// Returns [`Error::DimensionMismatch`] on incompatible matrix dimensions or
/// [`Error::AllocationFailed`] if the selected kernel cannot fit in `frame`.
pub fn gemm_into_with_frame<'exec>(
    beta: f64,
    mut c: MatMut<'_, f64>,
    alpha: f64,
    a: MatRef<'_, f64>,
    b: MatRef<'_, f64>,
    par: impl Into<Execution<'exec>>,
    frame: WorkspaceFrame<'_>,
) -> Result<()> {
    par.into().run(|par| {
        if crate::simd::try_overwrite(beta, &mut c, alpha, a, Some(b)) {
            return Ok(());
        }
        checked_gemm(beta, c, alpha, a, b, par, |c| {
            crate::simd::gemm_dispatch_with_frame(beta, c, alpha, a, b, par, frame)
        })
    })
}

#[cfg(test)]
mod tests {
    use linearspan_core::{Error, Mat, MatRef, Par, Workspace};

    use super::{gemm_into, gemm_into_with_frame, gemm_workspace_bytes};

    #[test]
    fn checked_products_validate_active_operands_before_writing() {
        let clean = Mat::<f64>::identity(2, 2);
        let mut bad = clean.to_row_major();
        bad[(0, 1)] = f64::NAN;
        bad[(1, 0)] = f64::INFINITY;
        let a = clean.as_ref();
        let b = bad.as_ref();
        let mut c = clean.clone();
        let mut ws = Workspace::new();
        for result in [
            gemm_into(0., c.as_mut(), 1., b, a, Par::Seq, &mut ws),
            gemm_into_with_frame(0., c.as_mut(), 1., a, b, Par::Seq, ws.scope()),
            super::syrk_into(0., c.as_mut(), 1., b, Par::Seq, &mut ws),
            super::gram_xtx_into(c.as_mut(), b, Par::Seq, &mut ws),
            super::syrk_plus_diag_into(c.as_mut(), &[0., 1.], 1., b, Par::Seq, &mut ws),
            super::syrk_plus_diag_into(c.as_mut(), &[0., f64::NAN], 1., a, Par::Seq, &mut ws),
        ] {
            assert!(matches!(
                result,
                Err(Error::NonFiniteInput { index: 1, .. })
            ));
        }
        assert_eq!(c, clean);
        assert!(matches!(
            super::gemm(a, b, Par::Seq),
            Err(Error::NonFiniteInput { index: 1, .. })
        ));
        assert!(matches!(
            super::symmetrize_in_place(bad.clone().as_mut()),
            Err(Error::NonFiniteInput { index: 1, .. })
        ));
        for (alpha, beta) in [(f64::INFINITY, 0.), (0., f64::NAN)] {
            assert!(matches!(
                gemm_into(beta, c.as_mut(), alpha, a, a, Par::Seq, &mut ws),
                Err(Error::NonFiniteInput { index: 0, .. })
            ));
            assert_eq!(c, clean);
        }

        c[(0, 1)] = f64::NAN;
        assert!(matches!(
            gemm_into(1., c.as_mut(), 0., b, b, Par::Seq, &mut ws),
            Err(Error::NonFiniteInput { index: 2, .. })
        ));
        // SYRK consumes only the lower triangle. GEMM with beta=0
        // overwrites both triangles without reading the old values.
        super::syrk_into(1., c.as_mut(), 0., b, Par::Seq, &mut ws).unwrap();
        assert_eq!(c, clean);
        c.as_mut().fill(f64::NAN);
        gemm_into(-0., c.as_mut(), 0., b, b, Par::Seq, &mut ws).unwrap();
        assert_eq!(c, Mat::zeros(2, 2));
        super::syrk_plus_diag_into(c.as_mut(), &[1., 1.], 0., b, Par::Seq, &mut ws).unwrap();
        assert_eq!(c, clean);
    }

    #[test]
    fn compact_overwrites_reject_bad_inputs_before_writing_in_both_layouts() {
        let mut ws = Workspace::new();
        for row in [false, true] {
            let init = if row {
                Mat::<f64>::zeros_row_major
            } else {
                Mat::<f64>::zeros
            };
            let mut a = init(8, 7);
            let mut b = init(7, 8);
            let mut c = init(8, 8);
            c.as_mut().fill(-1.);
            let before = c.clone();
            // Put one failure in the vectorized body and one in a tail.
            a[(7, 6)] = f64::NEG_INFINITY;
            b[(2, 3)] = f64::from_bits(0x7ff0_0000_0000_0001);
            for result in [
                crate::gemm_into(
                    0.,
                    c.as_mut(),
                    1.,
                    a.as_ref(),
                    b.as_ref(),
                    Par::Seq,
                    &mut ws,
                ),
                crate::syrk_into(0., c.as_mut(), 1., a.as_ref(), Par::Seq, &mut ws),
            ] {
                assert!(
                    matches!(result, Err(Error::NonFiniteInput { name, index: 55 }) if name == "a")
                );
                assert_eq!(c, before);
            }
            a[(7, 6)] = 1.;
            let result = crate::blas3::gemm_into_with_frame(
                0.,
                c.as_mut(),
                1.,
                a.as_ref(),
                b.as_ref(),
                Par::Seq,
                ws.scope(),
            );
            assert!(
                matches!(result, Err(Error::NonFiniteInput { name, index: 23 }) if name == "b")
            );
            assert_eq!(c, before);
        }
    }

    #[test]
    #[cfg(all(feature = "simd", target_arch = "x86_64", feature = "rayon", not(miri)))]
    fn parallel_validation_preserves_first_error_across_padded_columns() {
        let (m, n, k) = (127, 131, 129);
        let mut a = Mat::from_fn(m + 1, k, |i, _| if i == m { f64::NAN } else { 1. });
        let mut b = Mat::<f64>::zeros(k, n);
        let mut c = Mat::from_fn(m, n, |_, _| -3.);
        let saved = c.clone();
        let mut ws = Workspace::new();
        a[(m - 1, k - 1)] = f64::NEG_INFINITY;
        b[(0, 0)] = f64::INFINITY;
        for (name, index) in [("a", m * k - 1), ("b", 0)] {
            let input = a.as_ref().subrows(0, m).unwrap();
            let error = gemm_into(
                0.,
                c.as_mut(),
                1.,
                input,
                b.as_ref(),
                Par::Threads(4),
                &mut ws,
            )
            .unwrap_err();
            assert_eq!(
                error,
                Error::NonFiniteInput {
                    name: name.into(),
                    index
                }
            );
            assert_eq!(saved, c);
            a[(m - 1, k - 1)] = 1.;
        }
    }

    #[test]
    #[cfg(all(feature = "simd", target_arch = "x86_64", feature = "rayon", not(miri)))]
    fn many_scan_ranges_keep_logical_input_order() {
        let (m, n, k) = (385, 393, 397);
        let mut a = Mat::<f64>::zeros_row_major(m, k);
        let mut b = Mat::<f64>::zeros(k, n);
        let mut c = Mat::from_fn(m, n, |_, _| -3.);
        let saved = c.clone();
        let mut ws = Workspace::new();
        a[(0, 1)] = f64::INFINITY;
        a[(m - 1, 0)] = f64::NEG_INFINITY;
        a[(m - 1, k - 1)] = f64::NAN;
        b[(0, 0)] = f64::NAN;
        b[(k - 1, n - 1)] = f64::INFINITY;
        for (name, index) in [
            ("a", m - 1),
            ("a", m),
            ("a", m * k - 1),
            ("b", 0),
            ("b", k * n - 1),
        ] {
            let err = gemm_into_with_frame(
                0.,
                c.as_mut(),
                1.,
                a.as_ref(),
                b.as_ref(),
                Par::Threads(4),
                ws.scope(),
            )
            .unwrap_err();
            assert_eq!(
                err,
                Error::NonFiniteInput {
                    name: name.into(),
                    index
                }
            );
            assert_eq!(saved, c);
            if name == "a" {
                a[(index % m, index / m)] = 0.;
            } else {
                b[(index % k, index / k)] = 0.;
            }
        }
    }

    #[test]
    fn checked_products_reject_logically_oversized_broadcasts() {
        let a = MatRef::from_strided_slice(&[2.], 1, usize::MAX, 0, 0).unwrap();
        let mut out = Mat::<f64>::identity(1, 1);
        let mut ws = Workspace::new();
        for result in [
            gemm_into(0., out.as_mut(), 0., a, a.transpose(), Par::Seq, &mut ws),
            gemm_into_with_frame(0., out.as_mut(), 0., a, a.transpose(), Par::Seq, ws.scope()),
            super::syrk_into(0., out.as_mut(), 0., a, Par::Seq, &mut ws),
            super::gram_xtx_into(out.as_mut(), a.transpose(), Par::Seq, &mut ws),
        ] {
            assert!(matches!(result, Err(Error::InvalidInput { .. })));
        }
        assert_eq!(out[(0, 0)], 1.);
    }

    #[test]
    fn gemm_frame_checks_shapes_and_capacity_before_writing() {
        let (m, n, k) = (37, 41, 23);
        let a = Mat::from_fn(m, k, |i, j| (i + j) as f64 * 0.1);
        let b = Mat::from_fn(k, n, |i, j| (i * j) as f64 * 0.2);
        let mut out = Mat::from_fn(m, n, |_, _| 1.0);
        let mut expected = out.clone();
        let mut ws = Workspace::new();
        let mut run =
            |a| gemm_into_with_frame(1.0, out.as_mut(), -1.0, a, b.as_ref(), Par::Seq, ws.scope());
        assert!(matches!(
            run(a.as_ref().transpose()),
            Err(Error::DimensionMismatch { .. })
        ));
        assert!(matches!(
            run(a.as_ref()),
            Err(Error::AllocationFailed { .. })
        ));
        assert_eq!(out, expected);

        gemm_into(
            1.0,
            expected.as_mut(),
            -1.0,
            a.as_ref(),
            b.as_ref(),
            Par::Seq,
            &mut ws,
        )
        .unwrap();
        for par in [Par::Seq, Par::Threads(4)] {
            let bytes = gemm_workspace_bytes(m, n, k, par).unwrap();
            let mut scratch = Workspace::with_capacity_bytes(bytes).unwrap();
            out.as_mut().fill(1.0);
            gemm_into_with_frame(
                1.0,
                out.as_mut(),
                -1.0,
                a.as_ref(),
                b.as_ref(),
                par,
                scratch.scope(),
            )
            .unwrap();
            assert_eq!(out, expected);
        }
    }
}
