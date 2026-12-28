//! Level-3 BLAS matrix-matrix kernels (`gemm`, `gemmt_lower_*`, `gemmt_upper_*`, `syrk`,
//! `gram_xtx`, `syrk_plus_diag`, fused zero-copy `gram_xtwx`, all-direction blocked `trsm`,
//! blocked lower `trmm`, `symmetrize_in_place`, and exact compensated `trace`).

use crate::products::{ordinary, ordinary_matrix};
use linearspan_core::{
    Error, Execution, MatMut, MatRef, Result, Workspace, WorkspaceFrame,
    validate_finite_slice_named,
};

mod compact;
mod gemm;
mod gemmt;
mod lower;
mod trmm;
mod trmm_micro;
mod trsm;
mod trsm_micro;

pub use gemmt::{
    gemmt_lower_into, gemmt_lower_into_with_frame, gemmt_upper_into, gemmt_upper_into_with_frame,
    gemmt_workspace_bytes,
};
pub(crate) use lower::scale_or_zero_symmetric;
pub use lower::{syr2k_lower_into, syrk_lower_into, syrk_lower_into_with_frame};

pub use gemm::{
    gemm, gemm_into, gemm_workspace_bytes, gram_xtwx_into, gram_xtx_into, gram_xtx_into_with_frame,
    gram_xtx_workspace_bytes, symmetrize_in_place, syrk_into, syrk_lower_workspace_bytes,
    syrk_plus_diag_into, trace,
};
pub(crate) use gemm::{
    gemm_scalar_into, gemm_scalar_into_with_frame, gram_xtwx_scalar_into,
    gram_xtx_prevalidated_scratch, syr2k_lower_scalar_into, syrk_lower_scalar_into,
    syrk_scalar_into,
};
pub use trmm::{
    trmm_lower_left_in_place, trmm_lower_left_into, trmm_lower_lower_in_place,
    trmm_lower_lower_into, trmm_lower_t_right_in_place, trmm_lower_t_right_into,
    trmm_workspace_bytes,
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
pub(crate) fn validate_active(name: &str, a: MatRef<'_, f64>) -> Result<()> {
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
                        .is_ok_and(|v| crate::simd::scan_fast_path::<true>(v, false))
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
#[allow(
    clippy::too_many_arguments,
    reason = "Internal GEMM validation driver keeps operands, workspace, and dispatch closure in registers."
)]
fn checked_gemm<'c, S: PackingScratch + Send>(
    beta: f64,
    c: MatMut<'c, f64>,
    alpha: f64,
    a: MatRef<'_, f64>,
    b: MatRef<'_, f64>,
    par: linearspan_core::Par,
    ws: &mut S,
    dispatch: impl FnOnce(MatMut<'c, f64>, &mut S) -> Result<()> + Send,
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
    #[cfg(not(all(feature = "simd", target_arch = "x86_64")))]
    let _ = par;
    let active = alpha != 0.0 && a.ncols() != 0;
    if !active && beta == 1. {
        return validate_active("c", c.as_ref());
    }
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    let c = {
        let mut c = c;
        if active && ordinary(alpha) && (beta == 0.0 || ordinary(beta)) {
            if crate::simd::try_gemm_fused_checked(beta, &mut c, alpha, a, b, par, ws) {
                return Ok(());
            }
            if par == linearspan_core::Par::Seq
                && alpha == 1.
                && beta == 0.
                && crate::simd::try_checked_stream(&mut c, a, b)
            {
                return Ok(());
            }
        }
        c
    };
    let finish = |checked: bool| {
        if checked {
            return dispatch(c, ws);
        }
        let mut safe = true;
        if active {
            safe &= ordinary(alpha);
            safe &= ordinary_matrix("a", a, false)?;
            safe &= ordinary_matrix("b", b, false)?;
        }
        if beta != 0.0 {
            safe &= ordinary(beta);
            safe &= ordinary_matrix("c", c.as_ref(), false)?;
        }
        if safe {
            dispatch(c, ws)
        } else {
            exact_gemm(beta, c, alpha, a, b)
        }
    };
    #[cfg(all(feature = "simd", target_arch = "x86_64", feature = "rayon"))]
    if active && beta == 0.0 && ordinary(alpha) {
        let count = scan_workers(a, b, par);
        if count > 1 {
            // One pool entry covers the scan and all subsequent packing.
            return par.with_batch(|batch| batch.run(|_| finish(clean_factors(a, b, par, count))));
        }
    }
    finish(false)
}

// Include beta*C in the same exact reduction. Even an overflowing
// intermediate panel or an underflowing product can contribute to a
// representable result. The first pass detects errors without mutating C.
// Each dot reads only its own old C entry, so a second pass needs no copy.
#[cold]
pub(crate) fn exact_gemm(
    beta: f64,
    mut c: MatMut<'_, f64>,
    alpha: f64,
    a: MatRef<'_, f64>,
    b: MatRef<'_, f64>,
) -> Result<()> {
    let k = if alpha == 0. { 0 } else { a.ncols() };
    for commit in [false, true] {
        for j in 0..c.ncols() {
            for i in 0..c.nrows() {
                // Scaling a zero preserves the IEEE sign of the product.
                // An exact reduction would canonicalize it to positive zero.
                if k == 0 && beta != 0. && c[(i, j)] == 0. {
                    if commit {
                        c[(i, j)] *= beta;
                    }
                    continue;
                }
                let old = (beta != 0.).then(|| [beta, c[(i, j)], 1.]);
                let terms = (0..k).map(|p| [alpha, a[(i, p)], b[(p, j)]]);
                let value = linearspan_core::exact::sum_triple_products(terms.chain(old))?;
                if commit {
                    c[(i, j)] = value;
                }
            }
        }
    }
    Ok(())
}

#[inline(always)]
fn try_gemm_overwrite(
    beta: f64,
    c: &mut MatMut<'_, f64>,
    alpha: f64,
    a: MatRef<'_, f64>,
    b: MatRef<'_, f64>,
) -> bool {
    let n = a.nrows();
    if n > 3 {
        return crate::simd::try_overwrite(beta, c, alpha, a, Some(b));
    }
    if alpha != 1.
        || beta != 0.
        || n == 0
        || a.ncols() != n
        || b.shape() != (n, n)
        || c.shape() != (n, n)
    {
        return false;
    }
    if n == 1 {
        let (x, y) = (a[(0, 0)], b[(0, 0)]);
        let v = x * y;
        if !v.is_finite() || (v == 0. && x != 0. && y != 0.) {
            return false;
        }
        c[(0, 0)] = v + 0.;
        return true;
    }
    // For row-major output form C^T = B^T A^T in the same depth order.
    let (out, left, right) = if c.row_stride() == 1 {
        (
            c.try_as_col_major_slice_mut(),
            a.try_as_col_major_slice(),
            b.try_as_col_major_slice(),
        )
    } else {
        (
            c.try_as_row_major_slice_mut(),
            b.try_as_row_major_slice(),
            a.try_as_row_major_slice(),
        )
    };
    let (Some(out), Some(left), Some(right)) = (out, left, right) else {
        return false;
    };
    if n == 2 {
        tiny_square::<2>(out, left, right)
    } else {
        tiny_square::<3>(out, left, right)
    }
}

#[inline(always)]
pub(crate) fn try_tiny_square_prechecked(
    beta: f64,
    c: &mut MatMut<'_, f64>,
    alpha: f64,
    a: MatRef<'_, f64>,
    b: MatRef<'_, f64>,
) -> bool {
    let n = a.nrows();
    if alpha != 1.
        || beta != 0.
        || !(1..=3).contains(&n)
        || a.ncols() != n
        || b.shape() != (n, n)
        || c.shape() != (n, n)
    {
        return false;
    }
    if n == 1 {
        c[(0, 0)] = a[(0, 0)] * b[(0, 0)] + 0.;
        return true;
    }
    let (out, left, right) = if c.row_stride() == 1 {
        (
            c.try_as_col_major_slice_mut(),
            a.try_as_col_major_slice(),
            b.try_as_col_major_slice(),
        )
    } else {
        (
            c.try_as_row_major_slice_mut(),
            b.try_as_row_major_slice(),
            a.try_as_row_major_slice(),
        )
    };
    let (Some(out), Some(left), Some(right)) = (out, left, right) else {
        return false;
    };
    if n == 2 {
        tiny_square_unchecked::<2>(out, left, right);
    } else {
        tiny_square_unchecked::<3>(out, left, right);
    }
    true
}

#[inline(always)]
fn tiny_square_unchecked<const N: usize>(out: &mut [f64], a: &[f64], b: &[f64]) {
    let (a, b, c) = (
        &a.as_chunks::<N>().0[..N],
        &b.as_chunks::<N>().0[..N],
        &mut out.as_chunks_mut::<N>().0[..N],
    );
    crate::blas1::with_fma(
        #[inline(always)]
        || {
            for j in 0..N {
                for i in 0..N {
                    c[j][i] = (0..N).fold(0., |s, p| a[p][i].mul_add(b[j][p], s));
                }
            }
        },
    );
}

#[inline(always)]
fn tiny_square<const N: usize>(out: &mut [f64], a: &[f64], b: &[f64]) -> bool {
    let (a, b, c) = (
        &a.as_chunks::<N>().0[..N],
        &b.as_chunks::<N>().0[..N],
        &mut out.as_chunks_mut::<N>().0[..N],
    );
    crate::blas1::with_fma(
        #[inline(always)]
        || {
            let mut safe = true;
            for j in 0..N {
                for i in 0..N {
                    safe &= ordinary(a[j][i]) & ordinary(b[j][i]);
                }
            }
            if safe {
                for j in 0..N {
                    for i in 0..N {
                        c[j][i] = (0..N).fold(0., |s, p| a[p][i].mul_add(b[j][p], s));
                    }
                }
            }
            safe
        },
    )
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
    mut frame: WorkspaceFrame<'_>,
) -> Result<()> {
    par.into().run(|par| {
        if try_gemm_overwrite(beta, &mut c, alpha, a, b) {
            return Ok(());
        }
        checked_gemm(beta, c, alpha, a, b, par, &mut frame, |c, frame| {
            crate::simd::gemm_dispatch_with_frame(beta, c, alpha, a, b, par, frame.reborrow())
        })
    })
}

#[cfg(test)]
mod tests {
    use linearspan_core::{Error, Mat, MatRef, Par, Workspace};

    use super::{gemm_into, gemm_into_with_frame, gemm_workspace_bytes};

    #[test]
    fn inactive_gemm_preserves_zero_signs_next_to_extreme_entries() {
        let a = Mat::from_fn(2, 1, |_, _| f64::NAN);
        let b = Mat::from_fn(1, 1, |_, _| f64::NAN);
        let mut c = Mat::from_fn(2, 1, |i, _| [f64::MAX, -0.][i]);
        let mut ws = Workspace::new();
        for beta in [1., 0.5, -1.] {
            let expected = [beta * c[(0, 0)], beta * c[(1, 0)]];
            gemm_into(
                beta,
                c.as_mut(),
                0.,
                a.as_ref(),
                b.as_ref(),
                Par::Seq,
                &mut ws,
            )
            .unwrap();
            for i in 0..2 {
                assert_eq!(c[(i, 0)].to_bits(), expected[i].to_bits());
            }
        }
    }

    #[test]
    fn compact_squares_match_ordered_fma_and_validate_before_writes() {
        for n in [1, 2, 3, 4, 8] {
            let mut ws = Workspace::new();
            let mut a = Mat::from_fn(n, n, |i, j| ((3 * i + 7 * j) as f64 - 1.) / 13.);
            let mut b = Mat::from_fn(n, n, |i, j| ((11 * i + j) as f64 - 3.) / 7.);
            let mut out = Mat::from_fn(n, n, |_, _| f64::NAN);
            for row in [false, true] {
                let (x, y, c) = if row {
                    (
                        b.as_ref().transpose(),
                        a.as_ref().transpose(),
                        out.as_mut().transpose_mut(),
                    )
                } else {
                    (a.as_ref(), b.as_ref(), out.as_mut())
                };
                gemm_into(0., c, 1., x, y, Par::Seq, &mut ws).unwrap();
                for j in 0..n {
                    for i in 0..n {
                        let want = (0..n).fold(0., |s, p| a[(i, p)].mul_add(b[(p, j)], s));
                        assert_eq!(out[(i, j)].to_bits(), want.to_bits());
                    }
                }
            }
            let before = out.clone();
            a[(n - 1, n - 1)] = f64::MAX;
            b[(n - 1, n - 1)] = 2.;
            assert!(matches!(
                gemm_into(
                    0.,
                    out.as_mut(),
                    1.,
                    a.as_ref(),
                    b.as_ref(),
                    Par::Seq,
                    &mut ws
                ),
                Err(Error::NumericalInstability { .. })
            ));
            assert_eq!(out, before);
            b[(n - 1, n - 1)] = f64::NAN;
            assert!(
                matches!(gemm_into(0.,out.as_mut(),1.,a.as_ref(), b.as_ref(),Par::Seq,&mut ws),
                Err(Error::NonFiniteInput{index,..}) if index==n*n-1)
            );
            let bad = b.as_ref().subcols(0, n - 1).unwrap();
            assert!(matches!(
                gemm_into(0., out.as_mut(), 1., a.as_ref(), bad, Par::Seq, &mut ws),
                Err(Error::DimensionMismatch { .. })
            ));
            assert_eq!(out, before);
        }
    }

    #[test]
    fn gemm_exact_recovery_includes_coefficients_and_padding() {
        let mut ws = Workspace::new();
        let u = f64::from_bits(1);
        let a = MatRef::from_col_major_slice(&[f64::MAX], 1, 1).unwrap();
        let b = MatRef::from_col_major_slice(&[2.], 1, 1).unwrap();
        let mut c = Mat::from_fn(1, 1, |_, _| f64::MAX);
        gemm_into_with_frame(-2., c.as_mut(), 1., a, b, Par::Seq, ws.scope()).unwrap();
        assert_eq!(c[(0, 0)].to_bits(), 0);
        gemm_into(0., c.as_mut(), 0.5, a, b, Par::Seq, &mut ws).unwrap();
        assert_eq!(c[(0, 0)], f64::MAX);
        let unused = MatRef::from_col_major_slice(&[f64::NAN], 1, 1).unwrap();
        assert!(matches!(
            gemm_into(2., c.as_mut(), 0., unused, unused, Par::Seq, &mut ws),
            Err(Error::NumericalInstability { .. })
        ));
        assert_eq!(c[(0, 0)], f64::MAX);
        let tiny = [u, f64::NAN, u];
        let x = MatRef::from_strided_slice(&tiny, 1, 2, 1, 2).unwrap();
        let y = MatRef::from_col_major_slice(&[0.5, 0.5], 2, 1).unwrap();
        gemm_into(0., c.as_mut(), 1., x, y, Par::Threads(2), &mut ws).unwrap();
        assert_eq!(c[(0, 0)], u);
        assert!(matches!(
            gemm_into(0., c.as_mut(), 0.5, x, y, Par::Seq, &mut ws),
            Err(Error::NumericalInstability { .. })
        ));
        assert_eq!(c[(0, 0)], u);
    }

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
        // Above direct-medium stack ceilings on every ISA (and > Miri KC = 32 under Miri) so
        // every backend exercises the packed-frame capacity check before mutating `out`.
        let (m, n, k) = if cfg!(miri) {
            (37, 41, 33)
        } else {
            (131, 133, 97)
        };
        let a = Mat::from_fn(m, k, |i, j| (i + j) as f64 * 0.1);
        let b = Mat::from_fn(k, n, |i, j| (i * j) as f64 * 0.2);
        let mut out = Mat::from_fn(m, n, |_, _| 1.0);
        let expected = out.clone();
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

        for (dm, dn, dk) in [(m, n, k), (37, 41, 23)] {
            let da = Mat::from_fn(dm, dk, |i, j| (i + j) as f64 * 0.1);
            let db = Mat::from_fn(dk, dn, |i, j| (i * j) as f64 * 0.2);
            let mut dout = Mat::from_fn(dm, dn, |_, _| 1.0);
            let mut dexp = dout.clone();
            gemm_into(
                1.0,
                dexp.as_mut(),
                -1.0,
                da.as_ref(),
                db.as_ref(),
                Par::Seq,
                &mut ws,
            )
            .unwrap();
            for par in [Par::Seq, Par::Threads(4)] {
                let bytes = gemm_workspace_bytes(dm, dn, dk, par).unwrap();
                let mut scratch = Workspace::with_capacity_bytes(bytes).unwrap();
                dout.as_mut().fill(1.0);
                gemm_into_with_frame(
                    1.0,
                    dout.as_mut(),
                    -1.0,
                    da.as_ref(),
                    db.as_ref(),
                    par,
                    scratch.scope(),
                )
                .unwrap();
                assert_eq!(dout, dexp);
            }
        }
    }

    #[test]
    fn fused_gemm_fails_closed_non_destructively_and_matches_across_threads() {
        let mut ws = Workspace::new();
        let cases: &[(usize, usize, usize)] = if cfg!(miri) {
            &[(24, 24, 20), (32, 24, 20)]
        } else {
            &[
                (64, 64, 64),
                (128, 128, 128),
                (256, 256, 256),
                (144, 130, 257),
                (300, 140, 260),
            ]
        };

        for &(m, n, k) in cases {
            let mut a = Mat::from_fn(m, k, |i, p| match (i + 5 * p) % 19 {
                0 => -0.0,
                1 => f64::from_bits(crate::products::FIRST),
                _ => (((i * 7 + p * 3) % 29) as f64 - 14.0) * 0.0625,
            });
            let mut b = Mat::from_fn(k, n, |p, j| match (3 * p + j) % 23 {
                0 => 0.0,
                1 => f64::from_bits(crate::products::END - 1),
                _ => (((p * 11 + j * 5) % 31) as f64 - 15.0) * 0.03125,
            });

            // 1. Ordinary inputs (including +-0.0 and inclusive window edges) match scalar & 4T 0-ULP.
            for (alpha, beta) in [(1.0, 0.0), (-0.75, 0.5)] {
                let mut c_seq = Mat::from_fn(m, n, |i, j| ((i + j) % 11) as f64 * 0.125);
                let mut c_par = c_seq.clone();
                let mut c_ref = c_seq.clone();
                gemm_into(
                    beta,
                    c_seq.as_mut(),
                    alpha,
                    a.as_ref(),
                    b.as_ref(),
                    Par::Seq,
                    &mut ws,
                )
                .unwrap();
                gemm_into(
                    beta,
                    c_par.as_mut(),
                    alpha,
                    a.as_ref(),
                    b.as_ref(),
                    Par::Threads(4),
                    &mut ws,
                )
                .unwrap();
                super::gemm_scalar_into(
                    beta,
                    c_ref.as_mut(),
                    alpha,
                    a.as_ref(),
                    b.as_ref(),
                    Par::Seq,
                    &mut ws,
                )
                .unwrap();
                for j in 0..n {
                    for i in 0..m {
                        assert_eq!(
                            c_seq[(i, j)].to_bits(),
                            c_par[(i, j)].to_bits(),
                            "1T != 4T at ({i},{j}) for ({m},{n},{k}) alpha={alpha} beta={beta}"
                        );
                        assert_eq!(
                            c_seq[(i, j)].to_bits(),
                            c_ref[(i, j)].to_bits(),
                            "SIMD != scalar at ({i},{j}) for ({m},{n},{k}) alpha={alpha} beta={beta}"
                        );
                    }
                }
            }

            // 2. Non-finite entries in first panel, later row panel, later KC panel, and B
            //    must leave C completely untouched and report the earliest canonical index.
            let mut c = Mat::from_fn(m, n, |i, j| ((i * 3 + j) % 17) as f64 - 8.0);
            let saved = c.clone();
            let a_last = (m - 1, k - 1);
            let b_last = (k - 1, n - 1);
            let saved_a = a[a_last];
            let saved_b = b[b_last];
            a[a_last] = f64::NAN;
            b[b_last] = f64::INFINITY;
            for par in [Par::Seq, Par::Threads(4)] {
                let err = gemm_into(0.0, c.as_mut(), 1.0, a.as_ref(), b.as_ref(), par, &mut ws)
                    .unwrap_err();
                assert_eq!(
                    err,
                    Error::NonFiniteInput {
                        name: "a".to_owned(),
                        index: (k - 1) * m + (m - 1),
                    }
                );
                assert_eq!(c, saved);
            }
            a[a_last] = saved_a;
            for par in [Par::Seq, Par::Threads(4)] {
                let err = gemm_into(0.0, c.as_mut(), 1.0, a.as_ref(), b.as_ref(), par, &mut ws)
                    .unwrap_err();
                assert_eq!(
                    err,
                    Error::NonFiniteInput {
                        name: "b".to_owned(),
                        index: (n - 1) * k + (k - 1),
                    }
                );
                assert_eq!(c, saved);
            }
            // Undersized frame must still report NonFiniteInput before AllocationFailed.
            let mut empty_ws = Workspace::new();
            let err = gemm_into_with_frame(
                0.0,
                c.as_mut(),
                1.0,
                a.as_ref(),
                b.as_ref(),
                Par::Seq,
                empty_ws.scope(),
            )
            .unwrap_err();
            assert_eq!(
                err,
                Error::NonFiniteInput {
                    name: "b".to_owned(),
                    index: (n - 1) * k + (k - 1),
                }
            );
            assert_eq!(c, saved);

            // Extreme finite overflow triggers exact fallback and fails closed without mutating C.
            a[a_last] = f64::MAX;
            b[b_last] = 2.0;
            let err = gemm_into(
                0.0,
                c.as_mut(),
                1.0,
                a.as_ref(),
                b.as_ref(),
                Par::Seq,
                &mut ws,
            )
            .unwrap_err();
            assert!(matches!(err, Error::NumericalInstability { .. }));
            assert_eq!(c, saved);
            a[a_last] = saved_a;
            b[b_last] = saved_b;
        }
    }

    #[test]
    fn wave7_tall_woodbury_medium_all_layouts_and_4t_match_scalar_zero_ulp() {
        let mut ws = Workspace::new();
        let shapes: &[(usize, usize, usize)] = if cfg!(miri) {
            &[(31, 17, 19), (65, 9, 17)]
        } else {
            &[
                (31, 31, 31),
                (32, 32, 32),
                (33, 33, 33),
                (47, 48, 49),
                (63, 64, 65),
                (95, 96, 97),
                (79, 17, 17),
                (129, 32, 32),
                (64, 16, 300),
                (300, 16, 64),
            ]
        };
        for &(m, n, k) in shapes {
            let a_cm = Mat::from_fn(m, k, |i, p| (((i * 7 + p * 3) % 29) as f64 - 14.0) * 0.0625);
            let b_cm = Mat::from_fn(k, n, |p, j| {
                (((p * 11 + j * 5) % 31) as f64 - 15.0) * 0.03125
            });
            let a_rm = a_cm.to_row_major();
            let b_rm = b_cm.to_row_major();
            let layout_triples: &[(bool, bool, bool)] = if m <= 97 && n <= 97 && k <= 97 {
                &[
                    (false, false, false),
                    (false, false, true),
                    (false, true, false),
                    (false, true, true),
                    (true, false, false),
                    (true, false, true),
                    (true, true, false),
                    (true, true, true),
                ]
            } else {
                &[(false, false, false), (false, true, false)]
            };
            for &(a_is_rm, b_is_rm, c_is_rm) in layout_triples {
                let a = if a_is_rm {
                    a_rm.as_ref()
                } else {
                    a_cm.as_ref()
                };
                let b = if b_is_rm {
                    b_rm.as_ref()
                } else {
                    b_cm.as_ref()
                };
                let mut c_seq = if c_is_rm {
                    Mat::from_fn_row_major(m, n, |i, j| ((i + j) % 7) as f64 * 0.125)
                } else {
                    Mat::from_fn(m, n, |i, j| ((i + j) % 7) as f64 * 0.125)
                };
                let mut c_par = c_seq.clone();
                let mut c_ref = c_seq.clone();
                gemm_into(0.0, c_seq.as_mut(), 1.0, a, b, Par::Seq, &mut ws).unwrap();
                gemm_into(0.0, c_par.as_mut(), 1.0, a, b, Par::Threads(4), &mut ws).unwrap();
                super::gemm_scalar_into(0.0, c_ref.as_mut(), 1.0, a, b, Par::Seq, &mut ws).unwrap();
                for j in 0..n {
                    for i in 0..m {
                        assert_eq!(c_seq[(i, j)].to_bits(), c_ref[(i, j)].to_bits());
                        assert_eq!(c_par[(i, j)].to_bits(), c_ref[(i, j)].to_bits());
                    }
                }
            }
        }
        #[cfg(not(miri))]
        {
            let n = 512;
            let a = Mat::from_fn(n, n, |i, p| {
                (((i * 13 + p * 7) % 37) as f64 - 18.0) * 0.03125
            });
            let b = Mat::from_fn(n, n, |p, j| {
                (((p * 5 + j * 17) % 41) as f64 - 20.0) * 0.03125
            });
            let mut c_seq = Mat::<f64>::zeros(n, n);
            let mut c_par = Mat::<f64>::zeros(n, n);
            gemm_into(
                0.0,
                c_seq.as_mut(),
                1.0,
                a.as_ref(),
                b.as_ref(),
                Par::Seq,
                &mut ws,
            )
            .unwrap();
            gemm_into(
                0.0,
                c_par.as_mut(),
                1.0,
                a.as_ref(),
                b.as_ref(),
                Par::Threads(4),
                &mut ws,
            )
            .unwrap();
            for j in 0..n {
                for i in 0..n {
                    assert_eq!(c_seq[(i, j)].to_bits(), c_par[(i, j)].to_bits());
                }
            }
        }
    }
}
