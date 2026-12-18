//! Level-3 BLAS matrix-matrix kernels (`gemm`, `syrk`, `gram_xtx`, `syrk_plus_diag`, fused
//! zero-copy `gram_xtwx`, all-direction blocked `trsm`, `symmetrize_in_place`, and exact
//! compensated `trace`).

use linearspan_core::{
    Error, Execution, MatMut, MatRef, Result, Workspace, WorkspaceFrame,
    validate_finite_slice_named,
};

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
    trsm_lower_left_in_place, trsm_lower_t_left_in_place, trsm_lower_t_right_in_place,
    trsm_unit_lower_left_in_place, trsm_upper_left_in_place, trsm_upper_right_in_place,
    trsm_upper_t_left_in_place,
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

#[inline]
fn validate_gemm(
    beta: f64,
    c: MatRef<'_, f64>,
    alpha: f64,
    a: MatRef<'_, f64>,
    b: MatRef<'_, f64>,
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
    if !c.is_empty() {
        if alpha != 0.0 && a.ncols() != 0 {
            validate_active("a", a)?;
            validate_active("b", b)?;
        }
        if beta != 0.0 {
            validate_active("c", c)?;
        }
    }
    Ok(())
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
    c: MatMut<'_, f64>,
    alpha: f64,
    a: MatRef<'_, f64>,
    b: MatRef<'_, f64>,
    par: impl Into<Execution<'exec>>,
    frame: WorkspaceFrame<'_>,
) -> Result<()> {
    validate_gemm(beta, c.as_ref(), alpha, a, b)?;
    par.into()
        .run(|par| crate::simd::gemm_dispatch_with_frame(beta, c, alpha, a, b, par, frame))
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
