//! Level-3 BLAS matrix-matrix kernels (`gemm`, `syrk`, `gram_xtx`, `syrk_plus_diag`, fused
//! zero-copy `gram_xtwx`, all-direction blocked `trsm`, `symmetrize_in_place`, and exact
//! compensated `trace`).

use linearspan_core::{Error, MatMut, MatRef, Par, Result, WorkspaceFrame};

mod gemm;
mod lower;
mod trsm;

pub(crate) use lower::scale_or_zero_symmetric;
pub use lower::{syr2k_lower_into, syrk_lower_into};

pub use gemm::{
    gemm, gemm_into, gemm_workspace_bytes, gram_xtwx_into, gram_xtx_into, symmetrize_in_place,
    syrk_into, syrk_plus_diag_into, trace,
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

#[inline]
fn validate_gemm_shapes(c: MatRef<'_, f64>, a: MatRef<'_, f64>, b: MatRef<'_, f64>) -> Result<()> {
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
    Ok(())
}

/// Compute `C = beta * C + alpha * A * B` as in [`gemm_into`] using a caller-provided
/// frame. Blocked LU in `linearspan-dense` keeps a panel copy in the same workspace
/// and passes the disjoint remainder here. Reserve [`gemm_workspace_bytes`] bytes for
/// the frame using the same dimensions and parallelism policy.
///
/// # Errors
///
/// Returns [`Error::DimensionMismatch`] on incompatible matrix dimensions or
/// [`Error::AllocationFailed`] if the selected kernel cannot fit in `frame`.
pub fn gemm_into_with_frame(
    beta: f64,
    c: MatMut<'_, f64>,
    alpha: f64,
    a: MatRef<'_, f64>,
    b: MatRef<'_, f64>,
    par: Par,
    frame: WorkspaceFrame<'_>,
) -> Result<()> {
    validate_gemm_shapes(c.as_ref(), a, b)?;
    crate::simd::gemm_dispatch_with_frame(beta, c, alpha, a, b, par, frame)
}

#[cfg(test)]
mod tests {
    use linearspan_core::{Error, Mat, Par, Workspace};

    use super::{gemm_into, gemm_into_with_frame, gemm_workspace_bytes};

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
