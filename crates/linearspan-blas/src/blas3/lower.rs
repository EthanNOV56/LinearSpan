//! Lower-triangle updates for blocked dense factorizations.
use crate::simd::{syr2k_lower_dispatch, syrk_lower_dispatch};
use linearspan_core::{
    Error, Execution, MatMut, MatRef, Par, Result, Workspace, WorkspaceFrame,
    validate_finite_mat_named, validate_finite_slice_named, validate_square_mat,
};

/// Obtain scratch only once the kernel has selected its packing strategy.
/// The driver's single try_alloc checks the entire slab budget before any writes.
pub(crate) trait SymmetricScratch {
    fn packing_frame(&mut self, elems: usize) -> Result<WorkspaceFrame<'_>>;
}

impl SymmetricScratch for Workspace {
    fn packing_frame(&mut self, elems: usize) -> Result<WorkspaceFrame<'_>> {
        self.try_scope(Self::bytes_for::<f64>(elems)?)
    }
}

impl SymmetricScratch for WorkspaceFrame<'_> {
    fn packing_frame(&mut self, _: usize) -> Result<WorkspaceFrame<'_>> {
        Ok(self.reborrow())
    }
}

pub(super) fn validate_syrk(c: MatRef<'_, f64>, a: MatRef<'_, f64>) -> Result<()> {
    let n = validate_square_mat(c)?;
    if a.nrows() != n {
        return Err(Error::DimensionMismatch {
            context: "syrk a.nrows vs c.nrows".to_owned(),
            expected: n,
            actual: a.nrows(),
        });
    }
    Ok(())
}

// Shape checks precede this call, so A and B have the same logical size.
pub(super) fn validate_lower_inputs(
    beta: f64,
    c: MatRef<'_, f64>,
    alpha: f64,
    a: MatRef<'_, f64>,
    b: Option<MatRef<'_, f64>>,
) -> Result<()> {
    validate_finite_slice_named("alpha", &[alpha])?;
    validate_finite_slice_named("beta", &[beta])?;
    let n = c.nrows();
    // Read-only views can repeat columns even if their logical size overflows.
    super::check_factor_size(a)?;
    if alpha != 0.0 && a.ncols() != 0 {
        super::validate_active("a", a)?;
        if let Some(b) = b {
            super::validate_active("b", b)?;
        }
    }
    if beta != 0.0 && !crate::simd::scan_fast_path::<false>(c, true) {
        for j in 0..n {
            let active = c.submatrix(j, j, n - j, 1)?;
            validate_finite_mat_named("c", active).map_err(|error| match error {
                Error::NonFiniteInput { name, index } => Error::NonFiniteInput {
                    name,
                    index: j * n + j + index,
                },
                other => other,
            })?;
        }
    }
    Ok(())
}

/// Update the lower triangle of `C = beta C + alpha A Aᵀ` for blocked Cholesky.
/// Leaves the strict upper triangle untouched and ignores old entries when `beta == 0`.
///
/// # Errors
/// Rejects logical size overflow and non-finite coefficients or active matrix entries
/// before writing. Factors are ignored when `alpha == 0`.
/// Returns an error if C is not square, row counts differ or workspace growth fails.
pub fn syrk_lower_into<'exec>(
    beta: f64,
    c: MatMut<'_, f64>,
    alpha: f64,
    a: MatRef<'_, f64>,
    par: impl Into<Execution<'exec>>,
    ws: &mut Workspace,
) -> Result<()> {
    par.into()
        .run(|par| checked_syrk_lower(beta, c, alpha, a, par, ws))
}

/// Perform [`syrk_lower_into`] within a fixed frame. StatOxide's blocked Cholesky
/// keeps the original diagonal and pivot monitoring buffers live alongside this
/// scratch. Reserve [`super::syrk_lower_workspace_bytes`] bytes for the largest panel.
///
/// # Errors
/// Returns the input errors of [`syrk_lower_into`] or [`Error::AllocationFailed`]
/// if the selected kernel cannot fit in the frame. Errors leave C untouched.
pub fn syrk_lower_into_with_frame<'exec>(
    beta: f64,
    c: MatMut<'_, f64>,
    alpha: f64,
    a: MatRef<'_, f64>,
    par: impl Into<Execution<'exec>>,
    mut scratch: WorkspaceFrame<'_>,
) -> Result<()> {
    par.into()
        .run(|par| checked_syrk_lower(beta, c, alpha, a, par, &mut scratch))
}

fn checked_syrk_lower(
    beta: f64,
    c: MatMut<'_, f64>,
    alpha: f64,
    a: MatRef<'_, f64>,
    par: Par,
    ws: &mut dyn SymmetricScratch,
) -> Result<()> {
    validate_syrk(c.as_ref(), a)?;
    validate_lower_inputs(beta, c.as_ref(), alpha, a, None)?;
    syrk_lower_dispatch(beta, c, alpha, a, par, ws)
}

/// Update the lower triangle of `C = beta C + alpha (A Bᵀ + B Aᵀ)` for `SymEig` reduction.
/// Leaves the strict upper triangle untouched and ignores old entries when `beta == 0`.
///
/// # Errors
/// Rejects logical size overflow and non-finite coefficients or active matrix entries
/// before writing. Factors are ignored when `alpha == 0`.
/// Returns an error if C is not square, row counts differ, A and B have different
/// column counts or workspace growth fails.
pub fn syr2k_lower_into<'exec>(
    beta: f64,
    c: MatMut<'_, f64>,
    alpha: f64,
    a: MatRef<'_, f64>,
    b: MatRef<'_, f64>,
    par: impl Into<Execution<'exec>>,
    ws: &mut Workspace,
) -> Result<()> {
    validate_syrk(c.as_ref(), a)?;
    for (context, expected, actual) in [
        ("syr2k b.nrows vs a.nrows", a.nrows(), b.nrows()),
        ("syr2k b.ncols vs a.ncols", a.ncols(), b.ncols()),
    ] {
        if expected != actual {
            return Err(Error::DimensionMismatch {
                context: context.to_owned(),
                expected,
                actual,
            });
        }
    }
    validate_lower_inputs(beta, c.as_ref(), alpha, a, Some(b))?;
    par.into()
        .run(|par| syr2k_lower_dispatch(beta, c, alpha, a, b, par, ws))
}

/// Scale only the active triangle on zero-depth or zero-alpha updates.
pub(crate) fn scale_or_zero_symmetric(mut c: MatMut<'_, f64>, beta: f64, mirror_upper: bool) {
    let n = c.nrows();
    if beta == 0.0 {
        if mirror_upper {
            c.fill(0.0);
        } else {
            for j in 0..n {
                if let Some(col_s) = c.col_slice_mut(j, j, n - j) {
                    col_s.fill(0.0);
                } else {
                    for i in j..n {
                        c[(i, j)] = 0.0;
                    }
                }
            }
        }
    } else if mirror_upper {
        for j in 0..n {
            c[(j, j)] *= beta;
            for i in (j + 1)..n {
                let v = c[(i, j)] * beta;
                c[(i, j)] = v;
                c[(j, i)] = v;
            }
        }
    } else if beta != 1.0 {
        for j in 0..n {
            if let Some(col_s) = c.col_slice_mut(j, j, n - j) {
                for v in col_s {
                    *v *= beta;
                }
            } else {
                for i in j..n {
                    c[(i, j)] *= beta;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{syr2k_lower_into, syrk_lower_into, syrk_lower_into_with_frame};
    use crate::blas3::syrk_lower_workspace_bytes;
    use linearspan_core::{Error, Mat, MatRef, Par, Workspace};

    #[test]
    fn lower_frame_checks_inputs_and_capacity_before_writing() {
        let n = 37;
        let a = Mat::from_fn(n, 7, |_, _| 2.);
        let mut c = Mat::from_fn(n, n, |_, _| 3.);
        let original = c.clone();
        let mut ws = Workspace::new();
        let mut run = |a| syrk_lower_into_with_frame(1., c.as_mut(), -1., a, Par::Seq, ws.scope());
        assert!(matches!(
            run(a.as_ref().transpose()),
            Err(Error::DimensionMismatch { .. })
        ));
        let err = run(a.as_ref()).unwrap_err();
        assert!(matches!(err, Error::AllocationFailed { align: 64, .. }));
        let Error::AllocationFailed { bytes, .. } = err else {
            return;
        };
        assert!(bytes <= syrk_lower_workspace_bytes(n, 7, Par::Seq).unwrap());
        assert_eq!(c, original);
        let mut short = Workspace::with_capacity_bytes(bytes - 64).unwrap();
        assert!(matches!(
            syrk_lower_into_with_frame(1., c.as_mut(), -1., a.as_ref(), Par::Seq, short.scope()),
            Err(Error::AllocationFailed { .. })
        ));
        assert_eq!(c, original);
        syrk_lower_into_with_frame(0., c.as_mut(), 0., a.as_ref(), Par::Seq, ws.scope()).unwrap();
        assert_eq!([c[(0, 0)], c[(0, 1)]], [0., 3.]);
    }

    #[test]
    fn lower_frame_reuses_panel_budget_and_preserves_upper_bits() {
        let largest = if cfg!(miri) { (37, 17) } else { (451, 64) };
        for par in [Par::Seq, Par::Threads(4)] {
            let bytes = syrk_lower_workspace_bytes(largest.0, largest.1, par).unwrap();
            let mut ws = Workspace::with_capacity_bytes(64 + bytes).unwrap();
            let (live, mut scratch) = ws.scope().try_alloc::<f64>(8).unwrap();
            live.fill(5.);
            for (n, k) in [largest, (37, 7), (16, 17), (8, 3), (5, 0)] {
                let needed = syrk_lower_workspace_bytes(n, k, par).unwrap();
                assert!(needed <= bytes);
                let a = Mat::from_fn(n, k, |i, j| ((i + j) % 7) as f64 * 0.1);
                let mut c = Mat::from_fn(n, n, |i, j| {
                    if i < j {
                        f64::from_bits(f64::NAN.to_bits() | 42)
                    } else {
                        1.
                    }
                });
                let mut expected = c.clone();
                syrk_lower_into(
                    1.,
                    expected.as_mut(),
                    -1.,
                    a.as_ref(),
                    Par::Seq,
                    &mut Workspace::new(),
                )
                .unwrap();
                syrk_lower_into_with_frame(
                    1.,
                    c.as_mut(),
                    -1.,
                    a.as_ref(),
                    par,
                    scratch.reborrow(),
                )
                .unwrap();
                for j in 0..n {
                    for i in 0..n {
                        assert_eq!(c[(i, j)].to_bits(), expected[(i, j)].to_bits());
                    }
                }
                assert_eq!(live, &[5.; 8]);
            }
        }
    }

    #[test]
    fn lower_updates_preserve_upper_bits_and_ignore_old_nan() {
        let mut ws = Workspace::new();
        let a = Mat::from_fn(2, 1, |i, _| [2., 3.][i]);
        let b = Mat::from_fn(2, 1, |i, _| [5., 7.][i]);
        let sentinel = f64::from_bits(f64::NAN.to_bits() | 42);
        let mut c = Mat::from_fn_row_major(2, 2, |_, _| sentinel);
        syrk_lower_into(0., c.as_mut(), -1., a.as_ref(), Par::Seq, &mut ws).unwrap();
        assert_eq!([c[(0, 0)], c[(1, 0)], c[(1, 1)]], [-4., -6., -9.]);
        assert_eq!(c[(0, 1)].to_bits(), sentinel.to_bits());

        let mut c = Mat::from_fn(2, 2, |_, _| sentinel);
        syr2k_lower_into(
            0.,
            c.as_mut(),
            1.,
            a.as_ref(),
            b.as_ref(),
            Par::Seq,
            &mut ws,
        )
        .unwrap();
        assert_eq!([c[(0, 0)], c[(1, 0)], c[(1, 1)]], [20., 29., 42.]);
        assert_eq!(c[(0, 1)].to_bits(), sentinel.to_bits());

        let empty = Mat::zeros(2, 0);
        syrk_lower_into(-2., c.as_mut(), 1., empty.as_ref(), Par::Seq, &mut ws).unwrap();
        assert_eq!([c[(0, 0)], c[(1, 0)], c[(1, 1)]], [-40., -58., -84.]);
        syr2k_lower_into(
            0.,
            c.as_mut(),
            0.,
            a.as_ref(),
            b.as_ref(),
            Par::Seq,
            &mut ws,
        )
        .unwrap();
        assert_eq!([c[(0, 0)], c[(1, 0)], c[(1, 1)]], [0.; 3]);
        assert_eq!(c[(0, 1)].to_bits(), sentinel.to_bits());
    }

    #[test]
    fn lower_updates_validate_shapes_before_writing() {
        let mut ws = Workspace::new();
        let a = Mat::zeros(2, 1);
        let mut c = Mat::from_fn(2, 2, |_, _| 9.);
        for b in [Mat::zeros(1, 1), Mat::zeros(2, 2)] {
            assert!(matches!(
                syr2k_lower_into(
                    0.,
                    c.as_mut(),
                    1.,
                    a.as_ref(),
                    b.as_ref(),
                    Par::Seq,
                    &mut ws
                ),
                Err(Error::DimensionMismatch { .. })
            ));
        }
        assert!(matches!(
            syrk_lower_into(
                0.,
                c.as_mut(),
                1.,
                a.as_ref().transpose(),
                Par::Seq,
                &mut ws
            ),
            Err(Error::DimensionMismatch { .. })
        ));
        assert_eq!(c[(0, 0)], 9.);
    }

    #[test]
    fn lower_updates_validate_active_entries_before_writing() {
        let mut ws = Workspace::new();
        let a = Mat::zeros(3, 2);
        let mut b = Mat::zeros_row_major(3, 2);
        b[(0, 1)] = f64::NAN;
        b[(2, 0)] = f64::INFINITY;
        let mut c = Mat::from_fn_row_major(3, 3, |i, j| if i < j { f64::NAN } else { 7.0 });
        for (alpha, beta, expected) in [(f64::NAN, 0.0, "alpha"), (0.0, f64::NEG_INFINITY, "beta")]
        {
            assert_eq!(
                syrk_lower_into(beta, c.as_mut(), alpha, a.as_ref(), Par::Seq, &mut ws),
                Err(Error::NonFiniteInput {
                    name: expected.to_owned(),
                    index: 0
                })
            );
        }
        assert_eq!(
            syrk_lower_into(0., c.as_mut(), 1., b.as_ref(), Par::Seq, &mut ws),
            Err(Error::NonFiniteInput {
                name: "a".to_owned(),
                index: 2
            })
        );
        assert_eq!(
            syr2k_lower_into(
                0.,
                c.as_mut(),
                1.,
                a.as_ref(),
                b.as_ref(),
                Par::Seq,
                &mut ws
            ),
            Err(Error::NonFiniteInput {
                name: "b".to_owned(),
                index: 2
            })
        );
        c[(2, 1)] = f64::NEG_INFINITY;
        assert_eq!(
            syrk_lower_into(2., c.as_mut(), 0., a.as_ref(), Par::Seq, &mut ws),
            Err(Error::NonFiniteInput {
                name: "c".to_owned(),
                index: 5
            })
        );
        assert_eq!(c[(0, 0)], 7.);
        c[(2, 1)] = 7.;
        syr2k_lower_into(
            2.,
            c.as_mut(),
            0.,
            b.as_ref(),
            b.as_ref(),
            Par::Seq,
            &mut ws,
        )
        .unwrap();
        assert_eq!(c[(2, 1)], 14.);
        assert!(c[(0, 1)].is_nan());
    }

    #[test]
    fn lower_updates_reject_overflowing_repeated_views() {
        let mut ws = Workspace::new();
        let a = MatRef::from_strided_slice(&[1.], 2, usize::MAX, 0, 0).unwrap();
        let mut c = Mat::zeros(2, 2);
        assert!(matches!(
            syr2k_lower_into(0., c.as_mut(), 1., a, a, Par::Seq, &mut ws),
            Err(Error::InvalidInput { .. })
        ));
    }
}
