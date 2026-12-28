//! Pre-validated dense matrix handles ([`ValidatedMatRef`] and [`ValidatedMat`]) that verify
//! finiteness and classify operand magnitude range once on construction, amortizing per-call
//! $O(m n)$ input validation scans across repeated BLAS-2 and BLAS-3 hot loops while preserving
//! exact `0`-ULP bitwise parity with top-level [`crate`] entry points.

use linearspan_core::{
    Error, Execution, Float, Mat, MatMut, MatRef, Result, Workspace, WorkspaceFrame,
    validate_finite_mat_named, validate_finite_slice_named, validate_square_mat,
};

use crate::products::{
    bounded_gradual, bounded_gradual_slice, ordinary, ordinary_matrix, ordinary_slice,
};

/// Compact 1-byte cached magnitude classification for a validated finite matrix.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum MatrixRangeClass {
    /// Every entry is `0.0` or in `[2^-280, 2^280)` (`is_ordinary() == true`).
    /// Fast-paths all strict and gradual BLAS-2/3 kernels with zero matrix re-scans.
    Ordinary,
    /// Every entry is finite with `|v| < 2^280`, with at least one nonzero entry `< 2^-280`.
    /// Fast-paths [`ValidatedMatRef::gemv_gradual_into`] directly via SIMD with zero matrix
    /// re-scans, while routing strict BLAS-2/3 kernels to exact recovery.
    SubOrdinary,
    /// Every entry is finite, with at least one entry `|v| >= 2^280`.
    /// Routes directly to exact recovery without re-scanning for `NaN`/`±Inf`.
    Extreme,
}

#[inline]
fn scan_slice_range(slice: &[f64], all_finite: &mut bool, all_ord: &mut bool, all_grad: &mut bool) {
    for &x in slice {
        *all_finite &= x.is_finite();
        *all_ord &= ordinary(x);
        *all_grad &= bounded_gradual(x);
    }
}

fn classify_matrix(mat: MatRef<'_, f64>) -> Result<MatrixRangeClass> {
    crate::blas3::check_factor_size(mat)?;
    if mat.is_empty() || crate::simd::scan_fast_path::<true>(mat, false) {
        return Ok(MatrixRangeClass::Ordinary);
    }

    let mut all_finite = true;
    let mut all_ord = true;
    let mut all_grad = true;

    if let Some(flat) = mat
        .try_as_col_major_slice()
        .or_else(|| mat.try_as_row_major_slice())
    {
        scan_slice_range(flat, &mut all_finite, &mut all_ord, &mut all_grad);
    } else if let Some((data, stride)) = mat.try_strided_col_major() {
        let nrows = mat.nrows();
        for j in 0..mat.ncols() {
            let start = j * stride;
            scan_slice_range(
                &data[start..start + nrows],
                &mut all_finite,
                &mut all_ord,
                &mut all_grad,
            );
        }
    } else if let Some((data, stride)) = mat.try_strided_row_major() {
        let ncols = mat.ncols();
        for i in 0..mat.nrows() {
            let start = i * stride;
            scan_slice_range(
                &data[start..start + ncols],
                &mut all_finite,
                &mut all_ord,
                &mut all_grad,
            );
        }
    } else {
        let cols = if mat.col_stride() == 0 {
            1
        } else {
            mat.ncols()
        };
        let rows = if mat.row_stride() == 0 {
            1
        } else {
            mat.nrows()
        };
        for j in 0..cols {
            for i in 0..rows {
                let x = mat[(i, j)];
                all_finite &= x.is_finite();
                all_ord &= ordinary(x);
                all_grad &= bounded_gradual(x);
            }
        }
    }

    if !all_finite {
        validate_finite_mat_named("matrix", mat)?;
    }

    if all_ord {
        Ok(MatrixRangeClass::Ordinary)
    } else if all_grad {
        Ok(MatrixRangeClass::SubOrdinary)
    } else {
        Ok(MatrixRangeClass::Extreme)
    }
}

mod private {
    pub trait Sealed {}
}

/// Sealed trait abstracting the right-hand-side matrix operand of
/// [`ValidatedMatRef::gemm_into`] and [`ValidatedMatRef::gemm_into_with_frame`].
///
/// Accepts raw [`MatRef<'b, f64>`] (validated once on active calls) as well as pre-validated
/// [`ValidatedMatRef<'b, f64>`], `&ValidatedMatRef<'b, f64>`, and `&'b ValidatedMat<f64>`
/// (eliminating the $O(k n)$ validation scan of $B$ as well as $A$).
pub trait GemmRhs<'b>: private::Sealed {
    #[doc(hidden)]
    fn into_gemm_rhs(self) -> (MatRef<'b, f64>, Option<bool>);
}

impl<'b> private::Sealed for MatRef<'b, f64> {}
impl<'b> GemmRhs<'b> for MatRef<'b, f64> {
    #[inline]
    fn into_gemm_rhs(self) -> (MatRef<'b, f64>, Option<bool>) {
        (self, None)
    }
}

impl<'b> private::Sealed for ValidatedMatRef<'b, f64> {}
impl<'b> GemmRhs<'b> for ValidatedMatRef<'b, f64> {
    #[inline]
    fn into_gemm_rhs(self) -> (MatRef<'b, f64>, Option<bool>) {
        (self.mat, Some(self.is_ordinary()))
    }
}

impl<'b> private::Sealed for &ValidatedMatRef<'b, f64> {}
impl<'b> GemmRhs<'b> for &ValidatedMatRef<'b, f64> {
    #[inline]
    fn into_gemm_rhs(self) -> (MatRef<'b, f64>, Option<bool>) {
        (self.mat, Some(self.is_ordinary()))
    }
}

impl private::Sealed for &ValidatedMat<f64> {}
impl<'b> GemmRhs<'b> for &'b ValidatedMat<f64> {
    #[inline]
    fn into_gemm_rhs(self) -> (MatRef<'b, f64>, Option<bool>) {
        (self.mat.as_ref(), Some(self.is_ordinary()))
    }
}

/// Immutable strided matrix view whose entries have been validated finite and range-classified
/// once at construction.
///
/// Passing a [`ValidatedMatRef`] into repeated BLAS-2/3 loops (such as Krylov/CG matvecs,
/// IRLS weighted Gram updates, or multi-RHS products) eliminates redundant $O(m n)$ matrix
/// validation passes while maintaining exact `0`-ULP bitwise parity with top-level BLAS calls
/// and strictly `0` heap allocations after workspace warm-up.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ValidatedMatRef<'a, T: Float = f64> {
    mat: MatRef<'a, T>,
    range: MatrixRangeClass,
}

impl<'a, T: Float> ValidatedMatRef<'a, T> {
    /// Returns the underlying immutable [`MatRef`].
    #[inline]
    #[must_use]
    pub const fn as_mat_ref(&self) -> MatRef<'a, T> {
        self.mat
    }

    /// Returns the number of rows.
    #[inline]
    #[must_use]
    pub const fn nrows(&self) -> usize {
        self.mat.nrows()
    }

    /// Returns the number of columns.
    #[inline]
    #[must_use]
    pub const fn ncols(&self) -> usize {
        self.mat.ncols()
    }

    /// Returns `(nrows, ncols)`.
    #[inline]
    #[must_use]
    pub const fn shape(&self) -> (usize, usize) {
        self.mat.shape()
    }

    /// Returns `true` if `nrows == 0 || ncols == 0`.
    #[inline]
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.mat.is_empty()
    }

    /// Returns `true` if every entry is `0.0` or lies in the ordinary-product window
    /// `[2^-280, 2^280)`, enabling direct zero-scan SIMD dispatch for all strict and gradual
    /// BLAS-2/3 kernels.
    #[inline]
    #[must_use]
    pub const fn is_ordinary(&self) -> bool {
        matches!(self.range, MatrixRangeClass::Ordinary)
    }

    /// Returns the zero-copy logical transpose of this validated view in $O(1)$, preserving its
    /// cached finiteness and range classification without re-scanning.
    #[inline]
    #[must_use]
    pub const fn transpose(self) -> Self {
        Self {
            mat: self.mat.transpose(),
            range: self.range,
        }
    }
}

impl<'a> ValidatedMatRef<'a, f64> {
    /// Validate that `mat`'s byte size fits in `usize` and every live entry is finite,
    /// caching its magnitude classification in a single layout-aware pass.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidInput`] if `nrows * ncols * size_of::<f64>()` overflows `usize`,
    /// or [`Error::NonFiniteInput`] at the earliest canonical column-major offending index
    /// (`col * nrows + row`, with `name == "matrix"`) if any live entry is `NaN` or infinite.
    pub fn new(mat: MatRef<'a, f64>) -> Result<Self> {
        let range = classify_matrix(mat)?;
        Ok(Self { mat, range })
    }

    /// Compute $y \leftarrow \beta y + \alpha A x$ in place without re-scanning `self`,
    /// maintaining exact `0`-ULP bitwise parity with [`crate::gemv_into`] and strictly `0`
    /// heap allocations.
    ///
    /// Call `self.transpose().gemv_into(beta, y, alpha, x)` for zero-scan $A^\top x$ matching
    /// [`crate::gemv_t_into`].
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`] if `x.len() != self.ncols()` or
    /// `y.len() != self.nrows()`, [`Error::NonFiniteInput`] for non-finite `alpha`, `beta`,
    /// `x`, or active `y`, or [`Error::NumericalInstability`] if an out-of-range result occurs.
    /// Errors leave `y` unchanged.
    pub fn gemv_into(&self, beta: f64, y: &mut [f64], alpha: f64, x: &[f64]) -> Result<()> {
        self.gemv_prevalidated::<false>(beta, y, alpha, x)
    }

    /// Compute $y \leftarrow \beta y + \alpha A x$ in place with IEEE-754 gradual underflow
    /// and zero re-scan of `self`, maintaining exact `0`-ULP bitwise parity with
    /// [`crate::gemv_gradual_into`] and strictly `0` heap allocations.
    ///
    /// Both ordinary matrices and sub-ordinary matrices (`|v| < 2^280`, including subnormals
    /// and `1e-200`) execute directly in a single SIMD pass with zero big-integer calls.
    /// Call `self.transpose().gemv_gradual_into(beta, y, alpha, x)` for zero-scan $A^\top x$
    /// matching [`crate::gemv_t_gradual_into`].
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`] if `x.len() != self.ncols()` or
    /// `y.len() != self.nrows()`, [`Error::NonFiniteInput`] for non-finite `alpha`, `beta`,
    /// `x`, or active `y`, or [`Error::NumericalInstability`] if any row overflows `f64::MAX`.
    /// Errors leave `y` unchanged.
    pub fn gemv_gradual_into(&self, beta: f64, y: &mut [f64], alpha: f64, x: &[f64]) -> Result<()> {
        self.gemv_prevalidated::<true>(beta, y, alpha, x)
    }

    fn gemv_prevalidated<const GRADUAL: bool>(
        &self,
        beta: f64,
        y: &mut [f64],
        alpha: f64,
        x: &[f64],
    ) -> Result<()> {
        if x.len() != self.ncols() {
            return Err(Error::DimensionMismatch {
                context: "gemv x length".to_owned(),
                expected: self.ncols(),
                actual: x.len(),
            });
        }
        if y.len() != self.nrows() {
            return Err(Error::DimensionMismatch {
                context: "gemv y length".to_owned(),
                expected: self.nrows(),
                actual: y.len(),
            });
        }
        validate_finite_slice_named("alpha", &[alpha])?;
        validate_finite_slice_named("beta", &[beta])?;
        if y.is_empty() || x.is_empty() || alpha == 0.0 {
            if beta != 0.0 {
                validate_finite_slice_named("y", y)?;
                if beta != 1.0 {
                    for &v in y.iter() {
                        let z = beta * v;
                        if !z.is_finite() || (!GRADUAL && v != 0.0 && z == 0.0) {
                            return Err(Error::NumericalInstability {
                                detail: "GEMV scaled entry outside f64 range".to_owned(),
                            });
                        }
                    }
                }
            }
            return crate::blas2::gemv_impl(beta, y, alpha, self.mat, x);
        }

        let safe_scalars = if GRADUAL {
            bounded_gradual(alpha) && bounded_gradual(beta)
        } else {
            ordinary(alpha) && ordinary(beta)
        };
        let common = if GRADUAL {
            bounded_gradual_slice("x", x)?
        } else {
            ordinary_slice("x", x)?
        } && safe_scalars;
        let output = beta == 0.0
            || if GRADUAL {
                bounded_gradual_slice("y", y)?
            } else {
                ordinary_slice("y", y)?
            };
        let matrix = if GRADUAL {
            !matches!(self.range, MatrixRangeClass::Extreme)
        } else {
            matches!(self.range, MatrixRangeClass::Ordinary)
        };
        if common && matrix && output {
            return crate::blas2::gemv_impl(beta, y, alpha, self.mat, x);
        }
        // Preserve 0-ULP parity with top-level `gemv[_gradual]_into` when `x[j] == 0.0` masks
        // every out-of-range column of a non-ordinary matrix.
        if !matrix && common && output && x.contains(&0.0) {
            let in_range = |v: f64| {
                if GRADUAL {
                    bounded_gradual(v)
                } else {
                    ordinary(v)
                }
            };
            let active_ok = (0..self.ncols())
                .all(|j| x[j] == 0.0 || (0..self.nrows()).all(|i| in_range(self.mat[(i, j)])));
            if active_ok {
                return crate::blas2::gemv_impl(beta, y, alpha, self.mat, x);
            }
        }
        crate::blas2::gemv_exceptional_fallback::<GRADUAL>(
            beta, y, alpha, self.mat, x, common, matrix,
        )
    }

    /// Compute $C \leftarrow \beta C + \alpha A B$ in place without re-scanning `self` (and
    /// without re-scanning `b` when `b` is itself a [`ValidatedMatRef`] or [`ValidatedMat`]),
    /// maintaining exact `0`-ULP bitwise parity with [`crate::gemm_into`] and strictly `0`
    /// heap allocations after [`Workspace`] warm-up.
    ///
    /// # Errors
    ///
    /// Checks the same shape, finiteness, range, and workspace invariants as
    /// [`crate::gemm_into`], leaving `c` unchanged on error.
    pub fn gemm_into<'exec, 'b, R: GemmRhs<'b>>(
        &self,
        beta: f64,
        mut c: MatMut<'_, f64>,
        alpha: f64,
        b: R,
        par: impl Into<Execution<'exec>>,
        ws: &mut Workspace,
    ) -> Result<()> {
        let (b_mat, b_ord) = b.into_gemm_rhs();
        if prepare_gemm_prevalidated(beta, &mut c, alpha, *self, b_mat, b_ord)? {
            return Ok(());
        }
        par.into()
            .run(|par| crate::simd::gemm_dispatch(beta, c, alpha, self.mat, b_mat, par, ws))
    }

    /// Compute $C \leftarrow \beta C + \alpha A B$ in place using a caller-provided
    /// [`WorkspaceFrame`] without re-scanning `self` (or a pre-validated `b`), maintaining
    /// exact `0`-ULP bitwise parity with [`crate::blas3::gemm_into_with_frame`].
    ///
    /// # Errors
    ///
    /// Checks the same shape, finiteness, range, and frame-capacity invariants as
    /// [`crate::blas3::gemm_into_with_frame`], leaving `c` unchanged on error.
    pub fn gemm_into_with_frame<'exec, 'b, R: GemmRhs<'b>>(
        &self,
        beta: f64,
        mut c: MatMut<'_, f64>,
        alpha: f64,
        b: R,
        par: impl Into<Execution<'exec>>,
        frame: WorkspaceFrame<'_>,
    ) -> Result<()> {
        let (b_mat, b_ord) = b.into_gemm_rhs();
        if prepare_gemm_prevalidated(beta, &mut c, alpha, *self, b_mat, b_ord)? {
            return Ok(());
        }
        par.into().run(|par| {
            crate::simd::gemm_dispatch_with_frame(beta, c, alpha, self.mat, b_mat, par, frame)
        })
    }

    /// Compute the bitwise-symmetric Gram matrix $\text{out} \leftarrow X^\top X$ in place
    /// without re-scanning `self`, maintaining exact `0`-ULP bitwise parity with
    /// [`crate::gram_xtx_into`] and strictly `0` heap allocations after [`Workspace`] warm-up.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`] if `out` is not square or
    /// `self.ncols() != out.nrows()`, [`Error::AllocationFailed`] if workspace growth fails,
    /// or [`Error::NumericalInstability`] if an extreme-scale entry overflows or underflows
    /// to zero.
    pub fn gram_xtx_into<'exec>(
        &self,
        out: MatMut<'_, f64>,
        par: impl Into<Execution<'exec>>,
        ws: &mut Workspace,
    ) -> Result<()> {
        crate::blas3::gram_xtx_prevalidated_scratch(
            out,
            self.mat,
            self.is_ordinary(),
            par.into(),
            ws,
        )
    }

    /// Compute the bitwise-symmetric Gram matrix $\text{out} \leftarrow X^\top X$ in place
    /// using a caller-provided [`WorkspaceFrame`] without re-scanning `self`, maintaining
    /// exact `0`-ULP bitwise parity with [`crate::gram_xtx_into_with_frame`].
    ///
    /// # Errors
    ///
    /// Checks the same shape, range, and frame-capacity invariants as
    /// [`crate::gram_xtx_into_with_frame`].
    pub fn gram_xtx_into_with_frame<'exec>(
        &self,
        out: MatMut<'_, f64>,
        par: impl Into<Execution<'exec>>,
        mut frame: WorkspaceFrame<'_>,
    ) -> Result<()> {
        crate::blas3::gram_xtx_prevalidated_scratch(
            out,
            self.mat,
            self.is_ordinary(),
            par.into(),
            &mut frame,
        )
    }

    /// Compute the bitwise-symmetric weighted Gram matrix
    /// $\text{out} \leftarrow X^\top \operatorname{diag}(w) X$ in place without re-scanning
    /// `self`, maintaining exact `0`-ULP bitwise parity with [`crate::gram_xtwx_into`] and
    /// strictly `0` heap allocations after [`Workspace`] warm-up.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`] if `out` is not square,
    /// `self.ncols() != out.nrows()`, or `weights.len() != self.nrows()`,
    /// [`Error::NonFiniteInput`] if `weights` contains `NaN` or infinite entries,
    /// [`Error::AllocationFailed`] if workspace growth fails, or
    /// [`Error::NumericalInstability`] on an out-of-range exact entry.
    pub fn gram_xtwx_into<'exec>(
        &self,
        out: MatMut<'_, f64>,
        weights: &[f64],
        par: impl Into<Execution<'exec>>,
        ws: &mut Workspace,
    ) -> Result<()> {
        let p = validate_square_mat(out.as_ref())?;
        if self.ncols() != p {
            return Err(Error::DimensionMismatch {
                context: "gram_xtwx x.ncols vs out.nrows".to_owned(),
                expected: p,
                actual: self.ncols(),
            });
        }
        if weights.len() != self.nrows() {
            return Err(Error::DimensionMismatch {
                context: "gram_xtwx weights length".to_owned(),
                expected: self.nrows(),
                actual: weights.len(),
            });
        }
        let ordinary_w = ordinary_slice("weights", weights)?;
        if !(ordinary_w && self.is_ordinary()) {
            return crate::products::exact_gram(out, self.mat, Some(weights));
        }
        par.into()
            .run(|par| crate::simd::gram_xtwx_dispatch(out, self.mat, weights, par, ws))
    }
}

fn prepare_gemm_prevalidated(
    beta: f64,
    c: &mut MatMut<'_, f64>,
    alpha: f64,
    a: ValidatedMatRef<'_, f64>,
    b: MatRef<'_, f64>,
    b_validated_ordinary: Option<bool>,
) -> Result<bool> {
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
    if b_validated_ordinary.is_none() {
        crate::blas3::check_factor_size(b)?;
    }
    validate_finite_slice_named("alpha", &[alpha])?;
    validate_finite_slice_named("beta", &[beta])?;
    if c.is_empty() {
        return Ok(true);
    }
    let active = alpha != 0.0 && a.ncols() != 0;
    if !active && beta == 1.0 {
        crate::blas3::validate_active("c", c.as_ref())?;
        return Ok(true);
    }
    let mut safe = true;
    if active {
        safe &= ordinary(alpha);
        safe &= a.is_ordinary();
        match b_validated_ordinary {
            Some(b_ord) => safe &= b_ord,
            None => safe &= ordinary_matrix("b", b, false)?,
        }
    }
    if beta != 0.0 {
        safe &= ordinary(beta);
        safe &= ordinary_matrix("c", c.as_ref(), false)?;
    }
    if !safe {
        crate::blas3::exact_gemm(beta, c.reborrow_mut(), alpha, a.mat, b)?;
        return Ok(true);
    }
    Ok(crate::blas3::try_tiny_square_prechecked(
        beta, c, alpha, a.mat, b,
    ))
}

impl<'a> TryFrom<MatRef<'a, f64>> for ValidatedMatRef<'a, f64> {
    type Error = Error;

    #[inline]
    fn try_from(mat: MatRef<'a, f64>) -> Result<Self> {
        Self::new(mat)
    }
}

/// Owned dense matrix whose entries have been validated finite and range-classified once at
/// construction.
///
/// Borrow as a zero-copy [`ValidatedMatRef`] via [`Self::as_validated_ref`], or pass
/// `&ValidatedMat<f64>` directly as the right-hand side of [`ValidatedMatRef::gemm_into`] /
/// [`ValidatedMatRef::gemm_into_with_frame`].
#[derive(Debug, Clone, PartialEq)]
pub struct ValidatedMat<T: Float = f64> {
    mat: Mat<T>,
    range: MatrixRangeClass,
}

impl<T: Float> ValidatedMat<T> {
    /// Borrows this validated owned matrix as a zero-copy [`ValidatedMatRef`].
    #[inline]
    #[must_use]
    pub fn as_validated_ref(&self) -> ValidatedMatRef<'_, T> {
        ValidatedMatRef {
            mat: self.mat.as_ref(),
            range: self.range,
        }
    }

    /// Borrows the underlying [`MatRef`].
    #[inline]
    #[must_use]
    pub fn as_mat_ref(&self) -> MatRef<'_, T> {
        self.mat.as_ref()
    }

    /// Returns the number of rows.
    #[inline]
    #[must_use]
    pub const fn nrows(&self) -> usize {
        self.mat.nrows()
    }

    /// Returns the number of columns.
    #[inline]
    #[must_use]
    pub const fn ncols(&self) -> usize {
        self.mat.ncols()
    }

    /// Returns `(nrows, ncols)`.
    #[inline]
    #[must_use]
    pub const fn shape(&self) -> (usize, usize) {
        self.mat.shape()
    }

    /// Returns `true` if `nrows == 0 || ncols == 0`.
    #[inline]
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.mat.is_empty()
    }

    /// Returns `true` if every entry is `0.0` or lies in `[2^-280, 2^280)`.
    #[inline]
    #[must_use]
    pub const fn is_ordinary(&self) -> bool {
        matches!(self.range, MatrixRangeClass::Ordinary)
    }

    /// Consumes this wrapper and returns the owned [`Mat<T>`].
    #[inline]
    #[must_use]
    pub fn into_inner(self) -> Mat<T> {
        self.mat
    }
}

impl ValidatedMat<f64> {
    /// Validate that `mat` is finite and cache its magnitude classification in a single pass.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidInput`] if `nrows * ncols * size_of::<f64>()` overflows `usize`,
    /// or [`Error::NonFiniteInput`] at the earliest canonical column-major offending index
    /// (`col * nrows + row`, with `name == "matrix"`).
    pub fn new(mat: Mat<f64>) -> Result<Self> {
        let range = classify_matrix(mat.as_ref())?;
        Ok(Self { mat, range })
    }
}

impl TryFrom<Mat<f64>> for ValidatedMat<f64> {
    type Error = Error;

    #[inline]
    fn try_from(mat: Mat<f64>) -> Result<Self> {
        Self::new(mat)
    }
}

#[cfg(test)]
mod tests {
    use linearspan_core::{Error, Mat, MatRef, Par, Workspace};

    use super::{MatrixRangeClass, ValidatedMat, ValidatedMatRef};
    use crate::blas3::{gemm_into_with_frame, gemm_workspace_bytes};
    use crate::{
        gemm_into, gemv_gradual_into, gemv_into, gemv_t_gradual_into, gemv_t_into, gram_xtwx_into,
        gram_xtx_into, gram_xtx_into_with_frame, gram_xtx_workspace_bytes,
    };

    fn assert_mat_bits_eq(got: MatRef<'_, f64>, want: MatRef<'_, f64>) {
        assert_eq!(got.shape(), want.shape());
        for j in 0..got.ncols() {
            for i in 0..got.nrows() {
                assert_eq!(
                    got[(i, j)].to_bits(),
                    want[(i, j)].to_bits(),
                    "bit mismatch at ({i}, {j}): got={} want={}",
                    got[(i, j)],
                    want[(i, j)]
                );
            }
        }
    }

    #[test]
    fn constructor_classifies_ranges_skips_padding_and_reports_canonical_index() {
        let empty = Mat::<f64>::zeros(0, 4);
        let ev = ValidatedMatRef::new(empty.as_ref()).unwrap();
        assert!(ev.is_empty());
        assert!(ev.is_ordinary());
        assert_eq!(ev.shape(), (0, 4));
        assert_eq!(ev.transpose().shape(), (4, 0));

        // Ordinary, SubOrdinary, and Extreme across ColMajor, RowMajor, and strided views
        // (including NaN in unused stride padding).
        let ord = Mat::from_fn(
            9,
            8,
            |i, j| if i == j { 0.0 } else { (i + j) as f64 * 0.25 },
        );
        let mut sub = ord.clone();
        sub[(4, 3)] = 1e-200;
        let mut ext = sub.clone();
        ext[(1, 6)] = f64::from_bits((1023 + 300) << 52);

        for (mat, expected_class, expected_ord) in [
            (&ord, MatrixRangeClass::Ordinary, true),
            (&sub, MatrixRangeClass::SubOrdinary, false),
            (&ext, MatrixRangeClass::Extreme, false),
        ] {
            let rm = mat.to_row_major();
            let mut pad = vec![f64::NAN; (mat.nrows() + 3) * mat.ncols()];
            for j in 0..mat.ncols() {
                for i in 0..mat.nrows() {
                    pad[j * (mat.nrows() + 3) + i] = mat[(i, j)];
                }
            }
            let strided =
                MatRef::from_strided_slice(&pad, mat.nrows(), mat.ncols(), 1, mat.nrows() + 3)
                    .unwrap();
            for view in [mat.as_ref(), rm.as_ref(), strided] {
                let v = ValidatedMatRef::try_from(view).unwrap();
                assert_eq!(v.range, expected_class);
                assert_eq!(v.is_ordinary(), expected_ord);
                assert_eq!(v.as_mat_ref(), view);
                assert_eq!(v.transpose().range, expected_class);
            }
            let owned = ValidatedMat::try_from(mat.clone()).unwrap();
            assert_eq!(owned.is_ordinary(), expected_ord);
            assert_eq!(owned.shape(), mat.shape());
            assert_eq!(owned.as_validated_ref().range, expected_class);
            assert_eq!(owned.into_inner(), *mat);
        }

        // Canonical earliest column-major non-finite index regardless of physical layout.
        let mut bad = Mat::from_fn(3, 3, |_, _| 1.0);
        bad[(0, 2)] = f64::NAN; // col-major idx 6
        bad[(2, 0)] = f64::INFINITY; // col-major idx 2 (earlier!)
        for view in [bad.as_ref(), bad.to_row_major().as_ref()] {
            assert_eq!(
                ValidatedMatRef::new(view),
                Err(Error::NonFiniteInput {
                    name: "matrix".to_owned(),
                    index: 2,
                })
            );
        }
        let huge = MatRef::from_strided_slice(&[1.0], usize::MAX, 2, 0, 0).unwrap();
        assert!(matches!(
            ValidatedMatRef::new(huge),
            Err(Error::InvalidInput { .. })
        ));
    }

    #[test]
    fn validated_gemv_and_transpose_match_top_level_zero_ulp() {
        let m = 21;
        let n = 19;
        let ord = Mat::from_fn(m, n, |i, j| ((i * 7 + j * 3) % 29) as f64 * 0.125 - 1.5);
        let mut sub = ord.clone();
        sub[(3, 5)] = 1e-200;
        let mut ext = ord.clone();
        ext[(2, 4)] = f64::from_bits((1023 + 300) << 52);

        let x: Vec<f64> = (0..n).map(|j| (j as f64) * 0.2 - 1.3).collect();
        let xt: Vec<f64> = (0..m).map(|i| (i as f64) * 0.15 - 1.1).collect();
        let y0: Vec<f64> = (0..m).map(|i| (i as f64) * 0.3 - 2.0).collect();
        let yt0: Vec<f64> = (0..n).map(|j| (j as f64) * 0.25 - 1.7).collect();

        for mat in [&ord, &sub, &ext] {
            let rm = mat.to_row_major();
            let mut sbuf = vec![f64::NAN; (m + 2) * n + 3];
            for j in 0..n {
                for i in 0..m {
                    sbuf[2 + j * (m + 2) + i] = mat[(i, j)];
                }
            }
            let strided = MatRef::from_strided_slice(&sbuf[2..], m, n, 1, m + 2).unwrap();
            for view in [mat.as_ref(), rm.as_ref(), strided] {
                let val = ValidatedMatRef::new(view).unwrap();
                for (alpha, beta) in [(1.0, 0.0), (-0.75, 1.0), (1.25, -0.5), (0.0, 0.5)] {
                    let mut got = y0.clone();
                    let mut want = y0.clone();
                    val.gemv_into(beta, &mut got, alpha, &x).unwrap();
                    gemv_into(beta, &mut want, alpha, view, &x).unwrap();
                    for i in 0..m {
                        assert_eq!(got[i].to_bits(), want[i].to_bits());
                    }

                    let mut got_g = y0.clone();
                    let mut want_g = y0.clone();
                    val.gemv_gradual_into(beta, &mut got_g, alpha, &x).unwrap();
                    gemv_gradual_into(beta, &mut want_g, alpha, view, &x).unwrap();
                    for i in 0..m {
                        assert_eq!(got_g[i].to_bits(), want_g[i].to_bits());
                    }

                    let mut got_t = yt0.clone();
                    let mut want_t = yt0.clone();
                    val.transpose()
                        .gemv_into(beta, &mut got_t, alpha, &xt)
                        .unwrap();
                    gemv_t_into(beta, &mut want_t, alpha, view, &xt).unwrap();
                    for j in 0..n {
                        assert_eq!(got_t[j].to_bits(), want_t[j].to_bits());
                    }

                    let mut got_tg = yt0.clone();
                    let mut want_tg = yt0.clone();
                    val.transpose()
                        .gemv_gradual_into(beta, &mut got_tg, alpha, &xt)
                        .unwrap();
                    gemv_t_gradual_into(beta, &mut want_tg, alpha, view, &xt).unwrap();
                    for j in 0..n {
                        assert_eq!(got_tg[j].to_bits(), want_tg[j].to_bits());
                    }
                }
            }
        }

        // SubOrdinary matrix with tiny x: strict rejects underflow, gradual succeeds with 0.0.
        let tiny_a = Mat::from_fn(4, 3, |_, _| 1e-200);
        let tiny_val = ValidatedMatRef::new(tiny_a.as_ref()).unwrap();
        assert_eq!(tiny_val.range, MatrixRangeClass::SubOrdinary);
        let mut y_grad = [f64::NAN; 4];
        tiny_val
            .gemv_gradual_into(0.0, &mut y_grad, 1.0, &[1e-200; 3])
            .unwrap();
        assert_eq!(y_grad, [0.0; 4]);
        let mut y_strict = [5.0; 4];
        assert!(matches!(
            tiny_val.gemv_into(0.0, &mut y_strict, 1.0, &[1e-200; 3]),
            Err(Error::NumericalInstability { .. })
        ));
        assert_eq!(y_strict, [5.0; 4]);
    }

    #[test]
    fn validated_gemm_and_gram_match_top_level_zero_ulp_across_layouts_and_par() {
        let mut ws = Workspace::new();
        let shapes: &[(usize, usize, usize)] = if cfg!(miri) {
            &[(2, 2, 2), (3, 3, 3), (7, 5, 6)]
        } else {
            &[(1, 1, 1), (2, 2, 2), (3, 3, 3), (17, 19, 13), (36, 40, 28)]
        };

        for &(m, k, n) in shapes {
            let a_cm = Mat::from_fn(m, k, |i, p| ((i * 5 + p * 3 + 1) % 23) as f64 * 0.1 - 1.1);
            let b_cm = Mat::from_fn(k, n, |p, j| ((p * 7 + j * 2 + 1) % 19) as f64 * 0.1 - 0.9);
            let a_rm = a_cm.to_row_major();
            let b_rm = b_cm.to_row_major();
            let b_owned_val = ValidatedMat::new(b_cm.clone()).unwrap();

            for a_view in [a_cm.as_ref(), a_rm.as_ref()] {
                let a_val = ValidatedMatRef::new(a_view).unwrap();
                for b_view in [b_cm.as_ref(), b_rm.as_ref()] {
                    let b_val = ValidatedMatRef::new(b_view).unwrap();
                    for (alpha, beta) in [(1.0, 0.0), (-0.5, 0.75)] {
                        let c_init = Mat::from_fn(m, n, |i, j| (i + j) as f64 * 0.2 - 0.5);
                        let mut want = c_init.clone();
                        gemm_into(
                            beta,
                            want.as_mut(),
                            alpha,
                            a_view,
                            b_view,
                            Par::Seq,
                            &mut ws,
                        )
                        .unwrap();

                        // ValidatedMatRef * MatRef
                        let mut got_raw = c_init.clone();
                        a_val
                            .gemm_into(beta, got_raw.as_mut(), alpha, b_view, Par::Seq, &mut ws)
                            .unwrap();
                        assert_mat_bits_eq(got_raw.as_ref(), want.as_ref());

                        // ValidatedMatRef * ValidatedMatRef (by value & by ref)
                        let mut got_val = c_init.clone();
                        a_val
                            .gemm_into(beta, got_val.as_mut(), alpha, b_val, Par::Seq, &mut ws)
                            .unwrap();
                        assert_mat_bits_eq(got_val.as_ref(), want.as_ref());

                        let mut got_ref = c_init.clone();
                        let b_val_ref: &ValidatedMatRef<'_, f64> = &b_val;
                        a_val
                            .gemm_into(
                                beta,
                                got_ref.as_mut(),
                                alpha,
                                b_val_ref,
                                Par::Threads(4),
                                &mut ws,
                            )
                            .unwrap();
                        assert_mat_bits_eq(got_ref.as_ref(), want.as_ref());

                        // Frame variant with &ValidatedMat
                        let bytes = gemm_workspace_bytes(m, n, k, Par::Seq).unwrap();
                        let mut fws = Workspace::with_capacity_bytes(bytes).unwrap();
                        let mut got_frame = c_init.clone();
                        let mut want_frame = c_init.clone();
                        a_val
                            .gemm_into_with_frame(
                                beta,
                                got_frame.as_mut(),
                                alpha,
                                &b_owned_val,
                                Par::Seq,
                                fws.scope(),
                            )
                            .unwrap();
                        gemm_into_with_frame(
                            beta,
                            want_frame.as_mut(),
                            alpha,
                            a_view,
                            b_cm.as_ref(),
                            Par::Seq,
                            fws.scope(),
                        )
                        .unwrap();
                        assert_mat_bits_eq(got_frame.as_ref(), want_frame.as_ref());
                    }
                }
            }
        }

        // Extreme GEMM fallback parity (including exact cancellation of f64::MAX).
        let ex_a = Mat::from_fn(1, 3, |_, j| [f64::MAX, f64::from_bits(1), -f64::MAX][j]);
        let ex_b = Mat::from_fn(3, 1, |i, _| [2.0, 1.0, 2.0][i]);
        let ex_av = ValidatedMatRef::new(ex_a.as_ref()).unwrap();
        let ex_bv = ValidatedMatRef::new(ex_b.as_ref()).unwrap();
        let mut ex_c = Mat::zeros(1, 1);
        ex_av
            .gemm_into(0.0, ex_c.as_mut(), 1.0, ex_bv, Par::Seq, &mut ws)
            .unwrap();
        assert_eq!(ex_c[(0, 0)].to_bits(), 1);

        // Gram X^T X (both ws and frame) and weighted X^T W X across ColMajor, RowMajor,
        // compact_gram shape, long row-major try_overwrite shape, and Par::Seq == Par::Threads(4).
        let gram_shapes: &[(usize, usize)] = if cfg!(miri) {
            &[(12, 6), (20, 18)]
        } else {
            &[(12, 6), (24, 20), (260, 8), (64, 16)]
        };
        for &(nr, nc) in gram_shapes {
            let x_cm = Mat::from_fn(nr, nc, |i, j| {
                ((i * 11 + j * 5 + 3) % 31) as f64 * 0.08 - 1.2
            });
            let x_rm = x_cm.to_row_major();
            let weights: Vec<f64> = (0..nr)
                .map(|i| ((i * 7 + 1) % 19) as f64 * 0.1 - 0.8)
                .collect();
            for x_view in [x_cm.as_ref(), x_rm.as_ref()] {
                let x_val = ValidatedMatRef::new(x_view).unwrap();
                let mut want_g = Mat::zeros(nc, nc);
                let mut got_g = Mat::zeros(nc, nc);
                let mut got_gp = Mat::zeros(nc, nc);
                gram_xtx_into(want_g.as_mut(), x_view, Par::Seq, &mut ws).unwrap();
                x_val
                    .gram_xtx_into(got_g.as_mut(), Par::Seq, &mut ws)
                    .unwrap();
                x_val
                    .gram_xtx_into(got_gp.as_mut(), Par::Threads(4), &mut ws)
                    .unwrap();
                assert_mat_bits_eq(got_g.as_ref(), want_g.as_ref());
                assert_mat_bits_eq(got_gp.as_ref(), want_g.as_ref());

                let gbytes = gram_xtx_workspace_bytes(nr, nc, Par::Seq).unwrap();
                let mut gws = Workspace::with_capacity_bytes(gbytes).unwrap();
                let mut got_gf = Mat::zeros(nc, nc);
                let mut want_gf = Mat::zeros(nc, nc);
                x_val
                    .gram_xtx_into_with_frame(got_gf.as_mut(), Par::Seq, gws.scope())
                    .unwrap();
                gram_xtx_into_with_frame(want_gf.as_mut(), x_view, Par::Seq, gws.scope()).unwrap();
                assert_mat_bits_eq(got_gf.as_ref(), want_gf.as_ref());

                let mut want_w = Mat::zeros(nc, nc);
                let mut got_w = Mat::zeros(nc, nc);
                let mut got_wp = Mat::zeros(nc, nc);
                gram_xtwx_into(want_w.as_mut(), x_view, &weights, Par::Seq, &mut ws).unwrap();
                x_val
                    .gram_xtwx_into(got_w.as_mut(), &weights, Par::Seq, &mut ws)
                    .unwrap();
                x_val
                    .gram_xtwx_into(got_wp.as_mut(), &weights, Par::Threads(4), &mut ws)
                    .unwrap();
                assert_mat_bits_eq(got_w.as_ref(), want_w.as_ref());
                assert_mat_bits_eq(got_wp.as_ref(), want_w.as_ref());
            }
        }
    }
}
