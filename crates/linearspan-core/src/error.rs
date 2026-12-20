//! Structured, non-panicking error types for LinearSpan.

use core::fmt;

/// Convenience result alias for LinearSpan operations.
pub type Result<T> = core::result::Result<T, Error>;

/// Structured error diagnostics returned by LinearSpan routines.
///
/// Match variants to distinguish invalid inputs, factorization failures and
/// convergence limits. Rank deficiency is an error for operations that require
/// full rank. Rank-revealing least-squares solvers can return a solution at the
/// detected rank.
#[derive(Debug, Clone, PartialEq)]
pub enum Error {
    /// Invalid configuration, empty matrix where non-empty is required, or index overflow.
    InvalidInput {
        /// Human-readable description of the invalid argument.
        detail: String,
    },
    /// Incompatible vector or matrix dimensions.
    DimensionMismatch {
        /// Operation or argument context.
        context: String,
        /// Expected dimension or length.
        expected: usize,
        /// Actual dimension or length supplied by the caller.
        actual: usize,
    },
    /// A `NaN` or infinite value was encountered in an input buffer.
    NonFiniteInput {
        /// Argument name.
        name: String,
        /// Zero-based index of the first non-finite entry in the named input.
        /// [Dense matrix validation](crate::validate_finite_mat) counts in
        /// column-major order regardless of the storage layout.
        index: usize,
    },
    /// Matrix is singular or numerically rank-deficient for an operation requiring full rank.
    SingularMatrix {
        /// Diagnostic detail (e.g., pivot magnitude or rank vs. required rank).
        detail: String,
    },
    /// Symmetric matrix failed strict positive-definiteness checks (e.g., Cholesky or PCG).
    ///
    /// Note: [`fmt::Display`] formats this variant as
    /// `matrix is not symmetric positive definite (pivot <pivot_value> at index <pivot_index>)`
    /// for both Cholesky pivot failures and PCG non-positive curvature failures.
    NotPositiveDefinite {
        /// Zero-based pivot index in factorization order. A diagonal check
        /// reports the input diagonal index. PCG reports the zero-based
        /// iteration index when it encounters nonpositive curvature `p^T A p <= 0`.
        pivot_index: usize,
        /// Failed diagonal, pivot, or PCG curvature value `p^T A p` in the
        /// solver’s working units.
        pivot_value: f64,
    },
    /// Iterative solver (e.g., SVD, EVD, CG, Lyapunov/Sylvester) failed to converge.
    ConvergenceFailure {
        /// Name of the numerical algorithm.
        algorithm: String,
        /// Number of iterations executed before aborting.
        iterations: usize,
        /// Residual or divergence detail.
        detail: String,
    },
    /// Intermediate overflow, underflow, or loss of finiteness during computation.
    NumericalInstability {
        /// Diagnostic detail describing the numerical failure.
        detail: String,
    },
    /// Fallible heap allocation failed (e.g., aligned workspace or matrix buffer).
    AllocationFailed {
        /// Requested allocation size in bytes.
        bytes: usize,
        /// Requested alignment in bytes.
        align: usize,
    },
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidInput { detail } => write!(f, "invalid input: {detail}"),
            Self::DimensionMismatch {
                context,
                expected,
                actual,
            } => write!(
                f,
                "dimension mismatch in {context}: expected {expected}, got {actual}"
            ),
            Self::NonFiniteInput { name, index } => {
                write!(f, "non-finite input in `{name}` at linear index {index}")
            }
            Self::SingularMatrix { detail } => write!(f, "singular matrix: {detail}"),
            Self::NotPositiveDefinite {
                pivot_index,
                pivot_value,
            } => write!(
                f,
                "matrix is not symmetric positive definite (pivot {pivot_value:.3e} at index {pivot_index})"
            ),
            Self::ConvergenceFailure {
                algorithm,
                iterations,
                detail,
            } => write!(
                f,
                "{algorithm} failed to converge after {iterations} iteration(s): {detail}"
            ),
            Self::NumericalInstability { detail } => {
                write!(f, "numerical instability: {detail}")
            }
            Self::AllocationFailed { bytes, align } => {
                write!(
                    f,
                    "allocation failed for {bytes} bytes with {align}-byte alignment"
                )
            }
        }
    }
}

impl std::error::Error for Error {}
