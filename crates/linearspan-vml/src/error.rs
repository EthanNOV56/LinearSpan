//! Standalone error type for `linearspan-vml`.

use core::fmt;

/// Convenience result alias for `linearspan-vml` slice operations.
pub type Result<T> = core::result::Result<T, VmlError>;

/// Structured error diagnostics returned by out-of-place `linearspan-vml` routines.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VmlError {
    /// Input and output slices do not have equal lengths.
    ///
    /// Out-of-place `*_into` functions return this error before writing any byte
    /// of `dst`.
    LengthMismatch {
        /// Number of elements in the input slice `src`.
        src_len: usize,
        /// Number of elements in the destination slice `dst`.
        dst_len: usize,
    },
}

impl fmt::Display for VmlError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::LengthMismatch { src_len, dst_len } => write!(
                f,
                "VML slice length mismatch: src has {src_len} element(s), dst has {dst_len}"
            ),
        }
    }
}

impl std::error::Error for VmlError {}

/// Validate that `src` and `dst` have identical lengths before any write occurs.
#[inline]
pub(crate) fn check_len(src_len: usize, dst_len: usize) -> Result<()> {
    if src_len != dst_len {
        return Err(VmlError::LengthMismatch { src_len, dst_len });
    }
    Ok(())
}

/// Validate that `base`, `exp`, and `dst` have identical lengths before any write occurs.
#[inline]
pub(crate) fn check_binary_len(base_len: usize, exp_len: usize, dst_len: usize) -> Result<()> {
    check_len(base_len, dst_len)?;
    check_len(exp_len, dst_len)
}

/// Validate that `src`, `dst_sin`, and `dst_cos` have identical lengths before any write occurs.
#[inline]
pub(crate) fn check_sincos_len(
    src_len: usize,
    dst_sin_len: usize,
    dst_cos_len: usize,
) -> Result<()> {
    check_len(src_len, dst_sin_len)?;
    check_len(src_len, dst_cos_len)
}
