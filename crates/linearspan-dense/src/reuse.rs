//! Fallible storage growth for reusable dense factors.
//! Callers must overwrite stale data, including after a failed factorization.

use linearspan_core::{Error, Mat, Result};

#[inline]
pub(crate) fn reserve<T>(data: &mut Vec<T>, len: usize) -> Result<()> {
    if len > data.capacity() {
        data.try_reserve_exact(len - data.len())
            .map_err(|_| Error::AllocationFailed {
                bytes: len.saturating_mul(size_of::<T>()),
                align: align_of::<T>(),
            })?;
    }
    Ok(())
}

#[inline]
pub(crate) fn resize<T: Clone>(data: &mut Vec<T>, len: usize, value: T) -> Result<()> {
    reserve(data, len)?;
    data.resize(len, value);
    Ok(())
}

#[inline]
pub(crate) fn resize_mat(data: &mut Mat<f64>, m: usize, n: usize) -> Result<()> {
    if data.as_ref().shape() != (m, n) || !data.as_ref().is_col_major() {
        *data = Mat::try_zeros(m, n)?;
    }
    Ok(())
}
