//! Bounded thread-local scratch and owned factor-buffer recycling for [`super::Lu`].
//!
//! Scratch [`Workspace`] borrows delegate to the shared bounded (`<= 16 MiB`)
//! [`linearspan_core::arena::with_tls_workspace`] pool. Owned factor storage retains at most one
//! column-major `Mat<f64>` (`<= 10 MiB`) per thread via [`PooledLuMat`], with `try_borrow_mut()`
//! re-entrancy fallback and `try_with()` thread-teardown safety.

use core::cell::RefCell;

use linearspan_core::{Mat, MatMut, MatRef, Result, Workspace};

/// Per-thread cap on one retained column-major `Mat<f64>` factor buffer (`10 MiB`).
const MAX_OWNED_LU_MAT_BYTES: usize = 10 * 1024 * 1024;

std::thread_local! {
    static OWNED_LU_MAT_CACHE: RefCell<Option<Mat<f64>>> = const { RefCell::new(None) };
}

/// Take a previously dropped `n x n` column-major factor buffer from the current thread's cache.
pub(super) fn take_owned_lu_mat(n: usize) -> Option<Mat<f64>> {
    OWNED_LU_MAT_CACHE
        .try_with(|cell| {
            let mut slot = cell.try_borrow_mut().ok()?;
            let matches = slot
                .as_ref()
                .is_some_and(|m| m.nrows() == n && m.ncols() == n && m.as_ref().is_col_major());
            if matches { slot.take() } else { None }
        })
        .ok()
        .flatten()
}

fn recycle_owned_lu_mat(mat: Mat<f64>) {
    let bytes = mat
        .nrows()
        .saturating_mul(mat.ncols())
        .saturating_mul(core::mem::size_of::<f64>());
    if bytes == 0 || bytes > MAX_OWNED_LU_MAT_BYTES || !mat.as_ref().is_col_major() {
        return;
    }
    let _ = OWNED_LU_MAT_CACHE.try_with(|cell| {
        if let Ok(mut slot) = cell.try_borrow_mut() {
            *slot = Some(mat);
        }
    });
}

/// Owned `Mat<f64>` factor storage that returns eligible buffers to the thread-local cache on drop.
#[derive(Debug)]
pub(super) struct PooledLuMat(pub(super) Mat<f64>);

impl PooledLuMat {
    #[inline]
    pub(super) const fn nrows(&self) -> usize {
        self.0.nrows()
    }

    #[inline]
    pub(super) fn as_ref(&self) -> MatRef<'_, f64> {
        self.0.as_ref()
    }

    #[inline]
    pub(super) fn as_mut(&mut self) -> MatMut<'_, f64> {
        self.0.as_mut()
    }
}

impl Clone for PooledLuMat {
    fn clone(&self) -> Self {
        Self(self.0.clone())
    }
}

impl Drop for PooledLuMat {
    fn drop(&mut self) {
        let mat = core::mem::replace(&mut self.0, Mat::zeros(0, 0));
        recycle_owned_lu_mat(mat);
    }
}

/// Execute `f` with the shared bounded thread-local [`Workspace`] pool.
#[inline]
pub(super) fn with_owned_lu_scratch<R>(f: impl FnOnce(&mut Workspace) -> Result<R>) -> Result<R> {
    linearspan_core::arena::with_tls_workspace(f)
}
