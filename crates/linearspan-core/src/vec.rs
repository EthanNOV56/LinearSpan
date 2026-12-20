//! Lightweight 1D column vector views ([`ColRef`], [`ColMut`]) and owned column vector ([`Col`])
//! compatible with contiguous `&[T]` slices.

use core::fmt;
use core::ops::{Index, IndexMut};

use crate::arena::AlignedVec;
use crate::error::Result;
use crate::mat::{MatMut, MatRef};
use crate::scalar::Float;

/// Immutable contiguous 1D column view over `&'a [T]`.
///
/// `ColRef<'a, T>` is `Copy`, `Clone`, `Send`, and `Sync` for all `T: Float`.
#[derive(Clone, Copy, PartialEq)]
pub struct ColRef<'a, T: Float> {
    data: &'a [T],
}

impl<'a, T: Float> ColRef<'a, T> {
    /// Creates a zero-copy column view over `data`.
    #[inline]
    #[must_use]
    pub const fn from_slice(data: &'a [T]) -> Self {
        Self { data }
    }

    /// Returns the underlying contiguous slice.
    #[inline]
    #[must_use]
    pub const fn as_slice(self) -> &'a [T] {
        self.data
    }

    /// Returns the number of elements in the column.
    #[inline]
    #[must_use]
    pub const fn len(self) -> usize {
        self.data.len()
    }

    /// Returns `true` if the column contains zero elements.
    #[inline]
    #[must_use]
    pub const fn is_empty(self) -> bool {
        self.data.is_empty()
    }

    /// Returns the element at `index`, or `None` if out of bounds.
    #[inline]
    #[must_use]
    pub fn get(self, index: usize) -> Option<T> {
        self.data.get(index).copied()
    }

    /// Returns an iterator over shared references to the column elements.
    #[inline]
    pub fn iter(self) -> core::slice::Iter<'a, T> {
        self.data.iter()
    }

    /// Reinterprets this column as a zero-copy `len x 1` column-major [`MatRef`].
    #[inline]
    #[must_use]
    pub const fn as_mat(self) -> MatRef<'a, T> {
        MatRef::from_col_unchecked(self.data)
    }

    /// Copies the column elements into a newly allocated `Vec<T>`.
    #[inline]
    #[must_use]
    pub fn to_vec(self) -> Vec<T> {
        self.data.to_vec()
    }

    /// Copies the column elements into a 64-byte aligned owned [`Col<T>`].
    #[inline]
    #[must_use]
    pub fn to_owned_col(self) -> Col<T> {
        Col::from_slice(self.data)
    }
}

impl<T: Float> fmt::Debug for ColRef<'_, T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_list().entries(self.data).finish()
    }
}

impl<T: Float> Index<usize> for ColRef<'_, T> {
    type Output = T;

    #[inline]
    fn index(&self, index: usize) -> &Self::Output {
        &self.data[index]
    }
}

impl<'a, T: Float> From<&'a [T]> for ColRef<'a, T> {
    #[inline]
    fn from(data: &'a [T]) -> Self {
        Self::from_slice(data)
    }
}

impl<T: Float> AsRef<[T]> for ColRef<'_, T> {
    #[inline]
    fn as_ref(&self) -> &[T] {
        self.data
    }
}

impl<'a, T: Float> IntoIterator for ColRef<'a, T> {
    type Item = &'a T;
    type IntoIter = core::slice::Iter<'a, T>;

    #[inline]
    fn into_iter(self) -> Self::IntoIter {
        self.data.iter()
    }
}

/// Mutable contiguous 1D column view over `&'a mut [T]`.
///
/// `ColMut<'a, T>` is `Send` for all `T: Float`.
#[derive(PartialEq)]
pub struct ColMut<'a, T: Float> {
    data: &'a mut [T],
}

impl<'a, T: Float> ColMut<'a, T> {
    /// Creates a zero-copy mutable column view over `data`.
    #[inline]
    #[must_use]
    pub const fn from_slice_mut(data: &'a mut [T]) -> Self {
        Self { data }
    }

    /// Returns an immutable view of the underlying slice.
    #[inline]
    #[must_use]
    pub const fn as_slice(&self) -> &[T] {
        self.data
    }

    /// Returns a mutable view of the underlying slice.
    #[inline]
    #[must_use]
    pub const fn as_mut_slice(&mut self) -> &mut [T] {
        self.data
    }

    /// Returns the number of elements in the column.
    #[inline]
    #[must_use]
    pub const fn len(&self) -> usize {
        self.data.len()
    }

    /// Returns `true` if the column contains zero elements.
    #[inline]
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.data.is_empty()
    }

    /// Returns the element at `index`, or `None` if out of bounds.
    #[inline]
    #[must_use]
    pub fn get(&self, index: usize) -> Option<T> {
        self.data.get(index).copied()
    }

    /// Returns a mutable reference to the element at `index`, or `None` if out of bounds.
    #[inline]
    #[must_use]
    pub fn get_mut(&mut self, index: usize) -> Option<&mut T> {
        self.data.get_mut(index)
    }

    /// Returns an iterator over shared references to the column elements.
    #[inline]
    pub fn iter(&self) -> core::slice::Iter<'_, T> {
        self.data.iter()
    }

    /// Returns an iterator over mutable references to the column elements.
    #[inline]
    pub fn iter_mut(&mut self) -> core::slice::IterMut<'_, T> {
        self.data.iter_mut()
    }

    /// Reborrows this mutable view as an immutable [`ColRef`].
    #[inline]
    #[must_use]
    pub const fn reborrow(&self) -> ColRef<'_, T> {
        ColRef::from_slice(self.data)
    }

    /// Reborrows this mutable view with a shorter lifetime.
    #[inline]
    #[must_use]
    pub const fn reborrow_mut(&mut self) -> ColMut<'_, T> {
        ColMut::from_slice_mut(self.data)
    }

    /// Borrows this mutable view as an immutable [`ColRef`].
    #[inline]
    #[must_use]
    pub const fn as_ref(&self) -> ColRef<'_, T> {
        self.reborrow()
    }

    /// Reinterprets this column as an immutable `len x 1` column-major [`MatRef`].
    #[inline]
    #[must_use]
    pub const fn as_mat(&self) -> MatRef<'_, T> {
        MatRef::from_col_unchecked(self.data)
    }

    /// Reinterprets this column as a mutable `len x 1` column-major [`MatMut`].
    #[inline]
    #[must_use]
    pub const fn as_mat_mut(&mut self) -> MatMut<'_, T> {
        MatMut::from_col_unchecked_mut(self.data)
    }
}

/// Borrow an existing output slice as a mutable column view without copying
/// values or taking ownership.
impl<'a, T: Float> From<&'a mut [T]> for ColMut<'a, T> {
    #[inline]
    fn from(data: &'a mut [T]) -> Self {
        Self::from_slice_mut(data)
    }
}

impl<T: Float> fmt::Debug for ColMut<'_, T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_list().entries(self.data.iter()).finish()
    }
}

impl<T: Float> Index<usize> for ColMut<'_, T> {
    type Output = T;

    #[inline]
    fn index(&self, index: usize) -> &Self::Output {
        &self.data[index]
    }
}

impl<T: Float> IndexMut<usize> for ColMut<'_, T> {
    #[inline]
    fn index_mut(&mut self, index: usize) -> &mut Self::Output {
        &mut self.data[index]
    }
}

impl<T: Float> AsRef<[T]> for ColMut<'_, T> {
    #[inline]
    fn as_ref(&self) -> &[T] {
        self.data
    }
}

impl<T: Float> AsMut<[T]> for ColMut<'_, T> {
    #[inline]
    fn as_mut(&mut self) -> &mut [T] {
        self.data
    }
}

/// Backing storage for [`Col`]: 64-byte aligned by default, or zero-copy owned `Vec<T>`.
enum ColStorage<T: Float> {
    Aligned(AlignedVec<T, 64>),
    Vec(Vec<T>),
}

impl<T: Float> ColStorage<T> {
    #[inline]
    fn as_slice(&self) -> &[T] {
        match self {
            Self::Aligned(v) => v.as_slice(),
            Self::Vec(v) => v.as_slice(),
        }
    }

    #[inline]
    fn as_mut_slice(&mut self) -> &mut [T] {
        match self {
            Self::Aligned(v) => v.as_mut_slice(),
            Self::Vec(v) => v.as_mut_slice(),
        }
    }
}

impl<T: Float> Clone for ColStorage<T> {
    fn clone(&self) -> Self {
        match self {
            Self::Aligned(v) => match v.try_clone() {
                Ok(cloned) => Self::Aligned(cloned),
                Err(_) => Self::Vec(v.as_slice().to_vec()),
            },
            Self::Vec(v) => Self::Vec(v.clone()),
        }
    }
}

/// Owned 1D column vector, 64-byte aligned by default with zero-copy `Vec<T>` interop.
pub struct Col<T: Float> {
    storage: ColStorage<T>,
}

impl<T: Float> Col<T> {
    /// Allocates a 64-byte aligned zero-initialized column vector of length `len`.
    ///
    /// # Panics
    ///
    /// Panics if memory allocation fails or `len * size_of::<T>()` exceeds `isize::MAX`.
    /// Use [`Self::try_zeros`] for fallible allocation.
    #[must_use]
    pub fn zeros(len: usize) -> Self {
        match AlignedVec::<T, 64>::try_zeroed(len) {
            Ok(buf) => Self {
                storage: ColStorage::Aligned(buf),
            },
            Err(_) => Self {
                storage: ColStorage::Vec(vec![T::ZERO; len]),
            },
        }
    }

    /// Fallibly allocates a 64-byte aligned zero-initialized column vector of length `len`.
    ///
    /// # Errors
    ///
    /// Returns [`crate::Error::AllocationFailed`] if allocation fails or overflows `isize::MAX`.
    pub fn try_zeros(len: usize) -> Result<Self> {
        let buf = AlignedVec::<T, 64>::try_zeroed(len)?;
        Ok(Self {
            storage: ColStorage::Aligned(buf),
        })
    }

    /// Creates a 64-byte aligned column vector of length `len` populated by `f(i)`.
    ///
    /// # Panics
    ///
    /// Panics if memory allocation fails or `len * size_of::<T>()` exceeds `isize::MAX`.
    #[must_use]
    pub fn from_fn(len: usize, mut f: impl FnMut(usize) -> T) -> Self {
        let mut col = Self::zeros(len);
        for (i, slot) in col.as_mut_slice().iter_mut().enumerate() {
            *slot = f(i);
        }
        col
    }

    /// Copies `data` into a 64-byte aligned owned column vector.
    ///
    /// # Panics
    ///
    /// Panics if memory allocation fails.
    #[must_use]
    pub fn from_slice(data: &[T]) -> Self {
        let mut col = Self::zeros(data.len());
        col.as_mut_slice().copy_from_slice(data);
        col
    }

    /// Takes ownership of `data` in $O(1)$ without copying.
    #[inline]
    #[must_use]
    pub const fn from_vec(data: Vec<T>) -> Self {
        Self {
            storage: ColStorage::Vec(data),
        }
    }

    /// Converts this column into a `Vec<T>`, performing zero copies if originally created from
    /// a `Vec<T>` via [`Self::from_vec`].
    #[inline]
    #[must_use]
    pub fn into_vec(self) -> Vec<T> {
        match self.storage {
            ColStorage::Aligned(v) => v.as_slice().to_vec(),
            ColStorage::Vec(v) => v,
        }
    }

    /// Returns all elements as a contiguous shared slice.
    #[inline]
    #[must_use]
    pub fn as_slice(&self) -> &[T] {
        self.storage.as_slice()
    }

    /// Returns all elements as a contiguous mutable slice.
    #[inline]
    #[must_use]
    pub fn as_mut_slice(&mut self) -> &mut [T] {
        self.storage.as_mut_slice()
    }

    /// Borrows this column as a [`ColRef`].
    #[inline]
    #[must_use]
    pub fn as_ref(&self) -> ColRef<'_, T> {
        ColRef::from_slice(self.as_slice())
    }

    /// Borrows this column mutably as a [`ColMut`].
    #[inline]
    #[must_use]
    pub fn as_mut(&mut self) -> ColMut<'_, T> {
        ColMut::from_slice_mut(self.as_mut_slice())
    }

    /// Views this column as a `len x 1` column-major [`MatRef`].
    #[inline]
    #[must_use]
    pub fn as_mat(&self) -> MatRef<'_, T> {
        self.as_ref().as_mat()
    }

    /// Views this column mutably as a `len x 1` column-major [`MatMut`].
    #[inline]
    #[must_use]
    pub fn as_mat_mut(&mut self) -> MatMut<'_, T> {
        MatMut::from_col_unchecked_mut(self.as_mut_slice())
    }

    /// Returns the number of elements in the column.
    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        self.as_slice().len()
    }

    /// Returns `true` if the column contains zero elements.
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.as_slice().is_empty()
    }

    /// Returns the element at `index`, or `None` if out of bounds.
    #[inline]
    #[must_use]
    pub fn get(&self, index: usize) -> Option<T> {
        self.as_slice().get(index).copied()
    }

    /// Returns a mutable reference to the element at `index`, or `None` if out of bounds.
    #[inline]
    #[must_use]
    pub fn get_mut(&mut self, index: usize) -> Option<&mut T> {
        self.as_mut_slice().get_mut(index)
    }

    /// Returns an iterator over shared references to the column elements.
    #[inline]
    pub fn iter(&self) -> core::slice::Iter<'_, T> {
        self.as_slice().iter()
    }

    /// Returns an iterator over mutable references to the column elements.
    #[inline]
    pub fn iter_mut(&mut self) -> core::slice::IterMut<'_, T> {
        self.as_mut_slice().iter_mut()
    }
}

impl<T: Float> Clone for Col<T> {
    #[inline]
    fn clone(&self) -> Self {
        Self {
            storage: self.storage.clone(),
        }
    }
}

impl<T: Float> Default for Col<T> {
    #[inline]
    fn default() -> Self {
        Self::zeros(0)
    }
}

impl<T: Float> PartialEq for Col<T> {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.as_slice() == other.as_slice()
    }
}

impl<T: Float> fmt::Debug for Col<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_list().entries(self.as_slice()).finish()
    }
}

impl<T: Float> Index<usize> for Col<T> {
    type Output = T;

    #[inline]
    fn index(&self, index: usize) -> &Self::Output {
        &self.as_slice()[index]
    }
}

impl<T: Float> IndexMut<usize> for Col<T> {
    #[inline]
    fn index_mut(&mut self, index: usize) -> &mut Self::Output {
        &mut self.as_mut_slice()[index]
    }
}

impl<T: Float> From<Vec<T>> for Col<T> {
    #[inline]
    fn from(data: Vec<T>) -> Self {
        Self::from_vec(data)
    }
}

impl<T: Float> AsRef<[T]> for Col<T> {
    #[inline]
    fn as_ref(&self) -> &[T] {
        self.as_slice()
    }
}

impl<T: Float> AsMut<[T]> for Col<T> {
    #[inline]
    fn as_mut(&mut self) -> &mut [T] {
        self.as_mut_slice()
    }
}

#[cfg(test)]
mod tests {
    use super::{Col, ColMut, ColRef};

    fn assert_copy<T: Copy>() {}
    fn assert_send<T: Send>() {}
    fn assert_sync<T: Sync>() {}

    #[test]
    fn col_traits_alignment_and_zero_copy_roundtrip() {
        assert_copy::<ColRef<'_, f64>>();
        assert_send::<ColRef<'_, f64>>();
        assert_sync::<ColRef<'_, f64>>();
        assert_send::<ColMut<'_, f64>>();
        assert_send::<Col<f64>>();
        assert_sync::<Col<f64>>();
        assert_copy::<ColRef<'_, f32>>();
        assert_send::<ColMut<'_, f32>>();

        let mut raw = [1.0_f64, 2.5, -3.0];
        let view = ColRef::from_slice(&raw);
        assert_eq!(view.len(), 3);
        assert!(!view.is_empty());
        assert_eq!(view.get(1), Some(2.5));
        assert_eq!(view.get(3), None);
        assert_eq!(view[2], -3.0);
        assert_eq!(
            view.iter().copied().collect::<Vec<_>>(),
            vec![1.0, 2.5, -3.0]
        );
        assert_eq!(view.as_mat().shape(), (3, 1));
        assert_eq!(view.as_mat()[(1, 0)], 2.5);

        let ptr = raw.as_mut_ptr();
        let mut mut_view: ColMut<'_, f64> = raw.as_mut_slice().into();
        assert_eq!(mut_view.as_mut_slice().as_mut_ptr(), ptr);
        mut_view[0] = 9.0;
        *mut_view.get_mut(2).unwrap() = 4.0;
        assert_eq!(mut_view.reborrow().as_slice(), &[9.0, 2.5, 4.0]);

        let aligned = Col::<f64>::zeros(17);
        assert_eq!(aligned.len(), 17);
        assert_eq!(aligned.as_slice().as_ptr() as usize % 64, 0);
        assert!(aligned.iter().all(|&x| x == 0.0));

        let owned = Col::from_fn(4, |i| (i as f64) * 2.0);
        assert_eq!(owned.as_slice(), &[0.0, 2.0, 4.0, 6.0]);
        assert_eq!(owned.clone().into_vec(), vec![0.0, 2.0, 4.0, 6.0]);

        // Zero-copy `from_vec` -> `into_vec` preserves buffer address.
        let src = vec![10.0_f32, 20.0, 30.0];
        let src_ptr = src.as_ptr();
        let col = Col::from_vec(src);
        assert_eq!(col.as_slice().as_ptr(), src_ptr);
        let back = col.into_vec();
        assert_eq!(back.as_ptr(), src_ptr);
        assert_eq!(back, vec![10.0_f32, 20.0, 30.0]);
    }
}
