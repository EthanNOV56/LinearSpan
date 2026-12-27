//! Fallible cache-line aligned heap vector with strict-provenance pointer management.

#![allow(
    unsafe_code,
    reason = "Quarantined 64B+ aligned heap allocation and strict-provenance primitives audited under Miri."
)]

use core::fmt;
use core::marker::PhantomData;
use core::ops::{Deref, DerefMut};
use core::ptr::NonNull;
use std::alloc::Layout;

use crate::Complex64;
use crate::error::{Error, Result};

mod sealed {
    pub trait WorkspaceScalarSealed {}
}

/// Marker trait for plain-old-data (`Copy`) types for which an all-zero bit pattern is a valid
/// initialized value and no destructor (`Drop`) glue exists.
///
/// Enables safe zero-page allocation via [`AlignedVec::try_zeroed`] and fast `memset` clearing
/// via [`AlignedVec::zero_fill`], while allowing downstream crates (such as histogram bins and
/// cache-aligned POD wrappers) to opt in via `unsafe impl Zeroable`.
///
/// # Safety
///
/// Implementors must guarantee that:
/// 1. An allocation of `core::mem::size_of::<Self>()` bytes filled entirely with `0u8` forms a
///    valid, fully initialized value of `Self` (including any padding bytes; `Self` must contain
///    no non-zero niche types such as references, `Box<T>`, `NonNull<T>`, `fn` pointers, or
///    `NonZero*`).
/// 2. `Self` has no destructor (`Drop`) glue (enforced by the `Copy` supertrait).
pub unsafe trait Zeroable: Copy + 'static {}

macro_rules! impl_zeroable {
    ($($ty:ty),* $(,)?) => {
        $(
            // SAFETY: Primitive numeric/boolean scalar is `Copy`, has no `Drop` glue, and an
            // all-zero byte representation is a valid initialized value (`0` / `0.0` / `false`).
            unsafe impl Zeroable for $ty {}
        )*
    };
}

impl_zeroable!(
    f32, f64, u8, u16, u32, u64, u128, usize, i8, i16, i32, i64, i128, isize, bool,
);

// SAFETY: `Complex64` consists solely of two `f64` fields (`re`, `im`) with no destructor glue,
// and all-zero bytes represent the valid initialized value `0.0 + 0.0i`.
unsafe impl Zeroable for Complex64 {}

// SAFETY: `[T; N]` has the exact contiguous layout of `N` adjacent `T` values with no extra
// padding; since `T: Zeroable` accepts all-zero bytes, `N` contiguous zeroed elements are valid.
unsafe impl<T: Zeroable, const N: usize> Zeroable for [T; N] {}

/// Sealed trait for primitive scalar and index types supported by [`Workspace`](super::Workspace)
/// scoped bump checkouts (`f64`, `f32`, `Complex64`, `i64`, `i32`, `usize`, `u64`, `u32`, `u16`,
/// and `u8`).
///
/// Every implementing type is a zero-padding [`Zeroable`] scalar with `align_of::<Self>() <= 64`
/// for which any initialized byte sequence forms a valid value.
pub trait WorkspaceScalar: Zeroable + sealed::WorkspaceScalarSealed {
    /// Additive zero constant (`0.0` or `0`) used by zeroed workspace checkouts.
    const ZERO: Self;
}

macro_rules! impl_workspace_scalar {
    ($(($ty:ty, $zero:expr)),* $(,)?) => {
        $(
            const _: () = assert!(
                core::mem::size_of::<$ty>() > 0 && core::mem::align_of::<$ty>() <= 64
            );

            impl sealed::WorkspaceScalarSealed for $ty {}
            impl WorkspaceScalar for $ty {
                const ZERO: Self = $zero;
            }
        )*
    };
}

impl_workspace_scalar!(
    (f64, 0.0),
    (f32, 0.0),
    (Complex64, Complex64::new(0.0, 0.0)),
    (i64, 0),
    (i32, 0),
    (usize, 0),
    (u64, 0),
    (u32, 0),
    (u16, 0),
    (u8, 0),
);

/// Internal 64-byte aligned, 64-byte sized POD cache-line block backing [`Workspace`](super::Workspace).
#[repr(C, align(64))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct CacheLine64([u64; 8]);

// SAFETY: `CacheLine64` is a `#[repr(C, align(64))]` wrapper around `[u64; 8]` (64 bytes, zero
// padding, no `Drop` glue) for which all-zero bytes form valid zeroed `u64` lanes.
unsafe impl Zeroable for CacheLine64 {}

/// Reinterprets an exclusively borrowed slice of initialized 64-byte aligned [`CacheLine64`]
/// blocks as a mutable slice of `len` elements of `T`.
pub(super) fn slice_blocks_as_mut<T: WorkspaceScalar>(
    blocks: &mut [CacheLine64],
    len: usize,
) -> Result<&mut [T]> {
    let byte_cap = blocks
        .len()
        .saturating_mul(core::mem::size_of::<CacheLine64>());
    let byte_need = len
        .checked_mul(core::mem::size_of::<T>())
        .ok_or(Error::AllocationFailed {
            bytes: usize::MAX,
            align: 64,
        })?;
    if byte_need > byte_cap {
        return Err(Error::AllocationFailed {
            bytes: byte_need,
            align: 64,
        });
    }
    let ptr = blocks.as_mut_ptr().cast::<T>();
    // SAFETY:
    // 1. Alignment & non-null: `blocks` is a valid mutable slice of `CacheLine64`
    //    (`#[repr(C, align(64))]`), so `ptr` is non-null and 64-byte aligned, satisfying
    //    `64 >= align_of::<T>()` for all sealed `T: WorkspaceScalar`
    //    (`f64`, `f32`, `Complex64`, `i64`, `i32`, `usize`, `u64`, `u32`, `u16`, `u8`).
    // 2. Bounds & provenance: `byte_need = len * size_of::<T>() <= blocks.len() * 64`, so all
    //    `len` elements reside strictly within the single allocated object and exclusive mutable
    //    provenance of `blocks`.
    // 3. Initialization & bit validity: every byte of `blocks` is initialized, and all sealed
    //    `WorkspaceScalar` primitives are `Copy` scalars with zero padding bytes for which every
    //    initialized bit pattern is valid.
    // 4. Aliasing: the returned `&mut [T]` borrows `blocks` exclusively for its lifetime.
    let slice = unsafe { core::slice::from_raw_parts_mut(ptr, len) };
    Ok(slice)
}

/// Contiguous growable heap vector guaranteed to be aligned to `ALIGN` bytes (`64` by default).
///
/// `ALIGN` must be a power of two greater than or equal to `core::mem::align_of::<T>()`.
/// All fallible constructors and growth operations validate `ALIGN` and arithmetic bounds up front,
/// returning typed [`Error`] diagnostics without panicking or aborting on allocation failure.
pub struct AlignedVec<T, const ALIGN: usize = 64> {
    ptr: NonNull<T>,
    len: usize,
    cap: usize,
    _marker: PhantomData<T>,
}

// SAFETY: `AlignedVec<T, ALIGN>` uniquely owns its heap buffer of `T` elements just like `Vec<T>`.
// Transferring ownership across threads is sound whenever `T: Send`.
unsafe impl<T: Send, const ALIGN: usize> Send for AlignedVec<T, ALIGN> {}

// SAFETY: Shared `&AlignedVec<T, ALIGN>` references expose only `&[T]` without interior mutability.
// Sharing references across threads is sound whenever `T: Sync`.
unsafe impl<T: Sync, const ALIGN: usize> Sync for AlignedVec<T, ALIGN> {}

impl<T, const ALIGN: usize> AlignedVec<T, ALIGN> {
    #[inline]
    const fn is_valid_align() -> bool {
        ALIGN.is_power_of_two() && ALIGN >= core::mem::align_of::<T>()
    }

    #[inline]
    const fn effective_dangling_addr() -> usize {
        let min_align = core::mem::align_of::<T>();
        if Self::is_valid_align() {
            ALIGN
        } else {
            min_align
        }
    }

    #[inline]
    const fn dangling() -> NonNull<T> {
        let addr = Self::effective_dangling_addr();
        let raw = core::ptr::without_provenance_mut::<T>(addr);
        // SAFETY: `effective_dangling_addr()` returns either `ALIGN` (when `ALIGN` is a power
        // of two >= `align_of::<T>() >= 1`) or `align_of::<T>()` (>= 1), so `raw` is never null.
        unsafe { NonNull::new_unchecked(raw) }
    }

    #[inline]
    fn validate_align() -> Result<()> {
        if Self::is_valid_align() {
            Ok(())
        } else {
            Err(Error::InvalidInput {
                detail: format!(
                    "AlignedVec alignment ({ALIGN}) must be a power of two >= align_of element ({})",
                    core::mem::align_of::<T>()
                ),
            })
        }
    }

    #[inline]
    fn array_layout(cap: usize) -> Result<Layout> {
        Self::validate_align()?;
        let elem_size = core::mem::size_of::<T>();
        let bytes = cap.checked_mul(elem_size).ok_or(Error::AllocationFailed {
            bytes: usize::MAX,
            align: ALIGN,
        })?;
        Layout::from_size_align(bytes, ALIGN).map_err(|_| Error::AllocationFailed {
            bytes,
            align: ALIGN,
        })
    }

    /// Creates an empty `AlignedVec` without allocating on the heap.
    #[inline]
    #[must_use]
    pub const fn new() -> Self {
        let cap = if core::mem::size_of::<T>() == 0 && Self::is_valid_align() {
            usize::MAX
        } else {
            0
        };
        Self {
            ptr: Self::dangling(),
            len: 0,
            cap,
            _marker: PhantomData,
        }
    }

    /// Allocates an empty `AlignedVec` with exact pre-allocated capacity for `capacity` elements.
    ///
    /// Performs zero heap allocations when `capacity == 0` or `T` is zero-sized.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidInput`] if `ALIGN` is not a power of two `>= align_of::<T>()`,
    /// or [`Error::AllocationFailed`] if the byte size overflows `isize::MAX` or the allocator
    /// returns null.
    pub fn try_with_capacity(capacity: usize) -> Result<Self> {
        Self::validate_align()?;
        if core::mem::size_of::<T>() == 0 || capacity == 0 {
            return Ok(Self::new());
        }
        let layout = Self::array_layout(capacity)?;
        // SAFETY: `layout.size() > 0` because both `size_of::<T>() > 0` and `capacity > 0`,
        // and `layout` was validated by `Layout::from_size_align`.
        let raw = unsafe { std::alloc::alloc(layout) };
        let ptr = NonNull::new(raw.cast::<T>()).ok_or(Error::AllocationFailed {
            bytes: layout.size(),
            align: ALIGN,
        })?;
        Ok(Self {
            ptr,
            len: 0,
            cap: capacity,
            _marker: PhantomData,
        })
    }

    /// Initialize independent columns directly into their final allocation.
    /// Only the sealed scalar types of Mat use this helper.
    pub(crate) fn try_init_columns(
        nrows: usize,
        ncols: usize,
        par: crate::Execution<'_>,
        init: impl Fn(usize, usize) -> T + Sync,
    ) -> Result<Self>
    where
        T: crate::Float,
    {
        use core::mem::MaybeUninit;
        use std::sync::Mutex;

        let len = nrows
            .checked_mul(ncols)
            .ok_or_else(|| Error::InvalidInput {
                detail: format!("matrix dimensions ({nrows} x {ncols}) overflow usize"),
            })?;
        let mut out = Self::try_with_capacity(len)?;
        if len == 0 {
            return Ok(out);
        }
        // SAFETY: Float is sealed to f32/f64. try_with_capacity checked
        // alignment and allocated len non-ZST elements of T. MaybeUninit<T>
        // has the same layout, permits uninitialized bytes and does not
        // read them. This is the only borrow of out's storage until all
        // disjoint column writes join. No target features are required.
        let slots = unsafe {
            core::slice::from_raw_parts_mut(out.ptr.as_ptr().cast::<MaybeUninit<T>>(), len)
        };
        let fill = |first, chunk: &mut [MaybeUninit<T>]| {
            for (j, col) in chunk.chunks_exact_mut(nrows).enumerate() {
                for (i, slot) in col.iter_mut().enumerate() {
                    slot.write(init(i, first + j));
                }
            }
        };
        let workers = par.partition_budget().min(ncols).min(32);
        if workers == 1 {
            fill(0, slots);
        } else {
            let width = ncols.div_ceil(2 * workers);
            let chunks = Mutex::new(slots.chunks_mut(width * nrows).enumerate());
            let take = || chunks.lock().unwrap_or_else(|e| e.into_inner()).next();
            crate::execute_chunks(par, workers, 1, |_, _| {
                while let Some((index, chunk)) = take() {
                    fill(index * width, chunk);
                }
            });
        }
        // Each chunk contains whole columns. The iterator is exhausted
        // only after handing out every column exactly once. If init or a
        // worker unwinds, len stays zero and T: Copy needs no cleanup.
        out.len = len;
        Ok(out)
    }

    /// Allocates an `AlignedVec` of length `len` with all elements zero-initialized.
    ///
    /// Uses OS zero-page allocation (`std::alloc::alloc_zeroed`) when `len > 0` and `T` is
    /// non-zero-sized.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidInput`] if `ALIGN` is invalid, or [`Error::AllocationFailed`] on
    /// size overflow or allocator exhaustion.
    pub fn try_zeroed(len: usize) -> Result<Self>
    where
        T: Zeroable,
    {
        Self::validate_align()?;
        if core::mem::size_of::<T>() == 0 {
            return Ok(Self {
                ptr: Self::dangling(),
                len,
                cap: usize::MAX,
                _marker: PhantomData,
            });
        }
        if len == 0 {
            return Ok(Self::new());
        }
        let layout = Self::array_layout(len)?;
        // SAFETY: `layout.size() > 0` because both `size_of::<T>() > 0` and `len > 0`,
        // and `T: Zeroable` guarantees all-zero bytes form `len` valid initialized `T` values.
        let raw = unsafe { std::alloc::alloc_zeroed(layout) };
        let ptr = NonNull::new(raw.cast::<T>()).ok_or(Error::AllocationFailed {
            bytes: layout.size(),
            align: ALIGN,
        })?;
        Ok(Self {
            ptr,
            len,
            cap: len,
            _marker: PhantomData,
        })
    }

    /// Ensures capacity for at least `self.len() + additional` elements, growing geometrically
    /// when reallocation is needed.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidInput`] if `ALIGN` is invalid, or [`Error::AllocationFailed`] if
    /// `self.len() + additional` overflows or heap allocation fails (leaving `self` unmodified).
    pub fn try_reserve(&mut self, additional: usize) -> Result<()> {
        Self::validate_align()?;
        let required = self
            .len
            .checked_add(additional)
            .ok_or(Error::AllocationFailed {
                bytes: usize::MAX,
                align: ALIGN,
            })?;
        if required <= self.cap {
            return Ok(());
        }
        let doubled = self.cap.saturating_mul(2).max(required);
        let (target_cap, new_layout) = match Self::array_layout(doubled) {
            Ok(layout) => (doubled, layout),
            Err(_) => (required, Self::array_layout(required)?),
        };
        self.realloc_to_layout(target_cap, new_layout)
    }

    fn realloc_to_layout(&mut self, new_cap: usize, new_layout: Layout) -> Result<()> {
        let raw = if self.cap == 0 {
            // SAFETY: `new_layout.size() > 0` because callers only enter with `new_cap > 0` and
            // non-ZST `T` (valid ZSTs keep `self.cap == usize::MAX`).
            unsafe { std::alloc::alloc(new_layout) }
        } else {
            let old_layout = Self::array_layout(self.cap)?;
            let old_ptr = self.ptr.as_ptr().cast::<u8>();
            // SAFETY: `old_ptr` was allocated with `std::alloc` using `old_layout` (which shares
            // alignment `ALIGN` with `new_layout`), and `new_layout` was validated by
            // `Self::array_layout` with `new_cap > 0` and `size_of::<T>() > 0`, so
            // `new_layout.size() > 0` and rounding up to `ALIGN` does not exceed `isize::MAX`.
            unsafe { std::alloc::realloc(old_ptr, old_layout, new_layout.size()) }
        };
        let ptr = NonNull::new(raw.cast::<T>()).ok_or(Error::AllocationFailed {
            bytes: new_layout.size(),
            align: ALIGN,
        })?;
        self.ptr = ptr;
        self.cap = new_cap;
        Ok(())
    }

    /// Appends `value` to the back of the vector, growing capacity if full.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidInput`] if `ALIGN` is invalid, or [`Error::AllocationFailed`] if
    /// capacity cannot grow (dropping `value` cleanly without mutating existing elements).
    pub fn try_push(&mut self, value: T) -> Result<()> {
        Self::validate_align()?;
        if self.len == self.cap {
            if core::mem::size_of::<T>() == 0 {
                return Err(Error::AllocationFailed {
                    bytes: usize::MAX,
                    align: ALIGN,
                });
            }
            if self.cap == 0 {
                if self.try_reserve(4).is_err() {
                    self.try_reserve(1)?;
                }
            } else {
                self.try_reserve(1)?;
            }
        }
        // SAFETY: Alignment is valid and the full-buffer case above either
        // reserved at least one slot or returned an error.
        unsafe { self.push_unchecked(value) };
        Ok(())
    }

    /// # Safety
    ///
    /// The caller must validate `ALIGN` and ensure `self.len < self.cap`.
    #[inline]
    unsafe fn push_unchecked(&mut self, value: T) {
        let dst = self.ptr.as_ptr().wrapping_add(self.len);
        // SAFETY: The exclusive borrow owns the first spare slot. The caller's
        // capacity check puts it within the aligned allocation, or at the
        // aligned dangling pointer with zero byte offset for a ZST. Writing
        // initializes it before publishing the new length. No ISA is required.
        unsafe { dst.write(value) };
        self.len += 1;
    }

    /// Removes and returns the last element, or returns `None` if empty.
    ///
    /// Capacity and alignment are retained so callers can reuse the allocation after a pop.
    /// The caller takes ownership of the returned value, including its destructor.
    #[inline]
    pub fn pop(&mut self) -> Option<T> {
        self.len = self.len.checked_sub(1)?;
        let last = self.ptr.as_ptr().wrapping_add(self.len);
        // SAFETY: The old length was nonzero and at most capacity, so `last` is the
        // final initialized, T-aligned slot. For a ZST the byte offset is zero and
        // the non-null aligned dangling pointer suffices. The exclusive borrow and
        // shortened length transfer ownership exactly once, without a second drop.
        Some(unsafe { last.read() })
    }

    /// Overwrites all `0..self.len()` elements in place with all-zero bytes (`0.0` / `0`).
    #[inline]
    pub fn zero_fill(&mut self)
    where
        T: Zeroable,
    {
        if core::mem::size_of::<T>() > 0 && self.len > 0 {
            let dst = self.ptr.as_ptr();
            // SAFETY: `dst` is non-null, aligned to `ALIGN >= align_of::<T>()`, and valid for
            // `self.len` elements; `T: Zeroable` has no `Drop` glue and accepts all-zero bits.
            unsafe {
                core::ptr::write_bytes(dst, 0, self.len);
            }
        }
    }

    /// Grows `self.len()` to at least `min_len` (exposing full allocated capacity) with all newly
    /// exposed elements zero-initialized.
    pub(super) fn try_grow_zeroed(&mut self, min_len: usize) -> Result<()>
    where
        T: Zeroable,
    {
        Self::validate_align()?;
        if min_len <= self.len {
            return Ok(());
        }
        if self.cap == 0 && self.len == 0 {
            *self = Self::try_zeroed(min_len)?;
            return Ok(());
        }
        let additional = min_len - self.len;
        self.try_reserve(additional)?;
        let new_len = if core::mem::size_of::<T>() == 0 {
            min_len
        } else {
            self.cap
        };
        let add_count = new_len - self.len;
        if core::mem::size_of::<T>() > 0 && add_count > 0 {
            // SAFETY: `self.len + add_count == self.cap`, so `self.len` is within the allocated
            // buffer pointed to by `self.ptr`.
            let tail = unsafe { self.ptr.as_ptr().add(self.len) };
            // SAFETY: `tail` is valid for `add_count` elements within `self.cap`, properly aligned,
            // and `T: Zeroable` guarantees all-zero bytes form valid initialized `T` elements.
            unsafe {
                core::ptr::write_bytes(tail, 0, add_count);
            }
        }
        self.len = new_len;
        Ok(())
    }

    /// Fallibly clones all elements into a newly allocated `AlignedVec` with matching alignment.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidInput`] if `ALIGN` is invalid, or [`Error::AllocationFailed`] if
    /// allocating the clone's backing buffer fails.
    pub fn try_clone(&self) -> Result<Self>
    where
        T: Clone,
    {
        let mut out = Self::try_with_capacity(self.len)?;
        for item in self.as_slice() {
            out.try_push(item.clone())?;
        }
        Ok(out)
    }

    /// Resizes to `new_len`, preserving the prefix and filling new slots with `value`.
    ///
    /// Growth clones `value` for all but the last new slot, then moves it into that
    /// slot. Shrinking drops excess elements and retains capacity and alignment.
    ///
    /// ```
    /// use linearspan_core::AlignedVec;
    ///
    /// let mut table = AlignedVec::<u32, 64>::try_with_capacity(8)?;
    /// table.try_push(0)?;
    /// table.try_resize(8, u32::MAX)?;
    /// assert_eq!(table[0], 0);
    /// assert_eq!(&table[1..], &[u32::MAX; 7]);
    /// # Ok::<(), linearspan_core::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidInput`] for invalid alignment or [`Error::AllocationFailed`]
    /// if the buffer size overflows or allocation fails. Either error leaves the vector
    /// unchanged.
    ///
    /// # Panics
    ///
    /// If `T::clone` panics, any successfully appended clones remain in the vector.
    pub fn try_resize(&mut self, new_len: usize, value: T) -> Result<()>
    where
        T: Clone,
    {
        if new_len <= self.len {
            Self::validate_align()?;
            self.truncate(new_len);
            return Ok(());
        }

        let additional = new_len - self.len;
        self.try_reserve(additional)?;
        for item in core::iter::repeat_n(value, additional) {
            // SAFETY: try_reserve validated ALIGN and reserved all additional
            // slots. repeat_n produces exactly that many items. Each write
            // advances len once, even if a later clone unwinds.
            unsafe { self.push_unchecked(item) };
        }
        Ok(())
    }

    /// Resizes to `new_len`, preserving the prefix and filling new slots by calling `f`.
    ///
    /// When growing, `f` is invoked in index order once for each newly appended slot after
    /// reserving capacity up front. When shrinking or keeping the same length, `f` is never
    /// called; excess elements are dropped in place while capacity and alignment are retained.
    ///
    /// ```
    /// use linearspan_core::AlignedVec;
    ///
    /// let mut seq = AlignedVec::<usize, 64>::try_with_capacity(4)?;
    /// seq.try_push(10)?;
    /// let mut next = 20_usize;
    /// seq.try_resize_with(4, || {
    ///     let out = next;
    ///     next += 10;
    ///     out
    /// })?;
    /// assert_eq!(seq.as_slice(), &[10, 20, 30, 40]);
    /// # Ok::<(), linearspan_core::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidInput`] for invalid alignment or [`Error::AllocationFailed`]
    /// if the buffer size overflows or allocation fails. Either error leaves the vector
    /// unchanged without calling `f`.
    ///
    /// # Panics
    ///
    /// If `f` panics after producing `k` elements, `self.len()` reflects the `old_len + k`
    /// initialized elements so unwinding drops every initialized element without touching
    /// uninitialized capacity.
    pub fn try_resize_with<F: FnMut() -> T>(&mut self, new_len: usize, mut f: F) -> Result<()> {
        if new_len <= self.len {
            Self::validate_align()?;
            self.truncate(new_len);
            return Ok(());
        }

        let additional = new_len - self.len;
        self.try_reserve(additional)?;
        for _ in 0..additional {
            let item = f();
            // SAFETY: `try_reserve(additional)` validated `ALIGN` and reserved all `additional`
            // slots. Evaluating `f()` before `push_unchecked` ensures `self.len` always equals
            // the initialized prefix if `f()` unwinds, and `self.len < self.cap` holds at each
            // write.
            unsafe { self.push_unchecked(item) };
        }
        Ok(())
    }

    /// Shrinks allocated capacity to match `self.len()` while preserving `ALIGN` alignment.
    ///
    /// If `self.is_empty()` on a non-zero-sized element type with spare capacity, the backing
    /// buffer is deallocated and `self.capacity()` becomes `0` with a dangling `ALIGN`-aligned
    /// pointer. Zero-sized element types and already-tight buffers (`capacity == len`) succeed
    /// without touching the allocator.
    ///
    /// ```
    /// use linearspan_core::AlignedVec;
    ///
    /// let mut buf = AlignedVec::<f64, 128>::try_with_capacity(32)?;
    /// buf.try_resize(4, 1.5)?;
    /// buf.try_shrink_to_fit()?;
    /// assert_eq!(buf.capacity(), 4);
    /// assert_eq!(buf.as_ptr() as usize % 128, 0);
    ///
    /// buf.clear();
    /// buf.try_shrink_to_fit()?;
    /// assert_eq!(buf.capacity(), 0);
    /// assert_eq!(buf.as_ptr() as usize % 128, 0);
    /// # Ok::<(), linearspan_core::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidInput`] for invalid alignment or [`Error::AllocationFailed`]
    /// if the allocator fails to shrink a non-empty buffer, leaving the existing buffer,
    /// capacity, alignment, and elements intact.
    pub fn try_shrink_to_fit(&mut self) -> Result<()> {
        Self::validate_align()?;
        if core::mem::size_of::<T>() == 0 || self.cap <= self.len {
            return Ok(());
        }
        if self.len == 0 {
            let old_layout = Self::array_layout(self.cap)?;
            let old_ptr = self.ptr.as_ptr().cast::<u8>();
            self.ptr = Self::dangling();
            self.cap = 0;
            // SAFETY: `size_of::<T>() > 0` and `self.cap > 0` guarantee `old_ptr` owns a live
            // `std::alloc` buffer allocated with `old_layout`, and `self.len == 0` guarantees
            // no initialized elements remain. Resetting `self.ptr` and `self.cap` first prevents
            // double-free.
            unsafe {
                std::alloc::dealloc(old_ptr, old_layout);
            }
            return Ok(());
        }
        let new_layout = Self::array_layout(self.len)?;
        self.realloc_to_layout(self.len, new_layout)
    }

    /// Shortens the vector to `new_len` elements, dropping excess elements in place while
    /// retaining allocated capacity.
    ///
    /// Has no effect if `new_len >= self.len()`.
    pub fn truncate(&mut self, new_len: usize) {
        if new_len >= self.len {
            return;
        }
        let old_len = self.len;
        // Reduce `self.len` prior to running destructors so an unwinding `T::drop` cannot cause
        // `AlignedVec::drop` to double-drop `new_len..old_len`.
        self.len = new_len;
        if core::mem::needs_drop::<T>() {
            let drop_count = old_len - new_len;
            // SAFETY: For non-ZSTs, `new_len < old_len <= self.cap` lies within the allocated
            // buffer; for ZSTs, byte offset is `0` on the aligned dangling pointer.
            let tail = unsafe { self.ptr.as_ptr().add(new_len) };
            let to_drop = core::ptr::slice_from_raw_parts_mut(tail, drop_count);
            // SAFETY: `new_len..old_len` were initialized elements of `self`, `tail` is aligned to
            // `ALIGN >= align_of::<T>()`, and `self.len` already excludes this range.
            unsafe {
                core::ptr::drop_in_place(to_drop);
            }
        }
    }

    /// Clears all elements in place while retaining the underlying aligned capacity.
    #[inline]
    pub fn clear(&mut self) {
        self.truncate(0);
    }

    /// Returns the number of initialized elements in the vector.
    #[inline]
    #[must_use]
    pub const fn len(&self) -> usize {
        self.len
    }

    /// Returns `true` if the vector contains zero elements.
    #[inline]
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Returns the number of elements the vector can hold without reallocating.
    #[inline]
    #[must_use]
    pub const fn capacity(&self) -> usize {
        self.cap
    }

    /// Returns a raw const pointer to the vector's buffer, guaranteed aligned to `ALIGN` when
    /// `ALIGN` is valid.
    #[inline]
    #[must_use]
    pub const fn as_ptr(&self) -> *const T {
        self.ptr.as_ptr()
    }

    /// Returns a raw mutable pointer to the vector's buffer, guaranteed aligned to `ALIGN` when
    /// `ALIGN` is valid.
    #[inline]
    #[must_use]
    pub fn as_mut_ptr(&mut self) -> *mut T {
        self.ptr.as_ptr()
    }

    /// Views all initialized elements as a shared slice.
    #[inline]
    #[must_use]
    pub fn as_slice(&self) -> &[T] {
        let ptr = self.ptr.as_ptr();
        // SAFETY: `ptr` is non-null, aligned to at least `align_of::<T>()`, and points to
        // `self.len` contiguous initialized elements (or a valid dangling pointer when `len == 0`
        // or `size_of::<T>() == 0`).
        unsafe { core::slice::from_raw_parts(ptr, self.len) }
    }

    /// Views all initialized elements as a mutable slice.
    #[inline]
    #[must_use]
    pub fn as_mut_slice(&mut self) -> &mut [T] {
        let ptr = self.ptr.as_ptr();
        // SAFETY: `ptr` is non-null, aligned to at least `align_of::<T>()`, uniquely borrowed via
        // `&mut self`, and points to `self.len` contiguous initialized elements.
        unsafe { core::slice::from_raw_parts_mut(ptr, self.len) }
    }
}

impl<T, const ALIGN: usize> Default for AlignedVec<T, ALIGN> {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

struct DeallocGuard {
    ptr: *mut u8,
    layout: Option<Layout>,
}

impl Drop for DeallocGuard {
    fn drop(&mut self) {
        if let Some(layout) = self.layout {
            // SAFETY: `self.ptr` was allocated via `std::alloc` with this exact non-zero `layout`
            // and is deallocated once after element destructors complete or unwind.
            unsafe {
                std::alloc::dealloc(self.ptr, layout);
            }
        }
    }
}

impl<T, const ALIGN: usize> Drop for AlignedVec<T, ALIGN> {
    fn drop(&mut self) {
        let layout = if core::mem::size_of::<T>() > 0 && self.cap > 0 {
            Self::array_layout(self.cap).ok()
        } else {
            None
        };
        let len = self.len;
        self.len = 0;
        self.cap = 0;
        let _dealloc = DeallocGuard {
            ptr: self.ptr.as_ptr().cast::<u8>(),
            layout,
        };
        if core::mem::needs_drop::<T>() && len > 0 {
            let to_drop = core::ptr::slice_from_raw_parts_mut(self.ptr.as_ptr(), len);
            // SAFETY: `0..len` were initialized elements of `self`, `self.ptr` is non-null and
            // aligned to `ALIGN >= align_of::<T>()`, and `_dealloc` defers freeing heap memory
            // until `drop_in_place` finishes.
            unsafe {
                core::ptr::drop_in_place(to_drop);
            }
        }
    }
}

impl<T, const ALIGN: usize> Deref for AlignedVec<T, ALIGN> {
    type Target = [T];

    #[inline]
    fn deref(&self) -> &[T] {
        self.as_slice()
    }
}

impl<T, const ALIGN: usize> DerefMut for AlignedVec<T, ALIGN> {
    #[inline]
    fn deref_mut(&mut self) -> &mut [T] {
        self.as_mut_slice()
    }
}

impl<T, const ALIGN: usize> AsRef<[T]> for AlignedVec<T, ALIGN> {
    #[inline]
    fn as_ref(&self) -> &[T] {
        self.as_slice()
    }
}

impl<T, const ALIGN: usize> AsMut<[T]> for AlignedVec<T, ALIGN> {
    #[inline]
    fn as_mut(&mut self) -> &mut [T] {
        self.as_mut_slice()
    }
}

impl<T: fmt::Debug, const ALIGN: usize> fmt::Debug for AlignedVec<T, ALIGN> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_list().entries(self.as_slice()).finish()
    }
}

impl<T: PartialEq, const ALIGN: usize, const OTHER_ALIGN: usize>
    PartialEq<AlignedVec<T, OTHER_ALIGN>> for AlignedVec<T, ALIGN>
{
    #[inline]
    fn eq(&self, other: &AlignedVec<T, OTHER_ALIGN>) -> bool {
        self.as_slice() == other.as_slice()
    }
}

impl<T: Eq, const ALIGN: usize> Eq for AlignedVec<T, ALIGN> {}

#[cfg(test)]
mod tests {
    use core::cell::Cell;
    use std::rc::Rc;

    use super::{AlignedVec, Zeroable};
    use crate::Error;

    fn assert_send<T: Send>() {}
    fn assert_sync<T: Sync>() {}

    #[test]
    fn send_sync_bounds_match_vec() {
        assert_send::<AlignedVec<f64, 64>>();
        assert_sync::<AlignedVec<f64, 64>>();
        assert_send::<AlignedVec<String, 128>>();
        assert_sync::<AlignedVec<String, 128>>();
        // Note: `Rc<u8>` is `!Send` and `!Sync`, so `AlignedVec<Rc<u8>>` can still be used locally
        // on a single thread without falsely implementing `Send` or `Sync`.
        let mut local: AlignedVec<Rc<u8>, 64> = AlignedVec::new();
        local.try_push(Rc::new(7)).unwrap();
        assert_eq!(*local[0], 7);
    }

    #[test]
    fn zero_capacity_and_alignments_64_and_128() {
        let empty64: AlignedVec<f64, 64> = AlignedVec::new();
        assert!(empty64.is_empty());
        assert_eq!(empty64.len(), 0);
        assert_eq!(empty64.capacity(), 0);
        assert_eq!(empty64.as_ptr() as usize % 64, 0);
        assert_eq!(empty64.as_slice(), &[]);

        let cap0 = AlignedVec::<f64, 128>::try_with_capacity(0).unwrap();
        assert_eq!(cap0.capacity(), 0);
        assert_eq!(cap0.as_ptr() as usize % 128, 0);

        let zero0 = AlignedVec::<f64, 128>::try_zeroed(0).unwrap();
        assert_eq!(zero0.len(), 0);
        assert_eq!(zero0.capacity(), 0);
        assert_eq!(zero0.as_ptr() as usize % 128, 0);

        let mut v64 = AlignedVec::<f64, 64>::try_zeroed(19).unwrap();
        assert_eq!(v64.as_ptr() as usize % 64, 0);
        assert_eq!(v64.len(), 19);
        assert_eq!(v64.capacity(), 19);
        assert!(v64.iter().all(|&x| x == 0.0));
        for (i, slot) in v64.as_mut_slice().iter_mut().enumerate() {
            *slot = i as f64 + 0.5;
        }
        let cloned = v64.try_clone().unwrap();
        assert_eq!(cloned.as_ptr() as usize % 64, 0);
        assert_eq!(cloned, v64);
        v64.zero_fill();
        assert!(v64.iter().all(|&x| x == 0.0));

        let mut v128 = AlignedVec::<u32, 128>::try_with_capacity(3).unwrap();
        assert_eq!(v128.as_ptr() as usize % 128, 0);
        for k in 0..35_u32 {
            v128.try_push(k * 3).unwrap();
            assert_eq!(v128.as_ptr() as usize % 128, 0);
        }
        assert_eq!(v128.len(), 35);
        assert_eq!(v128[34], 102);
    }

    #[test]
    fn custom_pod_zeroable_and_zst_operations_have_zero_ub() {
        #[repr(C)]
        #[derive(Clone, Copy, Debug, PartialEq)]
        struct CustomHistBin {
            grad: f64,
            hess: f64,
            count: u32,
            pad: u32,
        }

        // SAFETY: `CustomHistBin` is a `#[repr(C)]` `Copy` struct of primitive numeric fields
        // (`2 * 8 + 2 * 4 = 24` bytes, zero padding) where all-zero bytes represent `{0.0, 0.0, 0, 0}`.
        unsafe impl Zeroable for CustomHistBin {}

        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        struct ZeroSizedTag;

        // SAFETY: `ZeroSizedTag` has size 0 and no `Drop` glue, so zero bytes trivially form a valid value.
        unsafe impl Zeroable for ZeroSizedTag {}

        #[repr(align(16))]
        #[derive(Clone, Debug)]
        struct AlignedDroppableZst<'a>(&'a Cell<usize>);

        impl Drop for AlignedDroppableZst<'_> {
            fn drop(&mut self) {
                self.0.set(self.0.get() + 1);
            }
        }

        let mut pod_vec = AlignedVec::<CustomHistBin, 64>::try_zeroed(5).unwrap();
        assert_eq!(pod_vec.len(), 5);
        assert_eq!(pod_vec.as_ptr() as usize % 64, 0);
        assert!(pod_vec.iter().all(|b| b.grad == 0.0 && b.count == 0));
        pod_vec[0].count = 9;
        pod_vec.zero_fill();
        assert_eq!(pod_vec[0].count, 0);

        let mut unit_vec = AlignedVec::<ZeroSizedTag, 64>::try_zeroed(7).unwrap();
        assert_eq!(unit_vec.len(), 7);
        assert_eq!(unit_vec.capacity(), usize::MAX);
        assert_eq!(unit_vec.as_ptr() as usize % 64, 0);
        unit_vec.zero_fill();
        unit_vec.try_push(ZeroSizedTag).unwrap();
        assert_eq!(unit_vec.len(), 8);

        let drops = Cell::new(0);
        {
            let mut z = AlignedVec::<AlignedDroppableZst<'_>, 64>::try_with_capacity(10).unwrap();
            assert_eq!(z.as_ptr() as usize % 64, 0);
            for _ in 0..5 {
                z.try_push(AlignedDroppableZst(&drops)).unwrap();
            }
            assert_eq!(z.len(), 5);
            let z_clone = z.try_clone().unwrap();
            assert_eq!(z_clone.len(), 5);
            z.truncate(2);
            assert_eq!(drops.get(), 3);
            drop(z_clone);
            assert_eq!(drops.get(), 8);
        }
        assert_eq!(drops.get(), 10);
    }

    #[test]
    fn resize_preserves_prefix_and_drops_only_removed_elements() {
        let fill = Rc::new(7);
        let mut v = AlignedVec::<Rc<u32>, 128>::try_with_capacity(1).unwrap();
        v.try_push(Rc::new(0)).unwrap();
        v.try_resize(4, Rc::clone(&fill)).unwrap();
        assert_eq!(v.as_ptr().addr() % 128, 0);
        assert_eq!(*v[0], 0);
        assert_eq!(Rc::strong_count(&fill), 4);

        let cap = v.capacity();
        v.try_resize(2, Rc::clone(&fill)).unwrap();
        assert_eq!(v.capacity(), cap);
        assert_eq!(Rc::strong_count(&fill), 2);
        v.try_resize(2, Rc::new(9)).unwrap();
        assert!(Rc::ptr_eq(&v[1], &fill));
        v.try_resize(0, Rc::clone(&fill)).unwrap();
        assert_eq!(v.capacity(), cap);
        assert_eq!(Rc::strong_count(&fill), 1);
    }

    #[test]
    fn resize_publishes_only_completed_clones_on_unwind() {
        use std::panic::{AssertUnwindSafe, catch_unwind};

        struct Item(Rc<()>);
        impl Clone for Item {
            fn clone(&self) -> Self {
                assert!(Rc::strong_count(&self.0) < 3, "second clone");
                Self(Rc::clone(&self.0))
            }
        }

        let shared = Rc::new(());
        let mut v = AlignedVec::<Item>::new();
        let result = catch_unwind(AssertUnwindSafe(|| {
            v.try_resize(4, Item(Rc::clone(&shared)))
        }));
        assert!(result.is_err());
        assert_eq!(v.len(), 1);
        assert!(Rc::ptr_eq(&v[0].0, &shared));
        drop(v);
        assert_eq!(Rc::strong_count(&shared), 1);
    }

    #[test]
    fn resize_rejects_invalid_alignment_and_overflow_before_mutation() {
        let mut bad = AlignedVec::<u32, 3>::new();
        for len in [0, 1] {
            assert!(matches!(
                bad.try_resize(len, 0),
                Err(Error::InvalidInput { .. })
            ));
        }
        let mut v = AlignedVec::<u32>::new();
        v.try_push(42).unwrap();
        let (ptr, cap) = (v.as_ptr(), v.capacity());
        assert!(matches!(
            v.try_resize(usize::MAX, 0),
            Err(Error::AllocationFailed { align: 64, .. })
        ));
        assert_eq!((v.as_ptr(), v.capacity()), (ptr, cap));
        assert_eq!(v.as_slice(), &[42]);
    }

    #[test]
    fn pop_moves_last_element_and_preserves_capacity() {
        let mut v = AlignedVec::<Rc<usize>>::new();
        assert!(v.pop().is_none());
        let last = Rc::new(2);
        v.try_push(Rc::new(1)).unwrap();
        v.try_push(Rc::clone(&last)).unwrap();
        let capacity = v.capacity();
        let popped = v.pop().unwrap();
        assert!(Rc::ptr_eq(&popped, &last));
        assert_eq!(v.len(), 1);
        assert_eq!(v.capacity(), capacity);
        assert_eq!(*v.pop().unwrap(), 1);
        assert!(v.pop().is_none());
        v.try_push(Rc::new(3)).unwrap();
        drop(v);
        assert_eq!(Rc::strong_count(&last), 2);
        drop(popped);
        assert_eq!(Rc::strong_count(&last), 1);
    }

    #[test]
    fn resize_and_pop_transfer_zero_sized_destructors() {
        use core::sync::atomic::{AtomicUsize, Ordering};

        static DROPS: AtomicUsize = AtomicUsize::new(0);
        #[derive(Clone)]
        #[repr(align(64))]
        struct Tag;
        impl Drop for Tag {
            fn drop(&mut self) {
                DROPS.fetch_add(1, Ordering::Relaxed);
            }
        }

        assert_eq!(core::mem::size_of::<Tag>(), 0);
        let mut v = AlignedVec::<Tag>::new();
        v.try_push(Tag).unwrap();
        v.try_push(Tag).unwrap();
        v.try_resize(4, Tag).unwrap();
        assert_eq!(v.capacity(), usize::MAX);
        assert_eq!(DROPS.load(Ordering::Relaxed), 0);
        v.try_resize(2, Tag).unwrap();
        // Two removed elements and the unused fill value.
        assert_eq!(DROPS.load(Ordering::Relaxed), 3);
        let popped = v.pop().unwrap();
        assert_eq!(DROPS.load(Ordering::Relaxed), 3);
        drop(v);
        assert_eq!(DROPS.load(Ordering::Relaxed), 4);
        drop(popped);
        assert_eq!(DROPS.load(Ordering::Relaxed), 5);
    }

    #[test]
    fn non_zst_drop_reserve_and_clone_tracking() {
        #[derive(Debug)]
        struct Tracked<'a> {
            id: usize,
            drops: &'a Cell<usize>,
        }

        impl Clone for Tracked<'_> {
            fn clone(&self) -> Self {
                Self {
                    id: self.id + 100,
                    drops: self.drops,
                }
            }
        }

        impl Drop for Tracked<'_> {
            fn drop(&mut self) {
                self.drops.set(self.drops.get() + 1);
            }
        }

        let drops = Cell::new(0);
        {
            let mut v: AlignedVec<Tracked<'_>, 64> = AlignedVec::new();
            for id in 0..11 {
                v.try_push(Tracked { id, drops: &drops }).unwrap();
            }
            assert_eq!(v.len(), 11);
            assert!(v.capacity() >= 11);
            v.try_reserve(32).unwrap();
            assert!(v.capacity() >= 43);
            assert_eq!(v.as_ptr() as usize % 64, 0);

            let c = v.try_clone().unwrap();
            assert_eq!(c.len(), 11);
            assert_eq!(c[10].id, 110);
            v.clear();
            assert!(v.is_empty());
            assert_eq!(drops.get(), 11);
            drop(c);
            assert_eq!(drops.get(), 22);
        }
        assert_eq!(drops.get(), 22);
    }

    #[test]
    fn invalid_alignment_and_overflow_fail_closed() {
        assert!(matches!(
            AlignedVec::<f64, 0>::try_with_capacity(4),
            Err(Error::InvalidInput { .. })
        ));
        assert!(matches!(
            AlignedVec::<f64, 3>::try_with_capacity(4),
            Err(Error::InvalidInput { .. })
        ));
        assert!(matches!(
            AlignedVec::<f64, 4>::try_zeroed(2),
            Err(Error::InvalidInput { .. })
        ));
        let mut bad_new: AlignedVec<f64, 4> = AlignedVec::new();
        assert_eq!(bad_new.as_slice(), &[]);
        assert!(matches!(
            bad_new.try_push(1.0),
            Err(Error::InvalidInput { .. })
        ));

        assert!(matches!(
            AlignedVec::<f64, 64>::try_with_capacity(usize::MAX),
            Err(Error::AllocationFailed { align: 64, .. })
        ));
        assert!(matches!(
            AlignedVec::<f64, 64>::try_zeroed(isize::MAX as usize),
            Err(Error::AllocationFailed { align: 64, .. })
        ));
    }

    #[test]
    fn unwind_safety_in_try_clone_truncate_and_drop_leaks_nothing() {
        use std::panic::{AssertUnwindSafe, catch_unwind};

        #[derive(Debug)]
        struct BombOnClone<'a> {
            idx: usize,
            drops: &'a Cell<usize>,
        }

        impl Clone for BombOnClone<'_> {
            fn clone(&self) -> Self {
                assert!(self.idx != 3, "simulated panic in Clone at idx 3");
                Self {
                    idx: self.idx,
                    drops: self.drops,
                }
            }
        }

        impl Drop for BombOnClone<'_> {
            fn drop(&mut self) {
                self.drops.set(self.drops.get() + 1);
            }
        }

        let clone_drops = Cell::new(0);
        {
            let mut src: AlignedVec<BombOnClone<'_>, 64> = AlignedVec::new();
            for idx in 0..5 {
                src.try_push(BombOnClone {
                    idx,
                    drops: &clone_drops,
                })
                .unwrap();
            }
            let unwind_res = catch_unwind(AssertUnwindSafe(|| src.try_clone()));
            assert!(unwind_res.is_err());
            // The 3 elements cloned prior to idx 3 must have been dropped once and buffer freed.
            assert_eq!(clone_drops.get(), 3);
        }
        // Plus the 5 source elements dropped cleanly.
        assert_eq!(clone_drops.get(), 8);

        #[derive(Debug)]
        struct BombOnDrop<'a> {
            explode: bool,
            drops: &'a Cell<usize>,
        }

        impl Drop for BombOnDrop<'_> {
            fn drop(&mut self) {
                self.drops.set(self.drops.get() + 1);
                assert!(!self.explode, "simulated panic in Drop");
            }
        }

        // Unwind during `truncate(1)` must not double-drop truncated elements when `v` later drops.
        let trunc_drops = Cell::new(0);
        let trunc_res = catch_unwind(AssertUnwindSafe(|| {
            let mut v = AlignedVec::<BombOnDrop<'_>, 64>::try_with_capacity(4).unwrap();
            v.try_push(BombOnDrop {
                explode: false,
                drops: &trunc_drops,
            })
            .unwrap();
            v.try_push(BombOnDrop {
                explode: true,
                drops: &trunc_drops,
            })
            .unwrap();
            v.try_push(BombOnDrop {
                explode: false,
                drops: &trunc_drops,
            })
            .unwrap();
            v.truncate(1);
        }));
        assert!(trunc_res.is_err());
        assert_eq!(trunc_drops.get(), 3);

        // Unwind during `AlignedVec::drop` must still deallocate the heap buffer via `DeallocGuard`.
        let drop_count = Cell::new(0);
        let drop_res = catch_unwind(AssertUnwindSafe(|| {
            let mut v = AlignedVec::<BombOnDrop<'_>, 128>::try_with_capacity(4).unwrap();
            v.try_push(BombOnDrop {
                explode: true,
                drops: &drop_count,
            })
            .unwrap();
            v.try_push(BombOnDrop {
                explode: false,
                drops: &drop_count,
            })
            .unwrap();
        }));
        assert!(drop_res.is_err());
        assert_eq!(drop_count.get(), 2);
    }

    #[test]
    fn resize_with_grows_shrinks_noops_and_handles_zst_and_custom_alignments() {
        #[derive(Debug)]
        struct NonCloneTracked<'a> {
            value: usize,
            drops: &'a Cell<usize>,
        }

        impl Drop for NonCloneTracked<'_> {
            fn drop(&mut self) {
                self.drops.set(self.drops.get() + 1);
            }
        }

        let drops = Cell::new(0);
        let calls = Cell::new(0);
        {
            // Grow from empty with 128B alignment on a non-Clone Drop type.
            let mut v = AlignedVec::<NonCloneTracked<'_>, 128>::new();
            v.try_resize_with(3, || {
                let c = calls.get();
                calls.set(c + 1);
                NonCloneTracked {
                    value: 10 + c,
                    drops: &drops,
                }
            })
            .unwrap();
            assert_eq!(v.len(), 3);
            assert_eq!(calls.get(), 3);
            assert_eq!(v.as_ptr().addr() % 128, 0);
            assert_eq!(
                [v[0].value, v[1].value, v[2].value],
                [10_usize, 11_usize, 12_usize]
            );

            // Grow from non-empty forcing reallocation while preserving prefix & 128B alignment.
            v.try_resize_with(9, || {
                let c = calls.get();
                calls.set(c + 1);
                NonCloneTracked {
                    value: 100 + c,
                    drops: &drops,
                }
            })
            .unwrap();
            assert_eq!(v.len(), 9);
            assert_eq!(calls.get(), 9);
            assert_eq!(v.as_ptr().addr() % 128, 0);
            assert_eq!(v[0].value, 10);
            assert_eq!(v[2].value, 12);
            assert_eq!(v[3].value, 103);
            assert_eq!(v[8].value, 108);
            assert_eq!(drops.get(), 0);

            // Same-length resize is a no-op and never invokes `f`.
            let cap_before = v.capacity();
            v.try_resize_with(9, || {
                calls.set(calls.get() + 1);
                NonCloneTracked {
                    value: 999,
                    drops: &drops,
                }
            })
            .unwrap();
            assert_eq!(calls.get(), 9);
            assert_eq!(v.capacity(), cap_before);
            assert_eq!(drops.get(), 0);

            // Shrinking drops exact removed elements, retains capacity, and never invokes `f`.
            v.try_resize_with(4, || {
                calls.set(calls.get() + 1);
                NonCloneTracked {
                    value: 999,
                    drops: &drops,
                }
            })
            .unwrap();
            assert_eq!(calls.get(), 9);
            assert_eq!(v.len(), 4);
            assert_eq!(v.capacity(), cap_before);
            assert_eq!(v.as_ptr().addr() % 128, 0);
            assert_eq!(drops.get(), 5);
            assert_eq!(
                [v[0].value, v[1].value, v[2].value, v[3].value],
                [10, 11, 12, 103]
            );
        }
        // Remaining 4 elements dropped cleanly when `v` goes out of scope.
        assert_eq!(drops.get(), 9);

        // Over-aligned droppable ZST under 64B alignment.
        std::thread_local! {
            static RESIZE_ZST_DROPS: Cell<usize> = const { Cell::new(0) };
        }

        #[repr(align(64))]
        #[derive(Debug)]
        struct AlignedZst;

        impl Drop for AlignedZst {
            fn drop(&mut self) {
                RESIZE_ZST_DROPS.with(|d| d.set(d.get() + 1));
            }
        }

        assert_eq!(core::mem::size_of::<AlignedZst>(), 0);
        assert_eq!(core::mem::align_of::<AlignedZst>(), 64);
        RESIZE_ZST_DROPS.with(|d| d.set(0));
        let zst_calls = Cell::new(0);
        {
            let mut z = AlignedVec::<AlignedZst, 64>::new();
            z.try_resize_with(5, || {
                zst_calls.set(zst_calls.get() + 1);
                AlignedZst
            })
            .unwrap();
            assert_eq!(z.len(), 5);
            assert_eq!(z.capacity(), usize::MAX);
            assert_eq!(z.as_ptr().addr() % 64, 0);
            assert_eq!(zst_calls.get(), 5);
            assert_eq!(RESIZE_ZST_DROPS.with(Cell::get), 0);

            z.try_resize_with(2, || {
                zst_calls.set(zst_calls.get() + 1);
                AlignedZst
            })
            .unwrap();
            assert_eq!(z.len(), 2);
            assert_eq!(zst_calls.get(), 5);
            assert_eq!(RESIZE_ZST_DROPS.with(Cell::get), 3);
        }
        assert_eq!(RESIZE_ZST_DROPS.with(Cell::get), 5);
    }

    #[test]
    fn resize_with_unwind_and_overflow_preserve_initialized_prefix_with_zero_leaks() {
        use std::panic::{AssertUnwindSafe, catch_unwind};

        #[derive(Debug)]
        struct Tracked<'a> {
            id: usize,
            drops: &'a Cell<usize>,
        }

        impl Drop for Tracked<'_> {
            fn drop(&mut self) {
                self.drops.set(self.drops.get() + 1);
            }
        }

        let drops = Cell::new(0);
        {
            let mut v = AlignedVec::<Tracked<'_>, 64>::try_with_capacity(2).unwrap();
            v.try_push(Tracked {
                id: 0,
                drops: &drops,
            })
            .unwrap();
            v.try_push(Tracked {
                id: 1,
                drops: &drops,
            })
            .unwrap();

            // Overflow `usize::MAX` fails closed before invoking `f` and preserves prefix & buffer.
            let mut overflow_called = false;
            let (orig_ptr, orig_cap) = (v.as_ptr(), v.capacity());
            assert!(matches!(
                v.try_resize_with(usize::MAX, || {
                    overflow_called = true;
                    Tracked {
                        id: 99,
                        drops: &drops,
                    }
                }),
                Err(Error::AllocationFailed { align: 64, .. })
            ));
            assert!(!overflow_called);
            assert_eq!((v.as_ptr(), v.capacity()), (orig_ptr, orig_cap));
            assert_eq!(v.len(), 2);

            // Panic on the 4th generated element (k = 3, after appending ids 2, 3, 4).
            let mut step = 0_usize;
            let unwind_res = catch_unwind(AssertUnwindSafe(|| {
                v.try_resize_with(8, || {
                    let cur = step;
                    step += 1;
                    assert!(cur < 3, "simulated panic in resize_with closure at step 3");
                    Tracked {
                        id: 2 + cur,
                        drops: &drops,
                    }
                })
            }));
            assert!(unwind_res.is_err());
            assert_eq!(v.len(), 5);
            assert!(v.capacity() >= 8);
            assert_eq!(v.as_ptr().addr() % 64, 0);
            assert_eq!(
                [v[0].id, v[1].id, v[2].id, v[3].id, v[4].id],
                [0, 1, 2, 3, 4]
            );
            assert_eq!(drops.get(), 0);
        }
        // Exactly the 5 initialized elements (2 original + 3 appended before unwind) are dropped.
        assert_eq!(drops.get(), 5);

        // Invalid alignment rejects all lengths without calling `f`.
        let mut bad_align = AlignedVec::<f64, 4>::new();
        let mut bad_called = false;
        for target_len in [0, 2] {
            assert!(matches!(
                bad_align.try_resize_with(target_len, || {
                    bad_called = true;
                    1.0
                }),
                Err(Error::InvalidInput { .. })
            ));
        }
        assert!(!bad_called);
    }

    #[test]
    fn shrink_to_fit_handles_middle_zero_tight_zst_and_drop_elements() {
        #[derive(Debug)]
        struct BoxedItem<'a> {
            payload: String,
            drops: &'a Cell<usize>,
        }

        impl Drop for BoxedItem<'_> {
            fn drop(&mut self) {
                self.drops.set(self.drops.get() + 1);
            }
        }

        // Empty cold vector is a no-op preserving alignment.
        let mut empty = AlignedVec::<f64, 128>::new();
        empty.try_shrink_to_fit().unwrap();
        assert_eq!(empty.capacity(), 0);
        assert_eq!(empty.len(), 0);
        assert_eq!(empty.as_ptr().addr() % 128, 0);

        // Invalid alignment fails closed.
        let mut bad = AlignedVec::<f64, 3>::new();
        assert!(matches!(
            bad.try_shrink_to_fit(),
            Err(Error::InvalidInput { .. })
        ));

        // ZST vector keeps `usize::MAX` capacity and alignment untouched.
        std::thread_local! {
            static SHRINK_ZST_DROPS: Cell<usize> = const { Cell::new(0) };
        }

        #[repr(align(64))]
        #[derive(Debug)]
        struct ZstItem;

        impl Drop for ZstItem {
            fn drop(&mut self) {
                SHRINK_ZST_DROPS.with(|d| d.set(d.get() + 1));
            }
        }

        assert_eq!(core::mem::size_of::<ZstItem>(), 0);
        assert_eq!(core::mem::align_of::<ZstItem>(), 64);
        SHRINK_ZST_DROPS.with(|d| d.set(0));
        {
            let mut zv = AlignedVec::<ZstItem, 64>::new();
            zv.try_resize_with(3, || ZstItem).unwrap();
            zv.try_shrink_to_fit().unwrap();
            assert_eq!(zv.len(), 3);
            assert_eq!(zv.capacity(), usize::MAX);
            assert_eq!(zv.as_ptr().addr() % 64, 0);
            assert_eq!(SHRINK_ZST_DROPS.with(Cell::get), 0);
        }
        assert_eq!(SHRINK_ZST_DROPS.with(Cell::get), 3);

        // Non-Copy Drop elements: shrink to middle length, tight no-op, shrink to 0, then reuse.
        let drops = Cell::new(0);
        {
            let mut v = AlignedVec::<BoxedItem<'_>, 128>::try_with_capacity(16).unwrap();
            for i in 0..10_usize {
                v.try_push(BoxedItem {
                    payload: format!("elem-{i}"),
                    drops: &drops,
                })
                .unwrap();
            }
            v.truncate(4);
            assert_eq!(drops.get(), 6);
            assert_eq!(v.capacity(), 16);

            // Shrink to middle length (`4 < 16`) preserves elements and 128B alignment.
            v.try_shrink_to_fit().unwrap();
            assert_eq!(v.len(), 4);
            assert_eq!(v.capacity(), 4);
            assert_eq!(v.as_ptr().addr() % 128, 0);
            assert_eq!(drops.get(), 6);
            for (i, item) in v.iter().enumerate() {
                assert_eq!(item.payload, format!("elem-{i}"));
            }

            // Already-tight (`len == cap == 4`) is a no-op keeping pointer and capacity intact.
            let tight_ptr = v.as_ptr();
            v.try_shrink_to_fit().unwrap();
            assert_eq!(v.as_ptr(), tight_ptr);
            assert_eq!(v.capacity(), 4);
            assert_eq!(drops.get(), 6);

            // Clear and shrink to 0 deallocates buffer and restores 128B-aligned dangling pointer.
            v.clear();
            assert_eq!(drops.get(), 10);
            assert_eq!(v.capacity(), 4);
            v.try_shrink_to_fit().unwrap();
            assert_eq!(v.len(), 0);
            assert_eq!(v.capacity(), 0);
            assert_eq!(v.as_ptr().addr() % 128, 0);

            // Reuse after shrink-to-0 works cleanly.
            v.try_resize_with(2, || BoxedItem {
                payload: String::from("reused"),
                drops: &drops,
            })
            .unwrap();
            assert_eq!(v.len(), 2);
            assert!(v.capacity() >= 2);
            assert_eq!(v.as_ptr().addr() % 128, 0);
            assert_eq!(v[0].payload, "reused");
            assert_eq!(v[1].payload, "reused");
        }
        assert_eq!(drops.get(), 12);
    }
}
