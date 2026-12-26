//! Safe 64-byte aligned reusable bump [`Workspace`] and scoped [`WorkspaceFrame`] checkouts.

use core::fmt;

use super::aligned_vec::{AlignedVec, CacheLine64, WorkspaceScalar, slice_blocks_as_mut};
use super::tls::MAX_TLS_WORKSPACE_BYTES;
use crate::error::{Error, Result};

const CACHE_LINE_BYTES: usize = core::mem::size_of::<CacheLine64>();
const MAX_TLS_BLOCKS: usize = MAX_TLS_WORKSPACE_BYTES / CACHE_LINE_BYTES;

#[inline]
fn blocks_for_bytes(bytes: usize) -> Result<usize> {
    if bytes == 0 {
        return Ok(0);
    }
    let rounded = bytes
        .checked_add(CACHE_LINE_BYTES - 1)
        .ok_or(Error::AllocationFailed {
            bytes: usize::MAX,
            align: CACHE_LINE_BYTES,
        })?;
    let blocks = rounded / CACHE_LINE_BYTES;
    // Validate up front that `blocks * 64` fits within `isize::MAX` for `std::alloc::Layout`.
    let total_bytes = blocks.saturating_mul(CACHE_LINE_BYTES);
    if total_bytes > isize::MAX as usize {
        return Err(Error::AllocationFailed {
            bytes: total_bytes,
            align: CACHE_LINE_BYTES,
        });
    }
    Ok(blocks)
}

#[inline]
fn blocks_for_elements<T: WorkspaceScalar>(len: usize) -> Result<usize> {
    let raw_bytes = len
        .checked_mul(core::mem::size_of::<T>())
        .ok_or(Error::AllocationFailed {
            bytes: usize::MAX,
            align: CACHE_LINE_BYTES,
        })?;
    blocks_for_bytes(raw_bytes)
}

/// Reusable 64-byte aligned linear bump scratch arena for zero-allocation numerical hot loops.
///
/// `Workspace` owns a single contiguous 64-byte aligned backing buffer that grows on demand to its
/// high-water mark during warm-up and performs strictly `0` heap allocations on subsequent calls.
///
/// Typed mutable slices (`f64`, `f32`, `i64`, `i32`, `usize`, `u64`, `u32`, `u16`, `u8`) are
/// checked out through scoped [`WorkspaceFrame`] borrows using safe non-overlapping splits
/// (`split_at_mut_checked`) and lexical [`WorkspaceFrame::reborrow`] scopes, making aliasing
/// statically impossible.
pub struct Workspace {
    blocks: AlignedVec<CacheLine64, CACHE_LINE_BYTES>,
}

impl Workspace {
    /// Creates an empty `Workspace` with zero capacity and zero heap allocations.
    #[inline]
    #[must_use]
    pub const fn new() -> Self {
        Self {
            blocks: AlignedVec::new(),
        }
    }

    /// Creates a `Workspace` pre-allocated to hold at least `bytes` bytes (rounded up to a 64-byte
    /// cache-line multiple; `0` bytes performs zero heap allocations).
    ///
    /// # Errors
    ///
    /// Returns [`Error::AllocationFailed`] if `bytes` overflows `isize::MAX` when rounded to 64
    /// bytes or if the system allocator fails.
    pub fn with_capacity_bytes(bytes: usize) -> Result<Self> {
        let num_blocks = blocks_for_bytes(bytes)?;
        let blocks = AlignedVec::try_zeroed(num_blocks)?;
        Ok(Self { blocks })
    }

    /// Computes the exact 64-byte aligned byte budget consumed when checking out `len` elements of
    /// `T` from a [`WorkspaceFrame`].
    ///
    /// Callers checking out multiple disjoint slices in one frame can sum [`Self::bytes_for`]
    /// budgets and pass the total to [`Self::preallocate`] or [`Self::try_scope`].
    ///
    /// # Errors
    ///
    /// Returns [`Error::AllocationFailed`] if `len * size_of::<T>()` rounded up to 64 bytes
    /// overflows `isize::MAX`.
    #[inline]
    pub fn bytes_for<T: WorkspaceScalar>(len: usize) -> Result<usize> {
        let blocks = blocks_for_elements::<T>(len)?;
        Ok(blocks * CACHE_LINE_BYTES)
    }

    /// Ensures the workspace holds at least `bytes` bytes of 64-byte aligned capacity.
    ///
    /// If `self.capacity_bytes() >= bytes`, this method returns immediately in $O(1)$ with strictly
    /// `0` heap allocations.
    ///
    /// # Errors
    ///
    /// Returns [`Error::AllocationFailed`] if `bytes` overflows or heap allocation fails.
    pub fn preallocate(&mut self, bytes: usize) -> Result<()> {
        let needed_blocks = blocks_for_bytes(bytes)?;
        if needed_blocks <= self.blocks.len() {
            return Ok(());
        }
        if needed_blocks <= MAX_TLS_BLOCKS && self.blocks.len() > MAX_TLS_BLOCKS / 2 {
            self.blocks = AlignedVec::try_zeroed(MAX_TLS_BLOCKS)?;
            return Ok(());
        }
        self.blocks.try_grow_zeroed(needed_blocks)
    }

    /// Resets the workspace between outer computation batches while retaining the full 64-byte
    /// aligned backing capacity (`0` heap allocations or deallocations).
    ///
    /// Taking `&mut self` also serves as a compile-time borrow-checker barrier confirming that no
    /// [`WorkspaceFrame`] or checked-out slice remains live across the reset boundary.
    #[inline]
    #[allow(
        clippy::unused_self,
        reason = "Exclusive `&mut self` acts as a compile-time borrow barrier proving all scoped frames have ended."
    )]
    pub fn reset(&mut self) {
        // All scoped `WorkspaceFrame` borrows have ended by virtue of `&mut self`; full
        // `self.blocks` capacity remains intact for the next `scope()` / `try_scope()` checkout.
    }

    /// Returns the total 64-byte aligned capacity currently owned by this workspace, in bytes.
    #[inline]
    #[must_use]
    pub const fn capacity_bytes(&self) -> usize {
        self.blocks.len() * CACHE_LINE_BYTES
    }

    /// Opens a scoped bump frame over the workspace's currently allocated capacity (`0` heap
    /// allocations).
    #[inline]
    #[must_use]
    pub fn scope(&mut self) -> WorkspaceFrame<'_> {
        WorkspaceFrame {
            blocks: self.blocks.as_mut_slice(),
        }
    }

    /// Ensures at least `min_bytes` of capacity (growing once if needed, `0` allocations when
    /// warmed) and opens a scoped bump frame over the workspace's full capacity.
    ///
    /// # Errors
    ///
    /// Returns [`Error::AllocationFailed`] if growing capacity to `min_bytes` fails.
    #[inline]
    pub fn try_scope(&mut self, min_bytes: usize) -> Result<WorkspaceFrame<'_>> {
        self.preallocate(min_bytes)?;
        Ok(self.scope())
    }

    /// Ensures capacity for at least `len` elements of `T`, checks out a 64-byte aligned
    /// `&mut [T]` slice, and returns the remaining workspace capacity as a [`WorkspaceFrame`] for
    /// further sibling or nested allocations.
    ///
    /// Elements contain arbitrary initialized values from prior scratch use; use
    /// [`Self::try_alloc_zeroed`] when zero initialization (`0.0` / `0`) is required.
    ///
    /// # Errors
    ///
    /// Returns [`Error::AllocationFailed`] if capacity growth fails.
    #[inline]
    pub fn try_alloc<T: WorkspaceScalar>(
        &mut self,
        len: usize,
    ) -> Result<(&mut [T], WorkspaceFrame<'_>)> {
        let needed_bytes = Self::bytes_for::<T>(len)?;
        self.try_scope(needed_bytes)?.try_alloc::<T>(len)
    }

    /// Ensures capacity for at least `len` elements of `T`, checks out a zero-initialized 64-byte
    /// aligned `&mut [T]` slice, and returns the remaining workspace capacity as a
    /// [`WorkspaceFrame`].
    ///
    /// # Errors
    ///
    /// Returns [`Error::AllocationFailed`] if capacity growth fails.
    #[inline]
    pub fn try_alloc_zeroed<T: WorkspaceScalar>(
        &mut self,
        len: usize,
    ) -> Result<(&mut [T], WorkspaceFrame<'_>)> {
        let needed_bytes = Self::bytes_for::<T>(len)?;
        self.try_scope(needed_bytes)?.try_alloc_zeroed::<T>(len)
    }
}

impl Default for Workspace {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl fmt::Debug for Workspace {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Workspace")
            .field("capacity_bytes", &self.capacity_bytes())
            .finish()
    }
}

/// Scoped bump-allocation frame over a 64-byte aligned region of a [`Workspace`].
///
/// Each [`Self::try_alloc`] / [`Self::try_alloc_zeroed`] call splits off a 64-byte aligned
/// `&'a mut [T]` slice and returns the non-overlapping remainder frame. Passing
/// [`Self::reborrow`] into nested helper functions or inner loop iterations creates a child frame
/// whose bump cursor automatically rewinds as soon as the child scope ends.
pub struct WorkspaceFrame<'a> {
    blocks: &'a mut [CacheLine64],
}

impl<'a> WorkspaceFrame<'a> {
    /// Returns the remaining 64-byte aligned capacity available in this frame, in bytes.
    #[inline]
    #[must_use]
    pub const fn remaining_bytes(&self) -> usize {
        self.blocks.len() * CACHE_LINE_BYTES
    }

    /// Reborrows this frame for a nested lexical scope or inner loop body.
    ///
    /// Allocations made through the returned child frame never alias outer slices and are
    /// reclaimed automatically at zero runtime cost when the child frame goes out of scope.
    #[inline]
    #[must_use]
    pub fn reborrow(&mut self) -> WorkspaceFrame<'_> {
        WorkspaceFrame {
            blocks: self.blocks,
        }
    }

    /// Split a frame into disjoint aligned frames. The first frame has
    /// `bytes` bytes of capacity rounded up to a whole cache line. Blocked
    /// LU for StatOxide uses one frame per independent triangular solve
    /// and Schur update.
    ///
    /// # Errors
    ///
    /// Returns [`Error::AllocationFailed`] if `bytes` overflows when rounded
    /// up, or exceeds [`Self::remaining_bytes`].
    #[inline]
    pub fn try_split_bytes(self, bytes: usize) -> Result<(Self, Self)> {
        let count = blocks_for_bytes(bytes)?;
        let (head, tail) =
            self.blocks
                .split_at_mut_checked(count)
                .ok_or(Error::AllocationFailed {
                    bytes: count * CACHE_LINE_BYTES,
                    align: CACHE_LINE_BYTES,
                })?;
        Ok((Self { blocks: head }, Self { blocks: tail }))
    }

    /// Splits off a 64-byte aligned mutable slice of `len` elements of `T` and returns
    /// `(slice, remaining_frame)`.
    ///
    /// Performs strictly `0` heap allocations.
    ///
    /// # Errors
    ///
    /// Returns [`Error::AllocationFailed`] if `len * size_of::<T>()` exceeds
    /// [`Self::remaining_bytes`].
    #[inline]
    pub fn try_alloc<T: WorkspaceScalar>(self, len: usize) -> Result<(&'a mut [T], Self)> {
        let needed_blocks = blocks_for_elements::<T>(len)?;
        let needed_bytes = needed_blocks * CACHE_LINE_BYTES;
        let (head, tail) =
            self.blocks
                .split_at_mut_checked(needed_blocks)
                .ok_or(Error::AllocationFailed {
                    bytes: needed_bytes,
                    align: CACHE_LINE_BYTES,
                })?;
        let slice = slice_blocks_as_mut::<T>(head, len)?;
        Ok((slice, Self { blocks: tail }))
    }

    /// Splits off a zero-initialized (`0.0` / `0`) 64-byte aligned mutable slice of `len`
    /// elements of `T` and returns `(slice, remaining_frame)`.
    ///
    /// Performs strictly `0` heap allocations.
    ///
    /// # Errors
    ///
    /// Returns [`Error::AllocationFailed`] if `len * size_of::<T>()` exceeds
    /// [`Self::remaining_bytes`].
    #[inline]
    pub fn try_alloc_zeroed<T: WorkspaceScalar>(self, len: usize) -> Result<(&'a mut [T], Self)> {
        let (slice, rest) = self.try_alloc::<T>(len)?;
        slice.fill(T::ZERO);
        Ok((slice, rest))
    }
}

impl fmt::Debug for WorkspaceFrame<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("WorkspaceFrame")
            .field("remaining_bytes", &self.remaining_bytes())
            .finish()
    }
}

#[cfg(test)]
mod tests {
    use super::{Workspace, WorkspaceFrame};
    use crate::Error;

    fn nested_accumulate(
        acc: &mut [f64],
        indices: &[usize],
        mut frame: WorkspaceFrame<'_>,
    ) -> crate::Result<()> {
        let (tmp_f32, rest) = frame.reborrow().try_alloc_zeroed::<f32>(acc.len())?;
        let (flags_u32, _) = rest.try_alloc_zeroed::<u32>(indices.len())?;
        if ((tmp_f32.as_ptr() as usize) & 63 != 0) || ((flags_u32.as_ptr() as usize) & 63 != 0) {
            return Err(Error::InvalidInput {
                detail: String::from("unaligned workspace slice"),
            });
        }
        for (k, &idx) in indices.iter().enumerate() {
            flags_u32[k] = 1;
            tmp_f32[idx] += (k as f32 + 1.0) * flags_u32[k] as f32;
        }
        for (dst, &src) in acc.iter_mut().zip(tmp_f32.iter()) {
            *dst += f64::from(src);
        }
        Ok(())
    }

    #[test]
    fn workspace_mixed_types_alignment_and_nested_reborrow() {
        let empty = Workspace::new();
        assert_eq!(empty.capacity_bytes(), 0);

        let budget = Workspace::bytes_for::<f64>(13).unwrap()
            + Workspace::bytes_for::<usize>(5).unwrap()
            + Workspace::bytes_for::<f32>(13).unwrap()
            + Workspace::bytes_for::<u32>(5).unwrap();

        let mut ws = Workspace::with_capacity_bytes(budget).unwrap();
        assert_eq!(ws.capacity_bytes(), budget);
        assert_eq!(ws.capacity_bytes() % 64, 0);

        for iter in 0..4 {
            ws.reset();
            let frame = ws.scope();
            let (acc, frame) = frame.try_alloc_zeroed::<f64>(13).unwrap();
            let (idx, mut frame) = frame.try_alloc::<usize>(5).unwrap();
            assert_eq!(acc.as_ptr() as usize % 64, 0);
            assert_eq!(idx.as_ptr() as usize % 64, 0);
            for (i, slot) in idx.iter_mut().enumerate() {
                *slot = i * 2;
            }

            // Reborrow repeatedly in an inner loop without advancing `frame`'s bump cursor.
            let rem_before = frame.remaining_bytes();
            for _ in 0..3 {
                nested_accumulate(acc, idx, frame.reborrow()).unwrap();
                assert_eq!(frame.remaining_bytes(), rem_before);
            }
            assert_eq!(acc[0], 3.0);
            assert_eq!(acc[8], 15.0);
            assert_eq!(acc[1], 0.0);
            if iter == 1 {
                // Reinterpret the exact same underlying bytes across types on the next iteration.
                acc.fill(f64::NAN);
            }
        }
        assert_eq!(ws.capacity_bytes(), budget);
    }

    #[test]
    fn reuse_floating_storage_for_signed_minor_digits() {
        let bytes = Workspace::bytes_for::<i64>(17).unwrap();
        let mut ws = Workspace::with_capacity_bytes(bytes).unwrap();
        ws.scope().try_alloc::<f64>(17).unwrap().0.fill(f64::NAN);
        let (digits, rest) = ws.scope().try_alloc_zeroed::<i64>(17).unwrap();
        assert_eq!(digits.as_ptr() as usize % 64, 0);
        assert_eq!(digits, &[0; 17]);
        assert_eq!(rest.remaining_bytes(), 0);
        digits[0] = i64::MIN;
        digits[16] = i64::MAX;
        let (values, _) = ws.scope().try_alloc::<f64>(17).unwrap();
        assert_eq!(values[0].to_bits(), i64::MIN as u64);
        assert_eq!(values[16].to_bits(), i64::MAX as u64);
    }

    #[test]
    fn workspace_zero_len_growth_and_exhaustion_errors() {
        let mut ws = Workspace::with_capacity_bytes(0).unwrap();
        assert_eq!(ws.capacity_bytes(), 0);

        // Zero-length slice checkouts succeed with 64B alignment and zero heap allocations.
        {
            let (z, rest) = ws.scope().try_alloc::<f64>(0).unwrap();
            assert!(z.is_empty());
            assert_eq!(z.as_ptr() as usize % 64, 0);
            assert_eq!(rest.remaining_bytes(), 0);
        }
        assert_eq!(ws.capacity_bytes(), 0);

        // Direct `try_alloc` grows cold workspace and leaves capacity reusable.
        {
            let (buf, rest) = ws.try_alloc_zeroed::<f64>(10).unwrap();
            assert_eq!(buf.len(), 10);
            assert_eq!(buf.as_ptr() as usize % 64, 0);
            assert_eq!(rest.remaining_bytes(), 0);
            // Exhausted frame fails closed without panicking.
            assert!(matches!(
                rest.try_alloc::<u32>(1),
                Err(Error::AllocationFailed { align: 64, .. })
            ));
        }
        assert_eq!(ws.capacity_bytes(), 128);

        // Preallocating larger capacity grows cleanly and handles overflow errors.
        ws.preallocate(500).unwrap();
        assert!(ws.capacity_bytes() >= 512);
        assert!(matches!(
            Workspace::with_capacity_bytes(usize::MAX),
            Err(Error::AllocationFailed { align: 64, .. })
        ));
        assert!(matches!(
            Workspace::bytes_for::<f64>(usize::MAX),
            Err(Error::AllocationFailed { align: 64, .. })
        ));
    }

    #[test]
    fn split_frames_remain_disjoint_aligned_and_checked() {
        let mut workspace = Workspace::with_capacity_bytes(192).unwrap();
        let (empty, rest) = workspace.scope().try_split_bytes(0).unwrap();
        assert_eq!(empty.remaining_bytes(), 0);
        let (left, right) = rest.try_split_bytes(65).unwrap();
        assert_eq!(left.remaining_bytes(), 128);
        assert_eq!(right.remaining_bytes(), 64);
        let (x, _) = left.try_alloc::<f64>(16).unwrap();
        let (y, _) = right.try_alloc::<f64>(8).unwrap();
        x.fill(2.0);
        y.fill(3.0);
        assert_eq!(x.as_ptr() as usize % 64, 0);
        assert_eq!(y.as_ptr() as usize % 64, 0);
        assert_eq!(x, &[2.0; 16]);
        assert_eq!(y, &[3.0; 8]);
        for bytes in [193, usize::MAX] {
            assert!(matches!(
                workspace.scope().try_split_bytes(bytes),
                Err(Error::AllocationFailed { .. })
            ));
        }
    }

    #[test]
    fn workspace_extended_scalars_rounding_zero_len_and_overflow() {
        // Exact 64-byte cache-line rounding boundaries for u8, u16, i32, u64.
        assert_eq!(Workspace::bytes_for::<u8>(0).unwrap(), 0);
        assert_eq!(Workspace::bytes_for::<u8>(1).unwrap(), 64);
        assert_eq!(Workspace::bytes_for::<u8>(64).unwrap(), 64);
        assert_eq!(Workspace::bytes_for::<u8>(65).unwrap(), 128);

        assert_eq!(Workspace::bytes_for::<u16>(0).unwrap(), 0);
        assert_eq!(Workspace::bytes_for::<u16>(1).unwrap(), 64);
        assert_eq!(Workspace::bytes_for::<u16>(32).unwrap(), 64);
        assert_eq!(Workspace::bytes_for::<u16>(33).unwrap(), 128);

        assert_eq!(Workspace::bytes_for::<i32>(0).unwrap(), 0);
        assert_eq!(Workspace::bytes_for::<i32>(1).unwrap(), 64);
        assert_eq!(Workspace::bytes_for::<i32>(16).unwrap(), 64);
        assert_eq!(Workspace::bytes_for::<i32>(17).unwrap(), 128);

        assert_eq!(Workspace::bytes_for::<u64>(0).unwrap(), 0);
        assert_eq!(Workspace::bytes_for::<u64>(1).unwrap(), 64);
        assert_eq!(Workspace::bytes_for::<u64>(8).unwrap(), 64);
        assert_eq!(Workspace::bytes_for::<u64>(9).unwrap(), 128);

        // Overflow and > isize::MAX rounding boundaries fail closed with AllocationFailed.
        for bad_u8 in [usize::MAX, isize::MAX as usize, (isize::MAX as usize) - 62] {
            assert!(matches!(
                Workspace::bytes_for::<u8>(bad_u8),
                Err(Error::AllocationFailed { align: 64, .. })
            ));
        }
        for bad_u16 in [usize::MAX, (isize::MAX as usize) / 2 + 1] {
            assert!(matches!(
                Workspace::bytes_for::<u16>(bad_u16),
                Err(Error::AllocationFailed { align: 64, .. })
            ));
        }
        for bad_i32 in [usize::MAX, (isize::MAX as usize) / 4 + 1] {
            assert!(matches!(
                Workspace::bytes_for::<i32>(bad_i32),
                Err(Error::AllocationFailed { align: 64, .. })
            ));
        }
        for bad_u64 in [usize::MAX, (isize::MAX as usize) / 8 + 1] {
            assert!(matches!(
                Workspace::bytes_for::<u64>(bad_u64),
                Err(Error::AllocationFailed { align: 64, .. })
            ));
        }

        // Zero-length checkouts on a cold workspace perform zero allocations and stay 64B aligned.
        let mut ws = Workspace::new();
        {
            let frame = ws.scope();
            let (z_u8, frame) = frame.try_alloc_zeroed::<u8>(0).unwrap();
            let (z_u16, frame) = frame.try_alloc::<u16>(0).unwrap();
            let (z_i32, frame) = frame.try_alloc_zeroed::<i32>(0).unwrap();
            let (z_u64, rest) = frame.try_alloc::<u64>(0).unwrap();
            assert!(z_u8.is_empty() && z_u8.as_ptr().addr() % 64 == 0);
            assert!(z_u16.is_empty() && z_u16.as_ptr().addr() % 64 == 0);
            assert!(z_i32.is_empty() && z_i32.as_ptr().addr() % 64 == 0);
            assert!(z_u64.is_empty() && z_u64.as_ptr().addr() % 64 == 0);
            assert_eq!(rest.remaining_bytes(), 0);
        }
        assert_eq!(ws.capacity_bytes(), 0);
    }

    #[test]
    fn workspace_mixed_u8_u16_i32_u64_f64_alignment_disjointness_and_reborrow() {
        let outer_budget = Workspace::bytes_for::<u8>(65).unwrap()
            + Workspace::bytes_for::<u16>(33).unwrap()
            + Workspace::bytes_for::<i32>(17).unwrap()
            + Workspace::bytes_for::<u64>(9).unwrap()
            + Workspace::bytes_for::<f64>(13).unwrap();
        let inner_budget = Workspace::bytes_for::<u64>(5).unwrap()
            + Workspace::bytes_for::<i32>(19).unwrap()
            + Workspace::bytes_for::<u16>(3).unwrap()
            + Workspace::bytes_for::<u8>(7).unwrap();
        let total_budget = outer_budget + inner_budget;

        let mut ws = Workspace::with_capacity_bytes(total_budget).unwrap();
        assert_eq!(ws.capacity_bytes(), total_budget);

        // Pass 1: dirty every byte with non-zero bits across the full arena.
        {
            let (dirty, rest) = ws.scope().try_alloc::<u8>(total_budget).unwrap();
            assert_eq!(rest.remaining_bytes(), 0);
            dirty.fill(0xA5);
        }

        // Pass 2: mixed-type bump allocations with odd/boundary counts and nested reborrows.
        {
            let frame = ws.scope();
            let (flags, frame) = frame.try_alloc_zeroed::<u8>(65).unwrap();
            let (bins, frame) = frame.try_alloc_zeroed::<u16>(33).unwrap();
            let (signed, frame) = frame.try_alloc_zeroed::<i32>(17).unwrap();
            let (keys, frame) = frame.try_alloc_zeroed::<u64>(9).unwrap();
            let (vals, mut frame) = frame.try_alloc_zeroed::<f64>(13).unwrap();

            assert_eq!(flags.as_ptr().addr() % 64, 0);
            assert_eq!(bins.as_ptr().addr() % 64, 0);
            assert_eq!(signed.as_ptr().addr() % 64, 0);
            assert_eq!(keys.as_ptr().addr() % 64, 0);
            assert_eq!(vals.as_ptr().addr() % 64, 0);

            assert!(flags.iter().all(|&x| x == 0));
            assert!(bins.iter().all(|&x| x == 0));
            assert!(signed.iter().all(|&x| x == 0));
            assert!(keys.iter().all(|&x| x == 0));
            assert!(vals.iter().all(|&x| x == 0.0));

            for (i, slot) in flags.iter_mut().enumerate() {
                *slot = (i as u8).wrapping_mul(3).wrapping_add(1);
            }
            for (i, slot) in bins.iter_mut().enumerate() {
                *slot = 0x1000_u16 + (i as u16) * 17;
            }
            for (i, slot) in signed.iter_mut().enumerate() {
                *slot = if i % 2 == 0 {
                    i32::MIN + i as i32
                } else {
                    i32::MAX - i as i32
                };
            }
            for (i, slot) in keys.iter_mut().enumerate() {
                *slot = 0xDEAD_BEEF_0000_0000_u64 | (i as u64);
            }
            for (i, slot) in vals.iter_mut().enumerate() {
                *slot = -1.25 * (i as f64) + 0.5;
            }

            assert_eq!(frame.remaining_bytes(), inner_budget);
            for round in 0..3_u64 {
                let child = frame.reborrow();
                let (c_u64, child) = child.try_alloc::<u64>(5).unwrap();
                let (c_i32, child) = child.try_alloc_zeroed::<i32>(19).unwrap();
                let (c_u16, child) = child.try_alloc::<u16>(3).unwrap();
                let (c_u8, rest) = child.try_alloc_zeroed::<u8>(7).unwrap();

                assert_eq!(c_u64.as_ptr().addr() % 64, 0);
                assert_eq!(c_i32.as_ptr().addr() % 64, 0);
                assert_eq!(c_u16.as_ptr().addr() % 64, 0);
                assert_eq!(c_u8.as_ptr().addr() % 64, 0);
                assert_eq!(rest.remaining_bytes(), 0);
                assert!(matches!(
                    rest.try_alloc::<u8>(1),
                    Err(Error::AllocationFailed { align: 64, .. })
                ));

                c_u64.fill(round ^ 0xFFFF_0000_FFFF_0000);
                c_i32[18] = -(round as i32) - 1;
                c_u16.fill(u16::MAX);
                c_u8[6] = 0xFE;
                assert_eq!(frame.remaining_bytes(), inner_budget);
            }

            // Verify outer slices were never clobbered by each other or by child reborrows.
            assert_eq!(flags[0], 1);
            assert_eq!(flags[64], (64_u8).wrapping_mul(3).wrapping_add(1));
            assert_eq!(bins[0], 0x1000);
            assert_eq!(bins[32], 0x1000 + 32 * 17);
            assert_eq!(signed[0], i32::MIN);
            assert_eq!(signed[1], i32::MAX - 1);
            assert_eq!(signed[16], i32::MIN + 16);
            assert_eq!(keys[0], 0xDEAD_BEEF_0000_0000);
            assert_eq!(keys[8], 0xDEAD_BEEF_0000_0008);
            assert_eq!(vals[0], 0.5);
            assert_eq!(vals[12], -14.5);
        }

        // Pass 3: reinterpret exact same underlying bytes across all four new scalar types.
        {
            let (raw_u64, _) = ws.scope().try_alloc::<u64>(2).unwrap();
            raw_u64[0] = 0x0102_0304_0506_0708_u64;
            raw_u64[1] = u64::MAX;
        }
        {
            let (as_u8, _) = ws.scope().try_alloc::<u8>(16).unwrap();
            assert_eq!(as_u8[..8], 0x0102_0304_0506_0708_u64.to_ne_bytes());
            assert_eq!(&as_u8[8..16], &[0xFF; 8]);
        }
        {
            let (as_u16, _) = ws.scope().try_alloc::<u16>(8).unwrap();
            assert_eq!(&as_u16[4..8], &[u16::MAX; 4]);
        }
        {
            let (as_i32, _) = ws.scope().try_alloc::<i32>(4).unwrap();
            assert_eq!(&as_i32[2..4], &[-1_i32; 2]);
        }
        {
            let (zero_i32, _) = ws.scope().try_alloc_zeroed::<i32>(4).unwrap();
            assert_eq!(zero_i32, &[0_i32; 4]);
        }
    }
}
