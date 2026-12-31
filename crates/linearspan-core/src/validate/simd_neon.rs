//! Quarantined `aarch64` NEON (`ASIMD`) branchless integer-bit finiteness validation scans.
//!
//! Both `f64` (`MASK_HI` + 32-bit unsigned max) and `f32` (`0x7FFF_FFFF` + 32-bit unsigned
//! max) operate exclusively on integer bit representations via strict-provenance fixed-array
//! loads, avoiding floating-point `sNaN` exceptions and matching the scalar fallback on every
//! IEEE-754 bit pattern and earliest offending index.

#![allow(
    unsafe_code,
    reason = "Quarantined runtime-checked aarch64 NEON integer-bit finiteness validation scans with strict-provenance fixed-array chunk loads."
)]

use core::arch::aarch64::{
    uint32x4_t, uint64x2_t, vandq_u32, vandq_u64, vdupq_n_u32, vdupq_n_u64, vld1q_u32, vld1q_u64,
    vmaxq_u32, vmaxvq_u32, vreinterpretq_u32_u64,
};

use super::{
    BLOCK_F32, BLOCK_F64, find_non_finite_in_block_f32, find_non_finite_in_block_f64,
    is_finite_bits_f32, is_finite_bits_f64,
};

const F64_MASK_HI_U64: u64 = 0x7FFF_FFFF_0000_0000;
const F64_INF_HI32: u32 = 0x7FF0_0000;
const F32_ABS_MASK_U32: u32 = 0x7FFF_FFFF;
const F32_INF_U32: u32 = 0x7F80_0000;

#[inline]
#[must_use]
fn has_neon() -> bool {
    cfg!(target_feature = "neon")
        || (!cfg!(miri) && std::arch::is_aarch64_feature_detected!("neon"))
}

/// Bit-preserving unaligned 128-bit integer load of `2` contiguous `f64` values.
#[inline]
#[target_feature(enable = "neon")]
fn loadu_f64x2_neon(src: &[f64; 2]) -> uint64x2_t {
    let ptr = src.as_ptr().cast::<u64>();
    // SAFETY: `src` is a live shared reference to `[f64; 2]` (16 initialized bytes), so `ptr`
    // is non-null with valid shared provenance for 16 bytes; `vld1q_u64` performs an unaligned
    // integer bit load with no alignment or FP precondition, and `neon` is active.
    unsafe { vld1q_u64(ptr) }
}

/// Bit-preserving unaligned 128-bit integer load of `4` contiguous `f32` values.
#[inline]
#[target_feature(enable = "neon")]
fn loadu_f32x4_neon(src: &[f32; 4]) -> uint32x4_t {
    let ptr = src.as_ptr().cast::<u32>();
    // SAFETY: `src` is a live shared reference to `[f32; 4]` (16 initialized bytes), so `ptr`
    // is non-null with valid shared provenance for 16 bytes; `vld1q_u32` performs an unaligned
    // integer bit load with no alignment or FP precondition, and `neon` is active.
    unsafe { vld1q_u32(ptr) }
}

#[target_feature(enable = "neon")]
fn first_non_finite_neon_f64(values: &[f64]) -> Option<usize> {
    let mask_hi = vdupq_n_u64(F64_MASK_HI_U64);
    let zero = vdupq_n_u32(0);
    for (b_idx, block) in values.chunks(BLOCK_F64).enumerate() {
        let mut m0 = zero;
        let mut m1 = zero;
        let mut m2 = zero;
        let mut m3 = zero;
        let (chunks8, tail8) = block.as_chunks::<8>();
        for chunk in chunks8 {
            let ([c0, c1, c2, c3], _) = chunk.as_chunks::<2>() else {
                continue;
            };
            m0 = vmaxq_u32(
                m0,
                vreinterpretq_u32_u64(vandq_u64(loadu_f64x2_neon(c0), mask_hi)),
            );
            m1 = vmaxq_u32(
                m1,
                vreinterpretq_u32_u64(vandq_u64(loadu_f64x2_neon(c1), mask_hi)),
            );
            m2 = vmaxq_u32(
                m2,
                vreinterpretq_u32_u64(vandq_u64(loadu_f64x2_neon(c2), mask_hi)),
            );
            m3 = vmaxq_u32(
                m3,
                vreinterpretq_u32_u64(vandq_u64(loadu_f64x2_neon(c3), mask_hi)),
            );
        }
        let (chunks2, rem) = tail8.as_chunks::<2>();
        for lane in chunks2 {
            m0 = vmaxq_u32(
                m0,
                vreinterpretq_u32_u64(vandq_u64(loadu_f64x2_neon(lane), mask_hi)),
            );
        }
        let m = vmaxq_u32(vmaxq_u32(m0, m1), vmaxq_u32(m2, m3));
        if !(vmaxvq_u32(m) < F64_INF_HI32 && rem.iter().all(|&v| is_finite_bits_f64(v))) {
            return Some(find_non_finite_in_block_f64(block, b_idx * BLOCK_F64));
        }
    }
    None
}

#[target_feature(enable = "neon")]
fn first_non_finite_neon_f32(values: &[f32]) -> Option<usize> {
    let abs_mask = vdupq_n_u32(F32_ABS_MASK_U32);
    let zero = vdupq_n_u32(0);
    for (b_idx, block) in values.chunks(BLOCK_F32).enumerate() {
        let mut m0 = zero;
        let mut m1 = zero;
        let mut m2 = zero;
        let mut m3 = zero;
        let (chunks16, tail16) = block.as_chunks::<16>();
        for chunk in chunks16 {
            let ([c0, c1, c2, c3], _) = chunk.as_chunks::<4>() else {
                continue;
            };
            m0 = vmaxq_u32(m0, vandq_u32(loadu_f32x4_neon(c0), abs_mask));
            m1 = vmaxq_u32(m1, vandq_u32(loadu_f32x4_neon(c1), abs_mask));
            m2 = vmaxq_u32(m2, vandq_u32(loadu_f32x4_neon(c2), abs_mask));
            m3 = vmaxq_u32(m3, vandq_u32(loadu_f32x4_neon(c3), abs_mask));
        }
        let (chunks4, rem) = tail16.as_chunks::<4>();
        for lane in chunks4 {
            m0 = vmaxq_u32(m0, vandq_u32(loadu_f32x4_neon(lane), abs_mask));
        }
        let m = vmaxq_u32(vmaxq_u32(m0, m1), vmaxq_u32(m2, m3));
        if !(vmaxvq_u32(m) < F32_INF_U32 && rem.iter().all(|&v| is_finite_bits_f32(v))) {
            return Some(find_non_finite_in_block_f32(block, b_idx * BLOCK_F32));
        }
    }
    None
}

#[inline]
pub(super) fn try_first_non_finite_f64(values: &[f64]) -> Option<Option<usize>> {
    if !has_neon() {
        return None;
    }
    // SAFETY: `has_neon()` verified `neon` support; `values` is a live shared slice.
    Some(unsafe { first_non_finite_neon_f64(values) })
}

#[inline]
pub(super) fn try_first_non_finite_f32(values: &[f32]) -> Option<Option<usize>> {
    if !has_neon() {
        return None;
    }
    // SAFETY: `has_neon()` verified `neon` support; `values` is a live shared slice.
    Some(unsafe { first_non_finite_neon_f32(values) })
}

#[cfg(test)]
mod tests {
    use super::{first_non_finite_neon_f32, first_non_finite_neon_f64, has_neon};
    use crate::validate::{is_finite_bits_f32, is_finite_bits_f64};

    #[test]
    fn neon_kernels_match_scalar_oracle() {
        if !has_neon() {
            return;
        }
        let bad_f64 = [
            f64::from_bits(0x7FF0_0000_0000_0001),
            f64::from_bits(0xFFF0_0000_0000_0001),
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::NAN,
        ];
        let bad_f32 = [
            f32::from_bits(0x7F80_0001),
            f32::from_bits(0xFF80_0001),
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NAN,
        ];
        let mut lengths: Vec<usize> = (0..=36).collect();
        lengths.extend([63, 64, 65, 127, 128, 129, 255, 256, 257]);

        for &len in &lengths {
            let mut v64 = vec![1.0_f64; len];
            // SAFETY: `has_neon()` verified `neon` support above.
            assert_eq!(unsafe { first_non_finite_neon_f64(&v64) }, None);
            if len > 0 {
                for pos in (0..len.min(16)).chain(core::iter::once(len - 1)) {
                    v64[pos] = bad_f64[(pos + len) % bad_f64.len()];
                    let expected = v64.iter().position(|&x| !is_finite_bits_f64(x));
                    // SAFETY: `has_neon()` verified `neon` support above.
                    assert_eq!(unsafe { first_non_finite_neon_f64(&v64) }, expected);
                    v64[pos] = 1.0_f64;
                }
            }

            let mut v32 = vec![1.0_f32; len];
            // SAFETY: `has_neon()` verified `neon` support above.
            assert_eq!(unsafe { first_non_finite_neon_f32(&v32) }, None);
            if len > 0 {
                for pos in (0..len.min(16)).chain(core::iter::once(len - 1)) {
                    v32[pos] = bad_f32[(pos + len) % bad_f32.len()];
                    let expected = v32.iter().position(|&x| !is_finite_bits_f32(x));
                    // SAFETY: `has_neon()` verified `neon` support above.
                    assert_eq!(unsafe { first_non_finite_neon_f32(&v32) }, expected);
                    v32[pos] = 1.0_f32;
                }
            }
        }
    }
}
