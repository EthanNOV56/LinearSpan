//! Quarantined `x86_64` AVX-512 (`avx512f + avx512dq + avx512vl + avx2`) and AVX2
//! (`avx2`) branchless integer-bit finiteness validation scans with a 1-byte `AtomicU8`
//! CPUID capability cache.
//!
//! Both `f64` (`MASK_HI` + 32-bit unsigned max) and `f32` (`0x7FFF_FFFF` + 32-bit unsigned
//! max) operate exclusively on integer bit representations via strict-provenance fixed-array
//! loads, avoiding floating-point `sNaN` exceptions and matching the scalar fallback on every
//! IEEE-754 bit pattern and earliest offending index.

#![allow(
    unsafe_code,
    reason = "Quarantined runtime-checked x86_64 AVX-512 and AVX2 integer-bit finiteness validation scans with 1-byte AtomicU8 CPUID cache and strict-provenance fixed-array chunk loads."
)]

use std::arch::x86_64::{
    __m256i, __m512i, _mm256_and_si256, _mm256_castsi256_ps, _mm256_cmpeq_epi32,
    _mm256_loadu_si256, _mm256_max_epu32, _mm256_min_epu32, _mm256_movemask_ps, _mm256_set1_epi32,
    _mm256_set1_epi64x, _mm256_setzero_si256, _mm512_and_si512, _mm512_castsi512_si256,
    _mm512_extracti64x4_epi64, _mm512_loadu_si512, _mm512_max_epu32, _mm512_set1_epi32,
    _mm512_set1_epi64, _mm512_setzero_si512,
};
use std::sync::atomic::{AtomicU8, Ordering};

use super::{
    BLOCK_F32, BLOCK_F64, find_non_finite_in_block_f32, find_non_finite_in_block_f64,
    is_finite_bits_f32, is_finite_bits_f64,
};

const F64_MASK_HI_I64: i64 = 0x7FFF_FFFF_0000_0000_u64 as i64;
const F64_INF_HI32: u32 = 0x7FF0_0000;
const F32_ABS_MASK_I32: i32 = 0x7FFF_FFFF_u32 as i32;
const F32_INF_U32: u32 = 0x7F80_0000;

/// Portable 1 KiB (`16` cache lines = `4` iterations of `4x ZMM`) AVX-512 crossover.
const ZMM_VALIDATE_F64_MIN: usize = 128;
const ZMM_VALIDATE_F32_MIN: usize = 256;

/// Portable 16 KiB (`4` VM pages) AVX-512 crossover for Intel `family 6, model 0x55` CPUs
/// where medium slices stay on 256-bit AVX2 YMM to avoid upper-ZMM frequency transitions.
const ZMM_HEAVY_F64_MIN: usize = 2048;
const ZMM_HEAVY_F32_MIN: usize = 4096;

const CAPS_NONE: u8 = 1;
const CAPS_AVX2: u8 = 2;
const CAPS_AVX512: u8 = 3;
const CAPS_AVX512_HEAVY_0X55: u8 = 4;

static X86_VALIDATE_CAPS: AtomicU8 = AtomicU8::new(0);

#[cold]
#[inline(never)]
fn init_x86_caps() -> u8 {
    let has_avx2 = std::arch::is_x86_feature_detected!("avx2");
    let has_avx512 = has_avx2
        && std::arch::is_x86_feature_detected!("avx512f")
        && std::arch::is_x86_feature_detected!("avx512dq")
        && std::arch::is_x86_feature_detected!("avx512vl");
    let caps = if !has_avx2 {
        CAPS_NONE
    } else if !has_avx512 {
        CAPS_AVX2
    } else if cfg!(any(miri, target_env = "sgx")) {
        CAPS_AVX512
    } else {
        #[allow(unused_unsafe, reason = "__cpuid is unsafe on MSRV 1.89")]
        // SAFETY: x86_64 supports CPUID and Miri/SGX are excluded above; register-only query.
        let leaf = |id| unsafe { std::arch::x86_64::__cpuid(id) };
        let vendor = leaf(0);
        let heavy = if vendor.eax < 1
            || [vendor.ebx, vendor.edx, vendor.ecx].map(u32::to_le_bytes)
                != [*b"Genu", *b"ineI", *b"ntel"]
        {
            false
        } else {
            let sig = leaf(1).eax;
            let base_family = (sig >> 8) & 0x0F;
            let ext_family = (sig >> 20) & 0xFF;
            let base_model = (sig >> 4) & 0x0F;
            let ext_model = (sig >> 16) & 0x0F;
            let family = if base_family == 0x0F {
                base_family + ext_family
            } else {
                base_family
            };
            let model = if base_family == 6 || base_family == 0x0F {
                (ext_model << 4) | base_model
            } else {
                base_model
            };
            family == 6 && model == 0x55
        };
        if heavy {
            CAPS_AVX512_HEAVY_0X55
        } else {
            CAPS_AVX512
        }
    };
    X86_VALIDATE_CAPS.store(caps, Ordering::Relaxed);
    caps
}

#[inline(always)]
fn x86_caps() -> u8 {
    let caps = X86_VALIDATE_CAPS.load(Ordering::Relaxed);
    if caps != 0 { caps } else { init_x86_caps() }
}

/// Bit-preserving unaligned 512-bit integer load of `8` contiguous `f64` values.
#[inline]
#[target_feature(enable = "avx512f")]
fn loadu_f64x8_zmm(src: &[f64; 8]) -> __m512i {
    let ptr = src.as_ptr().cast::<__m512i>();
    // SAFETY: `src` is a live shared reference to `[f64; 8]` (64 initialized bytes), so `ptr`
    // is non-null with valid shared provenance for 64 bytes; `_mm512_loadu_si512` performs an
    // unaligned integer bit load with no alignment or FP precondition, and `avx512f` is active.
    unsafe { _mm512_loadu_si512(ptr) }
}

/// Bit-preserving unaligned 512-bit integer load of `16` contiguous `f32` values.
#[inline]
#[target_feature(enable = "avx512f")]
fn loadu_f32x16_zmm(src: &[f32; 16]) -> __m512i {
    let ptr = src.as_ptr().cast::<__m512i>();
    // SAFETY: `src` is a live shared reference to `[f32; 16]` (64 initialized bytes), so `ptr`
    // is non-null with valid shared provenance for 64 bytes; `_mm512_loadu_si512` performs an
    // unaligned integer bit load with no alignment or FP precondition, and `avx512f` is active.
    unsafe { _mm512_loadu_si512(ptr) }
}

/// Bit-preserving unaligned 256-bit integer load of `4` contiguous `f64` values.
#[inline]
#[target_feature(enable = "avx2")]
fn loadu_f64x4_ymm(src: &[f64; 4]) -> __m256i {
    let ptr = src.as_ptr().cast::<__m256i>();
    // SAFETY: `src` is a live shared reference to `[f64; 4]` (32 initialized bytes), so `ptr`
    // is non-null with valid shared provenance for 32 bytes; `_mm256_loadu_si256` performs an
    // unaligned integer bit load with no alignment or FP precondition, and `avx2` is active.
    unsafe { _mm256_loadu_si256(ptr) }
}

/// Bit-preserving unaligned 256-bit integer load of `8` contiguous `f32` values.
#[inline]
#[target_feature(enable = "avx2")]
fn loadu_f32x8_ymm(src: &[f32; 8]) -> __m256i {
    let ptr = src.as_ptr().cast::<__m256i>();
    // SAFETY: `src` is a live shared reference to `[f32; 8]` (32 initialized bytes), so `ptr`
    // is non-null with valid shared provenance for 32 bytes; `_mm256_loadu_si256` performs an
    // unaligned integer bit load with no alignment or FP precondition, and `avx2` is active.
    unsafe { _mm256_loadu_si256(ptr) }
}

/// Return `true` iff every unsigned 32-bit lane of `m` is strictly less than `thresh`.
#[inline]
#[target_feature(enable = "avx2")]
fn all_u32_lt_ymm(m: __m256i, thresh: u32) -> bool {
    let t = _mm256_set1_epi32(thresh as i32);
    let c = _mm256_min_epu32(m, t);
    let eq = _mm256_cmpeq_epi32(c, t);
    _mm256_movemask_ps(_mm256_castsi256_ps(eq)) == 0
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2")]
fn first_non_finite_avx512_f64(values: &[f64]) -> Option<usize> {
    let mask = _mm512_set1_epi64(F64_MASK_HI_I64);
    for (b_idx, block) in values.chunks(BLOCK_F64).enumerate() {
        let mut m0 = _mm512_setzero_si512();
        let mut m1 = _mm512_setzero_si512();
        let mut m2 = _mm512_setzero_si512();
        let mut m3 = _mm512_setzero_si512();
        let (chunks32, tail32) = block.as_chunks::<32>();
        for chunk in chunks32 {
            let ([c0, c1, c2, c3], _) = chunk.as_chunks::<8>() else {
                continue;
            };
            m0 = _mm512_max_epu32(m0, _mm512_and_si512(loadu_f64x8_zmm(c0), mask));
            m1 = _mm512_max_epu32(m1, _mm512_and_si512(loadu_f64x8_zmm(c1), mask));
            m2 = _mm512_max_epu32(m2, _mm512_and_si512(loadu_f64x8_zmm(c2), mask));
            m3 = _mm512_max_epu32(m3, _mm512_and_si512(loadu_f64x8_zmm(c3), mask));
        }
        let (chunks8, rem) = tail32.as_chunks::<8>();
        for lane in chunks8 {
            m0 = _mm512_max_epu32(m0, _mm512_and_si512(loadu_f64x8_zmm(lane), mask));
        }
        let m512 = _mm512_max_epu32(_mm512_max_epu32(m0, m1), _mm512_max_epu32(m2, m3));
        let m256 = _mm256_max_epu32(
            _mm512_castsi512_si256(m512),
            _mm512_extracti64x4_epi64::<1>(m512),
        );
        if !(all_u32_lt_ymm(m256, F64_INF_HI32) && rem.iter().all(|&v| is_finite_bits_f64(v))) {
            return Some(find_non_finite_in_block_f64(block, b_idx * BLOCK_F64));
        }
    }
    None
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2")]
fn first_non_finite_avx512_f32(values: &[f32]) -> Option<usize> {
    let mask = _mm512_set1_epi32(F32_ABS_MASK_I32);
    for (b_idx, block) in values.chunks(BLOCK_F32).enumerate() {
        let mut m0 = _mm512_setzero_si512();
        let mut m1 = _mm512_setzero_si512();
        let mut m2 = _mm512_setzero_si512();
        let mut m3 = _mm512_setzero_si512();
        let (chunks64, tail64) = block.as_chunks::<64>();
        for chunk in chunks64 {
            let ([c0, c1, c2, c3], _) = chunk.as_chunks::<16>() else {
                continue;
            };
            m0 = _mm512_max_epu32(m0, _mm512_and_si512(loadu_f32x16_zmm(c0), mask));
            m1 = _mm512_max_epu32(m1, _mm512_and_si512(loadu_f32x16_zmm(c1), mask));
            m2 = _mm512_max_epu32(m2, _mm512_and_si512(loadu_f32x16_zmm(c2), mask));
            m3 = _mm512_max_epu32(m3, _mm512_and_si512(loadu_f32x16_zmm(c3), mask));
        }
        let (chunks16, rem) = tail64.as_chunks::<16>();
        for lane in chunks16 {
            m0 = _mm512_max_epu32(m0, _mm512_and_si512(loadu_f32x16_zmm(lane), mask));
        }
        let m512 = _mm512_max_epu32(_mm512_max_epu32(m0, m1), _mm512_max_epu32(m2, m3));
        let m256 = _mm256_max_epu32(
            _mm512_castsi512_si256(m512),
            _mm512_extracti64x4_epi64::<1>(m512),
        );
        if !(all_u32_lt_ymm(m256, F32_INF_U32) && rem.iter().all(|&v| is_finite_bits_f32(v))) {
            return Some(find_non_finite_in_block_f32(block, b_idx * BLOCK_F32));
        }
    }
    None
}

#[target_feature(enable = "avx2")]
fn first_non_finite_avx2_f64(values: &[f64]) -> Option<usize> {
    let mask = _mm256_set1_epi64x(F64_MASK_HI_I64);
    for (b_idx, block) in values.chunks(BLOCK_F64).enumerate() {
        let mut m0 = _mm256_setzero_si256();
        let mut m1 = _mm256_setzero_si256();
        let mut m2 = _mm256_setzero_si256();
        let mut m3 = _mm256_setzero_si256();
        let (chunks16, tail16) = block.as_chunks::<16>();
        for chunk in chunks16 {
            let ([c0, c1, c2, c3], _) = chunk.as_chunks::<4>() else {
                continue;
            };
            m0 = _mm256_max_epu32(m0, _mm256_and_si256(loadu_f64x4_ymm(c0), mask));
            m1 = _mm256_max_epu32(m1, _mm256_and_si256(loadu_f64x4_ymm(c1), mask));
            m2 = _mm256_max_epu32(m2, _mm256_and_si256(loadu_f64x4_ymm(c2), mask));
            m3 = _mm256_max_epu32(m3, _mm256_and_si256(loadu_f64x4_ymm(c3), mask));
        }
        let (chunks4, rem) = tail16.as_chunks::<4>();
        for lane in chunks4 {
            m0 = _mm256_max_epu32(m0, _mm256_and_si256(loadu_f64x4_ymm(lane), mask));
        }
        let m256 = _mm256_max_epu32(_mm256_max_epu32(m0, m1), _mm256_max_epu32(m2, m3));
        if !(all_u32_lt_ymm(m256, F64_INF_HI32) && rem.iter().all(|&v| is_finite_bits_f64(v))) {
            return Some(find_non_finite_in_block_f64(block, b_idx * BLOCK_F64));
        }
    }
    None
}

#[target_feature(enable = "avx2")]
fn first_non_finite_avx2_f32(values: &[f32]) -> Option<usize> {
    let mask = _mm256_set1_epi32(F32_ABS_MASK_I32);
    for (b_idx, block) in values.chunks(BLOCK_F32).enumerate() {
        let mut m0 = _mm256_setzero_si256();
        let mut m1 = _mm256_setzero_si256();
        let mut m2 = _mm256_setzero_si256();
        let mut m3 = _mm256_setzero_si256();
        let (chunks32, tail32) = block.as_chunks::<32>();
        for chunk in chunks32 {
            let ([c0, c1, c2, c3], _) = chunk.as_chunks::<8>() else {
                continue;
            };
            m0 = _mm256_max_epu32(m0, _mm256_and_si256(loadu_f32x8_ymm(c0), mask));
            m1 = _mm256_max_epu32(m1, _mm256_and_si256(loadu_f32x8_ymm(c1), mask));
            m2 = _mm256_max_epu32(m2, _mm256_and_si256(loadu_f32x8_ymm(c2), mask));
            m3 = _mm256_max_epu32(m3, _mm256_and_si256(loadu_f32x8_ymm(c3), mask));
        }
        let (chunks8, rem) = tail32.as_chunks::<8>();
        for lane in chunks8 {
            m0 = _mm256_max_epu32(m0, _mm256_and_si256(loadu_f32x8_ymm(lane), mask));
        }
        let m256 = _mm256_max_epu32(_mm256_max_epu32(m0, m1), _mm256_max_epu32(m2, m3));
        if !(all_u32_lt_ymm(m256, F32_INF_U32) && rem.iter().all(|&v| is_finite_bits_f32(v))) {
            return Some(find_non_finite_in_block_f32(block, b_idx * BLOCK_F32));
        }
    }
    None
}

#[inline]
pub(super) fn try_first_non_finite_f64(values: &[f64]) -> Option<Option<usize>> {
    match x86_caps() {
        CAPS_AVX512 if values.len() >= ZMM_VALIDATE_F64_MIN => {
            // SAFETY: `CAPS_AVX512` verified `avx512f`, `avx512dq`, `avx512vl`, and `avx2`
            // support at runtime; `values` is a live shared slice.
            Some(unsafe { first_non_finite_avx512_f64(values) })
        }
        CAPS_AVX512_HEAVY_0X55 if values.len() >= ZMM_HEAVY_F64_MIN => {
            // SAFETY: `CAPS_AVX512_HEAVY_0X55` verified `avx512f`, `avx512dq`, `avx512vl`, and
            // `avx2` support at runtime; `values` is a live shared slice.
            Some(unsafe { first_non_finite_avx512_f64(values) })
        }
        CAPS_AVX2 | CAPS_AVX512 | CAPS_AVX512_HEAVY_0X55 => {
            // SAFETY: All three capability states verified `avx2` support at runtime; `values`
            // is a live shared slice.
            Some(unsafe { first_non_finite_avx2_f64(values) })
        }
        _ => None,
    }
}

#[inline]
pub(super) fn try_first_non_finite_f32(values: &[f32]) -> Option<Option<usize>> {
    match x86_caps() {
        CAPS_AVX512 if values.len() >= ZMM_VALIDATE_F32_MIN => {
            // SAFETY: `CAPS_AVX512` verified `avx512f`, `avx512dq`, `avx512vl`, and `avx2`
            // support at runtime; `values` is a live shared slice.
            Some(unsafe { first_non_finite_avx512_f32(values) })
        }
        CAPS_AVX512_HEAVY_0X55 if values.len() >= ZMM_HEAVY_F32_MIN => {
            // SAFETY: `CAPS_AVX512_HEAVY_0X55` verified `avx512f`, `avx512dq`, `avx512vl`, and
            // `avx2` support at runtime; `values` is a live shared slice.
            Some(unsafe { first_non_finite_avx512_f32(values) })
        }
        CAPS_AVX2 | CAPS_AVX512 | CAPS_AVX512_HEAVY_0X55 => {
            // SAFETY: All three capability states verified `avx2` support at runtime; `values`
            // is a live shared slice.
            Some(unsafe { first_non_finite_avx2_f32(values) })
        }
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::{
        CAPS_AVX2, CAPS_AVX512, first_non_finite_avx2_f32, first_non_finite_avx2_f64,
        first_non_finite_avx512_f32, first_non_finite_avx512_f64, x86_caps,
    };
    use crate::validate::{is_finite_bits_f32, is_finite_bits_f64};

    fn scalar_oracle_f64(values: &[f64]) -> Option<usize> {
        values.iter().position(|&v| !is_finite_bits_f64(v))
    }

    fn scalar_oracle_f32(values: &[f32]) -> Option<usize> {
        values.iter().position(|&v| !is_finite_bits_f32(v))
    }

    fn check_f64_kernel(kernel: impl Fn(&[f64]) -> Option<usize>) {
        let bad_patterns = [
            f64::from_bits(0x7FF0_0000_0000_0001),
            f64::from_bits(0xFFF0_0000_0000_0001),
            f64::from_bits(0x7FF0_0000_FFFF_FFFF),
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::NAN,
        ];
        let clean_cycle = [
            0.0_f64,
            -0.0_f64,
            f64::from_bits(1),
            f64::from_bits(0x000F_FFFF_FFFF_FFFF),
            f64::MIN_POSITIVE,
            f64::MAX,
            f64::MIN,
            1.25_f64,
        ];

        let mut lengths: Vec<usize> = (0..=68).collect();
        lengths.extend([127, 128, 129, 191, 192, 193, 255, 256, 257, 260]);
        #[cfg(not(miri))]
        lengths.extend([511, 512, 513, 1023, 1024, 1025]);

        let max_len = lengths.iter().copied().max().unwrap_or(0);
        let mut backing = vec![0.0_f64; max_len + 8];
        for (i, slot) in backing.iter_mut().enumerate() {
            *slot = clean_cycle[i % clean_cycle.len()];
        }

        for &len in &lengths {
            let align_off = len % 8;
            let slice = &mut backing[align_off..align_off + len];
            assert_eq!(kernel(slice), None);
            if len == 0 {
                continue;
            }

            let mut positions: Vec<usize> = (0..len.min(16)).collect();
            if len == 68 {
                positions = (0..68).collect();
            } else {
                positions.push(len / 2);
                positions.push(len - 1);
            }
            for &pos in &positions {
                let saved = slice[pos];
                slice[pos] = bad_patterns[(pos + len) % bad_patterns.len()];
                assert_eq!(kernel(slice), scalar_oracle_f64(slice));
                slice[pos] = saved;
            }

            if len >= 2 {
                let a = len / 3;
                let b = len - 1;
                let (sa, sb) = (slice[a], slice[b]);
                slice[a] = bad_patterns[0];
                slice[b] = bad_patterns[4];
                assert_eq!(kernel(slice), Some(a));
                slice[a] = sa;
                slice[b] = sb;
            }
        }
    }

    fn check_f32_kernel(kernel: impl Fn(&[f32]) -> Option<usize>) {
        let bad_patterns = [
            f32::from_bits(0x7F80_0001),
            f32::from_bits(0xFF80_0001),
            f32::from_bits(0x7FBF_FFFF),
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NAN,
        ];
        let clean_cycle = [
            0.0_f32,
            -0.0_f32,
            f32::from_bits(1),
            f32::from_bits(0x007F_FFFF),
            f32::MIN_POSITIVE,
            f32::MAX,
            f32::MIN,
            -3.5_f32,
        ];

        let mut lengths: Vec<usize> = (0..=68).collect();
        lengths.extend([127, 128, 129, 191, 192, 193, 255, 256, 257, 260]);
        #[cfg(not(miri))]
        lengths.extend([511, 512, 513, 1023, 1024, 1025]);

        let max_len = lengths.iter().copied().max().unwrap_or(0);
        let mut backing = vec![0.0_f32; max_len + 16];
        for (i, slot) in backing.iter_mut().enumerate() {
            *slot = clean_cycle[i % clean_cycle.len()];
        }

        for &len in &lengths {
            let align_off = len % 16;
            let slice = &mut backing[align_off..align_off + len];
            assert_eq!(kernel(slice), None);
            if len == 0 {
                continue;
            }

            let mut positions: Vec<usize> = (0..len.min(16)).collect();
            if len == 68 {
                positions = (0..68).collect();
            } else {
                positions.push(len / 2);
                positions.push(len - 1);
            }
            for &pos in &positions {
                let saved = slice[pos];
                slice[pos] = bad_patterns[(pos + len) % bad_patterns.len()];
                assert_eq!(kernel(slice), scalar_oracle_f32(slice));
                slice[pos] = saved;
            }

            if len >= 2 {
                let a = len / 3;
                let b = len - 1;
                let (sa, sb) = (slice[a], slice[b]);
                slice[a] = bad_patterns[0];
                slice[b] = bad_patterns[4];
                assert_eq!(kernel(slice), Some(a));
                slice[a] = sa;
                slice[b] = sb;
            }
        }
    }

    #[test]
    fn avx2_and_avx512_kernels_match_scalar_oracle() {
        let caps = x86_caps();
        if caps >= CAPS_AVX2 {
            check_f64_kernel(|s| {
                // SAFETY: `caps >= CAPS_AVX2` verified `avx2` support at runtime.
                unsafe { first_non_finite_avx2_f64(s) }
            });
            check_f32_kernel(|s| {
                // SAFETY: `caps >= CAPS_AVX2` verified `avx2` support at runtime.
                unsafe { first_non_finite_avx2_f32(s) }
            });
        }
        if caps >= CAPS_AVX512 {
            check_f64_kernel(|s| {
                // SAFETY: `caps >= CAPS_AVX512` verified `avx512f,avx512dq,avx512vl,avx2`.
                unsafe { first_non_finite_avx512_f64(s) }
            });
            check_f32_kernel(|s| {
                // SAFETY: `caps >= CAPS_AVX512` verified `avx512f,avx512dq,avx512vl,avx2`.
                unsafe { first_non_finite_avx512_f32(s) }
            });
        }
    }
}
