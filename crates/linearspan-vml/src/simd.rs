//! Private internal SIMD vector abstraction (`SimdFloat`) and cached runtime ISA dispatcher.
//!
//! This module contains zero `unsafe` code. Architecture-specific `unsafe` SIMD intrinsics
//! are strictly quarantined to `x86_avx2.rs`, `x86_avx512.rs`, and `aarch64_neon.rs`, and are
//! omitted completely when the default `simd` feature is disabled (`--no-default-features`).

pub(crate) mod scalar;

#[cfg(all(feature = "simd", target_arch = "x86_64"))]
pub(crate) mod x86_avx2;
#[cfg(all(feature = "simd", target_arch = "x86_64"))]
pub(crate) mod x86_avx512;

#[cfg(all(feature = "simd", target_arch = "aarch64"))]
pub(crate) mod aarch64_neon;

#[cfg(all(feature = "simd", any(target_arch = "x86_64", target_arch = "aarch64")))]
use core::sync::atomic::{AtomicU8, Ordering};

/// Private thin SIMD floating-point lane interface shared by all VML kernels.
///
/// Every implementation method and every generic kernel body over `SimdFloat` MUST be marked
/// `#[inline(always)]` so LLVM inlines the target-agnostic math body directly into each
/// `#[target_feature(enable = "...")]` backend driver with zero call overhead and `0`-ULP
/// cross-ISA bitwise parity.
pub(crate) trait SimdFloat: Copy + Sized {
    /// Underlying IEEE-754 scalar type (`f64` or `f32`).
    type Scalar: Copy;
    /// Unsigned integer bit representation of `Scalar` (`u64` or `u32`).
    type ScalarBits: Copy;
    /// Vector integer bit representation matching `Self`'s width.
    type Bits: Copy;
    /// Vector lane comparison mask matching `Self`'s width.
    type Mask: Copy;
    /// Number of scalar lanes processed per vector.
    const LANES: usize;

    fn splat(v: Self::Scalar) -> Self;
    fn splat_bits(v: Self::ScalarBits) -> Self::Bits;

    fn add(self, rhs: Self) -> Self;
    fn sub(self, rhs: Self) -> Self;
    fn mul(self, rhs: Self) -> Self;
    fn div(self, rhs: Self) -> Self;
    fn sqrt(self) -> Self;
    fn neg(self) -> Self;
    fn abs(self) -> Self;
    /// Single-rounding fused multiply-add: `self * b + c`.
    fn fmadd(self, b: Self, c: Self) -> Self;
    /// Single-rounding fused negative multiply-add: `-self * b + c = c - self * b`.
    fn fnmadd(self, b: Self, c: Self) -> Self;

    fn to_bits(self) -> Self::Bits;
    fn from_bits(bits: Self::Bits) -> Self;
    /// Exact integer-to-float conversion for signed two's-complement lanes with
    /// `|k| <= 2^51` (`f64`) or `|k| <= 2^22` (`f32`).
    fn from_small_int(k: Self::Bits) -> Self;
    fn bits_add(a: Self::Bits, b: Self::Bits) -> Self::Bits;
    fn bits_sub(a: Self::Bits, b: Self::Bits) -> Self::Bits;
    fn bits_and(a: Self::Bits, b: Self::Bits) -> Self::Bits;
    /// Unsigned logical right shift by `1` bit per lane.
    fn bits_shr_u1(a: Self::Bits) -> Self::Bits;
    /// Logical left shift by the mantissa width (`52` for `f64`, `23` for `f32`).
    fn bits_shl_mant(a: Self::Bits) -> Self::Bits;
    /// Unsigned logical right shift by the mantissa width (`52` for `f64`, `23` for `f32`).
    fn bits_shr_u_mant(a: Self::Bits) -> Self::Bits;

    fn cmp_eq(self, rhs: Self) -> Self::Mask;
    fn cmp_lt(self, rhs: Self) -> Self::Mask;
    fn cmp_gt(self, rhs: Self) -> Self::Mask;
    fn is_nan(self) -> Self::Mask;
    fn mask_or(a: Self::Mask, b: Self::Mask) -> Self::Mask;
    fn select(mask: Self::Mask, if_true: Self, if_false: Self) -> Self;
    fn select_bits(mask: Self::Mask, if_true: Self::Bits, if_false: Self::Bits) -> Self::Bits;
}

/// Polymorphic unary `f64` kernel evaluated across vector and scalar tail lanes inside a
/// single `#[target_feature]` driver.
pub(crate) trait UnaryF64Op: Copy {
    fn eval<V: SimdFloat<Scalar = f64, ScalarBits = u64>>(self, x: V) -> V;
}

/// Polymorphic unary `f32` kernel evaluated across vector and scalar tail lanes inside a
/// single `#[target_feature]` driver.
pub(crate) trait UnaryF32Op: Copy {
    fn eval<V: SimdFloat<Scalar = f32, ScalarBits = u32>>(self, x: V) -> V;
}

#[cfg(all(feature = "simd", target_arch = "x86_64"))]
const ISA_UNINIT: u8 = 0;
#[cfg(all(feature = "simd", target_arch = "x86_64"))]
const ISA_SCALAR: u8 = 1;
#[cfg(all(feature = "simd", target_arch = "x86_64"))]
const ISA_AVX2: u8 = 2;
#[cfg(all(feature = "simd", target_arch = "x86_64"))]
const ISA_AVX512: u8 = 3;
#[cfg(all(feature = "simd", target_arch = "x86_64"))]
const ISA_AVX512_HEAVY_0X55: u8 = 4;
/// Minimum slice length for 512-bit dispatch on Intel Skylake-SP/Cascade Lake (`0x55`)
/// carrying a heavy P2 AVX-512 frequency license.
#[cfg(all(feature = "simd", target_arch = "x86_64"))]
const AVX512_HEAVY_MIN_ELEMS: usize = 64;

#[cfg(all(feature = "simd", target_arch = "aarch64"))]
const ISA_UNINIT: u8 = 0;
#[cfg(all(feature = "simd", target_arch = "aarch64"))]
const ISA_SCALAR: u8 = 1;
#[cfg(all(feature = "simd", target_arch = "aarch64"))]
const ISA_NEON: u8 = 2;

#[cfg(all(feature = "simd", any(target_arch = "x86_64", target_arch = "aarch64")))]
static ISA_TAG: AtomicU8 = AtomicU8::new(ISA_UNINIT);

#[cfg(all(feature = "simd", target_arch = "x86_64"))]
#[cold]
#[inline(never)]
fn detect_isa_tag() -> u8 {
    let tag = if x86_avx512::has_avx512() {
        if x86_avx512::cpuid_has_heavy_avx512_license() {
            ISA_AVX512_HEAVY_0X55
        } else {
            ISA_AVX512
        }
    } else if x86_avx2::has_avx2_fma() {
        ISA_AVX2
    } else {
        ISA_SCALAR
    };
    ISA_TAG.store(tag, Ordering::Relaxed);
    tag
}

#[cfg(all(feature = "simd", target_arch = "aarch64"))]
#[cold]
#[inline(never)]
fn detect_isa_tag() -> u8 {
    let tag = if aarch64_neon::has_neon() {
        ISA_NEON
    } else {
        ISA_SCALAR
    };
    ISA_TAG.store(tag, Ordering::Relaxed);
    tag
}

#[cfg(all(feature = "simd", any(target_arch = "x86_64", target_arch = "aarch64")))]
#[inline(always)]
fn isa_tag() -> u8 {
    let tag = ISA_TAG.load(Ordering::Relaxed);
    if tag != ISA_UNINIT {
        tag
    } else {
        detect_isa_tag()
    }
}

/// Dispatch an out-of-place `f64` VML kernel over equal-length slices.
#[inline]
pub(crate) fn dispatch_f64_into<Op: UnaryF64Op>(src: &[f64], dst: &mut [f64], op: Op) {
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    {
        let n = src.len();
        match isa_tag() {
            ISA_AVX512 if n >= x86_avx512::Avx512F64::LANES => {
                x86_avx512::map_f64_into(src, dst, op);
            }
            ISA_AVX512_HEAVY_0X55 if n >= AVX512_HEAVY_MIN_ELEMS => {
                x86_avx512::map_f64_into(src, dst, op);
            }
            ISA_AVX2 | ISA_AVX512 | ISA_AVX512_HEAVY_0X55 => {
                x86_avx2::map_f64_into(src, dst, op);
            }
            _ => scalar::map_f64_into(src, dst, op),
        }
    }
    #[cfg(all(feature = "simd", target_arch = "aarch64"))]
    {
        if isa_tag() == ISA_NEON {
            aarch64_neon::map_f64_into(src, dst, op);
        } else {
            scalar::map_f64_into(src, dst, op);
        }
    }
    #[cfg(not(all(feature = "simd", any(target_arch = "x86_64", target_arch = "aarch64"))))]
    {
        scalar::map_f64_into(src, dst, op);
    }
}

/// Dispatch an in-place `f64` VML kernel over `buf`.
#[inline]
pub(crate) fn dispatch_f64_in_place<Op: UnaryF64Op>(buf: &mut [f64], op: Op) {
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    {
        let n = buf.len();
        match isa_tag() {
            ISA_AVX512 if n >= x86_avx512::Avx512F64::LANES => {
                x86_avx512::map_f64_in_place(buf, op);
            }
            ISA_AVX512_HEAVY_0X55 if n >= AVX512_HEAVY_MIN_ELEMS => {
                x86_avx512::map_f64_in_place(buf, op);
            }
            ISA_AVX2 | ISA_AVX512 | ISA_AVX512_HEAVY_0X55 => {
                x86_avx2::map_f64_in_place(buf, op);
            }
            _ => scalar::map_f64_in_place(buf, op),
        }
    }
    #[cfg(all(feature = "simd", target_arch = "aarch64"))]
    {
        if isa_tag() == ISA_NEON {
            aarch64_neon::map_f64_in_place(buf, op);
        } else {
            scalar::map_f64_in_place(buf, op);
        }
    }
    #[cfg(not(all(feature = "simd", any(target_arch = "x86_64", target_arch = "aarch64"))))]
    {
        scalar::map_f64_in_place(buf, op);
    }
}

/// Dispatch an out-of-place `f32` VML kernel over equal-length slices.
#[inline]
pub(crate) fn dispatch_f32_into<Op: UnaryF32Op>(src: &[f32], dst: &mut [f32], op: Op) {
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    {
        let n = src.len();
        match isa_tag() {
            ISA_AVX512 if n >= x86_avx512::Avx512F32::LANES => {
                x86_avx512::map_f32_into(src, dst, op);
            }
            ISA_AVX512_HEAVY_0X55 if n >= AVX512_HEAVY_MIN_ELEMS => {
                x86_avx512::map_f32_into(src, dst, op);
            }
            ISA_AVX2 | ISA_AVX512 | ISA_AVX512_HEAVY_0X55 => {
                x86_avx2::map_f32_into(src, dst, op);
            }
            _ => scalar::map_f32_into(src, dst, op),
        }
    }
    #[cfg(all(feature = "simd", target_arch = "aarch64"))]
    {
        if isa_tag() == ISA_NEON {
            aarch64_neon::map_f32_into(src, dst, op);
        } else {
            scalar::map_f32_into(src, dst, op);
        }
    }
    #[cfg(not(all(feature = "simd", any(target_arch = "x86_64", target_arch = "aarch64"))))]
    {
        scalar::map_f32_into(src, dst, op);
    }
}

/// Dispatch an in-place `f32` VML kernel over `buf`.
#[inline]
pub(crate) fn dispatch_f32_in_place<Op: UnaryF32Op>(buf: &mut [f32], op: Op) {
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    {
        let n = buf.len();
        match isa_tag() {
            ISA_AVX512 if n >= x86_avx512::Avx512F32::LANES => {
                x86_avx512::map_f32_in_place(buf, op);
            }
            ISA_AVX512_HEAVY_0X55 if n >= AVX512_HEAVY_MIN_ELEMS => {
                x86_avx512::map_f32_in_place(buf, op);
            }
            ISA_AVX2 | ISA_AVX512 | ISA_AVX512_HEAVY_0X55 => {
                x86_avx2::map_f32_in_place(buf, op);
            }
            _ => scalar::map_f32_in_place(buf, op),
        }
    }
    #[cfg(all(feature = "simd", target_arch = "aarch64"))]
    {
        if isa_tag() == ISA_NEON {
            aarch64_neon::map_f32_in_place(buf, op);
        } else {
            scalar::map_f32_in_place(buf, op);
        }
    }
    #[cfg(not(all(feature = "simd", any(target_arch = "x86_64", target_arch = "aarch64"))))]
    {
        scalar::map_f32_in_place(buf, op);
    }
}
