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

/// 64-byte aligned 16-entry Tang `2^{j/16} = T_hi[j] + T_lo[j]` lookup table.
///
/// Stores both AoS pairs (for scalar, `Avx2F64`, and NEON) and `x86_64`-only SoA arrays
/// (hoisted into ZMM/YMM registers for in-register `vpermi2q`/`vpermi2d`/`vpermps` lookups).
#[repr(C, align(64))]
pub(crate) struct Exp16Table<T> {
    pub(crate) aos: [[T; 2]; 16],
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    pub(crate) hi: [T; 16],
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    pub(crate) lo: [T; 16],
}

impl Exp16Table<f64> {
    pub(crate) const fn from_bits(entries: [(u64, u64); 16]) -> Self {
        let mut aos = [[0.0_f64; 2]; 16];
        #[cfg(all(feature = "simd", target_arch = "x86_64"))]
        let mut hi = [0.0_f64; 16];
        #[cfg(all(feature = "simd", target_arch = "x86_64"))]
        let mut lo = [0.0_f64; 16];
        let mut i = 0;
        while i < 16 {
            let h = f64::from_bits(entries[i].0);
            let l = f64::from_bits(entries[i].1);
            aos[i] = [h, l];
            #[cfg(all(feature = "simd", target_arch = "x86_64"))]
            {
                hi[i] = h;
                lo[i] = l;
            }
            i += 1;
        }
        Self {
            aos,
            #[cfg(all(feature = "simd", target_arch = "x86_64"))]
            hi,
            #[cfg(all(feature = "simd", target_arch = "x86_64"))]
            lo,
        }
    }
}

impl Exp16Table<f32> {
    pub(crate) const fn from_bits(entries: [(u32, u32); 16]) -> Self {
        let mut aos = [[0.0_f32; 2]; 16];
        #[cfg(all(feature = "simd", target_arch = "x86_64"))]
        let mut hi = [0.0_f32; 16];
        #[cfg(all(feature = "simd", target_arch = "x86_64"))]
        let mut lo = [0.0_f32; 16];
        let mut i = 0;
        while i < 16 {
            let h = f32::from_bits(entries[i].0);
            let l = f32::from_bits(entries[i].1);
            aos[i] = [h, l];
            #[cfg(all(feature = "simd", target_arch = "x86_64"))]
            {
                hi[i] = h;
                lo[i] = l;
            }
            i += 1;
        }
        Self {
            aos,
            #[cfg(all(feature = "simd", target_arch = "x86_64"))]
            hi,
            #[cfg(all(feature = "simd", target_arch = "x86_64"))]
            lo,
        }
    }
}

/// 64-byte aligned 16-entry `f64` dyadic-reciprocal `(inv_c, ln_c_hi, ln_c_lo, 0.0)` lookup table.
///
/// Stores both 4-lane-padded AoS rows (for scalar, `Avx2F64`, and `NeonF64`) and `x86_64`-only
/// SoA columns (hoisted into 6 ZMMs for `Avx512F64` in-register `vpermi2q` lookups with zero
/// loop loads or GPR moves).
#[repr(C, align(64))]
pub(crate) struct Ln16Table {
    pub(crate) aos: [[f64; 4]; 16],
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    pub(crate) inv_c: [f64; 16],
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    pub(crate) ln_hi: [f64; 16],
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    pub(crate) ln_lo: [f64; 16],
}

impl Ln16Table {
    pub(crate) const fn from_bits(entries: [(u64, u64, u64); 16]) -> Self {
        let mut aos = [[0.0_f64; 4]; 16];
        #[cfg(all(feature = "simd", target_arch = "x86_64"))]
        let mut inv_c = [0.0_f64; 16];
        #[cfg(all(feature = "simd", target_arch = "x86_64"))]
        let mut ln_hi = [0.0_f64; 16];
        #[cfg(all(feature = "simd", target_arch = "x86_64"))]
        let mut ln_lo = [0.0_f64; 16];
        let mut i = 0;
        while i < 16 {
            let ic = f64::from_bits(entries[i].0);
            let hi = f64::from_bits(entries[i].1);
            let lo = f64::from_bits(entries[i].2);
            aos[i] = [ic, hi, lo, 0.0];
            #[cfg(all(feature = "simd", target_arch = "x86_64"))]
            {
                inv_c[i] = ic;
                ln_hi[i] = hi;
                ln_lo[i] = lo;
            }
            i += 1;
        }
        Self {
            aos,
            #[cfg(all(feature = "simd", target_arch = "x86_64"))]
            inv_c,
            #[cfg(all(feature = "simd", target_arch = "x86_64"))]
            ln_hi,
            #[cfg(all(feature = "simd", target_arch = "x86_64"))]
            ln_lo,
        }
    }
}

/// 64-byte aligned 64-entry `f32` dyadic-reciprocal `(inv_c, ln_c_hi, ln_c_lo, 0.0)` lookup table.
///
/// Stores both 4-lane-padded AoS rows (for scalar, `Avx2F32`, and `NeonF32`) and `x86_64`-only
/// SoA columns (hoisted into 12 ZMMs for `Avx512F32` in-register `vpermi2d` lookups with zero
/// loop loads).
#[repr(C, align(64))]
pub(crate) struct Ln64Table {
    pub(crate) aos: [[f32; 4]; 64],
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    pub(crate) inv_c: [f32; 64],
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    pub(crate) ln_hi: [f32; 64],
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    pub(crate) ln_lo: [f32; 64],
}

impl Ln64Table {
    pub(crate) const fn from_bits(entries: [(u32, u32, u32); 64]) -> Self {
        let mut aos = [[0.0_f32; 4]; 64];
        #[cfg(all(feature = "simd", target_arch = "x86_64"))]
        let mut inv_c = [0.0_f32; 64];
        #[cfg(all(feature = "simd", target_arch = "x86_64"))]
        let mut ln_hi = [0.0_f32; 64];
        #[cfg(all(feature = "simd", target_arch = "x86_64"))]
        let mut ln_lo = [0.0_f32; 64];
        let mut i = 0;
        while i < 64 {
            let ic = f32::from_bits(entries[i].0);
            let hi = f32::from_bits(entries[i].1);
            let lo = f32::from_bits(entries[i].2);
            aos[i] = [ic, hi, lo, 0.0];
            #[cfg(all(feature = "simd", target_arch = "x86_64"))]
            {
                inv_c[i] = ic;
                ln_hi[i] = hi;
                ln_lo[i] = lo;
            }
            i += 1;
        }
        Self {
            aos,
            #[cfg(all(feature = "simd", target_arch = "x86_64"))]
            inv_c,
            #[cfg(all(feature = "simd", target_arch = "x86_64"))]
            ln_hi,
            #[cfg(all(feature = "simd", target_arch = "x86_64"))]
            ln_lo,
        }
    }
}

/// Associates each scalar floating-point type with its optimal in-register `ln` lookup table.
pub(crate) trait LnTableSpec: Copy {
    type Table;
}

impl LnTableSpec for f64 {
    type Table = Ln16Table;
}

impl LnTableSpec for f32 {
    type Table = Ln64Table;
}

/// Private thin SIMD floating-point lane interface shared by all VML kernels.
///
/// Every implementation method and every generic kernel body over `SimdFloat` MUST be marked
/// `#[inline(always)]` so LLVM inlines the target-agnostic math body directly into each
/// `#[target_feature(enable = "...")]` backend driver with zero call overhead and `0`-ULP
/// cross-ISA bitwise parity.
pub(crate) trait SimdFloat: Copy + Sized {
    /// Underlying IEEE-754 scalar type (`f64` or `f32`).
    type Scalar: LnTableSpec;
    /// Unsigned integer bit representation of `Scalar` (`u64` or `u32`).
    type ScalarBits: Copy;
    /// Vector integer bit representation matching `Self`'s width.
    type Bits: Copy;
    /// Vector lane comparison mask matching `Self`'s width.
    type Mask: Copy;
    /// Number of scalar lanes processed per vector.
    const LANES: usize;
    /// Whether the target ISA provides 32 architectural vector registers (AVX-512 / NEON),
    /// enabling spill-free 2-stream lockstep `eval_pair` scheduling.
    const HAS_32_REGS: bool;

    fn splat(v: Self::Scalar) -> Self;
    fn splat_bits(v: Self::ScalarBits) -> Self::Bits;

    fn add(self, rhs: Self) -> Self;
    fn sub(self, rhs: Self) -> Self;
    fn mul(self, rhs: Self) -> Self;
    /// IEEE-754 single-rounding lane division: `self / rhs`.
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
    /// Bitwise XOR of two vector integer bit masks: `a ^ b`.
    fn bits_xor(a: Self::Bits, b: Self::Bits) -> Self::Bits;
    /// Unsigned logical right shift by `1` bit per lane.
    fn bits_shr_u1(a: Self::Bits) -> Self::Bits;
    /// Unsigned logical right shift by `4` bits per lane.
    fn bits_shr_u4(a: Self::Bits) -> Self::Bits;
    /// Unsigned logical right shift extracting the rounded `ln` table index
    /// (`48` for 16-entry `f64`, `17` for 64-entry `f32`).
    fn bits_shr_u_ln_idx(a: Self::Bits) -> Self::Bits;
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
    /// Returns `true` if any lane in `mask` is active.
    fn any_mask(mask: Self::Mask) -> bool;
    /// Replace every active lane `i` of `fast_out` with `f(x[i], y[i])`.
    fn patch_special(
        mask: Self::Mask,
        fast_out: Self,
        x: Self,
        y: Self,
        f: fn(Self::Scalar, Self::Scalar) -> Self::Scalar,
    ) -> Self;

    /// Gather `(T_hi[j], T_lo[j])` from a 16-entry Tang `2^{j/16}` table (`j in 0..16`).
    fn lookup_exp_16(table: &Exp16Table<Self::Scalar>, idx: Self::Bits) -> (Self, Self);
    /// Gather `(inv_c[i], ln_c_hi[i], ln_c_lo[i])` from the `ln` table
    /// (`Ln16Table` for `f64`, `Ln64Table` for `f32`).
    fn lookup_ln(
        table: &<Self::Scalar as LnTableSpec>::Table,
        idx: Self::Bits,
    ) -> (Self, Self, Self);
}

/// Polymorphic unary `f64` kernel evaluated across vector and scalar tail lanes inside a
/// single `#[target_feature]` driver.
pub(crate) trait UnaryF64Op: Copy {
    const UNROLL_4X: bool = false;
    fn eval<V: SimdFloat<Scalar = f64, ScalarBits = u64>>(self, x: V) -> V;
    #[inline(always)]
    fn eval_pair<V: SimdFloat<Scalar = f64, ScalarBits = u64>>(self, x0: V, x1: V) -> (V, V) {
        (self.eval(x0), self.eval(x1))
    }
}

/// Polymorphic unary `f32` kernel evaluated across vector and scalar tail lanes inside a
/// single `#[target_feature]` driver.
pub(crate) trait UnaryF32Op: Copy {
    const UNROLL_4X: bool = false;
    fn eval<V: SimdFloat<Scalar = f32, ScalarBits = u32>>(self, x: V) -> V;
    #[inline(always)]
    fn eval_pair<V: SimdFloat<Scalar = f32, ScalarBits = u32>>(self, x0: V, x1: V) -> (V, V) {
        (self.eval(x0), self.eval(x1))
    }
}

/// Polymorphic binary `f64` kernel evaluated across vector and scalar tail lanes inside a
/// single `#[target_feature]` driver.
pub(crate) trait BinaryF64Op: Copy {
    fn eval<V: SimdFloat<Scalar = f64, ScalarBits = u64>>(self, x: V, y: V) -> V;
    #[inline(always)]
    fn eval_pair<V: SimdFloat<Scalar = f64, ScalarBits = u64>>(
        self,
        x0: V,
        y0: V,
        x1: V,
        y1: V,
    ) -> (V, V) {
        (self.eval(x0, y0), self.eval(x1, y1))
    }
}

/// Polymorphic binary `f32` kernel evaluated across vector and scalar tail lanes inside a
/// single `#[target_feature]` driver.
pub(crate) trait BinaryF32Op: Copy {
    fn eval<V: SimdFloat<Scalar = f32, ScalarBits = u32>>(self, x: V, y: V) -> V;
    #[inline(always)]
    fn eval_pair<V: SimdFloat<Scalar = f32, ScalarBits = u32>>(
        self,
        x0: V,
        y0: V,
        x1: V,
        y1: V,
    ) -> (V, V) {
        (self.eval(x0, y0), self.eval(x1, y1))
    }
}

/// Polymorphic 1-input, 2-output `f64` kernel (e.g. `sincos`) evaluated across vector and
/// scalar tail lanes inside a single `#[target_feature]` driver.
pub(crate) trait UnaryDualF64Op: Copy {
    fn eval<V: SimdFloat<Scalar = f64, ScalarBits = u64>>(self, x: V) -> (V, V);
    #[inline(always)]
    fn eval_pair<V: SimdFloat<Scalar = f64, ScalarBits = u64>>(
        self,
        x0: V,
        x1: V,
    ) -> ((V, V), (V, V)) {
        (self.eval(x0), self.eval(x1))
    }
}

/// Polymorphic 1-input, 2-output `f32` kernel (e.g. `sincos`) evaluated across vector and
/// scalar tail lanes inside a single `#[target_feature]` driver.
pub(crate) trait UnaryDualF32Op: Copy {
    fn eval<V: SimdFloat<Scalar = f32, ScalarBits = u32>>(self, x: V) -> (V, V);
    #[inline(always)]
    fn eval_pair<V: SimdFloat<Scalar = f32, ScalarBits = u32>>(
        self,
        x0: V,
        x1: V,
    ) -> ((V, V), (V, V)) {
        (self.eval(x0), self.eval(x1))
    }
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

#[cfg(all(feature = "simd", any(target_arch = "x86_64", target_arch = "aarch64")))]
#[cold]
#[inline(never)]
fn dispatch_f64_into_scalar<Op: UnaryF64Op>(src: &[f64], dst: &mut [f64], op: Op) {
    scalar::map_f64_into(src, dst, op);
}

#[cfg(all(feature = "simd", any(target_arch = "x86_64", target_arch = "aarch64")))]
#[cold]
#[inline(never)]
fn dispatch_f64_in_place_scalar<Op: UnaryF64Op>(buf: &mut [f64], op: Op) {
    scalar::map_f64_in_place(buf, op);
}

#[cfg(all(feature = "simd", any(target_arch = "x86_64", target_arch = "aarch64")))]
#[cold]
#[inline(never)]
fn dispatch_f32_into_scalar<Op: UnaryF32Op>(src: &[f32], dst: &mut [f32], op: Op) {
    scalar::map_f32_into(src, dst, op);
}

#[cfg(all(feature = "simd", any(target_arch = "x86_64", target_arch = "aarch64")))]
#[cold]
#[inline(never)]
fn dispatch_f32_in_place_scalar<Op: UnaryF32Op>(buf: &mut [f32], op: Op) {
    scalar::map_f32_in_place(buf, op);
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
            _ => dispatch_f64_into_scalar(src, dst, op),
        }
    }
    #[cfg(all(feature = "simd", target_arch = "aarch64"))]
    {
        if isa_tag() == ISA_NEON {
            aarch64_neon::map_f64_into(src, dst, op);
        } else {
            dispatch_f64_into_scalar(src, dst, op);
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
            _ => dispatch_f64_in_place_scalar(buf, op),
        }
    }
    #[cfg(all(feature = "simd", target_arch = "aarch64"))]
    {
        if isa_tag() == ISA_NEON {
            aarch64_neon::map_f64_in_place(buf, op);
        } else {
            dispatch_f64_in_place_scalar(buf, op);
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
            _ => dispatch_f32_into_scalar(src, dst, op),
        }
    }
    #[cfg(all(feature = "simd", target_arch = "aarch64"))]
    {
        if isa_tag() == ISA_NEON {
            aarch64_neon::map_f32_into(src, dst, op);
        } else {
            dispatch_f32_into_scalar(src, dst, op);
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
            _ => dispatch_f32_in_place_scalar(buf, op),
        }
    }
    #[cfg(all(feature = "simd", target_arch = "aarch64"))]
    {
        if isa_tag() == ISA_NEON {
            aarch64_neon::map_f32_in_place(buf, op);
        } else {
            dispatch_f32_in_place_scalar(buf, op);
        }
    }
    #[cfg(not(all(feature = "simd", any(target_arch = "x86_64", target_arch = "aarch64"))))]
    {
        scalar::map_f32_in_place(buf, op);
    }
}

#[cfg(all(feature = "simd", any(target_arch = "x86_64", target_arch = "aarch64")))]
#[cold]
#[inline(never)]
fn dispatch_binary_f64_into_scalar<Op: BinaryF64Op>(
    base: &[f64],
    exp: &[f64],
    dst: &mut [f64],
    op: Op,
) {
    scalar::map_binary_f64_into(base, exp, dst, op);
}

#[cfg(all(feature = "simd", any(target_arch = "x86_64", target_arch = "aarch64")))]
#[cold]
#[inline(never)]
fn dispatch_binary_f64_in_place_scalar<Op: BinaryF64Op>(base: &mut [f64], exp: &[f64], op: Op) {
    scalar::map_binary_f64_in_place(base, exp, op);
}

#[cfg(all(feature = "simd", any(target_arch = "x86_64", target_arch = "aarch64")))]
#[cold]
#[inline(never)]
fn dispatch_binary_f32_into_scalar<Op: BinaryF32Op>(
    base: &[f32],
    exp: &[f32],
    dst: &mut [f32],
    op: Op,
) {
    scalar::map_binary_f32_into(base, exp, dst, op);
}

#[cfg(all(feature = "simd", any(target_arch = "x86_64", target_arch = "aarch64")))]
#[cold]
#[inline(never)]
fn dispatch_binary_f32_in_place_scalar<Op: BinaryF32Op>(base: &mut [f32], exp: &[f32], op: Op) {
    scalar::map_binary_f32_in_place(base, exp, op);
}

/// Dispatch an out-of-place binary `f64` VML kernel over equal-length slices.
#[inline]
pub(crate) fn dispatch_binary_f64_into<Op: BinaryF64Op>(
    base: &[f64],
    exp: &[f64],
    dst: &mut [f64],
    op: Op,
) {
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    {
        let n = base.len();
        match isa_tag() {
            ISA_AVX512 if n >= x86_avx512::Avx512F64::LANES => {
                x86_avx512::map_binary_f64_into(base, exp, dst, op);
            }
            ISA_AVX512_HEAVY_0X55 if n >= AVX512_HEAVY_MIN_ELEMS => {
                x86_avx512::map_binary_f64_into(base, exp, dst, op);
            }
            ISA_AVX2 | ISA_AVX512 | ISA_AVX512_HEAVY_0X55 => {
                x86_avx2::map_binary_f64_into(base, exp, dst, op);
            }
            _ => dispatch_binary_f64_into_scalar(base, exp, dst, op),
        }
    }
    #[cfg(all(feature = "simd", target_arch = "aarch64"))]
    {
        if isa_tag() == ISA_NEON {
            aarch64_neon::map_binary_f64_into(base, exp, dst, op);
        } else {
            dispatch_binary_f64_into_scalar(base, exp, dst, op);
        }
    }
    #[cfg(not(all(feature = "simd", any(target_arch = "x86_64", target_arch = "aarch64"))))]
    {
        scalar::map_binary_f64_into(base, exp, dst, op);
    }
}

/// Dispatch an in-place binary `f64` VML kernel over equal-length slices.
#[inline]
pub(crate) fn dispatch_binary_f64_in_place<Op: BinaryF64Op>(base: &mut [f64], exp: &[f64], op: Op) {
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    {
        let n = base.len();
        match isa_tag() {
            ISA_AVX512 if n >= x86_avx512::Avx512F64::LANES => {
                x86_avx512::map_binary_f64_in_place(base, exp, op);
            }
            ISA_AVX512_HEAVY_0X55 if n >= AVX512_HEAVY_MIN_ELEMS => {
                x86_avx512::map_binary_f64_in_place(base, exp, op);
            }
            ISA_AVX2 | ISA_AVX512 | ISA_AVX512_HEAVY_0X55 => {
                x86_avx2::map_binary_f64_in_place(base, exp, op);
            }
            _ => dispatch_binary_f64_in_place_scalar(base, exp, op),
        }
    }
    #[cfg(all(feature = "simd", target_arch = "aarch64"))]
    {
        if isa_tag() == ISA_NEON {
            aarch64_neon::map_binary_f64_in_place(base, exp, op);
        } else {
            dispatch_binary_f64_in_place_scalar(base, exp, op);
        }
    }
    #[cfg(not(all(feature = "simd", any(target_arch = "x86_64", target_arch = "aarch64"))))]
    {
        scalar::map_binary_f64_in_place(base, exp, op);
    }
}

/// Dispatch an out-of-place binary `f32` VML kernel over equal-length slices.
#[inline]
pub(crate) fn dispatch_binary_f32_into<Op: BinaryF32Op>(
    base: &[f32],
    exp: &[f32],
    dst: &mut [f32],
    op: Op,
) {
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    {
        let n = base.len();
        match isa_tag() {
            ISA_AVX512 if n >= x86_avx512::Avx512F32::LANES => {
                x86_avx512::map_binary_f32_into(base, exp, dst, op);
            }
            ISA_AVX512_HEAVY_0X55 if n >= AVX512_HEAVY_MIN_ELEMS => {
                x86_avx512::map_binary_f32_into(base, exp, dst, op);
            }
            ISA_AVX2 | ISA_AVX512 | ISA_AVX512_HEAVY_0X55 => {
                x86_avx2::map_binary_f32_into(base, exp, dst, op);
            }
            _ => dispatch_binary_f32_into_scalar(base, exp, dst, op),
        }
    }
    #[cfg(all(feature = "simd", target_arch = "aarch64"))]
    {
        if isa_tag() == ISA_NEON {
            aarch64_neon::map_binary_f32_into(base, exp, dst, op);
        } else {
            dispatch_binary_f32_into_scalar(base, exp, dst, op);
        }
    }
    #[cfg(not(all(feature = "simd", any(target_arch = "x86_64", target_arch = "aarch64"))))]
    {
        scalar::map_binary_f32_into(base, exp, dst, op);
    }
}

/// Dispatch an in-place binary `f32` VML kernel over equal-length slices.
#[inline]
pub(crate) fn dispatch_binary_f32_in_place<Op: BinaryF32Op>(base: &mut [f32], exp: &[f32], op: Op) {
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    {
        let n = base.len();
        match isa_tag() {
            ISA_AVX512 if n >= x86_avx512::Avx512F32::LANES => {
                x86_avx512::map_binary_f32_in_place(base, exp, op);
            }
            ISA_AVX512_HEAVY_0X55 if n >= AVX512_HEAVY_MIN_ELEMS => {
                x86_avx512::map_binary_f32_in_place(base, exp, op);
            }
            ISA_AVX2 | ISA_AVX512 | ISA_AVX512_HEAVY_0X55 => {
                x86_avx2::map_binary_f32_in_place(base, exp, op);
            }
            _ => dispatch_binary_f32_in_place_scalar(base, exp, op),
        }
    }
    #[cfg(all(feature = "simd", target_arch = "aarch64"))]
    {
        if isa_tag() == ISA_NEON {
            aarch64_neon::map_binary_f32_in_place(base, exp, op);
        } else {
            dispatch_binary_f32_in_place_scalar(base, exp, op);
        }
    }
    #[cfg(not(all(feature = "simd", any(target_arch = "x86_64", target_arch = "aarch64"))))]
    {
        scalar::map_binary_f32_in_place(base, exp, op);
    }
}

#[cfg(all(feature = "simd", any(target_arch = "x86_64", target_arch = "aarch64")))]
#[cold]
#[inline(never)]
fn dispatch_dual_f64_into_scalar<Op: UnaryDualF64Op>(
    src: &[f64],
    dst0: &mut [f64],
    dst1: &mut [f64],
    op: Op,
) {
    scalar::map_dual_f64_into(src, dst0, dst1, op);
}

#[cfg(all(feature = "simd", any(target_arch = "x86_64", target_arch = "aarch64")))]
#[cold]
#[inline(never)]
fn dispatch_dual_f32_into_scalar<Op: UnaryDualF32Op>(
    src: &[f32],
    dst0: &mut [f32],
    dst1: &mut [f32],
    op: Op,
) {
    scalar::map_dual_f32_into(src, dst0, dst1, op);
}

/// Dispatch an out-of-place 1-input, 2-output `f64` VML kernel over equal-length slices.
#[inline]
pub(crate) fn dispatch_dual_f64_into<Op: UnaryDualF64Op>(
    src: &[f64],
    dst0: &mut [f64],
    dst1: &mut [f64],
    op: Op,
) {
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    {
        let n = src.len();
        match isa_tag() {
            ISA_AVX512 if n >= x86_avx512::Avx512F64::LANES => {
                x86_avx512::map_dual_f64_into(src, dst0, dst1, op);
            }
            ISA_AVX512_HEAVY_0X55 if n >= AVX512_HEAVY_MIN_ELEMS => {
                x86_avx512::map_dual_f64_into(src, dst0, dst1, op);
            }
            ISA_AVX2 | ISA_AVX512 | ISA_AVX512_HEAVY_0X55 => {
                x86_avx2::map_dual_f64_into(src, dst0, dst1, op);
            }
            _ => dispatch_dual_f64_into_scalar(src, dst0, dst1, op),
        }
    }
    #[cfg(all(feature = "simd", target_arch = "aarch64"))]
    {
        if isa_tag() == ISA_NEON {
            aarch64_neon::map_dual_f64_into(src, dst0, dst1, op);
        } else {
            dispatch_dual_f64_into_scalar(src, dst0, dst1, op);
        }
    }
    #[cfg(not(all(feature = "simd", any(target_arch = "x86_64", target_arch = "aarch64"))))]
    {
        scalar::map_dual_f64_into(src, dst0, dst1, op);
    }
}

/// Dispatch an out-of-place 1-input, 2-output `f32` VML kernel over equal-length slices.
#[inline]
pub(crate) fn dispatch_dual_f32_into<Op: UnaryDualF32Op>(
    src: &[f32],
    dst0: &mut [f32],
    dst1: &mut [f32],
    op: Op,
) {
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    {
        let n = src.len();
        match isa_tag() {
            ISA_AVX512 if n >= x86_avx512::Avx512F32::LANES => {
                x86_avx512::map_dual_f32_into(src, dst0, dst1, op);
            }
            ISA_AVX512_HEAVY_0X55 if n >= AVX512_HEAVY_MIN_ELEMS => {
                x86_avx512::map_dual_f32_into(src, dst0, dst1, op);
            }
            ISA_AVX2 | ISA_AVX512 | ISA_AVX512_HEAVY_0X55 => {
                x86_avx2::map_dual_f32_into(src, dst0, dst1, op);
            }
            _ => dispatch_dual_f32_into_scalar(src, dst0, dst1, op),
        }
    }
    #[cfg(all(feature = "simd", target_arch = "aarch64"))]
    {
        if isa_tag() == ISA_NEON {
            aarch64_neon::map_dual_f32_into(src, dst0, dst1, op);
        } else {
            dispatch_dual_f32_into_scalar(src, dst0, dst1, op);
        }
    }
    #[cfg(not(all(feature = "simd", any(target_arch = "x86_64", target_arch = "aarch64"))))]
    {
        scalar::map_dual_f32_into(src, dst0, dst1, op);
    }
}
