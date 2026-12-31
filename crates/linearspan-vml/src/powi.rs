//! Pure-Rust zero-OS-`libm` integer-exponent power (`powi`) kernels (`f64` & `f32`).
//!
//! Written generically over the private [`SimdFloat`] trait using exclusively IEEE-754 basic
//! operations (`mul`, `div`, `abs`, ordered comparisons, and lane selection), guaranteeing
//! `0`-ULP bitwise parity across all SIMD backends (`Scalar == NEON == AVX2 == AVX-512`) and
//! operating systems (`Linux == Windows == macOS`) with zero `unsafe` code and zero `libm` calls.
//!
//! ## Accuracy & Edge-Case Semantics
//!
//! - `exp == 0`: returns `+1.0` for all inputs (including `±0.0`, `±Inf`, `qNaN`, `sNaN`),
//!   matching IEEE-754-2019 `pown(x, 0)` and Rust `f64::powi` / `f32::powi`.
//! - `exp == 1`: `0.0 ULP` bitwise identity on all non-`sNaN` inputs, quieting `sNaN` to `qNaN`.
//! - `exp in {-1, 2}`: `<= 0.5 ULP` (single IEEE-754 division or multiplication).
//! - General `exp`: trailing-zero-peeled binary squaring with `O(|exp|)` Higham error bound
//!   (`<= (|exp| - 1)` ULPs for normal positive exponents, `<= |exp|` ULPs for normal negative
//!   exponents). For `< 1.0 ULP` accuracy at large `|exp|`, use [`crate::pow_scalar_f64_into`]
//!   or [`crate::pow_scalar_f32_into`].
//! - Extreme-scale negative exponents (`exp <= -2`): uses a branchless two-path rescue
//!   evaluating `(1 / x)^|exp|` whenever `|x|^|exp|` overflows `MAX` or enters the subnormal
//!   range `< MIN_POSITIVE`, avoiding spurious underflow to `0.0` (e.g. `2.0^{-1074}`) and
//!   spurious overflow to `+Inf` (e.g. `((1 + 2^-52) * 2^-512)^{-2}`).

use crate::error::{Result, check_len};
use crate::simd::scalar::{ScalarF32, ScalarF64};
use crate::simd::{
    SimdFloat, UnaryF32Op, UnaryF64Op, dispatch_f32_in_place, dispatch_f32_into,
    dispatch_f64_in_place, dispatch_f64_into,
};

const MIN_POSITIVE_F64: f64 = f64::MIN_POSITIVE;
const MIN_POSITIVE_F32: f32 = f32::MIN_POSITIVE;

/// Trailing-zero-peeled binary squaring for `n >= 2` (`0` wasted multiply on lowest set bit).
#[inline(always)]
fn pow_pos_vec<V: SimdFloat>(mut cur: V, mut n: u32) -> V {
    while (n & 1) == 0 {
        cur = cur.mul(cur);
        n >>= 1;
    }
    let mut acc = cur;
    n >>= 1;
    while n != 0 {
        cur = cur.mul(cur);
        if (n & 1) != 0 {
            acc = acc.mul(cur);
        }
        n >>= 1;
    }
    acc
}

/// Rescued `x^{-2}` kernel for `f64` vectors (`0`-ULP lane-independent across all SIMD widths).
#[inline(always)]
fn pow_neg_two_f64_vec<V: SimdFloat<Scalar = f64, ScalarBits = u64>>(x: V) -> V {
    let one = V::splat(1.0);
    let r = x.mul(x);
    let fast = one.div(r);
    let ar = r.abs();
    let rescue = V::mask_or(
        ar.cmp_lt(V::splat(MIN_POSITIVE_F64)),
        ar.cmp_gt(V::splat(f64::MAX)),
    );
    if V::any_mask(rescue) {
        let inv = one.div(x);
        V::select(rescue, inv.mul(inv), fast)
    } else {
        fast
    }
}

/// Rescued `x^{-2}` kernel for `f32` vectors (`0`-ULP lane-independent across all SIMD widths).
#[inline(always)]
fn pow_neg_two_f32_vec<V: SimdFloat<Scalar = f32, ScalarBits = u32>>(x: V) -> V {
    let one = V::splat(1.0);
    let r = x.mul(x);
    let fast = one.div(r);
    let ar = r.abs();
    let rescue = V::mask_or(
        ar.cmp_lt(V::splat(MIN_POSITIVE_F32)),
        ar.cmp_gt(V::splat(f32::MAX)),
    );
    if V::any_mask(rescue) {
        let inv = one.div(x);
        V::select(rescue, inv.mul(inv), fast)
    } else {
        fast
    }
}

/// Rescued `x^{-n}` (`n >= 2`) kernel for `f64` vectors (`0`-ULP lane-independent).
#[inline(always)]
fn pow_neg_ge2_f64_vec<V: SimdFloat<Scalar = f64, ScalarBits = u64>>(x: V, n: u32) -> V {
    let one = V::splat(1.0);
    let r = pow_pos_vec(x, n);
    let fast = one.div(r);
    let ar = r.abs();
    let rescue = V::mask_or(
        ar.cmp_lt(V::splat(MIN_POSITIVE_F64)),
        ar.cmp_gt(V::splat(f64::MAX)),
    );
    if V::any_mask(rescue) {
        V::select(rescue, pow_pos_vec(one.div(x), n), fast)
    } else {
        fast
    }
}

/// Rescued `x^{-n}` (`n >= 2`) kernel for `f32` vectors (`0`-ULP lane-independent).
#[inline(always)]
fn pow_neg_ge2_f32_vec<V: SimdFloat<Scalar = f32, ScalarBits = u32>>(x: V, n: u32) -> V {
    let one = V::splat(1.0);
    let r = pow_pos_vec(x, n);
    let fast = one.div(r);
    let ar = r.abs();
    let rescue = V::mask_or(
        ar.cmp_lt(V::splat(MIN_POSITIVE_F32)),
        ar.cmp_gt(V::splat(f32::MAX)),
    );
    if V::any_mask(rescue) {
        V::select(rescue, pow_pos_vec(one.div(x), n), fast)
    } else {
        fast
    }
}

// --- Specialized f64 unary dispatch ops ---

#[derive(Clone, Copy)]
pub(crate) struct PowiOneF64Op;

#[derive(Clone, Copy)]
pub(crate) struct PowiNegOneF64Op;

#[derive(Clone, Copy)]
pub(crate) struct PowiTwoF64Op;

#[derive(Clone, Copy)]
pub(crate) struct PowiNegTwoF64Op;

#[derive(Clone, Copy)]
pub(crate) struct PowiThreeF64Op;

#[derive(Clone, Copy)]
pub(crate) struct PowiFourF64Op;

#[derive(Clone, Copy)]
pub(crate) struct PowiPosF64Op {
    pub(crate) n: u32,
}

#[derive(Clone, Copy)]
pub(crate) struct PowiNegF64Op {
    pub(crate) n: u32,
}

impl UnaryF64Op for PowiOneF64Op {
    const UNROLL_4X: bool = true;

    #[inline(always)]
    fn eval<V: SimdFloat<Scalar = f64, ScalarBits = u64>>(self, x: V) -> V {
        let nan = x.is_nan();
        if V::any_mask(nan) {
            V::select(nan, V::splat(f64::NAN), x)
        } else {
            x
        }
    }
}

impl UnaryF64Op for PowiNegOneF64Op {
    const UNROLL_4X: bool = true;

    #[inline(always)]
    fn eval<V: SimdFloat<Scalar = f64, ScalarBits = u64>>(self, x: V) -> V {
        V::splat(1.0).div(x)
    }
}

impl UnaryF64Op for PowiTwoF64Op {
    const UNROLL_4X: bool = true;

    #[inline(always)]
    fn eval<V: SimdFloat<Scalar = f64, ScalarBits = u64>>(self, x: V) -> V {
        x.mul(x)
    }
}

impl UnaryF64Op for PowiNegTwoF64Op {
    const UNROLL_4X: bool = true;

    #[inline(always)]
    fn eval<V: SimdFloat<Scalar = f64, ScalarBits = u64>>(self, x: V) -> V {
        pow_neg_two_f64_vec(x)
    }
}

impl UnaryF64Op for PowiThreeF64Op {
    const UNROLL_4X: bool = true;

    #[inline(always)]
    fn eval<V: SimdFloat<Scalar = f64, ScalarBits = u64>>(self, x: V) -> V {
        x.mul(x).mul(x)
    }
}

impl UnaryF64Op for PowiFourF64Op {
    const UNROLL_4X: bool = true;

    #[inline(always)]
    fn eval<V: SimdFloat<Scalar = f64, ScalarBits = u64>>(self, x: V) -> V {
        let x2 = x.mul(x);
        x2.mul(x2)
    }
}

impl UnaryF64Op for PowiPosF64Op {
    #[inline(always)]
    fn eval<V: SimdFloat<Scalar = f64, ScalarBits = u64>>(self, x: V) -> V {
        pow_pos_vec(x, self.n)
    }
}

impl UnaryF64Op for PowiNegF64Op {
    #[inline(always)]
    fn eval<V: SimdFloat<Scalar = f64, ScalarBits = u64>>(self, x: V) -> V {
        pow_neg_ge2_f64_vec(x, self.n)
    }
}

// --- Specialized f32 unary dispatch ops ---

#[derive(Clone, Copy)]
pub(crate) struct PowiOneF32Op;

#[derive(Clone, Copy)]
pub(crate) struct PowiNegOneF32Op;

#[derive(Clone, Copy)]
pub(crate) struct PowiTwoF32Op;

#[derive(Clone, Copy)]
pub(crate) struct PowiNegTwoF32Op;

#[derive(Clone, Copy)]
pub(crate) struct PowiThreeF32Op;

#[derive(Clone, Copy)]
pub(crate) struct PowiFourF32Op;

#[derive(Clone, Copy)]
pub(crate) struct PowiPosF32Op {
    pub(crate) n: u32,
}

#[derive(Clone, Copy)]
pub(crate) struct PowiNegF32Op {
    pub(crate) n: u32,
}

impl UnaryF32Op for PowiOneF32Op {
    const UNROLL_4X: bool = true;

    #[inline(always)]
    fn eval<V: SimdFloat<Scalar = f32, ScalarBits = u32>>(self, x: V) -> V {
        let nan = x.is_nan();
        if V::any_mask(nan) {
            V::select(nan, V::splat(f32::NAN), x)
        } else {
            x
        }
    }
}

impl UnaryF32Op for PowiNegOneF32Op {
    const UNROLL_4X: bool = true;

    #[inline(always)]
    fn eval<V: SimdFloat<Scalar = f32, ScalarBits = u32>>(self, x: V) -> V {
        V::splat(1.0).div(x)
    }
}

impl UnaryF32Op for PowiTwoF32Op {
    const UNROLL_4X: bool = true;

    #[inline(always)]
    fn eval<V: SimdFloat<Scalar = f32, ScalarBits = u32>>(self, x: V) -> V {
        x.mul(x)
    }
}

impl UnaryF32Op for PowiNegTwoF32Op {
    const UNROLL_4X: bool = true;

    #[inline(always)]
    fn eval<V: SimdFloat<Scalar = f32, ScalarBits = u32>>(self, x: V) -> V {
        pow_neg_two_f32_vec(x)
    }
}

impl UnaryF32Op for PowiThreeF32Op {
    const UNROLL_4X: bool = true;

    #[inline(always)]
    fn eval<V: SimdFloat<Scalar = f32, ScalarBits = u32>>(self, x: V) -> V {
        x.mul(x).mul(x)
    }
}

impl UnaryF32Op for PowiFourF32Op {
    const UNROLL_4X: bool = true;

    #[inline(always)]
    fn eval<V: SimdFloat<Scalar = f32, ScalarBits = u32>>(self, x: V) -> V {
        let x2 = x.mul(x);
        x2.mul(x2)
    }
}

impl UnaryF32Op for PowiPosF32Op {
    #[inline(always)]
    fn eval<V: SimdFloat<Scalar = f32, ScalarBits = u32>>(self, x: V) -> V {
        pow_pos_vec(x, self.n)
    }
}

impl UnaryF32Op for PowiNegF32Op {
    #[inline(always)]
    fn eval<V: SimdFloat<Scalar = f32, ScalarBits = u32>>(self, x: V) -> V {
        pow_neg_ge2_f32_vec(x, self.n)
    }
}

// --- Public API (6 functions) ---

/// Compute `x^exp` for an `f64` base and signed 32-bit integer exponent in pure Rust
/// (`0` OS-`libm` calls).
///
/// Exact (`0.0 ULP`) for `exp in {0, 1}`, `<= 0.5 ULP` for `exp in {-1, 2}`, and bounded
/// by `O(|exp|)` ULPs via binary squaring with extreme-scale negative-exponent rescue.
/// For `< 1.0 ULP` accuracy on large `|exp|`, prefer [`crate::pow_scalar_f64_into`].
///
/// # Examples
///
/// ```
/// use linearspan_vml::powi_f64;
///
/// assert_eq!(powi_f64(f64::NAN, 0), 1.0);
/// assert_eq!(powi_f64(2.0, 10), 1024.0);
/// assert_eq!(powi_f64(2.0, -1074), f64::from_bits(1));
/// assert_eq!(powi_f64(-1.0, i32::MIN), 1.0);
/// ```
#[inline]
#[must_use]
pub fn powi_f64(x: f64, exp: i32) -> f64 {
    match exp {
        0 => 1.0,
        1 => PowiOneF64Op.eval(ScalarF64(x)).0,
        -1 => PowiNegOneF64Op.eval(ScalarF64(x)).0,
        2 => PowiTwoF64Op.eval(ScalarF64(x)).0,
        -2 => PowiNegTwoF64Op.eval(ScalarF64(x)).0,
        3 => PowiThreeF64Op.eval(ScalarF64(x)).0,
        4 => PowiFourF64Op.eval(ScalarF64(x)).0,
        e if e > 0 => {
            PowiPosF64Op {
                n: e.unsigned_abs(),
            }
            .eval(ScalarF64(x))
            .0
        }
        e => {
            PowiNegF64Op {
                n: e.unsigned_abs(),
            }
            .eval(ScalarF64(x))
            .0
        }
    }
}

/// Compute `x^exp` for an `f32` base and signed 32-bit integer exponent in pure Rust
/// (`0` OS-`libm` calls).
///
/// Exact (`0.0 ULP`) for `exp in {0, 1}`, `<= 0.5 ULP` for `exp in {-1, 2}`, and bounded
/// by `O(|exp|)` ULPs via binary squaring with extreme-scale negative-exponent rescue.
/// For `< 1.0 ULP` accuracy on large `|exp|`, prefer [`crate::pow_scalar_f32_into`].
///
/// # Examples
///
/// ```
/// use linearspan_vml::powi_f32;
///
/// assert_eq!(powi_f32(f32::NAN, 0), 1.0);
/// assert_eq!(powi_f32(2.0, 10), 1024.0);
/// assert_eq!(powi_f32(2.0, -149), f32::from_bits(1));
/// assert_eq!(powi_f32(-1.0, i32::MIN), 1.0);
/// ```
#[inline]
#[must_use]
pub fn powi_f32(x: f32, exp: i32) -> f32 {
    match exp {
        0 => 1.0,
        1 => PowiOneF32Op.eval(ScalarF32(x)).0,
        -1 => PowiNegOneF32Op.eval(ScalarF32(x)).0,
        2 => PowiTwoF32Op.eval(ScalarF32(x)).0,
        -2 => PowiNegTwoF32Op.eval(ScalarF32(x)).0,
        3 => PowiThreeF32Op.eval(ScalarF32(x)).0,
        4 => PowiFourF32Op.eval(ScalarF32(x)).0,
        e if e > 0 => {
            PowiPosF32Op {
                n: e.unsigned_abs(),
            }
            .eval(ScalarF32(x))
            .0
        }
        e => {
            PowiNegF32Op {
                n: e.unsigned_abs(),
            }
            .eval(ScalarF32(x))
            .0
        }
    }
}

/// Compute `base[i]^exp` for a broadcast `i32` exponent and write results into `dst`
/// (`0` OS-`libm` calls, `0`-ULP cross-ISA bitwise parity with [`powi_f64`]).
///
/// Exact (`0.0 ULP`) for `exp in {0, 1}`, `<= 0.5 ULP` for `exp in {-1, 2}`, and bounded
/// by `O(|exp|)` ULPs via binary squaring with extreme-scale negative-exponent rescue.
/// For `< 1.0 ULP` accuracy on large `|exp|`, prefer [`crate::pow_scalar_f64_into`].
///
/// # Errors
///
/// Returns [`crate::VmlError::LengthMismatch`] without modifying `dst` if
/// `base.len() != dst.len()`.
///
/// # Examples
///
/// ```
/// use linearspan_vml::powi_scalar_f64_into;
///
/// let base = [-2.0_f64, 0.5, 3.0];
/// let mut dst = [0.0_f64; 3];
/// powi_scalar_f64_into(&base, 3, &mut dst)?;
/// assert_eq!(dst, [-8.0, 0.125, 27.0]);
/// # Ok::<(), linearspan_vml::VmlError>(())
/// ```
#[inline]
pub fn powi_scalar_f64_into(base: &[f64], exp: i32, dst: &mut [f64]) -> Result<()> {
    check_len(base.len(), dst.len())?;
    match exp {
        0 => dst.fill(1.0),
        1 => dispatch_f64_into(base, dst, PowiOneF64Op),
        -1 => dispatch_f64_into(base, dst, PowiNegOneF64Op),
        2 => dispatch_f64_into(base, dst, PowiTwoF64Op),
        -2 => dispatch_f64_into(base, dst, PowiNegTwoF64Op),
        3 => dispatch_f64_into(base, dst, PowiThreeF64Op),
        4 => dispatch_f64_into(base, dst, PowiFourF64Op),
        e if e > 0 => dispatch_f64_into(
            base,
            dst,
            PowiPosF64Op {
                n: e.unsigned_abs(),
            },
        ),
        e => dispatch_f64_into(
            base,
            dst,
            PowiNegF64Op {
                n: e.unsigned_abs(),
            },
        ),
    }
    Ok(())
}

/// Compute `base[i]^exp` in place for each `f64` element and a broadcast `i32` exponent
/// (`0` OS-`libm` calls, `0`-ULP cross-ISA bitwise parity with [`powi_f64`]).
///
/// # Examples
///
/// ```
/// use linearspan_vml::powi_scalar_f64_in_place;
///
/// let mut base = [2.0_f64, 4.0, -0.5];
/// powi_scalar_f64_in_place(&mut base, -2);
/// assert_eq!(base, [0.25, 0.0625, 4.0]);
/// ```
#[inline]
pub fn powi_scalar_f64_in_place(base: &mut [f64], exp: i32) {
    match exp {
        0 => base.fill(1.0),
        1 => dispatch_f64_in_place(base, PowiOneF64Op),
        -1 => dispatch_f64_in_place(base, PowiNegOneF64Op),
        2 => dispatch_f64_in_place(base, PowiTwoF64Op),
        -2 => dispatch_f64_in_place(base, PowiNegTwoF64Op),
        3 => dispatch_f64_in_place(base, PowiThreeF64Op),
        4 => dispatch_f64_in_place(base, PowiFourF64Op),
        e if e > 0 => dispatch_f64_in_place(
            base,
            PowiPosF64Op {
                n: e.unsigned_abs(),
            },
        ),
        e => dispatch_f64_in_place(
            base,
            PowiNegF64Op {
                n: e.unsigned_abs(),
            },
        ),
    }
}

/// Compute `base[i]^exp` for a broadcast `i32` exponent and write results into `dst`
/// (`0` OS-`libm` calls, `0`-ULP cross-ISA bitwise parity with [`powi_f32`]).
///
/// Exact (`0.0 ULP`) for `exp in {0, 1}`, `<= 0.5 ULP` for `exp in {-1, 2}`, and bounded
/// by `O(|exp|)` ULPs via binary squaring with extreme-scale negative-exponent rescue.
/// For `< 1.0 ULP` accuracy on large `|exp|`, prefer [`crate::pow_scalar_f32_into`].
///
/// # Errors
///
/// Returns [`crate::VmlError::LengthMismatch`] without modifying `dst` if
/// `base.len() != dst.len()`.
///
/// # Examples
///
/// ```
/// use linearspan_vml::powi_scalar_f32_into;
///
/// let base = [-2.0_f32, 0.5, 3.0];
/// let mut dst = [0.0_f32; 3];
/// powi_scalar_f32_into(&base, 3, &mut dst)?;
/// assert_eq!(dst, [-8.0, 0.125, 27.0]);
/// # Ok::<(), linearspan_vml::VmlError>(())
/// ```
#[inline]
pub fn powi_scalar_f32_into(base: &[f32], exp: i32, dst: &mut [f32]) -> Result<()> {
    check_len(base.len(), dst.len())?;
    match exp {
        0 => dst.fill(1.0),
        1 => dispatch_f32_into(base, dst, PowiOneF32Op),
        -1 => dispatch_f32_into(base, dst, PowiNegOneF32Op),
        2 => dispatch_f32_into(base, dst, PowiTwoF32Op),
        -2 => dispatch_f32_into(base, dst, PowiNegTwoF32Op),
        3 => dispatch_f32_into(base, dst, PowiThreeF32Op),
        4 => dispatch_f32_into(base, dst, PowiFourF32Op),
        e if e > 0 => dispatch_f32_into(
            base,
            dst,
            PowiPosF32Op {
                n: e.unsigned_abs(),
            },
        ),
        e => dispatch_f32_into(
            base,
            dst,
            PowiNegF32Op {
                n: e.unsigned_abs(),
            },
        ),
    }
    Ok(())
}

/// Compute `base[i]^exp` in place for each `f32` element and a broadcast `i32` exponent
/// (`0` OS-`libm` calls, `0`-ULP cross-ISA bitwise parity with [`powi_f32`]).
///
/// # Examples
///
/// ```
/// use linearspan_vml::powi_scalar_f32_in_place;
///
/// let mut base = [2.0_f32, 4.0, -0.5];
/// powi_scalar_f32_in_place(&mut base, -2);
/// assert_eq!(base, [0.25, 0.0625, 4.0]);
/// ```
#[inline]
pub fn powi_scalar_f32_in_place(base: &mut [f32], exp: i32) {
    match exp {
        0 => base.fill(1.0),
        1 => dispatch_f32_in_place(base, PowiOneF32Op),
        -1 => dispatch_f32_in_place(base, PowiNegOneF32Op),
        2 => dispatch_f32_in_place(base, PowiTwoF32Op),
        -2 => dispatch_f32_in_place(base, PowiNegTwoF32Op),
        3 => dispatch_f32_in_place(base, PowiThreeF32Op),
        4 => dispatch_f32_in_place(base, PowiFourF32Op),
        e if e > 0 => dispatch_f32_in_place(
            base,
            PowiPosF32Op {
                n: e.unsigned_abs(),
            },
        ),
        e => dispatch_f32_in_place(
            base,
            PowiNegF32Op {
                n: e.unsigned_abs(),
            },
        ),
    }
}
