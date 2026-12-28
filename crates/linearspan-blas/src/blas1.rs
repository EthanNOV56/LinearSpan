//! Level-1 BLAS vector kernels (`f64` first-class, checked elementwise and weighted operations,
//! widening `f32 -> f64` helpers, runtime FMA dispatch, SIMD multi-lane EFT accumulators, and
//! L1d-conflict-free bidirectional blocked tile transpose and `RowMajor <-> STb` pack/unpack).

mod eft;
mod reduce;
mod transpose;

pub use eft::{dd_add_lanes_in_place, dd_add_sq_lanes_in_place};
pub use reduce::{
    asum, compensated_dot, dot, dot_f32, dot_gradual, nrm2, sum, sum_f32_to_f64, weighted_dot,
};
#[doc(hidden)]
pub use reduce::{dot_4way, ordered_dot};
pub use transpose::{
    l1d_tile_row_stride, pack_row_major_to_stb_tile, transpose_tile_col_to_row,
    transpose_tile_col_to_row_widening, transpose_tile_row_to_col,
    transpose_tile_row_to_col_widening, unpack_stb_tile_to_row_major,
};

use linearspan_core::{Error, Result};

/// Execute a safe closure `f` inside a runtime-dispatched hardware-FMA target-feature frame
/// (`avx2,fma` on `x86_64`, `neon` on `aarch64`, or direct scalar execution on other targets and
/// `--no-default-features` builds).
///
/// Portable builds without `-C target-cpu=native` normally lower `f64::mul_add` / `f32::mul_add`
/// to `libm`'s software `fma` call. Wrapping a hot numeric loop in `with_fma` lets LLVM emit
/// single-cycle hardware FMA instructions (`vfmadd*` / `fmadd`) while keeping solver crates 100%
/// `#![forbid(unsafe_code)]`.
///
/// # Compiler-Boundary Guarantees
///
/// 1. **Single-Execution & `0`-ULP Value Invariance:** `f` executes strictly once. Because
///    `f64::mul_add` and `f32::mul_add` are IEEE-754 single-rounded on every target, `with_fma`
///    never alters output bits (`--no-default-features == AVX2+FMA == NEON`), and unfused
///    `+`, `-`, `*`, `/` operators are never auto-contracted into FMA.
/// 2. **`#[target_feature]` Inlining Boundary Rule:** Hardware FMA lowering applies **only** to
///    code inlined into `with_fma`'s `#[target_feature]` frame. Hoist `with_fma` outside hot
///    loops, pass concrete closures (never `fn` pointers or `dyn FnOnce`), and annotate helper
///    functions called inside `f` with `#[inline(always)]` (LLVM blocks plain `#[inline]` across
///    target-feature mismatches).
/// 3. **Zero-Allocation & Safety/Unwind Transparency:** Performs strictly `0` heap allocations,
///    uses an atomic-cached runtime CPUID probe (~1 predicted branch), imposes zero pointer or
///    alignment preconditions on safe closures, and propagates panics transparently.
///
/// # Dispatch Scope & Escape Hatch (`pulp` / `multiversion`)
///
/// On `x86_64`, `with_fma` intentionally dispatches only to `avx2,fma` (never AVX-512) to avoid
/// 3× closure monomorphization bloat, Skylake-SP heavy-license frequency downclocking on
/// arbitrary-length user closures, and silent `VF=4` vs `VF=8` autovectorization drift.
/// Downstream callers needing explicit multi-ISA SIMD vectorization or AVX-512 closure
/// multiversioning should use `pulp` or `multiversion` directly.
///
/// # Examples
///
/// ## 1. Hoisted FMA fusion with an `#[inline(always)]` helper
///
/// ```
/// use linearspan_blas::with_fma;
///
/// #[inline(always)]
/// fn horner_step(acc: f64, x: f64, c: f64) -> f64 {
///     acc.mul_add(x, c)
/// }
///
/// let coeffs = [2.0_f64, -3.5, 1.25, 4.0];
/// let x = 1.5_f64;
/// let y = with_fma(
///     #[inline(always)]
///     || {
///         let mut acc = 0.0;
///         for &c in &coeffs {
///             acc = horner_step(acc, x, c);
///         }
///         acc
///     },
/// );
/// assert_eq!(y, 4.75);
/// ```
///
/// ## 2. Branchless `NaN`-masked FMA update
///
/// ```
/// use linearspan_blas::with_fma;
///
/// #[inline(always)]
/// fn masked_fnma(x: f64, c: f64, y: f64) -> f64 {
///     let mask = u64::MAX.wrapping_mul(u64::from(x == 0.0));
///     let updated = (-x).mul_add(c, y);
///     f64::from_bits((mask & y.to_bits()) | (!mask & updated.to_bits()))
/// }
///
/// let out = with_fma(
///     #[inline(always)]
///     || [masked_fnma(0.0, f64::NAN, -0.0), masked_fnma(2.0, 3.0, 10.0)],
/// );
/// assert_eq!(out[0].to_bits(), (-0.0_f64).to_bits());
/// assert_eq!(out[1], 4.0);
/// ```
///
/// ## 3. Deterministic 4-way FMA accumulation
///
/// ```
/// use linearspan_blas::with_fma;
///
/// let a = [1.0_f64, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0];
/// let b = [0.5_f64; 9];
/// let dot = with_fma(
///     #[inline(always)]
///     || {
///         let (ca, ra) = a.as_chunks::<4>();
///         let (cb, rb) = b.as_chunks::<4>();
///         let mut s = [0.0_f64; 4];
///         for (va, vb) in ca.iter().zip(cb.iter()) {
///             for lane in 0..4 {
///                 s[lane] = va[lane].mul_add(vb[lane], s[lane]);
///             }
///         }
///         let mut rem = 0.0;
///         for (&x, &y) in ra.iter().zip(rb.iter()) {
///             rem = x.mul_add(y, rem);
///         }
///         ((s[0] + s[1]) + (s[2] + s[3])) + rem
///     },
/// );
/// assert_eq!(dot, 22.5);
/// ```
#[inline]
pub fn with_fma<R>(f: impl FnOnce() -> R) -> R {
    crate::simd::with_fma(f)
}

/// Execute a safe closure `f` inside the widest runtime-supported SIMD + hardware-FMA
/// target-feature frame (`avx512f,avx512dq,avx512vl,fma` -> `avx2,fma` on `x86_64`,
/// `neon` on `aarch64`, or direct scalar execution on other targets and
/// `--no-default-features` builds).
///
/// Unlike [`with_fma`], which intentionally stops at `avx2,fma` on `x86_64` to keep
/// closure monomorphization lean and avoid `VF=4` vs `VF=8` autovectorization drift on
/// short or scalar-FMA loops, `with_simd` opts into AVX-512 code generation when the
/// host supports `avx512f + avx512dq + avx512vl + fma`.
///
/// # Compiler-Boundary Guarantees
///
/// 1. **Single-Execution & Unwind Transparency:** `f` executes strictly once with zero
///    heap allocations, an atomic-cached runtime CPUID probe (~1 predicted branch), zero
///    pointer or alignment preconditions on safe closures, and transparent panic unwinding.
/// 2. **Closure Inlining Rule:** Target-feature codegen applies **only** to code inlined
///    into `with_simd`'s `#[target_feature]` frame. Hoist `with_simd` outside hot loops,
///    annotate the closure and helpers called inside it with `#[inline(always)]`, and pass
///    concrete closures rather than `fn` pointers or `dyn FnOnce`.
/// 3. **Determinism Note:** Elementwise and explicit-lane FMA loops (`f64::mul_add`) remain
///    `0`-ULP identical across ISAs; avoid relying on compiler auto-reassociation of plain
///    reductions if bitwise cross-ISA parity is required.
///
/// # Examples
///
/// ```
/// use linearspan_blas::with_simd;
///
/// let xs = [1.0_f64, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
/// let out = with_simd(
///     #[inline(always)]
///     || xs.map(|x| x.mul_add(2.0, 1.0)),
/// );
/// assert_eq!(out, [3.0, 5.0, 7.0, 9.0, 11.0, 13.0, 15.0, 17.0]);
/// ```
#[inline]
pub fn with_simd<R>(f: impl FnOnce() -> R) -> R {
    crate::simd::with_simd(f)
}

/// Internal equal-length `y <- alpha * x + y` using 4-way `f64::mul_add`.
///
/// Caller must ensure `x.len() == y.len()`.
#[inline]
pub(crate) fn axpy_slice(alpha: f64, x: &[f64], y: &mut [f64]) {
    if alpha == 0.0 || x.is_empty() {
        return;
    }
    if x.len() < SHORT_BLAS1_MAX && crate::simd::try_axpy_short_simd(alpha, x, y) {
        return;
    }
    crate::simd::axpy_dispatch(alpha, x, y);
}

/// Update `y` in place via $y \leftarrow \alpha x + y$ using 4-way `f64::mul_add`.
///
/// When `alpha == 0.0`, returns immediately without reading `x` or modifying `y`
/// (standard BLAS `daxpy` semantics).
///
/// # Errors
///
/// Returns [`Error::DimensionMismatch`] if `x.len() != y.len()`.
#[inline]
pub fn axpy(alpha: f64, x: &[f64], y: &mut [f64]) -> Result<()> {
    check_len2(x.len(), y.len(), "axpy vector length")?;
    axpy_slice(alpha, x, y);
    Ok(())
}

/// Scale `x` in place via $x \leftarrow \alpha x$.
///
/// When `alpha == 1.0`, returns immediately without touching `x`.
#[inline]
pub fn scal(alpha: f64, x: &mut [f64]) {
    if alpha == 1.0 {
        return;
    }
    crate::simd::scal_dispatch(alpha, x);
}

// Exponents strictly below 2046 (|v| < 2^1023, i.e. <= f64::MAX / 2) guarantee finite operands
// whose sum or difference cannot exceed f64::MAX. Exponents strictly below 1534 (|v| < 2^511)
// guarantee finite operands whose pairwise product satisfies |u * v| < 2^1022 <= f64::MAX / 2.
// Exponents strictly below 1917 (|alpha| < 2^894) combined with finite f32 (|x| < 2^128) and
// |y| < 2^1023 guarantee |alpha * f64(x) + y| < 2^1022 + 2^1023 < f64::MAX.
const ADD_SAFE_EXP_LIMIT: u64 = 2046_u64 << 52;
const MUL_SAFE_EXP_LIMIT: u64 = (1023 + 511) << 52;
const AXPY_F32_ALPHA_SAFE_LIMIT: u64 = 1917_u64 << 52;
const SHORT_BLAS1_MAX: usize = 16;
const ABS_BITS: u64 = 0x7fff_ffff_ffff_ffff;
const FINITE_ADD: u64 = 0x0010_0000_0000_0000;
const SIGN_BIT: u64 = 0x8000_0000_0000_0000;

#[inline(always)]
const fn finite_bad_bit(r: f64) -> u64 {
    (r.to_bits() & ABS_BITS).wrapping_add(FINITE_ADD)
}

#[inline(always)]
fn short_binary_into<const SUB: bool>(dst: &mut [f64], a: &[f64], b: &[f64]) -> bool {
    let n = dst.len();
    if n == 0 {
        return true;
    }
    if n <= 4 {
        let mut tmp = [0.0_f64; 4];
        let mut bad = 0_u64;
        for ((d, &u), &v) in tmp[..n].iter_mut().zip(a).zip(b) {
            let r = if SUB { u - v } else { u + v };
            *d = r;
            bad |= finite_bad_bit(r);
        }
        if (bad & SIGN_BIT) == 0 {
            dst.copy_from_slice(&tmp[..n]);
            return true;
        }
        return false;
    }
    let mut tmp = [0.0_f64; SHORT_BLAS1_MAX];
    let mut bad = 0_u64;
    let ((ca, ra), (cb, rb), (ct, rt)) = (
        a.as_chunks::<4>(),
        b.as_chunks::<4>(),
        tmp[..n].as_chunks_mut::<4>(),
    );
    for ((d, u), v) in ct.iter_mut().zip(ca).zip(cb) {
        for ((dk, &uk), &vk) in d.iter_mut().zip(u).zip(v) {
            let r = if SUB { uk - vk } else { uk + vk };
            *dk = r;
            bad |= finite_bad_bit(r);
        }
    }
    for ((d, &u), &v) in rt.iter_mut().zip(ra).zip(rb) {
        let r = if SUB { u - v } else { u + v };
        *d = r;
        bad |= finite_bad_bit(r);
    }
    if (bad & SIGN_BIT) == 0 {
        dst.copy_from_slice(&tmp[..n]);
        true
    } else {
        false
    }
}

#[inline(always)]
fn short_binary_in_place<const SUB: bool>(dst: &mut [f64], rhs: &[f64]) -> bool {
    let n = dst.len();
    if n == 0 {
        return true;
    }
    if n <= 4 {
        let mut tmp = [0.0_f64; 4];
        let mut bad = 0_u64;
        for ((d, &u), &v) in tmp[..n].iter_mut().zip(dst.iter()).zip(rhs) {
            let r = if SUB { u - v } else { u + v };
            *d = r;
            bad |= finite_bad_bit(r);
        }
        if (bad & SIGN_BIT) == 0 {
            dst.copy_from_slice(&tmp[..n]);
            return true;
        }
        return false;
    }
    let mut tmp = [0.0_f64; SHORT_BLAS1_MAX];
    let mut bad = 0_u64;
    let ((cd, rd), (cr, rr), (ct, rt)) = (
        dst.as_chunks::<4>(),
        rhs.as_chunks::<4>(),
        tmp[..n].as_chunks_mut::<4>(),
    );
    for ((t, u), v) in ct.iter_mut().zip(cd).zip(cr) {
        for ((tk, &uk), &vk) in t.iter_mut().zip(u).zip(v) {
            let r = if SUB { uk - vk } else { uk + vk };
            *tk = r;
            bad |= finite_bad_bit(r);
        }
    }
    for ((t, &u), &v) in rt.iter_mut().zip(rd).zip(rr) {
        let r = if SUB { u - v } else { u + v };
        *t = r;
        bad |= finite_bad_bit(r);
    }
    if (bad & SIGN_BIT) == 0 {
        dst.copy_from_slice(&tmp[..n]);
        true
    } else {
        false
    }
}

#[inline(always)]
fn short_scale_into(dst: &mut [f64], alpha: f64, x: &[f64]) -> bool {
    let n = dst.len();
    if n <= 4 {
        let mut tmp = [0.0_f64; 4];
        let mut bad = 0_u64;
        for (d, &u) in tmp[..n].iter_mut().zip(x) {
            let r = alpha * u;
            *d = r;
            bad |= finite_bad_bit(r);
        }
        if (bad & SIGN_BIT) == 0 {
            dst.copy_from_slice(&tmp[..n]);
            return true;
        }
        return false;
    }
    let mut tmp = [0.0_f64; SHORT_BLAS1_MAX];
    let mut bad = 0_u64;
    let ((cx, rx), (ct, rt)) = (x.as_chunks::<4>(), tmp[..n].as_chunks_mut::<4>());
    for (d, u) in ct.iter_mut().zip(cx) {
        for (dk, &uk) in d.iter_mut().zip(u) {
            let r = alpha * uk;
            *dk = r;
            bad |= finite_bad_bit(r);
        }
    }
    for (d, &u) in rt.iter_mut().zip(rx) {
        let r = alpha * u;
        *d = r;
        bad |= finite_bad_bit(r);
    }
    if (bad & SIGN_BIT) == 0 {
        dst.copy_from_slice(&tmp[..n]);
        true
    } else {
        false
    }
}

#[inline(always)]
fn short_hadamard_into(dst: &mut [f64], a: &[f64], b: &[f64]) -> bool {
    let n = dst.len();
    if n == 0 {
        return true;
    }
    if n <= 4 {
        let mut tmp = [0.0_f64; 4];
        let mut bad = 0_u64;
        for ((d, &u), &v) in tmp[..n].iter_mut().zip(a).zip(b) {
            let r = u * v;
            *d = r;
            bad |= finite_bad_bit(r);
        }
        if (bad & SIGN_BIT) == 0 {
            dst.copy_from_slice(&tmp[..n]);
            return true;
        }
        return false;
    }
    let mut tmp = [0.0_f64; SHORT_BLAS1_MAX];
    let mut bad = 0_u64;
    let ((ca, ra), (cb, rb), (ct, rt)) = (
        a.as_chunks::<4>(),
        b.as_chunks::<4>(),
        tmp[..n].as_chunks_mut::<4>(),
    );
    for ((d, u), v) in ct.iter_mut().zip(ca).zip(cb) {
        for ((dk, &uk), &vk) in d.iter_mut().zip(u).zip(v) {
            let r = uk * vk;
            *dk = r;
            bad |= finite_bad_bit(r);
        }
    }
    for ((d, &u), &v) in rt.iter_mut().zip(ra).zip(rb) {
        let r = u * v;
        *d = r;
        bad |= finite_bad_bit(r);
    }
    if (bad & SIGN_BIT) == 0 {
        dst.copy_from_slice(&tmp[..n]);
        true
    } else {
        false
    }
}

#[inline(always)]
fn short_xpby_beta_zero(x: &[f64], y: &mut [f64]) -> bool {
    let mut bad = 0_u64;
    for &xi in x {
        bad |= finite_bad_bit(xi);
    }
    if (bad & SIGN_BIT) == 0 {
        y.copy_from_slice(x);
        true
    } else {
        false
    }
}

#[inline(always)]
fn short_xpby_scalar(x: &[f64], beta: f64, y: &mut [f64]) -> bool {
    let n = x.len();
    let mut tmp = [0.0_f64; SHORT_BLAS1_MAX];
    let bad = with_fma(
        #[inline(always)]
        || {
            let mut bad = 0_u64;
            for ((d, &xi), &yi) in tmp[..n].iter_mut().zip(x).zip(y.iter()) {
                let r = beta.mul_add(yi, xi);
                *d = r;
                bad |= finite_bad_bit(r);
            }
            bad
        },
    );
    if (bad & SIGN_BIT) == 0 {
        y.copy_from_slice(&tmp[..n]);
        true
    } else {
        false
    }
}

#[inline(always)]
const fn add_safe(v: f64) -> bool {
    (v.to_bits() & (u64::MAX >> 1)) < ADD_SAFE_EXP_LIMIT
}

#[inline(always)]
const fn mul_safe(v: f64) -> bool {
    (v.to_bits() & (u64::MAX >> 1)) < MUL_SAFE_EXP_LIMIT
}

#[inline(always)]
const fn axpy_f32_alpha_safe(alpha: f64) -> bool {
    (alpha.to_bits() & (u64::MAX >> 1)) < AXPY_F32_ALPHA_SAFE_LIMIT
}

#[inline(always)]
const fn f32_finite_bits(v: f32) -> bool {
    (v.to_bits() << 1) < 0xff00_0000
}

#[cold]
#[inline(never)]
fn err_dim_mismatch(context: &'static str, expected: usize, actual: usize) -> Error {
    Error::DimensionMismatch {
        context: context.to_owned(),
        expected,
        actual,
    }
}

#[cold]
#[inline(never)]
fn err_non_finite(name: &'static str, index: usize) -> Error {
    Error::NonFiniteInput {
        name: name.to_owned(),
        index,
    }
}

#[cold]
#[inline(never)]
fn err_instability(detail: &'static str) -> Error {
    Error::NumericalInstability {
        detail: detail.to_owned(),
    }
}

#[inline(always)]
fn check_len2(expected: usize, actual: usize, context: &'static str) -> Result<()> {
    if expected != actual {
        return Err(err_dim_mismatch(context, expected, actual));
    }
    Ok(())
}

#[inline(always)]
fn check_len3(
    dst_len: usize,
    a_len: usize,
    b_len: usize,
    in_ctx: &'static str,
    dst_ctx: &'static str,
) -> Result<()> {
    if a_len != b_len {
        return Err(err_dim_mismatch(in_ctx, a_len, b_len));
    }
    if dst_len != a_len {
        return Err(err_dim_mismatch(dst_ctx, a_len, dst_len));
    }
    Ok(())
}

#[cold]
#[inline(never)]
fn preflight_binary(
    a_name: &'static str,
    a: &[f64],
    b_name: &'static str,
    b: &[f64],
    detail: &'static str,
    op: impl Fn(f64, f64) -> f64,
) -> Result<()> {
    linearspan_core::validate_finite_slice_named(a_name, a)?;
    linearspan_core::validate_finite_slice_named(b_name, b)?;
    if !a.iter().zip(b).all(|(&u, &v)| op(u, v).is_finite()) {
        return Err(err_instability(detail));
    }
    Ok(())
}

#[cfg(not(all(feature = "simd", target_arch = "aarch64")))]
#[inline(always)]
fn binary_slices_scalar<const SUB: bool>(dst: &mut [f64], a: &[f64], b: &[f64]) {
    let n = dst.len().min(a.len()).min(b.len());
    let (cd, rd) = dst[..n].as_chunks_mut::<4>();
    let (ca, ra) = a[..n].as_chunks::<4>();
    let (cb, rb) = b[..n].as_chunks::<4>();
    for ((d, x), y) in cd.iter_mut().zip(ca).zip(cb) {
        if SUB {
            d[0] = x[0] - y[0];
            d[1] = x[1] - y[1];
            d[2] = x[2] - y[2];
            d[3] = x[3] - y[3];
        } else {
            d[0] = x[0] + y[0];
            d[1] = x[1] + y[1];
            d[2] = x[2] + y[2];
            d[3] = x[3] + y[3];
        }
    }
    for ((d, &x), &y) in rd.iter_mut().zip(ra).zip(rb) {
        *d = if SUB { x - y } else { x + y };
    }
}

#[cfg(not(all(feature = "simd", target_arch = "aarch64")))]
#[inline(always)]
fn binary_in_place_scalar<const SUB: bool>(dst: &mut [f64], rhs: &[f64]) {
    let n = dst.len().min(rhs.len());
    let (cd, rd) = dst[..n].as_chunks_mut::<4>();
    let (cr, rr) = rhs[..n].as_chunks::<4>();
    for (d, r) in cd.iter_mut().zip(cr) {
        if SUB {
            d[0] -= r[0];
            d[1] -= r[1];
            d[2] -= r[2];
            d[3] -= r[3];
        } else {
            d[0] += r[0];
            d[1] += r[1];
            d[2] += r[2];
            d[3] += r[3];
        }
    }
    for (d, &r) in rd.iter_mut().zip(rr) {
        if SUB {
            *d -= r;
        } else {
            *d += r;
        }
    }
}

#[cfg(not(all(feature = "simd", target_arch = "aarch64")))]
#[inline(always)]
fn scale_slices_scalar(dst: &mut [f64], alpha: f64, x: &[f64]) {
    let n = dst.len().min(x.len());
    let (cd, rd) = dst[..n].as_chunks_mut::<4>();
    let (cx, rx) = x[..n].as_chunks::<4>();
    for (d, vx) in cd.iter_mut().zip(cx) {
        d[0] = alpha * vx[0];
        d[1] = alpha * vx[1];
        d[2] = alpha * vx[2];
        d[3] = alpha * vx[3];
    }
    for (d, &v) in rd.iter_mut().zip(rx) {
        *d = alpha * v;
    }
}

#[cfg(not(all(feature = "simd", target_arch = "aarch64")))]
#[inline(always)]
fn hadamard_slices_scalar(dst: &mut [f64], a: &[f64], b: &[f64]) {
    let n = dst.len().min(a.len()).min(b.len());
    let (cd, rd) = dst[..n].as_chunks_mut::<4>();
    let (ca, ra) = a[..n].as_chunks::<4>();
    let (cb, rb) = b[..n].as_chunks::<4>();
    for ((d, ua), vb) in cd.iter_mut().zip(ca).zip(cb) {
        d[0] = ua[0] * vb[0];
        d[1] = ua[1] * vb[1];
        d[2] = ua[2] * vb[2];
        d[3] = ua[3] * vb[3];
    }
    for ((d, &u), &v) in rd.iter_mut().zip(ra).zip(rb) {
        *d = u * v;
    }
}

#[cold]
#[inline(never)]
fn vec_binary_in_place_slow<const SUB: bool>(dst: &mut [f64], rhs: &[f64]) -> Result<()> {
    let detail = if SUB {
        "vec_sub_in_place entry overflows f64"
    } else {
        "vec_add_in_place entry overflows f64"
    };
    preflight_binary("dst", dst, "rhs", rhs, detail, |d, r| {
        if SUB { d - r } else { d + r }
    })?;
    crate::simd::add_sub_in_place_dispatch::<SUB>(dst, rhs);
    Ok(())
}

#[cold]
#[inline(never)]
fn vec_binary_into_slow<const SUB: bool>(dst: &mut [f64], a: &[f64], b: &[f64]) -> Result<()> {
    let detail = if SUB {
        "vec_sub_into entry overflows f64"
    } else {
        "vec_add_into entry overflows f64"
    };
    preflight_binary(
        "a",
        a,
        "b",
        b,
        detail,
        |u, v| {
            if SUB { u - v } else { u + v }
        },
    )?;
    if SUB {
        crate::simd::sub_slices_dispatch(dst, a, b);
    } else {
        crate::simd::add_slices_dispatch(dst, a, b);
    }
    Ok(())
}

#[cold]
#[inline(never)]
fn scale_into_slow(dst: &mut [f64], alpha: f64, x: &[f64]) -> Result<()> {
    if !alpha.is_finite() {
        return Err(err_non_finite("alpha", 0));
    }
    linearspan_core::validate_finite_slice_named("x", x)?;
    if !x.iter().all(|&v| (alpha * v).is_finite()) {
        return Err(err_instability("scale_into entry overflows f64"));
    }
    crate::simd::scale_slices_dispatch(dst, alpha, x);
    Ok(())
}

#[cold]
#[inline(never)]
fn hadamard_mul_into_slow(dst: &mut [f64], a: &[f64], b: &[f64]) -> Result<()> {
    preflight_binary(
        "a",
        a,
        "b",
        b,
        "hadamard_mul_into entry overflows f64",
        |u, v| u * v,
    )?;
    crate::simd::hadamard_slices_dispatch(dst, a, b);
    Ok(())
}

#[cold]
#[inline(never)]
fn find_first_non_finite_x(x: &[f64]) -> Result<Option<usize>> {
    for (i, &v) in x.iter().enumerate() {
        if !v.is_finite() {
            return Err(err_non_finite("x", i));
        }
    }
    Err(err_non_finite("x", 0))
}

#[cold]
#[inline(never)]
fn xpby_beta_zero(x: &[f64], y: &mut [f64]) -> Result<()> {
    linearspan_core::validate_finite_slice_named("x", x)?;
    y.copy_from_slice(x);
    Ok(())
}

#[cold]
#[inline(never)]
fn xpby_slow(x: &[f64], beta: f64, y: &mut [f64]) -> Result<()> {
    if !beta.is_finite() {
        return Err(err_non_finite("beta", 0));
    }
    preflight_xpby(x, beta, y)?;
    crate::simd::xpby_slices_dispatch(x, beta, y);
    Ok(())
}

#[inline(always)]
fn vec_binary_in_place_impl<const SUB: bool>(
    dst: &mut [f64],
    rhs: &[f64],
    context: &'static str,
) -> Result<()> {
    check_len2(dst.len(), rhs.len(), context)?;
    if dst.len() < SHORT_BLAS1_MAX {
        return if short_binary_in_place::<SUB>(dst, rhs) {
            Ok(())
        } else {
            vec_binary_in_place_slow::<SUB>(dst, rhs)
        };
    }
    if let Some(ok) = crate::simd::try_checked_binary_in_place_simd::<SUB>(dst, rhs) {
        return if ok {
            Ok(())
        } else {
            vec_binary_in_place_slow::<SUB>(dst, rhs)
        };
    }
    #[cfg(all(feature = "simd", target_arch = "aarch64"))]
    {
        if !crate::simd::try_slices_exp_lt2_avx2(dst, 2046, rhs, 2046).unwrap_or_else(|| {
            dst.iter()
                .zip(rhs)
                .fold(true, |acc, (&u, &v)| acc & add_safe(u) & add_safe(v))
        }) {
            return vec_binary_in_place_slow::<SUB>(dst, rhs);
        }
        crate::simd::add_sub_in_place_dispatch::<SUB>(dst, rhs);
        Ok(())
    }
    #[cfg(not(all(feature = "simd", target_arch = "aarch64")))]
    {
        let ok = dst
            .iter()
            .zip(rhs)
            .fold(true, |acc, (&u, &v)| acc & add_safe(u) & add_safe(v));
        if !ok {
            return vec_binary_in_place_slow::<SUB>(dst, rhs);
        }
        binary_in_place_scalar::<SUB>(dst, rhs);
        Ok(())
    }
}

#[inline(always)]
fn vec_binary_into_impl<const SUB: bool>(
    dst: &mut [f64],
    a: &[f64],
    b: &[f64],
    in_ctx: &'static str,
    dst_ctx: &'static str,
) -> Result<()> {
    check_len3(dst.len(), a.len(), b.len(), in_ctx, dst_ctx)?;
    if dst.len() < SHORT_BLAS1_MAX {
        return if short_binary_into::<SUB>(dst, a, b) {
            Ok(())
        } else {
            vec_binary_into_slow::<SUB>(dst, a, b)
        };
    }
    if let Some(ok) = crate::simd::try_checked_binary_slices_simd::<SUB>(dst, a, b) {
        return if ok {
            Ok(())
        } else {
            vec_binary_into_slow::<SUB>(dst, a, b)
        };
    }
    #[cfg(all(feature = "simd", target_arch = "aarch64"))]
    {
        if !crate::simd::try_slices_exp_lt2_avx2(a, 2046, b, 2046).unwrap_or_else(|| {
            a.iter()
                .zip(b)
                .fold(true, |acc, (&u, &v)| acc & add_safe(u) & add_safe(v))
        }) {
            return vec_binary_into_slow::<SUB>(dst, a, b);
        }
        if SUB {
            crate::simd::sub_slices_dispatch(dst, a, b);
        } else {
            crate::simd::add_slices_dispatch(dst, a, b);
        }
        Ok(())
    }
    #[cfg(not(all(feature = "simd", target_arch = "aarch64")))]
    {
        let ok = a
            .iter()
            .zip(b)
            .fold(true, |acc, (&u, &v)| acc & add_safe(u) & add_safe(v));
        if !ok {
            return vec_binary_into_slow::<SUB>(dst, a, b);
        }
        binary_slices_scalar::<SUB>(dst, a, b);
        Ok(())
    }
}

/// Add `rhs` into `dst` elementwise in place (`dst[i] += rhs[i]`) using exact IEEE-754 addition.
///
/// Performs pure IEEE-754 addition without FMA contraction so scalar and SIMD builds agree to
/// `0` ULP. All inputs and potential sum overflows are checked before writing so any error leaves
/// `dst` completely unmodified.
///
/// # Errors
///
/// Returns [`Error::DimensionMismatch`] if `dst.len() != rhs.len()`,
/// [`Error::NonFiniteInput`] at the earliest non-finite entry in `dst` then `rhs`,
/// or [`Error::NumericalInstability`] if any `dst[i] + rhs[i]` overflows `f64::MAX`.
#[inline]
pub fn vec_add_in_place(dst: &mut [f64], rhs: &[f64]) -> Result<()> {
    vec_binary_in_place_impl::<false>(dst, rhs, "vec_add_in_place slice length")
}

/// Subtract `rhs` from `dst` elementwise in place (`dst[i] -= rhs[i]`) using exact IEEE-754
/// subtraction.
///
/// Performs pure IEEE-754 subtraction without FMA contraction so scalar and SIMD builds agree to
/// `0` ULP. All inputs and potential difference overflows are checked before writing so any error
/// leaves `dst` completely unmodified.
///
/// # Errors
///
/// Returns [`Error::DimensionMismatch`] if `dst.len() != rhs.len()`,
/// [`Error::NonFiniteInput`] at the earliest non-finite entry in `dst` then `rhs`,
/// or [`Error::NumericalInstability`] if any `dst[i] - rhs[i]` overflows `f64::MAX`.
#[inline]
pub fn vec_sub_in_place(dst: &mut [f64], rhs: &[f64]) -> Result<()> {
    vec_binary_in_place_impl::<true>(dst, rhs, "vec_sub_in_place slice length")
}

/// Write `dst[i] = a[i] + b[i]` using exact IEEE-754 addition without FMA contraction.
///
/// Pre-existing contents of `dst` are ignored on overwrite, and any error leaves `dst`
/// completely unmodified.
///
/// # Errors
///
/// Returns [`Error::DimensionMismatch`] if `a.len() != b.len()` or `dst.len() != a.len()`,
/// [`Error::NonFiniteInput`] at the earliest non-finite entry in `a` then `b`,
/// or [`Error::NumericalInstability`] if any `a[i] + b[i]` overflows `f64::MAX`.
#[inline]
pub fn vec_add_into(dst: &mut [f64], a: &[f64], b: &[f64]) -> Result<()> {
    vec_binary_into_impl::<false>(
        dst,
        a,
        b,
        "vec_add_into input length",
        "vec_add_into destination length",
    )
}

/// Write `dst[i] = a[i] - b[i]` using exact IEEE-754 subtraction without FMA contraction.
///
/// Pre-existing contents of `dst` are ignored on overwrite, and any error leaves `dst`
/// completely unmodified.
///
/// # Errors
///
/// Returns [`Error::DimensionMismatch`] if `a.len() != b.len()` or `dst.len() != a.len()`,
/// [`Error::NonFiniteInput`] at the earliest non-finite entry in `a` then `b`,
/// or [`Error::NumericalInstability`] if any `a[i] - b[i]` overflows `f64::MAX`.
#[inline]
pub fn vec_sub_into(dst: &mut [f64], a: &[f64], b: &[f64]) -> Result<()> {
    vec_binary_into_impl::<true>(
        dst,
        a,
        b,
        "vec_sub_into input length",
        "vec_sub_into destination length",
    )
}

/// Write `dst[i] = alpha * x[i]` with upfront finiteness and overflow validation.
///
/// Pre-existing contents of `dst` are ignored on overwrite, and any error leaves `dst`
/// completely unmodified.
///
/// # Errors
///
/// Returns [`Error::DimensionMismatch`] if `dst.len() != x.len()`,
/// [`Error::NonFiniteInput`] if `alpha` or any entry of `x` is non-finite,
/// or [`Error::NumericalInstability`] if any `alpha * x[i]` overflows `f64::MAX`.
#[inline]
pub fn scale_into(dst: &mut [f64], alpha: f64, x: &[f64]) -> Result<()> {
    check_len2(x.len(), dst.len(), "scale_into slice length")?;
    if x.len() < SHORT_BLAS1_MAX {
        if x.is_empty() {
            return if alpha.is_finite() {
                Ok(())
            } else {
                Err(err_non_finite("alpha", 0))
            };
        }
        return if short_scale_into(dst, alpha, x) {
            Ok(())
        } else {
            scale_into_slow(dst, alpha, x)
        };
    }
    if !mul_safe(alpha) {
        return scale_into_slow(dst, alpha, x);
    }
    if let Some(ok) = crate::simd::try_scale_checked_simd(dst, alpha, x) {
        return if ok {
            Ok(())
        } else {
            scale_into_slow(dst, alpha, x)
        };
    }
    #[cfg(all(feature = "simd", target_arch = "aarch64"))]
    {
        if !crate::simd::try_slice_exp_lt_avx2(x, 1534)
            .unwrap_or_else(|| x.iter().fold(true, |acc, &v| acc & mul_safe(v)))
        {
            return scale_into_slow(dst, alpha, x);
        }
        crate::simd::scale_slices_dispatch(dst, alpha, x);
        Ok(())
    }
    #[cfg(not(all(feature = "simd", target_arch = "aarch64")))]
    {
        let ok = x.iter().fold(true, |acc, &v| acc & mul_safe(v));
        if !ok {
            return scale_into_slow(dst, alpha, x);
        }
        scale_slices_scalar(dst, alpha, x);
        Ok(())
    }
}

/// Write the elementwise Hadamard product `dst[i] = a[i] * b[i]`.
///
/// Pre-existing contents of `dst` are ignored on overwrite, and any error leaves `dst`
/// completely unmodified.
///
/// # Errors
///
/// Returns [`Error::DimensionMismatch`] if `a.len() != b.len()` or `dst.len() != a.len()`,
/// [`Error::NonFiniteInput`] at the earliest non-finite entry in `a` then `b`,
/// or [`Error::NumericalInstability`] if any `a[i] * b[i]` overflows `f64::MAX`.
#[inline]
pub fn hadamard_mul_into(dst: &mut [f64], a: &[f64], b: &[f64]) -> Result<()> {
    check_len3(
        dst.len(),
        a.len(),
        b.len(),
        "hadamard_mul_into input length",
        "hadamard_mul_into destination length",
    )?;
    if dst.len() < SHORT_BLAS1_MAX {
        return if short_hadamard_into(dst, a, b) {
            Ok(())
        } else {
            hadamard_mul_into_slow(dst, a, b)
        };
    }
    if let Some(ok) = crate::simd::try_hadamard_checked_simd(dst, a, b) {
        return if ok {
            Ok(())
        } else {
            hadamard_mul_into_slow(dst, a, b)
        };
    }
    #[cfg(all(feature = "simd", target_arch = "aarch64"))]
    {
        if !crate::simd::try_slices_exp_lt2_avx2(a, 1534, b, 1534).unwrap_or_else(|| {
            a.iter()
                .zip(b)
                .fold(true, |acc, (&u, &v)| acc & mul_safe(u) & mul_safe(v))
        }) {
            return hadamard_mul_into_slow(dst, a, b);
        }
        crate::simd::hadamard_slices_dispatch(dst, a, b);
        Ok(())
    }
    #[cfg(not(all(feature = "simd", target_arch = "aarch64")))]
    {
        let ok = a
            .iter()
            .zip(b)
            .fold(true, |acc, (&u, &v)| acc & mul_safe(u) & mul_safe(v));
        if !ok {
            return hadamard_mul_into_slow(dst, a, b);
        }
        hadamard_slices_scalar(dst, a, b);
        Ok(())
    }
}

/// Return the earliest index maximizing `|x[i]|` (BLAS `idamax`), or `Ok(None)` if `x` is empty.
///
/// Ties in magnitude (`|x[i]| == |x[j]|`) break toward the smallest index.
///
/// # Examples
///
/// ```
/// use linearspan_blas::blas1::argmax_abs;
///
/// assert_eq!(argmax_abs(&[])?, None);
/// assert_eq!(argmax_abs(&[1.0, -4.0, 4.0, -2.0])?, Some(1));
/// # Ok::<(), linearspan_core::Error>(())
/// ```
///
/// # Errors
///
/// Returns [`Error::NonFiniteInput`] at the earliest non-finite entry (`NaN` or `±Inf`) of `x`.
#[inline]
pub fn argmax_abs(x: &[f64]) -> Result<Option<usize>> {
    if x.is_empty() {
        return Ok(None);
    }
    if let Some(res) = crate::simd::try_argmax_abs_simd(x) {
        return res;
    }
    let mut best_idx = 0_usize;
    let mut best_mag = -1_i64;
    for (i, &v) in x.iter().enumerate() {
        let m = (v.to_bits() & (u64::MAX >> 1)) as i64;
        if m > best_mag {
            best_mag = m;
            best_idx = i;
        }
    }
    if best_mag >= 0x7ff0_0000_0000_0000 {
        return find_first_non_finite_x(x);
    }
    Ok(Some(best_idx))
}

/// Update `y` in place via $y \leftarrow x + \beta y$ using fused multiply-add (`beta.mul_add(y[i], x[i])`).
///
/// When `beta == 0.0`, `y` is overwritten directly with `x` after validating `x`, ignoring any
/// pre-existing scratch contents in `y` without multiplying by `0.0`. All errors leave `y`
/// completely unmodified, and scalar and SIMD builds produce `0`-ULP identical results.
///
/// # Examples
///
/// ```
/// use linearspan_blas::blas1::xpby;
///
/// let mut y = [2.0, -4.0, 6.0];
/// xpby(&[1.0, 3.0, -1.0], 0.5, &mut y)?;
/// assert_eq!(y, [2.0, 1.0, 2.0]);
/// # Ok::<(), linearspan_core::Error>(())
/// ```
///
/// # Errors
///
/// Returns [`Error::DimensionMismatch`] if `x.len() != y.len()`,
/// [`Error::NonFiniteInput`] if `beta`, any entry of `x`, or (when `beta != 0.0`) any entry of
/// `y` is non-finite, or [`Error::NumericalInstability`] if any `x[i] + beta * y[i]` overflows
/// `f64::MAX`.
#[inline]
pub fn xpby(x: &[f64], beta: f64, y: &mut [f64]) -> Result<()> {
    check_len2(x.len(), y.len(), "xpby vector length")?;
    if x.len() < SHORT_BLAS1_MAX {
        if beta == 0.0 {
            return if short_xpby_beta_zero(x, y) {
                Ok(())
            } else {
                xpby_beta_zero(x, y)
            };
        }
        if x.is_empty() {
            return if beta.is_finite() {
                Ok(())
            } else {
                Err(err_non_finite("beta", 0))
            };
        }
        if let Some(ok) = crate::simd::try_xpby_short_simd(x, beta, y) {
            return if ok { Ok(()) } else { xpby_slow(x, beta, y) };
        }
        return if short_xpby_scalar(x, beta, y) {
            Ok(())
        } else {
            xpby_slow(x, beta, y)
        };
    }
    if beta == 0.0 {
        return xpby_beta_zero(x, y);
    }
    if !mul_safe(beta) {
        return xpby_slow(x, beta, y);
    }
    if let Some(ok) = crate::simd::try_xpby_checked_simd(x, beta, y) {
        return if ok { Ok(()) } else { xpby_slow(x, beta, y) };
    }
    #[cfg(all(feature = "simd", target_arch = "aarch64"))]
    {
        if !crate::simd::try_slices_exp_lt2_avx2(x, 2046, y, 1534).unwrap_or_else(|| {
            x.iter()
                .zip(y.iter())
                .fold(true, |acc, (&xi, &yi)| acc & add_safe(xi) & mul_safe(yi))
        }) {
            return xpby_slow(x, beta, y);
        }
    }
    #[cfg(not(all(feature = "simd", target_arch = "aarch64")))]
    {
        let ok = x
            .iter()
            .zip(y.iter())
            .fold(true, |acc, (&xi, &yi)| acc & add_safe(xi) & mul_safe(yi));
        if !ok {
            return xpby_slow(x, beta, y);
        }
    }
    crate::simd::xpby_slices_dispatch(x, beta, y);
    Ok(())
}

#[cold]
fn preflight_xpby(x: &[f64], beta: f64, y: &[f64]) -> Result<()> {
    linearspan_core::validate_finite_slice_named("x", x)?;
    linearspan_core::validate_finite_slice_named("y", y)?;
    let ok = with_fma(
        #[inline(always)]
        || {
            x.iter()
                .zip(y.iter())
                .all(|(&xi, &yi)| beta.mul_add(yi, xi).is_finite())
        },
    );
    if !ok {
        return Err(err_instability("xpby entry overflows f64"));
    }
    Ok(())
}

/// Widen every element of `src` from `f32` into `dst` as `f64` (`dst[i] = f64::from(src[i])`).
///
/// # Errors
///
/// Returns [`Error::DimensionMismatch`] if `src.len() != dst.len()`.
#[inline]
pub fn widen_f32_to_f64(src: &[f32], dst: &mut [f64]) -> Result<()> {
    check_len2(src.len(), dst.len(), "widen_f32_to_f64 slice length")?;
    if src.len() < SHORT_BLAS1_MAX {
        for (d, &s) in dst.iter_mut().zip(src) {
            *d = f64::from(s);
        }
        return Ok(());
    }
    crate::simd::widen_f32_slices_dispatch(src, dst);
    Ok(())
}

#[inline(always)]
fn axpy_f32_prescan_backward(x: &[f32], y: &[f64]) -> bool {
    let n = x.len().min(y.len());
    let (cx, rx) = x[..n].as_chunks::<4>();
    let (cy, ry) = y[..n].as_chunks::<4>();
    let mut ok = rx
        .iter()
        .zip(ry.iter())
        .rev()
        .fold(true, |acc, (&xi, &yi)| {
            acc & f32_finite_bits(xi) & add_safe(yi)
        });
    for (vx, vy) in cx.iter().zip(cy.iter()).rev() {
        ok &= f32_finite_bits(vx[0])
            & f32_finite_bits(vx[1])
            & f32_finite_bits(vx[2])
            & f32_finite_bits(vx[3])
            & add_safe(vy[0])
            & add_safe(vy[1])
            & add_safe(vy[2])
            & add_safe(vy[3]);
    }
    ok
}

#[inline(always)]
fn axpy_f32_commit_scalar(alpha: f64, x: &[f32], y: &mut [f64]) {
    with_fma(
        #[inline(always)]
        || {
            let n = x.len().min(y.len());
            let (cx, rx) = x[..n].as_chunks::<4>();
            let (cy, ry) = y[..n].as_chunks_mut::<4>();
            for (vx, vy) in cx.iter().zip(cy.iter_mut()) {
                vy[0] = alpha.mul_add(f64::from(vx[0]), vy[0]);
                vy[1] = alpha.mul_add(f64::from(vx[1]), vy[1]);
                vy[2] = alpha.mul_add(f64::from(vx[2]), vy[2]);
                vy[3] = alpha.mul_add(f64::from(vx[3]), vy[3]);
            }
            for (&xi, yi) in rx.iter().zip(ry.iter_mut()) {
                *yi = alpha.mul_add(f64::from(xi), *yi);
            }
        },
    );
}

#[cold]
#[inline(never)]
fn axpy_f32_to_f64_slow(alpha: f64, x: &[f32], y: &mut [f64]) -> Result<()> {
    linearspan_core::validate_finite_slice_f32_named("x", x)?;
    linearspan_core::validate_finite_slice_named("y", y)?;
    if alpha == 0.0 {
        return Ok(());
    }
    let ok = with_fma(
        #[inline(always)]
        || {
            x.iter()
                .zip(y.iter())
                .all(|(&xi, &yi)| alpha.mul_add(f64::from(xi), yi).is_finite())
        },
    );
    if !ok {
        return Err(err_instability("axpy_f32_to_f64 entry overflows f64"));
    }
    axpy_f32_commit_scalar(alpha, x, y);
    Ok(())
}

/// Update `y` in place via fused widening $y_i \leftarrow \mathrm{fma}(\alpha, \mathrm{f64}(x_i), y_i)$.
///
/// Every element of `x` is widened losslessly to `f64` and combined with `alpha` and `y[i]`
/// using a single true IEEE-754 fused multiply-add (`alpha.mul_add(f64::from(x[i]), y[i])`),
/// preserving the full 77-bit intermediate product before rounding once to binary64 and
/// guaranteeing `0`-ULP bitwise parity across scalar and SIMD builds.
///
/// All inputs and potential overflows are checked before mutating `y`, so any error leaves `y`
/// bitwise untouched. When `alpha == 0.0`, `x` and `y` are still validated for finiteness and
/// `y` is left unmodified on success.
///
/// # Examples
///
/// ```
/// use linearspan_blas::axpy_f32_to_f64;
///
/// let mut y = [1.0, -2.0, 0.5];
/// axpy_f32_to_f64(2.5, &[2.0_f32, 4.0, -1.0], &mut y)?;
/// assert_eq!(y, [6.0, 8.0, -2.0]);
/// # Ok::<(), linearspan_core::Error>(())
/// ```
///
/// # Errors
///
/// Returns [`Error::DimensionMismatch`] if `x.len() != y.len()`,
/// [`Error::NonFiniteInput`] if `alpha`, any entry of `x`, or any entry of `y` is non-finite
/// (checked in the order `alpha`, then earliest index in `x`, then earliest index in `y`),
/// or [`Error::NumericalInstability`] if any `alpha.mul_add(f64::from(x[i]), y[i])` overflows
/// `f64::MAX`.
#[inline]
pub fn axpy_f32_to_f64(alpha: f64, x: &[f32], y: &mut [f64]) -> Result<()> {
    check_len2(x.len(), y.len(), "axpy_f32_to_f64 vector length")?;
    if !alpha.is_finite() {
        return Err(err_non_finite("alpha", 0));
    }
    if x.is_empty() {
        return Ok(());
    }
    if !axpy_f32_alpha_safe(alpha) {
        return axpy_f32_to_f64_slow(alpha, x, y);
    }
    if let Some(ok) = crate::simd::try_axpy_f32_to_f64_simd(alpha, x, y) {
        return if ok {
            Ok(())
        } else {
            axpy_f32_to_f64_slow(alpha, x, y)
        };
    }
    if !axpy_f32_prescan_backward(x, y) {
        return axpy_f32_to_f64_slow(alpha, x, y);
    }
    if alpha != 0.0 {
        axpy_f32_commit_scalar(alpha, x, y);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use linearspan_core::Error;

    use super::{
        argmax_abs, axpy, axpy_f32_to_f64, dot, dot_f32, hadamard_mul_into, scal, scale_into,
        vec_add_in_place, vec_add_into, vec_sub_in_place, vec_sub_into, widen_f32_to_f64, xpby,
    };

    const fn pow2(exp: i32) -> f64 {
        f64::from_bits(((1023 + exp) as u64) << 52)
    }

    #[test]
    fn solver_dispatch_is_single_call_and_preserves_fused_rounding() {
        let tiny = f64::from_bits(1);
        let e = f64::EPSILON;
        let triples = [
            (1.0 + e, 1.0 - e, -1.0),
            (tiny, 0.5, tiny),
            (-0.0, 1.0, -0.0),
            (0.0, -1.0, 0.0),
            (f64::MAX, 2.0, -f64::MAX),
            (f64::INFINITY, 0.0, 1.0),
            (f64::NEG_INFINITY, 1.5, 1.0),
            (f64::NAN, 1.0, 0.0),
        ];
        let mut calls = 0;
        let mut out = [13.0; 21];
        for n in 0..20 {
            let seen = super::with_fma(
                #[inline(always)]
                || {
                    calls += 1;
                    for (slot, &(a, b, c)) in out[1..=n].iter_mut().zip(triples.iter().cycle()) {
                        *slot = a.mul_add(b, c);
                    }
                    &out[1..=n]
                },
            );
            for (&actual, &(a, b, c)) in seen.iter().zip(triples.iter().cycle()) {
                let expected = a.mul_add(b, c);
                assert!(
                    actual.to_bits() == expected.to_bits()
                        || (actual.is_nan() && expected.is_nan())
                );
            }
            assert_eq!((out[0], out[n + 1]), (13.0, 13.0));
        }
        assert_eq!(calls, 20);
        assert_eq!(out[1], -e * e);
    }

    #[test]
    fn blas1_dot_axpy_scal_and_widen_cover_remainders_and_errors() {
        assert_eq!(dot(&[], &[]).unwrap(), 0.0);
        assert_eq!(dot_f32(&[], &[]).unwrap(), 0.0);

        for len in 0..19 {
            let a64: Vec<f64> = (0..len).map(|i| (i as f64) * 1.25 - 3.0).collect();
            let b64: Vec<f64> = (0..len).map(|i| -0.5 * (i as f64) + 2.0).collect();
            let ref_dot: f64 = a64.iter().zip(&b64).map(|(x, y)| x * y).sum();
            assert!((dot(&a64, &b64).unwrap() - ref_dot).abs() <= 1e-12);

            let a32: Vec<f32> = a64.iter().map(|&v| v as f32).collect();
            let b32: Vec<f32> = b64.iter().map(|&v| v as f32).collect();
            let ref_f32: f64 = a32
                .iter()
                .zip(&b32)
                .map(|(&x, &y)| f64::from(x) * f64::from(y))
                .sum();
            assert!((dot_f32(&a32, &b32).unwrap() - ref_f32).abs() <= 1e-12);

            let mut y = b64.clone();
            axpy(-2.5, &a64, &mut y).unwrap();
            for i in 0..len {
                let expected = (-2.5_f64).mul_add(a64[i], b64[i]);
                assert!((y[i] - expected).abs() <= 1e-13);
            }

            // alpha == 0.0 is a no-op.
            let y_before = y.clone();
            axpy(0.0, &a64, &mut y).unwrap();
            assert_eq!(y, y_before);

            let mut s = a64.clone();
            scal(1.0, &mut s);
            assert_eq!(s, a64);
            scal(-3.0, &mut s);
            for i in 0..len {
                assert_eq!(s[i], a64[i] * -3.0);
            }

            let mut widened = vec![0.0_f64; len];
            widen_f32_to_f64(&a32, &mut widened).unwrap();
            for i in 0..len {
                assert_eq!(widened[i], f64::from(a32[i]));
            }
        }

        // Widening dot_f32 avoids f32 overflow/precision collapse on large magnitudes.
        let big = [1.0e20_f32; 8];
        let wide = dot_f32(&big, &big).unwrap();
        assert!(wide.is_finite());
        assert!((wide / 8.0e40 - 1.0).abs() <= 1e-6);

        assert!(matches!(
            dot(&[1.0, 2.0], &[1.0]),
            Err(Error::DimensionMismatch {
                expected: 2,
                actual: 1,
                ..
            })
        ));
        assert!(matches!(
            dot_f32(&[1.0], &[1.0, 2.0]),
            Err(Error::DimensionMismatch { .. })
        ));
        assert!(matches!(
            axpy(1.0, &[1.0, 2.0], &mut [1.0]),
            Err(Error::DimensionMismatch { .. })
        ));
        assert!(matches!(
            widen_f32_to_f64(&[1.0_f32], &mut [0.0_f64; 2]),
            Err(Error::DimensionMismatch { .. })
        ));
    }

    #[test]
    fn checked_elementwise_add_sub_scale_hadamard_and_xpby_preserve_ieee_and_fail_closed() {
        let tiny = f64::from_bits(1);
        let half_ulp_1 = pow2(-53);
        let ulp_1 = pow2(-52);

        // Exact IEEE-754 signed-zero, round-to-nearest-even tie, subnormal, and top-octave cases
        // across tail lengths 0..=9 without spurious FMA distortion.
        let a = [
            -0.0,
            0.0,
            1.0,
            1.0 + ulp_1,
            tiny,
            f64::MIN_POSITIVE,
            f64::MAX / 2.0,
            0.5 * f64::MAX,
            -3.25,
        ];
        let b = [
            -0.0,
            -0.0,
            half_ulp_1,
            half_ulp_1,
            tiny,
            -tiny,
            f64::MAX / 2.0,
            -0.5 * f64::MAX,
            1.5,
        ];
        // Also verify MAX + (-MAX) == 0.0 and MAX - (-MAX) -> NumericalInstability (dst untouched).
        let mut cancel_out = [f64::NAN];
        vec_add_into(&mut cancel_out, &[f64::MAX], &[-f64::MAX]).unwrap();
        assert_eq!(cancel_out[0], 0.0);
        let mut ovf_out = [42.0];
        assert!(matches!(
            vec_sub_into(&mut ovf_out, &[f64::MAX], &[-f64::MAX]),
            Err(Error::NumericalInstability { .. })
        ));
        assert_eq!(ovf_out, [42.0]);
        for len in 0..=a.len() {
            // Poison destination with NaN to ensure *_into overwrites without reading old dst.
            let mut add_out = vec![f64::NAN; len];
            let mut sub_out = vec![f64::NAN; len];
            let mut mul_out = vec![f64::NAN; len];
            let mut scl_out = vec![f64::NAN; len];
            vec_add_into(&mut add_out, &a[..len], &b[..len]).unwrap();
            vec_sub_into(&mut sub_out, &a[..len], &b[..len]).unwrap();
            scale_into(&mut scl_out, -0.5, &a[..len]).unwrap();

            let mut add_ip = a[..len].to_vec();
            let mut sub_ip = a[..len].to_vec();
            vec_add_in_place(&mut add_ip, &b[..len]).unwrap();
            vec_sub_in_place(&mut sub_ip, &b[..len]).unwrap();

            for i in 0..len {
                let want_add = a[i] + b[i];
                let want_sub = a[i] - b[i];
                let want_scl = -0.5 * a[i];
                assert_eq!(add_out[i].to_bits(), want_add.to_bits());
                assert_eq!(add_ip[i].to_bits(), want_add.to_bits());
                assert_eq!(sub_out[i].to_bits(), want_sub.to_bits());
                assert_eq!(sub_ip[i].to_bits(), want_sub.to_bits());
                assert_eq!(scl_out[i].to_bits(), want_scl.to_bits());
            }

            // Hadamard product including gradual underflow to 0.0 and cross-scale cancellation.
            let ha: Vec<f64> = (0..len)
                .map(|i| match i % 4 {
                    0 => 1e-200,
                    1 => 1e300,
                    2 => -0.0,
                    _ => (i as f64) + 1.25,
                })
                .collect();
            let hb: Vec<f64> = (0..len)
                .map(|i| match i % 4 {
                    0 => 1e-200,
                    1 => 1e-300,
                    2 => 5.0,
                    _ => -2.5,
                })
                .collect();
            hadamard_mul_into(&mut mul_out, &ha, &hb).unwrap();
            for i in 0..len {
                assert_eq!(mul_out[i].to_bits(), (ha[i] * hb[i]).to_bits());
            }

            // xpby: `beta == 0.0` overwrites poisoned `NaN` destination; `beta != 0.0` matches FMA.
            let mut y_zero = vec![f64::NAN; len];
            xpby(&a[..len], 0.0, &mut y_zero).unwrap();
            for i in 0..len {
                assert_eq!(y_zero[i].to_bits(), a[i].to_bits());
            }

            let mut y_fma = b[..len].to_vec();
            xpby(&a[..len], 0.375, &mut y_fma).unwrap();
            for i in 0..len {
                let want = 0.375_f64.mul_add(b[i], a[i]);
                assert_eq!(y_fma[i].to_bits(), want.to_bits());
            }
        }

        // Fail-closed preservation of `dst`/`y` on DimensionMismatch, NonFiniteInput, and
        // late-index NumericalInstability (overflow at index 4 after 4 valid prefix items!).
        let sentinel = [42.0_f64, -7.5, 0.0, 13.0, 99.0];

        let mut dst = sentinel;
        assert!(matches!(
            vec_add_in_place(&mut dst, &[1.0; 4]),
            Err(Error::DimensionMismatch { .. })
        ));
        assert_eq!(dst, sentinel);

        // 99.0 < 0.5 * ulp(f64::MAX), so 99.0 + f64::MAX rounds back to finite f64::MAX.
        vec_add_in_place(&mut dst, &[1.0, 2.0, 3.0, 4.0, f64::MAX]).unwrap();
        assert_eq!(dst, [43.0, -5.5, 3.0, 17.0, f64::MAX]);

        let mut dst = [1.0, 2.0, 3.0, 4.0, f64::MAX];
        let before = dst;
        assert!(matches!(
            vec_add_in_place(&mut dst, &[10.0, 20.0, 30.0, 40.0, pow2(970)]),
            Err(Error::NumericalInstability { .. })
        ));
        assert_eq!(dst, before);

        let mut dst = [1.0, 2.0, 3.0, 4.0, -f64::MAX];
        let before = dst;
        assert!(matches!(
            vec_sub_in_place(&mut dst, &[10.0, 20.0, 30.0, 40.0, pow2(970)]),
            Err(Error::NumericalInstability { .. })
        ));
        assert_eq!(dst, before);

        let mut dst = sentinel;
        assert!(matches!(
            vec_add_into(
                &mut dst,
                &[1.0, 2.0, 3.0, 4.0, f64::MAX],
                &[1.0, 2.0, 3.0, 4.0, f64::MAX]
            ),
            Err(Error::NumericalInstability { .. })
        ));
        assert_eq!(dst, sentinel);

        assert!(matches!(
            vec_sub_into(
                &mut dst,
                &[1.0, 2.0, 3.0, 4.0, f64::MAX],
                &[1.0, 2.0, 3.0, 4.0, -f64::MAX]
            ),
            Err(Error::NumericalInstability { .. })
        ));
        assert_eq!(dst, sentinel);

        assert!(matches!(
            scale_into(&mut dst, 2.0, &[1.0, 2.0, 3.0, 4.0, f64::MAX]),
            Err(Error::NumericalInstability { .. })
        ));
        assert_eq!(dst, sentinel);

        assert!(matches!(
            scale_into(&mut [], f64::NAN, &[]),
            Err(Error::NonFiniteInput { ref name, index: 0 }) if name == "alpha"
        ));

        assert!(matches!(
            hadamard_mul_into(
                &mut dst,
                &[1.0, 2.0, 3.0, 4.0, 1e200],
                &[1.0, 2.0, 3.0, 4.0, 1e200]
            ),
            Err(Error::NumericalInstability { .. })
        ));
        assert_eq!(dst, sentinel);

        assert!(matches!(
            hadamard_mul_into(
                &mut dst,
                &[1.0, 2.0, 3.0, 0.0, 5.0],
                &[1.0, 2.0, 3.0, f64::NAN, 5.0]
            ),
            Err(Error::NonFiniteInput { ref name, index: 3 }) if name == "b"
        ));
        assert_eq!(dst, sentinel);

        let mut y = sentinel;
        assert!(matches!(
            xpby(&[1.0, 2.0, 3.0, 4.0, f64::MAX], 1e306, &mut y),
            Err(Error::NumericalInstability { .. })
        ));
        assert_eq!(y, sentinel);

        assert!(matches!(
            xpby(&[1.0, 2.0, f64::INFINITY, 4.0, 5.0], 0.0, &mut y),
            Err(Error::NonFiniteInput { ref name, index: 2 }) if name == "x"
        ));
        assert_eq!(y, sentinel);

        assert!(matches!(
            xpby(&[], f64::NEG_INFINITY, &mut []),
            Err(Error::NonFiniteInput { ref name, index: 0 }) if name == "beta"
        ));
    }

    #[test]
    fn argmax_abs_handles_empty_ties_signed_zeros_subnormals_and_non_finite() {
        let tiny = f64::from_bits(1);
        assert_eq!(argmax_abs(&[]).unwrap(), None);
        assert_eq!(argmax_abs(&[-0.0, 0.0, -0.0]).unwrap(), Some(0));
        assert_eq!(argmax_abs(&[0.0, -tiny, tiny]).unwrap(), Some(1));
        assert_eq!(
            argmax_abs(&[1.5, -7.25, 7.25, -7.25, 3.0]).unwrap(),
            Some(1)
        );
        assert_eq!(argmax_abs(&[-f64::MAX, f64::MAX]).unwrap(), Some(0));

        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert_eq!(
                argmax_abs(&[1.0, -9.0, bad, f64::NAN]),
                Err(Error::NonFiniteInput {
                    name: "x".to_owned(),
                    index: 2,
                })
            );
        }
    }

    #[test]
    fn axpy_f32_to_f64_preserves_strict_fma_tails_and_fails_closed() {
        // Empty slices: finite alpha succeeds; non-finite alpha fails closed.
        axpy_f32_to_f64(1.5, &[], &mut []).unwrap();
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert_eq!(
                axpy_f32_to_f64(bad, &[], &mut []),
                Err(Error::NonFiniteInput {
                    name: "alpha".to_owned(),
                    index: 0,
                })
            );
        }

        // Dimension mismatch takes precedence over non-finite alpha/inputs.
        let mut y_mis = [7.0_f64; 2];
        assert!(matches!(
            axpy_f32_to_f64(f64::NAN, &[f32::NAN], &mut y_mis),
            Err(Error::DimensionMismatch {
                expected: 1,
                actual: 2,
                ..
            })
        ));
        assert_eq!(y_mis, [7.0, 7.0]);

        // 77-bit FMA precision: alpha * f64(x) has 77 significant bits, so true FMA
        // retains 2^-75 whereas separate `alpha * f64(x) + y` cancels to 0.0.
        let alpha_77 = 1.0 + f64::EPSILON;
        let x_77 = [1.0_f32 + f32::EPSILON];
        let y_cancel = -(1.0 + f64::from(f32::EPSILON) + f64::EPSILON);
        assert_eq!(alpha_77 * f64::from(x_77[0]) + y_cancel, 0.0);
        let mut y_77 = [y_cancel];
        axpy_f32_to_f64(alpha_77, &x_77, &mut y_77).unwrap();
        assert_eq!(
            y_77[0].to_bits(),
            alpha_77.mul_add(f64::from(x_77[0]), y_cancel).to_bits()
        );
        assert_eq!(y_77[0], pow2(-75));

        // Intermediate product overflow cancelled by FMA addend (slow path preflight).
        let mut y_fma_ok = [-f64::MAX];
        axpy_f32_to_f64(f64::MAX, &[2.0_f32], &mut y_fma_ok).unwrap();
        assert_eq!(y_fma_ok[0], f64::MAX);

        // Exact 0-ULP parity across tail lengths, unaligned slices, subnormals, and ±0.0.
        let raw_x: Vec<f32> = (0..75)
            .map(|i| match i % 9 {
                0 => -0.0_f32,
                1 => 0.0_f32,
                2 => f32::from_bits(1),
                3 => -f32::from_bits(1),
                4 => f32::MIN_POSITIVE,
                5 => f32::MAX,
                6 => -f32::MAX,
                _ => ((i * 17 + 3) % 67) as f32 * 0.125 - 4.0,
            })
            .collect();
        let raw_y: Vec<f64> = (0..75)
            .map(|i| match i % 7 {
                0 => -0.0,
                1 => f64::from_bits(1),
                2 => -f64::MIN_POSITIVE,
                _ => 2.5 - ((i * 19 + 5) % 83) as f64 * 0.0625,
            })
            .collect();
        for n in [0_usize, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 65] {
            for off in [0_usize, 1, 3] {
                let xs = &raw_x[off..off + n];
                let y0 = &raw_y[off..off + n];
                for alpha in [0.0, -0.0, 1.0, -1.375, pow2(893), pow2(894)] {
                    let mut y = y0.to_vec();
                    axpy_f32_to_f64(alpha, xs, &mut y).unwrap();
                    if alpha == 0.0 {
                        for i in 0..n {
                            assert_eq!(y[i].to_bits(), y0[i].to_bits());
                        }
                    } else {
                        for i in 0..n {
                            let want = alpha.mul_add(f64::from(xs[i]), y0[i]);
                            assert_eq!(y[i].to_bits(), want.to_bits(), "n={n} off={off} i={i}");
                        }
                    }
                }
            }
        }

        // alpha == 0.0 still validates x then y and leaves y untouched (including -0.0 and MAX).
        let mut y_zero_ok = [-0.0, f64::MAX, -f64::MAX, 3.0, 4.0];
        let y_zero_before = y_zero_ok;
        axpy_f32_to_f64(0.0, &[1.0_f32, -2.0, f32::MAX, -0.0, 5.0], &mut y_zero_ok).unwrap();
        for i in 0..y_zero_ok.len() {
            assert_eq!(y_zero_ok[i].to_bits(), y_zero_before[i].to_bits());
        }

        // Fail-closed rollback: non-finite x/y (even at alpha == 0.0) and late-index overflow.
        let sentinel = [11.0_f64, -22.0, 33.0, -44.0, 55.0];
        for bad32 in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let mut y = sentinel;
            assert_eq!(
                axpy_f32_to_f64(0.0, &[1.0, 2.0, bad32, 4.0, 5.0], &mut y),
                Err(Error::NonFiniteInput {
                    name: "x".to_owned(),
                    index: 2,
                })
            );
            assert_eq!(y, sentinel);

            assert_eq!(
                axpy_f32_to_f64(1.0, &[1.0, 2.0, bad32, 4.0, 5.0], &mut y),
                Err(Error::NonFiniteInput {
                    name: "x".to_owned(),
                    index: 2,
                })
            );
            assert_eq!(y, sentinel);
        }
        for bad64 in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let mut y = [1.0, 2.0, 3.0, bad64, 5.0];
            let before = y;
            assert_eq!(
                axpy_f32_to_f64(0.0, &[1.0_f32; 5], &mut y),
                Err(Error::NonFiniteInput {
                    name: "y".to_owned(),
                    index: 3,
                })
            );
            for i in 0..5 {
                assert_eq!(y[i].to_bits(), before[i].to_bits());
            }
        }
        // Late-index overflow leaves prefix elements completely unmodified.
        let mut y_ovf = [1.0, 2.0, 3.0, 4.0, f64::MAX];
        let before_ovf = y_ovf;
        assert!(matches!(
            axpy_f32_to_f64(pow2(970), &[1.0_f32, 1.0, 1.0, 1.0, 1.0], &mut y_ovf),
            Err(Error::NumericalInstability { .. })
        ));
        assert_eq!(y_ovf, before_ovf);

        let mut y_ovf2 = [1.0, 2.0, 3.0, 4.0, 0.0];
        let before_ovf2 = y_ovf2;
        assert!(matches!(
            axpy_f32_to_f64(pow2(900), &[1.0_f32, 1.0, 1.0, 1.0, f32::MAX], &mut y_ovf2),
            Err(Error::NumericalInstability { .. })
        ));
        assert_eq!(y_ovf2, before_ovf2);
    }

    #[test]
    fn with_fma_preserves_zero_ulp_parity_single_execution_and_unwind() {
        let mut calls = 0_usize;
        let samples = [
            (1.3_f64, 2.7, -3.1),
            (f64::from_bits(1), f64::from_bits(1), 0.0),
            (-0.0, -0.0, -0.0),
            (f64::MAX, 1.0, -f64::MAX),
            (1e154, 1e154, -1e308),
            (f64::INFINITY, 1.0, 0.0),
            (f64::NAN, 1.0, 2.0),
        ];
        let got = super::with_fma(
            #[inline(always)]
            || {
                calls += 1;
                samples.map(|(a, b, c)| a.mul_add(b, c))
            },
        );
        assert_eq!(calls, 1);
        for ((a, b, c), g) in samples.into_iter().zip(got) {
            let want = a.mul_add(b, c);
            assert!(
                g.to_bits() == want.to_bits() || (g.is_nan() && want.is_nan()),
                "with_fma mismatch on ({a:?}, {b:?}, {c:?})"
            );
        }
        let unwound = std::panic::catch_unwind(|| {
            super::with_fma(|| -> f64 {
                panic!("expected unwind through with_fma");
            })
        });
        assert!(unwound.is_err());
    }

    #[test]
    fn with_simd_preserves_zero_ulp_parity_single_execution_and_unwind() {
        let mut calls = 0_usize;
        let samples = [
            (1.3_f64, 2.7, -3.1),
            (f64::from_bits(1), f64::from_bits(1), 0.0),
            (-0.0, -0.0, -0.0),
            (f64::MAX, 1.0, -f64::MAX),
            (1e154, 1e154, -1e308),
            (f64::INFINITY, 1.0, 0.0),
            (f64::NAN, 1.0, 2.0),
        ];
        let got = super::with_simd(
            #[inline(always)]
            || {
                calls += 1;
                samples.map(|(a, b, c)| a.mul_add(b, c))
            },
        );
        assert_eq!(calls, 1);
        for ((a, b, c), g) in samples.into_iter().zip(got) {
            let want = a.mul_add(b, c);
            assert!(
                g.to_bits() == want.to_bits() || (g.is_nan() && want.is_nan()),
                "with_simd mismatch on ({a:?}, {b:?}, {c:?})"
            );
        }
        let unwound = std::panic::catch_unwind(|| {
            super::with_simd(|| -> f64 {
                panic!("expected unwind through with_simd");
            })
        });
        assert!(unwound.is_err());
    }

    #[test]
    fn short_blas1_fast_paths_cover_lengths_0_to_17_and_preserve_non_mutation() {
        for len in 0..=17_usize {
            let a: Vec<f64> = (0..len)
                .map(|i| {
                    if i % 5 == 0 {
                        -0.0
                    } else {
                        (i as f64) * 0.375 - 2.5
                    }
                })
                .collect();
            let b: Vec<f64> = (0..len).map(|i| 1.75 - (i as f64) * 0.25).collect();
            let af: Vec<f32> = a.iter().map(|&v| v as f32).collect();

            let mut out = vec![f64::NAN; len];
            vec_add_into(&mut out, &a, &b).unwrap();
            for i in 0..len {
                assert_eq!(out[i].to_bits(), (a[i] + b[i]).to_bits());
            }
            vec_sub_into(&mut out, &a, &b).unwrap();
            for i in 0..len {
                assert_eq!(out[i].to_bits(), (a[i] - b[i]).to_bits());
            }
            scale_into(&mut out, -1.25, &a).unwrap();
            for i in 0..len {
                assert_eq!(out[i].to_bits(), (-1.25 * a[i]).to_bits());
            }
            hadamard_mul_into(&mut out, &a, &b).unwrap();
            for i in 0..len {
                assert_eq!(out[i].to_bits(), (a[i] * b[i]).to_bits());
            }
            widen_f32_to_f64(&af, &mut out).unwrap();
            for i in 0..len {
                assert_eq!(out[i].to_bits(), f64::from(af[i]).to_bits());
            }

            let mut ip = a.clone();
            vec_add_in_place(&mut ip, &b).unwrap();
            for i in 0..len {
                assert_eq!(ip[i].to_bits(), (a[i] + b[i]).to_bits());
            }
            let mut ip2 = a.clone();
            vec_sub_in_place(&mut ip2, &b).unwrap();
            for i in 0..len {
                assert_eq!(ip2[i].to_bits(), (a[i] - b[i]).to_bits());
            }
            let mut y_xpby = b.clone();
            xpby(&a, -0.625, &mut y_xpby).unwrap();
            for i in 0..len {
                assert_eq!(
                    y_xpby[i].to_bits(),
                    (-0.625_f64).mul_add(b[i], a[i]).to_bits()
                );
            }
            let mut y_axpy = b.clone();
            axpy(-0.625, &a, &mut y_axpy).unwrap();
            for i in 0..len {
                assert_eq!(
                    y_axpy[i].to_bits(),
                    (-0.625_f64).mul_add(a[i], b[i]).to_bits()
                );
            }

            if len > 0 {
                // Non-mutation on late NaN / overflow across every short length.
                let sentinel = vec![42.5_f64; len];
                let mut dst = sentinel.clone();
                let mut bad_a = a.clone();
                let mut bad_b = b.clone();
                bad_a[len - 1] = f64::MAX;
                bad_b[len - 1] = f64::MAX;
                assert!(matches!(
                    vec_add_into(&mut dst, &bad_a, &bad_b),
                    Err(Error::NumericalInstability { .. })
                ));
                assert_eq!(dst, sentinel);
                assert!(matches!(
                    scale_into(&mut dst, 2.0, &bad_a),
                    Err(Error::NumericalInstability { .. })
                ));
                assert_eq!(dst, sentinel);
                assert!(matches!(
                    hadamard_mul_into(&mut dst, &bad_a, &bad_b),
                    Err(Error::NumericalInstability { .. })
                ));
                assert_eq!(dst, sentinel);
                let mut y_bad = bad_b.clone();
                assert!(matches!(
                    xpby(&bad_a, 2.0, &mut y_bad),
                    Err(Error::NumericalInstability { .. })
                ));
                assert_eq!(y_bad, bad_b);

                bad_b[len - 1] = f64::NAN;
                assert_eq!(
                    vec_sub_into(&mut dst, &a, &bad_b),
                    Err(Error::NonFiniteInput {
                        name: "b".to_owned(),
                        index: len - 1,
                    })
                );
                assert_eq!(dst, sentinel);
            }
        }
    }
}
