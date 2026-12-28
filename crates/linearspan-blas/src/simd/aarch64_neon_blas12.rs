//! Quarantined `aarch64` NEON (`ASIMD`) Level-1 and Level-2 kernels (`dot`, `dot_f32`,
//! `axpy`, `scal`, `xpby`, `vec_{add,sub}`, `scale_into`, `hadamard_mul_into`,
//! `widen_f32_to_f64`, `argmax_abs`, `gemv`), finiteness/ordinary/exponent-ceiling scans,
//! `with_fma`, and L1d-blocked `4 x 4` tile-transpose microkernels.
//!
//! Every kernel maintains `0`-ULP parity with its paired pure-safe scalar reference
//! across arbitrary alignments, tail lengths, subnormals, signed zeros (`±0.0`), `±Inf`,
//! and quiet/signaling `NaN` bit patterns.

#![allow(
    unsafe_code,
    reason = "Quarantined runtime-checked aarch64 NEON Level-1/2 kernels, finiteness/exponent scans, with_fma dispatch, and 4x4 tile-transpose microkernels."
)]

use core::any::TypeId;
use core::arch::aarch64::{
    float32x4_t, float64x2_t, int64x2_t, uint32x4_t, uint64x2_t, vaddq_f64, vaddq_u64, vandq_u64,
    vbslq_s64, vbslq_u64, vcgtq_s64, vcvt_f64_f32, vcvt_high_f64_f32, vdupq_n_f64, vdupq_n_s64,
    vdupq_n_u64, vfmaq_f64, vget_low_f32, vgetq_lane_f64, vgetq_lane_s64, vgetq_lane_u64,
    vld1q_f32, vld1q_u64, vmaxq_u32, vmaxvq_u32, vmulq_f64, vorrq_u64, vreinterpretq_f32_u32,
    vreinterpretq_s64_u64, vreinterpretq_u32_f32, vreinterpretq_u32_u64, vreinterpretq_u64_f64,
    vreinterpretq_u64_u32, vst1q_f32, vsubq_f64, vtrn1q_f64, vtrn1q_u32, vtrn1q_u64, vtrn2q_f64,
    vtrn2q_u32, vtrn2q_u64,
};

use linearspan_core::{Error, Float, MatMut, MatRef, Result};

use super::aarch64_neon::{has_neon, loadu_f64x2, storeu_f64x2};

const ABS_MASK_U64: u64 = u64::MAX >> 1;
const INF_MAG_BITS_I64: i64 = 0x7ff0_0000_0000_0000;

#[cfg_attr(target_feature = "neon", inline)]
#[target_feature(enable = "neon")]
fn run_fma<R>(kernel: impl FnOnce() -> R) -> R {
    kernel()
}

#[cold]
#[inline(never)]
fn run_scalar<R>(kernel: impl FnOnce() -> R) -> R {
    kernel()
}

/// Execute `kernel` inside a NEON-enabled target-feature body so `f64::mul_add` lowers
/// directly to hardware `fmadd` without libm call overhead.
#[inline]
pub(crate) fn with_fma<R>(kernel: impl FnOnce() -> R) -> R {
    if !has_neon() {
        return run_scalar(kernel);
    }
    // SAFETY: `has_neon()` verified NEON support; `kernel` is a safe `FnOnce` moved by value
    // introducing no pointer, alignment, bounds, or aliasing preconditions.
    unsafe { run_fma(kernel) }
}

/// Unaligned 128-bit load of `4` contiguous `f32` values from a safe fixed-size reference.
#[inline]
#[target_feature(enable = "neon")]
fn loadu_f32x4(src: &[f32; 4]) -> float32x4_t {
    let ptr = src.as_ptr();
    // SAFETY: `src` is a live shared reference to `[f32; 4]` (16 initialized bytes), so `ptr`
    // is non-null, carries valid shared provenance for 16 bytes, and `vld1q_f32` imposes no
    // 16-byte alignment requirement; `neon` is enabled.
    unsafe { vld1q_f32(ptr) }
}

/// Unaligned 128-bit store of `4` contiguous `f32` values into an exclusive fixed-size reference.
#[inline]
#[target_feature(enable = "neon")]
fn storeu_f32x4(dst: &mut [f32; 4], vals: float32x4_t) {
    let ptr = dst.as_mut_ptr();
    // SAFETY: `dst` is an exclusive mutable reference to `[f32; 4]` (16 writable bytes), so
    // `ptr` is non-null, unaliased, carries valid mutable provenance for 16 bytes, and
    // `vst1q_f32` imposes no 16-byte alignment requirement; `neon` is enabled.
    unsafe { vst1q_f32(ptr, vals) }
}

/// Unaligned 128-bit load of `2` contiguous `u64` values from a safe fixed-size reference.
#[inline]
#[target_feature(enable = "neon")]
fn loadu_u64x2(src: &[u64; 2]) -> uint64x2_t {
    let ptr = src.as_ptr();
    // SAFETY: `src` is a live shared reference to `[u64; 2]` (16 initialized bytes), so `ptr`
    // is non-null, carries valid shared provenance for 16 bytes, and `vld1q_u64` imposes no
    // 16-byte alignment requirement; `neon` is enabled.
    unsafe { vld1q_u64(ptr) }
}

/// Accumulate the unsigned high-32-bit half of each `f64` (masked to exponent + top mantissa,
/// clearing sign bit and low 32-bit half so `vmaxvq_u32` observes only high 32-bit words).
#[inline]
#[target_feature(enable = "neon")]
fn accum_max_hi_u32(acc: uint32x4_t, v: float64x2_t) -> uint32x4_t {
    let hi_only = vandq_u64(vreinterpretq_u64_f64(v), vdupq_n_u64(0x7fff_ffff_0000_0000));
    vmaxq_u32(acc, vreinterpretq_u32_u64(hi_only))
}

#[inline]
#[target_feature(enable = "neon")]
fn max_hi_u32_lt(acc: uint32x4_t, exp_limit: u32) -> bool {
    vmaxvq_u32(acc) < (exp_limit << 20)
}

#[inline]
#[target_feature(enable = "neon")]
fn finite_strip_neon(values: &[f64]) -> bool {
    let zero = vreinterpretq_u32_u64(vdupq_n_u64(0));
    let (mut m0, mut m1, mut m2, mut m3) = (zero, zero, zero, zero);
    let (blocks, tail) = values.as_chunks::<8>();
    for blk in blocks {
        let (c, _) = blk.as_chunks::<2>();
        m0 = accum_max_hi_u32(m0, loadu_f64x2(&c[0]));
        m1 = accum_max_hi_u32(m1, loadu_f64x2(&c[1]));
        m2 = accum_max_hi_u32(m2, loadu_f64x2(&c[2]));
        m3 = accum_max_hi_u32(m3, loadu_f64x2(&c[3]));
    }
    let m = vmaxq_u32(vmaxq_u32(m0, m1), vmaxq_u32(m2, m3));
    max_hi_u32_lt(m, 2047) && tail.iter().all(|v| v.is_finite())
}

#[inline(never)]
#[target_feature(enable = "neon")]
fn full_ordinary_check_neon(values: &[f64]) -> bool {
    values.iter().all(|&x| crate::products::ordinary(x))
}

#[inline]
#[target_feature(enable = "neon")]
fn ordinary_strip_neon(values: &[f64]) -> bool {
    let z = vdupq_n_u64(0);
    let neg_767 = vdupq_n_u64((-(767_i64 << 52)) as u64);
    let (mut f0, mut f1, mut f2, mut f3) = (z, z, z, z);
    let (blocks, tail) = values.as_chunks::<8>();
    for blk in blocks {
        let (c, _) = blk.as_chunks::<2>();
        f0 = vorrq_u64(
            f0,
            vaddq_u64(vreinterpretq_u64_f64(loadu_f64x2(&c[0])), neg_767),
        );
        f1 = vorrq_u64(
            f1,
            vaddq_u64(vreinterpretq_u64_f64(loadu_f64x2(&c[1])), neg_767),
        );
        f2 = vorrq_u64(
            f2,
            vaddq_u64(vreinterpretq_u64_f64(loadu_f64x2(&c[2])), neg_767),
        );
        f3 = vorrq_u64(
            f3,
            vaddq_u64(vreinterpretq_u64_f64(loadu_f64x2(&c[3])), neg_767),
        );
    }
    if !tail.iter().all(|&x| crate::products::ordinary(x)) {
        return false;
    }
    let combined = vandq_u64(
        vorrq_u64(vorrq_u64(f0, f1), vorrq_u64(f2, f3)),
        vdupq_n_u64(0x600 << 52),
    );
    let fast_ok = (vgetq_lane_u64::<0>(combined) | vgetq_lane_u64::<1>(combined)) == 0;
    fast_ok || full_ordinary_check_neon(values)
}

#[inline]
#[target_feature(enable = "neon")]
fn clean_strip_neon<const PRODUCTS: bool>(values: &[f64]) -> bool {
    if PRODUCTS {
        ordinary_strip_neon(values)
    } else {
        finite_strip_neon(values)
    }
}

#[target_feature(enable = "neon")]
fn clean_matrix_neon<const PRODUCTS: bool>(a: MatRef<'_, f64>, lower: bool) -> bool {
    if !lower
        && let Some(flat) = a
            .try_as_col_major_slice()
            .or_else(|| a.try_as_row_major_slice())
    {
        return clean_strip_neon::<PRODUCTS>(flat);
    }
    if let Some((data, stride)) = a.try_strided_col_major() {
        return (0..a.ncols()).all(|j| {
            let start = j * stride;
            let skip = if lower { j } else { 0 };
            clean_strip_neon::<PRODUCTS>(&data[start + skip..start + a.nrows()])
        });
    }
    if let Some((data, stride)) = a.try_strided_row_major() {
        return (0..a.nrows()).all(|i| {
            let start = i * stride;
            let width = if lower { i + 1 } else { a.ncols() };
            clean_strip_neon::<PRODUCTS>(&data[start..start + width])
        });
    }
    false
}

/// Fast active-entry finiteness (`PRODUCTS = false`) or ordinary-range (`PRODUCTS = true`) scan.
#[inline]
pub(crate) fn scan_fast_path<const PRODUCTS: bool>(a: MatRef<'_, f64>, lower: bool) -> bool {
    if a.is_empty() || (lower && a.ncols() != a.nrows()) || !has_neon() {
        return false;
    }
    // SAFETY: `has_neon()` verified NEON support; active unit-stride slices use checked loads.
    unsafe { clean_matrix_neon::<PRODUCTS>(a, lower) }
}

/// Backward 8-wide + 2-wide NEON exponent-ceiling scan (`|v| < 2^(exp_limit - 1023)`).
#[cfg_attr(target_feature = "neon", inline)]
#[target_feature(enable = "neon")]
fn slice_exp_lt_neon_impl(s: &[f64], exp_limit: u32) -> bool {
    let lim = u64::from(exp_limit) << 52;
    let (blocks, tail) = s.as_chunks::<8>();
    let (pairs, rem) = tail.as_chunks::<2>();
    let mut rem_ok = true;
    for &v in rem.iter().rev() {
        rem_ok &= (v.to_bits() & ABS_MASK_U64) < lim;
    }
    if !rem_ok {
        return false;
    }
    let zero = vreinterpretq_u32_u64(vdupq_n_u64(0));
    let (mut m0, mut m1, mut m2, mut m3) = (zero, zero, zero, zero);
    for p in pairs.iter().rev() {
        m0 = accum_max_hi_u32(m0, loadu_f64x2(p));
    }
    for blk in blocks.iter().rev() {
        let (c, _) = blk.as_chunks::<2>();
        m0 = accum_max_hi_u32(m0, loadu_f64x2(&c[0]));
        m1 = accum_max_hi_u32(m1, loadu_f64x2(&c[1]));
        m2 = accum_max_hi_u32(m2, loadu_f64x2(&c[2]));
        m3 = accum_max_hi_u32(m3, loadu_f64x2(&c[3]));
    }
    max_hi_u32_lt(vmaxq_u32(vmaxq_u32(m0, m1), vmaxq_u32(m2, m3)), exp_limit)
}

/// Zipped backward 8-wide + 2-wide NEON dual-slice exponent-ceiling scan keeping leading elements cache-hot.
#[cfg_attr(target_feature = "neon", inline)]
#[target_feature(enable = "neon")]
fn slices_exp_lt2_neon_impl(a: &[f64], exp_a: u32, b: &[f64], exp_b: u32) -> bool {
    let n = a.len().min(b.len());
    let (a, b) = (&a[..n], &b[..n]);
    let lim_a = u64::from(exp_a) << 52;
    let lim_b = u64::from(exp_b) << 52;
    let (ba, ta) = a.as_chunks::<8>();
    let (bb, tb) = b.as_chunks::<8>();
    let (pa, ra) = ta.as_chunks::<2>();
    let (pb, rb) = tb.as_chunks::<2>();
    let mut rem_ok = true;
    for (&va, &vb) in ra.iter().zip(rb.iter()).rev() {
        rem_ok &= ((va.to_bits() & ABS_MASK_U64) < lim_a) & ((vb.to_bits() & ABS_MASK_U64) < lim_b);
    }
    if !rem_ok {
        return false;
    }
    let zero = vreinterpretq_u32_u64(vdupq_n_u64(0));
    if exp_a == exp_b {
        let (mut m0, mut m1, mut m2, mut m3) = (zero, zero, zero, zero);
        for (va, vb) in pa.iter().zip(pb.iter()).rev() {
            m0 = accum_max_hi_u32(m0, loadu_f64x2(va));
            m1 = accum_max_hi_u32(m1, loadu_f64x2(vb));
        }
        for (ka, kb) in ba.iter().zip(bb.iter()).rev() {
            let (ca, _) = ka.as_chunks::<2>();
            let (cb, _) = kb.as_chunks::<2>();
            m0 = accum_max_hi_u32(m0, loadu_f64x2(&ca[0]));
            m1 = accum_max_hi_u32(m1, loadu_f64x2(&ca[1]));
            m2 = accum_max_hi_u32(m2, loadu_f64x2(&ca[2]));
            m3 = accum_max_hi_u32(m3, loadu_f64x2(&ca[3]));
            m0 = accum_max_hi_u32(m0, loadu_f64x2(&cb[0]));
            m1 = accum_max_hi_u32(m1, loadu_f64x2(&cb[1]));
            m2 = accum_max_hi_u32(m2, loadu_f64x2(&cb[2]));
            m3 = accum_max_hi_u32(m3, loadu_f64x2(&cb[3]));
        }
        return max_hi_u32_lt(vmaxq_u32(vmaxq_u32(m0, m1), vmaxq_u32(m2, m3)), exp_a);
    }

    let (mut ma0, mut ma1, mut mb0, mut mb1) = (zero, zero, zero, zero);
    for (va, vb) in pa.iter().zip(pb.iter()).rev() {
        ma0 = accum_max_hi_u32(ma0, loadu_f64x2(va));
        mb0 = accum_max_hi_u32(mb0, loadu_f64x2(vb));
    }
    for (ka, kb) in ba.iter().zip(bb.iter()).rev() {
        let (ca, _) = ka.as_chunks::<2>();
        let (cb, _) = kb.as_chunks::<2>();
        ma0 = accum_max_hi_u32(ma0, loadu_f64x2(&ca[0]));
        ma1 = accum_max_hi_u32(ma1, loadu_f64x2(&ca[1]));
        ma0 = accum_max_hi_u32(ma0, loadu_f64x2(&ca[2]));
        ma1 = accum_max_hi_u32(ma1, loadu_f64x2(&ca[3]));
        mb0 = accum_max_hi_u32(mb0, loadu_f64x2(&cb[0]));
        mb1 = accum_max_hi_u32(mb1, loadu_f64x2(&cb[1]));
        mb0 = accum_max_hi_u32(mb0, loadu_f64x2(&cb[2]));
        mb1 = accum_max_hi_u32(mb1, loadu_f64x2(&cb[3]));
    }
    max_hi_u32_lt(vmaxq_u32(ma0, ma1), exp_a) && max_hi_u32_lt(vmaxq_u32(mb0, mb1), exp_b)
}

#[inline]
pub(crate) fn try_slice_exp_lt_neon(s: &[f64], exp_limit: u32) -> Option<bool> {
    if !has_neon() {
        return None;
    }
    // SAFETY: `has_neon()` verified NEON support; `s` is a valid shared slice.
    Some(unsafe { slice_exp_lt_neon_impl(s, exp_limit) })
}

#[inline]
pub(crate) fn try_slices_exp_lt2_neon(
    a: &[f64],
    exp_a: u32,
    b: &[f64],
    exp_b: u32,
) -> Option<bool> {
    if !has_neon() {
        return None;
    }
    // SAFETY: `has_neon()` verified NEON support; `a` and `b` are valid shared slices.
    Some(unsafe { slices_exp_lt2_neon_impl(a, exp_a, b, exp_b) })
}

/// Pairwise sum `lane0 + lane1` (lowers to `faddp` on `aarch64` while remaining `simd_extract`-clean
/// under cross-arch Miri strict provenance, unlike external `llvm.aarch64.neon.faddv` `vaddvq_f64`).
#[inline]
#[target_feature(enable = "neon")]
fn hsum2_f64(v: float64x2_t) -> f64 {
    vgetq_lane_f64::<0>(v) + vgetq_lane_f64::<1>(v)
}

/// 4-lane NEON inner product matching `dot_scalar_4way`'s `((s0 + s1) + (s2 + s3)) + rem`
/// reduction order to `0` ULP across all lengths and alignments.
#[cfg_attr(target_feature = "neon", inline)]
#[target_feature(enable = "neon")]
fn dot_neon_impl(a: &[f64], b: &[f64]) -> f64 {
    let mut acc01 = vdupq_n_f64(0.0);
    let mut acc23 = vdupq_n_f64(0.0);
    let (quads_a, rem_a) = a.as_chunks::<4>();
    let (quads_b, rem_b) = b.as_chunks::<4>();
    for (qa, qb) in quads_a.iter().zip(quads_b.iter()) {
        let (ca, _) = qa.as_chunks::<2>();
        let (cb, _) = qb.as_chunks::<2>();
        acc01 = vfmaq_f64(acc01, loadu_f64x2(&ca[0]), loadu_f64x2(&cb[0]));
        acc23 = vfmaq_f64(acc23, loadu_f64x2(&ca[1]), loadu_f64x2(&cb[1]));
    }
    let total = hsum2_f64(acc01) + hsum2_f64(acc23);
    let mut rem = 0.0_f64;
    for (&xv, &yv) in rem_a.iter().zip(rem_b.iter()) {
        rem = xv.mul_add(yv, rem);
    }
    total + rem
}

#[inline(always)]
pub(crate) fn dot_neon(a: &[f64], b: &[f64]) -> f64 {
    if has_neon() {
        // SAFETY: `has_neon()` verified NEON support; `a` and `b` are bounds-checked shared slices.
        return unsafe { dot_neon_impl(a, b) };
    }
    super::dot_scalar_4way(a, b)
}

/// Widening `f32 -> f64` NEON inner product matching `blas1::dot_f32_widened` to `0` ULP.
///
/// Finite widened `f32` products have `<= 48 <= 53` significand bits (`0`-ULP exact in binary64),
/// so decoupling `vmulq_f64` from loop-carried `vaddq_f64` halves accumulator latency (`fadd` vs
/// `fmla`) while preserving exact `0`-ULP parity across all finite and non-finite inputs.
#[cfg_attr(target_feature = "neon", inline)]
#[target_feature(enable = "neon")]
fn dot_f32_neon_impl(a: &[f32], b: &[f32]) -> f64 {
    let n = a.len().min(b.len());
    let (a, b) = (&a[..n], &b[..n]);
    let mut acc01 = vdupq_n_f64(0.0);
    let mut acc23 = vdupq_n_f64(0.0);
    let (oct_a, tail_a) = a.as_chunks::<8>();
    let (oct_b, tail_b) = b.as_chunks::<8>();
    for (oa, ob) in oct_a.iter().zip(oct_b.iter()) {
        let (ca, _) = oa.as_chunks::<4>();
        let (cb, _) = ob.as_chunks::<4>();
        let va0 = loadu_f32x4(&ca[0]);
        let vb0 = loadu_f32x4(&cb[0]);
        let va1 = loadu_f32x4(&ca[1]);
        let vb1 = loadu_f32x4(&cb[1]);
        let p0_lo = vmulq_f64(
            vcvt_f64_f32(vget_low_f32(va0)),
            vcvt_f64_f32(vget_low_f32(vb0)),
        );
        let p0_hi = vmulq_f64(vcvt_high_f64_f32(va0), vcvt_high_f64_f32(vb0));
        let p1_lo = vmulq_f64(
            vcvt_f64_f32(vget_low_f32(va1)),
            vcvt_f64_f32(vget_low_f32(vb1)),
        );
        let p1_hi = vmulq_f64(vcvt_high_f64_f32(va1), vcvt_high_f64_f32(vb1));
        acc01 = vaddq_f64(acc01, p0_lo);
        acc23 = vaddq_f64(acc23, p0_hi);
        acc01 = vaddq_f64(acc01, p1_lo);
        acc23 = vaddq_f64(acc23, p1_hi);
    }
    let (quads_a, rem_a) = tail_a.as_chunks::<4>();
    let (quads_b, rem_b) = tail_b.as_chunks::<4>();
    for (qa, qb) in quads_a.iter().zip(quads_b.iter()) {
        let va = loadu_f32x4(qa);
        let vb = loadu_f32x4(qb);
        let p_lo = vmulq_f64(
            vcvt_f64_f32(vget_low_f32(va)),
            vcvt_f64_f32(vget_low_f32(vb)),
        );
        let p_hi = vmulq_f64(vcvt_high_f64_f32(va), vcvt_high_f64_f32(vb));
        acc01 = vaddq_f64(acc01, p_lo);
        acc23 = vaddq_f64(acc23, p_hi);
    }
    let total = hsum2_f64(acc01) + hsum2_f64(acc23);
    let mut rem = 0.0_f64;
    for (&xv, &yv) in rem_a.iter().zip(rem_b.iter()) {
        rem += f64::from(xv) * f64::from(yv);
    }
    total + rem
}

#[inline]
pub(crate) fn try_dot_f32_neon(a: &[f32], b: &[f32]) -> Option<f64> {
    if !has_neon() {
        return None;
    }
    // SAFETY: `has_neon()` verified NEON support; `a` and `b` are valid shared slices.
    Some(unsafe { dot_f32_neon_impl(a, b) })
}

#[cfg_attr(target_feature = "neon", inline)]
#[target_feature(enable = "neon")]
fn axpy_neon_impl(alpha: f64, x: &[f64], y: &mut [f64]) {
    if alpha == 0.0 {
        return;
    }
    let n = x.len().min(y.len());
    let (x, y) = (&x[..n], &mut y[..n]);
    let av = vdupq_n_f64(alpha);
    let (ox, tx) = x.as_chunks::<8>();
    let (oy, ty) = y.as_chunks_mut::<8>();
    for (kx, ky) in ox.iter().zip(oy.iter_mut()) {
        let (cx, _) = kx.as_chunks::<2>();
        let (cy, _) = ky.as_chunks_mut::<2>();
        let r0 = vfmaq_f64(loadu_f64x2(&cy[0]), av, loadu_f64x2(&cx[0]));
        let r1 = vfmaq_f64(loadu_f64x2(&cy[1]), av, loadu_f64x2(&cx[1]));
        let r2 = vfmaq_f64(loadu_f64x2(&cy[2]), av, loadu_f64x2(&cx[2]));
        let r3 = vfmaq_f64(loadu_f64x2(&cy[3]), av, loadu_f64x2(&cx[3]));
        storeu_f64x2(&mut cy[0], r0);
        storeu_f64x2(&mut cy[1], r1);
        storeu_f64x2(&mut cy[2], r2);
        storeu_f64x2(&mut cy[3], r3);
    }
    let (vx, rx) = tx.as_chunks::<2>();
    let (vy, ry) = ty.as_chunks_mut::<2>();
    for (sx, sy) in vx.iter().zip(vy.iter_mut()) {
        let r = vfmaq_f64(loadu_f64x2(sy), av, loadu_f64x2(sx));
        storeu_f64x2(sy, r);
    }
    for (&xv, yv) in rx.iter().zip(ry.iter_mut()) {
        *yv = alpha.mul_add(xv, *yv);
    }
}

#[inline]
pub(crate) fn axpy_neon(alpha: f64, x: &[f64], y: &mut [f64]) {
    if has_neon() {
        // SAFETY: `has_neon()` verified NEON support; `y` is exclusive and `x` is shared.
        unsafe { axpy_neon_impl(alpha, x, y) };
        return;
    }
    super::axpy_scalar_4way(alpha, x, y);
}

#[cfg_attr(target_feature = "neon", inline)]
#[target_feature(enable = "neon")]
fn scal_neon_impl(alpha: f64, x: &mut [f64]) {
    if alpha == 1.0 {
        return;
    }
    let av = vdupq_n_f64(alpha);
    let (ox, tx) = x.as_chunks_mut::<8>();
    for kx in ox {
        let (cx, _) = kx.as_chunks_mut::<2>();
        let r0 = vmulq_f64(av, loadu_f64x2(&cx[0]));
        let r1 = vmulq_f64(av, loadu_f64x2(&cx[1]));
        let r2 = vmulq_f64(av, loadu_f64x2(&cx[2]));
        let r3 = vmulq_f64(av, loadu_f64x2(&cx[3]));
        storeu_f64x2(&mut cx[0], r0);
        storeu_f64x2(&mut cx[1], r1);
        storeu_f64x2(&mut cx[2], r2);
        storeu_f64x2(&mut cx[3], r3);
    }
    let (vx, rx) = tx.as_chunks_mut::<2>();
    for sx in vx {
        let r = vmulq_f64(av, loadu_f64x2(sx));
        storeu_f64x2(sx, r);
    }
    for v in rx {
        *v *= alpha;
    }
}

#[inline]
pub(crate) fn scal_neon(alpha: f64, x: &mut [f64]) {
    if has_neon() {
        // SAFETY: `has_neon()` verified NEON support; `x` is an exclusive mutable slice.
        unsafe { scal_neon_impl(alpha, x) };
        return;
    }
    super::scal_scalar_4way(alpha, x);
}

#[cfg_attr(target_feature = "neon", inline)]
#[target_feature(enable = "neon")]
fn xpby_slices_neon_impl(x: &[f64], beta: f64, y: &mut [f64]) {
    let n = x.len().min(y.len());
    let (x, y) = (&x[..n], &mut y[..n]);
    let bv = vdupq_n_f64(beta);
    let (ox, tx) = x.as_chunks::<8>();
    let (oy, ty) = y.as_chunks_mut::<8>();
    for (kx, ky) in ox.iter().zip(oy.iter_mut()) {
        let (cx, _) = kx.as_chunks::<2>();
        let (cy, _) = ky.as_chunks_mut::<2>();
        let r0 = vfmaq_f64(loadu_f64x2(&cx[0]), bv, loadu_f64x2(&cy[0]));
        let r1 = vfmaq_f64(loadu_f64x2(&cx[1]), bv, loadu_f64x2(&cy[1]));
        let r2 = vfmaq_f64(loadu_f64x2(&cx[2]), bv, loadu_f64x2(&cy[2]));
        let r3 = vfmaq_f64(loadu_f64x2(&cx[3]), bv, loadu_f64x2(&cy[3]));
        storeu_f64x2(&mut cy[0], r0);
        storeu_f64x2(&mut cy[1], r1);
        storeu_f64x2(&mut cy[2], r2);
        storeu_f64x2(&mut cy[3], r3);
    }
    let (vx, rx) = tx.as_chunks::<2>();
    let (vy, ry) = ty.as_chunks_mut::<2>();
    for (sx, sy) in vx.iter().zip(vy.iter_mut()) {
        let r = vfmaq_f64(loadu_f64x2(sx), bv, loadu_f64x2(sy));
        storeu_f64x2(sy, r);
    }
    for (&xi, yi) in rx.iter().zip(ry.iter_mut()) {
        *yi = beta.mul_add(*yi, xi);
    }
}

#[inline]
pub(crate) fn xpby_slices_neon(x: &[f64], beta: f64, y: &mut [f64]) {
    if has_neon() {
        // SAFETY: `has_neon()` verified NEON support; `y` is exclusive and `x` is shared.
        unsafe { xpby_slices_neon_impl(x, beta, y) };
        return;
    }
    for (&xi, yi) in x.iter().zip(y.iter_mut()) {
        *yi = beta.mul_add(*yi, xi);
    }
}

#[cfg_attr(target_feature = "neon", inline)]
#[target_feature(enable = "neon")]
fn binary_slices_neon_impl<const SUB: bool>(dst: &mut [f64], a: &[f64], b: &[f64]) {
    let n = dst.len().min(a.len()).min(b.len());
    let (dst, a, b) = (&mut dst[..n], &a[..n], &b[..n]);
    let (od, td) = dst.as_chunks_mut::<8>();
    let (oa, ta) = a.as_chunks::<8>();
    let (ob, tb) = b.as_chunks::<8>();
    for ((kd, ka), kb) in od.iter_mut().zip(oa.iter()).zip(ob.iter()) {
        let (cd, _) = kd.as_chunks_mut::<2>();
        let (ca, _) = ka.as_chunks::<2>();
        let (cb, _) = kb.as_chunks::<2>();
        for k in 0..4 {
            let va = loadu_f64x2(&ca[k]);
            let vb = loadu_f64x2(&cb[k]);
            let r = if SUB {
                vsubq_f64(va, vb)
            } else {
                vaddq_f64(va, vb)
            };
            storeu_f64x2(&mut cd[k], r);
        }
    }
    let (vd, rd) = td.as_chunks_mut::<2>();
    let (va, ra) = ta.as_chunks::<2>();
    let (vb, rb) = tb.as_chunks::<2>();
    for ((d, x), y) in vd.iter_mut().zip(va.iter()).zip(vb.iter()) {
        let r = if SUB {
            vsubq_f64(loadu_f64x2(x), loadu_f64x2(y))
        } else {
            vaddq_f64(loadu_f64x2(x), loadu_f64x2(y))
        };
        storeu_f64x2(d, r);
    }
    for ((d, &x), &y) in rd.iter_mut().zip(ra.iter()).zip(rb.iter()) {
        *d = if SUB { x - y } else { x + y };
    }
}

#[cfg_attr(target_feature = "neon", inline)]
#[target_feature(enable = "neon")]
fn binary_in_place_neon_impl<const SUB: bool>(dst: &mut [f64], rhs: &[f64]) {
    let n = dst.len().min(rhs.len());
    let (dst, rhs) = (&mut dst[..n], &rhs[..n]);
    let (od, td) = dst.as_chunks_mut::<8>();
    let (or, tr) = rhs.as_chunks::<8>();
    for (kd, kr) in od.iter_mut().zip(or.iter()) {
        let (cd, _) = kd.as_chunks_mut::<2>();
        let (cr, _) = kr.as_chunks::<2>();
        for k in 0..4 {
            let vd = loadu_f64x2(&cd[k]);
            let vr = loadu_f64x2(&cr[k]);
            let r = if SUB {
                vsubq_f64(vd, vr)
            } else {
                vaddq_f64(vd, vr)
            };
            storeu_f64x2(&mut cd[k], r);
        }
    }
    let (vd, rd) = td.as_chunks_mut::<2>();
    let (vr, rr) = tr.as_chunks::<2>();
    for (d, r) in vd.iter_mut().zip(vr.iter()) {
        let res = if SUB {
            vsubq_f64(loadu_f64x2(d), loadu_f64x2(r))
        } else {
            vaddq_f64(loadu_f64x2(d), loadu_f64x2(r))
        };
        storeu_f64x2(d, res);
    }
    for (d, &r) in rd.iter_mut().zip(rr.iter()) {
        if SUB {
            *d -= r;
        } else {
            *d += r;
        }
    }
}

#[inline]
pub(crate) fn add_slices_neon(dst: &mut [f64], a: &[f64], b: &[f64]) {
    if has_neon() {
        // SAFETY: `has_neon()` verified NEON support; `dst` is exclusive and `a`, `b` are shared.
        unsafe { binary_slices_neon_impl::<false>(dst, a, b) };
        return;
    }
    for ((d, &x), &y) in dst.iter_mut().zip(a.iter()).zip(b.iter()) {
        *d = x + y;
    }
}

#[inline]
pub(crate) fn sub_slices_neon(dst: &mut [f64], a: &[f64], b: &[f64]) {
    if has_neon() {
        // SAFETY: `has_neon()` verified NEON support; `dst` is exclusive and `a`, `b` are shared.
        unsafe { binary_slices_neon_impl::<true>(dst, a, b) };
        return;
    }
    for ((d, &x), &y) in dst.iter_mut().zip(a.iter()).zip(b.iter()) {
        *d = x - y;
    }
}

#[inline]
pub(crate) fn add_sub_in_place_neon<const SUB: bool>(dst: &mut [f64], rhs: &[f64]) {
    if has_neon() {
        // SAFETY: `has_neon()` verified NEON support; `dst` is exclusive and `rhs` is shared.
        unsafe { binary_in_place_neon_impl::<SUB>(dst, rhs) };
        return;
    }
    for (d, &r) in dst.iter_mut().zip(rhs.iter()) {
        if SUB {
            *d -= r;
        } else {
            *d += r;
        }
    }
}

#[cfg_attr(target_feature = "neon", inline)]
#[target_feature(enable = "neon")]
fn scale_slices_neon_impl(dst: &mut [f64], alpha: f64, x: &[f64]) {
    let n = dst.len().min(x.len());
    let (dst, x) = (&mut dst[..n], &x[..n]);
    let av = vdupq_n_f64(alpha);
    let (od, td) = dst.as_chunks_mut::<8>();
    let (ox, tx) = x.as_chunks::<8>();
    for (kd, kx) in od.iter_mut().zip(ox.iter()) {
        let (cd, _) = kd.as_chunks_mut::<2>();
        let (cx, _) = kx.as_chunks::<2>();
        storeu_f64x2(&mut cd[0], vmulq_f64(av, loadu_f64x2(&cx[0])));
        storeu_f64x2(&mut cd[1], vmulq_f64(av, loadu_f64x2(&cx[1])));
        storeu_f64x2(&mut cd[2], vmulq_f64(av, loadu_f64x2(&cx[2])));
        storeu_f64x2(&mut cd[3], vmulq_f64(av, loadu_f64x2(&cx[3])));
    }
    let (vd, rd) = td.as_chunks_mut::<2>();
    let (vx, rx) = tx.as_chunks::<2>();
    for (d, s) in vd.iter_mut().zip(vx.iter()) {
        storeu_f64x2(d, vmulq_f64(av, loadu_f64x2(s)));
    }
    for (d, &v) in rd.iter_mut().zip(rx.iter()) {
        *d = alpha * v;
    }
}

#[inline]
pub(crate) fn scale_slices_neon(dst: &mut [f64], alpha: f64, x: &[f64]) {
    if has_neon() {
        // SAFETY: `has_neon()` verified NEON support; `dst` is exclusive and `x` is shared.
        unsafe { scale_slices_neon_impl(dst, alpha, x) };
        return;
    }
    for (d, &v) in dst.iter_mut().zip(x.iter()) {
        *d = alpha * v;
    }
}

#[cfg_attr(target_feature = "neon", inline)]
#[target_feature(enable = "neon")]
fn hadamard_slices_neon_impl(dst: &mut [f64], a: &[f64], b: &[f64]) {
    let n = dst.len().min(a.len()).min(b.len());
    let (dst, a, b) = (&mut dst[..n], &a[..n], &b[..n]);
    let (od, td) = dst.as_chunks_mut::<8>();
    let (oa, ta) = a.as_chunks::<8>();
    let (ob, tb) = b.as_chunks::<8>();
    for ((kd, ka), kb) in od.iter_mut().zip(oa.iter()).zip(ob.iter()) {
        let (cd, _) = kd.as_chunks_mut::<2>();
        let (ca, _) = ka.as_chunks::<2>();
        let (cb, _) = kb.as_chunks::<2>();
        storeu_f64x2(
            &mut cd[0],
            vmulq_f64(loadu_f64x2(&ca[0]), loadu_f64x2(&cb[0])),
        );
        storeu_f64x2(
            &mut cd[1],
            vmulq_f64(loadu_f64x2(&ca[1]), loadu_f64x2(&cb[1])),
        );
        storeu_f64x2(
            &mut cd[2],
            vmulq_f64(loadu_f64x2(&ca[2]), loadu_f64x2(&cb[2])),
        );
        storeu_f64x2(
            &mut cd[3],
            vmulq_f64(loadu_f64x2(&ca[3]), loadu_f64x2(&cb[3])),
        );
    }
    let (vd, rd) = td.as_chunks_mut::<2>();
    let (va, ra) = ta.as_chunks::<2>();
    let (vb, rb) = tb.as_chunks::<2>();
    for ((d, x), y) in vd.iter_mut().zip(va.iter()).zip(vb.iter()) {
        storeu_f64x2(d, vmulq_f64(loadu_f64x2(x), loadu_f64x2(y)));
    }
    for ((d, &u), &v) in rd.iter_mut().zip(ra.iter()).zip(rb.iter()) {
        *d = u * v;
    }
}

#[inline]
pub(crate) fn hadamard_slices_neon(dst: &mut [f64], a: &[f64], b: &[f64]) {
    if has_neon() {
        // SAFETY: `has_neon()` verified NEON support; `dst` is exclusive and `a`, `b` are shared.
        unsafe { hadamard_slices_neon_impl(dst, a, b) };
        return;
    }
    for ((d, &u), &v) in dst.iter_mut().zip(a.iter()).zip(b.iter()) {
        *d = u * v;
    }
}

#[cfg_attr(target_feature = "neon", inline)]
#[target_feature(enable = "neon")]
fn widen_f32_slices_neon_impl(src: &[f32], dst: &mut [f64]) {
    let n = src.len().min(dst.len());
    let (src, dst) = (&src[..n], &mut dst[..n]);
    let (os, ts) = src.as_chunks::<8>();
    let (od, td) = dst.as_chunks_mut::<8>();
    for (ks, kd) in os.iter().zip(od.iter_mut()) {
        let (cs, _) = ks.as_chunks::<4>();
        let (cd, _) = kd.as_chunks_mut::<2>();
        let v0 = loadu_f32x4(&cs[0]);
        let v1 = loadu_f32x4(&cs[1]);
        storeu_f64x2(&mut cd[0], vcvt_f64_f32(vget_low_f32(v0)));
        storeu_f64x2(&mut cd[1], vcvt_high_f64_f32(v0));
        storeu_f64x2(&mut cd[2], vcvt_f64_f32(vget_low_f32(v1)));
        storeu_f64x2(&mut cd[3], vcvt_high_f64_f32(v1));
    }
    let (qs, rs) = ts.as_chunks::<4>();
    let (qd, rd) = td.as_chunks_mut::<4>();
    for (s, d) in qs.iter().zip(qd.iter_mut()) {
        let v = loadu_f32x4(s);
        let (cd, _) = d.as_chunks_mut::<2>();
        storeu_f64x2(&mut cd[0], vcvt_f64_f32(vget_low_f32(v)));
        storeu_f64x2(&mut cd[1], vcvt_high_f64_f32(v));
    }
    for (&sv, dv) in rs.iter().zip(rd.iter_mut()) {
        *dv = f64::from(sv);
    }
}

#[inline]
pub(crate) fn widen_f32_slices_neon(src: &[f32], dst: &mut [f64]) {
    if has_neon() {
        // SAFETY: `has_neon()` verified NEON support; `dst` is exclusive and `src` is shared.
        unsafe { widen_f32_slices_neon_impl(src, dst) };
        return;
    }
    for (&sv, dv) in src.iter().zip(dst.iter_mut()) {
        *dv = f64::from(sv);
    }
}

#[cold]
fn find_first_non_finite_error(x: &[f64]) -> Result<Option<usize>> {
    for (i, &v) in x.iter().enumerate() {
        if !v.is_finite() {
            return Err(Error::NonFiniteInput {
                name: "x".to_owned(),
                index: i,
            });
        }
    }
    Err(Error::NonFiniteInput {
        name: "x".to_owned(),
        index: 0,
    })
}

/// Single-pass 8-wide integer-magnitude NEON `argmax_abs` with exact smallest-index tie-breaking
/// and zero FP instructions on signaling NaNs.
#[cfg_attr(target_feature = "neon", inline)]
#[target_feature(enable = "neon")]
fn argmax_abs_neon_impl(x: &[f64]) -> Result<Option<usize>> {
    if x.is_empty() {
        return Ok(None);
    }
    let abs_mask = vdupq_n_u64(ABS_MASK_U64);
    let mut best_mag = -1_i64;
    let mut best_idx = 0_usize;
    let mut offset = 0_usize;

    let (blocks8, rem8) = x.as_chunks::<8>();
    if !blocks8.is_empty() {
        let neg1: int64x2_t = vdupq_n_s64(-1);
        let step8 = vdupq_n_u64(8);
        let (mut bm0, mut bm1, mut bm2, mut bm3) = (neg1, neg1, neg1, neg1);
        let mut bi0 = loadu_u64x2(&[0, 1]);
        let mut bi1 = loadu_u64x2(&[2, 3]);
        let mut bi2 = loadu_u64x2(&[4, 5]);
        let mut bi3 = loadu_u64x2(&[6, 7]);
        let (mut idx0, mut idx1, mut idx2, mut idx3) = (bi0, bi1, bi2, bi3);

        for blk in blocks8 {
            let (c, _) = blk.as_chunks::<2>();
            let m0 = vreinterpretq_s64_u64(vandq_u64(
                vreinterpretq_u64_f64(loadu_f64x2(&c[0])),
                abs_mask,
            ));
            let m1 = vreinterpretq_s64_u64(vandq_u64(
                vreinterpretq_u64_f64(loadu_f64x2(&c[1])),
                abs_mask,
            ));
            let m2 = vreinterpretq_s64_u64(vandq_u64(
                vreinterpretq_u64_f64(loadu_f64x2(&c[2])),
                abs_mask,
            ));
            let m3 = vreinterpretq_s64_u64(vandq_u64(
                vreinterpretq_u64_f64(loadu_f64x2(&c[3])),
                abs_mask,
            ));

            let g0 = vcgtq_s64(m0, bm0);
            let g1 = vcgtq_s64(m1, bm1);
            let g2 = vcgtq_s64(m2, bm2);
            let g3 = vcgtq_s64(m3, bm3);

            bm0 = vbslq_s64(g0, m0, bm0);
            bm1 = vbslq_s64(g1, m1, bm1);
            bm2 = vbslq_s64(g2, m2, bm2);
            bm3 = vbslq_s64(g3, m3, bm3);

            bi0 = vbslq_u64(g0, idx0, bi0);
            bi1 = vbslq_u64(g1, idx1, bi1);
            bi2 = vbslq_u64(g2, idx2, bi2);
            bi3 = vbslq_u64(g3, idx3, bi3);

            idx0 = vaddq_u64(idx0, step8);
            idx1 = vaddq_u64(idx1, step8);
            idx2 = vaddq_u64(idx2, step8);
            idx3 = vaddq_u64(idx3, step8);
        }

        for (bm, bi) in [(bm0, bi0), (bm1, bi1), (bm2, bi2), (bm3, bi3)] {
            let lanes = [
                (vgetq_lane_s64::<0>(bm), vgetq_lane_u64::<0>(bi) as usize),
                (vgetq_lane_s64::<1>(bm), vgetq_lane_u64::<1>(bi) as usize),
            ];
            for (m, uix) in lanes {
                if m > best_mag || (m == best_mag && uix < best_idx) {
                    best_mag = m;
                    best_idx = uix;
                }
            }
        }
        offset = blocks8.len() * 8;
    }

    for (k, &v) in rem8.iter().enumerate() {
        let m = (v.to_bits() & ABS_MASK_U64) as i64;
        if m > best_mag {
            best_mag = m;
            best_idx = offset + k;
        }
    }

    if best_mag >= INF_MAG_BITS_I64 {
        return find_first_non_finite_error(x);
    }
    Ok(Some(best_idx))
}

#[inline]
pub(crate) fn try_argmax_abs_neon(x: &[f64]) -> Option<Result<Option<usize>>> {
    if !has_neon() {
        return None;
    }
    // SAFETY: `has_neon()` verified NEON support; `x` is a valid shared slice.
    Some(unsafe { argmax_abs_neon_impl(x) })
}

/// Bit-preserving in-register `4 x 4` 32-bit NEON transpose preserving all NaN payload bits.
#[inline]
#[target_feature(enable = "neon")]
fn transpose4_u32_neon(c: [uint32x4_t; 4]) -> [uint32x4_t; 4] {
    let t0 = vreinterpretq_u64_u32(vtrn1q_u32(c[0], c[1]));
    let t1 = vreinterpretq_u64_u32(vtrn2q_u32(c[0], c[1]));
    let t2 = vreinterpretq_u64_u32(vtrn1q_u32(c[2], c[3]));
    let t3 = vreinterpretq_u64_u32(vtrn2q_u32(c[2], c[3]));
    [
        vreinterpretq_u32_u64(vtrn1q_u64(t0, t2)),
        vreinterpretq_u32_u64(vtrn1q_u64(t1, t3)),
        vreinterpretq_u32_u64(vtrn2q_u64(t0, t2)),
        vreinterpretq_u32_u64(vtrn2q_u64(t1, t3)),
    ]
}

#[inline]
#[target_feature(enable = "neon")]
fn xpose_4x4_f64_regs(c: [(float64x2_t, float64x2_t); 4], d: [&mut [f64; 4]; 4]) {
    let out = [
        (vtrn1q_f64(c[0].0, c[1].0), vtrn1q_f64(c[2].0, c[3].0)),
        (vtrn2q_f64(c[0].0, c[1].0), vtrn2q_f64(c[2].0, c[3].0)),
        (vtrn1q_f64(c[0].1, c[1].1), vtrn1q_f64(c[2].1, c[3].1)),
        (vtrn2q_f64(c[0].1, c[1].1), vtrn2q_f64(c[2].1, c[3].1)),
    ];
    for (dst, (lo, hi)) in d.into_iter().zip(out) {
        let (h, _) = dst.as_chunks_mut::<2>();
        storeu_f64x2(&mut h[0], lo);
        storeu_f64x2(&mut h[1], hi);
    }
}

#[inline]
#[target_feature(enable = "neon")]
fn load_f64x4_pair(col: &[f64; 4]) -> (float64x2_t, float64x2_t) {
    let (h, _) = col.as_chunks::<2>();
    (loadu_f64x2(&h[0]), loadu_f64x2(&h[1]))
}

#[inline]
#[target_feature(enable = "neon")]
fn widen_f32x4_pair(col: &[f32; 4]) -> (float64x2_t, float64x2_t) {
    let v = loadu_f32x4(col);
    (vcvt_f64_f32(vget_low_f32(v)), vcvt_high_f64_f32(v))
}

#[inline]
#[target_feature(enable = "neon")]
fn xpose_4x4_f64_neon(c: [&[f64; 4]; 4], d: [&mut [f64; 4]; 4]) {
    xpose_4x4_f64_regs(
        [
            load_f64x4_pair(c[0]),
            load_f64x4_pair(c[1]),
            load_f64x4_pair(c[2]),
            load_f64x4_pair(c[3]),
        ],
        d,
    );
}

#[inline]
#[target_feature(enable = "neon")]
fn xpose_4x4_f32_neon(c: [&[f32; 4]; 4], d: [&mut [f32; 4]; 4]) {
    let tr = transpose4_u32_neon([
        vreinterpretq_u32_f32(loadu_f32x4(c[0])),
        vreinterpretq_u32_f32(loadu_f32x4(c[1])),
        vreinterpretq_u32_f32(loadu_f32x4(c[2])),
        vreinterpretq_u32_f32(loadu_f32x4(c[3])),
    ]);
    for (dst, row_u32) in d.into_iter().zip(tr) {
        storeu_f32x4(dst, vreinterpretq_f32_u32(row_u32));
    }
}

/// Fused NEON `4 x 4` `f32 -> f64` widening transpose: loads `f32` columns via `vld1q_f32`,
/// widens in-register via `vcvt_f64_f32` + `vcvt_high_f64_f32`, transposes via `vtrn1q/2q_f64`,
/// and stores contiguous `f64` rows with zero intermediate buffer.
#[inline]
#[target_feature(enable = "neon")]
fn xpose_4x4_f32_f64_neon(c: [&[f32; 4]; 4], d: [&mut [f64; 4]; 4]) {
    xpose_4x4_f64_regs(
        [
            widen_f32x4_pair(c[0]),
            widen_f32x4_pair(c[1]),
            widen_f32x4_pair(c[2]),
            widen_f32x4_pair(c[3]),
        ],
        d,
    );
}

#[inline]
#[target_feature(enable = "neon")]
fn xpose_2x2_f64_neon(c: [&[f64; 2]; 2], d: [&mut [f64; 2]; 2]) {
    let (a, b) = (loadu_f64x2(c[0]), loadu_f64x2(c[1]));
    storeu_f64x2(d[0], vtrn1q_f64(a, b));
    storeu_f64x2(d[1], vtrn2q_f64(a, b));
}

#[inline]
#[target_feature(enable = "neon")]
fn transpose_2rows_f64_neon(src_base: &[f64], ld: usize, ncols: usize, rows: [&mut [f64]; 2]) {
    let [r0, r1] = rows;
    let (d0, t0) = r0.as_chunks_mut::<2>();
    let (d1, t1) = r1.as_chunks_mut::<2>();
    let nblk = ncols / 2;
    for blk in 0..nblk {
        let base = blk * 2 * ld;
        let (s0, _) = src_base[base..base + 2].as_chunks::<2>();
        let (s1, _) = src_base[base + ld..base + ld + 2].as_chunks::<2>();
        xpose_2x2_f64_neon([&s0[0], &s1[0]], [&mut d0[blk], &mut d1[blk]]);
    }
    if let ([x0], [x1]) = (t0, t1) {
        let col = &src_base[nblk * 2 * ld..nblk * 2 * ld + 2];
        *x0 = col[0];
        *x1 = col[1];
    }
}

super::impl_xpose_strip!(
    transpose_strip_f64_neon,
    "neon",
    f64,
    f64,
    xpose_4x4_f64_neon,
    core::convert::identity
);
super::impl_xpose_strip!(
    transpose_strip_f32_neon,
    "neon",
    f32,
    f32,
    xpose_4x4_f32_neon,
    core::convert::identity
);
super::impl_xpose_strip!(
    transpose_strip_f32_f64_neon,
    "neon",
    f32,
    f64,
    xpose_4x4_f32_f64_neon,
    f64::from
);

#[inline]
fn cast_shared_slice<T: 'static, Dst: 'static>(s: &[T]) -> Option<&[Dst]> {
    if TypeId::of::<T>() != TypeId::of::<Dst>() {
        return None;
    }
    let ptr = s.as_ptr().cast::<Dst>();
    let len = s.len();
    // SAFETY: `TypeId::of::<T>() == TypeId::of::<Dst>()` certifies `T` and `Dst` are identical
    // concrete `'static` types; `ptr` preserves `s`'s shared provenance over `len` elements.
    Some(unsafe { std::slice::from_raw_parts(ptr, len) })
}

#[inline]
fn cast_rows_mut<const H: usize, U: 'static, Dst: 'static>(
    rows: [&mut [U]; H],
) -> Option<[&mut [Dst]; H]> {
    if TypeId::of::<U>() != TypeId::of::<Dst>() {
        return None;
    }
    Some(rows.map(|s| {
        let ptr = s.as_mut_ptr().cast::<Dst>();
        let len = s.len();
        // SAFETY: `TypeId::of::<U>() == TypeId::of::<Dst>()` checked above certifies `U` and
        // `Dst` are identical concrete `'static` types; `ptr` preserves exclusive provenance.
        unsafe { std::slice::from_raw_parts_mut(ptr, len) }
    }))
}

#[inline]
#[target_feature(enable = "neon")]
fn dispatch_strip_neon<const H: usize, T: Float, U: Float>(
    kind: u8,
    src_base: &[T],
    ld: usize,
    ncols: usize,
    rows: [&mut [U]; H],
) {
    match kind {
        0 => {
            if let (Some(s), Some(d)) = (
                cast_shared_slice::<T, f64>(src_base),
                cast_rows_mut::<H, U, f64>(rows),
            ) {
                transpose_strip_f64_neon::<H>(s, ld, ncols, d);
            }
        }
        1 => {
            if let (Some(s), Some(d)) = (
                cast_shared_slice::<T, f32>(src_base),
                cast_rows_mut::<H, U, f32>(rows),
            ) {
                transpose_strip_f32_neon::<H>(s, ld, ncols, d);
            }
        }
        _ => {
            if let (Some(s), Some(d)) = (
                cast_shared_slice::<T, f32>(src_base),
                cast_rows_mut::<H, U, f64>(rows),
            ) {
                transpose_strip_f32_f64_neon::<H>(s, ld, ncols, d);
            }
        }
    }
}

#[cfg_attr(target_feature = "neon", inline)]
#[target_feature(enable = "neon")]
fn transpose_col_to_row_neon_impl<T: Float, U: Float>(
    kind: u8,
    src_data: &[T],
    ld: usize,
    (nrows, ncols): (usize, usize),
    dst: &mut MatMut<'_, U>,
    convert: impl Fn(T) -> U + Copy,
) -> Result<()> {
    if nrows >= 4 {
        super::run_tile_strips!(
            src_data,
            ld,
            nrows,
            ncols,
            dst,
            U,
            dispatch_strip_neon,
            kind
        );
    }
    let mut r_done = nrows / 4 * 4;
    if kind == 0 && nrows - r_done >= 2 {
        let (mut a, mut b) = dst
            .reborrow_mut()
            .subrows_mut(r_done, 2)?
            .split_at_row_mut(1)?;
        let d0 = a
            .row_slice_mut(0, 0, ncols)
            .ok_or_else(super::err_tile_row_span)?;
        let d1 = b
            .row_slice_mut(0, 0, ncols)
            .ok_or_else(super::err_tile_row_span)?;
        if let (Some(sf64), Some(df64)) = (
            cast_shared_slice::<T, f64>(&src_data[r_done..]),
            cast_rows_mut::<2, U, f64>([d0, d1]),
        ) {
            transpose_2rows_f64_neon(sf64, ld, ncols, df64);
        }
        r_done += 2;
    }
    let rem = nrows - r_done;
    if rem > 0 {
        super::copy_rem_rows(src_data, ld, (r_done, rem), ncols, dst, convert)?;
    }
    Ok(())
}

/// Dispatched NEON L1d-blocked `4 x 4` / `2 x 2` column-to-row tile transpose.
#[inline]
pub(crate) fn try_transpose_col_to_row_neon<T: Float, U: Float>(
    src_data: &[T],
    ld: usize,
    nrows: usize,
    ncols: usize,
    dst: &mut MatMut<'_, U>,
    convert: impl Fn(T) -> U + Copy,
) -> Option<Result<()>> {
    let kind = super::tile_transpose_kind::<T, U>()?;
    let min_dim = if kind == 0 { 2 } else { 4 };
    if nrows < min_dim || ncols < min_dim || !has_neon() {
        return None;
    }
    // SAFETY: `has_neon()` verified NEON support; slices are bounds-checked via `as_chunks[_mut]`.
    Some(unsafe {
        transpose_col_to_row_neon_impl(kind, src_data, ld, (nrows, ncols), dst, convert)
    })
}

/// 4-column fused NEON AXPY (`y <- y + x0*c0 + x1*c1 + x2*c2 + x3*c3`) reducing `y` traffic by 4x
/// while accumulating in strictly increasing column order (`0`-ULP identical to `Acc8x4`).
#[inline]
#[target_feature(enable = "neon")]
fn axpy4_cols_neon(y: &mut [f64], cols: [&[f64]; 4], [x0, x1, x2, x3]: [f64; 4]) {
    let (v0, v1, v2, v3) = (
        vdupq_n_f64(x0),
        vdupq_n_f64(x1),
        vdupq_n_f64(x2),
        vdupq_n_f64(x3),
    );
    let [c0, c1, c2, c3] = cols;
    let (y4, y_rem) = y.as_chunks_mut::<4>();
    let (c0_4, c0_r) = c0.as_chunks::<4>();
    let (c1_4, c1_r) = c1.as_chunks::<4>();
    let (c2_4, c2_r) = c2.as_chunks::<4>();
    let (c3_4, c3_r) = c3.as_chunks::<4>();

    for ((((yb, b0), b1), b2), b3) in y4
        .iter_mut()
        .zip(c0_4.iter())
        .zip(c1_4.iter())
        .zip(c2_4.iter())
        .zip(c3_4.iter())
    {
        let (yc, _) = yb.as_chunks_mut::<2>();
        let a0 = b0.as_chunks::<2>().0;
        let a1 = b1.as_chunks::<2>().0;
        let a2 = b2.as_chunks::<2>().0;
        let a3 = b3.as_chunks::<2>().0;

        let mut ylo = loadu_f64x2(&yc[0]);
        let mut yhi = loadu_f64x2(&yc[1]);
        for (vx, ac) in [(v0, a0), (v1, a1), (v2, a2), (v3, a3)] {
            ylo = vfmaq_f64(ylo, loadu_f64x2(&ac[0]), vx);
            yhi = vfmaq_f64(yhi, loadu_f64x2(&ac[1]), vx);
        }
        storeu_f64x2(&mut yc[0], ylo);
        storeu_f64x2(&mut yc[1], yhi);
    }

    for (i, yv) in y_rem.iter_mut().enumerate() {
        let mut acc = *yv;
        acc = c0_r[i].mul_add(x0, acc);
        acc = c1_r[i].mul_add(x1, acc);
        acc = c2_r[i].mul_add(x2, acc);
        acc = c3_r[i].mul_add(x3, acc);
        *yv = acc;
    }
}

/// 4-row simultaneous NEON dot product reusing each loaded `x` chunk across 4 rows while
/// preserving exact `((s0 + s1) + (s2 + s3)) + rem` 4-way FMA order per row.
#[inline]
#[target_feature(enable = "neon")]
fn gemv_rows4_neon(rows: [&[f64]; 4], x: &[f64]) -> [f64; 4] {
    let z = vdupq_n_f64(0.0);
    let mut acc01 = [z; 4];
    let mut acc23 = [z; 4];
    let (qx, rx) = x.as_chunks::<4>();
    let r_chunks = rows.map(|row| row.as_chunks::<4>());

    for (step, xq) in qx.iter().enumerate() {
        let xc = xq.as_chunks::<2>().0;
        let x01 = loadu_f64x2(&xc[0]);
        let x23 = loadu_f64x2(&xc[1]);
        for r in 0..4 {
            let rc = r_chunks[r].0[step].as_chunks::<2>().0;
            acc01[r] = vfmaq_f64(acc01[r], loadu_f64x2(&rc[0]), x01);
            acc23[r] = vfmaq_f64(acc23[r], loadu_f64x2(&rc[1]), x23);
        }
    }

    let mut out = [0.0_f64; 4];
    for r in 0..4 {
        let mut tail = 0.0_f64;
        for (&rv, &xv) in r_chunks[r].1.iter().zip(rx.iter()) {
            tail = rv.mul_add(xv, tail);
        }
        out[r] = (hsum2_f64(acc01[r]) + hsum2_f64(acc23[r])) + tail;
    }
    out
}

/// Register-resident `2 * VECS`-row column-major NEON strip keeping `y` in `float64x2_t`
/// registers across `j = 0..x.len()` in exact sequential FMA order.
#[inline]
#[target_feature(enable = "neon")]
fn gemv_col_strip_neon<const VECS: usize>(
    beta: f64,
    y_dst: &mut [[f64; 2]; VECS],
    alpha: f64,
    a_data: &[f64],
    lda: usize,
    i0: usize,
    x: &[f64],
) {
    let mut acc = [vdupq_n_f64(0.0); VECS];
    if beta == 1.0 {
        for (a, yv) in acc.iter_mut().zip(y_dst.iter()) {
            *a = loadu_f64x2(yv);
        }
    } else if beta != 0.0 {
        let bv = vdupq_n_f64(beta);
        for (a, yv) in acc.iter_mut().zip(y_dst.iter()) {
            *a = vmulq_f64(bv, loadu_f64x2(yv));
        }
    }
    for (j, &xj) in x.iter().enumerate() {
        let axj = alpha * xj;
        if axj != 0.0 {
            let av = vdupq_n_f64(axj);
            let col = a_data[j * lda + i0..j * lda + i0 + 2 * VECS]
                .as_chunks::<2>()
                .0;
            for (a, c) in acc.iter_mut().zip(col.iter()) {
                *a = vfmaq_f64(*a, av, loadu_f64x2(c));
            }
        }
    }
    for (yv, &a) in y_dst.iter_mut().zip(acc.iter()) {
        storeu_f64x2(yv, a);
    }
}

/// 16-row (`8 × float64x2_t`) strip-mined register-resident column-major NEON GEMV for compact
/// row counts (`m <= 64`, `lda <= 64`).
#[target_feature(enable = "neon")]
fn gemv_col_small_m_neon(
    beta: f64,
    y: &mut [f64],
    alpha: f64,
    a_data: &[f64],
    lda: usize,
    x: &[f64],
) {
    let mut i0 = 0_usize;
    let (strips, rem_y) = y.as_chunks_mut::<16>();
    for strip in strips {
        let (v, _) = strip.as_chunks_mut::<2>();
        if let Ok(vecs) = <&mut [[f64; 2]; 8]>::try_from(v) {
            gemv_col_strip_neon::<8>(beta, vecs, alpha, a_data, lda, i0, x);
        }
        i0 += 16;
    }
    let (v_rem, s_rem) = rem_y.as_chunks_mut::<2>();
    if let Ok(vecs) = <&mut [[f64; 2]; 7]>::try_from(&mut *v_rem) {
        gemv_col_strip_neon::<7>(beta, vecs, alpha, a_data, lda, i0, x);
        i0 += 14;
    } else if let Ok(vecs) = <&mut [[f64; 2]; 6]>::try_from(&mut *v_rem) {
        gemv_col_strip_neon::<6>(beta, vecs, alpha, a_data, lda, i0, x);
        i0 += 12;
    } else if let Ok(vecs) = <&mut [[f64; 2]; 5]>::try_from(&mut *v_rem) {
        gemv_col_strip_neon::<5>(beta, vecs, alpha, a_data, lda, i0, x);
        i0 += 10;
    } else if let Ok(vecs) = <&mut [[f64; 2]; 4]>::try_from(&mut *v_rem) {
        gemv_col_strip_neon::<4>(beta, vecs, alpha, a_data, lda, i0, x);
        i0 += 8;
    } else if let Ok(vecs) = <&mut [[f64; 2]; 3]>::try_from(&mut *v_rem) {
        gemv_col_strip_neon::<3>(beta, vecs, alpha, a_data, lda, i0, x);
        i0 += 6;
    } else if let Ok(vecs) = <&mut [[f64; 2]; 2]>::try_from(&mut *v_rem) {
        gemv_col_strip_neon::<2>(beta, vecs, alpha, a_data, lda, i0, x);
        i0 += 4;
    } else if let Ok(vecs) = <&mut [[f64; 2]; 1]>::try_from(&mut *v_rem) {
        gemv_col_strip_neon::<1>(beta, vecs, alpha, a_data, lda, i0, x);
        i0 += 2;
    }
    if let [last] = s_rem {
        let mut acc = if beta == 0.0 {
            0.0
        } else if beta == 1.0 {
            *last
        } else {
            beta * *last
        };
        for (j, &xj) in x.iter().enumerate() {
            let axj = alpha * xj;
            if axj != 0.0 {
                acc = axj.mul_add(a_data[j * lda + i0], acc);
            }
        }
        *last = acc;
    }
}

#[target_feature(enable = "neon")]
fn gemv_mat_neon_impl(beta: f64, y: &mut [f64], alpha: f64, a: MatRef<'_, f64>, x: &[f64]) -> bool {
    let (m, k) = (a.nrows(), a.ncols());
    if m == 0 {
        return true;
    }
    if k == 0 || alpha == 0.0 {
        if beta == 0.0 {
            y.fill(0.0);
        } else if beta != 1.0 {
            scal_neon_impl(beta, y);
        }
        return true;
    }
    if let Some((a_data, rs)) = a.try_strided_row_major() {
        let m4 = m / 4 * 4;
        for i in (0..m4).step_by(4) {
            let rows = [
                &a_data[i * rs..i * rs + k],
                &a_data[(i + 1) * rs..(i + 1) * rs + k],
                &a_data[(i + 2) * rs..(i + 2) * rs + k],
                &a_data[(i + 3) * rs..(i + 3) * rs + k],
            ];
            let dots = gemv_rows4_neon(rows, x);
            for (d, &acc) in dots.iter().enumerate() {
                let slot = &mut y[i + d];
                if beta == 0.0 {
                    *slot = alpha * acc;
                } else if beta == 1.0 {
                    *slot = alpha.mul_add(acc, *slot);
                } else {
                    *slot = alpha.mul_add(acc, beta * *slot);
                }
            }
        }
        for (i, slot) in y.iter_mut().enumerate().skip(m4) {
            let acc = dot_neon_impl(&a_data[i * rs..i * rs + k], x);
            if beta == 0.0 {
                *slot = alpha * acc;
            } else if beta == 1.0 {
                *slot = alpha.mul_add(acc, *slot);
            } else {
                *slot = alpha.mul_add(acc, beta * *slot);
            }
        }
        return true;
    }

    if let Some((a_data, lda)) = a.try_strided_col_major() {
        if m <= 64 && lda <= 64 {
            gemv_col_small_m_neon(beta, &mut y[..m], alpha, a_data, lda, x);
            return true;
        }
        if beta == 0.0 {
            y.fill(0.0);
        } else if beta != 1.0 {
            scal_neon_impl(beta, y);
        }
        let k4 = k / 4 * 4;
        for j in (0..k4).step_by(4) {
            let ax0 = alpha * x[j];
            let ax1 = alpha * x[j + 1];
            let ax2 = alpha * x[j + 2];
            let ax3 = alpha * x[j + 3];
            let c0 = &a_data[j * lda..j * lda + m];
            let c1 = &a_data[(j + 1) * lda..(j + 1) * lda + m];
            let c2 = &a_data[(j + 2) * lda..(j + 2) * lda + m];
            let c3 = &a_data[(j + 3) * lda..(j + 3) * lda + m];
            if ax0 != 0.0 && ax1 != 0.0 && ax2 != 0.0 && ax3 != 0.0 {
                axpy4_cols_neon(y, [c0, c1, c2, c3], [ax0, ax1, ax2, ax3]);
            } else {
                for (ax, col) in [(ax0, c0), (ax1, c1), (ax2, c2), (ax3, c3)] {
                    if ax != 0.0 {
                        axpy_neon_impl(ax, col, y);
                    }
                }
            }
        }
        for (j, &xj) in x.iter().enumerate().skip(k4) {
            let axj = alpha * xj;
            if axj != 0.0 {
                axpy_neon_impl(axj, &a_data[j * lda..j * lda + m], y);
            }
        }
        return true;
    }

    false
}

/// Dispatch entry for Level-2 `gemv` when NEON is available at runtime, returning `true` if `a`
/// had unit-strided rows or columns and was handled directly in NEON.
#[inline]
pub(crate) fn try_gemv_neon(
    beta: f64,
    y: &mut [f64],
    alpha: f64,
    a: MatRef<'_, f64>,
    x: &[f64],
) -> bool {
    if !has_neon() {
        return false;
    }
    // SAFETY: `has_neon()` verified NEON support; `y` is exclusive and `a`, `x` are
    // dimension-checked shared inputs accessed via checked slice operations.
    unsafe { gemv_mat_neon_impl(beta, y, alpha, a, x) }
}

/// Zero-pack Level-2 NEON GEMV fast path for single-column (`n == 1, k <= KC`) `gemm_neon` calls.
#[inline]
pub(super) fn try_gemv_mat_neon(
    beta: f64,
    c: &mut MatMut<'_, f64>,
    alpha: f64,
    a: MatRef<'_, f64>,
    b: MatRef<'_, f64>,
) -> bool {
    if !has_neon() || c.ncols() != 1 || b.ncols() != 1 {
        return false;
    }
    if !(alpha == 1.0 && beta == 0.0) && !a.is_row_major() {
        return false;
    }
    let m = c.nrows();
    let Some(x) = b
        .try_as_col_major_slice()
        .or_else(|| b.try_as_row_major_slice())
    else {
        return false;
    };
    let Some(y) = c.col_slice_mut(0, 0, m) else {
        return false;
    };
    // SAFETY: `has_neon()` verified NEON support; `y` is exclusive and `a`, `x` are shared.
    unsafe { gemv_mat_neon_impl(beta, y, alpha, a, x) }
}

#[cfg(test)]
mod tests {
    use linearspan_core::{Error, Mat, MatMut};

    use super::{
        add_slices_neon, add_sub_in_place_neon, axpy_neon, dot_neon, hadamard_slices_neon,
        scal_neon, scale_slices_neon, scan_fast_path, sub_slices_neon, try_argmax_abs_neon,
        try_dot_f32_neon, try_gemv_mat_neon, try_slice_exp_lt_neon, try_slices_exp_lt2_neon,
        try_transpose_col_to_row_neon, widen_f32_slices_neon, with_fma, xpby_slices_neon,
    };
    use crate::simd::aarch64_neon::has_neon;
    use crate::simd::{axpy_scalar_4way, dot_scalar_4way, scal_scalar_4way};

    #[test]
    fn neon_blas12_scans_and_tile_transpose_match_scalar_zero_ulp() {
        if !has_neon() {
            return;
        }
        let fma_val = with_fma(|| (1.0 + f64::EPSILON).mul_add(1.0 - f64::EPSILON, -1.0));
        assert_eq!(fma_val, -(f64::EPSILON * f64::EPSILON));

        for n in [0_usize, 1, 2, 3, 4, 7, 8, 9, 15, 16, 17, 33] {
            let a: Vec<f64> = (0..n).map(|i| (i as f64) * 0.375 - 2.25).collect();
            let b: Vec<f64> = (0..n).map(|i| 1.5 - (i as f64) * 0.125).collect();
            assert_eq!(
                dot_neon(&a, &b).to_bits(),
                dot_scalar_4way(&a, &b).to_bits()
            );

            let (mut y_n, mut y_s) = (b.clone(), b.clone());
            axpy_neon(-1.25, &a, &mut y_n);
            axpy_scalar_4way(-1.25, &a, &mut y_s);
            assert_eq!(y_n, y_s);

            scal_neon(0.75, &mut y_n);
            scal_scalar_4way(0.75, &mut y_s);
            assert_eq!(y_n, y_s);

            let mut dst = vec![f64::NAN; n];
            add_slices_neon(&mut dst, &a, &b);
            for i in 0..n {
                assert_eq!(dst[i].to_bits(), (a[i] + b[i]).to_bits());
            }
            sub_slices_neon(&mut dst, &a, &b);
            for i in 0..n {
                assert_eq!(dst[i].to_bits(), (a[i] - b[i]).to_bits());
            }
            add_sub_in_place_neon::<false>(&mut dst, &b);
            for i in 0..n {
                assert_eq!(dst[i].to_bits(), ((a[i] - b[i]) + b[i]).to_bits());
            }
            scale_slices_neon(&mut dst, -2.5, &a);
            for i in 0..n {
                assert_eq!(dst[i].to_bits(), (-2.5 * a[i]).to_bits());
            }
            hadamard_slices_neon(&mut dst, &a, &b);
            for i in 0..n {
                assert_eq!(dst[i].to_bits(), (a[i] * b[i]).to_bits());
            }
            let mut yp = b.clone();
            xpby_slices_neon(&a, 0.5, &mut yp);
            for i in 0..n {
                assert_eq!(yp[i].to_bits(), 0.5_f64.mul_add(b[i], a[i]).to_bits());
            }

            let af32: Vec<f32> = (0..n).map(|i| (i as f32) * 0.25 - 1.5).collect();
            let bf32: Vec<f32> = (0..n).map(|i| 0.75 + (i as f32) * 0.125).collect();
            widen_f32_slices_neon(&af32, &mut dst);
            for i in 0..n {
                assert_eq!(dst[i].to_bits(), f64::from(af32[i]).to_bits());
            }
            let got_df32 = try_dot_f32_neon(&af32, &bf32).unwrap();
            let mut s = [0.0_f64; 5];
            for i in 0..n {
                let lane = if i < n / 4 * 4 { i % 4 } else { 4 };
                s[lane] += f64::from(af32[i]) * f64::from(bf32[i]);
            }
            assert_eq!(
                got_df32.to_bits(),
                (((s[0] + s[1]) + (s[2] + s[3])) + s[4]).to_bits()
            );
        }

        // Scans & argmax_abs
        let half = vec![0.5 * f64::MAX; 19];
        assert_eq!(try_slice_exp_lt_neon(&half, 2046), Some(true));
        assert_eq!(try_slice_exp_lt_neon(&half, 2045), Some(false));
        assert_eq!(
            try_slices_exp_lt2_neon(&half, 2046, &half, 1534),
            Some(false)
        );

        let mut m_low = Mat::from_fn(9, 9, |i, j| if i >= j { 1.0 } else { f64::NAN });
        assert!(scan_fast_path::<true>(m_low.as_ref(), true));
        assert!(scan_fast_path::<false>(m_low.as_ref(), true));
        m_low[(4, 2)] = f64::INFINITY;
        assert!(!scan_fast_path::<false>(m_low.as_ref(), true));

        let mut tied = vec![1.0_f64; 19];
        tied[2] = -7.25;
        tied[10] = 7.25;
        assert_eq!(try_argmax_abs_neon(&tied).unwrap().unwrap(), Some(2));
        tied[1] = f64::INFINITY;
        tied[12] = f64::NAN;
        assert!(matches!(
            try_argmax_abs_neon(&tied).unwrap(),
            Err(Error::NonFiniteInput { ref name, index: 1 }) if name == "x"
        ));

        // 4x4/2x2 tile transpose (f32 NaN payload preservation + fused f32->f64 widening + 2x2 f64)
        let snan = f32::from_bits(0x7f80_0123);
        let (m, n, ld, rs) = (5_usize, 7_usize, 7_usize, 9_usize);
        let mut src = vec![0.0_f32; ld * n];
        for c in 0..n {
            for r in 0..m {
                src[r + c * ld] = if (r, c) == (1, 2) {
                    snan
                } else {
                    (r * 7 + c) as f32
                };
            }
        }
        let mut out32 = vec![0.0_f32; m * rs];
        {
            let mut dst = MatMut::from_strided_slice_mut(&mut out32, m, n, rs, 1).unwrap();
            try_transpose_col_to_row_neon(&src, ld, m, n, &mut dst, |v| v)
                .unwrap()
                .unwrap();
        }
        assert_eq!(out32[rs + 2].to_bits(), snan.to_bits());
        let mut out_w = vec![0.0_f64; m * rs];
        {
            let mut dst = MatMut::from_strided_slice_mut(&mut out_w, m, n, rs, 1).unwrap();
            try_transpose_col_to_row_neon(&src, ld, m, n, &mut dst, f64::from)
                .unwrap()
                .unwrap();
        }
        assert!(out_w[rs + 2].is_nan());
        assert_eq!(
            out_w[2 * rs + 3].to_bits(),
            f64::from(src[2 + 3 * ld]).to_bits()
        );
        let src23: Vec<f64> = (0..6).map(|i| (i as f64) * 1.5 - 2.0).collect();
        let mut out23 = vec![0.0_f64; 6];
        {
            let mut dst = MatMut::from_strided_slice_mut(&mut out23, 2, 3, 3, 1).unwrap();
            try_transpose_col_to_row_neon(&src23, 2, 2, 3, &mut dst, |v| v)
                .unwrap()
                .unwrap();
        }
        for r in 0..2 {
            for c in 0..3 {
                assert_eq!(out23[r * 3 + c].to_bits(), src23[r + c * 2].to_bits());
            }
        }

        let a_cm = Mat::from_fn(9, 7, |i, j| (i * 3 + j + 1) as f64 * 0.25);
        let a_rm = a_cm.to_row_major();
        let b_col = Mat::from_fn(7, 1, |i, _| (i as f64) * 0.5 - 1.0);
        let (mut y_cm, mut y_rm) = (Mat::zeros(9, 1), Mat::zeros(9, 1));
        assert!(try_gemv_mat_neon(
            0.0,
            &mut y_cm.as_mut(),
            1.0,
            a_cm.as_ref(),
            b_col.as_ref()
        ));
        assert!(try_gemv_mat_neon(
            0.0,
            &mut y_rm.as_mut(),
            1.0,
            a_rm.as_ref(),
            b_col.as_ref()
        ));
        for i in 0..9 {
            assert!((y_cm[(i, 0)] - y_rm[(i, 0)]).abs() <= 1e-13);
        }

        // Generalized `try_gemv_neon` across compact `m <= 64` strips and general `m > 64`.
        let gemv_ms: &[usize] = if cfg!(miri) {
            &[1, 3, 16, 17]
        } else {
            &[1, 2, 3, 7, 15, 16, 17, 20, 32, 64, 65]
        };
        for &gm in gemv_ms {
            let gn = 19_usize;
            let pad = Mat::from_fn(gm + 2, gn, |i, j| {
                ((i * 5 + j * 3) % 29) as f64 * 0.125 - 1.0
            });
            let sub_cm = pad.as_ref().subrows(1, gm).unwrap();
            let rm_pad = pad.to_row_major();
            let sub_rm = rm_pad.as_ref().subrows(1, gm).unwrap();
            let mut gx: Vec<f64> = (0..gn).map(|j| (j as f64) * 0.25 - 1.5).collect();
            gx[3] = 0.0;
            for beta in [0.0, 1.0, -0.75] {
                let y0: Vec<f64> = (0..gm)
                    .map(|i| {
                        if beta == 0.0 {
                            f64::NAN
                        } else {
                            (i as f64) * 0.5 - 1.0
                        }
                    })
                    .collect();
                let mut got_cm = y0.clone();
                let mut got_rm = y0.clone();
                assert!(super::try_gemv_neon(beta, &mut got_cm, -1.25, sub_cm, &gx));
                assert!(super::try_gemv_neon(beta, &mut got_rm, -1.25, sub_rm, &gx));
                for i in 0..gm {
                    let mut ref_cm = if beta == 0.0 { 0.0 } else { beta * y0[i] };
                    for j in 0..gn {
                        let axj = -1.25 * gx[j];
                        if axj != 0.0 {
                            ref_cm = axj.mul_add(sub_cm[(i, j)], ref_cm);
                        }
                    }
                    assert_eq!(got_cm[i].to_bits(), ref_cm.to_bits());
                    assert!((got_rm[i] - ref_cm).abs() <= 1e-12 * ref_cm.abs().max(1.0));
                }
            }
        }
    }
}
