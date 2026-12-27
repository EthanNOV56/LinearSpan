//! Quarantined `x86_64` AVX2+FMA (`V = 4`) Split-Complex Stockham 1D & strided-batched
//! Radix-2/3/4/5/8 butterfly kernels.
//!
//! Every kernel maintains `0`-ULP bitwise parity with the pure-safe `f64::mul_add` scalar
//! reference in `crate::stockham` and performs zero past-the-end reads or writes under
//! `-Zmiri-strict-provenance`.

#![allow(
    unsafe_code,
    reason = "Quarantined runtime-checked x86_64 AVX2+FMA Stockham FFT kernels verified under miri-avx2."
)]

use std::arch::x86_64::{
    __m256d, _mm256_add_pd, _mm256_fmadd_pd, _mm256_loadu_pd, _mm256_mul_pd,
    _mm256_permute2f128_pd, _mm256_set1_pd, _mm256_storeu_pd, _mm256_sub_pd, _mm256_unpackhi_pd,
    _mm256_unpacklo_pd,
};

use crate::stockham::{
    C3_SIN, C5_COS1, C5_COS2, C5_SIN1, C5_SIN2, butterfly2_scalar, butterfly4_scalar,
    butterfly8_scalar, stockham_stage_1d_scalar, stockham_stage_1d_tail_scalar,
    stockham_stage_batched_range_scalar,
};
use crate::twiddle::{FRAC_1_SQRT_2, StageTwiddles};

/// Runtime CPUID check for `x86_64` AVX2 + FMA support.
#[inline]
#[must_use]
pub(super) fn has_avx2_fma() -> bool {
    std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
}

#[inline]
#[target_feature(enable = "avx2,fma")]
pub(super) fn loadu_pd4(src: &[f64; 4]) -> __m256d {
    let ptr = src.as_ptr();
    // SAFETY: `src` is a live shared `[f64; 4]` (32 initialized bytes, valid provenance),
    // `_mm256_loadu_pd` requires no alignment, and `avx2` is enabled by `#[target_feature]`.
    unsafe { _mm256_loadu_pd(ptr) }
}

#[inline]
#[target_feature(enable = "avx2,fma")]
pub(super) fn storeu_pd4(dst: &mut [f64; 4], val: __m256d) {
    let ptr = dst.as_mut_ptr();
    // SAFETY: `dst` is an exclusive mutable `[f64; 4]` (32 writable bytes, valid provenance),
    // `_mm256_storeu_pd` requires no alignment, and `avx2` is enabled by `#[target_feature]`.
    unsafe { _mm256_storeu_pd(ptr, val) }
}

#[inline]
#[target_feature(enable = "avx2,fma")]
fn loadu_at_pd4(src: &[f64], off: usize) -> __m256d {
    let (chunks, _) = src[off..off + 4].as_chunks::<4>();
    loadu_pd4(&chunks[0])
}

#[inline]
#[target_feature(enable = "avx2,fma")]
fn storeu_at_pd4(dst: &mut [f64], off: usize, val: __m256d) {
    let (chunks, _) = dst[off..off + 4].as_chunks_mut::<4>();
    storeu_pd4(&mut chunks[0], val);
}

#[inline]
#[target_feature(enable = "avx2,fma")]
fn loadu_tw4(slot: &[f64; 8], half: usize) -> __m256d {
    let (halves, _) = slot.as_chunks::<4>();
    loadu_pd4(&halves[half])
}

#[inline]
#[target_feature(enable = "avx2,fma")]
pub(super) fn cmul_twiddle_avx2(
    xr: __m256d,
    xi: __m256d,
    c: __m256d,
    s: __m256d,
    neg_one: __m256d,
) -> (__m256d, __m256d) {
    let zr = _mm256_fmadd_pd(xr, c, _mm256_mul_pd(xi, s));
    let zi = _mm256_fmadd_pd(_mm256_mul_pd(neg_one, xr), s, _mm256_mul_pd(xi, c));
    (zr, zi)
}

#[inline]
#[target_feature(enable = "avx2,fma")]
fn butterfly2_avx2(
    z0r: __m256d,
    z0i: __m256d,
    z1r: __m256d,
    z1i: __m256d,
) -> ((__m256d, __m256d), (__m256d, __m256d)) {
    (
        (_mm256_add_pd(z0r, z1r), _mm256_add_pd(z0i, z1i)),
        (_mm256_sub_pd(z0r, z1r), _mm256_sub_pd(z0i, z1i)),
    )
}

#[inline]
#[target_feature(enable = "avx2,fma")]
fn butterfly3_avx2(
    z0r: __m256d,
    z0i: __m256d,
    z1r: __m256d,
    z1i: __m256d,
    z2r: __m256d,
    z2i: __m256d,
) -> [(__m256d, __m256d); 3] {
    let neg_half = _mm256_set1_pd(-0.5);
    let c3 = _mm256_set1_pd(C3_SIN);
    let nc3 = _mm256_set1_pd(-C3_SIN);
    let s1r = _mm256_add_pd(z1r, z2r);
    let s1i = _mm256_add_pd(z1i, z2i);
    let d1r = _mm256_sub_pd(z1r, z2r);
    let d1i = _mm256_sub_pd(z1i, z2i);
    let mr = _mm256_fmadd_pd(neg_half, s1r, z0r);
    let mi = _mm256_fmadd_pd(neg_half, s1i, z0i);
    [
        (_mm256_add_pd(z0r, s1r), _mm256_add_pd(z0i, s1i)),
        (_mm256_fmadd_pd(c3, d1i, mr), _mm256_fmadd_pd(nc3, d1r, mi)),
        (_mm256_fmadd_pd(nc3, d1i, mr), _mm256_fmadd_pd(c3, d1r, mi)),
    ]
}

#[inline]
#[target_feature(enable = "avx2,fma")]
#[allow(
    clippy::too_many_arguments,
    reason = "Four split-complex AVX2 inputs match the Radix-4 butterfly directly."
)]
fn butterfly4_avx2(
    z0r: __m256d,
    z0i: __m256d,
    z1r: __m256d,
    z1i: __m256d,
    z2r: __m256d,
    z2i: __m256d,
    z3r: __m256d,
    z3i: __m256d,
) -> [(__m256d, __m256d); 4] {
    let t0r = _mm256_add_pd(z0r, z2r);
    let t0i = _mm256_add_pd(z0i, z2i);
    let t1r = _mm256_sub_pd(z0r, z2r);
    let t1i = _mm256_sub_pd(z0i, z2i);
    let t2r = _mm256_add_pd(z1r, z3r);
    let t2i = _mm256_add_pd(z1i, z3i);
    let t3r = _mm256_sub_pd(z1r, z3r);
    let t3i = _mm256_sub_pd(z1i, z3i);
    [
        (_mm256_add_pd(t0r, t2r), _mm256_add_pd(t0i, t2i)),
        (_mm256_add_pd(t1r, t3i), _mm256_sub_pd(t1i, t3r)),
        (_mm256_sub_pd(t0r, t2r), _mm256_sub_pd(t0i, t2i)),
        (_mm256_sub_pd(t1r, t3i), _mm256_add_pd(t1i, t3r)),
    ]
}

#[inline]
#[target_feature(enable = "avx2,fma")]
#[allow(
    clippy::too_many_arguments,
    reason = "Five split-complex AVX2 inputs match the Radix-5 butterfly directly."
)]
fn butterfly5_avx2(
    z0r: __m256d,
    z0i: __m256d,
    z1r: __m256d,
    z1i: __m256d,
    z2r: __m256d,
    z2i: __m256d,
    z3r: __m256d,
    z3i: __m256d,
    z4r: __m256d,
    z4i: __m256d,
) -> [(__m256d, __m256d); 5] {
    let c1 = _mm256_set1_pd(C5_COS1);
    let nc2 = _mm256_set1_pd(-C5_COS2);
    let s1v = _mm256_set1_pd(C5_SIN1);
    let ns1v = _mm256_set1_pd(-C5_SIN1);
    let s2v = _mm256_set1_pd(C5_SIN2);

    let s1r = _mm256_add_pd(z1r, z4r);
    let s1i = _mm256_add_pd(z1i, z4i);
    let d1r = _mm256_sub_pd(z1r, z4r);
    let d1i = _mm256_sub_pd(z1i, z4i);
    let s2r = _mm256_add_pd(z2r, z3r);
    let s2i = _mm256_add_pd(z2i, z3i);
    let d2r = _mm256_sub_pd(z2r, z3r);
    let d2i = _mm256_sub_pd(z2i, z3i);

    let ar = _mm256_add_pd(z0r, _mm256_fmadd_pd(c1, s1r, _mm256_mul_pd(nc2, s2r)));
    let ai = _mm256_add_pd(z0i, _mm256_fmadd_pd(c1, s1i, _mm256_mul_pd(nc2, s2i)));
    let br = _mm256_add_pd(z0r, _mm256_fmadd_pd(nc2, s1r, _mm256_mul_pd(c1, s2r)));
    let bi = _mm256_add_pd(z0i, _mm256_fmadd_pd(nc2, s1i, _mm256_mul_pd(c1, s2i)));

    let qr = _mm256_fmadd_pd(s1v, d1i, _mm256_mul_pd(s2v, d2i));
    let qi = _mm256_fmadd_pd(s1v, d1r, _mm256_mul_pd(s2v, d2r));
    let pr = _mm256_fmadd_pd(s2v, d1i, _mm256_mul_pd(ns1v, d2i));
    let pi = _mm256_fmadd_pd(s2v, d1r, _mm256_mul_pd(ns1v, d2r));

    [
        (
            _mm256_add_pd(z0r, _mm256_add_pd(s1r, s2r)),
            _mm256_add_pd(z0i, _mm256_add_pd(s1i, s2i)),
        ),
        (_mm256_add_pd(ar, qr), _mm256_sub_pd(ai, qi)),
        (_mm256_add_pd(br, pr), _mm256_sub_pd(bi, pi)),
        (_mm256_sub_pd(br, pr), _mm256_add_pd(bi, pi)),
        (_mm256_sub_pd(ar, qr), _mm256_add_pd(ai, qi)),
    ]
}

#[inline]
#[target_feature(enable = "avx2,fma")]
#[allow(
    clippy::too_many_arguments,
    reason = "Eight split-complex AVX2 inputs match the Stage-0 Radix-8 butterfly directly."
)]
fn butterfly8_avx2(
    z0r: __m256d,
    z0i: __m256d,
    z1r: __m256d,
    z1i: __m256d,
    z2r: __m256d,
    z2i: __m256d,
    z3r: __m256d,
    z3i: __m256d,
    z4r: __m256d,
    z4i: __m256d,
    z5r: __m256d,
    z5i: __m256d,
    z6r: __m256d,
    z6i: __m256d,
    z7r: __m256d,
    z7i: __m256d,
) -> [(__m256d, __m256d); 8] {
    let d_pos = _mm256_set1_pd(FRAC_1_SQRT_2);
    let d_neg = _mm256_set1_pd(-FRAC_1_SQRT_2);

    let b0r = _mm256_add_pd(z1r, z5r);
    let b0i = _mm256_add_pd(z1i, z5i);
    let b1r = _mm256_sub_pd(z1r, z5r);
    let b1i = _mm256_sub_pd(z1i, z5i);
    let b2r = _mm256_add_pd(z3r, z7r);
    let b2i = _mm256_add_pd(z3i, z7i);
    let b3r = _mm256_sub_pd(z3r, z7r);
    let b3i = _mm256_sub_pd(z3i, z7i);

    let o0r = _mm256_add_pd(b0r, b2r);
    let o0i = _mm256_add_pd(b0i, b2i);
    let o2r = _mm256_sub_pd(b0r, b2r);
    let o2i = _mm256_sub_pd(b0i, b2i);
    let o1r = _mm256_add_pd(b1r, b3i);
    let o1i = _mm256_sub_pd(b1i, b3r);
    let o3r = _mm256_sub_pd(b1r, b3i);
    let o3i = _mm256_add_pd(b1i, b3r);
    let u1r = _mm256_add_pd(o1r, o1i);
    let u1i = _mm256_sub_pd(o1i, o1r);
    let u3r = _mm256_sub_pd(o3i, o3r);
    let u3i = _mm256_add_pd(o3r, o3i);

    let a0r = _mm256_add_pd(z0r, z4r);
    let a0i = _mm256_add_pd(z0i, z4i);
    let a1r = _mm256_sub_pd(z0r, z4r);
    let a1i = _mm256_sub_pd(z0i, z4i);
    let a2r = _mm256_add_pd(z2r, z6r);
    let a2i = _mm256_add_pd(z2i, z6i);
    let a3r = _mm256_sub_pd(z2r, z6r);
    let a3i = _mm256_sub_pd(z2i, z6i);

    let e0r = _mm256_add_pd(a0r, a2r);
    let e0i = _mm256_add_pd(a0i, a2i);
    let e2r = _mm256_sub_pd(a0r, a2r);
    let e2i = _mm256_sub_pd(a0i, a2i);
    let e1r = _mm256_add_pd(a1r, a3i);
    let e1i = _mm256_sub_pd(a1i, a3r);
    let e3r = _mm256_sub_pd(a1r, a3i);
    let e3i = _mm256_add_pd(a1i, a3r);

    [
        (_mm256_add_pd(e0r, o0r), _mm256_add_pd(e0i, o0i)),
        (
            _mm256_fmadd_pd(d_pos, u1r, e1r),
            _mm256_fmadd_pd(d_pos, u1i, e1i),
        ),
        (_mm256_add_pd(e2r, o2i), _mm256_sub_pd(e2i, o2r)),
        (
            _mm256_fmadd_pd(d_pos, u3r, e3r),
            _mm256_fmadd_pd(d_neg, u3i, e3i),
        ),
        (_mm256_sub_pd(e0r, o0r), _mm256_sub_pd(e0i, o0i)),
        (
            _mm256_fmadd_pd(d_neg, u1r, e1r),
            _mm256_fmadd_pd(d_neg, u1i, e1i),
        ),
        (_mm256_sub_pd(e2r, o2i), _mm256_add_pd(e2i, o2r)),
        (
            _mm256_fmadd_pd(d_neg, u3r, e3r),
            _mm256_fmadd_pd(d_pos, u3i, e3i),
        ),
    ]
}

/// Index offset helper avoiding `0 * step` and `1 * step` in macro expansions.
macro_rules! r8_off {
    ($base:expr, 0, $step:expr) => {
        $base
    };
    ($base:expr, 1, $step:expr) => {
        $base + $step
    };
    ($base:expr, $k:tt, $step:expr) => {
        $base + $k * $step
    };
}

/// Branch load (+ optional just-in-time twiddle multiply) for zero-spill AVX2 Radix-8.
macro_rules! r8_br_avx2 {
    (tw8($sr:expr, $si:expr, $off0:expr, $lm_v:expr, $tw:expr, $half:expr, $neg:expr), $p:tt, $tp:tt, $tc:literal, $ts:literal) => {
        cmul_twiddle_avx2(
            loadu_pd4(&$sr[r8_off!($off0, $p, $lm_v)]),
            loadu_pd4(&$si[r8_off!($off0, $p, $lm_v)]),
            loadu_tw4(&$tw[$tc], $half),
            loadu_tw4(&$tw[$ts], $half),
            $neg,
        )
    };
    (tw_at($sr:expr, $si:expr, $off0:expr, $lm:expr, $cos:expr, $sin:expr, $jj:expr, $l:expr, $neg:expr), $p:tt, $tp:tt, $tc:literal, $ts:literal) => {
        cmul_twiddle_avx2(
            loadu_at_pd4($sr, r8_off!($off0, $p, $lm)),
            loadu_at_pd4($si, r8_off!($off0, $p, $lm)),
            loadu_at_pd4($cos, r8_off!($jj, $tp, $l)),
            loadu_at_pd4($sin, r8_off!($jj, $tp, $l)),
            $neg,
        )
    };
    (untw($sr:expr, $si:expr, $off0:expr, $lm_ss:expr), $p:tt, $tp:tt, $tc:literal, $ts:literal) => {
        (
            loadu_at_pd4($sr, r8_off!($off0, $p, $lm_ss)),
            loadu_at_pd4($si, r8_off!($off0, $p, $lm_ss)),
        )
    };
    (bcast($sr:expr, $si:expr, $off0:expr, $lm_ss:expr, $tw_s:expr, $neg:expr), $p:tt, $tp:tt, $tc:literal, $ts:literal) => {
        cmul_twiddle_avx2(
            loadu_at_pd4($sr, r8_off!($off0, $p, $lm_ss)),
            loadu_at_pd4($si, r8_off!($off0, $p, $lm_ss)),
            _mm256_set1_pd($tw_s[$tc]),
            _mm256_set1_pd($tw_s[$ts]),
            $neg,
        )
    };
}

/// Deferred `z0` load for zero-spill AVX2 Radix-8 epilogue.
macro_rules! r8_z0_avx2 {
    (tw8($sr:expr, $si:expr, $off0:expr, $lm_v:expr, $tw:expr, $half:expr, $neg:expr), re) => {
        loadu_pd4(&$sr[$off0])
    };
    (tw8($sr:expr, $si:expr, $off0:expr, $lm_v:expr, $tw:expr, $half:expr, $neg:expr), im) => {
        loadu_pd4(&$si[$off0])
    };
    ($kind:ident($sr:expr, $si:expr, $off0:expr $(, $rest:expr)*), re) => {
        loadu_at_pd4($sr, $off0)
    };
    ($kind:ident($sr:expr, $si:expr, $off0:expr $(, $rest:expr)*), im) => {
        loadu_at_pd4($si, $off0)
    };
}

/// Output store helper for zero-spill AVX2 Radix-8 epilogue.
macro_rules! r8_st_avx2 {
    (chunks($dr:expr, $di:expr, $jv:expr, $j:expr), re, $u:tt, $val:expr) => {
        storeu_pd4(&mut $dr[r8_off!($j, $u, $jv)], $val)
    };
    (chunks($dr:expr, $di:expr, $jv:expr, $j:expr), im, $u:tt, $val:expr) => {
        storeu_pd4(&mut $di[r8_off!($j, $u, $jv)], $val)
    };
    (strided($dr:expr, $di:expr, $base:expr, $step:expr), re, $u:tt, $val:expr) => {
        storeu_at_pd4($dr, r8_off!($base, $u, $step), $val)
    };
    (strided($dr:expr, $di:expr, $base:expr, $step:expr), im, $u:tt, $val:expr) => {
        storeu_at_pd4($di, r8_off!($base, $u, $step), $val)
    };
}

/// Zero-spill Radix-8 odd-then-even butterfly expanded syntactically inline so peak live
/// state stays within the 16 architectural YMM registers.
macro_rules! radix8_exec_avx2 {
    ($load_kind:ident ( $($la:expr),+ ), $store_kind:ident ( $($sa:expr),+ )) => {{
        let (z1r, z1i) = r8_br_avx2!($load_kind($($la),+), 1, 0, 0, 1);
        let (z5r, z5i) = r8_br_avx2!($load_kind($($la),+), 5, 4, 2, 3);
        let b0r = _mm256_add_pd(z1r, z5r);
        let b0i = _mm256_add_pd(z1i, z5i);
        let b1r = _mm256_sub_pd(z1r, z5r);
        let b1i = _mm256_sub_pd(z1i, z5i);

        let (z3r, z3i) = r8_br_avx2!($load_kind($($la),+), 3, 2, 4, 5);
        let (z7r, z7i) = r8_br_avx2!($load_kind($($la),+), 7, 6, 6, 7);
        let b2r = _mm256_add_pd(z3r, z7r);
        let b2i = _mm256_add_pd(z3i, z7i);
        let b3r = _mm256_sub_pd(z3r, z7r);
        let b3i = _mm256_sub_pd(z3i, z7i);

        let o0r = _mm256_add_pd(b0r, b2r);
        let o0i = _mm256_add_pd(b0i, b2i);
        let o2r = _mm256_sub_pd(b0r, b2r);
        let o2i = _mm256_sub_pd(b0i, b2i);
        let o1r = _mm256_add_pd(b1r, b3i);
        let o1i = _mm256_sub_pd(b1i, b3r);
        let o3r = _mm256_sub_pd(b1r, b3i);
        let o3i = _mm256_add_pd(b1i, b3r);
        let u1r = _mm256_add_pd(o1r, o1i);
        let u1i = _mm256_sub_pd(o1i, o1r);
        let u3r = _mm256_sub_pd(o3i, o3r);
        let u3i = _mm256_add_pd(o3r, o3i);

        let (z2r, z2i) = r8_br_avx2!($load_kind($($la),+), 2, 1, 8, 9);
        let (z6r, z6i) = r8_br_avx2!($load_kind($($la),+), 6, 5, 10, 11);
        let a2r = _mm256_add_pd(z2r, z6r);
        let a2i = _mm256_add_pd(z2i, z6i);
        let a3r = _mm256_sub_pd(z2r, z6r);
        let a3i = _mm256_sub_pd(z2i, z6i);
        let (z4r, z4i) = r8_br_avx2!($load_kind($($la),+), 4, 3, 12, 13);

        let z0r = r8_z0_avx2!($load_kind($($la),+), re);
        let a0r = _mm256_add_pd(z0r, z4r);
        let a1r = _mm256_sub_pd(z0r, z4r);
        let e0r = _mm256_add_pd(a0r, a2r);
        let e2r = _mm256_sub_pd(a0r, a2r);
        r8_st_avx2!($store_kind($($sa),+), re, 0, _mm256_add_pd(e0r, o0r));
        r8_st_avx2!($store_kind($($sa),+), re, 4, _mm256_sub_pd(e0r, o0r));
        r8_st_avx2!($store_kind($($sa),+), re, 2, _mm256_add_pd(e2r, o2i));
        r8_st_avx2!($store_kind($($sa),+), re, 6, _mm256_sub_pd(e2r, o2i));

        let z0i = r8_z0_avx2!($load_kind($($la),+), im);
        let a0i = _mm256_add_pd(z0i, z4i);
        let a1i = _mm256_sub_pd(z0i, z4i);
        let e0i = _mm256_add_pd(a0i, a2i);
        let e2i = _mm256_sub_pd(a0i, a2i);
        r8_st_avx2!($store_kind($($sa),+), im, 0, _mm256_add_pd(e0i, o0i));
        r8_st_avx2!($store_kind($($sa),+), im, 4, _mm256_sub_pd(e0i, o0i));
        r8_st_avx2!($store_kind($($sa),+), im, 2, _mm256_sub_pd(e2i, o2r));
        r8_st_avx2!($store_kind($($sa),+), im, 6, _mm256_add_pd(e2i, o2r));

        let d_pos = _mm256_set1_pd(FRAC_1_SQRT_2);
        let d_neg = _mm256_set1_pd(-FRAC_1_SQRT_2);
        let e1r = _mm256_add_pd(a1r, a3i);
        let e1i = _mm256_sub_pd(a1i, a3r);
        let e3r = _mm256_sub_pd(a1r, a3i);
        let e3i = _mm256_add_pd(a1i, a3r);
        r8_st_avx2!($store_kind($($sa),+), re, 1, _mm256_fmadd_pd(d_pos, u1r, e1r));
        r8_st_avx2!($store_kind($($sa),+), im, 1, _mm256_fmadd_pd(d_pos, u1i, e1i));
        r8_st_avx2!($store_kind($($sa),+), re, 5, _mm256_fmadd_pd(d_neg, u1r, e1r));
        r8_st_avx2!($store_kind($($sa),+), im, 5, _mm256_fmadd_pd(d_neg, u1i, e1i));
        r8_st_avx2!($store_kind($($sa),+), re, 3, _mm256_fmadd_pd(d_pos, u3r, e3r));
        r8_st_avx2!($store_kind($($sa),+), im, 3, _mm256_fmadd_pd(d_neg, u3i, e3i));
        r8_st_avx2!($store_kind($($sa),+), re, 7, _mm256_fmadd_pd(d_neg, u3r, e3r));
        r8_st_avx2!($store_kind($($sa),+), im, 7, _mm256_fmadd_pd(d_pos, u3i, e3i));
    }};
}

#[inline]
#[target_feature(enable = "avx2,fma")]
pub(super) fn transpose4_f64(c: [__m256d; 4]) -> [__m256d; 4] {
    let t0 = _mm256_unpacklo_pd(c[0], c[1]);
    let t1 = _mm256_unpackhi_pd(c[0], c[1]);
    let t2 = _mm256_unpacklo_pd(c[2], c[3]);
    let t3 = _mm256_unpackhi_pd(c[2], c[3]);
    [
        _mm256_permute2f128_pd::<0x20>(t0, t2),
        _mm256_permute2f128_pd::<0x20>(t1, t3),
        _mm256_permute2f128_pd::<0x31>(t0, t2),
        _mm256_permute2f128_pd::<0x31>(t1, t3),
    ]
}

#[inline]
#[target_feature(enable = "avx2,fma")]
pub(super) fn interleave4_f64(a: __m256d, b: __m256d) -> (__m256d, __m256d) {
    let u0 = _mm256_unpacklo_pd(a, b);
    let u1 = _mm256_unpackhi_pd(a, b);
    (
        _mm256_permute2f128_pd::<0x20>(u0, u1),
        _mm256_permute2f128_pd::<0x31>(u0, u1),
    )
}

/// Dispatch 1D Split-Complex Stockham stage on AVX2+FMA.
pub(super) fn stockham_stage_1d_avx2(
    stage: &StageTwiddles,
    src_re: &[f64],
    src_im: &[f64],
    dst_re: &mut [f64],
    dst_im: &mut [f64],
) {
    // SAFETY: Caller verified `has_avx2_fma()` before dispatching here.
    unsafe { stockham_stage_1d_avx2_impl(stage, src_re, src_im, dst_re, dst_im) }
}

#[target_feature(enable = "avx2,fma")]
fn stockham_stage_1d_avx2_impl(
    stage: &StageTwiddles,
    src_re: &[f64],
    src_im: &[f64],
    dst_re: &mut [f64],
    dst_im: &mut [f64],
) {
    let l = stage.l;
    let m = stage.m;
    let lm = l * m;

    // Fast Stage-0 (`l == 1`) vectorized Radix-8, Radix-4, and Radix-2 across 4 `q` indices.
    if l == 1 {
        match stage.radix {
            8 => {
                let q_vec = m / 4;
                let sr: [&[[f64; 4]]; 8] =
                    core::array::from_fn(|p| src_re[p * m..(p + 1) * m].as_chunks::<4>().0);
                let si: [&[[f64; 4]]; 8] =
                    core::array::from_fn(|p| src_im[p * m..(p + 1) * m].as_chunks::<4>().0);
                let (dr, _) = dst_re[..8 * m].as_chunks_mut::<4>();
                let (di, _) = dst_im[..8 * m].as_chunks_mut::<4>();

                for blk in 0..q_vec {
                    let y = butterfly8_avx2(
                        loadu_pd4(&sr[0][blk]),
                        loadu_pd4(&si[0][blk]),
                        loadu_pd4(&sr[1][blk]),
                        loadu_pd4(&si[1][blk]),
                        loadu_pd4(&sr[2][blk]),
                        loadu_pd4(&si[2][blk]),
                        loadu_pd4(&sr[3][blk]),
                        loadu_pd4(&si[3][blk]),
                        loadu_pd4(&sr[4][blk]),
                        loadu_pd4(&si[4][blk]),
                        loadu_pd4(&sr[5][blk]),
                        loadu_pd4(&si[5][blk]),
                        loadu_pd4(&sr[6][blk]),
                        loadu_pd4(&si[6][blk]),
                        loadu_pd4(&sr[7][blk]),
                        loadu_pd4(&si[7][blk]),
                    );
                    let d = 8 * blk;
                    let lo_r = transpose4_f64([y[0].0, y[1].0, y[2].0, y[3].0]);
                    for (k, &v) in lo_r.iter().enumerate() {
                        storeu_pd4(&mut dr[d + 2 * k], v);
                    }
                    let hi_r = transpose4_f64([y[4].0, y[5].0, y[6].0, y[7].0]);
                    for (k, &v) in hi_r.iter().enumerate() {
                        storeu_pd4(&mut dr[d + 2 * k + 1], v);
                    }
                    let lo_i = transpose4_f64([y[0].1, y[1].1, y[2].1, y[3].1]);
                    for (k, &v) in lo_i.iter().enumerate() {
                        storeu_pd4(&mut di[d + 2 * k], v);
                    }
                    let hi_i = transpose4_f64([y[4].1, y[5].1, y[6].1, y[7].1]);
                    for (k, &v) in hi_i.iter().enumerate() {
                        storeu_pd4(&mut di[d + 2 * k + 1], v);
                    }
                }
                for q in (q_vec * 4)..m {
                    let y = butterfly8_scalar(
                        src_re[q],
                        src_im[q],
                        src_re[q + m],
                        src_im[q + m],
                        src_re[q + 2 * m],
                        src_im[q + 2 * m],
                        src_re[q + 3 * m],
                        src_im[q + 3 * m],
                        src_re[q + 4 * m],
                        src_im[q + 4 * m],
                        src_re[q + 5 * m],
                        src_im[q + 5 * m],
                        src_re[q + 6 * m],
                        src_im[q + 6 * m],
                        src_re[q + 7 * m],
                        src_im[q + 7 * m],
                    );
                    let d = 8 * q;
                    for u in 0..8 {
                        dst_re[d + u] = y[u].0;
                        dst_im[d + u] = y[u].1;
                    }
                }
                return;
            }
            4 => {
                let q_vec = m / 4;
                let (s0r, _) = src_re[..m].as_chunks::<4>();
                let (s1r, _) = src_re[m..2 * m].as_chunks::<4>();
                let (s2r, _) = src_re[2 * m..3 * m].as_chunks::<4>();
                let (s3r, _) = src_re[3 * m..4 * m].as_chunks::<4>();
                let (s0i, _) = src_im[..m].as_chunks::<4>();
                let (s1i, _) = src_im[m..2 * m].as_chunks::<4>();
                let (s2i, _) = src_im[2 * m..3 * m].as_chunks::<4>();
                let (s3i, _) = src_im[3 * m..4 * m].as_chunks::<4>();
                let (dr, _) = dst_re[..4 * m].as_chunks_mut::<4>();
                let (di, _) = dst_im[..4 * m].as_chunks_mut::<4>();

                for blk in 0..q_vec {
                    let y = butterfly4_avx2(
                        loadu_pd4(&s0r[blk]),
                        loadu_pd4(&s0i[blk]),
                        loadu_pd4(&s1r[blk]),
                        loadu_pd4(&s1i[blk]),
                        loadu_pd4(&s2r[blk]),
                        loadu_pd4(&s2i[blk]),
                        loadu_pd4(&s3r[blk]),
                        loadu_pd4(&s3i[blk]),
                    );
                    let d = 4 * blk;
                    let tr = transpose4_f64([y[0].0, y[1].0, y[2].0, y[3].0]);
                    for (u, &v) in tr.iter().enumerate() {
                        storeu_pd4(&mut dr[d + u], v);
                    }
                    let ti = transpose4_f64([y[0].1, y[1].1, y[2].1, y[3].1]);
                    for (u, &v) in ti.iter().enumerate() {
                        storeu_pd4(&mut di[d + u], v);
                    }
                }
                for q in (q_vec * 4)..m {
                    let y = butterfly4_scalar(
                        src_re[q],
                        src_im[q],
                        src_re[q + m],
                        src_im[q + m],
                        src_re[q + 2 * m],
                        src_im[q + 2 * m],
                        src_re[q + 3 * m],
                        src_im[q + 3 * m],
                    );
                    let d = 4 * q;
                    for u in 0..4 {
                        dst_re[d + u] = y[u].0;
                        dst_im[d + u] = y[u].1;
                    }
                }
                return;
            }
            2 => {
                let q_vec = m / 4;
                let (s0r, _) = src_re[..m].as_chunks::<4>();
                let (s1r, _) = src_re[m..2 * m].as_chunks::<4>();
                let (s0i, _) = src_im[..m].as_chunks::<4>();
                let (s1i, _) = src_im[m..2 * m].as_chunks::<4>();
                let (dr, _) = dst_re[..2 * m].as_chunks_mut::<4>();
                let (di, _) = dst_im[..2 * m].as_chunks_mut::<4>();

                for blk in 0..q_vec {
                    let (y0, y1) = butterfly2_avx2(
                        loadu_pd4(&s0r[blk]),
                        loadu_pd4(&s0i[blk]),
                        loadu_pd4(&s1r[blk]),
                        loadu_pd4(&s1i[blk]),
                    );
                    let (r0, r1) = interleave4_f64(y0.0, y1.0);
                    let (i0, i1) = interleave4_f64(y0.1, y1.1);
                    storeu_pd4(&mut dr[2 * blk], r0);
                    storeu_pd4(&mut dr[2 * blk + 1], r1);
                    storeu_pd4(&mut di[2 * blk], i0);
                    storeu_pd4(&mut di[2 * blk + 1], i1);
                }
                for q in (q_vec * 4)..m {
                    let (y0, y1) =
                        butterfly2_scalar(src_re[q], src_im[q], src_re[q + m], src_im[q + m]);
                    dst_re[2 * q] = y0.0;
                    dst_im[2 * q] = y0.1;
                    dst_re[2 * q + 1] = y1.0;
                    dst_im[2 * q + 1] = y1.1;
                }
                return;
            }
            _ => {
                stockham_stage_1d_scalar(stage, src_re, src_im, dst_re, dst_im);
                return;
            }
        }
    }

    let j_vec = l / 4;
    let j_done = j_vec * 4;
    let neg_one = _mm256_set1_pd(-1.0);

    match stage.radix {
        2 => {
            let (c1v, _) = stage.cos[..l].as_chunks::<4>();
            let (s1v, _) = stage.sin[..l].as_chunks::<4>();
            for q in 0..m {
                let sb = l * q;
                let db = 2 * l * q;
                let (x0r, _) = src_re[sb..sb + l].as_chunks::<4>();
                let (x0i, _) = src_im[sb..sb + l].as_chunks::<4>();
                let (x1r, _) = src_re[sb + lm..sb + lm + l].as_chunks::<4>();
                let (x1i, _) = src_im[sb + lm..sb + lm + l].as_chunks::<4>();
                let (d0rs, d1rs) = dst_re[db..db + 2 * l].split_at_mut(l);
                let (d0is, d1is) = dst_im[db..db + 2 * l].split_at_mut(l);
                let (d0r, _) = d0rs.as_chunks_mut::<4>();
                let (d1r, _) = d1rs.as_chunks_mut::<4>();
                let (d0i, _) = d0is.as_chunks_mut::<4>();
                let (d1i, _) = d1is.as_chunks_mut::<4>();
                for j in 0..j_vec {
                    let (z1r, z1i) = cmul_twiddle_avx2(
                        loadu_pd4(&x1r[j]),
                        loadu_pd4(&x1i[j]),
                        loadu_pd4(&c1v[j]),
                        loadu_pd4(&s1v[j]),
                        neg_one,
                    );
                    let (y0, y1) =
                        butterfly2_avx2(loadu_pd4(&x0r[j]), loadu_pd4(&x0i[j]), z1r, z1i);
                    storeu_pd4(&mut d0r[j], y0.0);
                    storeu_pd4(&mut d0i[j], y0.1);
                    storeu_pd4(&mut d1r[j], y1.0);
                    storeu_pd4(&mut d1i[j], y1.1);
                }
            }
        }
        3 => {
            let lm2 = 2 * lm;
            let (c1v, _) = stage.cos[..l].as_chunks::<4>();
            let (s1v, _) = stage.sin[..l].as_chunks::<4>();
            let (c2v, _) = stage.cos[l..2 * l].as_chunks::<4>();
            let (s2v, _) = stage.sin[l..2 * l].as_chunks::<4>();
            for q in 0..m {
                let sb = l * q;
                let db = 3 * l * q;
                let (x0r, _) = src_re[sb..sb + l].as_chunks::<4>();
                let (x0i, _) = src_im[sb..sb + l].as_chunks::<4>();
                let (x1r, _) = src_re[sb + lm..sb + lm + l].as_chunks::<4>();
                let (x1i, _) = src_im[sb + lm..sb + lm + l].as_chunks::<4>();
                let (x2r, _) = src_re[sb + lm2..sb + lm2 + l].as_chunks::<4>();
                let (x2i, _) = src_im[sb + lm2..sb + lm2 + l].as_chunks::<4>();
                let (d0rs, rem) = dst_re[db..db + 3 * l].split_at_mut(l);
                let (d1rs, d2rs) = rem.split_at_mut(l);
                let (d0is, rem) = dst_im[db..db + 3 * l].split_at_mut(l);
                let (d1is, d2is) = rem.split_at_mut(l);
                let (d0r, _) = d0rs.as_chunks_mut::<4>();
                let (d1r, _) = d1rs.as_chunks_mut::<4>();
                let (d2r, _) = d2rs.as_chunks_mut::<4>();
                let (d0i, _) = d0is.as_chunks_mut::<4>();
                let (d1i, _) = d1is.as_chunks_mut::<4>();
                let (d2i, _) = d2is.as_chunks_mut::<4>();
                for j in 0..j_vec {
                    let (z1r, z1i) = cmul_twiddle_avx2(
                        loadu_pd4(&x1r[j]),
                        loadu_pd4(&x1i[j]),
                        loadu_pd4(&c1v[j]),
                        loadu_pd4(&s1v[j]),
                        neg_one,
                    );
                    let (z2r, z2i) = cmul_twiddle_avx2(
                        loadu_pd4(&x2r[j]),
                        loadu_pd4(&x2i[j]),
                        loadu_pd4(&c2v[j]),
                        loadu_pd4(&s2v[j]),
                        neg_one,
                    );
                    let y =
                        butterfly3_avx2(loadu_pd4(&x0r[j]), loadu_pd4(&x0i[j]), z1r, z1i, z2r, z2i);
                    storeu_pd4(&mut d0r[j], y[0].0);
                    storeu_pd4(&mut d0i[j], y[0].1);
                    storeu_pd4(&mut d1r[j], y[1].0);
                    storeu_pd4(&mut d1i[j], y[1].1);
                    storeu_pd4(&mut d2r[j], y[2].0);
                    storeu_pd4(&mut d2i[j], y[2].1);
                }
            }
        }
        4 => {
            let lm2 = 2 * lm;
            let lm3 = 3 * lm;
            let (c1v, _) = stage.cos[..l].as_chunks::<4>();
            let (s1v, _) = stage.sin[..l].as_chunks::<4>();
            let (c2v, _) = stage.cos[l..2 * l].as_chunks::<4>();
            let (s2v, _) = stage.sin[l..2 * l].as_chunks::<4>();
            let (c3v, _) = stage.cos[2 * l..3 * l].as_chunks::<4>();
            let (s3v, _) = stage.sin[2 * l..3 * l].as_chunks::<4>();
            for q in 0..m {
                let sb = l * q;
                let db = 4 * l * q;
                let (x0r, _) = src_re[sb..sb + l].as_chunks::<4>();
                let (x0i, _) = src_im[sb..sb + l].as_chunks::<4>();
                let (x1r, _) = src_re[sb + lm..sb + lm + l].as_chunks::<4>();
                let (x1i, _) = src_im[sb + lm..sb + lm + l].as_chunks::<4>();
                let (x2r, _) = src_re[sb + lm2..sb + lm2 + l].as_chunks::<4>();
                let (x2i, _) = src_im[sb + lm2..sb + lm2 + l].as_chunks::<4>();
                let (x3r, _) = src_re[sb + lm3..sb + lm3 + l].as_chunks::<4>();
                let (x3i, _) = src_im[sb + lm3..sb + lm3 + l].as_chunks::<4>();
                let (d0rs, rem) = dst_re[db..db + 4 * l].split_at_mut(l);
                let (d1rs, rem) = rem.split_at_mut(l);
                let (d2rs, d3rs) = rem.split_at_mut(l);
                let (d0is, rem) = dst_im[db..db + 4 * l].split_at_mut(l);
                let (d1is, rem) = rem.split_at_mut(l);
                let (d2is, d3is) = rem.split_at_mut(l);
                let (d0r, _) = d0rs.as_chunks_mut::<4>();
                let (d1r, _) = d1rs.as_chunks_mut::<4>();
                let (d2r, _) = d2rs.as_chunks_mut::<4>();
                let (d3r, _) = d3rs.as_chunks_mut::<4>();
                let (d0i, _) = d0is.as_chunks_mut::<4>();
                let (d1i, _) = d1is.as_chunks_mut::<4>();
                let (d2i, _) = d2is.as_chunks_mut::<4>();
                let (d3i, _) = d3is.as_chunks_mut::<4>();
                for j in 0..j_vec {
                    let (z1r, z1i) = cmul_twiddle_avx2(
                        loadu_pd4(&x1r[j]),
                        loadu_pd4(&x1i[j]),
                        loadu_pd4(&c1v[j]),
                        loadu_pd4(&s1v[j]),
                        neg_one,
                    );
                    let (z2r, z2i) = cmul_twiddle_avx2(
                        loadu_pd4(&x2r[j]),
                        loadu_pd4(&x2i[j]),
                        loadu_pd4(&c2v[j]),
                        loadu_pd4(&s2v[j]),
                        neg_one,
                    );
                    let (z3r, z3i) = cmul_twiddle_avx2(
                        loadu_pd4(&x3r[j]),
                        loadu_pd4(&x3i[j]),
                        loadu_pd4(&c3v[j]),
                        loadu_pd4(&s3v[j]),
                        neg_one,
                    );
                    let y = butterfly4_avx2(
                        loadu_pd4(&x0r[j]),
                        loadu_pd4(&x0i[j]),
                        z1r,
                        z1i,
                        z2r,
                        z2i,
                        z3r,
                        z3i,
                    );
                    storeu_pd4(&mut d0r[j], y[0].0);
                    storeu_pd4(&mut d0i[j], y[0].1);
                    storeu_pd4(&mut d1r[j], y[1].0);
                    storeu_pd4(&mut d1i[j], y[1].1);
                    storeu_pd4(&mut d2r[j], y[2].0);
                    storeu_pd4(&mut d2i[j], y[2].1);
                    storeu_pd4(&mut d3r[j], y[3].0);
                    storeu_pd4(&mut d3i[j], y[3].1);
                }
            }
        }
        5 => {
            let lm2 = 2 * lm;
            let lm3 = 3 * lm;
            let lm4 = 4 * lm;
            let (c1v, _) = stage.cos[..l].as_chunks::<4>();
            let (s1v, _) = stage.sin[..l].as_chunks::<4>();
            let (c2v, _) = stage.cos[l..2 * l].as_chunks::<4>();
            let (s2v, _) = stage.sin[l..2 * l].as_chunks::<4>();
            let (c3v, _) = stage.cos[2 * l..3 * l].as_chunks::<4>();
            let (s3v, _) = stage.sin[2 * l..3 * l].as_chunks::<4>();
            let (c4v, _) = stage.cos[3 * l..4 * l].as_chunks::<4>();
            let (s4v, _) = stage.sin[3 * l..4 * l].as_chunks::<4>();
            for q in 0..m {
                let sb = l * q;
                let db = 5 * l * q;
                let (x0r, _) = src_re[sb..sb + l].as_chunks::<4>();
                let (x0i, _) = src_im[sb..sb + l].as_chunks::<4>();
                let (x1r, _) = src_re[sb + lm..sb + lm + l].as_chunks::<4>();
                let (x1i, _) = src_im[sb + lm..sb + lm + l].as_chunks::<4>();
                let (x2r, _) = src_re[sb + lm2..sb + lm2 + l].as_chunks::<4>();
                let (x2i, _) = src_im[sb + lm2..sb + lm2 + l].as_chunks::<4>();
                let (x3r, _) = src_re[sb + lm3..sb + lm3 + l].as_chunks::<4>();
                let (x3i, _) = src_im[sb + lm3..sb + lm3 + l].as_chunks::<4>();
                let (x4r, _) = src_re[sb + lm4..sb + lm4 + l].as_chunks::<4>();
                let (x4i, _) = src_im[sb + lm4..sb + lm4 + l].as_chunks::<4>();
                let (d0rs, rem) = dst_re[db..db + 5 * l].split_at_mut(l);
                let (d1rs, rem) = rem.split_at_mut(l);
                let (d2rs, rem) = rem.split_at_mut(l);
                let (d3rs, d4rs) = rem.split_at_mut(l);
                let (d0is, rem) = dst_im[db..db + 5 * l].split_at_mut(l);
                let (d1is, rem) = rem.split_at_mut(l);
                let (d2is, rem) = rem.split_at_mut(l);
                let (d3is, d4is) = rem.split_at_mut(l);
                let (d0r, _) = d0rs.as_chunks_mut::<4>();
                let (d1r, _) = d1rs.as_chunks_mut::<4>();
                let (d2r, _) = d2rs.as_chunks_mut::<4>();
                let (d3r, _) = d3rs.as_chunks_mut::<4>();
                let (d4r, _) = d4rs.as_chunks_mut::<4>();
                let (d0i, _) = d0is.as_chunks_mut::<4>();
                let (d1i, _) = d1is.as_chunks_mut::<4>();
                let (d2i, _) = d2is.as_chunks_mut::<4>();
                let (d3i, _) = d3is.as_chunks_mut::<4>();
                let (d4i, _) = d4is.as_chunks_mut::<4>();
                for j in 0..j_vec {
                    let (z1r, z1i) = cmul_twiddle_avx2(
                        loadu_pd4(&x1r[j]),
                        loadu_pd4(&x1i[j]),
                        loadu_pd4(&c1v[j]),
                        loadu_pd4(&s1v[j]),
                        neg_one,
                    );
                    let (z2r, z2i) = cmul_twiddle_avx2(
                        loadu_pd4(&x2r[j]),
                        loadu_pd4(&x2i[j]),
                        loadu_pd4(&c2v[j]),
                        loadu_pd4(&s2v[j]),
                        neg_one,
                    );
                    let (z3r, z3i) = cmul_twiddle_avx2(
                        loadu_pd4(&x3r[j]),
                        loadu_pd4(&x3i[j]),
                        loadu_pd4(&c3v[j]),
                        loadu_pd4(&s3v[j]),
                        neg_one,
                    );
                    let (z4r, z4i) = cmul_twiddle_avx2(
                        loadu_pd4(&x4r[j]),
                        loadu_pd4(&x4i[j]),
                        loadu_pd4(&c4v[j]),
                        loadu_pd4(&s4v[j]),
                        neg_one,
                    );
                    let y = butterfly5_avx2(
                        loadu_pd4(&x0r[j]),
                        loadu_pd4(&x0i[j]),
                        z1r,
                        z1i,
                        z2r,
                        z2i,
                        z3r,
                        z3i,
                        z4r,
                        z4i,
                    );
                    storeu_pd4(&mut d0r[j], y[0].0);
                    storeu_pd4(&mut d0i[j], y[0].1);
                    storeu_pd4(&mut d1r[j], y[1].0);
                    storeu_pd4(&mut d1i[j], y[1].1);
                    storeu_pd4(&mut d2r[j], y[2].0);
                    storeu_pd4(&mut d2i[j], y[2].1);
                    storeu_pd4(&mut d3r[j], y[3].0);
                    storeu_pd4(&mut d3i[j], y[3].1);
                    storeu_pd4(&mut d4r[j], y[4].0);
                    storeu_pd4(&mut d4i[j], y[4].1);
                }
            }
        }
        8 => {
            if !stage.tw8_v8.is_empty() {
                let n_len = 8 * lm;
                let (sr_all, _) = src_re[..n_len].as_chunks::<4>();
                let (si_all, _) = src_im[..n_len].as_chunks::<4>();
                let (dr_all, _) = dst_re[..n_len].as_chunks_mut::<4>();
                let (di_all, _) = dst_im[..n_len].as_chunks_mut::<4>();
                let lm_v = lm / 4;
                let tw8 = &stage.tw8_v8;
                for q in 0..m {
                    let sb_v = j_vec * q;
                    let db_v = 8 * sb_v;
                    let dr_q = &mut dr_all[db_v..db_v + 8 * j_vec];
                    let di_q = &mut di_all[db_v..db_v + 8 * j_vec];
                    for j in 0..j_vec {
                        let off0 = sb_v + j;
                        let tw = &tw8[j >> 1];
                        let half = j & 1;
                        radix8_exec_avx2!(
                            tw8(sr_all, si_all, off0, lm_v, tw, half, neg_one),
                            chunks(dr_q, di_q, j_vec, j)
                        );
                    }
                }
            } else {
                for q in 0..m {
                    let sb = l * q;
                    let db = 8 * l * q;
                    for j in 0..j_vec {
                        let jj = j * 4;
                        let off0 = sb + jj;
                        let d0 = db + jj;
                        radix8_exec_avx2!(
                            tw_at(
                                src_re, src_im, off0, lm, &stage.cos, &stage.sin, jj, l, neg_one
                            ),
                            strided(dst_re, dst_im, d0, l)
                        );
                    }
                }
            }
        }
        _ => {}
    }

    if j_done < l {
        stockham_stage_1d_tail_scalar(stage, j_done, src_re, src_im, dst_re, dst_im);
    }
}

/// Dispatch strided `width`-column batched Split-Complex Stockham stage on AVX2+FMA.
#[allow(
    clippy::too_many_arguments,
    reason = "Strided batched Stockham stage takes stage metadata, width, source/destination row strides, and split-complex planes."
)]
pub(super) fn stockham_stage_batched_strided_avx2(
    stage: &StageTwiddles,
    width: usize,
    src_stride: usize,
    dst_stride: usize,
    src_re: &[f64],
    src_im: &[f64],
    dst_re: &mut [f64],
    dst_im: &mut [f64],
) {
    // SAFETY: Caller verified `has_avx2_fma()` before dispatching here.
    unsafe {
        stockham_stage_batched_strided_avx2_impl(
            stage, width, src_stride, dst_stride, src_re, src_im, dst_re, dst_im,
        );
    }
}

#[target_feature(enable = "avx2,fma")]
#[allow(
    clippy::too_many_arguments,
    reason = "Strided batched Stockham stage takes stage metadata, width, source/destination row strides, and split-complex planes."
)]
fn stockham_stage_batched_strided_avx2_impl(
    stage: &StageTwiddles,
    width: usize,
    src_stride: usize,
    dst_stride: usize,
    src_re: &[f64],
    src_im: &[f64],
    dst_re: &mut [f64],
    dst_im: &mut [f64],
) {
    let l = stage.l;
    let m = stage.m;
    let lm = l * m;
    let w = width;
    let ss = src_stride;
    let ds = dst_stride;
    let c_vec = w / 4;
    let c_done = c_vec * 4;
    let neg_one = _mm256_set1_pd(-1.0);

    match stage.radix {
        2 => {
            for q in 0..m {
                for j in 0..l {
                    let i0 = (l * q + j) * ss;
                    let i1 = (l * q + lm + j) * ss;
                    let o0 = (2 * l * q + j) * ds;
                    let (x0r, _) = src_re[i0..i0 + w].as_chunks::<4>();
                    let (x0i, _) = src_im[i0..i0 + w].as_chunks::<4>();
                    let (x1r, _) = src_re[i1..i1 + w].as_chunks::<4>();
                    let (x1i, _) = src_im[i1..i1 + w].as_chunks::<4>();
                    let (dr0s, dr1s) = dst_re[o0..o0 + l * ds + w].split_at_mut(l * ds);
                    let (di0s, di1s) = dst_im[o0..o0 + l * ds + w].split_at_mut(l * ds);
                    let (d0r, _) = dr0s[..w].as_chunks_mut::<4>();
                    let (d1r, _) = dr1s[..w].as_chunks_mut::<4>();
                    let (d0i, _) = di0s[..w].as_chunks_mut::<4>();
                    let (d1i, _) = di1s[..w].as_chunks_mut::<4>();
                    if l == 1 {
                        for c in 0..c_vec {
                            let (y0, y1) = butterfly2_avx2(
                                loadu_pd4(&x0r[c]),
                                loadu_pd4(&x0i[c]),
                                loadu_pd4(&x1r[c]),
                                loadu_pd4(&x1i[c]),
                            );
                            storeu_pd4(&mut d0r[c], y0.0);
                            storeu_pd4(&mut d0i[c], y0.1);
                            storeu_pd4(&mut d1r[c], y1.0);
                            storeu_pd4(&mut d1i[c], y1.1);
                        }
                    } else {
                        let c1 = _mm256_set1_pd(stage.cos[j]);
                        let s1 = _mm256_set1_pd(stage.sin[j]);
                        for c in 0..c_vec {
                            let (z1r, z1i) = cmul_twiddle_avx2(
                                loadu_pd4(&x1r[c]),
                                loadu_pd4(&x1i[c]),
                                c1,
                                s1,
                                neg_one,
                            );
                            let (y0, y1) =
                                butterfly2_avx2(loadu_pd4(&x0r[c]), loadu_pd4(&x0i[c]), z1r, z1i);
                            storeu_pd4(&mut d0r[c], y0.0);
                            storeu_pd4(&mut d0i[c], y0.1);
                            storeu_pd4(&mut d1r[c], y1.0);
                            storeu_pd4(&mut d1i[c], y1.1);
                        }
                    }
                }
            }
        }
        3 => {
            let lm2 = 2 * lm;
            for q in 0..m {
                for j in 0..l {
                    let i0 = (l * q + j) * ss;
                    let i1 = (l * q + lm + j) * ss;
                    let i2 = (l * q + lm2 + j) * ss;
                    let o0 = (3 * l * q + j) * ds;
                    let (x0r, _) = src_re[i0..i0 + w].as_chunks::<4>();
                    let (x0i, _) = src_im[i0..i0 + w].as_chunks::<4>();
                    let (x1r, _) = src_re[i1..i1 + w].as_chunks::<4>();
                    let (x1i, _) = src_im[i1..i1 + w].as_chunks::<4>();
                    let (x2r, _) = src_re[i2..i2 + w].as_chunks::<4>();
                    let (x2i, _) = src_im[i2..i2 + w].as_chunks::<4>();
                    let (dr0s, rem) = dst_re[o0..o0 + 2 * l * ds + w].split_at_mut(l * ds);
                    let (dr1s, dr2s) = rem.split_at_mut(l * ds);
                    let (di0s, rem) = dst_im[o0..o0 + 2 * l * ds + w].split_at_mut(l * ds);
                    let (di1s, di2s) = rem.split_at_mut(l * ds);
                    let (d0r, _) = dr0s[..w].as_chunks_mut::<4>();
                    let (d1r, _) = dr1s[..w].as_chunks_mut::<4>();
                    let (d2r, _) = dr2s[..w].as_chunks_mut::<4>();
                    let (d0i, _) = di0s[..w].as_chunks_mut::<4>();
                    let (d1i, _) = di1s[..w].as_chunks_mut::<4>();
                    let (d2i, _) = di2s[..w].as_chunks_mut::<4>();
                    if l == 1 {
                        for c in 0..c_vec {
                            let y = butterfly3_avx2(
                                loadu_pd4(&x0r[c]),
                                loadu_pd4(&x0i[c]),
                                loadu_pd4(&x1r[c]),
                                loadu_pd4(&x1i[c]),
                                loadu_pd4(&x2r[c]),
                                loadu_pd4(&x2i[c]),
                            );
                            storeu_pd4(&mut d0r[c], y[0].0);
                            storeu_pd4(&mut d0i[c], y[0].1);
                            storeu_pd4(&mut d1r[c], y[1].0);
                            storeu_pd4(&mut d1i[c], y[1].1);
                            storeu_pd4(&mut d2r[c], y[2].0);
                            storeu_pd4(&mut d2i[c], y[2].1);
                        }
                    } else {
                        let (c1, s1) = (_mm256_set1_pd(stage.cos[j]), _mm256_set1_pd(stage.sin[j]));
                        let (c2, s2) = (
                            _mm256_set1_pd(stage.cos[l + j]),
                            _mm256_set1_pd(stage.sin[l + j]),
                        );
                        for c in 0..c_vec {
                            let (z1r, z1i) = cmul_twiddle_avx2(
                                loadu_pd4(&x1r[c]),
                                loadu_pd4(&x1i[c]),
                                c1,
                                s1,
                                neg_one,
                            );
                            let (z2r, z2i) = cmul_twiddle_avx2(
                                loadu_pd4(&x2r[c]),
                                loadu_pd4(&x2i[c]),
                                c2,
                                s2,
                                neg_one,
                            );
                            let y = butterfly3_avx2(
                                loadu_pd4(&x0r[c]),
                                loadu_pd4(&x0i[c]),
                                z1r,
                                z1i,
                                z2r,
                                z2i,
                            );
                            storeu_pd4(&mut d0r[c], y[0].0);
                            storeu_pd4(&mut d0i[c], y[0].1);
                            storeu_pd4(&mut d1r[c], y[1].0);
                            storeu_pd4(&mut d1i[c], y[1].1);
                            storeu_pd4(&mut d2r[c], y[2].0);
                            storeu_pd4(&mut d2i[c], y[2].1);
                        }
                    }
                }
            }
        }
        4 => {
            let lm2 = 2 * lm;
            let lm3 = 3 * lm;
            for q in 0..m {
                for j in 0..l {
                    let i0 = (l * q + j) * ss;
                    let i1 = (l * q + lm + j) * ss;
                    let i2 = (l * q + lm2 + j) * ss;
                    let i3 = (l * q + lm3 + j) * ss;
                    let o0 = (4 * l * q + j) * ds;
                    let (x0r, _) = src_re[i0..i0 + w].as_chunks::<4>();
                    let (x0i, _) = src_im[i0..i0 + w].as_chunks::<4>();
                    let (x1r, _) = src_re[i1..i1 + w].as_chunks::<4>();
                    let (x1i, _) = src_im[i1..i1 + w].as_chunks::<4>();
                    let (x2r, _) = src_re[i2..i2 + w].as_chunks::<4>();
                    let (x2i, _) = src_im[i2..i2 + w].as_chunks::<4>();
                    let (x3r, _) = src_re[i3..i3 + w].as_chunks::<4>();
                    let (x3i, _) = src_im[i3..i3 + w].as_chunks::<4>();
                    let (dr0s, rem) = dst_re[o0..o0 + 3 * l * ds + w].split_at_mut(l * ds);
                    let (dr1s, rem) = rem.split_at_mut(l * ds);
                    let (dr2s, dr3s) = rem.split_at_mut(l * ds);
                    let (di0s, rem) = dst_im[o0..o0 + 3 * l * ds + w].split_at_mut(l * ds);
                    let (di1s, rem) = rem.split_at_mut(l * ds);
                    let (di2s, di3s) = rem.split_at_mut(l * ds);
                    let (d0r, _) = dr0s[..w].as_chunks_mut::<4>();
                    let (d1r, _) = dr1s[..w].as_chunks_mut::<4>();
                    let (d2r, _) = dr2s[..w].as_chunks_mut::<4>();
                    let (d3r, _) = dr3s[..w].as_chunks_mut::<4>();
                    let (d0i, _) = di0s[..w].as_chunks_mut::<4>();
                    let (d1i, _) = di1s[..w].as_chunks_mut::<4>();
                    let (d2i, _) = di2s[..w].as_chunks_mut::<4>();
                    let (d3i, _) = di3s[..w].as_chunks_mut::<4>();
                    if l == 1 {
                        for c in 0..c_vec {
                            let y = butterfly4_avx2(
                                loadu_pd4(&x0r[c]),
                                loadu_pd4(&x0i[c]),
                                loadu_pd4(&x1r[c]),
                                loadu_pd4(&x1i[c]),
                                loadu_pd4(&x2r[c]),
                                loadu_pd4(&x2i[c]),
                                loadu_pd4(&x3r[c]),
                                loadu_pd4(&x3i[c]),
                            );
                            storeu_pd4(&mut d0r[c], y[0].0);
                            storeu_pd4(&mut d0i[c], y[0].1);
                            storeu_pd4(&mut d1r[c], y[1].0);
                            storeu_pd4(&mut d1i[c], y[1].1);
                            storeu_pd4(&mut d2r[c], y[2].0);
                            storeu_pd4(&mut d2i[c], y[2].1);
                            storeu_pd4(&mut d3r[c], y[3].0);
                            storeu_pd4(&mut d3i[c], y[3].1);
                        }
                    } else {
                        let (c1, s1) = (_mm256_set1_pd(stage.cos[j]), _mm256_set1_pd(stage.sin[j]));
                        let (c2, s2) = (
                            _mm256_set1_pd(stage.cos[l + j]),
                            _mm256_set1_pd(stage.sin[l + j]),
                        );
                        let (c3, s3) = (
                            _mm256_set1_pd(stage.cos[2 * l + j]),
                            _mm256_set1_pd(stage.sin[2 * l + j]),
                        );
                        for c in 0..c_vec {
                            let (z1r, z1i) = cmul_twiddle_avx2(
                                loadu_pd4(&x1r[c]),
                                loadu_pd4(&x1i[c]),
                                c1,
                                s1,
                                neg_one,
                            );
                            let (z2r, z2i) = cmul_twiddle_avx2(
                                loadu_pd4(&x2r[c]),
                                loadu_pd4(&x2i[c]),
                                c2,
                                s2,
                                neg_one,
                            );
                            let (z3r, z3i) = cmul_twiddle_avx2(
                                loadu_pd4(&x3r[c]),
                                loadu_pd4(&x3i[c]),
                                c3,
                                s3,
                                neg_one,
                            );
                            let y = butterfly4_avx2(
                                loadu_pd4(&x0r[c]),
                                loadu_pd4(&x0i[c]),
                                z1r,
                                z1i,
                                z2r,
                                z2i,
                                z3r,
                                z3i,
                            );
                            storeu_pd4(&mut d0r[c], y[0].0);
                            storeu_pd4(&mut d0i[c], y[0].1);
                            storeu_pd4(&mut d1r[c], y[1].0);
                            storeu_pd4(&mut d1i[c], y[1].1);
                            storeu_pd4(&mut d2r[c], y[2].0);
                            storeu_pd4(&mut d2i[c], y[2].1);
                            storeu_pd4(&mut d3r[c], y[3].0);
                            storeu_pd4(&mut d3i[c], y[3].1);
                        }
                    }
                }
            }
        }
        5 => {
            let lm2 = 2 * lm;
            let lm3 = 3 * lm;
            let lm4 = 4 * lm;
            for q in 0..m {
                for j in 0..l {
                    let i0 = (l * q + j) * ss;
                    let i1 = (l * q + lm + j) * ss;
                    let i2 = (l * q + lm2 + j) * ss;
                    let i3 = (l * q + lm3 + j) * ss;
                    let i4 = (l * q + lm4 + j) * ss;
                    let o0 = (5 * l * q + j) * ds;
                    let (x0r, _) = src_re[i0..i0 + w].as_chunks::<4>();
                    let (x0i, _) = src_im[i0..i0 + w].as_chunks::<4>();
                    let (x1r, _) = src_re[i1..i1 + w].as_chunks::<4>();
                    let (x1i, _) = src_im[i1..i1 + w].as_chunks::<4>();
                    let (x2r, _) = src_re[i2..i2 + w].as_chunks::<4>();
                    let (x2i, _) = src_im[i2..i2 + w].as_chunks::<4>();
                    let (x3r, _) = src_re[i3..i3 + w].as_chunks::<4>();
                    let (x3i, _) = src_im[i3..i3 + w].as_chunks::<4>();
                    let (x4r, _) = src_re[i4..i4 + w].as_chunks::<4>();
                    let (x4i, _) = src_im[i4..i4 + w].as_chunks::<4>();
                    let (dr0s, rem) = dst_re[o0..o0 + 4 * l * ds + w].split_at_mut(l * ds);
                    let (dr1s, rem) = rem.split_at_mut(l * ds);
                    let (dr2s, rem) = rem.split_at_mut(l * ds);
                    let (dr3s, dr4s) = rem.split_at_mut(l * ds);
                    let (di0s, rem) = dst_im[o0..o0 + 4 * l * ds + w].split_at_mut(l * ds);
                    let (di1s, rem) = rem.split_at_mut(l * ds);
                    let (di2s, rem) = rem.split_at_mut(l * ds);
                    let (di3s, di4s) = rem.split_at_mut(l * ds);
                    let (d0r, _) = dr0s[..w].as_chunks_mut::<4>();
                    let (d1r, _) = dr1s[..w].as_chunks_mut::<4>();
                    let (d2r, _) = dr2s[..w].as_chunks_mut::<4>();
                    let (d3r, _) = dr3s[..w].as_chunks_mut::<4>();
                    let (d4r, _) = dr4s[..w].as_chunks_mut::<4>();
                    let (d0i, _) = di0s[..w].as_chunks_mut::<4>();
                    let (d1i, _) = di1s[..w].as_chunks_mut::<4>();
                    let (d2i, _) = di2s[..w].as_chunks_mut::<4>();
                    let (d3i, _) = di3s[..w].as_chunks_mut::<4>();
                    let (d4i, _) = di4s[..w].as_chunks_mut::<4>();
                    if l == 1 {
                        for c in 0..c_vec {
                            let y = butterfly5_avx2(
                                loadu_pd4(&x0r[c]),
                                loadu_pd4(&x0i[c]),
                                loadu_pd4(&x1r[c]),
                                loadu_pd4(&x1i[c]),
                                loadu_pd4(&x2r[c]),
                                loadu_pd4(&x2i[c]),
                                loadu_pd4(&x3r[c]),
                                loadu_pd4(&x3i[c]),
                                loadu_pd4(&x4r[c]),
                                loadu_pd4(&x4i[c]),
                            );
                            storeu_pd4(&mut d0r[c], y[0].0);
                            storeu_pd4(&mut d0i[c], y[0].1);
                            storeu_pd4(&mut d1r[c], y[1].0);
                            storeu_pd4(&mut d1i[c], y[1].1);
                            storeu_pd4(&mut d2r[c], y[2].0);
                            storeu_pd4(&mut d2i[c], y[2].1);
                            storeu_pd4(&mut d3r[c], y[3].0);
                            storeu_pd4(&mut d3i[c], y[3].1);
                            storeu_pd4(&mut d4r[c], y[4].0);
                            storeu_pd4(&mut d4i[c], y[4].1);
                        }
                    } else {
                        let (c1, s1) = (_mm256_set1_pd(stage.cos[j]), _mm256_set1_pd(stage.sin[j]));
                        let (c2, s2) = (
                            _mm256_set1_pd(stage.cos[l + j]),
                            _mm256_set1_pd(stage.sin[l + j]),
                        );
                        let (c3, s3) = (
                            _mm256_set1_pd(stage.cos[2 * l + j]),
                            _mm256_set1_pd(stage.sin[2 * l + j]),
                        );
                        let (c4, s4) = (
                            _mm256_set1_pd(stage.cos[3 * l + j]),
                            _mm256_set1_pd(stage.sin[3 * l + j]),
                        );
                        for c in 0..c_vec {
                            let (z1r, z1i) = cmul_twiddle_avx2(
                                loadu_pd4(&x1r[c]),
                                loadu_pd4(&x1i[c]),
                                c1,
                                s1,
                                neg_one,
                            );
                            let (z2r, z2i) = cmul_twiddle_avx2(
                                loadu_pd4(&x2r[c]),
                                loadu_pd4(&x2i[c]),
                                c2,
                                s2,
                                neg_one,
                            );
                            let (z3r, z3i) = cmul_twiddle_avx2(
                                loadu_pd4(&x3r[c]),
                                loadu_pd4(&x3i[c]),
                                c3,
                                s3,
                                neg_one,
                            );
                            let (z4r, z4i) = cmul_twiddle_avx2(
                                loadu_pd4(&x4r[c]),
                                loadu_pd4(&x4i[c]),
                                c4,
                                s4,
                                neg_one,
                            );
                            let y = butterfly5_avx2(
                                loadu_pd4(&x0r[c]),
                                loadu_pd4(&x0i[c]),
                                z1r,
                                z1i,
                                z2r,
                                z2i,
                                z3r,
                                z3i,
                                z4r,
                                z4i,
                            );
                            storeu_pd4(&mut d0r[c], y[0].0);
                            storeu_pd4(&mut d0i[c], y[0].1);
                            storeu_pd4(&mut d1r[c], y[1].0);
                            storeu_pd4(&mut d1i[c], y[1].1);
                            storeu_pd4(&mut d2r[c], y[2].0);
                            storeu_pd4(&mut d2i[c], y[2].1);
                            storeu_pd4(&mut d3r[c], y[3].0);
                            storeu_pd4(&mut d3i[c], y[3].1);
                            storeu_pd4(&mut d4r[c], y[4].0);
                            storeu_pd4(&mut d4i[c], y[4].1);
                        }
                    }
                }
            }
        }
        8 if c_vec > 0 => {
            let lm_ss = lm * ss;
            if l == 1 {
                for q in 0..m {
                    let i0 = q * ss;
                    let o0 = 8 * q * ds;
                    for c in 0..c_vec {
                        let cc = c * 4;
                        let off0 = i0 + cc;
                        let d0 = o0 + cc;
                        radix8_exec_avx2!(
                            untw(src_re, src_im, off0, lm_ss),
                            strided(dst_re, dst_im, d0, ds)
                        );
                    }
                }
            } else {
                let l_ds = l * ds;
                for j in 0..l {
                    let tw_s = [
                        stage.cos[j],
                        stage.sin[j],
                        stage.cos[4 * l + j],
                        stage.sin[4 * l + j],
                        stage.cos[2 * l + j],
                        stage.sin[2 * l + j],
                        stage.cos[6 * l + j],
                        stage.sin[6 * l + j],
                        stage.cos[l + j],
                        stage.sin[l + j],
                        stage.cos[5 * l + j],
                        stage.sin[5 * l + j],
                        stage.cos[3 * l + j],
                        stage.sin[3 * l + j],
                    ];
                    for q in 0..m {
                        let i0 = (l * q + j) * ss;
                        let o0 = (8 * l * q + j) * ds;
                        for c in 0..c_vec {
                            let cc = c * 4;
                            let off0 = i0 + cc;
                            let d0 = o0 + cc;
                            radix8_exec_avx2!(
                                bcast(src_re, src_im, off0, lm_ss, tw_s, neg_one),
                                strided(dst_re, dst_im, d0, l_ds)
                            );
                        }
                    }
                }
            }
        }
        _ => {}
    }

    if c_done < w {
        stockham_stage_batched_range_scalar(
            stage, ss, ds, c_done, w, src_re, src_im, dst_re, dst_im,
        );
    }
}
