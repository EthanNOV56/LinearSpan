//! Quarantined `aarch64` NEON (`ASIMD`, `V = 2`) Split-Complex Stockham 1D (including `l == 1`
//! Radix-2/4/8) & strided-batched Radix-2/3/4/5/8 butterfly kernels.
//!
//! Every kernel maintains `0`-ULP bitwise parity with the pure-safe `f64::mul_add` scalar
//! reference in `crate::stockham` and performs zero past-the-end reads or writes under
//! `-Zmiri-strict-provenance`.

#![allow(
    unsafe_code,
    reason = "Quarantined runtime-checked aarch64 NEON Stockham FFT kernels verified against scalar mul_add oracle."
)]

use core::arch::aarch64::{
    float64x2_t, vaddq_f64, vdupq_n_f64, vfmaq_f64, vld1q_f64, vmulq_f64, vst1q_f64, vsubq_f64,
    vtrn1q_f64, vtrn2q_f64,
};

use crate::stockham::{
    C3_SIN, C5_COS1, C5_COS2, C5_SIN1, C5_SIN2, butterfly2_scalar, butterfly4_scalar,
    butterfly8_scalar, stockham_stage_1d_scalar, stockham_stage_1d_tail_scalar,
    stockham_stage_batched_range_scalar,
};
use crate::twiddle::{FRAC_1_SQRT_2, StageTwiddles};

/// Runtime/compile-time check for `aarch64` NEON (`ASIMD`) support.
#[inline]
#[must_use]
pub(super) fn has_neon() -> bool {
    cfg!(target_feature = "neon")
        || (!cfg!(miri) && std::arch::is_aarch64_feature_detected!("neon"))
}

#[inline]
#[target_feature(enable = "neon")]
pub(super) fn loadu_f64x2(src: &[f64; 2]) -> float64x2_t {
    let ptr = src.as_ptr();
    // SAFETY: `src` is a live shared `[f64; 2]` (16 initialized bytes, valid provenance),
    // `vld1q_f64` requires no 16-byte alignment, and `neon` is enabled by `#[target_feature]`.
    unsafe { vld1q_f64(ptr) }
}

#[inline]
#[target_feature(enable = "neon")]
pub(super) fn storeu_f64x2(dst: &mut [f64; 2], val: float64x2_t) {
    let ptr = dst.as_mut_ptr();
    // SAFETY: `dst` is an exclusive mutable `[f64; 2]` (16 writable bytes, valid provenance),
    // `vst1q_f64` requires no 16-byte alignment, and `neon` is enabled by `#[target_feature]`.
    unsafe { vst1q_f64(ptr, val) }
}

#[inline]
#[target_feature(enable = "neon")]
fn loadu_at_f64x2(src: &[f64], off: usize) -> float64x2_t {
    let (chunks, _) = src[off..off + 2].as_chunks::<2>();
    loadu_f64x2(&chunks[0])
}

#[inline]
#[target_feature(enable = "neon")]
fn storeu_at_f64x2(dst: &mut [f64], off: usize, val: float64x2_t) {
    let (chunks, _) = dst[off..off + 2].as_chunks_mut::<2>();
    storeu_f64x2(&mut chunks[0], val);
}

#[inline]
#[target_feature(enable = "neon")]
fn loadu_tw2(slot: &[f64; 8], qtr: usize) -> float64x2_t {
    let (qtrs, _) = slot.as_chunks::<2>();
    loadu_f64x2(&qtrs[qtr])
}

#[inline]
#[target_feature(enable = "neon")]
pub(super) fn cmul_twiddle_neon(
    xr: float64x2_t,
    xi: float64x2_t,
    c: float64x2_t,
    s: float64x2_t,
    neg_one: float64x2_t,
) -> (float64x2_t, float64x2_t) {
    let zr = vfmaq_f64(vmulq_f64(xi, s), xr, c);
    let zi = vfmaq_f64(vmulq_f64(xi, c), vmulq_f64(neg_one, xr), s);
    (zr, zi)
}

#[inline]
#[target_feature(enable = "neon")]
fn butterfly2_neon(
    z0r: float64x2_t,
    z0i: float64x2_t,
    z1r: float64x2_t,
    z1i: float64x2_t,
) -> ((float64x2_t, float64x2_t), (float64x2_t, float64x2_t)) {
    (
        (vaddq_f64(z0r, z1r), vaddq_f64(z0i, z1i)),
        (vsubq_f64(z0r, z1r), vsubq_f64(z0i, z1i)),
    )
}

#[inline]
#[target_feature(enable = "neon")]
fn butterfly3_neon(
    z0r: float64x2_t,
    z0i: float64x2_t,
    z1r: float64x2_t,
    z1i: float64x2_t,
    z2r: float64x2_t,
    z2i: float64x2_t,
) -> [(float64x2_t, float64x2_t); 3] {
    let neg_half = vdupq_n_f64(-0.5);
    let c3 = vdupq_n_f64(C3_SIN);
    let nc3 = vdupq_n_f64(-C3_SIN);
    let s1r = vaddq_f64(z1r, z2r);
    let s1i = vaddq_f64(z1i, z2i);
    let d1r = vsubq_f64(z1r, z2r);
    let d1i = vsubq_f64(z1i, z2i);
    let mr = vfmaq_f64(z0r, neg_half, s1r);
    let mi = vfmaq_f64(z0i, neg_half, s1i);
    [
        (vaddq_f64(z0r, s1r), vaddq_f64(z0i, s1i)),
        (vfmaq_f64(mr, c3, d1i), vfmaq_f64(mi, nc3, d1r)),
        (vfmaq_f64(mr, nc3, d1i), vfmaq_f64(mi, c3, d1r)),
    ]
}

#[inline]
#[target_feature(enable = "neon")]
#[allow(
    clippy::too_many_arguments,
    reason = "Four split-complex NEON inputs match the Radix-4 butterfly directly."
)]
fn butterfly4_neon(
    z0r: float64x2_t,
    z0i: float64x2_t,
    z1r: float64x2_t,
    z1i: float64x2_t,
    z2r: float64x2_t,
    z2i: float64x2_t,
    z3r: float64x2_t,
    z3i: float64x2_t,
) -> [(float64x2_t, float64x2_t); 4] {
    let t0r = vaddq_f64(z0r, z2r);
    let t0i = vaddq_f64(z0i, z2i);
    let t1r = vsubq_f64(z0r, z2r);
    let t1i = vsubq_f64(z0i, z2i);
    let t2r = vaddq_f64(z1r, z3r);
    let t2i = vaddq_f64(z1i, z3i);
    let t3r = vsubq_f64(z1r, z3r);
    let t3i = vsubq_f64(z1i, z3i);
    [
        (vaddq_f64(t0r, t2r), vaddq_f64(t0i, t2i)),
        (vaddq_f64(t1r, t3i), vsubq_f64(t1i, t3r)),
        (vsubq_f64(t0r, t2r), vsubq_f64(t0i, t2i)),
        (vsubq_f64(t1r, t3i), vaddq_f64(t1i, t3r)),
    ]
}

#[inline]
#[target_feature(enable = "neon")]
#[allow(
    clippy::too_many_arguments,
    reason = "Five split-complex NEON inputs match the Radix-5 butterfly directly."
)]
fn butterfly5_neon(
    z0r: float64x2_t,
    z0i: float64x2_t,
    z1r: float64x2_t,
    z1i: float64x2_t,
    z2r: float64x2_t,
    z2i: float64x2_t,
    z3r: float64x2_t,
    z3i: float64x2_t,
    z4r: float64x2_t,
    z4i: float64x2_t,
) -> [(float64x2_t, float64x2_t); 5] {
    let c1 = vdupq_n_f64(C5_COS1);
    let nc2 = vdupq_n_f64(-C5_COS2);
    let s1v = vdupq_n_f64(C5_SIN1);
    let ns1v = vdupq_n_f64(-C5_SIN1);
    let s2v = vdupq_n_f64(C5_SIN2);

    let s1r = vaddq_f64(z1r, z4r);
    let s1i = vaddq_f64(z1i, z4i);
    let d1r = vsubq_f64(z1r, z4r);
    let d1i = vsubq_f64(z1i, z4i);
    let s2r = vaddq_f64(z2r, z3r);
    let s2i = vaddq_f64(z2i, z3i);
    let d2r = vsubq_f64(z2r, z3r);
    let d2i = vsubq_f64(z2i, z3i);

    let ar = vaddq_f64(z0r, vfmaq_f64(vmulq_f64(nc2, s2r), c1, s1r));
    let ai = vaddq_f64(z0i, vfmaq_f64(vmulq_f64(nc2, s2i), c1, s1i));
    let br = vaddq_f64(z0r, vfmaq_f64(vmulq_f64(c1, s2r), nc2, s1r));
    let bi = vaddq_f64(z0i, vfmaq_f64(vmulq_f64(c1, s2i), nc2, s1i));

    let qr = vfmaq_f64(vmulq_f64(s2v, d2i), s1v, d1i);
    let qi = vfmaq_f64(vmulq_f64(s2v, d2r), s1v, d1r);
    let pr = vfmaq_f64(vmulq_f64(ns1v, d2i), s2v, d1i);
    let pi = vfmaq_f64(vmulq_f64(ns1v, d2r), s2v, d1r);

    [
        (
            vaddq_f64(z0r, vaddq_f64(s1r, s2r)),
            vaddq_f64(z0i, vaddq_f64(s1i, s2i)),
        ),
        (vaddq_f64(ar, qr), vsubq_f64(ai, qi)),
        (vaddq_f64(br, pr), vsubq_f64(bi, pi)),
        (vsubq_f64(br, pr), vaddq_f64(bi, pi)),
        (vsubq_f64(ar, qr), vaddq_f64(ai, qi)),
    ]
}

#[inline]
#[target_feature(enable = "neon")]
#[allow(
    clippy::too_many_arguments,
    reason = "Eight split-complex NEON inputs match the Radix-8 butterfly directly."
)]
fn butterfly8_neon(
    z0r: float64x2_t,
    z0i: float64x2_t,
    z1r: float64x2_t,
    z1i: float64x2_t,
    z2r: float64x2_t,
    z2i: float64x2_t,
    z3r: float64x2_t,
    z3i: float64x2_t,
    z4r: float64x2_t,
    z4i: float64x2_t,
    z5r: float64x2_t,
    z5i: float64x2_t,
    z6r: float64x2_t,
    z6i: float64x2_t,
    z7r: float64x2_t,
    z7i: float64x2_t,
) -> [(float64x2_t, float64x2_t); 8] {
    let d_pos = vdupq_n_f64(FRAC_1_SQRT_2);
    let d_neg = vdupq_n_f64(-FRAC_1_SQRT_2);

    let b0r = vaddq_f64(z1r, z5r);
    let b0i = vaddq_f64(z1i, z5i);
    let b1r = vsubq_f64(z1r, z5r);
    let b1i = vsubq_f64(z1i, z5i);
    let b2r = vaddq_f64(z3r, z7r);
    let b2i = vaddq_f64(z3i, z7i);
    let b3r = vsubq_f64(z3r, z7r);
    let b3i = vsubq_f64(z3i, z7i);

    let o0r = vaddq_f64(b0r, b2r);
    let o0i = vaddq_f64(b0i, b2i);
    let o2r = vsubq_f64(b0r, b2r);
    let o2i = vsubq_f64(b0i, b2i);
    let o1r = vaddq_f64(b1r, b3i);
    let o1i = vsubq_f64(b1i, b3r);
    let o3r = vsubq_f64(b1r, b3i);
    let o3i = vaddq_f64(b1i, b3r);
    let u1r = vaddq_f64(o1r, o1i);
    let u1i = vsubq_f64(o1i, o1r);
    let u3r = vsubq_f64(o3i, o3r);
    let u3i = vaddq_f64(o3r, o3i);

    let a0r = vaddq_f64(z0r, z4r);
    let a0i = vaddq_f64(z0i, z4i);
    let a1r = vsubq_f64(z0r, z4r);
    let a1i = vsubq_f64(z0i, z4i);
    let a2r = vaddq_f64(z2r, z6r);
    let a2i = vaddq_f64(z2i, z6i);
    let a3r = vsubq_f64(z2r, z6r);
    let a3i = vsubq_f64(z2i, z6i);

    let e0r = vaddq_f64(a0r, a2r);
    let e0i = vaddq_f64(a0i, a2i);
    let e2r = vsubq_f64(a0r, a2r);
    let e2i = vsubq_f64(a0i, a2i);
    let e1r = vaddq_f64(a1r, a3i);
    let e1i = vsubq_f64(a1i, a3r);
    let e3r = vsubq_f64(a1r, a3i);
    let e3i = vaddq_f64(a1i, a3r);

    [
        (vaddq_f64(e0r, o0r), vaddq_f64(e0i, o0i)),
        (vfmaq_f64(e1r, d_pos, u1r), vfmaq_f64(e1i, d_pos, u1i)),
        (vaddq_f64(e2r, o2i), vsubq_f64(e2i, o2r)),
        (vfmaq_f64(e3r, d_pos, u3r), vfmaq_f64(e3i, d_neg, u3i)),
        (vsubq_f64(e0r, o0r), vsubq_f64(e0i, o0i)),
        (vfmaq_f64(e1r, d_neg, u1r), vfmaq_f64(e1i, d_neg, u1i)),
        (vsubq_f64(e2r, o2i), vaddq_f64(e2i, o2r)),
        (vfmaq_f64(e3r, d_neg, u3r), vfmaq_f64(e3i, d_pos, u3i)),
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

/// Branch load (+ optional just-in-time twiddle multiply) for zero-spill NEON Radix-8.
macro_rules! r8_br_neon {
    (tw8($sr:expr, $si:expr, $off0:expr, $lm_v:expr, $tw:expr, $qtr:expr, $neg:expr), $p:tt, $tp:tt, $tc:literal, $ts:literal) => {
        cmul_twiddle_neon(
            loadu_f64x2(&$sr[r8_off!($off0, $p, $lm_v)]),
            loadu_f64x2(&$si[r8_off!($off0, $p, $lm_v)]),
            loadu_tw2(&$tw[$tc], $qtr),
            loadu_tw2(&$tw[$ts], $qtr),
            $neg,
        )
    };
    (tw_at($sr:expr, $si:expr, $off0:expr, $lm:expr, $cos:expr, $sin:expr, $jj:expr, $l:expr, $neg:expr), $p:tt, $tp:tt, $tc:literal, $ts:literal) => {
        cmul_twiddle_neon(
            loadu_at_f64x2($sr, r8_off!($off0, $p, $lm)),
            loadu_at_f64x2($si, r8_off!($off0, $p, $lm)),
            loadu_at_f64x2($cos, r8_off!($jj, $tp, $l)),
            loadu_at_f64x2($sin, r8_off!($jj, $tp, $l)),
            $neg,
        )
    };
    (untw($sr:expr, $si:expr, $off0:expr, $lm_ss:expr), $p:tt, $tp:tt, $tc:literal, $ts:literal) => {
        (
            loadu_at_f64x2($sr, r8_off!($off0, $p, $lm_ss)),
            loadu_at_f64x2($si, r8_off!($off0, $p, $lm_ss)),
        )
    };
    (bcast($sr:expr, $si:expr, $off0:expr, $lm_ss:expr, $tw_s:expr, $neg:expr), $p:tt, $tp:tt, $tc:literal, $ts:literal) => {
        cmul_twiddle_neon(
            loadu_at_f64x2($sr, r8_off!($off0, $p, $lm_ss)),
            loadu_at_f64x2($si, r8_off!($off0, $p, $lm_ss)),
            vdupq_n_f64($tw_s[$tc]),
            vdupq_n_f64($tw_s[$ts]),
            $neg,
        )
    };
}

/// Deferred `z0` load for zero-spill NEON Radix-8 epilogue.
macro_rules! r8_z0_neon {
    (tw8($sr:expr, $si:expr, $off0:expr, $lm_v:expr, $tw:expr, $qtr:expr, $neg:expr), re) => {
        loadu_f64x2(&$sr[$off0])
    };
    (tw8($sr:expr, $si:expr, $off0:expr, $lm_v:expr, $tw:expr, $qtr:expr, $neg:expr), im) => {
        loadu_f64x2(&$si[$off0])
    };
    ($kind:ident($sr:expr, $si:expr, $off0:expr $(, $rest:expr)*), re) => {
        loadu_at_f64x2($sr, $off0)
    };
    ($kind:ident($sr:expr, $si:expr, $off0:expr $(, $rest:expr)*), im) => {
        loadu_at_f64x2($si, $off0)
    };
}

/// Output store helper for zero-spill NEON Radix-8 epilogue.
macro_rules! r8_st_neon {
    (chunks($dr:expr, $di:expr, $jv:expr, $j:expr), re, $u:tt, $val:expr) => {
        storeu_f64x2(&mut $dr[r8_off!($j, $u, $jv)], $val)
    };
    (chunks($dr:expr, $di:expr, $jv:expr, $j:expr), im, $u:tt, $val:expr) => {
        storeu_f64x2(&mut $di[r8_off!($j, $u, $jv)], $val)
    };
    (strided($dr:expr, $di:expr, $base:expr, $step:expr), re, $u:tt, $val:expr) => {
        storeu_at_f64x2($dr, r8_off!($base, $u, $step), $val)
    };
    (strided($dr:expr, $di:expr, $base:expr, $step:expr), im, $u:tt, $val:expr) => {
        storeu_at_f64x2($di, r8_off!($base, $u, $step), $val)
    };
}

/// Zero-spill Radix-8 odd-then-even butterfly expanded syntactically inline for NEON
/// (`vfmaq_f64(acc, a, b)`).
macro_rules! radix8_exec_neon {
    ($load_kind:ident ( $($la:expr),+ ), $store_kind:ident ( $($sa:expr),+ )) => {{
        let (z1r, z1i) = r8_br_neon!($load_kind($($la),+), 1, 0, 0, 1);
        let (z5r, z5i) = r8_br_neon!($load_kind($($la),+), 5, 4, 2, 3);
        let b0r = vaddq_f64(z1r, z5r);
        let b0i = vaddq_f64(z1i, z5i);
        let b1r = vsubq_f64(z1r, z5r);
        let b1i = vsubq_f64(z1i, z5i);

        let (z3r, z3i) = r8_br_neon!($load_kind($($la),+), 3, 2, 4, 5);
        let (z7r, z7i) = r8_br_neon!($load_kind($($la),+), 7, 6, 6, 7);
        let b2r = vaddq_f64(z3r, z7r);
        let b2i = vaddq_f64(z3i, z7i);
        let b3r = vsubq_f64(z3r, z7r);
        let b3i = vsubq_f64(z3i, z7i);

        let o0r = vaddq_f64(b0r, b2r);
        let o0i = vaddq_f64(b0i, b2i);
        let o2r = vsubq_f64(b0r, b2r);
        let o2i = vsubq_f64(b0i, b2i);
        let o1r = vaddq_f64(b1r, b3i);
        let o1i = vsubq_f64(b1i, b3r);
        let o3r = vsubq_f64(b1r, b3i);
        let o3i = vaddq_f64(b1i, b3r);
        let u1r = vaddq_f64(o1r, o1i);
        let u1i = vsubq_f64(o1i, o1r);
        let u3r = vsubq_f64(o3i, o3r);
        let u3i = vaddq_f64(o3r, o3i);

        let (z2r, z2i) = r8_br_neon!($load_kind($($la),+), 2, 1, 8, 9);
        let (z6r, z6i) = r8_br_neon!($load_kind($($la),+), 6, 5, 10, 11);
        let a2r = vaddq_f64(z2r, z6r);
        let a2i = vaddq_f64(z2i, z6i);
        let a3r = vsubq_f64(z2r, z6r);
        let a3i = vsubq_f64(z2i, z6i);
        let (z4r, z4i) = r8_br_neon!($load_kind($($la),+), 4, 3, 12, 13);

        let z0r = r8_z0_neon!($load_kind($($la),+), re);
        let a0r = vaddq_f64(z0r, z4r);
        let a1r = vsubq_f64(z0r, z4r);
        let e0r = vaddq_f64(a0r, a2r);
        let e2r = vsubq_f64(a0r, a2r);
        r8_st_neon!($store_kind($($sa),+), re, 0, vaddq_f64(e0r, o0r));
        r8_st_neon!($store_kind($($sa),+), re, 4, vsubq_f64(e0r, o0r));
        r8_st_neon!($store_kind($($sa),+), re, 2, vaddq_f64(e2r, o2i));
        r8_st_neon!($store_kind($($sa),+), re, 6, vsubq_f64(e2r, o2i));

        let z0i = r8_z0_neon!($load_kind($($la),+), im);
        let a0i = vaddq_f64(z0i, z4i);
        let a1i = vsubq_f64(z0i, z4i);
        let e0i = vaddq_f64(a0i, a2i);
        let e2i = vsubq_f64(a0i, a2i);
        r8_st_neon!($store_kind($($sa),+), im, 0, vaddq_f64(e0i, o0i));
        r8_st_neon!($store_kind($($sa),+), im, 4, vsubq_f64(e0i, o0i));
        r8_st_neon!($store_kind($($sa),+), im, 2, vsubq_f64(e2i, o2r));
        r8_st_neon!($store_kind($($sa),+), im, 6, vaddq_f64(e2i, o2r));

        let d_pos = vdupq_n_f64(FRAC_1_SQRT_2);
        let d_neg = vdupq_n_f64(-FRAC_1_SQRT_2);
        let e1r = vaddq_f64(a1r, a3i);
        let e1i = vsubq_f64(a1i, a3r);
        let e3r = vsubq_f64(a1r, a3i);
        let e3i = vaddq_f64(a1i, a3r);
        r8_st_neon!($store_kind($($sa),+), re, 1, vfmaq_f64(e1r, d_pos, u1r));
        r8_st_neon!($store_kind($($sa),+), im, 1, vfmaq_f64(e1i, d_pos, u1i));
        r8_st_neon!($store_kind($($sa),+), re, 5, vfmaq_f64(e1r, d_neg, u1r));
        r8_st_neon!($store_kind($($sa),+), im, 5, vfmaq_f64(e1i, d_neg, u1i));
        r8_st_neon!($store_kind($($sa),+), re, 3, vfmaq_f64(e3r, d_pos, u3r));
        r8_st_neon!($store_kind($($sa),+), im, 3, vfmaq_f64(e3i, d_neg, u3i));
        r8_st_neon!($store_kind($($sa),+), re, 7, vfmaq_f64(e3r, d_neg, u3r));
        r8_st_neon!($store_kind($($sa),+), im, 7, vfmaq_f64(e3i, d_pos, u3i));
    }};
}

/// Dispatch 1D Split-Complex Stockham stage on NEON.
pub(super) fn stockham_stage_1d_neon(
    stage: &StageTwiddles,
    src_re: &[f64],
    src_im: &[f64],
    dst_re: &mut [f64],
    dst_im: &mut [f64],
) {
    // SAFETY: Caller verified `has_neon()` before dispatching here.
    unsafe { stockham_stage_1d_neon_impl(stage, src_re, src_im, dst_re, dst_im) }
}

#[target_feature(enable = "neon")]
fn stockham_stage_1d_neon_impl(
    stage: &StageTwiddles,
    src_re: &[f64],
    src_im: &[f64],
    dst_re: &mut [f64],
    dst_im: &mut [f64],
) {
    let l = stage.l;
    let m = stage.m;
    let lm = l * m;

    // Fast Stage-0 (`l == 1`) vectorized Radix-8, Radix-4, and Radix-2 across 2 `q` indices.
    if l == 1 {
        match stage.radix {
            8 => {
                let q_vec = m / 2;
                let sr: [&[[f64; 2]]; 8] =
                    core::array::from_fn(|p| src_re[p * m..(p + 1) * m].as_chunks::<2>().0);
                let si: [&[[f64; 2]]; 8] =
                    core::array::from_fn(|p| src_im[p * m..(p + 1) * m].as_chunks::<2>().0);
                let (dr, _) = dst_re[..8 * m].as_chunks_mut::<2>();
                let (di, _) = dst_im[..8 * m].as_chunks_mut::<2>();

                for blk in 0..q_vec {
                    let y = butterfly8_neon(
                        loadu_f64x2(&sr[0][blk]),
                        loadu_f64x2(&si[0][blk]),
                        loadu_f64x2(&sr[1][blk]),
                        loadu_f64x2(&si[1][blk]),
                        loadu_f64x2(&sr[2][blk]),
                        loadu_f64x2(&si[2][blk]),
                        loadu_f64x2(&sr[3][blk]),
                        loadu_f64x2(&si[3][blk]),
                        loadu_f64x2(&sr[4][blk]),
                        loadu_f64x2(&si[4][blk]),
                        loadu_f64x2(&sr[5][blk]),
                        loadu_f64x2(&si[5][blk]),
                        loadu_f64x2(&sr[6][blk]),
                        loadu_f64x2(&si[6][blk]),
                        loadu_f64x2(&sr[7][blk]),
                        loadu_f64x2(&si[7][blk]),
                    );
                    let d = 8 * blk;
                    for p in 0..4 {
                        storeu_f64x2(&mut dr[d + p], vtrn1q_f64(y[2 * p].0, y[2 * p + 1].0));
                        storeu_f64x2(&mut dr[d + 4 + p], vtrn2q_f64(y[2 * p].0, y[2 * p + 1].0));
                        storeu_f64x2(&mut di[d + p], vtrn1q_f64(y[2 * p].1, y[2 * p + 1].1));
                        storeu_f64x2(&mut di[d + 4 + p], vtrn2q_f64(y[2 * p].1, y[2 * p + 1].1));
                    }
                }
                for q in (q_vec * 2)..m {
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
                let q_vec = m / 2;
                let (s0r, _) = src_re[..m].as_chunks::<2>();
                let (s1r, _) = src_re[m..2 * m].as_chunks::<2>();
                let (s2r, _) = src_re[2 * m..3 * m].as_chunks::<2>();
                let (s3r, _) = src_re[3 * m..4 * m].as_chunks::<2>();
                let (s0i, _) = src_im[..m].as_chunks::<2>();
                let (s1i, _) = src_im[m..2 * m].as_chunks::<2>();
                let (s2i, _) = src_im[2 * m..3 * m].as_chunks::<2>();
                let (s3i, _) = src_im[3 * m..4 * m].as_chunks::<2>();
                let (dr, _) = dst_re[..4 * m].as_chunks_mut::<2>();
                let (di, _) = dst_im[..4 * m].as_chunks_mut::<2>();

                for blk in 0..q_vec {
                    let y = butterfly4_neon(
                        loadu_f64x2(&s0r[blk]),
                        loadu_f64x2(&s0i[blk]),
                        loadu_f64x2(&s1r[blk]),
                        loadu_f64x2(&s1i[blk]),
                        loadu_f64x2(&s2r[blk]),
                        loadu_f64x2(&s2i[blk]),
                        loadu_f64x2(&s3r[blk]),
                        loadu_f64x2(&s3i[blk]),
                    );
                    let d = 4 * blk;
                    storeu_f64x2(&mut dr[d], vtrn1q_f64(y[0].0, y[1].0));
                    storeu_f64x2(&mut dr[d + 1], vtrn1q_f64(y[2].0, y[3].0));
                    storeu_f64x2(&mut dr[d + 2], vtrn2q_f64(y[0].0, y[1].0));
                    storeu_f64x2(&mut dr[d + 3], vtrn2q_f64(y[2].0, y[3].0));
                    storeu_f64x2(&mut di[d], vtrn1q_f64(y[0].1, y[1].1));
                    storeu_f64x2(&mut di[d + 1], vtrn1q_f64(y[2].1, y[3].1));
                    storeu_f64x2(&mut di[d + 2], vtrn2q_f64(y[0].1, y[1].1));
                    storeu_f64x2(&mut di[d + 3], vtrn2q_f64(y[2].1, y[3].1));
                }
                for q in (q_vec * 2)..m {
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
                let q_vec = m / 2;
                let (s0r, _) = src_re[..m].as_chunks::<2>();
                let (s1r, _) = src_re[m..2 * m].as_chunks::<2>();
                let (s0i, _) = src_im[..m].as_chunks::<2>();
                let (s1i, _) = src_im[m..2 * m].as_chunks::<2>();
                let (dr, _) = dst_re[..2 * m].as_chunks_mut::<2>();
                let (di, _) = dst_im[..2 * m].as_chunks_mut::<2>();

                for blk in 0..q_vec {
                    let (y0, y1) = butterfly2_neon(
                        loadu_f64x2(&s0r[blk]),
                        loadu_f64x2(&s0i[blk]),
                        loadu_f64x2(&s1r[blk]),
                        loadu_f64x2(&s1i[blk]),
                    );
                    let d = 2 * blk;
                    storeu_f64x2(&mut dr[d], vtrn1q_f64(y0.0, y1.0));
                    storeu_f64x2(&mut dr[d + 1], vtrn2q_f64(y0.0, y1.0));
                    storeu_f64x2(&mut di[d], vtrn1q_f64(y0.1, y1.1));
                    storeu_f64x2(&mut di[d + 1], vtrn2q_f64(y0.1, y1.1));
                }
                for q in (q_vec * 2)..m {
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

    let j_vec = l / 2;
    let j_done = j_vec * 2;
    let neg_one = vdupq_n_f64(-1.0);

    match stage.radix {
        2 => {
            let (c1v, _) = stage.cos[..l].as_chunks::<2>();
            let (s1v, _) = stage.sin[..l].as_chunks::<2>();
            for q in 0..m {
                let sb = l * q;
                let db = 2 * l * q;
                let (x0r, _) = src_re[sb..sb + l].as_chunks::<2>();
                let (x0i, _) = src_im[sb..sb + l].as_chunks::<2>();
                let (x1r, _) = src_re[sb + lm..sb + lm + l].as_chunks::<2>();
                let (x1i, _) = src_im[sb + lm..sb + lm + l].as_chunks::<2>();
                let (d0rs, d1rs) = dst_re[db..db + 2 * l].split_at_mut(l);
                let (d0is, d1is) = dst_im[db..db + 2 * l].split_at_mut(l);
                let (d0r, _) = d0rs.as_chunks_mut::<2>();
                let (d1r, _) = d1rs.as_chunks_mut::<2>();
                let (d0i, _) = d0is.as_chunks_mut::<2>();
                let (d1i, _) = d1is.as_chunks_mut::<2>();
                for j in 0..j_vec {
                    let (z1r, z1i) = cmul_twiddle_neon(
                        loadu_f64x2(&x1r[j]),
                        loadu_f64x2(&x1i[j]),
                        loadu_f64x2(&c1v[j]),
                        loadu_f64x2(&s1v[j]),
                        neg_one,
                    );
                    let (y0, y1) =
                        butterfly2_neon(loadu_f64x2(&x0r[j]), loadu_f64x2(&x0i[j]), z1r, z1i);
                    storeu_f64x2(&mut d0r[j], y0.0);
                    storeu_f64x2(&mut d0i[j], y0.1);
                    storeu_f64x2(&mut d1r[j], y1.0);
                    storeu_f64x2(&mut d1i[j], y1.1);
                }
            }
        }
        3 => {
            let lm2 = 2 * lm;
            let (c1v, _) = stage.cos[..l].as_chunks::<2>();
            let (s1v, _) = stage.sin[..l].as_chunks::<2>();
            let (c2v, _) = stage.cos[l..2 * l].as_chunks::<2>();
            let (s2v, _) = stage.sin[l..2 * l].as_chunks::<2>();
            for q in 0..m {
                let sb = l * q;
                let db = 3 * l * q;
                let (x0r, _) = src_re[sb..sb + l].as_chunks::<2>();
                let (x0i, _) = src_im[sb..sb + l].as_chunks::<2>();
                let (x1r, _) = src_re[sb + lm..sb + lm + l].as_chunks::<2>();
                let (x1i, _) = src_im[sb + lm..sb + lm + l].as_chunks::<2>();
                let (x2r, _) = src_re[sb + lm2..sb + lm2 + l].as_chunks::<2>();
                let (x2i, _) = src_im[sb + lm2..sb + lm2 + l].as_chunks::<2>();
                let (d0rs, rem) = dst_re[db..db + 3 * l].split_at_mut(l);
                let (d1rs, d2rs) = rem.split_at_mut(l);
                let (d0is, rem) = dst_im[db..db + 3 * l].split_at_mut(l);
                let (d1is, d2is) = rem.split_at_mut(l);
                let (d0r, _) = d0rs.as_chunks_mut::<2>();
                let (d1r, _) = d1rs.as_chunks_mut::<2>();
                let (d2r, _) = d2rs.as_chunks_mut::<2>();
                let (d0i, _) = d0is.as_chunks_mut::<2>();
                let (d1i, _) = d1is.as_chunks_mut::<2>();
                let (d2i, _) = d2is.as_chunks_mut::<2>();
                for j in 0..j_vec {
                    let (z1r, z1i) = cmul_twiddle_neon(
                        loadu_f64x2(&x1r[j]),
                        loadu_f64x2(&x1i[j]),
                        loadu_f64x2(&c1v[j]),
                        loadu_f64x2(&s1v[j]),
                        neg_one,
                    );
                    let (z2r, z2i) = cmul_twiddle_neon(
                        loadu_f64x2(&x2r[j]),
                        loadu_f64x2(&x2i[j]),
                        loadu_f64x2(&c2v[j]),
                        loadu_f64x2(&s2v[j]),
                        neg_one,
                    );
                    let y = butterfly3_neon(
                        loadu_f64x2(&x0r[j]),
                        loadu_f64x2(&x0i[j]),
                        z1r,
                        z1i,
                        z2r,
                        z2i,
                    );
                    storeu_f64x2(&mut d0r[j], y[0].0);
                    storeu_f64x2(&mut d0i[j], y[0].1);
                    storeu_f64x2(&mut d1r[j], y[1].0);
                    storeu_f64x2(&mut d1i[j], y[1].1);
                    storeu_f64x2(&mut d2r[j], y[2].0);
                    storeu_f64x2(&mut d2i[j], y[2].1);
                }
            }
        }
        4 => {
            let lm2 = 2 * lm;
            let lm3 = 3 * lm;
            let (c1v, _) = stage.cos[..l].as_chunks::<2>();
            let (s1v, _) = stage.sin[..l].as_chunks::<2>();
            let (c2v, _) = stage.cos[l..2 * l].as_chunks::<2>();
            let (s2v, _) = stage.sin[l..2 * l].as_chunks::<2>();
            let (c3v, _) = stage.cos[2 * l..3 * l].as_chunks::<2>();
            let (s3v, _) = stage.sin[2 * l..3 * l].as_chunks::<2>();
            for q in 0..m {
                let sb = l * q;
                let db = 4 * l * q;
                let (x0r, _) = src_re[sb..sb + l].as_chunks::<2>();
                let (x0i, _) = src_im[sb..sb + l].as_chunks::<2>();
                let (x1r, _) = src_re[sb + lm..sb + lm + l].as_chunks::<2>();
                let (x1i, _) = src_im[sb + lm..sb + lm + l].as_chunks::<2>();
                let (x2r, _) = src_re[sb + lm2..sb + lm2 + l].as_chunks::<2>();
                let (x2i, _) = src_im[sb + lm2..sb + lm2 + l].as_chunks::<2>();
                let (x3r, _) = src_re[sb + lm3..sb + lm3 + l].as_chunks::<2>();
                let (x3i, _) = src_im[sb + lm3..sb + lm3 + l].as_chunks::<2>();
                let (d0rs, rem) = dst_re[db..db + 4 * l].split_at_mut(l);
                let (d1rs, rem) = rem.split_at_mut(l);
                let (d2rs, d3rs) = rem.split_at_mut(l);
                let (d0is, rem) = dst_im[db..db + 4 * l].split_at_mut(l);
                let (d1is, rem) = rem.split_at_mut(l);
                let (d2is, d3is) = rem.split_at_mut(l);
                let (d0r, _) = d0rs.as_chunks_mut::<2>();
                let (d1r, _) = d1rs.as_chunks_mut::<2>();
                let (d2r, _) = d2rs.as_chunks_mut::<2>();
                let (d3r, _) = d3rs.as_chunks_mut::<2>();
                let (d0i, _) = d0is.as_chunks_mut::<2>();
                let (d1i, _) = d1is.as_chunks_mut::<2>();
                let (d2i, _) = d2is.as_chunks_mut::<2>();
                let (d3i, _) = d3is.as_chunks_mut::<2>();
                for j in 0..j_vec {
                    let (z1r, z1i) = cmul_twiddle_neon(
                        loadu_f64x2(&x1r[j]),
                        loadu_f64x2(&x1i[j]),
                        loadu_f64x2(&c1v[j]),
                        loadu_f64x2(&s1v[j]),
                        neg_one,
                    );
                    let (z2r, z2i) = cmul_twiddle_neon(
                        loadu_f64x2(&x2r[j]),
                        loadu_f64x2(&x2i[j]),
                        loadu_f64x2(&c2v[j]),
                        loadu_f64x2(&s2v[j]),
                        neg_one,
                    );
                    let (z3r, z3i) = cmul_twiddle_neon(
                        loadu_f64x2(&x3r[j]),
                        loadu_f64x2(&x3i[j]),
                        loadu_f64x2(&c3v[j]),
                        loadu_f64x2(&s3v[j]),
                        neg_one,
                    );
                    let y = butterfly4_neon(
                        loadu_f64x2(&x0r[j]),
                        loadu_f64x2(&x0i[j]),
                        z1r,
                        z1i,
                        z2r,
                        z2i,
                        z3r,
                        z3i,
                    );
                    storeu_f64x2(&mut d0r[j], y[0].0);
                    storeu_f64x2(&mut d0i[j], y[0].1);
                    storeu_f64x2(&mut d1r[j], y[1].0);
                    storeu_f64x2(&mut d1i[j], y[1].1);
                    storeu_f64x2(&mut d2r[j], y[2].0);
                    storeu_f64x2(&mut d2i[j], y[2].1);
                    storeu_f64x2(&mut d3r[j], y[3].0);
                    storeu_f64x2(&mut d3i[j], y[3].1);
                }
            }
        }
        5 => {
            let lm2 = 2 * lm;
            let lm3 = 3 * lm;
            let lm4 = 4 * lm;
            let (c1v, _) = stage.cos[..l].as_chunks::<2>();
            let (s1v, _) = stage.sin[..l].as_chunks::<2>();
            let (c2v, _) = stage.cos[l..2 * l].as_chunks::<2>();
            let (s2v, _) = stage.sin[l..2 * l].as_chunks::<2>();
            let (c3v, _) = stage.cos[2 * l..3 * l].as_chunks::<2>();
            let (s3v, _) = stage.sin[2 * l..3 * l].as_chunks::<2>();
            let (c4v, _) = stage.cos[3 * l..4 * l].as_chunks::<2>();
            let (s4v, _) = stage.sin[3 * l..4 * l].as_chunks::<2>();
            for q in 0..m {
                let sb = l * q;
                let db = 5 * l * q;
                let (x0r, _) = src_re[sb..sb + l].as_chunks::<2>();
                let (x0i, _) = src_im[sb..sb + l].as_chunks::<2>();
                let (x1r, _) = src_re[sb + lm..sb + lm + l].as_chunks::<2>();
                let (x1i, _) = src_im[sb + lm..sb + lm + l].as_chunks::<2>();
                let (x2r, _) = src_re[sb + lm2..sb + lm2 + l].as_chunks::<2>();
                let (x2i, _) = src_im[sb + lm2..sb + lm2 + l].as_chunks::<2>();
                let (x3r, _) = src_re[sb + lm3..sb + lm3 + l].as_chunks::<2>();
                let (x3i, _) = src_im[sb + lm3..sb + lm3 + l].as_chunks::<2>();
                let (x4r, _) = src_re[sb + lm4..sb + lm4 + l].as_chunks::<2>();
                let (x4i, _) = src_im[sb + lm4..sb + lm4 + l].as_chunks::<2>();
                let (d0rs, rem) = dst_re[db..db + 5 * l].split_at_mut(l);
                let (d1rs, rem) = rem.split_at_mut(l);
                let (d2rs, rem) = rem.split_at_mut(l);
                let (d3rs, d4rs) = rem.split_at_mut(l);
                let (d0is, rem) = dst_im[db..db + 5 * l].split_at_mut(l);
                let (d1is, rem) = rem.split_at_mut(l);
                let (d2is, rem) = rem.split_at_mut(l);
                let (d3is, d4is) = rem.split_at_mut(l);
                let (d0r, _) = d0rs.as_chunks_mut::<2>();
                let (d1r, _) = d1rs.as_chunks_mut::<2>();
                let (d2r, _) = d2rs.as_chunks_mut::<2>();
                let (d3r, _) = d3rs.as_chunks_mut::<2>();
                let (d4r, _) = d4rs.as_chunks_mut::<2>();
                let (d0i, _) = d0is.as_chunks_mut::<2>();
                let (d1i, _) = d1is.as_chunks_mut::<2>();
                let (d2i, _) = d2is.as_chunks_mut::<2>();
                let (d3i, _) = d3is.as_chunks_mut::<2>();
                let (d4i, _) = d4is.as_chunks_mut::<2>();
                for j in 0..j_vec {
                    let (z1r, z1i) = cmul_twiddle_neon(
                        loadu_f64x2(&x1r[j]),
                        loadu_f64x2(&x1i[j]),
                        loadu_f64x2(&c1v[j]),
                        loadu_f64x2(&s1v[j]),
                        neg_one,
                    );
                    let (z2r, z2i) = cmul_twiddle_neon(
                        loadu_f64x2(&x2r[j]),
                        loadu_f64x2(&x2i[j]),
                        loadu_f64x2(&c2v[j]),
                        loadu_f64x2(&s2v[j]),
                        neg_one,
                    );
                    let (z3r, z3i) = cmul_twiddle_neon(
                        loadu_f64x2(&x3r[j]),
                        loadu_f64x2(&x3i[j]),
                        loadu_f64x2(&c3v[j]),
                        loadu_f64x2(&s3v[j]),
                        neg_one,
                    );
                    let (z4r, z4i) = cmul_twiddle_neon(
                        loadu_f64x2(&x4r[j]),
                        loadu_f64x2(&x4i[j]),
                        loadu_f64x2(&c4v[j]),
                        loadu_f64x2(&s4v[j]),
                        neg_one,
                    );
                    let y = butterfly5_neon(
                        loadu_f64x2(&x0r[j]),
                        loadu_f64x2(&x0i[j]),
                        z1r,
                        z1i,
                        z2r,
                        z2i,
                        z3r,
                        z3i,
                        z4r,
                        z4i,
                    );
                    storeu_f64x2(&mut d0r[j], y[0].0);
                    storeu_f64x2(&mut d0i[j], y[0].1);
                    storeu_f64x2(&mut d1r[j], y[1].0);
                    storeu_f64x2(&mut d1i[j], y[1].1);
                    storeu_f64x2(&mut d2r[j], y[2].0);
                    storeu_f64x2(&mut d2i[j], y[2].1);
                    storeu_f64x2(&mut d3r[j], y[3].0);
                    storeu_f64x2(&mut d3i[j], y[3].1);
                    storeu_f64x2(&mut d4r[j], y[4].0);
                    storeu_f64x2(&mut d4i[j], y[4].1);
                }
            }
        }
        8 => {
            if !stage.tw8_v8.is_empty() {
                let n_len = 8 * lm;
                let (sr_all, _) = src_re[..n_len].as_chunks::<2>();
                let (si_all, _) = src_im[..n_len].as_chunks::<2>();
                let (dr_all, _) = dst_re[..n_len].as_chunks_mut::<2>();
                let (di_all, _) = dst_im[..n_len].as_chunks_mut::<2>();
                let lm_v = lm / 2;
                let tw8 = &stage.tw8_v8;
                for q in 0..m {
                    let sb_v = j_vec * q;
                    let db_v = 8 * sb_v;
                    let dr_q = &mut dr_all[db_v..db_v + 8 * j_vec];
                    let di_q = &mut di_all[db_v..db_v + 8 * j_vec];
                    for j in 0..j_vec {
                        let off0 = sb_v + j;
                        let tw = &tw8[j >> 2];
                        let qtr = j & 3;
                        radix8_exec_neon!(
                            tw8(sr_all, si_all, off0, lm_v, tw, qtr, neg_one),
                            chunks(dr_q, di_q, j_vec, j)
                        );
                    }
                }
            } else {
                for q in 0..m {
                    let sb = l * q;
                    let db = 8 * l * q;
                    for j in 0..j_vec {
                        let jj = j * 2;
                        let off0 = sb + jj;
                        let d0 = db + jj;
                        radix8_exec_neon!(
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

/// Dispatch strided `width`-column batched Split-Complex Stockham stage on NEON.
#[allow(
    clippy::too_many_arguments,
    reason = "Strided batched Stockham stage takes stage metadata, width, source/destination row strides, and split-complex planes."
)]
pub(super) fn stockham_stage_batched_strided_neon(
    stage: &StageTwiddles,
    width: usize,
    src_stride: usize,
    dst_stride: usize,
    src_re: &[f64],
    src_im: &[f64],
    dst_re: &mut [f64],
    dst_im: &mut [f64],
) {
    // SAFETY: Caller verified `has_neon()` before dispatching here.
    unsafe {
        stockham_stage_batched_strided_neon_impl(
            stage, width, src_stride, dst_stride, src_re, src_im, dst_re, dst_im,
        );
    }
}

#[target_feature(enable = "neon")]
#[allow(
    clippy::too_many_arguments,
    reason = "Strided batched Stockham stage takes stage metadata, width, source/destination row strides, and split-complex planes."
)]
fn stockham_stage_batched_strided_neon_impl(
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
    let c_vec = w / 2;
    let c_done = c_vec * 2;
    let neg_one = vdupq_n_f64(-1.0);

    match stage.radix {
        2 => {
            for q in 0..m {
                for j in 0..l {
                    let i0 = (l * q + j) * ss;
                    let i1 = (l * q + lm + j) * ss;
                    let o0 = (2 * l * q + j) * ds;
                    let (x0r, _) = src_re[i0..i0 + w].as_chunks::<2>();
                    let (x0i, _) = src_im[i0..i0 + w].as_chunks::<2>();
                    let (x1r, _) = src_re[i1..i1 + w].as_chunks::<2>();
                    let (x1i, _) = src_im[i1..i1 + w].as_chunks::<2>();
                    let (dr0s, dr1s) = dst_re[o0..o0 + l * ds + w].split_at_mut(l * ds);
                    let (di0s, di1s) = dst_im[o0..o0 + l * ds + w].split_at_mut(l * ds);
                    let (d0r, _) = dr0s[..w].as_chunks_mut::<2>();
                    let (d1r, _) = dr1s[..w].as_chunks_mut::<2>();
                    let (d0i, _) = di0s[..w].as_chunks_mut::<2>();
                    let (d1i, _) = di1s[..w].as_chunks_mut::<2>();
                    if l == 1 {
                        for c in 0..c_vec {
                            let (y0, y1) = butterfly2_neon(
                                loadu_f64x2(&x0r[c]),
                                loadu_f64x2(&x0i[c]),
                                loadu_f64x2(&x1r[c]),
                                loadu_f64x2(&x1i[c]),
                            );
                            storeu_f64x2(&mut d0r[c], y0.0);
                            storeu_f64x2(&mut d0i[c], y0.1);
                            storeu_f64x2(&mut d1r[c], y1.0);
                            storeu_f64x2(&mut d1i[c], y1.1);
                        }
                    } else {
                        let c1 = vdupq_n_f64(stage.cos[j]);
                        let s1 = vdupq_n_f64(stage.sin[j]);
                        for c in 0..c_vec {
                            let (z1r, z1i) = cmul_twiddle_neon(
                                loadu_f64x2(&x1r[c]),
                                loadu_f64x2(&x1i[c]),
                                c1,
                                s1,
                                neg_one,
                            );
                            let (y0, y1) = butterfly2_neon(
                                loadu_f64x2(&x0r[c]),
                                loadu_f64x2(&x0i[c]),
                                z1r,
                                z1i,
                            );
                            storeu_f64x2(&mut d0r[c], y0.0);
                            storeu_f64x2(&mut d0i[c], y0.1);
                            storeu_f64x2(&mut d1r[c], y1.0);
                            storeu_f64x2(&mut d1i[c], y1.1);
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
                    let (x0r, _) = src_re[i0..i0 + w].as_chunks::<2>();
                    let (x0i, _) = src_im[i0..i0 + w].as_chunks::<2>();
                    let (x1r, _) = src_re[i1..i1 + w].as_chunks::<2>();
                    let (x1i, _) = src_im[i1..i1 + w].as_chunks::<2>();
                    let (x2r, _) = src_re[i2..i2 + w].as_chunks::<2>();
                    let (x2i, _) = src_im[i2..i2 + w].as_chunks::<2>();
                    let (dr0s, rem) = dst_re[o0..o0 + 2 * l * ds + w].split_at_mut(l * ds);
                    let (dr1s, dr2s) = rem.split_at_mut(l * ds);
                    let (di0s, rem) = dst_im[o0..o0 + 2 * l * ds + w].split_at_mut(l * ds);
                    let (di1s, di2s) = rem.split_at_mut(l * ds);
                    let (d0r, _) = dr0s[..w].as_chunks_mut::<2>();
                    let (d1r, _) = dr1s[..w].as_chunks_mut::<2>();
                    let (d2r, _) = dr2s[..w].as_chunks_mut::<2>();
                    let (d0i, _) = di0s[..w].as_chunks_mut::<2>();
                    let (d1i, _) = di1s[..w].as_chunks_mut::<2>();
                    let (d2i, _) = di2s[..w].as_chunks_mut::<2>();
                    if l == 1 {
                        for c in 0..c_vec {
                            let y = butterfly3_neon(
                                loadu_f64x2(&x0r[c]),
                                loadu_f64x2(&x0i[c]),
                                loadu_f64x2(&x1r[c]),
                                loadu_f64x2(&x1i[c]),
                                loadu_f64x2(&x2r[c]),
                                loadu_f64x2(&x2i[c]),
                            );
                            storeu_f64x2(&mut d0r[c], y[0].0);
                            storeu_f64x2(&mut d0i[c], y[0].1);
                            storeu_f64x2(&mut d1r[c], y[1].0);
                            storeu_f64x2(&mut d1i[c], y[1].1);
                            storeu_f64x2(&mut d2r[c], y[2].0);
                            storeu_f64x2(&mut d2i[c], y[2].1);
                        }
                    } else {
                        let (c1, s1) = (vdupq_n_f64(stage.cos[j]), vdupq_n_f64(stage.sin[j]));
                        let (c2, s2) =
                            (vdupq_n_f64(stage.cos[l + j]), vdupq_n_f64(stage.sin[l + j]));
                        for c in 0..c_vec {
                            let (z1r, z1i) = cmul_twiddle_neon(
                                loadu_f64x2(&x1r[c]),
                                loadu_f64x2(&x1i[c]),
                                c1,
                                s1,
                                neg_one,
                            );
                            let (z2r, z2i) = cmul_twiddle_neon(
                                loadu_f64x2(&x2r[c]),
                                loadu_f64x2(&x2i[c]),
                                c2,
                                s2,
                                neg_one,
                            );
                            let y = butterfly3_neon(
                                loadu_f64x2(&x0r[c]),
                                loadu_f64x2(&x0i[c]),
                                z1r,
                                z1i,
                                z2r,
                                z2i,
                            );
                            storeu_f64x2(&mut d0r[c], y[0].0);
                            storeu_f64x2(&mut d0i[c], y[0].1);
                            storeu_f64x2(&mut d1r[c], y[1].0);
                            storeu_f64x2(&mut d1i[c], y[1].1);
                            storeu_f64x2(&mut d2r[c], y[2].0);
                            storeu_f64x2(&mut d2i[c], y[2].1);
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
                    let (x0r, _) = src_re[i0..i0 + w].as_chunks::<2>();
                    let (x0i, _) = src_im[i0..i0 + w].as_chunks::<2>();
                    let (x1r, _) = src_re[i1..i1 + w].as_chunks::<2>();
                    let (x1i, _) = src_im[i1..i1 + w].as_chunks::<2>();
                    let (x2r, _) = src_re[i2..i2 + w].as_chunks::<2>();
                    let (x2i, _) = src_im[i2..i2 + w].as_chunks::<2>();
                    let (x3r, _) = src_re[i3..i3 + w].as_chunks::<2>();
                    let (x3i, _) = src_im[i3..i3 + w].as_chunks::<2>();
                    let (dr0s, rem) = dst_re[o0..o0 + 3 * l * ds + w].split_at_mut(l * ds);
                    let (dr1s, rem) = rem.split_at_mut(l * ds);
                    let (dr2s, dr3s) = rem.split_at_mut(l * ds);
                    let (di0s, rem) = dst_im[o0..o0 + 3 * l * ds + w].split_at_mut(l * ds);
                    let (di1s, rem) = rem.split_at_mut(l * ds);
                    let (di2s, di3s) = rem.split_at_mut(l * ds);
                    let (d0r, _) = dr0s[..w].as_chunks_mut::<2>();
                    let (d1r, _) = dr1s[..w].as_chunks_mut::<2>();
                    let (d2r, _) = dr2s[..w].as_chunks_mut::<2>();
                    let (d3r, _) = dr3s[..w].as_chunks_mut::<2>();
                    let (d0i, _) = di0s[..w].as_chunks_mut::<2>();
                    let (d1i, _) = di1s[..w].as_chunks_mut::<2>();
                    let (d2i, _) = di2s[..w].as_chunks_mut::<2>();
                    let (d3i, _) = di3s[..w].as_chunks_mut::<2>();
                    if l == 1 {
                        for c in 0..c_vec {
                            let y = butterfly4_neon(
                                loadu_f64x2(&x0r[c]),
                                loadu_f64x2(&x0i[c]),
                                loadu_f64x2(&x1r[c]),
                                loadu_f64x2(&x1i[c]),
                                loadu_f64x2(&x2r[c]),
                                loadu_f64x2(&x2i[c]),
                                loadu_f64x2(&x3r[c]),
                                loadu_f64x2(&x3i[c]),
                            );
                            storeu_f64x2(&mut d0r[c], y[0].0);
                            storeu_f64x2(&mut d0i[c], y[0].1);
                            storeu_f64x2(&mut d1r[c], y[1].0);
                            storeu_f64x2(&mut d1i[c], y[1].1);
                            storeu_f64x2(&mut d2r[c], y[2].0);
                            storeu_f64x2(&mut d2i[c], y[2].1);
                            storeu_f64x2(&mut d3r[c], y[3].0);
                            storeu_f64x2(&mut d3i[c], y[3].1);
                        }
                    } else {
                        let (c1, s1) = (vdupq_n_f64(stage.cos[j]), vdupq_n_f64(stage.sin[j]));
                        let (c2, s2) =
                            (vdupq_n_f64(stage.cos[l + j]), vdupq_n_f64(stage.sin[l + j]));
                        let (c3, s3) = (
                            vdupq_n_f64(stage.cos[2 * l + j]),
                            vdupq_n_f64(stage.sin[2 * l + j]),
                        );
                        for c in 0..c_vec {
                            let (z1r, z1i) = cmul_twiddle_neon(
                                loadu_f64x2(&x1r[c]),
                                loadu_f64x2(&x1i[c]),
                                c1,
                                s1,
                                neg_one,
                            );
                            let (z2r, z2i) = cmul_twiddle_neon(
                                loadu_f64x2(&x2r[c]),
                                loadu_f64x2(&x2i[c]),
                                c2,
                                s2,
                                neg_one,
                            );
                            let (z3r, z3i) = cmul_twiddle_neon(
                                loadu_f64x2(&x3r[c]),
                                loadu_f64x2(&x3i[c]),
                                c3,
                                s3,
                                neg_one,
                            );
                            let y = butterfly4_neon(
                                loadu_f64x2(&x0r[c]),
                                loadu_f64x2(&x0i[c]),
                                z1r,
                                z1i,
                                z2r,
                                z2i,
                                z3r,
                                z3i,
                            );
                            storeu_f64x2(&mut d0r[c], y[0].0);
                            storeu_f64x2(&mut d0i[c], y[0].1);
                            storeu_f64x2(&mut d1r[c], y[1].0);
                            storeu_f64x2(&mut d1i[c], y[1].1);
                            storeu_f64x2(&mut d2r[c], y[2].0);
                            storeu_f64x2(&mut d2i[c], y[2].1);
                            storeu_f64x2(&mut d3r[c], y[3].0);
                            storeu_f64x2(&mut d3i[c], y[3].1);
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
                    let (x0r, _) = src_re[i0..i0 + w].as_chunks::<2>();
                    let (x0i, _) = src_im[i0..i0 + w].as_chunks::<2>();
                    let (x1r, _) = src_re[i1..i1 + w].as_chunks::<2>();
                    let (x1i, _) = src_im[i1..i1 + w].as_chunks::<2>();
                    let (x2r, _) = src_re[i2..i2 + w].as_chunks::<2>();
                    let (x2i, _) = src_im[i2..i2 + w].as_chunks::<2>();
                    let (x3r, _) = src_re[i3..i3 + w].as_chunks::<2>();
                    let (x3i, _) = src_im[i3..i3 + w].as_chunks::<2>();
                    let (x4r, _) = src_re[i4..i4 + w].as_chunks::<2>();
                    let (x4i, _) = src_im[i4..i4 + w].as_chunks::<2>();
                    let (dr0s, rem) = dst_re[o0..o0 + 4 * l * ds + w].split_at_mut(l * ds);
                    let (dr1s, rem) = rem.split_at_mut(l * ds);
                    let (dr2s, rem) = rem.split_at_mut(l * ds);
                    let (dr3s, dr4s) = rem.split_at_mut(l * ds);
                    let (di0s, rem) = dst_im[o0..o0 + 4 * l * ds + w].split_at_mut(l * ds);
                    let (di1s, rem) = rem.split_at_mut(l * ds);
                    let (di2s, rem) = rem.split_at_mut(l * ds);
                    let (di3s, di4s) = rem.split_at_mut(l * ds);
                    let (d0r, _) = dr0s[..w].as_chunks_mut::<2>();
                    let (d1r, _) = dr1s[..w].as_chunks_mut::<2>();
                    let (d2r, _) = dr2s[..w].as_chunks_mut::<2>();
                    let (d3r, _) = dr3s[..w].as_chunks_mut::<2>();
                    let (d4r, _) = dr4s[..w].as_chunks_mut::<2>();
                    let (d0i, _) = di0s[..w].as_chunks_mut::<2>();
                    let (d1i, _) = di1s[..w].as_chunks_mut::<2>();
                    let (d2i, _) = di2s[..w].as_chunks_mut::<2>();
                    let (d3i, _) = di3s[..w].as_chunks_mut::<2>();
                    let (d4i, _) = di4s[..w].as_chunks_mut::<2>();
                    if l == 1 {
                        for c in 0..c_vec {
                            let y = butterfly5_neon(
                                loadu_f64x2(&x0r[c]),
                                loadu_f64x2(&x0i[c]),
                                loadu_f64x2(&x1r[c]),
                                loadu_f64x2(&x1i[c]),
                                loadu_f64x2(&x2r[c]),
                                loadu_f64x2(&x2i[c]),
                                loadu_f64x2(&x3r[c]),
                                loadu_f64x2(&x3i[c]),
                                loadu_f64x2(&x4r[c]),
                                loadu_f64x2(&x4i[c]),
                            );
                            storeu_f64x2(&mut d0r[c], y[0].0);
                            storeu_f64x2(&mut d0i[c], y[0].1);
                            storeu_f64x2(&mut d1r[c], y[1].0);
                            storeu_f64x2(&mut d1i[c], y[1].1);
                            storeu_f64x2(&mut d2r[c], y[2].0);
                            storeu_f64x2(&mut d2i[c], y[2].1);
                            storeu_f64x2(&mut d3r[c], y[3].0);
                            storeu_f64x2(&mut d3i[c], y[3].1);
                            storeu_f64x2(&mut d4r[c], y[4].0);
                            storeu_f64x2(&mut d4i[c], y[4].1);
                        }
                    } else {
                        let (c1, s1) = (vdupq_n_f64(stage.cos[j]), vdupq_n_f64(stage.sin[j]));
                        let (c2, s2) =
                            (vdupq_n_f64(stage.cos[l + j]), vdupq_n_f64(stage.sin[l + j]));
                        let (c3, s3) = (
                            vdupq_n_f64(stage.cos[2 * l + j]),
                            vdupq_n_f64(stage.sin[2 * l + j]),
                        );
                        let (c4, s4) = (
                            vdupq_n_f64(stage.cos[3 * l + j]),
                            vdupq_n_f64(stage.sin[3 * l + j]),
                        );
                        for c in 0..c_vec {
                            let (z1r, z1i) = cmul_twiddle_neon(
                                loadu_f64x2(&x1r[c]),
                                loadu_f64x2(&x1i[c]),
                                c1,
                                s1,
                                neg_one,
                            );
                            let (z2r, z2i) = cmul_twiddle_neon(
                                loadu_f64x2(&x2r[c]),
                                loadu_f64x2(&x2i[c]),
                                c2,
                                s2,
                                neg_one,
                            );
                            let (z3r, z3i) = cmul_twiddle_neon(
                                loadu_f64x2(&x3r[c]),
                                loadu_f64x2(&x3i[c]),
                                c3,
                                s3,
                                neg_one,
                            );
                            let (z4r, z4i) = cmul_twiddle_neon(
                                loadu_f64x2(&x4r[c]),
                                loadu_f64x2(&x4i[c]),
                                c4,
                                s4,
                                neg_one,
                            );
                            let y = butterfly5_neon(
                                loadu_f64x2(&x0r[c]),
                                loadu_f64x2(&x0i[c]),
                                z1r,
                                z1i,
                                z2r,
                                z2i,
                                z3r,
                                z3i,
                                z4r,
                                z4i,
                            );
                            storeu_f64x2(&mut d0r[c], y[0].0);
                            storeu_f64x2(&mut d0i[c], y[0].1);
                            storeu_f64x2(&mut d1r[c], y[1].0);
                            storeu_f64x2(&mut d1i[c], y[1].1);
                            storeu_f64x2(&mut d2r[c], y[2].0);
                            storeu_f64x2(&mut d2i[c], y[2].1);
                            storeu_f64x2(&mut d3r[c], y[3].0);
                            storeu_f64x2(&mut d3i[c], y[3].1);
                            storeu_f64x2(&mut d4r[c], y[4].0);
                            storeu_f64x2(&mut d4i[c], y[4].1);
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
                        let cc = c * 2;
                        let off0 = i0 + cc;
                        let d0 = o0 + cc;
                        radix8_exec_neon!(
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
                            let cc = c * 2;
                            let off0 = i0 + cc;
                            let d0 = o0 + cc;
                            radix8_exec_neon!(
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
