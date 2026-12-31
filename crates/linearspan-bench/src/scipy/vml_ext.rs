//! Dense and adversarial 110/540-digit `decimal` + `scipy.special` ULP oracle for Issue #57
//! `linearspan-vml` Phase-3 kernels (`sin`, `cos`, `sincos`, `tanh`, `erf`, `erfc` x `f64`/`f32`).
//!
//! Certifies strictly **`max_ulp < 1.0`** across all 12 scalar/SIMD paths over dense binade
//! sweeps and adversarial neighborhoods:
//! - Multiples of `pi/4` & `pi/2`, fast-path cutoffs (`2^20`, `2^15`), and Payne-Hanek stress
//!   arguments (`1e22`, `2^100`, Kahan's global binary64 worst case `0x7506_ac5b_262c_a1ff`,
//!   `1e300`, `f64::MAX`, `f32::MAX`)
//! - `0`-ULP bitwise parity `sincos == (sin, cos)` and `into == in_place` across every tested input
//! - `tanh` tiny cutoffs, `0.25` knot, Tang table knots, and saturation thresholds
//! - `erf` / `erfc` knots, negative saturation, and dense 1,024-point subnormal tails
//!   `(26.5, 27.226]` (`f64`) and `(9.125, 10.054]` (`f32`), cross-checked against `scipy.special`
//! - Pure-Rust scalar `fdlibm` benchmark baselines (`scalar_ref_erf_*`, `scalar_ref_erfc_*`)
//!   cross-checked against 140-digit `Decimal`

use linearspan_vml::{
    VmlError, cos_f32_in_place, cos_f32_into, cos_f64_in_place, cos_f64_into, erf_f32_in_place,
    erf_f32_into, erf_f64_in_place, erf_f64_into, erfc_f32_in_place, erfc_f32_into,
    erfc_f64_in_place, erfc_f64_into, powi_f32, powi_f64, powi_scalar_f32_in_place,
    powi_scalar_f32_into, powi_scalar_f64_in_place, powi_scalar_f64_into, sin_f32_in_place,
    sin_f32_into, sin_f64_in_place, sin_f64_into, sincos_f32_into, sincos_f64_into,
    tanh_f32_in_place, tanh_f32_into, tanh_f64_in_place, tanh_f64_into,
};

use crate::vml_bench::{
    scalar_ref_erf_f32, scalar_ref_erf_f64, scalar_ref_erfc_f32, scalar_ref_erfc_f64,
};

const TARGET_TRIG_F64: usize = 65_536;
const TARGET_TRIG_F32: usize = 65_536;
const TARGET_TANH_F64: usize = 65_536;
const TARGET_TANH_F32: usize = 65_536;
const TARGET_ERF_F64: usize = 32_768;
const TARGET_ERF_F32: usize = 65_536;
const TARGET_REF_CHECK: usize = 2_048;

const QNAN_F64_BITS: u64 = 0x7ff8_0000_0000_0042;
const SNAN_F64_BITS: u64 = 0x7ff0_0000_0000_0001;
const QNAN_F32_BITS: u32 = 0x7fc0_0042;
const SNAN_F32_BITS: u32 = 0x7f80_0001;

fn push_u64(buf: &mut Vec<u8>, v: u64) {
    buf.extend_from_slice(&v.to_le_bytes());
}

fn push_f64_bits(buf: &mut Vec<u8>, xs: &[f64]) {
    push_u64(buf, xs.len() as u64);
    for &x in xs {
        buf.extend_from_slice(&x.to_bits().to_le_bytes());
    }
}

fn push_f32_bits(buf: &mut Vec<u8>, xs: &[f32]) {
    push_u64(buf, xs.len() as u64);
    for &x in xs {
        buf.extend_from_slice(&x.to_bits().to_le_bytes());
    }
}

fn next_rand(state: &mut u64) -> u64 {
    *state ^= *state >> 12;
    *state ^= *state << 25;
    *state ^= *state >> 27;
    state.wrapping_mul(0x2545_f491_4f6c_dd1d)
}

fn push_ulp_f64(out: &mut Vec<f64>, center_bits: u64, radius: u64) {
    let lo = center_bits.saturating_sub(radius);
    let hi = center_bits.saturating_add(radius);
    for bits in lo..=hi {
        out.push(f64::from_bits(bits));
    }
}

fn push_ulp_f32(out: &mut Vec<f32>, center_bits: u32, radius: u32) {
    let lo = center_bits.saturating_sub(radius);
    let hi = center_bits.saturating_add(radius);
    for bits in lo..=hi {
        out.push(f32::from_bits(bits));
    }
}

fn specials_f64() -> [f64; 16] {
    [
        0.0,
        -0.0,
        f64::from_bits(1),
        -f64::from_bits(1),
        f64::from_bits(0x000f_ffff_ffff_ffff),
        -f64::from_bits(0x000f_ffff_ffff_ffff),
        f64::MIN_POSITIVE,
        -f64::MIN_POSITIVE,
        1.0,
        -1.0,
        f64::MAX,
        -f64::MAX,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::from_bits(QNAN_F64_BITS),
        f64::from_bits(SNAN_F64_BITS),
    ]
}

fn specials_f32() -> [f32; 16] {
    [
        0.0,
        -0.0,
        f32::from_bits(1),
        -f32::from_bits(1),
        f32::from_bits(0x007f_ffff),
        -f32::from_bits(0x007f_ffff),
        f32::MIN_POSITIVE,
        -f32::MIN_POSITIVE,
        1.0,
        -1.0,
        f32::MAX,
        -f32::MAX,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::from_bits(QNAN_F32_BITS),
        f32::from_bits(SNAN_F32_BITS),
    ]
}

fn build_trig_f64_inputs() -> (Vec<f64>, usize) {
    let mut xs = Vec::with_capacity(TARGET_TRIG_F64);
    xs.extend_from_slice(&specials_f64());

    // Multiples of pi/4 and pi/2 with ULP neighbors
    for k in -64_i32..=64 {
        let base = f64::from(k) * core::f64::consts::FRAC_PI_4;
        if base != 0.0 {
            push_ulp_f64(&mut xs, base.to_bits(), 3);
        }
    }
    for &k in &[100_i64, 1_000, 10_000, 100_000, 667_544] {
        let v = (k as f64) * core::f64::consts::FRAC_PI_2;
        push_ulp_f64(&mut xs, v.to_bits(), 4);
        push_ulp_f64(&mut xs, (-v).to_bits(), 4);
    }

    // Fast-path threshold 2^20 +/- 32 ULP
    push_ulp_f64(&mut xs, 0x4130_0000_0000_0000, 32);
    push_ulp_f64(&mut xs, 0xc130_0000_0000_0000, 32);

    // Kahan global worst-case binary64 near integer multiple of pi/2 (6381956970095103 * 2^797)
    push_ulp_f64(&mut xs, 0x7506_ac5b_262c_a1ff, 8);
    push_ulp_f64(&mut xs, 0xf506_ac5b_262c_a1ff, 8);

    // Payne-Hanek wide-exponent stress points
    for &v in &[
        1e10_f64,
        1e16,
        1e22,
        2.0_f64.powi(53),
        2.0_f64.powi(100),
        2.0_f64.powi(200),
        2.0_f64.powi(500),
        1e100,
        1e200,
        1e300,
        f64::MAX,
    ] {
        push_ulp_f64(&mut xs, v.to_bits(), 4);
        push_ulp_f64(&mut xs, (-v).to_bits(), 4);
    }
    for m in 1_i32..=60 {
        let v = 2.0_f64.powi(-m);
        xs.push(v);
        xs.push(-v);
    }
    let adv_count = xs.len();

    let mut state = 0x1234_5678_9abc_def1_u64;
    let rem = TARGET_TRIG_F64.saturating_sub(xs.len());
    for i in 0..rem {
        let r = next_rand(&mut state);
        let u = ((r >> 11) as f64) * (1.0 / (1_u64 << 53) as f64);
        let sign = if (i & 1) == 0 { 1.0 } else { -1.0 };
        let x = match i % 4 {
            0 => sign * (u * 32.0),
            1 => sign * (u * 1_048_576.0),
            2 => {
                let exp = ((i % 70) as i32) - 50;
                sign * (1.0 + u) * 2.0_f64.powi(exp)
            }
            _ => {
                let exp = 21 + ((i * 13) % 1000) as i32;
                sign * (1.0 + u) * 2.0_f64.powi(exp)
            }
        };
        xs.push(x);
    }
    (xs, adv_count)
}

fn build_trig_f32_inputs() -> (Vec<f32>, usize) {
    let mut xs = Vec::with_capacity(TARGET_TRIG_F32);
    xs.extend_from_slice(&specials_f32());

    for k in -64_i32..=64 {
        let base = (k as f32) * core::f32::consts::FRAC_PI_4;
        if base != 0.0 {
            push_ulp_f32(&mut xs, base.to_bits(), 3);
        }
    }
    for &k in &[100_i32, 1_000, 10_000, 20_860] {
        let v = (k as f32) * core::f32::consts::FRAC_PI_2;
        push_ulp_f32(&mut xs, v.to_bits(), 4);
        push_ulp_f32(&mut xs, (-v).to_bits(), 4);
    }
    // Fast-path threshold 2^15 +/- 32 ULP
    push_ulp_f32(&mut xs, 0x4700_0000, 32);
    push_ulp_f32(&mut xs, 0xc700_0000, 32);

    for &v in &[
        1e6_f32,
        1e10,
        1e22,
        2.0_f32.powi(50),
        2.0_f32.powi(100),
        1e35,
        f32::MAX,
    ] {
        push_ulp_f32(&mut xs, v.to_bits(), 4);
        push_ulp_f32(&mut xs, (-v).to_bits(), 4);
    }
    for m in 1_i32..=30 {
        let v = 2.0_f32.powi(-m);
        xs.push(v);
        xs.push(-v);
    }
    let adv_count = xs.len();

    let mut state = 0x2468_ace0_1357_9bdf_u64;
    let rem = TARGET_TRIG_F32.saturating_sub(xs.len());
    for i in 0..rem {
        let r = next_rand(&mut state);
        let u = ((r >> 40) as f32) * (1.0 / (1_u32 << 24) as f32);
        let sign = if (i & 1) == 0 { 1.0_f32 } else { -1.0_f32 };
        let x = match i % 4 {
            0 => sign * (u * 32.0_f32),
            1 => sign * (u * 32_768.0_f32),
            2 => {
                let exp = ((i % 40) as i32) - 25;
                sign * (1.0_f32 + u) * 2.0_f32.powi(exp)
            }
            _ => {
                let exp = 16 + ((i * 7) % 111) as i32;
                sign * (1.0_f32 + u) * 2.0_f32.powi(exp)
            }
        };
        xs.push(x);
    }
    (xs, adv_count)
}

fn build_tanh_f64_inputs() -> (Vec<f64>, usize) {
    let mut xs = Vec::with_capacity(TARGET_TANH_F64);
    xs.extend_from_slice(&specials_f64());

    for m in 1_i32..=60 {
        let v = 2.0_f64.powi(-m);
        xs.push(v);
        xs.push(-v);
    }
    // Small-band knot 0.25 +/- 32 ULP & saturation cutoff 19.061547 +/- 32 ULP
    push_ulp_f64(&mut xs, 0x3fd0_0000_0000_0000, 32);
    push_ulp_f64(&mut xs, 0xbfd0_0000_0000_0000, 32);
    push_ulp_f64(&mut xs, 0x4033_0fc1_931f_09c9, 32);
    push_ulp_f64(&mut xs, 0xc033_0fc1_931f_09c9, 32);
    for k in -64_i32..=64 {
        let v = f64::from(k) * (core::f64::consts::LN_2 / 32.0);
        xs.push(v);
    }
    let adv_count = xs.len();

    let mut state = 0x7654_3210_fedc_ba98_u64;
    let rem = TARGET_TANH_F64.saturating_sub(xs.len());
    for i in 0..rem {
        let r = next_rand(&mut state);
        let u = ((r >> 11) as f64) * (1.0 / (1_u64 << 53) as f64);
        let sign = if (i & 1) == 0 { 1.0 } else { -1.0 };
        let x = match i % 3 {
            0 => sign * (u * 22.0),
            1 => sign * (u * 0.5),
            _ => {
                let exp = ((i % 40) as i32) - 32;
                sign * (1.0 + u) * 2.0_f64.powi(exp)
            }
        };
        xs.push(x);
    }
    (xs, adv_count)
}

fn build_tanh_f32_inputs() -> (Vec<f32>, usize) {
    let mut xs = Vec::with_capacity(TARGET_TANH_F32);
    xs.extend_from_slice(&specials_f32());

    for m in 1_i32..=30 {
        let v = 2.0_f32.powi(-m);
        xs.push(v);
        xs.push(-v);
    }
    push_ulp_f32(&mut xs, 0x3e80_0000, 32);
    push_ulp_f32(&mut xs, 0xbe80_0000, 32);
    push_ulp_f32(&mut xs, 0x4110_2cb3, 32);
    push_ulp_f32(&mut xs, 0xc110_2cb3, 32);
    for k in -64_i32..=64 {
        xs.push((k as f32) * (core::f32::consts::LN_2 / 32.0));
    }
    let adv_count = xs.len();

    let mut state = 0x9988_7766_5544_3322_u64;
    let rem = TARGET_TANH_F32.saturating_sub(xs.len());
    for i in 0..rem {
        let r = next_rand(&mut state);
        let u = ((r >> 40) as f32) * (1.0 / (1_u32 << 24) as f32);
        let sign = if (i & 1) == 0 { 1.0_f32 } else { -1.0_f32 };
        let x = match i % 3 {
            0 => sign * (u * 11.0_f32),
            1 => sign * (u * 0.5_f32),
            _ => {
                let exp = ((i % 24) as i32) - 18;
                sign * (1.0_f32 + u) * 2.0_f32.powi(exp)
            }
        };
        xs.push(x);
    }
    (xs, adv_count)
}

fn build_erf_f64_inputs() -> (Vec<f64>, usize) {
    let mut xs = Vec::with_capacity(TARGET_ERF_F64);
    xs.extend_from_slice(&specials_f64());

    for m in 1_i32..=60 {
        let v = 2.0_f64.powi(-m);
        xs.push(v);
        xs.push(-v);
    }
    // All erf/erfc knots & saturation boundaries +/- 24 ULP
    for &bits in &[
        0x3fde_0000_0000_0000_u64, // 0.46875
        0x3ff6_0000_0000_0000,     // 1.375
        0x4000_0000_0000_0000,     // 2.0
        0x4006_0000_0000_0000,     // 2.75
        0x4017_744f_8f74_e94a,     // erfc negative saturation (~5.8636)
        0x4017_afb4_8dc9_6626,     // erf saturation (~5.9216)
        0x401a_0000_0000_0000,     // 6.5
        0x403a_8000_0000_0000,     // 26.5 (subnormal strip start)
        0x403b_39dc_41e4_8bfc,     // 27.226 (erfc zero cutoff)
    ] {
        push_ulp_f64(&mut xs, bits, 24);
        push_ulp_f64(&mut xs, bits ^ 0x8000_0000_0000_0000, 24);
    }
    // Dense 1,024-point subnormal tail [26.45, 27.30]
    for i in 0..1_024_usize {
        let t = (i as f64) / 1023.0;
        xs.push(26.45 + 0.85 * t);
    }
    let adv_count = xs.len();

    let mut state = 0xabcd_ef01_2345_6789_u64;
    let rem = TARGET_ERF_F64.saturating_sub(xs.len());
    for i in 0..rem {
        let r = next_rand(&mut state);
        let u = ((r >> 11) as f64) * (1.0 / (1_u64 << 53) as f64);
        let x = match i % 4 {
            0 => -7.0 + 14.0 * u,
            1 => 27.5 * u,
            2 => -0.5 + u,
            _ => {
                let exp = ((i % 40) as i32) - 35;
                let sign = if (i & 1) == 0 { 1.0 } else { -1.0 };
                sign * (1.0 + u) * 2.0_f64.powi(exp)
            }
        };
        xs.push(x);
    }
    (xs, adv_count)
}

fn build_erf_f32_inputs() -> (Vec<f32>, usize) {
    let mut xs = Vec::with_capacity(TARGET_ERF_F32);
    xs.extend_from_slice(&specials_f32());

    for m in 1_i32..=30 {
        let v = 2.0_f32.powi(-m);
        xs.push(v);
        xs.push(-v);
    }
    for &bits in &[
        0x3ef0_0000_u32, // 0.46875
        0x4010_0000,     // 2.25
        0x4075_47ca,     // erfc negative saturation (~3.8325)
        0x407a_d444,     // erf saturation (~3.9192)
        0x4112_0000,     // 9.125 (subnormal strip start)
        0x4120_ddfb,     // 10.054 (erfc zero cutoff)
    ] {
        push_ulp_f32(&mut xs, bits, 24);
        push_ulp_f32(&mut xs, bits ^ 0x8000_0000, 24);
    }
    // Dense 1,024-point subnormal tail [9.10, 10.10]
    for i in 0..1_024_usize {
        let t = (i as f32) / 1023.0_f32;
        xs.push(9.10_f32 + t);
    }
    let adv_count = xs.len();

    let mut state = 0xfedc_ba98_7654_3211_u64;
    let rem = TARGET_ERF_F32.saturating_sub(xs.len());
    for i in 0..rem {
        let r = next_rand(&mut state);
        let u = ((r >> 40) as f32) * (1.0 / (1_u32 << 24) as f32);
        let x = match i % 4 {
            0 => -5.0_f32 + 10.0_f32 * u,
            1 => 10.2_f32 * u,
            2 => -0.5_f32 + u,
            _ => {
                let exp = ((i % 24) as i32) - 20;
                let sign = if (i & 1) == 0 { 1.0_f32 } else { -1.0_f32 };
                sign * (1.0_f32 + u) * 2.0_f32.powi(exp)
            }
        };
        xs.push(x);
    }
    (xs, adv_count)
}

fn eq_f64_bits_or_nan(a: f64, b: f64) -> bool {
    a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan())
}

fn eq_f32_bits_or_nan(a: f32, b: f32) -> bool {
    a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan())
}

fn check_into_vs_in_place_f64(label: &str, a: &[f64], b: &[f64]) -> Result<(), String> {
    for (i, (&x, &y)) in a.iter().zip(b.iter()).enumerate() {
        if !eq_f64_bits_or_nan(x, y) {
            return Err(format!("{label}: into vs in_place bit mismatch at {i}"));
        }
    }
    Ok(())
}

fn check_into_vs_in_place_f32(label: &str, a: &[f32], b: &[f32]) -> Result<(), String> {
    for (i, (&x, &y)) in a.iter().zip(b.iter()).enumerate() {
        if !eq_f32_bits_or_nan(x, y) {
            return Err(format!("{label}: into vs in_place bit mismatch at {i}"));
        }
    }
    Ok(())
}

fn verify_sincos_length_checks() -> Result<(), String> {
    let s64 = [1.0_f64, 2.0, 3.0];
    let mut a64 = [10.0_f64, 20.0];
    let mut b64 = [30.0_f64, 40.0, 50.0];
    if sincos_f64_into(&s64, &mut a64, &mut b64)
        != Err(VmlError::LengthMismatch {
            src_len: 3,
            dst_len: 2,
        })
        || a64 != [10.0, 20.0]
        || b64 != [30.0, 40.0, 50.0]
    {
        return Err("sincos_f64_into failed length-mismatch zero-mutation check".into());
    }
    let s32 = [1.0_f32, 2.0];
    let mut a32 = [1.0_f32, 2.0];
    let mut b32 = [3.0_f32, 4.0, 5.0];
    if sincos_f32_into(&s32, &mut a32, &mut b32)
        != Err(VmlError::LengthMismatch {
            src_len: 2,
            dst_len: 3,
        })
        || a32 != [1.0, 2.0]
        || b32 != [3.0, 4.0, 5.0]
    {
        return Err("sincos_f32_into failed length-mismatch zero-mutation check".into());
    }
    Ok(())
}

const VML_EXT_DECIMAL_PY: &str = r#"
from decimal import Decimal, ROUND_HALF_EVEN, localcontext
import math
import struct
import sys
import numpy as np
import scipy.special as sp

buf = sys.stdin.buffer.read()
pos = 0

def read_u64():
    global pos
    (v,) = struct.unpack_from("<Q", buf, pos)
    pos += 8
    return v

def read_u64_array():
    global pos
    n = read_u64()
    out = np.frombuffer(buf, dtype="<u8", count=n, offset=pos)
    pos += 8 * n
    return out

def read_u32_array():
    global pos
    n = read_u64()
    out = np.frombuffer(buf, dtype="<u4", count=n, offset=pos)
    pos += 4 * n
    return out

def bits_to_f64(b):
    return struct.unpack("<d", struct.pack("<Q", int(b)))[0]

def f64_to_bits(x):
    return struct.unpack("<Q", struct.pack("<d", float(x)))[0]

def bits_to_f32(b):
    return struct.unpack("<f", struct.pack("<I", int(b)))[0]

def f32_to_bits(x):
    return struct.unpack("<I", struct.pack("<f", float(x)))[0]

# 540-digit Gauss-Legendre pi/2 (covers exact range reduction up to f64::MAX ~ 1.8e308)
def compute_pio2_540():
    with localcontext() as ctx:
        ctx.prec = 540
        a = Decimal(1)
        b = Decimal(1) / Decimal(2).sqrt()
        t = Decimal("0.25")
        p = Decimal(1)
        for _ in range(11):
            an = (a + b) / 2
            b = (a * b).sqrt()
            t -= p * (a - an) ** 2
            a = an
            p *= 2
        return (a + b) ** 2 / (8 * t)

PIO2_540 = compute_pio2_540()
with localcontext() as _ctx:
    _ctx.prec = 140
    SQRT_PI_140 = (+(PIO2_540 * 2)).sqrt()
    TWO_OVER_SQRT_PI_140 = Decimal(2) / SQRT_PI_140
    F64_MIN_NORMAL = Decimal(2) ** (-1022)
    TWO_POW_NEG1074 = Decimal(2) ** (-1074)
    F32_MIN_NORMAL = Decimal(2) ** (-126)
    TWO_POW_NEG149 = Decimal(2) ** (-149)

POS_ZERO_64 = 0
NEG_ZERO_64 = 1 << 63
ONE_64 = f64_to_bits(1.0)
NEG_ONE_64 = f64_to_bits(-1.0)
TWO_64 = f64_to_bits(2.0)

POS_ZERO_32 = 0
NEG_ZERO_32 = 1 << 31
ONE_32 = f32_to_bits(1.0)
NEG_ONE_32 = f32_to_bits(-1.0)
TWO_32 = f32_to_bits(2.0)

def exact_sin_cos_dec(x):
    if x == 0.0:
        return Decimal(0), Decimal(1)
    neg = x < 0.0
    with localcontext() as ctx:
        ctx.prec = 540
        dx = Decimal.from_float(abs(x))
        q_dec = (dx / PIO2_540).to_integral_value(rounding=ROUND_HALF_EVEN)
        r_full = dx - q_dec * PIO2_540
        q_mod = int(q_dec) & 3
    with localcontext() as ctx:
        ctx.prec = 140
        r = +r_full
        r2 = r * r
        ts = r
        s_val = r
        k = 1
        while True:
            ts = -ts * r2 / Decimal((2 * k) * (2 * k + 1))
            s_val += ts
            if abs(ts) < Decimal("1e-135"):
                break
            k += 1
        tc = Decimal(1)
        c_val = Decimal(1)
        k = 1
        while True:
            tc = -tc * r2 / Decimal((2 * k - 1) * (2 * k))
            c_val += tc
            if abs(tc) < Decimal("1e-135"):
                break
            k += 1
        if q_mod == 0:
            so, co = s_val, c_val
        elif q_mod == 1:
            so, co = c_val, -s_val
        elif q_mod == 2:
            so, co = -s_val, -c_val
        else:
            so, co = -c_val, s_val
        return (-so if neg else so), co

def exact_tanh_dec(x):
    if x == 0.0:
        return Decimal(0)
    neg = x < 0.0
    ax = abs(x)
    if ax >= 40.0:
        return Decimal(-1) if neg else Decimal(1)
    with localcontext() as ctx:
        ctx.prec = 140
        dx = Decimal.from_float(ax)
        if ax < 1e-12:
            dx2 = dx * dx
            val = dx * (Decimal(1) - dx2 / Decimal(3) + dx2 * dx2 * Decimal(2) / Decimal(15))
        else:
            e2x = (Decimal(2) * dx).exp()
            val = (e2x - Decimal(1)) / (e2x + Decimal(1))
        return -val if neg else val

def _dec_erfcx_pos(dx):
    with localcontext() as ctx:
        ctx.prec = 140
        if dx <= Decimal("3.5"):
            x2, term, s, n = dx * dx, dx, dx, 1
            while True:
                term = -term * x2 / Decimal(n)
                add = term / Decimal(2 * n + 1)
                s += add
                if abs(add) < Decimal("1e-135"):
                    break
                n += 1
            return (dx * dx).exp() * (Decimal(1) - s * TWO_OVER_SQRT_PI_140)
        n_terms = 520 if dx < Decimal("7.0") else 240
        cf = Decimal(0)
        for k in range(n_terms, 0, -1):
            cf = (Decimal(k) / Decimal(2)) / (dx + cf)
        return (Decimal(1) / SQRT_PI_140) / (dx + cf)

def exact_erf_dec(x):
    if x == 0.0:
        return Decimal(0)
    neg = x < 0.0
    ax = abs(x)
    if ax >= 12.0:
        return Decimal(-1) if neg else Decimal(1)
    with localcontext() as ctx:
        ctx.prec = 140
        dx = Decimal.from_float(ax)
        if ax <= 3.5:
            x2, term, s, n = dx * dx, dx, dx, 1
            while True:
                term = -term * x2 / Decimal(n)
                add = term / Decimal(2 * n + 1)
                s += add
                if abs(add) < Decimal("1e-135"):
                    break
                n += 1
            val = s * TWO_OVER_SQRT_PI_140
        else:
            val = Decimal(1) - (-dx * dx).exp() * _dec_erfcx_pos(dx)
        return -val if neg else val

def exact_erfc_dec(x):
    if x == 0.0:
        return Decimal(1)
    if x <= -12.0:
        return Decimal(2)
    if x >= 30.0:
        return Decimal(0)
    with localcontext() as ctx:
        ctx.prec = 140
        if abs(x) <= 3.5:
            return Decimal(1) - exact_erf_dec(x)
        dx = Decimal.from_float(abs(x))
        erfc_pos = (-dx * dx).exp() * _dec_erfcx_pos(dx)
        return (Decimal(2) - erfc_pos) if (x < 0.0) else erfc_pos

def ulp_dec(is_f32, got_b, exact):
    got = bits_to_f32(got_b) if is_f32 else bits_to_f64(got_b)
    if not math.isfinite(got):
        return float("inf")
    min_sub = TWO_POW_NEG149 if is_f32 else TWO_POW_NEG1074
    min_norm = F32_MIN_NORMAL if is_f32 else F64_MIN_NORMAL
    mant_bits = 23 if is_f32 else 52
    max_exp = 127 if is_f32 else 1023
    with localcontext() as ctx:
        ctx.prec = 140
        ay = abs(exact)
        if exact == 0:
            return 0.0 if got == 0.0 else float("inf")
        if ay < min_norm:
            u = min_sub
        else:
            approx = float(ay)
            e = max_exp if math.isinf(approx) else (math.frexp(approx)[1] - 1)
            p = Decimal(2) ** e
            while p * 2 <= ay:
                p *= 2
                e += 1
            while p > ay:
                p /= 2
                e -= 1
            u = Decimal(2) ** (e - mant_bits)
        return float(abs(Decimal.from_float(got) - exact) / u)

def check_special(op, is_f32, x, got_b):
    got = bits_to_f32(got_b) if is_f32 else bits_to_f64(got_b)
    pz = POS_ZERO_32 if is_f32 else POS_ZERO_64
    nz = NEG_ZERO_32 if is_f32 else NEG_ZERO_64
    one = ONE_32 if is_f32 else ONE_64
    none = NEG_ONE_32 if is_f32 else NEG_ONE_64
    two = TWO_32 if is_f32 else TWO_64
    if math.isnan(x):
        if not math.isnan(got):
            raise AssertionError(f"{op}(NaN) -> {got!r}")
        return True
    if x == 0.0:
        is_neg = math.copysign(1.0, x) < 0.0
        if op in ("sin", "tanh", "erf"):
            want = nz if is_neg else pz
        else:
            want = one
        if int(got_b) != want:
            raise AssertionError(f"{op}({x!r}): got 0x{int(got_b):x} != want 0x{want:x}")
        return True
    if math.isinf(x):
        if op in ("sin", "cos"):
            if not math.isnan(got):
                raise AssertionError(f"{op}({x!r}) -> {got!r}, expected NaN")
        elif op in ("tanh", "erf"):
            want = one if x > 0.0 else none
            if int(got_b) != want:
                raise AssertionError(f"{op}({x!r}) -> 0x{int(got_b):x} != 0x{want:x}")
        elif op == "erfc":
            want = pz if x > 0.0 else two
            if int(got_b) != want:
                raise AssertionError(f"{op}({x!r}) -> 0x{int(got_b):x} != 0x{want:x}")
        return True
    return False

summary = []

def verify_trig(is_f32):
    tag = "f32" if is_f32 else "f64"
    adv = read_u64()
    xs_b = read_u32_array() if is_f32 else read_u64_array()
    sin_b = read_u32_array() if is_f32 else read_u64_array()
    cos_b = read_u32_array() if is_f32 else read_u64_array()
    n = len(xs_b)
    with np.errstate(invalid="ignore"):
        xs_f = xs_b.view("<f4").astype(np.float64) if is_f32 else xs_b.view("<f8")
        ref_sin = np.sin(xs_f)
        ref_cos = np.cos(xs_f)
        if is_f32:
            ref_sin_b = ref_sin.astype(np.float32).view("<u4")
            ref_cos_b = ref_cos.astype(np.float32).view("<u4")
        else:
            ref_sin_b = ref_sin.view("<u8")
            ref_cos_b = ref_cos.view("<u8")
        need = (sin_b != ref_sin_b) | (cos_b != ref_cos_b) | (np.abs(xs_f) > 1e12)
    need[:adv] = True
    need[::64] = True
    idxs = np.flatnonzero(need)
    max_s = 0.0
    max_c = 0.0
    for i in idxs:
        x = float(xs_f[i])
        sb = int(sin_b[i])
        cb = int(cos_b[i])
        s_sp = check_special("sin", is_f32, x, sb)
        c_sp = check_special("cos", is_f32, x, cb)
        if s_sp and c_sp:
            continue
        es, ec = exact_sin_cos_dec(x)
        us = ulp_dec(is_f32, sb, es)
        uc = ulp_dec(is_f32, cb, ec)
        if us >= 1.0:
            raise AssertionError(f"sin_{tag}({x!r}): ULP {us:.6f} >= 1.0")
        if uc >= 1.0:
            raise AssertionError(f"cos_{tag}({x!r}): ULP {uc:.6f} >= 1.0")
        if us > max_s:
            max_s = us
        if uc > max_c:
            max_c = uc
    summary.append(f"trig_{tag}:n={n},dec={len(idxs)},sin_ulp={max_s:.4f},cos_ulp={max_c:.4f}")

def verify_unary(op, is_f32, ulp_limit=1.0, label_prefix=""):
    tag = "f32" if is_f32 else "f64"
    adv = read_u64()
    xs_b = read_u32_array() if is_f32 else read_u64_array()
    got_b = read_u32_array() if is_f32 else read_u64_array()
    n = len(xs_b)
    with np.errstate(invalid="ignore", under="ignore", over="ignore"):
        xs_f = xs_b.view("<f4").astype(np.float64) if is_f32 else xs_b.view("<f8")
        if op == "tanh":
            ref = np.tanh(xs_f)
        elif op == "erf":
            ref = sp.erf(xs_f)
        elif op == "erfc":
            ref = sp.erfc(xs_f)
        else:
            raise AssertionError(op)
        if is_f32:
            ref_b = ref.astype(np.float32).view("<u4")
        else:
            ref_b = ref.view("<u8")
        # Also cross-check against scipy.special on finite normal erf/erfc points.
        # Note: for `erfc_f64` on `x > 6`, `scipy.special.erfc` itself loses up to
        # `~x^2 * eps / 2 <= 8e-14` (~260 ULPs near x=25) from unsplit `exp(-x^2)`,
        # while the authoritative 140-digit Decimal check below enforces `< 1.0 ULP`.
        if op in ("erf", "erfc") and label_prefix == "":
            got_f = got_b.view("<f4").astype(np.float64) if is_f32 else got_b.view("<f8")
            fin = np.isfinite(xs_f) & np.isfinite(ref) & (np.abs(ref) >= (1e-37 if is_f32 else 1e-305))
            if np.any(fin):
                rel = np.abs(got_f[fin] - ref[fin]) / np.maximum(np.abs(ref[fin]), 1e-300)
                if is_f32:
                    tol = 1e-6
                    worst_rel = float(np.max(rel))
                    if worst_rel > tol:
                        raise AssertionError(f"{op}_{tag} scipy.special cross-check rel={worst_rel:.3e} > {tol}")
                elif op == "erfc":
                    xs_fin = xs_f[fin]
                    lo = xs_fin <= 6.0
                    hi = xs_fin > 6.0
                    if np.any(lo) and float(np.max(rel[lo])) > 1e-14:
                        raise AssertionError(f"erfc_f64 (x<=6) scipy.special cross-check rel={float(np.max(rel[lo])):.3e} > 1e-14")
                    if np.any(hi) and float(np.max(rel[hi])) > 1e-13:
                        raise AssertionError(f"erfc_f64 (x>6) scipy.special cross-check rel={float(np.max(rel[hi])):.3e} > 1e-13")
                else:
                    worst_rel = float(np.max(rel))
                    if worst_rel > 1e-14:
                        raise AssertionError(f"{op}_{tag} scipy.special cross-check rel={worst_rel:.3e} > 1e-14")
    need = (got_b != ref_b)
    need[:adv] = True
    need[::64] = True
    idxs = np.flatnonzero(need)
    exact_fn = {"tanh": exact_tanh_dec, "erf": exact_erf_dec, "erfc": exact_erfc_dec}[op]
    max_u = 0.0
    for i in idxs:
        x = float(xs_f[i])
        gb = int(got_b[i])
        if check_special(op, is_f32, x, gb):
            continue
        ex = exact_fn(x)
        if op == "erfc":
            nz = NEG_ZERO_32 if is_f32 else NEG_ZERO_64
            if gb == nz:
                raise AssertionError(f"{label_prefix}{op}_{tag}({x!r}): unexpected -0.0")
            if ex == 0:
                pz = POS_ZERO_32 if is_f32 else POS_ZERO_64
                if gb != pz:
                    raise AssertionError(f"{label_prefix}{op}_{tag}({x!r}): expected +0.0, got 0x{gb:x}")
                continue
        u = ulp_dec(is_f32, gb, ex)
        if u >= ulp_limit:
            raise AssertionError(f"{label_prefix}{op}_{tag}({x!r}): ULP {u:.6f} >= {ulp_limit}")
        if u > max_u:
            max_u = u
    summary.append(f"{label_prefix}{op}_{tag}:n={n},dec={len(idxs)},max_ulp={max_u:.4f}")

verify_trig(False)
verify_trig(True)
verify_unary("tanh", False, 1.0)
verify_unary("tanh", True, 1.0)
verify_unary("erf", False, 1.0)
verify_unary("erfc", False, 1.0)
verify_unary("erf", True, 1.0)
verify_unary("erfc", True, 1.0)

# Cross-check pure-Rust scalar fdlibm benchmark baselines against 140-digit Decimal
verify_unary("erf", False, 1.0, "fdlibm_")
verify_unary("erfc", False, 2.5, "fdlibm_")
verify_unary("erf", True, 1.0, "fdlibm_")
verify_unary("erfc", True, 2.5, "fdlibm_")

def verify_powi(is_f32):
    global pos
    tag = "f32" if is_f32 else "f64"
    pz = POS_ZERO_32 if is_f32 else POS_ZERO_64
    nz = NEG_ZERO_32 if is_f32 else NEG_ZERO_64
    one = ONE_32 if is_f32 else ONE_64
    none = NEG_ONE_32 if is_f32 else NEG_ONE_64
    pinf = 0x7F80_0000 if is_f32 else 0x7FF0_0000_0000_0000
    ninf = 0xFF80_0000 if is_f32 else 0xFFF0_0000_0000_0000
    max_fin = (Decimal(2) - Decimal(2) ** (-24)) * (Decimal(2) ** 127) if is_f32 else (
        (Decimal(2) - Decimal(2) ** (-53)) * (Decimal(2) ** 1023)
    )
    min_half_sub = Decimal(2) ** (-150) if is_f32 else Decimal(2) ** (-1075)
    num_exps = read_u64()
    max_ratio = 0.0
    total_pts = 0
    for _ in range(num_exps):
        exp = struct.unpack_from("<i", buf, pos)[0]
        pos += 4
        xs_b = read_u32_array() if is_f32 else read_u64_array()
        ys_b = read_u32_array() if is_f32 else read_u64_array()
        total_pts += len(xs_b)
        odd = (abs(exp) & 1) == 1
        higham = 0.0 if exp in (0, 1) else (0.5 if exp in (-1, 2) else float(abs(exp)))
        for xb_i, yb_i in zip(xs_b, ys_b):
            xb, yb = int(xb_i), int(yb_i)
            x = bits_to_f32(xb) if is_f32 else bits_to_f64(xb)
            y = bits_to_f32(yb) if is_f32 else bits_to_f64(yb)
            if exp == 0:
                if yb != one:
                    raise AssertionError(f"powi_{tag}({x!r}, 0): got 0x{yb:x} != +1.0")
                continue
            if math.isnan(x):
                if not math.isnan(y):
                    raise AssertionError(f"powi_{tag}(NaN, {exp}): got {y!r}")
                continue
            if exp == 1:
                if yb != xb:
                    raise AssertionError(f"powi_{tag}({x!r}, 1): 0x{yb:x} != 0x{xb:x}")
                continue
            if x == 0.0:
                neg = math.copysign(1.0, x) < 0.0
                if exp > 0:
                    want = nz if (neg and odd) else pz
                else:
                    want = ninf if (neg and odd) else pinf
                if yb != want:
                    raise AssertionError(f"powi_{tag}({x!r}, {exp}): 0x{yb:x} != 0x{want:x}")
                continue
            if math.isinf(x):
                neg = x < 0.0
                if exp > 0:
                    want = ninf if (neg and odd) else pinf
                else:
                    want = nz if (neg and odd) else pz
                if yb != want:
                    raise AssertionError(f"powi_{tag}({x!r}, {exp}): 0x{yb:x} != 0x{want:x}")
                continue
            if abs(exp) > 2000:
                ax = abs(x)
                if ax == 1.0:
                    want = none if (x < 0.0 and odd) else one
                elif (ax > 1.0 and exp > 0) or (ax < 1.0 and exp < 0):
                    want = ninf if (x < 0.0 and odd) else pinf
                else:
                    want = nz if (x < 0.0 and odd) else pz
                if yb != want:
                    raise AssertionError(f"powi_{tag}({x!r}, {exp}): 0x{yb:x} != 0x{want:x}")
                continue
            with localcontext() as ctx:
                ctx.prec = 140
                ex = Decimal.from_float(x) ** exp
                aex = abs(ex)
                if aex >= max_fin:
                    want = ninf if (ex < 0) else pinf
                    if yb != want:
                        raise AssertionError(f"powi_{tag}({x!r}, {exp}) ovf: 0x{yb:x} != 0x{want:x}")
                elif aex <= min_half_sub:
                    want = nz if (x < 0.0 and odd) else pz
                    if yb != want:
                        raise AssertionError(f"powi_{tag}({x!r}, {exp}) udf: 0x{yb:x} != 0x{want:x}")
                else:
                    u = ulp_dec(is_f32, yb, ex)
                    lim = higham + 0.5
                    if u > lim:
                        raise AssertionError(f"powi_{tag}({x!r}, {exp}): ULP {u:.4f} > {lim}")
                    if higham > 0.0:
                        max_ratio = max(max_ratio, u / higham)
    summary.append(f"powi_{tag}:pts={total_pts},max_ulp_over_higham={max_ratio:.3f}")

verify_powi(False)
verify_powi(True)

if pos != len(buf):
    raise AssertionError(f"trailing bytes in VML Phase-3 oracle stream: {len(buf) - pos}")

print("VML Phase-3 110/540-digit Decimal + SciPy ULP oracle PASS (" + "; ".join(summary) + ")")
"#;

/// Run the dense and adversarial 110/540-digit `Decimal` + `scipy.special` ULP oracle for all 12
/// Issue #57 `linearspan-vml` Phase-3 paths (`sin`, `cos`, `sincos`, `tanh`, `erf`, `erfc` x
/// `f64`/`f32`) plus the pure-Rust `fdlibm` scalar `erf`/`erfc` benchmark baselines.
pub(crate) fn run_vml_ext_oracles() -> Result<(), String> {
    verify_sincos_length_checks()?;
    let mut payload = Vec::new();

    // 1. sin / cos / sincos (f64)
    let (trig64, trig64_adv) = build_trig_f64_inputs();
    let mut sin64 = vec![0.0_f64; trig64.len()];
    let mut cos64 = vec![0.0_f64; trig64.len()];
    let mut sc_s64 = vec![0.0_f64; trig64.len()];
    let mut sc_c64 = vec![0.0_f64; trig64.len()];
    sin_f64_into(&trig64, &mut sin64).map_err(|e| format!("sin_f64_into: {e}"))?;
    cos_f64_into(&trig64, &mut cos64).map_err(|e| format!("cos_f64_into: {e}"))?;
    sincos_f64_into(&trig64, &mut sc_s64, &mut sc_c64)
        .map_err(|e| format!("sincos_f64_into: {e}"))?;
    let mut sin64_ip = trig64.clone();
    sin_f64_in_place(&mut sin64_ip);
    let mut cos64_ip = trig64.clone();
    cos_f64_in_place(&mut cos64_ip);
    check_into_vs_in_place_f64("sin_f64", &sin64, &sin64_ip)?;
    check_into_vs_in_place_f64("cos_f64", &cos64, &cos64_ip)?;
    for i in 0..trig64.len() {
        if !eq_f64_bits_or_nan(sc_s64[i], sin64[i]) || !eq_f64_bits_or_nan(sc_c64[i], cos64[i]) {
            return Err(format!(
                "sincos_f64_into != (sin_f64, cos_f64) bitwise at {i} (x={:?})",
                trig64[i]
            ));
        }
    }
    push_u64(&mut payload, trig64_adv as u64);
    push_f64_bits(&mut payload, &trig64);
    push_f64_bits(&mut payload, &sc_s64);
    push_f64_bits(&mut payload, &sc_c64);

    // 2. sin / cos / sincos (f32)
    let (trig32, trig32_adv) = build_trig_f32_inputs();
    let mut sin32 = vec![0.0_f32; trig32.len()];
    let mut cos32 = vec![0.0_f32; trig32.len()];
    let mut sc_s32 = vec![0.0_f32; trig32.len()];
    let mut sc_c32 = vec![0.0_f32; trig32.len()];
    sin_f32_into(&trig32, &mut sin32).map_err(|e| format!("sin_f32_into: {e}"))?;
    cos_f32_into(&trig32, &mut cos32).map_err(|e| format!("cos_f32_into: {e}"))?;
    sincos_f32_into(&trig32, &mut sc_s32, &mut sc_c32)
        .map_err(|e| format!("sincos_f32_into: {e}"))?;
    let mut sin32_ip = trig32.clone();
    sin_f32_in_place(&mut sin32_ip);
    let mut cos32_ip = trig32.clone();
    cos_f32_in_place(&mut cos32_ip);
    check_into_vs_in_place_f32("sin_f32", &sin32, &sin32_ip)?;
    check_into_vs_in_place_f32("cos_f32", &cos32, &cos32_ip)?;
    for i in 0..trig32.len() {
        if !eq_f32_bits_or_nan(sc_s32[i], sin32[i]) || !eq_f32_bits_or_nan(sc_c32[i], cos32[i]) {
            return Err(format!(
                "sincos_f32_into != (sin_f32, cos_f32) bitwise at {i} (x={:?})",
                trig32[i]
            ));
        }
    }
    push_u64(&mut payload, trig32_adv as u64);
    push_f32_bits(&mut payload, &trig32);
    push_f32_bits(&mut payload, &sc_s32);
    push_f32_bits(&mut payload, &sc_c32);

    // 3. tanh (f64 & f32)
    let (tanh64_x, tanh64_adv) = build_tanh_f64_inputs();
    let mut tanh64_y = vec![0.0_f64; tanh64_x.len()];
    tanh_f64_into(&tanh64_x, &mut tanh64_y).map_err(|e| format!("tanh_f64_into: {e}"))?;
    let mut tanh64_ip = tanh64_x.clone();
    tanh_f64_in_place(&mut tanh64_ip);
    check_into_vs_in_place_f64("tanh_f64", &tanh64_y, &tanh64_ip)?;
    push_u64(&mut payload, tanh64_adv as u64);
    push_f64_bits(&mut payload, &tanh64_x);
    push_f64_bits(&mut payload, &tanh64_y);

    let (tanh32_x, tanh32_adv) = build_tanh_f32_inputs();
    let mut tanh32_y = vec![0.0_f32; tanh32_x.len()];
    tanh_f32_into(&tanh32_x, &mut tanh32_y).map_err(|e| format!("tanh_f32_into: {e}"))?;
    let mut tanh32_ip = tanh32_x.clone();
    tanh_f32_in_place(&mut tanh32_ip);
    check_into_vs_in_place_f32("tanh_f32", &tanh32_y, &tanh32_ip)?;
    push_u64(&mut payload, tanh32_adv as u64);
    push_f32_bits(&mut payload, &tanh32_x);
    push_f32_bits(&mut payload, &tanh32_y);

    // 4. erf / erfc (f64 & f32)
    let (erf64_x, erf64_adv) = build_erf_f64_inputs();
    let mut erf64_y = vec![0.0_f64; erf64_x.len()];
    erf_f64_into(&erf64_x, &mut erf64_y).map_err(|e| format!("erf_f64_into: {e}"))?;
    let mut erf64_ip = erf64_x.clone();
    erf_f64_in_place(&mut erf64_ip);
    check_into_vs_in_place_f64("erf_f64", &erf64_y, &erf64_ip)?;
    push_u64(&mut payload, erf64_adv as u64);
    push_f64_bits(&mut payload, &erf64_x);
    push_f64_bits(&mut payload, &erf64_y);

    let mut erfc64_y = vec![0.0_f64; erf64_x.len()];
    erfc_f64_into(&erf64_x, &mut erfc64_y).map_err(|e| format!("erfc_f64_into: {e}"))?;
    let mut erfc64_ip = erf64_x.clone();
    erfc_f64_in_place(&mut erfc64_ip);
    check_into_vs_in_place_f64("erfc_f64", &erfc64_y, &erfc64_ip)?;
    push_u64(&mut payload, erf64_adv as u64);
    push_f64_bits(&mut payload, &erf64_x);
    push_f64_bits(&mut payload, &erfc64_y);

    let (erf32_x, erf32_adv) = build_erf_f32_inputs();
    let mut erf32_y = vec![0.0_f32; erf32_x.len()];
    erf_f32_into(&erf32_x, &mut erf32_y).map_err(|e| format!("erf_f32_into: {e}"))?;
    let mut erf32_ip = erf32_x.clone();
    erf_f32_in_place(&mut erf32_ip);
    check_into_vs_in_place_f32("erf_f32", &erf32_y, &erf32_ip)?;
    push_u64(&mut payload, erf32_adv as u64);
    push_f32_bits(&mut payload, &erf32_x);
    push_f32_bits(&mut payload, &erf32_y);

    let mut erfc32_y = vec![0.0_f32; erf32_x.len()];
    erfc_f32_into(&erf32_x, &mut erfc32_y).map_err(|e| format!("erfc_f32_into: {e}"))?;
    let mut erfc32_ip = erf32_x.clone();
    erfc_f32_in_place(&mut erfc32_ip);
    check_into_vs_in_place_f32("erfc_f32", &erfc32_y, &erfc32_ip)?;
    push_u64(&mut payload, erf32_adv as u64);
    push_f32_bits(&mut payload, &erf32_x);
    push_f32_bits(&mut payload, &erfc32_y);

    // 5. Cross-check pure-Rust scalar fdlibm benchmark baselines against 140-digit Decimal
    let ref64_x = &erf64_x[..erf64_x.len().min(TARGET_REF_CHECK)];
    let ref64_erf: Vec<f64> = ref64_x.iter().map(|&x| scalar_ref_erf_f64(x)).collect();
    let ref64_erfc: Vec<f64> = ref64_x.iter().map(|&x| scalar_ref_erfc_f64(x)).collect();
    push_u64(&mut payload, ref64_x.len() as u64);
    push_f64_bits(&mut payload, ref64_x);
    push_f64_bits(&mut payload, &ref64_erf);
    push_u64(&mut payload, ref64_x.len() as u64);
    push_f64_bits(&mut payload, ref64_x);
    push_f64_bits(&mut payload, &ref64_erfc);

    let ref32_x = &erf32_x[..erf32_x.len().min(TARGET_REF_CHECK)];
    let ref32_erf: Vec<f32> = ref32_x.iter().map(|&x| scalar_ref_erf_f32(x)).collect();
    let ref32_erfc: Vec<f32> = ref32_x.iter().map(|&x| scalar_ref_erfc_f32(x)).collect();
    push_u64(&mut payload, ref32_x.len() as u64);
    push_f32_bits(&mut payload, ref32_x);
    push_f32_bits(&mut payload, &ref32_erf);
    push_u64(&mut payload, ref32_x.len() as u64);
    push_f32_bits(&mut payload, ref32_x);
    push_f32_bits(&mut payload, &ref32_erfc);

    // 6. Pure-Rust zero-libm `powi*` 140-digit Decimal + extreme-scale rescue oracle (`f64` & `f32`)
    let powi_exps_f64 = [
        i32::MIN,
        -1074,
        -17,
        -4,
        -3,
        -2,
        -1,
        0,
        1,
        2,
        3,
        4,
        5,
        17,
        i32::MAX,
    ];
    let mut powi_x64 = specials_f64().to_vec();
    powi_x64.extend_from_slice(&[
        2.0,
        -2.0,
        0.5,
        -0.5,
        1.375,
        -0.875,
        1e-200,
        1e-160,
        1e-154,
        1e155,
        1e200,
        f64::from_bits(0x1ff0_0000_0000_0001),
        f64::from_bits(0x5ff8_0000_0000_0000),
    ]);
    let mut state64 = 0x0057_0064_u64;
    for _ in 0..96 {
        let u = (next_rand(&mut state64) >> 11) as f64 * 2.0_f64.powi(-53);
        let sign = if (next_rand(&mut state64) & 1) == 0 {
            1.0
        } else {
            -1.0
        };
        powi_x64.push(sign * 2.0_f64.powf(-8.0 + 16.0 * u));
    }
    push_u64(&mut payload, powi_exps_f64.len() as u64);
    for &exp in &powi_exps_f64 {
        let mut y = vec![0.0_f64; powi_x64.len()];
        powi_scalar_f64_into(&powi_x64, exp, &mut y)
            .map_err(|e| format!("powi_scalar_f64_into({exp}): {e}"))?;
        let mut ip = powi_x64.clone();
        powi_scalar_f64_in_place(&mut ip, exp);
        check_into_vs_in_place_f64("powi_f64", &y, &ip)?;
        for (&bx, &by) in powi_x64.iter().zip(&y) {
            if !eq_f64_bits_or_nan(by, powi_f64(bx, exp)) {
                return Err(format!("powi_f64({bx:?}, {exp}) != slice bitwise"));
            }
        }
        payload.extend_from_slice(&exp.to_le_bytes());
        push_f64_bits(&mut payload, &powi_x64);
        push_f64_bits(&mut payload, &y);
    }

    let powi_exps_f32 = [
        i32::MIN,
        -149,
        -17,
        -4,
        -3,
        -2,
        -1,
        0,
        1,
        2,
        3,
        4,
        5,
        17,
        i32::MAX,
    ];
    let mut powi_x32 = specials_f32().to_vec();
    powi_x32.extend_from_slice(&[
        2.0,
        -2.0,
        0.5,
        -0.5,
        1.375,
        -0.875,
        1e-25,
        1e-20,
        1e20,
        1e25,
        f32::from_bits(0x1f80_0001),
        f32::from_bits(0x5fc0_0000),
    ]);
    let mut state32 = 0x0057_0032_u64;
    for _ in 0..96 {
        let u = (next_rand(&mut state32) >> 11) as f64 * 2.0_f64.powi(-53);
        let sign = if (next_rand(&mut state32) & 1) == 0 {
            1.0_f32
        } else {
            -1.0_f32
        };
        powi_x32.push(sign * (2.0_f64.powf(-4.0 + 8.0 * u) as f32));
    }
    push_u64(&mut payload, powi_exps_f32.len() as u64);
    for &exp in &powi_exps_f32 {
        let mut y = vec![0.0_f32; powi_x32.len()];
        powi_scalar_f32_into(&powi_x32, exp, &mut y)
            .map_err(|e| format!("powi_scalar_f32_into({exp}): {e}"))?;
        let mut ip = powi_x32.clone();
        powi_scalar_f32_in_place(&mut ip, exp);
        check_into_vs_in_place_f32("powi_f32", &y, &ip)?;
        for (&bx, &by) in powi_x32.iter().zip(&y) {
            if !eq_f32_bits_or_nan(by, powi_f32(bx, exp)) {
                return Err(format!("powi_f32({bx:?}, {exp}) != slice bitwise"));
            }
        }
        payload.extend_from_slice(&exp.to_le_bytes());
        push_f32_bits(&mut payload, &powi_x32);
        push_f32_bits(&mut payload, &y);
    }

    super::run_python_oracle(
        VML_EXT_DECIMAL_PY,
        &payload,
        "VML Phase-3 110/540-digit Decimal + SciPy ULP oracle",
    )
}
