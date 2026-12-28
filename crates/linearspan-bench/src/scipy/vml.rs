//! Dense and adversarial 110-digit `decimal` / `math` ULP oracle for `linearspan-vml` (`f64` & `pow` `f64`/`f32`).
//!
//! Evaluates `>= 250,000` points per unary `f64` function across uniform binade sweeps, subnormal
//! output neighborhoods (`[-745.13322, -708.3964]`), threshold neighbors (`EXP_MAX/MIN ± 16 ULP`,
//! `EXPM1_SAT ± 16 ULP`), $k \ln 2 \pm \{0, 2^{-53}, \frac{\ln 2}{2}\}$, $1 \pm 2^{-m}$,
//! $\pm 2^{-m}$, and $2^{53} \pm 16$, plus dense & adversarial `pow` / `pow_scalar` (`f64` & `f32`)
//! pairs across normal, subnormal, near-1, bin-edge, and IEEE-754-2019 special values, asserting
//! strictly **`max_ulp < 1.0`** (`sqrt == 0.0`).

use linearspan_vml::{
    exp_f64_in_place, exp_f64_into, expm1_f64_in_place, expm1_f64_into, ln_f64_in_place,
    ln_f64_into, log1p_f64_in_place, log1p_f64_into, pow_f32_in_place, pow_f32_into,
    pow_f64_in_place, pow_f64_into, pow_scalar_f32_in_place, pow_scalar_f32_into,
    pow_scalar_f64_in_place, pow_scalar_f64_into, sqrt_f64_in_place, sqrt_f64_into,
};

const TARGET_POINTS_PER_OP: usize = 262_144;
const TARGET_POW_PAIRS: usize = 32_768;

const EXP_F64_MAX_BITS: u64 = 0x4086_2e42_fefa_39ef;
const EXP_F64_MIN_BITS: u64 = 0xc087_4910_d52d_3051;
const EXPM1_F64_SAT_BITS: u64 = 0xc042_b708_8723_20e1;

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

fn push_ulp_neighbors(out: &mut Vec<f64>, center_bits: u64, radius: u64) {
    let lo = center_bits.saturating_sub(radius);
    let hi = center_bits.saturating_add(radius);
    for bits in lo..=hi {
        out.push(f64::from_bits(bits));
    }
}

fn special_f64_values() -> [f64; 14] {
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
    ]
}

fn build_exp_inputs() -> (Vec<f64>, usize) {
    let mut xs = Vec::with_capacity(TARGET_POINTS_PER_OP);
    xs.extend_from_slice(&special_f64_values());
    xs.push(f64::from_bits(0x7ff8_0000_0000_0042));
    push_ulp_neighbors(&mut xs, EXP_F64_MAX_BITS, 16);
    push_ulp_neighbors(&mut xs, EXP_F64_MIN_BITS, 16);
    push_ulp_neighbors(&mut xs, EXPM1_F64_SAT_BITS, 16);

    // k * ln(2) +/- {0, 2^-53, ln(2)/2} for k in -1075..=1024
    let ln2 = core::f64::consts::LN_2;
    let half_ln2 = 0.5 * ln2;
    for k in -1075_i32..=1024 {
        let base = f64::from(k) * ln2;
        xs.push(base);
        xs.push(base + 2.0_f64.powi(-53));
        xs.push(base - 2.0_f64.powi(-53));
        xs.push(base + half_ln2);
        xs.push(base - half_ln2);
    }
    // +/- 2^-m for m in 1..=1074
    for m in 1_i32..=1074 {
        let v = 2.0_f64.powi(-m);
        xs.push(v);
        xs.push(-v);
    }
    // Subnormal output neighborhood [-745.13322, -708.3964]
    let sub_n = 4096_usize;
    for i in 0..sub_n {
        let t = (i as f64) / ((sub_n - 1) as f64);
        xs.push(-745.13322 + (745.13322 - 708.3964) * t);
    }
    let adversarial_count = xs.len();

    // Dense binade sweep filling up to TARGET_POINTS_PER_OP
    let rem = TARGET_POINTS_PER_OP.saturating_sub(xs.len());
    let mut state = 0x9e37_79b9_7f4a_7c15_u64;
    for i in 0..rem {
        state ^= state >> 12;
        state ^= state << 25;
        state ^= state >> 27;
        let u = ((state.wrapping_mul(0x2545_f491_4f6c_dd1d) >> 11) as f64)
            * (1.0 / (1_u64 << 53) as f64);
        let x = match i % 4 {
            0 => -746.0 + 1456.0 * u,
            1 => -40.0 + 80.0 * u,
            _ => {
                let exp = ((i % 64) as i32) - 54;
                let sign = if (i & 1) == 0 { 1.0 } else { -1.0 };
                sign * (1.0 + u) * 2.0_f64.powi(exp)
            }
        };
        xs.push(x);
    }
    (xs, adversarial_count)
}

fn build_ln_inputs() -> (Vec<f64>, usize) {
    let mut xs = Vec::with_capacity(TARGET_POINTS_PER_OP);
    xs.extend_from_slice(&special_f64_values());
    xs.push(f64::from_bits(0x7ff8_0000_0000_0042));
    xs.push(-2.5);

    // 1 +/- 2^-m for m in 1..=54
    for m in 1_i32..=54 {
        let d = 2.0_f64.powi(-m);
        xs.push(1.0 + d);
        xs.push(1.0 - d);
    }
    // 2^e * (1 +/- tiny) across all binary64 binades including subnormals
    for e in -1074_i32..=1023 {
        let v = 2.0_f64.powi(e);
        xs.push(v);
        if v.to_bits() < f64::MAX.to_bits() {
            xs.push(f64::from_bits(v.to_bits() + 1));
        }
        if v.to_bits() > 1 {
            xs.push(f64::from_bits(v.to_bits() - 1));
        }
    }
    // sqrt(2)/2 and sqrt(2) split boundaries
    push_ulp_neighbors(&mut xs, 0x3fe6_a09e_667f_3bcd, 16);
    push_ulp_neighbors(&mut xs, 0x3ff6_a09e_667f_3bcd, 16);
    let adversarial_count = xs.len();

    let rem = TARGET_POINTS_PER_OP.saturating_sub(xs.len());
    let mut state = 0xd1b5_4a32_d192_ed03_u64;
    for i in 0..rem {
        state ^= state >> 12;
        state ^= state << 25;
        state ^= state >> 27;
        let bits = state.wrapping_mul(0x2545_f491_4f6c_dd1d);
        let mant = bits & 0x000f_ffff_ffff_ffff;
        let exp_field = ((i % 2046) as u64 + 1) << 52;
        xs.push(f64::from_bits(exp_field | mant));
    }
    (xs, adversarial_count)
}

fn build_log1p_inputs() -> (Vec<f64>, usize) {
    let mut xs = Vec::with_capacity(TARGET_POINTS_PER_OP);
    xs.extend_from_slice(&special_f64_values());
    xs.push(f64::from_bits(0x7ff8_0000_0000_0042));
    xs.push(-1.5);

    // +/- 2^-m for m in 1..=1074
    for m in 1_i32..=1074 {
        let v = 2.0_f64.powi(-m);
        xs.push(v);
        xs.push(-v);
    }
    // 1 +/- 2^-m around 0 and -1
    for m in 1_i32..=54 {
        let d = 2.0_f64.powi(-m);
        xs.push(-1.0 + d);
        xs.push(1.0 + d);
        xs.push(1.0 - d);
    }
    // 2^53 +/- 16 giant-x guard neighborhood
    let two_53 = (1_u64 << 53) as f64;
    for k in -16_i32..=16 {
        xs.push(two_53 + f64::from(k));
    }
    let adversarial_count = xs.len();

    let rem = TARGET_POINTS_PER_OP.saturating_sub(xs.len());
    let mut state = 0x94d0_49bb_1331_11eb_u64;
    for i in 0..rem {
        state ^= state >> 12;
        state ^= state << 25;
        state ^= state >> 27;
        let bits = state.wrapping_mul(0x2545_f491_4f6c_dd1d);
        let u = ((bits >> 11) as f64) * (1.0 / (1_u64 << 53) as f64);
        let x = match i % 4 {
            0 => -0.999_999 + 1.999_999 * u,
            1 => {
                let exp = ((i % 100) as i32) - 80;
                let sign = if (i & 1) == 0 { 1.0 } else { -1.0 };
                sign * (1.0 + u) * 2.0_f64.powi(exp)
            }
            2 => {
                let exp = ((i % 1020) as i32) + 1;
                (1.0 + u) * 2.0_f64.powi(exp)
            }
            _ => -1.0 + 2.0_f64.powf(-50.0 * u),
        };
        xs.push(x);
    }
    (xs, adversarial_count)
}

fn build_pow_f64_inputs() -> (Vec<f64>, Vec<f64>, usize) {
    let mut xs = Vec::with_capacity(TARGET_POW_PAIRS);
    let mut ys = Vec::with_capacity(TARGET_POW_PAIRS);

    // 1. IEEE-754-2019 special-value cross product
    let specials = [
        0.0_f64,
        -0.0,
        f64::from_bits(1),
        f64::MIN_POSITIVE,
        0.5,
        1.0,
        -1.0,
        2.0,
        -2.0,
        -3.5,
        f64::MAX,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::from_bits(0x7ff8_0000_0000_0042),
    ];
    let spec_exps = [
        0.0_f64,
        -0.0,
        1.0,
        -1.0,
        2.0,
        -2.0,
        3.0,
        -3.0,
        0.5,
        -0.5,
        1.5,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::from_bits(0x7ff8_0000_0000_0042),
    ];
    for &x in &specials {
        for &y in &spec_exps {
            xs.push(x);
            ys.push(y);
        }
    }

    // 2. Near-1 stress bases (1 +/- 2^-m) with wide exponents
    for m in 1_i32..=52 {
        let d = 2.0_f64.powi(-m);
        for &e in &[-512.0, -3.75, -0.5, 0.25, 1.375, 64.0, 1024.0] {
            xs.push(1.0 + d);
            ys.push(e);
            xs.push(1.0 - d);
            ys.push(e);
        }
    }

    // 3. Bin-edge & LOG2_16 table boundary bases plus subnormal bases and subnormal outputs
    let bin_edges = [
        0x3fe6_a09e_667f_3bcc_u64,
        0x3fe6_a09e_667f_3bcd,
        0x3ff0_8000_0000_0000,
        0x3ff0_7fff_ffff_ffff,
        0x3ff6_a09e_667f_3bcd,
        0x3ff8_0000_0000_0000,
    ];
    for &bits in &bin_edges {
        for off in -4_i64..=4 {
            let x = f64::from_bits(bits.wrapping_add_signed(off));
            for &e in &[-10.25, -1.375, 0.375, 2.75, 19.5] {
                xs.push(x);
                ys.push(e);
            }
        }
    }
    for e in [-1074_i32, -1050, -1023, -1022, -500, -10, 0, 10, 500, 1022] {
        let base = 2.0_f64.powi(e);
        for &y in &[-1.5, -0.5, 0.25, 0.5, 1.0, 1.0001, 2.0] {
            xs.push(base);
            ys.push(y);
            if base.to_bits() < f64::MAX.to_bits() {
                xs.push(f64::from_bits(base.to_bits() + 1));
                ys.push(y);
            }
        }
    }
    // Subnormal output sweep: 2^(-1074..=-1021) via base = 1.5
    for i in 0..512_usize {
        let target_log2 = -1075.0 + 55.0 * (i as f64) / 511.0;
        let base = 1.5_f64;
        xs.push(base);
        ys.push(target_log2 / base.log2());
    }
    let adversarial_count = xs.len();

    // 4. Dense normal + subnormal sweep filling up to TARGET_POW_PAIRS
    let rem = TARGET_POW_PAIRS.saturating_sub(xs.len());
    let mut state = 0x517c_c1b7_2722_0a95_u64;
    for i in 0..rem {
        state ^= state >> 12;
        state ^= state << 25;
        state ^= state >> 27;
        let r1 = state.wrapping_mul(0x2545_f491_4f6c_dd1d);
        state ^= state >> 12;
        state ^= state << 25;
        state ^= state >> 27;
        let r2 = state.wrapping_mul(0x2545_f491_4f6c_dd1d);
        let u1 = ((r1 >> 11) as f64) * (1.0 / (1_u64 << 53) as f64);
        let u2 = ((r2 >> 11) as f64) * (1.0 / (1_u64 << 53) as f64);
        let (x, y) = match i % 4 {
            0 => (2.0_f64.powf(-16.0 + 32.0 * u1), -32.0 + 64.0 * u2),
            1 => (1.0 + (u1 - 0.5) * 1e-6, -500.0 + 1000.0 * u2),
            2 => (2.0_f64.powf(-1070.0 + 60.0 * u1), -0.9 + 1.8 * u2),
            _ => (2.0_f64.powf(-500.0 + 1000.0 * u1), -1.8 + 3.6 * u2),
        };
        xs.push(x);
        ys.push(y);
    }
    (xs, ys, adversarial_count)
}

fn build_pow_f32_inputs() -> (Vec<f32>, Vec<f32>, usize) {
    let mut xs = Vec::with_capacity(TARGET_POW_PAIRS);
    let mut ys = Vec::with_capacity(TARGET_POW_PAIRS);

    let specials = [
        0.0_f32,
        -0.0,
        f32::from_bits(1),
        f32::MIN_POSITIVE,
        0.5,
        1.0,
        -1.0,
        2.0,
        -2.0,
        -3.5,
        f32::MAX,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::from_bits(0x7fc0_0042),
    ];
    let spec_exps = [
        0.0_f32,
        -0.0,
        1.0,
        -1.0,
        2.0,
        -2.0,
        3.0,
        -3.0,
        0.5,
        -0.5,
        1.5,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::from_bits(0x7fc0_0042),
    ];
    for &x in &specials {
        for &y in &spec_exps {
            xs.push(x);
            ys.push(y);
        }
    }

    for m in 1_i32..=23 {
        let d = 2.0_f32.powi(-m);
        for &e in &[-64.0_f32, -3.75, -0.5, 0.25, 1.375, 16.0, 128.0] {
            xs.push(1.0 + d);
            ys.push(e);
            xs.push(1.0 - d);
            ys.push(e);
        }
    }
    for e in [-149_i32, -140, -127, -126, -60, -5, 0, 5, 60, 126] {
        let base = 2.0_f32.powi(e);
        for &y in &[-1.5_f32, -0.5, 0.25, 0.5, 1.0, 1.01, 2.0] {
            xs.push(base);
            ys.push(y);
            if base.to_bits() < f32::MAX.to_bits() {
                xs.push(f32::from_bits(base.to_bits() + 1));
                ys.push(y);
            }
        }
    }
    // Subnormal output sweep: 2^(-150..=-125)
    for i in 0..512_usize {
        let target_log2 = -150.0_f32 + 26.0 * (i as f32) / 511.0;
        let base = 1.5_f32;
        xs.push(base);
        ys.push(target_log2 / base.log2());
    }
    let adversarial_count = xs.len();

    let rem = TARGET_POW_PAIRS.saturating_sub(xs.len());
    let mut state = 0x3c6e_f372_fe94_f82b_u64;
    for i in 0..rem {
        state ^= state >> 12;
        state ^= state << 25;
        state ^= state >> 27;
        let r1 = state.wrapping_mul(0x2545_f491_4f6c_dd1d);
        state ^= state >> 12;
        state ^= state << 25;
        state ^= state >> 27;
        let r2 = state.wrapping_mul(0x2545_f491_4f6c_dd1d);
        let u1 = ((r1 >> 40) as f32) * (1.0 / (1_u32 << 24) as f32);
        let u2 = ((r2 >> 40) as f32) * (1.0 / (1_u32 << 24) as f32);
        let (x, y) = match i % 4 {
            0 => (2.0_f32.powf(-10.0 + 20.0 * u1), -12.0 + 24.0 * u2),
            1 => (1.0 + (u1 - 0.5) * 1e-4, -64.0 + 128.0 * u2),
            2 => (2.0_f32.powf(-148.0 + 28.0 * u1), -0.9 + 1.8 * u2),
            _ => (2.0_f32.powf(-60.0 + 120.0 * u1), -1.8 + 3.6 * u2),
        };
        xs.push(x);
        ys.push(y);
    }
    (xs, ys, adversarial_count)
}

const VML_DECIMAL_PY: &str = r#"
from decimal import Decimal, getcontext
import math
import struct
import sys

getcontext().prec = 110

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
    out = struct.unpack_from(f"<{n}Q", buf, pos)
    pos += 8 * n
    return out

def read_u32_array():
    global pos
    n = read_u64()
    out = struct.unpack_from(f"<{n}I", buf, pos)
    pos += 4 * n
    return out

def bits_to_f64(b):
    return struct.unpack("<d", struct.pack("<Q", b))[0]

def f64_to_bits(x):
    return struct.unpack("<Q", struct.pack("<d", x))[0]

def bits_to_f32(b):
    return struct.unpack("<f", struct.pack("<I", b))[0]

def f32_to_bits(x):
    return struct.unpack("<I", struct.pack("<f", x))[0]

TWO_POW_NEG1074 = Decimal(2) ** (-1074)
F64_MAX_DEC = Decimal.from_float(sys.float_info.max)
F64_OVERFLOW_THRESH = F64_MAX_DEC + (Decimal(2) ** 970)
F64_MIN_NORMAL_DEC = Decimal(2) ** (-1022)
POS_ZERO_BITS = 0
NEG_ZERO_BITS = 1 << 63
POS_INF_BITS = 0x7ff0000000000000
NEG_INF_BITS = 0xfff0000000000000

TWO_POW_NEG149 = Decimal(2) ** (-149)
F32_MAX_DEC = Decimal.from_float(bits_to_f32(0x7f7fffff))
F32_OVERFLOW_THRESH = F32_MAX_DEC + (Decimal(2) ** 103)
F32_MIN_NORMAL_DEC = Decimal(2) ** (-126)
POS_ZERO_32 = 0
NEG_ZERO_32 = 1 << 31
POS_INF_32 = 0x7f800000
NEG_INF_32 = 0xff800000

def dec_ulp(y_dec):
    ay = abs(y_dec)
    if ay < F64_MIN_NORMAL_DEC:
        return TWO_POW_NEG1074
    # Exact binary exponent floor(log2(ay))
    approx = float(ay)
    if math.isinf(approx):
        e = 1023
    else:
        _, e = math.frexp(approx)
        e -= 1
    p = Decimal(2) ** e
    while p * 2 <= ay:
        p *= 2
        e += 1
    while p > ay:
        p /= 2
        e -= 1
    return Decimal(2) ** (e - 52)

def exact_decimal_op(op_name, x):
    dx = Decimal.from_float(x)
    if op_name == "exp":
        if x > 710.5:
            return None  # guaranteed +inf
        if x < -746.0:
            return Decimal(0)
        return dx.exp()
    if op_name == "expm1":
        if x > 710.5:
            return None  # guaranteed +inf
        if x < -50.0:
            # exp(x) < 2^-72, so exp(x) - 1 is within 1e-22 of -1
            return dx.exp() - Decimal(1) if x > -200.0 else Decimal(-1)
        if abs(x) < 1e-12:
            # 110-digit Taylor series avoids 1-1 cancellation down to 2^-1074
            term = dx
            acc = dx
            for k in range(2, 16):
                term = term * dx / Decimal(k)
                acc += term
            return acc
        return dx.exp() - Decimal(1)
    if op_name == "ln":
        return dx.ln()
    if op_name == "log1p":
        if abs(x) < 1e-12:
            term = dx
            acc = dx
            for k in range(2, 16):
                term = -term * dx
                acc += term / Decimal(k)
            return acc
        return (Decimal(1) + dx).ln()
    raise AssertionError(f"unknown op {op_name}")

def math_ref(op_name, x):
    if op_name == "exp":
        if x > 709.782712893384:
            return float("inf")
        if x < -746.0:
            return 0.0
        try:
            return math.exp(x)
        except OverflowError:
            return float("inf")
    if op_name == "expm1":
        if x > 709.782712893384:
            return float("inf")
        try:
            return math.expm1(x)
        except OverflowError:
            return float("inf")
    if op_name == "ln":
        if x == 0.0:
            return float("-inf")
        if x < 0.0:
            return float("nan")
        if math.isinf(x):
            return float("inf")
        return math.log(x)
    if op_name == "log1p":
        if x == -1.0:
            return float("-inf")
        if x < -1.0:
            return float("nan")
        if math.isinf(x):
            return float("inf")
        return math.log1p(x)
    if op_name == "sqrt":
        if x < 0.0:
            return float("nan")
        if x == 0.0:
            return x
        if math.isinf(x):
            return float("inf")
        return math.sqrt(x)
    raise AssertionError(f"unknown op {op_name}")

def check_decimal_ulp(op_name, x, got_b):
    got = bits_to_f64(got_b)
    if math.isnan(x):
        if not math.isnan(got):
            raise AssertionError(f"{op_name}(NaN) -> {got!r}")
        return 0.0
    if op_name in ("ln",) and x < 0.0:
        if not math.isnan(got):
            raise AssertionError(f"{op_name}({x!r}) -> {got!r}")
        return 0.0
    if op_name == "log1p" and x < -1.0:
        if not math.isnan(got):
            raise AssertionError(f"{op_name}({x!r}) -> {got!r}")
        return 0.0
    if op_name == "ln" and x == 0.0:
        if got_b != NEG_INF_BITS:
            raise AssertionError(f"ln(+-0) -> 0x{got_b:016x}")
        return 0.0
    if op_name == "log1p" and x == -1.0:
        if got_b != NEG_INF_BITS:
            raise AssertionError(f"log1p(-1) -> 0x{got_b:016x}")
        return 0.0
    if op_name in ("expm1", "log1p") and x == 0.0:
        want = NEG_ZERO_BITS if math.copysign(1.0, x) < 0.0 else POS_ZERO_BITS
        if got_b != want:
            raise AssertionError(f"{op_name}({x!r}) sign mismatch: 0x{got_b:016x} != 0x{want:016x}")
        return 0.0
    if math.isinf(x):
        if x > 0.0:
            if got_b != POS_INF_BITS:
                raise AssertionError(f"{op_name}(+inf) -> 0x{got_b:016x}")
        else:
            if op_name == "exp":
                if got_b != POS_ZERO_BITS:
                    raise AssertionError(f"exp(-inf) -> 0x{got_b:016x}")
            elif op_name == "expm1":
                if got != -1.0:
                    raise AssertionError(f"expm1(-inf) -> {got!r}")
            else:
                if not math.isnan(got):
                    raise AssertionError(f"{op_name}(-inf) -> {got!r}")
        return 0.0

    y_exact = exact_decimal_op(op_name, x)
    if y_exact is None or y_exact >= F64_OVERFLOW_THRESH:
        if got_b == POS_INF_BITS:
            return 0.0
        if y_exact is not None and math.isfinite(got):
            err = float(abs(Decimal.from_float(got) - y_exact) / (Decimal(2) ** 971))
            if err < 1.0:
                return err
        raise AssertionError(f"{op_name}({x!r}): expected +inf, got {got!r}")

    if y_exact == 0:
        if got != 0.0:
            raise AssertionError(f"{op_name}({x!r}): expected 0.0, got {got!r}")
        return 0.0

    if not math.isfinite(got):
        raise AssertionError(f"{op_name}({x!r}): got non-finite {got!r}, exact={y_exact}")

    err = float(abs(Decimal.from_float(got) - y_exact) / dec_ulp(y_exact))
    if err >= 1.0:
        raise AssertionError(
            f"{op_name}({x!r}): ULP error {err:.6f} >= 1.0 (got={got!r}, exact={y_exact})"
        )
    return err

summary = []
for op_name in ("exp", "expm1", "ln", "log1p", "sqrt"):
    adv_count = read_u64()
    xs_bits = read_u64_array()
    got_bits = read_u64_array()
    n = len(xs_bits)
    if n < 250000 or len(got_bits) != n:
        raise AssertionError(f"{op_name}: expected >= 250000 points, got {n}")
    max_ulp = 0.0
    dec_checked = 0
    for i in range(n):
        xb = xs_bits[i]
        gb = got_bits[i]
        x = bits_to_f64(xb)
        if op_name == "sqrt":
            ref = math_ref("sqrt", x)
            g = bits_to_f64(gb)
            if math.isnan(ref):
                if not math.isnan(g):
                    raise AssertionError(f"sqrt({x!r}) -> {g!r}")
            elif gb != f64_to_bits(ref):
                raise AssertionError(
                    f"sqrt({x!r}) bit mismatch: 0x{gb:016x} != 0x{f64_to_bits(ref):016x}"
                )
            continue

        # Always run exact 110-digit Decimal on every adversarial point,
        # stratified dense sample (every 64th point), and EVERY point where
        # bit pattern differs from CPython math_ref.
        need_dec = (i < adv_count) or ((i & 63) == 0)
        if not need_dec:
            ref = math_ref(op_name, x)
            if math.isnan(ref):
                if not math.isnan(bits_to_f64(gb)):
                    raise AssertionError(f"{op_name}({x!r}) -> {bits_to_f64(gb)!r}")
            elif gb != f64_to_bits(ref):
                need_dec = True
        if need_dec:
            dec_checked += 1
            err = check_decimal_ulp(op_name, x, gb)
            if err > max_ulp:
                max_ulp = err
    summary.append(f"{op_name}:n={n},dec={dec_checked},max_ulp={max_ulp:.4f}")

def dec_ulp_f32(y_dec):
    ay = abs(y_dec)
    if ay < F32_MIN_NORMAL_DEC:
        return TWO_POW_NEG149
    approx = float(ay)
    if math.isinf(approx):
        e = 127
    else:
        _, e = math.frexp(approx)
        e -= 1
    p = Decimal(2) ** e
    while p * 2 <= ay:
        p *= 2
        e += 1
    while p > ay:
        p /= 2
        e -= 1
    return Decimal(2) ** (e - 23)

def classify_int_parity(y):
    ay = abs(y)
    if ay >= float(1 << 53):
        return (True, False)
    if y != math.trunc(y):
        return (False, False)
    return (True, (abs(int(y)) & 1) == 1)

def check_pow_decimal_ulp(is_f32, x, y, got_b):
    got = bits_to_f32(got_b) if is_f32 else bits_to_f64(got_b)
    pzero = POS_ZERO_32 if is_f32 else POS_ZERO_BITS
    nzero = NEG_ZERO_32 if is_f32 else NEG_ZERO_BITS
    pinf = POS_INF_32 if is_f32 else POS_INF_BITS
    ninf = NEG_INF_32 if is_f32 else NEG_INF_BITS
    one_b = f32_to_bits(1.0) if is_f32 else f64_to_bits(1.0)
    tag = "pow_f32" if is_f32 else "pow_f64"

    if y == 0.0:
        if got_b != one_b:
            raise AssertionError(f"{tag}({x!r}, {y!r}) -> {got!r}, expected 1.0")
        return 0.0
    if x == 1.0:
        if got_b != one_b:
            raise AssertionError(f"{tag}(1.0, {y!r}) -> {got!r}, expected 1.0")
        return 0.0
    if math.isnan(x) or math.isnan(y):
        if not math.isnan(got):
            raise AssertionError(f"{tag}({x!r}, {y!r}) -> {got!r}, expected NaN")
        return 0.0
    if y == 1.0:
        want_b = f32_to_bits(x) if is_f32 else f64_to_bits(x)
        if got_b != want_b:
            raise AssertionError(f"{tag}({x!r}, 1.0) bit mismatch: 0x{got_b:x} != 0x{want_b:x}")
        return 0.0
    if math.isinf(y):
        ax = abs(x)
        if ax == 1.0:
            want_b = one_b
        elif (ax > 1.0) == (y > 0.0):
            want_b = pinf
        else:
            want_b = pzero
        if got_b != want_b:
            raise AssertionError(f"{tag}({x!r}, {y!r}) -> 0x{got_b:x} != 0x{want_b:x}")
        return 0.0

    is_int, is_odd = classify_int_parity(y)
    odd_neg = (math.copysign(1.0, x) < 0.0) and is_odd
    if x == 0.0:
        want_b = (nzero if odd_neg else pzero) if y > 0.0 else (ninf if odd_neg else pinf)
        if got_b != want_b:
            raise AssertionError(f"{tag}({x!r}, {y!r}) -> 0x{got_b:x} != 0x{want_b:x}")
        return 0.0
    if math.isinf(x):
        want_b = (ninf if odd_neg else pinf) if y > 0.0 else (nzero if odd_neg else pzero)
        if got_b != want_b:
            raise AssertionError(f"{tag}({x!r}, {y!r}) -> 0x{got_b:x} != 0x{want_b:x}")
        return 0.0
    if x < 0.0 and not is_int:
        if not math.isnan(got):
            raise AssertionError(f"{tag}({x!r}, {y!r}) -> {got!r}, expected NaN")
        return 0.0

    neg_sign = (x < 0.0) and is_odd
    ax = abs(x)
    est = y * math.log2(ax)
    over_est = 131.0 if is_f32 else 1027.0
    under_est = -153.0 if is_f32 else -1078.0
    if est > over_est:
        want_b = ninf if neg_sign else pinf
        if got_b != want_b:
            raise AssertionError(f"{tag}({x!r}, {y!r}): expected inf, got {got!r}")
        return 0.0
    if est < under_est:
        want_b = nzero if neg_sign else pzero
        if got_b != want_b:
            raise AssertionError(f"{tag}({x!r}, {y!r}): expected 0, got {got!r}")
        return 0.0

    y_exact = (Decimal.from_float(y) * Decimal.from_float(ax).ln()).exp()
    if neg_sign:
        y_exact = -y_exact

    ov_thresh = F32_OVERFLOW_THRESH if is_f32 else F64_OVERFLOW_THRESH
    ov_ulp = (Decimal(2) ** 104) if is_f32 else (Decimal(2) ** 971)
    if abs(y_exact) >= ov_thresh:
        want_b = ninf if neg_sign else pinf
        if got_b == want_b:
            return 0.0
        if math.isfinite(got):
            err = float(abs(Decimal.from_float(got) - y_exact) / ov_ulp)
            if err < 1.0:
                return err
        raise AssertionError(f"{tag}({x!r}, {y!r}): expected inf, got {got!r}")

    if not math.isfinite(got):
        raise AssertionError(f"{tag}({x!r}, {y!r}): got non-finite {got!r}, exact={y_exact}")

    ulp = dec_ulp_f32(y_exact) if is_f32 else dec_ulp(y_exact)
    err = float(abs(Decimal.from_float(got) - y_exact) / ulp)
    if err >= 1.0:
        raise AssertionError(
            f"{tag}({x!r}, {y!r}): ULP error {err:.6f} >= 1.0 (got={got!r}, exact={y_exact})"
        )
    return err

for is_f32, label in ((False, "pow_f64"), (True, "pow_f32")):
    adv_count = read_u64()
    xs_b = read_u32_array() if is_f32 else read_u64_array()
    ys_b = read_u32_array() if is_f32 else read_u64_array()
    got_b = read_u32_array() if is_f32 else read_u64_array()
    n = len(xs_b)
    if n < 16384 or len(ys_b) != n or len(got_b) != n:
        raise AssertionError(f"{label}: expected >= 16384 pairs, got {n}")
    max_ulp = 0.0
    dec_checked = 0
    for i in range(n):
        x = bits_to_f32(xs_b[i]) if is_f32 else bits_to_f64(xs_b[i])
        y = bits_to_f32(ys_b[i]) if is_f32 else bits_to_f64(ys_b[i])
        gb = got_b[i]
        need_dec = (i < adv_count) or ((i & 15) == 0)
        if not need_dec:
            if not is_f32:
                try:
                    ref = math.pow(x, y)
                except (ValueError, OverflowError):
                    need_dec = True
                else:
                    if math.isnan(ref):
                        if not math.isnan(bits_to_f64(gb)):
                            raise AssertionError(f"{label}({x!r}, {y!r}) -> {bits_to_f64(gb)!r}")
                    elif gb != f64_to_bits(ref):
                        need_dec = True
            else:
                try:
                    ref64 = math.pow(x, y)
                    ref32 = struct.unpack("<f", struct.pack("<f", ref64))[0]
                except (ValueError, OverflowError):
                    need_dec = True
                else:
                    if math.isnan(ref32):
                        if not math.isnan(bits_to_f32(gb)):
                            raise AssertionError(f"{label}({x!r}, {y!r}) -> {bits_to_f32(gb)!r}")
                    elif gb != f32_to_bits(ref32):
                        need_dec = True
        if need_dec:
            dec_checked += 1
            err = check_pow_decimal_ulp(is_f32, x, y, gb)
            if err > max_ulp:
                max_ulp = err
    summary.append(f"{label}:n={n},dec={dec_checked},max_ulp={max_ulp:.4f}")

if pos != len(buf):
    raise AssertionError(f"trailing bytes in VML oracle stream: {len(buf) - pos}")

print("VML 110-digit Decimal ULP oracle PASS (" + "; ".join(summary) + ")")
"#;

fn eval_and_append(
    payload: &mut Vec<u8>,
    label: &str,
    xs: &[f64],
    adv_count: usize,
    into_fn: fn(&[f64], &mut [f64]) -> linearspan_vml::Result<()>,
    in_place_fn: fn(&mut [f64]),
) -> Result<(), String> {
    let mut dst = vec![0.0_f64; xs.len()];
    into_fn(xs, &mut dst).map_err(|e| format!("{label}_into: {e}"))?;
    let mut ip = xs.to_vec();
    in_place_fn(&mut ip);
    for (i, (&a, &b)) in dst.iter().zip(ip.iter()).enumerate() {
        if a.to_bits() != b.to_bits() && !(a.is_nan() && b.is_nan()) {
            return Err(format!("{label}: into vs in_place bit mismatch at {i}"));
        }
    }
    push_u64(payload, adv_count as u64);
    push_f64_bits(payload, xs);
    push_f64_bits(payload, &dst);
    Ok(())
}

/// Run the dense & adversarial `>= 250,000`-point per-op 110-digit `Decimal` ULP oracle for
/// all 5 `f64` VML operations (`exp`, `expm1`, `ln`, `log1p`, `sqrt`).
pub(super) fn run_vml_scipy_oracles() -> Result<(), String> {
    let mut payload = Vec::new();
    let (exp_xs, exp_adv) = build_exp_inputs();
    let (ln_xs, ln_adv) = build_ln_inputs();
    let (log1p_xs, log1p_adv) = build_log1p_inputs();

    eval_and_append(
        &mut payload,
        "exp_f64",
        &exp_xs,
        exp_adv,
        exp_f64_into,
        exp_f64_in_place,
    )?;
    eval_and_append(
        &mut payload,
        "expm1_f64",
        &exp_xs,
        exp_adv,
        expm1_f64_into,
        expm1_f64_in_place,
    )?;
    eval_and_append(
        &mut payload,
        "ln_f64",
        &ln_xs,
        ln_adv,
        ln_f64_into,
        ln_f64_in_place,
    )?;
    eval_and_append(
        &mut payload,
        "log1p_f64",
        &log1p_xs,
        log1p_adv,
        log1p_f64_into,
        log1p_f64_in_place,
    )?;
    eval_and_append(
        &mut payload,
        "sqrt_f64",
        &ln_xs,
        ln_adv,
        sqrt_f64_into,
        sqrt_f64_in_place,
    )?;

    // pow_f64_{into,in_place} + pow_scalar_f64_{into,in_place} bitwise parity & 110-digit oracle
    let (pow64_x, pow64_y, pow64_adv) = build_pow_f64_inputs();
    let mut pow64_dst = vec![0.0_f64; pow64_x.len()];
    pow_f64_into(&pow64_x, &pow64_y, &mut pow64_dst).map_err(|e| format!("pow_f64_into: {e}"))?;
    let mut pow64_ip = pow64_x.clone();
    pow_f64_in_place(&mut pow64_ip, &pow64_y).map_err(|e| format!("pow_f64_in_place: {e}"))?;
    for (i, (&a, &b)) in pow64_dst.iter().zip(pow64_ip.iter()).enumerate() {
        if a.to_bits() != b.to_bits() && !(a.is_nan() && b.is_nan()) {
            return Err(format!("pow_f64: into vs in_place bit mismatch at {i}"));
        }
    }
    let sample_x64 = &pow64_x[..pow64_adv.min(512)];
    let mut sc64_dst = vec![0.0_f64; sample_x64.len()];
    let mut sc64_ref = vec![0.0_f64; sample_x64.len()];
    for &s_exp in &[
        0.0_f64,
        1.0,
        2.0,
        -0.5,
        1.375,
        -3.5,
        f64::INFINITY,
        f64::NAN,
    ] {
        let s_vec = vec![s_exp; sample_x64.len()];
        pow_scalar_f64_into(sample_x64, s_exp, &mut sc64_dst)
            .map_err(|e| format!("pow_scalar_f64_into: {e}"))?;
        let mut sc64_ip = sample_x64.to_vec();
        pow_scalar_f64_in_place(&mut sc64_ip, s_exp);
        pow_f64_into(sample_x64, &s_vec, &mut sc64_ref)
            .map_err(|e| format!("pow_f64_into scalar ref: {e}"))?;
        for i in 0..sample_x64.len() {
            let (a, b, c) = (sc64_dst[i], sc64_ip[i], sc64_ref[i]);
            let eq = |u: f64, v: f64| u.to_bits() == v.to_bits() || (u.is_nan() && v.is_nan());
            if !eq(a, b) || !eq(a, c) {
                return Err(format!(
                    "pow_scalar_f64({s_exp:?}) bitwise mismatch at {i}: into={a:?}, ip={b:?}, vec={c:?}"
                ));
            }
        }
    }
    push_u64(&mut payload, pow64_adv as u64);
    push_f64_bits(&mut payload, &pow64_x);
    push_f64_bits(&mut payload, &pow64_y);
    push_f64_bits(&mut payload, &pow64_dst);

    // pow_f32_{into,in_place} + pow_scalar_f32_{into,in_place} bitwise parity & 110-digit oracle
    let (pow32_x, pow32_y, pow32_adv) = build_pow_f32_inputs();
    let mut pow32_dst = vec![0.0_f32; pow32_x.len()];
    pow_f32_into(&pow32_x, &pow32_y, &mut pow32_dst).map_err(|e| format!("pow_f32_into: {e}"))?;
    let mut pow32_ip = pow32_x.clone();
    pow_f32_in_place(&mut pow32_ip, &pow32_y).map_err(|e| format!("pow_f32_in_place: {e}"))?;
    for (i, (&a, &b)) in pow32_dst.iter().zip(pow32_ip.iter()).enumerate() {
        if a.to_bits() != b.to_bits() && !(a.is_nan() && b.is_nan()) {
            return Err(format!("pow_f32: into vs in_place bit mismatch at {i}"));
        }
    }
    let sample_x32 = &pow32_x[..pow32_adv.min(512)];
    let mut sc32_dst = vec![0.0_f32; sample_x32.len()];
    let mut sc32_ref = vec![0.0_f32; sample_x32.len()];
    for &s_exp in &[
        0.0_f32,
        1.0,
        2.0,
        -0.5,
        1.375,
        -3.5,
        f32::INFINITY,
        f32::NAN,
    ] {
        let s_vec = vec![s_exp; sample_x32.len()];
        pow_scalar_f32_into(sample_x32, s_exp, &mut sc32_dst)
            .map_err(|e| format!("pow_scalar_f32_into: {e}"))?;
        let mut sc32_ip = sample_x32.to_vec();
        pow_scalar_f32_in_place(&mut sc32_ip, s_exp);
        pow_f32_into(sample_x32, &s_vec, &mut sc32_ref)
            .map_err(|e| format!("pow_f32_into scalar ref: {e}"))?;
        for i in 0..sample_x32.len() {
            let (a, b, c) = (sc32_dst[i], sc32_ip[i], sc32_ref[i]);
            let eq = |u: f32, v: f32| u.to_bits() == v.to_bits() || (u.is_nan() && v.is_nan());
            if !eq(a, b) || !eq(a, c) {
                return Err(format!(
                    "pow_scalar_f32({s_exp:?}) bitwise mismatch at {i}: into={a:?}, ip={b:?}, vec={c:?}"
                ));
            }
        }
    }
    push_u64(&mut payload, pow32_adv as u64);
    push_f32_bits(&mut payload, &pow32_x);
    push_f32_bits(&mut payload, &pow32_y);
    push_f32_bits(&mut payload, &pow32_dst);

    super::run_python_oracle(VML_DECIMAL_PY, &payload, "VML 110-digit Decimal ULP oracle")
}
