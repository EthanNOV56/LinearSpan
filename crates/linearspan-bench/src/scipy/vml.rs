//! Dense and adversarial 110-digit `decimal` / `math` ULP oracle for `linearspan-vml` (`f64`).
//!
//! Evaluates `>= 250,000` points per function across uniform binade sweeps, subnormal output
//! neighborhoods (`[-745.13322, -708.3964]`), threshold neighbors (`EXP_MAX/MIN ± 16 ULP`,
//! `EXPM1_SAT ± 16 ULP`), $k \ln 2 \pm \{0, 2^{-53}, \frac{\ln 2}{2}\}$, $1 \pm 2^{-m}$,
//! $\pm 2^{-m}$, and $2^{53} \pm 16$, asserting strictly **`max_ulp < 1.0`** (`sqrt == 0.0`).

use linearspan_vml::{
    exp_f64_in_place, exp_f64_into, expm1_f64_in_place, expm1_f64_into, ln_f64_in_place,
    ln_f64_into, log1p_f64_in_place, log1p_f64_into, sqrt_f64_in_place, sqrt_f64_into,
};

const TARGET_POINTS_PER_OP: usize = 262_144;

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

def bits_to_f64(b):
    return struct.unpack("<d", struct.pack("<Q", b))[0]

def f64_to_bits(x):
    return struct.unpack("<Q", struct.pack("<d", x))[0]

TWO_POW_NEG1074 = Decimal(2) ** (-1074)
F64_MAX_DEC = Decimal.from_float(sys.float_info.max)
F64_OVERFLOW_THRESH = F64_MAX_DEC + (Decimal(2) ** 970)
F64_MIN_NORMAL_DEC = Decimal(2) ** (-1022)
POS_ZERO_BITS = 0
NEG_ZERO_BITS = 1 << 63
POS_INF_BITS = 0x7ff0000000000000
NEG_INF_BITS = 0xfff0000000000000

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

    super::run_python_oracle(VML_DECIMAL_PY, &payload, "VML 110-digit Decimal ULP oracle")
}
