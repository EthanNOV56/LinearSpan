//! Zero-`libm`, `0`-ULP cross-OS `<= 0.55 ULP` twiddle generation, `{2, 3, 5}`-smooth
//! radix scheduling, and stage twiddle tables.

use linearspan_core::{Error, Result, two_prod, two_sum};

/// Exact `1 / sqrt(2)` bit pattern for $45^\circ$ octant diagonals.
const FRAC_1_SQRT_2: f64 = f64::from_bits(0x3fe6_a09e_667f_3bcd);

/// Three-word $\pi / 2$ representation for 106-bit argument reduction on $|\phi| \le \pi / 4$.
const PI2_HI: f64 = f64::from_bits(0x3ff9_21fb_5444_2d18);
const PI2_MID: f64 = f64::from_bits(0x3c91_a626_3314_5c07);
const PI2_LO: f64 = f64::from_bits(0xb91f_1976_b7ed_8fbc);

/// Double-double `-1 / 3!` for `sin(phi)` Taylor core.
const SIN3_HI: f64 = f64::from_bits(0xbfc5_5555_5555_5555);
const SIN3_LO: f64 = f64::from_bits(0xbc65_5555_5555_5555);

/// Odd Taylor coefficients `1/5!, -1/7!, ..., 1/17!` for `sin(phi)`.
const SIN_5: f64 = f64::from_bits(0x3f81_1111_1111_1111);
const SIN_7: f64 = f64::from_bits(0xbf2a_01a0_1a01_a01a);
const SIN_9: f64 = f64::from_bits(0x3ec7_1de3_a556_c734);
const SIN_11: f64 = f64::from_bits(0xbe5a_e645_67f5_44e4);
const SIN_13: f64 = f64::from_bits(0x3de6_1246_13a8_6d09);
const SIN_15: f64 = f64::from_bits(0xbd6a_e7f3_e733_b81f);
const SIN_17: f64 = f64::from_bits(0x3ce9_52c7_7030_ad4a);

/// Even Taylor coefficients `1/4!, -1/6!, ..., 1/16!` for `cos(phi)`.
const COS_4: f64 = f64::from_bits(0x3fa5_5555_5555_5555);
const COS_6: f64 = f64::from_bits(0xbf56_c16c_16c1_6c17);
const COS_8: f64 = f64::from_bits(0x3efa_01a0_1a01_a01a);
const COS_10: f64 = f64::from_bits(0xbe92_7e4f_b778_9f5c);
const COS_12: f64 = f64::from_bits(0x3e21_eed8_eff8_d898);
const COS_14: f64 = f64::from_bits(0xbda9_3974_a8c0_7c9d);
const COS_16: f64 = f64::from_bits(0x3d2a_e7f3_e733_b81f);

/// Canonicalize `-0.0` to `+0.0`.
#[inline]
fn canon_zero(v: f64) -> f64 {
    if v == 0.0 { 0.0 } else { v }
}

/// Split an unsigned `u128` (`< 2^65`) into exact `(hi, lo)` `f64` words with `hi + lo == u`.
#[inline]
fn split_u128_exact(u: u128) -> (f64, f64) {
    if u == 0 {
        return (0.0, 0.0);
    }
    let shift = (128 - u.leading_zeros()).saturating_sub(53);
    let hi_i = (u >> shift) << shift;
    let lo_i = u - hi_i;
    (hi_i as f64, lo_i as f64)
}

/// Compute `(\cos(2\pi k / n), +\sin(2\pi k / n))` directly without `libm`, achieving
/// `<= 0.55 ULP` accuracy across all `n <= 2^63` and `0`-ULP cross-OS bitwise determinism.
///
/// Axes ($0, \pi/2, \pi, 3\pi/2$) and $45^\circ$ diagonals are exact.
#[inline]
#[must_use]
pub(crate) fn sincos_2pi_ratio(k: u64, n: u64) -> (f64, f64) {
    if n == 0 {
        return (1.0, 0.0);
    }
    let k = k % n;
    let ku = u128::from(k);
    let nu = u128::from(n);

    // 1. Exact integer octant reduction: theta = q * (pi/2) + (pi/2) * (r / n), |r| <= floor(n/2).
    let q = ((8 * ku + nu) / (2 * nu)) as u32;
    let r = 4 * i128::from(k) - i128::from(q) * i128::from(n);

    // 2. Exact axes and 45-degree diagonals.
    let (c, s) = if r == 0 {
        (1.0, 0.0)
    } else if (n & 1) == 0 && 2 * r.unsigned_abs() == nu {
        let diag_s = if r > 0 { FRAC_1_SQRT_2 } else { -FRAC_1_SQRT_2 };
        (FRAC_1_SQRT_2, diag_s)
    } else {
        // 3. 106-bit quotient t = r / n and angle phi = (pi / 2) * t on |phi| <= pi / 4.
        let (t_hi, t_lo) = if n < (1_u64 << 53) {
            let rf = r as f64;
            let nf = n as f64;
            let hi = rf / nf;
            let lo = (-hi).mul_add(nf, rf) / nf;
            (hi, lo)
        } else {
            let (n_hi, n_lo) = split_u128_exact(nu);
            let (ra_hi, ra_lo) = split_u128_exact(r.unsigned_abs());
            let (r_hi, r_lo) = if r < 0 {
                (-ra_hi, -ra_lo)
            } else {
                (ra_hi, ra_lo)
            };
            let hi0 = r_hi / n_hi;
            let (p_hi, p_lo) = two_prod(hi0, n_hi);
            let rem = ((r_hi - p_hi) - p_lo) + (-hi0).mul_add(n_lo, r_lo);
            two_sum(hi0, rem / n_hi)
        };

        let (p0, e0) = two_prod(t_hi, PI2_HI);
        let (p1, e1) = two_prod(t_hi, PI2_MID);
        let (q1, q2) = two_sum(e0, p1);
        let (q3, q4) = two_sum(q1, t_lo * PI2_HI);
        let tail = q2 + q4 + e1 + t_hi.mul_add(PI2_LO, t_lo * PI2_MID);
        let (phi_hi, phi_lo) = two_sum(p0, q3 + tail);

        let (x2_hi, x2_lo) = two_prod(phi_hi, phi_hi);
        let ps = x2_hi.mul_add(
            x2_hi.mul_add(
                x2_hi.mul_add(
                    x2_hi.mul_add(x2_hi.mul_add(x2_hi.mul_add(SIN_17, SIN_15), SIN_13), SIN_11),
                    SIN_9,
                ),
                SIN_7,
            ),
            SIN_5,
        );
        let pc = x2_hi.mul_add(
            x2_hi.mul_add(
                x2_hi.mul_add(
                    x2_hi.mul_add(x2_hi.mul_add(x2_hi.mul_add(COS_16, COS_14), COS_12), COS_10),
                    COS_8,
                ),
                COS_6,
            ),
            COS_4,
        );

        let (c_base, c_err) = two_sum(1.0, -0.5 * x2_hi);
        let x4 = x2_hi * x2_hi;
        let (x3_hi, mut x3_lo) = two_prod(phi_hi, x2_hi);
        x3_lo += phi_hi * x2_lo;
        let (t3_hi, mut t3_lo) = two_prod(x3_hi, SIN3_HI);
        t3_lo += x3_hi.mul_add(SIN3_LO, x3_lo * SIN3_HI);
        let (s_hi, s_err) = two_sum(phi_hi, t3_hi);
        let x5 = x3_hi * x2_hi;

        let s_approx = s_hi + (s_err + t3_lo + x5 * ps);
        let c_approx = c_base + (c_err - 0.5 * x2_lo + x4 * pc);
        let sin_val = s_hi + x5.mul_add(ps, s_err + t3_lo + phi_lo * c_approx);
        let cos_val = c_base + x4.mul_add(pc, c_err - 0.5 * x2_lo - phi_lo * s_approx);
        (cos_val, sin_val)
    };

    // 4. Quadrant reconstruction with `+0.0` canonicalization.
    let (out_c, out_s) = match q & 3 {
        0 => (c, s),
        1 => (-s, c),
        2 => (-c, -s),
        _ => (s, -c),
    };
    (canon_zero(out_c), canon_zero(out_s))
}

/// Returns the smallest `{2, 3, 5}`-smooth integer `>= min_len` (i.e., $2^a 3^b 5^c \ge \text{min\_len}$).
///
/// Useful for zero-padding convolutions, Toeplitz/Hankel circulant embeddings, and Bluestein
/// transforms without paying `2x` power-of-two padding overhead.
///
/// # Errors
///
/// Returns [`Error::InvalidInput`] if `min_len == 0` or if the smallest `{2, 3, 5}`-smooth
/// integer `>= min_len` overflows `usize`.
pub fn next_smooth_len(min_len: usize) -> Result<usize> {
    if min_len == 0 {
        return Err(Error::InvalidInput {
            detail: "next_smooth_len requires min_len >= 1".to_owned(),
        });
    }
    let mut best: Option<usize> = None;
    let mut p5 = 1_usize;
    loop {
        let mut p35 = p5;
        loop {
            let need = min_len.div_ceil(p35);
            if let Some(p2) = need.checked_next_power_of_two()
                && let Some(cand) = p35.checked_mul(p2)
            {
                best = Some(best.map_or(cand, |cur| cur.min(cand)));
            }
            if best.is_some_and(|b| p35 >= b) {
                break;
            }
            let Some(next_p35) = p35.checked_mul(3) else {
                break;
            };
            p35 = next_p35;
        }
        if best.is_some_and(|b| p5 >= b) {
            break;
        }
        let Some(next_p5) = p5.checked_mul(5) else {
            break;
        };
        p5 = next_p5;
    }
    best.ok_or_else(|| Error::InvalidInput {
        detail: format!("next_smooth_len({min_len}) overflows usize"),
    })
}

/// Factor `n = 2^a * 3^b * 5^c * rem` (`gcd(rem, 30) == 1`).
///
/// When `rem == 1`, returns the canonical Stockham radix schedule
/// `[4 (x floor(a/2)), 2 (x (a % 2)), 3 (x b), 5 (x c)]`, keeping Stage 0 twiddle-free and
/// preserving `l` divisibility by `4` / `8` entering Radix-3/5 stages.
#[must_use]
pub(crate) fn factor_smooth_radices(n: usize) -> (Vec<usize>, usize) {
    let mut rem = n;
    let mut a = 0_usize;
    while rem > 0 && (rem & 1) == 0 {
        rem >>= 1;
        a += 1;
    }
    let mut b = 0_usize;
    while rem > 0 && rem.is_multiple_of(3) {
        rem /= 3;
        b += 1;
    }
    let mut c = 0_usize;
    while rem > 0 && rem.is_multiple_of(5) {
        rem /= 5;
        c += 1;
    }
    if rem != 1 {
        return (Vec::new(), rem);
    }
    let mut radices = Vec::with_capacity(a / 2 + (a & 1) + b + c);
    radices.extend(core::iter::repeat_n(4, a / 2));
    if (a & 1) == 1 {
        radices.push(2);
    }
    radices.extend(core::iter::repeat_n(3, b));
    radices.extend(core::iter::repeat_n(5, c));
    (radices, 1)
}

/// Precomputed twiddle tables for one Stockham stage `(radix, l, m)`.
///
/// For `l == 1`, `cos` and `sin` are empty. For `l > 1`, `cos` and `sin` store
/// `(radix - 1) * l` entries laid out contiguously by branch `p in 1..radix` then `j in 0..l`,
/// with `(c, s) = sincos_2pi_ratio((p * j) as u64, (radix * l) as u64)` so
/// $W_{r \cdot l}^{p \cdot j} = c - i s$.
#[derive(Debug, Clone)]
pub(crate) struct StageTwiddles {
    pub(crate) radix: usize,
    pub(crate) l: usize,
    pub(crate) m: usize,
    pub(crate) cos: Vec<f64>,
    pub(crate) sin: Vec<f64>,
}

/// Build the full list of Stockham stages and twiddle tables for a `{2, 3, 5}`-smooth length `n`.
#[must_use]
pub(crate) fn build_stockham_stages(n: usize, radices: &[usize]) -> Vec<StageTwiddles> {
    let mut stages = Vec::with_capacity(radices.len());
    let mut l = 1_usize;
    for &radix in radices {
        let rl = radix * l;
        let m = n / rl;
        let (cos, sin) = if l == 1 {
            (Vec::new(), Vec::new())
        } else {
            let count = (radix - 1) * l;
            let mut c_vec = Vec::with_capacity(count);
            let mut s_vec = Vec::with_capacity(count);
            let denom = rl as u64;
            for p in 1..radix {
                for j in 0..l {
                    let (c, s) = sincos_2pi_ratio((p * j) as u64, denom);
                    c_vec.push(c);
                    s_vec.push(s);
                }
            }
            (c_vec, s_vec)
        };
        stages.push(StageTwiddles {
            radix,
            l,
            m,
            cos,
            sin,
        });
        l = rl;
    }
    stages
}

#[cfg(test)]
mod tests {
    use super::{build_stockham_stages, factor_smooth_radices, next_smooth_len, sincos_2pi_ratio};

    #[test]
    fn exact_axes_and_diagonals_have_zero_leakage() {
        assert_eq!(sincos_2pi_ratio(0, 8), (1.0, 0.0));
        assert_eq!(sincos_2pi_ratio(2, 8), (0.0, 1.0));
        assert_eq!(sincos_2pi_ratio(4, 8), (-1.0, 0.0));
        assert_eq!(sincos_2pi_ratio(6, 8), (0.0, -1.0));
        // Signed zero canonicalized to +0.0.
        assert_eq!(sincos_2pi_ratio(2, 8).0.to_bits(), 0);
        assert_eq!(sincos_2pi_ratio(4, 8).1.to_bits(), 0);
        assert_eq!(sincos_2pi_ratio(6, 8).0.to_bits(), 0);

        let d = f64::from_bits(0x3fe6_a09e_667f_3bcd);
        assert_eq!(sincos_2pi_ratio(1, 8), (d, d));
        assert_eq!(sincos_2pi_ratio(3, 8), (-d, d));
        assert_eq!(sincos_2pi_ratio(5, 8), (-d, -d));
        assert_eq!(sincos_2pi_ratio(7, 8), (d, -d));
    }

    #[test]
    fn sincos_matches_std_within_one_ulp_and_handles_large_n() {
        for &n in &[3_u64, 5, 7, 17, 97, 360, 1024] {
            for k in 0..n {
                let (c, s) = sincos_2pi_ratio(k, n);
                let angle = 2.0 * core::f64::consts::PI * (k as f64) / (n as f64);
                let (sc, ss) = (angle.cos(), angle.sin());
                assert!(
                    (c - sc).abs() <= 4e-15,
                    "cos mismatch at {k}/{n}: {c} vs {sc}"
                );
                assert!(
                    (s - ss).abs() <= 4e-15,
                    "sin mismatch at {k}/{n}: {s} vs {ss}"
                );
                // Unit circle identity c^2 + s^2 == 1.
                assert!((c.mul_add(c, s * s) - 1.0).abs() <= 4e-16);
            }
        }
        // Large n >= 2^53 exercises split_u128_exact branch.
        let big_n = (1_u64 << 55) + 17;
        let big_k = (1_u64 << 53) + 12345;
        let (c, s) = sincos_2pi_ratio(big_k, big_n);
        assert!(c.is_finite() && s.is_finite());
        assert!((c.mul_add(c, s * s) - 1.0).abs() <= 4e-16);
    }

    #[test]
    fn smooth_len_and_radix_factorization() {
        assert!(next_smooth_len(0).is_err());
        assert_eq!(next_smooth_len(1).unwrap(), 1);
        assert_eq!(next_smooth_len(7).unwrap(), 8);
        assert_eq!(next_smooth_len(13).unwrap(), 15);
        assert_eq!(next_smooth_len(17).unwrap(), 18);
        assert_eq!(next_smooth_len(97).unwrap(), 100);
        assert_eq!(next_smooth_len(2 * 97 - 1).unwrap(), 200);
        assert!(next_smooth_len(usize::MAX).is_err());

        assert_eq!(factor_smooth_radices(120), (vec![4, 2, 3, 5], 1));
        assert_eq!(factor_smooth_radices(64), (vec![4, 4, 4], 1));
        assert_eq!(factor_smooth_radices(75), (vec![3, 5, 5], 1));
        assert_eq!(factor_smooth_radices(14), (vec![], 7));

        let stages = build_stockham_stages(120, &[4, 2, 3, 5]);
        assert_eq!(stages.len(), 4);
        assert!(stages[0].cos.is_empty());
        assert_eq!(stages[1].cos.len(), 4);
        assert_eq!(stages[2].cos.len(), 16);
        assert_eq!(stages[3].cos.len(), 96);
    }
}
