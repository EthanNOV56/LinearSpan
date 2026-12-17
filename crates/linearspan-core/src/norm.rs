//! Overflow- and underflow-safe Euclidean norm and exact power-of-two scale extraction.

const fn pow2_f64(exp: i32) -> f64 {
    f64::from_bits(((1023 + exp) as u64) << 52)
}

/// Extract the exact power-of-two scale $2^{\lfloor \log_2 |v| \rfloor}$ for any finite
/// nonzero `f64`, supporting both IEEE-754 normals and subnormals with zero mantissa rounding.
///
/// Returns `1.0` if `v == 0.0` or `!v.is_finite()`.
#[inline]
#[must_use]
pub fn exact_pow2_scale(v: f64) -> f64 {
    let a = v.abs();
    if !a.is_finite() || a == 0.0 {
        return 1.0;
    }
    if a >= f64::MIN_POSITIVE {
        f64::from_bits(a.to_bits() & 0x7ff0_0000_0000_0000)
    } else {
        let bits = a.to_bits();
        let highest_bit = 63 - bits.leading_zeros();
        f64::from_bits(1_u64 << highest_bit)
    }
}

/// Returns the Euclidean length ($\ell_2$ norm) of a real vector.
///
/// Uses exact power-of-two scaling and Neumaier compensated accumulation of squares to
/// prevent intermediate overflow and underflow across the full finite `f64` range
/// (including subnormals down to `f64::from_bits(1)` and norms near `f64::MAX`).
///
/// - An empty slice has length `0.0`.
/// - Any `NaN` component yields `f64::NAN`.
/// - Otherwise, any infinite component yields `f64::INFINITY`.
#[must_use]
pub fn l2_norm(values: &[f64]) -> f64 {
    const HI_THRESH: f64 = pow2_f64(450);
    const LO_THRESH: f64 = pow2_f64(-450);
    const SCALE_DOWN: f64 = pow2_f64(-600);
    const SCALE_UP: f64 = pow2_f64(600);

    let mut max_abs = 0.0_f64;
    for &v in values {
        if v.is_nan() {
            return f64::NAN;
        }
        let a = v.abs();
        if a > max_abs {
            max_abs = a;
        }
    }
    if max_abs == 0.0 || max_abs.is_infinite() {
        return max_abs;
    }

    let (scale, unscale, check_large_boundary) = if max_abs >= HI_THRESH {
        (SCALE_DOWN, SCALE_UP, true)
    } else if max_abs <= LO_THRESH {
        (SCALE_UP, SCALE_DOWN, false)
    } else {
        (1.0, 1.0, false)
    };

    let mut sum = 0.0_f64;
    let mut comp = 0.0_f64;
    if scale == 1.0 {
        for &v in values {
            let sq = v * v;
            let t = sum + sq;
            if sum >= sq {
                comp += (sum - t) + sq;
            } else {
                comp += (sq - t) + sum;
            }
            sum = t;
        }
    } else {
        for &v in values {
            let s = v * scale;
            let sq = s * s;
            let t = sum + sq;
            if sum >= sq {
                comp += (sum - t) + sq;
            } else {
                comp += (sq - t) + sum;
            }
            sum = t;
        }
    }

    let res = (sum + comp).sqrt() * unscale;
    if check_large_boundary && (!res.is_finite() || res >= f64::MAX * (1.0 - 1e-12)) {
        // Defer to `f64::hypot` fold only in the ultra-rare boundary band near `f64::MAX`
        // so representable norms never spuriously overflow while genuine overflows stay `+inf`.
        let mut h = 0.0_f64;
        for &v in values {
            h = h.hypot(v);
        }
        return h;
    }
    res
}

#[cfg(test)]
mod tests {
    use super::{exact_pow2_scale, l2_norm};

    #[test]
    fn exact_pow2_scale_normals_and_subnormals() {
        assert_eq!(exact_pow2_scale(0.0), 1.0);
        assert_eq!(exact_pow2_scale(f64::NAN), 1.0);
        assert_eq!(exact_pow2_scale(f64::INFINITY), 1.0);
        assert_eq!(exact_pow2_scale(3.75), 2.0);
        assert_eq!(exact_pow2_scale(-0.75), 0.5);
        let min_sub = f64::from_bits(1);
        assert_eq!(exact_pow2_scale(min_sub), min_sub);
        assert_eq!(exact_pow2_scale(f64::from_bits(3)), f64::from_bits(2));
    }

    #[test]
    fn l2_norm_finite_vectors() {
        assert_eq!(l2_norm(&[]), 0.0);
        assert_eq!(l2_norm(&[-0.0, 0.0]), 0.0);
        assert_eq!(l2_norm(&[-7.0]), 7.0);
        assert_eq!(l2_norm(&[3.0, 4.0, -12.0]), 13.0);
    }

    #[test]
    fn l2_norm_extreme_scales_and_subnormals() {
        for scale in [1e-200, 1e200] {
            let norm = l2_norm(&[3.0 * scale, -4.0 * scale]);
            assert!((norm / (5.0 * scale) - 1.0).abs() <= 4.0 * f64::EPSILON);
        }
        let min_sub = f64::from_bits(1);
        assert_eq!(l2_norm(&[min_sub, min_sub]), min_sub);
        assert_eq!(l2_norm(&[min_sub, min_sub, min_sub]), f64::from_bits(2));
        #[cfg(not(miri))]
        {
            let bx = 1.447_252_578_929_594e308_f64;
            let by = 1.066_377_315_921_873_6e308_f64;
            assert_eq!(l2_norm(&[bx, by]), f64::MAX);
        }
        assert!(l2_norm(&[1.5e308, 1.5e308]).is_infinite());
    }

    #[test]
    fn l2_norm_non_finite_components() {
        assert_eq!(l2_norm(&[1.0, f64::NEG_INFINITY]), f64::INFINITY);
        assert!(l2_norm(&[f64::NAN, f64::INFINITY]).is_nan());
        assert!(l2_norm(&[f64::INFINITY, f64::NAN]).is_nan());
    }
}
