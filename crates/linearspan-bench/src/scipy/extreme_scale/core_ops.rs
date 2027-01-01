//! Dual-polarity extreme-scale (`<= 1e-154` and `>= 1e+154`, plus subnormal / `f64::MAX`
//! boundaries) numerical oracle suite covering all 41 remaining `linearspan-core` APIs.

#![forbid(unsafe_code)]

use linearspan::core::exact::{
    scaled_quadruple_sum, scaled_triple_sum, sum_scaled_triple_products, sum_triple_products,
    sum_triple_products_gradual,
};
use linearspan::core::norm::{pow2_exponent, scale_by_pow2_exp};
use linearspan::{
    Error, ExactAccumulator, L2NormAccumulator, Mat, MatRef, NeumaierSum, dd_add_with_err,
    exact_pow2_scale, inf_norm, l1_norm, l2_diff_norm, l2_norm, linf_diff_norm, mat_max_abs,
    max_asymmetry, neumaier_sum, quick_two_sum, two_prod, two_prod_fma, two_prod_in_range, two_sqr,
    two_sqr_fma, two_sum, weighted_l2_norm,
};

fn err_s(e: Error) -> String {
    e.to_string()
}

fn check_rel_err(label: &str, got: f64, want: f64, rel_tol: f64) -> Result<(), String> {
    if !got.is_finite() {
        return Err(format!("{label}: non-finite result {got}"));
    }
    let scale = want.abs();
    let diff = (got - want).abs();
    if scale == 0.0 {
        if diff > rel_tol {
            return Err(format!("{label}: got {got:e}, expected 0 (diff={diff:e})"));
        }
    } else if diff > rel_tol * scale {
        return Err(format!(
            "{label}: got {got:e}, want {want:e}, rel_err={:e} > {rel_tol:e}",
            diff / scale
        ));
    }
    Ok(())
}

/// Verify all 11 `ExactAccumulator` methods under catastrophic cancellation across
/// `[-1e200, 1e-200, +1e200]`, subnormals, staging-path slices (`len > 32`), and
/// exact `u128` division of sums whose numerator overflows `f64::MAX`.
fn check_exact_accumulator() -> Result<(), String> {
    let cancel_3 = [1e200_f64, 1e-200_f64, -1e200_f64];
    let mut acc = ExactAccumulator::new();
    acc.add(cancel_3[0]);
    acc.try_add(cancel_3[1]).map_err(err_s)?;
    acc.add(cancel_3[2]);

    let fin = acc.finalize();
    if fin.to_bits() != 1e-200_f64.to_bits() {
        return Err(format!(
            "ExactAccumulator::finalize cancellation mismatch: got {fin:e}"
        ));
    }
    let fin_chk = acc
        .finalize_checked()
        .ok_or_else(|| "ExactAccumulator::finalize_checked returned None".to_owned())?;
    if fin_chk.to_bits() != 1e-200_f64.to_bits() {
        return Err(format!(
            "ExactAccumulator::finalize_checked mismatch: got {fin_chk:e}"
        ));
    }
    let fin_try = acc.try_finalize().map_err(err_s)?;
    if fin_try.to_bits() != 1e-200_f64.to_bits() {
        return Err(format!(
            "ExactAccumulator::try_finalize mismatch: got {fin_try:e}"
        ));
    }

    // Exercise both short (<= 32) and staged (> 32) atomic `add_slice` plus `add_slice_sticky`.
    let mut long_cancel = Vec::with_capacity(37);
    for _ in 0..18 {
        long_cancel.push(f64::MAX);
    }
    let min_sub = f64::from_bits(1);
    long_cancel.push(min_sub);
    for _ in 0..18 {
        long_cancel.push(-f64::MAX);
    }

    let mut acc_slice = ExactAccumulator::new();
    acc_slice.add_slice(&cancel_3).map_err(err_s)?;
    if acc_slice.try_finalize().map_err(err_s)?.to_bits() != 1e-200_f64.to_bits() {
        return Err("ExactAccumulator::add_slice short cancellation failed".into());
    }
    acc_slice.reset();
    acc_slice.add_slice(&long_cancel).map_err(err_s)?;
    if acc_slice.try_finalize().map_err(err_s)?.to_bits() != min_sub.to_bits() {
        return Err("ExactAccumulator::add_slice staged cancellation failed".into());
    }

    let mut acc_sticky = ExactAccumulator::new();
    acc_sticky.add_slice_sticky(&cancel_3);
    if acc_sticky.finalize().to_bits() != 1e-200_f64.to_bits() {
        return Err("ExactAccumulator::add_slice_sticky cancellation failed".into());
    }

    // Dual-polarity weighted accumulation & exact single-rounded division by u128.
    for scale in [f64::MIN_POSITIVE, 1e-200_f64, 1e200_f64] {
        let mut acc_w = ExactAccumulator::new();
        acc_w.try_add_weighted_u64(scale, 7).map_err(err_s)?;
        acc_w.add_weighted_u64(-scale, 3);
        let sum_plain = acc_w.finalize();
        let sum_chk = acc_w
            .finalize_checked()
            .ok_or_else(|| format!("ExactAccumulator::finalize_checked None at {scale:e}"))?;
        let sum4 = acc_w.try_finalize().map_err(err_s)?;
        let want4 = (4.0 * scale).to_bits();
        if sum_plain.to_bits() != want4 || sum_chk.to_bits() != want4 || sum4.to_bits() != want4 {
            return Err(format!(
                "ExactAccumulator weighted sum mismatch at {scale:e}: got {sum4:e}"
            ));
        }
        let q_plain = acc_w.finalize_div_u128(4);
        let q_try = acc_w.try_finalize_div_u128(4).map_err(err_s)?;
        if q_plain.to_bits() != scale.to_bits() || q_try.to_bits() != scale.to_bits() {
            return Err(format!(
                "ExactAccumulator div_u128 mismatch at {scale:e}: plain={q_plain:e} try={q_try:e}"
            ));
        }
    }

    // Numerator strictly overflows f64::MAX, yet exact quotient `(8 * f64::MAX) / 8 == f64::MAX`.
    let mut acc_ov = ExactAccumulator::new();
    acc_ov.try_add_weighted_u64(f64::MAX, 8).map_err(err_s)?;
    if !acc_ov.finalize().is_infinite()
        || acc_ov.finalize_checked().is_some()
        || !matches!(
            acc_ov.try_finalize(),
            Err(Error::NumericalInstability { .. })
        )
    {
        return Err("ExactAccumulator failed to flag 8 * f64::MAX overflow".into());
    }
    let mean_ov = acc_ov.try_finalize_div_u128(8).map_err(err_s)?;
    if mean_ov.to_bits() != f64::MAX.to_bits() {
        return Err(format!(
            "ExactAccumulator::try_finalize_div_u128 overflow mean mismatch: got {mean_ov:e}"
        ));
    }

    // Subnormal halving via exact u128 division.
    let mut acc_sub = ExactAccumulator::new();
    acc_sub.add_weighted_u64(f64::MIN_POSITIVE, 2);
    let sub_half = acc_sub.finalize_div_u128(4);
    if sub_half.to_bits() != (0.5 * f64::MIN_POSITIVE).to_bits() {
        return Err(format!(
            "ExactAccumulator subnormal finalize_div_u128 mismatch: got {sub_half:e}"
        ));
    }
    Ok(())
}

/// Verify `L2NormAccumulator` (4 methods), `NeumaierSum` (2 methods), and `neumaier_sum`.
fn check_l2_and_neumaier() -> Result<(), String> {
    let min_sub = f64::from_bits(1);
    let mut sub_a = L2NormAccumulator::new();
    sub_a.add(3.0 * min_sub);
    let mut sub_b = L2NormAccumulator::new();
    sub_b.add_slice(&[-4.0 * min_sub, 0.0]);
    sub_a.merge(sub_b);
    let sub_got = sub_a.finish();
    if sub_got.to_bits() != (5.0 * min_sub).to_bits() {
        return Err(format!(
            "L2NormAccumulator subnormal Pythagorean mismatch: got {sub_got:e}"
        ));
    }

    for scale in [f64::MIN_POSITIVE, 1e-200_f64, 1e200_f64, 1e307_f64] {
        let mut a1 = L2NormAccumulator::new();
        a1.add(3.0 * scale);
        let mut a2 = L2NormAccumulator::new();
        a2.add_slice(&[-4.0 * scale, 0.0]);
        a1.merge(a2);
        let got = a1.finish();
        let ref_nrm = l2_norm(&[3.0 * scale, -4.0 * scale]);
        check_rel_err(
            "L2NormAccumulator vs exact",
            got,
            5.0 * scale,
            4.0 * f64::EPSILON,
        )?;
        check_rel_err(
            "L2NormAccumulator vs l2_norm",
            got,
            ref_nrm,
            2.0 * f64::EPSILON,
        )?;
    }

    // Cross-scale merge (400 orders of magnitude apart) preserves dominant scale cleanly.
    let mut m_lo = L2NormAccumulator::new();
    m_lo.add(1e-200_f64);
    let mut m_hi = L2NormAccumulator::new();
    m_hi.add(1e200_f64);
    m_lo.merge(m_hi);
    check_rel_err(
        "L2NormAccumulator cross-scale merge",
        m_lo.finish(),
        1e200_f64,
        2.0 * f64::EPSILON,
    )?;

    // `NeumaierSum` fast pass at both extreme polarities + exact replay on cancellation.
    for scale in [f64::MIN_POSITIVE, 1e-200_f64, 1e200_f64] {
        let vals = [scale, 2.0 * scale, 3.0 * scale, 4.0 * scale];
        let mut ns = NeumaierSum::new();
        for &v in &vals {
            ns.add(v).map_err(err_s)?;
        }
        let fast = ns.finish().ok_or_else(|| {
            format!("NeumaierSum::finish unexpectedly requested replay at {scale:e}")
        })?;
        let slice_got = neumaier_sum(&vals).map_err(err_s)?;
        check_rel_err(
            "NeumaierSum::finish",
            fast,
            10.0 * scale,
            4.0 * f64::EPSILON,
        )?;
        check_rel_err("neumaier_sum", slice_got, 10.0 * scale, 4.0 * f64::EPSILON)?;
    }

    let cancel = [1e200_f64, 1e-200_f64, -1e200_f64];
    let mut ns_cancel = NeumaierSum::new();
    for &v in &cancel {
        ns_cancel.add(v).map_err(err_s)?;
    }
    if ns_cancel.finish().is_some() {
        return Err("NeumaierSum::finish failed to request exact replay on cancellation".into());
    }
    let exact_cancel = neumaier_sum(&cancel).map_err(err_s)?;
    if exact_cancel.to_bits() != 1e-200_f64.to_bits() {
        return Err(format!(
            "neumaier_sum catastrophic cancellation mismatch: got {exact_cancel:e}"
        ));
    }
    let ov_cancel = [f64::MAX, f64::MAX, -f64::MAX, -f64::MAX, 1e-200_f64];
    let ov_res = neumaier_sum(&ov_cancel).map_err(err_s)?;
    if ov_res.to_bits() != 1e-200_f64.to_bits() {
        return Err(format!(
            "neumaier_sum overflow-cancellation mismatch: got {ov_res:e}"
        ));
    }
    Ok(())
}

/// Verify error-free transformations (`two_sum`, `quick_two_sum`, `dd_add_with_err`,
/// `two_prod`, `two_prod_fma`, `two_prod_in_range`, `two_sqr`, `two_sqr_fma`).
fn check_eft_primitives() -> Result<(), String> {
    // 1. two_sum, quick_two_sum, and dd_add_with_err at 1e-200 and 1e+200.
    for scale in [1e-200_f64, 1e200_f64] {
        let a = scale;
        let b = scale * (2.0_f64.powi(-40) + 2.0_f64.powi(-60));
        let (s_hi, s_lo) = two_sum(a, b);
        let (q_hi, q_lo) = quick_two_sum(a, b);
        if s_hi.to_bits() != q_hi.to_bits() || s_lo.to_bits() != q_lo.to_bits() {
            return Err(format!("quick_two_sum != two_sum at scale {scale:e}"));
        }
        if s_lo == 0.0 || !s_hi.is_finite() || !s_lo.is_finite() {
            return Err(format!("two_sum lost rounding residual at scale {scale:e}"));
        }
        // Verify exact algebraic identity `s_hi + s_lo - a - b == 0` via ExactAccumulator.
        let mut exact = ExactAccumulator::new();
        exact.add_slice(&[s_hi, s_lo, -a, -b]).map_err(err_s)?;
        if exact.try_finalize().map_err(err_s)? != 0.0 {
            return Err(format!("two_sum exact residual nonzero at scale {scale:e}"));
        }

        let ((d_hi, d_lo), step_err) = dd_add_with_err(s_hi, s_lo, -a, 0.0).map_err(err_s)?;
        if !step_err.is_finite() {
            return Err(format!("dd_add_with_err non-finite err at scale {scale:e}"));
        }
        check_rel_err("dd_add_with_err", d_hi + d_lo, b, 2.0 * f64::EPSILON)?;
    }

    // Boundary checks for dd_add_with_err near f64::MAX:
    // (a) 0.5 * MAX + 0.5 * MAX == (MAX, 0.0) exact;
    // (b) 0.75 * MAX + 0.25 * MAX matches ExactAccumulator with zero residual.
    let ((m_hi, m_lo), m_err) =
        dd_add_with_err(0.5 * f64::MAX, 0.0, 0.5 * f64::MAX, 0.0).map_err(err_s)?;
    if !m_err.is_finite() || m_hi.to_bits() != f64::MAX.to_bits() || m_lo != 0.0 {
        return Err("dd_add_with_err failed at 0.5*MAX + 0.5*MAX".into());
    }
    let (a_max, b_max) = (0.75 * f64::MAX, 0.25 * f64::MAX);
    let ((m2_hi, m2_lo), m2_err) = dd_add_with_err(a_max, 0.0, b_max, 0.0).map_err(err_s)?;
    let mut acc_max = ExactAccumulator::new();
    acc_max
        .add_slice(&[m2_hi, m2_lo, -a_max, -b_max])
        .map_err(err_s)?;
    if !m2_err.is_finite() || acc_max.try_finalize().map_err(err_s)? != 0.0 {
        return Err("dd_add_with_err exact residual failed near f64::MAX".into());
    }

    // 2. two_prod and two_prod_fma across extreme operands (1e-200 * 1e200 and 1e+-100^2).
    let f1 = 1.0 + 2.0_f64.powi(-28);
    let f2 = 1.0 + 2.0_f64.powi(-29);
    let prod_pairs = [
        (f1 * 1e-200_f64, f2 * 1e200_f64),
        (f1 * 1e200_f64, f2 * 1e-200_f64),
        (f1 * 1e-100_f64, f2 * 1e-100_f64),
        (f1 * 1e100_f64, f2 * 1e100_f64),
    ];
    for (a, b) in prod_pairs {
        let (p_hi, p_lo) = two_prod(a, b);
        let (f_hi, f_lo) = two_prod_fma(a, b);
        if p_hi.to_bits() != f_hi.to_bits() || p_lo.to_bits() != f_lo.to_bits() {
            return Err(format!("two_prod != two_prod_fma for ({a:e}, {b:e})"));
        }
        if !p_hi.is_finite() || !p_lo.is_finite() || p_lo == 0.0 {
            return Err(format!(
                "two_prod failed to produce finite nonzero residual for ({a:e}, {b:e})"
            ));
        }
        let exact_diff = sum_triple_products([[a, b, 1.0], [-p_hi, 1.0, 1.0], [-p_lo, 1.0, 1.0]])
            .map_err(err_s)?;
        if exact_diff != 0.0 {
            return Err(format!(
                "two_prod exact residual {exact_diff:e} != 0 for ({a:e}, {b:e})"
            ));
        }
    }

    // 3. two_prod_in_range at its documented extreme boundary |a|, |b| in [2^-480, 2^480],
    //    yielding products at ~2^-960 (< 1e-280) and ~2^960 (> 1e+280).
    let lo_bound = 2.0_f64.powi(-480);
    let hi_bound = 2.0_f64.powi(480);
    for (a, b, mag_lo, mag_hi) in [
        (f1 * lo_bound, f2 * lo_bound, 1e-290_f64, 1e-280_f64),
        (f1 * hi_bound, f2 * hi_bound, 1e280_f64, 1e290_f64),
        (f1 * lo_bound, f2 * hi_bound, 0.5_f64, 2.0_f64),
    ] {
        let (r_hi, r_lo) = two_prod_in_range(a, b);
        let (f_hi, f_lo) = two_prod_fma(a, b);
        if r_hi.to_bits() != f_hi.to_bits() || r_lo.to_bits() != f_lo.to_bits() {
            return Err(format!(
                "two_prod_in_range != two_prod_fma for ({a:e}, {b:e})"
            ));
        }
        if !r_hi.is_finite()
            || !r_lo.is_finite()
            || r_lo == 0.0
            || r_hi.abs() < mag_lo
            || r_hi.abs() > mag_hi
        {
            return Err(format!(
                "two_prod_in_range result out of expected range for ({a:e}, {b:e}): ({r_hi:e}, {r_lo:e})"
            ));
        }
    }

    // 4. two_sqr and two_sqr_fma at extreme square-representable scales (1e-154, 1e-145, 1e154).
    //    At 1e154: (f1 * 1e154)^2 ~ 1e308 < f64::MAX, exercising `two_prod_extreme_cold` on
    //    non-FMA builds while remaining finite with exact nonzero residual `lo`.
    //    At 1e-154: (f1 * 1e-154)^2 ~ 1e-308 (subnormal `hi`, exact `0`-ULP parity with FMA).
    for (a, expect_nz_lo) in [
        (f1 * 1e-154_f64, false),
        (f1 * 1e-145_f64, true),
        (f1 * 1e154_f64, true),
    ] {
        let (sq_hi, sq_lo) = two_sqr(a);
        let (sqf_hi, sqf_lo) = two_sqr_fma(a);
        if sq_hi.to_bits() != sqf_hi.to_bits() || sq_lo.to_bits() != sqf_lo.to_bits() {
            return Err(format!("two_sqr != two_sqr_fma at {a:e}"));
        }
        if !sq_hi.is_finite() || !sq_lo.is_finite() {
            return Err(format!("two_sqr non-finite at {a:e}"));
        }
        if expect_nz_lo {
            if sq_lo == 0.0 {
                return Err(format!("two_sqr lost nonzero residual at {a:e}"));
            }
            let exact_diff =
                sum_triple_products([[a, a, 1.0], [-sq_hi, 1.0, 1.0], [-sq_lo, 1.0, 1.0]])
                    .map_err(err_s)?;
            if exact_diff != 0.0 {
                return Err(format!("two_sqr exact identity failed at {a:e}"));
            }
        }
    }
    Ok(())
}

/// Verify power-of-two exponent/scaling primitives (`pow2_exponent`, `scale_by_pow2_exp`,
/// `exact_pow2_scale`) and all 7 vector/matrix norm/asymmetry functions across dual-polarity
/// extreme scales (`f64::MIN_POSITIVE`, `1e-200`, `1e200`, `1e306`, `f64::MAX`).
fn check_pow2_and_norms() -> Result<(), String> {
    // 1. pow2_exponent, scale_by_pow2_exp, exact_pow2_scale over full [-1074, 1023] span.
    let min_sub = f64::from_bits(1);
    if pow2_exponent(min_sub) != -1074
        || pow2_exponent(f64::MIN_POSITIVE) != -1022
        || pow2_exponent(f64::MAX) != 1023
    {
        return Err("pow2_exponent boundary values failed".into());
    }
    if scale_by_pow2_exp(min_sub, 1074).to_bits() != 1.0_f64.to_bits()
        || scale_by_pow2_exp(1.0, -1074).to_bits() != min_sub.to_bits()
        || exact_pow2_scale(min_sub).to_bits() != min_sub.to_bits()
    {
        return Err("scale_by_pow2_exp / exact_pow2_scale subnormal round-trip failed".into());
    }
    for exp in [-1022_i32, -664, 664, 1023] {
        let v = scale_by_pow2_exp(1.5, exp);
        if pow2_exponent(v) != exp {
            return Err(format!("pow2_exponent(1.5 * 2^{exp}) mismatch"));
        }
        let p2 = exact_pow2_scale(v);
        if p2.to_bits() != scale_by_pow2_exp(1.0, exp).to_bits() {
            return Err(format!("exact_pow2_scale(1.5 * 2^{exp}) mismatch"));
        }
        if scale_by_pow2_exp(v, -exp).to_bits() != 1.5_f64.to_bits() {
            return Err(format!("scale_by_pow2_exp round-trip failed at exp={exp}"));
        }
    }

    // 2. pow2 scaling, inf_norm, l1_norm, l2_diff_norm, linf_diff_norm, weighted_l2_norm,
    //    mat_max_abs, and max_asymmetry across dual-polarity extreme scales.
    for scale in [f64::MIN_POSITIVE, 1e-200_f64, 1e200_f64, 1e306_f64] {
        let e_s = pow2_exponent(scale);
        let p2_s = exact_pow2_scale(scale);
        if p2_s.to_bits() != scale_by_pow2_exp(1.0, e_s).to_bits()
            || scale_by_pow2_exp(scale_by_pow2_exp(scale, -e_s), e_s).to_bits() != scale.to_bits()
        {
            return Err(format!("pow2 scaling round-trip failed at {scale:e}"));
        }

        let v = [-3.0 * scale, 5.0 * scale, -2.0 * scale];
        let inf = inf_norm(&v);
        if inf.to_bits() != (5.0 * scale).to_bits() {
            return Err(format!("inf_norm mismatch at {scale:e}: got {inf:e}"));
        }
        let l1 = l1_norm(&v);
        check_rel_err("l1_norm", l1, 10.0 * scale, 4.0 * f64::EPSILON)?;

        let a = [4.0 * scale, -scale];
        let b = [scale, 3.0 * scale];
        let l2d = l2_diff_norm(&a, &b).map_err(err_s)?;
        let lid = linf_diff_norm(&a, &b).map_err(err_s)?;
        check_rel_err("l2_diff_norm", l2d, 5.0 * scale, 4.0 * f64::EPSILON)?;
        check_rel_err("linf_diff_norm", lid, 4.0 * scale, 4.0 * f64::EPSILON)?;

        let wl2 = weighted_l2_norm(&[3.0 * scale, 4.0 * scale], &[1.0, 1.0]).map_err(err_s)?;
        check_rel_err("weighted_l2_norm", wl2, 5.0 * scale, 4.0 * f64::EPSILON)?;

        let mut sym = Mat::from_col_major_slice(
            &[
                scale,
                2.0 * scale,
                -3.0 * scale,
                2.0 * scale,
                -7.0 * scale,
                scale,
                -3.0 * scale,
                scale,
                4.0 * scale,
            ],
            3,
            3,
        )
        .map_err(err_s)?;
        let mmax = mat_max_abs(sym.as_ref()).map_err(err_s)?;
        if mmax.to_bits() != (7.0 * scale).to_bits() {
            return Err(format!("mat_max_abs mismatch at {scale:e}: got {mmax:e}"));
        }
        let asym0 = max_asymmetry(sym.as_ref()).map_err(err_s)?;
        if asym0 != 0.0 {
            return Err(format!(
                "max_asymmetry nonzero on symmetric matrix at {scale:e}: {asym0:e}"
            ));
        }
        sym[(0, 1)] = 4.0 * scale;
        let asym2 = max_asymmetry(sym.as_ref()).map_err(err_s)?;
        check_rel_err("max_asymmetry", asym2, 2.0 * scale, 4.0 * f64::EPSILON)?;
    }

    // Cross-extreme weights & values in weighted_l2_norm: w = 1e+-200, x = 1e-+200.
    let w_cross_hi =
        weighted_l2_norm(&[3e200_f64, 4e200_f64], &[1e-200_f64, 1e-200_f64]).map_err(err_s)?;
    check_rel_err(
        "weighted_l2_norm cross hi*lo",
        w_cross_hi,
        5e100_f64,
        4.0 * f64::EPSILON,
    )?;
    let w_cross_lo =
        weighted_l2_norm(&[3e-200_f64, 4e-200_f64], &[1e200_f64, 1e200_f64]).map_err(err_s)?;
    check_rel_err(
        "weighted_l2_norm cross lo*hi",
        w_cross_lo,
        5e-100_f64,
        4.0 * f64::EPSILON,
    )?;

    // Near-MAX difference norm without intermediate squaring overflow.
    let d_max = l2_diff_norm(&[0.45e308_f64, 0.6e308_f64], &[-0.45e308_f64, -0.6e308_f64])
        .map_err(err_s)?;
    check_rel_err(
        "l2_diff_norm near MAX",
        d_max,
        1.5e308_f64,
        4.0 * f64::EPSILON,
    )?;

    // Confirm mat_max_abs and max_asymmetry handle exact f64::MAX cleanly.
    let max_mat =
        MatRef::from_row_major_slice(&[0.0, f64::MAX, f64::MAX, 0.0], 2, 2).map_err(err_s)?;
    if mat_max_abs(max_mat).map_err(err_s)?.to_bits() != f64::MAX.to_bits()
        || max_asymmetry(max_mat).map_err(err_s)? != 0.0
    {
        return Err("mat_max_abs / max_asymmetry failed at f64::MAX".into());
    }
    Ok(())
}

/// Verify exact multi-factor product sums (`sum_triple_products`, `sum_triple_products_gradual`,
/// `sum_scaled_triple_products`, `scaled_triple_sum`, `scaled_quadruple_sum`).
fn check_exact_product_sums() -> Result<(), String> {
    // 1. Exact cancellation across 400+ orders of magnitude.
    let t_cancel = [
        [1e200_f64, 1e200_f64, 1e200_f64],
        [1e-200_f64, 1.0, 1.0],
        [-1e200_f64, 1e200_f64, 1e200_f64],
    ];
    let stp = sum_triple_products(t_cancel).map_err(err_s)?;
    let stpg = sum_triple_products_gradual(t_cancel).map_err(err_s)?;
    if stp.to_bits() != 1e-200_f64.to_bits() || stpg.to_bits() != 1e-200_f64.to_bits() {
        return Err(format!(
            "sum_triple_products cancellation mismatch: strict={stp:e} gradual={stpg:e}"
        ));
    }

    // Extreme MAX^3 cancellation leaving MIN_POSITIVE.
    let max_cancel = [
        [f64::MAX, f64::MAX, f64::MAX],
        [f64::MIN_POSITIVE, 1.0, 1.0],
        [-f64::MAX, f64::MAX, f64::MAX],
    ];
    if sum_triple_products(max_cancel).map_err(err_s)?.to_bits() != f64::MIN_POSITIVE.to_bits() {
        return Err("sum_triple_products f64::MAX^3 cancellation failed".into());
    }

    // Gradual underflow contract: strict rejects 1e-400 while gradual rounds to +0.0.
    let underflow_term = [[1e-200_f64, 1e-200_f64, 1.0]];
    if !matches!(
        sum_triple_products(underflow_term),
        Err(Error::NumericalInstability { .. })
    ) {
        return Err("sum_triple_products failed to reject nonzero underflow".into());
    }
    if sum_triple_products_gradual(underflow_term)
        .map_err(err_s)?
        .to_bits()
        != 0.0_f64.to_bits()
    {
        return Err("sum_triple_products_gradual did not round 1e-400 to +0.0".into());
    }

    // 2. sum_scaled_triple_products with extreme shifts & cancellation.
    let shifted_cancel = [
        ([1e200_f64, 1e200_f64, 1e200_f64], 500_i32),
        ([1e-200_f64, 1.0, 1.0], 0_i32),
        ([-1e200_f64, 1e200_f64, 1e200_f64], 500_i32),
    ];
    let sstp_c = sum_scaled_triple_products(shifted_cancel).map_err(err_s)?;
    if sstp_c.to_bits() != 1e-200_f64.to_bits() {
        return Err(format!(
            "sum_scaled_triple_products cancellation mismatch: got {sstp_c:e}"
        ));
    }
    let p_lo = 2.0_f64.powi(-664);
    let p_hi = 2.0_f64.powi(664);
    let sstp_up = sum_scaled_triple_products([([p_lo, p_lo, 1.0], 1328)]).map_err(err_s)?;
    let sstp_dn = sum_scaled_triple_products([([p_hi, p_hi, 1.0], -1328)]).map_err(err_s)?;
    if sstp_up.to_bits() != 1.0_f64.to_bits() || sstp_dn.to_bits() != 1.0_f64.to_bits() {
        return Err(format!(
            "sum_scaled_triple_products exact power shift mismatch: up={sstp_up:e} dn={sstp_dn:e}"
        ));
    }

    // 3. scaled_triple_sum and scaled_quadruple_sum beyond binary64 exponent limits.
    let (m_t_hi, e_t_hi) = scaled_triple_sum([[p_hi, p_hi, p_hi]]).map_err(err_s)?;
    let (m_t_lo, e_t_lo) = scaled_triple_sum([[p_lo, p_lo, p_lo]]).map_err(err_s)?;
    let (m_t_can, e_t_can) = scaled_triple_sum(max_cancel).map_err(err_s)?;
    if m_t_hi != 1.0
        || e_t_hi != 1992
        || m_t_lo != 1.0
        || e_t_lo != -1992
        || m_t_can != 1.0
        || e_t_can != -1022
    {
        return Err(format!(
            "scaled_triple_sum mismatch: hi=({m_t_hi},{e_t_hi}) lo=({m_t_lo},{e_t_lo}) can=({m_t_can},{e_t_can})"
        ));
    }

    let (m_q_hi, e_q_hi) = scaled_quadruple_sum([[p_hi, p_hi, p_hi, p_hi]]).map_err(err_s)?;
    let (m_q_lo, e_q_lo) = scaled_quadruple_sum([[p_lo, p_lo, p_lo, p_lo]]).map_err(err_s)?;
    let quad_cancel = [
        [f64::MAX, f64::MAX, f64::MAX, f64::MAX],
        [f64::MIN_POSITIVE, 1.0, 1.0, 1.0],
        [-f64::MAX, f64::MAX, f64::MAX, f64::MAX],
    ];
    let (m_q_can, e_q_can) = scaled_quadruple_sum(quad_cancel).map_err(err_s)?;
    if m_q_hi != 1.0
        || e_q_hi != 2656
        || m_q_lo != 1.0
        || e_q_lo != -2656
        || m_q_can != 1.0
        || e_q_can != -1022
    {
        return Err(format!(
            "scaled_quadruple_sum mismatch: hi=({m_q_hi},{e_q_hi}) lo=({m_q_lo},{e_q_lo}) can=({m_q_can},{e_q_can})"
        ));
    }
    Ok(())
}

/// Run dual-polarity extreme-scale numerical oracles for all 41 `linearspan-core` APIs.
pub(super) fn check_core_extreme_scale() -> Result<(), String> {
    check_exact_accumulator()?;
    check_l2_and_neumaier()?;
    check_eft_primitives()?;
    check_pow2_and_norms()?;
    check_exact_product_sums()?;
    Ok(())
}
