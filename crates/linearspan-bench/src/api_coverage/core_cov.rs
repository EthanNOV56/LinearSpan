//! Oracle and benchmark coverage for all `linearspan-core` numerical primitives.

use std::hint::black_box;

use linearspan::core::exact::{
    scaled_quadruple_sum, scaled_triple_sum, sum_scaled_triple_products, sum_triple_products,
    sum_triple_products_gradual,
};
use linearspan::core::norm::{pow2_exponent, scale_by_pow2_exp};
use linearspan::core::{validate_finite_mat, validate_finite_slice, validate_finite_slice_f32};
use linearspan::{
    Error, ExactAccumulator, L2NormAccumulator, Mat, MatRef, NeumaierSum, dd_add_with_err,
    exact_pow2_scale, frobenius_norm, inf_norm, l1_norm, l2_diff_norm, l2_norm, linf_diff_norm,
    mat_max_abs, max_asymmetry, neumaier_sum, quick_two_sum, two_prod, two_prod_fma,
    two_prod_in_range, two_sqr, two_sqr_fma, two_sum, weighted_l2_norm,
};

use crate::bench::Baseline;
use crate::data::{gen_col, gen_dense, ls_to_faer};
use crate::timing::pair;

use super::{CovRunner, DENSE_TOL, check_tol, rel_scalar};

fn run_eft_and_accumulators(runner: &mut CovRunner) -> Result<(), String> {
    // 1. two_sum, quick_two_sum, two_prod, two_prod_fma, two_sqr, dd_add_with_err:
    //    exact algebraic identities and 0-ULP FMA parity.
    let (a, b) = (1.0e16_f64, 1.375_f64);
    let (s_hi, s_lo) = two_sum(a, b);
    let (qs_hi, qs_lo) = quick_two_sum(a, b);
    let x_tp = 1.0 + 2.0_f64.powi(-26);
    let y_tp = 1.0 + 2.0_f64.powi(-27);
    let (p_hi, p_lo) = two_prod(x_tp, y_tp);
    let (pf_hi, pf_lo) = two_prod_fma(x_tp, y_tp);
    let (pir_hi, pir_lo) = two_prod_in_range(x_tp, y_tp);
    let (sq_hi, sq_lo) = two_sqr(x_tp);
    let (sqf_hi, sqf_lo) = two_sqr_fma(x_tp);
    let (sq_ref_hi, sq_ref_lo) = two_prod_fma(x_tp, x_tp);
    let ((dd_hi, dd_lo), dd_err) =
        dd_add_with_err(s_hi, s_lo, p_hi, p_lo).map_err(|e| format!("dd_add_with_err: {e}"))?;
    let exact_p_lo = 2.0_f64.powi(-53);
    let rm_vec = Mat::try_from_elem_row_major_vec(3, 2, -0.0_f64).map_err(|e| e.to_string())?;
    let rm_copy1 = rm_vec.as_ref().to_owned_row_major_vec();
    let rm_copy2 = rm_vec
        .as_ref()
        .try_to_owned_row_major_vec()
        .map_err(|e| e.to_string())?;
    let rm_vec_ok = rm_copy1 == rm_vec
        && rm_copy2 == rm_vec
        && rm_copy1[(2, 1)].to_bits() == (-0.0_f64).to_bits();
    let eft_bits_ok = qs_hi.to_bits() == s_hi.to_bits()
        && qs_lo.to_bits() == s_lo.to_bits()
        && pf_hi.to_bits() == p_hi.to_bits()
        && pf_lo.to_bits() == p_lo.to_bits()
        && pir_hi.to_bits() == pf_hi.to_bits()
        && pir_lo.to_bits() == pf_lo.to_bits()
        && sq_hi.to_bits() == sq_ref_hi.to_bits()
        && sq_lo.to_bits() == sq_ref_lo.to_bits()
        && sqf_hi.to_bits() == sq_ref_hi.to_bits()
        && sqf_lo.to_bits() == sq_ref_lo.to_bits()
        && rm_vec_ok;
    let err_eft = ((s_hi - a) + s_lo - b)
        .abs()
        .max((p_lo - exact_p_lo).abs())
        .max(
            if eft_bits_ok && dd_hi.is_finite() && dd_lo.is_finite() && dd_err.is_finite() {
                0.0
            } else {
                f64::INFINITY
            },
        );
    check_tol("core EFT", err_eft, 1e-15)?;

    // 2. ExactAccumulator (incl. sticky batch, weighted u64, exact u128 RNE div) & NeumaierSum.
    let cancel = [
        2.0_f64.powi(60),
        1.25,
        -2.0_f64.powi(60),
        2.0_f64.powi(40),
        -2.0_f64.powi(40),
        0.75,
    ];
    let mut acc = ExactAccumulator::new();
    acc.add(cancel[0]);
    acc.try_add(cancel[1]).map_err(|e| e.to_string())?;
    acc.add_slice(&cancel[2..]).map_err(|e| e.to_string())?;
    let exact_fin = acc.finalize();
    let exact_chk = acc
        .finalize_checked()
        .ok_or("ExactAccumulator::finalize_checked returned None")?;
    let exact_try = acc.try_finalize().map_err(|e| e.to_string())?;

    let mut acc_sticky = ExactAccumulator::new();
    acc_sticky.add_slice_sticky(&cancel);
    let sticky_fin = acc_sticky.try_finalize().map_err(|e| e.to_string())?;

    let mut acc_w = ExactAccumulator::new();
    acc_w
        .try_add_weighted_u64(2.0_f64.powi(60), 7)
        .map_err(|e| e.to_string())?;
    acc_w.add_weighted_u64(-2.0_f64.powi(60), 7);
    acc_w
        .try_add_weighted_u64(1.0, (1_u64 << 53) + 1)
        .map_err(|e| e.to_string())?;
    // (2^53 + 1) / 2 = 2^52 + 0.5 -> exact midpoint tie-to-even rounds to 2^52.
    let tie_expected = (1_u64 << 52) as f64;
    let div_raw = acc_w.finalize_div_u128(2);
    let div_try = acc_w.try_finalize_div_u128(2).map_err(|e| e.to_string())?;
    let exact_w_bits_ok = sticky_fin.to_bits() == 2.0_f64.to_bits()
        && div_raw.to_bits() == tie_expected.to_bits()
        && div_try.to_bits() == tie_expected.to_bits();

    let err_acc = rel_scalar(exact_fin, 2.0)
        .max(rel_scalar(exact_chk, 2.0))
        .max(rel_scalar(exact_try, 2.0))
        .max(if exact_w_bits_ok { 0.0 } else { f64::INFINITY });

    let moderate = [1.25_f64, 0.5, 0.125, 0.125];
    let mut ns = NeumaierSum::new();
    for &v in &moderate {
        ns.add(v).map_err(|e| e.to_string())?;
    }
    let ns_fin = ns.finish().ok_or("NeumaierSum::finish returned None")?;
    let ns_slice = neumaier_sum(&cancel).map_err(|e| e.to_string())?;
    let err_ns = rel_scalar(ns_fin, 2.0).max(rel_scalar(ns_slice, 2.0));

    // 3. Exact triple & quadruple product sums.
    let triples = [
        [2.0_f64.powi(30), 2.0_f64.powi(30), 1.0],
        [-2.0_f64.powi(30), 2.0_f64.powi(30), 1.0],
        [1.5, 2.0, 0.5],
    ];
    let stp = sum_triple_products(triples).map_err(|e| e.to_string())?;
    let stp_grad = sum_triple_products_gradual(triples).map_err(|e| e.to_string())?;
    let stp_grad_u =
        sum_triple_products_gradual([[1e-200, 1e-200, 1.0]]).map_err(|e| e.to_string())?;
    let scaled_triples = [
        ([2.0_f64.powi(30), 2.0_f64.powi(30), 1.0], 0),
        ([-2.0_f64.powi(30), 2.0_f64.powi(30), 1.0], 0),
        ([1.5, 2.0, 0.5], 2),
    ];
    let sstp = sum_scaled_triple_products(scaled_triples).map_err(|e| e.to_string())?;
    let (st_val, st_exp) = scaled_triple_sum(triples).map_err(|e| e.to_string())?;
    let st_rec = scale_by_pow2_exp(st_val, st_exp);
    let quads = [
        [2.0_f64.powi(20), 2.0_f64.powi(20), 2.0_f64.powi(20), 1.0],
        [-2.0_f64.powi(20), 2.0_f64.powi(20), 2.0_f64.powi(20), 1.0],
        [1.5, 2.0, 0.5, 4.0],
    ];
    let (sq_val, sq_exp) = scaled_quadruple_sum(quads).map_err(|e| e.to_string())?;
    let sq_rec = scale_by_pow2_exp(sq_val, sq_exp);
    let err_multi = rel_scalar(stp, 1.5)
        .max(rel_scalar(stp_grad, 1.5))
        .max(stp_grad_u.abs())
        .max(rel_scalar(sstp, 6.0))
        .max(rel_scalar(st_rec, 1.5))
        .max(rel_scalar(sq_rec, 6.0));

    let max_err = err_eft.max(err_acc).max(err_ns).max(err_multi);
    runner.record_oracle(
        "Core EFT, ExactAccumulator & multi-prod",
        format!("eft={err_eft:.2e}, acc={err_acc:.2e}, ns={err_ns:.2e}, multi={err_multi:.2e}"),
        max_err,
        1e-14,
        true,
    );

    if runner.bench_enabled() {
        let v = gen_col(2048, 7001);
        let vs = v.as_slice();
        let (t_ls, t_ref) = pair(
            1,
            6,
            64,
            || {
                let (s, e) = two_sum(black_box(a), black_box(b));
                let (qs, qe) = quick_two_sum(black_box(a), black_box(b));
                let (p, pe) = two_prod(black_box(1.125), black_box(2.375));
                let (pf, pfe) = two_prod_fma(black_box(1.125), black_box(2.375));
                let (pir, pire) = two_prod_in_range(black_box(1.125), black_box(2.375));
                let (sq, sqe) = two_sqr(black_box(1.125));
                let (sqf, sqfe) = two_sqr_fma(black_box(1.125));
                let dd = dd_add_with_err(s, e, p, pe).map_err(|er| er.to_string())?;
                black_box((qs, qe, pf, pfe, pir, pire, sq, sqe, sqf, sqfe, dd));
                Ok(())
            },
            || {
                let s = black_box(a) + black_box(b);
                let p = black_box(1.125_f64).mul_add(black_box(2.375_f64), s);
                black_box(p);
                Ok(())
            },
        )?;
        runner.record_bench("core two_sum+two_prod+dd_add", t_ls, t_ref, Baseline::Faer);

        let (t_ls, t_ref) = pair(
            1,
            6,
            16,
            || {
                let mut a_acc = ExactAccumulator::new();
                a_acc.add(black_box(vs[0]));
                a_acc.try_add(black_box(vs[1])).map_err(|e| e.to_string())?;
                a_acc
                    .add_slice(black_box(&vs[2..1024]))
                    .map_err(|e| e.to_string())?;
                a_acc.add_slice_sticky(black_box(&vs[1024..]));
                a_acc
                    .try_add_weighted_u64(black_box(vs[0]), 3)
                    .map_err(|e| e.to_string())?;
                a_acc.add_weighted_u64(black_box(vs[1]), 5);
                let r1 = a_acc.finalize();
                let r2 = a_acc.finalize_checked().ok_or("none")?;
                let r3 = a_acc.try_finalize().map_err(|e| e.to_string())?;
                let r4 = a_acc.finalize_div_u128(11);
                let r5 = a_acc.try_finalize_div_u128(11).map_err(|e| e.to_string())?;
                black_box((r1, r2, r3, r4, r5));
                Ok(())
            },
            || {
                let s: f64 = black_box(vs).iter().copied().sum();
                black_box(s);
                Ok(())
            },
        )?;
        runner.record_bench("core ExactAccumulator n=2048", t_ls, t_ref, Baseline::Faer);

        let triple_vec: Vec<[f64; 3]> = (0..128)
            .map(|i| [vs[i], vs[i + 128], vs[i + 256]])
            .collect();
        let scaled_vec: Vec<([f64; 3], i32)> = triple_vec.iter().map(|&t| (t, 1)).collect();
        let quad_vec: Vec<[f64; 4]> = (0..128)
            .map(|i| [vs[i], vs[i + 128], vs[i + 256], vs[i + 384]])
            .collect();
        let (t_ls, t_ref) = pair(
            1,
            6,
            8,
            || {
                let a1 = sum_triple_products(black_box(triple_vec.iter().copied()))
                    .map_err(|e| e.to_string())?;
                let a1g = sum_triple_products_gradual(black_box(triple_vec.iter().copied()))
                    .map_err(|e| e.to_string())?;
                let a2 = sum_scaled_triple_products(black_box(scaled_vec.iter().copied()))
                    .map_err(|e| e.to_string())?;
                let a3 = scaled_triple_sum(black_box(triple_vec.iter().copied()))
                    .map_err(|e| e.to_string())?;
                let a4 = scaled_quadruple_sum(black_box(quad_vec.iter().copied()))
                    .map_err(|e| e.to_string())?;
                black_box((a1, a1g, a2, a3, a4));
                Ok(())
            },
            || {
                let s: f64 = black_box(&triple_vec)
                    .iter()
                    .map(|t| t[0] * t[1] * t[2])
                    .sum();
                black_box(s);
                Ok(())
            },
        )?;
        runner.record_bench(
            "core exact triple/quad sums n=128",
            t_ls,
            t_ref,
            Baseline::Faer,
        );
    }
    Ok(())
}

fn run_norms_and_scaling(runner: &mut CovRunner) -> Result<(), String> {
    let n = 512;
    let a = gen_col(n, 7010);
    let b = gen_col(n, 7011);
    let w: Vec<f64> = (0..n).map(|i| 0.5 + (i % 7) as f64 * 0.25).collect();
    let mat = gen_dense(64, 64, 7012);
    let mat_f = ls_to_faer(mat.as_ref());

    // Exact power-of-two scaling checks.
    let exp = pow2_exponent(3.5);
    let scaled = scale_by_pow2_exp(3.5, -exp);
    let p2_scale = exact_pow2_scale(16.0);
    let err_pow2 = if exp == 1 && (scaled - 1.75).abs() == 0.0 && (p2_scale - 16.0).abs() == 0.0 {
        0.0
    } else {
        f64::INFINITY
    };

    // L2NormAccumulator merge parity vs l2_norm.
    let mut acc1 = L2NormAccumulator::new();
    acc1.add(a[0]);
    acc1.add_slice(&a.as_slice()[1..n / 2]);
    let mut acc2 = L2NormAccumulator::new();
    acc2.add_slice(&a.as_slice()[n / 2..]);
    acc1.merge(acc2);
    let n_acc = acc1.finish();
    let n_ref = l2_norm(a.as_slice());
    let err_l2acc = rel_scalar(n_acc, n_ref);

    // Norms vs independent faer / direct formulas.
    let a_f = faer::Mat::from_fn(n, 1, |i, _| a[i]);
    let b_f = faer::Mat::from_fn(n, 1, |i, _| b[i]);
    let diff_f = &a_f - &b_f;
    let err_inf = rel_scalar(inf_norm(a.as_slice()), a_f.norm_max());
    let err_l1 = rel_scalar(l1_norm(a.as_slice()), a_f.norm_l1());
    let err_l2d = rel_scalar(
        l2_diff_norm(a.as_slice(), b.as_slice()).map_err(|e| e.to_string())?,
        diff_f.norm_l2(),
    );
    let err_linfd = rel_scalar(
        linf_diff_norm(a.as_slice(), b.as_slice()).map_err(|e| e.to_string())?,
        diff_f.norm_max(),
    );
    let w_ref = a
        .as_slice()
        .iter()
        .zip(w.iter())
        .map(|(&x, &wi)| wi * x * x)
        .sum::<f64>()
        .sqrt();
    let err_wl2 = rel_scalar(
        weighted_l2_norm(a.as_slice(), &w).map_err(|e| e.to_string())?,
        w_ref,
    );
    let err_mmax = rel_scalar(
        mat_max_abs(mat.as_ref()).map_err(|e| e.to_string())?,
        mat_f.norm_max(),
    );
    let asym_f = (&mat_f - mat_f.transpose()).norm_max();
    let err_asym = rel_scalar(
        max_asymmetry(mat.as_ref()).map_err(|e| e.to_string())?,
        asym_f,
    );
    let err_frob = rel_scalar(
        frobenius_norm(mat.as_ref()).map_err(|e| e.to_string())?,
        mat_f.norm_l2(),
    );

    let max_err = err_pow2
        .max(err_l2acc)
        .max(err_inf)
        .max(err_l1)
        .max(err_l2d)
        .max(err_linfd)
        .max(err_wl2)
        .max(err_mmax)
        .max(err_asym)
        .max(err_frob);
    runner.record_oracle(
        "Core norms, L2NormAccumulator & pow2",
        format!("max_err={max_err:.2e}"),
        max_err,
        DENSE_TOL,
        true,
    );

    if runner.bench_enabled() {
        let (t_ls, t_f) = pair(
            1,
            6,
            32,
            || {
                let mut l1 = L2NormAccumulator::new();
                l1.add(black_box(a[0]));
                l1.add_slice(black_box(&a.as_slice()[1..n / 2]));
                let mut l2 = L2NormAccumulator::new();
                l2.add_slice(black_box(&a.as_slice()[n / 2..]));
                l1.merge(l2);
                let r0 = l1.finish();
                let r1 = inf_norm(black_box(a.as_slice()));
                let r2 = l1_norm(black_box(a.as_slice()));
                let r3 = l2_diff_norm(black_box(a.as_slice()), black_box(b.as_slice()))
                    .map_err(|e| e.to_string())?;
                let r4 = linf_diff_norm(black_box(a.as_slice()), black_box(b.as_slice()))
                    .map_err(|e| e.to_string())?;
                let r5 = weighted_l2_norm(black_box(a.as_slice()), black_box(&w))
                    .map_err(|e| e.to_string())?;
                let e = pow2_exponent(black_box(r0));
                let s1 = scale_by_pow2_exp(black_box(r0), -e);
                let s2 = exact_pow2_scale(black_box(r0));
                black_box((r0, r1, r2, r3, r4, r5, s1, s2));
                Ok(())
            },
            || {
                let r0 = black_box(&a_f).norm_l2();
                let r1 = black_box(&a_f).norm_max();
                let r2 = black_box(&a_f).norm_l1();
                let d = black_box(&a_f) - black_box(&b_f);
                black_box((r0, r1, r2, d.norm_l2(), d.norm_max()));
                Ok(())
            },
        )?;
        runner.record_bench("core vector norms & pow2 n=512", t_ls, t_f, Baseline::Faer);

        let (t_ls, t_f) = pair(
            1,
            6,
            32,
            || {
                let m1 = mat_max_abs(black_box(mat.as_ref())).map_err(|e| e.to_string())?;
                let m2 = max_asymmetry(black_box(mat.as_ref())).map_err(|e| e.to_string())?;
                let m3 = frobenius_norm(black_box(mat.as_ref())).map_err(|e| e.to_string())?;
                black_box((m1, m2, m3));
                Ok(())
            },
            || {
                let m1 = black_box(&mat_f).norm_max();
                let m2 = (black_box(&mat_f) - mat_f.transpose()).norm_max();
                let m3 = black_box(&mat_f).norm_l2();
                black_box((m1, m2, m3));
                Ok(())
            },
        )?;
        runner.record_bench("core matrix norms 64x64", t_ls, t_f, Baseline::Faer);
    }
    Ok(())
}

fn check_finite_err(res: linearspan::Result<()>, expected: Option<usize>) -> bool {
    match (res, expected) {
        (Ok(()), None) => true,
        (Err(Error::NonFiniteInput { index, .. }), Some(want)) => index == want,
        _ => false,
    }
}

fn run_finite_validation(runner: &mut CovRunner) -> Result<(), String> {
    let c64 = [
        0.0,
        -0.0,
        f64::from_bits(1),
        -f64::from_bits(1),
        f64::from_bits(0x000F_FFFF_FFFF_FFFF),
        f64::MIN_POSITIVE,
        f64::MAX,
        f64::MIN,
    ];
    let d64 = [
        f64::from_bits(0x7FF0_0000_0000_0001),
        f64::from_bits(0xFFF0_0000_0000_0001),
        f64::from_bits(0x7FF0_0000_FFFF_FFFF),
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NAN,
    ];
    let c32 = [
        0.0_f32,
        -0.0,
        f32::from_bits(1),
        -f32::from_bits(1),
        f32::from_bits(0x007F_FFFF),
        f32::MIN_POSITIVE,
        f32::MAX,
        f32::MIN,
    ];
    let d32 = [
        f32::from_bits(0x7F80_0001),
        f32::from_bits(0xFF80_0001),
        f32::from_bits(0x7FBF_FFFF),
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
    ];
    let mut b64: Vec<f64> = (0..1033).map(|i| c64[i % c64.len()]).collect();
    let mut b32: Vec<f32> = (0..1033).map(|i| c32[i % c32.len()]).collect();
    let mut ok = true;

    for (li, len) in [63_usize, 64, 127, 128, 511, 512, 513, 1023, 1024, 1025]
        .into_iter()
        .enumerate()
    {
        for (oi, off) in [0_usize, 1, 3, 7].into_iter().enumerate() {
            ok &= check_finite_err(validate_finite_slice(&b64[off..off + len]), None)
                && check_finite_err(validate_finite_slice_f32(&b32[off..off + len]), None);
            for (pi, pos) in [0, len / 2, len - 1].into_iter().enumerate() {
                let (s64, s32) = (b64[off + pos], b32[off + pos]);
                (b64[off + pos], b32[off + pos]) = (
                    d64[(li + oi + pi) % d64.len()],
                    d32[(li + oi + pi) % d32.len()],
                );
                let e64 = b64[off..off + len].iter().position(|v| !v.is_finite());
                let e32 = b32[off..off + len].iter().position(|v| !v.is_finite());
                ok &= check_finite_err(validate_finite_slice(&b64[off..off + len]), e64)
                    && check_finite_err(validate_finite_slice_f32(&b32[off..off + len]), e32);
                (b64[off + pos], b32[off + pos]) = (s64, s32);
            }
        }
    }
    for &(a, b) in &[(0_usize, 1_usize), (3, 511), (511, 512), (512, 1024)] {
        let (sa, sb) = (b64[1 + a], b64[1 + b]);
        (b64[1 + a], b64[1 + b]) = (d64[0], f64::INFINITY);
        ok &= check_finite_err(validate_finite_slice(&b64[1..1026]), Some(a));
        (b64[1 + a], b64[1 + b]) = (sa, sb);
    }
    for &(a, b) in &[(0_usize, 1_usize), (7, 1023), (1023, 1024)] {
        let (sa, sb) = (b32[3 + a], b32[3 + b]);
        (b32[3 + a], b32[3 + b]) = (d32[0], f32::NEG_INFINITY);
        ok &= check_finite_err(validate_finite_slice_f32(&b32[3..1028]), Some(a));
        (b32[3 + a], b32[3 + b]) = (sa, sb);
    }
    let (mr, mc, stride) = (131_usize, 9_usize, 136_usize);
    let (mut cm, mut rm) = (vec![1.25_f64; mr * mc], vec![1.25_f64; mr * mc]);
    let cm_ok = MatRef::from_col_major_slice(&cm, mr, mc).map_err(|e| e.to_string())?;
    let rm_ok = MatRef::from_row_major_slice(&rm, mr, mc).map_err(|e| e.to_string())?;
    ok &= check_finite_err(validate_finite_mat(cm_ok), None)
        && check_finite_err(validate_finite_mat(rm_ok), None);
    (cm[5 * mr + 1], cm[2 * mr + 90]) = (d64[0], d64[1]);
    (rm[mc + 5], rm[90 * mc + 2]) = (d64[0], d64[1]);
    let cm_bad = MatRef::from_col_major_slice(&cm, mr, mc).map_err(|e| e.to_string())?;
    let rm_bad = MatRef::from_row_major_slice(&rm, mr, mc).map_err(|e| e.to_string())?;
    ok &= check_finite_err(validate_finite_mat(cm_bad), Some(2 * mr + 90))
        && check_finite_err(validate_finite_mat(rm_bad), Some(2 * mr + 90));
    let (mut scm, mut srm) = (vec![d64[0]; stride * 5], vec![d64[1]; stride * 5]);
    for k in 0..5 {
        scm[k * stride..k * stride + 131].fill(0.5);
        srm[k * stride..k * stride + 131].fill(-0.5);
    }
    let v_scm = MatRef::from_strided_slice(&scm, 131, 5, 1, stride).map_err(|e| e.to_string())?;
    let v_srm = MatRef::from_strided_slice(&srm, 5, 131, stride, 1).map_err(|e| e.to_string())?;
    ok &= check_finite_err(validate_finite_mat(v_scm), None)
        && check_finite_err(validate_finite_mat(v_srm), None);
    scm[3 * stride + 130] = d64[0];
    (srm[130], srm[4 * stride + 70]) = (d64[0], d64[2]);
    let v_scm2 = MatRef::from_strided_slice(&scm, 131, 5, 1, stride).map_err(|e| e.to_string())?;
    let v_srm2 = MatRef::from_strided_slice(&srm, 5, 131, stride, 1).map_err(|e| e.to_string())?;
    ok &= check_finite_err(validate_finite_mat(v_scm2), Some(3 * 131 + 130))
        && check_finite_err(validate_finite_mat(v_srm2), Some(70 * 5 + 4));
    runner.record_oracle(
        "Core finite validation (f64/f32/mat)",
        format!("ok={ok}"),
        if ok { 0.0 } else { f64::INFINITY },
        0.0,
        ok,
    );
    Ok(())
}

pub(crate) fn run(runner: &mut CovRunner) -> Result<(), String> {
    run_eft_and_accumulators(runner)?;
    run_norms_and_scaling(runner)?;
    run_finite_validation(runner)
}
