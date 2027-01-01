//! Dual-polarity extreme-scale (`<= 1e-154` / `1e-200` and `>= 1e+154` / `1e+200` for `f64`;
//! `<= 1e-20` and `>= 1e+20` for `f32`) adversarial verification for all 98 tracked
//! `linearspan-blas` public numerical APIs.

#![forbid(unsafe_code)]

use linearspan::blas::blas3::{
    gemm_into_with_frame, gemm_workspace_bytes, syr2k_lower_into, syrk_lower_into,
    syrk_lower_into_with_frame, syrk_lower_workspace_bytes,
};
use linearspan::blas::givens::apply_givens_pair;
use linearspan::{
    Error, LowRankPlusDiag, Mat, MatRef, Par, ValidatedMatRef, Workspace, blas, exact_pow2_scale,
};

use crate::data::{gen_col, gen_dense, gen_symmetric};

const TOL: f64 = 1e-12;

fn err_s(e: Error) -> String {
    e.to_string()
}

fn scale_vec(v: &[f64], s: f64) -> Vec<f64> {
    v.iter().map(|&x| x * s).collect()
}

fn scale_mat(a: MatRef<'_, f64>, s: f64) -> Mat<f64> {
    Mat::from_fn(a.nrows(), a.ncols(), |i, j| a[(i, j)] * s)
}

fn scale_mat_sq(a: MatRef<'_, f64>, s: f64) -> Mat<f64> {
    Mat::from_fn(a.nrows(), a.ncols(), |i, j| (a[(i, j)] * s) * s)
}

/// Strictly diagonally dominant lower-triangular matrix (diag = 4.0, subdiag in [-0.2, 0.2]).
fn build_diag_dom_lower(n: usize, seed: u64) -> Mat<f64> {
    let raw = gen_dense(n, n, seed);
    Mat::from_fn(n, n, |i, j| match i.cmp(&j) {
        std::cmp::Ordering::Equal => 4.0,
        std::cmp::Ordering::Greater => 0.2 * raw[(i, j)],
        std::cmp::Ordering::Less => 0.0,
    })
}

/// Overflow/underflow-safe scalar relative check across the full normal `f64` range.
fn check_scalar(ctx: &str, got: f64, want: f64, tol: f64) -> Result<(), String> {
    if !got.is_finite() || !want.is_finite() {
        return Err(format!("{ctx}: non-finite got={got:e} want={want:e}"));
    }
    if want == 0.0 {
        return if got == 0.0 {
            Ok(())
        } else {
            Err(format!("{ctx}: expected 0.0, got {got:e}"))
        };
    }
    let rel = (got / want - 1.0).abs();
    if rel > tol || !rel.is_finite() {
        return Err(format!("{ctx}: rel_err={rel:.3e} > tol={tol:.1e}"));
    }
    Ok(())
}

/// Overflow/underflow-safe infinity-norm vector check via exact power-of-two rescaling.
fn check_vec(ctx: &str, got: &[f64], want: &[f64], tol: f64) -> Result<(), String> {
    if got.len() != want.len() {
        return Err(format!("{ctx}: len {} != {}", got.len(), want.len()));
    }
    let mut max_want = 0.0_f64;
    for (i, (&g, &w)) in got.iter().zip(want).enumerate() {
        if !g.is_finite() || !w.is_finite() {
            return Err(format!("{ctx}[{i}]: non-finite got={g:e} want={w:e}"));
        }
        max_want = max_want.max(w.abs());
    }
    if max_want == 0.0 {
        return got
            .iter()
            .all(|&g| g == 0.0)
            .then_some(())
            .ok_or_else(|| format!("{ctx}: expected all zeros"));
    }
    let s = exact_pow2_scale(max_want);
    let max_diff = got
        .iter()
        .zip(want)
        .fold(0.0_f64, |acc, (&g, &w)| acc.max((g / s - w / s).abs()));
    let rel = max_diff / (max_want / s);
    (rel <= tol && rel.is_finite())
        .then_some(())
        .ok_or_else(|| format!("{ctx}: rel_inf_err={rel:.3e} > tol={tol:.1e}"))
}

/// Overflow/underflow-safe infinity-norm matrix check (`tri`: `None` full, `Some(true)` lower,
/// `Some(false)` upper).
fn check_mat_region(
    ctx: &str,
    got: MatRef<'_, f64>,
    want: MatRef<'_, f64>,
    tri: Option<bool>,
    tol: f64,
) -> Result<(), String> {
    if got.shape() != want.shape() {
        return Err(format!(
            "{ctx}: shape {:?} != {:?}",
            got.shape(),
            want.shape()
        ));
    }
    let (nr, nc) = got.shape();
    let row_range = |j: usize| match tri {
        None => 0..nr,
        Some(true) => j..nr,
        Some(false) => 0..(j + 1).min(nr),
    };
    let mut max_want = 0.0_f64;
    for j in 0..nc {
        for i in row_range(j) {
            let (g, w) = (got[(i, j)], want[(i, j)]);
            if !g.is_finite() || !w.is_finite() {
                return Err(format!("{ctx}[({i},{j})]: non-finite got={g:e} want={w:e}"));
            }
            max_want = max_want.max(w.abs());
        }
    }
    if max_want == 0.0 {
        for j in 0..nc {
            for i in row_range(j) {
                if got[(i, j)] != 0.0 {
                    return Err(format!("{ctx}[({i},{j})]: expected 0.0"));
                }
            }
        }
        return Ok(());
    }
    let s = exact_pow2_scale(max_want);
    let mut max_diff = 0.0_f64;
    for j in 0..nc {
        for i in row_range(j) {
            max_diff = max_diff.max((got[(i, j)] / s - want[(i, j)] / s).abs());
        }
    }
    let rel = max_diff / (max_want / s);
    if rel > tol || !rel.is_finite() {
        return Err(format!("{ctx}: rel_inf_err={rel:.3e} > tol={tol:.1e}"));
    }
    Ok(())
}

fn check_mat(ctx: &str, got: MatRef<'_, f64>, want: MatRef<'_, f64>) -> Result<(), String> {
    check_mat_region(ctx, got, want, None, TOL)
}

fn check_tri(
    ctx: &str,
    got: MatRef<'_, f64>,
    want: MatRef<'_, f64>,
    lower: bool,
) -> Result<(), String> {
    check_mat_region(ctx, got, want, Some(lower), TOL)
}

fn check_mat_scaled(
    ctx: &str,
    got: MatRef<'_, f64>,
    base: MatRef<'_, f64>,
    s: f64,
) -> Result<(), String> {
    check_mat(ctx, got, scale_mat(base, s).as_ref())
}

fn check_sym_bits(ctx: &str, m: MatRef<'_, f64>) -> Result<(), String> {
    let n = m.nrows();
    for j in 0..n {
        for i in (j + 1)..n {
            if m[(i, j)].to_bits() != m[(j, i)].to_bits() {
                return Err(format!("{ctx}: bitwise asymmetry at ({i},{j})"));
            }
        }
    }
    Ok(())
}

fn check_vec_bits(ctx: &str, a: &[f64], b: &[f64]) -> Result<(), String> {
    if a.len() != b.len() || a.iter().zip(b).any(|(u, v)| u.to_bits() != v.to_bits()) {
        return Err(format!("{ctx}: bitwise vector mismatch"));
    }
    Ok(())
}

fn check_mat_bits(ctx: &str, a: MatRef<'_, f64>, b: MatRef<'_, f64>) -> Result<(), String> {
    if a.shape() != b.shape() {
        return Err(format!("{ctx}: bitwise matrix shape mismatch"));
    }
    for j in 0..a.ncols() {
        for i in 0..a.nrows() {
            if a[(i, j)].to_bits() != b[(i, j)].to_bits() {
                return Err(format!("{ctx}[({i},{j})]: bitwise matrix mismatch"));
            }
        }
    }
    Ok(())
}

/// Verify all 6 `LowRankPlusDiag` methods at dual-polarity extreme scales `1e-200` and `1e+200`.
fn check_low_rank_extreme() -> Result<(), String> {
    let (k, n) = (6_usize, 12_usize);
    let b_base = gen_dense(k, n, 8101);
    let d_base: Vec<f64> = (0..n).map(|i| 1.5 + 0.1 * (i as f64)).collect();
    let v_base = gen_col(n, 8102);
    let (alpha_base, sd_base) = (1.25_f64, 2.5_f64);

    let ref_d = LowRankPlusDiag::with_diag(alpha_base, b_base.as_ref(), &d_base).map_err(err_s)?;
    let ref_mv_d = ref_d.matvec(v_base.as_slice()).map_err(err_s)?;
    let ref_qf_d = ref_d.quad_form(v_base.as_slice()).map_err(err_s)?;
    let ref_s =
        LowRankPlusDiag::with_scalar_diag(alpha_base, b_base.as_ref(), sd_base).map_err(err_s)?;
    let ref_mv_s = ref_s.matvec(v_base.as_slice()).map_err(err_s)?;
    let ref_qf_s = ref_s.quad_form(v_base.as_slice()).map_err(err_s)?;

    let mut ws = Workspace::new();
    for (scale, b_scale) in [(1e-200_f64, 1e-100_f64), (1e200_f64, 1e100_f64)] {
        let b_s = scale_mat(b_base.as_ref(), b_scale);
        let d_s = scale_vec(&d_base, scale);
        let op_d = LowRankPlusDiag::with_diag(alpha_base, b_s.as_ref(), &d_s).map_err(err_s)?;
        let mv_d = op_d.matvec(v_base.as_slice()).map_err(err_s)?;
        let mut mv_d_into = vec![f64::NAN; n];
        op_d.matvec_into(v_base.as_slice(), &mut mv_d_into, &mut ws)
            .map_err(err_s)?;
        let qf_d = op_d.quad_form(v_base.as_slice()).map_err(err_s)?;
        let qf_d_ws = op_d
            .quad_form_with_workspace(v_base.as_slice(), &mut ws)
            .map_err(err_s)?;

        check_vec(
            "LowRankPlusDiag::matvec_diag",
            mv_d.as_slice(),
            &scale_vec(ref_mv_d.as_slice(), scale),
            TOL,
        )?;
        check_vec_bits(
            "LowRankPlusDiag::matvec_into_diag",
            &mv_d_into,
            mv_d.as_slice(),
        )?;
        check_scalar(
            "LowRankPlusDiag::quad_form_diag",
            qf_d,
            ref_qf_d * scale,
            TOL,
        )?;
        if qf_d_ws.to_bits() != qf_d.to_bits() {
            return Err(format!(
                "LowRankPlusDiag quad_form_ws mismatch at {scale:e}"
            ));
        }

        let op_s = LowRankPlusDiag::with_scalar_diag(alpha_base, b_s.as_ref(), sd_base * scale)
            .map_err(err_s)?;
        let mv_s = op_s.matvec(v_base.as_slice()).map_err(err_s)?;
        let mut mv_s_into = vec![f64::NAN; n];
        op_s.matvec_into(v_base.as_slice(), &mut mv_s_into, &mut ws)
            .map_err(err_s)?;
        let qf_s = op_s.quad_form(v_base.as_slice()).map_err(err_s)?;
        let qf_s_ws = op_s
            .quad_form_with_workspace(v_base.as_slice(), &mut ws)
            .map_err(err_s)?;

        check_vec(
            "LowRankPlusDiag::matvec_sdiag",
            mv_s.as_slice(),
            &scale_vec(ref_mv_s.as_slice(), scale),
            TOL,
        )?;
        check_vec_bits(
            "LowRankPlusDiag::matvec_into_sdiag",
            &mv_s_into,
            mv_s.as_slice(),
        )?;
        check_scalar(
            "LowRankPlusDiag::quad_form_sdiag",
            qf_s,
            ref_qf_s * scale,
            TOL,
        )?;
        if qf_s_ws.to_bits() != qf_s.to_bits() {
            return Err(format!(
                "LowRankPlusDiag sdiag quad_form_ws mismatch at {scale:e}"
            ));
        }

        let v_s = scale_vec(v_base.as_slice(), scale);
        let mv_vs = ref_d.matvec(&v_s).map_err(err_s)?;
        check_vec(
            "LowRankPlusDiag::matvec_scaled_v",
            mv_vs.as_slice(),
            &scale_vec(ref_mv_d.as_slice(), scale),
            TOL,
        )?;
    }
    Ok(())
}

/// Verify all 7 `ValidatedMatRef` methods across dual-polarity extreme scales.
fn check_validated_extreme() -> Result<(), String> {
    let (m, n, k) = (16_usize, 10_usize, 8_usize);
    let a_base = gen_dense(m, n, 8110);
    let b_base = gen_dense(n, k, 8111);
    let x_base = gen_col(n, 8112);
    let w_base: Vec<f64> = (0..m).map(|i| 0.5 + 0.1 * (i as f64)).collect();

    let mut ws = Workspace::new();
    let y_ref = blas::gemv(a_base.as_ref(), x_base.as_slice()).map_err(err_s)?;
    let c_ref = blas::gemm(a_base.as_ref(), b_base.as_ref(), Par::Seq).map_err(err_s)?;
    let mut gxw_ref = Mat::zeros(n, n);
    blas::gram_xtwx_into(
        gxw_ref.as_mut(),
        a_base.as_ref(),
        &w_base,
        Par::Seq,
        &mut ws,
    )
    .map_err(err_s)?;

    let g_bytes = gemm_workspace_bytes(m, k, n, Par::Seq).map_err(err_s)?;
    let mut f_ws = Workspace::with_capacity_bytes(g_bytes.max(1024)).map_err(err_s)?;
    let b_val = ValidatedMatRef::new(b_base.as_ref()).map_err(err_s)?;

    for scale in [1e-200_f64, 1e200_f64] {
        let a_s = scale_mat(a_base.as_ref(), scale);
        let a_val = ValidatedMatRef::new(a_s.as_ref()).map_err(err_s)?;
        let (mut y_v, mut y_vg) = (vec![f64::NAN; m], vec![f64::NAN; m]);
        a_val
            .gemv_into(0.0, &mut y_v, 1.0, x_base.as_slice())
            .map_err(err_s)?;
        a_val
            .gemv_gradual_into(0.0, &mut y_vg, 1.0, x_base.as_slice())
            .map_err(err_s)?;
        let y_want = scale_vec(y_ref.as_slice(), scale);
        check_vec("ValidatedMatRef::gemv_into", &y_v, &y_want, TOL)?;
        check_vec("ValidatedMatRef::gemv_gradual_into", &y_vg, &y_want, TOL)?;

        let (mut c_v, mut c_vf) = (Mat::zeros(m, k), Mat::zeros(m, k));
        a_val
            .gemm_into(0.0, c_v.as_mut(), 1.0, b_val, Par::Seq, &mut ws)
            .map_err(err_s)?;
        a_val
            .gemm_into_with_frame(0.0, c_vf.as_mut(), 1.0, b_val, Par::Seq, f_ws.scope())
            .map_err(err_s)?;
        check_mat(
            "ValidatedMatRef::gemm_into",
            c_v.as_ref(),
            scale_mat(c_ref.as_ref(), scale).as_ref(),
        )?;
        check_mat_bits(
            "ValidatedMatRef::gemm_into_with_frame",
            c_vf.as_ref(),
            c_v.as_ref(),
        )?;
    }

    for (x_scale, w_scale) in [(1e-160_f64, 1e300_f64), (1e160_f64, 1e-300_f64)] {
        let a_s = scale_mat(a_base.as_ref(), x_scale);
        let w_s = scale_vec(&w_base, w_scale);
        let x_val = ValidatedMatRef::new(a_s.as_ref()).map_err(err_s)?;
        let mut gxw = Mat::zeros(n, n);
        x_val
            .gram_xtwx_into(gxw.as_mut(), &w_s, Par::Seq, &mut ws)
            .map_err(err_s)?;
        check_sym_bits("ValidatedMatRef::gram_xtwx_into", gxw.as_ref())?;
        let out_s = x_scale * (x_scale * w_scale);
        check_mat(
            "ValidatedMatRef::gram_xtwx_into",
            gxw.as_ref(),
            scale_mat(gxw_ref.as_ref(), out_s).as_ref(),
        )?;
    }

    let p_base = Mat::from_fn(4, 3, |i, j| 1.6 + 0.1 * ((i + j) as f64));
    let mut gx_ref = Mat::zeros(3, 3);
    blas::gram_xtx_into(gx_ref.as_mut(), p_base.as_ref(), Par::Seq, &mut ws).map_err(err_s)?;
    let gx_bytes = blas::gram_xtx_workspace_bytes(4, 3, Par::Seq).map_err(err_s)?;
    let mut gx_ws = Workspace::with_capacity_bytes(gx_bytes.max(1024)).map_err(err_s)?;
    for (s, mult) in [(1e-154_f64, 1.0_f64), (1e154_f64, 0.1_f64)] {
        let es = s * mult;
        let p_s = scale_mat(p_base.as_ref(), es);
        let p_val = ValidatedMatRef::new(p_s.as_ref()).map_err(err_s)?;
        let (mut gx1, mut gx2) = (Mat::zeros(3, 3), Mat::zeros(3, 3));
        p_val
            .gram_xtx_into(gx1.as_mut(), Par::Seq, &mut ws)
            .map_err(err_s)?;
        p_val
            .gram_xtx_into_with_frame(gx2.as_mut(), Par::Seq, gx_ws.scope())
            .map_err(err_s)?;
        check_sym_bits("ValidatedMatRef::gram_xtx_into", gx1.as_ref())?;
        check_mat_bits(
            "ValidatedMatRef::gram_xtx_into_with_frame",
            gx2.as_ref(),
            gx1.as_ref(),
        )?;
        check_mat(
            "ValidatedMatRef::gram_xtx_into",
            gx1.as_ref(),
            scale_mat_sq(gx_ref.as_ref(), es).as_ref(),
        )?;
    }
    for bad_scale in [1e-200_f64, 1e200_f64] {
        let p_bad = scale_mat(p_base.as_ref(), bad_scale);
        let p_val = ValidatedMatRef::new(p_bad.as_ref()).map_err(err_s)?;
        let mut gx_bad = Mat::zeros(3, 3);
        if !matches!(
            p_val.gram_xtx_into(gx_bad.as_mut(), Par::Seq, &mut ws),
            Err(Error::NumericalInstability { .. })
        ) || !matches!(
            p_val.gram_xtx_into_with_frame(gx_bad.as_mut(), Par::Seq, gx_ws.scope()),
            Err(Error::NumericalInstability { .. })
        ) {
            return Err(format!(
                "ValidatedMatRef::gram_xtx should fail at {bad_scale:e}"
            ));
        }
    }
    Ok(())
}

/// Verify `dot_f32` and `widen_f32_to_f64` at dual-polarity `f32` extremes (`<= 1e-20`, `>= 1e+20`).
fn check_blas1_f32_extreme() -> Result<(), String> {
    for n in [17_usize, 530_usize] {
        let a_base: Vec<f32> = (0..n).map(|i| 1.25 + ((i % 7) as f32) * 0.25).collect();
        let b_base: Vec<f32> = (0..n)
            .map(|i| if i % 3 == 0 { -0.75 } else { 0.5 } + ((i % 5) as f32) * 0.125)
            .collect();
        for scale in [1e-25_f32, 1e25_f32] {
            let a_s: Vec<f32> = a_base.iter().map(|&v| v * scale).collect();
            let got_dot = blas::dot_f32(&a_s, &b_base).map_err(err_s)?;
            let want_dot: f64 = a_s
                .iter()
                .zip(&b_base)
                .map(|(&u, &v)| f64::from(u) * f64::from(v))
                .sum();
            check_scalar("dot_f32", got_dot, want_dot, TOL)?;

            let mut widened = vec![0.0_f64; n];
            blas::widen_f32_to_f64(&a_s, &mut widened).map_err(err_s)?;
            let want_w: Vec<f64> = a_s.iter().map(|&v| f64::from(v)).collect();
            check_vec_bits("widen_f32_to_f64", &widened, &want_w)?;
        }
        let a_lo: Vec<f32> = a_base.iter().map(|&v| v * 1e-25_f32).collect();
        let b_hi: Vec<f32> = b_base.iter().map(|&v| v * 1e25_f32).collect();
        let got_opp = blas::dot_f32(&a_lo, &b_hi).map_err(err_s)?;
        let want_opp: f64 = a_lo
            .iter()
            .zip(&b_hi)
            .map(|(&u, &v)| f64::from(u) * f64::from(v))
            .sum();
        check_scalar("dot_f32_opp", got_opp, want_opp, TOL)?;
    }

    let lo_ext = [
        f32::MIN_POSITIVE,
        -2.0 * f32::MIN_POSITIVE,
        3.0 * f32::MIN_POSITIVE,
    ];
    let hi_ext = [0.25 * f32::MAX, -0.125 * f32::MAX, 0.5 * f32::MAX];
    let (mut dst_lo, mut dst_hi) = ([0.0_f64; 3], [0.0_f64; 3]);
    blas::widen_f32_to_f64(&lo_ext, &mut dst_lo).map_err(err_s)?;
    blas::widen_f32_to_f64(&hi_ext, &mut dst_hi).map_err(err_s)?;
    check_vec_bits("widen_f32_min_pos", &dst_lo, &lo_ext.map(f64::from))?;
    check_vec_bits("widen_f32_max", &dst_hi, &hi_ext.map(f64::from))?;
    let w_lo: f64 = lo_ext.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
    let w_hi: f64 = hi_ext.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
    check_scalar(
        "dot_f32_min_pos",
        blas::dot_f32(&lo_ext, &lo_ext).map_err(err_s)?,
        w_lo,
        TOL,
    )?;
    check_scalar(
        "dot_f32_max",
        blas::dot_f32(&hi_ext, &hi_ext).map_err(err_s)?,
        w_hi,
        TOL,
    )?;
    Ok(())
}

/// Verify elementwise BLAS-1 `f64` ops and `with_fma` / `with_simd` at `1e-200` and `1e+200`.
fn check_blas1_f64_ops_extreme() -> Result<(), String> {
    let n = 37_usize;
    let (x_col, y_col) = (gen_col(n, 8120), gen_col(n, 8121));
    let (x_base, y_base) = (x_col.as_slice(), y_col.as_slice());

    let amax_ref = blas::argmax_abs(x_base)
        .map_err(err_s)?
        .ok_or_else(|| "argmax_abs ref None".to_owned())?;
    let axpy_ref: Vec<f64> = x_base
        .iter()
        .zip(y_base)
        .map(|(&a, &b)| 1.75_f64.mul_add(a, b))
        .collect();
    let xpby_ref: Vec<f64> = x_base
        .iter()
        .zip(y_base)
        .map(|(&a, &b)| (-0.5_f64).mul_add(b, a))
        .collect();
    let scal_ref: Vec<f64> = x_base.iter().map(|&a| -1.5 * a).collect();
    let add_ref: Vec<f64> = x_base.iter().zip(y_base).map(|(&a, &b)| a + b).collect();
    let sub_ref: Vec<f64> = x_base.iter().zip(y_base).map(|(&a, &b)| a - b).collect();
    let had_ref: Vec<f64> = x_base.iter().zip(y_base).map(|(&a, &b)| a * b).collect();

    for scale in [1e-200_f64, 1e200_f64] {
        let (xs, ys) = (scale_vec(x_base, scale), scale_vec(y_base, scale));
        let amax = blas::argmax_abs(&xs)
            .map_err(err_s)?
            .ok_or_else(|| "argmax_abs None".to_owned())?;
        if amax != amax_ref {
            return Err(format!(
                "argmax_abs mismatch at {scale:e}: {amax} != {amax_ref}"
            ));
        }

        let mut y_ax = ys.clone();
        blas::axpy(1.75, &xs, &mut y_ax).map_err(err_s)?;
        check_vec("axpy", &y_ax, &scale_vec(&axpy_ref, scale), TOL)?;

        let mut y_xp = ys.clone();
        blas::xpby(&xs, -0.5, &mut y_xp).map_err(err_s)?;
        check_vec("xpby", &y_xp, &scale_vec(&xpby_ref, scale), TOL)?;

        let mut x_sc = xs.clone();
        blas::scal(-1.5, &mut x_sc);
        let mut x_sc_into = vec![f64::NAN; n];
        blas::scale_into(&mut x_sc_into, -1.5, &xs).map_err(err_s)?;
        check_vec("scal", &x_sc, &scale_vec(&scal_ref, scale), TOL)?;
        check_vec_bits("scale_into", &x_sc_into, &x_sc)?;

        let mut va_ip = xs.clone();
        blas::vec_add_in_place(&mut va_ip, &ys).map_err(err_s)?;
        let mut va_in = vec![f64::NAN; n];
        blas::vec_add_into(&mut va_in, &xs, &ys).map_err(err_s)?;
        check_vec("vec_add_in_place", &va_ip, &scale_vec(&add_ref, scale), TOL)?;
        check_vec_bits("vec_add_into", &va_in, &va_ip)?;

        let mut vs_ip = xs.clone();
        blas::vec_sub_in_place(&mut vs_ip, &ys).map_err(err_s)?;
        let mut vs_in = vec![f64::NAN; n];
        blas::vec_sub_into(&mut vs_in, &xs, &ys).map_err(err_s)?;
        check_vec("vec_sub_in_place", &vs_ip, &scale_vec(&sub_ref, scale), TOL)?;
        check_vec_bits("vec_sub_into", &vs_in, &vs_ip)?;

        let mut had = vec![f64::NAN; n];
        blas::hadamard_mul_into(&mut had, &xs, y_base).map_err(err_s)?;
        check_vec("hadamard_mul_into", &had, &scale_vec(&had_ref, scale), TOL)?;

        let fma_v = blas::with_fma(
            #[inline(always)]
            || {
                xs.iter()
                    .zip(y_base)
                    .fold(0.0_f64, |acc, (&a, &b)| a.mul_add(b, acc))
            },
        );
        let simd_v = blas::with_simd(
            #[inline(always)]
            || {
                xs.iter()
                    .zip(y_base)
                    .fold(0.0_f64, |acc, (&a, &b)| a.mul_add(b, acc))
            },
        );
        let scalar_v = xs
            .iter()
            .zip(y_base)
            .fold(0.0_f64, |acc, (&a, &b)| a.mul_add(b, acc));
        if fma_v.to_bits() != scalar_v.to_bits() || simd_v.to_bits() != scalar_v.to_bits() {
            return Err(format!("with_fma/with_simd 0-ULP mismatch at {scale:e}"));
        }
    }

    let mut had_opp = vec![f64::NAN; n];
    blas::hadamard_mul_into(
        &mut had_opp,
        &scale_vec(x_base, 1e-200_f64),
        &scale_vec(y_base, 1e200_f64),
    )
    .map_err(err_s)?;
    check_vec("hadamard_mul_opp", &had_opp, &had_ref, TOL)?;
    Ok(())
}

/// Verify BLAS-1 `f64` dot reductions and SIMD EFT lane accumulators at dual-polarity extremes.
fn check_blas1_f64_reduce_eft_extreme() -> Result<(), String> {
    for n in [17_usize, 530_usize] {
        let x_col = gen_col(n, 8130 + n as u64);
        let y_col = gen_col(n, 8131 + n as u64);
        let w_col = gen_col(n, 8132 + n as u64);
        let (x_base, y_base, w_base) = (x_col.as_slice(), y_col.as_slice(), w_col.as_slice());
        let dot_ref = blas::compensated_dot(x_base, y_base).map_err(err_s)?;
        let wd_ref = blas::weighted_dot(x_base, y_base, w_base).map_err(err_s)?;

        for scale in [1e-200_f64, 1e200_f64] {
            let xs = scale_vec(x_base, scale);
            check_scalar(
                "dot",
                blas::dot(&xs, y_base).map_err(err_s)?,
                dot_ref * scale,
                TOL,
            )?;
            check_scalar(
                "dot_gradual",
                blas::dot_gradual(&xs, y_base).map_err(err_s)?,
                dot_ref * scale,
                TOL,
            )?;
            check_scalar(
                "compensated_dot",
                blas::compensated_dot(&xs, y_base).map_err(err_s)?,
                dot_ref * scale,
                TOL,
            )?;
            check_scalar(
                "weighted_dot",
                blas::weighted_dot(&xs, y_base, w_base).map_err(err_s)?,
                wd_ref * scale,
                TOL,
            )?;
        }

        let (x_lo, y_hi) = (scale_vec(x_base, 1e-200_f64), scale_vec(y_base, 1e200_f64));
        check_scalar(
            "dot_opp",
            blas::dot(&x_lo, &y_hi).map_err(err_s)?,
            dot_ref,
            TOL,
        )?;
        check_scalar(
            "dot_gradual_opp",
            blas::dot_gradual(&x_lo, &y_hi).map_err(err_s)?,
            dot_ref,
            TOL,
        )?;
        check_scalar(
            "compensated_dot_opp",
            blas::compensated_dot(&x_lo, &y_hi).map_err(err_s)?,
            dot_ref,
            TOL,
        )?;
        for (xy_s, w_s) in [(1e-160_f64, 1e300_f64), (1e160_f64, 1e-300_f64)] {
            let got = blas::weighted_dot(
                &scale_vec(x_base, xy_s),
                &scale_vec(y_base, xy_s),
                &scale_vec(w_base, w_s),
            )
            .map_err(err_s)?;
            check_scalar(
                "weighted_dot_triple",
                got,
                wd_ref * (xy_s * (xy_s * w_s)),
                TOL,
            )?;
        }
    }
    if blas::dot_gradual(&[1e-200_f64; 17], &[1e-200_f64; 17]).map_err(err_s)? != 0.0 {
        return Err("dot_gradual underflow expected 0.0".into());
    }

    const N_EFT: usize = 17;
    let e_base: Vec<f64> = (0..N_EFT).map(|i| 1.5 + 0.125 * (i as f64)).collect();
    for scale in [1e-200_f64, 1e200_f64] {
        let big = 1e16_f64 * scale;
        let (mut hi, mut lo) = ([big; N_EFT], [0.0; N_EFT]);
        let neg_big = [-big; N_EFT];
        let xs = scale_vec(&e_base, scale);
        blas::dd_add_lanes_in_place(&mut hi, &mut lo, &xs).map_err(err_s)?;
        blas::dd_add_lanes_in_place(&mut hi, &mut lo, &neg_big).map_err(err_s)?;
        let recovered: Vec<f64> = hi.iter().zip(&lo).map(|(&h, &l)| h + l).collect();
        check_vec("dd_add_lanes_in_place", &recovered, &xs, TOL)?;
    }

    for (s, mult) in [(1e-154_f64, 1.0_f64), (1e154_f64, 0.1_f64)] {
        let es = s * mult;
        let xs: Vec<f64> = (0..8).map(|i| (1.6 + 0.05 * (i as f64)) * es).collect();
        let (mut sh, mut sl, mut qh, mut ql) = ([0.0; 8], [0.0; 8], [0.0; 8], [0.0; 8]);
        blas::dd_add_sq_lanes_in_place(&mut sh, &mut sl, &mut qh, &mut ql, &xs).map_err(err_s)?;
        let sums: Vec<f64> = sh.iter().zip(&sl).map(|(&h, &l)| h + l).collect();
        let sqs: Vec<f64> = qh.iter().zip(&ql).map(|(&h, &l)| h + l).collect();
        let want_sq: Vec<f64> = xs.iter().map(|&v| v * v).collect();
        check_vec("dd_add_sq_sum", &sums, &xs, TOL)?;
        check_vec("dd_add_sq_sq", &sqs, &want_sq, TOL)?;
    }
    let (mut sh, mut sl, mut qh, mut ql) = ([1.0; 4], [0.0; 4], [2.0; 4], [0.0; 4]);
    if !matches!(
        blas::dd_add_sq_lanes_in_place(&mut sh, &mut sl, &mut qh, &mut ql, &[1e200_f64; 4]),
        Err(Error::NumericalInstability { .. })
    ) || sh != [1.0; 4]
        || qh != [2.0; 4]
    {
        return Err("dd_add_sq_lanes_in_place failed to fail closed at 1e200".into());
    }
    Ok(())
}

/// Verify BLAS-2 GEMV, SYMV, and `quad_form` kernels at dual-polarity extreme scales.
fn check_blas2_gemv_symv_extreme() -> Result<(), String> {
    let (m, n) = (18_usize, 12_usize);
    let (a_base, sym_base) = (gen_dense(m, n, 8140), gen_symmetric(n, 8141));
    let (x_base, ym_base) = (gen_col(n, 8142), gen_col(m, 8143));

    let ax_ref = blas::gemv(a_base.as_ref(), x_base.as_slice()).map_err(err_s)?;
    let aty_ref = blas::gemv_t(a_base.as_ref(), ym_base.as_slice()).map_err(err_s)?;
    let mut symv_ref = vec![0.0; n];
    blas::symv_into(
        0.0,
        &mut symv_ref,
        1.0,
        sym_base.as_ref(),
        x_base.as_slice(),
    )
    .map_err(err_s)?;
    let qf_ref = blas::quad_form(x_base.as_slice(), sym_base.as_ref()).map_err(err_s)?;

    for scale in [1e-200_f64, 1e200_f64] {
        let (a_s, sym_s) = (
            scale_mat(a_base.as_ref(), scale),
            scale_mat(sym_base.as_ref(), scale),
        );
        let (ax_w, aty_w, sy_w) = (
            scale_vec(ax_ref.as_slice(), scale),
            scale_vec(aty_ref.as_slice(), scale),
            scale_vec(&symv_ref, scale),
        );

        let (mut g1, mut gg1, mut cg1) = (vec![f64::NAN; m], vec![f64::NAN; m], vec![f64::NAN; m]);
        blas::gemv_into(0.0, &mut g1, 1.0, a_s.as_ref(), x_base.as_slice()).map_err(err_s)?;
        blas::gemv_gradual_into(0.0, &mut gg1, 1.0, a_s.as_ref(), x_base.as_slice())
            .map_err(err_s)?;
        blas::compensated_gemv_into(0.0, &mut cg1, 1.0, a_s.as_ref(), x_base.as_slice())
            .map_err(err_s)?;
        check_vec("gemv_into", &g1, &ax_w, TOL)?;
        check_vec("gemv_gradual_into", &gg1, &ax_w, TOL)?;
        check_vec("compensated_gemv_into", &cg1, &ax_w, TOL)?;

        let gt0 = blas::gemv_t(a_s.as_ref(), ym_base.as_slice()).map_err(err_s)?;
        let (mut gt1, mut ggt1, mut cgt1) =
            (vec![f64::NAN; n], vec![f64::NAN; n], vec![f64::NAN; n]);
        blas::gemv_t_into(0.0, &mut gt1, 1.0, a_s.as_ref(), ym_base.as_slice()).map_err(err_s)?;
        blas::gemv_t_gradual_into(0.0, &mut ggt1, 1.0, a_s.as_ref(), ym_base.as_slice())
            .map_err(err_s)?;
        blas::compensated_gemv_t_into(0.0, &mut cgt1, 1.0, a_s.as_ref(), ym_base.as_slice())
            .map_err(err_s)?;
        check_vec("gemv_t", gt0.as_slice(), &aty_w, TOL)?;
        check_vec("gemv_t_into", &gt1, &aty_w, TOL)?;
        check_vec("gemv_t_gradual_into", &ggt1, &aty_w, TOL)?;
        check_vec("compensated_gemv_t_into", &cgt1, &aty_w, TOL)?;

        let (mut sy, mut csy) = (vec![f64::NAN; n], vec![f64::NAN; n]);
        blas::symv_into(0.0, &mut sy, 1.0, sym_s.as_ref(), x_base.as_slice()).map_err(err_s)?;
        blas::compensated_symv_lower_into(0.0, &mut csy, 1.0, sym_s.as_ref(), x_base.as_slice())
            .map_err(err_s)?;
        check_vec("symv_into", &sy, &sy_w, TOL)?;
        check_vec("compensated_symv_lower_into", &csy, &sy_w, TOL)?;
        check_scalar(
            "quad_form",
            blas::quad_form(x_base.as_slice(), sym_s.as_ref()).map_err(err_s)?,
            qf_ref * scale,
            TOL,
        )?;
    }

    for (v_scale, m_scale) in [(1e-160_f64, 1e300_f64), (1e160_f64, 1e-300_f64)] {
        let qf = blas::quad_form(
            &scale_vec(x_base.as_slice(), v_scale),
            scale_mat(sym_base.as_ref(), m_scale).as_ref(),
        )
        .map_err(err_s)?;
        check_scalar(
            "quad_form_opp",
            qf,
            qf_ref * (v_scale * (v_scale * m_scale)),
            TOL,
        )?;
    }
    Ok(())
}

/// Verify BLAS-2 rank updates (`ger`/`syr`/`syr2`) and triangular `trmv`/`trsv` at dual extremes.
fn check_blas2_rank_tri_extreme() -> Result<(), String> {
    let (m, n) = (14_usize, 12_usize);
    let (a_base, sym_base) = (gen_dense(m, n, 8150), gen_symmetric(n, 8151));
    let (xm_base, x_base, y_base) = (gen_col(m, 8152), gen_col(n, 8153), gen_col(n, 8154));
    let l_base = build_diag_dom_lower(n, 8155);
    let u_base = Mat::from_fn(n, n, |i, j| l_base[(j, i)]);
    let l_unit = Mat::from_fn(n, n, |i, j| if i == j { 1.0 } else { l_base[(i, j)] });

    let mut ger_ref = a_base.clone();
    blas::ger_into(0.5, xm_base.as_slice(), x_base.as_slice(), ger_ref.as_mut()).map_err(err_s)?;
    let mut syr_ref = sym_base.clone();
    blas::syr_into(1.0, syr_ref.as_mut(), 0.5, x_base.as_slice()).map_err(err_s)?;
    let mut syr2_ref = sym_base.clone();
    blas::syr2_into(
        1.0,
        syr2_ref.as_mut(),
        0.25,
        x_base.as_slice(),
        y_base.as_slice(),
    )
    .map_err(err_s)?;

    let (mut tm_l_ref, mut tm_lt_ref) = (x_base.as_slice().to_vec(), x_base.as_slice().to_vec());
    blas::trmv_lower_in_place(l_base.as_ref(), &mut tm_l_ref).map_err(err_s)?;
    blas::trmv_lower_t_in_place(l_base.as_ref(), &mut tm_lt_ref).map_err(err_s)?;

    let (mut ts_l_ref, mut ts_lt_ref, mut ts_ul_ref, mut ts_u_ref, mut ts_ut_ref) = (
        x_base.as_slice().to_vec(),
        x_base.as_slice().to_vec(),
        x_base.as_slice().to_vec(),
        x_base.as_slice().to_vec(),
        x_base.as_slice().to_vec(),
    );
    blas::trsv_lower_in_place(l_base.as_ref(), &mut ts_l_ref).map_err(err_s)?;
    blas::trsv_lower_t_in_place(l_base.as_ref(), &mut ts_lt_ref).map_err(err_s)?;
    blas::trsv_unit_lower_in_place(l_unit.as_ref(), &mut ts_ul_ref).map_err(err_s)?;
    blas::trsv_upper_in_place(u_base.as_ref(), &mut ts_u_ref).map_err(err_s)?;
    blas::trsv_upper_t_in_place(u_base.as_ref(), &mut ts_ut_ref).map_err(err_s)?;

    for (scale, inv_scale) in [(1e-200_f64, 1e200_f64), (1e200_f64, 1e-200_f64)] {
        let mut ger = scale_mat(a_base.as_ref(), scale);
        blas::ger_into(
            0.5,
            &scale_vec(xm_base.as_slice(), scale),
            x_base.as_slice(),
            ger.as_mut(),
        )
        .map_err(err_s)?;
        check_mat(
            "ger_into",
            ger.as_ref(),
            scale_mat(ger_ref.as_ref(), scale).as_ref(),
        )?;

        let mut syr = scale_mat(sym_base.as_ref(), scale);
        blas::syr_into(
            1.0,
            syr.as_mut(),
            0.5 * inv_scale,
            &scale_vec(x_base.as_slice(), scale),
        )
        .map_err(err_s)?;
        check_sym_bits("syr_into", syr.as_ref())?;
        check_mat(
            "syr_into",
            syr.as_ref(),
            scale_mat(syr_ref.as_ref(), scale).as_ref(),
        )?;

        let mut syr2 = scale_mat(sym_base.as_ref(), scale);
        blas::syr2_into(
            1.0,
            syr2.as_mut(),
            0.25,
            &scale_vec(x_base.as_slice(), scale),
            y_base.as_slice(),
        )
        .map_err(err_s)?;
        check_sym_bits("syr2_into", syr2.as_ref())?;
        check_mat(
            "syr2_into",
            syr2.as_ref(),
            scale_mat(syr2_ref.as_ref(), scale).as_ref(),
        )?;

        let (l_s, u_s) = (
            scale_mat(l_base.as_ref(), scale),
            scale_mat(u_base.as_ref(), scale),
        );
        let (mut tm_l, mut tm_lt) = (x_base.as_slice().to_vec(), x_base.as_slice().to_vec());
        blas::trmv_lower_in_place(l_s.as_ref(), &mut tm_l).map_err(err_s)?;
        blas::trmv_lower_t_in_place(l_s.as_ref(), &mut tm_lt).map_err(err_s)?;
        check_vec(
            "trmv_lower_in_place",
            &tm_l,
            &scale_vec(&tm_l_ref, scale),
            TOL,
        )?;
        check_vec(
            "trmv_lower_t_in_place",
            &tm_lt,
            &scale_vec(&tm_lt_ref, scale),
            TOL,
        )?;

        let b_s = scale_vec(x_base.as_slice(), scale);
        let (mut ts_l, mut ts_lt, mut ts_ul, mut ts_u, mut ts_ut) =
            (b_s.clone(), b_s.clone(), b_s.clone(), b_s.clone(), b_s);
        blas::trsv_lower_in_place(l_s.as_ref(), &mut ts_l).map_err(err_s)?;
        blas::trsv_lower_t_in_place(l_s.as_ref(), &mut ts_lt).map_err(err_s)?;
        blas::trsv_unit_lower_in_place(l_unit.as_ref(), &mut ts_ul).map_err(err_s)?;
        blas::trsv_upper_in_place(u_s.as_ref(), &mut ts_u).map_err(err_s)?;
        blas::trsv_upper_t_in_place(u_s.as_ref(), &mut ts_ut).map_err(err_s)?;
        check_vec("trsv_lower_in_place", &ts_l, &ts_l_ref, TOL)?;
        check_vec("trsv_lower_t_in_place", &ts_lt, &ts_lt_ref, TOL)?;
        check_vec(
            "trsv_unit_lower_in_place",
            &ts_ul,
            &scale_vec(&ts_ul_ref, scale),
            TOL,
        )?;
        check_vec("trsv_upper_in_place", &ts_u, &ts_u_ref, TOL)?;
        check_vec("trsv_upper_t_in_place", &ts_ut, &ts_ut_ref, TOL)?;
    }
    Ok(())
}

/// Verify BLAS-3 GEMM, GEMMT, SYR2K, `symmetrize_in_place`, and `trace` at `1e-200` / `1e+200`.
fn check_blas3_gemm_gemmt_extreme() -> Result<(), String> {
    let (n, k) = (10_usize, 8_usize);
    let (a_base, b_base, b_nk, sq_base) = (
        gen_dense(n, k, 8160),
        gen_dense(k, n, 8161),
        gen_dense(n, k, 8162),
        gen_dense(n, n, 8163),
    );
    let mut ws = Workspace::new();
    let ab_ref = blas::gemm(a_base.as_ref(), b_base.as_ref(), Par::Seq).map_err(err_s)?;
    let mut s2k_ref = Mat::zeros(n, n);
    syr2k_lower_into(
        0.0,
        s2k_ref.as_mut(),
        1.0,
        a_base.as_ref(),
        b_nk.as_ref(),
        Par::Seq,
        &mut ws,
    )
    .map_err(err_s)?;
    let mut sym_ref = sq_base.clone();
    blas::symmetrize_in_place(sym_ref.as_mut()).map_err(err_s)?;
    let tr_ref = blas::trace(sq_base.as_ref()).map_err(err_s)?;

    let g_bytes = gemm_workspace_bytes(n, n, k, Par::Seq).map_err(err_s)?;
    let gt_bytes = blas::gemmt_workspace_bytes(n, k, Par::Seq).map_err(err_s)?;
    let mut f_ws =
        Workspace::with_capacity_bytes(g_bytes.max(gt_bytes).max(1024)).map_err(err_s)?;

    for scale in [1e-200_f64, 1e200_f64] {
        let a_s = scale_mat(a_base.as_ref(), scale);
        let ab_w = scale_mat(ab_ref.as_ref(), scale);
        let c0 = blas::gemm(a_s.as_ref(), b_base.as_ref(), Par::Seq).map_err(err_s)?;
        let (mut c1, mut c2) = (Mat::zeros(n, n), Mat::zeros(n, n));
        blas::gemm_into(
            0.0,
            c1.as_mut(),
            1.0,
            a_s.as_ref(),
            b_base.as_ref(),
            Par::Seq,
            &mut ws,
        )
        .map_err(err_s)?;
        gemm_into_with_frame(
            0.0,
            c2.as_mut(),
            1.0,
            a_s.as_ref(),
            b_base.as_ref(),
            Par::Seq,
            f_ws.scope(),
        )
        .map_err(err_s)?;
        check_mat("gemm", c0.as_ref(), ab_w.as_ref())?;
        check_mat_bits("gemm_into", c1.as_ref(), c0.as_ref())?;
        check_mat_bits("gemm_into_with_frame", c2.as_ref(), c0.as_ref())?;

        let mut gl1 = Mat::from_fn(n, n, |i, j| if i < j { f64::NAN } else { 0.0 });
        let mut gl2 = gl1.clone();
        blas::gemmt_lower_into(
            0.0,
            gl1.as_mut(),
            1.0,
            a_s.as_ref(),
            b_base.as_ref(),
            Par::Seq,
            &mut ws,
        )
        .map_err(err_s)?;
        blas::gemmt_lower_into_with_frame(
            0.0,
            gl2.as_mut(),
            1.0,
            a_s.as_ref(),
            b_base.as_ref(),
            Par::Seq,
            f_ws.scope(),
        )
        .map_err(err_s)?;
        check_tri("gemmt_lower_into", gl1.as_ref(), ab_w.as_ref(), true)?;
        check_tri(
            "gemmt_lower_into_with_frame",
            gl2.as_ref(),
            ab_w.as_ref(),
            true,
        )?;

        let mut gu1 = Mat::from_fn(n, n, |i, j| if i > j { f64::NAN } else { 0.0 });
        let mut gu2 = gu1.clone();
        blas::gemmt_upper_into(
            0.0,
            gu1.as_mut(),
            1.0,
            a_s.as_ref(),
            b_base.as_ref(),
            Par::Seq,
            &mut ws,
        )
        .map_err(err_s)?;
        blas::gemmt_upper_into_with_frame(
            0.0,
            gu2.as_mut(),
            1.0,
            a_s.as_ref(),
            b_base.as_ref(),
            Par::Seq,
            f_ws.scope(),
        )
        .map_err(err_s)?;
        check_tri("gemmt_upper_into", gu1.as_ref(), ab_w.as_ref(), false)?;
        check_tri(
            "gemmt_upper_into_with_frame",
            gu2.as_ref(),
            ab_w.as_ref(),
            false,
        )?;

        let mut s2k = Mat::from_fn(n, n, |i, j| if i < j { f64::NAN } else { 0.0 });
        syr2k_lower_into(
            0.0,
            s2k.as_mut(),
            1.0,
            a_s.as_ref(),
            b_nk.as_ref(),
            Par::Seq,
            &mut ws,
        )
        .map_err(err_s)?;
        check_tri(
            "syr2k_lower_into",
            s2k.as_ref(),
            scale_mat(s2k_ref.as_ref(), scale).as_ref(),
            true,
        )?;

        let mut sm = scale_mat(sq_base.as_ref(), scale);
        blas::symmetrize_in_place(sm.as_mut()).map_err(err_s)?;
        check_sym_bits("symmetrize_in_place", sm.as_ref())?;
        check_mat(
            "symmetrize_in_place",
            sm.as_ref(),
            scale_mat(sym_ref.as_ref(), scale).as_ref(),
        )?;
        check_scalar(
            "trace",
            blas::trace(scale_mat(sq_base.as_ref(), scale).as_ref()).map_err(err_s)?,
            tr_ref * scale,
            TOL,
        )?;
    }
    Ok(())
}

/// Verify BLAS-3 quadratic SYRK / Gram kernels across representable boundaries and fail-closed extremes.
fn check_blas3_syrk_gram_extreme() -> Result<(), String> {
    let mut ws = Workspace::new();
    let (n, k) = (10_usize, 6_usize);
    let a_base = gen_dense(n, k, 8165);
    let w_base: Vec<f64> = (0..n).map(|i| 0.5 + 0.1 * (i as f64)).collect();
    let mut gxw_ref = Mat::zeros(k, k);
    blas::gram_xtwx_into(
        gxw_ref.as_mut(),
        a_base.as_ref(),
        &w_base,
        Par::Seq,
        &mut ws,
    )
    .map_err(err_s)?;

    for (x_s, w_s) in [(1e-160_f64, 1e300_f64), (1e160_f64, 1e-300_f64)] {
        let mut gxw = Mat::zeros(k, k);
        blas::gram_xtwx_into(
            gxw.as_mut(),
            scale_mat(a_base.as_ref(), x_s).as_ref(),
            &scale_vec(&w_base, w_s),
            Par::Seq,
            &mut ws,
        )
        .map_err(err_s)?;
        check_sym_bits("gram_xtwx_into", gxw.as_ref())?;
        check_mat(
            "gram_xtwx_into",
            gxw.as_ref(),
            scale_mat(gxw_ref.as_ref(), x_s * (x_s * w_s)).as_ref(),
        )?;
    }

    let p_base = Mat::from_fn(4, 4, |i, j| 1.6 + 0.05 * ((i + j) as f64));
    let d_base = [2.5_f64, 3.0, 3.5, 4.0];
    let (mut syrk_ref, mut spd_ref, mut gx_ref) =
        (Mat::zeros(4, 4), Mat::zeros(4, 4), Mat::zeros(4, 4));
    blas::syrk_into(
        0.0,
        syrk_ref.as_mut(),
        1.0,
        p_base.as_ref(),
        Par::Seq,
        &mut ws,
    )
    .map_err(err_s)?;
    blas::syrk_plus_diag_into(
        spd_ref.as_mut(),
        &d_base,
        1.0,
        p_base.as_ref(),
        Par::Seq,
        &mut ws,
    )
    .map_err(err_s)?;
    blas::gram_xtx_into(gx_ref.as_mut(), p_base.as_ref(), Par::Seq, &mut ws).map_err(err_s)?;

    let sl_bytes = syrk_lower_workspace_bytes(4, 4, Par::Seq).map_err(err_s)?;
    let gx_bytes = blas::gram_xtx_workspace_bytes(4, 4, Par::Seq).map_err(err_s)?;
    let mut q_ws =
        Workspace::with_capacity_bytes(sl_bytes.max(gx_bytes).max(1024)).map_err(err_s)?;

    for (s, mult) in [(1e-154_f64, 1.0_f64), (1e154_f64, 0.1_f64)] {
        let es = s * mult;
        let p_s = scale_mat(p_base.as_ref(), es);
        let d_s: Vec<f64> = d_base.iter().map(|&v| (v * es) * es).collect();
        let (syrk_w, spd_w, gx_w) = (
            scale_mat_sq(syrk_ref.as_ref(), es),
            scale_mat_sq(spd_ref.as_ref(), es),
            scale_mat_sq(gx_ref.as_ref(), es),
        );

        let mut sk = Mat::zeros(4, 4);
        blas::syrk_into(0.0, sk.as_mut(), 1.0, p_s.as_ref(), Par::Seq, &mut ws).map_err(err_s)?;
        check_sym_bits("syrk_into", sk.as_ref())?;
        check_mat("syrk_into", sk.as_ref(), syrk_w.as_ref())?;

        let mut sl1 = Mat::from_fn(4, 4, |i, j| if i < j { f64::NAN } else { 0.0 });
        let mut sl2 = sl1.clone();
        syrk_lower_into(0.0, sl1.as_mut(), 1.0, p_s.as_ref(), Par::Seq, &mut ws).map_err(err_s)?;
        syrk_lower_into_with_frame(0.0, sl2.as_mut(), 1.0, p_s.as_ref(), Par::Seq, q_ws.scope())
            .map_err(err_s)?;
        check_tri("syrk_lower_into", sl1.as_ref(), syrk_w.as_ref(), true)?;
        check_tri(
            "syrk_lower_into_with_frame",
            sl2.as_ref(),
            syrk_w.as_ref(),
            true,
        )?;

        let mut spd = Mat::zeros(4, 4);
        blas::syrk_plus_diag_into(spd.as_mut(), &d_s, 1.0, p_s.as_ref(), Par::Seq, &mut ws)
            .map_err(err_s)?;
        check_sym_bits("syrk_plus_diag_into", spd.as_ref())?;
        check_mat("syrk_plus_diag_into", spd.as_ref(), spd_w.as_ref())?;

        let (mut gx1, mut gx2) = (Mat::zeros(4, 4), Mat::zeros(4, 4));
        blas::gram_xtx_into(gx1.as_mut(), p_s.as_ref(), Par::Seq, &mut ws).map_err(err_s)?;
        blas::gram_xtx_into_with_frame(gx2.as_mut(), p_s.as_ref(), Par::Seq, q_ws.scope())
            .map_err(err_s)?;
        check_sym_bits("gram_xtx_into", gx1.as_ref())?;
        check_mat_bits("gram_xtx_into_with_frame", gx2.as_ref(), gx1.as_ref())?;
        check_mat("gram_xtx_into", gx1.as_ref(), gx_w.as_ref())?;
    }
    for bad_scale in [1e-200_f64, 1e200_f64] {
        let p_bad = scale_mat(p_base.as_ref(), bad_scale);
        let mut gx_bad = Mat::zeros(4, 4);
        if !matches!(
            blas::gram_xtx_into(gx_bad.as_mut(), p_bad.as_ref(), Par::Seq, &mut ws),
            Err(Error::NumericalInstability { .. })
        ) || !matches!(
            blas::gram_xtx_into_with_frame(gx_bad.as_mut(), p_bad.as_ref(), Par::Seq, q_ws.scope()),
            Err(Error::NumericalInstability { .. })
        ) {
            return Err(format!("gram_xtx should fail closed at {bad_scale:e}"));
        }
    }
    Ok(())
}

/// Verify all 6 BLAS-3 TRMM and all 7 BLAS-3 TRSM kernels at dual-polarity extreme scales.
fn check_blas3_trmm_trsm_extreme() -> Result<(), String> {
    let (m, nr) = (12_usize, 5_usize);
    let (l1_base, l2_base) = (build_diag_dom_lower(m, 8170), build_diag_dom_lower(m, 8171));
    let u_base = Mat::from_fn(m, m, |i, j| l1_base[(j, i)]);
    let l_unit = Mat::from_fn(m, m, |i, j| if i == j { 1.0 } else { l1_base[(i, j)] });
    let (z_l, z_r) = (gen_dense(m, nr, 8172), gen_dense(nr, m, 8173));

    let mut ws = Workspace::new();
    let (mut ml_ref, mut mr_ref, mut mll_ref) =
        (Mat::zeros(m, nr), Mat::zeros(nr, m), Mat::zeros(m, m));
    blas::trmm_lower_left_into(
        ml_ref.as_mut(),
        l1_base.as_ref(),
        z_l.as_ref(),
        Par::Seq,
        &mut ws,
    )
    .map_err(err_s)?;
    blas::trmm_lower_t_right_into(
        mr_ref.as_mut(),
        z_r.as_ref(),
        l1_base.as_ref(),
        Par::Seq,
        &mut ws,
    )
    .map_err(err_s)?;
    blas::trmm_lower_lower_into(
        mll_ref.as_mut(),
        l1_base.as_ref(),
        l2_base.as_ref(),
        Par::Seq,
        &mut ws,
    )
    .map_err(err_s)?;

    let (mut sl_ref, mut slt_ref, mut sul_ref, mut su_ref, mut sut_ref) = (
        z_l.clone(),
        z_l.clone(),
        z_l.clone(),
        z_l.clone(),
        z_l.clone(),
    );
    let (mut sltr_ref, mut sur_ref) = (z_r.clone(), z_r.clone());
    blas::trsm_lower_left_in_place(l1_base.as_ref(), sl_ref.as_mut(), Par::Seq, &mut ws)
        .map_err(err_s)?;
    blas::trsm_lower_t_left_in_place(l1_base.as_ref(), slt_ref.as_mut(), Par::Seq, &mut ws)
        .map_err(err_s)?;
    blas::trsm_unit_lower_left_in_place(l_unit.as_ref(), sul_ref.as_mut(), Par::Seq, &mut ws)
        .map_err(err_s)?;
    blas::trsm_upper_left_in_place(u_base.as_ref(), su_ref.as_mut(), Par::Seq, &mut ws)
        .map_err(err_s)?;
    blas::trsm_upper_t_left_in_place(u_base.as_ref(), sut_ref.as_mut(), Par::Seq, &mut ws)
        .map_err(err_s)?;
    blas::trsm_lower_t_right_in_place(l1_base.as_ref(), sltr_ref.as_mut(), Par::Seq, &mut ws)
        .map_err(err_s)?;
    blas::trsm_upper_right_in_place(u_base.as_ref(), sur_ref.as_mut(), Par::Seq, &mut ws)
        .map_err(err_s)?;

    for scale in [1e-200_f64, 1e200_f64] {
        let l1_nan = Mat::from_fn(m, m, |i, j| {
            if i < j {
                f64::NAN
            } else {
                l1_base[(i, j)] * scale
            }
        });
        let l2_nan = Mat::from_fn(m, m, |i, j| if i < j { f64::NAN } else { l2_base[(i, j)] });

        let mut ml_out = Mat::zeros(m, nr);
        blas::trmm_lower_left_into(
            ml_out.as_mut(),
            l1_nan.as_ref(),
            z_l.as_ref(),
            Par::Seq,
            &mut ws,
        )
        .map_err(err_s)?;
        let mut ml_ip = z_l.clone();
        blas::trmm_lower_left_in_place(l1_nan.as_ref(), ml_ip.as_mut(), Par::Seq, &mut ws)
            .map_err(err_s)?;
        check_mat(
            "trmm_lower_left_into",
            ml_out.as_ref(),
            scale_mat(ml_ref.as_ref(), scale).as_ref(),
        )?;
        check_mat_bits("trmm_lower_left_in_place", ml_ip.as_ref(), ml_out.as_ref())?;

        let mut mr_out = Mat::zeros(nr, m);
        blas::trmm_lower_t_right_into(
            mr_out.as_mut(),
            z_r.as_ref(),
            l1_nan.as_ref(),
            Par::Seq,
            &mut ws,
        )
        .map_err(err_s)?;
        let mut mr_ip = z_r.clone();
        blas::trmm_lower_t_right_in_place(l1_nan.as_ref(), mr_ip.as_mut(), Par::Seq, &mut ws)
            .map_err(err_s)?;
        check_mat(
            "trmm_lower_t_right_into",
            mr_out.as_ref(),
            scale_mat(mr_ref.as_ref(), scale).as_ref(),
        )?;
        check_mat_bits(
            "trmm_lower_t_right_in_place",
            mr_ip.as_ref(),
            mr_out.as_ref(),
        )?;

        let mut mll_out = Mat::zeros(m, m);
        blas::trmm_lower_lower_into(
            mll_out.as_mut(),
            l1_nan.as_ref(),
            l2_nan.as_ref(),
            Par::Seq,
            &mut ws,
        )
        .map_err(err_s)?;
        let mut mll_ip = l2_nan.clone();
        blas::trmm_lower_lower_in_place(l1_nan.as_ref(), mll_ip.as_mut(), Par::Seq, &mut ws)
            .map_err(err_s)?;
        check_mat(
            "trmm_lower_lower_into",
            mll_out.as_ref(),
            scale_mat(mll_ref.as_ref(), scale).as_ref(),
        )?;
        check_mat_bits(
            "trmm_lower_lower_in_place",
            mll_ip.as_ref(),
            mll_out.as_ref(),
        )?;

        let (l_s, u_s) = (
            scale_mat(l1_base.as_ref(), scale),
            scale_mat(u_base.as_ref(), scale),
        );
        let (zl_s, zr_s) = (
            scale_mat(z_l.as_ref(), scale),
            scale_mat(z_r.as_ref(), scale),
        );
        let (mut sl, mut slt, mut sul, mut su, mut sut) =
            (zl_s.clone(), zl_s.clone(), zl_s.clone(), zl_s.clone(), zl_s);
        let (mut sltr, mut sur) = (zr_s.clone(), zr_s);
        blas::trsm_lower_left_in_place(l_s.as_ref(), sl.as_mut(), Par::Seq, &mut ws)
            .map_err(err_s)?;
        blas::trsm_lower_t_left_in_place(l_s.as_ref(), slt.as_mut(), Par::Seq, &mut ws)
            .map_err(err_s)?;
        blas::trsm_unit_lower_left_in_place(l_unit.as_ref(), sul.as_mut(), Par::Seq, &mut ws)
            .map_err(err_s)?;
        blas::trsm_upper_left_in_place(u_s.as_ref(), su.as_mut(), Par::Seq, &mut ws)
            .map_err(err_s)?;
        blas::trsm_upper_t_left_in_place(u_s.as_ref(), sut.as_mut(), Par::Seq, &mut ws)
            .map_err(err_s)?;
        blas::trsm_lower_t_right_in_place(l_s.as_ref(), sltr.as_mut(), Par::Seq, &mut ws)
            .map_err(err_s)?;
        blas::trsm_upper_right_in_place(u_s.as_ref(), sur.as_mut(), Par::Seq, &mut ws)
            .map_err(err_s)?;

        check_mat("trsm_lower_left_in_place", sl.as_ref(), sl_ref.as_ref())?;
        check_mat("trsm_lower_t_left_in_place", slt.as_ref(), slt_ref.as_ref())?;
        check_mat(
            "trsm_unit_lower_left_in_place",
            sul.as_ref(),
            scale_mat(sul_ref.as_ref(), scale).as_ref(),
        )?;
        check_mat("trsm_upper_left_in_place", su.as_ref(), su_ref.as_ref())?;
        check_mat("trsm_upper_t_left_in_place", sut.as_ref(), sut_ref.as_ref())?;
        check_mat(
            "trsm_lower_t_right_in_place",
            sltr.as_ref(),
            sltr_ref.as_ref(),
        )?;
        check_mat("trsm_upper_right_in_place", sur.as_ref(), sur_ref.as_ref())?;
    }
    Ok(())
}

/// Verify Givens, block Householder, and `mat_ops` kernels at dual-polarity extreme scales.
fn check_transforms_and_matops_extreme() -> Result<(), String> {
    let (m, k, n) = (12_usize, 4_usize, 6_usize);
    let (a_base, c_base) = (gen_dense(m, k, 8180), gen_dense(m, n, 8181));
    let (ma_base, mb_base) = (gen_dense(8, 8, 8182), gen_dense(8, 8, 8183));
    let mut ws = Workspace::new();

    let build_v = |a: MatRef<'_, f64>| -> (Mat<f64>, Vec<f64>) {
        let mut v = Mat::zeros(m, k);
        let mut taus = vec![0.0; k];
        for j in 0..k {
            let mut col: Vec<f64> = (j..m).map(|i| a[(i, j)]).collect();
            let (_, tau) = blas::householder_reflector(&mut col);
            taus[j] = tau;
            v[(j, j)] = 1.0;
            for i in (j + 1)..m {
                v[(i, j)] = col[i - j];
            }
        }
        (v, taus)
    };

    let (v_ref, taus_ref) = build_v(a_base.as_ref());
    let mut t_ref = Mat::zeros(k, k);
    blas::build_block_householder_t(v_ref.as_ref(), &taus_ref, t_ref.as_mut(), &mut ws)
        .map_err(err_s)?;
    let (mut qc_ref, mut qtc_ref) = (c_base.clone(), c_base.clone());
    blas::apply_block_householder_left_in_place(
        v_ref.as_ref(),
        t_ref.as_ref(),
        qc_ref.as_mut(),
        Par::Seq,
        &mut ws,
    )
    .map_err(err_s)?;
    blas::apply_block_householder_transpose_left_in_place(
        v_ref.as_ref(),
        t_ref.as_ref(),
        qtc_ref.as_mut(),
        Par::Seq,
        &mut ws,
    )
    .map_err(err_s)?;

    let add_ref = blas::mat_add(ma_base.as_ref(), mb_base.as_ref()).map_err(err_s)?;
    let sub_ref = blas::mat_sub(ma_base.as_ref(), mb_base.as_ref()).map_err(err_s)?;
    let mut axpy_ref = mb_base.clone();
    blas::mat_axpy_in_place(-1.75, ma_base.as_ref(), axpy_ref.as_mut()).map_err(err_s)?;
    let mut scal_ref = ma_base.clone();
    blas::mat_scal_in_place(2.5, scal_ref.as_mut()).map_err(err_s)?;
    let frob_ref = blas::frobenius_inner(ma_base.as_ref(), mb_base.as_ref()).map_err(err_s)?;

    for scale in [1e-200_f64, 1e200_f64] {
        let (cg, sg, rg) = blas::givens_rotation(3.0 * scale, 4.0 * scale);
        let (gx, gy) = apply_givens_pair(cg, sg, 3.0 * scale, 4.0 * scale);
        check_scalar("apply_givens_pair_x", gx, rg, TOL)?;
        if gy.abs() > TOL * rg.abs() {
            return Err(format!("apply_givens_pair_y residual {gy:e} at {scale:e}"));
        }
        let g_orig = scale_mat(ma_base.as_ref(), scale);
        let mut gm = g_orig.clone();
        blas::apply_givens_rows(gm.as_mut(), 0, 1, cg, sg).map_err(err_s)?;
        blas::apply_givens_rows(gm.as_mut(), 0, 1, cg, -sg).map_err(err_s)?;
        check_mat("apply_givens_rows", gm.as_ref(), g_orig.as_ref())?;
        blas::apply_givens_cols(gm.as_mut(), 0, 1, cg, sg).map_err(err_s)?;
        blas::apply_givens_cols(gm.as_mut(), 0, 1, cg, -sg).map_err(err_s)?;
        check_mat("apply_givens_cols", gm.as_ref(), g_orig.as_ref())?;

        let (v_s, taus_s) = build_v(scale_mat(a_base.as_ref(), scale).as_ref());
        let mut t_s = Mat::zeros(k, k);
        blas::build_block_householder_t(v_s.as_ref(), &taus_s, t_s.as_mut(), &mut ws)
            .map_err(err_s)?;
        check_mat("build_block_householder_t", t_s.as_ref(), t_ref.as_ref())?;
        let c_s = scale_mat(c_base.as_ref(), scale);
        let (mut qc_s, mut qtc_s) = (c_s.clone(), c_s);
        blas::apply_block_householder_left_in_place(
            v_s.as_ref(),
            t_s.as_ref(),
            qc_s.as_mut(),
            Par::Seq,
            &mut ws,
        )
        .map_err(err_s)?;
        blas::apply_block_householder_transpose_left_in_place(
            v_s.as_ref(),
            t_s.as_ref(),
            qtc_s.as_mut(),
            Par::Seq,
            &mut ws,
        )
        .map_err(err_s)?;
        check_mat_scaled("apply_block_hh_left", qc_s.as_ref(), qc_ref.as_ref(), scale)?;
        check_mat_scaled(
            "apply_block_hh_t_left",
            qtc_s.as_ref(),
            qtc_ref.as_ref(),
            scale,
        )?;

        let ma_s = scale_mat(ma_base.as_ref(), scale);
        let mb_s = scale_mat(mb_base.as_ref(), scale);
        let madd = blas::mat_add(ma_s.as_ref(), mb_s.as_ref()).map_err(err_s)?;
        let mut madd_in = Mat::zeros(8, 8);
        blas::mat_add_into(madd_in.as_mut(), ma_s.as_ref(), mb_s.as_ref()).map_err(err_s)?;
        check_mat_scaled("mat_add", madd.as_ref(), add_ref.as_ref(), scale)?;
        check_mat_bits("mat_add_into", madd_in.as_ref(), madd.as_ref())?;

        let msub = blas::mat_sub(ma_s.as_ref(), mb_s.as_ref()).map_err(err_s)?;
        let mut msub_in = Mat::zeros(8, 8);
        blas::mat_sub_into(msub_in.as_mut(), ma_s.as_ref(), mb_s.as_ref()).map_err(err_s)?;
        check_mat_scaled("mat_sub", msub.as_ref(), sub_ref.as_ref(), scale)?;
        check_mat_bits("mat_sub_into", msub_in.as_ref(), msub.as_ref())?;

        let mut maxpy = mb_s.clone();
        blas::mat_axpy_in_place(-1.75, ma_s.as_ref(), maxpy.as_mut()).map_err(err_s)?;
        check_mat_scaled(
            "mat_axpy_in_place",
            maxpy.as_ref(),
            axpy_ref.as_ref(),
            scale,
        )?;

        let mut msc = ma_s.clone();
        blas::mat_scal_in_place(2.5, msc.as_mut()).map_err(err_s)?;
        check_mat_scaled("mat_scal_in_place", msc.as_ref(), scal_ref.as_ref(), scale)?;

        let mut mir_lo = Mat::from_fn(8, 8, |i, j| if i < j { f64::NAN } else { ma_s[(i, j)] });
        blas::mirror_lower_to_upper_in_place(mir_lo.as_mut()).map_err(err_s)?;
        check_sym_bits("mirror_lower_to_upper_ip", mir_lo.as_ref())?;
        check_tri(
            "mirror_lower_to_upper_ip",
            mir_lo.as_ref(),
            ma_s.as_ref(),
            true,
        )?;

        let mut mir_hi = Mat::from_fn(8, 8, |i, j| if i > j { f64::NAN } else { ma_s[(i, j)] });
        blas::mirror_upper_to_lower_in_place(mir_hi.as_mut()).map_err(err_s)?;
        check_sym_bits("mirror_upper_to_lower_ip", mir_hi.as_ref())?;
        check_tri(
            "mirror_upper_to_lower_ip",
            mir_hi.as_ref(),
            ma_s.as_ref(),
            false,
        )?;

        let finn = blas::frobenius_inner(ma_s.as_ref(), mb_base.as_ref()).map_err(err_s)?;
        check_scalar("frobenius_inner_scaled", finn, frob_ref * scale, TOL)?;
    }

    let finn_opp = blas::frobenius_inner(
        scale_mat(ma_base.as_ref(), 1e-200_f64).as_ref(),
        scale_mat(mb_base.as_ref(), 1e200_f64).as_ref(),
    )
    .map_err(err_s)?;
    check_scalar("frobenius_inner_opp", finn_opp, frob_ref, TOL)?;
    Ok(())
}

/// Run dual-polarity extreme-scale adversarial checks across all 98 tracked `linearspan-blas` APIs.
pub(super) fn check_blas_extreme_scale() -> Result<(), String> {
    check_low_rank_extreme()?;
    check_validated_extreme()?;
    check_blas1_f32_extreme()?;
    check_blas1_f64_ops_extreme()?;
    check_blas1_f64_reduce_eft_extreme()?;
    check_blas2_gemv_symv_extreme()?;
    check_blas2_rank_tri_extreme()?;
    check_blas3_gemm_gemmt_extreme()?;
    check_blas3_syrk_gram_extreme()?;
    check_blas3_trmm_trsm_extreme()?;
    check_transforms_and_matops_extreme()
}
