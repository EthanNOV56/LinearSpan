//! Dual-polarity extreme-scale (`<= 1e-160` and `>= 1e+160`, plus `2^-1022` / `2^+1023` boundaries)
//! adversarial differential oracle suite verified against 110-digit Python `Decimal` and SciPy.
//!
//! Specifically guards against Issue #63–class silent underflow/overflow bugs across both
//! matrices/weights AND runtime RHS vectors (`y`, `b`, warm starts `x_0`), including exact-in-span
//! cancellation on ill-conditioned bases.

#![forbid(unsafe_code)]

mod blas;
mod core_ops;
mod dense_factor;
mod dense_spectral;
mod sparse_fft_vml;

use linearspan::{
    BandedCholesky, CertifiedMgs2Projector, ColPivQr, Complex64, CscMat, EquilibratedCholesky,
    IndicatorSubspace, Mat, MatRef, SparseCholesky, SymEig, ThinSvd, UnpivotedQr,
    WeightedOrthogonalProjector, Workspace, banded_spd_trace_ainv_b, blas as ls_blas,
    frobenius_norm, l2_norm, solve_spd_cg_into, solve_spd_cg_op_into,
    solve_spd_cg_op_unpreconditioned_into, sparse_spd_trace_ainv_b,
};

use crate::data::{gen_col, gen_dense, gen_spd};

fn push_u64(buf: &mut Vec<u8>, v: u64) {
    buf.extend_from_slice(&v.to_le_bytes());
}

fn push_f64(buf: &mut Vec<u8>, v: f64) {
    buf.extend_from_slice(&v.to_le_bytes());
}

fn push_f64_slice(buf: &mut Vec<u8>, xs: &[f64]) {
    push_u64(buf, xs.len() as u64);
    for &x in xs {
        buf.extend_from_slice(&x.to_le_bytes());
    }
}

fn push_mat(buf: &mut Vec<u8>, a: MatRef<'_, f64>) {
    push_u64(buf, a.nrows() as u64);
    push_u64(buf, a.ncols() as u64);
    for i in 0..a.nrows() {
        for j in 0..a.ncols() {
            buf.extend_from_slice(&a[(i, j)].to_le_bytes());
        }
    }
}

const EXTREME_SCALE_ORACLE_PY: &str = r#"
from decimal import Decimal, localcontext
import struct
import sys
import numpy as np

buf = sys.stdin.buffer.read()
pos = 0

def read_u64():
    global pos
    (v,) = struct.unpack_from("<Q", buf, pos)
    pos += 8
    return v

def read_f64():
    global pos
    (v,) = struct.unpack_from("<d", buf, pos)
    pos += 8
    return v

def read_f64_vec():
    global pos
    n = read_u64()
    out = np.frombuffer(buf, dtype="<f8", count=n, offset=pos).copy()
    pos += 8 * n
    return out

def read_mat():
    global pos
    r = read_u64()
    c = read_u64()
    out = np.frombuffer(buf, dtype="<f8", count=r * c, offset=pos).reshape((r, c)).copy()
    pos += 8 * r * c
    return out

def exact_dec_proj(b_mat, w_vec, y_vec):
    m, r = b_mat.shape
    with localcontext() as ctx:
        ctx.prec = 110
        w_d = [Decimal.from_float(float(v)) for v in w_vec]
        q_cols = []
        for j in range(r):
            v = [Decimal.from_float(float(b_mat[i, j])) for i in range(m)]
            for q in q_cols:
                h = sum(w_d[i] * q[i] * v[i] for i in range(m))
                v = [v[i] - h * q[i] for i in range(m)]
            for q in q_cols:
                h = sum(w_d[i] * q[i] * v[i] for i in range(m))
                v = [v[i] - h * q[i] for i in range(m)]
            nrm = sum(w_d[i] * v[i] * v[i] for i in range(m)).sqrt()
            q_cols.append([v[i] / nrm for i in range(m)])
        y_d = [Decimal.from_float(float(v)) for v in y_vec]
        for q in q_cols:
            c = sum(w_d[i] * q[i] * y_d[i] for i in range(m))
            y_d = [y_d[i] - c * q[i] for i in range(m)]
        return y_d

# 1. CertifiedMgs2Projector extreme-scale Theorem-2 soundness + finiteness verification.
n_cert = read_u64()
for cid in range(n_cert):
    require_finite = read_u64() != 0
    w = read_f64_vec()
    b_mat = read_mat()
    y_vec = read_f64_vec()
    yp_got = read_f64_vec()
    delta_got = read_f64_vec()
    y_exact_d = exact_dec_proj(b_mat, w, y_vec)
    with localcontext() as ctx:
        ctx.prec = 110
        for i in range(len(y_vec)):
            di = float(delta_got[i])
            if require_finite and not np.isfinite(di):
                raise AssertionError(
                    f"CertifiedMgs2Projector extreme case {cid} row {i}: spurious non-finite delta={di}"
                )
            true_err = abs(Decimal.from_float(float(yp_got[i])) - y_exact_d[i])
            if np.isfinite(di):
                if true_err > Decimal.from_float(di):
                    raise AssertionError(
                        f"CertifiedMgs2Projector extreme case {cid} row {i}: "
                        f"true_err={true_err:.3e} > delta={di:.3e}"
                    )

# 2. Complex64::div extreme-scale Decimal verification.
n_cdiv = read_u64()
for cid in range(n_cdiv):
    ar, ai, br, bi, qr, qi = (read_f64() for _ in range(6))
    with localcontext() as ctx:
        ctx.prec = 110
        da, db = Decimal.from_float(ar), Decimal.from_float(ai)
        dc, dd = Decimal.from_float(br), Decimal.from_float(bi)
        denom = dc * dc + dd * dd
        er = (da * dc + db * dd) / denom
        ei = (db * dc - da * dd) / denom
        for comp, got, exp in (("re", qr, er), ("im", qi, ei)):
            if not np.isfinite(got):
                raise AssertionError(f"Complex64::div case {cid} {comp} non-finite: {got}")
            if exp == 0:
                if abs(got) > 1e-300:
                    raise AssertionError(f"Complex64::div case {cid} {comp}={got} != 0")
            else:
                rel = abs(Decimal.from_float(got) - exp) / abs(exp)
                if rel > Decimal("1e-14"):
                    raise AssertionError(f"Complex64::div case {cid} {comp} rel={rel:.3e}")

# 3. Scale-invariant linear solve verification across 1e+-200 (matrix & RHS both scaled).
n_solves = read_u64()
for cid in range(n_solves):
    x_got = read_f64_vec()
    x_ref = read_f64_vec()
    tol = read_f64()
    if not np.all(np.isfinite(x_got)):
        raise AssertionError(f"Extreme solve case {cid} produced non-finite entry")
    with localcontext() as ctx:
        ctx.prec = 110
        num_sq = sum((Decimal.from_float(float(g)) - Decimal.from_float(float(e))) ** 2 for g, e in zip(x_got, x_ref))
        den_sq = sum(Decimal.from_float(float(e)) ** 2 for e in x_ref)
        rel = float((num_sq / den_sq).sqrt()) if den_sq > 0 else float(num_sq.sqrt())
    if rel > tol:
        raise AssertionError(f"Extreme solve case {cid}: rel_err={rel:.3e} > tol={tol:.3e}")

if pos != len(buf):
    raise AssertionError(f"trailing bytes in extreme-scale oracle stream: {len(buf) - pos}")

print(
    f"Extreme-scale adversarial Decimal oracle PASS "
    f"({n_cert} certified MGS2 cases, {n_cdiv} Complex64::div cases, {n_solves} scaled solve/projection cases)"
)
"#;

struct CertCase {
    require_finite: bool,
    weights: Vec<f64>,
    basis: Mat<f64>,
    y: Vec<f64>,
    y_perp: Vec<f64>,
    delta: Vec<f64>,
}

fn check_certified_mgs2_extreme_scale(payload: &mut Vec<u8>) -> Result<(), String> {
    let err_s = |e: linearspan::Error| e.to_string();
    let mut cert_cases: Vec<CertCase> = Vec::new();

    // A. Issue #63 exact-in-span ill-conditioned sweep (kappa ~ 1e9, |y| in [1e-200 .. 1e+200])
    //    exercising all 14 CertifiedMgs2Projector numerical APIs with 0-ULP parity.
    let m = 64_usize;
    let k = 3_usize;
    let b_raw = gen_dense(m, k, 6301);
    let b_ill = Mat::from_fn(m, k, |i, j| {
        if j < 2 {
            b_raw[(i, j)]
        } else {
            b_raw[(i, 0)] + 1e-9 * b_raw[(i, 2)]
        }
    });
    let proj_b =
        CertifiedMgs2Projector::build(m, None, b_ill.as_ref(), Some(1e-12)).map_err(err_s)?;
    let proj_fr = CertifiedMgs2Projector::build_full_rank(m, None, b_ill.as_ref(), Some(1e-12))
        .map_err(err_s)?;
    let mut proj_inc =
        CertifiedMgs2Projector::with_capacity(m, None, k + 1, Some(1e-12)).map_err(err_s)?;
    let ws_bytes = CertifiedMgs2Projector::append_col_workspace_bytes(m, k + 1)
        .map_err(err_s)?
        .max(proj_b.workspace_bytes())
        .max(proj_b.project_mat_workspace_bytes(2).map_err(err_s)?);
    let mut ws = Workspace::with_capacity_bytes(ws_bytes).map_err(err_s)?;
    for j in 0..k {
        let col: Vec<f64> = (0..m).map(|i| b_ill[(i, j)]).collect();
        let st = if j % 2 == 0 {
            proj_inc.append_col_in_place(&col, &mut ws).map_err(err_s)?
        } else {
            proj_inc
                .append_col_in_place_with_frame(&col, ws.scope())
                .map_err(err_s)?
        };
        if !st.is_accepted() {
            return Err(format!("CertifiedMgs2Projector extreme col {j} rejected"));
        }
    }

    for scale in [1e-200_f64, 1e-180, 1e-154, 1.0, 1e154, 1e160, 1e200] {
        let y_vec: Vec<f64> = (0..m)
            .map(|i| scale * 1.5 * (b_ill[(i, 0)] - b_ill[(i, 2)]))
            .collect();
        let y_mat = Mat::from_fn(m, 2, |i, c| {
            if c == 0 {
                y_vec[i]
            } else {
                scale * b_ill[(i, 0)]
            }
        });

        let yp_alloc = proj_b.project(&y_vec).map_err(err_s)?;
        let (mut yp_ip, mut yp_fr) = (y_vec.clone(), y_vec.clone());
        proj_inc
            .project_in_place(&mut yp_ip, &mut ws)
            .map_err(err_s)?;
        proj_fr
            .project_in_place_with_frame(&mut yp_fr, ws.scope())
            .map_err(err_s)?;

        let (yc_alloc, dc_alloc) = proj_b.project_certified(&y_vec).map_err(err_s)?;
        let (mut yc_ip, mut dc_ip) = (y_vec.clone(), vec![0.0; m]);
        proj_inc
            .project_certified_in_place(&mut yc_ip, &mut dc_ip, &mut ws)
            .map_err(err_s)?;
        let (mut yc_fr, mut dc_fr) = (y_vec.clone(), vec![0.0; m]);
        proj_fr
            .project_certified_in_place_with_frame(&mut yc_fr, &mut dc_fr, ws.scope())
            .map_err(err_s)?;

        let ym_alloc = proj_b.project_mat(y_mat.as_ref()).map_err(err_s)?;
        let (mut ym_into, mut ym_fr) = (Mat::zeros(m, 2), Mat::zeros(m, 2));
        proj_inc
            .project_mat_into(y_mat.as_ref(), ym_into.as_mut(), &mut ws)
            .map_err(err_s)?;
        proj_fr
            .project_mat_into_with_frame(y_mat.as_ref(), ym_fr.as_mut(), ws.scope())
            .map_err(err_s)?;

        for i in 0..m {
            let b = yp_alloc[i].to_bits();
            if yp_ip[i].to_bits() != b
                || yp_fr[i].to_bits() != b
                || yc_alloc[i].to_bits() != b
                || yc_ip[i].to_bits() != b
                || yc_fr[i].to_bits() != b
                || ym_alloc[(i, 0)].to_bits() != b
                || ym_into[(i, 0)].to_bits() != b
                || ym_fr[(i, 0)].to_bits() != b
                || dc_ip[i].to_bits() != dc_alloc[i].to_bits()
                || dc_fr[i].to_bits() != dc_alloc[i].to_bits()
            {
                return Err(format!(
                    "CertifiedMgs2Projector 0-ULP mismatch at scale={scale:e} i={i}"
                ));
            }
        }
        cert_cases.push(CertCase {
            require_finite: true,
            weights: vec![1.0; m],
            basis: b_ill.clone(),
            y: y_vec,
            y_perp: yc_ip,
            delta: dc_ip,
        });
    }

    // B. Unweighted row-underflow: col_0 = [1, 1, 1, 2^-545], y = [0.3, 0.3, -0.6, 0.0].
    {
        let b_row =
            Mat::from_col_major_slice(&[1.0, 1.0, 1.0, 2.0_f64.powi(-545)], 4, 1).map_err(err_s)?;
        let p = CertifiedMgs2Projector::build_full_rank(4, None, b_row.as_ref(), None)
            .map_err(err_s)?;
        let y = vec![0.3, 0.3, -0.6, 0.0];
        let (yp, d) = p.project_certified(&y).map_err(err_s)?;
        cert_cases.push(CertCase {
            require_finite: true,
            weights: vec![1.0; 4],
            basis: b_row,
            y,
            y_perp: yp.as_slice().to_vec(),
            delta: d.as_slice().to_vec(),
        });
    }

    // C. Premature -s_w cancellation: (w = 2^-900, y ~ 2^-700) and (w = 2^+900, y ~ 2^+700).
    for (w_exp, y_exp) in [(-900_i32, -700_i32), (900_i32, 700_i32)] {
        let w = vec![2.0_f64.powi(w_exp); 4];
        let b_mat = Mat::from_col_major_slice(&[1.0, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0], 4, 2)
            .map_err(err_s)?;
        let p = CertifiedMgs2Projector::build_full_rank(4, Some(&w), b_mat.as_ref(), None)
            .map_err(err_s)?;
        let s = 2.0_f64.powi(y_exp);
        let y = vec![s, s, -2.0 * s, 0.0];
        let (yp, d) = p.project_certified(&y).map_err(err_s)?;
        cert_cases.push(CertCase {
            require_finite: true,
            weights: w,
            basis: b_mat,
            y,
            y_perp: yp.as_slice().to_vec(),
            delta: d.as_slice().to_vec(),
        });
    }

    // D. Extreme weights w = 2^-970 (eps_rk underflow) & w = 2^+-1022 & wide w = [2^1020; 16, 2^-1020].
    {
        let w970 = vec![2.0_f64.powi(-970); 8];
        let b970 = Mat::from_fn(8, 2, |i, j| {
            if j == 0 {
                (i + 1) as f64
            } else {
                (i + 1) as f64 + 2.0_f64.powi(-25) * if i % 2 == 0 { 1.0 } else { -1.0 }
            }
        });
        let p = CertifiedMgs2Projector::build_full_rank(8, Some(&w970), b970.as_ref(), Some(1e-12))
            .map_err(err_s)?;
        let y: Vec<f64> = (0..8).map(|i| 1.5 * b970[(i, 0)] - b970[(i, 1)]).collect();
        let (yp, d) = p.project_certified(&y).map_err(err_s)?;
        cert_cases.push(CertCase {
            require_finite: true,
            weights: w970,
            basis: b970,
            y,
            y_perp: yp.as_slice().to_vec(),
            delta: d.as_slice().to_vec(),
        });
    }
    for w_exp in [-1022_i32, 1022_i32] {
        let w = vec![2.0_f64.powi(w_exp); 4];
        let b_mat = Mat::from_col_major_slice(&[1.0, 0.0, 0.0, 0.0, 1.0, 0.25, 0.0, 0.0], 4, 2)
            .map_err(err_s)?;
        let p = CertifiedMgs2Projector::build_full_rank(4, Some(&w), b_mat.as_ref(), None)
            .map_err(err_s)?;
        if !p.r_inv_norm_bound().is_finite() || p.r_inv_norm_bound() <= 0.0 {
            return Err(format!(
                "extreme weight 2^{w_exp} omega_r not finite positive"
            ));
        }
        let y = vec![2.0, -1.0, 0.5, 3.0];
        let (yp, d) = p.project_certified(&y).map_err(err_s)?;
        cert_cases.push(CertCase {
            require_finite: true,
            weights: w,
            basis: b_mat,
            y,
            y_perp: yp.as_slice().to_vec(),
            delta: d.as_slice().to_vec(),
        });
    }
    {
        let mut w_wide = vec![2.0_f64.powi(1020); 17];
        w_wide[16] = 2.0_f64.powi(-1020);
        let b_wide = Mat::from_fn(17, 2, |i, j| if j == 0 { 1.0 } else { (i as f64) - 8.0 });
        let p = CertifiedMgs2Projector::build_full_rank(17, Some(&w_wide), b_wide.as_ref(), None)
            .map_err(err_s)?;
        let y: Vec<f64> = (0..17).map(|i| ((i + 1) as f64) * 0.25).collect();
        let (yp, d) = p.project_certified(&y).map_err(err_s)?;
        cert_cases.push(CertCase {
            require_finite: true,
            weights: w_wide,
            basis: b_wide,
            y,
            y_perp: yp.as_slice().to_vec(),
            delta: d.as_slice().to_vec(),
        });
    }

    // E. Subnormal boundary y = 2^-1022 * [1, 2, 3, 4, 5] (exact-in-span).
    {
        let b_sub = Mat::from_col_major_slice(&[1.0, 2.0, 3.0, 4.0, 5.0], 5, 1).map_err(err_s)?;
        let p = CertifiedMgs2Projector::build_full_rank(5, None, b_sub.as_ref(), None)
            .map_err(err_s)?;
        let y: Vec<f64> = (1..=5).map(|k| (k as f64) * f64::MIN_POSITIVE).collect();
        let (yp, d) = p.project_certified(&y).map_err(err_s)?;
        cert_cases.push(CertCase {
            require_finite: true,
            weights: vec![1.0; 5],
            basis: b_sub,
            y,
            y_perp: yp.as_slice().to_vec(),
            delta: d.as_slice().to_vec(),
        });
    }

    push_u64(payload, cert_cases.len() as u64);
    for case in cert_cases {
        push_u64(payload, u64::from(case.require_finite));
        push_f64_slice(payload, &case.weights);
        push_mat(payload, case.basis.as_ref());
        push_f64_slice(payload, &case.y);
        push_f64_slice(payload, &case.y_perp);
        push_f64_slice(payload, &case.delta);
    }
    Ok(())
}

fn check_core_blas_and_solvers_extreme_scale(payload: &mut Vec<u8>) -> Result<(), String> {
    let err_s = |e: linearspan::Error| e.to_string();

    // 1. Complex64::div extreme-scale cases verified in 110-digit Decimal.
    let cdiv_cases = [
        (Complex64::new(1e308, 0.0), Complex64::new(1e308, 1e308)),
        (Complex64::new(1e308, 1e308), Complex64::new(1e308, 1e308)),
        (Complex64::new(1.0, 1.0), Complex64::new(1e308, 1e308)),
        (Complex64::new(0.0, 1e-200), Complex64::new(1e-100, 1e-250)),
        (Complex64::new(0.0, 1e-200), Complex64::new(1e-250, 1e-100)),
        (
            Complex64::new(1e-300, 1e-300),
            Complex64::new(1e-300, 1e-300),
        ),
    ];
    push_u64(payload, cdiv_cases.len() as u64);
    for (a, b) in cdiv_cases {
        let q = a / b;
        push_f64(payload, a.re);
        push_f64(payload, a.im);
        push_f64(payload, b.re);
        push_f64(payload, b.im);
        push_f64(payload, q.re);
        push_f64(payload, q.im);
    }

    // 2. Householder, Givens, l2_norm, frobenius_norm at 1e-200 / 2^-500 and 1e+200 / 2^401.
    {
        let mut x_hh = [2.0_f64.powi(401), 1.5 * 2.0_f64.powi(-500)];
        let (beta, _tau) = ls_blas::householder_reflector(&mut x_hh);
        let want_v1 = 1.5 * 2.0_f64.powi(-902);
        if !beta.is_finite() || (x_hh[1] / want_v1 - 1.0).abs() > 4.0 * f64::EPSILON {
            return Err(format!(
                "householder_reflector tail mismatch: got {:e}",
                x_hh[1]
            ));
        }
        for s in [1e-200_f64, 1e200_f64] {
            let (c, sn, r) = ls_blas::givens_rotation(3.0 * s, 4.0 * s);
            if !c.is_finite() || !sn.is_finite() || (r / (5.0 * s) - 1.0).abs() > 1e-14 {
                return Err(format!("givens_rotation failed at scale {s:e}"));
            }
            let nrm = l2_norm(&[3.0 * s, 4.0 * s]);
            if (nrm / (5.0 * s) - 1.0).abs() > 1e-14 {
                return Err(format!("l2_norm failed at scale {s:e}"));
            }
            let mat =
                Mat::from_col_major_slice(&[3.0 * s, 4.0 * s, 0.0, 0.0], 2, 2).map_err(err_s)?;
            let fnrm = frobenius_norm(mat.as_ref()).map_err(err_s)?;
            if (fnrm / (5.0 * s) - 1.0).abs() > 1e-14 {
                return Err(format!("frobenius_norm failed at scale {s:e}"));
            }
        }
    }

    // 3. Scale-invariant linear solves & projections across 1e-200 and 1e+200 (both A and RHS scaled).
    let mut solve_checks: Vec<(Vec<f64>, Vec<f64>, f64)> = Vec::new();
    let n = 16_usize;
    let spd_base = gen_spd(n, 6310);
    let rect_base = gen_dense(24, 12, 6311);
    let x_true = gen_col(n, 6312);
    let x_ls_true = gen_col(12, 6313);
    let b_spd_base = ls_blas::gemv(spd_base.as_ref(), x_true.as_slice()).map_err(err_s)?;
    let b_ls_base = ls_blas::gemv(rect_base.as_ref(), x_ls_true.as_slice()).map_err(err_s)?;

    let mut ws = Workspace::new();

    for scale in [1e-200_f64, 1e200_f64] {
        // 3a. WeightedOrthogonalProjector (batch + incremental append + single/multi-RHS)
        let m_p = 32_usize;
        let k_p = 4_usize;
        let b_p_base = gen_dense(m_p, k_p, 6320);
        let y_p_base = gen_col(m_p, 6321);
        let y_m_base = gen_dense(m_p, 2, 6322);
        let p_ref = WeightedOrthogonalProjector::build(
            m_p,
            IndicatorSubspace::Constant,
            None,
            b_p_base.as_ref(),
            None,
        )
        .map_err(err_s)?;
        let yp_ref = p_ref.project(y_p_base.as_slice()).map_err(err_s)?;

        let b_p_s = Mat::from_fn(m_p, k_p, |i, j| b_p_base[(i, j)] * scale);
        let y_p_s: Vec<f64> = y_p_base.as_slice().iter().map(|&v| v * scale).collect();
        let y_m_s = Mat::from_fn(m_p, 2, |i, j| y_m_base[(i, j)] * scale);
        let p_b = WeightedOrthogonalProjector::build(
            m_p,
            IndicatorSubspace::Constant,
            None,
            b_p_s.as_ref(),
            None,
        )
        .map_err(err_s)?;
        let p_fr = WeightedOrthogonalProjector::build_full_rank(
            m_p,
            IndicatorSubspace::Constant,
            None,
            b_p_s.as_ref(),
            None,
        )
        .map_err(err_s)?;
        let mut p_inc = WeightedOrthogonalProjector::with_capacity(
            m_p,
            IndicatorSubspace::Constant,
            None,
            k_p,
            None,
        )
        .map_err(err_s)?;
        let wop_ws_b = WeightedOrthogonalProjector::append_col_workspace_bytes(m_p, k_p)
            .map_err(err_s)?
            .max(p_b.workspace_bytes())
            .max(p_b.project_mat_workspace_bytes(2).map_err(err_s)?);
        let mut ws_p = Workspace::with_capacity_bytes(wop_ws_b).map_err(err_s)?;
        for j in 0..k_p {
            let col: Vec<f64> = (0..m_p).map(|i| b_p_s[(i, j)]).collect();
            let ok = if j % 2 == 0 {
                p_inc.append_col_in_place(&col, &mut ws_p).map_err(err_s)?
            } else {
                p_inc
                    .append_col_in_place_with_frame(&col, ws_p.scope())
                    .map_err(err_s)?
            };
            if !ok {
                return Err(format!(
                    "WeightedOrthogonalProjector scale {scale:e} col {j} rejected"
                ));
            }
        }
        let yp_s = p_b.project(&y_p_s).map_err(err_s)?;
        let mut yp_ip = y_p_s.clone();
        p_inc
            .project_in_place(&mut yp_ip, &mut ws_p)
            .map_err(err_s)?;
        let mut yp_fr = y_p_s.clone();
        p_fr.project_in_place_with_frame(&mut yp_fr, ws_p.scope())
            .map_err(err_s)?;
        let ym_s = p_b.project_mat(y_m_s.as_ref()).map_err(err_s)?;
        let (mut ym_into, mut ym_fr) = (Mat::zeros(m_p, 2), Mat::zeros(m_p, 2));
        p_inc
            .project_mat_into(y_m_s.as_ref(), ym_into.as_mut(), &mut ws_p)
            .map_err(err_s)?;
        p_fr.project_mat_into_with_frame(y_m_s.as_ref(), ym_fr.as_mut(), ws_p.scope())
            .map_err(err_s)?;
        for i in 0..m_p {
            if yp_ip[i].to_bits() != yp_s[i].to_bits()
                || yp_fr[i].to_bits() != yp_s[i].to_bits()
                || ym_into[(i, 0)].to_bits() != ym_s[(i, 0)].to_bits()
                || ym_fr[(i, 0)].to_bits() != ym_s[(i, 0)].to_bits()
            {
                return Err(format!(
                    "WeightedOrthogonalProjector 0-ULP mismatch at {scale:e}"
                ));
            }
        }
        let yp_ref_scaled: Vec<f64> = yp_ref.as_slice().iter().map(|&v| v * scale).collect();
        solve_checks.push((yp_ip, yp_ref_scaled, 1e-12));

        // 3b. Dense EquilibratedCholesky, ColPivQr, UnpivotedQr, ThinSvd (scaled A & scaled b)
        let spd_s = Mat::from_fn(n, n, |i, j| spd_base[(i, j)] * scale);
        let b_spd_s: Vec<f64> = b_spd_base.as_slice().iter().map(|&v| v * scale).collect();
        let eq_c = EquilibratedCholesky::factor(spd_s.as_ref()).map_err(err_s)?;
        let x_eq = eq_c
            .solve(linearspan::ColRef::from_slice(&b_spd_s))
            .map_err(err_s)?;
        let mut x_eq_into = vec![0.0; n];
        eq_c.solve_into(
            linearspan::ColRef::from_slice(&b_spd_s),
            linearspan::ColMut::from_slice_mut(&mut x_eq_into),
        )
        .map_err(err_s)?;
        solve_checks.push((x_eq.as_slice().to_vec(), x_true.as_slice().to_vec(), 1e-12));
        solve_checks.push((x_eq_into, x_true.as_slice().to_vec(), 1e-12));

        let rect_s = Mat::from_fn(24, 12, |i, j| rect_base[(i, j)] * scale);
        let b_ls_s: Vec<f64> = b_ls_base.as_slice().iter().map(|&v| v * scale).collect();
        let qr_p = ColPivQr::factor(rect_s.as_ref()).map_err(err_s)?;
        let qr_eq = ColPivQr::factor_equilibrated(rect_s.as_ref()).map_err(err_s)?;
        let qr_u = UnpivotedQr::factor(rect_s.as_ref()).map_err(err_s)?;
        let svd = ThinSvd::factor_thin(rect_s.as_ref()).map_err(err_s)?;
        solve_checks.push((
            qr_p.solve_ls(linearspan::ColRef::from_slice(&b_ls_s))
                .map_err(err_s)?
                .as_slice()
                .to_vec(),
            x_ls_true.as_slice().to_vec(),
            1e-11,
        ));
        solve_checks.push((
            qr_eq
                .solve_ls(linearspan::ColRef::from_slice(&b_ls_s))
                .map_err(err_s)?
                .as_slice()
                .to_vec(),
            x_ls_true.as_slice().to_vec(),
            1e-11,
        ));
        let q_u = qr_u.q_cols(0..12).map_err(err_s)?;
        for j in 0..12 {
            let mut nrm_sq = 0.0_f64;
            for i in 0..24 {
                nrm_sq += q_u[(i, j)] * q_u[(i, j)];
            }
            if (nrm_sq - 1.0).abs() > 1e-12 {
                return Err(format!(
                    "UnpivotedQr::q_cols scale {scale:e} col {j} norm^2={nrm_sq}"
                ));
            }
        }
        solve_checks.push((
            svd.solve_ls(linearspan::ColRef::from_slice(&b_ls_s), None)
                .map_err(err_s)?
                .as_slice()
                .to_vec(),
            x_ls_true.as_slice().to_vec(),
            1e-11,
        ));

        // 3c. BandedCholesky, banded_spd_trace_ainv_b, SparseCholesky, sparse_spd_trace_ainv_b, PCG
        let m_sp = 16_usize;
        let d0 = vec![4.0 * scale; m_sp];
        let d1 = vec![-scale; m_sp - 1];
        let bc = BandedCholesky::factor(&[&d0, &d1]).map_err(err_s)?;
        let x_sp_true: Vec<f64> = (0..m_sp).map(|i| 1.0 + 0.1 * (i as f64)).collect();
        let b_sp: Vec<f64> = (0..m_sp)
            .map(|i| {
                let mut v = 4.0 * scale * x_sp_true[i];
                if i > 0 {
                    v -= scale * x_sp_true[i - 1];
                }
                if i + 1 < m_sp {
                    v -= scale * x_sp_true[i + 1];
                }
                v
            })
            .collect();
        let x_bc = bc.solve(&b_sp).map_err(err_s)?;
        let mut x_bc_into = vec![0.0; m_sp];
        bc.solve_into(&b_sp, &mut x_bc_into).map_err(err_s)?;
        let mut x_bc_ref = vec![0.0; m_sp];
        bc.solve_refined_into(&[&d0, &d1], &b_sp, &mut x_bc_ref, &mut ws)
            .map_err(err_s)?;
        solve_checks.push((x_bc, x_sp_true.clone(), 1e-11));
        solve_checks.push((x_bc_into, x_sp_true.clone(), 1e-11));
        solve_checks.push((x_bc_ref, x_sp_true.clone(), 1e-11));
        let tr_bc = banded_spd_trace_ainv_b(&bc, &[&d0, &d1]).map_err(err_s)?;
        if (tr_bc - m_sp as f64).abs() > 1e-11 * (m_sp as f64) {
            return Err(format!(
                "banded_spd_trace_ainv_b scale {scale:e}: got {tr_bc}"
            ));
        }

        // Build matching CSC tridiagonal matrix.
        let mut triplets = Vec::new();
        for i in 0..m_sp {
            triplets.push((i, i, 4.0 * scale));
            if i + 1 < m_sp {
                triplets.push((i + 1, i, -scale));
                triplets.push((i, i + 1, -scale));
            }
        }
        let csc = CscMat::from_triplets(m_sp, m_sp, &triplets).map_err(err_s)?;
        let sc = SparseCholesky::factor(&csc).map_err(err_s)?;
        let x_sc = sc.solve(&b_sp).map_err(err_s)?;
        let mut x_sc_into = vec![0.0; m_sp];
        let mut sc_work = vec![0.0; m_sp];
        sc.solve_into(&b_sp, &mut x_sc_into, &mut sc_work)
            .map_err(err_s)?;
        solve_checks.push((x_sc, x_sp_true.clone(), 1e-11));
        solve_checks.push((x_sc_into, x_sp_true.clone(), 1e-11));
        let tr_sc = sparse_spd_trace_ainv_b(&sc, csc.as_view()).map_err(err_s)?;
        if (tr_sc - m_sp as f64).abs() > 1e-11 * (m_sp as f64) {
            return Err(format!(
                "sparse_spd_trace_ainv_b scale {scale:e}: got {tr_sc}"
            ));
        }

        let mut x_cg = vec![0.0; m_sp];
        let _ = solve_spd_cg_into(csc.as_view(), &b_sp, &mut x_cg, 1e-12, 200, &mut ws)
            .map_err(err_s)?;
        solve_checks.push((x_cg, x_sp_true.clone(), 1e-10));

        let mut x_op = vec![0.0; m_sp];
        let _ = solve_spd_cg_op_into(
            m_sp,
            |v, av| {
                for i in 0..m_sp {
                    let mut acc = (4.0 * scale) * v[i];
                    if i > 0 {
                        acc -= scale * v[i - 1];
                    }
                    if i + 1 < m_sp {
                        acc -= scale * v[i + 1];
                    }
                    av[i] = acc;
                }
                Ok(())
            },
            |r_v, z_v| {
                let inv_d = 0.25 / scale;
                for (zi, &ri) in z_v.iter_mut().zip(r_v) {
                    *zi = inv_d * ri;
                }
                Ok(())
            },
            &b_sp,
            &mut x_op,
            1e-12,
            200,
            &mut ws,
        )
        .map_err(err_s)?;
        solve_checks.push((x_op, x_sp_true.clone(), 1e-10));

        let mut x_unp = vec![0.0; m_sp];
        let _ = solve_spd_cg_op_unpreconditioned_into(
            m_sp,
            |v, av| {
                for i in 0..m_sp {
                    let mut acc = (4.0 * scale) * v[i];
                    if i > 0 {
                        acc -= scale * v[i - 1];
                    }
                    if i + 1 < m_sp {
                        acc -= scale * v[i + 1];
                    }
                    av[i] = acc;
                }
                Ok(())
            },
            &b_sp,
            &mut x_unp,
            1e-12,
            200,
            &mut ws,
        )
        .map_err(err_s)?;
        solve_checks.push((x_unp, x_sp_true, 1e-10));
    }

    // 4. Banded tiny off-diagonal trace & SymEig wide-spectrum 2^-1022..2^1023 Cuppen D&C.
    {
        let bc_tiny = BandedCholesky::factor(&[&[1.0, 1.0], &[1e-200]]).map_err(err_s)?;
        let tr_tiny = banded_spd_trace_ainv_b(&bc_tiny, &[&[1.0, 1.0]]).map_err(err_s)?;
        if (tr_tiny - 2.0).abs() > 1e-15 {
            return Err(format!("banded tiny off-diag trace mismatch: {tr_tiny}"));
        }

        // 4a. Unrepresentable true eigenvalue (~2^-2045) must fail closed with NumericalInstability.
        let n_uf = 40_usize;
        let huge = 2.0_f64.powi(1023);
        let mut a_uf = Mat::zeros(n_uf, n_uf);
        for i in 0..(n_uf - 1) {
            let val = if i == 0 {
                f64::MIN_POSITIVE
            } else if i == n_uf / 2 - 1 {
                huge
            } else {
                1.0
            };
            a_uf[(i, i + 1)] = val;
            a_uf[(i + 1, i)] = val;
        }
        if !matches!(
            SymEig::factor(a_uf.as_ref()),
            Err(linearspan::Error::NumericalInstability { .. })
        ) {
            return Err("SymEig failed to reject unrepresentable ~2^-2045 eigenvalue".into());
        }

        // 4b. Representable wide-spectrum tridiagonal spanning 2^-1022 .. +-2^1023 (both
        //     SymEig::factor and SymEig::eigenvalues_only) + n=130 Cuppen D&C merge at beta=2^1023.
        let n_wide = 40_usize;
        let mut a_wide = Mat::zeros(n_wide, n_wide);
        a_wide[(0, 0)] = f64::MIN_POSITIVE;
        for i in 1..n_wide {
            a_wide[(i, i)] = 4.0;
        }
        for i in 1..(n_wide - 1) {
            let val = if i == n_wide / 2 - 1 { huge } else { 1.0 };
            a_wide[(i, i + 1)] = val;
            a_wide[(i + 1, i)] = val;
        }
        let eig = SymEig::factor(a_wide.as_ref()).map_err(err_s)?;
        let vals = SymEig::eigenvalues_only(a_wide.as_ref()).map_err(err_s)?;
        if (eig.eigenvalues()[0] + huge).abs() > 1e-13 * huge
            || eig.eigenvalues()[1] != f64::MIN_POSITIVE
            || (eig.eigenvalues()[n_wide - 1] - huge).abs() > 1e-13 * huge
            || (vals[0] + huge).abs() > 1e-13 * huge
            || vals[1] != f64::MIN_POSITIVE
            || (vals[n_wide - 1] - huge).abs() > 1e-13 * huge
        {
            return Err("SymEig wide-spectrum 2^-1022..2^1023 eigenvalues inaccurate".into());
        }

        // 4c. Cuppen D&C path (n = 130 >= SYMEIG_DC_THRESHOLD):
        //     - beta = 2^1023 with O(1) neighbors (exact extremal modes +-2^1023),
        //     - opposite polarity at 1e-200 checked for scale-invariance against scale=1.0.
        {
            let n_dc = 130_usize;
            let mut a_huge = Mat::zeros(n_dc, n_dc);
            for i in 0..(n_dc - 1) {
                let val = if i == n_dc / 2 - 1 { huge } else { 1.0 };
                a_huge[(i, i + 1)] = val;
                a_huge[(i + 1, i)] = val;
            }
            let eig_h = SymEig::factor(a_huge.as_ref()).map_err(err_s)?;
            let vals_h = SymEig::eigenvalues_only(a_huge.as_ref()).map_err(err_s)?;
            if !eig_h.eigenvalues().iter().all(|v| v.is_finite())
                || !vals_h.iter().all(|v| v.is_finite())
                || (eig_h.eigenvalues()[0] + huge).abs() > 1e-12 * huge
                || (eig_h.eigenvalues()[n_dc - 1] - huge).abs() > 1e-12 * huge
                || (vals_h[0] + huge).abs() > 1e-12 * huge
                || (vals_h[n_dc - 1] - huge).abs() > 1e-12 * huge
            {
                return Err("SymEig D&C n=130 failed at beta=2^1023".into());
            }

            let mut a_unit = Mat::zeros(n_dc, n_dc);
            let mut a_tiny = Mat::zeros(n_dc, n_dc);
            let s_tiny = 1e-200_f64;
            for i in 0..(n_dc - 1) {
                let v = if i == n_dc / 2 - 1 { 1.0 } else { 0.25 };
                a_unit[(i, i + 1)] = v;
                a_unit[(i + 1, i)] = v;
                a_tiny[(i, i + 1)] = v * s_tiny;
                a_tiny[(i + 1, i)] = v * s_tiny;
            }
            let ref_vals = SymEig::eigenvalues_only(a_unit.as_ref()).map_err(err_s)?;
            let eig_t = SymEig::factor(a_tiny.as_ref()).map_err(err_s)?;
            let vals_t = SymEig::eigenvalues_only(a_tiny.as_ref()).map_err(err_s)?;
            for k in 0..n_dc {
                let want = ref_vals[k] * s_tiny;
                if (eig_t.eigenvalues()[k] - want).abs() > 1e-12 * s_tiny
                    || (vals_t[k] - want).abs() > 1e-12 * s_tiny
                {
                    return Err(format!(
                        "SymEig D&C n=130 scale 1e-200 mismatch at mode {k}"
                    ));
                }
            }
        }
    }

    push_u64(payload, solve_checks.len() as u64);
    for (got, want, tol) in solve_checks {
        push_f64_slice(payload, &got);
        push_f64_slice(payload, &want);
        push_f64(payload, tol);
    }
    Ok(())
}

/// Run the dual-polarity extreme-scale (`<= 1e-160` and `>= 1e+160`) adversarial Decimal/SciPy
/// oracle suite across all 508 tracked public numerical APIs across all 6 production crates.
pub(crate) fn run_extreme_scale_oracles() -> Result<(), String> {
    let mut payload = Vec::new();
    check_certified_mgs2_extreme_scale(&mut payload)?;
    check_core_blas_and_solvers_extreme_scale(&mut payload)?;
    core_ops::check_core_extreme_scale()?;
    blas::check_blas_extreme_scale()?;
    dense_factor::check_dense_factor_extreme_scale()?;
    dense_spectral::check_dense_spectral_extreme_scale()?;
    sparse_fft_vml::check_sparse_fft_vml_extreme_scale()?;
    super::run_python_oracle(
        EXTREME_SCALE_ORACLE_PY,
        &payload,
        "Extreme-scale adversarial Decimal oracle",
    )
}
