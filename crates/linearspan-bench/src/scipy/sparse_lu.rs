//! Independent `scipy.sparse.linalg.splu` and dense `linearspan::Lu` differential oracle
//! for Issue #56 (`ColamdOrder`, `SymbolicSparseLu`, `SparseLu`).
//!
//! Verifies:
//! - General nonsymmetric CSC matrices (random sparse, banded convection-diffusion,
//!   zero-diagonal arrowhead/hub, and permutation matrices) against both dense `Lu` and
//!   `scipy.sparse.linalg.splu`.
//! - Asymmetric row-standardized directed $k$-NN operators $I - \rho W$ across
//!   $N \in \{64, 512, 2000\}$ and multiple $\rho$ values reusing one `SymbolicSparseLu`
//!   via `SparseLu::factor_with_symbolic` and `SparseLu::refactor_into`.
//! - Extreme $10^{\pm 200}$ binary-equilibrated scales.
//! - Singular / rank-deficient negative controls (including $\rho = 1$ on row-standardized
//!   directed $k$-NN graphs and structurally singular matrices returning
//!   `Error::SingularMatrix`, plus fail-closed invalidation & recovery of `refactor_into`).

use linearspan::{
    Col, CscMat, CscView, Error, Lu, Mat, SparseLu, SymbolicSparseLu, Workspace, colamd_order,
    colamd_order_csc, l2_norm, spmv_csc, spmv_t_csc_into,
};

use crate::data::{Rng, gen_col, gen_dense, rel_frob_diff_ls, rel_vec_diff};
use crate::sparse_bench::build_directed_knn_i_minus_rho_w;

const RESIDUAL_TOL: f64 = 1e-12;
const LOGDET_TOL: f64 = 1e-12;

fn push_u64(buf: &mut Vec<u8>, v: u64) {
    buf.extend_from_slice(&v.to_le_bytes());
}

fn push_i64(buf: &mut Vec<u8>, v: i64) {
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

fn push_mat_row_major(buf: &mut Vec<u8>, m: &Mat<f64>) {
    push_u64(buf, m.nrows() as u64);
    push_u64(buf, m.ncols() as u64);
    for r in 0..m.nrows() {
        for c in 0..m.ncols() {
            buf.extend_from_slice(&m[(r, c)].to_le_bytes());
        }
    }
}

fn push_csc(buf: &mut Vec<u8>, a: CscView<'_, f64>) {
    push_u64(buf, a.nrows() as u64);
    push_u64(buf, a.ncols() as u64);
    push_u64(buf, a.nnz() as u64);
    for &p in a.col_ptr() {
        push_u64(buf, p as u64);
    }
    for &r in a.row_idx() {
        push_u64(buf, r as u64);
    }
    for &v in a.values() {
        push_f64(buf, v);
    }
}

fn rel_residual_csc(a: CscView<'_, f64>, x: &[f64], b: &[f64]) -> Result<f64, String> {
    let ax = spmv_csc(a, x).map_err(|e| format!("spmv_csc: {e}"))?;
    let diff: Vec<f64> = ax.iter().zip(b).map(|(u, v)| u - v).collect();
    let denom = l2_norm(b).max(1e-300);
    Ok(l2_norm(&diff) / denom)
}

fn rel_residual_t_csc(a: CscView<'_, f64>, x: &[f64], b: &[f64]) -> Result<f64, String> {
    let mut atx = vec![0.0_f64; a.ncols()];
    spmv_t_csc_into(a, x, &mut atx).map_err(|e| format!("spmv_t_csc_into: {e}"))?;
    let diff: Vec<f64> = atx.iter().zip(b).map(|(u, v)| u - v).collect();
    let denom = l2_norm(b).max(1e-300);
    Ok(l2_norm(&diff) / denom)
}

fn rel_residual_mat_csc(a: CscView<'_, f64>, x: &Mat<f64>, b: &Mat<f64>) -> Result<f64, String> {
    let n = a.nrows();
    let k = b.ncols();
    let mut worst = 0.0_f64;
    let mut col_x = vec![0.0_f64; n];
    let mut col_b = vec![0.0_f64; n];
    for c in 0..k {
        for r in 0..n {
            col_x[r] = x[(r, c)];
            col_b[r] = b[(r, c)];
        }
        let r_err = rel_residual_csc(a, &col_x, &col_b)?;
        worst = worst.max(r_err);
    }
    Ok(worst)
}

fn rel_or_abs_scalar(actual: f64, expected: f64) -> f64 {
    if !actual.is_finite() || !expected.is_finite() {
        return f64::INFINITY;
    }
    (actual - expected).abs() / expected.abs().max(1.0)
}

struct CaseRhs<'a> {
    b: &'a [f64],
    bt: &'a [f64],
    b_mat: &'a Mat<f64>,
}

struct CaseSol<'a> {
    x: &'a [f64],
    xt: &'a [f64],
    x_mat: &'a Mat<f64>,
}

fn check_against_dense_lu(
    label: &str,
    a: &CscMat,
    lu: &SparseLu,
    rhs: CaseRhs<'_>,
    sol: CaseSol<'_>,
) -> Result<(), String> {
    let n = a.nrows();
    let dense_row = a
        .to_dense_row_major()
        .map_err(|e| format!("{label} to_dense_row_major: {e}"))?;
    let a_dense = Mat::from_fn(n, n, |i, j| dense_row[i * n + j]);
    let at_dense = Mat::from_fn(n, n, |i, j| dense_row[j * n + i]);

    let dense_lu = Lu::factor(a_dense.as_ref()).map_err(|e| format!("{label} dense Lu: {e}"))?;
    let dense_lut =
        Lu::factor(at_dense.as_ref()).map_err(|e| format!("{label} dense Lu(A^T): {e}"))?;

    let b_col = Col::from_slice(rhs.b);
    let bt_col = Col::from_slice(rhs.bt);
    let x_ref = dense_lu
        .solve(b_col.as_ref())
        .map_err(|e| format!("{label} dense solve: {e}"))?;
    let xt_ref = dense_lut
        .solve(bt_col.as_ref())
        .map_err(|e| format!("{label} dense solve(A^T): {e}"))?;
    let x_mat_ref = dense_lu
        .solve_mat(rhs.b_mat.as_ref())
        .map_err(|e| format!("{label} dense solve_mat: {e}"))?;

    let e_x = rel_vec_diff(sol.x, x_ref.as_slice());
    let e_xt = rel_vec_diff(sol.xt, xt_ref.as_slice());
    let e_xm = rel_frob_diff_ls(sol.x_mat.as_ref(), x_mat_ref.as_ref());
    let (ref_sign_f, ref_log_abs) = dense_lu.log_abs_det();
    let ref_sign = if ref_sign_f >= 0.0 { 1_i8 } else { -1_i8 };
    let e_ld = rel_or_abs_scalar(lu.log_abs_det(), ref_log_abs);

    if !e_x.is_finite() || e_x > RESIDUAL_TOL {
        return Err(format!("{label}: solve vs dense Lu err {e_x:.3e}"));
    }
    if !e_xt.is_finite() || e_xt > RESIDUAL_TOL {
        return Err(format!(
            "{label}: solve_transpose vs dense Lu err {e_xt:.3e}"
        ));
    }
    if !e_xm.is_finite() || e_xm > RESIDUAL_TOL {
        return Err(format!("{label}: solve_mat vs dense Lu err {e_xm:.3e}"));
    }
    if !e_ld.is_finite() || e_ld > LOGDET_TOL {
        return Err(format!(
            "{label}: log_abs_det vs dense Lu err {e_ld:.3e} (got={}, ref={ref_log_abs})",
            lu.log_abs_det()
        ));
    }
    if lu.det_sign() != ref_sign {
        return Err(format!(
            "{label}: det_sign mismatch vs dense Lu (got={}, ref={ref_sign})",
            lu.det_sign()
        ));
    }
    Ok(())
}

fn build_random_nonsymmetric_csc(n: usize, seed: u64) -> Result<CscMat, String> {
    let mut rng = Rng::new(seed);
    let mut triplets = Vec::with_capacity(n * 8);
    for j in 0..n {
        let diag_sign = if (j & 1) == 0 { 1.0 } else { -1.0 };
        triplets.push((j, j, diag_sign * (4.5 + rng.next_sym().abs())));
        for k in 0..6_usize {
            let r = ((rng.next_u64() as usize).wrapping_add(k * 7)) % n;
            if r != j {
                triplets.push((r, j, 0.35 * rng.next_sym()));
            }
        }
    }
    CscMat::from_triplets(n, n, &triplets).map_err(|e| format!("random CSC: {e}"))
}

fn build_banded_convection_csc(n: usize) -> Result<CscMat, String> {
    let mut triplets = Vec::with_capacity(5 * n);
    for i in 0..n {
        triplets.push((i, i, 5.2 + 0.01 * ((i % 11) as f64)));
        if i + 1 < n {
            triplets.push((i, i + 1, -1.35));
            triplets.push((i + 1, i, -0.65));
        }
        if i + 2 < n {
            triplets.push((i, i + 2, 0.42));
            triplets.push((i + 2, i, -0.18));
        }
    }
    CscMat::from_triplets(n, n, &triplets).map_err(|e| format!("banded convection CSC: {e}"))
}

fn build_arrowhead_zero_diag_csc(n: usize) -> Result<CscMat, String> {
    // Nonsymmetric arrowhead with A[0, 0] = 0.0 to force off-diagonal pivoting and dense hub
    // deferral in COLAMD.
    let mut triplets = Vec::with_capacity(3 * n);
    for i in 1..n {
        let d = if i % 3 == 0 { -3.2 } else { 3.5 } + 0.02 * (i as f64);
        triplets.push((i, i, d));
        triplets.push((0, i, 0.75 + 0.03 * ((i % 5) as f64)));
        triplets.push((i, 0, -0.45 - 0.02 * ((i % 7) as f64)));
    }
    // Add an asymmetric tridiagonal chain on 1..n so Schur complement stays nonsymmetric.
    for i in 1..(n - 1) {
        triplets.push((i, i + 1, 0.25));
        triplets.push((i + 1, i, -0.12));
    }
    CscMat::from_triplets(n, n, &triplets).map_err(|e| format!("arrowhead CSC: {e}"))
}

fn build_permutation_csc(n: usize) -> Result<CscMat, String> {
    // Cyclic shift + single transposition to exercise exact zero-diagonal pivoting and sign parity.
    let mut perm: Vec<usize> = (0..n).map(|i| (i + 3) % n).collect();
    if n >= 4 {
        perm.swap(0, 1);
    }
    let triplets: Vec<(usize, usize, f64)> = perm
        .iter()
        .enumerate()
        .map(|(j, &row)| (row, j, if j % 4 == 0 { -1.0 } else { 1.0 }))
        .collect();
    CscMat::from_triplets(n, n, &triplets).map_err(|e| format!("permutation CSC: {e}"))
}

fn verify_negative_controls() -> Result<(), String> {
    let mut ws = Workspace::new();

    // 1. Row-standardized directed k-NN matrix I - W at rho = 1.0 is exactly rank-deficient:
    //    (I - W) * 1 == 0.
    for (k_nn, seed) in [(5_usize, 6601_u64), (6, 6602)] {
        let (singular_mat, _) = build_directed_knn_i_minus_rho_w(64, k_nn, 1.0, seed)?;
        match SparseLu::factor(&singular_mat) {
            Err(Error::SingularMatrix { .. }) => {}
            other => {
                return Err(format!(
                    "expected Error::SingularMatrix for I - W (rho=1, k={k_nn}), got {other:?}"
                ));
            }
        }

        // Also test fail-closed invalidation & recovery through refactor_into on the same pattern.
        let (reg_mat, _) = build_directed_knn_i_minus_rho_w(64, k_nn, 0.55, seed)?;
        let sym = SymbolicSparseLu::analyze(&reg_mat).map_err(|e| e.to_string())?;
        let mut lu = SparseLu::factor_with_symbolic(&sym, reg_mat.as_view(), 0.1, &mut ws)
            .map_err(|e| e.to_string())?;
        match lu.refactor_into(singular_mat.as_view(), 0.1, &mut ws) {
            Err(Error::SingularMatrix { .. }) => {}
            other => {
                return Err(format!(
                    "expected Error::SingularMatrix from refactor_into at rho=1, got {other:?}"
                ));
            }
        }
        if lu.det_sign() != 0 || !lu.log_abs_det().is_nan() {
            return Err("invalidated SparseLu must report det_sign=0 and log_abs_det=NaN".into());
        }
        let b = vec![1.0_f64; 64];
        match lu.solve(&b) {
            Err(Error::InvalidInput { .. }) => {}
            other => {
                return Err(format!(
                    "invalidated SparseLu::solve must fail closed with InvalidInput, got {other:?}"
                ));
            }
        }
        // Recovery with a valid matrix on the same pattern succeeds.
        let (rec_mat, _) = build_directed_knn_i_minus_rho_w(64, k_nn, 0.4, seed)?;
        lu.refactor_into(rec_mat.as_view(), 0.1, &mut ws)
            .map_err(|e| format!("recovery refactor_into failed: {e}"))?;
        let x_rec = lu.solve(&b).map_err(|e| format!("recovered solve: {e}"))?;
        let r_rec = rel_residual_csc(rec_mat.as_view(), &x_rec, &b)?;
        if r_rec > RESIDUAL_TOL {
            return Err(format!("recovered solve residual {r_rec:.3e} > tol"));
        }
    }

    // 2. Structurally singular (zero row and duplicate-column rank-deficient block).
    let zero_row =
        CscMat::from_triplets(4, 4, &[(0, 0, 2.0), (2, 1, 3.0), (3, 2, 4.0), (3, 3, 5.0)])
            .map_err(|e| e.to_string())?;
    if !matches!(
        SparseLu::factor(&zero_row),
        Err(Error::SingularMatrix { .. })
    ) {
        return Err("structurally singular zero-row matrix did not return SingularMatrix".into());
    }
    let rank_def = CscMat::from_triplets(
        3,
        3,
        &[
            (0, 0, 1.0),
            (1, 0, 2.0),
            (0, 1, 2.0),
            (1, 1, 4.0),
            (2, 2, 3.0),
        ],
    )
    .map_err(|e| e.to_string())?;
    if !matches!(
        SparseLu::factor(&rank_def),
        Err(Error::SingularMatrix { .. })
    ) {
        return Err("numerically rank-deficient 3x3 matrix did not return SingularMatrix".into());
    }

    Ok(())
}

fn append_case(
    payload: &mut Vec<u8>,
    label: &str,
    a: &CscMat,
    lu: &SparseLu,
    rhs: CaseRhs<'_>,
    ws: &mut Workspace,
    check_dense: bool,
) -> Result<(), String> {
    let n = a.nrows();
    let nrhs = rhs.b_mat.ncols();

    let x = lu.solve(rhs.b).map_err(|e| format!("{label} solve: {e}"))?;
    let xt = lu
        .solve_transpose(rhs.bt)
        .map_err(|e| format!("{label} solve_transpose: {e}"))?;
    let x_mat = lu
        .solve_mat(rhs.b_mat.as_ref())
        .map_err(|e| format!("{label} solve_mat: {e}"))?;

    // Cross-check *_into entry points against owned solves.
    let mut x_into = vec![0.0_f64; n];
    lu.solve_into(rhs.b, &mut x_into, ws)
        .map_err(|e| format!("{label} solve_into: {e}"))?;
    let mut xt_into = vec![0.0_f64; n];
    lu.solve_transpose_into(rhs.bt, &mut xt_into, ws)
        .map_err(|e| format!("{label} solve_transpose_into: {e}"))?;
    let mut xm_into = Mat::zeros(n, nrhs);
    lu.solve_mat_into(rhs.b_mat.as_ref(), xm_into.as_mut(), ws)
        .map_err(|e| format!("{label} solve_mat_into: {e}"))?;

    if rel_vec_diff(&x, &x_into) > 1e-14
        || rel_vec_diff(&xt, &xt_into) > 1e-14
        || rel_frob_diff_ls(x_mat.as_ref(), xm_into.as_ref()) > 1e-14
    {
        return Err(format!("{label}: owned vs *_into solve mismatch"));
    }

    let res_x = rel_residual_csc(a.as_view(), &x, rhs.b)?;
    let res_xt = rel_residual_t_csc(a.as_view(), &xt, rhs.bt)?;
    let res_xm = rel_residual_mat_csc(a.as_view(), &x_mat, rhs.b_mat)?;
    if !res_x.is_finite() || res_x > RESIDUAL_TOL {
        return Err(format!("{label}: solve residual {res_x:.3e} > tol"));
    }
    if !res_xt.is_finite() || res_xt > RESIDUAL_TOL {
        return Err(format!(
            "{label}: solve_transpose residual {res_xt:.3e} > tol"
        ));
    }
    if !res_xm.is_finite() || res_xm > RESIDUAL_TOL {
        return Err(format!("{label}: solve_mat residual {res_xm:.3e} > tol"));
    }

    if check_dense {
        check_against_dense_lu(
            label,
            a,
            lu,
            CaseRhs {
                b: rhs.b,
                bt: rhs.bt,
                b_mat: rhs.b_mat,
            },
            CaseSol {
                x: &x,
                xt: &xt,
                x_mat: &x_mat,
            },
        )?;
    }

    push_csc(payload, a.as_view());
    push_u64(payload, u64::from(check_dense));
    push_f64_slice(payload, rhs.b);
    push_f64_slice(payload, rhs.bt);
    push_mat_row_major(payload, rhs.b_mat);
    push_f64_slice(payload, &x);
    push_f64_slice(payload, &xt);
    push_mat_row_major(payload, &x_mat);
    push_f64(payload, lu.log_abs_det());
    push_i64(payload, i64::from(lu.det_sign()));
    Ok(())
}

const SPARSE_LU_SCIPY_PY: &str = r#"
import math
import struct
import sys
import numpy as np
from scipy import sparse
from scipy.sparse import linalg as spla

buf = sys.stdin.buffer.read()
pos = 0
RES_TOL = 1e-12
LD_TOL = 1e-12

def read_u64():
    global pos
    (v,) = struct.unpack_from("<Q", buf, pos)
    pos += 8
    return v

def read_i64():
    global pos
    (v,) = struct.unpack_from("<q", buf, pos)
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

def read_csc():
    global pos
    nrows = read_u64()
    ncols = read_u64()
    nnz = read_u64()
    col_ptr = np.frombuffer(buf, dtype="<u8", count=ncols + 1, offset=pos).astype(np.int64, copy=True)
    pos += 8 * (ncols + 1)
    row_idx = np.frombuffer(buf, dtype="<u8", count=nnz, offset=pos).astype(np.int64, copy=True)
    pos += 8 * nnz
    vals = np.frombuffer(buf, dtype="<f8", count=nnz, offset=pos).copy()
    pos += 8 * nnz
    return sparse.csc_matrix((vals, row_idx, col_ptr), shape=(nrows, ncols))

def perm_sign(p):
    n = len(p)
    vis = np.zeros(n, dtype=np.bool_)
    cycles = 0
    for i in range(n):
        if not vis[i]:
            cycles += 1
            cur = i
            while not vis[cur]:
                vis[cur] = True
                cur = int(p[cur])
    return 1 if ((n - cycles) % 2 == 0) else -1

def splu_slogdet(lu):
    u_diag = lu.U.diagonal()
    log_abs = float(np.sum(np.log(np.abs(u_diag))))
    neg_count = int(np.sum(u_diag < 0.0))
    sign = perm_sign(lu.perm_r) * perm_sign(lu.perm_c) * (1 if (neg_count % 2 == 0) else -1)
    return sign, log_abs

def rel_err(got, ref):
    num = float(np.linalg.norm(got - ref))
    den = max(float(np.linalg.norm(ref)), 1e-300)
    return num / den

n_cases = read_u64()
worst_res = 0.0
worst_diff = 0.0
worst_ld = 0.0

for idx in range(n_cases):
    A = read_csc()
    check_dense = bool(read_u64())
    b = read_f64_vec()
    bt = read_f64_vec()
    B = read_mat()
    x_got = read_f64_vec()
    xt_got = read_f64_vec()
    X_got = read_mat()
    ld_got = read_f64()
    sign_got = read_i64()

    lu = spla.splu(A)
    x_ref = lu.solve(b)
    xt_ref = lu.solve(bt, trans="T")
    X_ref = lu.solve(B)
    sign_ref, ld_ref = splu_slogdet(lu)

    if check_dense:
        s_np, ld_np = np.linalg.slogdet(A.toarray())
        s_np_i = 1 if s_np >= 0.0 else -1
        if s_np_i != sign_ref or abs(ld_np - ld_ref) / max(abs(ld_np), 1.0) > 1e-12:
            raise AssertionError(
                f"case {idx}: internal SciPy splu vs numpy slogdet mismatch ({sign_ref},{ld_ref}) vs ({s_np_i},{ld_np})"
            )

    res_x = float(np.linalg.norm(A.dot(x_got) - b)) / max(float(np.linalg.norm(b)), 1e-300)
    res_xt = float(np.linalg.norm(A.T.dot(xt_got) - bt)) / max(float(np.linalg.norm(bt)), 1e-300)
    res_X = float(np.linalg.norm(A.dot(X_got) - B)) / max(float(np.linalg.norm(B)), 1e-300)
    diff_x = rel_err(x_got, x_ref)
    diff_xt = rel_err(xt_got, xt_ref)
    diff_X = rel_err(X_got, X_ref)
    ld_err = abs(ld_got - ld_ref) / max(abs(ld_ref), 1.0)

    worst_res = max(worst_res, res_x, res_xt, res_X)
    worst_diff = max(worst_diff, diff_x, diff_xt, diff_X)
    worst_ld = max(worst_ld, ld_err)

    if max(res_x, res_xt, res_X) > RES_TOL:
        raise AssertionError(f"case {idx} (n={A.shape[0]}): residual too high ({res_x:.3e}, {res_xt:.3e}, {res_X:.3e})")
    if max(diff_x, diff_xt, diff_X) > RES_TOL:
        raise AssertionError(f"case {idx} (n={A.shape[0]}): splu diff too high ({diff_x:.3e}, {diff_xt:.3e}, {diff_X:.3e})")
    if ld_err > LD_TOL:
        raise AssertionError(f"case {idx} (n={A.shape[0]}): log_abs_det err {ld_err:.3e} (got={ld_got}, ref={ld_ref})")
    if sign_got != sign_ref:
        raise AssertionError(f"case {idx} (n={A.shape[0]}): det_sign mismatch (got={sign_got}, ref={sign_ref})")

# Extreme-scale cases: verify exact scaling law log|det(s A)| = log|det(A)| + n*ln(s)
# and identical solutions for (s A) x = (s b).
n_extreme = read_u64()
for idx in range(n_extreme):
    A_base = read_csc()
    scale = read_f64()
    b_base = read_f64_vec()
    bt_base = read_f64_vec()
    B_base = read_mat()
    x_got = read_f64_vec()
    xt_got = read_f64_vec()
    X_got = read_mat()
    ld_got = read_f64()
    sign_got = read_i64()

    lu = spla.splu(A_base)
    x_ref = lu.solve(b_base)
    xt_ref = lu.solve(bt_base, trans="T")
    X_ref = lu.solve(B_base)
    sign_ref, ld_base = splu_slogdet(lu)
    ld_ref = ld_base + A_base.shape[0] * math.log(abs(scale))

    diff_x = rel_err(x_got, x_ref)
    diff_xt = rel_err(xt_got, xt_ref)
    diff_X = rel_err(X_got, X_ref)
    ld_err = abs(ld_got - ld_ref) / max(abs(ld_ref), 1.0)

    worst_diff = max(worst_diff, diff_x, diff_xt, diff_X)
    worst_ld = max(worst_ld, ld_err)

    if max(diff_x, diff_xt, diff_X) > RES_TOL:
        raise AssertionError(f"extreme case {idx} (scale={scale:.1e}): diff ({diff_x:.3e}, {diff_xt:.3e}, {diff_X:.3e})")
    if ld_err > LD_TOL:
        raise AssertionError(f"extreme case {idx} (scale={scale:.1e}): log_abs_det err {ld_err:.3e} (got={ld_got}, ref={ld_ref})")
    if sign_got != sign_ref:
        raise AssertionError(f"extreme case {idx} (scale={scale:.1e}): det_sign mismatch (got={sign_got}, ref={sign_ref})")

if pos != len(buf):
    raise AssertionError(f"trailing bytes in SparseLu oracle payload: {len(buf) - pos}")

print(
    f"SciPy SparseLu oracle passed ({n_cases} standard + {n_extreme} extreme cases; "
    f"worst_res={worst_res:.2e}, worst_diff={worst_diff:.2e}, worst_logdet={worst_ld:.2e})"
)
"#;

/// Run independent `scipy.sparse.linalg.splu` and dense `linearspan::Lu` differential oracles
/// for `COLAMD`, `SymbolicSparseLu`, and `SparseLu`.
pub(crate) fn run_sparse_lu_oracles() -> Result<(), String> {
    verify_negative_controls()?;

    let mut payload = Vec::new();
    let mut ws = Workspace::new();

    // 4 general nonsymmetric cases + 3 sizes x 3 rho directed k-NN cases = 13 standard cases.
    let total_standard_cases = 4_u64 + 3 * 3;
    push_u64(&mut payload, total_standard_cases);

    // 1. General nonsymmetric CSC matrices (all cross-checked against BOTH dense Lu and SciPy splu).
    {
        let a_rand = build_random_nonsymmetric_csc(48, 6701)?;
        let o1 = colamd_order(
            a_rand.nrows(),
            a_rand.ncols(),
            a_rand.col_ptr(),
            a_rand.row_idx(),
        )
        .map_err(|e| format!("colamd_order: {e}"))?;
        let o2 =
            colamd_order_csc(a_rand.as_view()).map_err(|e| format!("colamd_order_csc: {e}"))?;
        if o1 != o2 {
            return Err("colamd_order vs colamd_order_csc mismatch".into());
        }
        let lu = SparseLu::factor(&a_rand).map_err(|e| format!("random SparseLu: {e}"))?;
        let b = gen_col(48, 6702);
        let bt = gen_col(48, 6703);
        let b_mat = gen_dense(48, 5, 6704);
        append_case(
            &mut payload,
            "random nonsymmetric n=48",
            &a_rand,
            &lu,
            CaseRhs {
                b: b.as_slice(),
                bt: bt.as_slice(),
                b_mat: &b_mat,
            },
            &mut ws,
            true,
        )?;
    }
    {
        let a_band = build_banded_convection_csc(64)?;
        let lu = SparseLu::factor_with_pivot_threshold(&a_band, 1.0)
            .map_err(|e| format!("banded SparseLu(tol=1.0): {e}"))?;
        let b = gen_col(64, 6712);
        let bt = gen_col(64, 6713);
        let b_mat = gen_dense(64, 5, 6714);
        append_case(
            &mut payload,
            "banded convection n=64 tol=1.0",
            &a_band,
            &lu,
            CaseRhs {
                b: b.as_slice(),
                bt: bt.as_slice(),
                b_mat: &b_mat,
            },
            &mut ws,
            true,
        )?;
    }
    {
        let a_arrow = build_arrowhead_zero_diag_csc(40)?;
        let lu = SparseLu::factor_view(a_arrow.as_view())
            .map_err(|e| format!("arrowhead SparseLu: {e}"))?;
        let b = gen_col(40, 6722);
        let bt = gen_col(40, 6723);
        let b_mat = gen_dense(40, 4, 6724);
        append_case(
            &mut payload,
            "arrowhead zero-diag n=40",
            &a_arrow,
            &lu,
            CaseRhs {
                b: b.as_slice(),
                bt: bt.as_slice(),
                b_mat: &b_mat,
            },
            &mut ws,
            true,
        )?;
    }
    {
        let a_perm = build_permutation_csc(17)?;
        let lu = SparseLu::factor(&a_perm).map_err(|e| format!("permutation SparseLu: {e}"))?;
        let b = gen_col(17, 6732);
        let bt = gen_col(17, 6733);
        let b_mat = gen_dense(17, 3, 6734);
        append_case(
            &mut payload,
            "signed permutation n=17",
            &a_perm,
            &lu,
            CaseRhs {
                b: b.as_slice(),
                bt: bt.as_slice(),
                b_mat: &b_mat,
            },
            &mut ws,
            true,
        )?;
    }

    // 2. Asymmetric row-standardized directed k-NN I - rho W across N in {64, 512, 2000}
    //    and multiple rho values exercising SymbolicSparseLu + factor_with_symbolic + refactor_into.
    let rhos = [-0.65_f64, 0.35_f64, 0.85_f64];
    for (size_idx, &n) in [64_usize, 512, 2_000].iter().enumerate() {
        let seed = 6800 + (size_idx as u64) * 100;
        let (a0, _) = build_directed_knn_i_minus_rho_w(n, 5, rhos[0], seed)?;
        let sym = SymbolicSparseLu::analyze(&a0)
            .map_err(|e| format!("SymbolicSparseLu::analyze N={n}: {e}"))?;
        let mut lu = SparseLu::factor_with_symbolic(&sym, a0.as_view(), 0.1, &mut ws)
            .map_err(|e| format!("factor_with_symbolic N={n}: {e}"))?;

        let b = gen_col(n, seed + 1);
        let bt = gen_col(n, seed + 2);
        let nrhs = if n <= 512 { 5 } else { 4 };
        let b_mat = gen_dense(n, nrhs, seed + 3);
        let check_dense = n == 64;

        append_case(
            &mut payload,
            &format!("directed k-NN N={n} rho={}", rhos[0]),
            &a0,
            &lu,
            CaseRhs {
                b: b.as_slice(),
                bt: bt.as_slice(),
                b_mat: &b_mat,
            },
            &mut ws,
            check_dense,
        )?;

        for &rho in &rhos[1..] {
            let (a_rho, _) = build_directed_knn_i_minus_rho_w(n, 5, rho, seed)?;
            lu.refactor_into(a_rho.as_view(), 0.1, &mut ws)
                .map_err(|e| format!("refactor_into N={n} rho={rho}: {e}"))?;
            append_case(
                &mut payload,
                &format!("directed k-NN N={n} rho={rho}"),
                &a_rho,
                &lu,
                CaseRhs {
                    b: b.as_slice(),
                    bt: bt.as_slice(),
                    b_mat: &b_mat,
                },
                &mut ws,
                check_dense,
            )?;
        }
    }

    // 3. Extreme 1e+-200 scales on asymmetric N = 64 directed k-NN matrix (checked against
    //    both dense Lu at 1e+-200 and SciPy exact scaling law).
    let (a_base, _) = build_directed_knn_i_minus_rho_w(64, 5, 0.72, 6950)?;
    let b_base = gen_col(64, 6951);
    let bt_base = gen_col(64, 6952);
    let b_mat_base = gen_dense(64, 4, 6953);

    let scales = [1e-200_f64, 1e200_f64];
    push_u64(&mut payload, scales.len() as u64);
    for &scale in &scales {
        let scaled_vals: Vec<f64> = a_base.values().iter().map(|&v| v * scale).collect();
        let a_scaled = CscMat::new(
            a_base.nrows(),
            a_base.ncols(),
            a_base.col_ptr().to_vec(),
            a_base.row_idx().to_vec(),
            scaled_vals,
        )
        .map_err(|e| format!("scaled CscMat({scale:.0e}): {e}"))?;
        let b_scaled: Vec<f64> = b_base.as_slice().iter().map(|&v| v * scale).collect();
        let bt_scaled: Vec<f64> = bt_base.as_slice().iter().map(|&v| v * scale).collect();
        let b_mat_scaled = Mat::from_fn(64, 4, |i, j| b_mat_base[(i, j)] * scale);

        let lu = SparseLu::factor(&a_scaled)
            .map_err(|e| format!("SparseLu extreme scale {scale:.0e}: {e}"))?;
        let x = lu
            .solve(&b_scaled)
            .map_err(|e| format!("extreme solve {scale:.0e}: {e}"))?;
        let xt = lu
            .solve_transpose(&bt_scaled)
            .map_err(|e| format!("extreme solve_transpose {scale:.0e}: {e}"))?;
        let x_mat = lu
            .solve_mat(b_mat_scaled.as_ref())
            .map_err(|e| format!("extreme solve_mat {scale:.0e}: {e}"))?;

        check_against_dense_lu(
            &format!("extreme scale {scale:.0e}"),
            &a_scaled,
            &lu,
            CaseRhs {
                b: &b_scaled,
                bt: &bt_scaled,
                b_mat: &b_mat_scaled,
            },
            CaseSol {
                x: &x,
                xt: &xt,
                x_mat: &x_mat,
            },
        )?;

        push_csc(&mut payload, a_base.as_view());
        push_f64(&mut payload, scale);
        push_f64_slice(&mut payload, b_base.as_slice());
        push_f64_slice(&mut payload, bt_base.as_slice());
        push_mat_row_major(&mut payload, &b_mat_base);
        push_f64_slice(&mut payload, &x);
        push_f64_slice(&mut payload, &xt);
        push_mat_row_major(&mut payload, &x_mat);
        push_f64(&mut payload, lu.log_abs_det());
        push_i64(&mut payload, i64::from(lu.det_sign()));
    }

    super::run_python_oracle(SPARSE_LU_SCIPY_PY, &payload, "SciPy SparseLu oracle")
}
