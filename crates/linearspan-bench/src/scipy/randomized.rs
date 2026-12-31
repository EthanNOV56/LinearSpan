//! Independent NumPy/SciPy differential oracles for Issue #58:
//! - [`RandomizedSvd`] vs `scipy.linalg.svd`
//! - [`RandomizedSymEig`] vs `scipy.linalg.eigh`
//! - [`cholesky_rank1_update_in_place`], [`cholesky_rank1_downdate_in_place`],
//!   [`Cholesky::rank1_update_in_place`], and [`Cholesky::rank1_downdate_in_place`] vs
//!   `scipy.linalg.cholesky`

use linearspan::{
    Cholesky, Col, Error, Mat, MatRef, Par, RandomizedSvd, RandomizedSvdBuffer, RandomizedSymEig,
    RandomizedSymEigBuffer, UnpivotedQr, Workspace, blas, cholesky_rank1_downdate_in_place,
    cholesky_rank1_update_in_place, cholesky_rank1_workspace_bytes,
};

use crate::data::{gen_col, gen_dense, gen_spd};
use crate::oracles::{check_bitwise_eq_mat, check_bitwise_eq_slice};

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

fn push_lower_mat(buf: &mut Vec<u8>, a: MatRef<'_, f64>) {
    push_u64(buf, a.nrows() as u64);
    push_u64(buf, a.ncols() as u64);
    for i in 0..a.nrows() {
        for j in 0..a.ncols() {
            let val = if i >= j { a[(i, j)] } else { 0.0 };
            buf.extend_from_slice(&val.to_le_bytes());
        }
    }
}

fn mat_bits(a: MatRef<'_, f64>) -> Vec<u64> {
    let mut out = Vec::with_capacity(a.nrows() * a.ncols());
    for j in 0..a.ncols() {
        for i in 0..a.nrows() {
            out.push(a[(i, j)].to_bits());
        }
    }
    out
}

fn build_svd_matrix(m: usize, n: usize, sigmas: &[f64], seed: u64) -> Result<Mat<f64>, String> {
    let k = sigmas.len();
    let u_raw = gen_dense(m, k, seed);
    let v_raw = gen_dense(n, k, seed + 1);
    let u_q = UnpivotedQr::factor(u_raw.as_ref())
        .and_then(|qr| qr.q_cols(0..k))
        .map_err(|e| format!("build_svd_matrix U QR: {e}"))?;
    let v_q = UnpivotedQr::factor(v_raw.as_ref())
        .and_then(|qr| qr.q_cols(0..k))
        .map_err(|e| format!("build_svd_matrix V QR: {e}"))?;
    let us = Mat::from_fn(m, k, |i, j| u_q[(i, j)] * sigmas[j]);
    blas::gemm(us.as_ref(), v_q.as_ref().transpose(), Par::Seq)
        .map_err(|e| format!("build_svd_matrix gemm: {e}"))
}

fn build_symmetric_spectrum(n: usize, evals: &[f64], seed: u64) -> Result<Mat<f64>, String> {
    let k = evals.len();
    let q_raw = gen_dense(n, k, seed);
    let q = UnpivotedQr::factor(q_raw.as_ref())
        .and_then(|qr| qr.q_cols(0..k))
        .map_err(|e| format!("build_symmetric_spectrum QR: {e}"))?;
    let qd = Mat::from_fn(n, k, |i, j| q[(i, j)] * evals[j]);
    let mut a = blas::gemm(qd.as_ref(), q.as_ref().transpose(), Par::Seq)
        .map_err(|e| format!("build_symmetric_spectrum gemm: {e}"))?;
    for j in 0..n {
        for i in (j + 1)..n {
            let avg = 0.5 * (a[(i, j)] + a[(j, i)]);
            a[(i, j)] = avg;
            a[(j, i)] = avg;
        }
    }
    Ok(a)
}

fn assert_svd_bitwise_eq(label: &str, a: &RandomizedSvd, b: &RandomizedSvd) -> Result<(), String> {
    if !check_bitwise_eq_slice(a.singular_values(), b.singular_values())
        || !check_bitwise_eq_mat(a.u(), b.u())
        || !check_bitwise_eq_mat(a.v(), b.v())
    {
        return Err(format!("RandomizedSvd {label}: bitwise parity mismatch"));
    }
    Ok(())
}

fn assert_symeig_bitwise_eq(
    label: &str,
    a: &RandomizedSymEig,
    b: &RandomizedSymEig,
) -> Result<(), String> {
    if !check_bitwise_eq_slice(a.eigenvalues(), b.eigenvalues())
        || !check_bitwise_eq_mat(a.eigenvectors(), b.eigenvectors())
    {
        return Err(format!("RandomizedSymEig {label}: bitwise parity mismatch"));
    }
    Ok(())
}

const RANDOMIZED_RANK1_SCIPY_PY: &str = r#"
import struct
import sys
import numpy as np
from scipy import linalg as la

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

def ortho_frob(q):
    k = q.shape[1]
    return float(la.norm(q.T @ q - np.eye(k), "fro"))

# 1. RandomizedSvd vs scipy.linalg.svd
n_svd = read_u64()
max_svd_ortho = 0.0
max_svd_tail_ratio = 0.0
for cid in range(n_svd):
    scale = read_f64()
    rank = read_u64()
    tail_factor = read_f64()
    strict_sv_tol = read_f64()
    a_base = read_mat()
    u = read_mat()
    s = read_f64_vec()
    v = read_mat()

    m, n = a_base.shape
    if u.shape != (m, rank) or v.shape != (n, rank) or s.shape != (rank,):
        raise AssertionError(f"RandomizedSvd case {cid}: shape mismatch")
    if not (np.all(np.isfinite(u)) and np.all(np.isfinite(v)) and np.all(np.isfinite(s))):
        raise AssertionError(f"RandomizedSvd case {cid}: non-finite output")
    if np.any(s < 0.0) or np.any(np.diff(s) > 0.0):
        raise AssertionError(f"RandomizedSvd case {cid}: singular values not non-increasing >= 0")

    ou = ortho_frob(u)
    ov = ortho_frob(v)
    max_svd_ortho = max(max_svd_ortho, ou, ov)
    if ou > 1e-13 or ov > 1e-13:
        raise AssertionError(f"RandomizedSvd case {cid}: ortho u={ou:.3e}, v={ov:.3e} > 1e-13")

    norm_a = float(la.norm(a_base, "fro"))
    if norm_a == 0.0:
        if not np.all(s == 0.0):
            raise AssertionError(f"RandomizedSvd zero case {cid}: non-zero singular values")
        continue

    s_ref = la.svd(a_base, compute_uv=False)
    s_norm = s / scale
    opt_tail = float(la.norm(s_ref[rank:]))
    recon = (u * s_norm[None, :]) @ v.T
    recon_err = float(la.norm(a_base - recon, "fro"))
    limit = tail_factor * opt_tail + 1e-12 * norm_a
    if recon_err > limit:
        raise AssertionError(
            f"RandomizedSvd case {cid}: recon_err={recon_err:.3e} > limit={limit:.3e} "
            f"(opt_tail={opt_tail:.3e}, norm_a={norm_a:.3e})"
        )
    if opt_tail > 1e-12 * norm_a:
        max_svd_tail_ratio = max(max_svd_tail_ratio, recon_err / opt_tail)
    if np.any(s_norm > s_ref[:rank] + 1e-11 * s_ref[0]):
        raise AssertionError(f"RandomizedSvd case {cid}: singular value exceeded reference")
    if strict_sv_tol > 0.0:
        sv_err = float(la.norm(s_norm - s_ref[:rank])) / max(float(s_ref[0]), 1e-300)
        if sv_err > strict_sv_tol:
            raise AssertionError(
                f"RandomizedSvd case {cid}: sv_err={sv_err:.3e} > {strict_sv_tol:.3e}"
            )

# 2. RandomizedSymEig vs scipy.linalg.eigh
n_eig = read_u64()
max_eig_ortho = 0.0
max_eig_ritz = 0.0
for cid in range(n_eig):
    scale = read_f64()
    rank = read_u64()
    exact_order = read_u64()
    ritz_tol = read_f64()
    ev_tol = read_f64()
    a_base = read_mat()
    evals = read_f64_vec()
    evecs = read_mat()

    n = a_base.shape[0]
    if evecs.shape != (n, rank) or evals.shape != (rank,):
        raise AssertionError(f"RandomizedSymEig case {cid}: shape mismatch")
    if not (np.all(np.isfinite(evals)) and np.all(np.isfinite(evecs))):
        raise AssertionError(f"RandomizedSymEig case {cid}: non-finite output")

    ou = ortho_frob(evecs)
    max_eig_ortho = max(max_eig_ortho, ou)
    if ou > 1e-13:
        raise AssertionError(f"RandomizedSymEig case {cid}: ortho={ou:.3e} > 1e-13")

    a_sym = 0.5 * (a_base + a_base.T)
    ref_all = la.eigh(a_sym, eigvals_only=True)
    order = sorted(range(n), key=lambda i: (-abs(float(ref_all[i])), -float(ref_all[i])))
    ref_top = np.array([ref_all[i] for i in order[:rank]], dtype=np.float64)

    ev_norm = evals / scale
    norm_a = float(la.norm(a_sym, "fro"))
    ritz = float(la.norm(a_sym @ evecs - evecs * ev_norm[None, :], "fro")) / max(norm_a, 1e-300)
    max_eig_ritz = max(max_eig_ritz, ritz)
    if ritz > ritz_tol:
        raise AssertionError(f"RandomizedSymEig case {cid}: ritz={ritz:.3e} > {ritz_tol:.3e}")

    mags = np.abs(ev_norm)
    if np.any(np.diff(mags) > 1e-12 * max(float(mags[0]), 1.0)):
        raise AssertionError(f"RandomizedSymEig case {cid}: |lambda| not non-increasing")

    denom = max(float(np.max(np.abs(ref_top))), 1e-300)
    if exact_order == 1:
        ev_err = float(np.max(np.abs(ev_norm - ref_top))) / denom
        if ev_err > ev_tol:
            raise AssertionError(
                f"RandomizedSymEig exact-order case {cid}: ev_err={ev_err:.3e} > {ev_tol:.3e}"
            )
        for i in range(rank - 1):
            if abs(abs(ref_top[i]) - abs(ref_top[i + 1])) == 0.0 and ref_top[i] > 0.0 > ref_top[i + 1]:
                if not (ev_norm[i] > 0.0 and ev_norm[i + 1] < 0.0):
                    raise AssertionError(
                        f"RandomizedSymEig tie-break case {cid}: +lambda did not precede -lambda"
                    )
    else:
        ev_err = float(np.max(np.abs(np.sort(ev_norm) - np.sort(ref_top)))) / denom
        if ev_err > ev_tol:
            raise AssertionError(
                f"RandomizedSymEig case {cid}: ev_err={ev_err:.3e} > {ev_tol:.3e}"
            )

# 3. Cholesky rank-1 update/downdate vs scipy.linalg.cholesky
n_chol = read_u64()
max_chol_err = 0.0
for cid in range(n_chol):
    scale_l = read_f64()
    sign_flag = read_u64()  # 0 => update (+), 1 => downdate (-)
    alpha = read_f64()
    a_base = read_mat()
    x_base = read_f64_vec()
    l_free = read_mat()
    l_method = read_mat()

    delta = alpha * np.outer(x_base, x_base)
    a_target = a_base + delta if sign_flag == 0 else a_base - delta
    l_ref = la.cholesky(a_target, lower=True)
    ref_norm = float(la.norm(l_ref, "fro"))
    tgt_norm = float(la.norm(a_target, "fro"))

    for tag, l_got in (("free", l_free), ("method", l_method)):
        if l_got.shape == (0, 0):
            continue
        if not np.all(np.isfinite(l_got)):
            raise AssertionError(f"Cholesky rank1 case {cid} ({tag}): non-finite L")
        l_norm = l_got / scale_l
        if np.any(np.diag(l_norm) <= 0.0):
            raise AssertionError(f"Cholesky rank1 case {cid} ({tag}): non-positive diagonal")
        f_err = float(la.norm(l_norm - l_ref, "fro")) / ref_norm
        r_err = float(la.norm(l_norm @ l_norm.T - a_target, "fro")) / tgt_norm
        max_chol_err = max(max_chol_err, f_err, r_err)
        if f_err > 1e-12 or r_err > 1e-12:
            raise AssertionError(
                f"Cholesky rank1 case {cid} ({tag}): factor={f_err:.3e}, recon={r_err:.3e} > 1e-12"
            )

# 4. Negative controls: confirm SciPy also sees target as non-SPD / singular
n_neg = read_u64()
for cid in range(n_neg):
    alpha = read_f64()
    a_base = read_mat()
    x_base = read_f64_vec()
    a_target = a_base - alpha * np.outer(x_base, x_base)
    rejected = False
    try:
        la.cholesky(a_target, lower=True)
    except la.LinAlgError:
        rejected = True
    if not rejected:
        min_ev = float(np.min(la.eigvalsh(0.5 * (a_target + a_target.T))))
        if min_ev <= 1e-14 * max(float(la.norm(a_base, "fro")), 1.0):
            rejected = True
    if not rejected:
        raise AssertionError(f"Cholesky negative control {cid}: SciPy unexpectedly accepted target")

if pos != len(buf):
    raise AssertionError(f"trailing bytes in randomized/rank1 oracle stream: {len(buf) - pos}")

print(
    f"SciPy RandomizedSvd/SymEig & Cholesky rank-1 oracle PASS "
    f"(svd={n_svd} ortho={max_svd_ortho:.2e} tail_ratio={max_svd_tail_ratio:.4f}, "
    f"symeig={n_eig} ortho={max_eig_ortho:.2e} ritz={max_eig_ritz:.2e}, "
    f"chol_rank1={n_chol} max={max_chol_err:.2e}, neg={n_neg})"
)
"#;

/// Run independent NumPy/SciPy differential oracles for `RandomizedSvd`, `RandomizedSymEig`,
/// and Cholesky rank-1 update/downdate (including extreme scales, `1T == 4T` bitwise parity,
/// and zero-mutation fail-closed negative controls).
pub(crate) fn run_randomized_and_rank1_oracles() -> Result<(), String> {
    let mut payload = Vec::new();
    let mut ws = Workspace::new();

    // -------------------------------------------------------------------------
    // 1. RandomizedSvd fixtures (9 cases covering all required regimes & APIs).
    // -------------------------------------------------------------------------
    push_u64(&mut payload, 9);

    let push_svd_case = |buf: &mut Vec<u8>,
                         scale: f64,
                         rank: usize,
                         tail_factor: f64,
                         strict_sv_tol: f64,
                         a_base: MatRef<'_, f64>,
                         svd: &RandomizedSvd| {
        push_f64(buf, scale);
        push_u64(buf, rank as u64);
        push_f64(buf, tail_factor);
        push_f64(buf, strict_sv_tol);
        push_mat(buf, a_base);
        push_mat(buf, svd.u());
        push_f64_slice(buf, svd.singular_values());
        push_mat(buf, svd.v());
    };

    // 1a. Exact low-rank (80 x 50, rank 6).
    {
        let a = build_svd_matrix(80, 50, &[12.0, 8.5, 5.0, 3.0, 1.5, 0.7], 6101)?;
        let r_auto = RandomizedSvd::factor(a.as_ref(), 6, 8, 2, 101).map_err(|e| e.to_string())?;
        let r_seq = RandomizedSvd::factor_with_par(a.as_ref(), 6, 8, 2, 101, Par::Seq)
            .map_err(|e| e.to_string())?;
        let r_4t = RandomizedSvd::factor_with_par(a.as_ref(), 6, 8, 2, 101, Par::Threads(4))
            .map_err(|e| e.to_string())?;
        assert_svd_bitwise_eq("low_rank auto vs seq", &r_auto, &r_seq)?;
        assert_svd_bitwise_eq("low_rank 1T vs 4T", &r_seq, &r_4t)?;
        push_svd_case(&mut payload, 1.0, 6, 1.0, 1e-12, a.as_ref(), &r_seq);
    }

    // 1b. Power-law decay (96 x 64, sigma_j = (j + 1)^-2, rank 8).
    {
        let sigmas: Vec<f64> = (0..64).map(|j| ((j + 1) as f64).powi(-2)).collect();
        let a = build_svd_matrix(96, 64, &sigmas, 6111)?;
        let r_seq = RandomizedSvd::factor_with_par(a.as_ref(), 8, 10, 2, 102, Par::Seq)
            .map_err(|e| e.to_string())?;
        let r_4t = RandomizedSvd::factor_with_par(a.as_ref(), 8, 10, 2, 102, Par::Threads(4))
            .map_err(|e| e.to_string())?;
        assert_svd_bitwise_eq("power_law 1T vs 4T", &r_seq, &r_4t)?;
        push_svd_case(&mut payload, 1.0, 8, 1.05, 0.0, a.as_ref(), &r_seq);
    }

    // 1c. Clustered singular values (72 x 56, rank 6).
    {
        let mut sigmas = vec![10.0, 10.0 + 1e-5, 10.0 + 2e-5, 3.0, 3.0 + 1e-5, 3.0 + 2e-5];
        for j in 6..56 {
            sigmas.push(0.02 * ((j - 5) as f64).powi(-2));
        }
        let a = build_svd_matrix(72, 56, &sigmas, 6121)?;
        let r_seq = RandomizedSvd::factor_with_par(a.as_ref(), 6, 10, 3, 103, Par::Seq)
            .map_err(|e| e.to_string())?;
        let r_4t = RandomizedSvd::factor_with_par(a.as_ref(), 6, 10, 3, 103, Par::Threads(4))
            .map_err(|e| e.to_string())?;
        assert_svd_bitwise_eq("clustered 1T vs 4T", &r_seq, &r_4t)?;
        push_svd_case(&mut payload, 1.0, 6, 1.05, 0.0, a.as_ref(), &r_seq);
    }

    // 1d. All-zero matrix (40 x 28, rank 5).
    {
        let a = Mat::<f64>::zeros(40, 28);
        let r_seq = RandomizedSvd::factor_with_par(a.as_ref(), 5, 6, 1, 104, Par::Seq)
            .map_err(|e| e.to_string())?;
        let r_4t = RandomizedSvd::factor_with_par(a.as_ref(), 5, 6, 1, 104, Par::Threads(4))
            .map_err(|e| e.to_string())?;
        assert_svd_bitwise_eq("zero 1T vs 4T", &r_seq, &r_4t)?;
        push_svd_case(&mut payload, 1.0, 5, 1.0, 0.0, a.as_ref(), &r_seq);
    }

    // 1e. Wide matrix (36 x 96, exercises transpose duality, rank 5 + small tail).
    {
        let mut sigmas = vec![15.0, 9.0, 5.5, 2.5, 1.2];
        for j in 5..36 {
            sigmas.push(1e-3 * 0.8_f64.powi(j - 5));
        }
        let a = build_svd_matrix(36, 96, &sigmas, 6131)?;
        let r_seq = RandomizedSvd::factor_with_par(a.as_ref(), 5, 8, 2, 105, Par::Seq)
            .map_err(|e| e.to_string())?;
        let r_4t = RandomizedSvd::factor_with_par(a.as_ref(), 5, 8, 2, 105, Par::Threads(4))
            .map_err(|e| e.to_string())?;
        assert_svd_bitwise_eq("wide 1T vs 4T", &r_seq, &r_4t)?;
        push_svd_case(&mut payload, 1.0, 5, 1.05, 1e-10, a.as_ref(), &r_seq);
    }

    // 1f & 1g. Tall matrix (140 x 40): factor_into (with 1T==4T) + custom factor_with_omega.
    {
        let sigmas: Vec<f64> = (0..40).map(|j| 10.0 * 0.65_f64.powi(j)).collect();
        let a = build_svd_matrix(140, 40, &sigmas, 6141)?;
        let mut buf = RandomizedSvdBuffer::new();
        let r_into =
            RandomizedSvd::factor_into(a.as_ref(), 6, 8, 2, 106, Par::Seq, &mut buf, &mut ws)
                .map_err(|e| e.to_string())?
                .clone();
        let r_4t = RandomizedSvd::factor_with_par(a.as_ref(), 6, 8, 2, 106, Par::Threads(4))
            .map_err(|e| e.to_string())?;
        assert_svd_bitwise_eq("tall factor_into vs 4T", &r_into, &r_4t)?;
        push_svd_case(&mut payload, 1.0, 6, 1.05, 0.0, a.as_ref(), &r_into);

        let omega = gen_dense(40, 14, 6145);
        let r_om_seq = RandomizedSvd::factor_with_omega(a.as_ref(), omega.as_ref(), 6, 2, Par::Seq)
            .map_err(|e| e.to_string())?;
        let r_om_4t =
            RandomizedSvd::factor_with_omega(a.as_ref(), omega.as_ref(), 6, 2, Par::Threads(4))
                .map_err(|e| e.to_string())?;
        assert_svd_bitwise_eq("tall factor_with_omega 1T vs 4T", &r_om_seq, &r_om_4t)?;
        push_svd_case(&mut payload, 1.0, 6, 1.05, 0.0, a.as_ref(), &r_om_seq);
    }

    // 1h & 1i. Extreme scales 1e-200 and 1e200 (48 x 32, rank 5 + tiny tail).
    {
        let mut sigmas = vec![10.0, 6.0, 3.5, 1.8, 0.9];
        for j in 5..32 {
            sigmas.push(1e-6 * 0.7_f64.powi(j - 5));
        }
        let a_base = build_svd_matrix(48, 32, &sigmas, 6151)?;
        for (idx, scale) in [1e-200_f64, 1e200_f64].into_iter().enumerate() {
            let a_scaled = Mat::from_fn(48, 32, |i, j| a_base[(i, j)] * scale);
            let r_seq = RandomizedSvd::factor_with_par(
                a_scaled.as_ref(),
                5,
                8,
                2,
                107 + idx as u64,
                Par::Seq,
            )
            .map_err(|e| e.to_string())?;
            let r_4t = RandomizedSvd::factor_with_par(
                a_scaled.as_ref(),
                5,
                8,
                2,
                107 + idx as u64,
                Par::Threads(4),
            )
            .map_err(|e| e.to_string())?;
            assert_svd_bitwise_eq(&format!("extreme scale={scale:e} 1T vs 4T"), &r_seq, &r_4t)?;
            push_svd_case(&mut payload, scale, 5, 1.05, 1e-11, a_base.as_ref(), &r_seq);
        }
    }

    // -------------------------------------------------------------------------
    // 2. RandomizedSymEig fixtures (7 cases covering SPD, indefinite, tie-break,
    //    low-rank, factor_with_omega, factor_into, and 1e±200 extreme scales).
    // -------------------------------------------------------------------------
    push_u64(&mut payload, 7);

    let push_eig_case = |buf: &mut Vec<u8>,
                         scale: f64,
                         rank: usize,
                         exact_order: bool,
                         ritz_tol: f64,
                         ev_tol: f64,
                         a_base: MatRef<'_, f64>,
                         eig: &RandomizedSymEig| {
        push_f64(buf, scale);
        push_u64(buf, rank as u64);
        push_u64(buf, u64::from(exact_order));
        push_f64(buf, ritz_tol);
        push_f64(buf, ev_tol);
        push_mat(buf, a_base);
        push_f64_slice(buf, eig.eigenvalues());
        push_mat(buf, eig.eigenvectors());
    };

    // 2a. SPD with fast geometric decay (80 x 80, rank 6).
    {
        let evals: Vec<f64> = (0..80).map(|j| 20.0 * 0.55_f64.powi(j)).collect();
        let a = build_symmetric_spectrum(80, &evals, 6201)?;
        let e_auto =
            RandomizedSymEig::factor(a.as_ref(), 6, 10, 3, 201).map_err(|e| e.to_string())?;
        let e_seq = RandomizedSymEig::factor_with_par(a.as_ref(), 6, 10, 3, 201, Par::Seq)
            .map_err(|e| e.to_string())?;
        let e_4t = RandomizedSymEig::factor_with_par(a.as_ref(), 6, 10, 3, 201, Par::Threads(4))
            .map_err(|e| e.to_string())?;
        assert_symeig_bitwise_eq("spd auto vs seq", &e_auto, &e_seq)?;
        assert_symeig_bitwise_eq("spd 1T vs 4T", &e_seq, &e_4t)?;
        push_eig_case(&mut payload, 1.0, 6, true, 1e-11, 1e-11, a.as_ref(), &e_seq);
    }

    // 2b. Symmetric indefinite low-rank (64 x 64, distinct magnitudes, factor_into + 1T==4T).
    {
        let a = build_symmetric_spectrum(64, &[15.0, -12.0, 8.0, -6.0, 3.5, -1.5], 6211)?;
        let mut buf = RandomizedSymEigBuffer::new();
        let e_into =
            RandomizedSymEig::factor_into(a.as_ref(), 6, 10, 2, 202, Par::Seq, &mut buf, &mut ws)
                .map_err(|e| e.to_string())?
                .clone();
        let e_4t = RandomizedSymEig::factor_with_par(a.as_ref(), 6, 10, 2, 202, Par::Threads(4))
            .map_err(|e| e.to_string())?;
        assert_symeig_bitwise_eq("indef_low_rank into vs 4T", &e_into, &e_4t)?;
        push_eig_case(
            &mut payload,
            1.0,
            6,
            true,
            1e-12,
            1e-12,
            a.as_ref(),
            &e_into,
        );
    }

    // 2c. Exact +lambda / -lambda tie-break (24 x 24 exact diagonal).
    {
        let mut a = Mat::<f64>::zeros(24, 24);
        a[(0, 0)] = -5.0;
        a[(1, 1)] = 5.0;
        a[(2, 2)] = -9.0;
        a[(3, 3)] = 12.0;
        a[(4, 4)] = -2.5;
        a[(5, 5)] = 2.5;
        let e_seq = RandomizedSymEig::factor_with_par(a.as_ref(), 6, 18, 1, 203, Par::Seq)
            .map_err(|e| e.to_string())?;
        let e_4t = RandomizedSymEig::factor_with_par(a.as_ref(), 6, 18, 1, 203, Par::Threads(4))
            .map_err(|e| e.to_string())?;
        assert_symeig_bitwise_eq("tie_break 1T vs 4T", &e_seq, &e_4t)?;
        push_eig_case(&mut payload, 1.0, 6, true, 1e-12, 1e-12, a.as_ref(), &e_seq);
    }

    // 2d & 2e. Dense symmetric indefinite with equal-magnitude +-7.5 pair + factor_with_omega.
    {
        let a = build_symmetric_spectrum(64, &[15.0, -12.0, 7.5, -7.5, 4.0, -2.0], 6221)?;
        let e_seq = RandomizedSymEig::factor_with_par(a.as_ref(), 6, 10, 2, 204, Par::Seq)
            .map_err(|e| e.to_string())?;
        let e_4t = RandomizedSymEig::factor_with_par(a.as_ref(), 6, 10, 2, 204, Par::Threads(4))
            .map_err(|e| e.to_string())?;
        assert_symeig_bitwise_eq("indef_pair 1T vs 4T", &e_seq, &e_4t)?;
        push_eig_case(
            &mut payload,
            1.0,
            6,
            false,
            1e-12,
            1e-12,
            a.as_ref(),
            &e_seq,
        );

        let omega = gen_dense(64, 16, 6225);
        let e_om_seq =
            RandomizedSymEig::factor_with_omega(a.as_ref(), omega.as_ref(), 6, 2, Par::Seq)
                .map_err(|e| e.to_string())?;
        let e_om_4t =
            RandomizedSymEig::factor_with_omega(a.as_ref(), omega.as_ref(), 6, 2, Par::Threads(4))
                .map_err(|e| e.to_string())?;
        assert_symeig_bitwise_eq("indef_pair omega 1T vs 4T", &e_om_seq, &e_om_4t)?;
        push_eig_case(
            &mut payload,
            1.0,
            6,
            false,
            1e-12,
            1e-12,
            a.as_ref(),
            &e_om_seq,
        );
    }

    // 2f & 2g. Extreme scales 1e-200 and 1e200 (48 x 48, low-rank symmetric indefinite).
    {
        let a_base = build_symmetric_spectrum(48, &[14.0, -9.5, 5.25, -2.75, 1.1], 6231)?;
        for (idx, scale) in [1e-200_f64, 1e200_f64].into_iter().enumerate() {
            let a_scaled = Mat::from_fn(48, 48, |i, j| a_base[(i, j)] * scale);
            let e_seq = RandomizedSymEig::factor_with_par(
                a_scaled.as_ref(),
                5,
                8,
                2,
                205 + idx as u64,
                Par::Seq,
            )
            .map_err(|e| e.to_string())?;
            let e_4t = RandomizedSymEig::factor_with_par(
                a_scaled.as_ref(),
                5,
                8,
                2,
                205 + idx as u64,
                Par::Threads(4),
            )
            .map_err(|e| e.to_string())?;
            assert_symeig_bitwise_eq(&format!("extreme scale={scale:e} 1T vs 4T"), &e_seq, &e_4t)?;
            push_eig_case(
                &mut payload,
                scale,
                5,
                true,
                1e-12,
                1e-12,
                a_base.as_ref(),
                &e_seq,
            );
        }
    }

    // -------------------------------------------------------------------------
    // 3. Cholesky rank-1 update/downdate vs scipy.linalg.cholesky
    //    (4 ordinary sizes * 2 ops + 4 extreme-L ops + 4 extreme-A ops = 16 cases).
    // -------------------------------------------------------------------------
    let empty = Mat::<f64>::zeros(0, 0);
    let sentinel = f64::from_bits(f64::NAN.to_bits() | 0x5A5A);
    push_u64(&mut payload, 16);

    for &n in &[1_usize, 7, 32, 64] {
        let a = gen_spd(n, 6300 + n as u64);
        let x_raw = gen_col(n, 6400 + n as u64);
        let inv_sqrt_n = 1.0 / (n as f64).sqrt();
        let x = Col::from_fn(n, |i| x_raw[i] * inv_sqrt_n);
        let alpha_upd = 1.25_f64;
        let alpha_down = 0.45_f64;

        let mut chol_ws = Workspace::with_capacity_bytes(
            cholesky_rank1_workspace_bytes(n).map_err(|e| e.to_string())?,
        )
        .map_err(|e| e.to_string())?;

        // Update: free fn (with strict-upper NaN poison check) + Cholesky method.
        let mut chol_u = Cholesky::factor(a.as_ref()).map_err(|e| e.to_string())?;
        let mut l_u = chol_u.lower_factor().to_owned_mat();
        for j in 0..n {
            for i in 0..j {
                l_u[(i, j)] = sentinel;
            }
        }
        cholesky_rank1_update_in_place(l_u.as_mut(), x.as_slice(), alpha_upd, &mut chol_ws)
            .map_err(|e| format!("rank1_update n={n}: {e}"))?;
        for j in 0..n {
            for i in 0..j {
                if l_u[(i, j)].to_bits() != sentinel.to_bits() {
                    return Err(format!("rank1_update n={n} touched strict upper ({i},{j})"));
                }
            }
        }
        chol_u
            .rank1_update_in_place(x.as_ref(), alpha_upd, &mut chol_ws)
            .map_err(|e| format!("Cholesky::rank1_update n={n}: {e}"))?;

        push_f64(&mut payload, 1.0);
        push_u64(&mut payload, 0);
        push_f64(&mut payload, alpha_upd);
        push_mat(&mut payload, a.as_ref());
        push_f64_slice(&mut payload, x.as_slice());
        push_lower_mat(&mut payload, l_u.as_ref());
        push_lower_mat(&mut payload, chol_u.lower_factor());

        // Downdate: free fn (with strict-upper NaN poison check) + Cholesky method.
        let mut chol_d = Cholesky::factor(a.as_ref()).map_err(|e| e.to_string())?;
        let mut l_d = chol_d.lower_factor().to_owned_mat();
        for j in 0..n {
            for i in 0..j {
                l_d[(i, j)] = sentinel;
            }
        }
        cholesky_rank1_downdate_in_place(l_d.as_mut(), x.as_slice(), alpha_down, &mut chol_ws)
            .map_err(|e| format!("rank1_downdate n={n}: {e}"))?;
        for j in 0..n {
            for i in 0..j {
                if l_d[(i, j)].to_bits() != sentinel.to_bits() {
                    return Err(format!(
                        "rank1_downdate n={n} touched strict upper ({i},{j})"
                    ));
                }
            }
        }
        chol_d
            .rank1_downdate_in_place(x.as_ref(), alpha_down, &mut chol_ws)
            .map_err(|e| format!("Cholesky::rank1_downdate n={n}: {e}"))?;

        push_f64(&mut payload, 1.0);
        push_u64(&mut payload, 1);
        push_f64(&mut payload, alpha_down);
        push_mat(&mut payload, a.as_ref());
        push_f64_slice(&mut payload, x.as_slice());
        push_lower_mat(&mut payload, l_d.as_ref());
        push_lower_mat(&mut payload, chol_d.lower_factor());
    }

    // Extreme-scale Cholesky rank-1 update/downdate (L at 1e±200 for free fns, A at 1e±200 for Cholesky).
    {
        let n = 24_usize;
        let a_base = gen_spd(n, 6501);
        let x_raw = gen_col(n, 6502);
        let inv_sqrt_n = 1.0 / (n as f64).sqrt();
        let x_base = Col::from_fn(n, |i| x_raw[i] * inv_sqrt_n);
        let l_base = Cholesky::factor(a_base.as_ref())
            .map_err(|e| e.to_string())?
            .lower_factor()
            .to_owned_mat();
        let mut chol_ws = Workspace::with_capacity_bytes(
            cholesky_rank1_workspace_bytes(n).map_err(|e| e.to_string())?,
        )
        .map_err(|e| e.to_string())?;

        for scale_l in [1e-200_f64, 1e200_f64] {
            let x_sc: Vec<f64> = x_base.as_slice().iter().map(|&v| v * scale_l).collect();
            let mut l_upd = Mat::from_fn(n, n, |i, j| {
                if i >= j {
                    l_base[(i, j)] * scale_l
                } else {
                    0.0
                }
            });
            cholesky_rank1_update_in_place(l_upd.as_mut(), &x_sc, 0.8, &mut chol_ws)
                .map_err(|e| format!("extreme rank1_update scale={scale_l:e}: {e}"))?;
            push_f64(&mut payload, scale_l);
            push_u64(&mut payload, 0);
            push_f64(&mut payload, 0.8);
            push_mat(&mut payload, a_base.as_ref());
            push_f64_slice(&mut payload, x_base.as_slice());
            push_lower_mat(&mut payload, l_upd.as_ref());
            push_mat(&mut payload, empty.as_ref());

            let mut l_down = Mat::from_fn(n, n, |i, j| {
                if i >= j {
                    l_base[(i, j)] * scale_l
                } else {
                    0.0
                }
            });
            cholesky_rank1_downdate_in_place(l_down.as_mut(), &x_sc, 0.35, &mut chol_ws)
                .map_err(|e| format!("extreme rank1_downdate scale={scale_l:e}: {e}"))?;
            push_f64(&mut payload, scale_l);
            push_u64(&mut payload, 1);
            push_f64(&mut payload, 0.35);
            push_mat(&mut payload, a_base.as_ref());
            push_f64_slice(&mut payload, x_base.as_slice());
            push_lower_mat(&mut payload, l_down.as_ref());
            push_mat(&mut payload, empty.as_ref());
        }

        // Extreme-scale Cholesky::rank1_{update,downdate}_in_place on A * 1e±200 (L ~ 1e±100).
        for &(scale_a, scale_l) in &[(1e-200_f64, 1e-100_f64), (1e200_f64, 1e100_f64)] {
            let a_sc = Mat::from_fn(n, n, |i, j| a_base[(i, j)] * scale_a);
            let x_sc = Col::from_fn(n, |i| x_base[i] * scale_l);

            let mut chol_u = Cholesky::factor(a_sc.as_ref())
                .map_err(|e| format!("extreme Cholesky::factor scale={scale_a:e}: {e}"))?;
            chol_u
                .rank1_update_in_place(x_sc.as_ref(), 0.8, &mut chol_ws)
                .map_err(|e| format!("extreme Cholesky::rank1_update scale={scale_a:e}: {e}"))?;
            push_f64(&mut payload, scale_l);
            push_u64(&mut payload, 0);
            push_f64(&mut payload, 0.8);
            push_mat(&mut payload, a_base.as_ref());
            push_f64_slice(&mut payload, x_base.as_slice());
            push_mat(&mut payload, empty.as_ref());
            push_lower_mat(&mut payload, chol_u.lower_factor());

            let mut chol_d = Cholesky::factor(a_sc.as_ref())
                .map_err(|e| format!("extreme Cholesky::factor scale={scale_a:e}: {e}"))?;
            chol_d
                .rank1_downdate_in_place(x_sc.as_ref(), 0.35, &mut chol_ws)
                .map_err(|e| format!("extreme Cholesky::rank1_downdate scale={scale_a:e}: {e}"))?;
            push_f64(&mut payload, scale_l);
            push_u64(&mut payload, 1);
            push_f64(&mut payload, 0.35);
            push_mat(&mut payload, a_base.as_ref());
            push_f64_slice(&mut payload, x_base.as_slice());
            push_mat(&mut payload, empty.as_ref());
            push_lower_mat(&mut payload, chol_d.lower_factor());
        }
    }

    // -------------------------------------------------------------------------
    // 4. Negative controls: indefinite & singular downdates reject fail-closed
    //    with 0 mutated bytes (and SciPy independently rejects the target).
    // -------------------------------------------------------------------------
    push_u64(&mut payload, 2);
    {
        let n = 16_usize;
        let a = gen_spd(n, 6601);
        let x = gen_col(n, 6602);
        let alpha_indef = 100.0_f64;

        let mut chol = Cholesky::factor(a.as_ref()).map_err(|e| e.to_string())?;
        let before_chol = mat_bits(chol.lower_factor());
        let mut l_raw = chol.lower_factor().to_owned_mat();
        for j in 0..n {
            for i in 0..j {
                l_raw[(i, j)] = sentinel;
            }
        }
        let before_raw = mat_bits(l_raw.as_ref());

        let res_free =
            cholesky_rank1_downdate_in_place(l_raw.as_mut(), x.as_slice(), alpha_indef, &mut ws);
        if !matches!(res_free, Err(Error::NotPositiveDefinite { .. })) {
            return Err(format!(
                "expected NotPositiveDefinite on indefinite downdate, got {res_free:?}"
            ));
        }
        if mat_bits(l_raw.as_ref()) != before_raw {
            return Err("cholesky_rank1_downdate_in_place mutated bytes on failure".into());
        }

        let res_method = chol.rank1_downdate_in_place(x.as_ref(), alpha_indef, &mut ws);
        if !matches!(res_method, Err(Error::NotPositiveDefinite { .. })) {
            return Err(format!(
                "expected NotPositiveDefinite on Cholesky::rank1_downdate_in_place, got {res_method:?}"
            ));
        }
        if mat_bits(chol.lower_factor()) != before_chol {
            return Err("Cholesky::rank1_downdate_in_place mutated bytes on failure".into());
        }

        push_f64(&mut payload, alpha_indef);
        push_mat(&mut payload, a.as_ref());
        push_f64_slice(&mut payload, x.as_slice());
    }
    {
        // Exact singular boundary: I_4 - [0.5, 0.5, 0.5, 0.5]^T [0.5, 0.5, 0.5, 0.5] (||p||_2 == 1).
        let a = Mat::identity(4, 4);
        let x = Col::from_slice(&[0.5, 0.5, 0.5, 0.5]);
        let mut l_raw = a.clone();
        let before = mat_bits(l_raw.as_ref());
        let res = cholesky_rank1_downdate_in_place(l_raw.as_mut(), x.as_slice(), 1.0, &mut ws);
        if !matches!(res, Err(Error::NotPositiveDefinite { .. })) {
            return Err(format!(
                "expected NotPositiveDefinite on singular boundary, got {res:?}"
            ));
        }
        if mat_bits(l_raw.as_ref()) != before {
            return Err(
                "cholesky_rank1_downdate_in_place mutated bytes on singular boundary".into(),
            );
        }
        push_f64(&mut payload, 1.0);
        push_mat(&mut payload, a.as_ref());
        push_f64_slice(&mut payload, x.as_slice());
    }

    super::run_python_oracle(
        RANDOMIZED_RANK1_SCIPY_PY,
        &payload,
        "SciPy randomized SVD/SymEig & Cholesky rank-1 oracle",
    )
}
