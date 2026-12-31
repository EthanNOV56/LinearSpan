//! Wave 4 independent NumPy/SciPy differential fixtures (`LowRankWoodbury` `#35`,
//! `WeightedOrthogonalProjector` `#36`).

use linearspan::{
    CertifiedMgs2Projector, ExactAccumulator, IndicatorSubspace, LowRankWoodbury, Mat, MatRef, Par,
    WeightedOrthogonalProjector, Workspace, blas,
};

use crate::data::{gen_col, gen_dense, gen_spd};

use super::Fixtures;

impl Fixtures {
    pub(super) fn wave4_scipy(&mut self) -> Result<(), Box<dyn std::error::Error>> {
        let mut ws = Workspace::new();

        // 1. LowRankWoodbury::factor_low_rank_plus_diag[_with_par] across:
        //    - moderate kappa(D) (N=64, r=12, k_rhs=5) [Capacitance Cholesky fast path]
        //    - high-contrast kappa(D)=1e8 (N=80, r=16, k_rhs=4) [StabilizedQr path]
        //    - rank-deficient duplicate-row B (N=48, r=10, k_rhs=3)
        //    - r > N (N=6, r=10, k_rhs=3)
        for (idx, (n, r, k_rhs, kappa, dup_rows)) in [
            (64_usize, 12_usize, 5_usize, 10.0_f64, false),
            (80, 16, 4, 1e8, false),
            (48, 10, 3, 250.0, true),
            (6, 10, 3, 1e6, false),
        ]
        .into_iter()
        .enumerate()
        {
            let diag: Vec<f64> = (0..n)
                .map(|i| {
                    let t = ((i * 17 + 5) % n) as f64 / ((n - 1).max(1) as f64);
                    kappa.powf(t)
                })
                .collect();
            let scale = 1.0 / (n as f64).sqrt();
            let raw_b = gen_dense(r, n, 4101 + idx as u64 * 10);
            let mut b = Mat::from_fn(r, n, |i, j| raw_b[(i, j)] * scale);
            if dup_rows {
                for j in 0..n {
                    b[(0, j)] = 0.0;
                    b[(8, j)] = b[(1, j)];
                    b[(9, j)] = 2.0 * b[(2, j)] - b[(3, j)];
                }
            }
            let alpha = 1.85;
            let rhs = gen_col(n, 4102 + idx as u64 * 10);
            let rhs_mat = gen_dense(n, k_rhs, 4103 + idx as u64 * 10);

            let wb_auto = LowRankWoodbury::factor_low_rank_plus_diag(alpha, b.as_ref(), &diag)?;
            let wb_seq = LowRankWoodbury::factor_low_rank_plus_diag_with_par(
                alpha,
                b.as_ref(),
                &diag,
                Par::Seq,
            )?;
            let wb_4t = LowRankWoodbury::factor_low_rank_plus_diag_with_par(
                alpha,
                b.as_ref(),
                &diag,
                Par::Threads(4),
            )?;
            if wb_seq.log_det().to_bits() != wb_4t.log_det().to_bits() {
                return Err(
                    "LowRankWoodbury::factor_low_rank_plus_diag 1T vs 4T log_det mismatch".into(),
                );
            }

            let sol = wb_auto.solve(rhs.as_slice())?;
            let mut sol_ip = rhs.as_slice().to_vec();
            wb_seq.solve_in_place(&mut sol_ip, &mut ws)?;
            let sol_mat = wb_auto.solve_mat(rhs_mat.as_ref())?;
            let mut sol_mat_in = Mat::zeros(n, k_rhs);
            wb_4t.solve_mat_into(rhs_mat.as_ref(), sol_mat_in.as_mut(), &mut ws)?;
            if !crate::oracles::check_bitwise_eq_mat(sol_mat.as_ref(), sol_mat_in.as_ref()) {
                return Err(
                    "LowRankWoodbury solve_mat vs solve_mat_into(4T) bitwise mismatch".into(),
                );
            }

            self.vector(&[alpha]);
            self.vector(&diag);
            self.matrix(b.as_ref());
            self.vector(rhs.as_slice());
            self.matrix(rhs_mat.as_ref());
            self.vector(sol.as_slice());
            self.vector(&sol_ip);
            self.matrix(sol_mat.as_ref());
            self.matrix(sol_mat_in.as_ref());
            self.vector(&[wb_auto.log_det()]);
        }

        // 2. LowRankWoodbury::factor_general[_with_par] (D + U M U^T) with non-identity SPD M
        //    (det(M) << 1 and det(M) >> 1) across moderate kappa(D) and kappa(D)=1e8.
        for (idx, (n, r, k_rhs, kappa, m_scale)) in [
            (64_usize, 10_usize, 4_usize, 12.0_f64, 3.7_f64),
            (80, 14, 4, 1e8, 0.23),
        ]
        .into_iter()
        .enumerate()
        {
            let diag: Vec<f64> = (0..n)
                .map(|i| {
                    let t = ((i * 13 + 3) % n) as f64 / ((n - 1) as f64);
                    kappa.powf(t)
                })
                .collect();
            let u_scale = 1.0 / (n as f64).sqrt();
            let raw_u = gen_dense(n, r, 4201 + idx as u64 * 10);
            let u = Mat::from_fn(n, r, |i, j| raw_u[(i, j)] * u_scale);
            let raw_m = gen_spd(r, 4202 + idx as u64 * 10);
            let m = Mat::from_fn(r, r, |i, j| raw_m[(i, j)] * m_scale);
            let rhs = gen_col(n, 4203 + idx as u64 * 10);
            let rhs_mat = gen_dense(n, k_rhs, 4204 + idx as u64 * 10);

            let wb_auto = LowRankWoodbury::factor_general(&diag, u.as_ref(), m.as_ref())?;
            let wb_seq =
                LowRankWoodbury::factor_general_with_par(&diag, u.as_ref(), m.as_ref(), Par::Seq)?;
            let wb_4t = LowRankWoodbury::factor_general_with_par(
                &diag,
                u.as_ref(),
                m.as_ref(),
                Par::Threads(4),
            )?;
            if wb_seq.log_det().to_bits() != wb_4t.log_det().to_bits() {
                return Err("LowRankWoodbury::factor_general 1T vs 4T log_det mismatch".into());
            }

            let sol = wb_auto.solve(rhs.as_slice())?;
            let mut sol_ip = rhs.as_slice().to_vec();
            wb_seq.solve_in_place(&mut sol_ip, &mut ws)?;
            let sol_mat = wb_auto.solve_mat(rhs_mat.as_ref())?;
            let mut sol_mat_in = Mat::zeros(n, k_rhs);
            wb_4t.solve_mat_into(rhs_mat.as_ref(), sol_mat_in.as_mut(), &mut ws)?;

            self.vector(&diag);
            self.matrix(u.as_ref());
            self.matrix(m.as_ref());
            self.vector(rhs.as_slice());
            self.matrix(rhs_mat.as_ref());
            self.vector(sol.as_slice());
            self.vector(&sol_ip);
            self.matrix(sol_mat.as_ref());
            self.matrix(sol_mat_in.as_ref());
            self.vector(&[wb_auto.log_det()]);
        }

        // 3. WeightedOrthogonalProjector (`#36`) across:
        //    - None (unweighted, full-rank, m=72, k=10, k_rhs=4)
        //    - Constant (weighted kappa(W)=1e4, m=72, k=10, k_rhs=4)
        //    - Partition (weighted kappa(W)=1e6, kappa(X)=1e8, m=96, B=16 with empty & singleton
        //      blocks, k=10, k_rhs=5)
        //    - Partition collinear + piecewise-constant + k=0 edge cases (m=80, B=12, k=10, k_rhs=3)
        for (case_id, m, num_blocks, k, k_rhs, kappa_x, kappa_w, rank_def) in [
            (
                0_usize, 72_usize, 0_usize, 10_usize, 4_usize, 10.0_f64, 1.0_f64, false,
            ),
            (1, 72, 1, 10, 4, 50.0, 1e4, false),
            (2, 96, 16, 10, 5, 1e8, 1e6, false),
            (3, 80, 12, 10, 3, 25.0, 100.0, true),
            (4, 60, 10, 0, 4, 1.0, 50.0, false),
        ] {
            // Build block_ids: for num_blocks >= 2 include 2 empty blocks (1, 5) and 2 singleton
            // blocks (3 at row 0, 7 at row 1).
            let block_ids: Vec<usize> = if num_blocks <= 1 {
                vec![0; m]
            } else {
                (0..m)
                    .map(|i| match i {
                        0 => 3 % num_blocks,
                        1 => 7 % num_blocks,
                        _ => {
                            let mut b = (i * 7 + 2) % num_blocks;
                            if b == 1 || b == 5 || b == (3 % num_blocks) || b == (7 % num_blocks) {
                                b = (b + 2) % num_blocks;
                                if b == 1
                                    || b == 5
                                    || b == (3 % num_blocks)
                                    || b == (7 % num_blocks)
                                {
                                    b = 0;
                                }
                            }
                            b
                        }
                    })
                    .collect()
            };

            let weights: Vec<f64> = (0..m)
                .map(|i| {
                    if kappa_w == 1.0 {
                        1.0
                    } else {
                        let t = ((i * 17 + 3) % m) as f64 / ((m - 1) as f64);
                        kappa_w.powf(t - 0.5)
                    }
                })
                .collect();

            let w_sum_sqrt = weights.iter().sum::<f64>().sqrt();
            let block_scale = 1.5 / (w_sum_sqrt * (num_blocks.max(1) as f64));

            // Build X with controlled singular spectrum kappa_x (and collinear/piecewise-constant
            // columns when `rank_def` is set). Scale the piecewise-constant block shift by the
            // scalar `block_scale` so it remains strictly constant within each block while keeping
            // ||P_E^W X||_W = O(1) so kappa_W([E D_E^{-1/2}, X]) == kappa_x.
            let mut x = if k == 0 {
                Mat::zeros(m, 0)
            } else {
                let u_f =
                    crate::data::ls_to_faer(gen_dense(m, k, 4301 + case_id as u64 * 10).as_ref())
                        .qr()
                        .compute_thin_Q();
                let v_f =
                    crate::data::ls_to_faer(gen_dense(k, k, 4302 + case_id as u64 * 10).as_ref())
                        .qr()
                        .compute_thin_Q();
                Mat::from_fn(m, k, |i, j| {
                    let mut val = 0.0_f64;
                    for l in 0..k {
                        let sv = kappa_x.powf(-(l as f64) / ((k - 1).max(1) as f64));
                        val += u_f[(i, l)] * sv * v_f[(j, l)];
                    }
                    val / weights[i].sqrt() + block_scale * ((block_ids[i] + 1) as f64)
                })
            };
            if rank_def && k >= 6 {
                for i in 0..m {
                    // Piecewise-constant on partition blocks
                    x[(i, 2)] = block_scale * ((block_ids[i] as f64) * 3.25 - 1.5);
                    // Exact duplicate
                    x[(i, 5)] = x[(i, 0)];
                    // Linear combination of basis columns + block indicator
                    x[(i, 8)] = 1.75 * x[(i, 1)] - 0.5 * x[(i, 3)]
                        + 2.0 * block_scale * (block_ids[i] as f64);
                }
            }

            let indicator = match case_id {
                0 => IndicatorSubspace::None,
                1 => IndicatorSubspace::Constant,
                _ => IndicatorSubspace::Partition {
                    block_ids: &block_ids,
                    num_blocks,
                },
            };
            let w_opt = if case_id == 0 {
                None
            } else {
                Some(weights.as_slice())
            };

            let y_raw = gen_col(m, 4303 + case_id as u64 * 10);
            // Add large in-subspace signal so projection experiences real cancellation
            let y_vec: Vec<f64> = (0..m)
                .map(|i| {
                    let mut s = y_raw[i] + 2.5 * (block_ids[i] as f64 + 1.0);
                    if k > 0 {
                        s += 1.5 * x[(i, 0)];
                    }
                    s
                })
                .collect();
            let y_mat = gen_dense(m, k_rhs, 4304 + case_id as u64 * 10);

            let proj = WeightedOrthogonalProjector::build(m, indicator, w_opt, x.as_ref(), None)?;
            let yp = proj.project(&y_vec)?;
            let mut yp_ip = y_vec.clone();
            proj.project_in_place(&mut yp_ip, &mut ws)?;
            let ym = proj.project_mat(y_mat.as_ref())?;
            let mut ym_into = Mat::from_fn_row_major(m, k_rhs, |_, _| 0.0);
            proj.project_mat_into(y_mat.as_ref(), ym_into.as_mut(), &mut ws)?;

            // Build dense E matrix (m x num_blocks) for SciPy reference
            let e_mat = if num_blocks == 0 {
                Mat::zeros(m, 0)
            } else {
                Mat::from_fn(
                    m,
                    num_blocks,
                    |i, b| {
                        if block_ids[i] == b { 1.0 } else { 0.0 }
                    },
                )
            };

            self.vector(&weights);
            if num_blocks > 0 {
                self.matrix(e_mat.as_ref());
            }
            if k > 0 {
                self.matrix(x.as_ref());
            }
            self.vector(&y_vec);
            self.matrix(y_mat.as_ref());
            self.vector(yp.as_slice());
            self.vector(&yp_ip);
            self.matrix(ym.as_ref());
            self.matrix(ym_into.as_ref());
            self.vector(&[
                proj.indicator_rank() as f64,
                proj.basis_rank() as f64,
                proj.subspace_rank() as f64,
                proj.complement_dim() as f64,
            ]);
        }

        Ok(())
    }
}

fn push_u64(buf: &mut Vec<u8>, v: u64) {
    buf.extend_from_slice(&v.to_le_bytes());
}

fn push_f64_slice(buf: &mut Vec<u8>, xs: &[f64]) {
    push_u64(buf, xs.len() as u64);
    for &x in xs {
        buf.extend_from_slice(&x.to_le_bytes());
    }
}

fn push_u64_slice(buf: &mut Vec<u8>, xs: &[u64]) {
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

const WAVE4_EXACT_SCIPY_PY: &str = r#"
from decimal import Decimal, localcontext
from fractions import Fraction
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

def read_u64_vec():
    global pos
    n = read_u64()
    out = list(struct.unpack_from(f"<{n}Q", buf, pos))
    pos += 8 * n
    return out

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

def f64_from_bits(bits):
    return struct.unpack("<d", struct.pack("<Q", bits))[0]

def bits_from_f64(val):
    return struct.unpack("<Q", struct.pack("<d", val))[0]

# 1. ExactAccumulator::{try_add_weighted_u64, try_finalize_div_u128} vs exact Fraction RNE.
n_acc_cases = read_u64()
for cid in range(n_acc_cases):
    n_terms = read_u64()
    div_lo = read_u64()
    div_hi = read_u64()
    divisor = div_lo | (div_hi << 64)
    got_bits = read_u64()
    total = Fraction(0)
    for _ in range(n_terms):
        x_bits = read_u64()
        w = read_u64()
        total += Fraction(f64_from_bits(x_bits)) * w
    q = total / divisor
    want_val = float(q)
    if want_val == 0.0 and total < 0:
        want_bits = 1 << 63
    else:
        want_bits = bits_from_f64(want_val)
    if got_bits != want_bits:
        raise AssertionError(
            f"ExactAccumulator weighted div case {cid}: got 0x{got_bits:016x} != want 0x{want_bits:016x}"
        )

# 2. dd_add_lanes_in_place & dd_add_sq_lanes_in_place vs exact Fraction arithmetic.
hi0 = read_f64_vec()
lo0 = read_f64_vec()
x_add = read_f64_vec()
hi_got = read_f64_vec()
lo_got = read_f64_vec()
for i in range(len(x_add)):
    exact = Fraction(float(hi0[i])) + Fraction(float(lo0[i])) + Fraction(float(x_add[i]))
    got = Fraction(float(hi_got[i])) + Fraction(float(lo_got[i]))
    scale = max(abs(exact), abs(Fraction(float(hi0[i]))), abs(Fraction(float(x_add[i]))), Fraction(1, 2**1074))
    err = float(abs(got - exact) / scale)
    if err > 2.0**-102:
        raise AssertionError(f"dd_add_lanes_in_place lane {i}: rel err {err:.3e} > 2^-102")

s_hi0 = read_f64_vec()
s_lo0 = read_f64_vec()
q_hi0 = read_f64_vec()
q_lo0 = read_f64_vec()
x_sq = read_f64_vec()
s_hi_got = read_f64_vec()
s_lo_got = read_f64_vec()
q_hi_got = read_f64_vec()
q_lo_got = read_f64_vec()
for i in range(len(x_sq)):
    fx = Fraction(float(x_sq[i]))
    ex_s = Fraction(float(s_hi0[i])) + Fraction(float(s_lo0[i])) + fx
    gt_s = Fraction(float(s_hi_got[i])) + Fraction(float(s_lo_got[i]))
    sc_s = max(abs(ex_s), abs(Fraction(float(s_hi0[i]))), abs(fx), Fraction(1, 2**1074))
    if float(abs(gt_s - ex_s) / sc_s) > 2.0**-102:
        raise AssertionError(f"dd_add_sq_lanes_in_place sum lane {i} exceeded 2^-102")
    ex_q = Fraction(float(q_hi0[i])) + Fraction(float(q_lo0[i])) + fx * fx
    gt_q = Fraction(float(q_hi_got[i])) + Fraction(float(q_lo_got[i]))
    sc_q = max(abs(ex_q), abs(Fraction(float(q_hi0[i]))), abs(fx * fx), Fraction(1, 2**1074))
    if float(abs(gt_q - ex_q) / sc_q) > 2.0**-102:
        raise AssertionError(f"dd_add_sq_lanes_in_place sq lane {i} exceeded 2^-102")

# 3. Bit-preserving RowMajor <-> STb pack/unpack (B in {4, 8, 16}).
n_stb_cases = read_u64()
for cid in range(n_stb_cases):
    b_width = read_u64()
    nrows = read_u64()
    stride = read_u64()
    c0 = read_u64()
    b_len = read_u64()
    pad_bits = read_u64()
    guard_bits = read_u64()
    src = read_u64_vec()
    tile = read_u64_vec()
    dst = read_u64_vec()
    for r in range(nrows):
        for c in range(b_width):
            want = src[r * stride + c0 + c] if c < b_len else pad_bits
            if tile[r * b_width + c] != want:
                raise AssertionError(f"STb pack B={b_width} case {cid} ({r},{c}) bit mismatch")
        for c in range(stride):
            want = src[r * stride + c] if (c0 <= c < c0 + b_len) else guard_bits
            if dst[r * stride + c] != want:
                raise AssertionError(f"STb unpack B={b_width} case {cid} ({r},{c}) bit mismatch")

# 4. WeightedOrthogonalProjector::{build_full_rank, build_into, build_full_rank_into} vs SciPy QR.
n_proj_cases = read_u64()
for cid in range(n_proj_cases):
    w = read_f64_vec()
    e_mat = read_mat()
    x_mat = read_mat()
    y_vec = read_f64_vec()
    y_mat = read_mat()
    yp_fr = read_f64_vec()
    ym_fr = read_mat()
    yp_v = read_f64_vec()
    ym_v = read_mat()
    yp_vfr = read_f64_vec()
    ym_vfr = read_mat()

    sw = np.sqrt(w)
    inv_sw = 1.0 / sw
    a_full = np.hstack([e_mat, x_mat])
    aw = sw[:, None] * a_full
    q_ref, _ = la.qr(aw, mode="economic")
    yw = sw * y_vec
    ref_y = (yw - q_ref @ (q_ref.T @ yw)) * inv_sw
    ymw = sw[:, None] * y_mat
    ref_ym = (ymw - q_ref @ (q_ref.T @ ymw)) * inv_sw[:, None]

    denom_y = max(float(la.norm(ref_y)), 1.0)
    denom_ym = max(float(la.norm(ref_ym, "fro")), 1.0)
    for tag, got_y, got_ym in (
        ("build_full_rank", yp_fr, ym_fr),
        ("build_into", yp_v, ym_v),
        ("build_full_rank_into", yp_vfr, ym_vfr),
    ):
        ey = float(la.norm(got_y - ref_y)) / denom_y
        eym = float(la.norm(got_ym - ref_ym, "fro")) / denom_ym
        if ey > 1e-11 or eym > 1e-11:
            raise AssertionError(
                f"WeightedOrthogonalProjector {tag} case {cid}: ey={ey:.3e}, eym={eym:.3e}"
            )

# 5. Issue #62: WeightedOrthogonalProjector incremental append 0-ULP parity & SciPy QR check.
n_inc_cases = read_u64()
for cid in range(n_inc_cases):
    w = read_f64_vec()
    e_mat = read_mat()
    x_mat = read_mat()
    y_vec = read_f64_vec()
    yp_batch_bits = read_u64_vec()
    yp_inc_bits = read_u64_vec()
    if yp_batch_bits != yp_inc_bits:
        raise AssertionError(f"WeightedOrthogonalProjector append case {cid}: 0-ULP bit mismatch")
    yp = np.array([f64_from_bits(b) for b in yp_inc_bits], dtype="<f8")
    sw = np.sqrt(w)
    a_full = np.hstack([e_mat, x_mat])
    q_ref, _ = la.qr(sw[:, None] * a_full, mode="economic")
    yw = sw * y_vec
    ref_y = (yw - q_ref @ (q_ref.T @ yw)) / sw
    ey = float(la.norm(yp - ref_y)) / max(float(la.norm(ref_y)), 1.0)
    if ey > 1e-11:
        raise AssertionError(f"WeightedOrthogonalProjector append case {cid}: rel err {ey:.3e} > 1e-11")

# 6. Issue #62: CertifiedMgs2Projector exact Decimal + SciPy certification verification.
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

n_cert_cases = read_u64()
for cid in range(n_cert_cases):
    w = read_f64_vec()
    b_mat = read_mat()
    q_got = read_mat()
    r_got = read_mat()
    y_vec = read_f64_vec()
    yp_got = read_f64_vec()
    delta_got = read_f64_vec()
    lev_got = read_f64_vec()
    meta = read_f64_vec()
    phi_q_got, omega_r_got = float(meta[0]), float(meta[1])

    # Exact Frobenius orthogonality defect ||Q^T W Q - I||_F and ||R^{-1}||_2
    with localcontext() as ctx:
        ctx.prec = 110
        m, r = q_got.shape
        w_d = [Decimal.from_float(float(v)) for v in w]
        q_d = [[Decimal.from_float(float(q_got[i, j])) for j in range(r)] for i in range(m)]
        gram_err_sq = Decimal(0)
        for a in range(r):
            for b in range(r):
                s = sum(w_d[i] * q_d[i][a] * q_d[i][b] for i in range(m))
                if a == b:
                    s -= Decimal(1)
                gram_err_sq += s * s
        exact_phi_q = float(gram_err_sq.sqrt())
    if not (phi_q_got >= exact_phi_q * (1.0 - 1e-12)):
        raise AssertionError(
            f"CertifiedMgs2Projector case {cid}: phi_q={phi_q_got:.3e} < exact={exact_phi_q:.3e}"
        )

    sv_r = la.svdvals(r_got)
    exact_rinv_2 = 1.0 / float(sv_r[-1])
    if not (omega_r_got >= exact_rinv_2 * (1.0 - 1e-12)):
        raise AssertionError(
            f"CertifiedMgs2Projector case {cid}: omega_r={omega_r_got:.3e} < ||R^-1||_2={exact_rinv_2:.3e}"
        )

    lev_ref = np.sum(q_got * q_got, axis=1)
    lev_err = float(np.max(np.abs(lev_got - lev_ref))) / max(float(np.max(lev_ref)), 1.0)
    if lev_err > 1e-13:
        raise AssertionError(f"CertifiedMgs2Projector case {cid}: row_leverage_sq err={lev_err:.3e}")

    y_exact_d = exact_dec_proj(b_mat, w, y_vec)
    with localcontext() as ctx:
        ctx.prec = 110
        for i in range(len(y_vec)):
            true_err = float(abs(Decimal.from_float(float(yp_got[i])) - y_exact_d[i]))
            if not (true_err <= float(delta_got[i])):
                raise AssertionError(
                    f"CertifiedMgs2Projector case {cid} row {i}: true_err={true_err:.3e} > delta={delta_got[i]:.3e}"
                )

if pos != len(buf):
    raise AssertionError(f"trailing bytes in Wave 4 oracle stream: {len(buf) - pos}")
print(
    f"Wave 4 exact-rational & SciPy oracle PASS "
    f"({n_acc_cases} Fraction RNE cases, {len(x_add)}+{len(x_sq)} DD lanes, "
    f"{n_stb_cases} STb layouts, {n_proj_cases} projector cases, "
    f"{n_inc_cases} incremental append cases, {n_cert_cases} certified MGS2 cases)"
)
"#;

/// Run Wave 4 independent Python `fractions.Fraction` exact-rational RNE and NumPy/SciPy
/// differential checks for `ExactAccumulator` weighted `u128` division, SIMD DD EFT lanes,
/// bit-preserving `STb` pack/unpack, and `WeightedOrthogonalProjector::{build_full_rank,
/// build_into, build_full_rank_into}`.
pub(super) fn run_wave4_exact_and_scipy_oracles() -> Result<(), String> {
    let mut payload = Vec::new();

    // 1. ExactAccumulator::{try_add_weighted_u64, try_finalize_div_u128} exact-rational RNE cases.
    let tiny = f64::from_bits(1);
    let max_subnormal = f64::from_bits((1_u64 << 52) - 1);
    let acc_cases: &[(&[(f64, u64)], u128)] = &[
        // Midpoint tie-to-even: even LSB rounds down, odd LSB rounds up (positive & negative).
        (&[(1.0, (1_u64 << 53) + 1)], 2),
        (&[(1.0, (1_u64 << 53) + 3)], 2),
        (&[(-1.0, (1_u64 << 53) + 1)], 2),
        (&[(-1.0, (1_u64 << 53) + 3)], 2),
        // Midpoint plus tiny sticky bit rounds strictly away from tie.
        (&[(1.0, (1_u64 << 53) + 1), (2.0_f64.powi(-100), 1)], 2),
        // Subnormal & subnormal midpoint tie-to-even + signed -0.0 underflow.
        (&[(tiny, 1)], 2),
        (&[(tiny, 3)], 2),
        (&[(tiny, 1), (tiny, 2)], 4),
        (&[(-tiny, 1)], 4),
        (&[(-tiny, 1)], 2),
        // Subnormal-to-normal carry boundary: (2^52 - 0.5) * 2^-1074 -> 2^-1022.
        (&[(max_subnormal, 2), (tiny, 1)], 2),
        // Wide u128 divisors with massive cancellation & u64::MAX weights.
        (
            &[
                (2.0_f64.powi(100), u64::MAX),
                (-2.0_f64.powi(100), u64::MAX),
                (1.0, 1_000_000_000_000_000_000),
                (2.0_f64.powi(-60), 7),
            ],
            (1_u128 << 100) + 1_234_567_890_123_456_789,
        ),
        (
            &[
                (f64::MAX, u64::MAX),
                (-f64::MAX, u64::MAX - 1),
                (1.25, 1_000_000_000_000),
            ],
            u128::MAX,
        ),
        // Exact numerator exceeds f64::MAX, yet exact quotient is finite normal f64.
        (&[(1e300, u64::MAX), (1e300, u64::MAX)], (1_u128 << 70) + 17),
        (
            &[(-1e300, u64::MAX), (3.5, 99)],
            (1_u128 << 80) + 999_999_937,
        ),
    ];
    push_u64(&mut payload, acc_cases.len() as u64);
    for &(terms, divisor) in acc_cases {
        let mut acc = ExactAccumulator::new();
        for &(x, w) in terms {
            acc.try_add_weighted_u64(x, w)
                .map_err(|e| format!("try_add_weighted_u64: {e}"))?;
        }
        let got = acc
            .try_finalize_div_u128(divisor)
            .map_err(|e| format!("try_finalize_div_u128: {e}"))?;
        push_u64(&mut payload, terms.len() as u64);
        push_u64(&mut payload, divisor as u64);
        push_u64(&mut payload, (divisor >> 64) as u64);
        push_u64(&mut payload, got.to_bits());
        for &(x, w) in terms {
            push_u64(&mut payload, x.to_bits());
            push_u64(&mut payload, w);
        }
    }

    // 2. dd_add_lanes_in_place & dd_add_sq_lanes_in_place (19 lanes incl. top-binade rescue).
    let n_dd = 19_usize;
    let a_edge = -2.0_f64.powi(1022) + 2.0_f64.powi(970);
    let hi0: Vec<f64> = (0..n_dd)
        .map(|i| match i {
            0 => a_edge,
            1 => 1e16,
            2 => -1e16,
            3 => tiny,
            _ => ((i as f64) * 1.375) - 7.25,
        })
        .collect();
    let lo0: Vec<f64> = (0..n_dd)
        .map(|i| {
            if i == 0 {
                0.0
            } else {
                ((i as f64) - 9.0) * 1e-18
            }
        })
        .collect();
    let x_add: Vec<f64> = (0..n_dd)
        .map(|i| match i {
            0 => f64::MAX,
            1 => 1.125,
            2 => 2.0_f64.powi(-40),
            3 => tiny * 3.0,
            _ => ((i as f64) * -0.625) + 3.125,
        })
        .collect();
    let mut hi_got = hi0.clone();
    let mut lo_got = lo0.clone();
    blas::dd_add_lanes_in_place(&mut hi_got, &mut lo_got, &x_add)
        .map_err(|e| format!("dd_add_lanes_in_place: {e}"))?;
    push_f64_slice(&mut payload, &hi0);
    push_f64_slice(&mut payload, &lo0);
    push_f64_slice(&mut payload, &x_add);
    push_f64_slice(&mut payload, &hi_got);
    push_f64_slice(&mut payload, &lo_got);

    let s_hi0: Vec<f64> = (0..n_dd)
        .map(|i| if i == 0 { 1e16 } else { (i as f64) * 0.5 - 4.0 })
        .collect();
    let s_lo0: Vec<f64> = (0..n_dd).map(|i| (i as f64) * 1e-18).collect();
    let q_hi0: Vec<f64> = (0..n_dd)
        .map(|i| if i == 0 { 1e16 } else { (i as f64) * 2.25 })
        .collect();
    let q_lo0: Vec<f64> = (0..n_dd).map(|i| -(i as f64) * 1e-18).collect();
    let x_sq: Vec<f64> = (0..n_dd)
        .map(|i| match i {
            0 => 1.0 + 2.0_f64.powi(-26),
            1 => tiny,
            2 => 2.0_f64.powi(200),
            _ => ((i as f64) - 8.5) * 0.75,
        })
        .collect();
    let mut s_hi_got = s_hi0.clone();
    let mut s_lo_got = s_lo0.clone();
    let mut q_hi_got = q_hi0.clone();
    let mut q_lo_got = q_lo0.clone();
    blas::dd_add_sq_lanes_in_place(
        &mut s_hi_got,
        &mut s_lo_got,
        &mut q_hi_got,
        &mut q_lo_got,
        &x_sq,
    )
    .map_err(|e| format!("dd_add_sq_lanes_in_place: {e}"))?;
    push_f64_slice(&mut payload, &s_hi0);
    push_f64_slice(&mut payload, &s_lo0);
    push_f64_slice(&mut payload, &q_hi0);
    push_f64_slice(&mut payload, &q_lo0);
    push_f64_slice(&mut payload, &x_sq);
    push_f64_slice(&mut payload, &s_hi_got);
    push_f64_slice(&mut payload, &s_lo_got);
    push_f64_slice(&mut payload, &q_hi_got);
    push_f64_slice(&mut payload, &q_lo_got);

    // 3. Bit-preserving RowMajor <-> STb pack/unpack across B in {4, 8, 16}.
    let stb_nrows = 17_usize;
    let stb_stride = 23_usize;
    let pad_bits = 0xdead_beef_cafe_babe_u64;
    let guard_bits = 0x55aa_55aa_55aa_55aa_u64;
    let stb_src: Vec<f64> = (0..stb_nrows * stb_stride)
        .map(|idx| match idx % 13 {
            0 => -0.0,
            1 => tiny,
            2 => f64::from_bits(0x7ff0_0000_0000_0123),
            3 => f64::from_bits(0xfff8_0000_0000_4321),
            4 => f64::INFINITY,
            5 => f64::NEG_INFINITY,
            _ => (idx as f64) * 0.375 - 11.5,
        })
        .collect();
    let stb_src_bits: Vec<u64> = stb_src.iter().map(|v| v.to_bits()).collect();
    push_u64(&mut payload, 3);
    {
        let mut tile = vec![0.0_f64; stb_nrows * 4];
        let mut dst = vec![f64::from_bits(guard_bits); stb_nrows * stb_stride];
        blas::pack_row_major_to_stb_tile::<4>(
            &stb_src, stb_nrows, stb_stride, 2, 3, pad_bits, &mut tile,
        )
        .map_err(|e| format!("pack STb<4>: {e}"))?;
        blas::unpack_stb_tile_to_row_major::<4>(&tile, stb_nrows, &mut dst, stb_stride, 2, 3)
            .map_err(|e| format!("unpack STb<4>: {e}"))?;
        for v in [
            4_u64,
            stb_nrows as u64,
            stb_stride as u64,
            2,
            3,
            pad_bits,
            guard_bits,
        ] {
            push_u64(&mut payload, v);
        }
        push_u64_slice(&mut payload, &stb_src_bits);
        let tile_bits: Vec<u64> = tile.iter().map(|v| v.to_bits()).collect();
        let dst_bits: Vec<u64> = dst.iter().map(|v| v.to_bits()).collect();
        push_u64_slice(&mut payload, &tile_bits);
        push_u64_slice(&mut payload, &dst_bits);
    }
    {
        let mut tile = vec![0.0_f64; stb_nrows * 8];
        let mut dst = vec![f64::from_bits(guard_bits); stb_nrows * stb_stride];
        blas::pack_row_major_to_stb_tile::<8>(
            &stb_src, stb_nrows, stb_stride, 5, 8, pad_bits, &mut tile,
        )
        .map_err(|e| format!("pack STb<8>: {e}"))?;
        blas::unpack_stb_tile_to_row_major::<8>(&tile, stb_nrows, &mut dst, stb_stride, 5, 8)
            .map_err(|e| format!("unpack STb<8>: {e}"))?;
        for v in [
            8_u64,
            stb_nrows as u64,
            stb_stride as u64,
            5,
            8,
            pad_bits,
            guard_bits,
        ] {
            push_u64(&mut payload, v);
        }
        push_u64_slice(&mut payload, &stb_src_bits);
        let tile_bits: Vec<u64> = tile.iter().map(|v| v.to_bits()).collect();
        let dst_bits: Vec<u64> = dst.iter().map(|v| v.to_bits()).collect();
        push_u64_slice(&mut payload, &tile_bits);
        push_u64_slice(&mut payload, &dst_bits);
    }
    {
        let mut tile = vec![0.0_f64; stb_nrows * 16];
        let mut dst = vec![f64::from_bits(guard_bits); stb_nrows * stb_stride];
        blas::pack_row_major_to_stb_tile::<16>(
            &stb_src, stb_nrows, stb_stride, 4, 13, pad_bits, &mut tile,
        )
        .map_err(|e| format!("pack STb<16>: {e}"))?;
        blas::unpack_stb_tile_to_row_major::<16>(&tile, stb_nrows, &mut dst, stb_stride, 4, 13)
            .map_err(|e| format!("unpack STb<16>: {e}"))?;
        for v in [
            16_u64,
            stb_nrows as u64,
            stb_stride as u64,
            4,
            13,
            pad_bits,
            guard_bits,
        ] {
            push_u64(&mut payload, v);
        }
        push_u64_slice(&mut payload, &stb_src_bits);
        let tile_bits: Vec<u64> = tile.iter().map(|v| v.to_bits()).collect();
        let dst_bits: Vec<u64> = dst.iter().map(|v| v.to_bits()).collect();
        push_u64_slice(&mut payload, &tile_bits);
        push_u64_slice(&mut payload, &dst_bits);
    }

    // 4. WeightedOrthogonalProjector::{build_full_rank, build_into, build_full_rank_into} vs SciPy.
    let proj_cases = [
        (64_usize, 8_usize, 4_usize, 4_usize, true),
        (72, 10, 10, 4, false),
    ];
    push_u64(&mut payload, proj_cases.len() as u64);
    for (cid, &(m, num_blocks, k, k_rhs, row_major)) in proj_cases.iter().enumerate() {
        let block_ids: Vec<usize> = (0..m).map(|i| (i * 7 + 3) % num_blocks).collect();
        let weights: Vec<f64> = (0..m)
            .map(|i| 0.5 + 0.25 * ((i * 5 + 1) % 13) as f64)
            .collect();
        let x_cm = gen_dense(m, k, 4901 + cid as u64 * 10);
        let x = if row_major { x_cm.to_row_major() } else { x_cm };
        let y_vec = gen_col(m, 4902 + cid as u64 * 10);
        let y_mat = gen_dense(m, k_rhs, 4903 + cid as u64 * 10);
        let ind = IndicatorSubspace::Partition {
            block_ids: &block_ids,
            num_blocks,
        };

        let proj_fr =
            WeightedOrthogonalProjector::build_full_rank(m, ind, Some(&weights), x.as_ref(), None)
                .map_err(|e| format!("build_full_rank case {cid}: {e}"))?;
        let mut ws_fr = Workspace::with_capacity_bytes(
            proj_fr.workspace_bytes().max(
                proj_fr
                    .project_mat_workspace_bytes(k_rhs)
                    .map_err(|e| e.to_string())?,
            ),
        )
        .map_err(|e| e.to_string())?;
        let mut yp_fr = y_vec.as_slice().to_vec();
        proj_fr
            .project_in_place_with_frame(&mut yp_fr, ws_fr.scope())
            .map_err(|e| e.to_string())?;
        let mut ym_fr = Mat::zeros(m, k_rhs);
        proj_fr
            .project_mat_into_with_frame(y_mat.as_ref(), ym_fr.as_mut(), ws_fr.scope())
            .map_err(|e| e.to_string())?;

        let view_bytes = WeightedOrthogonalProjector::build_workspace_bytes(m, num_blocks, k)
            .map_err(|e| e.to_string())?
            + WeightedOrthogonalProjector::mat_project_workspace_bytes(m, k, k_rhs)
                .map_err(|e| e.to_string())?
            + WeightedOrthogonalProjector::project_workspace_bytes(k).map_err(|e| e.to_string())?;
        let mut ws_view = Workspace::with_capacity_bytes(view_bytes).map_err(|e| e.to_string())?;
        let mut yp_v = y_vec.as_slice().to_vec();
        let mut ym_v = Mat::zeros(m, k_rhs);
        {
            let (view, mut rem) = WeightedOrthogonalProjector::build_into(
                m,
                ind,
                Some(&weights),
                x.as_ref(),
                None,
                ws_view.scope(),
            )
            .map_err(|e| format!("build_into case {cid}: {e}"))?;
            view.project_in_place_with_frame(&mut yp_v, rem.reborrow())
                .map_err(|e| e.to_string())?;
            view.project_mat_into_with_frame(y_mat.as_ref(), ym_v.as_mut(), rem.reborrow())
                .map_err(|e| e.to_string())?;
        }
        let mut yp_vfr = y_vec.as_slice().to_vec();
        let mut ym_vfr = Mat::zeros(m, k_rhs);
        {
            let (view_fr, mut rem_fr) = WeightedOrthogonalProjector::build_full_rank_into(
                m,
                ind,
                Some(&weights),
                x.as_ref(),
                None,
                ws_view.scope(),
            )
            .map_err(|e| format!("build_full_rank_into case {cid}: {e}"))?;
            view_fr
                .project_in_place_with_frame(&mut yp_vfr, rem_fr.reborrow())
                .map_err(|e| e.to_string())?;
            view_fr
                .project_mat_into_with_frame(y_mat.as_ref(), ym_vfr.as_mut(), rem_fr.reborrow())
                .map_err(|e| e.to_string())?;
        }

        let e_mat = Mat::from_fn(
            m,
            num_blocks,
            |i, b| {
                if block_ids[i] == b { 1.0 } else { 0.0 }
            },
        );
        push_f64_slice(&mut payload, &weights);
        push_mat(&mut payload, e_mat.as_ref());
        push_mat(&mut payload, x.as_ref());
        push_f64_slice(&mut payload, y_vec.as_slice());
        push_mat(&mut payload, y_mat.as_ref());
        push_f64_slice(&mut payload, &yp_fr);
        push_mat(&mut payload, ym_fr.as_ref());
        push_f64_slice(&mut payload, &yp_v);
        push_mat(&mut payload, ym_v.as_ref());
        push_f64_slice(&mut payload, &yp_vfr);
        push_mat(&mut payload, ym_vfr.as_ref());
    }

    // 5. Issue #62: WeightedOrthogonalProjector incremental append 0-ULP parity vs build & SciPy.
    {
        let m = 72_usize;
        let num_blocks = 8_usize;
        let k = 8_usize;
        let block_ids: Vec<usize> = (0..m).map(|i| (i * 5 + 3) % num_blocks).collect();
        let weights: Vec<f64> = (0..m)
            .map(|i| 0.5 + 0.25 * ((i * 7 + 1) % 11) as f64)
            .collect();
        let x = gen_dense(m, k, 6250);
        let y_vec = gen_col(m, 6251);
        let ind = IndicatorSubspace::Partition {
            block_ids: &block_ids,
            num_blocks,
        };
        let p_batch = WeightedOrthogonalProjector::build(m, ind, Some(&weights), x.as_ref(), None)
            .map_err(|e| format!("append oracle build: {e}"))?;
        let mut p_inc = WeightedOrthogonalProjector::with_capacity(m, ind, Some(&weights), k, None)
            .map_err(|e| format!("append oracle with_capacity: {e}"))?;
        let bytes = WeightedOrthogonalProjector::append_col_workspace_bytes(m, k)
            .map_err(|e| e.to_string())?;
        let mut ws_inc = Workspace::with_capacity_bytes(bytes).map_err(|e| e.to_string())?;
        for j in 0..k {
            let col: Vec<f64> = (0..m).map(|i| x[(i, j)]).collect();
            p_inc
                .append_col_in_place_with_frame(&col, ws_inc.scope())
                .map_err(|e| format!("append oracle col {j}: {e}"))?;
        }
        let yp_b = p_batch
            .project(y_vec.as_slice())
            .map_err(|e| e.to_string())?;
        let yp_i = p_inc.project(y_vec.as_slice()).map_err(|e| e.to_string())?;
        let e_mat = Mat::from_fn(
            m,
            num_blocks,
            |i, b| {
                if block_ids[i] == b { 1.0 } else { 0.0 }
            },
        );
        let yp_b_bits: Vec<u64> = yp_b.as_slice().iter().map(|v| v.to_bits()).collect();
        let yp_i_bits: Vec<u64> = yp_i.as_slice().iter().map(|v| v.to_bits()).collect();
        push_u64(&mut payload, 1);
        push_f64_slice(&mut payload, &weights);
        push_mat(&mut payload, e_mat.as_ref());
        push_mat(&mut payload, x.as_ref());
        push_f64_slice(&mut payload, y_vec.as_slice());
        push_u64_slice(&mut payload, &yp_b_bits);
        push_u64_slice(&mut payload, &yp_i_bits);
    }

    // 6. Issue #62: CertifiedMgs2Projector exact 110-digit Decimal + SciPy certification oracle:
    //    (a) well-conditioned m=600, r=8 unweighted
    //    (b) ill-conditioned kappa=1e8 unweighted (m=64, r=6)
    //    (c) ill-conditioned kappa=1e12 weighted kappa(W)=1e4 (m=64, r=6)
    //    (d) adversarial tie-breaking B=[1,2,3,4,5], y=[1,2,3,4,5]
    //    (e) adversarial tie-breaking B=[1,2,3,4,5], r=[0,0,0,1,2]
    push_u64(&mut payload, 5);
    let mut push_cert_case = |b_mat: &Mat<f64>,
                              w_opt: Option<&[f64]>,
                              y_vec: &[f64],
                              rel_tol: Option<f64>|
     -> Result<(), String> {
        let m = b_mat.nrows();
        let proj = CertifiedMgs2Projector::build(m, w_opt, b_mat.as_ref(), rel_tol)
            .map_err(|e| format!("CertifiedMgs2Projector::build: {e}"))?;
        if proj.basis_rank() != b_mat.ncols() {
            return Err(format!(
                "CertifiedMgs2Projector expected full rank {}, got {}",
                b_mat.ncols(),
                proj.basis_rank()
            ));
        }
        let (yp, delta) = proj
            .project_certified(y_vec)
            .map_err(|e| format!("project_certified: {e}"))?;
        let w_full: Vec<f64> = match w_opt {
            Some(w) => w.to_vec(),
            None => vec![1.0; m],
        };
        push_f64_slice(&mut payload, &w_full);
        push_mat(&mut payload, b_mat.as_ref());
        push_mat(&mut payload, proj.basis());
        push_mat(&mut payload, proj.r_factor());
        push_f64_slice(&mut payload, y_vec);
        push_f64_slice(&mut payload, yp.as_slice());
        push_f64_slice(&mut payload, delta.as_slice());
        push_f64_slice(&mut payload, proj.row_leverage_sq());
        push_f64_slice(
            &mut payload,
            &[proj.orthogonality_defect(), proj.r_inv_norm_bound()],
        );
        Ok(())
    };

    // (a) well-conditioned m=600, r=8 unweighted
    {
        let b600 = gen_dense(600, 8, 6260);
        let y600 = gen_col(600, 6261);
        push_cert_case(&b600, None, y600.as_slice(), None)?;
    }
    // (b) ill-conditioned kappa=1e8 unweighted (m=64, r=6)
    {
        let m = 64_usize;
        let r = 6_usize;
        let u_f = crate::data::ls_to_faer(gen_dense(m, r, 6262).as_ref())
            .qr()
            .compute_thin_Q();
        let v_f = crate::data::ls_to_faer(gen_dense(r, r, 6263).as_ref())
            .qr()
            .compute_thin_Q();
        let b_ill = Mat::from_fn(m, r, |i, j| {
            let mut s = 0.0;
            for l in 0..r {
                let sv = 1e8_f64.powf(-(l as f64) / ((r - 1) as f64));
                s += u_f[(i, l)] * sv * v_f[(j, l)];
            }
            s
        });
        let y_ill = gen_col(m, 6264);
        push_cert_case(&b_ill, None, y_ill.as_slice(), Some(1e-14))?;
    }
    // (c) ill-conditioned kappa=1e12 weighted kappa(W)=1e4 (m=64, r=6)
    {
        let m = 64_usize;
        let r = 6_usize;
        let w: Vec<f64> = (0..m)
            .map(|i| 1e4_f64.powf(((i * 13 + 5) % m) as f64 / ((m - 1) as f64) - 0.5))
            .collect();
        let u_f = crate::data::ls_to_faer(gen_dense(m, r, 6265).as_ref())
            .qr()
            .compute_thin_Q();
        let v_f = crate::data::ls_to_faer(gen_dense(r, r, 6266).as_ref())
            .qr()
            .compute_thin_Q();
        let b_ill = Mat::from_fn(m, r, |i, j| {
            let mut s = 0.0;
            for l in 0..r {
                let sv = 1e12_f64.powf(-(l as f64) / ((r - 1) as f64));
                s += u_f[(i, l)] * sv * v_f[(j, l)];
            }
            s / w[i].sqrt()
        });
        let y_ill = gen_col(m, 6267);
        push_cert_case(&b_ill, Some(&w), y_ill.as_slice(), Some(1e-14))?;
    }
    // (d) & (e) adversarial tie-breaking B=[1,2,3,4,5], y=[1,2,3,4,5] and r=[0,0,0,1,2]
    {
        let b_tie = Mat::from_fn(5, 1, |i, _| (i + 1) as f64);
        push_cert_case(&b_tie, None, &[1.0, 2.0, 3.0, 4.0, 5.0], None)?;
        push_cert_case(&b_tie, None, &[0.0, 0.0, 0.0, 1.0, 2.0], None)?;
    }

    super::run_python_oracle(
        WAVE4_EXACT_SCIPY_PY,
        &payload,
        "Wave 4 exact-rational & SciPy oracle",
    )
}
