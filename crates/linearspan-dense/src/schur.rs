//! Real nonsymmetric Schur decomposition ($A = Z T Z^\top$, [`RealSchur`]) and Osborne-balanced
//! nonsymmetric eigenvalue solver ([`real_eigenvalues`]).
//!
//! - Uses exact global power-of-two pre-scaling (`ldexp`) so inputs spanning
//!   subnormals (`f64::from_bits(1)`) through `1e308` preserve exact orthogonal similarity
//!   without intermediate overflow or gradual-underflow precision loss.
//! - [`real_eigenvalues`] additionally performs permutation isolation and exact power-of-two
//!   Osborne diagonal balancing (`dgebal`-style, `0`-ULP mantissa preservation) before Upper
//!   Hessenberg reduction for high accuracy on badly scaled companion and VAR state matrices.
//! - Converges Upper Hessenberg matrices via Francis implicit double-shift QR iteration (`dlahqr`)
//!   with LAPACK two-subdiagonal interior bulge starts, Wilkinson exceptional shifts every 10/20
//!   stagnation steps, and `dlanv2`-equivalent canonical $2 \times 2$ Schur block standardization.

use linearspan_blas::{
    apply_block_householder_left_in_place, apply_givens_cols, apply_givens_rows,
    build_block_householder_t, givens_rotation, householder_reflector,
};
use linearspan_core::{
    Complex64, Error, Mat, MatRef, Result, Workspace, auto_gemm_par, l2_norm,
    validate_finite_mat_named,
};

use crate::{ilog2_floor_pos, pow2_f64, scale_by_pow2_exp, validate_non_empty_square_mat};

/// Block size for compact-WY accumulation of the orthogonal Hessenberg basis $Q$.
#[cfg(not(miri))]
const HESS_WY_NB: usize = 32;
#[cfg(miri)]
const HESS_WY_NB: usize = 16;

/// Global binary exponent threshold outside which `a` is pre-shifted into $[1.0, 2.0)$.
const SCHUR_GLOBAL_EXP_THRESH: i32 = 400;

/// Maximum iterative sweeps in Osborne power-of-two diagonal balancing.
const MAX_OSBORNE_SWEEPS: usize = 30;

/// Minimum reduction factor (`0.95`, matching LAPACK `dgebal`) required to accept a balancing step.
const OSBORNE_ACCEPT_FACTOR: f64 = 0.95;

/// Maximum Francis QR iterations per active matrix dimension before failing closed.
const MAX_ITERS_PER_EIG: usize = 100;

/// LAPACK `dlahqr` exceptional Wilkinson shift constants.
const EXCEPTIONAL_DAT1: f64 = 0.75;
const EXCEPTIONAL_DAT2: f64 = -0.4375;

/// Canonical $2 \times 2$ Real Schur standardization output (`LAPACK dlanv2`).
#[derive(Debug, Clone, Copy)]
struct Schur2x2 {
    a: f64,
    b: f64,
    c: f64,
    d: f64,
    cs: f64,
    sn: f64,
    eig1: Complex64,
    eig2: Complex64,
}

/// Apply orthogonal congruence $G \begin{bmatrix} a & b \\ c & d \end{bmatrix} G^\top$ with
/// $G = \begin{bmatrix} cs & sn \\ -sn & cs \end{bmatrix}$.
#[inline]
fn rotate_2x2(a: f64, b: f64, c: f64, d: f64, cs: f64, sn: f64) -> (f64, f64, f64, f64) {
    let t00 = cs.mul_add(a, sn * c);
    let t01 = cs.mul_add(b, sn * d);
    let t10 = cs.mul_add(c, -sn * a);
    let t11 = cs.mul_add(d, -sn * b);

    let a_out = cs.mul_add(t00, sn * t01);
    let b_out = cs.mul_add(t01, -sn * t00);
    let c_out = cs.mul_add(t10, sn * t11);
    let d_out = cs.mul_add(t11, -sn * t10);
    (a_out, b_out, c_out, d_out)
}

/// Standardize a real $2 \times 2$ matrix into canonical Real Schur form (`LAPACK dlanv2`):
///
/// $$G \begin{bmatrix} a & b \\ c & d \end{bmatrix} G^\top
/// = \begin{bmatrix} a' & b' \\ c' & d' \end{bmatrix}, \quad
/// G = \begin{bmatrix} cs & sn \\ -sn & cs \end{bmatrix}.$$
///
/// - Real-eigenvalue blocks (including repeated / defective Jordan blocks) satisfy $c' = 0$.
/// - Strictly complex-conjugate blocks satisfy $a' == d'$ bitwise and $b' \cdot c' < 0$, with
///   eigenvalues $a' \pm i \sqrt{|b'|} \sqrt{|c'|}$.
#[must_use]
fn standardize_2x2_schur(a: f64, b: f64, c: f64, d: f64) -> Schur2x2 {
    if c == 0.0 {
        return Schur2x2 {
            a,
            b,
            c: 0.0,
            d,
            cs: 1.0,
            sn: 0.0,
            eig1: Complex64::from_real(a),
            eig2: Complex64::from_real(d),
        };
    }
    if b == 0.0 {
        return Schur2x2 {
            a: d,
            b: -c,
            c: 0.0,
            d: a,
            cs: 0.0,
            sn: 1.0,
            eig1: Complex64::from_real(d),
            eig2: Complex64::from_real(a),
        };
    }
    let temp = a - d;
    if temp == 0.0 && b.signum() != c.signum() {
        let im = b.abs().sqrt() * c.abs().sqrt();
        return Schur2x2 {
            a,
            b,
            c,
            d,
            cs: 1.0,
            sn: 0.0,
            eig1: Complex64::new(a, im),
            eig2: Complex64::new(a, -im),
        };
    }

    let p = 0.5 * temp;
    let bcmax = b.abs().max(c.abs());
    let bcmis = b.abs().min(c.abs()) * b.signum() * c.signum();
    let scale = p.abs().max(bcmax);
    let z = (p / scale) * p + (bcmax / scale) * bcmis;

    if z >= 0.0 {
        // Real eigenvalues: choose root sign matching `p` to avoid cancellation in `p + tau`.
        let tau = scale.sqrt() * z.sqrt();
        let signed_tau = if p >= 0.0 { tau } else { -tau };
        let z_val = p + signed_tau;
        let (cs, sn, _) = givens_rotation(z_val, c);
        let (aa, bb, _, dd) = rotate_2x2(a, b, c, d, cs, sn);
        return Schur2x2 {
            a: aa,
            b: bb,
            c: 0.0,
            d: dd,
            cs,
            sn,
            eig1: Complex64::from_real(aa),
            eig2: Complex64::from_real(dd),
        };
    }

    // Complex conjugate eigenvalues: half-angle rotation equalizing diagonal entries (a' == d').
    let sigma = b + c;
    let tau2 = l2_norm(&[sigma, temp]);
    let cs1 = (0.5 * (1.0 + sigma.abs() / tau2)).sqrt();
    let sign_sigma = if sigma >= 0.0 { 1.0 } else { -1.0 };
    let sn1 = -(p * sign_sigma) / (tau2 * cs1);
    let (aa, bb, cc, dd) = rotate_2x2(a, b, c, d, cs1, sn1);

    // Bai–Demmel post-rotation boundary guards when discriminant hovers near floating-point zero.
    if cc == 0.0 {
        return Schur2x2 {
            a: aa,
            b: bb,
            c: 0.0,
            d: dd,
            cs: cs1,
            sn: sn1,
            eig1: Complex64::from_real(aa),
            eig2: Complex64::from_real(dd),
        };
    }
    if bb == 0.0 {
        return Schur2x2 {
            a: dd,
            b: -cc,
            c: 0.0,
            d: aa,
            cs: -sn1,
            sn: cs1,
            eig1: Complex64::from_real(dd),
            eig2: Complex64::from_real(aa),
        };
    }
    if bb.signum() == cc.signum() {
        let p2 = 0.5 * (aa - dd);
        let sc2 = p2.abs().max(bb.abs().max(cc.abs()));
        let z2 = ((p2 / sc2) * p2 + (bb / sc2) * cc).max(0.0);
        let t2 = sc2.sqrt() * z2.sqrt();
        let zv2 = p2 + if p2 >= 0.0 { t2 } else { -t2 };
        let (cs2, sn2, _) = givens_rotation(zv2, cc);
        let cs = cs2.mul_add(cs1, -(sn2 * sn1));
        let sn = cs2.mul_add(sn1, sn2 * cs1);
        let (a2, b2, _, d2) = rotate_2x2(a, b, c, d, cs, sn);
        return Schur2x2 {
            a: a2,
            b: b2,
            c: 0.0,
            d: d2,
            cs,
            sn,
            eig1: Complex64::from_real(a2),
            eig2: Complex64::from_real(d2),
        };
    }

    let mean = 0.5 * (aa + dd);
    let im = bb.abs().sqrt() * cc.abs().sqrt();
    Schur2x2 {
        a: mean,
        b: bb,
        c: cc,
        d: mean,
        cs: cs1,
        sn: sn1,
        eig1: Complex64::new(mean, im),
        eig2: Complex64::new(mean, -im),
    }
}

/// Swap rows `i` and `j` and columns `i` and `j` of `h` across `0..n` (exact permutation
/// similarity transformation $P^\top H P$).
fn symmetric_perm_swap(h: &mut Mat<f64>, i: usize, j: usize) {
    if i == j {
        return;
    }
    let n = h.nrows();
    for col in 0..n {
        let tmp = h[(i, col)];
        h[(i, col)] = h[(j, col)];
        h[(j, col)] = tmp;
    }
    for row in 0..n {
        let tmp = h[(row, i)];
        h[(row, i)] = h[(row, j)];
        h[(row, j)] = tmp;
    }
}

/// Isolate zero-off-diagonal rows/columns via permutation similarity and balance the irreducible
/// core `ilo..ihi` in place via exact power-of-two diagonal similarity (`LAPACK dgebal`).
///
/// Every floating-point update modifies only normal IEEE-754 exponents (`0`-ULP mantissa error).
fn osborne_balance_in_place(h: &mut Mat<f64>) -> (usize, usize) {
    let n = h.nrows();
    let mut ilo = 0_usize;
    let mut ihi = n;

    // Phase 1a: Deflate rows in `ilo..ihi` whose off-diagonal entries in `ilo..ihi` are all zero.
    loop {
        let mut isolated_row = None;
        for i in (ilo..ihi).rev() {
            let all_zero = (ilo..ihi).all(|j| j == i || h[(i, j)] == 0.0);
            if all_zero {
                isolated_row = Some(i);
                break;
            }
        }
        if let Some(r_idx) = isolated_row {
            symmetric_perm_swap(h, r_idx, ihi - 1);
            ihi -= 1;
            if ihi <= ilo + 1 {
                return (ilo, ihi);
            }
        } else {
            break;
        }
    }

    // Phase 1b: Deflate columns in `ilo..ihi` whose off-diagonal entries in `ilo..ihi` are all zero.
    loop {
        let mut isolated_col = None;
        for j in ilo..ihi {
            let all_zero = (ilo..ihi).all(|i| i == j || h[(i, j)] == 0.0);
            if all_zero {
                isolated_col = Some(j);
                break;
            }
        }
        if let Some(c_idx) = isolated_col {
            symmetric_perm_swap(h, c_idx, ilo);
            ilo += 1;
            if ihi <= ilo + 1 {
                return (ilo, ihi);
            }
        } else {
            break;
        }
    }

    // Phase 2: Iterative radix-2 Osborne diagonal similarity on `ilo..ihi`.
    let hi_bound = pow2_f64(450);
    let lo_bound = pow2_f64(-900);

    for _sweep in 0..MAX_OSBORNE_SWEEPS {
        let mut changed = false;
        for i in ilo..ihi {
            let mut c_norm = 0.0_f64;
            let mut r_norm = 0.0_f64;
            let mut c_max = 0.0_f64;
            let mut r_max = 0.0_f64;
            let mut c_min = f64::INFINITY;
            let mut r_min = f64::INFINITY;

            for k in ilo..ihi {
                if k == i {
                    continue;
                }
                let cv = h[(k, i)].abs();
                if cv > 0.0 {
                    c_norm += cv;
                    c_max = c_max.max(cv);
                    c_min = c_min.min(cv);
                }
                let rv = h[(i, k)].abs();
                if rv > 0.0 {
                    r_norm += rv;
                    r_max = r_max.max(rv);
                    r_min = r_min.min(rv);
                }
            }

            if c_norm == 0.0 || r_norm == 0.0 || !c_norm.is_finite() || !r_norm.is_finite() {
                continue;
            }

            let sum_orig = c_norm + r_norm;
            let mut f_exp = 0_i32;
            let mut c_cur = c_norm;
            let mut r_cur = r_norm;

            while c_cur < r_cur * 0.5 && f_exp < 400 {
                if scale_by_pow2_exp(c_max, f_exp + 1) > hi_bound
                    || scale_by_pow2_exp(r_min, -(f_exp + 1)) < lo_bound
                {
                    break;
                }
                c_cur *= 2.0;
                r_cur *= 0.5;
                f_exp += 1;
            }
            while r_cur < c_cur * 0.5 && f_exp > -400 {
                if scale_by_pow2_exp(r_max, -(f_exp - 1)) > hi_bound
                    || scale_by_pow2_exp(c_min, f_exp - 1) < lo_bound
                {
                    break;
                }
                c_cur *= 0.5;
                r_cur *= 2.0;
                f_exp -= 1;
            }

            if f_exp != 0 && (c_cur + r_cur) < OSBORNE_ACCEPT_FACTOR * sum_orig {
                changed = true;
                for k in ilo..ihi {
                    if k != i {
                        h[(k, i)] = scale_by_pow2_exp(h[(k, i)], f_exp);
                        h[(i, k)] = scale_by_pow2_exp(h[(i, k)], -f_exp);
                    }
                }
            }
        }
        if !changed {
            break;
        }
    }

    (ilo, ihi)
}

/// Reduce `h[ilo..ihi, ilo..ihi]` in place to Upper Hessenberg form via overflow-safe Householder
/// similarity transformations, optionally accumulating the full $n \times n$ orthogonal basis $Z$
/// ($A = Z H Z^\top$) using compact-WY BLAS-3 blocks.
fn reduce_to_hessenberg(
    h: &mut Mat<f64>,
    ilo: usize,
    ihi: usize,
    want_z: bool,
) -> Result<Option<Mat<f64>>> {
    let n = h.nrows();
    if ihi <= ilo + 2 {
        if want_z {
            let mut z = Mat::<f64>::try_zeros(n, n)?;
            for i in 0..n {
                z[(i, i)] = 1.0;
            }
            return Ok(Some(z));
        }
        return Ok(None);
    }

    let mut v_buf = vec![0.0_f64; n];
    let mut w_buf = vec![0.0_f64; n];

    let k_hess = n.saturating_sub(2);
    let mut v_store = if want_z {
        Mat::<f64>::try_zeros(n - 1, k_hess)?
    } else {
        Mat::<f64>::try_zeros(0, 0)?
    };
    let mut taus = if want_z {
        vec![0.0_f64; k_hess]
    } else {
        Vec::new()
    };

    let col_end = if want_z { n } else { ihi };
    let row_start = if want_z { 0 } else { ilo };

    for k in ilo..(ihi - 2) {
        let m_sub = ihi - (k + 1);
        let v = &mut v_buf[..m_sub];
        for (idx, slot) in v.iter_mut().enumerate() {
            *slot = h[(k + 1 + idx, k)];
        }
        let (beta, tau) = householder_reflector(v);
        if !beta.is_finite() || !tau.is_finite() {
            return Err(Error::NumericalInstability {
                detail: format!("Hessenberg Householder reflector failed at column {k}"),
            });
        }
        h[(k + 1, k)] = beta;
        for i in (k + 2)..ihi {
            h[(i, k)] = 0.0;
        }

        if want_z {
            taus[k] = tau;
            for (idx, &vi) in v.iter().enumerate().skip(1) {
                v_store[(k + idx, k)] = vi;
            }
        }

        if tau != 0.0 {
            // Left apply H_k = I - tau v v^T to rows (k+1)..ihi, cols (k+1)..col_end.
            for j in (k + 1)..col_end {
                let mut dot_val = h[(k + 1, j)];
                for (idx, &vi) in v.iter().enumerate().skip(1) {
                    dot_val = vi.mul_add(h[(k + 1 + idx, j)], dot_val);
                }
                let coeff = tau * dot_val;
                h[(k + 1, j)] -= coeff;
                for (idx, &vi) in v.iter().enumerate().skip(1) {
                    h[(k + 1 + idx, j)] = (-coeff).mul_add(vi, h[(k + 1 + idx, j)]);
                }
            }

            // Right apply H_k = I - tau v v^T to rows row_start..ihi, cols (k+1)..ihi.
            for (i, w_slot) in w_buf.iter_mut().enumerate().take(ihi).skip(row_start) {
                *w_slot = h[(i, k + 1)];
            }
            for (idx, &vi) in v.iter().enumerate().skip(1) {
                let col_idx = k + 1 + idx;
                for (i, w_slot) in w_buf.iter_mut().enumerate().take(ihi).skip(row_start) {
                    *w_slot = h[(i, col_idx)].mul_add(vi, *w_slot);
                }
            }
            for w_slot in w_buf.iter_mut().take(ihi).skip(row_start) {
                *w_slot *= tau;
            }
            for (i, &wi) in w_buf.iter().enumerate().take(ihi).skip(row_start) {
                h[(i, k + 1)] -= wi;
            }
            for (idx, &vi) in v.iter().enumerate().skip(1) {
                let col_idx = k + 1 + idx;
                for (i, &wi) in w_buf.iter().enumerate().take(ihi).skip(row_start) {
                    h[(i, col_idx)] = (-wi).mul_add(vi, h[(i, col_idx)]);
                }
            }
        }
    }

    if !want_z {
        return Ok(None);
    }

    // Accumulate Z = diag(1, Q_sub) backwards via BLAS-3 compact-WY blocks (`dorghr`-equivalent).
    let mut z = Mat::<f64>::try_zeros(n, n)?;
    for i in 0..n {
        z[(i, i)] = 1.0;
    }
    let sub_dim = n - 1;
    let par = auto_gemm_par(sub_dim, sub_dim, k_hess);
    let nb_cap = HESS_WY_NB.min(k_hess);
    let mut t_mat = Mat::<f64>::try_zeros(nb_cap, nb_cap)?;
    let mut ws = Workspace::new();

    let num_blocks = k_hess.div_ceil(HESS_WY_NB);
    for blk_idx in (0..num_blocks).rev() {
        let b0 = blk_idx * HESS_WY_NB;
        let kb = (k_hess - b0).min(HESS_WY_NB);
        let v_blk = v_store.as_ref().submatrix(b0, b0, sub_dim - b0, kb)?;
        let mut t_blk = t_mat.as_mut().submatrix_mut(0, 0, kb, kb)?;
        build_block_householder_t(v_blk, &taus[b0..b0 + kb], t_blk.reborrow_mut(), &mut ws)?;
        let z_sub = z
            .as_mut()
            .submatrix_mut(1 + b0, 1 + b0, sub_dim - b0, sub_dim - b0)?;
        apply_block_householder_left_in_place(v_blk, t_blk.as_ref(), z_sub, par, &mut ws)?;
    }

    Ok(Some(z))
}

/// Apply a length-2 (`v = [1, v1]`) or length-3 (`v = [1, v1, v2]`) Householder similarity step
/// on rows/cols `k..(k + nr)` of `h` (and right-accumulate into `z` when `Some`).
#[inline]
#[allow(
    clippy::too_many_arguments,
    reason = "Internal bulge-chase micro-step operates directly on active indices without wrapper struct overhead."
)]
fn apply_bulge_reflector(
    h: &mut Mat<f64>,
    z: Option<&mut Mat<f64>>,
    k: usize,
    nr: usize,
    tau: f64,
    v1: f64,
    v2: f64,
    row_start: usize,
    row_end: usize,
    col_end: usize,
) {
    if tau == 0.0 {
        return;
    }
    let n = h.nrows();
    if nr == 3 {
        for j in k..col_end {
            let h0 = h[(k, j)];
            let h1 = h[(k + 1, j)];
            let h2 = h[(k + 2, j)];
            let dot_val = v2.mul_add(h2, v1.mul_add(h1, h0));
            let f = tau * dot_val;
            h[(k, j)] = h0 - f;
            h[(k + 1, j)] = (-f).mul_add(v1, h1);
            h[(k + 2, j)] = (-f).mul_add(v2, h2);
        }
        for i in row_start..row_end {
            let h0 = h[(i, k)];
            let h1 = h[(i, k + 1)];
            let h2 = h[(i, k + 2)];
            let dot_val = v2.mul_add(h2, v1.mul_add(h1, h0));
            let f = tau * dot_val;
            h[(i, k)] = h0 - f;
            h[(i, k + 1)] = (-f).mul_add(v1, h1);
            h[(i, k + 2)] = (-f).mul_add(v2, h2);
        }
        if let Some(z_mat) = z {
            for i in 0..n {
                let z0 = z_mat[(i, k)];
                let z1 = z_mat[(i, k + 1)];
                let z2 = z_mat[(i, k + 2)];
                let dot_val = v2.mul_add(z2, v1.mul_add(z1, z0));
                let f = tau * dot_val;
                z_mat[(i, k)] = z0 - f;
                z_mat[(i, k + 1)] = (-f).mul_add(v1, z1);
                z_mat[(i, k + 2)] = (-f).mul_add(v2, z2);
            }
        }
    } else {
        // nr == 2
        for j in k..col_end {
            let h0 = h[(k, j)];
            let h1 = h[(k + 1, j)];
            let f = tau * v1.mul_add(h1, h0);
            h[(k, j)] = h0 - f;
            h[(k + 1, j)] = (-f).mul_add(v1, h1);
        }
        for i in row_start..row_end {
            let h0 = h[(i, k)];
            let h1 = h[(i, k + 1)];
            let f = tau * v1.mul_add(h1, h0);
            h[(i, k)] = h0 - f;
            h[(i, k + 1)] = (-f).mul_add(v1, h1);
        }
        if let Some(z_mat) = z {
            for i in 0..n {
                let z0 = z_mat[(i, k)];
                let z1 = z_mat[(i, k + 1)];
                let f = tau * v1.mul_add(z1, z0);
                z_mat[(i, k)] = z0 - f;
                z_mat[(i, k + 1)] = (-f).mul_add(v1, z1);
            }
        }
    }
}

/// Converge Upper Hessenberg submatrix `h[base_lo..base_hi, base_lo..base_hi]` to canonical
/// quasi-upper-triangular Real Schur form via Francis implicit double-shift QR iteration
/// (`LAPACK dlahqr`).
fn francis_qr_hessenberg(
    h: &mut Mat<f64>,
    mut z: Option<&mut Mat<f64>>,
    base_lo: usize,
    base_hi: usize,
) -> Result<()> {
    let n = h.nrows();
    let mut hi = base_hi;
    let active_span = base_hi.saturating_sub(base_lo).max(1);
    let max_total_iters = MAX_ITERS_PER_EIG.saturating_mul(active_span);
    let mut total_iters = 0_usize;
    let mut stag_iters = 0_usize;

    while hi > base_lo {
        // 1. Scale-invariant subdiagonal deflation scan (`dlahqr`).
        let mut lo = hi - 1;
        while lo > base_lo {
            let sub = h[(lo, lo - 1)].abs();
            if sub == 0.0 {
                break;
            }
            let mut tst = h[(lo - 1, lo - 1)].abs() + h[(lo, lo)].abs();
            if tst == 0.0 {
                tst = h[(lo - 1, lo)].abs();
                if lo >= base_lo + 2 {
                    tst += h[(lo - 1, lo - 2)].abs();
                }
                if lo + 1 < hi {
                    tst += h[(lo + 1, lo)].abs();
                }
            }
            if sub <= f64::MIN_POSITIVE.max(f64::EPSILON * tst) {
                h[(lo, lo - 1)] = 0.0;
                break;
            }
            lo -= 1;
        }

        let block_size = hi - lo;
        if block_size == 1 {
            hi = lo;
            stag_iters = 0;
            continue;
        }
        if block_size == 2 {
            let i0 = lo;
            let i1 = lo + 1;
            let s2 = standardize_2x2_schur(h[(i0, i0)], h[(i0, i1)], h[(i1, i0)], h[(i1, i1)]);
            h[(i0, i0)] = s2.a;
            h[(i0, i1)] = s2.b;
            h[(i1, i0)] = s2.c;
            h[(i1, i1)] = s2.d;

            if let Some(z_mat) = z.as_deref_mut()
                && (s2.cs != 1.0 || s2.sn != 0.0)
            {
                if i1 + 1 < n {
                    apply_givens_rows(
                        h.as_mut().subcols_mut(i1 + 1, n - (i1 + 1))?,
                        i0,
                        i1,
                        s2.cs,
                        s2.sn,
                    )?;
                }
                if i0 > 0 {
                    apply_givens_cols(h.as_mut().subrows_mut(0, i0)?, i0, i1, s2.cs, s2.sn)?;
                }
                apply_givens_cols(z_mat.as_mut(), i0, i1, s2.cs, s2.sn)?;
            }

            hi = lo;
            stag_iters = 0;
            continue;
        }

        // 2. Iteration budget guard.
        total_iters += 1;
        stag_iters += 1;
        if total_iters > max_total_iters {
            return Err(Error::ConvergenceFailure {
                algorithm: "Francis double-shift Real Schur QR".to_owned(),
                iterations: total_iters,
                detail: format!("failed to converge active Hessenberg block [{lo}..{hi})"),
            });
        }

        // 3. Double-shift selection (trailing 2x2 `dlanv2` or Wilkinson exceptional shifts every 10/20 steps).
        let shift_block = if stag_iters == 10 || stag_iters == 30 {
            let s = h[(hi - 1, hi - 2)].abs() + h[(hi - 2, hi - 3)].abs();
            let a_ad = EXCEPTIONAL_DAT1.mul_add(s, h[(hi - 1, hi - 1)]);
            let b_ad = EXCEPTIONAL_DAT2 * s;
            standardize_2x2_schur(a_ad, b_ad, s, a_ad)
        } else if stag_iters.is_multiple_of(10) {
            let s = h[(lo + 1, lo)].abs() + h[(lo + 2, lo + 1)].abs();
            let a_ad = EXCEPTIONAL_DAT1.mul_add(s, h[(lo, lo)]);
            let b_ad = EXCEPTIONAL_DAT2 * s;
            standardize_2x2_schur(a_ad, b_ad, s, a_ad)
        } else {
            let m1 = hi - 2;
            let m2 = hi - 1;
            standardize_2x2_schur(h[(m1, m1)], h[(m1, m2)], h[(m2, m1)], h[(m2, m2)])
        };
        let rt1r = shift_block.eig1.re;
        let rt1i = shift_block.eig1.im;
        let rt2r = shift_block.eig2.re;
        let rt2i = shift_block.eig2.im;

        // 4. LAPACK two-subdiagonal interior bulge start search (`m` from `hi - 3` down to `lo`).
        let mut start_m = lo;
        let mut v_init = [0.0_f64; 3];
        for m in (lo..=(hi - 3)).rev() {
            let h_mm = h[(m, m)];
            let h_m1m1 = h[(m + 1, m + 1)];
            let h_m1m = h[(m + 1, m)];
            let s = (h_mm - rt2r).abs() + rt2i.abs() + h_m1m.abs();
            if s == 0.0 {
                v_init = [0.0, 0.0, 0.0];
            } else {
                let h21s = h_m1m / s;
                let mut v0 =
                    h21s * h[(m, m + 1)] + (h_mm - rt1r) * ((h_mm - rt2r) / s) - rt1i * (rt2i / s);
                let mut v1 = h21s * (h_mm + h_m1m1 - rt1r - rt2r);
                let mut v2 = h21s * h[(m + 2, m + 1)];
                let s_norm = v0.abs() + v1.abs() + v2.abs();
                if s_norm > 0.0 {
                    v0 /= s_norm;
                    v1 /= s_norm;
                    v2 /= s_norm;
                }
                v_init = [v0, v1, v2];
            }
            start_m = m;
            if m == lo {
                break;
            }
            let lhs = h[(m, m - 1)].abs() * (v_init[1].abs() + v_init[2].abs());
            let diag_scale = h[(m - 1, m - 1)].abs() + h_mm.abs() + h_m1m1.abs();
            if lhs <= f64::EPSILON * v_init[0].abs() * diag_scale {
                break;
            }
        }

        // 5. Implicit double-shift bulge chasing from `start_m` down to `hi - 2`.
        let want_full = z.is_some();
        let col_end = if want_full { n } else { hi };
        let row_start = if want_full { 0 } else { lo };

        for k in start_m..(hi - 1) {
            let nr = (hi - k).min(3);
            let mut v_step = [0.0_f64; 3];
            if k > start_m {
                v_step[0] = h[(k, k - 1)];
                v_step[1] = h[(k + 1, k - 1)];
                if nr == 3 {
                    v_step[2] = h[(k + 2, k - 1)];
                }
            } else {
                v_step[..nr].copy_from_slice(&v_init[..nr]);
            }

            let (beta, tau) = householder_reflector(&mut v_step[..nr]);
            if !beta.is_finite() || !tau.is_finite() {
                return Err(Error::NumericalInstability {
                    detail: format!("Francis QR bulge reflector became non-finite at step {k}"),
                });
            }

            if k > start_m {
                h[(k, k - 1)] = beta;
                h[(k + 1, k - 1)] = 0.0;
                if nr == 3 {
                    h[(k + 2, k - 1)] = 0.0;
                }
            } else if start_m > lo {
                // Exact row-`start_m` action of `I - tau v v^T` on `[H[m, m-1], 0, 0]^T`.
                h[(k, k - 1)] *= 1.0 - tau;
            }

            let row_end = (k + nr + 1).min(hi);
            apply_bulge_reflector(
                h,
                z.as_deref_mut(),
                k,
                nr,
                tau,
                v_step[1],
                if nr == 3 { v_step[2] } else { 0.0 },
                row_start,
                row_end,
                col_end,
            );
        }
    }

    Ok(())
}

/// Extract eigenvalues in diagonal index order `0..n` from a converged quasi-upper-triangular
/// Real Schur matrix `t_scaled` and unscale them by `-global_shift`.
fn extract_unscaled_eigenvalues(
    t_scaled: MatRef<'_, f64>,
    global_shift: i32,
) -> Result<Vec<Complex64>> {
    let n = t_scaled.nrows();
    let mut eigs = Vec::with_capacity(n);
    let mut i = 0_usize;
    while i < n {
        if i + 1 < n && t_scaled[(i + 1, i)] != 0.0 {
            let re_scaled = 0.5 * (t_scaled[(i, i)] + t_scaled[(i + 1, i + 1)]);
            let im_scaled = t_scaled[(i, i + 1)].abs().sqrt() * t_scaled[(i + 1, i)].abs().sqrt();
            let re = scale_by_pow2_exp(re_scaled, -global_shift);
            let im = scale_by_pow2_exp(im_scaled, -global_shift);
            if !re.is_finite() || !im.is_finite() {
                return Err(Error::NumericalInstability {
                    detail: format!(
                        "RealSchur complex eigenvalue pair at ({i}, {}) overflowed finite f64 range",
                        i + 1
                    ),
                });
            }
            eigs.push(Complex64::new(re, im));
            eigs.push(Complex64::new(re, -im));
            i += 2;
        } else {
            let re = scale_by_pow2_exp(t_scaled[(i, i)], -global_shift);
            if !re.is_finite() {
                return Err(Error::NumericalInstability {
                    detail: format!(
                        "RealSchur real eigenvalue at index {i} overflowed finite f64 range"
                    ),
                });
            }
            eigs.push(Complex64::from_real(re));
            i += 1;
        }
    }
    Ok(eigs)
}

/// Real Schur decomposition $A = Z T Z^\top$ of a real square nonsymmetric matrix
/// $A \in \mathbb{R}^{n \times n}$.
///
/// - $Z \in \mathbb{R}^{n \times n}$ is orthogonal ($Z^\top Z = I_n$).
/// - $T \in \mathbb{R}^{n \times n}$ is quasi-upper-triangular with $1 \times 1$ blocks for real
///   eigenvalues and standardized $2 \times 2$ blocks ($\begin{bmatrix} a & b \\ c & a \end{bmatrix}$
///   with $b \cdot c < 0$) for complex-conjugate eigenvalue pairs $a \pm i \sqrt{-b c}$.
#[derive(Debug, Clone)]
pub struct RealSchur {
    t: Mat<f64>,
    z: Mat<f64>,
    eigs: Vec<Complex64>,
}

impl RealSchur {
    /// Compute the Real Schur decomposition $A = Z T Z^\top$ of a real non-empty square matrix `a`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidInput`] if `a` is empty, [`Error::DimensionMismatch`] if `a` is
    /// not square, [`Error::NonFiniteInput`] if `a` contains `NaN` or `±Inf`,
    /// [`Error::ConvergenceFailure`] if Francis QR iteration fails to converge, or
    /// [`Error::AllocationFailed`] / [`Error::NumericalInstability`] on allocation or overflow.
    pub fn factor(a: MatRef<'_, f64>) -> Result<Self> {
        let n = validate_non_empty_square_mat("RealSchur::factor", a)?;
        validate_finite_mat_named("a", a)?;

        if n == 1 {
            let v = a[(0, 0)];
            let mut t = Mat::<f64>::try_zeros(1, 1)?;
            t[(0, 0)] = v;
            let mut z = Mat::<f64>::try_zeros(1, 1)?;
            z[(0, 0)] = 1.0;
            return Ok(Self {
                t,
                z,
                eigs: vec![Complex64::from_real(v)],
            });
        }

        let mut max_abs = 0.0_f64;
        for j in 0..n {
            for i in 0..n {
                let av = a[(i, j)].abs();
                if av > max_abs {
                    max_abs = av;
                }
            }
        }
        if max_abs == 0.0 {
            let t = Mat::<f64>::try_zeros(n, n)?;
            let mut z = Mat::<f64>::try_zeros(n, n)?;
            for i in 0..n {
                z[(i, i)] = 1.0;
            }
            return Ok(Self {
                t,
                z,
                eigs: vec![Complex64::from_real(0.0); n],
            });
        }

        let max_exp = ilog2_floor_pos(max_abs);
        let global_shift =
            if !(-SCHUR_GLOBAL_EXP_THRESH..=SCHUR_GLOBAL_EXP_THRESH).contains(&max_exp) {
                -max_exp
            } else {
                0
            };

        let mut t = Mat::<f64>::try_zeros(n, n)?;
        for j in 0..n {
            for i in 0..n {
                t[(i, j)] = scale_by_pow2_exp(a[(i, j)], global_shift);
            }
        }

        let mut z =
            reduce_to_hessenberg(&mut t, 0, n, true)?.ok_or_else(|| Error::InvalidInput {
                detail: "internal Hessenberg builder failed to return orthogonal Z".to_owned(),
            })?;
        francis_qr_hessenberg(&mut t, Some(&mut z), 0, n)?;

        // Extract eigenvalues before unscaling `t` so deep-subnormal imaginary parts never lose
        // precision to premature subdiagonal flushing.
        let eigs = extract_unscaled_eigenvalues(t.as_ref(), global_shift)?;

        if global_shift != 0 {
            for j in 0..n {
                for i in 0..n {
                    let val = scale_by_pow2_exp(t[(i, j)], -global_shift);
                    if !val.is_finite() {
                        return Err(Error::NumericalInstability {
                            detail: format!(
                                "RealSchur::factor Schur entry ({i}, {j}) overflowed finite f64 range"
                            ),
                        });
                    }
                    t[(i, j)] = val;
                }
            }
        }

        for j in 0..n {
            for i in 0..n {
                if !z[(i, j)].is_finite() {
                    return Err(Error::NumericalInstability {
                        detail: format!(
                            "RealSchur::factor orthogonal basis entry ({i}, {j}) is non-finite"
                        ),
                    });
                }
            }
        }

        Ok(Self { t, z, eigs })
    }

    /// Quasi-upper-triangular Real Schur matrix $T$ ($n \times n$).
    #[inline]
    #[must_use]
    pub fn t(&self) -> MatRef<'_, f64> {
        self.t.as_ref()
    }

    /// Orthogonal Schur vector matrix $Z$ ($n \times n$) satisfying $A = Z T Z^\top$.
    #[inline]
    #[must_use]
    pub fn z(&self) -> MatRef<'_, f64> {
        self.z.as_ref()
    }

    /// Complex eigenvalues of $A$ in diagonal Schur block order (conjugate pairs adjacent).
    #[inline]
    #[must_use]
    pub fn eigenvalues(&self) -> &[Complex64] {
        &self.eigs
    }

    /// Matrix dimension / eigenvalue count $n$.
    #[inline]
    #[must_use]
    pub const fn len(&self) -> usize {
        self.eigs.len()
    }

    /// Returns `true` if empty (always `false` for validated non-empty matrices).
    #[inline]
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.eigs.is_empty()
    }
}

/// Compute all complex eigenvalues of a real non-empty square matrix $A \in \mathbb{R}^{n \times n}$
/// via exact global power-of-two scaling, permutation isolation, `0`-ULP power-of-two Osborne
/// diagonal balancing (`dgebal`), Householder reduction to Upper Hessenberg form, and Francis
/// implicit double-shift QR iteration (without accumulating Schur vectors $Z$).
///
/// # Errors
///
/// Returns [`Error::InvalidInput`] if `a` is empty, [`Error::DimensionMismatch`] if `a` is not
/// square, [`Error::NonFiniteInput`] if `a` contains non-finite values,
/// [`Error::ConvergenceFailure`] if Francis QR fails to converge, or
/// [`Error::AllocationFailed`] / [`Error::NumericalInstability`].
pub fn real_eigenvalues(a: MatRef<'_, f64>) -> Result<Vec<Complex64>> {
    let n = validate_non_empty_square_mat("real_eigenvalues", a)?;
    validate_finite_mat_named("a", a)?;

    if n == 1 {
        return Ok(vec![Complex64::from_real(a[(0, 0)])]);
    }

    let mut max_abs = 0.0_f64;
    for j in 0..n {
        for i in 0..n {
            let av = a[(i, j)].abs();
            if av > max_abs {
                max_abs = av;
            }
        }
    }
    if max_abs == 0.0 {
        return Ok(vec![Complex64::from_real(0.0); n]);
    }

    let max_exp = ilog2_floor_pos(max_abs);
    let global_shift = if !(-SCHUR_GLOBAL_EXP_THRESH..=SCHUR_GLOBAL_EXP_THRESH).contains(&max_exp) {
        -max_exp
    } else {
        0
    };

    let mut h = Mat::<f64>::try_zeros(n, n)?;
    for j in 0..n {
        for i in 0..n {
            h[(i, j)] = scale_by_pow2_exp(a[(i, j)], global_shift);
        }
    }

    let (ilo, ihi) = osborne_balance_in_place(&mut h);
    // Clean isolated subdiagonal entries outside `ilo..ihi` so `extract_unscaled_eigenvalues`
    // treats `0..ilo` and `ihi..n` strictly as 1x1 diagonal blocks.
    for k in 0..ilo {
        if k + 1 < n {
            h[(k + 1, k)] = 0.0;
        }
    }
    for k in ihi..n {
        if k > 0 {
            h[(k, k - 1)] = 0.0;
        }
    }

    if ihi > ilo + 1 {
        let _ = reduce_to_hessenberg(&mut h, ilo, ihi, false)?;
        francis_qr_hessenberg(&mut h, None, ilo, ihi)?;
    }

    extract_unscaled_eigenvalues(h.as_ref(), global_shift)
}

#[cfg(test)]
mod tests {
    use linearspan_blas::gemm;
    use linearspan_core::{Complex64, Error, Mat, MatRef, Par, frobenius_norm};

    use super::{RealSchur, real_eigenvalues, standardize_2x2_schur};
    use crate::Lu;

    fn verify_schur_invariants(a: MatRef<'_, f64>, schur: &RealSchur, tol: f64) {
        let n = a.nrows();
        assert_eq!(schur.len(), n);
        assert!(!schur.is_empty());
        let z = schur.z();
        let t = schur.t();

        // 1. Orthogonality ||Z^T Z - I||_F <= tol.
        let ztz = gemm(z.transpose(), z, Par::Seq).unwrap();
        let mut ortho_diff = ztz;
        for i in 0..n {
            ortho_diff[(i, i)] -= 1.0;
        }
        let ortho_err = frobenius_norm(ortho_diff.as_ref()).unwrap();
        assert!(
            ortho_err <= tol,
            "orthogonality error ||Z^T Z - I||_F = {ortho_err:e} > {tol:e} (n={n})"
        );

        // 2. Canonical quasi-upper-triangular structure of T.
        let mut i = 0_usize;
        while i < n {
            if i + 1 < n && t[(i + 1, i)] != 0.0 {
                // Must be canonical 2x2 complex block: T[i,i] == T[i+1,i+1] and b, c nonzero with opposite signs
                // (check signum() rather than `b * c < 0.0`, which underflows to -0.0 at 1e-300 / subnormals!).
                assert_eq!(t[(i, i)].to_bits(), t[(i + 1, i + 1)].to_bits());
                assert!(t[(i, i + 1)] != 0.0 && t[(i, i + 1)].signum() != t[(i + 1, i)].signum());
                for r in (i + 2)..n {
                    assert_eq!(t[(r, i)], 0.0);
                    assert_eq!(t[(r, i + 1)], 0.0);
                }
                i += 2;
            } else {
                for r in (i + 1)..n {
                    assert_eq!(t[(r, i)], 0.0);
                }
                i += 1;
            }
        }

        // 3. Backward reconstruction ||A - Z T Z^T||_F / ||A||_F <= tol.
        let zt = gemm(z, t, Par::Seq).unwrap();
        let ztzt = gemm(zt.as_ref(), z.transpose(), Par::Seq).unwrap();
        let diff = Mat::from_fn(n, n, |r, c| a[(r, c)] - ztzt[(r, c)]);
        let a_norm = frobenius_norm(a).unwrap();
        let rel_err = if a_norm > 0.0 {
            frobenius_norm(diff.as_ref()).unwrap() / a_norm
        } else {
            frobenius_norm(diff.as_ref()).unwrap()
        };
        assert!(
            rel_err <= tol,
            "reconstruction error ||A - Z T Z^T||_F / ||A||_F = {rel_err:e} > {tol:e} (n={n})"
        );

        // 4. Trace == sum(eigenvalues).
        let tr_a: f64 = (0..n).map(|k| a[(k, k)]).sum();
        let sum_re: f64 = schur.eigenvalues().iter().map(|z| z.re).sum();
        let sum_im: f64 = schur.eigenvalues().iter().map(|z| z.im).sum();
        assert!(
            (tr_a - sum_re).abs() <= 10.0 * tol * a_norm.max(1.0),
            "trace mismatch: tr(A)={tr_a}, sum(re)={sum_re}"
        );
        assert!(sum_im.abs() <= 10.0 * tol * a_norm.max(1.0));
    }

    fn assert_eigs_multiset_close(got: &[Complex64], expected: &[Complex64], tol: f64) {
        assert_eq!(got.len(), expected.len());
        let mut used = vec![false; expected.len()];
        for &g in got {
            let mut best_idx = 0;
            let mut best_dist = f64::INFINITY;
            for (idx, &e) in expected.iter().enumerate() {
                if !used[idx] {
                    let d = (g - e).norm();
                    if d < best_dist {
                        best_dist = d;
                        best_idx = idx;
                    }
                }
            }
            used[best_idx] = true;
            assert!(
                best_dist <= tol,
                "unmatched eigenvalue {g}: closest expected {} at dist {best_dist:e} > {tol:e}",
                expected[best_idx]
            );
        }
    }

    #[test]
    fn dlanv2_canonical_2x2_covers_real_defective_asymmetric_and_complex_blocks() {
        let cases = [
            (2.0_f64, 3.0, 0.0, -1.0), // already upper triangular
            (2.0, 0.0, -4.0, 5.0),     // lower triangular
            (1.0, 1.0, 0.0, 1.0),      // defective Jordan [[1, 1], [0, 1]]
            (3.0, -1.0, 1.0, 1.0),     // non-triangular defective (lambda = 2, 2)
            (2.0, -1e-15, 1e15, 0.0),  // 10^30 scale asymmetry defective
            (4.0, -5.0, 2.0, 0.0),     // skewed complex 2 +- i sqrt(6)
            (0.0, -2.5, 2.5, 0.0),     // pure rotation +- 2.5 i
            (1.5, 2.0, 3.0, -0.5),     // real distinct
        ];
        for (a, b, c, d) in cases {
            let s = standardize_2x2_schur(a, b, c, d);
            assert!((s.cs * s.cs + s.sn * s.sn - 1.0).abs() <= 1e-14);
            // Verify G * M * G^T == M_out
            let m = Mat::from_row_major_slice(&[a, b, c, d], 2, 2).unwrap();
            let g = Mat::from_row_major_slice(&[s.cs, s.sn, -s.sn, s.cs], 2, 2).unwrap();
            let gm = gemm(g.as_ref(), m.as_ref(), Par::Seq).unwrap();
            let gmgt = gemm(gm.as_ref(), g.as_ref().transpose(), Par::Seq).unwrap();
            let out = Mat::from_row_major_slice(&[s.a, s.b, s.c, s.d], 2, 2).unwrap();
            let diff = Mat::from_fn(2, 2, |i, j| gmgt[(i, j)] - out[(i, j)]);
            let norm_m = frobenius_norm(m.as_ref()).unwrap().max(1.0);
            assert!(frobenius_norm(diff.as_ref()).unwrap() <= 1e-14 * norm_m);
            if s.eig1.im == 0.0 {
                assert_eq!(s.c, 0.0);
            } else {
                assert_eq!(s.a.to_bits(), s.d.to_bits());
                assert!(s.b * s.c < 0.0);
            }
        }
    }

    #[test]
    fn small_1x1_2x2_jordan_and_badly_scaled_var_companion_matrices() {
        // n = 1
        let a1 = Mat::from_row_major_slice(&[-3.75], 1, 1).unwrap();
        let s1 = RealSchur::factor(a1.as_ref()).unwrap();
        verify_schur_invariants(a1.as_ref(), &s1, 1e-14);
        assert_eq!(s1.eigenvalues(), &[Complex64::from_real(-3.75)]);
        assert_eq!(
            real_eigenvalues(a1.as_ref()).unwrap(),
            vec![Complex64::from_real(-3.75)]
        );

        // n = 2: real distinct, repeated, complex conjugate, defective Jordan [[1, 1], [0, 1]]
        for (mat_data, expected) in [
            (
                [4.0, 1.0, 2.0, 3.0],
                [Complex64::from_real(2.0), Complex64::from_real(5.0)],
            ),
            (
                [1.0, 1.0, 0.0, 1.0],
                [Complex64::from_real(1.0), Complex64::from_real(1.0)],
            ),
            (
                [3.0, -1.0, 1.0, 1.0],
                [Complex64::from_real(2.0), Complex64::from_real(2.0)],
            ),
            (
                [1.0, -2.0, 2.0, 1.0],
                [Complex64::new(1.0, -2.0), Complex64::new(1.0, 2.0)],
            ),
        ] {
            let m = Mat::from_row_major_slice(&mat_data, 2, 2).unwrap();
            let schur = RealSchur::factor(m.as_ref()).unwrap();
            verify_schur_invariants(m.as_ref(), &schur, 1e-13);
            let got_e = real_eigenvalues(m.as_ref()).unwrap();
            assert_eigs_multiset_close(schur.eigenvalues(), &expected, 1e-13);
            assert_eigs_multiset_close(&got_e, &expected, 1e-13);
        }

        // VAR companion matrices: roots strictly inside (0.8, 0.6 +- 0.5i), on (1.0, e^{+-i pi/3}),
        // and outside (1.25) the unit circle, plus badly scaled state variables (`1e10` vs `1e-10`).
        // Polynomial (z - 0.8)(z - 1.0)(z - 1.25)(z^2 - 1.2z + 0.61):
        // roots = 0.8, 1.0, 1.25, 0.6 + 0.5i, 0.6 - 0.5i.
        // Expand:
        // (z - 0.8)(z - 1.25) = z^2 - 2.05 z + 1.0
        // (z^2 - 2.05 z + 1.0)(z - 1.0) = z^3 - 3.05 z^2 + 3.05 z - 1.0
        // Multiply by (z^2 - 1.2 z + 0.61):
        // z^5 + (-3.05 - 1.2) z^4 + (3.05 + 3.66 + 0.61) z^3 + (-1.0 - 3.66 - 1.8605) z^2
        //     + (1.2 + 1.8605) z - 0.61
        // = z^5 - 4.25 z^4 + 7.32 z^3 - 6.5205 z^2 + 3.0605 z - 0.61
        let phi = [4.25_f64, -7.32, 6.5205, -3.0605, 0.61];
        let mut comp = Mat::<f64>::zeros(5, 5);
        for j in 0..5 {
            comp[(0, j)] = phi[j];
        }
        for i in 1..5 {
            comp[(i, i - 1)] = 1.0;
        }
        let schur_c = RealSchur::factor(comp.as_ref()).unwrap();
        verify_schur_invariants(comp.as_ref(), &schur_c, 1e-13);

        // Badly scaled similarity transform D^{-1} * comp * D with D = diag(1, 1e5, 1e10, 1e15, 1e20)
        // where unbalanced QR loses accuracy while Osborne-balanced `real_eigenvalues` stays tight!
        let d_scales = [1.0_f64, 1e5, 1e10, 1e15, 1e20];
        let comp_bad = Mat::from_fn(5, 5, |i, j| comp[(i, j)] * (d_scales[j] / d_scales[i]));
        let eigs_bad = real_eigenvalues(comp_bad.as_ref()).unwrap();
        let expected_roots = [
            Complex64::new(0.6, -0.5),
            Complex64::new(0.6, 0.5),
            Complex64::from_real(0.8),
            Complex64::from_real(1.0),
            Complex64::from_real(1.25),
        ];
        assert_eigs_multiset_close(&eigs_bad, &expected_roots, 1e-12);
    }

    #[test]
    fn orthogonal_rotation_frank_grcar_wilkinson_and_extreme_scales() {
        // 1. Block orthogonal rotation matrix (n = 17: 8 planar rotations + 1 reflection = -1),
        // exercising zero-diagonal cyclic Hessenberg blocks and exceptional shifts!
        let n_rot = 17;
        let mut rot = Mat::<f64>::zeros(n_rot, n_rot);
        for b in 0..8 {
            let theta = 0.23 * ((b + 1) as f64);
            let (c, s) = (theta.cos(), theta.sin());
            rot[(2 * b, 2 * b)] = c;
            rot[(2 * b, 2 * b + 1)] = -s;
            rot[(2 * b + 1, 2 * b)] = s;
            rot[(2 * b + 1, 2 * b + 1)] = c;
        }
        rot[(16, 16)] = -1.0;
        let schur_rot = RealSchur::factor(rot.as_ref()).unwrap();
        verify_schur_invariants(rot.as_ref(), &schur_rot, 1e-13);
        for eig in schur_rot.eigenvalues() {
            assert!((eig.norm() - 1.0).abs() <= 1e-13);
        }

        // 1b. Classic Francis zero-shift trap: cyclic permutation matrices P_12 (even) & P_13 (odd),
        // whose eigenvalues are the exact n-th roots of unity exp(2*pi*i*k/n)!
        for n_cyc in [12_usize, 13_usize] {
            let mut cyc = Mat::<f64>::zeros(n_cyc, n_cyc);
            cyc[(0, n_cyc - 1)] = 1.0;
            for i in 1..n_cyc {
                cyc[(i, i - 1)] = 1.0;
            }
            let schur_cyc = RealSchur::factor(cyc.to_row_major().as_ref()).unwrap();
            verify_schur_invariants(cyc.as_ref(), &schur_cyc, 1e-13);
            let got_cyc = real_eigenvalues(cyc.as_ref()).unwrap();
            let exp_cyc: Vec<Complex64> = (0..n_cyc)
                .map(|k| {
                    let ang = 2.0 * core::f64::consts::PI * (k as f64) / (n_cyc as f64);
                    Complex64::new(ang.cos(), ang.sin())
                })
                .collect();
            assert_eigs_multiset_close(schur_cyc.eigenvalues(), &exp_cyc, 1e-13);
            assert_eigs_multiset_close(&got_cyc, &exp_cyc, 1e-13);
        }

        // 2. Grcar nonsymmetric matrix (n = 36, subdiagonal -1, diagonal 1, 3 superdiagonals +1:
        // classic highly non-normal complex-spectrum benchmark) + determinant check!
        let n_grcar = 36;
        let grcar = Mat::from_fn(n_grcar, n_grcar, |i, j| {
            if i == j + 1 {
                -1.0
            } else if j >= i && j <= i + 3 {
                1.0
            } else {
                0.0
            }
        });
        let schur_g = RealSchur::factor(grcar.as_ref()).unwrap();
        verify_schur_invariants(grcar.as_ref(), &schur_g, 1e-13);
        let (lu_sign, lu_log_det) = Lu::factor(grcar.as_ref()).unwrap().log_abs_det();
        let eig_log_det: f64 = schur_g.eigenvalues().iter().map(|z| z.norm().ln()).sum();
        let neg_real_cnt = schur_g
            .eigenvalues()
            .iter()
            .filter(|z| z.im == 0.0 && z.re < 0.0)
            .count();
        let eig_sign = if neg_real_cnt % 2 == 0 { 1.0 } else { -1.0 };
        assert_eq!(eig_sign, lu_sign);
        assert!((eig_log_det - lu_log_det).abs() <= 1e-11 * lu_log_det.abs().max(1.0));

        // 3. Frank upper-Hessenberg matrix (n = 16) and Wilkinson nonsymmetric perturbed matrix (n = 50).
        let n_frank = 16;
        let frank = Mat::from_fn(n_frank, n_frank, |i, j| {
            if i > j + 1 {
                0.0
            } else {
                (n_frank - i.max(j)) as f64
            }
        });
        let schur_f = RealSchur::factor(frank.as_ref()).unwrap();
        verify_schur_invariants(frank.as_ref(), &schur_f, 1e-13);

        let n_wilk = 50;
        let wilk = Mat::from_fn(n_wilk, n_wilk, |i, j| {
            let mid = (n_wilk as f64 - 1.0) * 0.5;
            if i == j {
                (i as f64 - mid).abs()
            } else if i == j + 1 {
                1.0
            } else if j == i + 1 {
                -0.85
            } else if j == i + 2 {
                0.25
            } else {
                0.0
            }
        });
        let schur_w = RealSchur::factor(wilk.as_ref()).unwrap();
        verify_schur_invariants(wilk.as_ref(), &schur_w, 1e-13);

        // Compare RealSchur eigenvalues vs Osborne-balanced `real_eigenvalues` on n = 50.
        let ew2 = real_eigenvalues(wilk.as_ref()).unwrap();
        assert_eigs_multiset_close(schur_w.eigenvalues(), &ew2, 1e-11);

        // 4. Extreme scales: 1e-300, 1e300, and deep subnormals f64::from_bits(1).
        for scale in [1e-300_f64, 1e300] {
            let a_ext = Mat::from_row_major_slice(
                &[
                    2.0 * scale,
                    -3.0 * scale,
                    0.5 * scale,
                    3.0 * scale,
                    2.0 * scale,
                    -scale,
                    0.0,
                    0.0,
                    -4.0 * scale,
                ],
                3,
                3,
            )
            .unwrap();
            let s_ext = RealSchur::factor(a_ext.as_ref()).unwrap();
            verify_schur_invariants(a_ext.as_ref(), &s_ext, 1e-13);
            let e_ext = real_eigenvalues(a_ext.as_ref()).unwrap();
            let exp_ext = [
                Complex64::from_real(-4.0 * scale),
                Complex64::new(2.0 * scale, -3.0 * scale),
                Complex64::new(2.0 * scale, 3.0 * scale),
            ];
            assert_eigs_multiset_close(&e_ext, &exp_ext, 1e-13 * scale);
        }

        // Subnormal complex rotation: [[0, -2*min_sub], [2*min_sub, 0]] -> +- 2*min_sub * i!
        let min_sub = f64::from_bits(1);
        let sub_rot =
            Mat::from_row_major_slice(&[0.0, -2.0 * min_sub, 2.0 * min_sub, 0.0], 2, 2).unwrap();
        let s_sub = RealSchur::factor(sub_rot.as_ref()).unwrap();
        verify_schur_invariants(sub_rot.as_ref(), &s_sub, 1e-13);
        assert_eigs_multiset_close(
            s_sub.eigenvalues(),
            &[
                Complex64::new(0.0, -2.0 * min_sub),
                Complex64::new(0.0, 2.0 * min_sub),
            ],
            0.0,
        );

        // Fail-closed validation checks: empty, non-square, NaN/Inf, and eigenvalue overflow.
        assert!(matches!(
            RealSchur::factor(Mat::<f64>::zeros(0, 0).as_ref()),
            Err(Error::InvalidInput { .. })
        ));
        assert!(matches!(
            real_eigenvalues(Mat::<f64>::zeros(2, 3).as_ref()),
            Err(Error::DimensionMismatch { .. })
        ));
        let nan_m = Mat::from_row_major_slice(&[1.0, f64::NAN, 0.0, 1.0], 2, 2).unwrap();
        assert!(matches!(
            RealSchur::factor(nan_m.as_ref()),
            Err(Error::NonFiniteInput { index: 2, .. }) // col-major (0, 1) -> col 1 * 2 + 0 = 2
        ));
        let overflow_eig =
            Mat::from_row_major_slice(&[1.2e308, 1.2e308, 1.2e308, 1.2e308], 2, 2).unwrap();
        assert!(matches!(
            real_eigenvalues(overflow_eig.as_ref()), // lambda = 2.4e308 > f64::MAX
            Err(Error::NumericalInstability { .. })
        ));
    }
}
