//! Real nonsymmetric Schur decomposition ($A = Z T Z^\top$, [`RealSchur`]) and Osborne-balanced
//! nonsymmetric eigenvalue solver ([`real_eigenvalues`]).
//!
//! - Isolate triangular rows/columns, then balance the active block by exact binary shifts
//!   before applying a centered power-of-two scale. A common shift must preserve every input.
//! - After diagonal balancing, recover an orthogonal basis by QR of the rescaled Schur
//!   vectors. Verify the projection onto this basis before accepting its canonical blocks.
//! - Reduce upper Hessenberg matrices via Francis implicit double-shift QR iteration (`dlahqr`)
//!   with LAPACK two-subdiagonal interior bulge starts, Wilkinson exceptional shifts every ten
//!   stagnation steps, and `dlanv2`-equivalent canonical $2 \times 2$ Schur block standardization.

mod balance;
#[cfg(test)]
mod tests;

use balance::{Balance, osborne_balance_in_place, prescale, upper_hessenberg};
use linearspan_blas::{
    apply_block_householder_left_in_place, apply_givens_cols, apply_givens_rows,
    build_block_householder_t, gemm, gemm_into, givens_rotation, householder_reflector,
};
use linearspan_core::{
    Complex64, Error, Mat, MatRef, Result, Workspace, auto_gemm_par, exact::scaled_triple_sum,
    validate_finite_mat_named,
};

use crate::{
    centered_spectrum_shift, ilog2_floor_pos, scale_by_pow2_exp, validate_non_empty_square_mat,
};

/// Block size for compact-WY accumulation of the orthogonal Hessenberg basis $Q$.
#[cfg(not(miri))]
const HESS_WY_NB: usize = 32;
#[cfg(miri)]
const HESS_WY_NB: usize = 16;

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

fn checked_scale(x: f64, k: i32) -> Result<f64> {
    let y = scale_by_pow2_exp(x, k);
    if y.is_finite() && (y != 0.0 || x == 0.0) {
        Ok(y)
    } else {
        Err(Error::NumericalInstability {
            detail: format!("RealSchur cannot represent {x:e} times 2^{k}"),
        })
    }
}

fn sqrt_abs((m, e): (f64, i32)) -> Result<f64> {
    checked_scale(scale_by_pow2_exp(m.abs(), e & 1).sqrt(), e >> 1)
}

/// Check against the original discriminant before replacing the block,
/// then against the returned eigenvalues after restoring original units.
fn verify_imaginary_part(b: f64, c: f64, expected: f64) -> Result<()> {
    let im = sqrt_abs(scaled_triple_sum([[b, c, 1.0]])?)?;
    if (im - expected).abs() > 8.0 * f64::EPSILON * expected {
        return Err(Error::NumericalInstability {
            detail: "RealSchur cannot represent both off-diagonals of a conjugate block accurately"
                .to_owned(),
        });
    }
    Ok(())
}

fn divide_scaled((m, e): (f64, i32), x: f64) -> Result<f64> {
    let ex = ilog2_floor_pos(x);
    checked_scale(m / scale_by_pow2_exp(x, -ex), e - ex)
}

/// Use the trace, determinant and discriminant instead of reading roots
/// from rounded rotations. Only a caller accumulating Z needs an
/// orthogonal transformation preserving the skew component b-c. For
/// shifts and eigenvalues alone, return the real diagonal or a balanced
/// conjugate pair even if the orthogonal block would be unrepresentable.
fn solve_2x2(a: f64, b: f64, c: f64, d: f64, orthogonal: bool) -> Result<Schur2x2> {
    if ![a, b, c, d].iter().all(|x| x.is_finite()) {
        return Err(Error::NumericalInstability {
            detail: "RealSchur encountered a non-finite shift or diagonal block".to_owned(),
        });
    }
    let real = |a, b, d, cs, sn| Schur2x2 {
        a,
        b,
        c: 0.0,
        d,
        cs,
        sn,
        eig1: Complex64::from_real(a),
        eig2: Complex64::from_real(d),
    };
    if c == 0.0 {
        return Ok(real(a, b, d, 1.0, 0.0));
    }
    if b == 0.0 {
        return Ok(real(d, -c, a, 0.0, 1.0));
    }

    let delta = if a == d {
        scaled_triple_sum([[b, c, 1.0]])?
    } else {
        // Expanding (a-d)^2 / 4 preserves the sign near cancellation.
        // Applying the factors before accumulation could flush subnormals.
        scaled_triple_sum([[a, a, 0.25], [-a, d, 0.5], [d, d, 0.25], [b, c, 1.0]])?
    };
    let mean = a.midpoint(d);
    let tau = sqrt_abs(delta)?;
    if delta.0 >= 0.0 {
        // Choose the larger-magnitude root first. Vieta's relation
        // recovers the smaller one even for a nearly singular matrix.
        let large = checked_scale(mean + tau.copysign(mean), 0)?;
        let small = if large == 0.0 {
            if a != -d {
                return Err(Error::NumericalInstability {
                    detail: "RealSchur repeated root underflowed".to_owned(),
                });
            }
            0.0
        } else {
            divide_scaled(scaled_triple_sum([[a, d, 1.0], [-b, c, 1.0]])?, large)?
        };
        let p = a.midpoint(-d);
        let (aa, dd) = if p.is_sign_negative() == mean.is_sign_negative() {
            (large, small)
        } else {
            (small, large)
        };
        if !orthogonal {
            return Ok(real(aa, 0.0, dd, 1.0, 0.0));
        }
        let z = p + tau.copysign(p);
        let (cs, sn, _) = if z.is_finite() {
            givens_rotation(z, c)
        } else {
            givens_rotation(0.5 * p + 0.5 * tau.copysign(p), 0.5 * c)
        };
        return Ok(real(aa, checked_scale(b - c, 0)?, dd, cs, sn));
    }

    if mean == 0.0 && a != -d {
        return Err(Error::NumericalInstability {
            detail: "RealSchur conjugate pair real part underflowed".to_owned(),
        });
    }
    let (bb, cc, cs, sn) = if !orthogonal {
        (tau, -tau, 1.0, 0.0)
    } else if a == d {
        (b, c, 1.0, 0.0)
    } else {
        // A half-angle rotation equalizes the two diagonals. The larger
        // off-diagonal has magnitude (|b-c| + hypot(b+c,a-d))/2.
        // Recover the smaller one from b'c'=delta, avoiding cancellation.
        let e = ilog2_floor_pos(b.abs().max(c.abs()));
        let sigma = scale_by_pow2_exp(b + c, -e);
        let diff = if (a - d).is_finite() {
            scale_by_pow2_exp(a - d, -e)
        } else {
            scale_by_pow2_exp(a, -e) - scale_by_pow2_exp(d, -e)
        };
        let (cos2, sin2, r) = givens_rotation(sigma, diff);
        let cs = (0.5 * (1.0 + cos2)).sqrt();
        let sn = -0.5 * sin2 / cs;
        let big = checked_scale(
            0.5 * (scale_by_pow2_exp(b.abs(), -e) + scale_by_pow2_exp(c.abs(), -e) + r.abs()),
            e,
        )?;
        let little = divide_scaled(delta, big)?.abs();
        if little.is_subnormal() {
            verify_imaginary_part(big, little, tau)?;
        }

        let (x, y) = if (sigma >= 0.0) == (b > 0.0) {
            (big, little)
        } else {
            (little, big)
        };
        (x.copysign(b), y.copysign(c), cs, sn)
    };
    Ok(Schur2x2 {
        a: mean,
        b: bb,
        c: cc,
        d: mean,
        cs,
        sn,
        eig1: Complex64::new(mean, tau),
        eig2: Complex64::new(mean, -tau),
    })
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
    if upper_hessenberg(h, ilo, ihi) {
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
            // Solve an exactly separated trailing pair as a pair. In larger
            // blocks the Ahues–Tisseur test checks the effect of dropping c
            // on the characteristic polynomial, not just its magnitude.
            let pair = lo + 1 == hi && (lo == base_lo + 1 || h[(lo - 1, lo - 2)] == 0.0);
            let a = h[(lo - 1, lo - 1)];
            let d = h[(lo, lo)];
            let b = h[(lo - 1, lo)].abs();
            // Compare |bc| <= eps |d| |a-d| without forming a-d, which
            // may overflow for finite diagonals of opposite signs.
            let signed_eps = if a >= d { f64::EPSILON } else { -f64::EPSILON };
            if !pair
                && sub <= f64::EPSILON * a.abs() + f64::EPSILON * d.abs()
                && scaled_triple_sum([
                    [b, sub, 1.0],
                    [-d.abs(), a, signed_eps],
                    [d.abs(), d, signed_eps],
                ])?
                .0 <= 0.0
            {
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
            // A large isolated eigenvalue can prevent an upward global shift.
            // Normalize a tiny pair locally so its half-trace and square root
            // round only after the roots are combined. The rotation is unchanged.
            let entries = [h[(i0, i0)], h[(i0, i1)], h[(i1, i0)], h[(i1, i1)]];
            let shift = if entries.iter().all(|x| x.abs() <= f64::MIN_POSITIVE) {
                1022
            } else {
                0
            };
            let [a, b, c, d] = entries.map(|x| scale_by_pow2_exp(x, shift));
            let s2 = solve_2x2(a, b, c, d, z.is_some())?;
            h[(i0, i0)] = checked_scale(s2.a, -shift)?;
            h[(i0, i1)] = checked_scale(s2.b, -shift)?;
            h[(i1, i0)] = checked_scale(s2.c, -shift)?;
            h[(i1, i1)] = checked_scale(s2.d, -shift)?;
            if shift != 0 && s2.eig1.im != 0.0 {
                verify_imaginary_part(
                    h[(i0, i1)],
                    h[(i1, i0)],
                    checked_scale(s2.eig1.im, -shift)?,
                )?;
            }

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

        // 3. Double-shift selection (trailing 2x2 `dlanv2` or Wilkinson exceptional shifts every ten steps).
        let shift_block = if stag_iters == 10 || stag_iters == 30 {
            let s = h[(hi - 1, hi - 2)].abs() + h[(hi - 2, hi - 3)].abs();
            let a_ad = EXCEPTIONAL_DAT1.mul_add(s, h[(hi - 1, hi - 1)]);
            let b_ad = EXCEPTIONAL_DAT2 * s;
            solve_2x2(a_ad, b_ad, s, a_ad, false)
        } else if stag_iters.is_multiple_of(10) {
            let s = h[(lo + 1, lo)].abs() + h[(lo + 2, lo + 1)].abs();
            let a_ad = EXCEPTIONAL_DAT1.mul_add(s, h[(lo, lo)]);
            let b_ad = EXCEPTIONAL_DAT2 * s;
            solve_2x2(a_ad, b_ad, s, a_ad, false)
        } else {
            let m1 = hi - 2;
            let m2 = hi - 1;
            solve_2x2(h[(m1, m1)], h[(m1, m2)], h[(m2, m1)], h[(m2, m2)], false)
        };
        let shift_block = shift_block?;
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

/// Extract canonical blocks in diagonal order, undoing the shift only
/// on the active submatrix. Isolated eigenvalues stayed in original units.
fn extract_unscaled_eigenvalues(
    t: MatRef<'_, f64>,
    lo: usize,
    hi: usize,
    global_shift: i32,
) -> Result<Vec<Complex64>> {
    let n = t.nrows();
    let mut eigs = Vec::with_capacity(n);
    let mut i = 0;
    while i < n {
        let k = if (lo..hi).contains(&i) {
            -global_shift
        } else {
            0
        };
        let re = checked_scale(t[(i, i)], k)?;
        if i + 1 < n && t[(i + 1, i)] != 0.0 {
            let b = t[(i, i + 1)];
            let c = t[(i + 1, i)];
            if b == 0.0
                || b.signum() == c.signum()
                || !b.is_finite()
                || !c.is_finite()
                || t[(i, i)] != t[(i + 1, i + 1)]
            {
                return Err(Error::NumericalInstability {
                    detail: format!("RealSchur invalid block at {i}"),
                });
            }
            let (m, e) = scaled_triple_sum([[b, c, 1.0]])?;
            let im = sqrt_abs((m, e + 2 * k))?;
            eigs.push(Complex64::new(re, im));
            eigs.push(Complex64::new(re, -im));
            i += 2;
        } else {
            eigs.push(Complex64::from_real(re));
            i += 1;
        }
    }
    Ok(eigs)
}

/// Recover an orthogonal basis after diagonal balancing. In permuted
/// coordinates the balanced active block satisfies B = Q S Q^T. From
/// D Q = U R we get A = U (R S R^-1) U^T. Forming the triangular
/// inverse is ill-conditioned, so project the original A onto U instead.
/// Isolated rows and columns have Q = I and do not need diagonal scaling.
fn restore_orthogonal(
    a: MatRef<'_, f64>,
    t: &mut Mat<f64>,
    z: &mut Mat<f64>,
    eigs: &[Complex64],
    balance: Balance,
) -> Result<i32> {
    let n = t.nrows();
    let min = balance.powers.iter().copied().min().unwrap_or(0);
    let max = balance.powers.iter().copied().max().unwrap_or(0);
    let offset = centered_spectrum_shift(min, max);
    for i in 0..n {
        for j in 0..n {
            t[(i, j)] = checked_scale(z[(i, j)], balance.powers[i] + offset)?;
            z[(i, j)] = if balance.perm[j] == i { 1.0 } else { 0.0 };
        }
    }
    for k in 0..n {
        for i in k + 1..n {
            if t[(i, k)] == 0.0 {
                continue;
            }
            let (cs, sn, r) = givens_rotation(t[(k, k)], t[(i, k)]);
            t[(k, k)] = r;
            apply_givens_rows(t.as_mut().subcols_mut(k + 1, n - k - 1)?, k, i, cs, sn)?;
            apply_givens_cols(z.as_mut(), k, i, cs, sn)?;
        }
        if t[(k, k)] == 0.0 || !t[(k, k)].is_finite() {
            return Err(Error::NumericalInstability {
                detail: format!("RealSchur lost rank recovering column {k}"),
            });
        }
    }
    let mut norm = 0.0f64;
    for j in 0..n {
        for i in 0..n {
            t[(i, j)] = a[(i, j)];
            norm = norm.max(a[(i, j)].abs());
        }
    }
    let shift = prescale(t, 0, n);
    let par = auto_gemm_par(n, n, n);
    let tmp = gemm(z.as_ref().transpose(), t.as_ref(), par)?;
    gemm_into(
        0.0,
        t.as_mut(),
        1.0,
        tmp.as_ref(),
        z.as_ref(),
        par,
        &mut Workspace::new(),
    )?;

    // Preserve the balanced roots, including the tiny subdiagonal
    // determined by b' c' = -im^2. Bound every change to U^T A U.
    let tolerance = scale_by_pow2_exp(norm, shift) * (32.0 * f64::EPSILON * n as f64);
    let replace = |slot: &mut f64, value: f64| -> Result<()> {
        if !(*slot - value).is_finite() || (*slot - value).abs() > tolerance {
            return Err(Error::NumericalInstability {
                detail: "RealSchur failed the orthogonal projection residual check".to_owned(),
            });
        }
        *slot = value;
        Ok(())
    };
    let mut k = 0;
    while k < n {
        let end = if eigs[k].im == 0.0 { k + 1 } else { k + 2 };
        if end == k + 2 {
            let j = k + 1;
            let (x, y, _) = givens_rotation(t[(k, j)] + t[(j, k)], t[(k, k)] - t[(j, j)]);
            let cs = (0.5 * (1.0 + x)).sqrt();
            let sn = -0.5 * y / cs;
            apply_givens_rows(t.as_mut(), k, j, cs, sn)?;
            apply_givens_cols(t.as_mut(), k, j, cs, sn)?;
            apply_givens_cols(z.as_mut(), k, j, cs, sn)?;
            let (p, q) = if t[(k, j)].abs() >= t[(j, k)].abs() {
                (k, j)
            } else {
                (j, k)
            };
            let im = checked_scale(eigs[k].im, shift)?;
            if t[(p, q)] == 0.0 {
                replace(&mut t[(p, q)], im)?;
            }
            let small = divide_scaled(scaled_triple_sum([[-im, im, 1.0]])?, t[(p, q)])?;
            replace(&mut t[(q, p)], small)?;
        }
        for j in k..end {
            replace(&mut t[(j, j)], checked_scale(eigs[j].re, shift)?)?;
            for i in end..n {
                replace(&mut t[(i, j)], 0.0)?;
            }
        }
        k = end;
    }
    Ok(shift)
}

/// Real Schur decomposition $A = Z T Z^\top$ of a real square nonsymmetric matrix
/// $A \in \mathbb{R}^{n \times n}$.
///
/// With the iteration budget proportional to the matrix dimension, the
/// full decomposition takes at most cubic time and quadratic storage.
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
    /// [`Error::AllocationFailed`] / [`Error::NumericalInstability`] on allocation failure,
    /// unrepresentable output, or an inaccurate recovery of the orthogonal Schur form.
    pub fn factor(a: MatRef<'_, f64>) -> Result<Self> {
        let n = validate_non_empty_square_mat("RealSchur::factor", a)?;
        validate_finite_mat_named("a", a)?;

        let mut t = Mat::<f64>::try_zeros(n, n)?;
        for j in 0..n {
            for i in 0..n {
                t[(i, j)] = a[(i, j)];
            }
        }
        let mut balance = Balance {
            perm: (0..n).collect(),
            powers: vec![0; n],
        };
        let (ilo, ihi) = osborne_balance_in_place(&mut t, Some(&mut balance));
        let balanced = balance.powers.iter().any(|&p| p != 0);
        let (lo, hi) = if balanced { (ilo, ihi) } else { (0, n) };
        if balanced {
            // Couplings to isolated indices do not affect the spectrum.
            // Recover them from the original matrix during projection.
            for j in 0..n {
                for i in 0..n {
                    if i != j && (!(lo..hi).contains(&i) || !(lo..hi).contains(&j)) {
                        t[(i, j)] = 0.0;
                    }
                }
            }
        }
        let global_shift = prescale(&mut t, lo, hi);
        let mut z =
            reduce_to_hessenberg(&mut t, lo, hi, true)?.ok_or_else(|| Error::InvalidInput {
                detail: "internal Hessenberg builder failed to return orthogonal Z".to_owned(),
            })?;
        francis_qr_hessenberg(&mut t, Some(&mut z), lo, hi)?;

        // Extract eigenvalues before unscaling `t` so deep-subnormal imaginary parts never lose
        // precision to premature subdiagonal flushing.
        let eigs = extract_unscaled_eigenvalues(t.as_ref(), lo, hi, global_shift)?;
        let global_shift = if balanced {
            restore_orthogonal(a, &mut t, &mut z, &eigs, balance)?
        } else {
            if balance.perm.iter().enumerate().any(|(i, &j)| i != j) {
                let mut tmp = vec![0.0; n];
                for j in 0..n {
                    for i in 0..n {
                        tmp[balance.perm[i]] = z[(i, j)];
                    }
                    for i in 0..n {
                        z[(i, j)] = tmp[i];
                    }
                }
            }
            global_shift
        };

        for j in 0..n {
            for i in 0..n {
                t[(i, j)] = checked_scale(t[(i, j)], -global_shift)?;
                if !z[(i, j)].is_finite() {
                    return Err(Error::NumericalInstability {
                        detail: format!(
                            "RealSchur::factor orthogonal basis entry ({i}, {j}) is non-finite"
                        ),
                    });
                }
            }
        }

        // In the subnormal range even nonzero rounding of an off-diagonal
        // can change the radius by a large relative amount.
        for (i, lambda) in eigs.iter().enumerate() {
            if lambda.im > 0.0 {
                verify_imaginary_part(t[(i, i + 1)], t[(i + 1, i)], lambda.im)?;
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
/// via permutation isolation, exact power-of-two Osborne diagonal balancing (`dgebal`),
/// centered scaling, Householder reduction to upper Hessenberg form, and Francis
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

    let mut h = Mat::<f64>::try_zeros(n, n)?;
    for j in 0..n {
        for i in 0..n {
            h[(i, j)] = a[(i, j)];
        }
    }
    let (ilo, ihi) = osborne_balance_in_place(&mut h, None);
    let global_shift = prescale(&mut h, ilo, ihi);
    if ihi > ilo + 1 {
        let _ = reduce_to_hessenberg(&mut h, ilo, ihi, false)?;
        francis_qr_hessenberg(&mut h, None, ilo, ihi)?;
    }

    extract_unscaled_eigenvalues(h.as_ref(), ilo, ihi, global_shift)
}
