//! Discrete-time Sylvester (Stein) equation solver ($X - A X B = C$):
//!
//! 1. Exact $O(mn)$ FMA diagonal fast path (`diagonal(a) && diagonal(b)`).
//! 2. Direct $O(mn(m + n))$ quasi-triangular Stein fast path when `a` and `b` are already
//!    quasi-upper- or quasi-lower-triangular (`0` Schur, `0` GEMMs).
//! 3. Single-[`Workspace`] power-of-two balanced Smith doubling with rigorous Neumann-tail early
//!    termination ($\theta_k = \|A_k\|_F \|B_k\|_F \le 0.25$ and
//!    $\|\Delta_k\|_F \frac{\theta_k}{1 - \theta_k} \le 2^{-52} \|X_{k+1}\|_F$ checked *before*
//!    squaring $A_k, B_k$).
//! 4. General zero-allocation `with_fma` Bartels–Stewart real-Schur discrete Stein solver for all
//!    non-contractive or slowly contracting invertible systems of arbitrary dimension `(m, n)`,
//!    failing closed with [`Error::SingularMatrix`] on eigenvalue resonance $\lambda_A \lambda_B = 1$.

use linearspan_blas::{
    blas1::with_fma,
    blas3::{gemm_into_with_frame, gemm_workspace_bytes},
};
use linearspan_core::{
    Complex64, Error, Execution, Mat, MatMut, MatRef, Par, Result, Workspace, WorkspaceFrame,
    auto_gemm_par, exact::scaled_triple_sum, frobenius_norm, validate_finite_mat_named,
};

use super::{MAX_DOUBLING_ITER, diagonal, diagonal_sylvester, scaled_quotient, smith_product};
use crate::schur::{Balance, factor_schur_with_workspace};
use crate::{ilog2_floor_pos, pow2_f64, scale_by_pow2_exp, validate_non_empty_square_mat};

const TINY_SMITH_THRESH: f64 = pow2_f64(-480);

/// Returns `true` iff square matrix `a` is quasi-upper-triangular (zeros strictly below the first
/// subdiagonal and no two adjacent nonzero subdiagonal entries).
fn is_quasi_upper_triangular(a: MatRef<'_, f64>) -> bool {
    let n = a.nrows();
    for j in 0..n {
        for i in (j + 2)..n {
            if a[(i, j)] != 0.0 {
                return false;
            }
        }
    }
    for j in 0..n.saturating_sub(2) {
        if a[(j + 1, j)] != 0.0 && a[(j + 2, j + 1)] != 0.0 {
            return false;
        }
    }
    true
}

/// Returns `true` iff square matrix `a` is quasi-lower-triangular (`a.transpose()` is
/// quasi-upper-triangular).
fn is_quasi_lower_triangular(a: MatRef<'_, f64>) -> bool {
    is_quasi_upper_triangular(a.transpose())
}

/// Scan `(min_abs_nz, max_abs, frob_sq)` in one 4-way `mul_add` pass inside `with_fma`.
#[inline(always)]
fn scan_slice_stats_inner(xs: &[f64]) -> (f64, f64, f64) {
    let mut min_abs = f64::INFINITY;
    let mut max_abs = 0.0_f64;
    let mut s = [0.0_f64; 4];
    let (chunks, rem) = xs.as_chunks::<4>();
    for ch in chunks {
        for lane in 0..4 {
            let v = ch[lane];
            let av = v.abs();
            if av > max_abs {
                max_abs = av;
            }
            if av != 0.0 && av < min_abs {
                min_abs = av;
            }
            s[lane] = v.mul_add(v, s[lane]);
        }
    }
    let mut tail = 0.0_f64;
    for &v in rem {
        let av = v.abs();
        if av > max_abs {
            max_abs = av;
        }
        if av != 0.0 && av < min_abs {
            min_abs = av;
        }
        tail = v.mul_add(v, tail);
    }
    let frob_sq = ((s[0] + s[1]) + (s[2] + s[3])) + tail;
    (min_abs, max_abs, frob_sq)
}

#[inline(always)]
fn scale_slice_pow2_inner(xs: &mut [f64], mult: f64) {
    let (chunks, rem) = xs.as_chunks_mut::<4>();
    for ch in chunks {
        for v in ch.iter_mut() {
            *v *= mult;
        }
    }
    for v in rem {
        *v *= mult;
    }
}

/// Fused `with_fma` scan + lossless power-of-two balancing of `(a_slice, b_slice)`.
///
/// Returns `Ok(Some((na, nb, tiny_a, tiny_b)))` on success, `Ok(None)` if balancing would overflow
/// or lose subnormal mantissa bits (signaling fallback to Bartels–Stewart).
fn scan_and_balance_pair(
    a_slice: &mut [f64],
    m: usize,
    b_slice: &mut [f64],
    n: usize,
) -> Result<Option<(f64, f64, bool, bool)>> {
    let (mut min_a, max_a, frob_sq_a, mut min_b, max_b, frob_sq_b) = with_fma(
        #[inline(always)]
        || {
            let (ma_min, ma_max, fa) = scan_slice_stats_inner(a_slice);
            let (mb_min, mb_max, fb) = scan_slice_stats_inner(b_slice);
            (ma_min, ma_max, fa, mb_min, mb_max, fb)
        },
    );
    if !max_a.is_finite() || !max_b.is_finite() {
        return Ok(None);
    }
    if max_a == 0.0 || max_b == 0.0 {
        return Ok(Some((0.0, 0.0, false, false)));
    }

    let shift = (ilog2_floor_pos(max_b) - ilog2_floor_pos(max_a)) / 2;
    if shift != 0 {
        let can_scale_exact = |slice: &[f64], min_v: f64, max_v: f64, exp: i32| -> bool {
            if ilog2_floor_pos(max_v) + exp > 1023 {
                return false;
            }
            if exp < 0 && ilog2_floor_pos(min_v) + exp < -1022 {
                // Verify no nonzero entry loses mantissa bits below normal range.
                for &old in slice {
                    if old != 0.0 {
                        let scaled = scale_by_pow2_exp(old, exp);
                        if !scaled.is_finite()
                            || (scaled.abs() <= f64::MIN_POSITIVE
                                && scale_by_pow2_exp(scaled, -exp) != old)
                        {
                            return false;
                        }
                    }
                }
            }
            true
        };
        if !can_scale_exact(a_slice, min_a, max_a, shift)
            || !can_scale_exact(b_slice, min_b, max_b, -shift)
        {
            return Ok(None);
        }
        if (-1022..=1022).contains(&shift) {
            let ma = pow2_f64(shift);
            let mb = pow2_f64(-shift);
            with_fma(
                #[inline(always)]
                || {
                    scale_slice_pow2_inner(a_slice, ma);
                    scale_slice_pow2_inner(b_slice, mb);
                },
            );
        } else {
            for v in a_slice.iter_mut() {
                *v = scale_by_pow2_exp(*v, shift);
            }
            for v in b_slice.iter_mut() {
                *v = scale_by_pow2_exp(*v, -shift);
            }
        }
        min_a = scale_by_pow2_exp(min_a, shift);
        min_b = scale_by_pow2_exp(min_b, -shift);
    }

    let na = if frob_sq_a.is_finite() && frob_sq_a > f64::MIN_POSITIVE {
        scale_by_pow2_exp(frob_sq_a.sqrt(), shift)
    } else {
        frobenius_norm(MatRef::from_col_major_slice(a_slice, m, m)?)?
    };
    let nb = if frob_sq_b.is_finite() && frob_sq_b > f64::MIN_POSITIVE {
        scale_by_pow2_exp(frob_sq_b.sqrt(), -shift)
    } else {
        frobenius_norm(MatRef::from_col_major_slice(b_slice, n, n)?)?
    };
    if !na.is_finite() || !nb.is_finite() {
        return Ok(None);
    }
    Ok(Some((
        na,
        nb,
        min_a < TINY_SMITH_THRESH,
        min_b < TINY_SMITH_THRESH,
    )))
}

/// Fused `X += delta` + `(x_frob_sq, delta_frob_sq, x_min_abs, all_finite)` inside `with_fma`.
#[inline(always)]
fn add_delta_and_norms_inner(x: &mut [f64], delta: &[f64]) -> (f64, f64, f64, bool, bool, bool) {
    let mut sx = [0.0_f64; 4];
    let mut sd = [0.0_f64; 4];
    let mut x_min = f64::INFINITY;
    let mut all_finite = true;
    let mut any_x_nz = false;
    let mut any_d_nz = false;

    let (cx, rx) = x.as_chunks_mut::<4>();
    let (cd, rd) = delta.as_chunks::<4>();
    for (vx, vd) in cx.iter_mut().zip(cd) {
        for lane in 0..4 {
            let dv = vd[lane];
            let nv = vx[lane] + dv;
            vx[lane] = nv;
            all_finite &= nv.is_finite() & dv.is_finite();
            let an = nv.abs();
            if an != 0.0 {
                any_x_nz = true;
                if an < x_min {
                    x_min = an;
                }
            }
            if dv != 0.0 {
                any_d_nz = true;
            }
            sx[lane] = nv.mul_add(nv, sx[lane]);
            sd[lane] = dv.mul_add(dv, sd[lane]);
        }
    }
    let mut tx = 0.0_f64;
    let mut td = 0.0_f64;
    for (xv, &dv) in rx.iter_mut().zip(rd) {
        let nv = *xv + dv;
        *xv = nv;
        all_finite &= nv.is_finite() & dv.is_finite();
        let an = nv.abs();
        if an != 0.0 {
            any_x_nz = true;
            if an < x_min {
                x_min = an;
            }
        }
        if dv != 0.0 {
            any_d_nz = true;
        }
        tx = nv.mul_add(nv, tx);
        td = dv.mul_add(dv, td);
    }
    let x_sq = ((sx[0] + sx[1]) + (sx[2] + sx[3])) + tx;
    let d_sq = ((sd[0] + sd[1]) + (sd[2] + sd[3])) + td;
    (x_sq, d_sq, x_min, all_finite, any_x_nz, any_d_nz)
}

#[inline]
fn run_smith_gemm(
    left: MatRef<'_, f64>,
    right: MatRef<'_, f64>,
    dst: MatMut<'_, f64>,
    tiny: bool,
    par: Par,
    frame: WorkspaceFrame<'_>,
) -> Result<bool> {
    if tiny {
        smith_product(left, right, dst, |out| {
            gemm_into_with_frame(0.0, out, 1.0, left, right, par, frame)
        })
    } else {
        match gemm_into_with_frame(0.0, dst, 1.0, left, right, par, frame) {
            Ok(()) => Ok(true),
            Err(Error::NumericalInstability { .. } | Error::NonFiniteInput { .. }) => Ok(false),
            Err(other) => Err(other),
        }
    }
}

/// Attempt single-`Workspace` Smith doubling for $X - A X B = C$.
/// Returns `Ok(true)` if converged (writing `out`), `Ok(false)` to fall through to Bartels–Stewart.
fn try_smith_doubling(
    a: MatRef<'_, f64>,
    b: MatRef<'_, f64>,
    c: MatRef<'_, f64>,
    mut out: MatMut<'_, f64>,
    par: Par,
    ws: &mut Workspace,
) -> Result<bool> {
    let m = a.nrows();
    let n = b.nrows();
    let overflow = || Error::AllocationFailed {
        bytes: usize::MAX,
        align: 64,
    };
    let mm = m.checked_mul(m).ok_or_else(overflow)?;
    let nn = n.checked_mul(n).ok_or_else(overflow)?;
    let mn = m.checked_mul(n).ok_or_else(overflow)?;

    let gemm_bytes = gemm_workspace_bytes(m, n, m, par)?
        .max(gemm_workspace_bytes(m, n, n, par)?)
        .max(gemm_workspace_bytes(m, m, m, par)?)
        .max(gemm_workspace_bytes(n, n, n, par)?);
    let buf_bytes = Workspace::bytes_for::<f64>(mm)?
        .checked_mul(2)
        .and_then(|v| v.checked_add(Workspace::bytes_for::<f64>(nn).ok()?.checked_mul(2)?))
        .and_then(|v| v.checked_add(Workspace::bytes_for::<f64>(mn).ok()?.checked_mul(3)?))
        .and_then(|v| v.checked_add(gemm_bytes))
        .ok_or_else(overflow)?;

    let frame = ws.try_scope(buf_bytes)?;
    let (mut a_cur_buf, frame) = frame.try_alloc::<f64>(mm)?;
    let (mut a_next_buf, frame) = frame.try_alloc::<f64>(mm)?;
    let (mut b_cur_buf, frame) = frame.try_alloc::<f64>(nn)?;
    let (mut b_next_buf, frame) = frame.try_alloc::<f64>(nn)?;
    let (x_buf, frame) = frame.try_alloc::<f64>(mn)?;
    let (tmp_buf, frame) = frame.try_alloc::<f64>(mn)?;
    let (delta_buf, mut gemm_frame) = frame.try_alloc::<f64>(mn)?;

    MatMut::from_col_major_slice_mut(a_cur_buf, m, m)?.copy_from(a)?;
    MatMut::from_col_major_slice_mut(b_cur_buf, n, n)?.copy_from(b)?;
    MatMut::from_col_major_slice_mut(x_buf, m, n)?.copy_from(c)?;

    let Some((mut na, mut nb, mut tiny_a, mut tiny_b)) =
        scan_and_balance_pair(a_cur_buf, m, b_cur_buf, n)?
    else {
        return Ok(false);
    };
    if na == 0.0 || nb == 0.0 {
        out.copy_from(MatRef::from_col_major_slice(x_buf, m, n)?)?;
        return Ok(true);
    }

    let mut tiny_x = with_fma(
        #[inline(always)]
        || {
            let (min_x, _, _) = scan_slice_stats_inner(x_buf);
            min_x < TINY_SMITH_THRESH
        },
    );

    for k in 0..MAX_DOUBLING_ITER {
        let theta_k = na * nb;
        if !theta_k.is_finite() || (k >= 6 && theta_k >= 0.95) {
            return Ok(false);
        }

        let a_ref = MatRef::from_col_major_slice(a_cur_buf, m, m)?;
        let b_ref = MatRef::from_col_major_slice(b_cur_buf, n, n)?;
        let x_ref = MatRef::from_col_major_slice(x_buf, m, n)?;
        if !run_smith_gemm(
            a_ref,
            x_ref,
            MatMut::from_col_major_slice_mut(tmp_buf, m, n)?,
            tiny_a || tiny_x,
            par,
            gemm_frame.reborrow(),
        )? {
            return Ok(false);
        }
        let tmp_tiny = tiny_a || tiny_x || {
            with_fma(
                #[inline(always)]
                || {
                    let (min_t, _, _) = scan_slice_stats_inner(tmp_buf);
                    min_t < TINY_SMITH_THRESH
                },
            )
        };
        if !run_smith_gemm(
            MatRef::from_col_major_slice(tmp_buf, m, n)?,
            b_ref,
            MatMut::from_col_major_slice_mut(delta_buf, m, n)?,
            tmp_tiny || tiny_b,
            par,
            gemm_frame.reborrow(),
        )? {
            return Ok(false);
        }

        let (x_sq, d_sq, x_min, all_finite, any_x_nz, any_d_nz) = with_fma(
            #[inline(always)]
            || add_delta_and_norms_inner(x_buf, delta_buf),
        );
        if !all_finite {
            return Ok(false);
        }
        tiny_x = x_min < TINY_SMITH_THRESH;

        let x_norm = if !any_x_nz {
            0.0
        } else if x_sq.is_finite() && x_sq > f64::MIN_POSITIVE {
            x_sq.sqrt()
        } else {
            frobenius_norm(MatRef::from_col_major_slice(x_buf, m, n)?)?
        };
        let delta_norm = if !any_d_nz {
            0.0
        } else if d_sq.is_finite() && d_sq > f64::MIN_POSITIVE {
            d_sq.sqrt()
        } else {
            frobenius_norm(MatRef::from_col_major_slice(delta_buf, m, n)?)?
        };

        // Rigorous Neumann-tail stop BEFORE squaring `A_k` and `B_k`:
        // `theta_k <= 0.25` certifies `rho(A)*rho(B) < 1`, and the remaining infinite tail
        // `sum_{j>=1} A_k^j Delta_k B_k^j` is strictly bounded by `||Delta_k||_F * theta_k / (1 - theta_k)`.
        if theta_k <= 0.25 {
            let tail_bound = delta_norm * (theta_k / (1.0 - theta_k));
            if delta_norm == 0.0 || (x_norm > 0.0 && tail_bound <= pow2_f64(-52) * x_norm) {
                out.copy_from(MatRef::from_col_major_slice(x_buf, m, n)?)?;
                return Ok(true);
            }
        }

        if !run_smith_gemm(
            a_ref,
            a_ref,
            MatMut::from_col_major_slice_mut(a_next_buf, m, m)?,
            tiny_a,
            par,
            gemm_frame.reborrow(),
        )? || !run_smith_gemm(
            b_ref,
            b_ref,
            MatMut::from_col_major_slice_mut(b_next_buf, n, n)?,
            tiny_b,
            par,
            gemm_frame.reborrow(),
        )? {
            return Ok(false);
        }

        let Some((next_na, next_nb, next_ta, next_tb)) =
            scan_and_balance_pair(a_next_buf, m, b_next_buf, n)?
        else {
            return Ok(false);
        };
        core::mem::swap(&mut a_cur_buf, &mut a_next_buf);
        core::mem::swap(&mut b_cur_buf, &mut b_next_buf);
        na = next_na;
        nb = next_nb;
        tiny_a = next_ta;
        tiny_b = next_tb;
        if na == 0.0 || nb == 0.0 {
            out.copy_from(MatRef::from_col_major_slice(x_buf, m, n)?)?;
            return Ok(true);
        }
    }
    Ok(false)
}

#[cold]
fn singular_sylvester() -> Error {
    Error::SingularMatrix {
        detail: "discrete Sylvester operator (I - B^T kron A) is singular (resonant eigenvalues)"
            .to_owned(),
    }
}

#[cold]
fn sylvester_overflow() -> Error {
    Error::NumericalInstability {
        detail: "discrete Sylvester solve overflowed finite f64 range".to_owned(),
    }
}

/// Solve `1 x 1` Stein block `(1 - alpha * beta) * y = r` with FMA denominator, `scaled_triple_sum`
/// overflow fallback, and resonance rejection.
#[inline(always)]
fn solve_1x1_stein(alpha: f64, beta: f64, rhs: f64) -> Result<f64> {
    let d = (-alpha).mul_add(beta, 1.0);
    if !d.is_finite() {
        let e = if rhs == 0.0 {
            0
        } else {
            ilog2_floor_pos(rhs.abs())
        };
        let num = if rhs == 0.0 {
            (0.0, 0)
        } else {
            (scale_by_pow2_exp(rhs, -e), e)
        };
        let den = scaled_triple_sum([[1.0, 1.0, 1.0], [-alpha, beta, 1.0]])?;
        if den.0 == 0.0 {
            return Err(singular_sylvester());
        }
        return scaled_quotient(num, den);
    }
    let scale = 1.0 + alpha.abs() * beta.abs();
    if d == 0.0 || (scale.is_finite() && d.abs() <= f64::EPSILON * scale) {
        return Err(singular_sylvester());
    }
    let y = rhs / d;
    if !y.is_finite() {
        return Err(sylvester_overflow());
    }
    Ok(y)
}

/// Branchless partial-pivoted `2 x 2` FMA Gaussian elimination inside `with_fma`.
#[inline(always)]
fn solve_2x2_fma(
    mut m00: f64,
    mut m01: f64,
    mut m10: f64,
    mut m11: f64,
    mut r0: f64,
    mut r1: f64,
) -> Result<(f64, f64)> {
    let scale = m00
        .abs()
        .max(m01.abs())
        .max(m10.abs())
        .max(m11.abs())
        .max(1.0);
    if !scale.is_finite() {
        return Err(sylvester_overflow());
    }
    if m10.abs() > m00.abs() {
        core::mem::swap(&mut m00, &mut m10);
        core::mem::swap(&mut m01, &mut m11);
        core::mem::swap(&mut r0, &mut r1);
    }
    let tol = 2.0 * f64::EPSILON * scale;
    if m00.abs() <= tol {
        return Err(singular_sylvester());
    }
    let l10 = m10 / m00;
    let u11 = (-l10).mul_add(m01, m11);
    if !u11.is_finite() || u11.abs() <= tol {
        return Err(singular_sylvester());
    }
    let rhs1 = (-l10).mul_add(r0, r1);
    let y1 = rhs1 / u11;
    let y0 = (-m01).mul_add(y1, r0) / m00;
    if !y0.is_finite() || !y1.is_finite() {
        return Err(sylvester_overflow());
    }
    Ok((y0, y1))
}

/// Unrolled complete-pivoted `4 x 4` FMA Gaussian elimination on stack `[f64; 16]` for a `2 x 2`
/// quasi-triangular discrete Stein block `(I_4 - T_B^T kron T_A) vec(Y) = vec(R)`.
#[inline(always)]
#[allow(
    clippy::too_many_arguments,
    reason = "Inner 2x2 Stein block solver operates on stack registers inside with_fma."
)]
fn solve_2x2_stein_block(
    a00: f64,
    a01: f64,
    a10: f64,
    a11: f64,
    b00: f64,
    b01: f64,
    b10: f64,
    b11: f64,
    r00: f64,
    r10: f64,
    r01: f64,
    r11: f64,
) -> Result<[f64; 4]> {
    let mut m = [
        (-a00).mul_add(b00, 1.0),
        -a01 * b00,
        -a00 * b10,
        -a01 * b10,
        -a10 * b00,
        (-a11).mul_add(b00, 1.0),
        -a10 * b10,
        -a11 * b10,
        -a00 * b01,
        -a01 * b01,
        (-a00).mul_add(b11, 1.0),
        -a01 * b11,
        -a10 * b01,
        -a11 * b01,
        -a10 * b11,
        (-a11).mul_add(b11, 1.0),
    ];
    let mut rhs = [r00, r10, r01, r11];
    let mut col_perm = [0_usize, 1, 2, 3];

    let mut mat_scale = 1.0_f64;
    for &v in &m {
        if !v.is_finite() {
            return Err(sylvester_overflow());
        }
        mat_scale = mat_scale.max(v.abs());
    }
    let tol = 4.0 * f64::EPSILON * mat_scale;

    for k in 0..4 {
        let mut piv_r = k;
        let mut piv_c = k;
        let mut piv_abs = 0.0_f64;
        for r in k..4 {
            for c in k..4 {
                let v = m[r * 4 + c].abs();
                if v > piv_abs {
                    piv_abs = v;
                    piv_r = r;
                    piv_c = c;
                }
            }
        }
        if !piv_abs.is_finite() || piv_abs <= tol {
            return Err(singular_sylvester());
        }
        if piv_r != k {
            for c in k..4 {
                m.swap(k * 4 + c, piv_r * 4 + c);
            }
            rhs.swap(k, piv_r);
        }
        if piv_c != k {
            for r in 0..4 {
                m.swap(r * 4 + k, r * 4 + piv_c);
            }
            col_perm.swap(k, piv_c);
        }
        let diag = m[k * 4 + k];
        for r in (k + 1)..4 {
            let l = m[r * 4 + k] / diag;
            for c in (k + 1)..4 {
                m[r * 4 + c] = (-l).mul_add(m[k * 4 + c], m[r * 4 + c]);
            }
            rhs[r] = (-l).mul_add(rhs[k], rhs[r]);
        }
    }

    let mut sol_p = [0.0_f64; 4];
    for k in (0..4).rev() {
        let mut acc = rhs[k];
        for c in (k + 1)..4 {
            acc = (-m[k * 4 + c]).mul_add(sol_p[c], acc);
        }
        let val = acc / m[k * 4 + k];
        if !val.is_finite() {
            return Err(sylvester_overflow());
        }
        sol_p[k] = val;
    }

    let mut sol = [0.0_f64; 4];
    for k in 0..4 {
        sol[col_perm[k]] = sol_p[k];
    }
    Ok(sol)
}

#[inline(always)]
fn axpy_col_2(dst: &mut [f64], s0: f64, a0: &[f64], s1: f64, a1: &[f64]) {
    let (cd, rd) = dst.as_chunks_mut::<4>();
    let (c0, r0) = a0.as_chunks::<4>();
    let (c1, r1) = a1.as_chunks::<4>();
    for ((yv, v0), v1) in cd.iter_mut().zip(c0).zip(c1) {
        for lane in 0..4 {
            yv[lane] = s1.mul_add(v1[lane], s0.mul_add(v0[lane], yv[lane]));
        }
    }
    for ((yv, &v0), &v1) in rd.iter_mut().zip(r0).zip(r1) {
        *yv = s1.mul_add(v1, s0.mul_add(v0, *yv));
    }
}

#[inline(always)]
fn axpy_col_1(dst: &mut [f64], s0: f64, a0: &[f64]) {
    let (cd, rd) = dst.as_chunks_mut::<4>();
    let (c0, r0) = a0.as_chunks::<4>();
    for (yv, v0) in cd.iter_mut().zip(c0) {
        for lane in 0..4 {
            yv[lane] = s0.mul_add(v0[lane], yv[lane]);
        }
    }
    for (yv, &v0) in rd.iter_mut().zip(r0) {
        *yv = s0.mul_add(v0, *yv);
    }
}

/// Zero-allocation hoisted `with_fma` quasi-upper-triangular discrete Stein solver:
/// solves $Y - T_A Y T_B = \tilde{C}$ in place (`y` starts as column-major $\tilde{C}$ of shape
/// `m x n` and is overwritten with $Y$), using column-major `w` (`m * n` workspace slice caching
/// $W = T_A Y$).
#[inline(always)]
fn solve_quasi_upper_stein_inner(
    t_a: &[f64],
    m: usize,
    t_b: &[f64],
    n: usize,
    y: &mut [f64],
    w: &mut [f64],
) -> Result<()> {
    // Sweep column blocks J = 0..N-1 left-to-right (d_J in {1, 2}).
    let mut j0 = 0_usize;
    while j0 < n {
        let dj = if j0 + 1 < n && t_b[j0 * n + (j0 + 1)] != 0.0 {
            2
        } else {
            1
        };

        // Initialize cached W[:, j0..j0+dj] = 0 and form R[:, J] = C[:, J] + W[:, 0..j0] * T_B[0..j0, J].
        w[j0 * m..(j0 + dj) * m].fill(0.0);
        if j0 > 0 {
            if dj == 1 {
                let tb0 = &t_b[j0 * n..j0 * n + j0];
                let r_col = &mut y[j0 * m..(j0 + 1) * m];
                for (q, &coeff) in tb0.iter().enumerate() {
                    if coeff != 0.0 {
                        axpy_col_1(r_col, coeff, &w[q * m..(q + 1) * m]);
                    }
                }
            } else {
                let tb0 = &t_b[j0 * n..j0 * n + j0];
                let tb1 = &t_b[(j0 + 1) * n..(j0 + 1) * n + j0];
                let (r_col0, r_col1) = y[j0 * m..(j0 + 2) * m].split_at_mut(m);
                for q in 0..j0 {
                    let w_col = &w[q * m..(q + 1) * m];
                    let c0 = tb0[q];
                    let c1 = tb1[q];
                    if c0 != 0.0 {
                        axpy_col_1(r_col0, c0, w_col);
                    }
                    if c1 != 0.0 {
                        axpy_col_1(r_col1, c1, w_col);
                    }
                }
            }
        }

        // Sweep row blocks I = M-1..0 bottom-to-top (d_I in {1, 2}).
        let mut i_end = m;
        while i_end > 0 {
            let di = if i_end >= 2 && t_a[(i_end - 2) * m + (i_end - 1)] != 0.0 {
                2
            } else {
                1
            };
            let i0 = i_end - di;

            match (di, dj) {
                (1, 1) => {
                    let a00 = t_a[i0 * m + i0];
                    let b00 = t_b[j0 * n + j0];
                    let y00 = solve_1x1_stein(a00, b00, y[j0 * m + i0])?;
                    y[j0 * m + i0] = y00;
                    w[j0 * m + i0] = a00.mul_add(y00, w[j0 * m + i0]);
                    if i0 > 0 {
                        let s00 = y00 * b00;
                        let ta0 = &t_a[i0 * m..i0 * m + i0];
                        if s00 != 0.0 {
                            axpy_col_1(&mut y[j0 * m..j0 * m + i0], s00, ta0);
                        }
                        if y00 != 0.0 {
                            axpy_col_1(&mut w[j0 * m..j0 * m + i0], y00, ta0);
                        }
                    }
                }
                (2, 1) => {
                    let a00 = t_a[i0 * m + i0];
                    let a10 = t_a[i0 * m + i0 + 1];
                    let a01 = t_a[(i0 + 1) * m + i0];
                    let a11 = t_a[(i0 + 1) * m + i0 + 1];
                    let b00 = t_b[j0 * n + j0];
                    let (y00, y10) = solve_2x2_fma(
                        (-b00).mul_add(a00, 1.0),
                        -b00 * a01,
                        -b00 * a10,
                        (-b00).mul_add(a11, 1.0),
                        y[j0 * m + i0],
                        y[j0 * m + i0 + 1],
                    )?;
                    y[j0 * m + i0] = y00;
                    y[j0 * m + i0 + 1] = y10;
                    w[j0 * m + i0] = a01.mul_add(y10, a00.mul_add(y00, w[j0 * m + i0]));
                    w[j0 * m + i0 + 1] = a11.mul_add(y10, a10.mul_add(y00, w[j0 * m + i0 + 1]));
                    if i0 > 0 {
                        let s00 = y00 * b00;
                        let s10 = y10 * b00;
                        let ta0 = &t_a[i0 * m..i0 * m + i0];
                        let ta1 = &t_a[(i0 + 1) * m..(i0 + 1) * m + i0];
                        axpy_col_2(&mut y[j0 * m..j0 * m + i0], s00, ta0, s10, ta1);
                        axpy_col_2(&mut w[j0 * m..j0 * m + i0], y00, ta0, y10, ta1);
                    }
                }
                (1, 2) => {
                    let a00 = t_a[i0 * m + i0];
                    let b00 = t_b[j0 * n + j0];
                    let b10 = t_b[j0 * n + j0 + 1];
                    let b01 = t_b[(j0 + 1) * n + j0];
                    let b11 = t_b[(j0 + 1) * n + j0 + 1];
                    let (y00, y01) = solve_2x2_fma(
                        (-a00).mul_add(b00, 1.0),
                        -a00 * b10,
                        -a00 * b01,
                        (-a00).mul_add(b11, 1.0),
                        y[j0 * m + i0],
                        y[(j0 + 1) * m + i0],
                    )?;
                    y[j0 * m + i0] = y00;
                    y[(j0 + 1) * m + i0] = y01;
                    w[j0 * m + i0] = a00.mul_add(y00, w[j0 * m + i0]);
                    w[(j0 + 1) * m + i0] = a00.mul_add(y01, w[(j0 + 1) * m + i0]);
                    if i0 > 0 {
                        let s00 = y00.mul_add(b00, y01 * b10);
                        let s01 = y00.mul_add(b01, y01 * b11);
                        let ta0 = &t_a[i0 * m..i0 * m + i0];
                        axpy_col_1(&mut y[j0 * m..j0 * m + i0], s00, ta0);
                        axpy_col_1(&mut y[(j0 + 1) * m..(j0 + 1) * m + i0], s01, ta0);
                        axpy_col_1(&mut w[j0 * m..j0 * m + i0], y00, ta0);
                        axpy_col_1(&mut w[(j0 + 1) * m..(j0 + 1) * m + i0], y01, ta0);
                    }
                }
                _ => {
                    let a00 = t_a[i0 * m + i0];
                    let a10 = t_a[i0 * m + i0 + 1];
                    let a01 = t_a[(i0 + 1) * m + i0];
                    let a11 = t_a[(i0 + 1) * m + i0 + 1];
                    let b00 = t_b[j0 * n + j0];
                    let b10 = t_b[j0 * n + j0 + 1];
                    let b01 = t_b[(j0 + 1) * n + j0];
                    let b11 = t_b[(j0 + 1) * n + j0 + 1];
                    let sol = solve_2x2_stein_block(
                        a00,
                        a01,
                        a10,
                        a11,
                        b00,
                        b01,
                        b10,
                        b11,
                        y[j0 * m + i0],
                        y[j0 * m + i0 + 1],
                        y[(j0 + 1) * m + i0],
                        y[(j0 + 1) * m + i0 + 1],
                    )?;
                    let (y00, y10, y01, y11) = (sol[0], sol[1], sol[2], sol[3]);
                    y[j0 * m + i0] = y00;
                    y[j0 * m + i0 + 1] = y10;
                    y[(j0 + 1) * m + i0] = y01;
                    y[(j0 + 1) * m + i0 + 1] = y11;

                    w[j0 * m + i0] = a01.mul_add(y10, a00.mul_add(y00, w[j0 * m + i0]));
                    w[j0 * m + i0 + 1] = a11.mul_add(y10, a10.mul_add(y00, w[j0 * m + i0 + 1]));
                    w[(j0 + 1) * m + i0] = a01.mul_add(y11, a00.mul_add(y01, w[(j0 + 1) * m + i0]));
                    w[(j0 + 1) * m + i0 + 1] =
                        a11.mul_add(y11, a10.mul_add(y01, w[(j0 + 1) * m + i0 + 1]));

                    if i0 > 0 {
                        let s00 = y00.mul_add(b00, y01 * b10);
                        let s01 = y00.mul_add(b01, y01 * b11);
                        let s10 = y10.mul_add(b00, y11 * b10);
                        let s11 = y10.mul_add(b01, y11 * b11);
                        let ta0 = &t_a[i0 * m..i0 * m + i0];
                        let ta1 = &t_a[(i0 + 1) * m..(i0 + 1) * m + i0];
                        axpy_col_2(&mut y[j0 * m..j0 * m + i0], s00, ta0, s10, ta1);
                        axpy_col_2(&mut y[(j0 + 1) * m..(j0 + 1) * m + i0], s01, ta0, s11, ta1);
                        axpy_col_2(&mut w[j0 * m..j0 * m + i0], y00, ta0, y10, ta1);
                        axpy_col_2(&mut w[(j0 + 1) * m..(j0 + 1) * m + i0], y01, ta0, y11, ta1);
                    }
                }
            }
            i_end = i0;
        }
        j0 += dj;
    }
    Ok(())
}

/// Direct $O(mn(m + n))$ solver when `a` and `b` are already quasi-upper- or quasi-lower-triangular.
fn solve_quasi_triangular_direct(
    a: MatRef<'_, f64>,
    b: MatRef<'_, f64>,
    c: MatRef<'_, f64>,
    a_lower: bool,
    b_lower: bool,
    mut out: MatMut<'_, f64>,
    ws: &mut Workspace,
) -> Result<()> {
    let m = a.nrows();
    let n = b.nrows();
    let overflow = || Error::AllocationFailed {
        bytes: usize::MAX,
        align: 64,
    };
    let mm = m.checked_mul(m).ok_or_else(overflow)?;
    let nn = n.checked_mul(n).ok_or_else(overflow)?;
    let mn = m.checked_mul(n).ok_or_else(overflow)?;
    let bytes = Workspace::bytes_for::<f64>(mm)?
        .checked_add(Workspace::bytes_for::<f64>(nn)?)
        .and_then(|v| v.checked_add(Workspace::bytes_for::<f64>(mn).ok()?.checked_mul(2)?))
        .ok_or_else(overflow)?;

    let frame = ws.try_scope(bytes)?;
    let (ta_buf, frame) = frame.try_alloc::<f64>(mm)?;
    let (tb_buf, frame) = frame.try_alloc::<f64>(nn)?;
    let (y_buf, frame) = frame.try_alloc::<f64>(mn)?;
    let (w_buf, _) = frame.try_alloc::<f64>(mn)?;

    for j in 0..m {
        let src_j = if a_lower { m - 1 - j } else { j };
        for i in 0..m {
            let src_i = if a_lower { m - 1 - i } else { i };
            ta_buf[j * m + i] = a[(src_i, src_j)];
        }
    }
    for j in 0..n {
        let src_j = if b_lower { n - 1 - j } else { j };
        for i in 0..n {
            let src_i = if b_lower { n - 1 - i } else { i };
            tb_buf[j * n + i] = b[(src_i, src_j)];
        }
    }
    for j in 0..n {
        let src_j = if b_lower { n - 1 - j } else { j };
        for i in 0..m {
            let src_i = if a_lower { m - 1 - i } else { i };
            y_buf[j * m + i] = c[(src_i, src_j)];
        }
    }

    with_fma(
        #[inline(always)]
        || solve_quasi_upper_stein_inner(ta_buf, m, tb_buf, n, y_buf, w_buf),
    )?;

    for j in 0..n {
        let dst_j = if b_lower { n - 1 - j } else { j };
        for i in 0..m {
            let dst_i = if a_lower { m - 1 - i } else { i };
            out[(dst_i, dst_j)] = y_buf[j * m + i];
        }
    }
    Ok(())
}

/// General Real-Schur Bartels–Stewart discrete Stein solver ($X - A X B = C$) for arbitrary
/// dimensions `(m, n)` (including non-contractive invertible systems with $\rho(A)\rho(B) \ge 1$).
fn solve_bartels_stewart(
    a: MatRef<'_, f64>,
    b: MatRef<'_, f64>,
    c: MatRef<'_, f64>,
    mut out: MatMut<'_, f64>,
    par: Par,
    ws: &mut Workspace,
) -> Result<()> {
    let m = a.nrows();
    let n = b.nrows();

    let mut t_a = Mat::<f64>::default();
    let mut z_a = Mat::<f64>::default();
    let mut eigs_a: Vec<Complex64> = Vec::new();
    let mut bal_a = Balance::new();
    factor_schur_with_workspace(a, &mut t_a, &mut z_a, &mut eigs_a, &mut bal_a, par, ws)?;

    let mut t_b = Mat::<f64>::default();
    let mut z_b = Mat::<f64>::default();
    let mut eigs_b: Vec<Complex64> = Vec::new();
    let mut bal_b = Balance::new();
    factor_schur_with_workspace(b, &mut t_b, &mut z_b, &mut eigs_b, &mut bal_b, par, ws)?;

    let ta_slice = t_a
        .try_as_col_major_slice_mut()
        .ok_or_else(|| Error::InvalidInput {
            detail: "internal Schur factor T_A is not column-major".to_owned(),
        })?;
    let tb_slice = t_b
        .try_as_col_major_slice_mut()
        .ok_or_else(|| Error::InvalidInput {
            detail: "internal Schur factor T_B is not column-major".to_owned(),
        })?;
    let _ = scan_and_balance_pair(ta_slice, m, tb_slice, n)?;

    let overflow = || Error::AllocationFailed {
        bytes: usize::MAX,
        align: 64,
    };
    let mn = m.checked_mul(n).ok_or_else(overflow)?;
    let gemm_bytes = gemm_workspace_bytes(m, n, m, par)?.max(gemm_workspace_bytes(m, n, n, par)?);
    let total_bytes = Workspace::bytes_for::<f64>(mn)?
        .checked_mul(2)
        .and_then(|v| v.checked_add(gemm_bytes))
        .ok_or_else(overflow)?;

    let frame = ws.try_scope(total_bytes)?;
    let (y_buf, frame) = frame.try_alloc::<f64>(mn)?;
    let (w_buf, mut gemm_frame) = frame.try_alloc::<f64>(mn)?;

    // 1. C_tilde = Z_A^T * C * Z_B (using `w_buf` as intermediate `Z_A^T * C`).
    gemm_into_with_frame(
        0.0,
        MatMut::from_col_major_slice_mut(w_buf, m, n)?,
        1.0,
        z_a.as_ref().transpose(),
        c,
        par,
        gemm_frame.reborrow(),
    )?;
    gemm_into_with_frame(
        0.0,
        MatMut::from_col_major_slice_mut(y_buf, m, n)?,
        1.0,
        MatRef::from_col_major_slice(w_buf, m, n)?,
        z_b.as_ref(),
        par,
        gemm_frame.reborrow(),
    )?;

    // 2. Solve Y - T_A Y T_B = C_tilde in place inside hoisted `with_fma`.
    with_fma(
        #[inline(always)]
        || solve_quasi_upper_stein_inner(ta_slice, m, tb_slice, n, y_buf, w_buf),
    )?;

    // 3. Back-transform X = Z_A * Y * Z_B^T (staging in `w_buf`, writing final result into `out`).
    gemm_into_with_frame(
        0.0,
        MatMut::from_col_major_slice_mut(w_buf, m, n)?,
        1.0,
        z_a.as_ref(),
        MatRef::from_col_major_slice(y_buf, m, n)?,
        par,
        gemm_frame.reborrow(),
    )?;
    gemm_into_with_frame(
        0.0,
        MatMut::from_col_major_slice_mut(y_buf, m, n)?,
        1.0,
        MatRef::from_col_major_slice(w_buf, m, n)?,
        z_b.as_ref().transpose(),
        par,
        gemm_frame.reborrow(),
    )?;
    if !y_buf.iter().all(|v| v.is_finite()) {
        return Err(sylvester_overflow());
    }
    out.copy_from(MatRef::from_col_major_slice(y_buf, m, n)?)?;
    Ok(())
}

/// Workspace-backed discrete-time Sylvester solver ($X - A X B = C$) writing into `out`.
///
/// Performs strictly `0` heap allocations after [`Workspace`] warm-up on diagonal,
/// quasi-triangular, and contractive Smith-doubling systems.
pub(crate) fn solve_discrete_sylvester_into<'exec>(
    a: MatRef<'_, f64>,
    b: MatRef<'_, f64>,
    c: MatRef<'_, f64>,
    mut out: MatMut<'_, f64>,
    par: impl Into<Execution<'exec>>,
    ws: &mut Workspace,
) -> Result<()> {
    let m = validate_non_empty_square_mat("solve_discrete_sylvester A", a)?;
    let n = validate_non_empty_square_mat("solve_discrete_sylvester B", b)?;
    if c.nrows() != m {
        return Err(Error::DimensionMismatch {
            context: "solve_discrete_sylvester C rows".to_owned(),
            expected: m,
            actual: c.nrows(),
        });
    }
    if c.ncols() != n {
        return Err(Error::DimensionMismatch {
            context: "solve_discrete_sylvester C cols".to_owned(),
            expected: n,
            actual: c.ncols(),
        });
    }
    if out.nrows() != m {
        return Err(Error::DimensionMismatch {
            context: "solve_discrete_sylvester out rows".to_owned(),
            expected: m,
            actual: out.nrows(),
        });
    }
    if out.ncols() != n {
        return Err(Error::DimensionMismatch {
            context: "solve_discrete_sylvester out cols".to_owned(),
            expected: n,
            actual: out.ncols(),
        });
    }
    validate_finite_mat_named("a", a)?;
    validate_finite_mat_named("b", b)?;
    validate_finite_mat_named("c", c)?;

    // 1. Diagonal O(mn) exact FMA fast path.
    if diagonal(a) && diagonal(b) {
        return diagonal_sylvester(a, b, c, out);
    }

    // 2. Quasi-triangular O(mn(m+n)) direct Stein fast path (0 Schur, 0 GEMMs).
    let a_upper = is_quasi_upper_triangular(a);
    let a_lower = !a_upper && is_quasi_lower_triangular(a);
    let b_upper = is_quasi_upper_triangular(b);
    let b_lower = !b_upper && is_quasi_lower_triangular(b);
    if (a_upper || a_lower) && (b_upper || b_lower) {
        return solve_quasi_triangular_direct(a, b, c, a_lower, b_lower, out, ws);
    }

    // 3. Single-Workspace Smith doubling + Neumann-tail early stop, with general Bartels–Stewart
    //    fallback for non-contractive or slowly contracting invertible systems of any size.
    par.into().run(|par| {
        if try_smith_doubling(a, b, c, out.reborrow_mut(), par, ws)? {
            return Ok(());
        }
        solve_bartels_stewart(a, b, c, out, par, ws)
    })
}

/// Solve the discrete-time Sylvester equation $X - A X B = C$.
///
/// - For diagonal inputs, evaluates each denominator with a fused multiply-add in $O(mn)$ time.
/// - For quasi-upper- or quasi-lower-triangular inputs, solves directly via blocked discrete Stein
///   back-substitution in $O(mn(m + n))$ time.
/// - For general contractive systems ($\rho(A) \rho(B) < 1$), runs single-workspace power-of-two
///   balanced Smith quadratic doubling with Neumann-tail early termination.
/// - For general non-contractive or slowly contracting invertible systems of arbitrary size
///   $(m, n)$, solves via Real Schur Bartels–Stewart reduction ($Y - T_A Y T_B = Z_A^\top C Z_B$).
///
/// # Errors
///
/// Returns [`Error::InvalidInput`] for empty inputs, [`Error::DimensionMismatch`] for
/// incompatible shapes, [`Error::NonFiniteInput`] for non-finite entries,
/// [`Error::SingularMatrix`] if $I_{mn} - B^\top \otimes A$ is singular (resonant eigenvalues
/// $\lambda_A \lambda_B = 1$), [`Error::NumericalInstability`] for an unrepresentable or
/// overflowing solution, or [`Error::AllocationFailed`] on allocation failure.
pub fn solve_discrete_sylvester(
    a: MatRef<'_, f64>,
    b: MatRef<'_, f64>,
    c: MatRef<'_, f64>,
) -> Result<Mat<f64>> {
    let m = validate_non_empty_square_mat("solve_discrete_sylvester A", a)?;
    let n = validate_non_empty_square_mat("solve_discrete_sylvester B", b)?;
    if c.nrows() != m {
        return Err(Error::DimensionMismatch {
            context: "solve_discrete_sylvester C rows".to_owned(),
            expected: m,
            actual: c.nrows(),
        });
    }
    if c.ncols() != n {
        return Err(Error::DimensionMismatch {
            context: "solve_discrete_sylvester C cols".to_owned(),
            expected: n,
            actual: c.ncols(),
        });
    }
    let mut out = Mat::<f64>::try_zeros(m, n)?;
    let dim_max = m.max(n);
    let par = auto_gemm_par(dim_max, dim_max, dim_max);
    let mut ws = Workspace::new();
    solve_discrete_sylvester_into(a, b, c, out.as_mut(), par, &mut ws)?;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use linearspan_blas::gemm;
    use linearspan_core::{Error, Mat, Par, Workspace, frobenius_norm};

    use super::{solve_discrete_sylvester, solve_discrete_sylvester_into};

    #[test]
    fn non_contractive_bartels_stewart_solves_n_25_32_64_and_complex_blocks() {
        let orders: &[usize] = if cfg!(miri) { &[6, 9] } else { &[25, 32, 64] };
        for &n in orders {
            // Non-contractive dense matrices with complex conjugate eigenvalue pairs and spectral
            // radius > 1 (rho(A) * rho(B) > 1), far above the deleted 512 Kronecker limit.
            let a = Mat::from_fn(n, n, |i, j| {
                if i == j {
                    1.35 + 0.02 * ((i % 7) as f64)
                } else if i + 1 == j && i % 2 == 0 {
                    0.85
                } else if j + 1 == i && j % 2 == 0 {
                    -0.85
                } else {
                    (((i * 11 + j * 17 + 3) % 29) as f64 - 14.0) * 0.008
                }
            });
            let b = Mat::from_fn(n, n, |i, j| {
                if i == j {
                    1.25 - 0.015 * ((i % 5) as f64)
                } else if i + 1 == j && i % 2 == 1 {
                    0.65
                } else if j + 1 == i && j % 2 == 1 {
                    -0.65
                } else {
                    (((i * 13 + j * 7 + 5) % 23) as f64 - 11.0) * 0.007
                }
            });
            let c = Mat::from_fn(n, n, |i, j| {
                (((i * 19 + j * 5 + 1) % 31) as f64 - 15.0) * 0.25
            });

            let x = solve_discrete_sylvester(a.as_ref(), b.as_ref(), c.as_ref()).unwrap();
            let ax = gemm(a.as_ref(), x.as_ref(), Par::Seq).unwrap();
            let axb = gemm(ax.as_ref(), b.as_ref(), Par::Seq).unwrap();
            let res = Mat::from_fn(n, n, |i, j| x[(i, j)] - axb[(i, j)] - c[(i, j)]);
            let rel = frobenius_norm(res.as_ref()).unwrap()
                / (frobenius_norm(x.as_ref()).unwrap() + frobenius_norm(c.as_ref()).unwrap());
            assert!(rel <= 1e-12, "non-contractive N={n}: rel={rel:e}");
        }
    }

    #[test]
    fn quasi_triangular_fast_path_and_zero_growth_into_preserve_resonance_and_accuracy() {
        // Quasi-upper A (2x2 real-Schur rotation block + 1x1) and quasi-lower B.
        let a = Mat::from_row_major_slice(
            &[
                0.8, 0.6, 0.2, //
                -0.6, 0.8, -0.3, //
                0.0, 0.0, 1.4,
            ],
            3,
            3,
        )
        .unwrap();
        let b = Mat::from_row_major_slice(
            &[
                1.5, 0.0, 0.0, //
                0.3, 0.5, 0.4, //
                -0.2, -0.4, 0.5,
            ],
            3,
            3,
        )
        .unwrap();
        let c = Mat::from_fn(3, 3, |i, j| ((i * 5 + j * 3 + 1) as f64) * 0.5);
        let mut out = Mat::zeros(3, 3);
        let mut ws = Workspace::new();
        solve_discrete_sylvester_into(
            a.as_ref(),
            b.as_ref(),
            c.as_ref(),
            out.as_mut(),
            Par::Seq,
            &mut ws,
        )
        .unwrap();
        let cap = ws.capacity_bytes();
        for _ in 0..4 {
            solve_discrete_sylvester_into(
                a.as_ref(),
                b.as_ref(),
                c.as_ref(),
                out.as_mut(),
                Par::Seq,
                &mut ws,
            )
            .unwrap();
        }
        assert_eq!(ws.capacity_bytes(), cap);
        let ax = gemm(a.as_ref(), out.as_ref(), Par::Seq).unwrap();
        let axb = gemm(ax.as_ref(), b.as_ref(), Par::Seq).unwrap();
        let res = Mat::from_fn(3, 3, |i, j| out[(i, j)] - axb[(i, j)] - c[(i, j)]);
        assert!(frobenius_norm(res.as_ref()).unwrap() <= 1e-13);

        // Complex-conjugate resonance: eigenvalues (0.8 +- 0.6i) and (0.8 -+ 0.6i) satisfy |lambda|=1.
        let rot = Mat::from_row_major_slice(&[0.8, 0.6, -0.6, 0.8], 2, 2).unwrap();
        let c2 = Mat::from_row_major_slice(&[1.0, 2.0, 3.0, 4.0], 2, 2).unwrap();
        assert!(matches!(
            solve_discrete_sylvester(rot.as_ref(), rot.as_ref(), c2.as_ref()),
            Err(Error::SingularMatrix { .. })
        ));
    }

    #[test]
    fn contractive_smith_into_is_zero_workspace_growth_and_deterministic() {
        let n = if cfg!(miri) { 8 } else { 33 };
        let a = Mat::from_fn(n, n, |i, j| {
            if i == j {
                0.35
            } else {
                (((i * 7 + j * 13 + 2) % 19) as f64 - 9.0) * 0.005
            }
        });
        let b = Mat::from_fn(n, n, |i, j| {
            if i == j {
                0.4
            } else {
                (((i * 5 + j * 11 + 3) % 17) as f64 - 8.0) * 0.005
            }
        });
        let c = Mat::from_fn(n, n, |i, j| (((i + 2 * j + 1) % 23) as f64 - 11.0) * 0.1);
        let mut out_seq = Mat::zeros(n, n);
        let mut out_par = Mat::zeros(n, n);
        let mut ws = Workspace::new();
        solve_discrete_sylvester_into(
            a.as_ref(),
            b.as_ref(),
            c.as_ref(),
            out_seq.as_mut(),
            Par::Seq,
            &mut ws,
        )
        .unwrap();
        let cap = ws.capacity_bytes();
        for _ in 0..4 {
            solve_discrete_sylvester_into(
                a.as_ref(),
                b.as_ref(),
                c.as_ref(),
                out_seq.as_mut(),
                Par::Seq,
                &mut ws,
            )
            .unwrap();
        }
        assert_eq!(ws.capacity_bytes(), cap);

        solve_discrete_sylvester_into(
            a.as_ref(),
            b.as_ref(),
            c.as_ref(),
            out_par.as_mut(),
            Par::Threads(4),
            &mut ws,
        )
        .unwrap();
        for j in 0..n {
            for i in 0..n {
                assert_eq!(out_seq[(i, j)].to_bits(), out_par[(i, j)].to_bits());
            }
        }
        let ax = gemm(a.as_ref(), out_seq.as_ref(), Par::Seq).unwrap();
        let axb = gemm(ax.as_ref(), b.as_ref(), Par::Seq).unwrap();
        let res = Mat::from_fn(n, n, |i, j| out_seq[(i, j)] - axb[(i, j)] - c[(i, j)]);
        let rel = frobenius_norm(res.as_ref()).unwrap() / frobenius_norm(out_seq.as_ref()).unwrap();
        assert!(rel <= 1e-13, "contractive N={n}: rel={rel:e}");
    }
}
