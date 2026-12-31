//! In-place rank-1 Cholesky updates ($L' L'^\top = L L^\top + \alpha x x^\top$) and fail-closed
//! backward-Givens downdates ($L' L'^\top = L L^\top - \alpha x x^\top$).
//!
//! Both operations read and update strictly the lower triangle ($i \ge j$), leaving the strict
//! upper triangle ($i < j$) completely unread and untouched, preserve $L'_{jj} > 0$, guarantee
//! `0`-ULP bitwise parity across `ColMajor`, `RowMajor`, and general strided views, and leave `l`
//! completely unmodified (`0` mutated bytes) on any error.

use linearspan_blas::blas1::with_fma;
use linearspan_blas::givens::{apply_givens_pair, givens_rotation};
use linearspan_core::{
    Error, ExactAccumulator, MatMut, MatRef, Result, Workspace, two_sqr, two_sqr_fma, two_sum,
    validate_finite_slice_named,
};

use super::{check_dim_eq, validate_triangle};
use crate::{
    centered_spectrum_shift, ilog2_floor_pos, pow2_f64, scale_by_pow2_exp,
    validate_non_empty_square_mat,
};

/// Return the 64-byte aligned [`Workspace`] byte capacity required by
/// [`cholesky_rank1_update_in_place`], [`cholesky_rank1_downdate_in_place`],
/// [`Cholesky::rank1_update_in_place`](super::Cholesky::rank1_update_in_place), and
/// [`Cholesky::rank1_downdate_in_place`](super::Cholesky::rank1_downdate_in_place) for an
/// `n x n` lower-triangular Cholesky factor.
///
/// Returns `Ok(0)` when `n == 0`.
///
/// # Errors
///
/// Returns [`Error::AllocationFailed`] if `n` exceeds addressable workspace capacity.
#[inline]
pub fn cholesky_rank1_workspace_bytes(n: usize) -> Result<usize> {
    if n == 0 {
        return Ok(0);
    }
    Workspace::bytes_for::<f64>(n)?
        .checked_mul(4)
        .ok_or(Error::AllocationFailed {
            bytes: usize::MAX,
            align: 64,
        })
}

/// Apply an in-place rank-1 Cholesky update $L' L'^\top = L L^\top + \alpha x x^\top$
/// ($\alpha \ge 0$) to an `n x n` lower-triangular Cholesky factor `l` with positive diagonal
/// entries, performing strictly `0` heap allocations when `ws` holds at least
/// [`cholesky_rank1_workspace_bytes`]`(n)` bytes (or after warm-up).
///
/// Reads and updates strictly the lower triangle ($i \ge j$) of `l`, leaving the strict upper
/// triangle ($i < j$) completely unread and untouched, and preserves the positive-diagonal
/// invariant $L'_{ii} > 0$ for all $0 \le i < n$.
///
/// # Errors
///
/// Returns:
/// - [`Error::InvalidInput`] if `l` is empty (`0 x 0`), `l`'s logical element count overflows
///   `usize`, or `alpha < 0.0`,
/// - [`Error::DimensionMismatch`] if `l` is not square or `x.len() != l.nrows()`,
/// - [`Error::NonFiniteInput`] if `alpha`, any lower-triangle entry of `l` ($i \ge j$), or any
///   entry of `x` is `NaN` or infinite,
/// - [`Error::NotPositiveDefinite`] if any input diagonal entry satisfies `l[(j, j)] <= 0.0`,
/// - [`Error::NumericalInstability`] if an updated factor entry overflows finite `f64`,
/// - [`Error::AllocationFailed`] if workspace growth fails.
///
/// Every error leaves `l` completely unmodified (`0` mutated bytes).
pub fn cholesky_rank1_update_in_place(
    mut l: MatMut<'_, f64>,
    x: &[f64],
    alpha: f64,
    ws: &mut Workspace,
) -> Result<()> {
    let n = validate_rank1_inputs("cholesky_rank1_update_in_place", l.as_ref(), x, alpha)?;
    let frame = ws.try_scope(cholesky_rank1_workspace_bytes(n)?)?;
    if alpha == 0.0 || x.iter().all(|&xi| xi == 0.0) {
        return Ok(());
    }

    let (sqrt_alpha_tilde, h_alpha) = split_sqrt_alpha(alpha);
    let (mut min_exp, mut max_exp) = scan_lower_exponents(l.as_ref());
    for &xi in x {
        if xi != 0.0 {
            let ex_x = ilog2_floor_pos(xi);
            let prod = sqrt_alpha_tilde * scale_by_pow2_exp(xi.abs(), -ex_x);
            let ex_v = i64::from(h_alpha) + i64::from(ex_x) + i64::from(prod >= 2.0);
            if ex_v > 1023 {
                return Err(instability(
                    "rank-1 Cholesky update overflows finite f64 range",
                ));
            }
            if ex_v >= -1074 {
                min_exp = min_exp.min(ex_v as i32);
                max_exp = max_exp.max(ex_v as i32);
            }
        }
    }

    let s_shift = centered_spectrum_shift(min_exp, max_exp);
    let scale = Rank1Scale::new(alpha, sqrt_alpha_tilde, h_alpha, s_shift);
    let (v, frame) = frame.try_alloc::<f64>(n)?;
    scale.fill_vector(v, x);

    if s_shift != 0 || max_exp > 400 {
        let (v_dry, _) = frame.try_alloc::<f64>(n)?;
        return update_cold(l, v, v_dry, s_shift);
    }

    let (c_arr, s_arr): (&mut [f64], &mut [f64]) = if !l.is_col_major() && l.is_row_major() {
        let (c_arr, frame) = frame.try_alloc::<f64>(n)?;
        let (s_arr, _) = frame.try_alloc::<f64>(n)?;
        (c_arr, s_arr)
    } else {
        (&mut [], &mut [])
    };
    with_fma(
        #[inline(always)]
        || {
            if l.is_col_major() {
                for j in 0..n {
                    if v[j] != 0.0
                        && let Some(col) = l.col_slice_mut(j, j, n - j)
                    {
                        let (c, s, r) = givens_rotation(col[0], v[j]);
                        col[0] = r;
                        if s != 0.0 {
                            col[1..]
                                .iter_mut()
                                .zip(&mut v[j + 1..n])
                                .for_each(|(a, b)| (*a, *b) = apply_givens_pair(c, s, *a, *b));
                        }
                    }
                }
            } else if l.is_row_major() {
                for i in 0..n {
                    if let Some(row) = l.row_slice_mut(i, 0, i + 1) {
                        let mut vi = v[i];
                        for j in 0..i {
                            if s_arr[j] != 0.0 {
                                (row[j], vi) = apply_givens_pair(c_arr[j], s_arr[j], row[j], vi);
                            }
                        }
                        let (ci, si, r) = if vi == 0.0 {
                            (1.0, 0.0, row[i])
                        } else {
                            givens_rotation(row[i], vi)
                        };
                        (c_arr[i], s_arr[i], row[i]) = (ci, si, r);
                    }
                }
            } else {
                for j in 0..n {
                    if v[j] != 0.0 {
                        let (c, s, r) = givens_rotation(l[(j, j)], v[j]);
                        l[(j, j)] = r;
                        if s != 0.0 {
                            for (i, vi) in v.iter_mut().enumerate().skip(j + 1) {
                                (l[(i, j)], *vi) = apply_givens_pair(c, s, l[(i, j)], *vi);
                            }
                        }
                    }
                }
            }
        },
    );
    Ok(())
}

/// Apply an in-place fail-closed rank-1 Cholesky downdate
/// $L' L'^\top = L L^\top - \alpha x x^\top$ ($\alpha \ge 0$) to an `n x n` lower-triangular
/// Cholesky factor `l` with positive diagonal entries, performing strictly `0` heap allocations
/// when `ws` holds at least [`cholesky_rank1_workspace_bytes`]`(n)` bytes (or after warm-up).
///
/// Reads and updates strictly the lower triangle ($i \ge j$) of `l`, leaving the strict upper
/// triangle ($i < j$) completely unread and untouched. Certifies positive definiteness of
/// $L L^\top - \alpha x x^\top$ in a zero-mutation forward phase before applying backward Givens
/// rotations, guaranteeing that `l` is 100% untouched whenever the downdated matrix ceases to be
/// positive definite.
///
/// # Errors
///
/// Returns:
/// - [`Error::InvalidInput`] if `l` is empty (`0 x 0`), `l`'s logical element count overflows
///   `usize`, or `alpha < 0.0`,
/// - [`Error::DimensionMismatch`] if `l` is not square or `x.len() != l.nrows()`,
/// - [`Error::NonFiniteInput`] if `alpha`, any lower-triangle entry of `l` ($i \ge j$), or any
///   entry of `x` is `NaN` or infinite,
/// - [`Error::NotPositiveDefinite`] if any input diagonal entry satisfies `l[(j, j)] <= 0.0` or
///   if $L L^\top - \alpha x x^\top$ is not strictly positive definite
///   ($\|L^{-1} \sqrt{\alpha} x\|_2 \ge 1$),
/// - [`Error::NumericalInstability`] if an updated diagonal entry underflows positive `f64` or
///   an updated entry overflows finite `f64`,
/// - [`Error::AllocationFailed`] if workspace growth fails.
///
/// Every error leaves `l` completely unmodified (`0` mutated bytes).
pub fn cholesky_rank1_downdate_in_place(
    mut l: MatMut<'_, f64>,
    x: &[f64],
    alpha: f64,
    ws: &mut Workspace,
) -> Result<()> {
    let n = validate_rank1_inputs("cholesky_rank1_downdate_in_place", l.as_ref(), x, alpha)?;
    let frame = ws.try_scope(cholesky_rank1_workspace_bytes(n)?)?;
    if alpha == 0.0 || x.iter().all(|&xi| xi == 0.0) {
        return Ok(());
    }

    let (sqrt_alpha_tilde, h_alpha) = split_sqrt_alpha(alpha);
    let (l_min_exp, l_max_exp) = scan_lower_exponents(l.as_ref());
    let s_shift = centered_spectrum_shift(l_min_exp, l_max_exp);
    let scale = Rank1Scale::new(alpha, sqrt_alpha_tilde, h_alpha, s_shift);

    let (p, frame) = frame.try_alloc::<f64>(n)?;
    let (w, frame) = frame.try_alloc::<f64>(n)?;
    let (c_arr, frame) = frame.try_alloc::<f64>(n)?;
    let (s_arr, _) = frame.try_alloc::<f64>(n)?;

    // Phase 1a: zero-mutation equilibrated forward solve and unit-ball certification.
    let mut alpha_run = downdate_forward_solve(l.as_ref(), x, scale, p)?;

    // Phase 1b: pre-compute backward Givens rotations and certify diagonal positivity/finiteness.
    for k in (0..n).rev() {
        let (ck, sk, next_alpha) = givens_rotation(alpha_run, p[k]);
        alpha_run = next_alpha;
        if !ck.is_finite() || ck <= 0.0 {
            return Err(non_spd(k, 0.0));
        }
        let lkk_new = scale_by_pow2_exp(ck * scale_by_pow2_exp(l[(k, k)], s_shift), -s_shift);
        if !lkk_new.is_finite() || lkk_new <= 0.0 {
            return Err(instability(
                "Cholesky rank-1 downdate diagonal left representable positive f64 range",
            ));
        }
        (c_arr[k], s_arr[k]) = (ck, sk);
    }

    // Phase 2: backward orthogonal commit.
    if s_shift != 0 || l_max_exp > 400 {
        return downdate_cold(l, w, c_arr, s_arr, s_shift);
    }

    with_fma(
        #[inline(always)]
        || {
            if l.is_col_major() {
                w.fill(0.0);
                for k in (0..n).rev() {
                    let (ck, sk) = (c_arr[k], s_arr[k]);
                    if let Some(col) = l.col_slice_mut(k, k, n - k) {
                        let lkk = col[0];
                        (col[0], w[k]) = (ck * lkk, sk * lkk);
                        if sk != 0.0 || ck != 1.0 {
                            col[1..]
                                .iter_mut()
                                .zip(&mut w[k + 1..n])
                                .for_each(|(a, b)| (*a, *b) = apply_givens_pair(ck, -sk, *a, *b));
                        }
                    }
                }
            } else if l.is_row_major() {
                for i in 0..n {
                    if let Some(row) = l.row_slice_mut(i, 0, i + 1) {
                        let lii = row[i];
                        let mut wi = s_arr[i] * lii;
                        row[i] = c_arr[i] * lii;
                        for k in (0..i).rev() {
                            let (ck, sk) = (c_arr[k], s_arr[k]);
                            if sk != 0.0 || ck != 1.0 {
                                (row[k], wi) = apply_givens_pair(ck, -sk, row[k], wi);
                            }
                        }
                    }
                }
            } else {
                w.fill(0.0);
                for k in (0..n).rev() {
                    let (ck, sk) = (c_arr[k], s_arr[k]);
                    let lkk = l[(k, k)];
                    (l[(k, k)], w[k]) = (ck * lkk, sk * lkk);
                    if sk != 0.0 || ck != 1.0 {
                        for (i, wi) in w.iter_mut().enumerate().skip(k + 1) {
                            (l[(i, k)], *wi) = apply_givens_pair(ck, -sk, l[(i, k)], *wi);
                        }
                    }
                }
            }
        },
    );
    Ok(())
}

#[derive(Clone, Copy)]
struct Rank1Scale {
    alpha: f64,
    sqrt_alpha_tilde: f64,
    s_shift: i32,
    total_shift: i64,
}

impl Rank1Scale {
    #[inline]
    fn new(alpha: f64, sqrt_alpha_tilde: f64, h_alpha: i32, s_shift: i32) -> Self {
        Self {
            alpha,
            sqrt_alpha_tilde,
            s_shift,
            total_shift: i64::from(h_alpha) + i64::from(s_shift),
        }
    }

    #[inline(always)]
    fn rhs_entry(self, xi: f64) -> f64 {
        if (self.total_shift == 0 && self.alpha == 1.0) || xi == 0.0 {
            return if xi == 0.0 { 0.0 } else { xi };
        }
        let ex = ilog2_floor_pos(xi);
        let target = i64::from(ex) + self.total_shift;
        if target > 1024 {
            f64::INFINITY.copysign(xi)
        } else if target < -1076 {
            0.0_f64.copysign(xi)
        } else {
            let prod = self.sqrt_alpha_tilde * scale_by_pow2_exp(xi, -ex);
            scale_by_pow2_exp(prod, target.clamp(-3000, 3000) as i32)
        }
    }

    fn fill_vector(self, dst: &mut [f64], x: &[f64]) {
        if self.total_shift == 0 && self.alpha == 1.0 {
            dst.copy_from_slice(x);
        } else {
            dst.iter_mut()
                .zip(x)
                .for_each(|(s, &xi)| *s = self.rhs_entry(xi));
        }
    }
}

#[derive(Default)]
struct UnitBallState {
    sum_hi: f64,
    sum_lo: f64,
    exact_sqrt_delta: Option<f64>,
}

impl UnitBallState {
    #[inline(always)]
    fn record_step(
        &mut self,
        j: usize,
        rj: f64,
        ljj: f64,
        s_shift: i32,
        p: &mut [f64],
    ) -> Result<f64> {
        if !rj.is_finite() || rj.abs() >= ljj {
            let piv = scale_by_pow2_exp(ljj.mul_add(ljj, -(rj * rj)), -2 * s_shift);
            return Err(non_spd(j, if piv < 0.0 { piv } else { 0.0 }));
        }
        let pj = rj / ljj;
        p[j] = pj;
        if pj != 0.0 {
            let (sq_hi, sq_lo) = two_sqr_fma(pj);
            let (s1, e1) = two_sum(self.sum_hi, sq_hi);
            self.sum_hi = s1;
            self.sum_lo += e1 + sq_lo;
            if self.sum_hi + self.sum_lo >= 1.0 - ((j + 4) as f64) * f64::EPSILON {
                self.exact_sqrt_delta = Some(certify_unit_ball_prefix(&p[..=j])?);
            }
        }
        Ok(pj)
    }

    #[inline]
    fn finish(self, p: &[f64]) -> Result<f64> {
        if let Some(sd) = self.exact_sqrt_delta {
            return Ok(sd);
        }
        let delta = (1.0 - self.sum_hi) - self.sum_lo;
        if delta > ((p.len() + 4) as f64) * f64::EPSILON {
            Ok(delta.sqrt())
        } else {
            certify_unit_ball_prefix(p)
        }
    }
}

#[cold]
fn instability(msg: &str) -> Error {
    Error::NumericalInstability {
        detail: msg.to_owned(),
    }
}

#[cold]
fn non_spd(pivot_index: usize, pivot_value: f64) -> Error {
    Error::NotPositiveDefinite {
        pivot_index,
        pivot_value,
    }
}

fn validate_rank1_inputs(
    context: &'static str,
    l: MatRef<'_, f64>,
    x: &[f64],
    alpha: f64,
) -> Result<usize> {
    let n = validate_non_empty_square_mat(context, l)?;
    n.checked_mul(n).ok_or_else(|| Error::InvalidInput {
        detail: format!("{context}: matrix size {n}x{n} overflows usize"),
    })?;
    check_dim_eq(context, n, x.len())?;
    if !alpha.is_finite() {
        return Err(Error::NonFiniteInput {
            name: "alpha".to_owned(),
            index: 0,
        });
    }
    if alpha < 0.0 {
        return Err(Error::InvalidInput {
            detail: format!("rank-1 scale alpha must be non-negative, got {alpha}"),
        });
    }
    validate_triangle("l", l)?;
    validate_finite_slice_named("x", x)?;
    for j in 0..n {
        if l[(j, j)] <= 0.0 {
            return Err(non_spd(j, l[(j, j)]));
        }
    }
    Ok(n)
}

#[inline]
fn split_sqrt_alpha(alpha: f64) -> (f64, i32) {
    let h_alpha = ilog2_floor_pos(alpha).div_euclid(2);
    (scale_by_pow2_exp(alpha, -(2 * h_alpha)).sqrt(), h_alpha)
}

fn scan_lower_exponents(l: MatRef<'_, f64>) -> (i32, i32) {
    let n = l.nrows();
    let (mut min_exp, mut max_exp) = (i32::MAX, i32::MIN);
    let mut record = |val: f64| {
        if val != 0.0 {
            let e = ilog2_floor_pos(val);
            min_exp = min_exp.min(e);
            max_exp = max_exp.max(e);
        }
    };
    if let Some((data, ld)) = l.try_strided_col_major() {
        (0..n).for_each(|j| data[j * ld + j..j * ld + n].iter().for_each(|&v| record(v)));
    } else if let Some((data, ld)) = l.try_strided_row_major() {
        (0..n).for_each(|i| data[i * ld..=i * ld + i].iter().for_each(|&v| record(v)));
    } else {
        for j in 0..n {
            for i in j..n {
                record(l[(i, j)]);
            }
        }
    }
    (min_exp, max_exp)
}

#[cold]
#[inline(never)]
fn update_cold(
    mut l: MatMut<'_, f64>,
    v: &mut [f64],
    v_dry: &mut [f64],
    s_shift: i32,
) -> Result<()> {
    let n = l.nrows();
    v_dry.copy_from_slice(v);
    if v_dry.iter().any(|val| !val.is_finite()) {
        return Err(instability(
            "rank-1 Cholesky update overflows finite f64 range",
        ));
    }
    with_fma(
        #[inline(always)]
        || -> Result<()> {
            for commit in [false, true] {
                let buf: &mut [f64] = if commit { &mut *v } else { &mut *v_dry };
                for j in 0..n {
                    if buf[j] == 0.0 {
                        continue;
                    }
                    let (c, s, r_tilde) =
                        givens_rotation(scale_by_pow2_exp(l[(j, j)], s_shift), buf[j]);
                    let r_un = scale_by_pow2_exp(r_tilde, -s_shift);
                    if commit {
                        l[(j, j)] = r_un;
                    } else if !r_un.is_finite() || r_un <= 0.0 {
                        return Err(instability(
                            "rank-1 Cholesky update diagonal overflowed f64",
                        ));
                    }
                    if s == 0.0 {
                        continue;
                    }
                    for (i, vi) in buf.iter_mut().enumerate().skip(j + 1) {
                        let (nl, nv) =
                            apply_givens_pair(c, s, scale_by_pow2_exp(l[(i, j)], s_shift), *vi);
                        let nl_un = scale_by_pow2_exp(nl, -s_shift);
                        if commit {
                            l[(i, j)] = nl_un;
                        } else if !nl_un.is_finite() || !nv.is_finite() {
                            return Err(instability("rank-1 Cholesky update entry overflowed f64"));
                        }
                        *vi = nv;
                    }
                }
            }
            Ok(())
        },
    )
}

fn downdate_forward_solve(
    l: MatRef<'_, f64>,
    x: &[f64],
    scale: Rank1Scale,
    p: &mut [f64],
) -> Result<f64> {
    let n = l.nrows();
    let mut state = UnitBallState::default();
    let cm = if scale.s_shift == 0 {
        l.try_strided_col_major()
    } else {
        None
    };
    if cm.is_some() {
        scale.fill_vector(p, x);
    }
    with_fma(
        #[inline(always)]
        || -> Result<()> {
            if let Some((data, ld)) = cm {
                for j in 0..n {
                    let col = &data[j * ld + j..j * ld + n];
                    let pj = state.record_step(j, p[j], col[0], 0, p)?;
                    if pj != 0.0 {
                        p[j + 1..n]
                            .iter_mut()
                            .zip(&col[1..])
                            .for_each(|(pi, &lij)| *pi = (-lij).mul_add(pj, *pi));
                    }
                }
            } else if scale.s_shift == 0
                && let Some((data, ld)) = l.try_strided_row_major()
            {
                for j in 0..n {
                    let row = &data[j * ld..=j * ld + j];
                    let mut rj = scale.rhs_entry(x[j]);
                    for (&ljk, &pk) in row[..j].iter().zip(&p[..j]) {
                        if pk != 0.0 {
                            rj = (-ljk).mul_add(pk, rj);
                        }
                    }
                    state.record_step(j, rj, row[j], 0, p)?;
                }
            } else {
                for j in 0..n {
                    let mut rj = scale.rhs_entry(x[j]);
                    for (k, &pk) in p[..j].iter().enumerate() {
                        if pk != 0.0 {
                            rj = (-scale_by_pow2_exp(l[(j, k)], scale.s_shift)).mul_add(pk, rj);
                        }
                    }
                    let ljj = scale_by_pow2_exp(l[(j, j)], scale.s_shift);
                    state.record_step(j, rj, ljj, scale.s_shift, p)?;
                }
            }
            Ok(())
        },
    )?;
    state.finish(p)
}

/// Three-tier exact fixed-point certifier for $\delta = 1 - \sum_{k=0}^{m} p_k^2 > 0$.
#[cold]
#[inline(never)]
fn certify_unit_ball_prefix(p: &[f64]) -> Result<f64> {
    const TIER0_MIN: f64 = pow2_f64(-485);
    const TIER1_MIN: f64 = pow2_f64(-785);
    let add_sq = |acc: &mut ExactAccumulator, val: f64| {
        let (hi, lo) = two_sqr(val);
        acc.add(-hi);
        acc.add(-lo);
    };
    let drain = |src: &mut ExactAccumulator, dst: &mut ExactAccumulator| loop {
        let r = src.finalize();
        if r == 0.0 {
            break;
        }
        src.add(-r);
        dst.add(scale_by_pow2_exp(r, 1200));
    };
    let texp = |s: f64, off: i64| {
        if s > 0.0 {
            i64::from(ilog2_floor_pos(s)) - off
        } else {
            i64::MIN / 2
        }
    };

    let pivot_index = p.len().saturating_sub(1);
    let [mut a0, mut a1, mut a2] = core::array::from_fn(|_| ExactAccumulator::new());
    a0.add(1.0);
    for &pk in p {
        let ap = pk.abs();
        if ap >= TIER0_MIN {
            add_sq(&mut a0, pk);
        } else if ap >= TIER1_MIN {
            add_sq(&mut a1, scale_by_pow2_exp(pk, 600));
        } else if ap > 0.0 {
            add_sq(&mut a2, scale_by_pow2_exp(pk, 1200));
        }
    }

    let d0 = a0.finalize();
    if d0 <= 0.0 {
        return Err(non_spd(pivot_index, 0.0));
    }
    let (s1, s2) = (-a1.finalize(), -a2.finalize());
    let (e_s1, e_s2) = (texp(s1, 1200), texp(s2, 2400));
    if (s1 == 0.0 && s2 == 0.0) || i64::from(ilog2_floor_pos(d0)) > e_s1.max(e_s2) + 60 {
        return Ok(d0.sqrt());
    }

    drain(&mut a0, &mut a1);
    let d1 = a1.finalize();
    if d1 <= 0.0 {
        return Err(non_spd(pivot_index, 0.0));
    }
    let sd = if s2 == 0.0 || i64::from(ilog2_floor_pos(d1)) - 1200 > e_s2 + 60 {
        scale_by_pow2_exp(d1.sqrt(), -600)
    } else {
        drain(&mut a1, &mut a2);
        let d2 = a2.finalize();
        if d2 <= 0.0 {
            return Err(non_spd(pivot_index, 0.0));
        }
        scale_by_pow2_exp(d2.sqrt(), -1200)
    };
    if !sd.is_finite() || sd <= 0.0 {
        Err(instability(
            "rank-1 downdate slack underflowed positive f64",
        ))
    } else {
        Ok(sd)
    }
}

#[cold]
#[inline(never)]
fn downdate_cold(
    mut l: MatMut<'_, f64>,
    w: &mut [f64],
    c_arr: &[f64],
    s_arr: &[f64],
    s_shift: i32,
) -> Result<()> {
    let n = l.nrows();
    with_fma(
        #[inline(always)]
        || -> Result<()> {
            for commit in [false, true] {
                w.fill(0.0);
                for k in (0..n).rev() {
                    let (ck, sk) = (c_arr[k], s_arr[k]);
                    let lkk = scale_by_pow2_exp(l[(k, k)], s_shift);
                    if commit {
                        l[(k, k)] = scale_by_pow2_exp(ck * lkk, -s_shift);
                    }
                    w[k] = sk * lkk;
                    if !commit && !w[k].is_finite() {
                        return Err(instability("rank-1 downdate column overflowed f64"));
                    }
                    if sk != 0.0 || ck != 1.0 {
                        for (i, wi) in w.iter_mut().enumerate().skip(k + 1) {
                            let lik = scale_by_pow2_exp(l[(i, k)], s_shift);
                            let (nl, nw) = apply_givens_pair(ck, -sk, lik, *wi);
                            let nl_un = scale_by_pow2_exp(nl, -s_shift);
                            if commit {
                                l[(i, k)] = nl_un;
                            } else if !nl_un.is_finite() || !nw.is_finite() {
                                return Err(instability("rank-1 downdate entry overflowed f64"));
                            }
                            *wi = nw;
                        }
                    }
                }
            }
            Ok(())
        },
    )
}

#[cfg(test)]
mod tests {
    use linearspan_blas::{gemm, gemv};
    use linearspan_core::{Col, Error, Mat, MatMut, Par, Workspace, frobenius_norm};

    use super::{
        cholesky_rank1_downdate_in_place, cholesky_rank1_update_in_place,
        cholesky_rank1_workspace_bytes,
    };
    use crate::cholesky::Cholesky;

    fn make_spd(n: usize) -> Mat<f64> {
        let b = Mat::from_fn(n, n, |i, j| {
            let v = ((i * 11 + j * 17 + 5) % 31) as f64 - 15.0;
            v * 0.05
        });
        let mut a = gemm(b.as_ref(), b.as_ref().transpose(), Par::Seq).unwrap();
        for i in 0..n {
            a[(i, i)] += (n as f64) * 0.35 + 2.0;
        }
        a
    }

    fn lower_only(l: &Mat<f64>) -> Mat<f64> {
        let n = l.nrows();
        Mat::from_fn(n, n, |i, j| if i >= j { l[(i, j)] } else { 0.0 })
    }

    fn assert_mat_bits_eq(a: &Mat<f64>, b: &Mat<f64>, ctx: &str) {
        assert_eq!(a.shape(), b.shape(), "{ctx}: shape mismatch");
        for j in 0..a.ncols() {
            for i in 0..a.nrows() {
                assert_eq!(
                    a[(i, j)].to_bits(),
                    b[(i, j)].to_bits(),
                    "{ctx}: mismatch at ({i}, {j})"
                );
            }
        }
    }

    #[test]
    fn workspace_bytes_handles_zero_ordinary_and_overflow() {
        assert_eq!(cholesky_rank1_workspace_bytes(0).unwrap(), 0);
        assert_eq!(cholesky_rank1_workspace_bytes(1).unwrap(), 256);
        assert_eq!(cholesky_rank1_workspace_bytes(8).unwrap(), 256);
        assert_eq!(cholesky_rank1_workspace_bytes(9).unwrap(), 512);
        assert_eq!(cholesky_rank1_workspace_bytes(64).unwrap(), 4 * 64 * 8);
        assert!(matches!(
            cholesky_rank1_workspace_bytes(usize::MAX),
            Err(Error::AllocationFailed { .. })
        ));
    }

    #[test]
    fn update_and_downdate_roundtrip_parity_across_layouts_and_poisoned_upper() {
        let mut ws = Workspace::new();
        let sentinel = f64::from_bits(0x7FF8_0000_DEAD_BEEF);

        for &n in &[1_usize, 2, 3, 7, 16, 49, 64] {
            let a = make_spd(n);
            let chol = Cholesky::factor_with_par(a.as_ref(), Par::Seq).unwrap();
            let l_base = chol.lower_factor().to_owned_mat();
            let x: Vec<f64> = (0..n)
                .map(|i| {
                    if i % 5 == 0 {
                        0.0
                    } else {
                        ((i as f64) * 0.41).sin() * 0.35
                    }
                })
                .collect();
            let alpha = 1.75;

            let a_plus = Mat::from_fn(n, n, |i, j| a[(i, j)] + alpha * x[i] * x[j]);
            let chol_plus_ref = Cholesky::factor_with_par(a_plus.as_ref(), Par::Seq).unwrap();

            let mut l_cm = l_base.clone();
            let mut l_rm = l_base.to_row_major();
            let stride_r = 2_usize;
            let ld_strided = stride_r * n + 5;
            let pad_sentinel = f64::from_bits(0x7FF8_0000_CAFE_BABE);
            let mut strided_buf = vec![pad_sentinel; ld_strided * n + 3];
            for j in 0..n {
                for i in 0..n {
                    let v = if i < j {
                        if (i + j) % 2 == 0 { f64::NAN } else { sentinel }
                    } else {
                        l_base[(i, j)]
                    };
                    l_cm[(i, j)] = v;
                    l_rm[(i, j)] = v;
                    strided_buf[2 + j * ld_strided + i * stride_r] = v;
                }
            }

            cholesky_rank1_update_in_place(l_cm.as_mut(), &x, alpha, &mut ws).unwrap();
            cholesky_rank1_update_in_place(l_rm.as_mut(), &x, alpha, &mut ws).unwrap();
            {
                let l_st = MatMut::from_strided_slice_mut(
                    &mut strided_buf[2..],
                    n,
                    n,
                    stride_r,
                    ld_strided,
                )
                .unwrap();
                cholesky_rank1_update_in_place(l_st, &x, alpha, &mut ws).unwrap();
            }

            for j in 0..n {
                assert!(l_cm[(j, j)] > 0.0, "n={n} j={j}");
                for i in 0..n {
                    let st_val = strided_buf[2 + j * ld_strided + i * stride_r];
                    if i < j {
                        let expect = if (i + j) % 2 == 0 { f64::NAN } else { sentinel };
                        assert_eq!(l_cm[(i, j)].to_bits(), expect.to_bits());
                        assert_eq!(l_rm[(i, j)].to_bits(), expect.to_bits());
                        assert_eq!(st_val.to_bits(), expect.to_bits());
                    } else {
                        assert_eq!(
                            l_cm[(i, j)].to_bits(),
                            l_rm[(i, j)].to_bits(),
                            "update cm vs rm n={n} ({i},{j})"
                        );
                        assert_eq!(
                            l_cm[(i, j)].to_bits(),
                            st_val.to_bits(),
                            "update cm vs strided n={n} ({i},{j})"
                        );
                    }
                }
            }
            assert_eq!(strided_buf[0].to_bits(), pad_sentinel.to_bits());
            assert_eq!(strided_buf[1].to_bits(), pad_sentinel.to_bits());

            let l_plus = lower_only(&l_cm);
            let recon_plus = gemm(l_plus.as_ref(), l_plus.as_ref().transpose(), Par::Seq).unwrap();
            let diff_plus = Mat::from_fn(n, n, |i, j| recon_plus[(i, j)] - a_plus[(i, j)]);
            let rel_plus = frobenius_norm(diff_plus.as_ref()).unwrap()
                / frobenius_norm(a_plus.as_ref()).unwrap();
            assert!(rel_plus <= 1e-13, "n={n} update rel_err={rel_plus:.3e}");

            let mut max_factor_diff = 0.0_f64;
            for j in 0..n {
                for i in j..n {
                    max_factor_diff = max_factor_diff
                        .max((l_plus[(i, j)] - chol_plus_ref.lower_factor()[(i, j)]).abs());
                }
            }
            assert!(
                max_factor_diff <= 1e-12 * frobenius_norm(a_plus.as_ref()).unwrap().sqrt(),
                "n={n} update vs fresh Cholesky max_diff={max_factor_diff:.3e}"
            );

            // Roundtrip downdate back to A on all 3 layouts.
            cholesky_rank1_downdate_in_place(l_cm.as_mut(), &x, alpha, &mut ws).unwrap();
            cholesky_rank1_downdate_in_place(l_rm.as_mut(), &x, alpha, &mut ws).unwrap();
            {
                let l_st = MatMut::from_strided_slice_mut(
                    &mut strided_buf[2..],
                    n,
                    n,
                    stride_r,
                    ld_strided,
                )
                .unwrap();
                cholesky_rank1_downdate_in_place(l_st, &x, alpha, &mut ws).unwrap();
            }

            for j in 0..n {
                assert!(l_cm[(j, j)] > 0.0, "downdate n={n} j={j}");
                for i in 0..n {
                    let st_val = strided_buf[2 + j * ld_strided + i * stride_r];
                    if i < j {
                        let expect = if (i + j) % 2 == 0 { f64::NAN } else { sentinel };
                        assert_eq!(l_cm[(i, j)].to_bits(), expect.to_bits());
                        assert_eq!(l_rm[(i, j)].to_bits(), expect.to_bits());
                        assert_eq!(st_val.to_bits(), expect.to_bits());
                    } else {
                        assert_eq!(
                            l_cm[(i, j)].to_bits(),
                            l_rm[(i, j)].to_bits(),
                            "downdate cm vs rm n={n} ({i},{j})"
                        );
                        assert_eq!(
                            l_cm[(i, j)].to_bits(),
                            st_val.to_bits(),
                            "downdate cm vs strided n={n} ({i},{j})"
                        );
                    }
                }
            }

            let l_back = lower_only(&l_cm);
            let recon_back = gemm(l_back.as_ref(), l_back.as_ref().transpose(), Par::Seq).unwrap();
            let diff_back = Mat::from_fn(n, n, |i, j| recon_back[(i, j)] - a[(i, j)]);
            let rel_back =
                frobenius_norm(diff_back.as_ref()).unwrap() / frobenius_norm(a.as_ref()).unwrap();
            assert!(rel_back <= 1e-13, "n={n} roundtrip rel_err={rel_back:.3e}");
        }
    }

    #[test]
    fn noop_alpha_zero_and_zero_x_preserve_factor_and_warm_workspace() {
        let n = 13;
        let a = make_spd(n);
        let chol = Cholesky::factor_with_par(a.as_ref(), Par::Seq).unwrap();
        let mut l = chol.lower_factor().to_owned_mat();
        l[(0, 1)] = f64::NAN;
        let before = l.clone();

        let x_nonzero = vec![1.25; n];
        let x_zero = vec![-0.0; n];
        let expected_ws = cholesky_rank1_workspace_bytes(n).unwrap();

        let mut ws1 = Workspace::new();
        cholesky_rank1_update_in_place(l.as_mut(), &x_nonzero, 0.0, &mut ws1).unwrap();
        assert!(ws1.capacity_bytes() >= expected_ws);
        assert_mat_bits_eq(&l, &before, "update alpha=0.0");

        let mut ws2 = Workspace::new();
        cholesky_rank1_downdate_in_place(l.as_mut(), &x_nonzero, -0.0, &mut ws2).unwrap();
        assert!(ws2.capacity_bytes() >= expected_ws);
        assert_mat_bits_eq(&l, &before, "downdate alpha=-0.0");

        let mut ws3 = Workspace::new();
        cholesky_rank1_update_in_place(l.as_mut(), &x_zero, 3.0, &mut ws3).unwrap();
        assert!(ws3.capacity_bytes() >= expected_ws);
        assert_mat_bits_eq(&l, &before, "update x=0");

        let mut ws4 = Workspace::new();
        cholesky_rank1_downdate_in_place(l.as_mut(), &x_zero, 3.0, &mut ws4).unwrap();
        assert!(ws4.capacity_bytes() >= expected_ws);
        assert_mat_bits_eq(&l, &before, "downdate x=0");
    }

    #[test]
    fn downdate_boundaries_near_singular_and_zero_mutation_fail_closed() {
        let mut ws = Workspace::new();

        // 1. Exact singular boundary ||p||_2 = 1 -> fail closed at earliest failing index (3).
        let mut l_id4 = Mat::<f64>::identity(4, 4);
        let saved = l_id4.clone();
        let err =
            cholesky_rank1_downdate_in_place(l_id4.as_mut(), &[0.5, 0.5, 0.5, 0.5], 1.0, &mut ws)
                .unwrap_err();
        assert!(matches!(
            err,
            Error::NotPositiveDefinite { pivot_index: 3, .. }
        ));
        assert_mat_bits_eq(&l_id4, &saved, "exact singular boundary");

        // 2. 2^-106 boundary.
        let p0 = 1.0_f64.next_down();
        let mut l_ok = Mat::<f64>::identity(2, 2);
        cholesky_rank1_downdate_in_place(l_ok.as_mut(), &[p0, 0.0], 1.0, &mut ws).unwrap();
        assert!(l_ok[(0, 0)] > 0.0 && l_ok[(1, 1)] > 0.0);
        let expected_d0 = (2.0_f64.powi(-52) - 2.0_f64.powi(-106)).sqrt();
        assert!((l_ok[(0, 0)] - expected_d0).abs() <= 4.0 * f64::EPSILON * expected_d0);

        let mut l_fail = Mat::<f64>::identity(2, 2);
        let saved_fail = l_fail.clone();
        let err = cholesky_rank1_downdate_in_place(
            l_fail.as_mut(),
            &[p0, 2.0_f64.powi(-26)],
            1.0,
            &mut ws,
        )
        .unwrap_err();
        assert!(matches!(
            err,
            Error::NotPositiveDefinite { pivot_index: 1, .. }
        ));
        assert_mat_bits_eq(&l_fail, &saved_fail, "2^-106 crossing");

        // 3. Subnormal-square tier boundary and 3-tier exact certifier exercise.
        let mut l_sub = Mat::<f64>::identity(6, 6);
        let saved_sub = l_sub.clone();
        let err = cholesky_rank1_downdate_in_place(
            l_sub.as_mut(),
            &[0.5, 0.5, 0.5, 0.5, 2.0_f64.powi(-600), 0.0],
            1.0,
            &mut ws,
        )
        .unwrap_err();
        assert!(matches!(
            err,
            Error::NotPositiveDefinite { pivot_index: 3, .. }
        ));
        assert_mat_bits_eq(&l_sub, &saved_sub, "subnormal-square tier failure");

        let mut l_3tier = Mat::<f64>::identity(4, 4);
        cholesky_rank1_downdate_in_place(
            l_3tier.as_mut(),
            &[
                p0,
                2.0_f64.powi(-26) - 2.0_f64.powi(-79),
                2.0_f64.powi(-600),
                2.0_f64.powi(-900),
            ],
            1.0,
            &mut ws,
        )
        .unwrap();
        for k in 0..4 {
            assert!(l_3tier[(k, k)] > 0.0 && l_3tier[(k, k)].is_finite());
        }

        // 4. Earliest failing leading minor on dense factor across ColMajor & RowMajor.
        let a = make_spd(6);
        let l_dense = Cholesky::factor_with_par(a.as_ref(), Par::Seq)
            .unwrap()
            .lower_factor()
            .to_owned_mat();
        let p_bad = [0.6, 0.6, 0.6, 0.1, 0.1, 0.1];
        let x_bad = gemv(l_dense.as_ref(), &p_bad).unwrap();
        let mut l_cm = l_dense.clone();
        let mut l_rm = l_dense.to_row_major();
        let saved_cm = l_cm.clone();
        let saved_rm = l_rm.clone();
        let err_cm =
            cholesky_rank1_downdate_in_place(l_cm.as_mut(), x_bad.as_slice(), 1.0, &mut ws)
                .unwrap_err();
        let err_rm =
            cholesky_rank1_downdate_in_place(l_rm.as_mut(), x_bad.as_slice(), 1.0, &mut ws)
                .unwrap_err();
        assert!(matches!(
            err_cm,
            Error::NotPositiveDefinite { pivot_index: 2, .. }
        ));
        assert!(matches!(
            err_rm,
            Error::NotPositiveDefinite { pivot_index: 2, .. }
        ));
        assert_mat_bits_eq(&l_cm, &saved_cm, "earliest minor cm zero mutation");
        assert_mat_bits_eq(&l_rm, &saved_rm, "earliest minor rm zero mutation");

        // 5. Near-singular SPD downdates: 1 - ||p||_2^2 in {1e-6, 1e-10, 1e-13, 1e-15}.
        let n = 12;
        let a_ns = make_spd(n);
        let l_ns = Cholesky::factor_with_par(a_ns.as_ref(), Par::Seq)
            .unwrap()
            .lower_factor()
            .to_owned_mat();
        let raw_dir: Vec<f64> = (0..n).map(|i| ((i as f64) + 1.0).cos()).collect();
        let dir_norm = raw_dir.iter().map(|&v| v * v).sum::<f64>().sqrt();
        for &slack in &[1e-6_f64, 1e-10, 1e-13, 1e-15] {
            let target_norm = (1.0 - slack).sqrt();
            let p_vec: Vec<f64> = raw_dir
                .iter()
                .map(|&v| v / dir_norm * target_norm)
                .collect();
            let x_vec = gemv(l_ns.as_ref(), &p_vec).unwrap();
            let mut l_cur = l_ns.clone();
            cholesky_rank1_downdate_in_place(l_cur.as_mut(), x_vec.as_slice(), 1.0, &mut ws)
                .unwrap();
            for j in 0..n {
                assert!(l_cur[(j, j)] > 0.0, "slack={slack:.1e} diag {j}");
            }
            let recon = gemm(l_cur.as_ref(), l_cur.as_ref().transpose(), Par::Seq).unwrap();
            let expected = Mat::from_fn(n, n, |i, j| a_ns[(i, j)] - x_vec[i] * x_vec[j]);
            let diff = Mat::from_fn(n, n, |i, j| recon[(i, j)] - expected[(i, j)]);
            let rel =
                frobenius_norm(diff.as_ref()).unwrap() / frobenius_norm(a_ns.as_ref()).unwrap();
            assert!(rel <= 1e-13, "slack={slack:.1e} rel_err={rel:.3e}");
        }
    }

    #[test]
    fn extreme_scales_subnormals_and_overflow_zero_mutation() {
        let mut ws = Workspace::new();
        let n = 6;
        let a_unit = make_spd(n);
        let l_unit = Cholesky::factor_with_par(a_unit.as_ref(), Par::Seq)
            .unwrap()
            .lower_factor()
            .to_owned_mat();
        let x_unit: Vec<f64> = (0..n).map(|i| 0.2 * ((i as f64) + 0.5).sin()).collect();

        for &(scale_l, scale_x, alpha) in &[
            (2.0_f64.powi(-530), 2.0_f64.powi(-530), 1.5),
            (1e-150_f64, 1e-150, 2.0),
            (1e150_f64, 1e150, 2.0),
            (1.0_f64, 1e-150, 1e300),
            (1.0_f64, 1e150, 1e-300),
        ] {
            let mut l_cm = Mat::from_fn(n, n, |i, j| l_unit[(i, j)] * scale_l);
            let mut l_rm = l_cm.to_row_major();
            let x_sc: Vec<f64> = x_unit.iter().map(|&v| v * scale_x).collect();

            cholesky_rank1_update_in_place(l_cm.as_mut(), &x_sc, alpha, &mut ws).unwrap();
            cholesky_rank1_update_in_place(l_rm.as_mut(), &x_sc, alpha, &mut ws).unwrap();
            assert_mat_bits_eq(&l_cm, &l_rm, "extreme update cm vs rm");

            cholesky_rank1_downdate_in_place(l_cm.as_mut(), &x_sc, alpha, &mut ws).unwrap();
            cholesky_rank1_downdate_in_place(l_rm.as_mut(), &x_sc, alpha, &mut ws).unwrap();
            assert_mat_bits_eq(&l_cm, &l_rm, "extreme downdate cm vs rm");

            let inv_scale = 1.0 / scale_l;
            let mut max_rel = 0.0_f64;
            for j in 0..n {
                assert!(l_cm[(j, j)] > 0.0);
                for i in j..n {
                    max_rel = max_rel.max((l_cm[(i, j)] * inv_scale - l_unit[(i, j)]).abs());
                }
            }
            assert!(
                max_rel <= 1e-12 * frobenius_norm(l_unit.as_ref()).unwrap(),
                "scale_l={scale_l:.2e} max_rel={max_rel:.3e}"
            );
        }

        // Overflow rejections must leave `l` completely untouched.
        let mut l_huge = Mat::from_fn(3, 3, |i, j| if i == j { 1e300 } else { 0.0 });
        let saved_huge = l_huge.clone();
        assert!(matches!(
            cholesky_rank1_update_in_place(l_huge.as_mut(), &[1e308; 3], 4.0, &mut ws),
            Err(Error::NumericalInstability { .. })
        ));
        assert_mat_bits_eq(&l_huge, &saved_huge, "overflow x zero mutation");

        let mut l_edge = Mat::from_fn(2, 2, |i, j| if i == j { 1.5e308 } else { 0.0 });
        let saved_edge = l_edge.clone();
        assert!(matches!(
            cholesky_rank1_update_in_place(l_edge.as_mut(), &[1.5e308, 0.0], 1.0, &mut ws),
            Err(Error::NumericalInstability { .. })
        ));
        assert_mat_bits_eq(&l_edge, &saved_edge, "overflow hypot zero mutation");

        let mut l_mix = Mat::from_fn(2, 2, |i, j| match (i, j) {
            (0, 0) => f64::from_bits(1),
            (1, 1) => 1.5e308,
            _ => 0.0,
        });
        let saved_mix = l_mix.clone();
        assert!(matches!(
            cholesky_rank1_update_in_place(l_mix.as_mut(), &[0.0, 1.5e308], 1.0, &mut ws),
            Err(Error::NumericalInstability { .. })
        ));
        assert_mat_bits_eq(&l_mix, &saved_mix, "mixed subnormal overflow zero mutation");
    }

    #[test]
    fn validation_errors_reject_invalid_inputs_with_zero_mutation() {
        let mut ws = Workspace::new();

        let mut empty = Mat::<f64>::zeros(0, 0);
        assert!(matches!(
            cholesky_rank1_update_in_place(empty.as_mut(), &[], 1.0, &mut ws),
            Err(Error::InvalidInput { .. })
        ));
        assert!(matches!(
            cholesky_rank1_downdate_in_place(empty.as_mut(), &[], 1.0, &mut ws),
            Err(Error::InvalidInput { .. })
        ));

        let mut rect = Mat::<f64>::identity(3, 4);
        assert!(matches!(
            cholesky_rank1_update_in_place(rect.as_mut(), &[1.0, 2.0, 3.0], 1.0, &mut ws),
            Err(Error::DimensionMismatch {
                expected: 3,
                actual: 4,
                ..
            })
        ));

        let mut id3 = Mat::<f64>::identity(3, 3);
        let saved3 = id3.clone();
        assert!(matches!(
            cholesky_rank1_downdate_in_place(id3.as_mut(), &[1.0, 2.0], 1.0, &mut ws),
            Err(Error::DimensionMismatch {
                expected: 3,
                actual: 2,
                ..
            })
        ));
        assert_mat_bits_eq(&id3, &saved3, "vec len mismatch");

        assert!(matches!(
            cholesky_rank1_update_in_place(id3.as_mut(), &[0.1, 0.2, 0.3], -1e-16, &mut ws),
            Err(Error::InvalidInput { .. })
        ));
        for &bad_alpha in &[f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert_eq!(
                cholesky_rank1_downdate_in_place(
                    id3.as_mut(),
                    &[0.1, 0.2, 0.3],
                    bad_alpha,
                    &mut ws
                ),
                Err(Error::NonFiniteInput {
                    name: "alpha".to_owned(),
                    index: 0,
                })
            );
        }

        let mut bad_l = Mat::<f64>::identity(4, 4).to_row_major();
        bad_l[(0, 2)] = f64::NAN;
        bad_l[(3, 1)] = f64::INFINITY;
        bad_l[(2, 2)] = f64::NAN;
        let saved_bad_l = bad_l.clone();
        assert_eq!(
            cholesky_rank1_update_in_place(bad_l.as_mut(), &[0.1; 4], 1.0, &mut ws),
            Err(Error::NonFiniteInput {
                name: "l".to_owned(),
                index: 7,
            })
        );
        assert_mat_bits_eq(&bad_l, &saved_bad_l, "non-finite lower");

        assert_eq!(
            cholesky_rank1_update_in_place(id3.as_mut(), &[0.1, f64::NAN, 0.3], 1.0, &mut ws),
            Err(Error::NonFiniteInput {
                name: "x".to_owned(),
                index: 1,
            })
        );

        let mut bad_diag = Mat::<f64>::identity(3, 3);
        bad_diag[(1, 1)] = 0.0;
        bad_diag[(2, 2)] = -2.0;
        let saved_diag = bad_diag.clone();
        assert_eq!(
            cholesky_rank1_update_in_place(bad_diag.as_mut(), &[0.1; 3], 1.0, &mut ws),
            Err(Error::NotPositiveDefinite {
                pivot_index: 1,
                pivot_value: 0.0,
            })
        );
        assert_mat_bits_eq(&bad_diag, &saved_diag, "zero diag");
    }

    #[test]
    fn cholesky_methods_update_downdate_and_fail_closed() {
        let n = 10;
        let a = make_spd(n);
        let mut chol = Cholesky::factor_with_par(a.as_ref(), Par::Seq).unwrap();
        let x = Col::from_fn(n, |i| ((i as f64) * 0.53).cos() * 0.3);
        let alpha = 2.25;
        let mut ws = Workspace::new();

        chol.rank1_update_in_place(x.as_ref(), alpha, &mut ws)
            .unwrap();
        let a_plus = Mat::from_fn(n, n, |i, j| a[(i, j)] + alpha * x[i] * x[j]);
        let ref_plus = Cholesky::factor_with_par(a_plus.as_ref(), Par::Seq).unwrap();

        let b = Col::from_fn(n, |i| ((i as f64) * 0.71).sin());
        let sol_upd = chol.solve(b.as_ref()).unwrap();
        let sol_ref = ref_plus.solve(b.as_ref()).unwrap();
        for i in 0..n {
            assert!((sol_upd[i] - sol_ref[i]).abs() <= 1e-12);
        }
        assert!((chol.log_det() - ref_plus.log_det()).abs() <= 1e-12);

        chol.rank1_downdate_in_place(x.as_ref(), alpha, &mut ws)
            .unwrap();
        let ref_a = Cholesky::factor_with_par(a.as_ref(), Par::Seq).unwrap();
        assert!((chol.log_det() - ref_a.log_det()).abs() <= 1e-12);

        let saved_factor = chol.lower_factor().to_owned_mat();
        let huge_x = Col::from_fn(n, |_| 100.0);
        let err = chol
            .rank1_downdate_in_place(huge_x.as_ref(), 1.0, &mut ws)
            .unwrap_err();
        assert!(matches!(err, Error::NotPositiveDefinite { .. }));
        assert_mat_bits_eq(
            &chol.lower_factor().to_owned_mat(),
            &saved_factor,
            "Cholesky fail-closed",
        );
    }
}
